//! Native offline `imatrix` activation-norm and Hessian (`AMHES001`) collector
//! (`W35`, ADR-0035 Stages `3A-0` & `3B`).
//!
//! Records per-projection input-channel squared activation norms (`sum(x_j^2)`)
//! and optional upper-triangular input Hessians (`H = (1/N) X^T X`) during
//! offline calibration passes (`collect-imatrix` / `--dump-imatrix` /
//! `--dump-hessian`) using `aminfer`'s own GPU forward pass, then emits:
//! - a `llama.cpp`-compatible binary `.dat` file consumed directly by
//!   `tools/src/aminfer_tools/gsq_rco.py` (`parse_gguf_imatrix`) for
//!   activation-weighted `GSQ-RCO` and clamped Dual-AWQ;
//! - an optional `AMHES001` binary `.ahes` Hessian file consumed by
//!   `tools/src/aminfer_tools/spike_s11_rounding.py` (`Spike S11` SignRound +
//!   `#33` GPTQ).
//!
//! Hard invariants:
//! - Lives strictly in normal heap memory (never wired/mlocked) and is attached
//!   only on offline calibration paths (`imatrix_collector == null` on all serving
//!   and decode hot paths).
//! - When `collect_hessian == false` (default), allocates `0` extra bytes for
//!   Hessian matrices or scratch buffers.
//! - Uses `f64` accumulators for imatrix vectors, `cblas_ssyrk` (Apple Accelerate)
//!   into compact `f32` upper-triangular storage for Hessians, and safely skips
//!   non-finite `f16` inputs.
//! - Applies Empirical-Bayes shrinkage on MoE experts (`expert_shrinkage_prior`)
//!   blending low-count experts toward the layer-wide pooled expert mean so rare
//!   1-token experts never emit noisy AWQ scale spikes.
//! - Explicitly never emits `attn_hc`, `mlp_hc`, or `hc_mixer` entries (ADR-0035).

const std = @import("std");
const builtin = @import("builtin");
const amf = @import("../format/amf.zig");

var g_tmp_seq: std.atomic.Value(u64) = .init(0);

/// Magic header for `AMHES001` offline upper-triangular Hessian files (`M9.26` Stage `3B`).
pub const HESSIAN_MAGIC: [8]u8 = "AMHES001".*;
pub const HESSIAN_VERSION: u32 = 1;
pub const HESSIAN_HEADER_BYTES: usize = 24;
/// Default maximum projection width `K` eligible for Hessian accumulation.
/// Covers `Qwen3-0.6B` (`I = 3072`) and `Qwen4-35B-A3B` (`H = 2048, moe_I = 512`)
/// while cleanly skipping oversized `4096`-wide `o_proj` inputs on `24 GB` M4.
pub const DEFAULT_HESSIAN_MAX_DIM: u32 = 3072;

const HESSIAN_ROW_BATCH: usize = 64;

// Standard CBLAS ABI constants (Accelerate framework, zero SDK header dependency
// so Linux cross-typecheck `ci/typecheck/build.zig` succeeds under `-fno-emit-bin`).
const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_TRANS: c_int = 112;
const CBLAS_UPPER: c_int = 121;

extern "c" fn cblas_ssyrk(
    order: c_int,
    uplo: c_int,
    trans: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) void;

pub const AttnKind = enum {
    gqa,
    swa,
    qsa,
    gdn,
    kda,
    mla_other,
};

pub const LayerSpec = struct {
    attn_kind: AttnKind,
    /// Input width (`o_proj.k`), which may differ from `hidden_size` (e.g. GDN, QSA, Qwen3-0.6B).
    attn_o_in_dim: u32,
    has_q_gate_proj: bool = false,
    has_gdn_ab_proj: bool = false,
    is_moe: bool = false,
    num_experts: u32 = 0,
    moe_intermediate_size: u32 = 0,
    dense_intermediate_size: u32 = 0,
    shared_intermediate_size: u32 = 0,
};

pub const Config = struct {
    hidden_size: u32,
    layers: []const LayerSpec,
    /// Collect per-expert `[E, H]` `gate_proj`/`up_proj` input norms alongside per-expert `[E, I]` `down_proj`.
    collect_per_expert_ffn_in: bool = true,
    /// Empirical-Bayes shrinkage prior strength blending low-count experts toward the layer pooled mean.
    expert_shrinkage_prior: f64 = 4.0,
    /// Enable offline upper-triangular Hessian (`H = (1/N) X^T X`) accumulation (`AMHES001`).
    /// When `false` (default), `0` extra bytes are allocated for Hessian matrices or scratch buffers.
    collect_hessian: bool = false,
    /// Maximum projection input width `K` eligible for Hessian accumulation (`dim > hessian_max_dim` is skipped).
    hessian_max_dim: u32 = DEFAULT_HESSIAN_MAX_DIM,
};

pub const WriteSummary = struct {
    /// Total tensor entries written to the `.dat` file (`n_entries` header).
    entries_written: u32,
    prompts_processed: u64,
    tokens_processed: u64,
    /// Number of active `(layer, expert)` slots with `count > 0` emitted to the `.dat` file.
    expert_entries_written: u32,
    /// Total `(layer, expert)` slots across all MoE layers.
    total_experts: u64,
    bytes_written: u64,
    /// IEEE 802.3 CRC-32 (`amf.crc32`) over the complete written `.dat` file bytes.
    crc32: u32,
};

pub const HessianWriteSummary = struct {
    /// Total upper-triangular Hessian entries written to the `.ahes` file (`n_entries` header).
    entries_written: u32,
    /// Number of active activation buffers skipped cleanly because `dim > hessian_max_dim`.
    skipped_oversized: u32,
    prompts_processed: u64,
    tokens_processed: u64,
    /// Total file size in bytes (24-byte `AMHES001` header + payload).
    bytes_written: u64,
    /// IEEE 802.3 CRC-32 (`amf.crc32`) over payload bytes `[24..end)` stored in header `[20..24)`.
    payload_crc32: u32,
};

pub const Error = error{
    InvalidConfig,
    Overflow,
    OutOfMemory,
    PathTooLong,
    OpenFailed,
    WriteFailed,
    ReadFailed,
    RenameFailed,
    TooManyEntries,
    ValueCountOverflow,
    InvalidFormat,
    CrcMismatch,
    HessianNotEnabled,
};

pub const LayerAccum = struct {
    attn_in: []f64,
    attn_in_count: u64 = 0,
    attn_o_in: []f64,
    attn_o_count: u64 = 0,
    ffn_in: []f64,
    ffn_in_count: u64 = 0,
    dense_down_in: []f64,
    dense_down_count: u64 = 0,
    shared_down_in: []f64,
    shared_down_count: u64 = 0,
    expert_down_sum2: []f64,
    expert_counts: []u64,
    pooled_expert_down_sum2: []f64,
    pooled_expert_down_count: u64 = 0,
    expert_ffn_in_sum2: []f64,

    fn deinit(self: *LayerAccum, allocator: std.mem.Allocator) void {
        if (self.attn_in.len > 0) allocator.free(self.attn_in);
        if (self.attn_o_in.len > 0) allocator.free(self.attn_o_in);
        if (self.ffn_in.len > 0) allocator.free(self.ffn_in);
        if (self.dense_down_in.len > 0) allocator.free(self.dense_down_in);
        if (self.shared_down_in.len > 0) allocator.free(self.shared_down_in);
        if (self.expert_down_sum2.len > 0) allocator.free(self.expert_down_sum2);
        if (self.expert_counts.len > 0) allocator.free(self.expert_counts);
        if (self.pooled_expert_down_sum2.len > 0) allocator.free(self.pooled_expert_down_sum2);
        if (self.expert_ffn_in_sum2.len > 0) allocator.free(self.expert_ffn_in_sum2);
        self.* = .{
            .attn_in = &.{},
            .attn_o_in = &.{},
            .ffn_in = &.{},
            .dense_down_in = &.{},
            .shared_down_in = &.{},
            .expert_down_sum2 = &.{},
            .expert_counts = &.{},
            .pooled_expert_down_sum2 = &.{},
            .expert_ffn_in_sum2 = &.{},
        };
    }

    fn reset(self: *LayerAccum) void {
        @memset(self.attn_in, 0.0);
        self.attn_in_count = 0;
        @memset(self.attn_o_in, 0.0);
        self.attn_o_count = 0;
        @memset(self.ffn_in, 0.0);
        self.ffn_in_count = 0;
        @memset(self.dense_down_in, 0.0);
        self.dense_down_count = 0;
        @memset(self.shared_down_in, 0.0);
        self.shared_down_count = 0;
        @memset(self.expert_down_sum2, 0.0);
        @memset(self.expert_counts, 0);
        @memset(self.pooled_expert_down_sum2, 0.0);
        self.pooled_expert_down_count = 0;
        @memset(self.expert_ffn_in_sum2, 0.0);
    }

    fn allocatedBytes(self: *const LayerAccum) u64 {
        return (@as(u64, self.attn_in.len) +
            @as(u64, self.attn_o_in.len) +
            @as(u64, self.ffn_in.len) +
            @as(u64, self.dense_down_in.len) +
            @as(u64, self.shared_down_in.len) +
            @as(u64, self.expert_down_sum2.len) +
            @as(u64, self.pooled_expert_down_sum2.len) +
            @as(u64, self.expert_ffn_in_sum2.len)) * @sizeOf(f64) +
            @as(u64, self.expert_counts.len) * @sizeOf(u64);
    }
};

pub const LayerHessian = struct {
    attn_in: []f32 = &.{},
    attn_in_count: u64 = 0,
    attn_o_in: []f32 = &.{},
    attn_o_count: u64 = 0,
    ffn_in: []f32 = &.{},
    ffn_in_count: u64 = 0,
    dense_down_in: []f32 = &.{},
    dense_down_count: u64 = 0,
    shared_down_in: []f32 = &.{},
    shared_down_count: u64 = 0,
    pooled_expert_down_in: []f32 = &.{},
    pooled_expert_down_count: u64 = 0,

    fn deinit(self: *LayerHessian, allocator: std.mem.Allocator) void {
        if (self.attn_in.len > 0) allocator.free(self.attn_in);
        if (self.attn_o_in.len > 0) allocator.free(self.attn_o_in);
        if (self.ffn_in.len > 0) allocator.free(self.ffn_in);
        if (self.dense_down_in.len > 0) allocator.free(self.dense_down_in);
        if (self.shared_down_in.len > 0) allocator.free(self.shared_down_in);
        if (self.pooled_expert_down_in.len > 0) allocator.free(self.pooled_expert_down_in);
        self.* = .{};
    }

    fn reset(self: *LayerHessian) void {
        @memset(self.attn_in, 0.0);
        self.attn_in_count = 0;
        @memset(self.attn_o_in, 0.0);
        self.attn_o_count = 0;
        @memset(self.ffn_in, 0.0);
        self.ffn_in_count = 0;
        @memset(self.dense_down_in, 0.0);
        self.dense_down_count = 0;
        @memset(self.shared_down_in, 0.0);
        self.shared_down_count = 0;
        @memset(self.pooled_expert_down_in, 0.0);
        self.pooled_expert_down_count = 0;
    }

    fn allocatedBytes(self: *const LayerHessian) u64 {
        return (@as(u64, self.attn_in.len) +
            @as(u64, self.attn_o_in.len) +
            @as(u64, self.ffn_in.len) +
            @as(u64, self.dense_down_in.len) +
            @as(u64, self.shared_down_in.len) +
            @as(u64, self.pooled_expert_down_in.len)) * @sizeOf(f32);
    }
};

pub const ImatrixCollector = struct {
    hidden_size: u32,
    collect_per_expert_ffn_in: bool,
    expert_shrinkage_prior: f64,
    layers: []LayerSpec,
    layer_accums: []LayerAccum,
    lm_head_in: []f64,
    lm_head_count: u64 = 0,
    prompts_processed: u64 = 0,
    tokens_processed: u64 = 0,
    // Optional offline upper-triangular Hessian accumulators (`M9.26` Stage `3B`).
    // All slices remain empty (`0` bytes allocated) unless `collect_hessian == true`
    // or `enableHessian` is explicitly invoked.
    hessian_enabled: bool = false,
    hessian_max_dim: u32 = 0,
    layer_hessians: []LayerHessian = &.{},
    lm_head_hess: []f32 = &.{},
    lm_head_hess_count: u64 = 0,
    hessian_scratch_mat: []f32 = &.{},
    hessian_scratch_rows: []f32 = &.{},

    pub fn init(allocator: std.mem.Allocator, cfg: Config) Error!ImatrixCollector {
        if (cfg.hidden_size == 0 or cfg.layers.len == 0) return error.InvalidConfig;
        if (!std.math.isFinite(cfg.expert_shrinkage_prior) or cfg.expert_shrinkage_prior < 0.0) {
            return error.InvalidConfig;
        }
        if (cfg.collect_hessian and cfg.hessian_max_dim == 0) {
            return error.InvalidConfig;
        }
        const h: usize = cfg.hidden_size;

        for (cfg.layers) |spec| {
            if (spec.is_moe) {
                if (spec.num_experts == 0 or spec.moe_intermediate_size == 0) return error.InvalidConfig;
                _ = std.math.mul(usize, spec.num_experts, spec.moe_intermediate_size) catch return error.Overflow;
                if (cfg.collect_per_expert_ffn_in) {
                    _ = std.math.mul(usize, spec.num_experts, h) catch return error.Overflow;
                }
            }
        }

        const layers_copy = try allocator.dupe(LayerSpec, cfg.layers);
        errdefer allocator.free(layers_copy);

        const accums = try allocator.alloc(LayerAccum, cfg.layers.len);
        var initialized: usize = 0;
        errdefer {
            for (accums[0..initialized]) |*a| a.deinit(allocator);
            allocator.free(accums);
        }

        for (cfg.layers, 0..) |spec, l| {
            var a: LayerAccum = .{
                .attn_in = &.{},
                .attn_o_in = &.{},
                .ffn_in = &.{},
                .dense_down_in = &.{},
                .shared_down_in = &.{},
                .expert_down_sum2 = &.{},
                .expert_counts = &.{},
                .pooled_expert_down_sum2 = &.{},
                .expert_ffn_in_sum2 = &.{},
            };
            errdefer a.deinit(allocator);

            a.attn_in = try allocZeroedF64(allocator, h);
            if (spec.attn_o_in_dim > 0) {
                a.attn_o_in = try allocZeroedF64(allocator, spec.attn_o_in_dim);
            }
            a.ffn_in = try allocZeroedF64(allocator, h);

            if (!spec.is_moe) {
                if (spec.dense_intermediate_size > 0) {
                    a.dense_down_in = try allocZeroedF64(allocator, spec.dense_intermediate_size);
                }
            } else {
                if (spec.shared_intermediate_size > 0) {
                    a.shared_down_in = try allocZeroedF64(allocator, spec.shared_intermediate_size);
                }
                const down_elems = std.math.mul(usize, spec.num_experts, spec.moe_intermediate_size) catch return error.Overflow;
                a.expert_down_sum2 = try allocZeroedF64(allocator, down_elems);
                a.expert_counts = try allocator.alloc(u64, spec.num_experts);
                @memset(a.expert_counts, 0);
                a.pooled_expert_down_sum2 = try allocZeroedF64(allocator, spec.moe_intermediate_size);
                if (cfg.collect_per_expert_ffn_in) {
                    const ffn_elems = std.math.mul(usize, spec.num_experts, h) catch return error.Overflow;
                    a.expert_ffn_in_sum2 = try allocZeroedF64(allocator, ffn_elems);
                }
            }

            accums[l] = a;
            initialized = l + 1;
        }

        const lm_head_in = try allocZeroedF64(allocator, h);
        errdefer allocator.free(lm_head_in);

        var collector: ImatrixCollector = .{
            .hidden_size = cfg.hidden_size,
            .collect_per_expert_ffn_in = cfg.collect_per_expert_ffn_in,
            .expert_shrinkage_prior = cfg.expert_shrinkage_prior,
            .layers = layers_copy,
            .layer_accums = accums,
            .lm_head_in = lm_head_in,
        };
        if (cfg.collect_hessian) {
            collector.enableHessian(allocator, cfg.hessian_max_dim) catch |err| {
                // `layers_copy`, `accums`, and `lm_head_in` are owned by `errdefer` above;
                // `enableHessian` cleans up its own partial allocations on error.
                return err;
            };
        }
        return collector;
    }

    /// Preallocates compact `f32` upper-triangular Hessian accumulators and one
    /// shared `[max_K, max_K]` + `[64, max_K]` BLAS scratch pair for offline
    /// `AMHES001` collection (`M9.26` Stage `3B`). Projections with `dim > max_dim`
    /// are cleanly skipped without failing.
    pub fn enableHessian(self: *ImatrixCollector, allocator: std.mem.Allocator, max_dim: u32) Error!void {
        if (max_dim == 0 or self.hessian_enabled) return error.InvalidConfig;
        const h: u32 = self.hidden_size;

        const layer_hessians = try allocator.alloc(LayerHessian, self.layers.len);
        var initialized: usize = 0;
        errdefer {
            for (layer_hessians[0..initialized]) |*lh| lh.deinit(allocator);
            allocator.free(layer_hessians);
        }

        var actual_max_k: usize = 0;
        for (self.layers, 0..) |spec, l| {
            var lh: LayerHessian = .{};
            errdefer lh.deinit(allocator);

            if (h <= max_dim) {
                if (h > std.math.maxInt(c_int)) return error.Overflow;
                const h_tri = try upperTriLen(h);
                lh.attn_in = try allocZeroedF32(allocator, h_tri);
                lh.ffn_in = try allocZeroedF32(allocator, h_tri);
                actual_max_k = @max(actual_max_k, @as(usize, h));
            }
            if (spec.attn_o_in_dim > 0 and spec.attn_o_in_dim <= max_dim) {
                if (spec.attn_o_in_dim > std.math.maxInt(c_int)) return error.Overflow;
                lh.attn_o_in = try allocZeroedF32(allocator, try upperTriLen(spec.attn_o_in_dim));
                actual_max_k = @max(actual_max_k, @as(usize, spec.attn_o_in_dim));
            }
            if (!spec.is_moe) {
                if (spec.dense_intermediate_size > 0 and spec.dense_intermediate_size <= max_dim) {
                    if (spec.dense_intermediate_size > std.math.maxInt(c_int)) return error.Overflow;
                    lh.dense_down_in = try allocZeroedF32(allocator, try upperTriLen(spec.dense_intermediate_size));
                    actual_max_k = @max(actual_max_k, @as(usize, spec.dense_intermediate_size));
                }
            } else {
                if (spec.shared_intermediate_size > 0 and spec.shared_intermediate_size <= max_dim) {
                    if (spec.shared_intermediate_size > std.math.maxInt(c_int)) return error.Overflow;
                    lh.shared_down_in = try allocZeroedF32(allocator, try upperTriLen(spec.shared_intermediate_size));
                    actual_max_k = @max(actual_max_k, @as(usize, spec.shared_intermediate_size));
                }
                if (spec.moe_intermediate_size > 0 and spec.moe_intermediate_size <= max_dim) {
                    if (spec.moe_intermediate_size > std.math.maxInt(c_int)) return error.Overflow;
                    lh.pooled_expert_down_in = try allocZeroedF32(allocator, try upperTriLen(spec.moe_intermediate_size));
                    actual_max_k = @max(actual_max_k, @as(usize, spec.moe_intermediate_size));
                }
            }

            layer_hessians[l] = lh;
            initialized = l + 1;
        }

        const lm_head_hess: []f32 = if (h <= max_dim) blk_lm: {
            if (h > std.math.maxInt(c_int)) return error.Overflow;
            actual_max_k = @max(actual_max_k, @as(usize, h));
            break :blk_lm try allocZeroedF32(allocator, try upperTriLen(h));
        } else &.{};
        errdefer if (lm_head_hess.len > 0) allocator.free(lm_head_hess);

        var scratch_mat: []f32 = &.{};
        errdefer if (scratch_mat.len > 0) allocator.free(scratch_mat);
        var scratch_rows: []f32 = &.{};
        if (actual_max_k > 0) {
            const mat_elems = std.math.mul(usize, actual_max_k, actual_max_k) catch return error.Overflow;
            scratch_mat = try allocZeroedF32(allocator, mat_elems);
            const row_elems = std.math.mul(usize, HESSIAN_ROW_BATCH, actual_max_k) catch return error.Overflow;
            scratch_rows = try allocZeroedF32(allocator, row_elems);
        }

        self.hessian_enabled = true;
        self.hessian_max_dim = max_dim;
        self.layer_hessians = layer_hessians;
        self.lm_head_hess = lm_head_hess;
        self.lm_head_hess_count = 0;
        self.hessian_scratch_mat = scratch_mat;
        self.hessian_scratch_rows = scratch_rows;
    }

    pub fn deinit(self: *ImatrixCollector, allocator: std.mem.Allocator) void {
        for (self.layer_accums) |*a| a.deinit(allocator);
        if (self.layer_accums.len > 0) allocator.free(self.layer_accums);
        if (self.layers.len > 0) allocator.free(self.layers);
        if (self.lm_head_in.len > 0) allocator.free(self.lm_head_in);
        for (self.layer_hessians) |*lh| lh.deinit(allocator);
        if (self.layer_hessians.len > 0) allocator.free(self.layer_hessians);
        if (self.lm_head_hess.len > 0) allocator.free(self.lm_head_hess);
        if (self.hessian_scratch_mat.len > 0) allocator.free(self.hessian_scratch_mat);
        if (self.hessian_scratch_rows.len > 0) allocator.free(self.hessian_scratch_rows);
        self.layer_accums = &.{};
        self.layers = &.{};
        self.lm_head_in = &.{};
        self.lm_head_count = 0;
        self.prompts_processed = 0;
        self.tokens_processed = 0;
        self.hessian_enabled = false;
        self.hessian_max_dim = 0;
        self.layer_hessians = &.{};
        self.lm_head_hess = &.{};
        self.lm_head_hess_count = 0;
        self.hessian_scratch_mat = &.{};
        self.hessian_scratch_rows = &.{};
    }

    pub fn reset(self: *ImatrixCollector) void {
        for (self.layer_accums) |*a| a.reset();
        @memset(self.lm_head_in, 0.0);
        self.lm_head_count = 0;
        self.prompts_processed = 0;
        self.tokens_processed = 0;
        for (self.layer_hessians) |*lh| lh.reset();
        @memset(self.lm_head_hess, 0.0);
        self.lm_head_hess_count = 0;
    }

    /// Returns bytes allocated exclusively for optional Hessian matrices and BLAS
    /// scratch buffers (`0` whenever `collect_hessian == false`).
    pub fn hessianAllocatedBytes(self: *const ImatrixCollector) u64 {
        if (!self.hessian_enabled) return 0;
        var total: u64 = @as(u64, self.layer_hessians.len) * @sizeOf(LayerHessian) +
            (@as(u64, self.lm_head_hess.len) +
                @as(u64, self.hessian_scratch_mat.len) +
                @as(u64, self.hessian_scratch_rows.len)) * @sizeOf(f32);
        for (self.layer_hessians) |*lh| {
            total += lh.allocatedBytes();
        }
        return total;
    }

    pub fn totalAllocatedBytes(self: *const ImatrixCollector) u64 {
        var total: u64 = @as(u64, self.lm_head_in.len) * @sizeOf(f64) +
            @as(u64, self.layers.len) * @sizeOf(LayerSpec) +
            @as(u64, self.layer_accums.len) * @sizeOf(LayerAccum);
        for (self.layer_accums) |*a| {
            total += a.allocatedBytes();
        }
        return total + self.hessianAllocatedBytes();
    }

    pub fn recordAttnIn(self: *ImatrixCollector, l: usize, rows_f16: []const f16, num_rows: u32) void {
        if (l >= self.layer_accums.len) return;
        const acc = &self.layer_accums[l];
        accumulateRowsF16(acc.attn_in, &acc.attn_in_count, rows_f16, num_rows, self.hidden_size);
        if (self.hessian_enabled) {
            const lh = &self.layer_hessians[l];
            if (lh.attn_in.len > 0) {
                self.accumulateHessianRowsF16(lh.attn_in, &lh.attn_in_count, rows_f16, num_rows, self.hidden_size);
            }
        }
    }

    pub fn recordAttnOIn(self: *ImatrixCollector, l: usize, rows_f16: []const f16, num_rows: u32) void {
        if (l >= self.layer_accums.len) return;
        const dim = self.layers[l].attn_o_in_dim;
        if (dim == 0) return;
        const acc = &self.layer_accums[l];
        accumulateRowsF16(acc.attn_o_in, &acc.attn_o_count, rows_f16, num_rows, dim);
        if (self.hessian_enabled) {
            const lh = &self.layer_hessians[l];
            if (lh.attn_o_in.len > 0) {
                self.accumulateHessianRowsF16(lh.attn_o_in, &lh.attn_o_count, rows_f16, num_rows, dim);
            }
        }
    }

    pub fn recordFfnIn(self: *ImatrixCollector, l: usize, rows_f16: []const f16, num_rows: u32) void {
        if (l >= self.layer_accums.len) return;
        const acc = &self.layer_accums[l];
        accumulateRowsF16(acc.ffn_in, &acc.ffn_in_count, rows_f16, num_rows, self.hidden_size);
        if (self.hessian_enabled) {
            const lh = &self.layer_hessians[l];
            if (lh.ffn_in.len > 0) {
                self.accumulateHessianRowsF16(lh.ffn_in, &lh.ffn_in_count, rows_f16, num_rows, self.hidden_size);
            }
        }
    }

    pub fn recordDenseDownIn(self: *ImatrixCollector, l: usize, rows_f16: []const f16, num_rows: u32) void {
        if (l >= self.layer_accums.len) return;
        const spec = self.layers[l];
        if (spec.is_moe or spec.dense_intermediate_size == 0) return;
        const acc = &self.layer_accums[l];
        accumulateRowsF16(acc.dense_down_in, &acc.dense_down_count, rows_f16, num_rows, spec.dense_intermediate_size);
        if (self.hessian_enabled) {
            const lh = &self.layer_hessians[l];
            if (lh.dense_down_in.len > 0) {
                self.accumulateHessianRowsF16(lh.dense_down_in, &lh.dense_down_count, rows_f16, num_rows, spec.dense_intermediate_size);
            }
        }
    }

    pub fn recordSharedDownIn(self: *ImatrixCollector, l: usize, rows_f16: []const f16, num_rows: u32) void {
        if (l >= self.layer_accums.len) return;
        const spec = self.layers[l];
        if (!spec.is_moe or spec.shared_intermediate_size == 0) return;
        const acc = &self.layer_accums[l];
        accumulateRowsF16(acc.shared_down_in, &acc.shared_down_count, rows_f16, num_rows, spec.shared_intermediate_size);
        if (self.hessian_enabled) {
            const lh = &self.layer_hessians[l];
            if (lh.shared_down_in.len > 0) {
                self.accumulateHessianRowsF16(lh.shared_down_in, &lh.shared_down_count, rows_f16, num_rows, spec.shared_intermediate_size);
            }
        }
    }

    pub fn recordMoeRouted(
        self: *ImatrixCollector,
        l: usize,
        x_norm_rows_f16: []const f16,
        m: u32,
        unique_experts: []const u32,
        expert_token_offsets: []const u32,
        token_indices: []const u32,
        inter_rows_f16: []const f16,
    ) void {
        if (l >= self.layer_accums.len) return;
        const spec = self.layers[l];
        if (!spec.is_moe) return;
        const num_u = unique_experts.len;
        if (num_u == 0 or expert_token_offsets.len < num_u + 1) return;

        const acc = &self.layer_accums[l];
        const h: usize = self.hidden_size;
        const moe_i: usize = spec.moe_intermediate_size;
        const n_exp: usize = spec.num_experts;
        const record_ffn_in = self.collect_per_expert_ffn_in and acc.expert_ffn_in_sum2.len >= n_exp * h;
        const collect_pooled_hess = self.hessian_enabled and
            self.layer_hessians[l].pooled_expert_down_in.len > 0 and
            self.hessian_scratch_rows.len >= HESSIAN_ROW_BATCH * moe_i and
            self.hessian_scratch_mat.len >= moe_i * moe_i;
        var hess_batch_rows: usize = 0;

        for (0..num_u) |ui| {
            const eid: usize = unique_experts[ui];
            if (eid >= n_exp) continue;
            const s0: usize = expert_token_offsets[ui];
            const s1: usize = expert_token_offsets[ui + 1];
            if (s1 <= s0 or s1 > token_indices.len) continue;

            const exp_down_dst = acc.expert_down_sum2[eid * moe_i ..][0..moe_i];
            const exp_ffn_dst: ?[]f64 = if (record_ffn_in) acc.expert_ffn_in_sum2[eid * h ..][0..h] else null;

            for (s0..s1) |a| {
                const tok: usize = token_indices[a];
                if (tok >= m) continue;
                const inter_start = a * moe_i;
                if (inter_start + moe_i > inter_rows_f16.len) continue;
                const inter_row = inter_rows_f16[inter_start..][0..moe_i];

                var any_finite = false;
                for (0..moe_i) |j| {
                    const vf: f64 = @floatCast(inter_row[j]);
                    if (std.math.isFinite(vf)) {
                        const v2 = vf * vf;
                        exp_down_dst[j] += v2;
                        acc.pooled_expert_down_sum2[j] += v2;
                        any_finite = true;
                    }
                }
                if (!any_finite) continue;

                acc.expert_counts[eid] += 1;
                acc.pooled_expert_down_count += 1;

                if (collect_pooled_hess) {
                    const h_row = self.hessian_scratch_rows[hess_batch_rows * moe_i ..][0..moe_i];
                    for (0..moe_i) |j| {
                        const vf32: f32 = @floatCast(inter_row[j]);
                        h_row[j] = if (std.math.isFinite(vf32)) vf32 else 0.0;
                    }
                    hess_batch_rows += 1;
                    if (hess_batch_rows == HESSIAN_ROW_BATCH) {
                        const lh = &self.layer_hessians[l];
                        self.accumulateHessianF32Batch(lh.pooled_expert_down_in, &lh.pooled_expert_down_count, moe_i, hess_batch_rows);
                        hess_batch_rows = 0;
                    }
                }

                if (exp_ffn_dst) |ffn_dst| {
                    const x_start = tok * h;
                    if (x_start + h <= x_norm_rows_f16.len) {
                        const x_row = x_norm_rows_f16[x_start..][0..h];
                        for (0..h) |j| {
                            const vf: f64 = @floatCast(x_row[j]);
                            if (std.math.isFinite(vf)) {
                                ffn_dst[j] += vf * vf;
                            }
                        }
                    }
                }
            }
        }

        if (collect_pooled_hess and hess_batch_rows > 0) {
            const lh = &self.layer_hessians[l];
            self.accumulateHessianF32Batch(lh.pooled_expert_down_in, &lh.pooled_expert_down_count, moe_i, hess_batch_rows);
        }
    }

    pub fn recordLmHeadIn(self: *ImatrixCollector, rows_f16: []const f16, num_rows: u32) void {
        accumulateRowsF16(self.lm_head_in, &self.lm_head_count, rows_f16, num_rows, self.hidden_size);
        if (self.hessian_enabled and self.lm_head_hess.len > 0) {
            self.accumulateHessianRowsF16(self.lm_head_hess, &self.lm_head_hess_count, rows_f16, num_rows, self.hidden_size);
        }
    }

    fn accumulateHessianRowsF16(
        self: *ImatrixCollector,
        dst_upper: []f32,
        count: *u64,
        rows_f16: []const f16,
        num_rows: u32,
        dim: u32,
    ) void {
        const d: usize = dim;
        const n: usize = num_rows;
        if (d == 0 or n == 0) return;
        const tri_len = upperTriLen(dim) catch return;
        if (dst_upper.len < tri_len) return;
        const needed = std.math.mul(usize, n, d) catch return;
        if (rows_f16.len < needed) return;
        const mat_needed = std.math.mul(usize, d, d) catch return;
        const row_needed = std.math.mul(usize, HESSIAN_ROW_BATCH, d) catch return;
        if (self.hessian_scratch_mat.len < mat_needed or self.hessian_scratch_rows.len < row_needed) return;

        var batch_rows: usize = 0;
        for (0..n) |r| {
            const src_row = rows_f16[r * d ..][0..d];
            const dst_row = self.hessian_scratch_rows[batch_rows * d ..][0..d];
            var any_finite = false;
            for (0..d) |j| {
                const vf: f32 = @floatCast(src_row[j]);
                if (std.math.isFinite(vf)) {
                    dst_row[j] = vf;
                    any_finite = true;
                } else {
                    dst_row[j] = 0.0;
                }
            }
            if (any_finite) {
                batch_rows += 1;
                if (batch_rows == HESSIAN_ROW_BATCH) {
                    self.accumulateHessianF32Batch(dst_upper, count, d, batch_rows);
                    batch_rows = 0;
                }
            }
        }
        if (batch_rows > 0) {
            self.accumulateHessianF32Batch(dst_upper, count, d, batch_rows);
        }
    }

    fn accumulateHessianF32Batch(
        self: *ImatrixCollector,
        dst_upper: []f32,
        count: *u64,
        dim: usize,
        batch_rows: usize,
    ) void {
        std.debug.assert(dim > 0 and batch_rows > 0 and batch_rows <= HESSIAN_ROW_BATCH);
        std.debug.assert(self.hessian_scratch_mat.len >= dim * dim);
        std.debug.assert(self.hessian_scratch_rows.len >= batch_rows * dim);

        const n_c: c_int = @intCast(dim);
        const k_c: c_int = @intCast(batch_rows);
        cblas_ssyrk(
            CBLAS_ROW_MAJOR,
            CBLAS_UPPER,
            CBLAS_TRANS,
            n_c,
            k_c,
            1.0,
            self.hessian_scratch_rows.ptr,
            n_c,
            0.0,
            self.hessian_scratch_mat.ptr,
            n_c,
        );

        var tri_idx: usize = 0;
        for (0..dim) |i| {
            const src_row = self.hessian_scratch_mat[i * dim + i .. i * dim + dim];
            const dst_row = dst_upper[tri_idx .. tri_idx + (dim - i)];
            for (dst_row, src_row) |*dst_v, src_v| {
                dst_v.* += src_v;
            }
            tri_idx += dim - i;
        }
        count.* += batch_rows;
    }

    pub fn notePrompt(self: *ImatrixCollector, num_tokens: u64) void {
        self.prompts_processed += 1;
        self.tokens_processed += num_tokens;
    }

    const EntryCounts = struct {
        n_entries: u32,
        active_experts: u32,
        total_experts: u64,
    };

    fn computeEntryCounts(self: *const ImatrixCollector) Error!EntryCounts {
        var n_entries: u64 = 0;
        var active_experts: u64 = 0;
        var total_experts: u64 = 0;

        for (self.layers, self.layer_accums) |spec, acc| {
            if (acc.attn_in_count > 0) {
                if (spec.attn_kind == .gdn) {
                    n_entries += if (spec.has_gdn_ab_proj) 6 else 4;
                } else {
                    n_entries += if (spec.has_q_gate_proj) 4 else 3;
                }
            }
            if (spec.attn_o_in_dim > 0 and acc.attn_o_count > 0) {
                n_entries += 1;
            }
            if (!spec.is_moe) {
                if (acc.ffn_in_count > 0) n_entries += 2;
                if (spec.dense_intermediate_size > 0 and acc.dense_down_count > 0) n_entries += 1;
            } else {
                total_experts += spec.num_experts;
                if (acc.ffn_in_count > 0) {
                    n_entries += 1; // layers.{l}.mlp.gate.weight
                    if (spec.shared_intermediate_size > 0) n_entries += 2; // shared_expert.{gate,up}_proj
                    n_entries += 1; // layers.{l}.ffn_gate_up_exps.weight
                }
                if (spec.shared_intermediate_size > 0 and acc.shared_down_count > 0) {
                    n_entries += 1; // layers.{l}.mlp.shared_expert.down_proj.weight
                }
                if (acc.pooled_expert_down_count > 0) {
                    n_entries += 1; // layers.{l}.ffn_down_exps.weight
                }
                const emit_exp_ffn = self.collect_per_expert_ffn_in and
                    acc.expert_ffn_in_sum2.len >= @as(usize, spec.num_experts) * self.hidden_size;
                for (acc.expert_counts) |cnt| {
                    if (cnt > 0) {
                        active_experts += 1;
                        n_entries += if (emit_exp_ffn) 3 else 1;
                    }
                }
            }
        }
        if (self.lm_head_count > 0) n_entries += 1;

        if (n_entries > std.math.maxInt(i32) or active_experts > std.math.maxInt(u32)) {
            return error.TooManyEntries;
        }
        return .{
            .n_entries = @intCast(n_entries),
            .active_experts = @intCast(active_experts),
            .total_experts = total_experts,
        };
    }

    /// Writes a `llama.cpp`-compatible binary `.dat` imatrix file atomically via
    /// `<path>.tmp.<pid>` + POSIX `rename`, computing exact IEEE CRC-32 over the
    /// complete written byte stream.
    ///
    /// Wire format (parsed by `tools/src/aminfer_tools/gsq_rco.py:parse_gguf_imatrix`):
    /// - `int32_le n_entries`
    /// - Per entry: `int32_le name_len`, `bytes name`, `int32_le ncall`, `int32_le nval`, `float32_le[nval]`
    pub fn writeDatFile(self: *const ImatrixCollector, allocator: std.mem.Allocator, path: []const u8) Error!WriteSummary {
        if (path.len == 0) return error.PathTooLong;
        const counts = try self.computeEntryCounts();

        const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0);
        defer allocator.free(path_z);
        const seq = g_tmp_seq.fetchAdd(1, .monotonic);
        const tmp_z = try std.fmt.allocPrintSentinel(allocator, "{s}.tmp.{d}.{d}", .{ path, std.c.getpid(), seq }, 0);
        defer allocator.free(tmp_z);

        const fd = std.c.open(
            tmp_z.ptr,
            .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true },
            @as(std.c.mode_t, 0o644),
        );
        if (fd < 0) return error.OpenFailed;
        var closed = false;
        errdefer {
            if (!closed) _ = std.c.close(fd);
            _ = std.c.unlink(tmp_z.ptr);
        }

        var writer = BufferedCrcFileWriter.init(fd);
        try writer.writeIntLe(i32, @intCast(counts.n_entries));

        const h: usize = self.hidden_size;
        const max_vec_len = blk_max: {
            var mv: usize = h;
            for (self.layers) |spec| {
                mv = @max(mv, spec.attn_o_in_dim);
                mv = @max(mv, spec.dense_intermediate_size);
                mv = @max(mv, spec.shared_intermediate_size);
                mv = @max(mv, spec.moe_intermediate_size);
            }
            break :blk_max mv;
        };
        if (max_vec_len > std.math.maxInt(i32)) return error.ValueCountOverflow;

        const scratch_f32 = try allocator.alloc(f32, max_vec_len);
        defer allocator.free(scratch_f32);

        var name_buf: [160]u8 = undefined;
        var emitted_entries: u32 = 0;

        for (self.layers, self.layer_accums, 0..) |spec, acc, l| {
            // 1. Pre-attention projections (`attn_in`, never `attn_hc`!).
            if (acc.attn_in_count > 0) {
                const ncall = fillNormalizedF32(scratch_f32[0..h], acc.attn_in, acc.attn_in_count);
                if (spec.attn_kind == .gdn) {
                    const gdn_names = [_][]const u8{ "q_proj", "k_proj", "v_proj", "g_proj" };
                    for (gdn_names) |proj| {
                        const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.{s}.weight", .{ l, proj }) catch return error.PathTooLong;
                        try writeDatEntry(&writer, nm, ncall, scratch_f32[0..h]);
                        emitted_entries += 1;
                    }
                    if (spec.has_gdn_ab_proj) {
                        const ab_names = [_][]const u8{ "a_proj", "b_proj" };
                        for (ab_names) |proj| {
                            const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.{s}.weight", .{ l, proj }) catch return error.PathTooLong;
                            try writeDatEntry(&writer, nm, ncall, scratch_f32[0..h]);
                            emitted_entries += 1;
                        }
                    }
                } else {
                    const attn_names = [_][]const u8{ "q_proj", "k_proj", "v_proj" };
                    for (attn_names) |proj| {
                        const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.{s}.weight", .{ l, proj }) catch return error.PathTooLong;
                        try writeDatEntry(&writer, nm, ncall, scratch_f32[0..h]);
                        emitted_entries += 1;
                    }
                    if (spec.has_q_gate_proj) {
                        const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_gate_proj.weight", .{l}) catch return error.PathTooLong;
                        try writeDatEntry(&writer, nm, ncall, scratch_f32[0..h]);
                        emitted_entries += 1;
                    }
                }
            }

            // 2. Attention output projection (`attn_o_in`).
            if (spec.attn_o_in_dim > 0 and acc.attn_o_count > 0) {
                const od: usize = spec.attn_o_in_dim;
                const ncall = fillNormalizedF32(scratch_f32[0..od], acc.attn_o_in, acc.attn_o_count);
                const nm = if (spec.attn_kind == .gdn)
                    std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.o_proj.weight", .{l}) catch return error.PathTooLong
                else
                    std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{l}) catch return error.PathTooLong;
                try writeDatEntry(&writer, nm, ncall, scratch_f32[0..od]);
                emitted_entries += 1;
            }

            // 3. FFN (Dense vs MoE).
            if (!spec.is_moe) {
                if (acc.ffn_in_count > 0) {
                    const ncall = fillNormalizedF32(scratch_f32[0..h], acc.ffn_in, acc.ffn_in_count);
                    const dense_in_names = [_][]const u8{ "gate_proj", "up_proj" };
                    for (dense_in_names) |proj| {
                        const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.{s}.weight", .{ l, proj }) catch return error.PathTooLong;
                        try writeDatEntry(&writer, nm, ncall, scratch_f32[0..h]);
                        emitted_entries += 1;
                    }
                }
                if (spec.dense_intermediate_size > 0 and acc.dense_down_count > 0) {
                    const di: usize = spec.dense_intermediate_size;
                    const ncall = fillNormalizedF32(scratch_f32[0..di], acc.dense_down_in, acc.dense_down_count);
                    const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj.weight", .{l}) catch return error.PathTooLong;
                    try writeDatEntry(&writer, nm, ncall, scratch_f32[0..di]);
                    emitted_entries += 1;
                }
            } else {
                if (acc.ffn_in_count > 0) {
                    const ncall = fillNormalizedF32(scratch_f32[0..h], acc.ffn_in, acc.ffn_in_count);
                    {
                        const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate.weight", .{l}) catch return error.PathTooLong;
                        try writeDatEntry(&writer, nm, ncall, scratch_f32[0..h]);
                        emitted_entries += 1;
                    }
                    if (spec.shared_intermediate_size > 0) {
                        const sh_in = [_][]const u8{ "gate_proj", "up_proj" };
                        for (sh_in) |proj| {
                            const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.shared_expert.{s}.weight", .{ l, proj }) catch return error.PathTooLong;
                            try writeDatEntry(&writer, nm, ncall, scratch_f32[0..h]);
                            emitted_entries += 1;
                        }
                    }
                    {
                        const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ffn_gate_up_exps.weight", .{l}) catch return error.PathTooLong;
                        try writeDatEntry(&writer, nm, ncall, scratch_f32[0..h]);
                        emitted_entries += 1;
                    }
                }

                if (spec.shared_intermediate_size > 0 and acc.shared_down_count > 0) {
                    const si: usize = spec.shared_intermediate_size;
                    const ncall = fillNormalizedF32(scratch_f32[0..si], acc.shared_down_in, acc.shared_down_count);
                    const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.shared_expert.down_proj.weight", .{l}) catch return error.PathTooLong;
                    try writeDatEntry(&writer, nm, ncall, scratch_f32[0..si]);
                    emitted_entries += 1;
                }

                const moe_i: usize = spec.moe_intermediate_size;
                if (acc.pooled_expert_down_count > 0) {
                    const ncall = fillNormalizedF32(scratch_f32[0..moe_i], acc.pooled_expert_down_sum2, acc.pooled_expert_down_count);
                    const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ffn_down_exps.weight", .{l}) catch return error.PathTooLong;
                    try writeDatEntry(&writer, nm, ncall, scratch_f32[0..moe_i]);
                    emitted_entries += 1;
                }

                const emit_exp_ffn = self.collect_per_expert_ffn_in and
                    acc.expert_ffn_in_sum2.len >= @as(usize, spec.num_experts) * h;
                const prior = self.expert_shrinkage_prior;

                for (0..spec.num_experts) |e| {
                    const exp_cnt = acc.expert_counts[e];
                    if (exp_cnt == 0) continue;

                    // Per-expert down_proj with Empirical-Bayes shrinkage toward layer pooled mean.
                    const down_ncall = fillShrunkExpertF32(
                        scratch_f32[0..moe_i],
                        acc.expert_down_sum2[e * moe_i ..][0..moe_i],
                        exp_cnt,
                        acc.pooled_expert_down_sum2,
                        acc.pooled_expert_down_count,
                        prior,
                    );
                    {
                        const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.down_proj.weight", .{ l, e }) catch return error.PathTooLong;
                        try writeDatEntry(&writer, nm, down_ncall, scratch_f32[0..moe_i]);
                        emitted_entries += 1;
                    }

                    // Optional per-expert gate_proj / up_proj with Empirical-Bayes shrinkage toward `ffn_in`.
                    if (emit_exp_ffn) {
                        const ffn_ncall = fillShrunkExpertF32(
                            scratch_f32[0..h],
                            acc.expert_ffn_in_sum2[e * h ..][0..h],
                            exp_cnt,
                            acc.ffn_in,
                            acc.ffn_in_count,
                            prior,
                        );
                        {
                            const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.gate_proj.weight", .{ l, e }) catch return error.PathTooLong;
                            try writeDatEntry(&writer, nm, ffn_ncall, scratch_f32[0..h]);
                            emitted_entries += 1;
                        }
                        {
                            const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.up_proj.weight", .{ l, e }) catch return error.PathTooLong;
                            try writeDatEntry(&writer, nm, ffn_ncall, scratch_f32[0..h]);
                            emitted_entries += 1;
                        }
                    }
                }
            }
        }

        // 4. Final LM head (`lm_head.weight`, never `hc_mixer`!).
        if (self.lm_head_count > 0) {
            const ncall = fillNormalizedF32(scratch_f32[0..h], self.lm_head_in, self.lm_head_count);
            try writeDatEntry(&writer, "lm_head.weight", ncall, scratch_f32[0..h]);
            emitted_entries += 1;
        }

        std.debug.assert(emitted_entries == counts.n_entries);
        try writer.flush();
        _ = std.c.close(fd);
        closed = true;

        if (std.c.rename(tmp_z.ptr, path_z.ptr) != 0) return error.RenameFailed;

        return .{
            .entries_written = emitted_entries,
            .prompts_processed = self.prompts_processed,
            .tokens_processed = self.tokens_processed,
            .expert_entries_written = counts.active_experts,
            .total_experts = counts.total_experts,
            .bytes_written = writer.total_bytes,
            .crc32 = writer.crc.final(),
        };
    }

    const HessianEntryCounts = struct {
        n_entries: u32,
        skipped_oversized: u32,
        max_dim: usize,
    };

    fn computeHessianEntryCounts(self: *const ImatrixCollector) Error!HessianEntryCounts {
        if (!self.hessian_enabled or self.layer_hessians.len != self.layers.len) {
            return error.HessianNotEnabled;
        }
        var n_entries: u64 = 0;
        var skipped: u64 = 0;
        var max_dim: usize = 0;
        const h: usize = self.hidden_size;

        for (self.layers, self.layer_accums, self.layer_hessians) |spec, acc, lh| {
            if (lh.attn_in.len > 0 and lh.attn_in_count > 0) {
                n_entries += 1;
                max_dim = @max(max_dim, h);
            } else if (lh.attn_in.len == 0 and acc.attn_in_count > 0) {
                skipped += 1;
            }

            if (spec.attn_o_in_dim > 0) {
                if (lh.attn_o_in.len > 0 and lh.attn_o_count > 0) {
                    n_entries += 1;
                    max_dim = @max(max_dim, spec.attn_o_in_dim);
                } else if (lh.attn_o_in.len == 0 and acc.attn_o_count > 0) {
                    skipped += 1;
                }
            }

            if (!spec.is_moe) {
                if (lh.ffn_in.len > 0 and lh.ffn_in_count > 0) {
                    n_entries += 1;
                    max_dim = @max(max_dim, h);
                } else if (lh.ffn_in.len == 0 and acc.ffn_in_count > 0) {
                    skipped += 1;
                }
                if (spec.dense_intermediate_size > 0) {
                    if (lh.dense_down_in.len > 0 and lh.dense_down_count > 0) {
                        n_entries += 1;
                        max_dim = @max(max_dim, spec.dense_intermediate_size);
                    } else if (lh.dense_down_in.len == 0 and acc.dense_down_count > 0) {
                        skipped += 1;
                    }
                }
            } else {
                if (lh.ffn_in.len > 0 and lh.ffn_in_count > 0) {
                    n_entries += 1;
                    max_dim = @max(max_dim, h);
                } else if (lh.ffn_in.len == 0 and acc.ffn_in_count > 0) {
                    skipped += 1;
                }
                if (spec.shared_intermediate_size > 0) {
                    if (lh.shared_down_in.len > 0 and lh.shared_down_count > 0) {
                        n_entries += 1;
                        max_dim = @max(max_dim, spec.shared_intermediate_size);
                    } else if (lh.shared_down_in.len == 0 and acc.shared_down_count > 0) {
                        skipped += 1;
                    }
                }
                if (spec.moe_intermediate_size > 0) {
                    if (lh.pooled_expert_down_in.len > 0 and lh.pooled_expert_down_count > 0) {
                        n_entries += 1;
                        max_dim = @max(max_dim, spec.moe_intermediate_size);
                    } else if (lh.pooled_expert_down_in.len == 0 and acc.pooled_expert_down_count > 0) {
                        skipped += 1;
                    }
                }
            }
        }

        if (self.lm_head_hess.len > 0 and self.lm_head_hess_count > 0) {
            n_entries += 1;
            max_dim = @max(max_dim, h);
        } else if (self.lm_head_hess.len == 0 and self.lm_head_count > 0) {
            skipped += 1;
        }

        if (n_entries > std.math.maxInt(u32) or skipped > std.math.maxInt(u32)) {
            return error.TooManyEntries;
        }
        return .{
            .n_entries = @intCast(n_entries),
            .skipped_oversized = @intCast(skipped),
            .max_dim = max_dim,
        };
    }

    /// Writes an `AMHES001` binary upper-triangular Hessian file atomically via
    /// `<path>.tmp.<pid>.<seq>` + POSIX `rename`, emitting one canonical shared
    /// entry per distinct activation buffer (never `attn_hc`, `mlp_hc`, or
    /// `hc_mixer`) and patching header `[20..24)` with the exact IEEE 802.3
    /// `payload_crc32` over `[24..end)`.
    ///
    /// Wire contract (`AMHES001`, consumed by `spike_s11_rounding.py`):
    /// - 24-byte LE header: `magic="AMHES001"`, `version=1`, `n_entries`, `reserved=0`, `payload_crc32`.
    /// - Per entry: `u32 name_len`, `u8[name_len]`, `u32 dim`, `u64 ncall`,
    ///   `f32[dim*(dim+1)/2]` normalized row-major upper triangle `H[i, j] = (1/N) * sum_t x[t, i] * x[t, j]`.
    pub fn writeHessianFile(
        self: *const ImatrixCollector,
        allocator: std.mem.Allocator,
        path: []const u8,
    ) Error!HessianWriteSummary {
        if (path.len == 0) return error.PathTooLong;
        const counts = try self.computeHessianEntryCounts();

        const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0);
        defer allocator.free(path_z);
        const seq = g_tmp_seq.fetchAdd(1, .monotonic);
        const tmp_z = try std.fmt.allocPrintSentinel(allocator, "{s}.tmp.{d}.{d}", .{ path, std.c.getpid(), seq }, 0);
        defer allocator.free(tmp_z);

        const fd = std.c.open(
            tmp_z.ptr,
            .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true },
            @as(std.c.mode_t, 0o644),
        );
        if (fd < 0) return error.OpenFailed;
        var closed = false;
        errdefer {
            if (!closed) _ = std.c.close(fd);
            _ = std.c.unlink(tmp_z.ptr);
        }

        // Reserve the 24-byte header before initializing `BufferedCrcFileWriter`
        // so `writer.crc` covers strictly payload bytes `[24..end)`.
        var hdr: [HESSIAN_HEADER_BYTES]u8 = undefined;
        @memcpy(hdr[0..8], &HESSIAN_MAGIC);
        std.mem.writeInt(u32, hdr[8..12], HESSIAN_VERSION, .little);
        std.mem.writeInt(u32, hdr[12..16], counts.n_entries, .little);
        std.mem.writeInt(u32, hdr[16..20], 0, .little);
        std.mem.writeInt(u32, hdr[20..24], 0, .little);
        try writeFdExact(fd, &hdr);

        const row_scratch: []f32 = if (counts.max_dim > 0)
            try allocator.alloc(f32, counts.max_dim)
        else
            &.{};
        defer if (row_scratch.len > 0) allocator.free(row_scratch);

        var writer = BufferedCrcFileWriter.init(fd);
        var name_buf: [160]u8 = undefined;
        var emitted_entries: u32 = 0;

        for (self.layers, self.layer_hessians, 0..) |spec, lh, l| {
            // 1. Pre-attention input (shared across q/k/v/g/a/b/q_gate; never `attn_hc`).
            if (lh.attn_in.len > 0 and lh.attn_in_count > 0) {
                const nm = if (spec.attn_kind == .gdn)
                    std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.q_proj.weight", .{l}) catch return error.PathTooLong
                else
                    std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{l}) catch return error.PathTooLong;
                try writeHessianEntry(&writer, nm, self.hidden_size, lh.attn_in_count, lh.attn_in, row_scratch);
                emitted_entries += 1;
            }

            // 2. Attention O input (when `attn_o_in_dim <= hessian_max_dim`).
            if (spec.attn_o_in_dim > 0 and lh.attn_o_in.len > 0 and lh.attn_o_count > 0) {
                const nm = if (spec.attn_kind == .gdn)
                    std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.o_proj.weight", .{l}) catch return error.PathTooLong
                else
                    std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{l}) catch return error.PathTooLong;
                try writeHessianEntry(&writer, nm, spec.attn_o_in_dim, lh.attn_o_count, lh.attn_o_in, row_scratch);
                emitted_entries += 1;
            }

            // 3. FFN (Dense vs MoE; never `mlp_hc`).
            if (!spec.is_moe) {
                if (lh.ffn_in.len > 0 and lh.ffn_in_count > 0) {
                    const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{l}) catch return error.PathTooLong;
                    try writeHessianEntry(&writer, nm, self.hidden_size, lh.ffn_in_count, lh.ffn_in, row_scratch);
                    emitted_entries += 1;
                }
                if (spec.dense_intermediate_size > 0 and lh.dense_down_in.len > 0 and lh.dense_down_count > 0) {
                    const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj.weight", .{l}) catch return error.PathTooLong;
                    try writeHessianEntry(&writer, nm, spec.dense_intermediate_size, lh.dense_down_count, lh.dense_down_in, row_scratch);
                    emitted_entries += 1;
                }
            } else {
                if (lh.ffn_in.len > 0 and lh.ffn_in_count > 0) {
                    const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ffn_gate_up_exps.weight", .{l}) catch return error.PathTooLong;
                    try writeHessianEntry(&writer, nm, self.hidden_size, lh.ffn_in_count, lh.ffn_in, row_scratch);
                    emitted_entries += 1;
                }
                if (spec.shared_intermediate_size > 0 and lh.shared_down_in.len > 0 and lh.shared_down_count > 0) {
                    const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.shared_expert.down_proj.weight", .{l}) catch return error.PathTooLong;
                    try writeHessianEntry(&writer, nm, spec.shared_intermediate_size, lh.shared_down_count, lh.shared_down_in, row_scratch);
                    emitted_entries += 1;
                }
                if (spec.moe_intermediate_size > 0 and lh.pooled_expert_down_in.len > 0 and lh.pooled_expert_down_count > 0) {
                    const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ffn_down_exps.weight", .{l}) catch return error.PathTooLong;
                    try writeHessianEntry(&writer, nm, spec.moe_intermediate_size, lh.pooled_expert_down_count, lh.pooled_expert_down_in, row_scratch);
                    emitted_entries += 1;
                }
            }
        }

        // 4. Final LM head input (never `hc_mixer`).
        if (self.lm_head_hess.len > 0 and self.lm_head_hess_count > 0) {
            try writeHessianEntry(&writer, "lm_head.weight", self.hidden_size, self.lm_head_hess_count, self.lm_head_hess, row_scratch);
            emitted_entries += 1;
        }

        std.debug.assert(emitted_entries == counts.n_entries);
        try writer.flush();

        const payload_crc32 = writer.crc.final();
        std.mem.writeInt(u32, hdr[20..24], payload_crc32, .little);
        try pwriteFdExact(fd, &hdr, 0);

        _ = std.c.close(fd);
        closed = true;

        if (std.c.rename(tmp_z.ptr, path_z.ptr) != 0) return error.RenameFailed;

        return .{
            .entries_written = emitted_entries,
            .skipped_oversized = counts.skipped_oversized,
            .prompts_processed = self.prompts_processed,
            .tokens_processed = self.tokens_processed,
            .bytes_written = @as(u64, HESSIAN_HEADER_BYTES) + writer.total_bytes,
            .payload_crc32 = payload_crc32,
        };
    }

    /// Atomically writes an optional JSON metadata sidecar (e.g. `<out>.meta.json`)
    /// recording collection telemetry, shrinkage parameters, and the `.dat` CRC-32.
    pub fn writeSummaryJson(
        self: *const ImatrixCollector,
        allocator: std.mem.Allocator,
        path: []const u8,
        summary: WriteSummary,
    ) Error!void {
        if (path.len == 0) return error.PathTooLong;
        const json_bytes = try std.fmt.allocPrint(
            allocator,
            "{{\n" ++
                "  \"format\": \"aminfer-imatrix-v1\",\n" ++
                "  \"hidden_size\": {d},\n" ++
                "  \"num_layers\": {d},\n" ++
                "  \"collect_per_expert_ffn_in\": {},\n" ++
                "  \"expert_shrinkage_prior\": {d:.6},\n" ++
                "  \"entries_written\": {d},\n" ++
                "  \"prompts_processed\": {d},\n" ++
                "  \"tokens_processed\": {d},\n" ++
                "  \"expert_entries_written\": {d},\n" ++
                "  \"total_experts\": {d},\n" ++
                "  \"bytes_written\": {d},\n" ++
                "  \"crc32\": {d},\n" ++
                "  \"crc32_hex\": \"0x{x:0>8}\"\n" ++
                "}}\n",
            .{
                self.hidden_size,
                self.layers.len,
                self.collect_per_expert_ffn_in,
                self.expert_shrinkage_prior,
                summary.entries_written,
                summary.prompts_processed,
                summary.tokens_processed,
                summary.expert_entries_written,
                summary.total_experts,
                summary.bytes_written,
                summary.crc32,
                summary.crc32,
            },
        );
        defer allocator.free(json_bytes);
        try writeFileAtomic(allocator, path, json_bytes);
    }
};

pub const ParsedDatEntry = struct {
    name: []u8,
    ncall: i32,
    values: []f32,
};

/// Parses a `llama.cpp`-compatible binary `.dat` imatrix byte buffer for round-trip
/// validation and unit testing.
pub fn parseDatBytes(allocator: std.mem.Allocator, raw: []const u8) Error![]ParsedDatEntry {
    if (raw.len < 4) return error.InvalidFormat;
    var off: usize = 0;
    const n_entries_i32 = std.mem.readInt(i32, raw[0..4], .little);
    off += 4;
    if (n_entries_i32 < 0 or n_entries_i32 > 1_000_000) return error.InvalidFormat;
    const n_entries: usize = @intCast(n_entries_i32);

    const out = try allocator.alloc(ParsedDatEntry, n_entries);
    var parsed: usize = 0;
    errdefer {
        for (out[0..parsed]) |e| {
            allocator.free(e.name);
            allocator.free(e.values);
        }
        allocator.free(out);
    }

    for (0..n_entries) |i| {
        if (off + 4 > raw.len) return error.InvalidFormat;
        const name_len_i32 = std.mem.readInt(i32, raw[off..][0..4], .little);
        off += 4;
        if (name_len_i32 <= 0) return error.InvalidFormat;
        const name_len: usize = @intCast(name_len_i32);
        if (off + name_len + 8 > raw.len) return error.InvalidFormat;
        const name = try allocator.dupe(u8, raw[off .. off + name_len]);
        errdefer allocator.free(name);
        off += name_len;

        const ncall = std.mem.readInt(i32, raw[off..][0..4], .little);
        const nval_i32 = std.mem.readInt(i32, raw[off + 4 ..][0..4], .little);
        off += 8;
        if (nval_i32 < 0) return error.InvalidFormat;
        const nval: usize = @intCast(nval_i32);
        const val_bytes = std.math.mul(usize, nval, 4) catch return error.InvalidFormat;
        if (off + val_bytes > raw.len) return error.InvalidFormat;

        const vals = try allocator.alloc(f32, nval);
        errdefer allocator.free(vals);
        for (0..nval) |j| {
            const bits = std.mem.readInt(u32, raw[off + j * 4 ..][0..4], .little);
            vals[j] = @bitCast(bits);
        }
        off += val_bytes;
        out[i] = .{ .name = name, .ncall = ncall, .values = vals };
        parsed = i + 1;
    }

    if (off != raw.len) return error.InvalidFormat;
    return out;
}

pub fn freeParsedDatEntries(allocator: std.mem.Allocator, entries: []ParsedDatEntry) void {
    for (entries) |e| {
        allocator.free(e.name);
        allocator.free(e.values);
    }
    allocator.free(entries);
}

pub fn parseDatFile(allocator: std.mem.Allocator, path: []const u8) Error![]ParsedDatEntry {
    const raw = try readFileAllAlloc(allocator, path);
    defer allocator.free(raw);
    return parseDatBytes(allocator, raw);
}

pub fn upperTriLen(dim: u32) Error!usize {
    const d: u64 = dim;
    const prod = std.math.mul(u64, d, d + 1) catch return error.Overflow;
    const tri = prod / 2;
    if (tri > std.math.maxInt(usize)) return error.Overflow;
    return @intCast(tri);
}

/// Row-major upper-triangle flat index for symmetric element `(i, j)` (`0 <= i, j < dim`).
pub fn upperTriIndex(dim: usize, i: usize, j: usize) usize {
    std.debug.assert(i < dim and j < dim);
    const r = @min(i, j);
    const c = @max(i, j);
    return (r * (2 * dim - r + 1)) / 2 + (c - r);
}

pub const ParsedHessianEntry = struct {
    name: []u8,
    dim: u32,
    ncall: u64,
    upper_tri: []f32,

    pub fn at(self: *const ParsedHessianEntry, i: usize, j: usize) f32 {
        return self.upper_tri[upperTriIndex(self.dim, i, j)];
    }
};

/// Parses and validates an `AMHES001` binary Hessian buffer, verifying magic,
/// version, reserved field, payload IEEE CRC-32 (`raw[24..]`), finite `f32`
/// values, and non-negative diagonal entries.
pub fn parseHessianBytes(allocator: std.mem.Allocator, raw: []const u8) Error![]ParsedHessianEntry {
    if (raw.len < HESSIAN_HEADER_BYTES) return error.InvalidFormat;
    if (!std.mem.eql(u8, raw[0..8], &HESSIAN_MAGIC)) return error.InvalidFormat;
    const version = std.mem.readInt(u32, raw[8..12], .little);
    if (version != HESSIAN_VERSION) return error.InvalidFormat;
    const n_entries_u32 = std.mem.readInt(u32, raw[12..16], .little);
    if (n_entries_u32 > 1_000_000) return error.InvalidFormat;
    const reserved = std.mem.readInt(u32, raw[16..20], .little);
    if (reserved != 0) return error.InvalidFormat;
    const expected_crc = std.mem.readInt(u32, raw[20..24], .little);
    const actual_crc = amf.crc32(raw[HESSIAN_HEADER_BYTES..]);
    if (actual_crc != expected_crc) return error.CrcMismatch;

    const n_entries: usize = n_entries_u32;
    const out = try allocator.alloc(ParsedHessianEntry, n_entries);
    var parsed: usize = 0;
    errdefer {
        for (out[0..parsed]) |e| {
            allocator.free(e.name);
            allocator.free(e.upper_tri);
        }
        allocator.free(out);
    }

    var off: usize = HESSIAN_HEADER_BYTES;
    for (0..n_entries) |idx| {
        if (off + 4 > raw.len) return error.InvalidFormat;
        const name_len_u32 = std.mem.readInt(u32, raw[off..][0..4], .little);
        off += 4;
        if (name_len_u32 == 0 or name_len_u32 > 65536) return error.InvalidFormat;
        const name_len: usize = name_len_u32;
        if (off + name_len + 12 > raw.len) return error.InvalidFormat;
        const name_slice = raw[off .. off + name_len];
        if (!std.unicode.utf8ValidateSlice(name_slice)) return error.InvalidFormat;
        const name = try allocator.dupe(u8, name_slice);
        errdefer allocator.free(name);
        off += name_len;

        const dim = std.mem.readInt(u32, raw[off..][0..4], .little);
        const ncall = std.mem.readInt(u64, raw[off + 4 ..][0..8], .little);
        off += 12;
        if (dim == 0 or ncall == 0) return error.InvalidFormat;

        const tri_len = upperTriLen(dim) catch return error.InvalidFormat;
        const val_bytes = std.math.mul(usize, tri_len, @sizeOf(f32)) catch return error.InvalidFormat;
        if (val_bytes > raw.len - off) return error.InvalidFormat;

        const upper_tri = try allocator.alloc(f32, tri_len);
        errdefer allocator.free(upper_tri);

        const d: usize = dim;
        var tri_idx: usize = 0;
        for (0..d) |i| {
            for (i..d) |j| {
                const bits = std.mem.readInt(u32, raw[off + tri_idx * 4 ..][0..4], .little);
                const v: f32 = @bitCast(bits);
                if (!std.math.isFinite(v)) return error.InvalidFormat;
                if (i == j and v < 0.0) return error.InvalidFormat;
                upper_tri[tri_idx] = v;
                tri_idx += 1;
            }
        }
        off += val_bytes;

        out[idx] = .{
            .name = name,
            .dim = dim,
            .ncall = ncall,
            .upper_tri = upper_tri,
        };
        parsed = idx + 1;
    }

    if (off != raw.len) return error.InvalidFormat;
    return out;
}

pub fn freeParsedHessianEntries(allocator: std.mem.Allocator, entries: []ParsedHessianEntry) void {
    for (entries) |e| {
        allocator.free(e.name);
        allocator.free(e.upper_tri);
    }
    allocator.free(entries);
}

pub fn parseHessianFile(allocator: std.mem.Allocator, path: []const u8) Error![]ParsedHessianEntry {
    const raw = try readFileAllAlloc(allocator, path);
    defer allocator.free(raw);
    return parseHessianBytes(allocator, raw);
}

// ===========================================================================
// Internal helpers
// ===========================================================================

fn allocZeroedF64(allocator: std.mem.Allocator, len: usize) error{OutOfMemory}![]f64 {
    const slice = try allocator.alloc(f64, len);
    @memset(slice, 0.0);
    return slice;
}

fn allocZeroedF32(allocator: std.mem.Allocator, len: usize) error{OutOfMemory}![]f32 {
    const slice = try allocator.alloc(f32, len);
    @memset(slice, 0.0);
    return slice;
}

fn accumulateRowsF16(
    dst: []f64,
    count: *u64,
    rows_f16: []const f16,
    num_rows: u32,
    dim: u32,
) void {
    const d: usize = dim;
    const n: usize = num_rows;
    if (d == 0 or n == 0 or dst.len < d) return;
    const needed = std.math.mul(usize, n, d) catch return;
    if (rows_f16.len < needed) return;

    for (0..n) |r| {
        const row = rows_f16[r * d ..][0..d];
        var any_finite = false;
        for (0..d) |j| {
            const vf: f64 = @floatCast(row[j]);
            if (std.math.isFinite(vf)) {
                dst[j] += vf * vf;
                any_finite = true;
            }
        }
        if (any_finite) {
            count.* += 1;
        }
    }
}

inline fn clampFiniteNonNegF32(v: f64) f32 {
    if (!std.math.isFinite(v) or v <= 0.0) return 0.0;
    const max_f32: f64 = @floatCast(std.math.floatMax(f32));
    if (v >= max_f32) return std.math.floatMax(f32);
    return @floatCast(v);
}

inline fn clampFiniteSignedF32(v: f64) f32 {
    if (!std.math.isFinite(v) or v == 0.0) return 0.0;
    const max_f32: f64 = @floatCast(std.math.floatMax(f32));
    if (v >= max_f32) return std.math.floatMax(f32);
    if (v <= -max_f32) return -std.math.floatMax(f32);
    return @floatCast(v);
}

fn fillNormalizedF32(out: []f32, sum2: []const f64, count: u64) i32 {
    std.debug.assert(out.len == sum2.len and count > 0);
    const ncall_u64: u64 = @min(@max(@as(u64, 1), count), @as(u64, std.math.maxInt(i32)));
    const scale: f64 = if (count == ncall_u64)
        1.0
    else
        @as(f64, @floatFromInt(ncall_u64)) / @as(f64, @floatFromInt(count));
    for (out, sum2) |*dst, s2| {
        dst.* = clampFiniteNonNegF32(s2 * scale);
    }
    return @intCast(ncall_u64);
}

fn fillShrunkExpertF32(
    out: []f32,
    exp_sum2: []const f64,
    exp_cnt: u64,
    pool_sum2: []const f64,
    pool_cnt: u64,
    prior: f64,
) i32 {
    std.debug.assert(out.len == exp_sum2.len and exp_cnt > 0);
    const ncall_u64: u64 = @min(@max(@as(u64, 1), exp_cnt), @as(u64, std.math.maxInt(i32)));
    const ncall_f: f64 = @floatFromInt(ncall_u64);
    const cnt_f: f64 = @floatFromInt(exp_cnt);
    const use_shrink = (prior > 0.0 and pool_cnt > 0 and pool_sum2.len == out.len);
    if (use_shrink) {
        const inv_pool_cnt: f64 = 1.0 / @as(f64, @floatFromInt(pool_cnt));
        const inv_denom: f64 = 1.0 / (cnt_f + prior);
        for (0..out.len) |j| {
            const pool_mean = pool_sum2[j] * inv_pool_cnt;
            const eff_mean = (exp_sum2[j] + prior * pool_mean) * inv_denom;
            out[j] = clampFiniteNonNegF32(eff_mean * ncall_f);
        }
    } else {
        const scale = ncall_f / cnt_f;
        for (0..out.len) |j| {
            out[j] = clampFiniteNonNegF32(exp_sum2[j] * scale);
        }
    }
    return @intCast(ncall_u64);
}

const BufferedCrcFileWriter = struct {
    fd: std.c.fd_t,
    buf: [65536]u8 = undefined,
    pos: usize = 0,
    total_bytes: u64 = 0,
    crc: std.hash.Crc32 = std.hash.Crc32.init(),

    fn init(fd: std.c.fd_t) BufferedCrcFileWriter {
        return .{ .fd = fd };
    }

    fn writeAll(self: *BufferedCrcFileWriter, bytes: []const u8) Error!void {
        if (bytes.len == 0) return;
        self.crc.update(bytes);
        self.total_bytes += bytes.len;
        var rem = bytes;
        while (rem.len > 0) {
            const space = self.buf.len - self.pos;
            if (space == 0) {
                try self.flush();
                continue;
            }
            const take = @min(space, rem.len);
            @memcpy(self.buf[self.pos .. self.pos + take], rem[0..take]);
            self.pos += take;
            rem = rem[take..];
        }
    }

    fn writeIntLe(self: *BufferedCrcFileWriter, comptime T: type, value: T) Error!void {
        var tmp: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &tmp, value, .little);
        try self.writeAll(&tmp);
    }

    fn flush(self: *BufferedCrcFileWriter) Error!void {
        if (self.pos == 0) return;
        try writeFdExact(self.fd, self.buf[0..self.pos]);
        self.pos = 0;
    }
};

fn writeDatEntry(writer: *BufferedCrcFileWriter, name: []const u8, ncall: i32, vals: []const f32) Error!void {
    if (name.len == 0 or name.len > std.math.maxInt(i32)) return error.PathTooLong;
    if (vals.len > std.math.maxInt(i32)) return error.ValueCountOverflow;
    try writer.writeIntLe(i32, @intCast(name.len));
    try writer.writeAll(name);
    try writer.writeIntLe(i32, ncall);
    try writer.writeIntLe(i32, @intCast(vals.len));
    for (vals) |v| {
        const bits: u32 = @bitCast(v);
        try writer.writeIntLe(u32, bits);
    }
}

fn writeHessianEntry(
    writer: *BufferedCrcFileWriter,
    name: []const u8,
    dim: u32,
    ncall: u64,
    upper_sum: []const f32,
    row_scratch: []f32,
) Error!void {
    if (name.len == 0 or name.len > std.math.maxInt(u32)) return error.PathTooLong;
    if (dim == 0 or ncall == 0) return error.InvalidConfig;
    const tri_len = try upperTriLen(dim);
    std.debug.assert(upper_sum.len >= tri_len);
    std.debug.assert(row_scratch.len >= dim);

    try writer.writeIntLe(u32, @intCast(name.len));
    try writer.writeAll(name);
    try writer.writeIntLe(u32, dim);
    try writer.writeIntLe(u64, ncall);

    const d: usize = dim;
    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(ncall));
    var tri_idx: usize = 0;
    for (0..d) |i| {
        const row_len = d - i;
        // Diagonal entry (`j == i`) is strictly finite and `>= 0.0`.
        row_scratch[0] = clampFiniteNonNegF32(@as(f64, upper_sum[tri_idx]) * inv_n);
        // Off-diagonal entries (`j > i`) are finite and preserve sign.
        for (1..row_len) |k| {
            row_scratch[k] = clampFiniteSignedF32(@as(f64, upper_sum[tri_idx + k]) * inv_n);
        }
        tri_idx += row_len;

        if (comptime builtin.cpu.arch.endian() == .little) {
            try writer.writeAll(std.mem.sliceAsBytes(row_scratch[0..row_len]));
        } else {
            for (row_scratch[0..row_len]) |v| {
                const bits: u32 = @bitCast(v);
                try writer.writeIntLe(u32, bits);
            }
        }
    }
}

fn writeFdExact(fd: std.c.fd_t, src: []const u8) Error!void {
    var done: usize = 0;
    while (done < src.len) {
        const rc = std.c.write(fd, src.ptr + done, src.len - done);
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.WriteFailed;
        }
        if (rc == 0) return error.WriteFailed;
        done += @intCast(rc);
    }
}

fn pwriteFdExact(fd: std.c.fd_t, src: []const u8, offset: u64) Error!void {
    var done: usize = 0;
    while (done < src.len) {
        const rc = std.c.pwrite(fd, src.ptr + done, src.len - done, @intCast(offset + done));
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.WriteFailed;
        }
        if (rc == 0) return error.WriteFailed;
        done += @intCast(rc);
    }
}

fn writeFileAtomic(allocator: std.mem.Allocator, path: []const u8, data: []const u8) Error!void {
    const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0);
    defer allocator.free(path_z);
    const seq = g_tmp_seq.fetchAdd(1, .monotonic);
    const tmp_z = try std.fmt.allocPrintSentinel(allocator, "{s}.tmp.{d}.{d}", .{ path, std.c.getpid(), seq }, 0);
    defer allocator.free(tmp_z);

    const fd = std.c.open(
        tmp_z.ptr,
        .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true },
        @as(std.c.mode_t, 0o644),
    );
    if (fd < 0) return error.OpenFailed;
    var closed = false;
    errdefer {
        if (!closed) _ = std.c.close(fd);
        _ = std.c.unlink(tmp_z.ptr);
    }

    try writeFdExact(fd, data);
    _ = std.c.close(fd);
    closed = true;
    if (std.c.rename(tmp_z.ptr, path_z.ptr) != 0) return error.RenameFailed;
}

fn readFileAllAlloc(allocator: std.mem.Allocator, path: []const u8) Error![]u8 {
    if (path.len == 0) return error.PathTooLong;
    const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0);
    defer allocator.free(path_z);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);

    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(allocator);
    var chunk: [4096]u8 = undefined;
    while (true) {
        const rc = std.c.read(fd, &chunk, chunk.len);
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.ReadFailed;
        }
        if (rc == 0) break;
        try list.appendSlice(allocator, chunk[0..@intCast(rc)]);
    }
    return list.toOwnedSlice(allocator);
}

// ===========================================================================
// Unit Tests
// ===========================================================================

test "W35 ImatrixCollector: dense + MoE + Qwen4 GDN/QSA .dat wire format, shrinkage, non-finite guard, and zero HC entries" {
    const gpa = std.testing.allocator;

    const layers = [_]LayerSpec{
        // Layer 0: Qwen4 GDN + MoE + shared_expert (`o_proj.k = 6 != hidden_size = 4`).
        .{
            .attn_kind = .gdn,
            .attn_o_in_dim = 6,
            .has_gdn_ab_proj = true,
            .is_moe = true,
            .num_experts = 4,
            .moe_intermediate_size = 3,
            .shared_intermediate_size = 2,
        },
        // Layer 1: Qwen4 QSA + q_gate_proj + Dense FFN.
        .{
            .attn_kind = .qsa,
            .attn_o_in_dim = 4,
            .has_q_gate_proj = true,
            .is_moe = false,
            .dense_intermediate_size = 5,
        },
    };

    var ic = try ImatrixCollector.init(gpa, .{
        .hidden_size = 4,
        .layers = &layers,
        .collect_per_expert_ffn_in = true,
        .expert_shrinkage_prior = 4.0,
    });
    defer ic.deinit(gpa);

    // Layer 0 attention inputs (2 rows, plus 1 row containing NaN/Inf to verify safe skip).
    const l0_attn_in = [_]f16{
        @floatCast(1.0),   @floatCast(2.0),   @floatCast(-3.0), @floatCast(4.0),
        @floatCast(3.0),   @floatCast(0.0),   @floatCast(1.0),  @floatCast(-2.0),
        std.math.nan(f16), std.math.inf(f16), @floatCast(0.0),  std.math.nan(f16),
    };
    ic.recordAttnIn(0, &l0_attn_in, 3);
    // Row 2 has one finite value (0.0 at col 2), so 3 rows counted; NaN/Inf elements skipped.
    // Expected sums: [1+9, 4+0, 9+1+0, 16+4] = [10, 4, 10, 20], ncall = 3.

    const l0_o_in = [_]f16{
        @floatCast(1.0), @floatCast(2.0), @floatCast(3.0), @floatCast(4.0), @floatCast(5.0), @floatCast(6.0),
    };
    ic.recordAttnOIn(0, &l0_o_in, 1);

    // Layer 0 MoE FFN input (2 tokens).
    const l0_ffn_in = [_]f16{
        @floatCast(2.0), @floatCast(0.0), @floatCast(1.0), @floatCast(3.0), // tok 0: sq = [4, 0, 1, 9]
        @floatCast(0.0), @floatCast(4.0), @floatCast(1.0), @floatCast(1.0), // tok 1: sq = [0, 16, 1, 1]
    };
    ic.recordFfnIn(0, &l0_ffn_in, 2);
    // Pooled ffn_in mean = [2.0, 8.0, 1.0, 5.0].

    // Layer 0 shared expert down_proj input (2 tokens x shared_I=2).
    const l0_shared_down = [_]f16{
        @floatCast(2.0), @floatCast(3.0),
        @floatCast(4.0), @floatCast(1.0),
    };
    ic.recordSharedDownIn(0, &l0_shared_down, 2);

    // Layer 0 routed CSR: expert 0 gets tok 0 & tok 1 (count=2); expert 2 gets tok 1 (count=1); experts 1,3 unused.
    const uniq = [_]u32{ 0, 2 };
    const offs = [_]u32{ 0, 2, 3 };
    const tok_idx = [_]u32{ 0, 1, 1 };
    const inter_rows = [_]f16{
        // assignment 0 (e=0, tok=0): sq = [1, 4, 9]
        @floatCast(1.0), @floatCast(2.0), @floatCast(3.0),
        // assignment 1 (e=0, tok=1): sq = [9, 0, 1]
        @floatCast(3.0), @floatCast(0.0), @floatCast(1.0),
        // assignment 2 (e=2, tok=1): sq = [4, 16, 0]
        @floatCast(2.0), @floatCast(4.0), @floatCast(0.0),
    };
    ic.recordMoeRouted(0, &l0_ffn_in, 2, &uniq, &offs, &tok_idx, &inter_rows);
    // Pooled expert down: sum2 = [1+9+4, 4+0+16, 9+1+0] = [14, 20, 10], count = 3 -> mean = [14/3, 20/3, 10/3].

    // Layer 1 (QSA + q_gate_proj + Dense).
    const l1_attn_in = [_]f16{ @floatCast(1.0), @floatCast(1.0), @floatCast(2.0), @floatCast(2.0) };
    ic.recordAttnIn(1, &l1_attn_in, 1);
    ic.recordAttnOIn(1, &l1_attn_in, 1);
    ic.recordFfnIn(1, &l1_attn_in, 1);
    const l1_dense_down = [_]f16{ @floatCast(1.0), @floatCast(2.0), @floatCast(3.0), @floatCast(4.0), @floatCast(5.0) };
    ic.recordDenseDownIn(1, &l1_dense_down, 1);

    // Final LM head.
    const lm_in = [_]f16{ @floatCast(0.5), @floatCast(1.5), @floatCast(2.5), @floatCast(3.5) };
    ic.recordLmHeadIn(&lm_in, 1);
    ic.notePrompt(2);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dat_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/test_imatrix.dat", .{tmp.sub_path});
    defer gpa.free(dat_path);
    const meta_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/test_imatrix.meta.json", .{tmp.sub_path});
    defer gpa.free(meta_path);

    const summary = try ic.writeDatFile(gpa, dat_path);
    try ic.writeSummaryJson(gpa, meta_path, summary);

    // Expected entry count:
    // L0: 6 (GDN q/k/v/g/a/b) + 1 (linear_attn.o_proj) + 1 (mlp.gate) + 2 (shared gate/up)
    //     + 1 (ffn_gate_up_exps) + 1 (shared down) + 1 (ffn_down_exps) + 2*3 (experts 0 & 2) = 19
    // L1: 4 (self_attn q/k/v/q_gate) + 1 (self_attn.o_proj) + 2 (mlp gate/up) + 1 (mlp down) = 8
    // Global: 1 (lm_head)
    // Total = 28.
    try std.testing.expectEqual(@as(u32, 28), summary.entries_written);
    try std.testing.expectEqual(@as(u64, 1), summary.prompts_processed);
    try std.testing.expectEqual(@as(u64, 2), summary.tokens_processed);
    try std.testing.expectEqual(@as(u32, 2), summary.expert_entries_written);
    try std.testing.expectEqual(@as(u64, 4), summary.total_experts);

    const raw = try readFileAllAlloc(gpa, dat_path);
    defer gpa.free(raw);
    try std.testing.expectEqual(@as(u64, raw.len), summary.bytes_written);
    try std.testing.expectEqual(amf.crc32(raw), summary.crc32);

    const parsed = try parseDatBytes(gpa, raw);
    defer freeParsedDatEntries(gpa, parsed);
    try std.testing.expectEqual(@as(usize, 28), parsed.len);

    var found_e2_down = false;
    var found_e2_gate = false;
    var found_l0_a_proj = false;
    var found_l1_q_gate = false;
    var found_lm_head = false;

    for (parsed) |entry| {
        // ADR-0035: NEVER emit `attn_hc`, `mlp_hc`, or `hc_mixer`.
        try std.testing.expect(std.mem.indexOf(u8, entry.name, "attn_hc") == null);
        try std.testing.expect(std.mem.indexOf(u8, entry.name, "mlp_hc") == null);
        try std.testing.expect(std.mem.indexOf(u8, entry.name, "hc_mixer") == null);
        try std.testing.expect(entry.ncall >= 1);
        for (entry.values) |v| {
            try std.testing.expect(std.math.isFinite(v));
            try std.testing.expect(v >= 0.0);
        }

        if (std.mem.eql(u8, entry.name, "layers.0.linear_attn.a_proj.weight")) {
            found_l0_a_proj = true;
            try std.testing.expectEqual(@as(i32, 3), entry.ncall);
            try std.testing.expectApproxEqAbs(@as(f32, 10.0 / 3.0), entry.values[0] / @as(f32, @floatFromInt(entry.ncall)), 1e-4);
            try std.testing.expectApproxEqAbs(@as(f32, 4.0 / 3.0), entry.values[1] / @as(f32, @floatFromInt(entry.ncall)), 1e-4);
            try std.testing.expectApproxEqAbs(@as(f32, 10.0 / 3.0), entry.values[2] / @as(f32, @floatFromInt(entry.ncall)), 1e-4);
            try std.testing.expectApproxEqAbs(@as(f32, 20.0 / 3.0), entry.values[3] / @as(f32, @floatFromInt(entry.ncall)), 1e-4);
        } else if (std.mem.eql(u8, entry.name, "layers.0.mlp.experts.2.down_proj.weight")) {
            found_e2_down = true;
            try std.testing.expectEqual(@as(i32, 1), entry.ncall);
            // Empirical-Bayes shrinkage with prior=4.0, cnt=1:
            // eff_mean[j] = (exp_sum2[j] + 4 * pool_mean[j]) / (1 + 4)
            const exp_s2 = [3]f64{ 4.0, 16.0, 0.0 };
            const pool_m = [3]f64{ 14.0 / 3.0, 20.0 / 3.0, 10.0 / 3.0 };
            for (0..3) |j| {
                const want: f32 = @floatCast((exp_s2[j] + 4.0 * pool_m[j]) / 5.0);
                const got: f32 = entry.values[j] / @as(f32, @floatFromInt(entry.ncall));
                try std.testing.expectApproxEqAbs(want, got, 1e-4);
            }
        } else if (std.mem.eql(u8, entry.name, "layers.0.mlp.experts.2.gate_proj.weight")) {
            found_e2_gate = true;
            try std.testing.expectEqual(@as(i32, 1), entry.ncall);
            // Expert 2 saw tok 1: sq = [0, 16, 1, 1]; pooled ffn_in mean = [2, 8, 1, 5].
            const exp_s2 = [4]f64{ 0.0, 16.0, 1.0, 1.0 };
            const pool_m = [4]f64{ 2.0, 8.0, 1.0, 5.0 };
            for (0..4) |j| {
                const want: f32 = @floatCast((exp_s2[j] + 4.0 * pool_m[j]) / 5.0);
                const got: f32 = entry.values[j] / @as(f32, @floatFromInt(entry.ncall));
                try std.testing.expectApproxEqAbs(want, got, 1e-4);
            }
        } else if (std.mem.eql(u8, entry.name, "layers.1.self_attn.q_gate_proj.weight")) {
            found_l1_q_gate = true;
        } else if (std.mem.eql(u8, entry.name, "lm_head.weight")) {
            found_lm_head = true;
            try std.testing.expectApproxEqAbs(@as(f32, 0.25), entry.values[0], 1e-4);
            try std.testing.expectApproxEqAbs(@as(f32, 12.25), entry.values[3], 1e-4);
        }
    }

    try std.testing.expect(found_l0_a_proj);
    try std.testing.expect(found_e2_down);
    try std.testing.expect(found_e2_gate);
    try std.testing.expect(found_l1_q_gate);
    try std.testing.expect(found_lm_head);

    // Verify metadata JSON was written and parses cleanly.
    const meta_raw = try readFileAllAlloc(gpa, meta_path);
    defer gpa.free(meta_raw);
    try std.testing.expect(std.mem.indexOf(u8, meta_raw, "\"entries_written\": 28") != null);
}

test "W35 Stage 3B Hessian: zero extra allocation when collect_hessian == false" {
    const gpa = std.testing.allocator;
    const layers = [_]LayerSpec{
        .{
            .attn_kind = .gdn,
            .attn_o_in_dim = 4096,
            .is_moe = true,
            .num_experts = 4,
            .moe_intermediate_size = 16,
            .shared_intermediate_size = 16,
        },
        .{
            .attn_kind = .qsa,
            .attn_o_in_dim = 32,
            .is_moe = false,
            .dense_intermediate_size = 64,
        },
    };

    var ic_off = try ImatrixCollector.init(gpa, .{
        .hidden_size = 32,
        .layers = &layers,
    });
    defer ic_off.deinit(gpa);

    try std.testing.expect(!ic_off.hessian_enabled);
    try std.testing.expectEqual(@as(u64, 0), ic_off.hessianAllocatedBytes());
    try std.testing.expectEqual(@as(usize, 0), ic_off.layer_hessians.len);
    try std.testing.expectEqual(@as(usize, 0), ic_off.lm_head_hess.len);
    try std.testing.expectEqual(@as(usize, 0), ic_off.hessian_scratch_mat.len);
    try std.testing.expectEqual(@as(usize, 0), ic_off.hessian_scratch_rows.len);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const ahes_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/disabled.ahes", .{tmp.sub_path});
    defer gpa.free(ahes_path);
    try std.testing.expectError(error.HessianNotEnabled, ic_off.writeHessianFile(gpa, ahes_path));

    // Enabling Hessian later allocates strictly positive Hessian storage and rejects double-enable.
    const base_bytes = ic_off.totalAllocatedBytes();
    try ic_off.enableHessian(gpa, 64);
    try std.testing.expect(ic_off.hessian_enabled);
    try std.testing.expect(ic_off.hessianAllocatedBytes() > 0);
    try std.testing.expectEqual(base_bytes + ic_off.hessianAllocatedBytes(), ic_off.totalAllocatedBytes());
    // Oversized L0 `attn_o_in_dim = 4096 > 64` must have been skipped (0 allocated floats).
    try std.testing.expectEqual(@as(usize, 0), ic_off.layer_hessians[0].attn_o_in.len);
    try std.testing.expectError(error.InvalidConfig, ic_off.enableHessian(gpa, 64));
}

test "W35 Stage 3B Hessian: exact cblas_ssyrk (1/N) X^T X, multi-batch, dense+MoE diagonal parity, and AMHES001 CRC" {
    const gpa = std.testing.allocator;

    const layers = [_]LayerSpec{
        // Layer 0: GDN + MoE + shared_expert; `attn_o_in_dim = 12` deliberately exceeds `hessian_max_dim = 8`.
        .{
            .attn_kind = .gdn,
            .attn_o_in_dim = 12,
            .has_gdn_ab_proj = true,
            .is_moe = true,
            .num_experts = 4,
            .moe_intermediate_size = 5,
            .shared_intermediate_size = 3,
        },
        // Layer 1: QSA + Dense FFN; all dims `<= 8` so all Hessians are collected.
        .{
            .attn_kind = .qsa,
            .attn_o_in_dim = 6,
            .has_q_gate_proj = true,
            .is_moe = false,
            .dense_intermediate_size = 7,
        },
    };

    var ic = try ImatrixCollector.init(gpa, .{
        .hidden_size = 4,
        .layers = &layers,
        .collect_hessian = true,
        .hessian_max_dim = 8,
    });
    defer ic.deinit(gpa);

    // 1. Multi-batch (> HESSIAN_ROW_BATCH=64) deterministic rows with negative values + NaN/Inf row
    //    to verify batch chunking, sign preservation on off-diagonals, and non-finite skipping.
    const n_rows: usize = 83;
    const h: usize = 4;
    var l0_attn_rows = try gpa.alloc(f16, n_rows * h);
    defer gpa.free(l0_attn_rows);
    var ref_h0: [h * h]f64 = @splat(0.0);
    var ref_n0: u64 = 0;
    for (0..n_rows) |r| {
        if (r == 17) {
            // All-non-finite row: must be completely dropped (neither imatrix nor hessian count increments).
            for (0..h) |j| l0_attn_rows[r * h + j] = std.math.nan(f16);
            continue;
        }
        var row_vals: [h]f64 = undefined;
        for (0..h) |j| {
            if (r == 41 and j == 2) {
                l0_attn_rows[r * h + j] = std.math.inf(f16);
                row_vals[j] = 0.0;
            } else {
                const raw_f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((r * 7 + j * 13) % 19)) - 9)) * 0.25;
                const val_f16: f16 = @floatCast(raw_f);
                l0_attn_rows[r * h + j] = val_f16;
                row_vals[j] = @floatCast(val_f16);
            }
        }
        for (0..h) |i| {
            for (0..h) |j| {
                ref_h0[i * h + j] += row_vals[i] * row_vals[j];
            }
        }
        ref_n0 += 1;
    }
    ic.recordAttnIn(0, l0_attn_rows, @intCast(n_rows));

    // Oversized L0 attn_o_in (dim = 12 > hessian_max_dim = 8): recorded into imatrix, skipped for Hessian.
    const l0_o = [_]f16{
        @floatCast(1.0),  @floatCast(-2.0), @floatCast(0.5),  @floatCast(1.5),
        @floatCast(-0.5), @floatCast(2.0),  @floatCast(-1.0), @floatCast(0.25),
        @floatCast(3.0),  @floatCast(-1.5), @floatCast(0.75), @floatCast(-0.25),
    };
    ic.recordAttnOIn(0, &l0_o, 1);

    // L0 MoE FFN input (3 rows, negative + positive so off-diagonals have mixed signs).
    const l0_ffn = [_]f16{
        @floatCast(1.5),  @floatCast(-2.0), @floatCast(0.5),  @floatCast(-1.0),
        @floatCast(-1.0), @floatCast(3.0),  @floatCast(-1.5), @floatCast(2.0),
        @floatCast(0.5),  @floatCast(-0.5), @floatCast(2.5),  @floatCast(-0.25),
    };
    ic.recordFfnIn(0, &l0_ffn, 3);

    // L0 shared expert down_proj input (2 rows x shared_I = 3).
    const l0_sh = [_]f16{
        @floatCast(2.0),  @floatCast(-1.5), @floatCast(0.5),
        @floatCast(-1.0), @floatCast(2.5),  @floatCast(-2.0),
    };
    ic.recordSharedDownIn(0, &l0_sh, 2);

    // L0 MoE routed expert down_proj inputs (70 assignments > HESSIAN_ROW_BATCH=64 to test MoE batching!).
    const n_assign: usize = 70;
    const moe_i: usize = 5;
    var tok_idx = try gpa.alloc(u32, n_assign);
    defer gpa.free(tok_idx);
    var inter_rows = try gpa.alloc(f16, n_assign * moe_i);
    defer gpa.free(inter_rows);
    var ref_moe_down: [moe_i * moe_i]f64 = @splat(0.0);
    for (0..n_assign) |a| {
        tok_idx[a] = @intCast(a % 3);
        var rv: [moe_i]f64 = undefined;
        for (0..moe_i) |j| {
            const rf: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((a * 5 + j * 11) % 17)) - 8)) * 0.25;
            const vf16: f16 = @floatCast(rf);
            inter_rows[a * moe_i + j] = vf16;
            rv[j] = @floatCast(vf16);
        }
        for (0..moe_i) |i| {
            for (0..moe_i) |j| {
                ref_moe_down[i * moe_i + j] += rv[i] * rv[j];
            }
        }
    }
    const uniq = [_]u32{ 0, 2 };
    const offs = [_]u32{ 0, 40, @intCast(n_assign) };
    ic.recordMoeRouted(0, &l0_ffn, 3, &uniq, &offs, tok_idx, inter_rows);

    // Layer 1 (QSA + Dense FFN).
    const l1_attn = [_]f16{
        @floatCast(1.0),  @floatCast(-1.0), @floatCast(2.0),  @floatCast(-0.5),
        @floatCast(-2.0), @floatCast(1.5),  @floatCast(-0.5), @floatCast(1.0),
    };
    ic.recordAttnIn(1, &l1_attn, 2);
    const l1_o = [_]f16{
        @floatCast(0.5), @floatCast(-1.5), @floatCast(1.0), @floatCast(-0.5), @floatCast(2.0), @floatCast(-1.0),
    };
    ic.recordAttnOIn(1, &l1_o, 1);
    ic.recordFfnIn(1, &l1_attn, 2);
    const l1_down = [_]f16{
        @floatCast(1.0),  @floatCast(-2.0), @floatCast(0.5),  @floatCast(1.5), @floatCast(-0.5), @floatCast(2.0),  @floatCast(-1.0),
        @floatCast(-1.5), @floatCast(0.5),  @floatCast(-2.0), @floatCast(1.0), @floatCast(2.5),  @floatCast(-1.0), @floatCast(0.25),
    };
    ic.recordDenseDownIn(1, &l1_down, 2);

    // Final LM head.
    const lm_in = [_]f16{
        @floatCast(0.5),  @floatCast(-1.5), @floatCast(2.5), @floatCast(-3.5),
        @floatCast(-1.0), @floatCast(2.0),  @floatCast(0.5), @floatCast(1.0),
    };
    ic.recordLmHeadIn(&lm_in, 2);
    ic.notePrompt(5);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dat_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/stage3b.dat", .{tmp.sub_path});
    defer gpa.free(dat_path);
    const ahes_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/stage3b.ahes", .{tmp.sub_path});
    defer gpa.free(ahes_path);

    const dat_sum = try ic.writeDatFile(gpa, dat_path);
    _ = dat_sum;
    const hes_sum = try ic.writeHessianFile(gpa, ahes_path);

    // Expected emitted entries:
    // L0: linear_attn.q_proj (4), ffn_gate_up_exps (4), shared_expert.down_proj (3), ffn_down_exps (5) = 4
    //     (linear_attn.o_proj dim=12 > 8 skipped -> skipped_oversized = 1)
    // L1: self_attn.q_proj (4), self_attn.o_proj (6), mlp.gate_proj (4), mlp.down_proj (7) = 4
    // Global: lm_head.weight (4) = 1
    // Total = 9 entries, 1 skipped.
    try std.testing.expectEqual(@as(u32, 9), hes_sum.entries_written);
    try std.testing.expectEqual(@as(u32, 1), hes_sum.skipped_oversized);
    try std.testing.expectEqual(@as(u64, 1), hes_sum.prompts_processed);
    try std.testing.expectEqual(@as(u64, 5), hes_sum.tokens_processed);

    // Verify raw AMHES001 header bytes & exact payload CRC-32.
    const raw_ahes = try readFileAllAlloc(gpa, ahes_path);
    defer gpa.free(raw_ahes);
    try std.testing.expectEqual(@as(u64, raw_ahes.len), hes_sum.bytes_written);
    try std.testing.expectEqualStrings("AMHES001", raw_ahes[0..8]);
    try std.testing.expectEqual(@as(u32, 1), std.mem.readInt(u32, raw_ahes[8..12], .little));
    try std.testing.expectEqual(@as(u32, 9), std.mem.readInt(u32, raw_ahes[12..16], .little));
    try std.testing.expectEqual(@as(u32, 0), std.mem.readInt(u32, raw_ahes[16..20], .little));
    const hdr_crc = std.mem.readInt(u32, raw_ahes[20..24], .little);
    try std.testing.expectEqual(amf.crc32(raw_ahes[24..]), hdr_crc);
    try std.testing.expectEqual(hdr_crc, hes_sum.payload_crc32);

    const parsed_hes = try parseHessianBytes(gpa, raw_ahes);
    defer freeParsedHessianEntries(gpa, parsed_hes);
    try std.testing.expectEqual(@as(usize, 9), parsed_hes.len);

    const parsed_dat = try parseDatFile(gpa, dat_path);
    defer freeParsedDatEntries(gpa, parsed_dat);

    var saw_neg_offdiag = false;
    var checked_l0_attn = false;
    var checked_l0_moe_down = false;

    for (parsed_hes) |he| {
        // ADR-0035: NEVER emit `attn_hc`, `mlp_hc`, or `hc_mixer`.
        try std.testing.expect(std.mem.indexOf(u8, he.name, "attn_hc") == null);
        try std.testing.expect(std.mem.indexOf(u8, he.name, "mlp_hc") == null);
        try std.testing.expect(std.mem.indexOf(u8, he.name, "hc_mixer") == null);

        // Every Hessian entry must match its corresponding `.dat` entry's `ncall` and diagonal `E[x_j^2]`.
        var matched_dat = false;
        for (parsed_dat) |de| {
            if (std.mem.eql(u8, de.name, he.name)) {
                matched_dat = true;
                try std.testing.expectEqual(@as(u64, @intCast(de.ncall)), he.ncall);
                try std.testing.expectEqual(@as(usize, he.dim), de.values.len);
                const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(de.ncall));
                for (0..he.dim) |j| {
                    const imat_mean = de.values[j] * inv_n;
                    try std.testing.expectApproxEqAbs(imat_mean, he.at(j, j), 1e-5);
                }
                break;
            }
        }
        try std.testing.expect(matched_dat);

        for (0..he.dim) |i| {
            for (i + 1..he.dim) |j| {
                if (he.at(i, j) < 0.0) saw_neg_offdiag = true;
            }
        }

        // Exact analytical H = (1/N) X^T X check (max_abs < 1e-5) for multi-batch attn_in & MoE down.
        if (std.mem.eql(u8, he.name, "layers.0.linear_attn.q_proj.weight")) {
            checked_l0_attn = true;
            try std.testing.expectEqual(ref_n0, he.ncall);
            try std.testing.expectEqual(@as(u32, 4), he.dim);
            for (0..h) |i| {
                for (i..h) |j| {
                    const want: f32 = @floatCast(ref_h0[i * h + j] / @as(f64, @floatFromInt(ref_n0)));
                    try std.testing.expectApproxEqAbs(want, he.at(i, j), 1e-5);
                }
            }
        } else if (std.mem.eql(u8, he.name, "layers.0.ffn_down_exps.weight")) {
            checked_l0_moe_down = true;
            try std.testing.expectEqual(@as(u64, n_assign), he.ncall);
            try std.testing.expectEqual(@as(u32, 5), he.dim);
            for (0..moe_i) |i| {
                for (i..moe_i) |j| {
                    const want: f32 = @floatCast(ref_moe_down[i * moe_i + j] / @as(f64, @floatFromInt(n_assign)));
                    try std.testing.expectApproxEqAbs(want, he.at(i, j), 1e-5);
                }
            }
        }
    }
    try std.testing.expect(saw_neg_offdiag);
    try std.testing.expect(checked_l0_attn);
    try std.testing.expect(checked_l0_moe_down);

    // Corruption rejection checks.
    const corrupt = try gpa.dupe(u8, raw_ahes);
    defer gpa.free(corrupt);
    corrupt[corrupt.len - 1] ^= 0x01;
    try std.testing.expectError(error.CrcMismatch, parseHessianBytes(gpa, corrupt));

    // Bad magic / version / reserved / truncation / trailing byte.
    const bad_magic = try gpa.dupe(u8, raw_ahes);
    defer gpa.free(bad_magic);
    bad_magic[0] = 'X';
    try std.testing.expectError(error.InvalidFormat, parseHessianBytes(gpa, bad_magic));

    const bad_ver = try gpa.dupe(u8, raw_ahes);
    defer gpa.free(bad_ver);
    std.mem.writeInt(u32, bad_ver[8..12], 2, .little);
    try std.testing.expectError(error.InvalidFormat, parseHessianBytes(gpa, bad_ver));

    const bad_res = try gpa.dupe(u8, raw_ahes);
    defer gpa.free(bad_res);
    std.mem.writeInt(u32, bad_res[16..20], 1, .little);
    try std.testing.expectError(error.InvalidFormat, parseHessianBytes(gpa, bad_res));

    try std.testing.expectError(error.InvalidFormat, parseHessianBytes(gpa, raw_ahes[0..23]));

    // Negative diagonal even with recomputed valid CRC must be rejected.
    const neg_diag = try gpa.dupe(u8, raw_ahes);
    defer gpa.free(neg_diag);
    const first_name_len = std.mem.readInt(u32, neg_diag[24..28], .little);
    const first_val_off: usize = 24 + 4 + first_name_len + 12;
    std.mem.writeInt(u32, neg_diag[first_val_off..][0..4], @bitCast(@as(f32, -1.0)), .little);
    std.mem.writeInt(u32, neg_diag[20..24], amf.crc32(neg_diag[24..]), .little);
    try std.testing.expectError(error.InvalidFormat, parseHessianBytes(gpa, neg_diag));

    // Verify `reset()` clears Hessian state cleanly.
    ic.reset();
    const empty_ahes = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/empty.ahes", .{tmp.sub_path});
    defer gpa.free(empty_ahes);
    const empty_sum = try ic.writeHessianFile(gpa, empty_ahes);
    try std.testing.expectEqual(@as(u32, 0), empty_sum.entries_written);
    try std.testing.expectEqual(@as(u64, HESSIAN_HEADER_BYTES), empty_sum.bytes_written);
    const empty_parsed = try parseHessianFile(gpa, empty_ahes);
    defer freeParsedHessianEntries(gpa, empty_parsed);
    try std.testing.expectEqual(@as(usize, 0), empty_parsed.len);
}
