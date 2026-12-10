//! Native ViT vision sidecar binding/conditioning (`prefillMultimodal`) and `W30` zero-flush GPU LoRA/DoRA routing & calibration.

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const page = @import("../../mem/page.zig");
const budget_mod = @import("../../mem/budget.zig");
const arena_mod = @import("../../mem/arena.zig");
const vision_cache_mod = @import("../../mem/vision_cache.zig");
const quant = @import("../../quant/spec.zig");
const quant_ref = @import("../../quant/formats.zig");
const amf = @import("../../format/amf.zig");
const hybrid = @import("../../gpu/hybrid.zig");
const lora_gpu = @import("../../gpu/lora_gpu.zig");
const sysinfo = @import("../../platform/sysinfo.zig");
const chip_profile_mod = @import("../../platform/chip_profile.zig");
const qwen3 = @import("../qwen3.zig");
const lora = @import("../lora.zig");
const vision_mod = @import("../../gpu/vision.zig");
const vmstat = @import("../../platform/vmstat.zig");

const model_types_mod = @import("model_types.zig");
const exec_wide_mod = @import("exec_wide.zig");
const disk_prefix = @import("disk_prefix.zig");

const GraphLoadError = model_types_mod.GraphLoadError;
const WeightShard = model_types_mod.WeightShard;
const VisionPatchEmbedWeights = model_types_mod.VisionPatchEmbedWeights;
const GraphVisionState = model_types_mod.GraphVisionState;
const GraphModel = model_types_mod.GraphModel;
const MultimodalPreallocOptions = GraphModel.MultimodalPreallocOptions;
const MultimodalPrefillOptions = GraphModel.MultimodalPrefillOptions;
const MultimodalPrefillResult = GraphModel.MultimodalPrefillResult;
const MultimodalPrefillError = GraphModel.MultimodalPrefillError;
const MultimodalScratchCache = GraphModel.MultimodalScratchCache;
const VisualEmbedOverride = GraphModel.VisualEmbedOverride;
pub fn baseModelShape(self: *const GraphModel) lora.BaseModelShape {
    return .{
        .num_layers = self.config.num_hidden_layers,
        .hidden_size = self.config.hidden_size,
        .q_dim = self.config.qDim(),
        .kv_dim = self.config.kvDim(),
        .intermediate_size = self.config.intermediate_size,
        .flexible_dims = true,
    };
}

pub fn baseLoraShape(self: *const GraphModel) lora.BaseModelShape {
    return self.baseModelShape();
}

/// Attaches a non-owning preallocated `LoraRegistry` (`W30`), lazily initializing
/// zero-copy `GpuLoraPipelines` and `GpuLoraWorkspace` bound to `reg.poolSlice()`.
/// Passing `null` detaches the registry and frees the GPU LoRA workspace immediately.
pub fn attachLoraRegistry(
    self: *GraphModel,
    reg: ?*lora.LoraRegistry,
) (lora_gpu.WorkspaceInitError || metal.Error || error{DimensionMismatch})!void {
    if (reg == null) {
        if (self.lora_ws) |*ws| {
            ws.deinit(self.compute);
            self.lora_ws = null;
        }
        self.lora_registry = null;
        self.active_lora_slot = lora.NO_ADAPTER;
        return;
    }
    const r = reg.?;
    try self.validateLoraAdapters(r);
    if (self.lora_registry == r) {
        if (self.lora_ws) |*ws| {
            const ps = r.poolSlice();
            if (ws.pool_base_ptr == ps.ptr and ws.pool_len == ps.len) {
                return;
            }
        }
    }
    if (self.lora_ws) |*ws| {
        ws.deinit(self.compute);
        self.lora_ws = null;
    }
    if (self.lora_pipes == null) {
        self.lora_pipes = try lora_gpu.GpuLoraPipelines.init(self.device, self.library);
    }
    const lora_max_rows: u32 = @max(@as(u32, 64), @max(self.max_tree_nodes, self.wide_prefill_max_tokens));
    self.lora_ws = try lora_gpu.GpuLoraWorkspace.init(self.device, self.compute, r, .{
        .max_rows = lora_max_rows,
        .desc_staging_bytes_per_frame = 512 * 1024,
        .row_slots_per_frame = 16384,
        .frames_in_flight = metal.MAX_FRAMES_IN_FLIGHT,
        .wired_budget = null,
    });
    self.lora_registry = r;
    self.active_lora_slot = lora.NO_ADAPTER;
}

pub fn setActiveLoraSlot(self: *GraphModel, slot: u32) void {
    self.active_lora_slot = slot;
}

/// Activates a loaded LoRA adapter by name (or `"<base>:<adapter>"` selector),
/// or disables LoRA (`NO_ADAPTER`, bit-exact base model) when `name` is `null` or empty.
pub fn setActiveLoraAdapter(self: *GraphModel, name: ?[]const u8) lora.LoraError!void {
    const raw = name orelse {
        self.active_lora_slot = lora.NO_ADAPTER;
        return;
    };
    if (raw.len == 0) {
        self.active_lora_slot = lora.NO_ADAPTER;
        return;
    }
    const reg = self.lora_registry orelse return error.AdapterNotFound;
    if (reg.findSlotByName(raw)) |slot_id| {
        self.active_lora_slot = slot_id;
        return;
    }
    if (std.mem.indexOfScalar(u8, raw, ':') != null) {
        self.active_lora_slot = (try reg.resolveModelSelector(raw)) orelse lora.NO_ADAPTER;
        return;
    }
    return error.AdapterNotFound;
}

/// Parses `"<base>:<adapter>"` and sets the active LoRA slot (`NO_ADAPTER` for plain `"<base>"`).
pub fn selectModelAdapter(self: *GraphModel, model_selector: []const u8) lora.LoraError!void {
    const sel = lora.parseModelSelector(model_selector);
    if (sel.adapter == null) {
        self.active_lora_slot = lora.NO_ADAPTER;
        return;
    }
    const reg = self.lora_registry orelse return error.AdapterNotFound;
    self.active_lora_slot = (try reg.resolveModelSelector(model_selector)) orelse lora.NO_ADAPTER;
}

pub inline fn hasActiveLora(self: *const GraphModel) bool {
    const reg = self.lora_registry orelse return false;
    return self.lora_pipes != null and self.lora_ws != null and
        reg.activeAdapterCount() > 0 and self.active_lora_slot != lora.NO_ADAPTER;
}

pub inline fn hasActiveLoraFor(self: *const GraphModel, layer_idx: usize, target: lora.TargetProjection) bool {
    if (!self.hasActiveLora()) return false;
    return self.lora_registry.?.pairAt(self.active_lora_slot, layer_idx, target) != null;
}

pub inline fn hasActiveLoraMask(self: *const GraphModel, layer_idx: usize, mask: u32) bool {
    if (!self.hasActiveLora()) return false;
    return self.lora_registry.?.slotTargetsLayerMask(self.active_lora_slot, layer_idx, mask);
}

pub inline fn hasActiveDoraFor(self: *const GraphModel, layer_idx: usize, target: lora.TargetProjection) bool {
    if (!self.hasActiveLora()) return false;
    const pair = self.lora_registry.?.pairAt(self.active_lora_slot, layer_idx, target) orelse return false;
    return pair.use_dora and pair.dora_row_scale_f32 != null;
}

pub inline fn beginLoraFrame(self: *GraphModel, frame_slot: u32) void {
    if (self.lora_ws) |*ws| ws.beginFrame(frame_slot);
}

pub fn encodeLoraSingle(
    self: *GraphModel,
    frame: *metal.Compute.Frame,
    layer_idx: usize,
    target: lora.TargetProjection,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    m: u32,
    k: u32,
    n: u32,
    insert_barrier_before: bool,
) lora_gpu.EncodeError!bool {
    if (!self.hasActiveLora()) return false;
    const reg = self.lora_registry.?;
    const pipes = self.lora_pipes.?;
    const ws = &(self.lora_ws.?);
    return pipes.encodeSingleAdapterProjection(frame, ws, reg, self.active_lora_slot, layer_idx, target, .{
        .x = x,
        .y = y,
        .m = m,
        .k = k,
        .n = n,
        .x_dtype = .f16,
        .y_dtype = .f16,
        .insert_barrier_before = insert_barrier_before,
    });
}

pub fn encodeLoraBatch(
    self: *GraphModel,
    frame: *metal.Compute.Frame,
    batch_lora_slots: []const u32,
    layer_idx: usize,
    target: lora.TargetProjection,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    m: u32,
    k: u32,
    n: u32,
    insert_barrier_before: bool,
) lora_gpu.EncodeError!bool {
    const reg = self.lora_registry orelse return false;
    if (self.lora_pipes == null or self.lora_ws == null or reg.activeAdapterCount() == 0) return false;
    const pipes = self.lora_pipes.?;
    const ws = &(self.lora_ws.?);
    return pipes.encodeBatchProjection(frame, ws, reg, batch_lora_slots, layer_idx, target, .{
        .x = x,
        .y = y,
        .m = m,
        .k = k,
        .n = n,
        .x_dtype = .f16,
        .y_dtype = .f16,
        .insert_barrier_before = insert_barrier_before,
    });
}

pub fn findBaseLinearBinding(
    self: *const GraphModel,
    layer_idx: usize,
    target: lora.TargetProjection,
) ?qwen3.LinearBinding {
    if (self.m82) |rt| {
        return rt.baseLinearBindingForLora(layer_idx, target);
    }
    if (layer_idx >= self.layers.len) return null;
    const layer = &self.layers[layer_idx];
    return switch (target) {
        .q_proj => switch (layer.attn) {
            .gqa => |gqa| gqa.q_proj,
            .qsa => |qsa| qsa.q_proj,
            .swa => |swa| swa.q_proj,
            .gdn => |g| g.q_proj,
            .kda => |kda| kda.q_proj,
            .mla_csa2, .mla_dsa, .ds_v41_mla => null,
        },
        .k_proj => switch (layer.attn) {
            .gqa => |gqa| gqa.k_proj,
            .qsa => |qsa| qsa.k_proj,
            .swa => |swa| swa.k_proj,
            .gdn => |g| g.k_proj,
            .kda => |kda| kda.k_proj,
            .mla_csa2, .mla_dsa, .ds_v41_mla => null,
        },
        .v_proj => switch (layer.attn) {
            .gqa => |gqa| gqa.v_proj,
            .qsa => |qsa| qsa.v_proj,
            .swa => |swa| swa.v_proj,
            .gdn => |g| g.v_proj,
            .kda => |kda| kda.v_proj,
            .mla_csa2, .mla_dsa, .ds_v41_mla => null,
        },
        .o_proj => switch (layer.attn) {
            .gqa => |gqa| gqa.o_proj,
            .qsa => |qsa| qsa.o_proj,
            .swa => |swa| swa.o_proj,
            .gdn => |g| g.o_proj,
            .kda => |kda| kda.o_proj,
            .mla_csa2 => |mla| mla.o_proj,
            .mla_dsa => |mla| mla.o_proj,
            .ds_v41_mla => |ds| ds.wo_b,
        },
        .gate_attn => switch (layer.attn) {
            .gdn => |g| g.g_proj,
            .gqa => |gqa| gqa.q_gate_proj,
            .qsa => |qsa| qsa.q_gate_proj,
            .kda => |kda| kda.g_proj,
            .mla_dsa => |mla| mla.g_proj,
            else => null,
        },
        .q_a_proj => switch (layer.attn) {
            .mla_csa2 => |mla| mla.q_a_proj,
            .mla_dsa => |mla| mla.q_a_proj,
            .ds_v41_mla => |ds| ds.wq_a,
            else => null,
        },
        .q_b_proj => switch (layer.attn) {
            .mla_csa2 => |mla| mla.q_b_proj,
            .mla_dsa => |mla| mla.q_b_proj,
            .ds_v41_mla => |ds| ds.wq_b,
            else => null,
        },
        .kv_a_proj => switch (layer.attn) {
            .mla_csa2 => |mla| mla.kv_a_proj,
            .mla_dsa => |mla| mla.kv_a_proj,
            .ds_v41_mla => |ds| ds.wkv,
            else => null,
        },
        .kv_b_proj => switch (layer.attn) {
            .mla_dsa => |mla| mla.kv_b_proj,
            else => null,
        },
        .b_proj => switch (layer.attn) {
            .kda => |kda| kda.b_proj,
            else => null,
        },
        .f_a_proj => switch (layer.attn) {
            .kda => |kda| kda.f_a_proj,
            else => null,
        },
        .f_b_proj => switch (layer.attn) {
            .kda => |kda| kda.f_b_proj,
            else => null,
        },
        .g_a_proj => switch (layer.attn) {
            .kda => |kda| kda.g_a_proj,
            else => null,
        },
        .g_b_proj => switch (layer.attn) {
            .kda => |kda| kda.g_b_proj,
            else => null,
        },
        .f_proj => switch (layer.attn) {
            .kda => |kda| kda.f_proj,
            else => null,
        },
        .gate_proj => if (self.config.layerFfnKind(layer_idx) == .dense_swiglu) layer.dense_gate else null,
        .up_proj => if (self.config.layerFfnKind(layer_idx) == .dense_swiglu) layer.dense_up else null,
        .down_proj => if (self.config.layerFfnKind(layer_idx) == .dense_swiglu) layer.dense_down else null,
        else => null,
    };
}

/// Validates every loaded adapter projection in `reg` against this model's
/// base `LinearBinding` `(n, k)` geometry (`F22.2`).
pub fn validateLoraAdapters(
    self: *const GraphModel,
    reg: *const lora.LoraRegistry,
) error{DimensionMismatch}!void {
    if (reg.activeAdapterCount() == 0) return;
    for (0..lora.MAX_ADAPTERS) |slot_usize| {
        const slot_id: u32 = @intCast(slot_usize);
        const adp = reg.adapterAt(slot_id) orelse continue;
        for (0..adp.layers.len) |l| {
            const mask = adp.layers[l].target_mask;
            if (mask == 0) continue;
            for (0..lora.TargetProjection.COUNT) |ti| {
                const target: lora.TargetProjection = @fromBackingInt(@intCast(ti));
                if ((mask & target.bit()) == 0) continue;
                const pair = reg.pairAt(slot_id, l, target) orelse continue;
                if (self.findBaseLinearBinding(l, target)) |lin| {
                    if (lin.n != pair.n or lin.k != pair.k) return error.DimensionMismatch;
                } else if (pair.use_dora) {
                    return error.DimensionMismatch;
                }
            }
        }
    }
}

/// One-time load/bind-time calibration of exact PEFT DoRA row scales
/// `gamma_i = m_i / sqrt(||W_0[i] + s * (B @ A)[i]||_2^2 + 1e-12)` across all
/// DoRA-enabled adapter pairs loaded in `self.lora_registry` (`0` hot-path cost).
pub fn calibrateLoraDora(
    self: *GraphModel,
    allocator: std.mem.Allocator,
) (lora.LoraError || quant_ref.Error || error{OutOfMemory})!void {
    const reg = self.lora_registry orelse return;
    if (reg.activeAdapterCount() == 0) return;
    try self.validateLoraAdapters(reg);

    var row_buf: []f32 = &.{};
    defer if (row_buf.len > 0) allocator.free(row_buf);

    for (0..lora.MAX_ADAPTERS) |slot_usize| {
        const slot_id: u32 = @intCast(slot_usize);
        const adp = reg.adapterAt(slot_id) orelse continue;
        if (!adp.use_dora) continue;

        for (0..adp.layers.len) |l| {
            const mask = adp.layers[l].target_mask;
            if (mask == 0) continue;
            for (0..lora.TargetProjection.COUNT) |ti| {
                const target: lora.TargetProjection = @fromBackingInt(@intCast(ti));
                if ((mask & target.bit()) == 0) continue;
                const pair = reg.pairAtMut(slot_id, l, target) orelse continue;
                if (!pair.use_dora or pair.dora_mag_f32 == null or pair.dora_row_scale_f32 == null) continue;

                const lin = self.findBaseLinearBinding(l, target) orelse return error.DimensionMismatch;
                if (lin.n != pair.n or lin.k != pair.k or lin.weight_host.len == 0) return error.DimensionMismatch;

                const eff_dt = lin.effectiveAmfDType();
                var params_slice: []const u8 = lin.scale_bias_host orelse &.{};
                if (eff_dt == .fp8_e4m3_tensor) {
                    const expected_pb: usize = if (lin.tensor_scale_per_row) @as(usize, lin.n) * 4 else 4;
                    if (params_slice.len > expected_pb) {
                        params_slice = params_slice[0..expected_pb];
                    }
                }

                const n_usize: usize = lin.n;
                const k_usize: usize = lin.k;
                if (row_buf.len < k_usize) {
                    if (row_buf.len > 0) allocator.free(row_buf);
                    row_buf = try allocator.alloc(f32, k_usize);
                }
                for (0..n_usize) |row_idx| {
                    try quant_ref.dequantRowCpuRef(
                        eff_dt,
                        lin.weight_host,
                        params_slice,
                        n_usize,
                        k_usize,
                        row_idx,
                        lin.group_size,
                        row_buf[0..k_usize],
                    );
                    try pair.calibrateDoraRowFromBaseRow(row_idx, row_buf[0..k_usize]);
                }
            }
        }
    }
}

pub fn hasVisionTower(self: *const GraphModel) bool {
    return self.vision_state.runtime.isActive();
}

pub fn visionTowerConfig(self: *const GraphModel) vision_mod.VisionTowerConfig {
    return self.vision_state.runtime.config;
}

pub fn visionOwnedWiredBytes(self: *const GraphModel) usize {
    return self.vision_state.runtime.ownedWiredBytes();
}

pub fn visionAliasedSavedBytes(self: *const GraphModel) usize {
    return self.vision_state.aliased_saved_bytes;
}

pub fn visionPlacement(self: *const GraphModel) vision_mod.VisionPlacement {
    return self.vision_state.runtime.placement;
}

pub fn visionAneCalibration(self: *const GraphModel) ?vision_mod.VisionAneCalibration {
    return self.vision_state.ane_calibration;
}

pub fn visionEmbedCacheStats(self: *const GraphModel) ?vision_cache_mod.Stats {
    const cache = &(self.vision_embed_cache orelse return null);
    return cache.statsSnapshot();
}

pub fn resetVisionEmbedCacheStats(self: *GraphModel) void {
    if (self.vision_embed_cache) |*cache| {
        cache.resetStats();
    }
}

/// Computes the deterministic pre-decode `VisionCacheKey` from `(media_sha256, opts, vcfg, hidden_size)`
/// so `tryPrefillMultimodalCached` and `prefillMultimodal` share identical keys without decoding frames.
pub fn computeVisionCacheKey(
    self: *const GraphModel,
    media_sha256: [32]u8,
    opts: MultimodalPrefillOptions,
) vision_cache_mod.VisionCacheKey {
    const has_tower = self.vision_state.hasLoadedWeights();
    const vcfg = self.vision_state.runtime.config;
    const eff_norm: vision_mod.NormParams = opts.norm orelse if (has_tower)
        (if (vcfg.is_inkling2_vision or vcfg.posemb_grid_size > 0 or self.config.is_qwen3_5 or self.config.is_qwen4_exp)
            vision_mod.NormParams.SIGLIP_DEFAULT
        else
            vision_mod.NormParams.QWEN_VL_DEFAULT)
    else
        (if (self.config.is_qwen3_5 or self.config.is_qwen4_exp)
            vision_mod.NormParams.SIGLIP_DEFAULT
        else
            vision_mod.NormParams.QWEN_VL_DEFAULT);

    const grid_hash = vision_cache_mod.hashPreDecodeGridPlan(.{
        .patch_size = if (has_tower) vcfg.patch_size else opts.patch_size,
        .t_patch = if (has_tower) vcfg.t_patch else opts.t_patch,
        .spatial_merge = if (has_tower) vcfg.spatial_merge else opts.spatial_merge,
        .max_patches = if (has_tower) vcfg.max_patches else 0,
        .anyres_mode = opts.anyres_mode,
        .anyres_min_pixels = opts.anyres_min_pixels,
        .anyres_tile_size = opts.anyres_tile_size,
        .anyres_max_tiles = opts.anyres_max_tiles,
        .anyres_include_thumbnail = opts.anyres_include_thumbnail,
        .has_cls_token = if (has_tower) vcfg.has_cls_token else false,
        .vision_placement = if (has_tower) self.vision_state.runtime.placement else .gpu,
        .hidden_size = self.config.hidden_size,
    });
    // `media_sha256` already pins decoded color range, so pre-decode lookup and
    // post-decode insertion both canonicalize `is_full_range = true`.
    const norm_hash = vision_cache_mod.hashNormFields(
        eff_norm,
        true,
        if (has_tower) vcfg.is_inkling2_vision else false,
        if (has_tower) vcfg.posemb_grid_size else 0,
    );
    return .{
        .media_sha256 = media_sha256,
        .grid_hash = grid_hash,
        .norm_hash = norm_hash,
    };
}

fn hashFallbackMediaBytes(
    grid: vision_mod.VisionGridSpec,
    width: u32,
    height: u32,
    frame_count: u32,
    embed_bytes: ?[]const u8,
) u64 {
    var h: u64 = 0xcbf29ce484222325;
    const hdr = [_]u32{ width, height, frame_count, grid.grid_t, grid.grid_h, grid.grid_w, grid.temporal_stride };
    for (std.mem.sliceAsBytes(&hdr)) |b| {
        h ^= b;
        h *%= 0x100000001b3;
    }
    if (embed_bytes) |eb| {
        for (eb) |b| {
            h ^= b;
            h *%= 0x100000001b3;
        }
    }
    return if (h == 0) 1 else h;
}

fn resolveEffectiveMediaDigest(
    opts: MultimodalPrefillOptions,
    grid: vision_mod.VisionGridSpec,
    width: u32,
    height: u32,
    frame_count: u32,
    embed_bytes: ?[]const u8,
) u64 {
    if (opts.media_digest != 0) return opts.media_digest;
    if (opts.media_sha256) |sha| return vision_cache_mod.mediaDigestFromSha256(sha);
    return hashFallbackMediaBytes(grid, width, height, frame_count, embed_bytes);
}

fn computeMropeNextPosAt(
    all_pos3d: []const hybrid.Pos3D,
    prefix_u32: u32,
    total_vis_tokens: u32,
    split_pos: u32,
    final_next_mrope_pos: u32,
) u32 {
    if (split_pos == 0) return 0;
    if (split_pos >= all_pos3d.len) return final_next_mrope_pos;
    if (split_pos <= prefix_u32) return split_pos;
    if (split_pos > prefix_u32 + total_vis_tokens) return all_pos3d[split_pos - 1].t + 1;
    var max_coord: u32 = 0;
    for (all_pos3d[0..split_pos]) |p| {
        max_coord = @max(max_coord, @max(p.t, @max(p.h, p.w)));
    }
    return max_coord + 1;
}

fn tryInsertVisionEmbedCache(
    self: *GraphModel,
    opts: MultimodalPrefillOptions,
    total_vis_tokens: u32,
    grid: vision_mod.VisionGridSpec,
    width: u32,
    height: u32,
    frame_count: u32,
    src_bytes: []const u8,
) MultimodalPrefillError!void {
    const sha = opts.media_sha256 orelse return;
    const cache = &(self.vision_embed_cache orelse return);
    if (!cache.isEnabled()) return;
    const byte_len = vision_cache_mod.EntryMeta.expectedByteLen(total_vis_tokens, self.config.hidden_size) catch return error.Overflow;
    if (src_bytes.len < byte_len) return error.ByteLengthMismatch;
    const key = self.computeVisionCacheKey(sha, opts);
    const meta: vision_cache_mod.EntryMeta = .{
        .vis_tokens = total_vis_tokens,
        .hidden_size = self.config.hidden_size,
        .grid_t = grid.grid_t,
        .grid_h = grid.grid_h,
        .grid_w = grid.grid_w,
        .mrope_span = (try grid.maxDelta()) + 1,
        .byte_len = byte_len,
        .temporal_stride = grid.temporal_stride,
        .frame_width = width,
        .frame_height = height,
        .frame_count = frame_count,
    };
    _ = try cache.putFromHost(key, meta, src_bytes[0..byte_len]);
}

/// Preallocates `MultimodalScratchCache` host token/MRoPE buffers (using the caller's
/// explicit `allocator`) and, when needed, the aliased vision-embedding stage buffer
/// (`M4`) so steady-state `prefillMultimodal` requests perform zero heap or `mmap`/`mlock`
/// allocations on the hot path.
pub fn preallocateMultimodalScratch(
    self: *GraphModel,
    allocator: std.mem.Allocator,
    opts: MultimodalPreallocOptions,
) MultimodalPrefillError!void {
    const target_tokens: u32 = if (opts.max_tokens > 0) opts.max_tokens else self.max_seq_len;
    if (target_tokens > 0) {
        try self.mm_scratch.ensureHostBuffers(allocator, target_tokens);
    }
    var desired_stage_bytes: usize = 0;
    if (self.vision_state.hasLoadedWeights()) {
        if (self.vision_state.runtime.scratch) |sc| {
            const need_stage = (sc.lm_embeds_off < self.vision_state.tr_scratch_bytes) or (self.vision_state.aliased_saved_bytes > 0);
            if (need_stage or opts.max_vision_tokens > 0) {
                const vcfg = self.vision_state.runtime.config;
                const default_vis_toks: u32 = vcfg.maxMergedTokens() catch return error.Overflow;
                const vis_cap: u32 = if (opts.max_vision_tokens > 0)
                    opts.max_vision_tokens
                else if (target_tokens > 0)
                    @min(default_vis_toks, target_tokens)
                else
                    default_vis_toks;
                if (vis_cap > 0) {
                    desired_stage_bytes = std.math.mul(usize, vis_cap, @as(usize, self.config.hidden_size) * @sizeOf(f16)) catch return error.Overflow;
                }
            }
        }
    } else if (opts.max_vision_tokens > 0) {
        desired_stage_bytes = std.math.mul(usize, opts.max_vision_tokens, @as(usize, self.config.hidden_size) * @sizeOf(f16)) catch return error.Overflow;
    }
    if (desired_stage_bytes > 0) {
        if (self.vision_state.stage_buf != null and self.vision_state.stage_bytes >= desired_stage_bytes) {
            return;
        }
        if (self.mm_scratch.stage_buf != null and self.mm_scratch.stage_bytes >= desired_stage_bytes) {
            return;
        }
        const facts = try sysinfo.Facts.read();
        const dev_info = try self.device.info();
        const wired_budget = opts.budget_override orelse budget_mod.Budget.fromHost(facts, dev_info, .{});
        _ = try self.mm_scratch.ensureStageBuffer(
            self.device,
            self.compute,
            desired_stage_bytes,
            wired_budget,
        );
    }
}

/// (`ImageIO` PNG or hardware `VideoToolbox` H.264/HEVC) directly as `MTLTexture`
/// planes (`0` host copies). When `G22` ViT tower + PatchMerger weights are loaded
/// (`vision_state`), runs `AnyResPatchifyEmbed` -> full `L_vis`-layer 2D-RoPE
/// bidirectional FlashAttention-2 ViT tower -> `PatchMerger` over aliased scratch
/// before building true 3D `[t, h, w]` interleaved MRoPE positions and chunked prefill.
pub fn prefillMultimodal(
    self: *GraphModel,
    allocator: std.mem.Allocator,
    prefix_tokens: []const u32,
    suffix_tokens: []const u32,
    frames: []const metal.VisionFrame,
    opts: MultimodalPrefillOptions,
) MultimodalPrefillError!MultimodalPrefillResult {
    if (frames.len == 0) return error.EmptyFrames;
    const info0 = try frames[0].info();
    const fmt0 = info0.format();
    if (fmt0 != .bgra8 and fmt0 != .nv12) return error.UnsupportedVisionFormat;
    const width = info0.width();
    const height = info0.height();
    const is_full_range = info0.isFullRange();

    var all_zc = info0.zeroCopyVerified();
    var all_aligned = (info0.baseAddress() % page.APPLE_PAGE_SIZE) == 0;
    for (frames[1..]) |fr| {
        const inf = try fr.info();
        if (inf.width() != width or inf.height() != height or inf.format() != fmt0) {
            return error.FrameGeometryMismatch;
        }
        all_zc = all_zc and inf.zeroCopyVerified();
        all_aligned = all_aligned and ((inf.baseAddress() % page.APPLE_PAGE_SIZE) == 0);
    }

    if (self.vision_state.hasLoadedWeights()) {
        if (opts.media_sha256) |sha| {
            if (!opts.skip_vision_cache_lookup) {
                if (try tryRunCachedPrefillFromFrames(
                    self,
                    allocator,
                    prefix_tokens,
                    suffix_tokens,
                    sha,
                    width,
                    height,
                    @intCast(frames.len),
                    all_zc,
                    all_aligned,
                    opts,
                )) |cached_res| {
                    return cached_res;
                }
            }
        }
        return self.prefillMultimodalVisionTower(
            allocator,
            prefix_tokens,
            suffix_tokens,
            frames,
            fmt0,
            width,
            height,
            is_full_range,
            all_zc,
            all_aligned,
            opts,
        );
    }

    // M4: Reject missing vision tower weights by default rather than silently synthesizing
    // deterministic pseudo-random projection weights; tests must opt in explicitly.
    if (!self.allow_synthetic_vision_for_test) {
        return error.VisionWeightsMissing;
    }

    if (opts.media_sha256) |sha| {
        if (!opts.skip_vision_cache_lookup) {
            if (try tryRunCachedPrefillFromFrames(
                self,
                allocator,
                prefix_tokens,
                suffix_tokens,
                sha,
                width,
                height,
                @intCast(frames.len),
                all_zc,
                all_aligned,
                opts,
            )) |cached_res| {
                return cached_res;
            }
        }
    }

    const eff_t_patch: u32 = if (opts.t_patch == 2 and frames.len >= 2) 2 else 1;
    const tube_count: u32 = @intCast((frames.len + eff_t_patch - 1) / eff_t_patch);
    const geom: vision_mod.PatchGeometry = .{
        .width = width,
        .height = height,
        .patch_size = opts.patch_size,
        .t_patch = eff_t_patch,
        .spatial_merge = opts.spatial_merge,
    };
    try geom.validate();
    const tokens_per_tube = try geom.numTokens();
    const total_vis_tokens = std.math.mul(u32, tube_count, tokens_per_tube) catch return error.Overflow;
    const token_in_dim = try geom.tokenInDim();

    const prefix_u32: u32 = std.math.cast(u32, prefix_tokens.len) orelse return error.SequenceFull;
    const suffix_u32: u32 = std.math.cast(u32, suffix_tokens.len) orelse return error.SequenceFull;
    const pre_vis = std.math.add(u32, prefix_u32, total_vis_tokens) catch return error.SequenceFull;
    const total_tokens = std.math.add(u32, pre_vis, suffix_u32) catch return error.SequenceFull;
    if (total_tokens == 0) return error.InvalidBatchSize;
    if (total_tokens > self.max_seq_len) return error.SequenceFull;
    for (prefix_tokens) |tid| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
    }
    for (suffix_tokens) |tid| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
    }

    const grid: vision_mod.VisionGridSpec = .{
        .grid_t = tube_count,
        .grid_h = geom.mergedH(),
        .grid_w = geom.mergedW(),
    };

    // Lazily initialize reusable `VisionIngress` + wired projection matrix once on `GraphModel`
    // so steady-state multimodal requests perform 0 `mmap`/`mlock`/residency churn (`F21.2`, `F15.4`).
    const need_fallback_init = self.mm_scratch.fallback_ingress == null or
        self.mm_scratch.fallback_max_tokens < total_vis_tokens or
        self.mm_scratch.fallback_max_patch_dim < token_in_dim or
        self.mm_scratch.fallback_max_mrope_tokens < total_tokens or
        self.mm_scratch.proj_buf == null or
        self.mm_scratch.proj_token_in_dim != token_in_dim;
    const fallback_res: MultimodalScratchCache.FallbackHandles = if (need_fallback_init) blk: {
        const facts = try sysinfo.Facts.read();
        const dev_info = try self.device.info();
        const wired_budget = opts.budget_override orelse budget_mod.Budget.fromHost(facts, dev_info, .{});
        break :blk try self.mm_scratch.ensureFallbackIngressAndProj(
            self.device,
            self.library,
            self.compute,
            self.config.hidden_size,
            total_vis_tokens,
            token_in_dim,
            total_tokens,
            wired_budget,
        );
    } else .{
        .ingress = &(self.mm_scratch.fallback_ingress.?),
        .proj_buf = self.mm_scratch.proj_buf.?,
    };
    const ingress = fallback_res.ingress;
    const proj_buf = fallback_res.proj_buf;

    try self.compute.makeVisionFramesResident(frames);
    defer self.compute.removeVisionFramesResident(frames) catch |err| {
        self.mm_scratch.teardown_errors += 1;
        self.mm_scratch.last_teardown_error = err;
    };

    // 1. Run zero-copy Metal 4 patchify + 2x2 merge + linear embed directly from IOSurface textures.
    const vis_t0 = try vmstat.nowNs();
    {
        var vframe = try self.compute.beginFrame(self.timeout_ms);
        var vframe_active = true;
        errdefer if (vframe_active) vframe.abort();
        var tube: u32 = 0;
        while (tube < tube_count) : (tube += 1) {
            const f0_idx: usize = @as(usize, tube) * eff_t_patch;
            const f1_opt: ?metal.VisionFrame = if (eff_t_patch == 2)
                frames[@min(f0_idx + 1, frames.len - 1)]
            else
                null;
            const tok_off: u32 = tube * tokens_per_tube;
            const proj_bind: metal.BufferBinding = .{ .buffer = proj_buf, .offset = 0 };
            const fallback_norm = opts.norm orelse
                (if (self.config.is_qwen3_5 or self.config.is_qwen4_exp) vision_mod.NormParams.SIGLIP_DEFAULT else vision_mod.NormParams.QWEN_VL_DEFAULT);
            switch (fmt0) {
                .bgra8 => try ingress.encodePatchifyEmbedBgra8(
                    &vframe,
                    frames[f0_idx],
                    f1_opt,
                    proj_bind,
                    null,
                    .f16,
                    .f16,
                    self.config.hidden_size,
                    geom,
                    fallback_norm,
                    tok_off,
                    tube > 0,
                ),
                .nv12 => try ingress.encodePatchifyEmbedNv12(
                    &vframe,
                    frames[f0_idx],
                    f1_opt,
                    proj_bind,
                    null,
                    .f16,
                    .f16,
                    self.config.hidden_size,
                    geom,
                    is_full_range,
                    fallback_norm,
                    tok_off,
                    tube > 0,
                ),
                else => unreachable,
            }
        }
        const vsig = try vframe.commit();
        vframe_active = false;
        try self.waitWithTimeoutDrain(vsig);
    }
    const vis_t1 = try vmstat.nowNs();
    const vision_encode_us: f64 = @as(f64, @floatFromInt(vis_t1 - vis_t0)) / 1000.0;

    const raw_vis_bytes = std.mem.sliceAsBytes(ingress.embedOutRawU16());
    try tryInsertVisionEmbedCache(
        self,
        opts,
        total_vis_tokens,
        grid,
        width,
        height,
        @intCast(frames.len),
        raw_vis_bytes,
    );
    const eff_digest = resolveEffectiveMediaDigest(opts, grid, width, height, @intCast(frames.len), raw_vis_bytes);
    return executeMultimodalPrefillWithEmbeddings(
        self,
        allocator,
        prefix_tokens,
        suffix_tokens,
        total_vis_tokens,
        grid,
        ingress.embedOutBinding(),
        width,
        height,
        @intCast(frames.len),
        all_zc,
        all_aligned,
        vision_encode_us,
        false,
        false,
        .gpu,
        eff_digest,
        opts,
    );
}

/// Zero-decode, zero-ViT multimodal prefill entrypoint (`R11` Part B, `ADR-0033`):
/// looks up `media_sha256` + `opts` in `self.vision_embed_cache` BEFORE decoding image/video
/// frames. On hit, skips ImageIO/VideoToolbox decode AND ViT GPU forward (`vision_encode_us = 0.0`,
/// `vision_cache_hit = true`) and runs `prepareSerialPrefix` + `runMultimodalPrefillChunksFromOffset`.
/// Returns `null` cleanly on miss or when `vision_embed_cache` is disabled.
pub fn tryPrefillMultimodalCached(
    self: *GraphModel,
    allocator: std.mem.Allocator,
    prefix_tokens: []const u32,
    suffix_tokens: []const u32,
    media_sha256: [32]u8,
    opts: MultimodalPrefillOptions,
) MultimodalPrefillError!?MultimodalPrefillResult {
    return tryRunCachedPrefillFromFrames(
        self,
        allocator,
        prefix_tokens,
        suffix_tokens,
        media_sha256,
        null,
        null,
        null,
        true,
        true,
        opts,
    );
}

fn tryRunCachedPrefillFromFrames(
    self: *GraphModel,
    allocator: std.mem.Allocator,
    prefix_tokens: []const u32,
    suffix_tokens: []const u32,
    media_sha256: [32]u8,
    frame_width_override: ?u32,
    frame_height_override: ?u32,
    frame_count_override: ?u32,
    all_zc: bool,
    all_aligned: bool,
    opts: MultimodalPrefillOptions,
) MultimodalPrefillError!?MultimodalPrefillResult {
    const cache = &(self.vision_embed_cache orelse return null);
    if (!cache.isEnabled()) return null;
    const key = self.computeVisionCacheKey(media_sha256, opts);
    const hit = cache.lookup(key) orelse return null;
    const vis_bind = hit.binding orelse return null;

    const meta = hit.meta;
    if (meta.hidden_size != self.config.hidden_size) return null;
    const grid: vision_mod.VisionGridSpec = .{
        .grid_t = meta.grid_t,
        .grid_h = meta.grid_h,
        .grid_w = meta.grid_w,
        .temporal_stride = meta.temporal_stride,
    };
    try grid.validate();

    const eff_digest: u64 = if (opts.media_digest != 0)
        opts.media_digest
    else
        vision_cache_mod.mediaDigestFromSha256(media_sha256);

    const has_tower = self.vision_state.hasLoadedWeights();
    const res = try executeMultimodalPrefillWithEmbeddings(
        self,
        allocator,
        prefix_tokens,
        suffix_tokens,
        meta.vis_tokens,
        grid,
        vis_bind,
        frame_width_override orelse meta.frame_width,
        frame_height_override orelse meta.frame_height,
        frame_count_override orelse meta.frame_count,
        all_zc,
        all_aligned,
        0.0,
        true,
        has_tower,
        if (has_tower) self.vision_state.runtime.placement else .gpu,
        eff_digest,
        opts,
    );
    return res;
}

fn validateAndPopulateMultimodalTokens(
    self: *GraphModel,
    allocator: std.mem.Allocator,
    prefix_tokens: []const u32,
    suffix_tokens: []const u32,
    total_vis_tokens: u32,
) MultimodalPrefillError!struct { prefix_u32: u32, suffix_u32: u32, total_tokens: u32 } {
    const prefix_u32: u32 = std.math.cast(u32, prefix_tokens.len) orelse return error.SequenceFull;
    const suffix_u32: u32 = std.math.cast(u32, suffix_tokens.len) orelse return error.SequenceFull;
    const pre_vis = std.math.add(u32, prefix_u32, total_vis_tokens) catch return error.SequenceFull;
    const total_tokens = std.math.add(u32, pre_vis, suffix_u32) catch return error.SequenceFull;
    if (total_tokens == 0) return error.InvalidBatchSize;
    if (total_tokens > self.max_seq_len) return error.SequenceFull;
    for (prefix_tokens) |tid| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
    }
    for (suffix_tokens) |tid| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
    }

    if (self.mm_scratch.full_toks.len < total_tokens or
        self.mm_scratch.mrope_planar.len < @as(usize, total_tokens) * 3 or
        self.mm_scratch.all_pos3d.len < total_tokens)
    {
        try self.mm_scratch.ensureHostBuffers(allocator, @max(total_tokens, self.max_seq_len));
    }
    const full_toks = self.mm_scratch.full_toks[0..total_tokens];
    const vis_tok_id: u32 = if (self.config.image_token_id > 0 and self.config.image_token_id < self.config.vocab_size)
        self.config.image_token_id
    else
        0;
    @memcpy(full_toks[0..prefix_u32], prefix_tokens);
    @memset(full_toks[prefix_u32 .. prefix_u32 + total_vis_tokens], vis_tok_id);
    @memcpy(full_toks[prefix_u32 + total_vis_tokens .. total_tokens], suffix_tokens);
    return .{ .prefix_u32 = prefix_u32, .suffix_u32 = suffix_u32, .total_tokens = total_tokens };
}

fn executeMultimodalPrefillWithEmbeddings(
    self: *GraphModel,
    allocator: std.mem.Allocator,
    prefix_tokens: []const u32,
    suffix_tokens: []const u32,
    total_vis_tokens: u32,
    grid: vision_mod.VisionGridSpec,
    vis_embeds_bind: metal.BufferBinding,
    width: u32,
    height: u32,
    frame_count: u32,
    all_zc: bool,
    all_aligned: bool,
    vision_encode_us: f64,
    vision_cache_hit: bool,
    vision_tower_active: bool,
    vision_placement: vision_mod.VisionPlacement,
    eff_media_digest: u64,
    opts: MultimodalPrefillOptions,
) MultimodalPrefillError!MultimodalPrefillResult {
    const tok_meta = try validateAndPopulateMultimodalTokens(
        self,
        allocator,
        prefix_tokens,
        suffix_tokens,
        total_vis_tokens,
    );
    const prefix_u32 = tok_meta.prefix_u32;
    const suffix_u32 = tok_meta.suffix_u32;
    const total_tokens = tok_meta.total_tokens;

    const mrope_planar = self.mm_scratch.mrope_planar[0 .. @as(usize, total_tokens) * 3];
    const all_pos3d = self.mm_scratch.all_pos3d[0..total_tokens];
    const mrope_res = try vision_mod.buildMultimodalMropePositions(prefix_u32, grid, suffix_u32, mrope_planar);
    try vision_mod.packMropePlanarToPos3D(mrope_planar, mrope_res.total_tokens, all_pos3d);

    const full_toks = self.mm_scratch.full_toks[0..total_tokens];
    var start_offset: u32 = 0;
    var reset_kv = true;
    var reused_prefix_tokens: u32 = 0;
    if (opts.enable_serial_prefix_reuse) {
        const prep = try self.prepareSerialPrefixEx(full_toks, eff_media_digest, false);
        start_offset = prep.start_pos;
        // `prepareSerialPrefix` already called `resetKvCache()` and stamped
        // `serial_prefix_media_digest = eff_media_digest` on `.full_reset`.
        reset_kv = false;
        reused_prefix_tokens = prep.start_pos;
    }

    var bndry_pos_opt: ?u32 = null;
    var pre_last_pos_opt: ?u32 = null;
    var save_post_prefill_slot: ?u8 = null;
    if (opts.enable_serial_prefix_reuse and opts.save_serial_prefix_snapshots and self.serial_prefix_snapshot_slots > 0) {
        const slot0_snap = self.serial_prefix_snapshots[0];
        if (opts.boundary_in_prefix_tokens) |bp| {
            if (bp > start_offset and bp < total_tokens and (!slot0_snap.valid or bp <= slot0_snap.seq_len)) {
                bndry_pos_opt = bp;
            }
        } else if (opts.boundary_in_suffix_tokens) |bs| {
            const b = std.math.add(u32, prefix_u32 + total_vis_tokens, bs) catch total_tokens;
            if (b > start_offset and b < total_tokens and (!slot0_snap.valid or b <= slot0_snap.seq_len)) {
                bndry_pos_opt = b;
            }
        }
        if (opts.save_pre_last_snapshot and total_tokens >= 2) {
            const pl = total_tokens - 1;
            if (pl > start_offset and (bndry_pos_opt == null or pl != bndry_pos_opt.?)) {
                pre_last_pos_opt = pl;
            }
        } else if (opts.pre_turn_end_in_suffix_tokens) |ts| {
            const tp = std.math.add(u32, prefix_u32 + total_vis_tokens, ts) catch total_tokens;
            if (tp > start_offset and tp < total_tokens and (bndry_pos_opt == null or tp != bndry_pos_opt.?)) {
                pre_last_pos_opt = tp;
            } else if (start_offset < total_tokens and self.serial_prefix_snapshot_slots >= 2) {
                save_post_prefill_slot = 1;
            }
        } else if (start_offset < total_tokens) {
            if (self.serial_prefix_snapshot_slots >= 2) {
                save_post_prefill_slot = 1;
            } else if (bndry_pos_opt == null) {
                save_post_prefill_slot = 0;
            }
        }
    }

    var res = try runMultimodalPrefillChunksInternal(
        self,
        allocator,
        prefix_tokens,
        suffix_tokens,
        total_vis_tokens,
        grid,
        mrope_res.next_text_pos,
        all_pos3d,
        vis_embeds_bind,
        width,
        height,
        frame_count,
        all_zc,
        all_aligned,
        vision_encode_us,
        opts.compute_logits,
        vision_tower_active,
        vision_placement,
        start_offset,
        reset_kv,
        true,
        bndry_pos_opt,
        pre_last_pos_opt,
        save_post_prefill_slot,
    );
    if (!opts.enable_serial_prefix_reuse) {
        self.setSerialPrefixMediaDigest(eff_media_digest);
    }
    res.vision_cache_hit = vision_cache_hit;
    res.reused_prefix_tokens = reused_prefix_tokens;
    return res;
}

pub fn runMultimodalPrefillChunks(
    self: *GraphModel,
    allocator: std.mem.Allocator,
    prefix_tokens: []const u32,
    suffix_tokens: []const u32,
    total_vis_tokens: u32,
    grid: vision_mod.VisionGridSpec,
    next_mrope_pos: u32,
    all_pos3d: []const hybrid.Pos3D,
    vis_embeds_bind: metal.BufferBinding,
    width: u32,
    height: u32,
    frame_count: u32,
    all_zc: bool,
    all_aligned: bool,
    vision_encode_us: f64,
    compute_logits: bool,
    vision_tower_active: bool,
    vision_placement: vision_mod.VisionPlacement,
) MultimodalPrefillError!MultimodalPrefillResult {
    return runMultimodalPrefillChunksFromOffset(
        self,
        allocator,
        prefix_tokens,
        suffix_tokens,
        total_vis_tokens,
        grid,
        next_mrope_pos,
        all_pos3d,
        vis_embeds_bind,
        width,
        height,
        frame_count,
        all_zc,
        all_aligned,
        vision_encode_us,
        compute_logits,
        vision_tower_active,
        vision_placement,
        0,
        true,
    );
}

pub fn runMultimodalPrefillChunksFromOffset(
    self: *GraphModel,
    allocator: std.mem.Allocator,
    prefix_tokens: []const u32,
    suffix_tokens: []const u32,
    total_vis_tokens: u32,
    grid: vision_mod.VisionGridSpec,
    next_mrope_pos: u32,
    all_pos3d: []const hybrid.Pos3D,
    vis_embeds_bind: metal.BufferBinding,
    width: u32,
    height: u32,
    frame_count: u32,
    all_zc: bool,
    all_aligned: bool,
    vision_encode_us: f64,
    compute_logits: bool,
    vision_tower_active: bool,
    vision_placement: vision_mod.VisionPlacement,
    start_offset: u32,
    reset_kv: bool,
) MultimodalPrefillError!MultimodalPrefillResult {
    return runMultimodalPrefillChunksInternal(
        self,
        allocator,
        prefix_tokens,
        suffix_tokens,
        total_vis_tokens,
        grid,
        next_mrope_pos,
        all_pos3d,
        vis_embeds_bind,
        width,
        height,
        frame_count,
        all_zc,
        all_aligned,
        vision_encode_us,
        compute_logits,
        vision_tower_active,
        vision_placement,
        start_offset,
        reset_kv,
        false,
        null,
        null,
        null,
    );
}

fn runMultimodalPrefillChunksInternal(
    self: *GraphModel,
    allocator: std.mem.Allocator,
    prefix_tokens: []const u32,
    suffix_tokens: []const u32,
    total_vis_tokens: u32,
    grid: vision_mod.VisionGridSpec,
    next_mrope_pos: u32,
    all_pos3d: []const hybrid.Pos3D,
    vis_embeds_bind: metal.BufferBinding,
    width: u32,
    height: u32,
    frame_count: u32,
    all_zc: bool,
    all_aligned: bool,
    vision_encode_us: f64,
    compute_logits: bool,
    vision_tower_active: bool,
    vision_placement: vision_mod.VisionPlacement,
    start_offset: u32,
    reset_kv: bool,
    tokens_already_populated: bool,
    bndry_pos_opt: ?u32,
    pre_last_pos_opt: ?u32,
    save_post_prefill_slot: ?u8,
) MultimodalPrefillError!MultimodalPrefillResult {
    const prefix_u32: u32 = std.math.cast(u32, prefix_tokens.len) orelse return error.SequenceFull;
    const suffix_u32: u32 = std.math.cast(u32, suffix_tokens.len) orelse return error.SequenceFull;
    const pre_vis = std.math.add(u32, prefix_u32, total_vis_tokens) catch return error.SequenceFull;
    const total_tokens = std.math.add(u32, pre_vis, suffix_u32) catch return error.SequenceFull;
    if (total_tokens > self.max_seq_len) return error.SequenceFull;
    if (all_pos3d.len != total_tokens) return error.InvalidBatchSize;
    if (reset_kv) {
        if (start_offset != 0) return error.InvalidBatchSize;
    } else {
        if (start_offset > total_tokens or start_offset != self.seq_len) return error.InvalidBatchSize;
    }

    if (!tokens_already_populated) {
        if (self.mm_scratch.full_toks.len < total_tokens) {
            try self.mm_scratch.ensureHostBuffers(allocator, @max(total_tokens, self.max_seq_len));
        }
        const full_toks_init = self.mm_scratch.full_toks[0..total_tokens];
        const vis_tok_id: u32 = if (self.config.image_token_id > 0 and self.config.image_token_id < self.config.vocab_size)
            self.config.image_token_id
        else
            0;
        @memcpy(full_toks_init[0..prefix_u32], prefix_tokens);
        @memset(full_toks_init[prefix_u32 .. prefix_u32 + total_vis_tokens], vis_tok_id);
        @memcpy(full_toks_init[prefix_u32 + total_vis_tokens .. total_tokens], suffix_tokens);
        for (full_toks_init[start_offset..total_tokens]) |tid| {
            if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
        }
    }
    const full_toks = self.mm_scratch.full_toks[0..total_tokens];

    // Prefill `[prefix | vision | suffix]` in causal chunks with true 3D MRoPE + GPU visual embed injection.
    // Uses G35 wide chunks (`prefillWideChunkEx`, up to 512 tokens) when safe and enabled, or falls back
    // to narrow `max_tree_nodes` chunks for CED / DS-V4.1 / m82 / `.tree64` / multi-loop cold / early-exit.
    if (reset_kv) {
        self.resetKvCache();
    }
    const spill_disk = (self.serial_disk_cache != null and
        !self.serial_disk_cache.?.hasSpecCodec() and
        (total_vis_tokens == 0 or self.serial_prefix_media_digest != 0));
    const use_wide = self.usesWideGpuPrefill() and !self.config.isCausalEncDec() and !self.is_ds_v41_attn;
    const chunk_cap: usize = if (use_wide)
        @max(@as(usize, 1), @as(usize, self.prefillChunkCap()))
    else
        @max(@as(usize, 1), @as(usize, self.max_tree_nodes));
    const vis_start: usize = prefix_u32;
    const vis_end: usize = prefix_u32 + total_vis_tokens;
    var offset: usize = start_offset;
    var first_tok: u32 = if (start_offset == total_tokens and compute_logits and self.last_logits_row < self.out_token_ids_host.len)
        self.out_token_ids_host[self.last_logits_row]
    else
        0;

    while (offset < total_tokens) {
        var take: usize = @min(chunk_cap, total_tokens - offset);
        if (bndry_pos_opt) |bp| {
            const bp_us: usize = bp;
            if (bp_us > offset and offset + take > bp_us) {
                take = bp_us - offset;
            }
        }
        if (pre_last_pos_opt) |pl| {
            const pl_us: usize = pl;
            if (pl_us > offset and offset + take > pl_us) {
                take = pl_us - offset;
            }
        }
        if (spill_disk) {
            const next_disk_bndry: usize = ((offset / disk_prefix.BOUNDARY_TOKENS) + 1) * disk_prefix.BOUNDARY_TOKENS;
            if (next_disk_bndry < total_tokens and offset + take > next_disk_bndry) {
                take = next_disk_bndry - offset;
            }
        }
        const end_offset: usize = offset + take;
        const hit_bndry = (bndry_pos_opt != null and end_offset == @as(usize, bndry_pos_opt.?));
        const hit_pre_last = (!hit_bndry and pre_last_pos_opt != null and end_offset == @as(usize, pre_last_pos_opt.?));
        const hit_disk_bndry = (spill_disk and (end_offset % disk_prefix.BOUNDARY_TOKENS) == 0 and end_offset < total_tokens);
        const cur_base: u32 = @intCast(offset);
        const is_last_chunk = (end_offset == total_tokens);

        // Determine overlap of `[offset, offset + take)` with visual token range `[vis_start, vis_end)`.
        const ov_lo = @max(offset, vis_start);
        const ov_hi = @min(offset + take, vis_end);
        const vis_ov: ?VisualEmbedOverride = if (ov_lo < ov_hi) .{
            .local_start = @intCast(ov_lo - offset),
            .count = @intCast(ov_hi - ov_lo),
            .src_bind = vis_embeds_bind,
            .src_row_offset = @intCast(ov_lo - vis_start),
        } else null;

        if (use_wide) {
            const chunk_tok = try exec_wide_mod.prefillWideChunkEx(
                self,
                full_toks[offset .. offset + take],
                cur_base,
                is_last_chunk,
                is_last_chunk and compute_logits,
                self.enable_feature_taps or self.compute_all_logits,
                all_pos3d[offset .. offset + take],
                vis_ov,
            );
            if (is_last_chunk and compute_logits) {
                first_tok = chunk_tok;
            }
        } else {
            var pos_buf: [hybrid.MAX_TREE_NODES]u32 = undefined;
            var mask_buf: [hybrid.MAX_TREE_NODES]u64 = undefined;
            var accept_nodes: [hybrid.MAX_TREE_NODES]u16 = undefined;
            for (0..take) |i| {
                pos_buf[i] = cur_base + @as(u32, @intCast(i));
                mask_buf[i] = if (i == 63) std.math.maxInt(u64) else ((@as(u64, 1) << @intCast(i + 1)) - 1);
                accept_nodes[i] = @intCast(i);
            }

            try self.retireBeforeCommitRange(cur_base, @intCast(take));
            const vr = try self.runForwardInternal(
                full_toks[offset .. offset + take],
                pos_buf[0..take],
                mask_buf[0..take],
                cur_base,
                self.effective_max_loops,
                is_last_chunk and compute_logits,
                0,
                null,
                true,
                all_pos3d[offset .. offset + take],
                vis_ov,
            );
            for (0..take) |i| {
                self.token_history[cur_base + @as(u32, @intCast(i))] = full_toks[offset + i];
            }
            if (self.enable_feature_taps) {
                try self.commitFeatureTaps(accept_nodes[0..take]);
            }
            self.seq_len = cur_base + @as(u32, @intCast(take));
            try self.retireExcessCompletedChunks();
            if (is_last_chunk and compute_logits) {
                first_tok = vr.argmax_tokens[take - 1];
            }
        }
        offset = end_offset;
        if (hit_bndry or hit_pre_last or hit_disk_bndry) {
            self.mrope_next_pos = computeMropeNextPosAt(all_pos3d, prefix_u32, total_vis_tokens, @intCast(offset), next_mrope_pos);
        }
        if (hit_bndry) {
            _ = try self.saveSerialPrefixSnapshot(0);
        } else if (hit_pre_last) {
            const pre_slot: u8 = if (self.serial_prefix_snapshot_slots >= 2) 1 else 0;
            _ = try self.saveSerialPrefixSnapshot(pre_slot);
        }
        if (hit_disk_bndry) {
            std.debug.assert(self.seq_len == @as(u32, @intCast(offset)));
            disk_prefix.maybeSpillSerialDiskBoundary(self, full_toks[offset]);
        }
    }
    self.mrope_next_pos = next_mrope_pos;
    if (save_post_prefill_slot) |post_slot| {
        if (start_offset < total_tokens) {
            _ = try self.saveSerialPrefixSnapshot(post_slot);
        }
    }

    return .{
        .first_token = first_tok,
        .prefix_tokens = prefix_u32,
        .vision_tokens = total_vis_tokens,
        .suffix_tokens = suffix_u32,
        .total_prompt_tokens = total_tokens,
        .next_mrope_pos = next_mrope_pos,
        .grid = grid,
        .frame_width = width,
        .frame_height = height,
        .frame_count = frame_count,
        .all_frames_zero_copy = all_zc,
        .all_frames_page_aligned = all_aligned,
        .vision_encode_us = vision_encode_us,
        .vision_tower_active = vision_tower_active,
        .vision_placement = vision_placement,
    };
}

pub fn prefillMultimodalVisionTower(
    self: *GraphModel,
    allocator: std.mem.Allocator,
    prefix_tokens: []const u32,
    suffix_tokens: []const u32,
    frames: []const metal.VisionFrame,
    fmt0: metal.VisionFormat,
    width: u32,
    height: u32,
    is_full_range: bool,
    all_zc: bool,
    all_aligned: bool,
    opts: MultimodalPrefillOptions,
) MultimodalPrefillError!MultimodalPrefillResult {
    const rt = &self.vision_state.runtime;
    const vcfg = rt.config;
    const pipes = rt.pipelines orelse return error.InvalidBlockWeights;
    const sc = rt.scratch orelse return error.InvalidBlockWeights;
    const pe = self.vision_state.patch_embed orelse return error.InvalidBlockWeights;
    const merger = self.vision_state.merger orelse return error.InvalidBlockWeights;

    const eff_t_patch: u32 = vcfg.t_patch;
    const tube_count: u32 = @intCast((frames.len + eff_t_patch - 1) / eff_t_patch);
    if (tube_count == 0) return error.EmptyFrames;
    const max_patches_per_tube = vcfg.max_patches / tube_count;
    if (max_patches_per_tube == 0) return error.InvalidGeometry;

    const eff_norm: vision_mod.NormParams = opts.norm orelse
        (if (vcfg.is_inkling2_vision or vcfg.posemb_grid_size > 0 or self.config.is_qwen3_5 or self.config.is_qwen4_exp) vision_mod.NormParams.SIGLIP_DEFAULT else vision_mod.NormParams.QWEN_VL_DEFAULT);

    var ink_plan_opt: ?vision_mod.Inkling2GridPlan = null;
    var anyres_plan_opt: ?vision_mod.AnyResPlan = null;
    var total_patches: u32 = 0;
    var total_vis_tokens: u32 = 0;
    if (vcfg.is_inkling2_vision) {
        const ink_plan = try vision_mod.planInkling2Grid(
            width,
            height,
            vcfg.patch_size,
            vcfg.spatial_merge,
            vcfg.has_cls_token,
            max_patches_per_tube,
        );
        total_patches = std.math.mul(u32, tube_count, ink_plan.num_patches) catch return error.Overflow;
        total_vis_tokens = std.math.mul(u32, tube_count, ink_plan.num_merged_tokens) catch return error.Overflow;
        const total_seq = std.math.mul(u32, tube_count, ink_plan.seq_tokens) catch return error.Overflow;
        const max_seq = try vcfg.maxSeqTokens();
        if (total_patches == 0 or total_patches > vcfg.max_patches or total_seq > max_seq) return error.InvalidGeometry;
        ink_plan_opt = ink_plan;
    } else {
        const factor = std.math.mul(u32, vcfg.patch_size, vcfg.spatial_merge) catch return error.Overflow;
        const min_pixels = if (opts.anyres_min_pixels > 0) opts.anyres_min_pixels else factor * factor;
        const max_pixels = std.math.mul(u32, max_patches_per_tube, vcfg.patch_size * vcfg.patch_size) catch return error.Overflow;
        const def_tile_size = if (opts.anyres_tile_size > 0)
            opts.anyres_tile_size
        else
            @max(factor, (@min(width, height) / factor) * factor);
        const plan = try vision_mod.planAnyResGrid(width, height, .{
            .mode = opts.anyres_mode,
            .patch_size = vcfg.patch_size,
            .t_patch = eff_t_patch,
            .spatial_merge = vcfg.spatial_merge,
            .min_pixels = min_pixels,
            .max_pixels = max_pixels,
            .tile_size = def_tile_size,
            .max_tiles = opts.anyres_max_tiles,
            .include_thumbnail = opts.anyres_include_thumbnail,
        });
        total_patches = std.math.mul(u32, tube_count, plan.total_patches) catch return error.Overflow;
        if (total_patches == 0 or total_patches > vcfg.max_patches) return error.InvalidGeometry;
        total_vis_tokens = std.math.mul(u32, tube_count, plan.total_merged_tokens) catch return error.Overflow;
        anyres_plan_opt = plan;
    }

    const prefix_u32: u32 = std.math.cast(u32, prefix_tokens.len) orelse return error.SequenceFull;
    const suffix_u32: u32 = std.math.cast(u32, suffix_tokens.len) orelse return error.SequenceFull;
    const pre_vis = std.math.add(u32, prefix_u32, total_vis_tokens) catch return error.SequenceFull;
    const total_tokens = std.math.add(u32, pre_vis, suffix_u32) catch return error.SequenceFull;
    if (total_tokens == 0) return error.InvalidBatchSize;
    if (total_tokens > self.max_seq_len) return error.SequenceFull;
    for (prefix_tokens) |tid| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
    }
    for (suffix_tokens) |tid| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
    }

    // Populate 2D-RoPE coordinates & tile/image-isolated bidirectional window bounds in aliased scratch.
    const coords_sl = sc.coordsSlice();
    const bounds_sl = sc.windowBoundsSlice();
    if (ink_plan_opt) |ink_plan| {
        for (0..tube_count) |t_idx| {
            const seq_off = @as(u32, @intCast(t_idx)) * ink_plan.seq_tokens;
            _ = try vision_mod.fillInkling2Rope2DCoords(
                ink_plan.grid_h,
                ink_plan.grid_w,
                vcfg.spatial_merge,
                vcfg.has_cls_token,
                coords_sl[seq_off .. seq_off + ink_plan.seq_tokens],
            );
            for (bounds_sl[seq_off .. seq_off + ink_plan.seq_tokens]) |*wb| {
                wb.* = .{ .kv_start = seq_off, .kv_end = seq_off + ink_plan.seq_tokens };
            }
        }
    } else {
        const plan = anyres_plan_opt.?;
        for (0..tube_count) |t_idx| {
            const tube_off = @as(u32, @intCast(t_idx)) * plan.total_patches;
            _ = try plan.fillRope2DCoords(coords_sl[tube_off .. tube_off + plan.total_patches]);
            _ = try plan.fillWindowBounds(0, bounds_sl[tube_off .. tube_off + plan.total_patches]);
            for (bounds_sl[tube_off .. tube_off + plan.total_patches]) |*wb| {
                wb.kv_start += tube_off;
                wb.kv_end += tube_off;
            }
        }
    }

    // If `sc.lm_embeds_off` aliases `tr_arena` or `wp_arena` (whenever `aliased_saved_bytes > 0`),
    // stage emitted embeddings into the startup-preallocated `vision_state.stage_buf` (or reusable
    // `mm_scratch.stage_buf`) so wide/tree prefill chunks never overwrite visual embeddings and
    // steady-state calls perform 0 `mmap`/`mlock` (`F21.2`, `F15.4`, `M4`, `G35`).
    const need_stage = (sc.lm_embeds_off < self.vision_state.tr_scratch_bytes) or (self.vision_state.aliased_saved_bytes > 0);
    var vis_embeds_bind = sc.lmEmbedsBinding();
    var use_vision_prealloc_stage = false;
    if (need_stage) {
        const stage_bytes_raw = std.math.mul(usize, total_vis_tokens, @as(usize, self.config.hidden_size) * @sizeOf(f16)) catch return error.Overflow;
        if (self.vision_state.stage_buf != null and self.vision_state.stage_bytes >= stage_bytes_raw) {
            vis_embeds_bind = .{ .buffer = self.vision_state.stage_buf.?, .offset = 0 };
            use_vision_prealloc_stage = true;
        } else if (self.mm_scratch.stage_buf != null and self.mm_scratch.stage_bytes >= stage_bytes_raw) {
            vis_embeds_bind = .{ .buffer = self.mm_scratch.stage_buf.?, .offset = 0 };
        } else {
            const facts = try sysinfo.Facts.read();
            const dev_info = try self.device.info();
            const wired_budget = opts.budget_override orelse budget_mod.Budget.fromHost(facts, dev_info, .{});
            vis_embeds_bind = try self.mm_scratch.ensureStageBuffer(
                self.device,
                self.compute,
                stage_bytes_raw,
                wired_budget,
            );
        }
    }

    try self.compute.makeVisionFramesResident(frames);
    defer self.compute.removeVisionFramesResident(frames) catch |err| {
        self.mm_scratch.teardown_errors += 1;
        self.mm_scratch.last_teardown_error = err;
    };

    const vis_t0 = try vmstat.nowNs();
    const use_ane_offload = (!vcfg.is_inkling2_vision and
        rt.placement == .ane and
        self.vision_state.ane_offload != null and
        vcfg.spatial_merge == 1 and
        total_patches <= self.vision_state.ane_offload.?.token_bucket and
        total_vis_tokens == total_patches);
    {
        var vframe = try self.compute.beginFrame(self.timeout_ms);
        var vframe_active = true;
        errdefer if (vframe_active) vframe.abort();

        var first_dispatch = true;
        if (ink_plan_opt) |ink_plan| {
            var tube: u32 = 0;
            while (tube < tube_count) : (tube += 1) {
                const f0_idx: usize = @as(usize, tube) * eff_t_patch;
                const tok_off = tube * ink_plan.seq_tokens;
                const barrier = !first_dispatch;
                first_dispatch = false;
                switch (fmt0) {
                    .bgra8 => try pipes.encodeInkling2PatchifyEmbedBgra8(
                        &vframe,
                        frames[f0_idx],
                        ink_plan,
                        vcfg.patch_size,
                        vcfg.spatial_merge,
                        vcfg.vis_hidden,
                        vcfg.posemb_grid_size,
                        tok_off,
                        vcfg.has_cls_token,
                        eff_norm,
                        pe.weight,
                        pe.bias,
                        pe.pos_embed,
                        pe.class_embed,
                        pe.cls_pos_embed,
                        sc.hiddenABinding(),
                        pe.dtype,
                        .f16,
                        barrier,
                    ),
                    .nv12 => try pipes.encodeInkling2PatchifyEmbedNv12(
                        &vframe,
                        frames[f0_idx],
                        ink_plan,
                        vcfg.patch_size,
                        vcfg.spatial_merge,
                        vcfg.vis_hidden,
                        vcfg.posemb_grid_size,
                        tok_off,
                        vcfg.has_cls_token,
                        is_full_range,
                        eff_norm,
                        pe.weight,
                        pe.bias,
                        pe.pos_embed,
                        pe.class_embed,
                        pe.cls_pos_embed,
                        sc.hiddenABinding(),
                        pe.dtype,
                        .f16,
                        barrier,
                    ),
                    else => unreachable,
                }
            }
        } else {
            const plan = anyres_plan_opt.?;
            var tube: u32 = 0;
            while (tube < tube_count) : (tube += 1) {
                const f0_idx: usize = @as(usize, tube) * eff_t_patch;
                const f1_opt: ?metal.VisionFrame = if (eff_t_patch == 2)
                    frames[@min(f0_idx + 1, frames.len - 1)]
                else
                    null;
                const tube_off = tube * plan.total_patches;
                for (plan.activeTiles()) |tile| {
                    var t_spec = tile;
                    t_spec.token_offset = tube_off + tile.token_offset;
                    const barrier = !first_dispatch;
                    first_dispatch = false;
                    switch (fmt0) {
                        .bgra8 => try pipes.encodeAnyResPatchifyEmbedBgra8(
                            &vframe,
                            frames[f0_idx],
                            f1_opt,
                            width,
                            height,
                            t_spec,
                            vcfg.patch_size,
                            eff_t_patch,
                            vcfg.vis_hidden,
                            vcfg.posemb_grid_size,
                            eff_norm,
                            pe.weight,
                            pe.bias,
                            pe.pos_embed,
                            sc.hiddenABinding(),
                            pe.dtype,
                            .f16,
                            barrier,
                        ),
                        .nv12 => try pipes.encodeAnyResPatchifyEmbedNv12(
                            &vframe,
                            frames[f0_idx],
                            f1_opt,
                            width,
                            height,
                            t_spec,
                            vcfg.patch_size,
                            eff_t_patch,
                            vcfg.vis_hidden,
                            vcfg.posemb_grid_size,
                            is_full_range,
                            eff_norm,
                            pe.weight,
                            pe.bias,
                            pe.pos_embed,
                            sc.hiddenABinding(),
                            pe.dtype,
                            .f16,
                            barrier,
                        ),
                        else => unreachable,
                    }
                }
            }
        }

        if (use_ane_offload) {
            const vsig = try vframe.commit();
            vframe_active = false;
            try self.waitWithTimeoutDrain(vsig);
        } else {
            const emitted = if (ink_plan_opt) |ink_plan|
                try rt.encodeTowerForwardWithPreNorm(
                    &vframe,
                    pe.pre_norm,
                    self.vision_state.blocks,
                    merger,
                    ink_plan.grid_h,
                    ink_plan.grid_w,
                    tube_count,
                    true,
                )
            else blk: {
                const plan = anyres_plan_opt.?;
                const tile0 = plan.tiles[0];
                break :blk try rt.encodeTowerForwardWithPreNorm(
                    &vframe,
                    pe.pre_norm,
                    self.vision_state.blocks,
                    merger,
                    tile0.grid_h,
                    tile0.grid_w,
                    tube_count * plan.num_tiles,
                    true,
                );
            };
            std.debug.assert(emitted == total_vis_tokens);

            if (need_stage) {
                try self.moe_pipes.encodeCopyStrided(&vframe, .{
                    .src = sc.lmEmbedsBinding(),
                    .dst = vis_embeds_bind,
                    .num_rows = total_vis_tokens,
                    .copy_cols = self.config.hidden_size,
                    .src_stride = self.config.hidden_size,
                    .dst_stride = self.config.hidden_size,
                }, true);
            }
            const vsig = try vframe.commit();
            vframe_active = false;
            try self.waitWithTimeoutDrain(vsig);
        }
    }
    if (use_ane_offload) {
        const offload = &(self.vision_state.ane_offload.?);
        const patch_src = sc.hiddenAF16();
        {
            var in_lock = try offload.in_frame.lockPlane(0, false);
            errdefer in_lock.release();
            const vis_row_bytes: usize = @as(usize, vcfg.vis_hidden) * @sizeOf(f16);
            for (0..offload.token_bucket) |row_idx| {
                const row_bytes = in_lock.rowBytes(@intCast(row_idx));
                @memset(row_bytes, 0);
                if (row_idx < total_patches) {
                    const src_slice = std.mem.sliceAsBytes(patch_src[row_idx * vcfg.vis_hidden .. (row_idx + 1) * vcfg.vis_hidden]);
                    @memcpy(row_bytes[0..vis_row_bytes], src_slice);
                }
            }
            try in_lock.unlock();
        }
        _ = try offload.predictZeroCopy();
        {
            var out_lock = try offload.out_frame.lockPlane(0, true);
            errdefer out_lock.release();
            const dst_embeds: []f16 = if (need_stage and use_vision_prealloc_stage and self.vision_state.stage_arena != null)
                @alignCast(std.mem.bytesAsSlice(f16, self.vision_state.stage_arena.?.bytes()))
            else if (need_stage and self.mm_scratch.stage_arena != null)
                @alignCast(std.mem.bytesAsSlice(f16, self.mm_scratch.stage_arena.?.bytes()))
            else
                sc.lmEmbedsF16();
            const lm_h: usize = self.config.hidden_size;
            const lm_row_bytes: usize = lm_h * @sizeOf(f16);
            for (0..total_vis_tokens) |row_idx| {
                const src_row = out_lock.rowBytes(@intCast(row_idx));
                const dst_slice = std.mem.sliceAsBytes(dst_embeds[row_idx * lm_h .. (row_idx + 1) * lm_h]);
                @memcpy(dst_slice, src_row[0..lm_row_bytes]);
            }
            try out_lock.unlock();
        }
    }
    const vis_t1 = try vmstat.nowNs();
    const vision_encode_us: f64 = @as(f64, @floatFromInt(vis_t1 - vis_t0)) / 1000.0;

    const grid: vision_mod.VisionGridSpec = if (ink_plan_opt) |ink_plan| .{
        .grid_t = tube_count,
        .grid_h = ink_plan.merged_h,
        .grid_w = ink_plan.merged_w,
        .temporal_stride = 1,
    } else anyres_plan_opt.?.toVisionGridSpec(tube_count, 1);

    const vis_host_f16: []const f16 = if (need_stage and use_vision_prealloc_stage and self.vision_state.stage_arena != null)
        @alignCast(std.mem.bytesAsSlice(f16, self.vision_state.stage_arena.?.bytes()))
    else if (need_stage and self.mm_scratch.stage_arena != null)
        @alignCast(std.mem.bytesAsSlice(f16, self.mm_scratch.stage_arena.?.bytes()))
    else
        sc.lmEmbedsF16();
    const vis_byte_len = std.math.mul(usize, total_vis_tokens, @as(usize, self.config.hidden_size) * @sizeOf(f16)) catch return error.Overflow;
    const vis_host_bytes = std.mem.sliceAsBytes(vis_host_f16)[0..vis_byte_len];
    try tryInsertVisionEmbedCache(
        self,
        opts,
        total_vis_tokens,
        grid,
        width,
        height,
        @intCast(frames.len),
        vis_host_bytes,
    );
    const eff_digest = resolveEffectiveMediaDigest(opts, grid, width, height, @intCast(frames.len), vis_host_bytes);

    return executeMultimodalPrefillWithEmbeddings(
        self,
        allocator,
        prefix_tokens,
        suffix_tokens,
        total_vis_tokens,
        grid,
        vis_embeds_bind,
        width,
        height,
        @intCast(frames.len),
        all_zc,
        all_aligned,
        vision_encode_us,
        false,
        true,
        rt.placement,
        eff_digest,
        opts,
    );
}

pub const VisionAmfSource = union(enum) {
    main: GraphModel.AmfSource,
    sidecar: *const amf.Parsed,

    fn find(self: VisionAmfSource, name: []const u8) ?*const amf.TensorEntry {
        return switch (self) {
            .main => |m| m.find(name),
            .sidecar => |p| p.find(name),
        };
    }

    fn entries(self: VisionAmfSource) []const amf.TensorEntry {
        return switch (self) {
            .main => |m| m.entries(),
            .sidecar => |p| p.entries,
        };
    }
};

pub fn isVisionAmfName(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "visual.") or
        std.mem.startsWith(u8, name, "vision.") or
        std.mem.startsWith(u8, name, "aligner.") or
        std.mem.startsWith(u8, name, "multi_modal_projector.") or
        std.mem.eql(u8, name, "image_start") or
        std.mem.eql(u8, name, "image_end") or
        std.mem.eql(u8, name, "image_newline");
}

pub fn amfToFloatDType(dt: amf.DType) ?quant.FloatDType {
    return switch (dt) {
        .f16 => .f16,
        .bf16 => .bf16,
        else => null,
    };
}

pub fn floatToScalarDType(dt: quant.FloatDType) hybrid.ScalarDType {
    return switch (dt) {
        .f16 => .f16,
        .bf16 => .bf16,
    };
}

pub fn amfToScalarDType(dt: amf.DType) ?hybrid.ScalarDType {
    return switch (dt) {
        .f16 => .f16,
        .bf16 => .bf16,
        .f32 => .f32,
        else => null,
    };
}

pub fn integerExactSqrt(val: u64) ?u32 {
    if (val == 0) return 0;
    const root: u64 = std.math.sqrt(val);
    if (root * root != val or root > std.math.maxInt(u32)) return null;
    return @intCast(root);
}

pub fn findVisionStemEntry(vsrc: VisionAmfSource, stem: []const u8) ?*const amf.TensorEntry {
    var alt_buf: [128]u8 = undefined;
    const w_name = std.fmt.bufPrint(&alt_buf, "{s}.weight", .{stem}) catch return null;
    return vsrc.find(w_name) orelse vsrc.find(stem);
}

pub fn findVisionStemFirst(vsrc: VisionAmfSource, stems: []const []const u8) ?struct { entry: *const amf.TensorEntry, stem: []const u8 } {
    for (stems) |s| {
        if (findVisionStemEntry(vsrc, s)) |e| return .{ .entry = e, .stem = s };
    }
    return null;
}

pub fn findVisionPrefix(vsrc: VisionAmfSource) ?[]const u8 {
    const prefixes = [_][]const u8{ "visual.", "vision." };
    var buf: [64]u8 = undefined;
    for (prefixes) |pfx| {
        const stem = std.fmt.bufPrint(&buf, "{s}blocks.0.norm1", .{pfx}) catch continue;
        if (findVisionStemEntry(vsrc, stem) != null) return pfx;
    }
    return null;
}

pub fn entryFlattenedCols(e: *const amf.TensorEntry) ?u32 {
    if (e.rank < 2 or e.rank > 5) return null;
    var cols: u64 = 1;
    for (1..e.rank) |i| {
        cols = std.math.mul(u64, cols, e.shape[i]) catch return null;
    }
    if (cols > std.math.maxInt(u32)) return null;
    return @intCast(cols);
}

pub fn inferVisionConfigFromEntries(
    vsrc: VisionAmfSource,
    lm_hidden: u32,
    max_patches: u32,
) GraphLoadError!vision_mod.VisionTowerConfig {
    const pfx = findVisionPrefix(vsrc) orelse return .{ .has_vision = false };
    var buf: [128]u8 = undefined;

    const norm0 = findVisionStemEntry(vsrc, std.fmt.bufPrint(&buf, "{s}blocks.0.norm1", .{pfx}) catch unreachable) orelse
        return .{ .has_vision = false };
    const vis_hidden = norm0.shape[0];
    if (vis_hidden == 0) return error.InvalidConfig;

    var num_layers: u32 = 0;
    while (num_layers < 256) : (num_layers += 1) {
        const stem = std.fmt.bufPrint(&buf, "{s}blocks.{d}.norm1", .{ pfx, num_layers }) catch return error.InvalidConfig;
        if (findVisionStemEntry(vsrc, stem) == null) break;
    }
    if (num_layers == 0) return .{ .has_vision = false };

    var head_dim: u32 = 0;
    {
        const qn_s = std.fmt.bufPrint(&buf, "{s}blocks.0.attn.q_norm", .{pfx}) catch return error.InvalidConfig;
        const qn_entry = findVisionStemEntry(vsrc, qn_s) orelse blk_kn: {
            const kn_s = std.fmt.bufPrint(&buf, "{s}blocks.0.attn.k_norm", .{pfx}) catch return error.InvalidConfig;
            break :blk_kn findVisionStemEntry(vsrc, kn_s);
        };
        if (qn_entry) |qe| {
            const d = qe.shape[0];
            if (d == 0 or d > vision_mod.MAX_VIT_HEAD_DIM or (d % 4) != 0 or (vis_hidden % d) != 0) {
                return error.TensorShapeMismatch;
            }
            head_dim = d;
        }
    }
    if (head_dim == 0) {
        const head_candidates = [_]u32{ 72, 64, 48, 32, 16, 12, 8, 4 };
        for (head_candidates) |cand| {
            if (cand <= vision_mod.MAX_VIT_HEAD_DIM and (vis_hidden % cand) == 0) {
                head_dim = cand;
                break;
            }
        }
    }
    if (head_dim == 0) return error.InvalidConfig;
    const num_heads = vis_hidden / head_dim;

    var mlp_kind: vision_mod.VisionMlpKind = .gelu_tanh;
    var vis_inter: u32 = 0;
    const gate_s = std.fmt.bufPrint(&buf, "{s}blocks.0.mlp.gate_proj", .{pfx}) catch return error.InvalidConfig;
    if (findVisionStemEntry(vsrc, gate_s)) |ge| {
        mlp_kind = .swiglu;
        vis_inter = ge.shape[0];
    } else {
        var up_buf: [128]u8 = undefined;
        const w1_s = std.fmt.bufPrint(&buf, "{s}blocks.0.mlp.w1", .{pfx}) catch return error.InvalidConfig;
        const w3_s = std.fmt.bufPrint(&up_buf, "{s}blocks.0.mlp.w3", .{pfx}) catch return error.InvalidConfig;
        if (findVisionStemEntry(vsrc, w3_s) != null) {
            if (findVisionStemEntry(vsrc, w1_s)) |w1e| {
                mlp_kind = .swiglu;
                vis_inter = w1e.shape[0];
            }
        }
        if (vis_inter == 0) {
            var s0_buf: [128]u8 = undefined;
            var s1_buf: [128]u8 = undefined;
            var s2_buf: [128]u8 = undefined;
            const fc1_stems = [_][]const u8{
                std.fmt.bufPrint(&s0_buf, "{s}blocks.0.mlp.linear_fc1", .{pfx}) catch unreachable,
                std.fmt.bufPrint(&s1_buf, "{s}blocks.0.mlp.fc1", .{pfx}) catch unreachable,
                std.fmt.bufPrint(&s2_buf, "{s}blocks.0.mlp.w1", .{pfx}) catch unreachable,
            };
            const fc1 = findVisionStemFirst(vsrc, &fc1_stems) orelse return error.MissingTensor;
            vis_inter = fc1.entry.shape[0];
        }
    }

    var pe0_buf: [128]u8 = undefined;
    var pe1_buf: [128]u8 = undefined;
    var pe2_buf: [128]u8 = undefined;
    const pe_stems = [_][]const u8{
        std.fmt.bufPrint(&pe0_buf, "{s}patch_embed.proj", .{pfx}) catch unreachable,
        std.fmt.bufPrint(&pe1_buf, "{s}patch_embed", .{pfx}) catch unreachable,
        std.fmt.bufPrint(&pe2_buf, "{s}embed.patch_embedding", .{pfx}) catch unreachable,
    };
    const pe = (findVisionStemFirst(vsrc, &pe_stems) orelse return error.MissingTensor).entry;
    var t_patch: u32 = 1;
    var patch_size: u32 = 16;
    if (pe.rank == 5) {
        t_patch = pe.shape[2];
        patch_size = pe.shape[3];
    } else if (pe.rank == 4) {
        t_patch = 1;
        patch_size = pe.shape[2];
    } else {
        const cols = entryFlattenedCols(pe) orelse return error.TensorShapeMismatch;
        if ((cols % 6) == 0) {
            if (integerExactSqrt(cols / 6)) |p| {
                t_patch = 2;
                patch_size = p;
            } else if ((cols % 3) == 0) {
                t_patch = 1;
                patch_size = integerExactSqrt(cols / 3) orelse return error.TensorShapeMismatch;
            } else return error.TensorShapeMismatch;
        } else if ((cols % 3) == 0) {
            t_patch = 1;
            patch_size = integerExactSqrt(cols / 3) orelse return error.TensorShapeMismatch;
        } else return error.TensorShapeMismatch;
    }

    var ds_buf: [128]u8 = undefined;
    var mg_buf: [128]u8 = undefined;
    const ds_stem = std.fmt.bufPrint(&ds_buf, "{s}downsample", .{pfx}) catch unreachable;
    const mg_stem = std.fmt.bufPrint(&mg_buf, "{s}merger.gate_proj", .{pfx}) catch unreachable;
    const ds_entry = findVisionStemEntry(vsrc, ds_stem);
    const m_gate_entry = findVisionStemEntry(vsrc, mg_stem);
    const is_glm5_vision = (ds_entry != null and m_gate_entry != null);

    var merger_hidden: u32 = 0;
    var spatial_merge: u32 = 0;
    if (is_glm5_vision) {
        const ds = ds_entry.?;
        const mg = m_gate_entry.?;
        merger_hidden = mg.shape[0];
        if (ds.rank == 4) {
            if (ds.shape[1] != vis_hidden or ds.shape[2] != ds.shape[3] or ds.shape[2] == 0 or ds.shape[2] > 4) {
                return error.TensorShapeMismatch;
            }
            spatial_merge = ds.shape[2];
        } else {
            const ds_cols = entryFlattenedCols(ds) orelse return error.TensorShapeMismatch;
            for ([_]u32{ 1, 2, 3, 4 }) |sm| {
                if (sm * sm * vis_hidden == ds_cols) {
                    spatial_merge = sm;
                    break;
                }
            }
        }
        if (spatial_merge == 0) return error.TensorShapeMismatch;
    } else {
        const merger_stems = [_][]const u8{
            "visual.merger.linear_fc1",
            "visual.merger.fc1",
            "visual.merger.w1",
            "visual.merger.proj",
            "visual.downsample",
            "visual.proj_in",
            "vision.merger.linear_fc1",
            "vision.merger.fc1",
            "vision.merger.w1",
            "vision.merger.proj.0",
            "aligner.linear_fc1",
            "aligner.fc1",
            "aligner.w1",
            "multi_modal_projector.linear_1",
        };
        const m1 = (findVisionStemFirst(vsrc, &merger_stems) orelse return error.MissingTensor).entry;
        merger_hidden = m1.shape[0];
        const merged_in_dim = entryFlattenedCols(m1) orelse return error.TensorShapeMismatch;
        for ([_]u32{ 1, 2, 3, 4 }) |sm| {
            if (sm * sm * vis_hidden == merged_in_dim) {
                spatial_merge = sm;
                break;
            }
        }
        if (spatial_merge == 0) return error.TensorShapeMismatch;
    }

    var cls_buf: [128]u8 = undefined;
    var cls_pos_buf: [128]u8 = undefined;
    var posemb_buf: [128]u8 = undefined;
    var qwen_posemb_buf: [128]u8 = undefined;
    var ln_pre_buf: [128]u8 = undefined;
    var ls1_buf: [128]u8 = undefined;
    const cls_stem = std.fmt.bufPrint(&cls_buf, "{s}embed.class_embedding", .{pfx}) catch unreachable;
    const cls_pos_stem = std.fmt.bufPrint(&cls_pos_buf, "{s}embed.cls_position_embedding", .{pfx}) catch unreachable;
    const posemb_stem = std.fmt.bufPrint(&posemb_buf, "{s}embed.position_embedding", .{pfx}) catch unreachable;
    const qwen_posemb_stem = std.fmt.bufPrint(&qwen_posemb_buf, "{s}pos_embed", .{pfx}) catch unreachable;
    const ln_pre_stem = std.fmt.bufPrint(&ln_pre_buf, "{s}ln_pre", .{pfx}) catch unreachable;
    const ls1_stem = std.fmt.bufPrint(&ls1_buf, "{s}blocks.0.ls_1.gamma", .{pfx}) catch unreachable;

    const has_cls_emb = (findVisionStemEntry(vsrc, cls_stem) != null and findVisionStemEntry(vsrc, cls_pos_stem) != null);
    const ink_posemb_entry = findVisionStemEntry(vsrc, posemb_stem);
    const qwen_posemb_entry = findVisionStemEntry(vsrc, qwen_posemb_stem);
    const posemb_entry = ink_posemb_entry orelse qwen_posemb_entry;
    const has_ln_pre = (findVisionStemEntry(vsrc, ln_pre_stem) != null);
    const has_ls1 = (vsrc.find(ls1_stem) != null);
    const is_inkling2_vision = (has_cls_emb or has_ls1 or (has_ln_pre and ink_posemb_entry != null));
    const is_qwen3_vl_vision = (!is_inkling2_vision and !is_glm5_vision and qwen_posemb_entry != null);

    const posemb_grid_size: u32 = if (posemb_entry) |pe_pos|
        integerExactSqrt(pe_pos.shape[0]) orelse return error.TensorShapeMismatch
    else
        0;
    if (is_inkling2_vision and mlp_kind == .gelu_tanh) {
        mlp_kind = .gelu_exact;
    }

    const cfg: vision_mod.VisionTowerConfig = .{
        .has_vision = true,
        .num_layers = num_layers,
        .vis_hidden = vis_hidden,
        .vis_intermediate = vis_inter,
        .num_heads = num_heads,
        .head_dim = head_dim,
        .lm_hidden = lm_hidden,
        .merger_hidden = merger_hidden,
        .patch_size = patch_size,
        .t_patch = t_patch,
        .spatial_merge = spatial_merge,
        .max_patches = max_patches,
        .mlp_kind = mlp_kind,
        .qkv_layout = .split_3hd,
        .rope_interleaved = is_inkling2_vision,
        .rope_theta = 10000.0,
        .is_inkling2_vision = is_inkling2_vision,
        .has_cls_token = has_cls_emb,
        .posemb_grid_size = posemb_grid_size,
        .layer_norm_eps = if (is_inkling2_vision or is_glm5_vision) 1e-5 else 1e-6,
        .rope_swap_hw_axes = is_inkling2_vision,
        .apply_rope_on_split_qkv = is_inkling2_vision,
        .rope_global_half_split = is_glm5_vision or is_qwen3_vl_vision,
        .swiglu_limit = if (is_glm5_vision) 10.0 else 0.0,
        .channel_first_spatial_merge = is_glm5_vision,
        .merger_is_swiglu = is_glm5_vision,
    };
    try cfg.validate();
    return cfg;
}

pub const VisionTensorResolver = struct {
    vsrc: VisionAmfSource,
    entries: []const amf.TensorEntry,
    base_ptr: usize,
    shards: []const WeightShard,
    entry_shard: []const u16,
    entry_offsets: []const u64,
    single_buf: ?metal.Buffer = null,

    fn bindingForEntry(self: *const VisionTensorResolver, e: *const amf.TensorEntry) GraphLoadError!metal.BufferBinding {
        const idx = (@intFromPtr(e) - self.base_ptr) / @sizeOf(amf.TensorEntry);
        const off = self.entry_offsets[idx];
        if (self.single_buf) |sb| {
            return .{ .buffer = sb, .offset = off };
        }
        const si = self.entry_shard[idx];
        if (si == std.math.maxInt(u16)) return error.MissingTensor;
        return .{ .buffer = self.shards[si].buffer, .offset = off };
    }

    fn bindOptionalBias(self: *const VisionTensorResolver, stem: []const u8, expected_len: u32) GraphLoadError!?struct {
        bind: metal.BufferBinding,
        dtype: quant.FloatDType,
    } {
        var b_buf: [144]u8 = undefined;
        const b_name = std.fmt.bufPrint(&b_buf, "{s}.bias", .{stem}) catch return error.MissingTensor;
        const be = self.vsrc.find(b_name) orelse return null;
        if (be.shape[0] != expected_len) return error.TensorShapeMismatch;
        const fdt = amfToFloatDType(try be.dataType()) orelse return error.UnsupportedDType;
        return .{ .bind = try self.bindingForEntry(be), .dtype = fdt };
    }

    fn bindOptionalScale(self: *const VisionTensorResolver, name: []const u8, expected_len: u32) GraphLoadError!?vision_mod.VisionScaleWeight {
        const se = self.vsrc.find(name) orelse return null;
        if (se.shape[0] != expected_len) return error.TensorShapeMismatch;
        const fdt = amfToFloatDType(try se.dataType()) orelse return error.UnsupportedDType;
        return .{
            .gamma = try self.bindingForEntry(se),
            .dtype = fdt,
        };
    }

    fn bindNorm(self: *const VisionTensorResolver, stem: []const u8, expected_len: u32, eps: f32) GraphLoadError!vision_mod.VisionNormWeight {
        const we = findVisionStemEntry(self.vsrc, stem) orelse return error.MissingTensor;
        if (we.shape[0] != expected_len) return error.TensorShapeMismatch;
        const fdt = amfToFloatDType(try we.dataType()) orelse return error.UnsupportedDType;
        const gamma = try self.bindingForEntry(we);
        const bias = try self.bindOptionalBias(stem, expected_len);
        return .{
            .gamma = gamma,
            .beta = if (bias) |b| b.bind else null,
            .dtype = fdt,
            .kind = if (bias != null) .layer_norm else .rms_norm,
            .eps = eps,
        };
    }

    fn bindLinear(
        self: *const VisionTensorResolver,
        stems: []const []const u8,
        expected_n: u32,
        expected_k: u32,
    ) GraphLoadError!vision_mod.VisionLinearWeight {
        const found = findVisionStemFirst(self.vsrc, stems) orelse return error.MissingTensor;
        const e = found.entry;
        const actual_k = entryFlattenedCols(e) orelse return error.TensorShapeMismatch;
        if (e.shape[0] != expected_n or actual_k != expected_k) return error.TensorShapeMismatch;
        const base_bind = try self.bindingForEntry(e);
        const bias = try self.bindOptionalBias(found.stem, expected_n);
        const dt = try e.dataType();
        if (dt == .q4_affine) {
            return .{ .q4_affine = .{
                .qweight = base_bind,
                .scale_bias = .{ .buffer = base_bind.buffer, .offset = base_bind.offset + e.params_offset },
                .group_size = if (e.group_size > 0) e.group_size else 64,
                .bias = if (bias) |b| b.bind else null,
                .bias_dtype = if (bias) |b| b.dtype else .f16,
            } };
        }
        const fdt = amfToFloatDType(dt) orelse return error.UnsupportedDType;
        return .{ .dense = .{
            .weight = base_bind,
            .dtype = fdt,
            .bias = if (bias) |b| b.bind else null,
        } };
    }
};

pub fn bindVisionWeights(
    allocator: std.mem.Allocator,
    res: *const VisionTensorResolver,
    cfg: vision_mod.VisionTowerConfig,
) GraphLoadError!struct {
    blocks: []vision_mod.VisionBlockWeights,
    merger: vision_mod.VisionMergerWeights,
    patch_embed: VisionPatchEmbedWeights,
} {
    const pfx = findVisionPrefix(res.vsrc) orelse return error.MissingTensor;
    const vis_h = cfg.vis_hidden;
    const vis_inter = cfg.vis_intermediate;
    const merged_in_dim = try cfg.mergedInDim();

    var pe0_b: [128]u8 = undefined;
    var pe1_b: [128]u8 = undefined;
    var pe2_b: [128]u8 = undefined;
    const pe_stems = [_][]const u8{
        std.fmt.bufPrint(&pe0_b, "{s}patch_embed.proj", .{pfx}) catch unreachable,
        std.fmt.bufPrint(&pe1_b, "{s}patch_embed", .{pfx}) catch unreachable,
        std.fmt.bufPrint(&pe2_b, "{s}embed.patch_embedding", .{pfx}) catch unreachable,
    };
    const pe_found = findVisionStemFirst(res.vsrc, &pe_stems) orelse return error.MissingTensor;
    const expected_in_dim = 3 * cfg.t_patch * cfg.patch_size * cfg.patch_size;
    const actual_cols = entryFlattenedCols(pe_found.entry) orelse return error.TensorShapeMismatch;
    if (pe_found.entry.shape[0] != vis_h or actual_cols != expected_in_dim) {
        return error.TensorShapeMismatch;
    }
    const pe_dtype = amfToFloatDType(try pe_found.entry.dataType()) orelse return error.UnsupportedDType;
    const pe_bias = try res.bindOptionalBias(pe_found.stem, vis_h);

    var pos0_b: [128]u8 = undefined;
    var pos1_b: [128]u8 = undefined;
    const pos_stems = [_][]const u8{
        std.fmt.bufPrint(&pos0_b, "{s}embed.position_embedding", .{pfx}) catch unreachable,
        std.fmt.bufPrint(&pos1_b, "{s}pos_embed", .{pfx}) catch unreachable,
    };
    const pos_bind: ?metal.BufferBinding = if (findVisionStemFirst(res.vsrc, &pos_stems)) |pf|
        try res.bindingForEntry(pf.entry)
    else
        null;

    var cls_b: [128]u8 = undefined;
    const cls_stem = std.fmt.bufPrint(&cls_b, "{s}embed.class_embedding", .{pfx}) catch unreachable;
    const class_embed_bind: ?metal.BufferBinding = if (findVisionStemEntry(res.vsrc, cls_stem)) |ce| blk: {
        if (ce.shape[0] != vis_h) return error.TensorShapeMismatch;
        break :blk try res.bindingForEntry(ce);
    } else null;

    var cls_pos_b: [128]u8 = undefined;
    const cls_pos_stem = std.fmt.bufPrint(&cls_pos_b, "{s}embed.cls_position_embedding", .{pfx}) catch unreachable;
    const cls_pos_embed_bind: ?metal.BufferBinding = if (findVisionStemEntry(res.vsrc, cls_pos_stem)) |cpe| blk: {
        if (cpe.shape[0] != vis_h) return error.TensorShapeMismatch;
        break :blk try res.bindingForEntry(cpe);
    } else null;

    var ln_pre_b: [128]u8 = undefined;
    const ln_pre_stem = std.fmt.bufPrint(&ln_pre_b, "{s}ln_pre", .{pfx}) catch unreachable;
    const pre_norm: ?vision_mod.VisionNormWeight = if (findVisionStemEntry(res.vsrc, ln_pre_stem) != null)
        try res.bindNorm(ln_pre_stem, vis_h, cfg.layer_norm_eps)
    else
        null;

    const patch_embed: VisionPatchEmbedWeights = .{
        .weight = try res.bindingForEntry(pe_found.entry),
        .dtype = pe_dtype,
        .bias = if (pe_bias) |b| b.bind else null,
        .pos_embed = pos_bind,
        .class_embed = class_embed_bind,
        .cls_pos_embed = cls_pos_embed_bind,
        .pre_norm = pre_norm,
        .in_dim = expected_in_dim,
    };

    const blocks = try allocator.alloc(vision_mod.VisionBlockWeights, cfg.num_layers);
    errdefer allocator.free(blocks);

    var b0: [128]u8 = undefined;
    var b1: [128]u8 = undefined;
    var b2: [128]u8 = undefined;
    var b3: [128]u8 = undefined;
    for (0..cfg.num_layers) |l| {
        const n1_stem = std.fmt.bufPrint(&b0, "{s}blocks.{d}.norm1", .{ pfx, l }) catch unreachable;
        const norm1 = try res.bindNorm(n1_stem, vis_h, cfg.layer_norm_eps);
        const n2_stem = std.fmt.bufPrint(&b1, "{s}blocks.{d}.norm2", .{ pfx, l }) catch unreachable;
        const norm2 = try res.bindNorm(n2_stem, vis_h, cfg.layer_norm_eps);

        const ls1_name = std.fmt.bufPrint(&b2, "{s}blocks.{d}.ls_1.gamma", .{ pfx, l }) catch unreachable;
        const ls1 = try res.bindOptionalScale(ls1_name, vis_h);
        const ls2_name = std.fmt.bufPrint(&b3, "{s}blocks.{d}.ls_2.gamma", .{ pfx, l }) catch unreachable;
        const ls2 = try res.bindOptionalScale(ls2_name, vis_h);

        const qkv_stems = [_][]const u8{
            std.fmt.bufPrint(&b0, "{s}blocks.{d}.attn.qkv", .{ pfx, l }) catch unreachable,
            std.fmt.bufPrint(&b1, "{s}blocks.{d}.attn.wqkv", .{ pfx, l }) catch unreachable,
        };
        var qkv: vision_mod.VisionLinearWeight = undefined;
        var q_proj_opt: ?vision_mod.VisionLinearWeight = null;
        var k_proj_opt: ?vision_mod.VisionLinearWeight = null;
        var v_proj_opt: ?vision_mod.VisionLinearWeight = null;
        if (findVisionStemFirst(res.vsrc, &qkv_stems) != null) {
            qkv = try res.bindLinear(&qkv_stems, 3 * vis_h, vis_h);
        } else {
            const q_s = [_][]const u8{std.fmt.bufPrint(&b0, "{s}blocks.{d}.attn.q_proj", .{ pfx, l }) catch unreachable};
            const k_s = [_][]const u8{std.fmt.bufPrint(&b1, "{s}blocks.{d}.attn.k_proj", .{ pfx, l }) catch unreachable};
            const v_s = [_][]const u8{std.fmt.bufPrint(&b2, "{s}blocks.{d}.attn.v_proj", .{ pfx, l }) catch unreachable};
            q_proj_opt = try res.bindLinear(&q_s, vis_h, vis_h);
            k_proj_opt = try res.bindLinear(&k_s, vis_h, vis_h);
            v_proj_opt = try res.bindLinear(&v_s, vis_h, vis_h);
            qkv = q_proj_opt.?;
        }

        const proj_stems = [_][]const u8{
            std.fmt.bufPrint(&b0, "{s}blocks.{d}.attn.proj", .{ pfx, l }) catch unreachable,
            std.fmt.bufPrint(&b1, "{s}blocks.{d}.attn.wo", .{ pfx, l }) catch unreachable,
        };
        const proj = try res.bindLinear(&proj_stems, vis_h, vis_h);

        const qn_stem = std.fmt.bufPrint(&b2, "{s}blocks.{d}.attn.q_norm", .{ pfx, l }) catch unreachable;
        const kn_stem = std.fmt.bufPrint(&b3, "{s}blocks.{d}.attn.k_norm", .{ pfx, l }) catch unreachable;
        const q_norm_opt: ?vision_mod.VisionNormWeight = if (findVisionStemEntry(res.vsrc, qn_stem) != null)
            try res.bindNorm(qn_stem, cfg.head_dim, cfg.layer_norm_eps)
        else
            null;
        const k_norm_opt: ?vision_mod.VisionNormWeight = if (findVisionStemEntry(res.vsrc, kn_stem) != null)
            try res.bindNorm(kn_stem, cfg.head_dim, cfg.layer_norm_eps)
        else
            null;
        if ((q_norm_opt != null) != (k_norm_opt != null)) return error.MissingTensor;

        var mlp_fc1: vision_mod.VisionLinearWeight = undefined;
        var mlp_up: ?vision_mod.VisionLinearWeight = null;
        var mlp_fc2: vision_mod.VisionLinearWeight = undefined;
        if (cfg.mlp_kind == .swiglu) {
            const g_stems = [_][]const u8{
                std.fmt.bufPrint(&b0, "{s}blocks.{d}.mlp.gate_proj", .{ pfx, l }) catch unreachable,
                std.fmt.bufPrint(&b1, "{s}blocks.{d}.mlp.w1", .{ pfx, l }) catch unreachable,
            };
            mlp_fc1 = try res.bindLinear(&g_stems, vis_inter, vis_h);
            const u_stems = [_][]const u8{
                std.fmt.bufPrint(&b0, "{s}blocks.{d}.mlp.up_proj", .{ pfx, l }) catch unreachable,
                std.fmt.bufPrint(&b1, "{s}blocks.{d}.mlp.w3", .{ pfx, l }) catch unreachable,
            };
            mlp_up = try res.bindLinear(&u_stems, vis_inter, vis_h);
            const d_stems = [_][]const u8{
                std.fmt.bufPrint(&b0, "{s}blocks.{d}.mlp.down_proj", .{ pfx, l }) catch unreachable,
                std.fmt.bufPrint(&b1, "{s}blocks.{d}.mlp.w2", .{ pfx, l }) catch unreachable,
            };
            mlp_fc2 = try res.bindLinear(&d_stems, vis_h, vis_inter);
        } else {
            const c1_stems = [_][]const u8{
                std.fmt.bufPrint(&b0, "{s}blocks.{d}.mlp.linear_fc1", .{ pfx, l }) catch unreachable,
                std.fmt.bufPrint(&b1, "{s}blocks.{d}.mlp.fc1", .{ pfx, l }) catch unreachable,
                std.fmt.bufPrint(&b2, "{s}blocks.{d}.mlp.w1", .{ pfx, l }) catch unreachable,
            };
            mlp_fc1 = try res.bindLinear(&c1_stems, vis_inter, vis_h);
            const c2_stems = [_][]const u8{
                std.fmt.bufPrint(&b0, "{s}blocks.{d}.mlp.linear_fc2", .{ pfx, l }) catch unreachable,
                std.fmt.bufPrint(&b1, "{s}blocks.{d}.mlp.fc2", .{ pfx, l }) catch unreachable,
                std.fmt.bufPrint(&b2, "{s}blocks.{d}.mlp.w2", .{ pfx, l }) catch unreachable,
            };
            mlp_fc2 = try res.bindLinear(&c2_stems, vis_h, vis_inter);
        }

        blocks[l] = .{
            .norm1 = norm1,
            .qkv = qkv,
            .q_proj = q_proj_opt,
            .k_proj = k_proj_opt,
            .v_proj = v_proj_opt,
            .q_norm = q_norm_opt,
            .k_norm = k_norm_opt,
            .proj = proj,
            .ls_1 = ls1,
            .norm2 = norm2,
            .mlp_fc1 = mlp_fc1,
            .mlp_up = mlp_up,
            .mlp_fc2 = mlp_fc2,
            .ls_2 = ls2,
            .use_window_attn = false,
        };
    }

    if (cfg.merger_is_swiglu) {
        const ds_s = [_][]const u8{std.fmt.bufPrint(&b0, "{s}downsample", .{pfx}) catch unreachable};
        const m_ds = try res.bindLinear(&ds_s, cfg.lm_hidden, merged_in_dim);

        const proj_s = [_][]const u8{std.fmt.bufPrint(&b0, "{s}merger.proj", .{pfx}) catch unreachable};
        const m_proj = try res.bindLinear(&proj_s, cfg.lm_hidden, cfg.lm_hidden);

        const post_ln_stem = std.fmt.bufPrint(&b0, "{s}post_layernorm", .{pfx}) catch unreachable;
        const m_pre_norm: ?vision_mod.VisionNormWeight = if (findVisionStemEntry(res.vsrc, post_ln_stem) != null)
            try res.bindNorm(post_ln_stem, vis_h, cfg.layer_norm_eps)
        else
            null;

        const ppn_stem = std.fmt.bufPrint(&b1, "{s}merger.post_projection_norm", .{pfx}) catch unreachable;
        const m_ppn: ?vision_mod.VisionNormWeight = if (findVisionStemEntry(res.vsrc, ppn_stem) != null)
            try res.bindNorm(ppn_stem, cfg.lm_hidden, cfg.layer_norm_eps)
        else
            null;

        const mg_s = [_][]const u8{std.fmt.bufPrint(&b0, "{s}merger.gate_proj", .{pfx}) catch unreachable};
        const mu_s = [_][]const u8{std.fmt.bufPrint(&b1, "{s}merger.up_proj", .{pfx}) catch unreachable};
        const md_s = [_][]const u8{std.fmt.bufPrint(&b2, "{s}merger.down_proj", .{pfx}) catch unreachable};
        const m_gate = try res.bindLinear(&mg_s, cfg.merger_hidden, cfg.lm_hidden);
        const m_up = try res.bindLinear(&mu_s, cfg.merger_hidden, cfg.lm_hidden);
        const m_down = try res.bindLinear(&md_s, cfg.lm_hidden, cfg.merger_hidden);

        return .{
            .blocks = blocks,
            .merger = .{
                .norm = m_pre_norm,
                .norm_placement = if (m_pre_norm != null) .pre_merge else .none,
                .fc1 = m_proj,
                .fc2 = m_down,
                .merger_hidden_size = cfg.merger_hidden,
                .act_kind = .gelu_exact,
                .downsample = m_ds,
                .post_proj_norm = m_ppn,
                .gate_proj = m_gate,
                .up_proj = m_up,
            },
            .patch_embed = patch_embed,
        };
    }

    const m1_stems = [_][]const u8{
        "visual.merger.linear_fc1",
        "visual.merger.fc1",
        "visual.merger.w1",
        "visual.merger.proj",
        "visual.downsample",
        "visual.proj_in",
        "vision.merger.linear_fc1",
        "vision.merger.fc1",
        "vision.merger.w1",
        "vision.merger.proj.0",
        "aligner.linear_fc1",
        "aligner.fc1",
        "aligner.w1",
        "multi_modal_projector.linear_1",
    };
    const m_fc1 = try res.bindLinear(&m1_stems, cfg.merger_hidden, merged_in_dim);

    const m2_stems = [_][]const u8{
        "visual.merger.linear_fc2",
        "visual.merger.fc2",
        "visual.merger.w2",
        "visual.merger.down_proj",
        "visual.proj_out",
        "vision.merger.linear_fc2",
        "vision.merger.fc2",
        "vision.merger.w2",
        "aligner.linear_fc2",
        "aligner.fc2",
        "aligner.w2",
        "multi_modal_projector.linear_2",
    };
    const m_fc2: ?vision_mod.VisionLinearWeight = if (findVisionStemFirst(res.vsrc, &m2_stems) != null)
        try res.bindLinear(&m2_stems, cfg.lm_hidden, cfg.merger_hidden)
    else if (cfg.merger_hidden == cfg.lm_hidden)
        null
    else
        return error.MissingTensor;

    const mnorm_stems = [_][]const u8{
        "visual.merger.norm",
        "vision.merger.norm",
        "aligner.norm",
        "vision.norm",
        "visual.norm",
    };
    var m_norm: ?vision_mod.VisionNormWeight = null;
    var norm_placement: vision_mod.MergerNormPlacement = .none;
    if (findVisionStemFirst(res.vsrc, &mnorm_stems)) |mn| {
        const nlen = mn.entry.shape[0];
        if (nlen == vis_h) {
            norm_placement = .pre_merge;
            m_norm = try res.bindNorm(mn.stem, vis_h, cfg.layer_norm_eps);
        } else if (nlen == merged_in_dim) {
            norm_placement = .post_merge;
            m_norm = try res.bindNorm(mn.stem, merged_in_dim, cfg.layer_norm_eps);
        } else {
            return error.TensorShapeMismatch;
        }
    }

    return .{
        .blocks = blocks,
        .merger = .{
            .norm = m_norm,
            .norm_placement = norm_placement,
            .fc1 = m_fc1,
            .fc2 = m_fc2,
            .merger_hidden_size = cfg.merger_hidden,
            .act_kind = if (cfg.mlp_kind == .gelu_exact or (cfg.rope_global_half_split and !cfg.merger_is_swiglu)) .gelu_exact else .gelu_tanh,
        },
        .patch_embed = patch_embed,
    };
}

pub fn initGraphVisionState(
    allocator: std.mem.Allocator,
    device: metal.Device,
    library: metal.Library,
    compute: *metal.Compute,
    chip: chip_profile_mod.ChipProfile,
    wired_budget: budget_mod.Budget,
    total_wired_bytes: *u64,
    vcfg: vision_mod.VisionTowerConfig,
    vis_sub_arena: ?*arena_mod.WiredArena,
    scratch_buf: metal.Buffer,
    vis_base_off: usize,
    vis_aliased_saved_bytes: usize,
    vis_scratch_bytes: usize,
    tr_scratch_bytes: usize,
    main_source: GraphModel.AmfSource,
    main_entries: []const amf.TensorEntry,
    weight_shards: []const WeightShard,
    entry_shard: []const u16,
    entry_offsets: []const u64,
    sidecar_file_opt: ?*amf.AmfFile,
    sidecar_bytes: usize,
    coreml_path_opt: ?[:0]const u8,
    placement_policy: vision_mod.VisionPlacement,
) GraphLoadError!GraphVisionState {
    if (!vcfg.has_vision) {
        return .{ .runtime = vision_mod.VisionTowerRuntime.initTextOnly() };
    }

    var rt = try vision_mod.VisionTowerRuntime.initAliased(
        device,
        library,
        vis_sub_arena.?,
        scratch_buf,
        vis_base_off,
        vcfg,
    );
    errdefer rt.deinit();

    var stage_arena_opt: ?arena_mod.WiredArena = null;
    var stage_buf_opt: ?metal.Buffer = null;
    var stage_bytes: usize = 0;
    errdefer {
        if (stage_buf_opt) |sb| {
            compute.waitIdleBestEffort();
            compute.removeResident(&.{sb}) catch |err| {
                std.debug.panic("removeResident(vision_stage) failed in errdefer: {}", .{err});
            };
            sb.close();
        }
        if (stage_arena_opt) |*sa| sa.deinit();
    }
    if (rt.scratch) |sc| {
        if (sc.lm_embeds_off < tr_scratch_bytes or vis_aliased_saved_bytes > 0) {
            const max_vis_toks = try vcfg.maxMergedTokens();
            const stage_raw = std.math.mul(usize, max_vis_toks, @as(usize, vcfg.lm_hidden) * @sizeOf(f16)) catch return error.Overflow;
            const alloc_stage_bytes = try page.alignUp(@max(stage_raw, page.APPLE_PAGE_SIZE));
            const stage_plan_bytes: u64 = if (wired_budget.enforce_process_ledger)
                alloc_stage_bytes
            else
                total_wired_bytes.* + alloc_stage_bytes;
            try wired_budget.checkPlan(stage_plan_bytes);
            var sa = try arena_mod.WiredArena.init(alloc_stage_bytes, wired_budget);
            errdefer if (stage_arena_opt == null) sa.deinit();
            const sb = try metal.Buffer.wrap(device, sa.bytes());
            errdefer if (stage_buf_opt == null) sb.close();
            try compute.makeResident(&.{sb});
            stage_arena_opt = sa;
            stage_buf_opt = sb;
            stage_bytes = alloc_stage_bytes;
            total_wired_bytes.* += alloc_stage_bytes;
        }
    }

    var sidecar_arena_opt: ?arena_mod.WiredArena = null;
    var sidecar_buf_opt: ?metal.Buffer = null;
    errdefer {
        if (sidecar_buf_opt) |sb| {
            compute.waitIdleBestEffort();
            compute.removeResident(&.{sb}) catch |err| {
                std.debug.panic("removeResident(vision_sidecar) failed in errdefer: {}", .{err});
            };
            sb.close();
        }
        if (sidecar_arena_opt) |*sa| sa.deinit();
    }

    var blocks: []vision_mod.VisionBlockWeights = &.{};
    errdefer if (blocks.len > 0) allocator.free(blocks);
    var merger: ?vision_mod.VisionMergerWeights = null;
    var patch_embed: ?VisionPatchEmbedWeights = null;
    var is_sidecar = false;

    if (sidecar_file_opt) |sf| {
        is_sidecar = true;
        const sc_entries = sf.parsed.entries;
        const alloc_bytes = try page.alignUp(@max(sidecar_bytes, page.APPLE_PAGE_SIZE));
        const vis_plan_bytes: u64 = if (wired_budget.enforce_process_ledger)
            alloc_bytes
        else
            total_wired_bytes.* + alloc_bytes;
        try wired_budget.checkPlan(vis_plan_bytes);
        var sa = try arena_mod.WiredArena.init(alloc_bytes, wired_budget);
        errdefer if (sidecar_arena_opt == null) sa.deinit();
        const sb = try metal.Buffer.wrap(device, sa.bytes());
        errdefer if (sidecar_buf_opt == null) sb.close();
        try compute.makeResident(&.{sb});
        sidecar_arena_opt = sa;
        sidecar_buf_opt = sb;
        total_wired_bytes.* += alloc_bytes;

        const sc_offs = try allocator.alloc(u64, sc_entries.len);
        defer allocator.free(sc_offs);
        @memset(sc_offs, 0);
        for (sc_entries, 0..) |*se, i| {
            const sk = try se.tensorKind();
            if (sk == .metadata or sk == .sparse_table or sk == .cold_expert) continue;
            const raw = try sf.loadBlob(se, &(sidecar_arena_opt.?));
            sc_offs[i] = sidecar_arena_opt.?.offsetOf(raw.ptr);
        }

        const resolver: VisionTensorResolver = .{
            .vsrc = .{ .sidecar = &sf.parsed },
            .entries = sc_entries,
            .base_ptr = @intFromPtr(sc_entries.ptr),
            .shards = &.{},
            .entry_shard = &.{},
            .entry_offsets = sc_offs,
            .single_buf = sb,
        };
        const bound = try bindVisionWeights(allocator, &resolver, vcfg);
        blocks = bound.blocks;
        merger = bound.merger;
        patch_embed = bound.patch_embed;
    } else {
        const resolver: VisionTensorResolver = .{
            .vsrc = .{ .main = main_source },
            .entries = main_entries,
            .base_ptr = @intFromPtr(main_entries.ptr),
            .shards = weight_shards,
            .entry_shard = entry_shard,
            .entry_offsets = entry_offsets,
            .single_buf = null,
        };
        if (findVisionPrefix(resolver.vsrc) != null) {
            const bound = try bindVisionWeights(allocator, &resolver, vcfg);
            blocks = bound.blocks;
            merger = bound.merger;
            patch_embed = bound.patch_embed;
        }
    }

    var ane_offload_opt: ?vision_mod.VisionAneOffload = null;
    errdefer if (ane_offload_opt) |*o| o.deinit();
    var ane_cal_opt: ?vision_mod.VisionAneCalibration = null;
    if (coreml_path_opt) |coreml_path| {
        var offload = try vision_mod.VisionAneOffload.initFromPath(
            device,
            coreml_path,
            vcfg.max_patches,
            vcfg.vis_hidden,
            vcfg.lm_hidden,
            false,
        );
        errdefer offload.deinit();
        var est_gpu_us: f64 = 250.0;
        const sm = vcfg.spatial_merge;
        const tile_patches = sm * sm;
        const cal_tiles: u32 = if (tile_patches > 0 and offload.token_bucket >= tile_patches and (offload.token_bucket % tile_patches) == 0 and offload.token_bucket <= vcfg.max_patches)
            offload.token_bucket / tile_patches
        else
            1;
        if (blocks.len == vcfg.num_layers and merger != null and tile_patches > 0 and cal_tiles * tile_patches <= vcfg.max_patches) {
            if (rt.scratch) |sc| {
                const coords_sl = sc.coordsSlice();
                const bounds_sl = sc.windowBoundsSlice();
                for (0..cal_tiles) |ti| {
                    const tile_base: u32 = @intCast(ti * tile_patches);
                    for (0..sm) |gh| {
                        for (0..sm) |gw| {
                            const p_i = tile_base + @as(u32, @intCast(gh * sm + gw));
                            coords_sl[p_i] = .{ .h = @intCast(gh), .w = @intCast(gw) };
                            bounds_sl[p_i] = .{ .kv_start = tile_base, .kv_end = tile_base + tile_patches };
                        }
                    }
                }
                const t0 = try vmstat.nowNs();
                var f = try compute.beginFrame(5000);
                errdefer f.abort();
                _ = rt.encodeTowerForward(&f, blocks, merger.?, sm, sm, cal_tiles, false) catch return error.InvalidConfig;
                const sig = try f.commit();
                try compute.wait(sig, 5000);
                const t1 = try vmstat.nowNs();
                est_gpu_us = @max(1.0, @as(f64, @floatFromInt(t1 - t0)) / 1000.0);
            }
        }
        var cal = try offload.calibrateAgainstGpuUs(chip, est_gpu_us, 1, 3, placement_policy);
        if (vcfg.spatial_merge > 1) {
            cal.selected = .gpu;
        }
        rt.placement = cal.selected;
        rt.ane_calibration = cal;
        ane_offload_opt = offload;
        ane_cal_opt = cal;
    }

    return .{
        .runtime = rt,
        .blocks = blocks,
        .merger = merger,
        .patch_embed = patch_embed,
        .sidecar_arena = sidecar_arena_opt,
        .sidecar_buf = sidecar_buf_opt,
        .stage_arena = stage_arena_opt,
        .stage_buf = stage_buf_opt,
        .stage_bytes = stage_bytes,
        .ane_offload = ane_offload_opt,
        .ane_calibration = ane_cal_opt,
        .aliased_saved_bytes = vis_aliased_saved_bytes,
        .scratch_bytes = vis_scratch_bytes,
        .tr_scratch_bytes = tr_scratch_bytes,
        .is_sidecar = is_sidecar,
    };
}

fn computeLogitsParity(a: []const f16, b: []const f16) struct { max_abs_diff: f64, cos_sim: f64 } {
    var max_abs: f64 = 0.0;
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        const af: f64 = @floatCast(av);
        const bf: f64 = @floatCast(bv);
        const diff = @abs(af - bf);
        if (diff > max_abs) max_abs = diff;
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return .{
        .max_abs_diff = max_abs,
        .cos_sim = if (denom > 0.0) dot / denom else 1.0,
    };
}

test "M9.23 G35 wide-chunk multimodal prefill parity vs narrow tree64 (GDN+QSA + ViT sidecar)" {
    const synth_fixtures = @import("synth_fixtures.zig");
    const allocator = std.testing.allocator;

    const tmp_dir = try synth_fixtures.makeTestTempDir(allocator, "m923_g35_qwen4_mm");
    defer {
        synth_fixtures.removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    var bundle = try synth_fixtures.buildSynthQwen4TestBundle(allocator, 8, 2, 0, 1, 0, null);
    defer bundle.deinit(allocator);
    bundle.cfg.qsa_window_size = 0;

    const vis_bytes = try synth_fixtures.buildSynthVisionTowerAmfBytes(allocator, .{
        .num_layers = 2,
        .vis_hidden = 64,
        .vis_intermediate = 128,
        .lm_hidden = bundle.cfg.hidden_size,
        .merger_hidden = 128,
        .patch_size = 16,
        .t_patch = 2,
        .spatial_merge = 2,
        .q4_qkv = true,
    });
    defer allocator.free(vis_bytes);
    const vis_path = try std.fs.path.joinZ(allocator, &.{ tmp_dir, "vision_g35.amf" });
    defer {
        synth_fixtures.removeTestFile(vis_path);
        allocator.free(vis_path);
    }
    try synth_fixtures.writeBytesFile(vis_path, vis_bytes);

    var wide_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
        .vision_amf_path = vis_path,
        .vision_max_patches = 256,
    });
    defer wide_m.deinit(allocator);

    var narrow_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .tree64,
        .vision_amf_path = vis_path,
        .vision_max_patches = 256,
    });
    defer narrow_m.deinit(allocator);

    try std.testing.expect(wide_m.usesWideGpuPrefill());
    try std.testing.expectEqual(@as(u32, 64), wide_m.wide_prefill_max_tokens);
    try std.testing.expect(wide_m.visionAliasedSavedBytes() > 0);
    try std.testing.expect(wide_m.vision_state.stage_buf != null);
    try std.testing.expect(!narrow_m.usesWideGpuPrefill());

    // 256x256 HEVC 2-frame clip -> 16x16 raw patches -> 2x2 merge -> 8x8 = 64 visual tokens.
    // Total tokens = 13 prefix + 64 vision + 19 suffix = 96 (> wide_cap=64 and > tree_cap=16),
    // exercising partial visual overlap across wide chunk boundary [0..64) and [64..96).
    const clip = try metal.VtClip.encodeTestClip(.hevc, 256, 256, 2, 30);
    defer clip.close();
    const dec_w = try metal.VtDecodeSession.init(wide_m.device, clip, .nv12);
    defer dec_w.close();
    const fw0 = try dec_w.decodeFrame(clip, 0);
    defer fw0.close();
    const fw1 = try dec_w.decodeFrame(clip, 1);
    defer fw1.close();

    const dec_n = try metal.VtDecodeSession.init(narrow_m.device, clip, .nv12);
    defer dec_n.close();
    const fn0 = try dec_n.decodeFrame(clip, 0);
    defer fn0.close();
    const fn1 = try dec_n.decodeFrame(clip, 1);
    defer fn1.close();

    const prefix = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49 };
    const suffix = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75 };

    try wide_m.preallocateMultimodalScratch(allocator, .{});
    const host_allocs_before = wide_m.mm_scratch.host_alloc_count;
    const stage_allocs_before = wide_m.mm_scratch.stage_alloc_count;

    const res_wide = try wide_m.prefillMultimodal(allocator, &prefix, &suffix, &.{ fw0, fw1 }, .{
        .anyres_mode = .smart_resize,
        .compute_logits = true,
    });
    const res_wide_repeat = try wide_m.prefillMultimodal(allocator, &prefix, &suffix, &.{ fw0, fw1 }, .{
        .anyres_mode = .smart_resize,
        .compute_logits = true,
    });
    try std.testing.expectEqual(host_allocs_before, wide_m.mm_scratch.host_alloc_count);
    try std.testing.expectEqual(stage_allocs_before, wide_m.mm_scratch.stage_alloc_count);
    try std.testing.expectEqual(res_wide.first_token, res_wide_repeat.first_token);

    const res_narrow = try narrow_m.prefillMultimodal(allocator, &prefix, &suffix, &.{ fn0, fn1 }, .{
        .anyres_mode = .smart_resize,
        .compute_logits = true,
    });

    try std.testing.expectEqual(@as(u32, 64), res_wide.vision_tokens);
    try std.testing.expectEqual(@as(u32, 96), res_wide.total_prompt_tokens);
    try std.testing.expectEqual(res_narrow.vision_tokens, res_wide.vision_tokens);
    try std.testing.expectEqual(res_narrow.total_prompt_tokens, res_wide.total_prompt_tokens);
    try std.testing.expectEqual(res_narrow.next_mrope_pos, res_wide.next_mrope_pos);
    // 13 prefix + max(1, 8, 8) + 19 suffix = 40.
    try std.testing.expectEqual(@as(u32, 40), res_wide.next_mrope_pos);
    try std.testing.expectEqual(narrow_m.seq_len, wide_m.seq_len);
    try std.testing.expectEqual(narrow_m.mrope_next_pos, wide_m.mrope_next_pos);
    try std.testing.expectEqual(@as(u32, 40), wide_m.mrope_next_pos);
    try std.testing.expectEqualSlices(u32, narrow_m.token_history[0..96], wide_m.token_history[0..96]);
    try std.testing.expectEqual(res_narrow.first_token, res_wide.first_token);

    const parity = computeLogitsParity(wide_m.readLastLogitsF16(), narrow_m.readLastLogitsF16());
    try std.testing.expect(parity.cos_sim >= 0.99999);
    try std.testing.expect(parity.max_abs_diff <= 0.05);

    var tok_w = res_wide.first_token;
    var tok_n = res_narrow.first_token;
    for (0..4) |step| {
        const pos: u32 = res_wide.total_prompt_tokens + @as(u32, @intCast(step));
        tok_w = try wide_m.stepDecode(tok_w, pos);
        tok_n = try narrow_m.stepDecode(tok_n, pos);
        try std.testing.expectEqual(tok_n, tok_w);
        try std.testing.expectEqual(narrow_m.mrope_next_pos, wide_m.mrope_next_pos);
        try std.testing.expectEqual(res_wide.next_mrope_pos + @as(u32, @intCast(step + 1)), wide_m.mrope_next_pos);
    }
}

test "M9.23 G35 wide-chunk multimodal prefill parity on G26-GQA 3D MRoPE" {
    const synth_fixtures = @import("synth_fixtures.zig");
    const allocator = std.testing.allocator;

    var bundle = try synth_fixtures.buildSynthLoopDenseBundle(allocator, .{
        .hidden_size = 64,
        .vocab_size = 128,
        .num_layers = 4,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .mode = .single_pass,
        .max_loops = 1,
    });
    defer bundle.deinit(allocator);
    bundle.cfg.is_qwen3_5 = true;
    bundle.cfg.mrope_section = .{ .section = .{ 8, 12, 12 } };

    var wide_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
    });
    defer wide_m.deinit(allocator);
    wide_m.allow_synthetic_vision_for_test = true;

    var narrow_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .tree64,
    });
    defer narrow_m.deinit(allocator);
    narrow_m.allow_synthetic_vision_for_test = true;

    try std.testing.expect(wide_m.usesWideGpuPrefill());
    try std.testing.expect(bundle.cfg.usesG26GlobalGqa());
    try std.testing.expect(!narrow_m.usesWideGpuPrefill());

    const clip = try metal.VtClip.encodeTestClip(.hevc, 256, 256, 2, 30);
    defer clip.close();
    const dec_w = try metal.VtDecodeSession.init(wide_m.device, clip, .nv12);
    defer dec_w.close();
    const fw0 = try dec_w.decodeFrame(clip, 0);
    defer fw0.close();
    const fw1 = try dec_w.decodeFrame(clip, 1);
    defer fw1.close();

    const dec_n = try metal.VtDecodeSession.init(narrow_m.device, clip, .nv12);
    defer dec_n.close();
    const fn0 = try dec_n.decodeFrame(clip, 0);
    defer fn0.close();
    const fn1 = try dec_n.decodeFrame(clip, 1);
    defer fn1.close();

    const prefix = [_]u32{ 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42 };
    const suffix = [_]u32{ 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68 };

    const res_wide = try wide_m.prefillMultimodal(allocator, &prefix, &suffix, &.{ fw0, fw1 }, .{
        .patch_size = 16,
        .t_patch = 2,
        .spatial_merge = 2,
        .compute_logits = true,
    });
    const res_narrow = try narrow_m.prefillMultimodal(allocator, &prefix, &suffix, &.{ fn0, fn1 }, .{
        .patch_size = 16,
        .t_patch = 2,
        .spatial_merge = 2,
        .compute_logits = true,
    });

    try std.testing.expectEqual(@as(u32, 64), res_wide.vision_tokens);
    try std.testing.expectEqual(@as(u32, 92), res_wide.total_prompt_tokens);
    try std.testing.expectEqual(res_narrow.next_mrope_pos, res_wide.next_mrope_pos);
    try std.testing.expectEqual(@as(u32, 36), res_wide.next_mrope_pos);
    try std.testing.expectEqual(narrow_m.seq_len, wide_m.seq_len);
    try std.testing.expectEqual(narrow_m.mrope_next_pos, wide_m.mrope_next_pos);
    try std.testing.expectEqualSlices(u32, narrow_m.token_history[0..92], wide_m.token_history[0..92]);
    try std.testing.expectEqual(res_narrow.first_token, res_wide.first_token);

    const parity = computeLogitsParity(wide_m.readLastLogitsF16(), narrow_m.readLastLogitsF16());
    try std.testing.expect(parity.cos_sim >= 0.99999);
    try std.testing.expect(parity.max_abs_diff <= 0.05);

    var tok_w = res_wide.first_token;
    var tok_n = res_narrow.first_token;
    for (0..4) |step| {
        const pos: u32 = res_wide.total_prompt_tokens + @as(u32, @intCast(step));
        tok_w = try wide_m.stepDecode(tok_w, pos);
        tok_n = try narrow_m.stepDecode(tok_n, pos);
        try std.testing.expectEqual(tok_n, tok_w);
        try std.testing.expectEqual(narrow_m.mrope_next_pos, wide_m.mrope_next_pos);
    }
}

test "M9.23 G35 incremental multimodal offset prefill (0-ULP aligned + arbitrary offset parity)" {
    const synth_fixtures = @import("synth_fixtures.zig");
    const allocator = std.testing.allocator;

    var bundle = try synth_fixtures.buildSynthQwen4TestBundle(allocator, 8, 2, 0, 1, 0, null);
    defer bundle.deinit(allocator);
    bundle.cfg.qsa_window_size = 0;

    var full_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
    });
    defer full_m.deinit(allocator);

    var inc_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
    });
    defer inc_m.deinit(allocator);

    try std.testing.expect(full_m.usesWideGpuPrefill());
    try std.testing.expect(inc_m.usesWideGpuPrefill());

    // Build deterministic 16 KiB-aligned visual embeddings for a 6x6 = 36 visual token grid.
    const vis_tokens: u32 = 36;
    const grid: vision_mod.VisionGridSpec = .{ .grid_t = 1, .grid_h = 6, .grid_w = 6 };
    const h: usize = bundle.cfg.hidden_size;
    const raw_vis_bytes = @as(usize, vis_tokens) * h * @sizeOf(f16);
    const vis_bytes_aligned = try page.alignUp(@max(raw_vis_bytes, page.APPLE_PAGE_SIZE));
    const facts = try sysinfo.Facts.read();
    const dev_info = try full_m.device.info();
    const budget = budget_mod.Budget.fromHost(facts, dev_info, .{});

    var vis_arena = try arena_mod.WiredArena.init(vis_bytes_aligned, budget);
    defer vis_arena.deinit();
    const vis_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, vis_arena.bytes()[0..raw_vis_bytes]));
    for (vis_f16, 0..) |*slot, idx| {
        const v: f32 = @sin(@as(f32, @floatFromInt(idx + 1)) * 0.173) * 0.25;
        slot.* = @floatCast(v);
    }
    const vis_buf_full = try metal.Buffer.wrap(full_m.device, vis_arena.bytes());
    defer vis_buf_full.close();
    try full_m.compute.makeResident(&.{vis_buf_full});
    defer {
        full_m.compute.waitIdleBestEffort();
        full_m.compute.removeResident(&.{vis_buf_full}) catch |err| {
            std.debug.panic("removeResident(vis_buf_full) failed: {}", .{err});
        };
    }
    const vis_buf_inc = try metal.Buffer.wrap(inc_m.device, vis_arena.bytes());
    defer vis_buf_inc.close();
    try inc_m.compute.makeResident(&.{vis_buf_inc});
    defer {
        inc_m.compute.waitIdleBestEffort();
        inc_m.compute.removeResident(&.{vis_buf_inc}) catch |err| {
            std.debug.panic("removeResident(vis_buf_inc) failed: {}", .{err});
        };
    }
    const vis_bind_full: metal.BufferBinding = .{ .buffer = vis_buf_full, .offset = 0 };
    const vis_bind_inc: metal.BufferBinding = .{ .buffer = vis_buf_inc, .offset = 0 };

    // --- Subtest A: Chunk-aligned incremental offset (`turn1_len == 64 == wide_cap`) -> 0-ULP bit-exact ---
    const prefix = [_]u32{ 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34 };
    const suffix_turn1 = [_]u32{ 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47 };
    const suffix_turn2 = [_]u32{ 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57 };
    const suffix_full = suffix_turn1 ++ suffix_turn2;
    const turn1_len: u32 = @intCast(prefix.len + vis_tokens + suffix_turn1.len); // 12 + 36 + 16 = 64
    const total_a: u32 = @intCast(prefix.len + vis_tokens + suffix_full.len); // 83

    var planar_t1: [64 * 3]u32 = undefined;
    var pos3d_t1: [64]hybrid.Pos3D = undefined;
    const mr_t1 = try vision_mod.buildMultimodalMropePositions(@intCast(prefix.len), grid, @intCast(suffix_turn1.len), &planar_t1);
    try vision_mod.packMropePlanarToPos3D(&planar_t1, mr_t1.total_tokens, &pos3d_t1);

    var planar_a: [83 * 3]u32 = undefined;
    var pos3d_a: [83]hybrid.Pos3D = undefined;
    const mr_a = try vision_mod.buildMultimodalMropePositions(@intCast(prefix.len), grid, @intCast(suffix_full.len), &planar_a);
    try vision_mod.packMropePlanarToPos3D(&planar_a, mr_a.total_tokens, &pos3d_a);

    const res_full_a = try full_m.runMultimodalPrefillChunks(
        allocator,
        &prefix,
        &suffix_full,
        vis_tokens,
        grid,
        mr_a.next_text_pos,
        &pos3d_a,
        vis_bind_full,
        192,
        192,
        2,
        true,
        true,
        0.0,
        true,
        false,
        .gpu,
    );

    const res_inc_t1 = try runMultimodalPrefillChunksFromOffset(
        &inc_m,
        allocator,
        &prefix,
        &suffix_turn1,
        vis_tokens,
        grid,
        mr_t1.next_text_pos,
        &pos3d_t1,
        vis_bind_inc,
        192,
        192,
        2,
        true,
        true,
        0.0,
        false,
        false,
        .gpu,
        0,
        true,
    );
    try std.testing.expectEqual(turn1_len, res_inc_t1.total_prompt_tokens);
    try std.testing.expectEqual(turn1_len, inc_m.seq_len);
    try std.testing.expectEqual(mr_t1.next_text_pos, inc_m.mrope_next_pos);

    const res_inc_a = try runMultimodalPrefillChunksFromOffset(
        &inc_m,
        allocator,
        &prefix,
        &suffix_full,
        vis_tokens,
        grid,
        mr_a.next_text_pos,
        &pos3d_a,
        vis_bind_inc,
        192,
        192,
        2,
        true,
        true,
        0.0,
        true,
        false,
        .gpu,
        turn1_len,
        false,
    );

    try std.testing.expectEqual(total_a, inc_m.seq_len);
    try std.testing.expectEqual(full_m.seq_len, inc_m.seq_len);
    try std.testing.expectEqual(full_m.mrope_next_pos, inc_m.mrope_next_pos);
    try std.testing.expectEqual(mr_a.next_text_pos, inc_m.mrope_next_pos);
    try std.testing.expectEqualSlices(u32, full_m.token_history[0..total_a], inc_m.token_history[0..total_a]);
    try std.testing.expectEqual(res_full_a.first_token, res_inc_a.first_token);

    // Literal 0-ULP bit-exact logits match on chunk-aligned incremental continuation.
    const logits_full_a = full_m.readLastLogitsF16();
    const logits_inc_a = inc_m.readLastLogitsF16();
    try std.testing.expectEqual(logits_full_a.len, logits_inc_a.len);
    for (logits_full_a, logits_inc_a) |lv_full, lv_inc| {
        try std.testing.expectEqual(@as(u16, @bitCast(lv_full)), @as(u16, @bitCast(lv_inc)));
    }

    var dt_full = res_full_a.first_token;
    var dt_inc = res_inc_a.first_token;
    for (0..4) |step| {
        const pos: u32 = total_a + @as(u32, @intCast(step));
        dt_full = try full_m.stepDecode(dt_full, pos);
        dt_inc = try inc_m.stepDecode(dt_inc, pos);
        try std.testing.expectEqual(dt_full, dt_inc);
        try std.testing.expectEqual(full_m.mrope_next_pos, inc_m.mrope_next_pos);
    }

    // --- Subtest B: Non-chunk-aligned incremental offset (`turn1_len == 51`) ---
    const s1_b = suffix_turn1[0..3].*; // 12 + 36 + 3 = 51
    const s2_b = suffix_turn2; // +19 => total 70
    const s_full_b = s1_b ++ s2_b;
    const t1_b_len: u32 = @intCast(prefix.len + vis_tokens + s1_b.len);
    const total_b: u32 = @intCast(prefix.len + vis_tokens + s_full_b.len);

    var planar_b1: [51 * 3]u32 = undefined;
    var pos3d_b1: [51]hybrid.Pos3D = undefined;
    const mr_b1 = try vision_mod.buildMultimodalMropePositions(@intCast(prefix.len), grid, @intCast(s1_b.len), &planar_b1);
    try vision_mod.packMropePlanarToPos3D(&planar_b1, mr_b1.total_tokens, &pos3d_b1);

    var planar_b: [70 * 3]u32 = undefined;
    var pos3d_b: [70]hybrid.Pos3D = undefined;
    const mr_b = try vision_mod.buildMultimodalMropePositions(@intCast(prefix.len), grid, @intCast(s_full_b.len), &planar_b);
    try vision_mod.packMropePlanarToPos3D(&planar_b, mr_b.total_tokens, &pos3d_b);

    const res_full_b = try full_m.runMultimodalPrefillChunks(
        allocator,
        &prefix,
        &s_full_b,
        vis_tokens,
        grid,
        mr_b.next_text_pos,
        &pos3d_b,
        vis_bind_full,
        192,
        192,
        2,
        true,
        true,
        0.0,
        true,
        false,
        .gpu,
    );
    _ = try runMultimodalPrefillChunksFromOffset(
        &inc_m,
        allocator,
        &prefix,
        &s1_b,
        vis_tokens,
        grid,
        mr_b1.next_text_pos,
        &pos3d_b1,
        vis_bind_inc,
        192,
        192,
        2,
        true,
        true,
        0.0,
        false,
        false,
        .gpu,
        0,
        true,
    );
    const res_inc_b = try runMultimodalPrefillChunksFromOffset(
        &inc_m,
        allocator,
        &prefix,
        &s_full_b,
        vis_tokens,
        grid,
        mr_b.next_text_pos,
        &pos3d_b,
        vis_bind_inc,
        192,
        192,
        2,
        true,
        true,
        0.0,
        true,
        false,
        .gpu,
        t1_b_len,
        false,
    );
    try std.testing.expectEqual(total_b, inc_m.seq_len);
    try std.testing.expectEqual(full_m.mrope_next_pos, inc_m.mrope_next_pos);
    try std.testing.expectEqualSlices(u32, full_m.token_history[0..total_b], inc_m.token_history[0..total_b]);
    try std.testing.expectEqual(res_full_b.first_token, res_inc_b.first_token);
    const parity_b = computeLogitsParity(full_m.readLastLogitsF16(), inc_m.readLastLogitsF16());
    try std.testing.expect(parity_b.cos_sim >= 0.99999);
    try std.testing.expect(parity_b.max_abs_diff <= 0.05);

    // --- Subtest C: Exact 100% prefix hit (`start_offset == total_b`) + invalid offset validation ---
    const res_hit = try runMultimodalPrefillChunksFromOffset(
        &inc_m,
        allocator,
        &prefix,
        &s_full_b,
        vis_tokens,
        grid,
        mr_b.next_text_pos,
        &pos3d_b,
        vis_bind_inc,
        192,
        192,
        2,
        true,
        true,
        0.0,
        true,
        false,
        .gpu,
        total_b,
        false,
    );
    try std.testing.expectEqual(res_inc_b.first_token, res_hit.first_token);
    try std.testing.expectEqual(total_b, inc_m.seq_len);

    try std.testing.expectError(
        error.InvalidBatchSize,
        runMultimodalPrefillChunksFromOffset(
            &inc_m,
            allocator,
            &prefix,
            &s_full_b,
            vis_tokens,
            grid,
            mr_b.next_text_pos,
            &pos3d_b,
            vis_bind_inc,
            192,
            192,
            2,
            true,
            true,
            0.0,
            true,
            false,
            .gpu,
            1,
            true,
        ),
    );
    try std.testing.expectError(
        error.InvalidBatchSize,
        runMultimodalPrefillChunksFromOffset(
            &inc_m,
            allocator,
            &prefix,
            &s_full_b,
            vis_tokens,
            grid,
            mr_b.next_text_pos,
            &pos3d_b,
            vis_bind_inc,
            192,
            192,
            2,
            true,
            true,
            0.0,
            true,
            false,
            .gpu,
            10,
            false,
        ),
    );
    try std.testing.expectError(
        error.InvalidBatchSize,
        runMultimodalPrefillChunksFromOffset(
            &inc_m,
            allocator,
            &prefix,
            &s_full_b,
            vis_tokens,
            grid,
            mr_b.next_text_pos,
            pos3d_b[0 .. total_b - 1],
            vis_bind_inc,
            192,
            192,
            2,
            true,
            true,
            0.0,
            true,
            false,
            .gpu,
            0,
            true,
        ),
    );
}

fn readTestFileBytesPosix(allocator: std.mem.Allocator, path_z: [:0]const u8, max_bytes: usize) ![]u8 {
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileOpenFailed;
    defer _ = std.c.close(fd);
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0 or st.size <= 0) return error.FileStatFailed;
    const size: usize = @intCast(st.size);
    if (size > max_bytes) return error.FileTooLarge;
    const buf = try allocator.alloc(u8, size);
    errdefer allocator.free(buf);
    var done: usize = 0;
    while (done < size) {
        const rc = std.c.read(fd, buf.ptr + done, size - done);
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.FileReadFailed;
        }
        if (rc == 0) return error.UnexpectedEof;
        done += @intCast(rc);
    }
    return buf;
}

fn writeSynthTestPngAlloc(
    allocator: std.mem.Allocator,
    device: metal.Device,
    path_z: [:0]const u8,
    width: u32,
    height: u32,
    seed: u32,
) ![]u8 {
    const frame = try metal.VisionFrame.init(device, .bgra8, width, height);
    defer frame.close();
    {
        var lock = try frame.lockPlane(0, false);
        errdefer lock.release();
        for (0..height) |y| {
            const row = lock.rowBytes(@intCast(y));
            for (0..width) |x| {
                const off = x * 4;
                row[off + 0] = @intCast((x * 7 + y * 13 + seed * 31) & 0xff);
                row[off + 1] = @intCast((x * 11 + y * 5 + seed * 53) & 0xff);
                row[off + 2] = @intCast((x * 3 + y * 17 + seed * 71) & 0xff);
                row[off + 3] = 255;
            }
        }
        try lock.unlock();
    }
    try frame.writePng(path_z);
    return readTestFileBytesPosix(allocator, path_z, 8 * 1024 * 1024);
}

test "M9.23 R11+G35 multi-turn multimodal chat hits VisionEmbedCache and serial prefix LCP with 0-ULP parity" {
    const synth_fixtures = @import("synth_fixtures.zig");
    const allocator = std.testing.allocator;

    const tmp_dir = try synth_fixtures.makeTestTempDir(allocator, "m923_r11_mm_turn");
    defer {
        synth_fixtures.removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    var bundle = try synth_fixtures.buildSynthQwen4TestBundle(allocator, 8, 2, 0, 1, 0, null);
    defer bundle.deinit(allocator);
    bundle.cfg.qsa_window_size = 0;

    const vis_bytes = try synth_fixtures.buildSynthVisionTowerAmfBytes(allocator, .{
        .num_layers = 2,
        .vis_hidden = 64,
        .vis_intermediate = 128,
        .lm_hidden = bundle.cfg.hidden_size,
        .merger_hidden = 128,
        .patch_size = 16,
        .t_patch = 1,
        .spatial_merge = 2,
        .q4_qkv = true,
    });
    defer allocator.free(vis_bytes);
    const vis_path = try std.fs.path.joinZ(allocator, &.{ tmp_dir, "vision_r11.amf" });
    defer {
        synth_fixtures.removeTestFile(vis_path);
        allocator.free(vis_path);
    }
    try synth_fixtures.writeBytesFile(vis_path, vis_bytes);

    var disabled_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
        .vision_amf_path = vis_path,
        .vision_max_patches = 256,
        .vision_embed_cache_mib = 0,
    });
    defer disabled_m.deinit(allocator);
    try std.testing.expectEqual(@as(?vision_cache_mod.Stats, null), disabled_m.visionEmbedCacheStats());

    var single_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
        .vision_amf_path = vis_path,
        .vision_max_patches = 256,
        .vision_embed_cache_mib = 0,
    });
    defer single_m.deinit(allocator);

    var chat_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
        .vision_amf_path = vis_path,
        .vision_max_patches = 256,
        .vision_embed_cache_mib = 16,
    });
    defer chat_m.deinit(allocator);
    try std.testing.expect(chat_m.visionEmbedCacheStats() != null);
    try std.testing.expect(chat_m.visionEmbedCacheStats().?.capacity_slots >= 1);

    const png_a_path = try std.fs.path.joinZ(allocator, &.{ tmp_dir, "img_a.png" });
    defer {
        synth_fixtures.removeTestFile(png_a_path);
        allocator.free(png_a_path);
    }
    const png_a_bytes = try writeSynthTestPngAlloc(allocator, chat_m.device, png_a_path, 192, 192, 1);
    defer allocator.free(png_a_bytes);
    const sha_a = vision_cache_mod.hashMediaBytes(png_a_bytes);

    try std.testing.expectEqual(
        @as(?GraphModel.MultimodalPrefillResult, null),
        try disabled_m.tryPrefillMultimodalCached(allocator, &.{ 1, 2 }, &.{ 3, 4 }, sha_a, .{}),
    );

    // 192x192 PNG -> 12x12 patches -> 2x2 merge -> 6x6 = 36 visual tokens.
    // turn1_len = 12 prefix + 36 vision + 16 suffix_t1 = 64 (exact wide_prefill_chunk_tokens alignment).
    const prefix = [_]u32{ 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34 };
    const suffix_t1 = [_]u32{ 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47 };
    const suffix_t2 = [_]u32{ 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57 };
    const suffix_full = suffix_t1 ++ suffix_t2;
    const turn1_len: u32 = 64;

    try chat_m.preallocateMultimodalScratch(allocator, .{});
    const host_allocs_pre = chat_m.mm_scratch.host_alloc_count;
    const stage_allocs_pre = chat_m.mm_scratch.stage_alloc_count;

    // Turn 1: zero-decode lookup misses -> decode PNG -> ViT -> insert VisionEmbedCache.
    try std.testing.expectEqual(
        @as(?GraphModel.MultimodalPrefillResult, null),
        try chat_m.tryPrefillMultimodalCached(allocator, &prefix, &suffix_t1, sha_a, .{ .compute_logits = false }),
    );
    {
        const frame_a = try metal.VisionFrame.loadImage(chat_m.device, png_a_path);
        defer frame_a.close();
        const res_t1 = try chat_m.prefillMultimodal(allocator, &prefix, &suffix_t1, &.{frame_a}, .{
            .media_sha256 = sha_a,
            .skip_vision_cache_lookup = true,
            .compute_logits = false,
        });
        try std.testing.expect(!res_t1.vision_cache_hit);
        try std.testing.expect(res_t1.vision_encode_us > 0.0);
        try std.testing.expectEqual(@as(u32, 0), res_t1.reused_prefix_tokens);
        try std.testing.expectEqual(turn1_len, res_t1.total_prompt_tokens);
    }
    const st1 = chat_m.visionEmbedCacheStats().?;
    try std.testing.expectEqual(@as(u64, 1), st1.misses);
    try std.testing.expectEqual(@as(u64, 1), st1.inserts);
    try std.testing.expectEqual(@as(u64, 0), st1.hits);

    // Turn 2: zero-decode + zero-ViT cache HIT AND serial prefix LCP continuation (`reused_prefix_tokens == 64`).
    const res_t2 = (try chat_m.tryPrefillMultimodalCached(allocator, &prefix, &suffix_full, sha_a, .{
        .compute_logits = true,
    })) orelse return error.TestUnexpectedResult;
    try std.testing.expect(res_t2.vision_cache_hit);
    try std.testing.expectEqual(@as(f64, 0.0), res_t2.vision_encode_us);
    try std.testing.expectEqual(turn1_len, res_t2.reused_prefix_tokens);
    try std.testing.expectEqual(host_allocs_pre, chat_m.mm_scratch.host_alloc_count);
    try std.testing.expectEqual(stage_allocs_pre, chat_m.mm_scratch.stage_alloc_count);
    try std.testing.expectEqual(@as(u64, 1), chat_m.visionEmbedCacheStats().?.hits);

    // Single-shot reference on isolated `single_m`.
    const frame_single = try metal.VisionFrame.loadImage(single_m.device, png_a_path);
    defer frame_single.close();
    const res_single = try single_m.prefillMultimodal(allocator, &prefix, &suffix_full, &.{frame_single}, .{
        .enable_serial_prefix_reuse = false,
        .compute_logits = true,
    });

    try std.testing.expectEqual(res_single.total_prompt_tokens, res_t2.total_prompt_tokens);
    try std.testing.expectEqual(res_single.next_mrope_pos, res_t2.next_mrope_pos);
    try std.testing.expectEqual(single_m.seq_len, chat_m.seq_len);
    try std.testing.expectEqual(single_m.mrope_next_pos, chat_m.mrope_next_pos);
    try std.testing.expectEqualSlices(
        u32,
        single_m.token_history[0..res_single.total_prompt_tokens],
        chat_m.token_history[0..res_t2.total_prompt_tokens],
    );
    try std.testing.expectEqual(res_single.first_token, res_t2.first_token);

    const logits_s = single_m.readLastLogitsF16();
    const logits_c = chat_m.readLastLogitsF16();
    for (logits_s, logits_c) |ls, lc| {
        try std.testing.expectEqual(@as(u16, @bitCast(ls)), @as(u16, @bitCast(lc)));
    }

    var tok_s = res_single.first_token;
    var tok_c = res_t2.first_token;
    for (0..4) |step| {
        const pos = res_single.total_prompt_tokens + @as(u32, @intCast(step));
        tok_s = try single_m.stepDecode(tok_s, pos);
        tok_c = try chat_m.stepDecode(tok_c, pos);
        try std.testing.expectEqual(tok_s, tok_c);
        try std.testing.expectEqual(single_m.mrope_next_pos, chat_m.mrope_next_pos);
    }

    // Turn 3 after stepDecode: follow-up appends new user text after the 4 decoded tokens.
    const gen_tail = [_]u32{
        chat_m.token_history[res_t2.total_prompt_tokens],
        chat_m.token_history[res_t2.total_prompt_tokens + 1],
        chat_m.token_history[res_t2.total_prompt_tokens + 2],
        chat_m.token_history[res_t2.total_prompt_tokens + 3],
    };
    const suffix_t3 = suffix_full ++ gen_tail ++ [_]u32{ 5, 9, 13, 17 };
    const res_t3 = (try chat_m.tryPrefillMultimodalCached(allocator, &prefix, &suffix_t3, sha_a, .{
        .compute_logits = true,
    })) orelse return error.TestUnexpectedResult;
    try std.testing.expect(res_t3.vision_cache_hit);
    try std.testing.expectEqual(@as(f64, 0.0), res_t3.vision_encode_us);
    try std.testing.expectEqual(res_t2.total_prompt_tokens + 4, res_t3.reused_prefix_tokens);
    try std.testing.expectEqual(@as(u64, 2), chat_m.visionEmbedCacheStats().?.hits);
    const res_single_t3 = try single_m.prefillMultimodal(allocator, &prefix, &suffix_t3, &.{frame_single}, .{
        .enable_serial_prefix_reuse = false,
        .compute_logits = true,
    });
    try std.testing.expectEqual(res_single_t3.first_token, res_t3.first_token);
    try std.testing.expectEqual(single_m.mrope_next_pos, chat_m.mrope_next_pos);
    const parity_t3 = computeLogitsParity(single_m.readLastLogitsF16(), chat_m.readLastLogitsF16());
    try std.testing.expect(parity_t3.cos_sim >= 0.99999);
    try std.testing.expect(parity_t3.max_abs_diff <= 0.05);
}

test "M9.23 R11+G35 repeated image with different prefix and /retry snapshot hits VisionEmbedCache with parity" {
    const synth_fixtures = @import("synth_fixtures.zig");
    const allocator = std.testing.allocator;

    const tmp_dir = try synth_fixtures.makeTestTempDir(allocator, "m923_r11_mm_retry");
    defer {
        synth_fixtures.removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    var bundle = try synth_fixtures.buildSynthQwen4TestBundle(allocator, 8, 2, 0, 1, 0, null);
    defer bundle.deinit(allocator);
    bundle.cfg.qsa_window_size = 0;

    const vis_bytes = try synth_fixtures.buildSynthVisionTowerAmfBytes(allocator, .{
        .num_layers = 2,
        .vis_hidden = 64,
        .vis_intermediate = 128,
        .lm_hidden = bundle.cfg.hidden_size,
        .merger_hidden = 128,
        .patch_size = 16,
        .t_patch = 1,
        .spatial_merge = 2,
        .q4_qkv = true,
    });
    defer allocator.free(vis_bytes);
    const vis_path = try std.fs.path.joinZ(allocator, &.{ tmp_dir, "vision_r11_retry.amf" });
    defer {
        synth_fixtures.removeTestFile(vis_path);
        allocator.free(vis_path);
    }
    try synth_fixtures.writeBytesFile(vis_path, vis_bytes);

    var cached_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
        .vision_amf_path = vis_path,
        .vision_max_patches = 256,
        .vision_embed_cache_mib = 16,
    });
    defer cached_m.deinit(allocator);

    var fresh_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
        .vision_amf_path = vis_path,
        .vision_max_patches = 256,
        .vision_embed_cache_mib = 0,
    });
    defer fresh_m.deinit(allocator);

    const png_path = try std.fs.path.joinZ(allocator, &.{ tmp_dir, "img_shared.png" });
    defer {
        synth_fixtures.removeTestFile(png_path);
        allocator.free(png_path);
    }
    const png_bytes = try writeSynthTestPngAlloc(allocator, cached_m.device, png_path, 192, 192, 7);
    defer allocator.free(png_bytes);
    const sha = vision_cache_mod.hashMediaBytes(png_bytes);

    // Seed VisionEmbedCache with prefix A.
    const prefix_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const suffix_a = [_]u32{ 9, 10, 11, 12 };
    {
        const frame = try metal.VisionFrame.loadImage(cached_m.device, png_path);
        defer frame.close();
        const res_a = try cached_m.prefillMultimodal(allocator, &prefix_a, &suffix_a, &.{frame}, .{
            .media_sha256 = sha,
            .compute_logits = true,
        });
        try std.testing.expect(!res_a.vision_cache_hit);
        try std.testing.expect(res_a.vision_encode_us > 0.0);
    }

    // Subtest A: Repeated same image with DIFFERENT prefix B -> VisionEmbedCache HIT (0-ULP vs fresh uncached).
    const prefix_b = [_]u32{ 21, 22, 23, 24, 25, 26, 27, 28, 29, 30 };
    const suffix_b = [_]u32{ 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48 }; // 10+36+18 = 64
    const res_diff = (try cached_m.tryPrefillMultimodalCached(allocator, &prefix_b, &suffix_b, sha, .{
        .compute_logits = true,
        .save_pre_last_snapshot = true,
        .boundary_in_suffix_tokens = 6,
    })) orelse return error.TestUnexpectedResult;
    try std.testing.expect(res_diff.vision_cache_hit);
    try std.testing.expectEqual(@as(f64, 0.0), res_diff.vision_encode_us);
    try std.testing.expectEqual(@as(u32, 0), res_diff.reused_prefix_tokens);

    const frame_fresh = try metal.VisionFrame.loadImage(fresh_m.device, png_path);
    defer frame_fresh.close();
    const res_fresh = try fresh_m.prefillMultimodal(allocator, &prefix_b, &suffix_b, &.{frame_fresh}, .{
        .enable_serial_prefix_reuse = false,
        .compute_logits = true,
    });
    try std.testing.expectEqual(res_fresh.first_token, res_diff.first_token);
    try std.testing.expectEqual(fresh_m.mrope_next_pos, cached_m.mrope_next_pos);
    const parity_diff = computeLogitsParity(fresh_m.readLastLogitsF16(), cached_m.readLastLogitsF16());
    try std.testing.expect(parity_diff.cos_sim >= 0.99999);
    try std.testing.expect(parity_diff.max_abs_diff <= 0.05);

    // Also verify unsplit cached vs unsplit fresh achieves literal 0-ULP bit-exact parity.
    const res_diff_unsplit = (try cached_m.tryPrefillMultimodalCached(allocator, &prefix_b, &suffix_b, sha, .{
        .enable_serial_prefix_reuse = false,
        .compute_logits = true,
    })) orelse return error.TestUnexpectedResult;
    try std.testing.expect(res_diff_unsplit.vision_cache_hit);
    try std.testing.expectEqual(@as(f64, 0.0), res_diff_unsplit.vision_encode_us);
    for (fresh_m.readLastLogitsF16(), cached_m.readLastLogitsF16()) |lf, lc| {
        try std.testing.expectEqual(@as(u16, @bitCast(lf)), @as(u16, @bitCast(lc)));
    }

    // Subtest B: /retry after generating decode steps restores pre-last snapshot (`reused_prefix == 63`).
    const res_seed_retry = (try cached_m.tryPrefillMultimodalCached(allocator, &prefix_b, &suffix_b, sha, .{
        .compute_logits = true,
        .save_pre_last_snapshot = true,
        .boundary_in_suffix_tokens = 6,
    })) orelse return error.TestUnexpectedResult;
    var dt = res_seed_retry.first_token;
    for (0..2) |step| {
        dt = try cached_m.stepDecode(dt, res_seed_retry.total_prompt_tokens + @as(u32, @intCast(step)));
    }
    const res_retry = (try cached_m.tryPrefillMultimodalCached(allocator, &prefix_b, &suffix_b, sha, .{
        .compute_logits = true,
    })) orelse return error.TestUnexpectedResult;
    try std.testing.expect(res_retry.vision_cache_hit);
    try std.testing.expectEqual(@as(f64, 0.0), res_retry.vision_encode_us);
    try std.testing.expectEqual(res_seed_retry.total_prompt_tokens - 1, res_retry.reused_prefix_tokens);
    try std.testing.expectEqual(res_seed_retry.first_token, res_retry.first_token);

    // Subtest C: /edit at boundary_in_suffix_tokens=6 restores slot 0 (`reused_prefix == 10 + 36 + 6 = 52`).
    const suffix_edited = suffix_b[0..6].* ++ [_]u32{ 70, 71, 72, 73, 74, 75 };
    const res_edit = (try cached_m.tryPrefillMultimodalCached(allocator, &prefix_b, &suffix_edited, sha, .{
        .compute_logits = true,
    })) orelse return error.TestUnexpectedResult;
    try std.testing.expect(res_edit.vision_cache_hit);
    try std.testing.expectEqual(@as(f64, 0.0), res_edit.vision_encode_us);
    try std.testing.expectEqual(@as(u32, 52), res_edit.reused_prefix_tokens);
    const res_fresh_edit = try fresh_m.prefillMultimodal(allocator, &prefix_b, &suffix_edited, &.{frame_fresh}, .{
        .enable_serial_prefix_reuse = false,
        .compute_logits = true,
    });
    try std.testing.expectEqual(res_fresh_edit.first_token, res_edit.first_token);
    try std.testing.expectEqual(fresh_m.mrope_next_pos, cached_m.mrope_next_pos);
    const parity_edit = computeLogitsParity(fresh_m.readLastLogitsF16(), cached_m.readLastLogitsF16());
    try std.testing.expect(parity_edit.cos_sim >= 0.99999);
    try std.testing.expect(parity_edit.max_abs_diff <= 0.05);
}

test "M9.23 R11+G35 different image bytes miss both VisionEmbedCache and serial_prefix with zero contamination" {
    const synth_fixtures = @import("synth_fixtures.zig");
    const allocator = std.testing.allocator;

    const tmp_dir = try synth_fixtures.makeTestTempDir(allocator, "m923_r11_mm_diff");
    defer {
        synth_fixtures.removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    var bundle = try synth_fixtures.buildSynthQwen4TestBundle(allocator, 8, 2, 0, 1, 0, null);
    defer bundle.deinit(allocator);
    bundle.cfg.qsa_window_size = 0;

    const vis_bytes = try synth_fixtures.buildSynthVisionTowerAmfBytes(allocator, .{
        .num_layers = 2,
        .vis_hidden = 64,
        .vis_intermediate = 128,
        .lm_hidden = bundle.cfg.hidden_size,
        .merger_hidden = 128,
        .patch_size = 16,
        .t_patch = 1,
        .spatial_merge = 2,
        .q4_qkv = true,
    });
    defer allocator.free(vis_bytes);
    const vis_path = try std.fs.path.joinZ(allocator, &.{ tmp_dir, "vision_r11_diff.amf" });
    defer {
        synth_fixtures.removeTestFile(vis_path);
        allocator.free(vis_path);
    }
    try synth_fixtures.writeBytesFile(vis_path, vis_bytes);

    var cached_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
        .vision_amf_path = vis_path,
        .vision_max_patches = 256,
        .vision_embed_cache_mib = 16,
    });
    defer cached_m.deinit(allocator);

    var fresh_b_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
        .vision_amf_path = vis_path,
        .vision_max_patches = 256,
        .vision_embed_cache_mib = 0,
    });
    defer fresh_b_m.deinit(allocator);

    const png_a_path = try std.fs.path.joinZ(allocator, &.{ tmp_dir, "diff_a.png" });
    defer {
        synth_fixtures.removeTestFile(png_a_path);
        allocator.free(png_a_path);
    }
    const png_b_path = try std.fs.path.joinZ(allocator, &.{ tmp_dir, "diff_b.png" });
    defer {
        synth_fixtures.removeTestFile(png_b_path);
        allocator.free(png_b_path);
    }

    const bytes_a = try writeSynthTestPngAlloc(allocator, cached_m.device, png_a_path, 192, 192, 11);
    defer allocator.free(bytes_a);
    const bytes_b = try writeSynthTestPngAlloc(allocator, cached_m.device, png_b_path, 192, 192, 99);
    defer allocator.free(bytes_b);
    const sha_a = vision_cache_mod.hashMediaBytes(bytes_a);
    const sha_b = vision_cache_mod.hashMediaBytes(bytes_b);
    try std.testing.expect(!std.mem.eql(u8, &sha_a, &sha_b));

    const prefix = [_]u32{ 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34 };
    const suffix = [_]u32{ 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47 };

    // 1. Run Image A on `cached_m` (`prefix` + `suffix` identical to Image B run).
    {
        const frame_a = try metal.VisionFrame.loadImage(cached_m.device, png_a_path);
        defer frame_a.close();
        const res_a = try cached_m.prefillMultimodal(allocator, &prefix, &suffix, &.{frame_a}, .{
            .media_sha256 = sha_a,
            .compute_logits = true,
        });
        try std.testing.expect(!res_a.vision_cache_hit);
        try std.testing.expect(cached_m.serialPrefixMediaDigest() != 0);
    }
    var logits_a_copy: [128]f16 = undefined;
    const logits_a_sl = cached_m.readLastLogitsF16();
    @memcpy(logits_a_copy[0..logits_a_sl.len], logits_a_sl);

    // 2. Query Image B with IDENTICAL prefix/suffix -> must MISS VisionEmbedCache AND MISS serial_prefix.
    try std.testing.expectEqual(
        @as(?GraphModel.MultimodalPrefillResult, null),
        try cached_m.tryPrefillMultimodalCached(allocator, &prefix, &suffix, sha_b, .{ .compute_logits = true }),
    );
    const frame_b = try metal.VisionFrame.loadImage(cached_m.device, png_b_path);
    defer frame_b.close();
    const res_b = try cached_m.prefillMultimodal(allocator, &prefix, &suffix, &.{frame_b}, .{
        .media_sha256 = sha_b,
        .skip_vision_cache_lookup = true,
        .compute_logits = true,
    });
    try std.testing.expect(!res_b.vision_cache_hit);
    try std.testing.expect(res_b.vision_encode_us > 0.0);
    try std.testing.expectEqual(@as(u32, 0), res_b.reused_prefix_tokens);
    try std.testing.expectEqual(vision_cache_mod.mediaDigestFromSha256(sha_b), cached_m.serialPrefixMediaDigest());

    // 3. Compare Image B logits against fresh isolated `fresh_b_m`: 0-ULP bit-exact parity, zero contamination.
    const frame_b_fresh = try metal.VisionFrame.loadImage(fresh_b_m.device, png_b_path);
    defer frame_b_fresh.close();
    const res_b_fresh = try fresh_b_m.prefillMultimodal(allocator, &prefix, &suffix, &.{frame_b_fresh}, .{
        .enable_serial_prefix_reuse = false,
        .compute_logits = true,
    });
    try std.testing.expectEqual(res_b_fresh.first_token, res_b.first_token);
    const logits_b_cached = cached_m.readLastLogitsF16();
    const logits_b_fresh = fresh_b_m.readLastLogitsF16();
    var any_diff_from_a = false;
    for (logits_b_fresh, logits_b_cached, logits_a_copy[0..logits_b_fresh.len]) |lf, lc, la| {
        try std.testing.expectEqual(@as(u16, @bitCast(lf)), @as(u16, @bitCast(lc)));
        if (@as(u16, @bitCast(lf)) != @as(u16, @bitCast(la))) any_diff_from_a = true;
    }
    try std.testing.expect(any_diff_from_a);
}
