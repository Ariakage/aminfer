//! M9.25 GraphModel / SpecEngine serial disk-cache wiring helpers.

const std = @import("std");
const graph = @import("../model/graph.zig");
const engine = @import("../spec/engine.zig");
const spec_disk = @import("../spec/serial_disk.zig");
const envelope = @import("../mem/serial_disk_envelope.zig");
const runtime_disk = @import("serial_disk_cache.zig");
const prefix_cache = @import("../mem/prefix_cache.zig");

pub const GraphDiskConfig = struct {
    cache_dir: []const u8,
    namespace_seed: u64,
    max_dir_bytes: u64 = 4 * 1024 * 1024 * 1024,
    durability: prefix_cache.DurabilityMode = .best_effort,
    saria: prefix_cache.SariaAdmissionConfig = .{},
    enable_async_worker: bool = true,
    /// `0` auto-selects `2` pending staging slots when artifact `<= 90 MiB`
    /// and `1` slot for larger artifacts to preserve 24 GB M4 RAM headroom.
    max_pending_spills: u32 = 0,
    /// `0` selects 1–4 deferred SARIA slots automatically within a 180 MiB pageable cap.
    max_deferred_boundaries: u8 = 0,
    write_chunk_bytes: usize = 64 * 1024,
};

/// Maps serial-disk wiring rejections (`LoopCD` enabled, CED/MLA/Engram,
/// `Hy4`, `retired_kv_pool`, `use_sme2_controllers`, unsupported spec modes
/// such as `.dspark` / `.self_recurrent`) onto the CLI-level fail-closed
/// error. Every other error propagates explicitly.
pub fn mapUnsupportedToNotWired(err: anyerror) anyerror {
    return switch (err) {
        error.UnsupportedState, error.UnsupportedMode => error.DiskPrefixCacheNotWired,
        else => err,
    };
}

/// Allocates and attaches the central serial disk cache. The returned pointer is
/// owned by the caller and must be released with `destroyGraphCache`.
pub fn createGraphCache(
    allocator: std.mem.Allocator,
    model: *graph.GraphModel,
    spec_engine: ?*engine.SpecEngine,
    cfg: GraphDiskConfig,
) !*runtime_disk.SerialDiskCache {
    const layout = try graph.disk_prefix.graphTargetLayout(model);
    const spec_bytes: usize = if (spec_engine) |se| try spec_disk.maxEncodedLen(se, runtime_disk.BLOCK_TOKENS) else 0;
    // Validate and attach the spec mode BEFORE allocating the central cache so
    // unsupported spec modes fail closed with zero wasted allocation.
    if (spec_engine) |se| try spec_disk.attach(se);
    errdefer if (spec_engine) |se| spec_disk.detach(se);

    const envelope_bytes = try envelope.encodedLen(layout.state_bytes, spec_bytes);
    const slot_bytes = std.math.add(usize, layout.kv_bytes, envelope_bytes) catch envelope_bytes;
    const eff_pending_spills: u32 = if (cfg.max_pending_spills != 0)
        cfg.max_pending_spills
    else if (slot_bytes > 90 * 1024 * 1024)
        1
    else
        2;
    const eff_deferred_slots: u8 = blk: {
        if (cfg.max_deferred_boundaries != 0) break :blk cfg.max_deferred_boundaries;
        // Budget pageable deferred SARIA slots to <= 180 MiB (1–4 slots) so
        // 65–86 MiB/block models (MiMo-9B, Qwen4-35B + MTP/DFlash2/DMTP)
        // promote 2 boundaries (1024 tokens) on Turn 2 while 98+ MiB/block
        // 48-step models stay at 1 slot for 24 GB M4 zero-swap headroom.
        const max_budget: usize = 180 * 1024 * 1024;
        if (slot_bytes == 0 or slot_bytes * 4 <= max_budget) break :blk 4;
        if (slot_bytes * 3 <= max_budget) break :blk 3;
        if (slot_bytes * 2 <= max_budget) break :blk 2;
        break :blk 1;
    };
    const eff_namespace_seed: u64 = if (spec_engine) |se|
        cfg.namespace_seed ^ spec_disk.namespaceTag(se)
    else
        cfg.namespace_seed;
    const cache = try allocator.create(runtime_disk.SerialDiskCache);
    errdefer allocator.destroy(cache);
    cache.* = try runtime_disk.SerialDiskCache.init(allocator, .{
        .cache_dir = cfg.cache_dir,
        .amf_header_crc32 = model.amf_header_crc32,
        .amf_dir_crc32 = model.amf_dir_crc32,
        .namespace_seed = eff_namespace_seed,
        .kv_format = if (layout.num_kv_layers > 0) .fp16_tile else .none,
        .quant_profile_tag = 0,
        .max_kv_bytes = layout.kv_bytes,
        .max_target_state_bytes = layout.state_bytes,
        .max_spec_state_bytes = spec_bytes,
        .max_envelope_bytes = envelope_bytes,
        .max_dir_bytes = cfg.max_dir_bytes,
        .max_pending_spills = eff_pending_spills,
        .max_deferred_boundaries = eff_deferred_slots,
        .write_chunk_bytes = cfg.write_chunk_bytes,
        .enable_async_worker = cfg.enable_async_worker,
        .durability = cfg.durability,
        .saria = cfg.saria,
    }, graph.disk_prefix.targetCodec(model), if (spec_engine) |se| spec_disk.codec(se) else null);
    errdefer cache.deinit();

    graph.disk_prefix.attachSerialDiskCache(model, cache);
    return cache;
}

pub fn destroyGraphCache(
    allocator: std.mem.Allocator,
    model: *graph.GraphModel,
    spec_engine: ?*engine.SpecEngine,
    cache: *runtime_disk.SerialDiskCache,
) void {
    cache.flush();
    graph.disk_prefix.detachSerialDiskCache(model);
    if (spec_engine) |se| spec_disk.detach(se);
    cache.deinit();
    allocator.destroy(cache);
}

const synth_fixtures = @import("../model/graph/synth_fixtures.zig");

fn loadSynthLoopDenseModel(allocator: std.mem.Allocator, bundle: *const synth_fixtures.SynthLoopDenseBundle) !graph.GraphModel {
    return graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 1100,
        .max_tree_nodes = 16,
        .wide_prefill_chunk_tokens = 512,
        .startup_canary = false,
    });
}

test "M9.25 serial_disk_bindings createGraphCache/destroyGraphCache succeed on synthetic GraphModel" {
    const allocator = std.testing.allocator;
    var bundle = try synth_fixtures.buildSynthLoopDenseBundle(allocator, .{
        .hidden_size = 64,
        .vocab_size = 64,
        .num_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 64,
        .start_layer = 0,
        .end_layer = 2,
        .mode = .single_pass,
        .max_loops = 1,
    });
    defer bundle.deinit(allocator);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/bindings_ok", .{tmp.sub_path});

    var model = try loadSynthLoopDenseModel(allocator, &bundle);
    defer model.deinit(allocator);

    const cache = try createGraphCache(allocator, &model, null, .{
        .cache_dir = cache_dir,
        .namespace_seed = 0x5345_5256_4539_3235,
        .enable_async_worker = false,
        .saria = .{ .enabled = false },
    });
    try std.testing.expect(model.serial_disk_cache != null);
    try std.testing.expect(model.serial_disk_cache.? == cache);
    destroyGraphCache(allocator, &model, null, cache);
    try std.testing.expect(model.serial_disk_cache == null);
}

test "M9.25 serial_disk_bindings createGraphCache fails closed with UnsupportedState when LoopCD is enabled" {
    const allocator = std.testing.allocator;
    var bundle = try synth_fixtures.buildSynthLoopDenseBundle(allocator, .{
        .hidden_size = 64,
        .vocab_size = 64,
        .num_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 64,
        .start_layer = 0,
        .end_layer = 2,
        .mode = .single_pass,
        .max_loops = 1,
    });
    defer bundle.deinit(allocator);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/bindings_loopcd", .{tmp.sub_path});

    var model = try loadSynthLoopDenseModel(allocator, &bundle);
    defer model.deinit(allocator);

    model.loop_cd.enabled = true;
    try std.testing.expectError(
        error.UnsupportedState,
        createGraphCache(allocator, &model, null, .{
            .cache_dir = cache_dir,
            .namespace_seed = 0x5345_5256_4539_3235,
        }),
    );
    model.loop_cd.enabled = false;
    model.enable_loop_early_exit = true;
    model.effective_max_loops = 2;
    try std.testing.expectError(
        error.UnsupportedState,
        createGraphCache(allocator, &model, null, .{
            .cache_dir = cache_dir,
            .namespace_seed = 0x5345_5256_4539_3235,
        }),
    );
    try std.testing.expect(model.serial_disk_cache == null);
    try std.testing.expectEqual(@as(anyerror, error.DiskPrefixCacheNotWired), mapUnsupportedToNotWired(error.UnsupportedState));
    try std.testing.expectEqual(@as(anyerror, error.DiskPrefixCacheNotWired), mapUnsupportedToNotWired(error.UnsupportedMode));
    try std.testing.expectEqual(@as(anyerror, error.OutOfMemory), mapUnsupportedToNotWired(error.OutOfMemory));
}
