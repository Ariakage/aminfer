//! `.amf` tensor binding, wired weight/scratch arena lifecycle (`loadFromBytes`, `loadFromFile`, `loadInternal`, `deinit`), and Step-LoRA loading.

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const expert = @import("../../expert/source.zig");
const page = @import("../../mem/page.zig");
const budget_mod = @import("../../mem/budget.zig");
const arena_mod = @import("../../mem/arena.zig");
const vision_cache_mod = @import("../../mem/vision_cache.zig");
const quant = @import("../../quant/spec.zig");
const amf = @import("../../format/amf.zig");
const dequant = @import("../../gpu/dequant.zig");
const quant_formats = @import("../../gpu/quant_formats.zig");
const attention = @import("../../gpu/attention.zig");
const moe = @import("../../gpu/moe.zig");
const hybrid = @import("../../gpu/hybrid.zig");
const chat_template_mod = @import("../chat_template.zig");
const sysinfo = @import("../../platform/sysinfo.zig");
const chip_profile_mod = @import("../../platform/chip_profile.zig");
const aio = @import("../../storage/aio.zig");
const cache_mod = @import("../../storage/cache.zig");
const ple_mod = @import("../../storage/ple.zig");
const sme = @import("../../cpu/sme.zig");
const qwen3 = @import("../qwen3.zig");
const lora = @import("../lora.zig");
const vision_mod = @import("../../gpu/vision.zig");
const vmstat = @import("../../platform/vmstat.zig");
const transport = @import("../../cluster/transport.zig");
const expert_parallel = @import("../../cluster/expert_parallel.zig");
const dflare_dfly = @import("../../spec/dflare_dfly.zig");
const tree_mod = @import("../../spec/tree.zig");
const predictor_mod = @import("../../ane/predictor.zig");
const xlp_mod = @import("xlp.zig");
const graph_predictor = @import("predictor.zig");
const m82_rt = @import("../m82_runtime.zig");

const config_mod = @import("config.zig");
const model_types_mod = @import("model_types.zig");
const cold_media = @import("cold_media.zig");
const multimodal_lora_mod = @import("multimodal_lora.zig");

const AdapterProjKind = config_mod.AdapterProjKind;
const GraphConfig = config_mod.GraphConfig;
const MAX_SHARD_BYTES = model_types_mod.MAX_SHARD_BYTES;
const MAX_ADAPTER_PROJS_PER_LAYER = model_types_mod.MAX_ADAPTER_PROJS_PER_LAYER;
const GraphLoadOptions = model_types_mod.GraphLoadOptions;
const GraphLoadError = model_types_mod.GraphLoadError;
const WeightShard = model_types_mod.WeightShard;
const GrLayerWeights = model_types_mod.GrLayerWeights;
const MhcLayerWeights = model_types_mod.MhcLayerWeights;
const MhcSinkhornSublayerWeights = model_types_mod.MhcSinkhornSublayerWeights;
const MhcSinkhornLayerWeights = model_types_mod.MhcSinkhornLayerWeights;
const G27DsaScratchBindings = model_types_mod.G27DsaScratchBindings;
const G27KdaScratchBindings = model_types_mod.G27KdaScratchBindings;
const CedBridgeWeights = model_types_mod.CedBridgeWeights;
const MlaScratchBindings = model_types_mod.MlaScratchBindings;
const Qwen4HcSublayerWeights = model_types_mod.Qwen4HcSublayerWeights;
const Qwen4HcLayerWeights = model_types_mod.Qwen4HcLayerWeights;
const Qwen4HcScratchBindings = model_types_mod.Qwen4HcScratchBindings;
const Qwen4PleLayerWeights = model_types_mod.Qwen4PleLayerWeights;
const Qwen4PleScratchBindings = model_types_mod.Qwen4PleScratchBindings;
const DsV41CompressorWeights = model_types_mod.DsV41CompressorWeights;
const DsV41IndexerWeights = model_types_mod.DsV41IndexerWeights;
const DsV41AttnScratchBindings = model_types_mod.DsV41AttnScratchBindings;
const DsV41EngramLayerWeights = model_types_mod.DsV41EngramLayerWeights;
const LayerAttention = model_types_mod.LayerAttention;
const GraphLayerWeights = model_types_mod.GraphLayerWeights;
const PleRuntime = model_types_mod.PleRuntime;
const ColdRuntime = model_types_mod.ColdRuntime;
const LoopAdapterRuntime = model_types_mod.LoopAdapterRuntime;
const GraphModel = model_types_mod.GraphModel;
const readFloatElem = model_types_mod.readFloatElem;
const decodeMatrixRowF32 = model_types_mod.decodeMatrixRowF32;
const VisionAmfSource = multimodal_lora_mod.VisionAmfSource;
const isVisionAmfName = multimodal_lora_mod.isVisionAmfName;
const amfToScalarDType = multimodal_lora_mod.amfToScalarDType;
const inferVisionConfigFromEntries = multimodal_lora_mod.inferVisionConfigFromEntries;
const initGraphVisionState = multimodal_lora_mod.initGraphVisionState;
const AmfSource = GraphModel.AmfSource;

pub fn loadFromBytes(
    allocator: std.mem.Allocator,
    amf_bytes: []const u8,
    config: GraphConfig,
    options: GraphLoadOptions,
) GraphLoadError!GraphModel {
    const t_total0 = try vmstat.nowNs();
    var parsed = try amf.Parsed.parseBytes(allocator, amf_bytes);
    defer parsed.deinit(allocator);
    const open_ns = (try vmstat.nowNs()) -| t_total0;
    var model: GraphModel = undefined;
    try loadInternal(&model, allocator, .{ .bytes = .{ .parsed = &parsed, .raw = amf_bytes } }, config, options);
    const total_ns = (try vmstat.nowNs()) -| t_total0;
    model.load_timings.open_ns = open_ns;
    model.load_timings.total_ns = total_ns;
    const accounted = model.load_timings.open_ns +| model.load_timings.mlock_ns +|
        model.load_timings.pread_ns +| model.load_timings.crc_ns;
    model.load_timings.setup_ns = total_ns -| accounted;
    return model;
}

pub fn loadFromFile(
    allocator: std.mem.Allocator,
    amf_path: [:0]const u8,
    config: GraphConfig,
    options: GraphLoadOptions,
) GraphLoadError!GraphModel {
    const t_total0 = try vmstat.nowNs();
    var file = try amf.AmfFile.open(allocator, amf_path);
    defer file.close(allocator);
    var model: GraphModel = undefined;
    try loadInternal(&model, allocator, .{ .file = .{ .file = &file, .path = amf_path } }, config, options);
    const total_ns = (try vmstat.nowNs()) -| t_total0;
    model.load_timings.open_ns = file.open_ns;
    model.load_timings.total_ns = total_ns;
    const accounted = model.load_timings.open_ns +| model.load_timings.mlock_ns +|
        model.load_timings.pread_ns +| model.load_timings.crc_ns;
    model.load_timings.setup_ns = total_ns -| accounted;
    return model;
}

pub fn deinit(self: *GraphModel, allocator: std.mem.Allocator) void {
    if (self.pending_async_frame_sig != 0) {
        self.compute.waitIdleBestEffort();
        self.pending_async_frame_sig = 0;
    }
    self.frame_has_qwen4_ple_read = false;
    dflare_dfly.unregisterContextHistoryProvider(self);
    if (self.m82) |rt| {
        rt.deinit(allocator, self.compute);
        self.m82 = null;
    }
    if (self.lora_ws) |*ws| {
        ws.deinit(self.compute);
        self.lora_ws = null;
    }
    if (self.lora_pipes) |lp| {
        lp.deinit();
        self.lora_pipes = null;
    }
    self.lora_registry = null;
    self.active_lora_slot = lora.NO_ADAPTER;
    if (self.vision_embed_cache) |*vc| {
        vc.deinit(allocator);
        self.vision_embed_cache = null;
    }
    self.mm_scratch.deinit(self.compute);
    self.vision_state.deinit(allocator, self.compute);
    if (self.adapter_rt) |art| {
        art.deinit(allocator);
        allocator.destroy(art);
        self.adapter_rt = null;
    }
    if (self.cold_rt) |crt| {
        if (crt.pending_frame_pins) {
            crt.expert_cache.releasePins();
            crt.pending_frame_pins = false;
        }
        graph_predictor.settleAneInflight(crt);
        if (crt.ane_predictor) |pred| {
            pred.deinit(allocator);
            crt.ane_predictor = null;
        }
        if (crt.xlp) |xp| {
            xp.deinit(allocator);
            crt.xlp = null;
        }
        if (crt.cold_masks_by_layer.len > 0) allocator.free(crt.cold_masks_by_layer);
        allocator.free(crt.r0_selected);
        crt.expert_cache.deinit(allocator);
        crt.reader.deinit(allocator);
        crt.pool.deinit();
        if (crt.sidecar_file) |*sf| sf.close(allocator);
        if (crt.amf_file) |*f| f.close(allocator);
        allocator.destroy(crt);
        self.cold_rt = null;
    }
    if (self.router_trace_valid.len > 0) {
        allocator.free(self.router_trace_valid);
        self.router_trace_valid = &.{};
    }
    if (self.hidden_capture_valid.len > 0) {
        allocator.free(self.hidden_capture_valid);
        self.hidden_capture_valid = &.{};
    }
    if (self.ple_rt) |prt| {
        allocator.free(prt.f32_tmp);
        prt.scratch.deinit(allocator);
        prt.store.deinit(allocator);
        allocator.destroy(prt);
        self.ple_rt = null;
    }
    for (self.layers) |*layer| {
        switch (layer.attn) {
            .qsa => |*qsa| {
                qsa.kv_ring.removeResident(self.compute) catch |err| {
                    std.debug.panic("QSA kv_ring.removeResident failed: {}", .{err});
                };
                qsa.kv_ring.deinit(allocator);
            },
            .swa => |*swa| {
                swa.kv_ring.removeResident(self.compute) catch |err| {
                    std.debug.panic("SWA kv_ring.removeResident failed: {}", .{err});
                };
                swa.kv_ring.deinit(allocator);
            },
            .mla_csa2 => |*mla| {
                if (mla.w_uk_t_heads.len > 0) allocator.free(mla.w_uk_t_heads);
                if (mla.w_uv_heads.len > 0) allocator.free(mla.w_uv_heads);
            },
            .mla_dsa => |*mla| {
                if (mla.w_uk_t_heads.len > 0) allocator.free(mla.w_uk_t_heads);
                if (mla.w_uv_heads.len > 0) allocator.free(mla.w_uv_heads);
            },
            .ds_v41_mla => |*ds| {
                if (ds.wo_a_groups.len > 0) allocator.free(ds.wo_a_groups);
            },
            else => {},
        }
        if (layer.expert_sources.len > 0) allocator.free(layer.expert_sources);
    }
    if (self.last_four_stream_hidden_host.len > 0) allocator.free(self.last_four_stream_hidden_host);
    if (self.qwen4_ple_row_ids_host.len > 0) allocator.free(self.qwen4_ple_row_ids_host);
    if (self.dflare_tap_storage.len > 0) allocator.free(self.dflare_tap_storage);
    if (self.loop_cd_strong_f32.len > 0) allocator.free(self.loop_cd_strong_f32);
    if (self.loop_cd_weak_f32.len > 0) allocator.free(self.loop_cd_weak_f32);
    if (self.cluster_assignments.len > 0) allocator.free(self.cluster_assignments);
    if (self.cluster_accum_f32.len > 0) allocator.free(self.cluster_accum_f32);
    if (self.ced_encoder_sum_host.len > 0) allocator.free(self.ced_encoder_sum_host);
    if (self.ced_encoder_summary_host.len > 0) allocator.free(self.ced_encoder_summary_host);
    if (self.ced_last_decoder_hidden_host.len > 0) allocator.free(self.ced_last_decoder_hidden_host);
    if (self.ced_tree_top_hidden_host.len > 0) allocator.free(self.ced_tree_top_hidden_host);
    if (self.gqa_kv_tiles.len > 0) {
        self.compute.removeTilesResident(self.gqa_kv_tiles) catch |err| {
            std.debug.panic("removeTilesResident failed in GraphModel.deinit: {}", .{err});
        };
        for (self.gqa_kv_tiles) |tile| tile.close();
        allocator.free(self.gqa_kv_tiles);
    }
    self.compute.removeResident(&.{self.scratch_buf}) catch |err| {
        std.debug.panic("removeResident(scratch) failed in GraphModel.deinit: {}", .{err});
    };
    for (self.weight_shards) |ws| {
        self.compute.removeResident(&.{ws.buffer}) catch |err| {
            std.debug.panic("removeResident(weight_shard) failed in GraphModel.deinit: {}", .{err});
        };
    }
    self.scratch_buf.close();
    self.scratch_arena.deinit();
    for (self.weight_shards) |*ws| {
        ws.buffer.close();
        ws.arena.deinit();
    }
    allocator.free(self.weight_shards);
    allocator.free(self.layers);
    allocator.free(self.token_history);
    allocator.free(self.ple_row_indices_host);
    if (self.active_tile_phys_ring.len > 0) allocator.free(self.active_tile_phys_ring);
    if (self.embed_dequant_f32) |ed| allocator.free(ed);
    if (self.qf_pipes) |*qfp| qfp.close();
    if (self.qf_tile_buf) |tb| tb.close();
    if (self.qf_tile_region) |tr| tr.deinit();
    if (self.act_quant_buf) |ab| ab.close();
    if (self.act_quant_region) |ar| ar.deinit();

    self.hybrid_pipes.close();
    self.moe_pipes.close();
    self.attn_pipes.close();
    self.dequant_pipes.close();
    self.compute.close();
    self.library.close();
    self.device.close();
}

// -----------------------------------------------------------------------
// Internal Loader
// -----------------------------------------------------------------------

pub fn loadInternal(
    out: *GraphModel,
    allocator: std.mem.Allocator,
    source: AmfSource,
    config: GraphConfig,
    options: GraphLoadOptions,
) GraphLoadError!void {
    const t_internal0 = try vmstat.nowNs();
    try config.validate();
    if (options.max_seq_len == 0 or options.chunk_tokens == 0) return error.InvalidConfig;
    if (options.max_tree_nodes == 0 or options.max_tree_nodes > hybrid.MAX_TREE_NODES) return error.InvalidConfig;

    const effective_max_loops: u32 = options.max_loops_override orelse config.axes.loop_schedule.max_loops;
    if (effective_max_loops == 0) return error.InvalidConfig;
    const ane_admit_ranks = try graph_predictor.validateAneAdmitRanks(options.ane_admit_ranks);

    const device = try metal.Device.open();
    errdefer device.close();
    const dev_info = try device.info();
    const library = try metal.Library.openEmbedded(device);
    errdefer library.close();
    var compute = try metal.Compute.init(device);
    errdefer compute.close();
    var dequant_pipes = try dequant.DequantPipelines.initWithOptions(device, library, .{
        .backend_mode = options.prefill_backend_mode,
        .strict_nax = options.strict_nax,
    });
    errdefer dequant_pipes.close();
    const attn_pipes = try attention.AttentionPipelines.init(device, library);
    errdefer attn_pipes.close();
    const moe_pipes = try moe.MoePipelines.init(device, library);
    errdefer moe_pipes.close();
    const hybrid_pipes = try hybrid.HybridPipelines.init(device, library);
    errdefer hybrid_pipes.close();

    const facts = try sysinfo.Facts.read();
    const resolved_chip_profile = chip_profile_mod.ChipProfile.resolve(
        facts,
        dev_info.name(),
        dev_info.appleGpuFamily(),
        options.bus_bandwidth_gbs_override,
    );
    const wired_budget = options.wired_budget_override orelse budget_mod.Budget.compute(.{
        .memory_bytes = facts.memory_bytes,
        .user_wire_limit = facts.user_wire_limit,
        .global_user_wire_limit = facts.global_user_wire_limit,
        .gpu_working_set_bytes = dev_info.recommendedMaxWorkingSetSize(),
        .configured_cap = null,
        .headroom_bytes = budget_mod.DEFAULT_HEADROOM_BYTES,
    });

    // --- 1. Resolve W20/G22 Vision Tower (embedded or sidecar) & partition wired shards ---
    const entries = source.entries();
    var vis_sidecar_file: ?amf.AmfFile = null;
    defer if (vis_sidecar_file) |*sf| sf.close(allocator);
    if (!options.disable_vision_tower) {
        if (options.vision_amf_path) |vis_path| {
            vis_sidecar_file = try amf.AmfFile.open(allocator, vis_path);
        }
    }
    const vis_source: VisionAmfSource = if (vis_sidecar_file) |*sf|
        .{ .sidecar = &sf.parsed }
    else
        .{ .main = source };
    const resolved_vision_cfg: vision_mod.VisionTowerConfig = if (options.disable_vision_tower)
        .{ .has_vision = false }
    else if (options.vision_config) |explicit_vcfg| blk: {
        try explicit_vcfg.validate();
        break :blk explicit_vcfg;
    } else try inferVisionConfigFromEntries(vis_source, config.hidden_size, options.vision_max_patches);
    const vis_scratch_bytes: usize = if (resolved_vision_cfg.has_vision)
        try vision_mod.VisionTowerScratch.requiredBytes(resolved_vision_cfg)
    else
        0;

    var vis_sidecar_bytes: usize = 0;
    if (vis_sidecar_file) |*sf| {
        for (sf.parsed.entries) |*se| {
            const sk = try se.tensorKind();
            if (sk == .metadata or sk == .sparse_table or sk == .cold_expert) continue;
            vis_sidecar_bytes += try page.alignUp(@intCast(se.blob_bytes));
        }
        if (vis_sidecar_bytes > 0) {
            vis_sidecar_bytes = try page.alignUp(vis_sidecar_bytes);
        }
    }

    var shard_sizes: std.ArrayListUnmanaged(usize) = .empty;
    defer shard_sizes.deinit(allocator);
    var entry_shard = try allocator.alloc(u16, entries.len);
    defer allocator.free(entry_shard);
    @memset(entry_shard, std.math.maxInt(u16));

    var has_any_cold = false;
    var cold_entry_count: usize = 0;
    var max_cold_triple_bytes: usize = 0;
    var max_cold_gate_bytes: usize = 0;
    var max_cold_up_bytes: usize = 0;
    var max_cold_down_bytes: usize = 0;
    var inline_loop_adapters: usize = 0;
    var cold_triple_bytes: ?[]u64 = null;
    defer if (cold_triple_bytes) |ctb| allocator.free(ctb);

    const effective_cluster_plan: ?expert_parallel.ExpertPartitionPlan = options.cluster_plan orelse
        (if (options.cluster_coordinator) |cc| cc.config.plan else null);

    // First scan: compute total bytes and identify cold experts & inline loop adapters.
    var cur_shard: usize = 0;
    try shard_sizes.append(allocator, 0);
    for (entries, 0..) |*e, idx| {
        const kind = try e.tensorKind();
        if (kind == .metadata or kind == .sparse_table) continue;
        if (options.disable_vision_tower and isVisionAmfName(e.nameSlice())) continue;
        if (kind == .cold_expert) {
            if (config.m82_family != .none) continue;
            if (effective_cluster_plan) |plan| {
                if (e.expert != amf.NO_EXPERT and !plan.isLocal(e.expert)) continue;
            }
            has_any_cold = true;
            cold_entry_count += 1;
            const aligned = try page.alignUp(@intCast(e.blob_bytes));
            const nm = e.nameSlice();
            if (std.mem.endsWith(u8, nm, ".gate_proj") or std.mem.endsWith(u8, nm, ".gate_proj.weight") or
                std.mem.endsWith(u8, nm, ".w1") or std.mem.endsWith(u8, nm, ".w1.weight"))
            {
                max_cold_gate_bytes = @max(max_cold_gate_bytes, aligned);
            } else if (std.mem.endsWith(u8, nm, ".up_proj") or std.mem.endsWith(u8, nm, ".up_proj.weight") or
                std.mem.endsWith(u8, nm, ".w3") or std.mem.endsWith(u8, nm, ".w3.weight"))
            {
                max_cold_up_bytes = @max(max_cold_up_bytes, aligned);
            } else if (std.mem.endsWith(u8, nm, ".down_proj") or std.mem.endsWith(u8, nm, ".down_proj.weight") or
                std.mem.endsWith(u8, nm, ".w2") or std.mem.endsWith(u8, nm, ".w2.weight"))
            {
                max_cold_down_bytes = @max(max_cold_down_bytes, aligned);
            }
            if (e.layer < config.num_hidden_layers and e.expert < config.num_experts) {
                if (cold_triple_bytes == null) {
                    const ctb = try allocator.alloc(u64, @as(usize, config.num_hidden_layers) * config.num_experts);
                    @memset(ctb, 0);
                    cold_triple_bytes = ctb;
                }
                const cidx = @as(usize, e.layer) * @as(usize, config.num_experts) + @as(usize, e.expert);
                cold_triple_bytes.?[cidx] += aligned;
            }
            continue;
        }
        if (kind == .hot_expert) {
            if (effective_cluster_plan) |plan| {
                if (e.expert != amf.NO_EXPERT and !plan.isLocal(e.expert)) continue;
            }
        }
        if (kind == .loop_adapter) inline_loop_adapters += 1;

        const aligned = try page.alignUp(@intCast(e.blob_bytes));
        if (shard_sizes.items[cur_shard] > 0 and shard_sizes.items[cur_shard] + aligned > MAX_SHARD_BYTES) {
            cur_shard += 1;
            if (cur_shard >= 64) return error.TooManyWeightShards;
            try shard_sizes.append(allocator, 0);
        }
        entry_shard[idx] = @intCast(cur_shard);
        shard_sizes.items[cur_shard] += aligned;
    }
    max_cold_triple_bytes = max_cold_gate_bytes + max_cold_up_bytes + max_cold_down_bytes;

    // Ensure shard 0 has room for at least 1 page even for empty edge cases.
    if (shard_sizes.items[0] == 0) shard_sizes.items[0] = page.APPLE_PAGE_SIZE;

    // If cold experts exist, reserve upward-spillover multi-class `ExpertSlotPool`
    // space at the end of shard 0 (`P2.1`) so hot experts and pinned cold experts
    // share shard 0's `MTLBuffer` zero-copy!
    // P1-B / P2.3 / P3.3: full-ledger zero-swap auto-sizing with PLE allocated FIRST.
    var cold_slot_count: u32 = 0;
    var cold_min_slots: u32 = 0;
    var cold_multi_spec: cache_mod.MultiClassPoolSpec = .{ .class_count = 1 };
    var cold_pool_bytes: usize = 0;
    var cold_min_pool_bytes: u64 = 0;
    var cold_class_summary: ColdClassSummary = .{};
    const shard0_cap_bytes: u64 = @min(@as(u64, MAX_SHARD_BYTES), dev_info.maxBufferLength());
    const shard0_avail_bytes: u64 = shard0_cap_bytes -| (try page.alignUp(shard_sizes.items[0]));
    if (has_any_cold) {
        if (source == .bytes) return error.InvalidConfig; // Cold experts require file fd
        cold_class_summary = try classifyColdExperts(
            cold_triple_bytes,
            config.num_hidden_layers,
            config.num_experts,
            max_cold_triple_bytes,
            cold_entry_count,
        );
        const top_k_max: u32 = config.maxLayerTopK();
        cold_min_slots = @max(
            @as(u32, cold_class_summary.class_count),
            @max(config.num_experts_per_tok, @min(config.num_experts, options.max_tree_nodes * config.num_experts_per_tok)),
        );
        if (options.cold_slot_count > 0) {
            cold_slot_count = @max(options.cold_slot_count, cold_min_slots);
        } else if (options.live_reclaimable_override == null and !options.strict_live_ram) {
            const auto_target: u32 = @min(@as(u32, @intCast(@max(cold_class_summary.total_cold_experts, 1))), 4096);
            cold_slot_count = @max(cold_min_slots, auto_target);
        } else {
            cold_slot_count = @max(@max(config.num_experts_per_tok * 2, 32), cold_min_slots);
        }

        const min_multi_spec = buildMultiClassSpec(cold_min_slots, cold_min_slots, cold_class_summary, top_k_max);
        cold_min_pool_bytes = try min_multi_spec.totalBytes();

        // Respect single-MTLBuffer / shard-0 cap before requesting optional RAM.
        if (cold_slot_count > cold_min_slots and shard0_avail_bytes >= cold_min_pool_bytes) {
            cold_slot_count = fitMultiClassSlotsToBudget(
                cold_min_slots,
                cold_slot_count,
                shard0_avail_bytes,
                cold_class_summary,
                top_k_max,
            );
        } else if (cold_slot_count > cold_min_slots and shard0_avail_bytes < cold_min_pool_bytes) {
            cold_slot_count = cold_min_slots;
        }
        cold_multi_spec = buildMultiClassSpec(cold_slot_count, cold_min_slots, cold_class_summary, top_k_max);
        cold_pool_bytes = try cold_multi_spec.totalBytes();
    }

    var hot_shards_bytes: u64 = 0;
    for (shard_sizes.items) |sz| hot_shards_bytes += try page.alignUp(sz);
    const max_m_early: u32 = options.max_tree_nodes;
    const ple_min_pages: usize = if (options.ple_paths.len > 0 and options.ple_cache_pages > 0)
        @min(options.ple_cache_pages, @max(@as(usize, 256), @as(usize, max_m_early) * 16))
    else
        0;
    const ple_req_extra_pages: usize = if (options.ple_paths.len > 0 and options.ple_cache_pages > ple_min_pages)
        options.ple_cache_pages - ple_min_pages
    else
        0;
    const optional_ple_bytes: u64 = @as(u64, ple_req_extra_pages) * page.APPLE_PAGE_SIZE;
    const estimated_runtime_arenas_bytes: u64 = estimateRuntimeArenasBytes(config, options);
    const required_wired_plan_bytes: u64 = hot_shards_bytes +|
        cold_min_pool_bytes +|
        (@as(u64, ple_min_pages) * page.APPLE_PAGE_SIZE) +|
        vis_sidecar_bytes +|
        vis_scratch_bytes +|
        estimated_runtime_arenas_bytes +|
        options.external_wired_reserve_bytes;
    // R9: admit optional cold-slot / PLE cache bytes only against non-anonymous
    // reclaimable RAM (`free + speculative + purgeable + external`).
    // For opportunistic auto cold-slot expansion (`cold_slot_count == 0`), bound
    // extra slots strictly by `idleZeroSwapBytes()` (`free + speculative + purgeable`)
    // minus `>= 1 GiB` reserve so unbounded auto-expansion never drains macOS's
    // active `external` file-backed dylib working set into swap on a live desktop.
    const is_auto_cold = has_any_cold and options.cold_slot_count == 0 and options.live_reclaimable_override == null and !options.strict_live_ram;
    const live_snap_opt: ?vmstat.Snapshot = if (options.live_reclaimable_override == null)
        try vmstat.Snapshot.capture()
    else
        null;
    const live_reclaimable_bytes: u64 = options.live_reclaimable_override orelse
        live_snap_opt.?.liveZeroSwapReclaimableBytes();
    if (is_auto_cold and cold_slot_count > cold_min_slots) {
        const auto_margin_bytes: u64 = @max(options.live_safety_margin_bytes, 1024 * 1024 * 1024);
        const auto_idle_budget: u64 = live_snap_opt.?.idleZeroSwapBytes() -| auto_margin_bytes;
        const auto_extra_cold_cap: u64 = auto_idle_budget -| (required_wired_plan_bytes +| optional_ple_bytes);
        const max_auto_cold_bytes: u64 = @min(cold_min_pool_bytes +| auto_extra_cold_cap, @max(cold_min_pool_bytes, shard0_avail_bytes));
        cold_slot_count = fitMultiClassSlotsToBudget(
            cold_min_slots,
            cold_slot_count,
            max_auto_cold_bytes,
            cold_class_summary,
            config.maxLayerTopK(),
        );
        cold_multi_spec = buildMultiClassSpec(cold_slot_count, cold_min_slots, cold_class_summary, config.maxLayerTopK());
        cold_pool_bytes = try cold_multi_spec.totalBytes();
    }
    const optional_cold_bytes: u64 = @as(u64, cold_pool_bytes) -| cold_min_pool_bytes;
    var live_admission = try wired_budget.planWithLiveRam(
        required_wired_plan_bytes,
        optional_cold_bytes +| optional_ple_bytes,
        live_reclaimable_bytes,
        .{
            .live_safety_margin_bytes = options.live_safety_margin_bytes,
            .strict_live_ram = options.strict_live_ram,
        },
    );
    var eff_ple_cache_pages: usize = options.ple_cache_pages;
    if (live_admission.cache_scaled_down) {
        var rem_grant: u64 = live_admission.granted_optional_cache_bytes;
        // P3.3: Allocate `PlePageCache` FIRST so `cold_slot_count` never starves PLE!
        if (ple_req_extra_pages > 0) {
            const granted_ple_extra: usize = budget_mod.scaleOptionalCount(ple_req_extra_pages, page.APPLE_PAGE_SIZE, rem_grant, 0);
            eff_ple_cache_pages = ple_min_pages + granted_ple_extra;
            rem_grant -|= @as(u64, granted_ple_extra) * page.APPLE_PAGE_SIZE;
        }
        if (has_any_cold and cold_slot_count > cold_min_slots) {
            const max_cold_bytes: u64 = @min(cold_min_pool_bytes +| rem_grant, @max(cold_min_pool_bytes, shard0_avail_bytes));
            cold_slot_count = fitMultiClassSlotsToBudget(
                cold_min_slots,
                cold_slot_count,
                max_cold_bytes,
                cold_class_summary,
                config.maxLayerTopK(),
            );
            cold_multi_spec = buildMultiClassSpec(cold_slot_count, cold_min_slots, cold_class_summary, config.maxLayerTopK());
            cold_pool_bytes = try cold_multi_spec.totalBytes();
        }
    }
    if (has_any_cold) {
        shard_sizes.items[0] += cold_pool_bytes;
    }

    // Allocate wired weight shards & load every wired tensor once.
    const weight_shards = try allocator.alloc(WeightShard, shard_sizes.items.len);
    var shards_built: usize = 0;
    errdefer {
        for (0..shards_built) |si| {
            compute.removeResident(&.{weight_shards[si].buffer}) catch |err| {
                std.debug.panic("removeResident failed during GraphModel errdefer: {}", .{err});
            };
            weight_shards[si].buffer.close();
            weight_shards[si].arena.deinit();
        }
        allocator.free(weight_shards);
    }

    const t_mlock0 = try vmstat.nowNs();
    var total_wired_bytes: u64 = 0;
    for (shard_sizes.items, 0..) |sz, si| {
        const aligned_sz = try page.alignUp(sz);
        const shard_plan_bytes: u64 = if (wired_budget.enforce_process_ledger)
            aligned_sz
        else
            total_wired_bytes + aligned_sz;
        try wired_budget.checkPlan(shard_plan_bytes);
        var w_arena = try arena_mod.WiredArena.init(aligned_sz, wired_budget);
        errdefer w_arena.deinit();
        const w_buf = try metal.Buffer.wrap(device, w_arena.bytes());
        errdefer w_buf.close();
        try compute.makeResident(&.{w_buf});
        weight_shards[si] = .{ .arena = w_arena, .buffer = w_buf };
        shards_built += 1;
        total_wired_bytes += aligned_sz;
    }
    const weight_mlock_ns = (try vmstat.nowNs()) -| t_mlock0;

    const entry_offsets = try allocator.alloc(u64, entries.len);
    defer allocator.free(entry_offsets);
    const entry_slices = try allocator.alloc([]u8, entries.len);
    defer allocator.free(entry_slices);
    const entry_page_slices = try allocator.alloc([]align(page.APPLE_PAGE_SIZE) u8, entries.len);
    defer allocator.free(entry_page_slices);
    @memset(entry_offsets, 0);
    @memset(entry_slices, &.{});
    @memset(entry_page_slices, &.{});

    var load_timings: amf.LoadTimings = .{
        .mlock_ns = weight_mlock_ns,
        .verify_crcs = options.verify_crcs,
    };
    switch (source) {
        .file => |f| {
            var wired_spec_count: usize = 0;
            for (entries, 0..) |_, idx| {
                if (entry_shard[idx] != std.math.maxInt(u16)) wired_spec_count += 1;
            }
            const blob_specs = try allocator.alloc(amf.BlobLoadSpec, wired_spec_count);
            defer allocator.free(blob_specs);

            var spec_i: usize = 0;
            for (entries, 0..) |*e, idx| {
                const si = entry_shard[idx];
                if (si == std.math.maxInt(u16)) continue;
                const len: usize = @intCast(e.blob_bytes);
                const raw = try weight_shards[si].arena.allocPages(len);
                entry_offsets[idx] = weight_shards[si].arena.offsetOf(raw.ptr);
                entry_slices[idx] = raw[0..len];
                entry_page_slices[idx] = raw;
                blob_specs[spec_i] = .{
                    .file_offset = e.blob_offset,
                    .dst = raw,
                    .expected_crc32 = e.blob_crc32,
                };
                spec_i += 1;
            }
            try f.file.loadBlobSpecs(allocator, blob_specs, .{
                .verify_crcs = options.verify_crcs,
                .max_workers = options.load_workers,
                .max_coalesce_bytes = options.load_coalesce_bytes,
                .timings = &load_timings,
            });
            load_timings.mlock_ns = weight_mlock_ns;
        },
        .bytes => |b| {
            var total_bytes: u64 = 0;
            var blob_count: u32 = 0;
            var copy_ns: u64 = 0;
            var crc_ns: u64 = 0;
            for (entries, 0..) |*e, idx| {
                const si = entry_shard[idx];
                if (si == std.math.maxInt(u16)) continue;
                const len: usize = @intCast(e.blob_bytes);
                const t0 = try vmstat.nowNs();
                const raw = try b.parsed.loadBlobFromBytesOpt(b.raw, e, &weight_shards[si].arena, false);
                const t1 = try vmstat.nowNs();
                copy_ns += t1 -| t0;
                if (options.verify_crcs) {
                    if (amf.Crc32.hash(raw) != e.blob_crc32) {
                        return error.BlobChecksumMismatch;
                    }
                    const t2 = try vmstat.nowNs();
                    crc_ns += t2 -| t1;
                }
                entry_offsets[idx] = weight_shards[si].arena.offsetOf(raw.ptr);
                entry_slices[idx] = raw[0..len];
                entry_page_slices[idx] = raw;
                total_bytes += len;
                blob_count += 1;
            }
            load_timings.pread_ns = copy_ns;
            load_timings.crc_ns = crc_ns;
            load_timings.thread_pread_ns = copy_ns;
            load_timings.thread_crc_ns = crc_ns;
            load_timings.bytes_read = total_bytes;
            load_timings.blob_count = blob_count;
            load_timings.coalesced_reads = blob_count;
            load_timings.worker_threads = if (blob_count > 0) 1 else 0;
        },
    }

    // Build lookup map: entry pointer -> index.
    const entry_base_ptr = @intFromPtr(entries.ptr);
    const entryIndexOf = struct {
        fn call(base: usize, e: *const amf.TensorEntry) usize {
            return (@intFromPtr(e) - base) / @sizeOf(amf.TensorEntry);
        }
    }.call;

    const bindLinear = struct {
        fn call(
            src: AmfSource,
            shards: []const WeightShard,
            e_shard: []const u16,
            e_off: []const u64,
            e_slice: []const []u8,
            base_ptr: usize,
            name: []const u8,
            expected_n: u32,
            expected_k: u32,
        ) GraphLoadError!qwen3.LinearBinding {
            const e = src.find(name) orelse blk: {
                var alt_buf: [96]u8 = undefined;
                const alt = std.fmt.bufPrint(&alt_buf, "{s}.weight", .{name}) catch return error.MissingTensor;
                break :blk src.find(alt) orelse return error.MissingTensor;
            };
            const idx = entryIndexOf(base_ptr, e);
            const si = e_shard[idx];
            if (si == std.math.maxInt(u16)) return error.MissingTensor;
            if (e.shape[0] != expected_n or e.shape[1] != expected_k) return error.TensorShapeMismatch;
            const dt = try e.dataType();
            if (!dequant.isSupportedLinearAmfDType(dt)) return error.UnsupportedDType;
            dequant.validateLinearAmfShape(dt, expected_n, expected_k, e.group_size) catch |err| switch (err) {
                error.UnexpectedTensorDType => return error.UnsupportedDType,
                else => |se| return se,
            };
            const wdt = dequant.legacyWeightDTypeForAmf(dt);
            const buf = shards[si].buffer;
            const off = e_off[idx];
            const raw = e_slice[idx];
            const has_params = (e.params_bytes > 0);
            const sb_bind: ?metal.BufferBinding = if (has_params)
                .{ .buffer = buf, .offset = off + e.params_offset }
            else
                null;
            const sb_host: ?[]const u8 = if (has_params and raw.len >= e.params_offset + e.params_bytes)
                raw[@intCast(e.params_offset)..][0..@intCast(e.params_bytes)]
            else
                null;
            const alg_b: u64 = e.data_bytes + e.params_bytes;
            return .{
                .weight = .{ .buffer = buf, .offset = off },
                .scale_bias = sb_bind,
                .n = expected_n,
                .k = expected_k,
                .dtype = wdt,
                .amf_dtype = dt,
                .group_size = e.group_size,
                .tensor_scale_per_row = dequant.isTensorScalePerRow(dt, expected_n, e.params_bytes),
                .alg_bytes = alg_b,
                .layout = try e.tensorLayout(),
                .param_kind = try e.quantParamKind(),
                .weight_host = raw[0..@min(raw.len, @as(usize, @intCast(e.data_bytes)))],
                .scale_bias_host = sb_host,
            };
        }
    }.call;

    const bindNorm = struct {
        fn call(
            src: AmfSource,
            shards: []const WeightShard,
            e_shard: []const u16,
            e_off: []const u64,
            e_slice: []const []u8,
            base_ptr: usize,
            name: []const u8,
            expected_len: u32,
        ) GraphLoadError!qwen3.NormBinding {
            const e = src.find(name) orelse blk: {
                var alt_buf: [96]u8 = undefined;
                const alt = std.fmt.bufPrint(&alt_buf, "{s}.weight", .{name}) catch return error.MissingTensor;
                break :blk src.find(alt) orelse return error.MissingTensor;
            };
            const idx = entryIndexOf(base_ptr, e);
            const si = e_shard[idx];
            if (si == std.math.maxInt(u16)) return error.MissingTensor;
            if (e.shape[0] != expected_len) return error.TensorShapeMismatch;
            const dt = try e.dataType();
            const fdt: quant.FloatDType = switch (dt) {
                .f16 => .f16,
                .bf16 => .bf16,
                else => return error.UnsupportedDType,
            };
            return .{
                .binding = .{ .buffer = shards[si].buffer, .offset = e_off[idx] },
                .dtype = fdt,
                .host_bytes = e_slice[idx],
            };
        }
    }.call;

    // --- 2. Global embeddings, final norm, lm_head, optional early-exit gate & M9.4 `hc_mixer` ---
    const h = config.hidden_size;
    const embed = if (source.findWithWeight("embed_tokens") != null)
        try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, "embed_tokens", config.vocab_size, h)
    else
        try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, "embed", config.vocab_size, h);

    const has_qwen4_hc: bool = (config.m82_family == .none) and (source.find("layers.0.attn_hc.hc_norm.weight") != null);
    var qwen4_hc_lowrank: u32 = config.hc_lowrank;
    if (has_qwen4_hc) {
        if (source.findWithWeight("layers.0.attn_hc.in_mix_dn")) |dn_e| {
            qwen4_hc_lowrank = dn_e.shape[0];
        }
        if (qwen4_hc_lowrank == 0) return error.InvalidConfig;
    }
    const qwen4_hc_mixer: ?Qwen4HcSublayerWeights = if (has_qwen4_hc and source.find("hc_mixer.hc_norm.weight") != null) .{
        .hc_norm = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, "hc_mixer.hc_norm.weight", 4 * h),
        .in_mix_dn = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, "hc_mixer.in_mix_dn", qwen4_hc_lowrank, 4 * h),
        .in_mix_up = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, "hc_mixer.in_mix_up", 4 * h, qwen4_hc_lowrank),
        .blk_inj = null,
    } else null;

    const has_final_norm = (source.find("norm.weight") != null);
    const final_norm = if (has_final_norm)
        try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, "norm.weight", h)
    else if (qwen4_hc_mixer) |mixer|
        mixer.hc_norm
    else
        return error.MissingTensor;

    const lm_head = if (config.tie_word_embeddings)
        embed
    else if (source.findWithWeight("lm_head") != null)
        try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, "lm_head", config.vocab_size, h)
    else
        try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, "head", config.vocab_size, h);

    var early_exit_gate_host: ?[]const u8 = null;
    var early_exit_gate_dtype: quant.FloatDType = .bf16;
    if (source.find("loop.early_exit_gate.weight")) |eg_e| {
        const idx = entryIndexOf(entry_base_ptr, eg_e);
        early_exit_gate_host = entry_slices[idx];
        early_exit_gate_dtype = switch (try eg_e.dataType()) {
            .f16 => .f16,
            .bf16 => .bf16,
            else => return error.UnsupportedDType,
        };
    }

    const ced_bridge: ?CedBridgeWeights = if (config.isCausalEncDec() and source.find("enc_dec.norm.weight") != null) .{
        .norm = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, "enc_dec.norm.weight", h),
        .global_kv_a_proj = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, "enc_dec.global_kv_a_proj", config.mlaKvADim(), h),
        .global_kv_norm = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, "enc_dec.global_kv_norm.weight", config.kv_lora_rank),
    } else null;

    // --- 3. Compute exact scratch arena size ---
    const max_m = options.max_tree_nodes;
    var num_gdn_layers: u32 = 0;
    var num_qsa_layers: u32 = 0;
    var num_gqa_layers: u32 = 0;
    var num_swa_layers: u32 = 0;
    var num_mla_layers: u32 = 0;
    var num_mla_full_layers: u32 = 0;
    var num_mla_index_layers: u32 = 0;
    var num_kda_layers: u32 = 0;
    var num_mla_dsa_layers: u32 = 0;
    var num_dsa_full_layers: u32 = 0;
    if (config.m82_family == .none) {
        for (config.axes.layer_attention_kinds, 0..) |ak, l_idx| {
            switch (ak) {
                .gated_deltanet => num_gdn_layers += 1,
                .qsa_sparse => num_qsa_layers += 1,
                .gqa_full => num_gqa_layers += 1,
                .swa_ring => num_swa_layers += 1,
                .mla_csa2 => {
                    num_mla_layers += 1;
                    switch (config.csa2_modes[l_idx]) {
                        .full => {
                            num_mla_full_layers += 1;
                            num_mla_index_layers += 1;
                        },
                        .reindex => num_mla_index_layers += 1,
                        .reuse => {},
                    }
                },
                .kda_linear => num_kda_layers += 1,
                .mla_dsa => {
                    num_mla_dsa_layers += 1;
                    if (config.dsaIndexerMode(l_idx) == .full) {
                        num_dsa_full_layers += 1;
                    }
                },
            }
        }
    }
    const is_ds_v41_attn: bool = (config.m82_family == .none) and (num_mla_layers > 0) and
        (source.findWithWeight("layers.0.attn.wkv") != null) and
        (source.findWithWeight("layers.0.self_attn.kv_b_proj") == null);
    const num_legacy_mla_layers: u32 = if (is_ds_v41_attn) 0 else num_mla_layers;
    const any_mla = (num_legacy_mla_layers > 0 or num_mla_dsa_layers > 0);
    const uses_ds_mhc_handoff: bool = (config.m82_family == .none) and config.is_deepseek_v41 and
        (if (source.findWithWeight("layers.0.hc_attn_fn")) |fe| (fe.shape[0] == 24) else false);
    const uses_mhc_s20: bool = (config.axes.residual_kind == .mhc_sinkhorn20) or uses_ds_mhc_handoff;

    // Scan M9.4 optional dense PLE, QSA real-HF indexer / gate, DeepSeek-V4.1 shared-KV & Engram dims.
    var has_qwen4_ple = false;
    var num_qwen4_ple_layers: u32 = 0;
    var max_qwen4_ple_in_dim: u32 = 0;
    var max_qwen4_ple_state_len: u32 = 0;
    var has_qsa_real_idx = false;
    var num_qsa_real_idx_layers: u32 = 0;
    var has_qsa_gate = false;
    var max_qsa_idx_n_heads: u32 = 0;
    var max_qsa_idx_head_dim: u32 = 0;
    var max_qsa_idx_ratio: u32 = 4;
    var max_qsa_idx_block_topk: u32 = 0;
    var has_ds_engram = false;
    var max_ds_engram_emb_dim: u32 = 0;
    var max_ds_engram_wkv_out: u32 = 0;
    var max_ds_q_lora: u32 = @max(config.q_lora_rank, 1);
    var max_ds_q_full: u32 = @max(config.mlaQDim(), 1);
    var max_ds_kv_dim: u32 = @max(config.mlaKvADim(), 1);
    var max_ds_attn_out: u32 = @max(config.mlaVDim(), 1);
    var max_ds_wo_mid: u32 = @max(h, 1);
    var max_ds_wo_g_in: u32 = @max(config.mlaVDim(), 1);
    var max_ds_wo_g_out: u32 = @max(h, 1);
    var max_ds_comp_gate: u32 = 2;
    var max_ds_idx_n_heads: u32 = 1;
    var max_ds_idx_head_dim: u32 = 32;
    var max_ds_comp_len: u32 = 1;
    const ds_idx_topk_cap: u32 = @min(@max(config.index_topk, 1), hybrid.M94_DS_INDEXER_MAX_TOPK);
    var ds_persist_extra_bytes: usize = 0;
    var ds_tree_extra_bytes: usize = 0;
    if (config.m82_family == .none) {
        var scan_buf: [160]u8 = undefined;
        for (0..config.num_hidden_layers) |li| {
            const ple_nm = std.fmt.bufPrint(&scan_buf, "layers.{d}.ple.key_proj", .{li}) catch unreachable;
            if (source.findWithWeight(ple_nm)) |pe| {
                has_qwen4_ple = true;
                num_qwen4_ple_layers += 1;
                max_qwen4_ple_in_dim = @max(max_qwen4_ple_in_dim, pe.shape[1]);
                const cw_nm = std.fmt.bufPrint(&scan_buf, "layers.{d}.ple.conv1d.weight", .{li}) catch unreachable;
                const ck: u32 = if (source.find(cw_nm)) |ce| ce.shape[1] else config.ple_conv_kernel_size;
                const dil: u32 = @max(@as(u32, 1), config.ple_number_of_conv_states);
                max_qwen4_ple_state_len = @max(max_qwen4_ple_state_len, (ck -| 1) * dil);
            }
            if (config.axes.layer_attention_kinds[li] == .qsa_sparse) {
                const qg_nm = std.fmt.bufPrint(&scan_buf, "layers.{d}.self_attn.q_gate_proj", .{li}) catch unreachable;
                if (source.findWithWeight(qg_nm) != null) has_qsa_gate = true;
                const idx_nm = std.fmt.bufPrint(&scan_buf, "layers.{d}.attn.idx.qk_proj", .{li}) catch unreachable;
                if (source.findWithWeight(idx_nm)) |ie| {
                    has_qsa_real_idx = true;
                    num_qsa_real_idx_layers += 1;
                    const kn_nm = std.fmt.bufPrint(&scan_buf, "layers.{d}.attn.idx.k_norm.weight", .{li}) catch unreachable;
                    const ihd: u32 = if (source.find(kn_nm)) |kne| kne.shape[0] else @max(@as(u32, 1), config.qsa_idx_head_dim);
                    const inh: u32 = @max(@as(u32, 1), (ie.shape[0] / ihd) -| 1);
                    const ratio: u32 = @max(@as(u32, 1), config.qsa_idx_compress_ratio);
                    const budget: u32 = if (config.qsa_idx_budget > 0) config.qsa_idx_budget else (config.qsa_top_k_blocks * ratio);
                    const btk: u32 = @min(@as(u32, 64), @max(@as(u32, 1), (budget + ratio - 1) / ratio));
                    max_qsa_idx_n_heads = @max(max_qsa_idx_n_heads, inh);
                    max_qsa_idx_head_dim = @max(max_qsa_idx_head_dim, ihd);
                    max_qsa_idx_ratio = @max(max_qsa_idx_ratio, ratio);
                    max_qsa_idx_block_topk = @max(max_qsa_idx_block_topk, btk);
                }
            }
            const eng_nm = std.fmt.bufPrint(&scan_buf, "layers.{d}.engram.wkv", .{li}) catch unreachable;
            if (source.findWithWeight(eng_nm)) |ee| {
                has_ds_engram = true;
                max_ds_engram_wkv_out = @max(max_ds_engram_wkv_out, ee.shape[0]);
                max_ds_engram_emb_dim = @max(max_ds_engram_emb_dim, ee.shape[1]);
            }
            if (is_ds_v41_attn and config.axes.layer_attention_kinds[li] == .mla_csa2) {
                const wqa_nm = std.fmt.bufPrint(&scan_buf, "layers.{d}.attn.wq_a", .{li}) catch unreachable;
                if (source.findWithWeight(wqa_nm)) |e| max_ds_q_lora = @max(max_ds_q_lora, e.shape[0]);
                const wqb_nm = std.fmt.bufPrint(&scan_buf, "layers.{d}.attn.wq_b", .{li}) catch unreachable;
                if (source.findWithWeight(wqb_nm)) |e| max_ds_q_full = @max(max_ds_q_full, e.shape[0]);
                const woa_nm = std.fmt.bufPrint(&scan_buf, "layers.{d}.attn.wo_a", .{li}) catch unreachable;
                const wob_nm = std.fmt.bufPrint(&scan_buf, "layers.{d}.attn.wo_b", .{li}) catch unreachable;
                if (source.findWithWeight(woa_nm)) |e| {
                    max_ds_wo_mid = @max(max_ds_wo_mid, e.shape[0]);
                    max_ds_wo_g_in = @max(max_ds_wo_g_in, e.shape[1]);
                }
                if (source.findWithWeight(wob_nm)) |e| {
                    max_ds_wo_mid = @max(max_ds_wo_mid, e.shape[1]);
                    max_ds_wo_g_out = @max(max_ds_wo_g_out, e.shape[1]);
                }
                const wkv_nm = std.fmt.bufPrint(&scan_buf, "layers.{d}.attn.wkv", .{li}) catch unreachable;
                const owns_kv = (source.findWithWeight(wkv_nm) != null);
                const kv_d: u32 = if (source.findWithWeight(wkv_nm)) |e| e.shape[0] else max_ds_kv_dim;
                max_ds_kv_dim = @max(max_ds_kv_dim, kv_d);
                const v_d: u32 = if (source.findWithWeight(wqb_nm)) |qbe| blk_vd: {
                    const qhd = qbe.shape[0] / @max(@as(u32, 1), config.num_attention_heads);
                    break :blk_vd if (qhd == kv_d) kv_d else @max(@as(u32, 1), config.v_head_dim);
                } else @max(@as(u32, 1), config.v_head_dim);
                max_ds_attn_out = @max(max_ds_attn_out, config.num_attention_heads * v_d);
                const comp_ratio: u32 = if (li < config.compress_ratios.len) config.compress_ratios[li] else 0;
                const win_sz: u32 = if (config.effectiveSlidingWindow() > 0)
                    @min(options.max_seq_len, config.effectiveSlidingWindow())
                else if (comp_ratio > 0)
                    @min(options.max_seq_len, 128)
                else
                    options.max_seq_len;
                if (owns_kv) {
                    ds_persist_extra_bytes += amf.align64(@as(usize, win_sz) * kv_d * 2) + 64;
                    ds_tree_extra_bytes += amf.align64(@as(usize, max_m) * kv_d * 2) + 64;
                    if (comp_ratio > 0) {
                        const comp_cap: u32 = @max(@as(u32, 1), (options.max_seq_len + comp_ratio - 1) / comp_ratio);
                        max_ds_comp_len = @max(max_ds_comp_len, comp_cap);
                        ds_persist_extra_bytes += amf.align64(@as(usize, comp_cap) * kv_d * 2) + 64;
                        ds_tree_extra_bytes += amf.align64(@as(usize, max_m) * kv_d * 2) + 64;
                        const cg_nm = std.fmt.bufPrint(&scan_buf, "layers.{d}.attn.compressor.wgate", .{li}) catch unreachable;
                        if (source.findWithWeight(cg_nm)) |cge| {
                            max_ds_comp_gate = @max(max_ds_comp_gate, cge.shape[0]);
                            ds_persist_extra_bytes += 2 * (amf.align64(@as(usize, comp_ratio) * kv_d * 4) + 64);
                            ds_tree_extra_bytes += amf.align64(@as(usize, max_m) * kv_d * 2) + 64;
                            ds_tree_extra_bytes += amf.align64(@as(usize, max_m) * cge.shape[0] * 2) + 64;
                        }
                    }
                }
                const iwk_nm = std.fmt.bufPrint(&scan_buf, "layers.{d}.attn.indexer.wk", .{li}) catch unreachable;
                if (source.findWithWeight(iwk_nm)) |iwke| {
                    const ihd = iwke.shape[0];
                    const iwqb_nm = std.fmt.bufPrint(&scan_buf, "layers.{d}.attn.indexer.wq_b", .{li}) catch unreachable;
                    const inh: u32 = if (source.findWithWeight(iwqb_nm)) |iqe| @max(@as(u32, 1), iqe.shape[0] / ihd) else 1;
                    max_ds_idx_head_dim = @max(max_ds_idx_head_dim, ihd);
                    max_ds_idx_n_heads = @max(max_ds_idx_n_heads, inh);
                    if (owns_kv) {
                        const idx_cap: u32 = if (comp_ratio > 0) @max(@as(u32, 1), (options.max_seq_len + comp_ratio - 1) / comp_ratio) else options.max_seq_len;
                        ds_persist_extra_bytes += amf.align64(@as(usize, idx_cap) * ihd * 2) + 64;
                        ds_tree_extra_bytes += amf.align64(@as(usize, max_m) * ihd * 2) + 64;
                    }
                }
            }
        }
    }
    const qsa_top_k_blocks_alloc: u32 = @max(config.qsa_top_k_blocks, max_qsa_idx_block_topk);
    const eff_kda_lora_rank: u32 = if (num_kda_layers > 0) blk_klr: {
        var rank: u32 = config.effectiveKdaLoraRank();
        var kn_buf: [96]u8 = undefined;
        for (0..config.num_hidden_layers) |li| {
            if (config.axes.layer_attention_kinds[li] != .kda_linear) continue;
            const s1 = std.fmt.bufPrint(&kn_buf, "layers.{d}.linear_attn.f_a_proj", .{li}) catch break;
            if (source.findWithWeight(s1)) |e| {
                rank = @max(rank, e.shape[0]);
                break;
            }
            const s2 = std.fmt.bufPrint(&kn_buf, "layers.{d}.self_attn.f_a_proj", .{li}) catch break;
            if (source.findWithWeight(s2)) |e| {
                rank = @max(rank, e.shape[0]);
                break;
            }
            break;
        }
        break :blk_klr @max(rank, 1);
    } else 0;
    const eff_mla_gate_dim: u32 = if (any_mla) blk_mgd: {
        var gd: u32 = @max(@as(u32, 1), config.mlaGateDim());
        var gn_buf: [96]u8 = undefined;
        for (0..config.num_hidden_layers) |li| {
            if (config.axes.layer_attention_kinds[li] != .mla_dsa) continue;
            const s1 = std.fmt.bufPrint(&gn_buf, "layers.{d}.self_attn.g_proj", .{li}) catch break;
            if (source.findWithWeight(s1)) |e| {
                gd = @max(gd, e.shape[0]);
                break;
            }
            const s2 = std.fmt.bufPrint(&gn_buf, "layers.{d}.attention.g_proj", .{li}) catch break;
            if (source.findWithWeight(s2)) |e| {
                gd = @max(gd, e.shape[0]);
                break;
            }
        }
        break :blk_mgd gd;
    } else 1;
    const dsa_max_cand: u32 = if (num_dsa_full_layers > 0)
        (if (config.index_kpool > 1)
            @max(@as(u32, 1), (options.max_seq_len / config.index_kpool) + config.index_kpool)
        else
            @max(@as(u32, 1), options.max_seq_len))
    else
        1;
    const dsa_max_out_k: u32 = if (num_dsa_full_layers > 0) blk_dok: {
        const tail_extra: u32 = if (config.index_kpool > 1 and config.index_kpool_always_select_tail)
            (config.index_kpool - 1)
        else
            0;
        const target_k: u32 = if (config.index_topk > 0) (config.index_topk + tail_extra) else options.max_seq_len;
        break :blk_dok @max(@as(u32, 1), @min(options.max_seq_len, target_k));
    } else 1;
    const has_dense_ffn = config.hasDenseFfn();
    const has_moe_ffn = config.hasMoeFfn();
    const swa_window = config.effectiveSlidingWindow();
    const swa_num_tiles: u32 = if (num_swa_layers > 0)
        @max(@as(u32, 1), (swa_window + hybrid.QSA_SWA_WINDOW_TOKENS - 1) / hybrid.QSA_SWA_WINDOW_TOKENS)
    else
        0;
    const num_chunks: u32 = (options.max_seq_len + options.chunk_tokens - 1) / options.chunk_tokens;
    const qsa_ring_mode: hybrid.HybridKvRingMode = if (config.qsa_window_size > 0 and config.qsa_window_size <= hybrid.QSA_SWA_WINDOW_TOKENS)
        .sliding_window_128
    else
        .full_chunk_512;
    const qsa_full_chunks: u32 = switch (qsa_ring_mode) {
        .sliding_window_128 => 1,
        .full_chunk_512 => (options.max_seq_len + hybrid.QSA_FULL_CHUNK_TOKENS - 1) / hybrid.QSA_FULL_CHUNK_TOKENS,
    };
    const qsa_supports_retire = (num_qsa_layers > 0 and qsa_ring_mode == .full_chunk_512);
    const retire_after: u32 = if (options.continuous_batch_only or config.head_dim != config.globalVHeadDim()) 0 else options.kv_retire_q8_after_chunks;
    const retire_chunk_tokens: u32 = if (qsa_supports_retire) hybrid.QSA_FULL_CHUNK_TOKENS else options.chunk_tokens;
    const retire_total_chunks: u32 = if (qsa_supports_retire) qsa_full_chunks else num_chunks;
    const num_retirable_kv_layers: u32 = num_gqa_layers + (if (qsa_supports_retire) num_qsa_layers else 0);
    const use_retired_q8 = (retire_after > 0 and num_retirable_kv_layers > 0 and retire_total_chunks > retire_after);
    if (use_retired_q8) {
        if ((config.head_dim % attention.KV_Q8_GROUP_SIZE) != 0) return error.InvalidConfig;
        if (qsa_supports_retire and num_gqa_layers > 0 and options.chunk_tokens != hybrid.QSA_FULL_CHUNK_TOKENS) {
            return error.InvalidConfig;
        }
    }
    const active_kv_chunks: u32 = if (options.continuous_batch_only)
        1
    else if (use_retired_q8)
        @min(retire_total_chunks, if (max_m > 1) @max(retire_after, 2) else retire_after)
    else
        retire_total_chunks;
    const max_retired_per_layer: u32 = if (use_retired_q8) retire_total_chunks - retire_after else 0;
    const qsa_num_tiles: u32 = if (options.continuous_batch_only)
        1
    else if (qsa_supports_retire and use_retired_q8)
        active_kv_chunks
    else
        qsa_full_chunks;
    const gqa_num_tiles: u32 = if (options.continuous_batch_only)
        1
    else if (use_retired_q8)
        active_kv_chunks
    else
        num_chunks;
    const retired_pool_spec: attention.RetiredKvQ8PoolSpec = .{
        .num_kv_heads = config.num_key_value_heads,
        .head_dim = config.head_dim,
        .chunk_tokens = retire_chunk_tokens,
        .max_chunks = if (use_retired_q8) num_retirable_kv_layers * max_retired_per_layer else 1,
    };
    const qsa_max_blocks: u32 = switch (qsa_ring_mode) {
        .sliding_window_128 => (hybrid.QSA_SWA_WINDOW_TOKENS + config.qsa_block_size - 1) / config.qsa_block_size,
        .full_chunk_512 => (options.max_seq_len + config.qsa_block_size - 1) / config.qsa_block_size,
    };

    const supports_wide_prefill = (config.m82_family == .none) and
        ((num_gqa_layers == 0) or (config.head_dim <= hybrid.MAX_QSA_HEAD_DIM and config.globalVHeadDim() <= hybrid.MAX_QSA_HEAD_DIM));
    const req_wide_cap: u32 = @min(attention.MAX_WIDE_PREFILL_TOKENS, @max(@as(u32, 1), options.wide_prefill_chunk_tokens));
    const dsa_limited_wide: u32 = if (num_mla_dsa_layers > 0 and dsa_max_cand > 0)
        @max(@as(u32, 1), @min(req_wide_cap, @as(u32, 8 * 1024 * 1024) / dsa_max_cand))
    else
        req_wide_cap;
    const ple_wide_cap: u32 = if (num_qwen4_ple_layers > 4)
        64
    else
        @as(u32, ple_mod.MAX_BATCH_TOKENS);
    const ple_limited_wide: u32 = if (options.ple_paths.len > 0)
        @min(dsa_limited_wide, ple_wide_cap)
    else
        dsa_limited_wide;
    const wide_prefill_max_tokens: u32 = if (options.gpu_prefill_mode == .wide and supports_wide_prefill)
        @min(ple_limited_wide, options.max_seq_len)
    else
        0;
    const wide_enabled = (wide_prefill_max_tokens > 0);
    const w_cap: usize = wide_prefill_max_tokens;
    const multi_loop = (effective_max_loops > 1);
    const use_aliased_scratch = (wide_enabled or vis_scratch_bytes > 0) and options.alias_prefill_tree_scratch;
    const logits_cap: usize = if (options.compute_all_logits and wide_enabled) @max(@as(usize, max_m), w_cap) else max_m;
    const feat_cap: usize = if (wide_enabled and options.enable_feature_taps) @max(@as(usize, max_m), w_cap) else max_m;

    // Pure-GraphModel `DFlash` (`D15`) target hidden tap configuration (`m82 == null`).
    var dflare_target_layers: [dflare_dfly.MAX_TARGET_TAPS]u16 = @splat(0);
    const dflare_tap_count: usize = try resolveDFlareTargetLayers(config, options, &dflare_target_layers);
    const dflare_ctx_hist_cap: u32 = if (dflare_tap_count > 0 and options.dflare_ctx_hist_cap > 0)
        @min(options.max_seq_len, options.dflare_ctx_hist_cap)
    else
        0;

    const addAligned = struct {
        fn call(total: *usize, n_bytes: usize) void {
            total.* += amf.align64(n_bytes) + 64;
        }
    }.call;

    const swa_q_d = if (num_swa_layers > 0) config.swaQDim() else 0;
    const swa_k_d = if (num_swa_layers > 0) config.swaKDim() else 0;
    const swa_v_d = if (num_swa_layers > 0) config.swaVDim() else 0;
    const swa_o_d = if (num_swa_layers > 0) config.swaAttnOutDim() else 0;
    const kda_qkv_d = if (num_kda_layers > 0) config.kdaQkvDim() else 0;
    const max_q_dim: u32 = @max(@max(config.qDim(), swa_q_d), @max(@max(config.gdnQkDim(), kda_qkv_d), @max(config.mlaQDim(), h)));
    const max_kv_dim: u32 = @max(
        @max(@max(config.kvDim(), config.globalVDim()), @max(swa_k_d, swa_v_d)),
        @max(@max(config.gdnQkDim(), kda_qkv_d), @max(config.gdnVDim(), @max(config.mlaKvADim(), h))),
    );
    const max_attn_out: u32 = @max(
        @max(@max(config.qDim(), config.globalAttnOutDim()), swa_o_d),
        @max(@max(config.gdnVDim(), kda_qkv_d), @max(config.mlaVDim(), h)),
    );
    const max_inter: u32 = @max(@max(config.intermediate_size, config.moe_intermediate_size), @max(config.shared_expert_intermediate_size, h));
    const max_top_k: u32 = if (has_moe_ffn) config.maxLayerTopK() else 1;
    const mla_head_in_dim: u32 = @max(config.qk_nope_head_dim, config.v_head_dim);
    const mla_head_out_dim: u32 = @max(config.kv_lora_rank, 1);

    const moe_ws_spec: moe.WorkspaceSpec = .{
        .max_tokens = max_m,
        .num_experts = if (has_moe_ffn) config.num_experts else 1,
        .top_k = max_top_k,
        .hidden_size = h,
        .intermediate_size = if (has_moe_ffn) config.moe_intermediate_size else h,
        .shared_intermediate_size = config.shared_expert_intermediate_size,
    };
    const wp_moe_ws_spec: moe.WorkspaceSpec = .{
        .max_tokens = if (wide_enabled) wide_prefill_max_tokens else 1,
        .num_experts = if (has_moe_ffn) config.num_experts else 1,
        .top_k = max_top_k,
        .hidden_size = h,
        .intermediate_size = if (has_moe_ffn) config.moe_intermediate_size else h,
        .shared_intermediate_size = config.shared_expert_intermediate_size,
    };

    // Region B (`tree_scratch_bytes`): decode & `verifyTree` scratch (aliased with Region A under `P0-B2`).
    var tree_scratch_bytes: usize = 0;
    if (has_qwen4_hc) {
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * h * 2); // stream
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * h * 2); // stream_alt (M9.15 ping-pong)
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * h * 2); // normed
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * qwen4_hc_lowrank * 2); // lowrank_u
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * h * 2); // wmix
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * 2); // inj_raw
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * 4); // inj_f32
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * 4); // inj_f32_alt (M9.15 ping-pong)
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * 4); // gr placeholders
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * 4);
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * 4);
    } else if (config.axes.residual_kind == .gated_4branch) {
        tree_scratch_bytes += try hybrid.GrStreamArena.requiredBytes(.{
            .max_tokens = max_m,
            .hidden_dim = h,
        });
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * 4); // gr_g_read
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * 4); // gr_g_write
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * 4); // gr_decay
    } else {
        if (config.axes.residual_kind.usesMhcStreams()) {
            tree_scratch_bytes += try hybrid.MhcStreamArena.requiredBytes(.{
                .max_tokens = max_m,
                .num_streams = config.mhc_num_streams,
                .hidden_size = h,
            });
            if (uses_mhc_s20) {
                addAligned(&tree_scratch_bytes, @as(usize, max_m) * 20 * 4); // g27_mhc_coeffs
                if (uses_ds_mhc_handoff) {
                    addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.mhc_num_streams * 4); // ds_mhc_pre_mix_a
                    addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.mhc_num_streams * 4); // ds_mhc_pre_mix_b
                }
            }
        }
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * 4);
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * 4);
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * 4);
    }
    if (has_qwen4_ple) {
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * @max(max_qwen4_ple_in_dim, 1) * 2); // emb
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * h * 2); // k_raw
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * h * 2); // val
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * h * 2); // gv
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * h * 2); // gv_norm
        for (0..num_qwen4_ple_layers) |_| {
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4 * h * 2); // tree_gv_norm
        }
    }
    if (has_qsa_real_idx) {
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * (max_qsa_idx_n_heads + 1) * max_qsa_idx_head_dim * 2); // qk_raw
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_qsa_idx_n_heads * max_qsa_idx_head_dim * 2); // q_idx
        for (0..num_qsa_real_idx_layers) |_| {
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_qsa_idx_head_dim * 2); // idx_tree_raw_k
        }
    }
    if (has_ds_engram) {
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * @max(max_ds_engram_emb_dim, 1) * 2); // ds_engram_emb
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * @max(max_ds_engram_wkv_out, 1) * 2); // ds_engram_wkv_out
    }
    if (is_ds_v41_attn) {
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_ds_q_lora * 2); // q_a
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_ds_q_lora * 2); // q_a_norm
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_ds_q_full * 2); // q_full
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_ds_kv_dim * 2); // kv_raw
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_ds_kv_dim * 2); // kv_norm
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_ds_kv_dim * 2); // comp_kv_in
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_ds_comp_gate * 2); // comp_gate_in
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_ds_kv_dim * 2); // comp_out
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_ds_idx_n_heads * max_ds_idx_head_dim * 2); // idx_q
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_ds_idx_head_dim * 2); // idx_k
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_ds_idx_n_heads * 2); // idx_weights
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * ds_idx_topk_cap * 4); // idx_topk
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_ds_comp_len * 4); // idx_scores
        const cand_blks: usize = (@as(usize, max_ds_comp_len) + @max(config.candidate_block_size, 1) - 1) / @max(config.candidate_block_size, 1);
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * @max(cand_blks, 1)); // idx_cand_mask
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_ds_attn_out * 2); // attn_out
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_ds_wo_mid * 2); // wo_mid
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * @max(max_ds_wo_g_in, max_ds_wo_g_out) * 2); // wo_group_in
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_ds_wo_g_out * 2); // wo_group_out
        tree_scratch_bytes += ds_tree_extra_bytes;
    }
    const is_m82 = (config.m82_family != .none);
    const is_inkling2 = config.m82_family.isInkling2();
    addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4); // token_ids
    addAligned(&tree_scratch_bytes, @as(usize, max_m) * 4); // positions
    addAligned(&tree_scratch_bytes, @as(usize, max_m) * @sizeOf(hybrid.Pos3D)); // pos3d
    addAligned(&tree_scratch_bytes, @as(usize, max_m) * 8); // ancestor_masks
    addAligned(&tree_scratch_bytes, if (is_m82) 64 else @as(usize, config.num_hidden_layers) * max_m * h * 2); // ple_f16
    addAligned(&tree_scratch_bytes, @as(usize, max_m) * h * 2); // x
    addAligned(&tree_scratch_bytes, @as(usize, max_m) * h * 2); // x_init
    const graph_loop_cd_max_m: u32 = if (config.axes.loop_schedule.isRecurrent() and !is_m82) blk_lcd: {
        const v_bytes: usize = @as(usize, config.vocab_size) * @sizeOf(f16);
        if (v_bytes == 0 or max_m == 0) break :blk_lcd 0;
        const cap_by_mem: u32 = @intCast(@max(@as(usize, 1), (4 * 1024 * 1024) / v_bytes));
        const min_dflare: u32 = @min(max_m, @as(u32, 8));
        break :blk_lcd @min(max_m, @max(min_dflare, cap_by_mem));
    } else 0;
    if (graph_loop_cd_max_m > 0) {
        addAligned(&tree_scratch_bytes, @as(usize, @max(max_m, graph_loop_cd_max_m)) * h * 2); // loop_cd_pass0_x
        addAligned(&tree_scratch_bytes, @as(usize, graph_loop_cd_max_m) * @as(usize, config.vocab_size) * 2); // loop_cd_weak_logits
    }
    addAligned(&tree_scratch_bytes, @as(usize, max_m) * h * 2); // x_norm
    addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_q_dim * 2); // q
    addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_kv_dim * 2); // k
    addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_kv_dim * 2); // v
    addAligned(&tree_scratch_bytes, if (is_m82) 64 else @as(usize, max_m) * max_q_dim * 2); // q_conv
    addAligned(&tree_scratch_bytes, if (is_m82) 64 else @as(usize, max_m) * max_kv_dim * 2); // k_conv
    addAligned(&tree_scratch_bytes, if (is_m82) 64 else @as(usize, max_m) * max_kv_dim * 2); // v_conv
    addAligned(&tree_scratch_bytes, if (is_m82) 64 else @as(usize, max_m) * max_attn_out * 2); // gdn_z
    addAligned(&tree_scratch_bytes, if (is_m82) 64 else @as(usize, max_m) * @max(@as(u32, 1), config.linear_num_value_heads) * 4); // gdn_g
    addAligned(&tree_scratch_bytes, if (is_m82) 64 else @as(usize, max_m) * @max(@as(u32, 1), config.linear_num_value_heads) * 4); // gdn_beta
    addAligned(&tree_scratch_bytes, @as(usize, max_m) * max_attn_out * 2); // attn_out
    addAligned(&tree_scratch_bytes, @as(usize, max_m) * h * 2); // proj_out
    addAligned(&tree_scratch_bytes, if (is_inkling2) 64 else @as(usize, max_m) * max_inter * 2); // dense_gate
    addAligned(&tree_scratch_bytes, if (is_inkling2) 64 else @as(usize, max_m) * max_inter * 2); // dense_up
    addAligned(&tree_scratch_bytes, if (is_inkling2) 64 else @as(usize, max_m) * max_inter * 2); // dense_act
    addAligned(&tree_scratch_bytes, if (is_m82) 64 else @as(usize, max_m) * 3 * h * 2); // aux_tree
    if (num_gqa_layers > 0) {
        const gqa_max_hd = @max(config.head_dim, config.globalVHeadDim());
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.num_attention_heads * attention.MAX_SPLITS * (gqa_max_hd + 2) * 4);
    } else {
        addAligned(&tree_scratch_bytes, 64);
    }
    if (has_moe_ffn and !is_m82) {
        addAligned(&tree_scratch_bytes, (try moe.MoeWorkspace.requiredBytes(moe_ws_spec)) + 4096);
    }
    if (num_gdn_layers > 0) {
        const qk_d = config.gdnQkDim();
        const v_d = config.gdnVDim();
        for (0..num_gdn_layers) |_| {
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * qk_d * 2); // tree_k
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * v_d * 2); // tree_v
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.linear_num_value_heads * 4); // tree_g
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.linear_num_value_heads * 4); // tree_beta
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * qk_d * 2); // tree_q_raw
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * qk_d * 2); // tree_k_raw
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * v_d * 2); // tree_v_raw
        }
    }
    if (num_qsa_layers > 0) {
        for (0..num_qsa_layers) |_| {
            tree_scratch_bytes += (try hybrid.QsaIndexBuffer.requiredBytes(.{
                .max_nodes = max_m,
                .num_kv_heads = config.num_key_value_heads,
                .top_k_blocks = qsa_top_k_blocks_alloc,
            })) + 128;
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.kvDim() * 2); // tree_k
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.kvDim() * 2); // tree_v
        }
    }
    if (num_gqa_layers > 0) {
        for (0..num_gqa_layers) |_| {
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.kvDim() * 2);
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.globalVDim() * 2);
        }
    }
    if (num_swa_layers > 0) {
        for (0..num_swa_layers) |_| {
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * swa_k_d * 2);
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * swa_v_d * 2);
        }
    }
    if (any_mla) {
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.q_lora_rank * 2); // q_a
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.q_lora_rank * 2); // q_a_norm
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.mlaQDim() * 2); // q_full
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.num_attention_heads * config.kv_lora_rank * 2); // q_nope
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.num_attention_heads * @max(config.qk_rope_head_dim, 2) * 2); // q_pe
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.mlaKvADim() * 2); // kv_a
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.kv_lora_rank * 2); // latent_raw
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.kv_lora_rank * 2); // latent_norm
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * @max(config.qk_rope_head_dim, 2) * 2); // rope_raw
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * @max(config.qk_rope_head_dim, 2) * 2); // rope_rot
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * mla_head_in_dim * 2); // head_in
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * mla_head_out_dim * 2); // head_out
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.num_attention_heads * config.kv_lora_rank * 2); // attn_latent
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * eff_mla_gate_dim * 2); // mla_gate
    }
    if (num_legacy_mla_layers > 0) {
        for (0..num_mla_index_layers) |_| {
            tree_scratch_bytes += (try hybrid.Csa2IndexBuffer.requiredBytes(.{
                .max_nodes = max_m,
                .top_k_blocks = config.csa2_top_k_blocks,
            })) + page.APPLE_PAGE_SIZE;
        }
        for (0..num_mla_full_layers) |_| {
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.kv_lora_rank * 2); // tree_latent
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * @max(config.qk_rope_head_dim, 2) * 2); // tree_rope
        }
    }
    if (num_kda_layers > 0) {
        const fused_cols: usize = 3 * @as(usize, kda_qkv_d) + config.kda_num_heads + 2 * eff_kda_lora_rank;
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.kda_num_heads * 2); // b_raw
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * eff_kda_lora_rank * 2); // f_mid
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * kda_qkv_d * 2); // f_raw
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * eff_kda_lora_rank * 2); // g_mid
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * kda_qkv_d * 4); // g_out
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.kda_num_heads * 4); // beta_out
        addAligned(&tree_scratch_bytes, @as(usize, max_m) * fused_cols * 2); // fused_qkvbfg_out
        for (0..num_kda_layers) |_| {
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * kda_qkv_d * 2); // tree_k
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * kda_qkv_d * 2); // tree_v
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * kda_qkv_d * 4); // tree_g
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.kda_num_heads * 4); // tree_beta
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * kda_qkv_d * 2); // tree_q_raw
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * kda_qkv_d * 2); // tree_k_raw
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * kda_qkv_d * 2); // tree_v_raw
        }
    }
    if (num_mla_dsa_layers > 0) {
        if (num_dsa_full_layers > 0) {
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.index_n_heads * config.index_head_dim * 2); // q_idx
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.index_head_dim * 2); // k_idx_raw
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.index_head_dim * 2); // k_idx
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.index_n_heads * 2); // idx_weights
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.index_head_dim * 2); // idx_gate
            tree_scratch_bytes += (try hybrid.G27DsaIndexBuffer.requiredBytes(.{
                .max_rows = max_m,
                .max_out_k = dsa_max_out_k,
                .max_candidates = dsa_max_cand,
            })) + 256;
        }
        for (0..num_mla_dsa_layers) |_| {
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.kv_lora_rank * 2); // tree_latent
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * @max(config.qk_rope_head_dim, 2) * 2); // tree_rope
        }
        for (0..num_dsa_full_layers) |_| {
            addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.index_head_dim * 2); // tree_idx_k
            if (config.index_kpool > 1) {
                addAligned(&tree_scratch_bytes, @as(usize, max_m) * config.index_head_dim * 2); // tree_idx_gate
            }
        }
    }
    tree_scratch_bytes += 4 * page.APPLE_PAGE_SIZE;

    // Region A (`wide_scratch_bytes`): wide-prefill (`512–1024`-token) rolling activation scratch + MoeWorkspace.
    var wide_scratch_bytes: usize = 0;
    if (wide_enabled) {
        if (has_qwen4_hc) {
            const wp_hc_alt_cap: usize = @min(w_cap, 15);
            addAligned(&wide_scratch_bytes, w_cap * 4 * h * 2); // wp_stream
            addAligned(&wide_scratch_bytes, wp_hc_alt_cap * 4 * h * 2); // wp_stream_alt (M9.15 ping-pong, m < 16)
            addAligned(&wide_scratch_bytes, w_cap * 4 * h * 2); // wp_normed
            addAligned(&wide_scratch_bytes, w_cap * qwen4_hc_lowrank * 2); // wp_lowrank_u
            addAligned(&wide_scratch_bytes, w_cap * 4 * h * 2); // wp_wmix
            addAligned(&wide_scratch_bytes, w_cap * 4 * 2); // wp_inj_raw
            addAligned(&wide_scratch_bytes, w_cap * 4 * 4); // wp_inj_f32
            addAligned(&wide_scratch_bytes, wp_hc_alt_cap * 4 * 4); // wp_inj_f32_alt (M9.15 ping-pong, m < 16)
        } else if (config.axes.residual_kind == .gated_4branch) {
            wide_scratch_bytes += try hybrid.GrStreamArena.requiredBytes(.{
                .max_tokens = wide_prefill_max_tokens,
                .hidden_dim = h,
            });
            addAligned(&wide_scratch_bytes, w_cap * 4 * 4);
            addAligned(&wide_scratch_bytes, w_cap * 4 * 4);
            addAligned(&wide_scratch_bytes, w_cap * 4 * 4);
        } else if (config.axes.residual_kind.usesMhcStreams()) {
            wide_scratch_bytes += try hybrid.MhcStreamArena.requiredBytes(.{
                .max_tokens = wide_prefill_max_tokens,
                .num_streams = config.mhc_num_streams,
                .hidden_size = h,
            });
            if (uses_mhc_s20) {
                addAligned(&wide_scratch_bytes, w_cap * 20 * 4); // wp_g27_mhc_coeffs
                if (uses_ds_mhc_handoff) {
                    addAligned(&wide_scratch_bytes, w_cap * config.mhc_num_streams * 4);
                    addAligned(&wide_scratch_bytes, w_cap * config.mhc_num_streams * 4);
                }
            }
        }
        if (has_qwen4_ple) {
            addAligned(&wide_scratch_bytes, w_cap * @max(max_qwen4_ple_in_dim, 1) * 2);
            addAligned(&wide_scratch_bytes, w_cap * 4 * h * 2);
            addAligned(&wide_scratch_bytes, w_cap * h * 2);
            addAligned(&wide_scratch_bytes, w_cap * 4 * h * 2);
            addAligned(&wide_scratch_bytes, w_cap * 4 * h * 2);
        }
        if (has_qsa_real_idx) {
            addAligned(&wide_scratch_bytes, w_cap * (max_qsa_idx_n_heads + 1) * max_qsa_idx_head_dim * 2);
            addAligned(&wide_scratch_bytes, w_cap * max_qsa_idx_n_heads * max_qsa_idx_head_dim * 2);
        }
        if (has_ds_engram) {
            addAligned(&wide_scratch_bytes, w_cap * @max(max_ds_engram_emb_dim, 1) * 2);
            addAligned(&wide_scratch_bytes, w_cap * @max(max_ds_engram_wkv_out, 1) * 2);
        }
        if (is_ds_v41_attn) {
            addAligned(&wide_scratch_bytes, w_cap * max_ds_q_lora * 2);
            addAligned(&wide_scratch_bytes, w_cap * max_ds_q_lora * 2);
            addAligned(&wide_scratch_bytes, w_cap * max_ds_q_full * 2);
            addAligned(&wide_scratch_bytes, w_cap * max_ds_kv_dim * 2);
            addAligned(&wide_scratch_bytes, w_cap * max_ds_kv_dim * 2);
            addAligned(&wide_scratch_bytes, w_cap * max_ds_kv_dim * 2);
            addAligned(&wide_scratch_bytes, w_cap * max_ds_comp_gate * 2);
            addAligned(&wide_scratch_bytes, w_cap * max_ds_kv_dim * 2);
            addAligned(&wide_scratch_bytes, w_cap * max_ds_idx_n_heads * max_ds_idx_head_dim * 2);
            addAligned(&wide_scratch_bytes, w_cap * max_ds_idx_head_dim * 2);
            addAligned(&wide_scratch_bytes, w_cap * max_ds_idx_n_heads * 2);
            addAligned(&wide_scratch_bytes, w_cap * ds_idx_topk_cap * 4);
            addAligned(&wide_scratch_bytes, w_cap * max_ds_comp_len * 4);
            const cand_blks: usize = (@as(usize, max_ds_comp_len) + @max(config.candidate_block_size, 1) - 1) / @max(config.candidate_block_size, 1);
            addAligned(&wide_scratch_bytes, w_cap * @max(cand_blks, 1));
            addAligned(&wide_scratch_bytes, w_cap * max_ds_attn_out * 2);
            addAligned(&wide_scratch_bytes, w_cap * max_ds_wo_mid * 2);
            addAligned(&wide_scratch_bytes, w_cap * @max(max_ds_wo_g_in, max_ds_wo_g_out) * 2);
            addAligned(&wide_scratch_bytes, w_cap * max_ds_wo_g_out * 2);
        }
        addAligned(&wide_scratch_bytes, w_cap * 4); // wp_token_ids
        addAligned(&wide_scratch_bytes, w_cap * @sizeOf(hybrid.Pos3D)); // wp_pos3d
        if (options.ple_paths.len > 0) {
            addAligned(&wide_scratch_bytes, @as(usize, config.num_hidden_layers) * w_cap * h * 2);
        }
        addAligned(&wide_scratch_bytes, w_cap * h * 2); // wp_x
        if (multi_loop) addAligned(&wide_scratch_bytes, w_cap * h * 2); // wp_x_init
        addAligned(&wide_scratch_bytes, w_cap * h * 2); // wp_x_norm
        addAligned(&wide_scratch_bytes, w_cap * max_q_dim * 2); // wp_q
        addAligned(&wide_scratch_bytes, w_cap * max_kv_dim * 2); // wp_k
        addAligned(&wide_scratch_bytes, w_cap * max_kv_dim * 2); // wp_v
        if (num_gdn_layers > 0) {
            addAligned(&wide_scratch_bytes, w_cap * max_q_dim * 2); // wp_q_conv
            addAligned(&wide_scratch_bytes, w_cap * max_kv_dim * 2); // wp_k_conv
            addAligned(&wide_scratch_bytes, w_cap * max_kv_dim * 2); // wp_v_conv
            addAligned(&wide_scratch_bytes, w_cap * max_attn_out * 2); // wp_gdn_z
            addAligned(&wide_scratch_bytes, w_cap * @max(@as(u32, 1), config.linear_num_value_heads) * 4); // wp_gdn_g
            addAligned(&wide_scratch_bytes, w_cap * @max(@as(u32, 1), config.linear_num_value_heads) * 4); // wp_gdn_beta
            if (multi_loop) {
                const qk_d = config.gdnQkDim();
                const v_d = config.gdnVDim();
                for (0..num_gdn_layers) |_| {
                    addAligned(&wide_scratch_bytes, w_cap * qk_d * 2); // wp_k
                    addAligned(&wide_scratch_bytes, w_cap * v_d * 2); // wp_v
                    addAligned(&wide_scratch_bytes, w_cap * config.linear_num_value_heads * 4); // wp_g
                    addAligned(&wide_scratch_bytes, w_cap * config.linear_num_value_heads * 4); // wp_beta
                    addAligned(&wide_scratch_bytes, w_cap * qk_d * 2); // wp_q_raw
                }
            }
        } else if (num_kda_layers > 0) {
            addAligned(&wide_scratch_bytes, w_cap * max_q_dim * 2); // wp_q_conv
            addAligned(&wide_scratch_bytes, w_cap * max_kv_dim * 2); // wp_k_conv
            addAligned(&wide_scratch_bytes, w_cap * max_kv_dim * 2); // wp_v_conv
            addAligned(&wide_scratch_bytes, w_cap * max_attn_out * 2); // wp_gdn_z
        } else if (config.attn_output_gate or has_qsa_gate) {
            addAligned(&wide_scratch_bytes, w_cap * max_attn_out * 2); // wp_gdn_z (q_gate_proj)
        }
        if (num_kda_layers > 0) {
            const fused_cols: usize = 3 * @as(usize, kda_qkv_d) + config.kda_num_heads + 2 * eff_kda_lora_rank;
            addAligned(&wide_scratch_bytes, w_cap * config.kda_num_heads * 2); // b_raw
            addAligned(&wide_scratch_bytes, w_cap * eff_kda_lora_rank * 2); // f_mid
            addAligned(&wide_scratch_bytes, w_cap * kda_qkv_d * 2); // f_raw
            addAligned(&wide_scratch_bytes, w_cap * eff_kda_lora_rank * 2); // g_mid
            addAligned(&wide_scratch_bytes, w_cap * kda_qkv_d * 4); // g_out
            addAligned(&wide_scratch_bytes, w_cap * config.kda_num_heads * 4); // beta_out
            addAligned(&wide_scratch_bytes, w_cap * fused_cols * 2); // fused_qkvbfg_out
        }
        addAligned(&wide_scratch_bytes, w_cap * max_attn_out * 2); // wp_attn_out
        addAligned(&wide_scratch_bytes, w_cap * h * 2); // wp_proj_out
        if (has_dense_ffn) {
            addAligned(&wide_scratch_bytes, w_cap * max_inter * 2); // wp_dense_gate
            addAligned(&wide_scratch_bytes, w_cap * max_inter * 2); // wp_dense_up
            addAligned(&wide_scratch_bytes, w_cap * max_inter * 2); // wp_dense_act
        }
        if (has_moe_ffn) {
            addAligned(&wide_scratch_bytes, (try moe.MoeWorkspace.requiredBytes(wp_moe_ws_spec)) + 4096);
        }
        if (num_swa_layers > 0 and multi_loop) {
            for (0..num_swa_layers) |_| {
                addAligned(&wide_scratch_bytes, w_cap * swa_k_d * 2);
                addAligned(&wide_scratch_bytes, w_cap * swa_v_d * 2);
            }
        }
        if (num_qsa_layers > 0) {
            for (0..num_qsa_layers) |_| {
                wide_scratch_bytes += (try hybrid.QsaIndexBuffer.requiredBytes(.{
                    .max_nodes = wide_prefill_max_tokens,
                    .num_kv_heads = config.num_key_value_heads,
                    .top_k_blocks = qsa_top_k_blocks_alloc,
                })) + 128;
                if (qsa_ring_mode == .sliding_window_128 and multi_loop) {
                    addAligned(&wide_scratch_bytes, w_cap * config.kvDim() * 2);
                    addAligned(&wide_scratch_bytes, w_cap * config.kvDim() * 2);
                }
            }
        }
        if (any_mla) {
            addAligned(&wide_scratch_bytes, w_cap * config.q_lora_rank * 2);
            addAligned(&wide_scratch_bytes, w_cap * config.q_lora_rank * 2);
            addAligned(&wide_scratch_bytes, w_cap * config.mlaQDim() * 2);
            addAligned(&wide_scratch_bytes, w_cap * config.num_attention_heads * config.kv_lora_rank * 2);
            addAligned(&wide_scratch_bytes, w_cap * config.num_attention_heads * @max(config.qk_rope_head_dim, 2) * 2);
            addAligned(&wide_scratch_bytes, w_cap * config.mlaKvADim() * 2);
            addAligned(&wide_scratch_bytes, w_cap * config.kv_lora_rank * 2);
            addAligned(&wide_scratch_bytes, w_cap * config.kv_lora_rank * 2);
            addAligned(&wide_scratch_bytes, w_cap * @max(config.qk_rope_head_dim, 2) * 2);
            addAligned(&wide_scratch_bytes, w_cap * @max(config.qk_rope_head_dim, 2) * 2);
            addAligned(&wide_scratch_bytes, w_cap * mla_head_in_dim * 2);
            addAligned(&wide_scratch_bytes, w_cap * mla_head_out_dim * 2);
            addAligned(&wide_scratch_bytes, w_cap * config.num_attention_heads * config.kv_lora_rank * 2);
            addAligned(&wide_scratch_bytes, w_cap * eff_mla_gate_dim * 2);
        }
        if (num_legacy_mla_layers > 0) {
            for (0..num_mla_index_layers) |_| {
                wide_scratch_bytes += (try hybrid.Csa2IndexBuffer.requiredBytes(.{
                    .max_nodes = wide_prefill_max_tokens,
                    .top_k_blocks = config.csa2_top_k_blocks,
                })) + page.APPLE_PAGE_SIZE;
            }
        }
        if (num_dsa_full_layers > 0) {
            addAligned(&wide_scratch_bytes, w_cap * config.index_n_heads * config.index_head_dim * 2);
            addAligned(&wide_scratch_bytes, w_cap * config.index_head_dim * 2);
            addAligned(&wide_scratch_bytes, w_cap * config.index_head_dim * 2);
            addAligned(&wide_scratch_bytes, w_cap * config.index_n_heads * 2);
            addAligned(&wide_scratch_bytes, w_cap * config.index_head_dim * 2);
            wide_scratch_bytes += (try hybrid.G27DsaIndexBuffer.requiredBytes(.{
                .max_rows = wide_prefill_max_tokens,
                .max_out_k = dsa_max_out_k,
                .max_candidates = dsa_max_cand,
            })) + 256;
        }
        wide_scratch_bytes += 4 * page.APPLE_PAGE_SIZE;
    }

    // Persistent / non-aliased scratch bytes (GDN states, Conv1D states, KV tile tables,
    // QSA block_keys, MLA FP4 KV / SWA / CSA2 summaries / absorbed projections, Mega-mHC coeffs,
    // R5 retired pool, logits, out_token_ids, accepted taps, expert tables).
    var persist_bytes: usize = 0;
    const mla_kv_max_toks: u32 = if (options.continuous_batch_only) @min(options.max_seq_len, 64) else options.max_seq_len;
    const mla_kv_spec: hybrid.MlaFp4KvSpec = .{
        .num_kv_layers = @max(@as(u32, 1), num_mla_full_layers),
        .max_tokens = mla_kv_max_toks,
        .kv_lora_rank = if (num_mla_layers > 0) config.kv_lora_rank else 32,
        .qk_rope_dim = if (num_mla_layers > 0) config.qk_rope_head_dim else 0,
        .rope_tail_format = config.fp4_rope_tail_format,
    };
    const mla_sum_spec: hybrid.Csa2SummarySpec = .{
        .num_kv_layers = @max(@as(u32, 1), num_mla_full_layers),
        .max_tokens = mla_kv_max_toks,
        .index_dim = if (num_mla_layers > 0) config.kv_lora_rank else 32,
        .block_tokens = config.csa2_block_tokens,
    };
    const mla_swa_spec: hybrid.MlaSwaRingSpec = .{
        .num_kv_layers = @max(@as(u32, 1), num_mla_full_layers),
        .swa_window = @max(@as(u32, 1), config.swa_window),
        .kv_lora_rank = if (num_mla_layers > 0) config.kv_lora_rank else 32,
        .qk_rope_dim = if (num_mla_layers > 0) config.qk_rope_head_dim else 0,
    };
    if (num_legacy_mla_layers > 0) {
        persist_bytes += try hybrid.MlaFp4KvArena.requiredBytes(mla_kv_spec);
        persist_bytes += try hybrid.Csa2SummaryArena.requiredBytes(mla_sum_spec);
        if (config.swa_window > 0) {
            persist_bytes += try hybrid.MlaSwaRingArena.requiredBytes(mla_swa_spec);
        }
        addAligned(&persist_bytes, @as(usize, max_m) * config.kv_lora_rank * 2); // mla_commit_latent
        addAligned(&persist_bytes, @as(usize, max_m) * @max(config.qk_rope_head_dim, 2) * 2); // mla_commit_rope
        // Startup-dequantized per-head `W_UK^T` (`[kv_lora_rank, d_nope]` f16) and `W_UV` (`[d_v, kv_lora_rank]` f16).
        const per_head_uk = @as(usize, config.kv_lora_rank) * config.qk_nope_head_dim * 2;
        const per_head_uv = @as(usize, config.v_head_dim) * config.kv_lora_rank * 2;
        for (0..num_legacy_mla_layers) |_| {
            for (0..config.num_attention_heads) |_| {
                addAligned(&persist_bytes, per_head_uk);
                addAligned(&persist_bytes, per_head_uv);
            }
        }
    }
    if (has_qwen4_ple) {
        for (0..num_qwen4_ple_layers) |_| {
            addAligned(&persist_bytes, @as(usize, @max(max_qwen4_ple_state_len, 1)) * 4 * h * 2); // ple conv_state
        }
    }
    if (has_qsa_real_idx) {
        const max_idx_blks: usize = (@as(usize, options.max_seq_len) + max_qsa_idx_ratio - 1) / max_qsa_idx_ratio;
        for (0..num_qsa_real_idx_layers) |_| {
            addAligned(&persist_bytes, @as(usize, options.max_seq_len) * max_qsa_idx_head_dim * 2); // idx_raw_k_cache
            addAligned(&persist_bytes, @max(max_idx_blks, 1) * max_qsa_idx_head_dim * 2); // idx_pooled_k_cache
        }
    }
    if (is_ds_v41_attn) {
        persist_bytes += ds_persist_extra_bytes;
    }
    const g27_mla_kv_spec: hybrid.G27MlaKvSpec = .{
        .num_layers = @max(@as(u32, 1), num_mla_dsa_layers),
        .max_seq_len = options.max_seq_len,
        .kv_lora_rank = if (num_mla_dsa_layers > 0) config.kv_lora_rank else 32,
        .qk_rope_head_dim = if (num_mla_dsa_layers > 0) config.qk_rope_head_dim else 0,
    };
    const g27_dsa_idx_kv_spec: hybrid.G27DsaIdxKvSpec = .{
        .num_full_layers = @max(@as(u32, 1), num_dsa_full_layers),
        .max_seq_len = options.max_seq_len,
        .index_head_dim = if (num_dsa_full_layers > 0) config.index_head_dim else 32,
        .kpool = @max(@as(u32, 1), config.index_kpool),
    };
    if (num_mla_dsa_layers > 0) {
        persist_bytes += try hybrid.G27MlaKvArena.requiredBytes(g27_mla_kv_spec);
        if (num_dsa_full_layers > 0) {
            persist_bytes += try hybrid.G27DsaIdxKvArena.requiredBytes(g27_dsa_idx_kv_spec);
        }
        const per_head_uk = @as(usize, config.kv_lora_rank) * config.qk_nope_head_dim * 2;
        const per_head_uv = @as(usize, config.v_head_dim) * config.kv_lora_rank * 2;
        for (0..num_mla_dsa_layers) |_| {
            for (0..config.num_attention_heads) |_| {
                addAligned(&persist_bytes, per_head_uk);
                addAligned(&persist_bytes, per_head_uv);
            }
        }
    }
    if (config.axes.residual_kind.usesMhcStreams()) {
        const s_cnt: usize = config.mhc_num_streams;
        addAligned(&persist_bytes, s_cnt * 4); // mhc_uniform_pre
        if (!uses_mhc_s20 and config.axes.residual_kind == .mhc_single_pass) {
            for (0..config.num_hidden_layers) |_| {
                addAligned(&persist_bytes, s_cnt * 4); // h_pre
                addAligned(&persist_bytes, s_cnt * 4); // h_post
                addAligned(&persist_bytes, s_cnt * s_cnt * 4); // h_res
            }
        } else {
            for (0..config.num_hidden_layers) |_| {
                addAligned(&persist_bytes, 24 * 4); // hc_attn_base f32
                addAligned(&persist_bytes, 3 * 4); // hc_attn_scale f32
                addAligned(&persist_bytes, 24 * 4); // hc_ffn_base f32
                addAligned(&persist_bytes, 3 * 4); // hc_ffn_scale f32
            }
        }
    }
    if (num_kda_layers > 0) {
        persist_bytes += try hybrid.GdnStateArena.requiredBytes(.{
            .num_gdn_layers = num_kda_layers,
            .num_v_heads = config.kda_num_heads,
            .head_k_dim = config.kda_head_dim,
            .head_v_dim = config.kda_head_dim,
        });
        const conv_d = 3 * kda_qkv_d;
        const conv_hist = if (config.linear_conv_kernel_dim > 1) config.linear_conv_kernel_dim - 1 else 1;
        for (0..num_kda_layers) |_| {
            addAligned(&persist_bytes, @as(usize, conv_hist) * conv_d * 2); // conv_state
            addAligned(&persist_bytes, @as(usize, conv_hist) * conv_d * 2); // conv_state_tmp
        }
    }
    if (num_gdn_layers > 0) {
        persist_bytes += try hybrid.GdnStateArena.requiredBytes(.{
            .num_gdn_layers = num_gdn_layers,
            .num_v_heads = config.linear_num_value_heads,
            .head_k_dim = config.linear_key_head_dim,
            .head_v_dim = config.linear_value_head_dim,
        });
        const qk_d = config.gdnQkDim();
        const v_d = config.gdnVDim();
        const conv_d = 2 * qk_d + v_d;
        const conv_hist = if (config.linear_conv_kernel_dim > 1) config.linear_conv_kernel_dim - 1 else 1;
        for (0..num_gdn_layers) |_| {
            addAligned(&persist_bytes, @as(usize, conv_hist) * conv_d * 2); // conv_state
            addAligned(&persist_bytes, @as(usize, conv_hist) * conv_d * 2); // conv_state_tmp
        }
    }
    if (use_retired_q8) {
        persist_bytes += try attention.RetiredKvQ8Pool.requiredArenaBytes(retired_pool_spec);
    }
    if (num_qsa_layers > 0) {
        for (0..num_qsa_layers) |_| {
            persist_bytes += try hybrid.HybridKvRing.tableRequiredBytes(qsa_num_tiles) + 64;
            if (qsa_supports_retire and use_retired_q8) {
                addAligned(&persist_bytes, @as(usize, qsa_full_chunks) * @sizeOf(attention.KvTilePair));
                addAligned(&persist_bytes, @as(usize, max_retired_per_layer) * @sizeOf(u32));
            }
            addAligned(&persist_bytes, @as(usize, config.num_key_value_heads) * qsa_max_blocks * config.head_dim * 2); // block_keys
        }
    }
    if (num_gqa_layers > 0) {
        for (0..num_gqa_layers) |_| {
            addAligned(&persist_bytes, @as(usize, gqa_num_tiles) * @sizeOf(attention.KvTilePair));
            if (use_retired_q8) {
                addAligned(&persist_bytes, @as(usize, max_retired_per_layer) * @sizeOf(u32));
            }
        }
    }
    if (num_swa_layers > 0) {
        for (0..num_swa_layers) |_| {
            persist_bytes += try hybrid.HybridKvRing.tableRequiredBytes(swa_num_tiles) + 64;
        }
    }
    if (dflare_tap_count > 0) {
        addAligned(&persist_bytes, @as(usize, dflare_tap_count) * max_m * h * 2); // dflare_taps_gpu
        if (dflare_ctx_hist_cap > 0) {
            addAligned(&persist_bytes, @as(usize, dflare_ctx_hist_cap) * dflare_tap_count * h * 2); // dflare_ctx_hist
        }
    }
    addAligned(&persist_bytes, logits_cap * 4); // out_token_ids
    addAligned(&persist_bytes, logits_cap * config.vocab_size * 2); // logits
    addAligned(&persist_bytes, @as(usize, max_m) * moe.MAX_TOP_K * @sizeOf(moe.TopKCandidate)); // topk
    addAligned(&persist_bytes, feat_cap * h * 2); // accepted_top
    if (has_qwen4_hc and options.enable_feature_taps) {
        addAligned(&persist_bytes, feat_cap * 4 * h * 2); // accepted_top_hc (pre-hc_mixer 4-stream [feat_cap, 4*H])
    }
    addAligned(&persist_bytes, feat_cap * 3 * h * 2); // accepted_aux
    addAligned(&persist_bytes, @as(usize, config.num_hidden_layers) * 64); // per-layer sched headers
    if (options.enable_router_trace) {
        addAligned(&persist_bytes, @as(usize, config.num_hidden_layers) * 64); // per-layer router-trace top-k slots
    }
    if (options.enable_hidden_capture or options.xlp_path != null) {
        addAligned(&persist_bytes, @as(usize, config.num_hidden_layers) * @as(usize, h) * @sizeOf(f16)); // per-layer router-input capture slots
    }
    if (has_moe_ffn) {
        var sg_name_buf: [96]u8 = undefined;
        for (0..config.num_hidden_layers) |l_idx| {
            if (config.layerFfnKind(l_idx) != .moe_swiglu) continue;
            addAligned(&persist_bytes, @as(usize, config.num_experts) * @sizeOf(moe.ExpertWeights));
            addAligned(&persist_bytes, @as(usize, config.num_experts)); // hetero expert_dtypes
            const sg_q_nm = std.fmt.bufPrint(&sg_name_buf, "layers.{d}.mlp.shared_expert_gate", .{l_idx}) catch unreachable;
            if (source.find(sg_q_nm) != null) {
                addAligned(&persist_bytes, @as(usize, h) * @sizeOf(f16));
            }
        }
    }

    const phase_a_bytes: usize = @max(wide_scratch_bytes, vis_scratch_bytes);
    const aliased_block_bytes: usize = if (use_aliased_scratch)
        @max(try page.alignUp(phase_a_bytes), try page.alignUp(tree_scratch_bytes))
    else
        (if (wide_enabled) try page.alignUp(wide_scratch_bytes) else 0) +
            (if (vis_scratch_bytes > 0) try page.alignUp(vis_scratch_bytes) else 0) +
            try page.alignUp(tree_scratch_bytes);

    const gdn_conv_hist: u32 = if (config.linear_conv_kernel_dim > 1) config.linear_conv_kernel_dim - 1 else 1;
    const gdn_conv_dim: u32 = if (num_gdn_layers > 0) (2 * config.gdnQkDim() + config.gdnVDim()) else 0;
    const gdn_conv_f16_per_layer: u32 = if (num_gdn_layers > 0) (gdn_conv_hist * gdn_conv_dim) else 0;
    const gdn_conv_layer_stride_bytes: usize = if (num_gdn_layers > 0)
        amf.align64(@as(usize, gdn_conv_f16_per_layer) * @sizeOf(f16))
    else
        0;
    const kda_conv_hist: u32 = if (config.linear_conv_kernel_dim > 1) config.linear_conv_kernel_dim - 1 else 1;
    const kda_conv_dim: u32 = if (num_kda_layers > 0) (3 * kda_qkv_d) else 0;
    const kda_conv_f16_per_layer: u32 = if (num_kda_layers > 0) (kda_conv_hist * kda_conv_dim) else 0;
    const kda_conv_layer_stride_bytes: usize = if (num_kda_layers > 0)
        amf.align64(@as(usize, kda_conv_f16_per_layer) * @sizeOf(f16))
    else
        0;
    const qwen4_ple_snap_slot_bytes: usize = if (has_qwen4_ple)
        @as(usize, num_qwen4_ple_layers) * amf.align64(@as(usize, @max(max_qwen4_ple_state_len, 1)) * 4 * h * @sizeOf(f16))
    else
        0;

    // M9.23 (`R11`, ADR-0033): size up to `SERIAL_PREFIX_MAX_SNAPSHOTS` (2) lightweight
    // boundary state snapshot slots clamped to wired headroom (`0` extra full-attention
    // KV tile RAM; skips gracefully when wired budget or live RAM is tight).
    const serial_snap_supported: bool = (options.max_seq_len > 0) and
        (config.m82_family == .none) and
        !config.isCausalEncDec() and
        !is_ds_v41_attn and
        (num_legacy_mla_layers == 0);
    var serial_snap_slots: u8 = 0;
    var serial_snap_extra_bytes: usize = 0;
    if (serial_snap_supported) {
        var cand: u8 = @intCast(GraphModel.SERIAL_PREFIX_MAX_SNAPSHOTS);
        while (cand > 0) : (cand -= 1) {
            var extra: usize = 0;
            if (num_gdn_layers > 0) {
                extra += try hybrid.GdnSnapshotPool.requiredArenaBytes(.{
                    .state = .{
                        .num_gdn_layers = num_gdn_layers,
                        .num_v_heads = config.linear_num_value_heads,
                        .head_k_dim = config.linear_key_head_dim,
                        .head_v_dim = config.linear_value_head_dim,
                    },
                    .conv_f16_per_layer = gdn_conv_f16_per_layer,
                    .max_snapshots = cand,
                });
            }
            if (num_kda_layers > 0) {
                extra += try hybrid.GdnSnapshotPool.requiredArenaBytes(.{
                    .state = .{
                        .num_gdn_layers = num_kda_layers,
                        .num_v_heads = config.kda_num_heads,
                        .head_k_dim = config.kda_head_dim,
                        .head_v_dim = config.kda_head_dim,
                    },
                    .conv_f16_per_layer = kda_conv_f16_per_layer,
                    .max_snapshots = cand,
                });
            }
            if (has_qwen4_ple and qwen4_ple_snap_slot_bytes > 0) {
                extra += try page.alignUp(qwen4_ple_snap_slot_bytes * @as(usize, cand));
            }
            const cand_scratch = try page.alignUp(aliased_block_bytes + persist_bytes + extra + 32 * page.APPLE_PAGE_SIZE);
            const cand_new: u64 = cand_scratch + vis_sidecar_bytes;
            const plan_bytes: u64 = if (wired_budget.enforce_process_ledger)
                cand_new
            else
                total_wired_bytes + cand_new;
            const budget_ok = if (wired_budget.checkPlan(plan_bytes)) |_| true else |_| false;
            const live_budget: u64 = live_reclaimable_bytes -| options.live_safety_margin_bytes;
            const live_ok = (!options.strict_live_ram and options.live_reclaimable_override == null) or
                (extra == 0) or
                (total_wired_bytes + cand_new + optional_cold_bytes + optional_ple_bytes <= live_budget);
            if (budget_ok and live_ok) {
                serial_snap_slots = cand;
                serial_snap_extra_bytes = extra;
                break;
            }
        }
    }

    // Generous page margin for sub-arena page rounding.
    const scratch_bytes = try page.alignUp(aliased_block_bytes + persist_bytes + serial_snap_extra_bytes + 32 * page.APPLE_PAGE_SIZE);
    // Update live admission with exact required wired footprint (enforcing `--strict-live-ram` before mlock).
    const scratch_new_bytes: u64 = scratch_bytes + vis_sidecar_bytes;
    if (wired_budget.enforce_process_ledger) {
        live_admission = try wired_budget.planWithLiveRam(
            scratch_new_bytes,
            optional_cold_bytes + optional_ple_bytes,
            live_reclaimable_bytes -| total_wired_bytes,
            .{
                .live_safety_margin_bytes = options.live_safety_margin_bytes,
                .strict_live_ram = options.strict_live_ram,
            },
        );
        live_admission.required_wired_bytes += total_wired_bytes;
        live_admission.live_reclaimable_bytes = live_reclaimable_bytes;
        live_admission.live_budget_bytes = live_reclaimable_bytes -| options.live_safety_margin_bytes;
        try wired_budget.checkPlan(scratch_new_bytes);
    } else {
        live_admission = try wired_budget.planWithLiveRam(
            total_wired_bytes + scratch_new_bytes,
            optional_cold_bytes + optional_ple_bytes,
            live_reclaimable_bytes,
            .{
                .live_safety_margin_bytes = options.live_safety_margin_bytes,
                .strict_live_ram = options.strict_live_ram,
            },
        );
        try wired_budget.checkPlan(total_wired_bytes + scratch_new_bytes);
    }

    var scratch_arena = try arena_mod.WiredArena.init(scratch_bytes, wired_budget);
    errdefer scratch_arena.deinit();
    const scratch_buf = try metal.Buffer.wrap(device, scratch_arena.bytes());
    errdefer scratch_buf.close();
    try compute.makeResident(&.{scratch_buf});
    total_wired_bytes += scratch_bytes;

    // M8.1 (`G23`/`G24`/`W24`): compile `QuantFormatPipelines`, optional staging
    // buffers, and auto-load embedded `__meta.chat_template_json` once at startup.
    var qf_specs_buf: [quant_formats.ALL_FORMAT_SPECS.len]quant_formats.FormatSpec = undefined;
    var qf_specs_len: usize = 0;
    var need_qf_moe: bool = false;
    var max_qf_tile_elems: u64 = 0;
    for (entries) |*e| {
        if (amf.isMetaEntry(e)) continue;
        const e_layout = try e.tensorLayout();
        if (e_layout != .row_major) continue;
        const e_dt = try e.dataType();
        const is_sh_exp = std.mem.indexOf(u8, e.nameSlice(), "shared_expert") != null;
        if (!dequant.usesQuantFormats(e_dt, e.group_size) and !is_sh_exp) continue;
        const qf_dt = quant_formats.DType.fromAmf(e_dt) orelse continue;
        const spec = quant_formats.FormatSpec.normalized(qf_dt, e.group_size);
        var exists = false;
        for (qf_specs_buf[0..qf_specs_len]) |s| {
            if (s.dtype == spec.dtype and s.group_size == spec.group_size) {
                exists = true;
                break;
            }
        }
        if (!exists and qf_specs_len < qf_specs_buf.len) {
            qf_specs_buf[qf_specs_len] = spec;
            qf_specs_len += 1;
        }
        const e_kind = try e.tensorKind();
        if (e_kind == .hot_expert or e_kind == .cold_expert or e_kind == .shared_expert) {
            need_qf_moe = true;
        } else if (e.rank == 2 and e_kind != .embedding) {
            const elems = @as(u64, e.shape[0]) * @as(u64, e.shape[1]);
            if (elems <= 16 * 1024 * 1024) max_qf_tile_elems = @max(max_qf_tile_elems, elems);
        }
    }

    var qf_pipes: ?quant_formats.QuantFormatPipelines = null;
    errdefer if (qf_pipes) |*qfp| qfp.close();
    if (qf_specs_len > 0 or options.act_quant_policy.isEnabled()) {
        qf_pipes = try quant_formats.QuantFormatPipelines.initWithOptions(device, library, .{
            .specs = qf_specs_buf[0..qf_specs_len],
            .include_moe = need_qf_moe,
            .include_act_quant = options.act_quant_policy.isEnabled(),
        });
        try qf_pipes.?.makeResident(compute);
    }

    var qf_tile_region: ?page.WiredRegion = null;
    errdefer if (qf_tile_region) |tr| tr.deinit();
    var qf_tile_buf: ?metal.Buffer = null;
    errdefer if (qf_tile_buf) |tb| tb.close();
    var qf_tile_bytes: u64 = 0;
    if (qf_specs_len > 0 and wide_prefill_max_tokens > 0 and max_qf_tile_elems > 0) {
        const want_tile = @min(max_qf_tile_elems * @sizeOf(f16), 32 * 1024 * 1024);
        const tr = try page.WiredRegion.init(@intCast(want_tile));
        qf_tile_region = tr;
        qf_tile_buf = try metal.Buffer.wrap(device, tr.bytes);
        try compute.makeResident(&.{qf_tile_buf.?});
        qf_tile_bytes = tr.bytes.len;
    }

    var act_quant_region: ?page.WiredRegion = null;
    errdefer if (act_quant_region) |ar| ar.deinit();
    var act_quant_buf: ?metal.Buffer = null;
    errdefer if (act_quant_buf) |ab| ab.close();
    var act_quant_bytes: u64 = 0;
    if (options.act_quant_policy.isEnabled()) {
        const max_rows: u64 = @max(@as(u64, max_m), @as(u64, wide_prefill_max_tokens));
        const max_act_k: u64 = @max(
            @as(u64, h),
            @max(@as(u64, max_q_dim), @max(@as(u64, config.intermediate_size), @as(u64, config.moe_intermediate_size))),
        );
        const max_moe_rows: u64 = if (config.num_experts > 0) max_rows * config.num_experts_per_tok else max_rows;
        const need_act = @max(max_rows * max_act_k, max_moe_rows * config.moe_intermediate_size) * @sizeOf(f16);
        if (need_act > 0) {
            const ar = try page.WiredRegion.init(@intCast(need_act));
            act_quant_region = ar;
            act_quant_buf = try metal.Buffer.wrap(device, ar.bytes);
            try compute.makeResident(&.{act_quant_buf.?});
            act_quant_bytes = ar.bytes.len;
        }
    }

    var embed_dequant_f32: ?[]f32 = null;
    errdefer if (embed_dequant_f32) |ed| allocator.free(ed);
    if (dequant.usesQuantFormats(embed.effectiveAmfDType(), embed.group_size)) {
        embed_dequant_f32 = try allocator.alloc(f32, h);
    }

    var loaded_chat_template: ?chat_template_mod.ChatTemplate = null;
    switch (source) {
        .file => |f| {
            const resolved_ct_opt: ?amf.ResolvedMetadata = amf.resolveChatTemplateJsonAlloc(
                allocator,
                f.file,
                f.path,
                options.chat_template_json_path,
            ) catch |err| switch (err) {
                error.MetadataNotFound, error.OpenFailed => null,
                else => null,
            };
            if (resolved_ct_opt) |resolved_ct_val| {
                var rct = resolved_ct_val;
                defer rct.deinit(allocator);
                loaded_chat_template = chat_template_mod.ChatTemplate.detectFromConfigJson(rct.bytes) catch null;
            }
        },
        .bytes => |b| {
            const embedded_opt = (b.parsed.extractMetadataFromBytes(b.raw, amf.META_CHAT_TEMPLATE_JSON) catch null) orelse
                (b.parsed.extractMetadataFromBytes(b.raw, amf.LEGACY_CHAT_TEMPLATE_METADATA_NAME) catch null);
            if (embedded_opt) |ct_bytes| {
                loaded_chat_template = chat_template_mod.ChatTemplate.detectFromConfigJson(ct_bytes) catch null;
            }
        },
    }

    // G16 + G17 (`P2`, ADR-0020, ADR-0021): startup `.metallib` numerical canary over
    // the resident `scratch_buf` BEFORE carving any sub-arena, atomically demoting
    // `nax -> simdgroup_apple9` on canary failure unless `strict_nax`.
    var canary_result: ?dequant.CanaryResult = null;
    if (options.startup_canary) {
        const comb = try attn_pipes.runCombinedStartupCanaryInBufferMut(&dequant_pipes, &compute, scratch_buf, scratch_arena.bytes());
        canary_result = comb.dequant;
        @memset(scratch_arena.bytes()[0..page.APPLE_PAGE_SIZE], 0);
    }

    // P0-B2 + G22 (`R9`, ADR-0020, ADR-0023): Allocate aliased wide-prefill & ViT / verifyTree pair FIRST
    // (at offset 0 of `scratch_arena`) so `arena_a.offsetOf(p) == arena_b.offsetOf(p) ==
    // scratch_arena.offsetOf(p)` for `GrStreamArena`, `QsaIndexBuffer`, `MoeWorkspace`,
    // `VisionTowerScratch`, and all Metal buffer bindings while keeping `lm_head` 100% wired!
    var aliased_scratch_saved_bytes: usize = 0;
    var vis_aliased_saved_bytes: usize = 0;
    var aliased_pair: ?arena_mod.AliasedScratchPair = null;
    if (use_aliased_scratch) {
        const pair = try scratch_arena.allocAliasedPair(phase_a_bytes, tree_scratch_bytes);
        std.debug.assert(scratch_arena.offsetOf(pair.backing.ptr) == 0);
        aliased_scratch_saved_bytes = pair.saved_bytes;
        if (vis_scratch_bytes > 0) {
            const aligned_vis = try page.alignUp(vis_scratch_bytes);
            const other_bytes = @max(
                if (wide_enabled) try page.alignUp(wide_scratch_bytes) else 0,
                try page.alignUp(tree_scratch_bytes),
            );
            vis_aliased_saved_bytes = @min(aligned_vis, other_bytes);
        }
        aliased_pair = pair;
    }
    const wp_arena: *arena_mod.WiredArena = if (aliased_pair != null) &aliased_pair.?.arena_a else &scratch_arena;
    const tr_arena: *arena_mod.WiredArena = if (aliased_pair != null) &aliased_pair.?.arena_b else &scratch_arena;
    var vis_sub_arena_opt: ?arena_mod.WiredArena = if (vis_scratch_bytes > 0) blk: {
        if (aliased_pair) |pair| {
            // Capture offset-0 `arena_a` copy BEFORE `wp_arena` bumps so ViT scratch and
            // wide prefill / verifyTree scratch physically share the same wired pages (`0 B` extra decode RAM).
            break :blk pair.arena_a;
        } else {
            const vis_pages = try scratch_arena.allocPages(vis_scratch_bytes);
            break :blk arena_mod.WiredArena.initFromAlignedSlice(vis_pages);
        }
    } else null;

    // --- Carve Region A: wide-prefill scratch (`wp_arena`) ---
    var wp_token_ids_host: []u32 = &.{};
    var wp_pos3d_host: []hybrid.Pos3D = &.{};
    var wp_ple_f16_host: []f16 = &.{};
    var wp_token_ids_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_pos3d_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_ple_f16_base_off: u64 = 0;
    var wp_gr_arena: ?hybrid.GrStreamArena = null;
    var wp_gr_g_read_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_gr_g_write_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_gr_decay_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_x_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_x_init_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_x_norm_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_q_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_k_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_v_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_q_conv_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_k_conv_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_v_conv_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_gdn_z_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_gdn_g_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_gdn_beta_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_attn_out_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_proj_out_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_dense_gate_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_dense_up_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_dense_act_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_moe_ws: ?moe.MoeWorkspace = null;
    var wp_mhc_arena: ?hybrid.MhcStreamArena = null;
    var wp_mla_scratch: MlaScratchBindings = .{};
    var wp_x_host: []f16 = &.{};
    var wp_x_norm_host: []f16 = &.{};
    var wp_proj_out_host: []f16 = &.{};
    var wp_g27_mhc_coeffs_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_g27_kda_scratch: G27KdaScratchBindings = .{};
    var wp_g27_dsa_scratch: G27DsaScratchBindings = .{};
    var wp_g27_dsa_idx_buf: ?hybrid.G27DsaIndexBuffer = null;
    var wp_qwen4_hc_scratch: Qwen4HcScratchBindings = .{};
    var wp_qwen4_ple_scratch: Qwen4PleScratchBindings = .{};
    var wp_qsa_idx_qk_raw_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_qsa_idx_q_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_ds_mhc_pre_mix_a: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_ds_mhc_pre_mix_b: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_ds_engram_emb_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_ds_engram_emb_host: []f16 = &.{};
    var wp_ds_engram_wkv_out_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_ds_attn_scratch: DsV41AttnScratchBindings = .{};
    if (wide_enabled) {
        if (has_qwen4_hc) {
            const wp_hc_alt_cap: usize = @min(w_cap, 15);
            const ws_raw = try wp_arena.allocAligned(w_cap * 4 * h * 2, 64);
            const wsa_raw = try wp_arena.allocAligned(wp_hc_alt_cap * 4 * h * 2, 64);
            const wn_raw = try wp_arena.allocAligned(w_cap * 4 * h * 2, 64);
            const wu_raw = try wp_arena.allocAligned(w_cap * qwen4_hc_lowrank * 2, 64);
            const wm_raw = try wp_arena.allocAligned(w_cap * 4 * h * 2, 64);
            const wir_raw = try wp_arena.allocAligned(w_cap * 4 * 2, 64);
            const wif_raw = try wp_arena.allocAligned(w_cap * 4 * 4, 64);
            const wifa_raw = try wp_arena.allocAligned(wp_hc_alt_cap * 4 * 4, 64);
            wp_qwen4_hc_scratch = .{
                .stream_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(ws_raw.ptr) },
                .stream_host = @alignCast(std.mem.bytesAsSlice(f16, ws_raw[0 .. w_cap * 4 * h * 2])),
                .stream_alt_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wsa_raw.ptr) },
                .stream_alt_host = @alignCast(std.mem.bytesAsSlice(f16, wsa_raw[0 .. wp_hc_alt_cap * 4 * h * 2])),
                .normed_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wn_raw.ptr) },
                .lowrank_u_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wu_raw.ptr) },
                .wmix_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wm_raw.ptr) },
                .inj_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wir_raw.ptr) },
                .inj_f32_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wif_raw.ptr) },
                .inj_f32_alt_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wifa_raw.ptr) },
            };
        } else if (config.axes.residual_kind == .gated_4branch) {
            wp_gr_arena = try hybrid.GrStreamArena.init(wp_arena, .{
                .max_tokens = wide_prefill_max_tokens,
                .hidden_dim = h,
            });
            const gr_r = try wp_arena.allocAligned(w_cap * 4 * 4, 64);
            const gr_w = try wp_arena.allocAligned(w_cap * 4 * 4, 64);
            const gr_d = try wp_arena.allocAligned(w_cap * 4 * 4, 64);
            wp_gr_g_read_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(gr_r.ptr) };
            wp_gr_g_write_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(gr_w.ptr) };
            wp_gr_decay_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(gr_d.ptr) };
        } else if (config.axes.residual_kind.usesMhcStreams()) {
            wp_mhc_arena = try hybrid.MhcStreamArena.init(wp_arena, .{
                .max_tokens = wide_prefill_max_tokens,
                .num_streams = config.mhc_num_streams,
                .hidden_size = h,
            });
            if (uses_mhc_s20) {
                const wc_raw = try wp_arena.allocAligned(w_cap * 20 * 4, 64);
                wp_g27_mhc_coeffs_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wc_raw.ptr) };
                if (uses_ds_mhc_handoff) {
                    const wpa = try wp_arena.allocAligned(w_cap * config.mhc_num_streams * 4, 64);
                    const wpb = try wp_arena.allocAligned(w_cap * config.mhc_num_streams * 4, 64);
                    wp_ds_mhc_pre_mix_a = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wpa.ptr) };
                    wp_ds_mhc_pre_mix_b = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wpb.ptr) };
                }
            }
        }
        if (has_qwen4_ple) {
            const pe_dim: usize = @max(max_qwen4_ple_in_dim, 1);
            const wpe = try wp_arena.allocAligned(w_cap * pe_dim * 2, 64);
            const wpk = try wp_arena.allocAligned(w_cap * 4 * h * 2, 64);
            const wpv = try wp_arena.allocAligned(w_cap * h * 2, 64);
            const wpg = try wp_arena.allocAligned(w_cap * 4 * h * 2, 64);
            const wpgn = try wp_arena.allocAligned(w_cap * 4 * h * 2, 64);
            wp_qwen4_ple_scratch = .{
                .emb_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wpe.ptr) },
                .emb_host = @alignCast(std.mem.bytesAsSlice(f16, wpe[0 .. w_cap * pe_dim * 2])),
                .k_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wpk.ptr) },
                .val_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wpv.ptr) },
                .gv_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wpg.ptr) },
                .gv_norm_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wpgn.ptr) },
            };
        }
        if (has_qsa_real_idx) {
            const wiqk = try wp_arena.allocAligned(w_cap * (max_qsa_idx_n_heads + 1) * max_qsa_idx_head_dim * 2, 64);
            const wiq = try wp_arena.allocAligned(w_cap * max_qsa_idx_n_heads * max_qsa_idx_head_dim * 2, 64);
            wp_qsa_idx_qk_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wiqk.ptr) };
            wp_qsa_idx_q_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wiq.ptr) };
        }
        if (has_ds_engram) {
            const ed: usize = @max(max_ds_engram_emb_dim, 1);
            const wd: usize = @max(max_ds_engram_wkv_out, 1);
            const wee = try wp_arena.allocAligned(w_cap * ed * 2, 64);
            const wew = try wp_arena.allocAligned(w_cap * wd * 2, 64);
            wp_ds_engram_emb_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wee.ptr) };
            wp_ds_engram_emb_host = @alignCast(std.mem.bytesAsSlice(f16, wee[0 .. w_cap * ed * 2]));
            wp_ds_engram_wkv_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wew.ptr) };
        }
        if (is_ds_v41_attn) {
            const d_qa = try wp_arena.allocAligned(w_cap * max_ds_q_lora * 2, 64);
            const d_qan = try wp_arena.allocAligned(w_cap * max_ds_q_lora * 2, 64);
            const d_qf = try wp_arena.allocAligned(w_cap * max_ds_q_full * 2, 64);
            const d_kvr = try wp_arena.allocAligned(w_cap * max_ds_kv_dim * 2, 64);
            const d_kvn = try wp_arena.allocAligned(w_cap * max_ds_kv_dim * 2, 64);
            const d_ckv = try wp_arena.allocAligned(w_cap * max_ds_kv_dim * 2, 64);
            const d_cg = try wp_arena.allocAligned(w_cap * max_ds_comp_gate * 2, 64);
            const d_co = try wp_arena.allocAligned(w_cap * max_ds_kv_dim * 2, 64);
            const d_iq = try wp_arena.allocAligned(w_cap * max_ds_idx_n_heads * max_ds_idx_head_dim * 2, 64);
            const d_ik = try wp_arena.allocAligned(w_cap * max_ds_idx_head_dim * 2, 64);
            const d_iw = try wp_arena.allocAligned(w_cap * max_ds_idx_n_heads * 2, 64);
            const d_itk = try wp_arena.allocAligned(w_cap * ds_idx_topk_cap * 4, 64);
            const d_isc = try wp_arena.allocAligned(w_cap * max_ds_comp_len * 4, 64);
            const cand_blks: usize = (@as(usize, max_ds_comp_len) + @max(config.candidate_block_size, 1) - 1) / @max(config.candidate_block_size, 1);
            const d_icm = try wp_arena.allocAligned(w_cap * @max(cand_blks, 1), 64);
            const d_ao = try wp_arena.allocAligned(w_cap * max_ds_attn_out * 2, 64);
            const d_wm = try wp_arena.allocAligned(w_cap * max_ds_wo_mid * 2, 64);
            const d_wgi = try wp_arena.allocAligned(w_cap * @max(max_ds_wo_g_in, max_ds_wo_g_out) * 2, 64);
            const d_wgo = try wp_arena.allocAligned(w_cap * max_ds_wo_g_out * 2, 64);
            wp_ds_attn_scratch = .{
                .q_a_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_qa.ptr) },
                .q_a_norm_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_qan.ptr) },
                .q_full_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_qf.ptr) },
                .kv_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_kvr.ptr) },
                .kv_norm_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_kvn.ptr) },
                .comp_kv_in_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_ckv.ptr) },
                .comp_gate_in_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_cg.ptr) },
                .comp_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_co.ptr) },
                .idx_q_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_iq.ptr) },
                .idx_k_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_ik.ptr) },
                .idx_weights_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_iw.ptr) },
                .idx_topk_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_itk.ptr) },
                .idx_scores_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_isc.ptr) },
                .idx_cand_mask_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_icm.ptr) },
                .attn_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_ao.ptr) },
                .wo_mid_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_wm.ptr) },
                .wo_group_in_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_wgi.ptr) },
                .wo_group_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_wgo.ptr) },
            };
        }
        const wt_raw = try wp_arena.allocAligned(w_cap * 4, 64);
        const wp3_raw = try wp_arena.allocAligned(w_cap * @sizeOf(hybrid.Pos3D), 64);
        @memset(wt_raw, 0);
        wp_token_ids_host = @alignCast(std.mem.bytesAsSlice(u32, wt_raw[0 .. w_cap * 4]));
        wp_pos3d_host = @alignCast(std.mem.bytesAsSlice(hybrid.Pos3D, wp3_raw[0 .. w_cap * @sizeOf(hybrid.Pos3D)]));
        wp_token_ids_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wt_raw.ptr) };
        wp_pos3d_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wp3_raw.ptr) };
        if (options.ple_paths.len > 0) {
            const wple_raw = try wp_arena.allocAligned(@as(usize, config.num_hidden_layers) * w_cap * h * 2, 64);
            @memset(wple_raw, 0);
            wp_ple_f16_host = @alignCast(std.mem.bytesAsSlice(f16, wple_raw[0 .. @as(usize, config.num_hidden_layers) * w_cap * h * 2]));
            wp_ple_f16_base_off = scratch_arena.offsetOf(wple_raw.ptr);
        }
        const wx_raw = try wp_arena.allocAligned(w_cap * h * 2, 64);
        wp_x_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wx_raw.ptr) };
        wp_x_host = @alignCast(std.mem.bytesAsSlice(f16, wx_raw[0 .. w_cap * h * 2]));
        if (multi_loop) {
            const wxi_raw = try wp_arena.allocAligned(w_cap * h * 2, 64);
            wp_x_init_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wxi_raw.ptr) };
        }
        const wxn_raw = try wp_arena.allocAligned(w_cap * h * 2, 64);
        const wq_raw = try wp_arena.allocAligned(w_cap * max_q_dim * 2, 64);
        const wk_raw = try wp_arena.allocAligned(w_cap * max_kv_dim * 2, 64);
        const wv_raw = try wp_arena.allocAligned(w_cap * max_kv_dim * 2, 64);
        wp_x_norm_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wxn_raw.ptr) };
        wp_x_norm_host = @alignCast(std.mem.bytesAsSlice(f16, wxn_raw[0 .. w_cap * h * 2]));
        wp_q_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wq_raw.ptr) };
        wp_k_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wk_raw.ptr) };
        wp_v_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wv_raw.ptr) };
        if (num_gdn_layers > 0) {
            const wqc = try wp_arena.allocAligned(w_cap * max_q_dim * 2, 64);
            const wkc = try wp_arena.allocAligned(w_cap * max_kv_dim * 2, 64);
            const wvc = try wp_arena.allocAligned(w_cap * max_kv_dim * 2, 64);
            const wgz = try wp_arena.allocAligned(w_cap * max_attn_out * 2, 64);
            const wgg = try wp_arena.allocAligned(w_cap * @max(@as(u32, 1), config.linear_num_value_heads) * 4, 64);
            const wgb = try wp_arena.allocAligned(w_cap * @max(@as(u32, 1), config.linear_num_value_heads) * 4, 64);
            wp_q_conv_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wqc.ptr) };
            wp_k_conv_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wkc.ptr) };
            wp_v_conv_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wvc.ptr) };
            wp_gdn_z_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wgz.ptr) };
            wp_gdn_g_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wgg.ptr) };
            wp_gdn_beta_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wgb.ptr) };
        } else if (num_kda_layers > 0) {
            const wqc = try wp_arena.allocAligned(w_cap * max_q_dim * 2, 64);
            const wkc = try wp_arena.allocAligned(w_cap * max_kv_dim * 2, 64);
            const wvc = try wp_arena.allocAligned(w_cap * max_kv_dim * 2, 64);
            const wgz = try wp_arena.allocAligned(w_cap * max_attn_out * 2, 64);
            wp_q_conv_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wqc.ptr) };
            wp_k_conv_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wkc.ptr) };
            wp_v_conv_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wvc.ptr) };
            wp_gdn_z_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wgz.ptr) };
        } else if (config.attn_output_gate or has_qsa_gate) {
            const wgz = try wp_arena.allocAligned(w_cap * max_attn_out * 2, 64);
            wp_gdn_z_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wgz.ptr) };
        }
        if (num_kda_layers > 0) {
            const fused_cols: usize = 3 * @as(usize, kda_qkv_d) + config.kda_num_heads + 2 * eff_kda_lora_rank;
            const wkb = try wp_arena.allocAligned(w_cap * config.kda_num_heads * 2, 64);
            const wkfm = try wp_arena.allocAligned(w_cap * eff_kda_lora_rank * 2, 64);
            const wkfr = try wp_arena.allocAligned(w_cap * kda_qkv_d * 2, 64);
            const wkgm = try wp_arena.allocAligned(w_cap * eff_kda_lora_rank * 2, 64);
            const wkgo = try wp_arena.allocAligned(w_cap * kda_qkv_d * 4, 64);
            const wkbo = try wp_arena.allocAligned(w_cap * config.kda_num_heads * 4, 64);
            const wkfz = try wp_arena.allocAligned(w_cap * fused_cols * 2, 64);
            wp_g27_kda_scratch = .{
                .b_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wkb.ptr) },
                .f_mid_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wkfm.ptr) },
                .f_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wkfr.ptr) },
                .g_mid_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wkgm.ptr) },
                .g_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wkgo.ptr) },
                .beta_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wkbo.ptr) },
                .fused_qkvbfg_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wkfz.ptr) },
            };
        }
        const wao_raw = try wp_arena.allocAligned(w_cap * max_attn_out * 2, 64);
        const wpo_raw = try wp_arena.allocAligned(w_cap * h * 2, 64);
        wp_attn_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wao_raw.ptr) };
        wp_proj_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wpo_raw.ptr) };
        wp_proj_out_host = @alignCast(std.mem.bytesAsSlice(f16, wpo_raw[0 .. w_cap * h * 2]));
        if (has_dense_ffn) {
            const wdg = try wp_arena.allocAligned(w_cap * max_inter * 2, 64);
            const wdu = try wp_arena.allocAligned(w_cap * max_inter * 2, 64);
            const wda = try wp_arena.allocAligned(w_cap * max_inter * 2, 64);
            wp_dense_gate_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wdg.ptr) };
            wp_dense_up_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wdu.ptr) };
            wp_dense_act_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wda.ptr) };
        }
        if (has_moe_ffn) {
            wp_moe_ws = try moe.MoeWorkspace.init(wp_arena, wp_moe_ws_spec);
        }
        if (any_mla) {
            const d_rope_alloc: usize = @max(config.qk_rope_head_dim, 2);
            const w_qa = try wp_arena.allocAligned(w_cap * config.q_lora_rank * 2, 64);
            const w_qan = try wp_arena.allocAligned(w_cap * config.q_lora_rank * 2, 64);
            const w_qf = try wp_arena.allocAligned(w_cap * config.mlaQDim() * 2, 64);
            const w_qn = try wp_arena.allocAligned(w_cap * config.num_attention_heads * config.kv_lora_rank * 2, 64);
            const w_qp = try wp_arena.allocAligned(w_cap * config.num_attention_heads * d_rope_alloc * 2, 64);
            const w_kva = try wp_arena.allocAligned(w_cap * config.mlaKvADim() * 2, 64);
            const w_lr = try wp_arena.allocAligned(w_cap * config.kv_lora_rank * 2, 64);
            const w_ln = try wp_arena.allocAligned(w_cap * config.kv_lora_rank * 2, 64);
            const w_rr = try wp_arena.allocAligned(w_cap * d_rope_alloc * 2, 64);
            const w_rrot = try wp_arena.allocAligned(w_cap * d_rope_alloc * 2, 64);
            const w_hi = try wp_arena.allocAligned(w_cap * mla_head_in_dim * 2, 64);
            const w_ho = try wp_arena.allocAligned(w_cap * mla_head_out_dim * 2, 64);
            const w_al = try wp_arena.allocAligned(w_cap * config.num_attention_heads * config.kv_lora_rank * 2, 64);
            const w_mg = try wp_arena.allocAligned(w_cap * eff_mla_gate_dim * 2, 64);
            wp_mla_scratch = .{
                .q_a_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_qa.ptr) },
                .q_a_norm_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_qan.ptr) },
                .q_full_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_qf.ptr) },
                .q_nope_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_qn.ptr) },
                .q_pe_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_qp.ptr) },
                .q_pe_host = @alignCast(std.mem.bytesAsSlice(f16, w_qp[0 .. w_cap * config.num_attention_heads * d_rope_alloc * 2])),
                .kv_a_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_kva.ptr) },
                .latent_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_lr.ptr) },
                .latent_norm_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_ln.ptr) },
                .rope_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_rr.ptr) },
                .rope_rot_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_rrot.ptr) },
                .rope_rot_host = @alignCast(std.mem.bytesAsSlice(f16, w_rrot[0 .. w_cap * d_rope_alloc * 2])),
                .head_in_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_hi.ptr) },
                .head_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_ho.ptr) },
                .attn_latent_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_al.ptr) },
                .mla_gate_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_mg.ptr) },
            };
        }
        if (num_dsa_full_layers > 0) {
            const w_qi = try wp_arena.allocAligned(w_cap * config.index_n_heads * config.index_head_dim * 2, 64);
            const w_kir = try wp_arena.allocAligned(w_cap * config.index_head_dim * 2, 64);
            const w_ki = try wp_arena.allocAligned(w_cap * config.index_head_dim * 2, 64);
            const w_iw = try wp_arena.allocAligned(w_cap * config.index_n_heads * 2, 64);
            const w_ig = try wp_arena.allocAligned(w_cap * config.index_head_dim * 2, 64);
            wp_g27_dsa_scratch = .{
                .q_idx_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_qi.ptr) },
                .k_idx_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_kir.ptr) },
                .k_idx_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_ki.ptr) },
                .idx_weights_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_iw.ptr) },
                .idx_gate_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(w_ig.ptr) },
            };
            wp_g27_dsa_idx_buf = try hybrid.G27DsaIndexBuffer.init(wp_arena, .{
                .max_rows = wide_prefill_max_tokens,
                .max_out_k = dsa_max_out_k,
                .max_candidates = dsa_max_cand,
            });
        }
    }

    // --- Carve Region B: decode & `verifyTree` scratch (`tr_arena`) ---
    var qwen4_hc_scratch: Qwen4HcScratchBindings = .{};
    if (has_qwen4_hc) {
        const ts_raw = try tr_arena.allocAligned(@as(usize, max_m) * 4 * h * 2, 64);
        const tsa_raw = try tr_arena.allocAligned(@as(usize, max_m) * 4 * h * 2, 64);
        const tn_raw = try tr_arena.allocAligned(@as(usize, max_m) * 4 * h * 2, 64);
        const tu_raw = try tr_arena.allocAligned(@as(usize, max_m) * qwen4_hc_lowrank * 2, 64);
        const tm_raw = try tr_arena.allocAligned(@as(usize, max_m) * 4 * h * 2, 64);
        const tir_raw = try tr_arena.allocAligned(@as(usize, max_m) * 4 * 2, 64);
        const tif_raw = try tr_arena.allocAligned(@as(usize, max_m) * 4 * 4, 64);
        const tifa_raw = try tr_arena.allocAligned(@as(usize, max_m) * 4 * 4, 64);
        qwen4_hc_scratch = .{
            .stream_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(ts_raw.ptr) },
            .stream_host = @alignCast(std.mem.bytesAsSlice(f16, ts_raw[0 .. @as(usize, max_m) * 4 * h * 2])),
            .stream_alt_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tsa_raw.ptr) },
            .stream_alt_host = @alignCast(std.mem.bytesAsSlice(f16, tsa_raw[0 .. @as(usize, max_m) * 4 * h * 2])),
            .normed_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tn_raw.ptr) },
            .lowrank_u_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tu_raw.ptr) },
            .wmix_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tm_raw.ptr) },
            .inj_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tir_raw.ptr) },
            .inj_f32_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tif_raw.ptr) },
            .inj_f32_alt_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tifa_raw.ptr) },
        };
    }
    const gr_arena: ?hybrid.GrStreamArena = if (!has_qwen4_hc and config.axes.residual_kind == .gated_4branch)
        try hybrid.GrStreamArena.init(tr_arena, .{
            .max_tokens = max_m,
            .hidden_dim = h,
        })
    else
        null;
    const mhc_arena: ?hybrid.MhcStreamArena = if (config.axes.residual_kind.usesMhcStreams())
        try hybrid.MhcStreamArena.init(tr_arena, .{
            .max_tokens = max_m,
            .num_streams = config.mhc_num_streams,
            .hidden_size = h,
        })
    else
        null;
    var g27_mhc_coeffs_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var ds_mhc_pre_mix_a: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var ds_mhc_pre_mix_b: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    if (uses_mhc_s20) {
        const tc_raw = try tr_arena.allocAligned(@as(usize, max_m) * 20 * 4, 64);
        g27_mhc_coeffs_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tc_raw.ptr) };
        if (uses_ds_mhc_handoff) {
            const tpa = try tr_arena.allocAligned(@as(usize, max_m) * config.mhc_num_streams * 4, 64);
            const tpb = try tr_arena.allocAligned(@as(usize, max_m) * config.mhc_num_streams * 4, 64);
            ds_mhc_pre_mix_a = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tpa.ptr) };
            ds_mhc_pre_mix_b = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tpb.ptr) };
        }
    }
    var qwen4_ple_scratch: Qwen4PleScratchBindings = .{};
    if (has_qwen4_ple) {
        const pe_dim: usize = @max(max_qwen4_ple_in_dim, 1);
        const tpe = try tr_arena.allocAligned(@as(usize, max_m) * pe_dim * 2, 64);
        const tpk = try tr_arena.allocAligned(@as(usize, max_m) * 4 * h * 2, 64);
        const tpv = try tr_arena.allocAligned(@as(usize, max_m) * h * 2, 64);
        const tpg = try tr_arena.allocAligned(@as(usize, max_m) * 4 * h * 2, 64);
        const tpgn = try tr_arena.allocAligned(@as(usize, max_m) * 4 * h * 2, 64);
        qwen4_ple_scratch = .{
            .emb_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tpe.ptr) },
            .emb_host = @alignCast(std.mem.bytesAsSlice(f16, tpe[0 .. @as(usize, max_m) * pe_dim * 2])),
            .k_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tpk.ptr) },
            .val_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tpv.ptr) },
            .gv_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tpg.ptr) },
            .gv_norm_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tpgn.ptr) },
        };
    }
    var qsa_idx_qk_raw_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var qsa_idx_q_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    if (has_qsa_real_idx) {
        const tiqk = try tr_arena.allocAligned(@as(usize, max_m) * (max_qsa_idx_n_heads + 1) * max_qsa_idx_head_dim * 2, 64);
        const tiq = try tr_arena.allocAligned(@as(usize, max_m) * max_qsa_idx_n_heads * max_qsa_idx_head_dim * 2, 64);
        qsa_idx_qk_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tiqk.ptr) };
        qsa_idx_q_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tiq.ptr) };
    }
    var ds_engram_emb_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var ds_engram_emb_host: []f16 = &.{};
    var ds_engram_wkv_out_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    if (has_ds_engram) {
        const ed: usize = @max(max_ds_engram_emb_dim, 1);
        const wd: usize = @max(max_ds_engram_wkv_out, 1);
        const tee = try tr_arena.allocAligned(@as(usize, max_m) * ed * 2, 64);
        const tew = try tr_arena.allocAligned(@as(usize, max_m) * wd * 2, 64);
        ds_engram_emb_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tee.ptr) };
        ds_engram_emb_host = @alignCast(std.mem.bytesAsSlice(f16, tee[0 .. @as(usize, max_m) * ed * 2]));
        ds_engram_wkv_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tew.ptr) };
    }
    var ds_attn_scratch: DsV41AttnScratchBindings = .{};
    if (is_ds_v41_attn) {
        const m_u: usize = max_m;
        const d_qa = try tr_arena.allocAligned(m_u * max_ds_q_lora * 2, 64);
        const d_qan = try tr_arena.allocAligned(m_u * max_ds_q_lora * 2, 64);
        const d_qf = try tr_arena.allocAligned(m_u * max_ds_q_full * 2, 64);
        const d_kvr = try tr_arena.allocAligned(m_u * max_ds_kv_dim * 2, 64);
        const d_kvn = try tr_arena.allocAligned(m_u * max_ds_kv_dim * 2, 64);
        const d_ckv = try tr_arena.allocAligned(m_u * max_ds_kv_dim * 2, 64);
        const d_cg = try tr_arena.allocAligned(m_u * max_ds_comp_gate * 2, 64);
        const d_co = try tr_arena.allocAligned(m_u * max_ds_kv_dim * 2, 64);
        const d_iq = try tr_arena.allocAligned(m_u * max_ds_idx_n_heads * max_ds_idx_head_dim * 2, 64);
        const d_ik = try tr_arena.allocAligned(m_u * max_ds_idx_head_dim * 2, 64);
        const d_iw = try tr_arena.allocAligned(m_u * max_ds_idx_n_heads * 2, 64);
        const d_itk = try tr_arena.allocAligned(m_u * ds_idx_topk_cap * 4, 64);
        const d_isc = try tr_arena.allocAligned(m_u * max_ds_comp_len * 4, 64);
        const cand_blks: usize = (@as(usize, max_ds_comp_len) + @max(config.candidate_block_size, 1) - 1) / @max(config.candidate_block_size, 1);
        const d_icm = try tr_arena.allocAligned(m_u * @max(cand_blks, 1), 64);
        const d_ao = try tr_arena.allocAligned(m_u * max_ds_attn_out * 2, 64);
        const d_wm = try tr_arena.allocAligned(m_u * max_ds_wo_mid * 2, 64);
        const d_wgi = try tr_arena.allocAligned(m_u * @max(max_ds_wo_g_in, max_ds_wo_g_out) * 2, 64);
        const d_wgo = try tr_arena.allocAligned(m_u * max_ds_wo_g_out * 2, 64);
        ds_attn_scratch = .{
            .q_a_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_qa.ptr) },
            .q_a_norm_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_qan.ptr) },
            .q_full_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_qf.ptr) },
            .kv_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_kvr.ptr) },
            .kv_norm_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_kvn.ptr) },
            .comp_kv_in_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_ckv.ptr) },
            .comp_gate_in_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_cg.ptr) },
            .comp_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_co.ptr) },
            .idx_q_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_iq.ptr) },
            .idx_k_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_ik.ptr) },
            .idx_weights_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_iw.ptr) },
            .idx_topk_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_itk.ptr) },
            .idx_scores_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_isc.ptr) },
            .idx_cand_mask_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_icm.ptr) },
            .attn_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_ao.ptr) },
            .wo_mid_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_wm.ptr) },
            .wo_group_in_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_wgi.ptr) },
            .wo_group_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(d_wgo.ptr) },
        };
    }

    const gr_g_read_raw = try tr_arena.allocAligned(@as(usize, max_m) * 4 * 4, 64);
    const gr_g_write_raw = try tr_arena.allocAligned(@as(usize, max_m) * 4 * 4, 64);
    const gr_decay_raw = try tr_arena.allocAligned(@as(usize, max_m) * 4 * 4, 64);

    const tok_raw = try tr_arena.allocAligned(@as(usize, max_m) * 4, 64);
    const pos_raw = try tr_arena.allocAligned(@as(usize, max_m) * 4, 64);
    const pos3d_raw = try tr_arena.allocAligned(@as(usize, max_m) * @sizeOf(hybrid.Pos3D), 64);
    const msk_raw = try tr_arena.allocAligned(@as(usize, max_m) * 8, 64);
    const ple_f16_raw = try tr_arena.allocAligned(if (is_m82) 64 else @as(usize, config.num_hidden_layers) * max_m * h * 2, 64);
    @memset(ple_f16_raw, 0);
    const x_raw = try tr_arena.allocAligned(@as(usize, max_m) * h * 2, 64);
    const x_init_raw = try tr_arena.allocAligned(@as(usize, max_m) * h * 2, 64);
    var loop_cd_pass0_x_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var loop_cd_weak_logits_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var loop_cd_weak_logits_host: []f16 = &.{};
    var loop_cd_strong_f32: []f32 = &.{};
    var loop_cd_weak_f32: []f32 = &.{};
    errdefer {
        if (loop_cd_strong_f32.len > 0) allocator.free(loop_cd_strong_f32);
        if (loop_cd_weak_f32.len > 0) allocator.free(loop_cd_weak_f32);
    }
    if (graph_loop_cd_max_m > 0) {
        const lcd_x_raw = try tr_arena.allocAligned(@as(usize, @max(max_m, graph_loop_cd_max_m)) * h * 2, 64);
        const lcd_wl_raw = try tr_arena.allocAligned(@as(usize, graph_loop_cd_max_m) * @as(usize, config.vocab_size) * 2, 64);
        loop_cd_pass0_x_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(lcd_x_raw.ptr) };
        loop_cd_weak_logits_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(lcd_wl_raw.ptr) };
        loop_cd_weak_logits_host = @alignCast(std.mem.bytesAsSlice(f16, lcd_wl_raw[0 .. @as(usize, graph_loop_cd_max_m) * config.vocab_size * 2]));
        loop_cd_strong_f32 = try allocator.alloc(f32, config.vocab_size);
        loop_cd_weak_f32 = try allocator.alloc(f32, config.vocab_size);
        @memset(loop_cd_strong_f32, 0.0);
        @memset(loop_cd_weak_f32, 0.0);
    }
    const x_norm_raw = try tr_arena.allocAligned(@as(usize, max_m) * h * 2, 64);
    const q_raw = try tr_arena.allocAligned(@as(usize, max_m) * max_q_dim * 2, 64);
    const k_raw = try tr_arena.allocAligned(@as(usize, max_m) * max_kv_dim * 2, 64);
    const v_raw = try tr_arena.allocAligned(@as(usize, max_m) * max_kv_dim * 2, 64);
    const q_conv_raw = try tr_arena.allocAligned(if (is_m82) 64 else @as(usize, max_m) * max_q_dim * 2, 64);
    const k_conv_raw = try tr_arena.allocAligned(if (is_m82) 64 else @as(usize, max_m) * max_kv_dim * 2, 64);
    const v_conv_raw = try tr_arena.allocAligned(if (is_m82) 64 else @as(usize, max_m) * max_kv_dim * 2, 64);
    const gdn_z_raw = try tr_arena.allocAligned(if (is_m82) 64 else @as(usize, max_m) * max_attn_out * 2, 64);
    const gdn_g_raw = try tr_arena.allocAligned(if (is_m82) 64 else @as(usize, max_m) * @max(@as(u32, 1), config.linear_num_value_heads) * 4, 64);
    const gdn_beta_raw = try tr_arena.allocAligned(if (is_m82) 64 else @as(usize, max_m) * @max(@as(u32, 1), config.linear_num_value_heads) * 4, 64);
    const attn_out_raw = try tr_arena.allocAligned(@as(usize, max_m) * max_attn_out * 2, 64);
    const proj_out_raw = try tr_arena.allocAligned(@as(usize, max_m) * h * 2, 64);
    const dgate_raw = try tr_arena.allocAligned(if (is_inkling2) 64 else @as(usize, max_m) * max_inter * 2, 64);
    const dup_raw = try tr_arena.allocAligned(if (is_inkling2) 64 else @as(usize, max_m) * max_inter * 2, 64);
    const dact_raw = try tr_arena.allocAligned(if (is_inkling2) 64 else @as(usize, max_m) * max_inter * 2, 64);
    const aux_tree_raw = try tr_arena.allocAligned(if (is_m82) 64 else @as(usize, max_m) * 3 * h * 2, 64);
    const gqa_max_hd = @max(config.head_dim, config.globalVHeadDim());
    const gqa_scratch_raw = if (num_gqa_layers > 0)
        try tr_arena.allocAligned(@as(usize, max_m) * config.num_attention_heads * attention.MAX_SPLITS * (gqa_max_hd + 2) * 4, 64)
    else
        try tr_arena.allocAligned(64, 64);

    const moe_ws: ?moe.MoeWorkspace = if (has_moe_ffn and !is_m82)
        try moe.MoeWorkspace.init(tr_arena, moe_ws_spec)
    else
        null;

    var mla_scratch: MlaScratchBindings = .{};
    if (any_mla) {
        const d_rope_alloc: usize = @max(config.qk_rope_head_dim, 2);
        const t_qa = try tr_arena.allocAligned(@as(usize, max_m) * config.q_lora_rank * 2, 64);
        const t_qan = try tr_arena.allocAligned(@as(usize, max_m) * config.q_lora_rank * 2, 64);
        const t_qf = try tr_arena.allocAligned(@as(usize, max_m) * config.mlaQDim() * 2, 64);
        const t_qn = try tr_arena.allocAligned(@as(usize, max_m) * config.num_attention_heads * config.kv_lora_rank * 2, 64);
        const t_qp = try tr_arena.allocAligned(@as(usize, max_m) * config.num_attention_heads * d_rope_alloc * 2, 64);
        const t_kva = try tr_arena.allocAligned(@as(usize, max_m) * config.mlaKvADim() * 2, 64);
        const t_lr = try tr_arena.allocAligned(@as(usize, max_m) * config.kv_lora_rank * 2, 64);
        const t_ln = try tr_arena.allocAligned(@as(usize, max_m) * config.kv_lora_rank * 2, 64);
        const t_rr = try tr_arena.allocAligned(@as(usize, max_m) * d_rope_alloc * 2, 64);
        const t_rrot = try tr_arena.allocAligned(@as(usize, max_m) * d_rope_alloc * 2, 64);
        const t_hi = try tr_arena.allocAligned(@as(usize, max_m) * mla_head_in_dim * 2, 64);
        const t_ho = try tr_arena.allocAligned(@as(usize, max_m) * mla_head_out_dim * 2, 64);
        const t_al = try tr_arena.allocAligned(@as(usize, max_m) * config.num_attention_heads * config.kv_lora_rank * 2, 64);
        const t_mg = try tr_arena.allocAligned(@as(usize, max_m) * eff_mla_gate_dim * 2, 64);
        mla_scratch = .{
            .q_a_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_qa.ptr) },
            .q_a_norm_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_qan.ptr) },
            .q_full_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_qf.ptr) },
            .q_nope_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_qn.ptr) },
            .q_pe_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_qp.ptr) },
            .q_pe_host = @alignCast(std.mem.bytesAsSlice(f16, t_qp[0 .. @as(usize, max_m) * config.num_attention_heads * d_rope_alloc * 2])),
            .kv_a_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_kva.ptr) },
            .latent_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_lr.ptr) },
            .latent_norm_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_ln.ptr) },
            .rope_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_rr.ptr) },
            .rope_rot_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_rrot.ptr) },
            .rope_rot_host = @alignCast(std.mem.bytesAsSlice(f16, t_rrot[0 .. @as(usize, max_m) * d_rope_alloc * 2])),
            .head_in_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_hi.ptr) },
            .head_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_ho.ptr) },
            .attn_latent_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_al.ptr) },
            .mla_gate_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_mg.ptr) },
        };
    }
    var g27_kda_scratch: G27KdaScratchBindings = .{};
    if (num_kda_layers > 0) {
        const fused_cols: usize = 3 * @as(usize, kda_qkv_d) + config.kda_num_heads + 2 * eff_kda_lora_rank;
        const tkb = try tr_arena.allocAligned(@as(usize, max_m) * config.kda_num_heads * 2, 64);
        const tkfm = try tr_arena.allocAligned(@as(usize, max_m) * eff_kda_lora_rank * 2, 64);
        const tkfr = try tr_arena.allocAligned(@as(usize, max_m) * kda_qkv_d * 2, 64);
        const tkgm = try tr_arena.allocAligned(@as(usize, max_m) * eff_kda_lora_rank * 2, 64);
        const tkgo = try tr_arena.allocAligned(@as(usize, max_m) * kda_qkv_d * 4, 64);
        const tkbo = try tr_arena.allocAligned(@as(usize, max_m) * config.kda_num_heads * 4, 64);
        const tkfz = try tr_arena.allocAligned(@as(usize, max_m) * fused_cols * 2, 64);
        g27_kda_scratch = .{
            .b_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tkb.ptr) },
            .f_mid_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tkfm.ptr) },
            .f_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tkfr.ptr) },
            .g_mid_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tkgm.ptr) },
            .g_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tkgo.ptr) },
            .beta_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tkbo.ptr) },
            .fused_qkvbfg_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tkfz.ptr) },
        };
    }
    var g27_dsa_scratch: G27DsaScratchBindings = .{};
    var g27_dsa_idx_buf: ?hybrid.G27DsaIndexBuffer = null;
    if (num_dsa_full_layers > 0) {
        const t_qi = try tr_arena.allocAligned(@as(usize, max_m) * config.index_n_heads * config.index_head_dim * 2, 64);
        const t_kir = try tr_arena.allocAligned(@as(usize, max_m) * config.index_head_dim * 2, 64);
        const t_ki = try tr_arena.allocAligned(@as(usize, max_m) * config.index_head_dim * 2, 64);
        const t_iw = try tr_arena.allocAligned(@as(usize, max_m) * config.index_n_heads * 2, 64);
        const t_ig = try tr_arena.allocAligned(@as(usize, max_m) * config.index_head_dim * 2, 64);
        g27_dsa_scratch = .{
            .q_idx_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_qi.ptr) },
            .k_idx_raw_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_kir.ptr) },
            .k_idx_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_ki.ptr) },
            .idx_weights_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_iw.ptr) },
            .idx_gate_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(t_ig.ptr) },
        };
        g27_dsa_idx_buf = try hybrid.G27DsaIndexBuffer.init(tr_arena, .{
            .max_rows = max_m,
            .max_out_k = dsa_max_out_k,
            .max_candidates = dsa_max_cand,
        });
    }

    // --- Carve persistent non-aliased sub-arenas inside `scratch_arena` ---
    const mla_kv_arena: ?hybrid.MlaFp4KvArena = if (num_legacy_mla_layers > 0)
        try hybrid.MlaFp4KvArena.init(&scratch_arena, mla_kv_spec)
    else
        null;
    const csa2_summary_arena: ?hybrid.Csa2SummaryArena = if (num_legacy_mla_layers > 0)
        try hybrid.Csa2SummaryArena.init(&scratch_arena, mla_sum_spec)
    else
        null;
    const mla_swa_arena: ?hybrid.MlaSwaRingArena = if (num_legacy_mla_layers > 0 and config.swa_window > 0)
        try hybrid.MlaSwaRingArena.init(&scratch_arena, mla_swa_spec)
    else
        null;
    const g27_mla_kv_arena: ?hybrid.G27MlaKvArena = if (num_mla_dsa_layers > 0)
        try hybrid.G27MlaKvArena.init(&scratch_arena, g27_mla_kv_spec)
    else
        null;
    const g27_dsa_idx_kv_arena: ?hybrid.G27DsaIdxKvArena = if (num_dsa_full_layers > 0)
        try hybrid.G27DsaIdxKvArena.init(&scratch_arena, g27_dsa_idx_kv_spec)
    else
        null;
    var mla_commit_latent_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var mla_commit_rope_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var mla_commit_latent_host: []f16 = &.{};
    var mla_commit_rope_host: []f16 = &.{};
    if (num_legacy_mla_layers > 0) {
        const cl_raw = try scratch_arena.allocAligned(@as(usize, max_m) * config.kv_lora_rank * 2, 64);
        const cr_raw = try scratch_arena.allocAligned(@as(usize, max_m) * @max(config.qk_rope_head_dim, 2) * 2, 64);
        mla_commit_latent_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(cl_raw.ptr) };
        mla_commit_rope_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(cr_raw.ptr) };
        mla_commit_latent_host = @alignCast(std.mem.bytesAsSlice(f16, cl_raw[0 .. @as(usize, max_m) * config.kv_lora_rank * 2]));
        mla_commit_rope_host = @alignCast(std.mem.bytesAsSlice(f16, cr_raw[0 .. @as(usize, max_m) * @max(config.qk_rope_head_dim, 2) * 2]));
    }
    var mhc_uniform_pre_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    if (config.axes.residual_kind.usesMhcStreams()) {
        const s_cnt: usize = config.mhc_num_streams;
        const u_raw = try scratch_arena.allocAligned(s_cnt * 4, 64);
        const u_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, u_raw[0 .. s_cnt * 4]));
        const inv_s: f32 = 1.0 / @as(f32, @floatFromInt(s_cnt));
        for (u_f32) |*v| v.* = inv_s;
        mhc_uniform_pre_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(u_raw.ptr) };
    }
    const retired_kv_pool: ?attention.RetiredKvQ8Pool = if (use_retired_q8)
        try attention.RetiredKvQ8Pool.init(&scratch_arena, retired_pool_spec)
    else
        null;
    const retired_kv_wired_bytes: u64 = if (use_retired_q8)
        @as(u64, try attention.RetiredKvQ8Pool.dataRequiredBytes(retired_pool_spec))
    else
        0;

    const gdn_arena: ?hybrid.GdnStateArena = if (num_gdn_layers > 0)
        try hybrid.GdnStateArena.init(&scratch_arena, .{
            .num_gdn_layers = num_gdn_layers,
            .num_v_heads = config.linear_num_value_heads,
            .head_k_dim = config.linear_key_head_dim,
            .head_v_dim = config.linear_value_head_dim,
        })
    else
        null;
    var gdn_conv_base_off: u64 = 0;
    var gdn_conv_contig_ok: bool = (num_gdn_layers > 0);
    if (num_gdn_layers > 0 and gdn_conv_layer_stride_bytes > 0) {
        const gdn_conv_slab = try scratch_arena.allocAligned(gdn_conv_layer_stride_bytes * @as(usize, num_gdn_layers), 64);
        @memset(gdn_conv_slab, 0);
        gdn_conv_base_off = scratch_arena.offsetOf(gdn_conv_slab.ptr);
    }
    const kda_arena: ?hybrid.GdnStateArena = if (num_kda_layers > 0)
        try hybrid.GdnStateArena.init(&scratch_arena, .{
            .num_gdn_layers = num_kda_layers,
            .num_v_heads = config.kda_num_heads,
            .head_k_dim = config.kda_head_dim,
            .head_v_dim = config.kda_head_dim,
        })
    else
        null;
    var kda_conv_base_off: u64 = 0;
    var kda_conv_contig_ok: bool = (num_kda_layers > 0);
    if (num_kda_layers > 0 and kda_conv_layer_stride_bytes > 0) {
        const kda_conv_slab = try scratch_arena.allocAligned(kda_conv_layer_stride_bytes * @as(usize, num_kda_layers), 64);
        @memset(kda_conv_slab, 0);
        kda_conv_base_off = scratch_arena.offsetOf(kda_conv_slab.ptr);
    }
    const serial_gdn_snapshot_pool: ?hybrid.GdnSnapshotPool = if (serial_snap_slots > 0 and num_gdn_layers > 0)
        try hybrid.GdnSnapshotPool.init(&scratch_arena, .{
            .state = .{
                .num_gdn_layers = num_gdn_layers,
                .num_v_heads = config.linear_num_value_heads,
                .head_k_dim = config.linear_key_head_dim,
                .head_v_dim = config.linear_value_head_dim,
            },
            .conv_f16_per_layer = gdn_conv_f16_per_layer,
            .max_snapshots = serial_snap_slots,
        })
    else
        null;
    const serial_kda_snapshot_pool: ?hybrid.GdnSnapshotPool = if (serial_snap_slots > 0 and num_kda_layers > 0)
        try hybrid.GdnSnapshotPool.init(&scratch_arena, .{
            .state = .{
                .num_gdn_layers = num_kda_layers,
                .num_v_heads = config.kda_num_heads,
                .head_k_dim = config.kda_head_dim,
                .head_v_dim = config.kda_head_dim,
            },
            .conv_f16_per_layer = kda_conv_f16_per_layer,
            .max_snapshots = serial_snap_slots,
        })
    else
        null;
    var serial_qwen4_ple_snap_off: u64 = 0;
    var serial_qwen4_ple_snap_slots: u8 = 0;
    if (serial_snap_slots > 0 and has_qwen4_ple and qwen4_ple_snap_slot_bytes > 0) {
        const ple_snap_bytes = try page.alignUp(qwen4_ple_snap_slot_bytes * @as(usize, serial_snap_slots));
        const ple_snap_raw = try scratch_arena.allocPages(ple_snap_bytes);
        @memset(ple_snap_raw, 0);
        serial_qwen4_ple_snap_off = scratch_arena.offsetOf(ple_snap_raw.ptr);
        serial_qwen4_ple_snap_slots = serial_snap_slots;
    }

    const out_tok_raw = try scratch_arena.allocAligned(logits_cap * 4, 64);
    const logits_raw = try scratch_arena.allocAligned(logits_cap * config.vocab_size * 2, 64);
    const topk_raw = try scratch_arena.allocAligned(@as(usize, max_m) * moe.MAX_TOP_K * @sizeOf(moe.TopKCandidate), 64);
    const acc_top_raw = try scratch_arena.allocAligned(feat_cap * h * 2, 64);
    var acc_top_hc_host: []f16 = &.{};
    var acc_top_hc_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    if (has_qwen4_hc and options.enable_feature_taps) {
        const acc_top_hc_raw = try scratch_arena.allocAligned(feat_cap * 4 * h * 2, 64);
        @memset(acc_top_hc_raw, 0);
        acc_top_hc_host = @alignCast(std.mem.bytesAsSlice(f16, acc_top_hc_raw[0 .. feat_cap * 4 * h * 2]));
        acc_top_hc_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(acc_top_hc_raw.ptr) };
    }
    const acc_aux_raw = try scratch_arena.allocAligned(feat_cap * 3 * h * 2, 64);
    @memset(acc_aux_raw, 0);
    const layer_sched_hdr_raw = try scratch_arena.allocAligned(@as(usize, config.num_hidden_layers) * 64, 64);
    @memset(layer_sched_hdr_raw, 0);
    // `--dump-router-trace` (`qwen4`/non-`M82`): per-layer 64 B capture slots,
    // same GPU-visible wired arena as the schedule headers — zero hot-path
    // allocation, host-readable after frame completion.
    var router_trace_raw: []u8 = &.{};
    var router_trace_off: u64 = 0;
    var router_trace_host: []u32 = &.{};
    var router_trace_valid: []bool = &.{};
    errdefer if (router_trace_valid.len > 0) allocator.free(router_trace_valid);
    if (options.enable_router_trace and config.num_experts > 0) {
        router_trace_raw = try scratch_arena.allocAligned(@as(usize, config.num_hidden_layers) * 64, 64);
        @memset(router_trace_raw, 0);
        router_trace_off = scratch_arena.offsetOf(router_trace_raw.ptr);
        router_trace_host = @alignCast(std.mem.bytesAsSlice(u32, router_trace_raw));
        router_trace_valid = try allocator.alloc(bool, @intCast(config.num_hidden_layers));
        @memset(router_trace_valid, false);
    }

    // `bench-a2` cross-layer predictor validation (`qwen4`/non-`M82`): per-layer
    // fp16 capture slots for the MoE router input (`x_norm` row 0), same wired
    // arena discipline as the router-trace slots — host-readable after frame
    // completion, zero hot-path allocation.
    var hidden_capture_off: u64 = 0;
    var hidden_capture_host: []f16 = &.{};
    var hidden_capture_valid: []bool = &.{};
    errdefer if (hidden_capture_valid.len > 0) allocator.free(hidden_capture_valid);
    if ((options.enable_hidden_capture or options.xlp_path != null) and config.num_experts > 0) {
        const cap_bytes: usize = @as(usize, config.num_hidden_layers) * @as(usize, h) * @sizeOf(f16);
        const cap_raw = try scratch_arena.allocAligned(cap_bytes, 64);
        @memset(cap_raw, 0);
        hidden_capture_off = scratch_arena.offsetOf(cap_raw.ptr);
        hidden_capture_host = @alignCast(std.mem.bytesAsSlice(f16, cap_raw));
        hidden_capture_valid = try allocator.alloc(bool, @intCast(config.num_hidden_layers));
        @memset(hidden_capture_valid, false);
    }

    var dflare_taps_gpu_off: u64 = 0;
    var dflare_tap_gpu_binds: [dflare_dfly.MAX_TARGET_TAPS]metal.BufferBinding = @splat(.{ .buffer = scratch_buf, .offset = 0 });
    var dflare_ctx_hist_off: u64 = 0;
    var dflare_tap_storage: []f32 = &.{};
    errdefer if (dflare_tap_storage.len > 0) allocator.free(dflare_tap_storage);
    var dflare_tap_slices: [dflare_dfly.MAX_TARGET_TAPS][]const f32 = @splat(&.{});
    if (dflare_tap_count > 0) {
        const tap_slot_bytes: u64 = @as(u64, max_m) * h * @sizeOf(f16);
        const taps_raw = try scratch_arena.allocAligned(@as(usize, dflare_tap_count) * @as(usize, @intCast(tap_slot_bytes)), 64);
        @memset(taps_raw, 0);
        dflare_taps_gpu_off = scratch_arena.offsetOf(taps_raw.ptr);
        for (0..dflare_tap_count) |ti| {
            dflare_tap_gpu_binds[ti] = .{
                .buffer = scratch_buf,
                .offset = dflare_taps_gpu_off + @as(u64, ti) * tap_slot_bytes,
            };
        }
        if (dflare_ctx_hist_cap > 0) {
            const hist_bytes = @as(usize, dflare_ctx_hist_cap) * dflare_tap_count * h * @sizeOf(f16);
            const hist_raw = try scratch_arena.allocAligned(hist_bytes, 64);
            @memset(hist_raw, 0);
            dflare_ctx_hist_off = scratch_arena.offsetOf(hist_raw.ptr);
        }
        dflare_tap_storage = try allocator.alloc(f32, @as(usize, dflare_tap_count) * h);
        @memset(dflare_tap_storage, 0.0);
        for (0..dflare_tap_count) |ti| {
            dflare_tap_slices[ti] = dflare_tap_storage[ti * h ..][0..h];
        }
    }

    // --- 4. Initialize optional ColdRuntime (`C3`-`C5`) ---
    var cold_rt: ?*ColdRuntime = null;
    errdefer if (cold_rt) |crt| {
        graph_predictor.settleAneInflight(crt);
        if (crt.ane_predictor) |pred| {
            pred.deinit(allocator);
            crt.ane_predictor = null;
        }
        if (crt.xlp) |xp| {
            xp.deinit(allocator);
            crt.xlp = null;
        }
        if (crt.cold_masks_by_layer.len > 0) allocator.free(crt.cold_masks_by_layer);
        allocator.free(crt.r0_selected);
        crt.expert_cache.deinit(allocator);
        crt.reader.deinit(allocator);
        crt.pool.deinit();
        if (crt.sidecar_file) |*sf| sf.close(allocator);
        if (crt.amf_file) |*f| f.close(allocator);
        allocator.destroy(crt);
    };
    if (!has_any_cold and options.cold_media_path != null) {
        std.debug.print("cold-media: --cold-media given but the model has no cold experts\n", .{});
        return error.InvalidConfig;
    }
    if (has_any_cold) {
        const crt = try allocator.create(ColdRuntime);
        errdefer allocator.destroy(crt);
        var pool = try cache_mod.ExpertSlotPool.initMultiClassFromArena(&weight_shards[0].arena, weight_shards[0].buffer, cold_multi_spec);
        errdefer pool.deinit();
        var reader = try aio.AsyncExpertReader.init(allocator, .{
            .backend = options.io_backend,
            .max_inflight = aio.MAX_INFLIGHT,
            .worker_count = aio.defaultEcoreWorkers(),
        });
        errdefer reader.deinit(allocator);
        var cold_amf = try amf.AmfFile.open(allocator, source.file.path);
        errdefer cold_amf.close(allocator);
        // M9.12 (ADR-0030): optional fast-media sidecar. The container is
        // validated by `AmfFile.open` (header/directory CRC + geometry); the
        // derived `coldmap-v1` manifest is then bound to the base file's
        // identity — any mismatch is a hard, fail-closed load error.
        var sidecar_amf: ?amf.AmfFile = null;
        errdefer if (sidecar_amf) |*sf| sf.close(allocator);
        var coldmap_identity: ?cold_media.ColdmapIdentity = null;
        defer if (coldmap_identity) |*ci| ci.deinit(allocator);
        if (options.cold_media_path) |cm_path| {
            var sf = try amf.AmfFile.open(allocator, cm_path);
            errdefer sf.close(allocator);
            var cm_buf: [std.fs.max_path_bytes]u8 = undefined;
            const cm_derived = cold_media.deriveColdmapPath(cm_path, &cm_buf) catch return error.InvalidConfig;
            const base_hdr = cold_amf.parsed.header;
            coldmap_identity = try cold_media.loadAndValidate(
                allocator,
                cm_derived,
                cold_amf.parsed.modelId(),
                cold_amf.parsed.file_size,
                base_hdr.header_crc32,
            );
            const ident = coldmap_identity.?;
            if (ident.tensor_count != sf.parsed.entries.len or ident.total_blob_bytes > sf.parsed.file_size) {
                return error.ColdMediaMismatch;
            }
            std.debug.print("cold-media: sidecar {s} validated ({d} tensors, identity bound to {s})\n", .{ cm_path, sf.parsed.entries.len, cold_amf.parsed.modelId() });
            sidecar_amf = sf;
        }
        const r0_max_m: usize = @max(@as(usize, max_m), @as(usize, wide_prefill_max_tokens));
        const r0_len: usize = @as(usize, config.num_hidden_layers) * r0_max_m * config.maxLayerTopK();
        const r0_selected = try allocator.alloc(u16, r0_len);
        errdefer allocator.free(r0_selected);
        @memset(r0_selected, 0);
        // `A2` ANE predictor cold-identity masks: filled per expert during
        // registration below; prefetch candidates are intersected against
        // these at drain time so hot experts never waste NVMe queue depth.
        const cold_masks = try allocator.alloc(tree_mod.ExpertBitset, @intCast(config.num_hidden_layers));
        errdefer allocator.free(cold_masks);
        for (cold_masks) |*cm| cm.* = tree_mod.ExpertBitset.empty();
        crt.* = .{
            .pool = pool,
            .reader = reader,
            .expert_cache = undefined,
            .amf_file = cold_amf,
            .sidecar_file = sidecar_amf,
            .slot_count = cold_slot_count,
            .pending_frame_pins = false,
            .r0_selected = r0_selected,
            .cold_masks_by_layer = cold_masks,
            .ane_admit_ranks = ane_admit_ranks,
        };
        const decay_interval: u64 = @max(
            @as(u64, 1024),
            @as(u64, config.num_hidden_layers) * @as(u64, config.maxLayerTopK()) * 64,
        );
        crt.expert_cache = try cache_mod.ExpertCache.init(allocator, &crt.pool, &crt.reader, .{
            .num_layers = @intCast(config.num_hidden_layers),
            .num_experts = @intCast(config.num_experts),
            .decay_interval = decay_interval,
            .min_probation_slots = config.maxLayerTopK(),
        });
        cold_rt = crt;
        sidecar_amf = null; // ownership transferred; the cold_rt errdefer owns the close now
    }

    // --- 5. Bind per-layer weights, KV tiles/rings, and MoE expert tables ---
    const gqa_kv_tiles = if (num_gqa_layers > 0)
        try allocator.alloc(metal.KvTile, @as(usize, num_gqa_layers) * gqa_num_tiles * 2)
    else
        try allocator.alloc(metal.KvTile, 0);
    var active_kv_wired_bytes: u64 = 0;
    var gqa_tiles_built: usize = 0;
    errdefer {
        if (gqa_tiles_built > 0) {
            compute.removeTilesResident(gqa_kv_tiles[0..gqa_tiles_built]) catch |err| {
                std.debug.panic("removeTilesResident failed during GraphModel errdefer: {}", .{err});
            };
            for (0..gqa_tiles_built) |ti| gqa_kv_tiles[ti].close();
        }
        allocator.free(gqa_kv_tiles);
    }

    const layers = try allocator.alloc(GraphLayerWeights, if (config.m82_family != .none) 0 else config.num_hidden_layers);
    var layers_built: usize = 0;
    errdefer {
        for (0..layers_built) |li| {
            switch (layers[li].attn) {
                .qsa => |*qsa| {
                    qsa.kv_ring.removeResident(compute) catch |err| {
                        std.debug.panic("QSA kv_ring.removeResident failed during errdefer: {}", .{err});
                    };
                    qsa.kv_ring.deinit(allocator);
                },
                .swa => |*swa| {
                    swa.kv_ring.removeResident(compute) catch |err| {
                        std.debug.panic("SWA kv_ring.removeResident failed during errdefer: {}", .{err});
                    };
                    swa.kv_ring.deinit(allocator);
                },
                .mla_csa2 => |*mla| {
                    if (mla.w_uk_t_heads.len > 0) allocator.free(mla.w_uk_t_heads);
                    if (mla.w_uv_heads.len > 0) allocator.free(mla.w_uv_heads);
                },
                .mla_dsa => |*mla| {
                    if (mla.w_uk_t_heads.len > 0) allocator.free(mla.w_uk_t_heads);
                    if (mla.w_uv_heads.len > 0) allocator.free(mla.w_uv_heads);
                },
                .ds_v41_mla => |*ds| {
                    if (ds.wo_a_groups.len > 0) allocator.free(ds.wo_a_groups);
                },
                else => {},
            }
            if (layers[li].expert_sources.len > 0) allocator.free(layers[li].expert_sources);
        }
        allocator.free(layers);
    }

    var gdn_cursor: u32 = 0;
    var qsa_cursor: u32 = 0;
    var gqa_cursor: u32 = 0;
    var swa_cursor: u32 = 0;
    var mla_cursor: u32 = 0;
    var mla_full_cursor: u32 = 0;
    var kda_cursor: u32 = 0;
    var mla_dsa_cursor: u32 = 0;
    var dsa_full_cursor: u32 = 0;
    var ds_cursor: u32 = 0;
    var cur_kv_owner_slot: u32 = 0;
    var cur_kv_owner_layer: usize = 0;
    var cur_idx_owner_layer: usize = 0;
    var name_buf: [160]u8 = undefined;
    var single_expert_bytes: u64 = 0;
    var total_layers_non_expert_bytes: u64 = 0;
    var total_layers_static_bytes: u64 = 0;

    var m82_runtime: ?*m82_rt.M82Runtime = null;
    errdefer if (m82_runtime) |rt| rt.deinit(allocator, compute);
    if (config.m82_family != .none) {
        const amf_path_opt: ?[:0]const u8 = switch (source) {
            .file => |f| f.path,
            .bytes => null,
        };
        m82_runtime = try m82_rt.M82Runtime.load(allocator, .{
            .source = &source,
            .amf_path = amf_path_opt,
            .config = &config,
            .device = device,
            .library = library,
            .compute = compute,
            .weight_shards = weight_shards,
            .entry_shard = entry_shard,
            .entry_offsets = entry_offsets,
            .entry_slices = entry_slices,
            .entry_base_ptr = entry_base_ptr,
            .max_seq_len = options.max_seq_len,
            .max_tree_nodes = max_m,
            .chunk_tokens = options.chunk_tokens,
            .wired_budget = wired_budget,
            .cold_slot_count = options.cold_slot_count,
            .cold_expert_min_weight = options.cold_expert_min_weight,
            .use_sme2_controllers = options.use_sme2_controllers,
            .enable_router_trace = options.enable_router_trace,
        });
        total_wired_bytes += m82_runtime.?.totalWiredBytes();
    }

    for (0..layers.len) |l| {
        var qwen4_hc_w: ?Qwen4HcLayerWeights = null;
        if (has_qwen4_hc) {
            const bindQwen4HcSub = struct {
                fn call(
                    src: AmfSource,
                    wshards: []const WeightShard,
                    eshard: []const u16,
                    eoffs: []const u64,
                    eslices: []const []u8,
                    ebase: usize,
                    layer_idx: usize,
                    sub_name: []const u8,
                    hid: u32,
                    lr: u32,
                ) GraphLoadError!Qwen4HcSublayerWeights {
                    var nb: [128]u8 = undefined;
                    const n_nm = std.fmt.bufPrint(&nb, "layers.{d}.{s}.hc_norm.weight", .{ layer_idx, sub_name }) catch unreachable;
                    const hc_n = try bindNorm(src, wshards, eshard, eoffs, eslices, ebase, n_nm, 4 * hid);
                    const dn_nm = std.fmt.bufPrint(&nb, "layers.{d}.{s}.in_mix_dn", .{ layer_idx, sub_name }) catch unreachable;
                    const dn_p = try bindLinear(src, wshards, eshard, eoffs, eslices, ebase, dn_nm, lr, 4 * hid);
                    const up_nm = std.fmt.bufPrint(&nb, "layers.{d}.{s}.in_mix_up", .{ layer_idx, sub_name }) catch unreachable;
                    const up_p = try bindLinear(src, wshards, eshard, eoffs, eslices, ebase, up_nm, 4 * hid, lr);
                    const inj_nm = std.fmt.bufPrint(&nb, "layers.{d}.{s}.blk_inj", .{ layer_idx, sub_name }) catch unreachable;
                    const inj_p = try bindLinear(src, wshards, eshard, eoffs, eslices, ebase, inj_nm, 4, 4 * hid);
                    return .{ .hc_norm = hc_n, .in_mix_dn = dn_p, .in_mix_up = up_p, .blk_inj = inj_p };
                }
            }.call;
            const a_hc = try bindQwen4HcSub(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, l, "attn_hc", h, qwen4_hc_lowrank);
            const m_hc = try bindQwen4HcSub(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, l, "mlp_hc", h, qwen4_hc_lowrank);
            qwen4_hc_w = .{ .attn = a_hc, .mlp = m_hc };
            total_layers_non_expert_bytes += a_hc.in_mix_dn.alg_bytes + a_hc.in_mix_up.alg_bytes + a_hc.blk_inj.?.alg_bytes +
                m_hc.in_mix_dn.alg_bytes + m_hc.in_mix_up.alg_bytes + m_hc.blk_inj.?.alg_bytes;
        }

        const in_ln_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.input_layernorm.weight", .{l}) catch unreachable;
        var has_in_ln = true;
        const in_ln = if (source.find(in_ln_nm) != null)
            try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, in_ln_nm, h)
        else blk_inln: {
            const alt_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn_norm.weight", .{l}) catch unreachable;
            if (source.find(alt_nm) != null) {
                break :blk_inln try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, alt_nm, h);
            }
            if (qwen4_hc_w) |qhc| {
                has_in_ln = false;
                break :blk_inln qhc.attn.hc_norm;
            }
            return error.MissingTensor;
        };
        const post_ln_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{l}) catch unreachable;
        var has_post_ln = true;
        const post_ln = if (source.find(post_ln_nm) != null)
            try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, post_ln_nm, h)
        else blk_postln: {
            const alt_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ffn_norm.weight", .{l}) catch unreachable;
            if (source.find(alt_nm) != null) {
                break :blk_postln try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, alt_nm, h);
            }
            if (qwen4_hc_w) |qhc| {
                has_post_ln = false;
                break :blk_postln qhc.mlp.hc_norm;
            }
            return error.MissingTensor;
        };

        var qwen4_ple_w: ?Qwen4PleLayerWeights = null;
        {
            const pkp_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ple.key_proj", .{l}) catch unreachable;
            if (source.findWithWeight(pkp_nm)) |pkp_e| {
                const ple_in_d = pkp_e.shape[1];
                const kp_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, pkp_nm, 4 * h, ple_in_d);
                const vp_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ple.value_proj", .{l}) catch unreachable;
                const vp_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, vp_nm, h, ple_in_d);
                const nk_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ple.norm_key.weight", .{l}) catch unreachable;
                const nk = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, nk_nm, 4 * h);
                const nq_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ple.norm_query.weight", .{l}) catch unreachable;
                const nq = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, nq_nm, 4 * h);
                const nc_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ple.norm_conv.weight", .{l}) catch unreachable;
                const nc = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, nc_nm, 4 * h);
                const cw_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ple.conv1d.weight", .{l}) catch unreachable;
                const cwe = source.find(cw_nm) orelse return error.MissingTensor;
                const cw_idx = entryIndexOf(entry_base_ptr, cwe);
                const cw_dt = amfToScalarDType(try cwe.dataType()) orelse return error.UnsupportedDType;
                const conv_k: u32 = @max(@as(u32, 1), cwe.shape[1]);
                const dilation: u32 = @max(@as(u32, 1), config.ple_number_of_conv_states);
                const state_len: u32 = (conv_k -| 1) * dilation;

                var lmult: [ple_mod.PLE_MAX_NGRAM_SIZE]u64 = @splat(0);
                var mult_len: usize = 0;
                const lm_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ple.layer_mult", .{l}) catch unreachable;
                if (source.find(lm_nm)) |lme| {
                    const lm_idx = entryIndexOf(entry_base_ptr, lme);
                    mult_len = @min(lme.shape[0], ple_mod.PLE_MAX_NGRAM_SIZE);
                    try ple_mod.unpackU32PairsToU64(entry_slices[lm_idx], lmult[0..mult_len]);
                }
                var noff: [ple_mod.PLE_MAX_NGRAM_HEADS]u64 = @splat(0);
                var nvoc: [ple_mod.PLE_MAX_NGRAM_HEADS]u64 = @splat(0);
                var n_heads_ple: usize = 0;
                const no_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ple.ngram_offsets", .{l}) catch unreachable;
                if (source.find(no_nm)) |noe| {
                    const no_idx = entryIndexOf(entry_base_ptr, noe);
                    n_heads_ple = @min(noe.shape[0], ple_mod.PLE_MAX_NGRAM_HEADS);
                    try ple_mod.unpackU32PairsToU64(entry_slices[no_idx], noff[0..n_heads_ple]);
                }
                const nv_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ple.ngram_vocabs", .{l}) catch unreachable;
                if (source.find(nv_nm)) |nve| {
                    const nv_idx = entryIndexOf(entry_base_ptr, nve);
                    const nv_n = @min(nve.shape[0], ple_mod.PLE_MAX_NGRAM_HEADS);
                    try ple_mod.unpackU32PairsToU64(entry_slices[nv_idx], nvoc[0..nv_n]);
                    if (n_heads_ple == 0) n_heads_ple = nv_n;
                }
                const pcs_raw = try scratch_arena.allocAligned(@as(usize, @max(state_len, 1)) * 4 * h * 2, 64);
                @memset(pcs_raw, 0);
                const ptg_raw = try tr_arena.allocAligned(@as(usize, max_m) * 4 * h * 2, 64);
                @memset(ptg_raw, 0);
                qwen4_ple_w = .{
                    .key_proj = kp_p,
                    .value_proj = vp_p,
                    .norm_key = nk,
                    .norm_query = nq,
                    .norm_conv = nc,
                    .conv1d_w = .{ .buffer = weight_shards[entry_shard[cw_idx]].buffer, .offset = entry_offsets[cw_idx] },
                    .conv1d_dtype = cw_dt,
                    .conv_k = conv_k,
                    .dilation = dilation,
                    .state_len = state_len,
                    .layer_mult = lmult,
                    .mult_len = mult_len,
                    .ngram_offsets = noff,
                    .ngram_vocabs = nvoc,
                    .num_heads = n_heads_ple,
                    .ple_in_dim = ple_in_d,
                    .conv_state_off = scratch_arena.offsetOf(pcs_raw.ptr),
                    .tree_gv_norm_off = scratch_arena.offsetOf(ptg_raw.ptr),
                };
                total_layers_non_expert_bytes += kp_p.alg_bytes + vp_p.alg_bytes + cwe.blob_bytes;
            }
        }

        var ds_engram_w: ?DsV41EngramLayerWeights = null;
        {
            const ew_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.engram.wkv", .{l}) catch unreachable;
            if (source.findWithWeight(ew_nm)) |ewe| {
                const wkv_n = ewe.shape[0];
                const wkv_k = ewe.shape[1];
                const wkv_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, ew_nm, wkv_n, wkv_k);
                const eq_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.engram.q_weight", .{l}) catch unreachable;
                const eqe = source.findWithWeight(eq_nm) orelse return error.MissingTensor;
                const eq_idx = entryIndexOf(entry_base_ptr, eqe);
                const ek_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.engram.k_weight", .{l}) catch unreachable;
                const eke = source.findWithWeight(ek_nm) orelse return error.MissingTensor;
                const ek_idx = entryIndexOf(entry_base_ptr, eke);
                const qk_dt = amfToScalarDType(try eqe.dataType()) orelse return error.UnsupportedDType;
                ds_engram_w = .{
                    .wkv = wkv_p,
                    .q_weight = .{ .buffer = weight_shards[entry_shard[eq_idx]].buffer, .offset = entry_offsets[eq_idx] },
                    .k_weight = .{ .buffer = weight_shards[entry_shard[ek_idx]].buffer, .offset = entry_offsets[ek_idx] },
                    .qk_dtype = qk_dt,
                    .k_dim = if (eke.shape[1] > 0) eke.shape[1] else eke.shape[0],
                    .emb_dim = wkv_k,
                    .wkv_out_dim = wkv_n,
                };
                total_layers_non_expert_bytes += wkv_p.alg_bytes + eqe.blob_bytes + eke.blob_bytes;
            }
        }

        var gr_w: ?GrLayerWeights = null;
        if (!has_qwen4_hc and config.axes.residual_kind == .gated_4branch) {
            const r_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.gr.read_gate.weight", .{l}) catch unreachable;
            const re = source.find(r_nm) orelse return error.MissingTensor;
            const r_idx = entryIndexOf(entry_base_ptr, re);
            const w_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.gr.write_gate.weight", .{l}) catch unreachable;
            const we = source.find(w_nm) orelse return error.MissingTensor;
            const w_idx = entryIndexOf(entry_base_ptr, we);
            const d_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.gr.decay_gate.weight", .{l}) catch unreachable;
            const de = source.find(d_nm) orelse return error.MissingTensor;
            const d_idx = entryIndexOf(entry_base_ptr, de);
            const gdt: quant.FloatDType = if ((try re.dataType()) == .bf16) .bf16 else .f16;
            gr_w = .{
                .read_gate = .{ .buffer = weight_shards[entry_shard[r_idx]].buffer, .offset = entry_offsets[r_idx] },
                .write_gate = .{ .buffer = weight_shards[entry_shard[w_idx]].buffer, .offset = entry_offsets[w_idx] },
                .decay_gate = .{ .buffer = weight_shards[entry_shard[d_idx]].buffer, .offset = entry_offsets[d_idx] },
                .dtype = gdt,
            };
            total_layers_non_expert_bytes += 3 * 4 * @as(u64, h) * 2;
        }

        var mhc_w: ?MhcLayerWeights = null;
        if (!uses_mhc_s20 and config.axes.residual_kind == .mhc_single_pass) {
            const s_cnt: usize = config.mhc_num_streams;
            const hp_raw = try scratch_arena.allocAligned(s_cnt * 4, 64);
            const hpo_raw = try scratch_arena.allocAligned(s_cnt * 4, 64);
            const hr_raw = try scratch_arena.allocAligned(s_cnt * s_cnt * 4, 64);
            const hp_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, hp_raw[0 .. s_cnt * 4]));
            const hpo_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, hpo_raw[0 .. s_cnt * 4]));
            const hr_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, hr_raw[0 .. s_cnt * s_cnt * 4]));

            const pre_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mhc.pre_mix.weight", .{l}) catch unreachable;
            if (source.find(pre_nm)) |pre_e| {
                const pre_idx = entryIndexOf(entry_base_ptr, pre_e);
                const post_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mhc.post_mix.weight", .{l}) catch unreachable;
                const post_e = source.find(post_nm) orelse return error.MissingTensor;
                const post_idx = entryIndexOf(entry_base_ptr, post_e);
                const res_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mhc.res_mix.weight", .{l}) catch unreachable;
                const res_e = source.find(res_nm) orelse return error.MissingTensor;
                const res_idx = entryIndexOf(entry_base_ptr, res_e);

                const pre_dt = try pre_e.dataType();
                const post_dt = try post_e.dataType();
                const res_dt = try res_e.dataType();
                const inv_sqrt_h: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(h)));
                for (0..s_cnt) |s| {
                    var sum_pre: f32 = 0.0;
                    var sum_post: f32 = 0.0;
                    for (0..h) |d| {
                        sum_pre += readFloatElem(entry_slices[pre_idx], pre_dt, s * h + d);
                        sum_post += readFloatElem(entry_slices[post_idx], post_dt, s * h + d);
                    }
                    hp_f32[s] = sum_pre * inv_sqrt_h;
                    hpo_f32[s] = sum_post * inv_sqrt_h;
                }
                for (0..s_cnt * s_cnt) |k| {
                    hr_f32[k] = readFloatElem(entry_slices[res_idx], res_dt, k);
                }
            } else {
                // Synth `deepseek41-real-hf-synth` compact `hc_{attn,ffn}_{fn,base,scale}` layout.
                const afn_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.hc_attn_fn", .{l}) catch unreachable;
                const afn_e = source.findWithWeight(afn_nm) orelse return error.MissingTensor;
                const afn_idx = entryIndexOf(entry_base_ptr, afn_e);
                const afn_dt = try afn_e.dataType();
                const ffn_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.hc_ffn_fn", .{l}) catch unreachable;
                const ffn_e = source.findWithWeight(ffn_nm) orelse return error.MissingTensor;
                const ffn_idx = entryIndexOf(entry_base_ptr, ffn_e);
                const ffn_dt = try ffn_e.dataType();
                const ab_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.hc_attn_base", .{l}) catch unreachable;
                const ab_e = source.find(ab_nm) orelse return error.MissingTensor;
                const ab_idx = entryIndexOf(entry_base_ptr, ab_e);
                const ab_dt = try ab_e.dataType();
                const inv_sqrt_h: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(h)));
                for (0..s_cnt) |s| {
                    var sum_a: f32 = 0.0;
                    var sum_f: f32 = 0.0;
                    for (0..h) |d| {
                        sum_a += readFloatElem(entry_slices[afn_idx], afn_dt, d * s_cnt + s);
                        sum_f += readFloatElem(entry_slices[ffn_idx], ffn_dt, d * s_cnt + s);
                    }
                    hp_f32[s] = sum_a * inv_sqrt_h;
                    hpo_f32[s] = sum_f * inv_sqrt_h;
                }
                for (0..s_cnt * s_cnt) |k| {
                    hr_f32[k] = readFloatElem(entry_slices[ab_idx], ab_dt, k);
                }
            }
            mhc_w = .{
                .h_pre_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(hp_raw.ptr) },
                .h_post_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(hpo_raw.ptr) },
                .h_res_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(hr_raw.ptr) },
            };
            total_layers_non_expert_bytes += (2 * s_cnt * @as(u64, h) + s_cnt * s_cnt) * 2;
        }

        var mhc_s20_w: ?MhcSinkhornLayerWeights = null;
        if (uses_mhc_s20) {
            const bindMhcSub = struct {
                fn call(
                    src: AmfSource,
                    wshards: []const WeightShard,
                    eshard: []const u16,
                    eoffs: []const u64,
                    eslices: []const []const u8,
                    ebase: usize,
                    s_arena: *arena_mod.WiredArena,
                    s_buf: metal.Buffer,
                    layer_idx: usize,
                    sub_name: []const u8,
                ) GraphLoadError!MhcSinkhornSublayerWeights {
                    var nb: [128]u8 = undefined;
                    const fn_nm = std.fmt.bufPrint(&nb, "layers.{d}.hc_{s}_fn", .{ layer_idx, sub_name }) catch unreachable;
                    const fn_e = src.findWithWeight(fn_nm) orelse return error.MissingTensor;
                    const fn_idx = entryIndexOf(ebase, fn_e);
                    const fn_dt = amfToScalarDType(try fn_e.dataType()) orelse return error.UnsupportedDType;

                    const base_nm = std.fmt.bufPrint(&nb, "layers.{d}.hc_{s}_base", .{ layer_idx, sub_name }) catch unreachable;
                    const base_e = src.find(base_nm) orelse return error.MissingTensor;
                    const base_idx = entryIndexOf(ebase, base_e);
                    const base_dt = try base_e.dataType();
                    const base_bind: metal.BufferBinding = if (base_dt == .f32)
                        .{ .buffer = wshards[eshard[base_idx]].buffer, .offset = eoffs[base_idx] }
                    else blk_b: {
                        const b_raw = try s_arena.allocAligned(24 * 4, 64);
                        const b_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, b_raw[0 .. 24 * 4]));
                        for (0..24) |i| b_f32[i] = readFloatElem(eslices[base_idx], base_dt, i);
                        break :blk_b .{ .buffer = s_buf, .offset = s_arena.offsetOf(b_raw.ptr) };
                    };

                    const scale_nm = std.fmt.bufPrint(&nb, "layers.{d}.hc_{s}_scale", .{ layer_idx, sub_name }) catch unreachable;
                    const scale_e = src.find(scale_nm) orelse return error.MissingTensor;
                    const scale_idx = entryIndexOf(ebase, scale_e);
                    const scale_dt = try scale_e.dataType();
                    const scale_bind: metal.BufferBinding = if (scale_dt == .f32)
                        .{ .buffer = wshards[eshard[scale_idx]].buffer, .offset = eoffs[scale_idx] }
                    else blk_s: {
                        const sc_raw = try s_arena.allocAligned(3 * 4, 64);
                        const sc_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, sc_raw[0 .. 3 * 4]));
                        for (0..3) |i| sc_f32[i] = readFloatElem(eslices[scale_idx], scale_dt, i);
                        break :blk_s .{ .buffer = s_buf, .offset = s_arena.offsetOf(sc_raw.ptr) };
                    };

                    return .{
                        .fn_w = .{ .buffer = wshards[eshard[fn_idx]].buffer, .offset = eoffs[fn_idx] },
                        .fn_dtype = fn_dt,
                        .base_f32 = base_bind,
                        .scale_f32 = scale_bind,
                    };
                }
            }.call;
            const attn_sub = try bindMhcSub(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, &scratch_arena, scratch_buf, l, "attn");
            const ffn_sub = try bindMhcSub(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, &scratch_arena, scratch_buf, l, "ffn");
            mhc_s20_w = .{ .attn = attn_sub, .ffn = ffn_sub };
            total_layers_non_expert_bytes += 2 * (24 * 4 * @as(u64, h) * 2 + 27 * 4);
        }

        var attn_union: LayerAttention = undefined;
        var layer_attn_bytes: u64 = 0;
        switch (config.axes.layer_attention_kinds[l]) {
            .gated_deltanet => {
                const qk_d = config.gdnQkDim();
                const v_d = config.gdnVDim();
                const q_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.q_proj", .{l}) catch unreachable;
                const q_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, q_nm, qk_d, h);
                const k_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.k_proj", .{l}) catch unreachable;
                const k_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, k_nm, qk_d, h);
                const v_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.v_proj", .{l}) catch unreachable;
                const v_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, v_nm, v_d, h);
                const g_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.g_proj", .{l}) catch unreachable;
                const g_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, g_nm, v_d, h);
                const o_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.o_proj", .{l}) catch unreachable;
                const o_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, o_nm, h, v_d);

                const a_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.a_proj.weight", .{l}) catch unreachable;
                const ae = source.find(a_nm) orelse return error.MissingTensor;
                const a_idx = entryIndexOf(entry_base_ptr, ae);
                const b_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.b_proj.weight", .{l}) catch unreachable;
                const be = source.find(b_nm) orelse return error.MissingTensor;
                const b_idx = entryIndexOf(entry_base_ptr, be);
                const al_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.A_log", .{l}) catch unreachable;
                const ale = source.find(al_nm) orelse return error.MissingTensor;
                const al_idx = entryIndexOf(entry_base_ptr, ale);
                const dt_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.dt_bias", .{l}) catch unreachable;
                const dte = source.find(dt_nm) orelse return error.MissingTensor;
                const dt_idx = entryIndexOf(entry_base_ptr, dte);

                var conv_w: ?metal.BufferBinding = null;
                var conv_k: u32 = 0;
                const cw_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.conv1d.weight", .{l}) catch unreachable;
                if (source.find(cw_nm)) |cwe| {
                    const cw_idx = entryIndexOf(entry_base_ptr, cwe);
                    conv_w = .{ .buffer = weight_shards[entry_shard[cw_idx]].buffer, .offset = entry_offsets[cw_idx] };
                    conv_k = @intCast(cwe.shape[1]);
                }
                const norm_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.linear_attn.norm.weight", .{l}) catch unreachable;
                const out_norm: ?qwen3.NormBinding = if (source.find(norm_nm) != null)
                    try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, norm_nm, config.linear_value_head_dim)
                else
                    null;

                const tk_r = try tr_arena.allocAligned(@as(usize, max_m) * qk_d * 2, 64);
                const tv_r = try tr_arena.allocAligned(@as(usize, max_m) * v_d * 2, 64);
                const tg_r = try tr_arena.allocAligned(@as(usize, max_m) * config.linear_num_value_heads * 4, 64);
                const tb_r = try tr_arena.allocAligned(@as(usize, max_m) * config.linear_num_value_heads * 4, 64);
                const tqr_r = try tr_arena.allocAligned(@as(usize, max_m) * qk_d * 2, 64);
                const tkr_r = try tr_arena.allocAligned(@as(usize, max_m) * qk_d * 2, 64);
                const tvr_r = try tr_arena.allocAligned(@as(usize, max_m) * v_d * 2, 64);
                var wp_k_off: u64 = 0;
                var wp_v_off: u64 = 0;
                var wp_g_off: u64 = 0;
                var wp_beta_off: u64 = 0;
                var wp_q_raw_off: u64 = 0;
                if (wide_enabled and multi_loop) {
                    const wk_r = try wp_arena.allocAligned(w_cap * qk_d * 2, 64);
                    const wv_r = try wp_arena.allocAligned(w_cap * v_d * 2, 64);
                    const wg_r = try wp_arena.allocAligned(w_cap * config.linear_num_value_heads * 4, 64);
                    const wb_r = try wp_arena.allocAligned(w_cap * config.linear_num_value_heads * 4, 64);
                    const wqr_r = try wp_arena.allocAligned(w_cap * qk_d * 2, 64);
                    wp_k_off = scratch_arena.offsetOf(wk_r.ptr);
                    wp_v_off = scratch_arena.offsetOf(wv_r.ptr);
                    wp_g_off = scratch_arena.offsetOf(wg_r.ptr);
                    wp_beta_off = scratch_arena.offsetOf(wb_r.ptr);
                    wp_q_raw_off = scratch_arena.offsetOf(wqr_r.ptr);
                }
                const conv_hist = if (conv_k > 1) conv_k - 1 else 1;
                const conv_d = 2 * qk_d + v_d;
                const cs_off: u64 = if (gdn_conv_contig_ok and conv_hist <= gdn_conv_hist and gdn_conv_layer_stride_bytes > 0)
                    gdn_conv_base_off + @as(u64, gdn_cursor) * @as(u64, @intCast(gdn_conv_layer_stride_bytes))
                else blk_cs: {
                    gdn_conv_contig_ok = false;
                    const cs_r = try scratch_arena.allocAligned(@as(usize, conv_hist) * conv_d * 2, 64);
                    @memset(cs_r, 0);
                    break :blk_cs scratch_arena.offsetOf(cs_r.ptr);
                };
                const cst_r = try scratch_arena.allocAligned(@as(usize, conv_hist) * conv_d * 2, 64);
                @memset(cst_r, 0);

                attn_union = .{ .gdn = .{
                    .gdn_idx = gdn_cursor,
                    .q_proj = q_p,
                    .k_proj = k_p,
                    .v_proj = v_p,
                    .g_proj = g_p,
                    .o_proj = o_p,
                    .a_proj = .{ .buffer = weight_shards[entry_shard[a_idx]].buffer, .offset = entry_offsets[a_idx] },
                    .b_proj = .{ .buffer = weight_shards[entry_shard[b_idx]].buffer, .offset = entry_offsets[b_idx] },
                    .ab_dtype = if ((try ae.dataType()) == .bf16) .bf16 else .f16,
                    .a_log = .{ .buffer = weight_shards[entry_shard[al_idx]].buffer, .offset = entry_offsets[al_idx] },
                    .dt_bias = .{ .buffer = weight_shards[entry_shard[dt_idx]].buffer, .offset = entry_offsets[dt_idx] },
                    .conv1d_w = conv_w,
                    .conv_k = conv_k,
                    .out_norm = out_norm,
                    .tree_k_off = scratch_arena.offsetOf(tk_r.ptr),
                    .tree_v_off = scratch_arena.offsetOf(tv_r.ptr),
                    .tree_g_off = scratch_arena.offsetOf(tg_r.ptr),
                    .tree_beta_off = scratch_arena.offsetOf(tb_r.ptr),
                    .tree_q_raw_off = scratch_arena.offsetOf(tqr_r.ptr),
                    .tree_q_raw_host = std.mem.bytesAsSlice(f16, @as([]align(2) u8, @alignCast(tqr_r))),
                    .tree_k_raw_off = scratch_arena.offsetOf(tkr_r.ptr),
                    .tree_v_raw_off = scratch_arena.offsetOf(tvr_r.ptr),
                    .conv_state_off = cs_off,
                    .conv_state_tmp_off = scratch_arena.offsetOf(cst_r.ptr),
                    .wp_k_off = wp_k_off,
                    .wp_v_off = wp_v_off,
                    .wp_g_off = wp_g_off,
                    .wp_beta_off = wp_beta_off,
                    .wp_q_raw_off = wp_q_raw_off,
                } };
                gdn_cursor += 1;
                layer_attn_bytes = q_p.alg_bytes + k_p.alg_bytes + v_p.alg_bytes + g_p.alg_bytes + o_p.alg_bytes;
            },
            .qsa_sparse => {
                const q_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj", .{l}) catch unreachable;
                const q_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, q_nm, config.qDim(), h);
                const k_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj", .{l}) catch unreachable;
                const k_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, k_nm, config.kvDim(), h);
                const v_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj", .{l}) catch unreachable;
                const v_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, v_nm, config.kvDim(), h);
                const o_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj", .{l}) catch unreachable;
                const o_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, o_nm, h, config.qDim());

                const qn_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{l}) catch unreachable;
                const qn: ?qwen3.NormBinding = if (source.find(qn_nm) != null)
                    try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, qn_nm, config.head_dim)
                else
                    null;
                const kn_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{l}) catch unreachable;
                const kn: ?qwen3.NormBinding = if (source.find(kn_nm) != null)
                    try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, kn_nm, config.head_dim)
                else
                    null;

                var kv_ring = try hybrid.HybridKvRing.init(allocator, device, &scratch_arena, .{
                    .mode = qsa_ring_mode,
                    .num_kv_heads = config.num_key_value_heads,
                    .head_dim = config.head_dim,
                    .num_tiles = qsa_num_tiles,
                    .window_size_override = if (config.qsa_window_size > 0 and qsa_ring_mode == .sliding_window_128) config.qsa_window_size else null,
                });
                errdefer kv_ring.deinit(allocator);
                try kv_ring.makeResident(compute);
                for (kv_ring.k_tiles) |kt| {
                    const tb = (try kt.info()).allocBytes();
                    total_wired_bytes += tb;
                    active_kv_wired_bytes += tb;
                }
                for (kv_ring.v_tiles) |vt| {
                    const tb = (try vt.info()).allocBytes();
                    total_wired_bytes += tb;
                    active_kv_wired_bytes += tb;
                }

                var qsa_full_tbl_off: u64 = 0;
                var qsa_full_tbl_host: []attention.KvTilePair = &.{};
                var qsa_ret_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
                var qsa_ret_host: []u32 = &.{};
                const qsa_use_ret = (qsa_supports_retire and use_retired_q8);
                if (qsa_use_ret) {
                    const ft_raw = try scratch_arena.allocAligned(@as(usize, qsa_full_chunks) * @sizeOf(attention.KvTilePair), 64);
                    @memset(ft_raw, 0);
                    qsa_full_tbl_off = scratch_arena.offsetOf(ft_raw.ptr);
                    qsa_full_tbl_host = @alignCast(std.mem.bytesAsSlice(attention.KvTilePair, ft_raw[0 .. @as(usize, qsa_full_chunks) * @sizeOf(attention.KvTilePair)]));
                    for (0..qsa_num_tiles) |ti| {
                        qsa_full_tbl_host[ti] = attention.KvTilePair.fromTiles(kv_ring.k_tiles[ti], kv_ring.v_tiles[ti], .rgba16f);
                    }
                    const r_raw = try scratch_arena.allocAligned(@as(usize, max_retired_per_layer) * @sizeOf(u32), 64);
                    @memset(r_raw, 0);
                    qsa_ret_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(r_raw.ptr) };
                    qsa_ret_host = @alignCast(std.mem.bytesAsSlice(u32, r_raw[0 .. @as(usize, max_retired_per_layer) * @sizeOf(u32)]));
                }

                const qg_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_gate_proj", .{l}) catch unreachable;
                const qsa_q_gate: ?qwen3.LinearBinding = if (source.findWithWeight(qg_nm) != null)
                    try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, qg_nm, config.qDim(), h)
                else
                    null;

                var real_idx_qk: ?qwen3.LinearBinding = null;
                var real_idx_qn: ?qwen3.NormBinding = null;
                var real_idx_kn: ?qwen3.NormBinding = null;
                var idx_n_heads: u32 = 0;
                var idx_head_dim: u32 = 0;
                var idx_ratio: u32 = @max(@as(u32, 1), config.qsa_idx_compress_ratio);
                var idx_block_topk: u32 = config.qsa_top_k_blocks;
                var idx_raw_k_off: u64 = 0;
                var idx_pool_k_off: u64 = 0;
                var idx_tree_k_off: u64 = 0;
                {
                    var iqk_buf: [96]u8 = undefined;
                    var ikn_buf: [96]u8 = undefined;
                    var iqn_buf: [96]u8 = undefined;
                    const iqk_nm = std.fmt.bufPrint(&iqk_buf, "layers.{d}.attn.idx.qk_proj", .{l}) catch unreachable;
                    if (source.findWithWeight(iqk_nm)) |iqke| {
                        const ikn_nm = std.fmt.bufPrint(&ikn_buf, "layers.{d}.attn.idx.k_norm.weight", .{l}) catch unreachable;
                        const ikne = source.find(ikn_nm) orelse return error.MissingTensor;
                        idx_head_dim = ikne.shape[0];
                        idx_n_heads = @max(@as(u32, 1), (iqke.shape[0] / idx_head_dim) -| 1);
                        const iqn_nm = std.fmt.bufPrint(&iqn_buf, "layers.{d}.attn.idx.q_norm.weight", .{l}) catch unreachable;
                        real_idx_qk = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, iqk_nm, (idx_n_heads + 1) * idx_head_dim, h);
                        real_idx_qn = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, iqn_nm, idx_head_dim);
                        real_idx_kn = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, ikn_nm, idx_head_dim);
                        idx_ratio = @max(@as(u32, 1), config.qsa_idx_compress_ratio);
                        const budget: u32 = if (config.qsa_idx_budget > 0) config.qsa_idx_budget else (config.qsa_top_k_blocks * idx_ratio);
                        idx_block_topk = @min(@as(u32, 64), @max(@as(u32, 1), (budget + idx_ratio - 1) / idx_ratio));
                        const raw_r = try scratch_arena.allocAligned(@as(usize, options.max_seq_len) * idx_head_dim * 2, 64);
                        @memset(raw_r, 0);
                        const max_ib: usize = (@as(usize, options.max_seq_len) + idx_ratio - 1) / idx_ratio;
                        const pool_r = try scratch_arena.allocAligned(@max(max_ib, 1) * idx_head_dim * 2, 64);
                        @memset(pool_r, 0);
                        const tk_idx_r = try tr_arena.allocAligned(@as(usize, max_m) * idx_head_dim * 2, 64);
                        @memset(tk_idx_r, 0);
                        idx_raw_k_off = scratch_arena.offsetOf(raw_r.ptr);
                        idx_pool_k_off = scratch_arena.offsetOf(pool_r.ptr);
                        idx_tree_k_off = scratch_arena.offsetOf(tk_idx_r.ptr);
                    }
                }

                const idx_buf = try hybrid.QsaIndexBuffer.init(tr_arena, .{
                    .max_nodes = max_m,
                    .num_kv_heads = config.num_key_value_heads,
                    .top_k_blocks = qsa_top_k_blocks_alloc,
                });
                const wp_idx_buf: ?hybrid.QsaIndexBuffer = if (wide_enabled)
                    try hybrid.QsaIndexBuffer.init(wp_arena, .{
                        .max_nodes = wide_prefill_max_tokens,
                        .num_kv_heads = config.num_key_value_heads,
                        .top_k_blocks = qsa_top_k_blocks_alloc,
                    })
                else
                    null;
                var qsa_wp_k_off: u64 = 0;
                var qsa_wp_v_off: u64 = 0;
                if (wide_enabled and qsa_ring_mode == .sliding_window_128 and multi_loop) {
                    const qwk = try wp_arena.allocAligned(w_cap * config.kvDim() * 2, 64);
                    const qwv = try wp_arena.allocAligned(w_cap * config.kvDim() * 2, 64);
                    qsa_wp_k_off = scratch_arena.offsetOf(qwk.ptr);
                    qsa_wp_v_off = scratch_arena.offsetOf(qwv.ptr);
                }
                const bk_raw = try scratch_arena.allocAligned(@as(usize, config.num_key_value_heads) * qsa_max_blocks * config.head_dim * 2, 64);
                @memset(bk_raw, 0);
                const tk_r = try tr_arena.allocAligned(@as(usize, max_m) * config.kvDim() * 2, 64);
                const tv_r = try tr_arena.allocAligned(@as(usize, max_m) * config.kvDim() * 2, 64);

                attn_union = .{ .qsa = .{
                    .qsa_idx = qsa_cursor,
                    .q_proj = q_p,
                    .k_proj = k_p,
                    .v_proj = v_p,
                    .o_proj = o_p,
                    .q_gate_proj = qsa_q_gate,
                    .real_idx_qk_proj = real_idx_qk,
                    .real_idx_q_norm = real_idx_qn,
                    .real_idx_k_norm = real_idx_kn,
                    .idx_n_heads = idx_n_heads,
                    .idx_head_dim = idx_head_dim,
                    .idx_compress_ratio = idx_ratio,
                    .idx_block_topk = idx_block_topk,
                    .idx_raw_k_cache_off = idx_raw_k_off,
                    .idx_pooled_k_cache_off = idx_pool_k_off,
                    .idx_tree_raw_k_off = idx_tree_k_off,
                    .q_norm = if (qn) |n| n.binding else null,
                    .k_norm = if (kn) |n| n.binding else null,
                    .qk_norm_dtype = if (qn) |n| n.dtype else .bf16,
                    .kv_ring = kv_ring,
                    .index_buf = idx_buf,
                    .wp_index_buf = wp_idx_buf,
                    .block_keys_off = scratch_arena.offsetOf(bk_raw.ptr),
                    .max_blocks = qsa_max_blocks,
                    .tree_k_off = scratch_arena.offsetOf(tk_r.ptr),
                    .tree_v_off = scratch_arena.offsetOf(tv_r.ptr),
                    .wp_k_off = qsa_wp_k_off,
                    .wp_v_off = qsa_wp_v_off,
                    .supports_retire_q8 = qsa_use_ret,
                    .full_tile_table_off = qsa_full_tbl_off,
                    .full_tile_table_host = qsa_full_tbl_host,
                    .retired_ids_binding = qsa_ret_bind,
                    .retired_ids_host = qsa_ret_host,
                } };
                qsa_cursor += 1;
                layer_attn_bytes = q_p.alg_bytes + k_p.alg_bytes + v_p.alg_bytes + o_p.alg_bytes +
                    (if (qsa_q_gate) |qg| qg.alg_bytes else 0) +
                    (if (real_idx_qk) |iq| iq.alg_bytes else 0);
            },
            .gqa_full => {
                const g_k_hd = config.head_dim;
                const g_v_hd = config.globalVHeadDim();
                const g_q_dim = config.qDim();
                const g_k_dim = config.kvDim();
                const g_v_dim = config.globalVDim();
                const g_o_dim = config.globalAttnOutDim();
                const q_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj", .{l}) catch unreachable;
                const q_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, q_nm, g_q_dim, h);
                const k_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj", .{l}) catch unreachable;
                const k_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, k_nm, g_k_dim, h);
                const v_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj", .{l}) catch unreachable;
                const v_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, v_nm, g_v_dim, h);
                const o_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj", .{l}) catch unreachable;
                const o_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, o_nm, h, g_o_dim);

                const qg_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_gate_proj", .{l}) catch unreachable;
                const qg_w_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_gate_proj.weight", .{l}) catch unreachable;
                const has_q_gate = (source.find(qg_nm) != null) or (source.find(qg_w_nm) != null);
                const qg_p: ?qwen3.LinearBinding = if (config.attn_output_gate or has_q_gate) blk: {
                    const nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_gate_proj", .{l}) catch unreachable;
                    break :blk try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, nm, g_o_dim, h);
                } else null;

                const qn_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{l}) catch unreachable;
                const qn: ?qwen3.NormBinding = if (source.find(qn_nm) != null)
                    try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, qn_nm, g_k_hd)
                else
                    null;
                const kn_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{l}) catch unreachable;
                const kn: ?qwen3.NormBinding = if (source.find(kn_nm) != null)
                    try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, kn_nm, g_k_hd)
                else
                    null;

                var sink_bind: ?metal.BufferBinding = null;
                var sink_dt: hybrid.ScalarDType = .bf16;
                const sb_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.sink_bias", .{l}) catch unreachable;
                if (source.find(sb_nm)) |sbe| {
                    const sb_idx = entryIndexOf(entry_base_ptr, sbe);
                    sink_bind = .{ .buffer = weight_shards[entry_shard[sb_idx]].buffer, .offset = entry_offsets[sb_idx] };
                    sink_dt = switch (try sbe.dataType()) {
                        .f16 => .f16,
                        .bf16 => .bf16,
                        .f32 => .f32,
                        else => return error.UnsupportedDType,
                    };
                }

                const tile_start = gqa_tiles_built;
                const tbl_raw = try scratch_arena.allocAligned(@as(usize, gqa_num_tiles) * @sizeOf(attention.KvTilePair), 64);
                const tbl: []attention.KvTilePair = @alignCast(std.mem.bytesAsSlice(attention.KvTilePair, tbl_raw[0 .. @as(usize, gqa_num_tiles) * @sizeOf(attention.KvTilePair)]));
                const rows = config.num_key_value_heads * options.chunk_tokens;
                for (0..gqa_num_tiles) |c| {
                    gqa_kv_tiles[gqa_tiles_built] = try metal.KvTile.init(device, g_k_hd, rows, .{});
                    const tbk = (try gqa_kv_tiles[gqa_tiles_built].info()).allocBytes();
                    total_wired_bytes += tbk;
                    active_kv_wired_bytes += tbk;
                    gqa_tiles_built += 1;
                    gqa_kv_tiles[gqa_tiles_built] = try metal.KvTile.init(device, g_v_hd, rows, .{});
                    const tbv = (try gqa_kv_tiles[gqa_tiles_built].info()).allocBytes();
                    total_wired_bytes += tbv;
                    active_kv_wired_bytes += tbv;
                    gqa_tiles_built += 1;
                    tbl[c] = attention.KvTilePair.fromTiles(gqa_kv_tiles[gqa_tiles_built - 2], gqa_kv_tiles[gqa_tiles_built - 1], .rgba16f);
                }
                try compute.makeTilesResident(gqa_kv_tiles[tile_start..gqa_tiles_built]);
                const gqa_ret_bind: metal.BufferBinding, const gqa_ret_host: []u32 = if (use_retired_q8) blk: {
                    const r_raw = try scratch_arena.allocAligned(@as(usize, max_retired_per_layer) * @sizeOf(u32), 64);
                    @memset(r_raw, 0);
                    break :blk .{
                        .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(r_raw.ptr) },
                        @alignCast(std.mem.bytesAsSlice(u32, r_raw[0 .. @as(usize, max_retired_per_layer) * @sizeOf(u32)])),
                    };
                } else .{ .{ .buffer = scratch_buf, .offset = 0 }, &.{} };
                const tk_r = try tr_arena.allocAligned(@as(usize, max_m) * g_k_dim * 2, 64);
                const tv_r = try tr_arena.allocAligned(@as(usize, max_m) * g_v_dim * 2, 64);

                attn_union = .{ .gqa = .{
                    .gqa_idx = gqa_cursor,
                    .q_proj = q_p,
                    .q_gate_proj = qg_p,
                    .k_proj = k_p,
                    .v_proj = v_p,
                    .o_proj = o_p,
                    .q_norm = if (qn) |n| n.binding else null,
                    .k_norm = if (kn) |n| n.binding else null,
                    .qk_norm_dtype = if (qn) |n| n.dtype else .bf16,
                    .sink_bias = sink_bind,
                    .sink_bias_dtype = sink_dt,
                    .k_head_dim = g_k_hd,
                    .v_head_dim = g_v_hd,
                    .rotary_dim = config.effectiveRotaryDim(g_k_hd),
                    .kv_tiles_binding = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tbl_raw.ptr) },
                    .kv_tiles_host = tbl,
                    .retired_ids_binding = gqa_ret_bind,
                    .retired_ids_host = gqa_ret_host,
                    .kv_tile_start = tile_start,
                    .tree_k_off = scratch_arena.offsetOf(tk_r.ptr),
                    .tree_v_off = scratch_arena.offsetOf(tv_r.ptr),
                } };
                gqa_cursor += 1;
                layer_attn_bytes = q_p.alg_bytes + k_p.alg_bytes + v_p.alg_bytes + o_p.alg_bytes +
                    (if (qg_p) |p| p.alg_bytes else 0);
            },
            .swa_ring => {
                const s_qh = config.swaQHeads();
                const s_kvh = config.swaKvHeads();
                const s_khd = config.swaKHeadDim();
                const s_vhd = config.swaVHeadDim();
                const s_q_dim = s_qh * s_khd;
                const s_k_dim = s_kvh * s_khd;
                const s_v_dim = s_kvh * s_vhd;
                const s_o_dim = s_qh * s_vhd;

                const q_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj", .{l}) catch unreachable;
                const q_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, q_nm, s_q_dim, h);
                const k_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj", .{l}) catch unreachable;
                const k_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, k_nm, s_k_dim, h);
                const v_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj", .{l}) catch unreachable;
                const v_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, v_nm, s_v_dim, h);
                const o_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj", .{l}) catch unreachable;
                const o_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, o_nm, h, s_o_dim);

                const qn_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{l}) catch unreachable;
                const qn: ?qwen3.NormBinding = if (source.find(qn_nm) != null)
                    try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, qn_nm, s_khd)
                else
                    null;
                const kn_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{l}) catch unreachable;
                const kn: ?qwen3.NormBinding = if (source.find(kn_nm) != null)
                    try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, kn_nm, s_khd)
                else
                    null;

                var sink_bind: ?metal.BufferBinding = null;
                var sink_dt: hybrid.ScalarDType = .bf16;
                const sb_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.sink_bias", .{l}) catch unreachable;
                if (source.find(sb_nm)) |sbe| {
                    const sb_idx = entryIndexOf(entry_base_ptr, sbe);
                    sink_bind = .{ .buffer = weight_shards[entry_shard[sb_idx]].buffer, .offset = entry_offsets[sb_idx] };
                    sink_dt = switch (try sbe.dataType()) {
                        .f16 => .f16,
                        .bf16 => .bf16,
                        .f32 => .f32,
                        else => return error.UnsupportedDType,
                    };
                }

                var kv_ring = try hybrid.HybridKvRing.init(allocator, device, &scratch_arena, .{
                    .mode = .sliding_window_128,
                    .num_kv_heads = s_kvh,
                    .head_dim = s_khd,
                    .v_head_dim = s_vhd,
                    .num_tiles = swa_num_tiles,
                    .window_size_override = swa_window,
                });
                errdefer kv_ring.deinit(allocator);
                try kv_ring.makeResident(compute);
                for (kv_ring.k_tiles) |kt| {
                    const tb = (try kt.info()).allocBytes();
                    total_wired_bytes += tb;
                    active_kv_wired_bytes += tb;
                }
                for (kv_ring.v_tiles) |vt| {
                    const tb = (try vt.info()).allocBytes();
                    total_wired_bytes += tb;
                    active_kv_wired_bytes += tb;
                }

                const tk_r = try tr_arena.allocAligned(@as(usize, max_m) * s_k_dim * 2, 64);
                const tv_r = try tr_arena.allocAligned(@as(usize, max_m) * s_v_dim * 2, 64);
                var swa_wp_k_off: u64 = 0;
                var swa_wp_v_off: u64 = 0;
                if (wide_enabled and multi_loop) {
                    const wk_r = try wp_arena.allocAligned(w_cap * s_k_dim * 2, 64);
                    const wv_r = try wp_arena.allocAligned(w_cap * s_v_dim * 2, 64);
                    swa_wp_k_off = scratch_arena.offsetOf(wk_r.ptr);
                    swa_wp_v_off = scratch_arena.offsetOf(wv_r.ptr);
                }

                attn_union = .{ .swa = .{
                    .swa_idx = swa_cursor,
                    .q_proj = q_p,
                    .k_proj = k_p,
                    .v_proj = v_p,
                    .o_proj = o_p,
                    .q_norm = if (qn) |n| n.binding else null,
                    .k_norm = if (kn) |n| n.binding else null,
                    .qk_norm_dtype = if (qn) |n| n.dtype else .bf16,
                    .sink_bias = sink_bind,
                    .sink_bias_dtype = sink_dt,
                    .num_q_heads = s_qh,
                    .num_kv_heads = s_kvh,
                    .k_head_dim = s_khd,
                    .v_head_dim = s_vhd,
                    .rotary_dim = config.effectiveRotaryDim(s_khd),
                    .rope_theta = config.swaRopeTheta(),
                    .kv_ring = kv_ring,
                    .tree_k_off = scratch_arena.offsetOf(tk_r.ptr),
                    .tree_v_off = scratch_arena.offsetOf(tv_r.ptr),
                    .wp_k_off = swa_wp_k_off,
                    .wp_v_off = swa_wp_v_off,
                } };
                swa_cursor += 1;
                layer_attn_bytes = q_p.alg_bytes + k_p.alg_bytes + v_p.alg_bytes + o_p.alg_bytes;
            },
            .mla_csa2 => {
                if (is_ds_v41_attn) {
                    const n_heads: u32 = config.num_attention_heads;
                    const wqa_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.wq_a", .{l}) catch unreachable;
                    const wqa_e = source.findWithWeight(wqa_nm) orelse return error.MissingTensor;
                    const q_rank = wqa_e.shape[0];
                    const wqa_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, wqa_nm, q_rank, h);
                    const qn_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.q_norm.weight", .{l}) catch unreachable;
                    const qn = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, qn_nm, q_rank);
                    const wqb_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.wq_b", .{l}) catch unreachable;
                    const wqb_e = source.findWithWeight(wqb_nm) orelse return error.MissingTensor;
                    const q_full_n = wqb_e.shape[0];
                    const q_hd = q_full_n / @max(n_heads, 1);
                    const wqb_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, wqb_nm, q_full_n, q_rank);

                    const wkv_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.wkv", .{l}) catch unreachable;
                    const owns_kv = (source.findWithWeight(wkv_nm) != null);
                    var wkv_p: ?qwen3.LinearBinding = null;
                    var kvn: ?qwen3.NormBinding = null;
                    var kv_d: u32 = max_ds_kv_dim;
                    var kv_norm_d: u32 = config.kv_lora_rank;
                    if (source.findWithWeight(wkv_nm)) |wkve| {
                        kv_d = wkve.shape[0];
                        wkv_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, wkv_nm, kv_d, h);
                        const kvn_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.kv_norm.weight", .{l}) catch unreachable;
                        const kvne = source.find(kvn_nm) orelse return error.MissingTensor;
                        kv_norm_d = kvne.shape[0];
                        kvn = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, kvn_nm, kv_norm_d);
                    } else {
                        const owner_l: usize = if (l < config.kv_source_layer_ids.len) config.kv_source_layer_ids[l] else cur_kv_owner_layer;
                        kv_d = layers[owner_l].attn.ds_v41_mla.kv_dim;
                        kv_norm_d = layers[owner_l].attn.ds_v41_mla.kv_norm_dim;
                    }

                    const d_rope: u32 = config.qk_rope_head_dim;
                    const v_hd: u32 = if (q_hd == kv_d) kv_d else @max(@as(u32, 1), config.v_head_dim);
                    const nope_d: u32 = q_hd -| d_rope;
                    const o_groups: u32 = @max(@as(u32, 1), config.o_groups);
                    const woa_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.wo_a", .{l}) catch unreachable;
                    const woa_e = source.findWithWeight(woa_nm) orelse return error.MissingTensor;
                    const woa_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, woa_nm, woa_e.shape[0], woa_e.shape[1]);
                    const wob_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.wo_b", .{l}) catch unreachable;
                    const wob_e = source.findWithWeight(wob_nm) orelse return error.MissingTensor;
                    const wob_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, wob_nm, h, wob_e.shape[1]);

                    const o_lora: u32 = if (config.o_lora_rank > 0) config.o_lora_rank else (woa_p.n / o_groups);
                    var wo_a_groups: []qwen3.LinearBinding = &.{};
                    const is_grouped_wo_a = (o_groups > 1) and (woa_p.n == o_groups * o_lora) and
                        (wob_p.k == o_groups * o_lora) and
                        (woa_p.k * o_groups == n_heads * v_hd) and
                        ((woa_e.data_bytes % woa_p.n) == 0) and
                        (woa_e.params_bytes == 0 or (woa_e.params_bytes % woa_p.n) == 0);
                    if (is_grouped_wo_a) {
                        wo_a_groups = try allocator.alloc(qwen3.LinearBinding, o_groups);
                        const row_data_b: u64 = woa_e.data_bytes / woa_p.n;
                        const row_param_b: u64 = woa_e.params_bytes / woa_p.n;
                        for (0..o_groups) |g| {
                            var sub = woa_p;
                            sub.n = o_lora;
                            sub.weight.offset += @as(u64, g) * o_lora * row_data_b;
                            if (sub.scale_bias) |*sb| {
                                sb.offset += @as(u64, g) * o_lora * row_param_b;
                            }
                            sub.alg_bytes = woa_p.alg_bytes / o_groups;
                            wo_a_groups[g] = sub;
                        }
                    }

                    var attn_sink_bind: ?metal.BufferBinding = null;
                    const sink_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.attn_sink", .{l}) catch unreachable;
                    if (source.find(sink_nm)) |se| {
                        const s_idx = entryIndexOf(entry_base_ptr, se);
                        attn_sink_bind = .{ .buffer = weight_shards[entry_shard[s_idx]].buffer, .offset = entry_offsets[s_idx] };
                    }

                    const comp_ratio: u32 = if (l < config.compress_ratios.len) config.compress_ratios[l] else 0;
                    const win_sz: u32 = if (config.effectiveSlidingWindow() > 0)
                        @min(options.max_seq_len, config.effectiveSlidingWindow())
                    else if (comp_ratio > 0)
                        @min(options.max_seq_len, 128)
                    else
                        options.max_seq_len;

                    var comp_w: ?DsV41CompressorWeights = null;
                    var comp_bytes: u64 = 0;
                    if (owns_kv and comp_ratio > 0) {
                        const cwkv_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.compressor.wkv", .{l}) catch unreachable;
                        if (source.findWithWeight(cwkv_nm)) |cwkve| {
                            const c_in_k = cwkve.shape[1];
                            const cwkv_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, cwkv_nm, kv_d, c_in_k);
                            const cwg_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.compressor.wgate", .{l}) catch unreachable;
                            const cwge = source.findWithWeight(cwg_nm) orelse return error.MissingTensor;
                            const cwg_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, cwg_nm, cwge.shape[0], c_in_k);
                            const cn_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.compressor.norm.weight", .{l}) catch unreachable;
                            const cn = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, cn_nm, kv_d);
                            const st_bytes = @as(usize, comp_ratio) * kv_d * 4;
                            const p_kv_st = try scratch_arena.allocAligned(st_bytes, 64);
                            const p_sc_st = try scratch_arena.allocAligned(st_bytes, 64);
                            @memset(p_kv_st, 0);
                            @memset(p_sc_st, 0);
                            const t_kv_in = try tr_arena.allocAligned(@as(usize, max_m) * kv_d * 2, 64);
                            const t_gate_in = try tr_arena.allocAligned(@as(usize, max_m) * cwge.shape[0] * 2, 64);
                            comp_w = .{
                                .norm = cn,
                                .wgate = cwg_p,
                                .wkv = cwkv_p,
                                .input_is_kv = (c_in_k != h) and (c_in_k == kv_d),
                                .kv_state_off = scratch_arena.offsetOf(p_kv_st.ptr),
                                .score_state_off = scratch_arena.offsetOf(p_sc_st.ptr),
                                .tree_kv_in_off = scratch_arena.offsetOf(t_kv_in.ptr),
                                .tree_gate_in_off = scratch_arena.offsetOf(t_gate_in.ptr),
                            };
                            comp_bytes = cwkv_p.alg_bytes + cwg_p.alg_bytes;
                        }
                    }

                    var idx_w: ?DsV41IndexerWeights = null;
                    var idx_bytes: u64 = 0;
                    var idx_k_cache_off: u64 = 0;
                    var tree_idx_k_off: u64 = 0;
                    {
                        const iwk_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.indexer.wk", .{l}) catch unreachable;
                        if (source.findWithWeight(iwk_nm)) |iwke| {
                            const ihd = iwke.shape[0];
                            const iwk_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, iwk_nm, ihd, h);
                            const iwqb_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.indexer.wq_b", .{l}) catch unreachable;
                            const iwqbe = source.findWithWeight(iwqb_nm) orelse return error.MissingTensor;
                            const inh = @max(@as(u32, 1), iwqbe.shape[0] / ihd);
                            const iwqb_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, iwqb_nm, inh * ihd, q_rank);
                            const ikn_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.indexer.k_norm.weight", .{l}) catch unreachable;
                            const ikn = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, ikn_nm, ihd);
                            const iwp_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.indexer.weights_proj", .{l}) catch unreachable;
                            const iwp_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, iwp_nm, inh, h);
                            idx_w = .{
                                .wk = iwk_p,
                                .wq_b = iwqb_p,
                                .k_norm = ikn,
                                .weights_proj = iwp_p,
                                .idx_n_heads = inh,
                                .idx_head_dim = ihd,
                            };
                            idx_bytes = iwk_p.alg_bytes + iwqb_p.alg_bytes + iwp_p.alg_bytes;
                            if (owns_kv) {
                                const idx_cap: u32 = if (comp_ratio > 0) @max(@as(u32, 1), (options.max_seq_len + comp_ratio - 1) / comp_ratio) else options.max_seq_len;
                                const ik_r = try scratch_arena.allocAligned(@as(usize, idx_cap) * ihd * 2, 64);
                                @memset(ik_r, 0);
                                const tik_r = try tr_arena.allocAligned(@as(usize, max_m) * ihd * 2, 64);
                                idx_k_cache_off = scratch_arena.offsetOf(ik_r.ptr);
                                tree_idx_k_off = scratch_arena.offsetOf(tik_r.ptr);
                            }
                        }
                    }

                    var win_kv_off: u64 = 0;
                    var comp_kv_off: u64 = 0;
                    var max_comp: u32 = 0;
                    var tree_kv_off: u64 = 0;
                    var tree_comp_out_off: u64 = 0;
                    if (owns_kv) {
                        const wk_r = try scratch_arena.allocAligned(@as(usize, win_sz) * kv_d * 2, 64);
                        @memset(wk_r, 0);
                        win_kv_off = scratch_arena.offsetOf(wk_r.ptr);
                        const tk_r = try tr_arena.allocAligned(@as(usize, max_m) * kv_d * 2, 64);
                        tree_kv_off = scratch_arena.offsetOf(tk_r.ptr);
                        if (comp_ratio > 0) {
                            max_comp = @max(@as(u32, 1), (options.max_seq_len + comp_ratio - 1) / comp_ratio);
                            const ck_r = try scratch_arena.allocAligned(@as(usize, max_comp) * kv_d * 2, 64);
                            @memset(ck_r, 0);
                            comp_kv_off = scratch_arena.offsetOf(ck_r.ptr);
                            const tco_r = try tr_arena.allocAligned(@as(usize, max_m) * kv_d * 2, 64);
                            tree_comp_out_off = scratch_arena.offsetOf(tco_r.ptr);
                        }
                        cur_kv_owner_layer = l;
                    }
                    if (idx_w != null) cur_idx_owner_layer = l;
                    const kv_owner_l: usize = if (owns_kv) l else if (l < config.kv_source_layer_ids.len) config.kv_source_layer_ids[l] else cur_kv_owner_layer;
                    const idx_owner_l: usize = if (idx_w != null) l else if (l < config.index_source_layer_ids.len) config.index_source_layer_ids[l] else cur_idx_owner_layer;

                    attn_union = .{ .ds_v41_mla = .{
                        .ds_idx = ds_cursor,
                        .kv_owner_layer = kv_owner_l,
                        .index_owner_layer = idx_owner_l,
                        .owns_kv = owns_kv,
                        .wq_a = wqa_p,
                        .q_norm = qn,
                        .wq_b = wqb_p,
                        .wkv = wkv_p,
                        .kv_norm = kvn,
                        .wo_a = woa_p,
                        .wo_a_groups = wo_a_groups,
                        .wo_b = wob_p,
                        .attn_sink = attn_sink_bind,
                        .compressor = comp_w,
                        .indexer = idx_w,
                        .compress_ratio = comp_ratio,
                        .kv_dim = kv_d,
                        .kv_norm_dim = kv_norm_d,
                        .q_head_dim = q_hd,
                        .v_head_dim = v_hd,
                        .nope_dim = nope_d,
                        .rope_dim = d_rope,
                        .window_size = win_sz,
                        .o_groups = o_groups,
                        .o_lora_rank = o_lora,
                        .apply_inv_rope = (q_hd == kv_d and d_rope >= 2),
                        .window_kv_cache_off = win_kv_off,
                        .compress_kv_cache_off = comp_kv_off,
                        .max_comp_len = max_comp,
                        .index_k_cache_off = idx_k_cache_off,
                        .tree_kv_off = tree_kv_off,
                        .tree_comp_out_off = tree_comp_out_off,
                        .tree_idx_k_off = tree_idx_k_off,
                    } };
                    ds_cursor += 1;
                    layer_attn_bytes = wqa_p.alg_bytes + wqb_p.alg_bytes +
                        (if (wkv_p) |wp| wp.alg_bytes else 0) + woa_p.alg_bytes + wob_p.alg_bytes +
                        comp_bytes + idx_bytes;
                } else {
                    const csa_mode = config.csa2_modes[l];
                    const n_heads: u32 = config.num_attention_heads;
                    const kv_rank: u32 = config.kv_lora_rank;
                    const q_rank: u32 = config.q_lora_rank;
                    const d_nope: u32 = config.qk_nope_head_dim;
                    const d_rope: u32 = config.qk_rope_head_dim;
                    const d_v: u32 = config.v_head_dim;

                    const qa_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_a_proj", .{l}) catch unreachable;
                    const qa_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, qa_nm, q_rank, h);
                    const qan_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_a_layernorm.weight", .{l}) catch unreachable;
                    const qan = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, qan_nm, q_rank);
                    const qb_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_b_proj", .{l}) catch unreachable;
                    const qb_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, qb_nm, config.mlaQDim(), q_rank);
                    const kva_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.kv_a_proj_with_mqa", .{l}) catch unreachable;
                    const kva_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, kva_nm, config.mlaKvADim(), h);
                    const kvan_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.kv_a_layernorm.weight", .{l}) catch unreachable;
                    const kvan = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, kvan_nm, kv_rank);
                    const kvb_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.kv_b_proj", .{l}) catch unreachable;
                    const kvb_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, kvb_nm, config.mlaKvBDim(), kv_rank);
                    const o_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj", .{l}) catch unreachable;
                    const o_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, o_nm, h, config.mlaVDim());

                    const idx_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.csa2_idx_proj", .{l}) catch unreachable;
                    const csa_idx_p: ?qwen3.LinearBinding = if (source.find(idx_nm) != null)
                        try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, idx_nm, kv_rank, h)
                    else
                        null;

                    // Startup-only dequantization of `kv_b_proj` (`[n_heads * (d_nope + d_v), kv_rank]`)
                    // into per-head absorbed `W_UK^T` (`[kv_rank, d_nope]` f16) and `W_UV` (`[d_v, kv_rank]` f16)
                    // inside wired `scratch_arena` (0 hot-path heap allocs).
                    const kvb_lookup = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.kv_b_proj", .{l}) catch unreachable;
                    const kvb_entry = source.find(kvb_lookup) orelse blk: {
                        const kvb_w = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.kv_b_proj.weight", .{l}) catch unreachable;
                        break :blk source.find(kvb_w) orelse return error.MissingTensor;
                    };
                    const kvb_idx = entryIndexOf(entry_base_ptr, kvb_entry);
                    const kvb_raw = entry_slices[kvb_idx];
                    const kvb_dt = try kvb_entry.dataType();

                    const w_uk_t_heads = try allocator.alloc(qwen3.LinearBinding, n_heads);
                    errdefer allocator.free(w_uk_t_heads);
                    const w_uv_heads = try allocator.alloc(qwen3.LinearBinding, n_heads);
                    errdefer allocator.free(w_uv_heads);

                    const row_buf = try allocator.alloc(f32, kv_rank);
                    defer allocator.free(row_buf);
                    const per_head_rows: usize = d_nope + d_v;
                    for (0..n_heads) |hd| {
                        const uk_raw = try scratch_arena.allocAligned(@as(usize, kv_rank) * d_nope * 2, 64);
                        const uk_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, uk_raw[0 .. @as(usize, kv_rank) * d_nope * 2]));
                        for (0..d_nope) |c| {
                            try decodeMatrixRowF32(kvb_entry, kvb_dt, kvb_raw, hd * per_head_rows + c, kv_rank, row_buf);
                            for (0..kv_rank) |r| {
                                uk_f16[r * d_nope + c] = @floatCast(row_buf[r]);
                            }
                        }
                        w_uk_t_heads[hd] = .{
                            .weight = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(uk_raw.ptr) },
                            .scale_bias = null,
                            .n = kv_rank,
                            .k = d_nope,
                            .dtype = .f16,
                            .alg_bytes = @as(u64, kv_rank) * d_nope * 2,
                        };

                        const uv_raw = try scratch_arena.allocAligned(@as(usize, d_v) * kv_rank * 2, 64);
                        const uv_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, uv_raw[0 .. @as(usize, d_v) * kv_rank * 2]));
                        for (0..d_v) |j| {
                            try decodeMatrixRowF32(kvb_entry, kvb_dt, kvb_raw, hd * per_head_rows + d_nope + j, kv_rank, row_buf);
                            for (0..kv_rank) |r| {
                                uv_f16[j * kv_rank + r] = @floatCast(row_buf[r]);
                            }
                        }
                        w_uv_heads[hd] = .{
                            .weight = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(uv_raw.ptr) },
                            .scale_bias = null,
                            .n = d_v,
                            .k = kv_rank,
                            .dtype = .f16,
                            .alg_bytes = @as(u64, d_v) * kv_rank * 2,
                        };
                    }

                    var shared_kv_owner: u32 = cur_kv_owner_slot;
                    var kv_owner_layer: usize = cur_kv_owner_layer;
                    var idx_owner_layer: usize = cur_idx_owner_layer;
                    var mla_idx_buf: ?hybrid.Csa2IndexBuffer = null;
                    var mla_wp_idx_buf: ?hybrid.Csa2IndexBuffer = null;
                    var tree_lat_off: u64 = 0;
                    var tree_rope_off: u64 = 0;

                    if (csa_mode == .full) {
                        shared_kv_owner = mla_full_cursor;
                        cur_kv_owner_slot = mla_full_cursor;
                        kv_owner_layer = l;
                        cur_kv_owner_layer = l;
                        idx_owner_layer = l;
                        cur_idx_owner_layer = l;
                        mla_full_cursor += 1;

                        const tl_raw = try tr_arena.allocAligned(@as(usize, max_m) * kv_rank * 2, 64);
                        const tr_raw = try tr_arena.allocAligned(@as(usize, max_m) * @max(d_rope, 2) * 2, 64);
                        tree_lat_off = scratch_arena.offsetOf(tl_raw.ptr);
                        tree_rope_off = scratch_arena.offsetOf(tr_raw.ptr);
                    } else if (csa_mode == .reindex) {
                        idx_owner_layer = l;
                        cur_idx_owner_layer = l;
                    }

                    if (csa_mode != .reuse) {
                        mla_idx_buf = try hybrid.Csa2IndexBuffer.init(tr_arena, .{
                            .max_nodes = max_m,
                            .top_k_blocks = config.csa2_top_k_blocks,
                        });
                        if (wide_enabled) {
                            mla_wp_idx_buf = try hybrid.Csa2IndexBuffer.init(wp_arena, .{
                                .max_nodes = wide_prefill_max_tokens,
                                .top_k_blocks = config.csa2_top_k_blocks,
                            });
                        }
                    }

                    attn_union = .{ .mla_csa2 = .{
                        .mode = csa_mode,
                        .mla_idx = mla_cursor,
                        .shared_kv_owner = shared_kv_owner,
                        .kv_owner_layer = kv_owner_layer,
                        .index_owner_layer = idx_owner_layer,
                        .q_a_proj = qa_p,
                        .q_a_norm = qan,
                        .q_b_proj = qb_p,
                        .kv_a_proj = kva_p,
                        .kv_a_norm = kvan,
                        .o_proj = o_p,
                        .csa2_idx_proj = csa_idx_p,
                        .w_uk_t_heads = w_uk_t_heads,
                        .w_uv_heads = w_uv_heads,
                        .index_buf = mla_idx_buf,
                        .wp_index_buf = mla_wp_idx_buf,
                        .tree_latent_off = tree_lat_off,
                        .tree_rope_off = tree_rope_off,
                    } };
                    mla_cursor += 1;
                    layer_attn_bytes = qa_p.alg_bytes + qb_p.alg_bytes + kva_p.alg_bytes + kvb_p.alg_bytes + o_p.alg_bytes +
                        (if (csa_idx_p) |ip| ip.alg_bytes else 0);
                }
            },
            .kda_linear => {
                const qkv_d: u32 = config.kdaQkvDim();
                const n_kda_h: u32 = config.kda_num_heads;
                const kda_hd: u32 = config.kda_head_dim;
                const findKdaPfx = struct {
                    fn call(src: AmfSource, layer_idx: usize) []const u8 {
                        var nb: [96]u8 = undefined;
                        const probe1 = std.fmt.bufPrint(&nb, "layers.{d}.linear_attn.o_proj", .{layer_idx}) catch unreachable;
                        if (src.findWithWeight(probe1) != null) return "linear_attn";
                        return "self_attn";
                    }
                }.call;
                const kda_pfx = findKdaPfx(source, l);
                const zero_lin: qwen3.LinearBinding = .{
                    .weight = .{ .buffer = scratch_buf, .offset = 0 },
                    .scale_bias = null,
                    .n = 0,
                    .k = 0,
                    .dtype = .f16,
                    .alg_bytes = 0,
                };
                const o_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.o_proj", .{ l, kda_pfx }) catch unreachable;
                const o_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, o_nm, h, qkv_d);

                const f_dense_probe = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.f_proj", .{ l, kda_pfx }) catch unreachable;
                const has_f_dense = (source.findWithWeight(f_dense_probe) != null);
                const fb_probe = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.f_b_proj", .{ l, kda_pfx }) catch unreachable;
                const use_no_kda_lora = has_f_dense or (config.no_kda_lora and source.findWithWeight(fb_probe) == null);

                var lora_rank: u32 = 0;
                var fb_p: qwen3.LinearBinding = zero_lin;
                var gb_p: qwen3.LinearBinding = zero_lin;
                var fa_p: qwen3.LinearBinding = zero_lin;
                var ga_p: qwen3.LinearBinding = zero_lin;
                var f_dense_p: ?qwen3.LinearBinding = null;
                var g_dense_p: ?qwen3.LinearBinding = null;
                var fused_p: ?qwen3.LinearBinding = null;
                var q_p: qwen3.LinearBinding = zero_lin;
                var k_p: qwen3.LinearBinding = zero_lin;
                var v_p: qwen3.LinearBinding = zero_lin;
                var b_p: qwen3.LinearBinding = zero_lin;

                if (use_no_kda_lora) {
                    const q_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.q_proj", .{ l, kda_pfx }) catch unreachable;
                    q_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, q_nm, qkv_d, h);
                    const k_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.k_proj", .{ l, kda_pfx }) catch unreachable;
                    k_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, k_nm, qkv_d, h);
                    const v_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.v_proj", .{ l, kda_pfx }) catch unreachable;
                    v_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, v_nm, qkv_d, h);
                    const b_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.b_proj", .{ l, kda_pfx }) catch unreachable;
                    b_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, b_nm, n_kda_h, h);
                    const fp_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.f_proj", .{ l, kda_pfx }) catch unreachable;
                    f_dense_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, fp_nm, qkv_d, h);
                    const gp_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.g_proj", .{ l, kda_pfx }) catch unreachable;
                    g_dense_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, gp_nm, qkv_d, h);
                } else {
                    const fb_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.f_b_proj", .{ l, kda_pfx }) catch unreachable;
                    const fb_e = source.findWithWeight(fb_nm) orelse return error.MissingTensor;
                    lora_rank = if (fb_e.shape[1] > 0) fb_e.shape[1] else eff_kda_lora_rank;
                    fb_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, fb_nm, qkv_d, lora_rank);
                    const gb_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.g_b_proj", .{ l, kda_pfx }) catch unreachable;
                    gb_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, gb_nm, qkv_d, lora_rank);

                    const fused_cols: u32 = 3 * qkv_d + n_kda_h + 2 * lora_rank;
                    const fused_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.fused_qkvbfg_a_proj", .{ l, kda_pfx }) catch unreachable;
                    fused_p = if (source.findWithWeight(fused_nm) != null)
                        try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, fused_nm, fused_cols, h)
                    else
                        null;

                    const q_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.q_proj", .{ l, kda_pfx }) catch unreachable;
                    q_p = if (fused_p != null and source.findWithWeight(q_nm) == null)
                        zero_lin
                    else
                        try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, q_nm, qkv_d, h);
                    const k_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.k_proj", .{ l, kda_pfx }) catch unreachable;
                    k_p = if (fused_p != null and source.findWithWeight(k_nm) == null)
                        zero_lin
                    else
                        try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, k_nm, qkv_d, h);
                    const v_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.v_proj", .{ l, kda_pfx }) catch unreachable;
                    v_p = if (fused_p != null and source.findWithWeight(v_nm) == null)
                        zero_lin
                    else
                        try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, v_nm, qkv_d, h);
                    const b_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.b_proj", .{ l, kda_pfx }) catch unreachable;
                    b_p = if (fused_p != null and source.findWithWeight(b_nm) == null)
                        zero_lin
                    else
                        try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, b_nm, n_kda_h, h);
                    const fa_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.f_a_proj", .{ l, kda_pfx }) catch unreachable;
                    fa_p = if (fused_p != null and source.findWithWeight(fa_nm) == null)
                        zero_lin
                    else
                        try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, fa_nm, lora_rank, h);
                    const ga_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.g_a_proj", .{ l, kda_pfx }) catch unreachable;
                    ga_p = if (fused_p != null and source.findWithWeight(ga_nm) == null)
                        zero_lin
                    else
                        try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, ga_nm, lora_rank, h);
                }

                const al_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.A_log", .{ l, kda_pfx }) catch unreachable;
                const ale = source.find(al_nm) orelse return error.MissingTensor;
                const al_idx = entryIndexOf(entry_base_ptr, ale);
                const al_dt = amfToScalarDType(try ale.dataType()) orelse return error.UnsupportedDType;

                const dt_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.dt_bias", .{ l, kda_pfx }) catch unreachable;
                const dte = source.find(dt_nm) orelse return error.MissingTensor;
                const dt_idx = entryIndexOf(entry_base_ptr, dte);
                const dt_dt = amfToScalarDType(try dte.dataType()) orelse return error.UnsupportedDType;

                var q_cw: ?metal.BufferBinding = null;
                var k_cw: ?metal.BufferBinding = null;
                var v_cw: ?metal.BufferBinding = null;
                var conv_w_dt: hybrid.ScalarDType = .f32;
                var conv_k: u32 = 0;
                const qcw_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.q_conv1d.weight", .{ l, kda_pfx }) catch unreachable;
                if (source.find(qcw_nm)) |qcwe| {
                    const kcw_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.k_conv1d.weight", .{ l, kda_pfx }) catch unreachable;
                    const kcwe = source.find(kcw_nm) orelse return error.MissingTensor;
                    const vcw_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.v_conv1d.weight", .{ l, kda_pfx }) catch unreachable;
                    const vcwe = source.find(vcw_nm) orelse return error.MissingTensor;
                    const qcw_idx = entryIndexOf(entry_base_ptr, qcwe);
                    const kcw_idx = entryIndexOf(entry_base_ptr, kcwe);
                    const vcw_idx = entryIndexOf(entry_base_ptr, vcwe);
                    q_cw = .{ .buffer = weight_shards[entry_shard[qcw_idx]].buffer, .offset = entry_offsets[qcw_idx] };
                    k_cw = .{ .buffer = weight_shards[entry_shard[kcw_idx]].buffer, .offset = entry_offsets[kcw_idx] };
                    v_cw = .{ .buffer = weight_shards[entry_shard[vcw_idx]].buffer, .offset = entry_offsets[vcw_idx] };
                    conv_w_dt = amfToScalarDType(try qcwe.dataType()) orelse return error.UnsupportedDType;
                    conv_k = if (qcwe.rank >= 3) @intCast(qcwe.shape[2]) else @intCast(qcwe.shape[1]);
                } else {
                    const ucw_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.conv1d.weight", .{ l, kda_pfx }) catch unreachable;
                    if (source.find(ucw_nm)) |ucwe| {
                        const ucw_idx = entryIndexOf(entry_base_ptr, ucwe);
                        const base_buf = weight_shards[entry_shard[ucw_idx]].buffer;
                        const base_off = entry_offsets[ucw_idx];
                        conv_w_dt = amfToScalarDType(try ucwe.dataType()) orelse return error.UnsupportedDType;
                        conv_k = if (ucwe.rank >= 3) @intCast(ucwe.shape[2]) else @intCast(ucwe.shape[1]);
                        const elem_b: u64 = if (conv_w_dt == .f32) 4 else 2;
                        const part_bytes: u64 = @as(u64, qkv_d) * conv_k * elem_b;
                        q_cw = .{ .buffer = base_buf, .offset = base_off };
                        k_cw = .{ .buffer = base_buf, .offset = base_off + part_bytes };
                        v_cw = .{ .buffer = base_buf, .offset = base_off + 2 * part_bytes };
                    }
                }

                const on_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.o_norm.weight", .{ l, kda_pfx }) catch unreachable;
                const out_norm: ?qwen3.NormBinding = if (source.find(on_nm) != null)
                    try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, on_nm, kda_hd)
                else blk_on: {
                    const nn_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.norm.weight", .{ l, kda_pfx }) catch unreachable;
                    break :blk_on if (source.find(nn_nm) != null)
                        try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, nn_nm, kda_hd)
                    else
                        null;
                };

                const tk_r = try tr_arena.allocAligned(@as(usize, max_m) * qkv_d * 2, 64);
                const tv_r = try tr_arena.allocAligned(@as(usize, max_m) * qkv_d * 2, 64);
                const tg_r = try tr_arena.allocAligned(@as(usize, max_m) * qkv_d * 4, 64);
                const tb_r = try tr_arena.allocAligned(@as(usize, max_m) * n_kda_h * 4, 64);
                const tqr_r = try tr_arena.allocAligned(@as(usize, max_m) * qkv_d * 2, 64);
                const tkr_r = try tr_arena.allocAligned(@as(usize, max_m) * qkv_d * 2, 64);
                const tvr_r = try tr_arena.allocAligned(@as(usize, max_m) * qkv_d * 2, 64);

                const conv_hist = if (conv_k > 1) conv_k - 1 else 1;
                const conv_d = 3 * qkv_d;
                const cs_off: u64 = if (kda_conv_contig_ok and conv_hist <= kda_conv_hist and kda_conv_layer_stride_bytes > 0)
                    kda_conv_base_off + @as(u64, kda_cursor) * @as(u64, @intCast(kda_conv_layer_stride_bytes))
                else blk_kcs: {
                    kda_conv_contig_ok = false;
                    const cs_r = try scratch_arena.allocAligned(@as(usize, conv_hist) * conv_d * 2, 64);
                    @memset(cs_r, 0);
                    break :blk_kcs scratch_arena.offsetOf(cs_r.ptr);
                };
                const cst_r = try scratch_arena.allocAligned(@as(usize, conv_hist) * conv_d * 2, 64);
                @memset(cst_r, 0);

                attn_union = .{ .kda = .{
                    .kda_idx = kda_cursor,
                    .lora_rank = lora_rank,
                    .no_kda_lora = use_no_kda_lora,
                    .q_proj = q_p,
                    .k_proj = k_p,
                    .v_proj = v_p,
                    .b_proj = b_p,
                    .f_a_proj = fa_p,
                    .f_b_proj = fb_p,
                    .g_a_proj = ga_p,
                    .g_b_proj = gb_p,
                    .f_proj = f_dense_p,
                    .g_proj = g_dense_p,
                    .o_proj = o_p,
                    .fused_qkvbfg_a_proj = fused_p,
                    .q_conv_w = q_cw,
                    .k_conv_w = k_cw,
                    .v_conv_w = v_cw,
                    .conv_w_dtype = conv_w_dt,
                    .conv_k = conv_k,
                    .a_log = .{ .buffer = weight_shards[entry_shard[al_idx]].buffer, .offset = entry_offsets[al_idx] },
                    .a_log_dtype = al_dt,
                    .dt_bias = .{ .buffer = weight_shards[entry_shard[dt_idx]].buffer, .offset = entry_offsets[dt_idx] },
                    .dt_bias_dtype = dt_dt,
                    .o_norm = out_norm,
                    .tree_k_off = scratch_arena.offsetOf(tk_r.ptr),
                    .tree_v_off = scratch_arena.offsetOf(tv_r.ptr),
                    .tree_g_off = scratch_arena.offsetOf(tg_r.ptr),
                    .tree_beta_off = scratch_arena.offsetOf(tb_r.ptr),
                    .tree_q_raw_off = scratch_arena.offsetOf(tqr_r.ptr),
                    .tree_k_raw_off = scratch_arena.offsetOf(tkr_r.ptr),
                    .tree_v_raw_off = scratch_arena.offsetOf(tvr_r.ptr),
                    .conv_state_off = cs_off,
                    .conv_state_tmp_off = scratch_arena.offsetOf(cst_r.ptr),
                } };
                kda_cursor += 1;
                layer_attn_bytes = if (use_no_kda_lora)
                    (q_p.alg_bytes + k_p.alg_bytes + v_p.alg_bytes + b_p.alg_bytes +
                        (if (f_dense_p) |fp| fp.alg_bytes else 0) +
                        (if (g_dense_p) |gp| gp.alg_bytes else 0) + o_p.alg_bytes)
                else
                    ((if (fused_p) |fp| fp.alg_bytes else (q_p.alg_bytes + k_p.alg_bytes + v_p.alg_bytes + b_p.alg_bytes + fa_p.alg_bytes + ga_p.alg_bytes)) +
                        fb_p.alg_bytes + gb_p.alg_bytes + o_p.alg_bytes);
            },
            .mla_dsa => {
                const idx_mode = config.dsaIndexerMode(l);
                const n_heads: u32 = config.num_attention_heads;
                const kv_rank: u32 = config.kv_lora_rank;
                const q_rank: u32 = config.q_lora_rank;
                const d_nope: u32 = config.qk_nope_head_dim;
                const d_rope: u32 = config.qk_rope_head_dim;
                const d_v: u32 = config.v_head_dim;

                const qa_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_a_proj", .{l}) catch unreachable;
                const qa_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, qa_nm, q_rank, h);
                const qan_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_a_layernorm.weight", .{l}) catch unreachable;
                const qan = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, qan_nm, q_rank);
                const qb_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_b_proj", .{l}) catch unreachable;
                const qb_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, qb_nm, config.mlaQDim(), q_rank);
                const kva_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.kv_a_proj_with_mqa", .{l}) catch unreachable;
                const kva_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, kva_nm, config.mlaKvADim(), h);
                const kvan_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.kv_a_layernorm.weight", .{l}) catch unreachable;
                const kvan = try bindNorm(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, kvan_nm, kv_rank);
                const kvb_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.kv_b_proj", .{l}) catch unreachable;
                const kvb_p = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, kvb_nm, config.mlaKvBDim(), kv_rank);
                const o_nm1 = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj", .{l}) catch unreachable;
                const o_p = if (source.findWithWeight(o_nm1) != null)
                    try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, o_nm1, h, config.mlaVDim())
                else blk_od: {
                    const o_nm2 = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.dense", .{l}) catch unreachable;
                    break :blk_od try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, o_nm2, h, config.mlaVDim());
                };
                var mla_g_proj: ?qwen3.LinearBinding = null;
                var mla_g_head_wise: bool = config.mla_gate_head_wise;
                const mg_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.g_proj", .{l}) catch unreachable;
                if (source.findWithWeight(mg_nm)) |mg_e| {
                    const mg_rows: u32 = mg_e.shape[0];
                    if (mg_rows == n_heads) {
                        mla_g_head_wise = true;
                    } else if (mg_rows == config.mlaVDim()) {
                        mla_g_head_wise = false;
                    }
                    const expected_g_rows: u32 = if (mla_g_head_wise) n_heads else config.mlaVDim();
                    mla_g_proj = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, mg_nm, expected_g_rows, h);
                }

                // Startup-only dequantization of `kv_b_proj` into per-head `W_UK^T` & `W_UV` (0 hot-path allocs).
                const kvb_lookup = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.kv_b_proj", .{l}) catch unreachable;
                const kvb_entry = source.findWithWeight(kvb_lookup) orelse return error.MissingTensor;
                const kvb_idx = entryIndexOf(entry_base_ptr, kvb_entry);
                const kvb_raw = entry_slices[kvb_idx];
                const kvb_dt = try kvb_entry.dataType();

                const w_uk_t_heads = try allocator.alloc(qwen3.LinearBinding, n_heads);
                errdefer allocator.free(w_uk_t_heads);
                const w_uv_heads = try allocator.alloc(qwen3.LinearBinding, n_heads);
                errdefer allocator.free(w_uv_heads);

                const row_buf = try allocator.alloc(f32, kv_rank);
                defer allocator.free(row_buf);
                const per_head_rows: usize = d_nope + d_v;
                for (0..n_heads) |hd| {
                    const uk_raw = try scratch_arena.allocAligned(@as(usize, kv_rank) * d_nope * 2, 64);
                    const uk_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, uk_raw[0 .. @as(usize, kv_rank) * d_nope * 2]));
                    for (0..d_nope) |c| {
                        try decodeMatrixRowF32(kvb_entry, kvb_dt, kvb_raw, hd * per_head_rows + c, kv_rank, row_buf);
                        for (0..kv_rank) |r| {
                            uk_f16[r * d_nope + c] = @floatCast(row_buf[r]);
                        }
                    }
                    w_uk_t_heads[hd] = .{
                        .weight = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(uk_raw.ptr) },
                        .scale_bias = null,
                        .n = kv_rank,
                        .k = d_nope,
                        .dtype = .f16,
                        .alg_bytes = @as(u64, kv_rank) * d_nope * 2,
                    };

                    const uv_raw = try scratch_arena.allocAligned(@as(usize, d_v) * kv_rank * 2, 64);
                    const uv_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, uv_raw[0 .. @as(usize, d_v) * kv_rank * 2]));
                    for (0..d_v) |j| {
                        try decodeMatrixRowF32(kvb_entry, kvb_dt, kvb_raw, hd * per_head_rows + d_nope + j, kv_rank, row_buf);
                        for (0..kv_rank) |r| {
                            uv_f16[j * kv_rank + r] = @floatCast(row_buf[r]);
                        }
                    }
                    w_uv_heads[hd] = .{
                        .weight = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(uv_raw.ptr) },
                        .scale_bias = null,
                        .n = d_v,
                        .k = kv_rank,
                        .dtype = .f16,
                        .alg_bytes = @as(u64, d_v) * kv_rank * 2,
                    };
                }

                const tl_raw = try tr_arena.allocAligned(@as(usize, max_m) * kv_rank * 2, 64);
                const tr_raw = try tr_arena.allocAligned(@as(usize, max_m) * @max(d_rope, 2) * 2, 64);
                const tree_lat_off = scratch_arena.offsetOf(tl_raw.ptr);
                const tree_rope_off = scratch_arena.offsetOf(tr_raw.ptr);

                var idx_wq_b: ?qwen3.LinearBinding = null;
                var idx_wk: ?qwen3.LinearBinding = null;
                var idx_k_norm_w: ?metal.BufferBinding = null;
                var idx_k_norm_w_dt: hybrid.ScalarDType = .bf16;
                var idx_k_norm_b: ?metal.BufferBinding = null;
                var idx_k_norm_b_dt: hybrid.ScalarDType = .bf16;
                var idx_weights_proj: ?qwen3.LinearBinding = null;
                var idx_kpool_gate: ?qwen3.LinearBinding = null;
                var idx_kpool_ape: ?metal.BufferBinding = null;
                var idx_kpool_ape_dt: hybrid.ScalarDType = .bf16;
                var tree_idx_k_off: u64 = 0;
                var tree_idx_gate_off: u64 = 0;
                var full_slot: u32 = 0;

                if (idx_mode == .full) {
                    const idx_pfx: []const u8 = blk_ip: {
                        const probe = std.fmt.bufPrint(&name_buf, "layers.{d}.attn.idx.wk", .{l}) catch unreachable;
                        if (source.findWithWeight(probe) != null) break :blk_ip "attn.idx";
                        break :blk_ip "self_attn.indexer";
                    };
                    const wqb_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.wq_b", .{ l, idx_pfx }) catch unreachable;
                    idx_wq_b = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, wqb_nm, config.index_n_heads * config.index_head_dim, q_rank);
                    const wk_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.wk", .{ l, idx_pfx }) catch unreachable;
                    idx_wk = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, wk_nm, config.index_head_dim, h);
                    const wp_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.weights_proj", .{ l, idx_pfx }) catch unreachable;
                    idx_weights_proj = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, wp_nm, config.index_n_heads, h);

                    const knw_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.k_norm.weight", .{ l, idx_pfx }) catch unreachable;
                    const knw_e = source.find(knw_nm) orelse return error.MissingTensor;
                    const knw_idx = entryIndexOf(entry_base_ptr, knw_e);
                    idx_k_norm_w = .{ .buffer = weight_shards[entry_shard[knw_idx]].buffer, .offset = entry_offsets[knw_idx] };
                    idx_k_norm_w_dt = amfToScalarDType(try knw_e.dataType()) orelse return error.UnsupportedDType;

                    const knb_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.k_norm.bias", .{ l, idx_pfx }) catch unreachable;
                    if (source.find(knb_nm)) |knb_e| {
                        const knb_idx = entryIndexOf(entry_base_ptr, knb_e);
                        idx_k_norm_b = .{ .buffer = weight_shards[entry_shard[knb_idx]].buffer, .offset = entry_offsets[knb_idx] };
                        idx_k_norm_b_dt = amfToScalarDType(try knb_e.dataType()) orelse return error.UnsupportedDType;
                    }

                    if (config.index_kpool > 1) {
                        const kg_nm1 = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.kpool_gate", .{ l, idx_pfx }) catch unreachable;
                        const kg_nm: []const u8 = if (source.findWithWeight(kg_nm1) != null)
                            kg_nm1
                        else
                            std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.index_kpool_compress_gate", .{ l, idx_pfx }) catch unreachable;
                        idx_kpool_gate = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, kg_nm, config.index_head_dim, h);

                        const ka_nm1 = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.kpool_ape", .{ l, idx_pfx }) catch unreachable;
                        const ka_e = source.find(ka_nm1) orelse blk_ka: {
                            const ka_nm2 = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.index_kpool_compress_ape", .{ l, idx_pfx }) catch unreachable;
                            break :blk_ka source.find(ka_nm2) orelse return error.MissingTensor;
                        };
                        const ka_idx = entryIndexOf(entry_base_ptr, ka_e);
                        idx_kpool_ape = .{ .buffer = weight_shards[entry_shard[ka_idx]].buffer, .offset = entry_offsets[ka_idx] };
                        idx_kpool_ape_dt = amfToScalarDType(try ka_e.dataType()) orelse return error.UnsupportedDType;

                        const tig_raw = try tr_arena.allocAligned(@as(usize, max_m) * config.index_head_dim * 2, 64);
                        tree_idx_gate_off = scratch_arena.offsetOf(tig_raw.ptr);
                    }

                    const tik_raw = try tr_arena.allocAligned(@as(usize, max_m) * config.index_head_dim * 2, 64);
                    tree_idx_k_off = scratch_arena.offsetOf(tik_raw.ptr);
                    full_slot = dsa_full_cursor;
                    dsa_full_cursor += 1;
                }

                attn_union = .{ .mla_dsa = .{
                    .mla_idx = mla_dsa_cursor,
                    .indexer_mode = idx_mode,
                    .full_idx_slot = full_slot,
                    .q_a_proj = qa_p,
                    .q_a_norm = qan,
                    .q_b_proj = qb_p,
                    .kv_a_proj = kva_p,
                    .kv_a_norm = kvan,
                    .kv_b_proj = kvb_p,
                    .g_proj = mla_g_proj,
                    .g_proj_head_wise = mla_g_head_wise,
                    .o_proj = o_p,
                    .w_uk_t_heads = w_uk_t_heads,
                    .w_uv_heads = w_uv_heads,
                    .idx_wq_b = idx_wq_b,
                    .idx_wk = idx_wk,
                    .idx_k_norm_w = idx_k_norm_w,
                    .idx_k_norm_w_dtype = idx_k_norm_w_dt,
                    .idx_k_norm_b = idx_k_norm_b,
                    .idx_k_norm_b_dtype = idx_k_norm_b_dt,
                    .idx_weights_proj = idx_weights_proj,
                    .idx_kpool_gate = idx_kpool_gate,
                    .idx_kpool_ape = idx_kpool_ape,
                    .idx_kpool_ape_dtype = idx_kpool_ape_dt,
                    .tree_latent_off = tree_lat_off,
                    .tree_rope_off = tree_rope_off,
                    .tree_idx_k_off = tree_idx_k_off,
                    .tree_idx_gate_off = tree_idx_gate_off,
                } };
                mla_dsa_cursor += 1;
                layer_attn_bytes = qa_p.alg_bytes + qb_p.alg_bytes + kva_p.alg_bytes + kvb_p.alg_bytes + o_p.alg_bytes +
                    (if (mla_g_proj) |gp| gp.alg_bytes else 0) +
                    (if (idx_wq_b) |w| w.alg_bytes else 0) +
                    (if (idx_wk) |w| w.alg_bytes else 0) +
                    (if (idx_weights_proj) |w| w.alg_bytes else 0) +
                    (if (idx_kpool_gate) |w| w.alg_bytes else 0);
            },
        }

        var lw: GraphLayerWeights = .{
            .shard_idx = 0,
            .input_layernorm = in_ln,
            .post_attention_layernorm = post_ln,
            .has_input_layernorm = has_in_ln,
            .has_post_attention_layernorm = has_post_ln,
            .gr = gr_w,
            .qwen4_hc = qwen4_hc_w,
            .qwen4_ple = qwen4_ple_w,
            .ds_engram = ds_engram_w,
            .mhc = mhc_w,
            .mhc_s20 = mhc_s20_w,
            .attn = attn_union,
        };

        switch (config.layerFfnKind(l)) {
            .dense_swiglu => {
                const gp_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj", .{l}) catch unreachable;
                lw.dense_gate = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, gp_nm, config.intermediate_size, h);
                const up_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj", .{l}) catch unreachable;
                lw.dense_up = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, up_nm, config.intermediate_size, h);
                const dp_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj", .{l}) catch unreachable;
                lw.dense_down = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, dp_nm, h, config.intermediate_size);
                total_layers_static_bytes += layer_attn_bytes + lw.dense_gate.alg_bytes + lw.dense_up.alg_bytes + lw.dense_down.alg_bytes;
            },
            .moe_swiglu => {
                // Router (`layers.{l}.{mlp,ffn}.gate{.weight}`)
                const r_nm_w = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate.weight", .{l}) catch unreachable;
                const re = source.find(r_nm_w) orelse blk_r1: {
                    const r_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate", .{l}) catch unreachable;
                    break :blk_r1 source.find(r_nm) orelse blk_r2: {
                        const f_nm_w = std.fmt.bufPrint(&name_buf, "layers.{d}.ffn.gate.weight", .{l}) catch unreachable;
                        break :blk_r2 source.find(f_nm_w) orelse blk_r3: {
                            const f_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ffn.gate", .{l}) catch unreachable;
                            break :blk_r3 source.find(f_nm) orelse return error.MissingTensor;
                        };
                    };
                };
                const r_idx = entryIndexOf(entry_base_ptr, re);
                const r_si = entry_shard[r_idx];
                lw.router_binding = .{ .buffer = weight_shards[r_si].buffer, .offset = entry_offsets[r_idx] };
                const rdt = try re.dataType();
                lw.router_amf_dtype = rdt;
                lw.router_group_size = re.group_size;
                lw.router_tensor_scale_per_row = dequant.isTensorScalePerRow(rdt, config.num_experts, re.params_bytes);
                if (dequant.usesQuantFormats(rdt, re.group_size)) {
                    lw.router_scale_bias = if (re.params_bytes > 0)
                        .{ .buffer = weight_shards[r_si].buffer, .offset = entry_offsets[r_idx] + re.params_offset }
                    else
                        null;
                    lw.router_dtype = .f16;
                } else if (amfToWeightDType(rdt)) |wdt| {
                    if (wdt.isQuantized()) {
                        lw.router_quant_dtype = wdt;
                        lw.router_scale_bias = .{ .buffer = weight_shards[r_si].buffer, .offset = entry_offsets[r_idx] + re.params_offset };
                    } else {
                        lw.router_dtype = if (wdt == .bf16) .bf16 else .f16;
                    }
                } else if (rdt == .f32) {
                    lw.router_dtype = .f32;
                } else return error.UnsupportedDType;

                // Optional MoE router `e_score_correction_bias` (`layers.{l}.{mlp,ffn}.gate.bias`).
                const rb_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate.bias", .{l}) catch unreachable;
                const rb_entry = source.find(rb_nm) orelse blk_rb1: {
                    const rb_alt_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate.e_score_correction_bias", .{l}) catch unreachable;
                    break :blk_rb1 source.find(rb_alt_nm) orelse blk_rb2: {
                        const fb_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ffn.gate.bias", .{l}) catch unreachable;
                        break :blk_rb2 source.find(fb_nm) orelse blk_rb3: {
                            const fb_alt = std.fmt.bufPrint(&name_buf, "layers.{d}.ffn.gate.e_score_correction_bias", .{l}) catch unreachable;
                            break :blk_rb3 source.find(fb_alt);
                        };
                    };
                };
                if (rb_entry) |rbe| {
                    const rb_idx = entryIndexOf(entry_base_ptr, rbe);
                    lw.router_bias = .{ .buffer = weight_shards[entry_shard[rb_idx]].buffer, .offset = entry_offsets[rb_idx] };
                    lw.router_bias_dtype = switch (try rbe.dataType()) {
                        .f16 => .f16,
                        .bf16 => .bf16,
                        .f32 => .f32,
                        else => return error.UnsupportedDType,
                    };
                }
                const rbvl_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ffn.gate.bias_vl", .{l}) catch unreachable;
                if (source.find(rbvl_nm)) |rbvle| {
                    const rv_idx = entryIndexOf(entry_base_ptr, rbvle);
                    lw.router_bias_vl = .{ .buffer = weight_shards[entry_shard[rv_idx]].buffer, .offset = entry_offsets[rv_idx] };
                    lw.router_bias_vl_dtype = switch (try rbvle.dataType()) {
                        .f16 => .f16,
                        .bf16 => .bf16,
                        .f32 => .f32,
                        else => return error.UnsupportedDType,
                    };
                }

                // Optional `shared_expert` / `shared_experts` + `shared_expert_gate` (`G7` / `G27` / `G28` / `M9.4`).
                var sh_root: ?[]const u8 = null;
                var sh_is_w123 = false;
                const sg_s_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.shared_expert.gate_proj", .{l}) catch unreachable;
                if (source.findWithWeight(sg_s_nm) != null) {
                    sh_root = "mlp.shared_expert";
                } else {
                    const sg_p_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.shared_experts.gate_proj", .{l}) catch unreachable;
                    if (source.findWithWeight(sg_p_nm) != null) {
                        sh_root = "mlp.shared_experts";
                    } else {
                        const sg_f_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ffn.shared_experts.w1", .{l}) catch unreachable;
                        if (source.findWithWeight(sg_f_nm) != null) {
                            sh_root = "ffn.shared_experts";
                            sh_is_w123 = true;
                        }
                    }
                }
                if (sh_root) |sr| {
                    const sh_inter = if (config.shared_expert_intermediate_size > 0) config.shared_expert_intermediate_size else config.moe_intermediate_size;
                    const g_sfx: []const u8 = if (sh_is_w123) "w1" else "gate_proj";
                    const u_sfx: []const u8 = if (sh_is_w123) "w3" else "up_proj";
                    const d_sfx: []const u8 = if (sh_is_w123) "w2" else "down_proj";
                    const sg_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.{s}", .{ l, sr, g_sfx }) catch unreachable;
                    const sg = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, sg_nm, sh_inter, h);
                    const su_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.{s}", .{ l, sr, u_sfx }) catch unreachable;
                    const su = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, su_nm, sh_inter, h);
                    const sd_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.{s}", .{ l, sr, d_sfx }) catch unreachable;
                    const sd = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, sd_nm, h, sh_inter);
                    lw.shared_expert = .{
                        .gate_qweight_offset = sg.weight.offset,
                        .gate_sb_offset = if (sg.scale_bias) |b| b.offset else 0,
                        .up_qweight_offset = su.weight.offset,
                        .up_sb_offset = if (su.scale_bias) |b| b.offset else 0,
                        .down_qweight_offset = sd.weight.offset,
                        .down_sb_offset = if (sd.scale_bias) |b| b.offset else 0,
                    };
                    lw.shared_expert_buf = sg.weight.buffer;
                    lw.shared_expert_dtype = sg.dtype;
                    lw.shared_expert_amf_dtype = sg.effectiveAmfDType();
                    lw.shared_expert_group_size = sg.group_size;
                    lw.shared_expert_tensor_scale_per_row = sg.tensor_scale_per_row;
                    lw.shared_expert_up_amf_dtype = su.effectiveAmfDType();
                    lw.shared_expert_up_group_size = su.group_size;
                    lw.shared_expert_up_tensor_scale_per_row = su.tensor_scale_per_row;
                    lw.shared_expert_down_amf_dtype = sd.effectiveAmfDType();
                    lw.shared_expert_down_group_size = sd.group_size;
                    lw.shared_expert_down_tensor_scale_per_row = sd.tensor_scale_per_row;
                    layer_attn_bytes += sg.alg_bytes + su.alg_bytes + sd.alg_bytes;

                    const sgate_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.shared_expert_gate.weight", .{l}) catch unreachable;
                    if (source.find(sgate_nm)) |sge| {
                        const sg_idx = entryIndexOf(entry_base_ptr, sge);
                        lw.shared_gate_weight = .{ .buffer = weight_shards[entry_shard[sg_idx]].buffer, .offset = entry_offsets[sg_idx] };
                        lw.shared_gate_dtype = switch (try sge.dataType()) {
                            .bf16 => .bf16,
                            .f16 => .f16,
                            .f32 => .f32,
                            else => return error.UnsupportedDType,
                        };
                    } else {
                        const sgate_q_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.shared_expert_gate", .{l}) catch unreachable;
                        if (source.find(sgate_q_nm) != null) {
                            const sg_lin = try bindLinear(source, weight_shards, entry_shard, entry_offsets, entry_slices, entry_base_ptr, sgate_q_nm, 1, h);
                            const qf_sg_dt = quant_formats.DType.fromAmf(sg_lin.effectiveAmfDType()) orelse return error.UnsupportedDType;
                            const sg_f32_tmp = try allocator.alloc(f32, h);
                            defer allocator.free(sg_f32_tmp);
                            quant_formats.dequantRowCpuRef(
                                qf_sg_dt,
                                sg_lin.group_size,
                                sg_lin.weight_host,
                                sg_lin.scale_bias_host orelse &.{},
                                0,
                                1,
                                h,
                                sg_f32_tmp,
                            ) catch return error.UnsupportedDType;
                            const sg_f16_raw = try scratch_arena.allocAligned(@as(usize, h) * @sizeOf(f16), 64);
                            const sg_f16_slice = std.mem.bytesAsSlice(f16, @as([]align(2) u8, @alignCast(sg_f16_raw[0 .. @as(usize, h) * @sizeOf(f16)])));
                            for (0..h) |di| {
                                sg_f16_slice[di] = @floatCast(sg_f32_tmp[di]);
                            }
                            lw.shared_gate_weight = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(sg_f16_raw.ptr) };
                            lw.shared_gate_dtype = .f16;
                            layer_attn_bytes += sg_lin.alg_bytes;
                        }
                    }
                }

                // Routed experts table `[num_experts]ExpertWeights` (`E <= 1024`, supports `mlp.experts.{e}.{gate,up,down}_proj` & `ffn.experts.{e}.{w1,w3,w2}`).
                const exp_probe_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.ffn.experts.0.w1", .{l}) catch unreachable;
                const exp_is_ffn_w123 = (source.findWithWeight(exp_probe_nm) != null);
                const exp_pfx: []const u8 = if (exp_is_ffn_w123) "ffn" else "mlp";
                const exp_g_sfx: []const u8 = if (exp_is_ffn_w123) "w1" else "gate_proj";
                const exp_u_sfx: []const u8 = if (exp_is_ffn_w123) "w3" else "up_proj";
                const exp_d_sfx: []const u8 = if (exp_is_ffn_w123) "w2" else "down_proj";

                const tbl_raw = try scratch_arena.allocAligned(@as(usize, config.num_experts) * @sizeOf(moe.ExpertWeights), 64);
                const tbl: []moe.ExpertWeights = @alignCast(std.mem.bytesAsSlice(moe.ExpertWeights, tbl_raw[0 .. @as(usize, config.num_experts) * @sizeOf(moe.ExpertWeights)]));
                const dt_raw = try scratch_arena.allocAligned(config.num_experts, 64);
                @memset(dt_raw, 0);
                lw.expert_table = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tbl_raw.ptr) };
                lw.expert_table_host = tbl;

                var first_dt: ?quant.WeightDType = null;
                var first_amf_dt: ?amf.DType = null;
                var hetero = false;
                var layer_uses_qf_moe = false;
                var custom_desc_count: usize = 0;
                for (0..config.num_experts) |e| {
                    const is_remote_peer = if (effective_cluster_plan) |plan| !plan.isLocal(@intCast(e)) else false;
                    if (is_remote_peer) continue;
                    const g_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.experts.{d}.{s}", .{ l, exp_pfx, e, exp_g_sfx }) catch unreachable;
                    const ge = source.findWithWeight(g_nm) orelse return error.MissingTensor;
                    const d_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.experts.{d}.{s}", .{ l, exp_pfx, e, exp_d_sfx }) catch unreachable;
                    const de = source.findWithWeight(d_nm) orelse return error.MissingTensor;
                    const g_amf = try ge.dataType();
                    const d_amf = try de.dataType();
                    if (dequant.usesQuantFormats(g_amf, ge.group_size) or
                        dequant.usesQuantFormats(d_amf, de.group_size) or
                        g_amf != d_amf or ge.group_size != de.group_size)
                    {
                        layer_uses_qf_moe = true;
                        break;
                    }
                }
                lw.uses_quant_formats_moe = layer_uses_qf_moe;

                var exp_buf: metal.Buffer = weight_shards[0].buffer;
                if (effective_cluster_plan != null) {
                    lw.expert_sources = try allocator.alloc(expert.ExpertSource, config.num_experts);
                }
                for (0..config.num_experts) |e| {
                    const is_remote_peer = if (effective_cluster_plan) |plan| !plan.isLocal(@intCast(e)) else false;
                    if (is_remote_peer) {
                        const plan = effective_cluster_plan.?;
                        lw.has_remote_experts = true;
                        tbl[e] = std.mem.zeroes(moe.ExpertWeights);
                        dt_raw[e] = if (layer_uses_qf_moe) 0 else @backingInt(first_dt orelse .q3_affine);
                        const remote_len: u64 = if (single_expert_bytes > 0)
                            try page.alignUp(single_expert_bytes)
                        else
                            page.APPLE_PAGE_SIZE;
                        lw.expert_sources[e] = try plan.buildExpertSource(@intCast(l), @intCast(e), null, 0, remote_len);
                        continue;
                    }
                    const g_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.experts.{d}.{s}", .{ l, exp_pfx, e, exp_g_sfx }) catch unreachable;
                    const ge = source.findWithWeight(g_nm) orelse return error.MissingTensor;
                    const u_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.experts.{d}.{s}", .{ l, exp_pfx, e, exp_u_sfx }) catch unreachable;
                    const ue = source.findWithWeight(u_nm) orelse return error.MissingTensor;
                    const d_nm = std.fmt.bufPrint(&name_buf, "layers.{d}.{s}.experts.{d}.{s}", .{ l, exp_pfx, e, exp_d_sfx }) catch unreachable;
                    const de = source.findWithWeight(d_nm) orelse return error.MissingTensor;

                    const g_amf = try ge.dataType();
                    const d_amf = try de.dataType();
                    if (!dequant.isSupportedLinearAmfDType(g_amf) or !dequant.isSupportedLinearAmfDType(d_amf)) {
                        return error.UnsupportedDType;
                    }
                    const wdt = dequant.legacyWeightDTypeForAmf(g_amf);
                    if (first_dt == null) {
                        first_dt = wdt;
                        first_amf_dt = g_amf;
                    }
                    if (layer_uses_qf_moe) {
                        const desc: moe.MoeSchemeDesc = .{
                            .gate_up_dtype = g_amf,
                            .gate_up_group_size = ge.group_size,
                            .gate_up_tensor_scale_per_row = dequant.isTensorScalePerRow(g_amf, config.moe_intermediate_size, ge.params_bytes),
                            .down_dtype = d_amf,
                            .down_group_size = de.group_size,
                            .down_tensor_scale_per_row = dequant.isTensorScalePerRow(d_amf, h, de.params_bytes),
                        };
                        var bucket_idx: ?usize = null;
                        for (0..custom_desc_count) |bi| {
                            if (lw.expert_scheme_descs[bi].eql(desc)) {
                                bucket_idx = bi;
                                break;
                            }
                        }
                        if (bucket_idx == null) {
                            if (custom_desc_count >= moe.NUM_SCHEME_BUCKETS) return error.UnsupportedDType;
                            bucket_idx = custom_desc_count;
                            lw.expert_scheme_descs[custom_desc_count] = desc;
                            custom_desc_count += 1;
                        }
                        const bi = bucket_idx.?;
                        dt_raw[e] = @intCast(bi);
                        lw.expert_scheme_counts[bi] += 1;
                        if (custom_desc_count > 1) hetero = true;
                    } else {
                        if (first_dt.? != wdt) hetero = true;
                        dt_raw[e] = @backingInt(wdt);
                        lw.expert_scheme_counts[@backingInt(wdt)] += 1;
                        lw.expert_scheme_descs[@backingInt(wdt)] = moe.MoeSchemeDesc.uniform(g_amf, ge.group_size, false);
                    }

                    if ((try ge.tensorKind()) == .cold_expert) {
                        lw.has_cold_experts = true;
                        lw.cold_expert_count += 1;
                        var triple = try cache_mod.ColdExpertTriple.fromAmfEntries(cold_rt.?.amf_file.?.fd, 0, ge, ue, de);
                        // M9.12 (ADR-0030): per-triple remap onto the fast-media
                        // sidecar. All three projections present with matching
                        // blob CRCs -> sidecar fd at remapped offsets; all absent
                        // -> base file unchanged (graceful across retag-cold);
                        // partial hit or CRC mismatch -> hard ColdMediaMismatch.
                        if (cold_rt.?.sidecar_file) |*sf| {
                            // NB: entry names are taken from the entries themselves —
                            // g_nm/u_nm/d_nm alias one shared scratch `name_buf` whose
                            // contents the last bufPrint overwrote.
                            const gn = ge.nameSlice();
                            const un = ue.nameSlice();
                            const dn = de.nameSlice();
                            if (try cold_media.validateTripleRemap(&sf.parsed, gn, un, dn, ge.blob_crc32, ue.blob_crc32, de.blob_crc32)) {
                                const sge = sf.parsed.find(gn).?;
                                const sue = sf.parsed.find(un).?;
                                const sde = sf.parsed.find(dn).?;
                                triple = try cache_mod.ColdExpertTriple.fromAmfEntries(sf.fd, 0, sge, sue, sde);
                                cold_rt.?.sidecar_remapped_count += 1;
                            } else {
                                cold_rt.?.sidecar_fallback_count += 1;
                            }
                        }
                        try cold_rt.?.expert_cache.registerCold(@intCast(l), @intCast(e), triple);
                        cold_rt.?.cold_masks_by_layer[l].set(@intCast(e));
                        tbl[e] = std.mem.zeroes(moe.ExpertWeights);
                        if (lw.expert_sources.len > 0) {
                            const nvme_e = try expert.NvmeExpert.init(0, ge.blob_offset, try page.alignUp(ge.blob_bytes));
                            lw.expert_sources[e] = .{ .local_nvme_ssd = nvme_e };
                        }
                        if (single_expert_bytes == 0) single_expert_bytes = triple.totalBlobBytes();
                    } else {
                        const g_idx = entryIndexOf(entry_base_ptr, ge);
                        const u_idx = entryIndexOf(entry_base_ptr, ue);
                        const d_idx = entryIndexOf(entry_base_ptr, de);
                        exp_buf = weight_shards[entry_shard[g_idx]].buffer;
                        const ew: moe.ExpertWeights = .{
                            .gate_qweight_offset = entry_offsets[g_idx],
                            .gate_sb_offset = if (ge.params_bytes > 0) entry_offsets[g_idx] + ge.params_offset else 0,
                            .up_qweight_offset = entry_offsets[u_idx],
                            .up_sb_offset = if (ue.params_bytes > 0) entry_offsets[u_idx] + ue.params_offset else 0,
                            .down_qweight_offset = entry_offsets[d_idx],
                            .down_sb_offset = if (de.params_bytes > 0) entry_offsets[d_idx] + de.params_offset else 0,
                        };
                        tbl[e] = ew;
                        if (lw.expert_sources.len > 0) {
                            lw.expert_sources[e] = .{ .local_wired_ram = try expert.WiredExpert.init(entry_page_slices[g_idx]) };
                        }
                        if (cold_rt) |crt| {
                            try crt.expert_cache.registerHot(@intCast(l), @intCast(e), .{
                                .gate = try expert.WiredExpert.init(entry_page_slices[g_idx]),
                                .up = try expert.WiredExpert.init(entry_page_slices[u_idx]),
                                .down = try expert.WiredExpert.init(entry_page_slices[d_idx]),
                                .weights = ew,
                                .metal_buffer = exp_buf,
                            });
                        }
                        if (single_expert_bytes == 0) {
                            single_expert_bytes = ge.blob_bytes + ue.blob_bytes + de.blob_bytes;
                        }
                    }
                }
                lw.expert_weights_buf = exp_buf;
                lw.expert_weight_dtype = first_dt orelse .q3_affine;
                if (!layer_uses_qf_moe and !hetero) {
                    lw.expert_scheme_descs[0] = moe.MoeSchemeDesc.uniform(first_amf_dt orelse .q3_affine, 64, false);
                }
                lw.is_hetero_moe = hetero;
                if (hetero) {
                    lw.expert_dtypes_binding = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(dt_raw.ptr) };
                    lw.expert_dtypes_host = @ptrCast(dt_raw[0..config.num_experts]);
                }
                total_layers_non_expert_bytes += layer_attn_bytes;
            },
        }

        layers[l] = lw;
        layers_built += 1;
    }

    // --- 6. Optional PLE / Engram Store (`C10`, `F_NOCACHE`) ---
    var ple_rt: ?*PleRuntime = null;
    errdefer if (ple_rt) |prt| {
        allocator.free(prt.f32_tmp);
        prt.scratch.deinit(allocator);
        prt.store.deinit(allocator);
        allocator.destroy(prt);
    };
    const ple_max_m: u32 = @max(max_m, wide_prefill_max_tokens);
    var max_mh_heads_u8: u8 = 1;
    if (has_qwen4_ple) {
        for (layers) |ly| {
            if (ly.qwen4_ple) |pw| {
                max_mh_heads_u8 = @max(max_mh_heads_u8, @as(u8, @intCast(@min(pw.num_heads, ple_mod.PLE_MAX_NGRAM_HEADS))));
            }
        }
    }
    if (options.ple_paths.len > 0) {
        const prt = try allocator.create(PleRuntime);
        errdefer allocator.destroy(prt);
        const use_hy4_engram = config.m82_family.isHy4();
        const use_m94_multihead = (!use_hy4_engram) and (has_qwen4_ple or has_ds_engram);
        var store = try ple_mod.PleStore.open(allocator, options.ple_paths, .{
            .table_kind = if (use_hy4_engram or has_qwen4_ple) .ple_ngram else if (config.axes.memory_lookup_kind == .engram) .engram_conditional else null,
            .cache = .{
                .cache_pages = eff_ple_cache_pages,
                .max_inflight = ple_mod.DEFAULT_MAX_INFLIGHT,
                .io_backend = options.io_backend,
                .worker_count = aio.defaultEcoreWorkers(),
                .budget_override = wired_budget,
            },
        });
        errdefer store.deinit(allocator);
        if (has_ds_engram) {
            const sd: u32 = @max(@as(u32, 1), store.embed_dim);
            const eng_cols: u32 = @max(@as(u32, 1), max_ds_engram_emb_dim / sd);
            max_mh_heads_u8 = @max(max_mh_heads_u8, @as(u8, @intCast(@min(eng_cols, ple_mod.PLE_MAX_NGRAM_HEADS))));
        }
        const ple_dim: u32 = if (use_m94_multihead)
            @max(@as(u32, 1), @as(u32, max_mh_heads_u8) * store.embed_dim)
        else if (use_hy4_engram)
            @max(h, store.embed_dim)
        else
            h;
        var ple_scratch = if (use_m94_multihead)
            try ple_mod.LoopPleScratch.initMultiHead(
                allocator,
                @intCast(config.num_hidden_layers),
                @intCast(ple_max_m),
                max_mh_heads_u8,
                store.embed_dim,
                if (has_ds_engram) .engram_conditional else .ple_ngram,
                wired_budget,
            )
        else if (!use_hy4_engram and config.axes.memory_lookup_kind == .engram)
            try ple_mod.LoopPleScratch.initEngram(
                allocator,
                @intCast(config.num_hidden_layers),
                @intCast(ple_max_m),
                config.engram_num_heads,
                h,
                wired_budget,
            )
        else
            try ple_mod.LoopPleScratch.init(
                allocator,
                @intCast(config.num_hidden_layers),
                @intCast(ple_max_m),
                ple_dim,
                wired_budget,
            );
        errdefer ple_scratch.deinit(allocator);
        const f32_tmp = try allocator.alloc(f32, @as(usize, ple_max_m) * ple_dim);
        errdefer allocator.free(f32_tmp);
        total_wired_bytes += store.totalWiredBytes() + ple_scratch.totalWiredBytes();
        prt.* = .{ .store = store, .scratch = ple_scratch, .f32_tmp = f32_tmp };
        ple_rt = prt;
    }

    // --- 7. Optional SME2 Step-LoRA Loop Adapters (`W16`, inline or external `.amf`) ---
    var adapter_rt: ?*LoopAdapterRuntime = null;
    errdefer if (adapter_rt) |art| {
        art.deinit(allocator);
        allocator.destroy(art);
    };
    if (inline_loop_adapters > 0 or options.loop_adapter_amf_path != null) {
        adapter_rt = try loadStepLoraAdapters(
            allocator,
            source,
            entry_slices,
            entry_base_ptr,
            options.loop_adapter_amf_path,
            config,
            effective_max_loops,
            max_m,
            wired_budget,
            &total_wired_bytes,
            options.verify_crcs,
        );
    }

    const token_history = try allocator.alloc(u32, options.max_seq_len + @max(max_m, wide_prefill_max_tokens));
    errdefer allocator.free(token_history);
    @memset(token_history, 0);

    const ple_row_indices_host = try allocator.alloc(u64, ple_max_m);
    errdefer allocator.free(ple_row_indices_host);
    @memset(ple_row_indices_host, 0);

    const last_four_stream_hidden_host: []f32 = if (has_qwen4_hc) try allocator.alloc(f32, 4 * @as(usize, h)) else &.{};
    errdefer if (last_four_stream_hidden_host.len > 0) allocator.free(last_four_stream_hidden_host);
    if (last_four_stream_hidden_host.len > 0) @memset(last_four_stream_hidden_host, 0.0);

    const qwen4_ple_row_ids_host: []u64 = if (has_qwen4_ple or has_ds_engram)
        try allocator.alloc(u64, @as(usize, ple_max_m) * ple_mod.PLE_MAX_NGRAM_HEADS)
    else
        &.{};
    errdefer if (qwen4_ple_row_ids_host.len > 0) allocator.free(qwen4_ple_row_ids_host);
    if (qwen4_ple_row_ids_host.len > 0) @memset(qwen4_ple_row_ids_host, 0);

    const active_tile_phys_ring: []u32 = if (use_retired_q8) blk: {
        const ring = try allocator.alloc(u32, active_kv_chunks);
        for (0..active_kv_chunks) |ri| ring[ri] = @intCast(ri);
        break :blk ring;
    } else &.{};
    errdefer if (active_tile_phys_ring.len > 0) allocator.free(active_tile_phys_ring);

    const ced_encoder_sum_host: []f32 = if (config.isCausalEncDec()) try allocator.alloc(f32, h) else &.{};
    errdefer if (ced_encoder_sum_host.len > 0) allocator.free(ced_encoder_sum_host);
    if (ced_encoder_sum_host.len > 0) @memset(ced_encoder_sum_host, 0.0);
    const ced_encoder_summary_host: []f32 = if (config.isCausalEncDec()) try allocator.alloc(f32, h) else &.{};
    errdefer if (ced_encoder_summary_host.len > 0) allocator.free(ced_encoder_summary_host);
    if (ced_encoder_summary_host.len > 0) @memset(ced_encoder_summary_host, 0.0);
    const ced_last_decoder_hidden_host: []f32 = try allocator.alloc(f32, h);
    errdefer allocator.free(ced_last_decoder_hidden_host);
    @memset(ced_last_decoder_hidden_host, 0.0);
    const ced_tree_top_hidden_host: []f16 = try allocator.alloc(f16, @as(usize, max_m) * h);
    errdefer allocator.free(ced_tree_top_hidden_host);
    @memset(ced_tree_top_hidden_host, 0);

    const cluster_max_m: usize = @max(@as(usize, max_m), w_cap);
    const cluster_assignments: []transport.Assignment = if (options.cluster_coordinator != null)
        try allocator.alloc(transport.Assignment, cluster_max_m * max_top_k)
    else
        &.{};
    errdefer if (cluster_assignments.len > 0) allocator.free(cluster_assignments);
    const cluster_accum_f32: []f32 = if (options.cluster_coordinator != null)
        try allocator.alloc(f32, cluster_max_m * h)
    else
        &.{};
    errdefer if (cluster_accum_f32.len > 0) allocator.free(cluster_accum_f32);
    if (cluster_accum_f32.len > 0) @memset(cluster_accum_f32, 0.0);

    const tr_scratch_aligned = try page.alignUp(tree_scratch_bytes);
    var vision_state = try initGraphVisionState(
        allocator,
        device,
        library,
        &compute,
        resolved_chip_profile,
        wired_budget,
        &total_wired_bytes,
        resolved_vision_cfg,
        if (vis_sub_arena_opt) |*va| va else null,
        scratch_buf,
        if (vis_sub_arena_opt) |*va| scratch_arena.offsetOf(va.bytes().ptr) else 0,
        vis_aliased_saved_bytes,
        vis_scratch_bytes,
        tr_scratch_aligned,
        source,
        entries,
        weight_shards,
        entry_shard,
        entry_offsets,
        if (vis_sidecar_file) |*sf| sf else null,
        vis_sidecar_bytes,
        options.vision_coreml_path,
        options.vision_placement,
    );
    errdefer vision_state.deinit(allocator, compute);

    var vision_embed_cache_opt: ?vision_cache_mod.VisionEmbedCache = null;
    errdefer if (vision_embed_cache_opt) |*vc| vc.deinit(allocator);
    if (vision_state.runtime.isActive() and options.vision_embed_cache_mib > 0) {
        const vcfg = vision_state.runtime.config;
        const max_vis_toks = try vcfg.maxMergedTokens();
        const max_vis_bytes_raw = std.math.mul(usize, max_vis_toks, @as(usize, h) * @sizeOf(f16)) catch return error.Overflow;
        const max_entry_bytes = try page.alignUp(@max(vision_cache_mod.DEFAULT_SLOT_BYTES, max_vis_bytes_raw));
        const req_cache_bytes = std.math.mul(usize, options.vision_embed_cache_mib, 1024 * 1024) catch return error.Overflow;

        const vis_cache_budget: budget_mod.Budget = if (wired_budget.enforce_process_ledger)
            wired_budget
        else blk_vc_budget: {
            const rem_raw = wired_budget.limit_bytes -| total_wired_bytes;
            const rem_aligned = rem_raw - (rem_raw % page.APPLE_PAGE_SIZE);
            break :blk_vc_budget .{
                .limit_bytes = rem_aligned,
                .binding_limit = wired_budget.binding_limit,
                .raw_limit_bytes = rem_raw,
                .enforce_process_ledger = false,
            };
        };
        const vis_live_reclaimable: u64 = if (options.live_reclaimable_override != null)
            (live_reclaimable_bytes -| total_wired_bytes)
        else
            (try vmstat.Snapshot.capture()).liveZeroSwapReclaimableBytes();

        var vis_cache = vision_cache_mod.VisionEmbedCache.init(allocator, vis_cache_budget, .{
            .cache_bytes = req_cache_bytes,
            .max_entry_bytes = max_entry_bytes,
            .reserved_wired_bytes = options.external_wired_reserve_bytes,
            .live_reclaimable_bytes = if (options.strict_live_ram or options.live_reclaimable_override != null) vis_live_reclaimable else null,
            .live_ram_config = .{
                .live_safety_margin_bytes = options.live_safety_margin_bytes,
                .strict_live_ram = options.strict_live_ram,
            },
            .device = device,
            .compute = &compute,
        }) catch |err| switch (err) {
            error.BudgetExceeded, error.ExceedsLiveZeroSwapRam, error.WireLimitExceeded => vision_cache_mod.VisionEmbedCache{},
            else => return err,
        };
        if (vis_cache.isEnabled()) {
            total_wired_bytes += vis_cache.wiredBytes();
            vision_embed_cache_opt = vis_cache;
        } else {
            vis_cache.deinit(allocator);
        }
    }

    const aux_ids: [3]u32 = options.aux_layer_ids orelse if (config.dspark_target_layer_ids.len >= 3)
        .{ config.dspark_target_layer_ids[0], config.dspark_target_layer_ids[1], config.dspark_target_layer_ids[2] }
    else
        qwen3.defaultEagle3AuxLayerIds(config.num_hidden_layers);
    const embed_row_alg_bytes = embed.alg_bytes / config.vocab_size;
    const global_head_bytes = embed_row_alg_bytes + lm_head.alg_bytes;

    // `A2` ANE cross-layer expert predictor (ADR-0030 pending item 2): after
    // all cold experts are registered, in-memory compile the full-bank
    // overlapped router bank from the model's own RAW dequantized router gate
    // weights. qwen4-family hyper-connected hybrids feed the router directly
    // from `x_norm` (already normalized + HC-mixed), so no norm folding is
    // applied — unlike qwen3's post-attention-layernorm folding. Extraction
    // memory (~40 MiB fp16 for 40 layers) is transient and freed immediately
    // after compilation.
    if (cold_rt) |crt| {
        // Learned `.xlp` artifact (ADR-0030 item 2 continuation): when a path
        // is supplied the artifact is loaded and validated against the model
        // dimensions BEFORE any predictor compilation. Failure is fatal to
        // the load — a mismatched artifact would silently degrade admission
        // quality, which is exactly the failure mode prefetch counters exist
        // to surface.
        if (options.xlp_path) |xp| {
            const loaded = try xlp_mod.XlpPredictor.initFromFile(allocator, xp);
            if (!loaded.matchesConfig(config.num_hidden_layers, h, config.num_experts)) {
                loaded.deinit(allocator);
                return error.InvalidConfig;
            }
            crt.xlp = loaded;
        }
        const effective_ane_policy: graph_predictor.AnePolicy = if (!options.enable_ane_predictor or options.ane_policy == .off)
            .off
        else
            options.ane_policy;
        crt.ane_gate = graph_predictor.AneAutoGate.init(effective_ane_policy, crt.sidecar_remapped_count > 0);
        // The raw-linear ANE router bank is skipped when the learned artifact
        // is active or policy is `.off`: it would be compiled and never consulted.
        if (effective_ane_policy != .off and crt.xlp == null and config.num_experts > 0 and
            config.num_hidden_layers >= 2 and config.num_experts <= predictor_mod.MAX_EXPERTS)
        {
            const n_exp_us: usize = @intCast(config.num_experts);
            const h_us: usize = @intCast(h);
            const routers = try graph_predictor.extractAllRouterWeightsF16(
                allocator,
                weight_shards,
                layers,
                config,
                n_exp_us,
                h_us,
            );
            defer {
                for (routers) |r| allocator.free(r);
                allocator.free(routers);
            }
            const ro_slices = try allocator.alloc([]const f16, routers.len);
            defer allocator.free(ro_slices);
            for (routers, 0..) |r, i| ro_slices[i] = r;
            const pred_max_tok: u32 = @min(max_m, predictor_mod.MAX_BATCH_TOKENS);
            const lookahead: u32 = @min(@as(u32, 3), config.num_hidden_layers - 1);
            crt.ane_predictor = try graph_predictor.compileInMemory(
                allocator,
                device,
                config.num_hidden_layers,
                config.num_experts,
                h,
                config.maxLayerTopK(),
                lookahead,
                pred_max_tok,
                true,
                ro_slices,
            );
        }
    }

    const internal_total_ns = (try vmstat.nowNs()) -| t_internal0;
    load_timings.total_ns = load_timings.open_ns +| internal_total_ns;
    const internal_accounted = load_timings.open_ns +| load_timings.mlock_ns +|
        load_timings.pread_ns +| load_timings.crc_ns;
    load_timings.setup_ns = load_timings.total_ns -| internal_accounted;

    out.* = .{
        .config = config,
        .amf_header_crc32 = source.header().header_crc32,
        .amf_dir_crc32 = source.header().directory_crc32,
        .configured_max_loops = effective_max_loops,
        .effective_max_loops = effective_max_loops,
        .enable_loop_early_exit = options.enable_loop_early_exit,
        .early_exit_threshold = options.early_exit_threshold orelse config.axes.loop_schedule.early_exit_threshold,
        .max_seq_len = options.max_seq_len,
        .max_tree_nodes = max_m,
        .chunk_tokens = options.chunk_tokens,
        .num_chunks = num_chunks,
        .seq_len = 0,
        .timeout_ms = options.timeout_ms,
        .wired_budget_bytes = wired_budget.limit_bytes,
        .total_wired_bytes = total_wired_bytes,
        .enable_feature_taps = options.enable_feature_taps,
        .enable_aux_taps = options.enable_aux_taps,
        .aux_layer_ids = aux_ids,
        .device = device,
        .library = library,
        .compute = compute,
        .dequant_pipes = dequant_pipes,
        .attn_pipes = attn_pipes,
        .moe_pipes = moe_pipes,
        .hybrid_pipes = hybrid_pipes,
        .weight_shards = weight_shards,
        .scratch_arena = scratch_arena,
        .scratch_buf = scratch_buf,
        .gdn_arena = gdn_arena,
        .gr_arena = gr_arena,
        .gqa_kv_tiles = gqa_kv_tiles,
        .embed = embed,
        .final_norm = final_norm,
        .lm_head = lm_head,
        .early_exit_gate_host = early_exit_gate_host,
        .early_exit_gate_dtype = early_exit_gate_dtype,
        .layers = layers,
        .ple_rt = ple_rt,
        .cold_rt = cold_rt,
        .ane_admit_ranks = ane_admit_ranks,
        .ane_policy = if (!options.enable_ane_predictor or options.ane_policy == .off) .off else options.ane_policy,
        .cold_expert_min_weight = @max(@as(f32, 0.0), options.cold_expert_min_weight),
        .adapter_rt = adapter_rt,
        .token_history = token_history,
        .token_ids_host = @alignCast(std.mem.bytesAsSlice(u32, tok_raw[0 .. @as(usize, max_m) * 4])),
        .positions_host = @alignCast(std.mem.bytesAsSlice(u32, pos_raw[0 .. @as(usize, max_m) * 4])),
        .pos3d_host = @alignCast(std.mem.bytesAsSlice(hybrid.Pos3D, pos3d_raw[0 .. @as(usize, max_m) * @sizeOf(hybrid.Pos3D)])),
        .ancestor_masks_host = @alignCast(std.mem.bytesAsSlice(u64, msk_raw[0 .. @as(usize, max_m) * 8])),
        .out_token_ids_host = @alignCast(std.mem.bytesAsSlice(u32, out_tok_raw[0 .. logits_cap * 4])),
        .logits_host = @alignCast(std.mem.bytesAsSlice(f16, logits_raw[0 .. logits_cap * config.vocab_size * 2])),
        .logits_host_mut = @alignCast(std.mem.bytesAsSlice(f16, logits_raw[0 .. logits_cap * config.vocab_size * 2])),
        .topk_host = @alignCast(std.mem.bytesAsSlice(moe.TopKCandidate, topk_raw[0 .. @as(usize, max_m) * moe.MAX_TOP_K * @sizeOf(moe.TopKCandidate)])),
        .ple_row_indices_host = ple_row_indices_host,
        .ple_f16_host = if (is_m82) &.{} else @alignCast(std.mem.bytesAsSlice(f16, ple_f16_raw[0 .. @as(usize, config.num_hidden_layers) * max_m * h * 2])),
        .x_host = @alignCast(std.mem.bytesAsSlice(f16, x_raw[0 .. @as(usize, max_m) * h * 2])),
        .x_norm_host = @alignCast(std.mem.bytesAsSlice(f16, x_norm_raw[0 .. @as(usize, max_m) * h * 2])),
        .q_host = @alignCast(std.mem.bytesAsSlice(f16, q_raw[0 .. @as(usize, max_m) * max_q_dim * 2])),
        .k_host = @alignCast(std.mem.bytesAsSlice(f16, k_raw[0 .. @as(usize, max_m) * max_kv_dim * 2])),
        .v_host = @alignCast(std.mem.bytesAsSlice(f16, v_raw[0 .. @as(usize, max_m) * max_kv_dim * 2])),
        .attn_out_host = @alignCast(std.mem.bytesAsSlice(f16, attn_out_raw[0 .. @as(usize, max_m) * max_attn_out * 2])),
        .proj_out_host = @alignCast(std.mem.bytesAsSlice(f16, proj_out_raw[0 .. @as(usize, max_m) * h * 2])),
        .dense_gate_host = if (is_m82) &.{} else @alignCast(std.mem.bytesAsSlice(f16, dgate_raw[0 .. @as(usize, max_m) * max_inter * 2])),
        .dense_up_host = if (is_m82) &.{} else @alignCast(std.mem.bytesAsSlice(f16, dup_raw[0 .. @as(usize, max_m) * max_inter * 2])),
        .dense_act_host = if (is_m82) &.{} else @alignCast(std.mem.bytesAsSlice(f16, dact_raw[0 .. @as(usize, max_m) * max_inter * 2])),
        .accepted_top_host = @alignCast(std.mem.bytesAsSlice(f16, acc_top_raw[0 .. feat_cap * h * 2])),
        .accepted_top_hc_host = acc_top_hc_host,
        .accepted_aux_host = @alignCast(std.mem.bytesAsSlice(f16, acc_aux_raw[0 .. feat_cap * 3 * h * 2])),
        .token_ids_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tok_raw.ptr) },
        .positions_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(pos_raw.ptr) },
        .pos3d_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(pos3d_raw.ptr) },
        .ancestor_masks_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(msk_raw.ptr) },
        .out_token_id_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(out_tok_raw.ptr) },
        .logits_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(logits_raw.ptr) },
        .topk_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(topk_raw.ptr) },
        .ple_f16_base_off = scratch_arena.offsetOf(ple_f16_raw.ptr),
        .x_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(x_raw.ptr) },
        .x_init_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(x_init_raw.ptr) },
        .x_norm_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(x_norm_raw.ptr) },
        .q_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(q_raw.ptr) },
        .k_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(k_raw.ptr) },
        .v_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(v_raw.ptr) },
        .q_conv_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(q_conv_raw.ptr) },
        .k_conv_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(k_conv_raw.ptr) },
        .v_conv_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(v_conv_raw.ptr) },
        .gdn_z_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(gdn_z_raw.ptr) },
        .gdn_g_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(gdn_g_raw.ptr) },
        .gdn_beta_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(gdn_beta_raw.ptr) },
        .gr_g_read_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(gr_g_read_raw.ptr) },
        .gr_g_write_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(gr_g_write_raw.ptr) },
        .gr_decay_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(gr_decay_raw.ptr) },
        .attn_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(attn_out_raw.ptr) },
        .proj_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(proj_out_raw.ptr) },
        .dense_gate_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(dgate_raw.ptr) },
        .dense_up_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(dup_raw.ptr) },
        .dense_act_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(dact_raw.ptr) },
        .gqa_scratch_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(gqa_scratch_raw.ptr) },
        .moe_ws = moe_ws,
        .layer_sched_hdr_raw = layer_sched_hdr_raw,
        .layer_sched_hdr_off = scratch_arena.offsetOf(layer_sched_hdr_raw.ptr),
        .router_trace_enabled = router_trace_valid.len > 0,
        .router_trace_raw = router_trace_raw,
        .router_trace_off = router_trace_off,
        .router_trace_host = router_trace_host,
        .router_trace_valid = router_trace_valid,
        .hidden_capture_enabled = hidden_capture_valid.len > 0,
        .hidden_capture_off = hidden_capture_off,
        .hidden_capture_host = hidden_capture_host,
        .hidden_capture_valid = hidden_capture_valid,
        .accepted_top_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(acc_top_raw.ptr) },
        .accepted_top_hc_bind = acc_top_hc_bind,
        .accepted_aux_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(acc_aux_raw.ptr) },
        .aux_tree_base_off = scratch_arena.offsetOf(aux_tree_raw.ptr),
        .dflare_target_layers = dflare_target_layers,
        .dflare_tap_count = dflare_tap_count,
        .dflare_taps_gpu_off = dflare_taps_gpu_off,
        .dflare_tap_gpu_binds = dflare_tap_gpu_binds,
        .dflare_tap_storage = dflare_tap_storage,
        .dflare_tap_slices = dflare_tap_slices,
        .dflare_ctx_hist_off = dflare_ctx_hist_off,
        .dflare_ctx_hist_cap = dflare_ctx_hist_cap,
        .dflare_ctx_hist_len = 0,
        .dflare_ctx_hist_epoch = 0,
        .kda_arena = kda_arena,
        .g27_mla_kv_arena = g27_mla_kv_arena,
        .g27_dsa_idx_kv_arena = g27_dsa_idx_kv_arena,
        .g27_dsa_idx_buf = g27_dsa_idx_buf,
        .wp_g27_dsa_idx_buf = wp_g27_dsa_idx_buf,
        .g27_mhc_coeffs_bind = g27_mhc_coeffs_bind,
        .wp_g27_mhc_coeffs_bind = wp_g27_mhc_coeffs_bind,
        .g27_dsa_scratch = g27_dsa_scratch,
        .wp_g27_dsa_scratch = wp_g27_dsa_scratch,
        .g27_kda_scratch = g27_kda_scratch,
        .wp_g27_kda_scratch = wp_g27_kda_scratch,
        .last_dsa_valid = false,
        .last_dsa_num_rows = 0,
        .last_dsa_selected_row = 0,
        .last_dsa_is_wide = false,
        .dsa_full_index_dispatches = 0,
        .dsa_shared_reuse_hits = 0,
        .single_expert_bytes = single_expert_bytes,
        .total_layers_non_expert_bytes = total_layers_non_expert_bytes,
        .total_layers_static_bytes = total_layers_static_bytes,
        .global_head_bytes = global_head_bytes,
        .embed_row_alg_bytes = embed_row_alg_bytes,
        .last_logits_row = 0,
        .last_verified_nodes = 0,
        .last_verified_tokens = @splat(0),
        .last_verified_masks = @splat(0),
        .loop_stats = .{},
        .kv_retire_after_chunks = retire_after,
        .retire_chunk_tokens = retire_chunk_tokens,
        .active_kv_chunks = active_kv_chunks,
        .num_retired_chunks = 0,
        .max_retired_per_layer = max_retired_per_layer,
        .kv_retire_events = 0,
        .active_kv_wired_bytes = active_kv_wired_bytes,
        .retired_kv_wired_bytes = retired_kv_wired_bytes,
        .retired_kv_pool = retired_kv_pool,
        .active_tile_phys_ring = active_tile_phys_ring,
        .mrope_next_pos = 0,
        .gpu_prefill_mode = options.gpu_prefill_mode,
        .wide_prefill_max_tokens = wide_prefill_max_tokens,
        .supports_wide_prefill = supports_wide_prefill,
        .compute_all_logits = options.compute_all_logits,
        .enable_prompt_tail_pruning = options.enable_prompt_tail_pruning,
        .canary_result = canary_result,
        .live_admission = live_admission,
        .aliased_scratch_saved_bytes = aliased_scratch_saved_bytes,
        .wp_token_ids_host = wp_token_ids_host,
        .wp_pos3d_host = wp_pos3d_host,
        .wp_ple_f16_host = wp_ple_f16_host,
        .wp_token_ids_bind = wp_token_ids_bind,
        .wp_pos3d_bind = wp_pos3d_bind,
        .wp_ple_f16_base_off = wp_ple_f16_base_off,
        .wp_gr_arena = wp_gr_arena,
        .wp_gr_g_read_bind = wp_gr_g_read_bind,
        .wp_gr_g_write_bind = wp_gr_g_write_bind,
        .wp_gr_decay_bind = wp_gr_decay_bind,
        .wp_x_bind = wp_x_bind,
        .wp_x_init_bind = wp_x_init_bind,
        .wp_x_norm_bind = wp_x_norm_bind,
        .wp_q_bind = wp_q_bind,
        .wp_k_bind = wp_k_bind,
        .wp_v_bind = wp_v_bind,
        .wp_q_conv_bind = wp_q_conv_bind,
        .wp_k_conv_bind = wp_k_conv_bind,
        .wp_v_conv_bind = wp_v_conv_bind,
        .wp_gdn_z_bind = wp_gdn_z_bind,
        .wp_gdn_g_bind = wp_gdn_g_bind,
        .wp_gdn_beta_bind = wp_gdn_beta_bind,
        .wp_attn_out_bind = wp_attn_out_bind,
        .wp_proj_out_bind = wp_proj_out_bind,
        .wp_dense_gate_bind = wp_dense_gate_bind,
        .wp_dense_up_bind = wp_dense_up_bind,
        .wp_dense_act_bind = wp_dense_act_bind,
        .wp_moe_ws = wp_moe_ws,
        .chip_profile = resolved_chip_profile,
        .mla_kv_buf = scratch_buf,
        .mla_kv_arena = mla_kv_arena,
        .mla_swa_arena = mla_swa_arena,
        .csa2_summary_arena = csa2_summary_arena,
        .mhc_arena = mhc_arena,
        .wp_mhc_arena = wp_mhc_arena,
        .mhc_uniform_pre_bind = mhc_uniform_pre_bind,
        .ced_bridge = ced_bridge,
        .ced_encoder_prefix_len = 0,
        .ced_encoder_sum_host = ced_encoder_sum_host,
        .ced_encoder_summary_host = ced_encoder_summary_host,
        .ced_last_decoder_hidden_host = ced_last_decoder_hidden_host,
        .ced_tree_top_hidden_host = ced_tree_top_hidden_host,
        .mla_scratch = mla_scratch,
        .wp_mla_scratch = wp_mla_scratch,
        .mla_commit_latent_bind = mla_commit_latent_bind,
        .mla_commit_rope_bind = mla_commit_rope_bind,
        .mla_commit_latent_host = mla_commit_latent_host,
        .mla_commit_rope_host = mla_commit_rope_host,
        .wp_x_host = wp_x_host,
        .wp_x_norm_host = wp_x_norm_host,
        .wp_proj_out_host = wp_proj_out_host,
        .cluster_coordinator = options.cluster_coordinator,
        .cluster_plan = effective_cluster_plan,
        .cluster_assignments = cluster_assignments,
        .cluster_accum_f32 = cluster_accum_f32,
        .m7_stats = .{},
        .enable_g18_fusion = options.enable_g18_fusion,
        .g18_qkv_gemm_min_m = options.g18_qkv_gemm_min_m,
        .g18_swiglu_gemm_min_m = options.g18_swiglu_gemm_min_m,
        .loop_cd_max_m = graph_loop_cd_max_m,
        .loop_cd_pass0_x_bind = loop_cd_pass0_x_bind,
        .loop_cd_weak_logits_bind = loop_cd_weak_logits_bind,
        .loop_cd_weak_logits_host = loop_cd_weak_logits_host,
        .loop_cd_strong_f32 = loop_cd_strong_f32,
        .loop_cd_weak_f32 = loop_cd_weak_f32,
        .vision_state = vision_state,
        .vision_embed_cache = vision_embed_cache_opt,
        .qf_pipes = qf_pipes,
        .act_quant_policy = options.act_quant_policy,
        .qf_tile_region = qf_tile_region,
        .qf_tile_buf = qf_tile_buf,
        .qf_tile_bytes = qf_tile_bytes,
        .act_quant_region = act_quant_region,
        .act_quant_buf = act_quant_buf,
        .act_quant_bytes = act_quant_bytes,
        .embed_dequant_f32 = embed_dequant_f32,
        .chat_template = loaded_chat_template,
        .m82 = m82_runtime,
        .has_final_norm = has_final_norm,
        .has_qwen4_hc = has_qwen4_hc,
        .qwen4_hc_lowrank = qwen4_hc_lowrank,
        .qwen4_hc_mixer = qwen4_hc_mixer,
        .qwen4_hc_scratch = qwen4_hc_scratch,
        .wp_qwen4_hc_scratch = wp_qwen4_hc_scratch,
        .last_four_stream_hidden_host = last_four_stream_hidden_host,
        .has_qwen4_ple = has_qwen4_ple,
        .qwen4_ple_scratch = qwen4_ple_scratch,
        .wp_qwen4_ple_scratch = wp_qwen4_ple_scratch,
        .qwen4_ple_row_ids_host = qwen4_ple_row_ids_host,
        .has_qsa_real_idx = has_qsa_real_idx,
        .qsa_idx_qk_raw_bind = qsa_idx_qk_raw_bind,
        .qsa_idx_q_bind = qsa_idx_q_bind,
        .wp_qsa_idx_qk_raw_bind = wp_qsa_idx_qk_raw_bind,
        .wp_qsa_idx_q_bind = wp_qsa_idx_q_bind,
        .is_ds_v41_attn = is_ds_v41_attn,
        .ds_attn_scratch = ds_attn_scratch,
        .wp_ds_attn_scratch = wp_ds_attn_scratch,
        .uses_ds_mhc_handoff = uses_ds_mhc_handoff,
        .ds_mhc_pre_mix_a = ds_mhc_pre_mix_a,
        .ds_mhc_pre_mix_b = ds_mhc_pre_mix_b,
        .wp_ds_mhc_pre_mix_a = wp_ds_mhc_pre_mix_a,
        .wp_ds_mhc_pre_mix_b = wp_ds_mhc_pre_mix_b,
        .ds_mhc_pre_mix_parity = false,
        .has_ds_engram = has_ds_engram,
        .ds_engram_emb_bind = ds_engram_emb_bind,
        .ds_engram_emb_host = ds_engram_emb_host,
        .ds_engram_wkv_out_bind = ds_engram_wkv_out_bind,
        .wp_ds_engram_emb_bind = wp_ds_engram_emb_bind,
        .wp_ds_engram_emb_host = wp_ds_engram_emb_host,
        .wp_ds_engram_wkv_out_bind = wp_ds_engram_wkv_out_bind,
        .ds_active_multimodal = false,
        .serial_prefix_snapshot_slots = if (m82_runtime) |rt|
            rt.serialPrefixSnapshotCapacity()
        else if ((num_gdn_layers > 0 and !gdn_conv_contig_ok) or (num_kda_layers > 0 and !kda_conv_contig_ok))
            0
        else
            serial_snap_slots,
        .gdn_conv_base_off = if (gdn_conv_contig_ok) gdn_conv_base_off else 0,
        .gdn_conv_f16_per_layer = if (gdn_conv_contig_ok) gdn_conv_f16_per_layer else 0,
        .gdn_conv_layer_stride_f16 = if (gdn_conv_contig_ok) @intCast(gdn_conv_layer_stride_bytes / @sizeOf(f16)) else 0,
        .kda_conv_base_off = if (kda_conv_contig_ok) kda_conv_base_off else 0,
        .kda_conv_f16_per_layer = if (kda_conv_contig_ok) kda_conv_f16_per_layer else 0,
        .kda_conv_layer_stride_f16 = if (kda_conv_contig_ok) @intCast(kda_conv_layer_stride_bytes / @sizeOf(f16)) else 0,
        .serial_gdn_snapshot_pool = if (gdn_conv_contig_ok) serial_gdn_snapshot_pool else null,
        .serial_kda_snapshot_pool = if (kda_conv_contig_ok) serial_kda_snapshot_pool else null,
        .serial_qwen4_ple_snap_off = serial_qwen4_ple_snap_off,
        .serial_qwen4_ple_snap_slot_bytes = qwen4_ple_snap_slot_bytes,
        .serial_qwen4_ple_snap_slots = serial_qwen4_ple_snap_slots,
        .load_timings = load_timings,
    };
}

// ===========================================================================
// Section 6: Loader Helpers (Step-LoRA Parsing, DType Conversion, Expert Weights)
// ===========================================================================

pub fn resolveDFlareTargetLayers(
    config: GraphConfig,
    options: GraphLoadOptions,
    out: *[dflare_dfly.MAX_TARGET_TAPS]u16,
) GraphLoadError!usize {
    if (config.m82_family != .none) return 0;
    if (options.dflare_target_layers) |custom| {
        const n_taps = @min(custom.len, dflare_dfly.MAX_TARGET_TAPS);
        for (0..n_taps) |ti| {
            if (custom[ti] >= config.num_hidden_layers) return error.InvalidConfig;
            out[ti] = @intCast(custom[ti]);
        }
        return n_taps;
    }
    if (config.is_mimo_v2 or config.is_glm5_next or options.enable_dflare_taps) {
        const nl = config.num_hidden_layers;
        if (nl == 45 and config.is_glm5_next) {
            // Canonical `lablup/GLM-5.3-Flash-DFlash2-Agentic` 5-tap indices (`[5, 14, 24, 33, 42]`).
            out[0] = 5;
            out[1] = 14;
            out[2] = 24;
            out[3] = 33;
            out[4] = 42;
            return 5;
        } else if (nl == 40 and config.is_qwen4_exp) {
            // Canonical `RadixArk/Qwen4-35B-A3B-Dflash2` 5-tap indices (`[19, 23, 27, 31, 35]`).
            out[0] = 19;
            out[1] = 23;
            out[2] = 27;
            out[3] = 31;
            out[4] = 35;
            return 5;
        } else if (nl == 48) {
            out[0] = 0;
            out[1] = 11;
            out[2] = 23;
            out[3] = 35;
            out[4] = 47;
            return 5;
        } else if (nl == 70) {
            out[0] = 0;
            out[1] = 15;
            out[2] = 31;
            out[3] = 47;
            out[4] = 69;
            return 5;
        } else if (nl >= 5) {
            const last = nl - 1;
            out[0] = 0;
            out[1] = @intCast(last / 4);
            out[2] = @intCast(last / 2);
            out[3] = @intCast((last * 3) / 4);
            out[4] = @intCast(last);
            return 5;
        } else {
            for (0..nl) |ti| out[ti] = @intCast(ti);
            return nl;
        }
    }
    return 0;
}

pub fn amfToWeightDType(dt: amf.DType) ?quant.WeightDType {
    return switch (dt) {
        .q2_affine => .q2_affine,
        .q3_affine => .q3_affine,
        .q4_affine => .q4_affine,
        .f16 => .f16,
        .bf16 => .bf16,
        else => null,
    };
}

pub fn readFloatWeightAt(raw: []const u8, dt: quant.FloatDType, idx: usize) f32 {
    const bits = std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little);
    return quant.floatBitsToF32(dt, bits);
}

pub fn makeExpertWeights(
    wdt: quant.WeightDType,
    gate_off: u64,
    gate_params_off: u64,
    up_off: u64,
    up_params_off: u64,
    down_off: u64,
    down_params_off: u64,
) moe.ExpertWeights {
    if (wdt.isQuantized()) {
        return .{
            .gate_qweight_offset = gate_off,
            .gate_sb_offset = gate_off + gate_params_off,
            .up_qweight_offset = up_off,
            .up_sb_offset = up_off + up_params_off,
            .down_qweight_offset = down_off,
            .down_sb_offset = down_off + down_params_off,
        };
    }
    return .{
        .gate_qweight_offset = gate_off,
        .gate_sb_offset = 0,
        .up_qweight_offset = up_off,
        .up_sb_offset = 0,
        .down_qweight_offset = down_off,
        .down_sb_offset = 0,
    };
}

pub const ParsedAdapterName = struct {
    step: u32,
    layer: u32,
    proj: AdapterProjKind,
    part: enum { lora_a, lora_b, alpha },
};

pub fn parseLoopAdapterName(name: []const u8) ?ParsedAdapterName {
    // Expected: `loop.step.{r}.layers.{l}.{proj}.{lora_a|lora_b|alpha}`
    const prefix = "loop.step.";
    if (!std.mem.startsWith(u8, name, prefix)) return null;
    var rest = name[prefix.len..];
    const dot1 = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const step = std.fmt.parseInt(u32, rest[0..dot1], 10) catch return null;
    rest = rest[dot1 + 1 ..];
    const l_pref = "layers.";
    if (!std.mem.startsWith(u8, rest, l_pref)) return null;
    rest = rest[l_pref.len..];
    const dot2 = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, rest[0..dot2], 10) catch return null;
    rest = rest[dot2 + 1 ..];
    const dot3 = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const proj = AdapterProjKind.parse(rest[0..dot3]) orelse return null;
    const tail = rest[dot3 + 1 ..];
    const part: @TypeOf(@as(ParsedAdapterName, undefined).part) = if (std.mem.eql(u8, tail, "lora_a"))
        .lora_a
    else if (std.mem.eql(u8, tail, "lora_b"))
        .lora_b
    else if (std.mem.eql(u8, tail, "alpha"))
        .alpha
    else
        return null;
    return .{ .step = step, .layer = layer, .proj = proj, .part = part };
}

pub fn loadStepLoraAdapters(
    allocator: std.mem.Allocator,
    main_source: GraphModel.AmfSource,
    main_entry_slices: []const []u8,
    main_base_ptr: usize,
    external_path: ?[:0]const u8,
    config: GraphConfig,
    effective_max_loops: u32,
    max_m: u32,
    wired_budget: budget_mod.Budget,
    total_wired_bytes: *u64,
    verify_crcs: bool,
) GraphLoadError!*LoopAdapterRuntime {
    var ext_file: ?amf.AmfFile = null;
    defer if (ext_file) |*f| f.close(allocator);
    var ext_arena: ?arena_mod.WiredArena = null;
    errdefer if (ext_arena) |*ea| ea.deinit();
    var ext_slices: [][]u8 = &.{};
    defer if (ext_slices.len > 0) allocator.free(ext_slices);

    if (external_path) |ep| {
        var f = try amf.AmfFile.open(allocator, ep);
        errdefer f.close(allocator);
        var need_bytes: usize = 0;
        for (f.parsed.entries) |*e| {
            need_bytes += try page.alignUp(@intCast(e.blob_bytes));
        }
        const aligned = try page.alignUp(@max(need_bytes, page.APPLE_PAGE_SIZE));
        const adapter_plan_bytes: u64 = if (wired_budget.enforce_process_ledger)
            aligned
        else
            total_wired_bytes.* + aligned;
        try wired_budget.checkPlan(adapter_plan_bytes);
        var ea = try arena_mod.WiredArena.init(aligned, wired_budget);
        errdefer ea.deinit();
        const slices = try allocator.alloc([]u8, f.parsed.entries.len);
        errdefer allocator.free(slices);
        const adapter_specs = try allocator.alloc(amf.BlobLoadSpec, f.parsed.entries.len);
        defer allocator.free(adapter_specs);
        for (f.parsed.entries, 0..) |*e, i| {
            const len: usize = @intCast(e.blob_bytes);
            const raw = try ea.allocPages(len);
            slices[i] = raw[0..len];
            adapter_specs[i] = .{
                .file_offset = e.blob_offset,
                .dst = raw,
                .expected_crc32 = e.blob_crc32,
            };
        }
        try f.loadBlobSpecs(allocator, adapter_specs, .{ .verify_crcs = verify_crcs });
        total_wired_bytes.* += aligned;
        ext_file = f;
        ext_arena = ea;
        ext_slices = slices;
    }

    const use_entries: []const amf.TensorEntry = if (ext_file) |*f| f.parsed.entries else main_source.entries();
    const use_slices: []const []u8 = if (ext_file != null) ext_slices else main_entry_slices;
    const use_base: usize = if (ext_file != null) @intFromPtr(use_entries.ptr) else main_base_ptr;
    const findIn = struct {
        fn call(ext: ?*const amf.AmfFile, main_src: GraphModel.AmfSource, name: []const u8) ?*const amf.TensorEntry {
            if (ext) |f| return f.parsed.find(name);
            return main_src.find(name);
        }
    }.call;

    // Discover max_steps, max_k, max_n, max_rank across all `loop_adapter` tensors.
    var max_steps: u32 = @max(effective_max_loops, config.axes.loop_schedule.max_loops);
    var max_k: usize = @max(config.hidden_size, @max(config.qDim(), config.gdnVDim()));
    var max_n: usize = max_k;
    var max_rank: usize = sme.GROUP_SIZE;

    for (use_entries) |*e| {
        if ((try e.tensorKind()) != .loop_adapter) continue;
        const p = parseLoopAdapterName(e.nameSlice()) orelse continue;
        if (p.step + 1 > max_steps) max_steps = p.step + 1;
        if (p.part == .lora_a) {
            max_rank = @max(max_rank, @as(usize, @intCast(e.shape[0])));
            max_k = @max(max_k, @as(usize, @intCast(e.shape[1])));
        } else if (p.part == .lora_b) {
            max_n = @max(max_n, @as(usize, @intCast(e.shape[0])));
        }
    }

    const total_slots = @as(usize, max_steps) * config.num_hidden_layers * MAX_ADAPTER_PROJS_PER_LAYER;
    const table = try allocator.alloc(?sme.SmeStepLoraAdapter, total_slots);
    errdefer allocator.free(table);
    @memset(table, null);

    var nm_buf: [160]u8 = undefined;
    const ext_ptr: ?*const amf.AmfFile = if (ext_file) |*f| f else null;
    for (use_entries) |*e| {
        if ((try e.tensorKind()) != .loop_adapter) continue;
        const p = parseLoopAdapterName(e.nameSlice()) orelse continue;
        if (p.part != .lora_a) continue;
        if (p.layer >= config.num_hidden_layers) continue;

        const proj_name = @tagName(p.proj);
        const b_nm = std.fmt.bufPrint(&nm_buf, "loop.step.{d}.layers.{d}.{s}.lora_b", .{ p.step, p.layer, proj_name }) catch unreachable;
        const b_e = findIn(ext_ptr, main_source, b_nm) orelse return error.MissingTensor;
        const al_nm = std.fmt.bufPrint(&nm_buf, "loop.step.{d}.layers.{d}.{s}.alpha", .{ p.step, p.layer, proj_name }) catch unreachable;
        const al_e = findIn(ext_ptr, main_source, al_nm) orelse return error.MissingTensor;

        const a_idx = (@intFromPtr(e) - use_base) / @sizeOf(amf.TensorEntry);
        const b_idx = (@intFromPtr(b_e) - use_base) / @sizeOf(amf.TensorEntry);
        const al_idx = (@intFromPtr(al_e) - use_base) / @sizeOf(amf.TensorEntry);
        if (use_slices[al_idx].len < 4) return error.TensorShapeMismatch;
        const alpha: f32 = @bitCast(std.mem.readInt(u32, use_slices[al_idx][0..4], .little));
        if (p.step == 0 and config.axes.loop_schedule.enforce_zero_alpha_r0 and alpha != 0.0) {
            return error.NonZeroLoopZeroAlpha;
        }
        const adapter = try sme.SmeStepLoraAdapter.fromAmfEntries(e, use_slices[a_idx], b_e, use_slices[b_idx], alpha);
        const slot_idx = (@as(usize, p.step) * config.num_hidden_layers + p.layer) * MAX_ADAPTER_PROJS_PER_LAYER + @backingInt(p.proj);
        table[slot_idx] = adapter;
    }

    var scratch = try sme.StepLoraScratch.init(max_m, @min(max_rank, sme.MAX_STEP_LORA_RANK), max_k, wired_budget);
    errdefer scratch.deinit();
    total_wired_bytes.* += scratch.totalWiredBytes();

    const delta_f32 = try allocator.alloc(f32, @as(usize, max_m) * max_n);
    errdefer allocator.free(delta_f32);
    @memset(delta_f32, 0.0);

    var disp = try sme.SmeDispatcher.init(allocator, .{});
    errdefer disp.deinit();

    const art = try allocator.create(LoopAdapterRuntime);
    art.* = .{
        .external_arena = ext_arena,
        .dispatcher = disp,
        .scratch = scratch,
        .delta_f32 = delta_f32,
        .max_steps = max_steps,
        .num_layers = config.num_hidden_layers,
        .entries = table,
    };
    ext_arena = null; // ownership transferred
    return art;
}

const ColdClassSummary = struct {
    class_count: u8 = 1,
    class_bytes: [cache_mod.MAX_SLOT_CLASSES]usize = @splat(0),
    class_expert_counts: [cache_mod.MAX_SLOT_CLASSES]u32 = @splat(0),
    max_class_in_layer: [cache_mod.MAX_SLOT_CLASSES]u32 = @splat(0),
    total_cold_experts: usize = 0,
};

fn classifyColdExperts(
    cold_triple_bytes_opt: ?[]const u64,
    num_layers: u32,
    num_experts: u32,
    max_cold_triple_bytes: usize,
    cold_entry_count: usize,
) GraphLoadError!ColdClassSummary {
    var out: ColdClassSummary = .{};
    var distinct: [64]usize = @splat(0);
    var distinct_len: usize = 0;

    if (cold_triple_bytes_opt) |ctb| {
        for (ctb) |raw_b| {
            if (raw_b == 0) continue;
            const aligned: usize = try page.alignUp(@intCast(raw_b));
            var found = false;
            for (distinct[0..distinct_len]) |d| {
                if (d == aligned) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                if (distinct_len < distinct.len) {
                    distinct[distinct_len] = aligned;
                    distinct_len += 1;
                } else {
                    distinct[distinct.len - 1] = @max(distinct[distinct.len - 1], aligned);
                }
            }
        }
    }

    if (distinct_len == 0) {
        const fb_bytes = try page.alignUp(@max(max_cold_triple_bytes, page.APPLE_PAGE_SIZE));
        const fb_cnt: u32 = @intCast(@max(@as(usize, 1), cold_entry_count / 3));
        out.class_count = 1;
        out.class_bytes[0] = fb_bytes;
        out.class_expert_counts[0] = fb_cnt;
        out.max_class_in_layer[0] = @max(@as(u32, 1), @min(num_experts, fb_cnt));
        out.total_cold_experts = fb_cnt;
        return out;
    }

    // Sort distinct 16 KiB-aligned sizes ascending.
    if (distinct_len > 1) {
        for (1..distinct_len) |i| {
            const key = distinct[i];
            var j: usize = i;
            while (j > 0 and distinct[j - 1] > key) : (j -= 1) {
                distinct[j] = distinct[j - 1];
            }
            distinct[j] = key;
        }
    }

    if (distinct_len <= cache_mod.MAX_SLOT_CLASSES) {
        out.class_count = @intCast(distinct_len);
        for (0..distinct_len) |ci| out.class_bytes[ci] = distinct[ci];
    } else {
        const cand = [cache_mod.MAX_SLOT_CLASSES]usize{
            distinct[distinct_len / 3],
            distinct[(distinct_len * 2) / 3],
            distinct[distinct_len - 1],
        };
        var cc: u8 = 0;
        for (cand) |sz| {
            if (cc == 0 or sz > out.class_bytes[cc - 1]) {
                out.class_bytes[cc] = sz;
                cc += 1;
            }
        }
        out.class_count = cc;
    }

    const ctb = cold_triple_bytes_opt.?;
    for (0..num_layers) |l| {
        var layer_cnts: [cache_mod.MAX_SLOT_CLASSES]u32 = @splat(0);
        const row_base = l * @as(usize, num_experts);
        for (0..num_experts) |e| {
            const raw_b = ctb[row_base + e];
            if (raw_b == 0) continue;
            const aligned: usize = try page.alignUp(@intCast(raw_b));
            var assigned: usize = out.class_count - 1;
            for (0..out.class_count) |ci| {
                if (out.class_bytes[ci] >= aligned) {
                    assigned = ci;
                    break;
                }
            }
            out.class_expert_counts[assigned] += 1;
            layer_cnts[assigned] += 1;
            out.total_cold_experts += 1;
        }
        for (0..out.class_count) |ci| {
            out.max_class_in_layer[ci] = @max(out.max_class_in_layer[ci], layer_cnts[ci]);
        }
    }

    // Compact out any empty class (defensive for >3 clustered distinct sizes).
    var write_ci: u8 = 0;
    for (0..out.class_count) |ci| {
        if (out.class_expert_counts[ci] == 0) continue;
        out.class_bytes[write_ci] = out.class_bytes[ci];
        out.class_expert_counts[write_ci] = out.class_expert_counts[ci];
        out.max_class_in_layer[write_ci] = out.max_class_in_layer[ci];
        write_ci += 1;
    }
    out.class_count = @max(@as(u8, 1), write_ci);
    return out;
}

fn buildMultiClassSpec(
    total_slots: u32,
    cold_min_slots: u32,
    summary: ColdClassSummary,
    top_k: u32,
) cache_mod.MultiClassPoolSpec {
    var spec: cache_mod.MultiClassPoolSpec = .{ .class_count = summary.class_count };
    const eff_total: u32 = @max(total_slots, @as(u32, summary.class_count));
    if (summary.class_count == 1) {
        spec.classes[0] = .{ .num_slots = eff_total, .slot_bytes = summary.class_bytes[0] };
        return spec;
    }
    if (summary.class_count == 2) {
        const c0_cnt: u64 = @max(@as(u64, 1), summary.class_expert_counts[0]);
        const c1_cnt: u64 = @max(@as(u64, 1), summary.class_expert_counts[1]);
        const prop_s1: u32 = @intCast((@as(u64, eff_total) * c1_cnt + (c0_cnt + c1_cnt) / 2) / (c0_cnt + c1_cnt));
        const c1_layer_need: u32 = @min(summary.class_expert_counts[1], @min(cold_min_slots, summary.max_class_in_layer[1]));
        const c1_decode_need: u32 = @min(summary.class_expert_counts[1], @min(summary.max_class_in_layer[1], top_k));
        const c1_floor: u32 = @max(@as(u32, 1), @min(eff_total - 1, @max(c1_layer_need, c1_decode_need)));
        const s1: u32 = @min(eff_total - 1, @max(c1_floor, prop_s1));
        const s0: u32 = eff_total - s1;
        spec.classes[0] = .{ .num_slots = s0, .slot_bytes = summary.class_bytes[0] };
        spec.classes[1] = .{ .num_slots = s1, .slot_bytes = summary.class_bytes[1] };
        return spec;
    }

    // 3 ascending classes (e.g. Q3 / Q4 / Q6): cap jumbo Class 2 so Q6 never inflates
    // the whole pool, and flow freed RAM into Class 0 & Class 1 proportionally.
    const c2_cap_raw: u32 = @min(summary.class_expert_counts[2], @max(summary.max_class_in_layer[2], @as(u32, 8)));
    const c2_cap: u32 = @max(@as(u32, 1), @min(c2_cap_raw, @as(u32, 16)));
    const s2_max: u32 = @min(c2_cap, eff_total - 2);
    const s2_decode_floor: u32 = @min(summary.class_expert_counts[2], @min(summary.max_class_in_layer[2], top_k));
    const s2_floor: u32 = @max(@as(u32, 1), @min(s2_max, s2_decode_floor));
    const total_cnt: u64 = @max(@as(u64, 1), summary.total_cold_experts);
    const s2: u32 = if (eff_total > 32)
        s2_max
    else blk_s2: {
        const prop_s2: u32 = @intCast((@as(u64, eff_total) * @as(u64, summary.class_expert_counts[2]) + total_cnt / 2) / total_cnt);
        break :blk_s2 @min(s2_max, @max(s2_floor, prop_s2));
    };

    const rem: u32 = eff_total - s2;
    const c0_cnt: u64 = @max(@as(u64, 1), summary.class_expert_counts[0]);
    const c1_cnt: u64 = @max(@as(u64, 1), summary.class_expert_counts[1]);
    const prop_s1: u32 = @intCast((@as(u64, rem) * c1_cnt + (c0_cnt + c1_cnt) / 2) / (c0_cnt + c1_cnt));
    const c12_layer_need: u32 = @min(cold_min_slots, summary.max_class_in_layer[1] +| summary.max_class_in_layer[2]);
    const s1_pigeon_floor: u32 = c12_layer_need -| s2;
    const s1_decode_floor: u32 = @min(summary.class_expert_counts[1], @min(summary.max_class_in_layer[1], top_k));
    const s1_floor: u32 = @max(@as(u32, 1), @min(rem - 1, @max(s1_pigeon_floor, s1_decode_floor)));
    const s1: u32 = @min(rem - 1, @max(s1_floor, prop_s1));
    const s0: u32 = rem - s1;

    spec.classes[0] = .{ .num_slots = s0, .slot_bytes = summary.class_bytes[0] };
    spec.classes[1] = .{ .num_slots = s1, .slot_bytes = summary.class_bytes[1] };
    spec.classes[2] = .{ .num_slots = s2, .slot_bytes = summary.class_bytes[2] };
    return spec;
}

fn fitMultiClassSlotsToBudget(
    min_slots: u32,
    max_slots: u32,
    max_bytes: u64,
    summary: ColdClassSummary,
    top_k: u32,
) u32 {
    if (max_slots <= min_slots) return min_slots;
    const hi_spec = buildMultiClassSpec(max_slots, min_slots, summary, top_k);
    if ((hi_spec.totalBytes() catch std.math.maxInt(usize)) <= max_bytes) return max_slots;
    const lo_spec = buildMultiClassSpec(min_slots, min_slots, summary, top_k);
    if ((lo_spec.totalBytes() catch std.math.maxInt(usize)) > max_bytes) return min_slots;

    var lo: u32 = min_slots;
    var hi: u32 = max_slots;
    while (lo + 1 < hi) {
        const mid: u32 = lo + (hi - lo) / 2;
        const spec = buildMultiClassSpec(mid, min_slots, summary, top_k);
        const bytes = spec.totalBytes() catch std.math.maxInt(usize);
        if (bytes <= max_bytes) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn estimateRuntimeArenasBytes(config: GraphConfig, options: GraphLoadOptions) u64 {
    if (config.m82_family != .none) return 0;

    var num_gdn: u64 = 0;
    var num_gqa: u64 = 0;
    var num_qsa: u64 = 0;
    var num_swa: u64 = 0;
    var num_kda: u64 = 0;
    for (0..config.num_hidden_layers) |li| {
        switch (config.axes.layer_attention_kinds[li]) {
            .gated_deltanet => num_gdn += 1,
            .gqa_full => num_gqa += 1,
            .qsa_sparse => num_qsa += 1,
            .swa_ring => num_swa += 1,
            .kda_linear => num_kda += 1,
            else => {},
        }
    }

    var total: u64 = 0;
    if (num_gdn > 0) {
        const gdn_layer: u64 = 2 *|
            @as(u64, config.linear_num_value_heads) *|
            @as(u64, config.linear_key_head_dim) *|
            @as(u64, config.linear_value_head_dim) *|
            @sizeOf(f32);
        total +|= num_gdn *| gdn_layer;
    }
    if (num_kda > 0) {
        const kda_layer: u64 = 2 *|
            @as(u64, config.kda_num_heads) *|
            @as(u64, config.kda_head_dim) *|
            @as(u64, config.kda_head_dim) *|
            @sizeOf(f32);
        total +|= num_kda *| kda_layer;
    }

    if (!options.continuous_batch_only) {
        const retire_after = options.kv_retire_q8_after_chunks;
        if (num_gqa > 0) {
            const total_chunks: u64 = (options.max_seq_len + options.chunk_tokens - 1) / options.chunk_tokens;
            const active_chunks: u64 = if (retire_after > 0 and total_chunks > retire_after)
                @min(total_chunks, if (options.max_tree_nodes > 1) @max(@as(u64, retire_after), 2) else @as(u64, retire_after))
            else
                total_chunks;
            const gqa_bytes = num_gqa *| active_chunks *| 2 *|
                @as(u64, options.chunk_tokens) *|
                @as(u64, config.num_key_value_heads) *|
                @as(u64, config.head_dim) *| 2;
            total +|= gqa_bytes;
        }
        if (num_qsa > 0) {
            const qsa_tokens: u64 = if (config.qsa_window_size > 0 and config.qsa_window_size <= hybrid.QSA_SWA_WINDOW_TOKENS)
                hybrid.QSA_SWA_WINDOW_TOKENS
            else
                options.max_seq_len;
            const qsa_bytes = num_qsa *| 2 *| qsa_tokens *|
                @as(u64, config.num_key_value_heads) *|
                @as(u64, config.head_dim) *| 2;
            total +|= qsa_bytes;
        }
        if (num_swa > 0) {
            const swa_tokens: u64 = if (config.sliding_window > 0)
                @min(@as(u64, options.max_seq_len), @as(u64, config.sliding_window))
            else
                @as(u64, options.max_seq_len);
            const swa_dim: u64 = @max(config.swaKHeadDim(), config.swaVHeadDim());
            const swa_bytes = num_swa *| 2 *| swa_tokens *|
                @as(u64, config.swaKvHeads()) *| swa_dim *| 2;
            total +|= swa_bytes;
        }
    }

    // Core scratch lower-bound: logits + primary activations + MoE workspace.
    const supports_wide = (num_gqa == 0) or (config.head_dim <= hybrid.MAX_QSA_HEAD_DIM and config.globalVHeadDim() <= hybrid.MAX_QSA_HEAD_DIM);
    const wide_cap: u32 = if (options.gpu_prefill_mode == .wide and supports_wide) blk_w: {
        var wc = @min(attention.MAX_WIDE_PREFILL_TOKENS, @max(@as(u32, 1), options.wide_prefill_chunk_tokens));
        if (options.ple_paths.len > 0) wc = @min(wc, @as(u32, ple_mod.MAX_BATCH_TOKENS));
        break :blk_w @min(wc, options.max_seq_len);
    } else 0;
    const tok_cap: u64 = @max(@as(u64, options.max_tree_nodes), @as(u64, wide_cap));
    const logits_bytes: u64 = @as(u64, options.max_tree_nodes) *| @as(u64, config.vocab_size) *| 2;
    const hidden_bytes: u64 = tok_cap *| @as(u64, config.hidden_size) *| 4 *| 2;
    const moe_bytes: u64 = if (config.hasMoeFfn())
        tok_cap *| @as(u64, config.maxLayerTopK()) *|
            (@as(u64, config.moe_intermediate_size) *| 2 +| @as(u64, config.hidden_size) *| 4)
    else
        0;
    total +|= logits_bytes +| hidden_bytes +| moe_bytes;
    return total;
}
