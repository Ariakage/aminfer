//! Shared zero-overhead continuous-batching slot lifecycle, KV chunk-group pool,
//! `PrefixCache` CoW pin/eviction reclamation, and LoRA handle-pinning helpers.
//!
//! Used by `Qwen3BatchRuntime` (`src/model/qwen3/batch_runtime.zig`) and designed
//! generically so `GraphBatchRuntime` (`src/model/graph/batch_runtime.zig`) can
//! adopt the same single source of truth for slot teardown, active/retired KV
//! reclamation, recurrent (`GDN`) snapshot slot release, and `F4` / `F12` / `F14`
//! / `F22` recovery invariants without duplicating error-handling paths.
//!
//! Zero dynamic heap allocations on the hot path; every recovery error is
//! recorded explicitly into `TeardownCounters` (never silently discarded).

const std = @import("std");
const attention = @import("../gpu/attention.zig");
const prefix_cache_mod = @import("../mem/prefix_cache.zig");
const lora = @import("lora.zig");

/// Sentinel value indicating an unallocated or retired active KV chunk group.
pub const NONE_GROUP: u32 = std.math.maxInt(u32);

/// Non-owning view into a batch runtime's teardown/recovery telemetry counters.
pub const TeardownCounters = struct {
    errors: *u64,
    last_error: *?anyerror,

    pub inline fn init(errors: *u64, last_error: *?anyerror) TeardownCounters {
        return .{ .errors = errors, .last_error = last_error };
    }

    pub inline fn record(self: TeardownCounters, err: anyerror) void {
        self.errors.* += 1;
        self.last_error.* = err;
    }
};

/// Non-owning view over a preallocated LIFO free stack of active KV chunk group
/// IDs (`0 .. capacity - 1`).
pub const ChunkGroupFreePool = struct {
    stack: []u32,
    top: *u32,
    capacity: u32,

    /// Initialize a chunk-group free stack in descending order so the first pop
    /// yields group `0`.
    pub fn initStack(stack: []u32) void {
        const cap: u32 = @intCast(stack.len);
        for (0..stack.len) |i| {
            stack[i] = cap - 1 - @as(u32, @intCast(i));
        }
    }

    /// Push a physical active KV chunk group ID back onto the free stack.
    pub inline fn release(self: ChunkGroupFreePool, group_id: u32) void {
        if (group_id == NONE_GROUP or self.capacity == 0) return;
        std.debug.assert(group_id < self.capacity);
        std.debug.assert(self.top.* < self.capacity);
        self.stack[self.top.*] = group_id;
        self.top.* += 1;
    }

    /// Pop a free active KV chunk group ID if immediately available.
    pub inline fn pop(self: ChunkGroupFreePool) ?u32 {
        if (self.top.* == 0) return null;
        self.top.* -= 1;
        return self.stack[self.top.*];
    }
};

/// Safely release a slot back to any optional pool exposing `releaseSlot(u32)!void`
/// (e.g. `*?attention.RetiredKvQ8Pool` or `*?hybrid.GdnSnapshotPool`), recording
/// any recovery error without swallowing it.
pub inline fn releaseSlotPoolSafe(
    pool_opt: anytype,
    slot_id: u32,
    teardown: TeardownCounters,
) void {
    if (@TypeOf(pool_opt) == @TypeOf(null)) return;
    if (pool_opt.*) |*pool| {
        pool.releaseSlot(slot_id) catch |err| {
            teardown.record(err);
        };
    }
}

/// Safely release a recurrent (`GDN`) snapshot pool slot when
/// `snap_id != prefix_cache_mod.NO_SNAPSHOT`.
pub inline fn releaseRecurrentSnapshotSlot(
    snapshot_pool_opt: anytype,
    snap_id: u32,
    teardown: TeardownCounters,
) void {
    if (@TypeOf(snapshot_pool_opt) == @TypeOf(null)) return;
    if (snap_id == prefix_cache_mod.NO_SNAPSHOT) return;
    releaseSlotPoolSafe(snapshot_pool_opt, snap_id, teardown);
}

/// Reclaim all physical storage referenced by an evicted `PrefixCache` entry:
/// active KV chunk group, retired `q8` KV slots (if configured), and optional
/// recurrent (`GDN`) snapshot slot (if configured).
pub fn reclaimEvictedEntry(
    pool: ChunkGroupFreePool,
    retired_pool_opt: anytype,
    snapshot_pool_opt: anytype,
    evicted_opt: ?prefix_cache_mod.EvictedEntry,
    handles: []const prefix_cache_mod.KvBlockHandle,
    teardown: TeardownCounters,
) void {
    if (handles.len > 0) {
        if (handles[0].storage == .active_tile) {
            if (pool.capacity > 0 and handles[0].pool_slot_id < pool.capacity) {
                pool.release(handles[0].pool_slot_id);
            }
        } else if (@TypeOf(retired_pool_opt) != @TypeOf(null)) {
            if (retired_pool_opt.*) |*rpool| {
                for (handles) |h| {
                    if (h.storage == .retired_q8) {
                        rpool.releaseSlot(h.pool_slot_id) catch |err| {
                            teardown.record(err);
                        };
                    }
                }
            }
        }
    }
    if (evicted_opt) |ev| {
        releaseRecurrentSnapshotSlot(snapshot_pool_opt, ev.gdn_snapshot_id, teardown);
    }
}

/// Acquire a free active KV chunk group, evicting unpinned LRU `PrefixCache`
/// entries and reclaiming their backing tiles / retired slots / recurrent
/// snapshots until a chunk group becomes available or no evictable entry exists.
pub fn acquireChunkGroup(
    pool: ChunkGroupFreePool,
    prefix_cache_opt: *?prefix_cache_mod.PrefixCache,
    scratch_evicted_handles: []prefix_cache_mod.KvBlockHandle,
    retired_pool_opt: anytype,
    snapshot_pool_opt: anytype,
    teardown: TeardownCounters,
) ?u32 {
    if (pool.top.* == 0) {
        if (prefix_cache_opt.*) |*pc| {
            while (pool.top.* == 0) {
                const ev = pc.evictLru(scratch_evicted_handles) catch break;
                reclaimEvictedEntry(
                    pool,
                    retired_pool_opt,
                    snapshot_pool_opt,
                    ev,
                    scratch_evicted_handles,
                    teardown,
                );
            }
        }
    }
    return pool.pop();
}

/// Acquire a free recurrent (`GDN`) snapshot pool slot, evicting unpinned LRU
/// `PrefixCache` entries until a snapshot slot is freed or eviction stops.
pub fn acquireRecurrentSnapshotSlot(
    snapshot_pool_opt: anytype,
    pool: ChunkGroupFreePool,
    prefix_cache_opt: *?prefix_cache_mod.PrefixCache,
    scratch_evicted_handles: []prefix_cache_mod.KvBlockHandle,
    retired_pool_opt: anytype,
    teardown: TeardownCounters,
) ?u32 {
    if (@TypeOf(snapshot_pool_opt) == @TypeOf(null)) return null;
    var sp = &(snapshot_pool_opt.* orelse return null);
    if (sp.freeCount() == 0) {
        if (prefix_cache_opt.*) |*pc| {
            while (sp.freeCount() == 0) {
                const ev = pc.evictLru(scratch_evicted_handles) catch break;
                reclaimEvictedEntry(
                    pool,
                    retired_pool_opt,
                    snapshot_pool_opt,
                    ev,
                    scratch_evicted_handles,
                    teardown,
                );
            }
        }
    }
    return sp.acquireSlot() catch null;
}

/// Unpin every `PrefixCache` full-block entry held by a batch slot and reset
/// `pinned_full_count` to `0`, recording any recovery errors.
pub fn unpinSlotPrefixEntries(
    prefix_cache_opt: *?prefix_cache_mod.PrefixCache,
    pinned_full_ids: []const u32,
    pinned_full_count: *u32,
    teardown: TeardownCounters,
) void {
    if (prefix_cache_opt.*) |*pc| {
        for (pinned_full_ids[0..pinned_full_count.*]) |eid| {
            pc.unpin(eid) catch |err| {
                teardown.record(err);
            };
        }
    }
    pinned_full_count.* = 0;
}

/// Release every private (non-shared) active KV chunk group owned by a slot back
/// to `pool`, resetting `chunk_group_ids` to `NONE_GROUP` and `chunk_is_shared`
/// to `false` across `0..max_chunks`.
pub fn releaseSlotPrivateChunks(
    chunk_group_ids: []u32,
    chunk_is_shared: []bool,
    max_chunks: usize,
    pool: ChunkGroupFreePool,
) void {
    for (0..max_chunks) |c| {
        const g = chunk_group_ids[c];
        if (g != NONE_GROUP and !chunk_is_shared[c]) {
            pool.release(g);
        }
        chunk_group_ids[c] = NONE_GROUP;
        chunk_is_shared[c] = false;
    }
}

/// Release every private (non-shared) retired `q8` KV slot across all layers for
/// a batch slot, clearing `retired_is_shared` and resetting `num_retired_chunks`.
pub fn releaseSlotPrivateRetiredChunks(
    retired_pool_opt: *?attention.RetiredKvQ8Pool,
    num_retired_chunks: *u32,
    retired_is_shared: []bool,
    num_layers: usize,
    max_retired_per_slot: u32,
    layer_retired_ids_host: []const u32,
    layer_retired_ids_stride_bytes: u64,
    slot_id: u32,
    teardown: TeardownCounters,
) void {
    if (retired_pool_opt.*) |*rpool| {
        const stride_elems: usize = @intCast(layer_retired_ids_stride_bytes / @sizeOf(u32));
        const slot_off: usize = @as(usize, slot_id) * max_retired_per_slot;
        for (0..num_retired_chunks.*) |rc| {
            if (!retired_is_shared[rc]) {
                for (0..num_layers) |l| {
                    const start = l * stride_elems + slot_off;
                    rpool.releaseSlot(layer_retired_ids_host[start + rc]) catch |err| {
                        teardown.record(err);
                    };
                }
            }
            retired_is_shared[rc] = false;
        }
    }
    num_retired_chunks.* = 0;
}

/// Release a `PrefixMatch` (full pinned entries + optional tail pin) on lookup
/// error, recording any teardown recovery errors.
pub fn releasePrefixMatchSafe(
    pc: *prefix_cache_mod.PrefixCache,
    match: *prefix_cache_mod.PrefixMatch,
    pinned_ids: []const u32,
    teardown: TeardownCounters,
) void {
    pc.releaseMatch(match, pinned_ids) catch |err| {
        teardown.record(err);
    };
}

/// Release only the tail pin of a `PrefixMatch`, recording any recovery error.
pub fn releaseTailPinSafe(
    pc: *prefix_cache_mod.PrefixCache,
    match: *prefix_cache_mod.PrefixMatch,
    teardown: TeardownCounters,
) void {
    pc.releaseTailPin(match) catch |err| {
        teardown.record(err);
    };
}

/// Validate a prompt slice before `PrefixCache` lookup (`F14` bounds guard):
/// requires `prompt_tokens.len in [2, max_seq_len]` and every token `< vocab_size`.
pub fn validatePrefixLookupPrompt(
    prompt_tokens: []const u32,
    max_seq_len: u32,
    vocab_size: u32,
) bool {
    if (prompt_tokens.len <= 1 or prompt_tokens.len > max_seq_len) {
        return false;
    }
    for (prompt_tokens) |tid| {
        if (tid >= vocab_size) return false;
    }
    return true;
}

/// Unpin a batch slot's active `W19` LoRA handle (`F22.1`) and reset its adapter
/// tracking fields back to `lora.NO_ADAPTER`.
pub fn unpinSlotLora(
    lora_registry: ?*lora.LoraRegistry,
    lora_slot: *u32,
    lora_generation: *u64,
    lora_pinned: *bool,
    teardown: TeardownCounters,
) void {
    if (lora_pinned.*) {
        if (lora_registry) |reg| {
            reg.unpinSlot(.{
                .slot_id = lora_slot.*,
                .generation = lora_generation.*,
            }) catch |err| {
                teardown.record(err);
            };
        }
        lora_pinned.* = false;
    }
    lora_slot.* = lora.NO_ADAPTER;
    lora_generation.* = 0;
}

/// Replace a batch slot's LoRA binding, pinning the new slot in `lora_registry`
/// (if attached) before unpinning the previous slot so failed pins propagate
/// `lora.LoraError` cleanly without silent fallback to `NO_ADAPTER` (`L1`).
pub fn setSlotLoraBinding(
    lora_registry: ?*lora.LoraRegistry,
    target_lora_slot: u32,
    lora_slot: *u32,
    lora_generation: *u64,
    lora_pinned: *bool,
    teardown: TeardownCounters,
) lora.LoraError!void {
    if (target_lora_slot == lora.NO_ADAPTER) {
        unpinSlotLora(lora_registry, lora_slot, lora_generation, lora_pinned, teardown);
        return;
    }
    if (lora_registry) |reg| {
        const handle = try reg.pinSlot(target_lora_slot);
        unpinSlotLora(lora_registry, lora_slot, lora_generation, lora_pinned, teardown);
        lora_slot.* = handle.slot_id;
        lora_generation.* = handle.generation;
        lora_pinned.* = true;
    } else {
        unpinSlotLora(lora_registry, lora_slot, lora_generation, lora_pinned, teardown);
        lora_slot.* = target_lora_slot;
        lora_generation.* = 0;
        lora_pinned.* = false;
    }
}

/// Validate a slot's `(lora_slot, lora_generation, lora_pinned)` handle against
/// `lora_registry` (`F22.1`), returning `error.InvalidState` if a pinned/tagged
/// handle was invalidated or the registry was detached.
pub fn resolveValidatedSlotLora(
    lora_registry: ?*const lora.LoraRegistry,
    lora_slot: u32,
    lora_generation: u64,
    lora_pinned: bool,
) error{InvalidState}!u32 {
    if (lora_slot == lora.NO_ADAPTER) return lora.NO_ADAPTER;
    if (lora_pinned or lora_generation != 0) {
        const reg = lora_registry orelse return error.InvalidState;
        if (!reg.isHandleValid(.{
            .slot_id = lora_slot,
            .generation = lora_generation,
        })) {
            return error.InvalidState;
        }
    }
    return lora_slot;
}

// ============================================================================
// Unit tests (CPU-only, zero GPU / Metal dependency)
// ============================================================================

const MockSlotPool = struct {
    free_slots: [8]u32 = .{ 3, 2, 1, 0, 0, 0, 0, 0 },
    top: u32 = 4,
    fail_on_slot: u32 = std.math.maxInt(u32),
    released_count: u32 = 0,

    pub fn freeCount(self: *const MockSlotPool) u32 {
        return self.top;
    }

    pub fn acquireSlot(self: *MockSlotPool) error{PoolExhausted}!u32 {
        if (self.top == 0) return error.PoolExhausted;
        self.top -= 1;
        return self.free_slots[self.top];
    }

    pub fn releaseSlot(self: *MockSlotPool, slot_id: u32) error{InvalidSlot}!void {
        if (slot_id == self.fail_on_slot or self.top >= self.free_slots.len) {
            return error.InvalidSlot;
        }
        self.free_slots[self.top] = slot_id;
        self.top += 1;
        self.released_count += 1;
    }
};

test "batch_slot_common: ChunkGroupFreePool LIFO init/pop/release and private chunk teardown" {
    var stack: [4]u32 = undefined;
    ChunkGroupFreePool.initStack(&stack);
    var top: u32 = 4;
    const pool: ChunkGroupFreePool = .{ .stack = &stack, .top = &top, .capacity = 4 };

    try std.testing.expectEqual(@as(?u32, 0), pool.pop());
    try std.testing.expectEqual(@as(?u32, 1), pool.pop());
    try std.testing.expectEqual(@as(?u32, 2), pool.pop());
    try std.testing.expectEqual(@as(?u32, 3), pool.pop());
    try std.testing.expectEqual(@as(?u32, null), pool.pop());

    // Chunk 0 is shared with PrefixCache (must NOT be released); chunks 1 and 2 are private;
    // chunk 3 is unallocated (NONE_GROUP).
    var group_ids: [4]u32 = .{ 0, 1, 2, NONE_GROUP };
    var is_shared: [4]bool = .{ true, false, false, false };
    releaseSlotPrivateChunks(&group_ids, &is_shared, 4, pool);

    try std.testing.expectEqual(@as(u32, 2), top);
    for (0..4) |i| {
        try std.testing.expectEqual(NONE_GROUP, group_ids[i]);
        try std.testing.expect(!is_shared[i]);
    }
    try std.testing.expectEqual(@as(?u32, 2), pool.pop());
    try std.testing.expectEqual(@as(?u32, 1), pool.pop());
    try std.testing.expectEqual(@as(?u32, null), pool.pop());
}

test "batch_slot_common: reclaimEvictedEntry releases active KV, retired q8, and recurrent snapshot slots" {
    var stack: [4]u32 = undefined;
    var top: u32 = 0;
    const pool: ChunkGroupFreePool = .{ .stack = &stack, .top = &top, .capacity = 4 };

    var retired_mock: ?MockSlotPool = .{ .top = 0 };
    var snap_mock: ?MockSlotPool = .{ .top = 0, .fail_on_slot = 7 };
    var err_count: u64 = 0;
    var last_err: ?anyerror = null;
    const tc = TeardownCounters.init(&err_count, &last_err);

    // 1. Active tile + valid recurrent snapshot slot.
    const active_handles = [_]prefix_cache_mod.KvBlockHandle{
        .{ .k_tex_id = 1, .v_tex_id = 2, .pool_slot_id = 2, .storage = .active_tile },
    };
    const ev_active: prefix_cache_mod.EvictedEntry = .{
        .entry_id = 10,
        .valid_tokens = 16,
        .prefix_len = 16,
        .gdn_snapshot_id = 3,
        .num_kv_layers = 1,
    };
    reclaimEvictedEntry(pool, &retired_mock, &snap_mock, ev_active, &active_handles, tc);
    try std.testing.expectEqual(@as(u32, 1), top);
    try std.testing.expectEqual(@as(u32, 2), stack[0]);
    try std.testing.expectEqual(@as(u32, 1), snap_mock.?.released_count);
    try std.testing.expectEqual(@as(u64, 0), err_count);

    // 2. Retired q8 handles + failing snapshot release records error explicitly (never swallowed).
    const retired_handles = [_]prefix_cache_mod.KvBlockHandle{
        .{ .k_tex_id = 0, .v_tex_id = 0, .pool_slot_id = 1, .storage = .retired_q8 },
        .{ .k_tex_id = 0, .v_tex_id = 0, .pool_slot_id = 2, .storage = .retired_q8 },
    };
    const ev_retired: prefix_cache_mod.EvictedEntry = .{
        .entry_id = 11,
        .valid_tokens = 16,
        .prefix_len = 32,
        .gdn_snapshot_id = 7,
        .num_kv_layers = 2,
    };
    reclaimEvictedEntry(pool, &retired_mock, &snap_mock, ev_retired, &retired_handles, tc);
    try std.testing.expectEqual(@as(u32, 2), retired_mock.?.released_count);
    try std.testing.expectEqual(@as(u64, 1), err_count);
    try std.testing.expectEqual(@as(?anyerror, error.InvalidSlot), last_err);
}

test "batch_slot_common: validatePrefixLookupPrompt enforces length and vocab bounds" {
    const ok_toks = [_]u32{ 1, 2, 99 };
    const single_tok = [_]u32{5};
    const oob_toks = [_]u32{ 1, 100 };

    try std.testing.expect(validatePrefixLookupPrompt(&ok_toks, 16, 100));
    try std.testing.expect(!validatePrefixLookupPrompt(&single_tok, 16, 100));
    try std.testing.expect(!validatePrefixLookupPrompt(&ok_toks, 2, 100));
    try std.testing.expect(!validatePrefixLookupPrompt(&oob_toks, 16, 100));
}

test "batch_slot_common: resolveValidatedSlotLora rejects pinned handle with detached registry" {
    try std.testing.expectEqual(
        lora.NO_ADAPTER,
        try resolveValidatedSlotLora(null, lora.NO_ADAPTER, 0, false),
    );
    // Unpinned legacy slot without generation remains accepted when registry is null.
    try std.testing.expectEqual(
        @as(u32, 2),
        try resolveValidatedSlotLora(null, 2, 0, false),
    );
    // Pinned or generation-tagged handle with detached registry fails closed.
    try std.testing.expectError(
        error.InvalidState,
        resolveValidatedSlotLora(null, 2, 1, true),
    );
    try std.testing.expectError(
        error.InvalidState,
        resolveValidatedSlotLora(null, 2, 5, false),
    );
}
