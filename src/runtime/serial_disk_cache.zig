//! M9.25 serial disk-prefix orchestration.
//!
//! This module owns the `DiskPrefixCache`, chained 512-token hashes, SARIA
//! admission, envelope framing, and all reusable scratch buffers. GraphModel /
//! M82Runtime and SpecEngine provide opaque target/spec codecs through function
//! pointers, so this layer never allocates on the request hot path.

const std = @import("std");
const page = @import("../mem/page.zig");
const prefix_cache = @import("../mem/prefix_cache.zig");
const envelope_mod = @import("../mem/serial_disk_envelope.zig");

pub const BLOCK_TOKENS: u32 = 512;

pub const EncodedSizes = struct {
    kv_bytes: usize,
    state_bytes: usize,
};

pub const TargetCodec = struct {
    ctx: *anyopaque,
    encode: *const fn (
        ctx: *anyopaque,
        boundary: u32,
        mrope_next_pos: u32,
        kv_out: []u8,
        state_out: []u8,
    ) anyerror!EncodedSizes,
    restore: *const fn (
        ctx: *anyopaque,
        kv_bytes: []const u8,
        state_bytes: []const u8,
        expected: envelope_mod.Expected,
    ) anyerror!void,
};

pub const SpecExpected = struct {
    boundary_seq_len: u32,
    lookahead_token: u32,
    media_digest: u64,
    adapter_identity: u64,
};

pub const SpecCodec = struct {
    ctx: *anyopaque,
    encode: *const fn (
        ctx: *anyopaque,
        boundary: u32,
        lookahead_token: u32,
        out: []u8,
    ) anyerror![]const u8,
    validate: *const fn (
        ctx: *anyopaque,
        bytes: []const u8,
        expected: SpecExpected,
    ) anyerror!void,
    apply: *const fn (
        ctx: *anyopaque,
        bytes: []const u8,
    ) anyerror!void,
};

pub const Config = struct {
    cache_dir: []const u8,
    amf_header_crc32: u32,
    amf_dir_crc32: u32,
    namespace_seed: u64,
    kv_format: prefix_cache.DiskKvFormat,
    quant_profile_tag: u16 = 0,
    max_kv_bytes: usize,
    max_gdn_bytes: usize = 0,
    max_target_state_bytes: usize,
    max_spec_state_bytes: usize = 0,
    max_envelope_bytes: usize,
    max_pending_spills: u32 = 2,
    max_deferred_boundaries: u8 = 2,
    max_dir_bytes: u64 = 4 * 1024 * 1024 * 1024,
    write_chunk_bytes: usize = 64 * 1024,
    enable_async_worker: bool = true,
    worker_qos: @import("../platform/qos.zig").QosClass = .utility,
    durability: prefix_cache.DurabilityMode = .best_effort,
    saria: prefix_cache.SariaAdmissionConfig = .{},
    external_cold_read_inflight: ?*const std.atomic.Value(u32) = null,
    mrope_next_pos_fn: ?*const fn (boundary: u32) u32 = null,
};

pub const RestoreResult = struct {
    restored_tokens: u32 = 0,
    reloads_hit: u32 = 0,
};

pub const SerialDiskCache = struct {
    const OBSERVED_CAPACITY: usize = 64;
    const MAX_DEFERRED_BOUNDARIES: u8 = 4;

    const ObservedPrefix = struct {
        prefix_hash: u64 = 0,
        seen_count: u32 = 0,
        spilled: bool = false,
        valid: bool = false,
    };

    const DeferredBoundary = struct {
        kv_buf: []align(page.APPLE_PAGE_SIZE) u8,
        state_buf: []align(page.APPLE_PAGE_SIZE) u8,
        tokens: [BLOCK_TOKENS]u32,
        prefix_hash: u64 = 0,
        parent_hash: u64 = 0,
        boundary: u32 = 0,
        kv_len: usize = 0,
        state_len: usize = 0,
        valid: bool = false,
        evict_first: bool = false,
    };

    allocator: std.mem.Allocator,
    disk: prefix_cache.DiskPrefixCache,
    target: TargetCodec,
    spec: ?SpecCodec,
    namespace_seed: u64,
    kv_format: prefix_cache.DiskKvFormat,
    quant_profile_tag: u16,
    mrope_next_pos_fn: ?*const fn (boundary: u32) u32,
    max_kv_bytes: usize,
    max_gdn_bytes: usize,
    max_envelope_bytes: usize,
    target_state_buf: []u8,
    spec_state_buf: []u8,
    observed: [OBSERVED_CAPACITY]ObservedPrefix,
    observed_cursor: usize,
    deferred_slots: []DeferredBoundary,
    deferred_cursor: usize,
    deferred_spill_errors: u64,
    last_error: ?anyerror,

    pub fn init(allocator: std.mem.Allocator, cfg: Config, target: TargetCodec, spec: ?SpecCodec) !SerialDiskCache {
        if (cfg.max_kv_bytes == 0 and cfg.kv_format != .none) return error.InvalidConfig;
        if (cfg.max_target_state_bytes == 0) return error.InvalidConfig;
        if (cfg.max_spec_state_bytes > 0 and spec == null) return error.InvalidConfig;
        if (cfg.max_envelope_bytes < envelope_mod.SERIAL_DISK_ENVELOPE_HEADER_BYTES) return error.InvalidConfig;
        if (cfg.max_deferred_boundaries > MAX_DEFERRED_BOUNDARIES) return error.InvalidConfig;

        var disk = try prefix_cache.DiskPrefixCache.init(allocator, .{
            .cache_dir = cfg.cache_dir,
            .amf_header_crc32 = cfg.amf_header_crc32,
            .amf_dir_crc32 = cfg.amf_dir_crc32,
            .max_tokens_per_artifact = BLOCK_TOKENS,
            .max_kv_bytes_per_artifact = cfg.max_kv_bytes,
            .max_gdn_bytes_per_artifact = cfg.max_gdn_bytes,
            .max_state_bytes_per_artifact = cfg.max_envelope_bytes,
            .max_pending_spills = cfg.max_pending_spills,
            .write_chunk_bytes = cfg.write_chunk_bytes,
            .enable_async_worker = cfg.enable_async_worker,
            .worker_qos = cfg.worker_qos,
            .external_cold_read_inflight = cfg.external_cold_read_inflight,
            .max_dir_bytes = cfg.max_dir_bytes,
            .durability = cfg.durability,
            .saria = cfg.saria,
        });
        errdefer disk.deinit(allocator);

        const target_state_buf = try allocator.alloc(u8, cfg.max_target_state_bytes);
        errdefer allocator.free(target_state_buf);

        const spec_state_buf = if (cfg.max_spec_state_bytes > 0)
            try allocator.alloc(u8, cfg.max_spec_state_bytes)
        else
            emptySlice(u8);
        errdefer if (spec_state_buf.len > 0) allocator.free(spec_state_buf);

        const deferred_slots = if (cfg.max_deferred_boundaries > 0)
            try allocator.alloc(DeferredBoundary, cfg.max_deferred_boundaries)
        else
            emptySlice(DeferredBoundary);
        errdefer if (deferred_slots.len > 0) allocator.free(deferred_slots);
        var deferred_inited: usize = 0;
        errdefer for (0..deferred_inited) |i| {
            if (deferred_slots[i].kv_buf.len > 0) allocator.free(deferred_slots[i].kv_buf);
            if (deferred_slots[i].state_buf.len > 0) allocator.free(deferred_slots[i].state_buf);
        };
        for (0..deferred_slots.len) |i| {
            const d_kv = if (cfg.max_kv_bytes > 0)
                try allocator.alignedAlloc(u8, .fromByteUnits(page.APPLE_PAGE_SIZE), cfg.max_kv_bytes)
            else
                emptyPageAlignedSlice();
            errdefer if (d_kv.len > 0) allocator.free(d_kv);
            const d_state = try allocator.alignedAlloc(u8, .fromByteUnits(page.APPLE_PAGE_SIZE), cfg.max_envelope_bytes);
            deferred_slots[i] = .{
                .kv_buf = d_kv,
                .state_buf = d_state,
                .tokens = @splat(0),
                .prefix_hash = 0,
                .parent_hash = 0,
                .boundary = 0,
                .kv_len = 0,
                .state_len = 0,
                .valid = false,
                .evict_first = false,
            };
            deferred_inited += 1;
        }

        return .{
            .allocator = allocator,
            .disk = disk,
            .target = target,
            .spec = spec,
            .namespace_seed = cfg.namespace_seed,
            .kv_format = cfg.kv_format,
            .quant_profile_tag = cfg.quant_profile_tag,
            .mrope_next_pos_fn = cfg.mrope_next_pos_fn,
            .max_kv_bytes = cfg.max_kv_bytes,
            .max_gdn_bytes = cfg.max_gdn_bytes,
            .max_envelope_bytes = cfg.max_envelope_bytes,
            .target_state_buf = target_state_buf,
            .spec_state_buf = spec_state_buf,
            .observed = @splat(.{}),
            .observed_cursor = 0,
            .deferred_slots = deferred_slots,
            .deferred_cursor = 0,
            .deferred_spill_errors = 0,
            .last_error = null,
        };
    }

    fn emptyPageAlignedSlice() []align(page.APPLE_PAGE_SIZE) u8 {
        const ptr: [*]align(page.APPLE_PAGE_SIZE) u8 = @ptrFromInt(page.APPLE_PAGE_SIZE);
        return ptr[0..0];
    }

    fn emptySlice(comptime T: type) []T {
        const ptr: [*]T = @ptrFromInt(@alignOf(T));
        return ptr[0..0];
    }

    pub fn deinit(self: *SerialDiskCache) void {
        self.disk.flush();
        self.disk.deinit(self.allocator);
        for (self.deferred_slots) |slot| {
            if (slot.kv_buf.len > 0) self.allocator.free(slot.kv_buf);
            if (slot.state_buf.len > 0) self.allocator.free(slot.state_buf);
        }
        if (self.deferred_slots.len > 0) self.allocator.free(self.deferred_slots);
        self.allocator.free(self.target_state_buf);
        if (self.spec_state_buf.len > 0) self.allocator.free(self.spec_state_buf);
        self.* = undefined;
    }

    pub fn flush(self: *SerialDiskCache) void {
        self.disk.flush();
    }

    pub fn stats(self: *const SerialDiskCache) prefix_cache.DiskPrefixStats {
        return self.disk.stats();
    }

    pub fn enterDecodeCriticalRead(self: *SerialDiskCache) void {
        self.disk.enterDecodeCriticalRead();
    }

    pub fn exitDecodeCriticalRead(self: *SerialDiskCache) void {
        self.disk.exitDecodeCriticalRead();
    }

    pub fn hasSpecCodec(self: *const SerialDiskCache) bool {
        return self.spec != null;
    }

    fn chainSeed(self: *const SerialDiskCache, media_digest: u64, adapter_identity: u64) u64 {
        var h = std.hash.Wyhash.init(0x5345_5249_414c_4453 ^ self.namespace_seed);
        var buf: [32]u8 = undefined;
        std.mem.writeInt(u64, buf[0..8], media_digest, .little);
        std.mem.writeInt(u64, buf[8..16], adapter_identity, .little);
        std.mem.writeInt(u64, buf[16..24], @as(u64, @backingInt(self.kv_format)), .little);
        std.mem.writeInt(u64, buf[24..32], self.quant_profile_tag, .little);
        h.update(&buf);
        const out = h.final();
        return if (out == 0) 1 else out;
    }

    fn mropeForBoundary(self: *const SerialDiskCache, boundary: u32) u32 {
        if (self.mrope_next_pos_fn) |f| return f(boundary);
        return boundary;
    }

    fn estimateArtifactBytes(kv_len: usize, gdn_len: usize, state_len: usize) usize {
        const tok_blob = std.mem.alignForward(usize, @as(usize, BLOCK_TOKENS) * @sizeOf(u32), page.APPLE_PAGE_SIZE);
        const kv_blob = if (kv_len > 0) std.mem.alignForward(usize, kv_len, page.APPLE_PAGE_SIZE) else 0;
        const gdn_blob = if (gdn_len > 0) std.mem.alignForward(usize, gdn_len, page.APPLE_PAGE_SIZE) else 0;
        const state_blob = if (state_len > 0) std.mem.alignForward(usize, state_len, page.APPLE_PAGE_SIZE) else 0;
        return page.APPLE_PAGE_SIZE + tok_blob + kv_blob + gdn_blob + state_blob;
    }

    fn findOrInsertObserved(self: *SerialDiskCache, prefix_hash: u64) *ObservedPrefix {
        for (&self.observed) |*entry| {
            if (entry.valid and entry.prefix_hash == prefix_hash) return entry;
        }
        const idx = self.observed_cursor;
        self.observed_cursor = (self.observed_cursor + 1) % OBSERVED_CAPACITY;
        self.observed[idx] = .{
            .prefix_hash = prefix_hash,
            .seen_count = 0,
            .spilled = false,
            .valid = true,
        };
        return &self.observed[idx];
    }

    fn findObserved(self: *const SerialDiskCache, prefix_hash: u64) ?*const ObservedPrefix {
        for (&self.observed) |*entry| {
            if (entry.valid and entry.prefix_hash == prefix_hash) return entry;
        }
        return null;
    }

    fn isObservedSpilled(self: *const SerialDiskCache, prefix_hash: u64) bool {
        if (self.findObserved(prefix_hash)) |entry| return entry.spilled;
        return false;
    }

    fn hasDeferred(self: *const SerialDiskCache, prefix_hash: u64) bool {
        for (self.deferred_slots) |slot| {
            if (slot.valid and slot.prefix_hash == prefix_hash) return true;
        }
        return false;
    }

    fn isAncestorInChain(chain_seed: u64, chunk: []const u32, candidate_hash: u64) bool {
        var h = chain_seed;
        var off: usize = 0;
        while (off + BLOCK_TOKENS < chunk.len) : (off += BLOCK_TOKENS) {
            h = prefix_cache.hashBlock(h, chunk[off .. off + BLOCK_TOKENS]);
            if (h == candidate_hash) return true;
        }
        return false;
    }

    fn selectDeferredSlot(
        self: *SerialDiskCache,
        prefix_hash: u64,
        chain_seed: u64,
        chunk: []const u32,
    ) ?*DeferredBoundary {
        for (self.deferred_slots) |*slot| {
            if (slot.valid and slot.prefix_hash == prefix_hash) return slot;
        }
        for (self.deferred_slots) |*slot| {
            if (!slot.valid) return slot;
        }
        // Evict only a slot that is NOT an ancestor of `chunk`, so long prompts
        // preserve their root-anchored `[512, 1024, ...]` prefix chain.
        const n = self.deferred_slots.len;
        var step: usize = 0;
        while (step < n) : (step += 1) {
            const idx = (self.deferred_cursor + step) % n;
            const slot = &self.deferred_slots[idx];
            if (!isAncestorInChain(chain_seed, chunk, slot.prefix_hash)) {
                self.deferred_cursor = (idx + 1) % n;
                return slot;
            }
        }
        return null;
    }

    fn clearDeferredMatching(self: *SerialDiskCache, prefix_hash: u64) void {
        for (self.deferred_slots) |*slot| {
            if (slot.valid and slot.prefix_hash == prefix_hash) {
                slot.valid = false;
            }
        }
    }

    fn encodeBoundaryInto(
        self: *SerialDiskCache,
        boundary: u32,
        lookahead_token: u32,
        mrope_next_pos: u32,
        media_digest: u64,
        adapter_identity: u64,
        kv_dst: []u8,
        env_dst: []u8,
    ) !struct { kv_len: usize, state_bytes: []const u8 } {
        const sizes = try self.target.encode(
            self.target.ctx,
            boundary,
            mrope_next_pos,
            kv_dst,
            self.target_state_buf,
        );
        if (sizes.kv_bytes > kv_dst.len or sizes.state_bytes > self.target_state_buf.len) {
            return error.BufferTooSmall;
        }
        if (sizes.kv_bytes > std.math.maxInt(u32)) return error.Overflow;

        var spec_bytes: []const u8 = &.{};
        if (self.spec) |sc| {
            spec_bytes = try sc.encode(sc.ctx, boundary, lookahead_token, self.spec_state_buf);
            if (spec_bytes.len > self.spec_state_buf.len) return error.BufferTooSmall;
        }
        const state_bytes = try envelope_mod.encode(
            env_dst,
            self.target_state_buf[0..sizes.state_bytes],
            spec_bytes,
            .{
                .boundary_seq_len = boundary,
                .mrope_next_pos = mrope_next_pos,
                .media_digest = media_digest,
                .adapter_identity = adapter_identity,
            },
        );
        return .{ .kv_len = sizes.kv_bytes, .state_bytes = state_bytes };
    }

    /// Restores the longest contiguous chain of complete 512-token artifacts.
    /// Only boundaries strictly before `tokens.len` are eligible, guaranteeing a
    /// lookahead token for exact DraftHead reconstruction.
    pub fn restorePrefix(
        self: *SerialDiskCache,
        tokens: []const u32,
        media_digest: u64,
        adapter_identity: u64,
    ) !RestoreResult {
        if (tokens.len <= 1) return .{};
        var result: RestoreResult = .{};
        var parent = self.chainSeed(media_digest, adapter_identity);
        const max_boundary = @as(usize, (tokens.len - 1) / BLOCK_TOKENS * BLOCK_TOKENS);
        var off: usize = 0;
        while (off < max_boundary) {
            const end = off + BLOCK_TOKENS;
            const chunk = tokens[off..end];
            const prefix_hash = prefix_cache.hashBlock(parent, chunk);
            const hit = self.disk.reloadWithStateBorrowed(
                prefix_hash,
                chunk,
                self.kv_format,
                self.quant_profile_tag,
                true,
            ) catch |err| switch (err) {
                error.CorruptHeader, error.ChecksumMismatch, error.FormatMismatch, error.ModelMismatch, error.BufferTooSmall => {
                    self.last_error = err;
                    break;
                },
                else => return err,
            } orelse break;
            if (hit.state_bytes.len == 0) break;

            const boundary_u32: u32 = @intCast(end);
            const expected_mrope: u32 = if (media_digest == 0)
                self.mropeForBoundary(boundary_u32)
            else if (self.mrope_next_pos_fn) |f|
                f(boundary_u32)
            else
                envelope_mod.MROPE_NEXT_POS_ANY;

            const envelope_expected = envelope_mod.Expected{
                .boundary_seq_len = boundary_u32,
                .mrope_next_pos = expected_mrope,
                .media_digest = media_digest,
                .adapter_identity = adapter_identity,
            };
            const views = envelope_mod.decode(hit.state_bytes, envelope_expected) catch |err| {
                self.last_error = err;
                break;
            };
            if (self.spec) |sc| {
                const spec_expected = SpecExpected{
                    .boundary_seq_len = boundary_u32,
                    .lookahead_token = tokens[end],
                    .media_digest = media_digest,
                    .adapter_identity = adapter_identity,
                };
                sc.validate(sc.ctx, views.spec, spec_expected) catch |err| {
                    self.last_error = err;
                    break;
                };
            }
            const target_expected = envelope_mod.Expected{
                .boundary_seq_len = boundary_u32,
                .mrope_next_pos = views.mrope_next_pos,
                .media_digest = media_digest,
                .adapter_identity = adapter_identity,
            };
            self.target.restore(self.target.ctx, hit.kv_bytes, views.target, target_expected) catch |err| {
                return err;
            };
            if (self.spec) |sc| sc.apply(sc.ctx, views.spec) catch |err| {
                return err;
            };

            const obs = self.findOrInsertObserved(prefix_hash);
            obs.spilled = true;
            obs.seen_count +|= 1;
            self.clearDeferredMatching(prefix_hash);

            parent = prefix_hash;
            off = end;
            result.restored_tokens = boundary_u32;
            result.reloads_hit += 1;
        }
        return result;
    }

    /// Evaluates E1 SARIA admission and either asynchronously spills one exact
    /// 512-token boundary or captures it into a preallocated `DeferredBoundary`
    /// slot for zero-disk-write single-shot rejection (promoted on Turn 2 via
    /// `noteRamReuse`). Returns `true` only when a disk spill is actually queued.
    pub fn spillBoundary(
        self: *SerialDiskCache,
        tokens: []const u32,
        boundary: u32,
        lookahead_token: u32,
        mrope_next_pos: u32,
        media_digest: u64,
        adapter_identity: u64,
        hit_count: u32,
        evict_first: bool,
    ) !bool {
        if (boundary == 0 or boundary % BLOCK_TOKENS != 0 or boundary > tokens.len) return error.InvalidConfig;
        const resolved_mrope = if (mrope_next_pos != 0) mrope_next_pos else self.mropeForBoundary(boundary);
        if (resolved_mrope == 0 or resolved_mrope == envelope_mod.MROPE_NEXT_POS_ANY) return error.InvalidConfig;

        const chunk = tokens[0..boundary];
        const chain_seed = self.chainSeed(media_digest, adapter_identity);
        var parent_hash = chain_seed;
        var prefix_hash = parent_hash;
        var off: usize = 0;
        while (off < chunk.len) : (off += BLOCK_TOKENS) {
            parent_hash = prefix_hash;
            prefix_hash = prefix_cache.hashBlock(parent_hash, chunk[off .. off + BLOCK_TOKENS]);
        }

        const obs = self.findOrInsertObserved(prefix_hash);
        if (obs.spilled) return false;
        const prev_seen_count = obs.seen_count;
        const eff_hits = @max(hit_count, prev_seen_count);
        obs.seen_count +|= 1;

        const est_bytes = estimateArtifactBytes(self.max_kv_bytes, self.max_gdn_bytes, self.max_envelope_bytes);
        const decision = self.disk.shouldAdmitSpill(.{
            .hit_count = eff_hits,
            .prefix_tokens = boundary,
            .evict_first = evict_first,
            .already_spilled = false,
            .estimated_bytes = est_bytes,
        });

        switch (decision) {
            .admit => {
                // Avoid writing unreachable orphan artifacts whose parent
                // boundary was never spilled to disk.
                if (boundary > BLOCK_TOKENS and !self.isObservedSpilled(parent_hash)) {
                    return false;
                }
                const kv_scratch = self.disk.foregroundKvScratch()[0..self.max_kv_bytes];
                const state_scratch = self.disk.foregroundStateScratch()[0..self.max_envelope_bytes];
                const gdn_scratch = self.disk.foregroundGdnScratch()[0..self.max_gdn_bytes];
                const encoded = try self.encodeBoundaryInto(
                    boundary,
                    lookahead_token,
                    resolved_mrope,
                    media_digest,
                    adapter_identity,
                    kv_scratch,
                    state_scratch,
                );
                const enqueued = try self.disk.spillAsync(.{
                    .prefix_hash = prefix_hash,
                    .parent_hash = parent_hash,
                    .tokens = chunk[chunk.len - BLOCK_TOKENS ..],
                    .num_kv_layers = if (encoded.kv_len > 0) 1 else 0,
                    .kv_format = self.kv_format,
                    .quant_profile_tag = self.quant_profile_tag,
                    .kv_bytes_per_layer = @intCast(encoded.kv_len),
                    .kv_bytes = kv_scratch[0..encoded.kv_len],
                    .gdn_bytes = if (gdn_scratch.len > 0) gdn_scratch else null,
                    .state_bytes = encoded.state_bytes,
                });
                if (enqueued) {
                    obs.spilled = true;
                    self.clearDeferredMatching(prefix_hash);
                }
                return enqueued;
            },
            .reject_low_hits => {
                const parent_anchored = (boundary == BLOCK_TOKENS) or
                    self.isObservedSpilled(parent_hash) or
                    self.hasDeferred(parent_hash);
                if (self.deferred_slots.len > 0 and !evict_first and parent_anchored) {
                    if (self.selectDeferredSlot(prefix_hash, chain_seed, chunk)) |slot| {
                        slot.valid = false;
                        const encoded = try self.encodeBoundaryInto(
                            boundary,
                            lookahead_token,
                            resolved_mrope,
                            media_digest,
                            adapter_identity,
                            slot.kv_buf,
                            slot.state_buf,
                        );
                        @memcpy(&slot.tokens, chunk[chunk.len - BLOCK_TOKENS ..]);
                        slot.prefix_hash = prefix_hash;
                        slot.parent_hash = parent_hash;
                        slot.boundary = boundary;
                        slot.kv_len = encoded.kv_len;
                        slot.state_len = encoded.state_bytes.len;
                        slot.evict_first = evict_first;
                        slot.valid = true;
                    }
                }
                return false;
            },
            else => return false,
        }
    }

    /// Records RAM prefix reuse (`R11`) across all complete 512-token boundaries
    /// in `tokens` and promotes any matching `DeferredBoundary` slot to an async
    /// SSD spill once E1 SARIA admission confirms reuse. Zero heap allocations.
    pub fn noteRamReuse(
        self: *SerialDiskCache,
        tokens: []const u32,
        media_digest: u64,
        adapter_identity: u64,
    ) void {
        if (tokens.len < BLOCK_TOKENS) return;
        var parent = self.chainSeed(media_digest, adapter_identity);
        var off: usize = 0;
        while (off + BLOCK_TOKENS <= tokens.len) : (off += BLOCK_TOKENS) {
            const end = off + BLOCK_TOKENS;
            const block = tokens[off..end];
            const prefix_hash = prefix_cache.hashBlock(parent, block);
            const obs = self.findOrInsertObserved(prefix_hash);
            const prev_seen_count = obs.seen_count;
            obs.seen_count +|= 1;

            if (!obs.spilled and (end == BLOCK_TOKENS or self.isObservedSpilled(parent))) {
                for (self.deferred_slots) |*slot| {
                    if (!slot.valid or slot.prefix_hash != prefix_hash or slot.parent_hash != parent or slot.boundary != end) {
                        continue;
                    }
                    if (!std.mem.eql(u32, &slot.tokens, block)) continue;

                    const decision = self.disk.shouldAdmitSpill(.{
                        .hit_count = @max(@as(u32, 1), prev_seen_count),
                        .prefix_tokens = slot.boundary,
                        .evict_first = slot.evict_first,
                        .already_spilled = false,
                        .estimated_bytes = estimateArtifactBytes(slot.kv_len, self.max_gdn_bytes, slot.state_len),
                    });
                    if (decision.isAdmitted()) {
                        const gdn_scratch = self.disk.foregroundGdnScratch()[0..self.max_gdn_bytes];
                        const payload: prefix_cache.DiskSpillPayload = .{
                            .prefix_hash = slot.prefix_hash,
                            .parent_hash = slot.parent_hash,
                            .tokens = &slot.tokens,
                            .num_kv_layers = if (slot.kv_len > 0) 1 else 0,
                            .kv_format = self.kv_format,
                            .quant_profile_tag = self.quant_profile_tag,
                            .kv_bytes_per_layer = @intCast(slot.kv_len),
                            .kv_bytes = slot.kv_buf[0..slot.kv_len],
                            .gdn_bytes = if (gdn_scratch.len > 0) gdn_scratch else null,
                            .state_bytes = slot.state_buf[0..slot.state_len],
                        };
                        var enqueued = self.disk.spillAsync(payload) catch |err| {
                            self.deferred_spill_errors +|= 1;
                            self.last_error = err;
                            break;
                        };
                        // When RAM-saving 1-slot pending staging is momentarily
                        // busy writing the preceding boundary, drain it once so
                        // multi-boundary `[512, 1024, ...]` promotion succeeds
                        // without allocating a second 65–107 MiB staging slot.
                        if (!enqueued) {
                            self.disk.flush();
                            enqueued = self.disk.spillAsync(payload) catch |err| {
                                self.deferred_spill_errors +|= 1;
                                self.last_error = err;
                                break;
                            };
                        }
                        if (enqueued) {
                            obs.spilled = true;
                            slot.valid = false;
                        }
                    }
                    break;
                }
            }
            parent = prefix_hash;
        }
    }
};

const TestTarget = struct {
    state: u64,
    kv_size: usize = 16,
    last_restored_mrope: u32 = 0,
    last_restored_boundary: u32 = 0,

    fn encode(
        ctx: *anyopaque,
        boundary: u32,
        mrope_next_pos: u32,
        kv_out: []u8,
        state_out: []u8,
    ) anyerror!EncodedSizes {
        const self: *TestTarget = @ptrCast(@alignCast(ctx));
        std.mem.writeInt(u64, state_out[0..8], self.state + boundary + mrope_next_pos, .little);
        if (self.kv_size > 0) {
            @memset(kv_out[0..self.kv_size], @intCast(boundary & 0xff));
        }
        return .{ .kv_bytes = self.kv_size, .state_bytes = 8 };
    }

    fn restore(
        ctx: *anyopaque,
        kv_bytes: []const u8,
        state_bytes: []const u8,
        expected: envelope_mod.Expected,
    ) anyerror!void {
        const self: *TestTarget = @ptrCast(@alignCast(ctx));
        if (kv_bytes.len != self.kv_size or state_bytes.len != 8) return error.InvalidData;
        const want = self.state + expected.boundary_seq_len + expected.mrope_next_pos;
        if (std.mem.readInt(u64, state_bytes[0..8], .little) != want) return error.InvalidData;
        self.last_restored_mrope = expected.mrope_next_pos;
        self.last_restored_boundary = expected.boundary_seq_len;
    }
};

const TestSpec = struct {
    fn encode(_: *anyopaque, boundary: u32, lookahead: u32, out: []u8) anyerror![]const u8 {
        std.mem.writeInt(u64, out[0..8], @as(u64, boundary) << 32 | lookahead, .little);
        return out[0..8];
    }
    fn validate(_: *anyopaque, bytes: []const u8, expected: SpecExpected) anyerror!void {
        if (bytes.len != 8) return error.InvalidData;
        const value = std.mem.readInt(u64, bytes[0..8], .little);
        if (value != (@as(u64, expected.boundary_seq_len) << 32 | expected.lookahead_token)) return error.InvalidData;
    }
    fn apply(_: *anyopaque, _: []const u8) anyerror!void {}
};

test "M9.25 SerialDiskCache restores chained 512-token target and spec state" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    var target: TestTarget = .{ .state = 100 };
    var spec: TestSpec = .{};
    var cache = try SerialDiskCache.init(std.testing.allocator, .{
        .cache_dir = dir,
        .amf_header_crc32 = 1,
        .amf_dir_crc32 = 2,
        .namespace_seed = 3,
        .kv_format = .fp16_tile,
        .max_kv_bytes = 16,
        .max_target_state_bytes = 8,
        .max_spec_state_bytes = 8,
        .max_envelope_bytes = 256,
        .enable_async_worker = false,
        .saria = .{ .enabled = false },
    }, .{ .ctx = &target, .encode = TestTarget.encode, .restore = TestTarget.restore }, .{
        .ctx = &spec,
        .encode = TestSpec.encode,
        .validate = TestSpec.validate,
        .apply = TestSpec.apply,
    });
    defer cache.deinit();

    try std.testing.expect(cache.hasSpecCodec());

    var tokens: [1025]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 1);
    try std.testing.expect(try cache.spillBoundary(tokens[0..1024], 512, tokens[512], 512, 7, 9, 1, false));
    try std.testing.expect(try cache.spillBoundary(tokens[0..1024], 1024, tokens[1024], 1024, 7, 9, 1, false));
    // Duplicate spill for already-spilled boundary is suppressed in observed ring.
    try std.testing.expect(!(try cache.spillBoundary(tokens[0..1024], 512, tokens[512], 512, 7, 9, 1, false)));
    cache.flush();

    const restored = try cache.restorePrefix(&tokens, 7, 9);
    try std.testing.expectEqual(@as(u32, 1024), restored.restored_tokens);
    try std.testing.expectEqual(@as(u32, 2), restored.reloads_hit);
    try std.testing.expectEqual(@as(u32, 1024), target.last_restored_mrope);

    const wrong_media = try cache.restorePrefix(&tokens, 8, 9);
    try std.testing.expectEqual(@as(u32, 0), wrong_media.restored_tokens);
}

test "M9.25 SerialDiskCache E1 SARIA defers single-shot prefix and spills asynchronously on Turn 2 noteRamReuse" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/e1_deferred", .{tmp.sub_path});

    var tokens: [513]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(5000 + i);

    // Turn 1 -> SARIA rejects cold single-shot spill (0 disk writes, stashed in deferred slot).
    // Turn 2 -> noteRamReuse confirms reuse and promotes deferred boundary to async SSD spill.
    {
        var target: TestTarget = .{ .state = 200 };
        var spec: TestSpec = .{};
        var cache = try SerialDiskCache.init(std.testing.allocator, .{
            .cache_dir = dir,
            .amf_header_crc32 = 11,
            .amf_dir_crc32 = 22,
            .namespace_seed = 33,
            .kv_format = .fp16_tile,
            .max_kv_bytes = 16,
            .max_target_state_bytes = 8,
            .max_spec_state_bytes = 8,
            .max_envelope_bytes = 256,
            .max_deferred_boundaries = 2,
            .enable_async_worker = true,
            .saria = .{
                .enabled = true,
                .min_hit_count = 1,
                .min_prefix_tokens = BLOCK_TOKENS,
            },
        }, .{ .ctx = &target, .encode = TestTarget.encode, .restore = TestTarget.restore }, .{
            .ctx = &spec,
            .encode = TestSpec.encode,
            .validate = TestSpec.validate,
            .apply = TestSpec.apply,
        });
        defer cache.deinit();

        const turn1_spilled = try cache.spillBoundary(tokens[0..512], 512, tokens[512], 512, 0, 9, 0, false);
        try std.testing.expect(!turn1_spilled);
        cache.flush();
        try std.testing.expectEqual(@as(u64, 0), cache.stats().spills_completed);
        try std.testing.expectEqual(@as(u64, 1), cache.stats().spills_rejected_low_hits);
        try std.testing.expect(cache.deferred_slots[0].valid);

        // Turn 2 RAM prefix reuse promotes deferred boundary to async SSD spill.
        cache.noteRamReuse(&tokens, 0, 9);
        cache.flush();
        try std.testing.expectEqual(@as(u64, 1), cache.stats().spills_completed);
        try std.testing.expectEqual(@as(u64, 0), cache.stats().spills_failed);
        try std.testing.expectEqual(@as(u64, 0), cache.deferred_spill_errors);
        try std.testing.expect(!cache.deferred_slots[0].valid);

        // Subsequent reuse does not duplicate the spill.
        cache.noteRamReuse(&tokens, 0, 9);
        cache.flush();
        try std.testing.expectEqual(@as(u64, 1), cache.stats().spills_completed);
    }

    // Fresh cold SerialDiskCache instance reloads the promoted artifact cleanly.
    {
        var cold_target: TestTarget = .{ .state = 200 };
        var cold_spec: TestSpec = .{};
        var cold_cache = try SerialDiskCache.init(std.testing.allocator, .{
            .cache_dir = dir,
            .amf_header_crc32 = 11,
            .amf_dir_crc32 = 22,
            .namespace_seed = 33,
            .kv_format = .fp16_tile,
            .max_kv_bytes = 16,
            .max_target_state_bytes = 8,
            .max_spec_state_bytes = 8,
            .max_envelope_bytes = 256,
            .enable_async_worker = false,
            .saria = .{ .enabled = true, .min_hit_count = 1, .min_prefix_tokens = BLOCK_TOKENS },
        }, .{ .ctx = &cold_target, .encode = TestTarget.encode, .restore = TestTarget.restore }, .{
            .ctx = &cold_spec,
            .encode = TestSpec.encode,
            .validate = TestSpec.validate,
            .apply = TestSpec.apply,
        });
        defer cold_cache.deinit();

        const restored = try cold_cache.restorePrefix(&tokens, 0, 9);
        try std.testing.expectEqual(@as(u32, 512), restored.restored_tokens);
        try std.testing.expectEqual(@as(u32, 1), restored.reloads_hit);
        try std.testing.expectEqual(@as(u32, 512), cold_target.last_restored_mrope);

        // Restored boundary is marked spilled in `observed`, preventing redundant re-spills.
        try std.testing.expect(!(try cold_cache.spillBoundary(tokens[0..512], 512, tokens[512], 512, 0, 9, 5, false)));
        try std.testing.expectEqual(@as(u64, 0), cold_cache.stats().spills_completed);
    }
}

test "M9.25 SerialDiskCache multimodal custom mrope_next_pos round-trip, zero-KV mode, and text collision isolation" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/mm_mrope", .{tmp.sub_path});

    var tokens: [513]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(9000 + i);

    // 1. Spill both multimodal (media_digest != 0, custom mrope_next_pos = 340) and
    //    text-only (media_digest == 0, mrope_next_pos = 512) for the EXACT SAME tokens.
    var target: TestTarget = .{ .state = 300, .kv_size = 0 };
    var cache = try SerialDiskCache.init(std.testing.allocator, .{
        .cache_dir = dir,
        .amf_header_crc32 = 41,
        .amf_dir_crc32 = 42,
        .namespace_seed = 43,
        .kv_format = .none,
        .max_kv_bytes = 0,
        .max_target_state_bytes = 8,
        .max_spec_state_bytes = 0,
        .max_envelope_bytes = 256,
        .enable_async_worker = false,
        .saria = .{ .enabled = false },
    }, .{ .ctx = &target, .encode = TestTarget.encode, .restore = TestTarget.restore }, null);
    defer cache.deinit();

    try std.testing.expect(!cache.hasSpecCodec());

    const mm_digest: u64 = 0xCAFE_BABE_1234_5678;
    const custom_mrope: u32 = 340;
    try std.testing.expect(try cache.spillBoundary(tokens[0..512], 512, tokens[512], custom_mrope, mm_digest, 5, 1, false));
    try std.testing.expect(try cache.spillBoundary(tokens[0..512], 512, tokens[512], 512, 0, 5, 1, false));
    cache.flush();

    // Multimodal restore accepts custom mRoPE via MROPE_NEXT_POS_ANY and passes 340 to TargetCodec.restore.
    const mm_res = try cache.restorePrefix(&tokens, mm_digest, 5);
    try std.testing.expectEqual(@as(u32, 512), mm_res.restored_tokens);
    try std.testing.expectEqual(@as(u32, 1), mm_res.reloads_hit);
    try std.testing.expectEqual(custom_mrope, target.last_restored_mrope);

    // Text-only restore (media_digest == 0) is completely isolated and restores mrope = 512.
    const txt_res = try cache.restorePrefix(&tokens, 0, 5);
    try std.testing.expectEqual(@as(u32, 512), txt_res.restored_tokens);
    try std.testing.expectEqual(@as(u32, 1), txt_res.reloads_hit);
    try std.testing.expectEqual(@as(u32, 512), target.last_restored_mrope);

    // Unseen media_digest misses cleanly (0 collision with text or prior image).
    const other_mm = try cache.restorePrefix(&tokens, mm_digest ^ 1, 5);
    try std.testing.expectEqual(@as(u32, 0), other_mm.restored_tokens);
    try std.testing.expectEqual(@as(u32, 0), other_mm.reloads_hit);
}

test "M9.25 SerialDiskCache.init FailingAllocator unwinds cleanly without leak or double-free" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/oom", .{tmp.sub_path});

    var target: TestTarget = .{ .state = 1 };
    var spec: TestSpec = .{};
    var fail_idx: usize = 0;
    while (fail_idx < 64) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_idx });
        const res = SerialDiskCache.init(fa.allocator(), .{
            .cache_dir = dir,
            .amf_header_crc32 = 1,
            .amf_dir_crc32 = 2,
            .namespace_seed = 3,
            .kv_format = .fp16_tile,
            .max_kv_bytes = 16,
            .max_target_state_bytes = 8,
            .max_spec_state_bytes = 8,
            .max_envelope_bytes = 256,
            .max_pending_spills = 2,
            .max_deferred_boundaries = 2,
            .enable_async_worker = false,
        }, .{ .ctx = &target, .encode = TestTarget.encode, .restore = TestTarget.restore }, .{
            .ctx = &spec,
            .encode = TestSpec.encode,
            .validate = TestSpec.validate,
            .apply = TestSpec.apply,
        });
        if (res) |c_val| {
            var cache = c_val;
            cache.deinit();
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
        }
    }
    try std.testing.expect(fail_idx >= 8 and fail_idx < 64);
}

test "M9.25 SerialDiskCache noteRamReuse drains 1-slot pending queue to promote multi-boundary async chain" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/single_slot_async", .{tmp.sub_path});

    var tokens: [1025]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(12000 + i);

    {
        var target: TestTarget = .{ .state = 777 };
        var cache = try SerialDiskCache.init(std.testing.allocator, .{
            .cache_dir = dir,
            .amf_header_crc32 = 71,
            .amf_dir_crc32 = 72,
            .namespace_seed = 73,
            .kv_format = .fp16_tile,
            .max_kv_bytes = 16,
            .max_target_state_bytes = 8,
            .max_spec_state_bytes = 0,
            .max_envelope_bytes = 256,
            .max_pending_spills = 1,
            .max_deferred_boundaries = 2,
            .enable_async_worker = true,
            .saria = .{ .enabled = true, .min_hit_count = 1, .min_prefix_tokens = BLOCK_TOKENS },
        }, .{ .ctx = &target, .encode = TestTarget.encode, .restore = TestTarget.restore }, null);
        defer cache.deinit();

        try std.testing.expect(!(try cache.spillBoundary(tokens[0..512], 512, tokens[512], 512, 0, 0, 0, false)));
        try std.testing.expect(!(try cache.spillBoundary(tokens[0..1024], 1024, tokens[1024], 1024, 0, 0, 0, false)));
        try std.testing.expectEqual(@as(u64, 0), cache.stats().spills_completed);

        cache.noteRamReuse(&tokens, 0, 0);
        cache.flush();
        try std.testing.expectEqual(@as(u64, 2), cache.stats().spills_completed);
        try std.testing.expectEqual(@as(u64, 0), cache.deferred_spill_errors);
    }

    {
        var cold_target: TestTarget = .{ .state = 777 };
        var cold_cache = try SerialDiskCache.init(std.testing.allocator, .{
            .cache_dir = dir,
            .amf_header_crc32 = 71,
            .amf_dir_crc32 = 72,
            .namespace_seed = 73,
            .kv_format = .fp16_tile,
            .max_kv_bytes = 16,
            .max_target_state_bytes = 8,
            .max_spec_state_bytes = 0,
            .max_envelope_bytes = 256,
            .enable_async_worker = false,
            .saria = .{ .enabled = true, .min_hit_count = 1, .min_prefix_tokens = BLOCK_TOKENS },
        }, .{ .ctx = &cold_target, .encode = TestTarget.encode, .restore = TestTarget.restore }, null);
        defer cold_cache.deinit();

        const restored = try cold_cache.restorePrefix(&tokens, 0, 0);
        try std.testing.expectEqual(@as(u32, 1024), restored.restored_tokens);
        try std.testing.expectEqual(@as(u32, 2), restored.reloads_hit);
    }
}

test "M9.25 SerialDiskCache E1 SARIA preserves root-anchored deferred chain on prompts exceeding slot count" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/e1_long_chain", .{tmp.sub_path});

    var tokens: [2049]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(7000 + i);

    {
        var target: TestTarget = .{ .state = 500 };
        var cache = try SerialDiskCache.init(std.testing.allocator, .{
            .cache_dir = dir,
            .amf_header_crc32 = 51,
            .amf_dir_crc32 = 52,
            .namespace_seed = 53,
            .kv_format = .fp16_tile,
            .max_kv_bytes = 16,
            .max_target_state_bytes = 8,
            .max_spec_state_bytes = 0,
            .max_envelope_bytes = 256,
            .max_deferred_boundaries = 2,
            .enable_async_worker = false,
            .saria = .{ .enabled = true, .min_hit_count = 1, .min_prefix_tokens = BLOCK_TOKENS },
        }, .{ .ctx = &target, .encode = TestTarget.encode, .restore = TestTarget.restore }, null);
        defer cache.deinit();

        // Turn 1 crosses 512, 1024, 1536, 2048 with only 2 deferred slots:
        // [512, 1024] MUST NOT be evicted by their descendants [1536, 2048].
        var b: u32 = 512;
        while (b <= 2048) : (b += 512) {
            try std.testing.expect(!(try cache.spillBoundary(tokens[0..b], b, tokens[b], b, 0, 0, 0, false)));
        }
        try std.testing.expectEqual(@as(u64, 0), cache.stats().spills_completed);

        // Turn 2 confirms RAM reuse -> promotes [512, 1024] cleanly.
        cache.noteRamReuse(&tokens, 0, 0);
        cache.flush();
        try std.testing.expectEqual(@as(u64, 2), cache.stats().spills_completed);
    }

    // Cold restart reloads the contiguous [512, 1024] chain (1024 tokens, not 0).
    {
        var cold_target: TestTarget = .{ .state = 500 };
        var cold_cache = try SerialDiskCache.init(std.testing.allocator, .{
            .cache_dir = dir,
            .amf_header_crc32 = 51,
            .amf_dir_crc32 = 52,
            .namespace_seed = 53,
            .kv_format = .fp16_tile,
            .max_kv_bytes = 16,
            .max_target_state_bytes = 8,
            .max_spec_state_bytes = 0,
            .max_envelope_bytes = 256,
            .enable_async_worker = false,
            .saria = .{ .enabled = true, .min_hit_count = 1, .min_prefix_tokens = BLOCK_TOKENS },
        }, .{ .ctx = &cold_target, .encode = TestTarget.encode, .restore = TestTarget.restore }, null);
        defer cold_cache.deinit();

        const restored = try cold_cache.restorePrefix(&tokens, 0, 0);
        try std.testing.expectEqual(@as(u32, 1024), restored.restored_tokens);
        try std.testing.expectEqual(@as(u32, 2), restored.reloads_hit);
    }
}
