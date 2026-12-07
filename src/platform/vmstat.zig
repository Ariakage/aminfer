//! Native macOS VM, swap, per-process task_vm_info/rusage, malloc heap, and monotonic clock probe.
//! Reads Mach `host_statistics64(HOST_VM_INFO64)`, `task_info(TASK_VM_INFO)`,
//! `proc_pid_rusage(RUSAGE_INFO_V6)`, `sysctlbyname("vm.swapusage")`,
//! `malloc_zone_statistics(null, ...)`, and `clock_gettime(CLOCK_UPTIME_RAW)`
//! without spawning subprocesses or allocating on the heap.

const builtin = @import("builtin");
const std = @import("std");
const c = @import("apple_bridge");
const page = @import("../mem/page.zig");

const HOST_VM_INFO64: c_int = 4;

/// Matches `struct vm_statistics64` through rev1 (`HOST_VM_INFO64_REV1_COUNT`)
/// in `<mach/vm_statistics.h>`, which carries `pageouts` and `swapouts`.
const VmStatistics64 = extern struct {
    free_count: u32,
    active_count: u32,
    inactive_count: u32,
    wire_count: u32,
    zero_fill_count: u64,
    reactivations: u64,
    pageins: u64,
    pageouts: u64,
    faults: u64,
    cow_faults: u64,
    lookups: u64,
    hits: u64,
    purges: u64,
    purgeable_count: u32,
    speculative_count: u32,
    decompressions: u64,
    compressions: u64,
    swapins: u64,
    swapouts: u64,
    compressor_page_count: u32,
    throttled_count: u32,
    external_page_count: u32,
    internal_page_count: u32,
    total_uncompressed_pages_in_compressor: u64,
};

const HOST_VM_INFO64_REV1_COUNT: u32 = @sizeOf(VmStatistics64) / @sizeOf(c_int);

/// Matches `struct xsw_usage` in `<sys/sysctl.h>`.
const XswUsage = extern struct {
    xsu_total: u64,
    xsu_avail: u64,
    xsu_used: u64,
    xsu_pagesize: u32,
    xsu_encrypted: c_int,
};

/// Matches `malloc_statistics_t` in `<malloc/malloc.h>`.
const MallocStatistics = extern struct {
    blocks_in_use: c_uint,
    size_in_use: usize,
    max_size_in_use: usize,
    size_allocated: usize,
};

comptime {
    if (@sizeOf(VmStatistics64) != 152) @compileError("VmStatistics64 rev1 must be 152 bytes");
    if (@offsetOf(VmStatistics64, "pageouts") != 40) @compileError("VmStatistics64.pageouts offset mismatch");
    if (@offsetOf(VmStatistics64, "purgeable_count") != 88) @compileError("VmStatistics64.purgeable_count offset mismatch");
    if (@offsetOf(VmStatistics64, "speculative_count") != 92) @compileError("VmStatistics64.speculative_count offset mismatch");
    if (@offsetOf(VmStatistics64, "swapouts") != 120) @compileError("VmStatistics64.swapouts offset mismatch");
    if (@offsetOf(VmStatistics64, "compressor_page_count") != 128) @compileError("VmStatistics64.compressor_page_count offset mismatch");
    if (@offsetOf(VmStatistics64, "external_page_count") != 136) @compileError("VmStatistics64.external_page_count offset mismatch");
    if (@offsetOf(VmStatistics64, "internal_page_count") != 140) @compileError("VmStatistics64.internal_page_count offset mismatch");
    if (@sizeOf(XswUsage) != 32) @compileError("XswUsage must be 32 bytes");
    if (@sizeOf(MallocStatistics) != 32) @compileError("MallocStatistics must be 32 bytes");
}

extern "c" var vm_kernel_page_size: usize;

extern "c" fn host_statistics64(
    host_priv: std.c.mach_port_t,
    flavor: c_int,
    host_info64_out: *anyopaque,
    host_info64_outCnt: *u32,
) c_int;

extern "c" fn malloc_zone_statistics(zone: ?*anyopaque, stats: *MallocStatistics) void;

pub const Error = error{
    HostStatsFailed,
    ShortHostStats,
    SwapUsageFailed,
    UnexpectedSize,
    ClockFailed,
};

pub const SwapError = error{
    /// System swapout counter increased during the measured window.
    SwapOccurred,
    /// Current process lifetime compressed bytes increased during the measured window.
    ProcessCompressed,
    /// Current process ledger swap-in bytes increased during the measured window.
    ProcessSwapped,
};

/// Tiered Spike S9 swap-gate policy (`C33`):
/// - `.host_strict` (Tier 2): fail-closed host-wide `vm_statistics64.swapouts` check
///   for CLI inference and real-checkpoint large-model benchmarks.
/// - `.process_tiered` (Tier 1): per-process Mach `TASK_VM_INFO` (`ledger_swapins_bytes`)
///   check for `zig build test` synthetic gates, immune to unrelated desktop app swapouts
///   and background XNU unwired-page compression while failing closed if `task_vm` is
///   unavailable (`compressed_lifetime_bytes` and `decompressions` stay telemetry; use
///   `checkProcessNoCompress` when strict zero-compression gating is desired).
pub const SwapPolicy = enum {
    host_strict,
    process_tiered,
};

/// Default benchmark swap policy: `.process_tiered` under `zig build test` and
/// `.host_strict` in CLI binaries (`aminfer bench-*`, `aminfer serve`, etc.).
pub inline fn defaultBenchPolicy() SwapPolicy {
    return if (builtin.is_test) .process_tiered else .host_strict;
}

/// Current-process Mach `TASK_VM_INFO` + `proc_pid_rusage(RUSAGE_INFO_V6)` snapshot.
pub const TaskVmSnapshot = struct {
    resident_size_bytes: u64 = 0,
    phys_footprint_bytes: u64 = 0,
    internal_bytes: u64 = 0,
    external_bytes: u64 = 0,
    compressed_bytes: u64 = 0,
    compressed_peak_bytes: u64 = 0,
    compressed_lifetime_bytes: u64 = 0,
    ledger_swapins_bytes: u64 = 0,
    wired_size_bytes: u64 = 0,
    decompressions: u64 = 0,
    page_size_bytes: u64 = 0,
    available: bool = false,
    rusage_available: bool = false,

    pub fn capture() Error!TaskVmSnapshot {
        var raw: c.ami_task_vm_snapshot = std.mem.zeroes(c.ami_task_vm_snapshot);
        if (c.ami_task_vm_snapshot_capture(&raw) != c.AMI_OK or raw.available == 0) {
            return error.HostStatsFailed;
        }
        return .{
            .resident_size_bytes = raw.resident_size_bytes,
            .phys_footprint_bytes = raw.phys_footprint_bytes,
            .internal_bytes = raw.internal_bytes,
            .external_bytes = raw.external_bytes,
            .compressed_bytes = raw.compressed_bytes,
            .compressed_peak_bytes = raw.compressed_peak_bytes,
            .compressed_lifetime_bytes = raw.compressed_lifetime_bytes,
            .ledger_swapins_bytes = raw.ledger_swapins_bytes,
            .wired_size_bytes = raw.wired_size_bytes,
            .decompressions = raw.decompressions,
            .page_size_bytes = raw.page_size_bytes,
            .available = raw.available != 0,
            .rusage_available = raw.rusage_available != 0,
        };
    }

    pub fn compressedLifetimeDelta(before: TaskVmSnapshot, after: TaskVmSnapshot) u64 {
        return after.compressed_lifetime_bytes -| before.compressed_lifetime_bytes;
    }

    pub fn ledgerSwapinsDelta(before: TaskVmSnapshot, after: TaskVmSnapshot) u64 {
        return after.ledger_swapins_bytes -| before.ledger_swapins_bytes;
    }

    pub fn decompressionsDelta(before: TaskVmSnapshot, after: TaskVmSnapshot) u64 {
        return after.decompressions -| before.decompressions;
    }

    pub fn wiredBytesDelta(before: TaskVmSnapshot, after: TaskVmSnapshot) u64 {
        return after.wired_size_bytes -| before.wired_size_bytes;
    }

    pub fn wiredPages(self: TaskVmSnapshot) u64 {
        const ps: u64 = if (self.page_size_bytes > 0) self.page_size_bytes else page.APPLE_PAGE_SIZE;
        return self.wired_size_bytes / ps;
    }
};

pub const HeapStats = struct {
    blocks_in_use: u64,
    size_in_use: u64,
    max_size_in_use: u64,
    size_allocated: u64,
};

pub const HeapDelta = struct {
    blocks_in_use: i64,
    size_in_use: i64,
    max_size_in_use: i64,
    size_allocated: i64,
};

pub const Snapshot = struct {
    swapouts: u64,
    pageouts: u64,
    swap_total_bytes: u64,
    swap_used_bytes: u64,
    swap_avail_bytes: u64,
    heap: HeapStats,
    /// Kernel VM page size (`vm_kernel_page_size`, `16 KiB` on Apple Silicon).
    page_size: u64 = page.APPLE_PAGE_SIZE,
    /// Live Mach `HOST_VM_INFO64` page breakdown (ADR-0020 P1-B).
    /// Note: XNU's `vm_statistics64.free_count` includes `speculative_count`, so
    /// `capture()` normalizes `free_pages = vm.free_count -| vm.speculative_count`
    /// (matching macOS `vm_stat`) so `free_pages + speculative_pages` never
    /// double-counts speculative pages.
    free_pages: u64 = 0,
    speculative_pages: u64 = 0,
    purgeable_pages: u64 = 0,
    external_pages: u64 = 0,
    inactive_pages: u64 = 0,
    internal_pages: u64 = 0,
    compressor_pages: u64 = 0,
    wire_pages: u64 = 0,
    active_pages: u64 = 0,
    /// Per-process Mach `TASK_VM_INFO` + `proc_pid_rusage(RUSAGE_INFO_V6)` snapshot.
    task_vm: TaskVmSnapshot = .{},

    pub fn capture() Error!Snapshot {
        const host = std.c.mach_host_self();
        defer _ = std.c.mach_port_deallocate(std.c.mach_task_self(), host);

        var vm: VmStatistics64 = std.mem.zeroes(VmStatistics64);
        var count: u32 = HOST_VM_INFO64_REV1_COUNT;
        if (host_statistics64(host, HOST_VM_INFO64, &vm, &count) != 0) {
            return error.HostStatsFailed;
        }
        if (count < HOST_VM_INFO64_REV1_COUNT) {
            return error.ShortHostStats;
        }

        var swap: XswUsage = std.mem.zeroes(XswUsage);
        var swap_size: usize = @sizeOf(XswUsage);
        if (std.c.sysctlbyname("vm.swapusage", &swap, &swap_size, null, 0) != 0) {
            return error.SwapUsageFailed;
        }
        if (swap_size != @sizeOf(XswUsage)) {
            return error.UnexpectedSize;
        }

        var mstats: MallocStatistics = std.mem.zeroes(MallocStatistics);
        malloc_zone_statistics(null, &mstats);

        const task_vm = try TaskVmSnapshot.capture();

        const kernel_page_size: u64 = if (vm_kernel_page_size > 0)
            @intCast(vm_kernel_page_size)
        else
            page.APPLE_PAGE_SIZE;

        return .{
            .swapouts = vm.swapouts,
            .pageouts = vm.pageouts,
            .swap_total_bytes = swap.xsu_total,
            .swap_used_bytes = swap.xsu_used,
            .swap_avail_bytes = swap.xsu_avail,
            .heap = .{
                .blocks_in_use = mstats.blocks_in_use,
                .size_in_use = mstats.size_in_use,
                .max_size_in_use = mstats.max_size_in_use,
                .size_allocated = mstats.size_allocated,
            },
            .page_size = kernel_page_size,
            .free_pages = vm.free_count -| vm.speculative_count,
            .speculative_pages = vm.speculative_count,
            .purgeable_pages = vm.purgeable_count,
            .external_pages = vm.external_page_count,
            .inactive_pages = vm.inactive_count,
            .internal_pages = vm.internal_page_count,
            .compressor_pages = vm.compressor_page_count,
            .wire_pages = vm.wire_count,
            .active_pages = vm.active_count,
            .task_vm = task_vm,
        };
    }

    /// Returns live RAM bytes that XNU can reclaim without compressing or
    /// swapping anonymous memory (ADR-0020 P1-B):
    /// strictly `(free_pages + speculative_pages + purgeable_pages + external_pages) * page_size`.
    /// Explicitly excludes anonymous `inactive_pages` and `internal_pages`.
    pub fn liveZeroSwapReclaimableBytes(self: Snapshot) u64 {
        const ps: u64 = if (self.page_size > 0) self.page_size else page.APPLE_PAGE_SIZE;
        const reclaimable_pages: u64 = self.free_pages +|
            self.speculative_pages +|
            self.purgeable_pages +|
            self.external_pages;
        return reclaimable_pages *| ps;
    }

    /// Returns strictly idle zero-swap bytes (`(free + speculative + purgeable) * page_size`),
    /// excluding file-backed `external` executable/dylib pages and anonymous `internal` pages.
    /// Opportunistic auto-expansion (e.g. `--cold-slots 0` auto cold-slot sizing) uses this
    /// pool so active macOS desktop binaries are never evicted into swap.
    pub fn idleZeroSwapBytes(self: Snapshot) u64 {
        const ps: u64 = if (self.page_size > 0) self.page_size else page.APPLE_PAGE_SIZE;
        const idle_pages: u64 = self.free_pages +|
            self.speculative_pages +|
            self.purgeable_pages;
        return idle_pages *| ps;
    }

    pub fn heapDelta(before: Snapshot, after: Snapshot) HeapDelta {
        return .{
            .blocks_in_use = signedDiff(after.heap.blocks_in_use, before.heap.blocks_in_use),
            .size_in_use = signedDiff(after.heap.size_in_use, before.heap.size_in_use),
            .max_size_in_use = signedDiff(after.heap.max_size_in_use, before.heap.max_size_in_use),
            .size_allocated = signedDiff(after.heap.size_allocated, before.heap.size_allocated),
        };
    }

    pub fn swapoutDelta(before: Snapshot, after: Snapshot) u64 {
        return after.swapouts -| before.swapouts;
    }

    pub fn pageoutDelta(before: Snapshot, after: Snapshot) u64 {
        return after.pageouts -| before.pageouts;
    }
};

fn signedDiff(after: u64, before: u64) i64 {
    if (after >= before) {
        const diff = after - before;
        return @intCast(@min(diff, @as(u64, std.math.maxInt(i64))));
    } else {
        const diff = before - after;
        if (diff > @as(u64, std.math.maxInt(i64))) return std.math.minInt(i64);
        return -@as(i64, @intCast(diff));
    }
}

/// Returns `error.SwapOccurred` if the system swapout counter grew between
/// `before` and `after`.
pub fn checkNoSwap(before: Snapshot, after: Snapshot) SwapError!void {
    if (after.swapouts > before.swapouts) return error.SwapOccurred;
}

/// Per-process zero-swap gate (`Spike S9` Tier 1).
/// Falls back fail-closed to host-wide `checkNoSwap` if either snapshot lacks
/// live Mach `TASK_VM_INFO` counters.
///
/// Gates fail-closed on per-process `ledger_swapins_bytes` growth while keeping
/// `compressed_lifetime_bytes` (`TaskVmSnapshot.compressedLifetimeDelta`) and
/// `decompressions` (`TaskVmSnapshot.decompressionsDelta`) as telemetry, since
/// XNU's global `vm_pageout_scan` opportunistically compresses cold unwired
/// anonymous pages from earlier tests inside a long-lived test binary even when
/// `mlock`-wired tensors and host swapouts are untouched.
pub fn checkProcessNoSwap(before: Snapshot, after: Snapshot) SwapError!void {
    if (!before.task_vm.available or !after.task_vm.available) {
        return checkNoSwap(before, after);
    }
    if (after.task_vm.ledger_swapins_bytes > before.task_vm.ledger_swapins_bytes) {
        return error.ProcessSwapped;
    }
}

/// Strict per-process zero-swap and zero-compression gate.
/// Falls back fail-closed to host-wide `checkNoSwap` if either snapshot lacks
/// live Mach `TASK_VM_INFO` counters, and rejects both `ledger_swapins_bytes`
/// growth (`error.ProcessSwapped`) and `compressed_lifetime_bytes` growth
/// (`error.ProcessCompressed`).
pub fn checkProcessNoCompress(before: Snapshot, after: Snapshot) SwapError!void {
    try checkProcessNoSwap(before, after);
    if (!before.task_vm.available or !after.task_vm.available) {
        return;
    }
    if (after.task_vm.compressed_lifetime_bytes > before.task_vm.compressed_lifetime_bytes) {
        return error.ProcessCompressed;
    }
}

/// Dispatches `checkNoSwap` (`.host_strict`) or `checkProcessNoSwap` (`.process_tiered`).
pub fn checkSwap(before: Snapshot, after: Snapshot, policy: SwapPolicy) SwapError!void {
    return switch (policy) {
        .host_strict => checkNoSwap(before, after),
        .process_tiered => checkProcessNoSwap(before, after),
    };
}

/// Returns `true` iff `checkSwap(before, after, policy)` passes with no swap fault.
pub fn swapGatePassed(before: Snapshot, after: Snapshot, policy: SwapPolicy) bool {
    return if (checkSwap(before, after, policy)) true else |_| false;
}

/// Returns per-process wired page growth between `before` and `after` using
/// kernel `proc_pid_rusage(RUSAGE_INFO_V6).ri_wired_size` when available on
/// both snapshots, falling back fail-closed to host-wide `wire_pages` delta
/// when `rusage_available` is false on either snapshot.
pub fn processWiredPageDelta(before: Snapshot, after: Snapshot) u64 {
    if (before.task_vm.rusage_available and after.task_vm.rusage_available) {
        const ps: u64 = if (after.task_vm.page_size_bytes > 0)
            after.task_vm.page_size_bytes
        else if (after.page_size > 0)
            after.page_size
        else
            page.APPLE_PAGE_SIZE;
        return TaskVmSnapshot.wiredBytesDelta(before.task_vm, after.task_vm) / ps;
    }
    return after.wire_pages -| before.wire_pages;
}

/// Computes signed malloc-zone deltas from `before` to `after`.
pub fn heapDelta(before: Snapshot, after: Snapshot) HeapDelta {
    return Snapshot.heapDelta(before, after);
}

/// Returns monotonic uptime in nanoseconds (`CLOCK_UPTIME_RAW`).
pub fn nowNs() Error!u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(std.c.CLOCK.UPTIME_RAW, &ts) != 0) {
        return error.ClockFailed;
    }
    if (ts.sec < 0 or ts.nsec < 0) return error.ClockFailed;
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

test "nowNs returns a positive monotonic nanosecond timestamp" {
    const t0 = try nowNs();
    const t1 = try nowNs();
    try std.testing.expect(t0 > 0);
    try std.testing.expect(t1 >= t0);
}

test "Snapshot.capture reads live Mach VM stats, swap usage and malloc zone statistics" {
    const snap = try Snapshot.capture();
    try std.testing.expect(snap.heap.blocks_in_use > 0);
    try std.testing.expect(snap.heap.size_in_use > 0);
    // Note: macOS xzone malloc reports max_size_in_use as 0, while
    // blocks_in_use, size_in_use and size_allocated are live counters.
    try std.testing.expect(snap.heap.size_allocated >= snap.heap.size_in_use);
    try std.testing.expect(snap.swap_used_bytes <= snap.swap_total_bytes);
}

test "checkNoSwap accepts stable swapouts and rejects any increase" {
    const base = Snapshot{
        .swapouts = 100,
        .pageouts = 50,
        .swap_total_bytes = 4 * 1024 * 1024 * 1024,
        .swap_used_bytes = 0,
        .swap_avail_bytes = 4 * 1024 * 1024 * 1024,
        .heap = .{
            .blocks_in_use = 10,
            .size_in_use = 1024,
            .max_size_in_use = 2048,
            .size_allocated = 4096,
        },
    };
    try checkNoSwap(base, base);

    var increased = base;
    increased.swapouts = 101;
    try std.testing.expectError(error.SwapOccurred, checkNoSwap(base, increased));
    try std.testing.expectEqual(@as(u64, 1), Snapshot.swapoutDelta(base, increased));

    var paged = base;
    paged.pageouts = 53;
    try std.testing.expectEqual(@as(u64, 3), Snapshot.pageoutDelta(base, paged));
}

test "heapDelta computes positive and negative signed deltas and observes live malloc" {
    const a = Snapshot{
        .swapouts = 0,
        .pageouts = 0,
        .swap_total_bytes = 0,
        .swap_used_bytes = 0,
        .swap_avail_bytes = 0,
        .heap = .{
            .blocks_in_use = 20,
            .size_in_use = 4096,
            .max_size_in_use = 8192,
            .size_allocated = 16384,
        },
    };
    const b = Snapshot{
        .swapouts = 0,
        .pageouts = 0,
        .swap_total_bytes = 0,
        .swap_used_bytes = 0,
        .swap_avail_bytes = 0,
        .heap = .{
            .blocks_in_use = 15,
            .size_in_use = 6144,
            .max_size_in_use = 8192,
            .size_allocated = 12288,
        },
    };
    const d = heapDelta(a, b);
    try std.testing.expectEqual(@as(i64, -5), d.blocks_in_use);
    try std.testing.expectEqual(@as(i64, 2048), d.size_in_use);
    try std.testing.expectEqual(@as(i64, 0), d.max_size_in_use);
    try std.testing.expectEqual(@as(i64, -4096), d.size_allocated);

    // Live malloc_zone_statistics must observe a large C heap allocation and
    // its free (sized well above background Metal/GCD thread churn; volatile
    // indirection prevents LLVM malloc/free elision in optimized builds).
    const alloc_size: usize = 4 * 1024 * 1024;
    const min_delta: i64 = 2 * 1024 * 1024;
    const before = try Snapshot.capture();
    var anchor: ?*anyopaque = std.c.malloc(alloc_size);
    const ptr = @as(*volatile ?*anyopaque, &anchor).* orelse return error.OutOfMemory;
    const raw: [*]volatile u8 = @ptrCast(ptr);
    raw[0] = 0x5A;
    raw[alloc_size - 1] = 0xA5;
    const during = try Snapshot.capture();
    std.c.free(@as(*volatile ?*anyopaque, &anchor).* orelse unreachable);
    const after = try Snapshot.capture();

    const growth = heapDelta(before, during);
    try std.testing.expect(growth.size_in_use >= min_delta);

    const shrink = heapDelta(during, after);
    try std.testing.expect(shrink.size_in_use <= -min_delta);
}

test "liveZeroSwapReclaimableBytes sums free+speculative+purgeable+external and excludes inactive/internal" {
    const base = Snapshot{
        .swapouts = 0,
        .pageouts = 0,
        .swap_total_bytes = 0,
        .swap_used_bytes = 0,
        .swap_avail_bytes = 0,
        .heap = .{
            .blocks_in_use = 0,
            .size_in_use = 0,
            .max_size_in_use = 0,
            .size_allocated = 0,
        },
        .page_size = page.APPLE_PAGE_SIZE,
        .free_pages = 100,
        .speculative_pages = 25,
        .purgeable_pages = 40,
        .external_pages = 35,
        .inactive_pages = 50_000,
        .internal_pages = 80_000,
        .compressor_pages = 12_000,
        .wire_pages = 90_000,
        .active_pages = 70_000,
    };

    const expected: u64 = (100 + 25 + 40 + 35) * @as(u64, page.APPLE_PAGE_SIZE);
    try std.testing.expectEqual(expected, base.liveZeroSwapReclaimableBytes());

    // Changing anonymous / non-reclaimable page buckets must not change the zero-swap pool.
    var mutated = base;
    mutated.inactive_pages = 999_999;
    mutated.internal_pages = 999_999;
    mutated.compressor_pages = 999_999;
    mutated.wire_pages = 999_999;
    mutated.active_pages = 999_999;
    try std.testing.expectEqual(expected, mutated.liveZeroSwapReclaimableBytes());

    // Live capture must report 16 KiB kernel page size and a consistent live page breakdown.
    const live = try Snapshot.capture();
    try std.testing.expectEqual(@as(u64, page.APPLE_PAGE_SIZE), live.page_size);
    try std.testing.expect(live.wire_pages > 0);
    try std.testing.expect(live.active_pages > 0);
    try std.testing.expectEqual(
        (live.free_pages + live.speculative_pages + live.purgeable_pages + live.external_pages) * live.page_size,
        live.liveZeroSwapReclaimableBytes(),
    );
}

test "idleZeroSwapBytes excludes external file-backed and internal anonymous pages" {
    const ps = page.APPLE_PAGE_SIZE;
    const snap = Snapshot{
        .swapouts = 0,
        .pageouts = 0,
        .swap_total_bytes = 0,
        .swap_used_bytes = 0,
        .swap_avail_bytes = 0,
        .heap = .{
            .blocks_in_use = 0,
            .size_in_use = 0,
            .max_size_in_use = 0,
            .size_allocated = 0,
        },
        .page_size = ps,
        .free_pages = 100,
        .speculative_pages = 50,
        .purgeable_pages = 25,
        .external_pages = 4096,
        .internal_pages = 8192,
    };
    try std.testing.expectEqual(@as(u64, 175) * ps, snap.idleZeroSwapBytes());
    try std.testing.expectEqual(@as(u64, 175 + 4096) * ps, snap.liveZeroSwapReclaimableBytes());
    try std.testing.expect(snap.idleZeroSwapBytes() < snap.liveZeroSwapReclaimableBytes());

    const live = try Snapshot.capture();
    try std.testing.expect(live.idleZeroSwapBytes() <= live.liveZeroSwapReclaimableBytes());
}

test "Snapshot.capture populates live task_vm_info and proc_pid_rusage counters" {
    try std.testing.expectEqual(@as(c.ami_status, c.AMI_ERR_INVALID_ARGUMENT), c.ami_task_vm_snapshot_capture(null));

    const snap = try Snapshot.capture();
    try std.testing.expect(snap.task_vm.available);
    try std.testing.expect(snap.task_vm.rusage_available);
    try std.testing.expectEqual(@as(u64, page.APPLE_PAGE_SIZE), snap.task_vm.page_size_bytes);
    try std.testing.expect(snap.task_vm.resident_size_bytes > 0);
    try std.testing.expect(snap.task_vm.phys_footprint_bytes > 0);
    try std.testing.expectEqual(
        snap.task_vm.wired_size_bytes / snap.task_vm.page_size_bytes,
        snap.task_vm.wiredPages(),
    );
}

test "defaultBenchPolicy resolves to process_tiered inside zig build test" {
    try std.testing.expectEqual(SwapPolicy.process_tiered, defaultBenchPolicy());
}

test "tiered Spike S9 swap checks distinguish host swapouts from per-process compression and swapins" {
    const base = Snapshot{
        .swapouts = 100,
        .pageouts = 50,
        .swap_total_bytes = 4 * 1024 * 1024 * 1024,
        .swap_used_bytes = 0,
        .swap_avail_bytes = 4 * 1024 * 1024 * 1024,
        .heap = .{
            .blocks_in_use = 10,
            .size_in_use = 1024,
            .max_size_in_use = 2048,
            .size_allocated = 4096,
        },
        .task_vm = .{
            .resident_size_bytes = 64 * 1024 * 1024,
            .phys_footprint_bytes = 32 * 1024 * 1024,
            .compressed_lifetime_bytes = 4 * page.APPLE_PAGE_SIZE,
            .ledger_swapins_bytes = 0,
            .wired_size_bytes = 16 * page.APPLE_PAGE_SIZE,
            .decompressions = 2,
            .page_size_bytes = page.APPLE_PAGE_SIZE,
            .available = true,
            .rusage_available = true,
        },
    };

    // Host swapouts increase (simulating active desktop), while process task_vm deltas stay 0:
    // Tier 2 strict (`checkNoSwap` / `.host_strict`) must still fail with `error.SwapOccurred`,
    // while Tier 1 (`checkProcessNoSwap` / `.process_tiered`) and `checkProcessNoCompress` pass.
    var host_swapped = base;
    host_swapped.swapouts = 105;
    try std.testing.expectError(error.SwapOccurred, checkNoSwap(base, host_swapped));
    try std.testing.expectError(error.SwapOccurred, checkSwap(base, host_swapped, .host_strict));
    try std.testing.expect(!swapGatePassed(base, host_swapped, .host_strict));
    try checkProcessNoSwap(base, host_swapped);
    try checkProcessNoCompress(base, host_swapped);
    try checkSwap(base, host_swapped, .process_tiered);
    try std.testing.expect(swapGatePassed(base, host_swapped, .process_tiered));

    // Background XNU unwired cold-page compression (`compressed_lifetime_bytes` growth with
    // `ledger_swapins_bytes` delta == 0, even alongside host swapouts):
    // Tier 1 `checkProcessNoSwap` / `.process_tiered` PASSES while keeping telemetry deltas intact,
    // whereas explicit strict `checkProcessNoCompress` FAILS with `error.ProcessCompressed`.
    var proc_compressed = host_swapped;
    proc_compressed.task_vm.compressed_lifetime_bytes += page.APPLE_PAGE_SIZE;
    proc_compressed.task_vm.decompressions += 1;
    try checkProcessNoSwap(base, proc_compressed);
    try checkSwap(base, proc_compressed, .process_tiered);
    try std.testing.expect(swapGatePassed(base, proc_compressed, .process_tiered));
    try std.testing.expectError(error.ProcessCompressed, checkProcessNoCompress(base, proc_compressed));
    try std.testing.expectEqual(
        @as(u64, page.APPLE_PAGE_SIZE),
        TaskVmSnapshot.compressedLifetimeDelta(base.task_vm, proc_compressed.task_vm),
    );
    try std.testing.expectEqual(
        @as(u64, 1),
        TaskVmSnapshot.decompressionsDelta(base.task_vm, proc_compressed.task_vm),
    );

    // Process swap-in growth triggers `error.ProcessSwapped` on both Tier 1 `checkProcessNoSwap`
    // and strict `checkProcessNoCompress` (taking precedence over compression if both grew).
    var proc_swapped = proc_compressed;
    proc_swapped.task_vm.ledger_swapins_bytes += 2 * page.APPLE_PAGE_SIZE;
    try std.testing.expectError(error.ProcessSwapped, checkProcessNoSwap(base, proc_swapped));
    try std.testing.expectError(error.ProcessSwapped, checkProcessNoCompress(base, proc_swapped));
    try std.testing.expectError(error.ProcessSwapped, checkSwap(base, proc_swapped, .process_tiered));
    try std.testing.expect(!swapGatePassed(base, proc_swapped, .process_tiered));
    try std.testing.expectEqual(
        @as(u64, 2 * page.APPLE_PAGE_SIZE),
        TaskVmSnapshot.ledgerSwapinsDelta(base.task_vm, proc_swapped.task_vm),
    );
}

test "checkProcessNoSwap and processWiredPageDelta fall back fail-closed when unavailable" {
    const unavailable_base = Snapshot{
        .swapouts = 10,
        .pageouts = 0,
        .swap_total_bytes = 0,
        .swap_used_bytes = 0,
        .swap_avail_bytes = 0,
        .heap = .{
            .blocks_in_use = 0,
            .size_in_use = 0,
            .max_size_in_use = 0,
            .size_allocated = 0,
        },
        .wire_pages = 500,
    };
    try checkProcessNoSwap(unavailable_base, unavailable_base);
    try checkProcessNoCompress(unavailable_base, unavailable_base);
    try std.testing.expect(swapGatePassed(unavailable_base, unavailable_base, .process_tiered));

    var unavailable_swapped = unavailable_base;
    unavailable_swapped.swapouts = 11;
    unavailable_swapped.wire_pages = 525;
    try std.testing.expectError(error.SwapOccurred, checkProcessNoSwap(unavailable_base, unavailable_swapped));
    try std.testing.expectError(error.SwapOccurred, checkProcessNoCompress(unavailable_base, unavailable_swapped));
    try std.testing.expect(!swapGatePassed(unavailable_base, unavailable_swapped, .process_tiered));
    try std.testing.expectEqual(@as(u64, 25), processWiredPageDelta(unavailable_base, unavailable_swapped));

    // When `rusage_available` is true on both snapshots, host `wire_pages` noise is ignored
    // and exact per-process `wired_size_bytes` delta is reported in 16 KiB pages.
    var rusage_before = unavailable_base;
    rusage_before.task_vm = .{
        .wired_size_bytes = 10 * page.APPLE_PAGE_SIZE,
        .page_size_bytes = 0, // exercises 16 KiB fallback
        .available = true,
        .rusage_available = true,
    };
    try std.testing.expectEqual(@as(u64, 10), rusage_before.task_vm.wiredPages());

    var rusage_after = rusage_before;
    rusage_after.wire_pages = 50_000; // simulated unrelated desktop app wiring
    rusage_after.task_vm.wired_size_bytes = 13 * page.APPLE_PAGE_SIZE;
    rusage_after.task_vm.page_size_bytes = page.APPLE_PAGE_SIZE;
    try std.testing.expectEqual(
        @as(u64, 3 * page.APPLE_PAGE_SIZE),
        TaskVmSnapshot.wiredBytesDelta(rusage_before.task_vm, rusage_after.task_vm),
    );
    try std.testing.expectEqual(@as(u64, 3), processWiredPageDelta(rusage_before, rusage_after));
    // Saturating delta never underflows when wired memory shrinks.
    try std.testing.expectEqual(@as(u64, 0), processWiredPageDelta(rusage_after, rusage_before));
}
