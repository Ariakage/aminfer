//! macmon-class rootless power / frequency / temperature telemetry
//! (ADR-0030 item 4): a thin zero-allocation Zig layer over the
//! `ami_power_*` C ABI in `src/bridge/apple_bridge.{h,m}`.
//!
//! Channels (all rootless, verified on macOS 27.2 / M4 T8132):
//! - Per-rail power (watts) from synthesized AppleCLPC hidden energy
//!   counters (CPU / GPU / ANE / DRAM / DCS / package, nJ units; AVE / ISP
//!   media engines in mJ on the M6 family) — the classic "Energy Model"
//!   channels are frozen at zero without a private entitlement on macOS 27
//!   and are never used.
//! - Per-cluster CPU power (E/P) from PMP power-bin histograms
//!   (residency-weighted mean, lowest idle bin counted as zero, matching
//!   macmon's `histogram_watts`).
//! - CPU E/P-cluster and GPU operating frequencies from IOReport
//!   performance-state residencies weighted over the pmgr
//!   `voltage-states*` DVFS tables (direct ascending index mapping,
//!   empirically validated under saturating load: P19/V19P0 dominates on
//!   P-cores, P15 on the GPU).
//! - Temperatures from IOHID temperature sensors: `pACC/eACC/GPU MTR` names
//!   on M1-M3, `PMU* tdie*` SoC-die sensors on M4+. AppleSMC struct calls
//!   are rejected rootless on macOS 27 and GPU Stats temperature channels
//!   read zero — both documented as unavailable.
//!
//! Availability contract: zero watts with `available == 0` means the
//! counter does not exist on this chip/OS; a rail that IS readable but idle
//! reports a small honest value with `available == 1`. Sampling is driven
//! by the caller (monitor thread or CLI); `sample()` itself never blocks
//! and performs zero heap allocation on the Zig side.

const std = @import("std");
const c = @import("apple_bridge");

pub const Error = error{
    InvalidArgument,
    Unsupported,
    TelemetryFailed,
    OutOfMemory,
};

pub const RAIL_COUNT: usize = c.AMI_POWER_RAIL_COUNT;

pub const Rail = enum(usize) {
    cpu = c.AMI_POWER_RAIL_CPU,
    gpu = c.AMI_POWER_RAIL_GPU,
    ane = c.AMI_POWER_RAIL_ANE,
    dram = c.AMI_POWER_RAIL_DRAM,
    dcs = c.AMI_POWER_RAIL_DCS,
    package = c.AMI_POWER_RAIL_PACKAGE,
    cpu_e = c.AMI_POWER_RAIL_CPU_E,
    cpu_p = c.AMI_POWER_RAIL_CPU_P,
    ave = c.AMI_POWER_RAIL_AVE,
    isp = c.AMI_POWER_RAIL_ISP,

    pub fn label(self: Rail) []const u8 {
        return switch (self) {
            .cpu => "cpu",
            .gpu => "gpu",
            .ane => "ane",
            .dram => "dram",
            .dcs => "dcs",
            .package => "package",
            .cpu_e => "cpu_e",
            .cpu_p => "cpu_p",
            .ave => "ave",
            .isp => "isp",
        };
    }
};

pub const SensorReading = struct {
    name: [32]u8 = @splat(0),
    celsius: f64 = 0.0,

    pub fn nameSlice(self: *const SensorReading) []const u8 {
        const len = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..len];
    }
};

pub const Snapshot = struct {
    window_ns: u64 = 0,
    rail_watts: [RAIL_COUNT]f64 = @splat(0.0),
    rail_available: [RAIL_COUNT]bool = @splat(false),

    ecpu_freq_mhz: f64 = 0.0,
    pcpu_freq_mhz: f64 = 0.0,
    gpu_freq_mhz: f64 = 0.0,
    ecpu_active_ratio: f64 = 0.0,
    pcpu_active_ratio: f64 = 0.0,
    gpu_active_ratio: f64 = 0.0,
    ecpu_freq_available: bool = false,
    pcpu_freq_available: bool = false,
    gpu_freq_available: bool = false,

    cpu_temp_c: f64 = 0.0,
    gpu_temp_c: f64 = 0.0,
    soc_temp_max_c: f64 = 0.0,
    cpu_temp_available: bool = false,
    gpu_temp_available: bool = false,
    sensor_count: u32 = 0,
    sensors: [c.AMI_POWER_MAX_SENSORS]SensorReading = @splat(.{}),
    sensors_valid: u32 = 0,

    /// True when at least one power rail is readable in this snapshot.
    pub fn anyPower(self: *const Snapshot) bool {
        for (self.rail_available) |a| {
            if (a) return true;
        }
        return false;
    }

    /// Sum of the CLPC core rails that are readable (cpu+gpu+ane+dram+dcs);
    /// the package rail is intentionally NOT included (it already contains
    /// them physically). Zero when no CLPC rail is readable.
    pub fn clpcRailSumWatts(self: *const Snapshot) f64 {
        var sum: f64 = 0.0;
        inline for (.{ Rail.cpu, Rail.gpu, Rail.ane, Rail.dram, Rail.dcs }) |rail| {
            const idx = @backingInt(rail);
            if (self.rail_available[idx]) sum += self.rail_watts[idx];
        }
        return sum;
    }

    /// Writes a single-line JSON object into `buf` with zero heap allocation.
    /// Returns the written slice. Unavailable fields serialize as JSON null.
    pub fn writeJson(self: *const Snapshot, buf: []u8) []const u8 {
        var fbs = std.Io.Writer.fixed(buf);
        const w = &fbs;
        w.writeAll("{\"window_ns\":") catch return buf[0..0];
        w.print("{d}", .{self.window_ns}) catch return buf[0..0];
        w.writeAll(",\"power_w\":{") catch return buf[0..0];
        inline for (0..RAIL_COUNT) |i| {
            if (i > 0) w.writeByte(',') catch return buf[0..0];
            const rail: Rail = @fromBackingInt(@intCast(i));
            w.print("\"{s}\":", .{rail.label()}) catch return buf[0..0];
            if (self.rail_available[i]) {
                w.print("{d:.3}", .{self.rail_watts[i]}) catch return buf[0..0];
            } else {
                w.writeAll("null") catch return buf[0..0];
            }
        }
        w.writeAll("},\"freq_mhz\":{") catch return buf[0..0];
        writeNullableF64(w, "ecpu", self.ecpu_freq_mhz, self.ecpu_freq_available, true);
        writeNullableF64(w, "pcpu", self.pcpu_freq_mhz, self.pcpu_freq_available, false);
        writeNullableF64(w, "gpu", self.gpu_freq_mhz, self.gpu_freq_available, false);
        w.writeAll("},\"active_ratio\":{") catch return buf[0..0];
        writeNullableF64(w, "ecpu", self.ecpu_active_ratio, self.ecpu_freq_available, true);
        writeNullableF64(w, "pcpu", self.pcpu_active_ratio, self.pcpu_freq_available, false);
        writeNullableF64(w, "gpu", self.gpu_active_ratio, self.gpu_freq_available, false);
        w.writeAll("},\"temp_c\":{") catch return buf[0..0];
        writeNullableF64(w, "cpu", self.cpu_temp_c, self.cpu_temp_available, true);
        writeNullableF64(w, "gpu", self.gpu_temp_c, self.gpu_temp_available, false);
        writeNullableF64(w, "soc_max", self.soc_temp_max_c, self.sensor_count > 0, false);
        w.writeAll("}}") catch return buf[0..0];
        return w.buffered();
    }

    fn writeNullableF64(w: *std.Io.Writer, key: []const u8, value: f64, available: bool, first: bool) void {
        if (!first) w.writeByte(',') catch return;
        w.print("\"{s}\":", .{key}) catch return;
        if (available) {
            w.print("{d:.2}", .{value}) catch return;
        } else {
            w.writeAll("null") catch return;
        }
    }
};

fn checkStatus(st: c.ami_status) Error!void {
    return switch (st) {
        c.AMI_OK => {},
        c.AMI_ERR_INVALID_ARGUMENT => error.InvalidArgument,
        c.AMI_ERR_UNSUPPORTED => error.Unsupported,
        c.AMI_ERR_OUT_OF_MEMORY => error.OutOfMemory,
        else => error.TelemetryFailed,
    };
}

/// Owning wrapper over `ami_power`. Single-threaded by contract: drive it
/// from one monitor thread or the CLI loop.
pub const PowerMonitor = struct {
    handle: *c.ami_power,

    pub fn init() Error!PowerMonitor {
        var handle: ?*c.ami_power = null;
        try checkStatus(c.ami_power_create(&handle));
        const h = handle orelse return error.TelemetryFailed;
        return .{ .handle = h };
    }

    pub fn deinit(self: *PowerMonitor) void {
        c.ami_power_destroy(self.handle);
        self.* = undefined;
    }

    /// Non-blocking sample. The first call after `init` primes the energy
    /// baseline and reports a zero-length window; watts become meaningful
    /// from the second call onward. `out` is fully overwritten every call.
    pub fn sample(self: *PowerMonitor, out: *Snapshot) Error!void {
        var raw: c.ami_power_snapshot = std.mem.zeroes(c.ami_power_snapshot);
        try checkStatus(c.ami_power_sample(self.handle, &raw));
        out.* = .{};
        out.window_ns = raw.window_ns;
        for (0..RAIL_COUNT) |i| {
            out.rail_watts[i] = raw.rail_watts[i];
            out.rail_available[i] = raw.rail_available[i] != 0;
        }
        out.ecpu_freq_mhz = raw.ecpu_freq_mhz;
        out.pcpu_freq_mhz = raw.pcpu_freq_mhz;
        out.gpu_freq_mhz = raw.gpu_freq_mhz;
        out.ecpu_active_ratio = raw.ecpu_active_ratio;
        out.pcpu_active_ratio = raw.pcpu_active_ratio;
        out.gpu_active_ratio = raw.gpu_active_ratio;
        out.ecpu_freq_available = (raw.freq_available & 1) != 0;
        out.pcpu_freq_available = (raw.freq_available & 2) != 0;
        out.gpu_freq_available = (raw.freq_available & 4) != 0;
        out.cpu_temp_c = raw.cpu_temp_c;
        out.gpu_temp_c = raw.gpu_temp_c;
        out.soc_temp_max_c = raw.soc_temp_max_c;
        out.cpu_temp_available = (raw.temp_available & 1) != 0;
        out.gpu_temp_available = (raw.temp_available & 2) != 0;
        out.sensor_count = raw.sensor_count;
        out.sensors_valid = raw.sensors_valid;
        const take = @min(raw.sensors_valid, c.AMI_POWER_MAX_SENSORS);
        for (0..take) |i| {
            out.sensors[i].name = raw.sensors[i].name;
            out.sensors[i].celsius = raw.sensors[i].celsius;
        }
    }
};

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "live rootless M4 power/frequency/temperature sampler produces honest availability flags" {
    var monitor = PowerMonitor.init() catch |err| switch (err) {
        // On macOS 26 / unknown chips the entire surface may legitimately be
        // absent; the ABI contract is that init itself reports Unsupported.
        error.Unsupported => return,
        else => return err,
    };
    defer monitor.deinit();

    var primed: Snapshot = .{};
    try monitor.sample(&primed);

    const req: std.c.timespec = .{ .sec = 1, .nsec = 20 * std.time.ns_per_ms };
    _ = std.c.nanosleep(&req, null);

    var snap: Snapshot = .{};
    try monitor.sample(&snap);

    try std.testing.expect(snap.window_ns > 0);
    try std.testing.expect(snap.anyPower());

    // CLPC rails on macOS 27: package/cpu/dram/dcs must read positive-or-zero
    // honest values; when readable, the package rail dominates the cpu rail.
    const pkg_idx = @backingInt(Rail.package);
    const cpu_idx = @backingInt(Rail.cpu);
    if (snap.rail_available[pkg_idx] and snap.rail_available[cpu_idx]) {
        try std.testing.expect(snap.rail_watts[pkg_idx] >= 0.0);
        try std.testing.expect(snap.rail_watts[cpu_idx] >= 0.0);
        try std.testing.expect(snap.rail_watts[pkg_idx] + 1e-9 >= snap.rail_watts[cpu_idx]);
        // Sanity magnitudes for an Apple laptop/desktop SoC: never kilowatts.
        try std.testing.expect(snap.rail_watts[pkg_idx] < 1000.0);
    }

    // Frequencies: when available, within plausible Apple Silicon bounds.
    if (snap.pcpu_freq_available) {
        try std.testing.expect(snap.pcpu_freq_mhz >= 0.0);
        try std.testing.expect(snap.pcpu_freq_mhz <= 6000.0);
        try std.testing.expect(snap.pcpu_active_ratio >= 0.0 and snap.pcpu_active_ratio <= 1.0);
    }
    if (snap.gpu_freq_available) {
        try std.testing.expect(snap.gpu_freq_mhz <= 3000.0);
    }

    // Temperatures: when available, inside the physical operating envelope.
    if (snap.cpu_temp_available) {
        try std.testing.expect(snap.cpu_temp_c > 5.0 and snap.cpu_temp_c < 130.0);
    }
    if (snap.sensor_count > 0) {
        try std.testing.expect(snap.soc_temp_max_c > 5.0 and snap.soc_temp_max_c < 130.0);
    }

    // JSON surface: valid single-line object with power/freq/temp keys and
    // explicit nulls for unavailable channels — never silent zeros.
    var buf: [2048]u8 = undefined;
    const json = snap.writeJson(&buf);
    try std.testing.expect(json.len > 100);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"power_w\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"freq_mhz\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"temp_c\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"package\"") != null);
}

test "snapshot json writer marks unavailable channels null and never emits silent zeros" {
    var snap: Snapshot = .{};
    snap.window_ns = 1_000_000_000;
    snap.rail_available[@backingInt(Rail.cpu)] = true;
    snap.rail_watts[@backingInt(Rail.cpu)] = 2.5;
    snap.pcpu_freq_available = true;
    snap.pcpu_freq_mhz = 4400.0;

    var buf: [2048]u8 = undefined;
    const json = snap.writeJson(&buf);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"cpu\":2.500") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"gpu\":null") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"ane\":null") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"pcpu\":4400.00") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"ecpu\":null") != null);
}

test "clpc rail sum only counts readable core rails" {
    var snap: Snapshot = .{};
    snap.rail_available[@backingInt(Rail.cpu)] = true;
    snap.rail_watts[@backingInt(Rail.cpu)] = 1.5;
    snap.rail_available[@backingInt(Rail.gpu)] = true;
    snap.rail_watts[@backingInt(Rail.gpu)] = 0.5;
    // ane/dram/dcs stay unavailable -> excluded rather than zero-counted noise
    snap.rail_available[@backingInt(Rail.package)] = true;
    snap.rail_watts[@backingInt(Rail.package)] = 99.0;
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), snap.clpcRailSumWatts(), 1e-9);
}
