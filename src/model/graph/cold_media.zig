//! M9.12 cold-expert media separation runtime support (ADR-0030).
//!
//! Loads and validates a `coldmap-v1` JSON manifest that binds a dense-packed
//! `.cold.amf` sidecar to its source `model.amf`. The sidecar itself is opened
//! through the regular `amf.AmfFile` machinery (header/directory CRCs,
//! geometry); this module adds the *identity binding* checks and the
//! per-tensor cross-checks used when remapping cold expert reads.
//!
//! Fail-closed semantics per ADR-0030: any corruption, schema violation or
//! identity mismatch is a hard load error — never a silent fallback.
const std = @import("std");
const amf = @import("../../format/amf.zig");

pub const ColdmapError = error{
    ColdmapOpenFailed,
    ColdmapTooLarge,
    ColdmapInvalid,
    ColdMediaMismatch,
};

pub const MAX_COLDMAP_BYTES: usize = 64 * 1024 * 1024;

/// Validated identity binding of a `coldmap-v1` manifest.
pub const ColdmapIdentity = struct {
    model_id: []const u8,
    source_file_bytes: u64,
    source_header_crc32: u32,
    tensor_count: u64,
    total_blob_bytes: u64,
    /// Backing storage for the slices above (owned copy of the manifest JSON).
    backing: []u8,

    pub fn deinit(self: *ColdmapIdentity, allocator: std.mem.Allocator) void {
        allocator.free(self.backing);
        self.backing = &.{};
    }
};

/// Derives the coldmap path for a sidecar path, mirroring the Python
/// `split_cold_media` convention: `X.cold.amf` -> `X.coldmap.json`,
/// otherwise `<sidecar>.coldmap.json`. Writes into `buf`; error on overflow.
pub fn deriveColdmapPath(sidecar_path: []const u8, buf: []u8) error{NameTooLong}![]const u8 {
    const suffix = ".cold.amf";
    if (std.mem.endsWith(u8, sidecar_path, suffix)) {
        const stem = sidecar_path.len - suffix.len;
        const need = stem + ".coldmap.json".len;
        if (need > buf.len) return error.NameTooLong;
        @memcpy(buf[0..stem], sidecar_path[0..stem]);
        @memcpy(buf[stem..need], ".coldmap.json");
        return buf[0..need];
    }
    const need = sidecar_path.len + ".coldmap.json".len;
    if (need > buf.len) return error.NameTooLong;
    @memcpy(buf[0..sidecar_path.len], sidecar_path);
    @memcpy(buf[sidecar_path.len..need], ".coldmap.json");
    return buf[0..need];
}

fn jsonString(obj: std.json.ObjectMap, key: []const u8) ColdmapError![]const u8 {
    const v = obj.get(key) orelse return error.ColdmapInvalid;
    return switch (v) {
        .string => |s| s,
        else => error.ColdmapInvalid,
    };
}

fn jsonU64(obj: std.json.ObjectMap, key: []const u8) ColdmapError!u64 {
    const v = obj.get(key) orelse return error.ColdmapInvalid;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else error.ColdmapInvalid,
        else => error.ColdmapInvalid,
    };
}

/// Reads, parses and schema-validates a `coldmap-v1` manifest, then verifies
/// the source-identity binding against the base `model.amf` being loaded:
/// `model_id`, `source_file_bytes` and `source_header_crc32` must all match.
///
/// `expected_model_id` / `expected_file_bytes` / `expected_header_crc32` come
/// from the base file's validated header. Any mismatch is a hard
/// `ColdMediaMismatch` error (fail-closed per ADR-0030).
pub fn loadAndValidate(
    allocator: std.mem.Allocator,
    coldmap_path: []const u8,
    expected_model_id: []const u8,
    expected_file_bytes: u64,
    expected_header_crc32: u32,
) ColdmapError!ColdmapIdentity {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (coldmap_path.len >= path_buf.len) return error.ColdmapOpenFailed;
    @memcpy(path_buf[0..coldmap_path.len], coldmap_path);
    path_buf[coldmap_path.len] = 0;
    const path_z: [:0]const u8 = path_buf[0..coldmap_path.len :0];

    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.ColdmapOpenFailed;
    defer _ = std.c.close(fd);
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.ColdmapOpenFailed;
    if (st.size <= 0 or st.size > MAX_COLDMAP_BYTES) return error.ColdmapTooLarge;
    const size: usize = @intCast(st.size);
    const backing = allocator.alloc(u8, size) catch return error.ColdmapOpenFailed;
    errdefer allocator.free(backing);
    var off: usize = 0;
    while (off < size) {
        const n = std.c.pread(fd, backing.ptr + off, size - off, @intCast(off));
        if (n < 0) {
            if (std.c.errno(n) == .INTR) continue;
            return error.ColdmapOpenFailed;
        }
        if (n == 0) return error.ColdmapOpenFailed;
        off += @intCast(n);
    }

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, backing, .{}) catch return error.ColdmapInvalid;
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.ColdmapInvalid,
    };

    const schema = try jsonString(root, "schema");
    if (!std.mem.eql(u8, schema, "coldmap-v1")) return error.ColdmapInvalid;
    const model_id = try jsonString(root, "model_id");
    const source_file_bytes = try jsonU64(root, "source_file_bytes");
    const source_header_crc32 = try jsonU64(root, "source_header_crc32");
    if (source_header_crc32 > std.math.maxInt(u32)) return error.ColdmapInvalid;
    const tensor_count = try jsonU64(root, "tensor_count");
    const total_blob_bytes = try jsonU64(root, "total_blob_bytes");
    // The entries object must exist and match tensor_count; per-entry offsets
    // are not consumed at runtime (the sidecar's own CRC'd directory is the
    // lookup source), but its presence and cardinality are validated.
    const entries_val = root.get("entries") orelse return error.ColdmapInvalid;
    const entries_obj = switch (entries_val) {
        .object => |o| o,
        else => return error.ColdmapInvalid,
    };
    if (entries_obj.count() != tensor_count) return error.ColdmapInvalid;

    // Identity binding: fail-closed.
    if (!std.mem.eql(u8, model_id, expected_model_id)) return error.ColdMediaMismatch;
    if (source_file_bytes != expected_file_bytes) return error.ColdMediaMismatch;
    if (@as(u32, @intCast(source_header_crc32)) != expected_header_crc32) return error.ColdMediaMismatch;

    // Copy identity strings into owned backing-independent storage is
    // unnecessary: `backing` outlives the parsed JSON, but `parseFromSlice`
    // without `.allocate` references the input buffer — which we keep alive in
    // `backing`. Slice fields below point into `backing`; document the
    // lifetime by construction.
    return .{
        .model_id = model_id,
        .source_file_bytes = source_file_bytes,
        .source_header_crc32 = @intCast(source_header_crc32),
        .tensor_count = tensor_count,
        .total_blob_bytes = total_blob_bytes,
        .backing = backing,
    };
}

/// Per-triple cross-check used at registration time: all three projection
/// blobs of an expert must either be present in the sidecar with blob CRCs
/// matching the base model's directory entries, or all absent.
///
/// Returns `true` when the triple may be remapped to the sidecar.
/// A partial hit or CRC mismatch is a hard error (corrupt or foreign sidecar).
pub fn validateTripleRemap(
    sidecar_parsed: *const amf.Parsed,
    gate_name: []const u8,
    up_name: []const u8,
    down_name: []const u8,
    base_gate_crc: u32,
    base_up_crc: u32,
    base_down_crc: u32,
) ColdmapError!bool {
    const sg = sidecar_parsed.find(gate_name);
    const su = sidecar_parsed.find(up_name);
    const sd = sidecar_parsed.find(down_name);
    const hits: u8 = @as(u8, @intFromBool(sg != null)) + @as(u8, @intFromBool(su != null)) + @as(u8, @intFromBool(sd != null));
    if (hits == 0) return false;
    if (hits != 3) return error.ColdMediaMismatch;
    if (sg.?.blob_crc32 != base_gate_crc) return error.ColdMediaMismatch;
    if (su.?.blob_crc32 != base_up_crc) return error.ColdMediaMismatch;
    if (sd.?.blob_crc32 != base_down_crc) return error.ColdMediaMismatch;
    return true;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "deriveColdmapPath mirrors the Python convention" {
    var buf: [512]u8 = undefined;
    const a = try deriveColdmapPath("/fast/model.cold.amf", &buf);
    try std.testing.expectEqualStrings("/fast/model.coldmap.json", a);
    const b = try deriveColdmapPath("/fast/sidecar.amf", &buf);
    try std.testing.expectEqualStrings("/fast/sidecar.amf.coldmap.json", b);
    var small: [8]u8 = undefined;
    try std.testing.expectError(error.NameTooLong, deriveColdmapPath("/fast/model.cold.amf", &small));
}

test "loadAndValidate accepts a well-formed coldmap" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const manifest =
        \\{"schema":"coldmap-v1","model_id":"m-test","source_file_bytes":12345,
        \\"source_header_crc32":67890,"tensor_count":2,"total_blob_bytes":4096,
        \\"entries":{"a":{"blob_offset":0,"blob_bytes":2048},"b":{"blob_offset":2048,"blob_bytes":2048}}}
    ;
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "m.coldmap.json", .data = manifest });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPathFile(std.testing.io, "m.coldmap.json", &path_buf);
    const path = path_buf[0..path_len];
    var id = try loadAndValidate(allocator, path, "m-test", 12345, 67890);
    defer id.deinit(allocator);
    try std.testing.expectEqual(@as(u64, 2), id.tensor_count);
    try std.testing.expectEqual(@as(u64, 4096), id.total_blob_bytes);
}

test "loadAndValidate rejects identity mismatches fail-closed" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const manifest =
        \\{"schema":"coldmap-v1","model_id":"m-test","source_file_bytes":12345,
        \\"source_header_crc32":67890,"tensor_count":0,"total_blob_bytes":0,"entries":{}}
    ;
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "m.coldmap.json", .data = manifest });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPathFile(std.testing.io, "m.coldmap.json", &path_buf);
    const path = path_buf[0..path_len];
    // wrong model id
    try std.testing.expectError(error.ColdMediaMismatch, loadAndValidate(allocator, path, "other", 12345, 67890));
    // wrong file bytes
    try std.testing.expectError(error.ColdMediaMismatch, loadAndValidate(allocator, path, "m-test", 999, 67890));
    // wrong header crc
    try std.testing.expectError(error.ColdMediaMismatch, loadAndValidate(allocator, path, "m-test", 12345, 111));
}

test "loadAndValidate rejects schema violations" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const bad_cases = [_][]const u8{
        \\{"schema":"coldmap-v2","model_id":"m","source_file_bytes":1,"source_header_crc32":1,"tensor_count":0,"total_blob_bytes":0,"entries":{}},
        \\{"schema":"coldmap-v1","model_id":"m","source_file_bytes":1,"source_header_crc32":1,"tensor_count":1,"total_blob_bytes":0,"entries":{}},
        \\{"schema":"coldmap-v1","model_id":"m","source_file_bytes":1,"source_header_crc32":1,"tensor_count":0,"total_blob_bytes":0},
        \\not-json,
    };
    for (bad_cases, 0..) |bad, i| {
        var name_buf: [32]u8 = undefined;
        const name = std.fmt.bufPrint(&name_buf, "bad{d}.json", .{i}) catch unreachable;
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = name, .data = bad });
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try tmp.dir.realPathFile(std.testing.io, name, &path_buf);
        const path = path_buf[0..path_len];
        try std.testing.expectError(error.ColdmapInvalid, loadAndValidate(allocator, path, "m", 1, 1));
    }
}
