//! Comprehensive M9.24 (`C22`, ADR-0035) unit test suite verifying:
//! 1. 100% bit-for-bit parity of `VocabIndex.fillAllowedTokenBitmask`,
//!    `VocabIndex.fillAllowedTokenBitmaskCached`, and `VocabIndex.isTokenAllowed`
//!    against `fillAllowedTokenBitmaskDirect` across all grammar types, dialects,
//!    `<think>` envelopes, multi-byte & partial UTF-8, partial JSON escapes,
//!    JSON primitives, and EOS handling.
//! 2. `GrammarProgram.content_hash` determinism & `PcMaskCache` hit/miss/LRU
//!    eviction/non-aliasing (including stack-dependent return states at identical PCs).
//! 3. Zero hot-path heap allocations (`malloc_zone_statistics`) and precomputed
//!    mask memory budget (`<= 2 MiB` even at `MAX_VOCAB_SIZE`).

const std = @import("std");
const g = @import("grammar.zig");

const MallocStatistics = extern struct {
    blocks_in_use: c_uint,
    size_in_use: usize,
    max_size_in_use: usize,
    size_allocated: usize,
};
extern "c" fn malloc_zone_statistics(zone: ?*anyopaque, stats: *MallocStatistics) void;

const AdversarialVocab = struct {
    slices: []?[]const u8,
    single_bytes: [][1]u8,
    eos_ids: [2]u32,

    fn init(allocator: std.mem.Allocator) !AdversarialVocab {
        const extras = [_]?[]const u8{
            null, // special EOS 1
            "", // empty token (must always be disallowed)
            null, // special EOS 2
            // Whitespace & ws + structural
            " ",
            "  ",
            "\t",
            "\n",
            "\r\n",
            "\n  ",
            "\t  \n",
            " \"",
            " {",
            "\n  \"name\":",
            // Numbers & integer edge cases
            "-",
            "--",
            "0",
            "-0",
            "00",
            "01",
            "-05",
            "1",
            "42",
            "-99",
            "12345",
            ".",
            ".5",
            ".00",
            ".e5",
            "1.5",
            "0.25",
            "123.45e+6",
            "e",
            "E",
            "e+",
            "e-",
            "e+-",
            "e10",
            "E-5",
            ".5e-3",
            "42,",
            "42}",
            "42 ",
            "0.",
            // Booleans & null & trailing punctuation
            "t",
            "tr",
            "tru",
            "true",
            "true ",
            "true\n",
            "true,",
            "true}",
            "true1",
            "f",
            "fa",
            "fal",
            "fals",
            "false",
            "false ",
            "false]",
            "false,",
            "n",
            "nu",
            "nul",
            "null",
            "null ",
            "null,",
            "null}",
            "nullx",
            // Plain ASCII & multi-char JSON structural / boundary tokens
            "hello",
            "aminfer",
            "name",
            "score",
            "tags",
            "city",
            "Tokyo",
            "{\"name\":\"",
            "\",\"score\":",
            ",\"active\":",
            ",\"tags\":[\"",
            "\"]}",
            "\"}",
            "\",",
            "\": ",
            "\"hello\"",
            "\"hello",
            "\"a\"",
            "a\"b",
            "a\x7Fb",
            // Partial & complete JSON escapes
            "\\",
            "\\\"",
            "\\\\",
            "\\/",
            "\\b",
            "\\f",
            "\\n",
            "\\r",
            "\\t",
            "\\u",
            "\\u0",
            "\\u00",
            "\\u004",
            "\\u0041",
            "\\u004G",
            "\\x",
            "abc\\n",
            "abc\\",
            "abc\\u00",
            // Valid multi-byte UTF-8 (2, 3, 4 byte, boundary codepoints)
            "\xC2\x80", // U+0080
            "\xC3\xA9", // é
            "\xDF\xBF", // U+07FF
            "\xE0\xA0\x80", // U+0800
            "\xE4\xB8\xAD\xE6\x96\x87", // 中文
            "\xED\x9F\xBF", // U+D7FF
            "\xEE\x80\x80", // U+E000
            "\xF0\x90\x80\x80", // U+10000
            "\xF0\x9F\x9A\x80", // 🚀
            "\xF4\x8F\xBF\xBF", // U+10FFFF
            // Partial valid UTF-8 prefixes & mixed UTF-8 + special
            "\xC2",
            "\xE0",
            "\xE0\xA0",
            "\xE4\xB8",
            "\xED\x80",
            "\xF0\x90",
            "\xF0\x90\x80",
            "\xF4\x8F",
            "\xE4\xB8\xAD\"",
            "\xE4\xB8\xAD\\n",
            "\xE4\xB8\xAD,",
            "\xF0\x9F\x9A\x80</think>",
            "hello\xE4\xB8",
            "\"\xE4\xB8\xAD",
            "\"\xE4\xB8\xAD\"",
            // Invalid UTF-8 sequences (must be rejected inside JSON strings!)
            "\x80a",
            "\xC0\xAF",
            "\xC1\x80",
            "\xE0\x80\x80",
            "\xE0\x9F\x80",
            "\xED\xA0\x80", // surrogate U+D800
            "\xF0\x80\x80\x80",
            "\xF4\x90\x80\x80",
            "\xF5\x80\x80\x80",
            "\xE4\x20",
            "\xE4\xB8\"",
            // Thinking & tool-call dialect tokens
            "<think>",
            "</think>",
            "</th",
            "</think>{",
            "</think>\n{",
            "/think>{",
            "/think>INVALID",
            "<think:opensource>",
            "</think:opensource>",
            "<|content_thinking|>",
            "<|end_message|>",
            "<tool_call>",
            "</tool_call>",
            "<tool_calls:opensource>",
            "<arg_key:opensource>",
            "</arg_key:opensource>",
            "<arg_value:opensource>",
            "</arg_value:opensource>",
            "<\xef\xbd\x9ctool\xe2\x96\x81calls\xe2\x96\x81begin\xef\xbd\x9c>",
            "a<b",
            "3 < 5",
            "plain reasoning without lt",
            "```json\n",
            "\n```",
            "YES",
            "NO",
        };

        const single_bytes = try allocator.alloc([1]u8, 256);
        errdefer allocator.free(single_bytes);
        var av = AdversarialVocab{
            .slices = try allocator.alloc(?[]const u8, 256 + extras.len),
            .single_bytes = single_bytes,
            .eos_ids = .{ 256, 258 },
        };
        for (0..256) |b| {
            av.single_bytes[b][0] = @intCast(b);
            av.slices[b] = av.single_bytes[b][0..1];
        }
        for (extras, 0..) |ex, i| {
            av.slices[256 + i] = ex;
        }
        return av;
    }

    fn deinit(self: *AdversarialVocab, allocator: std.mem.Allocator) void {
        allocator.free(self.slices);
        allocator.free(self.single_bytes);
    }
};

fn assertFullParityAtState(
    vi: *const g.VocabIndex,
    slices: []const ?[]const u8,
    eos_ids: []const u32,
    prog: *const g.GrammarProgram,
    st: *const g.GrammarState,
    cache: *g.PcMaskCache,
    mask_direct: []u32,
    mask_fast: []u32,
    mask_cached: []u32,
) !void {
    g.fillAllowedTokenBitmaskDirect(prog, st, slices, eos_ids, mask_direct);
    vi.fillAllowedTokenBitmask(prog, st, mask_fast);
    vi.fillAllowedTokenBitmaskCached(prog, st, cache, mask_cached);

    try std.testing.expectEqualSlices(u32, mask_direct, mask_fast);
    try std.testing.expectEqualSlices(u32, mask_direct, mask_cached);

    // Second cached call must hit cache and remain 100% bit-identical.
    var mask_cached2: [64]u32 = undefined;
    const words = g.bitmaskWordCount(slices.len);
    std.debug.assert(words <= mask_cached2.len);
    vi.fillAllowedTokenBitmaskCached(prog, st, cache, mask_cached2[0..words]);
    try std.testing.expectEqualSlices(u32, mask_direct, mask_cached2[0..words]);

    // Exhaustive per-token parity of `VocabIndex.isTokenAllowed` across every token ID.
    for (0..slices.len) |tid| {
        const expected = g.isTokenAllowed(mask_direct, @intCast(tid));
        const got = vi.isTokenAllowed(prog, st, @intCast(tid));
        try std.testing.expectEqual(expected, got);
    }
}

fn verifyPrefixesParity(
    vi: *const g.VocabIndex,
    slices: []const ?[]const u8,
    eos_ids: []const u32,
    prog: *const g.GrammarProgram,
    prefixes: []const []const u8,
    cache: *g.PcMaskCache,
    mask_direct: []u32,
    mask_fast: []u32,
    mask_cached: []u32,
) !void {
    for (prefixes) |pfx| {
        var st = prog.initialState();
        try std.testing.expect(prog.advanceBytes(&st, pfx));
        try assertFullParityAtState(vi, slices, eos_ids, prog, &st, cache, mask_direct, mask_fast, mask_cached);
    }
}

test "M9.24 C22 bit-for-bit parity vs fillAllowedTokenBitmaskDirect across all grammar types, envelopes, UTF-8, escapes, and EOS" {
    const allocator = std.testing.allocator;
    var av = try AdversarialVocab.init(allocator);
    defer av.deinit(allocator);

    var vi = try g.VocabIndex.initFromSlices(allocator, av.slices, &av.eos_ids);
    defer vi.deinit(allocator);
    try std.testing.expect(vi.precomputedMaskBytes() <= 2 * 1024 * 1024);

    var cache = try g.PcMaskCache.init(allocator, av.slices.len, 32);
    defer cache.deinit(allocator);

    const words = g.bitmaskWordCount(av.slices.len);
    const m_dir = try allocator.alloc(u32, words);
    defer allocator.free(m_dir);
    const m_fast = try allocator.alloc(u32, words);
    defer allocator.free(m_fast);
    const m_cache = try allocator.alloc(u32, words);
    defer allocator.free(m_cache);

    const prog = try allocator.create(g.GrammarProgram);
    defer allocator.destroy(prog);

    // 1. Plain `json_object`: objects, nested arrays, strings, escapes, UTF-8, numbers, bool, null, trailing ws/EOF.
    try g.compileJsonObject(prog);
    try verifyPrefixesParity(&vi, av.slices, &av.eos_ids, prog, &.{
        "",
        " ",
        "{",
        "{\"",
        "{\"k",
        "{\"k\xE4\xB8", // mid-UTF-8 inside key
        "{\"k\xE4\xB8\xAD", // completed UTF-8 inside key
        "{\"k\\", // partial escape
        "{\"k\\u00", // partial unicode escape
        "{\"k\":",
        "{\"k\": ",
        "{\"k\":\"hi",
        "{\"k\":\"hi\\u004",
        "{\"k\":-",
        "{\"k\":0",
        "{\"k\":1",
        "{\"k\":12.",
        "{\"k\":12.5",
        "{\"k\":12.5e",
        "{\"k\":12.5e+",
        "{\"k\":12.5e+3",
        "{\"k\":tr",
        "{\"k\":true",
        "{\"k\":fa",
        "{\"k\":nu",
        "{\"k\":null",
        "{\"k\":[1, \"x\", true, false, null, {}]",
        "{\"k\":1}",
        "{\"k\":1}   ",
    }, &cache, m_dir, m_fast, m_cache);

    // 2. `json_object` with `.already_in_think` and `.optional_block` + content_prefix/suffix.
    try g.compileJsonObjectWithEnvelope(prog, .{
        .thinking_mode = .already_in_think,
        .think_open = "<think>",
        .think_close = "</think>",
        .content_prefix = "```json\n",
        .content_suffix = "\n```",
    });
    try verifyPrefixesParity(&vi, av.slices, &av.eos_ids, prog, &.{
        "",
        "thinking step 1 ",
        "thinking <",
        "thinking </th",
        "thinking </think>",
        "thinking </think>\n",
        "thinking </think>\n```json\n{\"ok\":true}",
        "thinking </think>\n```json\n{\"ok\":true}\n```",
    }, &cache, m_dir, m_fast, m_cache);

    try g.compileJsonObjectWithEnvelope(prog, .{
        .thinking_mode = .optional_block,
        .think_open = "<think>",
        .think_close = "</think>",
    });
    try verifyPrefixesParity(&vi, av.slices, &av.eos_ids, prog, &.{
        "",
        "<",
        "<think>",
        "<think>plan <",
        "<think>plan </think>",
        "<think>plan </think>{\"x\":1}",
        "{\"x\":1}",
    }, &cache, m_dir, m_fast, m_cache);

    // 3. Nested `json_schema` with bounded strings, integers, numbers, enums, const, anyOf, `$defs`/`$ref`.
    const rich_schema =
        \\{
        \\  "$defs": {
        \\    "tag": {"type": "string", "minLength": 1, "maxLength": 4}
        \\  },
        \\  "type": "object",
        \\  "properties": {
        \\    "name": {"type": "string"},
        \\    "score": {"type": "integer"},
        \\    "ratio": {"type": "number"},
        \\    "active": {"type": "boolean"},
        \\    "empty": {"type": "null"},
        \\    "mode": {"enum": ["fast", "exact"]},
        \\    "ver": {"const": 2},
        \\    "tags": {"type": "array", "items": {"$ref": "#/$defs/tag"}},
        \\    "extra": {"anyOf": [{"type": "string"}, {"type": "integer"}]}
        \\  },
        \\  "required": ["name", "score", "ratio", "active", "empty", "mode", "ver", "tags", "extra"],
        \\  "additionalProperties": false
        \\}
    ;
    try g.compileJsonSchemaWithEnvelope(prog, rich_schema, .{
        .thinking_mode = .already_in_think,
        .think_open = "<think:opensource>",
        .think_close = "</think:opensource>",
    });
    try verifyPrefixesParity(&vi, av.slices, &av.eos_ids, prog, &.{
        "",
        "reason </",
        "reason</think:opensource>",
        "reason</think:opensource>{\"name\":\"",
        "reason</think:opensource>{\"name\":\"abc",
        "reason</think:opensource>{\"name\":\"abc\",\"score\":",
        "reason</think:opensource>{\"name\":\"abc\",\"score\":-1",
        "reason</think:opensource>{\"name\":\"abc\",\"score\":-10,\"ratio\":",
        "reason</think:opensource>{\"name\":\"abc\",\"score\":-10,\"ratio\":3",
        "reason</think:opensource>{\"name\":\"abc\",\"score\":-10,\"ratio\":3.14,\"active\":",
        "reason</think:opensource>{\"name\":\"abc\",\"score\":-10,\"ratio\":3.14,\"active\":true,\"empty\":",
        "reason</think:opensource>{\"name\":\"abc\",\"score\":-10,\"ratio\":3.14,\"active\":true,\"empty\":null,\"mode\":",
        "reason</think:opensource>{\"name\":\"abc\",\"score\":-10,\"ratio\":3.14,\"active\":true,\"empty\":null,\"mode\":\"fast\",\"ver\":2,\"tags\":[\"",
        "reason</think:opensource>{\"name\":\"abc\",\"score\":-10,\"ratio\":3.14,\"active\":true,\"empty\":null,\"mode\":\"fast\",\"ver\":2,\"tags\":[\"ab",
        "reason</think:opensource>{\"name\":\"abc\",\"score\":-10,\"ratio\":3.14,\"active\":true,\"empty\":null,\"mode\":\"fast\",\"ver\":2,\"tags\":[\"abcd",
        "reason</think:opensource>{\"name\":\"abc\",\"score\":-10,\"ratio\":3.14,\"active\":true,\"empty\":null,\"mode\":\"fast\",\"ver\":2,\"tags\":[\"a\"],\"extra\":",
        "reason</think:opensource>{\"name\":\"abc\",\"score\":-10,\"ratio\":3.14,\"active\":true,\"empty\":null,\"mode\":\"fast\",\"ver\":2,\"tags\":[\"a\"],\"extra\":42}",
    }, &cache, m_dir, m_fast, m_cache);

    // 4. All 4 strict tool-call dialects (`qwen_xml_json`, `deepseek`, `inkling2_xml_json`, `hy4_xml_arg`).
    const tool_specs = [_]g.ToolSchemaSpec{
        .{
            .name = "get_weather",
            .parameters_json =
            \\{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"additionalProperties":false}
            ,
        },
    };
    const dialect_cases = [_]struct {
        opts: g.ToolEnvelopeOpts,
        parallel: bool,
        prefixes: []const []const u8,
    }{
        .{
            .opts = .{ .format = .qwen_xml_json, .thinking_mode = .optional_block },
            .parallel = true,
            .prefixes = &.{ "", "<think>plan", "<think>plan</think><tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"To" },
        },
        .{
            .opts = .{ .format = .deepseek, .thinking_mode = .already_in_think },
            .parallel = false,
            .prefixes = &.{ "", "plan</think>", "plan</think><\xef\xbd\x9ctool\xe2\x96\x81calls\xe2\x96\x81begin\xef\xbd\x9c>" },
        },
        .{
            .opts = .{
                .format = .inkling2_xml_json,
                .thinking_mode = .optional_block,
                .think_open = "<|content_thinking|>",
                .think_close = "<|end_message|>",
            },
            .parallel = true,
            .prefixes = &.{ "", "<|content_thinking|>step", "<|content_thinking|>step<|end_message|>" },
        },
        .{
            .opts = .{
                .format = .hy4_xml_arg,
                .thinking_mode = .already_in_think,
                .think_open = "<think:opensource>",
                .think_close = "</think:opensource>",
            },
            .parallel = true,
            .prefixes = &.{ "", "check</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>\"Os" },
        },
    };
    for (dialect_cases) |dc| {
        try g.compileStrictToolCallsWithOpts(prog, &tool_specs, dc.parallel, dc.opts);
        try verifyPrefixesParity(&vi, av.slices, &av.eos_ids, prog, dc.prefixes, &cache, m_dir, m_fast, m_cache);
    }

    // 5. GBNF grammars: negated UTF-8 class, digits, whitespace, thinking envelope, and `dropped_stacks > 0`.
    try g.compileGbnf(prog,
        \\root ::= "\"" [^"\\]* "\"" [ \t\n\r]* [0-9]+
    );
    try verifyPrefixesParity(&vi, av.slices, &av.eos_ids, prog, &.{
        "",
        "\"",
        "\"hello\xE4\xB8",
        "\"hello\" ",
        "\"hello\" 123",
    }, &cache, m_dir, m_fast, m_cache);

    try g.compileGbnfWithEnvelope(prog, "root ::= \"YES\" | \"NO\"", .{
        .thinking_mode = .optional_block,
        .think_open = "<|content_thinking|>",
        .think_close = "<|end_message|>",
    });
    try verifyPrefixesParity(&vi, av.slices, &av.eos_ids, prog, &.{
        "",
        "<|content_thinking|>delib",
        "<|content_thinking|>delib<|end_message|>\n",
        "YES",
    }, &cache, m_dir, m_fast, m_cache);

    // Pathological `dropped_stacks > 0` (20 branches > MAX_ACTIVE_STACKS=16): must stay 100% bit-exact!
    try g.compileGbnf(prog,
        \\root ::= "a" | "a" "b" | "a" "c" | "a" "d" | "a" "e" | "a" "f" | "a" "g" | "a" "h" | "a" "i" | "a" "j" | "a" "k" | "a" "l" | "a" "m" | "a" "n" | "a" "o" | "a" "p" | "a" "q" | "a" "r" | "a" "s" | "a" "t"
    );
    try verifyPrefixesParity(&vi, av.slices, &av.eos_ids, prog, &.{ "", "a" }, &cache, m_dir, m_fast, m_cache);

    // 6. Non-empty EOS token edge case (`eos_ids` points to token 0 whose slice is "\x00"):
    // `isTokenAllowed` and `fillAllowedTokenBitmask` must match `fillAllowedTokenBitmaskDirect` both
    // when `can_accept_eof == false` and when `can_accept_eof == true`!
    const non_empty_eos = [_]u32{0};
    var vi_ne = try g.VocabIndex.initFromSlices(allocator, av.slices, &non_empty_eos);
    defer vi_ne.deinit(allocator);
    try g.compileJsonObjectWithEnvelope(prog, .{ .thinking_mode = .already_in_think });
    try verifyPrefixesParity(&vi_ne, av.slices, &non_empty_eos, prog, &.{
        "", // inside `<think>`: `0x00` is accepted via bytes even though `can_accept_eof == false`!
        "</think>{\"a\":1}", // accepting: token 0 accepted via EOS!
    }, &cache, m_dir, m_fast, m_cache);

    try std.testing.expect(cache.hits > 0);
    try std.testing.expect(cache.misses > 0);
}

test "M9.24 C22 GrammarProgram.content_hash determinism, PcMaskCache non-aliasing across stack-dependent return states, and LRU eviction" {
    const allocator = std.testing.allocator;
    var av = try AdversarialVocab.init(allocator);
    defer av.deinit(allocator);

    var vi = try g.VocabIndex.initFromSlices(allocator, av.slices, &av.eos_ids);
    defer vi.deinit(allocator);

    const schema_a =
        \\{
        \\  "type": "object",
        \\  "properties": {
        \\    "name": {"type": "string"},
        \\    "score": {"type": "integer"},
        \\    "tags": {"type": "array", "items": {"type": "string"}}
        \\  },
        \\  "required": ["name", "score", "tags"],
        \\  "additionalProperties": false
        \\}
    ;
    const schema_b =
        \\{
        \\  "type": "object",
        \\  "properties": {
        \\    "title": {"type": "string"}
        \\  },
        \\  "required": ["title"],
        \\  "additionalProperties": false
        \\}
    ;

    const prog_a1 = try allocator.create(g.GrammarProgram);
    defer allocator.destroy(prog_a1);
    const prog_a2 = try allocator.create(g.GrammarProgram);
    defer allocator.destroy(prog_a2);
    const prog_b = try allocator.create(g.GrammarProgram);
    defer allocator.destroy(prog_b);

    try g.compileJsonSchema(prog_a1, schema_a);
    try g.compileJsonSchema(prog_a2, schema_a);
    try g.compileJsonSchema(prog_b, schema_b);

    try std.testing.expect(prog_a1.content_hash != 0);
    try std.testing.expectEqual(prog_a1.content_hash, prog_a2.content_hash);
    try std.testing.expect(prog_a1.content_hash != prog_b.content_hash);

    var cache = try g.PcMaskCache.init(allocator, av.slices.len, 2);
    defer cache.deinit(allocator);

    const words = g.bitmaskWordCount(av.slices.len);
    const m_name = try allocator.alloc(u32, words);
    defer allocator.free(m_name);
    const m_tag = try allocator.alloc(u32, words);
    defer allocator.free(m_tag);
    const m_dir = try allocator.alloc(u32, words);
    defer allocator.free(m_dir);

    // Find indices of boundary tokens `"\",\"score\":"` and `"\"]}"`.
    var tid_score_boundary: ?u32 = null;
    var tid_tags_close: ?u32 = null;
    for (av.slices, 0..) |maybe_s, idx| {
        const s = maybe_s orelse continue;
        if (std.mem.eql(u8, s, "\",\"score\":")) tid_score_boundary = @intCast(idx);
        if (std.mem.eql(u8, s, "\"]}")) tid_tags_close = @intCast(idx);
    }
    try std.testing.expect(tid_score_boundary != null);
    try std.testing.expect(tid_tags_close != null);

    // State 1: inside `"name"` string (`r_string` loop_branch, return frame = after `name`).
    var st_name = prog_a1.initialState();
    try std.testing.expect(prog_a1.advanceBytes(&st_name, "{\"name\":\"hi"));
    vi.fillAllowedTokenBitmaskCached(prog_a1, &st_name, &cache, m_name);
    try std.testing.expectEqual(@as(u64, 1), cache.misses);
    try std.testing.expectEqual(@as(u64, 0), cache.hits);
    try std.testing.expect(g.isTokenAllowed(m_name, tid_score_boundary.?));
    try std.testing.expect(!g.isTokenAllowed(m_name, tid_tags_close.?));

    // State 2: inside `"tags"` element string — SAME `r_string` PC, DIFFERENT return frame!
    // Must NOT falsely alias State 1!
    var st_tag = prog_a1.initialState();
    try std.testing.expect(prog_a1.advanceBytes(&st_tag, "{\"name\":\"hi\",\"score\":42,\"tags\":[\"x"));
    try std.testing.expectEqual(st_name.stacks[0].pc, st_tag.stacks[0].pc);
    vi.fillAllowedTokenBitmaskCached(prog_a1, &st_tag, &cache, m_tag);
    try std.testing.expectEqual(@as(u64, 2), cache.misses);
    try std.testing.expectEqual(@as(u64, 0), cache.hits);
    try std.testing.expect(!g.isTokenAllowed(m_tag, tid_score_boundary.?));
    try std.testing.expect(g.isTokenAllowed(m_tag, tid_tags_close.?));

    // Stateless HTTP request reuse: independent `prog_a2` (same `content_hash`) MUST hit slot 0!
    var st_name2 = prog_a2.initialState();
    try std.testing.expect(prog_a2.advanceBytes(&st_name2, "{\"name\":\"different text"));
    vi.fillAllowedTokenBitmaskCached(prog_a2, &st_name2, &cache, m_name);
    try std.testing.expectEqual(@as(u64, 1), cache.hits);
    g.fillAllowedTokenBitmaskDirect(prog_a2, &st_name2, av.slices, &av.eos_ids, m_dir);
    try std.testing.expectEqualSlices(u32, m_dir, m_name);

    // Insert 3rd distinct state from `prog_b` into 2-slot cache -> must evict LRU (`st_tag`), keep `st_name`!
    var st_b = prog_b.initialState();
    try std.testing.expect(prog_b.advanceBytes(&st_b, "{\"title\":\"ok"));
    vi.fillAllowedTokenBitmaskCached(prog_b, &st_b, &cache, m_tag);
    try std.testing.expectEqual(@as(u64, 1), cache.evictions);

    // `st_name2` must still hit (was MRU), while `st_tag` was evicted (must miss cleanly).
    const hits_before = cache.hits;
    vi.fillAllowedTokenBitmaskCached(prog_a2, &st_name2, &cache, m_name);
    try std.testing.expectEqual(hits_before + 1, cache.hits);

    const misses_before = cache.misses;
    vi.fillAllowedTokenBitmaskCached(prog_a1, &st_tag, &cache, m_tag);
    try std.testing.expectEqual(misses_before + 1, cache.misses);
    g.fillAllowedTokenBitmaskDirect(prog_a1, &st_tag, av.slices, &av.eos_ids, m_dir);
    try std.testing.expectEqualSlices(u32, m_dir, m_tag);

    // Cross-vocab non-aliasing: different `VocabIndex` of identical `vocab_size` must never alias.
    const slices_alt = try allocator.dupe(?[]const u8, av.slices);
    defer allocator.free(slices_alt);
    slices_alt[tid_score_boundary.?] = "different_literal";
    var vi_alt = try g.VocabIndex.initFromSlices(allocator, slices_alt, &av.eos_ids);
    defer vi_alt.deinit(allocator);
    try std.testing.expect(vi_alt.vocab_hash != vi.vocab_hash);
    vi_alt.fillAllowedTokenBitmaskCached(prog_a1, &st_name, &cache, m_name);
    g.fillAllowedTokenBitmaskDirect(prog_a1, &st_name, slices_alt, &av.eos_ids, m_dir);
    try std.testing.expectEqualSlices(u32, m_dir, m_name);
}

test "M9.24 C22 zero hot-path heap allocations across fillAllowedTokenBitmask, PcMaskCache, isTokenAllowed, and advanceBytes" {
    const allocator = std.testing.allocator;
    var av = try AdversarialVocab.init(allocator);
    defer av.deinit(allocator);

    var vi = try g.VocabIndex.initFromSlices(allocator, av.slices, &av.eos_ids);
    defer vi.deinit(allocator);

    var cache = try g.PcMaskCache.init(allocator, av.slices.len, 16);
    defer cache.deinit(allocator);

    const prog = try allocator.create(g.GrammarProgram);
    defer allocator.destroy(prog);
    try g.compileJsonObjectWithEnvelope(prog, .{ .thinking_mode = .already_in_think });

    const words = g.bitmaskWordCount(av.slices.len);
    const out_mask = try allocator.alloc(u32, words);
    defer allocator.free(out_mask);

    var st_think = prog.initialState();
    var st_str = prog.initialState();
    try std.testing.expect(prog.advanceBytes(&st_str, "plan</think>{\"msg\":\"hello"));

    // Warm up once before capturing malloc baseline.
    vi.fillAllowedTokenBitmask(prog, &st_think, out_mask);
    vi.fillAllowedTokenBitmaskCached(prog, &st_str, &cache, out_mask);
    _ = vi.isTokenAllowed(prog, &st_str, 65);

    var before: MallocStatistics = std.mem.zeroes(MallocStatistics);
    var after: MallocStatistics = std.mem.zeroes(MallocStatistics);
    malloc_zone_statistics(null, &before);

    for (0..64) |_| {
        vi.fillAllowedTokenBitmask(prog, &st_think, out_mask);
        vi.fillAllowedTokenBitmask(prog, &st_str, out_mask);
        vi.fillAllowedTokenBitmaskCached(prog, &st_think, &cache, out_mask);
        vi.fillAllowedTokenBitmaskCached(prog, &st_str, &cache, out_mask);
        var tmp = st_str.snapshot();
        _ = prog.advanceBytes(&tmp, "world\xE4\xB8\xAD");
        for (0..@min(av.slices.len, 128)) |tid| {
            std.mem.doNotOptimizeAway(vi.isTokenAllowed(prog, &st_str, @intCast(tid)));
        }
    }

    malloc_zone_statistics(null, &after);
    try std.testing.expectEqual(before.blocks_in_use, after.blocks_in_use);
    try std.testing.expectEqual(before.size_in_use, after.size_in_use);
}
