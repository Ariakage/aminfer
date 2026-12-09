//! Preallocated grammar, JSON Schema (`strict: true`), tool-call, and GBNF
//! token-bitmask engine (capability C22, Milestone M7.5, ADR-0022).
//!
//! Compiles `json_object`, `json_schema` (objects with required/optional keys,
//! strings with escapes and valid UTF-8, numbers, integers, booleans, null,
//! arrays, enums, const, anyOf/oneOf, `$defs`/`$ref`, nested schemas, and strict
//! OpenAI/Anthropic tool-call envelopes), and GBNF grammars at request admission
//! into a preallocated pushdown state machine (`GrammarProgram`) and evaluates
//! `u32` allowed-token bitmasks (`vocab_size` up to `262,144`) on P-cores with:
//! - zero per-token dynamic heap allocation;
//! - O(1) `GrammarState` value snapshot/restore for `G5`/`D9` speculative trees;
//! - strict zero-overhead bypass when `grammar == null`.

const std = @import("std");

/// Maximum supported vocabulary size (`262,144` >= Qwen3.8 `248,077`).
pub const MAX_VOCAB_SIZE: usize = 262_144;
/// Number of `u32` words needed for `MAX_VOCAB_SIZE` (`8,192` words = `32 KiB`).
pub const MAX_BITMASK_WORDS: usize = MAX_VOCAB_SIZE / 32;

pub const MAX_RULES: usize = 256;
pub const MAX_INSTS: usize = 4096;
pub const MAX_CHARSETS: usize = 160;
pub const MAX_STACK_DEPTH: usize = 40;
pub const MAX_ACTIVE_STACKS: usize = 16;
pub const MAX_SCHEMA_DEPTH: usize = 32;
pub const MAX_OBJECT_PROPS: usize = 48;
pub const MAX_DEFS: usize = 48;
pub const MAX_GBNF_RULE_NAME: usize = 64;
pub const MAX_EOS_TOKENS: usize = 16;

const ACCEPT_PC: u16 = std.math.maxInt(u16);
const INVALID_RULE: u16 = std.math.maxInt(u16);

pub const CompileError = error{
    EmptyGrammar,
    InvalidSyntax,
    InvalidJsonSchema,
    UnsupportedSchemaKeyword,
    UnknownRuleReference,
    UnknownSchemaRef,
    ProgramCapacityExceeded,
    CharsetCapacityExceeded,
    RuleCapacityExceeded,
    NestingDepthExceeded,
    TooManyProperties,
};

pub const VocabError = error{
    EmptyVocab,
    VocabTooLarge,
    OutOfMemory,
};

/// 256-bit byte-set (`[4]u64` = 32 bytes) testing byte membership in O(1).
pub const ByteSet = struct {
    words: [4]u64 = .{ 0, 0, 0, 0 },

    pub const empty: ByteSet = .{ .words = .{ 0, 0, 0, 0 } };
    pub const all: ByteSet = .{ .words = .{
        std.math.maxInt(u64),
        std.math.maxInt(u64),
        std.math.maxInt(u64),
        std.math.maxInt(u64),
    } };

    pub inline fn insert(self: *ByteSet, b: u8) void {
        self.words[b >> 6] |= (@as(u64, 1) << @intCast(b & 63));
    }

    pub inline fn remove(self: *ByteSet, b: u8) void {
        self.words[b >> 6] &= ~(@as(u64, 1) << @intCast(b & 63));
    }

    pub inline fn insertRange(self: *ByteSet, lo: u8, hi: u8) void {
        if (lo > hi) return;
        var b: u16 = lo;
        while (b <= hi) : (b += 1) {
            self.insert(@intCast(b));
        }
    }

    pub inline fn contains(self: ByteSet, b: u8) bool {
        return ((self.words[b >> 6] >> @intCast(b & 63)) & 1) != 0;
    }

    pub inline fn unionWith(self: *ByteSet, other: ByteSet) void {
        self.words[0] |= other.words[0];
        self.words[1] |= other.words[1];
        self.words[2] |= other.words[2];
        self.words[3] |= other.words[3];
    }

    pub inline fn invert(self: *ByteSet) void {
        self.words[0] = ~self.words[0];
        self.words[1] = ~self.words[1];
        self.words[2] = ~self.words[2];
        self.words[3] = ~self.words[3];
    }

    pub inline fn isEmpty(self: ByteSet) bool {
        return (self.words[0] | self.words[1] | self.words[2] | self.words[3]) == 0;
    }

    pub inline fn eql(a: ByteSet, b: ByteSet) bool {
        return a.words[0] == b.words[0] and
            a.words[1] == b.words[1] and
            a.words[2] == b.words[2] and
            a.words[3] == b.words[3];
    }

    pub inline fn isSupersetOf(self: ByteSet, other: ByteSet) bool {
        return (self.words[0] & other.words[0]) == other.words[0] and
            (self.words[1] & other.words[1]) == other.words[1] and
            (self.words[2] & other.words[2]) == other.words[2] and
            (self.words[3] & other.words[3]) == other.words[3];
    }
};

pub inline fn isPlainAsciiStringByte(b: u8) bool {
    return b >= 0x20 and b <= 0x7E and b != '"' and b != '\\';
}

pub inline fn isJsonWsByte(b: u8) bool {
    return b == ' ' or b == '\t' or b == '\n' or b == '\r';
}

pub inline fn isAsciiDigitByte(b: u8) bool {
    return b >= '0' and b <= '9';
}

const PLAIN_ASCII_STRING_SET: ByteSet = blk: {
    var s = ByteSet.empty;
    var b: u8 = 0x20;
    while (b <= 0x7E) : (b += 1) {
        if (b != '"' and b != '\\') s.insert(b);
    }
    break :blk s;
};

const JSON_ASCII_STRING_SET: ByteSet = blk: {
    var s = PLAIN_ASCII_STRING_SET;
    s.insert(0x7F);
    break :blk s;
};

const JSON_WS_SET: ByteSet = blk: {
    var s = ByteSet.empty;
    s.insert(' ');
    s.insert('\t');
    s.insert('\n');
    s.insert('\r');
    break :blk s;
};

const ASCII_DIGIT_SET: ByteSet = blk: {
    var s = ByteSet.empty;
    s.insertRange('0', '9');
    break :blk s;
};

const NO_LT_SET: ByteSet = blk: {
    var s = ByteSet.all;
    s.remove('<');
    break :blk s;
};

// Instruction & `GrammarState` fast-path flags (bits 0..8 align 1:1 with
// `TrieNode.root_mask_flags`; bits 0..4 align 1:1 with `TrieNode.desc_loop_flags`).
const INST_LOOP_PLAIN_ASCII: u16 = 1 << 0;
const INST_LOOP_UTF8_JSON_STR: u16 = 1 << 1;
const INST_LOOP_NO_LT: u16 = 1 << 2;
const INST_LOOP_WS: u16 = 1 << 3;
const INST_LOOP_DIGIT: u16 = 1 << 4;
const INST_JSON_INT_START: u16 = 1 << 5;
const INST_JSON_NUM_CONT: u16 = 1 << 6;
const INST_JSON_BOOL_START: u16 = 1 << 7;
const INST_JSON_NULL_START: u16 = 1 << 8;
const INST_CAND_UTF8_JSON_STR: u16 = 1 << 15;

const ROOT_MASK_ALL_FLAGS: u16 = 0x01FF;
const DESC_LOOP_ALL_FLAGS: u8 = 0x1F;
const PRECOMP_MASK_COUNT: usize = 9;

/// Exact 8-state UTF-8 DFA mirroring `emitJsonStringChar` (RFC 8259 `[0x20..0x7F] \ {'"', '\\'}`
/// plus strict valid 2/3/4-byte UTF-8 sequences). Returns `null` on rejection.
inline fn utf8JsonStep(state: u3, b: u8) ?u3 {
    return switch (state) {
        0 => if (b >= 0x20 and b <= 0x7F and b != '"' and b != '\\')
            0
        else if (b >= 0xC2 and b <= 0xDF)
            1
        else if (b == 0xE0)
            4
        else if ((b >= 0xE1 and b <= 0xEC) or (b >= 0xEE and b <= 0xEF))
            2
        else if (b == 0xED)
            5
        else if (b == 0xF0)
            6
        else if (b >= 0xF1 and b <= 0xF3)
            3
        else if (b == 0xF4)
            7
        else
            null,
        1 => if (b >= 0x80 and b <= 0xBF) 0 else null,
        2 => if (b >= 0x80 and b <= 0xBF) 1 else null,
        3 => if (b >= 0x80 and b <= 0xBF) 2 else null,
        4 => if (b >= 0xA0 and b <= 0xBF) 1 else null,
        5 => if (b >= 0x80 and b <= 0x9F) 1 else null,
        6 => if (b >= 0x90 and b <= 0xBF) 2 else null,
        7 => if (b >= 0x80 and b <= 0x8F) 2 else null,
    };
}

fn isJsonStringSafeUtf8(raw: []const u8) bool {
    if (raw.len == 0) return false;
    var st: u3 = 0;
    for (raw) |b| {
        st = utf8JsonStep(st, b) orelse return false;
    }
    return true;
}

fn isWsSlice(raw: []const u8) bool {
    for (raw) |b| {
        if (!isJsonWsByte(b)) return false;
    }
    return true;
}

fn isIntStartToken(raw: []const u8) bool {
    if (raw.len == 0) return false;
    var i: usize = 0;
    if (raw[0] == '-') {
        i = 1;
        if (raw.len == 1) return true;
    }
    if (raw[i] == '0') return (i + 1) == raw.len;
    if (raw[i] < '1' or raw[i] > '9') return false;
    i += 1;
    while (i < raw.len) : (i += 1) {
        if (!isAsciiDigitByte(raw[i])) return false;
    }
    return true;
}

fn isNumContToken(raw: []const u8) bool {
    if (raw.len == 0) return false;
    var st: u8 = 0;
    for (raw) |b| {
        switch (st) {
            0 => {
                if (isAsciiDigitByte(b)) {
                    st = 0;
                } else if (b == '.') {
                    st = 1;
                } else if (b == 'e' or b == 'E') {
                    st = 3;
                } else return false;
            },
            1 => {
                if (isAsciiDigitByte(b)) {
                    st = 2;
                } else return false;
            },
            2 => {
                if (isAsciiDigitByte(b)) {
                    st = 2;
                } else if (b == 'e' or b == 'E') {
                    st = 3;
                } else return false;
            },
            3 => {
                if (b == '+' or b == '-') {
                    st = 4;
                } else if (isAsciiDigitByte(b)) {
                    st = 5;
                } else return false;
            },
            4, 5 => {
                if (isAsciiDigitByte(b)) {
                    st = 5;
                } else return false;
            },
            else => return false,
        }
    }
    return true;
}

fn isBoolPrefixToken(raw: []const u8) bool {
    if (raw.len == 0) return false;
    if (raw[0] == 't') {
        if (raw.len <= 4) return std.mem.startsWith(u8, "true", raw);
        return std.mem.startsWith(u8, raw, "true") and isWsSlice(raw[4..]);
    }
    if (raw[0] == 'f') {
        if (raw.len <= 5) return std.mem.startsWith(u8, "false", raw);
        return std.mem.startsWith(u8, raw, "false") and isWsSlice(raw[5..]);
    }
    return false;
}

fn isNullPrefixToken(raw: []const u8) bool {
    if (raw.len == 0 or raw[0] != 'n') return false;
    if (raw.len <= 4) return std.mem.startsWith(u8, "null", raw);
    return std.mem.startsWith(u8, raw, "null") and isWsSlice(raw[4..]);
}

fn classifyTokenRootFlags(raw: []const u8) u16 {
    if (raw.len == 0) return 0;
    var flags: u16 = 0;

    var all_plain = true;
    var all_ws = true;
    var all_digit = true;
    var no_lt = true;
    for (raw) |b| {
        if (!isPlainAsciiStringByte(b)) all_plain = false;
        if (!isJsonWsByte(b)) all_ws = false;
        if (!isAsciiDigitByte(b)) all_digit = false;
        if (b == '<') no_lt = false;
    }
    if (all_plain) {
        flags |= INST_LOOP_PLAIN_ASCII | INST_LOOP_UTF8_JSON_STR;
    } else if (isJsonStringSafeUtf8(raw)) {
        flags |= INST_LOOP_UTF8_JSON_STR;
    }
    if (no_lt) flags |= INST_LOOP_NO_LT;
    if (all_ws) flags |= INST_LOOP_WS;
    if (all_digit) {
        flags |= INST_LOOP_DIGIT | INST_JSON_NUM_CONT;
        if (raw[0] != '0' or raw.len == 1) flags |= INST_JSON_INT_START;
    } else {
        if (isIntStartToken(raw)) flags |= INST_JSON_INT_START;
        if (isNumContToken(raw)) flags |= INST_JSON_NUM_CONT;
    }
    if (isBoolPrefixToken(raw)) flags |= INST_JSON_BOOL_START;
    if (isNullPrefixToken(raw)) flags |= INST_JSON_NULL_START;
    return flags;
}

// ---------------------------------------------------------------------------
// Bitmask utilities (`u32` words up to `MAX_VOCAB_SIZE = 262,144`)
// ---------------------------------------------------------------------------

pub inline fn bitmaskWordCount(vocab_size: usize) usize {
    return (vocab_size + 31) / 32;
}

pub inline fn isTokenAllowed(mask: []const u32, token_id: u32) bool {
    const word_idx: usize = @as(usize, token_id) >> 5;
    if (word_idx >= mask.len) return false;
    const bit: u5 = @intCast(token_id & 31);
    return ((mask[word_idx] >> bit) & 1) != 0;
}

const bitmaskIsTokenAllowed = isTokenAllowed;

pub inline fn setTokenAllowed(mask: []u32, token_id: u32) void {
    const word_idx: usize = @as(usize, token_id) >> 5;
    if (word_idx < mask.len) {
        const bit: u5 = @intCast(token_id & 31);
        mask[word_idx] |= (@as(u32, 1) << bit);
    }
}

pub inline fn clearTokenAllowed(mask: []u32, token_id: u32) void {
    const word_idx: usize = @as(usize, token_id) >> 5;
    if (word_idx < mask.len) {
        const bit: u5 = @intCast(token_id & 31);
        mask[word_idx] &= ~(@as(u32, 1) << bit);
    }
}

pub fn clearBitmask(mask: []u32, vocab_size: usize) void {
    const words = @min(mask.len, bitmaskWordCount(vocab_size));
    @memset(mask[0..words], 0);
}

pub fn allowAllTokens(mask: []u32, vocab_size: usize) void {
    @memset(mask, 0);
    if (mask.len == 0 or vocab_size == 0) return;
    const max_mask_bits = std.math.mul(usize, mask.len, 32) catch std.math.maxInt(usize);
    const eff_vocab = @min(vocab_size, max_mask_bits);
    const words = bitmaskWordCount(eff_vocab);
    if (words == 0) return;
    @memset(mask[0..words], std.math.maxInt(u32));
    const rem: u5 = @intCast(eff_vocab & 31);
    if (rem != 0) {
        mask[words - 1] = (@as(u32, 1) << rem) - 1;
    }
}

pub fn countAllowedTokens(mask: []const u32, vocab_size: usize) usize {
    const words = @min(mask.len, bitmaskWordCount(vocab_size));
    var total: usize = 0;
    for (mask[0..words], 0..) |w, idx| {
        var masked = w;
        if (idx + 1 == words) {
            const rem: u5 = @intCast(vocab_size & 31);
            if (rem != 0) masked &= (@as(u32, 1) << rem) - 1;
        }
        total += @popCount(masked);
    }
    return total;
}

// ---------------------------------------------------------------------------
// Pushdown Automaton IR & O(1) Snapshot/Restore Runtime
// ---------------------------------------------------------------------------

pub const InstKind = enum(u8) {
    /// End of rule; pops return address off PDA stack (or accepts EOF if depth == 0).
    end = 0,
    /// Terminal matching exact byte `arg` (`0..255`), advancing to `next`.
    byte = 1,
    /// Terminal matching `charsets[arg]`, advancing to `next`.
    charset = 2,
    /// Pushes `next` (unless `insts[next].kind == .end`, tail-call optimized) and jumps to `rule_entries[arg]`.
    rule_ref = 3,
    /// Epsilon split exploring both `arg` and `next`.
    branch = 4,
    /// Unconditional epsilon jump to `arg`.
    jump = 5,
};

pub const Inst = struct {
    kind: InstKind = .end,
    /// True on `.charset` instructions that loop back to themselves on every plain ASCII string byte.
    plain_ascii_self_loop: bool = false,
    arg: u16 = 0,
    next: u16 = 0,
    /// Precomputed fast-path flags (`INST_LOOP_*` / `INST_JSON_*`) resolved in `finalizeSelfLoops`.
    fast_flags: u16 = 0,
};

pub const Stack = struct {
    frames: [MAX_STACK_DEPTH]u16 = undefined,
    depth: u8 = 0,
    pc: u16 = 0,

    pub inline fn copyFrom(dst: *Stack, src: *const Stack) void {
        std.debug.assert(src.depth <= MAX_STACK_DEPTH);
        const depth = @min(src.depth, MAX_STACK_DEPTH);
        dst.pc = src.pc;
        dst.depth = depth;
        if (depth > 0) {
            @memcpy(dst.frames[0..depth], src.frames[0..depth]);
        }
    }

    fn eql(a: *const Stack, b: *const Stack) bool {
        if (a.pc != b.pc or a.depth != b.depth) return false;
        return std.mem.eql(u16, a.frames[0..a.depth], b.frames[0..b.depth]);
    }
};

/// Value-type PDA runtime state: zero pointers, zero heap allocations.
/// Copying active stacks via `copyFrom()` touches only `0..stack_count` stacks
/// and `0..stack.depth` frames instead of the full fixed backing array.
pub const GrammarState = struct {
    stacks: [MAX_ACTIVE_STACKS]Stack = undefined,
    stack_count: u8 = 0,
    can_accept_eof: bool = false,
    has_plain_ascii_self_loop: bool = false,
    fast_flags: u16 = 0,
    allowed_bytes: ByteSet = ByteSet.empty,
    dropped_stacks: u32 = 0,

    pub inline fn resetEmpty(self: *GrammarState) void {
        self.stack_count = 0;
        self.can_accept_eof = false;
        self.has_plain_ascii_self_loop = false;
        self.fast_flags = 0;
        self.allowed_bytes = ByteSet.empty;
        self.dropped_stacks = 0;
    }

    pub inline fn copyFrom(dst: *GrammarState, src: *const GrammarState) void {
        std.debug.assert(src.stack_count <= MAX_ACTIVE_STACKS);
        const stack_count = @min(src.stack_count, MAX_ACTIVE_STACKS);
        dst.stack_count = stack_count;
        dst.can_accept_eof = src.can_accept_eof;
        dst.has_plain_ascii_self_loop = src.has_plain_ascii_self_loop;
        dst.fast_flags = src.fast_flags;
        dst.allowed_bytes = src.allowed_bytes;
        dst.dropped_stacks = src.dropped_stacks;
        for (0..stack_count) |i| {
            dst.stacks[i].copyFrom(&src.stacks[i]);
        }
    }

    pub inline fn snapshot(self: *const GrammarState) GrammarState {
        var out: GrammarState = undefined;
        out.copyFrom(self);
        return out;
    }

    pub inline fn restore(self: *GrammarState, snap: GrammarState) void {
        self.copyFrom(&snap);
    }

    pub inline fn isAccepting(self: *const GrammarState) bool {
        return self.can_accept_eof;
    }

    pub inline fn isRejected(self: *const GrammarState) bool {
        return self.stack_count == 0 and !self.can_accept_eof;
    }
};

/// Preallocated compiled grammar program.
pub const GrammarProgram = struct {
    insts: [MAX_INSTS]Inst = undefined,
    inst_count: u16 = 0,
    charsets: [MAX_CHARSETS]ByteSet = undefined,
    charset_count: u16 = 0,
    rule_entries: [MAX_RULES]u16 = @splat(INVALID_RULE),
    rule_count: u16 = 0,
    root_rule: u16 = 0,
    /// Deterministic 64-bit hash over canonical compiled IR (`insts`, `charsets`, `rule_entries`, `root_rule`).
    /// Computed at compile completion so stateless `HttpServer` requests share runner-owned `PcMaskCache` entries.
    content_hash: u64 = 0,

    pub fn reset(self: *GrammarProgram) void {
        self.inst_count = 0;
        self.charset_count = 0;
        self.rule_entries = @splat(INVALID_RULE);
        self.rule_count = 0;
        self.root_rule = 0;
        self.content_hash = 0;
    }

    pub fn computeContentHash(self: *const GrammarProgram) u64 {
        if (self.inst_count == 0 and self.rule_count == 0) return 0;
        var hasher = std.hash.Wyhash.init(0x5847_5241_4D4D_4152);
        var hdr: [8]u8 = undefined;
        std.mem.writeInt(u16, hdr[0..2], self.root_rule, .little);
        std.mem.writeInt(u16, hdr[2..4], self.inst_count, .little);
        std.mem.writeInt(u16, hdr[4..6], self.charset_count, .little);
        std.mem.writeInt(u16, hdr[6..8], self.rule_count, .little);
        hasher.update(&hdr);

        for (self.insts[0..self.inst_count]) |inst| {
            var buf: [5]u8 = undefined;
            buf[0] = @backingInt(inst.kind);
            std.mem.writeInt(u16, buf[1..3], inst.arg, .little);
            std.mem.writeInt(u16, buf[3..5], inst.next, .little);
            hasher.update(&buf);
        }
        for (self.charsets[0..self.charset_count]) |cs| {
            var buf: [32]u8 = undefined;
            for (0..4) |w| {
                std.mem.writeInt(u64, buf[w * 8 ..][0..8], cs.words[w], .little);
            }
            hasher.update(&buf);
        }
        for (self.rule_entries[0..self.rule_count]) |entry| {
            var buf: [2]u8 = undefined;
            std.mem.writeInt(u16, &buf, entry, .little);
            hasher.update(&buf);
        }
        const h = hasher.final();
        return if (h == 0) 1 else h;
    }

    fn allocRule(self: *GrammarProgram) CompileError!u16 {
        if (self.rule_count >= MAX_RULES) return error.RuleCapacityExceeded;
        const r = self.rule_count;
        self.rule_count += 1;
        return r;
    }

    fn emitInst(self: *GrammarProgram, inst: Inst) CompileError!u16 {
        if (self.inst_count >= MAX_INSTS) return error.ProgramCapacityExceeded;
        const idx = self.inst_count;
        self.insts[idx] = inst;
        self.inst_count += 1;
        return idx;
    }

    fn internCharset(self: *GrammarProgram, cs: ByteSet) CompileError!u16 {
        for (self.charsets[0..self.charset_count], 0..) |existing, idx| {
            if (existing.eql(cs)) return @intCast(idx);
        }
        if (self.charset_count >= MAX_CHARSETS) return error.CharsetCapacityExceeded;
        const idx = self.charset_count;
        self.charsets[idx] = cs;
        self.charset_count += 1;
        return idx;
    }

    /// Marks self-looping `.charset` / UTF-8 JSON string / `<think>` / JSON primitive
    /// instructions and computes deterministic `content_hash` at compile completion.
    fn finalizeSelfLoops(self: *GrammarProgram) void {
        for (0..self.inst_count) |idx| {
            const inst = &self.insts[idx];
            const is_utf8_cand = (inst.fast_flags & INST_CAND_UTF8_JSON_STR) != 0;
            inst.fast_flags &= ~INST_CAND_UTF8_JSON_STR;

            if (inst.kind != .charset) continue;
            const cs = self.charsets[inst.arg];
            const pc_u16: u16 = @intCast(idx);

            const covers_plain = cs.isSupersetOf(PLAIN_ASCII_STRING_SET);
            const covers_no_lt = cs.isSupersetOf(NO_LT_SET);
            const covers_ws = cs.isSupersetOf(JSON_WS_SET);
            const covers_digit = cs.isSupersetOf(ASCII_DIGIT_SET);

            if (covers_plain or covers_no_lt or covers_ws or covers_digit) {
                if (self.canEpsilonReach(inst.next, pc_u16)) {
                    if (covers_plain) {
                        inst.plain_ascii_self_loop = true;
                        inst.fast_flags |= INST_LOOP_PLAIN_ASCII;
                    }
                    if (covers_no_lt) inst.fast_flags |= INST_LOOP_NO_LT;
                    if (covers_ws) inst.fast_flags |= INST_LOOP_WS;
                    if (covers_digit) inst.fast_flags |= INST_LOOP_DIGIT;
                }
            }

            if (is_utf8_cand) {
                // Locate the enclosing `.branch` whose `.arg == idx` (emitted by `emitJsonStringChar`
                // or GBNF negated class) and verify `inst.next` epsilon-reaches that branch entry.
                const scan_end = @min(idx + 48, @as(usize, self.inst_count));
                var bi: usize = idx + 1;
                while (bi < scan_end) : (bi += 1) {
                    const binst = self.insts[bi];
                    if (binst.kind == .branch and binst.arg == pc_u16) {
                        if (self.canEpsilonReach(inst.next, @intCast(bi))) {
                            inst.fast_flags |= INST_LOOP_UTF8_JSON_STR;
                        }
                        break;
                    }
                }
            }
        }
        self.content_hash = self.computeContentHash();
    }

    fn canEpsilonReach(self: *const GrammarProgram, start_pc: u16, target_pc: u16) bool {
        var visited: [MAX_INSTS / 64]u64 = @splat(0);
        var work: [32]u16 = undefined;
        var sp: usize = 0;
        work[0] = start_pc;
        sp = 1;
        while (sp > 0) {
            sp -= 1;
            const pc = work[sp];
            if (pc == target_pc) return true;
            if (pc >= self.inst_count) continue;
            const w = pc >> 6;
            const b: u6 = @intCast(pc & 63);
            if (((visited[w] >> b) & 1) != 0) continue;
            visited[w] |= (@as(u64, 1) << b);

            const inst = self.insts[pc];
            switch (inst.kind) {
                .jump => {
                    if (sp < work.len) {
                        work[sp] = inst.arg;
                        sp += 1;
                    }
                },
                .branch => {
                    if (sp + 2 <= work.len) {
                        work[sp] = inst.arg;
                        work[sp + 1] = inst.next;
                        sp += 2;
                    }
                },
                else => {},
            }
        }
        return false;
    }

    /// Initializes the starting `GrammarState` at `root_rule` with zero heap allocation.
    pub fn initialState(self: *const GrammarProgram) GrammarState {
        var out = GrammarState{};
        if (self.rule_count == 0 or self.root_rule >= self.rule_count) return out;
        const entry = self.rule_entries[self.root_rule];
        if (entry == INVALID_RULE) return out;

        var seed = Stack{
            .depth = 0,
            .pc = entry,
        };
        self.expandEpsilon(&seed, &out);
        return out;
    }

    fn pushTerminalStack(self: *const GrammarProgram, st: *const Stack, out: *GrammarState) void {
        if (st.pc == ACCEPT_PC) {
            out.can_accept_eof = true;
            return;
        }
        for (out.stacks[0..out.stack_count]) |*existing| {
            if (existing.eql(st)) return;
        }
        if (out.stack_count >= MAX_ACTIVE_STACKS) {
            out.dropped_stacks +|= 1;
            return;
        }

        const dst = &out.stacks[out.stack_count];
        dst.copyFrom(st);
        out.stack_count += 1;

        const inst = self.insts[st.pc];
        out.fast_flags |= inst.fast_flags;
        switch (inst.kind) {
            .byte => out.allowed_bytes.insert(@intCast(inst.arg)),
            .charset => {
                out.allowed_bytes.unionWith(self.charsets[inst.arg]);
                if (inst.plain_ascii_self_loop) {
                    out.has_plain_ascii_self_loop = true;
                }
            },
            else => unreachable,
        }
    }

    fn expandEpsilon(self: *const GrammarProgram, seed: *const Stack, out: *GrammarState) void {
        var work: [48]Stack = undefined;
        work[0].copyFrom(seed);
        var sp: usize = 1;
        var steps: usize = 0;

        while (sp > 0 and steps < 512) : (steps += 1) {
            const cur = &work[sp - 1];

            if (cur.pc == ACCEPT_PC) {
                out.can_accept_eof = true;
                sp -= 1;
                continue;
            }
            if (cur.pc >= self.inst_count) {
                sp -= 1;
                continue;
            }

            const inst = self.insts[cur.pc];
            switch (inst.kind) {
                .byte, .charset => {
                    self.pushTerminalStack(cur, out);
                    sp -= 1;
                },
                .end => {
                    if (cur.depth == 0) {
                        out.can_accept_eof = true;
                        sp -= 1;
                    } else {
                        cur.depth -= 1;
                        cur.pc = cur.frames[cur.depth];
                    }
                },
                .jump => {
                    cur.pc = inst.arg;
                },
                .branch => {
                    // Explore `arg` first and `next` second (exact DFS priority order),
                    // copying only `0..cur.depth` frames into the pushed top slot.
                    if (sp < work.len) {
                        work[sp].copyFrom(cur);
                        cur.pc = inst.next;
                        work[sp].pc = inst.arg;
                        sp += 1;
                    } else {
                        cur.pc = inst.next;
                        out.dropped_stacks +|= 1;
                    }
                },
                .rule_ref => {
                    if (inst.arg >= self.rule_count) {
                        sp -= 1;
                        continue;
                    }
                    const target_entry = self.rule_entries[inst.arg];
                    if (target_entry == INVALID_RULE) {
                        sp -= 1;
                        continue;
                    }

                    // Tail-call optimization: skip pushing frame when return instruction is `.end`.
                    const is_tail = (inst.next < self.inst_count and self.insts[inst.next].kind == .end);
                    if (!is_tail) {
                        if (cur.depth >= MAX_STACK_DEPTH) {
                            sp -= 1;
                            continue;
                        }
                        cur.frames[cur.depth] = inst.next;
                        cur.depth += 1;
                    }
                    cur.pc = target_entry;
                },
            }
        }
        if (sp > 0) {
            out.dropped_stacks +|= 1;
        }
    }

    /// Lightweight early-exit check matching `expandEpsilon`: returns `true` as soon as
    /// any terminal stack or EOF acceptance is reachable within the exact same bounds.
    fn canExpandEpsilon(self: *const GrammarProgram, seed: *const Stack) bool {
        var work: [48]Stack = undefined;
        work[0].copyFrom(seed);
        var sp: usize = 1;
        var steps: usize = 0;

        while (sp > 0 and steps < 512) : (steps += 1) {
            const cur = &work[sp - 1];

            if (cur.pc == ACCEPT_PC) return true;
            if (cur.pc >= self.inst_count) {
                sp -= 1;
                continue;
            }

            const inst = self.insts[cur.pc];
            switch (inst.kind) {
                .byte, .charset => return true,
                .end => {
                    if (cur.depth == 0) return true;
                    cur.depth -= 1;
                    cur.pc = cur.frames[cur.depth];
                },
                .jump => {
                    cur.pc = inst.arg;
                },
                .branch => {
                    if (sp < work.len) {
                        work[sp].copyFrom(cur);
                        cur.pc = inst.next;
                        work[sp].pc = inst.arg;
                        sp += 1;
                    } else {
                        cur.pc = inst.next;
                    }
                },
                .rule_ref => {
                    if (inst.arg >= self.rule_count) {
                        sp -= 1;
                        continue;
                    }
                    const target_entry = self.rule_entries[inst.arg];
                    if (target_entry == INVALID_RULE) {
                        sp -= 1;
                        continue;
                    }
                    const is_tail = (inst.next < self.inst_count and self.insts[inst.next].kind == .end);
                    if (!is_tail) {
                        if (cur.depth >= MAX_STACK_DEPTH) {
                            sp -= 1;
                            continue;
                        }
                        cur.frames[cur.depth] = inst.next;
                        cur.depth += 1;
                    }
                    cur.pc = target_entry;
                },
            }
        }
        return false;
    }

    /// Returns `true` iff consuming `b` from `src` produces a non-rejected state,
    /// without materializing `dst`. Exact match with `advanceByteInto(src, b, &tmp)`.
    pub fn canAdvanceByte(self: *const GrammarProgram, src: *const GrammarState, b: u8) bool {
        if (!src.allowed_bytes.contains(b)) return false;

        for (src.stacks[0..src.stack_count]) |*st| {
            const inst = self.insts[st.pc];
            const matched = switch (inst.kind) {
                .byte => (@as(u8, @intCast(inst.arg)) == b),
                .charset => self.charsets[inst.arg].contains(b),
                else => false,
            };
            if (!matched) continue;

            const next_pc = inst.next;
            if (next_pc == ACCEPT_PC) return true;
            if (next_pc < self.inst_count) {
                const nkind = self.insts[next_pc].kind;
                if (nkind == .byte or nkind == .charset or (nkind == .end and st.depth == 0)) {
                    return true;
                }
            }

            var stepped: Stack = undefined;
            stepped.copyFrom(st);
            stepped.pc = next_pc;
            if (self.canExpandEpsilon(&stepped)) return true;
        }
        return false;
    }

    /// Zero-copy transition writing the next active stacks directly into `dst` without
    /// copying `src` (`O(active_stacks * active_depth)`). Returns `false` on rejection.
    pub fn advanceByteInto(
        self: *const GrammarProgram,
        src: *const GrammarState,
        b: u8,
        dst: *GrammarState,
    ) bool {
        if (!src.allowed_bytes.contains(b)) return false;

        dst.resetEmpty();
        for (src.stacks[0..src.stack_count]) |*st| {
            const inst = self.insts[st.pc];
            const matched = switch (inst.kind) {
                .byte => (@as(u8, @intCast(inst.arg)) == b),
                .charset => self.charsets[inst.arg].contains(b),
                else => false,
            };
            if (matched) {
                var stepped: Stack = undefined;
                stepped.copyFrom(st);
                stepped.pc = inst.next;
                self.expandEpsilon(&stepped, dst);
            }
        }

        if (dst.isRejected()) return false;
        dst.dropped_stacks +|= src.dropped_stacks;
        return true;
    }

    /// Advances `state` in-place by one raw UTF-8/token byte. Returns `false` and
    /// leaves `state` unchanged if `b` is rejected by the grammar.
    pub fn advanceByte(self: *const GrammarProgram, state: *GrammarState, b: u8) bool {
        var next_state: GrammarState = undefined;
        if (!self.advanceByteInto(state, b, &next_state)) return false;
        state.copyFrom(&next_state);
        return true;
    }

    /// Advances `state` across all bytes of `slice`. Atomic: on rejection, `state`
    /// remains untouched and `false` is returned. Uses ping-pong `advanceByteInto`
    /// to avoid full-struct copies per byte.
    pub fn advanceBytes(self: *const GrammarProgram, state: *GrammarState, slice: []const u8) bool {
        if (slice.len == 0) return true;
        if (slice.len == 1) return self.advanceByte(state, slice[0]);

        var buf_a: GrammarState = undefined;
        var buf_b: GrammarState = undefined;
        if (!self.advanceByteInto(state, slice[0], &buf_a)) return false;
        var cur: *GrammarState = &buf_a;
        var alt: *GrammarState = &buf_b;
        for (slice[1..]) |b| {
            if (!self.advanceByteInto(cur, b, alt)) return false;
            const tmp = cur;
            cur = alt;
            alt = tmp;
        }
        state.copyFrom(cur);
        return true;
    }

    /// Zero-allocation read-only check: returns `true` iff `advanceBytes` on a copy of
    /// `state` would succeed for `slice`, using `canAdvanceByte` on the final byte.
    pub fn canAdvanceBytes(self: *const GrammarProgram, state: *const GrammarState, slice: []const u8) bool {
        if (slice.len == 0) return true;
        if (slice.len == 1) return self.canAdvanceByte(state, slice[0]);

        var buf_a: GrammarState = undefined;
        var buf_b: GrammarState = undefined;
        if (!self.advanceByteInto(state, slice[0], &buf_a)) return false;
        var cur: *GrammarState = &buf_a;
        var alt: *GrammarState = &buf_b;
        for (slice[1 .. slice.len - 1]) |b| {
            if (!self.advanceByteInto(cur, b, alt)) return false;
            const tmp = cur;
            cur = alt;
            alt = tmp;
        }
        return self.canAdvanceByte(cur, slice[slice.len - 1]);
    }

    /// Returns `true` iff `full_input` is accepted from start to EOF by `self`.
    pub fn matchesComplete(self: *const GrammarProgram, full_input: []const u8) bool {
        var st = self.initialState();
        if (!self.advanceBytes(&st, full_input)) return false;
        return st.isAccepting();
    }
};

// ---------------------------------------------------------------------------
// Preallocated Vocabulary Prefix Trie (`VocabIndex`) for <= 262,144 tokens
// ---------------------------------------------------------------------------

pub const TrieEdge = struct {
    byte: u8,
    child: u32,
};

pub const TrieNode = struct {
    first_edge: u32 = 0,
    first_token: u32 = 0,
    /// Exclusive end index in `node_tokens` for ALL tokens in this node's subtree
    /// (contiguous because `nodes` and `node_tokens` are laid out in DFS pre-order).
    subtree_token_end: u32 = 0,
    token_count: u32 = 0,
    edge_count: u16 = 0,
    /// Root-relative pruning flags (`INST_*` bits 0..8): bit `k` is set iff EVERY
    /// token in this node's subtree is already `1` in precomputed mask `k`.
    root_mask_flags: u16 = 0,
    /// Subtree-relative accept flags (`INST_LOOP_*` bits 0..4): bit `k` is set iff
    /// EVERY descendant edge path starting from this node stays inside self-loop `k`.
    desc_loop_flags: u8 = 0,
};

/// Maximum serialized `u16` length of a canonical PDA active-stack signature in `PcMaskCache`.
pub const PC_CACHE_MAX_KEY_U16: usize = 192;

const PcCacheSlotMeta = struct {
    valid: bool = false,
    can_accept_eof: bool = false,
    program_hash: u64 = 0,
    vocab_hash: u64 = 0,
    state_hash: u64 = 0,
    inst_count: u16 = 0,
    rule_count: u16 = 0,
    root_rule: u16 = 0,
    key_len: u16 = 0,
    last_used: u64 = 0,
    key_u16: [PC_CACHE_MAX_KEY_U16]u16 = undefined,
};

/// Startup-preallocated fixed-slot LRU bitmask cache (`0` hot-path heap allocations,
/// M9.24 `C22`, ADR-0035).
///
/// Keys include `(program.content_hash, vocab.vocab_hash, inst_count, rule_count,
/// root_rule, can_accept_eof)` PLUS the exact active stack signature `(pc, depth,
/// frames[0..depth])` for every active stack, guaranteeing zero hash-collision or
/// stack-return aliasing across context-dependent rules while delivering ~1-2 us
/// cache hits across repeated states and stateless HTTP requests.
pub const PcMaskCache = struct {
    vocab_size: usize,
    vocab_words: usize,
    slot_count: usize,
    clock: u64 = 1,
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    uncacheable: u64 = 0,
    combined_tags: []u64,
    metas: []PcCacheSlotMeta,
    masks: []u32,

    pub fn init(
        allocator: std.mem.Allocator,
        vocab_size: usize,
        slot_count: usize,
    ) VocabError!PcMaskCache {
        if (vocab_size == 0) return error.EmptyVocab;
        if (vocab_size > MAX_VOCAB_SIZE) return error.VocabTooLarge;
        const words = bitmaskWordCount(vocab_size);
        if (slot_count == 0) {
            return .{
                .vocab_size = vocab_size,
                .vocab_words = words,
                .slot_count = 0,
                .combined_tags = &.{},
                .metas = &.{},
                .masks = &.{},
            };
        }

        const total_words = std.math.mul(usize, slot_count, words) catch return error.OutOfMemory;
        const combined_tags = try allocator.alloc(u64, slot_count);
        errdefer allocator.free(combined_tags);
        @memset(combined_tags, 0);

        const metas = try allocator.alloc(PcCacheSlotMeta, slot_count);
        errdefer allocator.free(metas);
        @memset(metas, .{});

        const masks = try allocator.alloc(u32, total_words);
        errdefer allocator.free(masks);
        @memset(masks, 0);

        return .{
            .vocab_size = vocab_size,
            .vocab_words = words,
            .slot_count = slot_count,
            .combined_tags = combined_tags,
            .metas = metas,
            .masks = masks,
        };
    }

    pub fn deinit(self: *PcMaskCache, allocator: std.mem.Allocator) void {
        if (self.slot_count > 0) {
            allocator.free(self.masks);
            allocator.free(self.metas);
            allocator.free(self.combined_tags);
        }
        self.* = undefined;
    }

    pub fn reset(self: *PcMaskCache) void {
        if (self.slot_count > 0) {
            @memset(self.combined_tags, 0);
            for (self.metas) |*m| m.valid = false;
        }
        self.clock = 1;
        self.hits = 0;
        self.misses = 0;
        self.evictions = 0;
        self.uncacheable = 0;
    }

    pub fn memoryBytes(self: *const PcMaskCache) usize {
        return self.combined_tags.len * @sizeOf(u64) +
            self.metas.len * @sizeOf(PcCacheSlotMeta) +
            self.masks.len * @sizeOf(u32);
    }

    fn encodeStateKey(state: *const GrammarState, out_key: *[PC_CACHE_MAX_KEY_U16]u16) ?usize {
        var n: usize = 0;
        for (state.stacks[0..state.stack_count]) |*st| {
            const need = 2 + @as(usize, st.depth);
            if (n + need > PC_CACHE_MAX_KEY_U16) return null;
            out_key[n] = st.pc;
            out_key[n + 1] = st.depth;
            if (st.depth > 0) {
                @memcpy(out_key[n + 2 .. n + 2 + st.depth], st.frames[0..st.depth]);
            }
            n += need;
        }
        return n;
    }

    fn hashStateKey(state: *const GrammarState, key_slice: []const u16) u64 {
        var hasher = std.hash.Wyhash.init(0x5043_4D41_534B_4348);
        const hdr = [2]u8{ @intFromBool(state.can_accept_eof), state.stack_count };
        hasher.update(&hdr);
        for (key_slice) |v| {
            var b: [2]u8 = undefined;
            std.mem.writeInt(u16, &b, v, .little);
            hasher.update(&b);
        }
        return hasher.final();
    }

    inline fn makeCombinedTag(program_hash: u64, vocab_hash: u64, state_hash: u64) u64 {
        const t = program_hash ^ std.math.rotl(u64, vocab_hash, 17) ^ std.math.rotl(u64, state_hash, 37);
        return if (t == 0) 1 else t;
    }

    fn lookup(
        self: *PcMaskCache,
        program: *const GrammarProgram,
        vocab_hash: u64,
        state: *const GrammarState,
        key_slice: []const u16,
        state_hash: u64,
        combined_tag: u64,
    ) ?[]const u32 {
        for (self.combined_tags, 0..) |tag, i| {
            if (tag != combined_tag) continue;
            const meta = &self.metas[i];
            if (!meta.valid) continue;
            if (meta.program_hash != program.content_hash or
                meta.vocab_hash != vocab_hash or
                meta.state_hash != state_hash or
                meta.inst_count != program.inst_count or
                meta.rule_count != program.rule_count or
                meta.root_rule != program.root_rule or
                meta.can_accept_eof != state.can_accept_eof or
                meta.key_len != key_slice.len)
            {
                continue;
            }
            if (!std.mem.eql(u16, meta.key_u16[0..meta.key_len], key_slice)) continue;
            meta.last_used = self.clock;
            self.clock += 1;
            self.hits += 1;
            const base = i * self.vocab_words;
            return self.masks[base .. base + self.vocab_words];
        }
        return null;
    }

    fn store(
        self: *PcMaskCache,
        program: *const GrammarProgram,
        vocab_hash: u64,
        state: *const GrammarState,
        key_slice: []const u16,
        state_hash: u64,
        combined_tag: u64,
        mask_words: []const u32,
    ) void {
        if (self.slot_count == 0) return;
        var victim: usize = 0;
        var best_tick: u64 = std.math.maxInt(u64);
        for (self.metas, 0..) |*m, i| {
            if (!m.valid) {
                victim = i;
                break;
            }
            if (m.last_used < best_tick) {
                best_tick = m.last_used;
                victim = i;
            }
        }
        if (self.metas[victim].valid) {
            self.evictions += 1;
        }
        const meta = &self.metas[victim];
        meta.valid = true;
        meta.can_accept_eof = state.can_accept_eof;
        meta.program_hash = program.content_hash;
        meta.vocab_hash = vocab_hash;
        meta.state_hash = state_hash;
        meta.inst_count = program.inst_count;
        meta.rule_count = program.rule_count;
        meta.root_rule = program.root_rule;
        meta.key_len = @intCast(key_slice.len);
        meta.last_used = self.clock;
        self.clock += 1;
        if (key_slice.len > 0) {
            @memcpy(meta.key_u16[0..key_slice.len], key_slice);
        }
        self.combined_tags[victim] = combined_tag;
        const base = victim * self.vocab_words;
        @memcpy(self.masks[base .. base + self.vocab_words], mask_words[0..self.vocab_words]);
    }
};

/// Startup-allocated DFS pre-order flat prefix trie + 9 context-independent fast-path
/// bitmasks (`<= 288 KiB` at `262,144` vocab) + contiguous token byte table for fast
/// zero-allocation per-token `fillAllowedTokenBitmask`, `fillAllowedTokenBitmaskCached`,
/// and `isTokenAllowed` up to `262,144` tokens (`M9.24` `C22`, ADR-0035).
pub const VocabIndex = struct {
    vocab_size: usize,
    vocab_hash: u64,
    nodes: []TrieNode,
    edges: []TrieEdge,
    node_tokens: []u32,
    token_offsets: []u32,
    token_bytes: []u8,
    precomp_masks_slab: []u32,
    ascii_string_safe_mask: []u32,
    no_quote_bs_ctrl_mask: []u32,
    no_lt_mask: []u32,
    ws_mask: []u32,
    digit_mask: []u32,
    int_start_mask: []u32,
    num_cont_mask: []u32,
    bool_prefix_mask: []u32,
    null_prefix_mask: []u32,
    root_child: [256]u32 = @splat(0),
    eos_tokens: [MAX_EOS_TOKENS]u32 = @splat(0),
    eos_count: u8 = 0,

    /// Builds a `VocabIndex` from a native `Tokenizer` (`W5`, duck-typed `vocabSize`, `isSpecialToken`, `tokenBytes`).
    pub fn initFromTokenizer(
        allocator: std.mem.Allocator,
        tok: anytype,
        eos_token_ids: []const u32,
    ) VocabError!VocabIndex {
        const TokPtr = @TypeOf(tok);
        const n = tok.vocabSize();
        if (n == 0) return error.EmptyVocab;
        if (n > MAX_VOCAB_SIZE) return error.VocabTooLarge;

        const Ctx = struct {
            t: TokPtr,
            fn bytesAt(self: @This(), id: u32) ?[]const u8 {
                if (self.t.isSpecialToken(id)) return null;
                return self.t.tokenBytes(id) catch null;
            }
        };
        return initGeneric(allocator, n, Ctx{ .t = tok }, Ctx.bytesAt, eos_token_ids);
    }

    /// Builds a `VocabIndex` from explicit token byte slices (`null` entries denote special/skipped tokens).
    pub fn initFromSlices(
        allocator: std.mem.Allocator,
        token_slices: []const ?[]const u8,
        eos_token_ids: []const u32,
    ) VocabError!VocabIndex {
        if (token_slices.len == 0) return error.EmptyVocab;
        if (token_slices.len > MAX_VOCAB_SIZE) return error.VocabTooLarge;

        const Ctx = struct {
            slices: []const ?[]const u8,
            fn bytesAt(self: @This(), id: u32) ?[]const u8 {
                return self.slices[id];
            }
        };
        return initGeneric(allocator, token_slices.len, Ctx{ .slices = token_slices }, Ctx.bytesAt, eos_token_ids);
    }

    fn initGeneric(
        allocator: std.mem.Allocator,
        vocab_size: usize,
        ctx: anytype,
        comptime get_bytes_fn: anytype,
        eos_token_ids: []const u32,
    ) VocabError!VocabIndex {
        const BuilderEdge = struct {
            byte: u8,
            child: u32,
        };
        const BuilderNode = struct {
            edges: std.ArrayListUnmanaged(BuilderEdge) = .empty,
            tokens: std.ArrayListUnmanaged(u32) = .empty,
            own_token_flags: u16 = 0,
            root_mask_flags: u16 = 0,
            desc_loop_flags: u8 = 0,
            utf8_dp: u8 = 0xFF,
        };

        var bnodes: std.ArrayListUnmanaged(BuilderNode) = .empty;
        defer {
            for (bnodes.items) |*bn| {
                bn.edges.deinit(allocator);
                bn.tokens.deinit(allocator);
            }
            bnodes.deinit(allocator);
        }

        try bnodes.append(allocator, .{});

        const mask_words = bitmaskWordCount(vocab_size);
        const slab_words = std.math.mul(usize, PRECOMP_MASK_COUNT, mask_words) catch return error.OutOfMemory;
        const precomp_slab = try allocator.alloc(u32, slab_words);
        errdefer allocator.free(precomp_slab);
        @memset(precomp_slab, 0);

        const ascii_mask = precomp_slab[0 * mask_words .. 1 * mask_words];
        const utf8_str_mask = precomp_slab[1 * mask_words .. 2 * mask_words];
        const no_lt_mask = precomp_slab[2 * mask_words .. 3 * mask_words];
        const ws_mask = precomp_slab[3 * mask_words .. 4 * mask_words];
        const digit_mask = precomp_slab[4 * mask_words .. 5 * mask_words];
        const int_start_mask = precomp_slab[5 * mask_words .. 6 * mask_words];
        const num_cont_mask = precomp_slab[6 * mask_words .. 7 * mask_words];
        const bool_prefix_mask = precomp_slab[7 * mask_words .. 8 * mask_words];
        const null_prefix_mask = precomp_slab[8 * mask_words .. 9 * mask_words];

        const token_offsets = try allocator.alloc(u32, vocab_size + 1);
        errdefer allocator.free(token_offsets);

        var tok_bytes_list: std.ArrayListUnmanaged(u8) = .empty;
        errdefer tok_bytes_list.deinit(allocator);

        var vocab_hasher = std.hash.Wyhash.init(0x564F_4341_4249_4E44);
        {
            var vh_hdr: [8]u8 = undefined;
            std.mem.writeInt(u64, &vh_hdr, @intCast(vocab_size), .little);
            vocab_hasher.update(&vh_hdr);
            const n_eos_h = @min(eos_token_ids.len, MAX_EOS_TOKENS);
            for (eos_token_ids[0..n_eos_h]) |eid| {
                if (eid < vocab_size) {
                    var eb: [4]u8 = undefined;
                    std.mem.writeInt(u32, &eb, eid, .little);
                    vocab_hasher.update(&eb);
                }
            }
        }

        var total_tokens_inserted: usize = 0;

        for (0..vocab_size) |tid_usize| {
            const tid: u32 = @intCast(tid_usize);
            token_offsets[tid_usize] = @intCast(tok_bytes_list.items.len);
            const maybe_bytes = get_bytes_fn(ctx, tid);
            const raw = maybe_bytes orelse {
                vocab_hasher.update(&[_]u8{0});
                continue;
            };
            if (raw.len == 0) {
                vocab_hasher.update(&[_]u8{0});
                continue;
            }
            var lb: [4]u8 = undefined;
            std.mem.writeInt(u32, &lb, @intCast(raw.len), .little);
            vocab_hasher.update(&lb);
            vocab_hasher.update(raw);

            try tok_bytes_list.appendSlice(allocator, raw);

            var cur: u32 = 0;
            for (raw) |b| {
                var found_child: ?u32 = null;
                for (bnodes.items[cur].edges.items) |e| {
                    if (e.byte == b) {
                        found_child = e.child;
                        break;
                    }
                }
                if (found_child) |c| {
                    cur = c;
                } else {
                    const new_idx: u32 = @intCast(bnodes.items.len);
                    try bnodes.append(allocator, .{});
                    try bnodes.items[cur].edges.append(allocator, .{ .byte = b, .child = new_idx });
                    cur = new_idx;
                }
            }

            if (bnodes.items[cur].tokens.items.len == 0) {
                bnodes.items[cur].own_token_flags = classifyTokenRootFlags(raw);
            }
            const tflags = bnodes.items[cur].own_token_flags;
            try bnodes.items[cur].tokens.append(allocator, tid);
            total_tokens_inserted += 1;

            if ((tflags & INST_LOOP_PLAIN_ASCII) != 0) setTokenAllowed(ascii_mask, tid);
            if ((tflags & INST_LOOP_UTF8_JSON_STR) != 0) setTokenAllowed(utf8_str_mask, tid);
            if ((tflags & INST_LOOP_NO_LT) != 0) setTokenAllowed(no_lt_mask, tid);
            if ((tflags & INST_LOOP_WS) != 0) setTokenAllowed(ws_mask, tid);
            if ((tflags & INST_LOOP_DIGIT) != 0) setTokenAllowed(digit_mask, tid);
            if ((tflags & INST_JSON_INT_START) != 0) setTokenAllowed(int_start_mask, tid);
            if ((tflags & INST_JSON_NUM_CONT) != 0) setTokenAllowed(num_cont_mask, tid);
            if ((tflags & INST_JSON_BOOL_START) != 0) setTokenAllowed(bool_prefix_mask, tid);
            if ((tflags & INST_JSON_NULL_START) != 0) setTokenAllowed(null_prefix_mask, tid);
        }
        token_offsets[vocab_size] = @intCast(tok_bytes_list.items.len);
        const token_bytes = try tok_bytes_list.toOwnedSlice(allocator);
        errdefer allocator.free(token_bytes);

        // Sort edges by byte and propagate exact `root_mask_flags`, single-byte `desc_loop_flags`,
        // and the 8-state bottom-up UTF-8 DP in reverse topological order (child > parent).
        var rev: usize = bnodes.items.len;
        while (rev > 0) {
            rev -= 1;
            const bn = &bnodes.items[rev];
            std.mem.sort(BuilderEdge, bn.edges.items, {}, struct {
                fn lessThan(_: void, a: BuilderEdge, b: BuilderEdge) bool {
                    return a.byte < b.byte;
                }
            }.lessThan);

            var rflags: u16 = if (bn.tokens.items.len > 0) bn.own_token_flags else ROOT_MASK_ALL_FLAGS;
            var dflags: u8 = DESC_LOOP_ALL_FLAGS & ~@as(u8, @truncate(INST_LOOP_UTF8_JSON_STR));
            var utf8_dp: u8 = 0xFF;

            for (bn.edges.items) |e| {
                const child = &bnodes.items[e.child];
                rflags &= child.root_mask_flags;

                var edge_d: u8 = 0;
                if (isPlainAsciiStringByte(e.byte)) edge_d |= @truncate(INST_LOOP_PLAIN_ASCII);
                if (e.byte != '<') edge_d |= @truncate(INST_LOOP_NO_LT);
                if (isJsonWsByte(e.byte)) edge_d |= @truncate(INST_LOOP_WS);
                if (isAsciiDigitByte(e.byte)) edge_d |= @truncate(INST_LOOP_DIGIT);
                dflags &= edge_d & child.desc_loop_flags;

                var next_dp: u8 = 0;
                for (0..8) |s_usize| {
                    const s: u3 = @intCast(s_usize);
                    if (((utf8_dp >> s) & 1) == 0) continue;
                    if (utf8JsonStep(s, e.byte)) |ns| {
                        if (((child.utf8_dp >> ns) & 1) != 0) {
                            next_dp |= (@as(u8, 1) << s);
                        }
                    }
                }
                utf8_dp = next_dp;
            }
            if ((utf8_dp & 1) != 0) {
                dflags |= @truncate(INST_LOOP_UTF8_JSON_STR);
            }
            bn.root_mask_flags = if (rev > 0) rflags else 0;
            bn.desc_loop_flags = dflags;
            bn.utf8_dp = utf8_dp;
        }

        var total_edges: usize = 0;
        for (bnodes.items) |*bn| total_edges += bn.edges.items.len;

        const nodes = try allocator.alloc(TrieNode, bnodes.items.len);
        errdefer allocator.free(nodes);
        const edges = try allocator.alloc(TrieEdge, total_edges);
        errdefer allocator.free(edges);
        const node_tokens = try allocator.alloc(u32, total_tokens_inserted);
        errdefer allocator.free(node_tokens);

        // Lay out `nodes`, `edges`, and `node_tokens` in iterative DFS pre-order so every
        // node's entire subtree occupies a single contiguous `[first_token..subtree_token_end)` slice.
        const LayoutFrame = struct {
            old_idx: u32,
            new_idx: u32,
            edge_cursor: u16,
        };
        var layout_stack: std.ArrayListUnmanaged(LayoutFrame) = .empty;
        defer layout_stack.deinit(allocator);

        var next_node: u32 = 0;
        var edge_off: u32 = 0;
        var tok_off: u32 = 0;
        var root_child: [256]u32 = @splat(0);

        {
            const bn0 = &bnodes.items[0];
            const first_tok = tok_off;
            for (bn0.tokens.items) |tid| {
                node_tokens[tok_off] = tid;
                tok_off += 1;
            }
            const first_ed = edge_off;
            edge_off += @intCast(bn0.edges.items.len);
            nodes[0] = .{
                .first_edge = first_ed,
                .first_token = first_tok,
                .subtree_token_end = tok_off,
                .token_count = @intCast(bn0.tokens.items.len),
                .edge_count = @intCast(bn0.edges.items.len),
                .root_mask_flags = 0,
                .desc_loop_flags = bn0.desc_loop_flags,
            };
            next_node = 1;
            try layout_stack.append(allocator, .{ .old_idx = 0, .new_idx = 0, .edge_cursor = 0 });
        }

        while (layout_stack.items.len > 0) {
            const top = &layout_stack.items[layout_stack.items.len - 1];
            const parent_bn = &bnodes.items[top.old_idx];
            if (top.edge_cursor >= parent_bn.edges.items.len) {
                nodes[top.new_idx].subtree_token_end = tok_off;
                _ = layout_stack.pop();
                continue;
            }
            const e_idx = top.edge_cursor;
            const e = parent_bn.edges.items[e_idx];
            top.edge_cursor += 1;

            const child_new = next_node;
            next_node += 1;
            edges[nodes[top.new_idx].first_edge + e_idx] = .{ .byte = e.byte, .child = child_new };
            if (top.new_idx == 0) {
                root_child[e.byte] = child_new;
            }

            const cbn = &bnodes.items[e.child];
            const c_first_tok = tok_off;
            for (cbn.tokens.items) |tid| {
                node_tokens[tok_off] = tid;
                tok_off += 1;
            }
            const c_first_ed = edge_off;
            edge_off += @intCast(cbn.edges.items.len);
            nodes[child_new] = .{
                .first_edge = c_first_ed,
                .first_token = c_first_tok,
                .subtree_token_end = tok_off,
                .token_count = @intCast(cbn.tokens.items.len),
                .edge_count = @intCast(cbn.edges.items.len),
                .root_mask_flags = cbn.root_mask_flags,
                .desc_loop_flags = cbn.desc_loop_flags,
            };
            try layout_stack.append(allocator, .{ .old_idx = e.child, .new_idx = child_new, .edge_cursor = 0 });
        }

        const vh_raw = vocab_hasher.final();
        var res = VocabIndex{
            .vocab_size = vocab_size,
            .vocab_hash = if (vh_raw == 0) 1 else vh_raw,
            .nodes = nodes,
            .edges = edges,
            .node_tokens = node_tokens,
            .token_offsets = token_offsets,
            .token_bytes = token_bytes,
            .precomp_masks_slab = precomp_slab,
            .ascii_string_safe_mask = ascii_mask,
            .no_quote_bs_ctrl_mask = utf8_str_mask,
            .no_lt_mask = no_lt_mask,
            .ws_mask = ws_mask,
            .digit_mask = digit_mask,
            .int_start_mask = int_start_mask,
            .num_cont_mask = num_cont_mask,
            .bool_prefix_mask = bool_prefix_mask,
            .null_prefix_mask = null_prefix_mask,
            .root_child = root_child,
        };
        const n_eos = @min(eos_token_ids.len, MAX_EOS_TOKENS);
        for (eos_token_ids[0..n_eos]) |eid| {
            if (eid < vocab_size) {
                res.eos_tokens[res.eos_count] = eid;
                res.eos_count += 1;
            }
        }
        return res;
    }

    pub fn deinit(self: *VocabIndex, allocator: std.mem.Allocator) void {
        allocator.free(self.nodes);
        allocator.free(self.edges);
        allocator.free(self.node_tokens);
        allocator.free(self.token_offsets);
        allocator.free(self.token_bytes);
        allocator.free(self.precomp_masks_slab);
        self.* = undefined;
    }

    /// Total bytes used by startup-precomputed context-independent fast-path bitmasks.
    pub fn precomputedMaskBytes(self: *const VocabIndex) usize {
        return self.precomp_masks_slab.len * @sizeOf(u32);
    }

    /// Returns the raw byte slice for `token_id` (`&.{}` for special/empty/out-of-range tokens).
    pub inline fn tokenBytes(self: *const VocabIndex, token_id: u32) []const u8 {
        if (token_id >= self.vocab_size) return &.{};
        const lo = self.token_offsets[token_id];
        const hi = self.token_offsets[token_id + 1];
        return self.token_bytes[lo..hi];
    }

    inline fn isEosToken(self: *const VocabIndex, token_id: u32) bool {
        for (self.eos_tokens[0..self.eos_count]) |eid| {
            if (eid == token_id) return true;
        }
        return false;
    }

    /// Advances `state` by `token_id` (handling EOS tokens when `isAccepting()`).
    pub fn advanceToken(
        self: *const VocabIndex,
        program: *const GrammarProgram,
        state: *GrammarState,
        tok: anytype,
        token_id: u32,
    ) bool {
        if (token_id >= self.vocab_size) return false;
        for (self.eos_tokens[0..self.eos_count]) |eid| {
            if (eid == token_id) {
                return state.isAccepting();
            }
        }
        if (tok.isSpecialToken(token_id)) return false;
        const bytes = tok.tokenBytes(token_id) catch return false;
        if (bytes.len == 0) return false;
        return program.advanceBytes(state, bytes);
    }

    /// Zero-allocation `O(token_bytes)` single-token validity predicate (`M9.24` `C22`, ADR-0035).
    /// Bit-for-bit identical to testing bit `token_id` in `fillAllowedTokenBitmaskDirect`.
    /// Enables `T = 0` constrained greedy bypass without materializing a full vocab bitmask.
    pub fn isTokenAllowed(
        self: *const VocabIndex,
        program_opt: ?*const GrammarProgram,
        state: *const GrammarState,
        token_id: u32,
    ) bool {
        if (token_id >= self.vocab_size) return false;
        const program = program_opt orelse return true;
        if (state.can_accept_eof and self.isEosToken(token_id)) return true;
        if (state.stack_count == 0) return false;

        if (state.dropped_stacks == 0 and state.stack_count < MAX_ACTIVE_STACKS) {
            const ff = state.fast_flags;
            if ((ff & INST_LOOP_UTF8_JSON_STR) != 0 and bitmaskIsTokenAllowed(self.no_quote_bs_ctrl_mask, token_id)) return true;
            if ((ff & INST_LOOP_NO_LT) != 0 and bitmaskIsTokenAllowed(self.no_lt_mask, token_id)) return true;
            if ((ff & INST_LOOP_PLAIN_ASCII) != 0 and bitmaskIsTokenAllowed(self.ascii_string_safe_mask, token_id)) return true;
            if ((ff & INST_LOOP_WS) != 0 and bitmaskIsTokenAllowed(self.ws_mask, token_id)) return true;
            if ((ff & INST_LOOP_DIGIT) != 0 and bitmaskIsTokenAllowed(self.digit_mask, token_id)) return true;
            if ((ff & INST_JSON_INT_START) != 0 and bitmaskIsTokenAllowed(self.int_start_mask, token_id)) return true;
            if ((ff & INST_JSON_NUM_CONT) != 0 and bitmaskIsTokenAllowed(self.num_cont_mask, token_id)) return true;
            if ((ff & INST_JSON_BOOL_START) != 0 and bitmaskIsTokenAllowed(self.bool_prefix_mask, token_id)) return true;
            if ((ff & INST_JSON_NULL_START) != 0 and bitmaskIsTokenAllowed(self.null_prefix_mask, token_id)) return true;
        }

        const raw = self.tokenBytes(token_id);
        if (raw.len == 0) return false;
        if (!state.allowed_bytes.contains(raw[0])) return false;
        return program.canAdvanceBytes(state, raw);
    }

    inline fn orMaskInto(dst: []u32, src: []const u32, words: usize) void {
        for (0..words) |w| {
            dst[w] |= src[w];
        }
    }

    fn isSingleStackFixedPoint(program: *const GrammarProgram, state: *const GrammarState, sample_byte: u8) bool {
        var probe: GrammarState = undefined;
        if (!program.advanceByteInto(state, sample_byte, &probe)) return false;
        return probe.stack_count == 1 and probe.dropped_stacks == 0 and probe.stacks[0].eql(&state.stacks[0]);
    }

    /// Zero-allocation P-core bitmask evaluation over `self` (`vocab_size <= 262,144`),
    /// optionally accelerated by a runner-owned startup-preallocated `PcMaskCache`.
    pub fn fillAllowedTokenBitmaskCached(
        self: *const VocabIndex,
        program_opt: ?*const GrammarProgram,
        state: *const GrammarState,
        cache_opt: ?*PcMaskCache,
        out_mask: []u32,
    ) void {
        const program = program_opt orelse {
            const max_mask_bits = std.math.mul(usize, out_mask.len, 32) catch std.math.maxInt(usize);
            allowAllTokens(out_mask, @min(self.vocab_size, max_mask_bits));
            return;
        };

        const words = bitmaskWordCount(self.vocab_size);
        if (cache_opt) |cache| {
            if (cache.slot_count > 0 and
                state.stack_count > 0 and
                program.content_hash != 0 and
                cache.vocab_size == self.vocab_size and
                out_mask.len >= words)
            {
                var key_buf: [PC_CACHE_MAX_KEY_U16]u16 = undefined;
                if (PcMaskCache.encodeStateKey(state, &key_buf)) |key_len| {
                    const key_slice = key_buf[0..key_len];
                    const state_hash = PcMaskCache.hashStateKey(state, key_slice);
                    const tag = PcMaskCache.makeCombinedTag(program.content_hash, self.vocab_hash, state_hash);
                    if (cache.lookup(program, self.vocab_hash, state, key_slice, state_hash, tag)) |cached| {
                        @memcpy(out_mask[0..words], cached[0..words]);
                        if (out_mask.len > words) {
                            @memset(out_mask[words..], 0);
                        }
                        return;
                    }
                    cache.misses += 1;
                    self.fillAllowedTokenBitmask(program_opt, state, out_mask);
                    cache.store(program, self.vocab_hash, state, key_slice, state_hash, tag, out_mask[0..words]);
                    return;
                } else {
                    cache.uncacheable += 1;
                }
            }
        }
        self.fillAllowedTokenBitmask(program_opt, state, out_mask);
    }

    /// Zero-allocation P-core bitmask evaluation over `self` (`vocab_size <= 262,144`).
    /// When `program == null`, marks all tokens `0..vocab_size` allowed.
    pub fn fillAllowedTokenBitmask(
        self: *const VocabIndex,
        program_opt: ?*const GrammarProgram,
        state: *const GrammarState,
        out_mask: []u32,
    ) void {
        @memset(out_mask, 0);
        const words = bitmaskWordCount(self.vocab_size);
        const active_words = @min(words, out_mask.len);
        if (active_words == 0) return;

        const max_mask_bits = std.math.mul(usize, out_mask.len, 32) catch std.math.maxInt(usize);
        const target_vocab_bits = @min(self.vocab_size, max_mask_bits);

        const program = program_opt orelse {
            allowAllTokens(out_mask, target_vocab_bits);
            return;
        };

        if (state.can_accept_eof) {
            for (self.eos_tokens[0..self.eos_count]) |eid| {
                if (eid < target_vocab_bits) setTokenAllowed(out_mask, eid);
            }
        }
        if (state.stack_count == 0 or self.nodes.len == 0) return;

        // 1. Bulk-OR all proven-sound startup-precomputed context-independent fast-path masks.
        var active_root_flags: u16 = 0;
        if (state.dropped_stacks == 0 and state.stack_count < MAX_ACTIVE_STACKS) {
            const ff = state.fast_flags;
            if ((ff & INST_LOOP_UTF8_JSON_STR) != 0) {
                orMaskInto(out_mask, self.no_quote_bs_ctrl_mask, active_words);
                active_root_flags |= INST_LOOP_UTF8_JSON_STR | INST_LOOP_PLAIN_ASCII;
            } else if ((ff & INST_LOOP_PLAIN_ASCII) != 0) {
                orMaskInto(out_mask, self.ascii_string_safe_mask, active_words);
                active_root_flags |= INST_LOOP_PLAIN_ASCII;
            }
            if ((ff & INST_LOOP_NO_LT) != 0) {
                orMaskInto(out_mask, self.no_lt_mask, active_words);
                active_root_flags |= INST_LOOP_NO_LT;
            }
            if ((ff & INST_LOOP_WS) != 0) {
                orMaskInto(out_mask, self.ws_mask, active_words);
                active_root_flags |= INST_LOOP_WS;
            }
            if ((ff & INST_LOOP_DIGIT) != 0) {
                orMaskInto(out_mask, self.digit_mask, active_words);
                active_root_flags |= INST_LOOP_DIGIT;
            }
            if ((ff & INST_JSON_INT_START) != 0) {
                orMaskInto(out_mask, self.int_start_mask, active_words);
                active_root_flags |= INST_JSON_INT_START;
            }
            if ((ff & INST_JSON_NUM_CONT) != 0) {
                orMaskInto(out_mask, self.num_cont_mask, active_words);
                active_root_flags |= INST_JSON_NUM_CONT;
            }
            if ((ff & INST_JSON_BOOL_START) != 0) {
                orMaskInto(out_mask, self.bool_prefix_mask, active_words);
                active_root_flags |= INST_JSON_BOOL_START;
            }
            if ((ff & INST_JSON_NULL_START) != 0) {
                orMaskInto(out_mask, self.null_prefix_mask, active_words);
                active_root_flags |= INST_JSON_NULL_START;
            }

            // Exact zero-DFS fixed-point closure when the entire active state is a
            // single self-looping charset whose transitions leave `state` unchanged.
            if (state.stack_count == 1) {
                const inst0 = program.insts[state.stacks[0].pc];
                if (inst0.kind == .charset) {
                    const cs0 = program.charsets[inst0.arg];
                    if ((ff & INST_LOOP_WS) != 0 and cs0.eql(JSON_WS_SET) and
                        isSingleStackFixedPoint(program, state, ' ')) return;
                    if ((ff & INST_LOOP_DIGIT) != 0 and cs0.eql(ASCII_DIGIT_SET) and
                        isSingleStackFixedPoint(program, state, '0')) return;
                    if ((ff & INST_LOOP_PLAIN_ASCII) != 0 and cs0.eql(PLAIN_ASCII_STRING_SET) and
                        isSingleStackFixedPoint(program, state, 'a')) return;
                    if ((ff & INST_LOOP_NO_LT) != 0 and cs0.eql(NO_LT_SET) and
                        isSingleStackFixedPoint(program, state, 'a')) return;
                }
            }
        }

        const Frame = struct {
            node_idx: u32,
            edge_cursor: u16,
            state: GrammarState,
        };

        // Preallocated stack frame array bounded by max token byte length (<= 128).
        // Root edges are dispatched directly from set bits of `state.allowed_bytes` via
        // `root_child[b]`, and transitions write directly into `dfs[depth].state` (`0` full copies!).
        var dfs: [128]Frame = undefined;

        for (0..4) |bw| {
            var word = state.allowed_bytes.words[bw];
            while (word != 0) {
                const bit: u6 = @intCast(@ctz(word));
                word &= word - 1;
                const b: u8 = @intCast((bw << 6) | @as(usize, bit));
                const rchild_idx = self.root_child[b];
                if (rchild_idx == 0) continue;

                const rchild = self.nodes[rchild_idx];
                if ((rchild.root_mask_flags & active_root_flags) != 0) continue;

                if (rchild.edge_count == 0) {
                    if (!program.canAdvanceByte(state, b)) continue;
                    if (rchild.token_count > 0) {
                        const tids = self.node_tokens[rchild.first_token .. rchild.first_token + rchild.token_count];
                        for (tids) |tid| {
                            if (tid < target_vocab_bits) setTokenAllowed(out_mask, tid);
                        }
                    }
                    continue;
                }

                if (!program.advanceByteInto(state, b, &dfs[0].state)) continue;
                if (rchild.token_count > 0) {
                    const tids = self.node_tokens[rchild.first_token .. rchild.first_token + rchild.token_count];
                    for (tids) |tid| {
                        if (tid < target_vocab_bits) setTokenAllowed(out_mask, tid);
                    }
                }

                // Subtree-relative self-loop bulk accept (e.g., right after `'"'` or `"<think>"`).
                if (dfs[0].state.dropped_stacks == 0 and dfs[0].state.stack_count < MAX_ACTIVE_STACKS) {
                    const dflags: u8 = @truncate(dfs[0].state.fast_flags & DESC_LOOP_ALL_FLAGS);
                    if ((rchild.desc_loop_flags & dflags) != 0) {
                        const desc_start = rchild.first_token + rchild.token_count;
                        for (self.node_tokens[desc_start..rchild.subtree_token_end]) |tid| {
                            if (tid < target_vocab_bits) setTokenAllowed(out_mask, tid);
                        }
                        continue;
                    }
                }

                dfs[0].node_idx = rchild_idx;
                dfs[0].edge_cursor = 0;
                var depth: usize = 1;

                while (depth > 0) {
                    const top = &dfs[depth - 1];
                    const node = self.nodes[top.node_idx];
                    if (top.edge_cursor >= node.edge_count) {
                        depth -= 1;
                        continue;
                    }

                    const edge = self.edges[node.first_edge + top.edge_cursor];
                    top.edge_cursor += 1;

                    if (!top.state.allowed_bytes.contains(edge.byte)) continue;

                    const child_node = self.nodes[edge.child];
                    if ((child_node.root_mask_flags & active_root_flags) != 0) continue;

                    if (child_node.edge_count == 0 or depth >= dfs.len) {
                        if (!program.canAdvanceByte(&top.state, edge.byte)) continue;
                        if (child_node.token_count > 0) {
                            const tids = self.node_tokens[child_node.first_token .. child_node.first_token + child_node.token_count];
                            for (tids) |tid| {
                                if (tid < target_vocab_bits) setTokenAllowed(out_mask, tid);
                            }
                        }
                        continue;
                    }

                    const dst_frame = &dfs[depth];
                    if (!program.advanceByteInto(&top.state, edge.byte, &dst_frame.state)) continue;

                    if (child_node.token_count > 0) {
                        const tids = self.node_tokens[child_node.first_token .. child_node.first_token + child_node.token_count];
                        for (tids) |tid| {
                            if (tid < target_vocab_bits) setTokenAllowed(out_mask, tid);
                        }
                    }

                    if (dst_frame.state.dropped_stacks == 0 and dst_frame.state.stack_count < MAX_ACTIVE_STACKS) {
                        const dflags: u8 = @truncate(dst_frame.state.fast_flags & DESC_LOOP_ALL_FLAGS);
                        if ((child_node.desc_loop_flags & dflags) != 0) {
                            const desc_start = child_node.first_token + child_node.token_count;
                            for (self.node_tokens[desc_start..child_node.subtree_token_end]) |tid| {
                                if (tid < target_vocab_bits) setTokenAllowed(out_mask, tid);
                            }
                            continue;
                        }
                    }

                    dst_frame.node_idx = edge.child;
                    dst_frame.edge_cursor = 0;
                    depth += 1;
                }
            }
        }
    }
};

/// Direct zero-allocation bitmask evaluation over raw token slices without a prebuilt
/// `VocabIndex` (convenient for small vocabularies and standalone unit tests).
pub fn fillAllowedTokenBitmaskDirect(
    program_opt: ?*const GrammarProgram,
    state: *const GrammarState,
    token_slices: []const ?[]const u8,
    eos_token_ids: []const u32,
    out_mask: []u32,
) void {
    @memset(out_mask, 0);
    const vocab_size = token_slices.len;
    const max_mask_bits = std.math.mul(usize, out_mask.len, 32) catch std.math.maxInt(usize);
    const target_vocab_bits = @min(vocab_size, max_mask_bits);
    if (target_vocab_bits == 0) return;

    const program = program_opt orelse {
        allowAllTokens(out_mask, target_vocab_bits);
        return;
    };

    if (state.can_accept_eof) {
        for (eos_token_ids) |eid| {
            if (eid < target_vocab_bits) setTokenAllowed(out_mask, eid);
        }
    }
    if (state.stack_count == 0) return;

    for (token_slices[0..target_vocab_bits], 0..) |maybe_tok, idx| {
        const raw = maybe_tok orelse continue;
        if (raw.len == 0) continue;
        if (!state.allowed_bytes.contains(raw[0])) continue;
        if (program.canAdvanceBytes(state, raw)) {
            setTokenAllowed(out_mask, @intCast(idx));
        }
    }
}

// ---------------------------------------------------------------------------
// Fragment Builder Helpers (Thompson NFA/PDA construction)
// ---------------------------------------------------------------------------

const Frag = struct {
    start: u16,
    /// Instruction index whose `.next` (or `.arg` if `patch_arg`) awaits patching.
    /// Instead of open patch lists, we chain sequentially with an explicit target `end_pc`!
    end_pc: u16,
};

/// Emits a literal byte sequence ending at `after_pc`, returning the entry PC.
fn emitLiteral(prog: *GrammarProgram, bytes: []const u8, after_pc: u16) CompileError!u16 {
    var next_pc = after_pc;
    var i = bytes.len;
    while (i > 0) {
        i -= 1;
        next_pc = try prog.emitInst(.{
            .kind = .byte,
            .arg = bytes[i],
            .next = next_pc,
        });
    }
    return next_pc;
}

/// Emits valid non-control UTF-8 character transitions (excluding `"` and `\`)
/// leading to `after_pc`, returning the entry PC.
fn emitJsonStringChar(prog: *GrammarProgram, after_pc: u16) CompileError!u16 {
    // 1. Plain ASCII `[0x20..0x7E]` minus `"` and `\`, plus `0x7F` if allowed (RFC 8259 allows 0x20..0x10FFFF).
    var ascii_set = PLAIN_ASCII_STRING_SET;
    ascii_set.insert(0x7F);
    const cs_ascii = try prog.internCharset(ascii_set);
    const p_ascii = try prog.emitInst(.{
        .kind = .charset,
        .arg = cs_ascii,
        .next = after_pc,
        .fast_flags = INST_CAND_UTF8_JSON_STR,
    });

    var cont_set = ByteSet.empty;
    cont_set.insertRange(0x80, 0xBF);
    const cs_cont = try prog.internCharset(cont_set);

    // 2-byte UTF-8: [0xC2..0xDF] [0x80..0xBF]
    var lead2 = ByteSet.empty;
    lead2.insertRange(0xC2, 0xDF);
    const cs_lead2 = try prog.internCharset(lead2);
    const p_cont1 = try prog.emitInst(.{ .kind = .charset, .arg = cs_cont, .next = after_pc });
    const p_utf2 = try prog.emitInst(.{ .kind = .charset, .arg = cs_lead2, .next = p_cont1 });

    // 3-byte UTF-8:
    //   0xE0 [0xA0..0xBF] [0x80..0xBF]
    //   [0xE1..0xEC, 0xEE..0xEF] [0x80..0xBF] [0x80..0xBF]
    //   0xED [0x80..0x9F] [0x80..0xBF]
    var e0_mid = ByteSet.empty;
    e0_mid.insertRange(0xA0, 0xBF);
    const cs_e0_mid = try prog.internCharset(e0_mid);
    const p_e0_2 = try prog.emitInst(.{ .kind = .charset, .arg = cs_e0_mid, .next = p_cont1 });
    const p_e0 = try prog.emitInst(.{ .kind = .byte, .arg = 0xE0, .next = p_e0_2 });

    var e_norm = ByteSet.empty;
    e_norm.insertRange(0xE1, 0xEC);
    e_norm.insertRange(0xEE, 0xEF);
    const cs_e_norm = try prog.internCharset(e_norm);
    const p_cont2 = try prog.emitInst(.{ .kind = .charset, .arg = cs_cont, .next = p_cont1 });
    const p_enorm = try prog.emitInst(.{ .kind = .charset, .arg = cs_e_norm, .next = p_cont2 });

    var ed_mid = ByteSet.empty;
    ed_mid.insertRange(0x80, 0x9F);
    const cs_ed_mid = try prog.internCharset(ed_mid);
    const p_ed_2 = try prog.emitInst(.{ .kind = .charset, .arg = cs_ed_mid, .next = p_cont1 });
    const p_ed = try prog.emitInst(.{ .kind = .byte, .arg = 0xED, .next = p_ed_2 });

    // 4-byte UTF-8:
    //   0xF0 [0x90..0xBF] cont cont
    //   [0xF1..0xF3] cont cont cont
    //   0xF4 [0x80..0x8F] cont cont
    var f0_mid = ByteSet.empty;
    f0_mid.insertRange(0x90, 0xBF);
    const cs_f0_mid = try prog.internCharset(f0_mid);
    const p_f0_2 = try prog.emitInst(.{ .kind = .charset, .arg = cs_f0_mid, .next = p_cont2 });
    const p_f0 = try prog.emitInst(.{ .kind = .byte, .arg = 0xF0, .next = p_f0_2 });

    var f_norm = ByteSet.empty;
    f_norm.insertRange(0xF1, 0xF3);
    const cs_f_norm = try prog.internCharset(f_norm);
    const p_cont3 = try prog.emitInst(.{ .kind = .charset, .arg = cs_cont, .next = p_cont2 });
    const p_fnorm = try prog.emitInst(.{ .kind = .charset, .arg = cs_f_norm, .next = p_cont3 });

    var f4_mid = ByteSet.empty;
    f4_mid.insertRange(0x80, 0x8F);
    const cs_f4_mid = try prog.internCharset(f4_mid);
    const p_f4_2 = try prog.emitInst(.{ .kind = .charset, .arg = cs_f4_mid, .next = p_cont2 });
    const p_f4 = try prog.emitInst(.{ .kind = .byte, .arg = 0xF4, .next = p_f4_2 });

    // Escape sequence: `\` followed by `["\\/bfnrt]` or `u` + 4 hex digits
    var esc_simple = ByteSet.empty;
    for ("\"\\/bfnrt") |ch| esc_simple.insert(ch);
    const cs_esc_simple = try prog.internCharset(esc_simple);
    const p_esc_s = try prog.emitInst(.{ .kind = .charset, .arg = cs_esc_simple, .next = after_pc });

    var hex_set = ByteSet.empty;
    hex_set.insertRange('0', '9');
    hex_set.insertRange('a', 'f');
    hex_set.insertRange('A', 'F');
    const cs_hex = try prog.internCharset(hex_set);
    const h4 = try prog.emitInst(.{ .kind = .charset, .arg = cs_hex, .next = after_pc });
    const h3 = try prog.emitInst(.{ .kind = .charset, .arg = cs_hex, .next = h4 });
    const h2 = try prog.emitInst(.{ .kind = .charset, .arg = cs_hex, .next = h3 });
    const h1 = try prog.emitInst(.{ .kind = .charset, .arg = cs_hex, .next = h2 });
    const p_esc_u = try prog.emitInst(.{ .kind = .byte, .arg = 'u', .next = h1 });
    const p_esc_branch = try prog.emitInst(.{ .kind = .branch, .arg = p_esc_s, .next = p_esc_u });
    const p_bslash = try prog.emitInst(.{ .kind = .byte, .arg = '\\', .next = p_esc_branch });

    // Chain alternatives: ascii | bslash | utf2 | e0 | enorm | ed | f0 | fnorm | f4
    const b7 = try prog.emitInst(.{ .kind = .branch, .arg = p_fnorm, .next = p_f4 });
    const b6 = try prog.emitInst(.{ .kind = .branch, .arg = p_f0, .next = b7 });
    const b5 = try prog.emitInst(.{ .kind = .branch, .arg = p_ed, .next = b6 });
    const b4 = try prog.emitInst(.{ .kind = .branch, .arg = p_enorm, .next = b5 });
    const b3 = try prog.emitInst(.{ .kind = .branch, .arg = p_e0, .next = b4 });
    const b2 = try prog.emitInst(.{ .kind = .branch, .arg = p_utf2, .next = b3 });
    const b1 = try prog.emitInst(.{ .kind = .branch, .arg = p_bslash, .next = b2 });
    return prog.emitInst(.{ .kind = .branch, .arg = p_ascii, .next = b1 });
}

/// Core reusable JSON primitive rule IDs inside a `GrammarProgram`.
const JsonBaseRules = struct {
    ws: u16,
    string: u16,
    integer: u16,
    number: u16,
    boolean: u16,
    null_lit: u16,
    any_value: u16,
    any_object: u16,
    any_array: u16,
};

fn buildJsonBaseRules(prog: *GrammarProgram) CompileError!JsonBaseRules {
    const r_ws = try prog.allocRule();
    const r_string = try prog.allocRule();
    const r_integer = try prog.allocRule();
    const r_number = try prog.allocRule();
    const r_boolean = try prog.allocRule();
    const r_null = try prog.allocRule();
    const r_any_val = try prog.allocRule();
    const r_any_obj = try prog.allocRule();
    const r_any_arr = try prog.allocRule();

    // 1. `ws ::= [ \t\n\r]*` (capped whitespace loop)
    {
        var ws_set = ByteSet.empty;
        ws_set.insert(' ');
        ws_set.insert('\t');
        ws_set.insert('\n');
        ws_set.insert('\r');
        const cs_ws = try prog.internCharset(ws_set);
        const end_pc = try prog.emitInst(.{ .kind = .end });
        const loop_branch = try prog.emitInst(.{ .kind = .branch, .arg = 0, .next = end_pc });
        const step_ws = try prog.emitInst(.{ .kind = .charset, .arg = cs_ws, .next = loop_branch });
        prog.insts[loop_branch].arg = step_ws;
        prog.rule_entries[r_ws] = loop_branch;
    }

    // 2. `string ::= '"' char* '"' ws`
    {
        const end_pc = try prog.emitInst(.{ .kind = .end });
        const trail_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_ws, .next = end_pc });
        const close_q = try prog.emitInst(.{ .kind = .byte, .arg = '"', .next = trail_ws });
        const loop_branch = try prog.emitInst(.{ .kind = .branch, .arg = 0, .next = close_q });
        const char_entry = try emitJsonStringChar(prog, loop_branch);
        prog.insts[loop_branch].arg = char_entry;
        const open_q = try prog.emitInst(.{ .kind = .byte, .arg = '"', .next = loop_branch });
        prog.rule_entries[r_string] = open_q;
    }

    var digit_set = ByteSet.empty;
    digit_set.insertRange('0', '9');
    const cs_digit = try prog.internCharset(digit_set);

    var nonzero_set = ByteSet.empty;
    nonzero_set.insertRange('1', '9');
    const cs_nonzero = try prog.internCharset(nonzero_set);

    // 3. `integer ::= '-'? ('0' | [1-9] [0-9]*) ws`
    {
        const end_pc = try prog.emitInst(.{ .kind = .end });
        const trail_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_ws, .next = end_pc });

        const dig_loop = try prog.emitInst(.{ .kind = .branch, .arg = 0, .next = trail_ws });
        const dig_step = try prog.emitInst(.{ .kind = .charset, .arg = cs_digit, .next = dig_loop });
        prog.insts[dig_loop].arg = dig_step;

        const nz_start = try prog.emitInst(.{ .kind = .charset, .arg = cs_nonzero, .next = dig_loop });
        const zero_lit = try prog.emitInst(.{ .kind = .byte, .arg = '0', .next = trail_ws });
        const int_core = try prog.emitInst(.{ .kind = .branch, .arg = zero_lit, .next = nz_start });

        const minus = try prog.emitInst(.{ .kind = .byte, .arg = '-', .next = int_core, .fast_flags = INST_JSON_INT_START });
        const opt_minus = try prog.emitInst(.{ .kind = .branch, .arg = minus, .next = int_core });
        prog.rule_entries[r_integer] = opt_minus;
    }

    // 4. `number ::= '-'? ('0' | [1-9] [0-9]*) ('.' [0-9]+)? ([eE] [+-]? [0-9]+)? ws`
    {
        const end_pc = try prog.emitInst(.{ .kind = .end });
        const trail_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_ws, .next = end_pc });

        // Exponent `([eE] [+-]? [0-9]+)?`
        const exp_loop = try prog.emitInst(.{ .kind = .branch, .arg = 0, .next = trail_ws });
        const exp_dig_more = try prog.emitInst(.{ .kind = .charset, .arg = cs_digit, .next = exp_loop });
        prog.insts[exp_loop].arg = exp_dig_more;
        const exp_dig1 = try prog.emitInst(.{ .kind = .charset, .arg = cs_digit, .next = exp_loop });

        var sign_set = ByteSet.empty;
        sign_set.insert('+');
        sign_set.insert('-');
        const cs_sign = try prog.internCharset(sign_set);
        const exp_sign = try prog.emitInst(.{ .kind = .charset, .arg = cs_sign, .next = exp_dig1 });
        const opt_sign = try prog.emitInst(.{ .kind = .branch, .arg = exp_sign, .next = exp_dig1 });

        var e_set = ByteSet.empty;
        e_set.insert('e');
        e_set.insert('E');
        const cs_e = try prog.internCharset(e_set);
        const exp_start = try prog.emitInst(.{ .kind = .charset, .arg = cs_e, .next = opt_sign });
        const opt_exp = try prog.emitInst(.{ .kind = .branch, .arg = exp_start, .next = trail_ws });

        // Fraction `('.' [0-9]+)?`
        const frac_loop = try prog.emitInst(.{ .kind = .branch, .arg = 0, .next = opt_exp });
        const frac_more = try prog.emitInst(.{ .kind = .charset, .arg = cs_digit, .next = frac_loop });
        prog.insts[frac_loop].arg = frac_more;
        const frac_dig1 = try prog.emitInst(.{ .kind = .charset, .arg = cs_digit, .next = frac_loop });
        const frac_dot = try prog.emitInst(.{ .kind = .byte, .arg = '.', .next = frac_dig1 });
        const opt_frac = try prog.emitInst(.{ .kind = .branch, .arg = frac_dot, .next = opt_exp });

        // Integer core
        const int_loop = try prog.emitInst(.{ .kind = .branch, .arg = 0, .next = opt_frac });
        const int_more = try prog.emitInst(.{ .kind = .charset, .arg = cs_digit, .next = int_loop, .fast_flags = INST_JSON_NUM_CONT });
        prog.insts[int_loop].arg = int_more;
        const nz_start = try prog.emitInst(.{ .kind = .charset, .arg = cs_nonzero, .next = int_loop });
        const zero_lit = try prog.emitInst(.{ .kind = .byte, .arg = '0', .next = opt_frac });
        const int_core = try prog.emitInst(.{ .kind = .branch, .arg = zero_lit, .next = nz_start });

        const minus = try prog.emitInst(.{ .kind = .byte, .arg = '-', .next = int_core, .fast_flags = INST_JSON_INT_START });
        const opt_minus = try prog.emitInst(.{ .kind = .branch, .arg = minus, .next = int_core });
        prog.rule_entries[r_number] = opt_minus;
    }

    // 5. `boolean ::= ("true" | "false") ws`
    {
        const end_pc = try prog.emitInst(.{ .kind = .end });
        const trail_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_ws, .next = end_pc });
        const t_lit = try emitLiteral(prog, "true", trail_ws);
        prog.insts[t_lit].fast_flags |= INST_JSON_BOOL_START;
        const f_lit = try emitLiteral(prog, "false", trail_ws);
        prog.rule_entries[r_boolean] = try prog.emitInst(.{ .kind = .branch, .arg = t_lit, .next = f_lit });
    }

    // 6. `null_lit ::= "null" ws`
    {
        const end_pc = try prog.emitInst(.{ .kind = .end });
        const trail_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_ws, .next = end_pc });
        const null_lit = try emitLiteral(prog, "null", trail_ws);
        prog.insts[null_lit].fast_flags |= INST_JSON_NULL_START;
        prog.rule_entries[r_null] = null_lit;
    }

    // 7. `any_object ::= '{' ws (string ':' ws any_value (',' ws string ':' ws any_value)*)? '}' ws`
    {
        const end_pc = try prog.emitInst(.{ .kind = .end });
        const trail_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_ws, .next = end_pc });
        const close_brace = try prog.emitInst(.{ .kind = .byte, .arg = '}', .next = trail_ws });

        const more_loop = try prog.emitInst(.{ .kind = .branch, .arg = 0, .next = close_brace });
        const kv_val2 = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_any_val, .next = more_loop });
        const kv_ws2 = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_ws, .next = kv_val2 });
        const kv_colon2 = try prog.emitInst(.{ .kind = .byte, .arg = ':', .next = kv_ws2 });
        const kv_key2 = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_string, .next = kv_colon2 });
        const comma_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_ws, .next = kv_key2 });
        const comma = try prog.emitInst(.{ .kind = .byte, .arg = ',', .next = comma_ws });
        prog.insts[more_loop].arg = comma;

        const kv_val1 = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_any_val, .next = more_loop });
        const kv_ws1 = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_ws, .next = kv_val1 });
        const kv_colon1 = try prog.emitInst(.{ .kind = .byte, .arg = ':', .next = kv_ws1 });
        const kv_key1 = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_string, .next = kv_colon1 });

        const opt_body = try prog.emitInst(.{ .kind = .branch, .arg = kv_key1, .next = close_brace });
        const open_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_ws, .next = opt_body });
        const open_brace = try prog.emitInst(.{ .kind = .byte, .arg = '{', .next = open_ws });
        prog.rule_entries[r_any_obj] = open_brace;
    }

    // 8. `any_array ::= '[' ws (any_value (',' ws any_value)*)? ']' ws`
    {
        const end_pc = try prog.emitInst(.{ .kind = .end });
        const trail_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_ws, .next = end_pc });
        const close_br = try prog.emitInst(.{ .kind = .byte, .arg = ']', .next = trail_ws });

        const more_loop = try prog.emitInst(.{ .kind = .branch, .arg = 0, .next = close_br });
        const elem2 = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_any_val, .next = more_loop });
        const comma_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_ws, .next = elem2 });
        const comma = try prog.emitInst(.{ .kind = .byte, .arg = ',', .next = comma_ws });
        prog.insts[more_loop].arg = comma;

        const elem1 = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_any_val, .next = more_loop });
        const opt_elems = try prog.emitInst(.{ .kind = .branch, .arg = elem1, .next = close_br });
        const open_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_ws, .next = opt_elems });
        const open_br = try prog.emitInst(.{ .kind = .byte, .arg = '[', .next = open_ws });
        prog.rule_entries[r_any_arr] = open_br;
    }

    // 9. `any_value ::= any_object | any_array | string | number | boolean | null_lit`
    {
        const end_pc = try prog.emitInst(.{ .kind = .end });
        const v_obj = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_any_obj, .next = end_pc });
        const v_arr = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_any_arr, .next = end_pc });
        const v_str = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_string, .next = end_pc });
        const v_num = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_number, .next = end_pc });
        const v_bool = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_boolean, .next = end_pc });
        const v_null = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_null, .next = end_pc });

        const b4 = try prog.emitInst(.{ .kind = .branch, .arg = v_bool, .next = v_null });
        const b3 = try prog.emitInst(.{ .kind = .branch, .arg = v_num, .next = b4 });
        const b2 = try prog.emitInst(.{ .kind = .branch, .arg = v_str, .next = b3 });
        const b1 = try prog.emitInst(.{ .kind = .branch, .arg = v_arr, .next = b2 });
        prog.rule_entries[r_any_val] = try prog.emitInst(.{ .kind = .branch, .arg = v_obj, .next = b1 });
    }

    return .{
        .ws = r_ws,
        .string = r_string,
        .integer = r_integer,
        .number = r_number,
        .boolean = r_boolean,
        .null_lit = r_null,
        .any_value = r_any_val,
        .any_object = r_any_obj,
        .any_array = r_any_arr,
    };
}

// ---------------------------------------------------------------------------
// 1. `json_object` Compiler
// ---------------------------------------------------------------------------

pub const ThinkingEnvelopeMode = enum(u8) {
    none = 0,
    optional_block = 1,
    already_in_think = 2,
};

pub const StructuredEnvelopeOpts = struct {
    thinking_mode: ThinkingEnvelopeMode = .none,
    think_open: []const u8 = "<think>",
    think_close: []const u8 = "</think>",
    content_prefix: []const u8 = "",
    content_suffix: []const u8 = "",
};

pub const ToolCallDialectFormat = enum(u8) {
    qwen_xml_json = 0,
    deepseek = 1,
    inkling2_xml_json = 2,
    hy4_xml_arg = 3,
};

pub const ToolEnvelopeOpts = struct {
    format: ToolCallDialectFormat = .qwen_xml_json,
    thinking_mode: ThinkingEnvelopeMode = .none,
    think_open: []const u8 = "<think>",
    think_close: []const u8 = "</think>",
};

fn emitThinkingPrefixChain(
    prog: *GrammarProgram,
    ws_rule: ?u16,
    mode: ThinkingEnvelopeMode,
    think_open: []const u8,
    think_close: []const u8,
    after_think_pc: u16,
) CompileError!u16 {
    if (mode == .none or think_close.len == 0) return after_think_pc;

    const post_close = if (ws_rule) |ws|
        try prog.emitInst(.{ .kind = .rule_ref, .arg = ws, .next = after_think_pc })
    else
        after_think_pc;

    const think_entry: u16 = if (think_close.len <= 32) blk_kmp: {
        // Exact KMP automaton matching arbitrary UTF-8 bytes (including `<` and partial
        // close-tag prefixes before forced budget cutoffs) up to the FIRST `think_close`.
        const L = think_close.len;
        var pi: [32]u8 = @splat(0);
        for (1..L) |idx| {
            var j: usize = pi[idx - 1];
            while (j > 0 and think_close[idx] != think_close[j]) {
                j = pi[j - 1];
            }
            if (think_close[idx] == think_close[j]) j += 1;
            pi[idx] = @intCast(j);
        }
        var state_pcs: [32]u16 = undefined;
        for (0..L) |s| {
            state_pcs[s] = try prog.emitInst(.{ .kind = .branch, .arg = 0, .next = 0 });
        }
        for (0..L) |s| {
            const next_match = if (s + 1 == L) post_close else state_pcs[s + 1];
            const match_pc = try prog.emitInst(.{ .kind = .byte, .arg = think_close[s], .next = next_match });

            var rest_set = ByteSet.all;
            rest_set.remove(think_close[s]);
            var fb_bytes: [32]u8 = undefined;
            var fb_targets: [32]u16 = undefined;
            var fb_cnt: usize = 0;
            if (s > 0) {
                var j: usize = pi[s - 1];
                while (true) {
                    const cand_b = think_close[j];
                    if (rest_set.contains(cand_b)) {
                        rest_set.remove(cand_b);
                        fb_bytes[fb_cnt] = cand_b;
                        fb_targets[fb_cnt] = state_pcs[j + 1];
                        fb_cnt += 1;
                    }
                    if (j == 0) break;
                    j = pi[j - 1];
                }
            }
            const cs_rest = try prog.internCharset(rest_set);
            var else_pc = try prog.emitInst(.{ .kind = .charset, .arg = cs_rest, .next = state_pcs[0] });
            var fi = fb_cnt;
            while (fi > 0) {
                fi -= 1;
                const fb_pc = try prog.emitInst(.{ .kind = .byte, .arg = fb_bytes[fi], .next = fb_targets[fi] });
                else_pc = try prog.emitInst(.{ .kind = .branch, .arg = fb_pc, .next = else_pc });
            }
            prog.insts[state_pcs[s]].arg = match_pc;
            prog.insts[state_pcs[s]].next = else_pc;
        }
        break :blk_kmp state_pcs[0];
    } else blk_lt: {
        var non_lt = ByteSet.all;
        non_lt.remove('<');
        const cs_non_lt = try prog.internCharset(non_lt);
        const close_pc = try emitLiteral(prog, think_close, post_close);
        const think_loop = try prog.emitInst(.{ .kind = .branch, .arg = 0, .next = close_pc });
        const think_ch = try prog.emitInst(.{ .kind = .charset, .arg = cs_non_lt, .next = think_loop });
        prog.insts[think_loop].arg = think_ch;
        break :blk_lt think_loop;
    };

    return switch (mode) {
        .none => after_think_pc,
        .already_in_think => think_entry,
        .optional_block => blk: {
            if (think_open.len == 0) break :blk after_think_pc;
            const open_pc = try emitLiteral(prog, think_open, think_entry);
            break :blk try prog.emitInst(.{ .kind = .branch, .arg = open_pc, .next = after_think_pc });
        },
    };
}

pub fn compileJsonObject(prog: *GrammarProgram) CompileError!void {
    return compileJsonObjectWithEnvelope(prog, .{});
}

pub fn compileJsonObjectWithEnvelope(prog: *GrammarProgram, env: StructuredEnvelopeOpts) CompileError!void {
    prog.reset();
    const base = try buildJsonBaseRules(prog);
    const r_root = try prog.allocRule();
    const end_pc = try prog.emitInst(.{ .kind = .end });
    const after_obj = if (env.content_suffix.len > 0) blk: {
        const sfx = try emitLiteral(prog, env.content_suffix, end_pc);
        break :blk try prog.emitInst(.{ .kind = .branch, .arg = sfx, .next = end_pc });
    } else end_pc;
    const obj_call = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.any_object, .next = after_obj });
    const json_entry = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = obj_call });
    const with_pfx = if (env.content_prefix.len > 0) blk: {
        const pfx = try emitLiteral(prog, env.content_prefix, json_entry);
        break :blk try prog.emitInst(.{ .kind = .branch, .arg = pfx, .next = json_entry });
    } else json_entry;
    const with_think = try emitThinkingPrefixChain(
        prog,
        base.ws,
        env.thinking_mode,
        env.think_open,
        env.think_close,
        with_pfx,
    );
    const root_entry = if (env.thinking_mode == .already_in_think)
        with_think
    else
        try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = with_think });
    prog.rule_entries[r_root] = root_entry;
    prog.root_rule = r_root;
    prog.finalizeSelfLoops();
}

// ---------------------------------------------------------------------------
// 2. Zero-Allocation `json_schema` (`strict: true`) & Tool-Call Compiler
// ---------------------------------------------------------------------------

const SchemaJsonScanner = struct {
    src: []const u8,
    pos: usize = 0,

    fn skipWs(self: *SchemaJsonScanner) void {
        while (self.pos < self.src.len) {
            switch (self.src[self.pos]) {
                ' ', '\t', '\r', '\n' => self.pos += 1,
                else => return,
            }
        }
    }

    fn peek(self: *SchemaJsonScanner) ?u8 {
        self.skipWs();
        return if (self.pos < self.src.len) self.src[self.pos] else null;
    }

    fn expect(self: *SchemaJsonScanner, ch: u8) CompileError!void {
        self.skipWs();
        if (self.pos >= self.src.len or self.src[self.pos] != ch) return error.InvalidJsonSchema;
        self.pos += 1;
    }

    fn consumeKeyword(self: *SchemaJsonScanner, kw: []const u8) bool {
        self.skipWs();
        if (self.src.len - self.pos < kw.len) return false;
        if (!std.mem.eql(u8, self.src[self.pos .. self.pos + kw.len], kw)) return false;
        self.pos += kw.len;
        return true;
    }

    /// Captures the exact JSON string token including quotes (`"..."`) while validating escapes.
    fn captureQuotedString(self: *SchemaJsonScanner) CompileError![]const u8 {
        self.skipWs();
        const start = self.pos;
        if (self.pos >= self.src.len or self.src[self.pos] != '"') return error.InvalidJsonSchema;
        self.pos += 1;
        while (self.pos < self.src.len) {
            const b = self.src[self.pos];
            if (b == '"') {
                self.pos += 1;
                return self.src[start..self.pos];
            }
            if (b < 0x20) return error.InvalidJsonSchema;
            if (b == '\\') {
                self.pos += 1;
                if (self.pos >= self.src.len) return error.InvalidJsonSchema;
                const esc = self.src[self.pos];
                self.pos += 1;
                if (esc == 'u') {
                    if (self.src.len - self.pos < 4) return error.InvalidJsonSchema;
                    for (self.src[self.pos .. self.pos + 4]) |hc| {
                        if (!std.ascii.isHex(hc)) return error.InvalidJsonSchema;
                    }
                    self.pos += 4;
                }
            } else {
                self.pos += 1;
            }
        }
        return error.InvalidJsonSchema;
    }

    /// Unescapes a JSON string token into `dst`.
    fn readUnescapedString(self: *SchemaJsonScanner, dst: []u8) CompileError![]const u8 {
        const quoted = try self.captureQuotedString();
        return unescapeJsonToken(quoted, dst);
    }

    fn readU32(self: *SchemaJsonScanner) CompileError!u32 {
        const raw = try self.captureValue(1);
        return std.fmt.parseInt(u32, raw, 10) catch error.InvalidJsonSchema;
    }

    fn readBool(self: *SchemaJsonScanner) CompileError!bool {
        if (self.consumeKeyword("true")) return true;
        if (self.consumeKeyword("false")) return false;
        return error.InvalidJsonSchema;
    }

    fn captureValue(self: *SchemaJsonScanner, depth: usize) CompileError![]const u8 {
        if (depth > MAX_SCHEMA_DEPTH * 2) return error.NestingDepthExceeded;
        self.skipWs();
        const start = self.pos;
        const ch = self.peek() orelse return error.InvalidJsonSchema;
        switch (ch) {
            '"' => _ = try self.captureQuotedString(),
            '{' => {
                self.pos += 1;
                if (self.peek() == '}') {
                    self.pos += 1;
                } else {
                    while (true) {
                        _ = try self.captureQuotedString();
                        try self.expect(':');
                        _ = try self.captureValue(depth + 1);
                        const sep = self.peek() orelse return error.InvalidJsonSchema;
                        if (sep == ',') {
                            self.pos += 1;
                        } else if (sep == '}') {
                            self.pos += 1;
                            break;
                        } else return error.InvalidJsonSchema;
                    }
                }
            },
            '[' => {
                self.pos += 1;
                if (self.peek() == ']') {
                    self.pos += 1;
                } else {
                    while (true) {
                        _ = try self.captureValue(depth + 1);
                        const sep = self.peek() orelse return error.InvalidJsonSchema;
                        if (sep == ',') {
                            self.pos += 1;
                        } else if (sep == ']') {
                            self.pos += 1;
                            break;
                        } else return error.InvalidJsonSchema;
                    }
                }
            },
            't' => if (!self.consumeKeyword("true")) return error.InvalidJsonSchema,
            'f' => if (!self.consumeKeyword("false")) return error.InvalidJsonSchema,
            'n' => if (!self.consumeKeyword("null")) return error.InvalidJsonSchema,
            '-', '0'...'9' => {
                if (self.src[self.pos] == '-') self.pos += 1;
                if (self.pos >= self.src.len or !std.ascii.isDigit(self.src[self.pos])) return error.InvalidJsonSchema;
                while (self.pos < self.src.len) {
                    const c = self.src[self.pos];
                    if (std.ascii.isDigit(c) or c == '.' or c == 'e' or c == 'E' or c == '+' or c == '-') {
                        self.pos += 1;
                    } else break;
                }
            },
            else => return error.InvalidJsonSchema,
        }
        return std.mem.trim(u8, self.src[start..self.pos], " \t\r\n");
    }
};

fn unescapeJsonToken(quoted: []const u8, dst: []u8) CompileError![]const u8 {
    if (quoted.len < 2 or quoted[0] != '"' or quoted[quoted.len - 1] != '"') return error.InvalidJsonSchema;
    const inner = quoted[1 .. quoted.len - 1];
    var i: usize = 0;
    var out: usize = 0;
    while (i < inner.len) {
        if (inner[i] != '\\') {
            if (out >= dst.len) return error.ProgramCapacityExceeded;
            dst[out] = inner[i];
            out += 1;
            i += 1;
            continue;
        }
        i += 1;
        if (i >= inner.len) return error.InvalidJsonSchema;
        const esc = inner[i];
        i += 1;
        const b: u8 = switch (esc) {
            '"' => '"',
            '\\' => '\\',
            '/' => '/',
            'b' => 0x08,
            'f' => 0x0C,
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'u' => {
                if (inner.len - i < 4) return error.InvalidJsonSchema;
                const cp = std.fmt.parseInt(u21, inner[i .. i + 4], 16) catch return error.InvalidJsonSchema;
                i += 4;
                var ubuf: [4]u8 = undefined;
                const un = std.unicode.utf8Encode(cp, &ubuf) catch return error.InvalidJsonSchema;
                if (out + un > dst.len) return error.ProgramCapacityExceeded;
                @memcpy(dst[out .. out + un], ubuf[0..un]);
                out += un;
                continue;
            },
            else => return error.InvalidJsonSchema,
        };
        if (out >= dst.len) return error.ProgramCapacityExceeded;
        dst[out] = b;
        out += 1;
    }
    return dst[0..out];
}

const DefEntry = struct {
    name_quoted: []const u8,
    schema_json: []const u8,
    rule_id: u16 = INVALID_RULE,
    compiling: bool = false,
};

const SchemaCompiler = struct {
    prog: *GrammarProgram,
    base: JsonBaseRules,
    defs: [MAX_DEFS]DefEntry = undefined,
    def_count: usize = 0,

    fn collectRootDefs(self: *SchemaCompiler, root_json: []const u8) CompileError!void {
        var s = SchemaJsonScanner{ .src = root_json };
        if (s.peek() != '{') return;
        try s.expect('{');
        if (s.peek() == '}') return;

        while (true) {
            var kbuf: [64]u8 = undefined;
            const key = s.readUnescapedString(&kbuf) catch |err| switch (err) {
                error.ProgramCapacityExceeded => blk: {
                    _ = try s.captureValue(1);
                    break :blk "";
                },
                else => return err,
            };
            try s.expect(':');
            if (std.mem.eql(u8, key, "$defs") or std.mem.eql(u8, key, "definitions")) {
                const defs_obj = try s.captureValue(1);
                try self.parseDefsMap(defs_obj);
            } else {
                _ = try s.captureValue(1);
            }
            const sep = s.peek() orelse return error.InvalidJsonSchema;
            if (sep == ',') {
                s.pos += 1;
            } else if (sep == '}') {
                s.pos += 1;
                break;
            } else return error.InvalidJsonSchema;
        }
    }

    fn parseDefsMap(self: *SchemaCompiler, defs_json: []const u8) CompileError!void {
        var s = SchemaJsonScanner{ .src = defs_json };
        try s.expect('{');
        if (s.peek() == '}') return;
        while (true) {
            const name_q = try s.captureQuotedString();
            try s.expect(':');
            const val_slice = try s.captureValue(2);
            if (self.def_count >= MAX_DEFS) return error.RuleCapacityExceeded;
            self.defs[self.def_count] = .{
                .name_quoted = name_q,
                .schema_json = val_slice,
                .rule_id = INVALID_RULE,
            };
            self.def_count += 1;
            const sep = s.peek() orelse return error.InvalidJsonSchema;
            if (sep == ',') {
                s.pos += 1;
            } else if (sep == '}') {
                s.pos += 1;
                break;
            } else return error.InvalidJsonSchema;
        }
    }

    fn resolveRef(self: *SchemaCompiler, ref_str: []const u8, depth: usize) CompileError!u16 {
        const name = if (std.mem.startsWith(u8, ref_str, "#/$defs/"))
            ref_str["#/$defs/".len..]
        else if (std.mem.startsWith(u8, ref_str, "#/definitions/"))
            ref_str["#/definitions/".len..]
        else
            return error.UnknownSchemaRef;

        for (self.defs[0..self.def_count]) |*d| {
            var nbuf: [128]u8 = undefined;
            const dname = try unescapeJsonToken(d.name_quoted, &nbuf);
            if (std.mem.eql(u8, dname, name)) {
                if (d.rule_id != INVALID_RULE) return d.rule_id;
                // Allocate rule ID upfront so recursive `$ref`s bind cleanly!
                const r = try self.prog.allocRule();
                d.rule_id = r;
                try self.compileSchemaIntoRule(r, d.schema_json, depth + 1);
                return r;
            }
        }
        return error.UnknownSchemaRef;
    }

    fn compileSchemaNode(self: *SchemaCompiler, schema_json: []const u8, depth: usize) CompileError!u16 {
        const r = try self.prog.allocRule();
        try self.compileSchemaIntoRule(r, schema_json, depth);
        return r;
    }

    fn compileSchemaIntoRule(self: *SchemaCompiler, rule_id: u16, schema_json: []const u8, depth: usize) CompileError!void {
        if (depth > MAX_SCHEMA_DEPTH) return error.NestingDepthExceeded;
        var s = SchemaJsonScanner{ .src = schema_json };
        const first = s.peek() orelse return error.InvalidJsonSchema;

        // Boolean JSON Schema (`true` = any JSON value, `false` = unsatisfiable).
        if (first == 't' or first == 'f') {
            const allow = try s.readBool();
            if (!allow) return error.InvalidJsonSchema;
            const end_pc = try self.prog.emitInst(.{ .kind = .end });
            self.prog.rule_entries[rule_id] = try self.prog.emitInst(.{
                .kind = .rule_ref,
                .arg = self.base.any_value,
                .next = end_pc,
            });
            return;
        }

        try s.expect('{');

        var type_slice: ?[]const u8 = null;
        var props_slice: ?[]const u8 = null;
        var required_slice: ?[]const u8 = null;
        var items_slice: ?[]const u8 = null;
        var prefix_items_slice: ?[]const u8 = null;
        var enum_slice: ?[]const u8 = null;
        var const_slice: ?[]const u8 = null;
        var any_of_slice: ?[]const u8 = null;
        var ref_buf: [128]u8 = undefined;
        var ref_str: ?[]const u8 = null;
        var additional_props_bool: ?bool = null;
        var additional_props_schema: ?[]const u8 = null;
        var min_items: u32 = 0;
        var max_items: ?u32 = null;
        var min_length: u32 = 0;
        var max_length: ?u32 = null;
        var nullable_flag: bool = false;

        if (s.peek() != '}') {
            while (true) {
                var kbuf: [64]u8 = undefined;
                const key = s.readUnescapedString(&kbuf) catch |err| switch (err) {
                    error.ProgramCapacityExceeded => blk: {
                        _ = try s.captureValue(depth + 1);
                        break :blk "";
                    },
                    else => return err,
                };
                try s.expect(':');

                if (std.mem.eql(u8, key, "type")) {
                    type_slice = try s.captureValue(depth + 1);
                } else if (std.mem.eql(u8, key, "properties")) {
                    props_slice = try s.captureValue(depth + 1);
                } else if (std.mem.eql(u8, key, "required")) {
                    required_slice = try s.captureValue(depth + 1);
                } else if (std.mem.eql(u8, key, "additionalProperties")) {
                    const ap = try s.captureValue(depth + 1);
                    if (std.mem.eql(u8, ap, "false")) {
                        additional_props_bool = false;
                    } else if (std.mem.eql(u8, ap, "true")) {
                        additional_props_bool = true;
                    } else if (ap.len > 0 and ap[0] == '{') {
                        additional_props_schema = ap;
                    } else return error.InvalidJsonSchema;
                } else if (std.mem.eql(u8, key, "items")) {
                    items_slice = try s.captureValue(depth + 1);
                } else if (std.mem.eql(u8, key, "prefixItems")) {
                    prefix_items_slice = try s.captureValue(depth + 1);
                } else if (std.mem.eql(u8, key, "minItems")) {
                    min_items = try s.readU32();
                } else if (std.mem.eql(u8, key, "maxItems")) {
                    max_items = try s.readU32();
                } else if (std.mem.eql(u8, key, "minLength")) {
                    min_length = try s.readU32();
                } else if (std.mem.eql(u8, key, "maxLength")) {
                    max_length = try s.readU32();
                } else if (std.mem.eql(u8, key, "enum")) {
                    enum_slice = try s.captureValue(depth + 1);
                } else if (std.mem.eql(u8, key, "const")) {
                    const_slice = try s.captureValue(depth + 1);
                } else if (std.mem.eql(u8, key, "anyOf") or std.mem.eql(u8, key, "oneOf")) {
                    any_of_slice = try s.captureValue(depth + 1);
                } else if (std.mem.eql(u8, key, "$ref")) {
                    ref_str = try s.readUnescapedString(&ref_buf);
                } else if (std.mem.eql(u8, key, "nullable")) {
                    nullable_flag = try s.readBool();
                } else {
                    _ = try s.captureValue(depth + 1);
                }

                const sep = s.peek() orelse return error.InvalidJsonSchema;
                if (sep == ',') {
                    s.pos += 1;
                } else if (sep == '}') {
                    s.pos += 1;
                    break;
                } else return error.InvalidJsonSchema;
            }
        } else {
            s.pos += 1;
        }

        const end_pc = try self.prog.emitInst(.{ .kind = .end });

        // 1. `$ref`
        if (ref_str) |rf| {
            const target = try self.resolveRef(rf, depth);
            var entry = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = target, .next = end_pc });
            if (nullable_flag) {
                const n_pc = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.null_lit, .next = end_pc });
                entry = try self.prog.emitInst(.{ .kind = .branch, .arg = entry, .next = n_pc });
            }
            self.prog.rule_entries[rule_id] = entry;
            return;
        }

        // 2. `const`
        if (const_slice) |cs_lit| {
            const trail_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = end_pc });
            self.prog.rule_entries[rule_id] = try emitCanonicalJsonValueLiteral(self.prog, cs_lit, trail_ws);
            return;
        }

        // 3. `enum`
        if (enum_slice) |es| {
            self.prog.rule_entries[rule_id] = try self.compileEnumAlternatives(es, end_pc);
            return;
        }

        // 4. `anyOf` / `oneOf`
        if (any_of_slice) |ao| {
            var entry = try self.compileSubschemaUnion(ao, end_pc, depth);
            if (nullable_flag) {
                const n_pc = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.null_lit, .next = end_pc });
                entry = try self.prog.emitInst(.{ .kind = .branch, .arg = entry, .next = n_pc });
            }
            self.prog.rule_entries[rule_id] = entry;
            return;
        }

        // 5. Infer or parse `"type"` (string or array of type strings e.g. `["string", "null"]`).
        var type_mask: u8 = 0;
        const T_OBJECT: u8 = 1 << 0;
        const T_ARRAY: u8 = 1 << 1;
        const T_STRING: u8 = 1 << 2;
        const T_NUMBER: u8 = 1 << 3;
        const T_INTEGER: u8 = 1 << 4;
        const T_BOOLEAN: u8 = 1 << 5;
        const T_NULL: u8 = 1 << 6;

        if (type_slice) |ts| {
            if (ts.len > 0 and ts[0] == '"') {
                var tbuf: [32]u8 = undefined;
                const tname = try unescapeJsonToken(ts, &tbuf);
                type_mask |= try parseJsonTypeFlag(tname);
            } else if (ts.len > 0 and ts[0] == '[') {
                var ts_scan = SchemaJsonScanner{ .src = ts };
                try ts_scan.expect('[');
                if (ts_scan.peek() == ']') return error.InvalidJsonSchema;
                while (true) {
                    var tbuf: [32]u8 = undefined;
                    const tname = try ts_scan.readUnescapedString(&tbuf);
                    type_mask |= try parseJsonTypeFlag(tname);
                    const sep = ts_scan.peek() orelse return error.InvalidJsonSchema;
                    if (sep == ',') {
                        ts_scan.pos += 1;
                    } else if (sep == ']') {
                        ts_scan.pos += 1;
                        break;
                    } else return error.InvalidJsonSchema;
                }
            } else return error.InvalidJsonSchema;
        } else {
            if (props_slice != null or required_slice != null or additional_props_bool != null or additional_props_schema != null) {
                type_mask |= T_OBJECT;
            } else if (items_slice != null or prefix_items_slice != null) {
                type_mask |= T_ARRAY;
            } else {
                // Unconstrained schema `{}` accepts any valid JSON value.
                self.prog.rule_entries[rule_id] = try self.prog.emitInst(.{
                    .kind = .rule_ref,
                    .arg = self.base.any_value,
                    .next = end_pc,
                });
                return;
            }
        }
        if (nullable_flag) type_mask |= T_NULL;

        var alts: [7]u16 = undefined;
        var alt_count: usize = 0;

        if ((type_mask & T_OBJECT) != 0) {
            const obj_entry = try self.compileObjectBody(
                props_slice,
                required_slice,
                additional_props_bool,
                additional_props_schema,
                end_pc,
                depth,
            );
            alts[alt_count] = obj_entry;
            alt_count += 1;
        }
        if ((type_mask & T_ARRAY) != 0) {
            const arr_entry = try self.compileArrayBody(
                items_slice,
                prefix_items_slice,
                min_items,
                max_items,
                end_pc,
                depth,
            );
            alts[alt_count] = arr_entry;
            alt_count += 1;
        }
        if ((type_mask & T_STRING) != 0) {
            const str_entry = try self.compileStringBody(min_length, max_length, end_pc);
            alts[alt_count] = str_entry;
            alt_count += 1;
        }
        if ((type_mask & T_NUMBER) != 0) {
            alts[alt_count] = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.number, .next = end_pc });
            alt_count += 1;
        } else if ((type_mask & T_INTEGER) != 0) {
            alts[alt_count] = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.integer, .next = end_pc });
            alt_count += 1;
        }
        if ((type_mask & T_BOOLEAN) != 0) {
            alts[alt_count] = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.boolean, .next = end_pc });
            alt_count += 1;
        }
        if ((type_mask & T_NULL) != 0) {
            alts[alt_count] = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.null_lit, .next = end_pc });
            alt_count += 1;
        }

        if (alt_count == 0) return error.InvalidJsonSchema;
        var combined = alts[alt_count - 1];
        var idx = alt_count - 1;
        while (idx > 0) {
            idx -= 1;
            combined = try self.prog.emitInst(.{ .kind = .branch, .arg = alts[idx], .next = combined });
        }
        self.prog.rule_entries[rule_id] = combined;
    }

    fn compileStringBody(self: *SchemaCompiler, min_len: u32, max_len: ?u32, end_pc: u16) CompileError!u16 {
        if (min_len == 0 and max_len == null) {
            return self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.string, .next = end_pc });
        }
        const capped_min = @min(min_len, 32);
        if (max_len) |mx| {
            if (mx < min_len) return error.InvalidJsonSchema;
            if (mx <= 32) {
                const trail_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = end_pc });
                const close_q = try self.prog.emitInst(.{ .kind = .byte, .arg = '"', .next = trail_ws });
                var cur_pc = close_q;
                const opt_extra = mx - capped_min;
                var o: u32 = 0;
                while (o < opt_extra) : (o += 1) {
                    const ch_pc = try emitJsonStringChar(self.prog, cur_pc);
                    cur_pc = try self.prog.emitInst(.{ .kind = .branch, .arg = ch_pc, .next = close_q });
                }
                var req: u32 = 0;
                while (req < capped_min) : (req += 1) {
                    cur_pc = try emitJsonStringChar(self.prog, cur_pc);
                }
                return self.prog.emitInst(.{ .kind = .byte, .arg = '"', .next = cur_pc });
            }
        }
        // Unbounded max with `min_len >= 1`: emit `capped_min` required chars then star loop.
        const trail_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = end_pc });
        const close_q = try self.prog.emitInst(.{ .kind = .byte, .arg = '"', .next = trail_ws });
        const loop_br = try self.prog.emitInst(.{ .kind = .branch, .arg = 0, .next = close_q });
        const loop_ch = try emitJsonStringChar(self.prog, loop_br);
        self.prog.insts[loop_br].arg = loop_ch;
        var cur_pc = loop_br;
        var req: u32 = 0;
        while (req < capped_min) : (req += 1) {
            cur_pc = try emitJsonStringChar(self.prog, cur_pc);
        }
        return self.prog.emitInst(.{ .kind = .byte, .arg = '"', .next = cur_pc });
    }

    fn compileEnumAlternatives(self: *SchemaCompiler, enum_json: []const u8, end_pc: u16) CompileError!u16 {
        var s = SchemaJsonScanner{ .src = enum_json };
        try s.expect('[');
        if (s.peek() == ']') return error.InvalidJsonSchema;

        const trail_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = end_pc });
        var alts: [64]u16 = undefined;
        var count: usize = 0;

        while (true) {
            if (count >= alts.len) return error.ProgramCapacityExceeded;
            const lit = try s.captureValue(2);
            alts[count] = try emitCanonicalJsonValueLiteral(self.prog, lit, trail_ws);
            count += 1;

            const sep = s.peek() orelse return error.InvalidJsonSchema;
            if (sep == ',') {
                s.pos += 1;
            } else if (sep == ']') {
                s.pos += 1;
                break;
            } else return error.InvalidJsonSchema;
        }

        var cur = alts[count - 1];
        var idx = count - 1;
        while (idx > 0) {
            idx -= 1;
            cur = try self.prog.emitInst(.{ .kind = .branch, .arg = alts[idx], .next = cur });
        }
        return cur;
    }

    fn compileSubschemaUnion(self: *SchemaCompiler, arr_json: []const u8, end_pc: u16, depth: usize) CompileError!u16 {
        var s = SchemaJsonScanner{ .src = arr_json };
        try s.expect('[');
        if (s.peek() == ']') return error.InvalidJsonSchema;

        var alts: [32]u16 = undefined;
        var count: usize = 0;
        while (true) {
            if (count >= alts.len) return error.ProgramCapacityExceeded;
            const sub_json = try s.captureValue(depth + 1);
            const sub_rule = try self.compileSchemaNode(sub_json, depth + 1);
            alts[count] = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = sub_rule, .next = end_pc });
            count += 1;

            const sep = s.peek() orelse return error.InvalidJsonSchema;
            if (sep == ',') {
                s.pos += 1;
            } else if (sep == ']') {
                s.pos += 1;
                break;
            } else return error.InvalidJsonSchema;
        }

        var cur = alts[count - 1];
        var idx = count - 1;
        while (idx > 0) {
            idx -= 1;
            cur = try self.prog.emitInst(.{ .kind = .branch, .arg = alts[idx], .next = cur });
        }
        return cur;
    }

    fn compileArrayBody(
        self: *SchemaCompiler,
        items_slice: ?[]const u8,
        prefix_items_slice: ?[]const u8,
        min_items: u32,
        max_items: ?u32,
        end_pc: u16,
        depth: usize,
    ) CompileError!u16 {
        if (max_items) |mx| {
            if (mx < min_items) return error.InvalidJsonSchema;
        }
        if (items_slice == null and prefix_items_slice == null and min_items == 0 and max_items == null) {
            return self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.any_array, .next = end_pc });
        }

        const trail_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = end_pc });
        const close_br = try self.prog.emitInst(.{ .kind = .byte, .arg = ']', .next = trail_ws });

        // Tuple / prefixItems support
        if (prefix_items_slice) |pi_json| {
            var ps = SchemaJsonScanner{ .src = pi_json };
            try ps.expect('[');
            var item_rules: [32]u16 = undefined;
            var pcount: usize = 0;
            if (ps.peek() != ']') {
                while (true) {
                    if (pcount >= item_rules.len) return error.ProgramCapacityExceeded;
                    const sub = try ps.captureValue(depth + 1);
                    item_rules[pcount] = try self.compileSchemaNode(sub, depth + 1);
                    pcount += 1;
                    const sep = ps.peek() orelse return error.InvalidJsonSchema;
                    if (sep == ',') {
                        ps.pos += 1;
                    } else if (sep == ']') {
                        ps.pos += 1;
                        break;
                    } else return error.InvalidJsonSchema;
                }
            } else {
                ps.pos += 1;
            }
            if (pcount == 0) {
                const open_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = close_br });
                return self.prog.emitInst(.{ .kind = .byte, .arg = '[', .next = open_ws });
            }
            var cur = close_br;
            var k = pcount;
            while (k > 0) {
                k -= 1;
                cur = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = item_rules[k], .next = cur });
                if (k > 0) {
                    cur = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = cur });
                    cur = try self.prog.emitInst(.{ .kind = .byte, .arg = ',', .next = cur });
                }
            }
            const open_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = cur });
            return self.prog.emitInst(.{ .kind = .byte, .arg = '[', .next = open_ws });
        }

        const item_rule: u16 = if (items_slice) |is|
            try self.compileSchemaNode(is, depth + 1)
        else
            self.base.any_value;

        const capped_min = @min(min_items, 16);
        if (max_items) |mx| {
            if (mx == 0) {
                const open_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = close_br });
                return self.prog.emitInst(.{ .kind = .byte, .arg = '[', .next = open_ws });
            }
            if (mx <= 16) {
                // Exact bounded count `[min_items .. mx]`
                var cur = close_br;
                const opt_count = mx - capped_min;
                var o: u32 = 0;
                while (o < opt_count) : (o += 1) {
                    const elem_pc = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = item_rule, .next = cur });
                    if (capped_min > 0 or o + 1 < opt_count) {
                        const c_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = elem_pc });
                        const c_pc = try self.prog.emitInst(.{ .kind = .byte, .arg = ',', .next = c_ws });
                        cur = try self.prog.emitInst(.{ .kind = .branch, .arg = c_pc, .next = close_br });
                    } else {
                        cur = try self.prog.emitInst(.{ .kind = .branch, .arg = elem_pc, .next = close_br });
                    }
                }
                if (capped_min > 0) {
                    var r: u32 = capped_min;
                    while (r > 0) {
                        r -= 1;
                        cur = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = item_rule, .next = cur });
                        if (r > 0) {
                            cur = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = cur });
                            cur = try self.prog.emitInst(.{ .kind = .byte, .arg = ',', .next = cur });
                        }
                    }
                }
                const open_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = cur });
                return self.prog.emitInst(.{ .kind = .byte, .arg = '[', .next = open_ws });
            }
        }

        // General unbounded tail `(',' ws item)*`
        const tail_loop = try self.prog.emitInst(.{ .kind = .branch, .arg = 0, .next = close_br });
        const tail_elem = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = item_rule, .next = tail_loop });
        const tail_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = tail_elem });
        const tail_comma = try self.prog.emitInst(.{ .kind = .byte, .arg = ',', .next = tail_ws });
        self.prog.insts[tail_loop].arg = tail_comma;

        if (capped_min == 0) {
            const first_elem = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = item_rule, .next = tail_loop });
            const opt_first = try self.prog.emitInst(.{ .kind = .branch, .arg = first_elem, .next = close_br });
            const open_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = opt_first });
            return self.prog.emitInst(.{ .kind = .byte, .arg = '[', .next = open_ws });
        } else {
            var cur = tail_loop;
            var r: u32 = capped_min;
            while (r > 0) {
                r -= 1;
                cur = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = item_rule, .next = cur });
                if (r > 0) {
                    cur = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = cur });
                    cur = try self.prog.emitInst(.{ .kind = .byte, .arg = ',', .next = cur });
                }
            }
            const open_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = cur });
            return self.prog.emitInst(.{ .kind = .byte, .arg = '[', .next = open_ws });
        }
    }

    fn compileObjectBody(
        self: *SchemaCompiler,
        props_slice: ?[]const u8,
        required_slice: ?[]const u8,
        additional_props_bool: ?bool,
        additional_props_schema: ?[]const u8,
        end_pc: u16,
        depth: usize,
    ) CompileError!u16 {
        const PropSpec = struct {
            key_quoted: []const u8,
            val_rule: u16,
            required: bool,
        };

        var props: [MAX_OBJECT_PROPS]PropSpec = undefined;
        var prop_count: usize = 0;

        var req_names: [MAX_OBJECT_PROPS][]const u8 = undefined;
        var req_count: usize = 0;
        if (required_slice) |rs| {
            var rscan = SchemaJsonScanner{ .src = rs };
            try rscan.expect('[');
            if (rscan.peek() != ']') {
                while (true) {
                    if (req_count >= MAX_OBJECT_PROPS) return error.TooManyProperties;
                    req_names[req_count] = try rscan.captureQuotedString();
                    req_count += 1;
                    const sep = rscan.peek() orelse return error.InvalidJsonSchema;
                    if (sep == ',') {
                        rscan.pos += 1;
                    } else if (sep == ']') {
                        rscan.pos += 1;
                        break;
                    } else return error.InvalidJsonSchema;
                }
            } else {
                rscan.pos += 1;
            }
        }

        if (props_slice) |ps| {
            var pscan = SchemaJsonScanner{ .src = ps };
            try pscan.expect('{');
            if (pscan.peek() != '}') {
                while (true) {
                    if (prop_count >= MAX_OBJECT_PROPS) return error.TooManyProperties;
                    const k_quoted = try pscan.captureQuotedString();
                    try pscan.expect(':');
                    const v_schema = try pscan.captureValue(depth + 1);
                    const v_rule = try self.compileSchemaNode(v_schema, depth + 1);

                    var is_req = false;
                    var k_ubuf: [128]u8 = undefined;
                    const k_plain = try unescapeJsonToken(k_quoted, &k_ubuf);
                    for (req_names[0..req_count]) |rq| {
                        var r_ubuf: [128]u8 = undefined;
                        const r_plain = try unescapeJsonToken(rq, &r_ubuf);
                        if (std.mem.eql(u8, k_plain, r_plain)) {
                            is_req = true;
                            break;
                        }
                    }

                    props[prop_count] = .{
                        .key_quoted = k_quoted,
                        .val_rule = v_rule,
                        .required = is_req,
                    };
                    prop_count += 1;

                    const sep = pscan.peek() orelse return error.InvalidJsonSchema;
                    if (sep == ',') {
                        pscan.pos += 1;
                    } else if (sep == '}') {
                        pscan.pos += 1;
                        break;
                    } else return error.InvalidJsonSchema;
                }
            } else {
                pscan.pos += 1;
            }
        }

        // Also add any required keys that were not listed in `properties` (mapped to `any_value`).
        for (req_names[0..req_count]) |rq| {
            var r_ubuf: [128]u8 = undefined;
            const r_plain = try unescapeJsonToken(rq, &r_ubuf);
            var exists = false;
            for (props[0..prop_count]) |p| {
                var k_ubuf: [128]u8 = undefined;
                const k_plain = try unescapeJsonToken(p.key_quoted, &k_ubuf);
                if (std.mem.eql(u8, k_plain, r_plain)) {
                    exists = true;
                    break;
                }
            }
            if (!exists) {
                if (prop_count >= MAX_OBJECT_PROPS) return error.TooManyProperties;
                props[prop_count] = .{
                    .key_quoted = rq,
                    .val_rule = self.base.any_value,
                    .required = true,
                };
                prop_count += 1;
            }
        }

        const allow_additional = (additional_props_bool == true) or
            (additional_props_schema != null) or
            (prop_count == 0 and additional_props_bool == null);

        if (prop_count == 0 and allow_additional and additional_props_schema == null) {
            return self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.any_object, .next = end_pc });
        }

        const trail_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = end_pc });
        const close_brace = try self.prog.emitInst(.{ .kind = .byte, .arg = '}', .next = trail_ws });

        // Optional `additionalProperties` tail after known properties.
        var tail_after_last_prop: u16 = close_brace;
        var empty_additional_start: ?u16 = null;
        if (allow_additional) {
            const add_val_rule: u16 = if (additional_props_schema) |aps|
                try self.compileSchemaNode(aps, depth + 1)
            else
                self.base.any_value;

            const add_loop = try self.prog.emitInst(.{ .kind = .branch, .arg = 0, .next = close_brace });
            const add_v = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = add_val_rule, .next = add_loop });
            const add_c_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = add_v });
            const add_colon = try self.prog.emitInst(.{ .kind = .byte, .arg = ':', .next = add_c_ws });
            const add_k = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.string, .next = add_colon });
            const add_comma_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = add_k });
            const add_comma = try self.prog.emitInst(.{ .kind = .byte, .arg = ',', .next = add_comma_ws });
            self.prog.insts[add_loop].arg = add_comma;

            tail_after_last_prop = add_loop;
            empty_additional_start = add_k;
        }

        if (prop_count == 0) {
            // `additionalProperties: false` with 0 properties => empty object `{}`!
            if (empty_additional_start) |eas| {
                const opt_add = try self.prog.emitInst(.{ .kind = .branch, .arg = eas, .next = close_brace });
                const open_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = opt_add });
                return self.prog.emitInst(.{ .kind = .byte, .arg = '{', .next = open_ws });
            } else {
                const open_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = close_brace });
                return self.prog.emitInst(.{ .kind = .byte, .arg = '{', .next = open_ws });
            }
        }

        // Build exact schema-ordered DAG for required + optional properties!
        // `after_emit[i]`: continuation PC right after property `i`'s value has been emitted
        //                  (at least one property has now been emitted, so any next prop `j > i` needs `,`).
        // `start_prop_no_comma[i]`: emits `"key_i" ws ':' ws val_i -> after_emit[i]`.
        // `start_prop_with_comma[i]`: emits `',' ws "key_i" ws ':' ws val_i -> after_emit[i]`.
        var start_no_comma: [MAX_OBJECT_PROPS]u16 = undefined;
        var start_with_comma: [MAX_OBJECT_PROPS]u16 = undefined;

        // Backward pass from `i = prop_count - 1` down to `0`:
        // `after_nonempty_chain` represents the continuation from index `i + 1` when at least one
        // earlier property was already emitted (`','` required before the next emitted property).
        var after_nonempty_chain: u16 = tail_after_last_prop;

        var idx = prop_count;
        while (idx > 0) {
            idx -= 1;
            const p = props[idx];
            const val_pc = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = p.val_rule, .next = after_nonempty_chain });
            const colon_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = val_pc });
            const colon = try self.prog.emitInst(.{ .kind = .byte, .arg = ':', .next = colon_ws });
            const key_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = colon });
            const key_lit = try emitLiteral(self.prog, p.key_quoted, key_ws);
            start_no_comma[idx] = key_lit;

            const c_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = key_lit });
            start_with_comma[idx] = try self.prog.emitInst(.{ .kind = .byte, .arg = ',', .next = c_ws });

            if (p.required) {
                after_nonempty_chain = start_with_comma[idx];
            } else {
                after_nonempty_chain = try self.prog.emitInst(.{
                    .kind = .branch,
                    .arg = start_with_comma[idx],
                    .next = after_nonempty_chain,
                });
            }
        }

        // Now build the entry chain when NO property has been emitted yet (`first` property has NO leading comma!):
        var first_chain: u16 = if (empty_additional_start) |eas|
            try self.prog.emitInst(.{ .kind = .branch, .arg = eas, .next = close_brace })
        else
            close_brace;

        idx = prop_count;
        while (idx > 0) {
            idx -= 1;
            if (props[idx].required) {
                first_chain = start_no_comma[idx];
            } else {
                first_chain = try self.prog.emitInst(.{
                    .kind = .branch,
                    .arg = start_no_comma[idx],
                    .next = first_chain,
                });
            }
        }

        const open_ws = try self.prog.emitInst(.{ .kind = .rule_ref, .arg = self.base.ws, .next = first_chain });
        return self.prog.emitInst(.{ .kind = .byte, .arg = '{', .next = open_ws });
    }
};

fn parseJsonTypeFlag(tname: []const u8) CompileError!u8 {
    if (std.mem.eql(u8, tname, "object")) return 1 << 0;
    if (std.mem.eql(u8, tname, "array")) return 1 << 1;
    if (std.mem.eql(u8, tname, "string")) return 1 << 2;
    if (std.mem.eql(u8, tname, "number")) return 1 << 3;
    if (std.mem.eql(u8, tname, "integer")) return 1 << 4;
    if (std.mem.eql(u8, tname, "boolean")) return 1 << 5;
    if (std.mem.eql(u8, tname, "null")) return 1 << 6;
    return error.InvalidJsonSchema;
}

/// Emits a JSON literal (`"str"`, `123`, `true`, `false`, `null`) normalized with no internal ws.
fn emitCanonicalJsonValueLiteral(prog: *GrammarProgram, raw_json_lit: []const u8, after_pc: u16) CompileError!u16 {
    const trimmed = std.mem.trim(u8, raw_json_lit, " \t\r\n");
    if (trimmed.len == 0) return error.InvalidJsonSchema;
    return emitLiteral(prog, trimmed, after_pc);
}

/// Compiles a JSON Schema (`strict: true` structured output or tool argument schema)
/// into `prog` with zero heap allocation.
pub fn compileJsonSchema(prog: *GrammarProgram, schema_json: []const u8) CompileError!void {
    return compileJsonSchemaWithEnvelope(prog, schema_json, .{});
}

pub fn compileJsonSchemaWithEnvelope(
    prog: *GrammarProgram,
    schema_json: []const u8,
    env: StructuredEnvelopeOpts,
) CompileError!void {
    const trimmed = std.mem.trim(u8, schema_json, " \t\r\n");
    if (trimmed.len == 0) return error.EmptyGrammar;

    prog.reset();
    const base = try buildJsonBaseRules(prog);
    var compiler = SchemaCompiler{
        .prog = prog,
        .base = base,
    };
    try compiler.collectRootDefs(trimmed);
    const val_rule = try compiler.compileSchemaNode(trimmed, 0);

    // Ensure full input is consumed cleanly ( scanner rejects trailing garbage in schema_json ).
    var chk = SchemaJsonScanner{ .src = trimmed };
    _ = try chk.captureValue(0);
    if (chk.peek() != null) return error.InvalidJsonSchema;

    const r_root = try prog.allocRule();
    const end_pc = try prog.emitInst(.{ .kind = .end });
    const after_val = if (env.content_suffix.len > 0) blk: {
        const sfx = try emitLiteral(prog, env.content_suffix, end_pc);
        break :blk try prog.emitInst(.{ .kind = .branch, .arg = sfx, .next = end_pc });
    } else end_pc;
    const body_call = try prog.emitInst(.{ .kind = .rule_ref, .arg = val_rule, .next = after_val });
    const json_entry = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = body_call });
    const with_pfx = if (env.content_prefix.len > 0) blk: {
        const pfx = try emitLiteral(prog, env.content_prefix, json_entry);
        break :blk try prog.emitInst(.{ .kind = .branch, .arg = pfx, .next = json_entry });
    } else json_entry;
    const with_think = try emitThinkingPrefixChain(
        prog,
        base.ws,
        env.thinking_mode,
        env.think_open,
        env.think_close,
        with_pfx,
    );
    const root_entry = if (env.thinking_mode == .already_in_think)
        with_think
    else
        try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = with_think });
    prog.rule_entries[r_root] = root_entry;
    prog.root_rule = r_root;
    prog.finalizeSelfLoops();
}

/// Descriptor for compiling OpenAI / Anthropic strict tool-call envelopes (`<tool_call>...</tool_call>`).
pub const ToolSchemaSpec = struct {
    name: []const u8,
    /// Raw JSON Schema object for `parameters` (OpenAI) or `input_schema` (Anthropic).
    parameters_json: []const u8 = "{\"type\":\"object\"}",
};

fn compileHy4XmlToolArgs(
    compiler: *SchemaCompiler,
    p_json: []const u8,
    cs_non_lt: u16,
    after_pc: u16,
) CompileError!u16 {
    var scan = SchemaJsonScanner{ .src = p_json };
    if (scan.peek() != '{') return after_pc;
    scan.pos += 1;
    var props_slice: ?[]const u8 = null;
    var required_slice: ?[]const u8 = null;
    if (scan.peek() != '}') {
        while (true) {
            const k_quoted = try scan.captureQuotedString();
            try scan.expect(':');
            const v_slice = try scan.captureValue(1);
            var kub: [128]u8 = undefined;
            const k_plain = try unescapeJsonToken(k_quoted, &kub);
            if (std.mem.eql(u8, k_plain, "properties")) {
                props_slice = v_slice;
            } else if (std.mem.eql(u8, k_plain, "required")) {
                required_slice = v_slice;
            }
            const sep = scan.peek() orelse return error.InvalidJsonSchema;
            if (sep == ',') {
                scan.pos += 1;
            } else if (sep == '}') {
                scan.pos += 1;
                break;
            } else return error.InvalidJsonSchema;
        }
    }

    var req_names: [MAX_OBJECT_PROPS][]const u8 = undefined;
    var req_count: usize = 0;
    if (required_slice) |rs| {
        var rscan = SchemaJsonScanner{ .src = rs };
        try rscan.expect('[');
        if (rscan.peek() != ']') {
            while (true) {
                if (req_count >= MAX_OBJECT_PROPS) return error.TooManyProperties;
                req_names[req_count] = try rscan.captureQuotedString();
                req_count += 1;
                const sep = rscan.peek() orelse return error.InvalidJsonSchema;
                if (sep == ',') {
                    rscan.pos += 1;
                } else if (sep == ']') {
                    rscan.pos += 1;
                    break;
                } else return error.InvalidJsonSchema;
            }
        }
    }

    const Hy4Prop = struct {
        key_quoted: []const u8,
        v_schema: []const u8,
        val_rule: u16,
        allow_raw_str: bool,
        required: bool,
    };
    var props: [MAX_OBJECT_PROPS]Hy4Prop = undefined;
    var prop_count: usize = 0;
    if (props_slice) |ps| {
        var pscan = SchemaJsonScanner{ .src = ps };
        try pscan.expect('{');
        if (pscan.peek() != '}') {
            while (true) {
                if (prop_count >= MAX_OBJECT_PROPS) return error.TooManyProperties;
                const kq = try pscan.captureQuotedString();
                try pscan.expect(':');
                const vs = try pscan.captureValue(2);
                const vr = try compiler.compileSchemaNode(vs, 1);
                var kub: [128]u8 = undefined;
                const kp = try unescapeJsonToken(kq, &kub);
                var is_req = false;
                for (req_names[0..req_count]) |rq| {
                    var rub: [128]u8 = undefined;
                    const rp = try unescapeJsonToken(rq, &rub);
                    if (std.mem.eql(u8, kp, rp)) {
                        is_req = true;
                        break;
                    }
                }
                const allow_raw_str = (std.mem.indexOf(u8, vs, "\"string\"") != null and std.mem.indexOf(u8, vs, "\"enum\"") == null);
                props[prop_count] = .{
                    .key_quoted = kq,
                    .v_schema = vs,
                    .val_rule = vr,
                    .allow_raw_str = allow_raw_str,
                    .required = is_req,
                };
                prop_count += 1;
                const sep = pscan.peek() orelse return error.InvalidJsonSchema;
                if (sep == ',') {
                    pscan.pos += 1;
                } else if (sep == '}') {
                    pscan.pos += 1;
                    break;
                } else return error.InvalidJsonSchema;
            }
        }
    }

    // If schema has no fixed properties, allow zero or more generic `<arg_key:opensource>...<arg_value:opensource>...` pairs.
    if (prop_count == 0) {
        const loop_br = try compiler.prog.emitInst(.{ .kind = .branch, .arg = 0, .next = after_pc });
        const v_close = try emitLiteral(compiler.prog, "</arg_value:opensource>", loop_br);
        const v_loop = try compiler.prog.emitInst(.{ .kind = .branch, .arg = 0, .next = v_close });
        const v_ch = try compiler.prog.emitInst(.{ .kind = .charset, .arg = cs_non_lt, .next = v_loop });
        compiler.prog.insts[v_loop].arg = v_ch;
        const v_open = try emitLiteral(compiler.prog, "<arg_value:opensource>", v_loop);
        const k_close = try emitLiteral(compiler.prog, "</arg_key:opensource>", v_open);
        const k_loop = try compiler.prog.emitInst(.{ .kind = .branch, .arg = 0, .next = k_close });
        const k_ch = try compiler.prog.emitInst(.{ .kind = .charset, .arg = cs_non_lt, .next = k_loop });
        compiler.prog.insts[k_loop].arg = k_ch;
        const k_ch1 = try compiler.prog.emitInst(.{ .kind = .charset, .arg = cs_non_lt, .next = k_loop });
        const k_open = try emitLiteral(compiler.prog, "<arg_key:opensource>", k_ch1);
        compiler.prog.insts[loop_br].arg = k_open;
        return loop_br;
    }

    var cur_chain = after_pc;
    var idx = prop_count;
    while (idx > 0) {
        idx -= 1;
        const p = props[idx];
        var kub: [128]u8 = undefined;
        const k_plain = try unescapeJsonToken(p.key_quoted, &kub);
        const val_close = try emitLiteral(compiler.prog, "</arg_value:opensource>", cur_chain);
        var val_entry = try compiler.prog.emitInst(.{ .kind = .rule_ref, .arg = p.val_rule, .next = val_close });
        if (p.allow_raw_str) {
            const raw_loop = try compiler.prog.emitInst(.{ .kind = .branch, .arg = 0, .next = val_close });
            const raw_ch = try compiler.prog.emitInst(.{ .kind = .charset, .arg = cs_non_lt, .next = raw_loop });
            compiler.prog.insts[raw_loop].arg = raw_ch;
            val_entry = try compiler.prog.emitInst(.{ .kind = .branch, .arg = raw_loop, .next = val_entry });
        }
        const val_open = try emitLiteral(compiler.prog, "<arg_value:opensource>", val_entry);
        const key_close = try emitLiteral(compiler.prog, "</arg_key:opensource>", val_open);
        const key_lit = try emitLiteral(compiler.prog, k_plain, key_close);
        const key_open = try emitLiteral(compiler.prog, "<arg_key:opensource>", key_lit);
        cur_chain = if (p.required)
            key_open
        else
            try compiler.prog.emitInst(.{ .kind = .branch, .arg = key_open, .next = cur_chain });
    }
    return cur_chain;
}

/// Compiles one or more strict tool specifications into a Qwen3 `<tool_call>` envelope grammar:
/// `ws ("<think>" [^<]* "</think>" ws)? "<tool_call>" ws '{"name":' ws '"<tool>"' ws ',"arguments":' ws <schema> '}' ws "</tool_call>" (ws "<tool_call>" ...)* ws`
pub fn compileStrictToolCalls(
    prog: *GrammarProgram,
    tools: []const ToolSchemaSpec,
    parallel_tool_calls: bool,
    allow_thinking_prefix: bool,
) CompileError!void {
    return compileStrictToolCallsWithOpts(prog, tools, parallel_tool_calls, .{
        .format = .qwen_xml_json,
        .thinking_mode = if (allow_thinking_prefix) .optional_block else .none,
    });
}

pub fn compileStrictToolCallsWithOpts(
    prog: *GrammarProgram,
    tools: []const ToolSchemaSpec,
    parallel_tool_calls: bool,
    opts: ToolEnvelopeOpts,
) CompileError!void {
    if (tools.len == 0) return error.EmptyGrammar;

    prog.reset();
    const base = try buildJsonBaseRules(prog);
    var compiler = SchemaCompiler{
        .prog = prog,
        .base = base,
    };

    var non_lt = ByteSet.all;
    non_lt.remove('<');
    const cs_non_lt = try prog.internCharset(non_lt);

    const r_single_call = try prog.allocRule();
    const call_end = try prog.emitInst(.{ .kind = .end });
    const close_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = call_end });

    const single_close_lit: []const u8 = switch (opts.format) {
        .qwen_xml_json => "</tool_call>",
        .deepseek => "<\xef\xbd\x9ctool\xe2\x96\x81call\xe2\x96\x81end\xef\xbd\x9c>",
        .inkling2_xml_json => "<|end_message|>",
        .hy4_xml_arg => "</tool_call:opensource>",
    };
    const close_tag = try emitLiteral(prog, single_close_lit, close_ws);

    var tool_alts: [32]u16 = undefined;
    if (tools.len > tool_alts.len) return error.RuleCapacityExceeded;

    if (opts.format == .hy4_xml_arg) {
        for (tools, 0..) |tspec, idx| {
            if (tspec.name.len == 0) return error.InvalidJsonSchema;
            compiler.def_count = 0;
            const p_json = if (tspec.parameters_json.len > 0) tspec.parameters_json else "{\"type\":\"object\"}";
            try compiler.collectRootDefs(p_json);
            _ = try compiler.compileSchemaNode(p_json, 0);
            var chk = SchemaJsonScanner{ .src = std.mem.trim(u8, p_json, " \t\r\n") };
            _ = try chk.captureValue(0);
            if (chk.peek() != null) return error.InvalidJsonSchema;

            const args_chain = try compileHy4XmlToolArgs(&compiler, p_json, cs_non_lt, close_tag);
            const name_pc = try emitLiteral(prog, tspec.name, args_chain);
            tool_alts[idx] = try emitLiteral(prog, "<tool_call:opensource>", name_pc);
        }
    } else if (opts.format == .inkling2_xml_json) {
        const close_obj_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = close_tag });
        const close_obj = try prog.emitInst(.{ .kind = .byte, .arg = '}', .next = close_obj_ws });
        for (tools, 0..) |tspec, idx| {
            if (tspec.name.len == 0) return error.InvalidJsonSchema;
            compiler.def_count = 0;
            const p_json = if (tspec.parameters_json.len > 0) tspec.parameters_json else "{\"type\":\"object\"}";
            try compiler.collectRootDefs(p_json);
            const args_rule = try compiler.compileSchemaNode(p_json, 0);

            const args_call = try prog.emitInst(.{ .kind = .rule_ref, .arg = args_rule, .next = close_obj });
            const args_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = args_call });
            const key_args = try emitLiteral(prog, "\"args\":", args_ws);
            const key_arguments = try emitLiteral(prog, "\"arguments\":", args_ws);
            const key_either = try prog.emitInst(.{ .kind = .branch, .arg = key_args, .next = key_arguments });
            const comma_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = key_either });
            const comma = try prog.emitInst(.{ .kind = .byte, .arg = ',', .next = comma_ws });
            const name_end_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = comma });
            const name_q2 = try prog.emitInst(.{ .kind = .byte, .arg = '"', .next = name_end_ws });
            const name_bytes = try emitLiteral(prog, tspec.name, name_q2);
            const name_q1 = try prog.emitInst(.{ .kind = .byte, .arg = '"', .next = name_bytes });
            const name_colon_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = name_q1 });
            const name_key = try emitLiteral(prog, "\"name\":", name_colon_ws);
            const wrapped_obj_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = name_key });
            const wrapped_obj = try prog.emitInst(.{ .kind = .byte, .arg = '{', .next = wrapped_obj_ws });
            const raw_args = try prog.emitInst(.{ .kind = .rule_ref, .arg = args_rule, .next = close_tag });
            const payload_either = try prog.emitInst(.{ .kind = .branch, .arg = wrapped_obj, .next = raw_args });
            const inv_ws_either = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = payload_either });
            const inv_tag_either = try emitLiteral(prog, "<|content_invoke_tool_json|>", inv_ws_either);
            const hdr_named = try emitLiteral(prog, tspec.name, inv_tag_either);

            // Without a recipient header name, require `"name": "<tool>"` inside JSON (`wrapped_obj`).
            const inv_ws_wrapped = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = wrapped_obj });
            const inv_tag_wrapped = try emitLiteral(prog, "<|content_invoke_tool_json|>", inv_ws_wrapped);
            const call_body = try prog.emitInst(.{ .kind = .branch, .arg = hdr_named, .next = inv_tag_wrapped });

            const msg_model = try emitLiteral(prog, "<|message_model|>", call_body);
            // Tolerate `<|message_model|><|content_text|><|end_message|><|message_model|>` after forced thinking budget cutoff!
            const cutoff_reopen = try emitLiteral(prog, "<|message_model|><|content_text|><|end_message|><|message_model|>", call_body);
            const after_opt_hdr = try prog.emitInst(.{ .kind = .branch, .arg = cutoff_reopen, .next = call_body });
            tool_alts[idx] = try prog.emitInst(.{ .kind = .branch, .arg = msg_model, .next = after_opt_hdr });
        }
    } else if (opts.format == .deepseek) {
        const pre_close_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = close_tag });
        const fence_close = try emitLiteral(prog, "```", pre_close_ws);
        for (tools, 0..) |tspec, idx| {
            if (tspec.name.len == 0) return error.InvalidJsonSchema;
            compiler.def_count = 0;
            const p_json = if (tspec.parameters_json.len > 0) tspec.parameters_json else "{\"type\":\"object\"}";
            try compiler.collectRootDefs(p_json);
            const args_rule = try compiler.compileSchemaNode(p_json, 0);

            const fenced_args = try prog.emitInst(.{ .kind = .rule_ref, .arg = args_rule, .next = fence_close });
            const fence_open = try emitLiteral(prog, "\n```json\n", fenced_args);
            const raw_args = try prog.emitInst(.{ .kind = .rule_ref, .arg = args_rule, .next = pre_close_ws });
            const raw_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = raw_args });
            const after_name = try prog.emitInst(.{ .kind = .branch, .arg = fence_open, .next = raw_ws });
            const name_pc = try emitLiteral(prog, tspec.name, after_name);
            tool_alts[idx] = try emitLiteral(prog, "function<\xef\xbd\x9ctool\xe2\x96\x81sep\xef\xbd\x9c>", name_pc);
        }
    } else {
        const close_obj_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = close_tag });
        const close_obj = try prog.emitInst(.{ .kind = .byte, .arg = '}', .next = close_obj_ws });

        for (tools, 0..) |tspec, idx| {
            if (tspec.name.len == 0) return error.InvalidJsonSchema;
            compiler.def_count = 0;
            const p_json = if (tspec.parameters_json.len > 0) tspec.parameters_json else "{\"type\":\"object\"}";
            try compiler.collectRootDefs(p_json);
            const args_rule = try compiler.compileSchemaNode(p_json, 0);

            const args_call = try prog.emitInst(.{ .kind = .rule_ref, .arg = args_rule, .next = close_obj });
            const args_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = args_call });
            const args_key = try emitLiteral(prog, "\"arguments\":", args_ws);
            const comma_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = args_key });
            const comma = try prog.emitInst(.{ .kind = .byte, .arg = ',', .next = comma_ws });
            const name_end_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = comma });
            const name_q2 = try prog.emitInst(.{ .kind = .byte, .arg = '"', .next = name_end_ws });
            const name_bytes = try emitLiteral(prog, tspec.name, name_q2);
            const name_q1 = try prog.emitInst(.{ .kind = .byte, .arg = '"', .next = name_bytes });
            const name_colon_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = name_q1 });
            const name_key = try emitLiteral(prog, "\"name\":", name_colon_ws);
            tool_alts[idx] = name_key;
        }
    }

    var body_union = tool_alts[tools.len - 1];
    var i = tools.len - 1;
    while (i > 0) {
        i -= 1;
        body_union = try prog.emitInst(.{ .kind = .branch, .arg = tool_alts[i], .next = body_union });
    }

    switch (opts.format) {
        .qwen_xml_json => {
            const open_obj_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = body_union });
            const open_obj = try prog.emitInst(.{ .kind = .byte, .arg = '{', .next = open_obj_ws });
            const open_tag_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = open_obj });
            prog.rule_entries[r_single_call] = try emitLiteral(prog, "<tool_call>", open_tag_ws);
        },
        .deepseek => {
            const open_tag_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = body_union });
            prog.rule_entries[r_single_call] = try emitLiteral(prog, "<\xef\xbd\x9ctool\xe2\x96\x81call\xe2\x96\x81begin\xef\xbd\x9c>", open_tag_ws);
        },
        .inkling2_xml_json, .hy4_xml_arg => {
            prog.rule_entries[r_single_call] = body_union;
        },
    }

    const r_root = try prog.allocRule();
    const root_end = try prog.emitInst(.{ .kind = .end });

    const after_calls_pc: u16 = switch (opts.format) {
        .deepseek => blk: {
            const end_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = root_end });
            break :blk try emitLiteral(prog, "<\xef\xbd\x9ctool\xe2\x96\x81calls\xe2\x96\x81end\xef\xbd\x9c>", end_ws);
        },
        .hy4_xml_arg => blk: {
            const end_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = root_end });
            break :blk try emitLiteral(prog, "</tool_calls:opensource>", end_ws);
        },
        .inkling2_xml_json => blk: {
            const eos_lit = try emitLiteral(prog, "<|content_model_end_sampling|>", root_end);
            break :blk try prog.emitInst(.{ .kind = .branch, .arg = eos_lit, .next = root_end });
        },
        .qwen_xml_json => root_end,
    };

    var calls_entry: u16 = undefined;
    if (parallel_tool_calls) {
        const more_loop = try prog.emitInst(.{ .kind = .branch, .arg = 0, .next = after_calls_pc });
        const next_call = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_single_call, .next = more_loop });
        prog.insts[more_loop].arg = next_call;
        calls_entry = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_single_call, .next = more_loop });
    } else {
        calls_entry = try prog.emitInst(.{ .kind = .rule_ref, .arg = r_single_call, .next = after_calls_pc });
    }

    switch (opts.format) {
        .deepseek => {
            const w_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = calls_entry });
            calls_entry = try emitLiteral(prog, "<\xef\xbd\x9ctool\xe2\x96\x81calls\xe2\x96\x81begin\xef\xbd\x9c>", w_ws);
        },
        .hy4_xml_arg => {
            const w_ws = try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = calls_entry });
            calls_entry = try emitLiteral(prog, "<tool_calls:opensource>", w_ws);
        },
        .qwen_xml_json, .inkling2_xml_json => {},
    }

    calls_entry = try emitThinkingPrefixChain(
        prog,
        base.ws,
        opts.thinking_mode,
        opts.think_open,
        opts.think_close,
        calls_entry,
    );

    const root_entry = if (opts.thinking_mode == .already_in_think)
        calls_entry
    else
        try prog.emitInst(.{ .kind = .rule_ref, .arg = base.ws, .next = calls_entry });
    prog.rule_entries[r_root] = root_entry;
    prog.root_rule = r_root;
    prog.finalizeSelfLoops();
}

// ---------------------------------------------------------------------------
// 3. Zero-Allocation GBNF Compiler (`root ::= ...`)
// ---------------------------------------------------------------------------

const GbnfRuleSlot = struct {
    name_buf: [MAX_GBNF_RULE_NAME]u8 = undefined,
    name_len: u8 = 0,
    defined: bool = false,
    rule_id: u16 = INVALID_RULE,

    fn nameSlice(self: *const GbnfRuleSlot) []const u8 {
        return self.name_buf[0..self.name_len];
    }
};

const GbnfCompiler = struct {
    src: []const u8,
    pos: usize = 0,
    prog: *GrammarProgram,
    rules: [MAX_RULES]GbnfRuleSlot = undefined,
    rule_map_count: usize = 0,

    fn isIdentChar(c: u8) bool {
        return std.ascii.isAlphanumeric(c) or c == '-' or c == '_';
    }

    fn skipSpace(self: *GbnfCompiler, skip_newlines: bool) void {
        while (self.pos < self.src.len) {
            const b = self.src[self.pos];
            if (b == ' ' or b == '\t' or (skip_newlines and (b == '\n' or b == '\r'))) {
                self.pos += 1;
            } else if (b == '#') {
                while (self.pos < self.src.len and self.src[self.pos] != '\n') : (self.pos += 1) {}
            } else {
                return;
            }
        }
    }

    fn internRule(self: *GbnfCompiler, name: []const u8) CompileError!usize {
        if (name.len == 0 or name.len > MAX_GBNF_RULE_NAME) return error.InvalidSyntax;
        for (self.rules[0..self.rule_map_count], 0..) |*slot, i| {
            if (std.mem.eql(u8, slot.nameSlice(), name)) return i;
        }
        if (self.rule_map_count >= MAX_RULES) return error.RuleCapacityExceeded;
        const r_id = try self.prog.allocRule();
        const idx = self.rule_map_count;
        self.rules[idx] = .{
            .name_len = @intCast(name.len),
            .defined = false,
            .rule_id = r_id,
        };
        @memcpy(self.rules[idx].name_buf[0..name.len], name);
        self.rule_map_count += 1;
        return idx;
    }

    fn readIdent(self: *GbnfCompiler) []const u8 {
        const start = self.pos;
        while (self.pos < self.src.len and isIdentChar(self.src[self.pos])) : (self.pos += 1) {}
        return self.src[start..self.pos];
    }

    /// Lookahead check whether an identifier is followed by `::=` (starts the next rule!).
    fn isRuleDefinitionAhead(self: *const GbnfCompiler, after_ident_pos: usize) bool {
        var p = after_ident_pos;
        while (p < self.src.len) {
            const c = self.src[p];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
                p += 1;
            } else if (c == '#') {
                while (p < self.src.len and self.src[p] != '\n') : (p += 1) {}
            } else break;
        }
        return (self.src.len - p >= 3 and std.mem.eql(u8, self.src[p .. p + 3], "::="));
    }

    fn readEscapedCodepoint(self: *GbnfCompiler) CompileError!u21 {
        if (self.pos >= self.src.len) return error.InvalidSyntax;
        const b = self.src[self.pos];
        self.pos += 1;
        if (b != '\\') {
            // Decode UTF-8 codepoint starting at `b`
            const seq_len = std.unicode.utf8ByteSequenceLength(b) catch return b;
            if (seq_len == 1) return b;
            if (self.src.len - (self.pos - 1) < seq_len) return error.InvalidSyntax;
            const slice = self.src[self.pos - 1 .. self.pos - 1 + seq_len];
            const cp = std.unicode.utf8Decode(slice) catch return error.InvalidSyntax;
            self.pos += seq_len - 1;
            return cp;
        }
        if (self.pos >= self.src.len) return error.InvalidSyntax;
        const esc = self.src[self.pos];
        self.pos += 1;
        return switch (esc) {
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            '"' => '"',
            '\\' => '\\',
            '[' => '[',
            ']' => ']',
            'x' => blk: {
                if (self.src.len - self.pos < 2) return error.InvalidSyntax;
                const v = std.fmt.parseInt(u8, self.src[self.pos .. self.pos + 2], 16) catch return error.InvalidSyntax;
                self.pos += 2;
                break :blk v;
            },
            'u' => blk: {
                if (self.src.len - self.pos < 4) return error.InvalidSyntax;
                const v = std.fmt.parseInt(u21, self.src[self.pos .. self.pos + 4], 16) catch return error.InvalidSyntax;
                self.pos += 4;
                break :blk v;
            },
            'U' => blk: {
                if (self.src.len - self.pos < 8) return error.InvalidSyntax;
                const v = std.fmt.parseInt(u21, self.src[self.pos .. self.pos + 8], 16) catch return error.InvalidSyntax;
                self.pos += 8;
                break :blk v;
            },
            else => esc,
        };
    }

    /// Parses alternation `seq ('|' seq)*` where continuation ends at `after_pc`.
    fn parseAlternation(self: *GbnfCompiler, after_pc: u16, inside_parens: bool, depth: usize) CompileError!u16 {
        if (depth > MAX_SCHEMA_DEPTH) return error.NestingDepthExceeded;
        var alts: [32]u16 = undefined;
        var count: usize = 0;

        while (true) {
            if (count >= alts.len) return error.ProgramCapacityExceeded;
            alts[count] = try self.parseSequence(after_pc, inside_parens, depth + 1);
            count += 1;

            self.skipSpace(true);
            if (self.pos < self.src.len and self.src[self.pos] == '|') {
                self.pos += 1;
                continue;
            }
            break;
        }

        var cur = alts[count - 1];
        var idx = count - 1;
        while (idx > 0) {
            idx -= 1;
            cur = try self.prog.emitInst(.{ .kind = .branch, .arg = alts[idx], .next = cur });
        }
        return cur;
    }

    fn parseSequence(self: *GbnfCompiler, after_pc: u16, inside_parens: bool, depth: usize) CompileError!u16 {
        // Parse atoms left-to-right by capturing their source spans, then emit right-to-left
        // so each atom directly receives its exact `next_pc` without patch lists!
        const AtomSpan = struct {
            start_pos: usize,
            end_pos: usize,
        };
        var spans: [64]AtomSpan = undefined;
        var span_count: usize = 0;

        while (true) {
            self.skipSpace(inside_parens);
            if (!inside_parens) {
                // Newlines inside a top-level rule are allowed if not starting a new `rule ::=` or EOF.
                const saved = self.pos;
                self.skipSpace(true);
                if (self.pos >= self.src.len) break;
                const ch = self.src[self.pos];
                if (ch == '|') {
                    break;
                }
                if (isIdentChar(ch)) {
                    var p = self.pos;
                    while (p < self.src.len and isIdentChar(self.src[p])) : (p += 1) {}
                    if (self.isRuleDefinitionAhead(p)) {
                        self.pos = saved;
                        break;
                    }
                }
            } else {
                if (self.pos >= self.src.len) return error.InvalidSyntax;
                const ch = self.src[self.pos];
                if (ch == ')' or ch == '|') break;
            }

            if (self.pos >= self.src.len) break;
            const ch = self.src[self.pos];
            if (ch == '|' or (inside_parens and ch == ')')) break;

            if (span_count >= spans.len) return error.ProgramCapacityExceeded;
            const atom_start = self.pos;
            try self.skipAtomWithQuantifier(depth + 1);
            spans[span_count] = .{ .start_pos = atom_start, .end_pos = self.pos };
            span_count += 1;
        }

        const end_after_seq = self.pos;
        var next_pc = after_pc;
        var k = span_count;
        while (k > 0) {
            k -= 1;
            self.pos = spans[k].start_pos;
            next_pc = try self.emitAtomWithQuantifier(next_pc, depth + 1);
        }
        self.pos = end_after_seq;
        return next_pc;
    }

    fn skipAtomWithQuantifier(self: *GbnfCompiler, depth: usize) CompileError!void {
        if (depth > MAX_SCHEMA_DEPTH * 2) return error.NestingDepthExceeded;
        if (self.pos >= self.src.len) return error.InvalidSyntax;
        const ch = self.src[self.pos];
        switch (ch) {
            '"' => {
                self.pos += 1;
                while (self.pos < self.src.len and self.src[self.pos] != '"') {
                    _ = try self.readEscapedCodepoint();
                }
                if (self.pos >= self.src.len or self.src[self.pos] != '"') return error.InvalidSyntax;
                self.pos += 1;
            },
            '[' => {
                self.pos += 1;
                if (self.pos < self.src.len and self.src[self.pos] == '^') self.pos += 1;
                if (self.pos >= self.src.len or self.src[self.pos] == ']') return error.InvalidSyntax;
                while (self.pos < self.src.len and self.src[self.pos] != ']') {
                    _ = try self.readEscapedCodepoint();
                    if (self.pos + 1 < self.src.len and self.src[self.pos] == '-' and self.src[self.pos + 1] != ']') {
                        self.pos += 1;
                        _ = try self.readEscapedCodepoint();
                    }
                }
                if (self.pos >= self.src.len or self.src[self.pos] != ']') return error.InvalidSyntax;
                self.pos += 1;
            },
            '(' => {
                self.pos += 1;
                while (self.pos < self.src.len) {
                    self.skipSpace(true);
                    if (self.pos < self.src.len and self.src[self.pos] == ')') {
                        self.pos += 1;
                        break;
                    }
                    if (self.pos < self.src.len and self.src[self.pos] == '|') {
                        self.pos += 1;
                        continue;
                    }
                    try self.skipAtomWithQuantifier(depth + 1);
                } else return error.InvalidSyntax;
            },
            '.' => self.pos += 1,
            else => {
                if (!isIdentChar(ch)) return error.InvalidSyntax;
                _ = self.readIdent();
            },
        }

        // Optional quantifier `*`, `+`, `?`, `{m}`, `{m,n}`, `{m,}`
        self.skipSpace(false);
        if (self.pos < self.src.len) {
            switch (self.src[self.pos]) {
                '*', '+', '?' => self.pos += 1,
                '{' => {
                    self.pos += 1;
                    while (self.pos < self.src.len and self.src[self.pos] != '}') : (self.pos += 1) {}
                    if (self.pos >= self.src.len) return error.InvalidSyntax;
                    self.pos += 1;
                },
                else => {},
            }
        }
    }

    fn emitSingleAtom(self: *GbnfCompiler, atom_slice: []const u8, after_pc: u16, depth: usize) CompileError!u16 {
        var sub = GbnfCompiler{
            .src = atom_slice,
            .pos = 0,
            .prog = self.prog,
            .rules = self.rules,
            .rule_map_count = self.rule_map_count,
        };
        defer {
            self.rules = sub.rules;
            self.rule_map_count = sub.rule_map_count;
        }

        const ch = sub.src[0];
        switch (ch) {
            '"' => {
                sub.pos = 1;
                var buf: [256]u8 = undefined;
                var len: usize = 0;
                while (sub.pos < sub.src.len and sub.src[sub.pos] != '"') {
                    const cp = try sub.readEscapedCodepoint();
                    if (cp <= 0xFF and sub.src[0] == '"' and cp < 0x80) {
                        if (len >= buf.len) return error.ProgramCapacityExceeded;
                        buf[len] = @intCast(cp);
                        len += 1;
                    } else {
                        var ubuf: [4]u8 = undefined;
                        const un = std.unicode.utf8Encode(cp, &ubuf) catch return error.InvalidSyntax;
                        if (len + un > buf.len) return error.ProgramCapacityExceeded;
                        @memcpy(buf[len .. len + un], ubuf[0..un]);
                        len += un;
                    }
                }
                return emitLiteral(self.prog, buf[0..len], after_pc);
            },
            '[' => {
                sub.pos = 1;
                var negated = false;
                if (sub.pos < sub.src.len and sub.src[sub.pos] == '^') {
                    negated = true;
                    sub.pos += 1;
                }
                var bset = ByteSet.empty;
                while (sub.pos < sub.src.len and sub.src[sub.pos] != ']') {
                    const lo = try sub.readEscapedCodepoint();
                    if (sub.pos + 1 < sub.src.len and sub.src[sub.pos] == '-' and sub.src[sub.pos + 1] != ']') {
                        sub.pos += 1;
                        const hi = try sub.readEscapedCodepoint();
                        if (lo > hi) return error.InvalidSyntax;
                        if (hi <= 0x7F) {
                            bset.insertRange(@intCast(lo), @intCast(hi));
                        } else if (lo <= 0xFF and hi <= 0xFF) {
                            bset.insertRange(@intCast(lo), @intCast(hi));
                        } else {
                            // Non-ASCII codepoint range: permit valid multi-byte UTF-8 when negated/wide.
                            bset.insertRange(0x80, 0xF4);
                        }
                    } else {
                        if (lo <= 0xFF) {
                            bset.insert(@intCast(lo));
                        } else {
                            bset.insertRange(0x80, 0xF4);
                        }
                    }
                }
                if (negated) {
                    bset.invert();
                    // Never match invalid UTF-8 0xF5..0xFF or NUL unless explicitly positive.
                    bset.remove(0x00);
                    bset.remove(0xFF);
                    // For negated ASCII classes like `[^"\\]`, multi-byte UTF-8 sequences are valid:
                    // convert negated class into full valid UTF-8 codepoint OR single matching ASCII byte!
                    var ascii_only = ByteSet.empty;
                    for (0..128) |bi| {
                        const b8: u8 = @intCast(bi);
                        if (bset.contains(b8)) ascii_only.insert(b8);
                    }
                    const cs_ascii = try self.prog.internCharset(ascii_only);
                    const p_ascii = try self.prog.emitInst(.{
                        .kind = .charset,
                        .arg = cs_ascii,
                        .next = after_pc,
                        .fast_flags = if (ascii_only.isSupersetOf(JSON_ASCII_STRING_SET)) INST_CAND_UTF8_JSON_STR else 0,
                    });

                    var cont_set = ByteSet.empty;
                    cont_set.insertRange(0x80, 0xBF);
                    const cs_cont = try self.prog.internCharset(cont_set);
                    const p_c1 = try self.prog.emitInst(.{ .kind = .charset, .arg = cs_cont, .next = after_pc });
                    const p_c2 = try self.prog.emitInst(.{ .kind = .charset, .arg = cs_cont, .next = p_c1 });
                    const p_c3 = try self.prog.emitInst(.{ .kind = .charset, .arg = cs_cont, .next = p_c2 });

                    var l2 = ByteSet.empty;
                    l2.insertRange(0xC2, 0xDF);
                    const p_u2 = try self.prog.emitInst(.{ .kind = .charset, .arg = try self.prog.internCharset(l2), .next = p_c1 });

                    var l3 = ByteSet.empty;
                    l3.insertRange(0xE0, 0xEF);
                    const p_u3 = try self.prog.emitInst(.{ .kind = .charset, .arg = try self.prog.internCharset(l3), .next = p_c2 });

                    var l4 = ByteSet.empty;
                    l4.insertRange(0xF0, 0xF4);
                    const p_u4 = try self.prog.emitInst(.{ .kind = .charset, .arg = try self.prog.internCharset(l4), .next = p_c3 });

                    const b_34 = try self.prog.emitInst(.{ .kind = .branch, .arg = p_u3, .next = p_u4 });
                    const b_234 = try self.prog.emitInst(.{ .kind = .branch, .arg = p_u2, .next = b_34 });
                    return self.prog.emitInst(.{ .kind = .branch, .arg = p_ascii, .next = b_234 });
                }
                const cs = try self.prog.internCharset(bset);
                return self.prog.emitInst(.{ .kind = .charset, .arg = cs, .next = after_pc });
            },
            '(' => {
                // Strip outer `(` and `)`
                const inner = atom_slice[1 .. atom_slice.len - 1];
                var grp = GbnfCompiler{
                    .src = inner,
                    .pos = 0,
                    .prog = self.prog,
                    .rules = sub.rules,
                    .rule_map_count = sub.rule_map_count,
                };
                const entry = try grp.parseAlternation(after_pc, false, depth + 1);
                sub.rules = grp.rules;
                sub.rule_map_count = grp.rule_map_count;
                return entry;
            },
            '.' => {
                var any_ascii = ByteSet.empty;
                any_ascii.insertRange(0x01, 0x7F);
                const cs_a = try self.prog.internCharset(any_ascii);
                const p_a = try self.prog.emitInst(.{ .kind = .charset, .arg = cs_a, .next = after_pc });

                var cont = ByteSet.empty;
                cont.insertRange(0x80, 0xBF);
                const cs_c = try self.prog.internCharset(cont);
                const c1 = try self.prog.emitInst(.{ .kind = .charset, .arg = cs_c, .next = after_pc });
                const c2 = try self.prog.emitInst(.{ .kind = .charset, .arg = cs_c, .next = c1 });
                const c3 = try self.prog.emitInst(.{ .kind = .charset, .arg = cs_c, .next = c2 });

                var l2 = ByteSet.empty;
                l2.insertRange(0xC2, 0xDF);
                const u2_p = try self.prog.emitInst(.{ .kind = .charset, .arg = try self.prog.internCharset(l2), .next = c1 });
                var l3 = ByteSet.empty;
                l3.insertRange(0xE0, 0xEF);
                const u3_p = try self.prog.emitInst(.{ .kind = .charset, .arg = try self.prog.internCharset(l3), .next = c2 });
                var l4 = ByteSet.empty;
                l4.insertRange(0xF0, 0xF4);
                const u4_p = try self.prog.emitInst(.{ .kind = .charset, .arg = try self.prog.internCharset(l4), .next = c3 });

                const b2 = try self.prog.emitInst(.{ .kind = .branch, .arg = u3_p, .next = u4_p });
                const b1 = try self.prog.emitInst(.{ .kind = .branch, .arg = u2_p, .next = b2 });
                return self.prog.emitInst(.{ .kind = .branch, .arg = p_a, .next = b1 });
            },
            else => {
                const slot_idx = try sub.internRule(atom_slice);
                const r_id = sub.rules[slot_idx].rule_id;
                return self.prog.emitInst(.{ .kind = .rule_ref, .arg = r_id, .next = after_pc });
            },
        }
    }

    fn emitAtomWithQuantifier(self: *GbnfCompiler, after_pc: u16, depth: usize) CompileError!u16 {
        const atom_start = self.pos;
        // Skip base atom only
        const ch = self.src[self.pos];
        switch (ch) {
            '"' => {
                self.pos += 1;
                while (self.pos < self.src.len and self.src[self.pos] != '"') {
                    _ = try self.readEscapedCodepoint();
                }
                self.pos += 1;
            },
            '[' => {
                self.pos += 1;
                if (self.pos < self.src.len and self.src[self.pos] == '^') self.pos += 1;
                while (self.pos < self.src.len and self.src[self.pos] != ']') {
                    _ = try self.readEscapedCodepoint();
                    if (self.pos + 1 < self.src.len and self.src[self.pos] == '-' and self.src[self.pos + 1] != ']') {
                        self.pos += 1;
                        _ = try self.readEscapedCodepoint();
                    }
                }
                self.pos += 1;
            },
            '(' => {
                var pdepth: usize = 1;
                self.pos += 1;
                while (self.pos < self.src.len and pdepth > 0) {
                    const c = self.src[self.pos];
                    if (c == '"') {
                        self.pos += 1;
                        while (self.pos < self.src.len and self.src[self.pos] != '"') {
                            _ = try self.readEscapedCodepoint();
                        }
                        self.pos += 1;
                    } else if (c == '[') {
                        self.pos += 1;
                        while (self.pos < self.src.len and self.src[self.pos] != ']') {
                            _ = try self.readEscapedCodepoint();
                        }
                        self.pos += 1;
                    } else if (c == '(') {
                        pdepth += 1;
                        self.pos += 1;
                    } else if (c == ')') {
                        pdepth -= 1;
                        self.pos += 1;
                    } else {
                        self.pos += 1;
                    }
                }
            },
            '.' => self.pos += 1,
            else => _ = self.readIdent(),
        }
        const atom_slice = self.src[atom_start..self.pos];

        self.skipSpace(false);
        if (self.pos >= self.src.len) {
            return self.emitSingleAtom(atom_slice, after_pc, depth);
        }

        switch (self.src[self.pos]) {
            '?' => {
                self.pos += 1;
                const inner = try self.emitSingleAtom(atom_slice, after_pc, depth);
                return self.prog.emitInst(.{ .kind = .branch, .arg = inner, .next = after_pc });
            },
            '*' => {
                self.pos += 1;
                const loop_br = try self.prog.emitInst(.{ .kind = .branch, .arg = 0, .next = after_pc });
                const inner = try self.emitSingleAtom(atom_slice, loop_br, depth);
                self.prog.insts[loop_br].arg = inner;
                return loop_br;
            },
            '+' => {
                self.pos += 1;
                const loop_br = try self.prog.emitInst(.{ .kind = .branch, .arg = 0, .next = after_pc });
                const inner_more = try self.emitSingleAtom(atom_slice, loop_br, depth);
                self.prog.insts[loop_br].arg = inner_more;
                return self.emitSingleAtom(atom_slice, loop_br, depth);
            },
            '{' => {
                self.pos += 1;
                const q_start = self.pos;
                while (self.pos < self.src.len and self.src[self.pos] != '}') : (self.pos += 1) {}
                const q_spec = std.mem.trim(u8, self.src[q_start..self.pos], " \t");
                self.pos += 1;

                var min_rep: u32 = 0;
                var max_rep: ?u32 = null;
                if (std.mem.indexOfScalar(u8, q_spec, ',')) |comma_idx| {
                    const left = std.mem.trim(u8, q_spec[0..comma_idx], " \t");
                    const right = std.mem.trim(u8, q_spec[comma_idx + 1 ..], " \t");
                    min_rep = if (left.len > 0) (std.fmt.parseInt(u32, left, 10) catch return error.InvalidSyntax) else 0;
                    max_rep = if (right.len > 0) (std.fmt.parseInt(u32, right, 10) catch return error.InvalidSyntax) else null;
                } else {
                    const exact = std.fmt.parseInt(u32, q_spec, 10) catch return error.InvalidSyntax;
                    min_rep = exact;
                    max_rep = exact;
                }
                if (min_rep > 32) return error.ProgramCapacityExceeded;
                if (max_rep) |mx| {
                    if (mx < min_rep or mx > 32) return error.InvalidSyntax;
                }

                var cur_pc: u16 = after_pc;
                if (max_rep) |mx| {
                    var o: u32 = 0;
                    while (o < mx - min_rep) : (o += 1) {
                        const step_pc = try self.emitSingleAtom(atom_slice, cur_pc, depth);
                        cur_pc = try self.prog.emitInst(.{ .kind = .branch, .arg = step_pc, .next = after_pc });
                    }
                } else {
                    const loop_br = try self.prog.emitInst(.{ .kind = .branch, .arg = 0, .next = after_pc });
                    const step_pc = try self.emitSingleAtom(atom_slice, loop_br, depth);
                    self.prog.insts[loop_br].arg = step_pc;
                    cur_pc = loop_br;
                }

                var r: u32 = 0;
                while (r < min_rep) : (r += 1) {
                    cur_pc = try self.emitSingleAtom(atom_slice, cur_pc, depth);
                }
                return cur_pc;
            },
            else => return self.emitSingleAtom(atom_slice, after_pc, depth),
        }
    }
};

/// Compiles a GBNF grammar string (`root ::= ...`) into `prog` with zero heap allocation.
pub fn compileGbnf(prog: *GrammarProgram, gbnf_text: []const u8) CompileError!void {
    return compileGbnfWithEnvelope(prog, gbnf_text, .{});
}

pub fn compileGbnfWithEnvelope(
    prog: *GrammarProgram,
    gbnf_text: []const u8,
    env: StructuredEnvelopeOpts,
) CompileError!void {
    prog.reset();
    var c = GbnfCompiler{
        .src = gbnf_text,
        .prog = prog,
    };

    var defined_any = false;
    while (true) {
        c.skipSpace(true);
        if (c.pos >= c.src.len) break;

        const rname = c.readIdent();
        if (rname.len == 0) return error.InvalidSyntax;
        c.skipSpace(true);
        if (c.src.len - c.pos < 3 or !std.mem.eql(u8, c.src[c.pos .. c.pos + 3], "::=")) {
            return error.InvalidSyntax;
        }
        c.pos += 3;

        const slot_idx = try c.internRule(rname);
        if (c.rules[slot_idx].defined) return error.InvalidSyntax;
        c.rules[slot_idx].defined = true;

        const r_id = c.rules[slot_idx].rule_id;
        const end_pc = try prog.emitInst(.{ .kind = .end });
        const entry_pc = try c.parseAlternation(end_pc, false, 0);
        prog.rule_entries[r_id] = entry_pc;
        defined_any = true;
    }

    if (!defined_any) return error.EmptyGrammar;

    var root_rule_id: ?u16 = null;
    for (c.rules[0..c.rule_map_count]) |slot| {
        if (!slot.defined) return error.UnknownRuleReference;
        if (std.mem.eql(u8, slot.nameSlice(), "root")) {
            root_rule_id = slot.rule_id;
        }
    }
    const inner_root = root_rule_id orelse return error.UnknownRuleReference;
    if (env.thinking_mode == .none and env.content_prefix.len == 0 and env.content_suffix.len == 0) {
        prog.root_rule = inner_root;
        prog.finalizeSelfLoops();
        return;
    }

    var ws_set = ByteSet.empty;
    ws_set.insert(' ');
    ws_set.insert('\t');
    ws_set.insert('\r');
    ws_set.insert('\n');
    const cs_ws = try prog.internCharset(ws_set);
    const r_ws = try prog.allocRule();
    const ws_end = try prog.emitInst(.{ .kind = .end });
    const ws_loop = try prog.emitInst(.{ .kind = .branch, .arg = 0, .next = ws_end });
    const ws_ch = try prog.emitInst(.{ .kind = .charset, .arg = cs_ws, .next = ws_loop });
    prog.insts[ws_loop].arg = ws_ch;
    prog.rule_entries[r_ws] = ws_loop;

    const r_wrap = try prog.allocRule();
    const wrap_end = try prog.emitInst(.{ .kind = .end });
    const after_inner = if (env.content_suffix.len > 0) blk: {
        const sfx = try emitLiteral(prog, env.content_suffix, wrap_end);
        break :blk try prog.emitInst(.{ .kind = .branch, .arg = sfx, .next = wrap_end });
    } else wrap_end;
    const call_inner = try prog.emitInst(.{ .kind = .rule_ref, .arg = inner_root, .next = after_inner });
    const with_pfx = if (env.content_prefix.len > 0) blk: {
        const pfx = try emitLiteral(prog, env.content_prefix, call_inner);
        break :blk try prog.emitInst(.{ .kind = .branch, .arg = pfx, .next = call_inner });
    } else call_inner;
    prog.rule_entries[r_wrap] = try emitThinkingPrefixChain(
        prog,
        r_ws,
        env.thinking_mode,
        env.think_open,
        env.think_close,
        with_pfx,
    );
    prog.root_rule = r_wrap;
    prog.finalizeSelfLoops();
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

const MallocStatistics = extern struct {
    blocks_in_use: c_uint,
    size_in_use: usize,
    max_size_in_use: usize,
    size_allocated: usize,
};
extern "c" fn malloc_zone_statistics(zone: ?*anyopaque, stats: *MallocStatistics) void;

test "C22 json_object grammar validates escapes, UTF-8, numbers, arrays, and rejects invalid JSON" {
    var prog: GrammarProgram = undefined;
    try compileJsonObject(&prog);

    try std.testing.expect(prog.matchesComplete("{}"));
    try std.testing.expect(prog.matchesComplete("  { \"a\" : 123, \"b\": -0.45e+2, \"c\": [true, false, null, {\"nested\": \"hi\\n\\u4f60\"}] } "));
    try std.testing.expect(prog.matchesComplete("{\"cjk\":\"你好世界🚀\"}"));

    try std.testing.expect(!prog.matchesComplete(""));
    try std.testing.expect(!prog.matchesComplete("[]"));
    try std.testing.expect(!prog.matchesComplete("\"string\""));
    try std.testing.expect(!prog.matchesComplete("{\"a\": 01}"));
    try std.testing.expect(!prog.matchesComplete("{\"a\": 1,}"));
    try std.testing.expect(!prog.matchesComplete("{\"a\": \"unterminated}"));
}

test "C22 json_schema strict compiler handles required/optional keys, enums, nested $defs/$ref, arrays, and types" {
    var prog: GrammarProgram = undefined;
    const schema =
        \\{
        \\  "$defs": {
        \\    "Address": {
        \\      "type": "object",
        \\      "properties": {
        \\        "city": {"type": "string", "minLength": 1},
        \\        "zip": {"type": ["integer", "null"]}
        \\      },
        \\      "required": ["city", "zip"],
        \\      "additionalProperties": false
        \\    }
        \\  },
        \\  "type": "object",
        \\  "properties": {
        \\    "id": {"type": "integer"},
        \\    "role": {"enum": ["admin", "viewer"]},
        \\    "nickname": {"type": "string"},
        \\    "active": {"type": "boolean"},
        \\    "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
        \\    "address": {"$ref": "#/$defs/Address"}
        \\  },
        \\  "required": ["id", "role", "active", "tags", "address"],
        \\  "additionalProperties": false
        \\}
    ;
    try compileJsonSchema(&prog, schema);

    // Valid with optional `nickname` omitted
    try std.testing.expect(prog.matchesComplete(
        \\{"id": 42, "role": "admin", "active": true, "tags": ["gpu", "ane"], "address": {"city": "Tokyo", "zip": null}}
    ));
    // Valid with optional `nickname` present
    try std.testing.expect(prog.matchesComplete(
        \\{"id": -7, "role": "viewer", "nickname": "akari", "active": false, "tags": ["sme2"], "address": {"city": "Osaka", "zip": 5300001}}
    ));

    // Reject float for integer `id`
    try std.testing.expect(!prog.matchesComplete(
        \\{"id": 42.5, "role": "admin", "active": true, "tags": ["gpu"], "address": {"city": "Tokyo", "zip": null}}
    ));
    // Reject invalid enum value
    try std.testing.expect(!prog.matchesComplete(
        \\{"id": 42, "role": "guest", "active": true, "tags": ["gpu"], "address": {"city": "Tokyo", "zip": null}}
    ));
    // Reject empty `tags` (`minItems: 1`)
    try std.testing.expect(!prog.matchesComplete(
        \\{"id": 42, "role": "admin", "active": true, "tags": [], "address": {"city": "Tokyo", "zip": null}}
    ));
    // Reject > 3 `tags` (`maxItems: 3`)
    try std.testing.expect(!prog.matchesComplete(
        \\{"id": 42, "role": "admin", "active": true, "tags": ["a","b","c","d"], "address": {"city": "Tokyo", "zip": null}}
    ));
    // Reject empty `city` (`minLength: 1`)
    try std.testing.expect(!prog.matchesComplete(
        \\{"id": 42, "role": "admin", "active": true, "tags": ["a"], "address": {"city": "", "zip": 1}}
    ));
    // Reject undeclared extra key (`additionalProperties: false`)
    try std.testing.expect(!prog.matchesComplete(
        \\{"id": 42, "role": "admin", "active": true, "tags": ["a"], "address": {"city": "NY", "zip": 1}, "extra": 1}
    ));
}

test "C22 strict tool-call envelope grammar and GBNF compiler" {
    var prog: GrammarProgram = undefined;
    const tools = [_]ToolSchemaSpec{
        .{
            .name = "get_weather",
            .parameters_json =
            \\{"type":"object","properties":{"location":{"type":"string"},"unit":{"enum":["celsius","fahrenheit"]}},"required":["location","unit"],"additionalProperties":false}
            ,
        },
        .{
            .name = "read_clock",
            .parameters_json =
            \\{"type":"object","properties":{},"additionalProperties":false}
            ,
        },
    };
    try compileStrictToolCalls(&prog, &tools, true, true);

    try std.testing.expect(prog.matchesComplete(
        "<think>Need weather</think>\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Kyoto\", \"unit\": \"celsius\"}}\n</tool_call>",
    ));
    try std.testing.expect(prog.matchesComplete(
        "<tool_call>{\"name\":\"read_clock\",\"arguments\":{}}</tool_call>\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"location\":\"SF\",\"unit\":\"fahrenheit\"}}</tool_call>",
    ));
    try std.testing.expect(!prog.matchesComplete(
        "<tool_call>{\"name\":\"unknown_fn\",\"arguments\":{}}</tool_call>",
    ));

    // GBNF grammar test: SQL-like SELECT subset with quantifiers, negation, grouping, rule refs
    const gbnf =
        \\# Simple arithmetic / assignment GBNF
        \\root   ::= stmt ("\n" stmt)*
        \\stmt   ::= ident ws "=" ws expr
        \\expr   ::= term (ws [+-] ws term)*
        \\term   ::= [0-9]+ | ident | "(" ws expr ws ")"
        \\ident  ::= [a-zA-Z_] [a-zA-Z0-9_]{0,7}
        \\ws     ::= [ \t]*
    ;
    try compileGbnf(&prog, gbnf);
    try std.testing.expect(prog.matchesComplete("x = 42 + (y_1 - 7)\nz = x"));
    try std.testing.expect(!prog.matchesComplete("123 = x"));
    try std.testing.expect(!prog.matchesComplete("x = 42 + "));
}

test "C22 VocabIndex 248,077-token bitmask (Qwen3.8 scale), O(1) branch snapshot/restore, and zero heap alloc" {
    const qwen38_vocab: usize = 248_077;
    const slices = try std.testing.allocator.alloc(?[]const u8, qwen38_vocab);
    defer std.testing.allocator.free(slices);

    const static_tokens = [_][]const u8{
        "{",         "}",         "\"",         ":",
        ",",         " ",         "\"status\"", "\"ok\"",
        "\"error\"", "\"count\"", "0",          "1",
        "42",        "true",      "false",      "null",
        "hello",     "world",     "invalid}",   "[",
    };
    for (0..qwen38_vocab) |i| {
        if (i == 0) {
            slices[i] = null; // special EOS token 0
        } else if (i - 1 < static_tokens.len) {
            slices[i] = static_tokens[i - 1];
        } else {
            // Populate full 248,077 vocabulary with realistic ASCII word tokens
            slices[i] = static_tokens[16 + (i & 1)]; // "hello" / "world"
        }
    }

    const eos = [_]u32{0};
    var vindex = try VocabIndex.initFromSlices(std.testing.allocator, slices, &eos);
    defer vindex.deinit(std.testing.allocator);

    const mask = try std.testing.allocator.alloc(u32, MAX_BITMASK_WORDS);
    defer std.testing.allocator.free(mask);

    // 1. Null grammar bypass allows all 248,077 tokens.
    const empty_state = GrammarState{};
    vindex.fillAllowedTokenBitmask(null, &empty_state, mask);
    try std.testing.expectEqual(qwen38_vocab, countAllowedTokens(mask, qwen38_vocab));

    // 2. Compile strict schema `{"status": "ok"|"error", "count": integer}`
    var prog = try std.testing.allocator.create(GrammarProgram);
    defer std.testing.allocator.destroy(prog);
    try compileJsonSchema(prog,
        \\{"type":"object","properties":{"status":{"type":"string"},"count":{"type":"integer"}},"required":["status","count"],"additionalProperties":false}
    );

    var st = prog.initialState();

    var m_before: MallocStatistics = undefined;
    var m_after: MallocStatistics = undefined;
    malloc_zone_statistics(null, &m_before);

    // At initial state: `{` (tok 1) and `" "` (tok 6) are allowed; `}` (tok 2) and `"hello"` (tok 17) are disallowed!
    vindex.fillAllowedTokenBitmask(prog, &st, mask);
    try std.testing.expect(isTokenAllowed(mask, 1)); // "{"
    try std.testing.expect(isTokenAllowed(mask, 6)); // " "
    try std.testing.expect(!isTokenAllowed(mask, 2)); // "}"
    try std.testing.expect(!isTokenAllowed(mask, 17)); // "hello"
    try std.testing.expect(!isTokenAllowed(mask, 0)); // EOS not allowed yet

    // Advance into `{"status": "` so we enter the self-looping string body!
    try std.testing.expect(prog.advanceBytes(&st, "{\"status\": \""));
    const snap_in_str = st.snapshot();

    vindex.fillAllowedTokenBitmask(prog, &st, mask);
    // Inside string: all ~248K plain ASCII string tokens ("hello", "world", "42", etc.) are allowed via fast-path!
    try std.testing.expect(isTokenAllowed(mask, 17)); // "hello"
    try std.testing.expect(isTokenAllowed(mask, 18)); // "world"
    try std.testing.expect(isTokenAllowed(mask, 3)); // closing "\""

    // Branch A: advance `"hello"` then reject illegal unquoted close
    try std.testing.expect(prog.advanceBytes(&st, "hello"));
    try std.testing.expect(!st.isAccepting());

    // O(1) restore back to `snap_in_str` for Branch B: finish valid object `ok", "count": 42}`
    st.restore(snap_in_str);
    try std.testing.expect(prog.advanceBytes(&st, "ok\", \"count\": 42}"));
    try std.testing.expect(st.isAccepting());

    vindex.fillAllowedTokenBitmask(prog, &st, mask);
    try std.testing.expect(isTokenAllowed(mask, 0)); // EOS token 0 now allowed!
    try std.testing.expect(!isTokenAllowed(mask, 17)); // trailing identifier rejected!

    malloc_zone_statistics(null, &m_after);
    try std.testing.expectEqual(m_before.size_allocated, m_after.size_allocated);
}

test "F12.2 Appendix A.3 VocabIndex.fillAllowedTokenBitmask zeros trailing words and clamps oversized vi.vocab_size safely" {
    const gpa = std.testing.allocator;
    var prog: GrammarProgram = undefined;
    try compileJsonSchema(&prog, "{\"type\":\"object\"}");

    // 1. Appendix A.3: vi.vocab_size = 32 (1 word), out_mask covers 64 tokens (2 words).
    var slices32: [32]?[]const u8 = @splat("x");
    slices32[0] = "{";
    var vi32 = try VocabIndex.initFromSlices(gpa, &slices32, &.{});
    defer vi32.deinit(gpa);

    var mask64: [2]u32 = .{ 0xFFFF_FFFF, 0xFFFF_FFFF };
    var st = prog.initialState();
    vi32.fillAllowedTokenBitmask(&prog, &st, &mask64);
    try std.testing.expectEqual(@as(u32, 0x0000_0001), mask64[0]);
    try std.testing.expectEqual(@as(u32, 0), mask64[1]);

    // Also when program == null: trailing word for padded OOV tokens must stay 0!
    @memset(&mask64, 0xFFFF_FFFF);
    vi32.fillAllowedTokenBitmask(null, &st, &mask64);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), mask64[0]);
    try std.testing.expectEqual(@as(u32, 0), mask64[1]);

    // 2. vi.vocab_size = 96 (3 words) with out_mask covering 64 tokens (2 words): no panic, no OOB write!
    var slices96: [96]?[]const u8 = @splat("x");
    slices96[0] = "{";
    slices96[80] = "{";
    var vi96 = try VocabIndex.initFromSlices(gpa, &slices96, &.{});
    defer vi96.deinit(gpa);

    @memset(&mask64, 0xFFFF_FFFF);
    vi96.fillAllowedTokenBitmask(&prog, &st, &mask64);
    try std.testing.expect(isTokenAllowed(&mask64, 0));
    try std.testing.expect(!isTokenAllowed(&mask64, 1));

    @memset(&mask64, 0);
    vi96.fillAllowedTokenBitmask(null, &st, &mask64);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), mask64[0]);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), mask64[1]);

    // 3. Direct bitmask helper matches both 32-into-64 and 96-into-64 safely.
    @memset(&mask64, 0xFFFF_FFFF);
    fillAllowedTokenBitmaskDirect(&prog, &st, &slices32, &.{}, &mask64);
    try std.testing.expectEqual(@as(u32, 0x0000_0001), mask64[0]);
    try std.testing.expectEqual(@as(u32, 0), mask64[1]);

    @memset(&mask64, 0xFFFF_FFFF);
    fillAllowedTokenBitmaskDirect(&prog, &st, &slices96, &.{}, &mask64);
    try std.testing.expect(isTokenAllowed(&mask64, 0));
}

test "F12.1 VocabIndex.initFromTokenizer indexes sparse token IDs >= tokenCount" {
    const gpa = std.testing.allocator;
    const MockTok = struct {
        pub fn vocabSize(_: *const @This()) usize {
            return 27;
        }
        pub fn isSpecialToken(_: *const @This(), id: u32) bool {
            return id == 25;
        }
        pub fn tokenBytes(_: *const @This(), id: u32) error{UnknownTokenId}![]const u8 {
            return switch (id) {
                0 => "{",
                26 => "}",
                else => error.UnknownTokenId,
            };
        }
    };
    const tok = MockTok{};
    var vi = try VocabIndex.initFromTokenizer(gpa, &tok, &.{25});
    defer vi.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 27), vi.vocab_size);
    var prog: GrammarProgram = undefined;
    try compileJsonSchema(&prog, "{\"type\":\"object\"}");
    var st = prog.initialState();
    try std.testing.expect(vi.advanceToken(&prog, &st, &tok, 0));
    var mask: [1]u32 = .{0};
    vi.fillAllowedTokenBitmask(&prog, &st, &mask);
    try std.testing.expect(isTokenAllowed(&mask, 26));
}

test "N3 GrammarState records dropped_stacks when ambiguous branches exceed MAX_ACTIVE_STACKS" {
    var prog: GrammarProgram = undefined;
    // 20 ambiguous branches matching 'a' exceed MAX_ACTIVE_STACKS = 16 at initialState.
    const gbnf =
        \\root ::= "a" | "a" "b" | "a" "c" | "a" "d" | "a" "e" | "a" "f" | "a" "g" | "a" "h" | "a" "i" | "a" "j" | "a" "k" | "a" "l" | "a" "m" | "a" "n" | "a" "o" | "a" "p" | "a" "q" | "a" "r" | "a" "s" | "a" "t"
    ;
    try compileGbnf(&prog, gbnf);
    const st = prog.initialState();
    try std.testing.expectEqual(@as(u8, MAX_ACTIVE_STACKS), st.stack_count);
    try std.testing.expect(st.dropped_stacks > 0);
}

test "H1 dialect-aware ThinkingEnvelopeMode JSON/schema/GBNF and DeepSeek/Inkling2/Hy4 strict tool-call grammars" {
    // 1. `json_object` with `.already_in_think` (`starts_in_think = true`): requires closing `</think>` before `{...}`.
    {
        var prog: GrammarProgram = .{};
        try compileJsonObjectWithEnvelope(&prog, .{
            .thinking_mode = .already_in_think,
            .think_open = "<think>",
            .think_close = "</think>",
        });
        try std.testing.expect(prog.matchesComplete("reasoning with {braces} and 3 < 5 and partial </th\n</think>\n{\"ok\":true}"));
        try std.testing.expect(prog.matchesComplete("</think>{\"a\":1}"));
        try std.testing.expect(!prog.matchesComplete("unclosed reasoning {\"ok\":true}"));
        try std.testing.expect(!prog.matchesComplete("first</think>garbage after close</think>{\"ok\":true}"));
    }

    // 2. `json_schema` with Hy4 `<think:opensource>` .. `</think:opensource>` `.already_in_think`.
    {
        var prog: GrammarProgram = .{};
        const schema =
            \\{"type":"object","properties":{"ans":{"type":"integer"}},"required":["ans"],"additionalProperties":false}
        ;
        try compileJsonSchemaWithEnvelope(&prog, schema, .{
            .thinking_mode = .already_in_think,
            .think_open = "<think:opensource>",
            .think_close = "</think:opensource>",
        });
        try std.testing.expect(prog.matchesComplete("step 1 step 2</think:opensource>\n{\"ans\":42}"));
        try std.testing.expect(!prog.matchesComplete("{\"ans\":42}"));
    }

    // 3. `compileGbnfWithEnvelope` with `.optional_block` (`inkling2` `<|content_thinking|>` .. `<|end_message|>`).
    {
        var prog: GrammarProgram = .{};
        try compileGbnfWithEnvelope(&prog, "root ::= \"YES\" | \"NO\"", .{
            .thinking_mode = .optional_block,
            .think_open = "<|content_thinking|>",
            .think_close = "<|end_message|>",
        });
        try std.testing.expect(prog.matchesComplete("YES"));
        try std.testing.expect(prog.matchesComplete("<|content_thinking|>deliberate<|end_message|>\nNO"));
        try std.testing.expect(!prog.matchesComplete("<|content_thinking|>deliberate"));
    }

    const tool_specs = [_]ToolSchemaSpec{
        .{
            .name = "get_weather",
            .parameters_json =
            \\{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}
            ,
        },
    };

    // 4. DeepSeek strict tool-call envelope with `.already_in_think`.
    {
        var prog: GrammarProgram = .{};
        try compileStrictToolCallsWithOpts(&prog, &tool_specs, true, .{
            .format = .deepseek,
            .thinking_mode = .already_in_think,
            .think_open = "<think>",
            .think_close = "</think>",
        });
        const ds_out = "check weather</think><\xef\xbd\x9ctool\xe2\x96\x81calls\xe2\x96\x81begin\xef\xbd\x9c><\xef\xbd\x9ctool\xe2\x96\x81call\xe2\x96\x81begin\xef\xbd\x9c>function<\xef\xbd\x9ctool\xe2\x96\x81sep\xef\xbd\x9c>get_weather\n```json\n{\"city\":\"Tokyo\"}\n```<\xef\xbd\x9ctool\xe2\x96\x81call\xe2\x96\x81end\xef\xbd\x9c><\xef\xbd\x9ctool\xe2\x96\x81calls\xe2\x96\x81end\xef\xbd\x9c>";
        try std.testing.expect(prog.matchesComplete(ds_out));
        try std.testing.expect(!prog.matchesComplete("<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>"));
    }

    // 5. Inkling 2 strict tool-call envelope with `.optional_block`.
    {
        var prog: GrammarProgram = .{};
        try compileStrictToolCallsWithOpts(&prog, &tool_specs, true, .{
            .format = .inkling2_xml_json,
            .thinking_mode = .optional_block,
            .think_open = "<|content_thinking|>",
            .think_close = "<|end_message|>",
        });
        const ink_out = "<|content_thinking|>plan with x < y<|end_message|><|content_invoke_tool_json|>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Seoul\"}}<|end_message|>";
        try std.testing.expect(prog.matchesComplete(ink_out));
        const ink_cutoff_out = "<|content_thinking|>cut</<|end_message|><|message_model|><|content_text|><|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"city\":\"Seoul\"}<|end_message|>";
        try std.testing.expect(prog.matchesComplete(ink_cutoff_out));
        try std.testing.expect(!prog.matchesComplete("<|message_model|><|content_invoke_tool_json|>{\"city\":\"Seoul\"}<|end_message|>"));
    }

    // 6. Hy4 strict XML-arg tool-call envelope with `.already_in_think`.
    {
        var prog: GrammarProgram = .{};
        try compileStrictToolCallsWithOpts(&prog, &tool_specs, true, .{
            .format = .hy4_xml_arg,
            .thinking_mode = .already_in_think,
            .think_open = "<think:opensource>",
            .think_close = "</think:opensource>",
        });
        const hy_out = "plan</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>\"Osaka\"</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        try std.testing.expect(prog.matchesComplete(hy_out));
    }
}

test "M9.24 C22 grammar acceleration test suite" {
    comptime {
        _ = @import("grammar_accel_test.zig");
    }
}
