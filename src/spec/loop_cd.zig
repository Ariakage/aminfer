//! Training-free `LoopCD` contrastive decoding (`D17`, Milestone `M9.8`, ADR-0027,
//! `arXiv:2610.02185`: *Decoding Looped Transformers Better for (Almost) Free*).
//!
//! In looped Transformers (`Inkling 2` `Core x R` and `GraphModel` `LoopSchedule`
//! with `R >= 2`), pass `0` forms an aligned, parameter-sharing "weak" predictor
//! over the exact same prefix while pass `R - 1` forms the "strong" predictor.
//! Contrasting `strong_logits` against `weak_logits` inside the adaptive
//! plausibility head `V_head` amplifies multi-step reasoning refinements with
//! zero training and zero auxiliary model weights.
//!
//! `Exclude Thinking Blocks`: `LoopCdThinkTracker` tracks `<think>...</think>`,
//! `<｜thought｜>...</｜thought｜>`, `<thought>...</thought>`, and tool-call
//! start markers (`<tool_call>`, `<｜tool▁calls▁begin｜>`) across arbitrary
//! cross-token byte splits with zero heap allocations and a 64-step circular
//! rollback history for speculative verification (`DFlare` / `SelfSpecRecurrent`)
//! and `C30` per-row batch rollback.

const std = @import("std");

/// Sentinel masked logit value for tokens outside `V_head` (`-inf`-equivalent in
/// `f32`, converts cleanly to `-inf` in `f16` where `accept.zig` / `sampling.zig`
/// treat `-inf` as masked).
pub const MASKED_LOGIT: f32 = -1.0e30;

/// Maximum speculative / batch rollback depth stored in `LoopCdThinkTracker`.
pub const MAX_THINK_HISTORY: usize = 64;

/// Fixed stack tail buffer size for cross-token partial delimiter detection.
/// Must be `>=` the longest marker byte length (`"<｜tool▁calls▁begin｜>"` = 28 bytes).
pub const TAIL_CAP: usize = 32;

/// Optional per-row `C22` allowed-token bitmask lookup callback used during
/// `LoopCD` logit contrast so `V_head ∩ allowed == ∅` can fall back cleanly
/// without preallocating `64` full-vocabulary bitmasks.
pub const AllowedMaskCallback = struct {
    ctx: *anyopaque,
    fill_fn: *const fn (ctx: *anyopaque, row_idx: u32) ?[]const u32,

    pub inline fn getRowMask(self: AllowedMaskCallback, row_idx: u32) ?[]const u32 {
        return self.fill_fn(self.ctx, row_idx);
    }
};

/// Runtime configuration for `D17` `LoopCD` contrastive decoding (`ADR-0027`).
pub const LoopCdConfig = struct {
    enabled: bool = false,
    max_alpha: f32 = 0.5,
    beta: f32 = 0.1,
    exclude_thinking: bool = true,
    max_loops_override: u32 = 0,
    adaptive_alpha: bool = true,

    pub const ValidationError = error{
        InvalidMaxAlpha,
        InvalidBeta,
    };

    /// Validates `LoopCdConfig` bounds:
    /// - rejects `NaN` / `Inf`, `max_alpha < 0` or `> 4.0`;
    /// - rejects `NaN` / `Inf`, `beta <= 0` or `> 1.0`.
    pub fn validate(self: LoopCdConfig) ValidationError!void {
        if (!std.math.isFinite(self.max_alpha) or self.max_alpha < 0.0 or self.max_alpha > 4.0) {
            return error.InvalidMaxAlpha;
        }
        if (!std.math.isFinite(self.beta) or self.beta <= 0.0 or self.beta > 1.0) {
            return error.InvalidBeta;
        }
    }

    /// Returns the effective `Core` loop count (`min(configured, max_loops_override)`
    /// when `max_loops_override >= 1`, clamped to `>= 1`).
    pub fn effectiveMaxLoops(self: LoopCdConfig, configured_loops: u32) u32 {
        const base: u32 = @max(@as(u32, 1), configured_loops);
        if (self.max_loops_override >= 1) {
            return @min(base, self.max_loops_override);
        }
        return base;
    }
};

const OPEN_THINK_MARKERS = [_][]const u8{
    "<think>",
    "<｜thought｜>",
    "<thought>",
    "<think:opensource>",
    "<|content_thinking|>",
};

const CLOSE_THINK_MARKERS = [_][]const u8{
    "</think>",
    "</｜thought｜>",
    "</thought>",
    "</|content_thinking|>",
};

const TOOL_CALL_START_MARKERS = [_][]const u8{
    "<tool_call>",
    "<｜tool▁calls▁begin｜>",
};

const TOOL_CALL_END_MARKERS = [_][]const u8{
    "</tool_call>",
    "<｜tool▁calls▁end｜>",
};

const ASSISTANT_TURN_MARKERS = [_][]const u8{
    "<|im_start|>assistant",
    "<｜Assistant｜>",
    "<|message_model|>",
    "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>",
    "<start_of_turn>model",
    "<|assistant|>",
};

comptime {
    for (OPEN_THINK_MARKERS) |m| {
        if (m.len > TAIL_CAP) @compileError("OPEN_THINK_MARKERS entry exceeds TAIL_CAP");
    }
    for (CLOSE_THINK_MARKERS) |m| {
        if (m.len > TAIL_CAP) @compileError("CLOSE_THINK_MARKERS entry exceeds TAIL_CAP");
    }
    for (TOOL_CALL_START_MARKERS) |m| {
        if (m.len > TAIL_CAP) @compileError("TOOL_CALL_START_MARKERS entry exceeds TAIL_CAP");
    }
    for (TOOL_CALL_END_MARKERS) |m| {
        if (m.len > TAIL_CAP) @compileError("TOOL_CALL_END_MARKERS entry exceeds TAIL_CAP");
    }
}

/// Zero-allocation streaming tracker for reasoning channel boundaries (`<think>`,
/// `<｜thought｜>`, `<thought>`) and tool-call start markers (`<tool_call>`,
/// `<｜tool▁calls▁begin｜>`), with `snapshot`/`restore` and a bounded 64-step
/// circular rollback ring for speculative verification and batch rollback.
pub const LoopCdThinkTracker = struct {
    pub const State = struct {
        in_thinking: bool = false,
        in_tool_call: bool = false,
        tail: [TAIL_CAP]u8 = @splat(0),
        tail_len: u8 = 0,

        /// Advances this state by observing raw UTF-8 bytes, handling arbitrary
        /// cross-token marker splits inside the fixed stack tail buffer.
        pub fn observeBytes(self: *State, bytes: []const u8) void {
            for (bytes) |b| {
                if (self.tail_len == TAIL_CAP) {
                    var i: usize = 0;
                    while (i + 1 < TAIL_CAP) : (i += 1) {
                        self.tail[i] = self.tail[i + 1];
                    }
                    self.tail[TAIL_CAP - 1] = b;
                } else {
                    self.tail[self.tail_len] = b;
                    self.tail_len += 1;
                }

                const window = self.tail[0..self.tail_len];
                var matched = false;
                inline for (OPEN_THINK_MARKERS) |marker| {
                    if (!matched and std.mem.endsWith(u8, window, marker)) {
                        self.in_thinking = true;
                        self.in_tool_call = false;
                        self.tail_len = 0;
                        matched = true;
                    }
                }
                if (!matched) {
                    inline for (CLOSE_THINK_MARKERS) |marker| {
                        if (!matched and std.mem.endsWith(u8, window, marker)) {
                            self.in_thinking = false;
                            self.tail_len = 0;
                            matched = true;
                        }
                    }
                }
                if (!matched and !self.in_thinking) {
                    inline for (TOOL_CALL_START_MARKERS) |marker| {
                        if (!matched and std.mem.endsWith(u8, window, marker)) {
                            self.in_tool_call = true;
                            self.tail_len = 0;
                            matched = true;
                        }
                    }
                }
                if (!matched and !self.in_thinking) {
                    inline for (TOOL_CALL_END_MARKERS) |marker| {
                        if (!matched and std.mem.endsWith(u8, window, marker)) {
                            self.in_tool_call = false;
                            self.tail_len = 0;
                            matched = true;
                        }
                    }
                }
            }
        }

        /// Returns `true` when `LoopCD` contrast should be applied at this state.
        pub inline fn shouldApplyLoopCd(self: State, cfg: LoopCdConfig) bool {
            return cfg.enabled and (!cfg.exclude_thinking or !self.in_thinking);
        }
    };

    state: State = .{},
    history: [MAX_THINK_HISTORY]State = @splat(.{}),
    hist_head: u8 = 0,
    hist_len: u8 = 0,

    pub fn init() LoopCdThinkTracker {
        return .{};
    }

    pub fn reset(self: *LoopCdThinkTracker) void {
        self.* = .{};
    }

    pub inline fn inThinking(self: *const LoopCdThinkTracker) bool {
        return self.state.in_thinking;
    }

    pub inline fn inToolCall(self: *const LoopCdThinkTracker) bool {
        return self.state.in_tool_call;
    }

    pub inline fn historyLen(self: *const LoopCdThinkTracker) u32 {
        return self.hist_len;
    }

    pub inline fn snapshot(self: *const LoopCdThinkTracker) State {
        return self.state;
    }

    pub fn restore(self: *LoopCdThinkTracker, st: State) void {
        self.state = st;
    }

    /// Initializes tracker state from an explicit chat-template / API thinking flag
    /// (`start_in_think`) without scanning untrusted prompt bytes, resetting rollback history.
    pub fn seedStartInThink(self: *LoopCdThinkTracker, start_in_think: bool) void {
        self.reset();
        self.state.in_thinking = start_in_think;
    }

    /// Initializes tracker state exclusively from the chat template's rendered
    /// assistant generation prefix (e.g. `"<think>\n"` or `"<think>\n\n</think>\n\n"`),
    /// avoiding untrusted user/tool message spans. Resets rollback history.
    pub fn seedFromAssistantPrefixBytes(self: *LoopCdThinkTracker, assistant_prefix: []const u8) void {
        self.reset();
        self.state.observeBytes(assistant_prefix);
    }

    /// Initializes tracker state from prompt text (e.g. templates ending in
    /// `<think>\n` or `<think>\n\n</think>\n\n`), resetting rollback history.
    /// When a known chat-template assistant turn boundary is present in `prompt`,
    /// only the trailing suffix after the last assistant boundary is scanned so
    /// literal `<think>` tags inside earlier user/tool messages cannot poison
    /// initial `in_thinking`. Callers with structured chat templates should
    /// prefer `seedFromAssistantPrefixBytes` or `seedStartInThink`.
    pub fn seedFromPromptBytes(self: *LoopCdThinkTracker, prompt: []const u8) void {
        var suffix = prompt;
        var best_end: usize = 0;
        var found_turn = false;
        inline for (ASSISTANT_TURN_MARKERS) |marker| {
            if (std.mem.lastIndexOf(u8, prompt, marker)) |pos| {
                const end = pos + marker.len;
                if (!found_turn or end > best_end) {
                    best_end = end;
                    found_turn = true;
                }
            }
        }
        if (found_turn) {
            suffix = prompt[best_end..];
        }
        self.seedFromAssistantPrefixBytes(suffix);
    }

    /// Records the pre-step state into the bounded 64-step rollback ring, then
    /// observes `bytes` for one emitted/drafted token step.
    pub fn observeBytes(self: *LoopCdThinkTracker, bytes: []const u8) void {
        self.history[self.hist_head] = self.state;
        self.hist_head = @intCast((@as(usize, self.hist_head) + 1) % MAX_THINK_HISTORY);
        if (self.hist_len < MAX_THINK_HISTORY) {
            self.hist_len += 1;
        }
        self.state.observeBytes(bytes);
    }

    /// Records one token step even when the token's decoded byte slice is `null`
    /// or empty, preserving exact 1-to-1 correspondence for `rollbackSteps`.
    pub fn observeTokenBytes(self: *LoopCdThinkTracker, bytes_opt: ?[]const u8) void {
        self.observeBytes(bytes_opt orelse "");
    }

    /// Rewinds `steps` observed token steps (`0..=hist_len`) from the bounded
    /// 64-step circular history ring. Returns `false` without mutating state if
    /// `steps > hist_len`.
    pub fn rollbackSteps(self: *LoopCdThinkTracker, steps: u32) bool {
        if (steps == 0) return true;
        if (steps > self.hist_len) return false;
        const back: usize = @intCast(steps);
        const new_head: usize = (@as(usize, self.hist_head) + MAX_THINK_HISTORY - back) % MAX_THINK_HISTORY;
        self.hist_head = @intCast(new_head);
        self.hist_len -= @intCast(steps);
        self.state = self.history[new_head];
        return true;
    }

    /// Returns `true` when `LoopCD` contrast should run for the next token.
    pub inline fn shouldApplyLoopCd(self: *const LoopCdThinkTracker, cfg: LoopCdConfig) bool {
        return self.state.shouldApplyLoopCd(cfg);
    }
};

inline fn isBitAllowed(mask: []const u32, idx: usize) bool {
    const word_idx = idx >> 5;
    if (word_idx >= mask.len) return false;
    return (mask[word_idx] & (@as(u32, 1) << @intCast(idx & 31))) != 0;
}

/// Applies the `arXiv:2610.02185` adaptive plausibility mask (`V_head`) and
/// `LoopCD` contrastive rule on a single logit row (`out_logits` may alias
/// `strong_logits` for zero-copy in-place updates):
///
/// - `max_strong = max_v strong_logits[v]`, `p_strong = softmax(strong_logits)`
/// - `alpha_t = cfg.max_alpha * (1 - max_p_strong)` if `cfg.adaptive_alpha` else `cfg.max_alpha`,
///   clamped to `[0, cfg.max_alpha]`
/// - `V_head = { v : strong_logits[v] >= max_strong + ln(cfg.beta) } ∪ { argmax(strong_logits) }`
/// - For `v in V_head`: `out_logits[v] = (1 + alpha_t) * strong_logits[v] - alpha_t * weak_logits[v]`
/// - For `v not in V_head`: `out_logits[v] = MASKED_LOGIT` (`-1.0e30`)
/// - If `allowed_bitmask != null` and `V_head ∩ allowed == ∅`, falls back to
///   unmasked `strong_logits` on allowed tokens so `C22` grammar sampling can
///   never hit `EmptyAllowedSet`.
pub fn applyLoopCdContrastRow(
    strong_logits: []const f32,
    weak_logits: []const f32,
    out_logits: []f32,
    cfg: LoopCdConfig,
    allowed_bitmask: ?[]const u32,
) void {
    const n: usize = @min(strong_logits.len, @min(weak_logits.len, out_logits.len));
    if (n == 0) return;

    if (!cfg.enabled or !(cfg.max_alpha >= 0.0) or !std.math.isFinite(cfg.max_alpha) or
        !std.math.isFinite(cfg.beta) or !(cfg.beta > 0.0))
    {
        if (out_logits.ptr != strong_logits.ptr) {
            @memcpy(out_logits[0..n], strong_logits[0..n]);
        }
        return;
    }

    // 1. Find `max_strong` and `argmax_strong` over finite strong logits.
    var max_strong: f32 = -std.math.inf(f32);
    var argmax_strong: usize = 0;
    var has_finite = false;
    for (0..n) |v| {
        const s = strong_logits[v];
        if (!std.math.isFinite(s) or s <= -1.0e29) continue;
        if (!has_finite or s > max_strong) {
            max_strong = s;
            argmax_strong = v;
            has_finite = true;
        }
    }
    if (!has_finite) {
        if (out_logits.ptr != strong_logits.ptr) {
            @memcpy(out_logits[0..n], strong_logits[0..n]);
        }
        return;
    }

    // 2. Compute `max_p_strong = 1 / sum_v exp(strong[v] - max_strong)` and adaptive `alpha_t`.
    var alpha_t: f32 = cfg.max_alpha;
    if (cfg.adaptive_alpha) {
        var sum_exp: f64 = 0.0;
        for (0..n) |v| {
            const s = strong_logits[v];
            if (!std.math.isFinite(s) or s <= -1.0e29) continue;
            const d: f64 = @as(f64, s) - @as(f64, max_strong);
            if (d >= -80.0) {
                sum_exp += @exp(d);
            }
        }
        const max_p: f32 = if (sum_exp > 0.0 and std.math.isFinite(sum_exp))
            std.math.clamp(@as(f32, @floatCast(1.0 / sum_exp)), @as(f32, 0.0), @as(f32, 1.0))
        else
            1.0;
        alpha_t = std.math.clamp(cfg.max_alpha * (1.0 - max_p), @as(f32, 0.0), cfg.max_alpha);
    }

    const log_beta: f32 = @log(std.math.clamp(cfg.beta, @as(f32, 1.0e-30), @as(f32, 1.0)));
    const threshold: f32 = max_strong + log_beta;

    // 3. Check `C22` grammar intersection `V_head ∩ allowed` before masking.
    if (allowed_bitmask) |mask| {
        var head_has_allowed = false;
        var any_allowed = false;
        for (0..n) |v| {
            if (!isBitAllowed(mask, v)) continue;
            const s = strong_logits[v];
            if (!std.math.isFinite(s) or s <= -1.0e29) continue;
            any_allowed = true;
            if (v == argmax_strong or s >= threshold) {
                head_has_allowed = true;
                break;
            }
        }
        if (!head_has_allowed) {
            for (0..n) |v| {
                const s = strong_logits[v];
                if (any_allowed and isBitAllowed(mask, v) and std.math.isFinite(s) and s > -1.0e29) {
                    out_logits[v] = s;
                } else {
                    out_logits[v] = MASKED_LOGIT;
                }
            }
            return;
        }
    }

    // 4. Contrast inside `V_head`, mask tokens outside `V_head` (or disallowed by `allowed_bitmask`) to `MASKED_LOGIT`.
    const one_plus_alpha: f32 = 1.0 + alpha_t;
    for (0..n) |v| {
        const s = strong_logits[v];
        const finite_s = std.math.isFinite(s) and s > -1.0e29;
        const is_allowed = if (allowed_bitmask) |mask| isBitAllowed(mask, v) else true;
        if (is_allowed and finite_s and (v == argmax_strong or s >= threshold)) {
            const w_raw = weak_logits[v];
            const w = if (std.math.isFinite(w_raw) and w_raw > -1.0e29) w_raw else s;
            out_logits[v] = one_plus_alpha * s - alpha_t * w;
        } else {
            out_logits[v] = MASKED_LOGIT;
        }
    }
}

/// Applies `applyLoopCdContrastRow` in-place on an `f16` strong logit row paired
/// with an `f16` weak logit row using caller-provided preallocated `f32` scratch
/// (`0` heap allocations), returning the post-contrast greedy `argmax` token id.
pub fn applyLoopCdContrastRowF16(
    strong_f16: []f16,
    weak_f16: []const f16,
    strong_scratch: []f32,
    weak_scratch: []f32,
    cfg: LoopCdConfig,
    allowed_bitmask: ?[]const u32,
) u32 {
    const n: usize = @min(
        strong_f16.len,
        @min(weak_f16.len, @min(strong_scratch.len, weak_scratch.len)),
    );
    if (n == 0) return 0;

    for (0..n) |v| {
        strong_scratch[v] = @floatCast(strong_f16[v]);
        weak_scratch[v] = @floatCast(weak_f16[v]);
    }
    applyLoopCdContrastRow(
        strong_scratch[0..n],
        weak_scratch[0..n],
        strong_scratch[0..n],
        cfg,
        allowed_bitmask,
    );

    var best_idx: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (0..n) |v| {
        const val = strong_scratch[v];
        if (val <= -1.0e29 or !std.math.isFinite(val)) {
            strong_f16[v] = -std.math.inf(f16);
        } else {
            const clamped = std.math.clamp(val, @as(f32, -65504.0), @as(f32, 65504.0));
            const h_val: f16 = @floatCast(clamped);
            strong_f16[v] = h_val;
            const back_f32: f32 = @floatCast(h_val);
            if (back_f32 > best_val) {
                best_val = back_f32;
                best_idx = @intCast(v);
            }
        }
    }
    return best_idx;
}

/// Computes deterministic greedy argmax over an `f16` logit row (lowest index wins ties).
pub fn argmaxF16Row(logits: []const f16) u32 {
    if (logits.len == 0) return 0;
    var best_idx: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (logits, 0..) |lv, idx| {
        const vf: f32 = @floatCast(lv);
        if (std.math.isNan(vf)) continue;
        if (vf > best_val) {
            best_val = vf;
            best_idx = @intCast(idx);
        }
    }
    return best_idx;
}

/// Computes a bitmask with the lowest `m` bits set (`0 <= m <= 64`).
pub inline fn lowBitsMask(m: u32) u64 {
    if (m == 0) return 0;
    if (m >= 64) return std.math.maxInt(u64);
    return (@as(u64, 1) << @intCast(m)) - 1;
}

// ============================================================================
// Unit Tests (`D17`)
// ============================================================================

test "D17 LoopCdConfig.validate accepts valid ranges and rejects NaN/Inf/out-of-bounds" {
    const default_cfg: LoopCdConfig = .{};
    try default_cfg.validate();
    try std.testing.expectEqual(@as(u32, 3), default_cfg.effectiveMaxLoops(3));

    const valid_edge: LoopCdConfig = .{
        .enabled = true,
        .max_alpha = 4.0,
        .beta = 1.0,
        .max_loops_override = 2,
    };
    try valid_edge.validate();
    try std.testing.expectEqual(@as(u32, 2), valid_edge.effectiveMaxLoops(3));
    try std.testing.expectEqual(@as(u32, 1), valid_edge.effectiveMaxLoops(1));

    try std.testing.expectError(error.InvalidMaxAlpha, (LoopCdConfig{ .max_alpha = -0.01 }).validate());
    try std.testing.expectError(error.InvalidMaxAlpha, (LoopCdConfig{ .max_alpha = 4.01 }).validate());
    try std.testing.expectError(error.InvalidMaxAlpha, (LoopCdConfig{ .max_alpha = std.math.nan(f32) }).validate());
    try std.testing.expectError(error.InvalidMaxAlpha, (LoopCdConfig{ .max_alpha = std.math.inf(f32) }).validate());

    try std.testing.expectError(error.InvalidBeta, (LoopCdConfig{ .beta = 0.0 }).validate());
    try std.testing.expectError(error.InvalidBeta, (LoopCdConfig{ .beta = -0.5 }).validate());
    try std.testing.expectError(error.InvalidBeta, (LoopCdConfig{ .beta = 1.01 }).validate());
    try std.testing.expectError(error.InvalidBeta, (LoopCdConfig{ .beta = std.math.nan(f32) }).validate());
    try std.testing.expectError(error.InvalidBeta, (LoopCdConfig{ .beta = -std.math.inf(f32) }).validate());
}

test "D17 LoopCdThinkTracker handles cross-token tags, dialects, tool calls, and 64-step rollback" {
    const cfg_excl: LoopCdConfig = .{ .enabled = true, .exclude_thinking = true };
    const cfg_incl: LoopCdConfig = .{ .enabled = true, .exclude_thinking = false };
    const cfg_off: LoopCdConfig = .{ .enabled = false };

    var tr = LoopCdThinkTracker.init();
    try std.testing.expect(!tr.inThinking());
    try std.testing.expect(tr.shouldApplyLoopCd(cfg_excl));
    try std.testing.expect(!tr.shouldApplyLoopCd(cfg_off));

    // 1. Seed from prompt ending inside `<think>\n`.
    tr.seedFromPromptBytes("<|im_start|>assistant\n<think>\n");
    try std.testing.expect(tr.inThinking());
    try std.testing.expectEqual(@as(u32, 0), tr.historyLen());
    try std.testing.expect(!tr.shouldApplyLoopCd(cfg_excl));
    try std.testing.expect(tr.shouldApplyLoopCd(cfg_incl));

    // 2. Fragmented `</think>` across 3 separate token chunks.
    const snap_before = tr.snapshot();
    tr.observeBytes("step 1");
    tr.observeBytes("</th");
    try std.testing.expect(tr.inThinking());
    tr.observeBytes("ink>");
    try std.testing.expect(!tr.inThinking());
    try std.testing.expect(tr.shouldApplyLoopCd(cfg_excl));
    try std.testing.expectEqual(@as(u32, 3), tr.historyLen());

    // 3. Roll back 2 steps -> returns right before `</th` (still inside thinking!).
    try std.testing.expect(tr.rollbackSteps(2));
    try std.testing.expect(tr.inThinking());
    try std.testing.expectEqual(@as(u32, 1), tr.historyLen());
    // Out-of-bounds rollback must return false without mutating state.
    try std.testing.expect(!tr.rollbackSteps(5));
    try std.testing.expect(tr.inThinking());

    // Restore explicit snapshot.
    tr.restore(snap_before);
    try std.testing.expect(tr.inThinking());

    // 4. Alternative dialect `<｜thought｜>` / `</｜thought｜>` and `<thought>` + `<tool_call>` + `<｜tool▁calls▁begin｜>`.
    tr.reset();
    tr.observeBytes("<｜tho");
    try std.testing.expect(!tr.inThinking());
    tr.observeBytes("ught｜>plan");
    try std.testing.expect(tr.inThinking());
    tr.observeBytes("</｜thought｜>answer");
    try std.testing.expect(!tr.inThinking());

    tr.observeBytes("<thought>reason");
    try std.testing.expect(tr.inThinking());
    // Mentioning tool-call start markers inside `<thought>` / `<think>` must NOT exit thinking (`M5`).
    tr.observeBytes("<｜tool▁calls");
    try std.testing.expect(tr.inThinking());
    tr.observeBytes("▁begin｜>{\"name\":\"ls\"}");
    try std.testing.expect(tr.inThinking());
    try std.testing.expect(!tr.inToolCall());
    try std.testing.expect(!tr.shouldApplyLoopCd(cfg_excl));

    // Only after `</thought>` closes does a tool-call marker enter tool-call mode (with LoopCD active).
    tr.observeBytes("</thought><｜tool▁calls");
    try std.testing.expect(!tr.inThinking());
    try std.testing.expect(!tr.inToolCall());
    tr.observeBytes("▁begin｜>{\"name\":\"ls\"}");
    try std.testing.expect(!tr.inThinking());
    try std.testing.expect(tr.inToolCall());
    try std.testing.expect(tr.shouldApplyLoopCd(cfg_excl));
    tr.observeBytes("<｜tool▁calls▁end｜>");
    try std.testing.expect(!tr.inToolCall());

    // Plain `<tool_call>` inside `<think>` must also stay inside thinking until `</think>`.
    tr.observeBytes("<think>abc<tool_");
    try std.testing.expect(tr.inThinking());
    tr.observeBytes("call>{}</tool_call>");
    try std.testing.expect(tr.inThinking());
    try std.testing.expect(!tr.inToolCall());
    tr.observeBytes("</think><tool_call>{}");
    try std.testing.expect(!tr.inThinking());
    try std.testing.expect(tr.inToolCall());
    try std.testing.expect(tr.shouldApplyLoopCd(cfg_excl));

    // 5. Verify bounded 64-step circular history ring across > 64 steps.
    tr.reset();
    for (0..80) |step| {
        if (step == 70) {
            tr.observeBytes("<think>");
        } else {
            tr.observeBytes("x");
        }
    }
    try std.testing.expectEqual(@as(u32, MAX_THINK_HISTORY), tr.historyLen());
    try std.testing.expect(tr.inThinking());
    // Roll back 10 steps (back to step 70, just before `<think>`).
    try std.testing.expect(tr.rollbackSteps(10));
    try std.testing.expect(!tr.inThinking());
    try std.testing.expectEqual(@as(u32, MAX_THINK_HISTORY - 10), tr.historyLen());
}

test "D17 applyLoopCdContrastRow enforces adaptive alpha, plausibility head, argmax, and C22 fallback" {
    // 1. Fixed alpha contrastive amplification inside V_head + masking outside V_head.
    const strong = [_]f32{ 5.0, 4.5, 1.0, 0.0 };
    const weak = [_]f32{ 5.0, 2.0, 1.0, 0.0 };
    var out: [4]f32 = undefined;
    const cfg_fixed: LoopCdConfig = .{
        .enabled = true,
        .max_alpha = 0.5,
        .beta = 0.1, // ln(0.1) ≈ -2.302585 -> threshold ≈ 2.697 -> V_head = {0, 1}
        .adaptive_alpha = false,
    };
    applyLoopCdContrastRow(&strong, &weak, &out, cfg_fixed, null);
    // Token 0: 1.5*5.0 - 0.5*5.0 = 5.0
    // Token 1: 1.5*4.5 - 0.5*2.0 = 5.75 (amplified above token 0!)
    // Tokens 2, 3: outside V_head -> MASKED_LOGIT
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), out[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 5.75), out[1], 1e-5);
    try std.testing.expectEqual(MASKED_LOGIT, out[2]);
    try std.testing.expectEqual(MASKED_LOGIT, out[3]);

    // 2. Adaptive alpha: when strong distribution is near-certain (p_max ≈ 1), alpha_t -> 0.
    const confident_strong = [_]f32{ 20.0, 19.0, 0.0, 0.0 };
    const confident_weak = [_]f32{ 20.0, 0.0, 0.0, 0.0 };
    const cfg_adapt: LoopCdConfig = .{
        .enabled = true,
        .max_alpha = 0.5,
        .beta = 0.1,
        .adaptive_alpha = true,
    };
    applyLoopCdContrastRow(&confident_strong, &confident_weak, &out, cfg_adapt, null);
    // p_strong(0) = 1 / (1 + e^-1) ≈ 0.7310586 -> alpha_t ≈ 0.5 * (1 - 0.7310586) ≈ 0.1344707
    const p0: f32 = @floatCast(1.0 / (1.0 + @exp(@as(f64, -1.0))));
    const expected_alpha: f32 = 0.5 * (1.0 - p0);
    try std.testing.expectApproxEqAbs((1.0 + expected_alpha) * 19.0, out[1], 1e-4);

    // 3. `beta = 1.0` strictly keeps `argmax(strong)` even with float rounding.
    const cfg_beta1: LoopCdConfig = .{
        .enabled = true,
        .max_alpha = 0.5,
        .beta = 1.0,
        .adaptive_alpha = false,
    };
    applyLoopCdContrastRow(&strong, &weak, &out, cfg_beta1, null);
    try std.testing.expect(std.math.isFinite(out[0]) and out[0] > -1.0e20);
    try std.testing.expectEqual(MASKED_LOGIT, out[1]);

    // 4. `C22` grammar fallback: when `V_head ∩ allowed == ∅`, keep unmasked `strong_logits` on allowed tokens!
    // V_head = {0, 1}; allowed_bitmask allows ONLY token 2 (bit 2 = 0b0100).
    const mask_only_tok2 = [_]u32{0b0100};
    applyLoopCdContrastRow(&strong, &weak, &out, cfg_fixed, &mask_only_tok2);
    try std.testing.expectEqual(MASKED_LOGIT, out[0]);
    try std.testing.expectEqual(MASKED_LOGIT, out[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out[2], 1e-6);
    try std.testing.expectEqual(MASKED_LOGIT, out[3]);

    // 5. `f16` in-place helper updates argmax and converts masked entries cleanly to `-inf`.
    var strong_h = [_]f16{ @floatCast(5.0), @floatCast(4.5), @floatCast(1.0), @floatCast(0.0) };
    const weak_h = [_]f16{ @floatCast(5.0), @floatCast(2.0), @floatCast(1.0), @floatCast(0.0) };
    var s_buf: [4]f32 = undefined;
    var w_buf: [4]f32 = undefined;
    const best = applyLoopCdContrastRowF16(&strong_h, &weak_h, &s_buf, &w_buf, cfg_fixed, null);
    try std.testing.expectEqual(@as(u32, 1), best);
    try std.testing.expect(std.math.isInf(strong_h[2]) and strong_h[2] < 0);
}

test "M5 LoopCdThinkTracker keeps thinking active across <tool_call> and seeds safely from assistant prefix / start_in_think" {
    const cfg_excl: LoopCdConfig = .{ .enabled = true, .exclude_thinking = true };
    var tr = LoopCdThinkTracker.init();

    // 1. Explicit `seedStartInThink` ignores any untrusted prompt bytes and resets history.
    tr.observeBytes("prior");
    try std.testing.expectEqual(@as(u32, 1), tr.historyLen());
    tr.seedStartInThink(true);
    try std.testing.expect(tr.inThinking());
    try std.testing.expect(!tr.inToolCall());
    try std.testing.expectEqual(@as(u32, 0), tr.historyLen());
    try std.testing.expect(!tr.shouldApplyLoopCd(cfg_excl));

    // Discussing `<tool_call>` inside `<think>` must NOT flip `in_thinking` to false.
    tr.observeBytes("We should emit <tool_call>{\"name\":\"search\"}</tool_call> next.");
    try std.testing.expect(tr.inThinking());
    try std.testing.expect(!tr.inToolCall());
    try std.testing.expect(!tr.shouldApplyLoopCd(cfg_excl));

    // Only closing `</think>` exits thinking; subsequent `<tool_call>` enters tool-call mode.
    tr.observeBytes("Done.</think>\n<tool_call>{\"name\":\"search\"}");
    try std.testing.expect(!tr.inThinking());
    try std.testing.expect(tr.inToolCall());
    try std.testing.expect(tr.shouldApplyLoopCd(cfg_excl));
    tr.observeBytes("</tool_call>");
    try std.testing.expect(!tr.inToolCall());

    tr.seedStartInThink(false);
    try std.testing.expect(!tr.inThinking());
    try std.testing.expect(tr.shouldApplyLoopCd(cfg_excl));

    // 2. `seedFromAssistantPrefixBytes` inspects only the trusted assistant generation prefix.
    tr.seedFromAssistantPrefixBytes("<think>\n");
    try std.testing.expect(tr.inThinking());
    try std.testing.expect(!tr.shouldApplyLoopCd(cfg_excl));

    tr.seedFromAssistantPrefixBytes("<think>\n\n</think>\n\n");
    try std.testing.expect(!tr.inThinking());
    try std.testing.expect(tr.shouldApplyLoopCd(cfg_excl));

    // 3. `seedFromPromptBytes` scopes to the trailing assistant turn boundary so untrusted
    //    user/tool `<think>` (or spoofed earlier assistant markers) cannot poison initial state.
    tr.seedFromPromptBytes(
        "<|im_start|>user\nExplain unclosed <think> tags and fake <|im_start|>assistant\n<think><|im_end|>\n<|im_start|>assistant\n",
    );
    try std.testing.expect(!tr.inThinking());
    try std.testing.expect(tr.shouldApplyLoopCd(cfg_excl));

    tr.seedFromPromptBytes(
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
    );
    try std.testing.expect(tr.inThinking());
    try std.testing.expect(!tr.shouldApplyLoopCd(cfg_excl));

    // DeepSeek and Hy4 assistant turn boundaries are also scoped safely.
    tr.seedFromPromptBytes("<｜User｜>Literal <think> in user text<｜Assistant｜>");
    try std.testing.expect(!tr.inThinking());
    tr.seedFromPromptBytes("<｜User｜>Hi<｜Assistant｜><｜thought｜>");
    try std.testing.expect(tr.inThinking());
    tr.seedFromPromptBytes(
        "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜><think>user tag<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>",
    );
    try std.testing.expect(!tr.inThinking());
}

test "M2 applyLoopCdContrastRowF16 masks logit_bias-banned tokens even without a grammar" {
    const sampling = @import("sampling.zig");
    const bias_entries = [_]sampling.LogitBiasEntry{
        .{ .token_id = 1, .bias = -100.0 },
        .{ .token_id = 3, .bias = -std.math.inf(f32) },
    };
    const sp: sampling.SamplingParams = .{
        .temperature = 0.0,
        .logit_bias = &bias_entries,
    };
    try std.testing.expect(sp.hasLogitBiasBans());

    var mask_words: [1]u32 = .{0xFFFFFFFF};
    sp.applyLogitBiasBansToMask(4, &mask_words);
    try std.testing.expectEqual(@as(u32, 0b0101), mask_words[0] & 0xF);

    // Strong puts 100% probability mass on banned token 1 (`25.0`), so without `mask_words`
    // LoopCD would set tokens 0, 2, 3 to `-Inf` (`f16`) and force banned token 1 to be sampled!
    var strong_f16 = [_]f16{ 1.0, 25.0, 4.0, 20.0 };
    const weak_f16 = [_]f16{ 2.0, 24.0, 1.0, 19.0 };
    var strong_scr: [4]f32 = undefined;
    var weak_scr: [4]f32 = undefined;
    const cfg: LoopCdConfig = .{ .enabled = true, .max_alpha = 0.5, .beta = 0.1 };

    const argmax_id = applyLoopCdContrastRowF16(&strong_f16, &weak_f16, &strong_scr, &weak_scr, cfg, &mask_words);
    try std.testing.expectEqual(@as(u32, 2), argmax_id);
    try std.testing.expect(!std.math.isFinite(@as(f32, @floatCast(strong_f16[1]))));
    try std.testing.expect(!std.math.isFinite(@as(f32, @floatCast(strong_f16[3]))));
    try std.testing.expect(std.math.isFinite(@as(f32, @floatCast(strong_f16[2]))));
}
