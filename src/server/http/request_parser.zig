//! OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`,
//! `/v1/rerank`) and Anthropic (`/v1/messages`) JSON request parsing & Base64 media decoding.

const std = @import("std");
const ngram_nvme = @import("../../spec/ngram_nvme.zig");
const sampling_mod = @import("../../spec/sampling.zig");
const tokenizer_mod = @import("../../model/tokenizer.zig");
const chat_template = @import("../../model/chat_template.zig");
const types = @import("types.zig");
const framing = @import("framing_json.zig");

const DEFAULT_MAX_TOKENS = types.DEFAULT_MAX_TOKENS;
const EmbedEncodingFormat = types.EmbedEncodingFormat;
const EmbedRequest = types.EmbedRequest;
const Endpoint = types.Endpoint;
const FimTokens = types.FimTokens;
const LoopCdRequestParams = types.LoopCdRequestParams;
const MAX_COMPLETION_TOKEN_IDS = types.MAX_COMPLETION_TOKEN_IDS;
const MAX_EMBEDDING_DIM = types.MAX_EMBEDDING_DIM;
const MAX_EMBEDDING_INPUTS = types.MAX_EMBEDDING_INPUTS;
const MAX_MEDIA_ITEMS_PER_REQUEST = types.MAX_MEDIA_ITEMS_PER_REQUEST;
const MAX_NGRAM_DOMAIN_BYTES = types.MAX_NGRAM_DOMAIN_BYTES;
const MAX_RERANK_DOCS = types.MAX_RERANK_DOCS;
const MAX_RESPONSE_ID_BYTES = types.MAX_RESPONSE_ID_BYTES;
const MAX_TOOLS_PER_REQUEST = types.MAX_TOOLS_PER_REQUEST;
const MAX_TOOL_CALL_ID_BYTES = types.MAX_TOOL_CALL_ID_BYTES;
const MAX_TOOL_NAME_BYTES = types.MAX_TOOL_NAME_BYTES;
const MediaAttachment = types.MediaAttachment;
const MediaKind = types.MediaKind;
const ParseError = types.ParseError;
const ParsedRequest = types.ParsedRequest;
const ParsedToolSpec = types.ParsedToolSpec;
const ReasoningEffort = types.ReasoningEffort;
const ReasoningSummaryMode = types.ReasoningSummaryMode;
const RerankRequest = types.RerankRequest;
const ResponseFormatKind = types.ResponseFormatKind;
const ToolChoiceMode = types.ToolChoiceMode;
const parseModelTag = types.parseModelTag;
const FixedWriter = framing.FixedWriter;
const JsonReader = framing.JsonReader;
const hexNibble = framing.hexNibble;
const verifyThinkingSignature = framing.verifyThinkingSignature;

fn appendContentValueEx(reader: *JsonReader, dst: *FixedWriter, out_cache_control: ?*bool) ParseError!void {
    const ch = reader.peek() orelse return error.InvalidJson;
    switch (ch) {
        '"' => try reader.readStringInto(dst),
        'n' => {
            if (!reader.consumeKeyword("null")) return error.InvalidJson;
        },
        '[' => {
            reader.pos += 1;
            if (reader.peek() == ']') {
                reader.pos += 1;
                return;
            }
            while (true) {
                const elem_ch = reader.peek() orelse return error.InvalidJson;
                if (elem_ch == '"') {
                    try reader.readStringInto(dst);
                } else if (elem_ch == '{') {
                    reader.pos += 1;
                    var block_type_buf: [32]u8 = undefined;
                    var block_type: []const u8 = "";
                    var text_slice: ?[]const u8 = null;
                    var name_buf: [MAX_TOOL_NAME_BYTES]u8 = undefined;
                    var name_slice: []const u8 = "";
                    var id_buf: [MAX_TOOL_CALL_ID_BYTES]u8 = undefined;
                    var id_slice: []const u8 = "";
                    var input_slice: ?[]const u8 = null;
                    var content_slice: ?[]const u8 = null;
                    var is_error_flag: bool = false;

                    if (reader.peek() != '}') {
                        while (true) {
                            var key_buf: [64]u8 = undefined;
                            const maybe_key = try reader.readKeyOrSkip(&key_buf);
                            try reader.expectByte(':');
                            if (maybe_key) |key| {
                                if (std.mem.eql(u8, key, "type")) {
                                    if (reader.peek() == '"') {
                                        block_type = reader.readSmallString(&block_type_buf) catch |err| switch (err) {
                                            error.BufferTooSmall => "",
                                            else => return err,
                                        };
                                    } else {
                                        try reader.skipValue(2);
                                    }
                                } else if (std.mem.eql(u8, key, "text")) {
                                    text_slice = try reader.captureValueSlice(2);
                                } else if (std.mem.eql(u8, key, "name")) {
                                    if (reader.peek() == '"') {
                                        name_slice = try reader.readSmallString(&name_buf);
                                    } else {
                                        try reader.skipValue(2);
                                    }
                                } else if (std.mem.eql(u8, key, "id") or std.mem.eql(u8, key, "tool_use_id")) {
                                    if (reader.peek() == '"') {
                                        id_slice = reader.readSmallString(&id_buf) catch |err| switch (err) {
                                            error.BufferTooSmall => "",
                                            else => return err,
                                        };
                                    } else {
                                        try reader.skipValue(2);
                                    }
                                } else if (std.mem.eql(u8, key, "input")) {
                                    input_slice = try reader.captureValueSlice(2);
                                } else if (std.mem.eql(u8, key, "content")) {
                                    content_slice = try reader.captureValueSlice(2);
                                } else if (std.mem.eql(u8, key, "is_error")) {
                                    if (!reader.consumeKeyword("null")) {
                                        is_error_flag = try reader.readBool();
                                    }
                                } else if (std.mem.eql(u8, key, "cache_control")) {
                                    if (!reader.consumeKeyword("null")) {
                                        try reader.skipValue(2);
                                        if (out_cache_control) |cc| cc.* = true;
                                    }
                                } else {
                                    try reader.skipValue(2);
                                }
                            } else {
                                try reader.skipValue(2);
                            }
                            const sep = reader.peek() orelse return error.InvalidJson;
                            if (sep == ',') {
                                reader.pos += 1;
                            } else if (sep == '}') {
                                reader.pos += 1;
                                break;
                            } else {
                                return error.InvalidJson;
                            }
                        }
                    } else {
                        reader.pos += 1;
                    }

                    if (std.mem.eql(u8, block_type, "tool_use")) {
                        try dst.writeAll("<tool_call>\n{\"name\":\"");
                        try dst.writeJsonEscaped(name_slice);
                        try dst.writeAll("\",\"arguments\":");
                        try dst.writeAll(input_slice orelse "{}");
                        try dst.writeAll("}\n</tool_call>\n");
                    } else if (std.mem.eql(u8, block_type, "tool_result")) {
                        try dst.writeAll("<tool_response>\n");
                        if (id_slice.len > 0) {
                            try dst.writeAll("[tool_use_id=");
                            try dst.writeAll(id_slice);
                            if (is_error_flag) try dst.writeAll(" is_error=true");
                            try dst.writeAll("]\n");
                        } else if (is_error_flag) {
                            try dst.writeAll("[is_error=true]\n");
                        }
                        if (content_slice) |cs| {
                            var sub = JsonReader{ .src = cs };
                            try appendContentValueEx(&sub, dst, out_cache_control);
                        }
                        try dst.writeAll("\n</tool_response>\n");
                    } else if (text_slice) |ts| {
                        var sub = JsonReader{ .src = ts };
                        if (sub.peek() == '"') {
                            try sub.readStringInto(dst);
                        }
                    }
                } else {
                    return error.InvalidFieldValue;
                }

                const sep = reader.peek() orelse return error.InvalidJson;
                if (sep == ',') {
                    reader.pos += 1;
                } else if (sep == ']') {
                    reader.pos += 1;
                    return;
                } else {
                    return error.InvalidJson;
                }
            }
        },
        else => return error.InvalidFieldValue,
    }
}

fn appendContentValue(reader: *JsonReader, dst: *FixedWriter) ParseError!void {
    return appendContentValueEx(reader, dst, null);
}

fn appendChatMlMessageEx(dst: *FixedWriter, role: []const u8, content_json: []const u8, out_cache_control: ?*bool) ParseError!void {
    const mapped_role = if (std.mem.eql(u8, role, "developer")) "system" else role;
    try dst.writeAll("<|im_start|>");
    try dst.writeAll(mapped_role);
    try dst.writeByte('\n');
    var sub = JsonReader{ .src = content_json };
    try appendContentValueEx(&sub, dst, out_cache_control);
    try dst.writeAll("<|im_end|>\n");
}

fn appendChatMlMessage(dst: *FixedWriter, role: []const u8, content_json: []const u8) ParseError!void {
    return appendChatMlMessageEx(dst, role, content_json, null);
}

fn appendOpenAiToolCallsArray(tool_calls_json: []const u8, dst: *FixedWriter) ParseError!void {
    var r = JsonReader{ .src = tool_calls_json };
    try r.expectByte('[');
    if (r.peek() == ']') return;
    while (true) {
        try r.expectByte('{');
        var fn_name_buf: [MAX_TOOL_NAME_BYTES]u8 = undefined;
        var fn_name: []const u8 = "";
        var fn_args_slice: ?[]const u8 = null;

        if (r.peek() != '}') {
            while (true) {
                var kbuf: [64]u8 = undefined;
                const mk = try r.readKeyOrSkip(&kbuf);
                try r.expectByte(':');
                if (mk != null and std.mem.eql(u8, mk.?, "function") and r.peek() == '{') {
                    r.pos += 1;
                    if (r.peek() != '}') {
                        while (true) {
                            var fk_buf: [64]u8 = undefined;
                            const mfk = try r.readKeyOrSkip(&fk_buf);
                            try r.expectByte(':');
                            if (mfk != null and std.mem.eql(u8, mfk.?, "name")) {
                                fn_name = try r.readSmallString(&fn_name_buf);
                            } else if (mfk != null and std.mem.eql(u8, mfk.?, "arguments")) {
                                fn_args_slice = try r.captureValueSlice(4);
                            } else {
                                try r.skipValue(4);
                            }
                            const fsep = r.peek() orelse return error.InvalidJson;
                            if (fsep == ',') {
                                r.pos += 1;
                            } else if (fsep == '}') {
                                r.pos += 1;
                                break;
                            } else return error.InvalidJson;
                        }
                    } else r.pos += 1;
                } else {
                    try r.skipValue(3);
                }
                const sep = r.peek() orelse return error.InvalidJson;
                if (sep == ',') {
                    r.pos += 1;
                } else if (sep == '}') {
                    r.pos += 1;
                    break;
                } else return error.InvalidJson;
            }
        } else r.pos += 1;

        if (fn_name.len > 0) {
            try dst.writeAll("<tool_call>\n{\"name\":\"");
            try dst.writeJsonEscaped(fn_name);
            try dst.writeAll("\",\"arguments\":");
            if (fn_args_slice) |as| {
                var ar = JsonReader{ .src = as };
                if (ar.peek() == '"') {
                    // OpenAI stores `arguments` as a JSON-encoded string -> write unescaped raw JSON.
                    try ar.readStringInto(dst);
                } else {
                    try dst.writeAll(as);
                }
            } else {
                try dst.writeAll("{}");
            }
            try dst.writeAll("}\n</tool_call>\n");
        }

        const asep = r.peek() orelse return error.InvalidJson;
        if (asep == ',') {
            r.pos += 1;
        } else if (asep == ']') {
            r.pos += 1;
            return;
        } else return error.InvalidJson;
    }
}

const MessagesAppendResult = struct {
    count: usize = 0,
    last_msg_offset: usize = 0,
    last_msg_is_user: bool = false,
};

fn appendMessagesArrayEx(messages_json: []const u8, dst: *FixedWriter, out_cache_control: ?*bool) ParseError!MessagesAppendResult {
    var r = JsonReader{ .src = messages_json };
    try r.expectByte('[');
    if (r.peek() == ']') {
        r.pos += 1;
        return .{};
    }
    var result: MessagesAppendResult = .{};
    while (true) {
        try r.expectByte('{');
        var role_buf: [32]u8 = undefined;
        var role_slice: ?[]const u8 = null;
        var item_type_buf: [32]u8 = undefined;
        var item_type: []const u8 = "";
        var content_slice: ?[]const u8 = null;
        var tool_calls_slice: ?[]const u8 = null;
        var tool_call_id_buf: [MAX_TOOL_CALL_ID_BYTES]u8 = undefined;
        var tool_call_id: []const u8 = "";
        var fn_name_buf: [MAX_TOOL_NAME_BYTES]u8 = undefined;
        var fn_name: []const u8 = "";
        var fn_args_slice: ?[]const u8 = null;
        var output_slice: ?[]const u8 = null;

        if (r.peek() != '}') {
            while (true) {
                var key_buf: [64]u8 = undefined;
                const maybe_key = try r.readKeyOrSkip(&key_buf);
                try r.expectByte(':');
                if (maybe_key) |key| {
                    if (std.mem.eql(u8, key, "role")) {
                        role_slice = try r.readSmallString(&role_buf);
                    } else if (std.mem.eql(u8, key, "type")) {
                        if (r.peek() == '"') {
                            item_type = r.readSmallString(&item_type_buf) catch |err| switch (err) {
                                error.BufferTooSmall => "",
                                else => return err,
                            };
                        } else {
                            try r.skipValue(2);
                        }
                    } else if (std.mem.eql(u8, key, "content")) {
                        content_slice = try r.captureValueSlice(2);
                    } else if (std.mem.eql(u8, key, "tool_calls")) {
                        if (!r.consumeKeyword("null")) {
                            tool_calls_slice = try r.captureValueSlice(2);
                        }
                    } else if (std.mem.eql(u8, key, "tool_call_id") or std.mem.eql(u8, key, "call_id")) {
                        if (r.peek() == '"') {
                            tool_call_id = r.readSmallString(&tool_call_id_buf) catch |err| switch (err) {
                                error.BufferTooSmall => "",
                                else => return err,
                            };
                        } else {
                            try r.skipValue(2);
                        }
                    } else if (std.mem.eql(u8, key, "name")) {
                        if (r.peek() == '"') {
                            fn_name = r.readSmallString(&fn_name_buf) catch |err| switch (err) {
                                error.BufferTooSmall => "",
                                else => return err,
                            };
                        } else {
                            try r.skipValue(2);
                        }
                    } else if (std.mem.eql(u8, key, "arguments")) {
                        fn_args_slice = try r.captureValueSlice(2);
                    } else if (std.mem.eql(u8, key, "output")) {
                        output_slice = try r.captureValueSlice(2);
                    } else {
                        try r.skipValue(2);
                    }
                } else {
                    try r.skipValue(2);
                }
                const sep = r.peek() orelse return error.InvalidJson;
                if (sep == ',') {
                    r.pos += 1;
                } else if (sep == '}') {
                    r.pos += 1;
                    break;
                } else {
                    return error.InvalidJson;
                }
            }
        } else {
            r.pos += 1;
        }

        // OpenAI Responses `function_call_output` item (no `role` field!).
        if (std.mem.eql(u8, item_type, "function_call_output")) {
            result.last_msg_offset = dst.pos;
            result.last_msg_is_user = true;
            try dst.writeAll("<|im_start|>user\n<tool_response>\n");
            if (tool_call_id.len > 0) {
                try dst.writeAll("[call_id=");
                try dst.writeAll(tool_call_id);
                try dst.writeAll("]\n");
            }
            if (output_slice) |os| {
                var sub = JsonReader{ .src = os };
                try appendContentValueEx(&sub, dst, out_cache_control);
            }
            try dst.writeAll("\n</tool_response><|im_end|>\n");
            result.count += 1;
        } else if (std.mem.eql(u8, item_type, "function_call")) {
            // OpenAI Responses assistant `function_call` item in multi-turn history.
            result.last_msg_offset = dst.pos;
            result.last_msg_is_user = false;
            try dst.writeAll("<|im_start|>assistant\n<tool_call>\n{\"name\":\"");
            try dst.writeJsonEscaped(fn_name);
            try dst.writeAll("\",\"arguments\":");
            if (fn_args_slice) |as| {
                var ar = JsonReader{ .src = as };
                if (ar.peek() == '"') {
                    try ar.readStringInto(dst);
                } else {
                    try dst.writeAll(as);
                }
            } else {
                try dst.writeAll("{}");
            }
            try dst.writeAll("}\n</tool_call><|im_end|>\n");
            result.count += 1;
        } else {
            const role = role_slice orelse return error.MissingRequiredField;
            if (role.len == 0) return error.InvalidFieldValue;
            const content = content_slice orelse "\"\"";
            result.last_msg_offset = dst.pos;

            if (std.mem.eql(u8, role, "tool")) {
                // OpenAI Chat Completions `role: "tool"` history turn.
                result.last_msg_is_user = true;
                try dst.writeAll("<|im_start|>user\n<tool_response>\n");
                if (tool_call_id.len > 0) {
                    try dst.writeAll("[tool_call_id=");
                    try dst.writeAll(tool_call_id);
                    try dst.writeAll("]\n");
                }
                var sub = JsonReader{ .src = content };
                try appendContentValueEx(&sub, dst, out_cache_control);
                try dst.writeAll("\n</tool_response><|im_end|>\n");
            } else if (tool_calls_slice) |tcs| {
                // OpenAI Chat Completions assistant turn carrying `tool_calls` array.
                result.last_msg_is_user = false;
                try dst.writeAll("<|im_start|>assistant\n");
                var sub = JsonReader{ .src = content };
                try appendContentValueEx(&sub, dst, out_cache_control);
                try appendOpenAiToolCallsArray(tcs, dst);
                try dst.writeAll("<|im_end|>\n");
            } else {
                result.last_msg_is_user = std.mem.eql(u8, role, "user");
                try appendChatMlMessageEx(dst, role, content, out_cache_control);
            }
            result.count += 1;
        }

        const sep = r.peek() orelse return error.InvalidJson;
        if (sep == ',') {
            r.pos += 1;
        } else if (sep == ']') {
            r.pos += 1;
            return result;
        } else {
            return error.InvalidJson;
        }
    }
}

fn appendMessagesArray(messages_json: []const u8, dst: *FixedWriter) ParseError!MessagesAppendResult {
    return appendMessagesArrayEx(messages_json, dst, null);
}

/// Parses OpenAI Chat (`type:"function", function:{name,parameters,strict}`),
/// OpenAI Responses (`type:"function", name, parameters, strict`), or Anthropic
/// (`name, input_schema, strict`) tool definitions into `out_tools` without allocation.
fn parseToolsArray(
    tools_json: []const u8,
    out_tools: *[MAX_TOOLS_PER_REQUEST]ParsedToolSpec,
) ParseError!u8 {
    var r = JsonReader{ .src = tools_json };
    try r.expectByte('[');
    if (r.peek() == ']') {
        r.pos += 1;
        return 0;
    }
    var count: u8 = 0;
    while (true) {
        try r.expectByte('{');
        var spec = ParsedToolSpec{};
        if (r.peek() != '}') {
            while (true) {
                var kbuf: [64]u8 = undefined;
                const mk = try r.readKeyOrSkip(&kbuf);
                try r.expectByte(':');
                if (mk) |key| {
                    if (std.mem.eql(u8, key, "function") and r.peek() == '{') {
                        r.pos += 1;
                        if (r.peek() != '}') {
                            while (true) {
                                var fk_buf: [64]u8 = undefined;
                                const mfk = try r.readKeyOrSkip(&fk_buf);
                                try r.expectByte(':');
                                if (mfk) |fkey| {
                                    if (std.mem.eql(u8, fkey, "name")) {
                                        const nm = r.readSmallString(&spec.name_buf) catch |err| switch (err) {
                                            error.BufferTooSmall => return error.InvalidFieldValue,
                                            else => return err,
                                        };
                                        spec.name_len = @intCast(nm.len);
                                    } else if (std.mem.eql(u8, fkey, "parameters")) {
                                        spec.parameters_json = try r.captureValueSlice(3);
                                    } else if (std.mem.eql(u8, fkey, "description")) {
                                        spec.description_json = try r.captureValueSlice(3);
                                    } else if (std.mem.eql(u8, fkey, "strict")) {
                                        spec.strict = try r.readBool();
                                    } else {
                                        try r.skipValue(3);
                                    }
                                } else {
                                    try r.skipValue(3);
                                }
                                const fsep = r.peek() orelse return error.InvalidJson;
                                if (fsep == ',') {
                                    r.pos += 1;
                                } else if (fsep == '}') {
                                    r.pos += 1;
                                    break;
                                } else return error.InvalidJson;
                            }
                        } else r.pos += 1;
                    } else if (std.mem.eql(u8, key, "name")) {
                        const nm = r.readSmallString(&spec.name_buf) catch |err| switch (err) {
                            error.BufferTooSmall => return error.InvalidFieldValue,
                            else => return err,
                        };
                        spec.name_len = @intCast(nm.len);
                    } else if (std.mem.eql(u8, key, "parameters") or std.mem.eql(u8, key, "input_schema")) {
                        spec.parameters_json = try r.captureValueSlice(2);
                    } else if (std.mem.eql(u8, key, "description")) {
                        spec.description_json = try r.captureValueSlice(2);
                    } else if (std.mem.eql(u8, key, "strict")) {
                        spec.strict = try r.readBool();
                    } else {
                        try r.skipValue(2);
                    }
                } else {
                    try r.skipValue(2);
                }
                const sep = r.peek() orelse return error.InvalidJson;
                if (sep == ',') {
                    r.pos += 1;
                } else if (sep == '}') {
                    r.pos += 1;
                    break;
                } else return error.InvalidJson;
            }
        } else r.pos += 1;

        if (spec.name_len == 0) return error.InvalidFieldValue;
        if (count >= MAX_TOOLS_PER_REQUEST) return error.BufferTooSmall;
        out_tools[count] = spec;
        count += 1;

        const sep = r.peek() orelse return error.InvalidJson;
        if (sep == ',') {
            r.pos += 1;
        } else if (sep == ']') {
            r.pos += 1;
            return count;
        } else return error.InvalidJson;
    }
}

fn mapTemplateError(err: chat_template.TemplateError) ParseError {
    return switch (err) {
        error.BufferTooSmall => error.BufferTooSmall,
        error.InvalidJson => error.InvalidJson,
        error.DepthExceeded,
        error.InvalidReasoningEffort,
        error.InvalidSpec,
        error.MissingToolName,
        error.UnsupportedContent,
        error.UnsupportedDialect,
        => error.InvalidFieldValue,
    };
}

fn unescapeQuotedJson(
    raw_quoted: []const u8,
    scratch: []u8,
    scratch_pos: *usize,
) ParseError![]const u8 {
    if (raw_quoted.len < 2 or raw_quoted[0] != '"' or raw_quoted[raw_quoted.len - 1] != '"') {
        return error.InvalidFieldValue;
    }
    const inner = raw_quoted[1 .. raw_quoted.len - 1];
    if (std.mem.indexOfScalar(u8, inner, '\\') == null) {
        return inner;
    }
    var jr = JsonReader{ .src = raw_quoted };
    var fw = FixedWriter.init(scratch[scratch_pos.*..]);
    try jr.readStringInto(&fw);
    const slice = fw.written();
    scratch_pos.* += fw.pos;
    return slice;
}

fn readReasoningEffortValue(r: *JsonReader) ParseError!ReasoningEffort {
    const ch = r.peek() orelse return error.InvalidJson;
    if (ch == '"') {
        var ebuf: [24]u8 = undefined;
        const s = try r.readSmallString(&ebuf);
        return ReasoningEffort.parseString(s) catch return error.InvalidFieldValue;
    }
    if (ch == '-' or (ch >= '0' and ch <= '9')) {
        const s = try r.readNumberSlice();
        const v = std.fmt.parseFloat(f64, s) catch return error.InvalidFieldValue;
        return ReasoningEffort.fromFloat(v) catch return error.InvalidFieldValue;
    }
    return error.InvalidFieldValue;
}

const MAX_CONTENT_PARTS_PER_MSG: usize = 64;
const MAX_TOOL_CALLS_PER_MSG: usize = 32;

const PendingToolResultMsg = struct {
    tool_use_id: []const u8,
    content: []const u8,
};

fn readJsonStringValueToScratch(
    reader: *JsonReader,
    scratch: []u8,
    scratch_pos: *usize,
) ParseError![]const u8 {
    const raw = try reader.captureValueSlice(4);
    if (raw.len < 2 or raw[0] != '"') return error.InvalidFieldValue;
    return unescapeQuotedJson(raw, scratch, scratch_pos);
}

fn appendToolResultContentToWriter(
    reader: *JsonReader,
    fw: *FixedWriter,
    out_cache_control: *bool,
) ParseError!void {
    const ch = reader.peek() orelse return error.InvalidJson;
    if (ch == '"') {
        try reader.readStringInto(fw);
    } else if (ch == '[') {
        reader.pos += 1;
        if (reader.peek() != ']') {
            while (true) {
                try reader.expectByte('{');
                var text_raw: ?[]const u8 = null;
                if (reader.peek() != '}') {
                    while (true) {
                        var kb: [64]u8 = undefined;
                        const mk = try reader.readKeyOrSkip(&kb);
                        try reader.expectByte(':');
                        if (mk != null and std.mem.eql(u8, mk.?, "text")) {
                            text_raw = try reader.captureValueSlice(5);
                        } else if (mk != null and std.mem.eql(u8, mk.?, "cache_control")) {
                            try reader.skipValue(5);
                            out_cache_control.* = true;
                        } else {
                            try reader.skipValue(5);
                        }
                        const s = reader.peek() orelse return error.InvalidJson;
                        if (s == ',') {
                            reader.pos += 1;
                        } else if (s == '}') {
                            reader.pos += 1;
                            break;
                        } else return error.InvalidJson;
                    }
                } else reader.pos += 1;
                if (text_raw) |tr| {
                    var sub = JsonReader{ .src = tr };
                    try sub.readStringInto(fw);
                }
                const s2 = reader.peek() orelse return error.InvalidJson;
                if (s2 == ',') {
                    reader.pos += 1;
                } else if (s2 == ']') {
                    reader.pos += 1;
                    break;
                } else return error.InvalidJson;
            }
        } else reader.pos += 1;
    } else if (reader.consumeKeyword("null")) {
        // empty
    } else {
        return error.InvalidFieldValue;
    }
}

fn parseOpenAiToolCallsToViews(
    tool_calls_json: []const u8,
    calls_buf: *[MAX_TOOL_CALLS_PER_MSG]chat_template.ToolCallView,
    calls_len: *usize,
    scratch: []u8,
    scratch_pos: *usize,
) ParseError!void {
    var r = JsonReader{ .src = tool_calls_json };
    try r.expectByte('[');
    if (r.peek() == ']') {
        r.pos += 1;
        return;
    }
    while (true) {
        try r.expectByte('{');
        var call_id: []const u8 = "";
        var fn_name: []const u8 = "";
        var fn_args: []const u8 = "{}";
        if (r.peek() != '}') {
            while (true) {
                var kb: [64]u8 = undefined;
                const mk = try r.readKeyOrSkip(&kb);
                try r.expectByte(':');
                if (mk) |key| {
                    if (std.mem.eql(u8, key, "id")) {
                        if (!r.consumeKeyword("null")) {
                            call_id = try readJsonStringValueToScratch(&r, scratch, scratch_pos);
                        }
                    } else if (std.mem.eql(u8, key, "name")) {
                        if (!r.consumeKeyword("null")) {
                            fn_name = try readJsonStringValueToScratch(&r, scratch, scratch_pos);
                        }
                    } else if (std.mem.eql(u8, key, "arguments")) {
                        if (r.peek() == '"') {
                            fn_args = try readJsonStringValueToScratch(&r, scratch, scratch_pos);
                        } else if (!r.consumeKeyword("null")) {
                            fn_args = try r.captureValueSlice(3);
                        }
                    } else if (std.mem.eql(u8, key, "function") and r.peek() == '{') {
                        r.pos += 1;
                        if (r.peek() != '}') {
                            while (true) {
                                var fkb: [64]u8 = undefined;
                                const mfk = try r.readKeyOrSkip(&fkb);
                                try r.expectByte(':');
                                if (mfk) |fkey| {
                                    if (std.mem.eql(u8, fkey, "name")) {
                                        fn_name = try readJsonStringValueToScratch(&r, scratch, scratch_pos);
                                    } else if (std.mem.eql(u8, fkey, "arguments")) {
                                        if (r.peek() == '"') {
                                            fn_args = try readJsonStringValueToScratch(&r, scratch, scratch_pos);
                                        } else {
                                            fn_args = try r.captureValueSlice(4);
                                        }
                                    } else {
                                        try r.skipValue(4);
                                    }
                                } else {
                                    try r.skipValue(4);
                                }
                                const fs = r.peek() orelse return error.InvalidJson;
                                if (fs == ',') {
                                    r.pos += 1;
                                } else if (fs == '}') {
                                    r.pos += 1;
                                    break;
                                } else return error.InvalidJson;
                            }
                        } else r.pos += 1;
                    } else {
                        try r.skipValue(3);
                    }
                } else {
                    try r.skipValue(3);
                }
                const sep = r.peek() orelse return error.InvalidJson;
                if (sep == ',') {
                    r.pos += 1;
                } else if (sep == '}') {
                    r.pos += 1;
                    break;
                } else return error.InvalidJson;
            }
        } else r.pos += 1;

        if (calls_len.* >= calls_buf.len) return error.BufferTooSmall;
        calls_buf[calls_len.*] = .{
            .id = call_id,
            .name = fn_name,
            .arguments_json = fn_args,
        };
        calls_len.* += 1;

        const sep2 = r.peek() orelse return error.InvalidJson;
        if (sep2 == ',') {
            r.pos += 1;
        } else if (sep2 == ']') {
            r.pos += 1;
            return;
        } else return error.InvalidJson;
    }
}

const MediaContext = struct {
    buf: ?[]u8,
    pos: usize = 0,
    items: *[MAX_MEDIA_ITEMS_PER_REQUEST]MediaAttachment,
    count: *u8,
};

const JsonStringIter = struct {
    src: []const u8,
    pos: usize = 1,
    done: bool = false,
    pending: [4]u8 = undefined,
    pending_idx: u8 = 0,
    pending_len: u8 = 0,

    fn init(raw_quoted: []const u8) ParseError!JsonStringIter {
        if (raw_quoted.len < 2 or raw_quoted[0] != '"') return error.InvalidFieldValue;
        return .{ .src = raw_quoted };
    }

    fn readHex4(self: *JsonStringIter) ParseError!u16 {
        if (self.pos + 4 > self.src.len) return error.InvalidJson;
        var val: u16 = 0;
        for (0..4) |_| {
            const c = self.src[self.pos];
            self.pos += 1;
            const nib = hexNibble(c) orelse return error.InvalidJson;
            val = (val << 4) | @as(u16, nib);
        }
        return val;
    }

    fn nextByte(self: *JsonStringIter) ParseError!?u8 {
        if (self.pending_idx < self.pending_len) {
            const b = self.pending[self.pending_idx];
            self.pending_idx += 1;
            return b;
        }
        if (self.done) return null;
        if (self.pos >= self.src.len) return error.InvalidJson;
        const b = self.src[self.pos];
        self.pos += 1;
        if (b == '"') {
            self.done = true;
            return null;
        }
        if (b < 0x20) return error.InvalidJson;
        if (b != '\\') return b;
        if (self.pos >= self.src.len) return error.InvalidJson;
        const esc = self.src[self.pos];
        self.pos += 1;
        switch (esc) {
            '"' => return '"',
            '\\' => return '\\',
            '/' => return '/',
            'b' => return 0x08,
            'f' => return 0x0c,
            'n' => return '\n',
            'r' => return '\r',
            't' => return '\t',
            'u' => {
                const hi = try self.readHex4();
                var cp: u21 = hi;
                if (hi >= 0xD800 and hi <= 0xDBFF) {
                    if (self.pos + 2 > self.src.len or self.src[self.pos] != '\\' or self.src[self.pos + 1] != 'u') {
                        return error.InvalidJson;
                    }
                    self.pos += 2;
                    const lo = try self.readHex4();
                    if (lo < 0xDC00 or lo > 0xDFFF) return error.InvalidJson;
                    cp = 0x10000 + (@as(u21, hi - 0xD800) << 10) + @as(u21, lo - 0xDC00);
                } else if (hi >= 0xDC00 and hi <= 0xDFFF) {
                    return error.InvalidJson;
                }
                const n = std.unicode.utf8Encode(cp, &self.pending) catch return error.InvalidJson;
                self.pending_len = @intCast(n);
                self.pending_idx = 1;
                return self.pending[0];
            },
            else => return error.InvalidJson,
        }
    }
};

inline fn decodeBase64Char(c: u8) ?u6 {
    return switch (c) {
        'A'...'Z' => @intCast(c - 'A'),
        'a'...'z' => @intCast(c - 'a' + 26),
        '0'...'9' => @intCast(c - '0' + 52),
        '+', '-' => 62,
        '/', '_' => 63,
        else => null,
    };
}

fn decodeBase64MediaStream(
    prefix_tail: []const u8,
    it: *JsonStringIter,
    media_ctx: *MediaContext,
) ParseError!usize {
    const start_pos = media_ctx.pos;
    var q: [4]u6 = undefined;
    var q_len: usize = 0;
    var eq_count: usize = 0;
    var saw_padding = false;
    var decoded_total: usize = 0;
    var tail_idx: usize = 0;

    const emitByte = struct {
        inline fn call(ctx: *MediaContext, total: *usize, byte: u8) ParseError!void {
            if (ctx.buf) |mbuf| {
                if (ctx.pos >= mbuf.len) return error.MediaTooLarge;
                mbuf[ctx.pos] = byte;
                ctx.pos += 1;
            }
            total.* += 1;
        }
    }.call;

    while (true) {
        const ch: u8 = if (tail_idx < prefix_tail.len) blk: {
            const b = prefix_tail[tail_idx];
            tail_idx += 1;
            break :blk b;
        } else (try it.nextByte()) orelse break;

        if (ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n') continue;
        if (ch == '=') {
            if (saw_padding or q_len < 2 or q_len + eq_count >= 4) return error.InvalidMediaBase64;
            eq_count += 1;
            if (q_len + eq_count == 4) {
                if (eq_count == 2) {
                    try emitByte(media_ctx, &decoded_total, (@as(u8, q[0]) << 2) | (@as(u8, q[1]) >> 4));
                } else {
                    try emitByte(media_ctx, &decoded_total, (@as(u8, q[0]) << 2) | (@as(u8, q[1]) >> 4));
                    try emitByte(media_ctx, &decoded_total, ((@as(u8, q[1]) & 0x0F) << 4) | (@as(u8, q[2]) >> 2));
                }
                q_len = 0;
                eq_count = 0;
                saw_padding = true;
            }
            continue;
        }
        if (saw_padding or eq_count > 0) return error.InvalidMediaBase64;
        const val = decodeBase64Char(ch) orelse return error.InvalidMediaBase64;
        q[q_len] = val;
        q_len += 1;
        if (q_len == 4) {
            try emitByte(media_ctx, &decoded_total, (@as(u8, q[0]) << 2) | (@as(u8, q[1]) >> 4));
            try emitByte(media_ctx, &decoded_total, ((@as(u8, q[1]) & 0x0F) << 4) | (@as(u8, q[2]) >> 2));
            try emitByte(media_ctx, &decoded_total, ((@as(u8, q[2]) & 0x03) << 6) | @as(u8, q[3]));
            q_len = 0;
        }
    }

    if (eq_count > 0 or q_len == 1) return error.InvalidMediaBase64;
    if (q_len == 2) {
        try emitByte(media_ctx, &decoded_total, (@as(u8, q[0]) << 2) | (@as(u8, q[1]) >> 4));
    } else if (q_len == 3) {
        try emitByte(media_ctx, &decoded_total, (@as(u8, q[0]) << 2) | (@as(u8, q[1]) >> 4));
        try emitByte(media_ctx, &decoded_total, ((@as(u8, q[1]) & 0x0F) << 4) | (@as(u8, q[2]) >> 2));
    }
    if (decoded_total == 0) return error.InvalidMediaBase64;
    return start_pos;
}

fn parseMediaUrlField(r: *JsonReader) ParseError!?[]const u8 {
    const pch = r.peek() orelse return error.InvalidJson;
    if (pch == '"') {
        return try r.captureValueSlice(4);
    }
    if (pch == '{') {
        r.pos += 1;
        var url_raw: ?[]const u8 = null;
        if (r.peek() != '}') {
            while (true) {
                var kb: [64]u8 = undefined;
                const mk = try r.readKeyOrSkip(&kb);
                try r.expectByte(':');
                if (mk != null and std.mem.eql(u8, mk.?, "url")) {
                    if (!r.consumeKeyword("null")) {
                        url_raw = try r.captureValueSlice(5);
                    }
                } else {
                    try r.skipValue(5);
                }
                const sep = r.peek() orelse return error.InvalidJson;
                if (sep == ',') {
                    r.pos += 1;
                } else if (sep == '}') {
                    r.pos += 1;
                    break;
                } else return error.InvalidJson;
            }
        } else r.pos += 1;
        return url_raw;
    }
    return error.InvalidFieldValue;
}

fn parseAnthropicMediaSource(
    r: *JsonReader,
    src_type_buf: *[24]u8,
    src_type: *[]const u8,
    src_media_type_buf: *[32]u8,
    src_media_type: *[]const u8,
    src_data_raw: *?[]const u8,
    media_url_raw: *?[]const u8,
) ParseError!void {
    try r.expectByte('{');
    if (r.peek() == '}') {
        r.pos += 1;
        return;
    }
    while (true) {
        var kb: [64]u8 = undefined;
        const mk = try r.readKeyOrSkip(&kb);
        try r.expectByte(':');
        if (mk) |key| {
            if (std.mem.eql(u8, key, "type")) {
                src_type.* = r.readSmallString(src_type_buf) catch |err| switch (err) {
                    error.BufferTooSmall => return error.InvalidFieldValue,
                    else => return err,
                };
            } else if (std.mem.eql(u8, key, "media_type")) {
                src_media_type.* = r.readSmallString(src_media_type_buf) catch |err| switch (err) {
                    error.BufferTooSmall => return error.InvalidFieldValue,
                    else => return err,
                };
            } else if (std.mem.eql(u8, key, "data")) {
                if (!r.consumeKeyword("null")) {
                    src_data_raw.* = try r.captureValueSlice(5);
                }
            } else if (std.mem.eql(u8, key, "url")) {
                if (!r.consumeKeyword("null")) {
                    media_url_raw.* = try r.captureValueSlice(5);
                }
            } else {
                try r.skipValue(5);
            }
        } else {
            try r.skipValue(5);
        }
        const sep = r.peek() orelse return error.InvalidJson;
        if (sep == ',') {
            r.pos += 1;
        } else if (sep == '}') {
            r.pos += 1;
            return;
        } else return error.InvalidJson;
    }
}

fn extractAndDecodeMediaBlock(
    kind: MediaKind,
    media_url_raw: ?[]const u8,
    src_type: []const u8,
    src_media_type: []const u8,
    src_data_raw: ?[]const u8,
    media_ctx: *MediaContext,
) ParseError!void {
    if (media_ctx.count.* >= MAX_MEDIA_ITEMS_PER_REQUEST) return error.TooManyMediaItems;

    var mime_buf: [32]u8 = @splat(0);
    var mime_len: u8 = 0;
    var start_pos: usize = media_ctx.pos;

    if (src_data_raw != null or std.mem.eql(u8, src_type, "base64")) {
        if (src_type.len > 0 and !std.mem.eql(u8, src_type, "base64")) {
            return error.InvalidFieldValue;
        }
        const data_raw = src_data_raw orelse return error.InvalidMediaBase64;
        if (src_media_type.len > mime_buf.len) return error.InvalidFieldValue;
        if (src_media_type.len > 0) {
            @memcpy(mime_buf[0..src_media_type.len], src_media_type);
            mime_len = @intCast(src_media_type.len);
        }
        var it = try JsonStringIter.init(data_raw);
        start_pos = try decodeBase64MediaStream(&.{}, &it, media_ctx);
    } else if (media_url_raw) |url_raw| {
        if (src_type.len > 0 and !std.mem.eql(u8, src_type, "url")) {
            return error.InvalidFieldValue;
        }
        var it = try JsonStringIter.init(url_raw);
        var hdr_buf: [128]u8 = undefined;
        var hdr_len: usize = 0;
        var comma_idx: ?usize = null;
        while (hdr_len < hdr_buf.len) {
            const b = (try it.nextByte()) orelse break;
            hdr_buf[hdr_len] = b;
            if (b == ',') {
                comma_idx = hdr_len;
                hdr_len += 1;
                break;
            }
            hdr_len += 1;
            if (hdr_len == 7 and std.ascii.eqlIgnoreCase(hdr_buf[0..7], "http://")) {
                return error.RemoteMediaNotSupported;
            }
            if (hdr_len == 8 and std.ascii.eqlIgnoreCase(hdr_buf[0..8], "https://")) {
                return error.RemoteMediaNotSupported;
            }
        }
        const prefix = hdr_buf[0..hdr_len];
        if (std.ascii.startsWithIgnoreCase(prefix, "http://") or std.ascii.startsWithIgnoreCase(prefix, "https://")) {
            return error.RemoteMediaNotSupported;
        }
        if (!std.ascii.startsWithIgnoreCase(prefix, "data:")) {
            return error.InvalidFieldValue;
        }
        const cidx = comma_idx orelse return error.InvalidMediaBase64;
        const meta = hdr_buf[5..cidx];
        var parts = std.mem.splitScalar(u8, meta, ';');
        const raw_mime = parts.next() orelse "";
        const eff_mime = if (raw_mime.len > 0) raw_mime else "application/octet-stream";
        if (eff_mime.len > mime_buf.len) return error.InvalidFieldValue;
        @memcpy(mime_buf[0..eff_mime.len], eff_mime);
        mime_len = @intCast(eff_mime.len);

        var has_base64 = false;
        while (parts.next()) |seg| {
            if (std.ascii.eqlIgnoreCase(std.mem.trim(u8, seg, " \t"), "base64")) {
                has_base64 = true;
            }
        }
        if (!has_base64) return error.InvalidMediaBase64;
        start_pos = try decodeBase64MediaStream(hdr_buf[cidx + 1 .. hdr_len], &it, media_ctx);
    } else {
        return error.InvalidFieldValue;
    }

    const data_slice: []const u8 = if (media_ctx.buf) |mbuf| mbuf[start_pos..media_ctx.pos] else &.{};
    media_ctx.items[media_ctx.count.*] = .{
        .kind = kind,
        .mime_buf = mime_buf,
        .mime_len = mime_len,
        .data = data_slice,
    };
    media_ctx.count.* += 1;
}

fn parseMessageContentForTemplate(
    dialect: chat_template.Dialect,
    content_json: []const u8,
    parts_buf: *[MAX_CONTENT_PARTS_PER_MSG]chat_template.ContentPart,
    parts_len: *usize,
    calls_buf: *[MAX_TOOL_CALLS_PER_MSG]chat_template.ToolCallView,
    calls_len: *usize,
    tool_results_buf: *[MAX_TOOL_CALLS_PER_MSG]PendingToolResultMsg,
    tool_results_len: *usize,
    out_reasoning: *[]const u8,
    scratch: []u8,
    scratch_pos: *usize,
    signature_key: ?*const [32]u8,
    signature_model_id: []const u8,
    out_cache_control: *bool,
    media_ctx: *MediaContext,
) ParseError!void {
    var r = JsonReader{ .src = content_json };
    const ch = r.peek() orelse return error.InvalidJson;
    if (ch == '"') {
        const s = try unescapeQuotedJson(content_json[r.pos..], scratch, scratch_pos);
        if (s.len > 0) {
            if (parts_len.* >= parts_buf.len) return error.BufferTooSmall;
            parts_buf[parts_len.*] = .{ .text = s };
            parts_len.* += 1;
        }
        return;
    }
    if (r.consumeKeyword("null")) return;
    if (ch != '[') return error.InvalidFieldValue;

    r.pos += 1;
    if (r.peek() == ']') {
        r.pos += 1;
        return;
    }
    while (true) {
        try r.expectByte('{');
        var btype_buf: [32]u8 = undefined;
        var btype: []const u8 = "";
        var text_raw: ?[]const u8 = null;
        var thinking_raw: ?[]const u8 = null;
        var sig_raw: ?[]const u8 = null;
        var tu_id: []const u8 = "";
        var tu_name: []const u8 = "";
        var tu_input: []const u8 = "{}";
        var tr_id: []const u8 = "";
        var tr_is_error = false;
        var tr_content_raw: ?[]const u8 = null;
        var media_url_raw: ?[]const u8 = null;
        var src_type_buf: [24]u8 = undefined;
        var src_type: []const u8 = "";
        var src_media_type_buf: [32]u8 = undefined;
        var src_media_type: []const u8 = "";
        var src_data_raw: ?[]const u8 = null;

        if (r.peek() != '}') {
            while (true) {
                var kb: [64]u8 = undefined;
                const mk = try r.readKeyOrSkip(&kb);
                try r.expectByte(':');
                if (mk) |key| {
                    if (std.mem.eql(u8, key, "type")) {
                        btype = try r.readSmallString(&btype_buf);
                    } else if (std.mem.eql(u8, key, "text")) {
                        text_raw = try r.captureValueSlice(3);
                    } else if (std.mem.eql(u8, key, "thinking")) {
                        thinking_raw = try r.captureValueSlice(3);
                    } else if (std.mem.eql(u8, key, "signature")) {
                        if (!r.consumeKeyword("null")) {
                            sig_raw = try r.captureValueSlice(3);
                        }
                    } else if (std.mem.eql(u8, key, "id")) {
                        tu_id = try readJsonStringValueToScratch(&r, scratch, scratch_pos);
                    } else if (std.mem.eql(u8, key, "name")) {
                        tu_name = try readJsonStringValueToScratch(&r, scratch, scratch_pos);
                    } else if (std.mem.eql(u8, key, "input")) {
                        tu_input = try r.captureValueSlice(3);
                    } else if (std.mem.eql(u8, key, "tool_use_id")) {
                        tr_id = try readJsonStringValueToScratch(&r, scratch, scratch_pos);
                    } else if (std.mem.eql(u8, key, "is_error")) {
                        if (!r.consumeKeyword("null")) tr_is_error = try r.readBool();
                    } else if (std.mem.eql(u8, key, "content")) {
                        tr_content_raw = try r.captureValueSlice(3);
                    } else if (std.mem.eql(u8, key, "image_url") or std.mem.eql(u8, key, "video_url")) {
                        if (!r.consumeKeyword("null")) {
                            media_url_raw = try parseMediaUrlField(&r);
                        }
                    } else if (std.mem.eql(u8, key, "url")) {
                        if (!r.consumeKeyword("null")) {
                            media_url_raw = try r.captureValueSlice(3);
                        }
                    } else if (std.mem.eql(u8, key, "source")) {
                        if (!r.consumeKeyword("null")) {
                            try parseAnthropicMediaSource(
                                &r,
                                &src_type_buf,
                                &src_type,
                                &src_media_type_buf,
                                &src_media_type,
                                &src_data_raw,
                                &media_url_raw,
                            );
                        }
                    } else if (std.mem.eql(u8, key, "cache_control")) {
                        try readerSkipCacheControl(&r, out_cache_control);
                    } else {
                        try r.skipValue(3);
                    }
                } else {
                    try r.skipValue(3);
                }
                const sep = r.peek() orelse return error.InvalidJson;
                if (sep == ',') {
                    r.pos += 1;
                } else if (sep == '}') {
                    r.pos += 1;
                    break;
                } else return error.InvalidJson;
            }
        } else r.pos += 1;

        if (btype.len == 0 or std.mem.eql(u8, btype, "text") or std.mem.eql(u8, btype, "input_text") or std.mem.eql(u8, btype, "output_text")) {
            if (text_raw) |tr| {
                const txt = try unescapeQuotedJson(tr, scratch, scratch_pos);
                if (txt.len > 0) {
                    if (parts_len.* >= parts_buf.len) return error.BufferTooSmall;
                    parts_buf[parts_len.*] = .{ .text = txt };
                    parts_len.* += 1;
                }
            }
        } else if (std.mem.eql(u8, btype, "image_url") or std.mem.eql(u8, btype, "image") or std.mem.eql(u8, btype, "input_image")) {
            try extractAndDecodeMediaBlock(.image, media_url_raw, src_type, src_media_type, src_data_raw, media_ctx);
            if (parts_len.* >= parts_buf.len) return error.BufferTooSmall;
            parts_buf[parts_len.*] = .image;
            parts_len.* += 1;
        } else if (std.mem.eql(u8, btype, "video_url") or std.mem.eql(u8, btype, "video") or std.mem.eql(u8, btype, "input_video")) {
            try extractAndDecodeMediaBlock(.video, media_url_raw, src_type, src_media_type, src_data_raw, media_ctx);
            if (parts_len.* >= parts_buf.len) return error.BufferTooSmall;
            parts_buf[parts_len.*] = .video;
            parts_len.* += 1;
        } else if (std.mem.eql(u8, btype, "thinking")) {
            const th_raw = thinking_raw orelse return error.InvalidFieldValue;
            const th_txt = try unescapeQuotedJson(th_raw, scratch, scratch_pos);
            if (signature_key) |key| {
                const sr = sig_raw orelse return error.InvalidFieldValue;
                const sig_txt = try unescapeQuotedJson(sr, scratch, scratch_pos);
                if (!verifyThinkingSignature(key, signature_model_id, th_txt, sig_txt)) {
                    return error.InvalidFieldValue;
                }
            }
            if (out_reasoning.len == 0) {
                out_reasoning.* = th_txt;
            } else {
                // Append adjacent thinking blocks cleanly in scratch.
                const prev = out_reasoning.*;
                var fw = FixedWriter.init(scratch[scratch_pos.*..]);
                try fw.writeAll(prev);
                try fw.writeAll(th_txt);
                out_reasoning.* = fw.written();
                scratch_pos.* += fw.pos;
            }
        } else if (std.mem.eql(u8, btype, "tool_use")) {
            if (calls_len.* >= calls_buf.len) return error.BufferTooSmall;
            calls_buf[calls_len.*] = .{
                .id = tu_id,
                .name = tu_name,
                .arguments_json = tu_input,
            };
            calls_len.* += 1;
        } else if (std.mem.eql(u8, btype, "tool_result")) {
            var fw = FixedWriter.init(scratch[scratch_pos.*..]);
            if (dialect == .chatml or dialect == .deepseek or dialect == .custom) {
                try fw.writeAll("<tool_response>\n");
                if (tr_id.len > 0) {
                    try fw.writeAll("[tool_use_id=");
                    try fw.writeAll(tr_id);
                    if (tr_is_error) try fw.writeAll(" is_error=true");
                    try fw.writeAll("]\n");
                } else if (tr_is_error) {
                    try fw.writeAll("[is_error=true]\n");
                }
                if (tr_content_raw) |cr| {
                    var sub = JsonReader{ .src = cr };
                    try appendToolResultContentToWriter(&sub, &fw, out_cache_control);
                }
                try fw.writeAll("\n</tool_response>\n");
                const txt = fw.written();
                scratch_pos.* += fw.pos;
                if (parts_len.* >= parts_buf.len) return error.BufferTooSmall;
                parts_buf[parts_len.*] = .{ .text = txt };
                parts_len.* += 1;
            } else {
                if (tr_is_error) try fw.writeAll("[is_error=true]\n");
                if (tr_content_raw) |cr| {
                    var sub = JsonReader{ .src = cr };
                    try appendToolResultContentToWriter(&sub, &fw, out_cache_control);
                }
                const txt = fw.written();
                scratch_pos.* += fw.pos;
                if (tool_results_len.* >= tool_results_buf.len) return error.BufferTooSmall;
                tool_results_buf[tool_results_len.*] = .{
                    .tool_use_id = tr_id,
                    .content = txt,
                };
                tool_results_len.* += 1;
            }
        } else {
            return error.InvalidFieldValue;
        }

        const sep2 = r.peek() orelse return error.InvalidJson;
        if (sep2 == ',') {
            r.pos += 1;
        } else if (sep2 == ']') {
            r.pos += 1;
            return;
        } else return error.InvalidJson;
    }
}

fn readerSkipCacheControl(r: *JsonReader, out_cache_control: *bool) ParseError!void {
    out_cache_control.* = true;
    try r.skipValue(4);
}

fn scanLastUserMsgIndex(
    has_leading_sys_header: bool,
    array_json: []const u8,
) ParseError!struct { count: usize, last_user_idx: ?usize, has_first_system: bool } {
    var r = JsonReader{ .src = array_json };
    try r.expectByte('[');
    if (r.peek() == ']') {
        r.pos += 1;
        return .{ .count = 0, .last_user_idx = null, .has_first_system = has_leading_sys_header };
    }
    var count: usize = 0;
    var last_user_idx: ?usize = null;
    var has_first_system = has_leading_sys_header;
    const base_idx: usize = if (has_leading_sys_header) 1 else 0;
    while (true) {
        try r.expectByte('{');
        var role_buf: [32]u8 = undefined;
        var role: []const u8 = "";
        var itype_buf: [32]u8 = undefined;
        var itype: []const u8 = "";
        if (r.peek() != '}') {
            while (true) {
                var kb: [64]u8 = undefined;
                const mk = try r.readKeyOrSkip(&kb);
                try r.expectByte(':');
                if (mk != null and std.mem.eql(u8, mk.?, "role")) {
                    role = try r.readSmallString(&role_buf);
                } else if (mk != null and std.mem.eql(u8, mk.?, "type")) {
                    itype = try r.readSmallString(&itype_buf);
                } else {
                    try r.skipValue(2);
                }
                const sep = r.peek() orelse return error.InvalidJson;
                if (sep == ',') {
                    r.pos += 1;
                } else if (sep == '}') {
                    r.pos += 1;
                    break;
                } else return error.InvalidJson;
            }
        } else r.pos += 1;

        if (count == 0 and !has_leading_sys_header and (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer"))) {
            has_first_system = true;
        }
        if (std.mem.eql(u8, role, "user") or std.mem.eql(u8, itype, "function_call_output")) {
            last_user_idx = base_idx + count;
        }
        count += 1;
        const sep2 = r.peek() orelse return error.InvalidJson;
        if (sep2 == ',') {
            r.pos += 1;
        } else if (sep2 == ']') {
            r.pos += 1;
            return .{ .count = count, .last_user_idx = last_user_idx, .has_first_system = has_first_system };
        } else return error.InvalidJson;
    }
}

fn renderProtocolToTemplate(
    endpoint: Endpoint,
    tpl: *const chat_template.ChatTemplate,
    prompt_buf: []u8,
    prior_prompt: ?[]const u8,
    prior_spans: ?[]const chat_template.PromptSpan,
    system_slice: ?[]const u8,
    messages_slice: ?[]const u8,
    input_slice: ?[]const u8,
    tools: []const ParsedToolSpec,
    tools_raw_slice: ?[]const u8,
    tool_choice: ToolChoiceMode,
    tool_choice_name: []const u8,
    parallel_tool_calls: bool,
    reasoning_effort: ?ReasoningEffort,
    enable_thinking: bool,
    preserved_thinking: ?bool,
    unescape_scratch: ?[]u8,
    signature_key: ?*const [32]u8,
    signature_model_id: []const u8,
    out_cache_control: *bool,
    media_ctx: *MediaContext,
    out_spans: []chat_template.PromptSpan,
) ParseError!struct { prompt_len: usize, span_count: u16, last_user_msg_byte_offset: ?usize, starts_in_think: bool } {
    var stack_scratch: [32 * 1024]u8 = undefined;
    const scratch: []u8 = unescape_scratch orelse &stack_scratch;
    var scratch_pos: usize = 0;

    var tool_views: [MAX_TOOLS_PER_REQUEST]chat_template.ToolDeclView = undefined;
    for (tools, 0..) |t, ti| {
        const desc: []const u8 = if (t.description_json.len >= 2 and t.description_json[0] == '"')
            try unescapeQuotedJson(t.description_json, scratch, &scratch_pos)
        else
            "";
        tool_views[ti] = .{
            .tool_type = "function",
            .name = t.nameSlice(),
            .description = desc,
            .parameters_json = t.parameters_json,
        };
    }
    const tool_scratch_base = scratch_pos;

    var input_is_string = false;
    var has_leading_sys = (system_slice != null);
    var last_user_idx: ?usize = null;
    switch (endpoint) {
        .chat_completions, .messages => {
            const msgs = messages_slice orelse return error.MissingRequiredField;
            const scan = try scanLastUserMsgIndex(has_leading_sys, msgs);
            if (scan.count == 0) return error.MissingRequiredField;
            has_leading_sys = scan.has_first_system;
            last_user_idx = scan.last_user_idx;
        },
        .responses => {
            const inp = input_slice orelse return error.MissingRequiredField;
            var ir = JsonReader{ .src = inp };
            const ch = ir.peek() orelse return error.InvalidJson;
            if (ch == '"') {
                input_is_string = true;
                last_user_idx = if (has_leading_sys) 1 else 0;
            } else if (ch == '[') {
                const scan = try scanLastUserMsgIndex(has_leading_sys, inp);
                if (scan.count == 0) return error.MissingRequiredField;
                has_leading_sys = scan.has_first_system;
                last_user_idx = scan.last_user_idx;
            } else {
                return error.InvalidFieldValue;
            }
        },
        .completions => unreachable,
    }

    const mapped_tool_choice: chat_template.ToolChoiceKind = switch (tool_choice) {
        .auto => .auto,
        .none => .none,
        .required => .required,
        .named => .named,
    };

    var fw = chat_template.FixedWriter.init(prompt_buf);
    var span_rec = chat_template.PromptSpanRecorder.init(out_spans);
    var renderer = chat_template.PromptRenderer.initWithSink(
        tpl,
        &fw,
        .{
            .reasoning_effort = reasoning_effort,
            .enable_thinking = enable_thinking,
            .preserved_thinking = preserved_thinking,
            .tools = tool_views[0..tools.len],
            .raw_tools_json = if (tpl.dialect == .chatml or tpl.dialect == .deepseek or tpl.dialect == .custom) tools_raw_slice else null,
            .tool_choice = mapped_tool_choice,
            .tool_choice_name = tool_choice_name,
            .parallel_tool_calls = parallel_tool_calls,
            .prior_prompt = prior_prompt,
            .prior_spans = prior_spans,
        },
        has_leading_sys,
        last_user_idx,
        span_rec.sink(),
    );
    renderer.begin() catch |err| return mapTemplateError(err);

    var msg_idx: usize = 0;
    var last_msg_is_user = false;
    var total_messages: usize = if (prior_prompt) |p| if (p.len > 0) @as(usize, 2) else 0 else 0;

    if (system_slice) |sys_json| {
        var sys_parts: [MAX_CONTENT_PARTS_PER_MSG]chat_template.ContentPart = undefined;
        var sys_parts_len: usize = 0;
        var dummy_calls: [MAX_TOOL_CALLS_PER_MSG]chat_template.ToolCallView = undefined;
        var dummy_calls_len: usize = 0;
        var dummy_trs: [MAX_TOOL_CALLS_PER_MSG]PendingToolResultMsg = undefined;
        var dummy_trs_len: usize = 0;
        var dummy_reason: []const u8 = "";
        scratch_pos = tool_scratch_base;
        try parseMessageContentForTemplate(
            tpl.dialect,
            sys_json,
            &sys_parts,
            &sys_parts_len,
            &dummy_calls,
            &dummy_calls_len,
            &dummy_trs,
            &dummy_trs_len,
            &dummy_reason,
            scratch,
            &scratch_pos,
            signature_key,
            signature_model_id,
            out_cache_control,
            media_ctx,
        );
        renderer.pushMessage(.{
            .role = .system,
            .parts = sys_parts[0..sys_parts_len],
        }, msg_idx) catch |err| return mapTemplateError(err);
        msg_idx += 1;
        total_messages += 1;
    }

    if (tools_raw_slice != null and tool_choice != .none) {
        total_messages += 1;
    }

    if (endpoint == .responses and input_is_string) {
        scratch_pos = tool_scratch_base;
        const user_txt = try unescapeQuotedJson(input_slice.?, scratch, &scratch_pos);
        renderer.pushMessage(.{
            .role = .user,
            .content = user_txt,
        }, msg_idx) catch |err| return mapTemplateError(err);
        last_msg_is_user = true;
        total_messages += 1;
    } else {
        const arr_json = if (endpoint == .responses) input_slice.? else messages_slice.?;
        var r = JsonReader{ .src = arr_json };
        try r.expectByte('[');
        if (r.peek() != ']') {
            while (true) {
                try r.expectByte('{');
                scratch_pos = tool_scratch_base;
                var role_buf: [32]u8 = undefined;
                var role_str: []const u8 = "";
                var itype_buf: [32]u8 = undefined;
                var itype: []const u8 = "";
                var msg_name: []const u8 = "";
                var call_id: []const u8 = "";
                var fc_name: []const u8 = "";
                var fc_args: []const u8 = "{}";
                var content_raw: ?[]const u8 = null;
                var output_raw: ?[]const u8 = null;
                var tool_calls_raw: ?[]const u8 = null;
                var reasoning_txt: []const u8 = "";

                if (r.peek() != '}') {
                    while (true) {
                        var kb: [64]u8 = undefined;
                        const mk = try r.readKeyOrSkip(&kb);
                        try r.expectByte(':');
                        if (mk) |key| {
                            if (std.mem.eql(u8, key, "role")) {
                                role_str = try r.readSmallString(&role_buf);
                            } else if (std.mem.eql(u8, key, "type")) {
                                itype = try r.readSmallString(&itype_buf);
                            } else if (std.mem.eql(u8, key, "name")) {
                                if (!r.consumeKeyword("null")) {
                                    const nr = try r.captureValueSlice(2);
                                    msg_name = try unescapeQuotedJson(nr, scratch, &scratch_pos);
                                    fc_name = msg_name;
                                }
                            } else if (std.mem.eql(u8, key, "call_id") or std.mem.eql(u8, key, "tool_call_id")) {
                                if (!r.consumeKeyword("null")) {
                                    const cr = try r.captureValueSlice(2);
                                    call_id = try unescapeQuotedJson(cr, scratch, &scratch_pos);
                                }
                            } else if (std.mem.eql(u8, key, "arguments")) {
                                if (r.peek() == '"') {
                                    const ar = try r.captureValueSlice(2);
                                    fc_args = try unescapeQuotedJson(ar, scratch, &scratch_pos);
                                } else if (!r.consumeKeyword("null")) {
                                    fc_args = try r.captureValueSlice(2);
                                }
                            } else if (std.mem.eql(u8, key, "reasoning_content")) {
                                if (!r.consumeKeyword("null")) {
                                    const rr = try r.captureValueSlice(2);
                                    reasoning_txt = try unescapeQuotedJson(rr, scratch, &scratch_pos);
                                }
                            } else if (std.mem.eql(u8, key, "content")) {
                                content_raw = try r.captureValueSlice(2);
                            } else if (std.mem.eql(u8, key, "output")) {
                                output_raw = try r.captureValueSlice(2);
                            } else if (std.mem.eql(u8, key, "tool_calls")) {
                                if (!r.consumeKeyword("null")) {
                                    tool_calls_raw = try r.captureValueSlice(2);
                                }
                            } else {
                                try r.skipValue(2);
                            }
                        } else {
                            try r.skipValue(2);
                        }
                        const sep = r.peek() orelse return error.InvalidJson;
                        if (sep == ',') {
                            r.pos += 1;
                        } else if (sep == '}') {
                            r.pos += 1;
                            break;
                        } else return error.InvalidJson;
                    }
                } else r.pos += 1;

                if (std.mem.eql(u8, itype, "function_call_output")) {
                    const out_txt = if (output_raw) |oraw| blk: {
                        var sub = JsonReader{ .src = oraw };
                        var sub_fw = FixedWriter.init(scratch[scratch_pos..]);
                        if (sub.peek() == '"') {
                            try sub.readStringInto(&sub_fw);
                        } else {
                            try sub_fw.writeAll(oraw);
                        }
                        const slice = sub_fw.written();
                        scratch_pos += sub_fw.pos;
                        break :blk slice;
                    } else "";
                    renderer.pushMessage(.{
                        .role = .tool,
                        .tool_call_id = call_id,
                        .name = msg_name,
                        .content = out_txt,
                    }, msg_idx) catch |err| return mapTemplateError(err);
                    last_msg_is_user = true;
                } else if (std.mem.eql(u8, itype, "function_call")) {
                    const single_tc = [_]chat_template.ToolCallView{.{
                        .id = call_id,
                        .name = fc_name,
                        .arguments_json = fc_args,
                    }};
                    renderer.pushMessage(.{
                        .role = .assistant,
                        .tool_calls = &single_tc,
                    }, msg_idx) catch |err| return mapTemplateError(err);
                    last_msg_is_user = false;
                } else {
                    if (role_str.len == 0) return error.MissingRequiredField;
                    const role = chat_template.Role.parse(role_str) orelse return error.InvalidFieldValue;

                    var parts_buf: [MAX_CONTENT_PARTS_PER_MSG]chat_template.ContentPart = undefined;
                    var parts_len: usize = 0;
                    var calls_buf: [MAX_TOOL_CALLS_PER_MSG]chat_template.ToolCallView = undefined;
                    var calls_len: usize = 0;
                    var trs_buf: [MAX_TOOL_CALLS_PER_MSG]PendingToolResultMsg = undefined;
                    var trs_len: usize = 0;

                    if (content_raw) |craw| {
                        try parseMessageContentForTemplate(
                            tpl.dialect,
                            craw,
                            &parts_buf,
                            &parts_len,
                            &calls_buf,
                            &calls_len,
                            &trs_buf,
                            &trs_len,
                            &reasoning_txt,
                            scratch,
                            &scratch_pos,
                            signature_key,
                            signature_model_id,
                            out_cache_control,
                            media_ctx,
                        );
                    }
                    if (tool_calls_raw) |tc_raw| {
                        try parseOpenAiToolCallsToViews(tc_raw, &calls_buf, &calls_len, scratch, &scratch_pos);
                    }

                    if (trs_len > 0) {
                        if (parts_len > 0) {
                            renderer.pushMessage(.{
                                .role = role,
                                .name = msg_name,
                                .parts = parts_buf[0..parts_len],
                            }, msg_idx) catch |err| return mapTemplateError(err);
                        }
                        for (trs_buf[0..trs_len]) |tr_item| {
                            renderer.pushMessage(.{
                                .role = .tool,
                                .tool_call_id = tr_item.tool_use_id,
                                .content = tr_item.content,
                            }, msg_idx) catch |err| return mapTemplateError(err);
                        }
                        last_msg_is_user = true;
                    } else {
                        renderer.pushMessage(.{
                            .role = role,
                            .name = msg_name,
                            .tool_call_id = call_id,
                            .reasoning_content = reasoning_txt,
                            .parts = parts_buf[0..parts_len],
                            .tool_calls = calls_buf[0..calls_len],
                        }, msg_idx) catch |err| return mapTemplateError(err);
                        last_msg_is_user = (role == .user or role == .tool);
                    }
                }
                msg_idx += 1;
                total_messages += 1;

                const sep = r.peek() orelse return error.InvalidJson;
                if (sep == ',') {
                    r.pos += 1;
                } else if (sep == ']') {
                    r.pos += 1;
                    break;
                } else return error.InvalidJson;
            }
        }
    }

    renderer.finish() catch |err| return mapTemplateError(err);
    const boundary: ?usize = if (total_messages >= 2 and last_msg_is_user)
        renderer.last_user_msg_byte_offset
    else
        null;
    return .{
        .prompt_len = fw.pos,
        .span_count = @intCast(span_rec.count),
        .last_user_msg_byte_offset = boundary,
        .starts_in_think = renderer.starts_in_think,
    };
}

fn parseStopValue(r: *JsonReader, out_cfg: *sampling_mod.StopConfig) ParseError!void {
    if (r.consumeKeyword("null")) return;
    const ch = r.peek() orelse return error.InvalidJson;
    if (ch == '"') {
        var sbuf: [sampling_mod.MAX_STOP_BYTES]u8 = undefined;
        const s = r.readSmallString(&sbuf) catch |err| switch (err) {
            error.BufferTooSmall => return error.InvalidFieldValue,
            else => return err,
        };
        out_cfg.add(s) catch return error.InvalidFieldValue;
        return;
    }
    if (ch == '[') {
        r.pos += 1;
        if (r.peek() == ']') {
            r.pos += 1;
            return;
        }
        while (true) {
            var sbuf: [sampling_mod.MAX_STOP_BYTES]u8 = undefined;
            const s = r.readSmallString(&sbuf) catch |err| switch (err) {
                error.BufferTooSmall => return error.InvalidFieldValue,
                else => return err,
            };
            out_cfg.add(s) catch return error.InvalidFieldValue;
            const sep = r.peek() orelse return error.InvalidJson;
            if (sep == ',') {
                r.pos += 1;
            } else if (sep == ']') {
                r.pos += 1;
                return;
            } else return error.InvalidJson;
        }
    }
    return error.InvalidFieldValue;
}

fn parseResponseFormatObject(
    r: *JsonReader,
    out_kind: *ResponseFormatKind,
    out_strict: *bool,
    out_schema_json: *[]const u8,
) ParseError!void {
    try r.expectByte('{');
    if (r.peek() == '}') {
        r.pos += 1;
        return;
    }
    while (true) {
        var kbuf: [64]u8 = undefined;
        const mk = try r.readKeyOrSkip(&kbuf);
        try r.expectByte(':');
        if (mk) |key| {
            if (std.mem.eql(u8, key, "type")) {
                var tbuf: [32]u8 = undefined;
                const t = try r.readSmallString(&tbuf);
                if (std.mem.eql(u8, t, "text")) {
                    out_kind.* = .text;
                } else if (std.mem.eql(u8, t, "json_object")) {
                    out_kind.* = .json_object;
                } else if (std.mem.eql(u8, t, "json_schema")) {
                    out_kind.* = .json_schema;
                } else if (std.mem.eql(u8, t, "gbnf")) {
                    out_kind.* = .gbnf;
                } else return error.InvalidFieldValue;
            } else if (std.mem.eql(u8, key, "json_schema") and r.peek() == '{') {
                r.pos += 1;
                if (r.peek() != '}') {
                    while (true) {
                        var sk_buf: [64]u8 = undefined;
                        const msk = try r.readKeyOrSkip(&sk_buf);
                        try r.expectByte(':');
                        if (msk != null and std.mem.eql(u8, msk.?, "schema")) {
                            out_schema_json.* = try r.captureValueSlice(3);
                        } else if (msk != null and std.mem.eql(u8, msk.?, "strict")) {
                            out_strict.* = try r.readBool();
                        } else {
                            try r.skipValue(3);
                        }
                        const ssep = r.peek() orelse return error.InvalidJson;
                        if (ssep == ',') {
                            r.pos += 1;
                        } else if (ssep == '}') {
                            r.pos += 1;
                            break;
                        } else return error.InvalidJson;
                    }
                } else r.pos += 1;
            } else if (std.mem.eql(u8, key, "schema")) {
                out_schema_json.* = try r.captureValueSlice(2);
            } else if (std.mem.eql(u8, key, "strict")) {
                out_strict.* = try r.readBool();
            } else if (std.mem.eql(u8, key, "grammar")) {
                out_schema_json.* = try r.captureValueSlice(2);
            } else {
                try r.skipValue(2);
            }
        } else {
            try r.skipValue(2);
        }
        const sep = r.peek() orelse return error.InvalidJson;
        if (sep == ',') {
            r.pos += 1;
        } else if (sep == '}') {
            r.pos += 1;
            return;
        } else return error.InvalidJson;
    }
}

/// Zero-allocation parser for `/v1/chat/completions`, `/v1/responses`, and
/// `/v1/messages`. Translates all three protocols via the declarative
/// `ChatTemplate` (`ChatML`, `DeepSeek`, `Inkling 2`, `Hy4`, or `custom`).
pub fn parseInferenceRequest(
    endpoint: Endpoint,
    body: []const u8,
    default_model: []const u8,
    prompt_buf: []u8,
    model_buf: []u8,
) ParseError!ParsedRequest {
    const default_tpl = chat_template.ChatTemplate.preset(.chatml);
    return parseInferenceRequestWithTemplate(endpoint, body, default_model, &default_tpl, null, null, null, prompt_buf, model_buf);
}

/// Extended zero-allocation parser supporting optional `prior_chatml` prefix
/// for stateful `/v1/responses` (`previous_response_id`) chaining (`C18`).
pub fn parseInferenceRequestWithPriorPrompt(
    endpoint: Endpoint,
    body: []const u8,
    default_model: []const u8,
    prior_chatml: ?[]const u8,
    prompt_buf: []u8,
    model_buf: []u8,
) ParseError!ParsedRequest {
    const default_tpl = chat_template.ChatTemplate.preset(.chatml);
    return parseInferenceRequestWithTemplate(endpoint, body, default_model, &default_tpl, prior_chatml, null, null, prompt_buf, model_buf);
}

pub fn parseInferenceRequestWithTemplate(
    endpoint: Endpoint,
    body: []const u8,
    default_model: []const u8,
    tpl: *const chat_template.ChatTemplate,
    prior_chatml: ?[]const u8,
    unescape_scratch: ?[]u8,
    signature_key: ?*const [32]u8,
    prompt_buf: []u8,
    model_buf: []u8,
) ParseError!ParsedRequest {
    return parseInferenceRequestFull(
        endpoint,
        body,
        default_model,
        tpl,
        prior_chatml,
        unescape_scratch,
        signature_key,
        .{},
        null,
        null,
        prompt_buf,
        model_buf,
    );
}

fn renderCompletionsPrompt(
    prompt_slice: ?[]const u8,
    suffix_slice: ?[]const u8,
    fim_tokens: FimTokens,
    tok: ?*const tokenizer_mod.Tokenizer,
    unescape_scratch: ?[]u8,
    prompt_buf: []u8,
    out_token_ids: *[MAX_COMPLETION_TOKEN_IDS]u32,
    out_token_ids_len: *u16,
) ParseError!usize {
    const p_raw = prompt_slice orelse return error.MissingRequiredField;
    var stack_scratch: [16 * 1024]u8 = undefined;
    const scratch: []u8 = unescape_scratch orelse &stack_scratch;
    var scratch_pos: usize = 0;

    var suffix_txt: []const u8 = "";
    if (suffix_slice) |sr| {
        var sr_r = JsonReader{ .src = sr };
        if (sr_r.peek() != '"') return error.InvalidFieldValue;
        suffix_txt = try unescapeQuotedJson(sr[sr_r.pos..], scratch, &scratch_pos);
    }

    var pr = JsonReader{ .src = p_raw };
    const pch = pr.peek() orelse return error.InvalidJson;
    if (pch == '"') {
        const p_txt = try unescapeQuotedJson(p_raw[pr.pos..], scratch, &scratch_pos);
        var fw = FixedWriter.init(prompt_buf);
        if (suffix_txt.len > 0) {
            try fw.writeAll(fim_tokens.prefix);
            try fw.writeAll(p_txt);
            try fw.writeAll(fim_tokens.suffix);
            try fw.writeAll(suffix_txt);
            try fw.writeAll(fim_tokens.middle);
        } else {
            try fw.writeAll(p_txt);
        }
        return fw.pos;
    }

    if (pch == '[') {
        pr.pos += 1;
        const first_ch = pr.peek() orelse return error.InvalidJson;
        if (first_ch == ']') return error.InvalidFieldValue;
        if (first_ch == '"') {
            const elem_raw = try pr.captureValueSlice(2);
            const sep = pr.peek() orelse return error.InvalidJson;
            if (sep == ',') return error.UnsupportedFeature;
            if (sep != ']') return error.InvalidJson;
            pr.pos += 1;
            const p_txt = try unescapeQuotedJson(elem_raw, scratch, &scratch_pos);
            var fw = FixedWriter.init(prompt_buf);
            if (suffix_txt.len > 0) {
                try fw.writeAll(fim_tokens.prefix);
                try fw.writeAll(p_txt);
                try fw.writeAll(fim_tokens.suffix);
                try fw.writeAll(suffix_txt);
                try fw.writeAll(fim_tokens.middle);
            } else {
                try fw.writeAll(p_txt);
            }
            return fw.pos;
        }

        var count: usize = 0;
        while (true) {
            const tid = try pr.readU32();
            if (count >= MAX_COMPLETION_TOKEN_IDS) return error.BufferTooSmall;
            out_token_ids[count] = tid;
            count += 1;
            const sep = pr.peek() orelse return error.InvalidJson;
            if (sep == ',') {
                pr.pos += 1;
            } else if (sep == ']') {
                pr.pos += 1;
                break;
            } else return error.InvalidJson;
        }
        out_token_ids_len.* = @intCast(count);

        if (tok) |t| {
            const dec_dst = if (suffix_txt.len > 0) scratch[scratch_pos..] else prompt_buf;
            const decoded = t.decode(out_token_ids[0..count], dec_dst) catch |err| switch (err) {
                error.BufferTooSmall => return error.BufferTooSmall,
                else => return error.InvalidFieldValue,
            };
            if (suffix_txt.len > 0) {
                var fw = FixedWriter.init(prompt_buf);
                try fw.writeAll(fim_tokens.prefix);
                try fw.writeAll(decoded);
                try fw.writeAll(fim_tokens.suffix);
                try fw.writeAll(suffix_txt);
                try fw.writeAll(fim_tokens.middle);
                return fw.pos;
            }
            return decoded.len;
        }

        if (suffix_txt.len > 0) {
            var fw = FixedWriter.init(prompt_buf);
            try fw.writeAll(fim_tokens.prefix);
            try fw.writeAll(fim_tokens.suffix);
            try fw.writeAll(suffix_txt);
            try fw.writeAll(fim_tokens.middle);
            return fw.pos;
        }
        return 0;
    }

    return error.InvalidFieldValue;
}

pub fn parseInferenceRequestFull(
    endpoint: Endpoint,
    body: []const u8,
    default_model: []const u8,
    tpl: *const chat_template.ChatTemplate,
    prior_chatml: ?[]const u8,
    unescape_scratch: ?[]u8,
    signature_key: ?*const [32]u8,
    fim_tokens: FimTokens,
    tok: ?*const tokenizer_mod.Tokenizer,
    media_buf: ?[]u8,
    prompt_buf: []u8,
    model_buf: []u8,
) ParseError!ParsedRequest {
    return parseInferenceRequestFullWithPriorSpans(
        endpoint,
        body,
        default_model,
        tpl,
        prior_chatml,
        null,
        unescape_scratch,
        signature_key,
        fim_tokens,
        tok,
        media_buf,
        prompt_buf,
        model_buf,
    );
}

fn readLoopCdMaxAlpha(r: *JsonReader) ParseError!f32 {
    const v = try r.readSignedF32();
    if (!std.math.isFinite(v) or v < 0.0 or v > 4.0) return error.InvalidFieldValue;
    return v;
}

fn readLoopCdBeta(r: *JsonReader) ParseError!f32 {
    const v = try r.readSignedF32();
    if (!std.math.isFinite(v) or v <= 0.0 or v > 1.0) return error.InvalidFieldValue;
    return v;
}

pub fn parseInferenceRequestFullWithPriorSpans(
    endpoint: Endpoint,
    body: []const u8,
    default_model: []const u8,
    tpl: *const chat_template.ChatTemplate,
    prior_chatml: ?[]const u8,
    prior_spans: ?[]const chat_template.PromptSpan,
    unescape_scratch: ?[]u8,
    signature_key: ?*const [32]u8,
    fim_tokens: FimTokens,
    tok: ?*const tokenizer_mod.Tokenizer,
    media_buf: ?[]u8,
    prompt_buf: []u8,
    model_buf: []u8,
) ParseError!ParsedRequest {
    return parseInferenceRequestFullWithDefaults(
        endpoint,
        body,
        default_model,
        tpl,
        prior_chatml,
        prior_spans,
        unescape_scratch,
        signature_key,
        fim_tokens,
        tok,
        media_buf,
        .{},
        prompt_buf,
        model_buf,
    );
}

pub fn parseInferenceRequestFullWithDefaults(
    endpoint: Endpoint,
    body: []const u8,
    default_model: []const u8,
    tpl: *const chat_template.ChatTemplate,
    prior_chatml: ?[]const u8,
    prior_spans: ?[]const chat_template.PromptSpan,
    unescape_scratch: ?[]u8,
    signature_key: ?*const [32]u8,
    fim_tokens: FimTokens,
    tok: ?*const tokenizer_mod.Tokenizer,
    media_buf: ?[]u8,
    loop_cd_defaults: LoopCdRequestParams,
    prompt_buf: []u8,
    model_buf: []u8,
) ParseError!ParsedRequest {
    var r = JsonReader{ .src = body };
    try r.expectByte('{');

    var model_len: usize = 0;
    var max_tokens: u32 = DEFAULT_MAX_TOKENS;
    var has_max_completion_tokens = false;
    var temperature: f32 = 0.0;
    var seed: ?u64 = null;
    var stream: bool = false;
    var ignore_eos: bool = false;
    var top_enable_thinking: ?bool = null;
    var kw_enable_thinking: ?bool = null;
    var thinking_type_enabled: ?bool = null;
    var kw_preserved_thinking: ?bool = null;
    var top_reasoning_effort: ?ReasoningEffort = null;
    var kw_reasoning_effort: ?ReasoningEffort = null;
    var nested_reasoning_effort: ?ReasoningEffort = null;
    var reasoning_summary: ReasoningSummaryMode = .auto;
    var flat_loop_cd_enabled: ?bool = null;
    var obj_loop_cd_enabled: ?bool = null;
    var flat_loop_cd_max_alpha: ?f32 = null;
    var obj_loop_cd_max_alpha: ?f32 = null;
    var flat_loop_cd_beta: ?f32 = null;
    var obj_loop_cd_beta: ?f32 = null;
    var flat_loop_cd_exclude_thinking: ?bool = null;
    var obj_loop_cd_exclude_thinking: ?bool = null;
    var flat_max_loops: ?u32 = null;
    var obj_max_loops: ?u32 = null;
    var ngram_domain_buf: [MAX_NGRAM_DOMAIN_BYTES]u8 = @splat(0);
    var ngram_domain_len: u8 = 0;

    var top_p: f32 = 1.0;
    var top_k: u32 = 0;
    var min_p: f32 = 0.0;
    var presence_penalty: f32 = 0.0;
    var frequency_penalty: f32 = 0.0;
    var repetition_penalty: f32 = 1.0;
    var logit_bias_entries: [sampling_mod.MAX_LOGIT_BIAS_ENTRIES]sampling_mod.LogitBiasEntry = undefined;
    var logit_bias_len: u8 = 0;
    var logprobs: bool = false;
    var legacy_logprobs: ?u8 = null;
    var top_logprobs: u8 = 0;
    var stop_config = sampling_mod.StopConfig.init();
    var stream_include_usage: bool = false;
    var cache_control_pin: bool = false;
    var thinking_budget_tokens: ?u32 = null;
    var store_response: bool = true;

    var prev_resp_id_buf: [MAX_RESPONSE_ID_BYTES]u8 = @splat(0);
    var prev_resp_id_len: u8 = 0;

    var tools: [MAX_TOOLS_PER_REQUEST]ParsedToolSpec = undefined;
    var tool_count: u8 = 0;
    var tools_raw_slice: ?[]const u8 = null;
    var tool_choice: ToolChoiceMode = .auto;
    var tool_choice_name_buf: [MAX_TOOL_NAME_BYTES]u8 = @splat(0);
    var tool_choice_name_len: u8 = 0;
    var parallel_tool_calls: bool = true;

    var response_format: ResponseFormatKind = .text;
    var response_format_strict: bool = false;
    var response_format_schema_json: []const u8 = "";

    var system_slice: ?[]const u8 = null;
    var messages_slice: ?[]const u8 = null;
    var input_slice: ?[]const u8 = null;
    var prompt_slice: ?[]const u8 = null;
    var suffix_slice: ?[]const u8 = null;

    if (r.peek() != '}') {
        while (true) {
            var key_buf: [64]u8 = undefined;
            const maybe_key = try r.readKeyOrSkip(&key_buf);
            try r.expectByte(':');

            if (maybe_key == null) {
                try r.skipValue(1);
            } else if (std.mem.eql(u8, maybe_key.?, "model")) {
                if (r.consumeKeyword("null")) {
                    model_len = 0;
                } else {
                    const m = try r.readSmallString(model_buf);
                    model_len = m.len;
                }
            } else if (std.mem.eql(u8, maybe_key.?, "messages")) {
                messages_slice = try r.captureValueSlice(1);
            } else if (std.mem.eql(u8, maybe_key.?, "input")) {
                input_slice = try r.captureValueSlice(1);
            } else if (std.mem.eql(u8, maybe_key.?, "prompt")) {
                if (!r.consumeKeyword("null")) {
                    prompt_slice = try r.captureValueSlice(1);
                }
            } else if (std.mem.eql(u8, maybe_key.?, "suffix")) {
                if (!r.consumeKeyword("null")) {
                    suffix_slice = try r.captureValueSlice(1);
                }
            } else if (std.mem.eql(u8, maybe_key.?, "system") or std.mem.eql(u8, maybe_key.?, "instructions")) {
                if (!r.consumeKeyword("null")) {
                    system_slice = try r.captureValueSlice(1);
                }
            } else if (std.mem.eql(u8, maybe_key.?, "max_completion_tokens")) {
                if (!r.consumeKeyword("null")) {
                    max_tokens = try r.readU32();
                    if (max_tokens == 0) return error.InvalidFieldValue;
                    has_max_completion_tokens = true;
                }
            } else if (std.mem.eql(u8, maybe_key.?, "max_output_tokens") or std.mem.eql(u8, maybe_key.?, "max_tokens")) {
                if (!r.consumeKeyword("null")) {
                    const val = try r.readU32();
                    if (val == 0) return error.InvalidFieldValue;
                    if (!has_max_completion_tokens) {
                        max_tokens = val;
                    }
                }
            } else if (std.mem.eql(u8, maybe_key.?, "temperature")) {
                if (!r.consumeKeyword("null")) {
                    temperature = try r.readF32();
                }
            } else if (std.mem.eql(u8, maybe_key.?, "top_p")) {
                if (!r.consumeKeyword("null")) {
                    top_p = try r.readF32();
                    if (!(top_p > 0.0) or top_p > 1.0) return error.InvalidFieldValue;
                }
            } else if (std.mem.eql(u8, maybe_key.?, "top_k")) {
                if (!r.consumeKeyword("null")) {
                    top_k = try r.readU32();
                }
            } else if (std.mem.eql(u8, maybe_key.?, "min_p")) {
                if (!r.consumeKeyword("null")) {
                    min_p = try r.readF32();
                    if (min_p > 1.0) return error.InvalidFieldValue;
                }
            } else if (std.mem.eql(u8, maybe_key.?, "presence_penalty")) {
                if (!r.consumeKeyword("null")) {
                    presence_penalty = try r.readSignedF32();
                    if (presence_penalty < -2.0 or presence_penalty > 2.0) return error.InvalidFieldValue;
                }
            } else if (std.mem.eql(u8, maybe_key.?, "frequency_penalty")) {
                if (!r.consumeKeyword("null")) {
                    frequency_penalty = try r.readSignedF32();
                    if (frequency_penalty < -2.0 or frequency_penalty > 2.0) return error.InvalidFieldValue;
                }
            } else if (std.mem.eql(u8, maybe_key.?, "repetition_penalty")) {
                if (!r.consumeKeyword("null")) {
                    repetition_penalty = try r.readF32();
                    if (!(repetition_penalty > 0.0)) return error.InvalidFieldValue;
                }
            } else if (std.mem.eql(u8, maybe_key.?, "logit_bias")) {
                if (!r.consumeKeyword("null")) {
                    try r.expectByte('{');
                    if (r.peek() != '}') {
                        while (true) {
                            var tid_buf: [24]u8 = undefined;
                            const tid_str = r.readSmallString(&tid_buf) catch |err| switch (err) {
                                error.BufferTooSmall => return error.InvalidFieldValue,
                                else => return err,
                            };
                            try r.expectByte(':');
                            const tid = std.fmt.parseInt(u32, tid_str, 10) catch return error.InvalidFieldValue;
                            const bias = try r.readSignedF32();
                            if (bias < -100.0 or bias > 100.0) return error.InvalidFieldValue;
                            if (logit_bias_len >= sampling_mod.MAX_LOGIT_BIAS_ENTRIES) return error.BufferTooSmall;
                            logit_bias_entries[logit_bias_len] = .{ .token_id = tid, .bias = bias };
                            logit_bias_len += 1;

                            const sep = r.peek() orelse return error.InvalidJson;
                            if (sep == ',') {
                                r.pos += 1;
                            } else if (sep == '}') {
                                r.pos += 1;
                                break;
                            } else return error.InvalidJson;
                        }
                    } else r.pos += 1;
                }
            } else if (std.mem.eql(u8, maybe_key.?, "logprobs")) {
                if (!r.consumeKeyword("null")) {
                    if (endpoint == .completions) {
                        const pch = r.peek() orelse return error.InvalidJson;
                        if (pch == 't' or pch == 'f') {
                            logprobs = try r.readBool();
                            legacy_logprobs = if (logprobs) 1 else null;
                        } else {
                            const lv = try r.readU32();
                            if (lv > 5) return error.InvalidFieldValue;
                            legacy_logprobs = @intCast(lv);
                            logprobs = true;
                            top_logprobs = @intCast(lv);
                        }
                    } else {
                        logprobs = try r.readBool();
                    }
                }
            } else if (std.mem.eql(u8, maybe_key.?, "top_logprobs")) {
                if (!r.consumeKeyword("null")) {
                    const v = try r.readU32();
                    if (v > sampling_mod.MAX_TOP_LOGPROBS) return error.InvalidFieldValue;
                    top_logprobs = @intCast(v);
                    if (top_logprobs > 0) logprobs = true;
                }
            } else if (std.mem.eql(u8, maybe_key.?, "stop") or std.mem.eql(u8, maybe_key.?, "stop_sequences")) {
                try parseStopValue(&r, &stop_config);
            } else if (std.mem.eql(u8, maybe_key.?, "stream_options")) {
                if (!r.consumeKeyword("null")) {
                    try r.expectByte('{');
                    if (r.peek() != '}') {
                        while (true) {
                            var sk_buf: [64]u8 = undefined;
                            const msk = try r.readKeyOrSkip(&sk_buf);
                            try r.expectByte(':');
                            if (msk != null and std.mem.eql(u8, msk.?, "include_usage")) {
                                stream_include_usage = try r.readBool();
                            } else {
                                try r.skipValue(2);
                            }
                            const sep = r.peek() orelse return error.InvalidJson;
                            if (sep == ',') {
                                r.pos += 1;
                            } else if (sep == '}') {
                                r.pos += 1;
                                break;
                            } else return error.InvalidJson;
                        }
                    } else r.pos += 1;
                }
            } else if (std.mem.eql(u8, maybe_key.?, "tools")) {
                if (!r.consumeKeyword("null")) {
                    const t_slice = try r.captureValueSlice(1);
                    tool_count = try parseToolsArray(t_slice, &tools);
                    if (tool_count > 0) tools_raw_slice = t_slice;
                }
            } else if (std.mem.eql(u8, maybe_key.?, "tool_choice")) {
                if (!r.consumeKeyword("null")) {
                    const tc_ch = r.peek() orelse return error.InvalidJson;
                    if (tc_ch == '"') {
                        var tcbuf: [32]u8 = undefined;
                        const mode_s = try r.readSmallString(&tcbuf);
                        if (std.mem.eql(u8, mode_s, "auto")) {
                            tool_choice = .auto;
                        } else if (std.mem.eql(u8, mode_s, "none")) {
                            tool_choice = .none;
                        } else if (std.mem.eql(u8, mode_s, "required") or std.mem.eql(u8, mode_s, "any")) {
                            tool_choice = .required;
                        } else return error.InvalidFieldValue;
                    } else if (tc_ch == '{') {
                        r.pos += 1;
                        if (r.peek() != '}') {
                            while (true) {
                                var tk_buf: [64]u8 = undefined;
                                const mtk = try r.readKeyOrSkip(&tk_buf);
                                try r.expectByte(':');
                                if (mtk) |tkey| {
                                    if (std.mem.eql(u8, tkey, "type")) {
                                        var tv_buf: [32]u8 = undefined;
                                        const tv = try r.readSmallString(&tv_buf);
                                        if (std.mem.eql(u8, tv, "auto")) {
                                            tool_choice = .auto;
                                        } else if (std.mem.eql(u8, tv, "none")) {
                                            tool_choice = .none;
                                        } else if (std.mem.eql(u8, tv, "any") or std.mem.eql(u8, tv, "required")) {
                                            tool_choice = .required;
                                        } else if (std.mem.eql(u8, tv, "tool") or std.mem.eql(u8, tv, "function")) {
                                            tool_choice = .named;
                                        } else return error.InvalidFieldValue;
                                    } else if (std.mem.eql(u8, tkey, "name")) {
                                        const nm = r.readSmallString(&tool_choice_name_buf) catch |err| switch (err) {
                                            error.BufferTooSmall => return error.InvalidFieldValue,
                                            else => return err,
                                        };
                                        tool_choice_name_len = @intCast(nm.len);
                                        tool_choice = .named;
                                    } else if (std.mem.eql(u8, tkey, "function") and r.peek() == '{') {
                                        r.pos += 1;
                                        if (r.peek() != '}') {
                                            while (true) {
                                                var fk_buf: [64]u8 = undefined;
                                                const mfk = try r.readKeyOrSkip(&fk_buf);
                                                try r.expectByte(':');
                                                if (mfk != null and std.mem.eql(u8, mfk.?, "name")) {
                                                    const nm = r.readSmallString(&tool_choice_name_buf) catch |err| switch (err) {
                                                        error.BufferTooSmall => return error.InvalidFieldValue,
                                                        else => return err,
                                                    };
                                                    tool_choice_name_len = @intCast(nm.len);
                                                    tool_choice = .named;
                                                } else {
                                                    try r.skipValue(3);
                                                }
                                                const fsep = r.peek() orelse return error.InvalidJson;
                                                if (fsep == ',') {
                                                    r.pos += 1;
                                                } else if (fsep == '}') {
                                                    r.pos += 1;
                                                    break;
                                                } else return error.InvalidJson;
                                            }
                                        } else r.pos += 1;
                                    } else if (std.mem.eql(u8, tkey, "disable_parallel_tool_use")) {
                                        parallel_tool_calls = !(try r.readBool());
                                    } else {
                                        try r.skipValue(2);
                                    }
                                } else {
                                    try r.skipValue(2);
                                }
                                const sep = r.peek() orelse return error.InvalidJson;
                                if (sep == ',') {
                                    r.pos += 1;
                                } else if (sep == '}') {
                                    r.pos += 1;
                                    break;
                                } else return error.InvalidJson;
                            }
                        } else r.pos += 1;
                    } else return error.InvalidFieldValue;
                }
            } else if (std.mem.eql(u8, maybe_key.?, "parallel_tool_calls")) {
                if (!r.consumeKeyword("null")) {
                    parallel_tool_calls = try r.readBool();
                }
            } else if (std.mem.eql(u8, maybe_key.?, "response_format")) {
                if (!r.consumeKeyword("null")) {
                    try parseResponseFormatObject(&r, &response_format, &response_format_strict, &response_format_schema_json);
                }
            } else if (std.mem.eql(u8, maybe_key.?, "text")) {
                // OpenAI `/v1/responses` `text.format` structured output configuration.
                if (!r.consumeKeyword("null")) {
                    try r.expectByte('{');
                    if (r.peek() != '}') {
                        while (true) {
                            var tk_buf: [64]u8 = undefined;
                            const mtk = try r.readKeyOrSkip(&tk_buf);
                            try r.expectByte(':');
                            if (mtk != null and std.mem.eql(u8, mtk.?, "format")) {
                                if (!r.consumeKeyword("null")) {
                                    try parseResponseFormatObject(&r, &response_format, &response_format_strict, &response_format_schema_json);
                                }
                            } else {
                                try r.skipValue(2);
                            }
                            const sep = r.peek() orelse return error.InvalidJson;
                            if (sep == ',') {
                                r.pos += 1;
                            } else if (sep == '}') {
                                r.pos += 1;
                                break;
                            } else return error.InvalidJson;
                        }
                    } else r.pos += 1;
                }
            } else if (std.mem.eql(u8, maybe_key.?, "reasoning")) {
                // OpenAI `/v1/responses` `reasoning.effort` + `reasoning.summary`.
                if (!r.consumeKeyword("null")) {
                    try r.expectByte('{');
                    if (r.peek() != '}') {
                        while (true) {
                            var rk_buf: [64]u8 = undefined;
                            const mrk = try r.readKeyOrSkip(&rk_buf);
                            try r.expectByte(':');
                            if (mrk != null and std.mem.eql(u8, mrk.?, "effort")) {
                                if (!r.consumeKeyword("null")) {
                                    nested_reasoning_effort = try readReasoningEffortValue(&r);
                                }
                            } else if (mrk != null and std.mem.eql(u8, mrk.?, "summary")) {
                                if (r.consumeKeyword("null")) {
                                    reasoning_summary = .none;
                                } else {
                                    var sbuf: [24]u8 = undefined;
                                    const sm = try r.readSmallString(&sbuf);
                                    reasoning_summary = try ReasoningSummaryMode.parseString(sm);
                                }
                            } else {
                                try r.skipValue(2);
                            }
                            const sep = r.peek() orelse return error.InvalidJson;
                            if (sep == ',') {
                                r.pos += 1;
                            } else if (sep == '}') {
                                r.pos += 1;
                                break;
                            } else return error.InvalidJson;
                        }
                    } else r.pos += 1;
                }
            } else if (std.mem.eql(u8, maybe_key.?, "reasoning_effort")) {
                if (!r.consumeKeyword("null")) {
                    top_reasoning_effort = try readReasoningEffortValue(&r);
                }
            } else if (std.mem.eql(u8, maybe_key.?, "store")) {
                if (!r.consumeKeyword("null")) {
                    store_response = try r.readBool();
                }
            } else if (std.mem.eql(u8, maybe_key.?, "seed")) {
                seed = try r.readOptionalU64();
            } else if (std.mem.eql(u8, maybe_key.?, "stream")) {
                stream = try r.readBool();
            } else if (std.mem.eql(u8, maybe_key.?, "ignore_eos")) {
                ignore_eos = try r.readBool();
            } else if (std.mem.eql(u8, maybe_key.?, "enable_thinking")) {
                top_enable_thinking = try r.readBool();
            } else if (std.mem.eql(u8, maybe_key.?, "chat_template_kwargs")) {
                if (r.peek() == '{') {
                    r.pos += 1;
                    if (r.peek() != '}') {
                        while (true) {
                            var sub_key_buf: [64]u8 = undefined;
                            const maybe_sub = try r.readKeyOrSkip(&sub_key_buf);
                            try r.expectByte(':');
                            if (maybe_sub != null and std.mem.eql(u8, maybe_sub.?, "enable_thinking")) {
                                kw_enable_thinking = try r.readBool();
                            } else if (maybe_sub != null and std.mem.eql(u8, maybe_sub.?, "reasoning_effort")) {
                                if (!r.consumeKeyword("null")) {
                                    kw_reasoning_effort = try readReasoningEffortValue(&r);
                                }
                            } else if (maybe_sub != null and std.mem.eql(u8, maybe_sub.?, "preserved_thinking")) {
                                kw_preserved_thinking = try r.readBool();
                            } else {
                                try r.skipValue(2);
                            }
                            const sep = r.peek() orelse return error.InvalidJson;
                            if (sep == ',') {
                                r.pos += 1;
                            } else if (sep == '}') {
                                r.pos += 1;
                                break;
                            } else {
                                return error.InvalidJson;
                            }
                        }
                    } else {
                        r.pos += 1;
                    }
                } else {
                    try r.skipValue(1);
                }
            } else if (std.mem.eql(u8, maybe_key.?, "thinking")) {
                if (r.peek() == '{') {
                    r.pos += 1;
                    if (r.peek() != '}') {
                        while (true) {
                            var sub_key_buf: [64]u8 = undefined;
                            const maybe_sub = try r.readKeyOrSkip(&sub_key_buf);
                            try r.expectByte(':');
                            if (maybe_sub != null and std.mem.eql(u8, maybe_sub.?, "type")) {
                                var type_buf: [32]u8 = undefined;
                                const t = try r.readSmallString(&type_buf);
                                if (std.mem.eql(u8, t, "disabled")) {
                                    thinking_type_enabled = false;
                                } else if (std.mem.eql(u8, t, "enabled")) {
                                    thinking_type_enabled = true;
                                } else {
                                    return error.InvalidFieldValue;
                                }
                            } else if (maybe_sub != null and std.mem.eql(u8, maybe_sub.?, "budget_tokens")) {
                                if (!r.consumeKeyword("null")) {
                                    const bt = try r.readU32();
                                    if (bt == 0) return error.InvalidFieldValue;
                                    thinking_budget_tokens = bt;
                                }
                            } else {
                                try r.skipValue(2);
                            }
                            const sep = r.peek() orelse return error.InvalidJson;
                            if (sep == ',') {
                                r.pos += 1;
                            } else if (sep == '}') {
                                r.pos += 1;
                                break;
                            } else {
                                return error.InvalidJson;
                            }
                        }
                    } else {
                        r.pos += 1;
                    }
                } else {
                    try r.skipValue(1);
                }
            } else if (std.mem.eql(u8, maybe_key.?, "previous_response_id")) {
                if (r.consumeKeyword("null")) {
                    prev_resp_id_len = 0;
                } else {
                    const pid = r.readSmallString(&prev_resp_id_buf) catch |err| switch (err) {
                        error.BufferTooSmall => return error.InvalidFieldValue,
                        else => return err,
                    };
                    if (pid.len == 0) return error.InvalidFieldValue;
                    prev_resp_id_len = @intCast(pid.len);
                }
            } else if (std.mem.eql(u8, maybe_key.?, "ngram_domain")) {
                if (r.consumeKeyword("null")) {
                    ngram_domain_len = 0;
                } else {
                    const dom = r.readSmallString(&ngram_domain_buf) catch |err| switch (err) {
                        error.BufferTooSmall => return error.InvalidFieldValue,
                        else => return err,
                    };
                    if (!ngram_nvme.isValidDomainId(dom)) return error.InvalidFieldValue;
                    ngram_domain_len = @intCast(dom.len);
                }
            } else if (std.mem.eql(u8, maybe_key.?, "loop_cd")) {
                if (r.consumeKeyword("null")) {
                    // Preserve server defaults.
                } else if (r.peek() == '{') {
                    r.pos += 1;
                    var saw_enabled = false;
                    if (r.peek() != '}') {
                        while (true) {
                            var sub_key_buf: [64]u8 = undefined;
                            const maybe_sub = try r.readKeyOrSkip(&sub_key_buf);
                            try r.expectByte(':');
                            if (maybe_sub != null and std.mem.eql(u8, maybe_sub.?, "enabled")) {
                                if (!r.consumeKeyword("null")) {
                                    obj_loop_cd_enabled = try r.readBool();
                                    saw_enabled = true;
                                }
                            } else if (maybe_sub != null and std.mem.eql(u8, maybe_sub.?, "max_alpha")) {
                                if (!r.consumeKeyword("null")) {
                                    obj_loop_cd_max_alpha = try readLoopCdMaxAlpha(&r);
                                }
                            } else if (maybe_sub != null and std.mem.eql(u8, maybe_sub.?, "beta")) {
                                if (!r.consumeKeyword("null")) {
                                    obj_loop_cd_beta = try readLoopCdBeta(&r);
                                }
                            } else if (maybe_sub != null and std.mem.eql(u8, maybe_sub.?, "exclude_thinking")) {
                                if (!r.consumeKeyword("null")) {
                                    obj_loop_cd_exclude_thinking = try r.readBool();
                                }
                            } else if (maybe_sub != null and std.mem.eql(u8, maybe_sub.?, "max_loops")) {
                                if (!r.consumeKeyword("null")) {
                                    obj_max_loops = try r.readU32();
                                }
                            } else {
                                try r.skipValue(2);
                            }
                            const sep = r.peek() orelse return error.InvalidJson;
                            if (sep == ',') {
                                r.pos += 1;
                            } else if (sep == '}') {
                                r.pos += 1;
                                break;
                            } else {
                                return error.InvalidJson;
                            }
                        }
                    } else {
                        r.pos += 1;
                    }
                    if (!saw_enabled) {
                        obj_loop_cd_enabled = true;
                    }
                } else {
                    flat_loop_cd_enabled = try r.readBool();
                }
            } else if (std.mem.eql(u8, maybe_key.?, "loop_cd_max_alpha")) {
                if (!r.consumeKeyword("null")) {
                    flat_loop_cd_max_alpha = try readLoopCdMaxAlpha(&r);
                }
            } else if (std.mem.eql(u8, maybe_key.?, "loop_cd_beta")) {
                if (!r.consumeKeyword("null")) {
                    flat_loop_cd_beta = try readLoopCdBeta(&r);
                }
            } else if (std.mem.eql(u8, maybe_key.?, "loop_cd_exclude_thinking")) {
                if (!r.consumeKeyword("null")) {
                    flat_loop_cd_exclude_thinking = try r.readBool();
                }
            } else if (std.mem.eql(u8, maybe_key.?, "max_loops")) {
                if (!r.consumeKeyword("null")) {
                    flat_max_loops = try r.readU32();
                }
            } else {
                try r.skipValue(1);
            }

            const sep = r.peek() orelse return error.InvalidJson;
            if (sep == ',') {
                r.pos += 1;
            } else if (sep == '}') {
                r.pos += 1;
                break;
            } else {
                return error.InvalidJson;
            }
        }
    } else {
        r.pos += 1;
    }

    // Reject trailing non-whitespace bytes after the root JSON object.
    if (r.peek() != null) return error.InvalidJson;

    if (model_len == 0) {
        const copy_len = @min(default_model.len, model_buf.len);
        @memcpy(model_buf[0..copy_len], default_model[0..copy_len]);
        model_len = copy_len;
    }

    if (top_enable_thinking != null and kw_enable_thinking != null and top_enable_thinking.? != kw_enable_thinking.?) {
        return error.InvalidFieldValue;
    }
    const en_bool: ?bool = kw_enable_thinking orelse top_enable_thinking;
    if (en_bool != null and thinking_type_enabled != null and en_bool.? != thinking_type_enabled.?) {
        return error.InvalidFieldValue;
    }
    const resolved_enable_opt: ?bool = en_bool orelse thinking_type_enabled;

    const efforts = [_]?ReasoningEffort{ nested_reasoning_effort, top_reasoning_effort, kw_reasoning_effort };
    var first_effort: ?ReasoningEffort = null;
    for (efforts) |me| {
        if (me) |eff| {
            if (first_effort) |prev| {
                if (!prev.eqlNormalized(eff)) return error.InvalidFieldValue;
            } else {
                first_effort = eff;
            }
        }
    }
    const resolved_effort_opt: ?ReasoningEffort = kw_reasoning_effort orelse top_reasoning_effort orelse nested_reasoning_effort;

    if (resolved_enable_opt != null and resolved_effort_opt != null) {
        if (resolved_enable_opt.? != resolved_effort_opt.?.isThinkingEnabled()) {
            return error.InvalidFieldValue;
        }
    }
    const enable_thinking: bool = if (endpoint == .completions)
        false
    else if (resolved_enable_opt) |b|
        b
    else if (resolved_effort_opt) |e|
        e.isThinkingEnabled()
    else if (thinking_budget_tokens != null)
        true
    else if (response_format != .text)
        false
    else
        true;
    const resolved_effort: ?ReasoningEffort = if (resolved_effort_opt) |e|
        e
    else if (!enable_thinking)
        .none
    else
        null;
    const resolved_budget_tokens: ?u32 = if (enable_thinking) thinking_budget_tokens else null;

    if (flat_loop_cd_max_alpha != null and obj_loop_cd_max_alpha != null and flat_loop_cd_max_alpha.? != obj_loop_cd_max_alpha.?) {
        return error.InvalidFieldValue;
    }
    if (flat_loop_cd_beta != null and obj_loop_cd_beta != null and flat_loop_cd_beta.? != obj_loop_cd_beta.?) {
        return error.InvalidFieldValue;
    }
    if (flat_loop_cd_exclude_thinking != null and obj_loop_cd_exclude_thinking != null and flat_loop_cd_exclude_thinking.? != obj_loop_cd_exclude_thinking.?) {
        return error.InvalidFieldValue;
    }
    if (flat_max_loops != null and obj_max_loops != null and flat_max_loops.? != obj_max_loops.?) {
        return error.InvalidFieldValue;
    }
    const resolved_loop_cd: LoopCdRequestParams = .{
        .enabled = obj_loop_cd_enabled orelse flat_loop_cd_enabled orelse loop_cd_defaults.enabled,
        .max_alpha = obj_loop_cd_max_alpha orelse flat_loop_cd_max_alpha orelse loop_cd_defaults.max_alpha,
        .beta = obj_loop_cd_beta orelse flat_loop_cd_beta orelse loop_cd_defaults.beta,
        .exclude_thinking = obj_loop_cd_exclude_thinking orelse flat_loop_cd_exclude_thinking orelse loop_cd_defaults.exclude_thinking,
        .max_loops = obj_max_loops orelse flat_max_loops orelse loop_cd_defaults.max_loops,
    };

    var prompt_token_ids_buf: [MAX_COMPLETION_TOKEN_IDS]u32 = undefined;
    var prompt_token_ids_len: u16 = 0;
    var prompt_spans_buf: [chat_template.MAX_PROMPT_SPANS]chat_template.PromptSpan = undefined;
    var prompt_span_count: u16 = 0;
    var media_items: [MAX_MEDIA_ITEMS_PER_REQUEST]MediaAttachment = undefined;
    var media_count: u8 = 0;

    const rendered_prompt_len: usize, const rendered_boundary: ?usize, const starts_in_think: bool = if (endpoint == .completions) blk: {
        const plen = try renderCompletionsPrompt(
            prompt_slice,
            suffix_slice,
            fim_tokens,
            tok,
            unescape_scratch,
            prompt_buf,
            &prompt_token_ids_buf,
            &prompt_token_ids_len,
        );
        break :blk .{ plen, null, false };
    } else blk: {
        var media_ctx = MediaContext{
            .buf = media_buf,
            .items = &media_items,
            .count = &media_count,
        };
        const rendered = try renderProtocolToTemplate(
            endpoint,
            tpl,
            prompt_buf,
            prior_chatml,
            prior_spans,
            system_slice,
            messages_slice,
            input_slice,
            tools[0..tool_count],
            tools_raw_slice,
            tool_choice,
            tool_choice_name_buf[0..tool_choice_name_len],
            parallel_tool_calls,
            resolved_effort,
            enable_thinking,
            kw_preserved_thinking,
            unescape_scratch,
            signature_key,
            model_buf[0..model_len],
            &cache_control_pin,
            &media_ctx,
            &prompt_spans_buf,
        );
        prompt_span_count = rendered.span_count;
        break :blk .{ rendered.prompt_len, rendered.last_user_msg_byte_offset, rendered.starts_in_think };
    };

    return .{
        .endpoint = endpoint,
        .model_len = @intCast(model_len),
        .prompt_len = rendered_prompt_len,
        .last_user_msg_byte_offset = rendered_boundary,
        .max_tokens = max_tokens,
        .temperature = temperature,
        .seed = seed,
        .stream = stream,
        .ignore_eos = ignore_eos,
        .enable_thinking = enable_thinking,
        .ngram_domain_buf = ngram_domain_buf,
        .ngram_domain_len = ngram_domain_len,
        .top_p = top_p,
        .top_k = top_k,
        .min_p = min_p,
        .presence_penalty = presence_penalty,
        .frequency_penalty = frequency_penalty,
        .repetition_penalty = repetition_penalty,
        .logit_bias_entries = logit_bias_entries,
        .logit_bias_len = logit_bias_len,
        .logprobs = logprobs,
        .top_logprobs = top_logprobs,
        .stop_config = stop_config,
        .stream_include_usage = stream_include_usage,
        .cache_control_pin = cache_control_pin,
        .thinking_budget_tokens = resolved_budget_tokens,
        .reasoning_effort = resolved_effort,
        .preserved_thinking = kw_preserved_thinking,
        .reasoning_summary = reasoning_summary,
        .starts_in_think = starts_in_think,
        .template_dialect = tpl.dialect,
        .store_response = store_response,
        .previous_response_id_buf = prev_resp_id_buf,
        .previous_response_id_len = prev_resp_id_len,
        .tools = tools,
        .tool_count = tool_count,
        .tool_choice = tool_choice,
        .tool_choice_name_buf = tool_choice_name_buf,
        .tool_choice_name_len = tool_choice_name_len,
        .parallel_tool_calls = parallel_tool_calls,
        .response_format = response_format,
        .response_format_strict = response_format_strict,
        .response_format_schema_json = response_format_schema_json,
        .legacy_logprobs = legacy_logprobs,
        .prompt_token_ids_buf = prompt_token_ids_buf,
        .prompt_token_ids_len = prompt_token_ids_len,
        .prompt_spans_buf = prompt_spans_buf,
        .prompt_span_count = prompt_span_count,
        .media_items = media_items,
        .media_count = media_count,
        .loop_cd = resolved_loop_cd,
    };
}

/// Zero-allocation parser for `POST /v1/embeddings` (`C21` + `W19`).
pub fn parseEmbeddingsRequest(
    body: []const u8,
    default_model: []const u8,
    model_buf: []u8,
    text_scratch: []u8,
) ParseError!EmbedRequest {
    var r = JsonReader{ .src = body };
    try r.expectByte('{');

    var model_len: usize = 0;
    var dimensions: ?u32 = null;
    var encoding_format: EmbedEncodingFormat = .float;
    var inputs: [MAX_EMBEDDING_INPUTS][]const u8 = undefined;
    var input_count: usize = 0;
    var tw = FixedWriter.init(text_scratch);

    if (r.peek() != '}') {
        while (true) {
            var kbuf: [64]u8 = undefined;
            const mk = try r.readKeyOrSkip(&kbuf);
            try r.expectByte(':');
            if (mk) |key| {
                if (std.mem.eql(u8, key, "model")) {
                    if (!r.consumeKeyword("null")) {
                        const m = try r.readSmallString(model_buf);
                        model_len = m.len;
                    }
                } else if (std.mem.eql(u8, key, "dimensions")) {
                    if (!r.consumeKeyword("null")) {
                        const d = try r.readU32();
                        if (d == 0 or d > MAX_EMBEDDING_DIM) return error.InvalidFieldValue;
                        dimensions = d;
                    }
                } else if (std.mem.eql(u8, key, "encoding_format")) {
                    if (!r.consumeKeyword("null")) {
                        var ebuf: [16]u8 = undefined;
                        const ef = try r.readSmallString(&ebuf);
                        if (std.mem.eql(u8, ef, "float")) {
                            encoding_format = .float;
                        } else if (std.mem.eql(u8, ef, "base64")) {
                            encoding_format = .base64;
                        } else return error.InvalidFieldValue;
                    }
                } else if (std.mem.eql(u8, key, "input")) {
                    const ch = r.peek() orelse return error.InvalidJson;
                    if (ch == '"') {
                        const start = tw.pos;
                        try r.readStringInto(&tw);
                        inputs[0] = text_scratch[start..tw.pos];
                        input_count = 1;
                    } else if (ch == '[') {
                        r.pos += 1;
                        if (r.peek() == ']') return error.MissingRequiredField;
                        while (true) {
                            if (input_count >= MAX_EMBEDDING_INPUTS) return error.BufferTooSmall;
                            const start = tw.pos;
                            try r.readStringInto(&tw);
                            inputs[input_count] = text_scratch[start..tw.pos];
                            input_count += 1;
                            const asep = r.peek() orelse return error.InvalidJson;
                            if (asep == ',') {
                                r.pos += 1;
                            } else if (asep == ']') {
                                r.pos += 1;
                                break;
                            } else return error.InvalidJson;
                        }
                    } else return error.InvalidFieldValue;
                } else {
                    try r.skipValue(1);
                }
            } else {
                try r.skipValue(1);
            }
            const sep = r.peek() orelse return error.InvalidJson;
            if (sep == ',') {
                r.pos += 1;
            } else if (sep == '}') {
                r.pos += 1;
                break;
            } else return error.InvalidJson;
        }
    } else r.pos += 1;

    if (r.peek() != null) return error.InvalidJson;
    if (input_count == 0) return error.MissingRequiredField;

    if (model_len == 0) {
        const n = @min(default_model.len, model_buf.len);
        @memcpy(model_buf[0..n], default_model[0..n]);
        model_len = n;
    }
    const model_slice = model_buf[0..model_len];
    return .{
        .model = model_slice,
        .model_tag = parseModelTag(model_slice),
        .inputs = inputs,
        .input_count = input_count,
        .dimensions = dimensions,
        .encoding_format = encoding_format,
    };
}

/// Zero-allocation parser for `POST /v1/rerank` (`C21` + `W19`).
pub fn parseRerankRequest(
    body: []const u8,
    default_model: []const u8,
    model_buf: []u8,
    text_scratch: []u8,
) ParseError!RerankRequest {
    var r = JsonReader{ .src = body };
    try r.expectByte('{');

    var model_len: usize = 0;
    var query_slice: ?[]const u8 = null;
    var docs: [MAX_RERANK_DOCS][]const u8 = undefined;
    var doc_count: usize = 0;
    var top_n: ?u32 = null;
    var return_documents: bool = false;
    var tw = FixedWriter.init(text_scratch);

    if (r.peek() != '}') {
        while (true) {
            var kbuf: [64]u8 = undefined;
            const mk = try r.readKeyOrSkip(&kbuf);
            try r.expectByte(':');
            if (mk) |key| {
                if (std.mem.eql(u8, key, "model")) {
                    if (!r.consumeKeyword("null")) {
                        const m = try r.readSmallString(model_buf);
                        model_len = m.len;
                    }
                } else if (std.mem.eql(u8, key, "query")) {
                    const start = tw.pos;
                    try r.readStringInto(&tw);
                    query_slice = text_scratch[start..tw.pos];
                } else if (std.mem.eql(u8, key, "top_n")) {
                    if (!r.consumeKeyword("null")) {
                        const tn = try r.readU32();
                        if (tn == 0) return error.InvalidFieldValue;
                        top_n = tn;
                    }
                } else if (std.mem.eql(u8, key, "return_documents")) {
                    if (!r.consumeKeyword("null")) {
                        return_documents = try r.readBool();
                    }
                } else if (std.mem.eql(u8, key, "documents")) {
                    try r.expectByte('[');
                    if (r.peek() == ']') return error.MissingRequiredField;
                    while (true) {
                        if (doc_count >= MAX_RERANK_DOCS) return error.BufferTooSmall;
                        const dch = r.peek() orelse return error.InvalidJson;
                        const start = tw.pos;
                        if (dch == '"') {
                            try r.readStringInto(&tw);
                        } else if (dch == '{') {
                            r.pos += 1;
                            if (r.peek() != '}') {
                                while (true) {
                                    var dk_buf: [64]u8 = undefined;
                                    const mdk = try r.readKeyOrSkip(&dk_buf);
                                    try r.expectByte(':');
                                    if (mdk != null and std.mem.eql(u8, mdk.?, "text")) {
                                        try r.readStringInto(&tw);
                                    } else {
                                        try r.skipValue(3);
                                    }
                                    const dsep = r.peek() orelse return error.InvalidJson;
                                    if (dsep == ',') {
                                        r.pos += 1;
                                    } else if (dsep == '}') {
                                        r.pos += 1;
                                        break;
                                    } else return error.InvalidJson;
                                }
                            } else r.pos += 1;
                        } else return error.InvalidFieldValue;
                        docs[doc_count] = text_scratch[start..tw.pos];
                        doc_count += 1;
                        const asep = r.peek() orelse return error.InvalidJson;
                        if (asep == ',') {
                            r.pos += 1;
                        } else if (asep == ']') {
                            r.pos += 1;
                            break;
                        } else return error.InvalidJson;
                    }
                } else {
                    try r.skipValue(1);
                }
            } else {
                try r.skipValue(1);
            }
            const sep = r.peek() orelse return error.InvalidJson;
            if (sep == ',') {
                r.pos += 1;
            } else if (sep == '}') {
                r.pos += 1;
                break;
            } else return error.InvalidJson;
        }
    } else r.pos += 1;

    if (r.peek() != null) return error.InvalidJson;
    const query = query_slice orelse return error.MissingRequiredField;
    if (doc_count == 0) return error.MissingRequiredField;

    if (model_len == 0) {
        const n = @min(default_model.len, model_buf.len);
        @memcpy(model_buf[0..n], default_model[0..n]);
        model_len = n;
    }
    const model_slice = model_buf[0..model_len];
    return .{
        .model = model_slice,
        .model_tag = parseModelTag(model_slice),
        .query = query,
        .documents = docs,
        .document_count = doc_count,
        .top_n = top_n,
        .return_documents = return_documents,
    };
}

/// Zero-allocation JSON response formatter for `POST /v1/embeddings` (`float` & `base64` IEEE-754 LE).
pub fn parseSelectNgramDomainRequest(
    body: []const u8,
    out_buf: *[MAX_NGRAM_DOMAIN_BYTES]u8,
) ParseError![]const u8 {
    var r = JsonReader{ .src = body };
    try r.expectByte('{');
    var domain_len: usize = 0;
    var saw_domain = false;

    if (r.peek() != '}') {
        while (true) {
            var key_buf: [64]u8 = undefined;
            const maybe_key = try r.readKeyOrSkip(&key_buf);
            try r.expectByte(':');
            if (maybe_key != null and std.mem.eql(u8, maybe_key.?, "domain")) {
                const dom = r.readSmallString(out_buf) catch |err| switch (err) {
                    error.BufferTooSmall => return error.InvalidFieldValue,
                    else => return err,
                };
                if (!ngram_nvme.isValidDomainId(dom)) return error.InvalidFieldValue;
                domain_len = dom.len;
                saw_domain = true;
            } else {
                try r.skipValue(1);
            }

            const sep = r.peek() orelse return error.InvalidJson;
            if (sep == ',') {
                r.pos += 1;
            } else if (sep == '}') {
                r.pos += 1;
                break;
            } else {
                return error.InvalidJson;
            }
        }
    } else {
        r.pos += 1;
    }

    if (r.peek() != null) return error.InvalidJson;
    if (!saw_domain) return error.MissingRequiredField;
    return out_buf[0..domain_len];
}

// ---------------------------------------------------------------------------
// Zero-allocation HTTP/1.1 request parser
// ---------------------------------------------------------------------------
