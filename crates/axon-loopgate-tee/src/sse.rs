use std::collections::BTreeMap;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ReassembledToolCall {
    pub index: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub call_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub arguments: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ReassembledSse {
    pub sse_events: usize,
    pub sse_done: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub content: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reasoning_content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ReassembledToolCall>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub parse_errors: usize,
}

fn is_zero(v: &usize) -> bool {
    *v == 0
}

/// Detect whether response looks like Server-Sent Events either from Content-Type
/// header or leading payload bytes. Only called on the background tap worker.
pub fn looks_like_sse(content_type: Option<&str>, chunks: &[Bytes]) -> bool {
    if let Some(ct) = content_type {
        if ct.as_bytes().windows(17).any(|w| w.eq_ignore_ascii_case(b"text/event-stream")) {
            return true;
        }
    }
    for chunk in chunks {
        if chunk.is_empty() {
            continue;
        }
        let s = std::str::from_utf8(chunk).unwrap_or("");
        let trimmed = s.trim_start();
        if trimmed.is_empty() {
            continue;
        }
        return trimmed.starts_with("data:")
            || trimmed.starts_with("event:")
            || trimmed.starts_with(": ");
    }
    false
}

/// Find the next '\n' byte at or after `start` using a 64-bit SWAR compare.
/// Returns usize::MAX if none found. Byte-exact; no allocation.
#[inline(always)]
fn swar_find_nl(bytes: &[u8], start: usize) -> usize {
    let end = bytes.len();
    let mut i = start;
    const TARGET: u64 = 0x0A0A0A0A0A0A0A0A;
    const ONE: u64 = 0x0101010101010101;
    const HIGH: u64 = 0x8080808080808080;
    while i + 8 <= end {
        let v = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        let t = v ^ TARGET;
        let m = (t.wrapping_sub(ONE)) & !t & HIGH;
        if m != 0 {
            let mut k = 0usize;
            let mut msk = m;
            while msk != 0 {
                if msk & 0x80 != 0 {
                    return i + k;
                }
                msk >>= 8;
                k += 1;
            }
        }
        i += 8;
    }
    while i < end {
        if bytes[i] == b'\n' {
            return i;
        }
        i += 1;
    }
    usize::MAX
}

/// Reassembles SSE `Bytes` chunks into a single structured summary.
/// Executed strictly asynchronously on the background tap worker — NEVER on the hot path.
pub fn reassemble_sse_chunks(chunks: &[Bytes]) -> ReassembledSse {
    let mut out = ReassembledSse::default();
    let mut tool_calls_map: BTreeMap<u64, ReassembledToolCall> = BTreeMap::new();

    // Concatenate into a single buffer on the background worker so multi-byte UTF-8
    // sequences or JSON lines split across arbitrary TCP chunk boundaries parse losslessly.
    // Fast path: single chunk — avoid concatenating a fresh Vec then lossy-converting.
    let owned;
    let text: std::borrow::Cow<'_, str> = if chunks.len() == 1 {
        match std::str::from_utf8(&chunks[0]) {
            Ok(s) => std::borrow::Cow::Borrowed(s),
            Err(_) => {
                owned = String::from_utf8_lossy(&chunks[0]).into_owned();
                std::borrow::Cow::Owned(owned)
            }
        }
    } else {
        let total_len: usize = chunks.iter().map(|c| c.len()).sum();
        let mut buf = Vec::with_capacity(total_len);
        for c in chunks {
            buf.extend_from_slice(c);
        }
        owned = String::from_utf8_lossy(&buf).into_owned();
        std::borrow::Cow::Owned(owned)
    };

    // Pre-size hot output buffers when the stream is large; cheap heuristic, never
    // exceeds what would be allocated anyway.
    if text.len() >= 1024 {
        out.content.reserve(text.len() / 2);
        out.reasoning_content.reserve(text.len() / 4);
    }

    let mut event_data_lines: Vec<&str> = Vec::new();

    let mut start = 0usize;
    loop {
        let nl = swar_find_nl(text.as_bytes(), start);
        let raw_line = if nl == usize::MAX { &text[start..] } else { &text[start..nl] };
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() {
            if !event_data_lines.is_empty() {
                if event_data_lines.len() == 1 {
                    process_sse_data(event_data_lines[0], &mut out, &mut tool_calls_map);
                } else {
                    let payload = event_data_lines.join("\n");
                    process_sse_data(&payload, &mut out, &mut tool_calls_map);
                }
                event_data_lines.clear();
            }
        } else if !line.starts_with(':') {
            if let Some(rest) = line.strip_prefix("data:") {
                let trimmed = rest.strip_prefix(' ').unwrap_or(rest);
                event_data_lines.push(trimmed);
            }
        }
        if nl == usize::MAX {
            break;
        }
        start = nl + 1;
    }

    // Flush trailing event if stream ended without final blank line
    if !event_data_lines.is_empty() {
        if event_data_lines.len() == 1 {
            process_sse_data(event_data_lines[0], &mut out, &mut tool_calls_map);
        } else {
            let payload = event_data_lines.join("\n");
            process_sse_data(&payload, &mut out, &mut tool_calls_map);
        }
    }

    out.tool_calls = tool_calls_map.into_values().collect();
    out
}

fn process_sse_data(
    payload: &str,
    out: &mut ReassembledSse,
    tool_calls: &mut BTreeMap<u64, ReassembledToolCall>,
) {
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        return;
    }
    if trimmed == "[DONE]" {
        out.sse_done = true;
        return;
    }

    let val: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(_) => {
            out.parse_errors += 1;
            return;
        }
    };
    out.sse_events += 1;

    // Top-level id / model (OpenAI format)
    if out.id.is_none() {
        if let Some(id) = val.get("id").and_then(Value::as_str) {
            out.id = Some(id.to_string());
        }
    }
    if out.model.is_none() {
        if let Some(model) = val.get("model").and_then(Value::as_str) {
            out.model = Some(model.to_string());
        }
    }

    // Usage (OpenAI final chunk or Anthropic message_delta)
    if let Some(usage) = val.get("usage") {
        if !usage.is_null() {
            out.usage = Some(usage.clone());
        }
    }

    // OpenAI Chat Completions format: choices[*].delta
    if let Some(choices) = val.get("choices").and_then(Value::as_array) {
        for choice in choices {
            if let Some(delta) = choice.get("delta") {
                if let Some(c) = delta.get("content").and_then(Value::as_str) {
                    out.content.push_str(c);
                }
                if let Some(r) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                {
                    out.reasoning_content.push_str(r);
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0);
                        let entry = tool_calls.entry(idx).or_insert_with(|| ReassembledToolCall {
                            index: idx,
                            ..Default::default()
                        });
                        if let Some(id) = tc.get("id").and_then(Value::as_str) {
                            entry.id = Some(id.to_string());
                        }
                        if let Some(t) = tc.get("type").and_then(Value::as_str) {
                            entry.call_type = Some(t.to_string());
                        }
                        if let Some(func) = tc.get("function") {
                            if let Some(name) = func.get("name").and_then(Value::as_str) {
                                entry.name = Some(name.to_string());
                            }
                            if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                                entry.arguments.push_str(args);
                            }
                        }
                    }
                }
            }
            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                out.finish_reason = Some(fr.to_string());
            }
        }
    }

    // Anthropic Messages streaming format
    if let Some(ev_type) = val.get("type").and_then(Value::as_str) {
        match ev_type {
            "message_start" => {
                if let Some(msg) = val.get("message") {
                    if out.id.is_none() {
                        out.id = msg.get("id").and_then(Value::as_str).map(String::from);
                    }
                    if out.model.is_none() {
                        out.model = msg.get("model").and_then(Value::as_str).map(String::from);
                    }
                    if let Some(u) = msg.get("usage") {
                        if !u.is_null() {
                            out.usage = Some(u.clone());
                        }
                    }
                }
            }
            "content_block_delta" => {
                if let Some(delta) = val.get("delta") {
                    if let Some(t) = delta.get("text").and_then(Value::as_str) {
                        out.content.push_str(t);
                    }
                    if let Some(th) = delta.get("thinking").and_then(Value::as_str) {
                        out.reasoning_content.push_str(th);
                    }
                }
            }
            "message_delta" => {
                if let Some(delta) = val.get("delta") {
                    if let Some(sr) = delta.get("stop_reason").and_then(Value::as_str) {
                        out.finish_reason = Some(sr.to_string());
                    }
                }
            }
            "message_stop" => {
                out.sse_done = true;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = concat!(
        "data: {\"id\":\"id-1\",\"model\":\"m1\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"step1 \",\"content\":\"Hel\"}}]}\n\n",
        "data: {\"id\":\"id-1\",\"model\":\"m1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo 🌍\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"p\\\":\"}}]},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"id-1\",\"model\":\"m1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"a\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":7,\"total_tokens\":12}}\n\n",
        "data: [DONE]\n\n",
        ": comment\n",
        "data: multi1\n",
        "data: multi2\n\n",
        "data: one\r\n\r\n"
    );

    fn split_chunks(bytes: &[u8], size: usize) -> Vec<Bytes> {
        bytes.chunks(size).map(Bytes::copy_from_slice).collect()
    }

    #[test]
    fn sse_fast_path_matches_multi_chunk_bit_exact() {
        let raw = SAMPLE.as_bytes();
        // include CRLF multi-line data event too (already in sample)
        let single = reassemble_sse_chunks(&[Bytes::copy_from_slice(raw)]);
        for size in 1..=13 {
            let multi = reassemble_sse_chunks(&split_chunks(raw, size));
            assert_eq!(single, multi, "split size {} mismatch", size);
        }
        // also explicit split at mid-UTF-8 boundary
        let mid = raw.len() / 2;
        let two = reassemble_sse_chunks(&[Bytes::copy_from_slice(&raw[..mid]), Bytes::copy_from_slice(&raw[mid..])]);
        assert_eq!(single, two);
        // empty input
        assert_eq!(reassemble_sse_chunks(&[]), ReassembledSse::default());
        assert_eq!(reassemble_sse_chunks(&[Bytes::new()]), ReassembledSse::default());
    }

    #[test]
    fn swar_find_nl_matches_naive() {
        let s = b"no newline at all";
        assert_eq!(swar_find_nl(s, 0), usize::MAX);
        let s = b"a\nb\nc\nd";
        for i in 0..s.len() {
            let naive = s[i..].iter().position(|&b| b == b'\n').map(|p| i + p).unwrap_or(usize::MAX);
            assert_eq!(swar_find_nl(s, i), naive, "start {}", i);
        }
    }
}
