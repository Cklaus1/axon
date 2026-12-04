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
        if ct.to_ascii_lowercase().contains("text/event-stream") {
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

/// Reassembles SSE `Bytes` chunks into a single structured summary.
/// Executed strictly asynchronously on the background tap worker — NEVER on the hot path.
pub fn reassemble_sse_chunks(chunks: &[Bytes]) -> ReassembledSse {
    let mut out = ReassembledSse::default();
    let mut tool_calls_map: BTreeMap<u64, ReassembledToolCall> = BTreeMap::new();

    // Concatenate into a single buffer on the background worker so multi-byte UTF-8
    // sequences or JSON lines split across arbitrary TCP chunk boundaries parse losslessly.
    let total_len: usize = chunks.iter().map(|c| c.len()).sum();
    let mut buf = Vec::with_capacity(total_len);
    for c in chunks {
        buf.extend_from_slice(c);
    }

    let text = String::from_utf8_lossy(&buf);
    let mut event_data_lines: Vec<&str> = Vec::new();

    for raw_line in text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() {
            if !event_data_lines.is_empty() {
                let payload = event_data_lines.join("\n");
                event_data_lines.clear();
                process_sse_data(&payload, &mut out, &mut tool_calls_map);
            }
            continue;
        }
        if line.starts_with(':') {
            // SSE comment / keep-alive ping
            continue;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            let trimmed = rest.strip_prefix(' ').unwrap_or(rest);
            event_data_lines.push(trimmed);
        }
    }

    // Flush trailing event if stream ended without final blank line
    if !event_data_lines.is_empty() {
        let payload = event_data_lines.join("\n");
        process_sse_data(&payload, &mut out, &mut tool_calls_map);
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
