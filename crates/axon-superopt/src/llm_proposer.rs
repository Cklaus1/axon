use crate::synth::Candidate;
use crate::ticket::{ExperimentTicket, SourceLang};
use crate::verify::Counterexample;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;
use thiserror::Error;

pub const DEFAULT_LOOPGATE_TEE_URL: &str = "http://127.0.0.1:18308/v1/chat/completions";
pub const DEFAULT_FUSEN_ROUTER_URL: &str = "http://127.0.0.1:18496/v1/chat/completions";
pub const DEFAULT_MODEL: &str = "Qwen3.8-Flash-Next";

#[derive(Debug, Error)]
pub enum LlmProposerError {
    #[error("invalid endpoint URL '{0}'")]
    InvalidUrl(String),
    #[error("HTTP transport error connecting to {endpoint}: {source}")]
    Transport {
        endpoint: String,
        source: std::io::Error,
    },
    #[error("HTTP error status {status} from {endpoint}: {body}")]
    HttpStatus {
        endpoint: String,
        status: u16,
        body: String,
    },
    #[error("failed to parse LLM JSON response: {0}")]
    Json(#[from] serde_json::Error),
    #[error("LLM response did not contain a valid compilable code block")]
    NoCodeExtracted,
}

#[derive(Debug, Clone)]
pub struct LlmProposerConfig {
    /// Primary OpenAI-compatible chat completions URL (`axon-loopgate-tee` on 18308).
    pub endpoint: String,
    /// Optional fallback URL (`axon-fusen-router` on 18496).
    pub fallback_endpoint: Option<String>,
    pub model: String,
    pub timeout: Duration,
    pub max_tokens: u32,
    pub temperature: f32,
}

impl Default for LlmProposerConfig {
    fn default() -> Self {
        Self {
            endpoint: DEFAULT_LOOPGATE_TEE_URL.to_string(),
            fallback_endpoint: Some(DEFAULT_FUSEN_ROUTER_URL.to_string()),
            model: DEFAULT_MODEL.to_string(),
            timeout: Duration::from_secs(30),
            max_tokens: 2048,
            temperature: 0.2,
        }
    }
}

/// Previous failed attempt context supplied when escalating from Gear 2 -> Gear 3.
#[derive(Debug, Clone)]
pub struct FailureFeedback {
    pub failed_candidate_source: String,
    pub reason: String,
    pub counterexample: Option<Counterexample>,
}

/// Optional live HTTP client for proposing algorithmic/SIMD rewrites via `axon-loopgate-tee`
/// (18308 -> `Qwen3.8-Flash-Next`) or `axon-fusen-router` (18496).
///
/// Sends `X-Cere-Loop-Gear: 2` on attempt 1 and escalates to `X-Cere-Loop-Gear: 3` on retry
/// when equivalence verification fails, passing the minimal counterexample in the prompt.
#[derive(Debug, Clone)]
pub struct LlmProposer {
    config: LlmProposerConfig,
}

/// Map a superoptimizer compiler/verifier/runtime failure message to the CERE
/// diagnostic steering code sent via `X-Cere-Diag-Code` on retries:
/// - `0`: initial attempt / no diagnostic error
/// - `1`: syntax / parse error
/// - `2`: type / signature mismatch
/// - `7`: fuzz / oracle / equivalence assertion mismatch
/// - `14`: timeout / infinite loop
pub fn classify_superopt_diag(err_msg: &str) -> u8 {
    let lower = err_msg.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return 0;
    }

    // 14: timeout / infinite loop
    if lower.contains("timeout")
        || lower.contains("timed out")
        || lower.contains("infinite loop")
        || lower.contains("deadline")
        || lower.contains("watchdog")
        || lower.contains("sigxcpu")
        || lower.contains("hung")
    {
        return 14;
    }

    // 7: fuzz / oracle / equivalence assertion mismatch
    if lower.contains("equivalence")
        || lower.contains("wrong_acc")
        || lower.contains("counterexample")
        || lower.contains("fuzz")
        || lower.contains("oracle")
        || lower.contains("assertion")
        || lower.contains("actual=")
        || lower.contains("ulp")
        || lower.contains("output mismatch")
        || lower.contains("result mismatch")
        || lower.contains("value mismatch")
    {
        return 7;
    }

    // 2: type / signature / symbol / ABI mismatch
    if lower.contains("type mismatch")
        || lower.contains("signature mismatch")
        || lower.contains("conflicting types")
        || lower.contains("incompatible")
        || lower.contains("cannot convert")
        || lower.contains("conversion")
        || lower.contains("undeclared")
        || lower.contains("too many arguments")
        || lower.contains("too few arguments")
        || lower.contains("missing symbol")
        || lower.contains("unresolved symbol")
        || lower.contains("wrong type")
        || lower.contains("invalid operands")
        || lower.contains("type error")
        || lower.contains("signature")
        || lower.contains("abi")
        || lower.contains("type")
    {
        return 2;
    }

    // 1: syntax / parse error
    if lower.contains("syntax")
        || lower.contains("parse")
        || lower.contains("expected ';'")
        || lower.contains("expected ')'")
        || lower.contains("expected '}'")
        || lower.contains("expected expression")
        || lower.contains("expected identifier")
        || lower.contains("unexpected token")
        || lower.contains("unterminated")
        || lower.contains("stray")
        || lower.contains("invalid preprocessing")
        || lower.contains("compilation failed")
        || lower.contains("clang")
    {
        return 1;
    }

    0
}

impl LlmProposer {
    pub fn new(config: LlmProposerConfig) -> Self {
        Self { config }
    }

    /// Compute the Cere Loop Gear header for a given 1-based attempt number:
    /// Attempt 1 -> Gear 2; Attempt >= 2 (retry after failure) -> Gear 3.
    pub fn gear_for_attempt(attempt: usize) -> u8 {
        if attempt <= 1 {
            2
        } else {
            3
        }
    }

    /// Compute `X-Cere-Diag-Code` for a given 1-based attempt and optional failure feedback:
    /// Attempt 1 -> `0`; Attempt >= 2 -> `classify_superopt_diag(&fb.reason)` (or `7` if a counterexample exists).
    pub fn diag_code_for_attempt(attempt: usize, feedback: Option<&FailureFeedback>) -> u8 {
        if attempt <= 1 {
            return 0;
        }
        match feedback {
            Some(fb) => {
                let code = classify_superopt_diag(&fb.reason);
                if code == 0 && fb.counterexample.is_some() {
                    7
                } else {
                    code
                }
            }
            None => 0,
        }
    }

    /// Propose a candidate rewrite for `ticket` on `attempt` (1 = Gear 2, >=2 = Gear 3).
    pub fn propose(
        &self,
        ticket: &ExperimentTicket,
        attempt: usize,
        feedback: Option<&FailureFeedback>,
    ) -> Result<Candidate, LlmProposerError> {
        let gear = Self::gear_for_attempt(attempt);
        let diag_code = Self::diag_code_for_attempt(attempt, feedback);
        let prompt = build_superopt_prompt(ticket, gear, feedback);
        let req_body = ChatCompletionRequest {
            model: self.config.model.clone(),
            temperature: self.config.temperature,
            max_tokens: self.config.max_tokens,
            messages: vec![
                ChatMessage {
                    role: "system".to_string(),
                    content: "You are an expert C and LLVM compiler superoptimizer. Return ONLY one fenced code block containing a semantically equivalent, strictly faster implementation with the exact same C signature and symbol name. Avoid undefined behavior.".to_string(),
                },
                ChatMessage {
                    role: "user".to_string(),
                    content: prompt,
                },
            ],
        };
        let payload = serde_json::to_string(&req_body)?;

        let primary_res =
            self.post_chat_completion(&self.config.endpoint, gear, diag_code, &payload);
        let response_text = match primary_res {
            Ok(txt) => txt,
            Err(primary_err) => {
                if let Some(ref fallback) = self.config.fallback_endpoint {
                    self.post_chat_completion(fallback, gear, diag_code, &payload)
                        .map_err(|_| primary_err)?
                } else {
                    return Err(primary_err);
                }
            }
        };

        let parsed: ChatCompletionResponse = serde_json::from_str(&response_text)?;
        let content = parsed
            .choices
            .first()
            .map(|c| c.message.content.as_str())
            .ok_or(LlmProposerError::NoCodeExtracted)?;

        let code = extract_code_block(content, ticket.source_lang)
            .ok_or(LlmProposerError::NoCodeExtracted)?;

        Ok(Candidate::new(
            format!("LlmProposer(gear={gear},attempt={attempt})"),
            code,
            ticket.source_lang,
            format!(
                "Proposed via {} with X-Cere-Loop-Gear: {gear}, X-Cere-Diag-Code: {diag_code}",
                self.config.model
            ),
        ))
    }

    fn post_chat_completion(
        &self,
        url: &str,
        gear: u8,
        diag_code: u8,
        json_payload: &str,
    ) -> Result<String, LlmProposerError> {
        let (host_port, path) = parse_http_url(url)?;
        let mut stream = TcpStream::connect(&host_port).map_err(|source| {
            LlmProposerError::Transport {
                endpoint: url.to_string(),
                source,
            }
        })?;
        let _ = stream.set_read_timeout(Some(self.config.timeout));
        let _ = stream.set_write_timeout(Some(self.config.timeout));

        let request = format!(
            "POST {path} HTTP/1.1\r\n\
             Host: {host_port}\r\n\
             Content-Type: application/json\r\n\
             X-Cere-Loop-Gear: {gear}\r\n\
             X-Cere-Diag-Code: {diag_code}\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\
             \r\n\
             {json_payload}",
            json_payload.len()
        );

        stream
            .write_all(request.as_bytes())
            .map_err(|source| LlmProposerError::Transport {
                endpoint: url.to_string(),
                source,
            })?;
        stream.flush().map_err(|source| LlmProposerError::Transport {
            endpoint: url.to_string(),
            source,
        })?;

        let mut raw_response = Vec::new();
        stream
            .read_to_end(&mut raw_response)
            .map_err(|source| LlmProposerError::Transport {
                endpoint: url.to_string(),
                source,
            })?;

        let resp_str = String::from_utf8_lossy(&raw_response);
        let (headers_part, body_part) = resp_str
            .split_once("\r\n\r\n")
            .ok_or_else(|| LlmProposerError::HttpStatus {
                endpoint: url.to_string(),
                status: 0,
                body: "malformed HTTP response".to_string(),
            })?;

        let status = headers_part
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse::<u16>().ok())
            .unwrap_or(0);

        let is_chunked = headers_part.lines().any(|l| {
            let lower = l.to_ascii_lowercase();
            lower.starts_with("transfer-encoding:") && lower.contains("chunked")
        });
        let decoded_body = if is_chunked {
            decode_chunked_body(body_part)
        } else {
            body_part.to_string()
        };

        if !(200..300).contains(&status) {
            return Err(LlmProposerError::HttpStatus {
                endpoint: url.to_string(),
                status,
                body: decoded_body,
            });
        }

        Ok(decoded_body)
    }
}

fn build_superopt_prompt(
    ticket: &ExperimentTicket,
    gear: u8,
    feedback: Option<&FailureFeedback>,
) -> String {
    let lang = match ticket.source_lang {
        SourceLang::C => "C",
        SourceLang::LlvmIr => "LLVM IR",
        SourceLang::Rust => "Rust",
    };
    let mut prompt = format!(
        "Superoptimize the following {lang} function for `{goal}` (target speedup >= {min_sp:.2}x over clang -O3).\n\
         Function name: `{fn_name}`\n\
         C signature: `{sig}`\n\
         Reasoning gear: {gear}\n\n\
         Original source:\n```{ext}\n{src}\n```\n\n\
         Requirements:\n\
         - Exact same symbol name `{fn_name}` and C ABI signature.\n\
         - Zero-tolerance equivalence (WrongAcc == 0) on all boundary and fuzz inputs.\n\
         - Consider branchless bitwise selection, 4-way/8-way independent accumulator unrolling, __restrict__ + SIMD pragmas, or exact __int128 closed forms.\n",
        goal = ticket.goal,
        min_sp = ticket.min_speedup,
        fn_name = ticket.fn_name,
        sig = ticket.c_signature,
        ext = ticket.source_lang.file_extension(),
        src = ticket.source_code,
    );

    if let Some(fb) = feedback {
        prompt.push_str("\nPREVIOUS ATTEMPT FAILED VERIFICATION (Gear-3 escalation):\n");
        prompt.push_str(&format!("Failure reason: {}\n", fb.reason));
        if let Some(ref cx) = fb.counterexample {
            prompt.push_str(&format!(
                "Minimal Counterexample ({} #{}):\n  Input: {}\n  Expected: {}\n  Actual: {}\n",
                cx.case_name, cx.case_index, cx.input_summary, cx.expected_output, cx.actual_output
            ));
        }
        prompt.push_str(&format!(
            "Failed candidate:\n```{ext}\n{cand}\n```\nFix the bug completely and return ONLY the corrected code block.\n",
            ext = ticket.source_lang.file_extension(),
            cand = fb.failed_candidate_source
        ));
    }

    prompt
}

fn parse_http_url(url: &str) -> Result<(String, String), LlmProposerError> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| LlmProposerError::InvalidUrl(url.to_string()))?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if host_port.is_empty() {
        return Err(LlmProposerError::InvalidUrl(url.to_string()));
    }
    let addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };
    Ok((addr, path.to_string()))
}

fn decode_chunked_body(raw: &str) -> String {
    let mut out = String::new();
    let mut rest = raw;
    while let Some((size_hex, after_size)) = rest.split_once("\r\n") {
        let size_clean = size_hex.split(';').next().unwrap_or("").trim();
        let Ok(len) = usize::from_str_radix(size_clean, 16) else {
            break;
        };
        if len == 0 {
            break;
        }
        if after_size.len() < len {
            out.push_str(after_size);
            break;
        }
        out.push_str(&after_size[..len]);
        rest = after_size[len..].strip_prefix("\r\n").unwrap_or(&after_size[len..]);
    }
    out
}

/// Extract the first fenced code block (` ```c ... ``` ` or ` ``` ... ``` `) from an LLM reply.
pub fn extract_code_block(content: &str, _lang: SourceLang) -> Option<String> {
    let start_fence = content.find("```")?;
    let after_fence = &content[start_fence + 3..];
    let newline = after_fence.find('\n')?;
    let body = &after_fence[newline + 1..];
    let end_fence = body.find("```")?;
    let code = body[..end_fence].trim();
    if code.is_empty() {
        None
    } else {
        Some(code.to_string())
    }
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest {
    model: String,
    temperature: f32,
    max_tokens: u32,
    messages: Vec<ChatMessage>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}
