//! Wave D1 — `axon-sh`: POSIX-Compatible + World-Undo + AI-Assist Shell.
//!
//! Works 100% offline for standard POSIX pipelines, `cd`, `export`, `unset`, `alias`,
//! and `history`, while adding native Axon OS primitives:
//! - `@try [--commit] <cmd>`: runs in an isolated speculative copy/World, computes
//!   exact file/Merkle diff, and rolls back by default (or commits with `undo` support).
//! - `@kvm <cmd>`: executes untrusted commands via `axond` `world.ephemeral_run`
//!   (`isolation: "microvm"`) and tags output `TaintClass::UntrustedExternal`.
//! - `? <natural language>`: consults `axond` `route.decide` (when connected) + offline
//!   synthesizer, returning a previewed `AiCommandProposal` (`executed: false` — never blind-execs).
//! - `record_ai_override()`: scrubs secrets/tokens/PEM keys before logging local DPO JSONL.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::axond::{rpc_call, RpcRequest, RpcResponse, AXOND_RPC_SCHEMA};
use crate::promote::TaintClass;

pub const SHELL_DPO_SCHEMA: &str = "axon.os.shell_dpo/1";
static TRY_SEQ: AtomicU64 = AtomicU64::new(1);
static RPC_SEQ: AtomicU64 = AtomicU64::new(1);

fn sha256_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    let mut out = String::with_capacity(d.len() * 2);
    for b in d {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Scrub bearer tokens, API keys, passwords, and PEM private keys before any
/// local DPO / telemetry persistence (fail-closed against credential leakage).
pub fn scrub_secrets(input: &str) -> String {
    let mut s = input.to_string();

    // 1. Strip PEM private key blocks.
    while let Some(start) = s.find("-----BEGIN ") {
        if let Some(hdr_end) = s[start..].find("PRIVATE KEY-----") {
            let after_hdr = start + hdr_end + "PRIVATE KEY-----".len();
            if let Some(end_rel) = s[after_hdr..].find("-----END ") {
                let end_block_start = after_hdr + end_rel;
                let end_line = s[end_block_start..]
                    .find("-----")
                    .and_then(|_| s[end_block_start..].find("PRIVATE KEY-----"))
                    .map(|k| end_block_start + k + "PRIVATE KEY-----".len())
                    .unwrap_or(s.len());
                s.replace_range(start..end_line, "[REDACTED_PEM]");
                continue;
            } else {
                s.replace_range(start..s.len(), "[REDACTED_PEM]");
                break;
            }
        }
        break;
    }

    // 2. Token-level redaction across whitespace-delimited tokens.
    let mut out_lines = Vec::new();
    for line in s.lines() {
        let mut tokens: Vec<String> = Vec::new();
        let mut raw_iter = line.split_whitespace().peekable();
        while let Some(tok) = raw_iter.next() {
            let clean = tok.trim_matches(|c| {
                matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | ',' | ';')
            });
            if clean.eq_ignore_ascii_case("Bearer")
                || clean.eq_ignore_ascii_case("Basic")
                || clean.eq_ignore_ascii_case("Authorization:")
            {
                tokens.push(tok.to_string());
                if let Some(next_tok) = raw_iter.peek() {
                    let next_clean = next_tok.trim_matches(|c| {
                        matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | ',' | ';')
                    });
                    if next_clean.eq_ignore_ascii_case("Bearer")
                        || next_clean.eq_ignore_ascii_case("Basic")
                    {
                        tokens.push(raw_iter.next().unwrap().to_string());
                        if raw_iter.next().is_some() {
                            tokens.push("[REDACTED]".to_string());
                        }
                    } else if clean.eq_ignore_ascii_case("Bearer")
                        || clean.eq_ignore_ascii_case("Basic")
                    {
                        let _ = raw_iter.next();
                        tokens.push("[REDACTED]".to_string());
                    }
                }
                continue;
            }

            // Key=value sensitive assignments
            if let Some((k, _v)) = clean.split_once('=') {
                let kl = k.to_ascii_lowercase();
                if kl.contains("pass")
                    || kl.contains("token")
                    || kl.contains("secret")
                    || kl.contains("api_key")
                    || kl.contains("apikey")
                    || kl.contains("auth")
                {
                    tokens.push(format!("{k}=[REDACTED]"));
                    continue;
                }
            }

            // Known secret prefixes
            if clean.starts_with("sk-")
                || clean.starts_with("ghp_")
                || clean.starts_with("gho_")
                || clean.starts_with("github_pat_")
                || clean.starts_with("AKIA")
                || clean.starts_with("xoxb-")
                || clean.starts_with("xoxp-")
                || (clean.len() >= 48 && clean.bytes().all(|b| b.is_ascii_hexdigit()))
            {
                tokens.push("[REDACTED]".to_string());
            } else {
                tokens.push(tok.to_string());
            }
        }
        out_lines.push(tokens.join(" "));
    }
    out_lines.join("\n")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldDiffPreview {
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub deleted: Vec<String>,
    pub before_merkle: String,
    pub after_merkle: String,
    pub committed: bool,
    pub rolled_back: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiCommandProposal {
    pub prompt: String,
    pub suggested_cmd: String,
    pub explanation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route_decision_id: Option<String>,
    pub executed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShellOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub taint: TaintClass,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_diff: Option<WorldDiffPreview>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ai_proposal: Option<AiCommandProposal>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone)]
struct UndoSnapshot {
    cwd: PathBuf,
    files: BTreeMap<String, Vec<u8>>,
    merkle: String,
    command: String,
}

pub struct ShellState {
    pub cwd: PathBuf,
    pub env: BTreeMap<String, String>,
    pub aliases: BTreeMap<String, String>,
    pub history: Vec<String>,
    pub socket_path: Option<PathBuf>,
    pub dpo_log_path: Option<PathBuf>,
    pub json_mode: bool,
    pub last_exit_code: i32,
    undo_stack: Vec<UndoSnapshot>,
}

impl ShellState {
    pub fn new(cwd: PathBuf) -> Self {
        Self {
            cwd,
            env: BTreeMap::new(),
            aliases: BTreeMap::new(),
            history: Vec::new(),
            socket_path: None,
            dpo_log_path: None,
            json_mode: false,
            last_exit_code: 0,
            undo_stack: Vec::new(),
        }
    }

    fn call_axond(&self, method: &str, params: serde_json::Value) -> Result<RpcResponse, String> {
        let Some(ref sock) = self.socket_path else {
            return Err("axond socket not configured (pass --socket <PATH>)".into());
        };
        let mut stream = UnixStream::connect(sock)
            .map_err(|e| format!("connect axond `{}`: {e}", sock.display()))?;
        let id = RPC_SEQ.fetch_add(1, Ordering::Relaxed);
        let req = RpcRequest {
            schema: AXOND_RPC_SCHEMA.to_string(),
            id,
            method: method.to_string(),
            params,
        };
        rpc_call(&mut stream, &req).map_err(|e| format!("axond rpc `{method}`: {e}"))
    }

    /// Append a secret-scrubbed local DPO preference entry when a human edits/overrides
    /// an AI `?` command proposal.
    pub fn record_ai_override(
        &self,
        prompt: &str,
        rejected_cmd: &str,
        chosen_cmd: &str,
    ) -> Result<PathBuf, String> {
        let path = self
            .dpo_log_path
            .clone()
            .unwrap_or_else(|| self.cwd.join(".axon_sh_dpo.jsonl"));
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir dpo parent: {e}"))?;
        }
        let rec = serde_json::json!({
            "schema": SHELL_DPO_SCHEMA,
            "prompt": scrub_secrets(prompt),
            "rejected_cmd": scrub_secrets(rejected_cmd),
            "chosen_cmd": scrub_secrets(chosen_cmd),
        });
        let mut f = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| format!("open dpo log `{}`: {e}", path.display()))?;
        writeln!(f, "{}", rec).map_err(|e| format!("write dpo log: {e}"))?;
        Ok(path)
    }

    pub fn eval_line(&mut self, raw: &str) -> ShellOutput {
        let t0 = Instant::now();
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            return ShellOutput {
                exit_code: 0,
                stdout: String::new(),
                stderr: String::new(),
                taint: TaintClass::Clean,
                world_diff: None,
                ai_proposal: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }
        self.history.push(line.to_string());

        // Expand leading alias if single-word match.
        let expanded = {
            let mut parts = line.splitn(2, char::is_whitespace);
            let first = parts.next().unwrap_or("");
            let rest = parts.next().unwrap_or("");
            if let Some(val) = self.aliases.get(first) {
                if rest.is_empty() {
                    val.clone()
                } else {
                    format!("{val} {rest}")
                }
            } else {
                line.to_string()
            }
        };

        let out = if let Some(rest) = expanded.strip_prefix("@try") {
            self.eval_try(rest.trim(), t0)
        } else if let Some(rest) = expanded.strip_prefix("@kvm") {
            self.eval_kvm(rest.trim(), t0)
        } else if let Some(rest) = expanded.strip_prefix("@ax") {
            self.eval_ax(rest.trim(), t0)
        } else if let Some(rest) = expanded.strip_prefix("@gpu") {
            self.eval_gpu(rest.trim(), t0)
        } else if let Some(rest) = expanded.strip_prefix('?') {
            self.eval_ai_assist(rest.trim(), t0)
        } else {
            self.eval_builtin_or_posix(&expanded, t0)
        };
        self.last_exit_code = out.exit_code;
        out
    }

    fn eval_try(&mut self, rest: &str, t0: Instant) -> ShellOutput {
        let (commit, cmd_str) = if let Some(c) = rest.strip_prefix("--commit") {
            (true, c.trim())
        } else {
            (false, rest)
        };
        if cmd_str.is_empty() {
            return err_out(2, "usage: @try [--commit] <command>", t0);
        }

        // Snapshot current directory state (bounded to regular files <= 4 MiB total).
        let before_files = match snapshot_dir_files(&self.cwd) {
            Ok(m) => m,
            Err(e) => return err_out(1, &format!("@try snapshot failed: {e}"), t0),
        };
        let before_merkle = merkle_of_map(&before_files);

        // Optional axond speculative world audit trail when connected.
        let mut axond_world_id: Option<String> = None;
        if self.socket_path.is_some() {
            if let Ok(resp) = self.call_axond(
                "world.fork",
                serde_json::json!({ "base_gen": 0, "label": "axon_sh_try" }),
            ) {
                if resp.ok {
                    axond_world_id = resp
                        .result
                        .as_ref()
                        .and_then(|v| v.get("world_id"))
                        .and_then(|v| v.as_str())
                        .map(String::from);
                }
            }
        }

        let seq = TRY_SEQ.fetch_add(1, Ordering::Relaxed);
        let stage = std::env::temp_dir().join(format!("axon_sh_try_{}_{}", std::process::id(), seq));
        let _ = fs::remove_dir_all(&stage);
        if let Err(e) = materialize_map(&stage, &before_files) {
            self.cleanup_axond_world(axond_world_id.as_deref());
            return err_out(1, &format!("@try materialize failed: {e}"), t0);
        }

        let exec = run_posix_in(&stage, &self.env, cmd_str);
        let after_files = snapshot_dir_files(&stage).unwrap_or_default();
        let after_merkle = merkle_of_map(&after_files);
        let (added, modified, deleted) = diff_maps(&before_files, &after_files);

        let mut committed = false;
        let mut rolled_back = true;
        if commit && exec.0 == 0 {
            self.undo_stack.push(UndoSnapshot {
                cwd: self.cwd.clone(),
                files: before_files.clone(),
                merkle: before_merkle.clone(),
                command: cmd_str.to_string(),
            });
            if apply_map_diff(&self.cwd, &before_files, &after_files).is_ok() {
                committed = true;
                rolled_back = false;
            }
        }

        let _ = fs::remove_dir_all(&stage);
        self.cleanup_axond_world(axond_world_id.as_deref());

        let diff = WorldDiffPreview {
            added,
            modified,
            deleted,
            before_merkle,
            after_merkle,
            committed,
            rolled_back,
            world_id: axond_world_id,
        };
        ShellOutput {
            exit_code: exec.0,
            stdout: exec.1,
            stderr: exec.2,
            taint: TaintClass::Clean,
            world_diff: Some(diff),
            ai_proposal: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }

    fn cleanup_axond_world(&self, wid: Option<&str>) {
        if let Some(id) = wid {
            let _ = self.call_axond("world.destroy", serde_json::json!({ "world_id": id }));
        }
    }

    fn eval_kvm(&self, cmd_str: &str, t0: Instant) -> ShellOutput {
        if cmd_str.is_empty() {
            return err_out(2, "usage: @kvm [--print-i64] <command|file.ax> [args...]", t0);
        }
        // Wave E3: If first argument is a readable `.ax` file, compile it via `axon.compile_native`
        // (zero-glibc static ELF64, SHA-256 cached) and execute directly inside Firecracker KVM!
        let tokens: Vec<&str> = cmd_str.split_whitespace().collect();
        let (print_i64, first_idx) = if tokens.first() == Some(&"--print-i64") {
            (true, 1usize)
        } else {
            (false, 0usize)
        };
        let (program, args): (String, Vec<String>) = if let Some(tok) = tokens.get(first_idx) {
            let candidate = {
                let p = PathBuf::from(tok);
                if p.is_absolute() { p } else { self.cwd.join(p) }
            };
            if tok.ends_with(".ax") && candidate.is_file() {
                match self.call_axond(
                    "axon.compile_native",
                    serde_json::json!({
                        "path": candidate.to_string_lossy(),
                        "print_i64": print_i64,
                    }),
                ) {
                    Ok(resp) if resp.ok => {
                        let Some(bp) = resp
                            .result
                            .as_ref()
                            .and_then(|v| v.get("binary_path"))
                            .and_then(|v| v.as_str())
                        else {
                            return ShellOutput {
                                exit_code: 1,
                                stdout: String::new(),
                                stderr: "@kvm .ax: axond returned no binary_path".into(),
                                taint: TaintClass::UntrustedExternal,
                                world_diff: None,
                                ai_proposal: None,
                                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                            };
                        };
                        let rest_args: Vec<String> = tokens[first_idx + 1..]
                            .iter()
                            .map(|s| (*s).to_string())
                            .collect();
                        (bp.to_string(), rest_args)
                    }
                    Ok(resp) => {
                        return ShellOutput {
                            exit_code: 1,
                            stdout: String::new(),
                            stderr: resp.error.unwrap_or_else(|| "@kvm .ax compile failed".into()),
                            taint: TaintClass::UntrustedExternal,
                            world_diff: None,
                            ai_proposal: None,
                            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        };
                    }
                    Err(e) => {
                        return ShellOutput {
                            exit_code: 1,
                            stdout: String::new(),
                            stderr: e,
                            taint: TaintClass::UntrustedExternal,
                            world_diff: None,
                            ai_proposal: None,
                            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        };
                    }
                }
            } else {
                ("/bin/sh".to_string(), vec!["-c".to_string(), cmd_str.to_string()])
            }
        } else {
            ("/bin/sh".to_string(), vec!["-c".to_string(), cmd_str.to_string()])
        };

        match self.call_axond(
            "world.ephemeral_run",
            serde_json::json!({
                "base_gen": 0,
                "isolation": "microvm",
                "program": program,
                "args": args,
            }),
        ) {
            Ok(resp) if resp.ok => {
                let res = resp.result.unwrap_or_default();
                let code = res.get("exit_code").and_then(|v| v.as_i64()).unwrap_or(1) as i32;
                let stdout = res
                    .get("stdout")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let stderr = res
                    .get("stderr")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                ShellOutput {
                    exit_code: code,
                    stdout,
                    stderr,
                    // Untrusted KVM execution output is ALWAYS taint-tagged!
                    taint: TaintClass::UntrustedExternal,
                    world_diff: None,
                    ai_proposal: None,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                }
            }
            Ok(resp) => ShellOutput {
                exit_code: 1,
                stdout: String::new(),
                stderr: resp.error.unwrap_or_else(|| "axond @kvm error".into()),
                taint: TaintClass::UntrustedExternal,
                world_diff: None,
                ai_proposal: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
            Err(e) => ShellOutput {
                exit_code: 1,
                stdout: String::new(),
                stderr: e,
                taint: TaintClass::UntrustedExternal,
                world_diff: None,
                ai_proposal: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
        }
    }

    fn eval_ax(&self, rest: &str, t0: Instant) -> ShellOutput {
        let tokens: Vec<&str> = rest.split_whitespace().collect();
        if tokens.is_empty() {
            return err_out(2, "usage: @ax [--print-i64] <file.ax> [args...]", t0);
        }
        let mut idx = 0usize;
        let mut print_i64 = false;
        if tokens[idx] == "--print-i64" {
            print_i64 = true;
            idx += 1;
        }
        if idx >= tokens.len() {
            return err_out(2, "usage: @ax [--print-i64] <file.ax> [args...]", t0);
        }
        let raw_file = PathBuf::from(tokens[idx]);
        let abs_file = if raw_file.is_absolute() {
            raw_file
        } else {
            self.cwd.join(raw_file)
        };
        if !abs_file.is_file() {
            return err_out(
                1,
                &format!("@ax: file not found `{}`", abs_file.display()),
                t0,
            );
        }
        let prog_args: Vec<&str> = tokens[idx + 1..].to_vec();

        // Fast path: ask `axond` `axon.compile_native` (sub-ms SHA-256 CompileArtifactCache).
        let bin_path: PathBuf = if self.socket_path.is_some() {
            match self.call_axond(
                "axon.compile_native",
                serde_json::json!({
                    "path": abs_file.to_string_lossy(),
                    "print_i64": print_i64,
                }),
            ) {
                Ok(resp) if resp.ok => {
                    match resp
                        .result
                        .as_ref()
                        .and_then(|v| v.get("binary_path"))
                        .and_then(|v| v.as_str())
                    {
                        Some(p) => PathBuf::from(p),
                        None => return err_out(1, "@ax: axond returned no binary_path", t0),
                    }
                }
                Ok(resp) => {
                    return err_out(
                        1,
                        &resp.error.unwrap_or_else(|| "@ax compile error".into()),
                        t0,
                    )
                }
                Err(e) => return err_out(1, &format!("@ax rpc error: {e}"), t0),
            }
        } else {
            // Standalone offline fallback: local SHA-256 content-addressed cache.
            let Some(axon_bin) = crate::axond::locate_axon_bin() else {
                return err_out(1, "@ax: axon compiler binary not found", t0);
            };
            let src = match fs::read_to_string(&abs_file) {
                Ok(s) => s,
                Err(e) => return err_out(1, &format!("@ax: read failed: {e}"), t0),
            };
            let key = crate::gpu_broker::CompileArtifactCache::key_for(
                &src,
                "x86_64-linux-elf64-native",
                &format!("entry=main;print_i64={print_i64}"),
            );
            let cache_dir = std::env::temp_dir().join("axon_sh_native_cache");
            let _ = fs::create_dir_all(&cache_dir);
            let out_bin = cache_dir.join(format!("{}.elf", &key[..24]));
            if !out_bin.is_file() {
                let mut cmd = Command::new(&axon_bin);
                cmd.arg("build").arg("--native");
                if print_i64 {
                    cmd.arg("--print-i64");
                }
                cmd.arg(&abs_file).arg("-o").arg(&out_bin);
                match cmd.output() {
                    Ok(o) if o.status.success() => {}
                    Ok(o) => {
                        return err_out(
                            1,
                            &format!(
                                "@ax build failed: {}",
                                String::from_utf8_lossy(&o.stderr).trim()
                            ),
                            t0,
                        )
                    }
                    Err(e) => return err_out(1, &format!("@ax launch failed: {e}"), t0),
                }
            }
            out_bin
        };

        match Command::new(&bin_path)
            .args(&prog_args)
            .current_dir(&self.cwd)
            .output()
        {
            Ok(out) => ShellOutput {
                exit_code: out.status.code().unwrap_or(1),
                stdout: String::from_utf8_lossy(&out.stdout).to_string(),
                stderr: String::from_utf8_lossy(&out.stderr).to_string(),
                taint: TaintClass::Clean,
                world_diff: None,
                ai_proposal: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
            Err(e) => err_out(1, &format!("@ax exec failed: {e}"), t0),
        }
    }

    fn eval_gpu(&self, rest: &str, t0: Instant) -> ShellOutput {
        let tokens: Vec<&str> = rest.split_whitespace().collect();
        if tokens.is_empty() {
            return err_out(
                2,
                "usage: @gpu [--target all|x86_64|gfx1151|sm_120] <file.ax>",
                t0,
            );
        }
        let mut target = "all";
        let mut file_tok: Option<&str> = None;
        let mut idx = 0usize;
        while idx < tokens.len() {
            if tokens[idx] == "--target" {
                if idx + 1 >= tokens.len() {
                    return err_out(2, "@gpu: --target requires all|x86_64|gfx1151|sm_120", t0);
                }
                target = tokens[idx + 1];
                idx += 2;
            } else if file_tok.is_none() {
                file_tok = Some(tokens[idx]);
                idx += 1;
            } else {
                return err_out(2, &format!("@gpu: unexpected arg `{}`", tokens[idx]), t0);
            }
        }
        let Some(ft) = file_tok else {
            return err_out(
                2,
                "usage: @gpu [--target all|x86_64|gfx1151|sm_120] <file.ax>",
                t0,
            );
        };
        let abs_file = {
            let p = PathBuf::from(ft);
            if p.is_absolute() { p } else { self.cwd.join(p) }
        };
        if !abs_file.is_file() {
            return err_out(1, &format!("@gpu: file not found `{}`", abs_file.display()), t0);
        }

        if self.socket_path.is_some() {
            match self.call_axond(
                "axon.gpu_lower",
                serde_json::json!({
                    "path": abs_file.to_string_lossy(),
                    "target": target,
                }),
            ) {
                Ok(resp) if resp.ok => ShellOutput {
                    exit_code: 0,
                    stdout: serde_json::to_string_pretty(&resp.result.unwrap_or_default())
                        .unwrap_or_default(),
                    stderr: String::new(),
                    taint: TaintClass::Clean,
                    world_diff: None,
                    ai_proposal: None,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                },
                Ok(resp) => err_out(
                    1,
                    &resp.error.unwrap_or_else(|| "@gpu lower error".into()),
                    t0,
                ),
                Err(e) => err_out(1, &format!("@gpu rpc error: {e}"), t0),
            }
        } else {
            let Some(metal_bin) = crate::axond::locate_axon_metal_bin() else {
                return err_out(1, "@gpu: axon-metal binary not found", t0);
            };
            match Command::new(&metal_bin)
                .args(["gpu-lower", "--json", "--target", target])
                .arg(&abs_file)
                .output()
            {
                Ok(o) => ShellOutput {
                    exit_code: o.status.code().unwrap_or(1),
                    stdout: String::from_utf8_lossy(&o.stdout).to_string(),
                    stderr: String::from_utf8_lossy(&o.stderr).to_string(),
                    taint: TaintClass::Clean,
                    world_diff: None,
                    ai_proposal: None,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                },
                Err(e) => err_out(1, &format!("@gpu launch failed: {e}"), t0),
            }
        }
    }

    fn eval_ai_assist(&self, prompt: &str, t0: Instant) -> ShellOutput {
        if prompt.is_empty() {
            return err_out(2, "usage: ? <natural language description>", t0);
        }
        let mut route_decision_id: Option<String> = None;
        if self.socket_path.is_some() {
            if let Ok(resp) = self.call_axond(
                "route.decide",
                serde_json::json!({
                    "model_id": "axon-sh-local",
                    "model_rev": "v1",
                    "task_class": "shell_assist",
                    "policy_epoch": 1,
                    "daemon_confidence": 0.90
                }),
            ) {
                if resp.ok {
                    route_decision_id = resp
                        .result
                        .as_ref()
                        .and_then(|v| v.get("decision_id"))
                        .and_then(|v| v.as_str())
                        .map(String::from);
                }
            }
        }

        let (suggested_cmd, explanation) = synthesize_offline_command(prompt);
        let preview = format!(
            "[axon-sh ? preview — NOT executed; run manually or with `@try`]\n  cmd: {suggested_cmd}\n  why: {explanation}\n"
        );
        ShellOutput {
            exit_code: 0,
            stdout: preview,
            stderr: String::new(),
            taint: TaintClass::Clean,
            world_diff: None,
            ai_proposal: Some(AiCommandProposal {
                prompt: prompt.to_string(),
                suggested_cmd,
                explanation,
                route_decision_id,
                executed: false,
            }),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }

    fn eval_builtin_or_posix(&mut self, line: &str, t0: Instant) -> ShellOutput {
        // Only handle simple built-ins when there are no shell pipeline/redirect metacharacters.
        let has_meta = line.contains('|')
            || line.contains('>')
            || line.contains('<')
            || line.contains(';')
            || line.contains("&&")
            || line.contains("||");
        if !has_meta {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if let Some(&cmd) = parts.first() {
                match cmd {
                    "pwd" => {
                        return ok_out(format!("{}\n", self.cwd.display()), t0);
                    }
                    "cd" => {
                        let target = parts
                            .get(1)
                            .map(PathBuf::from)
                            .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
                            .unwrap_or_else(|| PathBuf::from("/"));
                        let resolved = if target.is_absolute() {
                            target
                        } else {
                            self.cwd.join(target)
                        };
                        return match fs::canonicalize(&resolved) {
                            Ok(c) if c.is_dir() => {
                                self.cwd = c;
                                ok_out(String::new(), t0)
                            }
                            Ok(_) => err_out(1, "cd: not a directory", t0),
                            Err(e) => err_out(1, &format!("cd: {e}"), t0),
                        };
                    }
                    "export" => {
                        for arg in parts.iter().skip(1) {
                            if let Some((k, v)) = arg.split_once('=') {
                                self.env.insert(k.to_string(), v.trim_matches('"').to_string());
                            }
                        }
                        return ok_out(String::new(), t0);
                    }
                    "unset" => {
                        for arg in parts.iter().skip(1) {
                            self.env.remove(*arg);
                        }
                        return ok_out(String::new(), t0);
                    }
                    "alias" => {
                        if parts.len() == 1 {
                            let mut s = String::new();
                            for (k, v) in &self.aliases {
                                s.push_str(&format!("alias {k}='{v}'\n"));
                            }
                            return ok_out(s, t0);
                        }
                        let rest = line.strip_prefix("alias").unwrap_or("").trim();
                        if let Some((k, v)) = rest.split_once('=') {
                            self.aliases.insert(
                                k.trim().to_string(),
                                v.trim().trim_matches('\'').trim_matches('"').to_string(),
                            );
                            return ok_out(String::new(), t0);
                        }
                        return err_out(2, "usage: alias name='value'", t0);
                    }
                    "history" => {
                        let mut s = String::new();
                        for (i, h) in self.history.iter().enumerate() {
                            s.push_str(&format!("{:4}  {h}\n", i + 1));
                        }
                        return ok_out(s, t0);
                    }
                    "undo" => {
                        let Some(snap) = self.undo_stack.pop() else {
                            return err_out(1, "undo: no committed @try snapshots to roll back", t0);
                        };
                        let cur = snapshot_dir_files(&snap.cwd).unwrap_or_default();
                        return match apply_map_diff(&snap.cwd, &cur, &snap.files) {
                            Ok(()) => ok_out(
                                format!(
                                    "rolled back `{}` -> merkle={}\n",
                                    snap.command, snap.merkle
                                ),
                                t0,
                            ),
                            Err(e) => err_out(1, &format!("undo failed: {e}"), t0),
                        };
                    }
                    "hw" => {
                        let sub = parts.get(1).copied().unwrap_or("plan");
                        let standalone = parts.contains(&"--standalone");
                        return match sub {
                            "probe" => {
                                let devs = crate::hw_drivers::probe_live_devices();
                                let json = serde_json::to_string_pretty(&serde_json::json!({
                                    "device_count": devs.len(),
                                    "devices": devs,
                                }))
                                .unwrap_or_default();
                                ok_out(format!("{json}\n"), t0)
                            }
                            "plan" => {
                                let plan = crate::hw_drivers::plan_live_host(standalone);
                                let json =
                                    serde_json::to_string_pretty(&plan).unwrap_or_default();
                                ok_out(format!("{json}\n"), t0)
                            }
                            other => err_out(2, &format!("hw: unknown subcommand `{other}`"), t0),
                        };
                    }
                    "world" | "hud" | "pkg" | "rsi" => {
                        let method = match (cmd, parts.get(1).copied()) {
                            ("world", Some("status") | None) => "session.status",
                            ("hud", _) => "session.status",
                            ("rsi", Some("status") | None) => "session.status",
                            ("pkg", _) => "session.status",
                            _ => "session.status",
                        };
                        if self.socket_path.is_some() {
                            return match self.call_axond(method, serde_json::json!({})) {
                                Ok(r) if r.ok => ok_out(
                                    format!(
                                        "{}\n",
                                        serde_json::to_string_pretty(&r.result).unwrap_or_default()
                                    ),
                                    t0,
                                ),
                                Ok(r) => err_out(1, &r.error.unwrap_or_default(), t0),
                                Err(e) => err_out(1, &e, t0),
                            };
                        }
                        return ok_out(
                            format!(
                                "{{\"builtin\":\"{cmd}\",\"offline\":true,\"undo_depth\":{}}}\n",
                                self.undo_stack.len()
                            ),
                            t0,
                        );
                    }
                    _ => {}
                }
            }
        }

        let (code, stdout, stderr) = run_posix_in(&self.cwd, &self.env, line);
        ShellOutput {
            exit_code: code,
            stdout,
            stderr,
            taint: TaintClass::Clean,
            world_diff: None,
            ai_proposal: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }
}

fn ok_out(stdout: String, t0: Instant) -> ShellOutput {
    ShellOutput {
        exit_code: 0,
        stdout,
        stderr: String::new(),
        taint: TaintClass::Clean,
        world_diff: None,
        ai_proposal: None,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

fn err_out(code: i32, msg: &str, t0: Instant) -> ShellOutput {
    ShellOutput {
        exit_code: code,
        stdout: String::new(),
        stderr: format!("{msg}\n"),
        taint: TaintClass::Clean,
        world_diff: None,
        ai_proposal: None,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

fn run_posix_in(cwd: &Path, env: &BTreeMap<String, String>, script: &str) -> (i32, String, String) {
    let mut cmd = Command::new("/bin/sh");
    cmd.arg("-c")
        .arg(script)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env {
        cmd.env(k, v);
    }
    match cmd.output() {
        Ok(o) => (
            o.status.code().unwrap_or(1),
            String::from_utf8_lossy(&o.stdout).into_owned(),
            String::from_utf8_lossy(&o.stderr).into_owned(),
        ),
        Err(e) => (127, String::new(), format!("exec /bin/sh failed: {e}\n")),
    }
}

fn synthesize_offline_command(prompt: &str) -> (String, String) {
    let p = prompt.to_ascii_lowercase();
    if p.contains("disk") || p.contains("space") || p.contains("storage") {
        ("df -h".into(), "Show mounted filesystem disk usage".into())
    } else if p.contains("git") && (p.contains("status") || p.contains("changed")) {
        ("git status -s".into(), "Show concise git working tree status".into())
    } else if p.contains("hardware") || p.contains("driver") || p.contains("gpu") {
        ("hw plan".into(), "Read-only Axon OS hardware & driver pack plan".into())
    } else if p.contains("find") || p.contains("search") {
        ("find . -maxdepth 3 -type f".into(), "List regular files up to depth 3".into())
    } else if p.contains("list") || p.contains("files") {
        ("ls -la".into(), "List files in the current directory".into())
    } else if p.contains("process") || p.contains("memory") || p.contains("ram") {
        ("free -h".into(), "Inspect system memory usage".into())
    } else {
        (
            "ls -la".into(),
            format!("Offline fallback suggestion for `{prompt}`"),
        )
    }
}

fn snapshot_dir_files(root: &Path) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let mut out = BTreeMap::new();
    let mut budget = 4 * 1024 * 1024usize;
    walk_snapshot(root, root, &mut out, &mut budget)?;
    Ok(out)
}

fn walk_snapshot(
    root: &Path,
    cur: &Path,
    out: &mut BTreeMap<String, Vec<u8>>,
    budget: &mut usize,
) -> Result<(), String> {
    let Ok(rd) = fs::read_dir(cur) else { return Ok(()) };
    for ent in rd.flatten() {
        let name = ent.file_name();
        if name == ".git" || name == "target" {
            continue;
        }
        let p = ent.path();
        let Ok(meta) = fs::symlink_metadata(&p) else { continue };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            walk_snapshot(root, &p, out, budget)?;
        } else if meta.is_file() {
            let sz = meta.len() as usize;
            if sz > *budget {
                continue;
            }
            *budget -= sz;
            if let Ok(rel) = p.strip_prefix(root) {
                if let Ok(bytes) = fs::read(&p) {
                    out.insert(rel.to_string_lossy().replace('\\', "/"), bytes);
                }
            }
        }
    }
    Ok(())
}

fn merkle_of_map(files: &BTreeMap<String, Vec<u8>>) -> String {
    let mut h = Sha256::new();
    for (k, v) in files {
        h.update(k.as_bytes());
        h.update([0u8]);
        h.update(sha256_hex(v).as_bytes());
        h.update(b"\n");
    }
    sha256_hex(&h.finalize())
}

fn materialize_map(dst_root: &Path, files: &BTreeMap<String, Vec<u8>>) -> Result<(), String> {
    fs::create_dir_all(dst_root).map_err(|e| e.to_string())?;
    for (rel, data) in files {
        let dst = dst_root.join(rel);
        if let Some(p) = dst.parent() {
            fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        fs::write(&dst, data).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn diff_maps(
    before: &BTreeMap<String, Vec<u8>>,
    after: &BTreeMap<String, Vec<u8>>,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let mut added = Vec::new();
    let mut modified = Vec::new();
    let mut deleted = Vec::new();
    for (k, v) in after {
        match before.get(k) {
            None => added.push(k.clone()),
            Some(old) if old != v => modified.push(k.clone()),
            Some(_) => {}
        }
    }
    for k in before.keys() {
        if !after.contains_key(k) {
            deleted.push(k.clone());
        }
    }
    (added, modified, deleted)
}

fn apply_map_diff(
    root: &Path,
    before: &BTreeMap<String, Vec<u8>>,
    after: &BTreeMap<String, Vec<u8>>,
) -> Result<(), String> {
    let keys: BTreeSet<&String> = before.keys().chain(after.keys()).collect();
    for k in keys {
        let dst = root.join(k);
        match after.get(k) {
            Some(bytes) => {
                if let Some(p) = dst.parent() {
                    fs::create_dir_all(p).map_err(|e| e.to_string())?;
                }
                fs::write(&dst, bytes).map_err(|e| e.to_string())?;
            }
            None => {
                let _ = fs::remove_file(&dst);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::axond::{bind_secure_socket, run_server_loop_concurrent, AxondState};
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    #[test]
    fn test_wave_d1_posix_pipes_try_rollback_and_ai_secret_scrub() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_d1_shell_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::write(tmp.join("important.txt"), b"precious_data").unwrap();

        let mut sh = ShellState::new(tmp.clone());
        sh.dpo_log_path = Some(tmp.join("dpo.jsonl"));

        // 1. POSIX pipes + export + alias (100% offline)
        let r_exp = sh.eval_line("export GREETING=axon_world");
        assert_eq!(r_exp.exit_code, 0);
        let r_pipe = sh.eval_line("printf \"%s\\n\" \"$GREETING\" | tr a-z A-Z");
        assert_eq!(r_pipe.exit_code, 0);
        assert_eq!(r_pipe.stdout.trim(), "AXON_WORLD");
        assert_eq!(r_pipe.taint, TaintClass::Clean);

        let r_al = sh.eval_line("alias ll='ls -1'");
        assert_eq!(r_al.exit_code, 0);
        let r_ll = sh.eval_line("ll");
        assert!(r_ll.stdout.contains("important.txt"));

        // 2. `@try rm -rf important.txt` previews deletion and rolls back safely!
        let r_try = sh.eval_line("@try rm -rf important.txt");
        assert_eq!(r_try.exit_code, 0);
        let diff = r_try.world_diff.expect("world_diff");
        assert!(diff.rolled_back && !diff.committed);
        assert_eq!(diff.deleted, vec!["important.txt".to_string()]);
        assert_eq!(
            fs::read_to_string(tmp.join("important.txt")).unwrap(),
            "precious_data",
            "important.txt must survive @try rm -rf untouched"
        );

        // 3. `@try --commit` + `undo` restores file cleanly!
        let r_commit = sh.eval_line("@try --commit rm -f important.txt");
        assert_eq!(r_commit.exit_code, 0);
        assert!(!tmp.join("important.txt").exists());
        let r_undo = sh.eval_line("undo");
        assert_eq!(r_undo.exit_code, 0);
        assert_eq!(
            fs::read_to_string(tmp.join("important.txt")).unwrap(),
            "precious_data"
        );

        // 4. `? <natural language>` returns dry-run preview (NEVER blind-execs!)
        let r_ai = sh.eval_line("? list files in this folder");
        assert_eq!(r_ai.exit_code, 0);
        let prop = r_ai.ai_proposal.expect("ai_proposal");
        assert!(!prop.executed, "`?` must never blind-execute");
        assert_eq!(prop.suggested_cmd, "ls -la");

        // 5. Secret-scrubbed DPO override logging
        let log_path = sh
            .record_ai_override(
                "curl with Bearer my_super_secret_tok and api_key=abc123",
                "curl -H 'Authorization: Bearer my_super_secret_tok'",
                "curl -H 'Authorization: Bearer sk-1234567890abcdef' password=hunter2",
            )
            .expect("record_ai_override");
        let logged = fs::read_to_string(&log_path).unwrap();
        assert!(!logged.contains("my_super_secret_tok"));
        assert!(!logged.contains("abc123"));
        assert!(!logged.contains("sk-1234567890abcdef"));
        assert!(!logged.contains("hunter2"));
        assert!(logged.contains("[REDACTED]"));

        let pem_scrubbed = scrub_secrets(
            "prefix -----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAK\n-----END RSA PRIVATE KEY----- suffix",
        );
        assert!(!pem_scrubbed.contains("MIIEowIBAAK"));
        assert!(pem_scrubbed.contains("[REDACTED_PEM]"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_d1_live_axond_try_and_kvm_taint() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_d1_live_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        let root = tmp.join("root");
        let work = tmp.join("work");
        let sock = tmp.join("axond.sock");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join("keep.txt"), b"keep").unwrap();

        let mut st = AxondState::new_for_root(&root, None).expect("state");
        let has_kvm = Path::new("/dev/kvm").exists()
            && crate::microvm_task::find_firecracker().is_some()
            && crate::microvm_task::resolve_default_kernel().is_some()
            && crate::microvm_task::resolve_axond_binary().is_some();
        if has_kvm {
            if let Ok(pool) = crate::microvm_pool::MicroVmPool::warm(&tmp.join("pool"), 1, None) {
                st.microvm_pool = Some(pool);
            }
        }
        let state = Arc::new(Mutex::new(st));
        let listener = bind_secure_socket(&sock).expect("bind");
        let shutdown = Arc::new(AtomicBool::new(false));
        let srv_state = Arc::clone(&state);
        let srv_stop = Arc::clone(&shutdown);
        let srv = std::thread::spawn(move || {
            run_server_loop_concurrent(&listener, srv_state, &srv_stop, None)
        });

        let mut sh = ShellState::new(work.clone());
        sh.socket_path = Some(sock.clone());

        // Live `@try` tracks speculative world through `axond`
        let r_try = sh.eval_line("@try rm -f keep.txt");
        assert_eq!(r_try.exit_code, 0);
        let diff = r_try.world_diff.expect("world_diff");
        assert!(diff.world_id.is_some());
        assert!(work.join("keep.txt").exists());

        // Live `?` consults `axond` `route.decide`
        let r_ai = sh.eval_line("? check disk space");
        assert_eq!(r_ai.exit_code, 0);
        let prop = r_ai.ai_proposal.expect("proposal");
        assert!(!prop.executed);
        assert!(prop.route_decision_id.is_some());

        // Live `@kvm` executes inside warm Firecracker KVM and tags UntrustedExternal!
        if has_kvm {
            let r_kvm = sh.eval_line("@kvm echo KVM_TAINT_OK");
            assert_eq!(r_kvm.exit_code, 0, "stderr={}", r_kvm.stderr);
            assert_eq!(r_kvm.stdout.trim(), "KVM_TAINT_OK");
            assert_eq!(r_kvm.taint, TaintClass::UntrustedExternal);
        }

        shutdown.store(true, Ordering::SeqCst);
        let _ = srv.join();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_d3_shell_at_ax_native_exec() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_d3_sh_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        let root = tmp.join("root");
        let work = tmp.join("work");
        let sock = tmp.join("axond.sock");
        fs::create_dir_all(&work).unwrap();
        let ax_file = work.join("calc.ax");
        fs::write(
            &ax_file,
            "@[verified]\nfn main() -> i64 {\n    let mut a: [i64; 3] = [10, 20, 12]\n    a[0] + a[1] + a[2]\n}\n",
        )
        .unwrap();

        let st = AxondState::new_for_root(&root, None).expect("state");
        let state = Arc::new(Mutex::new(st));
        let listener = bind_secure_socket(&sock).expect("bind");
        let shutdown = Arc::new(AtomicBool::new(false));
        let srv_state = Arc::clone(&state);
        let srv_stop = Arc::clone(&shutdown);
        let srv = std::thread::spawn(move || {
            run_server_loop_concurrent(&listener, srv_state, &srv_stop, None)
        });

        let mut sh = ShellState::new(work.clone());
        sh.socket_path = Some(sock.clone());

        // 1st run compiles via axond -> cache miss; 2nd run hits axond SHA-256 cache!
        let r1 = sh.eval_line("@ax --print-i64 calc.ax");
        assert_eq!(r1.exit_code, 0, "r1 stderr={}", r1.stderr);
        assert_eq!(r1.stdout.trim(), "42");
        assert_eq!(r1.taint, TaintClass::Clean);

        let r2 = sh.eval_line("@ax --print-i64 calc.ax");
        assert_eq!(r2.exit_code, 0, "r2 stderr={}", r2.stderr);
        assert_eq!(r2.stdout.trim(), "42");

        shutdown.store(true, Ordering::SeqCst);
        let _ = srv.join();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_e3_shell_at_gpu_tri_silicon() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_e3_sh_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        let root = tmp.join("root");
        let work = tmp.join("work");
        let sock = tmp.join("axond.sock");
        fs::create_dir_all(&work).unwrap();
        let gpu_file = work.join("fma3.ax");
        fs::write(
            &gpu_file,
            "@[gpu]\n@[verified]\n@[total]\nfn fma3_f64(out: &mut [f64], a: &[f64], b: &[f64], c: &[f64])\n    requires same_len { out.len() == a.len() && a.len() <= b.len() && a.len() <= c.len() }\n{\n    for i in 0..a.len() {\n        out[i] = a[i] * b[i] + c[i]\n    }\n}\n",
        )
        .unwrap();

        let st = AxondState::new_for_root(&root, None).expect("state");
        let state = Arc::new(Mutex::new(st));
        let listener = bind_secure_socket(&sock).expect("bind");
        let shutdown = Arc::new(AtomicBool::new(false));
        let srv_state = Arc::clone(&state);
        let srv_stop = Arc::clone(&shutdown);
        let srv = std::thread::spawn(move || {
            run_server_loop_concurrent(&listener, srv_state, &srv_stop, None)
        });

        let mut sh = ShellState::new(work.clone());
        sh.socket_path = Some(sock.clone());

        let r1 = sh.eval_line("@gpu fma3.ax");
        assert_eq!(r1.exit_code, 0, "r1 stderr={}", r1.stderr);
        let j1: serde_json::Value = serde_json::from_str(&r1.stdout).expect("json r1");
        assert_eq!(j1["cache_hit"], false);
        assert_eq!(j1["receipt"]["schema"], "axon.metal.tri_silicon/1");

        let r2 = sh.eval_line("@gpu fma3.ax");
        assert_eq!(r2.exit_code, 0, "r2 stderr={}", r2.stderr);
        let j2: serde_json::Value = serde_json::from_str(&r2.stdout).expect("json r2");
        assert_eq!(j2["cache_hit"], true);

        shutdown.store(true, Ordering::SeqCst);
        let _ = srv.join();
        let _ = fs::remove_dir_all(&tmp);
    }
}
