//! Axon Metal v0.3 Static Verifier (`V1–V15`).
//!
//! Purely static, fail-closed verification (zero runtime oracles in `V1–V15`) returning
//! structured `(rule, node_id, message)` diagnostics for human/AI/RSI repair loops.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::error::{MetalError, Result};
use crate::ir::{
    AddrSpace, IrPatch, MetalKernel, MetalModule, MetalNode, MetalOp, MetalType, PinSpec,
    RegClass, ScalarType, TokenKind,
};
use crate::layout::verify_phase_bank_conflicts_wide;
use crate::machine::{MachineFile, StaticResourceSummary};
use crate::spec::{lower_memory_model, select_op_spec};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RuleId {
    V1,
    V2,
    V3,
    V4,
    V5,
    V6,
    V7,
    V8,
    V9,
    V10,
    V11,
    V12,
    V13,
    V14,
    V15,
}

/// Machine-actionable repair suggestion attached to a [`VerifyDiagnostic`] (Wave F1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum FixHint {
    InsertAwait { token: String, before_node: String },
    InsertVZeroUpper { before_node: String },
    AddDisjointGuard { base_a: String, base_b: String, before_node: String },
    RemovePin { node_id: String },
    ClearNoFrame { kernel: String },
    ZeroStackSlot { slot: String, before_node: String },
    AddRefinesContract { kernel: String },
    ReplaceTarget { suggested_target: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyDiagnostic {
    pub rule: RuleId,
    pub kernel: String,
    pub node_id: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fix_hint: Option<FixHint>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyReport {
    pub passed: bool,
    pub post_isel: bool,
    pub diagnostics: Vec<VerifyDiagnostic>,
    pub resources: BTreeMap<String, StaticResourceSummary>,
}

/// Verify a `MetalModule` against all 15 static rules (`V1–V15`).
pub fn verify_module(
    module: &MetalModule,
    machine_override: Option<&MachineFile>,
    post_isel: bool,
) -> VerifyReport {
    let mut diagnostics = Vec::new();
    let mut resources = BTreeMap::new();
    for k in &module.kernels {
        let machine: &MachineFile = machine_override
            .or_else(|| k.machine.as_deref().and_then(MachineFile::from_preset_ref))
            .unwrap_or_else(|| MachineFile::for_target_ref(k.target));
        let res = verify_kernel(k, &machine, post_isel, &mut diagnostics);
        resources.insert(k.name.clone(), res);
    }
    VerifyReport {
        passed: diagnostics.is_empty(),
        post_isel,
        diagnostics,
        resources,
    }
}

/// Fail-closed helper returning `Err(MetalError::VerificationFailed(..))` on any diagnostic.
pub fn verify_module_strict(
    module: &MetalModule,
    machine_override: Option<&MachineFile>,
    post_isel: bool,
) -> Result<VerifyReport> {
    let rep = verify_module(module, machine_override, post_isel);
    if !rep.passed {
        return Err(MetalError::VerificationFailed(
            rep.diagnostics.len(),
            rep.diagnostics,
        ));
    }
    Ok(rep)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AvxState {
    Clean,
    Dirty,
}

#[derive(Clone)]
struct VerifyEnv {
    /// Defined SSA value id -> (MetalType, RegClass, is_secret)
    vals: HashMap<String, (MetalType, RegClass, bool)>,
    /// Live unconsumed tokens -> (TokenKind, guarded_value_id_if_any)
    live_tokens: BTreeMap<String, (TokenKind, Option<String>)>,
    /// Values currently pending on an unconsumed token (value_id -> token_name)
    pending_vals: HashMap<String, String>,
    /// Tainted memory base pointers (when a secret is stored to a base, loads from it inherit secret taint!)
    secret_mem_bases: HashSet<String>,
    /// Pinned physical register slots in current lexical scope (canonical_slot -> value_id)
    pinned_regs: HashMap<String, String>,
    /// Value id -> canonical physical register slots pinned to that value (`V3`/`V7`/`V12`)
    val_pins: HashMap<String, Vec<String>>,
    /// Canonical register slots guarded by a live SASS `SbRd` WAR token (slot -> token_name)
    pending_src_reads: HashMap<String, String>,
    /// Address space of pending async load tokens (token_name -> AddrSpace) for `V5` cross-space aliasing
    pending_load_spaces: HashMap<String, AddrSpace>,
    /// x86_64 AVX upper-YMM CFG typestate (`V8`)
    avx_state: AvxState,
    /// Depth inside divergent `mask` / `while.mask` blocks (`V6`)
    in_mask_depth: usize,
    /// Depth inside wave-uniform `loop` blocks
    in_loop_depth: usize,
    /// Loop-carried `iter_tokens` for innermost loop
    loop_iter_tokens: Option<BTreeSet<String>>,
    /// V3: Live hardware state flag/predicate -> defining SSA value id
    live_hw_state: HashMap<crate::spec::HwState, String>,
    /// V5: Disjoint-bytes predicate node id -> (base_a, base_b)
    disjoint_preds: HashMap<String, (String, String)>,
    /// V5: Proven disjoint base pairs (bidirectional)
    proven_disjoint_pairs: HashSet<(String, String)>,
    /// V5: Pending async load token -> base pointer for disjoint-bytes aliasing guard
    pending_load_bases: HashMap<String, String>,
    /// V15: Secret-tainted stack slots that have not been zeroed
    secret_stack_slots: HashSet<String>,
    /// Hardware counters for resource accounting (`V13`)
    vgpr_used: u32,
    sgpr_used: u32,
    required_features: BTreeSet<String>,
    /// V12: Last completed phase parity (0 or 1) of each mbarrier id (0..=7)
    mbar_last_phase: HashMap<u8, u8>,
    /// V12: Pending async proxy tokens (dst_smem base name -> pending TokenKind::AsyncProxy token name)
    pending_async_proxy_smem: HashMap<String, String>,
}

impl VerifyEnv {
    fn new() -> Self {
        Self {
            vals: HashMap::new(),
            live_tokens: BTreeMap::new(),
            pending_vals: HashMap::new(),
            secret_mem_bases: HashSet::new(),
            pinned_regs: HashMap::new(),
            val_pins: HashMap::new(),
            pending_src_reads: HashMap::new(),
            pending_load_spaces: HashMap::new(),
            avx_state: AvxState::Clean,
            in_mask_depth: 0,
            in_loop_depth: 0,
            loop_iter_tokens: None,
            live_hw_state: HashMap::new(),
            disjoint_preds: HashMap::new(),
            proven_disjoint_pairs: HashSet::new(),
            pending_load_bases: HashMap::new(),
            secret_stack_slots: HashSet::new(),
            vgpr_used: 0,
            sgpr_used: 0,
            required_features: BTreeSet::new(),
            mbar_last_phase: HashMap::new(),
            pending_async_proxy_smem: HashMap::new(),
        }
    }

    fn token_keys(&self) -> BTreeSet<String> {
        self.live_tokens.keys().cloned().collect()
    }
}

fn push_diag(
    diags: &mut Vec<VerifyDiagnostic>,
    rule: RuleId,
    kernel: &str,
    node_id: &str,
    msg: impl Into<String>,
) {
    diags.push(VerifyDiagnostic {
        rule,
        kernel: kernel.to_string(),
        node_id: node_id.to_string(),
        message: msg.into(),
        fix_hint: None,
    });
}

fn push_diag_hint(
    diags: &mut Vec<VerifyDiagnostic>,
    rule: RuleId,
    kernel: &str,
    node_id: &str,
    msg: impl Into<String>,
    hint: FixHint,
) {
    diags.push(VerifyDiagnostic {
        rule,
        kernel: kernel.to_string(),
        node_id: node_id.to_string(),
        message: msg.into(),
        fix_hint: Some(hint),
    });
}

fn parse_reg_index(name: &str) -> Option<(&str, u32)> {
    let idx = name.find(|c: char| c.is_ascii_digit())?;
    let prefix = &name[..idx];
    let num: u32 = name[idx..].parse().ok()?;
    Some((prefix, num))
}

/// Expand a physical register pin into its canonical physical register slot(s) so sub-register
/// aliases (`rax`/`eax`/`al`, `xmm0`/`ymm0`/`zmm0`) and multi-word GPU tuples (`s[2:3]`) collide.
fn canonical_reg_slots(
    target: crate::ir::TargetArch,
    reg_name: &str,
    ty: &MetalType,
) -> Vec<String> {
    let lower = reg_name.to_ascii_lowercase();
    if target == crate::ir::TargetArch::X86_64 {
        let gp_canon = match lower.as_str() {
            "rax" | "eax" | "ax" | "al" | "ah" => Some("gp:rax".to_string()),
            "rbx" | "ebx" | "bx" | "bl" | "bh" => Some("gp:rbx".to_string()),
            "rcx" | "ecx" | "cx" | "cl" | "ch" => Some("gp:rcx".to_string()),
            "rdx" | "edx" | "dx" | "dl" | "dh" => Some("gp:rdx".to_string()),
            "rsi" | "esi" | "si" | "sil" => Some("gp:rsi".to_string()),
            "rdi" | "edi" | "di" | "dil" => Some("gp:rdi".to_string()),
            "rsp" | "esp" | "sp" | "spl" => Some("gp:rsp".to_string()),
            "rbp" | "ebp" | "bp" | "bpl" => Some("gp:rbp".to_string()),
            s if s.starts_with('r') => {
                let rest = &s[1..];
                let trimmed = rest.trim_end_matches(['d', 'w', 'b']);
                if let Ok(n) = trimmed.parse::<u32>() {
                    if (8..=15).contains(&n) {
                        Some(format!("gp:r{n}"))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(c) = gp_canon {
            return vec![c];
        }
        if let Some(rest) = lower
            .strip_prefix("xmm")
            .or_else(|| lower.strip_prefix("ymm"))
            .or_else(|| lower.strip_prefix("zmm"))
        {
            if let Ok(n) = rest.parse::<u32>() {
                return vec![format!("vec:{n}")];
            }
        }
        return vec![lower];
    }
    if target == crate::ir::TargetArch::Gfx1151 {
        if let Some((prefix @ ("s" | "v"), base_idx)) = parse_reg_index(&lower) {
            let words = ty.byte_size().div_ceil(4).max(1);
            return (0..words).map(|w| format!("{prefix}{}", base_idx + w)).collect();
        }
    }
    vec![lower]
}

fn is_sysv64_caller_saved_slot(slot: &str) -> bool {
    matches!(
        slot,
        "gp:rax"
            | "gp:rcx"
            | "gp:rdx"
            | "gp:rsi"
            | "gp:rdi"
            | "gp:r8"
            | "gp:r9"
            | "gp:r10"
            | "gp:r11"
    ) || slot.starts_with("vec:")
}

/// Conservative target-aware cross-space alias table (`V5`).
fn spaces_may_alias(target: crate::ir::TargetArch, a: AddrSpace, b: AddrSpace) -> bool {
    if a == b {
        return true;
    }
    match target {
        crate::ir::TargetArch::Gfx1151 => matches!(
            (a, b),
            (AddrSpace::Flat, AddrSpace::Global | AddrSpace::Lds | AddrSpace::Stack)
                | (AddrSpace::Global | AddrSpace::Lds | AddrSpace::Stack, AddrSpace::Flat)
        ),
        crate::ir::TargetArch::X86_64 => matches!(
            (a, b),
            (AddrSpace::Global, AddrSpace::Stack) | (AddrSpace::Stack, AddrSpace::Global)
        ),
        _ => false,
    }
}

fn verify_kernel(
    k: &MetalKernel,
    machine: &MachineFile,
    post_isel: bool,
    diags: &mut Vec<VerifyDiagnostic>,
) -> StaticResourceSummary {
    let mut env = VerifyEnv::new();

    // V13: Machine ISA match + static capacity checks
    if k.target != machine.isa {
        push_diag(
            diags,
            RuleId::V13,
            &k.name,
            "<header>",
            format!(
                "kernel target `{}` does not match MachineFile ISA `{}`",
                k.target.as_str(),
                machine.isa.as_str()
            ),
        );
    }
    if k.lds_bytes > machine.lds_bytes_per_wg {
        push_diag(
            diags,
            RuleId::V13,
            &k.name,
            "<header>",
            format!(
                "declared lds_bytes ({}) exceeds MachineFile lds_bytes_per_wg ({})",
                k.lds_bytes, machine.lds_bytes_per_wg
            ),
        );
    }
    if k.tmem_bytes > 0 {
        env.required_features.insert("tmem".into());
        if !machine.has_feature("tmem") || k.tmem_bytes > machine.tmem_bytes_per_cta {
            push_diag(
                diags,
                RuleId::V13,
                &k.name,
                "<header>",
                format!(
                    "tmem_bytes ({}) rejected on `{}` (machine tmem_bytes_per_cta={}, has_tmem={})",
                    k.tmem_bytes,
                    machine.node,
                    machine.tmem_bytes_per_cta,
                    machine.has_feature("tmem")
                ),
            );
        }
    }
    for feat in &k.features {
        env.required_features.insert(feat.clone());
        if !machine.has_feature(feat) {
            push_diag(
                diags,
                RuleId::V13,
                &k.name,
                "<header>",
                format!(
                    "required feature `{feat}` not supported by MachineFile `{}`",
                    machine.node
                ),
            );
        }
    }

    // V15: constant_time and fast_math are mutually exclusive (v0.4 §5.5)
    if k.constant_time && k.fast_math {
        push_diag(
            diags,
            RuleId::V15,
            &k.name,
            "<header>",
            "`constant_time = true` is incompatible with `fast_math = true` (disallows non-CT algebraic/FP rewrites)",
        );
    }

    // Bind parameters and check V3/V13/V14/V15 on parameter types & pins
    let mut kernarg_max: u32 = 0;
    for p in &k.params {
        let is_sec = p.ty.is_secret();
        if k.constant_time && is_sec && p.ty.is_float() {
            push_diag(
                diags,
                RuleId::V15,
                &k.name,
                &p.name,
                "floating-point secret<f16|bf16|f32|f64> parameter is forbidden under constant_time (subnormal timing hazard)",
            );
        }
        if let MetalType::Ptr {
            space,
            elem,
            residency,
            layout,
            ..
        } = p.ty.strip_secret()
        {
            if *space == AddrSpace::Tmem && !machine.has_feature("tmem") {
                push_diag(
                    diags,
                    RuleId::V13,
                    &k.name,
                    &p.name,
                    format!("ptr<tmem> rejected on `{}` (no TMEM hardware)", machine.node),
                );
            }
            if let Some(res) = residency {
                if !res.is_accessible_by(k.target) {
                    push_diag(
                        diags,
                        RuleId::V13,
                        &k.name,
                        &p.name,
                        format!(
                            "residency `{}` is not accessible from target `{}`",
                            res.domain_key(),
                            k.target.as_str()
                        ),
                    );
                }
            }
            if let Some(lay) = layout {
                match lay.validate() {
                    Err(e) => push_diag(diags, RuleId::V14, &k.name, &p.name, e.to_string()),
                    Ok(()) => {
                        let eb = elem.byte_size().max(1) as u64;
                        // Wave 4A: ALWAYS check cap_bytes when present, even if lds_bytes == 0
                        if let Some(cap) = lay.cap_bytes {
                            match lay.fits_capacity_bytes(eb, cap) {
                                Ok(true) => {}
                                Ok(false) => push_diag(
                                    diags,
                                    RuleId::V14,
                                    &k.name,
                                    &p.name,
                                    format!(
                                        "layout footprint exceeds cap_bytes ({cap} bytes)"
                                    ),
                                ),
                                Err(e) => push_diag(diags, RuleId::V14, &k.name, &p.name, e.to_string()),
                            }
                        }
                        let cap_opt = match space {
                            AddrSpace::Lds | AddrSpace::Shared if k.lds_bytes > 0 => {
                                Some(("lds_bytes", k.lds_bytes as u64))
                            }
                            AddrSpace::Tmem if k.tmem_bytes > 0 => {
                                Some(("tmem_bytes", k.tmem_bytes as u64))
                            }
                            _ => None,
                        };
                        if let Some((cap_name, cap_bytes)) = cap_opt {
                            match lay.fits_capacity_bytes(eb, cap_bytes) {
                                Ok(true) => {}
                                Ok(false) => push_diag(
                                    diags,
                                    RuleId::V14,
                                    &k.name,
                                    &p.name,
                                    format!(
                                        "layout footprint exceeds declared {cap_name} ({cap_bytes} bytes)"
                                    ),
                                ),
                                Err(e) => push_diag(diags, RuleId::V14, &k.name, &p.name, e.to_string()),
                            }
                        }
                    }
                }
            }
        }
        if let Some(pin) = &p.pin {
            match pin {
                PinSpec::Reg(r) => {
                    check_reg_pin(k, &p.name, r, &p.ty, p.class, &mut env, diags);
                }
                PinSpec::Kernarg(off) => {
                    let sz = p.ty.byte_size().max(4);
                    if off % 4 != 0 || (sz >= 8 && off % 8 != 0) {
                        push_diag(
                            diags,
                            RuleId::V13,
                            &k.name,
                            &p.name,
                            format!("kernarg offset {off} misaligned for {sz}-byte param"),
                        );
                    }
                    kernarg_max = kernarg_max.max(off.saturating_add(sz));
                }
                PinSpec::Stack(_) => {}
            }
        }
        match p.class {
            RegClass::Vgpr => env.vgpr_used += (p.ty.byte_size().div_ceil(4)).max(1),
            RegClass::Sgpr => env.sgpr_used += (p.ty.byte_size().div_ceil(4)).max(1),
            _ => {}
        }
        env.vals.insert(p.name.clone(), (p.ty.clone(), p.class, is_sec));
    }

    // Walk body
    verify_block(k, machine, post_isel, &k.body, &mut env, diags);

    // End-of-kernel / end-of-function checks:
    // V4 / V10 / V13: All async tokens & linear capabilities must be drained before exit
    if !env.live_tokens.is_empty() {
        let leaked: Vec<String> = env.live_tokens.keys().cloned().collect();
        let has_tmem_leak = env
            .live_tokens
            .values()
            .any(|(tk, _)| matches!(tk, TokenKind::TmemAlloc { .. }));
        let rule = if has_tmem_leak {
            RuleId::V13
        } else if k.target == crate::ir::TargetArch::Gfx1151 {
            RuleId::V10
        } else {
            RuleId::V4
        };
        let hint = if matches!(rule, RuleId::V4 | RuleId::V10) {
            leaked
                .first()
                .map(|tok| FixHint::InsertAwait { token: tok.clone(), before_node: "<exit>".to_string() })
        } else {
            None
        };
        match hint {
            Some(h) => push_diag_hint(
                diags,
                rule,
                &k.name,
                "<exit>",
                format!("unconsumed async resource token(s) at kernel/function exit: {leaked:?}"),
                h,
            ),
            None => push_diag(
                diags,
                rule,
                &k.name,
                "<exit>",
                format!("unconsumed async resource token(s) at kernel/function exit: {leaked:?}"),
            ),
        }
    }

    // V8: On x86_64, `avx_upper_dirty` must be Clean at return unless return type itself is a 256/512b vector
    if k.target == crate::ir::TargetArch::X86_64
        && env.avx_state == AvxState::Dirty
        && k.ret_type.byte_size() < 32
    {
        push_diag_hint(
            diags,
            RuleId::V8,
            &k.name,
            "<exit>",
            "avx_upper_dirty is Dirty at non-vector exit: emit `vzeroupper` before return",
            FixHint::InsertVZeroUpper { before_node: "<exit>".to_string() },
        );
    }

    // V15: Check for unzeroed secret stack slots at implicit kernel fallthrough exit
    // (explicit `Return` nodes already report this check to avoid duplicate diagnostics).
    let ends_with_return = matches!(k.body.last().map(|n| &n.op), Some(MetalOp::Return { .. }));
    if k.constant_time && !ends_with_return && !env.secret_stack_slots.is_empty() {
        let mut slots: Vec<String> = env.secret_stack_slots.iter().cloned().collect();
        slots.sort();
        let hint = slots
            .first()
            .map(|slot| FixHint::ZeroStackSlot { slot: slot.clone(), before_node: "<exit>".to_string() });
        match hint {
            Some(h) => push_diag_hint(
                diags,
                RuleId::V15,
                &k.name,
                "<exit>",
                format!("constant_time kernel exits with unzeroed secret stack slots: {slots:?}"),
                h,
            ),
            None => push_diag(
                diags,
                RuleId::V15,
                &k.name,
                "<exit>",
                format!("constant_time kernel exits with unzeroed secret stack slots: {slots:?}"),
            ),
        }
    }

    // V10 / V13: Rounded register limits & occupancy check
    let rounded_vgprs = machine.round_vgprs(env.vgpr_used.max(1));
    if let Some(lim) = k.vgpr_limit {
        if rounded_vgprs > lim {
            push_diag(
                diags,
                RuleId::V10,
                &k.name,
                "<exit>",
                format!("rounded VGPR count ({rounded_vgprs}) exceeds vgpr_limit ({lim})"),
            );
        }
    }
    if rounded_vgprs > machine.max_vgpr_per_wave {
        push_diag(
            diags,
            RuleId::V13,
            &k.name,
            "<exit>",
            format!(
                "rounded VGPR count ({rounded_vgprs}) exceeds MachineFile max_vgpr_per_wave ({})",
                machine.max_vgpr_per_wave
            ),
        );
    }
    if machine.max_regs_per_cta > 0 && !machine.cta_regs_fit(rounded_vgprs, k.wave_size.max(1)) {
        push_diag(
            diags,
            RuleId::V13,
            &k.name,
            "<exit>",
            format!(
                "minimum 1-wave CTA register footprint ({rounded_vgprs} * {}) exceeds max_regs_per_cta ({})",
                k.wave_size.max(1),
                machine.max_regs_per_cta
            ),
        );
    }
    if let Some(lim) = k.sgpr_limit {
        if env.sgpr_used > lim {
            push_diag(
                diags,
                RuleId::V10,
                &k.name,
                "<exit>",
                format!("SGPR count ({}) exceeds sgpr_limit ({lim})", env.sgpr_used),
            );
        }
    }
    if env.sgpr_used > machine.max_sgpr_per_wave {
        push_diag(
            diags,
            RuleId::V13,
            &k.name,
            "<exit>",
            format!(
                "SGPR count ({}) exceeds MachineFile max_sgpr_per_wave ({})",
                env.sgpr_used, machine.max_sgpr_per_wave
            ),
        );
    }

    StaticResourceSummary {
        rounded_vgprs,
        sgprs: env.sgpr_used,
        lds_bytes: k.lds_bytes,
        tmem_bytes: k.tmem_bytes,
        kernarg_bytes: kernarg_max,
        required_features: env.required_features.into_iter().collect(),
    }
}

fn check_reg_pin(
    k: &MetalKernel,
    val_id: &str,
    reg_name: &str,
    ty: &MetalType,
    class: RegClass,
    env: &mut VerifyEnv,
    diags: &mut Vec<VerifyDiagnostic>,
) {
    let slots = canonical_reg_slots(k.target, reg_name, ty);
    // V7: x86_64 stack pointer pin ban
    if k.target == crate::ir::TargetArch::X86_64 {
        if slots.iter().any(|s| s == "gp:rsp") {
            push_diag(
                diags,
                RuleId::V7,
                &k.name,
                val_id,
                "pinning SysV64 stack pointer `rsp` corrupts call frame and red-zone invariants",
            );
            return;
        }
    }
    for slot in &slots {
        if let Some(war_tok) = env.pending_src_reads.get(slot) {
            push_diag(
                diags,
                RuleId::V12,
                &k.name,
                val_id,
                format!(
                    "SASS WAR hazard: overwriting pinned register `{reg_name}` (slot `{slot}`) while async source read token `{war_tok}` (`rd_bar`) is still live"
                ),
            );
        }
        if let Some(prev) = env.pinned_regs.get(slot) {
            push_diag(
                diags,
                RuleId::V3,
                &k.name,
                val_id,
                format!(
                    "pinned register `{reg_name}` (slot `{slot}`) collides with live binding `{prev}`"
                ),
            );
        } else {
            env.pinned_regs.insert(slot.clone(), val_id.to_string());
        }
    }
    env.val_pins.insert(val_id.to_string(), slots);
    // GFX11 SGPR pair/quad alignment check (`V3`)
    if k.target == crate::ir::TargetArch::Gfx1151 && class == RegClass::Sgpr && ty.byte_size() >= 8 {
        if let Some(("s", idx)) = parse_reg_index(reg_name) {
            let align = if ty.byte_size() >= 16 { 4 } else { 2 };
            if idx % align != 0 {
                push_diag(
                    diags,
                    RuleId::V3,
                    &k.name,
                    val_id,
                    format!(
                        "gfx1151 {}-byte SGPR tuple `{reg_name}` must be {align}-SGPR aligned",
                        ty.byte_size()
                    ),
                );
            }
        }
    }
}

fn check_use<'a>(
    k: &MetalKernel,
    node_id: &str,
    use_id: &str,
    env: &'a VerifyEnv,
    diags: &mut Vec<VerifyDiagnostic>,
) -> Option<&'a (MetalType, RegClass, bool)> {
    // V4: Pending async RAW hazard check (skip SipHash when nothing is pending)
    if !env.pending_vals.is_empty() {
        if let Some(tok) = env.pending_vals.get(use_id) {
            push_diag_hint(
                diags,
                RuleId::V4,
                &k.name,
                node_id,
                format!("RAW hazard: reading `{use_id}` while async token `{tok}` is unconsumed"),
                FixHint::InsertAwait { token: tok.clone(), before_node: node_id.to_string() },
            );
        }
    }
    match env.vals.get(use_id) {
        Some(info) => Some(info),
        None => {
            push_diag(
                diags,
                RuleId::V1,
                &k.name,
                node_id,
                format!("use of undefined or non-dominating SSA value `{use_id}`"),
            );
            None
        }
    }
}

fn op_breaks_basic_block(op: &MetalOp) -> bool {
    matches!(
        op,
        MetalOp::Barrier { .. }
            | MetalOp::Call { .. }
            | MetalOp::Fence { .. }
            | MetalOp::FenceProxyAsync { .. }
            | MetalOp::If { .. }
            | MetalOp::Mask { .. }
            | MetalOp::Loop { .. }
            | MetalOp::CountedLoop { .. }
            | MetalOp::WhileMask { .. }
            | MetalOp::Break
            | MetalOp::Continue
            | MetalOp::Return { .. }
    )
}

fn op_reads_ssa(op: &MetalOp, target: &str) -> bool {
    match op {
        MetalOp::IntConst { .. }
        | MetalOp::FloatConst { .. }
        | MetalOp::GidX
        | MetalOp::VZeroUpper
        | MetalOp::Await { .. }
        | MetalOp::Fence { .. }
        | MetalOp::FenceProxyAsync { .. }
        | MetalOp::Barrier { .. }
        | MetalOp::AqlReserveSlot { .. }
        | MetalOp::AqlWritePayload { .. }
        | MetalOp::AqlPublishHeader32 { .. }
        | MetalOp::TmemAlloc { .. }
        | MetalOp::TmemDealloc { .. }
        | MetalOp::Break
        | MetalOp::Continue => false,
        MetalOp::Add { lhs, rhs }
        | MetalOp::Sub { lhs, rhs }
        | MetalOp::Mul { lhs, rhs }
        | MetalOp::Div { lhs, rhs, .. }
        | MetalOp::Rem { lhs, rhs, .. }
        | MetalOp::BitAnd { lhs, rhs }
        | MetalOp::BitOr { lhs, rhs }
        | MetalOp::BitXor { lhs, rhs }
        | MetalOp::Cmp { lhs, rhs, .. } => lhs == target || rhs == target,
        MetalOp::Fma { a, b, c }
        | MetalOp::MmaSync { a, b, c }
        | MetalOp::Wmma { a, b, c } => a == target || b == target || c == target,
        MetalOp::Tcgen05Mma { a, b, acc_tmem } => a == target || b == target || acc_tmem == target,
        MetalOp::Select { cond, then_val, else_val } => {
            cond == target || then_val == target || else_val == target
        }
        MetalOp::Sar { val, .. }
        | MetalOp::Shl { val, .. }
        | MetalOp::Shr { val, .. }
        | MetalOp::LeaAffine { base: val, .. }
        | MetalOp::IndexBytes { idx: val, .. }
        | MetalOp::Declassify { val }
        | MetalOp::ReadFirstLane { val }
        | MetalOp::VMov { val }
        | MetalOp::WarpReduce { val, .. }
        | MetalOp::Rsqrt { val }
        | MetalOp::Sqrt { val }
        | MetalOp::Exp2 { val }
        | MetalOp::IntToFloat { val }
        | MetalOp::FloatToInt { val }
        | MetalOp::FloatToFloat { val }
        | MetalOp::Round { val, .. }
        | MetalOp::Abs { val }
        | MetalOp::SignExtend { val }
        | MetalOp::ViewCoherent { src: val, .. }
        | MetalOp::TransferDma { src: val, .. }
        | MetalOp::DoorbellRing64 { new_wptr: val, .. } => val == target,
        MetalOp::Load { base, byte_off, .. } | MetalOp::LoadVec4 { base, byte_off, .. } => {
            base == target || byte_off == target
        }
        MetalOp::Store { base, byte_off, val, .. } => {
            base == target || byte_off == target || val == target
        }
        MetalOp::StoreVec4 { base, byte_off, vals, .. } => {
            base == target || byte_off == target || vals.iter().any(|v| v == target)
        }
        MetalOp::TmaLoad { src, dst_smem, .. } => src == target || dst_smem == target,
        MetalOp::Call { args, .. } => args.iter().any(|a| a == target),
        MetalOp::If { cond, .. }
        | MetalOp::Mask { cond, .. }
        | MetalOp::Loop { cond, .. }
        | MetalOp::WhileMask { cond, .. } => cond == target,
        MetalOp::CountedLoop { start, end, carries, .. } => {
            start == target || end == target || carries.iter().any(|c| c.init_id == target)
        }
        MetalOp::Return { value } => value.as_deref() == Some(target),
        MetalOp::DisjointBytes { a, a_bytes, b, b_bytes } => {
            a == target || a_bytes == target || b == target || b_bytes == target
        }
        MetalOp::ZeroStackSlot { slot } => slot == target,
    }
}

/// Recursively check whether `target` SSA value is read anywhere in `nodes` (including nested blocks).
fn block_reads_ssa(nodes: &[MetalNode], target: &str) -> bool {
    for n in nodes {
        if op_reads_ssa(&n.op, target) {
            return true;
        }
        match &n.op {
            MetalOp::If { then_body, else_body, .. } => {
                if block_reads_ssa(then_body, target) || block_reads_ssa(else_body, target) {
                    return true;
                }
            }
            MetalOp::Mask { body, else_body, .. } => {
                if block_reads_ssa(body, target) || block_reads_ssa(else_body, target) {
                    return true;
                }
            }
            MetalOp::Loop { body, .. }
            | MetalOp::CountedLoop { body, .. }
            | MetalOp::WhileMask { body, .. } => {
                if block_reads_ssa(body, target) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn verify_block(
    k: &MetalKernel,
    machine: &MachineFile,
    post_isel: bool,
    nodes: &[MetalNode],
    env: &mut VerifyEnv,
    diags: &mut Vec<VerifyDiagnostic>,
) {
    let mut operand_infos: Vec<(&str, MetalType, RegClass, bool)> = Vec::with_capacity(4);
    for (node_idx, node) in nodes.iter().enumerate() {
        let spec = select_op_spec(k.target, &node.op);

        // V3: Implicit hardware state clobber check (before processing this node).
        // Unpinned SSA `Cmp` nodes are materialized by codegen (`setcc` / `s_mov`) across flag writes,
        // whereas physically pinned flag/fixed registers (`@reg(eflags)`, `@reg(vcc)`, `@reg(rax)`/`@reg(rdx)`)
        // cannot be clobbered by `spec.implicit_writes` while live.
        let is_x86_fp_alu = k.target == crate::ir::TargetArch::X86_64
            && matches!(node.op, MetalOp::Add { .. } | MetalOp::Sub { .. } | MetalOp::Mul { .. })
            && (matches!(node.class, Some(RegClass::Xmm | RegClass::Ymm | RegClass::Zmm))
                || node.ty.as_ref().is_some_and(MetalType::is_float));
        if !spec.implicit_writes.is_empty() && (!env.live_hw_state.is_empty() || !env.val_pins.is_empty()) {
        for hw in spec.implicit_writes {
            if is_x86_fp_alu && *hw == crate::spec::HwState::Flags {
                continue;
            }
            if let Some(def_id) = env.live_hw_state.get(hw) {
                if def_id != &node.id && block_reads_ssa(&nodes[node_idx + 1..], def_id) {
                    push_diag(
                        diags,
                        RuleId::V3,
                        &k.name,
                        &node.id,
                        format!(
                            "implicit write to {hw:?} clobbers live pinned hardware state `{def_id}`"
                        ),
                    );
                }
            }
            // Also check pinned physical `rax`/`rdx` clobbers for `HwState::RdxRax` and `rcx` for `HwState::Rcx`
            if *hw == crate::spec::HwState::RdxRax {
                for (val_id, slots) in &env.val_pins {
                    if val_id != &node.id
                        && slots.iter().any(|s| s == "gp:rax" || s == "gp:rdx")
                        && block_reads_ssa(&nodes[node_idx + 1..], val_id)
                    {
                        push_diag(
                            diags,
                            RuleId::V3,
                            &k.name,
                            &node.id,
                            format!(
                                "implicit write to RdxRax clobbers live pinned register `{val_id}`"
                            ),
                        );
                    }
                }
            }
            if *hw == crate::spec::HwState::Rcx {
                for (val_id, slots) in &env.val_pins {
                    if val_id != &node.id
                        && slots.iter().any(|s| s == "gp:rcx")
                        && block_reads_ssa(&nodes[node_idx + 1..], val_id)
                    {
                        push_diag(
                            diags,
                            RuleId::V3,
                            &k.name,
                            &node.id,
                            format!(
                                "implicit write to Rcx clobbers live pinned register `{val_id}`"
                            ),
                        );
                    }
                }
            }
            // Remove clobbered hw state (it's now overwritten by this op)
            env.live_hw_state.remove(hw);
        }
        } // end implicit_writes guard

        // V12: Static SASS sched(...) field legality (purely static, zero runtime checks!)
        if let Some(sc) = &node.sched {
            if sc.stall > 15 {
                push_diag(
                    diags,
                    RuleId::V12,
                    &k.name,
                    &node.id,
                    format!("sched stall={} out of hardware range [0, 15]", sc.stall),
                );
            }
            if sc.stall < spec.min_stall {
                push_diag(
                    diags,
                    RuleId::V12,
                    &k.name,
                    &node.id,
                    format!(
                        "sched stall={} violates ISA min_stall={} for `{}`",
                        sc.stall, spec.min_stall, spec.mnemonic
                    ),
                );
            }
            if let Some(wb) = sc.wr_bar {
                if wb > 5 {
                    push_diag(
                        diags,
                        RuleId::V12,
                        &k.name,
                        &node.id,
                        format!("sched wr_bar={wb} out of Blackwell range 0..=5"),
                    );
                }
                if let Some((_, TokenKind::SbWr { bar })) = &node.out_token {
                    if *bar != wb {
                        push_diag(
                            diags,
                            RuleId::V12,
                            &k.name,
                            &node.id,
                            format!(
                                "sched wr_bar={wb} mismatches bound token<sb_wr({bar})>"
                            ),
                        );
                    }
                }
            }
            if let Some(rb) = sc.rd_bar {
                if rb > 5 {
                    push_diag(
                        diags,
                        RuleId::V12,
                        &k.name,
                        &node.id,
                        format!("sched rd_bar={rb} out of Blackwell range 0..=5"),
                    );
                }
                if let Some((_, TokenKind::SbRd { bar })) = &node.out_token {
                    if *bar != rb {
                        push_diag(
                            diags,
                            RuleId::V12,
                            &k.name,
                            &node.id,
                            format!(
                                "sched rd_bar={rb} mismatches bound token<sb_rd({bar})>"
                            ),
                        );
                    }
                }
            }
            if sc.wait_mask > 0b0011_1111 {
                push_diag(
                    diags,
                    RuleId::V12,
                    &k.name,
                    &node.id,
                    format!("sched wait_mask=0x{:x} references barrier > 5", sc.wait_mask),
                );
            }
        }

        // Track operands used by this node for V1/V2/V3/V4/V15
        operand_infos.clear();
        macro_rules! record_use_and_push {
            ($uid:expr) => {{
                let info = check_use(k, &node.id, $uid, env, diags);
                if let Some((ref t, ref c, ref s)) = info {
                    operand_infos.push(($uid, t.clone(), *c, *s));
                }
                info.map(|(t, c, s)| (t.clone(), *c, *s))
            }};
        }

        let mut inferred_secret = false;

        match &node.op {
            MetalOp::IntConst { .. } | MetalOp::FloatConst { .. } | MetalOp::GidX => {}
            MetalOp::Add { lhs, rhs }
            | MetalOp::Sub { lhs, rhs }
            | MetalOp::Mul { lhs, rhs }
            | MetalOp::BitAnd { lhs, rhs }
            | MetalOp::BitOr { lhs, rhs }
            | MetalOp::BitXor { lhs, rhs }
            | MetalOp::Cmp { lhs, rhs, .. } => {
                record_use_and_push!(lhs);
                record_use_and_push!(rhs);
                if operand_infos.len() == 2
                    && operand_infos[0].1.strip_secret() != operand_infos[1].1.strip_secret()
                {
                    push_diag(
                        diags,
                        RuleId::V2,
                        &k.name,
                        &node.id,
                        format!(
                            "mixed operand types {:?} vs {:?}",
                            operand_infos[0].1.strip_secret(),
                            operand_infos[1].1.strip_secret()
                        ),
                    );
                }
                // V3: Record physically pinned hardware flag/predicate (`@reg(eflags)`/`@reg(vcc)`)
                if matches!(node.op, MetalOp::Cmp { .. }) {
                    if let Some(PinSpec::Reg(r)) = &node.pin {
                        let rl = r.to_ascii_lowercase();
                        if matches!(rl.as_str(), "eflags" | "flags" | "rflags") {
                            env.live_hw_state.insert(crate::spec::HwState::Flags, node.id.clone());
                        } else if matches!(rl.as_str(), "vcc" | "vcc_lo") {
                            env.live_hw_state.insert(crate::spec::HwState::Vcc, node.id.clone());
                        }
                    }
                }
            }
            MetalOp::Div { lhs, rhs, proven_safe } | MetalOp::Rem { lhs, rhs, proven_safe } => {
                record_use_and_push!(lhs);
                record_use_and_push!(rhs);
                if !proven_safe && env.in_mask_depth > 0 {
                    push_diag(
                        diags,
                        RuleId::V9,
                        &k.name,
                        &node.id,
                        "speculative/masked integer division requires V9 proof (divisor != 0 and !(INT_MIN / -1))",
                    );
                }
                // V9: speculative division fed into Select (CMOVcc) traps on untaken arm
                if !proven_safe {
                    let div_result = &node.id;
                    let fed_into_select = nodes[node_idx + 1..].iter().any(|n| {
                        match &n.op {
                            MetalOp::Select { then_val, else_val, .. } => {
                                then_val == div_result || else_val == div_result
                            }
                            _ => false,
                        }
                    });
                    if fed_into_select {
                        push_diag(
                            diags,
                            RuleId::V9,
                            &k.name,
                            &node.id,
                            "speculative division result fed into Select (CMOVcc) traps on untaken arm unless proven_safe == true",
                        );
                    }
                }
            }
            MetalOp::Fma { a, b, c } => {
                record_use_and_push!(a);
                record_use_and_push!(b);
                record_use_and_push!(c);
            }
            MetalOp::Sar { val, .. }
            | MetalOp::Shl { val, .. }
            | MetalOp::Shr { val, .. }
            | MetalOp::LeaAffine { base: val, .. }
            | MetalOp::IndexBytes { idx: val, .. }
            | MetalOp::VMov { val } => {
                record_use_and_push!(val);
            }
            MetalOp::ReadFirstLane { val } => {
                record_use_and_push!(val);
            }
            MetalOp::Declassify { val } => {
                record_use_and_push!(val);
                // V15: Constant-time kernels require refines proof for declassification
                if k.constant_time && k.refines.is_none() {
                    push_diag(
                        diags,
                        RuleId::V15,
                        &k.name,
                        &node.id,
                        "constant_time Declassify requires `refines` proof (audited declassification)",
                    );
                }
            }
            MetalOp::Select { cond, then_val, else_val } => {
                record_use_and_push!(cond);
                record_use_and_push!(then_val);
                record_use_and_push!(else_val);
                if k.constant_time && post_isel && !spec.ct_safe {
                    push_diag(
                        diags,
                        RuleId::V15,
                        &k.name,
                        &node.id,
                        "post-isel V15 failure: select did not lower to a ct_safe branchless instruction",
                    );
                }
            }
            MetalOp::VZeroUpper => {
                env.avx_state = AvxState::Clean;
            }
            MetalOp::WarpReduce { val, .. } | MetalOp::Rsqrt { val } | MetalOp::Exp2 { val } => {
                let _ = record_use_and_push!(val);
            }
            MetalOp::Sqrt { val } => {
                let mut in_scalar: Option<ScalarType> = None;
                if let Some((ty, _, _)) = record_use_and_push!(val) {
                    match ty.strip_secret() {
                        MetalType::Scalar(s @ (ScalarType::F64 | ScalarType::F32)) => {
                            in_scalar = Some(*s);
                        }
                        other => {
                            push_diag(
                                diags,
                                RuleId::V2,
                                &k.name,
                                &node.id,
                                format!("Sqrt requires Scalar(F64|F32) operand, got {other:?}"),
                            );
                        }
                    }
                }
                if let Some(out_ty) = &node.ty {
                    match out_ty.strip_secret() {
                        MetalType::Scalar(os @ (ScalarType::F64 | ScalarType::F32)) => {
                            if let Some(is) = in_scalar {
                                if is != *os {
                                    push_diag(
                                        diags,
                                        RuleId::V2,
                                        &k.name,
                                        &node.id,
                                        format!("Sqrt precision mismatch: input {is:?} vs output {os:?}"),
                                    );
                                }
                            }
                        }
                        other => {
                            push_diag(
                                diags,
                                RuleId::V2,
                                &k.name,
                                &node.id,
                                format!("Sqrt output must be Scalar(F64|F32), got {other:?}"),
                            );
                        }
                    }
                }
            }
            MetalOp::IntToFloat { val } => {
                if let Some((ty, _, _)) = record_use_and_push!(val) {
                    if !matches!(ty.strip_secret(), MetalType::Scalar(ScalarType::I64)) {
                        push_diag(
                            diags,
                            RuleId::V2,
                            &k.name,
                            &node.id,
                            format!(
                                "IntToFloat requires Scalar(I64) operand, got {:?}",
                                ty.strip_secret()
                            ),
                        );
                    }
                }
                if let Some(out_ty) = &node.ty {
                    if !matches!(out_ty.strip_secret(), MetalType::Scalar(ScalarType::F64 | ScalarType::F32)) {
                        push_diag(
                            diags,
                            RuleId::V2,
                            &k.name,
                            &node.id,
                            format!(
                                "IntToFloat output must be Scalar(F64|F32), got {:?}",
                                out_ty.strip_secret()
                            ),
                        );
                    }
                }
            }
            MetalOp::FloatToInt { val } => {
                if let Some((ty, _, _)) = record_use_and_push!(val) {
                    if !matches!(ty.strip_secret(), MetalType::Scalar(ScalarType::F64 | ScalarType::F32)) {
                        push_diag(
                            diags,
                            RuleId::V2,
                            &k.name,
                            &node.id,
                            format!(
                                "FloatToInt requires Scalar(F64|F32) operand, got {:?}",
                                ty.strip_secret()
                            ),
                        );
                    }
                }
                if let Some(out_ty) = &node.ty {
                    if !matches!(out_ty.strip_secret(), MetalType::Scalar(ScalarType::I64)) {
                        push_diag(
                            diags,
                            RuleId::V2,
                            &k.name,
                            &node.id,
                            format!(
                                "FloatToInt output must be Scalar(I64), got {:?}",
                                out_ty.strip_secret()
                            ),
                        );
                    }
                }
            }
            MetalOp::FloatToFloat { val } => {
                if let Some((ty, _, _)) = record_use_and_push!(val) {
                    if !matches!(ty.strip_secret(), MetalType::Scalar(ScalarType::F64 | ScalarType::F32)) {
                        push_diag(
                            diags,
                            RuleId::V2,
                            &k.name,
                            &node.id,
                            format!(
                                "FloatToFloat requires Scalar(F64|F32) operand, got {:?}",
                                ty.strip_secret()
                            ),
                        );
                    }
                }
                if let Some(out_ty) = &node.ty {
                    if !matches!(out_ty.strip_secret(), MetalType::Scalar(ScalarType::F64 | ScalarType::F32)) {
                        push_diag(
                            diags,
                            RuleId::V2,
                            &k.name,
                            &node.id,
                            format!(
                                "FloatToFloat output must be Scalar(F64|F32), got {:?}",
                                out_ty.strip_secret()
                            ),
                        );
                    }
                }
            }
            MetalOp::Round { val, .. } | MetalOp::Abs { val } => {
                let mut in_scalar: Option<ScalarType> = None;
                if let Some((ty, _, _)) = record_use_and_push!(val) {
                    match ty.strip_secret() {
                        MetalType::Scalar(s @ (ScalarType::F64 | ScalarType::F32)) => {
                            in_scalar = Some(*s);
                        }
                        other => {
                            push_diag(
                                diags,
                                RuleId::V2,
                                &k.name,
                                &node.id,
                                format!("Round/Abs requires Scalar(F64|F32) operand, got {other:?}"),
                            );
                        }
                    }
                }
                if let Some(out_ty) = &node.ty {
                    match out_ty.strip_secret() {
                        MetalType::Scalar(os @ (ScalarType::F64 | ScalarType::F32)) => {
                            if let Some(is) = in_scalar {
                                if is != *os {
                                    push_diag(
                                        diags,
                                        RuleId::V2,
                                        &k.name,
                                        &node.id,
                                        format!("Round/Abs precision mismatch: input {is:?} vs output {os:?}"),
                                    );
                                }
                            }
                        }
                        other => {
                            push_diag(
                                diags,
                                RuleId::V2,
                                &k.name,
                                &node.id,
                                format!("Round/Abs output must be Scalar(F64|F32), got {other:?}"),
                            );
                        }
                    }
                }
            }
            MetalOp::SignExtend { val } => {
                if let Some((ty, _, _)) = record_use_and_push!(val) {
                    if !matches!(ty.strip_secret(), MetalType::Scalar(ScalarType::I32)) {
                        push_diag(
                            diags,
                            RuleId::V2,
                            &k.name,
                            &node.id,
                            format!("SignExtend requires Scalar(I32) operand, got {:?}", ty.strip_secret()),
                        );
                    }
                }
                if let Some(out_ty) = &node.ty {
                    if !matches!(out_ty.strip_secret(), MetalType::Scalar(ScalarType::I64)) {
                        push_diag(
                            diags,
                            RuleId::V2,
                            &k.name,
                            &node.id,
                            format!("SignExtend output must be Scalar(I64), got {:?}", out_ty.strip_secret()),
                        );
                    }
                }
            }
            MetalOp::LoadVec4 { base, byte_off, space, align_bytes, async_op } => {
                let base_info = record_use_and_push!(base);
                let off_info = record_use_and_push!(byte_off);
                if k.constant_time {
                    if base_info.as_ref().is_some_and(|(_, _, s)| *s) {
                        push_diag(
                            diags,
                            RuleId::V15,
                            &k.name,
                            &node.id,
                            "secret-dependent LoadVec4 base pointer violates constant-time V15",
                        );
                    }
                    if off_info.as_ref().is_some_and(|(_, _, s)| *s) {
                        push_diag(
                            diags,
                            RuleId::V15,
                            &k.name,
                            &node.id,
                            "secret-dependent LoadVec4 byte offset violates constant-time V15",
                        );
                    }
                }
                if lower_memory_model(
                    k.target,
                    *space,
                    crate::ir::MemOrder::Relaxed,
                    crate::ir::MemScope::Device,
                )
                .is_none()
                {
                    push_diag(
                        diags,
                        RuleId::V5,
                        &k.name,
                        &node.id,
                        format!("unsupported LoadVec4 address space {space:?} on {}", k.target.as_str()),
                    );
                }
                if env.secret_mem_bases.contains(base) {
                    inferred_secret = true;
                }
                if *align_bytes < 16 {
                    push_diag(
                        diags,
                        RuleId::V14,
                        &k.name,
                        &node.id,
                        format!("LoadVec4 requires 16-byte alignment, got {align_bytes}"),
                    );
                }
                if *async_op && node.out_token.is_none() {
                    push_diag(
                        diags,
                        RuleId::V4,
                        &k.name,
                        &node.id,
                        "async LoadVec4 must bind a linear hazard token in `out_token`",
                    );
                }
                // V12: reading TMA destination before fence.proxy.async consumes its token
                if let Some(tok) = env.pending_async_proxy_smem.get(base) {
                    push_diag(
                        diags,
                        RuleId::V12,
                        &k.name,
                        &node.id,
                        format!("reading TMA destination `{base}` before `fence.proxy.async` consumes `{tok}`"),
                    );
                }
            }
            MetalOp::StoreVec4 { base, byte_off, vals, space, align_bytes } => {
                let base_info = record_use_and_push!(base);
                let off_info = record_use_and_push!(byte_off);
                if k.constant_time {
                    if base_info.as_ref().is_some_and(|(_, _, s)| *s) {
                        push_diag(
                            diags,
                            RuleId::V15,
                            &k.name,
                            &node.id,
                            "secret-dependent StoreVec4 base pointer violates constant-time V15",
                        );
                    }
                    if off_info.as_ref().is_some_and(|(_, _, s)| *s) {
                        push_diag(
                            diags,
                            RuleId::V15,
                            &k.name,
                            &node.id,
                            "secret-dependent StoreVec4 byte offset violates constant-time V15",
                        );
                    }
                }
                for v in vals {
                    if let Some((_, _, v_sec)) = record_use_and_push!(v) {
                        if v_sec {
                            env.secret_mem_bases.insert(base.clone());
                            // V15: Track secret stack slots for ZeroStackSlot cleanup
                            if matches!(space, AddrSpace::Stack) {
                                env.secret_stack_slots.insert(base.clone());
                            }
                        }
                    }
                }
                if lower_memory_model(
                    k.target,
                    *space,
                    crate::ir::MemOrder::Relaxed,
                    crate::ir::MemScope::Device,
                )
                .is_none()
                {
                    push_diag(
                        diags,
                        RuleId::V5,
                        &k.name,
                        &node.id,
                        format!("unsupported StoreVec4 address space {space:?} on {}", k.target.as_str()),
                    );
                }
                if *align_bytes < 16 {
                    push_diag(
                        diags,
                        RuleId::V14,
                        &k.name,
                        &node.id,
                        format!("StoreVec4 requires 16-byte alignment, got {align_bytes}"),
                    );
                }
                // V5: Cross-space WAR aliasing check against pending async loads
                let has_aliasing_pending_load = env.live_tokens.iter().any(|(tok_name, (tk, _))| {
                    if !matches!(tk, TokenKind::Vm { .. } | TokenKind::Lds { .. } | TokenKind::SbWr { .. }) {
                        return false;
                    }
                    let space_ok = env
                        .pending_load_spaces
                        .get(tok_name)
                        .copied()
                        .map_or(true, |ld_sp| spaces_may_alias(k.target, ld_sp, *space));
                    if !space_ok {
                        return false;
                    }
                    // V5 disjoint-bytes guard: skip if store base is proven disjoint from load base
                    if let Some(lb) = env.pending_load_bases.get(tok_name) {
                        if env.proven_disjoint_pairs.contains(&(base.clone(), lb.clone())) {
                            return false;
                        }
                    }
                    true
                });
                let base_noalias = base_info.as_ref().is_some_and(|(t, _, _)| {
                    matches!(t.strip_secret(), MetalType::Ptr { noalias: true, .. })
                });
                if has_aliasing_pending_load && !base_noalias {
                    push_diag(
                        diags,
                        RuleId::V5,
                        &k.name,
                        &node.id,
                        "WAR/cross-space aliasing hazard: StoreVec4 with pending aliasing loads requires `await` or `noalias`",
                    );
                }
                // V10: GFX11 VMEM global/flat stores increment `vscnt` and must bind `token<vs>`
                if k.target == crate::ir::TargetArch::Gfx1151
                    && matches!(space, AddrSpace::Global | AddrSpace::Flat)
                {
                    if !matches!(node.out_token, Some((_, TokenKind::Vs { .. }))) {
                        push_diag(
                            diags,
                            RuleId::V10,
                            &k.name,
                            &node.id,
                            "gfx1151 global/flat StoreVec4 must bind `token<vs>` for `s_waitcnt_vscnt` drain tracking",
                        );
                    }
                }
            }
            MetalOp::Load {
                base,
                byte_off,
                space,
                async_op,
                order,
                scope,
                align_bytes,
                claim_conflict_free,
            } => {
                let base_info = record_use_and_push!(base);
                let off_info = record_use_and_push!(byte_off);
                if k.constant_time && base_info.as_ref().is_some_and(|(_, _, s)| *s) {
                    push_diag(
                        diags,
                        RuleId::V15,
                        &k.name,
                        &node.id,
                        "secret-dependent load base pointer violates constant-time V15",
                    );
                }
                // V2: check byte offset is integer (non-float)
                if let Some((ref off_ty, _, off_sec)) = off_info {
                    if off_ty.is_float() {
                        push_diag(diags, RuleId::V2, &k.name, &node.id, "load byte_off must be integer");
                    }
                    if k.constant_time && off_sec {
                        push_diag(
                            diags,
                            RuleId::V15,
                            &k.name,
                            &node.id,
                            "secret-dependent load address offset violates constant-time V15",
                        );
                    }
                }
                // V5: memory model table check
                if lower_memory_model(k.target, *space, *order, *scope).is_none() {
                    push_diag(
                        diags,
                        RuleId::V5,
                        &k.name,
                        &node.id,
                        format!("unsupported memory ordering ({space:?}, {order:?}, {scope:?}) on {}", k.target.as_str()),
                    );
                }
                // V14: opcode alignment & optional bank-conflict check
                if *align_bytes < spec.required_align_bytes {
                    push_diag(
                        diags,
                        RuleId::V14,
                        &k.name,
                        &node.id,
                        format!(
                            "load align_bytes ({align_bytes}) < required {} for `{}`",
                            spec.required_align_bytes, spec.mnemonic
                        ),
                    );
                }
                if *claim_conflict_free && matches!(space, AddrSpace::Lds | AddrSpace::Shared) {
                    if let Some((ref base_ty, _, _)) = base_info {
                        if let MetalType::Ptr { layout: Some(lay), elem, .. } = base_ty.strip_secret() {
                            if let Ok(()) = lay.validate() {
                                let eb = elem.byte_size().max(1) as u64;
                                let lanes = machine.wave_size.min(32) as u64;
                                let mut addrs = Vec::with_capacity(lanes as usize);
                                for lane in 0..lanes {
                                    let r = lane % lay.shape[0];
                                    let c = if lay.shape.len() > 1 { (lane / lay.shape[0]) % lay.shape[1] } else { 0 };
                                    let coords: Vec<u64> = if lay.shape.len() == 1 { vec![r] } else { vec![r, c] };
                                    if let Ok(off) = lay.eval_offset(&coords) {
                                        addrs.push(off * eb);
                                    }
                                }
                                let rep = verify_phase_bank_conflicts_wide(
                                    &addrs,
                                    eb as u32,
                                    machine.lds_banks,
                                    machine.bank_bytes,
                                    machine.phase_lanes(eb as u32),
                                );
                                if !rep.conflict_free {
                                    push_diag(
                                        diags,
                                        RuleId::V14,
                                        &k.name,
                                        &node.id,
                                        format!(
                                            "claimed bank-conflict-free LDS/SMEM load has {}-way bank conflict",
                                            rep.max_way_conflict
                                        ),
                                    );
                                }
                            }
                        }
                    }
                }
                // V15: memory-taint propagation (loading from secret-tainted base inherits secret!)
                if env.secret_mem_bases.contains(base) {
                    inferred_secret = true;
                }
                // V4: async load must produce an async token
                if *async_op && node.out_token.is_none() {
                    push_diag(
                        diags,
                        RuleId::V4,
                        &k.name,
                        &node.id,
                        "async load must bind a linear hazard token in `out_token`",
                    );
                }
                // V12: reading TMA destination before fence.proxy.async consumes its token
                if let Some(tok) = env.pending_async_proxy_smem.get(base) {
                    push_diag(
                        diags,
                        RuleId::V12,
                        &k.name,
                        &node.id,
                        format!("reading TMA destination `{base}` before `fence.proxy.async` consumes `{tok}`"),
                    );
                }
            }
            MetalOp::Store {
                base,
                byte_off,
                val,
                space,
                order,
                scope,
                align_bytes,
                lane_injective,
            } => {
                let base_info = record_use_and_push!(base);
                let off_info = record_use_and_push!(byte_off);
                let val_info = record_use_and_push!(val);
                if k.constant_time && base_info.as_ref().is_some_and(|(_, _, s)| *s) {
                    push_diag(
                        diags,
                        RuleId::V15,
                        &k.name,
                        &node.id,
                        "secret-dependent store base pointer violates constant-time V15",
                    );
                }
                if let Some((_, _, off_sec)) = off_info {
                    if k.constant_time && off_sec {
                        push_diag(
                            diags,
                            RuleId::V15,
                            &k.name,
                            &node.id,
                            "secret-dependent store address offset violates constant-time V15",
                        );
                    }
                }
                if let Some((_, _, val_sec)) = val_info {
                    if val_sec {
                        // Store-to-load secret taint tracking (`V15`)
                        env.secret_mem_bases.insert(base.clone());
                        // V15: Track secret stack slots for ZeroStackSlot cleanup
                        if matches!(space, AddrSpace::Stack) {
                            env.secret_stack_slots.insert(base.clone());
                        }
                    }
                }
                if lower_memory_model(k.target, *space, *order, *scope).is_none() {
                    push_diag(
                        diags,
                        RuleId::V5,
                        &k.name,
                        &node.id,
                        format!("unsupported store memory ordering ({space:?}, {order:?}, {scope:?})"),
                    );
                }
                if *align_bytes < spec.required_align_bytes {
                    push_diag(
                        diags,
                        RuleId::V14,
                        &k.name,
                        &node.id,
                        format!("store align_bytes ({align_bytes}) < required {}", spec.required_align_bytes),
                    );
                }
                // V5: Check pending load aliasing (cross-space alias table) + intra-wave lane injectivity
                let has_pending_load = env.live_tokens.iter().any(|(tok_name, (tk, _))| {
                    if !matches!(tk, TokenKind::Vm { .. } | TokenKind::Lds { .. } | TokenKind::SbWr { .. }) {
                        return false;
                    }
                    let space_ok = env
                        .pending_load_spaces
                        .get(tok_name)
                        .copied()
                        .map_or(true, |ld_sp| spaces_may_alias(k.target, ld_sp, *space));
                    if !space_ok {
                        return false;
                    }
                    // V5 disjoint-bytes guard: skip if store base is proven disjoint from load base
                    if let Some(lb) = env.pending_load_bases.get(tok_name) {
                        if env.proven_disjoint_pairs.contains(&(base.clone(), lb.clone())) {
                            return false;
                        }
                    }
                    true
                });
                let base_noalias = base_info.as_ref().is_some_and(|(t, _, _)| {
                    matches!(t.strip_secret(), MetalType::Ptr { noalias: true, .. })
                });
                if has_pending_load && (!base_noalias || (k.target.is_gpu() && !*lane_injective)) {
                    push_diag(
                        diags,
                        RuleId::V5,
                        &k.name,
                        &node.id,
                        "WAR/intra-wave aliasing hazard: store with pending loads requires `await` or (`noalias` + `lane_injective`)",
                    );
                }
                // GFX11 VMEM global/flat stores increment `vscnt` and MUST bind `token<vs>` so `V10`
                // guarantees `s_waitcnt_vscnt null, 0` before barriers, release fences, and `s_endpgm`.
                if k.target == crate::ir::TargetArch::Gfx1151
                    && matches!(space, AddrSpace::Global | AddrSpace::Flat)
                {
                    if !matches!(node.out_token, Some((_, TokenKind::Vs { .. }))) {
                        push_diag(
                            diags,
                            RuleId::V10,
                            &k.name,
                            &node.id,
                            "gfx1151 global/flat store must bind `token<vs>` for `s_waitcnt_vscnt` drain tracking",
                        );
                    }
                }
            }
            MetalOp::Await { tokens } => {
                // Remove all awaited tokens first so order inside `tokens` never causes spurious V4 failures
                let had_smem = env.live_tokens.values().any(|(tk, _)| matches!(tk, TokenKind::Smem));
                let had_lds = env.live_tokens.values().any(|(tk, _)| matches!(tk, TokenKind::Lds { .. }));
                let mut drained_lds = false;
                let mut drained_smem = false;
                for t in tokens {
                    if let Some((tk, guarded)) = env.live_tokens.remove(t) {
                        env.pending_load_spaces.remove(t);
                        env.pending_load_bases.remove(t);
                        env.pending_src_reads.retain(|_, tok| tok != t);
                        if let Some(g) = guarded {
                            env.pending_vals.remove(&g);
                        }
                        if matches!(tk, TokenKind::Lds { .. }) {
                            drained_lds = true;
                        }
                        if matches!(tk, TokenKind::Smem) {
                            drained_smem = true;
                        }
                    } else {
                        push_diag(
                            diags,
                            RuleId::V4,
                            &k.name,
                            &node.id,
                            format!("await on unknown or already-consumed token `{t}`"),
                        );
                    }
                }
                if k.target == crate::ir::TargetArch::Gfx1151 && had_smem && had_lds && (drained_lds || drained_smem) {
                    let lgkm_still_live = env
                        .live_tokens
                        .values()
                        .any(|(rem, _)| matches!(rem, TokenKind::Smem | TokenKind::Lds { .. }));
                    if lgkm_still_live {
                        push_diag(
                            diags,
                            RuleId::V4,
                            &k.name,
                            &node.id,
                            "gfx1151 partial lgkmcnt await while both SMEM and LDS tokens are live requires draining all SMEM and LDS tokens together (`lgkmcnt(0)`)",
                        );
                    }
                }
            }
            MetalOp::Fence { scope, order } => {
                if lower_memory_model(k.target, AddrSpace::Global, *order, *scope).is_none() {
                    push_diag(
                        diags,
                        RuleId::V5,
                        &k.name,
                        &node.id,
                        format!(
                            "unsupported fence ordering ({order:?}, {scope:?}) on {}",
                            k.target.as_str()
                        ),
                    );
                }
                // GFX11 release fence at wg+ scope requires `vscnt == 0`
                if k.target == crate::ir::TargetArch::Gfx1151
                    && matches!(order, crate::ir::MemOrder::Release | crate::ir::MemOrder::AcqRel | crate::ir::MemOrder::SeqCst)
                    && matches!(scope, crate::ir::MemScope::Wg | crate::ir::MemScope::Device | crate::ir::MemScope::System)
                {
                    let has_vs = env.live_tokens.values().any(|(tk, _)| matches!(tk, TokenKind::Vs { .. }));
                    if has_vs {
                        push_diag(
                            diags,
                            RuleId::V10,
                            &k.name,
                            &node.id,
                            "gfx1151 release/acq_rel/seq_cst fence requires draining all `token<vs>` (`s_waitcnt_vscnt 0`) first",
                        );
                    }
                }
            }
            MetalOp::FenceProxyAsync { tokens } => {
                for t in tokens {
                    match env.live_tokens.remove(t) {
                        Some((TokenKind::AsyncProxy, g)) => {
                            if let Some(gv) = g {
                                env.pending_vals.remove(&gv);
                            }
                            // V12: Clear pending async proxy smem tracking
                            env.pending_async_proxy_smem.retain(|_, tok| tok != t);
                        }
                        Some((other, _)) => {
                            push_diag(
                                diags,
                                RuleId::V12,
                                &k.name,
                                &node.id,
                                format!("fence.proxy.async expected token<async_proxy>, got {other:?}"),
                            );
                        }
                        None => {
                            push_diag(
                                diags,
                                RuleId::V12,
                                &k.name,
                                &node.id,
                                format!("fence.proxy.async on unknown token `{t}`"),
                            );
                        }
                    }
                }
            }
            MetalOp::Barrier { scope, bar_id, participants } => {
                if *scope == crate::ir::MemScope::Wg && env.in_mask_depth > 0 {
                    // Divergent `barrier(wg)` deadlocks unless named split barrier with explicit participants
                    if bar_id.is_none() || participants.is_none() {
                        push_diag(
                            diags,
                            RuleId::V6,
                            &k.name,
                            &node.id,
                            "divergent barrier(wg) inside `mask` deadlocks SIMT waves; requires WG-uniform control or typed split barrier `(bar_id, participants)`",
                        );
                    }
                }
                if k.target == crate::ir::TargetArch::Gfx1151 && *scope == crate::ir::MemScope::Wg {
                    let has_vs = env.live_tokens.values().any(|(tk, _)| matches!(tk, TokenKind::Vs { .. }));
                    if has_vs {
                        push_diag(
                            diags,
                            RuleId::V10,
                            &k.name,
                            &node.id,
                            "gfx1151 barrier(wg) requires awaiting pending `token<vs>` (`s_waitcnt_vscnt 0`)",
                        );
                    }
                }
            }
            MetalOp::TmaLoad { src, dst_smem, mbar_id, tx_bytes, phase } => {
                record_use_and_push!(src);
                record_use_and_push!(dst_smem);
                env.required_features.insert("tma".into());
                if !machine.has_feature("tma") {
                    push_diag(diags, RuleId::V13, &k.name, &node.id, "TMA load requires `tma` feature in MachineFile");
                }
                if *mbar_id > 7 || *tx_bytes == 0 || *tx_bytes % 16 != 0 {
                    push_diag(
                        diags,
                        RuleId::V12,
                        &k.name,
                        &node.id,
                        format!("invalid TMA mbarrier id={mbar_id} or unaligned tx_bytes={tx_bytes} (must be 16B-aligned > 0)"),
                    );
                }
                // V12: mbarrier phase parity check
                if *phase > 1 {
                    push_diag(
                        diags,
                        RuleId::V12,
                        &k.name,
                        &node.id,
                        format!("TMA mbarrier phase must be parity bit 0 or 1, got {phase}"),
                    );
                }
                if let Some(&prev_phase) = env.mbar_last_phase.get(mbar_id) {
                    if prev_phase == *phase {
                        push_diag(
                            diags,
                            RuleId::V12,
                            &k.name,
                            &node.id,
                            format!("TMA mbarrier {mbar_id} reused same phase parity {phase} without flipping (phase ^ 1)"),
                        );
                    }
                }
                env.mbar_last_phase.insert(*mbar_id, *phase);
                // V12: Track pending async proxy tokens
                if let Some((tok_name, TokenKind::AsyncProxy)) = &node.out_token {
                    env.pending_async_proxy_smem.insert(dst_smem.clone(), tok_name.clone());
                }
                if !matches!(node.out_token, Some((_, TokenKind::Mbar { .. } | TokenKind::AsyncProxy))) {
                    push_diag(diags, RuleId::V12, &k.name, &node.id, "TMA load must bind `token<mbar>` or `token<async_proxy>`");
                }
            }
            MetalOp::Tcgen05Mma { a, b, acc_tmem } => {
                record_use_and_push!(a);
                record_use_and_push!(b);
                record_use_and_push!(acc_tmem);
                env.required_features.insert("tcgen05".into());
                if env.in_mask_depth > 0 && !node.wave_uniform_effect {
                    push_diag(
                        diags,
                        RuleId::V6,
                        &k.name,
                        &node.id,
                        "divergent `tcgen05.mma` inside `mask` requires wave/CTA-uniform control flow",
                    );
                }
                if !machine.has_feature("tcgen05") {
                    push_diag(
                        diags,
                        RuleId::V13,
                        &k.name,
                        &node.id,
                        format!(
                            "tcgen05.mma is unsupported on `{}` (available only on sm_100a datacenter Blackwell, NOT sm_120)",
                            machine.node
                        ),
                    );
                }
            }
            MetalOp::TmemAlloc { cols } => {
                env.required_features.insert("tmem".into());
                if !machine.has_feature("tmem") || *cols == 0 {
                    push_diag(
                        diags,
                        RuleId::V13,
                        &k.name,
                        &node.id,
                        format!(
                            "tmem.alloc(cols={cols}) rejected on `{}` (requires sm_100a `tmem` feature and cols > 0)",
                            machine.node
                        ),
                    );
                }
                if !matches!(node.out_token, Some((_, TokenKind::TmemAlloc { .. }))) {
                    push_diag(
                        diags,
                        RuleId::V13,
                        &k.name,
                        &node.id,
                        "tmem.alloc must bind a linear `token<tmem_alloc>` capability",
                    );
                }
            }
            MetalOp::TmemDealloc { alloc_tok } => {
                match env.live_tokens.remove(alloc_tok) {
                    Some((TokenKind::TmemAlloc { .. }, _)) => {}
                    _ => push_diag(
                        diags,
                        RuleId::V13,
                        &k.name,
                        &node.id,
                        format!("tmem.dealloc requires live `token<tmem_alloc>` `{alloc_tok}`"),
                    ),
                }
            }
            MetalOp::MmaSync { a, b, c } => {
                record_use_and_push!(a);
                record_use_and_push!(b);
                record_use_and_push!(c);
                env.required_features.insert("mma_sync".into());
                if env.in_mask_depth > 0 && !node.wave_uniform_effect {
                    push_diag(
                        diags,
                        RuleId::V6,
                        &k.name,
                        &node.id,
                        "divergent `mma.sync` inside `mask` requires wave-uniform control flow",
                    );
                }
                if !machine.has_feature("mma_sync") {
                    push_diag(diags, RuleId::V13, &k.name, &node.id, "mma.sync requires `mma_sync` feature");
                }
            }
            MetalOp::Wmma { a, b, c } => {
                record_use_and_push!(a);
                record_use_and_push!(b);
                record_use_and_push!(c);
                env.required_features.insert("wmma_f16".into());
                if env.in_mask_depth > 0 && !node.wave_uniform_effect {
                    push_diag(
                        diags,
                        RuleId::V6,
                        &k.name,
                        &node.id,
                        "divergent `wmma` inside `mask` requires wave-uniform control flow",
                    );
                }
                if !machine.has_feature("wmma_f16") {
                    push_diag(diags, RuleId::V13, &k.name, &node.id, "WMMA requires `wmma_f16` feature");
                }
            }
            MetalOp::AqlReserveSlot { .. } => {
                if !matches!(node.out_token, Some((_, TokenKind::AqlSlot { .. }))) {
                    push_diag(diags, RuleId::V11, &k.name, &node.id, "aql.reserve_slot must emit `token<aql_slot>`");
                }
            }
            MetalOp::AqlWritePayload { queue, ticket, slot_tok } => {
                match env.live_tokens.remove(slot_tok) {
                    Some((TokenKind::AqlSlot { queue: q, ticket: t }, _)) if &q == queue && t == *ticket => {}
                    _ => push_diag(
                        diags,
                        RuleId::V11,
                        &k.name,
                        &node.id,
                        format!("aql.write_payload requires matching `token<aql_slot({queue}, {ticket})>`"),
                    ),
                }
                if !matches!(node.out_token, Some((_, TokenKind::AqlBody { .. }))) {
                    push_diag(diags, RuleId::V11, &k.name, &node.id, "aql.write_payload must emit `token<aql_body>`");
                }
            }
            MetalOp::AqlPublishHeader32 { queue, ticket, body_tok } => {
                match env.live_tokens.remove(body_tok) {
                    Some((TokenKind::AqlBody { queue: q, ticket: t }, _)) if &q == queue && t == *ticket => {}
                    _ => push_diag(
                        diags,
                        RuleId::V11,
                        &k.name,
                        &node.id,
                        format!("aql.publish_header (32b Release) requires matching `token<aql_body({queue}, {ticket})>`"),
                    ),
                }
                if !matches!(node.out_token, Some((_, TokenKind::AqlPub { .. }))) {
                    push_diag(diags, RuleId::V11, &k.name, &node.id, "aql.publish_header must emit `token<aql_pub>`");
                }
            }
            MetalOp::DoorbellRing64 { queue, ticket, pub_tok, new_wptr } => {
                record_use_and_push!(new_wptr);
                match env.live_tokens.remove(pub_tok) {
                    Some((TokenKind::AqlPub { queue: q, ticket: t }, _)) if &q == queue && t == *ticket => {}
                    _ => push_diag(
                        diags,
                        RuleId::V11,
                        &k.name,
                        &node.id,
                        format!("doorbell.ring requires matching `token<aql_pub({queue}, {ticket})>` (header publish must precede doorbell)"),
                    ),
                }
            }
            MetalOp::ViewCoherent { src, src_res, dst_res } => {
                record_use_and_push!(src);
                if !machine.supports_zero_copy(src_res, dst_res) {
                    push_diag(
                        diags,
                        RuleId::V13,
                        &k.name,
                        &node.id,
                        format!(
                            "view_coherent({} -> {}) rejected: MachineFile `{}` does not prove zero_copy interconnect",
                            src_res.domain_key(),
                            dst_res.domain_key(),
                            machine.node
                        ),
                    );
                }
            }
            MetalOp::TransferDma { src, .. } => {
                record_use_and_push!(src);
            }
            MetalOp::Call { args, .. } => {
                for a in args {
                    record_use_and_push!(a);
                }
                let passes_wide_ymm = operand_infos
                    .iter()
                    .any(|(_, ty, cls, _)| matches!(cls, RegClass::Ymm | RegClass::Zmm) || ty.byte_size() >= 32);
                if k.target == crate::ir::TargetArch::X86_64 {
                    if k.no_frame {
                        push_diag(
                            diags,
                            RuleId::V7,
                            &k.name,
                            &node.id,
                            "`no_frame = true` forbids `call` without explicit 8-mod-16 RSP alignment frame",
                        );
                    }
                    // V7: Caller-saved pinned registers cannot remain live across a SysV64 `call`
                    for (val_id, slots) in &env.val_pins {
                        if let Some(cs_slot) = slots.iter().find(|s| is_sysv64_caller_saved_slot(s)) {
                            let used_after = block_reads_ssa(&nodes[node_idx + 1..], val_id);
                            if used_after {
                                push_diag(
                                    diags,
                                    RuleId::V7,
                                    &k.name,
                                    &node.id,
                                    format!(
                                        "caller-saved pinned register `{cs_slot}` (`{val_id}`) is clobbered across SysV64 `call` and read afterward"
                                    ),
                                );
                            }
                        }
                    }
                    if env.avx_state == AvxState::Dirty && !passes_wide_ymm {
                        push_diag(
                            diags,
                            RuleId::V8,
                            &k.name,
                            &node.id,
                            "avx_upper_dirty is Dirty across scalar external `call`: emit `vzeroupper` first",
                        );
                    }
                }
            }
            MetalOp::If { cond, then_body, else_body } => {
                if let Some((_, c_cls, c_sec)) = record_use_and_push!(cond) {
                    if k.target.is_gpu() && c_cls == RegClass::Vgpr {
                        push_diag(
                            diags,
                            RuleId::V6,
                            &k.name,
                            &node.id,
                            "divergent `vgpr` condition in `if`: use `mask(...)` for divergent SIMT control flow",
                        );
                    }
                    if k.constant_time && c_sec {
                        push_diag(diags, RuleId::V15, &k.name, &node.id, "secret-dependent `if` branch violates V15");
                    }
                }
                // V5: If condition is a DisjointBytes proof, propagate disjoint pairs ONLY into `then_env`
                let mut then_env = env.clone();
                let mut else_env = env.clone();
                if let Some((a, b)) = env.disjoint_preds.get(cond) {
                    then_env.proven_disjoint_pairs.insert((a.clone(), b.clone()));
                    then_env.proven_disjoint_pairs.insert((b.clone(), a.clone()));
                }
                verify_block(k, machine, post_isel, then_body, &mut then_env, diags);
                verify_block(k, machine, post_isel, else_body, &mut else_env, diags);
                if then_env.token_keys() != else_env.token_keys() {
                    push_diag(
                        diags,
                        RuleId::V6,
                        &k.name,
                        &node.id,
                        format!(
                            "mismatched live tokens at `if`/`else` join: then={:?} vs else={:?}",
                            then_env.token_keys(),
                            else_env.token_keys()
                        ),
                    );
                }
                env.live_tokens = then_env.live_tokens;
                env.pending_vals = then_env.pending_vals;
                env.pending_load_spaces = then_env.pending_load_spaces;
                // Only preserve a pending load's base pointer if both branches agree on it
                env.pending_load_bases = then_env
                    .pending_load_bases
                    .into_iter()
                    .filter(|(k_tok, b)| else_env.pending_load_bases.get(k_tok) == Some(b))
                    .collect();
                env.pending_src_reads = then_env.pending_src_reads;
                env.pending_src_reads.extend(else_env.pending_src_reads);
                env.pending_async_proxy_smem = then_env.pending_async_proxy_smem;
                env.pending_async_proxy_smem.extend(else_env.pending_async_proxy_smem);
                env.live_hw_state.clear();
                if then_env.avx_state == AvxState::Dirty || else_env.avx_state == AvxState::Dirty {
                    env.avx_state = AvxState::Dirty;
                }
                env.vgpr_used = env.vgpr_used.max(then_env.vgpr_used).max(else_env.vgpr_used);
                env.sgpr_used = env.sgpr_used.max(then_env.sgpr_used).max(else_env.sgpr_used);
                env.required_features.extend(then_env.required_features);
                env.required_features.extend(else_env.required_features);
                env.secret_mem_bases.extend(then_env.secret_mem_bases);
                env.secret_mem_bases.extend(else_env.secret_mem_bases);
                // V15: A secret stack slot is only considered zeroed if zeroed on BOTH branches
                env.secret_stack_slots = then_env
                    .secret_stack_slots
                    .union(&else_env.secret_stack_slots)
                    .cloned()
                    .collect();
                continue;
            }
            MetalOp::Mask { cond, body, else_body } => {
                if let Some((_, _, c_sec)) = record_use_and_push!(cond) {
                    if k.constant_time && c_sec {
                        push_diag(diags, RuleId::V15, &k.name, &node.id, "secret-dependent `mask` condition violates V15");
                    }
                }
                let pre_tokens = env.token_keys();
                let mut m_env = env.clone();
                m_env.in_mask_depth += 1;
                verify_block(k, machine, post_isel, body, &mut m_env, diags);
                if !else_body.is_empty() {
                    let mut e_env = env.clone();
                    e_env.in_mask_depth += 1;
                    verify_block(k, machine, post_isel, else_body, &mut e_env, diags);
                    if m_env.token_keys() != e_env.token_keys() {
                        push_diag(
                            diags,
                            RuleId::V6,
                            &k.name,
                            &node.id,
                            "mismatched live tokens between `mask` and `else` arms",
                        );
                    }
                    if e_env.avx_state == AvxState::Dirty {
                        env.avx_state = AvxState::Dirty;
                    }
                    env.vgpr_used = env.vgpr_used.max(e_env.vgpr_used);
                    env.sgpr_used = env.sgpr_used.max(e_env.sgpr_used);
                    env.required_features.extend(e_env.required_features);
                    env.secret_mem_bases.extend(e_env.secret_mem_bases);
                    env.secret_stack_slots.extend(e_env.secret_stack_slots);
                }
                if m_env.token_keys() != pre_tokens {
                    push_diag(
                        diags,
                        RuleId::V6,
                        &k.name,
                        &node.id,
                        format!(
                            "tokens created or consumed unevenly inside `mask` block: before={pre_tokens:?}, after={:?}",
                            m_env.token_keys()
                        ),
                    );
                }
                if m_env.avx_state == AvxState::Dirty {
                    env.avx_state = AvxState::Dirty;
                }
                env.vgpr_used = env.vgpr_used.max(m_env.vgpr_used);
                env.sgpr_used = env.sgpr_used.max(m_env.sgpr_used);
                env.required_features.extend(m_env.required_features);
                env.secret_mem_bases.extend(m_env.secret_mem_bases);
                env.secret_stack_slots.extend(m_env.secret_stack_slots);
                continue;
            }
            MetalOp::Loop { cond, iter_tokens, exit_tokens, body } => {
                if let Some((_, c_cls, c_sec)) = record_use_and_push!(cond) {
                    if k.target.is_gpu() && c_cls == RegClass::Vgpr {
                        push_diag(
                            diags,
                            RuleId::V6,
                            &k.name,
                            &node.id,
                            "divergent `vgpr` condition in `loop`: use `while.mask(...)` for divergent SIMT loops",
                        );
                    }
                    if k.constant_time && c_sec {
                        push_diag(diags, RuleId::V15, &k.name, &node.id, "secret-dependent `loop` bound violates V15");
                    }
                }
                let expected_iter: BTreeSet<String> = iter_tokens.iter().cloned().collect();
                for it in &expected_iter {
                    if !env.live_tokens.contains_key(it) {
                        push_diag(
                            diags,
                            RuleId::V6,
                            &k.name,
                            &node.id,
                            format!("loop `iter_tokens` references non-live token `{it}`"),
                        );
                    }
                }
                let pre_tokens = env.token_keys();
                let mut l_env = env.clone();
                l_env.in_loop_depth += 1;
                l_env.loop_iter_tokens = Some(pre_tokens.clone());
                verify_block(k, machine, post_isel, body, &mut l_env, diags);
                if l_env.token_keys() != pre_tokens {
                    push_diag(
                        diags,
                        RuleId::V6,
                        &k.name,
                        &node.id,
                        format!(
                            "loop back-edge token invariant violated: entry={pre_tokens:?} != backedge={:?}",
                            l_env.token_keys()
                        ),
                    );
                }
                if !exit_tokens.is_empty() {
                    let expected_exit: BTreeSet<String> = exit_tokens.iter().cloned().collect();
                    for et in &expected_exit {
                        if !l_env.live_tokens.contains_key(et) {
                            push_diag(
                                diags,
                                RuleId::V6,
                                &k.name,
                                &node.id,
                                format!("loop `exit_tokens` references non-live token `{et}` at loop exit"),
                            );
                        }
                    }
                    if expected_exit != pre_tokens {
                        push_diag(
                            diags,
                            RuleId::V6,
                            &k.name,
                            &node.id,
                            format!(
                                "loop `exit_tokens` {expected_exit:?} must match zero-trip/back-edge token set {pre_tokens:?}"
                            ),
                        );
                    }
                }
                env.live_hw_state.clear();
                if l_env.avx_state == AvxState::Dirty {
                    env.avx_state = AvxState::Dirty;
                }
                env.vgpr_used = env.vgpr_used.max(l_env.vgpr_used);
                env.sgpr_used = env.sgpr_used.max(l_env.sgpr_used);
                env.required_features.extend(l_env.required_features);
                env.secret_mem_bases.extend(l_env.secret_mem_bases);
                env.secret_stack_slots.extend(l_env.secret_stack_slots);
                continue;
            }
            MetalOp::CountedLoop { iv_id, start, end, step, carries, body } => {
                if *step == 0 {
                    push_diag(
                        diags,
                        RuleId::V9,
                        &k.name,
                        &node.id,
                        "CountedLoop step must be non-zero",
                    );
                }
                if let Some((ty, cls, sec)) = record_use_and_push!(start) {
                    if !matches!(ty.strip_secret(), MetalType::Scalar(ScalarType::I64 | ScalarType::I32)) {
                        push_diag(
                            diags,
                            RuleId::V2,
                            &k.name,
                            &node.id,
                            format!("CountedLoop start must be Scalar(I64|I32), got {:?}", ty.strip_secret()),
                        );
                    }
                    if k.target.is_gpu() && cls == RegClass::Vgpr {
                        push_diag(
                            diags,
                            RuleId::V6,
                            &k.name,
                            &node.id,
                            "divergent `vgpr` CountedLoop start bound on GPU violates V6 (must be wave-uniform)",
                        );
                    }
                    if k.constant_time && sec {
                        push_diag(diags, RuleId::V15, &k.name, &node.id, "secret-dependent CountedLoop start violates V15");
                    }
                }
                if let Some((ty, cls, sec)) = record_use_and_push!(end) {
                    if !matches!(ty.strip_secret(), MetalType::Scalar(ScalarType::I64 | ScalarType::I32)) {
                        push_diag(
                            diags,
                            RuleId::V2,
                            &k.name,
                            &node.id,
                            format!("CountedLoop end must be Scalar(I64|I32), got {:?}", ty.strip_secret()),
                        );
                    }
                    if k.target.is_gpu() && cls == RegClass::Vgpr {
                        push_diag(
                            diags,
                            RuleId::V6,
                            &k.name,
                            &node.id,
                            "divergent `vgpr` CountedLoop end bound on GPU violates V6 (must be wave-uniform)",
                        );
                    }
                    if k.constant_time && sec {
                        push_diag(diags, RuleId::V15, &k.name, &node.id, "secret-dependent CountedLoop end violates V15");
                    }
                }
                let mut l_env = env.clone();
                l_env.in_loop_depth += 1;
                let iv_cls = if k.target.is_gpu() { RegClass::Vgpr } else { RegClass::Gp };
                l_env.vals.insert(iv_id.clone(), (MetalType::Scalar(ScalarType::I64), iv_cls, false));
                for c in carries {
                    if !matches!(c.ty, MetalType::Scalar(ScalarType::I64 | ScalarType::F64 | ScalarType::F32)) {
                        push_diag(
                            diags,
                            RuleId::V2,
                            &k.name,
                            &node.id,
                            format!("CountedLoop carry `{}` must be plain Scalar(I64|F64|F32), got {:?}", c.phi_id, c.ty),
                        );
                    }
                    if let Some((ity, _, isec)) = record_use_and_push!(&c.init_id) {
                        if ity.strip_secret() != c.ty.strip_secret() {
                            push_diag(
                                diags,
                                RuleId::V2,
                                &k.name,
                                &node.id,
                                format!(
                                    "CountedLoop carry `{}` init `{}` type {:?} != {:?}",
                                    c.phi_id,
                                    c.init_id,
                                    ity.strip_secret(),
                                    c.ty.strip_secret()
                                ),
                            );
                        }
                        if isec || c.ty.is_secret() {
                            push_diag(
                                diags,
                                RuleId::V15,
                                &k.name,
                                &node.id,
                                format!("CountedLoop carry `{}` cannot be Secret", c.phi_id),
                            );
                        }
                    }
                    let cls = if k.target.is_gpu() {
                        RegClass::Vgpr
                    } else if matches!(c.ty, MetalType::Scalar(ScalarType::F64 | ScalarType::F32)) {
                        RegClass::Xmm
                    } else {
                        RegClass::Gp
                    };
                    if l_env.vals.contains_key(&c.phi_id) {
                        push_diag(
                            diags,
                            RuleId::V1,
                            &k.name,
                            &node.id,
                            format!("duplicate SSA definition for CountedLoop carry `{}`", c.phi_id),
                        );
                    } else {
                        l_env.vals.insert(c.phi_id.clone(), (c.ty.clone(), cls, false));
                    }
                }
                let pre_tokens = env.token_keys();
                l_env.loop_iter_tokens = Some(pre_tokens.clone());
                verify_block(k, machine, post_isel, body, &mut l_env, diags);
                if l_env.token_keys() != pre_tokens {
                    push_diag(
                        diags,
                        RuleId::V6,
                        &k.name,
                        &node.id,
                        format!(
                            "CountedLoop back-edge token invariant violated: entry={pre_tokens:?} != backedge={:?}",
                            l_env.token_keys()
                        ),
                    );
                }
                for c in carries {
                    match l_env.vals.get(&c.next_id) {
                        None => push_diag(
                            diags,
                            RuleId::V1,
                            &k.name,
                            &node.id,
                            format!("CountedLoop carry `{}` references undefined next value `{}`", c.phi_id, c.next_id),
                        ),
                        Some((nty, _, nsec)) => {
                            if nty.strip_secret() != c.ty.strip_secret() {
                                push_diag(
                                    diags,
                                    RuleId::V2,
                                    &k.name,
                                    &node.id,
                                    format!(
                                        "CountedLoop carry `{}` next `{}` type {:?} != {:?}",
                                        c.phi_id,
                                        c.next_id,
                                        nty.strip_secret(),
                                        c.ty.strip_secret()
                                    ),
                                );
                            }
                            if *nsec {
                                push_diag(
                                    diags,
                                    RuleId::V15,
                                    &k.name,
                                    &node.id,
                                    format!("CountedLoop carry `{}` next `{}` cannot be Secret", c.phi_id, c.next_id),
                                );
                            }
                        }
                    }
                    let cls = if k.target.is_gpu() {
                        RegClass::Vgpr
                    } else if matches!(c.ty, MetalType::Scalar(ScalarType::F64 | ScalarType::F32)) {
                        RegClass::Xmm
                    } else {
                        RegClass::Gp
                    };
                    if env.vals.contains_key(&c.phi_id) {
                        push_diag(
                            diags,
                            RuleId::V1,
                            &k.name,
                            &node.id,
                            format!("duplicate SSA definition for CountedLoop carry `{}`", c.phi_id),
                        );
                    } else {
                        env.vals.insert(c.phi_id.clone(), (c.ty.clone(), cls, false));
                    }
                }
                if l_env.avx_state == AvxState::Dirty {
                    env.avx_state = AvxState::Dirty;
                }
                env.vgpr_used = env.vgpr_used.max(l_env.vgpr_used);
                env.sgpr_used = env.sgpr_used.max(l_env.sgpr_used);
                env.required_features.extend(l_env.required_features);
                env.secret_mem_bases.extend(l_env.secret_mem_bases);
                env.secret_stack_slots.extend(l_env.secret_stack_slots);
                continue;
            }
            MetalOp::WhileMask { cond, body } => {
                if let Some((_, _, c_sec)) = record_use_and_push!(cond) {
                    if k.constant_time && c_sec {
                        push_diag(diags, RuleId::V15, &k.name, &node.id, "secret-dependent `while.mask` violates V15");
                    }
                }
                let pre_tokens = env.token_keys();
                let mut w_env = env.clone();
                w_env.in_mask_depth += 1;
                w_env.in_loop_depth += 1;
                w_env.loop_iter_tokens = Some(pre_tokens.clone());
                verify_block(k, machine, post_isel, body, &mut w_env, diags);
                if w_env.token_keys() != pre_tokens {
                    push_diag(
                        diags,
                        RuleId::V6,
                        &k.name,
                        &node.id,
                        "while.mask back-edge token invariant violated",
                    );
                }
                if w_env.avx_state == AvxState::Dirty {
                    env.avx_state = AvxState::Dirty;
                }
                env.vgpr_used = env.vgpr_used.max(w_env.vgpr_used);
                env.sgpr_used = env.sgpr_used.max(w_env.sgpr_used);
                env.required_features.extend(w_env.required_features);
                env.secret_mem_bases.extend(w_env.secret_mem_bases);
                env.secret_stack_slots.extend(w_env.secret_stack_slots);
                continue;
            }
            MetalOp::Break | MetalOp::Continue => {
                if env.in_mask_depth > 0 && k.target.is_gpu() {
                    push_diag(
                        diags,
                        RuleId::V6,
                        &k.name,
                        &node.id,
                        "`break`/`continue` inside `mask` corrupts SIMT EXEC mask restoration",
                    );
                }
                if let Some(expected) = &env.loop_iter_tokens {
                    if &env.token_keys() != expected {
                        push_diag(
                            diags,
                            RuleId::V6,
                            &k.name,
                            &node.id,
                            format!(
                                "`break`/`continue` leaks/mismatches loop tokens: cur={:?} != expected={expected:?}",
                                env.token_keys()
                            ),
                        );
                    }
                }
                continue;
            }
            MetalOp::Return { value } => {
                if env.in_mask_depth > 0 && k.target.is_gpu() {
                    push_diag(
                        diags,
                        RuleId::V6,
                        &k.name,
                        &node.id,
                        "`return` inside `mask` skips SIMT EXEC mask restoration",
                    );
                }
                if let Some(v) = value {
                    record_use_and_push!(v);
                }
                if !env.live_tokens.is_empty() {
                    push_diag(
                        diags,
                        RuleId::V6,
                        &k.name,
                        &node.id,
                        format!("`return` with unconsumed tokens: {:?}", env.token_keys()),
                    );
                }
                if k.target == crate::ir::TargetArch::X86_64
                    && env.avx_state == AvxState::Dirty
                    && k.ret_type.byte_size() < 32
                {
                    push_diag(
                        diags,
                        RuleId::V8,
                        &k.name,
                        &node.id,
                        "early `return` while `avx_upper_dirty` is Dirty (emit `vzeroupper` first)",
                    );
                }
                // V15: Check for unzeroed secret stack slots at return
                if k.constant_time && !env.secret_stack_slots.is_empty() {
                    let mut slots: Vec<String> = env.secret_stack_slots.iter().cloned().collect();
                    slots.sort();
                    if let Some(first_slot) = slots.first() {
                        push_diag_hint(
                            diags,
                            RuleId::V15,
                            &k.name,
                            &node.id,
                            format!("constant_time kernel returns with unzeroed secret stack slots: {:?}", slots),
                            FixHint::ZeroStackSlot {
                                slot: first_slot.clone(),
                                before_node: node.id.clone(),
                            },
                        );
                    }
                }
                continue;
            }
            MetalOp::DisjointBytes { a, a_bytes, b, b_bytes } => {
                let a_info = record_use_and_push!(a);
                let a_bytes_info = record_use_and_push!(a_bytes);
                let b_info = record_use_and_push!(b);
                let b_bytes_info = record_use_and_push!(b_bytes);
                // V2: a and b must be pointer types
                if let Some((ty, _, _)) = &a_info {
                    if !matches!(ty.strip_secret(), MetalType::Ptr { .. }) {
                        push_diag(diags, RuleId::V2, &k.name, &node.id,
                            format!("DisjointBytes requires pointer bases, got {:?} for `{a}`", ty.strip_secret()));
                    }
                }
                if let Some((ty, _, _)) = &b_info {
                    if !matches!(ty.strip_secret(), MetalType::Ptr { .. }) {
                        push_diag(diags, RuleId::V2, &k.name, &node.id,
                            format!("DisjointBytes requires pointer bases, got {:?} for `{b}`", ty.strip_secret()));
                    }
                }
                // V2: a_bytes and b_bytes must be non-float integer scalars
                if let Some((ty, _, _)) = &a_bytes_info {
                    if ty.is_float() {
                        push_diag(diags, RuleId::V2, &k.name, &node.id,
                            format!("DisjointBytes byte length `{a_bytes}` must be integer, got float {:?}", ty.strip_secret()));
                    }
                }
                if let Some((ty, _, _)) = &b_bytes_info {
                    if ty.is_float() {
                        push_diag(diags, RuleId::V2, &k.name, &node.id,
                            format!("DisjointBytes byte length `{b_bytes}` must be integer, got float {:?}", ty.strip_secret()));
                    }
                }
                // Record the disjoint predicate for use by If conditions
                env.disjoint_preds.insert(node.id.clone(), (a.clone(), b.clone()));
            }
            MetalOp::ZeroStackSlot { slot } => {
                let slot_info = record_use_and_push!(slot);
                // V15: slot must be ptr<stack, T>
                if let Some((ty, _, _)) = &slot_info {
                    match ty.strip_secret() {
                        MetalType::Ptr { space: AddrSpace::Stack, .. } => {}
                        other => {
                            push_diag(diags, RuleId::V15, &k.name, &node.id,
                                format!("ZeroStackSlot requires ptr<stack, T> operand, got {:?} for `{slot}`", other));
                        }
                    }
                }
                // V15: Remove the slot from secret stack slots (it's been zeroed)
                env.secret_stack_slots.remove(slot);
            }
        }

        // V12: Static SASS `.reuse` cache legality on Blackwell (`sm_120`, `sm_100a`)
        if matches!(k.target, crate::ir::TargetArch::Sm120 | crate::ir::TargetArch::Sm100a) {
            if let Some(sc) = &node.sched {
                for &src_idx in &sc.reuse {
                    let idx = src_idx as usize;
                    if idx >= operand_infos.len() {
                        push_diag(
                            diags,
                            RuleId::V12,
                            &k.name,
                            &node.id,
                            format!(
                                "SASS `.reuse` src index {src_idx} out of bounds for {} operand(s)",
                                operand_infos.len()
                            ),
                        );
                    } else {
                        let ssa_id = &operand_infos[idx].0;
                        let mut has_later_reader = false;
                        for later in &nodes[node_idx + 1..] {
                            if op_reads_ssa(&later.op, ssa_id) {
                                has_later_reader = true;
                                break;
                            }
                            if op_breaks_basic_block(&later.op) || later.id == *ssa_id {
                                break;
                            }
                        }
                        if !has_later_reader {
                            push_diag(
                                diags,
                                RuleId::V12,
                                &k.name,
                                &node.id,
                                format!(
                                    "illegal SASS `.reuse` on operand `{ssa_id}` (src{src_idx}): no subsequent reader in same basic block before barrier/control-flow/redefinition"
                                ),
                            );
                        }
                    }
                }
            }
        }

        // V3: GFX11 Constant-Bus Limit (`max_scalar_bus_reads <= 2` per VALU op) & VGPR->SGPR demotion check
        if k.target == crate::ir::TargetArch::Gfx1151 && node.class == Some(RegClass::Vgpr) {
            let sgpr_reads = operand_infos
                .iter()
                .filter(|(_, _, c, _)| *c == RegClass::Sgpr)
                .count();
            if sgpr_reads > spec.max_scalar_bus_reads as usize {
                push_diag(
                    diags,
                    RuleId::V3,
                    &k.name,
                    &node.id,
                    format!(
                        "gfx1151 constant-bus overflow: {sgpr_reads} SGPR inputs > max {} for `{}` (materialize via `v_mov`)",
                        spec.max_scalar_bus_reads, spec.mnemonic
                    ),
                );
            }
        }
        if k.target.is_gpu()
            && node.class == Some(RegClass::Sgpr)
            && !matches!(node.op, MetalOp::ReadFirstLane { .. })
        {
            if operand_infos.iter().any(|(_, _, c, _)| *c == RegClass::Vgpr) {
                push_diag(
                    diags,
                    RuleId::V3,
                    &k.name,
                    &node.id,
                    "illegal `vgpr -> sgpr` demotion without explicit lane reduction (`readfirstlane`)",
                );
            }
            if env.in_mask_depth > 0 && !node.wave_uniform_effect {
                push_diag(
                    diags,
                    RuleId::V6,
                    &k.name,
                    &node.id,
                    "SGPR definition inside divergent `mask` requires explicit `@wave_uniform_effect`",
                );
            }
        }

        // V15: Secret taint propagation, ct_safe opcode whitelist, FP ban, and SASS .reuse ban
        let any_operand_secret = operand_infos.iter().any(|(_, _, _, s)| *s);
        let is_secret_out = if matches!(node.op, MetalOp::Declassify { .. }) {
            false
        } else {
            inferred_secret || any_operand_secret || node.ty.as_ref().is_some_and(MetalType::is_secret)
        };
        if k.constant_time && (any_operand_secret || is_secret_out) {
            if !spec.ct_safe {
                push_diag(
                    diags,
                    RuleId::V15,
                    &k.name,
                    &node.id,
                    format!(
                        "non-constant-time op `{}` (`ct_safe == false`) cannot accept secret operands",
                        spec.mnemonic
                    ),
                );
            }
            if let Some(sc) = &node.sched {
                if !sc.reuse.is_empty() {
                    push_diag(
                        diags,
                        RuleId::V15,
                        &k.name,
                        &node.id,
                        "SASS `.reuse` cache hint is forbidden on secret operands under constant_time",
                    );
                }
            }
            if node.ty.as_ref().is_some_and(MetalType::is_float) {
                push_diag(
                    diags,
                    RuleId::V15,
                    &k.name,
                    &node.id,
                    "floating-point secret value is forbidden under constant_time V15 (subnormal timing hazard)",
                );
            }
        }

        // V8: Entering YMM/ZMM transitions x86_64 `avx_upper_dirty -> Dirty`
        if k.target == crate::ir::TargetArch::X86_64
            && matches!(node.class, Some(RegClass::Ymm | RegClass::Zmm))
        {
            env.avx_state = AvxState::Dirty;
        }

        // Register output value + WAW check + pin check + token binding
        let out_ty = node.ty.clone().unwrap_or_else(|| match &node.op {
            MetalOp::IntToFloat { .. }
            | MetalOp::Sqrt { .. }
            | MetalOp::FloatToFloat { .. }
            | MetalOp::Round { .. }
            | MetalOp::Abs { .. } => MetalType::Scalar(ScalarType::F64),
            _ => MetalType::Scalar(ScalarType::I64),
        });
        let out_cls = node.class.unwrap_or(if k.target.is_gpu() {
            RegClass::Vgpr
        } else if matches!(
            node.op,
            MetalOp::IntToFloat { .. }
                | MetalOp::Sqrt { .. }
                | MetalOp::FloatToFloat { .. }
                | MetalOp::Round { .. }
                | MetalOp::Abs { .. }
        ) {
            RegClass::Xmm
        } else {
            RegClass::Gp
        });

        if let Some(prev_tok) = env.pending_vals.get(&node.id) {
            push_diag(
                diags,
                RuleId::V4,
                &k.name,
                &node.id,
                format!("WAW hazard: redefining `{}` while token `{prev_tok}` is still pending", node.id),
            );
        }
        if !matches!(
            node.op,
            MetalOp::Store { .. }
                | MetalOp::StoreVec4 { .. }
                | MetalOp::Await { .. }
                | MetalOp::Fence { .. }
                | MetalOp::FenceProxyAsync { .. }
                | MetalOp::Barrier { .. }
                | MetalOp::VZeroUpper
                | MetalOp::DoorbellRing64 { .. }
                | MetalOp::TmemDealloc { .. }
        ) {
            if let Some(PinSpec::Reg(r)) = &node.pin {
                check_reg_pin(k, &node.id, r, &out_ty, out_cls, env, diags);
            }
            if !matches!(out_ty.strip_secret(), MetalType::Scalar(ScalarType::Void)) {
                match out_cls {
                    RegClass::Vgpr => env.vgpr_used += (out_ty.byte_size().div_ceil(4)).max(1),
                    RegClass::Sgpr => env.sgpr_used += (out_ty.byte_size().div_ceil(4)).max(1),
                    _ => {}
                }
            }
            if env.vals.contains_key(&node.id) {
                push_diag(
                    diags,
                    RuleId::V1,
                    &k.name,
                    &node.id,
                    format!("duplicate SSA definition for `{}`", node.id),
                );
            } else {
                env.vals.insert(node.id.clone(), (out_ty, out_cls, is_secret_out));
            }
        }

        if let Some((tok_name, tok_kind)) = &node.out_token {
            if env.live_tokens.contains_key(tok_name) {
                push_diag(
                    diags,
                    RuleId::V4,
                    &k.name,
                    &node.id,
                    format!("linear token overwrite leak: token `{tok_name}` is already live and unconsumed"),
                );
            } else {
                let guards_val = match &node.op {
                    MetalOp::Load { async_op: true, .. }
                    | MetalOp::LoadVec4 { async_op: true, .. }
                    | MetalOp::TmaLoad { .. } => Some(node.id.clone()),
                    _ => None,
                };
                if let Some(gv) = &guards_val {
                    env.pending_vals.insert(gv.clone(), tok_name.clone());
                }
                match &node.op {
                    MetalOp::Load { async_op: true, space, base, .. }
                    | MetalOp::LoadVec4 { async_op: true, space, base, .. } => {
                        env.pending_load_spaces.insert(tok_name.clone(), *space);
                        env.pending_load_bases.insert(tok_name.clone(), base.clone());
                    }
                    _ => {}
                }
                if matches!(tok_kind, TokenKind::SbRd { .. }) {
                    for (uid, _, _, _) in &operand_infos {
                        if let Some(slots) = env.val_pins.get(*uid) {
                            for slot in slots {
                                env.pending_src_reads.insert(slot.clone(), tok_name.clone());
                            }
                        }
                    }
                }
                env.live_tokens.insert(tok_name.clone(), (tok_kind.clone(), guards_val));
            }
        }
    }
}

/// GFX11 static FIFO waitcnt depth plan (Wave 7, §5.3 / V4 / V10).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gfx11WaitPlan {
    pub vmcnt: Option<u8>,
    pub vscnt: Option<u8>,
    pub lgkmcnt: Option<u8>,
    pub forced_lgkm_zero_mixed: bool,
}

fn fifo_depth(tokens: &[(String, TokenKind)], awaited: &[String], kind: u8) -> Option<u8> {
    // Pass 1: find the maximum seq among all awaited tokens of the given kind.
    let mut max_awaited_seq: Option<u32> = None;
    for (name, tok) in tokens {
        let seq = match (kind, tok) {
            (0, TokenKind::Vm { seq }) => *seq,
            (1, TokenKind::Vs { seq }) => *seq,
            (2, TokenKind::Lds { seq }) => *seq,
            _ => continue,
        };
        if awaited.iter().any(|a| a == name) {
            if max_awaited_seq.map_or(true, |m| seq > m) {
                max_awaited_seq = Some(seq);
            }
        }
    }

    // If no awaited token of this kind exists, return None (caller handles it).
    let max_seq = max_awaited_seq?;

    // Pass 2: count unawaited tokens whose seq > max_awaited_seq.
    let mut unawaited_younger: u32 = 0;
    for (name, tok) in tokens {
        let seq = match (kind, tok) {
            (0, TokenKind::Vm { seq }) => *seq,
            (1, TokenKind::Vs { seq }) => *seq,
            (2, TokenKind::Lds { seq }) => *seq,
            _ => continue,
        };
        if !awaited.iter().any(|a| a == name) && seq > max_seq {
            unawaited_younger += 1;
        }
    }

    if unawaited_younger > 63 {
        Some(0)
    } else {
        Some(unawaited_younger as u8)
    }
}

pub fn compute_gfx11_waitcnt_plan(
    live_tokens: &[(String, TokenKind)],
    awaited: &[String],
) -> Result<Gfx11WaitPlan> {
    for name in awaited {
        if !live_tokens.iter().any(|(n, _)| n == name) {
            return Err(MetalError::EmitError {
                target: "gfx1151".into(),
                msg: format!("awaited token `{name}` not found in live_tokens"),
            });
        }
    }

    let vmcnt = fifo_depth(live_tokens, awaited, 0);

    let vscnt = fifo_depth(live_tokens, awaited, 1);

    let (lgkmcnt, forced_lgkm_zero_mixed) = {
        let has_lds = live_tokens.iter().any(|(_, t)| matches!(t, TokenKind::Lds { .. }));
        let has_smem = live_tokens.iter().any(|(_, t)| matches!(t, TokenKind::Smem));
        let any_awaited_lds_smem = awaited.iter().any(|a|
            live_tokens.iter().any(|(n, t)|
                n == a && matches!(t, TokenKind::Lds { .. } | TokenKind::Smem)
            )
        );
        if !any_awaited_lds_smem {
            (None, false)
        } else if has_smem && has_lds {
            (Some(0), true)
        } else if has_smem {
            (Some(0), false)
        } else {
            (fifo_depth(live_tokens, awaited, 2), false)
        }
    };

    Ok(Gfx11WaitPlan { vmcnt, vscnt, lgkmcnt, forced_lgkm_zero_mixed })
}

fn collect_node_ids(nodes: &[MetalNode], out: &mut HashSet<String>) {
    for n in nodes {
        out.insert(n.id.clone());
        match &n.op {
            MetalOp::If { then_body, else_body, .. } => {
                collect_node_ids(then_body, out);
                collect_node_ids(else_body, out);
            }
            MetalOp::Mask { body, else_body, .. } => {
                collect_node_ids(body, out);
                collect_node_ids(else_body, out);
            }
            MetalOp::Loop { body, .. }
            | MetalOp::CountedLoop { body, .. }
            | MetalOp::WhileMask { body, .. } => {
                collect_node_ids(body, out);
            }
            _ => {}
        }
    }
}

fn unique_node_id(module: &MetalModule, kernel: &str, base: &str) -> String {
    let mut existing = HashSet::new();
    if let Some(k) = module.kernels.iter().find(|k| k.name == kernel) {
        collect_node_ids(&k.body, &mut existing);
    }
    if !existing.contains(base) {
        return base.to_string();
    }
    let mut idx = 1usize;
    loop {
        let cand = format!("{base}_{idx}");
        if !existing.contains(&cand) {
            return cand;
        }
        idx += 1;
    }
}

fn exit_or_before_patch(module: &MetalModule, kernel: &str, before_node: &str, node: MetalNode) -> IrPatch {
    if before_node == "<exit>" {
        if let Some(ret_id) = module
            .kernels
            .iter()
            .find(|k| k.name == kernel)
            .and_then(|k| k.body.last())
            .filter(|n| matches!(n.op, MetalOp::Return { .. }))
            .map(|n| n.id.clone())
        {
            IrPatch::InsertBefore {
                kernel: kernel.to_string(),
                before_node_id: ret_id,
                new_node: node,
            }
        } else {
            IrPatch::InsertAtEnd {
                kernel: kernel.to_string(),
                new_node: node,
            }
        }
    } else {
        IrPatch::InsertBefore {
            kernel: kernel.to_string(),
            before_node_id: before_node.to_string(),
            new_node: node,
        }
    }
}

/// Convert a [`FixHint`] into an [`IrPatch`] and apply it to `module`.
///
/// Returns `Ok(true)` if a patch was applied, `Ok(false)` if no auto-applicable hint exists.
pub fn auto_apply_fix_hint(
    module: &mut MetalModule,
    diag: &VerifyDiagnostic,
) -> std::result::Result<bool, String> {
    let hint = match &diag.fix_hint {
        Some(h) => h,
        None => return Ok(false),
    };
    let kernel = &diag.kernel;
    let patch = match hint {
        FixHint::InsertAwait { token, before_node } => {
            let id = unique_node_id(module, kernel, &format!("{token}_auto_await"));
            let node = MetalNode::new(id, MetalOp::Await { tokens: vec![token.clone()] });
            exit_or_before_patch(module, kernel, before_node, node)
        }
        FixHint::InsertVZeroUpper { before_node } => {
            let id = unique_node_id(module, kernel, "auto_vzero_upper");
            let node = MetalNode::new(id, MetalOp::VZeroUpper);
            exit_or_before_patch(module, kernel, before_node, node)
        }
        FixHint::ClearNoFrame { kernel: k } => {
            IrPatch::SetKernelAttr { kernel: k.clone(), no_frame: Some(false), constant_time: None, refines: None }
        }
        FixHint::ZeroStackSlot { slot, before_node } => {
            let id = unique_node_id(module, kernel, &format!("auto_zero_{slot}"));
            let node = MetalNode::new(id, MetalOp::ZeroStackSlot { slot: slot.clone() });
            exit_or_before_patch(module, kernel, before_node, node)
        }
        FixHint::AddRefinesContract { kernel: k } => {
            let refines_val = format!("{k}_spec");
            IrPatch::SetKernelAttr { kernel: k.clone(), no_frame: None, constant_time: None, refines: Some(refines_val) }
        }
        // Hints that cannot be auto-applied via IR patch.
        FixHint::AddDisjointGuard { .. }
        | FixHint::RemovePin { .. }
        | FixHint::ReplaceTarget { .. } => return Ok(false),
    };
    module.apply_ir_patch(&patch)?;
    Ok(true)
}


#[cfg(test)]
mod wave_f1_tests {
    use super::*;
    use crate::ir::{MetalAbi, MetalKernel, MetalModule, MetalNode, MetalOp, MetalParam, IrPatch, TargetArch, MemOrder, MemScope, AddrSpace, MetalType, ScalarType, RegClass, TokenKind};

    fn i64_ptr(space: AddrSpace) -> MetalType {
        MetalType::Ptr { space, elem: ScalarType::I64, layout: None, residency: None, noalias: false }
    }

    fn make_test_kernel() -> MetalKernel {
        MetalKernel {
            name: "test_k".into(),
            is_kernel: true,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 1,
            features: vec![],
            refines: None,
            fast_math: false,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "ptr".into(), ty: i64_ptr(AddrSpace::Global), class: RegClass::Gp, pin: None },
                MetalParam { name: "off".into(), ty: MetalType::Scalar(ScalarType::I64), class: RegClass::Gp, pin: None },
            ],
            ret_type: MetalType::Scalar(ScalarType::I64),
            body: vec![],
        }
    }

    fn make_raw_hazard_kernel() -> MetalModule {
        let mut m = MetalModule::new("raw_hazard");
        let mut k = make_test_kernel();
        k.body = vec![
            // Async load with out_token -> puts "ld1" into pending_vals
            MetalNode::new("ld1", MetalOp::Load {
                base: "ptr".into(), byte_off: "off".into(), space: AddrSpace::Global,
                async_op: true, order: MemOrder::Relaxed, scope: MemScope::Device,
                align_bytes: 8, claim_conflict_free: false,
            })
            .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp)
            .with_token("t_ld1", TokenKind::Vm { seq: 0 }),
            // Store reads "ld1" without awaiting "t_ld1" -> V4 RAW
            MetalNode::new("st1", MetalOp::Store {
                base: "ptr".into(), byte_off: "off".into(), val: "ld1".into(),
                space: AddrSpace::Global, order: MemOrder::Relaxed, scope: MemScope::Device,
                align_bytes: 8, lane_injective: false,
            }),
            MetalNode::new("ret1", MetalOp::Return { value: Some("ld1".into()) }),
        ];
        m.kernels.push(k);
        m
    }

    #[test]
    fn test_wave_f1_fix_hints_and_ir_patch_one_shot_repair() {
        // (a) V4 RAW hazard: FixHint::InsertAwait + auto repair
        let mut module = make_raw_hazard_kernel();
        let report = verify_module(&module, None, false);
        let raw_diag = report.diagnostics.iter().find(|d| d.rule == RuleId::V4 && d.message.contains("RAW hazard"));
        assert!(raw_diag.is_some(), "expected V4 RAW hazard, got: {:?}", report.diagnostics);
        let raw_diag = raw_diag.unwrap();
        assert!(matches!(raw_diag.fix_hint, Some(FixHint::InsertAwait { .. })));

        let applied = auto_apply_fix_hint(&mut module, raw_diag).unwrap();
        assert!(applied, "auto_apply should return true for InsertAwait");

        let report2 = verify_module(&module, None, false);
        let still_raw = report2.diagnostics.iter().find(|d| d.rule == RuleId::V4 && d.message.contains("RAW hazard"));
        assert!(still_raw.is_none(), "V4 RAW should be resolved, got: {:?}", report2.diagnostics);

        // (c) apply_ir_patch basic operations
        let mut m2 = MetalModule::new("patch_test");
        let mut k2 = make_test_kernel();
        k2.body = vec![
            MetalNode::new("n1", MetalOp::Return { value: None }),
            MetalNode::new("n2", MetalOp::IntConst { value: 0 }),
        ];
        m2.kernels.push(k2);

        // ReplaceNode
        let rep = MetalNode::new("n1", MetalOp::IntConst { value: 0 });
        m2.apply_ir_patch(&IrPatch::ReplaceNode { kernel: "test_k".into(), node_id: "n1".into(), new_node: rep }).unwrap();
        assert_eq!(m2.kernels[0].body[0].op, MetalOp::IntConst { value: 0 });

        // InsertBefore
        let ins = MetalNode::new("n0", MetalOp::IntConst { value: 0 });
        m2.apply_ir_patch(&IrPatch::InsertBefore { kernel: "test_k".into(), before_node_id: "n2".into(), new_node: ins }).unwrap();
        assert_eq!(m2.kernels[0].body[1].id, "n0");

        // RemoveNode
        m2.apply_ir_patch(&IrPatch::RemoveNode { kernel: "test_k".into(), node_id: "n0".into() }).unwrap();
        assert!(m2.kernels[0].body.iter().all(|n| n.id != "n0"));

        // ReplaceKernelBody
        let new_body = vec![MetalNode::new("only", MetalOp::Return { value: None })];
        m2.apply_ir_patch(&IrPatch::ReplaceKernelBody { kernel: "test_k".into(), new_body: new_body.clone() }).unwrap();
        assert_eq!(m2.kernels[0].body.len(), 1);
        assert_eq!(m2.kernels[0].body[0].id, "only");
    }
}
