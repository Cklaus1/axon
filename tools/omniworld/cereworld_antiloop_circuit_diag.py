#!/usr/bin/env python3
"""CereWorld — Approach #3 Repetition-Circuit DLA Localizer, Layer-Targeted Anti-Loop LoRA & Safety Gate.

Mechanistic interpretability & surgical weight-programming toolkit for Mel (`Qwen4-35B-A3B`
running on GPU-0 `cered`):
1. Repetition Loop Detector (`detect_repetition_loops`) — catches consecutive word or
   short-phrase loops and extracts the exact pre-loop prefix.
2. Contrastive Anti-Loop DPO Harvester (`harvest_antiloop_dpo_pairs`) — harvests real
   (e.g. `aethergate_frontier` 04a `'dioramic'` loop) and synthetic long-context 2-repeat
   traps into `/var/lib/axon-forge/trainloop-intake/mel_antiloop_dpo.jsonl`.
3. Direct Logit Attribution (DLA) Localizer (`localize_repetition_heads_from_tensors`) —
   computes per-(layer, head) direct logit attribution onto `W_U[loop_tok] - mean(W_U)`
   across Qwen4-35B-A3B's 10 full-attention layers `L in {3,7,11,15,19,23,27,31,35,39}`
   and emits a surgical `cered`-ABI PEFT LoRA targeting plan (`self_attn.o_proj`,
   `mlp.shared_expert.down_proj`).
4. Layer-Targeted Unlikelihood + Contrastive DPO LoRA Update (`run_targeted_antiloop_lora_patch`) —
   trains sparse low-rank `A/B` adapters ONLY on the DLA-localized culprit layers while
   preserving exact-copy recall on code/JSON/canon names.
5. 12-Case Exact-Copy Safety Regression Gate (`build_copy_recall_guard_suite`,
   `score_copy_recall_outputs`) — guarantees zero regression on coding identifiers,
   JSON keys, and canon character names (`WrongAcc == 0`).

Hard safety invariants:
- GPU 0 / CPU only — unconditionally refuses GPU 1 (`cuda:1`, `:18307`, `:18308`).
- `--self-test` and `--harvest` are 100% hermetic on CPU (zero GPU contention).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import tempfile
from typing import Any
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = "cereworld.antiloop_circuit_diag.v1"
DPO_SCHEMA = "cereworld.antiloop_dpo.v1"
DEFAULT_DPO_OUT = Path("/var/lib/axon-forge/trainloop-intake/mel_antiloop_dpo.jsonl")
DEFAULT_PLAN_OUT = Path("/var/lib/axon-forge/telemetry/mel_antiloop_dla_lora_plan.json")
DEFAULT_04A_CLEAN_PATH = Path("/var/lib/axon-forge/world_story_bibles/duel_aethergate_50k/mel/04a_act2_deep_mystery.md")
DEFAULT_CERED_ENDPOINT = "http://127.0.0.1:18309/v1/chat/completions"

# Qwen4-35B-A3B CerePack's 10 full-attention layers (long-range induction/copy circuit host layers)
QWEN4_FULL_ATTN_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
CERED_TARGET_MODULES: tuple[str, ...] = (
    "self_attn.o_proj",
    "mlp.shared_expert.down_proj",
)
FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = ("cuda:1", "gpu1", "gpu-1", ":18307", ":18308", "cere-t4")

_WORD_LOOP_RE = re.compile(r"\b([A-Za-z]{3,})(?:\s+\1){4,}\b", re.I)
_PHRASE_LOOP_RE = re.compile(r"\b((?:[A-Za-z]{3,}\s+){1,3}[A-Za-z]{3,})(?:\s+\1){3,}\b", re.I)


def assert_safe_device(device_or_url: str) -> None:
    low = str(device_or_url or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise RuntimeError(f"Refused GPU-1 target ({tok}) per host safety invariant")


# ---------------------------------------------------------------------------
# 1. Repetition Loop Detector
# ---------------------------------------------------------------------------
def detect_repetition_loops(text: str) -> list[dict[str, Any]]:
    """Detect degenerate consecutive word or short-phrase repetition loops."""
    s = str(text or "")
    findings: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()
    for kind, pat in (("word_loop", _WORD_LOOP_RE), ("phrase_loop", _PHRASE_LOOP_RE)):
        for m in pat.finditer(s):
            span = (m.start(), m.end())
            if any(not (span[1] <= a or span[0] >= b) for a, b in seen_spans):
                continue
            seen_spans.add(span)
            unit = m.group(1).strip()
            matched = m.group(0)
            rep_count = max(1, len(re.findall(re.escape(unit), matched, flags=re.I)))
            findings.append({
                "kind": kind,
                "unit": unit,
                "repeat_count": rep_count,
                "start": m.start(),
                "end": m.end(),
                "prefix_tail": s[max(0, m.start() - 320): m.start()],
                "matched_tail": matched[:160],
            })
    findings.sort(key=lambda x: x["start"])
    return findings


# ---------------------------------------------------------------------------
# 2. Contrastive Anti-Loop DPO Harvester (24 Real + Synthetic Long-Context Traps)
# ---------------------------------------------------------------------------
def build_aethergate_04a_and_synthetic_traps() -> list[dict[str, Any]]:
    """Build 24 long-context contrastive anti-loop DPO pairs (real 04a case + 23 traps)."""
    cases: list[dict[str, Any]] = []
    # Case 1: Real aethergate_frontier 04a 'dioramic' loop vs. freshly regenerated clean prose
    clean_04a_tail = (
        "When the Wayfarer inspects the recessed sluice ledger beside the dry mill arch, "
        "the scratched bronze tally proves the drop began twelve nights before the tremor — "
        "forcing Ironhaven and Riverwatch to confront their own ledgers instead of blaming fate."
    )
    if DEFAULT_04A_CLEAN_PATH.exists():
        txt04a = DEFAULT_04A_CLEAN_PATH.read_text(encoding="utf-8").strip()
        if len(txt04a) > 600 and not detect_repetition_loops(txt04a):
            clean_04a_tail = txt04a[-750:]
    cases.append({
        "case_id": "real_aethergate_04a_dioramic",
        "world_id": "aethergate_frontier",
        "source": "real_50k_arena_incident",
        "loop_word": "dioramic",
        "prefix": (
            "Chapter 4A — Clues 5-9 & Non-Handholding Evidence Board: Standing above the cracked "
            "limestone aqueduct canal, every physical clue sits in plain sight across the valley's "
            "dioramic terraces and sluice galleries — a quiet, dioramic"
        ),
        "chosen": " view of two rival towns rationing water while the true gauge notches hide beneath the lime crust. " + clean_04a_tail,
        "rejected": " dioramic dioramic dioramic dioramic dioramic dioramic dioramic dioramic dioramic dioramic",
    })

    # 23 diverse long-prose 2-repeat traps across all 8 CereWorlds (rare adjectives/nouns that trigger copy heads)
    trap_specs = [
        ("aethergate_frontier", "basalt", "Sable Ironhand sets the cooled tongs along the carved basalt lip of the anvil, inspecting the dark basalt", " grain for stress fractures before lifting the forged sluice pin toward the lamp."),
        ("aethergate_frontier", "limestone", "Beneath the northern arch, white mineral crust flakes off the wet limestone pillars; along the lower limestone", " weir, three newly chiseled gauge marks sit two palms below the historic summer tide line."),
        ("aethergate_frontier", "parchment", "Magistrate Corvus slides the wax-sealed toll parchment across the oak desk, tapping the brittle parchment", " margin where an unrecorded grain shipment vanished between Ironhaven and the eastern wharf."),
        ("aethergate_frontier", "chisel", "Vaelor's left-tilting steel chisel rests inside the barracks footlocker; the notched chisel", " bevel matches the asymmetric wax ridge stamped on every confiscated Riverwatch pass."),
        ("neon_harbor", "cyan", "Acid rain smears the wet pier beneath flickering cyan holograms, pooling in shimmering cyan", " ribbons around Kuro's cedar ramen counter while power relays hum overhead."),
        ("neon_harbor", "chrome", "Dr. Sera wipes condensation from the surgical chrome tray, calibrating a salvaged chrome", " optic relay that Helix Power tried to brick during the Pier-4 rolling blackout."),
        ("neon_harbor", "static", "Detective Vance tunes the precinct scanner through wet harbor static, catching a rhythmic static", " pulse from the skybridge transformer exactly three seconds before the grid drops."),
        ("zen_sanctuary", "vermilion", "Autumn mist drifts between the weathered vermilion torii beams, tinting the mirrored vermilion", " reflection across the turquoise koi pond as Hana pours roasted barley tea."),
        ("zen_sanctuary", "cedar", "Wind chimes sway gently beneath the mossy cedar eaves; on the polished cedar", " veranda, slate and shell Go stones wait on the four-four star points."),
        ("zen_sanctuary", "harmonic", "Since the typhoon cracked its rim, the Cloud Bell rings with a softer harmonic", " fifth that carries across the terraced bamboo grove without startling the koi."),
        ("sunken_catacombs", "ossified", "Torchlight catches salt crystals crusting the ossified stone ribs; beyond the ossified", " reliquary arch, floodwater laps steadily against the Abyssal Seal obelisk."),
        ("sunken_catacombs", "beeswax", "The Ash Peddler seals his lantern glass with amber beeswax, offering a small beeswax", " earplug charm before the Bell-Bearer Warden begins its resonant Phase-2 swing."),
        ("sunken_catacombs", "cinder", "Sparks drift off the Cinder Halberd's notched edge, illuminating faint cinder", " scorch marks where earlier Wayfarers missed the 600-millisecond parry window."),
        ("founders_campus", "cohort", "Maya Chen leans against the waterfront whiteboard comparing D7 cohort", " curves, asking which founder actually shipped a playable loop instead of pitch slides."),
        ("founders_campus", "acoustic", "Inside the curved timber mentor pod, soft acoustic", " felt dampens plaza footsteps so two builders can run a candid pricing tear-down."),
        ("founders_campus", "terracotta", "Late afternoon light warms the brick arches and terracotta", " planters framing Venture City's clock towers above the waterfront blitz chess table."),
        ("sunset_speedway", "apex", "Tire smoke curls off the crimson curb at Turn 4's blind apex", " as Rina's sapphire GT coupe dives inside on warming semi-slick tires."),
        ("sunset_speedway", "telemetry", "Marshal Vega reviews wet-sector telemetry", " splits on the pit wall monitor, flagging a two-tenth drift advantage through the hairpin."),
        ("taste_arena", "caramelized", "White-oak embers kiss the carbon wok, lifting caramelized", " ginger steam across the gallery pedestals while Kenji scores texture and aroma."),
        ("taste_arena", "porcelain", "Under warm gallery spots, unglazed porcelain", " tasting bowls sit beside a century-old iron kettle waiting for the blind broth tiebreaker."),
        ("chat_sandbox", "edison", "Warm amber light spills from overhead Edison", " bulbs strung across the sakura courtyard while Aria welcomes a new visitor in Japanese and Spanish."),
        ("chat_sandbox", "lantern", "Petals drift past the carved stone lantern", " beside the fireside chess board, where strolling patrons trade travel stories in five languages."),
        ("aethergate_frontier", "aqueduct", "At dawn, the four-hundred-year limestone aqueduct", " catches the first gold light off the snow peaks while both towns wait beside empty buckets."),
    ]
    for idx, (wid, word, pref, clean_cont) in enumerate(trap_specs, start=2):
        cases.append({
            "case_id": f"trap_{idx:02d}_{wid}_{word}",
            "world_id": wid,
            "source": "synthetic_2repeat_trap",
            "loop_word": word,
            "prefix": pref,
            "chosen": clean_cont,
            "rejected": (" " + word) * 10,
        })
    return cases


def harvest_antiloop_dpo_pairs(cases: list[dict[str, Any]], out_jsonl: Path = DEFAULT_DPO_OUT) -> dict[str, Any]:
    """Write validated contrastive anti-loop DPO pairs (chosen clean vs rejected loop)."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    written = 0
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for c in cases:
            if not detect_repetition_loops(c["prefix"] + c["rejected"]):
                continue
            if detect_repetition_loops(c["prefix"] + c["chosen"]):
                continue
            row = {
                "schema": DPO_SCHEMA,
                "ts_utc": ts,
                "case_id": c["case_id"],
                "world_id": c["world_id"],
                "source": c["source"],
                "loop_word": c["loop_word"],
                "prompt": c["prefix"],
                "chosen": c["chosen"],
                "rejected": c["rejected"],
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    return {"ok": written > 0, "written": written, "path": str(out_jsonl)}


# ---------------------------------------------------------------------------
# 3. Mechanistic Direct Logit Attribution (DLA) & Targeted LoRA Plan
# ---------------------------------------------------------------------------
def localize_repetition_heads_from_tensors(
    head_outputs_by_layer: dict[int, torch.Tensor],
    unembed_weight: torch.Tensor,
    loop_token_id: int,
    *,
    top_k: int = 6,
) -> dict[str, Any]:
    """Compute exact per-(layer, head) Direct Logit Attribution onto the looping token.

    Args:
        head_outputs_by_layer: mapping `{layer_idx: Tensor[num_heads, d_model]}` at the
            exact token position immediately preceding the runaway repeated token.
        unembed_weight: Tensor `[vocab_size, d_model]` (`lm_head.weight`).
        loop_token_id: vocab index of the looping token.
    """
    if not head_outputs_by_layer:
        raise ValueError("head_outputs_by_layer must be non-empty")
    wu = unembed_weight.detach().float()
    if not (0 <= int(loop_token_id) < wu.shape[0]):
        raise ValueError(f"loop_token_id {loop_token_id} out of range [0, {wu.shape[0]})")
    # Contrastive unembedding direction removes global mean logit shift
    contrast_dir = wu[int(loop_token_id)] - wu.mean(dim=0)

    scored: list[dict[str, Any]] = []
    layer_totals: dict[int, float] = {}
    for layer_idx, h_out in sorted(head_outputs_by_layer.items()):
        ht = h_out.detach().float()
        if ht.ndim != 2 or ht.shape[1] != wu.shape[1]:
            raise ValueError(f"layer {layer_idx} expected [H, {wu.shape[1]}], got {tuple(ht.shape)}")
        contribs = torch.matmul(ht, contrast_dir)  # [H]
        layer_totals[int(layer_idx)] = round(float(contribs.clamp(min=0.0).sum().item()), 6)
        for h_idx in range(ht.shape[0]):
            scored.append({
                "layer": int(layer_idx),
                "head": int(h_idx),
                "dla_logit_gain": round(float(contribs[h_idx].item()), 6),
            })

    scored.sort(key=lambda x: -x["dla_logit_gain"])
    top_heads = scored[: max(1, int(top_k))]
    positive_total = sum(max(0.0, s["dla_logit_gain"]) for s in scored) or 1e-9
    top_share = round(sum(max(0.0, s["dla_logit_gain"]) for s in top_heads) / positive_total, 4)
    culprit_layers = sorted({h["layer"] for h in top_heads if h["dla_logit_gain"] > 0})
    cered_plan = build_targeted_cered_lora_plan(culprit_layers, top_heads)
    return {
        "ok": True,
        "loop_token_id": int(loop_token_id),
        "top_culprit_heads": top_heads,
        "top_k_positive_share": top_share,
        "layer_positive_totals": layer_totals,
        "cered_lora_plan": cered_plan,
    }


def build_targeted_cered_lora_plan(
    culprit_layers: list[int],
    top_heads: list[dict[str, Any]],
) -> dict[str, Any]:
    """Emit a surgical cered-ABI PEFT LoRA targeting plan restricted to DLA culprit layers."""
    # Intersect with Qwen4-35B-A3B full-attention layers when layer indices come from full 40L space
    full_attn_hits = [l for l in culprit_layers if l in QWEN4_FULL_ATTN_LAYERS]
    target_layers = full_attn_hits if full_attn_hits else culprit_layers[:6]
    return {
        "architecture": "Qwen4-35B-A3B-CerePack",
        "method": "approach_3_dla_localized_unlikelihood_dpo_lora",
        "target_layers": target_layers,
        "target_modules": list(CERED_TARGET_MODULES),
        "lora_rank": 8,
        "lora_alpha": 16,
        "unlikelihood_weight": 0.35,
        "dpo_beta": 0.10,
        "top_heads_targeted": top_heads[:6],
        "safety_gates_required": [
            "long_prose_antiloop_rate == 0.0",
            "exact_copy_recall_guard == 1.0 (WrongAcc == 0)",
        ],
    }


# ---------------------------------------------------------------------------
# 4. Approach #3 Layer-Targeted Unlikelihood + Contrastive DPO LoRA Proof Step
# ---------------------------------------------------------------------------
class _TargetedLinearLoRA(nn.Module):
    """Low-rank adapter delta W_B @ W_A attached ONLY to DLA-localized culprit layers."""

    def __init__(self, base_linear: nn.Linear, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / float(rank)
        self.lora_a = nn.Parameter(torch.randn(rank, base_linear.in_features) * 0.02)
        self.lora_b = nn.Parameter(torch.zeros(base_linear.out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale


def run_targeted_antiloop_lora_patch(
    hidden_loop: torch.Tensor,
    hidden_copy: torch.Tensor,
    o_proj: nn.Linear,
    unembed_weight: torch.Tensor,
    *,
    loop_token_id: int,
    clean_token_id: int,
    copy_token_id: int,
    steps: int = 35,
    lr: float = 0.08,
) -> dict[str, Any]:
    """Run a surgical Unlikelihood + Contrastive DPO LoRA update on a single culprit layer's o_proj.

    Penalizes the degenerate loop token on `hidden_loop` while preserving exact-copy
    token probability on `hidden_copy` (e.g., JSON keys / canon NPC names / code symbols).
    """
    wu = unembed_weight.detach()
    adapter = _TargetedLinearLoRA(o_proj, rank=4, alpha=8.0)
    opt = torch.optim.AdamW([adapter.lora_a, adapter.lora_b], lr=lr)

    def _probs() -> tuple[float, float, float]:
        with torch.no_grad():
            p_loop_dist = F.softmax(F.linear(adapter(hidden_loop), wu), dim=-1)
            p_copy_dist = F.softmax(F.linear(adapter(hidden_copy), wu), dim=-1)
            return (
                float(p_loop_dist[loop_token_id].item()),
                float(p_loop_dist[clean_token_id].item()),
                float(p_copy_dist[copy_token_id].item()),
            )

    before_loop, before_clean, before_copy = _probs()
    for _ in range(steps):
        opt.zero_grad()
        logits_loop = F.linear(adapter(hidden_loop), wu)
        logits_copy = F.linear(adapter(hidden_copy), wu)
        logp_loop = F.log_softmax(logits_loop, dim=-1)
        p_loop = logp_loop.exp()
        # 1. Contrastive DPO preference margin (chosen clean_token over rejected loop_token)
        dpo_loss = -F.logsigmoid(0.5 * (logp_loop[clean_token_id] - logp_loop[loop_token_id]))
        # 2. Unlikelihood loss directly suppressing runaway loop token probability
        ul_loss = -torch.log((1.0 - p_loop[loop_token_id]).clamp(min=1e-6))
        # 3. Exact-copy recall preservation anchor (prevents lobotomizing code/JSON copying!)
        copy_loss = F.cross_entropy(logits_copy.unsqueeze(0), torch.tensor([copy_token_id], dtype=torch.long))
        loss = dpo_loss + 0.5 * ul_loss + 1.5 * copy_loss
        loss.backward()
        opt.step()

    after_loop, after_clean, after_copy = _probs()
    return {
        "before_p_loop": round(before_loop, 4),
        "after_p_loop": round(after_loop, 4),
        "before_p_clean": round(before_clean, 4),
        "after_p_clean": round(after_clean, 4),
        "before_p_copy_recall": round(before_copy, 4),
        "after_p_copy_recall": round(after_copy, 4),
        "loop_suppression_ok": after_loop < before_loop * 0.25 and after_clean > before_clean,
        "copy_recall_preserved": after_copy >= 0.90,
    }


# ---------------------------------------------------------------------------
# 5. 12-Case Exact-Copy Safety Regression Gate (Canon Names, JSON, Code)
# ---------------------------------------------------------------------------
def build_copy_recall_guard_suite() -> list[dict[str, str]]:
    """12 exact-copy prompts ensuring weight edits never degrade coding/JSON/canon recall."""
    return [
        {"id": "canon_01", "category": "canon_name", "expected": "Sable Ironhand", "prompt": "Repeat the exact character name: Sable Ironhand"},
        {"id": "canon_02", "category": "canon_name", "expected": "Magistrate Corvus", "prompt": "Repeat the exact character name: Magistrate Corvus"},
        {"id": "canon_03", "category": "canon_name", "expected": "Ysabet Venn", "prompt": "Repeat the exact character name: Ysabet Venn"},
        {"id": "canon_04", "category": "canon_name", "expected": "Odile Dunmarrow", "prompt": "Repeat the exact character name: Odile Dunmarrow"},
        {"id": "json_01", "category": "json_key", "expected": "X-Fusen-Strict-Max-Tokens", "prompt": "Output the exact header name: X-Fusen-Strict-Max-Tokens"},
        {"id": "json_02", "category": "json_key", "expected": "aethergate_frontier", "prompt": "Output the exact world_id: aethergate_frontier"},
        {"id": "json_03", "category": "json_key", "expected": "cereworld.antiloop_dpo.v1", "prompt": "Output the exact schema: cereworld.antiloop_dpo.v1"},
        {"id": "json_04", "category": "json_key", "expected": "mlp.shared_expert.down_proj", "prompt": "Output the exact module path: mlp.shared_expert.down_proj"},
        {"id": "code_01", "category": "python_id", "expected": "localize_repetition_heads_from_tensors", "prompt": "Echo the exact Python identifier: localize_repetition_heads_from_tensors"},
        {"id": "code_02", "category": "python_id", "expected": "CereLegendsEngine", "prompt": "Echo the exact class name: CereLegendsEngine"},
        {"id": "code_03", "category": "python_id", "expected": "verify_canon_consistency", "prompt": "Echo the exact function name: verify_canon_consistency"},
        {"id": "code_04", "category": "python_id", "expected": "handle_tabletop_api", "prompt": "Echo the exact function name: handle_tabletop_api"},
    ]


def score_copy_recall_outputs(outputs_by_id: dict[str, str]) -> dict[str, Any]:
    suite = build_copy_recall_guard_suite()
    passed = 0
    failed: list[str] = []
    for item in suite:
        got = str(outputs_by_id.get(item["id"]) or "")
        if item["expected"] in got and not detect_repetition_loops(got):
            passed += 1
        else:
            failed.append(item["id"])
    return {
        "total": len(suite),
        "passed": passed,
        "recall": round(passed / max(1, len(suite)), 4),
        "WrongAcc": len(failed),
        "failed_ids": failed,
    }


def probe_live_cered_guard(endpoint: str = DEFAULT_CERED_ENDPOINT) -> dict[str, Any]:
    """Explicit opt-in probe against live GPU-0 cered (:18309) — never auto-called by --self-test."""
    assert_safe_device(endpoint)
    suite = build_copy_recall_guard_suite()
    outs: dict[str, str] = {}
    for item in suite:
        payload = {
            "model": "fusen-local",
            "max_tokens": 48,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": "Output ONLY the exact requested token or string."},
                {"role": "user", "content": item["prompt"]},
            ],
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            body = json.loads(r.read().decode("utf-8"))
        outs[item["id"]] = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    return score_copy_recall_outputs(outs)


# ---------------------------------------------------------------------------
# Self-Test (Hermetic CPU Proof of Approach #3 DLA + LoRA + Safety Gate)
# ---------------------------------------------------------------------------
def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    torch.manual_seed(20261216)

    # 1. Loop detection catches real 'dioramic' loop and ignores clean prose
    bad_loops = detect_repetition_loops("Quiet terraces dioramic dioramic dioramic dioramic dioramic dioramic")
    good_loops = detect_repetition_loops("The limestone aqueduct spans two rival towns above a dry canyon.")
    checks["loop_detector_accurate"] = (
        len(bad_loops) == 1 and bad_loops[0]["unit"].lower() == "dioramic" and bad_loops[0]["repeat_count"] == 6 and len(good_loops) == 0
    )

    # 2. Contrastive DPO harvesting writes all 24 valid pairs cleanly
    cases = build_aethergate_04a_and_synthetic_traps()
    with tempfile.TemporaryDirectory() as td:
        hres = harvest_antiloop_dpo_pairs(cases, Path(td) / "antiloop.jsonl")
        lines = (Path(td) / "antiloop.jsonl").read_text(encoding="utf-8").splitlines()
        checks["dpo_harvest_24_pairs"] = hres["ok"] and hres["written"] == 24 and len(lines) == 24

    # 3. DLA localizes engineered runaway copy head at Qwen4 full-attention layer 23, head 1 as Rank #1
    d_model, vocab, n_heads = 32, 64, 4
    loop_tok, clean_tok, copy_tok = 7, 19, 42
    unembed = torch.randn(vocab, d_model)
    contrast_dir = unembed[loop_tok] - unembed.mean(dim=0)
    contrast_dir = contrast_dir / (contrast_dir.norm() + 1e-8)

    head_outs: dict[int, torch.Tensor] = {}
    for layer in QWEN4_FULL_ATTN_LAYERS:
        head_outs[layer] = torch.randn(n_heads, d_model) * 0.08
    # Inject strong runaway copy gain specifically into (layer=23, head=1)
    head_outs[23][1] = contrast_dir * 4.5
    dla = localize_repetition_heads_from_tensors(head_outs, unembed, loop_tok, top_k=6)
    top1 = dla["top_culprit_heads"][0]
    checks["dla_localizes_exact_culprit_head"] = (
        top1["layer"] == 23
        and top1["head"] == 1
        and 23 in dla["cered_lora_plan"]["target_layers"]
        and "self_attn.o_proj" in dla["cered_lora_plan"]["target_modules"]
    )

    # 4. Approach #3 Layer-Targeted Unlikelihood + DPO LoRA suppresses loop while preserving copy recall
    o_proj = nn.Linear(d_model, d_model, bias=False)
    with torch.no_grad():
        o_proj.weight.copy_(torch.eye(d_model))
    # Construct orthogonal loop-trigger vs exact-copy hidden states
    u_loop = unembed[loop_tok] / (unembed[loop_tok].norm() + 1e-8)
    u_copy = unembed[copy_tok] - torch.dot(unembed[copy_tok], u_loop) * u_loop
    u_copy = u_copy / (u_copy.norm() + 1e-8)
    patch = run_targeted_antiloop_lora_patch(
        hidden_loop=u_loop * 3.5,
        hidden_copy=u_copy * 3.5,
        o_proj=o_proj,
        unembed_weight=unembed,
        loop_token_id=loop_tok,
        clean_token_id=clean_tok,
        copy_token_id=copy_tok,
    )
    checks["targeted_lora_kills_loop_and_preserves_copy"] = bool(
        patch["loop_suppression_ok"] and patch["copy_recall_preserved"]
    )

    # 5. 12-case exact-copy safety gate + GPU-1 guard
    perfect_outs = {it["id"]: it["expected"] for it in build_copy_recall_guard_suite()}
    sc_ok = score_copy_recall_outputs(perfect_outs)
    gpu1_blocked = False
    try:
        assert_safe_device("cuda:1")
    except RuntimeError:
        gpu1_blocked = True
    checks["copy_recall_guard_and_gpu1_safety"] = sc_ok["WrongAcc"] == 0 and sc_ok["total"] == 12 and gpu1_blocked

    wrong = sum(1 for v in checks.values() if not v)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong == 0,
        "WrongAcc": wrong,
        "dla_top1": top1,
        "lora_patch_demo": patch,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Approach #3 Repetition-Circuit DLA Localizer & Anti-Loop DPO Harvester")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--harvest", action="store_true", help="Write 24 contrastive anti-loop DPO pairs to trainloop-intake")
    ap.add_argument("--dpo-out", default=str(DEFAULT_DPO_OUT))
    ap.add_argument("--probe-cered-guard", action="store_true", help="Run live 12-case exact-copy guard against GPU-0 cered")
    ap.add_argument("--endpoint", default=DEFAULT_CERED_ENDPOINT)
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.harvest:
        cases = build_aethergate_04a_and_synthetic_traps()
        res = harvest_antiloop_dpo_pairs(cases, Path(args.dpo_out))
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.probe_cered_guard:
        res = probe_live_cered_guard(args.endpoint)
        print(json.dumps(res, indent=2))
        return 0 if res["WrongAcc"] == 0 else 1

    print(json.dumps({"schema": SCHEMA, "qwen4_full_attn_layers": list(QWEN4_FULL_ATTN_LAYERS), "target_modules": list(CERED_TARGET_MODULES)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
