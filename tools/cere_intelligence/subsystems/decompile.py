"""CERE #17 ``cere/decompile`` — Neural Decompiler.

Part A: :func:`evaluate_causal_abstraction` — Interchange Intervention Agreement
(IIA) between a high-level symbolic algorithm and a neural model.

Part B: :func:`decompile_modular_addition_fourier` — an end-to-end pure-numpy
reproduction of the Nanda et al. (2023) "Progress measures for grokking"
Fourier algorithm for ``(a + b) mod p``: discrete-Fourier recovery of key
frequencies, trigonometric-identity fit, causal frequency ablation, and an
independently executable recovered Python program.

Pure stdlib + numpy.  Timestamps are US Eastern Time.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Sequence
from zoneinfo import ZoneInfo

import numpy as np

try:  # lazy / optional: spine may be merged in parallel
    from tools.cere_intelligence.subsystems import spine as _spine
except ImportError:  # pragma: no cover - depends on tree state
    _spine = None

ET = ZoneInfo("America/New_York")


def now_et_iso() -> str:
    """Current time as an Eastern-Time ISO-8601 string (never UTC / ``Z``)."""
    return datetime.now(ET).isoformat()


# =========================================================================== #
# Part A — causal abstraction / interchange intervention agreement
# =========================================================================== #
@dataclass
class InterchangeTrial:
    base_input: Any
    source_input: Any
    variable: str
    site: str
    expected_output: Any
    observed_output: Any
    matched: bool
    error: str = ""


@dataclass
class CausalAbstractionResult:
    overall_iia: float
    per_variable_iia: dict[str, float]
    base_behavioral_agreement: float
    n_interventions: int
    is_faithful: bool
    faithfulness_threshold: float
    trials: list[InterchangeTrial]
    evaluated_at_et: str = field(default_factory=now_et_iso)
    warnings: list[str] = field(default_factory=list)


def _fail_closed(threshold: float, warning: str) -> CausalAbstractionResult:
    return CausalAbstractionResult(
        overall_iia=0.0, per_variable_iia={}, base_behavioral_agreement=0.0,
        n_interventions=0, is_faithful=False, faithfulness_threshold=threshold,
        trials=[], warnings=[warning],
    )


def _stable_key(x: Any) -> Any:
    """Collision-free, hashable identity key for an input.

    ``repr`` of a large ``np.ndarray`` is truncated with ``...`` (>1000
    elements), so distinct arrays could share a key.  Arrays are keyed on
    type, shape, dtype and raw bytes; containers recurse; anything else falls
    back to ``(type, repr)``.
    """
    if isinstance(x, np.ndarray):
        return ("ndarray", type(x), x.shape, str(x.dtype), np.ascontiguousarray(x).tobytes())
    if isinstance(x, np.generic):
        return ("npscalar", type(x), str(x.dtype), x.tobytes())
    if isinstance(x, (tuple, list)):
        return (type(x).__name__, tuple(_stable_key(i) for i in x))
    if isinstance(x, dict):
        return ("dict", tuple(sorted(((_stable_key(k), _stable_key(v)) for k, v in x.items()), key=repr)))
    return (type(x), repr(x))


def evaluate_causal_abstraction(
    high_level_vars_fn: Callable[[Any], dict[str, Any]],
    high_level_output_fn: Callable[[Any, dict[str, Any] | None], Any],
    low_level_run_fn: Callable[[Any, dict[str, Any] | None], tuple[Any, dict[str, Any]]],
    alignment: dict[str, str],
    input_pairs: Sequence[tuple[Any, Any]],
    output_eq: Callable[[Any, Any], bool] | None = None,
    faithfulness_threshold: float = 0.9,
) -> CausalAbstractionResult:
    """Exact IIA of ``alignment`` (high-level variable -> low-level site).

    For every ``(base, source)`` pair and aligned variable ``v``:

    * the high-level model is run on ``base`` with ``v`` set to its value on
      ``source`` (expected output);
    * the neural model is run on ``base`` with the activation at ``alignment[v]``
      patched in from the neural run on ``source`` (observed output).

    ``base_behavioral_agreement`` measures un-intervened agreement on the base
    inputs.  Fails closed on empty inputs/alignment; ``is_faithful`` needs
    both IIA and behavioural agreement ``>= faithfulness_threshold``.
    """
    eq = output_eq or (lambda a, b: bool(a == b))
    pairs = list(input_pairs or [])
    align = dict(alignment or {})
    if not pairs:
        return _fail_closed(faithfulness_threshold, "input_pairs is empty: cannot evaluate (fail-closed)")
    if not align:
        return _fail_closed(faithfulness_threshold, "alignment is empty: cannot evaluate (fail-closed)")

    warnings: list[str] = []
    trials: list[InterchangeTrial] = []
    hits: dict[str, int] = {v: 0 for v in align}
    totals: dict[str, int] = {v: 0 for v in align}

    # --- un-intervened behavioural agreement (distinct base inputs) -------- #
    seen: set[Any] = set()
    agree = 0
    n_base = 0
    for base, _ in pairs:
        key = _stable_key(base)
        if key in seen:
            continue
        seen.add(key)
        n_base += 1
        try:
            out, _acts = low_level_run_fn(base, None)
            agree += int(eq(out, high_level_output_fn(base, None)))
        except Exception as exc:  # noqa: BLE001 - a crash is a disagreement
            warnings.append(f"base evaluation raised {type(exc).__name__}: {exc}")
    base_agreement = agree / n_base if n_base else 0.0

    # --- interchange interventions ---------------------------------------- #
    act_cache: dict[Any, dict[str, Any]] = {}
    for base, source in pairs:
        skey = _stable_key(source)
        try:
            if skey not in act_cache:
                act_cache[skey] = low_level_run_fn(source, None)[1]
            src_acts = act_cache[skey]
            src_vars = high_level_vars_fn(source)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"source evaluation raised {type(exc).__name__}: {exc}")
            for v, site in align.items():
                totals[v] += 1
                trials.append(InterchangeTrial(base, source, v, site, None, None, False, str(exc)))
            continue
        for var, site in align.items():
            totals[var] += 1
            err = ""
            expected: Any = None
            observed: Any = None
            matched = False
            try:
                if var not in src_vars:
                    raise KeyError(f"high-level variable {var!r} missing from high_level_vars_fn output")
                if site not in src_acts:
                    raise KeyError(f"site {site!r} missing from low-level activations")
                expected = high_level_output_fn(base, {var: src_vars[var]})
                observed, _ = low_level_run_fn(base, {site: src_acts[site]})
                matched = bool(eq(observed, expected))
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
                if err not in warnings:
                    warnings.append(err)
            hits[var] += int(matched)
            trials.append(InterchangeTrial(base, source, var, site, expected, observed, matched, err))

    n_int = sum(totals.values())
    per_var = {v: (hits[v] / totals[v] if totals[v] else 0.0) for v in align}
    overall = sum(hits.values()) / n_int if n_int else 0.0
    faithful = bool(
        n_int > 0 and overall >= faithfulness_threshold and base_agreement >= faithfulness_threshold
    )
    if base_agreement >= faithfulness_threshold and overall < faithfulness_threshold:
        warnings.append(
            "behaviourally equivalent but causally unfaithful: base agreement "
            f"{base_agreement:.3f} but IIA {overall:.3f}"
        )
    return CausalAbstractionResult(
        overall_iia=float(overall), per_variable_iia=per_var,
        base_behavioral_agreement=float(base_agreement), n_interventions=n_int,
        is_faithful=faithful, faithfulness_threshold=faithfulness_threshold,
        trials=trials, warnings=warnings,
    )


# =========================================================================== #
# Part B — modular addition Fourier decompiler
# =========================================================================== #
@dataclass
class ModularAdditionModel:
    """Concrete network ``(a, b) -> logits[0..p-1]``.

    ``logits[a, b] = (embed_a[a] * embed_b[b]) @ w_out + b_out`` — a 1-hidden-layer
    network whose hidden units are products of the two token embeddings
    (a bilinear / quadratic activation, as in the grokking literature).
    """

    p: int
    embed_a: np.ndarray  # (p, h)
    embed_b: np.ndarray  # (p, h)
    w_out: np.ndarray  # (h, p)
    b_out: np.ndarray  # (p,)
    description: str = ""

    def forward_logits_table(self) -> np.ndarray:
        """Logits for every pair: shape ``(p, p, p)`` indexed ``[a, b, c]``."""
        hidden = self.embed_a[:, None, :] * self.embed_b[None, :, :]
        return hidden @ self.w_out + self.b_out

    def predict(self, a: int, b: int) -> int:
        h = self.embed_a[a % self.p] * self.embed_b[b % self.p]
        return int(np.argmax(h @ self.w_out + self.b_out))

    def accuracy(self) -> float:
        return logits_accuracy(self.forward_logits_table(), self.p)


def _target_table(p: int) -> np.ndarray:
    idx = np.arange(p)
    return (idx[:, None] + idx[None, :]) % p


def logits_accuracy(logits: np.ndarray, p: int) -> float:
    """Fraction of ``(a, b)`` pairs whose argmax class equals ``(a + b) % p``."""
    return float(np.mean(np.argmax(logits, axis=2) == _target_table(p)))


def build_fourier_modular_addition_model(
    p: int = 17,
    key_frequencies: Sequence[int] = (1, 3, 5),
    noise_std: float = 0.02,
    seed: int = 42,
    amplitudes: Sequence[float] | None = None,
    n_noise_units: int = 8,
) -> ModularAdditionModel:
    """Hand-construct a Fourier-feature network for ``(a + b) mod p``.

    For each key frequency ``k`` (``w = 2*pi*k/p``) four hidden units multiply
    the embedding coordinates ``cos/sin(w a)`` with ``cos/sin(w b)`` and the
    output layer projects them onto ``cos/sin(w c)``, giving
    ``logits[a, b, c] = A_k * cos(w (a + b - c))``.  Gaussian noise
    (``noise_std``) perturbs every weight and extra random hidden units add
    small energy at all other frequencies.  Valid key frequencies are
    ``1 .. p // 2``; for even ``p`` the top one is the self-conjugate Nyquist
    frequency.  Requires ``p >= 3``.
    """
    if p < 3:
        raise ValueError("p must be >= 3")
    keys = [int(k) for k in key_frequencies]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("key_frequencies must be non-empty and unique")
    if any(k < 1 or k > p // 2 for k in keys):
        raise ValueError(f"key frequencies must be in 1..{p // 2} for p={p}")
    amps = [1.0] * len(keys) if amplitudes is None else [float(x) for x in amplitudes]
    if len(amps) != len(keys):
        raise ValueError("amplitudes must match key_frequencies")
    if noise_std < 0:
        raise ValueError("noise_std must be >= 0")
    rng = np.random.default_rng(seed)
    x = np.arange(p)
    ea_cols: list[np.ndarray] = []
    eb_cols: list[np.ndarray] = []
    wo_rows: list[np.ndarray] = []
    for k, amp in zip(keys, amps):
        w = 2.0 * math.pi * k / p
        ca, sa = np.cos(w * x), np.sin(w * x)
        cc, sc = np.cos(w * x), np.sin(w * x)
        # cos(a+b) cos c + sin(a+b) sin c = cos(a+b-c)
        ea_cols += [ca, sa, sa, ca]
        eb_cols += [ca, sa, ca, sa]
        wo_rows += [amp * cc, -amp * cc, amp * sc, amp * sc]
    for _ in range(max(0, int(n_noise_units))):
        ea_cols.append(rng.normal(0.0, 1.0, p))
        eb_cols.append(rng.normal(0.0, 1.0, p))
        wo_rows.append(rng.normal(0.0, 1.0, p) * noise_std)
    ea = np.stack(ea_cols, axis=1)
    eb = np.stack(eb_cols, axis=1)
    wo = np.stack(wo_rows, axis=0)
    ea = ea + rng.normal(0.0, noise_std, ea.shape)
    eb = eb + rng.normal(0.0, noise_std, eb.shape)
    wo = wo + rng.normal(0.0, noise_std, wo.shape)
    return ModularAdditionModel(
        p=p, embed_a=ea, embed_b=eb, w_out=wo, b_out=np.zeros(p),
        description=f"hand-built Fourier network keys={sorted(keys)} noise_std={noise_std}",
    )


def train_modular_addition_mlp(
    p: int = 11,
    hidden_dim: int = 48,
    lr: float = 0.05,
    weight_decay: float = 0.02,
    epochs: int = 600,
    train_fraction: float = 0.75,
    seed: int = 42,
) -> ModularAdditionModel:
    """Train a bilinear MLP on ``(a + b) mod p`` in pure numpy.

    Full-batch Adam on cross-entropy over a random ``train_fraction`` of all
    pairs, with *decoupled* per-step multiplicative weight decay
    (``w *= 1 - weight_decay``, AdamW-style).  The decay is what drives the
    network from memorisation to the sparse Fourier solution (grokking).
    """
    if p < 3:
        raise ValueError("p must be >= 3")
    if not 0.0 < train_fraction <= 1.0:
        raise ValueError("train_fraction must be in (0, 1]")
    if hidden_dim < 1 or epochs < 1:
        raise ValueError("hidden_dim and epochs must be >= 1")
    rng = np.random.default_rng(seed)
    pairs = np.array([(a, b) for a in range(p) for b in range(p)])
    n_train = max(1, int(round(train_fraction * len(pairs))))
    tr = pairs[rng.permutation(len(pairs))[:n_train]]
    ia, ib = tr[:, 0], tr[:, 1]
    n = len(tr)
    oa, ob = np.eye(p)[ia], np.eye(p)[ib]
    oy = np.eye(p)[(ia + ib) % p]
    scale = 0.3
    params = [
        rng.normal(0.0, scale, (p, hidden_dim)),
        rng.normal(0.0, scale, (p, hidden_dim)),
        rng.normal(0.0, scale, (hidden_dim, p)),
        np.zeros(p),
    ]
    ea, eb, wo, bo = params
    m = [np.zeros_like(q) for q in params]
    v = [np.zeros_like(q) for q in params]
    beta1, beta2, eps = 0.9, 0.98, 1e-8
    for t in range(1, epochs + 1):
        ha, hb = ea[ia], eb[ib]
        hid = ha * hb
        lg = hid @ wo + bo
        lg = lg - lg.max(axis=1, keepdims=True)
        pr = np.exp(lg)
        pr /= pr.sum(axis=1, keepdims=True)
        dl = (pr - oy) / n
        dh = dl @ wo.T
        grads = [oa.T @ (dh * hb), ob.T @ (dh * ha), hid.T @ dl, dl.sum(axis=0)]
        for i, g in enumerate(grads):
            m[i] = beta1 * m[i] + (1 - beta1) * g
            v[i] = beta2 * v[i] + (1 - beta2) * g * g
            params[i] -= lr * (m[i] / (1 - beta1**t)) / (np.sqrt(v[i] / (1 - beta2**t)) + eps)
            if i < 3:
                params[i] *= 1.0 - weight_decay
    return ModularAdditionModel(
        p=p, embed_a=ea, embed_b=eb, w_out=wo, b_out=bo,
        description=(f"numpy-trained bilinear MLP p={p} hidden={hidden_dim} "
                     f"wd={weight_decay} epochs={epochs} seed={seed}"),
    )


# --------------------------------------------------------------------------- #
# Decompiler
# --------------------------------------------------------------------------- #
@dataclass
class FourierDecompilationResult:
    p: int
    baseline_accuracy: float
    key_frequencies: list[int]
    diagonal_energy_fractions: dict[int, float]
    key_energy_fraction: float
    trig_identity_max_error: float
    trig_fit_r2: float
    frequency_amplitudes: dict[int, float]
    ablated_key_accuracy: float
    ablated_non_key_accuracy: float
    causal_ablation_passed: bool
    recovered_python_code: str
    recovered_code_is_safe: bool
    recovered_algorithm_accuracy: float | None
    decompiled_at_et: str = field(default_factory=now_et_iso)
    warnings: list[str] = field(default_factory=list)


def _diagonal_energy(logits: np.ndarray, p: int) -> dict[int, float]:
    """Energy of the ``(k, k)`` / ``(-k, -k)`` modes of the (a, b) DFT, per k.

    Covers ``k = 1 .. p // 2``.  For even ``p`` the Nyquist frequency
    ``k = p / 2`` is its own conjugate (``k == p - k``), so its single mode is
    counted once (weight 1) rather than twice.
    """
    spec = np.fft.fft2(logits, axes=(0, 1))
    out: dict[int, float] = {}
    for k in range(1, p // 2 + 1):
        e = float(np.sum(np.abs(spec[k, k]) ** 2))
        if (-k) % p != k:  # conjugate partner is a distinct mode
            e += float(np.sum(np.abs(spec[-k, -k]) ** 2))
        out[k] = e
    return out


def _mode_masks(p: int, keys: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Boolean ``(p, p)`` masks over (u, v) modes.

    ``involves_key[u, v]`` — u or v is ``±k`` for some key ``k``.
    ``key_only[u, v]`` — DC mode, or both u and v are ``±k`` key modes.
    """
    key_axis = np.zeros(p, dtype=bool)
    for k in keys:
        key_axis[k % p] = True
        key_axis[(-k) % p] = True
    involves = key_axis[:, None] | key_axis[None, :]
    key_only = key_axis[:, None] & key_axis[None, :]
    key_only[0, 0] = True
    return involves, key_only


def _apply_mode_mask(logits: np.ndarray, keep: np.ndarray) -> np.ndarray:
    spec = np.fft.fft2(logits, axes=(0, 1))
    spec = spec * keep[:, :, None]
    return np.real(np.fft.ifft2(spec, axes=(0, 1)))


def _trig_identity_error(p: int, keys: Sequence[int]) -> float:
    a = np.arange(p)[:, None]
    b = np.arange(p)[None, :]
    worst = 0.0
    for k in keys:
        w = 2.0 * math.pi * k / p
        lhs_c = np.cos(w * (a + b))
        rhs_c = np.cos(w * a) * np.cos(w * b) - np.sin(w * a) * np.sin(w * b)
        lhs_s = np.sin(w * (a + b))
        rhs_s = np.sin(w * a) * np.cos(w * b) + np.cos(w * a) * np.sin(w * b)
        worst = max(worst, float(np.max(np.abs(lhs_c - rhs_c))), float(np.max(np.abs(lhs_s - rhs_s))))
    return worst


def _trig_basis(p: int, k: int) -> np.ndarray:
    """``phi_k(a, b, c)`` built from the product identities, shape ``(p, p, p)``."""
    w = 2.0 * math.pi * k / p
    x = np.arange(p)
    ca, sa = np.cos(w * x)[:, None, None], np.sin(w * x)[:, None, None]
    cb, sb = np.cos(w * x)[None, :, None], np.sin(w * x)[None, :, None]
    cc, sc = np.cos(w * x)[None, None, :], np.sin(w * x)[None, None, :]
    return (ca * cb - sa * sb) * cc + (sa * cb + ca * sb) * sc


def generate_recovered_code(p: int, amplitudes: dict[int, float]) -> str:
    """Standalone stdlib-only source for the recovered algorithm."""
    items = ", ".join(f"({int(k)}, {float(a)!r})" for k, a in sorted(amplitudes.items()))
    return (
        "import math\n"
        "from math import cos, sin, pi\n\n"
        f"P = {int(p)}\n"
        f"FREQUENCIES = ({items}{',' if len(amplitudes) == 1 else ''})\n\n\n"
        "def modular_add_recovered(a: int, b: int) -> int:\n"
        '    """(a + b) mod P via the recovered Fourier algorithm (no neural weights)."""\n'
        "    best_c = 0\n"
        "    best_logit = None\n"
        "    for c in range(P):\n"
        "        logit = 0.0\n"
        "        for k, amp in FREQUENCIES:\n"
        "            w = 2.0 * pi * k / P\n"
        "            cos_ab = cos(w * a) * cos(w * b) - sin(w * a) * sin(w * b)\n"
        "            sin_ab = sin(w * a) * cos(w * b) + cos(w * a) * sin(w * b)\n"
        "            logit += amp * (cos_ab * cos(w * c) + sin_ab * sin(w * c))\n"
        "        if best_logit is None or logit > best_logit + 1e-9:\n"
        "            best_logit = logit\n"
        "            best_c = c\n"
        "    return best_c\n"
    )


_ALLOWED_CALLS = {"cos", "sin", "range", "len", "int", "float", "abs", "max", "min", "sum", "round"}
_ALLOWED_IMPORT_NAMES = {"cos", "sin", "pi", "sqrt"}


def validate_recovered_code(source: str) -> tuple[bool, list[str]]:
    """AST-check generated code: ``math`` imports only, whitelisted calls, no dunders."""
    problems: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, [f"syntax error: {exc}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name != "math":
                    problems.append(f"unsafe import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module != "math":
                problems.append(f"unsafe import from: {node.module}")
            else:
                for alias in node.names:
                    if alias.name not in _ALLOWED_IMPORT_NAMES:
                        problems.append(f"unexpected math import: {alias.name}")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                if fn.id not in _ALLOWED_CALLS:
                    problems.append(f"unsafe call: {fn.id}")
            elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "math":
                pass
            else:
                problems.append("unsafe call target")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            problems.append(f"dunder attribute: {node.attr}")
        elif isinstance(node, ast.Name) and node.id.startswith("__"):
            problems.append(f"dunder name: {node.id}")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.Lambda, ast.Await, ast.Yield)):
            problems.append(f"disallowed construct: {type(node).__name__}")
    return not problems, problems


def execute_recovered_code(source: str, p: int) -> float:
    """Run validated source in an isolated namespace; accuracy over all pairs."""
    ok, problems = validate_recovered_code(source)
    if not ok:
        raise ValueError("unsafe recovered code: " + "; ".join(problems))
    import math as _math

    namespace: dict[str, Any] = {
        "__builtins__": {
            "range": range, "len": len, "int": int, "float": float, "abs": abs,
            "max": max, "min": min, "sum": sum, "round": round,
            "__import__": lambda name, *a, **k: _math if name == "math" else (_ for _ in ()).throw(
                ImportError(name)),
        }
    }
    exec(compile(source, "<recovered_modular_add>", "exec"), namespace)  # noqa: S102 - validated above
    fn = namespace["modular_add_recovered"]
    correct = sum(int(fn(a, b) == (a + b) % p) for a in range(p) for b in range(p))
    return correct / float(p * p)


def decompile_modular_addition_fourier(
    model: ModularAdditionModel,
    energy_threshold: float = 0.85,
    max_frequencies: int | None = None,
    verify_recovered_code: bool = True,
) -> FourierDecompilationResult:
    """Recover the Fourier algorithm implemented by ``model``.

    1. DFT of the logit tensor over ``(a, b)``; key frequencies are the
       smallest set of diagonal ``(k, k)`` modes covering ``energy_threshold``
       of the non-DC diagonal spectral energy (capped by ``max_frequencies``).
    2. Verify the product-to-sum trig identities and least-squares fit the
       logits onto ``phi_k(a, b, c)`` (amplitudes + R^2).
    3. Causal frequency ablation in the Fourier domain.
    4. Emit and (optionally) execute a weight-free Python program.
    """
    if not 0.0 < energy_threshold <= 1.0:
        raise ValueError("energy_threshold must be in (0, 1]")
    if max_frequencies is not None and max_frequencies < 1:
        raise ValueError("max_frequencies must be >= 1 or None")
    p = int(model.p)
    warnings: list[str] = []
    logits = model.forward_logits_table()
    if logits.shape != (p, p, p) or not np.all(np.isfinite(logits)):
        raise ValueError("model logits must be finite with shape (p, p, p)")
    baseline = logits_accuracy(logits, p)

    energy = _diagonal_energy(logits, p)
    total_e = sum(energy.values())
    if total_e <= 1e-18:
        warnings.append("no diagonal Fourier energy: no key frequencies recovered")
        fractions = {k: 0.0 for k in energy}
        keys: list[int] = []
    else:
        fractions = {k: e / total_e for k, e in energy.items()}
        ranked = sorted(fractions, key=lambda k: (-fractions[k], k))
        keys, cum = [], 0.0
        for k in ranked:
            keys.append(k)
            cum += fractions[k]
            if cum >= energy_threshold - 1e-12:
                break
            if max_frequencies is not None and len(keys) >= max_frequencies:
                break
        if max_frequencies is not None and len(keys) > max_frequencies:
            keys = keys[:max_frequencies]
        keys = sorted(keys)
    key_fraction = float(sum(fractions.get(k, 0.0) for k in keys))
    if keys and key_fraction < energy_threshold - 1e-12:
        warnings.append(
            f"key frequencies explain {key_fraction:.3f} < threshold {energy_threshold:.3f} (capped)"
        )

    identity_err = _trig_identity_error(p, keys)

    amplitudes: dict[int, float] = {}
    r2 = 0.0
    if keys:
        cols = [_trig_basis(p, k).reshape(-1) for k in keys]
        design = np.stack(cols + [np.ones(p**3)], axis=1)
        y = logits.reshape(-1)
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        amplitudes = {k: float(c) for k, c in zip(keys, coef[:-1])}
        resid = y - design @ coef
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 1e-18 else 0.0
        r2 = float(max(0.0, min(1.0, r2)))

    if keys:
        involves, key_only = _mode_masks(p, keys)
        key_ablated = logits_accuracy(_apply_mode_mask(logits, ~involves), p)
        non_key_ablated = logits_accuracy(_apply_mode_mask(logits, key_only), p)
    else:
        key_ablated = non_key_ablated = baseline
    passed = bool(
        keys
        and key_ablated < baseline - 0.5
        and non_key_ablated >= baseline - 0.05
    )

    code = generate_recovered_code(p, amplitudes)
    safe, problems = validate_recovered_code(code)
    if not safe:
        warnings.extend(problems)
    rec_acc: float | None = None
    if verify_recovered_code and safe and keys:
        rec_acc = execute_recovered_code(code, p)

    return FourierDecompilationResult(
        p=p, baseline_accuracy=baseline, key_frequencies=keys,
        diagonal_energy_fractions=fractions, key_energy_fraction=key_fraction,
        trig_identity_max_error=identity_err, trig_fit_r2=r2,
        frequency_amplitudes=amplitudes, ablated_key_accuracy=key_ablated,
        ablated_non_key_accuracy=non_key_ablated, causal_ablation_passed=passed,
        recovered_python_code=code, recovered_code_is_safe=safe,
        recovered_algorithm_accuracy=rec_acc, warnings=warnings,
    )
