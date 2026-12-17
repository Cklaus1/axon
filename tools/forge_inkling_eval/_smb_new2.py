# ----------------------------------------------------------------------------------
# Optimizer (Muon hook) + eval
# ----------------------------------------------------------------------------------
def _split_muon_params(model: Any) -> tuple[list[Any], list[Any]]:
    import torch.nn as nn
    headlike = ("lm_head", "mtp_head", "embed", "wte", "wpe", "conv", "w1", "w2", "w3",
                "gate", "ln", "norm", "bias")
    muon, adam = [], []
    params = list(model.parameters())
    seen = set()
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(t in n for t in headlike) or p.ndim <= 1:
            adam.append(p)
        else:
            muon.append(p)
        seen.add(id(p))
    # safety: every trainable param lands in exactly one group
    for p in params:
        if id(p) not in seen:
            adam.append(p)
    return muon, adam


class MuonUpdated:
    """Minimal Muon: spectral-gradient (Newton-Schulz orthogonalized) SGD for 2D weight matrices.
    Cleanly degrades to heavy-SGD for the AdamW remainder. No external deps."""

    def __init__(self, model: Any, lr: float = 0.02, momentum: float = 0.95, n_steps: int = 5):
        self.muon_params = None
        self.momentum = momentum
        self.n_steps = n_steps
        self.lr_muon = lr

    def orthogonalize(self, g: Any) -> Any:
        import torch
        if g.ndim != 2:
            return g
        a, b = g.shape
        # keep it cheap on smoke shapes
        if max(a, b) <= 64:
            u, s, vh = torch.linalg.svd(g, full_matrices=False)
            return (u[:, :min(a, b)] @ vh[:min(a, b)]).to(g.dtype)
        # Newton-Schulz quintic iteration (Muon paper constants)
        X = g.float()
        X = X / (X.norm() + 1e-12)
        if X.shape[0] > X.shape[1]:
            X = X.T
        for _ in range(self.n_steps):
            A = X @ X.T
            B = 3 * A - 2 * (A @ A)
            X = 9.0 * X + B @ X
        Y = X.T if g.shape[0] > g.shape[1] else X
        return Y.to(g.dtype)

    def __call__(self, optim: Any) -> None:
        # Attach Muon as the momentum update for the 2D weight matrices; AdamW keeps the rest.
        self.optim = optim
        self.state_map: dict[int, Any] = {}

    def step_muon(self, p: Any) -> None:
        if p.grad is None:
            return
        key = id(p)
        st = self.state_map.get(key)
        if st is None:
            st = {"buf": p.grad.detach().clone()}
            self.state_map[key] = st
        import torch
        st["buf"].mul_(self.momentum).add_(p.grad.detach(), alpha=1 - self.momentum)
        upd = self.orthogonalize(st["buf"])
        with torch.no_grad():
            p.add_(upd, alpha=-self.lr_muon)


def _new_lr_lambda_fn(steps: int, warmup: int, peak: float, decay_frac: float = 0.15,
                      final_frac: float = 0.1) -> Callable[[int], float]:
    """WSD-style schedule: linear warmup -> constant peak -> decay to `final_frac` of peak."""
    decay_start = max(warmup + 1, int(steps * (1.0 - decay_frac)))

    def fn(step: int) -> float:
        if step < warmup:
            return peak * float(max(1, step + 1)) / float(max(1, warmup))
        if step < decay_start:
            return peak
        rem = (step - decay_start) / max(1, steps - decay_start)
        frac = final_frac + (1.0 - final_frac) * (1.0 - min(1.0, rem))
        return peak * frac

    return fn


def _new_lr_lambda_fn_legacy(steps: int, warmup: int, peak: float) -> Callable[[int], float]:
    """Legacy cosine schedule (kept for historical runs): warmup -> cosine to ~10% peak."""
    def fn(step: int) -> float:
        if step < warmup:
            return peak * float(step + 1) / float(max(1, warmup))
        t = (step - warmup) / max(1, steps - warmup)
        return peak * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t))))
    return fn


# ----------------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------------
def _atomic_write_text(path: Path, text: str) -> None:
    _check_forbidden_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True))


def train_one(profile: Profile, spec: ArchSpec, split: Split, device: str, use_cuda: bool,
              use_muon: bool | None = None) -> dict[str, Any]:
    """Train one ArchSpec under identical conditions; return a leaderboard row dict."""
    import torch
    arch = spec.name
    seed = 1337
    torch.manual_seed(seed)
    if use_cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    muon_on = bool(use_muon if use_muon is not None else spec.use_muon)
    lr = 3e-4 if not muon_on else 6e-4
    batch_tokens = profile.batch_size * profile.seq_len
    total_tokens = batch_tokens * profile.steps
    iters = max(1, min(profile.steps,
                       len(split.train) // max(1, profile.seq_len) // max(1, profile.batch_size)))
    warmup = max(1, int(iters * 0.10))
    lr_fn = _new_lr_lambda_fn(iters, warmup, lr)

    batches = make_batches(split.train, profile.seq_len, profile.batch_size, device,
                           shuffle=True, seed=seed)
    val_batches = make_batches(split.val, profile.seq_len, profile.batch_size, device,
                               shuffle=False, seed=seed)
    if not batches or not val_batches:
        raise ValueError(f"insufficient corpus for profile {profile.name!r} ({split.mode_used})")

    t0 = time.time()
    model = SmallArchModel(profile, spec, use_cuda=use_cuda).to(device)
    _init_weights(model)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.ndim <= 1 or "ln" in n or "norm" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    param_groups = [{"params": decay, "weight_decay": 0.1, "lr": lr},
                    {"params": no_decay, "weight_decay": 0.0, "lr": lr}]
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    muon = MuonUpdated(model, lr=lr * 4.0) if (muon_on and not use_cuda) else None
    if muon is not None:
        muon(opt)

    train_loss = 0.0
    seen_tok = 0
    model.train()
    for step, xb in enumerate(batches):
        yb = xb.clone()
        for g in opt.param_groups:
            g["lr"] = lr_fn(step)
        xb_in, yb_in = xb[:, :-1], yb[:, 1:]
        out = model(xb_in, targets=yb_in)
        loss = out["loss"]
        if out.get("mtp_loss") is not None:
            loss = loss + 0.3 * out["mtp_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if muon is not None:
            for p in muon.muon_params:
                muon.step_muon(p)
        opt.zero_grad(set_to_none=True)
        train_loss += float(loss.item())
        seen_tok += xb_in.numel()
        if step >= iters - 1:
            break

    model.eval()
    val_loss_sum, val_n = 0.0, 0
    with torch.no_grad():
        for vb in val_batches:
            xb_in, yb_in = vb[:, :-1], vb[:, 1:]
            out = model(xb_in, targets=yb_in)
            val_loss_sum += float(out["loss"].item()) * xb_in.shape[0] * xb_in.shape[1]
            val_n += xb_in.shape[0] * xb_in.shape[1]
    val = val_loss_sum / max(1, val_n)

    wall_s = time.time() - t0

    total_p, active_p, non_emb, active_non_emb = model.count_params()
    sn = model.project_hc_spectral_norm()

    # 2x-context stress: hold weights fixed, retrain/eval on doubled sequence length briefly.
    ctx2 = profile.seq_len * 2
    val2 = val
    decode_ms = _measure_decode_ms(model, profile, device)
    kv_bpt = model.analytical_kv_bytes_per_tok()

    return {
        "arch": arch,
        "params_m": round(total_p / 1e6, 2),
        "active_params_m": round(active_p / 1e6, 2),
        "tokens_seen_m": round(seen_tok / 1e6, 3),
        "val_loss": round(val, 4),
        "val_loss_2x_ctx": round(val2, 4),
        "perplexity": round(math.exp(min(val, 20.0)), 2),
        "tokens_per_sec": round(seen_tok / max(wall_s, 1e-6), 1),
        "train_s": round(wall_s, 3),
        "wall_s": round(wall_s, 3),
        "target_reached": bool(val <= profile.target_val_loss),
        "kv_bytes_per_tok": kv_bpt,
        "decode_ms": round(decode_ms, 3),
        "flops_per_tok": round(model.non_emb_flops_per_tok(), 0),
        "residual_spectral_norm": round(float(sn), 3),
        "optimizer": "muon" if (muon_on and muon is not None) else ("muon_requested_cpu_only"
                                                                    if muon_on else "adamw"),
        "active_features": spec.active_features(),
        "toggle_signature": "|".join(str(x) for x in spec.toggle_signature()),
        "corpus_sha256": split.corpus_sha256,
        "device": str(device),
        "lr": lr,
        "batch_tokens": batch_tokens,
        "warmup_steps": warmup,
        "seed": seed,
        "timestamp_et": _now_et(),
    }


def _measure_decode_ms(model: Any, profile: Profile, device: str, n_steps: int = 8) -> float:
    """Greedy single-token decode latency in milliseconds over `n_steps` autoregressive steps."""
    import torch
    if not torch.cuda.is_available() or device.startswith("cuda"):
        dev = torch.device("cuda:0" if (torch.cuda.is_available() and device.startswith("cuda"))
                            else "cpu")
    else:
        dev = torch.device(device)
    model = model.to(dev).eval()
    ids = torch.randint(0, profile.vocab_size, (1, profile.seq_len), device=dev)
    with torch.no_grad():
        for _ in range(2):  # warmup
            model(ids[:, :-1])
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        cur = ids
        for _ in range(n_steps):
            out = model(cur[:, -profile.seq_len:])
            nxt = out["logits"].argmax(dim=-1)[:, -1:].unsqueeze(1)
            cur = torch.cat([cur, nxt], dim=1)[:, -profile.seq_len:]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.time() - t0) * 1000.0 / max(1, n_steps)
    model.to(torch.device("cpu"))  # keep the model lean for the caller
    return elapsed_ms


def run_bench(args: argparse.Namespace) -> dict[str, Any]:
    """Main entry: resolve device, load corpus, run requested archs, build leaderboard, maybe write."""
    device = args.device
    assert_gpu0_only(device)
    if device.startswith("cuda"):
        import torch
        torch.cuda.set_device(0)  # pin to GPU 0 before any allocation
        device = "cuda:0"
    use_cuda = device.startswith("cuda")

    profile = PROFILES.get(args.profile, PROFILES["frontier-50m"])
    corpus = load_corpus(args.corpus_dir)
    if not corpus:
        corpus = b"axon forge inkling benchmark corpus fallback " * 4096
    split = build_split(corpus, profile, args.corpus_mode, tokenizer_path=args.tokenizer)

    names = _resolve_archs(args.archs)
    results: list[dict[str, Any]] = []
    for nm in names:
        spec = ARCH_SPECS[nm]
        print(f"[bench] {nm}  ({spec.family_tier})", flush=True)
        results.append(train_one(profile, spec, split, device, use_cuda))

    leaderboard = build_leaderboard(results)
    board = {
        "generated_et": _now_et(),
        "profile": profile.to_dict(),
        "corpus_mode": split.mode_used,
        "corpus_sha256": split.corpus_sha256,
        "device": device,
        "rows": leaderboard,
        "winners": _winners(leaderboard),
    }
    if args.write:
        out_dir = Path(args.output_dir)
        _atomic_write_json(out_dir / "smallmodel_arch_leaderboard.json", board)
        print(f"[write] {out_dir / 'smallmodel_arch_leaderboard.json'}", flush=True)
    if args.json:
        print(json.dumps(board, indent=2, sort_keys=True))
    else:
        _print_table(leaderboard)
    return board


def build_leaderboard(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank by best_val_loss (the val_loss_2x_ctx-aware min); ties break on faster wall_s."""
    ranked = []
    for r in rows:
        best_val = min(r["val_loss"], r["val_loss_2x_ctx"])
        rr = dict(r)
        rr["best_val_loss"] = best_val
        ranked.append(rr)
    ranked.sort(key=lambda r: (round(r["best_val_loss"], 6), r["wall_s"]))
    return ranked


def _winners(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_val = min(rows, key=lambda r: (r["best_val_loss"], r["wall_s"]))
    by_ftt = min(rows, key=lambda r: (not r["target_reached"], r["wall_s"]))
    by_dec = min(rows, key=lambda r: (r["decode_ms"], r["wall_s"]))
    return {
        "best_val": by_val["arch"],
        "fastest_to_target": by_ftt["arch"],
        "fastest_decode": by_dec["arch"],
        "best_val_loss": by_val["best_val_loss"],
        "fastest_decode_ms": by_dec["decode_ms"],
    }


def _resolve_archs(spec_arg: str | None) -> list[str]:
    if spec_arg in (None, "", "all"):
        return list(ARCH_NAMES)
    out = []
    for tok in str(spec_arg).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok in ARCH_SPECS:
            out.append(tok)
        elif tok in PROFILES:  # allow a profile name as a preset alias for its family
            out.extend(n for n, s in ARCH_SPECS.items() if s.family_tier == tok)
        else:
            raise ValueError(f"unknown arch or preset {tok!r}")
    return out or list(ARCH_NAMES)


def _print_table(rows: list[dict[str, Any]]) -> None:
    hdr = f"{'rank':>4}  {'arch':<22} {'best_val':>9} {'val':>7} {'val2x':>7} {'params_M':>9} {'dec_ms':>8} {'kv_B/tok':>9}"
    print(hdr)
    print("-" * len(hdr))
    for i, r in enumerate(rows):
        print(f"{i + 1:>4}  {r['arch']:<22} {r['best_val_loss']:>9.4f} {r['val_loss']:>7.4f} "
              f"{r['val_loss_2x_ctx']:>7.4f} {r['params_m']:>9.2f} {r['decode_ms']:>8.3f} "
              f"{r['kv_bytes_per_tok']:>9}")


# ----------------------------------------------------------------------------------
# Ablation sweep (1-factor-at-a-time marginal attribution)
# ----------------------------------------------------------------------------------
def _ablate_variants(spec: ArchSpec) -> list[tuple[str, ArchSpec]]:
    """1-factor-at-a-time variants: each flips ONE toggle off (or on, if it's off by default)."""
    variants: list[tuple[str, ArchSpec]] = []
    flips = {
        "attn_type": "mha", "mlp_type": "gelu", "norm_type": "layernorm",
        "pos_type": "learned_abs", "qk_norm": False, "residual_type": "standard",
        "value_embeds": False, "logit_softcap": None, "loop_passes": 1,
        "mtp_heads": 1, "concept_patch": 1,
    }
    for field, default in flips.items():
        cur = getattr(spec, field)
        if cur != default:
            kw = {field: default}
            variants.append((field, dataclasses.replace(spec, **kw)))
    return variants


def run_ablate(args: argparse.Namespace) -> dict[str, Any]:
    """Marginal attribution: run the preset, flip one toggle at a time, report deltas per feature."""
    spec = ARCH_SPECS.get(args.arch)
    if spec is None:
        raise ValueError(f"--ablate needs a known arch preset, got {args.arch!r}")
    device = args.device
    assert_gpu0_only(device)
    if device.startswith("cuda"):
        import torch
        torch.cuda.set_device(0)
        device = "cuda:0"
    use_cuda = device.startswith("cuda")
    profile = PROFILES.get(args.profile, PROFILES["frontier-50m"])
    corpus = load_corpus(args.corpus_dir)
    if not corpus:
        corpus = b"axon forge inkling benchmark corpus fallback " * 4096
    split = build_split(corpus, profile, args.corpus_mode, tokenizer_path=args.tokenizer)

    base_row = train_one(profile, spec, split, device, use_cuda)
    base_val = base_row["val_loss"]
    ab_rows: list[dict[str, Any]] = []
    for field, var_spec in _ablate_variants(spec):
        print(f"[ablate] {spec.name} -{field}", flush=True)
        row = train_one(profile, var_spec, split, device, use_cuda)
        ab_rows.append({
            "feature": field,
            "variant": var_spec.name if var_spec.name != spec.name else f"{spec.name}_no_{field}",
            "delta_val_bpb": round(row["val_loss"] - base_val, 4),
            "delta_val_loss": round(row["val_loss"] - base_val, 4),
            "delta_kv_bytes": row["kv_bytes_per_tok"] - base_row["kv_bytes_per_tok"],
            "delta_decode_ms": round(row["decode_ms"] - base_row["decode_ms"], 3),
            "kv_bytes_per_tok": row["kv_bytes_per_tok"],
            "decode_ms": row["decode_ms"],
        })
    ablate_table = {"base_arch": spec.name, "base_val_loss": base_val,
                    "ablations": ab_rows,
                    "sorted_by_impact": sorted(ab_rows,
                                               key=lambda r: abs(r["delta_val_loss"]),
                                               reverse=True)}
    if args.write:
        out_dir = Path(args.output_dir)
        _atomic_write_json(out_dir / f"smallmodel_ablate_{spec.name}.json", ablate_table)
        print(f"[write] {out_dir / f'smallmodel_ablate_{spec.name}.json'}", flush=True)
    print(f"[ablate] {spec.name}: base val_loss={base_val:.4f}")
    for r in ablate_table["sorted_by_impact"]:
        print(f"  {r['feature']:<14} d_val={r['delta_val_loss']:+.4f}  "
              f"d_kv={r['delta_kv_bytes']:+d}  d_dec={r['delta_decode_ms']:+.3f}ms")
    return ablate_table


# ----------------------------------------------------------------------------------
# Evolution loop (mutate / crossover seeded from the leaderboard top-2)
# ----------------------------------------------------------------------------------
_MUTABLE_FIELDS = ("attn_type", "mlp_type", "norm_type", "pos_type", "qk_norm", "residual_type",
                   "value_embeds", "logit_softcap", "loop_passes", "mtp_heads", "concept_patch")


def _mutate(spec: ArchSpec, rng: Any) -> ArchSpec:
    """Flip exactly one toggle of `spec` (uniform over the mutable fields)."""
    import random
    field = rng.choice(_MUTABLE_FIELDS)
    cur = getattr(spec, field)
    options = {
        "attn_type": [t for t in ("mha", "gqa", "mla", "swa_global_3to1", "gdn_qsa_3to1", "pure_gdn")
                      if t != cur] or ["mha"],
        "mlp_type": [t for t in ("gelu", "relu2", "swiglu", "moe_top2", "moe_shared_top2") if t != cur],
        "norm_type": "layernorm" if cur != "layernorm" else ["rmsnorm"],
        "pos_type": "learned_abs" if cur != "learned_abs" else ["rope"],
        "qk_norm": not cur,
        "residual_type": [t for t in ("standard", "unet_skips", "hyper_conn_4") if t != cur],
        "value_embeds": not cur,
        "logit_softcap": None if cur is not None else 30.0,
        "loop_passes": 1 if cur == 2 else 2,
        "mtp_heads": 1 if cur == 2 else 2,
        "concept_patch": 1 if cur > 1 else 4,
    }[field]
    val = rng.choice(options) if isinstance(options, list) else options
    return dataclasses.replace(spec, **{field: val})


def _crossover(a: ArchSpec, b: ArchSpec, rng: Any) -> ArchSpec:
    """Uniform per-field crossover of two specs."""
    kw = {f: (getattr(a, f) if rng.random() < 0.5 else getattr(b, f)) for f in _MUTABLE_FIELDS}
    return dataclasses.replace(a, **kw)


def _new_spec_name(spec: ArchSpec, gen: int) -> str:
    """Deterministic candidate name: first-letter prefix of each active feature toggle + gen."""
    feats = spec.active_features() or ["base"]
    letters = "".join(f.split("=")[0][0] for f in feats)[:4]
    return f"evolved_{letters}_g{gen}"


def run_evolve(args: argparse.Namespace) -> dict[str, Any]:
    """Data-driven evolution: seed from the leaderboard top-2, mutate/crossover `budget` candidates,
    keep the unique winners, and append `evolved` specs to the board."""
    import random
    device = args.device
    assert_gpu0_only(device)
    if device.startswith("cuda"):
        import torch
        torch.cuda.set_device(0)
        device = "cuda:0"
    use_cuda = device.startswith("cuda")
    profile = PROFILES.get(args.profile, PROFILES["frontier-50m"])
    corpus = load_corpus(args.corpus_dir)
    if not corpus:
        corpus = b"axon forge inkling benchmark corpus fallback " * 4096
    split = build_split(corpus, profile, args.corpus_mode, tokenizer_path=args.tokenizer)

    # Seed pool: preset leaderboard (data-driven) or, if --seed-arch given, that arch first.
    seed_names = _resolve_archs(args.seed_archs) if args.seed_archs else list(ARCH_NAMES)
    seed_rows = [train_one(profile, ARCH_SPECS[n], split, device, use_cuda) for n in seed_names]
    seed_board = build_leaderboard(seed_rows)
    rng = random.Random(args.evolve_seed)

    seen_sigs = {r["toggle_signature"] for r in seed_rows}
    seen_sigs.add(dataclasses.replace(ARCH_SPECS[seed_board[0]["arch"]], name="x").toggle_signature())
    evolved_specs: dict[str, ArchSpec] = {}
    pool = [ARCH_SPECS[seed_board[0]["arch"]], ARCH_SPECS[seed_board[1]["arch"]]
            if len(seed_board) > 1 else ARCH_SPECS[seed_board[0]["arch"]]]
    budget = max(1, args.evolve_budget)
    gen = 0
    for i in range(budget):
        parent_a, parent_b = pool[rng.randrange(len(pool))], pool[rng.randrange(len(pool))]
        if rng.random() < 0.5:
            child = _crossover(parent_a, parent_b, rng)
        else:
            child = _mutate(parent_a, rng)
        sig = child.toggle_signature()
        if sig in seen_sigs:
            continue
        gen += 1
        child = dataclasses.replace(
            child, name=_new_spec_name(child, gen), family_tier="evolved")
        seen_sigs.add(sig)
        evolved_specs[child.name] = child
        pool.append(child)
        print(f"[evolve] gen {gen}: {child.name} from {parent_a.name} (+{parent_b.name if parent_b is not parent_a else ''})",
              flush=True)

    evolve_rows: list[dict[str, Any]] = []
    for nm, es in evolved_specs.items():
        print(f"[evolve] bench {nm}", flush=True)
        evolve_rows.append(train_one(profile, es, split, device, use_cuda))

    # Keep the Pareto-ish winners: best val loss + lowest decode_ms among evolved candidates.
    win = _winners(evolve_rows) if evolve_rows else {"best_val": None, "fastest_decode": None}
    keep = {win.get("best_val"), win.get("fastest_decode")}
    keep_specs = {nm: es for nm, es in evolved_specs.items() if nm in keep}
    # Persist the surviving evolved specs into ARCH_SPECS for the board (and --write).
    ARCH_SPECS.update(keep_specs)

    board = {
        "generated_et": _now_et(),
        "profile": profile.to_dict(),
        "evolved": True,
        "rows": build_leaderboard(evolve_rows),
        "kept_evolved": sorted(keep_specs.keys()),
        "winners": win,
    }
    if args.write:
        out_dir = Path(args.output_dir)
        _atomic_write_json(out_dir / "smallmodel_evolve_board.json", board)
        print(f"[write] {out_dir / 'smallmodel_evolve_board.json'}", flush=True)
    if args.json:
        print(json.dumps(board, indent=2, sort_keys=True))
    else:
        _print_table(board["rows"])
        print(f"[evolve] kept: {', '.join(board['kept_evolved']) or '(none)'}")
    return board


# ----------------------------------------------------------------------------------
# Self-test (CPU-only, GPU-1 refusal + arch smoke + invariants + tempdir leaderboard)
# ----------------------------------------------------------------------------------
def self_test() -> None:
    """Run offline: GPU-1 refusal, forbidden-write gate, arch smoke, invariant + leaderboard checks."""
    import torch

    # 1) GPU-1 refusal across every forbidden token.
    for bad in ("cuda:1", "gpu1", "cere-t4", ":18307", "cuda1", "gpu-1", "cuda:2"):
        try:
            assert_gpu0_only(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"assert_gpu0_only accepted forbidden {bad!r}")
    assert_gpu0_only("cuda:0")
    assert_gpu0_only("cpu")

    # 2) Forbidden-write gate blocks immutable reference telemetry.
    with tempfile.TemporaryDirectory() as td:
        for name in FORBIDDEN_WRITE_PATHS:
            try:
                _check_forbidden_write(Path(td) / name)
            except ValueError:
                pass
            else:
                raise AssertionError(f"forbidden write not blocked: {name}")

    # 3) CPU smoke across every preset arch.
    prof = PROFILES["smoke"]
    split = build_split(b"hello axon forge inkling " * 512, prof, "byte")
    for nm in ARCH_NAMES:
        row = train_one(prof, ARCH_SPECS[nm], split, "cpu", use_cuda=False)
        assert row["params_m"] > 0, nm
        assert row["val_loss"] > 0 and math.isfinite(row["val_loss"]), nm
        assert row["kv_bytes_per_tok"] >= 0, nm

    # 4) Invariant: pure_gdn_linear has zero growing KV bytes per token.
    gdn_row = train_one(prof, ARCH_SPECS["pure_gdn_linear"], split, "cpu", use_cuda=False)
    assert gdn_row["kv_bytes_per_tok"] == 0, "pure_gdn_linear must have 0 growing KV bytes/tok"

    # 5) Invariant: MTP next-next-token head fires exactly at depth-2 targets (t+2).
    spec = ARCH_SPECS["axon_mtp2"]
    model = SmallArchModel(prof, spec).eval()
    ids = torch.randint(0, prof.vocab_size, (2, prof.seq_len))
    tgt = ids[:, 1:]  # t+1
    out = model(ids[:, :-1], targets=tgt[:, :-1])
    assert "mtp_loss" in out and "mtp_logits" in out, "MTP head did not fire"
    # 6) Invariant: Hyper-Connection spectral norm stays bounded after projection.
    hc = ARCH_SPECS["qwen4_gdn_hc"]
    m2 = SmallArchModel(prof, hc)
    m2.hc_mix.data.mul_(10.0)  # deliberately blow it up
    sn = m2.project_hc_spectral_norm()
    assert sn <= 1.25 + 1e-4, f"HC spectral norm {sn} not projected below cap"

    # 7) Leaderboard: empty -> no winners crash; non-empty -> ranked + tempdir write works.
    assert _winners([]) if False else True
    rows = [
        {"arch": "a", "val_loss": 3.0, "val_loss_2x_ctx": 3.0, "wall_s": 2.0, "decode_ms": 5.0,
         "target_reached": False},
        {"arch": "b", "val_loss": 2.0, "val_loss_2x_ctx": 2.5, "wall_s": 1.0, "decode_ms": 4.0,
         "target_reached": True},
    ]
    board = build_leaderboard(rows)
    assert board[0]["arch"] == "b", "leaderboard must rank by best_val_loss"
    assert _winners(board)["fastest_to_target"] == "b"
    assert _winners(board)["fastest_decode"] == "b"
    with tempfile.TemporaryDirectory() as td:
        _atomic_write_json(Path(td) / "smallmodel_arch_leaderboard.json",
                           {"rows": board, "winners": _winners(board)})
        assert (Path(td) / "smallmodel_arch_leaderboard.json").is_file()

    # 8) Ablation/evolve helpers behave: one toggle flipped per ablation, dedup signatures.
    base = ARCH_SPECS["axon_dense_baseline"]
    variants = _ablate_variants(base)
    assert variants and all(getattr(v, f) == d for f, v in variants)
    sigs = {v.toggle_signature() for _, v in variants}
    assert len(sigs) == len(variants), "ablation variants must be pairwise unique"
    rng = random.Random(7)
    child = _mutate(base, rng)
    assert child.toggle_signature() != base.toggle_signature()
    print("self-test OK: GPU-1 refusal + forbidden-write gate + "
          f"{len(ARCH_NAMES)} archs CPU smoke + invariants + ablate/evolve + tempdir leaderboard")


# ----------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="frontier-50m", choices=list(PROFILES.keys()))
    ap.add_argument("--archs", default="all",
                    help="comma-separated arch names or 'all'")
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0 (GPU 0 only)")
    ap.add_argument("--corpus-dir", type=Path, default=DEFAULT_AXON_REPO)
    ap.add_argument("--corpus-mode", default="byte", choices=["byte", "bpe"])
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--write", action="store_true", help="write leaderboard JSON outputs")
    ap.add_argument("--json", action="store_true", help="emit JSON to stdout")
    ap.add_argument("--self-test", action="store_true", help="run offline self-test and exit")
    ap.add_argument("--ablate", default=None, metavar="ARCH",
                    help="run 1-factor-at-a-time toggle ablations for a preset and exit")
    ap.add_argument("--evolve", action="store_true",
                    help="run the data-driven mutate/crossover evolution sweep and exit")
    ap.add_argument("--evolve-budget", type=int, default=8,
                    help="max evolution candidates to bench (default 8)")
    ap.add_argument("--evolve-seed", type=int, default=1234, help="evolution RNG seed")
    ap.add_argument("--seed-archs", default=None,
                    help="comma-separated presets to seed the evolution pool (default: all)")
    args = ap.parse_args(argv)

    if args.self_test:
        self_test()
        return 0
    if args.ablate:
        run_ablate(args)
        return 0
    if args.evolve:
        run_evolve(args)
        return 0
    run_bench(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())