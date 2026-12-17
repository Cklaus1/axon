# ---------------------------------------------------------------------------
# Closed-loop multi-horizon rollout + Identity Zero-Expert bypass evaluator
# ---------------------------------------------------------------------------
HORIZONS: tuple[int, ...] = (1, 4, 16, 64)


def _finite_or_zero(vec: list[float]) -> list[float]:
    return [float(v) if math.isfinite(float(v)) else 0.0 for v in vec]


def _load_val_episodes(
    traj_jsonl: Path,
    *,
    feat_dim: int,
    n_opcodes: int,
    sense_dim: int,
    max_episodes: int,
    val_frac: float = 0.2,
) -> tuple[list[list[dict[str, Any]]], list[list[float]], list[int], list[int], list[list[float]], list[list[float]]]:
    """Group validation episodes from `traj_jsonl` using the LAST 20% of episodes
    (same split discipline as `train_rtx5090_small_graft`, whose train split holds the
    leading 85% of transitions: evaluation reads only the tail of the episode list).

    Returns (episode_records, x0_vecs, action_ids, sym_target_ids, sense_target_vecs,
    aligned_target_vecs). Per-episode targets mirror `_load_trajectory_tensors` exactly
    (same target-construction discipline, `assert_not_holdout` checked per record) so eval
    targets cannot drift from training targets:
      * sym target: record opcode -> `_opcode_to_id` SHA-256 bucket
      * sense target: `_sense_vec_from_delta_or_tick(rec)` (dual-schema)
      * dyn target: aligned (cur state_vector, action) -> NEXT record state_vector
    """
    by_ep: dict[str, list[dict[str, Any]]] = {}
    with open(traj_jsonl, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            ep_id = str(rec.get("episode_id", "ep0"))
            assert_not_holdout(ep_id)
            assert_not_holdout(str(rec.get("world_mode", "")))
            by_ep.setdefault(ep_id, []).append(rec)

    ep_ids = sorted(by_ep.keys())
    start = len(ep_ids) - max(1, int(len(ep_ids) * val_frac))
    ep_ids = ep_ids[start:]
    if max_episodes and max_episodes > 0:
        ep_ids = ep_ids[-int(max_episodes):]
    if not ep_ids:
        raise ValueError(f"No validation episodes found in {traj_jsonl}")

    episodes, x0s, acts, syms, senses, tgts = [], [], [], [], [], []
    for ep_id in ep_ids:
        recs = sorted(by_ep[ep_id], key=lambda r: int(r.get("step", 0)))

        def _vec(nxt: dict[str, Any]) -> list[float]:
            if "state_vector" in nxt:
                return _pad_or_trim(_finite_or_zero(nxt["state_vector"]), feat_dim)
            return encode_tick_features(nxt.get("next_tick") or {}, feat_dim)

        eps_sym = [
            _opcode_to_id(
                rec.get("opcode")
                or ((rec.get("next_tick") or {}) if isinstance(rec.get("next_tick"), dict) else {})
                .get("sym_state", {}).get("opcode"),
                n_opcodes,
            )
            for rec in recs
        ]
        eps_sense = [_sense_vec_from_delta_or_tick(rec, sense_dim) for rec in recs]
        eps_tgt = [_vec(recs[i + 1] if (i + 1) < len(recs) else recs[i]) for i in range(len(recs))]
        episodes.append(recs)
        x0s.append(_pad_or_trim(_finite_or_zero(recs[0]["state_vector"]), feat_dim)
                   if "state_vector" in recs[0]
                   else encode_tick_features(recs[0].get("tick") or {}, feat_dim))
        acts.append([ACTION_TO_ID.get(str(r.get("action") or "none").lower(), 0) for r in recs])
        syms.append(eps_sym)
        senses.append(eps_sense)
        tgts.append(eps_tgt)
    return episodes, x0s, acts, syms, senses, tgts


def eval_closed_loop_rollout_and_bypass(
    ckpt_path: Path,
    traj_jsonl: Path,
    *,
    device: str = "cuda:0",
    max_episodes: int = 12,
    bench_iters: int = 200,
) -> dict[str, Any]:
    """Closed-loop autoregressive multi-horizon (H=1,4,16,64) rollout + Identity Zero-Expert
    (`sense_bypass=True` vs `False`) speedup evaluator over a trained adapter checkpoint.

    Rollouts are closed-loop: each predicted `next_feats` is fed back as the next step's
    input. Per horizon h the report carries mean dyn MSE, SymWorld argmax accuracy and
    SenseWorld MSE against the aligned validation targets. Episodes shorter than 64 steps
    terminate the H=64 rollout early (`rollout_finite_h64=False`).

    The benchmark runs synchronized per-iteration forward steps through the full 3-pillar
    model vs the SenseWorld-bypassed path and verifies the Identity Zero-Expert bypass is
    bit-exact: `sense_pred is None` under bypass and `dyn_out`/`sym_logits` max-absolute
    difference == 0.0 between the two modes. `wrong_acc` is 0 iff the H=64 rollout stayed
    finite and `dyn_mse_h64 < 1e4`.
    """
    assert_gpu0_only(device)
    ckpt_path, traj_jsonl = Path(ckpt_path), Path(traj_jsonl)
    blob = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = dict(blob["config"])
    model = CereOmniWorldAdapter(**cfg).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()

    episodes, x0s, act_seqs, sym_targets, sense_targets, dyn_targets = _load_val_episodes(
        traj_jsonl,
        feat_dim=int(cfg["feat_dim"]),
        n_opcodes=int(cfg["n_opcodes"]),
        sense_dim=int(cfg["sense_dim"]),
        max_episodes=int(max_episodes),
    )

    dyn_se_by_h: dict[int, float] = {}
    dyn_n_by_h: dict[int, int] = {}
    sym_hits_by_h: dict[int, int] = {}
    sym_n_by_h: dict[int, int] = {}
    sense_se_by_h: dict[int, float] = {}
    sense_dim = int(cfg["sense_dim"])
    rollout_finite_h64 = True
    with torch.no_grad():
        for ep_recs, x0_vec, act_ids, sym_t, sense_t, tgt_vecs in zip(
                episodes, x0s, act_seqs, sym_targets, sense_targets, dyn_targets):
            T = len(act_ids)
            xs = torch.tensor([[x0_vec]], dtype=torch.float32, device=device)
            hs: list[torch.Tensor] | None = None
            h = 0
            for i in range(T):
                a_t = torch.tensor([[act_ids[i]]], dtype=torch.long, device=device)
                pred, sym_lg, sense_pr, hs = model(xs, a_t, h_states=hs, sense_bypass=False)
                h += 1
                tgt = torch.tensor([[tgt_vecs[i]]], dtype=torch.float32, device=device)
                dyn_se = float(((pred - tgt) ** 2).sum().item())
                dyn_n = int(pred.numel())
                sym_hit = int(sym_lg[0, 0].argmax().item()) == int(sym_t[i])
                sn = torch.tensor(sense_t[i], dtype=torch.float32, device=device)
                sense_se = float(((sense_pr[0, 0] - sn) ** 2).sum().item())
                for hh in HORIZONS:
                    if h == hh:
                        dyn_se_by_h[hh] = dyn_se_by_h.get(hh, 0.0) + dyn_se
                        dyn_n_by_h[hh] = dyn_n_by_h.get(hh, 0) + dyn_n
                        sym_hits_by_h[hh] = sym_hits_by_h.get(hh, 0) + int(sym_hit)
                        sym_n_by_h[hh] = sym_n_by_h.get(hh, 0) + 1
                        sense_se_by_h[hh] = sense_se_by_h.get(hh, 0.0) + sense_se
                xs = pred  # closed-loop feedback of predicted next_feats
            if T < max(HORIZONS):
                # Episode shorter than H=64: the H=64 rollout never reached step 64.
                rollout_finite_h64 = False

    dyn_mse = {h: (dyn_se_by_h[h] / float(dyn_n_by_h[h]) if dyn_n_by_h.get(h) else float("inf"))
               for h in HORIZONS}
    sym_acc = {h: (sym_hits_by_h[h] / float(sym_n_by_h[h]) if sym_n_by_h.get(h) else float("nan"))
               for h in HORIZONS}
    sense_mse = {h: (sense_se_by_h[h] / float(sense_dim * sym_n_by_h[h]) if sym_n_by_h.get(h) else float("nan"))
                 for h in HORIZONS}

    # Identity Zero-Expert speedup benchmark: synchronized per-iteration forward steps
    # (B=1 recurrent), full 3-pillar vs SenseWorld bypass. Both passes also collect the
    # per-step outputs so the Zero-Expert bit-identity can be verified exactly.
    def _run_bench(sense_bypass: bool) -> tuple[float, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor | None]]:
        feats = torch.tensor([x0s[0]], dtype=torch.float32, device=device) if x0s \
            else torch.zeros(1, 1, int(cfg["feat_dim"]), device=device)
        act = torch.tensor([[act_seqs[0][0] if act_seqs else 0]], dtype=torch.long, device=device)
        dyns: list[torch.Tensor] = []
        sym_outs: list[torch.Tensor] = []
        senses: list[torch.Tensor | None] = []
        hs: list[torch.Tensor] | None = None
        iters = max(1, int(bench_iters))
        t0 = time.perf_counter()
        for _ in range(iters):
            nf, sl, sp, hs = model(feats, act, h_states=hs, sense_bypass=sense_bypass)
            dyns.append(nf)
            sym_outs.append(sl)
            senses.append(sp)
            feats = nf  # warm autoregressive input drift across iterations
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return dt / iters, dyns, sym_outs, senses

    full_ms, full_dyn, full_sym, _full_sense = _run_bench(sense_bypass=False)
    byp_ms, byp_dyn, byp_sym, byp_sense = _run_bench(sense_bypass=True)

    sense_pred_is_none = all(sp is None for sp in byp_sense)

    def _max_abs_diff(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
        if len(a) != len(b):
            return float("inf")
        m = 0.0
        for x, y in zip(a, b):
            m = max(m, float((x - y).abs().max().item()))
        return m

    dyn_max_diff = _max_abs_diff(full_dyn, byp_dyn)
    sym_max_diff = _max_abs_diff(full_sym, byp_sym)
    bypass_bit_identical = bool(
        sense_pred_is_none and dyn_max_diff == 0.0 and sym_max_diff == 0.0
        and all(math.isfinite(v) for v in (full_ms, byp_ms))
    )

    rollout_finite_h64 = bool(
        rollout_finite_h64
        and math.isfinite(dyn_mse[64])
        and dyn_mse[64] < 1e4
    )
    wrong_acc = 0 if (rollout_finite_h64 and dyn_mse[64] < 1e4) else 1

    def _r(v: float, nd: int = 6) -> float | None:
        return round(v, nd) if math.isfinite(v) else None

    return {
        "schema": "axon.omniworld.h64_rollout_report/1",
        "generated_at_et": datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "device": device,
        "checkpoint_path": str(ckpt_path),
        "trajectories_path": str(traj_jsonl),
        "val_episodes": len(episodes),
        "val_split_last_frac": 0.2,
        "horizons": list(HORIZONS),
        "dyn_mse_h1": _r(dyn_mse[1]),
        "dyn_mse_h4": _r(dyn_mse[4]),
        "dyn_mse_h16": _r(dyn_mse[16]),
        "dyn_mse_h64": _r(dyn_mse[64]),
        "sym_acc_h1": _r(sym_acc[1], 4),
        "sym_acc_h16": _r(sym_acc[16], 4),
        "sense_mse_h1": _r(sense_mse[1]),
        "sense_mse_h16": _r(sense_mse[16]),
        "rollout_finite_h64": rollout_finite_h64,
        "full_ms_per_step": round(full_ms * 1000.0, 5),
        "bypass_ms_per_step": round(byp_ms * 1000.0, 5),
        "zero_expert_speedup_x": round(full_ms / max(byp_ms, 1e-12), 4),
        "full_fps": round(1.0 / max(full_ms, 1e-12), 1),
        "bypass_fps": round(1.0 / max(byp_ms, 1e-12), 1),
        "sense_pred_is_none_under_bypass": sense_pred_is_none,
        "bypass_dyn_max_diff": _r(dyn_max_diff, 9),
        "bypass_sym_max_diff": _r(sym_max_diff, 9),
        "bypass_dyn_sym_max_diff": _r(max(dyn_max_diff, sym_max_diff), 9),
        "bypass_bit_identical": bypass_bit_identical,
        "bench_iters": int(bench_iters),
        "wrong_acc": wrong_acc,
    }
