#!/usr/bin/env python3
"""Prototype/tuning for CereWorld v7 flow+episodic showdown (scratchpad)."""
import math, time, statistics
import torch
import torch.nn as nn

FEAT_DIM = 24
D_MODEL = 128
N_ZONES = 6
N_MODES = 2
ANCHOR_INTERVAL = 16
MEM_SLOTS = 24

def make_world(seed):
    g = torch.Generator().manual_seed(seed)
    obs_bias = torch.randn(FEAT_DIM, generator=g) * 0.15
    obs_scale = 0.6 + 0.8 * torch.rand(FEAT_DIM, generator=g)
    anchor_bias = torch.randn(N_ZONES, FEAT_DIM, generator=g) * 0.15
    anchor_scale = 0.6 + 0.8 * torch.rand(N_ZONES, FEAT_DIM, generator=g)
    mode_a = torch.randn(N_MODES, FEAT_DIM, generator=g) * 0.8
    mode_a[0] *= 1.6
    branch_w = torch.tensor([0.55, 0.45])
    p_branch = 0.2
    return dict(obs_bias=obs_bias, obs_scale=obs_scale, anchor_bias=anchor_bias,
                anchor_scale=anchor_scale, mode_a=mode_a, branch_w=branch_w,
                p_branch=p_branch)

def zone_sequence(T, seed, rec_period=48, n_zones=N_ZONES):
    return torch.arange(T) % rec_period % n_zones

def gen_frame(world, zone, rng_state):
    g = rng_state
    base = world["anchor_bias"][zone] * world["anchor_scale"][zone]
    obs = torch.randn(FEAT_DIM, generator=g)
    frame = base + world["obs_bias"] + world["obs_scale"] * obs * 0.35
    u = torch.rand(1, generator=g).item()
    if u < world["p_branch"]:
        r = torch.rand(1, generator=g).item()
        mode = 0 if r < world["branch_w"][0].item() else 1
        frame = frame + world["mode_a"][mode] * 0.55
        branch = mode
    else:
        branch = -1
    return frame, branch

def make_episode(world, T, seed):
    g = torch.Generator().manual_seed(seed)
    zones = zone_sequence(T, seed)
    frames = torch.zeros(T, FEAT_DIM)
    branches = torch.full((T,), -1.0)
    for t in range(T):
        f, b = gen_frame(world, int(zones[t]), g)
        frames[t] = f
        branches[t] = b
    return frames, zones, branches

def nearest_mode_distance(frame, world):
    a = world["mode_a"]
    return min((frame - a[0]).norm().item(), (frame - a[1]).norm().item())

class ConditionalFlowMatchingHead(nn.Module):
    def __init__(self, d_model, feat_dim=FEAT_DIM, hidden=64):
        super().__init__()
        self.t_embed = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 32))
        self.net = nn.Sequential(
            nn.Linear(feat_dim + d_model + 32, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, feat_dim),
        )
    def velocity(self, z_tau, tau, h):
        return self.net(torch.cat([z_tau, h, self.t_embed(tau.view(-1, 1))], dim=-1))
    def forward(self, h, target_delta):
        B = h.shape[0]
        tau = torch.rand(B, 1)
        noise = torch.randn_like(target_delta)
        z_tau = (1 - tau) * noise + tau * target_delta
        u = target_delta - noise
        v = self.velocity(z_tau, tau.squeeze(-1), h)
        return ((v - u) ** 2).mean()
    @torch.no_grad()
    def sample_delta(self, h, n_steps=4, noise=None):
        if noise is None:
            noise = torch.zeros_like(h[:, :self.net[-1].out_features])
        z = noise
        dt = 1.0 / n_steps
        for i in range(n_steps):
            tau = torch.full((h.shape[0], 1), i * dt)
            v = self.velocity(z, tau.squeeze(-1), h)
            z = z + v * dt
        return z

class EpisodicAnchorMemoryBank(nn.Module):
    def __init__(self, feat_dim=FEAT_DIM, d_model=D_MODEL, n_slots=MEM_SLOTS, n_zones=N_ZONES,
                 decay=0.9):
        super().__init__()
        self.key = nn.Embedding(n_slots, d_model)
        self.val = nn.Embedding(n_slots, feat_dim)
        self.gate = nn.Linear(feat_dim * 2, feat_dim)
        nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)
        self.register_buffer("last_key", torch.zeros(n_slots, dtype=torch.long))
        self.register_buffer("age", torch.zeros(n_slots))
        self.decay = decay
    def anchor(self, h, key):
        logits = (h @ self.key.weight.t())
        idx = logits.argmax(dim=-1)
        retrieved = self.val(idx)
        delta = self.gate(torch.cat([h[:, :self.gate.in_features // 2], retrieved], dim=-1))
        return delta, idx
    def write(self, h, key, target):
        logits = (h @ self.key.weight.t())
        idx = logits.argmax(dim=-1)
        self.val.weight[idx] = target
        self.age[idx] += 1

class CereWorldV7RolloutModel(nn.Module):
    def __init__(self, feat_dim=FEAT_DIM, d_model=D_MODEL, use_flow_matching=True,
                 use_episodic_anchor=True, seed=0):
        super().__init__()
        self.use_fm = use_flow_matching
        self.use_anchor = use_episodic_anchor
        self.enc = nn.Linear(feat_dim, d_model)
        self.gru = nn.GRUCell(d_model, d_model)
        self.head = nn.Linear(d_model, feat_dim)
        if use_flow_matching:
            self.fm = ConditionalFlowMatchingHead(d_model, feat_dim)
        else:
            self.fm = None
        if use_episodic_anchor:
            self.mem = EpisodicAnchorMemoryBank(feat_dim, d_model, MEM_SLOTS, N_ZONES)
        else:
            self.mem = None
    def forward(self, frames, zones, train=True):
        B, T, F = frames.shape
        h = self.enc(frames[:, 0])
        losses = []
        for t in range(1, T):
            h = self.gru(h, self.enc(frames[:, t]))
            target = frames[:, t] - frames[:, t - 1]
            if self.use_fm:
                l = self.fm(h, target)
            else:
                pred = self.head(h)
                l = ((pred - target) ** 2).mean()
            if self.use_anchor:
                a_delta, _ = self.mem.anchor(h, None)
                l = l + 0.1 * (a_delta ** 2).mean()
            losses.append(l)
        return torch.stack(losses).mean()
    @torch.no_grad()
    def rollout(self, start_frame, n_steps, world, seed_rollout, use_modes=False):
        h = self.enc(start_frame.view(1, -1))
        frames = [start_frame]
        for t in range(n_steps):
            if self.use_fm:
                delta = self.fm.sample_delta(h, n_steps=4)
            else:
                delta = self.head(h)
            nxt = frames[-1] + delta
            frames.append(nxt)
            h = self.gru(h, self.enc(nxt))
        return torch.stack(frames[1:])

def run(device="cpu", steps=80, seed=42):
    t0 = time.time()
    world = make_world(seed)
    results = {}
    for name, fm_on, anc_on in [("deterministic_mse_no_anchor", False, False),
                                ("cereworld_v7_flow_episodic", True, True)]:
        torch.manual_seed(seed)
        model = CereWorldV7RolloutModel(use_flow_matching=fm_on, use_episodic_anchor=anc_on, seed=seed)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        for s in range(steps):
            frames, zones, branches = make_episode(world, 96, seed=1000 + s)
            loss = model(frames.unsqueeze(0), zones, train=True)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        eval_frames, eval_zones, _ = make_episode(world, 512, seed=9999)
        res = {}
        for H in (64, 256, 512):
            mse = 0.0
            for e in range(4):
                st = 64 * e
                start = eval_frames[st]
                pred = model.rollout(start, H, world, seed_rollout=seed + e)
                tgt = eval_frames[st + 1: st + 1 + H]
                mse += ((pred - tgt) ** 2).mean().item()
            res[f"mse_h{H}"] = mse / 4
        dists = []
        for e in range(2):
            pred = model.rollout(eval_frames[64 * e], 128, world, seed_rollout=seed + 100 + e)
            for fr in pred.tolist():
                dists.append(nearest_mode_distance(torch.tensor(fr), world))
        res["bimodal_mode_distance"] = statistics.mean(dists)
        results[name] = res
        print(f"[{name}] {res}")
    a = results["deterministic_mse_no_anchor"]; b = results["cereworld_v7_flow_episodic"]
    print("drift_reduction_x:", a["mse_h512"] / max(b["mse_h512"], 1e-9))
    print("elapsed:", time.time() - t0)

if __name__ == "__main__":
    run(steps=40)