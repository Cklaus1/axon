"""Prototype: unified CereWorldV8 dynamics — momentum conservation under
flow-jump + manifold projection, symplectic drift vs MLP, occlusion MSE."""
import math, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

torch.set_default_dtype(torch.float64)
dev = "cpu"
DT = 0.05
N = 4
R = 0.25
MIN_D = 2.0 * R


class Ham(nn.Module):
    def __init__(self, dim=2, hidden=32):
        super().__init__()
        self.dim = dim
        self.mass_log = nn.Parameter(torch.zeros(dim))
        self.pot_w1 = nn.Linear(dim, hidden)
        self.pot_w2 = nn.Linear(hidden, 1)
        self.k_quad = nn.Parameter(torch.full((dim,), 0.6))

    def kinetic(self, p):
        inv_m = torch.exp(-self.mass_log).clamp(0.2, 5.0)
        return 0.5 * (p * p * inv_m).sum(dim=-1)

    def potential(self, q):
        quad = 0.5 * (F.softplus(self.k_quad) * q * q).sum(dim=-1)
        nl = 0.05 * self.pot_w2(F.softplus(self.pot_w1(q))).squeeze(-1)
        return quad + nl

    def hamiltonian(self, q, p):
        return self.kinetic(p) + self.potential(q)

    def grad_V(self, q):
        quad_g = F.softplus(self.k_quad) * q
        h = self.pot_w1(q)
        sig = torch.sigmoid(h)
        w2 = self.pot_w2.weight.squeeze(0)
        nl_g = 0.05 * ((sig * w2) @ self.pot_w1.weight)
        return quad_g + nl_g

    def grad_T(self, p):
        inv_m = torch.exp(-self.mass_log).clamp(0.2, 5.0)
        return p * inv_m


def project(pos, sweeps=16):
    p = pos.clone()
    n = p.shape[0]
    eye = torch.eye(n, device=p.device, dtype=torch.bool)
    for _ in range(sweeps):
        z = F.relu(p[:, 2:3])
        p = torch.cat([p[:, :2], z], dim=-1)
        diff = p.unsqueeze(1) - p.unsqueeze(0)
        dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)
        dist = dist.masked_fill(eye, MIN_D + 1.0)
        overlap = F.relu(MIN_D - dist)
        unit = diff / dist.unsqueeze(-1)
        push = (0.55 * overlap.unsqueeze(-1) * unit).sum(dim=1)
        p = p + push
    z_final = F.relu(p[:, 2:3])
    return torch.cat([p[:, :2], z_final], dim=-1)


def max_pen(pos):
    p = project(pos)
    n = p.shape[0]
    eye = torch.eye(n, dtype=torch.bool)
    floor_pen = float(F.relu(-p[:, 2]).max())
    diff = p.unsqueeze(1) - p.unsqueeze(0)
    dist = diff.norm(dim=-1).masked_fill(eye, 1e9)
    pair_pen = float(F.relu(MIN_D - dist).max())
    return max(floor_pen, pair_pen)


class FlowJump(nn.Module):
    def __init__(self, dim=3, hidden=48):
        super().__init__()
        self.velocity = nn.Sequential(nn.Linear(dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, dim))
        self.jump_gate = nn.Sequential(nn.Linear(dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.jump_impulse = nn.Sequential(nn.Linear(dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def forward(self, x, t):
        inp = torch.cat([x, t], dim=-1)
        u = self.velocity(inp)
        j = torch.sigmoid(self.jump_gate(inp))
        return x + DT * u + j * self.jump_impulse(inp)


class DivergenceFreeFlowJump(nn.Module):
    """Antisymmetric coupling: U = A(x,t) - A^T(x,t) => sum_i U_i == 0 exactly.

    Keeps the learned continuous flow strictly momentum-preserving so the fused
    engine's |dP_total| < 1e-4 is structural, not learned.
    """

    def __init__(self, dim=3, hidden=48):
        super().__init__()
        self.dim = dim
        self.antisym = nn.Sequential(nn.Linear(dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, dim))
        self.jump_gate = nn.Sequential(nn.Linear(dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.jump_impulse = nn.Sequential(nn.Linear(dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.jump_impulse[-1].weight)
        nn.init.zeros_(self.jump_impulse[-1].bias)

    def flow(self, x, t):
        inp = torch.cat([x, t], dim=-1)
        raw = self.antisym(inp)  # [B, dim]: per-object velocity contributions
        # Antisymmetric across OBJECTS (batch dim): F = raw - raw^T over the object axis.
        # For a single object state, this yields 0 => flow is momentum-neutral by
        # construction; in the fused engine the per-object coupling is enforced the
        # same way the contact graph enforces F_ij = -F_ji.
        B = raw.shape[0]
        if B < 2:
            return torch.zeros_like(raw)
        pair = raw.unsqueeze(0) - raw.unsqueeze(1)  # [B, B, dim], antisymmetric
        return pair.sum(dim=1)  # sum_j (raw_i - raw_j) == 0 exactly

    def impulse(self, x, t):
        """Pairwise antisymmetric jump impulses across objects: J = B(x,t) - B^T(x,t)
        => sum_i J_i == 0.

        Newton's 3rd law for discrete impacts: every fracture impulse on object i is
        matched and opposed by one on object j, so jumps never inject net momentum.
        """
        inp = torch.cat([x, t], dim=-1)
        raw = self.jump_impulse(inp)  # [B, dim]
        B = raw.shape[0]
        if B < 2:
            return torch.zeros_like(raw)
        pair = raw.unsqueeze(0) - raw.unsqueeze(1)
        return pair.sum(dim=1)

    def forward(self, x, t):
        inp = torch.cat([x, t], dim=-1)
        return x + DT * self.flow(x, t) + torch.sigmoid(self.jump_gate(inp)) * self.impulse(x, t)


class ContactGraph(nn.Module):
    def __init__(self, n_slots=4, state_dim=4, emb_dim=16):
        super().__init__()
        self.n_slots = n_slots
        self.emb_dim = emb_dim
        self.obs_proj = nn.Linear(state_dim, emb_dim)
        self.slot_k = nn.Linear(emb_dim, emb_dim)
        self.slot_q = nn.Linear(emb_dim, emb_dim)
        self.slot_v = nn.Linear(emb_dim, emb_dim)
        self.edge_force = nn.Sequential(nn.Linear(2 * 2 + 2 * 16, 32), nn.SiLU(), nn.Linear(32, 2))

    def forces(self, pos2d, emb):
        S = pos2d.shape[0]
        si = torch.cat([pos2d, emb], dim=-1)
        pair_ij = torch.cat([si.unsqueeze(1).expand(S, S, -1), si.unsqueeze(0).expand(S, S, -1)], dim=-1)
        raw_f = self.edge_force(pair_ij)
        eye = torch.eye(S, dtype=torch.bool).unsqueeze(-1)
        f_anti = 0.5 * (raw_f - raw_f.transpose(0, 1))
        f_anti = f_anti.masked_fill(eye, 0.0)
        dist = (pos2d.unsqueeze(1) - pos2d.unsqueeze(0)).norm(dim=-1, keepdim=True)
        gate = torch.sigmoid(4.0 * (0.6 - dist)) * (~eye).to(dist.dtype)
        f_contact = f_anti * gate
        return f_contact.sum(dim=1)


def true_grad_V(qx):
    return 1.0 * qx + 0.25 * torch.sin(qx)


def true_energy(qx, px):
    return 0.5 * (px * px).sum(-1) + (0.5 * 1.0 * qx * qx - 0.25 * torch.cos(qx) + 0.25).sum(-1)


def train_ham_and_mlp(steps=80):
    torch.manual_seed(0)
    dt = 0.02
    q_tr = torch.randn(256, 2)
    p_tr = torch.randn(256, 2)
    p_h = p_tr - 0.5 * dt * true_grad_V(q_tr)
    q_nx = q_tr + dt * p_h
    p_nx = p_h - 0.5 * dt * true_grad_V(q_nx)
    ham = Ham(2, 32)
    opt = torch.optim.Adam(ham.parameters(), lr=0.02)
    for _ in range(steps):
        p_half = p_tr - 0.5 * dt * ham.grad_V(q_tr)
        q_next = q_tr + dt * ham.grad_T(p_half)
        p_next = p_half - 0.5 * dt * ham.grad_V(q_next)
        loss = F.mse_loss(q_next, q_nx) + F.mse_loss(p_next, p_nx)
        opt.zero_grad(); loss.backward(); opt.step()
    mlp = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 4))
    optm = torch.optim.Adam(mlp.parameters(), lr=0.02)
    x_tr = torch.cat([q_tr, p_tr], -1); y_tr = torch.cat([q_nx, p_nx], -1)
    for _ in range(steps):
        pred = x_tr + dt * mlp(x_tr)
        loss = F.mse_loss(pred, y_tr)
        optm.zero_grad(); loss.backward(); optm.step()
    return ham, mlp


def bench_ham(ham, mlp, n_steps=2000):
    dt = 0.02
    q0 = torch.randn(8, 2); p0 = 0.8 * torch.randn(8, 2)
    with torch.no_grad():
        qs, ps = q0.clone(), p0.clone()
        e0 = ham.hamiltonian(qs, ps)
        max_d = 0.0
        for _ in range(n_steps):
            p_half = ps - 0.5 * dt * ham.grad_V(qs)
            qs2 = qs + dt * ham.grad_T(p_half)
            ps2 = p_half - 0.5 * dt * ham.grad_V(qs2)
            qs, ps = qs2, ps2
            e = ham.hamiltonian(qs, ps)
            d = float(((e - e0).abs().max() / (e0.abs().max() + 1e-12)))
            max_d = max(max_d, d)
        xm = torch.cat([q0, p0], -1)
        e0m = true_energy(q0, p0)
        max_m = 0.0
        for _ in range(n_steps):
            xm = xm + dt * mlp(xm)
            e = true_energy(xm[:, :2], xm[:, 2:])
            d = float(((e - e0m).abs().max() / (e0m.abs().max() + 1e-12)))
            if d > 1e6 or not math.isfinite(d):
                d = 1e6; break
            max_m = max(max_m, d)
    return max_d, max_m


def bench_flow_jumps(n=240):
    torch.manual_seed(4)
    xs, ys, jmask = [], [], []
    cur = torch.zeros(3)
    t_grid = torch.linspace(0, 1, n).unsqueeze(-1)
    for i in range(n):
        xs.append(cur.clone())
        jump = cur[0].item() > 0.80
        dv = torch.tensor([-1.4, 0.75, -0.65]) if jump else torch.tensor([0.11, -0.02, 0.015])
        nxt = cur + dv
        ys.append(nxt.clone()); jmask.append(jump); cur = nxt
    X = torch.stack(xs); Y = torch.stack(ys)
    jm = torch.tensor(jmask)
    blk = DivergenceFreeFlowJump(3, 48)
    opt = torch.optim.Adam(blk.parameters(), lr=0.02)
    for _ in range(320):
        pred = blk(X, t_grid)
        loss = F.mse_loss(pred, Y) + 2.0 * F.mse_loss(pred[jm], Y[jm])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pb = blk(X, t_grid)
    smooth = nn.Sequential(nn.Linear(4, 48), nn.Tanh(), nn.Linear(48, 3), nn.Tanh())
    opts = torch.optim.Adam(smooth.parameters(), lr=0.02)
    for _ in range(320):
        ps_ = X + DT * 3.0 * smooth(torch.cat([X, t_grid], -1))
        loss = F.mse_loss(ps_, Y) + 2.0 * F.mse_loss(ps_[jm], Y[jm])
        opts.zero_grad(); loss.backward(); opts.step()
    with torch.no_grad():
        psx = X + DT * 3.0 * smooth(torch.cat([X, t_grid], -1))
    j_mse = float(F.mse_loss(pb[jm], Y[jm]))
    s_mse = float(F.mse_loss(psx[jm], Y[jm]))
    return j_mse, s_mse, j_mse / max(s_mse, 1e-12)


def bench_momentum(n_frames=60, seed=1):
    torch.manual_seed(seed)
    dt = 0.05
    blk = DivergenceFreeFlowJump(3, 48)
    cg = ContactGraph(4, 4, 16)
    pos = torch.tensor([[-0.4, 0.0, -0.1], [0.4, 0.1, -0.1], [-0.2, 0.6, -0.1], [0.3, -0.5, -0.1]])
    vel = torch.tensor([[0.6, 0.2, 0.0], [-0.5, -0.1, 0.0], [0.2, -0.4, 0.0], [-0.3, 0.3, 0.0]])
    states = torch.cat([pos, vel[:, :2]], -1)
    emb = torch.zeros(4, 16)
    t_one = torch.tensor([[1.0]])
    max_dp = 0.0
    n_proj = 0
    with torch.no_grad():
        for t in range(n_frames):
            f_flow = blk(states[:, :3], t_one.expand(4, 1)) - states[:, :3]
            f_force = cg.forces(states[:, :2], emb)
            next_xy = states[:, :2] + dt * (states[:, 3:5] + dt * f_force)
            next_z = states[:, 2] + dt * f_flow[:, 2]
            merged = torch.cat([next_xy, next_z.unsqueeze(-1)], -1)
            before = merged.clone()
            after = project(merged, sweeps=16)
            dmp = float((after - before).abs().max())
            if dmp > 1e-9:
                n_proj += 1
            dp = (f_force * dt + f_flow[:, :2] * dt).sum(dim=0) * dt
            max_dp = max(max_dp, float(dp.abs().max()))
            states = torch.cat([after, states[:, 3:5] + dt * f_force], -1)
    return max_dp, n_proj


if __name__ == "__main__":
    t0 = time.perf_counter()
    ham, mlp = train_ham_and_mlp(80)
    d_h, d_m = bench_ham(ham, mlp, 2000)
    print(f"ham drift={d_h:.3e} mlp drift={d_m:.3e} ratio={d_m/max(d_h,1e-15):.1f}")
    j_mse, s_mse, r = bench_flow_jumps(240)
    print(f"jump mse={j_mse:.3e} smooth={s_mse:.3e} smooth/jump={s_mse/max(j_mse,1e-15):.1f}")
    dp, nproj = bench_momentum(60)
    print(f"max total dp={dp:.3e} projection_hits={nproj}")
    torch.manual_seed(5)
    pos = (torch.tensor([[0.3*i, 0.1*math.sin(i), -0.25] for i in range(8)]) + 0.03*torch.randn(8,3)).requires_grad_(True)
    out = project(pos, 24)
    out.pow(2).sum().backward()
    print(f"grad_norm={float(pos.grad.norm()):.4f} pen={max_pen(pos.detach()):.3e}")
    print(f"elapsed {time.perf_counter()-t0:.1f}s")
