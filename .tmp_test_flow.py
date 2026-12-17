import importlib.util, torch, torch.nn as nn
spec = importlib.util.spec_from_file_location("proto", ".tmp_proto_v7.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
world = m.make_world(42)

# Flow head with bounded sampling: clamp z each Euler step, n_steps=4
class FlowHead2(nn.Module):
    def __init__(self, d_model, feat_dim=24, hidden=64, z_clamp=3.0):
        super().__init__()
        self.z_clamp = z_clamp
        self.t_embed = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 32))
        self.net = nn.Sequential(
            nn.Linear(feat_dim + d_model + 32, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, feat_dim),
        )
    def velocity(self, z_tau, tau, h):
        return self.net(torch.cat([z_tau, h, self.t_embed(tau.view(-1, 1))], dim=-1))
    def forward(self, h, target_delta, noise_scale=1.0):
        B = h.shape[0]
        tau = torch.rand(B, 1)
        noise = torch.randn_like(target_delta) * noise_scale
        z_tau = (1 - tau) * noise + tau * target_delta
        u = target_delta - noise
        v = self.velocity(z_tau, tau.squeeze(-1), h)
        return ((v - u) ** 2).mean()
    @torch.no_grad()
    def sample_delta(self, h, n_steps=4, noise=None):
        if noise is None:
            noise = torch.zeros_like(h[:, :24])
        z = noise.clamp(-self.z_clamp, self.z_clamp)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            tau = torch.full((h.shape[0], 1), i * dt)
            v = self.velocity(z, tau.squeeze(-1), h)
            z = (z + v * dt).clamp(-self.z_clamp, self.z_clamp)
        return z

def train_stable(model, world, steps, seed, p=0.5, clip=1.0, lr=3e-3, noise_scale=1.0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for s in range(steps):
        frames, zones, branches = m.make_episode(world, 96, seed=1000+s)
        T, F = frames.shape
        h = model.enc(frames[0].unsqueeze(0))
        loss = 0.0
        cur = frames[0:1].clone()
        for t in range(1, T):
            inp = cur if (t > 1 and torch.rand(1).item() < p) else frames[t].unsqueeze(0)
            h = model.gru(h, model.enc(inp))
            target = frames[t] - frames[t-1]
            if model.use_fm:
                l = model.fm(h, target, noise_scale)
            else:
                l = ((model.head(h) - target)**2).mean()
            loss = loss + l
            if model.use_fm:
                delta = model.fm.sample_delta(h, 4)
            else:
                delta = model.head(h)
            delta = delta.clamp(-clip, clip)
            cur = cur + delta
        (loss / (T-1)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad()
    return model

def eval_mse(model, world, seed):
    ev = m.make_episode(world, 512, seed=9999)[0]
    out = {}
    with torch.no_grad():
        for H in (64, 256, 512):
            mse = 0.0
            for e in range(4):
                st = 64*e
                pred = model.rollout(ev[st], H, world, seed_rollout=seed+e)
                mse += ((pred - ev[st+1:st+1+H])**2).mean().item()
            out[f"mse_h{H}"] = mse/4
    return out

for ns in (0.5, 1.0):
    torch.manual_seed(42)
    model = m.CereWorldV7RolloutModel(use_flow_matching=True, use_episodic_anchor=True)
    model.fm = FlowHead2(128, 24)
    train_stable(model, world, 60, 42, noise_scale=ns)
    print("noise_scale", ns, eval_mse(model, world, 42))
