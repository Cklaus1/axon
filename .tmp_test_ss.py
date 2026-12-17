import importlib.util, torch, torch.nn as nn
spec = importlib.util.spec_from_file_location("proto", ".tmp_proto_v7.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
world = m.make_world(42)

def train_stable(model, world, steps, seed, p=0.5, clip=1.0, lr=3e-3):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for s in range(steps):
        frames, zones, branches = m.make_episode(world, 96, seed=1000+s)
        T, F = frames.shape
        h = model.enc(frames[0].unsqueeze(0))
        loss = 0.0
        cur = frames[0:1].clone()
        for t in range(1, T):
            if t > 1 and torch.rand(1).item() < p:
                inp = cur
            else:
                inp = frames[t].unsqueeze(0)
            h = model.gru(h, model.enc(inp))
            target = frames[t] - frames[t-1]
            if model.use_fm:
                l = model.fm(h, target)
            else:
                l = ((model.head(h) - target)**2).mean()
            loss = loss + l
            if model.use_fm:
                delta = model.fm.sample_delta(h, 4)
            else:
                delta = model.head(h)  # [1,24]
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

for name, fm, anc in [("mse", False, False), ("flow", True, True)]:
    torch.manual_seed(42)
    model = m.CereWorldV7RolloutModel(use_flow_matching=fm, use_episodic_anchor=anc)
    train_stable(model, world, 60, 42)
    print(name, eval_mse(model, world, 42))
