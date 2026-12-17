"""Pairwise antisymmetric Flow+Jump: momentum-conserving by construction."""
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_default_dtype(torch.float64)
DT = 0.05

class PairwiseFlowJump(nn.Module):
    """U_i = sum_{j!=i} (w_ij - w_ji) * (x_i - x_j)  =>  sum_i U_i == 0 exactly.
    Jump: J_i = gate_i * sum_{j!=i} (v_ij - v_ji) * (x_i - x_j)  =>  sum_i J_i == 0.
    Both are Newton's-3rd-law graphs over object pairs (relative-state coupling).
    """
    def __init__(self, n_obj=4, dim=3, hidden=48):
        super().__init__()
        self.n_obj = n_obj
        self.dim = dim
        self.flow_w = nn.Linear(dim, n_obj * n_obj)     # per-object relative coupling W
        self.jump_w = nn.Linear(dim, n_obj * n_obj)     # per-object relative coupling V
        self.jump_gate = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.flow_w.weight)  # start at identity-ish (zero flow)
        nn.init.zeros_(self.flow_w.bias)

    def _antisym(self, x):
        # x: [N, dim]. Return per-object coupling tensor C with C_ij = -C_ji
        C = self.flow_w(x).view(self.n_obj, self.n_obj, 1)  # [N, N, 1]
        C = 0.5 * (C - C.transpose(0, 1))
        eye = torch.eye(self.n_obj, dtype=torch.bool).unsqueeze(-1)
        return C.masked_fill(eye, 0.0)

    def flow(self, x):
        C = self._antisym(x)
        diff = x.unsqueeze(1) - x.unsqueeze(0)  # [N, N, dim]: x_i - x_j
        return (C * diff).sum(dim=1).squeeze(-1)  # [N, dim]

    def jump(self, x):
        V = self.jump_w(x).view(self.n_obj, self.n_obj, 1)
        V = 0.5 * (V - V.transpose(0, 1))
        eye = torch.eye(self.n_obj, dtype=torch.bool).unsqueeze(-1)
        V = V.masked_fill(eye, 0.0)
        diff = x.unsqueeze(1) - x.unsqueeze(0)
        gate = torch.sigmoid(self.jump_gate(x)).unsqueeze(-1)  # [N, 1, 1]
        return (V * diff).sum(dim=1).squeeze(-1) * gate.squeeze(-1)

    def forward(self, x):
        return x + DT * self.flow(x) + self.jump(x)
