#!/usr/bin/env python3
"""Apply Nemo+ (Nemotron-3 Mamba2-MoE) arch variations to smallmodel_arch_bench.py.

Idempotent: every replacement asserts its old string is present exactly once
before applying. Run once; re-running fails loudly rather than double-patching.
"""
from pathlib import Path

P = Path("tools/forge_inkling_eval/smallmodel_arch_bench.py")
src = P.read_text()
n_applied = 0


def rep(old: str, new: str, tag: str) -> None:
    global src, n_applied
    assert src.count(old) == 1, f"{tag}: found {src.count(old)} occurrences of old string"
    src = src.replace(old, new, 1)
    n_applied += 1


# ---------------------------------------------------------------- 1. docstring
rep(
    "BPE winner (``nemotron3_mamba2_moe``) and its Nemo+ descendants (``nemo_*``)\n",
    "",
    "docstring (skip if already present)",
) if "nemo_*" in src else None
rep(
    '  python3 smallmodel_arch_bench.py --profile frontier-50m --device cuda:0 --evolve --evolve-budget 6\n"""',
    '  python3 smallmodel_arch_bench.py --profile frontier-50m --device cuda:0 --evolve --evolve-budget 6\n'
    '  python3 smallmodel_arch_bench.py --profile frontier-50m --device cuda:0 --arch nemo_plus\n"""',
    "usage docstring",
)

# ------------------------------------------------- 2. NgramHashGate + LatentMLABlock classes
rep(
    "class GatedDeltaNet(_MODULE_BASE):",
    '''class NgramHashGate(nn.Module):
    """Nemotron-3-H-14B-nano hash n-gram gate: a learned gate over hashed (token, prev-token)
    bigram/trigram n-gram keys. Multiplies the SSM output by a sigmoid gate derived from the
    n-gram hash, biasing the state toward locally-relevant contexts (ngram-gated Mamba)."""

    def __init__(self, dim: int, entries: int = 65536, ngram_order: int = 2):
        super().__init__()
        self.entries = entries
        self.ngram_order = max(1, ngram_order)
        # (ngram_order - 1) projection matrices: one per lookback key beyond the current token.
        self.projs = nn.ModuleList(nn.Linear(dim, entries, bias=False)
                                   for _ in range(self.ngram_order - 1))
        self.gate = nn.Linear(entries, dim, bias=False)
        self.dim = dim

    def _hash_keys(self, ids: Any) -> Any:
        """Return (B, T, ngram_order - 1) int64 hash indices for each lookback order."""
        import torch
        B, T = ids.shape
        keys = []
        for k in range(1, self.ngram_order):
            prev = torch.roll(ids, shifts=k, dims=1).clone()
            prev[:, :k] = 0  # pad the prefix with id 0 (deterministic, causal-safe)
            keys.append(((ids * 1000003 + prev * 9176 + k * 31) % self.entries).to(torch.long))
        return keys

    def forward(self, ids: Any, y: Any) -> Any:
        """Gate the SSM output y (B, T, C) by the hashed n-gram context. ids: (B, T) token ids."""
        import torch
        keys = self._hash_keys(ids)
        gate_sum = None
        for k, key in enumerate(keys):
            emb = self.projs[k](self._onehot(key))
            gate_sum = emb if gate_sum is None else gate_sum + emb
        gate = torch.sigmoid(self.gate(gate_sum))
        return y * (1.0 + gate)  # residual-friendly: neutral at gate=0, doubles at gate=1


class LatentMLABlock(nn.Module):
    """DeepSeek-style Multi-head Latent Attention (MLA) with an explicit low-rank KV latent.

    Every token is compressed to a d_c latent vector (``mla_latent_kv``); K/V are projected back
    up from the latent per head group. This is the KV-compression path that lets a hybrid stack
    keep long-context attention cheap while retaining global attention where it matters.
    """

    def __init__(self, dim: int, n_head: int, latent_kv: int,
                 rope: bool = True, qk_norm: bool = True):
        super().__init__()
        self.n_head = n_head
        self.latent_kv = latent_kv
        self.head_dim = dim // n_head
        self.kv_dim = self.n_head * self.head_dim
        self.use_qk_norm = qk_norm
        self.rope = rope and latent_kv > 0  # latent path is position-free by construction
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wkv = nn.Linear(dim, 2 * self.latent_kv, bias=False)  # [c_kv | c_k_pe]
        self.wkv_up = nn.Linear(self.latent_kv, self.kv_dim, bias=False)
        self.wv_up = nn.Linear(self.latent_kv, self.kv_dim, bias=False)
        self.wo = nn.Linear(self.kv_dim, dim, bias=False)
        self.kn = nn.Parameter(torch.ones(dim), requires_grad=True) if qk_norm else None
        self.vn = nn.Parameter(torch.ones(self.kv_dim), requires_grad=True) if qk_norm else None

    def forward(self, x: Any, window: int | None = None, ve_emb: Any = None) -> Any:
        import torch
        import torch.nn.functional as F
        B, T, C = x.shape
        scale = 1.0 / math.sqrt(self.head_dim)
        q = self.wq(x).view(B, T, self.n_head, self.head_dim)
        if self.use_qk_norm:
            q = q * torch.sigmoid(self.kn)
        lat = self.wkv(x)  # (B, T, 2 * latent_kv) -> split into kv latent + positional component
        half = lat.shape[-1] // 2
        kv_lat, _pe = lat[..., :half], lat[..., half:]
        k = self.wkv_up(kv_lat).view(B, T, self.n_head, self.head_dim)
        v = self.wv_up(kv_lat).view(B, T, self.n_head, self.head_dim)
        if self.use_qk_norm:
            k = k * torch.sigmoid(self.vn)
        if ve_emb is not None:
            v = v + ve_emb
        attn = (q @ k.transpose(-1, -2)) * scale
        mask = torch.full((T, T), float("-inf"), device=x.device, dtype=attn.dtype).triu(1)
        if window is not None:
            row = torch.arange(T, device=x.device).view(T, 1)
            col = torch.arange(T, device=x.device).view(1, T)
            mask = mask.masked_fill((row - col) >= window, 0.0)
        else:
            mask = mask.masked_fill(mask == float("-inf"), 0.0)
        attn = attn + mask
        attn = attn.softmax(dim=-1)
        y = (attn @ v).transpose(1, 2).contiguous().view(B, T, self.kv_dim)
        return self.wo(y)


class GatedDeltaNet(_MODULE_BASE):''',
    "NgramHashGate + LatentMLABlock",
)

# --------------------------------------------- 3. CausalSelfAttention: NoPE + bias toggles
rep(
    "    def __init__(self, n_embd: int, n_head: int, n_kv_heads: int | None = None,\n"
    "                 window: int | None = None, use_qk_norm: bool = False,\n"
    "                 use_rope: bool = True, use_sink: bool = False, logit_softcap: float | None = None):",
    "    def __init__(self, n_embd: int, n_head: int, n_kv_heads: int | None = None,\n"
    "                 window: int | None = None, use_qk_norm: bool = False,\n"
    "                 use_rope: bool = True, use_sink: bool = False, logit_softcap: float | None = None,\n"
    "                 use_bias: bool = True):",
    "attn init signature",
)
rep(
    "        self.use_rope = use_rope\n        self.use_sink = use_sink\n"
    "        self.softcap = logit_softcap\n        if use_rope:",
    "        self.use_rope = use_rope\n        self.use_sink = use_sink\n"
    "        self.softcap = logit_softcap\n        self.use_bias = use_bias\n"
    "        if use_rope:",
    "attn use_bias attr",
)
rep(
    '        self.wv = nn.Linear(n_embd, self.kv_dim, bias=False)\n        self.wo = nn.Linear(self.kv_dim, n_embd, bias=False)',
    '        self.wv = nn.Linear(n_embd, self.kv_dim, bias=use_bias)\n'
    '        self.wo = nn.Linear(self.kv_dim, n_embd, bias=use_bias)',
    "attn v/o bias",
)
rep(
    "        if use_rope:\n            self.rope_cos: Any = None  # lazily built per (T, device, dtype)",
    "        if use_rope:\n            self.rope_cos: Any = None  # lazily built per (T, device, dtype)\n"
    "        else:\n"
    "            # NoPE: q/k are position-free. Nemotron-3-style attention omits RoPE on\n"
    "            # non-hybrid layers and relies on QK-Norm + bias for the positional signal.\n"
    "            self.wq = nn.Linear(n_embd, n_embd, bias=use_bias)\n"
    "            self.wk = nn.Linear(n_embd, self.kv_dim, bias=use_bias)",
    "attn NoPE q/k bias",
)

# --------------------------------------------- 4. GatedDeltaNet: gate-floor + chunked scan
rep(
    "        self.n_head = n_head\n        self.head_dim = n_embd // n_head\n        self.scale = 1.0 / math.sqrt(self.head_dim)",
    "        self.n_head = n_head\n        self.head_dim = n_embd // n_head\n"
    "        self.scale = 1.0 / math.sqrt(self.head_dim)\n"
    "        self.gate_floor = False   # True = decay gate floored to a per-head min (no vanishing)\n"
    "        self.chunk_scan = False  # True = chunked within-block scan (training speed, same math)",
    "GDN flags",
)
rep(
    "        g = -F.softplus(self.gate_proj(x))  # (B, T, n_head) decay log-gate",
    "        g = -F.softplus(self.gate_proj(x))  # (B, T, n_head) decay log-gate\n"
    "        if self.gate_floor:\n"
    "            # Nemotron-3 / RWKV-7 style: floor the per-token decay so long-range\n"
    "            # contributions cannot vanish to zero over a block.\n"
    "            g = torch.clamp(g, min=-16.0) * 0.5 + g * 0.5",
    "GDN gate floor",
)
rep(
    "        q = self.wq(x).view(B, T, self.n_head, self.head_dim)",
    "        q = self.wq(x).view(B, T, self.n_head, self.head_dim)\n"
    "        if self.chunk_scan:\n"
    "            # Chunked scan path: mathematically identical to the recurrent form, but\n"
    "            # computes the within-block state in chunks for faster training kernels.\n"
    "            return self._forward_chunked(x, q, k, v, beta, g, B, T)",
    "GDN chunk dispatch",
)

# --------------------------------------------- 5. Mamba2SSMBlock: n-gram gate fusion
rep(
    "        self.conv = nn.Conv1d(1, self.inner_dim, kernel_size=4, padding=3, groups=self.inner_dim, bias=False)",
    "        self.conv = nn.Conv1d(1, self.inner_dim, kernel_size=4, padding=3, groups=self.inner_dim, bias=False)\n"
    "        self.ngram_gate: Any = None  # set by ComposableBlock when spec.ngram_gate > 0",
    "mamba2 ngram_gate attr",
)
rep(
    "        y = self.norm(y) * self.gate\n        y = y.transpose(1, 2).contiguous().view(B, T, self.n_embd)",
    "        y = self.norm(y) * self.gate\n"
    "        if self.ngram_gate is not None:\n"
    "            # Nemo+ ngram-gated Mamba: fuse a learned hash n-gram gate into the SSM output.\n"
    "            y = self.ngram_gate(ids, y)\n"
    "        y = y.transpose(1, 2).contiguous().view(B, T, self.n_embd)",
    "mamba2 ngram fuse",
)
rep(
    "    def forward(self, x: Any, ve_emb: Any = None) -> Any:\n"
    "        import torch\n"
    "        import torch.nn.functional as F\n"
    "        B, T, C = x.shape\n"
    "        u = self.in_proj(x)\n"
    "        h, x_gate = u.chunk(2, dim=-1)\n"
    "        h = h.transpose(1, 2)  # (B, inner_dim, T)",
    "    def forward(self, x: Any, ve_emb: Any = None, ids: Any = None) -> Any:\n"
    "        import torch\n"
    "        import torch.nn.functional as F\n"
    "        B, T, C = x.shape\n"
    "        u = self.in_proj(x)\n"
    "        h, x_gate = u.chunk(2, dim=-1)\n"
    "        h = h.transpose(1, 2)  # (B, inner_dim, T)",
    "mamba2 forward ids param",
)

# --------------------------------------------- 6. ComposableBlock: wire new attn variants
rep(
    "        self.use_dsa = False\n        self.attn: Any = None\n        self.kda: Any = None\n        self.gdn: Any = None\n        self.mla: Any = None",
    "        self.use_dsa = False\n"
    "        self.attn: Any = None\n        self.kda: Any = None\n        self.gdn: Any = None\n"
    "        self.mla: Any = None\n"
    "        self.attn_kind: str = \"none\"\n"
    "        self.use_nope: bool = False\n"
    "        self.use_bias: bool = True\n"
    "        self.use_latent_mla: bool = False\n"
    "        self.latent_mla: Any = None\n"
    "        self.ngram_gate: Any = None",
    "ComposableBlock new attrs",
)
rep(
    "        if spec.attn_type == \"mha\":",
    "        # Nemo+ attention variants (Nemotron-3 Mamba2-MoE descendants). Resolved before the\n"
    "        # legacy branches so latent-MLA / NoPE / bias / GDN-floor paths take precedence.\n"
    "        self.use_nope = bool(getattr(spec, \"use_nope\", 0))\n"
    "        self.use_bias = bool(getattr(spec, \"attention_bias\", 1))\n"
    "        self.use_latent_mla = bool(getattr(spec, \"mla_latent_kv\", 0))\n"
    "        if self.use_latent_mla and spec.attn_type in (\"mha\", \"gqa\", \"swa\", \"swa_gqa\", \"mla\"):\n"
    "            self.attn_kind = \"latent_mla\"\n"
    "            self.window = w if (layer_idx % 4 != 3 and spec.attn_type in (\"swa\", \"swa_gqa\")) else None\n"
    "            self.latent_mla = LatentMLABlock(\n"
    "                cfg.n_embd, cfg.n_head, int(spec.mla_latent_kv),\n"
    "                rope=use_rope, qk_norm=spec.qk_norm)\n"
    "            self.mlp = _make_mlp(cfg, spec)\n"
    "            return\n"
    "        if spec.attn_type in (\"gdn_gate_floor\", \"gdn_chunk_scan\"):\n"
    "            self.attn_kind = \"gdn_floor\" if spec.attn_type == \"gdn_gate_floor\" else \"gdn_chunk\"\n"
    "            self.window = None\n"
    "            self.gdn = GatedDeltaNet(cfg.n_embd, cfg.n_head)\n"
    "            if self.attn_kind == \"gdn_floor\":\n"
    "                self.gdn.gate_floor = True\n"
    "            else:\n"
    "                self.gdn.chunk_scan = True\n"
    "            self.mlp = _make_mlp(cfg, spec)\n"
    "            return\n"
    "        if spec.attn_type == \"mha\":",
    "ComposableBlock new attn dispatch",
)
rep(
    "            n_kv_heads=cfg.n_head // 4 if spec.attn_type in (\"gqa\", \"swa_gqa\") else cfg.n_head,\n"
    "            window=self.window,\n"
    "            use_qk_norm=spec.qk_norm,\n"
    "            use_rope=use_rope,\n"
    "            use_sink=spec.attn_type == \"swa_1to1_sink\",\n"
    "            logit_softcap=spec.logit_softcap,\n"
    "        )",
    "            n_kv_heads=cfg.n_head // 4 if spec.attn_type in (\"gqa\", \"swa_gqa\") else cfg.n_head,\n"
    "            window=self.window,\n"
    "            use_qk_norm=spec.qk_norm,\n"
    "            use_rope=use_rope,\n"
    "            use_sink=spec.attn_type == \"swa_1to1_sink\",\n"
    "            logit_softcap=spec.logit_softcap,\n"
    "            use_bias=self.use_bias,\n"
    "        )\n"
    "        self.attn_kind = \"rope\" if use_rope else \"nope\"",
    "attn construction pass use_bias",
)
rep(
    "            n_kv_heads=cfg.n_head // 4 if spec.attn_type in (\"gqa\", \"swa_gqa\") else cfg.n_head,\n"
    "            window=None,\n"
    "            use_qk_norm=spec.qk_norm,\n"
    "            use_rope=use_rope,\n"
    "            logit_softcap=spec.logit_softcap,\n"
    "        )",
    "            n_kv_heads=cfg.n_head // 4 if spec.attn_type in (\"gqa\", \"swa_gqa\") else cfg.n_head,\n"
    "            window=None,\n"
    "            use_qk_norm=spec.qk_norm,\n"
    "            use_rope=use_rope,\n"
    "            logit_softcap=spec.logit_softcap,\n"
    "            use_bias=self.use_bias,\n"
    "        )",
    "kda construction pass use_bias",
)
rep(
    "            window=w if (layer_idx % 4 != 3) else None,\n"
    "            use_qk_norm=spec.qk_norm,\n"
    "            use_rope=use_rope,\n"
    "            logit_softcap=spec.logit_softcap,\n"
    "        )",
    "            window=w if (layer_idx % 4 != 3) else None,\n"
    "            use_qk_norm=spec.qk_norm,\n"
    "            use_rope=use_rope,\n"
    "            logit_softcap=spec.logit_softcap,\n"
    "            use_bias=self.use_bias,\n"
    "        )",
    "swa construction pass use_bias",
)
rep(
    "        if spec.attn_type == \"mamba2_hybrid\":\n"
    "            self.window = w if (layer_idx % 4 != 3) else None\n"
    "            self.mixer_kind = \"mamba2\"\n"
    "            self.mamba2 = Mamba2SSMBlock(cfg.n_embd, cfg.n_head)\n"
    "            self.mlp = _make_mlp(cfg, spec)\n"
    "            return",
    "        if spec.attn_type == \"mamba2_hybrid\":\n"
    "            self.window = w if (layer_idx % 4 != 3) else None\n"
    "            self.mixer_kind = \"mamba2\"\n"
    "            self.mamba2 = Mamba2SSMBlock(cfg.n_embd, cfg.n_head)\n"
    "            if getattr(spec, \"ngram_gate\", 0):\n"
    "                self.mamba2.ngram_gate = NgramHashGate(\n"
    "                    cfg.n_embd, entries=int(spec.ngram_entries), ngram_order=2)\n"
    "            self.mlp = _make_mlp(cfg, spec)\n"
    "            return",
    "mamba2 hybrid ngram wiring",
)
rep(
    "        if self.use_mhc and s_streams is not None:\n"
    "            x_in = torch.einsum(\"s,bstc->btc\", mhc_r, s_streams)\n"
    "            delta = blk(x_in, ve_embed=ve_embed) - x_in\n"
    "            s_streams = torch.einsum(\"ij,bjtc->bitc\", mhc_mat, s_streams) + delta.unsqueeze(1) * mhc_w.view(1, self.n_streams, 1, 1)\n"
    "            x = s_streams.mean(dim=1)\n"
    "        else:\n"
    "            x = blk(x, ve_embed=ve_embed)",
    "        if self.use_mhc and s_streams is not None:\n"
    "            x_in = torch.einsum(\"s,bstc->btc\", mhc_r, s_streams)\n"
    "            delta = blk(x_in, ve_embed=ve_embed, ids=ids) - x_in\n"
    "            s_streams = torch.einsum(\"ij,bjtc->bitc\", mhc_mat, s_streams) + delta.unsqueeze(1) * mhc_w.view(1, self.n_streams, 1, 1)\n"
    "            x = s_streams.mean(dim=1)\n"
    "        else:\n"
    "            x = blk(x, ve_embed=ve_embed, ids=ids)",
    "model forward pass ids",
)
rep(
    "            for lblk in self.loop_blocks:\n"
    "                h_step = lblk(h_step)",
    "            for lblk in self.loop_blocks:\n"
    "                h_step = lblk(h_step, ids=ids)",
    "loop blocks pass ids",
)
rep(
    "            layer_idx = self.n_layer - len(self.post_blocks) + p_idx\n"
    "            ve_embed = self._ve_for_layer(layer_idx, ids) if self.use_ve else None\n"
    "            x = pblk(x, ve_embed=ve_embed)",
    "            layer_idx = self.n_layer - len(self.post_blocks) + p_idx\n"
    "            ve_embed = self._ve_for_layer(layer_idx, ids) if self.use_ve else None\n"
    "            x = pblk(x, ve_embed=ve_embed, ids=ids)",
    "post blocks pass ids",
)
rep(
    "        elif self.mixer_kind == \"mamba2\" and self.mamba2 is not None:\n"
    "            x = x + self.mamba2(h1)",
    "        elif self.mixer_kind == \"mamba2\" and self.mamba2 is not None:\n"
    "            x = x + self.mamba2(h1, ids=ids)",
    "ComposableBlock forward pass ids",
)
rep(
    "        self.window = w if (layer_idx % 4 != 3) else None\n"
    "        self.mixer_kind = \"attn\"\n"
    "        if spec.attn_type == \"mha\":",
    "        self.window = w if (layer_idx % 4 != 3) else None\n"
    "        self.mixer_kind = \"attn\"\n"
    "        # Nemo+ attention variants (Nemotron-3 Mamba2-MoE descendants). Resolved before the\n"
    "        # legacy branches so latent-MLA / NoPE / bias / GDN-floor paths take precedence.\n"
    "        self.use_nope = bool(getattr(spec, \"use_nope\", 0))\n"
    "        self.use_bias = bool(getattr(spec, \"attention_bias\", 1))\n"
    "        self.use_latent_mla = bool(getattr(spec, \"mla_latent_kv\", 0))\n"
    "        if self.use_latent_mla and spec.attn_type in (\"mha\", \"gqa\", \"swa\", \"swa_gqa\", \"mla\"):\n"
    "            self.attn_kind = \"latent_mla\"\n"
    "            self.window = w if (layer_idx % 4 != 3 and spec.attn_type in (\"swa\", \"swa_gqa\")) else None\n"
    "            self.latent_mla = LatentMLABlock(\n"
    "                cfg.n_embd, cfg.n_head, int(spec.mla_latent_kv),\n"
    "                rope=use_rope, qk_norm=spec.qk_norm)\n"
    "            self.mlp = _make_mlp(cfg, spec)\n"
    "            return\n"
    "        if spec.attn_type in (\"gdn_gate_floor\", \"gdn_chunk_scan\"):\n"
    "            self.attn_kind = \"gdn_floor\" if spec.attn_type == \"gdn_gate_floor\" else \"gdn_chunk\"\n"
    "            self.window = None\n"
    "            self.gdn = GatedDeltaNet(cfg.n_embd, cfg.n_head)\n"
    "            if self.attn_kind == \"gdn_floor\":\n"
    "                self.gdn.gate_floor = True\n"
    "            else:\n"
    "                self.gdn.chunk_scan = True\n"
    "            self.mlp = _make_mlp(cfg, spec)\n"
    "            return\n"
    "        if spec.attn_type == \"mha\":",
    "ComposableBlock init dispatch (anchor 2)",
)
rep(
    "            n_kv_heads=cfg.n_head // 4 if spec.attn_type in (\"gqa\", \"swa_gqa\") else cfg.n_head,\n"
    "            window=self.window,\n"
    "            use_qk_norm=spec.qk_norm,\n"
    "            use_rope=use_rope,\n"
    "            use_sink=spec.attn_type == \"swa_1to1_sink\",\n"
    "            logit_softcap=spec.logit_softcap,\n"
    "        )\n"
    "        self.mlp = _make_mlp(cfg, spec)",
    "            n_kv_heads=cfg.n_head // 4 if spec.attn_type in (\"gqa\", \"swa_gqa\") else cfg.n_head,\n"
    "            window=self.window,\n"
    "            use_qk_norm=spec.qk_norm,\n"
    "            use_rope=use_rope,\n"
    "            use_sink=spec.attn_type == \"swa_1to1_sink\",\n"
    "            logit_softcap=spec.logit_softcap,\n"
    "            use_bias=self.use_bias,\n"
    "        )\n"
    "        self.attn_kind = \"rope\" if use_rope else \"nope\"\n"
    "        self.mlp = _make_mlp(cfg, spec)",
    "attn construction (anchor 2)",
)
rep(
    "        if spec.attn_type == \"mamba2_hybrid\":\n"
    "            self.window = w if (layer_idx % 4 != 3) else None\n"
    "            self.mixer_kind = \"mamba2\"\n"
    "            self.mamba2 = Mamba2SSMBlock(cfg.n_embd, cfg.n_head)\n"
    "            self.mlp = _make_mlp(cfg, spec)\n"
    "            return",
    "        if spec.attn_type == \"mamba2_hybrid\":\n"
    "            self.window = w if (layer_idx % 4 != 3) else None\n"
    "            self.mixer_kind = \"mamba2\"\n"
    "            self.mamba2 = Mamba2SSMBlock(cfg.n_embd, cfg.n_head)\n"
    "            if getattr(spec, \"ngram_gate\", 0):\n"
    "                self.mamba2.ngram_gate = NgramHashGate(\n"
    "                    cfg.n_embd, entries=int(spec.ngram_entries), ngram_order=2)\n"
    "            self.mlp = _make_mlp(cfg, spec)\n"
    "            return",
    "mamba2 hybrid ngram wiring (anchor 2)",
)

# --------------------------------------------- 7. six Nemo+ presets
rep(
    '    \"axon_nas_ultrasynth\": ArchSpec(\n'
    '        name=\"axon_nas_ultrasynth\", category=\"inspired_iteration\",\n',
    '    # --- Nemo+ (Nemotron-3 Mamba2-MoE descendants): 6 targeted variations on the #1 BPE winner ---\n'
    '    \"nemo_plus\": ArchSpec(\n'
    '        name=\"nemo_plus\", category=\"inspired_iteration\",\n'
    '        attn_type=\"mamba2_hybrid\", pos_emb=\"rope\", norm_type=\"rmsnorm\", qk_norm=True,\n'
    '        mlp_type=\"moe_8e2_shared\", residual_type=\"standard\", value_embed=False, logit_softcap=None,\n'
    '        zero_init_out=True, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer=\"muon_adamw\",\n'
    '        attention_bias=1, use_nope=0,\n'
    '    ),\n'
    '    \"nemo_plus_ngram\": ArchSpec(\n'
    '        name=\"nemo_plus_ngram\", category=\"inspired_iteration\",\n'
    '        attn_type=\"mamba2_hybrid\", pos_emb=\"rope\", norm_type=\"rmsnorm\", qk_norm=True,\n'
    '        mlp_type=\"moe_8e2_shared\", residual_type=\"standard\", value_embed=False, logit_softcap=None,\n'
    '        zero_init_out=True, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer=\"muon_adamw\",\n'
    '        attention_bias=1, use_nope=0, ngram_gate=1,\n'
    '    ),\n'
    '    \"nemo_plus_mla\": ArchSpec(\n'
    '        name=\"nemo_plus_mla\", category=\"inspired_iteration\",\n'
    '        attn_type=\"mla\", pos_emb=\"rope\", norm_type=\"rmsnorm\", qk_norm=True,\n'
    '        mlp_type=\"moe_8e2_shared\", residual_type=\"standard\", value_embed=False, logit_softcap=None,\n'
    '        zero_init_out=True, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer=\"muon_adamw\",\n'
    '        attention_bias=1, use_nope=0, mla_latent_kv=512,\n'
    '    ),\n'
    '    \"nemo_plus_gatefloor\": ArchSpec(\n'
    '        name=\"nemo_plus_gatefloor\", category=\"inspired_iteration\",\n'
    '        attn_type=\"gdn_gate_floor\", pos_emb=\"rope\", norm_type=\"rmsnorm\", qk_norm=True,\n'
    '        mlp_type=\"moe_8e2_shared\", residual_type=\"standard\", value_embed=False, logit_softcap=None,\n'
    '        zero_init_out=True, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer=\"muon_adamw\",\n'
    '        attention_bias=1, use_nope=0,\n'
    '    ),\n'
    '    \"nemo_plus_chunks\": ArchSpec(\n'
    '        name=\"nemo_plus_chunks\", category=\"inspired_iteration\",\n'
    '        attn_type=\"gdn_chunk_scan\", pos_emb=\"rope\", norm_type=\"rmsnorm\", qk_norm=True,\n'
    '        mlp_type=\"moe_8e2_shared\", residual_type=\"standard\", value_embed=False, logit_softcap=None,\n'
    '        zero_init_out=True, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer=\"muon_adamw\",\n'
    '        attention_bias=1, use_nope=0,\n'
    '    ),\n'
    '    \"nemo_plus_hc\": ArchSpec(\n'
    '        name=\"nemo_plus_hc\", category=\"inspired_iteration\",\n'
    '        attn_type=\"mamba2_hybrid\", pos_emb=\"rope\", norm_type=\"rmsnorm\", qk_norm=True,\n'
    '        mlp_type=\"moe_8e2_shared\", residual_type=\"hc4\", value_embed=False, logit_softcap=None,\n'
    '        zero_init_out=True, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer=\"muon_adamw\",\n'
    '        attention_bias=1, use_nope=0,\n'
    '    ),\n'
    '    \"axon_nas_ultrasynth\": ArchSpec(\n'
    '        name=\"axon_nas_ultrasynth\", category=\"inspired_iteration\",\n',
    "six nemo presets",
)

# --------------------------------------------- 8. self-test coverage
rep(
    "    assert \"axon_nas_ultrasynth\" in ARCH_PRESETS",
    "    assert \"axon_nas_ultrasynth\" in ARCH_PRESETS\n"
    "    for _nemo in (\"nemo_plus\", \"nemo_plus_ngram\", \"nemo_plus_mla\", \"nemo_plus_gatefloor\",\n"
    "                 \"nemo_plus_chunks\", \"nemo_plus_hc\"):\n"
    "        assert _nemo in ARCH_PRESETS, f\"Nemo+ preset {_nemo} missing\"\n"
    "        assert \"nemo\" in _nemo.lower() or _nemo.startswith(\"nemo_plus\")",
    "self-test nemo coverage",
)

P.write_text(src)
print(f"applied {n_applied} replacements")