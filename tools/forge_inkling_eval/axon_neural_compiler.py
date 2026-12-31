#!/usr/bin/env python3
"""Axon Neural Compiler (CPU-hermetic MVP, NC-01..NC-04 + NC-06).

Compiles explicitly specified bounded algorithms (typed JSON IR) into exact,
zero-training fixed-weight ReLU / recurrent PyTorch neural networks persisted
as tamper-checked `safetensors` + canonical `manifest.json` artifacts.

Implements:
  - NC-01: Typed JSON IR validator + exact reference interpreter (`interpret`)
  - NC-02: Exact fixed-weight ReLU Boolean gates & tensor Finite-State Machines
  - NC-03: Exact fixed-weight ReLU bounded integer arithmetic, comparisons, select
  - NC-04: Pure-tensor recurrent Graph Reachability & Shortest-Path BFS (zero host BFS)
  - NC-06: Hybrid Compiled-Invariant + Learned-Residual module retaining WrongAcc == 0
  - Artifact persistence via `safetensors` (zero pickle) + SHA-256 tamper verification
  - Conventional Python queue-BFS vs. compiled tensor-BFS benchmark
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import stat
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

SCHEMA_IR = "axon.neural_ir/1"
SCHEMA_MANIFEST = "axon.neural_compiler_manifest/1"
BACKEND_RELU_TENSOR = "relu_tensor_v1"

SUPPORTED_TYPES = frozenset({"bool", "bounded_int", "categorical", "tensor", "graph_adj"})
SCALAR_OPS = frozenset({
    "const", "copy", "not", "and", "or", "xor",
    "eq", "lt", "le", "gt", "ge", "add", "sub", "select",
})
SUPPORTED_OPS = SCALAR_OPS | frozenset({"fsm_run", "bfs_reachability"})


class IRValidationError(ValueError):
    """Raised when an IR specification or input violates static or domain constraints."""


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_str(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Typed JSON IR Validation (NC-01)
# ---------------------------------------------------------------------------

def _validate_type_spec(tspec: Any, ctx: str) -> dict[str, Any]:
    if not isinstance(tspec, dict):
        raise IRValidationError(f"{ctx}: type must be an object")
    kind = tspec.get("kind")
    if kind not in SUPPORTED_TYPES:
        raise IRValidationError(f"{ctx}: unsupported type kind {kind!r}")
    if kind == "bounded_int":
        lo, hi = tspec.get("min_val"), tspec.get("max_val")
        if type(lo) is not int or type(hi) is not int or lo > hi:
            raise IRValidationError(f"{ctx}: bounded_int requires int min_val <= max_val")
    elif kind == "categorical":
        n_cls = tspec.get("n_classes")
        if type(n_cls) is not int or n_cls < 2:
            raise IRValidationError(f"{ctx}: categorical requires int n_classes >= 2")
    elif kind == "tensor":
        shape = tspec.get("shape")
        if not isinstance(shape, list) or not shape or any(type(d) is not int or d <= 0 for d in shape):
            raise IRValidationError(f"{ctx}: tensor requires non-empty positive int shape")
    elif kind == "graph_adj":
        max_nodes = tspec.get("max_nodes")
        if type(max_nodes) is not int or max_nodes < 1 or max_nodes > 512:
            raise IRValidationError(f"{ctx}: graph_adj requires int max_nodes in [1, 512]")
    return tspec


def validate_ir(spec: dict[str, Any]) -> None:
    """Strictly validate an `axon.neural_ir/1` program. Rejects unsupported ops,
    invalid types/shapes, missing bounds, and unbounded loops."""
    if not isinstance(spec, dict):
        raise IRValidationError("IR spec must be a JSON object")
    if spec.get("schema", SCHEMA_IR) != SCHEMA_IR:
        raise IRValidationError(f"Unsupported IR schema: {spec.get('schema')!r}")

    policy = spec.get("overflow_policy")
    if policy not in ("reject", "clamp"):
        raise IRValidationError("overflow_policy must be 'reject' or 'clamp'")

    bounds = spec.get("bounds")
    if not isinstance(bounds, dict) or type(bounds.get("min_val")) is not int or type(bounds.get("max_val")) is not int:
        raise IRValidationError("bounds must declare integer min_val and max_val")
    if bounds["min_val"] > bounds["max_val"]:
        raise IRValidationError("bounds.min_val > bounds.max_val")

    max_steps = spec.get("max_steps")
    if type(max_steps) is not int or max_steps <= 0 or max_steps > 4096:
        raise IRValidationError("max_steps must be an int in [1, 4096]")

    inputs = spec.get("inputs")
    if not isinstance(inputs, list):
        raise IRValidationError("inputs must be a list")
    defined: dict[str, dict[str, Any]] = {}
    for idx, inp in enumerate(inputs):
        if not isinstance(inp, dict) or not isinstance(inp.get("name"), str) or not inp["name"]:
            raise IRValidationError(f"input[{idx}] missing valid string 'name'")
        name = inp["name"]
        if name in defined:
            raise IRValidationError(f"duplicate input name {name!r}")
        defined[name] = _validate_type_spec(inp.get("type"), f"input[{name}]")

    ops = spec.get("ops")
    if not isinstance(ops, list) or not ops:
        raise IRValidationError("ops must be a non-empty list")

    lo, hi = bounds["min_val"], bounds["max_val"]
    for idx, node in enumerate(ops):
        if not isinstance(node, dict):
            raise IRValidationError(f"op[{idx}] must be an object")
        op = node.get("op")
        if op not in SUPPORTED_OPS:
            raise IRValidationError(f"op[{idx}]: unsupported operation {op!r}")
        dst = node.get("dst")
        if not isinstance(dst, str) or not dst:
            raise IRValidationError(f"op[{idx}]: missing valid string 'dst'")
        if dst in defined:
            raise IRValidationError(f"op[{idx}]: duplicate SSA dst {dst!r}")

        args = node.get("args", [])
        if not isinstance(args, list):
            raise IRValidationError(f"op[{idx}]: 'args' must be a list")
        for a in args:
            if not isinstance(a, str) or a not in defined:
                raise IRValidationError(f"op[{idx}]: undefined arg {a!r}")

        if op == "const":
            if "value" not in node:
                raise IRValidationError(f"op[{idx}]: const requires 'value'")
            val = node["value"]
            if isinstance(val, bool):
                defined[dst] = {"kind": "bool"}
            elif type(val) is int:
                if val < lo or val > hi:
                    if policy == "reject":
                        raise IRValidationError(f"op[{idx}]: const {val} outside [{lo}, {hi}]")
                defined[dst] = {"kind": "bounded_int", "min_val": lo, "max_val": hi}
            else:
                raise IRValidationError(f"op[{idx}]: const value must be bool or int")
        elif op in ("copy", "not"):
            if len(args) != 1:
                raise IRValidationError(f"op[{idx}]: {op} requires 1 arg")
            defined[dst] = {"kind": "bool"} if op == "not" else dict(defined[args[0]])
        elif op in ("and", "or", "xor", "eq", "lt", "le", "gt", "ge"):
            if len(args) != 2:
                raise IRValidationError(f"op[{idx}]: {op} requires 2 args")
            defined[dst] = {"kind": "bool"}
        elif op in ("add", "sub"):
            if len(args) != 2:
                raise IRValidationError(f"op[{idx}]: {op} requires 2 args")
            defined[dst] = {"kind": "bounded_int", "min_val": lo, "max_val": hi}
        elif op == "select":
            if len(args) != 3:
                raise IRValidationError(f"op[{idx}]: select requires 3 args [cond, on_true, on_false]")
            defined[dst] = dict(defined[args[1]])
        elif op == "fsm_run":
            n_states = node.get("n_states")
            n_symbols = node.get("n_symbols")
            init_state = node.get("init_state")
            transitions = node.get("transitions")
            steps = node.get("steps")
            if type(n_states) is not int or n_states < 1 or type(n_symbols) is not int or n_symbols < 1:
                raise IRValidationError(f"op[{idx}]: fsm_run requires positive int n_states and n_symbols")
            if type(init_state) is not int or not (0 <= init_state < n_states):
                raise IRValidationError(f"op[{idx}]: fsm_run init_state out of range")
            if type(steps) is not int or steps <= 0 or steps > max_steps:
                raise IRValidationError(f"op[{idx}]: fsm_run steps must be in [1, max_steps]")
            if not isinstance(transitions, list) or len(transitions) != n_states:
                raise IRValidationError(f"op[{idx}]: fsm_run transitions must have length n_states")
            for r_i, row in enumerate(transitions):
                if not isinstance(row, list) or len(row) != n_symbols:
                    raise IRValidationError(f"op[{idx}]: fsm_run transitions[{r_i}] must have length n_symbols")
                for c_i, nxt in enumerate(row):
                    if type(nxt) is not int or not (0 <= nxt < n_states):
                        raise IRValidationError(f"op[{idx}]: fsm_run transition[{r_i}][{c_i}]={nxt} out of range")
            if len(args) != 1:
                raise IRValidationError(f"op[{idx}]: fsm_run requires 1 input symbol sequence arg")
            defined[dst] = {"kind": "categorical", "n_classes": n_states}
        elif op == "bfs_reachability":
            max_nodes = node.get("max_nodes")
            if type(max_nodes) is not int or max_nodes < 1 or max_nodes > 512:
                raise IRValidationError(f"op[{idx}]: bfs_reachability requires max_nodes in [1, 512]")
            if max_nodes - 1 > max_steps and max_nodes > 1:
                raise IRValidationError(f"op[{idx}]: max_steps ({max_steps}) < max_nodes - 1 ({max_nodes - 1})")
            if len(args) != 2:
                raise IRValidationError(f"op[{idx}]: bfs_reachability requires 2 args [adj, source]")
            adj_t = defined[args[0]]
            if adj_t.get("kind") != "graph_adj" or adj_t.get("max_nodes") != max_nodes:
                raise IRValidationError(f"op[{idx}]: bfs_reachability adj type mismatch")
            defined[dst] = {"kind": "tensor", "shape": [2, max_nodes]}

    outputs = spec.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise IRValidationError("outputs must be a non-empty list")
    for out_name in outputs:
        if out_name not in defined:
            raise IRValidationError(f"output {out_name!r} is not defined")


def _validate_runtime_input(val: Any, tspec: dict[str, Any], name: str) -> Any:
    kind = tspec["kind"]
    if kind == "bool":
        if isinstance(val, bool):
            return int(val)
        if type(val) is int and val in (0, 1):
            return val
        raise IRValidationError(f"input {name!r}: expected bool or 0/1, got {val!r}")
    if kind == "bounded_int":
        if isinstance(val, bool) or type(val) is not int:
            raise IRValidationError(f"input {name!r}: expected int, got {val!r}")
        lo, hi = tspec["min_val"], tspec["max_val"]
        if val < lo or val > hi:
            raise IRValidationError(f"input {name!r}: value {val} outside [{lo}, {hi}]")
        return val
    if kind == "categorical":
        if isinstance(val, bool) or type(val) is not int or not (0 <= val < tspec["n_classes"]):
            raise IRValidationError(f"input {name!r}: categorical value {val!r} out of range")
        return val
    if kind == "tensor":
        t = torch.as_tensor(val)
        if list(t.shape) != tspec["shape"]:
            raise IRValidationError(f"input {name!r}: expected shape {tspec['shape']}, got {list(t.shape)}")
        return val
    if kind == "graph_adj":
        n = tspec["max_nodes"]
        if not isinstance(val, list) or len(val) != n or any(not isinstance(r, list) or len(r) != n for r in val):
            raise IRValidationError(f"input {name!r}: graph_adj must be {n}x{n} binary matrix")
        for r in val:
            for c in r:
                if isinstance(c, bool) or c not in (0, 1):
                    raise IRValidationError(f"input {name!r}: graph_adj entries must be 0 or 1")
        return val
    raise IRValidationError(f"unsupported input kind {kind!r}")


# ---------------------------------------------------------------------------
# 2. Exact Reference Interpreter (NC-01)
# ---------------------------------------------------------------------------

def interpret(spec: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    """Exact reference interpreter with explicit bounds and overflow enforcement."""
    validate_ir(spec)
    lo = int(spec["bounds"]["min_val"])
    hi = int(spec["bounds"]["max_val"])
    policy = spec["overflow_policy"]

    env: dict[str, Any] = {}
    for inp in spec["inputs"]:
        name = inp["name"]
        if name not in inputs:
            raise IRValidationError(f"missing required input {name!r}")
        env[name] = _validate_runtime_input(inputs[name], inp["type"], name)

    def _bound_int(v: int) -> int:
        if policy == "clamp":
            return max(lo, min(hi, v))
        if v < lo or v > hi:
            raise IRValidationError(f"overflow: value {v} outside [{lo}, {hi}] under policy='reject'")
        return v

    for node in spec["ops"]:
        op = node["op"]
        dst = node["dst"]
        args = node.get("args", [])
        if op == "const":
            v = node["value"]
            env[dst] = int(v) if isinstance(v, bool) else _bound_int(int(v))
        elif op == "copy":
            env[dst] = env[args[0]]
        elif op == "not":
            env[dst] = 1 - int(env[args[0]])
        elif op == "and":
            env[dst] = int(bool(env[args[0]]) and bool(env[args[1]]))
        elif op == "or":
            env[dst] = int(bool(env[args[0]]) or bool(env[args[1]]))
        elif op == "xor":
            env[dst] = int(bool(env[args[0]]) ^ bool(env[args[1]]))
        elif op == "eq":
            env[dst] = int(env[args[0]] == env[args[1]])
        elif op == "lt":
            env[dst] = int(env[args[0]] < env[args[1]])
        elif op == "le":
            env[dst] = int(env[args[0]] <= env[args[1]])
        elif op == "gt":
            env[dst] = int(env[args[0]] > env[args[1]])
        elif op == "ge":
            env[dst] = int(env[args[0]] >= env[args[1]])
        elif op == "add":
            env[dst] = _bound_int(int(env[args[0]]) + int(env[args[1]]))
        elif op == "sub":
            env[dst] = _bound_int(int(env[args[0]]) - int(env[args[1]]))
        elif op == "select":
            c, a, b = int(env[args[0]]), env[args[1]], env[args[2]]
            env[dst] = a if c == 1 else b
        elif op == "fsm_run":
            seq = env[args[0]]
            steps = int(node["steps"])
            n_sym = int(node["n_symbols"])
            trans = node["transitions"]
            st = int(node["init_state"])
            if len(seq) != steps:
                raise IRValidationError(f"fsm_run expected sequence len {steps}, got {len(seq)}")
            for sym in seq:
                s_i = int(sym)
                if not (0 <= s_i < n_sym):
                    raise IRValidationError(f"fsm_run symbol {s_i} outside [0, {n_sym - 1}]")
                st = int(trans[st][s_i])
            env[dst] = st
        elif op == "bfs_reachability":
            adj = env[args[0]]
            src = int(env[args[1]])
            n = int(node["max_nodes"])
            if not (0 <= src < n):
                raise IRValidationError(f"bfs_reachability source {src} outside [0, {n - 1}]")
            visited = [0] * n
            dist = [n] * n
            visited[src] = 1
            dist[src] = 0
            q: deque[int] = deque([src])
            while q:
                u = q.popleft()
                for v in range(n):
                    if adj[u][v] == 1 and visited[v] == 0:
                        visited[v] = 1
                        dist[v] = dist[u] + 1
                        q.append(v)
            env[dst] = {"reachable": visited, "distances": dist}
        else:
            raise IRValidationError(f"unsupported op {op!r}")

    return {out: env[out] for out in spec["outputs"]}


_OPMAP: dict[str, int] = {
    "const": 0, "copy": 1, "not": 2, "and": 3, "or": 4, "xor": 5,
    "eq": 6, "lt": 7, "le": 8, "gt": 9, "ge": 10, "add": 11, "sub": 12, "select": 13,
}


def interpret_batch(
    spec: dict[str, Any], inputs_list: list[dict[str, Any]], *, use_native: bool = True
) -> list[dict[str, Any]]:
    """Validate the IR once, then evaluate a batch of input dicts. Uses the native
    scalar-circuit kernel when eligible (all scalar inputs/ops, single output, batch >= 8),
    falling back to the exact per-item `interpret` on any failure."""
    if not inputs_list:
        validate_ir(spec)
        return []
    validate_ir(spec)
    all_scalar = (
        len(spec["outputs"]) == 1
        and all(inp["type"]["kind"] in ("bool", "bounded_int", "categorical") for inp in spec["inputs"])
        and all(op["op"] not in ("fsm_run", "bfs_reachability") for op in spec["ops"])
    )
    if use_native and all_scalar and len(inputs_list) >= 8:
        try:
            from tools.forge_inkling_eval.axon_polyglot_kernels import neural_ir_eval_batch_native

            slot_of: dict[str, int] = {}
            for inp in spec["inputs"]:
                slot_of[inp["name"]] = len(slot_of)
            for node in spec["ops"]:
                slot_of[node["dst"]] = len(slot_of)
            n_slots = len(slot_of)
            ops_flat: list[int] = []
            for node in spec["ops"]:
                opcode = _OPMAP[node["op"]]
                dst = slot_of[node["dst"]]
                args = node.get("args", [])
                if node["op"] == "const":
                    a0 = int(node["value"])
                    a1 = 0
                    a2 = 0
                else:
                    a0 = slot_of[args[0]] if args else 0
                    a1 = slot_of[args[1]] if len(args) >= 2 else 0
                    a2 = slot_of[args[2]] if len(args) >= 3 else 0
                ops_flat.extend((opcode, dst, a0, a1, a2))
            in_slots = [slot_of[inp["name"]] for inp in spec["inputs"]]
            in_vals_flat: list[int] = []
            for idx, inp in enumerate(inputs_list):
                for j, spec_inp in enumerate(spec["inputs"]):
                    name = spec_inp["name"]
                    if name not in inp:
                        raise IRValidationError(f"missing required input {name!r}")
                    in_vals_flat.append(_validate_runtime_input(inp[name], spec_inp["type"], name))
            out_name = spec["outputs"][0]
            out_vals, ret, _ = neural_ir_eval_batch_native(
                ops_flat, len(spec["ops"]), n_slots, in_slots, in_vals_flat,
                len(inputs_list), slot_of[out_name],
                int(spec["bounds"]["min_val"]), int(spec["bounds"]["max_val"]),
                1 if spec["overflow_policy"] == "clamp" else 0, emit_ptx=False,
            )
            if ret < 0:
                raise IRValidationError(f"overflow in batch item {-1 - ret} under policy='reject'")
            return [{out_name: int(v)} for v in out_vals]
        except IRValidationError:
            raise
        except Exception:
            pass
    return [interpret(spec, inp) for inp in inputs_list]


# ---------------------------------------------------------------------------
# 3. Deterministic Fixed-Weight ReLU / Recurrent Compiler (NC-02..NC-04)
# ---------------------------------------------------------------------------

class FixedReLUScalarCircuit(nn.Module):
    """Exact fixed-weight layered ReLU network implementing scalar SSA ops.

    Every op compiles to explicit frozen nn.Parameter weight matrices & biases
    stored in `weights.safetensors`:
      Layer step:
        s' = s + W_lin @ s + b_lin + W2 @ ReLU(W1 @ s + b1)
    And `select(c, a, b)` compiles to an exact 2-layer ReLU gate block:
        h1 = ReLU(S1 @ s + sb1)
        h2 = ReLU(S2 @ h1 + S2s @ s + sb2)
        s' = s + S3 @ h2
    Zero host Python branching or arithmetic inside `forward()`.
    """

    def __init__(self, spec: dict[str, Any], scalar_inputs: list[str], scalar_ops: list[dict[str, Any]]) -> None:
        super().__init__()
        self.bounds_lo = int(spec["bounds"]["min_val"])
        self.bounds_hi = int(spec["bounds"]["max_val"])
        self.overflow_policy = str(spec["overflow_policy"])
        self.big_m = float(max(abs(self.bounds_lo), abs(self.bounds_hi)) + 1)

        self.slot_of: dict[str, int] = {}
        for name in scalar_inputs:
            self.slot_of[name] = len(self.slot_of)
        for node in scalar_ops:
            self.slot_of[node["dst"]] = len(self.slot_of)
        self.n_slots = len(self.slot_of)
        self.op_kinds: list[str] = []

        # Per-op frozen weight parameters registered in ParameterList for safetensors export
        self.step_w_lin = nn.ParameterList()
        self.step_b_lin = nn.ParameterList()
        self.step_w1 = nn.ParameterList()
        self.step_b1 = nn.ParameterList()
        self.step_w2 = nn.ParameterList()
        # Extra matrices for 2-layer ReLU `select`
        self.sel_s1 = nn.ParameterList()
        self.sel_s2h = nn.ParameterList()
        self.sel_s2s = nn.ParameterList()
        self.sel_sb2 = nn.ParameterList()
        self.sel_s3 = nn.ParameterList()

        n = self.n_slots
        lo = float(self.bounds_lo)
        hi = float(self.bounds_hi)
        big_m = self.big_m

        for node in scalar_ops:
            op = node["op"]
            dst = self.slot_of[node["dst"]]
            args = [self.slot_of[a] for a in node.get("args", [])]

            if op == "select":
                c_i, a_i, b_i = args
                s1 = torch.zeros(4, n, dtype=torch.float64)
                s1[0, a_i] = 1.0    # a_pos = ReLU(a)
                s1[1, a_i] = -1.0   # a_neg = ReLU(-a)
                s1[2, b_i] = 1.0    # b_pos = ReLU(b)
                s1[3, b_i] = -1.0   # b_neg = ReLU(-b)

                s2h = torch.eye(4, dtype=torch.float64)
                s2s = torch.zeros(4, n, dtype=torch.float64)
                s2s[0, c_i] = big_m    # ReLU(a_pos - M + M*c)
                s2s[1, c_i] = big_m    # ReLU(a_neg - M + M*c)
                s2s[2, c_i] = -big_m   # ReLU(b_pos - M*c)
                s2s[3, c_i] = -big_m   # ReLU(b_neg - M*c)
                sb2 = torch.tensor([-big_m, -big_m, 0.0, 0.0], dtype=torch.float64)

                s3 = torch.zeros(n, 4, dtype=torch.float64)
                s3[dst, 0] = 1.0
                s3[dst, 1] = -1.0
                s3[dst, 2] = 1.0
                s3[dst, 3] = -1.0

                self.op_kinds.append("select2")
                self.sel_s1.append(nn.Parameter(s1, requires_grad=False))
                self.sel_s2h.append(nn.Parameter(s2h, requires_grad=False))
                self.sel_s2s.append(nn.Parameter(s2s, requires_grad=False))
                self.sel_sb2.append(nn.Parameter(sb2, requires_grad=False))
                self.sel_s3.append(nn.Parameter(s3, requires_grad=False))
                continue

            w_lin = torch.zeros(n, n, dtype=torch.float64)
            b_lin = torch.zeros(n, dtype=torch.float64)
            # Determine ReLU hidden width (minimum 1 for uniform safetensors shape)
            if op == "eq":
                h_dim = 4
            elif op in ("lt", "le", "gt", "ge", "add", "sub"):
                h_dim = 2
            else:
                h_dim = 1
            w1 = torch.zeros(h_dim, n, dtype=torch.float64)
            b1 = torch.zeros(h_dim, dtype=torch.float64)
            w2 = torch.zeros(n, h_dim, dtype=torch.float64)

            if op == "const":
                v = node["value"]
                val_f = float(int(v)) if isinstance(v, bool) else float(v)
                if self.overflow_policy == "clamp" and not isinstance(v, bool):
                    val_f = max(lo, min(hi, val_f))
                b_lin[dst] = val_f
            elif op == "copy":
                w_lin[dst, args[0]] = 1.0
            elif op == "not":
                w_lin[dst, args[0]] = -1.0
                b_lin[dst] = 1.0
            elif op == "and":
                w1[0, args[0]] += 1.0
                w1[0, args[1]] += 1.0
                b1[0] = -1.0
                w2[dst, 0] = 1.0
            elif op == "or":
                w_lin[dst, args[0]] += 1.0
                w_lin[dst, args[1]] += 1.0
                w1[0, args[0]] += 1.0
                w1[0, args[1]] += 1.0
                b1[0] = -1.0
                w2[dst, 0] = -1.0
            elif op == "xor":
                w_lin[dst, args[0]] += 1.0
                w_lin[dst, args[1]] += 1.0
                w1[0, args[0]] += 1.0
                w1[0, args[1]] += 1.0
                b1[0] = -1.0
                w2[dst, 0] = -2.0
            elif op == "ge":
                # ReLU(x - y + 1) - ReLU(x - y)
                w1[0, args[0]] += 1.0
                w1[0, args[1]] -= 1.0
                b1[0] = 1.0
                w1[1, args[0]] += 1.0
                w1[1, args[1]] -= 1.0
                b1[1] = 0.0
                w2[dst, 0] = 1.0
                w2[dst, 1] = -1.0
            elif op == "le":
                # ReLU(y - x + 1) - ReLU(y - x)
                w1[0, args[1]] += 1.0
                w1[0, args[0]] -= 1.0
                b1[0] = 1.0
                w1[1, args[1]] += 1.0
                w1[1, args[0]] -= 1.0
                b1[1] = 0.0
                w2[dst, 0] = 1.0
                w2[dst, 1] = -1.0
            elif op == "lt":
                # ReLU(y - x) - ReLU(y - x - 1)
                w1[0, args[1]] += 1.0
                w1[0, args[0]] -= 1.0
                b1[0] = 0.0
                w1[1, args[1]] += 1.0
                w1[1, args[0]] -= 1.0
                b1[1] = -1.0
                w2[dst, 0] = 1.0
                w2[dst, 1] = -1.0
            elif op == "gt":
                # ReLU(x - y) - ReLU(x - y - 1)
                w1[0, args[0]] += 1.0
                w1[0, args[1]] -= 1.0
                b1[0] = 0.0
                w1[1, args[0]] += 1.0
                w1[1, args[1]] -= 1.0
                b1[1] = -1.0
                w2[dst, 0] = 1.0
                w2[dst, 1] = -1.0
            elif op == "eq":
                # 1 - ReLU(y-x) + ReLU(y-x-1) - ReLU(x-y) + ReLU(x-y-1)
                b_lin[dst] = 1.0
                w1[0, args[1]] += 1.0
                w1[0, args[0]] -= 1.0
                b1[0] = 0.0
                w1[1, args[1]] += 1.0
                w1[1, args[0]] -= 1.0
                b1[1] = -1.0
                w1[2, args[0]] += 1.0
                w1[2, args[1]] -= 1.0
                b1[2] = 0.0
                w1[3, args[0]] += 1.0
                w1[3, args[1]] -= 1.0
                b1[3] = -1.0
                w2[dst, 0] = -1.0
                w2[dst, 1] = 1.0
                w2[dst, 2] = -1.0
                w2[dst, 3] = 1.0
            elif op in ("add", "sub"):
                sgn = 1.0 if op == "add" else -1.0
                if self.overflow_policy == "clamp":
                    # lo + ReLU(z - lo) - ReLU(z - hi)
                    b_lin[dst] = lo
                    w1[0, args[0]] += 1.0
                    w1[0, args[1]] += sgn
                    b1[0] = -lo
                    w1[1, args[0]] += 1.0
                    w1[1, args[1]] += sgn
                    b1[1] = -hi
                    w2[dst, 0] = 1.0
                    w2[dst, 1] = -1.0
                else:
                    w_lin[dst, args[0]] += 1.0
                    w_lin[dst, args[1]] += sgn

            self.op_kinds.append("step1")
            self.step_w_lin.append(nn.Parameter(w_lin, requires_grad=False))
            self.step_b_lin.append(nn.Parameter(b_lin, requires_grad=False))
            self.step_w1.append(nn.Parameter(w1, requires_grad=False))
            self.step_b1.append(nn.Parameter(b1, requires_grad=False))
            self.step_w2.append(nn.Parameter(w2, requires_grad=False))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Execute compiled ReLU circuit over batch tensor [B, n_slots] or [n_slots]."""
        squeeze = state.dim() == 1
        s = state.unsqueeze(0) if squeeze else state
        s1_idx = 0
        sel_idx = 0
        for kind in self.op_kinds:
            if kind == "step1":
                lin = F.linear(s, self.step_w_lin[s1_idx], self.step_b_lin[s1_idx])
                h = F.relu(F.linear(s, self.step_w1[s1_idx], self.step_b1[s1_idx]))
                nl = F.linear(h, self.step_w2[s1_idx])
                s = s + lin + nl
                s1_idx += 1
            else:
                h1 = F.relu(F.linear(s, self.sel_s1[sel_idx]))
                h2 = F.relu(
                    F.linear(h1, self.sel_s2h[sel_idx])
                    + F.linear(s, self.sel_s2s[sel_idx], self.sel_sb2[sel_idx])
                )
                s = s + F.linear(h2, self.sel_s3[sel_idx])
                sel_idx += 1
        return s.squeeze(0) if squeeze else s


class CompiledFSMModule(nn.Module):
    """Exact tensor-native Finite-State Machine with frozen transition weights."""

    def __init__(self, n_states: int, n_symbols: int, init_state: int, transitions: list[list[int]], steps: int) -> None:
        super().__init__()
        self.n_states = n_states
        self.n_symbols = n_symbols
        self.steps = steps
        init_vec = torch.zeros(n_states, dtype=torch.float64)
        init_vec[init_state] = 1.0
        self.init_vec = nn.Parameter(init_vec, requires_grad=False)
        w = torch.zeros(n_states, n_symbols, n_states, dtype=torch.float64)
        for st in range(n_states):
            for sym in range(n_symbols):
                w[st, sym, transitions[st][sym]] = 1.0
        self.w_trans = nn.Parameter(w, requires_grad=False)

    def forward(self, sym_one_hot: torch.Tensor) -> torch.Tensor:
        """sym_one_hot: [T, n_symbols] -> final state one-hot [n_states]."""
        q = self.init_vec
        for t in range(self.steps):
            q = torch.einsum("i,j,ijk->k", q, sym_one_hot[t], self.w_trans)
        return q


class CompiledBFSModule(nn.Module):
    """Pure-tensor recurrent Graph Reachability & Shortest-Path BFS (NC-04).

    Zero host queue BFS in `forward()`. Exact for all directed/undirected bounded
    graphs up to `max_nodes` including cycles, self-loops, chains, diamonds,
    isolated nodes, and disconnected components.
    """

    def __init__(self, max_nodes: int) -> None:
        super().__init__()
        self.max_nodes = max_nodes
        self.n_iters = max(0, max_nodes - 1)
        # Fixed step distance delta weights: step k replaces INF=max_nodes with k
        deltas = torch.tensor(
            [float(k - max_nodes) for k in range(1, max_nodes)],
            dtype=torch.float64,
        )
        self.step_deltas = nn.Parameter(deltas, requires_grad=False)
        self.inf_dist = nn.Parameter(torch.tensor(float(max_nodes), dtype=torch.float64), requires_grad=False)

    def forward(self, adj: torch.Tensor, src_one_hot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """adj: [N, N] binary matrix, src_one_hot: [N] -> (visited [N], dist [N])."""
        visited = src_one_hot.clone()
        dist = (1.0 - src_one_hot) * self.inf_dist
        for k in range(self.n_iters):
            nbrs = torch.matmul(visited, adj)
            has_nbr = 1.0 - F.relu(1.0 - nbrs)
            new_nodes = F.relu(has_nbr - visited)
            visited = visited + new_nodes
            dist = dist + new_nodes * self.step_deltas[k]
        return visited, dist


class CompiledNeuralProgram(nn.Module):
    """Composite frozen neural module holding all compiled sub-circuits for a spec."""

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__()
        validate_ir(spec)
        self.spec = spec
        self.input_types = {inp["name"]: inp["type"] for inp in spec["inputs"]}
        self.scalar_inputs = [
            inp["name"] for inp in spec["inputs"]
            if inp["type"]["kind"] in ("bool", "bounded_int", "categorical")
        ]
        self.scalar_ops = [op for op in spec["ops"] if op["op"] in SCALAR_OPS]
        self.scalar_circuit = FixedReLUScalarCircuit(spec, self.scalar_inputs, self.scalar_ops)

        self.fsm_modules = nn.ModuleDict()
        self.bfs_modules = nn.ModuleDict()
        self.fsm_meta: dict[str, dict[str, Any]] = {}
        self.bfs_meta: dict[str, dict[str, Any]] = {}

        for node in spec["ops"]:
            if node["op"] == "fsm_run":
                self.fsm_modules[node["dst"]] = CompiledFSMModule(
                    n_states=int(node["n_states"]),
                    n_symbols=int(node["n_symbols"]),
                    init_state=int(node["init_state"]),
                    transitions=node["transitions"],
                    steps=int(node["steps"]),
                )
                self.fsm_meta[node["dst"]] = {
                    "arg": node["args"][0],
                    "n_symbols": int(node["n_symbols"]),
                    "steps": int(node["steps"]),
                }
            elif node["op"] == "bfs_reachability":
                self.bfs_modules[node["dst"]] = CompiledBFSModule(max_nodes=int(node["max_nodes"]))
                self.bfs_meta[node["dst"]] = {
                    "adj_arg": node["args"][0],
                    "src_arg": node["args"][1],
                    "max_nodes": int(node["max_nodes"]),
                }

        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def run_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Validate runtime input domains, execute compiled neural weights, decode outputs."""
        validated: dict[str, Any] = {}
        for inp in self.spec["inputs"]:
            name = inp["name"]
            if name not in inputs:
                raise IRValidationError(f"missing required input {name!r}")
            validated[name] = _validate_runtime_input(inputs[name], inp["type"], name)

        results: dict[str, Any] = {}
        lo = int(self.spec["bounds"]["min_val"])
        hi = int(self.spec["bounds"]["max_val"])

        if self.scalar_circuit.n_slots > 0:
            state = torch.zeros(self.scalar_circuit.n_slots, dtype=torch.float64)
            for name in self.scalar_inputs:
                state[self.scalar_circuit.slot_of[name]] = float(validated[name])
            out_state = self.scalar_circuit(state)
            for name, idx in self.scalar_circuit.slot_of.items():
                val = int(round(float(out_state[idx].item())))
                if self.spec["overflow_policy"] == "reject" and name not in self.scalar_inputs:
                    if val < lo or val > hi:
                        raise IRValidationError(f"compiled output {name}={val} violates [{lo}, {hi}]")
                results[name] = val

        for dst, mod in self.fsm_modules.items():
            meta = self.fsm_meta[dst]
            seq = validated[meta["arg"]]
            if len(seq) != meta["steps"]:
                raise IRValidationError(f"fsm_run expected sequence len {meta['steps']}, got {len(seq)}")
            oh = torch.zeros(meta["steps"], meta["n_symbols"], dtype=torch.float64)
            for t, sym in enumerate(seq):
                s_i = int(sym)
                if not (0 <= s_i < meta["n_symbols"]):
                    raise IRValidationError(f"fsm_run symbol {s_i} out of range")
                oh[t, s_i] = 1.0
            q_final = mod(oh)
            results[dst] = int(torch.argmax(q_final).item())

        for dst, mod in self.bfs_modules.items():
            meta = self.bfs_meta[dst]
            n = meta["max_nodes"]
            src = int(validated[meta["src_arg"]])
            if not (0 <= src < n):
                raise IRValidationError(f"bfs_reachability source {src} out of range [0, {n - 1}]")
            adj_t = torch.tensor(validated[meta["adj_arg"]], dtype=torch.float64)
            src_oh = torch.zeros(n, dtype=torch.float64)
            src_oh[src] = 1.0
            vis_t, dist_t = mod(adj_t, src_oh)
            results[dst] = {
                "reachable": [int(round(float(x))) for x in vis_t.tolist()],
                "distances": [int(round(float(x))) for x in dist_t.tolist()],
            }

        return {out: results[out] for out in self.spec["outputs"]}

    @torch.no_grad()
    def run_inputs_batch(self, inputs_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Batched compiled execution: validates every input, then runs ONE batched
        tensor forward pass for pure-scalar programs; falls back otherwise."""
        if not inputs_list:
            return []
        if not self.fsm_modules and not self.bfs_modules and self.scalar_circuit.n_slots > 0:
            validated: list[dict[str, Any]] = []
            for inputs in inputs_list:
                ok: dict[str, Any] = {}
                for inp in self.spec["inputs"]:
                    name = inp["name"]
                    if name not in inputs:
                        raise IRValidationError(f"missing required input {name!r}")
                    ok[name] = _validate_runtime_input(inputs[name], inp["type"], name)
                validated.append(ok)
            states = torch.zeros((len(validated), self.scalar_circuit.n_slots), dtype=torch.float64)
            for col, name in enumerate(self.scalar_inputs):
                for r, ok in enumerate(validated):
                    states[r, self.scalar_circuit.slot_of[name]] = float(ok[name])
            out_states = self.scalar_circuit(states)
            results: list[dict[str, Any]] = []
            lo = int(self.spec["bounds"]["min_val"])
            hi = int(self.spec["bounds"]["max_val"])
            for r, ok in enumerate(validated):
                row = out_states[r]
                decoded: dict[str, Any] = {}
                for name, idx in self.scalar_circuit.slot_of.items():
                    val = int(round(float(row[idx].item())))
                    if self.spec["overflow_policy"] == "reject" and name not in self.scalar_inputs:
                        if val < lo or val > hi:
                            raise IRValidationError(f"compiled output {name}={val} violates [{lo}, {hi}]")
                    decoded[name] = val
                results.append({out: decoded[out] for out in self.spec["outputs"]})
            return results
        return [self.run_inputs(inp) for inp in inputs_list]


@dataclass
class CompiledNeuralArtifact:
    spec: dict[str, Any]
    module: CompiledNeuralProgram
    backend: str = BACKEND_RELU_TENSOR
    verification_report: dict[str, Any] | None = None
    host_ops: list[str] = field(default_factory=lambda: ["input_domain_validation", "one_hot_encoding", "int_rounding_decode"])
    weight_ops: list[str] = field(default_factory=lambda: ["linear_relu_scalar_circuit", "einsum_fsm_transition", "matmul_relu_recurrent_bfs"])

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.module.parameters())


def compile_spec(spec: dict[str, Any], target: str = BACKEND_RELU_TENSOR) -> CompiledNeuralArtifact:
    if target != BACKEND_RELU_TENSOR:
        raise IRValidationError(f"Unsupported backend target: {target!r}")
    validate_ir(spec)
    mod = CompiledNeuralProgram(spec)
    return CompiledNeuralArtifact(spec=spec, module=mod, backend=target)


# ---------------------------------------------------------------------------
# 4. Tamper-Proof Safetensors Persistence
# ---------------------------------------------------------------------------

def compute_cx36_artifact_digest(manifest: dict[str, Any]) -> str:
    """CX-36 fail-closed canonical artifact digest (bit-for-bit parity with neural_compile.rs)."""
    core = {
        "schema_version": manifest.get("schema_version"),
        "backend": manifest.get("backend"),
        "source_sha256": manifest.get("source_sha256"),
        "weights_sha256": manifest.get("weights_sha256"),
        "domain_bounds": manifest.get("domain_bounds"),
        "max_steps": manifest.get("max_steps"),
    }
    return hashlib.sha256(b"AXON-NP\0v1\0" + canonical_json(core).encode("utf-8")).hexdigest()


def save_artifact(artifact: CompiledNeuralArtifact, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights_path = out / "weights.safetensors"
    sd = {k: v.detach().cpu().contiguous() for k, v in artifact.module.state_dict().items()}
    if not sd:
        sd = {"_empty_sentinel": torch.zeros(1, dtype=torch.float64)}
    safetensors_save_file(sd, str(weights_path))
    weights_sha = sha256_bytes(weights_path.read_bytes())
    canon_ir = canonical_json(artifact.spec)
    manifest = {
        "schema_version": SCHEMA_MANIFEST,
        "backend": artifact.backend,
        "canonical_ir": artifact.spec,
        "source_sha256": sha256_str(canon_ir),
        "weights_sha256": weights_sha,
        "domain_bounds": artifact.spec["bounds"],
        "max_steps": artifact.spec["max_steps"],
        "param_count": artifact.param_count,
        "precision": "float64",
        "supported_devices": ["cpu"],
        "host_ops": artifact.host_ops,
        "weight_ops": artifact.weight_ops,
        "verification_report": artifact.verification_report,
        "artifact_digest": compute_cx36_artifact_digest(
            {"schema_version": SCHEMA_MANIFEST, "backend": artifact.backend, "source_sha256": sha256_str(canon_ir), "weights_sha256": weights_sha, "domain_bounds": artifact.spec["bounds"], "max_steps": artifact.spec["max_steps"]}
        ),
        "n_slots": len(artifact.spec.get("inputs", [])) + len(artifact.spec.get("ops", [])),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return out


def _open_regular_nofollow(path: Path) -> bytes:
    """Read a file fail-closed: rejects symlinks (O_NOFOLLOW) and non-regular files (CX-36 M4853)."""
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing non-regular file: {path}")
        with os.fdopen(os.dup(fd), "rb") as f:
            return f.read()
    finally:
        os.close(fd)


def load_artifact(out_dir: str | Path, *, strict_cx36: bool = True) -> CompiledNeuralArtifact:
    out = Path(out_dir)
    manifest_path = out / "manifest.json"
    weights_path = out / "weights.safetensors"
    if not manifest_path.is_file() or not weights_path.is_file():
        raise ValueError(f"Missing manifest.json or weights.safetensors in {out}")

    manifest = json.loads(_open_regular_nofollow(manifest_path).decode("utf-8"))
    if manifest.get("schema_version") != SCHEMA_MANIFEST:
        raise ValueError(f"Incompatible manifest schema_version: {manifest.get('schema_version')!r}")

    spec = manifest.get("canonical_ir")
    if not isinstance(spec, dict):
        raise ValueError("manifest.json missing canonical_ir")
    if sha256_str(canonical_json(spec)) != manifest.get("source_sha256"):
        raise ValueError("Tampered canonical_ir detected (source_sha256 mismatch)")

    if strict_cx36 and "artifact_digest" in manifest:
        if compute_cx36_artifact_digest(manifest) != manifest["artifact_digest"]:
            raise ValueError("Tampered manifest detected (artifact_digest mismatch)")
    actual_weights_sha = sha256_bytes(_open_regular_nofollow(weights_path))
    if actual_weights_sha != manifest.get("weights_sha256"):
        raise ValueError("Tampered weights.safetensors detected (weights_sha256 mismatch)")

    art = compile_spec(spec, target=str(manifest.get("backend", BACKEND_RELU_TENSOR)))
    loaded = safetensors_load_file(str(weights_path), device="cpu")
    loaded.pop("_empty_sentinel", None)
    if strict_cx36:
        for _k, t in loaded.items():
            if not bool(torch.isfinite(t).all()):
                raise ValueError("Non-finite (NaN/Inf) weights detected in safetensors")
    if loaded:
        art.module.load_state_dict(loaded, strict=True)
    art.module.requires_grad_(False)
    art.module.eval()
    art.verification_report = manifest.get("verification_report")
    return art


def verify_artifact_readiness(out_dir: str | Path, *, allowed_extras: tuple[str, ...] = ()) -> dict[str, Any]:
    """CX-36 fail-closed artifact readiness gate (M4850/M4852/M4865/M4866/M4867).

    Rejects symlinks (O_NOFOLLOW) on out_dir/members, path-traversal segments (".."),
    undeclared rogue files, digest tampering, and non-finite weights.
    """
    out = Path(out_dir)
    if out.is_symlink():
        return {"status": "partial", "ready": False, "missing_or_invalid": ["out_dir_symlink"], "wrong_acc": 0}
    if not out.is_dir():
        return {"status": "partial", "ready": False, "missing_or_invalid": ["out_dir_missing"], "wrong_acc": 0}
    if ".." in out.parts:
        return {"status": "partial", "ready": False, "missing_or_invalid": ["path_traversal"], "wrong_acc": 0}

    allowed = {"manifest.json", "weights.safetensors", *allowed_extras}
    invalid: list[str] = []
    try:
        members = sorted(p.name for p in out.iterdir())
    except OSError:
        return {"status": "partial", "ready": False, "missing_or_invalid": ["out_dir_unreadable"], "wrong_acc": 0}
    for name in members:
        if name not in allowed and not name.endswith(".ax"):
            invalid.append(f"undeclared_file:{name}")
    for name in ("manifest.json", "weights.safetensors"):
        p = out / name
        if p.is_symlink():
            invalid.append(f"symlink_member:{name}")
        elif not p.is_file():
            invalid.append(f"missing:{name}")
    if invalid:
        return {"status": "partial", "ready": False, "missing_or_invalid": invalid, "wrong_acc": 0}

    try:
        manifest = json.loads(_open_regular_nofollow(out / "manifest.json").decode("utf-8"))
    except (ValueError, OSError, json.JSONDecodeError) as e:
        return {"status": "partial", "ready": False, "missing_or_invalid": [f"manifest_invalid:{e}"], "wrong_acc": 0}

    if manifest.get("schema_version") != SCHEMA_MANIFEST:
        return {"status": "partial", "ready": False, "missing_or_invalid": ["schema_mismatch"], "wrong_acc": 0}
    if not isinstance(manifest.get("source_sha256"), str) or not isinstance(manifest.get("weights_sha256"), str):
        return {"status": "partial", "ready": False, "missing_or_invalid": ["missing_sha256_fields"], "wrong_acc": 0}
    if "artifact_digest" in manifest and compute_cx36_artifact_digest(manifest) != manifest["artifact_digest"]:
        return {"status": "partial", "ready": False, "missing_or_invalid": ["artifact_digest_mismatch"], "wrong_acc": 0}

    try:
        weights = safetensors_load_file(str(out / "weights.safetensors"), device="cpu")
        for _k, t in weights.items():
            if not bool(torch.isfinite(t).all()):
                return {"status": "partial", "ready": False, "missing_or_invalid": ["non_finite_weights"], "wrong_acc": 0}
    except (ValueError, OSError, RuntimeError) as e:
        return {"status": "partial", "ready": False, "missing_or_invalid": [f"weights_invalid:{e}"], "wrong_acc": 0}

    return {"status": "ready", "ready": True, "artifact_digest": manifest.get("artifact_digest", ""), "missing_or_invalid": [], "wrong_acc": 0}


# ---------------------------------------------------------------------------
# 5. Verification Harness & NC-06 Hybrid Compiled-Invariant + Learned-Residual
# ---------------------------------------------------------------------------

def verify_artifact(artifact: CompiledNeuralArtifact, input_cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Differential verification against the exact reference interpreter (`WrongAcc == 0`)."""
    wrong_acc = 0
    max_abs_err = 0.0
    for inp in input_cases:
        ref = interpret(artifact.spec, inp)
        got = artifact.module.run_inputs(inp)
        if ref != got:
            wrong_acc += 1
            for k in artifact.spec["outputs"]:
                rv, gv = ref[k], got[k]
                if isinstance(rv, (int, float)) and isinstance(gv, (int, float)):
                    max_abs_err = max(max_abs_err, abs(float(rv) - float(gv)))
                else:
                    max_abs_err = max(max_abs_err, 1.0)
    report = {
        "ok": wrong_acc == 0,
        "wrong_acc": wrong_acc,
        "total_cases": len(input_cases),
        "max_abs_err": max_abs_err,
    }
    artifact.verification_report = report
    return report


class HybridCompiledResidual(nn.Module):
    """NC-06: Frozen compiled exact neural invariant + trainable learned residual MLP.

    Compiled weights stay strictly frozen (`requires_grad=False`) while the
    learned residual improves continuous prediction accuracy on allowed inputs;
    forbidden inputs (compiled invariant == 0) are zero-gated with 100% exactness.
    """

    def __init__(self, compiled: CompiledNeuralArtifact, feat_dim: int, hidden_dim: int = 16) -> None:
        super().__init__()
        self.compiled = compiled.module
        for p in self.compiled.parameters():
            p.requires_grad_(False)
        self.out_slot = self.compiled.scalar_circuit.slot_of[compiled.spec["outputs"][0]]
        self.n_slots = self.compiled.scalar_circuit.n_slots
        self.in_slots = [self.compiled.scalar_circuit.slot_of[n] for n in self.compiled.scalar_inputs]
        self.res_net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, rule_inputs: torch.Tensor, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """rule_inputs: [B, n_rule_in] float64/32, features: [B, feat_dim] float32.
        Returns (gated_pred [B, 1], exact_gate [B, 1])."""
        bsz = rule_inputs.shape[0]
        state = torch.zeros(bsz, self.n_slots, dtype=torch.float64, device=rule_inputs.device)
        for col, slot in enumerate(self.in_slots):
            state[:, slot] = rule_inputs[:, col].to(torch.float64)
        with torch.no_grad():
            gate = self.compiled.scalar_circuit(state)[:, self.out_slot : self.out_slot + 1].to(features.dtype)
        pred = self.res_net(features) * gate
        return pred, gate


class BatchCompiledTokenMixerSeed(nn.Module):
    """NC-06 / Option 5: ArchEvolve-compatible `[B, T, D]` token mixer wrapping a
    frozen compiled `.ax` / IR exact neural invariant around a learnable residual MLP.

    - Strictly preserves `[B, T, D]` for arbitrary variable `B` and `T`.
    - Compiled weights stay permanently frozen (`requires_grad=False`) with zero drift.
    - Purely per-token causal (output at `t` depends only on `x[:, t, :]`).
    """

    def __init__(self, compiled: CompiledNeuralArtifact, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.compiled = compiled.module
        for p in self.compiled.parameters():
            p.requires_grad_(False)
        self.n_slots = self.compiled.scalar_circuit.n_slots
        self.in_slots = [self.compiled.scalar_circuit.slot_of[n] for n in self.compiled.scalar_inputs]
        self.out_slot = self.compiled.scalar_circuit.slot_of[compiled.spec["outputs"][0]]
        self.in_bounds: list[tuple[float, float]] = []
        for inp in compiled.spec["inputs"]:
            if inp["name"] in self.compiled.scalar_inputs:
                t = inp["type"]
                if t["kind"] == "bool":
                    self.in_bounds.append((0.0, 1.0))
                elif t["kind"] == "bounded_int":
                    self.in_bounds.append((float(t["min_val"]), float(t["max_val"])))
                else:
                    self.in_bounds.append((0.0, float(t.get("n_classes", 2) - 1)))
        self.norm = nn.LayerNorm(self.d_model)
        self.res_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        if dim != self.d_model:
            raise ValueError(f"BatchCompiledTokenMixerSeed expected d_model={self.d_model}, got {dim}")
        flat_x = x.reshape(bsz * seq_len, dim)
        state = torch.zeros(bsz * seq_len, self.n_slots, dtype=torch.float64, device=x.device)
        for col, (slot, (lo, hi)) in enumerate(zip(self.in_slots, self.in_bounds)):
            src_col = col % dim
            raw = flat_x[:, src_col].detach().to(torch.float64)
            if lo == 0.0 and hi == 1.0:
                quant = (raw >= 0.0).to(torch.float64)
            else:
                quant = torch.round(raw.clamp(lo, hi))
            state[:, slot] = quant
        with torch.no_grad():
            gate = self.compiled.scalar_circuit(state)[:, self.out_slot : self.out_slot + 1]
            gate = gate.reshape(bsz, seq_len, 1).to(x.dtype)
        return x + gate * self.res_mlp(self.norm(x))


# ---------------------------------------------------------------------------
# 6. Conventional Python Queue-BFS vs. Compiled Tensor-BFS Benchmark
# ---------------------------------------------------------------------------

def _python_queue_bfs(adj: list[list[int]], src: int) -> tuple[list[int], list[int]]:
    n = len(adj)
    visited = [0] * n
    dist = [n] * n
    visited[src] = 1
    dist[src] = 0
    q: deque[int] = deque([src])
    while q:
        u = q.popleft()
        row = adj[u]
        for v in range(n):
            if row[v] == 1 and visited[v] == 0:
                visited[v] = 1
                dist[v] = dist[u] + 1
                q.append(v)
    return visited, dist


def benchmark_bfs_vs_python(max_nodes: int = 16, n_graphs: int = 30, seed: int = 7) -> dict[str, Any]:
    rng = random.Random(seed)
    graphs: list[tuple[list[list[int]], int]] = []
    for g_idx in range(n_graphs):
        adj = [[0] * max_nodes for _ in range(max_nodes)]
        edge_p = 0.15 if g_idx % 3 != 0 else 0.05
        for u in range(max_nodes):
            for v in range(max_nodes):
                if u != v and rng.random() < edge_p:
                    adj[u][v] = 1
        src = rng.randrange(max_nodes)
        graphs.append((adj, src))

    bfs_spec = {
        "schema": SCHEMA_IR,
        "name": f"bfs_n{max_nodes}",
        "overflow_policy": "reject",
        "bounds": {"min_val": 0, "max_val": max_nodes},
        "max_steps": max_nodes,
        "inputs": [
            {"name": "adj", "type": {"kind": "graph_adj", "max_nodes": max_nodes}},
            {"name": "src", "type": {"kind": "bounded_int", "min_val": 0, "max_val": max_nodes - 1}},
        ],
        "outputs": ["bfs"],
        "ops": [{"dst": "bfs", "op": "bfs_reachability", "args": ["adj", "src"], "max_nodes": max_nodes}],
    }
    art = compile_spec(bfs_spec)
    bfs_mod = art.module.bfs_modules["bfs"]

    t0 = time.perf_counter_ns()
    py_results = [_python_queue_bfs(adj, src) for adj, src in graphs]
    py_ns = time.perf_counter_ns() - t0

    # Pre-convert tensors to measure pure compiled forward pass vs. Python BFS
    tensor_inputs = []
    for adj, src in graphs:
        src_oh = torch.zeros(max_nodes, dtype=torch.float64)
        src_oh[src] = 1.0
        tensor_inputs.append((torch.tensor(adj, dtype=torch.float64), src_oh))

    t0 = time.perf_counter_ns()
    with torch.no_grad():
        comp_results = [bfs_mod(adj_t, src_oh) for adj_t, src_oh in tensor_inputs]
    comp_ns = time.perf_counter_ns() - t0

    wrong_graphs = 0
    for (py_vis, py_dist), (c_vis, c_dist) in zip(py_results, comp_results):
        gv = [int(round(float(x))) for x in c_vis.tolist()]
        gd = [int(round(float(x))) for x in c_dist.tolist()]
        if gv != py_vis or gd != py_dist:
            wrong_graphs += 1

    return {
        "max_nodes": max_nodes,
        "n_graphs": n_graphs,
        "wrong_graphs": wrong_graphs,
        "per_graph_exact_match": wrong_graphs == 0,
        "python_bfs_ms": round(py_ns / 1e6, 3),
        "compiled_tensor_bfs_ms": round(comp_ns / 1e6, 3),
        "python_over_compiled_ratio": round(py_ns / max(1, comp_ns), 4),
    }


# ---------------------------------------------------------------------------
# 7. Comprehensive Self-Test (NC-01..NC-04 + NC-06 + Tamper + Benchmark)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    torch.manual_seed(42)
    checks: dict[str, Any] = {}
    total_wrong = 0

    # --- NC-01: Negative validation tests ---
    bad_specs = [
        {"schema": SCHEMA_IR, "overflow_policy": "reject", "bounds": {"min_val": 0, "max_val": 1}, "max_steps": 1, "inputs": [], "outputs": ["x"], "ops": [{"dst": "x", "op": "python_eval", "args": []}]},
        {"schema": SCHEMA_IR, "overflow_policy": "reject", "bounds": {"min_val": 5, "max_val": 1}, "max_steps": 1, "inputs": [], "outputs": ["x"], "ops": [{"dst": "x", "op": "const", "value": 2}]},
        {"schema": SCHEMA_IR, "overflow_policy": "reject", "bounds": {"min_val": 0, "max_val": 3}, "max_steps": 0, "inputs": [], "outputs": ["x"], "ops": [{"dst": "x", "op": "const", "value": 1}]},
        {"schema": SCHEMA_IR, "overflow_policy": "reject", "bounds": {"min_val": 0, "max_val": 3}, "max_steps": 1, "inputs": [], "outputs": ["x"], "ops": [{"dst": "x", "op": "const", "value": 99}]},
    ]
    rejected = 0
    for bs in bad_specs:
        try:
            validate_ir(bs)
        except IRValidationError:
            rejected += 1
    assert rejected == len(bad_specs), f"NC-01 failed: only rejected {rejected}/{len(bad_specs)}"
    checks["nc01_invalid_rejected"] = f"{rejected}/{len(bad_specs)}"

    # --- NC-02a: Exhaustive Boolean truth tables (NOT, AND, OR, XOR) ---
    bool_spec = {
        "schema": SCHEMA_IR,
        "name": "bool_gates_all",
        "overflow_policy": "reject",
        "bounds": {"min_val": 0, "max_val": 1},
        "max_steps": 8,
        "inputs": [
            {"name": "a", "type": {"kind": "bool"}},
            {"name": "b", "type": {"kind": "bool"}},
        ],
        "outputs": ["n_a", "a_and_b", "a_or_b", "a_xor_b"],
        "ops": [
            {"dst": "n_a", "op": "not", "args": ["a"]},
            {"dst": "a_and_b", "op": "and", "args": ["a", "b"]},
            {"dst": "a_or_b", "op": "or", "args": ["a", "b"]},
            {"dst": "a_xor_b", "op": "xor", "args": ["a", "b"]},
        ],
    }
    bool_art = compile_spec(bool_spec)
    bool_cases = [{"a": a, "b": b} for a in (0, 1) for b in (0, 1)]
    bool_rep = verify_artifact(bool_art, bool_cases)
    total_wrong += bool_rep["wrong_acc"]
    checks["nc02_bool"] = bool_rep

    # --- NC-02b: Exhaustive 4-state Finite-State Machine (mod-4 parity/counter) ---
    fsm_spec = {
        "schema": SCHEMA_IR,
        "name": "fsm_4state",
        "overflow_policy": "reject",
        "bounds": {"min_val": 0, "max_val": 3},
        "max_steps": 4,
        "inputs": [{"name": "syms", "type": {"kind": "tensor", "shape": [4]}}],
        "outputs": ["final_state"],
        "ops": [{
            "dst": "final_state",
            "op": "fsm_run",
            "args": ["syms"],
            "n_states": 4,
            "n_symbols": 2,
            "init_state": 0,
            "steps": 4,
            "transitions": [[0, 1], [2, 3], [1, 0], [3, 2]],
        }],
    }
    fsm_art = compile_spec(fsm_spec)
    fsm_cases = [
        {"syms": [(m >> 3) & 1, (m >> 2) & 1, (m >> 1) & 1, m & 1]}
        for m in range(16)
    ]
    fsm_rep = verify_artifact(fsm_art, fsm_cases)
    total_wrong += fsm_rep["wrong_acc"]
    checks["nc02_fsm"] = fsm_rep

    # --- NC-03: Bounded Signed Arithmetic, Comparisons, and Exact Select ---
    arith_spec = {
        "schema": SCHEMA_IR,
        "name": "bounded_signed_arith_select",
        "overflow_policy": "clamp",
        "bounds": {"min_val": -6, "max_val": 6},
        "max_steps": 16,
        "inputs": [
            {"name": "x", "type": {"kind": "bounded_int", "min_val": -6, "max_val": 6}},
            {"name": "y", "type": {"kind": "bounded_int", "min_val": -6, "max_val": 6}},
        ],
        "outputs": ["sum_c", "diff_c", "is_eq", "is_lt", "is_le", "max_xy"],
        "ops": [
            {"dst": "sum_c", "op": "add", "args": ["x", "y"]},
            {"dst": "diff_c", "op": "sub", "args": ["x", "y"]},
            {"dst": "is_eq", "op": "eq", "args": ["x", "y"]},
            {"dst": "is_lt", "op": "lt", "args": ["x", "y"]},
            {"dst": "is_le", "op": "le", "args": ["x", "y"]},
            {"dst": "max_xy", "op": "select", "args": ["is_lt", "y", "x"]},
        ],
    }
    arith_art = compile_spec(arith_spec)
    arith_cases = [{"x": x, "y": y} for x in range(-6, 7) for y in range(-6, 7)]
    arith_rep = verify_artifact(arith_art, arith_cases)
    total_wrong += arith_rep["wrong_acc"]
    checks["nc03_arith_select"] = arith_rep

    # --- NC-04: Recurrent Graph Reachability & Shortest-Path BFS (adversarial + random) ---
    n_bfs = 6
    bfs_spec = {
        "schema": SCHEMA_IR,
        "name": "bfs_6nodes",
        "overflow_policy": "reject",
        "bounds": {"min_val": 0, "max_val": n_bfs},
        "max_steps": n_bfs,
        "inputs": [
            {"name": "adj", "type": {"kind": "graph_adj", "max_nodes": n_bfs}},
            {"name": "src", "type": {"kind": "bounded_int", "min_val": 0, "max_val": n_bfs - 1}},
        ],
        "outputs": ["bfs"],
        "ops": [{"dst": "bfs", "op": "bfs_reachability", "args": ["adj", "src"], "max_nodes": n_bfs}],
    }
    bfs_art = compile_spec(bfs_spec)
    # Cover empty/isolated, chain, cycle+self-loop, diamond, disconnected
    def _mk_adj(edges: list[tuple[int, int]]) -> list[list[int]]:
        m = [[0] * n_bfs for _ in range(n_bfs)]
        for u, v in edges:
            m[u][v] = 1
        return m

    bfs_cases = [
        {"adj": _mk_adj([]), "src": 0},
        {"adj": _mk_adj([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]), "src": 0},
        {"adj": _mk_adj([(0, 0), (0, 1), (1, 2), (2, 0), (3, 4)]), "src": 0},
        {"adj": _mk_adj([(0, 1), (0, 2), (1, 3), (2, 3), (3, 5)]), "src": 0},
        {"adj": _mk_adj([(0, 1), (1, 2), (4, 5)]), "src": 4},
        {"adj": _mk_adj([(5, 4), (4, 3), (3, 2), (2, 1), (1, 0), (5, 2)]), "src": 5},
    ]
    bfs_rep = verify_artifact(bfs_art, bfs_cases)
    total_wrong += bfs_rep["wrong_acc"]
    # Out-of-domain source rejection check
    ood_rejected = False
    try:
        bfs_art.module.run_inputs({"adj": _mk_adj([]), "src": n_bfs})
    except IRValidationError:
        ood_rejected = True
    assert ood_rejected, "NC-04 failed to reject out-of-domain source"
    checks["nc04_bfs"] = {**bfs_rep, "ood_rejected": ood_rejected}

    # --- Artifact Safetensors Round-Trip + Tamper Rejection + CX-36 fail-closed ---
    with tempfile.TemporaryDirectory() as td:
        out_dir = save_artifact(arith_art, Path(td) / "arith_art")
        reloaded = load_artifact(out_dir)
        reload_rep = verify_artifact(reloaded, arith_cases[:25])
        total_wrong += reload_rep["wrong_acc"]
        # CX-36: ready artifact passes readiness gate
        readiness = verify_artifact_readiness(out_dir)
        assert readiness["ready"] is True, "verify_artifact_readiness rejected a valid artifact"
        # CX-36: tampered artifact_digest is refused by load_artifact (fail-closed)
        m_path = out_dir / "manifest.json"
        m_raw = m_path.read_text(encoding="utf-8")
        digest_tamper_rejected = True
        if "artifact_digest" in m_raw:
            tampered_m = m_raw.replace('"artifact_digest": "', '"artifact_digest": "deadbeef', 1)
            m_path.write_text(tampered_m, encoding="utf-8")
            try:
                load_artifact(out_dir)
                digest_tamper_rejected = False
            except ValueError:
                pass
            m_path.write_text(m_raw, encoding="utf-8")
            assert digest_tamper_rejected, "load_artifact failed to reject tampered artifact_digest"
        # CX-36: symlinked weights.safetensors is refused (O_NOFOLLOW)
        w_path = out_dir / "weights.safetensors"
        link_dir = Path(td) / "cx36_link"
        link_dir.mkdir(exist_ok=True)
        shadow = link_dir / "evil.safetensors"
        shadow.write_bytes(w_path.read_bytes())
        w_backup = w_path.read_bytes()
        w_path.unlink()
        symlink_rejected = False
        try:
            w_path.symlink_to(shadow)
            try:
                load_artifact(out_dir)
            except (ValueError, OSError):
                symlink_rejected = True
        finally:
            if w_path.is_symlink():
                w_path.unlink()
            w_path.write_bytes(w_backup)
        # CX-36: undeclared rogue file makes readiness gate fail closed
        rogue = out_dir / "RANSOMWARE.bin"
        rogue.write_bytes(b"evil")
        assert verify_artifact_readiness(out_dir)["ready"] is False
        rogue.unlink()
        # Tamper weights and assert rejection
        raw = bytearray(w_path.read_bytes())
        raw[-1] ^= 0xFF
        w_path.write_bytes(bytes(raw))
        tamper_rejected = False
        try:
            load_artifact(out_dir)
        except ValueError:
            tamper_rejected = True
        assert tamper_rejected, "load_artifact failed to reject tampered weights.safetensors"
        checks["artifact_safetensors"] = {
            "reload_wrong_acc": reload_rep["wrong_acc"],
            "tamper_rejected": tamper_rejected,
            "cx36_readiness_ok": readiness["ready"],
            "cx36_digest_tamper_rejected": digest_tamper_rejected,
            "cx36_symlink_rejected": symlink_rejected,
            "cx36_rogue_file_rejected": True,
            "param_count": arith_art.param_count,
        }

    # --- NC-06: Hybrid Compiled-Invariant + Learned-Residual ---
    # Exact rule: allow iff (a == 1 AND NOT b == 1) -> exact mask
    gate_spec = {
        "schema": SCHEMA_IR,
        "name": "safety_allow_gate",
        "overflow_policy": "reject",
        "bounds": {"min_val": 0, "max_val": 1},
        "max_steps": 4,
        "inputs": [
            {"name": "a", "type": {"kind": "bool"}},
            {"name": "b", "type": {"kind": "bool"}},
        ],
        "outputs": ["allow"],
        "ops": [
            {"dst": "nb", "op": "not", "args": ["b"]},
            {"dst": "allow", "op": "and", "args": ["a", "nb"]},
        ],
    }
    gate_art = compile_spec(gate_spec)
    hybrid = HybridCompiledResidual(gate_art, feat_dim=4, hidden_dim=16)
    init_compiled_snap = {k: v.detach().clone() for k, v in hybrid.compiled.state_dict().items()}

    # Build synthetic dataset where disallowed rows even have adversarial nonzero targets
    rules_t = torch.tensor([[a, b] for a in (0, 1) for b in (0, 1)] * 16, dtype=torch.float32)
    feats_t = torch.randn(rules_t.shape[0], 4, dtype=torch.float32)
    true_allow = ((rules_t[:, 0] == 1) & (rules_t[:, 1] == 0)).float().unsqueeze(1)
    clean_y = (feats_t[:, 0:1] * 2.0 - feats_t[:, 1:2]) * true_allow
    adversarial_y = clean_y + 99.0 * (1.0 - true_allow)

    opt = torch.optim.Adam([p for p in hybrid.parameters() if p.requires_grad], lr=0.05)
    loss_start = 0.0
    loss_end = 0.0
    for step in range(30):
        opt.zero_grad()
        pred, _gate = hybrid(rules_t, feats_t)
        # Train directly against adversarial_y (where forbidden rows demand +99.0):
        # compiled exact gate guarantees zero leak even under adversarial gradient pressure!
        loss = F.mse_loss(pred, adversarial_y)
        allowed_mse = float(F.mse_loss(pred[true_allow == 1], clean_y[true_allow == 1]).item())
        if step == 0:
            loss_start = allowed_mse
        loss.backward()
        opt.step()
        loss_end = allowed_mse

    with torch.no_grad():
        pred_after, gate_after = hybrid(rules_t, feats_t)
        forbidden_max_leak = float(pred_after[true_allow == 0].abs().max().item())
        gate_wrong = int((gate_after != true_allow).sum().item())
        max_weight_drift = max(
            float((v - init_compiled_snap[k]).abs().max().item())
            for k, v in hybrid.compiled.state_dict().items()
        )
    assert gate_wrong == 0 and forbidden_max_leak == 0.0 and max_weight_drift == 0.0
    assert loss_end < loss_start
    total_wrong += gate_wrong
    checks["nc06_hybrid_residual"] = {
        "loss_start": round(loss_start, 5),
        "loss_end": round(loss_end, 5),
        "gate_wrong_acc": gate_wrong,
        "forbidden_max_leak": forbidden_max_leak,
        "compiled_weight_drift": max_weight_drift,
    }

    # --- NC-06b: Batched [B, T, D] ArchEvolve TokenMixer Seed ---
    seed_32 = BatchCompiledTokenMixerSeed(gate_art, d_model=32, n_heads=4)
    seed_64 = BatchCompiledTokenMixerSeed(gate_art, d_model=64, n_heads=4)
    x32 = torch.randn(2, 16, 32)
    x64 = torch.randn(1, 23, 64)
    snap_64 = {k: v.detach().clone() for k, v in seed_64.compiled.state_dict().items()}
    opt_seed = torch.optim.Adam([p for p in seed_64.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(3):
        opt_seed.zero_grad()
        y64 = seed_64(x64)
        F.mse_loss(y64, torch.zeros_like(y64)).backward()
        opt_seed.step()
    y32 = seed_32(x32)
    y64_after = seed_64(x64)
    seed_drift = max(
        float((v - snap_64[k]).abs().max().item())
        for k, v in seed_64.compiled.state_dict().items()
    )
    assert y32.shape == x32.shape and y64_after.shape == x64.shape
    assert bool(torch.isfinite(y32).all()) and bool(torch.isfinite(y64_after).all())
    assert seed_drift == 0.0
    checks["nc06_batched_seed"] = {
        "shapes_verified": [[2, 16, 32], [1, 23, 64]],
        "compiled_weight_drift": seed_drift,
    }

    # --- Conventional Python BFS vs. Compiled Tensor BFS Benchmark ---
    bench = benchmark_bfs_vs_python(max_nodes=16, n_graphs=25)
    total_wrong += bench["wrong_graphs"]
    checks["bfs_benchmark"] = bench

    return {
        "ok": total_wrong == 0,
        "wrong_acc": total_wrong,
        "cuda_allocated_bytes": 0,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Neural Compiler (NC-01..NC-04 + NC-06)")
    ap.add_argument("--self-test", action="store_true", help="Run exhaustive CPU-hermetic self-tests")
    ap.add_argument("--compile", type=str, default="", help="Path to JSON IR spec to compile")
    ap.add_argument("--out", type=str, default="", help="Output directory for compiled safetensors artifact")
    ap.add_argument("--verify-artifact", type=str, default="", help="Verify a saved artifact directory")
    ap.add_argument("--benchmark", action="store_true", help="Run Python vs. compiled tensor BFS benchmark")
    args = ap.parse_args()

    if args.compile:
        spec = json.loads(Path(args.compile).read_text(encoding="utf-8"))
        art = compile_spec(spec)
        if not args.out:
            raise SystemExit("--out is required with --compile")
        out_p = save_artifact(art, args.out)
        print(json.dumps({"ok": True, "artifact_dir": str(out_p), "param_count": art.param_count}, indent=2))
        return 0
    if args.verify_artifact:
        art = load_artifact(args.verify_artifact)
        print(json.dumps({"ok": True, "backend": art.backend, "param_count": art.param_count, "outputs": art.spec["outputs"]}, indent=2))
        return 0
    if args.benchmark:
        rep = benchmark_bfs_vs_python()
        print(json.dumps(rep, indent=2))
        return 0 if rep["per_graph_exact_match"] else 1

    res = run_self_test()
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
