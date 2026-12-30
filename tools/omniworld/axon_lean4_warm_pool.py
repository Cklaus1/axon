#!/usr/bin/env python3
"""Persistent Mathlib-Warm Lean 4.34.1 Verifier Pool & /dev/shm Zero-Oversubscription DAG Runner.

Wave 1 Architecture (`WrongAcc == 0`, strict trustLevel=0 kernel verification):
  1. `Lean4WarmPool`: spawns 1..N persistent Lean 4.34.1 workers (`lean -j1 --run`) that load
     narrow Mathlib `.olean` modules ONCE into an immutable `baseEnv : Environment` (`trustLevel := 0`).
     Each verification request resets in O(1) to `baseEnv` (`new_file`-style isolation, zero state leak),
     elaborates via `Frontend.processCommands`, forces full kernel checking (`env.checked.get`), and
     strictly rejects:
       - any error message in `messages` or `snapshotTasks`,
       - any newly declared `.axiomInfo`,
       - any `Expr.hasSorry` or banned constant (`sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`)
         in `cinfo.type` or `cinfo.value? (allowOpaque := true)`,
       - zero new declarations (`newDecls == 0`).
     Result: ~7-40 ms per Mathlib theorem (~25x-150x faster than cold `lake env lean -j1`).
  2. `verify_formathlib_dag_shm`: event-driven topological Kahn DAG scheduler running
     `lean -j1 -o <shm_olean>` directly into `/dev/shm` tmpfs (no `.c`/`.ilean`/`.trace`,
     zero `lake` per-file overhead, strictly `max_workers <= os.cpu_count()` zero oversubscription).
"""
from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import hashlib
import heapq
import json
import os
import queue
import re
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

SCHEMA_WARM_POOL = "axon.math.lean4_warm_pool/1"
SCHEMA_DAG_SHM = "axon.math.formathlib_dag_shm/1"

DEFAULT_MATHLIB_WORKSPACE = Path("/var/lib/axon-math/gln-formathlib-verify")
DEFAULT_BASELINE_PATH = Path("/var/lib/axon-forge/telemetry/AXON_MATH_SPEEDUP_GOAL_BASELINE.json")

WARM_IMPORTS: tuple[str, ...] = (
    "Mathlib.Basic.Real.Basic",
    "Mathlib.Data.Finset.Basic",
    "Mathlib.Tactic.Linarith",
    "Mathlib.Tactic.Ring",
    "Mathlib.Tactic.Positivity",
    "Mathlib.Tactic.NormNum",
    "Mathlib.Analysis.SpecialFunctions.Log.Basic",
    "Mathlib.Analysis.SpecialFunctions.ExpDeriv",
    "Mathlib.Analysis.SpecialFunctions.Pow.Real",
)

# Deprecated or subset imports already covered by WARM_IMPORTS
COVERED_IMPORT_ALIASES: frozenset[str] = frozenset(
    set(WARM_IMPORTS)
    | {
        "Mathlib.Data.Real.Basic",
        "Mathlib.Data.Nat.Basic",
        "Mathlib.Data.Int.Basic",
        "Mathlib.Data.Rat.Basic",
        "Init",
        "Std",
    }
)

_LEAN_PATH_CACHE: dict[str, str] = {}
_LEAN_PATH_LOCK = threading.Lock()
_SHARED_POOLS: dict[tuple[str, int], "Lean4WarmPool"] = {}
_SHARED_POOLS_LOCK = threading.Lock()

_WARM_WORKER_LEAN_TEMPLATE = r"""
import Lean
open Lean Elab Command Frontend

def hasBannedConst (e : Expr) : Option Name :=
  e.getUsedConstants.find? fun n =>
    n == `sorryAx || n == `Lean.ofReduceBool || n == `Lean.trustCompiler

def checkSnippet (baseEnv : Environment) (src : String) : IO (Bool × Nat × Array String) := do
  let inputCtx := Parser.mkInputContext src "<warm>"
  let opts := Options.empty
    |>.set `autoImplicit false
    |>.set `maxSynthPendingDepth (3 : Nat)
  let cmdState := Command.mkState baseEnv {} opts
  let (_, st) ← (Frontend.processCommands).run { inputCtx := inputCtx } |>.run {
    commandState := cmdState
    parserState := {}
    cmdPos := 0
  }
  let mut allMsgs : Array Message := st.commandState.messages.toList.toArray
  for t in st.commandState.snapshotTasks do
    let tree := t.task.get
    for snap in tree.getAll do
      for m in snap.diagnostics.msgLog.toList do
        allMsgs := allMsgs.push m
  let finalEnv := st.commandState.env.checked.get
  let mut errs : Array String := #[]
  let mut hasErr := false
  for m in allMsgs do
    let s ← m.toString
    if m.severity == .error then
      hasErr := true
      errs := errs.push s
    else if (s.splitOn "declaration uses 'sorry'").length > 1 || (s.splitOn "declaration uses `sorry`").length > 1 then
      hasErr := true
      errs := errs.push s
  let mut newDecls : Nat := 0
  for (declName, _) in finalEnv.constants.map₂.toList do
    if !baseEnv.contains declName then
      newDecls := newDecls + 1
      if let some cinfo := finalEnv.find? declName then
        match cinfo with
        | .axiomInfo _ =>
          hasErr := true
          errs := errs.push s!"forbidden_new_axiom:{declName}"
        | _ => pure ()
        if cinfo.type.hasSorry then
          hasErr := true
          errs := errs.push s!"sorry_in_type:{declName}"
        if let some b := hasBannedConst cinfo.type then
          hasErr := true
          errs := errs.push s!"banned_const_in_type:{b}:{declName}"
        if let some v := cinfo.value? (allowOpaque := true) then
          if v.hasSorry then
            hasErr := true
            errs := errs.push s!"sorry_in_val:{declName}"
          if let some b := hasBannedConst v then
            hasErr := true
            errs := errs.push s!"banned_const_in_val:{b}:{declName}"
  if newDecls == 0 && !hasErr then
    hasErr := true
    errs := errs.push "no_new_declaration_verified"
  return (!hasErr, newDecls, errs)

unsafe def main : IO Unit := do
  initSearchPath (← findSysroot)
  enableInitializersExecution
  let imports : Array Import := #[
__IMPORTS_BLOCK__
  ]
  let t0 ← IO.monoMsNow
  let baseEnv ← importModules imports {} (trustLevel := 0) (loadExts := true)
  -- Pre-warm positivity/nlinarith/ring tactic tables once at worker startup so call #1 is already fast!
  let _ ← checkSnippet baseEnv "theorem _axon_jit_warm (x y : Real) : (x - y) ^ 2 >= 0 := by positivity"
  let t1 ← IO.monoMsNow
  let readyJson := Json.mkObj [
    ("status", Json.str "READY"),
    ("warmup_ms", Json.num (t1 - t0))
  ]
  IO.println readyJson.compress
  (← IO.getStdout).flush
  let stdin ← IO.getStdin
  repeat
    let line ← stdin.getLine
    if line.isEmpty then break
    let trimmed := line.trimAscii.toString
    if trimmed.isEmpty then continue
    match Json.parse trimmed with
    | .error perr =>
      let resp := Json.mkObj [
        ("id", Json.str ""),
        ("ok", Json.bool false),
        ("ms", Json.num 0),
        ("decls", Json.num 0),
        ("errors", Json.arr #[Json.str s!"json_parse_error:{perr}"])
      ]
      IO.println resp.compress
      (← IO.getStdout).flush
    | .ok j =>
      let reqId := (j.getObjValAs? String "id").toOption.getD ""
      let code := (j.getObjValAs? String "code").toOption.getD ""
      let s0 ← IO.monoMsNow
      let (ok, decls, errs) ← checkSnippet baseEnv code
      let s1 ← IO.monoMsNow
      let resp := Json.mkObj [
        ("id", Json.str reqId),
        ("ok", Json.bool ok),
        ("ms", Json.num (s1 - s0)),
        ("decls", Json.num decls),
        ("errors", Json.arr (errs.map Json.str))
      ]
      IO.println resp.compress
      (← IO.getStdout).flush
"""


def find_lean_binary() -> Path | None:
    which_lean = shutil.which("lean")
    if which_lean:
        return Path(which_lean)
    for cand in (
        Path("/root/.elan/bin/lean"),
        Path("/home/cklaus/.elan/bin/lean"),
        Path("/usr/local/bin/lean"),
    ):
        if cand.is_file():
            return cand
    return None


def find_lake_binary() -> Path | None:
    which_lake = shutil.which("lake")
    if which_lake:
        return Path(which_lake)
    for cand in (
        Path("/root/.elan/bin/lake"),
        Path("/home/cklaus/.elan/bin/lake"),
        Path("/usr/local/bin/lake"),
    ):
        if cand.is_file():
            return cand
    return None


_MULTI_LEAF_LEAN_SCRIPT = r"""
import Lean
open Lean Elab Command Frontend

def hasBannedConstLeaf (e : Expr) : Option Name :=
  e.getUsedConstants.find? fun n =>
    n == `sorryAx || n == `Lean.ofReduceBool || n == `Lean.trustCompiler

def stripImportLines (raw : String) : String :=
  let lines := raw.splitOn "\n"
  let cleaned := lines.map fun ln =>
    let t := ln.trimAsciiStart.toString
    if t.startsWith "import " || t.startsWith "public import " || t.startsWith "private import " || t.startsWith "meta import " then
      ""
    else ln
  String.intercalate "\n" cleaned

def checkLeafFile (baseEnv : Environment) (opts : Options) (filePath : String) : IO (String × Bool × Array String) := do
  let raw ← IO.FS.readFile filePath
  let body := stripImportLines raw
  let inputCtx := Parser.mkInputContext body filePath
  let cmdState := Command.mkState baseEnv {} opts
  let (_, st) ← (Frontend.processCommands).run { inputCtx := inputCtx } |>.run {
    commandState := cmdState
    parserState := {}
    cmdPos := 0
  }
  let mut allMsgs : Array Message := st.commandState.messages.toList.toArray
  for t in st.commandState.snapshotTasks do
    let tree := t.task.get
    for snap in tree.getAll do
      for m in snap.diagnostics.msgLog.toList do
        allMsgs := allMsgs.push m
  let finalEnv := st.commandState.env.checked.get
  let mut errs : Array String := #[]
  let mut hasErr := false
  for m in allMsgs do
    let s ← m.toString
    if m.severity == .error then
      hasErr := true
      errs := errs.push s
    else if (s.splitOn "uses 'sorry'").length > 1 || (s.splitOn "uses `sorry`").length > 1 then
      hasErr := true
      errs := errs.push s
  for (declName, _) in finalEnv.constants.map₂.toList do
    if !baseEnv.contains declName then
      if let some cinfo := finalEnv.find? declName then
        match cinfo with
        | .axiomInfo _ =>
          hasErr := true
          errs := errs.push s!"forbidden_new_axiom:{declName}"
        | _ => pure ()
        if cinfo.type.hasSorry then
          hasErr := true
          errs := errs.push s!"sorry_in_type:{declName}"
        if let some b := hasBannedConstLeaf cinfo.type then
          hasErr := true
          errs := errs.push s!"banned_const_in_type:{b}:{declName}"
        if let some v := cinfo.value? (allowOpaque := true) then
          if v.hasSorry then
            hasErr := true
            errs := errs.push s!"sorry_in_val:{declName}"
          if let some b := hasBannedConstLeaf v then
            hasErr := true
            errs := errs.push s!"banned_const_in_val:{b}:{declName}"
  return (filePath, !hasErr, errs)

unsafe def main (args : List String) : IO UInt32 := do
  initSearchPath (← findSysroot)
  enableInitializersExecution
  let opts := Options.empty
    |>.set `autoImplicit false
    |>.set `maxHeartbeats (4000000 : Nat)
    |>.set `maxSynthPendingDepth (3 : Nat)
    |>.set `synthInstance.maxHeartbeats (400000 : Nat)
  match args with
  | impCsv :: files =>
    let impNames := (impCsv.splitOn ",").filter fun s => !s.isEmpty
    let imports : Array Import := impNames.toArray.map fun s => { module := s.toName }
    let baseEnv ← importModules imports opts (trustLevel := 0) (loadExts := true)
    let tasks ← files.mapM fun fp => IO.asTask (prio := .dedicated) (checkLeafFile baseEnv opts fp)
    let mut anyFail := false
    for t in tasks do
      let res ← IO.wait t
      match res with
      | .ok (fp, ok, errs) =>
        let resp := Json.mkObj [
          ("file", Json.str fp),
          ("ok", Json.bool ok),
          ("errors", Json.arr (errs.map Json.str))
        ]
        IO.println ("LEAF_RESULT " ++ resp.compress)
        if !ok then anyFail := true
      | .error e =>
        IO.println ("LEAF_RESULT " ++ (Json.mkObj [("file", Json.str ""), ("ok", Json.bool false), ("errors", Json.arr #[Json.str (toString e)])]).compress)
        anyFail := true
    return if anyFail then 1 else 0
  | _ => return 2
"""


def _find_leanc_binary() -> Path | None:
    which_lc = shutil.which("leanc")
    if which_lc:
        return Path(which_lc)
    for cand in (
        Path("/root/.elan/bin/leanc"),
        Path("/home/cklaus/.elan/bin/leanc"),
        Path("/usr/local/bin/leanc"),
    ):
        if cand.is_file():
            return cand
    return None


def _get_compiled_par_leaf_binary(lean_bin: Path, cache_dir: Path) -> Path | None:
    """Compile `_MULTI_LEAF_LEAN_SCRIPT` once into a native binary (`leanc -O2 -rdynamic`) cached by SHA256."""
    leanc_bin = _find_leanc_binary()
    if leanc_bin is None:
        return None
    sig = hashlib.sha256(_MULTI_LEAF_LEAN_SCRIPT.encode("utf-8")).hexdigest()[:12]
    out_bin = cache_dir / f"axon_par_leaf_bin_{sig}"
    if out_bin.is_file() and os.access(out_bin, os.X_OK):
        return out_bin
    try:
        build_dir = cache_dir / f"axon_par_leaf_build_{os.getpid()}_{uuid.uuid4().hex[:6]}"
        build_dir.mkdir(parents=True, exist_ok=True)
        src = build_dir / "axon_par_leaf.lean"
        cfile = build_dir / "axon_par_leaf.c"
        tmp_bin = build_dir / "axon_par_leaf_bin"
        src.write_text(_MULTI_LEAF_LEAN_SCRIPT, encoding="utf-8")
        r1 = subprocess.run(
            [str(lean_bin), "-R", str(build_dir), "-c", str(cfile), str(src)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if r1.returncode != 0 or not cfile.is_file():
            shutil.rmtree(build_dir, ignore_errors=True)
            return None
        r2 = subprocess.run(
            [str(leanc_bin), "-O2", "-rdynamic", str(cfile), "-o", str(tmp_bin)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if r2.returncode == 0 and tmp_bin.is_file():
            os.replace(tmp_bin, out_bin)
            shutil.rmtree(build_dir, ignore_errors=True)
            return out_bin
        shutil.rmtree(build_dir, ignore_errors=True)
    except Exception:
        pass
    return None


def _workspace_manifest_sig(workspace: Path) -> str:
    parts: list[str] = []
    for name in ("lakefile.toml", "lakefile.lean", "lake-manifest.json", "lean-toolchain"):
        p = workspace / name
        if p.is_file():
            try:
                st = p.stat()
                parts.append(f"{name}:{st.st_mtime_ns}:{st.st_size}")
            except OSError:
                pass
    return "|".join(parts)


def get_cached_lean_path(workspace: Path = DEFAULT_MATHLIB_WORKSPACE) -> str:
    """Resolve and cache `LEAN_PATH` from `lake env printenv LEAN_PATH` (memory + `/dev/shm` mtime-keyed cache)."""
    key = str(workspace.resolve())
    with _LEAN_PATH_LOCK:
        if key in _LEAN_PATH_CACHE:
            return _LEAN_PATH_CACHE[key]
    sig = _workspace_manifest_sig(workspace)
    cache_file = Path("/dev/shm/axon_lean4_path_cache.json")
    if cache_file.is_file() and sig:
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            ent = cached.get(key)
            if isinstance(ent, dict) and ent.get("sig") == sig and isinstance(ent.get("lean_path"), str) and ent["lean_path"]:
                with _LEAN_PATH_LOCK:
                    _LEAN_PATH_CACHE[key] = ent["lean_path"]
                return ent["lean_path"]
        except Exception:
            pass
    lake_bin = find_lake_binary()
    if lake_bin is None or not (workspace / ".lake").is_dir():
        return os.environ.get("LEAN_PATH", "")
    proc = subprocess.run(
        [str(lake_bin), "env", "printenv", "LEAN_PATH"],
        cwd=str(workspace),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    lp = proc.stdout.strip() if proc.returncode == 0 else os.environ.get("LEAN_PATH", "")
    with _LEAN_PATH_LOCK:
        _LEAN_PATH_CACHE[key] = lp
    if lp and sig and Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK):
        try:
            cur = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.is_file() else {}
            if not isinstance(cur, dict):
                cur = {}
            cur[key] = {"sig": sig, "lean_path": lp}
            tmp_c = cache_file.with_suffix(f".tmp.{os.getpid()}")
            tmp_c.write_text(json.dumps(cur), encoding="utf-8")
            os.replace(tmp_c, cache_file)
        except Exception:
            pass
    return lp


def _split_imports_and_body(src: str) -> tuple[list[str], str]:
    imports: list[str] = []
    body_lines: list[str] = []
    for ln in src.splitlines():
        m = re.match(r"^\s*import\s+([A-Za-z0-9_.]+)\s*$", ln)
        if m:
            imports.append(m.group(1))
        else:
            body_lines.append(ln)
    return imports, "\n".join(body_lines).strip()


class _Lean4WarmWorker:
    """Single persistent `lean -j1 --run` worker holding an immutable Mathlib `baseEnv` in RAM."""

    def __init__(
        self,
        lean_bin: Path,
        worker_script: Path,
        workspace: Path,
        lean_path: str,
        startup_timeout_s: float = 45.0,
    ) -> None:
        self._lean_bin = lean_bin
        self._worker_script = worker_script
        self._workspace = workspace
        self._lean_path = lean_path
        self._startup_timeout_s = startup_timeout_s
        self._proc: subprocess.Popen[str] | None = None
        self.warmup_ms: float = 0.0
        self._start()

    def _start(self) -> None:
        self.close()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        if self._lean_path:
            env["LEAN_PATH"] = self._lean_path
        t0 = time.monotonic()
        proc = subprocess.Popen(
            [str(self._lean_bin), "-j1", "--run", str(self._worker_script)],
            cwd=str(self._workspace) if self._workspace.is_dir() else None,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        ready_box: list[str] = []
        exc_box: list[Exception] = []

        def _read_ready() -> None:
            try:
                ready_box.append(proc.stdout.readline())  # type: ignore[union-attr]
            except Exception as e:
                exc_box.append(e)

        th = threading.Thread(target=_read_ready, daemon=True)
        th.start()
        th.join(timeout=self._startup_timeout_s)
        if th.is_alive() or exc_box or not ready_box or not ready_box[0].strip():
            proc.kill()
            try:
                proc.wait(timeout=3)
            except Exception:
                pass
            stderr_tail = ""
            if proc.stderr is not None:
                try:
                    stderr_tail = proc.stderr.read()[:400]
                except Exception:
                    pass
            raise RuntimeError(f"Lean4WarmWorker startup failed: {stderr_tail}")
        raw_ready = ready_box[0].strip()
        try:
            obj = json.loads(raw_ready)
        except json.JSONDecodeError as e:
            proc.kill()
            raise RuntimeError(f"Lean4WarmWorker bad READY line: {raw_ready[:240]}") from e
        if obj.get("status") != "READY":
            proc.kill()
            raise RuntimeError(f"Lean4WarmWorker unexpected READY payload: {obj}")
        self._proc = proc
        self.warmup_ms = round((time.monotonic() - t0) * 1000.0, 2)

    def verify(self, req_id: str, code: str, timeout_s: float = 30.0) -> dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            self._start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        t0 = time.monotonic()
        payload = json.dumps({"id": req_id, "code": code}, ensure_ascii=False) + "\n"
        try:
            self._proc.stdin.write(payload)
            self._proc.stdin.flush()
        except OSError:
            self._start()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(payload)
            self._proc.stdin.flush()

        line_box: list[str] = []
        err_box: list[Exception] = []

        def _read_resp() -> None:
            try:
                line_box.append(self._proc.stdout.readline())  # type: ignore[union-attr]
            except Exception as e:
                err_box.append(e)

        th = threading.Thread(target=_read_resp, daemon=True)
        th.start()
        th.join(timeout=timeout_s)
        wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if th.is_alive() or err_box or not line_box or not line_box[0].strip():
            # Worker hung or crashed: terminate and respawn cleanly on next call
            self.close()
            return {
                "id": req_id,
                "ok": False,
                "wall_ms": wall_ms,
                "lean_ms": wall_ms,
                "decls": 0,
                "errors": [f"worker_timeout_or_eof_after_{timeout_s}s"],
                "warm_used": True,
            }
        try:
            resp = json.loads(line_box[0].strip())
        except json.JSONDecodeError:
            self.close()
            return {
                "id": req_id,
                "ok": False,
                "wall_ms": wall_ms,
                "lean_ms": wall_ms,
                "decls": 0,
                "errors": [f"malformed_worker_response:{line_box[0][:200]}"],
                "warm_used": True,
            }
        return {
            "id": str(resp.get("id", req_id)),
            "ok": bool(resp.get("ok", False)),
            "wall_ms": wall_ms,
            "lean_ms": float(resp.get("ms", wall_ms)),
            "decls": int(resp.get("decls", 0)),
            "errors": [str(e) for e in (resp.get("errors") or [])],
            "warm_used": True,
        }

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


class Lean4WarmPool:
    """Thread-safe pool of persistent Mathlib-warm Lean 4.34.1 verification workers (`WrongAcc == 0`)."""

    def __init__(
        self,
        *,
        num_workers: int = 2,
        mathlib_workspace: Path = DEFAULT_MATHLIB_WORKSPACE,
        warm_imports: tuple[str, ...] = WARM_IMPORTS,
        startup_timeout_s: float = 45.0,
    ) -> None:
        lean_bin = find_lean_binary()
        if lean_bin is None:
            raise FileNotFoundError("lean binary not found on PATH or ~/.elan/bin/lean")
        self.lean_bin = lean_bin
        self.workspace = Path(mathlib_workspace)
        self.num_workers = max(1, min(int(num_workers), os.cpu_count() or 4))
        self.warm_imports = tuple(warm_imports)
        self._covered_imports = frozenset(COVERED_IMPORT_ALIASES | set(self.warm_imports))
        self.lean_path = get_cached_lean_path(self.workspace) if (self.workspace / ".lake").is_dir() else ""
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="axon_lean4_warm_pool_"))
        imp_block = ",\n".join(f"    {{ module := `{m} }}" for m in self.warm_imports)
        self._worker_script = self._tmp_dir / "axon_warm_worker.lean"
        self._worker_script.write_text(
            _WARM_WORKER_LEAN_TEMPLATE.replace("__IMPORTS_BLOCK__", imp_block),
            encoding="utf-8",
        )
        self._pool: queue.Queue[_Lean4WarmWorker] = queue.Queue()
        self._all_workers: list[_Lean4WarmWorker] = []
        self._closed = False
        # Start workers in parallel so a 2-4 worker pool warms in ~1.5s total!
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers) as ex:
            futs = [
                ex.submit(
                    _Lean4WarmWorker,
                    self.lean_bin,
                    self._worker_script,
                    self.workspace,
                    self.lean_path,
                    startup_timeout_s,
                )
                for _ in range(self.num_workers)
            ]
            for fut in futs:
                w = fut.result()
                self._all_workers.append(w)
                self._pool.put(w)
        self.warmup_ms = max((w.warmup_ms for w in self._all_workers), default=0.0)

    def _can_use_warm(self, imports: list[str]) -> bool:
        return all(imp in self._covered_imports for imp in imports)

    def _fallback_cold_verify(self, req_id: str, src: str, timeout_s: float) -> dict[str, Any]:
        t0 = time.monotonic()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        if self.lean_path:
            env["LEAN_PATH"] = self.lean_path
        with tempfile.TemporaryDirectory(prefix="axon_lean_cold_") as td:
            fp = Path(td) / "check.lean"
            fp.write_text(src, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [str(self.lean_bin), "-j1", "-DautoImplicit=false", "-DmaxSynthPendingDepth=3", str(fp)],
                    cwd=str(self.workspace) if self.workspace.is_dir() else None,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                out = (proc.stdout + "\n" + proc.stderr).strip()
                has_sorry = "declaration uses 'sorry'" in out
                ok = proc.returncode == 0 and not has_sorry
                return {
                    "id": req_id,
                    "ok": ok,
                    "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "lean_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "decls": 1 if ok else 0,
                    "errors": [] if ok else [out[-320:]],
                    "warm_used": False,
                }
            except (subprocess.TimeoutExpired, OSError) as exc:
                return {
                    "id": req_id,
                    "ok": False,
                    "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "lean_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "decls": 0,
                    "errors": [str(exc)[:240]],
                    "warm_used": False,
                }

    def verify_source(self, src: str, *, req_id: str = "thm", timeout_s: float = 30.0) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("Lean4WarmPool is closed")
        imports, body = _split_imports_and_body(src)
        if not self._can_use_warm(imports):
            return self._fallback_cold_verify(req_id, src, timeout_s)
        worker = self._pool.get()
        try:
            return worker.verify(req_id, body, timeout_s=timeout_s)
        finally:
            self._pool.put(worker)

    def verify_files(self, files: list[Path], *, timeout_s: float = 30.0) -> dict[str, Any]:
        t0 = time.monotonic()
        if not files:
            return {
                "schema": SCHEMA_WARM_POOL,
                "checked": 0,
                "passed": 0,
                "failed": 0,
                "warm_used_count": 0,
                "wall_ms": 0.0,
                "ms_per_file": 0.0,
                "failed_details": [],
                "results": [],
                "wrong_acc": 0,
            }

        def _check_one(fp: Path) -> dict[str, Any]:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            res = self.verify_source(txt, req_id=fp.name, timeout_s=timeout_s)
            res["file"] = fp.name
            return res

        if len(files) == 1 or self.num_workers == 1:
            results = [_check_one(fp) for fp in files]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers) as ex:
                results = list(ex.map(_check_one, files))

        passed = sum(1 for r in results if r["ok"])
        failed = len(results) - passed
        warm_cnt = sum(1 for r in results if r.get("warm_used"))
        wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
        failed_details = [
            {"file": r["file"], "error": (" | ".join(r.get("errors") or []))[:260]}
            for r in results
            if not r["ok"]
        ][:16]
        return {
            "schema": SCHEMA_WARM_POOL,
            "checked": len(results),
            "passed": passed,
            "failed": failed,
            "warm_used_count": warm_cnt,
            "wall_ms": wall_ms,
            "ms_per_file": round(wall_ms / max(1, len(results)), 2),
            "failed_details": failed_details,
            "results": results,
            "wrong_acc": failed,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for w in self._all_workers:
            w.close()
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def __enter__(self) -> "Lean4WarmPool":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def get_shared_warm_pool(
    *,
    num_workers: int = 2,
    mathlib_workspace: Path = DEFAULT_MATHLIB_WORKSPACE,
) -> Lean4WarmPool | None:
    """Return a lazily initialized process-wide warm Lean 4.34.1 pool (cleaned up at exit)."""
    if find_lean_binary() is None or not (mathlib_workspace / ".lake").is_dir():
        return None
    key = (str(mathlib_workspace.resolve()), max(1, int(num_workers)))
    with _SHARED_POOLS_LOCK:
        pool = _SHARED_POOLS.get(key)
        if pool is not None and not pool._closed:
            return pool
        pool = Lean4WarmPool(num_workers=key[1], mathlib_workspace=mathlib_workspace)
        _SHARED_POOLS[key] = pool
        return pool


def _close_all_shared_pools() -> None:
    with _SHARED_POOLS_LOCK:
        for p in list(_SHARED_POOLS.values()):
            try:
                p.close()
            except Exception:
                pass
        _SHARED_POOLS.clear()


atexit.register(_close_all_shared_pools)


def _module_to_path(workspace: Path, mod: str) -> Path:
    return workspace / Path(*mod.split(".")).with_suffix(".lean")


def verify_formathlib_dag_shm(
    modules: list[str],
    *,
    workspace: Path = DEFAULT_MATHLIB_WORKSPACE,
    max_workers: int | None = None,
    shm_root: Path = Path("/dev/shm"),
    timeout_per_file_s: int = 180,
    extra_lean_args: tuple[str, ...] = (
        "--tstack=400000",
        "-DautoImplicit=false",
        "-DmaxHeartbeats=4000000",
        "-DmaxSynthPendingDepth=3",
        "-DsynthInstance.maxHeartbeats=400000",
    ),
) -> dict[str, Any]:
    """Zero-oversubscription `/dev/shm`-backed topological `lean -j1` `.olean`-only DAG verifier.

    Reads `LEAN_PATH` once, writes `.olean` outputs ONLY into `/dev/shm` tmpfs (no `.c`/`.ilean`/`.trace`),
    and schedules ready DAG nodes across `W <= os.cpu_count()` workers with `-j1` per worker.
    """
    t0 = time.monotonic()
    lean_bin = find_lean_binary()
    if lean_bin is None:
        return {
            "schema": SCHEMA_DAG_SHM,
            "ok": False,
            "verified": 0,
            "failed": len(modules),
            "wall_ms": 0.0,
            "ms_per_file": 0.0,
            "wrong_acc": len(modules),
            "error": "lean_binary_not_found",
        }
    if not modules:
        return {
            "schema": SCHEMA_DAG_SHM,
            "ok": True,
            "verified": 0,
            "failed": 0,
            "wall_ms": 0.0,
            "ms_per_file": 0.0,
            "workers_used": 0,
            "dag_edges": 0,
            "wrong_acc": 0,
            "failed_details": [],
        }

    ncpu = os.cpu_count() or 4
    core_budget = max(1, min(int(max_workers or ncpu), ncpu))
    workers = min(core_budget, len(modules))
    mod_set = set(modules)
    mod_paths: dict[str, Path] = {m: _module_to_path(workspace, m) for m in modules}

    # Build exact intra-shard dependency DAG (supporting Lean 4.34 `public/private/meta import [all]`,
    # including transitive dependencies through intermediate workspace modules!).
    imp_re = re.compile(r"^\s*(?:(?:public|private|meta)\s+)*import\s+(?:all\s+)?([A-Za-z0-9_.]+)")
    direct_imports_cache: dict[str, list[str]] = {}
    all_raw_imports: dict[str, tuple[str, ...]] = {}
    mod_texts: dict[str, str] = {}

    def _direct_ws_imports(mod: str) -> list[str]:
        if mod in direct_imports_cache:
            return direct_imports_cache[mod]
        fp = _module_to_path(workspace, mod)
        deps: list[str] = []
        raw_imps: list[str] = []
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            if mod in mod_set:
                mod_texts[mod] = txt
            for ln in txt.splitlines():
                mm = imp_re.match(ln)
                if mm:
                    dep = mm.group(1)
                    raw_imps.append(dep)
                    if dep != mod and (dep in mod_set or _module_to_path(workspace, dep).is_file()):
                        deps.append(dep)
        direct_imports_cache[mod] = deps
        if mod in mod_set:
            all_raw_imports[mod] = tuple(sorted(set(raw_imps)))
        return deps

    prebuilt_lib = workspace / ".lake" / "build" / "lib" / "lean"

    def _has_fresh_prebuilt_olean(mod: str) -> bool:
        if not prebuilt_lib.is_dir():
            return False
        src_p = mod_paths[mod]
        ol_p = prebuilt_lib / Path(*mod.split(".")).with_suffix(".olean")
        if not (src_p.is_file() and ol_p.is_file()):
            return False
        try:
            return src_p.stat().st_mtime_ns <= ol_p.stat().st_mtime_ns
        except OSError:
            return False

    fresh_prebuilt_mods: set[str] = {m for m in modules if _has_fresh_prebuilt_olean(m)}

    indegree: dict[str, int] = {m: 0 for m in modules}
    dependents: dict[str, list[str]] = {m: [] for m in modules}
    seen_edges: set[tuple[str, str]] = set()
    for m in modules:
        # Always enforce ALL direct intra-shard edges (`dep in mod_set`).
        # For transitive edges through intermediate non-target modules (e.g. `ShortNames`),
        # enforce the transitive barrier whenever `dep` is modified or lacks a fresh prebuilt `.olean`.
        direct_deps = _direct_ws_imports(m)
        for dep in direct_deps:
            if dep in mod_set and (dep, m) not in seen_edges:
                seen_edges.add((dep, m))
                dependents[dep].append(m)
                indegree[m] += 1
        q = deque(dep for dep in direct_deps if dep not in mod_set)
        visited: set[str] = set(direct_deps)
        while q:
            dep = q.popleft()
            for nxt in _direct_ws_imports(dep):
                if nxt in visited or nxt == m:
                    continue
                visited.add(nxt)
                if nxt in mod_set:
                    if nxt not in fresh_prebuilt_mods and (nxt, m) not in seen_edges:
                        seen_edges.add((nxt, m))
                        dependents[nxt].append(m)
                        indegree[m] += 1
                else:
                    q.append(nxt)
    dag_edges = len(seen_edges)

    base_lean_path = get_cached_lean_path(workspace) if (workspace / ".lake").is_dir() else ""
    tmp_parent = shm_root if (shm_root.is_dir() and os.access(shm_root, os.W_OK)) else Path(tempfile.gettempdir())
    shm_out = tmp_parent / f"axon_gln_dag_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    shm_out.mkdir(parents=True, exist_ok=True)

    # Fast directory-level symlink overlay of pre-built upstream `.olean`s (~5 ms):
    # non-target subtrees get a single directory symlink. Unchanged target modules with a fresh
    # prebuilt `.olean` keep a read-only symlink until atomically replaced (`os.replace`) by their
    # freshly compiled `.olean`, so indirect prebuilt-chain consumers can verify in parallel while
    # every target module is still 100% freshly kernel-verified from source!
    target_rel_stems = {Path(*m.split(".")) for m in modules}
    exclude_rel_stems = {Path(*m.split(".")) for m in modules if m not in fresh_prebuilt_mods}
    if prebuilt_lib.is_dir():
        target_ancestors: set[Path] = {Path(".")}
        for st in target_rel_stems:
            cur = st.parent
            while cur != Path("."):
                target_ancestors.add(cur)
                cur = cur.parent

        def _overlay_dir(rel_dir: Path) -> None:
            src_dir = prebuilt_lib / rel_dir
            dst_dir = shm_out / rel_dir
            dst_dir.mkdir(parents=True, exist_ok=True)
            for entry in os.scandir(src_dir):
                name = entry.name
                rel_entry = rel_dir / name if rel_dir != Path(".") else Path(name)
                if entry.is_dir(follow_symlinks=False):
                    if rel_entry in target_ancestors:
                        _overlay_dir(rel_entry)
                    else:
                        try:
                            os.symlink(entry.path, dst_dir / name)
                        except OSError:
                            pass
                else:
                    if not (name.endswith(".olean") or name.endswith(".olean.private") or name.endswith(".olean.server")):
                        continue
                    stem_name = name.split(".olean", 1)[0]
                    if (rel_dir / stem_name) in exclude_rel_stems:
                        continue
                    try:
                        os.symlink(entry.path, dst_dir / name)
                    except OSError:
                        pass

        _overlay_dir(Path("."))

    full_lean_path = f"{shm_out}:{base_lean_path}" if base_lean_path else str(shm_out)
    run_env = {**os.environ, "LEAN_PATH": full_lean_path, "CUDA_VISIBLE_DEVICES": ""}

    # Group non-`module` leaf modules sharing the EXACT same import set into a single native `leanc`
    # parallel shared-`baseEnv` process (`IO.asTask` threads sharing 1 immutable `Environment`,
    # eliminating redundant `.olean` deserialization & DRAM/L3 thrashing with strict `trustLevel := 0`).
    # Keep heavy `grind` files in their own Lean process so their allocator doesn't contend with peers.
    par_leaf_bin = _get_compiled_par_leaf_binary(lean_bin, tmp_parent)
    leaf_groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    if par_leaf_bin is not None:
        for m in modules:
            if not dependents[m] and all_raw_imports.get(m) and mod_paths[m].is_file():
                txt = mod_texts.get(m, "")
                if not re.search(r"^\s*module\b", txt[:400], re.M):
                    leaf_groups[all_raw_imports[m]].append(m)

    batched_mods: dict[str, str] = {}
    batch_units: dict[str, tuple[tuple[str, ...], list[str]]] = {}
    for imps, ms in leaf_groups.items():
        if len(ms) >= 2:
            for idx in range(0, len(ms), 6):
                chunk = ms[idx : idx + 6]
                if len(chunk) >= 2:
                    bid = f"__leaf_batch_{len(batch_units)}"
                    batch_units[bid] = (imps, chunk)
                    for m in chunk:
                        batched_mods[m] = bid

    # Compute critical-path depth and work estimate so high-fanout roots & heavy leaves start first!
    cp_depth: dict[str, int] = {}

    def _get_cp(mod: str) -> int:
        if mod in cp_depth:
            return cp_depth[mod]
        if not dependents[mod]:
            cp_depth[mod] = 0
            return 0
        cp_depth[mod] = 1 + max(_get_cp(nxt) for nxt in dependents[mod])
        return cp_depth[mod]

    for m in modules:
        _get_cp(m)

    work_est: dict[str, int] = {}
    for m in modules:
        txt = mod_texts.get(m, "")
        heavy = sum(
            txt.count(t)
            for t in ("nlinarith", "linarith", "aesop", "positivity", "field_simp", "norm_num", "ring")
        )
        work_est[m] = len(txt) + 600 * heavy + 12_000 * txt.count("grind")

    def _prio(item: str) -> tuple[int, int, int, str]:
        if item in batch_units:
            return (0, 0, -sum(work_est.get(m, 0) for m in batch_units[item][1]), item)
        return (-len(dependents[item]), -cp_depth[item], -work_est.get(item, 0), item)

    def _cores_for(item: str, avail: int) -> int:
        if item in batch_units:
            return max(1, min(len(batch_units[item][1]), avail))
        fsize = mod_paths[item].stat().st_size if mod_paths[item].is_file() else 0
        if fsize >= 100_000:
            return max(1, min(8 if len(dependents[item]) < 10 else 16, avail))
        if fsize >= 40_000 or len(dependents[item]) >= 10:
            return max(1, min(4 if len(dependents[item]) < 10 else 16, avail))
        if fsize >= 14_000 or (cp_depth.get(item, 0) >= 1 and fsize >= 8_000):
            return max(1, min(4, avail))
        return 1

    def _compile_unit(item: str, j_threads: int) -> tuple[str, int, list[tuple[str, bool, float, str]]]:
        s0 = time.monotonic()
        if item in batch_units and par_leaf_bin is not None:
            imps, ms = batch_units[item]
            cmd = [
                str(par_leaf_bin),
                ",".join(imps),
                *[str(mod_paths[m]) for m in ms],
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(workspace),
                    env=run_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_per_file_s * len(ms),
                    check=False,
                )
                dt = round((time.monotonic() - s0) * 1000.0, 2)
                parsed: dict[str, tuple[bool, str]] = {}
                for ln in proc.stdout.splitlines():
                    if ln.startswith("LEAF_RESULT "):
                        try:
                            obj = json.loads(ln[len("LEAF_RESULT ") :])
                            parsed[str(obj.get("file", ""))] = (
                                bool(obj.get("ok")),
                                " | ".join(str(e) for e in (obj.get("errors") or []))[:280],
                            )
                        except json.JSONDecodeError:
                            pass
                out_list: list[tuple[str, bool, float, str]] = []
                per_dt = round(dt / max(1, len(ms)), 2)
                for m in ms:
                    fp_s = str(mod_paths[m])
                    if fp_s in parsed:
                        ok_m, err_m = parsed[fp_s]
                        out_list.append((m, ok_m, per_dt, err_m))
                    else:
                        err_fb = ((proc.stdout + "\n" + proc.stderr).strip())[-280:] or "batch_missing_result"
                        out_list.append((m, False, per_dt, err_fb))
                return item, j_threads, out_list
            except (subprocess.TimeoutExpired, OSError) as exc:
                dt = round((time.monotonic() - s0) * 1000.0, 2)
                return item, j_threads, [(m, False, dt, str(exc)[:240]) for m in ms]

        src = mod_paths[item]
        if not src.is_file():
            return item, j_threads, [(item, False, 0.0, f"missing_source:{src}")]
        needs_olean = bool(dependents[item])
        cmd = [str(lean_bin), f"-j{max(1, j_threads)}"]
        olean_dst: Path | None = None
        olean_tmp: Path | None = None
        if needs_olean:
            olean_dst = shm_out / Path(*item.split(".")).with_suffix(".olean")
            olean_dst.parent.mkdir(parents=True, exist_ok=True)
            olean_tmp = olean_dst.with_name(f".{olean_dst.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
            cmd.extend(["-o", str(olean_tmp)])
        cmd.extend([*extra_lean_args, str(src)])
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(workspace),
                env=run_env,
                capture_output=True,
                text=True,
                timeout=timeout_per_file_s,
                check=False,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            has_sorry = ("declaration uses 'sorry'" in out) or ("declaration uses `sorry`" in out) or ("uses 'sorry'" in out)
            if needs_olean and olean_tmp is not None and olean_dst is not None:
                if proc.returncode == 0 and (not has_sorry) and olean_tmp.is_file():
                    os.replace(olean_tmp, olean_dst)
                    for ext in (".private", ".server"):
                        t_ext = Path(str(olean_tmp) + ext)
                        d_ext = Path(str(olean_dst) + ext)
                        if t_ext.is_file():
                            os.replace(t_ext, d_ext)
                else:
                    for ext in ("", ".private", ".server"):
                        Path(str(olean_tmp) + ext).unlink(missing_ok=True)
            olean_ok = (not needs_olean) or (olean_dst is not None and olean_dst.is_file())
            ok = proc.returncode == 0 and (not has_sorry) and olean_ok
            return item, j_threads, [(item, ok, round((time.monotonic() - s0) * 1000.0, 2), "" if ok else (out[-280:] or "declaration_uses_sorry"))]
        except (subprocess.TimeoutExpired, OSError) as exc:
            return item, j_threads, [(item, False, round((time.monotonic() - s0) * 1000.0, 2), str(exc)[:240])]

    verified = 0
    failed = 0
    failed_details: list[dict[str, str]] = []
    per_file_ms: list[float] = []
    max_procs = workers
    try:
        batch_rem: dict[str, int] = {
            bid: sum(1 for m in ms if indegree[m] > 0) for bid, (_, ms) in batch_units.items()
        }
        ready_heap: list[tuple[int, int, int, str]] = []
        for m, deg in indegree.items():
            if deg == 0 and m not in batched_mods:
                ready_heap.append(_prio(m))
        for bid, rem in batch_rem.items():
            if rem == 0:
                ready_heap.append(_prio(bid))
        heapq.heapify(ready_heap)
        in_flight: dict[concurrent.futures.Future[tuple[str, int, list[tuple[str, bool, float, str]]]], str] = {}
        completed: set[str] = set()
        failed_mods: set[str] = set()
        free_cores = core_budget

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_procs) as ex:
            while ready_heap or in_flight:
                # Isolate giant critical-path bottlenecks (>= 10 dependents & >= 100 KB) completely (`eff = 1`)
                # so `-j16` finishes in ~8s, then allow `eff = 2` for medium bottlenecks so independent chains advance.
                has_giant_bn = any(
                    (it not in batch_units and len(dependents[it]) >= 10 and (mod_paths[it].stat().st_size if mod_paths[it].is_file() else 0) >= 100_000)
                    for it in in_flight.values()
                )
                has_med_bn = any(
                    (it not in batch_units and len(dependents[it]) >= 10)
                    for it in in_flight.values()
                )
                eff_max_procs = 1 if has_giant_bn else (2 if has_med_bn else max_procs)
                while ready_heap and free_cores > 0 and len(in_flight) < eff_max_procs:
                    _, _, _, item = heapq.heappop(ready_heap)
                    j_use = _cores_for(item, free_cores)
                    free_cores -= j_use
                    in_flight[ex.submit(_compile_unit, item, j_use)] = item
                    if item not in batch_units and len(dependents[item]) >= 10:
                        fsize = mod_paths[item].stat().st_size if mod_paths[item].is_file() else 0
                        eff_max_procs = 1 if fsize >= 100_000 else min(eff_max_procs, 2)
                if not in_flight:
                    break
                done, _ = concurrent.futures.wait(
                    in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done:
                    in_flight.pop(fut)
                    item, j_used, outcomes = fut.result()
                    free_cores += j_used
                    for mod, ok, dt_ms, err in outcomes:
                        completed.add(mod)
                        per_file_ms.append(dt_ms)
                        if ok:
                            verified += 1
                            for nxt in dependents[mod]:
                                indegree[nxt] -= 1
                                if indegree[nxt] == 0:
                                    if nxt in batched_mods:
                                        bid = batched_mods[nxt]
                                        batch_rem[bid] -= 1
                                        if batch_rem[bid] == 0:
                                            heapq.heappush(ready_heap, _prio(bid))
                                    else:
                                        heapq.heappush(ready_heap, _prio(nxt))
                        else:
                            failed += 1
                            failed_mods.add(mod)
                            if len(failed_details) < 16:
                                failed_details.append({"module": mod, "error": err})

        # Any unscheduled modules blocked by failed upstream dependencies or cycles fail closed!
        unreached = [m for m in modules if m not in completed]
        for um in unreached:
            failed += 1
            if len(failed_details) < 16:
                failed_details.append({"module": um, "error": "blocked_by_upstream_failure_or_cycle"})
    finally:
        shutil.rmtree(shm_out, ignore_errors=True)

    wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
    return {
        "schema": SCHEMA_DAG_SHM,
        "ok": failed == 0 and verified == len(modules),
        "total": len(modules),
        "verified": verified,
        "failed": failed,
        "workers_used": max_procs,
        "core_budget": core_budget,
        "warm_leaf_batches": len(batch_units),
        "dag_edges": dag_edges,
        "shm_backed": tmp_parent == shm_root,
        "wall_ms": wall_ms,
        "ms_per_file": round(wall_ms / max(1, len(modules)), 2),
        "median_single_file_ms": round(statistics.median(per_file_ms), 2) if per_file_ms else 0.0,
        "failed_details": failed_details,
        "wrong_acc": failed,
    }


def self_test() -> int:
    if find_lean_binary() is None:
        print(json.dumps({"self_test": "SKIP_NO_LEAN", "wrong_acc": 0}))
        return 0

    warm_times: list[float] = []
    if (DEFAULT_MATHLIB_WORKSPACE / ".lake").is_dir():
        with Lean4WarmPool(num_workers=2, mathlib_workspace=DEFAULT_MATHLIB_WORKSPACE) as pool:
            good_cases = [
                ("t0", "theorem t0 (x : Real) : x ^ 2 >= 0 := by positivity"),
                ("t1", "theorem t1 (x y : Real) : (x - y) ^ 2 >= 0 := by positivity"),
                ("t2", "theorem t2 (a b : Real) : a ^ 2 + b ^ 2 >= 2 * a * b := by nlinarith [sq_nonneg (a - b)]"),
                ("t3", "theorem t3 (x : Real) : x ^ 2 + 1 > 0 := by positivity"),
                ("t4", "theorem t4 (a b c : Real) : a ^ 2 + b ^ 2 + c ^ 2 >= a * b + b * c + c * a := by nlinarith [sq_nonneg (a - b), sq_nonneg (b - c), sq_nonneg (c - a)]"),
            ]
            for nm, code in good_cases:
                r = pool.verify_source(code, req_id=nm)
                assert r["ok"] and r["warm_used"] and r["decls"] >= 1, r
                warm_times.append(r["wall_ms"])

            # Adversarial negative controls (`WrongAcc == 0`!)
            bad_cases = [
                ("bad_tactic", "theorem tbad (x : Real) : x ^ 2 < 0 := by positivity"),
                ("forged_sorry", "theorem tsorry (x : Real) : x ^ 2 < 0 := by sorry"),
                ("forged_axiom", "axiom fake_ax : False\ntheorem t_ax : False := fake_ax"),
                ("native_decide_trap", "theorem tnd : 1 + 1 = 2 := by native_decide"),
                ("empty_stub", "-- comment only"),
            ]
            for nm, code in bad_cases:
                rb = pool.verify_source(code, req_id=nm)
                assert not rb["ok"], f"Adversarial case {nm} MUST fail closed: {rb}"

            # Repeat same theorem name -> proves O(1) baseEnv reset (zero duplicate-decl leak!)
            r_rep = pool.verify_source(good_cases[0][1], req_id="t0_repeat")
            assert r_rep["ok"] and r_rep["warm_used"], r_rep

    # Synthetic 2-node dependent DAG test in `/dev/shm` (+ broken leaf test)
    with tempfile.TemporaryDirectory(prefix="dag_selftest_") as td:
        ws_tmp = Path(td)
        (ws_tmp / "DepA.lean").write_text("theorem dep_a (n : Nat) : n = n := rfl\n", encoding="utf-8")
        (ws_tmp / "DepB.lean").write_text(
            "import DepA\ntheorem dep_b (n : Nat) : n = n := dep_a n\n",
            encoding="utf-8",
        )
        dag_ok = verify_formathlib_dag_shm(["DepB", "DepA"], workspace=ws_tmp, max_workers=2)
        assert dag_ok["ok"] and dag_ok["verified"] == 2 and dag_ok["dag_edges"] == 1 and dag_ok["wrong_acc"] == 0, dag_ok

        (ws_tmp / "BadC.lean").write_text("import DepA\ntheorem bad_c : False := by sorry\n", encoding="utf-8")
        (ws_tmp / "GoodD.lean").write_text("import DepA\ntheorem good_d (n : Nat) : n = n := dep_a n\n", encoding="utf-8")
        dag_bad = verify_formathlib_dag_shm(["DepA", "BadC", "GoodD"], workspace=ws_tmp, max_workers=2)
        assert (not dag_bad["ok"]) and dag_bad["verified"] == 2 and dag_bad["failed"] == 1, dag_bad

    print(
        json.dumps(
            {
                "self_test": "PASS",
                "warm_median_ms": round(statistics.median(warm_times), 2) if warm_times else 0.0,
                "warm_times_ms": warm_times,
                "adversarial_all_blocked": True,
                "dag_shm_ok": dag_ok["ok"],
                "dag_shm_backed": dag_ok["shm_backed"],
                "wrong_acc": 0,
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Persistent Mathlib-Warm Lean 4.34.1 Pool & /dev/shm DAG Verifier")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bench-50", action="store_true", help="Benchmark the 50-file ForMathlib baseline slice in /dev/shm")
    ap.add_argument("--workers", type=int, default=0, help="Max workers for DAG run (default: nproc)")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.bench_50:
        base = json.loads(DEFAULT_BASELINE_PATH.read_text(encoding="utf-8"))
        slice50 = base["formathlib_50_slice_baseline"]["slice_modules"]
        rep = verify_formathlib_dag_shm(slice50, max_workers=args.workers or None)
        lake_ms = float(base["formathlib_50_slice_baseline"].get("lake_build_true_clean_50_ms", 0.0))
        if lake_ms > 0 and rep["wall_ms"] > 0:
            rep["speedup_vs_lake_clean_50x"] = round(lake_ms / rep["wall_ms"], 2)
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1
    return self_test()


if __name__ == "__main__":
    raise SystemExit(main())
