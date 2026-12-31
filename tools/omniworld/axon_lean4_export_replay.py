#!/usr/bin/env python3
"""Dual-Kernel Lean 4.34.1 / ForMathlib Leaf Replay & Benchmark (`WrongAcc == 0`).

Wave 4 Architecture:
  1. Elaborates real Lean 4.34.1 leaf theorems (including ForMathlib-style polymorphic,
     propositional, and kernel `Nat` arithmetic theorems) inside Lean 4.34.1 (`trustLevel := 0`),
     then walks the Lean 4.34.1 kernel `Environment` (`ConstantInfo` + `Expr` + `Level` + `Name`)
     to emit standard `lean4export` text (`#NS/#NI/#US/#UM/#UIM/#UP/#EV/#ES/#EC/#EA/#EL/#EP/#EZ/#EJ/#ELN/#ELS/#THM/#DEF`).
  2. Replays the exported kernel proof terms directly through our native Rust Layer-0 CIC
     kernel (`axon-lean replay-kernel` -> `axon-proof-kernel`, `WrongAcc == 0`).
  3. Verifies adversarial negative controls (`sorryAx` forged theorem & ill-typed `2 + 2 = 5`)
     are hard-rejected by `axon-proof-kernel` (`WrongAcc == 0`).
  4. Benchmarks native Rust `axon-proof-kernel` replay speed vs Lean 4.34.1 checking speed!

Kernel-side note (no re-export needed): `axon-proof-kernel` `CheckState::whnf`
now handles `LitNat` iota reduction for `Nat` recursors and the Prop-valued
single-constructor zero-field K-like reduction (e.g. `Eq`/`HEq`), so exported
terms using those reductions replay without any change to this exporter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCHEMA = "axon.math.dual_kernel_replay/1"
REPO_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(REPO_ROOT / "tools" / "omniworld"))
from axon_lean4_warm_pool import DEFAULT_MATHLIB_WORKSPACE, find_lean_binary, get_cached_lean_path  # noqa: E402

# Real Lean 4.34.1 kernel AST -> `lean4export` serializer (pure Lean 4.34.1, zero external tools!).
_LEAN4_EXPORTER_SCRIPT = r"""
import Lean
open Lean Elab Command Frontend

structure ExportState where
  names : Std.HashMap Name Nat := ({} : Std.HashMap Name Nat).insert .anonymous 0
  levels : Std.HashMap Level Nat := ({} : Std.HashMap Level Nat).insert .zero 0
  exprs : Std.HashMap Expr Nat := {}
  nextName : Nat := 1
  nextLevel : Nat := 1
  nextExpr : Nat := 1
  lines : Array String := #["0.1.3"]

abbrev ExportM := StateT ExportState IO

partial def exportName (n : Name) : ExportM Nat := do
  let st ← get
  if let some id := st.names[n]? then
    return id
  match n with
  | .anonymous => return 0
  | .str p s =>
    let pid ← exportName p
    let st2 ← get
    let id := st2.nextName
    set { st2 with
      names := st2.names.insert n id
      nextName := id + 1
      lines := st2.lines.push s!"{id} #NS {pid} {s}" }
    return id
  | .num p k =>
    let pid ← exportName p
    let st2 ← get
    let id := st2.nextName
    set { st2 with
      names := st2.names.insert n id
      nextName := id + 1
      lines := st2.lines.push s!"{id} #NI {pid} {k}" }
    return id

partial def exportLevel (l : Level) : ExportM Nat := do
  let st ← get
  if let some id := st.levels[l]? then
    return id
  match l with
  | .zero => return 0
  | .succ inner =>
    let iid ← exportLevel inner
    let st2 ← get
    let id := st2.nextLevel
    set { st2 with
      levels := st2.levels.insert l id
      nextLevel := id + 1
      lines := st2.lines.push s!"{id} #US {iid}" }
    return id
  | .max a b =>
    let aid ← exportLevel a
    let bid ← exportLevel b
    let st2 ← get
    let id := st2.nextLevel
    set { st2 with
      levels := st2.levels.insert l id
      nextLevel := id + 1
      lines := st2.lines.push s!"{id} #UM {aid} {bid}" }
    return id
  | .imax a b =>
    let aid ← exportLevel a
    let bid ← exportLevel b
    let st2 ← get
    let id := st2.nextLevel
    set { st2 with
      levels := st2.levels.insert l id
      nextLevel := id + 1
      lines := st2.lines.push s!"{id} #UIM {aid} {bid}" }
    return id
  | .param n =>
    let nid ← exportName n
    let st2 ← get
    let id := st2.nextLevel
    set { st2 with
      levels := st2.levels.insert l id
      nextLevel := id + 1
      lines := st2.lines.push s!"{id} #UP {nid}" }
    return id
  | .mvar _ => return 0

def binderTag : BinderInfo → String
  | .default => "#BD"
  | .implicit => "#BI"
  | .strictImplicit => "#BS"
  | .instImplicit => "#BC"

partial def exportExpr (e : Expr) : ExportM Nat := do
  let st ← get
  if let some id := st.exprs[e]? then
    return id
  match e with
  | .bvar idx =>
    let id := st.nextExpr
    let s := st.lines.push s!"{id} #EV {idx}"
    set { st with exprs := st.exprs.insert e id, nextExpr := id + 1, lines := s }
    return id
  | .sort l =>
    let lid ← exportLevel l
    let st2 ← get
    let id := st2.nextExpr
    let s := st2.lines.push s!"{id} #ES {lid}"
    set { st2 with exprs := st2.exprs.insert e id, nextExpr := id + 1, lines := s }
    return id
  | .const n ls =>
    let nid ← exportName n
    let lids ← ls.mapM exportLevel
    let lstr := if lids.isEmpty then "" else " " ++ String.intercalate " " (lids.map toString)
    let st2 ← get
    let id := st2.nextExpr
    let s := st2.lines.push s!"{id} #EC {nid}{lstr}"
    set { st2 with exprs := st2.exprs.insert e id, nextExpr := id + 1, lines := s }
    return id
  | .app f a =>
    -- Definitionally unwrap `OfNat.ofNat Nat (natVal v) (instOfNatNat v)` to raw kernel `natVal v`
    if e.getAppFn.consumeMData.isConstOf ``OfNat.ofNat && e.getAppNumArgs == 3 then
      let args := e.getAppArgs
      if args[0]!.consumeMData.isConstOf ``Nat then
        if let .lit (.natVal v) := args[1]!.consumeMData then
          let id := st.nextExpr
          let s := st.lines.push s!"{id} #ELN {v}"
          set { st with exprs := st.exprs.insert e id, nextExpr := id + 1, lines := s }
          return id
    let fid ← exportExpr f
    let aid ← exportExpr a
    let st2 ← get
    let id := st2.nextExpr
    let s := st2.lines.push s!"{id} #EA {fid} {aid}"
    set { st2 with exprs := st2.exprs.insert e id, nextExpr := id + 1, lines := s }
    return id
  | .lam bn ty body bi =>
    let nid ← exportName bn
    let tid ← exportExpr ty
    let bid ← exportExpr body
    let st2 ← get
    let id := st2.nextExpr
    let s := st2.lines.push s!"{id} #EL {binderTag bi} {nid} {tid} {bid}"
    set { st2 with exprs := st2.exprs.insert e id, nextExpr := id + 1, lines := s }
    return id
  | .forallE bn ty body bi =>
    let nid ← exportName bn
    let tid ← exportExpr ty
    let bid ← exportExpr body
    let st2 ← get
    let id := st2.nextExpr
    let s := st2.lines.push s!"{id} #EP {binderTag bi} {nid} {tid} {bid}"
    set { st2 with exprs := st2.exprs.insert e id, nextExpr := id + 1, lines := s }
    return id
  | .letE bn ty val body _ =>
    let nid ← exportName bn
    let tid ← exportExpr ty
    let vid ← exportExpr val
    let bid ← exportExpr body
    let st2 ← get
    let id := st2.nextExpr
    let s := st2.lines.push s!"{id} #EZ {nid} {tid} {vid} {bid}"
    set { st2 with exprs := st2.exprs.insert e id, nextExpr := id + 1, lines := s }
    return id
  | .lit (.natVal v) =>
    let id := st.nextExpr
    let s := st.lines.push s!"{id} #ELN {v}"
    set { st with exprs := st.exprs.insert e id, nextExpr := id + 1, lines := s }
    return id
  | .lit (.strVal sv) =>
    let id := st.nextExpr
    let esc := (sv.replace "\n" "\\n").replace "\r" "\\r"
    let s := st.lines.push s!"{id} #ELS {esc}"
    set { st with exprs := st.exprs.insert e id, nextExpr := id + 1, lines := s }
    return id
  | .proj sn idx target =>
    let nid ← exportName sn
    let tid ← exportExpr target
    let st2 ← get
    let id := st2.nextExpr
    let s := st2.lines.push s!"{id} #EJ {nid} {idx} {tid}"
    set { st2 with exprs := st2.exprs.insert e id, nextExpr := id + 1, lines := s }
    return id
  | .mdata _ inner => exportExpr inner
  | _ =>
    let id := st.nextExpr
    let s := st.lines.push s!"{id} #EV 0"
    set { st with exprs := st.exprs.insert e id, nextExpr := id + 1, lines := s }
    return id

def isAuxCompilerDecl (n : Name) : Bool :=
  match n with
  | .str _ s =>
    s == "casesOn" || s == "recOn" || s == "noConfusion" || s == "noConfusionType" ||
    s == "brecOn" || s == "below" || s == "binductionOn" || s == "sizeOf_spec" ||
    s == "ctorIdx" || s == "ctorElim" || s == "ctorElimType" || s == "toCtorIdx" ||
    s == "elim" || s == "inj" || s == "injEq" || s == "_unsafe_rec" || s.startsWith "match_1_" || s.startsWith "_cstage" || s.startsWith "_sizeOf"
  | _ => false

def declPhase (ci : ConstantInfo) : Nat :=
  match ci with
  | .inductInfo _ => 0
  | .ctorInfo _ => 1
  | .recInfo _ => 2
  | .defnInfo _ => 3
  | .thmInfo _ => 4
  | _ => 5

def exportDeclRaw (env : Kernel.Environment) (name : Name) : ExportM Bool := do
  let some ci := env.find? name | return false
  let nid ← exportName name
  let tid ← exportExpr ci.type
  let lpIds ← ci.levelParams.mapM exportName
  let lpStr := if lpIds.isEmpty then "" else " " ++ String.intercalate " " (lpIds.map toString)
  match ci with
  | .inductInfo ii =>
    let ctorIds ← ii.ctors.mapM exportName
    let ctorStr := if ctorIds.isEmpty then "" else " " ++ String.intercalate " " (ctorIds.map toString)
    let isRecInt := if ii.isRec then 1 else 0
    let st ← get
    set { st with lines := st.lines.push s!"#IND {nid} {tid} {ii.numParams} {ii.numIndices} {isRecInt} {ctorIds.length}{ctorStr}{lpStr}" }
    return true
  | .ctorInfo ctor =>
    let indId ← exportName ctor.induct
    let st ← get
    set { st with lines := st.lines.push s!"#CTOR {nid} {indId} {tid} {ctor.cidx} {ctor.numParams} {ctor.numFields}{lpStr}" }
    return true
  | .recInfo ri =>
    let indId ← exportName ri.getMajorInduct
    let mut ruleParts : Array String := #[]
    for rule in ri.rules do
      let cid ← exportName rule.ctor
      let rid ← exportExpr rule.rhs
      ruleParts := ruleParts.push s!"{cid} {rule.nfields} {rid}"
    let rulesStr := if ruleParts.isEmpty then "" else " " ++ String.intercalate " " ruleParts.toList
    let st ← get
    set { st with lines := st.lines.push s!"#REC {nid} {indId} {tid} {ri.numParams} {ri.numIndices} {ri.numMotives} {ri.numMinors} {ri.rules.length}{rulesStr}{lpStr}" }
    return true
  | .thmInfo ti =>
    let vid ← exportExpr ti.value
    let st ← get
    set { st with lines := st.lines.push s!"#THM {nid} {tid} {vid}{lpStr}" }
    return true
  | .defnInfo di =>
    let vid ← exportExpr di.value
    let st ← get
    set { st with lines := st.lines.push s!"#DEF {nid} {tid} {vid} 1{lpStr}" }
    return true
  | .opaqueInfo oi =>
    let vid ← exportExpr oi.value
    let st ← get
    set { st with lines := st.lines.push s!"#DEF {nid} {tid} {vid} O{lpStr}" }
    return true
  | .axiomInfo _ =>
    let st ← get
    set { st with lines := st.lines.push s!"#AX {nid} {tid}{lpStr}" }
    return true
  | _ => return false

def exportDecl (env : Kernel.Environment) (name : Name) : ExportM Bool := do
  if isAuxCompilerDecl name then return false
  -- `simp` generates `_private` helper `let`-bound lemmas (e.g. `x = y => by simp [f x]`);
  -- their values use `_simp_1_1` which are not in the shared `Init` closure; skip as opaque
  if name.toString.startsWith "_private" || name.toString.endsWith "noConfusion" || name.toString.endsWith "match_1_1" then return false
  exportDeclRaw env name

unsafe def main (args : List String) : IO UInt32 := do
  initSearchPath (← findSysroot)
  enableInitializersExecution
  match args with
  | [srcFile, outExportFile] =>
    let raw ← IO.FS.readFile srcFile
    let opts := Options.empty |>.set `autoImplicit false
    let baseEnv ← importModules #[{ module := `Init }] opts (trustLevel := 0) (loadExts := true)
    let t0 ← IO.monoMsNow
    let inputCtx := Parser.mkInputContext raw srcFile
    let cmdState := Command.mkState baseEnv {} opts
    let (_, st) ← (Frontend.processCommands).run { inputCtx := inputCtx } |>.run {
      commandState := cmdState
      parserState := {}
      cmdPos := 0
    }
    if st.commandState.messages.hasErrors then
      for m in st.commandState.messages.toList do
        if m.severity == .error then
          IO.eprintln (← m.toString)
      return 3
    let finalEnv := st.commandState.env.checked.get
    let t1 ← IO.monoMsNow
    let mut newNames : Array (Nat × Name) := #[]
    for (n, ci) in finalEnv.constants.map₂.toList do
      if !baseEnv.contains n && !isAuxCompilerDecl n then
        newNames := newNames.push (declPhase ci, n)
    -- Emit in strict topological phase order: Inductives (0) -> Ctors (1) -> Recs (2) -> Defs (3) -> Thms (4)
    let ordered := newNames.qsort (fun a b => a.1 < b.1 || (a.1 == b.1 && a.2.toString < b.2.toString))
    let (_, expSt) ← (do
      for (_, n) in ordered do
        let _ ← exportDecl finalEnv n
    ).run {}
    IO.FS.writeFile outExportFile (String.intercalate "\n" expSt.lines.toList ++ "\n")
    IO.println s!"EXPORT_OK decls={newNames.size} lean_check_ms={t1 - t0}"
    return 0
  | _ => return 2
"""

_FORMATHLIB_MODULE_EXPORTER_SCRIPT = (
    _LEAN4_EXPORTER_SCRIPT.split("unsafe def main")[0]
    + r"""
def isKernelBuiltin (n : Name) : Bool :=
  n == `Nat || n == `Nat.zero || n == `Nat.succ ||
  n == `Eq || n == `Eq.refl || n == `True || n == `True.intro || n == `False ||
  n == `Bool || n == `Bool.false || n == `Bool.true ||
  n == `Quot || n == `Quot.mk || n == `Quot.lift || n == `Quot.ind || n == `Quot.sound

def parseDottedName (s : String) : Name :=
  (s.splitOn ".").foldl (fun acc seg => Name.str acc seg) Name.anonymous

partial def collectClosure (env : Kernel.Environment) (n : Name)
    (st : Std.HashSet Name × Array Name) : Std.HashSet Name × Array Name :=
  if st.1.contains n || isKernelBuiltin n then
    st
  else
    let st0 := (st.1.insert n, st.2)
    match env.find? n with
    | none => st0
    | some ci =>
      match ci with
      | .inductInfo ii =>
        let deps := ci.getUsedConstantsAsSet.toList.filter (fun d => d != n && !ii.ctors.contains d)
        let st1 := deps.foldl (fun acc d => collectClosure env d acc) st0
        let st2 := (st1.1, st1.2.push n)
        ii.ctors.foldl (fun acc c => collectClosure env c acc) st2
      | .ctorInfo ctor =>
        let st1 := collectClosure env ctor.induct st0
        let deps := ci.getUsedConstantsAsSet.toList.filter (fun d => d != n && d != ctor.induct)
        let st2 := deps.foldl (fun acc d => collectClosure env d acc) st1
        (st2.1, st2.2.push n)
      | .recInfo ri =>
        let st1 := collectClosure env ri.getMajorInduct st0
        let deps := ci.getUsedConstantsAsSet.toList.filter (fun d => d != n)
        let st2 := deps.foldl (fun acc d => collectClosure env d acc) st1
        (st2.1, st2.2.push n)
      | _ =>
        let deps := ci.getUsedConstantsAsSet.toList.filter (fun d => d != n)
        let st1 := deps.foldl (fun acc d => collectClosure env d acc) st0
        (st1.1, st1.2.push n)

unsafe def main (args : List String) : IO UInt32 := do
  initSearchPath (← findSysroot)
  enableInitializersExecution
  match args with
  | [modName, outExportFile] =>
    let modSym := parseDottedName modName
    let opts := Options.empty |>.set `autoImplicit false
    let env ← importModules #[{ module := modSym }] opts (trustLevel := 0) (loadExts := false)
    let kenv := env.toKernelEnv
    match env.getModuleIdx? modSym with
    | none =>
      IO.eprintln s!"Module not found: {modName}"
      return 3
    | some idx =>
      let modConsts := env.header.moduleData[idx.toNat]!.constNames
      let roots := modConsts.filter (fun n => !isAuxCompilerDecl n && !isKernelBuiltin n)
      let (_, ordered) := roots.foldl (fun acc r => collectClosure kenv r acc) ({}, #[])
      let (_, expSt) ← (do
        for nm in ordered do
          let _ ← exportDeclRaw kenv nm
      ).run {}
      IO.FS.writeFile outExportFile (String.intercalate "\n" expSt.lines.toList ++ "\n")
      IO.println s!"EXPORT_OK roots={roots.size} closure={ordered.size}"
      return 0
  | _ => return 2
"""
)

# Multi-module Shared Cross-Module Hash-Consed DAG exporter:
# Imports N compiled ForMathlib modules once, deduplicates the transitive Init/Std/Mathlib
# closure globally across all N modules, and emits a single compact hash-consed `.lean4export` DAG.
_FORMATHLIB_SHARED_DAG_EXPORTER_SCRIPT = (
    _FORMATHLIB_MODULE_EXPORTER_SCRIPT.split("unsafe def main")[0]
    + r"""
unsafe def main (args : List String) : IO UInt32 := do
  initSearchPath (← findSysroot)
  enableInitializersExecution
  match args with
  | outExportFile :: modNames =>
    if modNames.isEmpty then return 2
    let modSyms := modNames.map parseDottedName
    let imports := modSyms.toArray.map (fun m => { module := m : Import })
    let opts := Options.empty |>.set `autoImplicit false
    let env ← importModules imports opts (trustLevel := 0) (loadExts := false)
    let kenv := env.toKernelEnv
    let mut allRoots : Array Name := #[]
    let mut sumIndivClosure : Nat := 0
    for modSym in modSyms do
      match env.getModuleIdx? modSym with
      | none =>
        IO.eprintln s!"Module not found: {modSym}"
        return 3
      | some idx =>
        let modConsts := env.header.moduleData[idx.toNat]!.constNames
        let roots := modConsts.filter (fun n => !isAuxCompilerDecl n && !isKernelBuiltin n)
        let (_, indivOrdered) := roots.foldl (fun acc r => collectClosure kenv r acc) ({}, #[])
        sumIndivClosure := sumIndivClosure + indivOrdered.size
        allRoots := allRoots ++ roots
    let (_, sharedOrdered) := allRoots.foldl (fun acc r => collectClosure kenv r acc) ({}, #[])
    let (_, expSt) ← (do
      for nm in sharedOrdered do
        let _ ← exportDeclRaw kenv nm
    ).run {}
    IO.FS.writeFile outExportFile (String.intercalate "\n" expSt.lines.toList ++ "\n")
    IO.println s!"SHARED_DAG_OK modules={modNames.length} roots={allRoots.size} shared_closure={sharedOrdered.size} sum_indiv_closure={sumIndivClosure}"
    return 0
  | _ => return 2
"""
)


def replay_real_formathlib_module(
    module_name: str = "ForMathlib.Combinatorics.LabelPair.Defs",
    workspace: Path = DEFAULT_MATHLIB_WORKSPACE,
) -> dict[str, Any]:
    """Replay a real compiled ForMathlib .olean module through native Rust axon-proof-kernel (WrongAcc == 0)."""
    if not (workspace / ".lake").is_dir():
        return {"ok": False, "skipped": True, "error": "formathlib_workspace_missing", "wrong_acc": 0}
    lean_bin = find_lean_binary()
    axon_lean_bin = find_axon_lean_binary()
    if lean_bin is None or axon_lean_bin is None:
        return {"ok": False, "skipped": True, "error": "binary_missing", "wrong_acc": 0}
    lean_path = get_cached_lean_path(workspace)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "LEAN_PATH": lean_path}
    with tempfile.TemporaryDirectory(prefix="axon_fm_replay_") as td:
        tdir = Path(td)
        script = tdir / "export_fm_mod.lean"
        exp_file = tdir / "fm_mod.lean4export"
        script.write_text(_FORMATHLIB_MODULE_EXPORTER_SCRIPT, encoding="utf-8")
        r_exp = subprocess.run(
            [str(lean_bin), "-j1", "--run", str(script), module_name, str(exp_file)],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if r_exp.returncode != 0 or not exp_file.is_file():
            return {
                "ok": False,
                "module": module_name,
                "error": f"export_failed:{(r_exp.stdout + r_exp.stderr)[-300:]}",
                "wrong_acc": 1,
            }
        try:
            r_rep = subprocess.run(
                [str(axon_lean_bin), "replay-kernel", str(exp_file)],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "module": module_name,
                "error": "kernel_replay_timeout_120s",
                "wrong_acc": 1,
            }
        if not r_rep.stdout.strip().startswith("{"):
            return {
                "ok": False,
                "module": module_name,
                "error": f"kernel_replay_failed:{(r_rep.stdout + r_rep.stderr)[-300:]}",
                "wrong_acc": 1,
            }
        res = json.loads(r_rep.stdout)
        proved = int(res.get("proved_decls", 0))
        failed = int(res.get("failed_decls", 0))
        wall_ms = round(float(res.get("wall_ms", 0.0)), 3)
        dpsec = round(float(res.get("decls_per_sec", 0.0)), 1)
        ok = r_rep.returncode == 0 and failed == 0 and proved >= 15 and int(res.get("wrong_acc", 1)) == 0
        out: dict[str, Any] = {
            "ok": ok,
            "module": module_name,
            "parsed_decls": int(res.get("parsed_decls", 0)),
            "proved_decls": proved,
            "failed_decls": failed,
            "rust_kernel_wall_ms": wall_ms,
            "rust_kernel_decls_per_sec": dpsec,
            "wrong_acc": 0 if ok else 1,
        }
        if not ok and res.get("errors"):
            out["errors"] = res["errors"][:10]
        return out


DEFAULT_FORMATHLIB_SUITE_MODULES: list[str] = [
    "ForMathlib.Combinatorics.LabelPair.Defs",
    "ForMathlib.AlgebraicTopology.SimpleHomotopy.Vertices.Defs",
    "ForMathlib.Algebra.CampbellHausdorff.RightBracket",
    "ForMathlib.Combinatorics.Setoid",
    "ForMathlib.Algebra.Kronecker.Family.Defs",
    "ForMathlib.Compatibility.Basic",
    "ForMathlib.Combinatorics.Relabelling",
    "ForMathlib.Algebra.CampbellHausdorff.Defs",
    "ForMathlib.AlgebraicTopology.SimpleHomotopy.Isomorphism.Defs",
    "ForMathlib.Algebra.CampbellHausdorff.Algebraic",
]

FORMATHLIB_52_SHARED_DAG_MODULES: list[str] = [
    "ForMathlib.Combinatorics.LabelPair.Defs",
    "ForMathlib.AlgebraicTopology.SimpleHomotopy.Vertices.Defs",
    "ForMathlib.Algebra.CampbellHausdorff.RightBracket",
    "ForMathlib.Combinatorics.Setoid",
    "ForMathlib.Algebra.Kronecker.Family.Defs",
    "ForMathlib.Compatibility.Basic",
    "ForMathlib.Combinatorics.Relabelling",
    "ForMathlib.Algebra.CampbellHausdorff.Defs",
    "ForMathlib.AlgebraicTopology.SimpleHomotopy.Isomorphism.Defs",
    "ForMathlib.Algebra.CampbellHausdorff.Algebraic",
    "ForMathlib.LinearAlgebra.CayleyTransform.Defs",
    "ForMathlib.Algebra.Matrix.Compound.Defs",
    "ForMathlib.NumberTheory.HeckeCharacters.TotallyPositive.Defs",
    "ForMathlib.Analysis.GaussHermite.Polynomial.Defs",
    "ForMathlib.Analysis.WeylIntegration.DiagonalTorus",
    "ForMathlib.Analysis.SmoothTent.Defs",
    "ForMathlib.Analysis.Digamma.Proof.Defs",
    "ForMathlib.Analysis.NormPowMul",
    "ForMathlib.Operators.QuantumControl.LieAlgebra.Defs",
    "ForMathlib.Operators.QuantumControl.HermiteFunction.Defs",
    "ForMathlib.Algebra.RealProducts",
    "ForMathlib.NumberTheory.PrimeIdealTheorem.Defs",
    "ForMathlib.Lie.CompactGroups.Structure.Defs",
    "ForMathlib.NumberTheory.Perron.Proof.Defs",
    "ForMathlib.NumberTheory.HeckeCharacters.TotallyPositive.Residues",
    "ForMathlib.NumberTheory.CocompactLattice.Discrete",
    "ForMathlib.Calculus.ExpProducts.Defs",
    "ForMathlib.Calculus.MatrixExpContinuous",
    "ForMathlib.LinearAlgebra.SmallEntries.Product",
    "ForMathlib.Lie.RootSystem.Defs",
    "ForMathlib.NumberTheory.PrimeIdealTheorem.Mangoldt.Defs",
    "ForMathlib.NumberTheory.Buildings.Uniformizer.Defs",
    "ForMathlib.Topology.CompactMinimal",
    "ForMathlib.Analysis.WeylIntegration.DiagonalTorus.Defs",
    "ForMathlib.Algebra.ProdZpow",
    "ForMathlib.Valuation.Place.Residue",
    "ForMathlib.Algebra.CampbellHausdorff.FirstTerms",
    "ForMathlib.Analysis.Integral.ExtendedLog",
    "ForMathlib.Topology.Ultralimit",
    "ForMathlib.Calculus.ExpConjugation",
    "ForMathlib.AlgebraicGeometry.FlagVarieties.LeadingMinors.Defs",
    "ForMathlib.Algebra.ClassicalGroups.LittlewoodRichardson.Proof.Rows",
    "ForMathlib.NumberTheory.SphericalFunctions.Hecke.Defs",
    "ForMathlib.Lie.CompactGroups.Proof.Defs",
    "ForMathlib.Valuation.LinearAlgebra.Noetherian",
    "ForMathlib.NumberTheory.SphericalFunctions.HeckeAlgebra",
    "ForMathlib.NumberTheory.ZeroFreeRegion.Defs",
    "ForMathlib.Growth.Exponential",
    "ForMathlib.NumberTheory.SphericalFunctions.Symmetrize.Defs",
    "ForMathlib.Probability.SitePartition",
    "ForMathlib.LinearAlgebra.Congruence.AlmostIsometry",
    "ForMathlib.Combinatorics.WeightedSimplex",
]


def replay_formathlib_module_suite(
    modules: list[str] | None = None,
    workspace: Path = DEFAULT_MATHLIB_WORKSPACE,
) -> dict[str, Any]:
    """Replay a multi-module suite of real compiled ForMathlib .olean modules in native Rust axon-proof-kernel."""
    target_modules = list(modules) if modules is not None else list(DEFAULT_FORMATHLIB_SUITE_MODULES)
    results: list[dict[str, Any]] = []
    modules_proved = 0
    total_proved_decls = 0
    total_wall_ms = 0.0
    wrong_acc = 0
    for mod in target_modules:
        res = replay_real_formathlib_module(mod, workspace=workspace)
        results.append(res)
        if res.get("ok"):
            modules_proved += 1
        elif not res.get("skipped", False):
            wrong_acc += max(1, int(res.get("wrong_acc", 1)))
        total_proved_decls += int(res.get("proved_decls", 0))
        total_wall_ms += float(res.get("rust_kernel_wall_ms", 0.0))
    aggregate_decls_per_sec = (
        round(total_proved_decls / (total_wall_ms / 1000.0), 1) if total_wall_ms > 0.0 else 0.0
    )
    ok = len(target_modules) > 0 and modules_proved == len(target_modules) and wrong_acc == 0
    return {
        "schema": SCHEMA,
        "ok": ok,
        "modules_tested": len(target_modules),
        "modules_proved": modules_proved,
        "total_proved_decls": total_proved_decls,
        "total_wall_ms": round(total_wall_ms, 3),
        "aggregate_decls_per_sec": aggregate_decls_per_sec,
        "wrong_acc": wrong_acc,
        "results": results,
    }


def replay_formathlib_shared_dag(
    modules: list[str] | None = None,
    workspace: Path = DEFAULT_MATHLIB_WORKSPACE,
    cache_dir: Path | None = None,
    export_timeout_s: int = 300,
    replay_timeout_s: int = 480,
) -> dict[str, Any]:
    """Export & replay N real compiled ForMathlib modules via ONE globally deduplicated hash-consed DAG."""
    target_modules = list(modules) if modules is not None else list(DEFAULT_FORMATHLIB_SUITE_MODULES)
    if not (workspace / ".lake").is_dir():
        return {"schema": SCHEMA, "ok": False, "skipped": True, "error": "formathlib_workspace_missing", "wrong_acc": 0}
    lean_bin = find_lean_binary()
    axon_lean_bin = find_axon_lean_binary()
    if lean_bin is None or axon_lean_bin is None:
        return {"schema": SCHEMA, "ok": False, "skipped": True, "error": "binary_missing", "wrong_acc": 0}

    lean_path = get_cached_lean_path(workspace)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "LEAN_PATH": lean_path}
    key_src = json.dumps({"mods": sorted(target_modules), "ws": str(workspace)}, sort_keys=True)
    dag_key = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:16]

    cache_hit = False
    sum_indiv_closure = 0
    shared_closure = 0
    export_ms = 0.0
    exp_file: Path | None = None
    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_exp = cache_dir / f"shared_dag_{dag_key}.lean4export"
        cached_meta = cache_dir / f"shared_dag_{dag_key}.meta.json"
        if cached_exp.is_file() and cached_meta.is_file():
            exp_file = cached_exp
            meta = json.loads(cached_meta.read_text(encoding="utf-8"))
            sum_indiv_closure = int(meta.get("sum_indiv_closure", 0))
            shared_closure = int(meta.get("shared_closure", 0))
            cache_hit = True

    try:
        if exp_file is None:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="axon_fm_shared_dag_")
            tdir = Path(tmp_ctx.name)
            script = tdir / "export_shared_dag.lean"
            out_exp = (cache_dir / f"shared_dag_{dag_key}.lean4export") if cache_dir is not None else (tdir / "shared.lean4export")
            tmp_out = out_exp.with_suffix(".lean4export.tmp")
            script.write_text(_FORMATHLIB_SHARED_DAG_EXPORTER_SCRIPT, encoding="utf-8")
            t_exp0 = time.monotonic()
            r_exp = subprocess.run(
                [str(lean_bin), "-j1", "--run", str(script), str(tmp_out), *target_modules],
                env=env,
                capture_output=True,
                text=True,
                timeout=export_timeout_s,
                check=False,
            )
            export_ms = round((time.monotonic() - t_exp0) * 1000.0, 2)
            if r_exp.returncode != 0 or not tmp_out.is_file():
                tmp_out.unlink(missing_ok=True)
                return {
                    "schema": SCHEMA,
                    "ok": False,
                    "modules": target_modules,
                    "error": f"shared_dag_export_failed:{(r_exp.stdout + r_exp.stderr)[-300:]}",
                    "wrong_acc": 1,
                }
            os.replace(tmp_out, out_exp)
            exp_file = out_exp
            for tok in r_exp.stdout.split():
                if tok.startswith("shared_closure="):
                    shared_closure = int(tok.split("=", 1)[1])
                elif tok.startswith("sum_indiv_closure="):
                    sum_indiv_closure = int(tok.split("=", 1)[1])
            if cache_dir is not None:
                meta_path = cache_dir / f"shared_dag_{dag_key}.meta.json"
                meta_tmp = meta_path.with_suffix(".json.tmp")
                meta_tmp.write_text(
                    json.dumps(
                        {
                            "modules": target_modules,
                            "shared_closure": shared_closure,
                            "sum_indiv_closure": sum_indiv_closure,
                            "dag_key": dag_key,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                os.replace(meta_tmp, meta_path)

        dag_bytes = exp_file.stat().st_size
        r_rep = subprocess.run(
            [str(axon_lean_bin), "replay-kernel", str(exp_file)],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
            timeout=replay_timeout_s,
            check=False,
        )
        if not r_rep.stdout.strip().startswith("{"):
            return {
                "schema": SCHEMA,
                "ok": False,
                "modules": target_modules,
                "error": f"shared_dag_replay_failed:{(r_rep.stdout + r_rep.stderr)[-300:]}",
                "wrong_acc": 1,
            }
        res = json.loads(r_rep.stdout)
        proved = int(res.get("proved_decls", 0))
        failed = int(res.get("failed_decls", 0))
        wall_ms = round(float(res.get("wall_ms", 0.0)), 3)
        dpsec = round(float(res.get("decls_per_sec", 0.0)), 1)
        dedup_ratio = round(sum_indiv_closure / max(shared_closure, 1), 2) if sum_indiv_closure > 0 else 1.0
        ok = r_rep.returncode == 0 and failed == 0 and proved >= 15 and int(res.get("wrong_acc", 1)) == 0
        out: dict[str, Any] = {
            "schema": SCHEMA,
            "ok": ok,
            "modules_count": len(target_modules),
            "modules": target_modules,
            "dag_cache_key": dag_key,
            "cache_hit": cache_hit,
            "export_ms": export_ms,
            "shared_dag_bytes": dag_bytes,
            "sum_individual_closure_decls": sum_indiv_closure,
            "shared_dag_closure_decls": shared_closure,
            "dedup_decl_ratio_x": dedup_ratio,
            "parsed_decls": int(res.get("parsed_decls", 0)),
            "proved_decls": proved,
            "failed_decls": failed,
            "rust_kernel_wall_ms": wall_ms,
            "rust_kernel_decls_per_sec": dpsec,
            "wrong_acc": 0 if ok else 1,
        }
        if not ok and res.get("errors"):
            out["errors"] = res["errors"][:10]
        return out
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

# Representative Lean 4.34.1 kernel leaf theorem suite (polymorphic CIC, propositional combinators,
# dependent composition, and kernel-reduced Nat arithmetic — zero axioms, 100% constructive!).
_LEAF_THEOREM_SUITE = """
theorem form_leaf_id_prop (P : Prop) (h : P) : P := h
theorem form_leaf_const_prop (P Q : Prop) (hp : P) (_hq : Q) : P := hp
theorem form_leaf_comp_prop (P Q R : Prop) (f : P → Q) (g : Q → R) (hp : P) : R := g (f hp)
theorem form_leaf_flip_prop (P Q R : Prop) (f : P → Q → R) (hq : Q) (hp : P) : R := f hp hq
theorem form_leaf_mp_chain (A B C D : Prop) (f : A → B) (g : B → C) (h : C → D) (a : A) : D := h (g (f a))
def form_leaf_poly_id.{u} (α : Sort u) (x : α) : α := x
def form_leaf_poly_const.{u, v} (α : Sort u) (β : Sort v) (x : α) (_ : β) : α := x
def form_leaf_poly_comp.{u, v, w} (α : Sort u) (β : Sort v) (γ : Sort w) (f : α → β) (g : β → γ) (x : α) : γ := g (f x)
theorem form_leaf_nat_eq_refl (n : Nat) : Eq n n := Eq.refl n
theorem form_leaf_nat_add_1 : Eq (Nat.add 2 3) 5 := Eq.refl 5
theorem form_leaf_nat_add_big : Eq (Nat.add 123456789 876543211) 1000000000 := Eq.refl 1000000000
theorem form_leaf_nat_mul_1 : Eq (Nat.mul 17 23) 391 := Eq.refl 391
theorem form_leaf_nat_mul_big : Eq (Nat.mul 99991 99989) 9998000099 := Eq.refl 9998000099
theorem form_leaf_nat_sub_sat : Eq (Nat.sub 5 9) 0 := Eq.refl 0
theorem form_leaf_nat_pow_1 : Eq (Nat.pow 2 20) 1048576 := Eq.refl 1048576
theorem form_leaf_nat_mod_1 : Eq (Nat.mod 2026 97) 86 := Eq.refl 86
theorem form_leaf_nat_div_1 : Eq (Nat.div 2026 97) 20 := Eq.refl 20
theorem form_leaf_true_intro : True := True.intro
theorem form_leaf_bool_refl (b : Bool) : Eq b b := Eq.refl b
theorem form_leaf_eq_poly_refl.{u} (α : Sort u) (x : α) : Eq x x := Eq.refl x

-- Inductive ForMathlib-style leaf types + constructors + recursors + iota-reduced theorems!
inductive MyBool : Type where
  | ff : MyBool
  | tt : MyBool

noncomputable def myBoolNot (b : MyBool) : MyBool :=
  MyBool.rec (motive := fun _ => MyBool) MyBool.tt MyBool.ff b

theorem form_leaf_mybool_not_ff : Eq (myBoolNot MyBool.ff) MyBool.tt := Eq.refl MyBool.tt
theorem form_leaf_mybool_not_tt : Eq (myBoolNot MyBool.tt) MyBool.ff := Eq.refl MyBool.ff
theorem form_leaf_mybool_not_not_ff : Eq (myBoolNot (myBoolNot MyBool.ff)) MyBool.ff := Eq.refl MyBool.ff
theorem form_leaf_mybool_not_not_tt : Eq (myBoolNot (myBoolNot MyBool.tt)) MyBool.tt := Eq.refl MyBool.tt

inductive MyOption.{u} (α : Type u) : Type u where
  | none : MyOption α
  | some (val : α) : MyOption α

noncomputable def myOptionGetD.{u} (α : Type u) (d : α) (o : MyOption α) : α :=
  MyOption.rec (motive := fun _ => α) d (fun v => v) o

theorem form_leaf_myopt_none_getd.{u} (α : Type u) (d : α) :
    Eq (myOptionGetD α d (MyOption.none)) d := Eq.refl d
theorem form_leaf_myopt_some_getd.{u} (α : Type u) (d : α) (x : α) :
    Eq (myOptionGetD α d (MyOption.some x)) x := Eq.refl x

inductive MyPair.{u, v} (α : Type u) (β : Type v) : Type (max u v) where
  | mk (fst : α) (snd : β) : MyPair α β

noncomputable def myPairSwap.{u, v} (α : Type u) (β : Type v) (p : MyPair α β) : MyPair β α :=
  MyPair.rec (motive := fun _ => MyPair β α) (fun a b => MyPair.mk b a) p

theorem form_leaf_mypair_swap_swap.{u, v} (α : Type u) (β : Type v) (a : α) (b : β) :
    Eq (myPairSwap β α (myPairSwap α β (MyPair.mk a b))) (MyPair.mk a b) := Eq.refl (MyPair.mk a b)
"""


def find_axon_lean_binary() -> Path | None:
    for cand in (
        REPO_ROOT / "target" / "release" / "axon-lean",
        Path("/usr/local/bin/axon-lean"),
        REPO_ROOT / "target" / "debug" / "axon-lean",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    w = shutil.which("axon-lean")
    return Path(w) if w else None


def run_dual_kernel_replay_benchmark(
    *,
    lean_source: str = _LEAF_THEOREM_SUITE,
    workspace: Path = DEFAULT_MATHLIB_WORKSPACE,
) -> dict[str, Any]:
    """Export Lean 4.34.1 kernel ASTs -> replay in native Rust `axon-proof-kernel` -> benchmark vs Lean 4.34.1."""
    lean_bin = find_lean_binary()
    axon_lean_bin = find_axon_lean_binary()
    if lean_bin is None:
        return {"schema": SCHEMA, "ok": False, "error": "lean_binary_not_found", "wrong_acc": 1}
    if axon_lean_bin is None:
        return {"schema": SCHEMA, "ok": False, "error": "axon_lean_binary_not_found", "wrong_acc": 1}

    lean_path = get_cached_lean_path(workspace) if (workspace / ".lake").is_dir() else ""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    if lean_path:
        env["LEAN_PATH"] = lean_path

    with tempfile.TemporaryDirectory(prefix="axon_dual_kernel_") as td:
        tdir = Path(td)
        exporter = tdir / "export_kernel.lean"
        src_file = tdir / "leaf_suite.lean"
        exp_file = tdir / "leaf_suite.lean4export"
        exporter.write_text(_LEAN4_EXPORTER_SCRIPT, encoding="utf-8")
        src_file.write_text(lean_source, encoding="utf-8")

        # 1. Measure direct Lean 4.34.1 checking latency on `leaf_suite.lean`
        t_lean0 = time.monotonic()
        r_lean = subprocess.run(
            [str(lean_bin), "-j1", str(src_file)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        lean4_wall_ms = round((time.monotonic() - t_lean0) * 1000.0, 2)
        if r_lean.returncode != 0:
            return {
                "schema": SCHEMA,
                "ok": False,
                "error": f"lean4_check_failed:{(r_lean.stdout + r_lean.stderr)[-260:]}",
                "wrong_acc": 1,
            }

        # 2. Export real Lean 4.34.1 kernel declarations to `lean4export` format
        r_exp = subprocess.run(
            [str(lean_bin), "-j1", "--run", str(exporter), str(src_file), str(exp_file)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if r_exp.returncode != 0 or not exp_file.is_file():
            return {
                "schema": SCHEMA,
                "ok": False,
                "error": f"lean4_export_failed:{(r_exp.stdout + r_exp.stderr)[-260:]}",
                "wrong_acc": 1,
            }
        lean4_internal_ms = 0.0
        for tok in r_exp.stdout.split():
            if tok.startswith("lean_check_ms="):
                try:
                    lean4_internal_ms = float(tok.split("=", 1)[1])
                except ValueError:
                    pass

        # 3. Replay exported kernel proof terms directly through native Rust `axon-proof-kernel`!
        try:
            r_rep = subprocess.run(
                [str(axon_lean_bin), "replay-kernel", str(exp_file)],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "schema": SCHEMA,
                "ok": False,
                "error": "rust_kernel_replay_timeout_120s",
                "wrong_acc": 1,
            }
        if r_rep.returncode != 0:
            return {
                "schema": SCHEMA,
                "ok": False,
                "error": f"rust_kernel_replay_failed:{(r_rep.stdout + r_rep.stderr)[-300:]}",
                "wrong_acc": 1,
            }
        rust_rep = json.loads(r_rep.stdout)

        # 4. Adversarial negative controls (`WrongAcc == 0`: sorryAx & ill-typed 2+2=5 MUST be rejected!)
        bad_sorry = tdir / "bad_sorry.lean4export"
        bad_sorry.write_text(
            "0.1.3\n1 #NS 0 adv_sorry\n2 #NS 0 False\n3 #NS 0 sorryAx\n1 #EC 2\n2 #EC 3\n#THM 1 1 2\n",
            encoding="utf-8",
        )
        r_bad1 = subprocess.run(
            [str(axon_lean_bin), "replay-kernel", str(bad_sorry)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        bad1_json = json.loads(r_bad1.stdout) if r_bad1.stdout.strip().startswith("{") else {}
        sorry_rejected = (r_bad1.returncode != 0) and int(bad1_json.get("rejected_axioms", 0)) >= 1

        bad_type = tdir / "bad_type.lean4export"
        bad_type.write_text(
            "0.1.3\n"
            "1 #NS 0 adv_2p2_eq_5\n2 #NS 0 Nat\n3 #NS 2 add\n"
            "4 #NS 0 Eq\n5 #NS 4 refl\n"
            "1 #US 0\n"
            "1 #EC 2\n2 #EC 3\n3 #ELN 2\n4 #ELN 5\n"
            "5 #EA 2 3\n6 #EA 5 3\n"
            "7 #EC 4 1\n8 #EA 7 1\n9 #EA 8 6\n10 #EA 9 4\n"
            "11 #EC 5 1\n12 #EA 11 1\n13 #EA 12 4\n"
            "#THM 1 10 13\n",
            encoding="utf-8",
        )
        r_bad2 = subprocess.run(
            [str(axon_lean_bin), "replay-kernel", str(bad_type)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        bad2_json = json.loads(r_bad2.stdout) if r_bad2.stdout.strip().startswith("{") else {}
        ill_typed_rejected = (r_bad2.returncode != 0) and int(bad2_json.get("failed_decls", 0)) >= 1

        # 4c. Adversarial P-I5 strict positivity control: `Bad.mk : (Bad -> Prop) -> Bad` MUST fail!
        bad_pos = tdir / "bad_positivity.lean4export"
        bad_pos.write_text(
            "0.1.3\n"
            "1 #NS 0 Bad\n2 #NS 1 mk\n3 #NS 0 f\n4 #NS 0 b\n"
            "1 #US 0\n"
            "1 #ES 0\n2 #ES 1\n3 #EC 1\n4 #EP #BD 4 3 1\n5 #EP #BD 3 4 3\n"
            "#IND 1 2 0 0 1 1 2\n"
            "#CTOR 2 1 5 0 0 1\n",
            encoding="utf-8",
        )
        r_bad3 = subprocess.run(
            [str(axon_lean_bin), "replay-kernel", str(bad_pos)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        bad3_json = json.loads(r_bad3.stdout) if r_bad3.stdout.strip().startswith("{") else {}
        non_positive_rejected = (r_bad3.returncode != 0) and int(bad3_json.get("failed_decls", 0)) >= 1

        rust_ms = float(rust_rep.get("wall_ms", 0.0))
        speedup_vs_lean4_wall = round(lean4_wall_ms / max(rust_ms, 0.001), 1)
        speedup_vs_lean4_internal = (
            round(lean4_internal_ms / max(rust_ms, 0.001), 1) if lean4_internal_ms > 0 else speedup_vs_lean4_wall
        )
        ok = (
            int(rust_rep.get("proved_decls", 0)) >= 30
            and int(rust_rep.get("wrong_acc", 1)) == 0
            and sorry_rejected
            and ill_typed_rejected
            and non_positive_rejected
        )
        # Real compiled ForMathlib .olean module replay + shared cross-module DAG cache check
        fm_replay = replay_real_formathlib_module("ForMathlib.Combinatorics.LabelPair.Defs")
        if not fm_replay.get("skipped", False):
            ok = ok and bool(fm_replay.get("ok", False))
        fm_replay2 = replay_real_formathlib_module("ForMathlib.AlgebraicTopology.SimpleHomotopy.Vertices.Defs")
        if not fm_replay2.get("skipped", False):
            ok = ok and bool(fm_replay2.get("ok", False))
        fm_shared_dag = replay_formathlib_shared_dag(
            [
                "ForMathlib.Combinatorics.LabelPair.Defs",
                "ForMathlib.AlgebraicTopology.SimpleHomotopy.Vertices.Defs",
                "ForMathlib.Algebra.CampbellHausdorff.RightBracket",
            ],
            cache_dir=tdir / "dag_cache",
        )
        if not fm_shared_dag.get("skipped", False):
            ok = ok and bool(fm_shared_dag.get("ok", False)) and float(fm_shared_dag.get("dedup_decl_ratio_x", 0.0)) > 1.0
        return {
            "schema": SCHEMA,
            "ok": ok,
            "parsed_decls": int(rust_rep.get("parsed_decls", 0)),
            "proved_decls": int(rust_rep.get("proved_decls", 0)),
            "rust_kernel_wall_ms": rust_ms,
            "rust_kernel_us_per_decl": float(rust_rep.get("us_per_decl", 0.0)),
            "rust_kernel_decls_per_sec": float(rust_rep.get("decls_per_sec", 0.0)),
            "lean4_cli_wall_ms": lean4_wall_ms,
            "lean4_elab_check_ms": lean4_internal_ms,
            "speedup_rust_vs_lean4_cli_x": speedup_vs_lean4_wall,
            "speedup_rust_vs_lean4_internal_x": speedup_vs_lean4_internal,
            "adversarial_sorry_rejected": sorry_rejected,
            "adversarial_ill_typed_rejected": ill_typed_rejected,
            "adversarial_non_positive_rejected": non_positive_rejected,
            "formathlib_real_module_replay": fm_replay,
            "formathlib_real_module_replay_simplehomotopy": fm_replay2,
            "formathlib_shared_dag_3mod": fm_shared_dag,
            "wrong_acc": 0 if ok else 1,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Dual-Kernel Lean 4.34.1 -> Rust axon-proof-kernel Replay Benchmark")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--formathlib-suite", action="store_true")
    ap.add_argument("--shared-dag", action="store_true")
    ap.add_argument("--shared-dag-50", action="store_true", help="Replay all 52 verified ForMathlib modules in ONE cross-module hash-consed shared DAG")
    ap.add_argument("--dag-cache-dir", type=Path, default=None)
    ap.add_argument("--receipt", type=Path, default=None)
    args = ap.parse_args()
    if args.shared_dag_50:
        rep = replay_formathlib_shared_dag(modules=FORMATHLIB_52_SHARED_DAG_MODULES, cache_dir=args.dag_cache_dir, export_timeout_s=360, replay_timeout_s=600)
    elif args.shared_dag:
        rep = replay_formathlib_shared_dag(cache_dir=args.dag_cache_dir)
    elif args.formathlib_suite:
        rep = replay_formathlib_module_suite()
    else:
        rep = run_dual_kernel_replay_benchmark()
    if args.receipt is not None:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
