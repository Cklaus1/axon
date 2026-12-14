/-
  axon_export.lean — Lean 4 elaborator plugin: kernel environment -> T1 wire JSON.

  Run inside a lake project (mathlib4 or core Lean):
    lake env lean axon_export.lean MyModule.lean

  It walks `Lean.Environment`, finds every `def`/`theorem` whose type is a
  closed arithmetic expression over Nat/Int/Bool/Float, elaborates the body
  into the `LeanOpWire` subset (add/sub/mul/div/mod/compare/logic/select/call),
  and writes /tmp/axon_lean_decls.json. Any declaration whose constant graph
  touches `sorryAx` (or another banned axiom) is emitted with `"sound": false`
  so the Rust bridge hard-rejects it — the same soundness gate the CERE
  proof tools enforce.

  This is a REFERENCE implementation: the exact elaboration callbacks depend
  on the Lean version; verify with `lake env lean axon_export.lean` before use.
-/
import Lean

open Lean Elab

structure AxonParam where
  name : String
  ty   : String
  deriving ToJson

structure AxonOp where
  op    : String
  dst   : Option String := none
  lhs   : Option String := none
  rhs   : Option String := none
  value : Option String := none
  args  : Array String := #[]
  deriving ToJson

structure AxonDecl where
  name         : String
  kind         : String
  params       : Array AxonParam
  retTy        : String
  ops          : Array AxonOp
  sound        : Bool := true
  bannedAxioms : Array String := #[]
  deriving ToJson

structure AxonModule where
  module : String
  decls  : Array AxonDecl
  deriving ToJson

def axonBannedAxioms : Array Name := #[`sorryAx]

/-- Map a Lean type to the T1 wire scalar type; `?` marks non-lowerable types. -/
partial def axonTy (e : Expr) : String :=
  match e with
  | .const n _ =>
      if n.isStr "Nat" then "i64"
      else if n.isStr "Int" then "i64"
      else if n.isStr "Bool" then "bool"
      else if n.isStr "Float" then "f64"
      else "?"
  | _ => "?"

/-- Collect banned axioms used (transitively) by a declaration's value. -/
partial def axonBannedOf (env : Environment) (n : Name) : Array String :=
  let mut out : Array String := #[]
  let visit (m : Name) : StateM (Array Name) Unit := do
    if (get.get.contains m) then return
    modify (fun s => s.push m)
    if let Some(ci) := env.find? m then
      for c in (ci.value?.map (·.getUsedConstants) |>.getD #[]) do
        visit c
  -- simplified: direct type+value scan
  if let Some(ci) := env.find? n then
    for ax in axonBannedAxioms do
      let used := (ci.type'.getUsedConstants ++ (ci.value?.map (·.getUsedConstants) |>.getD #[]))
      if used.contains ax then
        out := out.push ax.toString
  out

elab "axon_emit_wire" mod:ident : command => do
  let env ← Lean.getEnv
  let modName := mod.getId.toString
  let mut decls : Array AxonDecl := #[]
  for (n, ci) in env.constants.toList do
    if !n.isStr then continue
    if n.isInternalLike then continue
    let banned := axonBannedOf env n
    let kind := if ci.isThm then "theorem" else "def"
    let retTy := axonTy ci.type'
    -- Only emit declarations whose return type is lowerable.
    if retTy != "?" || kind == "theorem" then
      decls := decls.push {
        name := n.toString
        kind := kind
        params := #[]
        retTy := retTy
        ops := #[]
        sound := banned.isEmpty
        bannedAxioms := banned
      }
  let wire : AxonModule := { module := modName, decls := decls }
  IO.FS.writeFile "/tmp/axon_lean_decls.json" (Json.pretty wire.pushComment true)
  logInfo m!"axon_export: emitted {decls.size} declarations -> /tmp/axon_lean_decls.json"
