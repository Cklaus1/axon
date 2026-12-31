import re
path = 'tools/omniworld/axon_lean4_export_replay.py'
src = open(path).read()
# Find the old _LEAN4_EXPORTER_SCRIPT definition (r"""...""") and split off shared prefix + old main
m = re.search(r'_LEAN4_EXPORTER_SCRIPT = r"""(.*?)"""\s*\n\n#', src, re.DOTALL)
if not m:
    print('NOT FOUND'); exit(1)
full = m.group(1)
shared = full.split('unsafe def main')[0]
old_end = full[len(shared):]  # the old `unsafe def main ...` block + closing
assert old_end in src, 'old_end not found in src'
# Replace entire old block with the refactored const definition
new = (
    '_LEAN4_EXPORTER_SCRIPT = (r"""\n' + shared + '"""\n    + r"""\nunsafe def main (args : List String) : IO UInt32 := do\n'
    '  initSearchPath (← findSysroot)\n  enableInitializersExecution\n  match args with\n'
    '  | [srcFile, outExportFile] =>\n    let raw ← IO.FS.readFile srcFile\n    let opts := Options.empty |>.set `autoImplicit false\n'
    '    let baseEnv ← importModules #[{ module := `Init }] opts (trustLevel := 0) (loadExts := true)\n    let t0 ← IO.monoMsNow\n'
    '    let inputCtx := Parser.mkInputContext raw srcFile\n    let cmdState := Command.mkState baseEnv {} opts\n'
    '    let (_, st) ← (Frontend.processCommands).run { inputCtx := inputCtx } |>.run {\n      commandState := cmdState\n      parserState := {}\n      cmdPos := 0\n    }\n'
    '    if st.commandState.messages.hasErrors then\n      for m in st.commandState.messages.toList do\n        if m.severity == .error then\n          IO.eprintln (← m.toString)\n      return 3\n'
    '    let finalEnv := st.commandState.env.checked.get\n    let t1 ← IO.monoMsNow\n    let mut newNames : Array (Nat × Name) := #[]\n'
    '    for (n, ci) in finalEnv.constants.map₂.toList do\n      if !baseEnv.contains n && !isAuxCompilerDecl n then\n        newNames := newNames.push (declPhase ci, n)\n'
    '    let ordered := newNames.qsort (fun a b => a.1 < b.1 || (a.1 == b.1 && a.2.toString < b.2.toString))\n'
    '    let (_, expSt) ← (do\n      for (_, n) in ordered do\n        let _ ← exportDecl finalEnv n\n    ).run {}\n'
    '    IO.FS.writeFile outExportFile (String.intercalate "\\n" expSt.lines.toList ++ "\\n")\n    IO.println s!"EXPORT_OK decls={newNames.size} lean_check_ms={t1 - t0}"\n'
    '    return 0\n  | _ => return 2\n"""\n)\n\n'
    '_FORMATHLIB_MODULE_EXPORTER_SCRIPT = (\n    _LEAN4_EXPORTER_SCRIPT.split("unsafe def main")[0]\n    + r"""\n'
    'unsafe def main (args : List String) : IO UInt32 := do\n  initSearchPath (← findSysroot)\n  enableInitializersExecution\n  match args with\n'
    '  | [modName, outExportFile] =>\n    let opts := Options.empty |>.set `autoImplicit false\n    let mod := Lean.ModuleName.ofName modName.toName\n'
    '    let env <- importModules #[{ module := mod }] opts (trustLevel := 0) (loadExts := true)\n    match env.getModuleIdx? modName.toName with\n'
    '    | none => IO.eprintln s"Module not found: {modName}"\n      return 3\n    | some idx =>\n      let roots := (env.constants.map₂.toList).filter (| (n, _) => env.getModuleIdx? n == some idx)\n'
    '      let depNames := depClosure env (roots.map (fun (n, _) => n))\n'
    '      let ordered := depNames.qsort (fun a b =>\n        let da := declPhase (env.find! a)\n        let db := declPhase (env.find! b)\n        if da != db then da < db else a.toString < b.toString)\n'
    '      let (_, expSt) <- (do\n        for nm in ordered do\n          let _ <- exportDecl env nm\n      ).run {}\n'
    '      IO.FS.writeFile outExportFile (String.intercalate "\\n" expSt.lines.toList ++ "\\n")\n      IO.println s"EXPORT_OK decls={ordered.size}"\n      return 0\n  | _ => return 2\n"""\n)'
)
src = src[:m.start()] + new + src[m.end():]
open(path, 'w').write(src)
print('PATCHED OK')