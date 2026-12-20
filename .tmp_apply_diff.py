import pathlib, sys
diff = pathlib.Path("/home/cklaus/projects/axon/.tmp_axon_apply/fix.diff").read_text(encoding="utf-8")
target = pathlib.Path("tools/omniworld/stage2_production_healer.py")
body = diff.split("\n@@ -", 1)[1]
old_lines = [ln[1:] for ln in body.splitlines() if ln.startswith("-") and not ln.startswith("---")]
new_lines = [ln[1:] for ln in body.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
src = target.read_text(encoding="utf-8")
old_block = "\n".join(old_lines) + "\n"
new_block = "\n".join(new_lines) + "\n"
assert src.count(old_block) == 1, f"expected 1 match, got {src.count(old_block)}"
target.write_text(src.replace(old_block, new_block), encoding="utf-8")
print("APPLIED: replaced 1 block, old=%d new=%d lines" % (len(old_lines), len(new_lines)))