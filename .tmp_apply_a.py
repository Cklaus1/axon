#!/usr/bin/env python3
import sys
p = "tools/forge_inkling_eval/run_rsi_benches.py"
s = open(p).read()
old = '    if refresh_scorecard:\n        card = scorecard.collect_north_star_scorecard'
new = '    BLOCK\n' + old
assert s.count(old) == 1, s.count(old)
open(p, "w").write(s.replace(old, new))
print("OK", p)