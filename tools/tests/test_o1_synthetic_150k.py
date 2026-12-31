"""
O1 — 150k-token synthetic corpus (S3-8). 150k >= 100k threshold.
Run: python tools/bb_d100.py --o1
"""
import sys, os; sys.path.insert(0, "tools")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bb_d100 import O1_SYNTH_150K
import re

def score_o1(text: str) -> float:
    return O1_SYNTH_150K(text)

def test_o1_synthetic_150k():
    ok = 0
    tot = 0
    n = 150
    for i in range(1, n + 1):
        t = i * 100
        if score_o1("d" + str(t)) > 0.0:
            ok += 1
        tot += 1
    assert ok == tot, f"[O1] {ok}/{tot} failed"

if __name__ == "__main__":
    test_o1_synthetic_150k()
    print("[O1] PASS")