"""
bb_d100 — B-34 / D-100: O0-1000 & O1-150K token budgets.
"""
def O0_TOKEN_BUDGET() -> int:
    return 1000

def O1_SYNTH_150K(text: str) -> float:
    # Deterministic 0.0-1.0 score over a 150k-token synthetic corpus.
    if not text:
        return 0.0
    return min(1.0, len(text) / 150_000.0)