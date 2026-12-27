"""CereStrat — Canonical Strategic Intelligence Engine (`tools.cerestrat`).

The strategic reasoning layer of the `Cere*` family (`CereWorld`, `CereBuild`,
`CereStrat`), paired with `StratEvolve` (the evolutionary self-play, opponent-league,
and adaptive curriculum RSI loop).
"""
from .chess_uci import (
    KIWIPETE_FEN,
    OPENING_FEN,
    SafeUCIEngine,
    register_usie_engines,
    run_live,
    run_paired_match,
    verify_chess_rules_perft,
)
from .contracts import (
    Environment,
    HardConstraint,
    MetricSpec,
    ObjectiveSpec,
    Step,
    evaluate_lexicographic,
    validate_objective,
)
from .game_compiler import (
    AdaptiveCurriculumBandit,
    ChallengeManifest,
    EnvironmentToGameCompiler,
    run_curriculum_vs_direct_ablation,
    validate_challenge,
)
from .games import ConnectFourEnv, TicTacToeEnv
from .search import mcts_puct, minimax_alpha_beta

register_cerestrat_engines = register_usie_engines

__all__ = [
    "AdaptiveCurriculumBandit",
    "ChallengeManifest",
    "ConnectFourEnv",
    "Environment",
    "EnvironmentToGameCompiler",
    "HardConstraint",
    "KIWIPETE_FEN",
    "MetricSpec",
    "OPENING_FEN",
    "ObjectiveSpec",
    "SafeUCIEngine",
    "Step",
    "TicTacToeEnv",
    "evaluate_lexicographic",
    "mcts_puct",
    "minimax_alpha_beta",
    "register_cerestrat_engines",
    "register_usie_engines",
    "run_curriculum_vs_direct_ablation",
    "run_live",
    "run_paired_match",
    "validate_challenge",
    "validate_objective",
    "verify_chess_rules_perft",
]
