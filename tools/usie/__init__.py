"""USIE — Universal Strategic Intelligence Engine (integrated into Axon MoM / MoMEvolve)."""
from .contracts import (
    Environment,
    HardConstraint,
    MetricSpec,
    ObjectiveSpec,
    Step,
    evaluate_lexicographic,
    validate_objective,
)
from .games import ConnectFourEnv, TicTacToeEnv
from .search import mcts_puct, minimax_alpha_beta
from .game_compiler import (
    AdaptiveCurriculumBandit,
    ChallengeManifest,
    EnvironmentToGameCompiler,
    run_curriculum_vs_direct_ablation,
    validate_challenge,
)

__all__ = [
    "AdaptiveCurriculumBandit",
    "ChallengeManifest",
    "ConnectFourEnv",
    "Environment",
    "EnvironmentToGameCompiler",
    "HardConstraint",
    "MetricSpec",
    "ObjectiveSpec",
    "Step",
    "TicTacToeEnv",
    "evaluate_lexicographic",
    "mcts_puct",
    "minimax_alpha_beta",
    "run_curriculum_vs_direct_ablation",
    "validate_challenge",
    "validate_objective",
]
