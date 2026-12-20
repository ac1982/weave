r"""Backward-compatible re-export shim for `weave.recipe` (`weave/weave_scaling_recipe.py`)."""

from weave.recipe import *  # noqa: F401, F403
from weave.recipe import _snap_pow2  # noqa: F401

__all__ = [
    "UNIFIED_SCALE_TARGETS",
    "UNIFIED_SCALE_VOCABS",
    "VOCAB_TO_TOKENIZER_DIR",
    "BYTE_SCALE_SPECS",
    "UNIFIED_SCALE_CHOICES",
    "GOLDEN_BT_TO_HUB_RATIO",
    "DEFAULT_TOK_PER_PARAM",
    "resolve_scale_target_params",
    "resolve_scale_tokenizer_info",
    "_snap_pow2",
    "solve_unified_live_memory_organs",
    "compute_unified_weave_recipe",
    "compute_unified_gpt_yarn_recipe",
    "solve_r155_district_pareto_family",
]
