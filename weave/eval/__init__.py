r"""Read-only Evaluation & 4D Optimal-State Probe Facade (`weave.eval`).

Re-exports public symbols from the 3 protected read-only probe modules without modifying them:
  - `weave.weave_optimal_state_gauge`
  - `weave.weave_unified_eval`
  - `weave.weave_unified_eval_byte`
"""

from weave.weave_optimal_state_gauge import (
    FATAL_PREFLIGHT_ALARM_PREFIXES,
    OptimalStateSnapshot,
    OptimalStateSteeringController,
    compute_weave_v2_4d_vital_signs,
    compute_weave_v2_organ_norm_autopsy,
    format_weave_v2_vital_and_alarm_lines,
    is_fatal_preflight_alarm,
    probe_weave_tick1_vs_multitick_under_noise,
)
from weave.weave_unified_eval import (
    COLORS_BI,
    EN_SYNONYMS,
    LN2,
    OBJS_BI,
    ZH_SYNONYMS,
    build_token_byte_lengths,
    classify_sequence_tokens,
    concept_hit,
    cup_hit,
    detect_special_cutoff,
    eval_ruler1_short_window_bucket_ab,
    eval_ruler2_long_stream_extrapolation,
    eval_ruler3_blind_vault_and_mind,
    get_top_function_punct_ids,
    greedy_decode_unified,
    load_unified_checkpoint,
    make_blind_cup_swaps,
    run_full_unified_yardstick,
)
from weave.weave_unified_eval_byte import (
    classify_byte_sequence_buckets,
    eval_ruler1_byte_bucket_ab,
    eval_ruler2_byte_long_stream,
    eval_ruler3_byte_blind_vault_and_mind,
    get_top_function_units_byte,
    greedy_decode_byte_o1,
    run_full_byte_yardstick,
)

__all__ = [
    # 4D Optimal-State Gauge
    "OptimalStateSnapshot",
    "probe_weave_tick1_vs_multitick_under_noise",
    "OptimalStateSteeringController",
    "compute_weave_v2_4d_vital_signs",
    "FATAL_PREFLIGHT_ALARM_PREFIXES",
    "is_fatal_preflight_alarm",
    "format_weave_v2_vital_and_alarm_lines",
    "compute_weave_v2_organ_norm_autopsy",
    # Unified BPE Yardstick
    "LN2",
    "detect_special_cutoff",
    "build_token_byte_lengths",
    "get_top_function_punct_ids",
    "classify_sequence_tokens",
    "EN_SYNONYMS",
    "ZH_SYNONYMS",
    "COLORS_BI",
    "OBJS_BI",
    "concept_hit",
    "make_blind_cup_swaps",
    "cup_hit",
    "load_unified_checkpoint",
    "eval_ruler1_short_window_bucket_ab",
    "eval_ruler2_long_stream_extrapolation",
    "greedy_decode_unified",
    "eval_ruler3_blind_vault_and_mind",
    "run_full_unified_yardstick",
    # Unified Byte Yardstick
    "get_top_function_units_byte",
    "classify_byte_sequence_buckets",
    "eval_ruler1_byte_bucket_ab",
    "eval_ruler2_byte_long_stream",
    "greedy_decode_byte_o1",
    "eval_ruler3_byte_blind_vault_and_mind",
    "run_full_byte_yardstick",
]
