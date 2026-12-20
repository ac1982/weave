r"""Weave Pyramid / Developmental Multimodal & Text Dataset Loaders (`weave/data/pyramid.py`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist

from weave.data.curriculum import (
    CURRICULUM_MODES,
    V3_FEED_CURRICULUM_MODES,
    gen2_v3_spiral_sprint_stage_weights,
    is_v3_datasets_mode,
    v3_feed_stage_weights,
)
from weave.data.schema import stage1_files
from weave.cortex import (
    N_AUDIO_PULSES,
    N_FOVEA_PULSES,
    N_PERIPH_PULSES,
)
from weave.weave_vocab_adapter import ensure_adapted_1d_shard, ensure_adapted_stage1_packed_dir


# Shared `V = 24,576` Special Token IDs (`data_world/tokenizer_bilingual_v24576/tokenizer.json`)
ID_EOS = 0              # <|endoftext|>
ID_PAD = 1              # <|pad|>
ID_USER = 2             # <|user|>
ID_ASSISTANT = 3        # <|assistant|>
ID_VISION = 4           # <|vision|>
ID_AUDIO = 5            # <|audio|>
ID_FOVEA = 6            # <|fovea|>
ID_PERIPH = 7           # <|periph|>
ID_MISSING_VISION = 11  # <|missing_vision|>
ID_MISSING_AUDIO = 12   # <|missing_audio|>
ID_EYES_CLOSED = 13     # <|eyes_closed|>
ID_LANG_EN = 14         # <|lang_en|>
ID_LANG_ZH = 15         # <|lang_zh|>
ID_EVENT_START = 16     # <|event_start|>
ID_EVENT_END = 17       # <|event_end|>
ID_STAGE1 = 23          # <|stage1|>


# ==============================================================================
# 2. Verified `~3.65B` 6-Dim `v24576` Warehouse + Monolingual Real-Sensory Stage 1
# ==============================================================================
STAGE2_POOLS_V24576: List[Tuple[str, str, float]] = [
    ("s2_narrative", "stage2_embodied_narrative_tom/shards_u16_v24576", 0.8925),
    ("s2_zh_literary", "stage2_embodied_narrative_tom/zh_public_domain_literary/shards_u16_v24576", 0.0800),
    ("s2_tom", "stage2_embodied_narrative_tom/tom_clean/shards_u16_v24576", 0.0075),
    ("s2_social_babi", "stage2_embodied_narrative_tom/social_causal_babi_clean/shards_u16", 0.0200),
]

STAGE3_POOLS_V24576: List[Tuple[str, str, float]] = [
    ("s3_prose_canon", "stage3_abstract_canon_reasoning/prose_clean/shards_u16", 0.39),
    ("s3_math_physics", "stage3_abstract_canon_reasoning/math_physics_clean/shards_u16", 0.14),
    ("s3_math_cot", "stage3_abstract_canon_reasoning/math_cot_clean/shards_u16", 0.08),
    ("s3_code_edu", "stage3_abstract_canon_reasoning/code_edu_clean/shards_u16", 0.13),
    ("s3_code_multilang", "stage3_abstract_canon_reasoning/code_multilang_clean/shards_u16", 0.06),
    ("s3_reasoning_state", "stage3_abstract_canon_reasoning/reasoning_state_clean/shards_u16", 0.08),
    ("s3_sft_dialogue", "stage3_abstract_canon_reasoning/sft_dialogue_clean/shards_u16", 0.09),
    ("s3_metacog_honesty", "stage3_abstract_canon_reasoning/metacognition_honesty_clean/shards_u16", 0.03),
]

# R128K Data-Driven Fact-Migration vs Cognitive-Reinforcement Pool Partition:
# - Fact/Sensory/Knowledge pools (Stage-1 all embodied + FACT_HEBBIAN_POOLS): Hebbian co-activation mask = 1.0
# - Cognitive Reasoning pools (COGNITIVE_MASKED_POOLS): Hebbian mask = 0.0 (100% freeze territory coords, synaptic-only!)
FACT_HEBBIAN_POOLS = frozenset({
    "s2_narrative",
    "s2_zh_literary",
    "s2_everyday_howto",
    "s2_zh_modern_narrative",
    "s2_en_modern_narrative",
    "s2_ebook_v3_narrative",
    "s2_ebook_v4_narrative",
    "s2_world_zh_nonfic_v6",
    "s2_world_en_commonsense_v6",
    "s2_en_long_fiction_v6",
    "s1_docci_embodied_v6",
    "s3_prose_canon",
    "s3_textbook_prose",
    "s3_zh_modern_prose",
    "s3_rosetta_multilingual",
    "s3_wikipedia_en_zh_v5",
    "s3_sft_dialogue",
    "s4_world_taste_canon",
    "s4_meditation_dialogue",
    "s4_humor_wit",
    "s4_ebook_v3_taste",
    "s4_ebook_v4_taste",
    "s4_taste_humanities_meditation_v6",
    "s4_multimodal",
    "s2_en_narrative_350bt_v7",
    "s2_zh_narrative_v7",
    "s4_taste_cosmopedia_v7",
    "s2_en_dclm_v9",
    "s2_en_climbmix_v9_nc",
    # datasets_v3 Fact/Sensory/Knowledge pools
    "2f_nemotron_cc_hq",
    "2f_en_modern_books_hq",
    "2f_zh_modern_books_hq",
    "2f_zh_classical_history_strategy",
    "2f_en_zh_rosetta_parallel",
    "2f_en_zh_lexicon_rosetta",
    "2f_es_ja_lexicon_rosetta",
    "2f_en_encyclopedia_textbooks",
    "2f_long_dialogue_interviews",
    "v10_s2_long_stream_evo",
    "ebook_v3_narrative",
    "ebook_v4_narrative",
    "v1_narrative",
    "v1_zh_literary",
    "v1_textbook_prose",
    "rosetta_multilingual",
    "4f_human_taste_v3",
    "4f_en_zh_poetry_canon",
    "ebook_v3_taste",
    "ebook_v4_taste",
    "v1_meditation_dialogue",
    "v1_world_taste_canon",
    "v1_humor_wit",
})
COGNITIVE_MASKED_POOLS = frozenset({
    "s2_tom",
    "s2_social_babi",
    "s2_social_causal",
    "s3_math_physics",
    "s3_math_cot",
    "s3_code_edu",
    "s3_code_multilang",
    "s3_code_engineering",
    "s3_formal_lean4",
    "s3_reasoning_state",
    "s3_exec_state_trace",
    "s3_spatial_csp_multimodal",
    "s3_boardgames_tarot_multimodal",
    "s3_ebook_v3_reasoning",
    "s3_ebook_v4_reasoning",
    "s3_code_stem_v5",
    "s3_math_stem_v6",
    "s3_code_algo_v6",
    "s3_grad_stem_codeio_v6",
    "s3_code_multilang_v7",
    "s3_en_stem_350bt_v7",
    "s3_math_finemath3_v7",
    "s3_zh_stem_edu_v7",
    "s3_code_repo_swe_lcb_v8",
    "s3_grad_stem_papers_v8",
    "s3_math_olympiad_formal_v8",
    "s3_zh_stem_math_code_v8",
    "s3_metacog_honesty",
    "s4_metacog_boundary",
    "s4_clean_sft_v1",
    # datasets_v3 Cognitive Reasoning pools
    "v1_tom",
    "v1_social_causal",
    "2f_human_strategy_deduction",
    "3f_open_r1_traces",
    "3f_code_flagship_repos",
    "3f_code_flagship_issues",
    "3f_code_repo_real",
    "v1_math_physics",
    "v1_code_engineering",
    "v1_exec_state_trace",
    "v1_formal_lean4",
    "v10_ap_agent_refine",
    "v10_s3_trial_error_debug",
    "ebook_v3_reasoning",
    "ebook_v4_reasoning",
    "v1_metacog_boundary",
})

# Canonical South-Slope Pyramid v1 (`pyramid_v1_bpe/` & `pyramid_v1_native/`) fallback pool tables
# (overridden dynamically by `<pyramid_root>/manifests/scale_slices*.json` & `pyramid_v1*_manifest.json` when present;
# Charter §1.1.4 strictly excludes any translation-dictionary `bilingual_bridge` pools!)
PYRAMID_V1_STAGE2_POOLS: List[Tuple[str, str, float]] = [
    ("s2_narrative", "stage2_narrative_tom/narrative", 0.84),
    ("s2_zh_literary", "stage2_narrative_tom/zh_literary", 0.10),
    ("s2_tom", "stage2_narrative_tom/tom", 0.03),
    ("s2_social_causal", "stage2_narrative_tom/social_causal", 0.03),
]
PYRAMID_V1_STAGE3_POOLS: List[Tuple[str, str, float]] = [
    ("s3_textbook_prose", "stage3_abstract_reasoning/textbook_prose", 0.46),
    ("s3_math_physics", "stage3_abstract_reasoning/math_physics", 0.21),
    ("s3_code_engineering", "stage3_abstract_reasoning/code_engineering", 0.20),
    ("s3_formal_lean4", "stage3_abstract_reasoning/formal_lean4", 0.055),
    ("s3_exec_state_trace", "stage3_abstract_reasoning/exec_state_trace", 0.075),
]
PYRAMID_V1_STAGE4_TEXT_POOLS: List[Tuple[str, str, float]] = [
    ("s4_world_taste_canon", "stage4_taste_meditation/world_taste_canon", 0.15),
    ("s4_meditation_dialogue", "stage4_taste_meditation/meditation_dialogue", 0.62),
    ("s4_humor_wit", "stage4_taste_meditation/humor_wit", 0.09),
    ("s4_metacog_boundary", "stage4_taste_meditation/metacog_boundary", 0.14),
]

# Optional P0 v2 BPE addon pools (OFF by default for 100% 13-pool parity; enabled via `--enable-p0-v2-pools`).
# Note: `s3_spatial_csp_multimodal` and `s3_boardgames_tarot_multimodal` mount text shards via `ShardPoolMMap` in v1.2
# (their `mm_pack/` follows R118 still-retina format for future Stage-3 multimodal wiring without risking regressions).
PYRAMID_V1_P0_V2_ADDON_POOLS: Dict[str, List[Tuple[str, str, float]]] = {
    "stage2": [
        ("s2_everyday_howto", "stage2_narrative_social/s2_everyday_howto", 0.24),
        ("s2_zh_modern_narrative", "stage2_narrative_social/s2_zh_modern_narrative", 0.20),
        ("s2_en_modern_narrative", "stage2_narrative_social/s2_en_modern_narrative", 0.16),
    ],
    "stage3": [
        ("s3_zh_modern_prose", "stage3_abstract_reasoning/s3_zh_modern_prose", 0.20),
        ("s3_spatial_csp_multimodal", "stage3_abstract_reasoning/s3_spatial_csp_multimodal", 0.12),
        ("s3_boardgames_tarot_multimodal", "stage3_abstract_reasoning/s3_boardgames_tarot_multimodal", 0.10),
    ],
}

# Optional v3 BPE addon pools (OFF by default for 100% backward parity; enabled via `--include-v3-pools`).
# Charter §1.1.4: Stage 2 ebook_v3_narrative is strictly monolingual (0 bilingual books); Stage 3 rosetta_multilingual
# is controlled zero-leakage 3F-4F EN<->ZH anchoring. Post-training SFT (`s4_clean_sft_v1`) stays strictly separate!
PYRAMID_V1_V3_ADDON_POOLS: Dict[str, List[Tuple[str, str, float]]] = {
    "stage2": [
        ("s2_ebook_v3_narrative", "stage2_narrative_social/ebook_v3_narrative", 0.15),
    ],
    "stage3": [
        ("s3_rosetta_multilingual", "stage3_abstract_reasoning/rosetta_multilingual", 0.08),
        ("s3_ebook_v3_reasoning", "stage3_abstract_reasoning/ebook_v3_reasoning", 0.04),
    ],
    "stage4": [
        ("s4_ebook_v3_taste", "stage4_taste_meditation/ebook_v3_taste", 0.22),
    ],
}

# Optional v4 BPE addon pools (OFF by default for 100% backward parity; enabled via `--include-v4-pools`).
# Charter §1.1.4: Stage 2 ebook_v4_narrative is strictly monolingual (0 bilingual books).
PYRAMID_V1_V4_ADDON_POOLS: Dict[str, List[Tuple[str, str, float]]] = {
    "stage2": [
        ("s2_ebook_v4_narrative", "stage2_narrative_social/ebook_v4_narrative", 0.12),
    ],
    "stage3": [
        ("s3_ebook_v4_reasoning", "stage3_abstract_reasoning/ebook_v4_reasoning", 0.05),
    ],
    "stage4": [
        ("s4_ebook_v4_taste", "stage4_taste_meditation/ebook_v4_taste", 0.15),
    ],
}

# Optional v5 BPE addon pools (OFF by default for 100% backward parity; enabled via `--include-v5-pools`).
# Stage 3 knowledge (Wikipedia EN/ZH) & Code/STEM expansion for 1B-scale pretraining.
PYRAMID_V1_V5_ADDON_POOLS: Dict[str, List[Tuple[str, str, float]]] = {
    "stage3": [
        ("s3_wikipedia_en_zh_v5", "stage3_abstract_reasoning/s3_wikipedia_en_zh_v5", 0.18),
        ("s3_code_stem_v5", "stage3_abstract_reasoning/s3_code_stem_v5", 0.16),
    ],
}

# Optional v6 / v6.1 BPE addon pools (OFF by default for 100% backward parity; enabled via `--include-v6-pools`).
# Charter §1.1.4: Stage 2 v6 pools (incl. s1_docci_embodied_v6 & s2_en_long_fiction_v6) are strictly monolingual per doc.
# Stage 3 adds high-density Math/STEM, algorithmic Code/CS & grad STEM/CodeIO expansion; Stage 4 adds humanities/meditation.
PYRAMID_V1_V6_ADDON_POOLS: Dict[str, List[Tuple[str, str, float]]] = {
    "stage2": [
        ("s2_world_zh_nonfic_v6", "stage2_narrative_social/s2_world_zh_nonfic_v6", 0.22),
        ("s2_world_en_commonsense_v6", "stage2_narrative_social/s2_world_en_commonsense_v6", 0.22),
        ("s1_docci_embodied_v6", "stage1_grounded_world/s1_docci_embodied_v6", 0.03),
        ("s2_en_long_fiction_v6", "stage2_narrative_social/s2_en_long_fiction_v6", 0.14),
    ],
    "stage3": [
        ("s3_math_stem_v6", "stage3_abstract_reasoning/s3_math_stem_v6", 0.24),
        ("s3_code_algo_v6", "stage3_abstract_reasoning/s3_code_algo_v6", 0.22),
        ("s3_grad_stem_codeio_v6", "stage3_abstract_reasoning/s3_grad_stem_codeio_v6", 0.11),
    ],
    "stage4": [
        ("s4_taste_humanities_meditation_v6", "stage4_taste_meditation/s4_taste_humanities_meditation_v6", 0.58),
    ],
}
# All v6 / v6.1 pools are strictly required when `--include-v6-pools` is set (fail-fast FileNotFoundError on missing disk pool).
PYRAMID_V1_V6_OPTIONAL_POOLS: frozenset[str] = frozenset()

# Optional v7 BPE addon pools (+79.81B, 7 pools; OFF by default; enabled via `--include-v7-pools`).
PYRAMID_V1_V7_ADDON_POOLS: Dict[str, List[Tuple[str, str, float]]] = {
    "stage2": [
        ("s2_en_narrative_350bt_v7", "stage2_narrative_social/s2_en_narrative_350bt_v7", 0.35),
        ("s2_zh_narrative_v7", "stage2_narrative_social/s2_zh_narrative_v7", 0.15),
    ],
    "stage3": [
        ("s3_code_multilang_v7", "stage3_abstract_reasoning/s3_code_multilang_v7", 0.22),
        ("s3_en_stem_350bt_v7", "stage3_abstract_reasoning/s3_en_stem_350bt_v7", 0.22),
        ("s3_math_finemath3_v7", "stage3_abstract_reasoning/s3_math_finemath3_v7", 0.20),
        ("s3_zh_stem_edu_v7", "stage3_abstract_reasoning/s3_zh_stem_edu_v7", 0.05),
    ],
    "stage4": [
        ("s4_taste_cosmopedia_v7", "stage4_taste_meditation/s4_taste_cosmopedia_v7", 0.50),
    ],
}

# Optional v8 Wave-1 BPE addon pools (+46.16B, 4 pools; OFF by default; enabled via `--include-v8-pools`).
PYRAMID_V1_V8_ADDON_POOLS: Dict[str, List[Tuple[str, str, float]]] = {
    "stage3": [
        ("s3_code_repo_swe_lcb_v8", "stage3_abstract_reasoning/s3_code_repo_swe_lcb_v8", 0.16),
        ("s3_grad_stem_papers_v8", "stage3_abstract_reasoning/s3_grad_stem_papers_v8", 0.04),
        ("s3_math_olympiad_formal_v8", "stage3_abstract_reasoning/s3_math_olympiad_formal_v8", 0.02),
        ("s3_zh_stem_math_code_v8", "stage3_abstract_reasoning/s3_zh_stem_math_code_v8", 0.04),
    ],
}

# Optional v9 EN BPE addon pools (`--include-v9-dclm-pools`):
#   - `s2_en_climbmix_v9_nc` (12B, CC-BY-NC-4.0 R&D-only tag; ApexLM parity fuel, easily stripped for commercial API)
#   - `s2_en_dclm_v9` (8B, CC-BY-4.0 commercial-clean; everyday procedural/howto + coherent narrative/dialogue)
PYRAMID_V1_V9_DCLM_ADDON_POOLS: Dict[str, List[Tuple[str, str, float]]] = {
    "stage2": [
        ("s2_en_climbmix_v9_nc", "stage2_narrative_social/s2_en_climbmix_v9_nc", 0.33),
        ("s2_en_dclm_v9", "stage2_narrative_social/s2_en_dclm_v9", 0.22),
    ],
}

# Explicit, mutually-exclusive global pool weights for Weave-5B (`--curriculum-mode 5b_en_focus`).
# Stable (0%..80%) and Cooldown (80%..100%) each sum to exact 1.000 with ZERO multiplicative dilution:
#   - ClimbMix EN R&D-NC (`s2_en_climbmix_v9_nc`, 12B): 24.5% / 21.5%
#   - DCLM EN howto/narrative (`s2_en_dclm_v9`, 8B): 16.0% / 14.0%  (ClimbMix + DCLM = 40.5% / 35.5%)
#   - FineWeb-Edu EN (`s2_en_narrative_350bt_v7`): 25.0% / 24.0%
#   - EN long fiction (`s2_en_long_fiction_v6`): 2.0% / 3.0%
#   - Practical Code + Basic Math + Basic STEM (arXiv<=1.0%, Olympiad<=0.5%, Lean4/boardgames=0%): 26.0% / 26.0%
#   - ZH general reading floor (no heavy ZH STEM): 6.0% / 6.0%
#   - Stage-1 lifelong sensory revisit floor: 0.5% / 0.5%
#   - Cooldown curated explanations / short reasoning (`s4_taste_cosmopedia_v7`, backfills DCLM if absent): 0.0% / 5.0%
PYRAMID_5B_EN_FOCUS_COOLDOWN_FRAC: float = 0.80
PYRAMID_5B_EN_FOCUS_WEIGHTS: Dict[str, Dict[str, float]] = {
    "stable": {
        "stage1": 0.005,
        # Stage 2 (total 0.735)
        "s2_en_climbmix_v9_nc": 0.245,
        "s2_en_dclm_v9": 0.160,
        "s2_en_narrative_350bt_v7": 0.250,
        "s2_en_long_fiction_v6": 0.020,
        "s2_zh_narrative_v7": 0.045,
        "s2_world_zh_nonfic_v6": 0.015,
        # Stage 3 (total 0.260: Code 11.0% + Math 7.5% + STEM 6.0% + arXiv 1.0% + Olympiad 0.5%)
        "s3_code_multilang_v7": 0.060,
        "s3_code_repo_swe_lcb_v8": 0.040,
        "s3_code_algo_v6": 0.010,
        "s3_math_finemath3_v7": 0.060,
        "s3_math_stem_v6": 0.015,
        "s3_en_stem_350bt_v7": 0.060,
        "s3_grad_stem_papers_v8": 0.010,
        "s3_math_olympiad_formal_v8": 0.005,
        # Stage 4 (total 0.000 in stable)
        "s4_taste_cosmopedia_v7": 0.000,
    },
    "cooldown": {
        "stage1": 0.005,
        # Stage 2 (total 0.685)
        "s2_en_climbmix_v9_nc": 0.215,
        "s2_en_dclm_v9": 0.140,
        "s2_en_narrative_350bt_v7": 0.240,
        "s2_en_long_fiction_v6": 0.030,
        "s2_zh_narrative_v7": 0.045,
        "s2_world_zh_nonfic_v6": 0.015,
        # Stage 3 (total 0.260)
        "s3_code_multilang_v7": 0.060,
        "s3_code_repo_swe_lcb_v8": 0.040,
        "s3_code_algo_v6": 0.010,
        "s3_math_finemath3_v7": 0.060,
        "s3_math_stem_v6": 0.015,
        "s3_en_stem_350bt_v7": 0.060,
        "s3_grad_stem_papers_v8": 0.010,
        "s3_math_olympiad_formal_v8": 0.005,
        # Stage 4 (total 0.050: curated pretrain explanations; NEVER touches s5_posttrain_v2)
        "s4_taste_cosmopedia_v7": 0.050,
    },
}

# Explicit, non-multiplicative target pool weights used ONLY when `--include-v6-pools` is enabled (1B full 23+ pool mode).
# Eliminates v2->v3->v4->v5->v6 sequential `(1 - sum_w)` dilution while keeping `include_v6_pools=False` (v1..v5) 100% bit-identical.
PYRAMID_V6_FULL_EXPLICIT_WEIGHTS: Dict[str, Dict[str, float]] = {
    "stage2": {
        "s2_world_en_commonsense_v6": 0.280,
        "s2_world_zh_nonfic_v6": 0.220,
        "s2_en_long_fiction_v6": 0.140,
        "s2_narrative": 0.080,
        "s2_everyday_howto": 0.070,
        "s2_ebook_v4_narrative": 0.055,
        "s2_ebook_v3_narrative": 0.045,
        "s2_zh_modern_narrative": 0.045,
        "s2_en_modern_narrative": 0.025,
        "s2_zh_literary": 0.015,
        "s2_tom": 0.010,
        "s2_social_causal": 0.010,
        "s1_docci_embodied_v6": 0.005,
    },
    "stage3": {
        # Encyclopedic / prose (relocated to Stage 2 train in balanced_plateau/wiki_in_2f/reasoning_anneal)
        "s3_textbook_prose": 0.150,
        "s3_wikipedia_en_zh_v5": 0.120,
        "s3_zh_modern_prose": 0.030,
        # Core STEM / Math / Code / Reasoning (kept in Stage 3)
        "s3_math_stem_v6": 0.200,
        "s3_code_algo_v6": 0.165,
        "s3_code_stem_v5": 0.130,
        "s3_grad_stem_codeio_v6": 0.075,
        "s3_math_physics": 0.035,
        "s3_code_engineering": 0.030,
        "s3_rosetta_multilingual": 0.020,
        "s3_exec_state_trace": 0.012,
        "s3_formal_lean4": 0.010,
        "s3_spatial_csp_multimodal": 0.008,
        "s3_boardgames_tarot_multimodal": 0.007,
        "s3_ebook_v4_reasoning": 0.005,
        "s3_ebook_v3_reasoning": 0.003,
    },
    "stage4": {
        "s4_taste_humanities_meditation_v6": 0.560,
        "s4_meditation_dialogue": 0.160,
        "s4_ebook_v4_taste": 0.085,
        "s4_ebook_v3_taste": 0.075,
        "s4_metacog_boundary": 0.045,
        "s4_world_taste_canon": 0.045,
        "s4_humor_wit": 0.030,
    },
}

from weave.data.datasets_v3_registry import (
    DATASETS_V3_BACKBONE_POOLS,
    DATASETS_V3_POOLS,
    DATASETS_V3_S3_ROOT,
    GEN2_V3_30B_FLOOR_TARGETS,
    GEN2_V3_30B_WEIGHTS,
    validate_v3_epoch_budget,
)

# Encyclopedic / world-knowledge pools moved from Stage 3 -> Stage 2 training pools in non-steep modes
# (Stage 2/3/4 `stage_val_pools` ALWAYS remain canonical `steep_v1` for apples-to-apples val fairness).
WIKI_IN_2F_MOVED_POOLS = frozenset({
    "s3_wikipedia_en_zh_v5",
    "s3_textbook_prose",
    "s3_zh_modern_prose",
})


class PyramidStage1MMapDataset:
    """Zero-copy mmap reader for `pyramid_v1_{bpe,native}/stage1_grounded_world/` (NO external `loader.py` needed!).
    Enforces strict train/val split isolation (`split in ('train', 'val')`)."""

    def __init__(self, stage1_dir: str | Path, split: str = "train", max_episodes: Optional[int] = None):
        self.dir = Path(stage1_dir)
        assert split in ("train", "val"), f"PyramidStage1MMapDataset forbids split={split!r}"
        self.split = split
        # Wave 1's torch-free smoke test extracts this class in isolation.
        from weave.data.schema import MEDIA

        for name in MEDIA:
            attr = name.rsplit("_", 1)[0]
            setattr(self, attr, np.load(self.dir / f"{name}.npy", mmap_mode="r"))
        self.toks = np.load(self.dir / f"{split}_toks.npy", mmap_mode="r")
        self.offsets = np.load(self.dir / f"{split}_offsets.npy", mmap_mode="r")
        self.meta = np.load(self.dir / f"{split}_meta.npy", mmap_mode="r")
        self.num_episodes = int(self.meta.shape[0])
        if split == "train" and max_episodes is not None and int(max_episodes) > 0:
            n_cap = min(self.num_episodes, int(max_episodes))
            self.num_episodes = n_cap
            self.meta = self.meta[:n_cap]
            self.offsets = self.offsets[: n_cap + 1]
            self.toks = self.toks[: int(self.offsets[n_cap])]

    def __len__(self) -> int:
        return self.num_episodes


class PyramidStage4MultimodalDataset:
    """Zero-copy mmap reader for `pyramid_v1_{bpe,native}/stage4_taste_meditation/multimodal/` (NewYorker cartoons + Met paintings).
    Dual-pathway still retina (`64x64` periph + `128x128` fovea, `mtype == 0`, canonical R118 8-slot prefix `vis_pos=3, ans_start_rel=14`).
    Strictly forbids touching `test_*` splits; train loader ONLY opens `train_*`!"""

    def __init__(self, mm_dir: str | Path, split: str = "train", media_dir: Optional[str | Path] = None):
        self.dir = Path(mm_dir)
        self.media_dir = Path(media_dir) if media_dir is not None else self.dir
        assert split in ("train", "val"), f"PyramidStage4MultimodalDataset forbids split={split!r}"
        self.split = split
        self.img_periph = np.load(self.media_dir / f"{split}_img_periph_u8.npy", mmap_mode="r")
        self.img_fovea = np.load(self.media_dir / f"{split}_img_fovea_u8.npy", mmap_mode="r")
        self.toks = np.load(self.dir / f"{split}_toks.npy", mmap_mode="r")
        self.offsets = np.load(self.dir / f"{split}_offsets.npy", mmap_mode="r")
        self.meta = np.load(self.dir / f"{split}_meta.npy", mmap_mode="r")
        self.num_episodes = int(self.meta.shape[0])

    def __len__(self) -> int:
        return self.num_episodes


def _load_pyramid_stage1_dataset(
    pyramid_root: Path, split: str, max_episodes: Optional[int] = None
) -> Optional[PyramidStage1MMapDataset]:
    s1_dir = Path(pyramid_root) / "stage1_grounded_world"
    req_files = [s1_dir / name for name in stage1_files(split)]
    if not all(p.is_file() for p in req_files):
        return None
    eff_max_ep = max_episodes if split == "train" else None
    return PyramidStage1MMapDataset(s1_dir, split=split, max_episodes=eff_max_ep)


def _load_pyramid_stage4_multimodal_dataset(
    pyramid_root: Path, split: str, vocab_size: int = 24576
) -> Optional[PyramidStage4MultimodalDataset]:
    s4_base = Path(pyramid_root) / "stage4_taste_meditation"
    # Primary path produced by `pull_pyramid_v1.py`: overlaid `stage4_taste_meditation/multimodal/`
    cand_dirs: List[Tuple[Path, Path]] = [(s4_base / "multimodal", s4_base / "multimodal")]
    if int(vocab_size) == 24576:
        cand_dirs.append((s4_base / "multimodal_v24576", s4_base / "multimodal_v288"))
        cand_dirs.append((s4_base / "multimodal_v24576", s4_base / "multimodal_v24576"))
    else:
        cand_dirs.append((s4_base / "multimodal_v288", s4_base / "multimodal_v288"))
    for tok_d, med_d in cand_dirs:
        req = [
            tok_d / f"{split}_toks.npy",
            tok_d / f"{split}_offsets.npy",
            tok_d / f"{split}_meta.npy",
            med_d / f"{split}_img_periph_u8.npy",
            med_d / f"{split}_img_fovea_u8.npy",
        ]
        if all(p.is_file() for p in req):
            return PyramidStage4MultimodalDataset(tok_d, split=split, media_dir=med_d)
    return None


def _load_stage1_packed_dataset(data_root: Path, split: str, vocab_size: int = 24576) -> Optional[Any]:
    """Loads Data Group's pre-cleaned, strictly monolingual zero-copy mmap Stage-1 dataset
    (`packed_ddp_v24576` or scale-adapted `packed_ddp_v{V}`, 54,000+ ep/sec, ZERO `.npz` unzip!)."""
    import importlib.util

    raw_dir = Path(data_root) / "stage1_unified_184m" / "packed_ddp_v24576"
    if not (raw_dir / "loader.py").is_file():
        return None
    packed_dir = ensure_adapted_stage1_packed_dir(Path(data_root), int(vocab_size))
    loader_py = packed_dir / "loader.py"
    req_files = [loader_py, *(packed_dir / name for name in stage1_files(split))]
    if not all(p.exists() for p in req_files):
        return None
    spec = importlib.util.spec_from_file_location(f"stage1_packed_loader_{vocab_size}_{split}", str(loader_py))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Stage1PackedDDPDataset(packed_dir, split=split)


class PackedMMapSensoryStage1Pool:
    """Packs strictly monolingual, adult/overlong-cleaned Stage-1 episodes directly from Data Group's
    `packed_ddp_v24576/` zero-copy `.npy` memmaps (`Stage1PackedDDPDataset`) into `seq_len` rows:
      - ZERO `.npz` decompression & ZERO `records.jsonl` re-parsing (`54,000+` ep/s OS page-cache shared mmap)!
      - Enforces unique `(media_type, media_idx)` physical asset IDs within every row (`0` cross-language asset co-occurrence)!
      - Supports natural partial sensory observation (`AGENTS.md §1.1.4`) on dual-sense (`av`) episodes!"""

    def __init__(
        self,
        name: str,
        dataset: Any,
        partial_sensory_drop: float = 0.10,
        pool_tag: str = "s1",
        replay_reserve_frac: float = 0.0,
        rank: int = 0,
        world_size: int = 1,
        max_episode_exposures: Optional[int] = None,
    ):
        self.name = name
        self.ds = dataset
        self.pool_tag = str(pool_tag)
        self.partial_sensory_drop = float(partial_sensory_drop) if dataset.split == "train" else 0.0
        self.num_episodes = int(dataset.num_episodes)
        self.total_tokens = int(dataset.toks.shape[0])
        self.replay_reserve_frac = max(0.0, min(0.5, float(replay_reserve_frac))) if dataset.split == "train" else 0.0
        if self.replay_reserve_frac > 0.0 and self.num_episodes >= 2:
            self.split_episode = max(1, min(self.num_episodes - 1, int(math.floor(self.num_episodes * (1.0 - self.replay_reserve_frac)))))
        else:
            self.split_episode = self.num_episodes
        rep_count = max(0, self.num_episodes - self.split_episode)
        if rep_count > 0:
            self._replay_ep_cursor = self.split_episode + int((int(rank) * rep_count) // max(1, int(world_size)))
        else:
            self._replay_ep_cursor = 0
        self.max_episode_exposures: Optional[int] = (
            int(max_episode_exposures) if max_episode_exposures is not None else None
        )
        self._ep_perm: Optional[np.ndarray] = None
        self._ep_cursor: int = 0
        self._ep_epoch: int = 0
        self._ep_deferred: List[int] = []
        self.episode_hit_counts: np.ndarray = np.zeros(self.num_episodes, dtype=np.int64)
        self.max_hits_observed: int = 0
        self.cap_reached: bool = False
        av_spec = getattr(dataset, "av_aud_spec", None)
        self._av_audible_cache: Optional[np.ndarray] = (
            np.full(int(av_spec.shape[0]), -1, dtype=np.int8)
            if av_spec is not None and getattr(av_spec, "ndim", 0) >= 1
            else None
        )
        self.last_sampled_episodes: List[int] = []

    def _has_audible_av_signal(self, midx: int) -> bool:
        """Defense-in-depth check: returns False iff `av_aud_spec[midx]` is silent (`max <= 1e-6`)."""
        if self._av_audible_cache is None or midx < 0 or midx >= int(self._av_audible_cache.shape[0]):
            return True
        cached = int(self._av_audible_cache[midx])
        if cached >= 0:
            return bool(cached)
        audible = bool(float(np.max(self.ds.av_aud_spec[midx])) > 1e-6)
        self._av_audible_cache[midx] = 1 if audible else 0
        return audible

    def _next_train_episode(self, rng: np.random.Generator, train_cap: int) -> int:
        """Draws the next non-replay episode via a per-epoch without-replacement shuffled permutation."""
        if self._ep_deferred:
            return int(self._ep_deferred.pop(0))
        if self._ep_perm is None or self._ep_cursor >= int(self._ep_perm.shape[0]):
            if self._ep_perm is not None:
                self._ep_epoch += 1
                if (
                    self.max_episode_exposures is not None
                    and self.max_episode_exposures > 0
                    and self._ep_epoch >= self.max_episode_exposures
                ):
                    self.cap_reached = True
            perm = rng.permutation(train_cap)
            if self._ep_epoch > 0 and train_cap > 1:
                hits = self.episode_hit_counts[:train_cap]
                if int(hits.min()) < int(hits.max()):
                    perm = perm[np.argsort(hits[perm], kind="stable")]
            self._ep_perm = perm
            self._ep_cursor = 0
        ep_i = int(self._ep_perm[self._ep_cursor])
        self._ep_cursor += 1
        return ep_i

    def estimate_packed_fill_factor(self, seq_len: int = 512, n_probe: int = 512) -> float:
        """Deterministically measures exact mean non-pad token fraction (`cur / seq_len`) per packed row on `offsets`."""
        if self.num_episodes <= 0 or seq_len <= 0:
            return 1.0
        offs_mm = self.ds.offsets
        rng = np.random.default_rng(20260512)
        max_attempts = max(24, seq_len // 10)
        tot_cur = 0
        for _ in range(max(1, int(n_probe))):
            cur = 0
            attempts = 0
            while cur + 20 < seq_len and attempts < max_attempts:
                attempts += 1
                ep_i = int(rng.integers(0, self.num_episodes))
                ep_len = int(offs_mm[ep_i + 1]) - int(offs_mm[ep_i])
                if ep_len < 4:
                    continue
                if cur > 0 and (cur + ep_len) > seq_len:
                    if cur >= seq_len // 2:
                        break
                    continue
                cur += min(ep_len, seq_len - cur)
            tot_cur += cur
        return float(max(0.50, min(1.0, tot_cur / float(max(1, n_probe * seq_len)))))

    def sample_packed_sensory_rows(
        self,
        rng: np.random.Generator,
        bsz: int,
        seq_len: int,
        apply_partial_drop: bool = True,
        is_replay: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[Tuple[Any, ...]]]]:
        """Returns `(x_out [B, L], y_out [B, L], loss_mask [B, L], row_media_events)`.
        Each item in `row_media_events[b]` is `(pool_tag, media_type, media_idx, vis_abs_pos, aud_abs_pos)`."""
        x_out = np.full((bsz, seq_len), ID_PAD, dtype=np.int64)
        y_out = np.full((bsz, seq_len), ID_PAD, dtype=np.int64)
        m_out = np.zeros((bsz, seq_len), dtype=np.float32)
        row_events: List[List[Tuple[Any, ...]]] = [[] for _ in range(bsz)]
        self.last_sampled_episodes = []

        if self.num_episodes == 0:
            return x_out, y_out, m_out, row_events

        drop_p = self.partial_sensory_drop if apply_partial_drop else 0.0
        toks_mm = self.ds.toks
        offs_mm = self.ds.offsets
        meta_mm = self.ds.meta  # [N, 6]: [media_type (0=img,1=aud,2=av), media_idx, lang_id, vis_pos, aud_pos, ans_start_rel]
        use_disjoint = self.replay_reserve_frac > 0.0 and self.split_episode < self.num_episodes
        train_cap = self.split_episode if use_disjoint else self.num_episodes
        is_train_draw = not (use_disjoint and is_replay)

        for b in range(bsz):
            cur = 0
            used_assets = set()
            row_deferred: List[int] = []
            attempts = 0
            max_attempts = max(24, seq_len // 10)
            while cur + 20 < seq_len and attempts < max_attempts:
                attempts += 1
                if is_train_draw:
                    ep_i = self._next_train_episode(rng, train_cap)
                else:
                    ep_i = int(self._replay_ep_cursor)
                    if ep_i < self.split_episode or ep_i >= self.num_episodes:
                        ep_i = self.split_episode
                    nxt_ep = ep_i + 1
                    self._replay_ep_cursor = nxt_ep if nxt_ep < self.num_episodes else self.split_episode
                m_row = meta_mm[ep_i]
                mtype = int(m_row[0])
                midx = int(m_row[1])
                asset_key = (mtype << 24) | midx
                if asset_key in used_assets:
                    if is_train_draw:
                        row_deferred.append(ep_i)
                    continue

                s0 = int(offs_mm[ep_i])
                s1 = int(offs_mm[ep_i + 1])
                ep_len = s1 - s0
                if ep_len < 4:
                    continue
                if cur > 0 and (cur + ep_len - 1) > seq_len:
                    if is_train_draw:
                        row_deferred.append(ep_i)
                    if cur >= seq_len // 2:
                        break
                    continue

                ep_toks = np.asarray(toks_mm[s0:s1], dtype=np.int64).copy()
                vp = int(m_row[3])
                ap = int(m_row[4])
                ans_start_rel = int(m_row[5])

                # Ensure every episode terminates with `ID_EOS (0)` so packed episodes 100% trigger EOS reset!
                if ep_toks[-1] != ID_EOS:
                    ep_toks = np.append(ep_toks, ID_EOS)
                    ep_len += 1

                # Natural partial sensory observation (`AGENTS.md §1.1.4`) on dual-sense `av` (`mtype == 2`) episodes:
                # Collapse entire sensory span to single-token `<|missing_vision|>` / `<|missing_audio|>` matching native layout!
                # Defense-in-depth guard: never drop vision on an `av` episode whose audio spectrogram is silent (`max <= 1e-6`).
                if drop_p > 0.0 and vp >= 0 and ap >= 0:
                    u = float(rng.random())
                    if u < 0.5 * drop_p:
                        if mtype != 2 or self._has_audible_av_signal(midx):
                            v_mark = (vp - 1) if (vp > 0 and ep_toks[vp - 1] == ID_VISION) else vp
                            v_end = vp + N_PERIPH_PULSES + N_FOVEA_PULSES
                            ep_toks = np.concatenate(
                                [ep_toks[:v_mark], np.array([ID_MISSING_VISION], dtype=np.int64), ep_toks[v_end:]]
                            )
                            removed = (v_end - v_mark) - 1
                            ep_len -= removed
                            if ap >= v_end:
                                ap -= removed
                            if ans_start_rel >= v_end:
                                ans_start_rel -= removed
                            vp = -1
                    elif u < drop_p:
                        a_mark = (ap - 1) if (ap > 0 and ep_toks[ap - 1] == ID_AUDIO) else ap
                        a_end = ap + N_AUDIO_PULSES
                        ep_toks = np.concatenate(
                            [ep_toks[:a_mark], np.array([ID_MISSING_AUDIO], dtype=np.int64), ep_toks[a_end:]]
                        )
                        removed = (a_end - a_mark) - 1
                        ep_len -= removed
                        if vp >= a_end:
                            vp -= removed
                        if ans_start_rel >= a_end:
                            ans_start_rel -= removed
                        ap = -1

                # Blocker-1 Fix: Write FULL `ep_len` tokens into `x_out` so `ID_EOS (0)` IS written to `x_out`
                # at `cur + ep_len - 1` (with `m_out = 0.0`), 100% triggering Weave 5-organ reset & GPT doc mask!
                if cur > 0 and (cur + ep_len) > seq_len:
                    if is_train_draw:
                        row_deferred.append(ep_i)
                    if cur >= seq_len // 2:
                        break
                    continue

                avail = min(ep_len, seq_len - cur)
                sup_s = max(0, ans_start_rel - 1)
                if avail == ep_len:
                    # Complete episode fits: `x_out[cur + ep_len - 1] == ID_EOS`, `m_out[cur + ep_len - 1] == 0.0`!
                    if (ep_len - 1) <= sup_s:
                        break
                    x_out[b, cur : cur + ep_len] = ep_toks[:ep_len]
                    y_out[b, cur : cur + ep_len - 1] = ep_toks[1:ep_len]
                    y_out[b, cur + ep_len - 1] = ID_PAD
                    m_out[b, cur + sup_s : cur + ep_len - 1] = 1.0
                    m_out[b, cur + ep_len - 1] = 0.0
                    valid_tok_span = ep_len - 1
                else:
                    # Truncated single episode (`cur == 0` and `ep_len > seq_len`)
                    if avail <= sup_s:
                        break
                    x_out[b, cur : cur + avail] = ep_toks[:avail]
                    y_out[b, cur : cur + avail] = ep_toks[1 : avail + 1]
                    m_out[b, cur + sup_s : cur + avail] = 1.0
                    valid_tok_span = avail

                # Multi-turn visual dialogue guard: if a 2nd+ turn `[ID_USER .. ID_ASSISTANT]` question span
                # appears after `ans_start_rel`, zero out `loss_mask` across the entire user prompt span
                # (`y_out[b, cur + rel_t - 1] == ep_toks[rel_t]`, inclusive of `ID_USER` through `ID_ASSISTANT`)!
                scan_lo = max(1, ans_start_rel)
                if valid_tok_span >= scan_lo and bool(np.any(ep_toks[scan_lo : valid_tok_span + 1] == ID_USER)):
                    in_user_q = False
                    for rel_t in range(scan_lo, valid_tok_span + 1):
                        tok_id = int(ep_toks[rel_t])
                        if tok_id == ID_USER:
                            in_user_q = True
                        if in_user_q:
                            m_out[b, cur + rel_t - 1] = 0.0
                            if tok_id == ID_ASSISTANT:
                                in_user_q = False

                vis_abs = (cur + vp) if (vp >= 0 and (cur + vp + N_PERIPH_PULSES + N_FOVEA_PULSES) <= cur + valid_tok_span) else -1
                aud_abs = (cur + ap) if (ap >= 0 and (cur + ap + N_AUDIO_PULSES) <= cur + valid_tok_span) else -1
                if vis_abs >= 0 or aud_abs >= 0:
                    row_events[b].append((self.pool_tag, mtype, midx, vis_abs, aud_abs))

                used_assets.add(asset_key)
                self.last_sampled_episodes.append(int(ep_i))
                self.episode_hit_counts[ep_i] += 1
                if is_train_draw:
                    hits_i = int(self.episode_hit_counts[ep_i])
                    if hits_i > self.max_hits_observed:
                        self.max_hits_observed = hits_i
                    if (
                        self.max_episode_exposures is not None
                        and self.max_episode_exposures > 0
                        and not self.cap_reached
                        and self._ep_perm is not None
                        and self._ep_cursor >= int(self._ep_perm.shape[0])
                        and not self._ep_deferred
                        and not row_deferred
                        and (self._ep_epoch + 1) >= self.max_episode_exposures
                    ):
                        self.cap_reached = True
                cur += avail
            if row_deferred:
                self._ep_deferred = row_deferred + self._ep_deferred
        return x_out, y_out, m_out, row_events


def assemble_media_pack_from_events(
    s1_pool: Optional[PackedMMapSensoryStage1Pool],
    batch_events: List[List[Tuple[Any, ...]]],
    s4_mm_pool: Optional[PackedMMapSensoryStage1Pool] = None,
    extra_mm_pools: Optional[Dict[str, PackedMMapSensoryStage1Pool]] = None,
) -> Optional[Dict[str, Any]]:
    """Slices raw uint8/fp16 sensory arrays directly from Stage-1 and/or Stage-4 multimodal zero-copy `.npy` memmaps
    into a single batched CPU->GPU `media_pack` dictionary (`0` `.npz` decompression!).
    Supports multi-pool `datasets_v3` 1F pools via optional `extra_mm_pools` (`pool_tag -> PackedMMapSensoryStage1Pool`)."""
    if s1_pool is None and s4_mm_pool is None and not extra_mm_pools:
        return None
    pool_lookup: Dict[str, PackedMMapSensoryStage1Pool] = {}
    if s1_pool is not None:
        siblings = getattr(s1_pool, "_sibling_pools", None)
        if isinstance(siblings, dict):
            pool_lookup.update(siblings)
    if extra_mm_pools:
        pool_lookup.update(extra_mm_pools)
    if s1_pool is not None:
        pool_lookup.setdefault(s1_pool.pool_tag, s1_pool)
        pool_lookup.setdefault("s1", s1_pool)
    if s4_mm_pool is not None:
        pool_lookup.setdefault(s4_mm_pool.pool_tag, s4_mm_pool)
        pool_lookup.setdefault("s4mm", s4_mm_pool)

    still_periph_parts: List[np.ndarray] = []
    still_fovea_parts: List[np.ndarray] = []
    still_spans: List[Tuple[int, int]] = []
    vid_parts: List[np.ndarray] = []
    vid_spans: List[Tuple[int, int]] = []
    aud_sp_parts: List[np.ndarray] = []
    aud_dt_parts: List[np.ndarray] = []
    aud_spans: List[Tuple[int, int]] = []

    # Fast-path grouped indexing by `(pool_tag, kind)` to avoid per-item numpy overhead
    still_by_tag: Dict[str, Tuple[List[int], List[Tuple[int, int]]]] = {}
    vid_by_tag: Dict[str, Tuple[List[int], List[Tuple[int, int]]]] = {}
    aud_only_by_tag: Dict[str, Tuple[List[int], List[Tuple[int, int]]]] = {}
    av_aud_by_tag: Dict[str, Tuple[List[int], List[Tuple[int, int]]]] = {}

    for b_i, ev_list in enumerate(batch_events):
        for ev in ev_list:
            if len(ev) == 5:
                ptag, mtype, midx, vis_abs, aud_abs = ev
            else:
                ptag = "s1"
                mtype, midx, vis_abs, aud_abs = ev
            pool_obj = pool_lookup.get(str(ptag))
            if pool_obj is None:
                continue
            if vis_abs >= 0:
                if mtype == 0:
                    idxs, sp = still_by_tag.setdefault(str(ptag), ([], []))
                    idxs.append(midx)
                    sp.append((b_i, vis_abs))
                elif mtype == 2:
                    idxs, sp = vid_by_tag.setdefault(str(ptag), ([], []))
                    idxs.append(midx)
                    sp.append((b_i, vis_abs))
            if aud_abs >= 0:
                if mtype == 1:
                    idxs, sp = aud_only_by_tag.setdefault(str(ptag), ([], []))
                    idxs.append(midx)
                    sp.append((b_i, aud_abs))
                elif mtype == 2:
                    idxs, sp = av_aud_by_tag.setdefault(str(ptag), ([], []))
                    idxs.append(midx)
                    sp.append((b_i, aud_abs))

    for ptag, (idxs, sp) in still_by_tag.items():
        p_obj = pool_lookup[ptag]
        still_periph_parts.append(np.asarray(p_obj.ds.img_periph[idxs], dtype=np.uint8))
        still_fovea_parts.append(np.asarray(p_obj.ds.img_fovea[idxs], dtype=np.uint8))
        still_spans.extend(sp)

    for ptag, (idxs, sp) in vid_by_tag.items():
        p_obj = pool_lookup[ptag]
        vid_parts.append(np.asarray(p_obj.ds.av_video[idxs], dtype=np.uint8))
        vid_spans.extend(sp)

    for ptag, (idxs, sp) in aud_only_by_tag.items():
        p_obj = pool_lookup[ptag]
        aud_sp_parts.append(np.asarray(p_obj.ds.aud_spec[idxs], dtype=np.float16))
        aud_dt_parts.append(np.asarray(p_obj.ds.aud_dts[idxs], dtype=np.float16))
        aud_spans.extend(sp)

    for ptag, (idxs, sp) in av_aud_by_tag.items():
        p_obj = pool_lookup[ptag]
        aud_sp_parts.append(np.asarray(p_obj.ds.av_aud_spec[idxs], dtype=np.float16))
        aud_dt_parts.append(np.asarray(p_obj.ds.av_aud_dts[idxs], dtype=np.float16))
        aud_spans.extend(sp)

    if not still_spans and not vid_spans and not aud_spans:
        return None

    def media_tensor(parts: List[np.ndarray]) -> Optional[torch.Tensor]:
        if not parts:
            return None
        # Advanced indexing already copied each block out of the memory map.
        return torch.from_numpy(parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0))

    return {
        "has_any": True,
        "still_periph": media_tensor(still_periph_parts),
        "still_fovea": media_tensor(still_fovea_parts),
        "still_spans": still_spans,
        "video_frames": media_tensor(vid_parts),
        "video_spans": vid_spans,
        "audio_spec": media_tensor(aud_sp_parts),
        "audio_dts": media_tensor(aud_dt_parts),
        "audio_spans": aud_spans,
    }

class ShardPoolMMap:
    """Zero-copy memory-mapped `.npy` (`uint16`) shard pool (masks cross-`<|eos|>` boundaries AND
    `[ID_USER .. ID_ASSISTANT]` user-prompt spans with cross-window lookback!)."""

    def __init__(
        self,
        name: str,
        files: List[Path],
        expected_split: Optional[str] = None,
        replay_reserve_frac: float = 0.0,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.name = name
        self.files = [Path(f) for f in files]
        assert "bilingual_bridge" not in name.lower(), f"FORBIDDEN Charter-violating translation pool: {name}"
        for f in self.files:
            assert "DO_NOT_USE" not in str(f), f"FORBIDDEN dirty shard path: {f}"
            assert "bilingual_bridge" not in str(f).lower(), f"FORBIDDEN Charter-violating translation shard: {f}"
            if expected_split == "train":
                fn_low = f.name.lower()
                assert fn_low.startswith("train_") and ("val" not in fn_low) and ("test" not in fn_low), (
                    f"FATAL VAL/TEST LEAKAGE BLOCKED in train pool {name!r}: {f}"
                )
            elif expected_split == "val":
                fn_low = f.name.lower()
                assert fn_low.startswith("val_"), f"Expected val_*.npy in val pool {name!r}, got {f}"
        def _load_shard_array(path: Path) -> np.ndarray:
            if path.name.lower().endswith(".npy.zst"):
                import io
                try:
                    import zstandard as zstd
                    with open(path, "rb") as fh:
                        raw_bytes = zstd.ZstdDecompressor().stream_reader(fh).read()
                except ImportError:
                    import subprocess
                    raw_bytes = subprocess.check_output(["zstd", "-dc", str(path)])
                arr = np.load(io.BytesIO(raw_bytes))
                arr.setflags(write=False)
                return arr
            return np.load(str(path), mmap_mode="r")

        self.arrays = [_load_shard_array(f) for f in self.files]
        self.lengths = np.asarray([int(a.shape[0]) for a in self.arrays], dtype=np.int64)
        self.cum_lengths = np.cumsum(self.lengths)
        self.total_tokens = int(self.lengths.sum())
        self.replay_reserve_frac = (
            max(0.0, min(0.5, float(replay_reserve_frac))) if expected_split != "val" else 0.0
        )
        self.split_tokens = np.asarray(
            [
                int(math.floor(int(L) * (1.0 - self.replay_reserve_frac))) if self.replay_reserve_frac > 0.0 else int(L)
                for L in self.lengths.tolist()
            ],
            dtype=np.int64,
        )
        self._replay_cursors: List[int] = []
        ws = max(1, int(world_size))
        rk = int(rank)
        for si, L in enumerate(self.lengths.tolist()):
            sp = int(self.split_tokens[si])
            rep_len = max(0, int(L) - sp)
            if self.replay_reserve_frac > 0.0 and rep_len > 0:
                self._replay_cursors.append(sp + int((rk * rep_len) // ws))
            else:
                self._replay_cursors.append(sp)
        self.last_sampled_spans: List[Tuple[int, int, int]] = []
        self._shard_tables: Dict[Tuple[int, bool, bool], Tuple[np.ndarray, np.ndarray]] = {}

    def _valid_shards_for_span(self, span: int, is_replay: bool = False) -> np.ndarray:
        if self.replay_reserve_frac <= 0.0:
            return np.where(self.lengths > span + 16)[0]
        if not is_replay:
            vs = np.where(self.split_tokens > span + 16)[0]
            if vs.size == 0:
                vs = np.where(self.split_tokens >= span)[0]
            if vs.size == 0:
                vs = np.where(self.lengths > span + 16)[0]
            return vs
        rep_lens = self.lengths - self.split_tokens
        vs = np.where(rep_lens >= span)[0]
        if vs.size == 0:
            vs = np.where(self.lengths > span + 16)[0]
        return vs

    def _shard_sampling_table(
        self, span: int, is_replay: bool, *, pageflip: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        pageflip_margin = pageflip and self.replay_reserve_frac <= 0.0
        key = (span, is_replay, pageflip_margin)
        cached = self._shard_tables.get(key)
        if cached is not None:
            return cached
        if pageflip_margin:
            seq_len = span - 1
            valid = np.where(self.lengths > seq_len + 32)[0]
        else:
            valid = self._valid_shards_for_span(span, is_replay=is_replay)
        probs = self.lengths[valid].astype(np.float64)
        probs /= probs.sum()
        if len(self._shard_tables) >= 16:
            self._shard_tables.pop(next(iter(self._shard_tables)))
        self._shard_tables[key] = (valid, probs)
        return valid, probs

    def _sample_offset_for_shard(
        self,
        rng: np.random.Generator,
        si: int,
        span: int,
        is_replay: bool = False,
    ) -> int:
        L = int(self.lengths[si])
        if self.replay_reserve_frac <= 0.0:
            return int(rng.integers(0, max(1, L - span)))
        split_tok = int(self.split_tokens[si])
        if not is_replay:
            if split_tok >= span:
                return int(rng.integers(0, max(1, split_tok - span + 1)))
            return int(rng.integers(0, max(1, L - span)))
        if (L - split_tok) >= span:
            rep_lo = split_tok
            rep_hi_incl = L - span
            cur = int(self._replay_cursors[si])
            if cur < rep_lo or cur > rep_hi_incl:
                cur = rep_lo
            nxt = cur + max(1, span - 1)
            self._replay_cursors[si] = nxt if nxt <= rep_hi_incl else rep_lo
            return cur
        return int(rng.integers(0, max(1, L - span)))

    @staticmethod
    def compute_loss_mask_with_lookback(
        arr: np.ndarray,
        off: int,
        chunk: np.ndarray,
        lookback: int = 8192,
    ) -> np.ndarray:
        """Computes exact per-position `loss_mask` for `xs = chunk[:-1], ys = chunk[1:]` (aligned with Stage-1 L646-656):
          - Cross-window lookback over `arr[max(0, off - lookback) : off + 1]` finds the latest delimiter in
            `{ID_EOS(0), ID_USER(2), ID_ASSISTANT(3)}` to determine whether `chunk[0]` begins inside a `<|user|>` span;
          - Masks the closed interval on `ys[t]` from predicting `ID_USER (2)` through predicting `ID_ASSISTANT (3)`
            (or `ID_EOS (0)` if a turn ends early) to `0.0`, resuming `1.0` at `xs[t] == ID_ASSISTANT` (first answer token);
          - Keeps `xs[t] == ID_EOS (0)` masked to `0.0` so cross-document boundaries are never memorized."""
        xs = chunk[:-1]
        ys = chunk[1:]
        mask = (xs != ID_EOS).astype(np.float32)

        c0 = int(chunk[0])
        if c0 == ID_USER:
            in_user = True
        elif c0 == ID_ASSISTANT or c0 == ID_EOS:
            in_user = False
        else:
            lb_lo = max(0, int(off) - int(lookback))
            prefix = arr[lb_lo : int(off) + 1]
            is_delim = (prefix == ID_EOS) | (prefix == ID_USER) | (prefix == ID_ASSISTANT)
            idx_rev = int(np.argmax(is_delim[::-1]))
            last_idx = (int(prefix.shape[0]) - 1) - idx_rev
            in_user = bool(is_delim[last_idx]) and (int(prefix[last_idx]) == ID_USER)

        if not in_user and not bool(np.any(ys == ID_USER)):
            return mask

        delim_pos = np.flatnonzero((ys == ID_USER) | (ys == ID_ASSISTANT) | (ys == ID_EOS))
        cur_in_user = in_user
        span_start = 0 if cur_in_user else -1
        for pos in delim_pos.tolist():
            yt = int(ys[pos])
            if yt == ID_USER:
                if not cur_in_user:
                    cur_in_user = True
                    span_start = pos
            elif yt == ID_ASSISTANT or yt == ID_EOS:
                if cur_in_user:
                    mask[span_start : pos + 1] = 0.0
                    cur_in_user = False
                    span_start = -1
        if cur_in_user and span_start >= 0:
            mask[span_start:] = 0.0
        return mask

    def sample_one_cold_window(
        self,
        rng: np.random.Generator,
        seq_len: int,
        max_retries: int = 8,
        is_replay: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Samples one cold text window `(x, y, loss_mask)` with cross-window `<|user|>` lookback and automatic
        resampling (up to `max_retries`) if a random `off` lands wholly inside a long user prompt (`ms.sum() == 0`)."""
        span = seq_len + 1
        valid_shards, probs = self._shard_sampling_table(span, is_replay)
        si = int(rng.choice(valid_shards, p=probs))
        arr = self.arrays[si]
        chunk = np.empty((span,), dtype=np.int64)
        m_row = np.zeros((seq_len,), dtype=np.float32)
        off = 0
        for _ in range(max(1, int(max_retries))):
            off = self._sample_offset_for_shard(rng, si, span, is_replay=is_replay)
            chunk = arr[off : off + span].astype(np.int64)
            m_row = self.compute_loss_mask_with_lookback(arr, off, chunk)
            if float(m_row.sum()) > 0.0:
                break
        self.last_sampled_spans = [(si, int(off), int(off + span))]
        return chunk[:-1], chunk[1:], m_row

    def sample_sequences_with_mask(
        self,
        rng: np.random.Generator,
        bsz: int,
        seq_len: int,
        max_retries: int = 8,
        is_replay: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        span = seq_len + 1
        x_out = np.empty((bsz, seq_len), dtype=np.int64)
        y_out = np.empty((bsz, seq_len), dtype=np.int64)
        m_out = np.empty((bsz, seq_len), dtype=np.float32)
        valid_shards, probs = self._shard_sampling_table(span, is_replay)
        chosen_s = rng.choice(valid_shards, size=bsz, replace=True, p=probs)
        spans_rec: List[Tuple[int, int, int]] = []
        for i, si in enumerate(chosen_s):
            si_i = int(si)
            arr = self.arrays[si_i]
            chunk = np.empty((span,), dtype=np.int64)
            m_row = np.zeros((seq_len,), dtype=np.float32)
            off = 0
            for _ in range(max(1, int(max_retries))):
                off = self._sample_offset_for_shard(rng, si_i, span, is_replay=is_replay)
                chunk = arr[off : off + span].astype(np.int64)
                m_row = self.compute_loss_mask_with_lookback(arr, off, chunk)
                if float(m_row.sum()) > 0.0:
                    break
            spans_rec.append((si_i, int(off), int(off + span)))
            x_out[i] = chunk[:-1]
            y_out[i] = chunk[1:]
            m_out[i] = m_row
        self.last_sampled_spans = spans_rec
        return x_out, y_out, m_out

    def sample_sequences(self, rng: np.random.Generator, bsz: int, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
        x_out, y_out, _ = self.sample_sequences_with_mask(rng, bsz, seq_len)
        return x_out, y_out

    def fixed_eval_batches_with_mask(
        self, n_batches: int, bsz: int, seq_len: int, seed: int = 777
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(seed)
        return [self.sample_sequences_with_mask(rng, bsz, seq_len) for _ in range(n_batches)]

    def fixed_eval_batches(self, n_batches: int, bsz: int, seq_len: int, seed: int = 777) -> List[Tuple[np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(seed)
        return [self.sample_sequences(rng, bsz, seq_len) for _ in range(n_batches)]


def _normalize_row_loss_mask(raw_mask: np.ndarray, max_token_boost: float = 1.5) -> np.ndarray:
    """Bounded row-balanced supervision mask (Warning-3 fix): prevents short-answer Stage-1 rows from
    receiving runaway `4x–8x` per-token gradient amplification (caps boost at `max_token_boost=1.5`)!"""
    row_means = raw_mask.mean(axis=-1, keepdims=True)
    scale = np.minimum(float(max_token_boost), 1.0 / np.maximum(row_means, 1e-6))
    normed = np.where(row_means > 1e-6, raw_mask * scale, 0.0)
    return normed.astype(np.float32)


class DevelopmentalV24576Stream:
    """Byte-identical developmental data stream supporting BOTH:
      1. Legacy `data_world/` (`Stage 1 packed_ddp_v24576 -> Stage 2 -> Stage 3`);
      2. New S3 South-Slope Pyramid (`--pyramid-root`, `pyramid_v1_bpe/` or `pyramid_v1_native/`):
         Full 5-stage curriculum (`Stage 0 SSL` + `Stage 1` 211K/278K real AV/Img/Aud -> `Stage 2` -> `Stage 3`
         -> `Stage 4` late `8%-12%` cosine taste annealing incl. `multimodal` cartoon/painting dual-pathway retina),
         lifelong `>= 4%` sensory revisit floor, `<= 3.5x` per-pool epoch cap, strict anti-val leakage guard."""

    def __init__(
        self,
        data_root: Path,
        cache_dir: Path,
        rank: int = 0,
        world_size: int = 1,
        is_ddp: bool = False,
        vocab_size: int = 24576,
        warmup_frac: float = 0.02,
        stage1_end_frac: float = 0.04,
        stage2_end_frac: float = 0.18,
        sensory_revisit_floor: float = 0.04,
        partial_sensory_drop: float = 0.10,
        total_tokens_budget: int = 3_650_000_000,
        max_epochs_per_pool: float = 3.5,
        stage1_max_epochs: float = 10.0,
        seed: int = 2026,
        pyramid_root: Optional[Path] = None,
        stage4_start_frac: float = 0.86,
        stage4_ramp_width: float = 0.03,
        stage4_peak_weight: float = 0.92,
        fixed_stage_mix: Optional[Tuple[float, float, float, float]] = None,
        enable_p0_v2_pools: bool = False,
        include_v3_pools: bool = False,
        include_v4_pools: bool = False,
        include_v5_pools: bool = False,
        include_v6_pools: bool = False,
        include_v7_pools: bool = False,
        include_v8_pools: bool = False,
        include_v9_dclm_pools: bool = False,
        sft_pool_dir: Optional[Path] = None,
        sft_mix_weight: float = 0.85,
        s3_symbol_bind_pool_dir: Optional[Path] = None,
        s3_symbol_bind_weight: float = 0.0,
        m04_pool_dir: Optional[Path] = None,
        m04_weight: float = 0.0,
        m04_max_epochs: float = 1.0,
        curriculum_mode: str = "steep_v1",
        spaced_replay: bool = False,
        spaced_replay_period: int = 500,
        spaced_replay_len: int = 40,
        balanced_s1_mid: Optional[float] = None,
        stage1_max_episodes: Optional[int] = None,
    ):
        curriculum_mode_clean = str(curriculum_mode).strip()
        if curriculum_mode_clean not in CURRICULUM_MODES:
            raise ValueError(
                f"Unknown curriculum_mode={curriculum_mode!r}; expected one of {CURRICULUM_MODES}"
            )
        self.curriculum_mode: str = curriculum_mode_clean
        self.spaced_replay: bool = bool(spaced_replay)
        self.spaced_replay_period: int = max(1, int(spaced_replay_period))
        self.spaced_replay_len: int = max(0, int(spaced_replay_len))
        self.spaced_replay_reserve_frac: float = 0.15 if self.spaced_replay else 0.0
        self.spaced_replay_pulses_served: int = 0
        self.data_root = Path(data_root)
        self.pyramid_root: Optional[Path] = Path(pyramid_root) if pyramid_root is not None and str(pyramid_root).strip() else None
        self.is_pyramid_mode = self.pyramid_root is not None
        self.enable_p0_v2_pools = bool(enable_p0_v2_pools)
        self.include_v3_pools = bool(include_v3_pools)
        self.include_v4_pools = bool(include_v4_pools)
        self.include_v5_pools = bool(include_v5_pools)
        self.include_v6_pools = bool(include_v6_pools)
        self.include_v7_pools = bool(include_v7_pools)
        self.include_v8_pools = bool(include_v8_pools)
        self.include_v9_dclm_pools = bool(include_v9_dclm_pools)
        if self.enable_p0_v2_pools and not self.is_pyramid_mode:
            raise ValueError("--enable-p0-v2-pools requires --pyramid-root (pyramid_v1_bpe)")
        if self.include_v3_pools and not self.is_pyramid_mode:
            raise ValueError("--include-v3-pools requires --pyramid-root (pyramid_v1_bpe)")
        if self.include_v4_pools and not self.is_pyramid_mode:
            raise ValueError("--include-v4-pools requires --pyramid-root (pyramid_v1_bpe)")
        if self.include_v5_pools and not self.is_pyramid_mode:
            raise ValueError("--include-v5-pools requires --pyramid-root (pyramid_v1_bpe)")
        if self.include_v6_pools and not self.is_pyramid_mode:
            raise ValueError("--include-v6-pools requires --pyramid-root (pyramid_v1_bpe)")
        if self.include_v7_pools and not self.is_pyramid_mode:
            raise ValueError("--include-v7-pools requires --pyramid-root (pyramid_v1_bpe)")
        if self.include_v8_pools and not self.is_pyramid_mode:
            raise ValueError("--include-v8-pools requires --pyramid-root (pyramid_v1_bpe)")
        if self.include_v9_dclm_pools and not self.is_pyramid_mode:
            raise ValueError("--include-v9-dclm-pools requires --pyramid-root (pyramid_v1_bpe)")
        self.sft_pool_dir: Optional[Path] = (
            Path(sft_pool_dir) if sft_pool_dir is not None and str(sft_pool_dir).strip() else None
        )
        self.sft_mix_weight: float = float(sft_mix_weight)
        self.sft_train_pool: Optional[ShardPoolMMap] = None
        self.sft_val_pool: Optional[ShardPoolMMap] = None
        self.s3_symbol_bind_pool_dir: Optional[Path] = (
            Path(s3_symbol_bind_pool_dir)
            if s3_symbol_bind_pool_dir is not None and str(s3_symbol_bind_pool_dir).strip()
            else None
        )
        self.s3_symbol_bind_weight: float = float(s3_symbol_bind_weight)
        self.s3_symbol_bind_train_pool: Optional[ShardPoolMMap] = None
        self.m04_pool_dir: Optional[Path] = (
            Path(m04_pool_dir)
            if m04_pool_dir is not None and str(m04_pool_dir).strip()
            else None
        )
        self.m04_weight: float = float(m04_weight)
        self.m04_max_epochs: float = float(m04_max_epochs)
        self.m04_train_pools: List[ShardPoolMMap] = []
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.vocab_size = int(vocab_size)
        self.warmup_frac = float(warmup_frac)
        self.stage1_end_frac = float(stage1_end_frac)
        self.stage2_end_frac = float(stage2_end_frac)
        self.sensory_revisit_floor = max(0.0, min(1.0, float(sensory_revisit_floor)))
        self.balanced_s1_mid: Optional[float] = (
            max(0.0, min(1.0, float(balanced_s1_mid))) if balanced_s1_mid is not None else None
        )
        self._balanced_s1_start: Optional[float] = None
        self.stage1_max_episodes: Optional[int] = (
            int(stage1_max_episodes) if (stage1_max_episodes is not None and int(stage1_max_episodes) > 0) else None
        )
        self.stage2_s1_revisit_peak = 0.08 if self.is_pyramid_mode else 0.12
        self.stage2_revisit_floor = 0.035 if self.is_pyramid_mode else 0.10
        self.stage4_start_frac = max(0.50, min(0.96, float(stage4_start_frac)))
        self.stage4_ramp_width = max(0.005, min(0.20, float(stage4_ramp_width)))
        self.stage4_peak_weight = max(0.10, min(0.92, float(stage4_peak_weight)))
        self._raw_fixed_stage_mix: Optional[Tuple[float, float, float, float]] = (
            tuple(float(x) for x in fixed_stage_mix) if fixed_stage_mix is not None else None
        )
        self.fixed_stage_mix: Optional[Tuple[float, float, float, float]] = None
        self.total_tokens_budget = int(total_tokens_budget)
        self.max_epochs_per_pool = float(max_epochs_per_pool)
        self.stage1_max_epochs = float(stage1_max_epochs)
        self.s1_packed_fill_factor: float = 1.0
        self.seed = int(seed)

        self.s1_train_pool: Optional[PackedMMapSensoryStage1Pool] = None
        self.s1_val_pool: Optional[PackedMMapSensoryStage1Pool] = None
        self.s1_pools_by_tag: Dict[str, PackedMMapSensoryStage1Pool] = {}
        self.s1_val_pools_by_tag: Dict[str, PackedMMapSensoryStage1Pool] = {}
        self._v3_global_weights: Dict[str, float] = {}
        self._v3_stage_weights: Tuple[float, float, float, float] = (0.02, 0.50, 0.38, 0.10)
        self.s4_mm_train_pool: Optional[PackedMMapSensoryStage1Pool] = None
        self.s4_mm_val_pool: Optional[PackedMMapSensoryStage1Pool] = None
        self.s4_mm_weight_in_stage4: float = 0.0
        self.pool_planned_epochs: Dict[str, float] = {}
        self.pool_effective_weights: Dict[str, float] = {}

        self.stage_train_pools: Dict[str, List[Tuple[Any, float]]] = {"stage1": [], "stage2": [], "stage3": [], "stage4": []}
        self.stage_val_pools: Dict[str, List[Any]] = {"stage1": [], "stage2": [], "stage3": [], "stage4": []}

        if self.is_pyramid_mode:
            assert self.pyramid_root is not None and self.pyramid_root.is_dir(), (
                f"--pyramid-root directory not found: {self.pyramid_root}"
            )
            if is_v3_datasets_mode(self.curriculum_mode):
                self._init_datasets_v3_pools(partial_sensory_drop=partial_sensory_drop)
            else:
                self._init_pyramid_v1_pools(partial_sensory_drop=partial_sensory_drop)
        else:
            # Legacy `data_world/` loader (100% backward compatible!)
            max_adapt_tr_toks = 0 if self.vocab_size == 288 else (45_000_000 if self.vocab_size != 24576 else 0)
            if self.vocab_size != 24576 and is_ddp and dist.is_initialized():
                if self.rank == 0:
                    raw_s1 = self.data_root / "stage1_unified_184m" / "packed_ddp_v24576"
                    if (raw_s1 / "loader.py").is_file():
                        ensure_adapted_stage1_packed_dir(self.data_root, self.vocab_size)
                    for _, rel_dir, _ in list(STAGE2_POOLS_V24576) + list(STAGE3_POOLS_V24576):
                        d = self.data_root / rel_dir
                        if d.exists():
                            tr_src_list = sorted(d.glob("train_*.npy"))
                            if self.vocab_size != 288:
                                tr_src_list = tr_src_list[:1]
                            for fp in tr_src_list:
                                ensure_adapted_1d_shard(self.data_root, fp, self.vocab_size, max_src_tokens=max_adapt_tr_toks)
                            for fp in sorted(d.glob("val_*.npy")):
                                ensure_adapted_1d_shard(self.data_root, fp, self.vocab_size, max_src_tokens=0)
                dist.barrier()

            ds_tr = _load_stage1_packed_dataset(self.data_root, split="train", vocab_size=self.vocab_size)
            ds_va = _load_stage1_packed_dataset(self.data_root, split="val", vocab_size=self.vocab_size)
            if ds_tr is not None and ds_tr.num_episodes > 0:
                self.s1_train_pool = PackedMMapSensoryStage1Pool(
                    f"s1_packed_ddp_v{self.vocab_size}",
                    ds_tr,
                    partial_sensory_drop=partial_sensory_drop,
                    pool_tag="s1",
                    replay_reserve_frac=self.spaced_replay_reserve_frac,
                    rank=self.rank,
                    world_size=self.world_size,
                )
                self.stage_train_pools["stage1"].append((self.s1_train_pool, 1.0))
            if ds_va is not None and ds_va.num_episodes > 0:
                self.s1_val_pool = PackedMMapSensoryStage1Pool(
                    f"s1_packed_ddp_v{self.vocab_size}_val", ds_va, partial_sensory_drop=0.0, pool_tag="s1"
                )
                self.stage_val_pools["stage1"].append(self.s1_val_pool)

            for stage_key, pool_specs in (("stage2", STAGE2_POOLS_V24576), ("stage3", STAGE3_POOLS_V24576)):
                for name, rel_dir, weight in pool_specs:
                    d = self.data_root / rel_dir
                    if d.exists():
                        raw_tr = sorted(d.glob("train_*.npy"))
                        raw_va = sorted(d.glob("val_*.npy"))
                        if self.vocab_size != 24576:
                            tr_src_use = raw_tr if self.vocab_size == 288 else raw_tr[:1]
                            tr_f = [ensure_adapted_1d_shard(self.data_root, fp, self.vocab_size, max_src_tokens=max_adapt_tr_toks) for fp in tr_src_use]
                            va_f = [ensure_adapted_1d_shard(self.data_root, fp, self.vocab_size, max_src_tokens=0) for fp in raw_va]
                        else:
                            tr_f, va_f = raw_tr, raw_va
                        if tr_f:
                            self.stage_train_pools[stage_key].append(
                                (
                                    ShardPoolMMap(
                                        name,
                                        tr_f,
                                        expected_split="train",
                                        replay_reserve_frac=self.spaced_replay_reserve_frac,
                                        rank=self.rank,
                                        world_size=self.world_size,
                                    ),
                                    weight,
                                )
                            )
                        if va_f:
                            self.stage_val_pools[stage_key].append(ShardPoolMMap(f"{name}_val", va_f, expected_split="val"))

        if self.sft_pool_dir is not None:
            if not (0.0 < self.sft_mix_weight <= 1.0):
                raise ValueError(f"--sft-mix-weight must be in (0.0, 1.0], got {self.sft_mix_weight}")
            if not self.sft_pool_dir.is_dir():
                raise FileNotFoundError(f"--sft-pool-dir directory not found: {self.sft_pool_dir}")
            sft_tr_f = sorted(self.sft_pool_dir.glob("train_*.npy"))
            if not sft_tr_f:
                raise FileNotFoundError(f"--sft-pool-dir found no train_*.npy shards in {self.sft_pool_dir}")
            self.sft_train_pool = ShardPoolMMap(
                "s4_clean_sft_v1",
                sft_tr_f,
                expected_split="train",
                replay_reserve_frac=self.spaced_replay_reserve_frac,
                rank=self.rank,
                world_size=self.world_size,
            )
            sft_va_f = sorted(self.sft_pool_dir.glob("val_*.npy"))
            if sft_va_f:
                self.sft_val_pool = ShardPoolMMap("s4_clean_sft_v1_val", sft_va_f, expected_split="val")
                self.stage_val_pools["stage4"].append(self.sft_val_pool)

        if self.curriculum_mode in ("wiki_in_2f", "balanced_plateau", "reasoning_anneal"):
            self._relocate_wiki_pools_to_stage2_train_only()

        if self.s3_symbol_bind_pool_dir is not None and self.s3_symbol_bind_weight > 0.0:
            if not (0.0 < self.s3_symbol_bind_weight <= 0.25):
                raise ValueError(
                    f"--s3-symbol-bind-weight must be in (0.0, 0.25], got {self.s3_symbol_bind_weight}"
                )
            if not self.s3_symbol_bind_pool_dir.is_dir():
                raise FileNotFoundError(
                    f"--s3-symbol-bind-pool-dir directory not found: {self.s3_symbol_bind_pool_dir}"
                )
            sb_va_f = sorted(self.s3_symbol_bind_pool_dir.glob("val_*.npy")) + sorted(
                self.s3_symbol_bind_pool_dir.glob("test_*.npy")
            )
            assert not sb_va_f, f"s3_symbol_bind_pool_dir must NEVER contain val/test shards: {sb_va_f}"
            sb_tr_f = sorted(self.s3_symbol_bind_pool_dir.glob("train_*.npy"))
            if not sb_tr_f:
                raise FileNotFoundError(
                    f"--s3-symbol-bind-pool-dir found no train_*.npy shards in {self.s3_symbol_bind_pool_dir}"
                )
            self.s3_symbol_bind_train_pool = ShardPoolMMap(
                "s3_symbol_bind_micro",
                sb_tr_f,
                expected_split="train",
                replay_reserve_frac=self.spaced_replay_reserve_frac,
                rank=self.rank,
                world_size=self.world_size,
            )
            cur_s3_w = sum(float(w) for _, w in self.stage_train_pools["stage3"])
            base_s3_w = cur_s3_w if cur_s3_w > 1e-12 else 1.0
            sb_raw_w = base_s3_w * (self.s3_symbol_bind_weight / max(1e-9, 1.0 - self.s3_symbol_bind_weight))
            self.stage_train_pools["stage3"].append((self.s3_symbol_bind_train_pool, float(sb_raw_w)))

        if self.m04_pool_dir is not None and self.m04_weight > 0.0:
            if not (0.0 < self.m04_weight <= 0.25):
                raise ValueError(
                    f"--m04-weight must be in (0.0, 0.25], got {self.m04_weight}"
                )
            if not (0.0 < self.m04_max_epochs <= 1.0):
                raise ValueError(
                    f"--m04-max-epochs must be in (0.0, 1.0] (strict <= 1.0 epoch cap), got {self.m04_max_epochs}"
                )
            if not self.m04_pool_dir.is_dir():
                raise FileNotFoundError(
                    f"--m04-pool-dir directory not found: {self.m04_pool_dir}"
                )
            # Discover train_*.npy / train_*.npy.zst either directly in m04_pool_dir or in immediate sub-pools
            # (e.g., results/m04_2k/staging/2f_narrative_social/{2f_synthetic_m04_qa,2f_synthetic_m04_text}).
            # Strictly loads ONLY train_* shards (ZERO val/test touching; ShardPoolMMap enforces dialogue masking).
            m04_groups: List[Tuple[str, List[Path]]] = []
            direct_tr = sorted(self.m04_pool_dir.glob("train_*.npy")) + sorted(self.m04_pool_dir.glob("train_*.npy.zst"))
            if direct_tr:
                m04_groups.append((self.m04_pool_dir.name or "m04_2k", direct_tr))
            else:
                for sub_d in sorted(self.m04_pool_dir.iterdir()):
                    if not sub_d.is_dir():
                        continue
                    sub_tr = sorted(sub_d.glob("train_*.npy")) + sorted(sub_d.glob("train_*.npy.zst"))
                    if sub_tr:
                        m04_groups.append((sub_d.name, sub_tr))
            if not m04_groups:
                raise FileNotFoundError(
                    f"--m04-pool-dir found no train_*.npy or train_*.npy.zst shards under {self.m04_pool_dir}"
                )
            m04_loaded: List[ShardPoolMMap] = []
            for g_name, g_files in m04_groups:
                g_pool = ShardPoolMMap(
                    g_name,
                    g_files,
                    expected_split="train",
                    replay_reserve_frac=0.0,
                    rank=self.rank,
                    world_size=self.world_size,
                )
                g_pool.max_epochs_override = float(self.m04_max_epochs)
                m04_loaded.append(g_pool)
            self.m04_train_pools = m04_loaded
            tot_m04_toks = float(max(1, sum(p.total_tokens for p in m04_loaded)))
            cur_s2_w = sum(float(w) for _, w in self.stage_train_pools["stage2"])
            base_s2_w = cur_s2_w if cur_s2_w > 1e-12 else 1.0
            m04_raw_w_total = base_s2_w * (self.m04_weight / max(1e-9, 1.0 - self.m04_weight))
            for g_pool in m04_loaded:
                frac_g = float(g_pool.total_tokens) / tot_m04_toks
                self.stage_train_pools["stage2"].append((g_pool, float(m04_raw_w_total * frac_g)))

        self.has_stage4 = bool(len(self.stage_train_pools["stage4"]) > 0 or self.s4_mm_train_pool is not None)
        assert (
            len(self.stage_train_pools["stage1"]) > 0
            or len(self.stage_train_pools["stage2"]) > 0
            or len(self.stage_train_pools["stage3"]) > 0
            or self.has_stage4
        ), f"No shards found under {self.pyramid_root or self.data_root}!"
        self._apply_pool_epoch_caps()

    def _init_datasets_v3_pools(self, partial_sensory_drop: float) -> None:
        """Mounts clean `datasets_v3/` warehouse (`0F / 1F / 2F / 3F / 4F`) for `curriculum_mode == 'gen2_v3_30b'`.
        Strictly separates `train_*.npy` from `val_*.npy` (ZERO val/test shard touching in train pools!) and
        enforces non-diluted explicit weights with `<= max_epochs_per_pool` (default `3.5`) via
        `validate_v3_epoch_budget()`."""
        assert self.pyramid_root is not None
        pr = self.pyramid_root
        floor_to_stage = {"1f": "stage1", "2f": "stage2", "3f": "stage3", "4f": "stage4"}

        for pname, spec in DATASETS_V3_POOLS.items():
            fl = str(spec["floor"])
            if fl not in floor_to_stage:
                continue
            raw_w = float(GEN2_V3_30B_WEIGHTS.get(pname, 0.0))
            if raw_w <= 0.0:
                continue
            st_key = floor_to_stage[fl]
            pdir = pr / str(spec["rel_dir"])
            if not pdir.is_dir():
                continue

            if spec["modality"] == "sensory_1f":
                req_tr = [pdir / name for name in stage1_files("train")]
                if all(p.is_file() for p in req_tr):
                    ds_tr = PyramidStage1MMapDataset(pdir, split="train", max_episodes=self.stage1_max_episodes)
                    if ds_tr.num_episodes > 0:
                        ptag = f"s1:{pname}"
                        pool_obj = PackedMMapSensoryStage1Pool(
                            pname,
                            ds_tr,
                            partial_sensory_drop=partial_sensory_drop,
                            pool_tag=ptag,
                            replay_reserve_frac=self.spaced_replay_reserve_frac,
                            rank=self.rank,
                            world_size=self.world_size,
                        )
                        self.stage_train_pools["stage1"].append((pool_obj, raw_w))
                        self.s1_pools_by_tag[ptag] = pool_obj
                        pool_obj._sibling_pools = self.s1_pools_by_tag
                        if self.s1_train_pool is None:
                            self.s1_train_pool = pool_obj
                req_va = [pdir / name for name in stage1_files("val")]
                if all(p.is_file() for p in req_va):
                    ds_va = PyramidStage1MMapDataset(pdir, split="val")
                    if ds_va.num_episodes > 0:
                        ptag_v = f"s1:{pname}"
                        va_pool = PackedMMapSensoryStage1Pool(
                            f"{pname}_val", ds_va, partial_sensory_drop=0.0, pool_tag=ptag_v
                        )
                        self.stage_val_pools["stage1"].append(va_pool)
                        self.s1_val_pools_by_tag[ptag_v] = va_pool
                        va_pool._sibling_pools = self.s1_val_pools_by_tag
                        if self.s1_val_pool is None:
                            self.s1_val_pool = va_pool
            else:
                tr_f = sorted(pdir.glob("train_*.npy"))
                va_f = sorted(pdir.glob("val_*.npy"))
                if not tr_f and sorted(pdir.glob("train_*.npy.zst")):
                    raise RuntimeError(
                        f"datasets_v3 pool {pname!r} at {pdir} contains compressed train_*.npy.zst files "
                        f"but 0 decompressed train_*.npy shards; pull & decompress with "
                        f"`python3 scripts/data/pull_datasets_v3.py --recipe gen2_v3_30b --dest {pr}`."
                    )
                if tr_f:
                    self.stage_train_pools[st_key].append(
                        (
                            ShardPoolMMap(
                                pname,
                                tr_f,
                                expected_split="train",
                                replay_reserve_frac=self.spaced_replay_reserve_frac,
                                rank=self.rank,
                                world_size=self.world_size,
                            ),
                            raw_w,
                        )
                    )
                if va_f:
                    self.stage_val_pools[st_key].append(ShardPoolMMap(f"{pname}_val", va_f, expected_split="val"))

    def _sample_s1_sensory_rows(
        self,
        rng: np.random.Generator,
        n_s1: int,
        seq_len: int,
        apply_partial_drop: bool = True,
        is_replay: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[Tuple[Any, ...]]]]:
        """Samples `n_s1` Stage-1 sensory rows across 1 or more loaded Stage-1 pools proportionally to their weights."""
        s1_entries = self.stage_train_pools["stage1"]
        if len(s1_entries) <= 1:
            assert self.s1_train_pool is not None
            return self.s1_train_pool.sample_packed_sensory_rows(
                rng, n_s1, seq_len, apply_partial_drop=apply_partial_drop, is_replay=is_replay
            )
        w_arr = np.asarray([max(0.0, float(w)) for _, w in s1_entries], dtype=np.float64)
        w_sum = float(w_arr.sum())
        probs = (w_arr / w_sum) if w_sum > 1e-12 else np.full(len(s1_entries), 1.0 / len(s1_entries), dtype=np.float64)
        chosen = rng.choice(len(s1_entries), size=n_s1, replace=True, p=probs)
        x_out = np.full((n_s1, seq_len), ID_PAD, dtype=np.int64)
        y_out = np.full((n_s1, seq_len), ID_PAD, dtype=np.int64)
        m_out = np.zeros((n_s1, seq_len), dtype=np.float32)
        ev_out: List[List[Tuple[Any, ...]]] = [[] for _ in range(n_s1)]
        for pi in np.unique(chosen):
            idxs = np.where(chosen == pi)[0]
            p_obj = s1_entries[int(pi)][0]
            xp, yp, mp, evp = p_obj.sample_packed_sensory_rows(
                rng, len(idxs), seq_len, apply_partial_drop=apply_partial_drop, is_replay=is_replay
            )
            for k, r_idx in enumerate(idxs):
                x_out[int(r_idx)] = xp[k]
                y_out[int(r_idx)] = yp[k]
                m_out[int(r_idx)] = mp[k]
                ev_out[int(r_idx)] = evp[k]
        return x_out, y_out, m_out, ev_out

    def _init_pyramid_v1_pools(self, partial_sensory_drop: float) -> None:
        """Mounts S3 `pyramid_v1_{bpe,native}/` 5-stage structure pulled by `data_world/scripts/pull_pyramid_v1.py`.
        Strictly separates `train_*.npy` from `val_*.npy` (ZERO val/test shard touching in train pools!)."""
        assert self.pyramid_root is not None
        pr = self.pyramid_root
        is_bpe = int(self.vocab_size) == 24576

        # Load manifests if present for exact pool directory mapping & canonical weights
        man_path = pr / "manifests" / ("pyramid_v1_bpe_manifest.json" if is_bpe else "pyramid_v1_manifest.json")
        sl_path = pr / "manifests" / ("scale_slices_bpe.json" if is_bpe else "scale_slices.json")
        man_pools: Dict[str, Any] = {}
        if man_path.is_file():
            man_pools = json.loads(man_path.read_text(encoding="utf-8")).get("pools", {})
        slice_pw: Dict[str, Dict[str, float]] = {}
        if sl_path.is_file():
            slice_pw = json.loads(sl_path.read_text(encoding="utf-8")).get("pool_weights", {})

        # Stage 1: Real sensory-grounded episodes (`stage1_grounded_world/`)
        ds1_tr = _load_pyramid_stage1_dataset(pr, split="train", max_episodes=self.stage1_max_episodes)
        ds1_va = _load_pyramid_stage1_dataset(pr, split="val")
        if ds1_tr is not None and ds1_tr.num_episodes > 0:
            self.s1_train_pool = PackedMMapSensoryStage1Pool(
                f"s1_pyramid_v{self.vocab_size}",
                ds1_tr,
                partial_sensory_drop=partial_sensory_drop,
                pool_tag="s1",
                replay_reserve_frac=self.spaced_replay_reserve_frac,
                rank=self.rank,
                world_size=self.world_size,
            )
            self.stage_train_pools["stage1"].append((self.s1_train_pool, 1.0))
        if ds1_va is not None and ds1_va.num_episodes > 0:
            self.s1_val_pool = PackedMMapSensoryStage1Pool(
                f"s1_pyramid_v{self.vocab_size}_val", ds1_va, partial_sensory_drop=0.0, pool_tag="s1"
            )
            self.stage_val_pools["stage1"].append(self.s1_val_pool)

        # Stage 4 Multimodal Taste (`stage4_taste_meditation/multimodal/` — NewYorker cartoons + Met paintings)
        ds4_tr = _load_pyramid_stage4_multimodal_dataset(pr, split="train", vocab_size=self.vocab_size)
        ds4_va = _load_pyramid_stage4_multimodal_dataset(pr, split="val", vocab_size=self.vocab_size)
        if ds4_tr is not None and ds4_tr.num_episodes > 0:
            self.s4_mm_train_pool = PackedMMapSensoryStage1Pool(
                "s4_multimodal",
                ds4_tr,
                partial_sensory_drop=0.0,
                pool_tag="s4mm",
                replay_reserve_frac=self.spaced_replay_reserve_frac,
                rank=self.rank,
                world_size=self.world_size,
            )
        if ds4_va is not None and ds4_va.num_episodes > 0:
            self.s4_mm_val_pool = PackedMMapSensoryStage1Pool(
                "s4_multimodal_val", ds4_va, partial_sensory_drop=0.0, pool_tag="s4mm"
            )

        # Stage 2, Stage 3, Stage 4 text pools (strict `train_*.npy` only for train, `val_*.npy` only for val!)
        default_specs = {
            "stage2": PYRAMID_V1_STAGE2_POOLS,
            "stage3": PYRAMID_V1_STAGE3_POOLS,
            "stage4": PYRAMID_V1_STAGE4_TEXT_POOLS,
        }
        for st_key in ("stage2", "stage3", "stage4"):
            specs: List[Tuple[str, str, float]] = []
            if st_key in slice_pw and slice_pw[st_key]:
                fallback_dir_map = {n: rd for n, rd, _ in default_specs[st_key]}
                for pname, pw in slice_pw[st_key].items():
                    rel_d = str(man_pools.get(pname, {}).get("s3_dir") or fallback_dir_map.get(pname, ""))
                    if rel_d:
                        specs.append((pname, rel_d, float(pw)))
            else:
                specs = list(default_specs[st_key])

            if self.enable_p0_v2_pools and st_key in PYRAMID_V1_P0_V2_ADDON_POOLS:
                addons = PYRAMID_V1_P0_V2_ADDON_POOLS[st_key]
                addon_names = {n for n, _, _ in addons}
                base_specs = [(n, rd, w) for n, rd, w in specs if n not in addon_names]
                addon_w_sum = sum(w for _, _, w in addons)
                base_w_sum = sum(w for _, _, w in base_specs)
                if base_specs and base_w_sum > 0.0:
                    scale_base = max(0.0, 1.0 - addon_w_sum) / base_w_sum
                    specs = [(n, rd, w * scale_base) for n, rd, w in base_specs] + list(addons)
                else:
                    specs = list(addons)

            if self.include_v3_pools and st_key in PYRAMID_V1_V3_ADDON_POOLS:
                v3_addons = PYRAMID_V1_V3_ADDON_POOLS[st_key]
                v3_names = {n for n, _, _ in v3_addons}
                base_specs = [(n, rd, w) for n, rd, w in specs if n not in v3_names]
                v3_w_sum = sum(w for _, _, w in v3_addons)
                base_w_sum = sum(w for _, _, w in base_specs)
                if base_specs and base_w_sum > 0.0:
                    scale_base = max(0.0, 1.0 - v3_w_sum) / base_w_sum
                    specs = [(n, rd, w * scale_base) for n, rd, w in base_specs] + list(v3_addons)
                else:
                    specs = list(v3_addons)

            if self.include_v4_pools and st_key in PYRAMID_V1_V4_ADDON_POOLS:
                v4_addons = PYRAMID_V1_V4_ADDON_POOLS[st_key]
                v4_names = {n for n, _, _ in v4_addons}
                base_specs = [(n, rd, w) for n, rd, w in specs if n not in v4_names]
                v4_w_sum = sum(w for _, _, w in v4_addons)
                base_w_sum = sum(w for _, _, w in base_specs)
                if base_specs and base_w_sum > 0.0:
                    scale_base = max(0.0, 1.0 - v4_w_sum) / base_w_sum
                    specs = [(n, rd, w * scale_base) for n, rd, w in base_specs] + list(v4_addons)
                else:
                    specs = list(v4_addons)

            if self.include_v5_pools and st_key in PYRAMID_V1_V5_ADDON_POOLS:
                v5_addons = PYRAMID_V1_V5_ADDON_POOLS[st_key]
                v5_names = {n for n, _, _ in v5_addons}
                base_specs = [(n, rd, w) for n, rd, w in specs if n not in v5_names]
                v5_w_sum = sum(w for _, _, w in v5_addons)
                base_w_sum = sum(w for _, _, w in base_specs)
                if base_specs and base_w_sum > 0.0:
                    scale_base = max(0.0, 1.0 - v5_w_sum) / base_w_sum
                    specs = [(n, rd, w * scale_base) for n, rd, w in base_specs] + list(v5_addons)
                else:
                    specs = list(v5_addons)

            if self.include_v6_pools and st_key in PYRAMID_V1_V6_ADDON_POOLS:
                v6_addons = list(PYRAMID_V1_V6_ADDON_POOLS[st_key])
                if v6_addons:
                    v6_names = {n for n, _, _ in v6_addons}
                    base_specs = [(n, rd, w) for n, rd, w in specs if n not in v6_names]
                    specs = base_specs + list(v6_addons)

            if self.include_v7_pools and st_key in PYRAMID_V1_V7_ADDON_POOLS:
                v7_addons = list(PYRAMID_V1_V7_ADDON_POOLS[st_key])
                if v7_addons:
                    v7_names = {n for n, _, _ in v7_addons}
                    base_specs = [(n, rd, w) for n, rd, w in specs if n not in v7_names]
                    specs = base_specs + list(v7_addons)

            if self.include_v8_pools and st_key in PYRAMID_V1_V8_ADDON_POOLS:
                v8_addons = list(PYRAMID_V1_V8_ADDON_POOLS[st_key])
                if v8_addons:
                    v8_names = {n for n, _, _ in v8_addons}
                    base_specs = [(n, rd, w) for n, rd, w in specs if n not in v8_names]
                    specs = base_specs + list(v8_addons)

            if self.include_v9_dclm_pools and st_key in PYRAMID_V1_V9_DCLM_ADDON_POOLS:
                v9_addons = list(PYRAMID_V1_V9_DCLM_ADDON_POOLS[st_key])
                if v9_addons:
                    v9_names = {n for n, _, _ in v9_addons}
                    base_specs = [(n, rd, w) for n, rd, w in specs if n not in v9_names]
                    specs = base_specs + list(v9_addons)

            if self.curriculum_mode == "5b_en_focus":
                # In `5b_en_focus`, only pools with >0 weight in stable or cooldown are active; 0-weight pools
                # are skipped cleanly so partial disk pulls (`--target-tokens 50B --recipe 5b_en_focus`) never fail!
                w_st = PYRAMID_5B_EN_FOCUS_WEIGHTS["stable"]
                w_cd = PYRAMID_5B_EN_FOCUS_WEIGHTS["cooldown"]
                active_5b = {
                    k for k in set(w_st.keys()) | set(w_cd.keys())
                    if k != "stage1" and (float(w_st.get(k, 0.0)) > 0.0 or float(w_cd.get(k, 0.0)) > 0.0)
                }
                specs = [
                    (
                        n,
                        rd,
                        0.80 * float(w_st.get(n, 0.0)) + 0.20 * float(w_cd.get(n, 0.0)),
                    )
                    for n, rd, _ in specs
                    if n in active_5b
                ]
                w_sum = sum(w for _, _, w in specs)
                if w_sum > 0.0:
                    specs = [(n, rd, w / w_sum) for n, rd, w in specs]
            elif self.include_v6_pools and st_key in PYRAMID_V6_FULL_EXPLICIT_WEIGHTS:
                explicit_map = PYRAMID_V6_FULL_EXPLICIT_WEIGHTS[st_key]
                reweighted = [(n, rd, float(explicit_map.get(n, w))) for n, rd, w in specs]
                w_sum = sum(w for _, _, w in reweighted)
                if w_sum > 0.0:
                    specs = [(n, rd, w / w_sum) for n, rd, w in reweighted]

            addon_names_here = {n for n, _, _ in PYRAMID_V1_P0_V2_ADDON_POOLS.get(st_key, [])} if self.enable_p0_v2_pools else set()
            v3_names_here = {n for n, _, _ in PYRAMID_V1_V3_ADDON_POOLS.get(st_key, [])} if self.include_v3_pools else set()
            v4_names_here = {n for n, _, _ in PYRAMID_V1_V4_ADDON_POOLS.get(st_key, [])} if self.include_v4_pools else set()
            v5_names_here = {n for n, _, _ in PYRAMID_V1_V5_ADDON_POOLS.get(st_key, [])} if self.include_v5_pools else set()
            v6_names_here = (
                {
                    n
                    for n, _, _ in PYRAMID_V1_V6_ADDON_POOLS.get(st_key, [])
                    if n not in PYRAMID_V1_V6_OPTIONAL_POOLS
                }
                if self.include_v6_pools
                else set()
            )
            v7_names_here = {n for n, _, _ in PYRAMID_V1_V7_ADDON_POOLS.get(st_key, [])} if self.include_v7_pools else set()
            v8_names_here = {n for n, _, _ in PYRAMID_V1_V8_ADDON_POOLS.get(st_key, [])} if self.include_v8_pools else set()
            v9_names_here = {n for n, _, _ in PYRAMID_V1_V9_DCLM_ADDON_POOLS.get(st_key, [])} if self.include_v9_dclm_pools else set()
            if self.curriculum_mode == "5b_en_focus":
                # In `5b_en_focus`, `s4_taste_cosmopedia_v7` is optional (backfills DCLM if absent).
                v7_names_here.discard("s4_taste_cosmopedia_v7")
                active_names_set = {n for n, _, _ in specs}
                addon_names_here &= active_names_set
                v3_names_here &= active_names_set
                v4_names_here &= active_names_set
                v5_names_here &= active_names_set
                v6_names_here &= active_names_set
                v7_names_here &= active_names_set
                v8_names_here &= active_names_set
                v9_names_here &= active_names_set
            for pname, rel_d, pw in specs:
                if "bilingual_bridge" in pname.lower() or "bilingual_bridge" in rel_d.lower():
                    continue
                pdir = pr / rel_d
                if not pdir.is_dir():
                    if pname in addon_names_here:
                        raise FileNotFoundError(
                            f"--enable-p0-v2-pools requires pool directory {pdir} "
                            "(pull with `pull_pyramid_v1.py --codec bpe --include-p0-v2-pools`)"
                        )
                    if pname in v3_names_here:
                        raise FileNotFoundError(
                            f"--include-v3-pools requires pool directory {pdir} "
                            "(pull with `pull_pyramid_v1.py --codec bpe --include-v3-pools`)"
                        )
                    if pname in v4_names_here:
                        raise FileNotFoundError(
                            f"--include-v4-pools requires pool directory {pdir} "
                            "(pull with `pull_pyramid_v1.py --codec bpe --include-v4-pools`)"
                        )
                    if pname in v5_names_here:
                        raise FileNotFoundError(
                            f"--include-v5-pools requires pool directory {pdir} "
                            "(pull with `pull_pyramid_v1.py --codec bpe --include-v5-pools`)"
                        )
                    if pname in v6_names_here:
                        raise FileNotFoundError(
                            f"--include-v6-pools requires pool directory {pdir} "
                            "(pull with `pull_pyramid_v1.py --codec bpe --include-v6-pools`)"
                        )
                    if pname in v7_names_here:
                        raise FileNotFoundError(
                            f"--include-v7-pools requires pool directory {pdir} "
                            "(pull with `pull_pyramid_v1.py --codec bpe --include-v7-pools`)"
                        )
                    if pname in v8_names_here:
                        raise FileNotFoundError(
                            f"--include-v8-pools requires pool directory {pdir} "
                            "(pull with `pull_pyramid_v1.py --codec bpe --include-v8-pools`)"
                        )
                    if pname in v9_names_here:
                        raise FileNotFoundError(
                            f"--include-v9-dclm-pools requires pool directory {pdir} "
                            "(pull with `pull_pyramid_v1.py --codec bpe --include-v9-dclm-pools`)"
                        )
                    continue
                tr_f = sorted(pdir.glob("train_*.npy"))
                va_f = sorted(pdir.glob("val_*.npy"))
                if pname in addon_names_here and not tr_f:
                    raise FileNotFoundError(f"--enable-p0-v2-pools found no train_*.npy shards in {pdir}")
                if pname in v3_names_here and not tr_f:
                    raise FileNotFoundError(f"--include-v3-pools found no train_*.npy shards in {pdir}")
                if pname in v4_names_here and not tr_f:
                    raise FileNotFoundError(f"--include-v4-pools found no train_*.npy shards in {pdir}")
                if pname in v5_names_here and not tr_f:
                    raise FileNotFoundError(f"--include-v5-pools found no train_*.npy shards in {pdir}")
                if pname in v6_names_here and not tr_f:
                    raise FileNotFoundError(f"--include-v6-pools found no train_*.npy shards in {pdir}")
                if pname in v7_names_here and not tr_f:
                    raise FileNotFoundError(f"--include-v7-pools found no train_*.npy shards in {pdir}")
                if pname in v8_names_here and not tr_f:
                    raise FileNotFoundError(f"--include-v8-pools found no train_*.npy shards in {pdir}")
                if pname in v9_names_here and not tr_f:
                    raise FileNotFoundError(f"--include-v9-dclm-pools found no train_*.npy shards in {pdir}")
                if tr_f:
                    self.stage_train_pools[st_key].append(
                        (
                            ShardPoolMMap(
                                pname,
                                tr_f,
                                expected_split="train",
                                replay_reserve_frac=self.spaced_replay_reserve_frac,
                                rank=self.rank,
                                world_size=self.world_size,
                            ),
                            float(pw),
                        )
                    )
                if va_f:
                    self.stage_val_pools[st_key].append(ShardPoolMMap(f"{pname}_val", va_f, expected_split="val"))

    def _relocate_wiki_pools_to_stage2_train_only(self) -> None:
        """Moves encyclopedic/world-knowledge pools (`WIKI_IN_2F_MOVED_POOLS`) from Stage 3 training pools
        into Stage 2 training pools. NEVER mutates `stage_val_pools` (preserves canonical S1/S2/S3/S4 val)."""
        kept_s3: List[Tuple[Any, float]] = []
        moved_to_s2: List[Tuple[Any, float]] = []
        relocate_scale = 1.6 if self.include_v6_pools else 1.0
        for pool, pw in self.stage_train_pools["stage3"]:
            if pool.name in WIKI_IN_2F_MOVED_POOLS:
                moved_to_s2.append((pool, float(pw) * relocate_scale))
            else:
                kept_s3.append((pool, pw))
        if moved_to_s2:
            self.stage_train_pools["stage3"] = kept_s3
            self.stage_train_pools["stage2"].extend(moved_to_s2)

    def _apply_pool_epoch_caps(self) -> None:
        """Scale-aware Stage-1 developmental bounds + Stage-2/3/4 water-filling (`AGENTS.md §1.1.4`):
          1. Guarantees lifelong Stage-1 real sensory revisit (`>= 4.0%` in pyramid mode, `>= 3.5%` legacy);
          2. Water-fills Stage 2, Stage 3, AND Stage 4 (including `s4_multimodal`!) so NO small pool exceeds
             `max_epochs_per_pool` (`<= 3.5x`)!"""
        s1_floor_min = min(0.04 if self.is_pyramid_mode else 0.035, self.sensory_revisit_floor)

        def _integrate_stage_fracs() -> Dict[str, float]:
            n_grid = 1000
            sf = {"stage1": 0.0, "stage2": 0.0, "stage3": 0.0, "stage4": 0.0}
            for i in range(n_grid):
                w1, w2, w3, w4 = self.stage_mix_weights_4((i + 0.5) / n_grid)
                sf["stage1"] += w1 / n_grid
                sf["stage2"] += w2 / n_grid
                sf["stage3"] += w3 / n_grid
                sf["stage4"] += w4 / n_grid
            return sf

        has_later = bool(
            len(self.stage_train_pools["stage2"]) > 0
            or len(self.stage_train_pools["stage3"]) > 0
            or self.has_stage4
        )
        if self.s1_train_pool is not None:
            self.s1_packed_fill_factor = self.s1_train_pool.estimate_packed_fill_factor(seq_len=512, n_probe=512)

        if self._raw_fixed_stage_mix is not None:
            w_raw = [max(0.0, float(x)) for x in self._raw_fixed_stage_mix]
            assert len(w_raw) == 4, f"--fixed-stage-mix requires 4 values (S1,S2,S3,S4), got {w_raw}"
            for i_st, k_st in enumerate(("stage1", "stage2", "stage3", "stage4")):
                if len(self.stage_train_pools[k_st]) == 0:
                    w_raw[i_st] = 0.0
            s_tot = sum(w_raw)
            assert s_tot > 0.0, f"--fixed-stage-mix has zero weight on all available stage pools: {w_raw}"
            w_norm = tuple(x / s_tot for x in w_raw)
            if len(self.stage_train_pools["stage1"]) > 0:
                assert w_norm[0] >= 0.04 - 1e-9, (
                    f"Charter violation: --fixed-stage-mix S1 weight ({w_norm[0]:.4f}) < 0.04 lifelong sensory floor!"
                )
            self.fixed_stage_mix = (w_norm[0], w_norm[1], w_norm[2], w_norm[3])
        elif self.curriculum_mode in ("balanced_plateau", "reasoning_anneal", "5b_en_focus") or is_v3_datasets_mode(self.curriculum_mode):
            # Explicit R141 / 5B / datasets_v3 stage-mix schedules do not use `steep_v1`'s `stage1_end_frac`/`stage2_end_frac` bisection.
            if self.curriculum_mode == "5b_en_focus":
                self.sensory_revisit_floor = min(self.sensory_revisit_floor, 0.005)
                self.s4_mm_weight_in_stage4 = 0.0
            elif is_v3_datasets_mode(self.curriculum_mode):
                self.s4_mm_weight_in_stage4 = 0.0
                loaded_toks: Dict[str, int] = {}
                for st_name in ("stage1", "stage2", "stage3", "stage4"):
                    for pool, _ in self.stage_train_pools[st_name]:
                        loaded_toks[pool.name] = max(1, int(pool.total_tokens))
                cap_ep = self.max_epochs_per_pool if self.max_epochs_per_pool > 0.0 else 3.5
                v3_weights = dict(GEN2_V3_30B_WEIGHTS)
                if self.m04_pool_dir and self.m04_weight > 0.0 and self.m04_train_pools:
                    m04_pools = list(self.m04_train_pools)
                    m04_tot_tok = float(max(1, sum(int(p.total_tokens) for p in m04_pools)))
                    for p in m04_pools:
                        ep_cap = float(getattr(p, "max_epochs_override", self.m04_max_epochs))
                        share = float(p.total_tokens) / m04_tot_tok
                        max_gw = (float(p.total_tokens) * ep_cap) / float(max(1, self.total_tokens_budget))
                        v3_weights[p.name] = min(float(self.m04_weight) * 0.51 * share, max_gw)
                v3_rep = validate_v3_epoch_budget(
                    total_tokens=self.total_tokens_budget,
                    max_epochs=cap_ep,
                    pool_tokens=loaded_toks,
                    weights=v3_weights,
                )
                self._v3_global_weights = {k: float(v) for k, v in v3_rep["adjusted_weights"].items()}
                st_totals = {"stage1": 0.0, "stage2": 0.0, "stage3": 0.0, "stage4": 0.0}
                for st_name in ("stage1", "stage2", "stage3", "stage4"):
                    new_entries: List[Tuple[Any, float]] = []
                    for pool, _ in self.stage_train_pools[st_name]:
                        gw = float(self._v3_global_weights.get(pool.name, 0.0))
                        st_totals[st_name] += gw
                        self.pool_effective_weights[pool.name] = round(gw, 6)
                        self.pool_planned_epochs[pool.name] = float(v3_rep["planned_epochs"].get(pool.name, 0.0))
                        new_entries.append((pool, gw))
                    if new_entries:
                        sub_s = max(1e-12, sum(w for _, w in new_entries))
                        self.stage_train_pools[st_name] = [(p, float(w / sub_s)) for p, w in new_entries]
                s_all = max(1e-12, sum(st_totals.values()))
                self._v3_stage_weights = (
                    st_totals["stage1"] / s_all,
                    st_totals["stage2"] / s_all,
                    st_totals["stage3"] / s_all,
                    st_totals["stage4"] / s_all,
                )
                if self.curriculum_mode in V3_FEED_CURRICULUM_MODES:
                    n_q = 200
                    acc = [0.0, 0.0, 0.0, 0.0]
                    for i in range(n_q):
                        wq = v3_feed_stage_weights(self.curriculum_mode, (i + 0.5) / n_q)
                        for j in range(4):
                            acc[j] += wq[j] / n_q
                    self.sensory_revisit_floor = 0.0 if self.curriculum_mode in ("v3_feed_text_only", "v3_feed_no_revisit") else min(self.sensory_revisit_floor, 0.04)
                    self.planned_stage_fracs = {
                        "stage1": round(acc[0], 5),
                        "stage2": round(acc[1], 5),
                        "stage3": round(acc[2], 5),
                        "stage4": round(acc[3], 5),
                    }
                elif self.curriculum_mode == "gen2_v3_spiral_sprint":
                    n_q = 200
                    acc = [0.0, 0.0, 0.0, 0.0]
                    for i in range(n_q):
                        wq = gen2_v3_spiral_sprint_stage_weights((i + 0.5) / n_q)
                        for j in range(4):
                            acc[j] += wq[j] / n_q
                    self.sensory_revisit_floor = min(self.sensory_revisit_floor, 0.01)
                    self.planned_stage_fracs = {
                        "stage1": round(acc[0], 5),
                        "stage2": round(acc[1], 5),
                        "stage3": round(acc[2], 5),
                        "stage4": round(acc[3], 5),
                    }
                else:
                    self.sensory_revisit_floor = min(self.sensory_revisit_floor, self._v3_stage_weights[0])
                    self.planned_stage_fracs = {k: round(float(st_totals[k] / s_all), 5) for k in st_totals}
                return
            else:
                self.sensory_revisit_floor = max(s1_floor_min, self.sensory_revisit_floor)
        elif self.is_pyramid_mode and has_later:
            # Align 4-stage integrated shares with `scale_slices_{bpe,native}.json` (`stage1` capped at `<= stage1_max_epochs`,
            # remaining split `15 : 65 : 11`), strictly preserving BOTH `>= 4.0%` lifelong sensory revisit floor
            # AND full ~4% pure 1F infancy (`stage1_end_frac >= ~0.04`) BEFORE spending surplus on Stage-2 revisit peak!
            self.sensory_revisit_floor = max(s1_floor_min, self.sensory_revisit_floor)
            tot_b = max(1.0, float(self.total_tokens_budget))
            tgt_s1_row_frac = 0.09
            if self.s1_train_pool is not None:
                s1_toks = float(max(1, self.s1_train_pool.total_tokens))
                s1_cap_tok_frac = (self.stage1_max_epochs * s1_toks) / tot_b if self.stage1_max_epochs > 0.0 else 0.09
                tgt_s1_row_frac = min(0.09, s1_cap_tok_frac / max(0.50, self.s1_packed_fill_factor))
                excess_s1 = max(0.0, tgt_s1_row_frac - self.sensory_revisit_floor)
                # Exact integral excess of pure 1F window [0, f1) over floor_s1 is `(0.9125 - floor_s1) * f1`
                # (`0.75 * f1` at `1.0` + `0.25 * f1` cosine-avg `0.65` = `0.9125 * f1`).
                f1_coeff = max(0.10, 0.9125 - self.sensory_revisit_floor)
                f1_target = max(0.04, min(0.06, float(self.stage1_end_frac)), 1.25 * self.warmup_frac)
                need_for_f1 = f1_target * f1_coeff
                if excess_s1 >= need_for_f1:
                    rem_ex = excess_s1 - need_for_f1
                    s2_span_est = 0.145
                    peak_cap = 0.08
                    max_peak_ex = max(0.0, (peak_cap - self.sensory_revisit_floor) * s2_span_est)
                    if rem_ex <= max_peak_ex:
                        self.stage2_s1_revisit_peak = self.sensory_revisit_floor + rem_ex / s2_span_est
                        self.stage1_end_frac = f1_target
                    else:
                        self.stage2_s1_revisit_peak = peak_cap
                        extra_f1 = (rem_ex - max_peak_ex) / f1_coeff
                        self.stage1_end_frac = min(0.055, f1_target + extra_f1)
                else:
                    # Tight Stage-1 epoch budget: prioritize 100% of excess_s1 for pure 1F infancy (no Stage-2 peak premium).
                    self.stage2_s1_revisit_peak = self.sensory_revisit_floor
                    self.stage1_end_frac = max(0.004, min(f1_target, excess_s1 / f1_coeff))
            rem_share = max(0.10, 1.0 - max(self.sensory_revisit_floor, tgt_s1_row_frac))
            tgt_s2 = rem_share * (0.15 / 0.91)
            self.stage2_revisit_floor = 0.035
            lo_f2, hi_f2 = self.stage1_end_frac + 0.04, 0.40
            for _ in range(20):
                mid_f2 = 0.5 * (lo_f2 + hi_f2)
                self.stage2_end_frac = mid_f2
                cur_sf = _integrate_stage_fracs()
                if cur_sf["stage2"] < tgt_s2:
                    lo_f2 = mid_f2
                else:
                    hi_f2 = mid_f2
            self.stage2_end_frac = 0.5 * (lo_f2 + hi_f2)
        elif self.s1_train_pool is not None and has_later:
            s1_toks = float(max(1, self.s1_train_pool.total_tokens))
            min_f1_warmup = max(0.025, 1.25 * self.warmup_frac)
            min_f1_coverage = min(0.26, max(0.0, (1.25 * s1_toks) / max(1.0, float(self.total_tokens_budget)) - 0.04))
            f1_floor = max(min_f1_warmup, min_f1_coverage)
            if self.stage1_end_frac < f1_floor:
                self.stage1_end_frac = f1_floor
                self.stage2_end_frac = max(self.stage2_end_frac, min(0.46, self.stage1_end_frac + 0.16))
            self.sensory_revisit_floor = max(s1_floor_min, self.sensory_revisit_floor)

        stage_fracs = _integrate_stage_fracs()
        if (
            self.s1_train_pool is not None
            and self.stage1_max_epochs > 0.0
            and has_later
            and self.fixed_stage_mix is None
        ):
            s1_toks = float(max(1, self.s1_train_pool.total_tokens))
            min_f1_hard = 0.004 if self.is_pyramid_mode else max(0.025, 1.25 * self.warmup_frac)

            def _s1_ep(sf_map: Dict[str, float]) -> float:
                return (sf_map["stage1"] * self.s1_packed_fill_factor * float(self.total_tokens_budget)) / s1_toks

            if self.curriculum_mode == "balanced_plateau" and _s1_ep(stage_fracs) > self.stage1_max_epochs * 1.002:
                w_mid0_eff = max(
                    self.sensory_revisit_floor,
                    float(self.balanced_s1_mid) if self.balanced_s1_mid is not None else 0.05,
                )
                lo_s0, hi_s0 = min(0.40, w_mid0_eff), 0.40
                self._balanced_s1_start = lo_s0
                sf_lo = _integrate_stage_fracs()
                if _s1_ep(sf_lo) <= self.stage1_max_epochs * 1.002:
                    for _ in range(18):
                        mid_s0 = 0.5 * (lo_s0 + hi_s0)
                        self._balanced_s1_start = mid_s0
                        if _s1_ep(_integrate_stage_fracs()) <= self.stage1_max_epochs * 1.001:
                            lo_s0 = mid_s0
                        else:
                            hi_s0 = mid_s0
                    self._balanced_s1_start = lo_s0
                    stage_fracs = _integrate_stage_fracs()
                else:
                    stage_fracs = sf_lo
                    if self.rank == 0:
                        print(
                            f"[PyramidStream][balanced_plateau] stage1_max_epochs={self.stage1_max_epochs:.2f} "
                            f"cannot be met without violating sensory_revisit_floor={self.sensory_revisit_floor:.4f} / "
                            f"w_mid[0]={w_mid0_eff:.4f}: shrunk w_start[0] 0.40->{lo_s0:.4f}, "
                            f"mathematical lower-bound planned Stage-1 epochs={_s1_ep(stage_fracs):.2f} "
                            f"(budget={self.total_tokens_budget:,}, s1_toks={int(s1_toks):,}, "
                            f"fill={self.s1_packed_fill_factor:.3f}).",
                            flush=True,
                        )
            elif self.curriculum_mode not in ("balanced_plateau", "reasoning_anneal", "5b_en_focus") and _s1_ep(stage_fracs) > self.stage1_max_epochs * 1.002:
                # Step 1: Shed Stage-2 revisit peak down toward `sensory_revisit_floor` first so pure 1F infancy stays intact!
                if self.stage2_s1_revisit_peak > self.sensory_revisit_floor + 1e-6:
                    lo_pk, hi_pk = self.sensory_revisit_floor, self.stage2_s1_revisit_peak
                    self.stage2_s1_revisit_peak = lo_pk
                    sf_lo = _integrate_stage_fracs()
                    if _s1_ep(sf_lo) <= self.stage1_max_epochs * 1.002:
                        for _ in range(16):
                            mid_pk = 0.5 * (lo_pk + hi_pk)
                            self.stage2_s1_revisit_peak = mid_pk
                            if _s1_ep(_integrate_stage_fracs()) <= self.stage1_max_epochs * 1.001:
                                lo_pk = mid_pk
                            else:
                                hi_pk = mid_pk
                        self.stage2_s1_revisit_peak = lo_pk
                    stage_fracs = _integrate_stage_fracs()

                # Step 2: Only if still over cap with peak == floor, relax floor to `s1_floor_min` and bisect `stage1_end_frac`.
                if _s1_ep(stage_fracs) > self.stage1_max_epochs * 1.002:
                    if self.sensory_revisit_floor > s1_floor_min + 1e-6:
                        self.sensory_revisit_floor = s1_floor_min
                        self.stage2_s1_revisit_peak = self.sensory_revisit_floor
                        stage_fracs = _integrate_stage_fracs()
                    if _s1_ep(stage_fracs) > self.stage1_max_epochs * 1.002:
                        lo_f1, hi_f1 = min_f1_hard, self.stage1_end_frac
                        for _ in range(18):
                            mid_f1 = 0.5 * (lo_f1 + hi_f1)
                            self.stage1_end_frac = mid_f1
                            if _s1_ep(_integrate_stage_fracs()) <= self.stage1_max_epochs * 1.001:
                                lo_f1 = mid_f1
                            else:
                                hi_f1 = mid_f1
                        self.stage1_end_frac = lo_f1
                        stage_fracs = _integrate_stage_fracs()

            s1_final_ep = _s1_ep(stage_fracs)
            self.pool_planned_epochs[self.s1_train_pool.name] = round(float(s1_final_ep), 3)
            self.pool_effective_weights[self.s1_train_pool.name] = round(float(stage_fracs["stage1"]), 5)

        if self.curriculum_mode == "5b_en_focus":
            w1_st, pw_st = self._resolve_5b_phase_weights("stable")
            w1_cd, pw_cd = self._resolve_5b_phase_weights("cooldown")
            f_st = float(PYRAMID_5B_EN_FOCUS_COOLDOWN_FRAC)
            f_cd = 1.0 - f_st
            if self.s1_train_pool is not None:
                s1_w = f_st * w1_st + f_cd * w1_cd
                s1_ep = (s1_w * self.s1_packed_fill_factor * float(self.total_tokens_budget)) / max(1.0, float(self.s1_train_pool.total_tokens))
                self.pool_effective_weights[self.s1_train_pool.name] = round(float(s1_w), 6)
                self.pool_planned_epochs[self.s1_train_pool.name] = round(float(s1_ep), 3)
            for st in ("stage2", "stage3", "stage4"):
                for pool, _ in self.stage_train_pools[st]:
                    gw = f_st * float(pw_st.get(pool.name, 0.0)) + f_cd * float(pw_cd.get(pool.name, 0.0))
                    self.pool_effective_weights[pool.name] = round(float(gw), 6)
                    self.pool_planned_epochs[pool.name] = round(
                        float((float(self.total_tokens_budget) * gw) / max(1.0, float(pool.total_tokens))), 3
                    )
            self.s4_mm_weight_in_stage4 = 0.0
            self.planned_stage_fracs = {k: round(float(v), 5) for k, v in stage_fracs.items()}
            return

        for st in ("stage2", "stage3", "stage4"):
            entries = list(self.stage_train_pools[st])
            has_s4mm_here = (st == "stage4" and self.s4_mm_train_pool is not None)
            if not entries and not has_s4mm_here:
                continue
            stage_budget = max(1.0, stage_fracs[st] * float(self.total_tokens_budget))

            # Include `s4_multimodal` in Stage-4 water-filling so small cartoon/painting pool NEVER exceeds <= 3.5 ep!
            if has_s4mm_here and self.s4_mm_train_pool is not None:
                s4mm_raw_w = 0.05 if entries else 1.0
                if entries:
                    txt_sum = max(1e-12, sum(float(w) for _, w in entries))
                    entries_all: List[Tuple[Any, float]] = [(p, (1.0 - s4mm_raw_w) * (float(w) / txt_sum)) for p, w in entries]
                    entries_all.append((self.s4_mm_train_pool, s4mm_raw_w))
                else:
                    entries_all = [(self.s4_mm_train_pool, 1.0)]
            else:
                entries_all = entries

            raw_w = np.asarray([float(w) for _, w in entries_all], dtype=np.float64)
            raw_w /= max(1e-12, raw_w.sum())
            toks = np.asarray([float(max(1, p.total_tokens)) for p, _ in entries_all], dtype=np.float64)

            if self.max_epochs_per_pool > 0.0 or any(getattr(p, "max_epochs_override", None) is not None for p, _ in entries_all):
                pool_caps = np.asarray(
                    [
                        float(getattr(p, "max_epochs_override"))
                        if getattr(p, "max_epochs_override", None) is not None
                        else (float(self.max_epochs_per_pool) if self.max_epochs_per_pool > 0.0 else 1e9)
                        for p, _ in entries_all
                    ],
                    dtype=np.float64,
                )
                max_w = (pool_caps * toks) / stage_budget
                if max_w.sum() >= 1.0:
                    eff_w = raw_w.copy()
                    for _ in range(16):
                        over = eff_w > max_w + 1e-12
                        if not np.any(over):
                            break
                        eff_w[over] = max_w[over]
                        rem = 1.0 - eff_w[over].sum()
                        under = ~over
                        if not np.any(under) or rem <= 0.0:
                            break
                        u_sum = eff_w[under].sum()
                        if u_sum <= 1e-12:
                            break
                        eff_w[under] *= rem / u_sum
                    eff_w /= max(1e-12, eff_w.sum())
                else:
                    eff_w = toks / max(1.0, toks.sum())
            else:
                eff_w = raw_w

            new_text_entries: List[Tuple[Any, float]] = []
            for i, (pool, _) in enumerate(entries_all):
                ew = float(eff_w[i])
                self.pool_effective_weights[pool.name] = round(ew, 6)
                self.pool_planned_epochs[pool.name] = round(float((stage_budget * ew) / max(1.0, float(pool.total_tokens))), 3)
                if pool is self.s4_mm_train_pool:
                    self.s4_mm_weight_in_stage4 = ew
                else:
                    new_text_entries.append((pool, ew))
            # Renormalize Stage-4 text pool sub-weights cleanly while preserving `s4_mm_weight_in_stage4`
            if new_text_entries:
                sub_s = max(1e-12, sum(w for _, w in new_text_entries))
                self.stage_train_pools[st] = [(p, float(w / sub_s)) for p, w in new_text_entries]
            else:
                self.stage_train_pools[st] = []

        self.planned_stage_fracs = {k: round(float(v), 5) for k, v in stage_fracs.items()}

    def warehouse_summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "mode": (
                "datasets_v3"
                if (self.is_pyramid_mode and is_v3_datasets_mode(self.curriculum_mode))
                else ("pyramid_v1" if self.is_pyramid_mode else "legacy_data_world")
            ),
            "curriculum_mode": self.curriculum_mode,
            "spaced_replay": bool(self.spaced_replay),
            "spaced_replay_period": int(self.spaced_replay_period),
            "spaced_replay_len": int(self.spaced_replay_len),
            "spaced_replay_pulses_served": int(self.spaced_replay_pulses_served),
            "spaced_replay_fresh_disjoint": bool(self.spaced_replay),
            "root": str(self.pyramid_root if self.is_pyramid_mode else self.data_root),
            "enable_p0_v2_pools": bool(self.enable_p0_v2_pools),
            "include_v3_pools": bool(self.include_v3_pools),
            "include_v4_pools": bool(self.include_v4_pools),
            "include_v5_pools": bool(self.include_v5_pools),
            "include_v6_pools": bool(self.include_v6_pools),
            "include_v7_pools": bool(self.include_v7_pools),
            "include_v8_pools": bool(self.include_v8_pools),
            "include_v9_dclm_pools": bool(self.include_v9_dclm_pools),
            "lifelong_sensory_floor": round(float(self.sensory_revisit_floor), 4),
            "stage4_enabled": bool(self.has_stage4),
            "stage4_window": [round(float(self.stage4_start_frac), 4), 1.0] if self.has_stage4 else None,
            "planned_stage_fracs": dict(getattr(self, "planned_stage_fracs", {})),
        }
        if self.sft_train_pool is not None:
            out["sft_pool_dir"] = str(self.sft_pool_dir)
            out["sft_mix_weight"] = round(float(self.sft_mix_weight), 4)
            out["sft_train_tokens"] = int(self.sft_train_pool.total_tokens)
        grand_train = 0
        grand_val = 0
        stages_list = ("stage1", "stage2", "stage3", "stage4") if self.has_stage4 else ("stage1", "stage2", "stage3")
        for st in stages_list:
            tr_tok = sum(p.total_tokens for p, _ in self.stage_train_pools[st])
            va_tok = sum(p.total_tokens for p in self.stage_val_pools[st])
            if st == "stage4" and self.s4_mm_train_pool is not None:
                tr_tok += int(self.s4_mm_train_pool.total_tokens)
            if st == "stage4" and self.s4_mm_val_pool is not None:
                va_tok += int(self.s4_mm_val_pool.total_tokens)
            grand_train += tr_tok
            grand_val += va_tok
            entry: Dict[str, Any] = {
                "num_train_pools": len(self.stage_train_pools[st]) + (1 if (st == "stage4" and self.s4_mm_train_pool is not None) else 0),
                "train_tokens": int(tr_tok),
                "train_tokens_millions": round(tr_tok / 1e6, 2),
                "val_tokens": int(va_tok),
            }
            if st == "stage1" and self.s1_train_pool is not None:
                entry["source"] = (
                    f"pyramid_v1/stage1_grounded_world (V={self.vocab_size}, zero-copy mmap)"
                    if self.is_pyramid_mode
                    else "packed_ddp_v24576 (zero-copy mmap, adult/long-filtered)"
                )
                entry["monolingual_train_episodes"] = int(self.s1_train_pool.num_episodes)
                entry["monolingual_val_episodes"] = int(self.s1_val_pool.num_episodes) if self.s1_val_pool else 0
            if st == "stage4" and self.s4_mm_train_pool is not None:
                entry["s4_multimodal_train_episodes"] = int(self.s4_mm_train_pool.num_episodes)
                entry["s4_multimodal_val_episodes"] = int(self.s4_mm_val_pool.num_episodes) if self.s4_mm_val_pool else 0
                entry["s4_multimodal_weight_in_s4"] = round(float(self.s4_mm_weight_in_stage4), 6)
            out[st] = entry
        out["total_train_tokens"] = int(grand_train)
        out["total_train_billions"] = round(grand_train / 1e9, 4)
        out["total_val_tokens"] = int(grand_val)
        out["stage1_packed_mm_ready"] = bool(self.s1_train_pool is not None)
        out["max_epochs_per_pool"] = self.max_epochs_per_pool
        out["pool_planned_epochs"] = dict(self.pool_planned_epochs)
        return out

    def is_spaced_replay_pulse(self, step: Optional[int]) -> bool:
        """Returns True during periodic spaced-replay pulses (`step >= period` and `(step % period) < pulse_len`)."""
        if not self.spaced_replay or step is None or self.spaced_replay_len <= 0:
            return False
        s = int(step)
        return (s >= self.spaced_replay_period) and ((s % self.spaced_replay_period) < self.spaced_replay_len)

    def _apply_spaced_replay_pulse(
        self,
        w1: float,
        w2: float,
        w3: float,
        w4: float,
        floor_s1: float,
    ) -> Tuple[float, float, float, float]:
        """Applies a gentle, momentum-safe prior-stage replay pulse preserving `sum == 1.0` and `w1 >= floor_s1`."""
        if w2 >= max(w1, w3, w4) and w1 < 0.25:
            target = [0.25, 0.70, 0.05, 0.00]
        elif w3 >= max(w1, w2, w4):
            target = [0.12, 0.38, 0.50, 0.00]
        elif w4 >= max(w1, w2, w3):
            target = [0.10, 0.20, 0.30, 0.40]
        else:
            return w1, w2, w3, w4

        has_stage = [
            len(self.stage_train_pools["stage1"]) > 0,
            len(self.stage_train_pools["stage2"]) > 0,
            len(self.stage_train_pools["stage3"]) > 0,
            bool(self.has_stage4),
        ]
        raw = [target[i] if has_stage[i] else 0.0 for i in range(4)]
        s_tot = sum(raw)
        if s_tot <= 0.0:
            return w1, w2, w3, w4
        raw = [x / s_tot for x in raw]

        if has_stage[0] and raw[0] < floor_s1:
            w1_eff = min(1.0, max(0.0, floor_s1))
            rem_other = raw[1] + raw[2] + raw[3]
            if rem_other > 1e-12:
                scale_other = max(0.0, 1.0 - w1_eff) / rem_other
                raw = [w1_eff, raw[1] * scale_other, raw[2] * scale_other, raw[3] * scale_other]
            else:
                raw = [1.0, 0.0, 0.0, 0.0]

        s_final = sum(raw)
        if s_final > 0.0:
            raw = [x / s_final for x in raw]
        return (raw[0], raw[1], raw[2], raw[3])

    def _resolve_5b_phase_weights(self, phase: str) -> Tuple[float, Dict[str, float]]:
        """Resolves exact global pool weights for `curriculum_mode == '5b_en_focus'` (`phase` in `('stable', 'cooldown')`).
        If `s4_taste_cosmopedia_v7` is absent during cooldown, its weight backfills `s2_en_dclm_v9`."""
        raw_spec = dict(PYRAMID_5B_EN_FOCUS_WEIGHTS[phase])
        has_s1 = len(self.stage_train_pools["stage1"]) > 0
        w1 = float(raw_spec.get("stage1", 0.005)) if has_s1 else 0.0
        loaded_names: set[str] = set()
        for st_name in ("stage2", "stage3", "stage4"):
            for pool, _ in self.stage_train_pools[st_name]:
                loaded_names.add(pool.name)
        pool_w: Dict[str, float] = {}
        backfill_to_dclm = 0.0
        for pname, pw in raw_spec.items():
            if pname == "stage1":
                continue
            w_val = max(0.0, float(pw))
            if w_val <= 0.0:
                continue
            if pname in loaded_names:
                pool_w[pname] = w_val
            elif pname == "s4_taste_cosmopedia_v7":
                backfill_to_dclm += w_val
        if backfill_to_dclm > 0.0 and "s2_en_dclm_v9" in pool_w:
            pool_w["s2_en_dclm_v9"] += backfill_to_dclm
        txt_sum = sum(pool_w.values())
        rem_txt = max(0.0, 1.0 - w1)
        if txt_sum > 1e-12 and rem_txt > 0.0:
            scale = rem_txt / txt_sum
            pool_w = {k: v * scale for k, v in pool_w.items()}
        elif has_s1:
            w1 = 1.0
            pool_w = {}
        return w1, pool_w

    def stage_mix_weights_4(self, progress: float, step: Optional[int] = None) -> Tuple[float, float, float, float]:
        """Smooth cosine 5-stage developmental curriculum (`1F -> 2F -> 3F -> 4F`) with permanent Stage-1 real
        sensory floor (`>= 4%` in pyramid mode) and smooth final `8%-12%` cosine annealing ramp into Stage 4.
        When `spaced_replay=True` and `is_spaced_replay_pulse(step)` holds, applies a gentle prior-stage pulse."""
        if self.fixed_stage_mix is not None:
            return self.fixed_stage_mix
        p = max(0.0, min(1.0, float(progress)))
        floor_s1 = self.sensory_revisit_floor if len(self.stage_train_pools["stage1"]) > 0 else 0.0
        pulse_active = self.is_spaced_replay_pulse(step)

        if self.curriculum_mode in V3_FEED_CURRICULUM_MODES:
            w1, w2, w3, w4 = v3_feed_stage_weights(self.curriculum_mode, p)
            if pulse_active:
                return self._apply_spaced_replay_pulse(w1, w2, w3, w4, floor_s1)
            return (w1, w2, w3, w4)

        if self.curriculum_mode == "gen2_v3_spiral_sprint":
            w1, w2, w3, w4 = gen2_v3_spiral_sprint_stage_weights(p)
            if pulse_active:
                return self._apply_spaced_replay_pulse(w1, w2, w3, w4, floor_s1)
            return (w1, w2, w3, w4)

        if self.curriculum_mode == "gen2_v3_30b":
            w1, w2, w3, w4 = self._v3_stage_weights
            if pulse_active:
                return self._apply_spaced_replay_pulse(w1, w2, w3, w4, floor_s1)
            return (w1, w2, w3, w4)

        if self.curriculum_mode == "5b_en_focus":
            phase = "stable" if p < PYRAMID_5B_EN_FOCUS_COOLDOWN_FRAC else "cooldown"
            w1, pool_w = self._resolve_5b_phase_weights(phase)
            st_sums = {"stage2": 0.0, "stage3": 0.0, "stage4": 0.0}
            for st_name in ("stage2", "stage3", "stage4"):
                for pool, _ in self.stage_train_pools[st_name]:
                    st_sums[st_name] += float(pool_w.get(pool.name, 0.0))
            w2, w3, w4 = st_sums["stage2"], st_sums["stage3"], st_sums["stage4"]
            s_tot = w1 + w2 + w3 + w4
            if s_tot > 1e-12:
                w1, w2, w3, w4 = w1 / s_tot, w2 / s_tot, w3 / s_tot, w4 / s_tot
            if pulse_active:
                return self._apply_spaced_replay_pulse(w1, w2, w3, w4, floor_s1)
            return (w1, w2, w3, w4)

        if self.curriculum_mode in ("balanced_plateau", "reasoning_anneal"):
            def _adjust_w0(base_w: Tuple[float, float, float, float], new_w0: float) -> Tuple[float, float, float, float]:
                w0_clamped = max(0.0, min(1.0, float(new_w0)))
                if abs(w0_clamped - base_w[0]) <= 1e-12:
                    return base_w
                rem_base = base_w[1] + base_w[2] + base_w[3]
                if rem_base <= 1e-12:
                    return (1.0, 0.0, 0.0, 0.0)
                sc = max(0.0, 1.0 - w0_clamped) / rem_base
                return (w0_clamped, base_w[1] * sc, base_w[2] * sc, base_w[3] * sc)

            if self.curriculum_mode == "balanced_plateau":
                w_start_base = (0.40, 0.55, 0.05, 0.00)
                w_mid_base = (0.05, 0.30, 0.55, 0.10)
                w_end_base = (0.04, 0.20, 0.56, 0.20)
                w_start = (
                    _adjust_w0(w_start_base, self._balanced_s1_start)
                    if self._balanced_s1_start is not None
                    else w_start_base
                )
                w_mid = (
                    _adjust_w0(w_mid_base, self.balanced_s1_mid)
                    if self.balanced_s1_mid is not None
                    else w_mid_base
                )
                w_end = (
                    _adjust_w0(w_end_base, floor_s1)
                    if (len(self.stage_train_pools["stage1"]) > 0 and floor_s1 < 0.04 - 1e-12)
                    else w_end_base
                )
                anneal_frac = 0.85
            else:  # "reasoning_anneal"
                w_start = (0.40, 0.55, 0.05, 0.00)
                w_mid = (0.06, 0.34, 0.50, 0.10)
                w_end = (0.04, 0.14, 0.68, 0.14)
                anneal_frac = 0.75

            if p < 0.15:
                c = 0.5 * (1.0 - math.cos(math.pi * (p / 0.15)))
                raw = [w_start[i] * (1.0 - c) + w_mid[i] * c for i in range(4)]
            elif p < anneal_frac:
                raw = list(w_mid)
            else:
                raw = list(w_end)

            # Zero out stages with no loaded training pools and enforce lifelong Stage-1 sensory floor
            has_stage = [
                len(self.stage_train_pools["stage1"]) > 0,
                len(self.stage_train_pools["stage2"]) > 0,
                len(self.stage_train_pools["stage3"]) > 0,
                bool(self.has_stage4),
            ]
            for i in range(4):
                if not has_stage[i]:
                    raw[i] = 0.0
            s_tot = sum(raw)
            if s_tot <= 0.0:
                # Fallback if all target weights landed on unavailable stages (e.g. w4=0 at p=0 with only S4)
                avail = [i for i in range(4) if has_stage[i]]
                raw = [1.0 / len(avail) if i in avail else 0.0 for i in range(4)]
            else:
                raw = [x / s_tot for x in raw]

            if has_stage[0] and raw[0] < floor_s1:
                w1_eff = min(1.0, max(0.0, floor_s1))
                rem_other = raw[1] + raw[2] + raw[3]
                if rem_other > 1e-12:
                    scale_other = max(0.0, 1.0 - w1_eff) / rem_other
                    raw = [w1_eff, raw[1] * scale_other, raw[2] * scale_other, raw[3] * scale_other]
                else:
                    raw = [1.0, 0.0, 0.0, 0.0]

            s_final = sum(raw)
            if s_final > 0.0:
                raw = [x / s_final for x in raw]
            if pulse_active:
                return self._apply_spaced_replay_pulse(raw[0], raw[1], raw[2], raw[3], floor_s1)
            return (raw[0], raw[1], raw[2], raw[3])

        f1 = self.stage1_end_frac
        f2 = self.stage2_end_frac

        # Base 3-stage weights (100% bit-identical to legacy when Stage 4 is absent or p < stage4_start_frac)
        if len(self.stage_train_pools["stage1"]) == 0:
            w1 = 0.0
            if len(self.stage_train_pools["stage2"]) == 0 and len(self.stage_train_pools["stage3"]) == 0:
                base_w = (0.0, 0.0, 0.0, 1.0) if self.has_stage4 else (0.0, 0.0, 1.0, 0.0)
                return self._apply_spaced_replay_pulse(*base_w, floor_s1) if pulse_active else base_w
            if len(self.stage_train_pools["stage2"]) == 0:
                w2, w3 = 0.0, 1.0
            elif len(self.stage_train_pools["stage3"]) == 0:
                w2, w3 = 1.0, 0.0
            elif p <= f2:
                w2, w3 = 1.0, 0.0
            else:
                ramp = min(1.0, (p - f2) / max(1e-4, 0.06))
                c = 0.5 * (1.0 - math.cos(math.pi * ramp))
                w2, w3 = 1.0 - 0.90 * c, 0.90 * c
        elif p < f1:
            sub = max(0.0, (p - 0.75 * f1) / max(1e-5, 0.25 * f1))
            c = 0.5 * (1.0 - math.cos(math.pi * sub))
            w2 = (0.70 * c) if len(self.stage_train_pools["stage2"]) > 0 else 0.0
            w1 = max(floor_s1, 1.0 - w2)
            w2 = 1.0 - w1
            w3 = 0.0
        elif p < f2:
            rw2 = min(0.03, 0.4 * max(1e-4, f2 - f1))
            sub = max(0.0, (p - (f2 - rw2)) / rw2)
            c = 0.5 * (1.0 - math.cos(math.pi * min(1.0, sub)))
            w1 = max(floor_s1, self.stage2_s1_revisit_peak * (1.0 - c) + floor_s1 * c)
            rem = 1.0 - w1
            w3 = rem * (0.45 * c) if len(self.stage_train_pools["stage3"]) > 0 else 0.0
            w2 = rem - w3
        else:
            w1 = floor_s1
            w2 = float(getattr(self, "stage2_revisit_floor", 0.10)) if len(self.stage_train_pools["stage2"]) > 0 else 0.0
            w3 = max(0.0, 1.0 - w1 - w2) if len(self.stage_train_pools["stage3"]) > 0 else 0.0
            if w3 == 0.0 and w2 == 0.0:
                w1 = 1.0

        # Smooth cosine Stage-4 Taste/Meditation late-annealing ramp (strictly preserving w1 >= floor_s1!)
        if self.has_stage4 and p >= self.stage4_start_frac:
            sub4 = min(1.0, max(0.0, (p - self.stage4_start_frac) / max(1e-4, self.stage4_ramp_width)))
            c4 = 0.5 * (1.0 - math.cos(math.pi * sub4))
            max_w4 = max(0.0, min(self.stage4_peak_weight, 1.0 - floor_s1))
            w4 = max_w4 * c4
            # Keep w1 untouched (>= floor_s1); smoothly scale down w2 + w3 to make room for w4
            w1_eff = max(floor_s1, w1)
            rem_23 = max(0.0, 1.0 - w1_eff - w4)
            s23 = w2 + w3
            if s23 > 1e-9:
                w2 = rem_23 * (w2 / s23)
                w3 = rem_23 * (w3 / s23)
            else:
                w2 = 0.0
                w3 = 0.0
                w4 = max(0.0, 1.0 - w1_eff)
            if pulse_active:
                return self._apply_spaced_replay_pulse(w1_eff, w2, w3, w4, floor_s1)
            return w1_eff, w2, w3, w4
        if pulse_active:
            return self._apply_spaced_replay_pulse(w1, w2, w3, 0.0, floor_s1)
        return w1, w2, w3, 0.0

    def stage_mix_weights(self, progress: float, step: Optional[int] = None) -> Tuple[float, float, float]:
        """Backward-compatible 3-tuple view `(w1, w2, w3_plus_w4)` for callers expecting 3 weights."""
        w1, w2, w3, w4 = self.stage_mix_weights_4(progress, step=step)
        return w1, w2, w3 + w4

    def _collect_active_pools_and_sensory_counts(
        self,
        rng: np.random.Generator,
        local_bsz: int,
        w1: float,
        w2: float,
        w3: float,
        w4: float,
        allow_sft: bool = True,
        progress: Optional[float] = None,
    ) -> Tuple[int, int, List[ShardPoolMMap], List[float]]:
        """Computes exact row counts `(n_s1, n_s4mm)` and normalized `(text_pools, text_weights)` across Stage 2/3/4."""
        use_sft = bool(allow_sft and self.sft_train_pool is not None)
        if use_sft:
            replay_w = max(0.0, 1.0 - float(self.sft_mix_weight))
            w1 = w1 * replay_w
            w2 = w2 * replay_w
            w3 = w3 * replay_w
            w4 = w4 * replay_w

        has_s1 = (self.s1_train_pool is not None) and (w1 > 0.0)
        w4_mm = (w4 * float(self.s4_mm_weight_in_stage4)) if (self.s4_mm_train_pool is not None and w4 > 0.0) else 0.0
        w4_txt = max(0.0, w4 - w4_mm)

        text_pools: List[ShardPoolMMap] = []
        text_weights: List[float] = []
        if self.curriculum_mode == "gen2_v3_30b" and allow_sft:
            sft_scale = max(0.0, 1.0 - float(self.sft_mix_weight)) if use_sft else 1.0
            for st_name in ("stage2", "stage3", "stage4"):
                for pool, _ in self.stage_train_pools[st_name]:
                    gw = float(self._v3_global_weights.get(pool.name, 0.0)) * sft_scale
                    if gw > 0.0:
                        text_pools.append(pool)
                        text_weights.append(gw)
        elif self.curriculum_mode == "5b_en_focus" and allow_sft and progress is not None:
            phase = "stable" if float(progress) < PYRAMID_5B_EN_FOCUS_COOLDOWN_FRAC else "cooldown"
            _, pool_w = self._resolve_5b_phase_weights(phase)
            sft_scale = max(0.0, 1.0 - float(self.sft_mix_weight)) if use_sft else 1.0
            for st_name in ("stage2", "stage3", "stage4"):
                for pool, _ in self.stage_train_pools[st_name]:
                    gw = float(pool_w.get(pool.name, 0.0)) * sft_scale
                    if gw > 0.0:
                        text_pools.append(pool)
                        text_weights.append(gw)
        else:
            for st_name, st_w in (("stage2", w2), ("stage3", w3), ("stage4", w4_txt)):
                if st_w <= 0.0 or not self.stage_train_pools[st_name]:
                    continue
                sub_tot = sum(w for _, w in self.stage_train_pools[st_name])
                for pool, pw in self.stage_train_pools[st_name]:
                    text_pools.append(pool)
                    text_weights.append(st_w * (pw / max(1e-9, sub_tot)))
        if use_sft and self.sft_train_pool is not None:
            text_pools.append(self.sft_train_pool)
            text_weights.append(float(self.sft_mix_weight))

        tot_w = max(1e-9, (w1 if has_s1 else 0.0) + w4_mm + sum(text_weights))
        if not text_pools and w4_mm <= 0.0 and self.s1_train_pool is not None:
            n_s1 = local_bsz
        elif has_s1:
            exact_s1 = local_bsz * (w1 / tot_w)
            base_n = int(math.floor(exact_s1))
            rem_p = exact_s1 - base_n
            n_s1 = base_n + (1 if float(rng.random()) < rem_p else 0)
            n_s1 = min(local_bsz, n_s1)
        else:
            n_s1 = 0

        rem_slots = local_bsz - n_s1
        if rem_slots > 0 and w4_mm > 0.0 and self.s4_mm_train_pool is not None:
            if not text_pools:
                n_s4mm = rem_slots
            else:
                exact_4m = local_bsz * (w4_mm / tot_w)
                base_4 = int(math.floor(exact_4m))
                rem_4 = exact_4m - base_4
                n_s4mm = min(rem_slots, base_4 + (1 if float(rng.random()) < rem_4 else 0))
        else:
            n_s4mm = 0
        return n_s1, n_s4mm, text_pools, text_weights

    def fetch_rank_step_batch(
        self,
        step: int,
        progress: float,
        local_bsz: int,
        seq_len: int,
        device: torch.device,
        force_stage: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[List[Tuple[Any, ...]]]]:
        """Deterministic per-(step, rank) batch fetch (`0` overlap across DDP ranks, bit-identical across Weave & GPT!).
        Returns `(xb [B_loc, L], yb [B_loc, L], loss_mask [B_loc, L], row_media_events)`."""
        rng = np.random.default_rng(self.seed + step * 10007 + self.rank * 997)
        if force_stage is not None:
            w_map4 = {
                "stage1": (1.0, 0.0, 0.0, 0.0),
                "stage2": (0.0, 1.0, 0.0, 0.0),
                "stage3": (0.0, 0.0, 1.0, 0.0),
                "stage4": (0.0, 0.0, 0.0, 1.0),
            }[force_stage]
            is_replay_pulse = False
        else:
            is_replay_pulse = self.is_spaced_replay_pulse(step)
            if is_replay_pulse:
                self.spaced_replay_pulses_served += 1
            w_map4 = self.stage_mix_weights_4(progress, step=step)

        w1, w2, w3, w4 = w_map4
        n_s1, n_s4mm, text_pools, text_weights = self._collect_active_pools_and_sensory_counts(
            rng, local_bsz, w1, w2, w3, w4, allow_sft=(force_stage is None), progress=progress
        )

        n_txt = local_bsz - n_s1 - n_s4mm
        xs = np.empty((local_bsz, seq_len), dtype=np.int64)
        ys = np.empty((local_bsz, seq_len), dtype=np.int64)
        ms = np.ones((local_bsz, seq_len), dtype=np.float32)
        fact_row_mask = np.ones((local_bsz,), dtype=np.float32)
        all_events: List[List[Tuple[Any, ...]]] = [[] for _ in range(local_bsz)]

        # Permute row positions so every microbatch slice `mb_i` gets a balanced mix of Stage-1, Stage-4 MM, and text!
        perm = rng.permutation(local_bsz)
        s1_rows = perm[:n_s1]
        s4mm_rows = perm[n_s1 : n_s1 + n_s4mm]
        txt_rows = perm[n_s1 + n_s4mm :]

        if n_s1 > 0 and self.s1_train_pool is not None:
            x1, y1, m1, ev1 = self._sample_s1_sensory_rows(
                rng, n_s1, seq_len, apply_partial_drop=True, is_replay=is_replay_pulse
            )
            for idx_src, r_dst in enumerate(s1_rows):
                r_i = int(r_dst)
                xs[r_i] = x1[idx_src]
                ys[r_i] = y1[idx_src]
                ms[r_i] = m1[idx_src]
                fact_row_mask[r_i] = 1.0
                all_events[r_i] = ev1[idx_src]

        if n_s4mm > 0 and self.s4_mm_train_pool is not None:
            x4, y4, m4, ev4 = self.s4_mm_train_pool.sample_packed_sensory_rows(
                rng, n_s4mm, seq_len, apply_partial_drop=False, is_replay=is_replay_pulse
            )
            for idx_src, r_dst in enumerate(s4mm_rows):
                r_i = int(r_dst)
                xs[r_i] = x4[idx_src]
                ys[r_i] = y4[idx_src]
                ms[r_i] = m4[idx_src]
                fact_row_mask[r_i] = 1.0
                all_events[r_i] = ev4[idx_src]

        if n_txt > 0:
            if not text_pools:
                for st_name in ("stage2", "stage3", "stage4"):
                    for pool, pw in self.stage_train_pools[st_name]:
                        text_pools.append(pool)
                        text_weights.append(pw)
            probs = np.asarray(text_weights, dtype=np.float64)
            probs /= probs.sum()
            chosen_p = rng.choice(len(text_pools), size=n_txt, replace=True, p=probs)
            for pi in np.unique(chosen_p):
                sub_pos = np.where(chosen_p == pi)[0]
                pool_obj = text_pools[int(pi)]
                p_name = pool_obj.name
                is_fact_pool = 0.0 if (p_name in COGNITIVE_MASKED_POOLS) else 1.0
                xb_p, yb_p, mb_p = pool_obj.sample_sequences_with_mask(
                    rng, len(sub_pos), seq_len, is_replay=is_replay_pulse
                )
                for j_k, pos_k in enumerate(sub_pos):
                    r_i = int(txt_rows[int(pos_k)])
                    xs[r_i] = xb_p[j_k]
                    ys[r_i] = yb_p[j_k]
                    ms[r_i] = mb_p[j_k]
                    fact_row_mask[r_i] = is_fact_pool

        self.last_batch_fact_mask = torch.from_numpy(fact_row_mask).to(device=device, non_blocking=True)
        ms_norm = _normalize_row_loss_mask(ms)
        return (
            torch.from_numpy(xs).to(device=device, non_blocking=True),
            torch.from_numpy(ys).to(device=device, non_blocking=True),
            torch.from_numpy(ms_norm).to(device=device, non_blocking=True),
            all_events,
        )

    def fetch_rank_step_batch_streaming(
        self,
        step: int,
        progress: float,
        local_bsz: int,
        seq_len: int,
        device: torch.device,
        stint_windows: int = 16,
        hot_slot_frac: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[List[Tuple[Any, ...]]], torch.Tensor]:
        """R130 Streaming State Carry-Over Batch Fetch (with Bionic Hot/Cold Slot Balance `hot_slot_frac`):
        - Top `n_hot = round(local_bsz * hot_slot_frac)` lanes (`hot_start..B-1`) hold persistent continuous cursors
          advancing by `+seq_len` tokens across consecutive steps (`carry_mask[r] = 1.0`), resetting ONLY on true
          `ID_EOS`, fresh stint/pool, or isolated multimodal tokens (`carry_mask[r] = 0.0`);
        - Low lanes `0..hot_start-1` (`0..n_sens-1` Stage-1 + Stage-4 MM sensory episodes + `n_sens..hot_start-1`
          fresh cold text windows) ALWAYS start cleanly from resting state `S = 0` (`carry_mask[r] = 0.0`)."""
        rng = np.random.default_rng(self.seed + step * 10007 + self.rank * 997)
        is_replay_pulse = self.is_spaced_replay_pulse(step)
        if is_replay_pulse:
            self.spaced_replay_pulses_served += 1
        w1, w2, w3, w4 = self.stage_mix_weights_4(progress, step=step)
        n_s1, n_s4mm, text_pools, text_weights = self._collect_active_pools_and_sensory_counts(
            rng, local_bsz, w1, w2, w3, w4
        )
        active_pool_names = {p.name for p in text_pools}
        n_sens = n_s1 + n_s4mm

        if not hasattr(self, "_stream_slots") or len(self._stream_slots) != local_bsz:
            self._stream_slots: List[Optional[Dict[str, Any]]] = [None] * local_bsz
            self.stream_carry_total_batch_rows = 0
            self.stream_carry_cold_sensory_rows = 0
            self.stream_carry_cold_text_rows = 0
            self.stream_carry_hot_lane_rows = 0
            self.stream_carry_total_text_rows = 0
            self.stream_carry_continued_rows = 0
            self.stream_carry_depth_sum = 0
            self.stream_carry_hot_depth_sum = 0

        hot_frac_clamped = max(0.0, min(1.0, float(hot_slot_frac)))
        n_hot_target = int(round(float(local_bsz) * hot_frac_clamped))
        # Deterministically interleave persistent Hot lanes evenly across `0..local_bsz-1`
        # (invariant across steps for fixed `(local_bsz, hot_frac)` so every hot lane keeps its permanent
        # `rank_stream_state[r_i]`, while distributing Hot / Cold / Sensory rows evenly across `grad_accum` microbatches!).
        if n_hot_target <= 0:
            base_hot_lanes: List[int] = []
        elif n_hot_target >= local_bsz:
            base_hot_lanes = list(range(local_bsz))
        else:
            base_hot_lanes = [int((i * local_bsz + (local_bsz // 2)) // n_hot_target) for i in range(n_hot_target)]
        base_hot_set = set(base_hot_lanes)
        base_cold_lanes = [r for r in range(local_bsz) if r not in base_hot_set]

        def _pick_even_lanes(pool_list: List[int], k: int) -> Tuple[List[int], List[int]]:
            if k <= 0 or not pool_list:
                return [], list(pool_list)
            if k >= len(pool_list):
                return list(pool_list), []
            n_p = len(pool_list)
            chosen_pos = {int((i * n_p + (n_p // 2)) // k) for i in range(k)}
            picked = [pool_list[p] for p in range(n_p) if p in chosen_pos]
            rem = [pool_list[p] for p in range(n_p) if p not in chosen_pos]
            return picked, rem

        n_sens_cold = min(n_sens, len(base_cold_lanes))
        sens_from_cold, cold_text_lanes = _pick_even_lanes(base_cold_lanes, n_sens_cold)
        n_sens_spill = n_sens - n_sens_cold
        sens_from_hot, active_hot_lanes = _pick_even_lanes(base_hot_lanes, n_sens_spill)
        sens_lanes = sorted(sens_from_cold + sens_from_hot)
        s1_lanes, s4mm_lanes = _pick_even_lanes(sens_lanes, n_s1)
        active_hot_set = set(active_hot_lanes)
        self.last_batch_hot_mask: List[bool] = [r in active_hot_set for r in range(local_bsz)]
        self.last_batch_hot_start = min(active_hot_lanes) if active_hot_lanes else int(local_bsz)

        xs = np.empty((local_bsz, seq_len), dtype=np.int64)
        ys = np.empty((local_bsz, seq_len), dtype=np.int64)
        ms = np.ones((local_bsz, seq_len), dtype=np.float32)
        fact_row_mask = np.ones((local_bsz,), dtype=np.float32)
        carry_mask = np.zeros((local_bsz,), dtype=np.float32)
        all_events: List[List[Tuple[Any, ...]]] = [[] for _ in range(local_bsz)]

        # Evenly interleaved cold lanes for Stage-1 sensory episodes (strictly cold S=0!)
        if n_s1 > 0 and self.s1_train_pool is not None:
            x1, y1, m1, ev1 = self._sample_s1_sensory_rows(
                rng, n_s1, seq_len, apply_partial_drop=True, is_replay=is_replay_pulse
            )
            for src_i, r_i in enumerate(s1_lanes):
                xs[r_i] = x1[src_i]
                ys[r_i] = y1[src_i]
                ms[r_i] = m1[src_i]
                fact_row_mask[r_i] = 1.0
                carry_mask[r_i] = 0.0
                all_events[r_i] = ev1[src_i]
                self._stream_slots[r_i] = None
            self.stream_carry_cold_sensory_rows += int(n_s1)

        # Evenly interleaved cold lanes for Stage-4 multimodal cartoons/paintings (strictly cold S=0!)
        if n_s4mm > 0 and self.s4_mm_train_pool is not None:
            x4, y4, m4, ev4 = self.s4_mm_train_pool.sample_packed_sensory_rows(
                rng, n_s4mm, seq_len, apply_partial_drop=False, is_replay=is_replay_pulse
            )
            for k_i, r_i in enumerate(s4mm_lanes):
                xs[r_i] = x4[k_i]
                ys[r_i] = y4[k_i]
                ms[r_i] = m4[k_i]
                fact_row_mask[r_i] = 1.0
                carry_mask[r_i] = 0.0
                all_events[r_i] = ev4[k_i]
                self._stream_slots[r_i] = None
            self.stream_carry_cold_sensory_rows += int(n_s4mm)

        self.stream_carry_total_batch_rows += int(local_bsz)
        n_txt = local_bsz - n_sens
        if n_txt > 0:
            if not text_pools:
                for st_name in ("stage2", "stage3", "stage4"):
                    for pool, pw in self.stage_train_pools[st_name]:
                        text_pools.append(pool)
                        text_weights.append(pw)
                active_pool_names = {p.name for p in text_pools}
            probs = np.asarray(text_weights, dtype=np.float64)
            probs /= probs.sum()
            span = seq_len + 1

            # 1) Dedicated Cold-Start Text Slots (interleaved): every window starts fresh at S=0!
            for r_i in cold_text_lanes:
                self._stream_slots[r_i] = None
                pi = int(rng.choice(len(text_pools), p=probs))
                pool_obj = text_pools[pi]
                xs[r_i], ys[r_i], ms[r_i] = pool_obj.sample_one_cold_window(rng, seq_len, is_replay=is_replay_pulse)
                fact_row_mask[r_i] = 0.0 if (pool_obj.name in COGNITIVE_MASKED_POOLS) else 1.0
                carry_mask[r_i] = 0.0
                self.stream_carry_total_text_rows += 1
                self.stream_carry_cold_text_rows += 1
                self.stream_carry_depth_sum += 1

            # 2) Persistent Hot Continuous-Stream Slots (permanent interleaved lane indices!)
            for r_i in active_hot_lanes:
                slot = self._stream_slots[r_i]
                can_continue = False
                if (
                    slot is not None
                    and slot["pool_name"] in active_pool_names
                    and slot["windows_left"] > 0
                    and bool(slot.get("is_replay", False)) == bool(is_replay_pulse)
                ):
                    arr = slot["pool_obj"].arrays[slot["shard_idx"]]
                    slot_max_end = int(slot.get("max_end", int(arr.shape[0])))
                    if slot["offset"] + span <= slot_max_end:
                        can_continue = True

                precomputed_chunk: Optional[np.ndarray] = None
                precomputed_mask: Optional[np.ndarray] = None
                if not can_continue:
                    pi = int(rng.choice(len(text_pools), p=probs))
                    pool_obj = text_pools[pi]
                    valid_shards, sp_probs = pool_obj._shard_sampling_table(span, is_replay_pulse)
                    si = int(rng.choice(valid_shards, p=sp_probs))
                    arr = pool_obj.arrays[si]
                    off = 0
                    for _ in range(8):
                        off = pool_obj._sample_offset_for_shard(rng, si, span, is_replay=is_replay_pulse)
                        precomputed_chunk = arr[off : off + span].astype(np.int64)
                        precomputed_mask = ShardPoolMMap.compute_loss_mask_with_lookback(arr, off, precomputed_chunk)
                        if float(precomputed_mask.sum()) > 0.0:
                            break
                    if pool_obj.replay_reserve_frac > 0.0 and not is_replay_pulse:
                        slot_max_end = int(pool_obj.split_tokens[si]) if int(pool_obj.split_tokens[si]) >= span else int(arr.shape[0])
                    else:
                        slot_max_end = int(arr.shape[0])
                    # Stagger initial stint length across lanes so resets distribute evenly across steps
                    w_left = int(((r_i + self.rank * 7) % max(1, stint_windows)) + 1) if slot is None else int(stint_windows)
                    slot = {
                        "pool_name": pool_obj.name,
                        "pool_obj": pool_obj,
                        "shard_idx": si,
                        "offset": off,
                        "windows_left": w_left,
                        "depth_windows": 0,
                        "is_replay": bool(is_replay_pulse),
                        "max_end": slot_max_end,
                    }
                    self._stream_slots[r_i] = slot
                    carry_mask[r_i] = 0.0
                else:
                    carry_mask[r_i] = 1.0

                arr = slot["pool_obj"].arrays[slot["shard_idx"]]
                off = slot["offset"]
                if precomputed_chunk is not None and precomputed_mask is not None:
                    chunk = precomputed_chunk
                    m_row = precomputed_mask
                else:
                    chunk = arr[off : off + span].astype(np.int64)
                    m_row = ShardPoolMMap.compute_loss_mask_with_lookback(arr, off, chunk)
                xs[r_i] = chunk[:-1]
                ys[r_i] = chunk[1:]
                # Isolated multimodal tokens (4..12: vision/audio/fovea/periph/etc.) ALWAYS start cold at S=0!
                if bool(((xs[r_i] >= 4) & (xs[r_i] <= 12)).any()):
                    carry_mask[r_i] = 0.0
                    slot["depth_windows"] = 0
                ms[r_i] = m_row
                fact_row_mask[r_i] = 0.0 if (slot["pool_name"] in COGNITIVE_MASKED_POOLS) else 1.0
                slot["offset"] = off + seq_len
                slot["windows_left"] -= 1
                slot["depth_windows"] += 1

                self.stream_carry_total_text_rows += 1
                self.stream_carry_hot_lane_rows += 1
                if carry_mask[r_i] > 0.5:
                    self.stream_carry_continued_rows += 1
                self.stream_carry_depth_sum += slot["depth_windows"]
                self.stream_carry_hot_depth_sum += slot["depth_windows"]

        self.last_batch_fact_mask = torch.from_numpy(fact_row_mask).to(device=device, non_blocking=True)
        ms_norm = _normalize_row_loss_mask(ms)
        return (
            torch.from_numpy(xs).to(device=device, non_blocking=True),
            torch.from_numpy(ys).to(device=device, non_blocking=True),
            torch.from_numpy(ms_norm).to(device=device, non_blocking=True),
            all_events,
            torch.from_numpy(carry_mask).to(device=device, non_blocking=True),
        )

    def fetch_rank_step_batch_pageflip(
        self,
        step: int,
        progress: float,
        local_bsz: int,
        seq_len: int,
        device: torch.device,
        warmup_frac: float = 0.20,
        stint_windows: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[List[Tuple[str, int, int, int]]], int]:
        """R135 Bionic Page-Flipping Sliding Window (`S = 0` clean start + `warmup_frac` re-read overlap with `loss_mask = 0`):
          - Every window starts cleanly at resting state `S = 0` (`init_state = None` — zero stale state drift/cold-start tax);
          - Stage-2/3 text lanes load `[cursor - w_ov : cursor + new_stride]` (`w_ov = round(warmup_frac * seq_len)`,
            `new_stride = seq_len - w_ov`), setting `loss_mask[:, :w_ov] = 0.0` (strictly forward-only context warmup,
            NEVER double-counted in CE loss, Hebbian counts, or new-token budget!) and `loss_mask[:, w_ov:]` on the
            `80%` (`new_stride`) brand-new bytes; advancing `cursor += new_stride`;
          - Isolated Stage-1 multimodal sensory rows (`0..n_s1-1`) keep zero overlap and clean `S = 0` start."""
        rng = np.random.default_rng(self.seed + step * 10007 + self.rank * 997)
        is_replay_pulse = self.is_spaced_replay_pulse(step)
        if is_replay_pulse:
            self.spaced_replay_pulses_served += 1
        w1, w2, w3, w4 = self.stage_mix_weights_4(progress, step=step)
        n_s1, n_s4mm, text_pools, text_weights = self._collect_active_pools_and_sensory_counts(
            rng, local_bsz, w1, w2, w3, w4
        )
        active_pool_names = {p.name for p in text_pools}
        n_sens = n_s1 + n_s4mm

        w_ov = max(1, min(seq_len - 64, int(round(float(warmup_frac) * float(seq_len)))))
        new_stride = seq_len - w_ov

        if not hasattr(self, "_pageflip_slots") or len(self._pageflip_slots) != local_bsz:
            self._pageflip_slots: List[Optional[Dict[str, Any]]] = [None] * local_bsz
            self.r135_total_batch_rows = 0
            self.r135_sensory_cold_rows = 0
            self.r135_text_rows = 0
            self.r135_continued_pageflip_rows = 0
            self.r135_overlap_mask_max_abs = 0.0

        xs = np.empty((local_bsz, seq_len), dtype=np.int64)
        ys = np.empty((local_bsz, seq_len), dtype=np.int64)
        ms = np.zeros((local_bsz, seq_len), dtype=np.float32)
        fact_row_mask = np.ones((local_bsz,), dtype=np.float32)
        all_events: List[List[Tuple[Any, ...]]] = [[] for _ in range(local_bsz)]
        new_bytes_rank = 0

        if n_s1 > 0 and self.s1_train_pool is not None:
            x1, y1, m1, ev1 = self._sample_s1_sensory_rows(
                rng, n_s1, seq_len, apply_partial_drop=True, is_replay=is_replay_pulse
            )
            for r_i in range(n_s1):
                xs[r_i] = x1[r_i]
                ys[r_i] = y1[r_i]
                ms[r_i] = m1[r_i]
                fact_row_mask[r_i] = 1.0
                all_events[r_i] = ev1[r_i]
                self._pageflip_slots[r_i] = None
                new_bytes_rank += seq_len
            self.r135_sensory_cold_rows += int(n_s1)

        if n_s4mm > 0 and self.s4_mm_train_pool is not None:
            x4, y4, m4, ev4 = self.s4_mm_train_pool.sample_packed_sensory_rows(
                rng, n_s4mm, seq_len, apply_partial_drop=False, is_replay=is_replay_pulse
            )
            for k_i in range(n_s4mm):
                r_i = n_s1 + k_i
                xs[r_i] = x4[k_i]
                ys[r_i] = y4[k_i]
                ms[r_i] = m4[k_i]
                fact_row_mask[r_i] = 1.0
                all_events[r_i] = ev4[k_i]
                self._pageflip_slots[r_i] = None
                new_bytes_rank += seq_len
            self.r135_sensory_cold_rows += int(n_s4mm)

        self.r135_total_batch_rows += int(local_bsz)
        n_txt = local_bsz - n_sens
        if n_txt > 0:
            if not text_pools:
                for st_name in ("stage2", "stage3", "stage4"):
                    for pool, pw in self.stage_train_pools[st_name]:
                        text_pools.append(pool)
                        text_weights.append(pw)
                active_pool_names = {p.name for p in text_pools}
            probs = np.asarray(text_weights, dtype=np.float64)
            probs /= probs.sum()

            for r_i in range(n_sens, local_bsz):
                slot = self._pageflip_slots[r_i]
                can_continue = False
                if (
                    slot is not None
                    and slot["pool_name"] in active_pool_names
                    and slot["windows_left"] > 0
                    and bool(slot.get("is_replay", False)) == bool(is_replay_pulse)
                ):
                    arr = slot["pool_obj"].arrays[slot["shard_idx"]]
                    slot_min_start = int(slot.get("min_start", 0))
                    slot_max_end = int(slot.get("max_end", int(arr.shape[0])))
                    if (slot["cursor_new"] - w_ov) >= slot_min_start and (slot["cursor_new"] + new_stride + 1) <= slot_max_end:
                        can_continue = True

                pre_pf_chunk: Optional[np.ndarray] = None
                pre_pf_mask: Optional[np.ndarray] = None
                if not can_continue:
                    pi = int(rng.choice(len(text_pools), p=probs))
                    pool_obj = text_pools[pi]
                    valid_shards, sp_probs = pool_obj._shard_sampling_table(seq_len + 1, is_replay_pulse, pageflip=True)
                    si = int(rng.choice(valid_shards, p=sp_probs))
                    arr = pool_obj.arrays[si]
                    L_arr = int(arr.shape[0])
                    if pool_obj.replay_reserve_frac > 0.0:
                        sp_tok = int(pool_obj.split_tokens[si])
                        if not is_replay_pulse and sp_tok >= (seq_len + 1):
                            slot_min_start, slot_max_end = 0, sp_tok
                        elif is_replay_pulse and (L_arr - sp_tok) >= (seq_len + 1):
                            slot_min_start, slot_max_end = sp_tok, L_arr
                        else:
                            slot_min_start, slot_max_end = 0, L_arr
                    else:
                        slot_min_start, slot_max_end = 0, L_arr
                    min_cur = slot_min_start + w_ov
                    max_cur = max(min_cur + 1, slot_max_end - new_stride - 1)
                    cur_new = min_cur
                    for _ in range(8):
                        if pool_obj.replay_reserve_frac > 0.0 and is_replay_pulse:
                            st_try = pool_obj._sample_offset_for_shard(rng, si, seq_len + 1, is_replay=True)
                            cur_new = st_try + w_ov
                        else:
                            cur_new = int(rng.integers(min_cur, max_cur))
                            st_try = cur_new - w_ov
                        pre_pf_chunk = arr[st_try : st_try + seq_len + 1].astype(np.int64)
                        pre_pf_mask = ShardPoolMMap.compute_loss_mask_with_lookback(arr, st_try, pre_pf_chunk)
                        pre_pf_mask[:w_ov] = 0.0
                        if float(pre_pf_mask.sum()) > 0.0:
                            break
                    w_left = int(((r_i + self.rank * 7) % max(1, stint_windows)) + 1) if slot is None else int(stint_windows)
                    slot = {
                        "pool_name": pool_obj.name,
                        "pool_obj": pool_obj,
                        "shard_idx": si,
                        "cursor_new": cur_new,
                        "windows_left": w_left,
                        "is_replay": bool(is_replay_pulse),
                        "min_start": slot_min_start,
                        "max_end": slot_max_end,
                    }
                    self._pageflip_slots[r_i] = slot
                else:
                    self.r135_continued_pageflip_rows += 1

                arr = slot["pool_obj"].arrays[slot["shard_idx"]]
                start_idx = int(slot["cursor_new"]) - w_ov
                if pre_pf_chunk is not None and pre_pf_mask is not None:
                    chunk = pre_pf_chunk
                    m_pf = pre_pf_mask
                else:
                    chunk = arr[start_idx : start_idx + seq_len + 1].astype(np.int64)
                    m_pf = ShardPoolMMap.compute_loss_mask_with_lookback(arr, start_idx, chunk)
                    # STRICT ANTI-DOUBLE-MEMORIZATION IRON LAW:
                    # Prefix `[0..w_ov)` has `loss_mask == 0.0`; ONLY `[w_ov..seq_len)` new content receives CE loss!
                    m_pf[:w_ov] = 0.0
                xs[r_i] = chunk[:-1]
                ys[r_i] = chunk[1:]
                ms[r_i] = m_pf
                fact_row_mask[r_i] = 0.0 if (slot["pool_name"] in COGNITIVE_MASKED_POOLS) else 1.0
                slot["cursor_new"] = int(slot["cursor_new"]) + new_stride
                slot["windows_left"] -= 1
                new_bytes_rank += new_stride
                self.r135_text_rows += 1

        ms_norm = _normalize_row_loss_mask(ms)
        if n_txt > 0:
            ov_max = float(np.abs(ms_norm[n_sens:, :w_ov]).max())
            assert ov_max == 0.0, f"FATAL R135 violation: non-zero loss_mask ({ov_max}) in 20% warmup prefix!"
            self.r135_overlap_mask_max_abs = max(self.r135_overlap_mask_max_abs, ov_max)
        self.last_batch_fact_mask = torch.from_numpy(fact_row_mask).to(device=device, non_blocking=True)
        return (
            torch.from_numpy(xs).to(device=device, non_blocking=True),
            torch.from_numpy(ys).to(device=device, non_blocking=True),
            torch.from_numpy(ms_norm).to(device=device, non_blocking=True),
            all_events,
            int(new_bytes_rank),
        )

