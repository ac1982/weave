r"""Stdlib-only `datasets_v3` Pool Registry, Explicit Non-Diluted `gen2_v3_30b` Recipe & Epoch Budget Gate.

Kept strictly free of `torch` / `numpy` imports so BOTH `weave/data/pyramid.py` AND
`scripts/data/pull_datasets_v3.py` share a single source of truth even on lightweight
CPU-only S3 pull hosts.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import os
# Zero references to any purged junk pools (zero mislabelled code/ads, zero Cosmopedia AI slop,
# zero mid-sentence truncated v5/v6 pools, zero refusal/hallucination poisoned pools).
DATASETS_V3_S3_ROOT: str = os.environ.get("WEAVE_DATASETS_V3_S3_ROOT", "")

DATASETS_V3_POOLS: Dict[str, Dict[str, Any]] = {
    # --- 0F Sensory SSL (unlabelled sensory prediction streams; weight 0 in text/1F-4F pretrain) ---
    "1f_geo_weather_season": {
        "floor": "0f",
        "rel_dir": "0f_sensory_ssl/1f_geo_weather_season",
        "modality": "sensory_ssl",
        "train_tokens": 0,
        "has_manifest": True,
        "status": "live",
    },
    "1f_animal_ecology": {
        "floor": "0f",
        "rel_dir": "0f_sensory_ssl/1f_animal_ecology",
        "modality": "sensory_ssl",
        "train_tokens": 0,  # 18,826 train clips, 964 val clips
        "has_manifest": True,
        "status": "live",
    },
    "0f_general_video": {
        "floor": "0f",
        "rel_dir": "0f_sensory_ssl/1f_general_video",
        "modality": "sensory_ssl",
        "train_tokens": 0,  # 77,640 train clips, 2,360 val clips
        "has_manifest": True,
        "status": "live",
    },
    "0f_phys_ms_sec": {
        "floor": "0f",
        "rel_dir": "0f_sensory_ssl/1f_phys_ms_sec",
        "modality": "sensory_ssl",
        "train_tokens": 0,  # 69,406 train clips, 3,616 val clips
        "has_manifest": True,
        "status": "live",
    },
    "0f_embodied_manip": {
        "floor": "0f",
        "rel_dir": "0f_sensory_ssl/1f_embodied_manip",
        "modality": "sensory_ssl",
        "train_tokens": 0,  # 19,400 train clips, 600 val clips
        "has_manifest": True,
        "status": "live",
    },
    "0f_env_soundscape": {
        "floor": "0f",
        "rel_dir": "0f_sensory_ssl/1f_env_soundscape",
        "modality": "sensory_ssl",
        "train_tokens": 0,  # 11,179 train clips, 913 val clips
        "has_manifest": True,
        "status": "live",
    },
    # --- 1F Grounded World v2 (Cortex v3 native 4+4+4 pulse protocol, d_mel=32, EN/ZH monolingual; v1 + audited 12-13 expansion, silent-audio fixed) ---
    "1f_still_spatial": {
        "floor": "1f",
        "rel_dir": "1f_grounded_world_v2/1f_still_spatial",
        "modality": "sensory_1f",
        "train_tokens": 178_059_297,  # 840,917 train eps (v1 + screened expansion minus witw/unzh/EX-3)
        "has_manifest": True,
        "status": "live",
    },
    "1f_audio_soundscape": {
        "floor": "1f",
        "rel_dir": "1f_grounded_world_v2/1f_audio_soundscape",
        "modality": "sensory_1f",
        "train_tokens": 33_156_606,  # 965,213 train eps
        "has_manifest": True,
        "status": "live",
    },
    "1f_general_video": {
        "floor": "1f",
        "rel_dir": "1f_grounded_world_v2/1f_general_video",
        "modality": "sensory_1f",
        "train_tokens": 8_501_152,  # 130,587 train eps (silent-audio fixed) + 0F 77,640 clips
        "has_manifest": True,
        "status": "live",
    },
    "1f_phys_ms_sec": {
        "floor": "1f",
        "rel_dir": "1f_grounded_world_v2/1f_phys_ms_sec",
        "modality": "sensory_1f",
        "train_tokens": 15_606_261,  # 470,645 train eps (silent-audio fixed) + 0F 69,406 clips
        "has_manifest": True,
        "status": "live",
    },
    "1f_embodied_manip": {
        "floor": "1f",
        "rel_dir": "1f_grounded_world_v2/1f_embodied_manip",
        "modality": "sensory_1f",
        "train_tokens": 4_035_251,  # 146,383 train eps (silent-audio fixed)
        "has_manifest": True,
        "status": "live",
    },
    "1f_env_soundscape": {
        "floor": "1f",
        "rel_dir": "1f_grounded_world_v2/1f_env_soundscape",
        "modality": "sensory_1f",
        "train_tokens": 2_616_050,  # 100,075 train eps
        "has_manifest": True,
        "status": "live",
    },
    # --- 2F Narrative, Social, Everyday World & Clean EN/ZH Backbone ---
    "s2_en_climbmix_v9_nc": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/s2_en_climbmix_v9_nc",
        "modality": "text",
        "train_tokens": 11_391_578_315,
        "has_manifest": True,
        "status": "live",
    },
    "s2_en_narrative_350bt_v7": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/s2_en_narrative_350bt_v7",
        "modality": "text",
        "train_tokens": 15_913_499_927,
        "has_manifest": True,
        "status": "live",
    },
    "2f_nemotron_cc_hq": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/2f_nemotron_cc_hq",
        "modality": "text",
        "train_tokens": 7_691_201_270,
        "has_manifest": True,
        "status": "live",
    },
    "s2_en_dclm_v9": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/s2_en_dclm_v9",
        "modality": "text",
        "train_tokens": 7_196_268_646,
        "has_manifest": True,
        "status": "live",
    },
    "s2_zh_narrative_v7": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/s2_zh_narrative_v7",
        "modality": "text",
        "train_tokens": 9_944_107_193,
        "has_manifest": True,
        "status": "live",
    },
    "s2_world_en_commonsense_v6": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/s2_world_en_commonsense_v6",
        "modality": "text",
        "train_tokens": 2_044_322_021,
        "has_manifest": True,
        "status": "live",
    },
    "s2_world_zh_nonfic_v6": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/s2_world_zh_nonfic_v6",
        "modality": "text",
        "train_tokens": 1_312_390_260,
        "has_manifest": True,
        "status": "live",
    },
    "s2_en_long_fiction_v6": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/s2_en_long_fiction_v6",
        "modality": "text",
        "train_tokens": 783_973_544,
        "has_manifest": True,
        "status": "live",
    },
    "v10_s2_long_stream_evo": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/v10_s2_long_stream_evo",
        "modality": "text",
        "train_tokens": 350_005_954,
        "has_manifest": True,
        "status": "live",
    },
    "2f_en_modern_books_hq": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/2f_en_modern_books_hq",
        "modality": "text",
        "train_tokens": 2_000_005_020,
        "has_manifest": True,
        "status": "live",
    },
    "2f_zh_modern_books_hq": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/2f_zh_modern_books_hq",
        "modality": "text",
        "train_tokens": 817_279_219,
        "has_manifest": True,
        "status": "live",
    },
    "2f_long_dialogue_interviews": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/2f_long_dialogue_interviews",
        "modality": "text",
        "train_tokens": 416_920_960,
        "has_manifest": True,
        "status": "live",
    },
    "2f_zh_classical_history_strategy": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/2f_zh_classical_history_strategy",
        "modality": "text",
        "train_tokens": 298_373_911,
        "has_manifest": True,
        "status": "live",
    },
    "2f_en_zh_rosetta_parallel": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/2f_en_zh_rosetta_parallel",
        "modality": "text",
        "train_tokens": 216_215_842,
        "has_manifest": True,
        "status": "live",
    },
    "2f_en_encyclopedia_textbooks": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/2f_en_encyclopedia_textbooks",
        "modality": "text",
        "train_tokens": 210_975_753,
        "has_manifest": True,
        "status": "live",
    },
    "ebook_v4_narrative": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/ebook_v4_narrative",
        "modality": "text",
        "train_tokens": 238_995_195,
        "has_manifest": True,
        "status": "live",
    },
    "v1_narrative": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/v1_narrative",
        "modality": "text",
        "train_tokens": 204_646_680,
        "has_manifest": False,
        "status": "live",
    },
    "s2_everyday_howto": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/s2_everyday_howto",
        "modality": "text",
        "train_tokens": 195_898_352,
        "has_manifest": True,
        "status": "live",
    },
    "ebook_v3_narrative": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/ebook_v3_narrative",
        "modality": "text",
        "train_tokens": 110_327_215,
        "has_manifest": True,
        "status": "live",
    },
    "s2_zh_modern_narrative": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/s2_zh_modern_narrative",
        "modality": "text",
        "train_tokens": 99_857_533,
        "has_manifest": True,
        "status": "live",
    },
    "2f_en_zh_lexicon_rosetta": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/2f_en_zh_lexicon_rosetta",
        "modality": "text",
        "train_tokens": 51_159_084,
        "has_manifest": True,
        "status": "live",
    },
    "s2_en_modern_narrative": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/s2_en_modern_narrative",
        "modality": "text",
        "train_tokens": 45_144_660,
        "has_manifest": True,
        "status": "live",
    },
    "v1_zh_literary": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/v1_zh_literary",
        "modality": "text",
        "train_tokens": 19_526_909,
        "has_manifest": False,
        "status": "live",
    },
    "2f_es_ja_lexicon_rosetta": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/2f_es_ja_lexicon_rosetta",
        "modality": "text",
        "train_tokens": 11_609_918,
        "has_manifest": True,
        "status": "live",
    },
    "v1_tom": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/v1_tom",
        "modality": "text",
        "train_tokens": 5_591_961,
        "has_manifest": False,
        "status": "live",
    },
    "v1_social_causal": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/v1_social_causal",
        "modality": "text",
        "train_tokens": 5_959_842,
        "has_manifest": False,
        "status": "live",
    },
    "2f_human_strategy_deduction": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/2f_human_strategy_deduction",
        "modality": "text",
        "train_tokens": 2_171_962,
        "has_manifest": True,
        "status": "live",
    },
    "2f_books_ok_canon": {
        "floor": "2f",
        "rel_dir": "2f_narrative_social/2f_books_ok_canon",
        "modality": "text",
        "train_tokens": 475_248,
        "has_manifest": True,
        "status": "live",
    },
    # --- 3F Abstract Reasoning, Real Code Repositories, Math & STEM ---
    "s3_en_stem_350bt_v7": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/s3_en_stem_350bt_v7",
        "modality": "text",
        "train_tokens": 16_267_397_315,
        "has_manifest": True,
        "status": "live",
    },
    "s3_math_finemath3_v7": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/s3_math_finemath3_v7",
        "modality": "text",
        "train_tokens": 13_966_441_538,
        "has_manifest": True,
        "status": "live",
    },
    "3f_code_repo_real": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/3f_code_repo_real",
        "modality": "text",
        "train_tokens": 791_284_754,
        "has_manifest": True,
        "status": "live",
    },
    "3f_code_flagship_repos": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/3f_code_flagship_repos",
        "modality": "text",
        "train_tokens": 290_173_005,
        "has_manifest": True,
        "status": "live",
    },
    "3f_code_flagship_issues": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/3f_code_flagship_issues",
        "modality": "text",
        "train_tokens": 750_000_437,
        "has_manifest": True,
        "status": "live",
    },
    "s3_grad_stem_papers_v8": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/s3_grad_stem_papers_v8",
        "modality": "text",
        "train_tokens": 14_108_976_872,
        "has_manifest": True,
        "status": "live",
    },
    "s3_math_olympiad_formal_v8": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/s3_math_olympiad_formal_v8",
        "modality": "text",
        "train_tokens": 10_006_272_752,
        "has_manifest": True,
        "status": "live",
    },
    "v1_textbook_prose": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/v1_textbook_prose",
        "modality": "text",
        "train_tokens": 2_095_722_218,
        "has_manifest": False,
        "status": "live",
    },
    "s3_zh_stem_edu_v7": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/s3_zh_stem_edu_v7",
        "modality": "text",
        "train_tokens": 1_729_307_054,
        "has_manifest": True,
        "status": "live",
    },
    "s3_wikipedia_en_zh_v5": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/s3_wikipedia_en_zh_v5",
        "modality": "text",
        "train_tokens": 1_355_930_723,
        "has_manifest": True,
        "status": "live",
    },
    "3f_open_r1_traces": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/3f_open_r1_traces",
        "modality": "text",
        "train_tokens": 205_550_107,
        "has_manifest": True,
        "status": "live",
    },
    "v1_math_physics": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/v1_math_physics",
        "modality": "text",
        "train_tokens": 394_126_450,
        "has_manifest": False,
        "status": "live",
    },
    "v1_code_engineering": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/v1_code_engineering",
        "modality": "text",
        "train_tokens": 374_862_453,
        "has_manifest": False,
        "status": "live",
    },
    "s3_zh_modern_prose": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/s3_zh_modern_prose",
        "modality": "text",
        "train_tokens": 289_999_453,
        "has_manifest": True,
        "status": "live",
    },
    "rosetta_multilingual": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/rosetta_multilingual",
        "modality": "text",
        "train_tokens": 160_597_518,
        "has_manifest": True,
        "status": "live",
    },
    "v1_exec_state_trace": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/v1_exec_state_trace",
        "modality": "text",
        "train_tokens": 125_919_931,
        "has_manifest": False,
        "status": "live",
    },
    "v1_formal_lean4": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/v1_formal_lean4",
        "modality": "text",
        "train_tokens": 93_787_403,
        "has_manifest": False,
        "status": "live",
    },
    "s3_spatial_csp_multimodal": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/s3_spatial_csp_multimodal",
        "modality": "text",
        "train_tokens": 68_513_242,
        "has_manifest": True,
        "status": "live",
    },
    "s3_boardgames_tarot_multimodal": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/s3_boardgames_tarot_multimodal",
        "modality": "text",
        "train_tokens": 57_846_534,
        "has_manifest": True,
        "status": "live",
    },
    "v10_ap_agent_refine": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/v10_ap_agent_refine",
        "modality": "text",
        "train_tokens": 64_715_558,
        "has_manifest": True,
        "status": "live",
    },
    "ebook_v3_reasoning": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/ebook_v3_reasoning",
        "modality": "text",
        "train_tokens": 36_025_332,
        "has_manifest": True,
        "status": "live",
    },
    "v10_s3_trial_error_debug": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/v10_s3_trial_error_debug",
        "modality": "text",
        "train_tokens": 10_363_886,
        "has_manifest": True,
        "status": "live",
    },
    "ebook_v4_reasoning": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/ebook_v4_reasoning",
        "modality": "text",
        "train_tokens": 12_223_017,
        "has_manifest": True,
        "status": "live",
    },
    "3f_magazines_canon": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/3f_magazines_canon",
        "modality": "text",
        "train_tokens": 1_358_930,
        "has_manifest": True,
        "status": "live",
    },
    "3f_synthetic_m01_qa": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/3f_synthetic_m01_qa",
        "modality": "text",
        "train_tokens": 275_807,
        "has_manifest": True,
        "status": "live",
    },
    "3f_synthetic_m02_react": {
        "floor": "3f",
        "rel_dir": "3f_reasoning_code_stem/3f_synthetic_m02_react",
        "modality": "text",
        "train_tokens": 1_876_361,
        "has_manifest": True,
        "status": "live",
    },
    # --- 4F Human Taste, Humanities, Poetry & Meditation (zero Cosmopedia AI slop) ---
    "s4_taste_humanities_meditation_v6": {
        "floor": "4f",
        "rel_dir": "4f_taste_meditation/s4_taste_humanities_meditation_v6",
        "modality": "text",
        "train_tokens": 1_212_512_810,
        "has_manifest": True,
        "status": "live",
    },
    "v1_meditation_dialogue": {
        "floor": "4f",
        "rel_dir": "4f_taste_meditation/v1_meditation_dialogue",
        "modality": "text",
        "train_tokens": 166_671_823,
        "has_manifest": False,
        "status": "live",
    },
    "ebook_v3_taste": {
        "floor": "4f",
        "rel_dir": "4f_taste_meditation/ebook_v3_taste",
        "modality": "text",
        "train_tokens": 80_781_372,
        "has_manifest": True,
        "status": "live",
    },
    "ebook_v4_taste": {
        "floor": "4f",
        "rel_dir": "4f_taste_meditation/ebook_v4_taste",
        "modality": "text",
        "train_tokens": 48_824_900,
        "has_manifest": True,
        "status": "live",
    },
    "4f_en_zh_poetry_canon": {
        "floor": "4f",
        "rel_dir": "4f_taste_meditation/4f_en_zh_poetry_canon",
        "modality": "text",
        "train_tokens": 45_733_192,
        "has_manifest": True,
        "status": "live",
    },
    "4f_human_taste_v3": {
        "floor": "4f",
        "rel_dir": "4f_taste_meditation/4f_human_taste_v3",
        "modality": "text",
        "train_tokens": 24_778_918,
        "has_manifest": True,
        "status": "live",
    },
    "v1_world_taste_canon": {
        "floor": "4f",
        "rel_dir": "4f_taste_meditation/v1_world_taste_canon",
        "modality": "text",
        "train_tokens": 28_390_082,
        "has_manifest": False,
        "status": "live",
    },
    "v1_metacog_boundary": {
        "floor": "4f",
        "rel_dir": "4f_taste_meditation/v1_metacog_boundary",
        "modality": "text",
        "train_tokens": 28_427_680,
        "has_manifest": False,
        "status": "live",
    },
    "v1_humor_wit": {
        "floor": "4f",
        "rel_dir": "4f_taste_meditation/v1_humor_wit",
        "modality": "text",
        "train_tokens": 15_214_061,
        "has_manifest": False,
        "status": "live",
    },
    "4f_synthetic_m03_sancho": {
        "floor": "4f",
        "rel_dir": "4f_taste_meditation/4f_synthetic_m03_sancho",
        "modality": "text",
        "train_tokens": 1_294_389,
        "has_manifest": True,
        "status": "live",
    },
    # --- 5F Detoxified Post-Training Warehouse (strictly excluded from pretrain weights) ---
    "s5_posttrain_v2_1": {
        "floor": "5f",
        "rel_dir": "5f_posttrain/s5_posttrain_v2_1",
        "modality": "posttrain",
        "train_tokens": 77_673_177,
        "has_manifest": True,
        "status": "live",
    },
    "s5_posttrain_v3": {
        "floor": "5f",
        "rel_dir": "5f_posttrain/s5_posttrain_v3",
        "modality": "posttrain",
        "train_tokens": 46_357_984,
        "has_manifest": True,
        "status": "live",
    },
}

# Large, clean EN/ZH backbone pools that absorb surplus weight if any small/pending pool is capped or absent.
DATASETS_V3_BACKBONE_POOLS: Tuple[str, ...] = (
    "s2_en_climbmix_v9_nc",
    "s2_en_narrative_350bt_v7",
    "2f_nemotron_cc_hq",
    "s2_en_dclm_v9",
    "s2_zh_narrative_v7",
    "2f_en_modern_books_hq",
    "2f_zh_modern_books_hq",
    "s3_en_stem_350bt_v7",
    "s3_math_finemath3_v7",
)

# Explicit, non-diluted Gen 2 (30B) target floor mix: 1F 0.45% | 2F 51.00% | 3F 38.55% | 4F 10.00%
# Calibrated to live verified 1F unique tokens (39.156M -> 3.50x ceiling = 0.4568% @ 30B) so ZERO pools are capped.
# Core 7 clean EN/ZH 2F backbones (5 web + 2 HQ modern books) = 39.50% combined (vs old 11.4% uniform dilution).
GEN2_V3_30B_FLOOR_TARGETS: Dict[str, float] = {
    "1f": 0.0045,
    "2f": 0.5100,
    "3f": 0.3855,
    "4f": 0.1000,
}

GEN2_V3_30B_WEIGHTS: Dict[str, float] = {
    # 1F Grounded World (total = 0.004500 = 0.45%, max_ep = 3.45x <= 3.50x across 39.156M verified unique tokens)
    "1f_still_spatial": 0.003365,
    "1f_audio_soundscape": 0.000590,
    "1f_general_video": 0.000152,
    "1f_phys_ms_sec": 0.000275,
    "1f_embodied_manip": 0.000070,
    "1f_env_soundscape": 0.000048,
    # 2F Narrative, Social & Clean EN/ZH Backbone (total = 0.5100 = 51.00%; core 7 EN/ZH = 39.50%)
    "s2_en_climbmix_v9_nc": 0.0775,
    "s2_en_narrative_350bt_v7": 0.074450,
    "2f_nemotron_cc_hq": 0.0700,
    "s2_en_dclm_v9": 0.0645,
    "s2_zh_narrative_v7": 0.0535,
    "2f_en_modern_books_hq": 0.0350,
    "2f_zh_modern_books_hq": 0.0200,
    "s2_world_en_commonsense_v6": 0.0220,
    "s2_world_zh_nonfic_v6": 0.0180,
    "s2_en_long_fiction_v6": 0.0120,
    "v10_s2_long_stream_evo": 0.0090,
    "2f_long_dialogue_interviews": 0.0080,
    "2f_zh_classical_history_strategy": 0.0070,
    "2f_en_encyclopedia_textbooks": 0.0065,
    "ebook_v4_narrative": 0.0060,
    "2f_en_zh_rosetta_parallel": 0.0050,
    "v1_narrative": 0.0050,
    "s2_everyday_howto": 0.0050,
    "ebook_v3_narrative": 0.0030,
    "s2_zh_modern_narrative": 0.0025,
    "2f_en_zh_lexicon_rosetta": 0.0020,
    "s2_en_modern_narrative": 0.0015,
    "2f_es_ja_lexicon_rosetta": 0.0008,
    "v1_zh_literary": 0.0007,
    "v1_tom": 0.0004,
    "v1_social_causal": 0.0004,
    "2f_human_strategy_deduction": 0.0002,
    "2f_books_ok_canon": 0.000050,
    # 3F Abstract Reasoning, Real Code, Math & STEM (total = 0.3855 = 38.55%)
    "s3_en_stem_350bt_v7": 0.082292,
    "s3_math_finemath3_v7": 0.0750,
    "3f_code_repo_real": 0.0600,
    "3f_code_flagship_repos": 0.0250,
    "3f_code_flagship_issues": 0.0150,
    "s3_grad_stem_papers_v8": 0.0200,
    "s3_math_olympiad_formal_v8": 0.0150,
    "v1_textbook_prose": 0.0200,
    "s3_zh_stem_edu_v7": 0.0180,
    "s3_wikipedia_en_zh_v5": 0.0150,
    "3f_open_r1_traces": 0.0100,
    "v1_math_physics": 0.0070,
    "v1_code_engineering": 0.0070,
    "s3_zh_modern_prose": 0.0040,
    "rosetta_multilingual": 0.0035,
    "v1_exec_state_trace": 0.0025,
    "v1_formal_lean4": 0.0015,
    "s3_spatial_csp_multimodal": 0.0012,
    "s3_boardgames_tarot_multimodal": 0.0010,
    "v10_ap_agent_refine": 0.0012,
    "ebook_v3_reasoning": 0.0006,
    "v10_s3_trial_error_debug": 0.0003,
    "ebook_v4_reasoning": 0.0002,
    "3f_magazines_canon": 0.000142,
    "3f_synthetic_m01_qa": 0.000008,
    "3f_synthetic_m02_react": 0.000058,
    # 4F Human Taste, Humanities, Poetry & Meditation (total = 0.1000 = 10.0%)
    "s4_taste_humanities_meditation_v6": 0.071966,
    "v1_meditation_dialogue": 0.0110,
    "ebook_v3_taste": 0.0050,
    "ebook_v4_taste": 0.0030,
    "4f_en_zh_poetry_canon": 0.0030,
    "4f_human_taste_v3": 0.0020,
    "v1_world_taste_canon": 0.0015,
    "v1_metacog_boundary": 0.0015,
    "v1_humor_wit": 0.0010,
    "4f_synthetic_m03_sancho": 0.000034,
}


def validate_v3_epoch_budget(
    total_tokens: int = 30_000_000_000,
    max_epochs: float = 3.5,
    pool_tokens: Optional[Dict[str, int]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Verifies and enforces the hard `<= max_epochs` (default `3.5`) epoch cap across all active
    `datasets_v3` pools for a given token budget (`total_tokens`, default `30B` for Gen 2).

    Any pool whose planned epochs exceed `max_epochs` is cleanly scaled down to its exact cap, and
    any surplus (including weight from optional pools absent in `pool_tokens`) is redistributed
    proportionally to uncapped large backbone pools (`DATASETS_V3_BACKBONE_POOLS`, falling back to
    any uncapped pool if needed)."""
    tot_budget = max(1, int(total_tokens))
    cap_ep = float(max_epochs)
    if cap_ep <= 0.0:
        raise ValueError(f"max_epochs must be > 0, got {max_epochs}")

    raw_w = dict(GEN2_V3_30B_WEIGHTS if weights is None else weights)
    tok_map: Dict[str, int] = {}
    eff_w: Dict[str, float] = {}
    missing_surplus = 0.0

    for pname, w in raw_w.items():
        wf = max(0.0, float(w))
        if wf <= 0.0:
            continue
        if pool_tokens is not None:
            t = int(pool_tokens.get(pname, 0))
            if t <= 0:
                missing_surplus += wf
                continue
            tok_map[pname] = t
        else:
            spec = DATASETS_V3_POOLS.get(pname)
            t = int(spec["train_tokens"]) if spec is not None else 0
            if t <= 0:
                missing_surplus += wf
                continue
            tok_map[pname] = t
        eff_w[pname] = wf

    if not eff_w:
        raise ValueError("validate_v3_epoch_budget: no active pools with > 0 tokens")

    # Redistribute any absent-pool weight to present large backbone pools first (zero dilution of small pools!)
    if missing_surplus > 0.0:
        bb_avail = [p for p in DATASETS_V3_BACKBONE_POOLS if p in eff_w]
        targets = bb_avail if bb_avail else list(eff_w.keys())
        t_sum = sum(eff_w[p] for p in targets)
        if t_sum > 1e-12:
            for p in targets:
                eff_w[p] += missing_surplus * (eff_w[p] / t_sum)
        else:
            for p in targets:
                eff_w[p] += missing_surplus / float(len(targets))

    w_sum = sum(eff_w.values())
    eff_w = {p: v / max(1e-12, w_sum) for p, v in eff_w.items()}

    max_w_map = {p: (cap_ep * float(tok_map[p])) / float(tot_budget) for p in eff_w}
    capped_set: set[str] = set()

    if sum(max_w_map.values()) >= 1.0 - 1e-12:
        for _ in range(len(eff_w) + 8):
            surplus = 0.0
            for p in list(eff_w.keys()):
                if eff_w[p] > max_w_map[p] + 1e-12:
                    surplus += eff_w[p] - max_w_map[p]
                    eff_w[p] = max_w_map[p]
                    capped_set.add(p)
            if surplus <= 1e-12:
                break
            bb_free = [
                p
                for p in DATASETS_V3_BACKBONE_POOLS
                if p in eff_w and p not in capped_set and (max_w_map[p] - eff_w[p]) > 1e-12
            ]
            free = bb_free or [
                p for p in eff_w if p not in capped_set and (max_w_map[p] - eff_w[p]) > 1e-12
            ]
            if not free:
                break
            f_sum = sum(eff_w[p] for p in free)
            for p in free:
                share = (eff_w[p] / f_sum) if f_sum > 1e-12 else (1.0 / float(len(free)))
                eff_w[p] += surplus * share
        final_s = sum(eff_w.values())
        if final_s > 1e-12:
            eff_w = {p: v / final_s for p, v in eff_w.items()}
    else:
        tot_t = float(sum(tok_map.values()))
        eff_w = {p: float(tok_map[p]) / max(1.0, tot_t) for p in eff_w}
        capped_set = set(eff_w.keys())

    planned_epochs: Dict[str, float] = {
        p: round((float(tot_budget) * eff_w[p]) / float(tok_map[p]), 4) for p in eff_w
    }
    floor_totals: Dict[str, float] = {"1f": 0.0, "2f": 0.0, "3f": 0.0, "4f": 0.0}
    for p, w in eff_w.items():
        fl = str(DATASETS_V3_POOLS.get(p, {}).get("floor", "2f"))
        if fl in floor_totals:
            floor_totals[fl] += float(w)
    backbone_total = sum(
        eff_w.get(p, 0.0)
        for p in DATASETS_V3_BACKBONE_POOLS
        if DATASETS_V3_POOLS.get(p, {}).get("floor") == "2f"
    )
    max_ep_seen = max(planned_epochs.values()) if planned_epochs else 0.0

    return {
        "total_tokens": tot_budget,
        "max_epochs": cap_ep,
        "all_within_cap": bool(max_ep_seen <= cap_ep + 1e-3),
        "max_planned_epochs": round(float(max_ep_seen), 4),
        "adjusted_weights": {p: round(float(w), 6) for p, w in eff_w.items()},
        "planned_epochs": planned_epochs,
        "capped_pools": sorted(capped_set),
        "floor_totals": {k: round(float(v), 5) for k, v in floor_totals.items()},
        "core_2f_backbone_total": round(float(backbone_total), 5),
        "num_active_pools": len(eff_w),
    }
