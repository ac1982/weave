"""Curriculum choices and deterministic V3 schedules shared by CLI, preflight and loaders."""

from __future__ import annotations

import math
from typing import Tuple


# Phase F-feeding: 8-arm controlled feeding-rhythm ablation modes on `datasets_v3`
V3_FEED_CURRICULUM_MODES: Tuple[str, ...] = (
    "v3_feed_ladder",      # Arm 1: 0F/1F -> 2F -> 3F -> 4F + lifelong 1F revisit
    "v3_feed_uniform",     # Arm 2: static uniform mix (exact same integrated 1F/2F/3F/4F share as Arm 1)
    "v3_feed_text_only",   # Arm 3: 0% 1F pure text (same 2F:3F:4F ratio as Arm 1/2)
    "v3_feed_no0f",        # Arm 4: same schedule as Arm 1 (paired with --skip-stage0-ssl)
    "v3_feed_no_revisit",  # Arm 5: 0F/1F -> 2F -> 3F -> 4F, then 0% 1F after p>=0.15
    "v3_feed_reverse",     # Arm 6: 0F/1F then hard 3F/4F first, backfill 2F later
    "v3_feed_spiral",      # Arm 7: 4-cycle spiral 1F->2F->3F->4F (same integrated share as Arm 1/2)
    "v3_feed_sprint",      # Arm 8: ladder for 80%, final 20% high-quality 3F/4F sprint (70%)
)


V3_CURRICULUM_MODES = ("gen2_v3_30b", "gen2_v3_spiral_sprint", *V3_FEED_CURRICULUM_MODES)


def is_v3_datasets_mode(mode: str) -> bool:
    return str(mode or "").strip() in V3_CURRICULUM_MODES


def v3_feed_stage_weights(mode: str, progress: float) -> Tuple[float, float, float, float]:
    """Deterministic `(w1, w2, w3, w4)` feeding-rhythm schedule for Phase F-feeding 8-arm ablation."""
    p = max(0.0, min(1.0, float(progress)))
    if mode in ("v3_feed_ladder", "v3_feed_no0f"):
        w_start = (0.40, 0.55, 0.05, 0.00)
        w_mid = (0.05, 0.45, 0.40, 0.10)
        w_end = (0.04, 0.36, 0.42, 0.18)
        if p < 0.15:
            c = 0.5 * (1.0 - math.cos(math.pi * (p / 0.15)))
            w = tuple(w_start[i] * (1.0 - c) + w_mid[i] * c for i in range(4))
        elif p < 0.85:
            w = w_mid
        else:
            w = w_end
    elif mode == "v3_feed_uniform":
        # Exact integrated floor shares of Arm 1 (`v3_feed_ladder`): 7.475% / 44.400% / 37.675% / 10.450%
        w = (0.07475, 0.44400, 0.37675, 0.10450)
    elif mode == "v3_feed_text_only":
        # 0% 1F; redistributes 7.475% proportionally across 2F:3F:4F
        w = (0.0, 0.47987, 0.40719, 0.11294)
    elif mode == "v3_feed_no_revisit":
        w_start = (0.40, 0.55, 0.05, 0.00)
        w_mid = (0.00, 0.4737, 0.4211, 0.1052)
        w_end = (0.00, 0.3750, 0.4375, 0.1875)
        if p < 0.15:
            c = 0.5 * (1.0 - math.cos(math.pi * (p / 0.15)))
            w = tuple(w_start[i] * (1.0 - c) + w_mid[i] * c for i in range(4))
        elif p < 0.85:
            w = w_mid
        else:
            w = w_end
    elif mode == "v3_feed_reverse":
        w_start = (0.40, 0.05, 0.45, 0.10)
        w_hard = (0.05, 0.25, 0.55, 0.15)
        w_easy = (0.04, 0.72, 0.18, 0.06)
        if p < 0.15:
            c = 0.5 * (1.0 - math.cos(math.pi * (p / 0.15)))
            w = tuple(w_start[i] * (1.0 - c) + w_hard[i] * c for i in range(4))
        elif p < 0.65:
            w = w_hard
        else:
            w = w_easy
    elif mode == "v3_feed_spiral":
        # 4 short cycles with exact integrated share ~ (7.40%, 44.10%, 38.05%, 10.45%)
        cyc = (p * 4.0) % 1.0
        if p >= 1.0 - 1e-12:
            cyc = 0.999999
        if cyc < 0.15:
            w = (0.22, 0.58, 0.15, 0.05)
        elif cyc < 0.50:
            w = (0.05, 0.60, 0.28, 0.07)
        elif cyc < 0.85:
            w = (0.05, 0.30, 0.55, 0.10)
        else:
            w = (0.04, 0.26, 0.45, 0.25)
    elif mode == "v3_feed_sprint":
        w_start = (0.40, 0.55, 0.05, 0.00)
        w_mid = (0.05, 0.50, 0.35, 0.10)
        w_sprint = (0.04, 0.26, 0.48, 0.22)  # 70% high-quality 3F+4F sprint
        if p < 0.15:
            c = 0.5 * (1.0 - math.cos(math.pi * (p / 0.15)))
            w = tuple(w_start[i] * (1.0 - c) + w_mid[i] * c for i in range(4))
        elif p < 0.80:
            w = w_mid
        else:
            w = w_sprint
    else:
        raise ValueError(f"Unknown v3_feed mode: {mode!r}")
    s = sum(w)
    return (w[0] / s, w[1] / s, w[2] / s, w[3] / s)


def gen2_v3_spiral_sprint_stage_weights(progress: float) -> Tuple[float, float, float, float]:
    """Deterministic `(w1, w2, w3, w4)` schedule for `gen2_v3_spiral_sprint` (Gen 2 1.5B, 30B tokens).

    Synthesizes the verified Phase F-feeding 8-arm ablation (`results/phase_f_feeding_30m_8arm.json`):
      - `[0.00, 0.10)`: Early embodied 1F grounding cosine ramp `(0.12, 0.78, 0.10, 0.00)` ->
        `(0.012, 0.568, 0.34, 0.08)` (0F SSL runs beforehand at Step 0 via existing trainer).
      - `[0.10, 0.80)`: 4-cycle mid-training spiral (cycle length `0.175`) oscillating cleanly through
        `1F pulse -> 2F narrative -> 3F reasoning -> 4F taste` while maintaining lightweight lifelong
        1F revisit (`1.0%–1.5%`, mean `1.075%`) so 1F never suffers Arm 5 forgetting while dedicating
        ~98.9% of mid-training budget to 2F/3F/4F.
      - `[0.80, 1.00]`: Final 20% WSD high-quality 3F+4F sprint `(0.01, 0.29, 0.48, 0.22)`
        (70% 3F+4F sprint + 1% lifelong 1F revisit).

    Exact integrated shares across `[0, 1]`:
      `1F = 1.6125%` (`<= 2.0%`, `483.75M` tokens @ 30B, `12.35x` on 39.156M registered tokens, `2.55x` only if expanded to 190M),
      `2F = 45.8775%`, `3F = 40.2900%`, `4F = 12.2200%`.
    """
    p = max(0.0, min(1.0, float(progress)))
    if p < 0.10:
        w_start = (0.12, 0.78, 0.10, 0.00)
        w_mid_entry = (0.012, 0.568, 0.34, 0.08)
        c = 0.5 * (1.0 - math.cos(math.pi * (p / 0.10)))
        w = tuple(w_start[i] * (1.0 - c) + w_mid_entry[i] * c for i in range(4))
    elif p < 0.80:
        # 4 cycles across [0.10, 0.80), each cycle length 0.175
        cyc = ((p - 0.10) / 0.175) % 1.0
        if cyc < 0.15:
            w = (0.015, 0.655, 0.270, 0.060)  # 1F revisit pulse + 2F grounding
        elif cyc < 0.50:
            w = (0.010, 0.640, 0.280, 0.070)  # 2F narrative focus
        elif cyc < 0.85:
            w = (0.010, 0.320, 0.570, 0.100)  # 3F reasoning focus
        else:
            w = (0.010, 0.280, 0.460, 0.250)  # 4F taste & synthesis
    else:
        w = (0.01, 0.29, 0.48, 0.22)  # Final 20% WSD sprint (70% 3F+4F + 1% lifelong 1F)
    s = sum(w)
    return (w[0] / s, w[1] / s, w[2] / s, w[3] / s)


# R141 Curriculum & Stage-Mix Ablation modes (`steep_v1` is 100% bit-identical to legacy behavior).
CURRICULUM_MODES: Tuple[str, ...] = (
    "steep_v1",
    "wiki_in_2f",
    "balanced_plateau",
    "reasoning_anneal",
    "5b_en_focus",
    *V3_CURRICULUM_MODES,
)
