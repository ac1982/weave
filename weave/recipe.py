r"""`weave/weave_scaling_recipe.py` — **Unified `1M / 5M / 10M / 30M / 184M` Standard Family Scaling Recipe (`WeaveCortex`)**.

Consolidates all empirical scaling laws across BOTH tracks (`BPE` capacity-matched vocabs & `V = 288` Native UTF-8 Byte Stream)
into ONE closed-form parametric recipe generating South-Slope `WeaveCortex` and exact parameter-matched North-Slope
`ModernGPT+YaRN` across `1M -> 5M -> 10M -> 30M -> 184M` (and arbitrary `N`) with **ZERO Charter backdoors**:

  1. **Unconditional Physical Territory & Embedding-Ratio Guardrails (`AGENTS.md §1.1.3`)**:
     - Strictly enforces `(P - W) * d_node >= vocab_size` across ALL 5 scales (`0` crowded-territory overrides!);
     - Supports both `V = 288` native UTF-8 byte stream (`BYTE_SCALE_SPECS`) and capacity-matched bilingual BPE tokenizers:
         * `1m`  (`~1.62M`): `tokenizer_bilingual_v2048`  (`V = 2,048`, `non_l0 = 2,304 >= 2,048`);
         * `5m`  (`~5.60M`): `tokenizer_bilingual_v8192`  (`V = 3,458`, `non_l0 = 4,608 >= 3,458`);
         * `10m` (`~10.3M`): `tokenizer_bilingual_v8192`  (`V = 3,458`, `non_l0 = 7,680 >= 3,458`);
         * `30m` (`~38.4M`): `tokenizer_bilingual_v24576` (`V = 24,576`, `non_l0 = 24,960 >= 24,576`);
         * `184m` (`~184M`): `tokenizer_bilingual_v24576` (`V = 24,576`, `non_l0 = 76,800 >= 24,576`, `k_grown = 24`, `k_active = 8/32`, `d_ff = 264`);
     - Evaluated uniformly via tokenizer-free `UTF-8 BPB` (`total_nll_bits / total_utf8_bytes`) and raw text decoding.
  2. **Universal Living Cortical Invariants (`WeaveCortex`)**:
     - `T* = 3` ticks (`+12%–15%` tail-tick exposure `T_step in {4, 5, 6}`);
     - `use_inter_tick_cort_mem = False` default (`PreTick0`: feeds `cort_mem[t-1]` into `Tick 0` for zero Tick-0 amnesia);
     - Physiological dead-zone Turrigiano homeostasis + whitened neuron-level Hebbian territory growth;
     - `d_pure_field = 0` (`ZERO` `[d, V]` LM Head), `bionic_skim_eps = 0.0`, `metabolic_spike_cost = 0.0`.
  3. **Symmetric North-Slope `ModernGPT+YaRN` Fairness**:
     - Full-rank embeddings & logits (`d_emb_proj = 0`), `< 29%` embedding share at every scale, `3.0x ~ 4.2x` FFN `d_ff`,
       and exact `base_seq_len == train_seq_len` alignment.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple


UNIFIED_SCALE_TARGETS: Dict[str, int] = {
    "1m": 1_620_000,
    "5m": 5_650_000,
    "10m": 10_500_000,
    "30m": 38_800_000,
    "80m": 80_000_000,
    "184m": 184_000_000,
    "350m": 350_000_000,
    "1b": 1_000_000_000,
    "1.5b": 1_500_000_000,
    "5b": 5_000_000_000,
    "6b": 6_000_000_000,
    "10b": 10_000_000_000,
    "100b": 100_000_000_000,
    "1t": 1_000_000_000_000,
}

UNIFIED_SCALE_VOCABS: Dict[str, Tuple[int, str]] = {
    "1m": (2048, "tokenizer_bilingual_v2048"),
    "5m": (3458, "tokenizer_bilingual_v8192"),
    "10m": (3458, "tokenizer_bilingual_v8192"),
    "30m": (24576, "tokenizer_bilingual_v24576"),
    "80m": (24576, "tokenizer_bilingual_v24576"),
    "184m": (24576, "tokenizer_bilingual_v24576"),
    "350m": (24576, "tokenizer_bilingual_v24576"),
    "1b": (24576, "tokenizer_bilingual_v24576"),
    "1.5b": (24576, "tokenizer_bilingual_v24576"),
    "5b": (24576, "tokenizer_bilingual_v24576"),
    "6b": (24576, "tokenizer_bilingual_v24576"),
    "10b": (24576, "tokenizer_bilingual_v24576"),
    "100b": (24576, "tokenizer_bilingual_v24576"),
    "1t": (24576, "tokenizer_bilingual_v24576"),
}

VOCAB_TO_TOKENIZER_DIR: Dict[int, str] = {
    288: "weave_byte_v288",
    2048: "tokenizer_bilingual_v2048",
    3458: "tokenizer_bilingual_v8192",
    12288: "tokenizer_bilingual_v12288",
    24576: "tokenizer_bilingual_v24576",
}

# Iso-param `V = 288` canonical UTF-8 byte-stream d_ff & learning-rate recipes across all 5 South-Slope scales
BYTE_SCALE_SPECS: Dict[str, Dict[str, Any]] = {
    "1m": {
        "target_params_cap": 1_624_319,
        "d_ff": 56,
        "k_active_districts": 6,
        "total_bytes": 130_023_424,      # 1,984 steps * 65,536 B/step
        "milestone_25pct_step": 496,
        "eval_every": 198,
        "log_every": 99,
        "hebbian_grow_every": 110,
        "muon_lr": 0.020,
        "adamw_lr": 0.0018,
        "stage0_ssl_steps": 300,
    },
    "5m": {
        "target_params_cap": 5_598_876,
        "d_ff": 128,
        "k_active_districts": 6,
        "total_bytes": 448_331_776,      # 6,841 steps * 65,536 B/step
        "milestone_25pct_step": 1710,
        "eval_every": 342,
        "log_every": 273,
        "hebbian_grow_every": 380,
        "muon_lr": 0.018,
        "adamw_lr": 0.0015,
        "stage0_ssl_steps": 500,
    },
    "10m": {
        "target_params_cap": 10_277_696,
        "d_ff": 156,
        "k_active_districts": 6,
        "total_bytes": 825_491_456,      # 12,596 steps * 65,536 B/step
        "milestone_25pct_step": 3149,
        "eval_every": 629,
        "log_every": 503,
        "hebbian_grow_every": 600,
        "muon_lr": 0.017,
        "adamw_lr": 0.00135,
        "stage0_ssl_steps": 500,
    },
    "30m": {
        "target_params_cap": 38_399_000,  # Matches R128I_v4 30M BPE chassis strictly (0 parameter inflation!)
        "d_ff": None,                     # Auto-solved to <= 38,399,000 for V=288
        "k_active_districts": 6,
        "total_bytes": 2_265_808_896,     # Full fresh 2.266B byte corpus (~1.0 epoch zero-repeat, 34,573 steps)
        "milestone_25pct_step": 8643,
        "eval_every": 1728,
        "log_every": 864,
        "hebbian_grow_every": 1200,
        "muon_lr": 0.009,                 # Conservative stable LR per R128I_v4 30M law + smooth cosine!
        "adamw_lr": 0.0007,
        "stage0_ssl_steps": 600,
    },
    "184m": {
        "target_params_cap": 184_000_000,
        "d_ff": None,
        "k_active_districts": 8,
        "total_bytes": 14_720_000_000,
        "milestone_25pct_step": 56152,
        "eval_every": 2000,
        "log_every": 500,
        "hebbian_grow_every": 2000,
        "muon_lr": 0.006,
        "adamw_lr": 0.0005,
        "stage0_ssl_steps": 800,
    },
}

UNIFIED_SCALE_CHOICES: Tuple[str, ...] = tuple(UNIFIED_SCALE_TARGETS.keys())
GOLDEN_BT_TO_HUB_RATIO: float = 2.257  # Exact R122/R124 81.25 KB / 36.00 KB = 2.2569:1 golden split
DEFAULT_TOK_PER_PARAM: float = 20.0


def resolve_scale_target_params(scale: str, target_params_override: Optional[int] = None) -> Tuple[str, int]:
    """Resolves canonical scale tag (`1m|5m|10m|30m|184m`) and nominal parameter target."""
    s_norm = str(scale).strip().lower()
    if target_params_override is not None and int(target_params_override) > 0:
        return (s_norm if s_norm in UNIFIED_SCALE_TARGETS else "custom"), int(target_params_override)
    if s_norm not in UNIFIED_SCALE_TARGETS:
        raise ValueError(f"Unknown --scale={scale!r}; choose from {list(UNIFIED_SCALE_CHOICES)}")
    return s_norm, int(UNIFIED_SCALE_TARGETS[s_norm])


def resolve_scale_tokenizer_info(scale: str, vocab_size_override: Optional[int] = None, target_n: Optional[int] = None) -> Tuple[int, str]:
    """Resolves `(vocab_size, tokenizer_subdir)` matched to model capacity so `(P - W) * d_node >= V` ALWAYS holds."""
    if vocab_size_override is not None and int(vocab_size_override) > 0:
        v = int(vocab_size_override)
        tdir = VOCAB_TO_TOKENIZER_DIR.get(v, "tokenizer_bilingual_v24576")
        return v, tdir
    s_norm = str(scale).strip().lower()
    if s_norm in UNIFIED_SCALE_VOCABS:
        return UNIFIED_SCALE_VOCABS[s_norm]
    m = float(target_n or 38_800_000) / 1.0e6
    if m < 2.5:
        return UNIFIED_SCALE_VOCABS["1m"]
    if m < 20.0:
        return UNIFIED_SCALE_VOCABS["10m"]
    return UNIFIED_SCALE_VOCABS["184m"]


def _snap_pow2(val: float, allowed: Tuple[int, ...]) -> int:
    lv = math.log2(max(1e-6, float(val)))
    return int(min(allowed, key=lambda c: abs(lv - math.log2(float(c)))))


def solve_unified_live_memory_organs(target_params: int) -> Dict[str, Any]:
    """Closed-form R122 sublinear living memory power law + `2.26 : 1` (`B_t : Spatial Hub`) solver."""
    m = max(0.5, float(target_params) / 1.0e6)
    core_kb_target = 54.0 * (m ** 0.155)
    bt_kb_target = core_kb_target * (GOLDEN_BT_TO_HUB_RATIO / (1.0 + GOLDEN_BT_TO_HUB_RATIO))

    d_sub = 64  # Universal 64x64 Tensor-Core WY endomorphic block across ALL scales
    if m > 500.0:
        n_endo = max(2, int(round(bt_kb_target / 16.25)))
    else:
        n_endo = max(2, min(16, int(round(bt_kb_target / 16.25))))
    if 8.0 <= m < 25.0 and n_endo < 4:
        n_endo = 4
    d_sym = n_endo * d_sub
    bt_kb = (n_endo * (d_sub * d_sub + d_sub) * 4.0) / 1024.0
    hub_kb_target = bt_kb / GOLDEN_BT_TO_HUB_RATIO

    if m > 500.0:
        mh_grid: Tuple[int, ...] = (16, 32, 64, 128, 256)
        dh_grid: Tuple[int, ...] = (64, 96, 128, 192, 256, 384, 512, 768, 1024)
        max_dh = 1024
    else:
        mh_grid = (16, 32, 64)
        dh_grid = (64, 96, 128, 192, 256)
        max_dh = 128 if m < 100.0 else 256
    cands = []
    for mh in mh_grid:
        for dh in dh_grid:
            if dh > max_dh or (dh % 32 != 0):
                continue
            hkb = (mh * (2 * dh + d_sym) * 2.0) / 1024.0
            pen = abs(hkb - hub_kb_target) + (0.35 if mh != 32 else 0.0)
            cands.append((pen, mh, dh, dh // 32, hkb))
    _, m_hub, d_hub, n_hub_heads, hub_kb = min(cands)
    n_unitary = 0 if n_endo <= 1 else max(1, round(n_endo / 3.0))
    return {
        "n_endo_heads": int(n_endo),
        "d_sub": int(d_sub),
        "n_unitary_heads": int(n_unitary),
        "d_sym": int(d_sym),
        "m_hub": int(m_hub),
        "d_hub": int(d_hub),
        "n_hub_heads": int(n_hub_heads),
        "bt_kb": round(bt_kb, 2),
        "hub_kb": round(hub_kb, 2),
        "bt_to_hub_ratio": round(bt_kb / max(1e-6, hub_kb), 3),
    }


def compute_unified_weave_recipe(
    scale: str = "184m",
    vocab_size: Optional[int] = None,
    max_seq_len: int = 4096,
    max_ticks: int = 3,
    target_params_override: Optional[int] = None,
    use_sensory_stem: bool = True,
    use_inter_tick_cort_mem: bool = False,
    cort_mem_max_decay: float = 0.999,
    use_safe_fp8: bool = False,
    align_dff_multiple: Optional[int] = None,
    d_ff_override: Optional[int] = None,
    n_endo_override: Optional[int] = None,
    m_hub_override: Optional[int] = None,
    d_hub_override: Optional[int] = None,
    k_active_districts_override: Optional[int] = None,
    k_grown_override: Optional[int] = None,
    n_districts_override: Optional[int] = None,
    target_active_frac: Optional[float] = None,
    nodes_per_layer_override: Optional[int] = None,
    col_align_dim_override: Optional[int] = None,
    d_cort_mem_override: Optional[int] = None,
    allometric_ffn_mode: str = "uniform",
    allometric_fast_frac: float = 0.25,
    allometric_fast_dff_ratio: float = 0.50,
    use_macrocolumn_shared_ffn: bool = False,
    use_damped_homeostasis: bool = False,
    use_hub_qk_norm: bool = False,
    use_tick0_cortical_vres: bool = False,
    use_hub_headwise_gate: bool = False,
    use_hub_head_gate: bool = False,
    unchoke_long_memory: bool = False,
    revive_unitary_bt: bool = False,
    unchoke_cort_mem: bool = False,
    endo_decoupled_kv: bool = False,
    use_endo_wakeup_gate: bool = False,
    reset_state_on_eos: bool = True,
    seed: int = 2026,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Generates `(config_kwargs, training_schedule_spec)` for `WeaveCortexConfig` from ONE unified recipe."""
    from weave.cortex import WeaveCortexConfig

    scale_tag, target_n = resolve_scale_target_params(scale, target_params_override)
    eff_vocab, tok_subdir = resolve_scale_tokenizer_info(scale_tag, vocab_size, target_n=target_n)
    byte_sp = BYTE_SCALE_SPECS.get(scale_tag) if int(eff_vocab) == 288 else None
    if byte_sp is not None and target_params_override is None:
        target_n = int(byte_sp["target_params_cap"])
    m = max(0.5, float(target_n) / 1.0e6)

    # 1. Living working memory organs (`B_t : Hub ≈ 2.26 : 1`; R137/R150 5B locks `n_endo=16, m_hub=64`; 80M Embryo locks `n_endo=6, m_hub=64, d_hub=256`)
    mem = solve_unified_live_memory_organs(target_n)
    is_80m_embryo = scale_tag == "80m" and (
        target_params_override is None or 76_000_000 <= int(target_params_override) <= 88_000_000
    )
    is_350m_gen1 = scale_tag == "350m" and (
        target_params_override is None or 320_000_000 <= int(target_params_override) <= 380_000_000
    )
    is_1p5b_gen2 = scale_tag == "1.5b" and (
        target_params_override is None or 1_350_000_000 <= int(target_params_override) <= 1_650_000_000
    )
    is_6b_gen3 = scale_tag == "6b" and (
        target_params_override is None or 5_400_000_000 <= int(target_params_override) <= 6_600_000_000
    )
    if scale_tag == "5b" and (target_params_override is None or 4_800_000_000 <= int(target_params_override) <= 5_200_000_000):
        ke = int(n_endo_override) if n_endo_override is not None else 16
        mh = int(m_hub_override) if m_hub_override is not None else 64
        dh = int(d_hub_override) if d_hub_override is not None else 256
        nh = max(1, dh // 32)
    elif is_80m_embryo:
        ke = int(n_endo_override) if n_endo_override is not None else 6
        mh = int(m_hub_override) if m_hub_override is not None else 64
        dh = int(d_hub_override) if d_hub_override is not None else 256
        nh = max(1, dh // 32)
    elif is_350m_gen1 or is_1p5b_gen2:
        ke = int(n_endo_override) if n_endo_override is not None else 8
        mh = int(m_hub_override) if m_hub_override is not None else 64
        dh = int(d_hub_override) if d_hub_override is not None else 256
        nh = max(1, dh // 32)
    elif is_6b_gen3:
        ke = int(n_endo_override) if n_endo_override is not None else 16
        mh = int(m_hub_override) if m_hub_override is not None else 64
        dh = int(d_hub_override) if d_hub_override is not None else 256
        nh = max(1, dh // 32)
    else:
        ke = int(n_endo_override) if n_endo_override is not None else mem["n_endo_heads"]
        mh = int(m_hub_override) if m_hub_override is not None else mem["m_hub"]
        dh = int(d_hub_override) if d_hub_override is not None else mem["d_hub"]
        nh = max(1, dh // 32) if d_hub_override is not None else mem["n_hub_heads"]
    ku = 0 if ke <= 1 else max(1, round(ke / 3.0))

    # 2. Cortical channel width & column sheet strictly satisfying `(P - W) * d_node >= eff_vocab` AND `d_ff >= 1.5x..3.0x d_node`!
    if m < 2.5:
        d_node = 32
        d_embed, sens_wm = 32, 0.25
        n_layers, nodes_per_layer, rich_hubs = 10, 8, 8       # P = 80 -> non_l0 = 2,304 >= 2,048!
        bg_rank = 16
        n_districts = 16
        base_k_active = n_districts // 4
        sub_rank = 16
    elif m < 8.0:
        d_node = 64
        d_embed, sens_wm = 80, 0.375
        n_layers, nodes_per_layer, rich_hubs = 10, 8, 8       # P = 80 -> non_l0 = 4,608 >= 3,458!
        bg_rank = 32
        n_districts = 16
        base_k_active = n_districts // 4
        sub_rank = 16
    elif m < 20.0:
        d_node = 64
        d_embed, sens_wm = 128, 0.50
        n_layers, nodes_per_layer, rich_hubs = 16, 8, 14      # P = 128 -> non_l0 = 7,680 >= 3,458!
        bg_rank = 32
        n_districts = 16
        base_k_active = n_districts // 4
        sub_rank = 16
    elif is_80m_embryo:
        # Canonical `Weave-80M Embryo` (Track B: d_node=128 flagship backbone minimal Co-Mitosis embryo):
        #   - Power-of-2 Co-Mitosis geometry: P = 256 (L=32 x W=8), D = 32 (P_d = 8), k_active = 8 (25.0% gentle sparsity);
        #   - non_l0 = (256 - 8) * 128 = 31,744 >= 24,576; R155 Allometric P_fast = 64 / P_slow = 192;
        #   - Nominal d_ff = 192 -> allometric (d_ff_fast = 96, d_ff_slow = 224), ALL multiples of 32, 0 param delta!
        d_node = 128
        d_embed, sens_wm = 512, 1.0
        n_layers, nodes_per_layer, rich_hubs = 32, 8, 8
        bg_rank = 128
        n_districts = 32
        base_k_active = 8
        sub_rank = 32
    elif is_350m_gen1:
        # Canonical `Weave-350M Gen 1` (Native Cortex v3 25% active chassis):
        #   - Power-of-2 geometry: P = 1,024 (L=32 x W=32), D = 64 (P_d = 16), k_active = 16 (25.0% Arm E proven stable);
        #   - non_l0 = (1024 - 32) * 128 = 126,976 >= 24,576; R155 Allometric P_fast = 256 / P_slow = 768;
        #   - Nominal d_ff = 384 -> allometric (d_ff_fast = 192, d_ff_slow = 448), ALL multiples of 32 (~350M params).
        d_node = 128
        d_embed, sens_wm = 512, 1.0
        n_layers, nodes_per_layer, rich_hubs = 32, 32, 32
        bg_rank = 128
        n_districts = 64
        base_k_active = 16
        sub_rank = 32
    elif is_1p5b_gen2:
        # Canonical `Weave-1.5B Gen 2` (Native Cortex v3 25% active chassis):
        #   - Geometry: P = 1,280 (L=16 x W=80), D = 64 (P_d = 20), k_active = 16 (25.0% Arm E proven stable);
        #   - non_l0 = (1280 - 80) * 256 = 307,200 >= 24,576; d_ff solved 32-aligned to ~1.5B params.
        d_node = 256
        d_embed, sens_wm = 512, 1.0
        n_layers, nodes_per_layer, rich_hubs = 16, 80, 80
        bg_rank = 256
        n_districts = 64
        base_k_active = 16
        sub_rank = 64
    elif is_6b_gen3:
        # Canonical `Weave-6B Gen 3` (Native Cortex v3 25% active chassis):
        #   - Power-of-2 geometry: P = 4,096 (L=16 x W=256), D = 64 (P_d = 64), k_active = 16 (25.0% Arm E proven stable);
        #   - non_l0 = (4096 - 256) * 256 = 983,040 >= 24,576; d_ff solved 32-aligned to ~6.0B params.
        d_node = 256
        d_embed, sens_wm = 1024, 1.0
        n_layers, nodes_per_layer, rich_hubs = 16, 256, 256
        bg_rank = 256
        n_districts = 64
        base_k_active = 16
        sub_rank = 64
    elif m < 80.0:
        d_node = 64
        d_embed, sens_wm = 160, 0.625
        n_layers, nodes_per_layer, rich_hubs = 16, 26, 26     # P = 416 -> non_l0 = 24,960 >= 24,576!
        bg_rank = 64
        n_districts = 16
        base_k_active = n_districts // 4
        sub_rank = 16
    elif m <= 250.0:
        d_node = 128
        raw_de = int(round((15.2 * (m ** 0.675)) / 32.0)) * 32
        d_embed = 512 if (140.0 <= m <= 240.0) else max(256, min(1024, raw_de))
        sens_wm = 1.0
        n_layers, nodes_per_layer, rich_hubs = 16, 40, 40     # P = 640 -> non_l0 = 76,800 >= 24,576, d_ff = 264 @ k_grown=24!
        bg_rank = 128
        n_districts = 32 if m >= 100.0 else 16
        base_k_active = n_districts // 4
        sub_rank = 32
    elif scale_tag == "5b" and (target_params_override is None or 4_800_000_000 <= int(target_params_override) <= 5_200_000_000):
        # Canonical R150 `Weave-5B` Flagship Chassis:
        #   - Mild Sparsity Sweet Spot (`R147` + `ApexLM` Law): `D = 64, k_active = 8` (`12.5%` active, NEVER `3.1%`!);
        #   - Power-of-2 Tensor-Core Geometry (`R138` + `R140`): `P = 4,096` (`16 x 256`, `P_d = 64`), `d_node = 256`, `sub_rank = 64`.
        d_node = 256
        d_embed, sens_wm = 1024, 1.0
        n_layers, nodes_per_layer, rich_hubs = 16, 256, 256
        bg_rank = 256
        n_districts = 64
        base_k_active = 8
        sub_rank = 64
    else:
        # Dimensionless closed-form scaling laws for `m > 250M` (`1B -> 10B -> 100B -> 1T` and arbitrary N)
        # Power-of-2 Triton alignment (`d_node` & `sub_rank` snapped to powers of 2 so `tl.arange` never fails at 1B+!)
        s_rel = m / 184.0
        d_raw = 128.0 * (s_rel ** 0.30)
        d_node = _snap_pow2(d_raw, (128, 256, 512, 1024, 2048))
        d_embed = max(512, int(round((512.0 * (s_rel ** 0.30)) / 64.0)) * 64)
        sens_wm = 1.0
        n_districts = _snap_pow2(32.0 * (s_rel ** 0.30), (64, 128, 256, 512, 1024))
        r_target = max(0.04, 0.25 * (s_rel ** (-0.40)))
        base_k_active = max(8, min(n_districts, int(round(r_target * float(n_districts)))))
        n_layers = min(_snap_pow2(16.0 * (s_rel ** 0.12), (16, 32, 64)), max(16, n_districts // 4))
        # Preserve `P * d_node^2` capacity when `d_node` snaps to power-of-2 so `d_ff / d_node >= 1.5x` holds at 1B..1T
        p_raw = 640 * (s_rel ** 0.40) * ((d_raw / float(d_node)) ** 2)
        cols_per_d = max(4, int(round(p_raw / float(n_districts))))
        p_tot = n_districts * cols_per_d
        nodes_per_layer = max(8, p_tot // n_layers)
        rich_hubs = nodes_per_layer
        bg_rank = max(128, int(round(float(d_node) / 32.0)) * 32)
        sub_rank = _snap_pow2(float(d_node) / 4.0, (32, 64, 128, 256))

    d_int = bg_rank
    default_r_base = float(base_k_active) / float(max(1, n_districts))
    has_r155_topology_override = (
        n_districts_override is not None
        or nodes_per_layer_override is not None
        or target_active_frac is not None
        or col_align_dim_override is not None
        or str(allometric_ffn_mode).strip().lower() != "uniform"
    )
    if nodes_per_layer_override is not None and int(nodes_per_layer_override) > 0:
        old_w = nodes_per_layer
        nodes_per_layer = int(nodes_per_layer_override)
        rich_hubs = nodes_per_layer if rich_hubs == old_w else min(nodes_per_layer, max(rich_hubs, nodes_per_layer))
    if n_districts_override is not None and int(n_districts_override) > 0:
        n_districts = int(n_districts_override)
        if (n_layers * nodes_per_layer) % n_districts != 0 and nodes_per_layer_override is None:
            min_w = max(4, math.ceil(math.ceil(float(eff_vocab) / float(d_node)) / float(max(1, n_layers - 1))))
            g = math.gcd(n_layers, n_districts)
            step_w = max(1, n_districts // g)
            w_lo = max(min_w, (nodes_per_layer // step_w) * step_w)
            if w_lo < min_w:
                w_lo = ((min_w + step_w - 1) // step_w) * step_w
            w_hi = w_lo + step_w
            cands_w = [cw for cw in (w_lo, w_hi) if cw >= min_w and (n_layers * cw) % n_districts == 0]
            old_w = nodes_per_layer
            nodes_per_layer = min(cands_w, key=lambda cw: (abs(cw - old_w), cw)) if cands_w else w_hi
            if rich_hubs == old_w or rich_hubs > nodes_per_layer:
                rich_hubs = nodes_per_layer
        base_k_active = max(1, min(n_districts, int(round(default_r_base * float(n_districts)))))

    default_k_active = (
        int(byte_sp["k_active_districts"])
        if (byte_sp is not None and n_districts_override is None)
        else base_k_active
    )
    if k_active_districts_override is not None and int(k_active_districts_override) > 0:
        k_active = int(k_active_districts_override)
    elif target_active_frac is not None and float(target_active_frac) > 0.0:
        k_active = max(1, min(n_districts, int(round(float(target_active_frac) * float(n_districts)))))
    else:
        k_active = default_k_active
    assert 1 <= k_active <= n_districts, f"Invalid k_active_districts={k_active} for n_districts={n_districts}"
    eff_col_align_dim = (
        max(16, int(col_align_dim_override)) if (col_align_dim_override is not None and int(col_align_dim_override) > 0) else int(sub_rank)
    )
    default_d_cort_mem = 16 if (is_80m_embryo or is_350m_gen1 or is_1p5b_gen2 or is_6b_gen3) else int(sub_rank)
    eff_d_cort_mem = (
        max(4, int(d_cort_mem_override)) if (d_cort_mem_override is not None and int(d_cort_mem_override) > 0) else default_d_cort_mem
    )

    # Dimensionless relative homeostatic dead-zone scaled by active district sparsity `r = k_active / n_districts`:
    # At r=0.25 (1m..184m BPE), damped == [0.08, 0.55] and undamped == [0.08, 0.60] (bit-identical to legacy!).
    # At r=0.125 (1B 8/64), damped == [0.04, 0.275], eliminating high-sparsity false starvation alarms.
    r_act = float(k_active) / float(max(1, n_districts))
    h_min_r = round(0.32 * r_act, 4)
    h_max_r = min(0.85, round((2.2 if use_damped_homeostasis else 2.4) * r_act, 4))

    # 184M (`m >= 100`) & Byte (`V = 288`) default to `k_grown = 24`; for high-sparsity `r < 0.25` (1B+),
    # scale `k_grown` inversely with `r` (`ceil_8(max(24, round(6.0 / r)))`) for zero cross-district starvation!
    base_k_grown = 24 if (byte_sp is not None or m >= 100.0) else (12 if m >= 20.0 else 8)
    if scale_tag == "5b" and (target_params_override is None or 4_800_000_000 <= int(target_params_override) <= 5_200_000_000):
        default_k_grown = 64
    elif is_80m_embryo:
        default_k_grown = 32
    elif is_350m_gen1 or is_1p5b_gen2 or is_6b_gen3:
        default_k_grown = 128
    elif r_act < 0.25 - 1e-9:
        raw_kg = max(24, int(round(6.0 / max(1e-6, r_act))))
        default_k_grown = max(base_k_grown, ((raw_kg + 7) // 8) * 8)
    else:
        default_k_grown = base_k_grown
    k_grown = int(k_grown_override) if (k_grown_override is not None and int(k_grown_override) >= 1) else default_k_grown

    base_kw: Dict[str, Any] = dict(
        vocab_size=int(eff_vocab),
        max_seq_len=int(max_seq_len),
        d_embed=int(d_embed),
        n_endo_heads=int(ke),
        d_sub=64,
        n_unitary_heads=int(ku),
        d_int=int(d_int),
        m_hub=int(mh),
        d_hub=int(dh),
        n_hub_heads=int(nh),
        n_layers=int(n_layers),
        nodes_per_layer=int(nodes_per_layer),
        n_districts=int(n_districts),
        k_active_districts=int(k_active),
        d_node=int(d_node),
        bg_rank=int(bg_rank),
        max_ticks=int(max_ticks),
        k_grown_neurons=int(k_grown),
        col_align_dim=int(eff_col_align_dim),
        d_cort_mem=int(eff_d_cort_mem),
        dend_rank=int(sub_rank),
        cort_mem_max_decay=float(cort_mem_max_decay),
        init_hub_slot_temp=6.0,
        halt_theta_min=0.22,
        halt_theta_span=0.42,
        reset_state_on_eos=bool(reset_state_on_eos),
        use_damped_homeostasis=bool(use_damped_homeostasis),
        use_macrocolumn_shared_ffn=bool(use_macrocolumn_shared_ffn),
        allometric_ffn_mode=str(allometric_ffn_mode),
        allometric_fast_frac=float(allometric_fast_frac),
        allometric_fast_dff_ratio=float(allometric_fast_dff_ratio),
        homeo_ema_decay=0.95 if use_damped_homeostasis else 0.99,
        homeo_min_rate=h_min_r,
        homeo_max_rate=h_max_r,
        homeo_l0_max_rate=0.85,
        homeo_lr=0.05 if use_damped_homeostasis else 0.08,
        homeo_leak=0.9995,
        homeo_bias_clamp=4.5 if use_damped_homeostasis else 4.0,
        use_inter_tick_cort_mem=bool(use_inter_tick_cort_mem),
        use_sensory_stem=bool(use_sensory_stem),
        sensory_width_mult=float(sens_wm),
        rich_club_hubs=int(rich_hubs),
        use_hub_qk_norm=bool(use_hub_qk_norm),
        use_tick0_cortical_vres=bool(use_tick0_cortical_vres),
        use_hub_headwise_gate=bool(use_hub_headwise_gate or use_hub_head_gate),
        use_hub_head_gate=bool(use_hub_headwise_gate or use_hub_head_gate),
        use_safe_fp8=bool(use_safe_fp8),
        seed=int(seed),
    )

    per_dff = (n_layers * nodes_per_layer) * 3 * d_node
    if d_ff_override is not None:
        best_dff = int(d_ff_override)
    elif byte_sp is not None and byte_sp["d_ff"] is not None and target_params_override is None and not has_r155_topology_override:
        best_dff = int(byte_sp["d_ff"])
    elif (
        is_80m_embryo
        and target_params_override is None
        and byte_sp is None
        and align_dff_multiple is None
        and n_districts_override is None
        and nodes_per_layer_override is None
        and target_active_frac is None
        and col_align_dim_override is None
        and k_grown == default_k_grown
    ):
        # Exact 32-aligned R155 allometric sweet spot: d_ff=192 -> (d_ff_fast=96, d_ff_slow=224), 0 param delta (~78.25M).
        best_dff = 192
    elif (
        is_350m_gen1
        and target_params_override is None
        and byte_sp is None
        and align_dff_multiple is None
        and n_districts_override is None
        and nodes_per_layer_override is None
        and target_active_frac is None
        and col_align_dim_override is None
        and k_grown == default_k_grown
    ):
        # Exact 32-aligned R155 allometric sweet spot: d_ff=384 -> (d_ff_fast=192, d_ff_slow=448), ~350M params.
        best_dff = 384
    elif k_grown != default_k_grown and target_params_override is None and not has_r155_topology_override:
        # R128F iso-param (`<= 0.5%`) guardrail: match exact default-k_grown baseline parameter count
        ref_kw = dict(base_kw)
        ref_kw["k_grown_neurons"] = int(default_k_grown)
        ref_mult = (
            max(1, int(align_dff_multiple))
            if align_dff_multiple is not None
            else (32 if use_safe_fp8 else (8 if m >= 100.0 else 16))
        )
        ref_n0 = WeaveCortexConfig.exact_param_count_for_dff(ref_kw, d_ff=0)
        ref_raw = max(ref_mult, round((target_n - ref_n0) / float(per_dff)))
        ref_lo = max(ref_mult, (ref_raw // ref_mult) * ref_mult)
        ref_dff = min(
            (ref_lo, ref_lo + ref_mult),
            key=lambda df: abs(WeaveCortexConfig.exact_param_count_for_dff(ref_kw, df) - target_n),
        )
        ref_actual_n = WeaveCortexConfig.exact_param_count_for_dff(ref_kw, ref_dff)

        mult_k = max(1, int(align_dff_multiple)) if align_dff_multiple is not None else (32 if use_safe_fp8 else 4)
        n0 = WeaveCortexConfig.exact_param_count_for_dff(base_kw, d_ff=0)
        raw_dff = max(mult_k, round((ref_actual_n - n0) / float(per_dff)))
        cand_lo = max(mult_k, (raw_dff // mult_k) * mult_k)
        cand_hi = cand_lo + mult_k
        best_dff = min(
            (cand_lo, cand_hi),
            key=lambda df: abs(WeaveCortexConfig.exact_param_count_for_dff(base_kw, df) - ref_actual_n),
        )
    else:
        # At 184M (`m >= 100`, `k_grown = 24`), `mult = 8` (16-byte BF16 Tensor-Core aligned) lands cleanly on
        # `d_ff = 264` (`183,890,154` params, `-0.06%` vs `184M`, zero parameter inflation!).
        # At 1B+ (`m > 250`), align `d_ff` to `32` so Safe-FP8 (`K % 32 == 0`) covers `mlp_gu` and `mlp_down` cleanly.
        default_mult = 32 if (use_safe_fp8 or m > 250.0) else (8 if m >= 100.0 else 16)
        mult = max(1, int(align_dff_multiple)) if align_dff_multiple is not None else default_mult
        n0 = WeaveCortexConfig.exact_param_count_for_dff(base_kw, d_ff=0)
        raw_dff = max(mult, round((target_n - n0) / float(per_dff)))
        cand_lo = max(mult, (raw_dff // mult) * mult)
        cand_hi = cand_lo + mult
        if byte_sp is not None and target_params_override is None and not has_r155_topology_override:
            # Respect strict `target_params_cap` ceiling for `30m/184m` V=288 byte track
            cands = [df for df in (cand_lo, cand_hi) if WeaveCortexConfig.exact_param_count_for_dff(base_kw, df) <= target_n]
            best_dff = max(cands) if cands else cand_lo
        elif has_r155_topology_override or align_dff_multiple is not None:
            cand_prev = max(mult, cand_lo - mult)
            best_dff = min(
                (cand_prev, cand_lo, cand_hi),
                key=lambda df: abs(WeaveCortexConfig.exact_param_count_for_dff(base_kw, df) - target_n),
            )
        else:
            best_dff = min(
                (cand_lo, cand_hi),
                key=lambda df: abs(WeaveCortexConfig.exact_param_count_for_dff(base_kw, df) - target_n),
            )
    base_kw["d_ff"] = int(best_dff)
    base_kw["unchoke_long_memory"] = bool(unchoke_long_memory)
    base_kw["revive_unitary_bt"] = bool(revive_unitary_bt or unchoke_long_memory)
    base_kw["unchoke_cort_mem"] = bool(unchoke_cort_mem or unchoke_long_memory)
    base_kw["endo_decoupled_kv"] = bool(endo_decoupled_kv)
    base_kw["use_endo_wakeup_gate"] = bool(use_endo_wakeup_gate)
    actual_n = WeaveCortexConfig.exact_param_count_for_dff(base_kw, best_dff)

    # 3. Training Schedule & Hardware Batch Recipe
    if m > 250.0:
        s_lr = (m / 184.0) ** (-0.15)
        muon_lr = round(0.015 * s_lr, 5)
        adamw_lr = round(1.0e-3 * s_lr, 6)
        micro_bsz, grad_accum = 8, 4
        stage0_steps = 1200
    elif m >= 100.0:
        muon_lr, adamw_lr = 0.015, 1.0e-3
        micro_bsz, grad_accum = 12, 2
        stage0_steps = 1200
    elif m >= 20.0:
        muon_lr, adamw_lr = 0.016, 1.2e-3
        micro_bsz, grad_accum = 24, 1
        stage0_steps = 800
    elif m >= 8.0:
        muon_lr, adamw_lr = 0.017, 1.35e-3
        micro_bsz, grad_accum = 32, 1
        stage0_steps = 600
    elif m >= 3.0:
        muon_lr, adamw_lr = 0.018, 1.5e-3
        micro_bsz, grad_accum = 32, 1
        stage0_steps = 500
    else:
        muon_lr, adamw_lr = 0.020, 1.8e-3
        micro_bsz, grad_accum = 32, 1
        stage0_steps = 400

    non_l0_neurons = (n_layers * nodes_per_layer - nodes_per_layer) * d_node
    assert non_l0_neurons >= int(eff_vocab), f"Territory invariant broken: {non_l0_neurons} < {eff_vocab}"
    sched: Dict[str, Any] = {
        "scale": scale_tag,
        "vocab_size": int(eff_vocab),
        "tokenizer_subdir": tok_subdir,
        "nominal_target_params": int(target_n),
        "actual_weave_params": int(actual_n),
        "d_ff": int(best_dff),
        "dff_to_dnode_ratio": round(float(best_dff) / float(d_node), 3),
        "tok_per_param": DEFAULT_TOK_PER_PARAM,
        "recommended_total_tokens": int(round(DEFAULT_TOK_PER_PARAM * float(actual_n))),
        "territory_non_l0_neurons": int(non_l0_neurons),
        "territory_words_per_neuron": round((float(eff_vocab) * float(k_grown)) / float(max(1, non_l0_neurons)), 2),
        "territory_guardrail_passed": True,
        "max_ticks": int(max_ticks),
        "use_inter_tick_cort_mem": bool(use_inter_tick_cort_mem),
        "deep_tick_prob": 0.12,
        "seq_len": 1024 if byte_sp is not None else 512,
        "micro_bsz": int(micro_bsz),
        "grad_accum": int(grad_accum),
        "muon_lr": float(muon_lr),
        "adamw_lr": float(adamw_lr),
        "stage0_ssl_steps": int(stage0_steps),
    }
    if byte_sp is not None:
        sched.update({
            "target_params_cap": int(byte_sp["target_params_cap"]),
            "total_bytes": int(byte_sp["total_bytes"]),
            "recommended_total_tokens": int(byte_sp["total_bytes"]),
            "milestone_25pct_step": int(byte_sp["milestone_25pct_step"]),
            "eval_every": int(byte_sp["eval_every"]),
            "log_every": int(byte_sp["log_every"]),
            "hebbian_grow_every": int(byte_sp["hebbian_grow_every"]),
            "muon_lr": float(byte_sp["muon_lr"]),
            "adamw_lr": float(byte_sp["adamw_lr"]),
            "stage0_ssl_steps": int(byte_sp["stage0_ssl_steps"]),
        })
    return base_kw, sched


def compute_unified_gpt_yarn_recipe(
    scale: str = "184m",
    vocab_size: Optional[int] = None,
    base_seq_len: int = 512,
    max_seq_len: int = 32768,
    target_params_override: Optional[int] = None,
    use_sensory_stem: bool = True,
    d_ff_override: Optional[int] = None,
    align_multiple: int = 16,
    reset_doc_on_eos: bool = True,
    seed: int = 2026,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Generates exact parameter-matched (`<= 0.55%`) North-Slope `ModernGPTYaRNConfig` kwargs + identical schedule
    for ANY unified scale `1m | 5m | 10m | 30m | 184m` with ZERO low-rank embedding/head sandbags (`d_emb_proj=0`)!"""
    from weave.cortex import WeaveSensoryStem

    weave_kw, sched = compute_unified_weave_recipe(
        scale=scale,
        vocab_size=vocab_size,
        max_seq_len=min(max_seq_len, 4096),
        target_params_override=target_params_override,
        use_sensory_stem=use_sensory_stem,
        seed=seed,
    )
    eff_vocab = int(sched["vocab_size"])
    match_target_n = int(sched["actual_weave_params"])
    d_sens = int(weave_kw["d_embed"])
    sens_wm = float(weave_kw["sensory_width_mult"])
    m = float(match_target_n) / 1.0e6

    if m < 2.5:
        d_model, n_heads, n_layers = 128, 4, 4
        tie_word_embeddings, d_emb_proj = True, 0
    elif m < 8.0:
        d_model, n_heads, n_layers = 192, 6, 6
        tie_word_embeddings, d_emb_proj = True, 0
    elif m < 20.0:
        d_model, n_heads, n_layers = 256, 8, 8
        tie_word_embeddings, d_emb_proj = True, 0
    elif str(sched.get("scale", "")).strip().lower() == "350m":
        d_model, n_heads, n_layers = 1024, 16, 24
        tie_word_embeddings, d_emb_proj = False, 0
    elif m < 80.0:
        d_model, n_heads, n_layers = 448, 7, 10
        tie_word_embeddings, d_emb_proj = True, 0
    elif m <= 250.0:
        d_model, n_heads, n_layers = 896, 14, 16
        tie_word_embeddings, d_emb_proj = False, 0
    elif m <= 1800.0:
        d_model, n_heads, n_layers = 1792, 28, 24
        tie_word_embeddings, d_emb_proj = False, 0
    else:
        d_model, n_heads, n_layers = 3200, 32, 32
        tie_word_embeddings, d_emb_proj = False, 0

    def _exact_gpt_n(df: int) -> int:
        sens = (
            WeaveSensoryStem.exact_param_count(d_embed=d_sens, d_mel=32, width_mult=sens_wm) + d_sens * d_model
            if use_sensory_stem
            else 0
        )
        emb = (eff_vocab * d_model if tie_word_embeddings else 2 * eff_vocab * d_model) + d_model
        per_l = 2 * d_model + 4 * (d_model * d_model) + 3 * (d_model * df)
        return int(sens + emb + n_layers * per_l)

    mult = max(16, int(align_multiple))
    if d_ff_override is not None:
        best_dff = int(d_ff_override)
    else:
        n0 = _exact_gpt_n(0)
        per_dff = n_layers * 3 * d_model
        raw_dff = max(64, round((match_target_n - n0) / float(per_dff)))
        lo = max(64, (raw_dff // mult) * mult)
        hi = lo + mult
        best_dff = min((lo, hi), key=lambda df: abs(_exact_gpt_n(df) - match_target_n))

    gpt_n = _exact_gpt_n(best_dff)
    emb_params = eff_vocab * d_model if tie_word_embeddings else 2 * eff_vocab * d_model
    gpt_kw: Dict[str, Any] = dict(
        vocab_size=int(eff_vocab),
        base_seq_len=int(base_seq_len),
        max_seq_len=int(max_seq_len),
        d_model=int(d_model),
        n_heads=int(n_heads),
        n_layers=int(n_layers),
        d_ff=int(best_dff),
        d_sens=int(d_sens),
        sensory_width_mult=float(sens_wm),
        use_sensory_stem=bool(use_sensory_stem),
        tie_word_embeddings=bool(tie_word_embeddings),
        d_emb_proj=0,
        reset_doc_on_eos=bool(reset_doc_on_eos),
        seed=int(seed),
    )
    sched_gpt = dict(sched)
    sched_gpt["actual_gpt_params"] = int(gpt_n)
    sched_gpt["gpt_d_ff"] = int(best_dff)
    sched_gpt["gpt_dff_to_dmodel_ratio"] = round(float(best_dff) / float(d_model), 3)
    sched_gpt["gpt_embed_share_pct"] = round(float(emb_params) / float(max(1, gpt_n)) * 100.0, 2)
    sched_gpt["param_gap_vs_weave_pct"] = round((gpt_n - match_target_n) / float(max(1, match_target_n)) * 100.0, 4)
    return gpt_kw, sched_gpt


def solve_r155_district_pareto_family(
    scale: str = "30m",
    districts: Tuple[int, ...] = (16, 32, 64, 128),
    target_active_frac: float = 0.125,
    target_params_override: Optional[int] = None,
    subpartition_fixed_P: bool = True,
    fixed_nodes_per_layer: Optional[int] = None,
    scale_col_align_inversely: bool = False,
    include_allometric: bool = True,
    optimal_d_for_allometric: int = 64,
    allometric_fast_frac: float = 0.25,
    allometric_fast_dff_ratio: float = 0.50,
    align_dff_multiple: Optional[int] = None,
    d_ff_override: Optional[int] = None,
    vocab_size: Optional[int] = None,
    max_seq_len: int = 4096,
    max_ticks: int = 3,
    use_damped_homeostasis: bool = True,
    use_hub_qk_norm: bool = False,
    use_hub_headwise_gate: bool = False,
    unchoke_long_memory: bool = False,
    seed: int = 2026,
) -> Dict[str, Dict[str, Any]]:
    """Solves strict Iso-Param (`<= 0.15%` diff) & Iso-Active (`r_act = k_active / D`) `WeaveCortex` configs across
    `districts` (`D in {16, 32, 64, 128}`) plus `Allometric` (`slim_fast_fat_slow`) at `30M` (`~38.40M`, `P=512`)
    or `5B` (`~5.40B`, `P=4608`) or any scale.

    Supports BOTH:
      1. `subpartition_fixed_P=True` (default): holds total columns `P = L * W` constant across all `D`
         (e.g., `P=512 -> P_d = 32, 16, 8, 4` at `30m`; `P=4608 -> P_d = 288, 144, 72, 36` at `5b`) and adjusts
         `d_ff` (or `col_align_dim` when `scale_col_align_inversely=True` & `d_ca >= 16`) so total `N` matches
         within `<= 0.15%`!
      2. `subpartition_fixed_P=False`: scales `(W, P)` proportionally to `D` (`P_d` constant across `D` above the
         territory floor) while adjusting `d_ff` to hold `(d_node, N, r_act)` strictly Iso-Param!
    """
    import torch
    from weave.cortex import WeaveCortex, WeaveCortexConfig, compute_weave_cortex_accounting

    s_norm = str(scale).strip().lower()
    if target_params_override is not None:
        fam_target_n = int(target_params_override)
    elif s_norm == "30m":
        fam_target_n = 38_400_000
    else:
        _, fam_target_n = resolve_scale_target_params(s_norm, None)

    max_d = max(int(d) for d in districts)
    base_kw_0, _ = compute_unified_weave_recipe(
        scale=s_norm,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        max_ticks=max_ticks,
        target_params_override=fam_target_n,
        use_damped_homeostasis=use_damped_homeostasis,
        use_hub_qk_norm=use_hub_qk_norm,
        use_hub_headwise_gate=use_hub_headwise_gate,
        unchoke_long_memory=unchoke_long_memory,
        seed=seed,
    )
    n_layers = int(base_kw_0["n_layers"])
    d_node = int(base_kw_0["d_node"])
    eff_vocab = int(base_kw_0["vocab_size"])
    base_d_ca = int(base_kw_0["col_align_dim"])
    min_d = min(int(d) for d in districts)

    if fixed_nodes_per_layer is not None and int(fixed_nodes_per_layer) > 0:
        w_fixed = int(fixed_nodes_per_layer)
    elif s_norm == "30m" and subpartition_fixed_P and (n_layers * 32) % max_d == 0:
        w_fixed = 32  # Canonical R155 `P = 512` (`P_d = 32, 16, 8, 4`, `W = 32 -> l0_districts = 1, 2, 4, 8`)
    elif subpartition_fixed_P:
        # Minimal clean `W` nearest to base recipe `nodes_per_layer` divisible by ALL `D` in `districts`
        lcm_d = 1
        for dv in districts:
            lcm_d = math.lcm(lcm_d, int(dv))
        step_w = max(1, lcm_d // math.gcd(n_layers, lcm_d))
        min_w = max(4, math.ceil(math.ceil(float(eff_vocab) / float(d_node)) / float(max(1, n_layers - 1))))
        def_w = int(base_kw_0["nodes_per_layer"])
        w_lo = max(min_w, (def_w // step_w) * step_w)
        if w_lo < min_w:
            w_lo = ((min_w + step_w - 1) // step_w) * step_w
        w_hi = w_lo + step_w
        cands_w = [cw for cw in (w_lo, w_hi) if cw >= min_w]
        w_fixed = min(cands_w, key=lambda cw: (abs(cw - def_w), cw))
    else:
        w_fixed = None

    if align_dff_multiple is not None:
        eff_mult = max(1, int(align_dff_multiple))
    else:
        # `mult=2` (even `d_ff`) at `30M` or `mult=8` at `5B` (`m > 250`); falls back to `1` only if needed for <=0.15%
        eff_mult = 8 if float(fam_target_n) >= 250.0e6 else 2

    arms: Dict[str, Dict[str, Any]] = {}
    base_pd_ref = max(4, (n_layers * int(base_kw_0["nodes_per_layer"])) // max(1, int(base_kw_0["n_districts"])))

    for dv in districts:
        dv_i = int(dv)
        if subpartition_fixed_P:
            w_cur = int(w_fixed)
        else:
            min_w = max(4, math.ceil(math.ceil(float(eff_vocab) / float(d_node)) / float(max(1, n_layers - 1))))
            p_goal = dv_i * base_pd_ref
            g = math.gcd(n_layers, dv_i)
            step_w = max(1, dv_i // g)
            raw_w = max(min_w, int(round(float(p_goal) / float(n_layers))))
            w_cur = max(((min_w + step_w - 1) // step_w) * step_w, int(round(float(raw_w) / float(step_w))) * step_w)

        d_ca_cur: Optional[int] = None
        if scale_col_align_inversely:
            scaled_ca = max(16, (base_d_ca * min_d) // dv_i)
            # Snap to power-of-2 >= 16 for Triton `tl.arange(0, D_CA)`
            d_ca_cur = _snap_pow2(float(scaled_ca), (16, 32, 64, 128, 256))

        kw, sched = compute_unified_weave_recipe(
            scale=s_norm,
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            max_ticks=max_ticks,
            target_params_override=fam_target_n,
            n_districts_override=dv_i,
            target_active_frac=float(target_active_frac),
            nodes_per_layer_override=w_cur,
            col_align_dim_override=d_ca_cur,
            align_dff_multiple=eff_mult,
            d_ff_override=d_ff_override,
            use_damped_homeostasis=use_damped_homeostasis,
            use_hub_qk_norm=use_hub_qk_norm,
            use_hub_headwise_gate=use_hub_headwise_gate,
            unchoke_long_memory=unchoke_long_memory,
            seed=seed,
        )
        # Guarantee `<= 0.15%` Iso-Param match by refining `align_dff_multiple=1` if coarse step exceeded `0.145%`
        rel_diff = abs(int(sched["actual_weave_params"]) - fam_target_n) / float(max(1, fam_target_n))
        if d_ff_override is None and align_dff_multiple is None and rel_diff > 0.00145 and eff_mult > 1:
            kw, sched = compute_unified_weave_recipe(
                scale=s_norm,
                vocab_size=vocab_size,
                max_seq_len=max_seq_len,
                max_ticks=max_ticks,
                target_params_override=fam_target_n,
                n_districts_override=dv_i,
                target_active_frac=float(target_active_frac),
                nodes_per_layer_override=w_cur,
                col_align_dim_override=d_ca_cur,
                align_dff_multiple=1,
                use_damped_homeostasis=use_damped_homeostasis,
                use_hub_qk_norm=use_hub_qk_norm,
                use_hub_headwise_gate=use_hub_headwise_gate,
                unchoke_long_memory=unchoke_long_memory,
                seed=seed,
            )
        cfg = WeaveCortexConfig(**kw)
        with torch.device("meta"):
            acct = compute_weave_cortex_accounting(WeaveCortex(cfg))
        arm_key = f"D{dv_i}"
        arms[arm_key] = {
            "arm_key": arm_key,
            "config_kwargs": kw,
            "cfg": cfg,
            "schedule": sched,
            "accounting": acct,
            "param_diff_vs_target_pct": round(
                100.0 * (int(sched["actual_weave_params"]) - fam_target_n) / float(max(1, fam_target_n)), 4
            ),
        }

    if include_allometric:
        opt_d = int(optimal_d_for_allometric)
        ref_arm = arms.get(f"D{opt_d}")
        w_allo = int(ref_arm["cfg"].nodes_per_layer) if ref_arm is not None else int(w_fixed or base_kw_0["nodes_per_layer"])
        d_ca_allo = int(ref_arm["cfg"].col_align_dim) if (ref_arm is not None and scale_col_align_inversely) else None
        # Match exact reference uniform `D=opt_d` parameter count first (`0.00%` MLP param diff whenever `d_ff % 16 == 0`!)
        allo_target_n = int(ref_arm["schedule"]["actual_weave_params"]) if ref_arm is not None else fam_target_n
        kw_a, sched_a = compute_unified_weave_recipe(
            scale=s_norm,
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            max_ticks=max_ticks,
            target_params_override=allo_target_n,
            n_districts_override=opt_d,
            target_active_frac=float(target_active_frac),
            nodes_per_layer_override=w_allo,
            col_align_dim_override=d_ca_allo,
            allometric_ffn_mode="slim_fast_fat_slow",
            allometric_fast_frac=float(allometric_fast_frac),
            allometric_fast_dff_ratio=float(allometric_fast_dff_ratio),
            align_dff_multiple=eff_mult,
            d_ff_override=int(ref_arm["cfg"].d_ff) if ref_arm is not None else d_ff_override,
            use_damped_homeostasis=use_damped_homeostasis,
            use_hub_qk_norm=use_hub_qk_norm,
            use_hub_headwise_gate=use_hub_headwise_gate,
            unchoke_long_memory=unchoke_long_memory,
            seed=seed,
        )
        rel_diff_a = abs(int(sched_a["actual_weave_params"]) - fam_target_n) / float(max(1, fam_target_n))
        if d_ff_override is None and align_dff_multiple is None and rel_diff_a > 0.00145:
            kw_a, sched_a = compute_unified_weave_recipe(
                scale=s_norm,
                vocab_size=vocab_size,
                max_seq_len=max_seq_len,
                max_ticks=max_ticks,
                target_params_override=fam_target_n,
                n_districts_override=opt_d,
                target_active_frac=float(target_active_frac),
                nodes_per_layer_override=w_allo,
                col_align_dim_override=d_ca_allo,
                allometric_ffn_mode="slim_fast_fat_slow",
                allometric_fast_frac=float(allometric_fast_frac),
                allometric_fast_dff_ratio=float(allometric_fast_dff_ratio),
                align_dff_multiple=1,
                use_damped_homeostasis=use_damped_homeostasis,
                use_hub_qk_norm=use_hub_qk_norm,
                use_hub_headwise_gate=use_hub_headwise_gate,
                unchoke_long_memory=unchoke_long_memory,
                seed=seed,
            )
        cfg_a = WeaveCortexConfig(**kw_a)
        with torch.device("meta"):
            acct_a = compute_weave_cortex_accounting(WeaveCortex(cfg_a))
        arm_key_a = f"D{opt_d}_allometric"
        arms[arm_key_a] = {
            "arm_key": arm_key_a,
            "config_kwargs": kw_a,
            "cfg": cfg_a,
            "schedule": sched_a,
            "accounting": acct_a,
            "param_diff_vs_target_pct": round(
                100.0 * (int(sched_a["actual_weave_params"]) - fam_target_n) / float(max(1, fam_target_n)), 4
            ),
        }

    return arms
