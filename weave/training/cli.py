"""Canonical trainer flags and CLI precedence. Importable without PyTorch."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from weave.data.curriculum import CURRICULUM_MODES
from weave.generations import GENERATION_CHOICES, apply_generation_defaults
from weave.recipe import UNIFIED_SCALE_CHOICES

ROOT = Path(__file__).resolve().parents[2]


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified 1M/5M/10M/30M/80M/184M/1B/5B WeaveCortex Native torchrun DDP Trainer (Unified Standard Family)"
    )
    _add_generation_and_data_arguments(ap)
    _add_checkpoint_and_curriculum_arguments(ap)
    _add_sensory_and_cortex_arguments(ap)
    _add_budget_and_optimizer_arguments(ap)
    _add_development_and_plasticity_arguments(ap)
    _add_homeostasis_and_cadence_arguments(ap)
    _add_ignition_arguments(ap)
    _add_binding_and_recall_arguments(ap)
    _add_width_and_memory_arguments(ap)
    _add_runtime_arguments(ap)
    return ap


def _add_generation_and_data_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--generation",
        type=str,
        default="",
        choices=["", *GENERATION_CHOICES],
        help="Optional canonical 25%%-active Cortex v3 generation preset ('embryo'|'gen1'|'gen2'|'gen3'). "
        "Any explicit CLI flag overrides the preset; omitted when empty for 100%% backward compatibility.",
    )
    ap.add_argument(
        "--preflight-only",
        action="store_true",
        default=False,
        help="Fail-fast (<5s) preflight mode: validate CLI args, Git HEAD, WeaveCortexConfig geometry, "
        "and data/Stage-0 SSL integrity on CPU, print 1-screen summary, and exit 0 without NCCL/GPU/compile.",
    )
    ap.add_argument("--scale", type=str, default="184m", choices=list(UNIFIED_SCALE_CHOICES), help="Unified Standard Family scale")
    ap.add_argument("--data-root", type=str, default=str(ROOT / "data_world"))
    ap.add_argument(
        "--pyramid-root",
        type=str,
        default="",
        help="Optional S3 South-Slope Pyramid root (`pyramid_v1_bpe/` or `pyramid_v1_native/` pulled via pull_pyramid_v1.py). Activates full 5-stage curriculum (Stage 0..4 incl. Stage 4 multimodal taste annealing) while keeping legacy --data-root backward compatible when empty.",
    )
    ap.add_argument(
        "--enable-p0-v2-pools",
        action="store_true",
        default=False,
        help="Optional v1.2 P0 addon pools (default False for 100%% 13-pool parity): adds Stage 2 "
        "s2_everyday_howto (24%%), s2_zh_modern_narrative (20%%), s2_en_modern_narrative (16%%) and Stage 3 "
        "s3_zh_modern_prose (20%%), s3_spatial_csp_multimodal (12%%), s3_boardgames_tarot_multimodal (10%%) text shards.",
    )
    ap.add_argument(
        "--include-v3-pools",
        action="store_true",
        default=False,
        help="Optional v3 verified S3 pools (default False for 100%% backward parity): adds Stage 2 "
        "s2_ebook_v3_narrative (15%%, 0 bilingual), Stage 3 s3_rosetta_multilingual (8%%) & "
        "s3_ebook_v3_reasoning (4%%), and Stage 4 s4_ebook_v3_taste (22%%).",
    )
    ap.add_argument(
        "--include-v4-pools",
        action="store_true",
        default=False,
        help="Optional v4 verified S3 ebook pools (default False for 100%% backward parity): adds Stage 2 "
        "s2_ebook_v4_narrative (12%%, 0 bilingual), Stage 3 s3_ebook_v4_reasoning (5%%), and Stage 4 "
        "s4_ebook_v4_taste (15%%).",
    )
    ap.add_argument(
        "--include-v5-pools",
        action="store_true",
        default=False,
        help="Optional v5 opt-in S3 Stage-3 pools (default False for 100%% backward parity): adds Stage 3 "
        "s3_wikipedia_en_zh_v5 (18%%) & s3_code_stem_v5 (16%%).",
    )
    ap.add_argument(
        "--include-v6-pools",
        action="store_true",
        default=False,
        help="Optional v6 opt-in S3 pools (default False for 100%% backward parity): adds Stage 2 "
        "s2_world_zh_nonfic_v6 (22%%), s2_world_en_commonsense_v6 (22%%), s1_docci_embodied_v6 (3%%) "
        "and Stage 3 s3_math_stem_v6 (24%%), s3_code_algo_v6 (22%%).",
    )
    ap.add_argument(
        "--include-v7-pools",
        action="store_true",
        default=False,
        help="Optional v7 opt-in S3 pools (+79.81B, 7 pools): s2_en_narrative_350bt_v7, s2_zh_narrative_v7, "
        "s3_code_multilang_v7, s3_en_stem_350bt_v7, s3_math_finemath3_v7, s3_zh_stem_edu_v7, s4_taste_cosmopedia_v7.",
    )
    ap.add_argument(
        "--include-v8-pools",
        action="store_true",
        default=False,
        help="Optional v8 Wave-1 opt-in S3 pools (+46.16B, 4 pools): s3_code_repo_swe_lcb_v8, "
        "s3_grad_stem_papers_v8, s3_math_olympiad_formal_v8, s3_zh_stem_math_code_v8.",
    )
    ap.add_argument(
        "--include-v9-dclm-pools",
        action="store_true",
        default=False,
        help="Optional v9 commercial-clean DCLM-Baseline EN pool (`s2_en_dclm_v9`, 20B-24B).",
    )
    ap.add_argument("--stage4-start-frac", type=float, default=0.86, help="Progress fraction where Stage 4 taste/meditation smoothly cosine-ramps in (aligns ~11.5%% Stage-4 integral with scale_slices_bpe.json; default 0.86).")
    ap.add_argument("--stage4-ramp-width", type=float, default=0.03, help="Smooth cosine ramp width into Stage 4 peak weight (default 0.03).")
    ap.add_argument("--stage4-peak-weight", type=float, default=0.92, help="Peak Stage 4 taste weight during late cosine annealing (clamped to <= 1 - sensory_revisit_floor so >=4%% lifelong Stage-1 sensory floor always holds).")


def _add_checkpoint_and_curriculum_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--ckpt-dir", type=str, default="", help="Defaults to checkpoints/weave_cortex_<scale>")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument(
        "--warm-start-ckpt",
        type=str,
        default="",
        help="Load ONLY model weights & config from checkpoint (fresh optimizer, step=0, short cosine schedule; mutually exclusive with --resume and --init-from-ckpt).",
    )
    ap.add_argument(
        "--fixed-stage-mix",
        type=str,
        default="",
        help="Optional constant 4-stage mix 'w1,w2,w3,w4' (e.g. '0.08,0.30,0.42,0.20') for short-horizon balanced annealing (enforces w1 >= 0.04).",
    )
    ap.add_argument(
        "--curriculum-mode",
        type=str,
        choices=list(CURRICULUM_MODES),
        default="steep_v1",
        help="Developmental curriculum & stage-mix schedule (default 'steep_v1' for 100%% backward parity; "
        "includes 'gen2_v3_30b' and Phase F-feeding 'v3_feed_*' modes).",
    )
    ap.add_argument(
        "--balanced-s1-mid",
        type=float,
        default=None,
        help="Optional override for Stage-1 plateau weight w_mid[0] under --curriculum-mode balanced_plateau (default None -> 0.05).",
    )
    ap.add_argument(
        "--stage1-max-episodes",
        type=int,
        default=None,
        help="Optional cap on Stage-1 TRAIN episodes (R146 high-epoch stress test; NEVER affects val split; default None -> full).",
    )
    ap.add_argument(
        "--spaced-replay",
        action="store_true",
        default=False,
        help="R141 Arm E: periodic fresh-unseen prior-stage spaced-replay pulses (orthogonal to --curriculum-mode; default OFF).",
    )
    ap.add_argument(
        "--spaced-replay-period",
        type=int,
        default=500,
        help="Step period between spaced-replay pulses when --spaced-replay is enabled (default 500).",
    )
    ap.add_argument(
        "--spaced-replay-len",
        type=int,
        default=40,
        help="Number of consecutive steps per spaced-replay pulse when --spaced-replay is enabled (default 40).",
    )
    ap.add_argument(
        "--sft-pool-dir",
        type=str,
        default="",
        help="Optional local directory containing train_*.npy and val_*.npy BPE uint16 shards for post-training SFT annealing (default disabled).",
    )
    ap.add_argument(
        "--sft-mix-weight",
        type=float,
        default=0.85,
        help="Fraction of training samples drawn from --sft-pool-dir when set (in (0.0, 1.0]; remaining 1-w replays pyramid pools; default 0.85).",
    )
    ap.add_argument("--init-from-ckpt", type=str, default="", help="R136: Initialize model config & weights from a checkpoint (fresh optimizer & step=0)")


def _add_sensory_and_cortex_arguments(ap: argparse.ArgumentParser) -> None:
    # Blocker-2 Fix: ZERO legacy `init_sensory_ssl_r118.pt`! Pretrain fresh Stage-0 SSL from `packed_raw_mmap/`!
    ap.add_argument("--stage0-ssl-dir", type=str, default="", help="Defaults to <data-root>/stage0_sensory_ssl/packed_raw_mmap")
    ap.add_argument("--stage0-ssl-steps", type=int, default=None, help="Defaults to unified scale recipe (400..1200)")
    ap.add_argument("--sensory-ssl-init", type=str, default="", help="Optional pre-trained fresh Stage-0 SSL ckpt (must exist!)")
    ap.add_argument("--skip-stage0-ssl", action="store_true", help="Explicit ablation toggle: skip Stage-0 SSL pretraining (cold sensory stem)")
    ap.add_argument("--disable-sensory-stem", action="store_true", help="Disable multimodal sensory stem (text-only mode)")
    ap.add_argument("--vocab-size", type=int, default=None, help="Defaults to scale-matched vocab (2048 @ 1m, 3458 @ 5m/10m, 24576 @ >=30m)")
    ap.add_argument("--inter-tick-cort-mem", action="store_true", help="Ablation toggle: use R125 inter-tick cort_mem instead of fast PreTick0")
    ap.add_argument("--cort-mem-max-decay", type=float, default=0.999)
    ap.add_argument(
        "--damped-homeostasis",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="R128D v3 physiological damped anti-overshoot district homeostasis (default ON; use --no-damped-homeostasis to disable)",
    )
    ap.add_argument("--k-active-districts", type=int, default=None, help="R128E E2: Override active cortical districts per token (e.g. 6/16 = 37.5%%)")
    ap.add_argument("--n-districts", type=int, default=None, help="R155: Override cortical district count D (e.g. 16, 32, 64, 128).")
    ap.add_argument("--target-active-frac", type=float, default=None, help="R155: Target active district fraction r_act = k_active / D (e.g. 0.125, 0.1875, 0.25).")
    ap.add_argument("--nodes-per-layer", type=int, default=None, help="R155: Override columns per layer W (e.g. 32 -> P=512 at 30m, 288 -> P=4608 at 5b).")
    ap.add_argument("--col-align-dim", type=int, default=None, help="R155: Optional override for district Stiefel summary dim d_ca (>= 16).")
    ap.add_argument("--d-cort-mem", "--d-cort-mem-override", dest="d_cort_mem", type=int, default=None, help="R159c: Optional override for per-column cross-token CortMem dim d_cort_mem (e.g. 8, 16, 32, 64).")
    ap.add_argument("--align-dff-multiple", type=int, default=None, help="R155: Optional d_ff rounding multiple for strict <=0.15%% Iso-Param matching.")
    ap.add_argument(
        "--allometric-ffn-mode",
        type=str,
        default="uniform",
        choices=["uniform", "slim_fast_fat_slow"],
        help="R155: Cortical column FFN allocation ('uniform' default or 'slim_fast_fat_slow' allometric heterogeneous widths).",
    )
    ap.add_argument("--allometric-fast-frac", type=float, default=0.25, help="R155: Fast/sensory column zone fraction (default 0.25, matching R145 P_fast).")
    ap.add_argument("--allometric-fast-dff-ratio", type=float, default=0.50, help="R155: Fast/sensory column d_ff ratio vs nominal d_ff (default 0.50).")
    ap.add_argument("--k-grown-neurons", type=int, default=None, help="R128F F2: Override grown readout territory fan-in K per concept (iso-param adjusted via d_ff)")
    ap.add_argument("--macrocolumn-shared-ffn", action="store_true", help="R128E E1: District-local shared gray-matter FFN basis (exact 0 extra params)")
    ap.add_argument(
        "--hub-qk-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Anti-HUB_SLOT_COLLAPSE guardrail: zero-extra-param Hub write-slot Q/K centering + bounded temp<=16 + per-head read/anchor QK RMSNorm (default ON; pass --no-hub-qk-norm to disable).",
    )
    ap.add_argument("--partial-sensory-drop", type=float, default=0.10)
    ap.add_argument("--live-mem", type=str, default="unified", choices=["unified", "r122_sweet", "balanced_200kb", "flagship_235kb", "expanded_300kb"])
    ap.add_argument("--n-endo", "--n-endo-override", dest="n_endo", type=int, default=None)
    ap.add_argument("--m-hub", "--m-hub-override", dest="m_hub", type=int, default=None)
    ap.add_argument("--d-hub", type=int, default=None)
    ap.add_argument("--d-ff", type=int, default=None)
    ap.add_argument("--max-ticks", type=int, default=3)
    ap.add_argument("--deep-tick-prob", type=float, default=0.15, help="R123/R134 Law 3: fraction of steps running deep tail ticks (default 0.15)")
    ap.add_argument("--deep-tick-fixed", type=int, default=6, help="R134: if >0 (default 6), deep-tick steps run this exact T instead of uniform {4,5,6}")


def _add_budget_and_optimizer_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--target-params", type=int, default=None, help="Optional explicit parameter target override")
    ap.add_argument("--tok-per-param", type=float, default=20.0, help="R121 Law 2: ~20 tok/param living sweet spot")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--micro-bsz", type=int, default=None, help="Defaults to unified scale recipe (12 for 184m, 24 for 30m, 32 for <=10m)")
    ap.add_argument("--grad-accum", type=int, default=None, help="Defaults to unified scale recipe (2 for 184m, 1 for <=30m)")
    ap.add_argument(
        "--seq-len-switch-frac",
        type=float,
        default=1.0,
        help="R128M: progress fraction in (0,1) (e.g. 0.80) at which reading window switches to --seq-len-after-switch with optimizer state intact",
    )
    ap.add_argument("--seq-len-after-switch", type=int, default=0, help="R128M: Phase-2 coherent reading seq_len (e.g. 1024)")
    ap.add_argument("--micro-bsz-after-switch", type=int, default=0, help="R128M: Phase-2 micro_bsz preserving toks_per_step (e.g. 16)")
    ap.add_argument("--grad-accum-after-switch", type=int, default=0, help="R128M: Phase-2 grad_accum preserving toks_per_step (e.g. 1)")
    ap.add_argument("--total-tokens", type=int, default=None, help="Defaults to round(tok_per_param * actual_params)")
    ap.add_argument("--max-steps", type=int, default=None, help="Optional hard step override (e.g. for dry-run / benchmark)")
    ap.add_argument("--warmup-frac", type=float, default=0.02)
    ap.add_argument("--cooldown-frac", type=float, default=0.15)
    ap.add_argument(
        "--lr-schedule",
        type=str,
        default="cosine",
        choices=["cosine", "wsd"],
        help="Smooth 'cosine' (default 1.0->0.05 cosine decay from warmup/resume to 100%%) or 'wsd' (R154 Warmup-Stable-Decay to 0.0).",
    )
    ap.add_argument(
        "--wsd-stable-frac",
        type=float,
        default=0.80,
        help="R154 WSD fraction of total training steps spent in warmup + constant peak LR before decay starts (default 0.80 -> 40B of 50B).",
    )
    ap.add_argument(
        "--wsd-min-lr-ratio",
        type=float,
        default=0.0,
        help="R154 WSD terminal LR ratio at 100%% of training (default 0.0 -> full decay all the way to 0.0).",
    )
    ap.add_argument(
        "--wsd-decay-style",
        type=str,
        default="cosine",
        choices=["cosine", "linear", "1sqrt"],
        help="R154 WSD decay curve over [wsd_stable_frac, 1.0] reaching exact wsd_min_lr_ratio at 100%% (default 'cosine').",
    )
    ap.add_argument(
        "--save-pre-decay-ckpt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="R154: Save permanent pre-decay fork checkpoint (e.g. ckpt_pre_decay_40B.pt) atomically right before the first WSD decay step (auto-enabled when --lr-schedule wsd unless --no-save-pre-decay-ckpt).",
    )
    ap.add_argument(
        "--pre-decay-ckpt-tag",
        type=str,
        default="",
        help="Optional tag override for pre-decay fork checkpoint (default f'pre_decay_{round(total_tokens*wsd_stable_frac/1e9)}B' -> ckpt_pre_decay_40B.pt).",
    )
    ap.add_argument(
        "--pre-decay-ckpt-name",
        type=str,
        default="",
        help="Optional exact filename override for pre-decay fork checkpoint (e.g. 'ckpt_pre_decay_40B.pt').",
    )
    ap.add_argument("--muon-lr", type=float, default=None, help="Defaults to unified scale recipe")
    ap.add_argument("--adamw-lr", type=float, default=None, help="Defaults to unified scale recipe")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument(
        "--norm-w-unit-wd",
        type=float,
        default=0.02,
        help="Gentle decoupled unit-centered weight decay pulling norm_w & mlp_norm_w toward 1.0 (default 0.02; pass 0.0 to disable; zero hard clamp).",
    )
    ap.add_argument(
        "--vgain-unit-wd",
        type=float,
        default=0.02,
        help="Gentle decoupled elastic pullback on grown_voltage_gain toward its initial value 1.60 (default 0.02; pass 0.0 to disable; keeps --voltage-gain-max ceiling intact).",
    )
    ap.add_argument("--grad-clip", type=float, default=1.0)


def _add_development_and_plasticity_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--stage1-end-frac", type=float, default=0.04)
    ap.add_argument("--stage2-end-frac", type=float, default=0.18)
    ap.add_argument("--sensory-revisit-floor", type=float, default=0.04)
    ap.add_argument("--max-epochs-per-pool", type=float, default=3.5, help="Hard per-pool epoch cap for Stage 2/3 (<=0 disables)")
    ap.add_argument("--stage1-max-epochs", type=float, default=None, help="Hard Stage-1 epoch cap (defaults to 9.0 on pyramid_v1, 10.0 on legacy data_world)")
    ap.add_argument(
        "--hebbian-grow-every",
        type=int,
        default=0,
        help="Hebbian growth step cadence; <=0 enables dimensionless auto mode (~10 triggers in critical period: max(250, int(until_frac * planned_steps / 10)))",
    )
    ap.add_argument("--hebbian-grow-until-frac", type=float, default=0.30, help="R128 crit030 postnatal critical period end (default 0.30; locks sensory territories before late-stage reasoning)")
    ap.add_argument(
        "--hebbian-windows",
        type=str,
        default="",
        help="Optional comma-separated plasticity windows 'start1:end1,start2:end2' (e.g. '0.0:0.30,0.70:0.85' for biphasic plasticity)",
    )
    ap.add_argument(
        "--hebbian-window2-every",
        type=int,
        default=0,
        help="Optional step cadence inside secondary plasticity windows (w_idx >= 1); 0 reuses resolved --hebbian-grow-every",
    )
    ap.add_argument(
        "--fact-gated-hebbian",
        action="store_true",
        help="R128K: accumulate Hebbian co-activation ONLY on Fact/Sensory/Knowledge pools (mask Cognitive pools to 0.0)",
    )
    ap.add_argument(
        "--myelination-lock",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Scale-invariant myelination lock (default ON): permanently lock concepts after reaching --myelination-slot-limit and Stage-1/2 concepts at --myelinate-s12-at-frac",
    )
    ap.add_argument(
        "--myelination-slot-limit",
        type=int,
        default=0,
        help="M_lock slot cap: auto-myelinate after migrating M_lock slots (<=0 auto-scales to max(2, k_grown // 3))",
    )
    ap.add_argument("--myelinate-s12-at-frac", type=float, default=0.30, help="R128K: lock all 0-30% sensory/core migrated concepts at this progress")
    ap.add_argument(
        "--hebbian-rank-by-specificity",
        action="store_true",
        help="R128K: rank unmyelinated migration candidates by territory specificity (aff_z_top1 - aff_z_median) instead of raw token frequency",
    )
    # --- R157 Postnatal Dynamic White-Matter Structural Plasticity (`+0` params, `+0` FLOPs, `0` aux loss) ---
    ap.add_argument(
        "--dynamic-white-matter",
        "--use-dynamic-wm",
        dest="dynamic_white_matter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="R157: Enable postnatal activity-dependent white-matter pruning & Rich-Club sprouting (default False).",
    )
    ap.add_argument(
        "--wm-plastic-slots",
        type=str,
        default="slot1",
        choices=["slot1", "slots12"],
        help="R157: Plastic incoming edge slots ('slot1' = e=1 only; 'slots12' = e in {1,2}; e=0 permanently anchored).",
    )
    ap.add_argument(
        "--wm-plastic-until-frac",
        type=float,
        default=0.30,
        help="R157: Postnatal white-matter critical period end fraction (default 0.30; 0.90 for unmyelinated nolock).",
    )
    ap.add_argument(
        "--wm-plastic-every",
        type=int,
        default=0,
        help="R157: White-matter rewiring step cadence (0 = auto ~10 triggers across 0..0.30).",
    )
    ap.add_argument(
        "--wm-myelination-lock",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="R157: Freeze white-matter connectome after --wm-plastic-until-frac & cap rewired edges <= --wm-max-rewire-frac.",
    )
    ap.add_argument("--wm-max-rewire-frac", type=float, default=0.3334)
    ap.add_argument("--wm-dead-util-thresh", type=float, default=0.14)
    ap.add_argument("--wm-per-trigger-frac", type=float, default=0.06)
    ap.add_argument("--wm-birth-share", type=float, default=0.04)


def _add_homeostasis_and_cadence_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--logit-reversal-softcap",
        type=float,
        default=30.0,
        help="Biophysical membrane reversal softcap 30.0 * tanh(v / 30.0) (default 30.0; pass 0.0 to disable).",
    )
    ap.add_argument(
        "--voltage-gain-max",
        type=float,
        default=4.0,
        help="0D scalar grown_voltage_gain ceiling (default 4.0; norm_w stays 100%% free!).",
    )
    ap.add_argument(
        "--epistemic-homeo-skimming",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="R128N: Charter-pure (0.0 aux loss, +0 params, +0 state bytes) intrinsic epistemic certainty + homeostatic skimming (default ON; use --no-epistemic-homeo-skimming to disable)",
    )
    ap.add_argument(
        "--skim-homeo-min-rate",
        type=float,
        default=0.10,
        help="R128N/R129 physiological min early-skim fraction (< 2.5 ticks); default 0.10.",
    )
    ap.add_argument(
        "--skim-homeo-max-rate",
        type=float,
        default=0.25,
        help="R128N/R129 physiological max early-skim fraction (< 2.5 ticks); default 0.25.",
    )
    ap.add_argument(
        "--streaming-state-carry",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="R130/R130c: Carry detached living state (B_t, H_hub, cort_mem, c_state, kinematics) across consecutive windows in hot stream lanes (default True, aligned 1-to-1 with preflight_184m_bpe.py; pass --no-streaming-state-carry for 100%% cold-window ablations).",
    )
    ap.add_argument(
        "--stream-stint-windows",
        type=int,
        default=16,
        help="R130: Consecutive windows per continuous stream stint before refreshing pool diversity (default 16 -> 16,384B).",
    )
    ap.add_argument(
        "--streaming-hot-slot-frac",
        type=float,
        default=0.50,
        help="R130c Bionic Hot/Cold Balanced Stream: fraction of batch slots running persistent continuous carry (default 0.50 -> 50%% hot continuous slots + 50%% clean S=0 cold-start slots, aligned 1-to-1 with preflight_184m_bpe.py; Stage-1/isolated multimodal slots always start cold at S=0).",
    )
    ap.add_argument("--multi-pulse-k", type=int, default=1, help="R131: Pure-blood zero-extra-matrix multi-pulse cortical wave bursts (1=off, 3=t+1,t+2,t+3).")
    ap.add_argument("--multi-pulse-w2", type=float, default=0.25, help="R131 loss weight for post-spike pulse t+2.")
    ap.add_argument("--multi-pulse-w3", type=float, default=0.10, help="R131 loss weight for post-spike pulse t+3.")
    ap.add_argument(
        "--wave-cadence",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="R133 v5: Native Dual-Cadence Cortical Wave Engine (+0 trainable params, 0.0 aux loss, d_ff uncut; default False).",
    )
    ap.add_argument("--wave-k-active-intra", type=int, default=0, help="R133 v7 active cortical districts on parallel intra-saccade ticks (0 = auto k_active_districts).")
    ap.add_argument("--wave-max-ascii-bytes", type=int, default=4, help="R133 v7 max ASCII bytes per cortical wave (default 4).")
    ap.add_argument("--wave-hard-cap-bytes", type=int, default=4, help="R133 v7 hard byte cap per cortical wave (default 4).")
    ap.add_argument(
        "--hierarchical-slow-clock",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="R145: Multi-Timescale Hierarchical Slow-Clock Cortex (+0 trainable params, 0.0 aux loss; default False).",
    )
    ap.add_argument("--slow-clock-mode", type=str, default="surprise", choices=["fixed", "surprise"], help="R145 boundary trigger mode ('fixed' stride vs 'surprise' homeostatic flux).")
    ap.add_argument("--slow-clock-period", type=int, default=4, help="R145 slow-cortex nominal period K_slow (default 4 -> 25%% fire rate).")
    ap.add_argument("--slow-clock-fast-districts", type=int, default=0, help="R145 number of per-token fast districts (0 = auto 25%% of districts).")
    ap.add_argument("--slow-clock-min-span", type=int, default=2, help="R145 minimum tokens between surprise-mode slow-cortex fires (default 2).")
    ap.add_argument("--slow-clock-max-span", type=int, default=7, help="R145 maximum tokens before forced slow-cortex fire (default 7).")
    ap.add_argument("--slow-clock-target-min", type=float, default=0.23, help="R145 lower dead-zone target for slow-cortex fire rate (default 0.23).")
    ap.add_argument("--slow-clock-target-max", type=float, default=0.27, help="R145 upper dead-zone target for slow-cortex fire rate (default 0.27).")
    ap.add_argument(
        "--tick0-cortical-vres",
        "--use-tick0-vres",
        dest="tick0_cortical_vres",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="R152: Zero-shock per-district Tick-0 Cortical Value Residual (+0 decode state bytes, 0.0 aux loss, Step-0 Δloss == 0.0; default False).",
    )
    ap.add_argument(
        "--hub-headwise-gate",
        "--hub-head-gate",
        "--use-hub-gate",
        dest="hub_headwise_gate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="R152: Zero-shock Headwise Sigmoid Gated Spatial Hub 2*sigmoid(Linear(d_embed, H)) (+0 decode state bytes, Step-0 Δloss == 0.0; default False).",
    )


def _add_ignition_arguments(ap: argparse.ArgumentParser) -> None:
    # --- Arm E: Zero-Auxiliary-Loss Threshold Ignition + Lateral White-Matter Excitation + Metabolic Thermostat ---
    ap.add_argument(
        "--use-threshold-ignition",
        "--threshold-ignition",
        dest="use_threshold_ignition",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Arm E: Zero-aux-loss threshold ignition (free-width 1..D district firing + zero-diag lateral excitation + metabolic thermostat; default False).",
    )
    ap.add_argument(
        "--threshold-ignition-target-frac",
        type=float,
        default=0.0,
        help="Arm E: Target per-district firing fraction (<=0 defaults to k_active_districts / n_districts, e.g. 0.25).",
    )
    ap.add_argument(
        "--threshold-ignition-lr",
        type=float,
        default=0.04,
        help="Arm E: Gradient-free metabolic thermostat step size for homeo_theta (default 0.04).",
    )
    ap.add_argument(
        "--ti-p-target-start",
        type=float,
        default=0.0,
        help="Arm E post-mitosis zero-shock sparsity anneal starting p_target (e.g. 0.25 -> 0.125; <=0 disables).",
    )
    ap.add_argument(
        "--ti-p-target-anneal-steps",
        type=int,
        default=0,
        help="Arm E post-mitosis cosine anneal steps from --ti-p-target-start to final p_target (<=0 disables).",
    )
    ap.add_argument(
        "--threshold-ignition-deadzone",
        type=float,
        default=0.01,
        help="Arm E: Gradient-free metabolic thermostat deadzone around target firing fraction (default 0.01).",
    )
    ap.add_argument(
        "--use-ti-thermostat-v2",
        "--ti-thermostat-v2",
        dest="use_ti_thermostat_v2",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Arm E v2: Soft-bound logits 8*tanh(x/8) + homeo_theta clamp(-32,32) + lr=0.08 + same_sign gate + 0.01 floor (default False = legacy Arm E).",
    )
    ap.add_argument(
        "--use-ti-resonance-gate",
        "--ti-resonance-gate",
        dest="use_ti_resonance_gate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Arm E v2: Non-diluting resonant gate tanh(a / tau) + top-k safety cap (ti_max_active_frac) while keeping bounded simplex w_norm for W_lat (default False = legacy L1 w_norm).",
    )
    ap.add_argument(
        "--ti-resonance-tau",
        type=float,
        default=0.30,
        help="Arm E v2: Step-0 amplitude matching temperature tau for tanh(a / tau) when --use-ti-resonance-gate is enabled (default 0.30).",
    )
    ap.add_argument(
        "--ti-max-active-frac",
        type=float,
        default=1.0,
        help="Arm E v2: Maximum fraction of districts allowed to ignite per token when --use-ti-resonance-gate is enabled (default 1.0 = untruncated 100%% natural full-brain ignition).",
    )
    ap.add_argument(
        "--use-ti-axon-wake",
        "--ti-axon-wake",
        dest="use_ti_axon_wake",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Threshold Ignition feedback: Working-memory axon spotlight awakening (zero-mean per-district raw_axon RMS; default False).",
    )
    ap.add_argument(
        "--use-ti-err-ignite",
        "--ti-err-ignite",
        dest="use_ti_err_ignite",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Threshold Ignition feedback: Predictive-residual global recruitment (token-independent EMA-normalized err_energy; default False).",
    )
    ap.add_argument(
        "--use-ti-avalanche-lateral",
        "--ti-avalanche-lateral",
        dest="use_ti_avalanche_lateral",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Phase D-0 Wave-2 A2: Unchoke cross-tick lateral excitation from L1 simplex w_norm (sum=1) to active_gates / sqrt(D) (default False).",
    )
    ap.add_argument(
        "--use-ti-norm-reflex",
        "--ti-norm-reflex",
        dest="use_ti_norm_reflex",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Phase D-0 Wave-3 A3: Dimensionless voltage-aligned LC-NE reflex scaling by per-token cross-district std(u_base) (default False).",
    )
    ap.add_argument(
        "--ti-reflex-gain",
        type=float,
        default=0.0,
        help="Phase D-0 Wave-2/3 A2/A3: Gradient-free physiological LC-NE threshold-lowering reflex gain on relu(err_z) (+0 params; default 0.0 = off).",
    )
    ap.add_argument(
        "--ti-reflex-deadzone",
        type=float,
        default=0.0,
        help="Phase D-1 R161-B: Deadzone on standardized surprise err_z before LC-NE reflex activates (+0 params; default 0.0 = legacy relu(err_z)).",
    )
    ap.add_argument(
        "--ti-reflex-power",
        type=float,
        default=1.0,
        help="Phase D-1 R161-B: Nonlinear exponent on relu(err_z - deadzone) (+0 params; default 1.0 = linear; >1.0 = superlinear p95/p99 burst).",
    )
    ap.add_argument(
        "--ti-reflex-mode",
        type=str,
        default="relu",
        choices=["relu", "signed", "topo_wm", "signed_topo_wm"],
        help="Phase D-2 R162-B: Dynamic-width recruitment mode: 'relu' (default), 'signed' (zero-centered difficulty drive), 'topo_wm' (R157 white-matter topological recruitment), or 'signed_topo_wm' (combined).",
    )


def _add_binding_and_recall_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--s3-symbol-bind-pool-dir",
        type=str,
        default="",
        help="Phase D-0 Wave-3 B3: Optional zero-leakage Stage-3 symbol-binding/verbatim-reference micro-pool directory (`train_*.npy` only; default empty = off).",
    )
    ap.add_argument(
        "--s3-symbol-bind-weight",
        type=float,
        default=0.0,
        help="Phase D-0 Wave-3 B3 / R161-C1: Target Stage-3 sub-weight in (0.0, 0.25] for `--s3-symbol-bind-pool-dir` (0.0%% in 1F/2F infancy, 0 val touch; default 0.0 = off).",
    )
    ap.add_argument(
        "--m04-pool-dir",
        type=str,
        default="",
        help="M04 2k verified relational pairs staging directory (train_*.npy / train_*.npy.zst only, 100%% dialogue-masked; default empty = off).",
    )
    ap.add_argument(
        "--m04-weight",
        type=float,
        default=0.0,
        help="Target Stage-2 sub-weight in (0.0, 0.25] for `--m04-pool-dir`, auto-capped by `--m04-max-epochs` (default 0.0 = off).",
    )
    ap.add_argument(
        "--m04-max-epochs",
        type=float,
        default=1.0,
        help="Strict epoch cap in (0.0, 1.0] for `--m04-pool-dir` across the full training run (default 1.0).",
    )
    ap.add_argument(
        "--use-clean-bt-query",
        "--clean-bt-query",
        dest="use_clean_bt_query",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Phase D-0 Wave-2 B2: Feed clean pre-Hub x_in (uncontaminated by fat Spatial Hub) into anchor_direct_q (default False).",
    )
    ap.add_argument(
        "--use-steep-slow-bt-gate",
        "--steep-slow-bt-gate",
        dest="use_steep_slow_bt_gate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Phase D-0 Wave-2 B2: Steep register write-protect init (alpha=4.0, beta=-3.0) on slow unitary B_t heads (default False).",
    )
    ap.add_argument(
        "--hub-sparse-threshold",
        "--use-hub-sparse-threshold",
        dest="hub_sparse_threshold",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="R159-A: Softmax-free sparse threshold Spatial Hub read/write (`ReLU^2` + clamped norm; default False).",
    )
    ap.add_argument(
        "--hub-sparse-init-theta",
        type=float,
        default=0.0,
        help="R159-A: Initial scalar threshold theta for sparse Spatial Hub read/write (default 0.0).",
    )
    ap.add_argument(
        "--use-surprise-gated-write",
        "--surprise-gated-write",
        dest="use_surprise_gated_write",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Exp 2: Prediction-residual / retrieval-residual Surprise-Gated Write for B_t / Spatial Hub (0.0 aux loss; default False).",
    )
    ap.add_argument(
        "--surprise-write-mode",
        type=str,
        default="both",
        choices=["bt_only", "hub_only", "both"],
        help="Exp 2: Target organs for Surprise-Gated Write ('bt_only', 'hub_only', or 'both'; default 'both').",
    )
    ap.add_argument(
        "--use-r160-local-readout",
        "--r160-local-readout",
        dest="use_r160_local_readout",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="R160 (R142b): Opt-in self-normalized local lateral-inhibition readout (O(K_local), 0.0 aux loss; default False).",
    )
    ap.add_argument(
        "--r160-k-local",
        type=int,
        default=512,
        help="R160: Number of local cortical competitors K << V (default 512).",
    )
    ap.add_argument(
        "--use-long-recall-slow-memory",
        dest="use_long_recall_slow_memory",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Phase A-6 (§5.2.1): Per-head log-graded B_t surprise write floor (0.002..0.01 slow / 0.10..0.15 fast) + extended B_t(2048)/CortMem(4096, max_decay=0.99985) half-life ceiling (+0 params, +0 state bytes; default False).",
    )
    ap.add_argument(
        "--use-bt-contextual-key",
        dest="use_bt_contextual_key",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Phase A-6 (§5.2.2): Decoupled contextual B_t write key k_sub while keeping Value v_sub==s_sub 100%% pure (+0 state bytes; default False).",
    )
    ap.add_argument(
        "--use-bt-head-selective-recall",
        dest="use_bt_head_selective_recall",
        action="store_true",
        default=False,
        help="R163-A/C: 100%% native in-cortex head-selective semantic-key & read-gated B_t recall (default False).",
    )
    ap.add_argument(
        "--use-bt-sharp-chain-heads",
        dest="use_bt_sharp_chain_heads",
        action="store_true",
        default=False,
        help="R163-C: 100%% native in-cortex sharp-key long-horizon chaining head(s) (+0 params, +0 state bytes; default False).",
    )
    ap.add_argument(
        "--use-bt-read-ctrl",
        dest="use_bt_read_ctrl",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cortex v3.1 (Block B1): tick>=1 cortical h_ctrl re-query of B_t (+0 state bytes, 100%% parallel scan; default True).",
    )
    ap.add_argument(
        "--use-bt-two-stage-deep-write",
        dest="use_bt_two_stage_deep_write",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cortex v3.2 (Road B): Tick-0 cortex digests context without B_t read -> deep_ctx drives parallel B_t scan -> Tick>=1 reads B_t (+0 state bytes; default True).",
    )
    ap.add_argument(
        "--use-bt-deep-dyn-ge",
        dest="use_bt_deep_dyn_ge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cortex v3.2 (Road B): Zero-init W_deep_ge(h_ctrl_0) modulation of eligibility retention ge (requires --use-bt-two-stage-deep-write; default True).",
    )
    ap.add_argument(
        "--bt-memory-mode",
        dest="bt_memory_mode",
        type=str,
        choices=("linear", "deltaproduct_nh2"),
        default="linear",
        help="B_t fast-weight memory mode: 'linear' (Cortex v3.2 default) or 'deltaproduct_nh2' (Cortex v3.3 n_h=2 normalized Householder reflections, +0 state bytes).",
    )


def _add_width_and_memory_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--wide-width-prob",
        type=float,
        default=0.0,
        help="R164-C: Probability in [0.0, 0.5] of a DDP-synchronized wide-width training step (temporarily lowers homeo_theta by dtheta ~ Uniform(min, max), pure CE, skips homeo update, restores theta bit-identically; default 0.0).",
    )
    ap.add_argument(
        "--wide-width-dtheta-min",
        type=float,
        default=0.15,
        help="R164-C: Lower bound for wide-width dtheta offset (default 0.15).",
    )
    ap.add_argument(
        "--wide-width-dtheta-max",
        type=float,
        default=0.55,
        help="R164-C: Upper bound for wide-width dtheta offset (default 0.55).",
    )
    ap.add_argument("--max-flops", type=float, default=0.0, help="R145/R152 Iso-FLOPs exact cumulative active FLOPs stopping target (0.0 = disabled).")
    ap.add_argument("--max-flops-ref-json", type=str, default="", help="Optional baseline train.json path to dynamically lock exact realized cum_flops once available.")
    ap.add_argument(
        "--unchoke-long-memory",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="R153 umbrella flag: enables BOTH --revive-unitary-bt (Bug #1) and --unchoke-cort-mem (Bug #2) (+0 params, +0 state bytes; default False).",
    )
    ap.add_argument(
        "--revive-unitary-bt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="R153 Bug #1 fix: wake all :ku B_t heads with multi-timescale HL50=120..550 + true erasure bt in (0, 1.15] (+0 params; default False).",
    )
    ap.add_argument(
        "--unchoke-cort-mem",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="R153 Bug #2 fix: convex CortMem f = 1 - (1 - lam_p)*g_tok + log-uniform HL50 in [4, 512] (+0 params; default False).",
    )
    ap.add_argument(
        "--endo-decoupled-kv",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="R153 Mech #3b: decoupled value projection v_sub != k_sub in Delta-Rule (<0.4%% params, +0 state bytes; default False).",
    )
    ap.add_argument(
        "--endo-wakeup-gate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="R153 zero-shock wakeup gate (Step-0 Δloss == 0.0) when grafting onto legacy dead-head checkpoints (default False).",
    )
    ap.add_argument(
        "--r135-page-flip-warmup-frac",
        type=float,
        default=0.0,
        help="R135 Bionic Page-Flipping Sliding Window: clean S=0 start + prefix overlap warmup fraction (e.g. 0.20 on 4096B -> 819B warmup with loss_mask=0 + 3277B new bytes).",
    )
    ap.add_argument(
        "--r135-stint-windows",
        type=int,
        default=16,
        help="R135 consecutive sliding windows per book cursor before jumping to a fresh document.",
    )
    ap.add_argument("--wake-sleep-steps", type=int, default=8)
    ap.add_argument("--wake-sleep-erosion-tol", type=float, default=0.12)
    ap.add_argument("--grow-live-mem-at-step", type=int, default=-1)
    ap.add_argument("--grow-add-endo", type=int, default=3)
    ap.add_argument("--grow-add-hub-slots", type=int, default=32)


def _add_runtime_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--use-safe-fp8", action="store_true", help="Enable ONLY if Gate-3 200-step poison test passed!")
    ap.add_argument("--skip-fp32-gate", action="store_true")
    ap.add_argument("--ckpt-every-min", type=float, default=20.0)
    ap.add_argument("--ckpt-every", type=int, default=0, help="Optional step-based checkpoint interval")
    ap.add_argument(
        "--milestone-tokens",
        type=int,
        default=0,
        help="Permanent milestone checkpoint interval in cumulative tokens (e.g. 2000000000 for every 2B tokens; 0 = disabled).",
    )
    ap.add_argument(
        "--keep-last-ckpts",
        type=int,
        default=3,
        help="Disk rotation guard: keep only latest K periodic ckpt_step_*.pt files (0 = immediately unlink ckpt_step_*.pt so ONLY ckpt_latest.pt remains on local disk).",
    )
    ap.add_argument("--out-json", type=str, default="", help="Optional summary JSON output path on completion")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument(
        "--fatal-alarm-patience",
        type=int,
        default=2,
        help="Two-Tier Health Circuit Breaker: abort with exit code 42 after K consecutive probes with fatal alarms (default 2; 0 disables).",
    )
    ap.add_argument(
        "--fatal-alarm-warmup-steps",
        type=int,
        default=500,
        help="Minimum step before fatal-alarm circuit breaker strikes begin counting (default 500 to avoid cold-start false triggers).",
    )
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--async-prefetch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Phase 1: 1-slot deterministic background prefetch + pinned-memory H2D for streaming-state-carry (default True).",
    )
    ap.add_argument(
        "--expected-git-head",
        type=str,
        default="",
        help="Optional fail-fast Git HEAD SHA (or prefix, also via WEAVE_EXPECTED_GIT_HEAD) verified via `git rev-parse HEAD` before launch.",
    )


def parse_training_args(argv: Sequence[str]) -> argparse.Namespace:
    """Resolve CLI overrides on top of optional generation defaults."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.generation:
        apply_generation_defaults(args, argv, parser=parser)
    return args
