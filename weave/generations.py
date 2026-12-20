r"""`weave/generations.py` — **Single Source of Truth for Weave 4-Generation Cortex v3 Presets & <5s Data Preflight**.

Stdlib-only top-level imports (ZERO `torch` / `numpy` imports) so launchers, CPU-only preflight
checks, and unit tests can import and validate generation presets in milliseconds.

Canonical 4-Generation Lineage (ALL locked to `25%` active Cortex v3):
  - `embryo` : `80m`  (`2B` tokens,  `D=32, k=8`,  `P=256`,  `d_node=128`, `seed=2026`)
  - `gen1`   : `350m` (`6B` tokens,  `D=64, k=16`, `P=1024`, `d_node=128`, `seed=2027`)
  - `gen2`   : `1.5b` (`30B` tokens, `D=64, k=16`, `P=1280`, `d_node=256`, `seed=2028`)
  - `gen3`   : `6b`   (`60B` tokens, `D=64, k=16`, `P=4096`, `d_node=256`, `seed=2029`)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import resource
from typing import Any, Dict, Optional, Sequence, Set, Tuple, Union

# Preserve existing generation and launcher imports. These modules remain stdlib-only.
from weave.data.curriculum import is_v3_datasets_mode
from weave.training.preflight import run_fast_data_preflight


# ==============================================================================
# 1. Locked Cortex v3 Native Gene Stack (`docs/SOUTH_FACE_ROADMAP_TODO.md` §I & §IV)
#    Keys match `experiments/train_weave_ddp.py` `argparse.Namespace` dest names.
# ==============================================================================
CORTEX_V3_GENES: Dict[str, Any] = {
    # R152: Headwise Sigmoid Gated Spatial Hub (HubGate)
    "hub_headwise_gate": True,
    # R153: Unchoke long-horizon working memory (B_t + CortMem)
    "unchoke_long_memory": True,
    "revive_unitary_bt": True,
    "unchoke_cort_mem": True,
    # Exp 2: Surprise-Gated Write (`bt_only`)
    "use_surprise_gated_write": True,
    "surprise_write_mode": "bt_only",
    # Phase A-6: Log-graded slow memory + decoupled contextual write key
    "use_long_recall_slow_memory": True,
    "use_bt_contextual_key": True,
    # Phase D-0: Steep write-protect gate on slow unitary B_t heads
    "use_steep_slow_bt_gate": True,
    # R155: Spatio-temporal heterogeneous allometric FFN (`25%` fast/slim + `75%` slow/fat)
    "allometric_ffn_mode": "slim_fast_fat_slow",
    "allometric_fast_frac": 0.25,
    "allometric_fast_dff_ratio": 0.50,
    # R157: Continuous dynamic white-matter structural plasticity
    "dynamic_white_matter": True,
    "wm_plastic_slots": "slots12",
    "wm_plastic_until_frac": 0.90,
    "wm_myelination_lock": False,
    "wm_max_rewire_frac": 0.6667,
    # Arm E: Zero-aux-loss threshold ignition + resonance gate + avalanche lateral + norm reflex
    "use_threshold_ignition": True,
    "use_ti_resonance_gate": True,
    "use_ti_avalanche_lateral": True,
    "use_ti_norm_reflex": True,
    "ti_reflex_mode": "relu",
    "ti_reflex_gain": 0.55,
    # R163-C: Head-selective semantic-key B_t recall + sharp long-horizon chaining heads
    "use_bt_head_selective_recall": True,
    "use_bt_sharp_chain_heads": True,
    # Cortex v3.1 / v3.2: Cortical h_ctrl B_t re-query + two-stage deep write + dynamic ge
    "use_bt_read_ctrl": True,
    "use_bt_two_stage_deep_write": True,
    "use_bt_deep_dyn_ge": True,
    # R164-C: Symmetric dual-fuse compute (`T*=4`, 5% deep ticks `T=6`, 5% wide-width fuse)
    "max_ticks": 4,
    "deep_tick_prob": 0.05,
    "deep_tick_fixed": 6,
    "wide_width_prob": 0.05,
    # Physiological homeostasis, unit-sphere stability & epistemic skimming
    "damped_homeostasis": True,
    "hub_qk_norm": True,
    "epistemic_homeo_skimming": True,
    "logit_reversal_softcap": 30.0,
    "voltage_gain_max": 4.0,
    "vgain_unit_wd": 0.04,
    "norm_w_unit_wd": 0.02,
    # WSD LR schedule + Phase F-feeding locked spiral-sprint curriculum
    "lr_schedule": "wsd",
    "warmup_frac": 0.03,
    "wsd_stable_frac": 0.80,
    "wsd_min_lr_ratio": 0.0,
    "wsd_decay_style": "cosine",
    "curriculum_mode": "gen2_v3_spiral_sprint",
    # Streaming hot/cold carry + postnatal Hebbian critical period
    "streaming_state_carry": True,
    "streaming_hot_slot_frac": 0.5,
    "hebbian_grow_until_frac": 0.30,
}


# ==============================================================================
# 2. Execution Kernel Profiles (Environment Variables)
# ==============================================================================
_HOPPER_DEFAULT_ENV: Dict[str, str] = {
    "WEAVE_DISABLE_R148_RAGGED": "0",
    "WEAVE_R148_MODE": "2",
    "WEAVE_REGIONAL_COMPILE": "regional_static",
    "WEAVE_REGIONAL_COMPILE_MODE": "regional_static",
    "WEAVE_COMPILE_MUON": "1",
}

_PRO6000_R171_EXTRAS: Dict[str, str] = {
    "WEAVE_R168_DEND": "1",
    "WEAVE_R169_POST": "1",
    "WEAVE_R169_STATE": "1",
    "WEAVE_R169_GMM": "1",
    "WEAVE_R170_DW": "1",
    "WEAVE_R170_WIDE": "1",
    "WEAVE_R171_CSR": "1",
}

_PRO6000_R171_DISABLED: Dict[str, str] = {k: "0" for k in _PRO6000_R171_EXTRAS}

_H200_B200_OPT8_EXTRAS: Dict[str, str] = {
    **_PRO6000_R171_DISABLED,
    "WEAVE_TRITON_MUON": "1",
    "WEAVE_R168_DEND": "1",
    "WEAVE_R169_STATE": "1",
    "WEAVE_R171_CSR": "1",
}

KERNEL_PROFILES: Dict[str, Dict[str, str]] = {
    "hopper_default": {**_HOPPER_DEFAULT_ENV, **_PRO6000_R171_DISABLED},
    "pro6000_r171": {**_HOPPER_DEFAULT_ENV, **_PRO6000_R171_EXTRAS},
    "h200_b200_opt8": {**_HOPPER_DEFAULT_ENV, **_H200_B200_OPT8_EXTRAS},
}

KERNEL_PROFILE_CHOICES: Tuple[str, ...] = tuple(KERNEL_PROFILES.keys())


# ==============================================================================
# 3. Canonical 4-Generation Specifications (`25%` Active Cortex v3)
# ==============================================================================
@dataclass(frozen=True)
class GenerationSpec:
    name: str
    scale: str
    total_tokens: int
    seed: int
    seq_len: int
    seq_len_after_switch: int
    seq_len_switch_frac: float
    muon_lr: float
    adamw_lr: float
    target_active_frac: float = 0.25

    def to_trainer_defaults(self) -> Dict[str, Any]:
        """Merges locked `CORTEX_V3_GENES` with generation-specific schedule & scale knobs."""
        out: Dict[str, Any] = dict(CORTEX_V3_GENES)
        out.update(
            {
                "scale": self.scale,
                "total_tokens": int(self.total_tokens),
                "seed": int(self.seed),
                "seq_len": int(self.seq_len),
                "seq_len_after_switch": int(self.seq_len_after_switch),
                "seq_len_switch_frac": float(self.seq_len_switch_frac),
                "muon_lr": float(self.muon_lr),
                "adamw_lr": float(self.adamw_lr),
            }
        )
        return out


GENERATIONS: Dict[str, GenerationSpec] = {
    "embryo": GenerationSpec(
        name="embryo",
        scale="80m",
        total_tokens=2_000_000_000,
        seed=2026,
        seq_len=2048,
        seq_len_after_switch=4096,
        seq_len_switch_frac=0.65,
        muon_lr=0.015,
        adamw_lr=0.001,
        target_active_frac=0.25,
    ),
    "gen1": GenerationSpec(
        name="gen1",
        scale="350m",
        total_tokens=7_000_000_000,
        seed=2027,
        seq_len=2048,
        seq_len_after_switch=4096,
        seq_len_switch_frac=0.65,
        muon_lr=0.0135,
        adamw_lr=0.0009,
        target_active_frac=0.25,
    ),
    "gen2": GenerationSpec(
        name="gen2",
        scale="1.5b",
        total_tokens=30_000_000_000,
        seed=2028,
        seq_len=2048,
        seq_len_after_switch=4096,
        seq_len_switch_frac=0.65,
        muon_lr=0.0110,
        adamw_lr=0.00073,
        target_active_frac=0.25,
    ),
    "gen3": GenerationSpec(
        name="gen3",
        scale="6b",
        total_tokens=60_000_000_000,
        seed=2029,
        seq_len=2048,
        seq_len_after_switch=4096,
        seq_len_switch_frac=0.80,
        muon_lr=0.0090,
        adamw_lr=0.0006,
        target_active_frac=0.25,
    ),
}

GENERATION_CHOICES: Tuple[str, ...] = tuple(GENERATIONS.keys())


# Known CLI flag aliases in `experiments/train_weave_ddp.py` so `apply_generation_defaults()`
# recognizes explicit overrides even when called without an `ArgumentParser` instance.
_CLI_ALIAS_TO_DEST: Dict[str, str] = {
    "--hub-headwise-gate": "hub_headwise_gate",
    "--no-hub-headwise-gate": "hub_headwise_gate",
    "--hub-head-gate": "hub_headwise_gate",
    "--no-hub-head-gate": "hub_headwise_gate",
    "--use-hub-gate": "hub_headwise_gate",
    "--no-use-hub-gate": "hub_headwise_gate",
    "--dynamic-white-matter": "dynamic_white_matter",
    "--no-dynamic-white-matter": "dynamic_white_matter",
    "--use-dynamic-wm": "dynamic_white_matter",
    "--no-use-dynamic-wm": "dynamic_white_matter",
    "--use-threshold-ignition": "use_threshold_ignition",
    "--no-use-threshold-ignition": "use_threshold_ignition",
    "--threshold-ignition": "use_threshold_ignition",
    "--no-threshold-ignition": "use_threshold_ignition",
    "--use-ti-resonance-gate": "use_ti_resonance_gate",
    "--no-use-ti-resonance-gate": "use_ti_resonance_gate",
    "--ti-resonance-gate": "use_ti_resonance_gate",
    "--no-ti-resonance-gate": "use_ti_resonance_gate",
    "--use-ti-avalanche-lateral": "use_ti_avalanche_lateral",
    "--no-use-ti-avalanche-lateral": "use_ti_avalanche_lateral",
    "--ti-avalanche-lateral": "use_ti_avalanche_lateral",
    "--no-ti-avalanche-lateral": "use_ti_avalanche_lateral",
    "--use-ti-norm-reflex": "use_ti_norm_reflex",
    "--no-use-ti-norm-reflex": "use_ti_norm_reflex",
    "--ti-norm-reflex": "use_ti_norm_reflex",
    "--no-ti-norm-reflex": "use_ti_norm_reflex",
    "--use-steep-slow-bt-gate": "use_steep_slow_bt_gate",
    "--no-use-steep-slow-bt-gate": "use_steep_slow_bt_gate",
    "--steep-slow-bt-gate": "use_steep_slow_bt_gate",
    "--no-steep-slow-bt-gate": "use_steep_slow_bt_gate",
    "--use-surprise-gated-write": "use_surprise_gated_write",
    "--no-use-surprise-gated-write": "use_surprise_gated_write",
    "--surprise-gated-write": "use_surprise_gated_write",
    "--no-surprise-gated-write": "use_surprise_gated_write",
    "--tick0-cortical-vres": "tick0_cortical_vres",
    "--no-tick0-cortical-vres": "tick0_cortical_vres",
    "--use-tick0-vres": "tick0_cortical_vres",
    "--no-use-tick0-vres": "tick0_cortical_vres",
}


def _extract_explicit_dests(
    raw_argv: Sequence[str],
    parser: Optional[argparse.ArgumentParser] = None,
) -> Set[str]:
    """Extracts the set of `argparse.Namespace` dest names explicitly provided in `raw_argv`."""
    opt_to_dest: Dict[str, str] = dict(_CLI_ALIAS_TO_DEST)
    if parser is not None:
        for action in getattr(parser, "_actions", []):
            dest = getattr(action, "dest", None)
            if not dest:
                continue
            for opt_str in getattr(action, "option_strings", []):
                opt_to_dest[str(opt_str)] = str(dest)

    explicit: Set[str] = set()
    for tok in raw_argv:
        s = str(tok)
        if not s.startswith("--") or s == "--":
            continue
        flag = s.split("=", 1)[0]
        if flag in opt_to_dest:
            explicit.add(opt_to_dest[flag])
            continue
        # Generic fallback: `--foo-bar` and `--no-foo-bar` -> `foo_bar`
        body = flag[5:] if flag.startswith("--no-") else flag[2:]
        if body:
            explicit.add(body.replace("-", "_"))
    return explicit


def apply_generation_defaults(
    args: argparse.Namespace,
    raw_argv: Sequence[str],
    parser: Optional[argparse.ArgumentParser] = None,
) -> GenerationSpec:
    """Applies locked Cortex v3 + generation defaults onto `args` for every attribute NOT
    explicitly overridden in `raw_argv`. Returns the resolved `GenerationSpec`."""
    gen_name = str(getattr(args, "generation", "") or "").strip().lower()
    if gen_name not in GENERATIONS:
        raise ValueError(
            f"Unknown --generation={gen_name!r}; choose from {list(GENERATION_CHOICES)}"
        )
    spec = GENERATIONS[gen_name]
    explicit_dests = _extract_explicit_dests(raw_argv, parser=parser)
    defaults = spec.to_trainer_defaults()

    for dest, val in defaults.items():
        if dest in explicit_dests:
            continue
        setattr(args, dest, val)
    return spec


def resolve_seq_switch_batch(
    micro_bsz: int,
    grad_accum: int,
    seq_len: int,
    seq_len_after_switch: int,
    seq_len_switch_frac: float,
    micro_bsz_after_switch: int = 0,
    grad_accum_after_switch: int = 0,
) -> Tuple[int, int, bool]:
    """Resolves and validates Phase-2 `(micro_bsz, grad_accum, has_seq_switch)` preserving `toks_per_step`.

    - If `seq_len` switch is inactive (`not (0 < seq_len_switch_frac < 1 and seq_len_after_switch > 0)`),
      returns `(micro_bsz, grad_accum, False)`.
    - If either `micro_bsz_after_switch > 0` or `grad_accum_after_switch > 0`, validates the explicit
      Phase-2 product strictly against Phase-1 `micro_bsz * grad_accum * seq_len`.
    - If both are `<= 0`, auto-solves `(p2_mb, p2_ga)` preferring scaling `micro_bsz` first (to save VRAM
      when `seq_len_after_switch > seq_len`), then adjusting `grad_accum`, raising `ValueError` if no exact
      integer solution exists.
    """
    mb = int(micro_bsz)
    ga = int(grad_accum)
    sl = int(seq_len)
    if mb <= 0 or ga <= 0 or sl <= 0:
        raise ValueError(f"Invalid Phase-1 batch geometry: micro_bsz={mb}, grad_accum={ga}, seq_len={sl}")
    sl2 = int(seq_len_after_switch)
    frac = float(seq_len_switch_frac)
    if not (0.0 < frac < 1.0 and sl2 > 0):
        return (mb, ga, False)

    p1_toks = mb * ga * sl
    mb2_in = int(micro_bsz_after_switch)
    ga2_in = int(grad_accum_after_switch)
    if mb2_in > 0 or ga2_in > 0:
        p2_mb = mb2_in if mb2_in > 0 else mb
        p2_ga = ga2_in if ga2_in > 0 else ga
        p2_toks = p2_mb * p2_ga * sl2
        if p2_toks != p1_toks:
            raise ValueError(
                f"R128M toks_per_step mismatch across seq_len switch: "
                f"phase1={p1_toks} (mb={mb}, ga={ga}, sl={sl}) vs "
                f"phase2={p2_toks} (mb={p2_mb}, ga={p2_ga}, sl={sl2})"
            )
        return (p2_mb, p2_ga, True)

    if p1_toks % sl2 != 0:
        raise ValueError(
            f"R128M cannot auto-solve Phase-2 batch geometry preserving toks_per_step: "
            f"phase1={p1_toks} (mb={mb}, ga={ga}, sl={sl}) is not divisible by seq_len_after_switch={sl2}"
        )
    target_lanes = p1_toks // sl2
    if target_lanes < 1:
        raise ValueError(
            f"R128M cannot auto-solve Phase-2 batch geometry: target_lanes={target_lanes} < 1 "
            f"(mb={mb}, ga={ga}, sl={sl} -> sl2={sl2})"
        )
    if target_lanes % ga == 0:
        return (target_lanes // ga, ga, True)
    if target_lanes % mb == 0:
        return (mb, target_lanes // mb, True)
    best_mb = 1
    for d in range(min(mb, target_lanes), 0, -1):
        if target_lanes % d == 0:
            best_mb = d
            break
    return (best_mb, target_lanes // best_mb, True)


def validate_checkpoint_preflight(
    resume: str,
    warm_start_ckpt: str,
    init_from_ckpt: str,
    ckpt_dir: Union[str, Path],
    scale: str,
    repo_root: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Validates mutual exclusivity and on-disk existence of checkpoint arguments."""
    res_s = str(resume or "").strip()
    warm_s = str(warm_start_ckpt or "").strip()
    init_s = str(init_from_ckpt or "").strip()
    n_modes = int(bool(res_s)) + int(bool(warm_s)) + int(bool(init_s))
    if n_modes > 1:
        raise ValueError("--resume, --warm-start-ckpt, and --init-from-ckpt are mutually exclusive!")
    if n_modes == 0:
        return None
    base_root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    scale_lc = str(scale or "").strip().lower()
    cdir_s = str(ckpt_dir or "").strip()
    cdir = Path(cdir_s) if cdir_s else (base_root / "checkpoints" / f"weave_cortex_{scale_lc}")
    if res_s:
        p = (cdir / "ckpt_latest.pt") if res_s == "auto" else Path(res_s)
        if not p.is_file():
            raise FileNotFoundError(f"Preflight FAIL: --resume checkpoint not found: {p}")
        return p
    if warm_s:
        p = Path(warm_s)
        if not p.is_file():
            raise FileNotFoundError(f"Preflight FAIL: --warm-start-ckpt checkpoint not found: {p}")
        return p
    p = Path(init_s)
    if not p.is_file():
        raise FileNotFoundError(f"Preflight FAIL: --init-from-ckpt checkpoint not found: {p}")
    return p


def ensure_nofile_limit(target: int = 65536) -> Tuple[int, int]:
    """Raises soft `RLIMIT_NOFILE` up to `min(target, hard)` (never lowers an already-higher limit).
    Prevents `Errno 24: Too many open files` on multi-GPU DDP ranks opening `datasets_v3` mmap shards."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        desired = int(target) if hard == resource.RLIM_INFINITY else min(int(target), int(hard))
        if soft < desired:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        return int(soft), int(hard)
    except (OSError, ValueError):
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            return int(soft), int(hard)
        except (OSError, ValueError):
            return (-1, -1)
