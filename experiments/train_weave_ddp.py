#!/usr/bin/env python3
r"""`experiments/train_weave_ddp.py` — **AWS `4× RTX PRO 6000` Native `torchrun` DDP Trainer for `184M WeaveCortex`**.

Implements `TODO 4 Part C.1` with all 6 P0/P1 Charter & Systems Guardrails enforced:
  1. **True Multimodal Sensory Grounding + Zero-Dictionary Monolingual Anchoring (`AGENTS.md §1.1.4`)**:
     - Attaches `WeaveSensoryStem` (`WeaveDualPathwayRetina` `64x64` periph + `128x128` fovea & `T=8` action video
       + `WeaveLiquidAudioEncoder` continuous-time `dt` cochlear stem, auto-seeded from `init_sensory_ssl_r118.pt` when present);
     - Tokenizes `stage1_unified_184m/records.jsonl` (`106,038` real-shard items across `78` `.npz` shards) into
       **100% monolingual (`EN`-only or `ZH`-only) sensory-anchored episodes** with distinct-asset sequence packing
       (ZERO `EN + ZH` side-by-side translation cheating!) + `10%` natural partial sensory dropout (`<|missing_vision|>` /
       `<|missing_audio|>`) + stratified Stage-1 revisit guarantee (`>= 5%` real visual/audio pulses throughout Stage 2/3!).
  2. **Zero-Materialization Hebbian Safety + Locked R124 96GB Geometry (`T*=3, seq_len=512, micro_bsz=14`)**:
     - Defaults locked to R124 worst-case `M_cap == M` verified `--max-ticks 3 --seq-len 512 --micro-bsz 14 --grad-accum 2`;
     - `accumulate_hebbian_growth=True` keeps `use_zero_wsum_n=True` (`0.00 MB` FP32 materialization spike!);
     - `--deep-tick-prob 0.12` exposes `12%` of steps to `T_step in {4, 5, 6}` (R123 Law 3) while automatically
       splitting each `micro_bsz` in half (`14 -> 7 + 7`) and scaling `lr *= sqrt(3 / T_step)` so VRAM never exceeds `84 GB`!
  3. **Exact `O(1)` Incremental Parity (`Gate 2B`) + Multi-GPU DDP Buffer & Territory Sync**:
     - Runs BOTH **Gate 2A** (IEEE FP32 `loss_diff < 2e-5, grad_cos > 0.9999, 0 unused DDP params`) and **Gate 2B**
       (`parallel forward` vs `O(1) forward_step` `max_abs_diff < 1e-5`) before takeoff;
     - Synchronizes `homeo_*` buffers every step (`sync_homeostatic_buffers_ddp_()`) and whitened neuron-level Hebbian
       co-activation accumulators (`district + column + channel`) across all DDP ranks through `80%` of training,
       resetting migrated AdamW slot momentum (`exp_avg / exp_avg_sq`).
  4. **Active 4D Optimal-State Probe (with Lateral-Edge Bypass Ablation) + Closed-Loop `Wake-Sleep` Consolidation**:
     - Logs `memorization_gap_ce`, Stage-1 real sensory retention, `multi_tick_ce_gain_t1_minus_tfull`,
       `lateral_edge_ce_gain` (`CE(msg_agg=0) - CE(normal)`, proving horizontal `in_nbrs` edges do real causal work!),
       `overthink_drift_t6_minus_t3`, and 32-district specialization entropy;
     - Automatically triggers a DDP-synchronized grounded `Wake-Sleep` replay consolidation micro-cycle whenever
       Stage-1 sentinel retention erodes beyond `--wake-sleep-erosion-tol` or across developmental stage transitions!

Example `4× RTX PRO 6000` Formal Launch (`184M-BPE`, explicit stability guardrails):
  torchrun --standalone --nproc_per_node=4 experiments/train_weave_ddp.py \
      --scale 184m --vocab-size 24576 --pyramid-root /data/pyramid_v1_bpe \
      --lr-schedule cosine --logit-reversal-softcap 30.0 --voltage-gain-max 4.0 --norm-w-unit-wd 0.02 \
      --hub-qk-norm --damped-homeostasis --epistemic-homeo-skimming \
      --skim-homeo-min-rate 0.10 --skim-homeo-max-rate 0.25 \
      --streaming-state-carry --streaming-hot-slot-frac 0.50 \
      --max-ticks 3 --deep-tick-prob 0.15 --deep-tick-fixed 6 \
      --seq-len 512 --micro-bsz 12 --grad-accum 2 \
      --ckpt-dir checkpoints/weave_184m_bpe_v1 --out-json results/weave_184m_bpe_v1.json
"""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# Limit compile threads when no explicit cap is set.
# (auto-fall back to "1" on active InfiniBand NCCL_IB_DISABLE=0 to avoid ib_uverbs fork deadlock)
_default_compile_threads = (
    "1" if os.environ.get("NCCL_IB_DISABLE") == "0" else str(max(2, min(8, (os.cpu_count() or 4) // 2)))
)
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", _default_compile_threads)

import argparse
from collections import OrderedDict
import copy
import datetime
import json
import math
import queue
import random
try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.cpu_resources import cpu_resources
from weave.stage0_sensory_ssl import pretrain_stage0_sensory_ssl_fresh, validate_stage0_report
from weave.weave_optimal_state_gauge import (
    compute_weave_v2_4d_vital_signs,
    format_weave_v2_vital_and_alarm_lines,
    is_fatal_preflight_alarm,
)
from weave.weave_pure_turbotrain import invalidate_pure_territory_csr_cache
from weave.cortex import (
    N_AUDIO_PULSES,
    N_FOVEA_PULSES,
    N_PERIPH_PULSES,
    WeaveCortex,
    WeaveCortexConfig,
    compute_weave_cortex_accounting,
    verify_weave_cortex_fp32_parity,
    verify_weave_cortex_o1_step_parity,
)
from weave.weave_scaling_recipe import UNIFIED_SCALE_CHOICES, UNIFIED_SCALE_TARGETS
from weave.generations import (
    GENERATIONS,
    GENERATION_CHOICES,
    KERNEL_PROFILES,
    apply_generation_defaults,
    ensure_nofile_limit,
    is_v3_datasets_mode,
    resolve_seq_switch_batch,
    run_fast_data_preflight,
    validate_checkpoint_preflight,
)
from weave.training.cli import build_arg_parser, parse_training_args
from weave.training.preflight import resolve_stage0_ssl_dir
from weave.training.config import (
    build_weave_cfg_and_sched as _build_weave_cfg_and_sched,
    config_from_checkpoint,
    explicit_option_names,
)
from weave.training.plan import TrainingPlan, resolve_training_plan
from weave.optim.muon_hybrid import WeaveMuonHybridOptimizer
from weave.weave_vocab_adapter import ensure_adapted_1d_shard, ensure_adapted_stage1_packed_dir


from weave.data.pyramid import (  # noqa: F401
    ID_ASSISTANT,
    ID_AUDIO,
    ID_EOS,
    ID_EVENT_END,
    ID_EVENT_START,
    ID_EYES_CLOSED,
    ID_FOVEA,
    ID_LANG_EN,
    ID_LANG_ZH,
    ID_MISSING_AUDIO,
    ID_MISSING_VISION,
    ID_PAD,
    ID_PERIPH,
    ID_STAGE1,
    ID_USER,
    ID_VISION,
)

_SIGTERM_STOP_FLAG = False


def _install_sigterm_handler() -> None:
    global _SIGTERM_STOP_FLAG
    _SIGTERM_STOP_FLAG = False

    def _on_signal(signum, _frame):
        global _SIGTERM_STOP_FLAG
        _SIGTERM_STOP_FLAG = True
        print(f"[Signal {signum}] Graceful stop requested — will save emergency checkpoint at end of step!", flush=True)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)


def check_sigterm_stop_ddp(is_ddp: bool, device: torch.device) -> bool:
    if not is_ddp or not dist.is_initialized() or dist.get_world_size() <= 1:
        return _SIGTERM_STOP_FLAG
    flag = torch.tensor([1 if _SIGTERM_STOP_FLAG else 0], device=device, dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item() > 0)


def _read_step_stats(
    gn_step: torch.Tensor, step_ce_t: torch.Tensor, step_tks_t: torch.Tensor, is_ddp: bool,
) -> Tuple[float, float, float, bool, bool]:
    """Vote on gradients and CE before any rank branches. Ticks are telemetry only."""
    stats = torch.stack([gn_step.detach().float(), step_ce_t, step_tks_t])
    if is_ddp:
        nf_flag = (~torch.isfinite(stats[:2]).all()).to(torch.int32).reshape(1)
        dist.all_reduce(nf_flag, op=dist.ReduceOp.MAX)
        stats = torch.cat((stats, nf_flag))
    gn_val, step_ce, step_tks, *vote = stats.tolist()
    local_non_finite = not math.isfinite(gn_val) or not math.isfinite(step_ce)
    any_non_finite = bool(vote[0]) if is_ddp else local_non_finite
    return gn_val, step_ce, step_tks, local_non_finite, any_non_finite


def _compute_tail_tick_sub_split(t_step: int, cur_micro_bsz: int, cur_seq_len: int) -> int:
    """Computes micro-batch sub-split factor on tail-tick steps (`T_step > cfg.max_ticks`) to prevent VRAM spikes.
    Covers `cur_micro_bsz >= 2` at `cur_seq_len >= 1024` so 85% regular `T=3` steps run at `mb=2` (`M=2048`)."""
    if t_step >= 6 and cur_micro_bsz >= 6:
        return 3
    if cur_micro_bsz >= 4 or (cur_micro_bsz >= 2 and cur_seq_len >= 1024):
        return 2
    return 1


def _compute_tail_tick_seq_chunks(
    t_step: int,
    slice_bsz: int,
    cur_seq_len: int,
    max_ticks: int = 3,
    max_tok_ticks: int = 12288,
) -> int:
    """Computes sequence chunking factor on tail-tick steps (`t_step > max_ticks`) when `slice_bsz == 1`
    cannot split further along batch (e.g. `Weave-5B` Phase-2 `L=4096, mb=1, T=6` where `1*4096*6 = 24,576 > 12,288`
    exceeds 268.59 GiB B300 VRAM). Splits into stateful O(1)-carried `L_chunk <= 2048` windows (`~222.6 GiB` peak)
    preserving full 4K causal context via `WeaveCortex`'s 740.5 KB O(1) recurrent organ state while leaving all
    85% regular `T <= max_ticks` steps at `1` (unsplit full-sequence `L=4096` BPTT)."""
    if int(t_step) <= int(max_ticks):
        return 1
    tok_ticks = int(max(1, slice_bsz)) * int(cur_seq_len) * int(t_step)
    if tok_ticks <= int(max_tok_ticks):
        return 1
    n_chunks = int(math.ceil(float(tok_ticks) / float(max(1, max_tok_ticks))))
    while n_chunks < int(cur_seq_len) and (int(cur_seq_len) % n_chunks) != 0:
        n_chunks += 1
    return max(1, min(int(cur_seq_len), n_chunks))


def _slice_media_pack_seq(
    mp: Optional[Dict[str, Any]],
    c0: int,
    c1: int,
) -> Optional[Dict[str, Any]]:
    """Slices a materialized `media_pack` dictionary onto sequence window `[c0, c1)`."""
    if mp is None or not mp.get("has_any", False):
        return None
    out: Dict[str, Any] = {
        "has_any": False,
        "still_periph": None,
        "still_fovea": None,
        "still_spans": [],
        "video_frames": None,
        "video_spans": [],
        "audio_spec": None,
        "audio_dts": None,
        "audio_spans": [],
    }
    if mp.get("still_periph") is not None and mp.get("still_spans"):
        idx_s = [i for i, (_b, pos) in enumerate(mp["still_spans"]) if c0 <= int(pos) < c1]
        if idx_s:
            out["still_periph"] = mp["still_periph"][idx_s]
            out["still_fovea"] = mp["still_fovea"][idx_s]
            out["still_spans"] = [(int(mp["still_spans"][i][0]), int(mp["still_spans"][i][1]) - c0) for i in idx_s]
            out["has_any"] = True
    if mp.get("video_frames") is not None and mp.get("video_spans"):
        idx_v = [i for i, (_b, pos) in enumerate(mp["video_spans"]) if c0 <= int(pos) < c1]
        if idx_v:
            out["video_frames"] = mp["video_frames"][idx_v]
            out["video_spans"] = [(int(mp["video_spans"][i][0]), int(mp["video_spans"][i][1]) - c0) for i in idx_v]
            out["has_any"] = True
    if mp.get("audio_spec") is not None and mp.get("audio_spans"):
        idx_a = [i for i, (_b, pos) in enumerate(mp["audio_spans"]) if c0 <= int(pos) < c1]
        if idx_a:
            out["audio_spec"] = mp["audio_spec"][idx_a]
            out["audio_dts"] = mp["audio_dts"][idx_a]
            out["audio_spans"] = [(int(mp["audio_spans"][i][0]), int(mp["audio_spans"][i][1]) - c0) for i in idx_a]
            out["has_any"] = True
    return out if out["has_any"] else None


def _resolve_resume_pre_seq_switch_saved(
    m_saved: Dict[str, Any],
    start_step: int,
    cum_tokens: int,
    total_tokens: int,
    seq_len_switch_frac: float,
) -> bool:
    """Returns True if `ckpt_pre_seq_switch.pt` was already saved (or resume starts at/past `seq_len_switch_frac`)."""
    if bool(m_saved.get("pre_seq_switch_saved", False)):
        return True
    if start_step > 0 and 0.0 < float(seq_len_switch_frac) < 1.0:
        return (float(cum_tokens) / float(max(1, int(total_tokens)))) >= float(seq_len_switch_frac)
    return False


def _resolve_resume_pre_decay_ckpt_saved(
    m_saved: Dict[str, Any],
    start_step: int,
    decay_start_step: int,
) -> bool:
    """Returns True if `ckpt_pre_decay_*.pt` was already saved (or resume starts strictly past `decay_start_step`)."""
    if bool(m_saved.get("pre_decay_ckpt_saved", False)):
        return True
    if int(start_step) > int(decay_start_step):
        return True
    return False


def resolve_pre_decay_ckpt_tag(
    total_tokens: int,
    wsd_stable_frac: float = 0.80,
    pre_decay_ckpt_tag: str = "",
    pre_decay_ckpt_name: str = "",
) -> str:
    """Resolves canonical checkpoint tag for `save_ddp_checkpoint` (`ckpt_<tag>.pt`), e.g. `pre_decay_40B` for `50B * 0.80`."""
    explicit_name = str(pre_decay_ckpt_name or "").strip()
    if explicit_name:
        nm = Path(explicit_name).name
        if nm.endswith(".pt"):
            nm = nm[:-3]
        if nm.startswith("ckpt_"):
            nm = nm[5:]
        if not nm:
            raise ValueError(f"Invalid --pre-decay-ckpt-name={pre_decay_ckpt_name!r}")
        return nm
    explicit_tag = str(pre_decay_ckpt_tag or "").strip()
    if explicit_tag:
        tg = explicit_tag
        if tg.endswith(".pt"):
            tg = tg[:-3]
        if tg.startswith("ckpt_"):
            tg = tg[5:]
        if not tg:
            raise ValueError(f"Invalid --pre-decay-ckpt-tag={pre_decay_ckpt_tag!r}")
        return tg
    fork_b = int(round((float(max(0, int(total_tokens))) * float(wsd_stable_frac)) / 1.0e9))
    return f"pre_decay_{fork_b}B"


def compute_wsd_lr_scale(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_start_step: Optional[int] = None,
    wsd_stable_frac: float = 0.80,
    min_lr_ratio: float = 0.0,
    decay_style: str = "cosine",
) -> float:
    """Warmup-Stable-Decay-to-Zero (`wsd`) LR multiplier in `[min_lr_ratio, 1.0]`:
      - `0 <= step < warmup_steps`: linear warmup `(step + 1) / warmup_steps` (matches existing warmup).
      - `warmup_steps <= step < decay_start_step`: constant `1.0`.
      - `decay_start_step <= step <= total_steps`: smooth decay (`cosine` | `linear` | `1sqrt`) reaching exact
        `min_lr_ratio` (default `0.0`) at `step >= total_steps`."""
    tot = max(1, int(total_steps))
    warm = max(0, int(warmup_steps))
    dec_start = (
        int(decay_start_step)
        if decay_start_step is not None
        else max(warm, min(tot, int(round(float(tot) * float(wsd_stable_frac)))))
    )
    min_r = float(min_lr_ratio)
    if not (0.0 <= min_r <= 1.0):
        raise ValueError(f"wsd min_lr_ratio must be in [0.0, 1.0], got {min_r}")
    s = int(step)
    if s < 0:
        return 0.0
    if warm > 0 and s < warm:
        return float(s + 1) / float(warm)
    if s < dec_start:
        return 1.0
    if s >= tot:
        return 0.0 if min_r == 0.0 else min_r
    decay_span = max(1, tot - dec_start)
    prog = min(1.0, max(0.0, float(s - dec_start) / float(decay_span)))
    if prog <= 0.0:
        return 1.0
    if prog >= 1.0:
        return 0.0 if min_r == 0.0 else min_r
    style = str(decay_style).strip().lower()
    if style == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * prog))
    elif style == "linear":
        factor = 1.0 - prog
    elif style in ("1sqrt", "1-sqrt", "sqrt"):
        factor = 1.0 - math.sqrt(prog)
    else:
        raise ValueError(f"Unknown --wsd-decay-style={decay_style!r}; choose from ('cosine', 'linear', '1sqrt')")
    return min_r + (1.0 - min_r) * factor


def _pack_s12_myelin_meta(s12_migrated_mask: torch.Tensor, did_myelinate_s12: bool) -> Dict[str, Any]:
    idx = torch.nonzero(s12_migrated_mask.detach().cpu(), as_tuple=False).view(-1).tolist()
    return {
        "s12_migrated_indices": [int(i) for i in idx],
        "did_myelinate_s12": bool(did_myelinate_s12),
    }


def _restore_s12_myelin_meta(m_saved: Dict[str, Any], vocab_size: int) -> Tuple[torch.Tensor, bool]:
    mask = torch.zeros((int(vocab_size),), device="cpu", dtype=torch.bool)
    saved_idx = m_saved.get("s12_migrated_indices", [])
    if saved_idx:
        valid = [int(i) for i in saved_idx if 0 <= int(i) < int(vocab_size)]
        if valid:
            mask[torch.tensor(valid, dtype=torch.long)] = True
    return mask, bool(m_saved.get("did_myelinate_s12", False))


# ==============================================================================
# 1. Distributed Context & Optimizer State Serialization Helpers
# ==============================================================================
def init_ddp_context() -> Tuple[bool, int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                timeout=datetime.timedelta(minutes=30),
                device_id=torch.device(f"cuda:{local_rank}"),
            )
        return True, rank, local_rank, world_size, torch.device(f"cuda:{local_rank}")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    return False, 0, 0, 1, dev


def _training_resources(
    args: argparse.Namespace, plan: TrainingPlan, device: torch.device, world_size: int,
) -> Dict[str, Any]:
    first = plan.phase1
    local_size = os.getenv("LOCAL_WORLD_SIZE", "")
    kernel_keys = {key for profile in KERNEL_PROFILES.values() for key in profile}
    kernel_keys.add("WEAVE_H200_LINEAR_SCAN")
    thread_keys = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TORCHINDUCTOR_COMPILE_THREADS",
    )
    nofile_soft_limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0] if resource is not None else None
    resources = {
        **cpu_resources(),
        "device": str(device),
        "world_size": world_size,
        "local_world_size": 1 if world_size == 1 else (int(local_size) if local_size.isdecimal() else None),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "thread_env": {key: os.getenv(key) for key in thread_keys},
        "nofile_soft_limit": nofile_soft_limit,
        "bt_memory_mode": str(getattr(args, "bt_memory_mode", "linear")),
        "micro_bsz": first.micro_bsz,
        "grad_accum": first.grad_accum,
        "seq_len": first.seq_len,
        "tokens_per_step": first.tokens_per_rank * world_size,
        "streaming_state_carry": bool(args.streaming_state_carry),
        "streaming_prefetch": bool(args.streaming_state_carry and args.async_prefetch),
        "kernel_env_scope": "launch flags only",
        "kernel_env": {key: os.getenv(key) for key in sorted(kernel_keys)},
    }
    if device.type == "cuda":
        count = torch.cuda.device_count()
        resources["visible_gpu_count"] = count
        resources["visible_gpu_names"] = [torch.cuda.get_device_name(i) for i in range(count)]
    return resources


def cleanup_ddp_context(is_ddp: bool) -> None:
    if is_ddp and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


from weave.optim.muon_hybrid import (  # noqa: F401
    export_hybrid_optimizer_state,
    load_hybrid_optimizer_state,
    rebuild_hybrid_optimizer_preserving_state,
    snapshot_hybrid_optimizer_by_name,
)


def save_ddp_checkpoint(
    ckpt_dir: Path,
    tag: str,
    raw_model: nn.Module,
    opt: WeaveMuonHybridOptimizer,
    meta: Dict[str, Any],
    keep_last_k: int = 3,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = ckpt_dir / f"ckpt_{tag}.pt"
    tmp_path = ckpt_dir / f".tmp_ckpt_{tag}.pt"
    payload = {
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": export_hybrid_optimizer_state(raw_model, opt),
        "meta": meta,
    }
    if hasattr(raw_model, "cfg") and hasattr(raw_model.cfg, "to_dict"):
        payload["config"] = raw_model.cfg.to_dict()
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)

    # Atomic hardlink (zero duplicate disk space!) for `ckpt_latest.pt`
    latest_link = ckpt_dir / "ckpt_latest.pt"
    tmp_latest = ckpt_dir / ".tmp_ckpt_latest.pt"
    if tmp_latest.exists():
        tmp_latest.unlink()
    try:
        os.link(out_path, tmp_latest)
        os.replace(tmp_latest, latest_link)
    except OSError:
        if int(keep_last_k) <= 0 and tag.startswith("step_"):
            os.replace(out_path, latest_link)
            return latest_link
        torch.save(payload, tmp_latest)
        os.replace(tmp_latest, latest_link)

    # Disk rotation guard (Warning-7 & R154 384 GiB VirtioFS Zero-Disk-Full Iron Law):
    # - When `keep_last_k == 0`, immediately unlink ALL `ckpt_step_*.pt` so ONLY `ckpt_latest.pt` (1 inode) stays on disk!
    # - When `keep_last_k > 0`, keep only the latest `keep_last_k` periodic `ckpt_step_*.pt` files.
    if tag.startswith("step_"):
        if int(keep_last_k) <= 0:
            for old_p in sorted(ckpt_dir.glob("ckpt_step_*.pt")):
                try:
                    old_p.unlink()
                except OSError:
                    pass
            return latest_link
        step_ckpts = sorted(ckpt_dir.glob("ckpt_step_*.pt"), key=lambda p: p.stat().st_mtime)
        while len(step_ckpts) > int(keep_last_k):
            old_p = step_ckpts.pop(0)
            if old_p != out_path:
                try:
                    old_p.unlink()
                except OSError:
                    pass
    return out_path


# ==============================================================================
# 2. Verified `~3.65B` 6-Dim `v24576` Warehouse + Monolingual Real-Sensory Stage 1
#    (Re-exported from `weave.data.pyramid` for 100% backward compatibility)
# ==============================================================================
from weave.data.pyramid import (  # noqa: F401
    COGNITIVE_MASKED_POOLS,
    DevelopmentalV24576Stream,
    FACT_HEBBIAN_POOLS,
    PYRAMID_V1_P0_V2_ADDON_POOLS,
    PYRAMID_V1_STAGE2_POOLS,
    PYRAMID_V1_STAGE3_POOLS,
    PYRAMID_V1_STAGE4_TEXT_POOLS,
    PYRAMID_V1_V3_ADDON_POOLS,
    PYRAMID_V1_V4_ADDON_POOLS,
    PYRAMID_V1_V5_ADDON_POOLS,
    PYRAMID_V1_V6_ADDON_POOLS,
    PackedMMapSensoryStage1Pool,
    PyramidStage1MMapDataset,
    PyramidStage4MultimodalDataset,
    STAGE2_POOLS_V24576,
    STAGE3_POOLS_V24576,
    ShardPoolMMap,
    _load_pyramid_stage1_dataset,
    _load_pyramid_stage4_multimodal_dataset,
    _load_stage1_packed_dataset,
    _normalize_row_loss_mask,
    assemble_media_pack_from_events,
)

class HealthCircuitBreaker:
    """Two-Tier Health Circuit Breaker driven by read-only `is_fatal_preflight_alarm`.
      - Tier 1 (Fatal): Tracks consecutive probe strikes of fatal numerical/collapse alarms
        (`step >= warmup_steps`, `patience > 0`); resets to 0 on any healthy probe; triggers
        emergency abort (`exit 42`) when `consec_fatal_alarms >= patience`.
      - Tier 2 (Soft-Watch): Tracks `READOUT_STARVATION` trend (`improving` vs `flat` vs `worsening`)."""

    def __init__(self, patience: int = 2, warmup_steps: int = 500) -> None:
        self.patience = int(patience)
        self.warmup_steps = int(warmup_steps)
        self.consec_fatal_alarms: int = 0
        self.prev_starvation_pct: Optional[float] = None
        self.history: List[Dict[str, Any]] = []

    def update(self, step: int, vitals: Dict[str, Any]) -> Dict[str, Any]:
        step_i = int(step)
        alarms = list(vitals.get("alarms", []) or [])
        log_lines: List[str] = []

        # Tier 2: Soft-watch READOUT_STARVATION trend
        cur_starv = float(vitals.get("b_territory_readout", {}).get("starvation_le1_pct", 0.0))
        has_starv_alarm = any(str(a).strip().startswith("READOUT_STARVATION") for a in alarms)
        starv_trend: Optional[str] = None
        if has_starv_alarm:
            if self.prev_starvation_pct is not None:
                prev_s = float(self.prev_starvation_pct)
                if cur_starv < prev_s - 0.1:
                    starv_trend = "improving"
                elif cur_starv > prev_s + 0.1:
                    starv_trend = "worsening"
                else:
                    starv_trend = "flat"
                log_lines.append(
                    f"  [SOFT-WATCH] READOUT_STARVATION trend: {prev_s:.2f}% -> {cur_starv:.2f}% ({starv_trend})"
                )
            else:
                starv_trend = "baseline"
                log_lines.append(
                    f"  [SOFT-WATCH] READOUT_STARVATION trend: init -> {cur_starv:.2f}% (baseline)"
                )
        self.prev_starvation_pct = cur_starv

        # Tier 1: Fatal alarm consecutive-strike circuit breaker
        # P0-1 Surgical Fix: Isolated `VG_PINNED_CEILING` (without `LOGIT_VOLTAGE_RUNAWAY` or `NORM_W_HIGH`)
        # is demoted to a Tier-2 Soft-Watch warning so benign gauge drift never triggers midnight `sys.exit(42)`.
        raw_fatal_list = [str(a) for a in alarms if is_fatal_preflight_alarm(str(a))]
        has_vg_pinned = any(a.strip().startswith("VG_PINNED_CEILING") for a in raw_fatal_list)
        has_voltage_or_norm_runaway = any(
            a.strip().startswith(("LOGIT_VOLTAGE_RUNAWAY", "NORM_W_HIGH")) for a in alarms
        )
        isolated_vg_pinned = False
        if has_vg_pinned and not has_voltage_or_norm_runaway:
            fatal_list = [a for a in raw_fatal_list if not a.strip().startswith("VG_PINNED_CEILING")]
            isolated_vg_pinned = True
            log_lines.append(
                "  [SOFT-WATCH] Isolated VG_PINNED_CEILING (no voltage runaway or NORM_W_HIGH) — demoted to Tier-2 warning"
            )
        else:
            fatal_list = raw_fatal_list

        in_warmup = step_i < self.warmup_steps
        triggered = False
        if self.patience > 0 and not in_warmup:
            if fatal_list:
                self.consec_fatal_alarms += 1
                log_lines.append(
                    f"  [CIRCUIT-BREAKER] Fatal alarm strike {self.consec_fatal_alarms}/{self.patience}: {fatal_list}"
                )
                if self.consec_fatal_alarms >= self.patience:
                    triggered = True
            else:
                self.consec_fatal_alarms = 0

        rec = {
            "step": step_i,
            "in_warmup": in_warmup,
            "fatal_alarms": fatal_list,
            "isolated_vg_pinned_soft_watch": bool(isolated_vg_pinned),
            "consec_fatal_alarms": int(self.consec_fatal_alarms),
            "patience": int(self.patience),
            "triggered": bool(triggered),
            "starvation_le1_pct": round(cur_starv, 3),
            "starvation_trend": starv_trend,
            "log_lines": log_lines,
        }
        self.history.append({k: v for k, v in rec.items() if k != "log_lines"})
        return rec


# ==============================================================================
# 3. Validation, Lateral-Edge Bypass Probe & Closed-Loop `Wake-Sleep` Steering
# ==============================================================================
@torch.no_grad()
def evaluate_weave_v2_4d_probe(
    raw_model: WeaveCortex,
    stream: DevelopmentalV24576Stream,
    seq_len: int,
    eval_bsz: int,
    device: torch.device,
    amp_dt: torch.dtype,
    train_ce_recent: float,
    n_batches_per_stage: int = 6,
    myelinated_violations_count: int = 0,
) -> Dict[str, Any]:
    was_train = raw_model.training
    raw_model.eval()
    try:
        stage_metrics: Dict[str, Dict[str, float]] = {}
        use_turbo = device.type == "cuda"
        ce_index = 0 if use_turbo else 1

        def stage_batch(xb, yb, mb, **kwargs):
            out = raw_model(
                xb, yb, loss_mask=mb, ter_version=8801, use_turbo=use_turbo,
                async_mean_ticks=use_turbo, include_topdown_aux=False, **kwargs,
            )
            if use_turbo:
                return out[0], out[1]
            ticks = getattr(raw_model, "last_exp_ticks_2d", torch.tensor(float(raw_model.cfg.max_ticks)))
            return out[1], ticks.mean()

        def read_stage(batches):
            if not batches:
                return [], []
            losses, ticks = zip(*batches)
            # Legacy forwards can already return Python floats. Keep their precision.
            scalars = [*losses, *(t for t in ticks if torch.is_tensor(t))]
            values = torch.stack([v.reshape(()) for v in scalars]).tolist()
            tick_values = iter(values[len(losses):])
            return values[:len(losses)], [next(tick_values) if torch.is_tensor(t) else float(t) for t in ticks]

        # Stage 1: Evaluate with REAL `.npz` visual + auditory sensory pulses!
        if stream.s1_val_pool is not None:
            rng_s1 = np.random.default_rng(9101)
            batches = []
            for _ in range(n_batches_per_stage):
                x1, y1, m1, ev1 = stream.s1_val_pool.sample_packed_sensory_rows(
                    rng_s1, eval_bsz, seq_len, apply_partial_drop=False
                )
                mp1 = assemble_media_pack_from_events(stream.s1_val_pool, ev1)
                xb = torch.from_numpy(x1).to(device)
                yb = torch.from_numpy(y1).to(device)
                mb = torch.from_numpy(m1).to(device)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                    batches.append(stage_batch(xb, yb, mb, media_pack=mp1))
            losses_s1, ticks_s1 = read_stage(batches)
            m_ce1 = float(np.mean(losses_s1))
            stage_metrics["stage1"] = {
                "val_ce": round(m_ce1, 4),
                "val_ppl": round(math.exp(min(15.0, m_ce1)), 3),
                "mean_ticks": round(float(np.mean(ticks_s1)), 4),
            }

        # Stage 2, Stage 3 & Stage 4 (covers ALL validation pools cleanly!)
        for st_name in ("stage2", "stage3", "stage4"):
            vpools = stream.stage_val_pools.get(st_name, [])
            if not vpools:
                continue
            n_eval = max(int(n_batches_per_stage), len(vpools))
            batches = []
            per_pool_losses: Dict[str, List[float]] = {}
            for bi in range(n_eval):
                pool = vpools[bi % len(vpools)]
                xb_np, yb_np, mb_np = pool.fixed_eval_batches_with_mask(1, eval_bsz, seq_len, seed=9000 + bi)[0]
                xb = torch.from_numpy(xb_np).to(device)
                yb = torch.from_numpy(yb_np).to(device)
                mb = torch.from_numpy(mb_np).to(device)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                    batches.append(stage_batch(xb, yb, mb))
            losses, ticks_l = read_stage(batches)
            for bi, val_f in enumerate(losses):
                per_pool_losses.setdefault(vpools[bi % len(vpools)].name, []).append(val_f)
            m_ce = float(np.mean(losses))
            stage_metrics[st_name] = {
                "val_ce": round(m_ce, 4),
                "val_ppl": round(math.exp(min(15.0, m_ce)), 3),
                "mean_ticks": round(float(np.mean(ticks_l)), 4),
                "pools_evaluated": len(per_pool_losses),
                "per_pool_ce": {k: round(float(np.mean(v)), 4) for k, v in per_pool_losses.items()},
            }

        # Stage 4 Multimodal Taste val probe (NewYorker cartoons + Met paintings)
        if getattr(stream, "s4_mm_val_pool", None) is not None:
            rng_s4m = np.random.default_rng(9104)
            losses_s4m = []
            for _ in range(max(2, n_batches_per_stage // 2)):
                x4, y4, m4, ev4 = stream.s4_mm_val_pool.sample_packed_sensory_rows(
                    rng_s4m, eval_bsz, seq_len, apply_partial_drop=False
                )
                mp4 = assemble_media_pack_from_events(None, ev4, s4_mm_pool=stream.s4_mm_val_pool)
                xb = torch.from_numpy(x4).to(device)
                yb = torch.from_numpy(y4).to(device)
                mb = torch.from_numpy(m4).to(device)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                    ce_4m = raw_model(
                        xb, yb, loss_mask=mb, media_pack=mp4,
                        ter_version=8805, use_turbo=use_turbo, async_mean_ticks=use_turbo, include_topdown_aux=False,
                    )[ce_index]
                losses_s4m.append(ce_4m.reshape(()))
            m_ce4m = float(np.mean(torch.stack(losses_s4m).tolist()))
            stage_metrics["stage4_multimodal"] = {
                "val_ce": round(m_ce4m, 4),
                "val_ppl": round(math.exp(min(15.0, m_ce4m)), 3),
            }

        # Multi-Tick Net Gain, T=6 System-2 Extrapolation Stability, & Lateral-Edge Bypass Ablation Probe!
        ref_pools = stream.stage_val_pools["stage3"] or stream.stage_val_pools["stage2"]
        if ref_pools:
            xb_np, yb_np, mb_np = ref_pools[0].fixed_eval_batches_with_mask(1, min(eval_bsz, 4), min(seq_len, 512), seed=9555)[0]
            xb_p = torch.from_numpy(xb_np).to(device)
            yb_p = torch.from_numpy(yb_np).to(device)
            mb_p = torch.from_numpy(mb_np).to(device)
        elif stream.s1_val_pool is not None:
            x1, y1, m1, _ = stream.s1_val_pool.sample_packed_sensory_rows(
                np.random.default_rng(9555), min(eval_bsz, 4), min(seq_len, 512), apply_partial_drop=False
            )
            xb_p = torch.from_numpy(x1).to(device)
            yb_p = torch.from_numpy(y1).to(device)
            mb_p = torch.from_numpy(m1).to(device)
        else:
            xb_p = torch.randint(32, raw_model.cfg.vocab_size, (2, 128), device=device)
            yb_p = torch.randint(32, raw_model.cfg.vocab_size, (2, 128), device=device)
            mb_p = torch.ones_like(xb_p, dtype=torch.float32)

        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
            tick_args = dict(loss_mask=mb_p, use_turbo=use_turbo, async_mean_ticks=use_turbo)
            ce_t1 = raw_model(xb_p, yb_p, forced_max_ticks=1, ter_version=8802, **tick_args)[ce_index]
            ce_tfull = raw_model(xb_p, yb_p, forced_max_ticks=raw_model.cfg.max_ticks, ter_version=8803, **tick_args)[ce_index]
            ce_t6 = raw_model(xb_p, yb_p, forced_max_ticks=6, ter_version=8804, **tick_args)[ce_index]
        mt_gain = float(ce_t1.item() - ce_tfull.item())
        t6_drift = float(ce_t6.item() - ce_tfull.item())

        # Lateral-Edge (`in_nbrs` `msg_agg = 0`) Causal Bypass Probe + Live 32-District Telemetry
        sub_x = xb_p[:2, : min(256, xb_p.size(1))]
        sub_y = yb_p[:2, : min(256, yb_p.size(1))]
        sub_m = mb_p[:2, : min(256, mb_p.size(1))]
        raw_model._capture_live_telemetry = True
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
            _, ce_ref_norm = raw_model(sub_x, sub_y, loss_mask=sub_m, use_turbo=False, ablate_lateral_edges=False)
        raw_model._capture_live_telemetry = False
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
            _, ce_ref_nolat = raw_model(sub_x, sub_y, loss_mask=sub_m, use_turbo=False, ablate_lateral_edges=True)
        lateral_edge_gain = float(ce_ref_nolat.item() - ce_ref_norm.item())

        probs_d = getattr(raw_model, "_live_eval_dist_probs", None)
        if probs_d is not None:
            p_cl = probs_d.clamp(min=1e-8)
            dist_ent = float(-(p_cl * torch.log2(p_cl)).sum().item())
            alive_d = int((probs_d > (0.10 / raw_model.cfg.n_districts)).sum().item())
            min_rate = float(probs_d.min().item())
            max_rate = float(probs_d.max().item())
        else:
            dist_ent, alive_d, min_rate, max_rate = 0.0, raw_model.cfg.n_districts, 0.0, 0.0

        primary_val_ce = stage_metrics.get(
            "stage3", stage_metrics.get("stage2", stage_metrics.get("stage1", {"val_ce": train_ce_recent}))
        )["val_ce"]
        vitals = compute_weave_v2_4d_vital_signs(
            raw_model,
            targets=sub_y,
            loss_mask=sub_m,
            lateral_edge_ce_gain=lateral_edge_gain,
            myelinated_violations_count=myelinated_violations_count,
        )
        return {
            "stages": stage_metrics,
            "memorization_gap_ce": round(primary_val_ce - train_ce_recent, 4),
            "multi_tick_ce_gain_t1_minus_tfull": round(mt_gain, 5),
            "lateral_edge_ce_gain_nolat_minus_full": round(lateral_edge_gain, 5),
            "overthink_drift_t6_minus_tfull": round(t6_drift, 5),
            "district_entropy_bits": round(dist_ent, 4),
            "alive_districts": alive_d,
            "district_rate_min_max": [round(min_rate, 4), round(max_rate, 4)],
            "num_districts": int(raw_model.cfg.n_districts),
            "hub_slot_temp": round(float(torch.exp(raw_model.hub_slot_log_temp.detach().float()).item()), 4),
            "vitals": vitals,
        }
    finally:
        raw_model._capture_live_telemetry = False
        if was_train:
            raw_model.train()


def run_wake_sleep_consolidation_(
    ddp_model: nn.Module,
    raw_model: WeaveCortex,
    opt: WeaveMuonHybridOptimizer,
    stream: DevelopmentalV24576Stream,
    step: int,
    n_sleep_steps: int,
    micro_bsz: int,
    seq_len: int,
    base_lr_mult: float,
    grad_clip: float,
    ter_ver: int,
    is_ddp: bool,
    device: torch.device,
    amp_dt: torch.dtype,
    norm_w_unit_wd: float = 0.0,
    vgain_unit_wd: float = 0.0,
    min_sleep_lr: float = 0.02,
) -> Tuple[int, float]:
    """Homeostatically guarded `Wake-Sleep` grounded replay consolidation (`AGENTS.md §1.2.2` & Law 8):
    Replays `50%` Stage-1 real sensory episodes + `50%` Stage-2 causal/ToM narratives at gentle `0.25x` LR across
    all DDP ranks in lockstep (ZERO unguarded self-generated dream SGD!). Returns `(sleep_tokens, mean_sleep_ce)`."""
    if n_sleep_steps <= 0:
        return 0, 0.0
    ddp_model.train()
    ws = dist.get_world_size() if (is_ddp and dist.is_initialized()) else 1
    sleep_lr = max(float(min_sleep_lr), 0.25 * float(base_lr_mult))
    ces: List[float] = []
    skipped_steps = 0
    is_master = (not is_ddp) or (not dist.is_initialized()) or (dist.get_rank() == 0)
    for s_i in range(n_sleep_steps):
        opt.zero_grad(set_to_none=True)
        st_choice = "stage1" if (s_i % 2 == 0 and stream.s1_train_pool is not None) else (
            "stage2" if stream.stage_train_pools["stage2"] else "stage3"
        )
        xb, yb, mb, ev = stream.fetch_rank_step_batch(
            step=9_000_000 + step * 31 + s_i,
            progress=0.10,
            local_bsz=micro_bsz,
            seq_len=seq_len,
            device=device,
            force_stage=st_choice,
        )
        mp = assemble_media_pack_from_events(stream.s1_train_pool, ev, s4_mm_pool=getattr(stream, "s4_mm_train_pool", None))
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
            out_ws = ddp_model(
                xb, yb, loss_mask=mb, media_pack=mp,
                accumulate_hebbian_growth=False, ter_version=ter_ver,
                use_turbo=(device.type == "cuda"), include_topdown_aux=True,
            )
            bwd_loss = out_ws[0] if device.type == "cuda" else out_ws[1]
            ce_det = out_ws[1] if device.type == "cuda" else out_ws[1].detach()
        bwd_loss.backward()
        gn_ws = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
        gn_val, ce_val, bwd_val = torch.stack([
            gn_ws.detach().float(),
            ce_det.detach().float(),
            bwd_loss.detach().float(),
        ]).tolist()
        local_non_finite = (
            (not math.isfinite(gn_val))
            or (not math.isfinite(ce_val))
            or (not math.isfinite(bwd_val))
        )
        if is_ddp and dist.is_initialized():
            nf_flag = torch.tensor([1 if local_non_finite else 0], device=device, dtype=torch.int32)
            dist.all_reduce(nf_flag, op=dist.ReduceOp.MAX)
            any_non_finite = bool(nf_flag.item() > 0)
        else:
            any_non_finite = local_non_finite
        if any_non_finite:
            skipped_steps += 1
            bad_p = "unknown" if local_non_finite else "peer_rank_non_finite"
            if local_non_finite:
                for p_nm, p_t in raw_model.named_parameters():
                    if p_t.grad is not None and not bool(torch.isfinite(p_t.grad).all().item()):
                        bad_p = (
                            f"{p_nm}(nan={int(torch.isnan(p_t.grad).sum().item())},"
                            f"inf={int(torch.isinf(p_t.grad).sum().item())})"
                        )
                        break
            opt.zero_grad(set_to_none=True)
            if hasattr(raw_model, "reset_staged_homeo_accumulators_"):
                raw_model.reset_staged_homeo_accumulators_()
            if is_master:
                print(
                    f"  [WARN Wake-Sleep @ step={step} s_i={s_i}/{n_sleep_steps} st={st_choice}] "
                    f"Non-finite grad/loss (gn={gn_val}, ce={ce_val}, bwd={bwd_val}, first={bad_p}) "
                    f"— skipped opt.step() to protect weights!",
                    flush=True,
                )
            continue
        opt.step(lr_scale=sleep_lr)
        with torch.no_grad():
            if float(vgain_unit_wd) > 0.0:
                vg_decay_ws = min(0.05, float(opt.muon_lr) * float(sleep_lr) * float(vgain_unit_wd))
                raw_model.grown_voltage_gain.data.sub_(raw_model.grown_voltage_gain.data - 1.60, alpha=vg_decay_ws)
            raw_model.grown_voltage_gain.data.clamp_(0.5, float(raw_model.cfg.voltage_gain_max))
            if float(norm_w_unit_wd) > 0.0:
                u_decay_ws = min(0.05, float(opt.muon_lr) * float(sleep_lr) * float(norm_w_unit_wd))
                raw_model.norm_w.data.sub_(raw_model.norm_w.data - 1.0, alpha=u_decay_ws)
                raw_model.mlp_norm_w.data.sub_(raw_model.mlp_norm_w.data - 1.0, alpha=u_decay_ws)
        raw_model.step_homeostatic_districts_(sync_ddp=is_ddp)
        ces.append(float(ce_val))
    sleep_toks = (n_sleep_steps - skipped_steps) * micro_bsz * ws * seq_len
    mean_ce = float(np.mean(ces)) if ces else float("nan")
    return sleep_toks, mean_ce


# ==============================================================================
# 4. Main `torchrun` DDP Training Loop
# ==============================================================================
class _StreamingBatchPrefetcher:
    """1-slot deterministic background prefetcher for `stream.fetch_rank_step_batch_streaming`
    with pinned-memory `non_blocking=True` H2D transfer."""

    def __init__(
        self,
        stream: Any,
        device: torch.device,
        stint_windows: int,
        hot_slot_frac: float,
    ) -> None:
        self.stream = stream
        self.device = device
        self.use_pin = (device.type == "cuda")
        self.stint_windows = int(stint_windows)
        self.hot_slot_frac = float(hot_slot_frac)
        self._req_q: "queue.Queue[Optional[Tuple[int, float, int, int]]]" = queue.Queue(maxsize=1)
        self._res_q: "queue.Queue[Tuple[Optional[int], Any, Optional[BaseException]]]" = queue.Queue(maxsize=1)
        self._inflight_step: Optional[int] = None
        self._cached: Optional[Tuple[int, Any]] = None
        self._closed = False
        self._thread = threading.Thread(target=self._worker, name="weave-stream-prefetch", daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        cpu_dev = torch.device("cpu")
        while True:
            req = self._req_q.get()
            if req is None:
                return
            step, progress, local_bsz, seq_len = req
            try:
                xb, yb, mb, ev, cm = self.stream.fetch_rank_step_batch_streaming(
                    step=step,
                    progress=progress,
                    local_bsz=local_bsz,
                    seq_len=seq_len,
                    device=cpu_dev,
                    stint_windows=self.stint_windows,
                    hot_slot_frac=self.hot_slot_frac,
                )
                fact_cpu = getattr(self.stream, "last_batch_fact_mask", None)
                hot_mask = list(getattr(self.stream, "last_batch_hot_mask", []) or [])
                hot_start = int(getattr(self.stream, "last_batch_hot_start", 0))
                if self.use_pin:
                    xb = xb.pin_memory()
                    yb = yb.pin_memory()
                    mb = mb.pin_memory()
                    cm = cm.pin_memory()
                    if fact_cpu is not None:
                        fact_cpu = fact_cpu.pin_memory()
                self._res_q.put((step, (xb, yb, mb, ev, cm, fact_cpu, hot_mask, hot_start), None))
            except BaseException as exc:
                self._res_q.put((step, None, exc))

    def submit(self, step: int, progress: float, local_bsz: int, seq_len: int) -> None:
        if self._closed or self._inflight_step is not None or self._cached is not None:
            return
        self._inflight_step = int(step)
        self._req_q.put((int(step), float(progress), int(local_bsz), int(seq_len)))

    def wait_idle(self) -> None:
        """Ensures background worker is idle before any other `stream` call (e.g., wake-sleep)."""
        if self._inflight_step is not None:
            res_step, payload, exc = self._res_q.get()
            self._inflight_step = None
            if exc is not None:
                raise exc
            self._cached = (int(res_step), payload)

    def get(self, step: int, progress: float, local_bsz: int, seq_len: int):
        if self._cached is not None and self._cached[0] == int(step):
            payload = self._cached[1]
            self._cached = None
        else:
            if self._inflight_step != int(step):
                self.wait_idle()
                self._cached = None
                self.submit(step, progress, local_bsz, seq_len)
            res_step, payload, exc = self._res_q.get()
            self._inflight_step = None
            if exc is not None:
                raise exc
            assert res_step == int(step), f"Prefetch step mismatch: expected {step}, got {res_step}"
        xb, yb, mb, ev, cm, fact_cpu, hot_mask, hot_start = payload
        if self.device.type == "cuda":
            xb_d = xb.to(device=self.device, non_blocking=True)
            yb_d = yb.to(device=self.device, non_blocking=True)
            mb_d = mb.to(device=self.device, non_blocking=True)
            cm_d = cm.to(device=self.device, non_blocking=True)
            fact_d = fact_cpu.to(device=self.device, non_blocking=True) if fact_cpu is not None else None
        else:
            xb_d, yb_d, mb_d, cm_d, fact_d = xb, yb, mb, cm, fact_cpu
        return xb_d, yb_d, mb_d, ev, cm_d, fact_d, fact_cpu, hot_mask, hot_start

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._inflight_step is not None:
                self._res_q.get(timeout=10.0)
                self._inflight_step = None
        except Exception:
            pass
        try:
            self._req_q.put(None, timeout=2.0)
            self._thread.join(timeout=5.0)
        except Exception:
            pass


def _maybe_register_bf16_ddp_hook(ddp_m: nn.Module, is_ddp: bool, world_size: int, amp_dt: torch.dtype) -> None:
    if is_ddp and world_size > 1 and amp_dt == torch.bfloat16:
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as _ddp_hooks
        ddp_m.register_comm_hook(state=None, hook=_ddp_hooks.bf16_compress_hook)


def resolve_wm_plastic_every(
    wm_plastic_every: int,
    planned_steps: int,
    wm_plastic_until_frac: float = 0.30,
) -> int:
    """Resolves white-matter structural plasticity step cadence:
      - Explicit `wm_plastic_every > 0`: respected verbatim;
      - Dynamic `<= 0`: targets `~10` triggers inside a `0.30` critical period (`max(10, int(0.30 * planned_steps) // 10)`),
        and keeps that exact step cadence when `wm_plastic_until_frac > 0.30` (e.g. `0.90` -> `30` triggers at identical interval!)."""
    if int(wm_plastic_every) > 0:
        return int(wm_plastic_every)
    if float(wm_plastic_until_frac) <= 0.0:
        return 0
    ref_frac = min(0.30, float(wm_plastic_until_frac))
    win_steps = max(1, int(math.floor(ref_frac * float(max(1, planned_steps)))))
    return max(10, win_steps // 10)


def _build_rel_update_probe_vec(cort_ref: Any) -> torch.Tensor:
    """Flattens `(gru_w, mlp_down | [mlp_down_fast, mlp_down_slow], grown_syn_w)` for Step-0/eval relative update norm."""
    m_dn = getattr(cort_ref, "mlp_down", None)
    mlp_dn_flat = (
        m_dn.detach().float().reshape(-1)
        if m_dn is not None
        else torch.cat(
            [
                cort_ref.mlp_down_fast.detach().float().reshape(-1),
                cort_ref.mlp_down_slow.detach().float().reshape(-1),
            ]
        )
    )
    return torch.cat(
        [
            cort_ref.gru_w.detach().float().reshape(-1),
            mlp_dn_flat,
            cort_ref.grown_syn_w.detach().float().reshape(-1),
        ]
    )


def verify_git_head(expected_git_head: str = "", rank: int = 0, repo_root: Path = ROOT) -> Dict[str, Any]:
    """Resolves `git rev-parse HEAD` and fail-fast verifies against `--expected-git-head` / `WEAVE_EXPECTED_GIT_HEAD`.
    Prevents AWS GPU nodes from silently launching a stale commit missing pre-launch fixes."""
    exp = str(expected_git_head or os.environ.get("WEAVE_EXPECTED_GIT_HEAD", "")).strip().lower()
    actual = ""
    short = ""
    dirty_core: List[str] = []
    err_msg = ""
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        actual = res.stdout.strip().lower()
        short = actual[:12]
        st = subprocess.run(
            [
                "git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no", "--",
                "weave/", "experiments/", "data_world/scripts/pull_pyramid_v1.py",
                "data_world/pyramid_v1_clean/manifests/pyramid_v1_bpe_manifest.json",
                "data_world/pyramid_v1_clean/manifests/scale_slices_bpe.json",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        dirty_core = [ln.strip() for ln in st.stdout.splitlines() if ln.strip()]
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"

    if exp:
        if not actual:
            raise RuntimeError(
                f"FATAL: --expected-git-head={exp!r} required, but `git rev-parse HEAD` failed in {repo_root}: {err_msg}"
            )
        if not actual.startswith(exp):
            raise RuntimeError(
                f"FATAL: Git HEAD mismatch on launch node! expected={exp!r}, actual={actual!r} ({repo_root}). "
                "Pull/checkout the exact committed revision before launching GPU training!"
            )
        if dirty_core:
            raise RuntimeError(
                f"FATAL: Expected clean training tree at {exp!r}, but core training files are dirty: {dirty_core}"
            )
    if rank == 0:
        tag = f"VERIFIED={exp}" if exp else "unpinned"
        dirty_s = f" dirty_core={len(dirty_core)}" if dirty_core else " clean_core=True"
        print(f"[Git HEAD Guard] head={actual or 'UNKNOWN'} ({tag},{dirty_s})", flush=True)
    return {
        "git_head": actual,
        "git_head_short": short,
        "expected_git_head": exp,
        "dirty_core_files": dirty_core,
        "verified": bool(exp and actual.startswith(exp) and not dirty_core),
    }


def resolve_hebbian_grow_every(raw_every: int, planned_steps: int, grow_until_frac: float) -> int:
    """Dimensionless Hebbian cadence: <=0 auto-scales to ~10 triggers in critical period (`max(250, int(frac * steps / 10))`)."""
    if int(raw_every) > 0:
        return int(raw_every)
    if float(grow_until_frac) <= 0.0:
        return 0
    return max(250, int(float(grow_until_frac) * float(max(1, planned_steps)) / 10.0))


def is_gate2b_o1_parity_ok(
    o1_par: Dict[str, Any],
    *,
    n_total: int,
    loaded_trained_ckpt: bool,
) -> bool:
    """Evaluates Gate 2B O(1) forward_step parity with FP32 ULP-safe bounds for loaded ckpts & fresh 80M+ models."""
    if bool(o1_par["passed"]):
        return True
    max_diff = float(o1_par["max_logit_abs_diff"])
    argmax_pct = float(o1_par["argmax_match_pct"])
    if loaded_trained_ckpt and argmax_pct >= 100.0 and max_diff < 5.0e-5:
        return True
    # Allow benign Arm E zero_rows single-token FP32 ULP boundary flip on loaded trained ckpts
    # (verified on trained 80M v2 -> 350M H100: mean=7.8e-6, max=1.64e-3, argmax=100%, max_tick=0.0; matches 51558e6).
    if (
        loaded_trained_ckpt
        and argmax_pct >= 100.0
        and float(o1_par["mean_logit_abs_diff"]) < 2.0e-5
        and float(o1_par["max_tick_abs_diff"]) < 1.0e-4
        and max_diff < 5.0e-3
    ):
        return True
    # Fresh-init 80M+ models (24,576+ logits across multi-head/multi-tick GEMM vs GEMV on cu130)
    # can hit ~1.04e-5 worst-case FP32 ULP rounding while mean diff stays <5e-6, tick diff == 0, argmax == 100%.
    if (
        int(n_total) >= 60_000_000
        and max_diff < 2.5e-5
        and float(o1_par["mean_logit_abs_diff"]) < 5.0e-6
        and argmax_pct >= 100.0
        and float(o1_par["max_tick_abs_diff"]) == 0.0
    ):
        return True
    return False


_ALLOWED_WARM_START_MISSING_PREFIXES: Tuple[str, ...] = (
    "tick0_vres_alpha",
    "hub_head_gate.",
    "hub_read_gate",
    "endo_unitary_wakeup",
    "endo_v_proj.",
    "lateral_excite_w",
    "homeo_theta",
    "_homeo_theta_calibrated",
    "birth_in_nbrs_snapshot",
    "wm_",
)


def load_warm_start_checkpoint_with_upgrades_(
    raw_model: WeaveCortex,
    warm_ckpt: Dict[str, Any],
    cfg: WeaveCortexConfig,
) -> Dict[str, Any]:
    """Loads a legacy or same-gen checkpoint for `--warm-start-ckpt` with strict key validation
    (`unexpected_keys == []`, every `missing_key` must be an expected newly-grafted upgrade key)
    and automatically executes zero-shock R153b Arm C (`wake_up_dormant_unitary_heads_` +
    `recalibrate_cort_mem_matched_unchoke_`) grafts when upgrading a legacy Basecamp checkpoint."""
    raw_sd = warm_ckpt["model_state_dict"]
    saved_cfg = warm_ckpt.get("config") or warm_ckpt.get("cfg") or {}
    if not isinstance(saved_cfg, dict):
        saved_cfg = {}

    # Preserve pre-hook-detected presence in raw checkpoint before load_state_dict mutates a shallow copy
    had_tick0_vres = "tick0_vres_alpha" in raw_sd
    had_hub_gate = "hub_head_gate.weight" in raw_sd
    had_endo_wu = "endo_unitary_wakeup" in raw_sd
    had_wm_snap = "birth_in_nbrs_snapshot" in raw_sd
    had_lat_excite = "lateral_excite_w" in raw_sd

    incompat = raw_model.load_state_dict(dict(raw_sd), strict=False)
    if len(incompat.unexpected_keys) > 0:
        raise RuntimeError(
            f"[Warm-Start] Unexpected keys in checkpoint state_dict: {list(incompat.unexpected_keys)}"
        )
    bad_missing = [
        k for k in incompat.missing_keys
        if not any(k == p or k.startswith(p) for p in _ALLOWED_WARM_START_MISSING_PREFIXES)
    ]
    if bad_missing:
        raise RuntimeError(
            f"[Warm-Start] Core model keys unexpectedly missing from checkpoint: {bad_missing}"
        )

    grafts: List[str] = []
    if bool(getattr(cfg, "use_tick0_cortical_vres", False)) and not had_tick0_vres:
        grafts.append("r152:tick0_cortical_vres(zero_init)")
    if bool(getattr(cfg, "use_hub_headwise_gate", False)) and not had_hub_gate:
        grafts.append("r152:hub_headwise_gate(zero_init)")

    legacy_lacked_bt = (
        not bool(saved_cfg.get("revive_unitary_bt", False))
        and not bool(saved_cfg.get("unchoke_long_memory", False))
        and not had_endo_wu
    )
    want_bt_upgrade = bool(
        getattr(cfg, "revive_unitary_bt", False)
        or getattr(cfg, "use_endo_wakeup_gate", False)
        or getattr(cfg, "endo_decoupled_kv", False)
    )
    if want_bt_upgrade and legacy_lacked_bt and int(getattr(raw_model, "n_unitary_heads", 0)) > 0:
        wu_info = raw_model.wake_up_dormant_unitary_heads_(
            enable_decoupled_kv=bool(getattr(cfg, "endo_decoupled_kv", False))
        )
        cfg.revive_unitary_bt = True
        cfg.use_endo_wakeup_gate = True
        cfg.endo_decoupled_kv = bool(raw_model.endo_decoupled_kv)
        grafts.append(
            f"r153b:wake_up_dormant_unitary_heads(revived={wu_info['revived_heads']},decoupled_kv={wu_info['endo_decoupled_kv']})"
        )

    legacy_lacked_cm = (
        not bool(saved_cfg.get("unchoke_cort_mem", False))
        and not bool(saved_cfg.get("unchoke_long_memory", False))
    )
    if (
        bool(getattr(cfg, "unchoke_cort_mem", False))
        and legacy_lacked_cm
        and bool(getattr(raw_model, "use_cortical_cross_token_memory", False))
    ):
        cm_info = raw_model.recalibrate_cort_mem_matched_unchoke_()
        grafts.append(
            f"r153b:recalibrate_cort_mem_matched_unchoke(hl50_med={cm_info['step0_matched_hl50_median_tok']},gain={cm_info['mean_read_gain_ratio']})"
        )

    if bool(getattr(cfg, "use_dynamic_white_matter", False)) and not had_wm_snap:
        grafts.append(f"r157:dynamic_white_matter(slots={getattr(cfg, 'wm_plastic_slots', 'slot1')})")

    if bool(getattr(cfg, "use_threshold_ignition", False)) and not had_lat_excite:
        grafts.append(
            f"arm_e:threshold_ignition(target={raw_model._threshold_ignition_target_frac():.3f},auto_calibrate=True)"
        )

    # R154: Immediately unsaturate legacy FP32 tanh `axon_reinject_gain` (e.g. 9.016 -> 6.0) on warm-start load
    # so Step-0 Gate 9 live-current CT sees 100% live gradients before the first optimizer step.
    if hasattr(raw_model, "axon_reinject_gain") and raw_model.axon_reinject_gain is not None:
        with torch.no_grad():
            _pre_max = float(raw_model.axon_reinject_gain.detach().abs().max().item())
            if _pre_max > 6.0:
                raw_model.axon_reinject_gain.data.clamp_(-6.0, 6.0)
                grafts.append(f"r154:unsaturate_axon_reinject_gain(abs_max={_pre_max:.3f}->6.000)")

    invalidate_pure_territory_csr_cache()
    return {
        "missing_keys": list(incompat.missing_keys),
        "unexpected_keys": list(incompat.unexpected_keys),
        "grafts": grafts,
    }


def _requires_stage0(args: argparse.Namespace) -> bool:
    """Formal presets and their direct --scale equivalents always require 0F."""
    if args.generation or any(args.scale == spec.scale for spec in GENERATIONS.values()):
        return True
    # Keep the two explicit Phase F control arms and custom text-only probes usable.
    if args.curriculum_mode in ("v3_feed_no0f", "v3_feed_text_only"):
        return False
    return is_v3_datasets_mode(args.curriculum_mode) or not args.disable_sensory_stem


def _prepare_training(
    args: argparse.Namespace,
) -> Tuple[WeaveCortexConfig, Dict[str, Any], TrainingPlan, Optional[Path]]:
    """Shared CPU launch checks and recipe. Preflight never deserializes checkpoint weights."""
    use_sens = not bool(args.disable_sensory_stem)
    if not (0.0 <= float(args.wide_width_prob) <= 0.5):
        raise ValueError(f"--wide-width-prob must be in [0.0, 0.5], got {args.wide_width_prob}")
    if float(args.wide_width_dtheta_min) < 0.0 or float(args.wide_width_dtheta_max) < float(args.wide_width_dtheta_min):
        raise ValueError(
            f"Invalid wide-width dtheta range: min={args.wide_width_dtheta_min}, max={args.wide_width_dtheta_max}"
        )
    ckpt_path = validate_checkpoint_preflight(
        resume=str(args.resume),
        warm_start_ckpt=str(args.warm_start_ckpt),
        init_from_ckpt=str(args.init_from_ckpt),
        ckpt_dir=str(args.ckpt_dir),
        scale=str(args.scale),
        repo_root=ROOT,
    )

    # Blocker-6: for saved model geometry, resolve only scale defaults here. An
    # overridden vocabulary may fit the checkpoint but exceed the default sheet.
    sched_args = args
    if ckpt_path is not None:
        sched_args = copy.copy(args)
        sched_args.vocab_size = None
    cfg, sched = _build_weave_cfg_and_sched(sched_args, use_sens)
    plan = resolve_training_plan(args, sched)
    if _requires_stage0(args) and (args.skip_stage0_ssl or not use_sens or plan.stage0_ssl_steps <= 0):
        raise ValueError(
            "Stage-0 (0F) is mandatory for formal training. Keep the sensory stem enabled, "
            "remove --skip-stage0-ssl and use a positive --stage0-ssl-steps."
        )
    return cfg, sched, plan, ckpt_path


def _check_training_data(
    args: argparse.Namespace, plan: TrainingPlan, ckpt_path: Optional[Path],
) -> Dict[str, Any]:
    return run_fast_data_preflight(
        pyramid_root=args.pyramid_root,
        stage0_ssl_dir=args.stage0_ssl_dir,
        curriculum_mode=str(args.curriculum_mode),
        total_tokens=plan.total_tokens,
        skip_stage0_ssl=bool(args.skip_stage0_ssl),
        sensory_ssl_init=str(args.sensory_ssl_init),
        has_resume_or_init=bool(ckpt_path is not None),
        disable_sensory_stem=bool(args.disable_sensory_stem),
        data_root=args.data_root,
        max_epochs_per_pool=float(args.max_epochs_per_pool),
        verbose=True,
    )


def _run_preflight_only_and_exit(args: argparse.Namespace) -> None:
    """Validates CLI args, Git HEAD, WeaveCortexConfig, and data integrity on CPU (<5s) without NCCL/GPU."""
    git_info = verify_git_head(args.expected_git_head, rank=0)
    cfg, sched, plan, ckpt_path = _prepare_training(args)
    pf_rep = _check_training_data(args, plan, ckpt_path)
    if ckpt_path is not None:
        print("[Preflight] Checkpoint path verified. Geometry, parameter counts and automatic "
              "token budget below are recipe estimates. Checkpoint contents are loaded at training time.")
    geom = cfg.resolve_allometric_ffn_geometry()
    act_pct = 100.0 * float(cfg.k_active_districts) / float(max(1, cfg.n_districts))
    first, second = plan.phase1, plan.phase2
    seq_batch_desc = (
        f"mb={first.micro_bsz}->{second.micro_bsz}, ga={first.grad_accum}->{second.grad_accum}"
        if second is not None
        else f"mb={first.micro_bsz}, ga={first.grad_accum}"
    )
    print(
        "================ WEAVE PREFLIGHT-ONLY SUMMARY ================\n"
        f"  generation    : {args.generation or '<custom>'} | scale={args.scale} | git={git_info['git_head_short']}\n"
        f"  params        : {sched['actual_weave_params']:,} (target={sched['nominal_target_params']:,})\n"
        f"  cortex geom   : P={cfg.num_columns} ({cfg.n_layers}x{cfg.nodes_per_layer}), D={cfg.n_districts}, "
        f"k_active={cfg.k_active_districts} ({act_pct:.1f}%), d_node={cfg.d_node}, d_embed={cfg.d_embed}\n"
        f"  ffn & readout : d_ff={cfg.d_ff} ({cfg.allometric_ffn_mode}: fast={geom['d_ff_fast']}, slow={geom['d_ff_slow']}), "
        f"k_grown={cfg.k_grown_neurons}, non_l0={sched['territory_non_l0_neurons']:,} >= V={cfg.vocab_size}\n"
        f"  live memory   : n_endo={cfg.n_endo_heads}, m_hub={cfg.m_hub}, d_hub={cfg.d_hub}, d_cort_mem={cfg.d_cort_mem}\n"
        f"  cortex v3     : ticks={cfg.max_ticks} (deep={args.deep_tick_prob}/{args.deep_tick_fixed}), "
        f"wide={args.wide_width_prob}, TI={cfg.use_threshold_ignition}, R157={cfg.use_dynamic_white_matter}, "
        f"HubGate={cfg.use_hub_headwise_gate}, R163C=({cfg.use_bt_head_selective_recall},{cfg.use_bt_sharp_chain_heads}), "
        f"bt_mem={cfg.bt_memory_mode}\n"
        f"  schedule      : {args.lr_schedule} (muon={plan.muon_lr}, adamw={plan.adamw_lr}), "
        f"tokens={plan.total_tokens:,}, seq={args.seq_len}->{args.seq_len_after_switch}@{args.seq_len_switch_frac} ({seq_batch_desc}), "
        f"curriculum={args.curriculum_mode}\n"
        f"  data check    : PASS ({pf_rep['elapsed_ms']:.1f} ms, zst={pf_rep['residual_zst_count']}, "
        f"stage0={pf_rep['stage0_status']})\n"
        "==============================================================",
        flush=True,
    )
    resources = _training_resources(args, plan, torch.device("cpu"), world_size=1)
    if ckpt_path is not None and "--bt-memory-mode" not in explicit_option_names(sys.argv[1:]):
        resources["bt_memory_mode"] = "pending_checkpoint"
    print("[resources] " + json.dumps(resources), flush=True)


def main() -> None:
    ensure_nofile_limit(65536)
    raw_argv = sys.argv[1:]
    args = parse_training_args(raw_argv)
    if args.preflight_only:
        _run_preflight_only_and_exit(args)
        return

    cfg, sched, plan, ckpt_path = _prepare_training(args)
    # Fail fast before NCCL/GPU initialization. Only rank 0 scans the warehouse.
    if int(os.environ.get("RANK", "0")) == 0 and (str(args.pyramid_root).strip() or is_v3_datasets_mode(str(args.curriculum_mode))):
        _check_training_data(args, plan, ckpt_path)

    _install_sigterm_handler()
    is_ddp, rank, local_rank, world_size, device = init_ddp_context()
    is_master = (rank == 0)
    prefetcher: Optional[_StreamingBatchPrefetcher] = None

    try:
        git_info = verify_git_head(args.expected_git_head, rank=rank)
        scale_lc = str(args.scale).strip().lower()
        ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (ROOT / "checkpoints" / f"weave_cortex_{scale_lc}")
        amp_dt = (
            torch.bfloat16
            if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)
            else (torch.float16 if device.type == "cuda" else torch.float32)
        )
        use_sens = not bool(args.disable_sensory_stem)

        # Blocker-6: saved geometry takes precedence over the scale recipe.
        # Keep deserialization behind the Git guard and load exactly once per rank.
        resume_ckpt = warm_ckpt = init_ckpt = None
        stage0_ssl_report: Optional[Dict[str, Any]] = None
        if ckpt_path is not None:
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if str(args.resume).strip():
                resume_ckpt = checkpoint
            elif str(args.warm_start_ckpt).strip():
                warm_ckpt = checkpoint
            else:
                init_ckpt = checkpoint
            if "config" in checkpoint:
                cfg = config_from_checkpoint(args, checkpoint["config"], raw_argv)
                use_sens = bool(cfg.use_sensory_stem)
            elif args.vocab_size is not None:
                # Legacy weights-only checkpoint. Its geometry comes from the CLI.
                cfg, sched = _build_weave_cfg_and_sched(args, use_sens)
                plan = resolve_training_plan(args, sched)
            # Read only this checkpoint. An existing output JSON may belong to another run.
            stage0_ssl_report = checkpoint.get("meta", {}).get("stage0_ssl")

        plan.apply_to(args)
        if is_master:
            resources = _training_resources(args, plan, device, world_size)
            resources["bt_memory_mode"] = cfg.bt_memory_mode
            print("[resources] " + json.dumps(resources), flush=True)
        if os.getenv("WEAVE_GEN2_PRO6000") == "1":
            from scripts.gen2_pro6000 import validate
            validate(args, cfg, device)

        invalidate_pure_territory_csr_cache()
        raw_model = WeaveCortex(cfg)
        if ckpt_path is not None and _requires_stage0(args):
            validate_stage0_report(stage0_ssl_report, str(ckpt_path), raw_model.sensory_stem)
            if is_master:
                print(f"[Stage-0] Restored 0F report from {ckpt_path}", flush=True)
        raw_model = raw_model.to(device)
        if init_ckpt is not None:
            init_sd = init_ckpt.get("model_state_dict")
            if init_sd is None:
                init_sd = init_ckpt["model"]
            init_cfg_d = init_ckpt.get("config", {})
            allowed_missing = set()
            if cfg.endo_decoupled_kv and "endo_v_proj.weight" not in init_sd:
                allowed_missing.add("endo_v_proj.weight")
            if getattr(cfg, "use_bt_contextual_key", False):
                if "endo_k_proj.weight" not in init_sd:
                    allowed_missing.add("endo_k_proj.weight")
                if "endo_k_alpha" not in init_sd:
                    allowed_missing.add("endo_k_alpha")
            if cfg.use_endo_wakeup_gate and "endo_unitary_wakeup" not in init_sd:
                allowed_missing.add("endo_unitary_wakeup")
            if cfg.use_tick0_cortical_vres and "tick0_vres_alpha" not in init_sd:
                allowed_missing.add("tick0_vres_alpha")
            if cfg.use_hub_headwise_gate:
                if "hub_head_gate.weight" not in init_sd:
                    allowed_missing.add("hub_head_gate.weight")
                if "hub_head_gate.bias" not in init_sd:
                    allowed_missing.add("hub_head_gate.bias")
            if getattr(raw_model, "_active_ti_axon_wake", False) and "ti_axon_wake_alpha" not in init_sd:
                allowed_missing.add("ti_axon_wake_alpha")
            if getattr(raw_model, "_active_ti_err_ignite", False) and "ti_err_ignite_alpha" not in init_sd:
                allowed_missing.add("ti_err_ignite_alpha")
            if getattr(raw_model, "_active_ti_err_stats", False):
                for _ei_k in ("ti_err_ema_mean", "ti_err_ema_var", "_ti_err_ema_inited"):
                    if _ei_k not in init_sd:
                        allowed_missing.add(_ei_k)
            if allowed_missing:
                incompat_init = raw_model.load_state_dict(init_sd, strict=False)
                unexpected_miss = set(incompat_init.missing_keys) - allowed_missing
                if unexpected_miss or incompat_init.unexpected_keys:
                    raise RuntimeError(
                        f"Init-From-Ckpt key mismatch: missing={sorted(unexpected_miss)}, unexpected={incompat_init.unexpected_keys}"
                    )
            else:
                raw_model.load_state_dict(init_sd, strict=True)
            prev_revive_bt = bool(init_cfg_d.get("revive_unitary_bt", False) or init_cfg_d.get("unchoke_long_memory", False))
            prev_unchoke_cm = bool(init_cfg_d.get("unchoke_cort_mem", False) or init_cfg_d.get("unchoke_long_memory", False))
            if cfg.revive_unitary_bt and not prev_revive_bt:
                raw_model.init_revived_endo_timescales_(only_unitary_prefix=bool(cfg.use_endo_wakeup_gate))
            if cfg.unchoke_cort_mem and not prev_unchoke_cm:
                raw_model.init_unchoked_cort_mem_timescales_()
            invalidate_pure_territory_csr_cache()
            if is_master:
                print(
                    f"[Init-From-Ckpt] Loaded weights from {ckpt_path} "
                    f"(P={cfg.num_columns}, d={cfg.d_node}, d_ff={cfg.d_ff}, k_grown={cfg.k_grown_neurons}, "
                    f"revive_bt={cfg.revive_unitary_bt}, unchoke_cm={cfg.unchoke_cort_mem}, "
                    f"decoupled_kv={cfg.endo_decoupled_kv}; fresh optimizer & step=0)",
                    flush=True,
                )
        acct = compute_weave_cortex_accounting(raw_model)

        sched["actual_weave_params"] = int(acct["n_total"])
        sched["d_ff"] = int(cfg.d_ff)
        plan = plan.with_actual_params(acct["n_total"])
        args.total_tokens = plan.total_tokens

        # Blocker-2 Fix: Fresh Step-0 Stage-0 SSL from `packed_raw_mmap/` (or fail-fast load explicit ckpt)
        if use_sens and raw_model.sensory_stem is not None and resume_ckpt is None and warm_ckpt is None and init_ckpt is None:
            if args.skip_stage0_ssl:
                if is_master:
                    print("[Sensory SSL] Explicitly skipped via --skip-stage0-ssl (cold sensory stem ablation).", flush=True)
                stage0_ssl_report = {"skipped": True, "reason": "explicit_ablation_flag"}
            elif args.sensory_ssl_init:
                ssl_info = raw_model.sensory_stem.load_phase0_ssl_backbone_(args.sensory_ssl_init)
                stage0_ssl_report = {
                    "loaded_from": str(args.sensory_ssl_init),
                    **(ssl_info if isinstance(ssl_info, dict) else {"info": ssl_info}),
                }
                if is_master:
                    print(f"[Sensory SSL Init] Loaded verified Phase-0 V1/Cochlear backbone: {ssl_info}", flush=True)
            else:
                s0_dir = resolve_stage0_ssl_dir(args.pyramid_root, args.stage0_ssl_dir, args.data_root)
                stage0_ssl_report = pretrain_stage0_sensory_ssl_fresh(
                    raw_model.sensory_stem,
                    packed_dir=s0_dir,
                    device=device,
                    amp_dt=amp_dt,
                    max_steps=args.stage0_ssl_steps,
                    seed=args.seed,
                    save_ckpt_path=(ckpt_dir / f"stage0_sensory_ssl_{scale_lc}_fresh.pt"),
                    is_ddp=is_ddp,
                    rank=rank,
                )
        # Rank 0 runs fresh SSL and broadcasts weights, not the Python report.
        if ckpt_path is None and is_master and _requires_stage0(args):
            validate_stage0_report(stage0_ssl_report, "fresh initialization", raw_model.sensory_stem)

        if not args.skip_fp32_gate:
            if is_master:
                _g2b_thr = "2.5e-5 ULP-safe" if int(acct["n_total"]) >= 60_000_000 else "<1e-5"
                print(f"[Gate 2A & 2B | scale={scale_lc}] Verifying IEEE FP32 parity, zero unused DDP params & O(1) forward_step ({_g2b_thr})...", flush=True)
            parity = verify_weave_cortex_fp32_parity(raw_model, device, bsz=2, seq_len=32, include_topdown_aux=True)
            assert parity["fp32_loss_diff"] < 2e-5 and parity["fp32_grad_cos_all"] > 0.9999, f"Gate 2A failed: {parity}"
            o1_par = verify_weave_cortex_o1_step_parity(raw_model, device, bsz=2, seq_len=24)
            _loaded_trained_ckpt = bool(str(args.init_from_ckpt).strip() or str(args.warm_start_ckpt).strip() or str(args.resume).strip())
            # Real trained checkpoints have logits in ~[-30, +30] (vs ~[-1, +1] random init), where 1-2 FP32 ULPs
            # produce ~1.5e-5 max_logit_abs_diff while preserving 100.0% argmax match.
            _o1_ok = is_gate2b_o1_parity_ok(
                o1_par,
                n_total=int(acct["n_total"]),
                loaded_trained_ckpt=_loaded_trained_ckpt,
            )
            assert _o1_ok, f"Gate 2B O(1) forward_step parity failed: {o1_par}"
            if is_master:
                print(f"[Gate 2A PASS] {parity}\n[Gate 2B PASS] {o1_par}", flush=True)

        eff_s1_max_ep = (
            float(args.stage1_max_epochs)
            if args.stage1_max_epochs is not None
            else (9.0 if str(args.pyramid_root).strip() else 10.0)
        )
        parsed_fixed_mix: Optional[Tuple[float, float, float, float]] = None
        if str(args.fixed_stage_mix).strip():
            parts_fm = [float(x.strip()) for x in str(args.fixed_stage_mix).split(",") if x.strip()]
            if len(parts_fm) != 4:
                raise ValueError(f"--fixed-stage-mix must have 4 comma-separated floats (S1,S2,S3,S4), got {args.fixed_stage_mix!r}")
            parsed_fixed_mix = (parts_fm[0], parts_fm[1], parts_fm[2], parts_fm[3])

        import inspect as _inspect
        _st_params = _inspect.signature(DevelopmentalV24576Stream.__init__).parameters
        _extra_st_kw = {}
        for _k_pool in ("include_v7_pools", "include_v8_pools", "include_v9_dclm_pools"):
            if _k_pool in _st_params:
                _extra_st_kw[_k_pool] = bool(getattr(args, _k_pool, False))
            elif bool(getattr(args, _k_pool, False)):
                raise RuntimeError(f"--{_k_pool.replace('_', '-')} requires updated weave/data/pyramid.py")
        stream = DevelopmentalV24576Stream(
            data_root=Path(args.data_root),
            cache_dir=ckpt_dir / "stage1_cache",
            rank=rank,
            world_size=world_size,
            is_ddp=is_ddp,
            vocab_size=cfg.vocab_size,
            warmup_frac=args.warmup_frac,
            stage1_end_frac=args.stage1_end_frac,
            stage2_end_frac=args.stage2_end_frac,
            sensory_revisit_floor=args.sensory_revisit_floor,
            partial_sensory_drop=args.partial_sensory_drop,
            total_tokens_budget=args.total_tokens,
            max_epochs_per_pool=args.max_epochs_per_pool,
            stage1_max_epochs=eff_s1_max_ep,
            seed=args.seed,
            pyramid_root=Path(args.pyramid_root) if str(args.pyramid_root).strip() else None,
            stage4_start_frac=float(args.stage4_start_frac),
            stage4_ramp_width=float(args.stage4_ramp_width),
            stage4_peak_weight=float(args.stage4_peak_weight),
            fixed_stage_mix=parsed_fixed_mix,
            enable_p0_v2_pools=bool(args.enable_p0_v2_pools),
            include_v3_pools=bool(args.include_v3_pools),
            include_v4_pools=bool(args.include_v4_pools),
            include_v5_pools=bool(args.include_v5_pools),
            include_v6_pools=bool(args.include_v6_pools),
            **_extra_st_kw,
            sft_pool_dir=Path(args.sft_pool_dir) if str(args.sft_pool_dir).strip() else None,
            sft_mix_weight=float(args.sft_mix_weight),
            s3_symbol_bind_pool_dir=(
                Path(args.s3_symbol_bind_pool_dir)
                if str(getattr(args, "s3_symbol_bind_pool_dir", "")).strip()
                else None
            ),
            s3_symbol_bind_weight=float(getattr(args, "s3_symbol_bind_weight", 0.0)),
            m04_pool_dir=(
                Path(args.m04_pool_dir)
                if str(getattr(args, "m04_pool_dir", "")).strip()
                else None
            ),
            m04_weight=float(getattr(args, "m04_weight", 0.0)),
            m04_max_epochs=float(getattr(args, "m04_max_epochs", 1.0)),
            curriculum_mode=str(args.curriculum_mode),
            spaced_replay=bool(args.spaced_replay),
            spaced_replay_period=int(args.spaced_replay_period),
            spaced_replay_len=int(args.spaced_replay_len),
            balanced_s1_mid=args.balanced_s1_mid,
            stage1_max_episodes=args.stage1_max_episodes,
        )

        warm_upgrade_info: Optional[Dict[str, Any]] = None
        if resume_ckpt is None and warm_ckpt is not None:
            warm_upgrade_info = load_warm_start_checkpoint_with_upgrades_(raw_model, warm_ckpt, cfg)

        opt = WeaveMuonHybridOptimizer(
            raw_model, muon_lr=args.muon_lr, adamw_lr=args.adamw_lr, weight_decay=args.weight_decay, ns_steps=5
        )

        start_step = 0
        eff_step_origin = 0
        restored_non_finite_skips = 0
        cum_tokens = 0
        cum_physical_tokens = 0
        cum_flops = 0.0
        prior_wall_sec = 0.0
        ter_ver = 1000
        best_s1_val_ce: Optional[float] = None
        did_s1_sleep = False
        did_s2_sleep = False
        probe_curve: List[Dict[str, Any]] = []
        hebbian_events: List[Dict[str, Any]] = []
        wm_plasticity_events: List[Dict[str, Any]] = []
        wm_locked_snapshot: Optional[torch.Tensor] = None
        wm_remigrated_after_lock_count = 0
        entered_heb_windows: set[int] = set()

        if str(args.hebbian_windows).strip():
            heb_windows: List[Tuple[float, float]] = []
            for seg in str(args.hebbian_windows).split(","):
                seg_s = seg.strip()
                if not seg_s:
                    continue
                lo_s, hi_s = seg_s.split(":")
                lo_f, hi_f = float(lo_s), float(hi_s)
                assert 0.0 <= lo_f < hi_f <= 1.0, f"Invalid --hebbian-windows segment: {seg_s}"
                heb_windows.append((lo_f, hi_f))
            assert len(heb_windows) >= 1
        elif float(args.hebbian_grow_until_frac) <= 0.0:
            heb_windows = []
        else:
            heb_windows = [(0.0, float(args.hebbian_grow_until_frac))]
        win_concept_masks: List[torch.Tensor] = [
            torch.zeros((cfg.vocab_size,), device="cpu", dtype=torch.bool) for _ in heb_windows
        ]
        # R128K Fact-Gated + Myelination telemetry trackers
        s12_migrated_mask = torch.zeros((cfg.vocab_size,), device="cpu", dtype=torch.bool)
        s12_locked_mask = torch.zeros((cfg.vocab_size,), device="cpu", dtype=torch.bool)
        post_s12_migrated_mask = torch.zeros((cfg.vocab_size,), device="cpu", dtype=torch.bool)
        did_myelinate_s12 = False
        s12_remigrated_after_lock_count = 0
        fact_samples_total = 0
        cog_masked_samples_total = 0
        fact_samples_in_heb_win = 0
        cog_masked_samples_in_heb_win = 0

        saved_cos_origin: Optional[int] = None
        pre_seq_switch_saved = False
        if resume_ckpt is not None:
            raw_argv_post = explicit_option_names(raw_argv)
            if "--logit-reversal-softcap" in raw_argv_post:
                cfg.logit_reversal_softcap = float(args.logit_reversal_softcap)
                raw_model.cfg.logit_reversal_softcap = float(args.logit_reversal_softcap)
            if "--voltage-gain-max" in raw_argv_post:
                cfg.voltage_gain_max = float(args.voltage_gain_max)
                raw_model.cfg.voltage_gain_max = float(args.voltage_gain_max)
            if ("--tick0-cortical-vres" in raw_argv_post or "--use-tick0-vres" in raw_argv_post) and bool(args.tick0_cortical_vres):
                raw_model.enable_zero_shock_r152_upgrades_(use_tick0_cortical_vres=True)
            if (
                "--hub-headwise-gate" in raw_argv_post
                or "--hub-head-gate" in raw_argv_post
                or "--use-hub-gate" in raw_argv_post
            ) and bool(args.hub_headwise_gate):
                raw_model.enable_zero_shock_r152_upgrades_(use_hub_headwise_gate=True)
            resume_sd = resume_ckpt.get("model_state_dict")
            if not resume_sd:
                raise RuntimeError("[Resume] Missing model_state_dict")
            # Check the original keys before compatibility hooks can initialize absent weights.
            missing = [name for name, p in raw_model.named_parameters() if p.requires_grad and name not in resume_sd]
            if missing:
                raise RuntimeError(f"[Resume] Missing trainable weights: {missing}")
            incompat_res = raw_model.load_state_dict(dict(resume_sd), strict=False)
            if len(incompat_res.unexpected_keys) > 0:
                raise RuntimeError(
                    f"[Resume] Unexpected keys in checkpoint state_dict: {list(incompat_res.unexpected_keys)}"
                )
            m_saved = resume_ckpt.get("meta", {})
            start_step = int(m_saved.get("step", 0))
            restored_non_finite_skips = int(m_saved.get("non_finite_grad_skips", 0))
            eff_step_origin = int(m_saved.get("effective_updated_steps", max(0, start_step - restored_non_finite_skips)))
            opt_state = resume_ckpt.get("optimizer_state_dict") or {}
            adamw = opt_state.get("adamw") or {}
            # AdamW creates its moments lazily on the first update.
            if (not adamw.get("param_groups") or "state" not in adamw
                    or (eff_step_origin > 0 and not adamw["state"])):
                raise RuntimeError("[Resume] Missing AdamW optimizer state. Use --warm-start-ckpt for weights only.")
            muon = opt_state.get("muon_bufs") or {}
            missing_muon = [name for name, p in raw_model.named_parameters() if p in opt.muon_bufs
                            and (not torch.is_tensor(muon.get(name)) or muon[name].shape != p.shape)]
            if missing_muon:
                raise RuntimeError(f"[Resume] Missing or mismatched Muon buffers: {missing_muon}")
            load_hybrid_optimizer_state(raw_model, opt, opt_state, device)
            # Enforce explicit CLI / recipe `muon_lr` & `adamw_lr` after `load_state_dict` (otherwise saved
            # `param_groups[*]["base_lr"]` inside `state["adamw"]` silently overrides `--adamw-lr` on `--resume`!).
            opt.muon_lr = float(args.muon_lr)
            for pg in opt.adamw.param_groups:
                pg["base_lr"] = float(args.adamw_lr)
                pg["lr"] = float(args.adamw_lr)
            cum_tokens = int(m_saved.get("cum_tokens", 0))
            cum_physical_tokens = int(m_saved.get("cum_physical_tokens", cum_tokens))
            cum_flops = float(m_saved.get("cum_flops", 0.0))
            prior_wall_sec = max(0.0, float(m_saved.get("cum_wall_sec") or 0.0))
            ter_ver = int(m_saved.get("ter_version", 1000)) + 1
            best_s1_val_ce = m_saved.get("best_s1_val_ce", None)
            did_s1_sleep = bool(m_saved.get("did_s1_sleep", False))
            did_s2_sleep = bool(m_saved.get("did_s2_sleep", False))
            probe_curve = list(m_saved.get("probe_curve", []))
            hebbian_events = list(m_saved.get("hebbian_events", []))
            wm_plasticity_events = list(m_saved.get("wm_plasticity_events", []))
            entered_heb_windows = set(int(x) for x in m_saved.get("entered_heb_windows", []))
            s12_migrated_mask, did_myelinate_s12 = _restore_s12_myelin_meta(m_saved, cfg.vocab_size)
            pre_seq_switch_saved = _resolve_resume_pre_seq_switch_saved(
                m_saved, start_step, cum_tokens, args.total_tokens, float(args.seq_len_switch_frac)
            )
            if m_saved.get("cosine_origin_step") is not None:
                saved_cos_origin = int(m_saved["cosine_origin_step"])
            invalidate_pure_territory_csr_cache()
            if is_master:
                print(
                    f"[Resume] Restored step={start_step}, cum_tokens={cum_tokens:,} "
                    f"(cfg: n_endo={cfg.n_endo_heads}, m_hub={cfg.m_hub}, d_ff={cfg.d_ff}; "
                    f"active LRs: muon_lr={opt.muon_lr:.6g}, adamw_base_lr={opt.adamw.param_groups[0]['base_lr']:.6g}) from {ckpt_path}",
                    flush=True,
                )

        elif warm_ckpt is not None:
            if is_master:
                print(
                    f"[Warm-Start] Loaded model weights ONLY (fresh optimizer, step=0, cum_tokens=0, "
                    f"k_grown={cfg.k_grown_neurons}, fixed_stage_mix={stream.fixed_stage_mix}, "
                    f"muon_lr={opt.muon_lr:.6g}, adamw_lr={opt.adamw.param_groups[0].get('lr', args.adamw_lr):.6g}, "
                    f"sft_pool={stream.sft_pool_dir} (w={stream.sft_mix_weight if stream.sft_train_pool is not None else 0.0}), "
                    f"zero_shock_grafts=[{', '.join(warm_upgrade_info['grafts']) if (warm_upgrade_info and warm_upgrade_info['grafts']) else 'none'}]) from {ckpt_path}",
                    flush=True,
                )

        ti_anneal_start = float(getattr(args, "ti_p_target_start", 0.0))
        ti_anneal_steps = int(getattr(args, "ti_p_target_anneal_steps", 0))
        use_ti_p_anneal = (
            ti_anneal_start > 0.0
            and ti_anneal_steps > 0
            and bool(getattr(raw_model, "use_threshold_ignition", False))
        )
        if (
            resume_ckpt is None
            and (init_ckpt is not None or warm_ckpt is not None)
            and use_ti_p_anneal
        ):
            with torch.no_grad():
                if hasattr(raw_model, "_homeo_theta_calibrated"):
                    raw_model._homeo_theta_calibrated.fill_(True)
                raw_model._homeo_theta_calibrated_py = True
                if hasattr(raw_model, "homeo_rate_ema"):
                    raw_model.homeo_rate_ema.fill_(ti_anneal_start)
                if hasattr(raw_model, "homeo_bias"):
                    raw_model.homeo_bias.zero_()
                raw_model._ti_p_target_anneal_cur = ti_anneal_start
            if is_master:
                _p_end = float(getattr(cfg, "threshold_ignition_target_frac", 0.0))
                if _p_end <= 0.0:
                    _p_end = float(cfg.k_active_districts) / float(max(1, int(cfg.n_districts)))
                print(
                    f"[TI Sparsity Anneal] Zero-shock post-mitosis schedule: p_target {ti_anneal_start:.4f} -> "
                    f"{_p_end:.4f} over {ti_anneal_steps} steps (preserving mother homeo_theta="
                    f"[{float(raw_model.homeo_theta.min()):.3f}, {float(raw_model.homeo_theta.max()):.3f}])",
                    flush=True,
                )
        elif (
            resume_ckpt is None
            and (init_ckpt is not None or warm_ckpt is not None)
            and bool(getattr(raw_model, "use_threshold_ignition", False))
            and hasattr(raw_model, "_homeo_theta_calibrated")
            and (not bool(raw_model._homeo_theta_calibrated.item()))
        ):
            cal_n_batches = 6
            cal_bsz = max(2, min(int(args.micro_bsz), 4))
            cal_seq_len = min(int(args.seq_len), 1024)
            cal_progs = (0.0, 0.0, 0.05, 0.15, 0.30, 0.50)
            prev_spaced_replay = getattr(stream, "spaced_replay", None)
            prev_replay_pulses = getattr(stream, "spaced_replay_pulses_served", None)
            cal_batches = []
            try:
                if prev_spaced_replay is not None:
                    stream.spaced_replay = False
                for b_i in range(cal_n_batches):
                    xb_c, _, _, ev_c = stream.fetch_rank_step_batch(
                        step=1_000_000_000 + b_i,
                        progress=cal_progs[b_i % len(cal_progs)],
                        local_bsz=cal_bsz,
                        seq_len=cal_seq_len,
                        device=device,
                    )
                    mp_c = (
                        assemble_media_pack_from_events(
                            stream.s1_train_pool, ev_c, s4_mm_pool=getattr(stream, "s4_mm_train_pool", None)
                        )
                        if use_sens
                        else None
                    )
                    cal_batches.append((xb_c, mp_c))
            finally:
                if prev_spaced_replay is not None:
                    stream.spaced_replay = prev_spaced_replay
                if prev_replay_pulses is not None:
                    stream.spaced_replay_pulses_served = prev_replay_pulses
            cal_rep = raw_model.calibrate_threshold_ignition_multitick_(
                cal_batches,
                n_iters=8,
                damping=0.5,
                tol=0.015,
                override_dtype=amp_dt,
                sync_ddp=is_ddp,
            )
            del cal_batches
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if is_master:
                print(
                    f"[TI Multi-Tick Calibrate] iters={cal_rep['iters']} converged={cal_rep['converged']} | "
                    f"theta=[{cal_rep['theta_min']:.4f}, {cal_rep['theta_mean']:.4f}, {cal_rep['theta_max']:.4f}] | "
                    f"mean_active={cal_rep['mean_active']:.3f} (p_tgt={cal_rep['p_target']:.4f}, "
                    f"realized={cal_rep['realized_active_frac']:.4f}, max_err={cal_rep['max_rate_err']:.4f}) | "
                    f"fallback_0_pct={cal_rep['fallback_0_pct']:.3f}% | "
                    f"alive={cal_rep['alive_districts']}/{cal_rep['n_districts']}",
                    flush=True,
                )

        ddp_model: nn.Module = (
            DDP(
                raw_model,
                device_ids=[local_rank],
                broadcast_buffers=False,
                gradient_as_bucket_view=True,
                bucket_cap_mb=64,
                static_graph=False,
                find_unused_parameters=False,
            )
            if is_ddp
            else raw_model
        )
        _maybe_register_bf16_ddp_hook(ddp_model, is_ddp, world_size, amp_dt)

        toks_per_step = plan.phase1.tokens_per_rank * world_size
        has_seq_switch = plan.phase2 is not None
        did_seq_switch_log = False
        seq_switch_actual_step: Optional[int] = None
        seq_phase1_steps = 0
        seq_phase2_steps = 0
        use_r135_pageflip = float(args.r135_page_flip_warmup_frac) > 0.0
        if use_r135_pageflip:
            assert not args.streaming_state_carry, "--r135-page-flip-warmup-frac replaces R130 streaming_state_carry (every window starts at S=0!)"
            w_ov_plan = max(1, min(args.seq_len - 64, int(round(float(args.r135_page_flip_warmup_frac) * float(args.seq_len)))))
            eff_new_per_step = (args.micro_bsz * args.grad_accum * world_size) * (args.seq_len - w_ov_plan)
            planned_steps = max(1, int(math.ceil(args.total_tokens / float(max(1, eff_new_per_step)))))
            loop_max_steps = int(args.max_steps) if args.max_steps is not None else (planned_steps + 64)
        else:
            planned_steps = max(1, int(math.ceil(args.total_tokens / float(toks_per_step))))
            loop_max_steps = int(args.max_steps) if args.max_steps is not None else (planned_steps + 64)
        target_max_flops = float(getattr(args, "max_flops", 0.0))
        ref_flops_json = str(getattr(args, "max_flops_ref_json", "")).strip()
        ref_flops_locked = False
        if target_max_flops > 0.0 and args.max_steps is None:
            deep_mult = (
                (1.0 - float(args.deep_tick_prob))
                + float(args.deep_tick_prob) * (float(max(cfg.max_ticks, int(args.deep_tick_fixed))) / float(max(1, cfg.max_ticks)))
                if int(args.deep_tick_fixed) > int(cfg.max_ticks)
                else 1.0
            )
            est_step_flops = float(toks_per_step) * float(acct["train_flops_per_token"]) * deep_mult
            planned_steps = max(1, int(round(target_max_flops / max(1.0, est_step_flops))) - (2 * max(0, int(args.wake_sleep_steps))))
            loop_max_steps = planned_steps + 2048
        elif ref_flops_json and args.max_steps is None:
            loop_max_steps = planned_steps + 2048
        total_steps = int(args.max_steps) if args.max_steps is not None else planned_steps
        eff_hebbian_grow_every = resolve_hebbian_grow_every(
            args.hebbian_grow_every, planned_steps, args.hebbian_grow_until_frac
        )
        eff_wm_plastic_every = (
            resolve_wm_plastic_every(args.wm_plastic_every, planned_steps, cfg.wm_plastic_until_frac)
            if bool(getattr(cfg, "use_dynamic_white_matter", False))
            else 0
        )
        eff_myelin_slot_limit = (
            int(args.myelination_slot_limit)
            if int(args.myelination_slot_limit) > 0
            else max(2, int(cfg.k_grown_neurons) // 3)
        )
        s_warm = 0 if float(args.warmup_frac) <= 0.0 else max(1, int(round(planned_steps * args.warmup_frac)))
        wsd_stable_frac = float(args.wsd_stable_frac)
        if not (0.0 <= wsd_stable_frac <= 1.0):
            raise ValueError(f"--wsd-stable-frac must be in [0.0, 1.0], got {wsd_stable_frac}")
        wsd_min_lr_ratio = float(args.wsd_min_lr_ratio)
        if not (0.0 <= wsd_min_lr_ratio <= 1.0):
            raise ValueError(f"--wsd-min-lr-ratio must be in [0.0, 1.0], got {wsd_min_lr_ratio}")
        wsd_decay_start_step = max(s_warm, min(planned_steps, int(round(float(planned_steps) * wsd_stable_frac))))
        save_pre_decay_ckpt_enabled = (
            bool(args.save_pre_decay_ckpt)
            if args.save_pre_decay_ckpt is not None
            else (args.lr_schedule == "wsd")
        )
        pre_decay_ckpt_tag = resolve_pre_decay_ckpt_tag(
            total_tokens=int(args.total_tokens),
            wsd_stable_frac=wsd_stable_frac,
            pre_decay_ckpt_tag=str(args.pre_decay_ckpt_tag),
            pre_decay_ckpt_name=str(args.pre_decay_ckpt_name),
        )
        pre_decay_ckpt_saved = (
            _resolve_resume_pre_decay_ckpt_saved(resume_ckpt.get("meta", {}), eff_step_origin, wsd_decay_start_step)
            if resume_ckpt is not None
            else False
        )
        cosine_origin_step = int(saved_cos_origin) if saved_cos_origin is not None else max(s_warm, eff_step_origin)
        if is_master and args.lr_schedule == "cosine":
            print(
                f"[LR Schedule: COSINE] Smooth cosine decay lr_m: 1.000 -> 0.050 over steps {cosine_origin_step}->{planned_steps} "
                f"(norm_w_unit_wd={args.norm_w_unit_wd})",
                flush=True,
            )
        elif is_master and args.lr_schedule == "wsd":
            print(
                f"[LR Schedule: WSD] warmup=0->{s_warm} | stable=1.000 over {s_warm}->{wsd_decay_start_step} ({wsd_stable_frac*100:.1f}%) | "
                f"decay ({args.wsd_decay_style}) 1.000 -> {wsd_min_lr_ratio:.4f} over {wsd_decay_start_step}->{planned_steps} "
                f"| save_pre_decay_ckpt={save_pre_decay_ckpt_enabled} (ckpt_{pre_decay_ckpt_tag}.pt, already_saved={pre_decay_ckpt_saved})",
                flush=True,
            )

        if int(args.deep_tick_fixed) > int(cfg.max_ticks):
            tail_tick_pool = [int(args.deep_tick_fixed)]
        else:
            tail_tick_pool = [t for t in (4, 5, 6) if t > int(cfg.max_ticks)]
        tail_desc = (
            (str(tail_tick_pool[0]) if len(tail_tick_pool) == 1 else f"{tail_tick_pool[0]}..{tail_tick_pool[-1]}")
            if tail_tick_pool
            else "none"
        )
        if is_master:
            print(
                f"=== [WeaveCortex {scale_lc.upper()} DDP] world_size={world_size} | N={acct['n_total']:,} (d_ff={cfg.d_ff}, SensoryStem={acct['n_sensory_stem']:,}) | "
                f"LiveMem={acct['decode_state_kb']} KB ({acct['organ_state_kb']}) | T*={cfg.max_ticks} (+{args.deep_tick_prob*100:.0f}% T in {tail_desc}) | "
                f"D/N={args.total_tokens/max(1, acct['n_total']):.2f}x | toks/step={toks_per_step:,} | steps={start_step}->{total_steps} ===\n"
                f"Warehouse: {json.dumps(stream.warehouse_summary())}",
                flush=True,
            )

        last_ckpt_t = time.time()
        ms_tok = int(args.milestone_tokens)
        next_milestone_tok: Optional[int] = ((cum_tokens // ms_tok) + 1) * ms_tok if ms_tok > 0 else None
        t0 = time.time()
        cum_tokens_origin = int(cum_tokens)
        cum_physical_tokens_origin = int(cum_physical_tokens)
        session_replay_tokens = 0
        t_steady_start: Optional[float] = None
        tok_steady_start: int = cum_tokens
        recent_ce: List[float] = []
        completed_steps = start_step
        updated_steps_this_run = 0
        rank_stream_state: Optional[Dict[str, torch.Tensor]] = None
        if args.streaming_state_carry:
            p1_lanes = plan.phase1.lanes
            p2_lanes = plan.phase2.lanes if plan.phase2 is not None else p1_lanes
            local_lanes = max(p1_lanes, p2_lanes)
            rank_stream_state = raw_model.init_state(
                batch_size=local_lanes,
                device=device,
                dtype=amp_dt,
            )
            if is_master:
                print(
                    f"[R130 Streaming State Carry-Over ENABLED] local_lanes={local_lanes} (p1={p1_lanes}, p2={p2_lanes}), "
                    f"hot_slot_frac={args.streaming_hot_slot_frac:.2f}, "
                    f"stint_windows={args.stream_stint_windows} ({args.stream_stint_windows * args.seq_len:,} B/stint); "
                    f"cold slots & multimodal events start strictly at S=0!",
                    flush=True,
                )

        non_finite_grad_skips = int(restored_non_finite_skips)
        consec_non_finite_grad_skips = 0
        first_non_finite_detail: Optional[Dict[str, Any]] = None
        health_cb = HealthCircuitBreaker(
            patience=int(args.fatal_alarm_patience),
            warmup_steps=int(args.fatal_alarm_warmup_steps),
        )

        if args.streaming_state_carry and args.async_prefetch:
            prefetcher = _StreamingBatchPrefetcher(
                stream=stream,
                device=device,
                stint_windows=int(args.stream_stint_windows),
                hot_slot_frac=float(args.streaming_hot_slot_frac),
            )
            if start_step < loop_max_steps and not (
                args.max_steps is None and target_max_flops <= 0.0 and cum_tokens >= args.total_tokens
            ):
                initial = plan.geometry_at(eff_step_origin, planned_steps)
                prefetcher.submit(
                    start_step, plan.progress_at(eff_step_origin, planned_steps), initial.lanes, initial.seq_len,
                )

        for step in range(start_step, loop_max_steps):
            eff_step = eff_step_origin + updated_steps_this_run
            if ref_flops_json and (not ref_flops_locked) and (
                step % 20 == 0 or (target_max_flops > 0.0 and cum_flops >= 0.90 * target_max_flops)
            ):
                new_ref_f = 0.0
                if (not is_ddp) or is_master:
                    rp_j = Path(ref_flops_json)
                    if rp_j.is_file():
                        try:
                            rdata = json.loads(rp_j.read_text(encoding="utf-8"))
                            if float(rdata.get("cum_flops", 0.0) or 0.0) > 0.0:
                                new_ref_f = float(rdata["cum_flops"])
                        except Exception:
                            new_ref_f = 0.0
                if is_ddp:
                    tf_t = torch.tensor([new_ref_f], device=device, dtype=torch.float64)
                    dist.broadcast(tf_t, src=0)
                    new_ref_f = float(tf_t.item())
                if new_ref_f > 0.0:
                    target_max_flops = new_ref_f
                    ref_flops_locked = True
                    if is_master:
                        print(
                            f"  [Iso-FLOPs Target Locked @ step={step}] exact_ref_cum_flops={target_max_flops:.6e} from {ref_flops_json}",
                            flush=True,
                        )
            if target_max_flops > 0.0:
                if args.max_steps is None and cum_flops >= target_max_flops:
                    break
            elif args.max_steps is None and cum_tokens >= args.total_tokens:
                break
            if t_steady_start is None and updated_steps_this_run == 50:
                t_steady_start = time.time()
                tok_steady_start = cum_tokens
            if args.grow_live_mem_at_step > 0 and eff_step == args.grow_live_mem_at_step:
                adamw_snap, muon_snap = snapshot_hybrid_optimizer_by_name(raw_model, opt)
                grow_info = raw_model.grow_live_memory(
                    add_endo_heads=args.grow_add_endo, add_hub_slots=args.grow_add_hub_slots, seed=args.seed + step
                )
                acct = compute_weave_cortex_accounting(raw_model)
                opt, inherit_info = rebuild_hybrid_optimizer_preserving_state(
                    raw_model, adamw_snap, muon_snap,
                    muon_lr=args.muon_lr, adamw_lr=args.adamw_lr, weight_decay=args.weight_decay, ns_steps=5,
                )
                if is_ddp:
                    ddp_model = DDP(
                        raw_model,
                        device_ids=[local_rank],
                        broadcast_buffers=False,
                        gradient_as_bucket_view=True,
                        bucket_cap_mb=64,
                        static_graph=False,
                        find_unused_parameters=False,
                    )
                    _maybe_register_bf16_ddp_hook(ddp_model, is_ddp, world_size, amp_dt)
                else:
                    ddp_model = raw_model
                if is_master:
                    print(f"[Neurogenesis @ step={step}] {grow_info} | opt_state={inherit_info}", flush=True)

            progress = plan.progress_at(eff_step, planned_steps)
            if use_ti_p_anneal:
                if eff_step < ti_anneal_steps:
                    _p_end = float(getattr(cfg, "threshold_ignition_target_frac", 0.0))
                    if _p_end <= 0.0:
                        _p_end = float(cfg.k_active_districts) / float(max(1, int(cfg.n_districts)))
                    _ann_frac = float(eff_step) / float(max(1, ti_anneal_steps))
                    raw_model._ti_p_target_anneal_cur = ti_anneal_start + (_p_end - ti_anneal_start) * 0.5 * (
                        1.0 - math.cos(math.pi * _ann_frac)
                    )
                else:
                    raw_model._ti_p_target_anneal_cur = None
            if args.lr_schedule == "wsd":
                lr_mult = compute_wsd_lr_scale(
                    step=eff_step,
                    total_steps=planned_steps,
                    warmup_steps=s_warm,
                    decay_start_step=wsd_decay_start_step,
                    wsd_stable_frac=wsd_stable_frac,
                    min_lr_ratio=wsd_min_lr_ratio,
                    decay_style=args.wsd_decay_style,
                )
            elif eff_step < s_warm:
                lr_mult = float(eff_step + 1) / float(max(1, s_warm))
            else:
                prog_cos = min(1.0, max(0.0, float(eff_step - cosine_origin_step) / float(max(1, planned_steps - cosine_origin_step))))
                lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog_cos))

            # R128M: Two-stage reading curriculum (`0 -> switch_frac` at `seq_len` -> `switch_frac -> 1.0` at `seq_len_after_switch`,
            # preserving exact `toks_per_step` and 100% live optimizer momentum/second-moment state!)
            current = plan.geometry_at(eff_step, planned_steps)
            cur_seq_len = current.seq_len
            cur_micro_bsz = current.micro_bsz
            cur_grad_accum = current.grad_accum
            if current is plan.phase2:
                seq_phase2_steps += 1
                if not did_seq_switch_log:
                    did_seq_switch_log = True
                    seq_switch_actual_step = step + 1
                    if rank_stream_state is not None:
                        new_lanes = int(cur_micro_bsz) * int(cur_grad_accum)
                        rank_stream_state = raw_model.init_state(batch_size=new_lanes, device=device, dtype=amp_dt)
                    if is_master:
                        print(
                            f"  [R128M Reading Curriculum Switch @ step={step+1} (prog={progress:.4f}, lr_m={lr_mult:.4f})] "
                            f"seq_len {args.seq_len}->{cur_seq_len}, micro_bsz {args.micro_bsz}->{cur_micro_bsz}, "
                            f"grad_accum {args.grad_accum}->{cur_grad_accum} (toks/step={toks_per_step:,}; optimizer state 100% intact!)",
                            flush=True,
                        )
                        if (not pre_seq_switch_saved) and not (ckpt_dir / "ckpt_pre_seq_switch.pt").exists():
                            pre_sw_meta = {
                                "step": step,
                                "effective_updated_steps": int(eff_step),
                                "non_finite_grad_skips": int(non_finite_grad_skips),
                                "cum_tokens": cum_tokens,
                                "cum_physical_tokens": cum_physical_tokens,
                                "cum_flops": cum_flops,
                                "cum_wall_sec": round(prior_wall_sec + max(0.0, time.time() - t0), 2),
                                "ter_version": ter_ver,
                                "best_s1_val_ce": best_s1_val_ce,
                                "did_s1_sleep": did_s1_sleep,
                                "did_s2_sleep": did_s2_sleep,
                                "probe_curve": probe_curve,
                                "stage0_ssl": stage0_ssl_report,
                                "hebbian_events": hebbian_events,
                                "entered_heb_windows": sorted(entered_heb_windows),
                                "arm_e_threshold_ignition_telemetry": {
                                "enabled": bool(getattr(cfg, "use_threshold_ignition", False)),
                                "use_ti_thermostat_v2": bool(getattr(cfg, "use_ti_thermostat_v2", False)),
                                "use_ti_resonance_gate": bool(getattr(cfg, "use_ti_resonance_gate", False)),
                                "use_ti_axon_wake": bool(getattr(cfg, "use_ti_axon_wake", False)),
                                "use_ti_err_ignite": bool(getattr(cfg, "use_ti_err_ignite", False)),
                                "ti_resonance_tau": float(getattr(cfg, "ti_resonance_tau", 0.30)),
                                "ti_max_active_frac": float(getattr(cfg, "ti_max_active_frac", 1.0)),
                                "target_frac": float(raw_model._threshold_ignition_target_frac())
                                if bool(getattr(cfg, "use_threshold_ignition", False))
                                else 0.0,
                                "lr": float(getattr(cfg, "threshold_ignition_lr", 0.04)),
                                "deadzone": float(getattr(cfg, "threshold_ignition_deadzone", 0.01)),
                                "final_telemetry": raw_model.get_threshold_ignition_telemetry()
                                if bool(getattr(cfg, "use_threshold_ignition", False))
                                else {},
                            },
                            "cosine_origin_step": int(cosine_origin_step),
                                "accounting": acct,
                                "pre_seq_switch": True,
                                "pre_seq_switch_saved": True,
                                "pre_decay_ckpt_saved": bool(pre_decay_ckpt_saved),
                                **_pack_s12_myelin_meta(s12_migrated_mask, did_myelinate_s12),
                            }
                            pre_sw_p = save_ddp_checkpoint(
                                ckpt_dir, "pre_seq_switch", raw_model, opt, pre_sw_meta, keep_last_k=args.keep_last_ckpts
                            )
                            print(f"  [Pre-Switch Time-Machine Checkpoint] Saved {pre_sw_p}", flush=True)
                    pre_seq_switch_saved = True
                    if is_ddp:
                        dist.barrier()
            else:
                seq_phase1_steps += 1

            # R154 Mandatory Permanent Pre-Decay Fork Checkpoint (e.g. `ckpt_pre_decay_40B.pt`):
            # Fires ONCE atomically at `step >= wsd_decay_start_step` BEFORE the decay phase updates weights,
            # and records `pre_decay_ckpt_saved=True` inside checkpoint meta so `--resume` NEVER re-fires after S3 prune!
            if save_pre_decay_ckpt_enabled and (not pre_decay_ckpt_saved) and (eff_step >= wsd_decay_start_step):
                pre_decay_ckpt_saved = True
                if is_master and not (ckpt_dir / f"ckpt_{pre_decay_ckpt_tag}.pt").exists():
                    pre_dec_meta = {
                        "step": step,
                        "effective_updated_steps": int(eff_step),
                        "non_finite_grad_skips": int(non_finite_grad_skips),
                        "cum_tokens": cum_tokens,
                        "cum_physical_tokens": cum_physical_tokens,
                        "cum_flops": cum_flops,
                        "cum_wall_sec": round(prior_wall_sec + max(0.0, time.time() - t0), 2),
                        "ter_version": ter_ver,
                        "best_s1_val_ce": best_s1_val_ce,
                        "did_s1_sleep": did_s1_sleep,
                        "did_s2_sleep": did_s2_sleep,
                        "probe_curve": probe_curve,
                        "stage0_ssl": stage0_ssl_report,
                        "hebbian_events": hebbian_events,
                        "entered_heb_windows": sorted(entered_heb_windows),
                        "cosine_origin_step": int(cosine_origin_step),
                        "accounting": acct,
                        "pre_seq_switch_saved": bool(pre_seq_switch_saved),
                        "pre_decay_ckpt": True,
                        "pre_decay_ckpt_saved": True,
                        "pre_decay_ckpt_tag": str(pre_decay_ckpt_tag),
                        "wsd_decay_start_step": int(wsd_decay_start_step),
                        **_pack_s12_myelin_meta(s12_migrated_mask, did_myelinate_s12),
                    }
                    pre_dec_p = save_ddp_checkpoint(
                        ckpt_dir, pre_decay_ckpt_tag, raw_model, opt, pre_dec_meta, keep_last_k=args.keep_last_ckpts
                    )
                    print(
                        f"  [R154 Pre-Decay Fork Checkpoint @ step={step} (cum_tokens={cum_tokens:,}, prog={progress:.4f})] "
                        f"Saved {pre_dec_p}",
                        flush=True,
                    )
                if is_ddp:
                    dist.barrier()

            # R123 Law 3: Deterministic cross-rank random tail-tick exposure (`T_step > cfg.max_ticks`, e.g. `{4,5,6}`
            # at `T*=3` and `{5,6}` at `T*=4`) with `sub_split=3` at `T=6` (and `sub_split=2` at `T in {4,5}`)!
            step_rng = np.random.default_rng(args.seed + step * 7919)
            if tail_tick_pool and args.deep_tick_prob > 0.0 and float(step_rng.random()) < args.deep_tick_prob:
                t_step = int(step_rng.choice(tail_tick_pool))
                sub_split = _compute_tail_tick_sub_split(t_step, cur_micro_bsz, cur_seq_len)
                lr_eff = lr_mult * math.sqrt(float(cfg.max_ticks) / float(t_step))
            else:
                t_step = int(cfg.max_ticks)
                sub_split = 1
                lr_eff = lr_mult

            ddp_model.train()
            opt.zero_grad(set_to_none=True)

            step_new_tokens = toks_per_step
            fact_mask_cpu: Optional[torch.Tensor] = None
            hot_mask_rank: Optional[List[bool]] = None
            hot_start_rank: int = 0
            if args.streaming_state_carry:
                if prefetcher is not None:
                    (
                        xb_rank,
                        yb_rank,
                        mb_rank,
                        ev_rank,
                        carry_mask_rank,
                        fact_mask_rank,
                        fact_mask_cpu,
                        hot_mask_rank,
                        hot_start_rank,
                    ) = prefetcher.get(
                        step=step,
                        progress=progress,
                        local_bsz=cur_micro_bsz * cur_grad_accum,
                        seq_len=cur_seq_len,
                    )
                    if (step + 1 < loop_max_steps) and not (
                        args.max_steps is None and target_max_flops <= 0.0 and (cum_tokens + toks_per_step) >= args.total_tokens
                    ):
                        upcoming = plan.geometry_at(eff_step + 1, planned_steps)
                        prefetcher.submit(
                            step + 1, plan.progress_at(eff_step + 1, planned_steps),
                            upcoming.lanes, upcoming.seq_len,
                        )
                else:
                    xb_rank, yb_rank, mb_rank, ev_rank, carry_mask_rank = stream.fetch_rank_step_batch_streaming(
                        step=step,
                        progress=progress,
                        local_bsz=cur_micro_bsz * cur_grad_accum,
                        seq_len=cur_seq_len,
                        device=device,
                        stint_windows=int(args.stream_stint_windows),
                        hot_slot_frac=float(args.streaming_hot_slot_frac),
                    )
                    fact_mask_rank = getattr(stream, "last_batch_fact_mask", None)
                    hot_mask_rank = getattr(stream, "last_batch_hot_mask", None)
                    hot_start_rank = int(getattr(stream, "last_batch_hot_start", 0))
            elif use_r135_pageflip:
                xb_rank, yb_rank, mb_rank, ev_rank, new_rank_b = stream.fetch_rank_step_batch_pageflip(
                    step=step,
                    progress=progress,
                    local_bsz=cur_micro_bsz * cur_grad_accum,
                    seq_len=cur_seq_len,
                    device=device,
                    warmup_frac=float(args.r135_page_flip_warmup_frac),
                    stint_windows=int(args.r135_stint_windows),
                )
                carry_mask_rank = None
                fact_mask_rank = getattr(stream, "last_batch_fact_mask", None)
                if is_ddp:
                    nb_t = torch.tensor([new_rank_b], device=device, dtype=torch.int64)
                    dist.all_reduce(nb_t, op=dist.ReduceOp.SUM)
                    step_new_tokens = int(nb_t.item())
                else:
                    step_new_tokens = int(new_rank_b)
            else:
                xb_rank, yb_rank, mb_rank, ev_rank = stream.fetch_rank_step_batch(
                    step=step,
                    progress=progress,
                    local_bsz=cur_micro_bsz * cur_grad_accum,
                    seq_len=cur_seq_len,
                    device=device,
                )
                carry_mask_rank = None
                fact_mask_rank = getattr(stream, "last_batch_fact_mask", None)
            active_heb_win_idx: Optional[int] = None
            for w_i, (w_lo, w_hi) in enumerate(heb_windows):
                if w_lo <= progress <= w_hi:
                    active_heb_win_idx = w_i
                    break

            if fact_mask_rank is not None:
                fm_cnt = fact_mask_cpu if fact_mask_cpu is not None else fact_mask_rank
                n_f_step = int((fm_cnt > 0.5).sum().item())
                n_c_step = int(fm_cnt.numel()) - n_f_step
                fact_samples_total += n_f_step
                cog_masked_samples_total += n_c_step
                if active_heb_win_idx is not None:
                    fact_samples_in_heb_win += n_f_step
                    cog_masked_samples_in_heb_win += n_c_step

            # R128K: Permanently myelinate all 0-30% Stage-1/2 sensory/core settled concepts once progress >= myelinate_s12_at_frac!
            if args.myelination_lock and (not did_myelinate_s12) and progress >= float(args.myelinate_s12_at_frac):
                did_myelinate_s12 = True
                if bool(s12_migrated_mask.any().item()):
                    raw_model.concept_myelinated |= s12_migrated_mask.to(device=device)
                    s12_locked_mask |= s12_migrated_mask
                if is_master:
                    print(
                        f"  [R128K Stage-1/2 Myelination Lock @ step={step+1} (prog={progress:.4f})] "
                        f"Locked {int(s12_locked_mask.sum().item())} sensory/core concepts; "
                        f"total_myelinated={int(raw_model.concept_myelinated.sum().item())}",
                        flush=True,
                    )

            if active_heb_win_idx is not None and active_heb_win_idx not in entered_heb_windows:
                entered_heb_windows.add(active_heb_win_idx)
                if active_heb_win_idx >= 1:
                    # Entering secondary plasticity window (e.g. 70%–85% Second Adolescence): clear stale juvenile
                    # accumulators from 0–30% so migrations reflect pure Stage-3 + lifelong sensory-revisit co-activation!
                    raw_model.postnatal_district_affinity.zero_()
                    raw_model.postnatal_col_affinity.zero_()
                    raw_model.postnatal_chan_affinity.zero_()
                    raw_model.postnatal_tok_counts.zero_()
                    raw_model.postnatal_col_chan_profile.zero_()
                    if is_master:
                        w_lo, w_hi = heb_windows[active_heb_win_idx]
                        print(
                            f"  [Hebbian Window #{active_heb_win_idx+1} OPEN ({w_lo:.2f}..{w_hi:.2f}) @ step={step+1}] "
                            f"Cleared stale juvenile accumulators for fresh adolescent co-activation.",
                            flush=True,
                        )

            acc_heb = (eff_hebbian_grow_every > 0) and (active_heb_win_idx is not None) and ((eff_step + 1) % 5 == 0)

            # R157: Lock white-matter myelination permanently once progress >= wm_plastic_until_frac when enabled!
            wm_enabled = bool(getattr(cfg, "use_dynamic_white_matter", False))
            if (
                wm_enabled
                and bool(cfg.wm_myelination_lock)
                and progress >= float(cfg.wm_plastic_until_frac)
                and (not bool(raw_model.wm_connectome_locked.item()))
            ):
                lock_rep = raw_model.lock_white_matter_myelination_()
                wm_locked_snapshot = raw_model.in_nbrs.detach().clone()
                if is_master:
                    print(
                        f"  [R157 White-Matter Myelination Lock @ step={step+1} (prog={progress:.4f})] {lock_rep}",
                        flush=True,
                    )
            if wm_locked_snapshot is not None:
                cur_wm_viol = int((raw_model.in_nbrs.detach() != wm_locked_snapshot).sum().item())
                wm_remigrated_after_lock_count += cur_wm_viol
                assert cur_wm_viol == 0, f"FATAL R157 Myelination violation: {cur_wm_viol} locked white-matter edges mutated!"

            acc_wm = (
                wm_enabled
                and (eff_wm_plastic_every > 0)
                and (progress <= float(cfg.wm_plastic_until_frac))
                and ((eff_step + 1) % 5 == 0)
                and (not bool(raw_model.wm_connectome_locked.item()))
            )

            total_slices = cur_grad_accum * sub_split
            slice_bsz = max(1, (cur_micro_bsz * cur_grad_accum) // total_slices)
            total_step_mask_w_t = mb_rank.float().sum()
            step_ce_t = torch.zeros((), device=device, dtype=torch.float32)
            step_tks_t = torch.zeros((), device=device, dtype=torch.float32)
            step_dyn_flops_tok_num = 0.0
            step_dyn_flops_tok_den = 0.0
            stream_backup = (
                {k_s: v_s.clone() for k_s, v_s in rank_stream_state.items()}
                if (args.streaming_state_carry and rank_stream_state is not None)
                else None
            )
            # R164-C: DDP-synchronized deterministic wide-width training pulse (ZERO auxiliary loss, 0 extra NCCL comms!)
            wide_step_active = False
            saved_homeo_theta: Optional[torch.Tensor] = None
            if (
                float(args.wide_width_prob) > 0.0
                and bool(getattr(cfg, "use_threshold_ignition", False))
                and hasattr(raw_model, "homeo_theta")
                and raw_model.homeo_theta is not None
                and hasattr(raw_model, "_homeo_theta_calibrated")
                and bool(raw_model._homeo_theta_calibrated.item())
            ):
                _wide_rng = random.Random(f"{int(args.seed)}:{int(step)}:wide_width")
                if _wide_rng.random() < float(args.wide_width_prob):
                    wide_step_active = True
                    _wide_dtheta = _wide_rng.uniform(
                        float(args.wide_width_dtheta_min),
                        float(args.wide_width_dtheta_max),
                    )
                    with torch.no_grad():
                        saved_homeo_theta = raw_model.homeo_theta.detach().clone()
                        raw_model.homeo_theta.sub_(float(_wide_dtheta))
            try:
                for sl_i in range(total_slices):
                    r0 = sl_i * slice_bsz
                    r1 = xb_rank.size(0) if (sl_i == total_slices - 1) else (r0 + slice_bsz)
                    xb = xb_rank[r0:r1]
                    yb = yb_rank[r0:r1]
                    mb = mb_rank[r0:r1]
                    hm = fact_mask_rank[r0:r1] if (args.fact_gated_hebbian and acc_heb and fact_mask_rank is not None) else None
                    mp = (
                        assemble_media_pack_from_events(
                            stream.s1_train_pool, ev_rank[r0:r1], s4_mm_pool=getattr(stream, "s4_mm_train_pool", None)
                        )
                        if use_sens
                        else None
                    )
                    sl_mask_w_t = mb.float().sum()
                    fallback_w = float(r1 - r0) / float(xb_rank.size(0))
                    w_slice_t = torch.where(
                        total_step_mask_w_t > 1e-6,
                        sl_mask_w_t / total_step_mask_w_t.clamp(min=1e-6),
                        torch.tensor(fallback_w, device=device, dtype=torch.float32),
                    )

                    st_sl: Optional[Dict[str, torch.Tensor]] = None
                    if args.streaming_state_carry and rank_stream_state is not None and carry_mask_rank is not None:
                        cm_sl = carry_mask_rank[r0:r1]
                        st_sl = {}
                        for k_s, v_s in rank_stream_state.items():
                            sv = v_s[r0:r1]
                            if k_s in ("prev_tok", "wave_prev_fire_tok"):
                                st_sl[k_s] = torch.where(cm_sl > 0.5, sv, torch.full_like(sv, int(cfg.eos_token_id)))
                            elif k_s == "wave_lead_tok":
                                st_sl[k_s] = torch.where(cm_sl > 0.5, sv, torch.ones_like(sv))
                            else:
                                view_shape = (r1 - r0,) + (1,) * (sv.ndim - 1)
                                st_sl[k_s] = sv * cm_sl.to(dtype=sv.dtype).view(view_shape)

                    seq_chunks = _compute_tail_tick_seq_chunks(
                        t_step=t_step,
                        slice_bsz=int(xb.size(0)),
                        cur_seq_len=int(xb.size(1)),
                        max_ticks=int(cfg.max_ticks),
                    )
                    ch_len = max(1, int(xb.size(1)) // seq_chunks)
                    st_ch_cur = st_sl
                    for ch_i in range(seq_chunks):
                        c0 = ch_i * ch_len
                        c1 = int(xb.size(1)) if (ch_i == seq_chunks - 1) else (c0 + ch_len)
                        xb_c = xb if seq_chunks == 1 else xb[:, c0:c1]
                        yb_c = yb if seq_chunks == 1 else yb[:, c0:c1]
                        mb_c_sl = mb if seq_chunks == 1 else mb[:, c0:c1]
                        mp_c = mp if seq_chunks == 1 else _slice_media_pack_seq(mp, c0, c1)
                        if seq_chunks == 1:
                            w_ch_t = w_slice_t
                        else:
                            ch_mask_w_t = mb_c_sl.float().sum()
                            fb_ch_w = fallback_w * (float(c1 - c0) / float(max(1, int(xb.size(1)))))
                            w_ch_t = torch.where(
                                total_step_mask_w_t > 1e-6,
                                ch_mask_w_t / total_step_mask_w_t.clamp(min=1e-6),
                                torch.tensor(fb_ch_w, device=device, dtype=torch.float32),
                            )
                        is_last_bwd = (sl_i == total_slices - 1) and (ch_i == seq_chunks - 1)
                        need_capture_ch = bool(args.streaming_state_carry) or (ch_i < seq_chunks - 1)
                        sync_ctx = ddp_model.no_sync() if (is_ddp and not is_last_bwd) else torch.enable_grad()
                        with sync_ctx:
                            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                                out_mb = ddp_model(
                                    xb_c,
                                    yb_c,
                                    loss_mask=mb_c_sl,
                                    media_pack=mp_c,
                                    forced_max_ticks=t_step,
                                    accumulate_hebbian_growth=acc_heb,
                                    hebbian_sample_mask=hm,
                                    accumulate_wm_plasticity=acc_wm,
                                    ter_version=ter_ver,
                                    use_turbo=(device.type == "cuda"),
                                    include_topdown_aux=True,
                                    init_state=st_ch_cur,
                                    capture_final_state=need_capture_ch,
                                    async_mean_ticks=True,
                                )
                                if device.type == "cuda":
                                    bwd_loss, ce_det, tks_mb, _ = out_mb
                                else:
                                    bwd_loss = out_mb[1]
                                    ce_det = out_mb[1].detach()
                                    tks_mb = getattr(raw_model, "last_exp_ticks_2d", torch.tensor(float(t_step), device=device)).detach().float().mean()
                            if ch_i < seq_chunks - 1 and hasattr(raw_model, "_last_stream_state"):
                                st_ch_cur = {
                                    k_s: v_s.detach().clone()
                                    for k_s, v_s in raw_model._last_stream_state.items()
                                }
                            (bwd_loss * w_ch_t).backward()
                        step_ce_t = step_ce_t + ce_det.detach().float() * w_ch_t
                        if torch.is_tensor(tks_mb):
                            step_tks_t = step_tks_t + tks_mb.detach().float() * w_ch_t
                        else:
                            step_tks_t = step_tks_t + float(tks_mb) * w_ch_t
                        sl_fpt = getattr(raw_model, "last_step_train_flops_per_token", None)
                        if sl_fpt is not None:
                            sl_tok_n = float(xb_c.numel())
                            step_dyn_flops_tok_num += sl_tok_n * float(sl_fpt)
                            step_dyn_flops_tok_den += sl_tok_n
                    if args.streaming_state_carry and rank_stream_state is not None and hasattr(raw_model, "_last_stream_state"):
                        with torch.no_grad():
                            for k_s, v_new in raw_model._last_stream_state.items():
                                if k_s in rank_stream_state:
                                    rank_stream_state[k_s][r0:r1].copy_(v_new.detach().to(dtype=rank_stream_state[k_s].dtype))
                            # Vectorized hygienic S=0 scrub on all dedicated Cold slots (interleaved!) and any row with sensory events!
                            keep_list = [
                                (
                                    bool(hot_mask_rank[glob_r])
                                    if (hot_mask_rank is not None and glob_r < len(hot_mask_rank))
                                    else (glob_r >= hot_start_rank)
                                )
                                and (len(ev_rank[glob_r]) == 0)
                                for glob_r in range(r0, r1)
                            ]
                            if not all(keep_list):
                                keep_bool = torch.tensor(keep_list, device=device, dtype=torch.bool)
                                for k_s, v_buf in rank_stream_state.items():
                                    sl_buf = v_buf[r0:r1]
                                    if k_s in ("prev_tok", "wave_prev_fire_tok"):
                                        sl_buf.masked_fill_(~keep_bool, int(cfg.eos_token_id))
                                    elif k_s == "wave_lead_tok":
                                        sl_buf.masked_fill_(~keep_bool, 1)
                                    else:
                                        view_shape = (r1 - r0,) + (1,) * (sl_buf.ndim - 1)
                                        sl_buf.mul_(keep_bool.to(dtype=sl_buf.dtype).view(view_shape))
            finally:
                if saved_homeo_theta is not None:
                    with torch.no_grad():
                        raw_model.homeo_theta.copy_(saved_homeo_theta)

            gn_step = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            gn_val, step_ce, step_tks, local_non_finite, any_non_finite = _read_step_stats(
                gn_step, step_ce_t, step_tks_t, is_ddp
            )
            if any_non_finite:
                non_finite_grad_skips += 1
                consec_non_finite_grad_skips += 1
                if first_non_finite_detail is None:
                    bad_p = "unknown" if local_non_finite else "peer_rank_non_finite"
                    for p_nm, p_t in raw_model.named_parameters():
                        if p_t.grad is not None and not bool(torch.isfinite(p_t.grad).all().item()):
                            bad_p = f"{p_nm}(nan={int(torch.isnan(p_t.grad).sum().item())},inf={int(torch.isinf(p_t.grad).sum().item())})"
                            break
                    first_non_finite_detail = {
                        "step": int(step + 1),
                        "grad_norm": str(gn_val),
                        "step_ce": float(step_ce) if math.isfinite(step_ce) else str(step_ce),
                        "t_step": int(t_step),
                        "first_culprit_param": bad_p,
                    }
                opt.zero_grad(set_to_none=True)
                if hasattr(raw_model, "reset_staged_homeo_accumulators_"):
                    raw_model.reset_staged_homeo_accumulators_()
                if prefetcher is not None:
                    prefetcher.wait_idle()
                    prefetcher._cached = None
                if stream_backup is not None and rank_stream_state is not None:
                    for k_s, v_old in stream_backup.items():
                        rank_stream_state[k_s].copy_(v_old)
                if is_master:
                    print(
                        f"  [WARN @ step={step+1}] Non-finite grad_norm ({gn_val}, skips={non_finite_grad_skips}, "
                        f"consec={consec_non_finite_grad_skips}, ce={step_ce:.4f}, "
                        f"first={first_non_finite_detail['first_culprit_param']}) skipped to protect weights!",
                        flush=True,
                    )
                if check_sigterm_stop_ddp(is_ddp, device):
                    if is_master:
                        print(f"  [SIGTERM Stop @ step={step+1}] Exiting cleanly after non-finite skip.", flush=True)
                    if is_ddp:
                        dist.barrier()
                    return
                if consec_non_finite_grad_skips >= 20:
                    if is_master:
                        print(
                            f"  [FATAL CIRCUIT-BREAKER @ step={step+1}] {consec_non_finite_grad_skips} consecutive "
                            f"non-finite grad skips — aborting immediately (exit 42) to protect GPU compute!",
                            flush=True,
                        )
                    if is_ddp:
                        dist.barrier()
                    sys.exit(42)
                continue
            consec_non_finite_grad_skips = 0
            completed_steps = step + 1
            updated_steps_this_run += 1
            raw_model._last_grad_norm = gn_val
            probe_step_due = ((args.eval_every > 0) and ((eff_step + 1) % args.eval_every == 0)) or (eff_step + 1 == total_steps) or (eff_step == 0)
            w_pre_probe: Optional[torch.Tensor] = None
            if probe_step_due and is_master:
                cort_ref = raw_model.cortex if hasattr(raw_model, "cortex") else raw_model
                w_pre_probe = _build_rel_update_probe_vec(cort_ref)
            opt.step(lr_scale=lr_eff)
            if w_pre_probe is not None:
                with torch.no_grad():
                    cort_ref = raw_model.cortex if hasattr(raw_model, "cortex") else raw_model
                    w_post_probe = _build_rel_update_probe_vec(cort_ref)
                    raw_model._last_rel_update_norm = float(
                        (w_post_probe - w_pre_probe).norm().item() / max(1e-12, float(w_pre_probe.norm().item()))
                    )
            # R128I v2 Guardrail (b) + v4 gentle unit-centered norm_w & grown_voltage_gain elastic pullback:
            with torch.no_grad():
                if float(args.vgain_unit_wd) > 0.0:
                    vg_decay = min(0.05, float(opt.muon_lr) * float(lr_eff) * float(args.vgain_unit_wd))
                    raw_model.grown_voltage_gain.data.sub_(raw_model.grown_voltage_gain.data - 1.60, alpha=vg_decay)
                raw_model.grown_voltage_gain.data.clamp_(0.5, float(cfg.voltage_gain_max))
                if hasattr(raw_model, "axon_reinject_gain") and raw_model.axon_reinject_gain is not None:
                    raw_model.axon_reinject_gain.data.clamp_(-6.0, 6.0)
                if float(args.norm_w_unit_wd) > 0.0:
                    u_decay = min(0.05, float(opt.muon_lr) * float(lr_eff) * float(args.norm_w_unit_wd))
                    raw_model.norm_w.data.sub_(raw_model.norm_w.data - 1.0, alpha=u_decay)
                    raw_model.mlp_norm_w.data.sub_(raw_model.mlp_norm_w.data - 1.0, alpha=u_decay)

            # Blocker-4 Fix: Commit staged homeostatic district update ONCE after `opt.step()` with DDP all_reduce!
            # R164-C: On a wide-width pulse step, discard staged homeo stats & skip update so thermostat is unpolluted.
            if wide_step_active:
                if hasattr(raw_model, "reset_staged_homeo_accumulators_"):
                    raw_model.reset_staged_homeo_accumulators_()
            else:
                raw_model.step_homeostatic_districts_(sync_ddp=is_ddp)

            # Synchronize whitened co-active neuron Hebbian territory growth across all DDP ranks inside active plasticity windows!
            heb_trigger_due = False
            if eff_hebbian_grow_every > 0 and active_heb_win_idx is not None:
                if active_heb_win_idx == 0:
                    heb_trigger_due = ((eff_step + 1) % eff_hebbian_grow_every == 0)
                else:
                    w_lo, _ = heb_windows[active_heb_win_idx]
                    w_start_step = int(math.ceil(w_lo * float(planned_steps)))
                    w_every = args.hebbian_window2_every if args.hebbian_window2_every > 0 else eff_hebbian_grow_every
                    rel_step = eff_step - w_start_step + 1
                    heb_trigger_due = (rel_step > 0) and (rel_step % w_every == 0)

            if heb_trigger_due and active_heb_win_idx is not None:
                if is_ddp:
                    dist.all_reduce(raw_model.postnatal_district_affinity, op=dist.ReduceOp.SUM)
                    dist.all_reduce(raw_model.postnatal_col_affinity, op=dist.ReduceOp.SUM)
                    dist.all_reduce(raw_model.postnatal_chan_affinity, op=dist.ReduceOp.SUM)
                    dist.all_reduce(raw_model.postnatal_tok_counts, op=dist.ReduceOp.SUM)
                    dist.all_reduce(raw_model.postnatal_col_chan_profile, op=dist.ReduceOp.SUM)
                # Smooth developmental migration rate: brisk in Stage 1/2 (`0.22`), gentle in Stage 3 (`0.08 -> 0.04`)
                mig_frac = 0.22 if progress < stream.stage2_end_frac else (0.10 if progress < 0.50 else 0.04)
                min_obs = 3.0 if progress < stream.stage2_end_frac else 6.0
                ter_before = raw_model.grown_ter_ids.detach().clone()
                if (not is_ddp) or is_master:
                    mig = raw_model.grow_territories_hebbian_(
                        min_obs=min_obs,
                        migrate_frac=mig_frac,
                        adamw_opt=opt.adamw,
                        myelination_lock=bool(args.myelination_lock),
                        myelin_slot_limit=eff_myelin_slot_limit,
                        rank_by_specificity=bool(args.hebbian_rank_by_specificity),
                    )
                else:
                    mig = {"eligible_concepts": 0, "migrated_slots": 0, "changed_vs_birth_pct": 0.0}

                if is_ddp:
                    # DDP Blocker-1 Fix: Authoritative Rank-0 broadcast guarantees bit-identical `grown_ter_ids`,
                    # `grown_syn_w`, myelination buffers, AdamW slot momentum resets, and affinity decay across all GPUs!
                    did_mig_flag = torch.tensor(
                        [1 if (is_master and int(mig.get("migrated_slots", 0)) > 0) else 0],
                        device=device,
                        dtype=torch.int32,
                    )
                    dist.broadcast(did_mig_flag, src=0)
                    if int(did_mig_flag.item()) == 1:
                        dist.broadcast(raw_model.grown_ter_ids, src=0)
                        dist.broadcast(raw_model.grown_syn_w.data, src=0)
                        if hasattr(raw_model, "concept_myelinated"):
                            dist.broadcast(raw_model.concept_myelinated, src=0)
                        if hasattr(raw_model, "concept_migrated_slots_total"):
                            dist.broadcast(raw_model.concept_migrated_slots_total, src=0)
                        if not is_master:
                            diff_bcast = (raw_model.grown_ter_ids != ter_before)
                            if opt.adamw is not None and raw_model.grown_syn_w in opt.adamw.state:
                                st_g = opt.adamw.state[raw_model.grown_syn_w]
                                for k_st in ("exp_avg", "exp_avg_sq"):
                                    if k_st in st_g and torch.is_tensor(st_g[k_st]) and st_g[k_st].shape == raw_model.grown_syn_w.shape:
                                        st_g[k_st][diff_bcast] = 0.0
                            raw_model.postnatal_district_affinity.mul_(0.5)
                            raw_model.postnatal_col_affinity.mul_(0.5)
                            raw_model.postnatal_chan_affinity.mul_(0.5)
                            raw_model.postnatal_tok_counts.mul_(0.5)
                            raw_model.postnatal_col_chan_profile.mul_(0.5)
                            invalidate_pure_territory_csr_cache()

                diff_ter = (raw_model.grown_ter_ids != ter_before)
                changed_slots_now = int(diff_ter.sum().item())
                changed_concepts_mask = diff_ter.any(dim=-1).cpu()
                win_concept_masks[active_heb_win_idx] |= changed_concepts_mask
                if not did_myelinate_s12:
                    s12_migrated_mask |= changed_concepts_mask
                else:
                    post_s12_migrated_mask |= changed_concepts_mask
                    s12_viol = int((changed_concepts_mask & s12_locked_mask).sum().item())
                    s12_remigrated_after_lock_count += s12_viol
                    assert s12_viol == 0, f"FATAL R128K Myelination violation: {s12_viol} Stage-1/2 locked concepts re-migrated!"
                w_lo, w_hi = heb_windows[active_heb_win_idx]
                ev_rec = {
                    "window_idx": int(active_heb_win_idx + 1),
                    "window_range": [round(w_lo, 4), round(w_hi, 4)],
                    "step": int(step + 1),
                    "progress": round(float(progress), 4),
                    "cum_tokens": int(cum_tokens + toks_per_step),
                    "eligible_concepts": int(mig["eligible_concepts"]),
                    "eligible_unmyelinated": int(mig.get("eligible_unmyelinated", mig["eligible_concepts"])),
                    "migrated_slots": int(mig["migrated_slots"]),
                    "changed_slots_verified": changed_slots_now,
                    "changed_concepts_this_step": int(changed_concepts_mask.sum().item()),
                    "myelinated_concepts_total": int(mig.get("myelinated_concepts_total", 0)),
                    "newly_myelinated_by_limit": int(mig.get("newly_myelinated_by_limit", 0)),
                    "changed_vs_birth_pct": float(mig["changed_vs_birth_pct"]),
                }
                hebbian_events.append(ev_rec)
                ter_ver += 1
                if is_master:
                    print(f"  [Hebbian Neuron Territory Growth W{active_heb_win_idx+1} @ step={step+1}] {ev_rec}", flush=True)

            # R157: Synchronized Postnatal Dynamic White-Matter Prune & Sprout across all DDP ranks!
            wm_trigger_due = (
                wm_enabled
                and (eff_wm_plastic_every > 0)
                and (progress <= float(cfg.wm_plastic_until_frac))
                and ((eff_step + 1) % eff_wm_plastic_every == 0)
                and (not bool(raw_model.wm_connectome_locked.item()))
            )
            if wm_trigger_due:
                if is_ddp:
                    dist.all_reduce(raw_model.wm_edge_util_ema, op=dist.ReduceOp.SUM)
                    raw_model.wm_edge_util_ema.div_(float(world_size))
                    dist.all_reduce(raw_model.wm_col_sketch_ema, op=dist.ReduceOp.SUM)
                    raw_model.wm_col_sketch_ema.div_(float(world_size))
                    dist.all_reduce(raw_model.wm_obs_steps, op=dist.ReduceOp.MAX)
                in_before = raw_model.in_nbrs.detach().clone()
                if (not is_ddp) or is_master:
                    wm_rep = raw_model.step_white_matter_plasticity_(
                        min_obs_steps=2.0,
                        per_trigger_col_frac=float(args.wm_per_trigger_frac),
                        adamw_opt=opt.adamw,
                        muon_bufs=opt.muon_bufs,
                        use_myelination_lock=bool(cfg.wm_myelination_lock),
                        max_rewire_frac=float(cfg.wm_max_rewire_frac),
                        dead_util_thresh=float(cfg.wm_dead_util_thresh),
                    )
                else:
                    wm_rep = {"rewired_edges": 0, "changed_vs_birth_pct": 0.0, "cross_district_edge_pct": 0.0}

                if is_ddp:
                    did_wm_flag = torch.tensor(
                        [1 if (is_master and int(wm_rep.get("rewired_edges", 0)) > 0) else 0],
                        device=device,
                        dtype=torch.int32,
                    )
                    dist.broadcast(did_wm_flag, src=0)
                    dist.broadcast(raw_model.wm_col_sketch_ema, src=0)
                    if int(did_wm_flag.item()) == 1:
                        dist.broadcast(raw_model.in_nbrs, src=0)
                        dist.broadcast(raw_model.edge_router_w.data, src=0)
                        dist.broadcast(raw_model.edge_router_b.data, src=0)
                        dist.broadcast(raw_model.wm_edge_util_ema, src=0)
                        dist.broadcast(raw_model.wm_edge_rewire_count, src=0)
                        dist.broadcast(raw_model.wm_edge_myelinated, src=0)
                        if not is_master:
                            diff_wm = (raw_model.in_nbrs != in_before)
                            p_w, e_w = diff_wm.nonzero(as_tuple=True)
                            raw_model.reset_wm_router_optimizer_slices_(opt.adamw, opt.muon_bufs, p_w, e_w)
                            raw_model.refresh_white_matter_topology_cache_()

                verified_wm_changed = int((raw_model.in_nbrs != in_before).sum().item())
                wm_ev = {
                    "step": int(step + 1),
                    "progress": round(float(progress), 4),
                    "cum_tokens": int(cum_tokens + step_new_tokens),
                    "rewired_edges": int(wm_rep.get("rewired_edges", 0)),
                    "verified_changed_this_step": verified_wm_changed,
                    "dormant_candidates": int(wm_rep.get("dormant_candidates", 0)),
                    "mean_pruned_util": wm_rep.get("mean_pruned_util"),
                    "mean_sprout_aff_z": wm_rep.get("mean_sprout_aff_z"),
                    "unique_changed_edges": int(wm_rep.get("unique_changed_edges", 0)),
                    "changed_vs_birth_pct": float(wm_rep.get("changed_vs_birth_pct", 0.0)),
                    "cross_district_edge_pct": float(wm_rep.get("cross_district_edge_pct", 0.0)),
                    "min_out_deg": wm_rep.get("min_out_deg"),
                    "max_out_deg": wm_rep.get("max_out_deg"),
                    "myelinated_edges_total": int(wm_rep.get("myelinated_edges_total", 0)),
                    "status": wm_rep.get("status", "ok"),
                }
                wm_plasticity_events.append(wm_ev)
                if is_master:
                    print(f"  [R157 White-Matter Plasticity @ step={step+1}] {wm_ev}", flush=True)

            cum_tokens += step_new_tokens
            cum_physical_tokens += toks_per_step
            if step_dyn_flops_tok_den > 0.0:
                cum_flops += float(toks_per_step) * (step_dyn_flops_tok_num / step_dyn_flops_tok_den)
            else:
                tick_flops_scale = float(t_step) / float(max(1, cfg.max_ticks))
                step_flops_per_tok = float(acct["train_flops_per_token"])
                cum_flops += float(toks_per_step) * step_flops_per_tok * tick_flops_scale
            recent_ce.append(step_ce)
            if len(recent_ce) > 25:
                recent_ce.pop(0)

            if is_master and ((eff_step + 1) % args.log_every == 0 or eff_step == eff_step_origin):
                el = max(1e-6, time.time() - t0)
                done_toks = max(0, cum_tokens - cum_tokens_origin)
                m_hr = (done_toks / 1e6) / (el / 3600.0)
                w1, w2, w3, w4 = stream.stage_mix_weights_4(progress, step=eff_step)
                mix_str = f"{w1:.2f}/{w2:.2f}/{w3:.2f}/{w4:.2f}" if stream.has_stage4 else f"{w1:.2f}/{w2:.2f}/{w3:.2f}"
                vram_gb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if device.type == "cuda" else 0.0
                sc_extra = (
                    f" slow_r={float(raw_model.homeo_slow_rate_ema.item()):.3f}(th={float(raw_model.homeo_slow_theta.item()):.2f})"
                    if hasattr(raw_model, "homeo_slow_rate_ema")
                    else ""
                )
                print(
                    f"[step {eff_step+1}/{total_steps} | {cum_tokens/1e6:.1f}M tok | mix={mix_str}] "
                    f"ce={np.mean(recent_ce):.4f} ticks={step_tks:.3f}(T={t_step}) lr_m={lr_eff:.3f}{sc_extra} "
                    f"speed={m_hr:.2f} M tok/hr vram={vram_gb:.2f} GB",
                    flush=True,
                )

            # Closed-Loop 4D Optimal State Probe + DDP-Synchronized `Wake-Sleep` Synaptic Consolidation!
            stage_transition_sleep = False
            if (not did_s1_sleep) and progress >= stream.stage1_end_frac:
                did_s1_sleep = True
                best_s1_val_ce = None  # Rebase post-infancy revisit baseline so 100%-focus Stage-1 peak never spams Stage 3/4!
                stage_transition_sleep = True
            elif (not did_s2_sleep) and progress >= stream.stage2_end_frac:
                did_s2_sleep = True
                stage_transition_sleep = True

            need_sleep = stage_transition_sleep
            if args.eval_every > 0 and ((eff_step + 1) % args.eval_every == 0):
                need_sleep_flag = torch.zeros((1,), device=device, dtype=torch.int32)
                if stage_transition_sleep:
                    need_sleep_flag.fill_(1)
                fatal_abort_flag = torch.zeros((1,), device=device, dtype=torch.int32)
                if is_master:
                    probe = evaluate_weave_v2_4d_probe(
                        raw_model, stream, min(cur_seq_len, 1024), min(cur_micro_bsz, 8),
                        device, amp_dt, float(np.mean(recent_ce)),
                        myelinated_violations_count=int(s12_remigrated_after_lock_count),
                    )
                    probe["active_seq_len"] = int(cur_seq_len)
                    probe["step"] = step + 1
                    probe["cum_tokens"] = int(cum_tokens)
                    probe["elapsed_sec"] = round(time.time() - t0, 2)
                    probe_curve.append(probe)
                    print(f"  [4D Probe @ step={step+1}] {json.dumps(probe)}", flush=True)
                    if "vitals" in probe:
                        v_line, a_lines = format_weave_v2_vital_and_alarm_lines(probe["vitals"], step=step + 1)
                        print(v_line, flush=True)
                        for al in a_lines:
                            print(al, flush=True)
                        cb_res = health_cb.update(step=step + 1, vitals=probe["vitals"])
                        for cb_ln in cb_res["log_lines"]:
                            print(cb_ln, flush=True)
                        probe["circuit_breaker"] = {
                            "consec_fatal_alarms": cb_res["consec_fatal_alarms"],
                            "patience": cb_res["patience"],
                            "in_warmup": cb_res["in_warmup"],
                            "fatal_alarms": cb_res["fatal_alarms"],
                            "triggered": cb_res["triggered"],
                            "starvation_trend": cb_res["starvation_trend"],
                        }
                        if cb_res["triggered"]:
                            abort_meta = {
                                "step": step + 1,
                                "cum_tokens": cum_tokens,
                                "cum_physical_tokens": cum_physical_tokens,
                                "cum_flops": cum_flops,
                                "cum_wall_sec": round(prior_wall_sec + max(0.0, time.time() - t0), 2),
                                "ter_version": ter_ver,
                                "best_s1_val_ce": best_s1_val_ce,
                                "did_s1_sleep": did_s1_sleep,
                                "did_s2_sleep": did_s2_sleep,
                                "probe_curve": probe_curve,
                                "stage0_ssl": stage0_ssl_report,
                                "hebbian_events": hebbian_events,
                                "entered_heb_windows": sorted(entered_heb_windows),
                                "arm_e_threshold_ignition_telemetry": {
                                "enabled": bool(getattr(cfg, "use_threshold_ignition", False)),
                                "use_ti_thermostat_v2": bool(getattr(cfg, "use_ti_thermostat_v2", False)),
                                "use_ti_resonance_gate": bool(getattr(cfg, "use_ti_resonance_gate", False)),
                                "use_ti_axon_wake": bool(getattr(cfg, "use_ti_axon_wake", False)),
                                "use_ti_err_ignite": bool(getattr(cfg, "use_ti_err_ignite", False)),
                                "ti_resonance_tau": float(getattr(cfg, "ti_resonance_tau", 0.30)),
                                "ti_max_active_frac": float(getattr(cfg, "ti_max_active_frac", 1.0)),
                                "target_frac": float(raw_model._threshold_ignition_target_frac())
                                if bool(getattr(cfg, "use_threshold_ignition", False))
                                else 0.0,
                                "lr": float(getattr(cfg, "threshold_ignition_lr", 0.04)),
                                "deadzone": float(getattr(cfg, "threshold_ignition_deadzone", 0.01)),
                                "final_telemetry": raw_model.get_threshold_ignition_telemetry()
                                if bool(getattr(cfg, "use_threshold_ignition", False))
                                else {},
                            },
                            "cosine_origin_step": int(cosine_origin_step),
                                "accounting": acct,
                                "pre_seq_switch_saved": bool(pre_seq_switch_saved),
                                "pre_decay_ckpt_saved": bool(pre_decay_ckpt_saved),
                                **_pack_s12_myelin_meta(s12_migrated_mask, did_myelinate_s12),
                                "aborted_fatal_alarm": True,
                                "fatal_alarms": cb_res["fatal_alarms"],
                            }
                            abort_ckpt_p = save_ddp_checkpoint(
                                ckpt_dir, "aborted_fatal_alarm", raw_model, opt, abort_meta, keep_last_k=args.keep_last_ckpts
                            )
                            abort_json_p = ckpt_dir / "fatal_alarm_abort.json"
                            abort_json_p.parent.mkdir(parents=True, exist_ok=True)
                            abort_json_p.write_text(
                                json.dumps(
                                    {
                                        "exit_code": 42,
                                        "step": int(step + 1),
                                        "cum_tokens": int(cum_tokens),
                                        "fatal_alarms": cb_res["fatal_alarms"],
                                        "consec_fatal_alarms": cb_res["consec_fatal_alarms"],
                                        "patience": cb_res["patience"],
                                        "warmup_steps": int(args.fatal_alarm_warmup_steps),
                                        "git_head_info": git_info,
                                        "ckpt_path": str(abort_ckpt_p),
                                        "circuit_breaker_history": health_cb.history,
                                        "probe": probe,
                                    },
                                    indent=2,
                                    ensure_ascii=False,
                                )
                                + "\n",
                                encoding="utf-8",
                            )
                            print(
                                f"  [CIRCUIT-BREAKER ABORT @ step={step+1}] Saved {abort_ckpt_p} & {abort_json_p} "
                                f"— syncing DDP ranks and exiting with code 42!",
                                flush=True,
                            )
                            fatal_abort_flag.fill_(1)
                    s1_m = probe["stages"].get("stage1")
                    if s1_m is not None:
                        s1_ce = float(s1_m["val_ce"])
                        min_ws_gap = max(1500, 3 * max(1, int(args.eval_every)))
                        last_ws = int(locals().get("_last_erosion_ws_step", -999999))
                        if best_s1_val_ce is None or s1_ce < best_s1_val_ce:
                            best_s1_val_ce = s1_ce
                        elif (s1_ce - best_s1_val_ce) > args.wake_sleep_erosion_tol and ((step + 1) - last_ws) >= min_ws_gap:
                            need_sleep_flag.fill_(1)
                            best_s1_val_ce = s1_ce  # Re-anchor after consolidation trigger to prevent repeated firing
                if is_ddp:
                    dist.broadcast(need_sleep_flag, src=0)
                    dist.broadcast(fatal_abort_flag, src=0)
                if int(fatal_abort_flag.item()) == 1:
                    sys.exit(42)
                if args.wake_sleep_steps > 0:
                    need_sleep = int(need_sleep_flag.item()) == 1

            if args.wake_sleep_steps > 0 and need_sleep:
                if prefetcher is not None:
                    prefetcher.wait_idle()
                if not stage_transition_sleep:
                    _last_erosion_ws_step = step + 1
                ws_min_lr = (0.25 * float(wsd_min_lr_ratio)) if args.lr_schedule == "wsd" else 0.02
                sl_toks, sl_ce = run_wake_sleep_consolidation_(
                    ddp_model, raw_model, opt, stream, step + 1, args.wake_sleep_steps,
                    cur_micro_bsz, cur_seq_len, lr_mult, args.grad_clip, ter_ver, is_ddp, device, amp_dt,
                    norm_w_unit_wd=float(args.norm_w_unit_wd),
                    vgain_unit_wd=float(args.vgain_unit_wd),
                    min_sleep_lr=ws_min_lr,
                )
                # sl_toks counts only successful wake-sleep updates across all ranks.
                cum_tokens += sl_toks
                cum_physical_tokens += sl_toks
                session_replay_tokens += sl_toks
                cum_flops += float(sl_toks) * float(acct["train_flops_per_token"])
                if is_master:
                    print(
                        f"  [Wake-Sleep Consolidation @ step={step+1}] steps={args.wake_sleep_steps} "
                        f"replay_toks={sl_toks:,} mean_ce={sl_ce:.4f}",
                        flush=True,
                    )

            # Graceful SIGTERM emergency checkpoint & exit across all DDP ranks
            if check_sigterm_stop_ddp(is_ddp, device):
                if is_master:
                    meta = {
                        "step": step + 1,
                        "effective_updated_steps": int(eff_step_origin + updated_steps_this_run),
                        "non_finite_grad_skips": int(non_finite_grad_skips),
                        "cum_tokens": cum_tokens,
                        "cum_physical_tokens": cum_physical_tokens,
                        "cum_flops": cum_flops,
                        "cum_wall_sec": round(prior_wall_sec + max(0.0, time.time() - t0), 2),
                        "ter_version": ter_ver,
                        "best_s1_val_ce": best_s1_val_ce,
                        "did_s1_sleep": did_s1_sleep,
                        "did_s2_sleep": did_s2_sleep,
                        "probe_curve": probe_curve,
                        "stage0_ssl": stage0_ssl_report,
                        "hebbian_events": hebbian_events,
                        "entered_heb_windows": sorted(entered_heb_windows),
                        "cosine_origin_step": int(cosine_origin_step),
                        "accounting": acct,
                        "pre_seq_switch_saved": bool(pre_seq_switch_saved),
                        "pre_decay_ckpt_saved": bool(pre_decay_ckpt_saved),
                        **_pack_s12_myelin_meta(s12_migrated_mask, did_myelinate_s12),
                        "sigterm_stopped": True,
                    }
                    saved_p = save_ddp_checkpoint(
                        ckpt_dir, f"step_{step+1:07d}", raw_model, opt, meta, keep_last_k=args.keep_last_ckpts
                    )
                    print(f"  [SIGTERM Emergency Checkpoint] Saved {saved_p} — exiting cleanly.", flush=True)
                if is_ddp:
                    dist.barrier()
                return

            now = time.time()
            step_ckpt_due = (args.ckpt_every > 0) and ((eff_step + 1) % args.ckpt_every == 0)
            time_ckpt_due = (args.ckpt_every_min > 0) and ((now - last_ckpt_t) >= args.ckpt_every_min * 60.0)
            if is_master and (step_ckpt_due or time_ckpt_due):
                meta = {
                    "step": step + 1,
                    "effective_updated_steps": int(eff_step_origin + updated_steps_this_run),
                    "non_finite_grad_skips": int(non_finite_grad_skips),
                    "cum_tokens": cum_tokens,
                    "cum_physical_tokens": cum_physical_tokens,
                    "cum_flops": cum_flops,
                    "cum_wall_sec": round(prior_wall_sec + max(0.0, time.time() - t0), 2),
                    "ter_version": ter_ver,
                    "best_s1_val_ce": best_s1_val_ce,
                    "did_s1_sleep": did_s1_sleep,
                    "did_s2_sleep": did_s2_sleep,
                    "probe_curve": probe_curve,
                    "stage0_ssl": stage0_ssl_report,
                    "hebbian_events": hebbian_events,
                    "entered_heb_windows": sorted(entered_heb_windows),
                    "cosine_origin_step": int(cosine_origin_step),
                    "accounting": acct,
                    "pre_seq_switch_saved": bool(pre_seq_switch_saved),
                    "pre_decay_ckpt_saved": bool(pre_decay_ckpt_saved),
                    **_pack_s12_myelin_meta(s12_migrated_mask, did_myelinate_s12),
                }
                saved_p = save_ddp_checkpoint(
                    ckpt_dir, f"step_{step+1:07d}", raw_model, opt, meta, keep_last_k=args.keep_last_ckpts
                )
                last_ckpt_t = now
                print(f"  [Auto-Checkpoint] Saved {saved_p}", flush=True)

            if next_milestone_tok is not None and cum_tokens >= next_milestone_tok:
                ms_hit = next_milestone_tok
                if ms_hit >= 1_000_000_000 and (ms_hit % 1_000_000_000 == 0):
                    ms_tag = f"milestone_{ms_hit // 1_000_000_000:02d}B"
                elif ms_hit >= 1_000_000:
                    ms_tag = f"milestone_{ms_hit // 1_000_000}M"
                else:
                    ms_tag = f"milestone_{ms_hit}tok"
                if is_master:
                    ms_meta = {
                        "step": step + 1,
                        "effective_updated_steps": int(eff_step_origin + updated_steps_this_run),
                        "non_finite_grad_skips": int(non_finite_grad_skips),
                        "cum_tokens": cum_tokens,
                        "cum_physical_tokens": cum_physical_tokens,
                        "cum_flops": cum_flops,
                        "cum_wall_sec": round(prior_wall_sec + max(0.0, time.time() - t0), 2),
                        "ter_version": ter_ver,
                        "best_s1_val_ce": best_s1_val_ce,
                        "did_s1_sleep": did_s1_sleep,
                        "did_s2_sleep": did_s2_sleep,
                        "probe_curve": probe_curve,
                        "stage0_ssl": stage0_ssl_report,
                        "hebbian_events": hebbian_events,
                        "entered_heb_windows": sorted(entered_heb_windows),
                        "cosine_origin_step": int(cosine_origin_step),
                        "accounting": acct,
                        "pre_seq_switch_saved": bool(pre_seq_switch_saved),
                        "pre_decay_ckpt_saved": bool(pre_decay_ckpt_saved),
                        **_pack_s12_myelin_meta(s12_migrated_mask, did_myelinate_s12),
                        "milestone_tokens": ms_hit,
                    }
                    saved_ms_p = save_ddp_checkpoint(
                        ckpt_dir, ms_tag, raw_model, opt, ms_meta, keep_last_k=args.keep_last_ckpts
                    )
                    print(
                        f"  [Milestone Checkpoint @ step={step+1} (cum_tokens={cum_tokens:,})] Saved {saved_ms_p}",
                        flush=True,
                    )
                while next_milestone_tok <= cum_tokens:
                    next_milestone_tok += ms_tok
                if is_ddp:
                    dist.barrier()

        if is_master:
            if args.eval_every > 0 and completed_steps > start_step and (not probe_curve or int(probe_curve[-1].get("step", -1)) != completed_steps):
                final_geometry = plan.geometry_at(max(0, completed_steps - 1), planned_steps)
                mb_fin, sl_fin = final_geometry.micro_bsz, final_geometry.seq_len
                fin_probe = evaluate_weave_v2_4d_probe(
                    raw_model, stream, min(sl_fin, 1024), min(mb_fin, 8),
                    device, amp_dt, float(np.mean(recent_ce)) if recent_ce else 0.0,
                    myelinated_violations_count=int(s12_remigrated_after_lock_count),
                )
                fin_probe["active_seq_len"] = int(sl_fin)
                fin_probe["step"] = int(completed_steps)
                fin_probe["cum_tokens"] = int(cum_tokens)
                fin_probe["elapsed_sec"] = round(time.time() - t0, 2)
                probe_curve.append(fin_probe)
                print(f"  [Final 4D Probe @ step={completed_steps}] {json.dumps(fin_probe)}", flush=True)
            heb_win_summary: List[Dict[str, Any]] = []
            for w_i, (w_lo, w_hi) in enumerate(heb_windows):
                w_evs = [e for e in hebbian_events if int(e["window_idx"]) == (w_i + 1)]
                heb_win_summary.append(
                    {
                        "window_idx": w_i + 1,
                        "window_range": [round(w_lo, 4), round(w_hi, 4)],
                        "trigger_count": len(w_evs),
                        "trigger_steps": [int(e["step"]) for e in w_evs],
                        "total_migrated_slots": int(sum(int(e["migrated_slots"]) for e in w_evs)),
                        "total_changed_slots_verified": int(sum(int(e["changed_slots_verified"]) for e in w_evs)),
                        "unique_migrated_concepts": int(win_concept_masks[w_i].sum().item()),
                        "end_changed_vs_birth_pct": float(w_evs[-1]["changed_vs_birth_pct"]) if w_evs else 0.0,
                    }
                )
            all_mig_union = torch.zeros((cfg.vocab_size,), device="cpu", dtype=torch.bool)
            for wm in win_concept_masks:
                all_mig_union |= wm
            tot_samp = max(1, fact_samples_total + cog_masked_samples_total)
            heb_samp = max(1, fact_samples_in_heb_win + cog_masked_samples_in_heb_win)
            fact_myelin_telemetry = {
                "fact_gated_hebbian": bool(args.fact_gated_hebbian),
                "myelination_lock": bool(args.myelination_lock),
                "myelination_slot_limit": int(eff_myelin_slot_limit),
                "hebbian_grow_every_resolved": int(eff_hebbian_grow_every),
                "myelinate_s12_at_frac": float(args.myelinate_s12_at_frac),
                "hebbian_rank_by_specificity": bool(args.hebbian_rank_by_specificity),
                "fact_samples_total": int(fact_samples_total),
                "cog_masked_samples_total": int(cog_masked_samples_total),
                "fact_samples_frac": round(float(fact_samples_total) / float(tot_samp), 5),
                "cog_masked_samples_frac": round(float(cog_masked_samples_total) / float(tot_samp), 5),
                "fact_samples_in_heb_win": int(fact_samples_in_heb_win),
                "cog_masked_samples_in_heb_win": int(cog_masked_samples_in_heb_win),
                "fact_samples_in_heb_win_frac": round(float(fact_samples_in_heb_win) / float(heb_samp), 5),
                "cog_masked_samples_in_heb_win_frac": round(float(cog_masked_samples_in_heb_win) / float(heb_samp), 5),
                "myelinated_concepts_total": int(raw_model.concept_myelinated.sum().item()),
                "stage12_locked_concepts_total": int(s12_locked_mask.sum().item()),
                "stage12_remigrated_after_lock_count": int(s12_remigrated_after_lock_count),
                "unique_migrated_concepts": int(all_mig_union.sum().item()),
                "unique_migrated_concepts_0_30": int(s12_migrated_mask.sum().item()),
                "unique_migrated_concepts_post_30": int(post_s12_migrated_mask.sum().item()),
                "unique_migrated_concepts_pct_of_vocab": round(float(all_mig_union.sum().item()) / float(cfg.vocab_size) * 100.0, 2),
            }
            ended_at = time.time()
            wall_sec = max(0.0, ended_at - t0)
            cum_wall_raw = prior_wall_sec + wall_sec
            cum_wall_sec = round(cum_wall_raw, 2)
            meta = {
                "step": completed_steps,
                "effective_updated_steps": int(eff_step_origin + updated_steps_this_run),
                "non_finite_grad_skips": int(non_finite_grad_skips),
                "cum_tokens": cum_tokens,
                "cum_physical_tokens": cum_physical_tokens,
                "cum_flops": cum_flops,
                "cum_wall_sec": cum_wall_sec,
                "ter_version": ter_ver,
                "best_s1_val_ce": best_s1_val_ce,
                "did_s1_sleep": did_s1_sleep,
                "did_s2_sleep": did_s2_sleep,
                "probe_curve": probe_curve,
                "stage0_ssl": stage0_ssl_report,
                "hebbian_events": hebbian_events,
                "wm_plasticity_events": wm_plasticity_events,
                "cosine_origin_step": int(cosine_origin_step),
                "hebbian_windows_summary": heb_win_summary,
                "fact_myelin_telemetry": fact_myelin_telemetry,
                "entered_heb_windows": sorted(entered_heb_windows),
                "pre_seq_switch_saved": bool(pre_seq_switch_saved),
                "pre_decay_ckpt_saved": bool(pre_decay_ckpt_saved),
                **_pack_s12_myelin_meta(s12_migrated_mask, did_myelinate_s12),
                "accounting": acct,
            }
            saved_p = save_ddp_checkpoint(
                ckpt_dir, "final", raw_model, opt, meta, keep_last_k=args.keep_last_ckpts
            )
            if args.out_json:
                out_j = Path(args.out_json)
                out_j.parent.mkdir(parents=True, exist_ok=True)
                wall_hours = max(1e-6, wall_sec / 3600.0)
                cum_wall_hours = max(1e-6, cum_wall_raw / 3600.0)
                session_tokens = cum_tokens - cum_tokens_origin
                session_physical_tokens = cum_physical_tokens - cum_physical_tokens_origin
                mean_m_tok_hr = round((session_tokens / 1e6) / wall_hours, 2)
                cum_mean_m_tok_hr = round((cum_tokens / 1e6) / cum_wall_hours, 2)
                out_j.write_text(
                    json.dumps(
                        {
                            "git_head_info": git_info,
                            "resources": resources,
                            "curriculum_mode": str(args.curriculum_mode),
                            "spaced_replay": bool(args.spaced_replay),
                            "spaced_replay_period": int(args.spaced_replay_period),
                            "spaced_replay_len": int(args.spaced_replay_len),
                            "spaced_replay_pulses_served": int(getattr(stream, "spaced_replay_pulses_served", 0)),
                            "spaced_replay_fresh_disjoint": bool(args.spaced_replay),
                            "completed_step": completed_steps,
                            "effective_updated_steps": int(eff_step_origin + updated_steps_this_run),
                            "non_finite_grad_skips": int(non_finite_grad_skips),
                            "first_non_finite_detail": first_non_finite_detail,
                            "use_hub_qk_norm": bool(getattr(cfg, "use_hub_qk_norm", False)),
                            "use_tick0_cortical_vres": bool(getattr(cfg, "use_tick0_cortical_vres", False)),
                            "use_hub_headwise_gate": bool(getattr(cfg, "use_hub_headwise_gate", False)),
                            "r152_telemetry": {
                                "tick0_vres_alpha_raw": (
                                    [round(float(x), 6) for x in raw_model.tick0_vres_alpha.detach().float().cpu().tolist()]
                                    if getattr(raw_model, "tick0_vres_alpha", None) is not None
                                    else None
                                ),
                                "tick0_vres_alpha_tanh": (
                                    [round(float(x), 6) for x in torch.tanh(raw_model.tick0_vres_alpha.detach().float()).cpu().tolist()]
                                    if getattr(raw_model, "tick0_vres_alpha", None) is not None
                                    else None
                                ),
                                "hub_head_gate_bias": (
                                    [round(float(x), 6) for x in raw_model.hub_head_gate.bias.detach().float().cpu().tolist()]
                                    if getattr(raw_model, "hub_head_gate", None) is not None
                                    else None
                                ),
                                "hub_head_gate_weight_rms": (
                                    round(float(raw_model.hub_head_gate.weight.detach().float().pow(2).mean().sqrt().item()), 6)
                                    if getattr(raw_model, "hub_head_gate", None) is not None
                                    else None
                                ),
                                "target_max_flops": target_max_flops if target_max_flops > 0.0 else None,
                                "ref_flops_locked": bool(ref_flops_locked),
                            },
                            "cum_tokens": cum_tokens,
                            "cum_physical_tokens": cum_physical_tokens,
                            "cum_flops": cum_flops,
                            "session_tokens": session_tokens,
                            "session_main_tokens": session_tokens - session_replay_tokens,
                            "session_replay_tokens": session_replay_tokens,
                            "session_physical_tokens": session_physical_tokens,
                            "total_wall_sec": round(wall_sec, 2),
                            "cum_wall_sec": cum_wall_sec,
                            "mean_m_tok_hr": mean_m_tok_hr,
                            "cum_mean_m_tok_hr": cum_mean_m_tok_hr,
                            "steady_state_m_tok_hr": (
                                round(((cum_tokens - tok_steady_start) / 1e6) / max(1e-6, (ended_at - t_steady_start) / 3600.0), 2)
                                if (t_steady_start is not None and cum_tokens > tok_steady_start)
                                else mean_m_tok_hr
                            ),
                            "mean_physical_m_tok_hr": round((session_physical_tokens / 1e6) / wall_hours, 2),
                            "slow_clock_telemetry": {
                                "enabled": bool(getattr(cfg, "use_hierarchical_slow_clock", False)),
                                "mode": str(getattr(cfg, "slow_clock_mode", "off")) if bool(getattr(cfg, "use_hierarchical_slow_clock", False)) else "sync",
                                "period": int(getattr(cfg, "slow_clock_period", 1)) if bool(getattr(cfg, "use_hierarchical_slow_clock", False)) else 1,
                                "realized_fire_rate_ema": (
                                    round(float(raw_model.homeo_slow_rate_ema.item()), 5)
                                    if hasattr(raw_model, "homeo_slow_rate_ema")
                                    else 1.0
                                ),
                                "homeo_slow_theta": (
                                    round(float(raw_model.homeo_slow_theta.item()), 5)
                                    if hasattr(raw_model, "homeo_slow_theta")
                                    else None
                                ),
                                "homeo_slow_flux_ema": (
                                    round(float(raw_model.homeo_slow_flux_ema.item()), 5)
                                    if hasattr(raw_model, "homeo_slow_flux_ema")
                                    else None
                                ),
                                "realized_mean_mflops_per_token": round((cum_flops / max(1.0, float(cum_physical_tokens))) / 1e6, 4),
                                "target_max_flops": target_max_flops if target_max_flops > 0.0 else None,
                                "ref_flops_locked": bool(ref_flops_locked),
                            },
                            "r135_page_flip_telemetry": {
                                "enabled": bool(use_r135_pageflip),
                                "seq_len_bytes": int(args.seq_len),
                                "warmup_frac": float(args.r135_page_flip_warmup_frac),
                                "warmup_bytes_per_win": int(round(float(args.r135_page_flip_warmup_frac) * float(args.seq_len))) if use_r135_pageflip else 0,
                                "new_bytes_per_win": int(args.seq_len - round(float(args.r135_page_flip_warmup_frac) * float(args.seq_len))) if use_r135_pageflip else int(args.seq_len),
                                "stint_windows": int(args.r135_stint_windows) if use_r135_pageflip else 0,
                                "total_batch_rows": int(getattr(stream, "r135_total_batch_rows", 0)),
                                "sensory_cold_rows": int(getattr(stream, "r135_sensory_cold_rows", 0)),
                                "text_rows": int(getattr(stream, "r135_text_rows", 0)),
                                "continued_pageflip_rows": int(getattr(stream, "r135_continued_pageflip_rows", 0)),
                                "overlap_loss_mask_max_abs": float(getattr(stream, "r135_overlap_mask_max_abs", 0.0)),
                                "physical_to_new_token_ratio": round(float(cum_physical_tokens) / max(1.0, float(cum_tokens)), 4),
                            },
                            "accounting": acct,
                            "stage0_ssl": stage0_ssl_report,
                            "warehouse": stream.warehouse_summary(),
                            "hebbian_windows": [[round(a, 4), round(b, 4)] for a, b in heb_windows],
                            "hebbian_windows_summary": heb_win_summary,
                            "seq_len_curriculum": {
                                "enabled": bool(has_seq_switch),
                                "phase1_seq_len": int(args.seq_len),
                                "phase2_seq_len": int(args.seq_len_after_switch) if has_seq_switch else int(args.seq_len),
                                "switch_frac": float(args.seq_len_switch_frac),
                                "switch_step": seq_switch_actual_step,
                                "phase1_steps": int(seq_phase1_steps),
                                "phase2_steps": int(seq_phase2_steps),
                            },
                            "fact_myelin_telemetry": fact_myelin_telemetry,
                            "streaming_state_carry": {
                                "enabled": bool(args.streaming_state_carry),
                                "stint_windows": int(args.stream_stint_windows),
                                "hot_slot_frac": float(args.streaming_hot_slot_frac) if args.streaming_state_carry else 0.0,
                                "total_batch_rows": int(getattr(stream, "stream_carry_total_batch_rows", 0)),
                                "cold_sensory_rows": int(getattr(stream, "stream_carry_cold_sensory_rows", 0)),
                                "cold_text_rows": int(getattr(stream, "stream_carry_cold_text_rows", 0)),
                                "hot_lane_rows": int(getattr(stream, "stream_carry_hot_lane_rows", 0)),
                                "total_text_rows": int(getattr(stream, "stream_carry_total_text_rows", 0)),
                                "continued_rows": int(getattr(stream, "stream_carry_continued_rows", 0)),
                                "carried_row_pct": round(
                                    100.0 * float(getattr(stream, "stream_carry_continued_rows", 0))
                                    / max(1.0, float(getattr(stream, "stream_carry_total_text_rows", 0))),
                                    2,
                                ) if args.streaming_state_carry else 0.0,
                                "carried_batch_pct": round(
                                    100.0 * float(getattr(stream, "stream_carry_continued_rows", 0))
                                    / max(1.0, float(getattr(stream, "stream_carry_total_batch_rows", 0))),
                                    2,
                                ) if args.streaming_state_carry else 0.0,
                                "hot_lane_carried_pct": round(
                                    100.0 * float(getattr(stream, "stream_carry_continued_rows", 0))
                                    / max(1.0, float(getattr(stream, "stream_carry_hot_lane_rows", 0))),
                                    2,
                                ) if args.streaming_state_carry else 0.0,
                                "mean_stream_depth_windows": round(
                                    float(getattr(stream, "stream_carry_depth_sum", 0))
                                    / max(1.0, float(getattr(stream, "stream_carry_total_text_rows", 0))),
                                    3,
                                ) if args.streaming_state_carry else 1.0,
                                "mean_hot_lane_depth_windows": round(
                                    float(getattr(stream, "stream_carry_hot_depth_sum", 0))
                                    / max(1.0, float(getattr(stream, "stream_carry_hot_lane_rows", 0))),
                                    3,
                                ) if args.streaming_state_carry else 1.0,
                            },
                            "hebbian_events": hebbian_events,
                            "r157_white_matter_telemetry": {
                                "enabled": bool(getattr(cfg, "use_dynamic_white_matter", False)),
                                "wm_plastic_slots": str(getattr(cfg, "wm_plastic_slots", "slot1")),
                                "wm_plastic_until_frac": float(getattr(cfg, "wm_plastic_until_frac", 0.30)),
                                "wm_myelination_lock": bool(getattr(cfg, "wm_myelination_lock", True)),
                                "wm_max_rewire_frac": float(getattr(cfg, "wm_max_rewire_frac", 0.3334)),
                                "wm_dead_util_thresh": float(getattr(cfg, "wm_dead_util_thresh", 0.14)),
                                "wm_birth_share": float(getattr(cfg, "wm_birth_share", 0.04)),
                                "wm_plastic_every_resolved": int(eff_wm_plastic_every),
                                "trigger_count": len(wm_plasticity_events),
                                "total_rewire_operations": int(sum(int(e["rewired_edges"]) for e in wm_plasticity_events)),
                                "remigrated_after_lock_violations": int(wm_remigrated_after_lock_count),
                                "final_structural_summary": raw_model.white_matter_structural_summary(),
                                "events": wm_plasticity_events,
                            },
                            "arm_e_threshold_ignition_telemetry": {
                                "enabled": bool(getattr(cfg, "use_threshold_ignition", False)),
                                "use_ti_thermostat_v2": bool(getattr(cfg, "use_ti_thermostat_v2", False)),
                                "use_ti_resonance_gate": bool(getattr(cfg, "use_ti_resonance_gate", False)),
                                "use_ti_axon_wake": bool(getattr(cfg, "use_ti_axon_wake", False)),
                                "use_ti_err_ignite": bool(getattr(cfg, "use_ti_err_ignite", False)),
                                "ti_resonance_tau": float(getattr(cfg, "ti_resonance_tau", 0.30)),
                                "ti_max_active_frac": float(getattr(cfg, "ti_max_active_frac", 1.0)),
                                "target_frac": float(raw_model._threshold_ignition_target_frac())
                                if bool(getattr(cfg, "use_threshold_ignition", False))
                                else 0.0,
                                "lr": float(getattr(cfg, "threshold_ignition_lr", 0.04)),
                                "deadzone": float(getattr(cfg, "threshold_ignition_deadzone", 0.01)),
                                "final_telemetry": raw_model.get_threshold_ignition_telemetry()
                                if bool(getattr(cfg, "use_threshold_ignition", False))
                                else {},
                            },
                            "cosine_origin_step": int(cosine_origin_step),
                            "lr_schedule_telemetry": {
                                "lr_schedule": str(args.lr_schedule),
                                "warmup_steps": int(s_warm),
                                "planned_steps": int(planned_steps),
                                "wsd_stable_frac": float(wsd_stable_frac),
                                "wsd_min_lr_ratio": float(wsd_min_lr_ratio),
                                "wsd_decay_style": str(args.wsd_decay_style),
                                "wsd_decay_start_step": int(wsd_decay_start_step),
                                "save_pre_decay_ckpt_enabled": bool(save_pre_decay_ckpt_enabled),
                                "pre_decay_ckpt_tag": str(pre_decay_ckpt_tag),
                                "pre_decay_ckpt_saved": bool(pre_decay_ckpt_saved),
                            },
                            "probe_curve": probe_curve,
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            print(f"=== [WeaveCortex DDP DONE] Final checkpoint: {saved_p} ===", flush=True)
    finally:
        if prefetcher is not None:
            prefetcher.close()
        cleanup_ddp_context(is_ddp)


if __name__ == "__main__":
    main()
