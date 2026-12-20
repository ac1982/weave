r"""`weave/cortex.py` — **WeaveCortex: Zero-Patch Standalone Cortical Architecture & O(1) Incremental Engine**.

Consolidates every empirical & mathematical invariant discovered across Rounds 1–124 into a single,
self-contained `nn.Module` (`WeaveCortex`) with **ZERO inheritance debt, ZERO `.pop()` parameter hacks,
ZERO unused/dead parameters (100% native PyTorch `DistributedDataParallel` ready with
`find_unused_parameters=False`), ZERO external initialization rituals, ALL 5 scaling locks decoupled,
exact `O(1)` `init_state() / forward_step()` incremental decoding (`< 1e-5` parity vs parallel forward),
causal `<|endoftext|>` slow-memory hygiene, physiological dead-zone homeostasis, whitened co-active neuron
territory claiming, cortical flux halting damping, and optional `WeaveSensoryStem` multimodal grounding**:

  1. **Built-in Native Initialization & Multi-GPU Consistency (Zero External Monkey-Patches)**:
     - Native guarded Rich-Club 3-in-edge topology builder (`self_loops == 0`, `min_out_deg >= 1`);
     - Native per-district Stiefel-manifold semi-orthogonal `col_align` (`gain = sqrt(P_d)`, frozen by default)
       and balanced orthogonal thalamic priming (`bg_low`, `bg_high`);
     - Native persistent `register_buffer`s (`homeo_rate_ema`, `homeo_bias`, `homeo_score_mean_ema`) operating on
       a physiological `[homeo_min_rate=0.08, homeo_max_rate=0.60]` dead-zone band (preventing starvation and
       monopoly while allowing natural task specialization!), strictly frozen in `eval()`, and synchronized across
       all DDP ranks via `sync_homeostatic_buffers_ddp_()`;
     - Native `.detach()`ed `compute_topdown_aux_loss()` (zero label leakage, zero backflow truncation, and
       single-backward DDP compatibility via `include_topdown_aux=True`);
     - Native `grow_live_memory(add_endo_heads, add_hub_slots)` with integer-multiple symmetric cell division
       (`add_hub_slots % m_hub == 0`) and scale-invariant embryonic `B_t` initialization (`066353d`);
     - Native Z-score whitened co-active cortical column & neuron territory claiming (`grow_territories_hebbian_`)
       with occupancy repulsion and automatic AdamW slot momentum reset;
     - Native `init_state()` + `forward_step()` `O(1)` incremental decoder with `< 1e-5` parity (`Gate 2B`) and
       causal `<|endoftext|>` reset across all 5 cross-token organs (`kinematics`, `Hub`, `c_seq`, `B_t`, `cort_mem`).

  2. **All 5 Hardcoded Scaling Locks Decoupled**:
     - `k_grown_neurons`: configurable (`8` for small models, `16` for `184M` at `V = 24,576`);
     - `col_align_dim`, `d_cort_mem`, `dend_rank`: configurable (`16` or `32`, all accelerated in fused Triton);
     - `max_ticks`: decoupled across all `T >= 1` via generalized zero-allocation `use_zero_wsum_n` (even when
       `accumulate_hebbian_growth=True` — zero FP32 materialization OOM spike!);
     - `cort_mem_max_decay`: configurable up to `0.999` (multi-thousand-token cortical dendritic horizon with
       exact `<|endoftext|>` document-boundary reset);
     - Learnable `hub_slot_log_temp` (initialized to `log(6.0)`), configurable divisive halting bounds
       (`halt_theta_min`, `halt_theta_span`), and learnable `flux_halt_drive` suppressing premature Tick-1 halting
       whenever local cortical state flux `||dist_fin_t - dist_prev_t||` has not yet converged.
"""

from __future__ import annotations

import contextlib
import copy
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from weave.weave_minimal import _AddL0PrefixFn
from weave.weave_nextgen_operators import apply_so2_phase_rotor
from weave.weave_fast_learner import (
    batched_multihead_endo_scan,
    build_csr_out_adjacency,
    fast_tc_spatial_hub_scan,
    hub_sparse_threshold_weights,
)
from weave.weave_ops_r117_turbo import weave_pure_r117_turbo_forward_loss
from weave.weave_pure_turbotrain import invalidate_pure_territory_csr_cache
from weave.weave_triton_sparse import (
    build_3regular_laminar_crystal,
    safe_rms_norm_3d,
    triton_linear_recurrence,
)
from weave.weave_v8_math_operators import cortical_step_with_dendritic_and_hebbian


# ==============================================================================
# 0. Shared Mammalian Dual-Pathway Retina + Continuous-Time Liquid Audio Stem
# ==============================================================================
N_PERIPH_PULSES = 4
N_FOVEA_PULSES = 4
N_AUDIO_PULSES = 4


def _scale_sensory_ch(base_ch: int, width_mult: float) -> int:
    return max(16, int(round(float(base_ch) * float(width_mult) / 8.0)) * 8)


class WeaveDualPathwayRetina(nn.Module):
    """Mammalian Dual-Pathway Visual Cortex Stem (`AGENTS.md §1.1.4`):
      - **Peripheral Magnocellular Stream (`64x64`, `T=1` still or `T=8` video)**: wide-field layout + optical flow
        -> `4` `<|periph|>` pulses `[B, 4, d_embed]`.
      - **Foveal Parvocellular Stream (`128x128` high-acuity texture/object geometry)**: fine spatial detail
        -> `4` `<|fovea|>` pulses `[B, 4, d_embed]`.
    Supports proportional `width_mult` across `1m..184m` (`width_mult=1.0` at `184m` preserves exact shapes!).
    """

    def __init__(self, d_embed: int = 512, width_mult: float = 1.0):
        super().__init__()
        self.d_embed = int(d_embed)
        self.width_mult = float(width_mult)
        p1, p2, p3 = _scale_sensory_ch(48, width_mult), _scale_sensory_ch(96, width_mult), _scale_sensory_ch(160, width_mult)
        tc = _scale_sensory_ch(48, width_mult)
        f1, f2 = _scale_sensory_ch(64, width_mult), _scale_sensory_ch(128, width_mult)
        f3, f4 = _scale_sensory_ch(192, width_mult), _scale_sensory_ch(256, width_mult)

        self.periph_net = nn.Sequential(
            nn.Conv2d(6, p1, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(p1, p2, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(p2, p3, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.temporal_frame_conv = nn.Sequential(
            nn.Conv2d(3, tc, kernel_size=5, stride=4, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.temporal_gru = nn.GRU(input_size=tc * 4, hidden_size=p3, batch_first=True)
        self.periph_proj = nn.Sequential(
            nn.Linear(p3, self.d_embed),
            nn.LayerNorm(self.d_embed),
        )

        self.fovea_net = nn.Sequential(
            nn.Conv2d(6, f1, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(f1, f2, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(f2, f3, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(f3, f4, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.fovea_proj = nn.Sequential(
            nn.Linear(f4, self.d_embed),
            nn.LayerNorm(self.d_embed),
        )

    def encode_still(self, periph_f: torch.Tensor, fovea_f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """`periph_f`: `[N, 3, 64, 64]` in `[0,1]`; `fovea_f`: `[N, 3, 128, 128]` in `[0,1]`."""
        p_in = torch.cat([periph_f, torch.zeros_like(periph_f)], dim=1)
        p_feat = self.periph_net(p_in).flatten(2).transpose(1, 2)
        f_in = torch.cat([fovea_f, fovea_f], dim=1)
        f_feat = self.fovea_net(f_in).flatten(2).transpose(1, 2)
        return self.periph_proj(p_feat), self.fovea_proj(f_feat)

    def encode_video(self, video_f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """`video_f`: `[N, T=8, 3, 64, 64]` in `[0,1]`."""
        bsz, t_len, c, h, w = video_f.shape
        v_mean = video_f.mean(dim=1)
        v_diff = (video_f[:, 1:] - video_f[:, :-1]).abs().mean(dim=1) if t_len > 1 else torch.zeros_like(v_mean)
        p_spatial = self.periph_net(torch.cat([v_mean, v_diff * 3.0], dim=1)).flatten(2).transpose(1, 2)

        tf = self.temporal_frame_conv(video_f.reshape(bsz * t_len, c, h, w)).reshape(bsz, t_len, -1)
        _, h_last = self.temporal_gru(tf)
        p_pulses = self.periph_proj(p_spatial + h_last.squeeze(0).unsqueeze(1))

        t_early = min(1, t_len - 1)
        f_early = F.interpolate(video_f[:, t_early, :, 8:56, 8:56], size=(128, 128), mode="bilinear", align_corners=False)
        f_late = F.interpolate(video_f[:, -1, :, 8:56, 8:56], size=(128, 128), mode="bilinear", align_corners=False)
        f_feat = self.fovea_net(torch.cat([f_early, f_late], dim=1)).flatten(2).transpose(1, 2)
        f_pulses = self.fovea_proj(f_feat)
        return p_pulses, f_pulses


class WeaveLiquidAudioEncoder(nn.Module):
    """Continuous-Time Liquid-`dt` Cochlear & Auditory Stem (`spec [N, 24, 32]`, `dts [N, 24]` -> `[N, 4, d_embed]`)."""

    def __init__(self, d_mel: int = 32, d_embed: int = 512, width_mult: float = 1.0):
        super().__init__()
        self.d_mel = int(d_mel)
        self.d_embed = int(d_embed)
        self.width_mult = float(width_mult)
        self.d_hid = _scale_sensory_ch(192, width_mult)
        self.in_proj = nn.Sequential(
            nn.Linear(self.d_mel * 2, self.d_hid),
            nn.GELU(),
        )
        self.rate_proj = nn.Linear(self.d_hid, self.d_hid)
        self.drive_proj = nn.Linear(self.d_hid, self.d_hid)
        self.out_proj = nn.Sequential(
            nn.Linear(self.d_hid, self.d_embed),
            nn.LayerNorm(self.d_embed),
        )
        nn.init.constant_(self.rate_proj.bias, 0.5)

    def forward(self, spec: torch.Tensor, dts: torch.Tensor) -> torch.Tensor:
        bsz, t_len, _ = spec.shape
        ds = torch.cat([torch.zeros_like(spec[:, :1, :]), spec[:, 1:, :] - spec[:, :-1, :]], dim=1)
        u = self.in_proj(torch.cat([spec, ds], dim=-1))
        rate = F.softplus(self.rate_proj(u)) + 0.05
        dt_c = dts.float().clamp(0.002, 2.0).unsqueeze(-1)
        alpha = torch.exp(-dt_c * rate).to(dtype=u.dtype)
        drive = torch.tanh(self.drive_proj(u))

        h = torch.zeros((bsz, self.d_hid), device=spec.device, dtype=u.dtype)
        states = []
        for t in range(t_len):
            h = alpha[:, t] * h + (1.0 - alpha[:, t]) * drive[:, t]
            states.append(h)
        st = torch.stack(states, dim=1)
        chunks = st.chunk(N_AUDIO_PULSES, dim=1)
        pooled = torch.stack([c.mean(dim=1) for c in chunks], dim=1)
        return self.out_proj(pooled)


class WeaveSensoryStem(nn.Module):
    """Unified Multimodal Sensory Stem (`DualPathwayRetina` + `LiquidAudioEncoder`) shared identically by
    `WeaveCortex` and `ModernGPT+YaRN` across all `1m..184m` scales (`AGENTS.md §1.1.4`)."""

    def __init__(self, d_embed: int = 512, d_mel: int = 32, width_mult: float = 1.0):
        super().__init__()
        self.d_embed = int(d_embed)
        self.width_mult = float(width_mult)
        self.retina = WeaveDualPathwayRetina(d_embed=self.d_embed, width_mult=self.width_mult)
        self.audio_enc = WeaveLiquidAudioEncoder(d_mel=d_mel, d_embed=self.d_embed, width_mult=self.width_mult)

    @staticmethod
    def exact_param_count(d_embed: int = 512, d_mel: int = 32, width_mult: float = 1.0) -> int:
        p1, p2, p3 = _scale_sensory_ch(48, width_mult), _scale_sensory_ch(96, width_mult), _scale_sensory_ch(160, width_mult)
        tc = _scale_sensory_ch(48, width_mult)
        f1, f2 = _scale_sensory_ch(64, width_mult), _scale_sensory_ch(128, width_mult)
        f3, f4 = _scale_sensory_ch(192, width_mult), _scale_sensory_ch(256, width_mult)
        ah = _scale_sensory_ch(192, width_mult)
        ret = (
            (6 * p1 * 25 + p1)
            + (p1 * p2 * 9 + p2)
            + (p2 * p3 * 9 + p3)
            + (3 * tc * 25 + tc)
            + (3 * p3 * (tc * 4) + 3 * p3 * p3 + 6 * p3)
            + (p3 * d_embed + 3 * d_embed)
            + (6 * f1 * 25 + f1)
            + (f1 * f2 * 9 + f2)
            + (f2 * f3 * 9 + f3)
            + (f3 * f4 * 9 + f4)
            + (f4 * d_embed + 3 * d_embed)
        )
        aud = (2 * d_mel * ah + ah) + 2 * (ah * ah + ah) + (ah * d_embed + 3 * d_embed)
        return int(ret + aud)

    def ddp_zero_touch(self) -> torch.Tensor:
        """Guarantees 0 unused DDP parameters even on microbatches where a modality (`still`/`video`/`audio`) is absent."""
        acc = torch.zeros((), device=next(self.parameters()).device, dtype=torch.float32)
        for p in self.parameters():
            if p.requires_grad:
                acc = acc + p.reshape(-1)[0].float() * 0.0
        return acc

    @torch.no_grad()
    def load_phase0_ssl_backbone_(self, ckpt_path: Path | str) -> Dict[str, int]:
        """Validate the Stage-0 report and both sensory streams before copying any weights."""
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(
                f"Phase-0 sensory SSL checkpoint not found: {p} (silent cold-start is strictly forbidden!)"
            )
        payload = torch.load(p, map_location="cpu", weights_only=False)
        report = payload.get("ssl_report")
        steps = report.get("steps_completed") if isinstance(report, dict) else None
        if (type(steps) is not int or steps <= 0 or report.get("skipped")
                or report.get("fresh_from_step0") is not True):
            raise RuntimeError(f"Stage-0 SSL checkpoint {p} has no completed 0F pretraining report")
        ret_sd = payload.get("retina", payload.get("retina_state_dict", {}))
        aud_sd = payload.get("audio_enc", payload.get("audio_state_dict", {}))

        own_ret, own_aud = self.retina.state_dict(), self.audio_enc.state_dict()
        streams = (("retina", own_ret, ret_sd), ("audio_enc", own_aud, aud_sd))
        for name, expected, saved in streams:
            bad = [k for k, v in expected.items() if not isinstance(saved, dict)
                   or not torch.is_tensor(saved.get(k)) or saved[k].shape != v.shape]
            if bad:
                raise RuntimeError(f"Stage-0 SSL checkpoint {p} has missing or mismatched {name} tensors: {bad}")
        for _, expected, saved in streams:
            for key, tensor in expected.items():
                tensor.copy_(saved[key])
        return {"loaded_retina_tensors": len(own_ret), "loaded_audio_tensors": len(own_aud),
                "steps_completed": steps}

    def materialize_override(
        self,
        bsz: int,
        seq_len: int,
        media_pack: Optional[Dict[str, Any]],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Encodes packed still images, 8-frame physics/action videos, and liquid-`dt` audio spectrograms in batched
        GPU forward passes into `(sensory_override [B, L, d_embed], sensory_mask [B, L])` with ZERO per-token loops."""
        if media_pack is None or not media_pack.get("has_any", False):
            return None, None

        override = torch.zeros((bsz, seq_len, self.d_embed), device=device, dtype=dtype)
        mask = torch.zeros((bsz, seq_len), device=device, dtype=torch.float32)

        # 1. Batched Still Images (`periph [N_s, 3, 64, 64]` + `fovea [N_s, 3, 128, 128]`)
        if media_pack.get("still_periph") is not None and len(media_pack["still_spans"]) > 0:
            sp = media_pack["still_periph"].to(device=device, dtype=torch.float32, non_blocking=True) * (1.0 / 255.0)
            sf = media_pack["still_fovea"].to(device=device, dtype=torch.float32, non_blocking=True) * (1.0 / 255.0)
            p_pulses, f_pulses = self.retina.encode_still(sp, sf)
            vis_pulses = torch.cat([p_pulses, f_pulses], dim=1).to(dtype=dtype)  # [N_s, 8, d_embed]
            for i, (b_i, pos) in enumerate(media_pack["still_spans"]):
                end = min(seq_len, pos + N_PERIPH_PULSES + N_FOVEA_PULSES)
                n_put = end - pos
                if n_put > 0:
                    override[b_i, pos:end] = vis_pulses[i, :n_put]
                    mask[b_i, pos:end] = 1.0

        # 2. Batched 8-Frame Action/Physics Videos (`video [N_v, 8, 3, 64, 64]`)
        if media_pack.get("video_frames") is not None and len(media_pack["video_spans"]) > 0:
            vf = media_pack["video_frames"].to(device=device, dtype=torch.float32, non_blocking=True) * (1.0 / 255.0)
            vp_pulses, vf_pulses = self.retina.encode_video(vf)
            v_pulses = torch.cat([vp_pulses, vf_pulses], dim=1).to(dtype=dtype)  # [N_v, 8, d_embed]
            for i, (b_i, pos) in enumerate(media_pack["video_spans"]):
                end = min(seq_len, pos + N_PERIPH_PULSES + N_FOVEA_PULSES)
                n_put = end - pos
                if n_put > 0:
                    override[b_i, pos:end] = v_pulses[i, :n_put]
                    mask[b_i, pos:end] = 1.0

        # 3. Batched Continuous-Time Liquid Audio (`spec [N_a, 24, 32]`, `dts [N_a, 24]`)
        if media_pack.get("audio_spec") is not None and len(media_pack["audio_spans"]) > 0:
            aspec = media_pack["audio_spec"].to(device=device, dtype=torch.float32, non_blocking=True)
            adts = media_pack["audio_dts"].to(device=device, dtype=torch.float32, non_blocking=True)
            a_pulses = self.audio_enc(aspec, adts).to(dtype=dtype)  # [N_a, 4, d_embed]
            for i, (b_i, pos) in enumerate(media_pack["audio_spans"]):
                end = min(seq_len, pos + N_AUDIO_PULSES)
                n_put = end - pos
                if n_put > 0:
                    override[b_i, pos:end] = a_pulses[i, :n_put]
                    mask[b_i, pos:end] = 1.0

        return override, mask


# ==============================================================================
# 1. `WeaveCortexConfig` & Guarded Rich-Club Topology
# ==============================================================================
ALLOMETRIC_FFN_MODES: Tuple[str, ...] = ("uniform", "slim_fast_fat_slow")


def solve_allometric_ffn_widths(
    num_columns: int,
    nodes_per_layer: int,
    n_districts: int,
    d_ff: int,
    fast_frac: float = 0.25,
    fast_dff_ratio: float = 0.50,
    d_ff_fast_override: Optional[int] = None,
    d_ff_slow_override: Optional[int] = None,
) -> Dict[str, int]:
    """Solves exact or near-exact Iso-Param Allometric FFN widths `(d_ff_fast, d_ff_slow)` across
    the district-aligned Fast/Sensory Zone (`0 .. P_fast-1`, `P_fast = D_fast * P_d >= W`) and
    Deep Associative Zone (`P_fast .. P-1`, `P_slow = P - P_fast`) so that:
        `P_fast * d_ff_fast + P_slow * d_ff_slow == P * d_ff` (`0.00%` MLP parameter delta!).

    For any multiple-of-16 `d_ff` and `fast_frac=0.25` (`1:3` zone split), number theory (`a + 3b = 4m`)
    guarantees an EXACT `0`-parameter-delta solution where BOTH `d_ff_fast` and `d_ff_slow` are multiples of `16`!
    """
    P = int(num_columns)
    W = int(nodes_per_layer)
    D = int(n_districts)
    assert D >= 2 and P % D == 0, f"Allometric FFN requires n_districts >= 2 dividing P={P}, got D={D}"
    P_d = P // D
    l0_dists = max(1, (W + P_d - 1) // P_d)
    assert l0_dists < D, f"Allometric FFN requires at least 1 non-L0 district: l0_dists={l0_dists}, D={D}"
    D_fast = min(D - 1, max(l0_dists, int(round(float(D) * float(fast_frac)))))
    P_fast = D_fast * P_d
    P_slow = P - P_fast

    if int(d_ff) <= 0:
        return {
            "d_fast": int(D_fast),
            "d_slow": int(D - D_fast),
            "p_fast": int(P_fast),
            "p_slow": int(P_slow),
            "d_ff_fast": 0,
            "d_ff_slow": 0,
            "mlp_width_unit_delta": 0,
        }

    if d_ff_fast_override is not None and d_ff_slow_override is not None:
        df_f = int(d_ff_fast_override)
        df_s = int(d_ff_slow_override)
        return {
            "d_fast": int(D_fast),
            "d_slow": int(D - D_fast),
            "p_fast": int(P_fast),
            "p_slow": int(P_slow),
            "d_ff_fast": df_f,
            "d_ff_slow": df_s,
            "mlp_width_unit_delta": int(P_fast * df_f + P_slow * df_s - P * int(d_ff)),
        }

    dff_i = int(d_ff)
    target_units = P * dff_i
    ideal_fast = max(4.0, float(dff_i) * float(fast_dff_ratio))

    align_tiers = [16, 8, 4, 2, 1] if dff_i >= 32 else ([8, 4, 2, 1] if dff_i >= 16 else [2, 1])
    best_pair: Optional[Tuple[int, int]] = None
    best_key: Optional[Tuple[int, int, float]] = None

    for tier_idx, align in enumerate(align_tiers):
        min_w = max(align, 16 if (dff_i >= 32 and align >= 8) else align)
        max_fast = max(min_w, dff_i)
        for df_f in range(min_w, max_fast + align, align):
            if df_f > dff_i:
                break
            rem = target_units - P_fast * df_f
            if rem <= 0:
                continue
            raw_s = float(rem) / float(P_slow)
            s_lo = max(min_w, (int(math.floor(raw_s)) // align) * align)
            for df_s in (s_lo, s_lo + align):
                if df_s < min_w:
                    continue
                unit_err = abs(P_fast * df_f + P_slow * df_s - target_units)
                ratio_err = abs((float(df_f) / float(dff_i)) - float(fast_dff_ratio))
                # Strongly prefer exact 0-param error in the coarsest (16-aligned) tier within +-0.06 of target ratio
                tier_pen = tier_idx if ratio_err <= 0.06 else (tier_idx + 10)
                cand_key = (unit_err, tier_pen, ratio_err)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_pair = (df_f, df_s)
        if best_key is not None and best_key[0] == 0 and best_key[1] == tier_idx:
            break

    assert best_pair is not None
    df_f, df_s = best_pair
    return {
        "d_fast": int(D_fast),
        "d_slow": int(D - D_fast),
        "p_fast": int(P_fast),
        "p_slow": int(P_slow),
        "d_ff_fast": int(df_f),
        "d_ff_slow": int(df_s),
        "mlp_width_unit_delta": int(P_fast * df_f + P_slow * df_s - target_units),
    }


@dataclass
class WeaveCortexConfig:
    vocab_size: int = 24576
    max_seq_len: int = 4096
    d_embed: int = 512
    n_endo_heads: int = 5
    d_sub: int = 64
    n_unitary_heads: int = 2
    d_sym: int = 320
    d_int: int = 128
    m_hub: int = 32
    d_hub: int = 128
    n_hub_heads: int = 4
    n_layers: int = 16
    nodes_per_layer: int = 40          # P = 640 columns, (640 - 40) * 128 = 76,800 >= 24,576!
    n_districts: int = 32              # 32 districts of P_d = 20 columns
    k_active_districts: int = 8        # 8 / 32 = 25.0% active cortical sparsity (160 active d=128 cols/tok)
    d_node: int = 128
    d_ff: int = 296
    bg_rank: int = 128
    max_ticks: int = 3
    # --- 5 Decoupled Scaling Locks ---
    k_grown_neurons: int = 16
    col_align_dim: int = 32
    d_cort_mem: int = 32
    dend_rank: int = 32
    cort_mem_max_decay: float = 0.999
    init_hub_slot_temp: float = 6.0
    use_hub_qk_norm: bool = False      # Optional lightweight zero-param Hub QK-Norm (default False for legacy ckpt parity; ON for 184M-BPE anti-HUB_SLOT_COLLAPSE!)
    halt_theta_min: float = 0.22
    halt_theta_span: float = 0.42
    # --- Physiological Dead-Zone Homeostasis & Causal Boundary Hygiene ---
    homeo_ema_decay: float = 0.99      # Slow ~100-tick window (0.95 20-step smooth window when use_damped_homeostasis=True!)
    homeo_min_rate: float = 0.08       # 8% starvation floor
    homeo_max_rate: float = 0.60       # Monopoly ceiling (0.55 association ceiling when use_damped_homeostasis=True!)
    homeo_l0_max_rate: float = 0.85    # Primary sensory L0 ceiling for first ceil(W/P_d) districts in R128D v3
    homeo_lr: float = 0.08             # Restoring integral gain (0.05 when use_damped_homeostasis=True!)
    homeo_leak: float = 0.9995         # In-band gentle relaxation (1.0 outside band!)
    homeo_bias_clamp: float = 4.5      # ±4.5 clamp in R128D v3 (4/16 worst-case gap 6.0 > 5.0 = 2*2.5, zero absorbing trap!)
    use_damped_homeostasis: bool = False  # R128D v3 per-token RMS + L0-aware damped anti-overshoot homeostasis!
    use_macrocolumn_shared_ffn: bool = False  # R128E E1: District-local shared gray-matter FFN basis (exact 0 extra params!)
    reset_state_on_eos: bool = True    # Prevents slow `0.999` cort_mem / Hub / unitary B_t bleeding across `<|eos|>`!
    eos_token_id: int = 0              # `<|endoftext|>` in `tokenizer_bilingual_v24576`
    use_flux_halting_damping: bool = True
    use_sensory_stem: bool = False     # Set True in multimodal DDP training (`DualPathwayRetina + LiquidAudio`)
    sensory_width_mult: float = 1.0    # Proportional sensory stem channel width across 1m..184m (`1.0` at 184m!)
    # --- Charter & Biophysics Flags ---
    d_pure_field: int = 0              # Strictly 0: 100% grown K-neuron local cortical readout, ZERO [d, V] LM Head!
    use_cortical_cross_token_memory: bool = True
    use_inter_tick_cort_mem: bool = False  # Default False (PreTick0: +49.6% faster, 0 Tick-0 amnesia, unbounded cross-token depth!)
    use_predictive_residual_backflow: bool = True
    use_sensorimotor_mirror_territory: bool = True
    use_cortical_axon_bridge: bool = True
    use_divisive_prob_halting: bool = True
    use_normed_dist_feat: bool = True
    use_homeostatic_districts: bool = True
    bionic_skim_eps: float = 0.0       # Strictly 0.0: zero skimming shortcuts!
    metabolic_spike_cost: float = 0.0  # Strictly 0.0: 100% pure Cross-Entropy!
    ponder_lambda: float = 0.0
    var_tick_ce_weight: float = 0.0
    e_max_reversal: float = 8.0
    logit_reversal_softcap: float = 0.0  # R128I v2 biophysical reversal softcap (e.g. 30.0 * tanh(v / 30.0); 0.0 = legacy off)
    voltage_gain_max: float = 20.0       # R128I v2 0D scalar voltage gain ceiling (e.g. 4.0; 20.0 = legacy default)
    use_epistemic_homeo_skimming: bool = False  # R128N: Charter-pure (0.0 aux loss) intrinsic epistemic certainty + homeostatic skimming
    skim_homeo_min_rate: float = 0.15    # R128N physiological min early-skim fraction (< skim_early_tick_cutoff)
    skim_homeo_max_rate: float = 0.35    # R128N physiological max early-skim fraction (< skim_early_tick_cutoff)
    skim_homeo_lr: float = 0.04          # R128N damped integral restoring gain on homeo_halt_theta
    skim_beta_phys: float = 8.0          # R128N steep biophysical integrate-and-fire slope (6 * 8.0 = 48.0)
    skim_theta_min: float = -0.05        # Unchoked lower bound on homeo_halt_theta (lets V=24576 BPE stopwords skim in 1-2 ticks)
    skim_early_tick_cutoff: float = 2.25 # True 1-2 tick early-skim cutoff (prevents soft exp_t~2.45 false satisfaction)
    rich_club_hubs: int = 40
    rich_club_rewiring_frac: float = 0.22
    bg_vitality_scale: float = 0.55
    freeze_stiefel_col_align: bool = True
    use_safe_fp8: bool = False         # Default False (100% Pure BF16 per Gate-3 poison test!)
    # R131 Pure-Blood Zero-Extra-Matrix Multi-Pulse Byte Burst (`+0` params, `+0` [d, V] heads!)
    multi_pulse_k: int = 1             # 1 = standard single-byte wave; 3 = emit t+1, t+2, t+3 from same cortical wave
    multi_pulse_w2: float = 0.25       # Self-predictive LM loss weight for post-spike pulse t+2
    multi_pulse_w3: float = 0.10       # Self-predictive LM loss weight for post-spike pulse t+3
    # R133 v7 Parallel Causal Saccade Cortical Engine (`+0` trainable params, `0.0` aux loss, `d_ff` uncut!)
    use_cortical_wave_cadence: bool = False
    wave_k_active_intra: int = 6
    wave_min_bytes: int = 2
    wave_max_ascii_bytes: int = 4
    wave_hard_cap_bytes: int = 4
    wave_target_fire_min: float = 0.20
    wave_target_fire_max: float = 0.28
    # R145 Multi-Timescale Hierarchical Slow-Clock Cortex (`+0` trainable params, `0.0` aux loss, default False!)
    use_hierarchical_slow_clock: bool = False
    slow_clock_mode: str = "surprise"  # "fixed" | "surprise"
    slow_clock_period: int = 4
    slow_clock_fast_districts: int = 0
    slow_clock_k_fast: int = 0
    slow_clock_k_slow: int = 0
    slow_clock_min_span: int = 2
    slow_clock_max_span: int = 7
    slow_clock_target_min: float = 0.23
    slow_clock_target_max: float = 0.27
    # R152 Zero-Shock Graftable Cortical Upgrades (`+0` decode state bytes, `0.0` aux loss, `Step-0 Δloss == 0.0`!)
    use_tick0_cortical_vres: bool = False
    use_hub_headwise_gate: bool = False
    use_hub_head_gate: bool = False
    # R153 Long-Horizon Memory Unchoking & True-Erasure Decoupled Delta-Rule (all default False for 0.0 diff vs main)
    unchoke_long_memory: bool = False
    revive_unitary_bt: bool = False
    unchoke_cort_mem: bool = False
    endo_decoupled_kv: bool = False
    use_endo_wakeup_gate: bool = False
    # R155 Allometric Heterogeneous Cortical FFN (`"uniform"` default; `"slim_fast_fat_slow"` = slim sensory + fat associative)
    allometric_ffn_mode: str = "uniform"
    allometric_fast_frac: float = 0.25
    allometric_fast_dff_ratio: float = 0.50
    d_ff_fast_override: Optional[int] = None
    d_ff_slow_override: Optional[int] = None
    # R157 Postnatal Dynamic White-Matter Structural Plasticity (`+0` params, `+0` FLOPs, `+0` state bytes, `0.0` aux loss!)
    use_dynamic_white_matter: bool = False
    wm_plastic_slots: str = "slot1"         # "slot1" (e=1 only; e=0,2 anchored) or "slots12" (e in {1,2}; e=0 anchored)
    wm_plastic_until_frac: float = 0.30     # Postnatal critical period end fraction (e.g. 0.30; 0.90 for nolock ablation)
    wm_myelination_lock: bool = True        # Freeze connectome after critical period & cap per-synapse/network rewires
    wm_max_rewire_frac: float = 0.3334      # Max fraction of total 3P edges rewired under myelination lock (<= 1/3)
    wm_dead_util_thresh: float = 0.14       # Dormant synapse share ceiling (< 1/3 = 0.3333; sorted ascending so <5%/<8% pruned first)
    wm_birth_share: float = 0.04            # Zero-shock birth routing share (~4% -> log-odds ~ -2.5 when siblings at 0)
    wm_ema_decay: float = 0.90              # Physiological EMA decay on sampled steps
    wm_sketch_dim: int = 32                 # Cross-column functional coupling sketch width r_proj
    wm_rewire_cooldown_triggers: int = 2    # Newborn sprout grace triggers exempt from pruning (stops 4%<14% thrashing)
    wm_max_rewires_per_edge: int = 2        # Per-slot lifetime rewire cap in unlocked mode (0 = unlimited)
    # Arm E: Zero-Auxiliary-Loss Threshold Ignition + Lateral White-Matter Excitation + Metabolic Thermostat (default False!)
    use_threshold_ignition: bool = False
    threshold_ignition_target_frac: float = 0.0   # <=0 defaults to k_active_districts / n_districts
    threshold_ignition_lr: float = 0.04
    threshold_ignition_deadzone: float = 0.01
    # Arm E v2 opt-in 2x2 ablation flags (both default False -> exact legacy Arm E clamp(-8,8) + L1 w_norm!)
    use_ti_thermostat_v2: bool = False            # Soft-bound logits 8*tanh(x/8) + theta clamp(-32,32) + lr=0.08 + same_sign gate + 0.01 floor
    use_ti_resonance_gate: bool = False           # Non-diluting tanh(a / tau) gate + full 100% natural ignition (w_norm stays bounded simplex for W_lat)
    ti_resonance_tau: float = 0.30                # Step-0 amplitude matching scale for tanh(a / tau)
    ti_max_active_frac: float = 1.0               # Default 1.0 (untruncated 100% full-brain ignition allowed; optional <1.0 top-u cap)
    # Threshold-Ignition Feedback Switches (all default False / 0.0 -> 0 state_dict diff!)
    use_ti_axon_wake: bool = False                # Working-memory axon spotlight awakening (zero-mean per-district raw_axon RMS)
    use_ti_err_ignite: bool = False               # Predictive-residual global recruitment (token-independent EMA-normalized err_energy)
    use_ti_avalanche_lateral: bool = False        # Wave-2 A2: Unchoke cross-tick lateral pulse from simplex w_norm (sum=1) to active_gates / sqrt(D)
    use_ti_density_norm_lateral: bool = False     # R167: Scale avalanche lateral pulse by min(4.0, 0.25/max(p_tgt,0.05)) for sparse p_target < 0.25
    ti_starve_revive_mult: float = 1.0            # R167: Zero-aux-loss downward theta revival boost for starved districts (< 0.25*p_tgt)
    use_ti_norm_reflex: bool = False              # Wave-3 A3: Dimensionless voltage-aligned reflex scaling by per-token cross-district std(u_base)
    ti_reflex_gain: float = 0.0                   # Wave-2/3 A2/A3: Gradient-free physiological LC-NE threshold-lowering reflex on relu(err_z) (+0 params)
    ti_reflex_deadzone: float = 0.0               # Phase D-1 R161-B: Deadzone on err_z before LC-NE reflex activates (0.0 = legacy relu(err_z))
    ti_reflex_power: float = 1.0                  # Phase D-1 R161-B: Nonlinear exponent on relu(err_z - deadzone) (1.0 = linear, >1.0 = superlinear p95/p99 burst)
    ti_reflex_mode: str = "relu"                  # Phase D-2 R162-B: "relu" (default) | "signed" | "topo_wm" | "signed_topo_wm" (0 aux loss, .detach())
    ti_flux_reflex_gain: float = 0.0              # R164-A1: Inter-Tick Epistemic Flux Recruitment on tick >= 1 (+0 params, +0 state bytes)
    ti_n_null_districts: int = 0                  # R164-A2: AdaMoE-style Null-District Spherical Unlock (+0 FLOPs, +0 state bytes)
    use_clean_bt_query: bool = False              # Wave-2 B2: Feed clean pre-Hub x_in (uncontaminated by fat Spatial Hub) to anchor_direct_q
    use_steep_slow_bt_gate: bool = False          # Wave-2 B2: Steep register write-protect init (alpha=4.0, beta=-3.0) on slow unitary B_t heads
    # R159-A: Softmax-Free Sparse Threshold Spatial Hub Read/Write (`ReLU^2` + clamped norm, default False!)
    use_hub_sparse_threshold: bool = False
    hub_sparse_init_theta: float = 0.0
    # Exp 2: Prediction-Residual / Retrieval-Residual Surprise-Gated Write (0.0 aux loss, default False!)
    use_surprise_gated_write: bool = False
    surprise_write_mode: str = "both"  # "bt_only" | "hub_only" | "both"
    # R172-J (Solution 2): Symmetric Surprise-Gated Key Eligibility (`gk_eff *= g_bt`, `ge_eff = 1 - g_bt*(1 - ge)`, +0 params/state)
    use_surprise_gated_key_elig: bool = False
    # R160 (R142b): Opt-In Local Lateral-Inhibition Readout + Learnable Scalar Self-Normalizer (0.0 aux loss, default False!)
    use_r160_local_readout: bool = False
    r160_k_local: int = 512
    # Phase A-6 (§5.2.1 & §5.2.2): Zero-Aux-Loss Long-Range Recall Upgrades (default False!)
    use_long_recall_slow_memory: bool = False
    use_bt_contextual_key: bool = False
    # R163-A: 100% Native In-Cortex Head-Selective Semantic-Key & Read-Gated `B_t` + Householder Overwrite (default False!)
    use_bt_head_selective_recall: bool = False
    use_bt_householder_beta: bool = False
    # R163-C: 100% Native In-Cortex Sharp-Key Long-Horizon Chaining Head(s) (opt-in, default False!)
    use_bt_sharp_chain_heads: bool = False
    bt_sharp_chain_lock_literal: bool = False
    # R163-D: Multi-Head Sharp-Key Chaining + Write-Protected Role B + Decoupled 1-Hop Query Anchor (opt-in, default 0/False!)
    bt_sharp_chain_n_heads: int = 0
    bt_sharp_chain_beta_bias: float = 0.0
    use_bt_decoupled_1hop_query: bool = False
    # Cortex v3.1 (Block B1): tick>=1 cortical h_ctrl re-query of B_t (zero-init, +0 state bytes, 100% parallel scan)
    use_bt_read_ctrl: bool = False
    # Cortex v3.2 (Road B): Two-Stage Cortex Deep Write Key (+0 state bytes, 100% parallel scan, v_sub == s_sub!)
    use_bt_two_stage_deep_write: bool = False
    use_bt_deep_dyn_ge: bool = False
    # Cortex v3.3 Memory Modes:
    #   "linear"           : standard v3.2 Rank-1 DeltaNet matrix B_t
    #   "deltaproduct_nh2" : n_h=2 normalized multi-step Householder reflections (+0 state bytes)
    bt_memory_mode: str = "linear"
    seed: int = 2026

    def __post_init__(self) -> None:
        if self.use_hub_head_gate or self.use_hub_headwise_gate:
            self.use_hub_headwise_gate = True
            self.use_hub_head_gate = True
        if self.unchoke_long_memory:
            self.revive_unitary_bt = True
            self.unchoke_cort_mem = True
        if self.use_long_recall_slow_memory:
            self.cort_mem_max_decay = max(float(self.cort_mem_max_decay), 0.99985)
        if self.use_bt_deep_dyn_ge:
            assert self.use_bt_two_stage_deep_write, "use_bt_deep_dyn_ge requires use_bt_two_stage_deep_write=True"
        if self.use_bt_two_stage_deep_write:
            assert int(self.max_ticks) >= 2, (
                f"use_bt_two_stage_deep_write requires max_ticks >= 2, got max_ticks={self.max_ticks}"
            )
            if not self.use_bt_head_selective_recall:
                self.use_bt_contextual_key = True
        self.d_sym = int(self.n_endo_heads) * int(self.d_sub)
        assert self.d_pure_field == 0, "WeaveCortex strictly enforces pure-blood d_pure_field == 0 (zero [d, V] LM Head)!"
        assert self.bionic_skim_eps == 0.0, "WeaveCortex forbids bionic_skim_eps > 0!"
        assert self.metabolic_spike_cost == 0.0, "WeaveCortex forbids non-zero metabolic_spike_cost!"
        assert self.ponder_lambda == 0.0 and self.var_tick_ce_weight == 0.0
        assert self.wm_plastic_slots in ("slot1", "slots12"), f"Invalid wm_plastic_slots={self.wm_plastic_slots!r}"
        assert self.surprise_write_mode in ("bt_only", "hub_only", "both"), (
            f"Invalid surprise_write_mode={self.surprise_write_mode!r}; expected 'bt_only', 'hub_only', or 'both'"
        )
        assert self.bt_memory_mode in ("linear", "deltaproduct_nh2"), (
            f"Invalid bt_memory_mode={self.bt_memory_mode!r}"
        )
        if self.bt_memory_mode != "linear":
            assert self.use_bt_two_stage_deep_write, (
                f"bt_memory_mode={self.bt_memory_mode!r} requires use_bt_two_stage_deep_write=True"
            )
        assert int(self.r160_k_local) >= 16, f"r160_k_local must be >= 16, got {self.r160_k_local}"
        assert 0.0 <= float(self.wm_plastic_until_frac) <= 1.0
        assert 0.005 <= float(self.wm_birth_share) < 0.30
        assert int(self.wm_sketch_dim) >= 8
        assert self.num_columns % self.n_districts == 0
        assert self.d_hub % self.n_hub_heads == 0 and self.d_hub % 2 == 0
        assert not (self.use_cortical_wave_cadence and self.use_hierarchical_slow_clock), (
            "use_cortical_wave_cadence and use_hierarchical_slow_clock are mutually exclusive!"
        )
        assert self.slow_clock_mode in ("fixed", "surprise"), f"Unknown slow_clock_mode={self.slow_clock_mode!r}"
        assert int(self.slow_clock_period) >= 1, f"slow_clock_period must be >= 1, got {self.slow_clock_period}"
        assert self.allometric_ffn_mode in ALLOMETRIC_FFN_MODES, (
            f"Unknown allometric_ffn_mode={self.allometric_ffn_mode!r}; choose from {ALLOMETRIC_FFN_MODES}"
        )
        if self.allometric_ffn_mode != "uniform":
            assert not self.use_macrocolumn_shared_ffn, (
                "allometric_ffn_mode != 'uniform' is mutually exclusive with use_macrocolumn_shared_ffn=True"
            )
            assert 0.0 < float(self.allometric_fast_frac) < 1.0
            assert 0.0 < float(self.allometric_fast_dff_ratio) <= 1.0
        # Unconditional Charter Territory Invariant (`AGENTS.md §1.1.3`): ZERO crowded-territory backdoors!
        non_l0_neurons = (self.num_columns - self.nodes_per_layer) * self.d_node
        assert non_l0_neurons >= self.vocab_size, (
            f"Charter territory guardrail violated: non_l0_neurons={non_l0_neurons} < vocab_size={self.vocab_size} "
            f"(avg {self.vocab_size * self.k_grown_neurons / max(1, non_l0_neurons):.1f} words/neuron!). "
            f"Pair small models with scale-matched vocab_size (e.g. V=2048 at 1m, V=3458 at 5m/10m, V=24576 at >=30m)."
        )
        r_act = float(self.k_active_districts) / float(max(1, self.n_districts))
        if self.use_damped_homeostasis and (
            self.homeo_ema_decay == 0.99
            and self.homeo_min_rate == 0.08
            and self.homeo_max_rate == 0.60
            and self.homeo_lr == 0.08
        ):
            self.homeo_ema_decay = 0.95
            self.homeo_min_rate = round(0.32 * r_act, 4)
            self.homeo_max_rate = min(0.85, round(2.2 * r_act, 4))
            self.homeo_l0_max_rate = 0.85
            self.homeo_lr = 0.05
            self.homeo_leak = 0.9995
            self.homeo_bias_clamp = 4.5
        elif (
            (not self.use_damped_homeostasis)
            and self.homeo_min_rate == 0.08
            and self.homeo_max_rate == 0.60
            and r_act < 0.25 - 1e-9
        ):
            self.homeo_min_rate = round(0.32 * r_act, 4)
            self.homeo_max_rate = min(0.85, round(2.4 * r_act, 4))
        assert 0.0 <= self.homeo_min_rate < self.homeo_max_rate <= 1.0

    @property
    def num_columns(self) -> int:
        return int(self.n_layers) * int(self.nodes_per_layer)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def resolve_allometric_ffn_geometry(self) -> Dict[str, int]:
        if self.allometric_ffn_mode == "uniform":
            P = self.num_columns
            return {
                "d_fast": 0,
                "d_slow": int(self.n_districts),
                "p_fast": 0,
                "p_slow": int(P),
                "d_ff_fast": int(self.d_ff),
                "d_ff_slow": int(self.d_ff),
                "mlp_width_unit_delta": 0,
            }
        return solve_allometric_ffn_widths(
            num_columns=self.num_columns,
            nodes_per_layer=self.nodes_per_layer,
            n_districts=self.n_districts,
            d_ff=self.d_ff,
            fast_frac=self.allometric_fast_frac,
            fast_dff_ratio=self.allometric_fast_dff_ratio,
            d_ff_fast_override=self.d_ff_fast_override,
            d_ff_slow_override=self.d_ff_slow_override,
        )

    @classmethod
    def exact_param_count_for_dff(cls, base_kwargs: Dict[str, Any], d_ff: int) -> int:
        kw = dict(base_kwargs)
        kw["d_ff"] = int(d_ff)
        c = cls(**kw)
        P = c.num_columns
        W = c.nodes_per_layer
        d = c.d_node
        D = c.n_districts
        V = c.vocab_size
        de = c.d_embed
        ds = c.d_sym
        di = c.d_int
        dh = c.d_hub
        nh = c.n_hub_heads
        ke = c.n_endo_heads
        dsub = c.d_sub
        kg = c.k_grown_neurons
        dca = c.col_align_dim
        dcm = c.d_cort_mem
        dr = c.dend_rank
        bgr = c.bg_rank
        ctx_d = de + di
        ctrl_d = d + ctx_d + ds + di

        total = 0
        if c.use_sensory_stem:
            total += WeaveSensoryStem.exact_param_count(d_embed=de, d_mel=32, width_mult=c.sensory_width_mult)
        # 1. Sensory & symbol refinement
        total += V * de + de + (3 * de * de) + (de * ds)
        # 2. Spatial Hub + learnable hub_slot_log_temp + phase rotors
        total += (c.m_hub * de) + 1 + (de * de) + (de + 1) + ((de + ds) * dh)
        total += 2 * (dh * dh) + (de * dh) + (dh * de) + 2 * (de * (dh // 2) + (dh // 2))
        # 3. Linear charge integrator
        total += 2 * (de * di + di) + (de * di)
        # 4. Multi-timescale B_t + anchor
        total += 2 * (de * ke + ke) + ke + (ke * dsub)
        if c.endo_decoupled_kv:
            total += de * ds
        if c.use_bt_head_selective_recall:
            total += (de * ds) + (de * ke + ke)
        elif c.use_bt_contextual_key:
            total += de * ds + ke
        if c.use_endo_wakeup_gate and c.n_unitary_heads > 0:
            total += int(c.n_unitary_heads)
        if c.use_bt_decoupled_1hop_query:
            total += 1
        if c.use_bt_read_ctrl:
            total += d * ds
        if c.use_bt_two_stage_deep_write:
            total += d * de
        if c.use_bt_deep_dyn_ge:
            total += d * ds
        if c.use_bt_head_selective_recall:
            total += (de * dh) + (de * nh + nh) + (de * ds) + (de * (ke * 3) + (ke * 3))
        else:
            total += (de * dh) + (de * nh + nh) + (de * ds) + (de * 3 + 3)
        # 5. Thalamic priming + L0 + cortical columns
        total += (ctx_d * bgr) + (bgr * P * d) + (ctx_d * W * d)
        total += (P * d) + (P * d * 3) + (P * 3)
        total += (P * d * dr) + (P * dr * d) + (P * d)
        total += (P * (2 * d) * (2 * d)) + (P * 2 * d)
        if c.allometric_ffn_mode == "slim_fast_fat_slow":
            ag = c.resolve_allometric_ffn_geometry()
            pf, ps = ag["p_fast"], ag["p_slow"]
            dff_f, dff_s = ag["d_ff_fast"], ag["d_ff_slow"]
            total += (P * d) + (pf * d * 2 * dff_f) + (pf * dff_f * d) + (ps * d * 2 * dff_s) + (ps * dff_s * d)
        else:
            total += (P * d) + (P * d * 2 * c.d_ff) + (P * c.d_ff * d)
        total += (P * d * dca) + (D * dca * d)
        # 6. Per-tick controllers & halting (+ learnable flux_halt_drive)
        hop_ctrl_params = (2 * (ctrl_d * ke + ke)) if c.use_bt_head_selective_recall else (ctrl_d * 1 + 1)
        D_router = D + (max(0, int(c.ti_n_null_districts)) if c.use_threshold_ignition else 0)
        total += (ctrl_d * D_router + D_router) + hop_ctrl_params + (ctrl_d * ds) + ((ds + di) * W * d)
        total += (ctrl_d * di + di) + (di * di + di) + (di * 1 + 1) + 2
        if c.use_flux_halting_damping:
            total += 1
        # 7. Grown K-neuron territories + axon bridge + mirror
        total += (V * kg) + 1 + V + (P * d * ds) + 1
        if c.use_sensorimotor_mirror_territory:
            total += (de * kg + kg) + 1
        # 8. Cross-token cortical memory
        if c.use_cortical_cross_token_memory:
            total += (P * d * dcm) + (P * dcm * d) + (P * dcm) + (de * P + P)
        # 9. Top-down predictive residual backflow
        if c.use_predictive_residual_backflow:
            total += (D * dca * de + de) + (de * W * d) + 2
        # 10. R152 Zero-Shock Graftable Upgrades
        if c.use_tick0_cortical_vres:
            total += D
        if c.use_hub_headwise_gate:
            total += de * nh + nh
        return int(total)

    @classmethod
    def preset_184m_v24576(
        cls,
        vocab_size: int = 24576,
        max_seq_len: int = 4096,
        max_ticks: int = 3,
        live_mem_preset: str = "r122_sweet",
        n_endo_heads: Optional[int] = None,
        m_hub: Optional[int] = None,
        d_hub: Optional[int] = None,
        d_ff_override: Optional[int] = None,
        target_params: int = 184_000_000,
        align_dff_multiple: int = 16,
        use_safe_fp8: bool = False,
        use_hub_qk_norm: bool = False,
        use_sensory_stem: bool = False,
        reset_state_on_eos: bool = True,
        seed: int = 2026,
    ) -> "WeaveCortexConfig":
        presets = {
            "r122_sweet": (5, 32, 128),
            "balanced_200kb": (6, 32, 192),
            "flagship_235kb": (8, 32, 256),
            "expanded_300kb": (8, 64, 256),
        }
        if live_mem_preset not in presets:
            raise ValueError(f"Unknown live_mem_preset={live_mem_preset!r}; choose from {list(presets)}")
        p_ke, p_mh, p_dh = presets[live_mem_preset]
        ke = int(n_endo_heads if n_endo_heads is not None else p_ke)
        mh = int(m_hub if m_hub is not None else p_mh)
        dh = int(d_hub if d_hub is not None else p_dh)
        ku = 0 if ke <= 1 else max(1, round(ke / 3.0))

        base_kw: Dict[str, Any] = dict(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            d_embed=512,
            n_endo_heads=ke,
            d_sub=64,
            n_unitary_heads=ku,
            d_int=128,
            m_hub=mh,
            d_hub=dh,
            n_hub_heads=4,
            n_layers=16,
            nodes_per_layer=40,
            n_districts=32,
            k_active_districts=8,
            d_node=128,
            bg_rank=128,
            max_ticks=int(max_ticks),
            k_grown_neurons=16,
            col_align_dim=32,
            d_cort_mem=32,
            dend_rank=32,
            cort_mem_max_decay=0.999,
            init_hub_slot_temp=6.0,
            halt_theta_min=0.22,
            halt_theta_span=0.42,
            reset_state_on_eos=bool(reset_state_on_eos),
            use_sensory_stem=bool(use_sensory_stem),
            use_hub_qk_norm=bool(use_hub_qk_norm),
            use_safe_fp8=bool(use_safe_fp8),
            seed=int(seed),
        )
        if d_ff_override is not None:
            base_kw["d_ff"] = int(d_ff_override)
            return cls(**base_kw)

        n0 = cls.exact_param_count_for_dff(base_kw, d_ff=0)
        per_dff = 640 * 3 * 128  # P * 3 * d_node = 245,760 params per d_ff
        raw_dff = max(64, round((target_params - n0) / float(per_dff)))
        mult = max(1, int(align_dff_multiple))
        cand_lo = max(64, (raw_dff // mult) * mult)
        cand_hi = cand_lo + mult
        # Strictly enforce `d_ff % align_dff_multiple == 0` (locks `d_ff=272` at 184M, never odd `265`!)
        best_dff = min(
            (cand_lo, cand_hi),
            key=lambda df: abs(cls.exact_param_count_for_dff(base_kw, df) - target_params),
        )
        base_kw["d_ff"] = int(best_dff)
        return cls(**base_kw)

    @classmethod
    def from_unified_scale(
        cls,
        scale: str = "184m",
        vocab_size: Optional[int] = None,
        max_seq_len: int = 4096,
        max_ticks: int = 3,
        target_params_override: Optional[int] = None,
        use_sensory_stem: bool = True,
        use_inter_tick_cort_mem: bool = False,
        cort_mem_max_decay: float = 0.999,
        use_damped_homeostasis: bool = False,
        use_macrocolumn_shared_ffn: bool = False,
        use_hub_qk_norm: bool = False,
        k_active_districts_override: Optional[int] = None,
        n_districts_override: Optional[int] = None,
        target_active_frac: Optional[float] = None,
        nodes_per_layer_override: Optional[int] = None,
        col_align_dim_override: Optional[int] = None,
        d_cort_mem_override: Optional[int] = None,
        k_grown_override: Optional[int] = None,
        use_safe_fp8: bool = False,
        align_dff_multiple: Optional[int] = None,
        d_ff_override: Optional[int] = None,
        n_endo_override: Optional[int] = None,
        m_hub_override: Optional[int] = None,
        d_hub_override: Optional[int] = None,
        logit_reversal_softcap: float = 0.0,
        voltage_gain_max: float = 20.0,
        use_epistemic_homeo_skimming: bool = False,
        skim_homeo_min_rate: float = 0.15,
        skim_homeo_max_rate: float = 0.35,
        skim_theta_min: float = -0.05,
        skim_early_tick_cutoff: float = 2.25,
        use_cortical_wave_cadence: bool = False,
        wave_k_active_intra: Optional[int] = None,
        wave_max_ascii_bytes: int = 4,
        wave_hard_cap_bytes: int = 4,
        use_hierarchical_slow_clock: bool = False,
        slow_clock_mode: str = "surprise",
        slow_clock_period: int = 4,
        slow_clock_fast_districts: int = 0,
        slow_clock_min_span: int = 2,
        slow_clock_max_span: int = 7,
        slow_clock_target_min: float = 0.23,
        slow_clock_target_max: float = 0.27,
        use_tick0_cortical_vres: bool = False,
        use_hub_headwise_gate: bool = False,
        use_hub_head_gate: bool = False,
        unchoke_long_memory: bool = False,
        revive_unitary_bt: bool = False,
        unchoke_cort_mem: bool = False,
        endo_decoupled_kv: bool = False,
        use_endo_wakeup_gate: bool = False,
        allometric_ffn_mode: str = "uniform",
        allometric_fast_frac: float = 0.25,
        allometric_fast_dff_ratio: float = 0.50,
        use_dynamic_white_matter: bool = False,
        wm_plastic_slots: str = "slot1",
        wm_plastic_until_frac: float = 0.30,
        wm_myelination_lock: bool = True,
        wm_max_rewire_frac: float = 0.3334,
        wm_dead_util_thresh: float = 0.14,
        wm_birth_share: float = 0.04,
        wm_ema_decay: float = 0.90,
        wm_sketch_dim: int = 32,
        wm_rewire_cooldown_triggers: int = 2,
        wm_max_rewires_per_edge: int = 2,
        use_threshold_ignition: bool = False,
        threshold_ignition_target_frac: float = 0.0,
        threshold_ignition_lr: float = 0.04,
        threshold_ignition_deadzone: float = 0.01,
        use_ti_thermostat_v2: bool = False,
        use_ti_resonance_gate: bool = False,
        ti_resonance_tau: float = 0.30,
        ti_max_active_frac: float = 1.0,
        use_ti_axon_wake: bool = False,
        use_ti_err_ignite: bool = False,
        use_ti_avalanche_lateral: bool = False,
        use_ti_density_norm_lateral: bool = False,
        ti_starve_revive_mult: float = 1.0,
        use_ti_norm_reflex: bool = False,
        ti_reflex_gain: float = 0.0,
        ti_reflex_deadzone: float = 0.0,
        ti_reflex_power: float = 1.0,
        ti_reflex_mode: str = "relu",
        ti_flux_reflex_gain: float = 0.0,
        ti_n_null_districts: int = 0,
        use_clean_bt_query: bool = False,
        use_steep_slow_bt_gate: bool = False,
        use_hub_sparse_threshold: bool = False,
        hub_sparse_init_theta: float = 0.0,
        use_surprise_gated_write: bool = False,
        surprise_write_mode: str = "both",
        use_surprise_gated_key_elig: bool = False,
        use_r160_local_readout: bool = False,
        r160_k_local: int = 512,
        use_long_recall_slow_memory: bool = False,
        use_bt_contextual_key: bool = False,
        use_bt_head_selective_recall: bool = False,
        use_bt_householder_beta: bool = False,
        use_bt_sharp_chain_heads: bool = False,
        bt_sharp_chain_lock_literal: bool = False,
        bt_sharp_chain_n_heads: int = 0,
        bt_sharp_chain_beta_bias: float = 0.0,
        use_bt_decoupled_1hop_query: bool = False,
        use_bt_read_ctrl: bool = False,
        use_bt_two_stage_deep_write: bool = False,
        use_bt_deep_dyn_ge: bool = False,
        bt_memory_mode: str = "linear",
        reset_state_on_eos: bool = True,
        seed: int = 2026,
    ) -> Tuple["WeaveCortexConfig", Dict[str, Any]]:
        """Constructs `(WeaveCortexConfig, schedule_spec)` for ANY scale `1m | 5m | 10m | 30m | 184m | 1b | 5b | 10b`
        from the single closed-form Unified Scaling Recipe (`weave/weave_scaling_recipe.py`)."""
        from weave.weave_scaling_recipe import compute_unified_weave_recipe

        kw, sched = compute_unified_weave_recipe(
            scale=scale,
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            max_ticks=max_ticks,
            target_params_override=target_params_override,
            use_sensory_stem=use_sensory_stem,
            use_inter_tick_cort_mem=use_inter_tick_cort_mem,
            cort_mem_max_decay=cort_mem_max_decay,
            k_active_districts_override=k_active_districts_override,
            n_districts_override=n_districts_override,
            target_active_frac=target_active_frac,
            nodes_per_layer_override=nodes_per_layer_override,
            col_align_dim_override=col_align_dim_override,
            d_cort_mem_override=d_cort_mem_override,
            k_grown_override=k_grown_override,
            use_macrocolumn_shared_ffn=use_macrocolumn_shared_ffn,
            use_damped_homeostasis=use_damped_homeostasis,
            use_hub_qk_norm=use_hub_qk_norm,
            unchoke_long_memory=unchoke_long_memory,
            revive_unitary_bt=revive_unitary_bt,
            unchoke_cort_mem=unchoke_cort_mem,
            endo_decoupled_kv=endo_decoupled_kv,
            use_endo_wakeup_gate=use_endo_wakeup_gate,
            use_safe_fp8=use_safe_fp8,
            align_dff_multiple=align_dff_multiple,
            d_ff_override=d_ff_override,
            n_endo_override=n_endo_override,
            m_hub_override=m_hub_override,
            d_hub_override=d_hub_override,
            use_tick0_cortical_vres=use_tick0_cortical_vres,
            use_hub_headwise_gate=bool(use_hub_headwise_gate or use_hub_head_gate),
            use_hub_head_gate=bool(use_hub_headwise_gate or use_hub_head_gate),
            allometric_ffn_mode=allometric_ffn_mode,
            allometric_fast_frac=allometric_fast_frac,
            allometric_fast_dff_ratio=allometric_fast_dff_ratio,
            reset_state_on_eos=reset_state_on_eos,
            seed=seed,
        )
        kw["logit_reversal_softcap"] = float(logit_reversal_softcap)
        kw["voltage_gain_max"] = float(voltage_gain_max)
        kw["use_epistemic_homeo_skimming"] = bool(use_epistemic_homeo_skimming)
        kw["skim_homeo_min_rate"] = float(skim_homeo_min_rate)
        kw["skim_homeo_max_rate"] = float(skim_homeo_max_rate)
        kw["skim_theta_min"] = float(skim_theta_min)
        kw["skim_early_tick_cutoff"] = float(skim_early_tick_cutoff)
        kw["use_cortical_wave_cadence"] = bool(use_cortical_wave_cadence)
        eff_k_intra = (
            int(wave_k_active_intra)
            if (wave_k_active_intra is not None and int(wave_k_active_intra) > 0)
            else int(kw["k_active_districts"])
        )
        kw["wave_k_active_intra"] = eff_k_intra
        kw["wave_max_ascii_bytes"] = int(wave_max_ascii_bytes)
        kw["wave_hard_cap_bytes"] = int(wave_hard_cap_bytes)
        kw["use_hierarchical_slow_clock"] = bool(use_hierarchical_slow_clock)
        kw["slow_clock_mode"] = str(slow_clock_mode)
        kw["slow_clock_period"] = int(slow_clock_period)
        kw["slow_clock_fast_districts"] = int(slow_clock_fast_districts)
        kw["slow_clock_min_span"] = int(slow_clock_min_span)
        kw["slow_clock_max_span"] = int(slow_clock_max_span)
        kw["slow_clock_target_min"] = float(slow_clock_target_min)
        kw["slow_clock_target_max"] = float(slow_clock_target_max)
        kw["use_dynamic_white_matter"] = bool(use_dynamic_white_matter)
        kw["wm_plastic_slots"] = str(wm_plastic_slots)
        kw["wm_plastic_until_frac"] = float(wm_plastic_until_frac)
        kw["wm_myelination_lock"] = bool(wm_myelination_lock)
        kw["wm_max_rewire_frac"] = float(wm_max_rewire_frac)
        kw["wm_dead_util_thresh"] = float(wm_dead_util_thresh)
        kw["wm_birth_share"] = float(wm_birth_share)
        kw["wm_ema_decay"] = float(wm_ema_decay)
        kw["wm_sketch_dim"] = int(wm_sketch_dim)
        kw["wm_rewire_cooldown_triggers"] = int(wm_rewire_cooldown_triggers)
        kw["wm_max_rewires_per_edge"] = int(wm_max_rewires_per_edge)
        kw["use_threshold_ignition"] = bool(use_threshold_ignition)
        kw["threshold_ignition_target_frac"] = float(threshold_ignition_target_frac)
        kw["threshold_ignition_lr"] = float(threshold_ignition_lr)
        kw["threshold_ignition_deadzone"] = float(threshold_ignition_deadzone)
        kw["use_ti_thermostat_v2"] = bool(use_ti_thermostat_v2)
        kw["use_ti_resonance_gate"] = bool(use_ti_resonance_gate)
        kw["ti_resonance_tau"] = float(ti_resonance_tau)
        kw["ti_max_active_frac"] = float(ti_max_active_frac)
        kw["use_ti_axon_wake"] = bool(use_ti_axon_wake)
        kw["use_ti_err_ignite"] = bool(use_ti_err_ignite)
        kw["use_ti_avalanche_lateral"] = bool(use_ti_avalanche_lateral)
        kw["use_ti_density_norm_lateral"] = bool(use_ti_density_norm_lateral)
        kw["ti_starve_revive_mult"] = float(ti_starve_revive_mult)
        kw["use_ti_norm_reflex"] = bool(use_ti_norm_reflex)
        kw["ti_reflex_gain"] = float(ti_reflex_gain)
        kw["ti_reflex_deadzone"] = float(ti_reflex_deadzone)
        kw["ti_reflex_power"] = float(ti_reflex_power)
        kw["ti_reflex_mode"] = str(ti_reflex_mode)
        kw["ti_flux_reflex_gain"] = float(ti_flux_reflex_gain)
        kw["ti_n_null_districts"] = int(ti_n_null_districts)
        kw["use_clean_bt_query"] = bool(use_clean_bt_query)
        kw["use_steep_slow_bt_gate"] = bool(use_steep_slow_bt_gate)
        kw["use_hub_sparse_threshold"] = bool(use_hub_sparse_threshold)
        kw["hub_sparse_init_theta"] = float(hub_sparse_init_theta)
        kw["use_surprise_gated_write"] = bool(use_surprise_gated_write)
        kw["surprise_write_mode"] = str(surprise_write_mode)
        kw["use_surprise_gated_key_elig"] = bool(use_surprise_gated_key_elig)
        kw["use_r160_local_readout"] = bool(use_r160_local_readout)
        kw["r160_k_local"] = int(r160_k_local)
        kw["use_long_recall_slow_memory"] = bool(use_long_recall_slow_memory)
        kw["use_bt_contextual_key"] = bool(use_bt_contextual_key)
        kw["use_bt_head_selective_recall"] = bool(use_bt_head_selective_recall)
        kw["use_bt_householder_beta"] = bool(use_bt_householder_beta)
        kw["use_bt_sharp_chain_heads"] = bool(use_bt_sharp_chain_heads)
        kw["bt_sharp_chain_lock_literal"] = bool(bt_sharp_chain_lock_literal)
        kw["bt_sharp_chain_n_heads"] = int(bt_sharp_chain_n_heads)
        kw["bt_sharp_chain_beta_bias"] = float(bt_sharp_chain_beta_bias)
        kw["use_bt_decoupled_1hop_query"] = bool(use_bt_decoupled_1hop_query)
        kw["use_bt_read_ctrl"] = bool(use_bt_read_ctrl)
        kw["use_bt_two_stage_deep_write"] = bool(use_bt_two_stage_deep_write)
        kw["use_bt_deep_dyn_ge"] = bool(use_bt_deep_dyn_ge)
        kw["bt_memory_mode"] = str(bt_memory_mode)
        return cls(**kw), sched


def build_guarded_rich_club_topology(
    n_layers: int,
    nodes_per_layer: int,
    n_hubs: int = 40,
    rewiring_frac: float = 0.22,
    seed: int = 2026,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Builds 3-in-edge laminar + local-backflow cortical sheet and applies guarded Rich-Club rewiring
    with strict `self_loops == 0` and `min_out_deg >= 1` (AGENTS.md §4.2)."""
    out_nbrs_t, in_nbrs_t, _ = build_3regular_laminar_crystal(n_layers, nodes_per_layer, seed=seed)
    in_nbrs = in_nbrs_t.detach().cpu().numpy().copy()
    P = in_nbrs.shape[0]
    out_deg = np.bincount(in_nbrs.reshape(-1), minlength=P)
    hub_cols = np.linspace(nodes_per_layer, P - 1, num=max(1, min(n_hubs, P - nodes_per_layer)), dtype=int)

    rng = np.random.default_rng(seed)
    n_rewire = int(P * rewiring_frac)
    rewired = 0
    for p in rng.permutation(P):
        if rewired >= n_rewire:
            break
        old_src = int(in_nbrs[p, 1])
        new_hub = int(hub_cols[rng.integers(0, len(hub_cols))])
        if out_deg[old_src] > 1 and new_hub != p and (new_hub not in in_nbrs[p]):
            out_deg[old_src] -= 1
            out_deg[new_hub] += 1
            in_nbrs[p, 1] = new_hub
            rewired += 1

    self_loops = int(sum(int(p in in_nbrs[p]) for p in range(P)))
    min_out = int(out_deg.min())
    assert self_loops == 0, f"Topology invariant violated: self_loops={self_loops} != 0!"
    assert min_out >= 1, f"Topology invariant violated: min_out_deg={min_out} < 1!"

    stats = {
        "num_columns": int(P),
        "total_synapses": int(P * 3),
        "rewired_edges": int(rewired),
        "self_loops": self_loops,
        "min_out_deg": min_out,
        "max_out_deg": int(out_deg.max()),
        "mean_hub_out_deg": round(float(out_deg[hub_cols].mean()), 2),
    }
    return out_nbrs_t.clone(), torch.from_numpy(in_nbrs).to(dtype=in_nbrs_t.dtype), stats


# ==============================================================================
# 2. `WeaveCortex`: Standalone Cortical World & Language Model
# ==============================================================================
class WeavePersonalCapsule(nn.Module):
    """Hot-pluggable Camp 3 Personal Brain Card (`< 200 KB` FP32 / `< 100 KB` BF16).

    Supports three attachment modes (`0.000000` Step-0 identity diff at attach; NEVER mutates mother weights):
      - `dend_bias`:       Low-rank dendritic adapter + dendritic bias;
      - `ffn_lora`:        Low-rank microcolumn FFN `mlp_down` bypass;
      - `hybrid_dend_ffn`: Combined rank-1 dendritic + rank-1 FFN bypass (`< 200 KB`).
    """

    def __init__(self, mother: "WeaveCortex", mode: str = "hybrid_dend_ffn", scale_init: float = 0.02):
        super().__init__()
        self.mode = mode
        cfg = mother.cfg
        P, d, d_r, d_ff = cfg.num_columns, cfg.d_node, cfg.dend_rank, cfg.d_ff
        self._is_allometric = getattr(cfg, "allometric_ffn_mode", "uniform") == "slim_fast_fat_slow"

        if mode == "dend_bias":
            r_d = max(1, min(3, 36000 // max(1, P * (d_r + d))))
            self.dend_a = nn.Parameter(torch.randn(P, d_r, r_d) * (scale_init / math.sqrt(d_r)))
            self.dend_b = nn.Parameter(torch.zeros(P, r_d, d))
            self.dend_gamma_delta = nn.Parameter(torch.zeros(P, d))
        elif mode == "ffn_lora":
            if self._is_allometric:
                pf, ps = int(mother.p_fast), int(mother.p_slow)
                dff_f, dff_s = int(mother.d_ff_fast), int(mother.d_ff_slow)
                self.ffn_a_fast = nn.Parameter(torch.randn(pf, dff_f, 1) * (scale_init / math.sqrt(dff_f)))
                self.ffn_b_fast = nn.Parameter(torch.zeros(pf, 1, d))
                self.ffn_a_slow = nn.Parameter(torch.randn(ps, dff_s, 1) * (scale_init / math.sqrt(dff_s)))
                self.ffn_b_slow = nn.Parameter(torch.zeros(ps, 1, d))
            else:
                self.ffn_a = nn.Parameter(torch.randn(P, d_ff, 1) * (scale_init / math.sqrt(d_ff)))
                self.ffn_b = nn.Parameter(torch.zeros(P, 1, d))
            self.mlp_nw_delta = nn.Parameter(torch.zeros(P, d))
        elif mode == "hybrid_dend_ffn":
            self.dend_a = nn.Parameter(torch.randn(P, d_r, 1) * (scale_init / math.sqrt(d_r)))
            self.dend_b = nn.Parameter(torch.zeros(P, 1, d))
            self.dend_gamma_delta = nn.Parameter(torch.zeros(P, d))
            if self._is_allometric:
                pf, ps = int(mother.p_fast), int(mother.p_slow)
                dff_f, dff_s = int(mother.d_ff_fast), int(mother.d_ff_slow)
                self.ffn_a_fast = nn.Parameter(torch.randn(pf, dff_f, 1) * (scale_init / math.sqrt(dff_f)))
                self.ffn_b_fast = nn.Parameter(torch.zeros(pf, 1, d))
                self.ffn_a_slow = nn.Parameter(torch.randn(ps, dff_s, 1) * (scale_init / math.sqrt(dff_s)))
                self.ffn_b_slow = nn.Parameter(torch.zeros(ps, 1, d))
            else:
                self.ffn_a = nn.Parameter(torch.randn(P, d_ff, 1) * (scale_init / math.sqrt(d_ff)))
                self.ffn_b = nn.Parameter(torch.zeros(P, 1, d))
        else:
            raise ValueError(f"Unknown Camp 3 capsule mode={mode!r}")

    def size_kb(self) -> Dict[str, float]:
        n = sum(p.numel() for p in self.parameters())
        return {"params": n, "fp32_kb": round(n * 4.0 / 1024.0, 2), "bf16_kb": round(n * 2.0 / 1024.0, 2)}

    @contextlib.contextmanager
    def bind(self, mother: "WeaveCortex"):
        orig: Dict[str, nn.Parameter] = {}
        try:
            if self.mode in ("dend_bias", "hybrid_dend_ffn"):
                for name in ("dend_v", "dend_gamma"):
                    orig[name] = mother._parameters[name]
                    del mother._parameters[name]
                setattr(mother, "dend_v", orig["dend_v"] + torch.bmm(self.dend_a, self.dend_b).to(orig["dend_v"].dtype))
                setattr(mother, "dend_gamma", orig["dend_gamma"] + self.dend_gamma_delta.to(orig["dend_gamma"].dtype))
            if self.mode in ("ffn_lora", "hybrid_dend_ffn"):
                if bool(getattr(self, "_is_allometric", False)):
                    for zn, fa, fb in (
                        ("mlp_down_fast", self.ffn_a_fast, self.ffn_b_fast),
                        ("mlp_down_slow", self.ffn_a_slow, self.ffn_b_slow),
                    ):
                        orig[zn] = mother._parameters[zn]
                        del mother._parameters[zn]
                        setattr(mother, zn, orig[zn] + torch.bmm(fa, fb).to(orig[zn].dtype))
                else:
                    orig["mlp_down"] = mother._parameters["mlp_down"]
                    del mother._parameters["mlp_down"]
                    setattr(mother, "mlp_down", orig["mlp_down"] + torch.bmm(self.ffn_a, self.ffn_b).to(orig["mlp_down"].dtype))
                if self.mode == "ffn_lora":
                    orig["mlp_norm_w"] = mother._parameters["mlp_norm_w"]
                    del mother._parameters["mlp_norm_w"]
                    setattr(mother, "mlp_norm_w", orig["mlp_norm_w"] + self.mlp_nw_delta.to(orig["mlp_norm_w"].dtype))
            yield
        finally:
            for name, p in orig.items():
                if name in mother.__dict__:
                    del mother.__dict__[name]
                mother._parameters[name] = p

    apply_to_mother = bind


class WeaveCortex(nn.Module):
    """Standalone Zero-Patch `WeaveCortex` Cortical Language & Multimodal World Model."""

    ARCHITECTURE_VERSION: str = "WeaveCortex"

    def __init__(self, cfg: WeaveCortexConfig):
        super().__init__()
        cfg = copy.deepcopy(cfg)
        self.cfg = cfg
        if torch.zeros(1).device.type != "meta":
            torch.manual_seed(cfg.seed)

        P = cfg.num_columns
        W = cfg.nodes_per_layer
        d = cfg.d_node
        D = cfg.n_districts
        P_d = P // D
        V = cfg.vocab_size
        D_sym = cfg.d_sym
        D_int = cfg.d_int
        H = cfg.n_hub_heads
        K_e = cfg.n_endo_heads
        D_sub = cfg.d_sub
        d_ca = cfg.col_align_dim
        d_cm = cfg.d_cort_mem
        d_r = cfg.dend_rank

        # Public attributes read by `weave_pure_r117_turbo_forward_loss`
        self.n_endo_heads = int(K_e)
        self.d_sub = int(D_sub)
        self.n_unitary_heads = int(cfg.n_unitary_heads)
        self.revive_unitary_bt = bool(getattr(cfg, "revive_unitary_bt", False) or getattr(cfg, "unchoke_long_memory", False))
        self.unchoke_cort_mem = bool(getattr(cfg, "unchoke_cort_mem", False) or getattr(cfg, "unchoke_long_memory", False))
        self.endo_decoupled_kv = bool(getattr(cfg, "endo_decoupled_kv", False))
        self.use_long_recall_slow_memory = bool(getattr(cfg, "use_long_recall_slow_memory", False))
        self.use_bt_contextual_key = bool(getattr(cfg, "use_bt_contextual_key", False))
        self.use_bt_head_selective_recall = bool(getattr(cfg, "use_bt_head_selective_recall", False))
        self.use_bt_householder_beta = bool(getattr(cfg, "use_bt_householder_beta", False))
        self.use_bt_sharp_chain_heads = bool(getattr(cfg, "use_bt_sharp_chain_heads", False))
        self.bt_sharp_chain_lock_literal = bool(getattr(cfg, "bt_sharp_chain_lock_literal", False))
        self.bt_sharp_chain_n_heads = int(getattr(cfg, "bt_sharp_chain_n_heads", 0))
        self.bt_sharp_chain_beta_bias = float(getattr(cfg, "bt_sharp_chain_beta_bias", 0.0))
        self.use_bt_decoupled_1hop_query = bool(getattr(cfg, "use_bt_decoupled_1hop_query", False))
        self.use_bt_read_ctrl = bool(getattr(cfg, "use_bt_read_ctrl", False))
        self.use_bt_two_stage_deep_write = bool(getattr(cfg, "use_bt_two_stage_deep_write", False))
        self.use_bt_deep_dyn_ge = bool(getattr(cfg, "use_bt_deep_dyn_ge", False))
        self.use_endo_wakeup_gate = bool(getattr(cfg, "use_endo_wakeup_gate", False)) and (self.n_unitary_heads > 0)
        self.use_split_unitary_delta = bool(self.n_unitary_heads > 0) and (not self.revive_unitary_bt)
        self.k_grown = int(cfg.k_grown_neurons)
        self.d_pure_field = 0
        self.sym_embryo = None
        self.pure_cortex_to_field = None
        self.d_cort_mem = int(d_cm)
        self.cort_mem_max_decay = float(cfg.cort_mem_max_decay)
        self.use_cortical_cross_token_memory = bool(cfg.use_cortical_cross_token_memory)
        self.use_inter_tick_cort_mem = bool(cfg.use_inter_tick_cort_mem)
        self.use_predictive_residual_backflow = bool(cfg.use_predictive_residual_backflow)
        self.use_sensorimotor_mirror_territory = bool(cfg.use_sensorimotor_mirror_territory)
        self.use_cortical_axon_bridge = True
        self.use_divisive_prob_halting = bool(cfg.use_divisive_prob_halting)
        self.use_normed_dist_feat = bool(cfg.use_normed_dist_feat)
        self.use_homeostatic_districts = bool(cfg.use_homeostatic_districts)
        self.bionic_skim_eps = float(cfg.bionic_skim_eps)
        self.metabolic_spike_cost = float(cfg.metabolic_spike_cost)
        self.e_max_reversal = float(cfg.e_max_reversal)
        self.use_safe_fp8 = bool(cfg.use_safe_fp8)
        self._csr_out_cache = None
        self._wm_topo_version: int = 0
        self._csr_out_topo_ver: int = -1
        self._last_rb_dist_feat: Optional[torch.Tensor] = None
        self._last_rb_x_s: Optional[torch.Tensor] = None
        self._last_rb_valid_mask: Optional[torch.Tensor] = None
        self.last_exp_ticks_2d: Optional[torch.Tensor] = None

        # 0. Optional Multimodal Sensory Stem (`DualPathwayRetina` + `LiquidAudioEncoder`)
        self.sensory_stem: Optional[WeaveSensoryStem] = (
            WeaveSensoryStem(d_embed=cfg.d_embed, d_mel=32, width_mult=cfg.sensory_width_mult)
            if cfg.use_sensory_stem
            else None
        )

        # 1. Sensory Embedding + 2-Step Local Kinematics + Symbol Refinement
        self.tok_emb = nn.Embedding(V, cfg.d_embed)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.in_norm = nn.RMSNorm(cfg.d_embed)
        self.local_kinematics = nn.Linear(3 * cfg.d_embed, cfg.d_embed, bias=False)
        nn.init.normal_(self.local_kinematics.weight, mean=0.0, std=0.02)
        self.sym_refine = nn.Linear(cfg.d_embed, D_sym, bias=False)
        nn.init.zeros_(self.sym_refine.weight)

        # 2. Spatial Hub + Learnable `hub_slot_log_temp` + SO(2) Phase Rotors
        self.hub_slot_keys = nn.Parameter(F.normalize(torch.randn(cfg.m_hub, cfg.d_embed), dim=-1))
        self.hub_slot_log_temp = nn.Parameter(torch.tensor(math.log(float(cfg.init_hub_slot_temp)), dtype=torch.float32))
        self.hub_write_q = nn.Linear(cfg.d_embed, cfg.d_embed, bias=False)
        self.hub_write_gate = nn.Linear(cfg.d_embed, 1, bias=True)
        nn.init.constant_(self.hub_write_gate.bias, -1.0)
        self.hub_write_v = nn.Linear(cfg.d_embed + D_sym, cfg.d_hub, bias=False)
        self.hub_k_proj = nn.Linear(cfg.d_hub, cfg.d_hub, bias=False)
        self.hub_v_proj = nn.Linear(cfg.d_hub, cfg.d_hub, bias=False)
        self.hub_read_q = nn.Linear(cfg.d_embed, cfg.d_hub, bias=False)
        self.hub_to_ctx = nn.Linear(cfg.d_hub, cfg.d_embed, bias=False)
        self.phase_write_proj = nn.Linear(cfg.d_embed, cfg.d_hub // 2, bias=True)
        self.phase_read_proj = nn.Linear(cfg.d_embed, cfg.d_hub // 2, bias=True)
        nn.init.zeros_(self.phase_write_proj.bias)
        nn.init.zeros_(self.phase_read_proj.bias)

        # 3. Non-Saturating Linear Dendritic Charge Integrator
        self.int_forget = nn.Linear(cfg.d_embed, D_int, bias=True)
        nn.init.constant_(self.int_forget.bias, 3.0)
        self.int_input_g = nn.Linear(cfg.d_embed, D_int, bias=True)
        nn.init.constant_(self.int_input_g.bias, -1.2)
        self.int_u = nn.Linear(cfg.d_embed, D_int, bias=False)

        # 4. Multi-Timescale Block-Diagonal Endomorphic `B_t` + Initial Anchor
        self.endo_g_key = nn.Linear(cfg.d_embed, K_e, bias=True)
        self.endo_beta = nn.Linear(cfg.d_embed, K_e, bias=True)
        with torch.no_grad():
            if K_e > 1:
                self.endo_g_key.bias.copy_(torch.linspace(0.1, -1.1, steps=K_e))
                self.endo_beta.bias.copy_(torch.linspace(0.0, -0.8, steps=K_e))
                init_dec = torch.linspace(-1.8, -3.6, steps=K_e)
            else:
                self.endo_g_key.bias.fill_(-0.5)
                self.endo_beta.bias.fill_(-0.4)
                init_dec = torch.tensor([-2.7])
        self.endo_decay_k_logits = nn.Parameter(init_dec)

        spans = [(0.35, 0.75), (0.55, 0.88), (0.75, 0.96), (0.88, 0.992), (0.92, 0.996)]
        ge_list = []
        for h_i in range(K_e):
            lo, hi = spans[min(h_i, len(spans) - 1)]
            g_h = torch.linspace(lo, hi, steps=D_sub)
            ge_list.append(torch.log(g_h / (1.0 - g_h)))
        self.endo_gamma_e_logits = nn.Parameter(torch.cat(ge_list, dim=0))
        if self.revive_unitary_bt or self.use_bt_sharp_chain_heads:
            self.init_revived_endo_timescales_(hl_max=(2048.0 if self.use_long_recall_slow_memory else 640.0))

        self.anchor_hub_q = nn.Linear(cfg.d_embed, cfg.d_hub, bias=False)
        self.anchor_head_w = nn.Linear(cfg.d_embed, H, bias=True)
        self.anchor_direct_q = nn.Linear(cfg.d_embed, D_sym, bias=False)
        self.anchor_mix: Optional[nn.Linear] = (
            None if self.use_bt_head_selective_recall else nn.Linear(cfg.d_embed, 3, bias=True)
        )

        # 5. Built-in Guarded Rich-Club Cortical Sheet + Stiefel Vitality Init
        out_nbrs, in_nbrs, topo_stats = build_guarded_rich_club_topology(
            cfg.n_layers, W, n_hubs=cfg.rich_club_hubs, rewiring_frac=cfg.rich_club_rewiring_frac, seed=cfg.seed
        )
        self.topology_stats: Dict[str, Any] = topo_stats
        self.register_buffer("out_nbrs", out_nbrs)
        self.register_buffer("in_nbrs", in_nbrs)

        ctx_dim = cfg.d_embed + D_int
        self.bg_low = nn.Linear(ctx_dim, cfg.bg_rank, bias=False)
        nn.init.orthogonal_(self.bg_low.weight, gain=1.0)
        bg_h = torch.empty((cfg.bg_rank, P * d), dtype=torch.float32)
        nn.init.orthogonal_(bg_h, gain=math.sqrt(float(P * d) / float(max(1, cfg.bg_rank))))
        self.bg_high = nn.Parameter(bg_h * float(cfg.bg_vitality_scale))
        self.l0_in = nn.Linear(ctx_dim, W * d, bias=False)

        std = 1.0 / math.sqrt(float(d))
        self.norm_w = nn.Parameter(torch.ones(P, d))
        self.edge_router_w = nn.Parameter(torch.zeros(P, d, 3))
        self.edge_router_b = nn.Parameter(torch.zeros(P, 3))
        self.dend_u = nn.Parameter(torch.randn(P, d, d_r) * std)
        self.dend_v = nn.Parameter(torch.randn(P, d_r, d) * (1.0 / math.sqrt(float(d_r))))
        self.dend_gamma = nn.Parameter(torch.full((P, d), 0.25))
        self.gru_w = nn.Parameter(torch.randn(P, 2 * d, 2 * d) * std)
        self.gru_b = nn.Parameter(torch.cat([torch.full((P, d), -0.6), torch.zeros(P, d)], dim=-1))
        self.mlp_norm_w = nn.Parameter(torch.ones(P, d))
        self.allometric_ffn_mode = str(getattr(cfg, "allometric_ffn_mode", "uniform"))
        if self.allometric_ffn_mode == "slim_fast_fat_slow":
            ag = cfg.resolve_allometric_ffn_geometry()
            self.d_fast = int(ag["d_fast"])
            self.p_fast = int(ag["p_fast"])
            self.p_slow = int(ag["p_slow"])
            self.d_ff_fast = int(ag["d_ff_fast"])
            self.d_ff_slow = int(ag["d_ff_slow"])
            self.d_ff_priv = int(cfg.d_ff)
            self.d_ff_shared = 0
            self.d_ff_eff = int(round((self.p_fast * self.d_ff_fast + self.p_slow * self.d_ff_slow) / float(max(1, P))))
            self.mlp_gu: Optional[nn.Parameter] = None
            self.mlp_down: Optional[nn.Parameter] = None
            self.mlp_shared_gu: Optional[nn.Parameter] = None
            self.mlp_shared_down: Optional[nn.Parameter] = None
            down_std_fast = 1.0 / math.sqrt(float(self.d_ff_fast) * 2.0 * float(cfg.max_ticks))
            down_std_slow = 1.0 / math.sqrt(float(self.d_ff_slow) * 2.0 * float(cfg.max_ticks))
            self.mlp_gu_fast: Optional[nn.Parameter] = nn.Parameter(torch.randn(self.p_fast, d, 2 * self.d_ff_fast) * std)
            self.mlp_down_fast: Optional[nn.Parameter] = nn.Parameter(torch.randn(self.p_fast, self.d_ff_fast, d) * down_std_fast)
            self.mlp_gu_slow: Optional[nn.Parameter] = nn.Parameter(torch.randn(self.p_slow, d, 2 * self.d_ff_slow) * std)
            self.mlp_down_slow: Optional[nn.Parameter] = nn.Parameter(torch.randn(self.p_slow, self.d_ff_slow, d) * down_std_slow)
        elif bool(getattr(cfg, "use_macrocolumn_shared_ffn", False)):
            self.d_fast = 0
            self.p_fast = 0
            self.p_slow = int(P)
            self.d_ff_fast = int(cfg.d_ff)
            self.d_ff_slow = int(cfg.d_ff)
            self.mlp_gu_fast = None
            self.mlp_down_fast = None
            self.mlp_gu_slow = None
            self.mlp_down_slow = None
            d_ff_priv = ((int(cfg.d_ff) // 2) // 8) * 8
            d_ff_shared = (int(cfg.d_ff) - d_ff_priv) * P_d
            d_ff_eff = d_ff_priv + d_ff_shared
            down_std = 1.0 / math.sqrt(float(d_ff_eff) * 2.0 * float(cfg.max_ticks))
            self.d_ff_priv = int(d_ff_priv)
            self.d_ff_shared = int(d_ff_shared)
            self.d_ff_eff = int(d_ff_eff)
            self.mlp_gu = nn.Parameter(torch.randn(P, d, 2 * d_ff_priv) * std)
            self.mlp_down = nn.Parameter(torch.randn(P, d_ff_priv, d) * down_std)
            self.mlp_shared_gu = nn.Parameter(torch.randn(D, d, 2 * d_ff_shared) * std)
            self.mlp_shared_down = nn.Parameter(torch.randn(D, d_ff_shared, d) * down_std)
        else:
            self.d_fast = 0
            self.p_fast = 0
            self.p_slow = int(P)
            self.d_ff_fast = int(cfg.d_ff)
            self.d_ff_slow = int(cfg.d_ff)
            self.mlp_gu_fast = None
            self.mlp_down_fast = None
            self.mlp_gu_slow = None
            self.mlp_down_slow = None
            self.d_ff_priv = int(cfg.d_ff)
            self.d_ff_shared = 0
            self.d_ff_eff = int(cfg.d_ff)
            self.mlp_gu = nn.Parameter(torch.randn(P, d, 2 * cfg.d_ff) * std)
            self.mlp_down = nn.Parameter(torch.randn(P, cfg.d_ff, d) * (1.0 / math.sqrt(float(cfg.d_ff) * 2.0 * float(cfg.max_ticks))))
            self.mlp_shared_gu = None
            self.mlp_shared_down = None

        col_align_init = torch.empty((P, d, d_ca), dtype=torch.float32)
        for d_i in range(D):
            blk = torch.empty((P_d * d, d_ca), dtype=torch.float32)
            nn.init.orthogonal_(blk, gain=math.sqrt(float(P_d)))
            col_align_init[d_i * P_d : (d_i + 1) * P_d].copy_(blk.view(P_d, d, d_ca))
        self.col_align = nn.Parameter(col_align_init, requires_grad=not bool(cfg.freeze_stiefel_col_align))
        self.aligned_ctrl_proj = nn.Linear(D * d_ca, d, bias=False)

        # 6. Time-Homogeneous Per-Tick Dynamical Controllers & Divisive + Flux-Damped Halting
        tick_ctrl_dim = d + ctx_dim + D_sym + D_int
        self.ti_n_null_districts = (
            max(0, int(getattr(cfg, "ti_n_null_districts", 0)))
            if bool(getattr(cfg, "use_threshold_ignition", False))
            else 0
        )
        self.district_router = nn.Linear(tick_ctrl_dim, D + self.ti_n_null_districts, bias=True)
        if self.use_bt_head_selective_recall:
            self.hop_advance_gate: Optional[nn.Linear] = None
        else:
            self.hop_advance_gate = nn.Linear(tick_ctrl_dim, 1, bias=True)
            nn.init.constant_(self.hop_advance_gate.bias, 1.4)
        self.ptr_residual = nn.Linear(tick_ctrl_dim, D_sym, bias=False)
        nn.init.zeros_(self.ptr_residual.weight)
        self.ptr_to_l0 = nn.Linear(D_sym + D_int, W * d, bias=False)
        nn.init.normal_(self.ptr_to_l0.weight, mean=0.0, std=0.01)
        self.charge_step = nn.Sequential(
            nn.Linear(tick_ctrl_dim, D_int),
            nn.SiLU(),
            nn.Linear(D_int, D_int),
        )
        self.charge_halt_proj = nn.Linear(D_int, 1, bias=True)
        nn.init.zeros_(self.charge_halt_proj.weight)
        nn.init.zeros_(self.charge_halt_proj.bias)
        self.fire_theta = nn.Parameter(torch.tensor(-1.35))
        self.fire_beta = nn.Parameter(torch.tensor(3.80))
        self.flux_halt_drive = (
            nn.Parameter(torch.tensor(0.35)) if cfg.use_flux_halting_damping else None
        )

        # 7. Postnatal Grown `K`-Neuron Cortical Territories + Co-Active Trackers + Axon Bridge + Mirror
        g_init = torch.Generator(device="cpu").manual_seed(cfg.seed + 1150)
        non_l0_span = (P - W) * d
        init_cols = torch.randint(W * d, W * d + non_l0_span, (V, self.k_grown), generator=g_init, dtype=torch.int64)
        # Ensure all `K` birth neurons per concept are strictly distinct within `[W*d, P*d)` across 1m..184m
        if not init_cols.is_meta:
            for k_i in range(1, self.k_grown):
                dup = (init_cols[:, :k_i] == init_cols[:, k_i : k_i + 1]).any(dim=-1)
                if bool(dup.any().item()):
                    init_cols[dup, k_i] = W * d + ((init_cols[dup, k_i] - W * d + k_i * 97) % non_l0_span)
                    dup = (init_cols[:, :k_i] == init_cols[:, k_i : k_i + 1]).any(dim=-1)
                    while bool(dup.any().item()):
                        init_cols[dup, k_i] = W * d + ((init_cols[dup, k_i] - W * d + 1) % non_l0_span)
                        dup = (init_cols[:, :k_i] == init_cols[:, k_i : k_i + 1]).any(dim=-1)

        self.register_buffer("grown_ter_ids", init_cols.clone())
        self.register_buffer("birth_ter_ids_snapshot", init_cols.clone(), persistent=True)
        self.register_buffer("postnatal_district_affinity", torch.zeros(V, D, dtype=torch.float32), persistent=True)
        self.register_buffer("postnatal_col_affinity", torch.zeros(V, P, dtype=torch.float32), persistent=True)
        self.register_buffer("postnatal_chan_affinity", torch.zeros(V, d, dtype=torch.float32), persistent=True)
        self.register_buffer("postnatal_tok_counts", torch.zeros(V, dtype=torch.float32), persistent=True)
        self.register_buffer("postnatal_col_chan_profile", torch.zeros(P, d, dtype=torch.float32), persistent=True)
        # R128K Myelination Lock (strictly +0 trainable params, +0 decode state bytes — non-trainable persistent buffers)
        self.register_buffer("concept_myelinated", torch.zeros(V, dtype=torch.bool), persistent=True)
        self.register_buffer("concept_migrated_slots_total", torch.zeros(V, dtype=torch.int32), persistent=True)

        def _compat_fill_legacy_r128k_buffers(
            module: nn.Module, state_dict: Dict[str, torch.Tensor], prefix: str, *args: Any
        ) -> None:
            for buf_name in ("concept_myelinated", "concept_migrated_slots_total"):
                full_k = f"{prefix}{buf_name}"
                if full_k not in state_dict:
                    state_dict[full_k] = getattr(module, buf_name).clone()
            # R152 Zero-Shock Graft Compatibility: when loading a baseline checkpoint (without R152 keys)
            # into a model with `use_tick0_cortical_vres=True` and/or `use_hub_headwise_gate=True`,
            # zero-fill the missing identity-initialized R152 parameters (`Step-0 Δloss == 0.0`, `max|Δlogit| == 0.0`).
            if bool(getattr(module, "use_tick0_cortical_vres", False)) and getattr(module, "tick0_vres_alpha", None) is not None:
                k_vr = f"{prefix}tick0_vres_alpha"
                if k_vr not in state_dict:
                    state_dict[k_vr] = torch.zeros_like(module.tick0_vres_alpha)
            if bool(getattr(module, "use_hub_headwise_gate", False)) and getattr(module, "hub_head_gate", None) is not None:
                k_hw = f"{prefix}hub_head_gate.weight"
                k_hb = f"{prefix}hub_head_gate.bias"
                if k_hw not in state_dict:
                    state_dict[k_hw] = torch.zeros_like(module.hub_head_gate.weight)
                if k_hb not in state_dict:
                    state_dict[k_hb] = torch.zeros_like(module.hub_head_gate.bias)
            if bool(getattr(module, "use_dynamic_white_matter", False)):
                in_k = f"{prefix}in_nbrs"
                snap_k = f"{prefix}birth_in_nbrs_snapshot"
                if snap_k not in state_dict:
                    if in_k in state_dict:
                        state_dict[snap_k] = state_dict[in_k].clone()
                    else:
                        state_dict[snap_k] = module.birth_in_nbrs_snapshot.clone()
                for wm_buf in (
                    "wm_edge_util_ema",
                    "wm_col_sketch_ema",
                    "wm_obs_steps",
                    "wm_edge_rewire_count",
                    "wm_edge_myelinated",
                    "wm_connectome_locked",
                ):
                    full_wk = f"{prefix}{wm_buf}"
                    if full_wk not in state_dict and hasattr(module, wm_buf):
                        state_dict[full_wk] = getattr(module, wm_buf).clone()
            # Arm E Zero-Shock Warm-Start Compatibility: when loading a legacy checkpoint into a model
            # with `use_threshold_ignition=True`, fill missing `lateral_excite_w` (zeros), `homeo_theta`,
            # and `_homeo_theta_calibrated` (`False`, so it calibrates smoothly on first batch or explicit call).
            if bool(getattr(module, "use_threshold_ignition", False)):
                k_lw = f"{prefix}lateral_excite_w"
                if k_lw not in state_dict and hasattr(module, "lateral_excite_w"):
                    state_dict[k_lw] = torch.zeros_like(module.lateral_excite_w)
                for ti_buf in ("homeo_theta", "_homeo_theta_calibrated", "homeo_bias"):
                    full_tk = f"{prefix}{ti_buf}"
                    if full_tk not in state_dict and hasattr(module, ti_buf):
                        state_dict[full_tk] = getattr(module, ti_buf).clone()
                if bool(getattr(module, "_active_ti_axon_wake", False)):
                    k_aw = f"{prefix}ti_axon_wake_alpha"
                    if k_aw not in state_dict and getattr(module, "ti_axon_wake_alpha", None) is not None:
                        state_dict[k_aw] = module.ti_axon_wake_alpha.detach().clone()
                if bool(getattr(module, "_active_ti_err_ignite", False)):
                    k_ei = f"{prefix}ti_err_ignite_alpha"
                    if k_ei not in state_dict and getattr(module, "ti_err_ignite_alpha", None) is not None:
                        state_dict[k_ei] = module.ti_err_ignite_alpha.detach().clone()
                if bool(getattr(module, "_active_ti_err_stats", False)):
                    for ei_buf in ("ti_err_ema_mean", "ti_err_ema_var", "_ti_err_ema_inited"):
                        full_ek = f"{prefix}{ei_buf}"
                        if full_ek not in state_dict and hasattr(module, ei_buf):
                            state_dict[full_ek] = getattr(module, ei_buf).clone()
                if bool(getattr(module, "_active_ti_flux_reflex", False)):
                    for fl_buf in ("ti_flux_ema_mean", "ti_flux_ema_var", "_ti_flux_ema_inited"):
                        full_fk = f"{prefix}{fl_buf}"
                        if full_fk not in state_dict and hasattr(module, fl_buf):
                            state_dict[full_fk] = getattr(module, fl_buf).clone()
                module._homeo_theta_calibrated_py = None
            if bool(getattr(module, "use_hub_sparse_threshold", False)):
                for hs_p in ("hub_write_theta", "hub_read_theta", "hub_anchor_theta"):
                    full_hk = f"{prefix}{hs_p}"
                    p_obj = getattr(module, hs_p, None)
                    if full_hk not in state_dict and p_obj is not None:
                        state_dict[full_hk] = p_obj.detach().clone()
            if bool(getattr(module, "_use_hub_surprise_write", False)):
                for sp_k, sp_t in (
                    ("hub_surp_pred.weight", getattr(getattr(module, "hub_surp_pred", None), "weight", None)),
                    ("hub_surp_alpha", getattr(module, "hub_surp_alpha", None)),
                    ("hub_surp_beta", getattr(module, "hub_surp_beta", None)),
                ):
                    full_sk = f"{prefix}{sp_k}"
                    if full_sk not in state_dict and sp_t is not None:
                        state_dict[full_sk] = sp_t.detach().clone()
            if bool(getattr(module, "_use_bt_surprise_write", False)):
                for sp_k, sp_t in (
                    ("bt_surp_pred.weight", getattr(getattr(module, "bt_surp_pred", None), "weight", None)),
                    ("bt_surp_alpha", getattr(module, "bt_surp_alpha", None)),
                    ("bt_surp_beta", getattr(module, "bt_surp_beta", None)),
                ):
                    full_sk = f"{prefix}{sp_k}"
                    if full_sk not in state_dict and sp_t is not None:
                        state_dict[full_sk] = sp_t.detach().clone()
            if bool(getattr(module, "use_bt_contextual_key", False)) and not bool(getattr(module, "use_bt_head_selective_recall", False)):
                for ck_k, ck_t in (
                    ("endo_k_proj.weight", getattr(getattr(module, "endo_k_proj", None), "weight", None)),
                    ("endo_k_alpha", getattr(module, "endo_k_alpha", None)),
                ):
                    full_ck = f"{prefix}{ck_k}"
                    if full_ck not in state_dict and ck_t is not None:
                        state_dict[full_ck] = ck_t.detach().clone()
            if bool(getattr(module, "use_bt_head_selective_recall", False)):
                for sr_k, sr_t in (
                    ("endo_k_proj.weight", getattr(getattr(module, "endo_k_proj", None), "weight", None)),
                    ("endo_k_gate.weight", getattr(getattr(module, "endo_k_gate", None), "weight", None)),
                    ("endo_k_gate.bias", getattr(getattr(module, "endo_k_gate", None), "bias", None)),
                    ("anchor_mix_ph.weight", getattr(getattr(module, "anchor_mix_ph", None), "weight", None)),
                    ("anchor_mix_ph.bias", getattr(getattr(module, "anchor_mix_ph", None), "bias", None)),
                    ("hop_adv_ph.weight", getattr(getattr(module, "hop_adv_ph", None), "weight", None)),
                    ("hop_adv_ph.bias", getattr(getattr(module, "hop_adv_ph", None), "bias", None)),
                    ("hop_read_gate_ph.weight", getattr(getattr(module, "hop_read_gate_ph", None), "weight", None)),
                    ("hop_read_gate_ph.bias", getattr(getattr(module, "hop_read_gate_ph", None), "bias", None)),
                ):
                    full_sr = f"{prefix}{sr_k}"
                    if full_sr not in state_dict and sr_t is not None:
                        state_dict[full_sr] = sr_t.detach().clone()
            if bool(getattr(module, "use_bt_decoupled_1hop_query", False)):
                mh_t = getattr(module, "bt_multihop_alpha", None)
                full_mh = f"{prefix}bt_multihop_alpha"
                if full_mh not in state_dict and mh_t is not None:
                    state_dict[full_mh] = mh_t.detach().clone()

        def _invalidate_csr_out_on_load(module: nn.Module, _incompatible_keys: Any) -> None:
            module._csr_out_cache = None
            module._csr_out_topo_ver = -1
            module._wm_topo_version = int(getattr(module, "_wm_topo_version", 0)) + 1
            module._homeo_theta_calibrated_py = None
            module._wm_connectome_locked_py = None
            invalidate_pure_territory_csr_cache()

        self._register_load_state_dict_pre_hook(_compat_fill_legacy_r128k_buffers, with_module=True)
        self.register_load_state_dict_post_hook(_invalidate_csr_out_on_load)
        invalidate_pure_territory_csr_cache()

        self.grown_syn_w = nn.Parameter(torch.full((V, self.k_grown), 1.0 / math.sqrt(float(self.k_grown))))
        self.grown_voltage_gain = nn.Parameter(torch.tensor(1.60))
        self.resting_bias = nn.Parameter(torch.zeros(V))

        self.cort_axon_coord = nn.Parameter(
            F.normalize(torch.randn(P * d, D_sym), dim=-1) * (1.0 / math.sqrt(float(self.k_grown)))
        )
        self.axon_reinject_gain = nn.Parameter(torch.tensor(0.90))

        if self.use_sensorimotor_mirror_territory:
            self.mirror_in_proj = nn.Linear(cfg.d_embed, self.k_grown, bias=True)
            self.mirror_gain = nn.Parameter(torch.tensor(0.35))
            nn.init.normal_(self.mirror_in_proj.weight, std=0.02)
            nn.init.constant_(self.mirror_in_proj.bias, 0.15)

        # 8. Embedded Cross-Token Cortical Dendritic Memory (`f_max` up to `0.999`!)
        if self.use_cortical_cross_token_memory:
            self.cort_mem_write = nn.Parameter(torch.randn(P, d, d_cm) * std)
            self.cort_mem_read = nn.Parameter(torch.randn(P, d_cm, d) * (0.075 / math.sqrt(float(d_cm))))
            layer_depth = torch.arange(P, dtype=torch.float32) / float(max(1, P - 1))
            max_logit = math.log(min(0.9985, self.cort_mem_max_decay - 5e-4) / (1.0 - min(0.9985, self.cort_mem_max_decay - 5e-4)))
            init_decay_logit = 1.1 + max(2.5, max_logit - 1.1) * layer_depth
            self.cort_mem_decay_logit = nn.Parameter(init_decay_logit.unsqueeze(-1).expand(P, d_cm).clone())
            self.cort_mem_gate = nn.Linear(cfg.d_embed, P, bias=True)
            nn.init.constant_(self.cort_mem_gate.bias, 0.5)
            if self.unchoke_cort_mem:
                self.init_unchoked_cort_mem_timescales_(hl_max=(4096.0 if self.use_long_recall_slow_memory else 512.0))

        # 9. Local Top-Down Predictive-Error Residual Loop
        if self.use_predictive_residual_backflow:
            self.topdown_ctx_pred = nn.Linear(D * d_ca, cfg.d_embed, bias=True)
            self.err_inject_l0 = nn.Linear(cfg.d_embed, W * d, bias=False)
            self.err_gain = nn.Parameter(torch.tensor(0.65))
            self.err_halt_drive = nn.Parameter(torch.tensor(0.25))
            nn.init.normal_(self.topdown_ctx_pred.weight, std=0.02)
            nn.init.zeros_(self.topdown_ctx_pred.bias)
            nn.init.normal_(self.err_inject_l0.weight, std=0.02)

        # 10. Persistent Homeostatic District Buffers (read-only snapshot during forward, updated ONCE after opt.step()!)
        if self.use_homeostatic_districts:
            target_rate = float(cfg.k_active_districts) / float(max(1, D))
            self.register_buffer("homeo_rate_ema", torch.full((D,), target_rate, dtype=torch.float32), persistent=True)
            self.register_buffer("homeo_bias", torch.zeros((D,), dtype=torch.float32), persistent=True)
            self.register_buffer("homeo_score_mean_ema", torch.zeros((D,), dtype=torch.float32), persistent=True)
            self.register_buffer("_homeo_acc_score_sum", torch.zeros((D,), dtype=torch.float32), persistent=False)
            self.register_buffer("_homeo_acc_cnt_sum", torch.zeros((D,), dtype=torch.float32), persistent=False)
            self.register_buffer("_homeo_acc_tok_count", torch.zeros((), dtype=torch.float32), persistent=False)

        # 11. R128N Charter-Pure Epistemic Homeostatic Skimming Buffers (+0 trainable params, +0 decode state bytes, 0.0 aux loss;
        # registered ONLY when `use_epistemic_homeo_skimming=True` so `load_unified_checkpoint(..., strict=True)` stays 100%
        # bit-compatible with all legacy `use_epistemic_homeo_skimming=False` checkpoints!)
        self.use_epistemic_homeo_skimming = bool(getattr(cfg, "use_epistemic_homeo_skimming", False))
        if self.use_epistemic_homeo_skimming:
            self.register_buffer("homeo_halt_theta", torch.tensor(0.42, dtype=torch.float32), persistent=True)
            self.register_buffer("homeo_skim_rate_ema", torch.tensor(0.25, dtype=torch.float32), persistent=True)
            self.register_buffer("homeo_err_rms_ema", torch.tensor(1.0, dtype=torch.float32), persistent=True)
            self.register_buffer("_skim_acc_early_sum", torch.zeros((), dtype=torch.float32), persistent=False)
            self.register_buffer("_skim_acc_tok_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
            self.register_buffer("_skim_acc_err_sq_sum", torch.zeros((), dtype=torch.float32), persistent=False)
            self.register_buffer("_skim_acc_err_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
            self.fire_theta.requires_grad_(False)
            self.fire_beta.requires_grad_(False)
            if self.flux_halt_drive is not None:
                self.flux_halt_drive.requires_grad_(False)
            if hasattr(self, "err_halt_drive"):
                self.err_halt_drive.requires_grad_(False)
            for p_ch in self.charge_halt_proj.parameters():
                p_ch.requires_grad_(False)

        # 12. Native Camp 3 Hot-Plug Personal Brain-Card Slot (plain Python attr: +0 params, +0 state_dict keys, 0 overhead when None!)
        self._active_personal_capsule: Optional[Any] = None
        self._capsule_bound_depth: int = 0

        # 13. R133 v4 Native Dual-Cadence Cortical Wave Buffers (+0 trainable params; registered ONLY when `use_cortical_wave_cadence=True`!)
        self.use_cortical_wave_cadence = bool(getattr(cfg, "use_cortical_wave_cadence", False))
        if self.use_cortical_wave_cadence:
            from weave.cortical_wave_cadence import init_wave_cadence_buffers
            init_wave_cadence_buffers(self)

        # 14. R145 Hierarchical Slow-Clock Buffers (+0 trainable params; registered ONLY when `use_hierarchical_slow_clock=True`!)
        self.use_hierarchical_slow_clock = bool(getattr(cfg, "use_hierarchical_slow_clock", False))
        if self.use_hierarchical_slow_clock:
            from weave.hierarchical_slow_clock import init_slow_clock_buffers
            init_slow_clock_buffers(self)

        # 15. R152 Zero-Shock Graftable Cortical Upgrades (placed at the end of `__init__` so all baseline
        # parameter RNG draws above remain 100% bit-for-bit identical whether R152 flags are True or False!)
        self.use_tick0_cortical_vres = bool(getattr(cfg, "use_tick0_cortical_vres", False))
        self.tick0_vres_alpha: Optional[nn.Parameter] = (
            nn.Parameter(torch.zeros(D, dtype=torch.float32)) if self.use_tick0_cortical_vres else None
        )
        self.use_hub_headwise_gate = bool(
            getattr(cfg, "use_hub_headwise_gate", False) or getattr(cfg, "use_hub_head_gate", False)
        )
        self.use_hub_head_gate = self.use_hub_headwise_gate
        if self.use_hub_headwise_gate:
            self.hub_head_gate: Optional[nn.Linear] = nn.Linear(cfg.d_embed, H, bias=True)
            nn.init.zeros_(self.hub_head_gate.weight)
            nn.init.zeros_(self.hub_head_gate.bias)
        else:
            self.hub_head_gate = None

        # 16. R153 Optional Decoupled Value Projection & Zero-Shock Unitary Wakeup Gate
        #     Uses an isolated CPU Generator so ALL preceding RNG draws in `WeaveCortex.__init__` stay 100% bit-identical!
        self.endo_v_proj: Optional[nn.Linear] = None
        if self.endo_decoupled_kv:
            self.endo_v_proj = nn.Linear(cfg.d_embed, D_sym, bias=False)
            if torch.zeros(1).device.type != "meta":
                g_r153 = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 15300)
                with torch.no_grad():
                    w_init = torch.randn((D_sym, cfg.d_embed), generator=g_r153, dtype=torch.float32) * 0.02
                    self.endo_v_proj.weight.copy_(w_init.to(dtype=self.endo_v_proj.weight.dtype))

        self.endo_unitary_wakeup: Optional[nn.Parameter] = (
            nn.Parameter(torch.zeros(self.n_unitary_heads, dtype=torch.float32))
            if self.use_endo_wakeup_gate
            else None
        )

        # 17. R157 Postnatal Dynamic White-Matter Plasticity Buffers (+0 trainable params, +0 FLOPs, +0 decode state bytes;
        # registered ONLY when `use_dynamic_white_matter=True` so default-off checkpoints stay 100% bit-identical!)
        self.use_dynamic_white_matter = bool(getattr(cfg, "use_dynamic_white_matter", False))
        if self.use_dynamic_white_matter:
            r_proj = int(getattr(cfg, "wm_sketch_dim", 32))
            init_myel = torch.zeros((P, 3), dtype=torch.bool)
            init_myel[:, 0] = True  # Permanently anchor laminar/local chassis edge e=0 (R128K/R147 >=2/3 chassis law!)
            if str(getattr(cfg, "wm_plastic_slots", "slot1")) == "slot1":
                init_myel[:, 2] = True
            self.register_buffer("birth_in_nbrs_snapshot", in_nbrs.clone(), persistent=True)
            self.register_buffer("wm_edge_util_ema", torch.full((P, 3), 1.0 / 3.0, dtype=torch.float32), persistent=True)
            self.register_buffer("wm_col_sketch_ema", torch.zeros((P, r_proj), dtype=torch.float32), persistent=True)
            self.register_buffer("wm_obs_steps", torch.zeros((), dtype=torch.float32), persistent=True)
            self.register_buffer("wm_edge_rewire_count", torch.zeros((P, 3), dtype=torch.int32), persistent=True)
            self.register_buffer("wm_edge_myelinated", init_myel, persistent=True)
            self.register_buffer("wm_connectome_locked", torch.zeros((), dtype=torch.bool), persistent=True)
            self.register_buffer("_wm_edge_cooldown", torch.zeros((P, 3), dtype=torch.int32), persistent=False)
            self._wm_connectome_locked_py: Optional[bool] = False

        # 18. Arm E: Zero-Auxiliary-Loss Threshold Ignition + Lateral White-Matter Excitation + Metabolic Thermostat
        # Placed at the very end of `__init__` with 0 RNG draws so all baseline weights stay 100% bit-identical!
        self.use_threshold_ignition = bool(getattr(cfg, "use_threshold_ignition", False))
        self.use_ti_axon_wake = bool(getattr(cfg, "use_ti_axon_wake", False))
        self.use_ti_err_ignite = bool(getattr(cfg, "use_ti_err_ignite", False))
        self.use_ti_avalanche_lateral = bool(getattr(cfg, "use_ti_avalanche_lateral", False))
        self.use_ti_norm_reflex = bool(getattr(cfg, "use_ti_norm_reflex", False))
        self.ti_reflex_gain = max(0.0, float(getattr(cfg, "ti_reflex_gain", 0.0)))
        self.ti_flux_reflex_gain = max(0.0, float(getattr(cfg, "ti_flux_reflex_gain", 0.0)))
        self.ti_reflex_deadzone = max(0.0, float(getattr(cfg, "ti_reflex_deadzone", 0.0)))
        self.ti_reflex_power = float(getattr(cfg, "ti_reflex_power", 1.0))
        if self.ti_reflex_power <= 0.0:
            raise ValueError(f"ti_reflex_power must be > 0.0, got {self.ti_reflex_power}")
        self.ti_reflex_mode = str(getattr(cfg, "ti_reflex_mode", "relu"))
        if self.ti_reflex_mode not in ("relu", "signed", "topo_wm", "signed_topo_wm"):
            raise ValueError(
                f"ti_reflex_mode must be one of ('relu', 'signed', 'topo_wm', 'signed_topo_wm'), got {self.ti_reflex_mode!r}"
            )
        self._wm_dist_adj_cache: Optional[torch.Tensor] = None
        self._wm_dist_adj_ver: int = -1
        self.use_clean_bt_query = bool(getattr(cfg, "use_clean_bt_query", False))
        self.use_steep_slow_bt_gate = bool(getattr(cfg, "use_steep_slow_bt_gate", False))
        self._active_ti_axon_wake = self.use_threshold_ignition and self.use_ti_axon_wake
        self._active_ti_err_ignite = (
            self.use_threshold_ignition
            and self.use_predictive_residual_backflow
            and self.use_ti_err_ignite
        )
        self._active_ti_reflex = (
            self.use_threshold_ignition
            and self.use_predictive_residual_backflow
            and (self.ti_reflex_gain > 0.0)
        )
        self._active_ti_norm_reflex = self._active_ti_reflex and self.use_ti_norm_reflex
        self._active_ti_err_stats = self._active_ti_err_ignite or self._active_ti_reflex
        self._active_ti_flux_reflex = self.use_threshold_ignition and (self.ti_flux_reflex_gain > 0.0)
        self._last_ignition_telemetry: Dict[str, Any] = {}
        self._pending_ignition_telemetry: Optional[
            Tuple[torch.Tensor, Any, Optional[torch.Tensor], Optional[torch.Tensor]]
        ] = None
        self._homeo_theta_calibrated_py: Optional[bool] = None
        self._ti_p_target_anneal_cur: Optional[float] = None
        self._ti_collect_logits_box: Optional[List[torch.Tensor]] = None
        self._ti_collect_multitick_box: Optional[Dict[str, Any]] = None
        if self.use_threshold_ignition:
            # Zero-initialized `[D, D]` lateral district excitation (off-diagonal `1 - I` mask -> zero self-loop, zero Step-0 shock)
            self.lateral_excite_w = nn.Parameter(torch.zeros((D, D), dtype=torch.float32))
            self.register_buffer("_lateral_off_diag_mask", 1.0 - torch.eye(D, dtype=torch.float32), persistent=False)
            self.register_buffer("_ti_d_arange", torch.arange(D, dtype=torch.int32), persistent=False)
            self.register_buffer("homeo_theta", torch.zeros((D,), dtype=torch.float32), persistent=True)
            self.register_buffer("_homeo_theta_calibrated", torch.zeros((), dtype=torch.bool), persistent=True)
            # Ensure staging & EMA buffers exist even if `use_homeostatic_districts=False`
            if not hasattr(self, "homeo_rate_ema"):
                p_tgt = self._threshold_ignition_target_frac()
                self.register_buffer("homeo_rate_ema", torch.full((D,), p_tgt, dtype=torch.float32), persistent=True)
            if not hasattr(self, "homeo_bias"):
                self.register_buffer("homeo_bias", torch.zeros((D,), dtype=torch.float32), persistent=True)
            if not hasattr(self, "_homeo_acc_score_sum"):
                self.register_buffer("_homeo_acc_score_sum", torch.zeros((D,), dtype=torch.float32), persistent=False)
            if not hasattr(self, "_homeo_acc_cnt_sum"):
                self.register_buffer("_homeo_acc_cnt_sum", torch.zeros((D,), dtype=torch.float32), persistent=False)
            if not hasattr(self, "_homeo_acc_tok_count"):
                self.register_buffer("_homeo_acc_tok_count", torch.zeros((), dtype=torch.float32), persistent=False)
        if self._active_ti_axon_wake:
            self.ti_axon_wake_alpha = nn.Parameter(torch.zeros((), dtype=torch.float32))
        else:
            self.ti_axon_wake_alpha = None
        if self._active_ti_err_ignite:
            self.ti_err_ignite_alpha = nn.Parameter(torch.zeros((), dtype=torch.float32))
        else:
            self.ti_err_ignite_alpha = None
        if self._active_ti_err_stats:
            self.register_buffer("ti_err_ema_mean", torch.tensor(1.0, dtype=torch.float32), persistent=True)
            self.register_buffer("ti_err_ema_var", torch.tensor(1.0, dtype=torch.float32), persistent=True)
            self.register_buffer("_ti_err_ema_inited", torch.zeros((), dtype=torch.bool), persistent=True)
            self.register_buffer("_ti_err_acc_sum", torch.zeros((), dtype=torch.float32), persistent=False)
            self.register_buffer("_ti_err_acc_sq_sum", torch.zeros((), dtype=torch.float32), persistent=False)
            self.register_buffer("_ti_err_acc_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        if self._active_ti_flux_reflex:
            self.register_buffer("ti_flux_ema_mean", torch.tensor(0.5, dtype=torch.float32), persistent=True)
            self.register_buffer("ti_flux_ema_var", torch.tensor(0.25, dtype=torch.float32), persistent=True)
            self.register_buffer("_ti_flux_ema_inited", torch.zeros((), dtype=torch.bool), persistent=True)
            self.register_buffer("_ti_flux_acc_sum", torch.zeros((), dtype=torch.float32), persistent=False)
            self.register_buffer("_ti_flux_acc_sq_sum", torch.zeros((), dtype=torch.float32), persistent=False)
            self.register_buffer("_ti_flux_acc_cnt", torch.zeros((), dtype=torch.float32), persistent=False)

        # 19. R159-A: Softmax-Free Sparse Threshold Spatial Hub Read/Write (`ReLU^2` + clamped norm)
        # Placed at the very end of `__init__` with 0 RNG draws so all baseline weights stay 100% bit-identical!
        self.use_hub_sparse_threshold = bool(getattr(cfg, "use_hub_sparse_threshold", False))
        if self.use_hub_sparse_threshold:
            th0 = float(getattr(cfg, "hub_sparse_init_theta", 0.0))
            self.hub_write_theta = nn.Parameter(torch.full((), th0, dtype=torch.float32))
            self.hub_read_theta = nn.Parameter(torch.full((), th0, dtype=torch.float32))
            self.hub_anchor_theta = nn.Parameter(torch.full((), th0, dtype=torch.float32))
        else:
            self.hub_write_theta = None
            self.hub_read_theta = None
            self.hub_anchor_theta = None

        # 20. Exp 2: Prediction-Residual / Retrieval-Residual Surprise-Gated Write (0.0 aux loss!)
        # Placed at the very end of `__init__` with 0 RNG draws when disabled so baseline weights stay 100% bit-identical!
        self.use_surprise_gated_write = bool(getattr(cfg, "use_surprise_gated_write", False))
        self.surprise_write_mode = str(getattr(cfg, "surprise_write_mode", "both"))
        self._use_hub_surprise_write = self.use_surprise_gated_write and self.surprise_write_mode in ("hub_only", "both")
        self._use_bt_surprise_write = self.use_surprise_gated_write and self.surprise_write_mode in ("bt_only", "both")
        self.use_surprise_gated_key_elig = bool(getattr(cfg, "use_surprise_gated_key_elig", False))
        if self.use_surprise_gated_key_elig and not self._use_bt_surprise_write:
            raise ValueError(
                "use_surprise_gated_key_elig=True requires use_surprise_gated_write=True "
                "with surprise_write_mode in ('bt_only', 'both')."
            )
        if self._use_hub_surprise_write:
            self.hub_surp_pred = nn.Linear(cfg.d_int, cfg.d_embed, bias=False)
            nn.init.normal_(self.hub_surp_pred.weight, mean=0.0, std=0.02)
            self.hub_surp_alpha = nn.Parameter(torch.ones((), dtype=torch.float32))
            self.hub_surp_beta = nn.Parameter(torch.ones((), dtype=torch.float32))
        else:
            self.hub_surp_pred = None
            self.hub_surp_alpha = None
            self.hub_surp_beta = None
        if self._use_bt_surprise_write:
            self.bt_surp_pred = nn.Linear(cfg.d_hub, self.n_endo_heads * self.d_sub, bias=False)
            nn.init.normal_(self.bt_surp_pred.weight, mean=0.0, std=0.02)
            init_bt_a = torch.ones((self.n_endo_heads,), dtype=torch.float32)
            init_bt_b = torch.ones((self.n_endo_heads,), dtype=torch.float32)
            if self.use_steep_slow_bt_gate and self.n_unitary_heads > 0:
                ku_s = min(int(self.n_unitary_heads), int(self.n_endo_heads))
                init_bt_a[:ku_s] = 4.0
                init_bt_b[:ku_s] = -3.0
            self.bt_surp_alpha = nn.Parameter(init_bt_a)
            self.bt_surp_beta = nn.Parameter(init_bt_b)
        else:
            self.bt_surp_pred = None
            self.bt_surp_alpha = None
            self.bt_surp_beta = None

        # 21. R160 (R142b): Opt-In Local Lateral-Inhibition Readout + Learnable Scalar Self-Normalizer (0.0 aux loss!)
        # Placed at the very end of `__init__` with 0 RNG draws so baseline weights stay 100% bit-identical!
        self.use_r160_local_readout = bool(getattr(cfg, "use_r160_local_readout", False))
        self.r160_k_local = int(getattr(cfg, "r160_k_local", 512))
        self._r160_col_table_cache: Optional[Tuple[Any, int, int, torch.Tensor]] = None
        if self.use_r160_local_readout:
            self.r160_c_head = nn.Linear(d, 1, bias=True)
            nn.init.zeros_(self.r160_c_head.weight)
            nn.init.constant_(self.r160_c_head.bias, math.log(float(max(2, V))))
        else:
            self.r160_c_head = None

        # 22. Phase A-6 (§5.2.1 & §5.2.2): Zero-Aux-Loss Long-Range Recall Upgrades
        # Placed at the very end of `__init__` with 0 baseline RNG impact so default-off weights stay 100% bit-identical!
        if self.use_long_recall_slow_memory:
            self.register_buffer("_bt_surp_floor", self._build_bt_surp_floor(torch.device("cpu")), persistent=False)
        else:
            self._bt_surp_floor = None
        self.endo_k_proj: Optional[nn.Linear] = None
        self.endo_k_alpha: Optional[nn.Parameter] = None
        self.endo_k_gate: Optional[nn.Linear] = None
        self.anchor_mix_ph: Optional[nn.Linear] = None
        self.hop_adv_ph: Optional[nn.Linear] = None
        self.hop_read_gate_ph: Optional[nn.Linear] = None
        if self.use_bt_head_selective_recall:
            # R163-A: 100% Native In-Cortex Head-Selective Semantic-Key & Read-Gated `B_t`
            # (Supersedes `endo_k_alpha`, `anchor_mix`, `hop_advance_gate` with 0 dead params!)
            self.endo_k_proj = nn.Linear(cfg.d_embed, D_sym, bias=False)
            self.endo_k_gate = nn.Linear(cfg.d_embed, K_e, bias=True)
            self.anchor_mix_ph = nn.Linear(cfg.d_embed, K_e * 3, bias=True)
            self.hop_adv_ph = nn.Linear(tick_ctrl_dim, K_e, bias=True)
            self.hop_read_gate_ph = nn.Linear(tick_ctrl_dim, K_e, bias=True)
            if torch.zeros(1).device.type != "meta":
                g_r163 = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 16300)
                with torch.no_grad():
                    w_k_init = torch.randn((D_sym, cfg.d_embed), generator=g_r163, dtype=torch.float32) * 0.02
                    self.endo_k_proj.weight.copy_(w_k_init.to(dtype=self.endo_k_proj.weight.dtype))
                    w_kg_init = torch.randn((K_e, cfg.d_embed), generator=g_r163, dtype=torch.float32) * 0.02
                    self.endo_k_gate.weight.copy_(w_kg_init.to(dtype=self.endo_k_gate.weight.dtype))
                    self.endo_k_gate.bias.fill_(-2.0)
                    if self.use_bt_sharp_chain_heads and K_e >= 2:
                        n_sem, n_chain_end = self._bt_sharp_chain_head_ranges()
                        self.endo_k_gate.bias[:n_sem].fill_(-1.5)
                        self.endo_k_gate.bias[n_sem:n_chain_end].fill_(-4.0)
                    w_am_init = torch.randn((K_e * 3, cfg.d_embed), generator=g_r163, dtype=torch.float32) * (1.0 / math.sqrt(float(cfg.d_embed)))
                    self.anchor_mix_ph.weight.copy_(w_am_init.to(dtype=self.anchor_mix_ph.weight.dtype))
                    self.anchor_mix_ph.bias.zero_()
                    w_ha_init = torch.randn((K_e, tick_ctrl_dim), generator=g_r163, dtype=torch.float32) * (1.0 / math.sqrt(float(tick_ctrl_dim)))
                    self.hop_adv_ph.weight.copy_(w_ha_init.to(dtype=self.hop_adv_ph.weight.dtype))
                    self.hop_adv_ph.bias.fill_(1.4)
                    # Zero-init so `w_read = 2 * sigmoid(0) = 1.0` at Step 0 with live Step-1 gradient!
                    self.hop_read_gate_ph.weight.zero_()
                    self.hop_read_gate_ph.bias.zero_()
        elif self.use_bt_contextual_key:
            self.endo_k_proj = nn.Linear(cfg.d_embed, D_sym, bias=False)
            if torch.zeros(1).device.type != "meta":
                g_a6k = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 16200)
                with torch.no_grad():
                    w_k_init = torch.randn((D_sym, cfg.d_embed), generator=g_a6k, dtype=torch.float32) * 0.02
                    self.endo_k_proj.weight.copy_(w_k_init.to(dtype=self.endo_k_proj.weight.dtype))
            # Exact Step-0 identity (`tanh(0) == 0` -> `k_sub == s_sub`) + Gate 9 2-step live current
            # (Step 1: `grad(endo_k_alpha) != 0` via non-zero `endo_k_proj`; Step 2: `grad(endo_k_proj) != 0`!)
            self.endo_k_alpha = nn.Parameter(torch.zeros((K_e,), dtype=torch.float32))
        self.bt_multihop_alpha: Optional[nn.Parameter] = (
            nn.Parameter(torch.zeros(1, dtype=torch.float32))
            if self.use_bt_decoupled_1hop_query
            else None
        )
        # Cortex v3.1 (Block B1): Tick>=1 Cortical Control Query Fusion (zero-init, +0 state bytes, 100% parallel scan)
        self.bt_q_ctrl: Optional[nn.Linear] = None
        if self.use_bt_read_ctrl:
            self.bt_q_ctrl = nn.Linear(d, D_sym, bias=False)
            nn.init.zeros_(self.bt_q_ctrl.weight)
        # Cortex v3.2 (Road B): Two-Stage Cortex Deep Write Key (zero-init, +0 state bytes, 100% parallel scan)
        self.bt_deep_ctx_proj: Optional[nn.Linear] = None
        if self.use_bt_two_stage_deep_write:
            self.bt_deep_ctx_proj = nn.Linear(d, cfg.d_embed, bias=False)
            nn.init.zeros_(self.bt_deep_ctx_proj.weight)
        self.bt_deep_ge_proj: Optional[nn.Linear] = None
        if self.use_bt_deep_dyn_ge:
            self.bt_deep_ge_proj = nn.Linear(d, D_sym, bias=False)
            nn.init.zeros_(self.bt_deep_ge_proj.weight)
        # Cortex v3.3 Memory Modes (`linear` | `deltaproduct_nh2`)
        self.bt_memory_mode: str = str(getattr(cfg, "bt_memory_mode", "linear"))
        self.dp_k2_proj: Optional[nn.Linear] = None
        self.dp_bt2_gate: Optional[nn.Linear] = None
        if self.bt_memory_mode == "deltaproduct_nh2":
            self.dp_k2_proj = nn.Linear(cfg.d_embed, D_sym, bias=False)
            nn.init.normal_(self.dp_k2_proj.weight, mean=0.0, std=0.02)
            self.dp_bt2_gate = nn.Linear(cfg.d_embed, K_e, bias=True)
            nn.init.zeros_(self.dp_bt2_gate.weight)
            nn.init.constant_(self.dp_bt2_gate.bias, -1.5)

    @torch.no_grad()
    def _get_r160_col_to_concepts_table(self, per_col: int) -> torch.Tensor:
        """Cached CSR-derived `[P, per_col]` local concept table per cortical column (zero Python loop in forward!)."""
        dev = self.grown_ter_ids.device
        ver = int(getattr(self.grown_ter_ids, "_version", 0))
        cached = getattr(self, "_r160_col_table_cache", None)
        if cached is not None and cached[0] == dev and cached[1] == per_col and cached[2] == ver:
            return cached[3]
        P = int(self.cfg.num_columns)
        d = int(self.cfg.d_node)
        V = int(self.cfg.vocab_size)
        k_g = int(self.k_grown)
        cols_flat = (self.grown_ter_ids.detach().to(dtype=torch.long) // d).reshape(-1)
        concepts_flat = torch.arange(V, device=dev, dtype=torch.long).unsqueeze(1).expand(V, k_g).reshape(-1)
        order = torch.argsort(cols_flat, stable=True)
        c_sorted = cols_flat[order]
        v_sorted = concepts_flat[order]
        counts = torch.bincount(c_sorted, minlength=P)
        starts = torch.zeros((P,), device=dev, dtype=torch.long)
        if P > 1:
            starts[1:] = torch.cumsum(counts[:-1], dim=0)
        slot_idx = torch.arange(per_col, device=dev, dtype=torch.long).unsqueeze(0)  # [1, per_col]
        valid_cnt = counts.unsqueeze(1).clamp(min=1)
        gather_pos = starts.unsqueeze(1) + (slot_idx % valid_cnt)
        gather_pos = gather_pos.clamp(max=max(0, v_sorted.numel() - 1))
        table = v_sorted[gather_pos]
        # Deterministic fallback for any empty column (e.g. L0)
        fallback = (torch.arange(P, device=dev, dtype=torch.long).unsqueeze(1) * 131 + slot_idx * 17) % V
        table = torch.where(counts.unsqueeze(1) > 0, table, fallback).contiguous()
        self._r160_col_table_cache = (dev, per_col, ver, table)
        return table

    def _compute_r160_local_readout_loss(
        self,
        h_agg_mpd: torch.Tensor,
        tgt_flat: torch.Tensor,
        sc_cap: float = 0.0,
    ) -> torch.Tensor:
        """R160 (R142b) Self-Normalized Local Lateral-Inhibition NLL (`O(K_local)` — ZERO global `[M, V]` Softmax,
        ZERO auxiliary loss!). Shared verbatim by `forward_reference` & `weave_pure_r117_turbo_forward_loss`."""
        assert self.r160_c_head is not None
        M = int(h_agg_mpd.size(0))
        P = int(self.cfg.num_columns)
        W = int(self.cfg.nodes_per_layer)
        d = int(self.cfg.d_node)
        V = int(self.cfg.vocab_size)
        K = min(int(self.r160_k_local), max(16, V - 1))
        k_g = int(self.k_grown)

        h_f = h_agg_mpd.float()
        h_pool = h_f.view(M, P, d).mean(dim=1)  # [M, d]
        c_hat = F.linear(h_pool, self.r160_c_head.weight.float(), self.r160_c_head.bias.float()).squeeze(-1)  # [M]

        with torch.no_grad():
            col_e = h_f.detach().view(M, P, d).pow(2).mean(dim=-1)  # [M, P]
            c_act = min(16, max(1, P - W))
            per_col = max(1, (K + c_act - 1) // c_act)
            top_cols = W + torch.topk(col_e[:, W:], k=c_act, dim=-1).indices  # [M, c_act]
            col_table = self._get_r160_col_to_concepts_table(per_col)         # [P, per_col]
            comp_ids = col_table[top_cols].reshape(M, c_act * per_col)[:, :K]  # [M, K]

        v_gain = self.grown_voltage_gain.float().clamp(0.5, float(getattr(self.cfg, "voltage_gain_max", 20.0)))
        w_grown_scaled = self.grown_syn_w.float() * v_gain
        rbias_f = self.resting_bias.float()
        tgt_l = tgt_flat.to(dtype=torch.long).clamp(0, V - 1)

        chunk_m = 1024
        ce_chunks: List[torch.Tensor] = []
        for m0 in range(0, M, chunk_m):
            m1 = min(M, m0 + chunk_m)
            mc = m1 - m0
            hc = h_f[m0:m1]
            tc = tgt_l[m0:m1]
            cc = comp_ids[m0:m1]
            cand = torch.cat([tc.unsqueeze(1), cc], dim=1)  # [mc, 1 + K]
            ter_c = self.grown_ter_ids[cand].to(dtype=torch.long)  # [mc, 1 + K, k_g]
            w_c = w_grown_scaled[cand]                      # [mc, 1 + K, k_g]
            h_g = hc.gather(1, ter_c.reshape(mc, -1)).view(mc, 1 + K, k_g)
            z_c = (h_g * w_c).sum(dim=-1) + rbias_f[cand]
            if sc_cap > 0.0:
                z_c = sc_cap * torch.tanh(z_c / sc_cap)
            z_pos = z_c[:, 0]
            z_neg = z_c[:, 1:].masked_fill(cc == tc.unsqueeze(1), -1.0e4)
            lse_neg = torch.logsumexp(z_neg, dim=-1)
            ch_c = c_hat[m0:m1]
            # Exact self-normalized local NCE log-likelihood (0.0 aux loss; unique finite eq. c* = 0.5*(z_pos + lse_neg))
            ce_c = F.softplus(-(z_pos - ch_c)) + F.softplus(lse_neg - ch_c)
            ce_chunks.append(ce_c)
        return torch.cat(ce_chunks, dim=0)

    @torch.no_grad()
    def decode_r160_active_union_logits(self, h_fin_n: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Optional `O(K_local)` active-column CSR union decode returning `(cand_ids [M, K], cand_logits [M, K])`."""
        P, M, d = h_fin_n.shape
        W = int(self.cfg.nodes_per_layer)
        V = int(self.cfg.vocab_size)
        K = min(int(self.r160_k_local), max(16, V))
        k_g = int(self.k_grown)
        h_mpd = h_fin_n.permute(1, 0, 2).reshape(M, P * d).float()
        col_e = h_mpd.view(M, P, d).pow(2).mean(dim=-1)
        c_act = min(16, max(1, P - W))
        per_col = max(1, (K + c_act - 1) // c_act)
        top_cols = W + torch.topk(col_e[:, W:], k=c_act, dim=-1).indices
        col_table = self._get_r160_col_to_concepts_table(per_col)
        cand_ids = col_table[top_cols].reshape(M, c_act * per_col)[:, :K]
        v_gain = self.grown_voltage_gain.float().clamp(0.5, float(getattr(self.cfg, "voltage_gain_max", 20.0)))
        w_grown_scaled = self.grown_syn_w.float() * v_gain
        ter_c = self.grown_ter_ids[cand_ids].to(dtype=torch.long)
        w_c = w_grown_scaled[cand_ids]
        h_g = h_mpd.gather(1, ter_c.reshape(M, -1)).view(M, K, k_g)
        z_c = (h_g * w_c).sum(dim=-1) + self.resting_bias.float()[cand_ids]
        sc_cap = float(getattr(self.cfg, "logit_reversal_softcap", 0.0))
        if sc_cap > 0.0:
            z_c = sc_cap * torch.tanh(z_c / sc_cap)
        return cand_ids, z_c

    @torch.no_grad()
    def enable_zero_shock_r152_upgrades_(
        self,
        use_tick0_cortical_vres: Optional[bool] = None,
        use_hub_headwise_gate: Optional[bool] = None,
        use_hub_head_gate: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Grafts `tick0_vres_alpha` (`0.0`) and/or `hub_head_gate` (`weight=0, bias=0` -> `2*sigmoid(0) == 1.0`)
        in-place onto ANY already-loaded `WeaveCortex` with exact `Step-0 Δloss == 0.0`, `max|Δlogit| == 0.0`,
        and `+0` inference decode state bytes."""
        dev = self.tok_emb.weight.device
        want_hhg = (use_hub_headwise_gate is True) or (use_hub_head_gate is True)
        if use_tick0_cortical_vres is True and not self.use_tick0_cortical_vres:
            self.cfg.use_tick0_cortical_vres = True
            self.use_tick0_cortical_vres = True
            self.tick0_vres_alpha = nn.Parameter(torch.zeros(self.cfg.n_districts, device=dev, dtype=torch.float32))
        if want_hhg and not self.use_hub_headwise_gate:
            self.cfg.use_hub_headwise_gate = True
            self.cfg.use_hub_head_gate = True
            self.use_hub_headwise_gate = True
            self.use_hub_head_gate = True
            hhg = nn.Linear(self.cfg.d_embed, self.cfg.n_hub_heads, bias=True, device=dev, dtype=torch.float32)
            nn.init.zeros_(hhg.weight)
            nn.init.zeros_(hhg.bias)
            self.hub_head_gate = hhg
        return {
            "use_tick0_cortical_vres": bool(self.use_tick0_cortical_vres),
            "use_hub_headwise_gate": bool(self.use_hub_headwise_gate),
            "use_hub_head_gate": bool(self.use_hub_head_gate),
            "decode_state_kb": self.decode_state_kb(),
            "n_total_params": sum(p.numel() for p in self.parameters()),
        }

    @torch.no_grad()
    def grow_by_mitosis(
        self,
        generation_idx: int = 0,
        target_d_ff: Optional[int] = None,
        symmetry_break_eps: float = 0.0,
        col_align_rot_eps: float = 0.0,
        syn_asym_eps: float = 0.0,
        double_k_grown: bool = True,
        reset_hebbian_trackers: bool = True,
        enable_tick0_cortical_vres: Optional[bool] = None,
        enable_hub_headwise_gate: Optional[bool] = None,
        seed: int = 2026136,
    ) -> Tuple["WeaveCortex", Dict[str, Any]]:
        """Executes exact zero-shock `2x` column mitosis (+ optional `mitosis_ffn_wider` and R152 upgrade grafting)."""
        from weave.cortical_mitosis import mitosis_columns_2x, mitosis_ffn_wider

        daughter, info = mitosis_columns_2x(
            self,
            generation_idx=generation_idx,
            symmetry_break_eps=symmetry_break_eps,
            col_align_rot_eps=col_align_rot_eps,
            syn_asym_eps=syn_asym_eps,
            double_k_grown=double_k_grown,
            reset_hebbian_trackers=reset_hebbian_trackers,
            seed=seed,
        )
        if target_d_ff is not None and int(target_d_ff) > int(daughter.cfg.d_ff):
            daughter, ffn_info = mitosis_ffn_wider(
                daughter, target_d_ff=int(target_d_ff), symmetry_break_eps=symmetry_break_eps, seed=seed + 17
            )
            info = dict(info)
            info["ffn_wider"] = ffn_info
        if enable_tick0_cortical_vres is not None or enable_hub_headwise_gate is not None:
            r152_info = daughter.enable_zero_shock_r152_upgrades_(
                use_tick0_cortical_vres=enable_tick0_cortical_vres,
                use_hub_headwise_gate=enable_hub_headwise_gate,
            )
            info = dict(info)
            info["r152_graft"] = r152_info
        return daughter, info

    def _compute_tick0_vres_col_scale(self, amp_dt: torch.dtype) -> Optional[torch.Tensor]:
        """Returns `[P, 1, 1]` per-district `tanh(tick0_vres_alpha)` gain (exact IEEE `0.0` at Step 0)."""
        if (not self.use_tick0_cortical_vres) or (self.tick0_vres_alpha is None):
            return None
        D = self.cfg.n_districts
        P = self.cfg.num_columns
        P_d = P // D
        return (
            torch.tanh(self.tick0_vres_alpha.float())
            .view(D, 1, 1, 1)
            .expand(D, P_d, 1, 1)
            .reshape(P, 1, 1)
            .to(dtype=amp_dt)
        )

    def _bt_sharp_chain_head_ranges(self) -> Tuple[int, int]:
        """R163-C / R163-D Role A / Role B split for long-horizon `B_t` heads (`K_e >= 2`):
          - Role A (Semantic Prefix Anchor): `range(0, n_sem)` where `n_sem = max(1, ku // 2)`
          - Role B (Sharp-Key Long-Horizon Chaining): `range(n_sem, n_chain_end)` where:
              - `bt_sharp_chain_n_heads == 0` (R163-C default): `n_chain_end = min(K_e, max(n_sem + 1, ku))`
              - `bt_sharp_chain_n_heads > 0` (R163-D): `n_chain_end = min(K_e, n_sem + bt_sharp_chain_n_heads)`."""
        K_e = int(self.n_endo_heads)
        ku = min(K_e, max(1, int(self.n_unitary_heads))) if int(self.n_unitary_heads) > 0 else max(1, K_e // 3)
        n_sem = max(1, ku // 2)
        n_chain_req = int(getattr(self, "bt_sharp_chain_n_heads", 0))
        if n_chain_req > 0:
            n_chain_end = min(K_e, n_sem + n_chain_req)
        else:
            n_chain_end = min(K_e, max(n_sem + 1, ku))
        return n_sem, n_chain_end

    @torch.no_grad()
    def init_revived_endo_timescales_(
        self,
        only_unitary_prefix: bool = False,
        hl_min: float = 1.8,
        hl_split: float = 120.0,
        hl_max: float = 640.0,
    ) -> None:
        """Genuinely scale-invariant log-spaced multi-timescale `B_t` initialization across ANY `K_e` (`1 .. 64+`, `0` RNG draws!):
          - Eliminates the legacy `spans[min(h_i, 4)]` truncation that cloned 60%–75% of heads at `1B` (`K_e=12`) & `5B` (`K_e=16`);
          - Heads `0 .. ku-1`: contiguous non-overlapping log-uniform bands spanning `HL50 in [hl_split, hl_max]` (`[120, 640]` tok,
            `ge` up to `~0.9994` on slowest head `0`, `dec in [0.0005, 0.0025]` strictly distinct per head, `<|eos|>` reset preserved);
          - Heads `ku .. K_e-1`: contiguous non-overlapping log-uniform bands spanning `HL50 in [hl_min, hl_split]` (`[1.8, 120]` tok,
            `dec in [0.0020, 0.0180]` strictly distinct per head, zero gap at `hl_split`);
          - R163-C (`use_bt_sharp_chain_heads=True`, `K_e >= 2`): splits long-horizon capacity into Role A (`0..n_sem-1`, slow
            multi-token semantic prefix anchor) and Role B (`n_sem..n_chain_end-1`, long `B_t` retention `dec=0.0004` + sharp
            1-token `e_t` with `g_key.bias=+2.5`, `gamma_e_logits=-2.2`, `endo_k_gate.bias=-4.0`)."""
        K_e = int(self.n_endo_heads)
        D_sub = int(self.d_sub)
        ku = min(K_e, max(1, int(self.n_unitary_heads))) if int(self.n_unitary_heads) > 0 else max(1, K_e // 3)
        dev = self.endo_gamma_e_logits.device
        if self.endo_gamma_e_logits.is_meta:
            return
        dt_ge = self.endo_gamma_e_logits.dtype
        dt_dec = self.endo_decay_k_logits.dtype
        dt_b = self.endo_g_key.bias.dtype
        ln2 = math.log(2.0)

        use_sharp_chain = bool(getattr(self, "use_bt_sharp_chain_heads", False)) and (K_e >= 2)
        if use_sharp_chain:
            n_sem, n_chain_end = self._bt_sharp_chain_head_ranges()
            n_long_sem = n_sem
            fast_start = n_chain_end
        else:
            n_sem, n_chain_end = ku, ku
            n_long_sem = ku
            fast_start = ku

        # 1. Long-horizon semantic heads `0 .. n_long_sem-1`: contiguous log-spaced bands across `[hl_split, hl_max]` (head 0 slowest!)
        long_edges = torch.linspace(math.log(float(hl_max)), math.log(float(hl_split)), steps=n_long_sem + 1, dtype=torch.float32, device=dev)
        dec_long_min = 0.0002 if float(hl_max) > 640.0 else 0.0005
        ge_long_ceil = 0.99985 if float(hl_max) > 640.0 else 0.9996
        dec_long_t = (
            torch.exp(torch.linspace(math.log(dec_long_min), math.log(0.0019), steps=n_long_sem, dtype=torch.float32, device=dev))
            if n_long_sem > 1
            else torch.tensor([0.0009 if float(hl_max) <= 640.0 else 0.0003], dtype=torch.float32, device=dev)
        )
        ge_long_chunks: List[torch.Tensor] = []
        for h_i in range(n_long_sem):
            log_hi = float(long_edges[h_i].item())
            log_lo = float(long_edges[h_i + 1].item())
            hl_vec = torch.exp(torch.linspace(log_lo, log_hi, steps=D_sub, dtype=torch.float32, device=dev))
            dec_h = float(dec_long_t[h_i].item())
            f_target = torch.exp(-ln2 / hl_vec)
            ge_h = (f_target / (1.0 - dec_h)).clamp(0.20, ge_long_ceil)
            ge_long_chunks.append(torch.log(ge_h / (1.0 - ge_h)))

        p_dec_long = (dec_long_t / 0.03).clamp(1e-4, 1.0 - 1e-4)
        logit_dec_long = torch.log(p_dec_long / (1.0 - p_dec_long))
        self.endo_decay_k_logits[:n_long_sem].copy_(logit_dec_long.to(dtype=dt_dec))
        self.endo_gamma_e_logits[: n_long_sem * D_sub].copy_(torch.cat(ge_long_chunks, dim=0).to(dtype=dt_ge))
        if n_long_sem > 1:
            self.endo_g_key.bias[:n_long_sem].copy_(torch.linspace(-1.9, -1.2, steps=n_long_sem, device=dev, dtype=dt_b))
            self.endo_beta.bias[:n_long_sem].copy_(torch.linspace(-0.2, 0.0, steps=n_long_sem, device=dev, dtype=dt_b))
        else:
            self.endo_g_key.bias[:1].fill_(-1.5)
            self.endo_beta.bias[:1].fill_(-0.1)

        # 1b. R163-C Role B — Sharp-Key Long-Horizon Chaining Head(s) `n_sem .. n_chain_end-1`:
        #     Long `B_t` matrix retention (`dec=0.0004`, `HL_B ≈ 1732`) + sharp 1-token `e_t` (`g_k ≈ 0.924`, `gamma_e ≈ 0.10`)
        if use_sharp_chain and n_chain_end > n_sem:
            p_dec_b = min(max(0.0004 / 0.03, 1e-4), 1.0 - 1e-4)
            logit_dec_b = math.log(p_dec_b / (1.0 - p_dec_b))
            self.endo_decay_k_logits[n_sem:n_chain_end].fill_(logit_dec_b)
            self.endo_gamma_e_logits[n_sem * D_sub : n_chain_end * D_sub].fill_(-2.2)
            self.endo_g_key.bias[n_sem:n_chain_end].fill_(2.5)
            self.endo_beta.bias[n_sem:n_chain_end].fill_(float(getattr(self, "bt_sharp_chain_beta_bias", 0.0)))
            if getattr(self, "endo_k_gate", None) is not None:
                self.endo_k_gate.bias[:n_sem].fill_(-1.5)
                self.endo_k_gate.bias[n_sem:n_chain_end].fill_(-4.0)

        if only_unitary_prefix or fast_start >= K_e:
            return

        # 2. Mid/fast heads `fast_start .. K_e-1`: contiguous log-spaced bands across `[hl_min, hl_split]` (head K_e-1 fastest!)
        n_fast = K_e - fast_start
        fast_edges = torch.linspace(math.log(float(hl_split)), math.log(float(hl_min)), steps=n_fast + 1, dtype=torch.float32, device=dev)
        dec_fast_t = (
            torch.exp(torch.linspace(math.log(0.0022), math.log(0.0220), steps=n_fast, dtype=torch.float32, device=dev))
            if n_fast > 1
            else torch.tensor([0.0060], dtype=torch.float32, device=dev)
        )
        ge_fast_chunks: List[torch.Tensor] = []
        for f_i in range(n_fast):
            log_hi = float(fast_edges[f_i].item())
            log_lo = float(fast_edges[f_i + 1].item())
            hl_vec = torch.exp(torch.linspace(log_lo, log_hi, steps=D_sub, dtype=torch.float32, device=dev))
            dec_h = float(dec_fast_t[f_i].item())
            f_target = torch.exp(-ln2 / hl_vec)
            ge_h = (f_target / (1.0 - dec_h)).clamp(0.15, 0.9994)
            ge_fast_chunks.append(torch.log(ge_h / (1.0 - ge_h)))

        p_dec_fast = (dec_fast_t / 0.03).clamp(1e-4, 1.0 - 1e-4)
        logit_dec_fast = torch.log(p_dec_fast / (1.0 - p_dec_fast))
        self.endo_decay_k_logits[fast_start:].copy_(logit_dec_fast.to(dtype=dt_dec))
        self.endo_gamma_e_logits[fast_start * D_sub :].copy_(torch.cat(ge_fast_chunks, dim=0).to(dtype=dt_ge))
        if n_fast > 1:
            self.endo_g_key.bias[fast_start:].copy_(torch.linspace(-0.9, 0.3, steps=n_fast, device=dev, dtype=dt_b))
            self.endo_beta.bias[fast_start:].copy_(torch.linspace(-0.05, 0.25, steps=n_fast, device=dev, dtype=dt_b))
        else:
            self.endo_g_key.bias[fast_start:].fill_(-0.3)
            self.endo_beta.bias[fast_start:].fill_(0.05)

    @torch.no_grad()
    def init_unchoked_cort_mem_timescales_(self, hl_min: float = 4.0, hl_max: float = 512.0) -> None:
        """Deterministically initializes `cort_mem_decay_logit` log-uniformly across `HL50 in [hl_min, hl_max]`
        so EVERY cortical column `p` possesses fast, medium, and slow dendritic channels (`0` RNG draws!)."""
        if not (self.use_cortical_cross_token_memory and hasattr(self, "cort_mem_decay_logit")):
            return
        if self.cort_mem_decay_logit.is_meta:
            return
        P, d_cm = self.cort_mem_decay_logit.shape
        dev = self.cort_mem_decay_logit.device
        dt = self.cort_mem_decay_logit.dtype
        p_frac = (torch.arange(P, dtype=torch.float32, device=dev).unsqueeze(1) + 0.5) / float(max(1, P))
        c_idx = torch.arange(d_cm, dtype=torch.float32, device=dev).unsqueeze(0)
        u_grid = (c_idx + p_frac) / float(max(1, d_cm))
        hl_grid = float(hl_min) * ((float(hl_max) / float(hl_min)) ** u_grid)
        if self.use_long_recall_slow_memory or float(hl_max) > 512.0:
            lam_ceil = min(0.99984, float(self.cort_mem_max_decay) - 1.0e-5)
        else:
            lam_ceil = min(0.9988, float(self.cort_mem_max_decay) - 2.0e-4)
        lam_grid = torch.exp(-math.log(2.0) / hl_grid).clamp(0.05, lam_ceil)
        logit_grid = torch.log(lam_grid / (1.0 - lam_grid))
        self.cort_mem_decay_logit.copy_(logit_grid.to(dtype=dt))

    @torch.no_grad()
    def wake_up_dormant_unitary_heads_(
        self,
        enable_decoupled_kv: bool = False,
        refresh_decayed_proj: bool = True,
    ) -> Dict[str, Any]:
        """Zero-shock `1B -> 5B` / `1B` Post-Train Graft Helper (`Step-0 Δloss == 0.0`, `max|Δlogit| == 0.0`):
        Converts a legacy `use_split_unitary_delta=True` checkpoint (whose `:ku` heads were dead `0.0`
        and whose `:ku` `endo_g_key` / `endo_beta` rows decayed under zero-grad Muon weight decay)
        into a revived multi-timescale `B_t` cortex by:
          1. Leaving trained heads `ku:` 100% untouched while re-initializing dormant `:ku` timescales (`HL50=120..640`);
          2. Refreshing dead/decayed `:ku` rows of `endo_g_key.weight` & `endo_beta.weight` via an isolated deterministic
             generator (`std=0.02`, masked to `0.0` at Step 0 by `endo_unitary_wakeup` -> exact `0.0` Step-0 shock!);
          3. Attaching zero-init `endo_unitary_wakeup` (`tanh(10 * 0) == 0` at Step 0 -> exact `0.0` loss/logit shock,
             with responsive opening under gentle continual AdamW LRs and immediate Step-1 `B_state[:, :ku]` activation);
          4. Optionally attaching zero-init `endo_v_proj` when `enable_decoupled_kv=True`."""
        ku = int(self.n_unitary_heads)
        assert ku > 0, "wake_up_dormant_unitary_heads_ requires n_unitary_heads > 0"
        dev = self.tok_emb.weight.device
        self.cfg.revive_unitary_bt = True
        self.cfg.use_endo_wakeup_gate = True
        self.revive_unitary_bt = True
        self.use_endo_wakeup_gate = True
        self.use_split_unitary_delta = False
        self.init_revived_endo_timescales_(only_unitary_prefix=True)
        prev_gk_row_norm = float(self.endo_g_key.weight[:ku].float().norm(dim=-1).mean().item())
        if refresh_decayed_proj:
            g_wu = torch.Generator(device="cpu").manual_seed(int(self.cfg.seed) + 15301)
            d_emb = int(self.cfg.d_embed)
            w_gk_new = torch.randn((ku, d_emb), generator=g_wu, dtype=torch.float32) * 0.02
            w_bt_new = torch.randn((ku, d_emb), generator=g_wu, dtype=torch.float32) * 0.02
            self.endo_g_key.weight[:ku].copy_(w_gk_new.to(device=dev, dtype=self.endo_g_key.weight.dtype))
            self.endo_beta.weight[:ku].copy_(w_bt_new.to(device=dev, dtype=self.endo_beta.weight.dtype))
        if getattr(self, "endo_unitary_wakeup", None) is None:
            self.endo_unitary_wakeup = nn.Parameter(torch.zeros(ku, device=dev, dtype=torch.float32))
        else:
            self.endo_unitary_wakeup.zero_()
        if enable_decoupled_kv:
            self.cfg.endo_decoupled_kv = True
            self.endo_decoupled_kv = True
            if getattr(self, "endo_v_proj", None) is None:
                self.endo_v_proj = nn.Linear(self.cfg.d_embed, self.cfg.d_sym, bias=False).to(device=dev)
            nn.init.zeros_(self.endo_v_proj.weight)
        return {
            "revived_heads": ku,
            "total_endo_heads": int(self.n_endo_heads),
            "prev_unitary_gk_row_norm": round(prev_gk_row_norm, 6),
            "refreshed_unitary_proj": bool(refresh_decayed_proj),
            "use_endo_wakeup_gate": True,
            "endo_decoupled_kv": bool(self.endo_decoupled_kv),
        }

    @torch.no_grad()
    def recalibrate_cort_mem_matched_unchoke_(self) -> Dict[str, Any]:
        """R153b Arm C helper: switches `CortMem` to convex Gated-EMA (`unchoke_cort_mem=True`) on a trained
        legacy checkpoint while matching BOTH Step-0 effective retention `f_cort` AND Step-0 write×read gain
        at per-column mean gate `g_bar_p = sigmoid(cort_mem_gate.bias_p)`. Keeps Step-0 `Δloss` near zero while
        removing the legacy `(1 - 0.35 * g_tok)` ceiling so gradient descent can freely lengthen `HL50`."""
        assert self.use_cortical_cross_token_memory and hasattr(self, "cort_mem_decay_logit")
        g_bar = torch.sigmoid(self.cort_mem_gate.bias.detach().float()).clamp(0.05, 0.99).unsqueeze(-1)  # [P, 1]
        lam_old = torch.sigmoid(self.cort_mem_decay_logit.detach().float())  # [P, d_cm]
        f_max = float(self.cort_mem_max_decay)
        f_old = (lam_old * (1.0 - 0.35 * g_bar) + 0.001).clamp(0.05, f_max)
        lam_ceil = min(0.9988, f_max - 2.0e-4)
        lam_new = (1.0 - (1.0 - f_old) / g_bar).clamp(0.05, lam_ceil)
        # Scale `cort_mem_read[p, c, :]` by `(1 - lam_old) / (1 - lam_new)` so `g_scale_new * W_read_new == g_scale_old * W_read_old`!
        gain_ratio = ((1.0 - lam_old) / (1.0 - lam_new).clamp(min=1e-5)).clamp(1e-4, 2.0)  # [P, d_cm]
        self.cort_mem_read.mul_(gain_ratio.unsqueeze(-1).to(dtype=self.cort_mem_read.dtype))
        logit_new = torch.log(lam_new / (1.0 - lam_new))
        self.cort_mem_decay_logit.copy_(logit_new.to(dtype=self.cort_mem_decay_logit.dtype))
        self.cfg.unchoke_cort_mem = True
        self.unchoke_cort_mem = True
        hl_matched = (math.log(2.0) / (-torch.log(f_old.clamp(1e-4, 0.9999)))).reshape(-1)
        return {
            "mode": "matched_unchoke_cort_mem",
            "step0_matched_hl50_median_tok": round(float(hl_matched.median().item()), 3),
            "mean_read_gain_ratio": round(float(gain_ratio.mean().item()), 5),
        }

    @torch.no_grad()
    def enable_direct_cort_mem_unchoke_(self, match_stationary_gain: bool = True) -> Dict[str, Any]:
        """R153b Arm D helper: directly enables convex Gated-EMA (`unchoke_cort_mem=True`) while preserving
        the checkpoint's trained `(cort_mem_decay_logit, cort_mem_write, cort_mem_read)` column pairings,
        immediately unlocking slow columns' realized `HL50` from `~2.2` tokens up to `~50..500+` tokens.
        When `match_stationary_gain=True`, rescales `cort_mem_read[p, c, :]` by the stationary-sum ratio
        `((1 - lam) * g_bar) / (1 - f_old)` so `10x-100x` longer memory horizons do not cause an `8x` Step-0 DC
        amplitude spike (`+2.75` nats -> `~0.1` nats)!"""
        assert self.use_cortical_cross_token_memory and hasattr(self, "cort_mem_decay_logit")
        g_bar = torch.sigmoid(self.cort_mem_gate.bias.detach().float()).clamp(0.05, 0.99).unsqueeze(-1)
        lam = torch.sigmoid(self.cort_mem_decay_logit.detach().float())
        f_max = float(self.cort_mem_max_decay)
        f_old = (lam * (1.0 - 0.35 * g_bar) + 0.001).clamp(0.05, f_max)
        f_new = (1.0 - (1.0 - lam) * g_bar).clamp(0.05, f_max)
        mean_stat_ratio = 1.0
        if match_stationary_gain:
            # Stationary sum of m_t scales as g_scale / (1 - f); under convex EMA g_scale / (1 - f_new) == 1.0,
            # whereas legacy had ((1 - lam) * g_bar) / (1 - f_old) << 1 on slow columns!
            stat_ratio = (((1.0 - lam) * g_bar) / (1.0 - f_old).clamp(min=1e-5)).clamp(1e-4, 2.0)
            self.cort_mem_read.mul_(stat_ratio.unsqueeze(-1).to(dtype=self.cort_mem_read.dtype))
            mean_stat_ratio = float(stat_ratio.mean().item())
        self.cfg.unchoke_cort_mem = True
        self.unchoke_cort_mem = True
        hl_new = (math.log(2.0) / (-torch.log(f_new.clamp(1e-4, 0.9999)))).reshape(-1)
        return {
            "mode": "direct_unchoke_cort_mem",
            "match_stationary_gain": bool(match_stationary_gain),
            "mean_stationary_gain_ratio": round(mean_stat_ratio, 5),
            "step0_unchoked_hl50_median_tok": round(float(hl_new.median().item()), 3),
            "step0_unchoked_hl50_p90_tok": round(float(torch.quantile(hl_new, 0.90).item()), 3),
        }

    def _compute_endo_gates_and_v(
        self,
        xc32: torch.Tensor,
        s_sub: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Unified `B_t` gate & optional decoupled-value helper shared by `forward_reference`, `forward_step`,
        and `forward_step_multipulse` (`xc32` is `[B, L, d_embed]` or `[B, d_embed]`)."""
        K_e, D_sub = self.n_endo_heads, self.d_sub
        gk = torch.sigmoid(self.endo_g_key(xc32))
        bt_raw = torch.sigmoid(self.endo_beta(xc32))
        ku = self.n_unitary_heads
        bt_scale = 1.98 if bool(getattr(self, "use_bt_householder_beta", False)) else 1.15
        if self.use_split_unitary_delta and ku > 0:
            bt = torch.cat([1.85 + 0.14 * bt_raw[..., :ku], bt_scale * bt_raw[..., ku:]], dim=-1)
            gk_eff = torch.cat([torch.zeros_like(gk[..., :ku]), gk[..., ku:]], dim=-1)
            dec_raw = 0.03 * torch.sigmoid(self.endo_decay_k_logits)
            dec = torch.cat([torch.zeros_like(dec_raw[:ku]), dec_raw[ku:]], dim=0)
        else:
            bt = bt_scale * bt_raw
            w_wu = getattr(self, "endo_unitary_wakeup", None)
            if self.use_endo_wakeup_gate and w_wu is not None and ku > 0:
                wu_shape = (1, 1, ku) if gk.dim() == 3 else (1, ku)
                w_u = torch.tanh(10.0 * w_wu.float()).view(wu_shape)
                gk_eff = torch.cat([w_u * gk[..., :ku], gk[..., ku:]], dim=-1)
            else:
                gk_eff = gk
            dec = 0.03 * torch.sigmoid(self.endo_decay_k_logits)
        ge = torch.sigmoid(self.endo_gamma_e_logits).view(K_e, D_sub)
        if self.endo_decoupled_kv and getattr(self, "endo_v_proj", None) is not None:
            v_delta = self.endo_v_proj(xc32).view(*s_sub.shape)
            v_sub: Optional[torch.Tensor] = F.normalize(s_sub + v_delta, dim=-1, eps=1e-6)
        else:
            v_sub = None
        return gk_eff, bt, ge, dec, v_sub

    def _build_bt_surp_floor(self, device: torch.device) -> torch.Tensor:
        """Phase A-6 (§5.2.1): Per-head log-graded `B_t` surprise write floor (`+0` params, `+0` state bytes).
        Slow/unitary heads `0..ku-1` get sparse episodic floors `[0.002 .. 0.01]` (log-spaced);
        fast/medium heads `ku..K_e-1` retain `[0.10 .. 0.15]` (log-spaced)."""
        K_e = int(self.n_endo_heads)
        ku = min(K_e, max(1, int(self.n_unitary_heads))) if int(self.n_unitary_heads) > 0 else max(1, K_e // 3)
        if bool(getattr(self, "use_bt_sharp_chain_heads", False)) and K_e >= 2:
            _, n_chain_end = self._bt_sharp_chain_head_ranges()
            ku = max(ku, n_chain_end)
        slow_f = (
            torch.exp(torch.linspace(math.log(0.002), math.log(0.01), steps=ku, dtype=torch.float32, device=device))
            if ku > 1
            else torch.tensor([0.002], dtype=torch.float32, device=device)
        )
        n_fast = K_e - ku
        if n_fast <= 0:
            return slow_f
        fast_f = (
            torch.exp(torch.linspace(math.log(0.10), math.log(0.15), steps=n_fast, dtype=torch.float32, device=device))
            if n_fast > 1
            else torch.tensor([0.15], dtype=torch.float32, device=device)
        )
        return torch.cat([slow_f, fast_f], dim=0)

    def _compute_bt_contextual_key(
        self,
        xc32: torch.Tensor,
        s_sub: torch.Tensor,
    ) -> torch.Tensor:
        """Decoupled contextual/semantic `B_t` write key `k_sub` while keeping `v_sub == s_sub` 100% pure:
          - R163-A (`use_bt_head_selective_recall=True`): suppressible per-head semantic key
            `g_sem = sigmoid(endo_k_gate(xc32))` (`[*, K_e, 1]`),
            `k_sem = normalize(endo_k_proj(xc32).view(*s_sub.shape), dim=-1)`,
            `k_sub = normalize((1 - g_sem) * s_sub + g_sem * k_sem, dim=-1)`.
          - Phase A-6 (`use_bt_contextual_key=True`):
            `k_sub = normalize(s_sub + tanh(endo_k_alpha) * W_k(xc32), dim=-1)`."""
        if (
            bool(getattr(self, "use_bt_head_selective_recall", False))
            and getattr(self, "endo_k_proj", None) is not None
            and getattr(self, "endo_k_gate", None) is not None
        ):
            g_sem = torch.sigmoid(
                F.linear(xc32, self.endo_k_gate.weight.float(), self.endo_k_gate.bias.float())
            ).unsqueeze(-1)
            if (
                bool(getattr(self, "use_bt_sharp_chain_heads", False))
                and bool(getattr(self, "bt_sharp_chain_lock_literal", False))
                and int(self.n_endo_heads) >= 2
            ):
                n_sem, n_chain_end = self._bt_sharp_chain_head_ranges()
                if n_chain_end > n_sem:
                    mask_g = torch.ones((int(self.n_endo_heads), 1), device=g_sem.device, dtype=g_sem.dtype)
                    mask_g[n_sem:n_chain_end, :] = 0.0
                    g_sem = g_sem * mask_g
            k_sem_raw = F.linear(xc32, self.endo_k_proj.weight.float()).view_as(s_sub)
            k_sem = k_sem_raw * torch.rsqrt((k_sem_raw * k_sem_raw).sum(dim=-1, keepdim=True) + 0.05)
            return F.normalize((1.0 - g_sem) * s_sub + g_sem * k_sem, dim=-1, eps=1e-6)
        if (
            (not bool(getattr(self, "use_bt_contextual_key", False)))
            or getattr(self, "endo_k_proj", None) is None
            or getattr(self, "endo_k_alpha", None) is None
        ):
            return s_sub
        k_delta = F.linear(xc32, self.endo_k_proj.weight.float()).view_as(s_sub)
        if s_sub.ndim == 4:
            k_scale = torch.tanh(self.endo_k_alpha.float()).view(1, 1, self.n_endo_heads, 1)
        else:
            k_scale = torch.tanh(self.endo_k_alpha.float()).view(1, self.n_endo_heads, 1)
        return F.normalize(s_sub + k_scale * k_delta, dim=-1, eps=1e-6)

    def _compute_anchor_p_sub(
        self,
        xc_2d: torch.Tensor,
        sym_hub: torch.Tensor,
        e_flat: torch.Tensor,
        sym_dir: torch.Tensor,
    ) -> torch.Tensor:
        """Initial `B_t` query anchor `p_sub`: per-head `(sym_hub[h], e_inc[h], sym_dir[h])` mix when
        `use_bt_head_selective_recall=True`, else legacy scalar 3-way mix."""
        if bool(getattr(self, "use_bt_head_selective_recall", False)) and getattr(self, "anchor_mix_ph", None) is not None:
            m_tok = xc_2d.size(0)
            K_e, D_sub = self.n_endo_heads, self.d_sub
            sh_h = sym_hub.view(m_tok, K_e, D_sub)
            sh_h = sh_h * torch.rsqrt((sh_h * sh_h).sum(dim=-1, keepdim=True) + 0.05)
            ef_h = e_flat.view(m_tok, K_e, D_sub)
            ef_h = ef_h * torch.rsqrt((ef_h * ef_h).sum(dim=-1, keepdim=True) + 0.05)
            sd_h = sym_dir.view(m_tok, K_e, D_sub)
            sd_h = sd_h * torch.rsqrt((sd_h * sd_h).sum(dim=-1, keepdim=True) + 0.05)
            amix_ph = F.softmax(
                F.linear(xc_2d, self.anchor_mix_ph.weight.float(), self.anchor_mix_ph.bias.float()).view(m_tok, K_e, 3),
                dim=-1,
            )
            p_mix_h = amix_ph[..., 0:1] * sh_h + amix_ph[..., 1:2] * ef_h + amix_ph[..., 2:3] * sd_h
            return F.normalize(p_mix_h.reshape(m_tok, K_e * D_sub), dim=-1, eps=1e-5)
        assert self.anchor_mix is not None
        amix = F.softmax(self.anchor_mix(xc_2d), dim=-1)
        return F.normalize(amix[:, 0:1] * sym_hub + amix[:, 1:2] * e_flat + amix[:, 2:3] * sym_dir, dim=-1, eps=1e-5)

    def _compute_bt_query(
        self,
        q_bt: torch.Tensor,
        p_sub: torch.Tensor,
        tick: int,
        h_ctrl: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes `B_t` read query for `tick`:
          - R163-D (`use_bt_decoupled_1hop_query=True`): `q_bt` at `tick==0`, `normalize(q_bt + tanh(alpha)*p_sub)` at `tick>=1`.
          - Cortex v3.1 (`use_bt_read_ctrl=True`): at `tick >= 1`, fuses zero-init `bt_q_ctrl(h_ctrl)` directly into `q_base`.
        When both are disabled, returns `p_sub` identically (zero overhead)."""
        if (
            bool(getattr(self, "use_bt_decoupled_1hop_query", False))
            and getattr(self, "bt_multihop_alpha", None) is not None
        ):
            q_base = (
                q_bt
                if tick == 0
                else F.normalize(q_bt + torch.tanh(self.bt_multihop_alpha.float()) * p_sub, dim=-1, eps=1e-5)
            )
        else:
            q_base = p_sub
        if (
            bool(getattr(self, "use_bt_read_ctrl", False))
            and tick >= 1
            and h_ctrl is not None
            and getattr(self, "bt_q_ctrl", None) is not None
        ):
            delta_q = F.linear(h_ctrl.float(), self.bt_q_ctrl.weight.float())
            return F.normalize(q_base + delta_q, dim=-1, eps=1e-5)
        return q_base

    def _compute_bt_deep_ctx(self, xc32: torch.Tensor, h_ctrl_0: torch.Tensor) -> torch.Tensor:
        """Cortex v3.2 (Road B): `deep_ctx = xc32 + W_deep_ctx(h_ctrl_0)` (zero-init Step-0 identity, +0 state bytes)."""
        assert self.bt_deep_ctx_proj is not None
        delta = F.linear(h_ctrl_0.float(), self.bt_deep_ctx_proj.weight.float())
        if xc32.ndim == 3:
            delta = delta.view_as(xc32)
        return xc32 + delta

    def _apply_bt_deep_dyn_ge(
        self,
        ge: torch.Tensor,
        h_ctrl_0: torch.Tensor,
        bsz: int,
        seq_len: Optional[int] = None,
    ) -> torch.Tensor:
        """Cortex v3.2 (Road B): input-modulated eligibility retention `ge = sigmoid(gamma_e_logits + W_deep_ge(h_ctrl_0))`."""
        if (not self.use_bt_deep_dyn_ge) or self.bt_deep_ge_proj is None:
            return ge
        K_e, D_sub = self.n_endo_heads, self.d_sub
        delta_logit = F.linear(h_ctrl_0.float(), self.bt_deep_ge_proj.weight.float())
        if seq_len is not None:
            base_logit = self.endo_gamma_e_logits.float().view(1, 1, K_e, D_sub)
            return torch.sigmoid(base_logit + delta_logit.view(bsz, seq_len, K_e, D_sub))
        base_logit = self.endo_gamma_e_logits.float().view(1, K_e, D_sub)
        return torch.sigmoid(base_logit + delta_logit.view(bsz, K_e, D_sub))

    def _compute_bt_hop_update(
        self,
        raw_hop: torch.Tensor,
        p_sub: torch.Tensor,
        ctrl32: torch.Tensor,
    ) -> torch.Tensor:
        """Per-tick `B_t` hop readout & pointer update: per-head normalized `p_hop[h]` + per-head
        `g_adv[h]` & `w_read[h] = 2 * sigmoid(...)` when `use_bt_head_selective_recall=True`, else legacy."""
        if (
            bool(getattr(self, "use_bt_head_selective_recall", False))
            and getattr(self, "hop_adv_ph", None) is not None
            and getattr(self, "hop_read_gate_ph", None) is not None
        ):
            m_tok = p_sub.size(0)
            K_e, D_sub = self.n_endo_heads, self.d_sub
            raw_hop_h = raw_hop.view(m_tok, K_e, D_sub)
            p_hop_h = raw_hop_h * torch.rsqrt((raw_hop_h * raw_hop_h).sum(dim=-1, keepdim=True) + 0.05)
            g_adv_h = torch.sigmoid(
                F.linear(ctrl32, self.hop_adv_ph.weight.float(), self.hop_adv_ph.bias.float())
            ).unsqueeze(-1)
            w_read_h = (
                2.0
                * torch.sigmoid(
                    F.linear(ctrl32, self.hop_read_gate_ph.weight.float(), self.hop_read_gate_ph.bias.float())
                )
            ).unsqueeze(-1)
            p_sub_h = p_sub.view(m_tok, K_e, D_sub)
            p_new_h = (1.0 - g_adv_h) * p_sub_h + g_adv_h * w_read_h * p_hop_h
            return F.normalize(p_new_h.reshape(m_tok, K_e * D_sub) + 0.15 * self.ptr_residual(ctrl32), dim=-1, eps=1e-5)
        assert self.hop_advance_gate is not None
        hn_sq = (raw_hop * raw_hop).sum(dim=-1, keepdim=True)
        hn_denom = hn_sq + 4e-6
        p_hop = (torch.sqrt(hn_sq + 1e-12) / hn_denom) * raw_hop + (4e-6 / hn_denom) * p_sub
        g_adv = torch.sigmoid(self.hop_advance_gate(ctrl32))
        return F.normalize((1.0 - g_adv) * p_sub + g_adv * p_hop + 0.15 * self.ptr_residual(ctrl32), dim=-1, eps=1e-5)

    def _compute_cort_mem_gates(
        self,
        g_tok: torch.Tensor,
        lam_p: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Unified `CortMem` `(f_cort_cm, g_scale_cm)` helper (`unchoke_cort_mem` convex Gated-EMA vs legacy)."""
        g_scale = (1.0 - lam_p) * g_tok
        if self.unchoke_cort_mem:
            f_cort = (1.0 - g_scale).clamp(0.05, self.cort_mem_max_decay)
        else:
            f_cort = (lam_p * (1.0 - 0.35 * g_tok) + 0.001).clamp(0.05, self.cort_mem_max_decay)
        return f_cort, g_scale

    def attach_personal_capsule(self, capsule: Any, freeze_mother: bool = True) -> None:
        """Attaches a hot-pluggable Camp 3 Personal Brain Card without modifying any mother weights."""
        if freeze_mother:
            for p in self.parameters():
                p.requires_grad_(False)
        self._active_personal_capsule = capsule

    def detach_personal_capsule(self) -> Optional[Any]:
        """Detaches any active personal capsule, restoring 100% pure mother behavior with zero overhead."""
        cap = self._active_personal_capsule
        self._active_personal_capsule = None
        return cap

    def create_personal_capsule(self, mode: str = "hybrid_dend_ffn") -> WeavePersonalCapsule:
        """Instantiates a fresh Camp 3 Personal Brain Card matched to this cortex (zero-init identity)."""
        dev = self.tok_emb.weight.device
        return WeavePersonalCapsule(self, mode=mode).to(dev)

    @contextlib.contextmanager
    def _maybe_bind_personal_capsule(self):
        cap = getattr(self, "_active_personal_capsule", None)
        if cap is None or getattr(self, "_capsule_bound_depth", 0) > 0:
            yield
            return
        ctx_fn = getattr(cap, "bind", None) or getattr(cap, "apply_to_mother", None)
        if ctx_fn is None:
            yield
            return
        self._capsule_bound_depth = getattr(self, "_capsule_bound_depth", 0) + 1
        try:
            with ctx_fn(self):
                yield
        finally:
            self._capsule_bound_depth = max(0, getattr(self, "_capsule_bound_depth", 1) - 1)

    def organ_state_breakdown_kb(self) -> Dict[str, float]:
        """Exact dual-precision (`BF16 nominal` AND `FP32 init_state physical`) living state accounting (`AGENTS.md §4.3`)."""
        cfg = self.cfg
        bt_kb = (self.n_endo_heads * (self.d_sub * self.d_sub + self.d_sub) * 4.0) / 1024.0
        hub_bf16_kb = (cfg.m_hub * (2 * cfg.d_hub + cfg.d_sym) * 2.0) / 1024.0
        hub_fp32_kb = (cfg.m_hub * (2 * cfg.d_hub + cfg.d_sym) * 4.0) / 1024.0
        int_kb = (cfg.d_int * 4.0) / 1024.0
        n_cm_slots = max(1, int(cfg.max_ticks) - 1) if self.use_inter_tick_cort_mem else 1
        cm_bf16_kb = ((n_cm_slots * cfg.num_columns * self.d_cort_mem * 2.0) / 1024.0) if self.use_cortical_cross_token_memory else 0.0
        cm_fp32_kb = ((n_cm_slots * cfg.num_columns * self.d_cort_mem * 4.0) / 1024.0) if self.use_cortical_cross_token_memory else 0.0
        kin_kb = (2.0 * cfg.d_embed * 2.0) / 1024.0
        wave_bf16_kb, wave_fp32_kb = (0.0, 0.0)
        if bool(getattr(self, "use_cortical_wave_cadence", False)):
            from weave.cortical_wave_cadence import wave_extra_state_kb
            wave_bf16_kb, wave_fp32_kb = wave_extra_state_kb(self)
        slow_bf16_kb, slow_fp32_kb = (0.0, 0.0)
        if bool(getattr(self, "use_hierarchical_slow_clock", False)):
            from weave.hierarchical_slow_clock import slow_clock_extra_state_kb
            slow_bf16_kb, slow_fp32_kb = slow_clock_extra_state_kb(self)
        core_bf16_kb = bt_kb + hub_bf16_kb + int_kb + cm_bf16_kb + wave_bf16_kb + slow_bf16_kb
        core_fp32_kb = bt_kb + hub_fp32_kb + int_kb + cm_fp32_kb + wave_fp32_kb + slow_fp32_kb
        out_kb = {
            "endo_bt_kb": round(bt_kb, 2),
            "spatial_hub_kb": round(hub_bf16_kb, 2),
            "spatial_hub_fp32_kb": round(hub_fp32_kb, 2),
            "charge_int_kb": round(int_kb, 2),
            "cort_mem_kb": round(cm_bf16_kb, 2),
            "cort_mem_fp32_kb": round(cm_fp32_kb, 2),
            "cort_mem_slots": int(n_cm_slots if self.use_cortical_cross_token_memory else 0),
            "kinematics_delay_kb": round(kin_kb, 2),
            "total_decode_state_kb": round(core_bf16_kb, 2),
            "actual_fp32_init_state_kb": round(core_fp32_kb + kin_kb + (8.0 / 1024.0), 2),
            "total_with_kinematics_kb": round(core_bf16_kb + kin_kb, 2),
            "bt_to_hub_ratio": round(bt_kb / max(1e-6, hub_bf16_kb), 3),
        }
        if bool(getattr(self, "use_cortical_wave_cadence", False)):
            out_kb["wave_latch_kb"] = round(wave_bf16_kb, 2)
        if bool(getattr(self, "use_hierarchical_slow_clock", False)):
            out_kb["slow_clock_hold_kb"] = round(slow_bf16_kb, 2)
        return out_kb

    def decode_state_kb(self) -> float:
        return self.organ_state_breakdown_kb()["total_decode_state_kb"]

    def effective_mlp_weights(self, dtype: torch.dtype) -> Tuple[Any, Any]:
        """Materializes effective MLP weights ONCE per step outside the tick loop:
          - `allometric_ffn_mode == "slim_fast_fat_slow"`: returns `((mlp_gu_fast, mlp_gu_slow), (mlp_down_fast, mlp_down_slow))`
            with zero dead parameters (`mlp_gu = mlp_down = None`) and 2-zone per-tier / `_grouped_mm` dispatch;
          - `use_macrocolumn_shared_ffn == True`: returns concatenated `(mlp_gu_eff, mlp_down_eff)`;
          - default `"uniform"`: returns `(mlp_gu_dt, mlp_down_dt)`."""
        if getattr(self.cfg, "allometric_ffn_mode", "uniform") == "slim_fast_fat_slow":
            assert self.mlp_gu_fast is not None and self.mlp_down_fast is not None
            assert self.mlp_gu_slow is not None and self.mlp_down_slow is not None
            return (
                (self.mlp_gu_fast.to(dtype=dtype), self.mlp_gu_slow.to(dtype=dtype)),
                (self.mlp_down_fast.to(dtype=dtype), self.mlp_down_slow.to(dtype=dtype)),
            )
        if (not bool(getattr(self.cfg, "use_macrocolumn_shared_ffn", False))) or (self.mlp_shared_gu is None) or (self.mlp_shared_down is None):
            assert self.mlp_gu is not None and self.mlp_down is not None
            return self.mlp_gu.to(dtype=dtype), self.mlp_down.to(dtype=dtype)
        D = self.cfg.n_districts
        P = self.cfg.num_columns
        P_d = P // D
        d = self.cfg.d_node
        gu_p = self.mlp_gu.to(dtype=dtype)
        g_p, u_p = gu_p.chunk(2, dim=-1)
        gu_s = self.mlp_shared_gu.to(dtype=dtype).unsqueeze(1).expand(D, P_d, d, -1).reshape(P, d, -1)
        g_s, u_s = gu_s.chunk(2, dim=-1)
        mlp_gu_eff = torch.cat([g_p, g_s, u_p, u_s], dim=-1).contiguous()
        down_p = self.mlp_down.to(dtype=dtype)
        down_s = self.mlp_shared_down.to(dtype=dtype).unsqueeze(1).expand(D, P_d, -1, d).reshape(P, -1, d)
        mlp_down_eff = torch.cat([down_p, down_s], dim=1).contiguous()
        return mlp_gu_eff, mlp_down_eff

    def apply_homeostatic_districts(
        self, dist_scores: torch.Tensor, defer_cnt_to_router: bool = False
    ) -> torch.Tensor:
        """Turrigiano physiological dead-zone homeostasis (`0.0` auxiliary loss!):
          - **Blocker-4 Fix**: Strictly READ-ONLY with respect to `homeo_score_mean_ema` & `homeo_bias` during
            forward() so all ticks and microbatches within a step see the exact same frozen pre-step snapshot!
          - Detached district score/count sums are staged in `_homeo_acc_*` and applied ONCE after `opt.step()`
            via `step_homeostatic_districts_(sync_ddp=...)`!
          - Permissive dead-zone `[homeo_min_rate=8%, homeo_max_rate=60%]`: zero penalty or egalitarian pull
            inside `[8%, 60%]` so code/math/sensory districts specialize freely!"""
        if not self.use_homeostatic_districts:
            return dist_scores
        cfg = self.cfg
        if bool(getattr(cfg, "use_damped_homeostasis", False)):
            # R128D v3 (A): Per-token zero-mean unit-RMS normalization across districts (O(1) per-token pure fn!).
            # Eliminates score_mean_ema treadmill explosion (+89/-346), keeps std=1 in linear tanh zone, max span <= 5.0!
            mu_tok = dist_scores.mean(dim=-1, keepdim=True)
            diff = dist_scores - mu_tok
            rms_tok = diff.pow(2).mean(dim=-1, keepdim=True).add(1e-4).sqrt()
            normed = diff / rms_tok
            bounded = 2.5 * torch.tanh(normed / 2.5)
            out_adj = bounded + self.homeo_bias.to(dtype=dist_scores.dtype).unsqueeze(0)
        else:
            centered = dist_scores - self.homeo_score_mean_ema.to(dtype=dist_scores.dtype).unsqueeze(0)
            bounded = 3.5 * torch.tanh(centered / 3.5)
            out_adj = bounded + self.homeo_bias.to(dtype=dist_scores.dtype).unsqueeze(0)
        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                D = cfg.n_districts
                k_act = cfg.k_active_districts
                self._homeo_acc_score_sum.add_(dist_scores.detach().float().sum(dim=0))
                if not defer_cnt_to_router:
                    topd = out_adj.detach().topk(k_act, dim=-1).indices
                    self._homeo_acc_cnt_sum.add_(torch.bincount(topd.reshape(-1), minlength=D).float())
                self._homeo_acc_tok_count.add_(float(out_adj.size(0)))
        return out_adj

    def _threshold_ignition_target_frac(self) -> float:
        """Target per-district firing rate `p_target` (defaults to `k_active_districts / n_districts`)."""
        cfg = self.cfg
        min_floor = 0.01 if bool(getattr(cfg, "use_ti_thermostat_v2", False)) else 0.05
        p_ann = getattr(self, "_ti_p_target_anneal_cur", None)
        if p_ann is not None and float(p_ann) > 0.0:
            return min(0.95, max(min_floor, float(p_ann)))
        tgt = float(getattr(cfg, "threshold_ignition_target_frac", 0.0))
        if tgt <= 0.0:
            tgt = float(cfg.k_active_districts) / float(max(1, int(cfg.n_districts)))
        return min(0.95, max(min_floor, tgt))

    def _compute_ti_reflex_z(self, err_z: torch.Tensor) -> torch.Tensor:
        """Gradient-free physiological LC-NE reflex activation from standardized surprise `err_z`.
        Strictly detached fp32 math (zero auxiliary loss).
        Default (`deadzone == 0.0`, `power == 1.0`) is bit-for-bit identical to `F.relu(err_z.detach())`."""
        z = err_z.detach().float()
        dz = float(self.ti_reflex_deadzone)
        pw = float(self.ti_reflex_power)
        if dz == 0.0 and pw == 1.0:
            return F.relu(z)
        excess = F.relu(z - dz) if dz > 0.0 else F.relu(z)
        if pw != 1.0:
            return excess.pow(pw)
        return excess

    @torch.no_grad()
    def _get_wm_district_adj(self, device: torch.device) -> torch.Tensor:
        """Lazily builds and caches the row-normalized `[D, D]` off-diagonal white-matter
        district adjacency matrix `A_wm[d_src, d_dst]` from `self.in_nbrs` (`R157` connectome).
        Rebuilds automatically whenever `self._wm_topo_version` changes (+0 params, +0 buffers)."""
        cur_ver = int(getattr(self, "_wm_topo_version", 0))
        cached = getattr(self, "_wm_dist_adj_cache", None)
        if cached is not None and int(getattr(self, "_wm_dist_adj_ver", -1)) == cur_ver and cached.device == device:
            return cached
        P = int(self.cfg.num_columns)
        D = int(self.cfg.n_districts)
        P_d = max(1, P // D)
        in_nb = self.in_nbrs.detach().long()
        d_src = (in_nb // P_d).reshape(-1)
        d_dst = (
            (torch.arange(P, device=in_nb.device, dtype=torch.long) // P_d)
            .unsqueeze(1)
            .expand(P, 3)
            .reshape(-1)
        )
        valid = d_src != d_dst
        adj = torch.zeros((D, D), device=in_nb.device, dtype=torch.float32)
        if bool(valid.any().item()):
            flat_idx = d_src[valid] * D + d_dst[valid]
            adj.view(-1).scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.float32))
        row_sum = adj.sum(dim=-1, keepdim=True)
        off_diag = (1.0 - torch.eye(D, device=in_nb.device, dtype=torch.float32)) / float(max(1, D - 1))
        adj = torch.where(row_sum > 0.0, adj / row_sum.clamp(min=1.0), off_diag)
        adj = adj.to(device=device)
        self._wm_dist_adj_cache = adj
        self._wm_dist_adj_ver = cur_ver
        return adj

    def _compute_ti_reflex_pulse(
        self,
        err_z: torch.Tensor,
        a_prev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Phase D-2 R162-B: Gradient-free physiological reflex pulse `[M, 1]` or `[M, D]`.
        Modes (all strictly `.detach()`, 0 aux loss, token-independent for bsz=1 & Gate 2A/2B parity):
          - `"relu"` (default): `relu(err_z)` broadcast uniformly (100% bit-identical to `0be4a14`).
          - `"signed"`: zero-centered signed `err_z` (easy tokens <0 drop districts, hard tokens >0 surge).
          - `"topo_wm"`: positive `relu(err_z)` routed along R157 white-matter district adjacency `A_wm`.
          - `"signed_topo_wm"`: easy tokens (`err_z<0`) get uniform negative inhibition; hard tokens (`err_z>0`)
            recruit topologically connected R157 white-matter neighbors (overall expectation = `E[err_z] ≈ 0`)."""
        mode = str(getattr(self, "ti_reflex_mode", "relu"))
        if mode == "relu":
            return self._compute_ti_reflex_z(err_z).unsqueeze(-1)
        z = err_z.detach().float()
        if mode == "signed":
            dz = float(self.ti_reflex_deadzone)
            pw = float(self.ti_reflex_power)
            if dz == 0.0 and pw == 1.0:
                return z.unsqueeze(-1)
            mag = F.relu(z.abs() - dz) if dz > 0.0 else z.abs()
            if pw != 1.0:
                mag = mag.pow(pw)
            return (torch.sign(z) * mag).unsqueeze(-1)
        # "topo_wm" or "signed_topo_wm"
        pos_z = self._compute_ti_reflex_z(z)
        if a_prev is not None:
            a_wm = self._get_wm_district_adj(z.device)
            p_prev = a_prev.detach().float()
            p_simplex = p_prev / p_prev.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            nbr = torch.matmul(p_simplex, a_wm)
            nbr_scale = nbr / nbr.mean(dim=-1, keepdim=True).clamp(min=1e-6)
            pos_drive = pos_z.unsqueeze(-1) * nbr_scale
        else:
            pos_drive = pos_z.unsqueeze(-1)
        if mode == "topo_wm":
            return pos_drive
        # "signed_topo_wm": combine hard-token WM neighbor recruitment with easy-token uniform suppression
        neg_z = -self._compute_ti_reflex_z(-z)
        return pos_drive + neg_z.unsqueeze(-1)

    def _compute_threshold_ignition_routing(
        self,
        dist_logits: torch.Tensor,
        a_prev: Optional[torch.Tensor],
        record_homeo: bool = True,
        allow_auto_calibrate: bool = True,
        reflex_z: Optional[torch.Tensor] = None,
        flux_z: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Arm E: Zero-Auxiliary-Loss Threshold Ignition + Zero-Diagonal Lateral Excitation.
        Supports clean opt-in 2x2 Arm E v2 flags (both default False -> exact legacy Arm E):
          - `use_ti_thermostat_v2`: soft-bounds `logits_f = 8 * tanh(dist_logits / 8)` and widens `homeo_theta` clamp to `(-32, 32)`.
          - `use_ti_resonance_gate`: keeps bounded simplex `w_norm` for next-tick lateral excitation `a_prev @ W_lat`,
            and uses non-diluting `active_gates = tanh(a / tau)` with untruncated 100% natural full-brain ignition (`ti_max_active_frac = 1.0` default).
        Returns `(active_mask [M, D] bool, active_gates [M, D] fp32, w_norm [M, D] fp32, fallback_frac_t 0-D fp32)`."""
        use_thermo_v2 = bool(getattr(self.cfg, "use_ti_thermostat_v2", False))
        use_res_gate = bool(getattr(self.cfg, "use_ti_resonance_gate", False))
        theta_lim = 32.0 if (use_thermo_v2 or use_res_gate) else 8.0

        raw_f = dist_logits.float()
        D_real = int(self.cfg.n_districts)
        if bool(getattr(self, "use_ti_norm_reflex", False)) or int(getattr(self, "ti_n_null_districts", 0)) > 0:
            # R128D v3 (A) / R164-A2: Smooth unit-RMS spherical projection across ALL (D + D_null) districts
            # (O(1) pure fn, 0 tanh saturation, +0.05 floor avoids amplifying near-zero step-0 init noise in Gate 2B
            # while capping RMS < 1.0 forever!). When D_null > 0, slice only the D real districts after projection.
            mu_tok = raw_f.mean(dim=-1, keepdim=True)
            diff_tok = raw_f - mu_tok
            rms_tok = diff_tok.pow(2).mean(dim=-1, keepdim=True).add(0.05).sqrt()
            logits_all = diff_tok / rms_tok
            logits_f = logits_all[:, :D_real] if logits_all.size(-1) > D_real else logits_all
        elif use_thermo_v2:
            logits_f = 8.0 * torch.tanh(raw_f[:, :D_real] / 8.0) if raw_f.size(-1) > D_real else 8.0 * torch.tanh(raw_f / 8.0)
        else:
            logits_f = raw_f[:, :D_real] if raw_f.size(-1) > D_real else raw_f
        if self._ti_collect_logits_box is not None:
            self._ti_collect_logits_box.append(logits_f.detach())

        # Warm-start auto-calibration on first real batch if `homeo_theta` is uncalibrated (cached Python bool -> 0 per-tick sync!)
        if self._homeo_theta_calibrated_py is None:
            self._homeo_theta_calibrated_py = bool(self._homeo_theta_calibrated.item())
        if (
            self.training and allow_auto_calibrate
            and (self._ti_collect_logits_box is None)
            and (self._ti_collect_multitick_box is None)
            and (not self._homeo_theta_calibrated_py)
            and logits_f.size(0) >= 4
        ):
            with torch.no_grad():
                p_tgt = self._threshold_ignition_target_frac()
                q_theta = torch.quantile(logits_f.detach(), q=1.0 - p_tgt, dim=0).clamp(-theta_lim, theta_lim)
                if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                    dist.all_reduce(q_theta, op=dist.ReduceOp.AVG)
                self.homeo_theta.copy_(q_theta)
                self._homeo_theta_calibrated.fill_(True)
                self._homeo_theta_calibrated_py = True
                if hasattr(self, "homeo_rate_ema"):
                    self.homeo_rate_ema.fill_(p_tgt)

        u = logits_f - self.homeo_theta.float().unsqueeze(0)
        if hasattr(self, "homeo_bias"):
            u = u + self.homeo_bias.float().unsqueeze(0)
        if a_prev is not None:
            w_lat = self.lateral_excite_w.float() * self._lateral_off_diag_mask.float()
            u = u + torch.matmul(a_prev.float(), w_lat)
        if reflex_z is not None and bool(getattr(self, "_active_ti_norm_reflex", False)):
            u_det = u.detach()
            u_std = (u_det - u_det.mean(dim=-1, keepdim=True)).pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            rz_f = reflex_z.float().unsqueeze(-1) if reflex_z.ndim == 1 else reflex_z.float()
            u = u + (float(self.ti_reflex_gain) * rz_f) * u_std
        if flux_z is not None and bool(getattr(self, "_active_ti_flux_reflex", False)):
            # R164-A1: Zero-centered dimensionless inter-tick epistemic flux recruitment (NO relu -> easy contracts, hard surges!)
            u_det_f = u.detach()
            u_std_f = (u_det_f - u_det_f.mean(dim=-1, keepdim=True)).pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            fz_f = flux_z.float().unsqueeze(-1) if flux_z.ndim == 1 else flux_z.float()
            u = u + (float(self.ti_flux_reflex_gain) * fz_f) * u_std_f

        active_mask = u > 0.0
        a = F.relu(u)

        if use_res_gate:
            D_tot = int(u.size(-1))
            max_frac = float(getattr(self.cfg, "ti_max_active_frac", 1.0))
            max_k = max(1, min(D_tot, int(round(max_frac * D_tot))))
            if max_k < D_tot:
                # Pure GPU top-k safety cap by u (zero .item(), never slices by district index)
                top_idx = torch.topk(u, k=max_k, dim=-1).indices
                cap_mask = torch.zeros_like(active_mask)
                cap_mask.scatter_(1, top_idx, True)
                active_mask = active_mask & cap_mask
                a = torch.where(active_mask, a, torch.zeros_like(a))

        row_cnt = active_mask.sum(dim=-1)
        zero_rows = row_cnt == 0
        fb_frac_t = zero_rows.detach().float().mean()
        top1_idx = u.argmax(dim=-1, keepdim=True)
        top1_mask = torch.zeros_like(active_mask)
        top1_mask.scatter_(1, top1_idx, True)
        zr_2d = zero_rows.unsqueeze(-1)
        active_mask = torch.where(zr_2d, top1_mask, active_mask)
        fb_gate = F.softplus(u) + 1e-3
        a = torch.where(zr_2d & top1_mask, fb_gate, a)

        w_norm = a / (a.sum(dim=-1, keepdim=True) + 1e-4)
        if use_res_gate:
            tau_g = max(1e-4, float(getattr(self.cfg, "ti_resonance_tau", 0.30)))
            active_gates = torch.tanh(a / tau_g)
        else:
            k_target = self._threshold_ignition_target_frac() * float(self.cfg.n_districts)
            active_gates = torch.tanh(k_target * w_norm)

        if self._ti_collect_multitick_box is not None:
            with torch.no_grad():
                eff_drive = u.detach().float() + self.homeo_theta.detach().float().unsqueeze(0)
                self._ti_collect_multitick_box["eff_drives"].append(eff_drive)
                self._ti_collect_multitick_box["act_sum"].add_(active_mask.detach().float().sum(dim=0))
                self._ti_collect_multitick_box["fb_sum"] += float(zero_rows.detach().float().sum().item())
                self._ti_collect_multitick_box["tok_cnt"] += int(active_mask.size(0))

        if record_homeo and self.training and torch.is_grad_enabled():
            with torch.no_grad():
                self._homeo_acc_score_sum.add_(logits_f.detach().sum(dim=0))
                self._homeo_acc_cnt_sum.add_(active_mask.detach().float().sum(dim=0))
                self._homeo_acc_tok_count.add_(float(logits_f.size(0)))

        if bool(getattr(self.cfg, "use_ti_avalanche_lateral", False)):
            a_lat = active_gates / math.sqrt(float(max(1, int(self.cfg.n_districts))))
            if bool(getattr(self.cfg, "use_ti_density_norm_lateral", False)):
                p_tgt = float(self._threshold_ignition_target_frac())
                ti_lat_scale = min(4.0, 0.25 / max(p_tgt, 0.05))
                if ti_lat_scale != 1.0:
                    a_lat = a_lat * ti_lat_scale
        else:
            a_lat = w_norm
        return active_mask, active_gates, a_lat, fb_frac_t

    @torch.no_grad()
    def _record_threshold_ignition_telemetry_(
        self,
        active_per_tok: torch.Tensor,
        fallback_frac: Any,
        per_tok_nll: Optional[torch.Tensor] = None,
        per_tok_err: Optional[torch.Tensor] = None,
    ) -> None:
        """Lazily stashes Arm E ignition telemetry tensors with ZERO CPU-GPU syncs; materialized on query."""
        self._pending_ignition_telemetry = (
            active_per_tok.detach(),
            fallback_frac.detach() if torch.is_tensor(fallback_frac) else float(fallback_frac),
            per_tok_nll.detach() if per_tok_nll is not None else None,
            per_tok_err.detach() if per_tok_err is not None else None,
        )

    @torch.no_grad()
    def get_threshold_ignition_telemetry(self) -> Dict[str, Any]:
        """Returns the latest Arm E threshold-ignition telemetry snapshot (materializes pending GPU tensors on demand)."""
        if self._pending_ignition_telemetry is not None:
            active_per_tok, fallback_frac, per_tok_nll, per_tok_err = self._pending_ignition_telemetry
            self._pending_ignition_telemetry = None
            act_f = active_per_tok.float().reshape(-1)
            if act_f.numel() > 0:
                D = float(max(1, int(self.cfg.n_districts)))
                q50 = float(torch.quantile(act_f, 0.50).item())
                q90 = float(torch.quantile(act_f, 0.90).item())
                q99 = float(torch.quantile(act_f, 0.99).item())
                def _pearson_corr(x_t: torch.Tensor, y_t: Optional[torch.Tensor]) -> Optional[float]:
                    if y_t is None:
                        return None
                    yf = y_t.float().reshape(-1)
                    if yf.numel() != x_t.numel() or yf.numel() < 2:
                        return None
                    finite_m = torch.isfinite(x_t) & torch.isfinite(yf)
                    if int(finite_m.sum().item()) < 2:
                        return None
                    ax = x_t[finite_m]
                    ay = yf[finite_m]
                    ax_c = ax - ax.mean()
                    ay_c = ay - ay.mean()
                    denom = (ax_c.pow(2).sum().sqrt() * ay_c.pow(2).sum().sqrt()).item()
                    if denom > 1e-12:
                        return round(float((ax_c * ay_c).sum().item() / denom), 5)
                    return None
                active_nll_corr = _pearson_corr(act_f, per_tok_nll)
                active_err_corr = _pearson_corr(act_f, per_tok_err)
                w_off = self.lateral_excite_w.detach().float() * self._lateral_off_diag_mask.float()
                n_off = max(1.0, float(self.cfg.n_districts * (self.cfg.n_districts - 1)))
                fb_val = float(fallback_frac.item()) if torch.is_tensor(fallback_frac) else float(fallback_frac)
                aw_alpha = (
                    round(float(self.ti_axon_wake_alpha.detach().float().item()), 6)
                    if getattr(self, "ti_axon_wake_alpha", None) is not None
                    else None
                )
                ei_alpha = (
                    round(float(self.ti_err_ignite_alpha.detach().float().item()), 6)
                    if getattr(self, "ti_err_ignite_alpha", None) is not None
                    else None
                )
                self._last_ignition_telemetry = {
                    "mean_active_districts": round(float(act_f.mean().item()), 4),
                    "min_active_districts": round(float(act_f.min().item()), 4),
                    "p50_active_districts": round(q50, 4),
                    "p90_active_districts": round(q90, 4),
                    "p99_active_districts": round(q99, 4),
                    "p99_to_p50_active_ratio": round(q99 / max(q50, 1e-4), 4),
                    "max_active_districts": round(float(act_f.max().item()), 4),
                    "frac_global_ignition": round(float((act_f >= 0.5 * D).float().mean().item()), 5),
                    "fallback_0_pct": round(100.0 * fb_val, 4),
                    "theta_mean": round(float(self.homeo_theta.detach().float().mean().item()), 5),
                    "theta_min": round(float(self.homeo_theta.detach().float().min().item()), 5),
                    "theta_max": round(float(self.homeo_theta.detach().float().max().item()), 5),
                    "lateral_w_rms": round(float((w_off.pow(2).sum() / n_off).sqrt().item()), 6),
                    "active_nll_corr": active_nll_corr,
                    "active_err_corr": active_err_corr,
                    "ti_axon_wake_alpha": aw_alpha,
                    "ti_err_ignite_alpha": ei_alpha,
                }
        return dict(self._last_ignition_telemetry)

    @torch.no_grad()
    def calibrate_threshold_ignition_(self, sample_idx: torch.Tensor) -> Dict[str, Any]:
        """Warm-start calibrator for Arm E (`use_threshold_ignition=True`):
        Collects initial `dist_logits` on `sample_idx` across all ticks and sets `homeo_theta` to the
        per-district `(1 - p_target)` quantile so warm-starting from a legacy checkpoint starts smoothly
        near `p_target` (default `25%`) active districts with zero shock."""
        assert self.use_threshold_ignition, "calibrate_threshold_ignition_ requires use_threshold_ignition=True"
        was_training = self.training
        self.eval()
        collected: List[torch.Tensor] = []
        self._ti_collect_logits_box = collected
        try:
            self.forward_reference(sample_idx, targets=None)
        finally:
            self._ti_collect_logits_box = None
            self.train(was_training)
        logits_all = torch.cat(collected, dim=0)
        p_tgt = self._threshold_ignition_target_frac()
        theta_lim = (
            32.0
            if (
                bool(getattr(self.cfg, "use_ti_thermostat_v2", False))
                or bool(getattr(self.cfg, "use_ti_resonance_gate", False))
            )
            else 8.0
        )
        q_theta = torch.quantile(logits_all.float(), q=1.0 - p_tgt, dim=0).clamp(-theta_lim, theta_lim)
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(q_theta, op=dist.ReduceOp.AVG)
        self.homeo_theta.copy_(q_theta)
        self._homeo_theta_calibrated.fill_(True)
        self._homeo_theta_calibrated_py = True
        if hasattr(self, "homeo_rate_ema"):
            self.homeo_rate_ema.fill_(p_tgt)
        realized = float((logits_all.float() > self.homeo_theta.float().unsqueeze(0)).float().mean().item())
        return {
            "p_target": round(p_tgt, 4),
            "realized_active_frac": round(realized, 4),
            "theta_mean": round(float(self.homeo_theta.mean().item()), 5),
            "theta_min": round(float(self.homeo_theta.min().item()), 5),
            "theta_max": round(float(self.homeo_theta.max().item()), 5),
            "n_samples": int(logits_all.size(0)),
        }

    @torch.no_grad()
    def calibrate_threshold_ignition_multitick_(
        self,
        sample_batches: Sequence[Any],
        n_iters: int = 8,
        damping: float = 0.5,
        tol: float = 0.015,
        override_dtype: Optional[torch.dtype] = None,
        sync_ddp: bool = True,
    ) -> Dict[str, Any]:
        """Gradient-free multi-tick fixed-point calibrator for Arm E (`use_threshold_ignition=True`).
        Starts from current `self.homeo_theta` (preserving mother's lateral-balanced sign/magnitude
        structure after co-mitosis) and runs full `max_ticks` forward passes including `a_prev @ W_lat`
        and `norm_reflex`, iterating damped quantile fixed-point updates until every district's
        full-tick firing rate converges to `p_target`. Leaves model weights, eval/train mode, and
        staged homeo accumulators completely untouched."""
        assert self.use_threshold_ignition, "calibrate_threshold_ignition_multitick_ requires use_threshold_ignition=True"
        assert len(sample_batches) > 0, "calibrate_threshold_ignition_multitick_ requires at least one batch"
        D = int(self.cfg.n_districts)
        dev = self.homeo_theta.device
        p_tgt = self._threshold_ignition_target_frac()
        theta_lim = (
            32.0
            if (
                bool(getattr(self.cfg, "use_ti_thermostat_v2", False))
                or bool(getattr(self.cfg, "use_ti_resonance_gate", False))
            )
            else 8.0
        )
        do_ddp = bool(sync_ddp and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1)
        if do_ddp:
            dist.broadcast(self.homeo_theta, src=0)
        if hasattr(self, "homeo_bias"):
            self.homeo_bias.zero_()

        was_training = self.training
        prev_pending_telem = self._pending_ignition_telemetry
        self.eval()
        rates = torch.full((D,), p_tgt, device=dev, dtype=torch.float32)
        fb_frac = 0.0
        max_rate_err = 0.0
        total_tok_cnt = 0
        iters_run = 0
        converged = False
        try:
            for it in range(int(n_iters) + 1):
                box: Dict[str, Any] = {
                    "eff_drives": [],
                    "act_sum": torch.zeros((D,), device=dev, dtype=torch.float32),
                    "fb_sum": 0.0,
                    "tok_cnt": 0,
                }
                self._ti_collect_multitick_box = box
                for item in sample_batches:
                    if isinstance(item, tuple):
                        xb_i, mp_i = item[0], item[1]
                    else:
                        xb_i, mp_i = item, None
                    use_amp_cal = (dev.type == "cuda") and (override_dtype in (torch.bfloat16, torch.float16))
                    with torch.amp.autocast("cuda", dtype=override_dtype, enabled=use_amp_cal):
                        self.forward(
                            xb_i,
                            targets=None,
                            media_pack=mp_i,
                            override_dtype=override_dtype,
                            use_turbo=False,
                        )
                self._ti_collect_multitick_box = None

                stats = torch.cat(
                    [
                        box["act_sum"],
                        torch.tensor([box["fb_sum"], float(box["tok_cnt"])], device=dev, dtype=torch.float32),
                    ],
                    dim=0,
                )
                if do_ddp:
                    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                act_global = stats[:D]
                fb_global = float(stats[D].item())
                tok_global = max(1.0, float(stats[D + 1].item()))
                rates = act_global / tok_global
                fb_frac = fb_global / tok_global
                total_tok_cnt = int(round(tok_global))
                max_rate_err = float((rates - p_tgt).abs().max().item())
                dead_cnt = int((rates <= 0.01).sum().item())
                iters_run = it

                is_conv = (max_rate_err <= float(tol)) and (dead_cnt == 0)
                if do_ddp:
                    stop_t = torch.tensor([1 if (is_conv or it == int(n_iters)) else 0], device=dev, dtype=torch.int32)
                    dist.broadcast(stop_t, src=0)
                    should_stop = bool(stop_t.item() == 1)
                    conv_t = torch.tensor([1 if is_conv else 0], device=dev, dtype=torch.int32)
                    dist.broadcast(conv_t, src=0)
                    converged = bool(conv_t.item() == 1)
                else:
                    converged = is_conv
                    should_stop = is_conv or (it == int(n_iters))
                if should_stop:
                    break

                eff_all = torch.cat(box["eff_drives"], dim=0)
                if eff_all.size(0) > 65536:
                    stride = max(1, (eff_all.size(0) + 65535) // 65536)
                    eff_all = eff_all[::stride]
                q_theta = torch.quantile(eff_all, q=1.0 - p_tgt, dim=0).clamp(-theta_lim, theta_lim)
                if do_ddp:
                    dist.all_reduce(q_theta, op=dist.ReduceOp.AVG)
                new_theta = (
                    (1.0 - float(damping)) * self.homeo_theta.float() + float(damping) * q_theta
                ).clamp(-theta_lim, theta_lim)
                self.homeo_theta.copy_(new_theta)
                if do_ddp:
                    dist.broadcast(self.homeo_theta, src=0)
        finally:
            self._ti_collect_multitick_box = None
            self.reset_staged_homeo_accumulators_()
            self._pending_ignition_telemetry = prev_pending_telem
            self.train(was_training)

        self._homeo_theta_calibrated.fill_(True)
        self._homeo_theta_calibrated_py = True
        if hasattr(self, "homeo_rate_ema"):
            self.homeo_rate_ema.fill_(p_tgt)
        if hasattr(self, "homeo_bias"):
            self.homeo_bias.zero_()
        return {
            "p_target": round(p_tgt, 4),
            "iters": int(iters_run),
            "converged": bool(converged),
            "mean_active": round(float(rates.sum().item()), 4),
            "realized_active_frac": round(float(rates.mean().item()), 4),
            "min_district_rate": round(float(rates.min().item()), 5),
            "max_district_rate": round(float(rates.max().item()), 5),
            "max_rate_err": round(max_rate_err, 5),
            "alive_districts": int((rates > 0.01).sum().item()),
            "n_districts": D,
            "fallback_0_pct": round(100.0 * fb_frac, 4),
            "theta_mean": round(float(self.homeo_theta.mean().item()), 5),
            "theta_min": round(float(self.homeo_theta.min().item()), 5),
            "theta_max": round(float(self.homeo_theta.max().item()), 5),
            "n_samples": int(total_tok_cnt),
        }

    @torch.no_grad()
    def reset_staged_homeo_accumulators_(self) -> None:
        """Clears all per-step non-gradient staging accumulators on a skipped non-finite step so stale NaN/Inf
        from an aborted forward pass can never leak into `step_homeostatic_districts_()` on the next step."""
        for buf_nm in (
            "_homeo_acc_score_sum",
            "_homeo_acc_cnt_sum",
            "_homeo_acc_tok_count",
            "_ti_err_acc_sum",
            "_ti_err_acc_sq_sum",
            "_ti_err_acc_cnt",
            "_ti_flux_acc_sum",
            "_ti_flux_acc_sq_sum",
            "_ti_flux_acc_cnt",
            "_skim_acc_early_sum",
            "_skim_acc_tok_cnt",
            "_skim_acc_err_sq_sum",
            "_skim_acc_err_cnt",
        ):
            buf = getattr(self, buf_nm, None)
            if torch.is_tensor(buf):
                buf.zero_()

    @torch.no_grad()
    def step_homeostatic_districts_(self, sync_ddp: bool = True) -> None:
        """Applies the staged homeostatic district update ONCE per optimizer step (after `opt.step()`),
        all-reducing staging sums across DDP ranks first so all GPUs maintain bit-identical homeostatic state."""
        if bool(getattr(self, "use_hierarchical_slow_clock", False)):
            from weave.hierarchical_slow_clock import step_slow_clock_districts_and_cadence_
            step_slow_clock_districts_and_cadence_(self, sync_ddp=sync_ddp)
            return
        if not (self.use_homeostatic_districts or bool(getattr(self, "use_threshold_ignition", False))):
            return
        use_skim = bool(getattr(self.cfg, "use_epistemic_homeo_skimming", False))
        use_ti_err = bool(getattr(self, "_active_ti_err_stats", False))
        use_ti_flux = bool(getattr(self, "_active_ti_flux_reflex", False))
        do_ddp = bool(sync_ddp and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1)
        D = self.cfg.n_districts
        sk_early = sk_tok = sk_err_sq = sk_err_cnt = 0.0
        ti_err_sum = ti_err_sq_sum = ti_err_cnt = 0.0
        ti_flux_sum = ti_flux_sq_sum = ti_flux_cnt = 0.0
        if do_ddp:
            parts = [self._homeo_acc_score_sum, self._homeo_acc_cnt_sum, self._homeo_acc_tok_count.view(1)]
            if use_skim:
                parts.extend([
                    self._skim_acc_early_sum.view(1),
                    self._skim_acc_tok_cnt.view(1),
                    self._skim_acc_err_sq_sum.view(1),
                    self._skim_acc_err_cnt.view(1),
                ])
            if use_ti_err:
                parts.extend([
                    self._ti_err_acc_sum.view(1),
                    self._ti_err_acc_sq_sum.view(1),
                    self._ti_err_acc_cnt.view(1),
                ])
            if use_ti_flux:
                parts.extend([
                    self._ti_flux_acc_sum.view(1),
                    self._ti_flux_acc_sq_sum.view(1),
                    self._ti_flux_acc_cnt.view(1),
                ])
            packed = torch.cat(parts, dim=0)
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            score_sum = packed[:D]
            cnt_sum = packed[D : 2 * D]
            packed_cpu = packed.tolist()
            homeo_vec_finite = all(math.isfinite(float(v)) for v in packed_cpu[: 2 * D])
            scalars_cpu = packed_cpu[2 * D :]
            tok_cnt = float(scalars_cpu[0])
            sc_idx = 1
            if use_skim:
                sk_early, sk_tok, sk_err_sq, sk_err_cnt = (
                    float(scalars_cpu[sc_idx]),
                    float(scalars_cpu[sc_idx + 1]),
                    float(scalars_cpu[sc_idx + 2]),
                    float(scalars_cpu[sc_idx + 3]),
                )
                sc_idx += 4
            if use_ti_err:
                ti_err_sum, ti_err_sq_sum, ti_err_cnt = (
                    float(scalars_cpu[sc_idx]),
                    float(scalars_cpu[sc_idx + 1]),
                    float(scalars_cpu[sc_idx + 2]),
                )
                sc_idx += 3
            if use_ti_flux:
                ti_flux_sum, ti_flux_sq_sum, ti_flux_cnt = (
                    float(scalars_cpu[sc_idx]),
                    float(scalars_cpu[sc_idx + 1]),
                    float(scalars_cpu[sc_idx + 2]),
                )
        else:
            score_sum = self._homeo_acc_score_sum
            cnt_sum = self._homeo_acc_cnt_sum
            sc_tensors = [score_sum, cnt_sum, self._homeo_acc_tok_count.view(1)]
            if use_skim:
                sc_tensors.extend([
                    self._skim_acc_early_sum.view(1),
                    self._skim_acc_tok_cnt.view(1),
                    self._skim_acc_err_sq_sum.view(1),
                    self._skim_acc_err_cnt.view(1),
                ])
            if use_ti_err:
                sc_tensors.extend([
                    self._ti_err_acc_sum.view(1),
                    self._ti_err_acc_sq_sum.view(1),
                    self._ti_err_acc_cnt.view(1),
                ])
            if use_ti_flux:
                sc_tensors.extend([
                    self._ti_flux_acc_sum.view(1),
                    self._ti_flux_acc_sq_sum.view(1),
                    self._ti_flux_acc_cnt.view(1),
                ])
            packed_cpu = [float(v) for v in torch.cat(sc_tensors, dim=0).tolist()]
            homeo_vec_finite = all(math.isfinite(v) for v in packed_cpu[: 2 * D])
            scalars_cpu = packed_cpu[2 * D :]
            tok_cnt = scalars_cpu[0]
            sc_idx = 1
            if use_skim:
                sk_early, sk_tok, sk_err_sq, sk_err_cnt = (
                    scalars_cpu[sc_idx],
                    scalars_cpu[sc_idx + 1],
                    scalars_cpu[sc_idx + 2],
                    scalars_cpu[sc_idx + 3],
                )
                sc_idx += 4
            if use_ti_err:
                ti_err_sum, ti_err_sq_sum, ti_err_cnt = (
                    scalars_cpu[sc_idx],
                    scalars_cpu[sc_idx + 1],
                    scalars_cpu[sc_idx + 2],
                )
                sc_idx += 3
            if use_ti_flux:
                ti_flux_sum, ti_flux_sq_sum, ti_flux_cnt = (
                    scalars_cpu[sc_idx],
                    scalars_cpu[sc_idx + 1],
                    scalars_cpu[sc_idx + 2],
                )

        if math.isfinite(tok_cnt) and tok_cnt > 0.0 and homeo_vec_finite:
            cfg = self.cfg
            alpha_ema = max(1e-4, 1.0 - float(cfg.homeo_ema_decay))
            batch_m = score_sum / tok_cnt
            cnts = cnt_sum / tok_cnt
            if bool(getattr(self, "use_threshold_ignition", False)):
                # Arm E Gradient-Free Metabolic Thermostat: theta_i <- theta_i + lr * deadzone(p_bar_i - p_target)
                self.homeo_rate_ema.mul_(1.0 - alpha_ema).add_(cnts, alpha=alpha_ema)
                p_tgt = self._threshold_ignition_target_frac()
                err_ti = self.homeo_rate_ema - p_tgt
                dz_ti = float(getattr(cfg, "threshold_ignition_deadzone", 0.01))
                use_thermo_v2 = bool(getattr(cfg, "use_ti_thermostat_v2", False))
                use_res_gate = bool(getattr(cfg, "use_ti_resonance_gate", False))
                raw_lr_ti = float(getattr(cfg, "threshold_ignition_lr", 0.04))
                if use_thermo_v2 or use_res_gate:
                    same_sign = ((err_ti > 0.0) & (cnts > p_tgt)) | ((err_ti < 0.0) & (cnts < p_tgt))
                    eff_err_ti = torch.where((err_ti.abs() > dz_ti) & same_sign, err_ti, torch.zeros_like(err_ti))
                    lr_ti = 0.08 if (use_thermo_v2 and abs(raw_lr_ti - 0.04) < 1e-9) else raw_lr_ti
                    theta_lim = 32.0
                else:
                    eff_err_ti = torch.where(err_ti.abs() > dz_ti, err_ti, torch.zeros_like(err_ti))
                    lr_ti = raw_lr_ti
                    theta_lim = 8.0
                if p_tgt < 0.25:
                    # Compensate sparse-target ratchet asymmetry (at p_tgt=0.125, under-active max error
                    # halves vs 80M v2's p_tgt=0.25 while over-active error widens to 7:1). Preserves
                    # 100% bit-exact zero regression for 80M v2 (p_tgt == 0.25).
                    under_scale = min(4.0, 0.25 / max(p_tgt, 0.05))
                    eff_err_ti = torch.where(
                        eff_err_ti < 0.0,
                        eff_err_ti * under_scale,
                        eff_err_ti.clamp(max=0.75),
                    )
                rev_mult = float(getattr(cfg, "ti_starve_revive_mult", 1.0))
                if rev_mult > 1.0:
                    starve_thresh = 0.25 * p_tgt
                    starve_depth = ((starve_thresh - self.homeo_rate_ema) / max(starve_thresh, 1e-6)).clamp(0.0, 1.0)
                    starve_gate = (cnts < starve_thresh).to(eff_err_ti.dtype)
                    revive_boost = 1.0 + (rev_mult - 1.0) * starve_depth * starve_gate
                    eff_err_ti = torch.where(eff_err_ti < 0.0, eff_err_ti * revive_boost, eff_err_ti)
                self.homeo_theta.add_(eff_err_ti, alpha=lr_ti).clamp_(-theta_lim, theta_lim)
                # Fix B: Lightweight gradient-free per-district revival on `homeo_bias` ONLY for dormant
                # districts below the silent floor (`floor_r < p_tgt - dz_ti`), gently leaking back to 0 once alive.
                if hasattr(self, "homeo_bias"):
                    floor_r = min(float(getattr(cfg, "homeo_min_rate", 0.08)), max(0.01, 0.5 * p_tgt))
                    under_ti = F.relu(floor_r - self.homeo_rate_ema) * (cnts < floor_r).to(dtype=cnts.dtype)
                    alive_mask = under_ti == 0.0
                    revive_lr = 0.5 * float(getattr(cfg, "homeo_lr", 0.20))
                    if floor_r < 0.08:
                        revive_lr = revive_lr * min(4.0, 0.08 / max(floor_r, 0.01))
                    b_clamp = float(getattr(cfg, "homeo_bias_clamp", 4.5))
                    leak = torch.where(alive_mask, torch.full_like(self.homeo_bias, 0.999), torch.ones_like(self.homeo_bias))
                    self.homeo_bias.mul_(leak).add_(revive_lr * under_ti).clamp_(0.0, b_clamp)
            else:
                if not bool(getattr(cfg, "use_damped_homeostasis", False)):
                    self.homeo_score_mean_ema.mul_(1.0 - alpha_ema).add_(batch_m, alpha=alpha_ema)
                self.homeo_rate_ema.mul_(1.0 - alpha_ema).add_(cnts, alpha=alpha_ema)
                min_r = float(cfg.homeo_min_rate)
                max_r = float(cfg.homeo_max_rate)
                if bool(getattr(cfg, "use_damped_homeostasis", False)):
                    # R128D v3 (B)+(C): Complete L0 upper-ceiling exemption (`over[:n_l0_dists] = 0.0` for primary
                    # sensory entry columns 0..W-1, [0.08, 0.55] on association districts) + instantaneous anti-overshoot
                    # gate + ±4.5 clamp (4/16 worst-case gap 6.0 > 5.0 = 2*2.5, zero absorbing trap)!
                    D_tot = int(cfg.n_districts)
                    P_d = max(1, int(cfg.num_columns) // D_tot)
                    n_l0_dists = max(1, (int(cfg.nodes_per_layer) + P_d - 1) // P_d)
                    under = F.relu(min_r - self.homeo_rate_ema) * (cnts < min_r).to(dtype=cnts.dtype)
                    over = F.relu(self.homeo_rate_ema - max_r) * (cnts > max_r).to(dtype=cnts.dtype)
                    over[:n_l0_dists] = 0.0
                    in_band = (under == 0.0) & (over == 0.0)
                    in_leak = float(getattr(cfg, "homeo_leak", 0.9995))
                    b_clamp = float(getattr(cfg, "homeo_bias_clamp", 4.5))
                    leak = torch.where(in_band, torch.full_like(self.homeo_bias, in_leak), torch.ones_like(self.homeo_bias))
                    self.homeo_bias.mul_(leak).add_(float(cfg.homeo_lr) * (under - over)).clamp_(-b_clamp, b_clamp)
                    self.homeo_bias.sub_(self.homeo_bias.mean())
                else:
                    under = F.relu(min_r - self.homeo_rate_ema)
                    over = F.relu(self.homeo_rate_ema - max_r)
                    in_band = (under == 0.0) & (over == 0.0)
                    leak = torch.where(in_band, torch.full_like(self.homeo_bias, 0.9995), torch.ones_like(self.homeo_bias))
                    self.homeo_bias.mul_(leak).add_(float(cfg.homeo_lr) * (under - over)).clamp_(-4.0, 4.0)
                    self.homeo_bias.sub_(self.homeo_bias.mean())

        self._homeo_acc_score_sum.zero_()
        self._homeo_acc_cnt_sum.zero_()
        self._homeo_acc_tok_count.zero_()

        # Commit staged predictive-residual global recruitment EMA stats (`ti_err_ema_mean` / `ti_err_ema_var`) ONCE per step!
        if use_ti_err:
            if (
                math.isfinite(ti_err_cnt)
                and ti_err_cnt > 0.0
                and math.isfinite(ti_err_sum)
                and math.isfinite(ti_err_sq_sum)
            ):
                b_mean = ti_err_sum / ti_err_cnt
                raw_var = (ti_err_sq_sum / ti_err_cnt) - b_mean * b_mean
                if math.isfinite(b_mean) and math.isfinite(raw_var):
                    b_var = max(1e-4, raw_var)
                    if not bool(self._ti_err_ema_inited.item()):
                        self.ti_err_ema_mean.fill_(b_mean)
                        self.ti_err_ema_var.fill_(b_var)
                        self._ti_err_ema_inited.fill_(True)
                    else:
                        self.ti_err_ema_mean.mul_(0.98).add_(b_mean, alpha=0.02)
                        self.ti_err_ema_var.mul_(0.98).add_(b_var, alpha=0.02).clamp_(min=1e-4)
            self._ti_err_acc_sum.zero_()
            self._ti_err_acc_sq_sum.zero_()
            self._ti_err_acc_cnt.zero_()

        # R164-A1: Commit staged inter-tick epistemic flux EMA stats (`ti_flux_ema_mean` / `ti_flux_ema_var`) ONCE per step!
        if use_ti_flux:
            if (
                math.isfinite(ti_flux_cnt)
                and ti_flux_cnt > 0.0
                and math.isfinite(ti_flux_sum)
                and math.isfinite(ti_flux_sq_sum)
            ):
                fb_mean = ti_flux_sum / ti_flux_cnt
                fb_raw_var = (ti_flux_sq_sum / ti_flux_cnt) - fb_mean * fb_mean
                if math.isfinite(fb_mean) and math.isfinite(fb_raw_var):
                    fb_var = max(1e-4, fb_raw_var)
                    if not bool(self._ti_flux_ema_inited.item()):
                        self.ti_flux_ema_mean.fill_(fb_mean)
                        self.ti_flux_ema_var.fill_(fb_var)
                        self._ti_flux_ema_inited.fill_(True)
                    else:
                        self.ti_flux_ema_mean.mul_(0.98).add_(fb_mean, alpha=0.02)
                        self.ti_flux_ema_var.mul_(0.98).add_(fb_var, alpha=0.02).clamp_(min=1e-4)
            self._ti_flux_acc_sum.zero_()
            self._ti_flux_acc_sq_sum.zero_()
            self._ti_flux_acc_cnt.zero_()

        # R128N + R140: Commit staged epistemic skimming homeostasis (`homeo_err_rms_ema` + `homeo_halt_theta`) ONCE per step!
        if use_skim:
            if math.isfinite(sk_err_cnt) and sk_err_cnt > 0.0 and math.isfinite(sk_err_sq):
                batch_err_rms = math.sqrt(max(1e-8, sk_err_sq / sk_err_cnt))
                if math.isfinite(batch_err_rms):
                    self.homeo_err_rms_ema.mul_(0.98).add_(batch_err_rms, alpha=0.02).clamp_(1e-3, 100.0)
            if math.isfinite(sk_tok) and sk_tok > 0.0 and math.isfinite(sk_early):
                cfg_s = self.cfg
                alpha_s = max(1e-4, 1.0 - float(cfg_s.homeo_ema_decay))
                batch_skim = sk_early / sk_tok
                if math.isfinite(batch_skim):
                    self.homeo_skim_rate_ema.mul_(1.0 - alpha_s).add_(batch_skim, alpha=alpha_s)
                    min_sr = float(getattr(cfg_s, "skim_homeo_min_rate", 0.15))
                    max_sr = float(getattr(cfg_s, "skim_homeo_max_rate", 0.35))
                    lr_sr = float(getattr(cfg_s, "skim_homeo_lr", 0.04))
                    ema_sr = float(self.homeo_skim_rate_ema.item())
                    th_min_s = float(getattr(cfg_s, "skim_theta_min", -0.05))
                    if ema_sr < min_sr and batch_skim < min_sr:
                        # Too few familiar words skimming -> gently lower threshold down toward th_min_s floor
                        self.homeo_halt_theta.sub_(lr_sr * (min_sr - ema_sr)).clamp_(th_min_s, 0.85)
                    elif ema_sr > max_sr and batch_skim > max_sr:
                        # Too many tokens halting early -> gently raise threshold up toward 0.85 ceiling
                        self.homeo_halt_theta.add_(lr_sr * (ema_sr - max_sr)).clamp_(th_min_s, 0.85)

            self._skim_acc_early_sum.zero_()
            self._skim_acc_tok_cnt.zero_()
            self._skim_acc_err_sq_sum.zero_()
            self._skim_acc_err_cnt.zero_()

        if bool(getattr(self, "use_cortical_wave_cadence", False)):
            from weave.cortical_wave_cadence import step_wave_homeostasis_
            step_wave_homeostasis_(self, sync_ddp=sync_ddp)

    @torch.no_grad()
    def compute_epistemic_homeo_qt(
        self,
        lse_cap: torch.Tensor,
        best1_cap: torch.Tensor,
        best2_cap: torch.Tensor,
        v_grown_top1: torch.Tensor,
        err_energy: torch.Tensor,
        flux_t: torch.Tensor | float,
        tick: int,
    ) -> torch.Tensor:
        """R128N Charter-Pure (`0.0` aux loss, `O(1)` pointwise) Epistemic Halting Gate:
        Uses frozen pre-step `homeo_err_rms_ema` & `homeo_halt_theta` buffers (ZERO batch reductions!)
        so `forward_step(B=1, L=1)`, `forward_reference`, and `R117` Turbo agree to `< 1e-6`!"""
        p1 = torch.exp((best1_cap.float() - lse_cap.float()).clamp(max=0.0))
        p2 = torch.exp((best2_cap.float() - lse_cap.float()).clamp(max=0.0))
        gap_prob = p1 - p2
        evoked_gate = torch.sigmoid(2.0 * v_grown_top1.float())
        err_denom = self.homeo_err_rms_ema.float().clamp(min=1e-4)
        err_norm = err_energy.float() / err_denom
        if tick >= 1 and torch.is_tensor(flux_t):
            flux_pen = 0.15 * flux_t.float()
        elif tick >= 1:
            flux_pen = 0.15 * float(flux_t)
        else:
            flux_pen = 0.0
        s_epistemic = gap_prob * evoked_gate - 0.10 * err_norm - flux_pen
        th_min_s = float(getattr(self.cfg, "skim_theta_min", -0.05))
        theta_h = self.homeo_halt_theta.float().clamp(th_min_s, 0.85)
        beta_p = float(getattr(self.cfg, "skim_beta_phys", 8.0))
        return torch.sigmoid(6.0 * beta_p * (s_epistemic - theta_h))

    def stage_epistemic_skim_stats_(
        self,
        exp_t_1d: torch.Tensor,
        err_e_tick0: Optional[torch.Tensor],
        loss_mask: Optional[torch.Tensor] = None,
    ) -> None:
        if not (self.training and torch.is_grad_enabled() and bool(getattr(self.cfg, "use_epistemic_homeo_skimming", False))):
            return
        with torch.no_grad():
            if loss_mask is not None:
                w = (loss_mask.reshape(-1) > 0.0).float()
            else:
                w = torch.ones_like(exp_t_1d, dtype=torch.float32)
            valid_cnt = w.sum()
            cutoff = float(getattr(self.cfg, "skim_early_tick_cutoff", 2.25))
            early = ((exp_t_1d.detach().float() < cutoff).float() * w).sum()
            self._skim_acc_early_sum.add_(early)
            self._skim_acc_tok_cnt.add_(valid_cnt)
            if err_e_tick0 is not None:
                self._skim_acc_err_sq_sum.add_((err_e_tick0.detach().float().pow(2) * w).sum())
                self._skim_acc_err_cnt.add_(valid_cnt)

    @torch.no_grad()
    def sync_homeostatic_buffers_ddp_(self) -> None:
        """Commits any staged homeostatic update (with DDP all-reduce) and ensures all ranks hold identical buffers."""
        if not self.use_homeostatic_districts:
            return
        self.step_homeostatic_districts_(sync_ddp=True)
        if (not dist.is_available()) or (not dist.is_initialized()):
            return
        ws = dist.get_world_size()
        if ws <= 1:
            return
        use_ti = bool(getattr(self.cfg, "use_threshold_ignition", False))
        packed = torch.stack([self.homeo_score_mean_ema, self.homeo_rate_ema, self.homeo_bias], dim=0)
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        packed.mul_(1.0 / float(ws))
        self.homeo_score_mean_ema.copy_(packed[0])
        self.homeo_rate_ema.copy_(packed[1])
        if use_ti:
            # Arm E: `homeo_bias` is an absolute non-negative revival offset on `-homeo_theta`,
            # NOT a relative Top-K offset; preserve its non-zero mean across DDP sync.
            self.homeo_bias.copy_(packed[2])
            if hasattr(self, "homeo_theta"):
                dist.all_reduce(self.homeo_theta, op=dist.ReduceOp.SUM)
                self.homeo_theta.mul_(1.0 / float(ws))
            if bool(getattr(self, "_active_ti_err_stats", False)):
                ei_b = torch.stack([self.ti_err_ema_mean, self.ti_err_ema_var], dim=0)
                dist.all_reduce(ei_b, op=dist.ReduceOp.SUM)
                ei_b.mul_(1.0 / float(ws))
                self.ti_err_ema_mean.copy_(ei_b[0])
                self.ti_err_ema_var.copy_(ei_b[1].clamp(min=1e-4))
            if bool(getattr(self, "_active_ti_flux_reflex", False)):
                fl_b = torch.stack([self.ti_flux_ema_mean, self.ti_flux_ema_var], dim=0)
                dist.all_reduce(fl_b, op=dist.ReduceOp.SUM)
                fl_b.mul_(1.0 / float(ws))
                self.ti_flux_ema_mean.copy_(fl_b[0])
                self.ti_flux_ema_var.copy_(fl_b[1].clamp(min=1e-4))
        else:
            self.homeo_bias.copy_(packed[2] - packed[2].mean())
        if bool(getattr(self.cfg, "use_epistemic_homeo_skimming", False)):
            sk_b = torch.stack([self.homeo_halt_theta, self.homeo_skim_rate_ema, self.homeo_err_rms_ema], dim=0)
            dist.all_reduce(sk_b, op=dist.ReduceOp.SUM)
            sk_b.mul_(1.0 / float(ws))
            th_min_s = float(getattr(self.cfg, "skim_theta_min", -0.05))
            self.homeo_halt_theta.copy_(sk_b[0].clamp(th_min_s, 0.85))
            self.homeo_skim_rate_ema.copy_(sk_b[1])
            self.homeo_err_rms_ema.copy_(sk_b[2].clamp(1e-3, 100.0))
        if bool(getattr(self, "use_cortical_wave_cadence", False)):
            from weave.cortical_wave_cadence import sync_wave_buffers_ddp_
            sync_wave_buffers_ddp_(self)
        if bool(getattr(self, "use_hierarchical_slow_clock", False)):
            from weave.hierarchical_slow_clock import resolve_slow_clock_geometry, sync_slow_clock_buffers_ddp_
            if not use_ti:
                df, _, _, _, _, _ = resolve_slow_clock_geometry(self.cfg)
                self.homeo_bias[:df].sub_(self.homeo_bias[:df].mean())
                self.homeo_bias[df:].sub_(self.homeo_bias[df:].mean())
            sync_slow_clock_buffers_ddp_(self)

    def compute_topdown_aux_loss(self) -> torch.Tensor:
        """Self-supervised local predictive coding objective (`F.mse_loss(topdown_ctx_pred(dist_feat.detach()), x_s.detach())`)."""
        if (not self.use_predictive_residual_backflow) or (self._last_rb_dist_feat is None) or (self._last_rb_x_s is None):
            return torch.zeros((), device=self.tok_emb.weight.device, dtype=torch.float32)
        pred = self.topdown_ctx_pred(self._last_rb_dist_feat.detach()).float()
        target = self._last_rb_x_s.detach().float()
        if self._last_rb_valid_mask is not None and self._last_rb_valid_mask.numel() == pred.size(0):
            mk = self._last_rb_valid_mask.detach().float()
            sq = (pred - target).square().mean(dim=-1)
            return (sq * mk).sum() / mk.sum().clamp(min=1.0)
        return F.mse_loss(pred, target)

    @torch.no_grad()
    def grow_live_memory(
        self,
        add_endo_heads: int = 0,
        add_hub_slots: int = 0,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Online Allometric Neurogenesis for `O(1)` Living Working Memory (`B_t` heads & `Spatial Hub` slots)."""
        assert add_endo_heads >= 0 and add_hub_slots >= 0, "Live memory growth counts must be non-negative!"
        old_kb = self.decode_state_kb()
        old_n_endo = int(self.n_endo_heads)
        old_m_hub = int(self.cfg.m_hub)
        if add_hub_slots > 0:
            assert add_hub_slots % old_m_hub == 0, (
                f"add_hub_slots ({add_hub_slots}) must be an exact integer multiple of current m_hub ({old_m_hub}) "
                f"(e.g. 16->32 or 32->64) to preserve uniform softmax readout weights and power-of-2 Triton alignment!"
            )
        old_params = sum(p.numel() for p in self.parameters())
        if add_endo_heads == 0 and add_hub_slots == 0:
            return {
                "old_kb": old_kb, "new_kb": old_kb,
                "old_n_endo": old_n_endo, "new_n_endo": old_n_endo,
                "old_m_hub": old_m_hub, "new_m_hub": old_m_hub,
                "old_params": old_params, "new_params": old_params,
            }

        dev = self.tok_emb.weight.device
        dt = self.tok_emb.weight.dtype
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(self.cfg.seed + 7777 if seed is None else seed))

        def _randn(shape: Tuple[int, ...], std: float = 0.02) -> torch.Tensor:
            return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(device=dev, dtype=dt)

        def _expand_linear_out(lin: nn.Linear, add_out: int, init_std: float = 0.0, bias_vals: Optional[torch.Tensor] = None) -> nn.Linear:
            in_f, old_out = lin.in_features, lin.out_features
            has_b = lin.bias is not None
            new_lin = nn.Linear(in_f, old_out + add_out, bias=has_b, device=dev, dtype=lin.weight.dtype)
            new_lin.weight[:old_out].copy_(lin.weight)
            if init_std > 0.0:
                new_lin.weight[old_out:].copy_(_randn((add_out, in_f), std=init_std).to(dtype=lin.weight.dtype))
            else:
                new_lin.weight[old_out:].zero_()
            if has_b:
                new_lin.bias[:old_out].copy_(lin.bias)
                if bias_vals is not None:
                    new_lin.bias[old_out:].copy_(bias_vals.to(device=dev, dtype=lin.bias.dtype))
                else:
                    new_lin.bias[old_out:].zero_()
            return new_lin

        def _expand_linear_in_insert(
            mod: nn.Module, prefix_end: int, add_in: int, scale_start: int = 0, scale_end: int = 0, scale_factor: float = 1.0
        ) -> nn.Module:
            if isinstance(mod, nn.Sequential):
                layers = list(mod)
                layers[0] = _expand_linear_in_insert(
                    layers[0], prefix_end=prefix_end, add_in=add_in,
                    scale_start=scale_start, scale_end=scale_end, scale_factor=scale_factor,
                )
                return nn.Sequential(*layers)
            assert isinstance(mod, nn.Linear), f"Expected nn.Linear or nn.Sequential, got {type(mod)}"
            old_in, out_f = mod.in_features, mod.out_features
            has_b = mod.bias is not None
            new_lin = nn.Linear(old_in + add_in, out_f, bias=has_b, device=dev, dtype=mod.weight.dtype)
            new_lin.weight.zero_()
            new_lin.weight[:, :prefix_end].copy_(mod.weight[:, :prefix_end])
            if scale_factor != 1.0 and scale_end > scale_start:
                new_lin.weight[:, scale_start:scale_end].mul_(scale_factor)
            tail = old_in - prefix_end
            if tail > 0:
                new_lin.weight[:, prefix_end + add_in :].copy_(mod.weight[:, prefix_end:])
            if has_b:
                new_lin.bias.copy_(mod.bias)
            return new_lin

        if add_endo_heads > 0:
            K_old = int(self.n_endo_heads)
            K_new = K_old + int(add_endo_heads)
            D_sub = int(self.d_sub)
            D_old = K_old * D_sub
            D_add = int(add_endo_heads) * D_sub
            D_new = K_new * D_sub
            d_emb = int(self.cfg.d_embed)
            norm_scale = math.sqrt(float(K_new) / float(K_old))

            self.n_endo_heads = K_new
            self.cfg.n_endo_heads = K_new
            self.cfg.d_sym = D_new

            old_ax = self.cort_axon_coord
            new_ax = torch.zeros((old_ax.size(0), D_new), device=dev, dtype=old_ax.dtype)
            new_ax[:, :D_old].copy_(old_ax)
            self.cort_axon_coord = nn.Parameter(new_ax)

            embryo_std = 2.0e-8 / (0.20 * math.sqrt(float(max(1, D_sub * d_emb))))
            self.sym_refine = _expand_linear_out(self.sym_refine, D_add, init_std=embryo_std)
            self.endo_g_key = _expand_linear_out(
                self.endo_g_key, add_endo_heads, init_std=0.02,
                bias_vals=torch.linspace(-0.4, -1.2, steps=add_endo_heads),
            )
            self.endo_beta = _expand_linear_out(
                self.endo_beta, add_endo_heads, init_std=0.02,
                bias_vals=torch.linspace(-0.2, -0.8, steps=add_endo_heads),
            )
            if self.revive_unitary_bt:
                ln2_wm = math.log(2.0)
                wm_edges = torch.linspace(math.log(600.0), math.log(2.5), steps=add_endo_heads + 1, dtype=torch.float32, device=dev)
                dec_wm_list: List[float] = []
                ge_new_list = []
                for h_i in range(add_endo_heads):
                    log_hi = float(wm_edges[h_i].item())
                    log_lo = float(wm_edges[h_i + 1].item())
                    hl_vec = torch.exp(torch.linspace(log_lo, log_hi, steps=D_sub, dtype=torch.float32, device=dev))
                    dec_h = min(0.0150, max(0.0006, 0.40 * (1.0 - math.exp(-ln2_wm / float(math.exp(log_hi))))))
                    dec_wm_list.append(dec_h)
                    ge_h = (torch.exp(-ln2_wm / hl_vec) / (1.0 - dec_h)).clamp(0.18, 0.9995)
                    ge_new_list.append(torch.log(ge_h / (1.0 - ge_h)).to(device=dev, dtype=self.endo_gamma_e_logits.dtype))
                p_dec_wm = (torch.tensor(dec_wm_list, dtype=torch.float32, device=dev) / 0.03).clamp(1e-4, 1.0 - 1e-4)
                add_dec_logits = torch.log(p_dec_wm / (1.0 - p_dec_wm)).to(dtype=self.endo_decay_k_logits.dtype)
                new_dec = torch.cat([self.endo_decay_k_logits.detach(), add_dec_logits], dim=0)
                self.endo_decay_k_logits = nn.Parameter(new_dec)
                self.endo_gamma_e_logits = nn.Parameter(torch.cat([self.endo_gamma_e_logits.detach()] + ge_new_list, dim=0))
            else:
                new_dec = torch.cat(
                    [self.endo_decay_k_logits.detach(), torch.linspace(-2.2, -3.8, steps=add_endo_heads, device=dev, dtype=self.endo_decay_k_logits.dtype)],
                    dim=0,
                )
                self.endo_decay_k_logits = nn.Parameter(new_dec)

                ge_new_list = []
                for h_i in range(add_endo_heads):
                    lo = 0.72 + 0.16 * (float(h_i) / float(max(1, add_endo_heads)))
                    hi = min(0.994, lo + 0.18)
                    g_h = torch.linspace(lo, hi, steps=D_sub)
                    ge_new_list.append(torch.log(g_h / (1.0 - g_h)).to(device=dev, dtype=self.endo_gamma_e_logits.dtype))
                self.endo_gamma_e_logits = nn.Parameter(torch.cat([self.endo_gamma_e_logits.detach()] + ge_new_list, dim=0))

            d_int = int(self.cfg.d_int)
            ctrl_p_start = int(self.cfg.d_node) + d_emb + d_int
            self.hub_write_v = _expand_linear_in_insert(
                self.hub_write_v, prefix_end=d_emb + D_old, add_in=D_add,
                scale_start=d_emb, scale_end=d_emb + D_old, scale_factor=norm_scale,
            )
            self.anchor_direct_q = _expand_linear_out(self.anchor_direct_q, D_add, init_std=0.0)
            if getattr(self, "endo_v_proj", None) is not None:
                self.endo_v_proj = _expand_linear_out(self.endo_v_proj, D_add, init_std=0.0)
            if getattr(self, "endo_k_proj", None) is not None:
                self.endo_k_proj = _expand_linear_out(self.endo_k_proj, D_add, init_std=0.0)
                if getattr(self, "endo_k_alpha", None) is not None:
                    add_ka = torch.zeros((add_endo_heads,), device=dev, dtype=self.endo_k_alpha.dtype)
                    self.endo_k_alpha = nn.Parameter(torch.cat([self.endo_k_alpha.detach(), add_ka], dim=0))
                if getattr(self, "endo_k_gate", None) is not None:
                    self.endo_k_gate = _expand_linear_out(
                        self.endo_k_gate, add_endo_heads, init_std=0.0,
                        bias_vals=torch.full((add_endo_heads,), -2.0),
                    )
            if getattr(self, "anchor_mix_ph", None) is not None:
                self.anchor_mix_ph = _expand_linear_out(
                    self.anchor_mix_ph, add_endo_heads * 3, init_std=0.0,
                    bias_vals=torch.zeros((add_endo_heads * 3,)),
                )
            if bool(getattr(self, "use_long_recall_slow_memory", False)) and getattr(self, "_bt_surp_floor", None) is not None:
                self._bt_surp_floor = self._build_bt_surp_floor(dev)
            if bool(getattr(self, "use_surprise_gated_write", False)) and getattr(self, "bt_surp_pred", None) is not None:
                self.bt_surp_pred = _expand_linear_out(self.bt_surp_pred, D_add, init_std=0.0)
                if getattr(self, "bt_surp_alpha", None) is not None:
                    add_a = torch.zeros((add_endo_heads,), device=dev, dtype=self.bt_surp_alpha.dtype)
                    self.bt_surp_alpha = nn.Parameter(torch.cat([self.bt_surp_alpha.detach(), add_a], dim=0))
                if getattr(self, "bt_surp_beta", None) is not None:
                    add_b = torch.full((add_endo_heads,), 8.0, device=dev, dtype=self.bt_surp_beta.dtype)
                    self.bt_surp_beta = nn.Parameter(torch.cat([self.bt_surp_beta.detach(), add_b], dim=0))
            if getattr(self, "hop_advance_gate", None) is not None:
                self.hop_advance_gate = _expand_linear_in_insert(
                    self.hop_advance_gate, prefix_end=ctrl_p_start + D_old, add_in=D_add,
                )
            if getattr(self, "hop_adv_ph", None) is not None:
                self.hop_adv_ph = _expand_linear_in_insert(
                    self.hop_adv_ph, prefix_end=ctrl_p_start + D_old, add_in=D_add,
                )
                self.hop_adv_ph = _expand_linear_out(
                    self.hop_adv_ph, add_endo_heads, init_std=0.0,
                    bias_vals=torch.full((add_endo_heads,), 1.4),
                )
            if getattr(self, "hop_read_gate_ph", None) is not None:
                self.hop_read_gate_ph = _expand_linear_in_insert(
                    self.hop_read_gate_ph, prefix_end=ctrl_p_start + D_old, add_in=D_add,
                )
                self.hop_read_gate_ph = _expand_linear_out(
                    self.hop_read_gate_ph, add_endo_heads, init_std=0.0,
                    bias_vals=torch.zeros((add_endo_heads,)),
                )
            self.ptr_residual = _expand_linear_in_insert(
                self.ptr_residual, prefix_end=ctrl_p_start + D_old, add_in=D_add,
            )
            self.ptr_residual = _expand_linear_out(self.ptr_residual, D_add, init_std=0.0)
            self.charge_step = _expand_linear_in_insert(
                self.charge_step, prefix_end=ctrl_p_start + D_old, add_in=D_add,
            )
            self.district_router = _expand_linear_in_insert(
                self.district_router, prefix_end=ctrl_p_start + D_old, add_in=D_add,
            )
            self.ptr_to_l0 = _expand_linear_in_insert(
                self.ptr_to_l0, prefix_end=D_old, add_in=D_add,
            )

        if add_hub_slots > 0:
            M_old = int(self.cfg.m_hub)
            M_new = M_old + int(add_hub_slots)
            mult = M_new // M_old
            old_sk = F.normalize(self.hub_slot_keys.detach().float(), dim=-1)
            eps_raw = (torch.randn((mult, M_old, old_sk.size(-1)), generator=gen, dtype=torch.float32) * 1e-3).to(device=dev)
            eps_zero_sum = eps_raw - eps_raw.mean(dim=0, keepdim=True)
            daughters = F.normalize(old_sk.unsqueeze(0) + eps_zero_sum, dim=-1)
            grown_sk = daughters.reshape(M_new, old_sk.size(-1)).to(dtype=self.hub_slot_keys.dtype)
            self.hub_slot_keys = nn.Parameter(grown_sk)
            self.cfg.m_hub = M_new

        return {
            "old_kb": old_kb,
            "new_kb": self.decode_state_kb(),
            "old_n_endo": old_n_endo,
            "new_n_endo": int(self.n_endo_heads),
            "old_m_hub": old_m_hub,
            "new_m_hub": int(self.cfg.m_hub),
            "old_params": old_params,
            "new_params": sum(p.numel() for p in self.parameters()),
        }

    @torch.no_grad()
    def grow_territories_hebbian_(
        self,
        min_obs: float = 3.0,
        migrate_frac: float = 0.20,
        adamw_opt: Optional[torch.optim.Optimizer] = None,
        use_myelination_lock: Optional[bool] = None,
        myelin_slot_limit: Optional[int] = None,
        rank_by_specificity: bool = False,
        myelination_lock: bool = True,
        slots_per_concept: Optional[int] = None,
    ) -> Dict[str, float]:
        """Postnatal Competitive White-Normalized Co-Active Neuron Territory Claiming (`AGENTS.md §1.1.3`):
          1. Cross-concept Z-score whitening across districts (`aff_z`) eliminates high-energy hub monopoly (`R118B` Law);
          2. Real co-active cortical column (`postnatal_col_affinity`) + co-active neuron channel (`postnatal_chan_affinity`)
             claiming with neuron-level occupancy repulsion replaces static Knuth hashing (`0` duplicate slots per concept);
          3. Signed synaptic polarity initialization (`grown_syn_w`) + automatic AdamW `exp_avg / exp_avg_sq` slot reset;
          4. Scale-invariant Myelination Lock (`myelination_lock=True`, default `myelin_slot_limit=max(2, k_grown // 3)`
             protecting `>= 2/3` cross-district chassis) + District-Scaled Top-K targets (`max(2, n_districts // 8)`)."""
        eff_myel_lock = bool(myelination_lock) if use_myelination_lock is None else bool(use_myelination_lock)
        eff_myelin_limit = (
            max(2, int(self.k_grown) // 3)
            if (myelin_slot_limit is None or int(myelin_slot_limit) <= 0)
            else int(myelin_slot_limit)
        )
        if eff_myel_lock and eff_myelin_limit > 0:
            self.concept_myelinated |= (self.concept_migrated_slots_total >= eff_myelin_limit)
        obs_mask = self.postnatal_tok_counts >= min_obs
        n_eligible = int(obs_mask.sum().item())
        if n_eligible == 0:
            return {
                "eligible_concepts": 0,
                "eligible_unmyelinated": 0,
                "migrated_slots": 0,
                "myelinated_concepts_total": int(self.concept_myelinated.sum().item()),
                "newly_myelinated_by_limit": 0,
                "changed_vs_birth_pct": 0.0,
            }

        P, W, d = self.cfg.num_columns, self.cfg.nodes_per_layer, self.cfg.d_node
        D = self.cfg.n_districts
        P_d = P // D
        l0_districts = max(1, W // P_d)

        el_v = obs_mask.nonzero(as_tuple=False).squeeze(-1)
        counts_el = self.postnatal_tok_counts[el_v].unsqueeze(1).clamp(min=1.0)

        # 1. Cross-concept Z-score whitened district specificity (prevents high-baseline hub districts from monopolizing!)
        aff_per_tok = self.postnatal_district_affinity[el_v].float() / counts_el
        if n_eligible >= 4:
            mu_d = aff_per_tok.mean(dim=0, keepdim=True)
            sd_d = aff_per_tok.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-5)
            aff_z = (aff_per_tok - mu_d) / sd_d
        else:
            aff_z = aff_per_tok - aff_per_tok.mean(dim=-1, keepdim=True)
        aff_z[:, :l0_districts] = -1.0e9

        cur_d = (self.grown_ter_ids // (P_d * d)).clamp(0, D - 1)
        dist_load = torch.bincount(cur_d.reshape(-1), minlength=D).float()
        aff_bal = aff_z - 0.10 * (dist_load / dist_load.mean().clamp(min=1.0)).unsqueeze(0)
        n_target_d = min(max(1, D - l0_districts), max(2, D // 8))
        top_k_d = aff_bal.topk(n_target_d, dim=-1).indices  # [N_el, n_target_d]

        cur_d_el = cur_d[el_v]
        misaligned = (cur_d_el.unsqueeze(-1) != top_k_d.unsqueeze(1)).all(dim=-1)
        if eff_myel_lock:
            unmyelinated_el = ~self.concept_myelinated[el_v]
            n_eligible_unmyel = int(unmyelinated_el.sum().item())
            has_mis = misaligned.any(dim=-1) & unmyelinated_el
        else:
            n_eligible_unmyel = n_eligible
            has_mis = misaligned.any(dim=-1)
        if not bool(has_mis.any().item()):
            return {
                "eligible_concepts": n_eligible,
                "eligible_unmyelinated": n_eligible_unmyel,
                "migrated_slots": 0,
                "myelinated_concepts_total": int(self.concept_myelinated.sum().item()),
                "newly_myelinated_by_limit": 0,
                "changed_vs_birth_pct": round(float((self.grown_ter_ids != self.birth_ter_ids_snapshot).float().mean().item() * 100.0), 2),
            }

        cand_idx = has_mis.nonzero(as_tuple=False).squeeze(-1)
        if rank_by_specificity:
            # Rank unmyelinated candidates by territory specificity confidence: `aff_z_top1 - aff_z_median` over non-L0!
            aff_non_l0 = aff_z[:, l0_districts:]
            spec_conf = aff_non_l0.max(dim=-1).values - aff_non_l0.median(dim=-1).values
            rank_score = spec_conf[cand_idx]
            n_pool = n_eligible_unmyel if eff_myel_lock else n_eligible
        else:
            rank_score = self.postnatal_tok_counts[el_v[cand_idx]]
            n_pool = n_eligible
        n_mig = min(int(cand_idx.numel()), max(1, int(n_pool * migrate_frac)))
        top_cand = cand_idx[torch.argsort(rank_score, descending=True)[:n_mig]]

        v_mig = el_v[top_cand]
        mis_sub = misaligned[top_cand]
        abs_w = self.grown_syn_w[v_mig].abs()
        masked_w = torch.where(mis_sub, abs_w, torch.full_like(abs_w, 1e9))
        top_k_d_cand = top_k_d[top_cand]
        eff_slots_per_v = (
            max(1, int(slots_per_concept))
            if (slots_per_concept is not None and int(slots_per_concept) > 0)
            else max(1, min(4, int(self.k_grown) // 16))
        )

        # 2. Whitened column & neuron channel co-activation claiming (zero static multiplicative hash!)
        col_all = self.postnatal_col_affinity[el_v].float() / counts_el  # [N_el, P]
        if n_eligible >= 4 and float(col_all[:, W:].abs().max().item()) > 1e-8:
            c_mu = col_all.mean(dim=0, keepdim=True)
            c_sd = col_all.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-5)
            col_z_all = (col_all - c_mu) / c_sd
        else:
            col_z_all = col_all
        col_z_all[:, :W] = -1.0e9
        col_z_mig = col_z_all[top_cand]  # [n_mig, P]

        chan_signed_all = self.postnatal_chan_affinity[el_v].float() / counts_el  # [N_el, d]
        chan_abs_all = chan_signed_all.abs()
        if n_eligible >= 4 and float(chan_abs_all.max().item()) > 1e-8:
            ch_mu = chan_abs_all.mean(dim=0, keepdim=True)
            ch_sd = chan_abs_all.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-5)
            chan_z_all = (chan_abs_all - ch_mu) / ch_sd
        else:
            chan_z_all = chan_abs_all
        chan_z_mig = chan_z_all[top_cand]              # [n_mig, d]
        chan_sign_mig = chan_signed_all[top_cand]      # [n_mig, d]

        neuron_occ = torch.bincount(self.grown_ter_ids.reshape(-1), minlength=P * d).float().view(P, d)
        col_occ = neuron_occ.sum(dim=-1)               # [P]
        mean_col_occ = col_occ[W:].mean().clamp(min=1.0)
        mean_neu_occ = neuron_occ[W:].mean().clamp(min=1.0)

        v_flat: List[int] = []
        s_flat: List[int] = []
        i_flat: List[int] = []
        pol_flat: List[float] = []

        col_chan_prof = self.postnatal_col_chan_profile.float()  # [P, d]
        has_col_chan = float(col_chan_prof[W:].abs().max().item()) > 1e-8

        for i in range(n_mig):
            vi = int(v_mig[i].item())
            n_mis_i = int(mis_sub[i].sum().item())
            base_cnt_i = int(self.concept_migrated_slots_total[vi].item())
            rem_myel_i = (
                max(0, eff_myelin_limit - base_cnt_i)
                if (eff_myel_lock and eff_myelin_limit > 0)
                else eff_slots_per_v
            )
            q_i = min(eff_slots_per_v, n_mis_i, rem_myel_i)
            if q_i <= 0:
                continue
            if q_i == 1:
                s_list = [int(masked_w[i].argmin().item())]
            else:
                s_list = torch.argsort(masked_w[i], stable=True)[:q_i].tolist()

            for m_idx, si in enumerate(s_list):
                if n_target_d == 1:
                    tr = 0
                elif n_target_d == 2:
                    tr = 1 if (si % 4) == 3 else 0
                else:
                    tr = (base_cnt_i + m_idx) % n_target_d
                dw = max(l0_districts, int(top_k_d_cand[i, tr].item()))
                p_lo = max(W, dw * P_d)
                p_hi = (dw + 1) * P_d

                # Decrement occupancy of old neuron being vacated
                old_nid = int(self.grown_ter_ids[vi, si].item())
                old_p, old_j = old_nid // d, old_nid % d
                neuron_occ[old_p, old_j] = max(0.0, float(neuron_occ[old_p, old_j].item()) - 1.0)
                col_occ[old_p] = max(0.0, float(col_occ[old_p].item()) - 1.0)

                col_scores = col_z_mig[i, p_lo:p_hi] - 0.15 * (col_occ[p_lo:p_hi] / mean_col_occ)
                p_win = p_lo + int(col_scores.argmax().item())

                if has_col_chan and float(col_chan_prof[p_win].abs().max().item()) > 1e-8:
                    p_ch_abs = col_chan_prof[p_win].abs()
                    p_ch_z = (p_ch_abs - p_ch_abs.mean()) / p_ch_abs.std(unbiased=False).clamp(min=1e-5)
                    neu_scores = 0.65 * chan_z_mig[i] + 0.35 * p_ch_z - 0.25 * (neuron_occ[p_win] / mean_neu_occ)
                else:
                    neu_scores = chan_z_mig[i] - 0.25 * (neuron_occ[p_win] / mean_neu_occ)
                # Forbid duplicate neurons already claimed by other slots of `vi`
                existing_v = self.grown_ter_ids[vi]
                same_col_mask = (existing_v // d) == p_win
                if bool(same_col_mask.any().item()):
                    used_js = (existing_v[same_col_mask] % d).long()
                    neu_scores = neu_scores.clone()
                    neu_scores[used_js] = -1.0e9
                j_win = int(neu_scores.argmax().item())
                nid = p_win * d + j_win

                neuron_occ[p_win, j_win] += 1.0
                col_occ[p_win] += 1.0
                if has_col_chan and abs(float(col_chan_prof[p_win, j_win].item())) > 1e-8:
                    pol = 1.0 if float(col_chan_prof[p_win, j_win].item()) >= 0.0 else -1.0
                else:
                    pol = 1.0 if float(chan_sign_mig[i, j_win].item()) >= 0.0 else -1.0
                self.grown_ter_ids[vi, si] = nid
                v_flat.append(vi)
                s_flat.append(int(si))
                i_flat.append(i)
                pol_flat.append(pol)

        n_slots_mig = len(v_flat)
        if n_slots_mig > 0:
            v_t = torch.tensor(v_flat, device=v_mig.device, dtype=torch.long)
            s_t = torch.tensor(s_flat, device=v_mig.device, dtype=torch.long)
            i_t = torch.tensor(i_flat, device=v_mig.device, dtype=torch.long)
            pol_t = torch.tensor(pol_flat, device=v_mig.device, dtype=torch.float32)
            mean_w = abs_w.mean(dim=-1).clamp(min=0.08 / math.sqrt(float(self.k_grown)))
            self.grown_syn_w.data[v_t, s_t] = (0.50 * mean_w[i_t] * pol_t).to(dtype=self.grown_syn_w.dtype)

            # Reset stale AdamW momentum & second-moment statistics on migrated `(v_t, s_t)` slots!
            if adamw_opt is not None and self.grown_syn_w in adamw_opt.state:
                st = adamw_opt.state[self.grown_syn_w]
                if "exp_avg" in st and torch.is_tensor(st["exp_avg"]) and st["exp_avg"].shape == self.grown_syn_w.shape:
                    st["exp_avg"][v_t, s_t] = 0.0
                if "exp_avg_sq" in st and torch.is_tensor(st["exp_avg_sq"]) and st["exp_avg_sq"].shape == self.grown_syn_w.shape:
                    st["exp_avg_sq"][v_t, s_t] = 0.0

            # Update per-concept migrated slot counter and enforce M_lock myelination threshold when enabled
            self._last_hebbian_mig_v = v_mig.detach().clone()
            self.concept_migrated_slots_total.index_add_(
                0, v_t, torch.ones_like(v_t, dtype=torch.int32)
            )
        else:
            self._last_hebbian_mig_v = v_mig.detach().clone()
        newly_myel = 0
        if eff_myel_lock and eff_myelin_limit > 0:
            before_m = int(self.concept_myelinated.sum().item())
            self.concept_myelinated |= (self.concept_migrated_slots_total >= eff_myelin_limit)
            newly_myel = int(self.concept_myelinated.sum().item()) - before_m

        self.postnatal_district_affinity.mul_(0.5)
        self.postnatal_col_affinity.mul_(0.5)
        self.postnatal_chan_affinity.mul_(0.5)
        self.postnatal_tok_counts.mul_(0.5)
        self.postnatal_col_chan_profile.mul_(0.5)
        invalidate_pure_territory_csr_cache()

        changed_pct = float((self.grown_ter_ids != self.birth_ter_ids_snapshot).float().mean().item() * 100.0)
        return {
            "eligible_concepts": n_eligible,
            "eligible_unmyelinated": n_eligible_unmyel,
            "migrated_slots": int(n_slots_mig),
            "myelinated_concepts_total": int(self.concept_myelinated.sum().item()),
            "newly_myelinated_by_limit": int(newly_myel),
            "changed_vs_birth_pct": round(changed_pct, 2),
        }

    # ==========================================================================
    # 2b. R157 Postnatal Dynamic White-Matter Structural Plasticity (`+0` Params, `0` Aux Loss)
    # ==========================================================================
    @torch.no_grad()
    def verify_white_matter_topology_invariants(self) -> Dict[str, Any]:
        """Mechanically asserts strict cortical connectome invariants (`AGENTS.md §1.1 & §2`):
          1. `self_loops == 0` (`p not in in_nbrs[p]`);
          2. `distinct_3_in_edges == True` (`len(set(in_nbrs[p])) == 3` for all `P` columns);
          3. `e0_laminar_anchored == True` (`in_nbrs[:, 0] == birth_in_nbrs_snapshot[:, 0]` when snapshot present);
          4. `min_out_deg >= 1` across all `P` columns;
          5. `out_nbrs` valid outgoing columns & `_csr_out_cache` 100% exact transpose of `in_nbrs`."""
        P = int(self.cfg.num_columns)
        dev = self.in_nbrs.device
        in_nb = self.in_nbrs.detach().long()
        assert in_nb.shape == (P, 3), f"Expected in_nbrs shape {(P, 3)}, got {tuple(in_nb.shape)}"
        assert bool(((in_nb >= 0) & (in_nb < P)).all().item()), "in_nbrs index out of [0, P) bounds!"

        p_ids = torch.arange(P, device=dev, dtype=torch.long)
        self_loops = int((in_nb == p_ids.unsqueeze(1)).sum().item())
        dup_in = int(
            (
                (in_nb[:, 0] == in_nb[:, 1])
                | (in_nb[:, 0] == in_nb[:, 2])
                | (in_nb[:, 1] == in_nb[:, 2])
            ).sum().item()
        )
        assert self_loops == 0, f"White-matter invariant violated: self_loops={self_loops} != 0!"
        assert dup_in == 0, f"White-matter invariant violated: duplicate incoming edges on {dup_in} columns!"

        e0_changed = 0
        if hasattr(self, "birth_in_nbrs_snapshot"):
            e0_changed = int((in_nb[:, 0] != self.birth_in_nbrs_snapshot.to(device=dev).long()[:, 0]).sum().item())
            assert e0_changed == 0, f"White-matter chassis invariant violated: e=0 laminar edge changed on {e0_changed} columns!"

        out_deg = torch.bincount(in_nb.reshape(-1), minlength=P)
        min_out = int(out_deg.min().item())
        max_out = int(out_deg.max().item())
        assert min_out >= 1, f"White-matter invariant violated: min_out_deg={min_out} < 1!"

        csr = self._csr_out_cache if self._csr_out_cache is not None else build_csr_out_adjacency(self.in_nbrs)
        out_row_ptr, out_dst, out_slot = csr
        nnz = int(out_row_ptr[-1].item())
        assert nnz == 3 * P and out_dst.numel() == 3 * P and out_slot.numel() == 3 * P, (
            f"CSR out-adjacency nnz mismatch: {nnz} vs {3 * P}"
        )
        row_counts = (out_row_ptr[1:] - out_row_ptr[:-1]).long()
        assert torch.equal(row_counts, out_deg.long()), "CSR row degree mismatch vs bincount(in_nbrs)!"
        src_expanded = torch.repeat_interleave(p_ids, row_counts)
        csr_match = bool(torch.equal(in_nb[out_dst.long(), out_slot.long()], src_expanded))
        assert csr_match, "CSR out-adjacency transpose mismatch against in_nbrs!"

        out_nb = self.out_nbrs.detach().long()
        # Note: at birth, build_guarded_rich_club_topology keeps crystal out_nbrs until first refresh;
        # once refreshed, every out_nbrs[q, e] is guaranteed to have q in in_nbrs[out_nbrs[q, e]].
        out_nb_valid = bool((in_nb[out_nb] == p_ids.view(P, 1, 1)).any(dim=-1).all().item())

        P_d = max(1, P // int(self.cfg.n_districts))
        col_dist = p_ids // P_d
        cross_dist_mask = (in_nb // P_d) != col_dist.unsqueeze(1)
        cross_dist_pct = float(cross_dist_mask.float().mean().item() * 100.0)
        changed_pct = (
            float((in_nb != self.birth_in_nbrs_snapshot.to(device=dev).long()).float().mean().item() * 100.0)
            if hasattr(self, "birth_in_nbrs_snapshot")
            else 0.0
        )
        return {
            "num_columns": P,
            "total_synapses": 3 * P,
            "self_loops": self_loops,
            "duplicate_in_columns": dup_in,
            "e0_changed_columns": e0_changed,
            "min_out_deg": min_out,
            "max_out_deg": max_out,
            "csr_transpose_exact": csr_match,
            "out_nbrs_transpose_valid": out_nb_valid,
            "cross_district_edge_pct": round(cross_dist_pct, 3),
            "changed_vs_birth_pct": round(changed_pct, 3),
        }

    @torch.no_grad()
    def refresh_white_matter_topology_cache_(self) -> Dict[str, Any]:
        """Vectorized O(P) rebuild of `out_nbrs [P, 3]` AND `_csr_out_cache` from `self.in_nbrs`,
        followed by full mechanical topology & CSR-transpose verification."""
        dev = self.in_nbrs.device
        out_row_ptr, out_dst, out_slot = build_csr_out_adjacency(self.in_nbrs)
        row_start = out_row_ptr[:-1].long()
        row_deg = (out_row_ptr[1:] - out_row_ptr[:-1]).long()
        assert bool((row_deg >= 1).all().item()), "Dead-end column (out_deg == 0) detected during cache refresh!"
        offs = torch.arange(3, device=dev, dtype=torch.long).unsqueeze(0) % row_deg.unsqueeze(1)
        new_out_nbrs = out_dst[row_start.unsqueeze(1) + offs].to(dtype=self.out_nbrs.dtype)
        self.out_nbrs.copy_(new_out_nbrs)
        self._csr_out_cache = (out_row_ptr, out_dst, out_slot)
        self._wm_topo_version = int(getattr(self, "_wm_topo_version", 0)) + 1
        self._csr_out_topo_ver = self._wm_topo_version
        inv = self.verify_white_matter_topology_invariants()
        assert inv["out_nbrs_transpose_valid"], "out_nbrs transpose check failed after refresh!"
        self.topology_stats.update(inv)
        return inv

    @torch.no_grad()
    def white_matter_structural_summary(self) -> Dict[str, Any]:
        """Read-only structural connectome summary (cross-district bridges, layer jumps, out-degree spectrum)."""
        P = int(self.cfg.num_columns)
        W = int(self.cfg.nodes_per_layer)
        L = int(self.cfg.n_layers)
        D = int(self.cfg.n_districts)
        P_d = max(1, P // D)
        in_nb = self.in_nbrs.detach().cpu().long()
        p_ids = torch.arange(P, dtype=torch.long)
        dst_dist = (p_ids // P_d).unsqueeze(1)
        src_dist = in_nb // P_d
        cross_mask = (src_dist != dst_dist)

        dst_layer = (p_ids // W).unsqueeze(1)
        src_layer = in_nb // W
        raw_dl = (dst_layer - src_layer).abs()
        torus_dl = torch.minimum(raw_dl, L - raw_dl).float()

        out_deg = torch.bincount(in_nb.reshape(-1), minlength=P).float()
        q_deg = torch.quantile(out_deg, torch.tensor([0.10, 0.50, 0.90, 0.99], dtype=torch.float32)).tolist()

        changed_total = 0
        changed_per_slot = [0, 0, 0]
        if hasattr(self, "birth_in_nbrs_snapshot"):
            b_nb = self.birth_in_nbrs_snapshot.detach().cpu().long()
            diff_m = (in_nb != b_nb)
            changed_total = int(diff_m.sum().item())
            changed_per_slot = [int(diff_m[:, e].sum().item()) for e in range(3)]

        return {
            "num_columns": P,
            "total_edges": 3 * P,
            "cross_district_edge_frac": round(float(cross_mask.float().mean().item()), 5),
            "intra_district_edge_frac": round(float((~cross_mask).float().mean().item()), 5),
            "cross_district_frac_per_slot": [round(float(cross_mask[:, e].float().mean().item()), 5) for e in range(3)],
            "mean_torus_layer_span": round(float(torus_dl.mean().item()), 4),
            "mean_torus_layer_span_per_slot": [round(float(torus_dl[:, e].mean().item()), 4) for e in range(3)],
            "long_range_layer_span_ge3_frac": round(float((torus_dl >= 3.0).float().mean().item()), 5),
            "out_deg_min": int(out_deg.min().item()),
            "out_deg_p10_p50_p90_p99": [round(float(x), 2) for x in q_deg],
            "out_deg_max": int(out_deg.max().item()),
            "rich_club_ge6_cols": int((out_deg >= 6.0).sum().item()),
            "changed_edges_vs_birth": changed_total,
            "changed_vs_birth_pct": round(100.0 * float(changed_total) / float(max(1, 3 * P)), 3),
            "changed_edges_per_slot": changed_per_slot,
            "wm_connectome_locked": bool(self.wm_connectome_locked.item()) if hasattr(self, "wm_connectome_locked") else True,
            "wm_obs_steps": round(float(self.wm_obs_steps.item()), 1) if hasattr(self, "wm_obs_steps") else 0.0,
        }

    @torch.no_grad()
    def accumulate_white_matter_plasticity_(
        self,
        h_last_3d: torch.Tensor,
        wm_act_d: torch.Tensor,
        x_s: torch.Tensor,
        err_vec: Optional[torch.Tensor],
        targets: Optional[torch.Tensor],
        loss_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Zero-grad physiological tracker (`+0` params, `0` aux loss, `0` CPU-GPU syncs) updating:
          - `wm_edge_util_ema [P, 3]`: active-token normalized synaptic flux share `rp * ||hn_nbr||`;
          - `wm_col_sketch_ema [P, r_proj]`: coherent column stimulus / prediction-error firing profile."""
        if (not bool(getattr(self, "use_dynamic_white_matter", False))) or targets is None:
            return
        locked_py = getattr(self, "_wm_connectome_locked_py", None)
        if locked_py is None:
            locked_py = bool(self.wm_connectome_locked.item())
            self._wm_connectome_locked_py = locked_py
        if locked_py:
            return
        cfg = self.cfg
        P = int(cfg.num_columns)
        D = int(cfg.n_districts)
        P_d = P // D
        r_proj = int(self.wm_col_sketch_ema.size(-1))
        dec = float(getattr(cfg, "wm_ema_decay", 0.90))

        t_flat = targets.reshape(-1)
        m_tot = int(t_flat.numel())
        if m_tot < 4:
            return
        valid = (t_flat >= 0) & (t_flat < int(cfg.vocab_size))
        if loss_mask is not None:
            valid = valid & (loss_mask.reshape(-1) > 0)

        # Static-shape strided subsample (<= 1024 tokens): eliminates `valid.nonzero()` & all `.item()` syncs!
        if m_tot > 1024 and loss_mask is not None:
            # Periodic answer masks can miss every stride (e.g. 128*b + 85 at stride 8).
            # Keep the original samples whenever usable. Otherwise take up to 1024
            # evenly spaced valid ranks, without repeating the last valid observation.
            slots = torch.arange(1024, device=valid.device)
            regular = slots * (m_tot // 1024)
            regular_valid = valid.index_select(0, regular)
            missed = regular_valid.sum() < 4
            cumulative = valid.cumsum(0)
            ranks = 1 + slots * cumulative[-1].clamp_min(1024) // 1024
            alternate = torch.searchsorted(cumulative, ranks).clamp_max(m_tot - 1)
            take = torch.where(missed, alternate, regular)
            valid_s = torch.where(missed, ranks <= cumulative[-1], regular_valid)
            h_sel = h_last_3d.detach().index_select(1, take)
            act_d_sel = wm_act_d.detach().index_select(1, take)
            xs_sel = x_s.detach().index_select(0, take)
            ev_sel = err_vec.detach().index_select(0, take) if err_vec is not None else None
        elif m_tot > 1024:
            stride = max(1, m_tot // 1024)
            valid_s = valid[::stride][:1024]
            h_sel = h_last_3d.detach()[:, ::stride, :][:, :1024, :].contiguous()
            act_d_sel = wm_act_d.detach()[:, ::stride][:, :1024]
            xs_sel = x_s.detach()[::stride][:1024]
            ev_sel = err_vec.detach()[::stride][:1024] if err_vec is not None else None
        else:
            valid_s = valid
            h_sel = h_last_3d.detach().contiguous()
            act_d_sel = wm_act_d.detach()
            xs_sel = x_s.detach()
            ev_sel = err_vec.detach() if err_vec is not None else None

        n_sub = int(valid_s.numel())
        n_val_t = valid_s.to(dtype=torch.float32).sum()
        enough_ok = n_val_t >= 4.0

        # Run `[P, <=1024, d] @ [P, d, 3]` bmm in BF16/FP16 on CUDA (FP32 on CPU/FP32) with FP32 softmax & norm.
        bmm_dt = h_sel.dtype if (h_sel.is_cuda and h_sel.dtype in (torch.bfloat16, torch.float16)) else torch.float32
        hn_bmm = h_sel if h_sel.dtype == bmm_dt else h_sel.to(dtype=bmm_dt)
        hn_fin = (torch.isfinite(hn_bmm).all(dim=-1).all(dim=0) | (~valid_s)).all()
        rl = torch.bmm(hn_bmm, self.edge_router_w.detach().to(dtype=bmm_dt)).float() + self.edge_router_b.detach().float().unsqueeze(1)
        rp = F.softmax(rl, dim=-1)  # [P, n_sub, 3]
        col_rms = torch.linalg.vector_norm(hn_bmm, dim=-1, dtype=torch.float32)  # [P, n_sub]
        col_rms_clean = torch.where(valid_s.unsqueeze(0), col_rms, torch.zeros_like(col_rms))
        nbr_rms = col_rms_clean[self.in_nbrs.reshape(-1)].view(P, 3, n_sub).permute(0, 2, 1)  # [P, n_sub, 3]
        flux = rp * nbr_rms
        flux_share = flux / flux.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # [P, n_sub, 3], sums to 1.0
        flux_share = torch.where(valid_s.view(1, n_sub, 1), flux_share, torch.zeros_like(flux_share))

        act_d_v = act_d_sel.float()  # [D, n_sub]
        act_fin = (torch.isfinite(act_d_v).all(dim=0) | (~valid_s)).all()
        act_d_clean = torch.where(valid_s.unsqueeze(0), act_d_v, torch.zeros_like(act_d_v))
        act_col_w = act_d_clean.unsqueeze(1).expand(D, P_d, n_sub).reshape(P, n_sub)  # [P, n_sub]
        sum_w = act_col_w.sum(dim=1)  # [P]
        has_obs = sum_w > 1e-4
        batch_util = (flux_share * act_col_w.unsqueeze(-1)).sum(dim=1) / sum_w.unsqueeze(1).clamp(min=1e-6)
        util_all_fin = (~has_obs | torch.isfinite(batch_util).all(dim=-1)).all()
        util_mask = (enough_ok & hn_fin & act_fin & util_all_fin).unsqueeze(0) & has_obs
        safe_util = torch.where(util_mask.unsqueeze(-1), batch_util, self.wm_edge_util_ema)
        self.wm_edge_util_ema.copy_(
            torch.where(
                util_mask.unsqueeze(-1),
                dec * self.wm_edge_util_ema + (1.0 - dec) * safe_util,
                self.wm_edge_util_ema,
            )
        )

        xs_v = xs_sel.float()
        ev_v = ev_sel.float() if ev_sel is not None else xs_v
        stim = torch.cat([xs_v, ev_v], dim=-1)  # [n_sub, 2 * d_embed]
        stim_fin = (torch.isfinite(stim).all(dim=-1) | (~valid_s)).all()
        stim_clean = torch.where(valid_s.unsqueeze(-1), stim, torch.zeros_like(stim))
        d_stim = int(stim_clean.size(-1))
        k_fold = (d_stim + r_proj - 1) // r_proj
        pad_len = k_fold * r_proj - d_stim
        if pad_len > 0:
            stim_clean = F.pad(stim_clean, (0, pad_len))
        folded = stim_clean.view(n_sub, k_fold, r_proj)
        signs = torch.where(
            (torch.arange(k_fold, device=stim_clean.device) % 2) == 0,
            torch.ones(k_fold, device=stim_clean.device, dtype=torch.float32),
            -torch.ones(k_fold, device=stim_clean.device, dtype=torch.float32),
        ).view(1, k_fold, 1)
        proj_m = (folded * signs).sum(dim=1)  # [n_sub, r_proj]
        n_val_safe = n_val_t.clamp(min=1.0)
        proj_mean = proj_m.sum(dim=0, keepdim=True) / n_val_safe
        proj_c = torch.where(valid_s.unsqueeze(-1), proj_m - proj_mean, torch.zeros_like(proj_m))
        basis_tok = F.normalize(proj_c, dim=0, eps=1e-6)  # [n_sub, r_proj]

        a_col = act_col_w * col_rms_clean  # [P, n_sub]
        a_mean = a_col.sum(dim=1, keepdim=True) / n_val_safe
        a_centered = torch.where(valid_s.unsqueeze(0), a_col - a_mean, torch.zeros_like(a_col))
        batch_sketch = torch.matmul(a_centered, basis_tok)  # [P, r_proj]
        sketch_fin = torch.isfinite(batch_sketch).all()
        step_ok = enough_ok & hn_fin & act_fin & stim_fin & sketch_fin
        safe_sketch = torch.where(step_ok, batch_sketch, self.wm_col_sketch_ema)
        self.wm_col_sketch_ema.copy_(
            torch.where(
                step_ok,
                dec * self.wm_col_sketch_ema + (1.0 - dec) * safe_sketch,
                self.wm_col_sketch_ema,
            )
        )
        self.wm_obs_steps.add_(step_ok.to(dtype=self.wm_obs_steps.dtype))

    @torch.no_grad()
    def reset_wm_router_optimizer_slices_(
        self,
        adamw_opt: Optional[torch.optim.Optimizer],
        muon_bufs: Optional[Dict[Any, torch.Tensor]],
        p_idx: torch.Tensor,
        e_idx: torch.Tensor,
    ) -> None:
        """Zeros stale AdamW/Muon momentum slices ONLY on newly sprouted `(p_idx, e_idx)` synapses."""
        if p_idx.numel() == 0:
            return
        if adamw_opt is not None:
            if self.edge_router_w in adamw_opt.state:
                st_w = adamw_opt.state[self.edge_router_w]
                for k_st in ("exp_avg", "exp_avg_sq"):
                    if k_st in st_w and torch.is_tensor(st_w[k_st]) and st_w[k_st].shape == self.edge_router_w.shape:
                        st_w[k_st][p_idx, :, e_idx] = 0.0
            if self.edge_router_b in adamw_opt.state:
                st_b = adamw_opt.state[self.edge_router_b]
                for k_st in ("exp_avg", "exp_avg_sq"):
                    if k_st in st_b and torch.is_tensor(st_b[k_st]) and st_b[k_st].shape == self.edge_router_b.shape:
                        st_b[k_st][p_idx, e_idx] = 0.0
        if muon_bufs is not None and self.edge_router_w in muon_bufs:
            mb = muon_bufs[self.edge_router_w]
            if torch.is_tensor(mb) and mb.shape == self.edge_router_w.shape:
                mb[p_idx, :, e_idx] = 0.0

    @torch.no_grad()
    def lock_white_matter_myelination_(self) -> Dict[str, Any]:
        """Permanently freezes `in_nbrs` / `out_nbrs` after the developmental critical period."""
        if not bool(getattr(self, "use_dynamic_white_matter", False)):
            return {"locked": False, "changed_vs_birth_pct": 0.0}
        self.wm_connectome_locked.fill_(True)
        self._wm_connectome_locked_py = True
        self.wm_edge_myelinated.fill_(True)
        inv = self.refresh_white_matter_topology_cache_()
        return {
            "locked": True,
            "myelinated_edges_total": int(self.wm_edge_myelinated.sum().item()),
            "changed_vs_birth_pct": inv["changed_vs_birth_pct"],
            "cross_district_edge_pct": inv["cross_district_edge_pct"],
        }

    @torch.no_grad()
    def step_white_matter_plasticity_(
        self,
        min_obs_steps: float = 2.0,
        per_trigger_col_frac: float = 0.06,
        adamw_opt: Optional[torch.optim.Optimizer] = None,
        muon_bufs: Optional[Dict[Any, torch.Tensor]] = None,
        use_myelination_lock: Optional[bool] = None,
        max_rewire_frac: Optional[float] = None,
        dead_util_thresh: Optional[float] = None,
        min_aff_gain: float = 0.05,
    ) -> Dict[str, Any]:
        """Zero-Shock Postnatal White-Matter Prune & Sprout (`AGENTS.md §1.1.1 & §2`, `+0` params, `0` aux loss):
          1. Permanently anchors laminar chassis `e = 0` (`>= 2/3` chassis preserved with `slot1` or `max_rewire_frac <= 1/3`);
          2. Prunes unmyelinated dormant synapses `(p, e)` (`wm_edge_util_ema < dead_util_thresh`) ONLY when `out_deg[old_src] > 1`;
          3. Sprouts to `new_src` maximizing whitened functional coupling minus Rich-Club congestion (`aff_z - 0.10 * out_deg / mean_out_deg`)
             with strict `new_src != p` and `new_src not in in_nbrs[p]`;
          4. Zero-shock birth (`edge_router_w[p, :, e] = 0`, `edge_router_b[p, e] = lse_other + log(p_birth / (1 - p_birth))` ~ `-2.5`,
             AdamW/Muon momentum slice reset) + immediate `out_nbrs` & `_csr_out_cache` rebuild and invariant verification."""
        if not bool(getattr(self, "use_dynamic_white_matter", False)):
            return {"rewired_edges": 0, "status": "disabled", "changed_vs_birth_pct": 0.0}
        if bool(self.wm_connectome_locked.item()):
            inv0 = self.verify_white_matter_topology_invariants()
            return {
                "rewired_edges": 0,
                "status": "locked",
                "myelinated_edges_total": int(self.wm_edge_myelinated.sum().item()),
                "changed_vs_birth_pct": inv0["changed_vs_birth_pct"],
                "cross_district_edge_pct": inv0["cross_district_edge_pct"],
            }
        obs = float(self.wm_obs_steps.item())
        if obs < float(min_obs_steps):
            return {"rewired_edges": 0, "status": "insufficient_obs", "obs_steps": obs, "changed_vs_birth_pct": 0.0}

        cfg = self.cfg
        P = int(cfg.num_columns)
        dev = self.in_nbrs.device
        eff_lock = bool(cfg.wm_myelination_lock) if use_myelination_lock is None else bool(use_myelination_lock)
        eff_max_frac = float(cfg.wm_max_rewire_frac) if max_rewire_frac is None else float(max_rewire_frac)
        eff_thresh = float(cfg.wm_dead_util_thresh) if dead_util_thresh is None else float(dead_util_thresh)
        p_birth = float(cfg.wm_birth_share)

        # Enforce structural chassis lock on e=0 (and e=2 in 1-slot conservative mode)
        self.wm_edge_myelinated[:, 0] = True
        slot_mode = str(getattr(cfg, "wm_plastic_slots", "slot1"))
        if slot_mode == "slot1":
            self.wm_edge_myelinated[:, 2] = True

        plastic_mask = torch.zeros((P, 3), device=dev, dtype=torch.bool)
        plastic_mask[:, 1] = True
        if slot_mode == "slots12":
            plastic_mask[:, 2] = True
        if eff_lock:
            plastic_mask = plastic_mask & (~self.wm_edge_myelinated)
        max_rew_slot = int(getattr(cfg, "wm_max_rewires_per_edge", 2))
        if max_rew_slot > 0:
            plastic_mask = plastic_mask & (self.wm_edge_rewire_count < max_rew_slot)
        cd_buf = getattr(self, "_wm_edge_cooldown", None)
        if cd_buf is not None:
            in_cooldown = cd_buf > 0
            plastic_mask = plastic_mask & (~in_cooldown)
            cd_buf.sub_(in_cooldown.to(dtype=cd_buf.dtype))

        rem_global_budget = 3 * P
        if eff_lock:
            max_unique_edges = int(math.floor(eff_max_frac * float(3 * P) + 1e-6))
            cur_changed = int((self.in_nbrs != self.birth_in_nbrs_snapshot).sum().item())
            rem_global_budget = max(0, max_unique_edges - cur_changed)
            if rem_global_budget == 0:
                inv_cap = self.verify_white_matter_topology_invariants()
                return {
                    "rewired_edges": 0,
                    "status": "global_cap_reached",
                    "myelinated_edges_total": int(self.wm_edge_myelinated.sum().item()),
                    "changed_vs_birth_pct": inv_cap["changed_vs_birth_pct"],
                    "cross_district_edge_pct": inv_cap["cross_district_edge_pct"],
                }

        dormant_mask = plastic_mask & (self.wm_edge_util_ema < eff_thresh)
        n_dormant_syn = int(dormant_mask.sum().item())
        if n_dormant_syn == 0:
            inv_nd = self.verify_white_matter_topology_invariants()
            return {
                "rewired_edges": 0,
                "dormant_candidates": 0,
                "status": "no_dormant_edges",
                "myelinated_edges_total": int(self.wm_edge_myelinated.sum().item()),
                "changed_vs_birth_pct": inv_nd["changed_vs_birth_pct"],
                "cross_district_edge_pct": inv_nd["cross_district_edge_pct"],
            }

        # Pick at most 1 worst dormant slot per column on this trigger, ranked ascending by utilization
        masked_util = torch.where(dormant_mask, self.wm_edge_util_ema, torch.full_like(self.wm_edge_util_ema, 1e9))
        col_has_cand = dormant_mask.any(dim=-1)
        cand_cols = col_has_cand.nonzero(as_tuple=False).squeeze(-1)
        cand_slots = masked_util[cand_cols].argmin(dim=-1)
        cand_utils = self.wm_edge_util_ema[cand_cols, cand_slots]
        order = torch.argsort(cand_utils, descending=False)
        max_this_step = min(
            int(cand_cols.numel()),
            rem_global_budget,
            max(1, int(round(float(P) * float(per_trigger_col_frac)))),
        )
        # Scan up to 2x max_this_step in case some candidates are skipped by out_deg[old_src] <= 1 or min_aff_gain
        scan_limit = min(int(order.numel()), max(max_this_step * 3, max_this_step + 16))
        top_ord = order[:scan_limit]

        # O(P^2 * r_proj) whitened cross-column functional coupling affinity
        sk = F.normalize(self.wm_col_sketch_ema.float(), dim=-1, eps=1e-6)
        aff_raw = torch.matmul(sk, sk.t())  # [P, P]
        sk_norm_max = float(self.wm_col_sketch_ema.float().abs().max().item())
        if sk_norm_max > 1e-8 and P >= 4:
            mu_s = aff_raw.mean(dim=0, keepdim=True)
            sd_s = aff_raw.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-5)
            aff_z = (aff_raw - mu_s) / sd_s
        else:
            aff_z = aff_raw

        in_np = self.in_nbrs.detach().cpu().numpy().copy()
        out_deg = np.bincount(in_np.reshape(-1), minlength=P).astype(np.int64)
        mean_out_deg = max(1.0, float(out_deg.mean()))
        aff_z_np = aff_z.detach().cpu().numpy()
        cand_cols_np = cand_cols[top_ord].detach().cpu().numpy()
        cand_slots_np = cand_slots[top_ord].detach().cpu().numpy()
        cand_utils_np = cand_utils[top_ord].detach().cpu().numpy()

        accepted_p: List[int] = []
        accepted_e: List[int] = []
        pruned_utils: List[float] = []
        sprout_affs: List[float] = []

        for p_i, e_i, u_i in zip(cand_cols_np.tolist(), cand_slots_np.tolist(), cand_utils_np.tolist()):
            if len(accepted_p) >= max_this_step:
                break
            if e_i == 0:
                continue
            old_src = int(in_np[p_i, e_i])
            if out_deg[old_src] <= 1:
                continue
            cong_pen = 0.10 * (out_deg.astype(np.float32) / mean_out_deg)
            scores_p = aff_z_np[p_i] - cong_pen
            old_score = float(scores_p[old_src])
            scores_p = scores_p.copy()
            scores_p[p_i] = -1.0e9
            scores_p[int(in_np[p_i, 0])] = -1.0e9
            scores_p[int(in_np[p_i, 1])] = -1.0e9
            scores_p[int(in_np[p_i, 2])] = -1.0e9
            new_src = int(np.argmax(scores_p))
            best_score = float(scores_p[new_src])
            if best_score <= old_score + float(min_aff_gain) or float(aff_z_np[p_i, new_src]) <= 0.0:
                continue
            out_deg[old_src] -= 1
            out_deg[new_src] += 1
            in_np[p_i, e_i] = new_src
            accepted_p.append(p_i)
            accepted_e.append(e_i)
            pruned_utils.append(float(u_i))
            sprout_affs.append(float(aff_z_np[p_i, new_src]))

        n_rew = len(accepted_p)
        if n_rew > 0:
            self.in_nbrs.copy_(torch.from_numpy(in_np).to(device=dev, dtype=self.in_nbrs.dtype))
            p_t = torch.tensor(accepted_p, device=dev, dtype=torch.long)
            e_t = torch.tensor(accepted_e, device=dev, dtype=torch.long)
            self.edge_router_w.data[p_t, :, e_t] = 0.0

            e_a = (e_t + 1) % 3
            e_b = (e_t + 2) % 3
            b_other = torch.stack(
                [self.edge_router_b.data[p_t, e_a].float(), self.edge_router_b.data[p_t, e_b].float()],
                dim=-1,
            )
            lse_other = torch.logsumexp(b_other, dim=-1)
            log_odds = math.log(p_birth / max(1e-6, 1.0 - p_birth))
            b_birth = (lse_other + log_odds).clamp(-4.5, -0.5).to(dtype=self.edge_router_b.dtype)
            self.edge_router_b.data[p_t, e_t] = b_birth

            self.wm_edge_util_ema[p_t, e_t] = 1.0 / 3.0
            self.wm_edge_rewire_count[p_t, e_t] += 1
            cd_trig = max(0, int(getattr(cfg, "wm_rewire_cooldown_triggers", 2)))
            if cd_buf is not None and cd_trig > 0:
                cd_buf[p_t, e_t] = cd_trig
            if eff_lock:
                self.wm_edge_myelinated[p_t, e_t] = True
            self.reset_wm_router_optimizer_slices_(adamw_opt, muon_bufs, p_t, e_t)
            self._last_wm_rewired_pe = torch.stack([p_t, e_t], dim=-1).detach().clone()

        self.wm_col_sketch_ema.mul_(0.5)
        inv = self.refresh_white_matter_topology_cache_()
        return {
            "rewired_edges": int(n_rew),
            "dormant_candidates": int(n_dormant_syn),
            "status": "rewired" if n_rew > 0 else "no_positive_gain",
            "mean_pruned_util": round(float(np.mean(pruned_utils)), 5) if pruned_utils else None,
            "mean_sprout_aff_z": round(float(np.mean(sprout_affs)), 4) if sprout_affs else None,
            "myelinated_edges_total": int(self.wm_edge_myelinated.sum().item()),
            "unique_changed_edges": int((self.in_nbrs != self.birth_in_nbrs_snapshot).sum().item()),
            "changed_vs_birth_pct": inv["changed_vs_birth_pct"],
            "cross_district_edge_pct": inv["cross_district_edge_pct"],
            "min_out_deg": inv["min_out_deg"],
            "max_out_deg": inv["max_out_deg"],
        }

    # ==========================================================================
    # 3. True `O(1)` Incremental State Initialization & Single-Token `forward_step`
    # ==========================================================================
    @torch.no_grad()
    def init_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, torch.Tensor]:
        """Initializes the constant-size `O(1)` living cortical session state (`157.75 KB` nominal @ `184M`)."""
        cfg = self.cfg
        dev = device if device is not None else self.tok_emb.weight.device
        amp_dt = (
            dtype
            if dtype is not None
            else (
                torch.bfloat16
                if (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8)
                else torch.float32
            )
        )
        B = int(batch_size)
        P = cfg.num_columns
        K_e, D_sub = self.n_endo_heads, self.d_sub
        state: Dict[str, torch.Tensor] = {
            "u_prev": torch.zeros((B, cfg.d_embed), device=dev, dtype=amp_dt),
            "u_prev2": torch.zeros((B, cfg.d_embed), device=dev, dtype=amp_dt),
            "hub_state": torch.zeros((B, cfg.m_hub, 2 * cfg.d_hub + cfg.d_sym), device=dev, dtype=torch.float32),
            "c_state": torch.zeros((B, cfg.d_int), device=dev, dtype=torch.float32),
            "e_state": torch.zeros((B, K_e, D_sub), device=dev, dtype=torch.float32),
            "B_state": torch.zeros((B, K_e, D_sub, D_sub), device=dev, dtype=torch.float32),
            "prev_tok": torch.full((B,), -1, device=dev, dtype=torch.int64),
        }
        if self.use_cortical_cross_token_memory:
            if self.use_inter_tick_cort_mem:
                n_cm_slots = max(1, int(cfg.max_ticks) - 1)
                state["cort_mem"] = torch.zeros((B, n_cm_slots, P, self.d_cort_mem), device=dev, dtype=torch.float32)
            else:
                state["cort_mem"] = torch.zeros((B, P, self.d_cort_mem), device=dev, dtype=torch.float32)
        if bool(getattr(self, "_use_hub_surprise_write", False)):
            state["hub_surp_ema"] = torch.zeros((B, 1), device=dev, dtype=torch.float32)
        if bool(getattr(self, "use_cortical_wave_cadence", False)):
            from weave.cortical_wave_cadence import init_wave_state
            init_wave_state(self, state, B, dev, amp_dt)
        if bool(getattr(self, "use_hierarchical_slow_clock", False)):
            from weave.hierarchical_slow_clock import init_slow_clock_state
            init_slow_clock_state(self, state, B, dev, amp_dt)
        return state

    def _apply_hub_surprise_gate_seq(
        self,
        w_gate: torch.Tensor,
        xf: torch.Tensor,
        c_seq: torch.Tensor,
        init_c_st: Optional[torch.Tensor],
        init_hub_surp_ema: Optional[torch.Tensor],
        doc_keep: Optional[torch.Tensor],
        reset_on_eos: bool,
        is_eos: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exp 2 Hub Surprise-Gated Write: genuine causal state-prediction residual `||xf - W c_{t-1}|| / ||xf||`
        with `max(s_t, ema_s_t)` + residual floor `0.15` guarding against 'Keep Value, Drop Key'."""
        c0 = init_c_st.float().unsqueeze(1) if init_c_st is not None else torch.zeros_like(c_seq[:, :1, :])
        c_prev = torch.cat([c0, c_seq[:, :-1, :]], dim=1)
        if doc_keep is not None:
            c_prev = c_prev * doc_keep.float().unsqueeze(-1)
        pred_xf = F.linear(c_prev, self.hub_surp_pred.weight.float())
        s_raw = (xf - pred_xf).norm(dim=-1, keepdim=True) / (xf.norm(dim=-1, keepdim=True) + 1e-5)
        a_ema = torch.full_like(s_raw, 0.5)
        if doc_keep is not None:
            a_ema = a_ema * doc_keep.float().unsqueeze(-1)
        ema0 = init_hub_surp_ema.float() if init_hub_surp_ema is not None else None
        s_ema = triton_linear_recurrence(a_ema, 0.5 * s_raw, init_state=ema0)
        s_eff = torch.maximum(s_raw, s_ema)
        g_hub = 0.15 + 0.85 * torch.sigmoid(self.hub_surp_alpha.float() * s_eff + self.hub_surp_beta.float())
        w_gate_mod = w_gate * g_hub
        if reset_on_eos and is_eos is not None:
            w_gate_mod = torch.where(is_eos, torch.ones_like(w_gate_mod), w_gate_mod)
        return w_gate_mod, s_ema[:, -1].detach()

    def _compute_bt_surprise_gate(
        self,
        hub_read: torch.Tensor,
        v_eff: torch.Tensor,
        ndim_bt: int,
    ) -> torch.Tensor:
        """Exp 2 B_t Surprise Gate `g_bt` (`[B, L, K_e]` or `[B, K_e]`): genuine pre-write memory retrieval
        residual `||v_t - W_pred(hub_read_t)|| / (||v_t|| + 1e-5)` per head."""
        pred_v = F.linear(hub_read.float(), self.bt_surp_pred.weight.float()).view_as(v_eff)
        s_bt = (v_eff - pred_v).norm(dim=-1) / (v_eff.norm(dim=-1) + 1e-5)
        if ndim_bt == 3:
            a_v = self.bt_surp_alpha.float().view(1, 1, -1)
            b_v = self.bt_surp_beta.float().view(1, 1, -1)
        else:
            a_v = self.bt_surp_alpha.float().view(1, -1)
            b_v = self.bt_surp_beta.float().view(1, -1)
        sig_bt = torch.sigmoid(a_v * s_bt + b_v)
        f_buf = getattr(self, "_bt_surp_floor", None)
        if f_buf is not None:
            f_v = (
                f_buf.to(device=v_eff.device, dtype=torch.float32).view(1, 1, -1)
                if ndim_bt == 3
                else f_buf.to(device=v_eff.device, dtype=torch.float32).view(1, -1)
            )
            return f_v + (1.0 - f_v) * sig_bt
        return 0.15 + 0.85 * sig_bt

    def _apply_bt_surprise_gate(
        self,
        bt: torch.Tensor,
        hub_read: torch.Tensor,
        v_eff: torch.Tensor,
    ) -> torch.Tensor:
        """Exp 2 B_t Surprise-Gated Write: modulates `bt` per head using `_compute_bt_surprise_gate`."""
        return bt * self._compute_bt_surprise_gate(hub_read, v_eff, ndim_bt=bt.ndim)

    @staticmethod
    def _apply_bt_key_elig_surprise_gate(
        gk_eff: torch.Tensor,
        ge: torch.Tensor,
        g_bt: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """R172-J Solution 2: Symmetric surprise gating on `gk_eff` and `ge`.
        Low-surprise template tokens suppress `gk_eff -> 0` and freeze `ge_eff -> 1` (+0 params, +0 state bytes)."""
        gk_mod = gk_eff * g_bt
        if g_bt.ndim == 3:
            ge_mod = 1.0 - g_bt.unsqueeze(-1) * (1.0 - ge.unsqueeze(0).unsqueeze(0))
        else:
            ge_mod = 1.0 - g_bt.unsqueeze(-1) * (1.0 - ge.unsqueeze(0))
        return gk_mod, ge_mod

    @torch.no_grad()
    def build_decode_engine(
        self,
        batch_size: int = 1,
        max_ticks: Optional[int] = None,
        dtype: Optional[torch.dtype] = None,
        mode: str = "cuda_graph",
        hard_early_exit_thresh: Optional[float] = None,
        warmup_steps: int = 3,
    ):
        """Builds an R166-D fused sparse decode + CUDA Graph engine (`WeaveDecodeEngine`) for `forward_step`."""
        from weave.kernels.decode_engine import WeaveDecodeEngine

        return WeaveDecodeEngine(
            self,
            batch_size=batch_size,
            max_ticks=max_ticks,
            dtype=dtype,
            mode=mode,
            hard_early_exit_thresh=hard_early_exit_thresh,
            warmup_steps=warmup_steps,
        )

    @torch.no_grad()
    def forward_step(
        self,
        tok_t: torch.Tensor,
        state: Optional[Dict[str, torch.Tensor]] = None,
        sensory_override_t: Optional[torch.Tensor] = None,
        sensory_mask_t: Optional[torch.Tensor] = None,
        forced_max_ticks: Optional[int] = None,
        ablate_lateral_edges: bool = False,
        override_dtype: Optional[torch.dtype] = None,
        hard_early_exit_thresh: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        with self._maybe_bind_personal_capsule():
            if torch.is_grad_enabled():
                self._last_rb_valid_mask = None
            if override_dtype is not None and tok_t.is_cuda:
                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=(override_dtype if override_dtype != torch.float32 else torch.bfloat16),
                    enabled=(override_dtype != torch.float32),
                ):
                    return self._forward_step_impl(
                        tok_t, state=state, sensory_override_t=sensory_override_t,
                        sensory_mask_t=sensory_mask_t, forced_max_ticks=forced_max_ticks,
                        ablate_lateral_edges=ablate_lateral_edges, override_dtype=override_dtype,
                        hard_early_exit_thresh=hard_early_exit_thresh,
                    )
            return self._forward_step_impl(
                tok_t, state=state, sensory_override_t=sensory_override_t,
                sensory_mask_t=sensory_mask_t, forced_max_ticks=forced_max_ticks,
                ablate_lateral_edges=ablate_lateral_edges, override_dtype=override_dtype,
                hard_early_exit_thresh=hard_early_exit_thresh,
            )

    @torch.no_grad()
    def _forward_step_impl(
        self,
        tok_t: torch.Tensor,
        state: Optional[Dict[str, torch.Tensor]] = None,
        sensory_override_t: Optional[torch.Tensor] = None,
        sensory_mask_t: Optional[torch.Tensor] = None,
        forced_max_ticks: Optional[int] = None,
        ablate_lateral_edges: bool = False,
        override_dtype: Optional[torch.dtype] = None,
        hard_early_exit_thresh: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        """Exact `O(1)`-memory, `O(1)`-compute single-token incremental step (`< 1e-5` parity vs `forward_reference`).
        Accepts `tok_t` of shape `[B]` or `[B, 1]`; returns `(logits_t [B, V], updated_state, exp_ticks_t [B])`."""
        if tok_t.dim() == 2:
            assert tok_t.size(1) == 1, f"forward_step expects single token step [B] or [B, 1], got {tuple(tok_t.shape)}"
            tok_1d = tok_t[:, 0]
        else:
            tok_1d = tok_t
        bsz = int(tok_1d.size(0))
        cfg = self.cfg
        P, W, d = cfg.num_columns, cfg.nodes_per_layer, cfg.d_node
        D = cfg.n_districts
        P_d = P // D
        D_sym, D_int, H = cfg.d_sym, cfg.d_int, cfg.n_hub_heads
        Dh = cfg.d_hub // H
        K_e, D_sub = self.n_endo_heads, self.d_sub
        d_ca = cfg.col_align_dim

        amp_dt = (
            override_dtype
            if override_dtype is not None
            else (
                torch.bfloat16
                if (tok_1d.is_cuda and torch.is_autocast_enabled() and torch.cuda.get_device_capability(tok_1d.device)[0] >= 8)
                else (torch.float16 if (tok_1d.is_cuda and torch.is_autocast_enabled()) else torch.float32)
            )
        )
        if state is None:
            state = self.init_state(batch_size=bsz, device=tok_1d.device, dtype=amp_dt)
        if bool(getattr(self, "use_cortical_wave_cadence", False)):
            from weave.cortical_wave_cadence import forward_wave_step
            return forward_wave_step(
                self,
                tok_1d=tok_1d,
                state=state,
                sensory_override_t=sensory_override_t,
                sensory_mask_t=sensory_mask_t,
                forced_max_ticks=forced_max_ticks,
                ablate_lateral_edges=ablate_lateral_edges,
                amp_dt=amp_dt,
                hard_early_exit_thresh=hard_early_exit_thresh,
            )
        if bool(getattr(self, "use_hierarchical_slow_clock", False)):
            from weave.hierarchical_slow_clock import forward_slow_clock_step
            return forward_slow_clock_step(
                self,
                tok_1d=tok_1d,
                state=state,
                sensory_override_t=sensory_override_t,
                sensory_mask_t=sensory_mask_t,
                forced_max_ticks=forced_max_ticks,
                ablate_lateral_edges=ablate_lateral_edges,
                amp_dt=amp_dt,
                hard_early_exit_thresh=hard_early_exit_thresh,
            )

        # Causal `<|endoftext|>` document-boundary reset when previous token was `eos_token_id`
        if cfg.reset_state_on_eos:
            keep_b = (state["prev_tok"] != int(cfg.eos_token_id))
            keep_f = keep_b.float()
            u_prev = state["u_prev"].to(dtype=amp_dt) * keep_f.to(dtype=amp_dt).unsqueeze(-1)
            u_prev2 = state["u_prev2"].to(dtype=amp_dt) * keep_f.to(dtype=amp_dt).unsqueeze(-1)
            c_prev = state["c_state"] * keep_f.unsqueeze(-1)
            e_prev = state["e_state"] * keep_f.view(bsz, 1, 1)
            if self.use_cortical_cross_token_memory:
                cm_st = state["cort_mem"]
                cort_prev = cm_st * (keep_f.view(bsz, 1, 1, 1) if cm_st.dim() == 4 else keep_f.view(bsz, 1, 1))
            else:
                cort_prev = None
        else:
            keep_b = torch.ones((bsz,), device=tok_1d.device, dtype=torch.bool)
            u_prev = state["u_prev"].to(dtype=amp_dt)
            u_prev2 = state["u_prev2"].to(dtype=amp_dt)
            c_prev = state["c_state"]
            e_prev = state["e_state"]
            cort_prev = state["cort_mem"] if self.use_cortical_cross_token_memory else None

        x_raw = self.tok_emb(tok_1d).to(dtype=amp_dt)
        if sensory_override_t is not None and sensory_mask_t is not None:
            so = sensory_override_t[:, 0] if sensory_override_t.dim() == 3 else sensory_override_t
            sm = (sensory_mask_t[:, 0] if sensory_mask_t.dim() == 2 else sensory_mask_t).unsqueeze(-1).to(dtype=amp_dt)
            x_raw = x_raw * (1.0 - sm) + so.to(dtype=amp_dt) * sm

        u_cur = self.in_norm(x_raw.float()).to(dtype=amp_dt)
        x_in = x_raw + 0.35 * self.local_kinematics(torch.cat([u_cur, u_cur - u_prev, u_prev - u_prev2], dim=-1))
        state["u_prev2"] = u_prev.detach()
        state["u_prev"] = u_cur.detach()

        with torch.amp.autocast(device_type="cuda", enabled=False):
            xf = x_in.float()
            xr32 = x_raw.float()
            ter_t = self.grown_ter_ids[tok_1d]
            wt_t = F.normalize(self.grown_syn_w[tok_1d].float(), dim=-1, eps=1e-6)
            ax_t = self.cort_axon_coord[ter_t].float()
            s_base = F.normalize((ax_t * wt_t.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6)
            s_sub = F.normalize((s_base + 0.20 * self.sym_refine(xr32)).view(bsz, K_e, D_sub), dim=-1, eps=1e-6)
            s_seq = (s_sub / math.sqrt(float(K_e))).reshape(bsz, D_sym)

            use_hub_qkn = bool(getattr(cfg, "use_hub_qk_norm", False))
            wq_raw = self.hub_write_q(xf)
            if use_hub_qkn:
                wq_c = wq_raw - wq_raw.mean(dim=-1, keepdim=True)
                sk_raw = self.hub_slot_keys.float()
                sk_c = sk_raw - sk_raw.mean(dim=-1, keepdim=True)
                wq = F.normalize(wq_c, dim=-1, eps=1e-6)
                sk = F.normalize(sk_c, dim=-1, eps=1e-6)
                slot_temp = torch.exp(self.hub_slot_log_temp.float()).clamp(0.5, 16.0)
            else:
                wq = F.normalize(wq_raw, dim=-1)
                sk = F.normalize(self.hub_slot_keys.float(), dim=-1)
                slot_temp = torch.exp(self.hub_slot_log_temp.float()).clamp(0.5, 50.0)
            slot_scores = (wq @ sk.t()) * slot_temp
            if self.use_hub_sparse_threshold:
                w_slot = hub_sparse_threshold_weights(slot_scores, self.hub_write_theta)
            else:
                w_slot = F.softmax(slot_scores, dim=-1)
            if bool(getattr(self, "_capture_live_telemetry", False)):
                self._live_eval_hub_slot_probs = w_slot.detach().float().reshape(-1, w_slot.size(-1)).mean(dim=0)
            w_gate = torch.sigmoid(self.hub_write_gate(xf))
            if bool(getattr(self, "_use_hub_surprise_write", False)):
                ema_prev = state.get("hub_surp_ema")
                if ema_prev is None:
                    ema_prev = torch.zeros((bsz, 1), device=tok_1d.device, dtype=torch.float32)
                elif cfg.reset_state_on_eos:
                    ema_prev = ema_prev * keep_f.unsqueeze(-1)
                pred_xf = F.linear(c_prev, self.hub_surp_pred.weight.float())
                s_hub_raw = (xf - pred_xf).norm(dim=-1, keepdim=True) / (xf.norm(dim=-1, keepdim=True) + 1e-5)
                s_hub_ema = 0.5 * ema_prev + 0.5 * s_hub_raw
                state["hub_surp_ema"] = s_hub_ema.detach()
                s_hub_eff = torch.maximum(s_hub_raw, s_hub_ema)
                g_surp_hub = 0.15 + 0.85 * torch.sigmoid(self.hub_surp_alpha.float() * s_hub_eff + self.hub_surp_beta.float())
                w_gate = w_gate * g_surp_hub
            v_wr = self.hub_write_v(torch.cat([xr32, s_seq], dim=-1))
            q_rd_raw = self.hub_read_q(xf)
            q_an_raw = self.anchor_hub_q(xf)
            phi_w = math.pi * torch.tanh(self.phase_write_proj(xf))
            phi_r = math.pi * torch.tanh(self.phase_read_proj(xf))
            v_wr = apply_so2_phase_rotor(v_wr, torch.cos(phi_w), torch.sin(phi_w))
            q_rd = apply_so2_phase_rotor(q_rd_raw, torch.cos(phi_r), torch.sin(phi_r)).view(bsz, H, 1, Dh)
            q_an = apply_so2_phase_rotor(q_an_raw, torch.cos(phi_r), torch.sin(phi_r)).view(bsz, H, 1, Dh)
            if use_hub_qkn:
                q_rd = F.rms_norm(q_rd, (Dh,), eps=1e-6)
                q_an = F.rms_norm(q_an, (Dh,), eps=1e-6)
            v_write = torch.cat([v_wr, s_seq], dim=-1)

            if cfg.reset_state_on_eos:
                is_eos = (tok_1d == int(cfg.eos_token_id)).unsqueeze(-1)
                w_slot = torch.where(is_eos, torch.ones_like(w_slot), w_slot)
                w_gate = torch.where(is_eos, torch.ones_like(w_gate), w_gate)
                v_write = torch.where(is_eos, torch.zeros_like(v_write), v_write)

            # 1. Pre-write Spatial Hub Read (`O(1)`)
            H_prev = (state["hub_state"] * keep_f.view(bsz, 1, 1)) if cfg.reset_state_on_eos else state["hub_state"]  # [B, M_hub, 2*d_hub + D_sym]
            scale_h = 1.0 / math.sqrt(float(Dh))
            kv_pre = H_prev[:, :, : 2 * cfg.d_hub].view(bsz, cfg.m_hub, 2, H, Dh)
            k_pre = kv_pre[:, :, 0].permute(0, 2, 1, 3)  # [B, H, M_hub, Dh]
            v_pre = kv_pre[:, :, 1].permute(0, 2, 1, 3)
            if amp_dt != torch.float32:
                k_pre = k_pre.to(dtype=amp_dt).float()
                v_pre = v_pre.to(dtype=amp_dt).float()
            pre_scores = torch.matmul(q_rd, k_pre.transpose(-1, -2)) * scale_h
            if self.use_hub_sparse_threshold:
                att_pre = hub_sparse_threshold_weights(pre_scores, self.hub_read_theta)
            else:
                att_pre = F.softmax(pre_scores, dim=-1)
            hub_read_raw = torch.matmul(att_pre, v_pre).reshape(bsz, cfg.d_hub)
            hub_read = apply_so2_phase_rotor(hub_read_raw, torch.cos(phi_r), -torch.sin(phi_r))
            if self.use_hub_headwise_gate and self.hub_head_gate is not None:
                g_hub = 2.0 * torch.sigmoid(F.linear(xf, self.hub_head_gate.weight.float(), self.hub_head_gate.bias.float()))
                hub_read = (hub_read.view(bsz, H, Dh) * g_hub.unsqueeze(-1)).reshape(bsz, cfg.d_hub)

            # 2. Spatial Hub Slot Update + Inclusive Anchor Read (`O(1)`)
            hub_k_w_eff = self.hub_k_proj.weight.float()
            if use_hub_qkn:
                hub_k_w_eff = F.rms_norm(hub_k_w_eff, (hub_k_w_eff.size(-1),), eps=1e-6)
            kv_proj = F.linear(
                v_write[:, : cfg.d_hub],
                torch.cat([hub_k_w_eff, self.hub_v_proj.weight.float()], dim=0),
            )
            payload = torch.cat([kv_proj, v_write[:, cfg.d_hub :]], dim=-1)
            if amp_dt != torch.float32:
                payload = payload.to(dtype=amp_dt).float()
            alpha = (w_gate * w_slot).clamp(min=0.0, max=1.0 - 1.0e-6).unsqueeze(-1)
            H_inc = (1.0 - alpha) * H_prev + alpha * payload.unsqueeze(1)
            state["hub_state"] = H_inc.detach()

            k_inc = H_inc[:, :, : cfg.d_hub].view(bsz, cfg.m_hub, H, Dh).permute(0, 2, 1, 3)
            inc_scores = torch.matmul(q_an, k_inc.transpose(-1, -2)) * scale_h
            if self.use_hub_sparse_threshold:
                att_inc = hub_sparse_threshold_weights(inc_scores, self.hub_anchor_theta).squeeze(2)  # [B, H, M_hub]
            else:
                att_inc = F.softmax(inc_scores, dim=-1).squeeze(2)  # [B, H, M_hub]
            sym_mat = H_inc[:, :, 2 * cfg.d_hub :]
            if amp_dt != torch.float32:
                sym_heads = torch.bmm(att_inc.to(amp_dt), sym_mat.to(amp_dt)).float()
            else:
                sym_heads = torch.bmm(att_inc, sym_mat)

            # 3. Charge Integrator Update (`O(1)`)
            int_f = torch.sigmoid(self.int_forget(xf))
            int_u = torch.sigmoid(self.int_input_g(xf)) * torch.tanh(self.int_u(xf))
            c_cur = int_f * c_prev + int_u
            state["c_state"] = c_cur.detach()

        h_ctx_step = 0.5 * self.hub_to_ctx(hub_read.to(dtype=amp_dt))
        x_ctx = x_in + h_ctx_step
        with torch.amp.autocast(device_type="cuda", enabled=False):
            xc32 = x_ctx.float()
            B_cur: Optional[torch.Tensor] = None
            if not self.use_bt_two_stage_deep_write:
                gk_eff, bt, ge, dec, v_sub_opt = self._compute_endo_gates_and_v(xc32, s_sub)
                k_sub = self._compute_bt_contextual_key(xc32, s_sub)
                v_sub = v_sub_opt if v_sub_opt is not None else s_sub
                if bool(getattr(self, "_use_bt_surprise_write", False)):
                    g_bt = self._compute_bt_surprise_gate(hub_read, v_sub, ndim_bt=bt.ndim)
                    bt = bt * g_bt
                    if bool(getattr(self, "use_surprise_gated_key_elig", False)):
                        gk_eff, ge = self._apply_bt_key_elig_surprise_gate(gk_eff, ge, g_bt)

                # 4. Multi-Timescale Endomorphic `B_t` & Eligibility `e_t` Update (`O(1)`)
                ge_step = ge if ge.ndim == 3 else ge.unsqueeze(0)
                e_inc = ((1.0 - gk_eff.unsqueeze(-1)) * ge_step) * e_prev + gk_eff.unsqueeze(-1) * k_sub
                e_len = e_prev.norm(dim=-1, keepdim=True)
                e_norm = e_prev / e_len.clamp(min=1e-5)
                bt_eff = bt * (e_len.squeeze(-1) > 1e-4).float()
                gb = (1.0 - dec.unsqueeze(0) * bt).clamp(0.92, 1.0)
                if cfg.reset_state_on_eos:
                    gb = torch.where(keep_b.unsqueeze(-1), gb, torch.full_like(gb, 1.0e-6))
                B_dec = gb.view(bsz, K_e, 1, 1) * state["B_state"]
                pred_b = torch.matmul(B_dec, e_norm.unsqueeze(-1)).squeeze(-1)
                err_b = (v_sub - pred_b) * bt_eff.unsqueeze(-1)
                B_cur = B_dec + err_b.unsqueeze(-1) * e_norm.unsqueeze(-2)
                state["e_state"] = e_inc.detach()
                state["B_state"] = B_cur.detach()
                e_flat = F.normalize(e_inc.reshape(bsz, K_e * D_sub), dim=-1, eps=1e-5)
            else:
                e_flat = torch.zeros((bsz, K_e * D_sub), device=tok_1d.device, dtype=torch.float32)

            hw = F.softmax(self.anchor_head_w(xc32), dim=-1).unsqueeze(-1)
            sym_hub = (sym_heads * hw).sum(dim=1).reshape(bsz, D_sym)
            q_dir_step = xf if self.use_clean_bt_query else xc32
            sym_dir = F.normalize(self.anchor_direct_q(q_dir_step), dim=-1, eps=1e-5)
            p_sub = self._compute_anchor_p_sub(xc32, sym_hub, e_flat, sym_dir)
            q_bt = p_sub
            z_sub = c_cur

        x_s = x_ctx.reshape(bsz, cfg.d_embed)
        ctx_s = torch.cat([x_s, z_sub.to(dtype=amp_dt)], dim=-1)
        ctx32_s = ctx_s.float()

        h_l0 = self.l0_in(ctx_s).view(bsz, W, d).permute(1, 0, 2)
        h_base = (self.bg_low(ctx_s) @ self.bg_high.to(dtype=amp_dt)).view(bsz, P, d).permute(1, 0, 2)
        h_sub = _AddL0PrefixFn.apply(h_base, h_l0)

        if self.use_sensorimotor_mirror_territory:
            mir_drive = (torch.tanh(self.mirror_in_proj(x_s).float()) * torch.tanh(self.mirror_gain)).to(dtype=amp_dt)
            h_mpd0 = h_sub.permute(1, 0, 2).contiguous().view(bsz, P * d)
            h_mpd0.scatter_add_(1, ter_t, mir_drive)
            h_sub = h_mpd0.view(bsz, P, d).permute(1, 0, 2).contiguous()

        h_tick0_vres: Optional[torch.Tensor] = h_sub if (self.use_tick0_cortical_vres and self.tick0_vres_alpha is not None) else None
        vres_col_scale: Optional[torch.Tensor] = self._compute_tick0_vres_col_scale(amp_dt)

        g_tok_cm: Optional[torch.Tensor] = None
        lam_p_cm: Optional[torch.Tensor] = None
        f_cort_cm: Optional[torch.Tensor] = None
        g_scale_cm: Optional[torch.Tensor] = None
        if self.use_cortical_cross_token_memory and cort_prev is not None:
            with torch.amp.autocast(device_type="cuda", enabled=False):
                g_tok_cm = torch.sigmoid(self.cort_mem_gate(xf)).unsqueeze(-1)            # [B, P, 1]
                lam_p_cm = torch.sigmoid(self.cort_mem_decay_logit).unsqueeze(0)          # [1, P, d_cm]
                f_cort_cm, g_scale_cm = self._compute_cort_mem_gates(g_tok_cm, lam_p_cm)
                if not self.use_inter_tick_cort_mem:
                    h0_f = h_sub.float()
                    w_drive = torch.bmm(h0_f, self.cort_mem_write.float()).permute(1, 0, 2)  # [B, P, d_cm]
                    m_pmd = cort_prev.permute(1, 0, 2).contiguous()
                    dend_carry = torch.bmm(m_pmd, self.cort_mem_read.float()).to(dtype=amp_dt)
                    u_cort = g_scale_cm * torch.tanh(w_drive)
                    state["cort_mem"] = (f_cort_cm * cort_prev + u_cort).detach()
                    h_sub = h_sub + dend_carry

        state["prev_tok"] = tok_1d.detach().clone()

        col_align_dt = self.col_align.to(dtype=amp_dt)
        edge_w_dt, edge_b_dt = self.edge_router_w.to(dtype=amp_dt), self.edge_router_b.to(dtype=amp_dt)
        gru_w_dt, gru_b_dt = self.gru_w.to(dtype=amp_dt), self.gru_b.to(dtype=amp_dt)
        mlp_gu_dt, mlp_down_dt = self.effective_mlp_weights(amp_dt)
        vg_max = float(getattr(cfg, "voltage_gain_max", 20.0))
        w_grown_scaled = self.grown_syn_w.float() * self.grown_voltage_gain.float().clamp(0.5, vg_max)
        rbias_f = self.resting_bias.float().unsqueeze(0)
        use_vec_ter_step = (bsz * cfg.vocab_size <= 16384)

        n_ticks = forced_max_ticks if forced_max_ticks is not None else cfg.max_ticks
        if self.use_cortical_cross_token_memory and self.use_inter_tick_cort_mem and cort_prev is not None:
            need_slots = max(1, n_ticks - 1)
            if cort_prev.dim() == 3:
                cort_prev = cort_prev.unsqueeze(1)
            if cort_prev.size(1) < need_slots:
                pad_s = torch.zeros(
                    (bsz, need_slots - cort_prev.size(1), P, self.d_cort_mem),
                    device=cort_prev.device, dtype=cort_prev.dtype,
                )
                cort_prev = torch.cat([cort_prev, pad_s], dim=1)
            new_cort_slots = cort_prev.clone()
        else:
            new_cort_slots = None
        rem_p = torch.ones((bsz,), device=tok_1d.device, dtype=torch.float32)
        exp_t_s = torch.zeros((bsz,), device=tok_1d.device, dtype=torch.float32)
        volt_s = torch.zeros((bsz, cfg.vocab_size), device=tok_1d.device, dtype=torch.float32)
        next_normed_dist: Optional[torch.Tensor] = None
        ti_a_prev_step: Optional[torch.Tensor] = None
        ti_flux_prev_step: Optional[torch.Tensor] = None

        for tick in range(n_ticks):
            exp_t_s = exp_t_s + rem_p
            if self.use_normed_dist_feat:
                if next_normed_dist is not None:
                    dist_feat = next_normed_dist
                else:
                    h_n0 = safe_rms_norm_3d(h_sub, self.norm_w).to(dtype=amp_dt)
                    dist_feat = torch.bmm(h_n0, col_align_dt).view(D, P_d, bsz, d_ca).mean(dim=1).permute(1, 0, 2).reshape(bsz, D * d_ca)
            else:
                dist_feat = torch.bmm(h_sub, col_align_dt).view(D, P_d, bsz, d_ca).mean(dim=1).permute(1, 0, 2).reshape(bsz, D * d_ca)

            h_ctrl = self.aligned_ctrl_proj(dist_feat).float()
            ctrl32 = torch.cat([h_ctrl, ctx32_s, p_sub, z_sub], dim=-1)

            if self.use_predictive_residual_backflow:
                pred_x = self.topdown_ctx_pred(dist_feat.detach()).detach()
                err_vec = x_s - pred_x
                err_energy = err_vec.float().pow(2).mean(dim=-1).add(1e-8).sqrt()
            else:
                err_vec = None
                err_energy = torch.zeros((bsz,), device=tok_1d.device, dtype=torch.float32)

            with torch.amp.autocast(device_type="cuda", enabled=False):
                if self.use_bt_two_stage_deep_write and tick == 0:
                    raw_hop = torch.zeros_like(p_sub)
                else:
                    q_cur = self._compute_bt_query(q_bt, p_sub, tick, h_ctrl=h_ctrl)
                    assert B_cur is not None
                    raw_hop = torch.matmul(B_cur, q_cur.view(bsz, K_e, D_sub, 1)).squeeze(-1).reshape(bsz, D_sym)
                p_sub = self._compute_bt_hop_update(raw_hop, p_sub, ctrl32)
                z_sub = z_sub - self.charge_step(ctrl32)
                ax_T = F.normalize(self.cort_axon_coord.float(), dim=-1, eps=1e-6).t().to(dtype=amp_dt)
                raw_axon = (p_sub.to(dtype=amp_dt) @ ax_T).view(bsz, P, d)
                raw_dist_step = self.district_router(ctrl32)
                if self._active_ti_axon_wake:
                    e_axon = raw_axon.float().view(bsz, D, P_d, d).pow(2).mean(dim=(2, 3)).add(1e-8).sqrt()
                    e_axon_c = e_axon - e_axon.mean(dim=-1, keepdim=True)
                    if raw_dist_step.size(-1) > D:
                        raw_dist_step = torch.cat(
                            [raw_dist_step[:, :D] + self.ti_axon_wake_alpha.float() * e_axon_c, raw_dist_step[:, D:]],
                            dim=-1,
                        )
                    else:
                        raw_dist_step = raw_dist_step + self.ti_axon_wake_alpha.float() * e_axon_c
                ti_reflex_z_step: Optional[torch.Tensor] = None
                if self._active_ti_err_stats:
                    err_z = (
                        (err_energy - self.ti_err_ema_mean.float())
                        / self.ti_err_ema_var.float().clamp(min=1e-4).sqrt()
                    ).clamp(-4.0, 4.0)
                    if self._active_ti_err_ignite:
                        raw_dist_step = raw_dist_step + self.ti_err_ignite_alpha.float() * err_z.unsqueeze(-1)
                    if self._active_ti_reflex:
                        rz_step = self._compute_ti_reflex_pulse(err_z, ti_a_prev_step)
                        if self._active_ti_norm_reflex:
                            ti_reflex_z_step = rz_step
                        else:
                            raw_dist_step = raw_dist_step + float(self.ti_reflex_gain) * rz_step
                ti_flux_z_step: Optional[torch.Tensor] = None
                if self._active_ti_flux_reflex and tick >= 1 and ti_flux_prev_step is not None:
                    ti_flux_z_step = (
                        (ti_flux_prev_step - self.ti_flux_ema_mean.float())
                        / self.ti_flux_ema_var.float().add(1e-4).sqrt()
                    ).clamp(-3.0, 3.0)
                ti_mask_step: Optional[torch.Tensor] = None
                ti_gates_step: Optional[torch.Tensor] = None
                if self.use_threshold_ignition:
                    ti_mask_step, ti_gates_step, ti_a_prev_step, _ = self._compute_threshold_ignition_routing(
                        raw_dist_step, ti_a_prev_step, record_homeo=False, allow_auto_calibrate=False,
                        reflex_z=ti_reflex_z_step, flux_z=ti_flux_z_step,
                    )
                    dist_scores = raw_dist_step
                else:
                    dist_scores = self.apply_homeostatic_districts(raw_dist_step)

            if self.use_predictive_residual_backflow:
                l0_re = (
                    self.ptr_to_l0(torch.cat([p_sub, z_sub], dim=-1).to(dtype=amp_dt))
                    + torch.tanh(self.err_gain).to(dtype=amp_dt) * self.err_inject_l0(err_vec)
                ).view(bsz, W, d).permute(1, 0, 2)
            else:
                l0_re = self.ptr_to_l0(torch.cat([p_sub, z_sub], dim=-1).to(dtype=amp_dt)).view(bsz, W, d).permute(1, 0, 2)

            h_axon = (torch.tanh(self.axon_reinject_gain).to(dtype=amp_dt) * raw_axon).permute(1, 0, 2)
            h_in_tick = (
                (h_sub + vres_col_scale * h_tick0_vres)
                if (tick >= 1 and h_tick0_vres is not None and vres_col_scale is not None)
                else h_sub
            )
            h_pre = _AddL0PrefixFn.apply(h_in_tick + h_axon, l0_re)

            _ti_kw_step = (
                {"active_mask": ti_mask_step, "active_gates": ti_gates_step}
                if self.use_threshold_ignition
                else {}
            )
            h_sub, _ = cortical_step_with_dendritic_and_hebbian(
                h_pre, dist_scores, self.in_nbrs, self.norm_w, edge_w_dt, edge_b_dt,
                gru_w_dt, gru_b_dt, self.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
                dend_u=self.dend_u, dend_v=self.dend_v, dend_gamma=self.dend_gamma,
                n_districts=D, k_active_districts=cfg.k_active_districts,
                symmetric_dendritic=True,
                ablate_lateral_edges=ablate_lateral_edges,
                **_ti_kw_step,
            )

            h_fin_n = safe_rms_norm_3d(h_sub, self.norm_w)
            dist_fin_3d = torch.bmm(h_fin_n, col_align_dt).view(D, P_d, bsz, d_ca).mean(dim=1)
            dist_fin = dist_fin_3d.permute(1, 0, 2).reshape(bsz, D * d_ca)
            flux_t = (
                (dist_fin.detach().float() - dist_feat.detach().float()).pow(2).mean(dim=-1).sqrt()
                if (self.flux_halt_drive is not None or self._active_ti_flux_reflex)
                else 0.0
            )
            if self._active_ti_flux_reflex and torch.is_tensor(flux_t):
                ti_flux_prev_step = flux_t
            next_normed_dist = dist_fin

            h_mpd = h_fin_n.permute(1, 0, 2).reshape(bsz, P * d)
            if use_vec_ter_step:
                v_grown = (h_mpd.float()[:, self.grown_ter_ids] * w_grown_scaled.unsqueeze(0)).sum(dim=-1)
            else:
                v_grown = torch.zeros((bsz, cfg.vocab_size), device=tok_1d.device, dtype=torch.float32)
                for ki in range(self.k_grown):
                    v_grown = v_grown + h_mpd[:, self.grown_ter_ids[:, ki]].float() * w_grown_scaled[:, ki].unsqueeze(0)
            v_tick = v_grown + rbias_f

            with torch.amp.autocast(device_type="cuda", enabled=False):
                if bool(getattr(cfg, "use_epistemic_homeo_skimming", False)):
                    if tick == n_ticks - 1:
                        qt = torch.ones_like(rem_p)
                    else:
                        sc_step = float(getattr(cfg, "logit_reversal_softcap", 0.0))
                        v_eff_s = (sc_step * torch.tanh(v_tick / sc_step)) if sc_step > 0.0 else v_tick
                        lse_s = torch.logsumexp(v_eff_s.detach(), dim=-1)
                        t2_vals, t2_idx = torch.topk(v_eff_s.detach(), k=2, dim=-1)
                        vg1_s = v_grown.detach().gather(1, t2_idx[:, :1]).squeeze(1)
                        qt = self.compute_epistemic_homeo_qt(
                            lse_s, t2_vals[:, 0], t2_vals[:, 1], vg1_s, err_energy, flux_t, tick
                        )
                else:
                    top2 = torch.topk(v_tick, k=2, dim=-1).values
                    ch_mod = self.charge_halt_proj(z_sub).squeeze(-1)
                    flux_term = (0.25 * F.softplus(self.flux_halt_drive.float()) * flux_t) if self.flux_halt_drive is not None else 0.0
                    if self.use_divisive_prob_halting:
                        lse_det = torch.logsumexp(v_tick, dim=-1).detach()
                        v1_p = torch.exp((top2[:, 0] - lse_det).clamp(max=0.0))
                        v2_p = torch.exp((top2[:, 1] - lse_det).clamp(max=0.0))
                        gap_phys = v1_p - v2_p
                        err_term = 0.16 * F.softplus(self.err_halt_drive) * err_energy if self.use_predictive_residual_backflow else 0.0
                        theta_eff = cfg.halt_theta_min + torch.sigmoid(self.fire_theta) * cfg.halt_theta_span + err_term + flux_term
                        beta = self.fire_beta.clamp(1.2, 10.0)
                        qt_raw = torch.sigmoid(6.0 * beta * (gap_phys - theta_eff) + 0.20 * ch_mod)
                    else:
                        v1_p = torch.tanh(top2[:, 0] / self.e_max_reversal)
                        v2_p = torch.tanh(top2[:, 1] / self.e_max_reversal)
                        gap_phys = v1_p - v2_p
                        err_term = 0.30 * F.softplus(self.err_halt_drive) * err_energy if self.use_predictive_residual_backflow else 0.0
                        theta_eff = torch.sigmoid(self.fire_theta) * 0.55 + err_term + flux_term
                        beta = self.fire_beta.clamp(0.6, 8.0)
                        qt_raw = torch.sigmoid(4.0 * beta * (gap_phys - theta_eff) + 0.25 * ch_mod)

                    qt = torch.ones_like(rem_p) if (tick == n_ticks - 1) else qt_raw
                early_break_step = False
                if hard_early_exit_thresh is not None and float(hard_early_exit_thresh) > 0.0 and tick < n_ticks - 1:
                    thr_ee = float(hard_early_exit_thresh)
                    cum_halt = 1.0 - rem_p * (1.0 - qt)
                    halt_now = (qt >= thr_ee) | (cum_halt >= thr_ee)
                    qt = torch.where(halt_now, torch.ones_like(qt), qt)
                    if not (tok_1d.is_cuda and torch.cuda.is_current_stream_capturing()):
                        if bsz == 1:
                            early_break_step = bool(halt_now[0].item())
                        else:
                            early_break_step = bool((rem_p * (1.0 - qt) <= 1.0e-6).all().item())
                ph = rem_p * qt
                volt_s = volt_s + v_tick * ph.unsqueeze(1)
                rem_p = rem_p * (1.0 - qt)
                if self.use_bt_two_stage_deep_write and tick == 0:
                    dist_post0 = (
                        dist_fin
                        if self.use_normed_dist_feat
                        else torch.bmm(h_sub, col_align_dt).view(D, P_d, bsz, d_ca).mean(dim=1).permute(1, 0, 2).reshape(bsz, D * d_ca)
                    )
                    h_ctrl_0 = F.linear(dist_post0, self.aligned_ctrl_proj.weight.to(dtype=dist_post0.dtype)).float()
                    deep_ctx = self._compute_bt_deep_ctx(xc32, h_ctrl_0)
                    gk_eff, bt, ge, dec, v_sub_opt = self._compute_endo_gates_and_v(deep_ctx, s_sub)
                    ge = self._apply_bt_deep_dyn_ge(ge, h_ctrl_0, bsz)
                    k_sub = self._compute_bt_contextual_key(deep_ctx, s_sub)
                    v_sub = v_sub_opt if v_sub_opt is not None else s_sub
                    if bool(getattr(self, "_use_bt_surprise_write", False)):
                        g_bt = self._compute_bt_surprise_gate(hub_read, v_sub, ndim_bt=bt.ndim)
                        bt = bt * g_bt
                    if self.bt_memory_mode == "deltaproduct_nh2":
                        from weave.v4_memory_ops import deltaproduct_nh2_step
                        assert self.dp_k2_proj is not None and self.dp_bt2_gate is not None
                        k2 = self.dp_k2_proj(deep_ctx).view(bsz, K_e, D_sub)
                        bt2 = 1.8 * torch.sigmoid(self.dp_bt2_gate(deep_ctx))
                        B_cur, e_inc, e_flat = deltaproduct_nh2_step(
                            state["B_state"], e_prev, k_sub, k2, gk_eff, bt, bt2, ge, dec, v_sub,
                            keep_b=keep_b if cfg.reset_state_on_eos else None,
                        )
                        state["e_state"] = e_inc.detach()
                        state["B_state"] = B_cur.detach()
                    else:
                        ge_step = ge if ge.ndim == 3 else ge.unsqueeze(0)
                        e_inc = ((1.0 - gk_eff.unsqueeze(-1)) * ge_step) * e_prev + gk_eff.unsqueeze(-1) * k_sub
                        e_len = e_prev.norm(dim=-1, keepdim=True)
                        e_norm = e_prev / e_len.clamp(min=1e-5)
                        bt_eff = bt * (e_len.squeeze(-1) > 1e-4).float()
                        gb = (1.0 - dec.unsqueeze(0) * bt).clamp(0.92, 1.0)
                        if cfg.reset_state_on_eos:
                            gb = torch.where(keep_b.unsqueeze(-1), gb, torch.full_like(gb, 1.0e-6))
                        B_dec = gb.view(bsz, K_e, 1, 1) * state["B_state"]
                        pred_b = torch.matmul(B_dec, e_norm.unsqueeze(-1)).squeeze(-1)
                        err_b = (v_sub - pred_b) * bt_eff.unsqueeze(-1)
                        B_cur = B_dec + err_b.unsqueeze(-1) * e_norm.unsqueeze(-2)
                        state["e_state"] = e_inc.detach()
                        state["B_state"] = B_cur.detach()
                        e_flat = F.normalize(e_inc.reshape(bsz, K_e * D_sub), dim=-1, eps=1e-5)
                    p_sub = self._compute_anchor_p_sub(xc32, sym_hub, e_flat, sym_dir)
                    q_bt = p_sub
                if early_break_step and not self.use_inter_tick_cort_mem:
                    break

            # R125 Inter-Tick Cross-Token Cortical Memory: carry Tick-k emergent semantics -> next token's Tick-(k+1)!
            if (
                self.use_cortical_cross_token_memory
                and self.use_inter_tick_cort_mem
                and (tick < n_ticks - 1)
                and new_cort_slots is not None
                and g_tok_cm is not None
                and lam_p_cm is not None
                and f_cort_cm is not None
            ):
                with torch.amp.autocast(device_type="cuda", enabled=False):
                    hk_f = h_sub.float()
                    w_drive = torch.bmm(hk_f, self.cort_mem_write.float()).permute(1, 0, 2)  # [B, P, d_cm]
                    m_prev_k = cort_prev[:, tick]                                             # [B, P, d_cm]
                    m_pmd = m_prev_k.permute(1, 0, 2).contiguous()
                    dend_carry = torch.bmm(m_pmd, self.cort_mem_read.float()).to(dtype=amp_dt)
                    u_cort = ((1.0 - lam_p_cm) * g_tok_cm) * torch.tanh(w_drive)
                    new_cort_slots[:, tick] = (f_cort_cm * m_prev_k + u_cort).detach()
                h_sub = h_sub + dend_carry
                next_normed_dist = None

        if new_cort_slots is not None:
            state["cort_mem"] = new_cort_slots.detach()

        sc_cap = float(getattr(cfg, "logit_reversal_softcap", 0.0))
        if sc_cap > 0.0:
            volt_s = sc_cap * torch.tanh(volt_s / sc_cap)
        if bool(getattr(self, "_capture_step_burst_ctx", False)):
            self._last_step_burst_ctx = (h_sub, p_sub, z_sub, u_cur, u_prev, h_ctx_step, amp_dt)

        return volt_s, state, exp_t_s

    # ==========================================================================
    # 3B. R131 Pure-Blood Zero-Extra-Matrix Multi-Pulse Cortical Continuation
    # ==========================================================================
    def _run_post_spike_pulse_step(
        self,
        h_prev: torch.Tensor,          # [P, M, d]
        p_prev: torch.Tensor,          # [M, D_sym]
        z_prev: torch.Tensor,          # [M, D_int]
        spike_tok: torch.Tensor,       # [M] int64 (detached argmax of previous pulse — ZERO target leakage!)
        u_prev1: torch.Tensor,         # [M, d_embed]
        u_prev2: torch.Tensor,         # [M, d_embed]
        h_ctx_flat: torch.Tensor,      # [M, d_embed]
        amp_dt: torch.dtype,
        use_turbo_tick: bool = False,
        compute_logits: bool = True,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Single post-spike cortical wave continuation tick (`+0` extra `[d, V]` matrices, `+0` extra params).
        Returns `(volt_next [M, V], h_next [P, M, d], p_next [M, D_sym], z_next [M, D_int], u_spk [M, d_embed], h_fin_pmd_or_None)`."""
        cfg = self.cfg
        P, W, d = cfg.num_columns, cfg.nodes_per_layer, cfg.d_node
        D, P_d, d_ca = cfg.n_districts, P // cfg.n_districts, cfg.col_align_dim
        K_e, D_sub, D_sym = self.n_endo_heads, self.d_sub, cfg.d_sym
        m_tok = int(spike_tok.numel())

        x_spk = self.tok_emb(spike_tok).to(dtype=amp_dt)
        u_spk = self.in_norm(x_spk.float()).to(dtype=amp_dt)
        x_in_b = x_spk + 0.35 * self.local_kinematics(torch.cat([u_spk, u_spk - u_prev1, u_prev1 - u_prev2], dim=-1))
        x_ctx_b = x_in_b + h_ctx_flat
        ctx_b = torch.cat([x_ctx_b, z_prev.to(dtype=amp_dt)], dim=-1)

        col_align_dt = self.col_align.to(dtype=amp_dt)
        h_n0 = safe_rms_norm_3d(h_prev, self.norm_w).to(dtype=amp_dt)
        dist_feat = torch.bmm(h_n0, col_align_dt).view(D, P_d, m_tok, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_tok, D * d_ca)
        h_ctrl = self.aligned_ctrl_proj(dist_feat).float()
        ctrl32 = torch.cat([h_ctrl, ctx_b.float(), p_prev, z_prev], dim=-1)
        err_energy_sp: Optional[torch.Tensor] = None
        if self._active_ti_err_stats:
            pred_x_sp = self.topdown_ctx_pred(dist_feat.detach()).detach()
            err_energy_sp = (x_ctx_b - pred_x_sp).float().pow(2).mean(dim=-1).add(1e-8).sqrt()

        raw_axon_sp: Optional[torch.Tensor] = None
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ter_s = self.grown_ter_ids[spike_tok]
            wt_s = F.normalize(self.grown_syn_w[spike_tok].float(), dim=-1, eps=1e-6)
            ax_s = self.cort_axon_coord[ter_s].float()
            s_base = F.normalize((ax_s * wt_s.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6)
            s_sub = F.normalize((s_base + 0.20 * self.sym_refine(x_spk.float())).view(m_tok, K_e, D_sub), dim=-1, eps=1e-6)
            s_spk = (s_sub / math.sqrt(float(K_e))).reshape(m_tok, D_sym)
            p_next = F.normalize(0.55 * p_prev + 0.45 * s_spk + 0.15 * self.ptr_residual(ctrl32), dim=-1, eps=1e-5)
            z_next = z_prev - self.charge_step(ctrl32)
            raw_dist_sp = self.district_router(ctrl32)
            if self._active_ti_axon_wake:
                ax_T_sp = F.normalize(self.cort_axon_coord.float(), dim=-1, eps=1e-6).t().to(dtype=amp_dt)
                raw_axon_sp = (p_next.to(dtype=amp_dt) @ ax_T_sp).view(m_tok, P, d)
                e_axon_sp = raw_axon_sp.float().view(m_tok, D, P_d, d).pow(2).mean(dim=(2, 3)).add(1e-8).sqrt()
                e_axon_spc = e_axon_sp - e_axon_sp.mean(dim=-1, keepdim=True)
                if raw_dist_sp.size(-1) > D:
                    raw_dist_sp = torch.cat(
                        [raw_dist_sp[:, :D] + self.ti_axon_wake_alpha.float() * e_axon_spc, raw_dist_sp[:, D:]],
                        dim=-1,
                    )
                else:
                    raw_dist_sp = raw_dist_sp + self.ti_axon_wake_alpha.float() * e_axon_spc
            ti_reflex_z_sp: Optional[torch.Tensor] = None
            if self._active_ti_err_stats and err_energy_sp is not None:
                err_z_sp = (
                    (err_energy_sp - self.ti_err_ema_mean.float())
                    / self.ti_err_ema_var.float().clamp(min=1e-4).sqrt()
                ).clamp(-4.0, 4.0)
                if self._active_ti_err_ignite:
                    raw_dist_sp = raw_dist_sp + self.ti_err_ignite_alpha.float() * err_z_sp.unsqueeze(-1)
                if self._active_ti_reflex:
                    rz_sp = self._compute_ti_reflex_pulse(err_z_sp, None)
                    if self._active_ti_norm_reflex:
                        ti_reflex_z_sp = rz_sp
                    else:
                        raw_dist_sp = raw_dist_sp + float(self.ti_reflex_gain) * rz_sp
            ti_mask_sp: Optional[torch.Tensor] = None
            ti_gates_sp: Optional[torch.Tensor] = None
            top_d_sp: Optional[torch.Tensor] = None
            top_gates_sp: Optional[torch.Tensor] = None
            n_dist_sp: Optional[int] = None
            if self.use_threshold_ignition:
                ti_mask_sp, ti_gates_sp, _, _ = self._compute_threshold_ignition_routing(
                    raw_dist_sp, None, record_homeo=False, allow_auto_calibrate=False, reflex_z=ti_reflex_z_sp
                )
                d_ar_sp = self._ti_d_arange.to(device=h_prev.device).unsqueeze(0).expand(m_tok, D)
                top_d_sp = torch.where(ti_mask_sp, d_ar_sp, torch.full_like(d_ar_sp, -1))
                top_gates_sp = ti_gates_sp.to(dtype=amp_dt)
                n_dist_sp = -1
                dist_scores = raw_dist_sp
            else:
                dist_scores = raw_dist_sp + self.homeo_bias.float().unsqueeze(0)

        l0_re_mwd = (
            0.50 * self.l0_in(ctx_b)
            + self.ptr_to_l0(torch.cat([p_next, z_next], dim=-1).to(dtype=amp_dt))
        ).view(m_tok, W, d)

        edge_w_dt = self.edge_router_w.to(dtype=amp_dt)
        edge_b_dt = self.edge_router_b.to(dtype=amp_dt)
        gru_w_dt = self.gru_w.to(dtype=amp_dt)
        gru_b_dt = self.gru_b.to(dtype=amp_dt)
        mlp_gu_dt, mlp_down_dt = self.effective_mlp_weights(amp_dt)
        vg_max = float(getattr(cfg, "voltage_gain_max", 20.0))
        w_grown_scaled = self.grown_syn_w.float() * self.grown_voltage_gain.float().clamp(0.5, vg_max)
        rbias_f = self.resting_bias.float().unsqueeze(0)
        sc_cap = float(getattr(cfg, "logit_reversal_softcap", 0.0))

        h_fin_pmd: Optional[torch.Tensor] = None
        if use_turbo_tick and h_prev.is_cuda:
            from weave.weave_ops_r117_turbo import _r117_v5_fused_tick
            axon_g = torch.tanh(self.axon_reinject_gain).to(dtype=amp_dt)
            ax_norm = F.normalize(self.cort_axon_coord.float(), dim=-1, eps=1e-6).to(dtype=amp_dt)
            axon_P_dt = ax_norm.view(P, d, D_sym).permute(0, 2, 1).contiguous()
            h_next, h_fin_pmd = _r117_v5_fused_tick(
                h_prev, p_next.to(dtype=amp_dt), axon_P_dt, axon_g, l0_re_mwd, dist_scores, self,
                edge_w_dt, edge_b_dt, self.dend_u.to(dtype=amp_dt), self.dend_v.to(dtype=amp_dt),
                gru_w_dt, gru_b_dt, mlp_gu_dt, mlp_down_dt, col_align_dt,
                emit_next_dist=False, use_safe_fp8=False,
                top_d_override=top_d_sp, top_gates_override=top_gates_sp, n_dist_rag_override=n_dist_sp,
            )
            h_mpd = h_fin_pmd.t()  # [M, P*d]
        else:
            if raw_axon_sp is None:
                ax_T = F.normalize(self.cort_axon_coord.float(), dim=-1, eps=1e-6).t().to(dtype=amp_dt)
                raw_axon_sp = (p_next.to(dtype=amp_dt) @ ax_T).view(m_tok, P, d)
            h_axon = (torch.tanh(self.axon_reinject_gain).to(dtype=amp_dt) * raw_axon_sp).permute(1, 0, 2)
            h_pre = _AddL0PrefixFn.apply(h_prev + h_axon, l0_re_mwd.permute(1, 0, 2))
            _ti_kw_sp = (
                {"active_mask": ti_mask_sp, "active_gates": ti_gates_sp}
                if self.use_threshold_ignition
                else {}
            )
            h_next, _ = cortical_step_with_dendritic_and_hebbian(
                h_pre, dist_scores, self.in_nbrs, self.norm_w, edge_w_dt, edge_b_dt,
                gru_w_dt, gru_b_dt, self.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
                dend_u=self.dend_u, dend_v=self.dend_v, dend_gamma=self.dend_gamma,
                n_districts=D, k_active_districts=cfg.k_active_districts,
                symmetric_dendritic=True, ablate_lateral_edges=False,
                **_ti_kw_sp,
            )
            h_fin_n = safe_rms_norm_3d(h_next, self.norm_w)
            h_mpd = h_fin_n.permute(1, 0, 2).reshape(m_tok, P * d)

        if not compute_logits:
            return None, h_next, p_next, z_next, u_spk, h_fin_pmd

        if m_tok * cfg.vocab_size <= 16384:
            v_grown = (h_mpd.float()[:, self.grown_ter_ids] * w_grown_scaled.unsqueeze(0)).sum(dim=-1)
        elif cfg.vocab_size <= 32768 and (P * d * cfg.vocab_size <= 3_000_000_000):
            # Exact sparse-territory scatter view (`+0` extra params; 1 Tensor-Core GEMM replaces 24 Python gather loops!)
            if amp_dt == torch.float32:
                w_ter_view = torch.zeros((P * d, cfg.vocab_size), device=spike_tok.device, dtype=torch.float32)
                w_ter_view = w_ter_view.scatter_add(0, self.grown_ter_ids.t(), w_grown_scaled.t())
                v_grown = torch.matmul(h_mpd.float(), w_ter_view)
            else:
                w_ter_view = torch.zeros((P * d, cfg.vocab_size), device=spike_tok.device, dtype=amp_dt)
                w_ter_view = w_ter_view.scatter_add(0, self.grown_ter_ids.t(), w_grown_scaled.to(dtype=amp_dt).t())
                v_grown = torch.matmul(h_mpd.to(dtype=amp_dt), w_ter_view).float()
        else:
            def _ter_gather_fn(h_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
                out = torch.zeros((h_in.size(0), cfg.vocab_size), device=h_in.device, dtype=torch.float32)
                for ki in range(self.k_grown):
                    out = out + h_in[:, self.grown_ter_ids[:, ki]].float() * w_in[:, ki].unsqueeze(0)
                return out

            if torch.is_grad_enabled():
                v_grown = torch.utils.checkpoint.checkpoint(
                    _ter_gather_fn, h_mpd, w_grown_scaled, use_reentrant=False
                )
            else:
                v_grown = _ter_gather_fn(h_mpd, w_grown_scaled)
        volt_next = v_grown + rbias_f
        if sc_cap > 0.0:
            volt_next = sc_cap * torch.tanh(volt_next / sc_cap)
        return volt_next, h_next, p_next, z_next, u_spk, h_fin_pmd

    def _compute_multi_pulse_loss(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor],
        loss_mask: Optional[torch.Tensor],
        volt_t1_det: torch.Tensor,    # [M, V] detached (used ONLY for spike_1 = argmax!)
        h_sub: torch.Tensor,          # [P, M, d]
        p_sub: torch.Tensor,          # [M, D_sym]
        z_sub: torch.Tensor,          # [M, D_int]
        u_cur_flat: torch.Tensor,     # [M, d_embed]
        u_prev_flat: torch.Tensor,    # [M, d_embed]
        h_ctx_flat: torch.Tensor,     # [M, d_embed]
        amp_dt: torch.dtype,
        use_turbo_tick: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Runs pure-blood post-spike pulses `t+2, t+3` from `spike_1 = volt_t1.detach().argmax(-1)` (ZERO target leakage!)."""
        cfg = self.cfg
        mp_k = int(getattr(cfg, "multi_pulse_k", 1))
        bsz, seq_len = idx.shape
        zero_l = torch.zeros((), device=idx.device, dtype=torch.float32)
        if mp_k < 2 or seq_len < 2:
            return zero_l, None, None

        eos_id = int(cfg.eos_token_id)
        if volt_t1_det.dim() == 1:
            spike_1 = volt_t1_det.detach().long()
        else:
            spike_1 = volt_t1_det.detach().argmax(dim=-1)

        if use_turbo_tick and targets is not None and idx.is_cuda:
            from weave.kernels.cut_ce import _R117CutCEPMDFn, _run_r117_splitv_k8_fwd

            vg_max = float(getattr(cfg, "voltage_gain_max", 20.0))
            w_grown_scaled = self.grown_syn_w.float() * self.grown_voltage_gain.float().clamp(0.5, vg_max)
            rbias_dt = self.resting_bias.to(dtype=amp_dt)
            sc_cap = float(getattr(cfg, "logit_reversal_softcap", 0.0))

            _, h_b1, p_b1, z_b1, u_spk1, h_fin_pmd2 = self._run_post_spike_pulse_step(
                h_sub, p_sub, z_sub, spike_1, u_cur_flat, u_prev_flat, h_ctx_flat, amp_dt,
                use_turbo_tick=True, compute_logits=False,
            )
            assert h_fin_pmd2 is not None
            tgt2_2d = torch.zeros_like(targets)
            tgt2_2d[:, :-1] = targets[:, 1:]
            valid_b2 = torch.zeros((bsz, seq_len), device=idx.device, dtype=torch.bool)
            valid_b2[:, :-1] = (idx[:, :-1] != eos_id) & (targets[:, :-1] != eos_id)
            if loss_mask is not None:
                valid_b2[:, :-1] = valid_b2[:, :-1] & (loss_mask[:, 1:] > 0.5)
            m2 = valid_b2.float().reshape(-1)
            tgt2_flat = tgt2_2d.reshape(-1)
            ce2_flat, _, _ = _R117CutCEPMDFn.apply(
                h_fin_pmd2, self.grown_ter_ids, w_grown_scaled, rbias_dt, tgt2_flat, 1, 8192, sc_cap
            )
            burst_loss = zero_l + float(getattr(cfg, "multi_pulse_w2", 0.25)) * ((ce2_flat * m2).sum() / m2.sum().clamp(min=1.0))

            if mp_k >= 3 and seq_len >= 3:
                with torch.no_grad():
                    _, _, _, spike_2, _, _ = _run_r117_splitv_k8_fwd(
                        h_fin_pmd2.detach(), self.grown_ter_ids, w_grown_scaled.detach(), rbias_dt.detach(),
                        tgt2_flat, softcap=sc_cap, ter_version=1,
                    )
                _, _, _, _, _, h_fin_pmd3 = self._run_post_spike_pulse_step(
                    h_b1, p_b1, z_b1, spike_2, u_spk1, u_cur_flat, h_ctx_flat, amp_dt,
                    use_turbo_tick=True, compute_logits=False,
                )
                assert h_fin_pmd3 is not None
                tgt3_2d = torch.zeros_like(targets)
                tgt3_2d[:, :-2] = targets[:, 2:]
                valid_b3 = torch.zeros((bsz, seq_len), device=idx.device, dtype=torch.bool)
                valid_b3[:, :-2] = valid_b2[:, :-2] & (targets[:, 1:-1] != eos_id)
                if loss_mask is not None:
                    valid_b3[:, :-2] = valid_b3[:, :-2] & (loss_mask[:, 2:] > 0.5)
                m3 = valid_b3.float().reshape(-1)
                tgt3_flat = tgt3_2d.reshape(-1)
                ce3_flat, _, _ = _R117CutCEPMDFn.apply(
                    h_fin_pmd3, self.grown_ter_ids, w_grown_scaled, rbias_dt, tgt3_flat, 1, 8192, sc_cap
                )
                burst_loss = burst_loss + float(getattr(cfg, "multi_pulse_w3", 0.10)) * ((ce3_flat * m3).sum() / m3.sum().clamp(min=1.0))

            return burst_loss, None, None

        v_t2, h_b1, p_b1, z_b1, u_spk1, _ = self._run_post_spike_pulse_step(
            h_sub, p_sub, z_sub, spike_1, u_cur_flat, u_prev_flat, h_ctx_flat, amp_dt, use_turbo_tick=use_turbo_tick
        )
        v_t2_3d = v_t2.view(bsz, seq_len, cfg.vocab_size)
        burst_loss = zero_l

        if targets is not None:
            valid_b2 = (idx[:, :-1] != eos_id) & (targets[:, :-1] != eos_id)
            if loss_mask is not None:
                valid_b2 = valid_b2 & (loss_mask[:, 1:] > 0.5)
            m2 = valid_b2.float().reshape(-1)
            ce2 = F.cross_entropy(v_t2_3d[:, :-1, :].reshape(-1, cfg.vocab_size), targets[:, 1:].reshape(-1), reduction="none")
            burst_loss = burst_loss + float(getattr(cfg, "multi_pulse_w2", 0.25)) * ((ce2 * m2).sum() / m2.sum().clamp(min=1.0))

        v_t3_3d: Optional[torch.Tensor] = None
        if mp_k >= 3 and seq_len >= 3:
            spike_2 = v_t2.detach().argmax(dim=-1)
            v_t3, _, _, _, _, _ = self._run_post_spike_pulse_step(
                h_b1, p_b1, z_b1, spike_2, u_spk1, u_cur_flat, h_ctx_flat, amp_dt, use_turbo_tick=use_turbo_tick
            )
            v_t3_3d = v_t3.view(bsz, seq_len, cfg.vocab_size)
            if targets is not None:
                valid_b3 = valid_b2[:, :-1] & (targets[:, 1:-1] != eos_id)
                if loss_mask is not None:
                    valid_b3 = valid_b3 & (loss_mask[:, 2:] > 0.5)
                m3 = valid_b3.float().reshape(-1)
                ce3 = F.cross_entropy(v_t3_3d[:, :-2, :].reshape(-1, cfg.vocab_size), targets[:, 2:].reshape(-1), reduction="none")
                burst_loss = burst_loss + float(getattr(cfg, "multi_pulse_w3", 0.10)) * ((ce3 * m3).sum() / m3.sum().clamp(min=1.0))

        return burst_loss, v_t2_3d, v_t3_3d

    @torch.no_grad()
    def forward_step_burst(
        self,
        tok_t: torch.Tensor,
        state: Optional[Dict[str, torch.Tensor]] = None,
        multi_pulse_k: Optional[int] = None,
        override_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
        if self.use_bt_read_ctrl or self.use_bt_two_stage_deep_write:
            raise NotImplementedError(
                "forward_step_burst does not support Cortex v3.1/v3.2 (use_bt_read_ctrl / use_bt_two_stage_deep_write); "
                "use forward_step() instead."
            )
        with self._maybe_bind_personal_capsule():
            if torch.is_grad_enabled():
                self._last_rb_valid_mask = None
            return self._forward_step_burst_impl(
                tok_t, state=state, multi_pulse_k=multi_pulse_k, override_dtype=override_dtype
            )

    @torch.no_grad()
    def _forward_step_burst_impl(
        self,
        tok_t: torch.Tensor,
        state: Optional[Dict[str, torch.Tensor]] = None,
        multi_pulse_k: Optional[int] = None,
        override_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
        """Exact `O(1)` incremental step emitting primary `volt_t1` PLUS post-spike draft logits `[volt_t2, volt_t3]` (`< 1e-5` parity vs parallel `forward_reference`)."""
        mp_k = int(multi_pulse_k if multi_pulse_k is not None else getattr(self.cfg, "multi_pulse_k", 3))
        self._capture_step_burst_ctx = True
        try:
            volt_t1, state_next, exp_t_s = self.forward_step(tok_t, state=state, override_dtype=override_dtype)
            bctx = getattr(self, "_last_step_burst_ctx", None)
        finally:
            self._capture_step_burst_ctx = False

        draft_logits: List[torch.Tensor] = []
        if mp_k >= 2 and bctx is not None:
            h_c, p_c, z_c, u_c, u_p, h_ctx_c, amp_dt = bctx
            spk = volt_t1.argmax(dim=-1)
            v2, h_c, p_c, z_c, u_s1, _ = self._run_post_spike_pulse_step(
                h_c, p_c, z_c, spk, u_c, u_p, h_ctx_c, amp_dt, use_turbo_tick=False
            )
            draft_logits.append(v2)
            if mp_k >= 3:
                spk2 = v2.argmax(dim=-1)
                v3, _, _, _, _, _ = self._run_post_spike_pulse_step(
                    h_c, p_c, z_c, spk2, u_s1, u_c, h_ctx_c, amp_dt, use_turbo_tick=False
                )
                draft_logits.append(v3)
        return volt_t1, draft_logits, state_next, exp_t_s

    @torch.no_grad()
    def forward_verify_burst_wave(
        self,
        cand_1d: torch.Tensor,
        state: Optional[Dict[str, torch.Tensor]] = None,
        multi_pulse_k: Optional[int] = None,
        override_dtype: Optional[torch.dtype] = None,
        emit_next_drafts: bool = True,
    ) -> Tuple[List[int], torch.Tensor, Dict[str, torch.Tensor], Dict[str, int]]:
        with self._maybe_bind_personal_capsule():
            if torch.is_grad_enabled():
                self._last_rb_valid_mask = None
            return self._forward_verify_burst_wave_impl(
                cand_1d, state=state, multi_pulse_k=multi_pulse_k,
                override_dtype=override_dtype, emit_next_drafts=emit_next_drafts,
            )

    @torch.no_grad()
    def _forward_verify_burst_wave_impl(
        self,
        cand_1d: torch.Tensor,
        state: Optional[Dict[str, torch.Tensor]] = None,
        multi_pulse_k: Optional[int] = None,
        override_dtype: Optional[torch.dtype] = None,
        emit_next_drafts: bool = True,
    ) -> Tuple[List[int], torch.Tensor, Dict[str, torch.Tensor], Dict[str, int]]:
        """Executes ONE true parallel `O(1)` Speculative Verify-and-Draft Wave over `cand_1d` (`shape [K]`, `batch=1`).

        Invariant:
          - `cand_1d[0]` is the already-emitted exact greedy token from the previous wave;
          - `cand_1d[1:]` are speculative draft bytes (`d2, d3, ...`);
          - `state` is the exact `O(1)` living state right BEFORE `cand_1d[0]`.
        Inside ONE batched `M = K` cortical multi-tick pass:
          - Verifies `cand_1d[1:]` sequentially against exact greedy predictions `pred_next = argmax(volt_s)`;
          - If `n_acc` (`0 <= n_acc <= K - 1`) drafts match:
              * `n_acc == 0` (`d2` miss): emits `[pred_next[0]]` (`1` byte — `0%` random draft strictly yields `1.000 B/wave`!);
              * `n_acc == 1` (`d2` hit, `d3` miss): emits `[cand_1d[1], pred_next[1]]` (`2` bytes);
              * `n_acc == 2` (`d2` & `d3` both hit): emits `[cand_1d[1], cand_1d[2], pred_next[2]]` (`3` bytes incl. bonus byte!);
          - Commits exact `O(1)` state `st_list[n_acc]` (state after `cand_1d[n_acc]`, i.e., right BEFORE `emitted[-1]`),
            and runs post-spike draft pulses ONLY on the single winning slot `n_acc` (`M = 1`) to form `next_cand_1d`.
        """
        assert cand_1d.dim() == 1 and cand_1d.numel() >= 1, f"Expected 1D candidate tensor [K], got {cand_1d.shape}"
        assert not self.use_inter_tick_cort_mem, "forward_verify_burst_wave requires PreTick0 cort_mem (use_inter_tick_cort_mem=False)"
        if self.bt_memory_mode not in ("linear", "deltaproduct_nh2"):
            raise NotImplementedError(
                f"forward_verify_burst_wave does not support bt_memory_mode={self.bt_memory_mode!r}"
            )
        cfg = self.cfg
        K = int(cand_1d.numel())
        mp_k = int(multi_pulse_k if multi_pulse_k is not None else getattr(cfg, "multi_pulse_k", 3))
        P, W, d = cfg.num_columns, cfg.nodes_per_layer, cfg.d_node
        D, P_d, d_ca = cfg.n_districts, P // cfg.n_districts, cfg.col_align_dim
        H, Dh = cfg.n_hub_heads, cfg.d_hub // cfg.n_hub_heads
        K_e, D_sub, D_sym, D_int = self.n_endo_heads, self.d_sub, cfg.d_sym, cfg.d_int

        amp_dt = (
            override_dtype
            if override_dtype is not None
            else (
                torch.get_autocast_gpu_dtype()
                if (cand_1d.is_cuda and torch.is_autocast_enabled())
                else torch.float32
            )
        )
        if state is None:
            state = self.init_state(batch_size=1, device=cand_1d.device, dtype=amp_dt)

        # 1. Batched embeddings & kinematics across K candidate tokens
        x_raw = self.tok_emb(cand_1d).to(dtype=amp_dt)                       # [K, d_embed]
        u_cur = self.in_norm(x_raw.float()).to(dtype=amp_dt)                 # [K, d_embed]

        eos_id = int(cfg.eos_token_id)
        u_prev_list: List[torch.Tensor] = []
        u_prev2_list: List[torch.Tensor] = []
        keep_b_list: List[torch.Tensor] = []
        prev_tok_cur = state["prev_tok"]
        up1_cur = state["u_prev"].to(dtype=amp_dt)
        up2_cur = state["u_prev2"].to(dtype=amp_dt)
        for j in range(K):
            if cfg.reset_state_on_eos:
                kb = (prev_tok_cur != eos_id)
                kf = kb.to(dtype=amp_dt).unsqueeze(-1)
                up1_eff = up1_cur * kf
                up2_eff = up2_cur * kf
            else:
                kb = torch.ones((1,), device=cand_1d.device, dtype=torch.bool)
                up1_eff = up1_cur
                up2_eff = up2_cur
            keep_b_list.append(kb)
            u_prev_list.append(up1_eff)
            u_prev2_list.append(up2_eff)
            up2_cur = up1_eff
            up1_cur = u_cur[j : j + 1]
            prev_tok_cur = cand_1d[j : j + 1]

        u_prev_k = torch.cat(u_prev_list, dim=0)                             # [K, d_embed]
        u_prev2_k = torch.cat(u_prev2_list, dim=0)                           # [K, d_embed]
        x_in = x_raw + 0.35 * self.local_kinematics(
            torch.cat([u_cur, u_cur - u_prev_k, u_prev_k - u_prev2_k], dim=-1)
        )

        # 2. Batched Hub / Charge / Endo projections + exact K-step O(1) state progression
        with torch.amp.autocast(device_type="cuda", enabled=False):
            xf = x_in.float()
            xr32 = x_raw.float()
            ter_t = self.grown_ter_ids[cand_1d]
            wt_t = F.normalize(self.grown_syn_w[cand_1d].float(), dim=-1, eps=1e-6)
            ax_t = self.cort_axon_coord[ter_t].float()
            s_base = F.normalize((ax_t * wt_t.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6)
            s_sub = F.normalize((s_base + 0.20 * self.sym_refine(xr32)).view(K, K_e, D_sub), dim=-1, eps=1e-6)
            s_seq = (s_sub / math.sqrt(float(K_e))).reshape(K, D_sym)

            use_hub_qkn = bool(getattr(cfg, "use_hub_qk_norm", False))
            wq_raw = self.hub_write_q(xf)
            if use_hub_qkn:
                wq_c = wq_raw - wq_raw.mean(dim=-1, keepdim=True)
                sk_raw = self.hub_slot_keys.float()
                sk_c = sk_raw - sk_raw.mean(dim=-1, keepdim=True)
                wq = F.normalize(wq_c, dim=-1, eps=1e-6)
                sk = F.normalize(sk_c, dim=-1, eps=1e-6)
                slot_temp = torch.exp(self.hub_slot_log_temp.float()).clamp(0.5, 16.0)
            else:
                wq = F.normalize(wq_raw, dim=-1)
                sk = F.normalize(self.hub_slot_keys.float(), dim=-1)
                slot_temp = torch.exp(self.hub_slot_log_temp.float()).clamp(0.5, 50.0)
            slot_scores = (wq @ sk.t()) * slot_temp
            if self.use_hub_sparse_threshold:
                w_slot = hub_sparse_threshold_weights(slot_scores, self.hub_write_theta)
            else:
                w_slot = F.softmax(slot_scores, dim=-1)
            if bool(getattr(self, "_capture_live_telemetry", False)):
                self._live_eval_hub_slot_probs = w_slot.detach().float().reshape(-1, w_slot.size(-1)).mean(dim=0)
            w_gate = torch.sigmoid(self.hub_write_gate(xf))
            v_wr = self.hub_write_v(torch.cat([xr32, s_seq], dim=-1))
            q_rd_raw = self.hub_read_q(xf)
            q_an_raw = self.anchor_hub_q(xf)
            phi_w = math.pi * torch.tanh(self.phase_write_proj(xf))
            phi_r = math.pi * torch.tanh(self.phase_read_proj(xf))
            cos_r, sin_r = torch.cos(phi_r), torch.sin(phi_r)
            v_wr = apply_so2_phase_rotor(v_wr, torch.cos(phi_w), torch.sin(phi_w))
            q_rd = apply_so2_phase_rotor(q_rd_raw, cos_r, sin_r).view(K, H, 1, Dh)
            q_an = apply_so2_phase_rotor(q_an_raw, cos_r, sin_r).view(K, H, 1, Dh)
            if use_hub_qkn:
                q_rd = F.rms_norm(q_rd, (Dh,), eps=1e-6)
                q_an = F.rms_norm(q_an, (Dh,), eps=1e-6)
            v_write = torch.cat([v_wr, s_seq], dim=-1)

            if cfg.reset_state_on_eos:
                is_eos = (cand_1d == eos_id).unsqueeze(-1)
                w_slot = torch.where(is_eos, torch.ones_like(w_slot), w_slot)
                w_gate = torch.where(is_eos, torch.ones_like(w_gate), w_gate)
                v_write = torch.where(is_eos, torch.zeros_like(v_write), v_write)

            hub_k_w_eff = self.hub_k_proj.weight.float()
            if use_hub_qkn:
                hub_k_w_eff = F.rms_norm(hub_k_w_eff, (hub_k_w_eff.size(-1),), eps=1e-6)
            kv_proj = F.linear(
                v_write[:, : cfg.d_hub],
                torch.cat([hub_k_w_eff, self.hub_v_proj.weight.float()], dim=0),
            )
            payload = torch.cat([kv_proj, v_write[:, cfg.d_hub :]], dim=-1)
            if amp_dt != torch.float32:
                payload = payload.to(dtype=amp_dt).float()
            alpha_all = (w_gate * w_slot).clamp(min=0.0, max=1.0 - 1.0e-6).unsqueeze(-1)  # [K, M_hub, 1]

            int_f_all = torch.sigmoid(self.int_forget(xf))
            int_u_all = torch.sigmoid(self.int_input_g(xf)) * torch.tanh(self.int_u(xf))

            scale_h = 1.0 / math.sqrt(float(Dh))
            H_cur = state["hub_state"]
            c_cur = state["c_state"]
            use_hub_surp_bw = bool(getattr(self, "_use_hub_surprise_write", False))
            ema_cur = (
                state.get("hub_surp_ema", torch.zeros((1, 1), device=cand_1d.device, dtype=torch.float32))
                if use_hub_surp_bw
                else None
            )
            hub_read_raw_list: List[torch.Tensor] = []
            sym_heads_list: List[torch.Tensor] = []
            H_after_list: List[torch.Tensor] = []
            c_after_list: List[torch.Tensor] = []
            ema_after_list: List[torch.Tensor] = []
            for j in range(K):
                if cfg.reset_state_on_eos:
                    kf_j = keep_b_list[j].float()
                    c_prev_j = c_cur * kf_j.unsqueeze(-1)
                    H_cur = H_cur * kf_j.view(1, 1, 1)
                    if ema_cur is not None:
                        ema_prev_j = ema_cur * kf_j.unsqueeze(-1)
                else:
                    c_prev_j = c_cur
                    ema_prev_j = ema_cur
                kv_pre = H_cur[:, :, : 2 * cfg.d_hub].view(1, cfg.m_hub, 2, H, Dh)
                k_pre = kv_pre[:, :, 0].permute(0, 2, 1, 3)
                v_pre = kv_pre[:, :, 1].permute(0, 2, 1, 3)
                if amp_dt != torch.float32:
                    k_pre = k_pre.to(dtype=amp_dt).float()
                    v_pre = v_pre.to(dtype=amp_dt).float()
                pre_scores = torch.matmul(q_rd[j : j + 1], k_pre.transpose(-1, -2)) * scale_h
                if self.use_hub_sparse_threshold:
                    att_pre = hub_sparse_threshold_weights(pre_scores, self.hub_read_theta)
                else:
                    att_pre = F.softmax(pre_scores, dim=-1)
                hub_read_raw_list.append(torch.matmul(att_pre, v_pre).reshape(1, cfg.d_hub))

                if use_hub_surp_bw:
                    pred_xf_j = F.linear(c_prev_j, self.hub_surp_pred.weight.float())
                    s_raw_j = (xf[j : j + 1] - pred_xf_j).norm(dim=-1, keepdim=True) / (xf[j : j + 1].norm(dim=-1, keepdim=True) + 1e-5)
                    ema_cur = 0.5 * ema_prev_j + 0.5 * s_raw_j
                    ema_after_list.append(ema_cur)
                    g_sh_j = 0.15 + 0.85 * torch.sigmoid(self.hub_surp_alpha.float() * torch.maximum(s_raw_j, ema_cur) + self.hub_surp_beta.float())
                    wg_j = w_gate[j : j + 1] * g_sh_j
                    if cfg.reset_state_on_eos and bool((cand_1d[j] == eos_id).item()):
                        wg_j = torch.ones_like(wg_j)
                    al_j = (wg_j * w_slot[j : j + 1]).clamp(min=0.0, max=1.0 - 1.0e-6).unsqueeze(-1)
                else:
                    al_j = alpha_all[j : j + 1]
                H_cur = (1.0 - al_j) * H_cur + al_j * payload[j : j + 1].unsqueeze(1)
                H_after_list.append(H_cur)

                k_inc = H_cur[:, :, : cfg.d_hub].view(1, cfg.m_hub, H, Dh).permute(0, 2, 1, 3)
                inc_scores = torch.matmul(q_an[j : j + 1], k_inc.transpose(-1, -2)) * scale_h
                if self.use_hub_sparse_threshold:
                    att_inc = hub_sparse_threshold_weights(inc_scores, self.hub_anchor_theta).squeeze(2)
                else:
                    att_inc = F.softmax(inc_scores, dim=-1).squeeze(2)
                sym_mat = H_cur[:, :, 2 * cfg.d_hub :]
                if amp_dt != torch.float32:
                    sym_heads_list.append(torch.bmm(att_inc.to(amp_dt), sym_mat.to(amp_dt)).float())
                else:
                    sym_heads_list.append(torch.bmm(att_inc, sym_mat))

                c_cur = int_f_all[j : j + 1] * c_prev_j + int_u_all[j : j + 1]
                c_after_list.append(c_cur)

            hub_read = apply_so2_phase_rotor(torch.cat(hub_read_raw_list, dim=0), cos_r, -sin_r)
            if self.use_hub_headwise_gate and self.hub_head_gate is not None:
                g_hub = 2.0 * torch.sigmoid(F.linear(xf, self.hub_head_gate.weight.float(), self.hub_head_gate.bias.float()))
                hub_read = (hub_read.view(K, H, Dh) * g_hub.unsqueeze(-1)).reshape(K, cfg.d_hub)
            sym_heads = torch.cat(sym_heads_list, dim=0)                     # [K, H, D_sym]
            z_sub = torch.cat(c_after_list, dim=0)                           # [K, D_int]

        h_ctx_step = 0.5 * self.hub_to_ctx(hub_read.to(dtype=amp_dt))        # [K, d_embed]
        x_ctx = x_in + h_ctx_step
        with torch.amp.autocast(device_type="cuda", enabled=False):
            xc32 = x_ctx.float()
            B_after_list: List[torch.Tensor] = []
            e_after_list: List[torch.Tensor] = []
            B_cur: Optional[torch.Tensor] = None
            if not self.use_bt_two_stage_deep_write:
                gk_eff, bt, ge, dec, v_sub_opt = self._compute_endo_gates_and_v(xc32, s_sub)
                k_sub = self._compute_bt_contextual_key(xc32, s_sub)
                v_sub = v_sub_opt if v_sub_opt is not None else s_sub
                if bool(getattr(self, "_use_bt_surprise_write", False)):
                    g_bt = self._compute_bt_surprise_gate(hub_read, v_sub, ndim_bt=bt.ndim)
                    bt = bt * g_bt
                    if bool(getattr(self, "use_surprise_gated_key_elig", False)):
                        gk_eff, ge = self._apply_bt_key_elig_surprise_gate(gk_eff, ge, g_bt)

                B_cur_st = state["B_state"]
                e_cur_st = state["e_state"]
                for j in range(K):
                    kb_j = keep_b_list[j]
                    e_prev_j = e_cur_st * kb_j.float().view(1, 1, 1) if cfg.reset_state_on_eos else e_cur_st
                    gk_j = gk_eff[j : j + 1]
                    bt_j = bt[j : j + 1]
                    k_j = k_sub[j : j + 1]
                    v_j = v_sub[j : j + 1]
                    ge_j = ge[j : j + 1] if ge.ndim == 3 else ge.unsqueeze(0)
                    e_inc_j = ((1.0 - gk_j.unsqueeze(-1)) * ge_j) * e_prev_j + gk_j.unsqueeze(-1) * k_j
                    e_len = e_prev_j.norm(dim=-1, keepdim=True)
                    e_norm = e_prev_j / e_len.clamp(min=1e-5)
                    bt_eff = bt_j * (e_len.squeeze(-1) > 1e-4).float()
                    gb = (1.0 - dec.unsqueeze(0) * bt_j).clamp(0.92, 1.0)
                    if cfg.reset_state_on_eos:
                        gb = torch.where(kb_j.unsqueeze(-1), gb, torch.full_like(gb, 1.0e-6))
                    B_dec = gb.view(1, K_e, 1, 1) * B_cur_st
                    pred_b = torch.matmul(B_dec, e_norm.unsqueeze(-1)).squeeze(-1)
                    err_b = (v_j - pred_b) * bt_eff.unsqueeze(-1)
                    B_cur_st = B_dec + err_b.unsqueeze(-1) * e_norm.unsqueeze(-2)
                    e_cur_st = e_inc_j
                    B_after_list.append(B_cur_st)
                    e_after_list.append(e_cur_st)

                B_cur = torch.cat(B_after_list, dim=0)                           # [K, K_e, D_sub, D_sub]
                e_flat = F.normalize(torch.cat(e_after_list, dim=0).reshape(K, K_e * D_sub), dim=-1, eps=1e-5)
            else:
                e_flat = torch.zeros((K, K_e * D_sub), device=cand_1d.device, dtype=torch.float32)
            hw = F.softmax(self.anchor_head_w(xc32), dim=-1).unsqueeze(-1)
            sym_hub = (sym_heads * hw).sum(dim=1).reshape(K, D_sym)
            q_dir_mp = xf if self.use_clean_bt_query else xc32
            sym_dir = F.normalize(self.anchor_direct_q(q_dir_mp), dim=-1, eps=1e-5)
            p_sub = self._compute_anchor_p_sub(xc32, sym_hub, e_flat, sym_dir)
            q_bt = p_sub

        x_s = x_ctx.reshape(K, cfg.d_embed)
        ctx_s = torch.cat([x_s, z_sub.to(dtype=amp_dt)], dim=-1)
        ctx32_s = ctx_s.float()

        h_l0 = self.l0_in(ctx_s).view(K, W, d).permute(1, 0, 2)
        h_base = (self.bg_low(ctx_s) @ self.bg_high.to(dtype=amp_dt)).view(K, P, d).permute(1, 0, 2)
        h_sub = _AddL0PrefixFn.apply(h_base, h_l0)                           # [P, K, d]

        if self.use_sensorimotor_mirror_territory:
            mir_drive = (torch.tanh(self.mirror_in_proj(x_s).float()) * torch.tanh(self.mirror_gain)).to(dtype=amp_dt)
            h_mpd0 = h_sub.permute(1, 0, 2).contiguous().view(K, P * d)
            h_mpd0.scatter_add_(1, ter_t, mir_drive)
            h_sub = h_mpd0.view(K, P, d).permute(1, 0, 2).contiguous()

        h_tick0_vres: Optional[torch.Tensor] = h_sub if (self.use_tick0_cortical_vres and self.tick0_vres_alpha is not None) else None
        vres_col_scale: Optional[torch.Tensor] = self._compute_tick0_vres_col_scale(amp_dt)

        cort_after_list: List[Optional[torch.Tensor]] = [None] * K
        if self.use_cortical_cross_token_memory and "cort_mem" in state:
            with torch.amp.autocast(device_type="cuda", enabled=False):
                g_tok_cm = torch.sigmoid(self.cort_mem_gate(xf)).unsqueeze(-1)            # [K, P, 1]
                lam_p_cm = torch.sigmoid(self.cort_mem_decay_logit).unsqueeze(0)          # [1, P, d_cm]
                f_cort_cm, g_scale_cm = self._compute_cort_mem_gates(g_tok_cm, lam_p_cm)
                w_drive_all = torch.bmm(h_sub.float(), self.cort_mem_write.float()).permute(1, 0, 2)  # [K, P, d_cm]
                u_cort_all = g_scale_cm * torch.tanh(w_drive_all)
                cm_cur = state["cort_mem"]
                m_prev_list: List[torch.Tensor] = []
                for j in range(K):
                    cm_prev_j = cm_cur * keep_b_list[j].float().view(1, 1, 1) if cfg.reset_state_on_eos else cm_cur
                    m_prev_list.append(cm_prev_j)
                    cm_cur = f_cort_cm[j : j + 1] * cm_prev_j + u_cort_all[j : j + 1]
                    cort_after_list[j] = cm_cur
                m_pmd = torch.cat(m_prev_list, dim=0).permute(1, 0, 2).contiguous()       # [P, K, d_cm]
                dend_carry = torch.bmm(m_pmd, self.cort_mem_read.float()).to(dtype=amp_dt)
                h_sub = h_sub + dend_carry

        # 3. ONE single batched cortical multi-tick pass across M = K candidates!
        col_align_dt = self.col_align.to(dtype=amp_dt)
        edge_w_dt, edge_b_dt = self.edge_router_w.to(dtype=amp_dt), self.edge_router_b.to(dtype=amp_dt)
        gru_w_dt, gru_b_dt = self.gru_w.to(dtype=amp_dt), self.gru_b.to(dtype=amp_dt)
        mlp_gu_dt, mlp_down_dt = self.effective_mlp_weights(amp_dt)
        vg_max = float(getattr(cfg, "voltage_gain_max", 20.0))
        w_grown_scaled = self.grown_syn_w.float() * self.grown_voltage_gain.float().clamp(0.5, vg_max)
        rbias_f = self.resting_bias.float().unsqueeze(0)
        use_vec_ter = (K * cfg.vocab_size <= 16384)

        n_ticks = cfg.max_ticks
        rem_p = torch.ones((K,), device=cand_1d.device, dtype=torch.float32)
        volt_s = torch.zeros((K, cfg.vocab_size), device=cand_1d.device, dtype=torch.float32)
        next_normed_dist: Optional[torch.Tensor] = None
        ti_a_prev_mp: Optional[torch.Tensor] = None
        ti_flux_prev_mp: Optional[torch.Tensor] = None

        for tick in range(n_ticks):
            if self.use_normed_dist_feat:
                if next_normed_dist is not None:
                    dist_feat = next_normed_dist
                else:
                    h_n0 = safe_rms_norm_3d(h_sub, self.norm_w).to(dtype=amp_dt)
                    dist_feat = torch.bmm(h_n0, col_align_dt).view(D, P_d, K, d_ca).mean(dim=1).permute(1, 0, 2).reshape(K, D * d_ca)
            else:
                dist_feat = torch.bmm(h_sub, col_align_dt).view(D, P_d, K, d_ca).mean(dim=1).permute(1, 0, 2).reshape(K, D * d_ca)

            h_ctrl = self.aligned_ctrl_proj(dist_feat).float()
            ctrl32 = torch.cat([h_ctrl, ctx32_s, p_sub, z_sub], dim=-1)

            if self.use_predictive_residual_backflow:
                pred_x = self.topdown_ctx_pred(dist_feat.detach()).detach()
                err_vec = x_s - pred_x
                err_energy = err_vec.float().pow(2).mean(dim=-1).add(1e-8).sqrt()
            else:
                err_vec = None
                err_energy = torch.zeros((K,), device=cand_1d.device, dtype=torch.float32)

            with torch.amp.autocast(device_type="cuda", enabled=False):
                if self.use_bt_two_stage_deep_write and tick == 0:
                    raw_hop = torch.zeros_like(p_sub)
                else:
                    assert B_cur is not None
                    q_cur = self._compute_bt_query(q_bt, p_sub, tick, h_ctrl=h_ctrl)
                    raw_hop = torch.matmul(B_cur, q_cur.view(K, K_e, D_sub, 1)).squeeze(-1).reshape(K, D_sym)
                p_sub = self._compute_bt_hop_update(raw_hop, p_sub, ctrl32)
                z_sub = z_sub - self.charge_step(ctrl32)
                ax_T = F.normalize(self.cort_axon_coord.float(), dim=-1, eps=1e-6).t().to(dtype=amp_dt)
                raw_axon = (p_sub.to(dtype=amp_dt) @ ax_T).view(K, P, d)
                raw_dist_mp = self.district_router(ctrl32)
                if self._active_ti_axon_wake:
                    e_axon = raw_axon.float().view(K, D, P_d, d).pow(2).mean(dim=(2, 3)).add(1e-8).sqrt()
                    e_axon_c = e_axon - e_axon.mean(dim=-1, keepdim=True)
                    if raw_dist_mp.size(-1) > D:
                        raw_dist_mp = torch.cat(
                            [raw_dist_mp[:, :D] + self.ti_axon_wake_alpha.float() * e_axon_c, raw_dist_mp[:, D:]],
                            dim=-1,
                        )
                    else:
                        raw_dist_mp = raw_dist_mp + self.ti_axon_wake_alpha.float() * e_axon_c
                ti_reflex_z_mp: Optional[torch.Tensor] = None
                if self._active_ti_err_stats:
                    err_z = (
                        (err_energy - self.ti_err_ema_mean.float())
                        / self.ti_err_ema_var.float().clamp(min=1e-4).sqrt()
                    ).clamp(-4.0, 4.0)
                    if self._active_ti_err_ignite:
                        raw_dist_mp = raw_dist_mp + self.ti_err_ignite_alpha.float() * err_z.unsqueeze(-1)
                    if self._active_ti_reflex:
                        rz_mp = self._compute_ti_reflex_pulse(err_z, ti_a_prev_mp)
                        if self._active_ti_norm_reflex:
                            ti_reflex_z_mp = rz_mp
                        else:
                            raw_dist_mp = raw_dist_mp + float(self.ti_reflex_gain) * rz_mp
                ti_flux_z_mp: Optional[torch.Tensor] = None
                if self._active_ti_flux_reflex and tick >= 1 and ti_flux_prev_mp is not None:
                    ti_flux_z_mp = (
                        (ti_flux_prev_mp - self.ti_flux_ema_mean.float())
                        / self.ti_flux_ema_var.float().add(1e-4).sqrt()
                    ).clamp(-3.0, 3.0)
                ti_mask_mp: Optional[torch.Tensor] = None
                ti_gates_mp: Optional[torch.Tensor] = None
                if self.use_threshold_ignition:
                    ti_mask_mp, ti_gates_mp, ti_a_prev_mp, _ = self._compute_threshold_ignition_routing(
                        raw_dist_mp, ti_a_prev_mp, record_homeo=False, allow_auto_calibrate=False,
                        reflex_z=ti_reflex_z_mp, flux_z=ti_flux_z_mp,
                    )
                    dist_scores = raw_dist_mp
                else:
                    dist_scores = self.apply_homeostatic_districts(raw_dist_mp)

            if self.use_predictive_residual_backflow:
                l0_re = (
                    self.ptr_to_l0(torch.cat([p_sub, z_sub], dim=-1).to(dtype=amp_dt))
                    + torch.tanh(self.err_gain).to(dtype=amp_dt) * self.err_inject_l0(err_vec)
                ).view(K, W, d).permute(1, 0, 2)
            else:
                l0_re = self.ptr_to_l0(torch.cat([p_sub, z_sub], dim=-1).to(dtype=amp_dt)).view(K, W, d).permute(1, 0, 2)

            h_axon = (torch.tanh(self.axon_reinject_gain).to(dtype=amp_dt) * raw_axon).permute(1, 0, 2)
            h_in_tick = (
                (h_sub + vres_col_scale * h_tick0_vres)
                if (tick >= 1 and h_tick0_vres is not None and vres_col_scale is not None)
                else h_sub
            )
            h_pre = _AddL0PrefixFn.apply(h_in_tick + h_axon, l0_re)

            _ti_kw_mp = (
                {"active_mask": ti_mask_mp, "active_gates": ti_gates_mp}
                if self.use_threshold_ignition
                else {}
            )
            h_sub, _ = cortical_step_with_dendritic_and_hebbian(
                h_pre, dist_scores, self.in_nbrs, self.norm_w, edge_w_dt, edge_b_dt,
                gru_w_dt, gru_b_dt, self.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
                dend_u=self.dend_u, dend_v=self.dend_v, dend_gamma=self.dend_gamma,
                n_districts=D, k_active_districts=cfg.k_active_districts,
                symmetric_dendritic=True,
                ablate_lateral_edges=False,
                **_ti_kw_mp,
            )

            h_fin_n = safe_rms_norm_3d(h_sub, self.norm_w)
            dist_fin_3d = torch.bmm(h_fin_n, col_align_dt).view(D, P_d, K, d_ca).mean(dim=1)
            dist_fin = dist_fin_3d.permute(1, 0, 2).reshape(K, D * d_ca)
            flux_t = (
                (dist_fin.detach().float() - dist_feat.detach().float()).pow(2).mean(dim=-1).sqrt()
                if (self.flux_halt_drive is not None or self._active_ti_flux_reflex)
                else 0.0
            )
            if self._active_ti_flux_reflex and torch.is_tensor(flux_t):
                ti_flux_prev_mp = flux_t
            next_normed_dist = dist_fin

            h_mpd = h_fin_n.permute(1, 0, 2).reshape(K, P * d)
            if use_vec_ter:
                v_grown = (h_mpd.float()[:, self.grown_ter_ids] * w_grown_scaled.unsqueeze(0)).sum(dim=-1)
            else:
                v_grown = torch.zeros((K, cfg.vocab_size), device=cand_1d.device, dtype=torch.float32)
                for ki in range(self.k_grown):
                    v_grown = v_grown + h_mpd[:, self.grown_ter_ids[:, ki]].float() * w_grown_scaled[:, ki].unsqueeze(0)
            v_tick = v_grown + rbias_f

            with torch.amp.autocast(device_type="cuda", enabled=False):
                if bool(getattr(cfg, "use_epistemic_homeo_skimming", False)):
                    if tick == n_ticks - 1:
                        qt = torch.ones_like(rem_p)
                    else:
                        sc_step = float(getattr(cfg, "logit_reversal_softcap", 0.0))
                        v_eff_s = (sc_step * torch.tanh(v_tick / sc_step)) if sc_step > 0.0 else v_tick
                        lse_s = torch.logsumexp(v_eff_s.detach(), dim=-1)
                        t2_vals, t2_idx = torch.topk(v_eff_s.detach(), k=2, dim=-1)
                        vg1_s = v_grown.detach().gather(1, t2_idx[:, :1]).squeeze(1)
                        qt = self.compute_epistemic_homeo_qt(
                            lse_s, t2_vals[:, 0], t2_vals[:, 1], vg1_s, err_energy, flux_t, tick
                        )
                else:
                    top2 = torch.topk(v_tick, k=2, dim=-1).values
                    ch_mod = self.charge_halt_proj(z_sub).squeeze(-1)
                    flux_term = (0.25 * F.softplus(self.flux_halt_drive.float()) * flux_t) if self.flux_halt_drive is not None else 0.0
                    if self.use_divisive_prob_halting:
                        lse_det = torch.logsumexp(v_tick, dim=-1).detach()
                        v1_p = torch.exp((top2[:, 0] - lse_det).clamp(max=0.0))
                        v2_p = torch.exp((top2[:, 1] - lse_det).clamp(max=0.0))
                        gap_phys = v1_p - v2_p
                        err_term = 0.16 * F.softplus(self.err_halt_drive) * err_energy if self.use_predictive_residual_backflow else 0.0
                        theta_eff = cfg.halt_theta_min + torch.sigmoid(self.fire_theta) * cfg.halt_theta_span + err_term + flux_term
                        beta = self.fire_beta.clamp(1.2, 10.0)
                        qt_raw = torch.sigmoid(6.0 * beta * (gap_phys - theta_eff) + 0.20 * ch_mod)
                    else:
                        v1_p = torch.tanh(top2[:, 0] / self.e_max_reversal)
                        v2_p = torch.tanh(top2[:, 1] / self.e_max_reversal)
                        gap_phys = v1_p - v2_p
                        err_term = 0.30 * F.softplus(self.err_halt_drive) * err_energy if self.use_predictive_residual_backflow else 0.0
                        theta_eff = torch.sigmoid(self.fire_theta) * 0.55 + err_term + flux_term
                        beta = self.fire_beta.clamp(0.6, 8.0)
                        qt_raw = torch.sigmoid(4.0 * beta * (gap_phys - theta_eff) + 0.25 * ch_mod)
                    qt = torch.ones_like(rem_p) if (tick == n_ticks - 1) else qt_raw
                ph = rem_p * qt
                volt_s = volt_s + v_tick * ph.unsqueeze(1)
                rem_p = rem_p * (1.0 - qt)
                if self.use_bt_two_stage_deep_write and tick == 0:
                    dist_post0 = (
                        dist_fin
                        if self.use_normed_dist_feat
                        else torch.bmm(h_sub, col_align_dt).view(D, P_d, K, d_ca).mean(dim=1).permute(1, 0, 2).reshape(K, D * d_ca)
                    )
                    h_ctrl_0 = F.linear(dist_post0, self.aligned_ctrl_proj.weight.to(dtype=dist_post0.dtype)).float()
                    deep_ctx = self._compute_bt_deep_ctx(xc32, h_ctrl_0)
                    gk_eff, bt, ge, dec, v_sub_opt = self._compute_endo_gates_and_v(deep_ctx, s_sub)
                    ge = self._apply_bt_deep_dyn_ge(ge, h_ctrl_0, K)
                    k_sub = self._compute_bt_contextual_key(deep_ctx, s_sub)
                    v_sub = v_sub_opt if v_sub_opt is not None else s_sub
                    if bool(getattr(self, "_use_bt_surprise_write", False)):
                        g_bt = self._compute_bt_surprise_gate(hub_read, v_sub, ndim_bt=bt.ndim)
                        bt = bt * g_bt
                    B_cur_st = state["B_state"]
                    e_cur_st = state["e_state"]
                    B_after_list = []
                    e_after_list = []
                    if self.bt_memory_mode == "deltaproduct_nh2":
                        from weave.v4_memory_ops import deltaproduct_nh2_step
                        assert self.dp_k2_proj is not None and self.dp_bt2_gate is not None
                        k2_all = self.dp_k2_proj(deep_ctx).view(K, K_e, D_sub)
                        bt2_all = 1.8 * torch.sigmoid(self.dp_bt2_gate(deep_ctx))
                        for j in range(K):
                            kb_j = keep_b_list[j]
                            e_prev_j = e_cur_st * kb_j.float().view(1, 1, 1) if cfg.reset_state_on_eos else e_cur_st
                            gk_j = gk_eff[j : j + 1]
                            bt_j = bt[j : j + 1]
                            bt2_j = bt2_all[j : j + 1]
                            k_j = k_sub[j : j + 1]
                            k2_j = k2_all[j : j + 1]
                            v_j = v_sub[j : j + 1]
                            ge_j = ge[j : j + 1] if ge.ndim == 3 else ge
                            B_cur_st, e_cur_st, _ = deltaproduct_nh2_step(
                                B_cur_st, e_prev_j, k_j, k2_j, gk_j, bt_j, bt2_j, ge_j, dec, v_j,
                                keep_b=kb_j if cfg.reset_state_on_eos else None,
                            )
                            B_after_list.append(B_cur_st)
                            e_after_list.append(e_cur_st)
                    else:
                        for j in range(K):
                            kb_j = keep_b_list[j]
                            e_prev_j = e_cur_st * kb_j.float().view(1, 1, 1) if cfg.reset_state_on_eos else e_cur_st
                            gk_j = gk_eff[j : j + 1]
                            bt_j = bt[j : j + 1]
                            k_j = k_sub[j : j + 1]
                            v_j = v_sub[j : j + 1]
                            ge_j = ge[j : j + 1] if ge.ndim == 3 else ge.unsqueeze(0)
                            e_inc_j = ((1.0 - gk_j.unsqueeze(-1)) * ge_j) * e_prev_j + gk_j.unsqueeze(-1) * k_j
                            e_len = e_prev_j.norm(dim=-1, keepdim=True)
                            e_norm = e_prev_j / e_len.clamp(min=1e-5)
                            bt_eff = bt_j * (e_len.squeeze(-1) > 1e-4).float()
                            gb = (1.0 - dec.unsqueeze(0) * bt_j).clamp(0.92, 1.0)
                            if cfg.reset_state_on_eos:
                                gb = torch.where(kb_j.unsqueeze(-1), gb, torch.full_like(gb, 1.0e-6))
                            B_dec = gb.view(1, K_e, 1, 1) * B_cur_st
                            pred_b = torch.matmul(B_dec, e_norm.unsqueeze(-1)).squeeze(-1)
                            err_b = (v_j - pred_b) * bt_eff.unsqueeze(-1)
                            B_cur_st = B_dec + err_b.unsqueeze(-1) * e_norm.unsqueeze(-2)
                            e_cur_st = e_inc_j
                            B_after_list.append(B_cur_st)
                            e_after_list.append(e_cur_st)
                    B_cur = torch.cat(B_after_list, dim=0)
                    e_flat = F.normalize(torch.cat(e_after_list, dim=0).reshape(K, K_e * D_sub), dim=-1, eps=1e-5)
                    p_sub = self._compute_anchor_p_sub(xc32, sym_hub, e_flat, sym_dir)
                    q_bt = p_sub

        sc_cap = float(getattr(cfg, "logit_reversal_softcap", 0.0))
        if sc_cap > 0.0:
            volt_s = sc_cap * torch.tanh(volt_s / sc_cap)

        # 4. Exact Speculative Prefix Verification + Bonus Byte + State Rollback
        pred_next = volt_s.argmax(dim=-1)
        cand_cpu = cand_1d.tolist()
        pred_cpu = pred_next.tolist()
        n_acc = 0
        for j in range(K - 1):
            if int(cand_cpu[j + 1]) == int(pred_cpu[j]):
                n_acc += 1
            else:
                break

        emitted_bytes: List[int] = [int(cand_cpu[j + 1]) for j in range(n_acc)] + [int(pred_cpu[n_acc])]
        st_commit: Dict[str, torch.Tensor] = {
            "prev_tok": cand_1d[n_acc : n_acc + 1].detach().clone(),
            "u_prev": u_cur[n_acc : n_acc + 1].detach().clone(),
            "u_prev2": u_prev_list[n_acc].detach().clone(),
            "hub_state": H_after_list[n_acc].detach(),
            "c_state": c_after_list[n_acc].detach(),
            "B_state": B_after_list[n_acc].detach(),
            "e_state": e_after_list[n_acc].detach(),
        }
        if cort_after_list[n_acc] is not None:
            st_commit["cort_mem"] = cort_after_list[n_acc].detach()

        # 5. Post-spike draft pulses ONLY on winning slot `n_acc` (`M = 1`)
        next_c0 = pred_next[n_acc : n_acc + 1]
        if emit_next_drafts and mp_k >= 2:
            h_win = h_sub[:, n_acc : n_acc + 1, :]
            p_win = p_sub[n_acc : n_acc + 1]
            z_win = z_sub[n_acc : n_acc + 1]
            u_c_win = u_cur[n_acc : n_acc + 1]
            u_p_win = u_prev_list[n_acc]
            h_ctx_win = h_ctx_step[n_acc : n_acc + 1]
            v2_next, h_win2, p_win2, z_win2, u_s1, _ = self._run_post_spike_pulse_step(
                h_win, p_win, z_win, next_c0, u_c_win, u_p_win, h_ctx_win, amp_dt, use_turbo_tick=False
            )
            d2_next = v2_next.argmax(dim=-1)
            if mp_k >= 3:
                v3_next, _, _, _, _, _ = self._run_post_spike_pulse_step(
                    h_win2, p_win2, z_win2, d2_next, u_s1, u_c_win, h_ctx_win, amp_dt, use_turbo_tick=False
                )
                d3_next = v3_next.argmax(dim=-1)
                next_cand = torch.cat([next_c0, d2_next, d3_next], dim=0)
            else:
                next_cand = torch.cat([next_c0, d2_next], dim=0)
        else:
            next_cand = next_c0

        wave_meta = {
            "n_cortical_waves": 1,
            "n_acc_drafts": int(n_acc),
            "emitted_count": len(emitted_bytes),
            "d2_tried": int(K >= 2),
            "d2_hit": int(n_acc >= 1),
            "d3_tried": int(K >= 3 and n_acc >= 1),
            "d3_hit": int(n_acc >= 2),
        }
        return emitted_bytes, next_cand, st_commit, wave_meta

    # ==========================================================================
    # 4. Parallel Reference Forward & Fused R117 Turbo Forward
    # ==========================================================================
    def forward_reference(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        sensory_override: Optional[torch.Tensor] = None,
        sensory_mask: Optional[torch.Tensor] = None,
        forced_max_ticks: Optional[int] = None,
        accumulate_hebbian_growth: bool = False,
        hebbian_sample_mask: Optional[torch.Tensor] = None,
        accumulate_wm_plasticity: bool = False,
        override_dtype: Optional[torch.dtype] = None,
        include_topdown_aux: bool = False,
        ablate_lateral_edges: bool = False,
        ablate_bt: bool = False,
        ablate_cort_mem: bool = False,
        ablate_hub: bool = False,
        init_state: Optional[Dict[str, torch.Tensor]] = None,
        capture_final_state: bool = False,
        hard_early_exit_thresh: Optional[float] = None,
    ):
        with self._maybe_bind_personal_capsule():
            if torch.is_grad_enabled():
                self._last_rb_valid_mask = None
            return self._forward_reference_impl(
                idx=idx, targets=targets, loss_mask=loss_mask,
                sensory_override=sensory_override, sensory_mask=sensory_mask,
                forced_max_ticks=forced_max_ticks, accumulate_hebbian_growth=accumulate_hebbian_growth,
                hebbian_sample_mask=hebbian_sample_mask, accumulate_wm_plasticity=accumulate_wm_plasticity,
                override_dtype=override_dtype,
                include_topdown_aux=include_topdown_aux, ablate_lateral_edges=ablate_lateral_edges,
                ablate_bt=ablate_bt, ablate_cort_mem=ablate_cort_mem, ablate_hub=ablate_hub,
                init_state=init_state, capture_final_state=capture_final_state,
                hard_early_exit_thresh=hard_early_exit_thresh,
            )

    def _forward_reference_impl(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        sensory_override: Optional[torch.Tensor] = None,
        sensory_mask: Optional[torch.Tensor] = None,
        forced_max_ticks: Optional[int] = None,
        accumulate_hebbian_growth: bool = False,
        hebbian_sample_mask: Optional[torch.Tensor] = None,
        accumulate_wm_plasticity: bool = False,
        override_dtype: Optional[torch.dtype] = None,
        include_topdown_aux: bool = False,
        ablate_lateral_edges: bool = False,
        ablate_bt: bool = False,
        ablate_cort_mem: bool = False,
        ablate_hub: bool = False,
        init_state: Optional[Dict[str, torch.Tensor]] = None,
        capture_final_state: bool = False,
        hard_early_exit_thresh: Optional[float] = None,
    ):
        """100%-Pure-PyTorch Reference Forward Pass (used for logits generation, lateral-edge bypass ablation,
        IEEE FP32 Gate-2A parity, and `O(1)` `forward_step` Gate-2B parity checks!)."""
        if bool(getattr(self, "use_cortical_wave_cadence", False)):
            from weave.cortical_wave_cadence import forward_wave_reference
            return forward_wave_reference(
                self,
                idx=idx,
                targets=targets,
                loss_mask=loss_mask,
                sensory_override=sensory_override,
                sensory_mask=sensory_mask,
                forced_max_ticks=forced_max_ticks,
                accumulate_hebbian_growth=accumulate_hebbian_growth,
                hebbian_sample_mask=hebbian_sample_mask,
                override_dtype=override_dtype,
                include_topdown_aux=include_topdown_aux,
                ablate_lateral_edges=ablate_lateral_edges,
                ablate_bt=ablate_bt,
                ablate_cort_mem=ablate_cort_mem,
                ablate_hub=ablate_hub,
                init_state=init_state,
                capture_final_state=capture_final_state,
                hard_early_exit_thresh=hard_early_exit_thresh,
            )
        if bool(getattr(self, "use_hierarchical_slow_clock", False)):
            from weave.hierarchical_slow_clock import forward_slow_clock_reference
            return forward_slow_clock_reference(
                self,
                idx=idx,
                targets=targets,
                loss_mask=loss_mask,
                sensory_override=sensory_override,
                sensory_mask=sensory_mask,
                forced_max_ticks=forced_max_ticks,
                accumulate_hebbian_growth=accumulate_hebbian_growth,
                hebbian_sample_mask=hebbian_sample_mask,
                override_dtype=override_dtype,
                include_topdown_aux=include_topdown_aux,
                ablate_lateral_edges=ablate_lateral_edges,
                ablate_bt=ablate_bt,
                ablate_cort_mem=ablate_cort_mem,
                ablate_hub=ablate_hub,
                init_state=init_state,
                capture_final_state=capture_final_state,
                hard_early_exit_thresh=hard_early_exit_thresh,
            )
        bsz, seq_len = idx.shape
        m_tok = bsz * seq_len
        cfg = self.cfg
        P, W, d = cfg.num_columns, cfg.nodes_per_layer, cfg.d_node
        D = cfg.n_districts
        P_d = P // D
        D_sym, D_int, H = cfg.d_sym, cfg.d_int, cfg.n_hub_heads
        Dh = cfg.d_hub // H
        K_e, D_sub = self.n_endo_heads, self.d_sub
        d_ca = cfg.col_align_dim
        amp_dt = (
            override_dtype
            if override_dtype is not None
            else (
                torch.bfloat16
                if (idx.is_cuda and torch.is_autocast_enabled() and torch.cuda.get_device_capability(idx.device)[0] >= 8)
                else (torch.float16 if (idx.is_cuda and torch.is_autocast_enabled()) else torch.float32)
            )
        )

        doc_keep: Optional[torch.Tensor] = None
        init_keep0: Optional[torch.Tensor] = None
        if cfg.reset_state_on_eos:
            doc_keep = torch.ones((bsz, seq_len), device=idx.device, dtype=torch.float32)
            if init_state is not None and ("prev_tok" in init_state):
                init_keep0 = (init_state["prev_tok"].to(device=idx.device) != int(cfg.eos_token_id)).float()
                doc_keep[:, 0] = init_keep0
            if seq_len > 1:
                doc_keep[:, 1:] = (idx[:, :-1] != int(cfg.eos_token_id)).float()

        x_raw = self.tok_emb(idx).to(dtype=amp_dt)
        if sensory_override is not None and sensory_mask is not None:
            sm = sensory_mask.unsqueeze(-1).to(dtype=amp_dt)
            x_raw = x_raw * (1.0 - sm) + sensory_override.to(dtype=amp_dt) * sm

        u_cur = self.in_norm(x_raw.float()).to(dtype=amp_dt)
        init_u_prev = init_state["u_prev"].to(device=idx.device) if (init_state is not None and "u_prev" in init_state) else None
        init_u_prev2 = init_state["u_prev2"].to(device=idx.device) if (init_state is not None and "u_prev2" in init_state) else None
        if init_u_prev is not None:
            u0 = init_u_prev.to(dtype=amp_dt)
            u00 = init_u_prev2.to(dtype=amp_dt) if init_u_prev2 is not None else torch.zeros_like(u0)
            if init_keep0 is not None:
                k0_dt = init_keep0.to(dtype=amp_dt).unsqueeze(-1)
                u0 = u0 * k0_dt
                u00 = u00 * k0_dt
            u0_s, u00_s = u0.unsqueeze(1), u00.unsqueeze(1)
            if seq_len > 1:
                if cfg.reset_state_on_eos:
                    k1 = (idx[:, :-1] != int(cfg.eos_token_id)).to(dtype=amp_dt).unsqueeze(-1)
                    u_prev = torch.cat([u0_s, u_cur[:, :-1, :] * k1], dim=1)
                else:
                    u_prev = torch.cat([u0_s, u_cur[:, :-1, :]], dim=1)
            else:
                u_prev = u0_s
            if seq_len > 2:
                k01 = (idx[:, :1] != int(cfg.eos_token_id)).to(dtype=amp_dt).unsqueeze(-1) if cfg.reset_state_on_eos else 1.0
                if cfg.reset_state_on_eos:
                    k2 = ((idx[:, :-2] != int(cfg.eos_token_id)) & (idx[:, 1:-1] != int(cfg.eos_token_id))).to(dtype=amp_dt).unsqueeze(-1)
                    u_prev2 = torch.cat([u00_s, u0_s * k01, u_cur[:, :-2, :] * k2], dim=1)
                else:
                    u_prev2 = torch.cat([u00_s, u0_s * k01, u_cur[:, :-2, :]], dim=1)
            elif seq_len == 2:
                k01 = (idx[:, :1] != int(cfg.eos_token_id)).to(dtype=amp_dt).unsqueeze(-1) if cfg.reset_state_on_eos else 1.0
                u_prev2 = torch.cat([u00_s, u0_s * k01], dim=1)
            else:
                u_prev2 = u00_s
        else:
            if cfg.reset_state_on_eos and seq_len > 1:
                k1 = (idx[:, :-1] != int(cfg.eos_token_id)).to(dtype=amp_dt).unsqueeze(-1)
                u_prev = torch.cat([torch.zeros_like(u_cur[:, :1, :]), u_cur[:, :-1, :] * k1], dim=1)
            else:
                u_prev = torch.cat([torch.zeros_like(u_cur[:, :1, :]), u_cur[:, :-1, :]], dim=1)
            if cfg.reset_state_on_eos and seq_len > 2:
                k2 = ((idx[:, :-2] != int(cfg.eos_token_id)) & (idx[:, 1:-1] != int(cfg.eos_token_id))).to(dtype=amp_dt).unsqueeze(-1)
                u_prev2 = torch.cat([torch.zeros_like(u_cur[:, :2, :]), u_cur[:, :-2, :] * k2], dim=1)
            else:
                u_prev2 = torch.cat([torch.zeros_like(u_cur[:, :2, :]), u_cur[:, :-2, :]], dim=1)
        x_in = x_raw + 0.35 * self.local_kinematics(torch.cat([u_cur, u_cur - u_prev, u_prev - u_prev2], dim=-1))

        with torch.amp.autocast(device_type="cuda", enabled=False):
            xf = x_in.float()
            xr32 = x_raw.float()
            idx_f = idx.reshape(-1)
            ter_t = self.grown_ter_ids[idx_f]
            wt_t = F.normalize(self.grown_syn_w[idx_f].float(), dim=-1, eps=1e-6)
            ax_t = self.cort_axon_coord[ter_t].float()
            s_base = F.normalize((ax_t * wt_t.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6).view(bsz, seq_len, D_sym)
            s_sub_seq = F.normalize((s_base + 0.20 * self.sym_refine(xr32)).view(bsz, seq_len, K_e, D_sub), dim=-1, eps=1e-6)
            s_seq = (s_sub_seq / math.sqrt(float(K_e))).reshape(bsz, seq_len, D_sym)

            use_hub_qkn = bool(getattr(cfg, "use_hub_qk_norm", False))
            wq_raw = self.hub_write_q(xf)
            if use_hub_qkn:
                wq_c = wq_raw - wq_raw.mean(dim=-1, keepdim=True)
                sk_raw = self.hub_slot_keys.float()
                sk_c = sk_raw - sk_raw.mean(dim=-1, keepdim=True)
                wq = F.normalize(wq_c, dim=-1, eps=1e-6)
                sk = F.normalize(sk_c, dim=-1, eps=1e-6)
                slot_temp = torch.exp(self.hub_slot_log_temp.float()).clamp(0.5, 16.0)
            else:
                wq = F.normalize(wq_raw, dim=-1)
                sk = F.normalize(self.hub_slot_keys.float(), dim=-1)
                slot_temp = torch.exp(self.hub_slot_log_temp.float()).clamp(0.5, 50.0)
            slot_scores = (wq @ sk.t()) * slot_temp
            if self.use_hub_sparse_threshold:
                w_slot = hub_sparse_threshold_weights(slot_scores, self.hub_write_theta)
            else:
                w_slot = F.softmax(slot_scores, dim=-1)
            if bool(getattr(self, "_capture_live_telemetry", False)):
                self._live_eval_hub_slot_probs = w_slot.detach().float().reshape(-1, w_slot.size(-1)).mean(dim=0)
            w_gate = torch.sigmoid(self.hub_write_gate(xf))
            v_wr = self.hub_write_v(torch.cat([xr32, s_seq], dim=-1))
            q_rd_raw = self.hub_read_q(xf)
            q_an_raw = self.anchor_hub_q(xf)
            phi_w = math.pi * torch.tanh(self.phase_write_proj(xf))
            phi_r = math.pi * torch.tanh(self.phase_read_proj(xf))
            v_wr = apply_so2_phase_rotor(v_wr, torch.cos(phi_w), torch.sin(phi_w))
            q_rd = apply_so2_phase_rotor(q_rd_raw, torch.cos(phi_r), torch.sin(phi_r)).view(bsz, seq_len, H, Dh)
            q_an = apply_so2_phase_rotor(q_an_raw, torch.cos(phi_r), torch.sin(phi_r)).view(bsz, seq_len, H, Dh)
            if use_hub_qkn:
                q_rd = F.rms_norm(q_rd, (Dh,), eps=1e-6)
                q_an = F.rms_norm(q_an, (Dh,), eps=1e-6)
            v_write = torch.cat([v_wr, s_seq], dim=-1)
            int_f = torch.sigmoid(self.int_forget(xf))
            int_u = torch.sigmoid(self.int_input_g(xf)) * torch.tanh(self.int_u(xf))

            if cfg.reset_state_on_eos:
                is_eos = (idx == int(cfg.eos_token_id)).unsqueeze(-1)
                w_slot = torch.where(is_eos, torch.ones_like(w_slot), w_slot)
                w_gate = torch.where(is_eos, torch.ones_like(w_gate), w_gate)
                v_write = torch.where(is_eos, torch.zeros_like(v_write), v_write)
                if doc_keep is not None:
                    int_f = int_f * doc_keep.unsqueeze(-1)

            init_hub_st = init_state["hub_state"].to(device=idx.device) if (init_state is not None and "hub_state" in init_state) else None
            if init_hub_st is not None and init_keep0 is not None:
                init_hub_st = init_hub_st * init_keep0.view(bsz, 1, 1)
            init_c_st = init_state["c_state"].to(device=idx.device) if (init_state is not None and "c_state" in init_state) else None
            c_seq = triton_linear_recurrence(int_f, int_u, init_state=init_c_st)
            hub_surp_ema_fin: Optional[torch.Tensor] = None
            if bool(getattr(self, "_use_hub_surprise_write", False)):
                init_hs_ema = (
                    init_state["hub_surp_ema"].to(device=idx.device)
                    if (init_state is not None and "hub_surp_ema" in init_state)
                    else None
                )
                is_eos_ref = (idx == int(cfg.eos_token_id)).unsqueeze(-1) if cfg.reset_state_on_eos else None
                w_gate, hub_surp_ema_fin = self._apply_hub_surprise_gate_seq(
                    w_gate, xf, c_seq, init_c_st, init_hs_ema, doc_keep, cfg.reset_state_on_eos, is_eos_ref,
                )
            hub_k_w_eff = self.hub_k_proj.weight.float()
            if use_hub_qkn:
                hub_k_w_eff = F.rms_norm(hub_k_w_eff, (hub_k_w_eff.size(-1),), eps=1e-6)
            if capture_final_state:
                hub_read, sym_heads, h_hub_fin = fast_tc_spatial_hub_scan(
                    w_slot, w_gate, v_write, q_rd,
                    hub_k_w_eff, self.hub_v_proj.weight.float(),
                    d_hub=cfg.d_hub, q_anchor=q_an, tc_dtype=amp_dt,
                    init_hub_state=init_hub_st, return_final_hub_state=True,
                    use_sparse_threshold=self.use_hub_sparse_threshold,
                    read_theta=self.hub_read_theta,
                    anchor_theta=self.hub_anchor_theta,
                )
            else:
                hub_read, sym_heads = fast_tc_spatial_hub_scan(
                    w_slot, w_gate, v_write, q_rd,
                    hub_k_w_eff, self.hub_v_proj.weight.float(),
                    d_hub=cfg.d_hub, q_anchor=q_an, tc_dtype=amp_dt,
                    init_hub_state=init_hub_st, return_final_hub_state=False,
                    use_sparse_threshold=self.use_hub_sparse_threshold,
                    read_theta=self.hub_read_theta,
                    anchor_theta=self.hub_anchor_theta,
                )
                h_hub_fin = None
            hub_read = apply_so2_phase_rotor(hub_read, torch.cos(phi_r), -torch.sin(phi_r))
            if self.use_hub_headwise_gate and self.hub_head_gate is not None:
                g_hub = 2.0 * torch.sigmoid(F.linear(xf, self.hub_head_gate.weight.float(), self.hub_head_gate.bias.float()))
                hub_read = (hub_read.view(bsz, seq_len, H, Dh) * g_hub.unsqueeze(-1)).reshape(bsz, seq_len, cfg.d_hub)
                if bool(getattr(self, "_capture_live_telemetry", False)):
                    self._live_eval_hub_head_gate = g_hub.detach()
            if ablate_hub:
                hub_read = torch.zeros_like(hub_read)
                sym_heads = torch.zeros_like(sym_heads)

        h_ctx_step = 0.5 * self.hub_to_ctx(hub_read.to(dtype=amp_dt))
        x_ctx = x_in + h_ctx_step
        with torch.amp.autocast(device_type="cuda", enabled=False):
            xc32 = x_ctx.float()
            init_B_st = init_state["B_state"].to(device=idx.device) if (init_state is not None and "B_state" in init_state) else None
            init_e_st = init_state["e_state"].to(device=idx.device) if (init_state is not None and "e_state" in init_state) else None
            B_flat: Optional[torch.Tensor] = None
            B_fin: Optional[torch.Tensor] = None
            e_fin: Optional[torch.Tensor] = None
            if not self.use_bt_two_stage_deep_write:
                gk_eff, bt, ge, dec, v_sub_seq = self._compute_endo_gates_and_v(xc32, s_sub_seq)
                k_sub_seq = self._compute_bt_contextual_key(xc32, s_sub_seq)
                v_eff_seq = v_sub_seq if v_sub_seq is not None else (
                    s_sub_seq if (self.use_bt_contextual_key or self.use_bt_head_selective_recall) else None
                )
                if bool(getattr(self, "_use_bt_surprise_write", False)):
                    v_sp = v_sub_seq if v_sub_seq is not None else s_sub_seq
                    g_bt = self._compute_bt_surprise_gate(hub_read, v_sp, ndim_bt=bt.ndim)
                    bt = bt * g_bt
                    if bool(getattr(self, "use_surprise_gated_key_elig", False)):
                        gk_eff, ge = self._apply_bt_key_elig_surprise_gate(gk_eff, ge, g_bt)
                if capture_final_state:
                    B_flat, e_flat, B_fin, e_fin = batched_multihead_endo_scan(
                        k_sub_seq, gk_eff, bt, ge, dec, doc_keep=doc_keep,
                        init_B=init_B_st, init_e=init_e_st, return_final_state=True,
                        v_sub_seq=v_eff_seq,
                    )
                else:
                    B_flat, e_flat = batched_multihead_endo_scan(
                        k_sub_seq, gk_eff, bt, ge, dec, doc_keep=doc_keep,
                        init_B=init_B_st, init_e=init_e_st, return_final_state=False,
                        v_sub_seq=v_eff_seq,
                    )
                    B_fin = e_fin = None
                if ablate_bt:
                    B_flat = torch.zeros_like(B_flat)
                    e_flat = torch.zeros_like(e_flat)
            else:
                e_flat = torch.zeros((m_tok, D_sym), device=idx.device, dtype=torch.float32)

            hw = F.softmax(self.anchor_head_w(xc32), dim=-1).unsqueeze(-1)
            sym_hub = (sym_heads * hw).sum(dim=2).reshape(m_tok, D_sym)
            q_dir_ref = (xf if self.use_clean_bt_query else xc32).reshape(m_tok, -1)
            sym_dir = F.normalize(self.anchor_direct_q(q_dir_ref), dim=-1, eps=1e-5)
            p_sub = self._compute_anchor_p_sub(xc32.reshape(m_tok, -1), sym_hub, e_flat, sym_dir)
            q_bt = p_sub
            z_sub = c_seq.reshape(m_tok, D_int)

        x_s = x_ctx.reshape(m_tok, cfg.d_embed)
        ctx_s = torch.cat([x_s, z_sub.to(dtype=amp_dt)], dim=-1)
        ctx32_s = ctx_s.float()

        h_l0 = self.l0_in(ctx_s).view(m_tok, W, d).permute(1, 0, 2)
        h_base = (self.bg_low(ctx_s) @ self.bg_high.to(dtype=amp_dt)).view(m_tok, P, d).permute(1, 0, 2)
        h_sub = _AddL0PrefixFn.apply(h_base, h_l0)

        if self.use_sensorimotor_mirror_territory:
            mir_drive = (torch.tanh(self.mirror_in_proj(x_s).float()) * torch.tanh(self.mirror_gain)).to(dtype=amp_dt)
            h_mpd0 = h_sub.permute(1, 0, 2).contiguous().view(m_tok, P * d)
            h_mpd0.scatter_add_(1, ter_t, mir_drive)
            h_sub = h_mpd0.view(m_tok, P, d).permute(1, 0, 2).contiguous()

        h_tick0_vres: Optional[torch.Tensor] = h_sub if (self.use_tick0_cortical_vres and self.tick0_vres_alpha is not None) else None
        vres_col_scale: Optional[torch.Tensor] = self._compute_tick0_vres_col_scale(amp_dt)

        f_cort_cm: Optional[torch.Tensor] = None
        g_scale_cm: Optional[torch.Tensor] = None
        cort_fin: Optional[torch.Tensor] = None
        if self.use_cortical_cross_token_memory:
            with torch.amp.autocast(device_type="cuda", enabled=False):
                g_tok = torch.sigmoid(self.cort_mem_gate(xf)).unsqueeze(-1)
                lam_p = torch.sigmoid(self.cort_mem_decay_logit).view(1, 1, P, self.d_cort_mem)
                f_raw_cm, g_raw_cm = self._compute_cort_mem_gates(g_tok, lam_p)
                f_cort_cm = f_raw_cm.reshape(bsz, seq_len, P * self.d_cort_mem)
                if doc_keep is not None:
                    f_cort_cm = f_cort_cm * doc_keep.unsqueeze(-1)
                g_scale_cm = g_raw_cm.reshape(bsz, seq_len, P * self.d_cort_mem)
                if not self.use_inter_tick_cort_mem:
                    h0_f = h_sub.float()
                    w_drive = torch.bmm(h0_f, self.cort_mem_write.float())
                    w_seq = w_drive.permute(1, 0, 2).reshape(bsz, seq_len, P * self.d_cort_mem)
                    u_cort = g_scale_cm * torch.tanh(w_seq)
                    init_cm_flat = (
                        init_state["cort_mem"].to(device=idx.device).float().reshape(bsz, P * self.d_cort_mem)
                        if (init_state is not None and "cort_mem" in init_state)
                        else None
                    )
                    m_cort_seq = triton_linear_recurrence(f_cort_cm, u_cort, init_state=init_cm_flat)
                    m0_col = init_cm_flat.unsqueeze(1) if init_cm_flat is not None else torch.zeros_like(m_cort_seq[:, :1, :])
                    m_prev = torch.cat([m0_col, m_cort_seq[:, :-1, :]], dim=1)
                    if doc_keep is not None:
                        m_prev = m_prev * doc_keep.unsqueeze(-1)
                    if capture_final_state:
                        cort_fin = m_cort_seq[:, -1].detach().view(bsz, P, self.d_cort_mem)
                    m_pmd = m_prev.reshape(m_tok, P, self.d_cort_mem).permute(1, 0, 2).contiguous()
                    dend_carry = torch.bmm(m_pmd, self.cort_mem_read.float()).to(dtype=amp_dt)
                    if not ablate_cort_mem:
                        h_sub = h_sub + dend_carry

        if capture_final_state:
            with torch.no_grad():
                st_out: Dict[str, torch.Tensor] = {
                    "prev_tok": idx[:, -1].detach().clone(),
                    "u_prev": u_cur[:, -1].detach().clone(),
                    "u_prev2": u_prev[:, -1].detach().clone(),
                    "hub_state": h_hub_fin.detach() if h_hub_fin is not None else torch.zeros((bsz, cfg.m_hub, 2 * cfg.d_hub + D_sym), device=idx.device, dtype=torch.float32),
                    "c_state": c_seq[:, -1].detach().clone(),
                    "B_state": B_fin.detach() if B_fin is not None else torch.zeros((bsz, K_e, D_sub, D_sub), device=idx.device, dtype=torch.float32),
                    "e_state": e_fin.detach() if e_fin is not None else torch.zeros((bsz, K_e, D_sub), device=idx.device, dtype=torch.float32),
                }
                if cort_fin is not None:
                    st_out["cort_mem"] = cort_fin
                if hub_surp_ema_fin is not None:
                    st_out["hub_surp_ema"] = hub_surp_ema_fin
                self._last_stream_state = st_out

        col_align_dt = self.col_align.to(dtype=amp_dt)
        edge_w_dt, edge_b_dt = self.edge_router_w.to(dtype=amp_dt), self.edge_router_b.to(dtype=amp_dt)
        gru_w_dt, gru_b_dt = self.gru_w.to(dtype=amp_dt), self.gru_b.to(dtype=amp_dt)
        mlp_gu_dt, mlp_down_dt = self.effective_mlp_weights(amp_dt)

        vg_max = float(getattr(cfg, "voltage_gain_max", 20.0))
        w_grown_scaled = self.grown_syn_w.float() * self.grown_voltage_gain.clamp(0.5, vg_max)
        rbias_dt = self.resting_bias.to(dtype=amp_dt).unsqueeze(0)

        n_ticks = forced_max_ticks if forced_max_ticks is not None else cfg.max_ticks
        rem_p = torch.ones((m_tok,), device=idx.device, dtype=torch.float32)
        exp_t_s = torch.zeros((m_tok,), device=idx.device, dtype=torch.float32)
        volt_s = torch.zeros((m_tok, cfg.vocab_size), device=idx.device, dtype=torch.float32)
        h_agg_r160: Optional[torch.Tensor] = (
            torch.zeros((P, m_tok, d), device=idx.device, dtype=torch.float32)
            if (self.use_r160_local_readout and torch.is_grad_enabled() and targets is not None)
            else None
        )
        last_dist_energy: Optional[torch.Tensor] = None
        last_h_fin_n: Optional[torch.Tensor] = None
        next_normed_dist: Optional[torch.Tensor] = None
        cap_live = bool(getattr(self, "_capture_live_telemetry", False))
        eval_dist_hist = torch.zeros((D,), device=idx.device, dtype=torch.float32) if cap_live else None
        eval_ever_act_dist = torch.zeros((m_tok, D), device=idx.device, dtype=torch.bool) if cap_live else None
        acc_wm_ref = bool(accumulate_wm_plasticity) and bool(getattr(self, "use_dynamic_white_matter", False)) and (targets is not None)
        wm_act_d_ref = torch.zeros((D, m_tok), device=idx.device, dtype=torch.float32) if acc_wm_ref else None
        wm_err_vec_ref: Optional[torch.Tensor] = None
        ti_a_prev_ref: Optional[torch.Tensor] = None
        ti_flux_prev_ref: Optional[torch.Tensor] = None
        ti_act_sum_ref: Optional[torch.Tensor] = (
            torch.zeros((m_tok,), device=idx.device, dtype=torch.float32) if self.use_threshold_ignition else None
        )
        ti_err_sum_ref: Optional[torch.Tensor] = (
            torch.zeros((m_tok,), device=idx.device, dtype=torch.float32)
            if (self.use_threshold_ignition and self.use_predictive_residual_backflow)
            else None
        )
        ti_fb_sum_ref = torch.zeros((), device=idx.device, dtype=torch.float32)

        for tick in range(n_ticks):
            exp_t_s = exp_t_s + rem_p
            if self.use_normed_dist_feat:
                if next_normed_dist is not None:
                    dist_feat = next_normed_dist
                else:
                    h_n0 = safe_rms_norm_3d(h_sub, self.norm_w).to(dtype=amp_dt)
                    dist_feat = torch.bmm(h_n0, col_align_dt).view(D, P_d, m_tok, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_tok, D * d_ca)
            else:
                dist_feat = torch.bmm(h_sub, col_align_dt).view(D, P_d, m_tok, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_tok, D * d_ca)

            if tick == 0 and torch.is_grad_enabled():
                self._last_rb_dist_feat = dist_feat[:2048].detach()
                self._last_rb_x_s = x_s[:2048].detach()
                self._last_rb_valid_mask = None

            h_ctrl = self.aligned_ctrl_proj(dist_feat).float()
            ctrl32 = torch.cat([h_ctrl, ctx32_s, p_sub, z_sub], dim=-1)

            if self.use_predictive_residual_backflow:
                pred_x = self.topdown_ctx_pred(dist_feat.detach()).detach()
                err_vec = x_s - pred_x
                if wm_act_d_ref is not None and tick == 0:
                    wm_err_vec_ref = err_vec.detach()
                err_energy = err_vec.float().pow(2).mean(dim=-1).add(1e-8).sqrt()
            else:
                err_vec = None
                err_energy = torch.zeros((m_tok,), device=idx.device, dtype=torch.float32)

            with torch.amp.autocast(device_type="cuda", enabled=False):
                if self.use_bt_two_stage_deep_write and tick == 0:
                    raw_hop = torch.zeros_like(p_sub)
                else:
                    q_cur = self._compute_bt_query(q_bt, p_sub, tick, h_ctrl=h_ctrl)
                    assert B_flat is not None
                    raw_hop = torch.matmul(B_flat, q_cur.view(m_tok, K_e, D_sub, 1)).squeeze(-1).reshape(m_tok, D_sym)
                p_sub = self._compute_bt_hop_update(raw_hop, p_sub, ctrl32)
                z_sub = z_sub - self.charge_step(ctrl32)
                ax_T = F.normalize(self.cort_axon_coord.float(), dim=-1, eps=1e-6).t().to(dtype=amp_dt)
                raw_axon = (p_sub.to(dtype=amp_dt) @ ax_T).view(m_tok, P, d)
                raw_dist_ref = self.district_router(ctrl32)
                if self._active_ti_axon_wake:
                    e_axon = raw_axon.float().view(m_tok, D, P_d, d).pow(2).mean(dim=(2, 3)).add(1e-8).sqrt()
                    e_axon_c = e_axon - e_axon.mean(dim=-1, keepdim=True)
                    if raw_dist_ref.size(-1) > D:
                        raw_dist_ref = torch.cat(
                            [raw_dist_ref[:, :D] + self.ti_axon_wake_alpha.float() * e_axon_c, raw_dist_ref[:, D:]],
                            dim=-1,
                        )
                    else:
                        raw_dist_ref = raw_dist_ref + self.ti_axon_wake_alpha.float() * e_axon_c
                ti_reflex_z_ref: Optional[torch.Tensor] = None
                if self._active_ti_err_stats:
                    if self.training and torch.is_grad_enabled():
                        with torch.no_grad():
                            ee_det = err_energy.detach().float()
                            self._ti_err_acc_sum.add_(ee_det.sum())
                            self._ti_err_acc_sq_sum.add_(ee_det.pow(2).sum())
                            self._ti_err_acc_cnt.add_(float(ee_det.numel()))
                    err_z = (
                        (err_energy - self.ti_err_ema_mean.float())
                        / self.ti_err_ema_var.float().clamp(min=1e-4).sqrt()
                    ).clamp(-4.0, 4.0)
                    if self._active_ti_err_ignite:
                        raw_dist_ref = raw_dist_ref + self.ti_err_ignite_alpha.float() * err_z.unsqueeze(-1)
                    if self._active_ti_reflex:
                        rz_ref = self._compute_ti_reflex_pulse(err_z, ti_a_prev_ref)
                        if self._active_ti_norm_reflex:
                            ti_reflex_z_ref = rz_ref
                        else:
                            raw_dist_ref = raw_dist_ref + float(self.ti_reflex_gain) * rz_ref
                ti_flux_z_ref: Optional[torch.Tensor] = None
                if self._active_ti_flux_reflex and tick >= 1 and ti_flux_prev_ref is not None:
                    if self.training and torch.is_grad_enabled():
                        with torch.no_grad():
                            fp_det = ti_flux_prev_ref.detach().float()
                            self._ti_flux_acc_sum.add_(fp_det.sum())
                            self._ti_flux_acc_sq_sum.add_(fp_det.pow(2).sum())
                            self._ti_flux_acc_cnt.add_(float(fp_det.numel()))
                    ti_flux_z_ref = (
                        (ti_flux_prev_ref - self.ti_flux_ema_mean.float())
                        / self.ti_flux_ema_var.float().add(1e-4).sqrt()
                    ).clamp(-3.0, 3.0)
                ti_mask_ref: Optional[torch.Tensor] = None
                ti_gates_ref: Optional[torch.Tensor] = None
                if self.use_threshold_ignition:
                    ti_mask_ref, ti_gates_ref, ti_a_prev_ref, fb_ref = self._compute_threshold_ignition_routing(
                        raw_dist_ref, ti_a_prev_ref, record_homeo=True, allow_auto_calibrate=True,
                        reflex_z=ti_reflex_z_ref, flux_z=ti_flux_z_ref,
                    )
                    if ti_act_sum_ref is not None:
                        ti_act_sum_ref = ti_act_sum_ref + ti_mask_ref.detach().float().sum(dim=-1)
                    if ti_err_sum_ref is not None:
                        ti_err_sum_ref = ti_err_sum_ref + err_energy.detach().float()
                    ti_fb_sum_ref = ti_fb_sum_ref + fb_ref
                    dist_scores = raw_dist_ref
                else:
                    dist_scores = self.apply_homeostatic_districts(raw_dist_ref)
                if eval_dist_hist is not None:
                    if self.use_threshold_ignition and ti_mask_ref is not None:
                        eval_dist_hist.add_(ti_mask_ref.detach().float().sum(dim=0))
                        if eval_ever_act_dist is not None:
                            eval_ever_act_dist.logical_or_(ti_mask_ref.detach() & (rem_p > 0.01).unsqueeze(1))
                    else:
                        topd_ev = dist_scores.detach().topk(cfg.k_active_districts, dim=-1).indices
                        eval_dist_hist.add_(torch.bincount(topd_ev.reshape(-1), minlength=D).float())
                        if eval_ever_act_dist is not None:
                            act_m = (rem_p > 0.01).unsqueeze(1).expand_as(topd_ev)
                            eval_ever_act_dist.scatter_(1, topd_ev, act_m | eval_ever_act_dist.gather(1, topd_ev))
                if wm_act_d_ref is not None:
                    if self.use_threshold_ignition and ti_mask_ref is not None:
                        wm_act_d_ref.add_(ti_mask_ref.detach().t().float() * rem_p.detach().unsqueeze(0))
                    else:
                        topd_wm = dist_scores.detach().topk(cfg.k_active_districts, dim=-1).indices
                        wm_act_d_ref.scatter_add_(
                            0,
                            topd_wm.t(),
                            rem_p.detach().unsqueeze(0).expand(cfg.k_active_districts, m_tok),
                        )

            if self.use_predictive_residual_backflow:
                l0_re = (
                    self.ptr_to_l0(torch.cat([p_sub, z_sub], dim=-1).to(dtype=amp_dt))
                    + torch.tanh(self.err_gain).to(dtype=amp_dt) * self.err_inject_l0(err_vec)
                ).view(m_tok, W, d).permute(1, 0, 2)
            else:
                l0_re = self.ptr_to_l0(torch.cat([p_sub, z_sub], dim=-1).to(dtype=amp_dt)).view(m_tok, W, d).permute(1, 0, 2)

            h_axon = (torch.tanh(self.axon_reinject_gain).to(dtype=amp_dt) * raw_axon).permute(1, 0, 2)
            h_in_tick = (
                (h_sub + vres_col_scale * h_tick0_vres)
                if (tick >= 1 and h_tick0_vres is not None and vres_col_scale is not None)
                else h_sub
            )
            h_pre = _AddL0PrefixFn.apply(h_in_tick + h_axon, l0_re)

            _ti_kw_ref = (
                {"active_mask": ti_mask_ref, "active_gates": ti_gates_ref}
                if self.use_threshold_ignition
                else {}
            )
            h_sub, _ = cortical_step_with_dendritic_and_hebbian(
                h_pre, dist_scores, self.in_nbrs, self.norm_w, edge_w_dt, edge_b_dt,
                gru_w_dt, gru_b_dt, self.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
                dend_u=self.dend_u, dend_v=self.dend_v, dend_gamma=self.dend_gamma,
                n_districts=D, k_active_districts=cfg.k_active_districts,
                symmetric_dendritic=True,
                ablate_lateral_edges=ablate_lateral_edges,
                **_ti_kw_ref,
            )

            h_fin_n = safe_rms_norm_3d(h_sub, self.norm_w)
            dist_fin_3d = torch.bmm(h_fin_n, col_align_dt).view(D, P_d, m_tok, d_ca).mean(dim=1)
            dist_fin = dist_fin_3d.permute(1, 0, 2).reshape(m_tok, D * d_ca)
            flux_t = (
                (dist_fin.detach().float() - dist_feat.detach().float()).pow(2).mean(dim=-1).sqrt()
                if (self.flux_halt_drive is not None or self._active_ti_flux_reflex)
                else 0.0
            )
            if self._active_ti_flux_reflex and torch.is_tensor(flux_t):
                ti_flux_prev_ref = flux_t
            next_normed_dist = dist_fin
            last_dist_energy = dist_fin_3d.float().pow(2).mean(dim=-1).t()
            last_h_fin_n = h_fin_n

            h_mpd = h_fin_n.permute(1, 0, 2).reshape(m_tok, P * d)
            v_grown = torch.zeros((m_tok, cfg.vocab_size), device=idx.device, dtype=torch.float32)
            for ki in range(self.k_grown):
                v_grown = v_grown + h_mpd[:, self.grown_ter_ids[:, ki]].float() * w_grown_scaled[:, ki].unsqueeze(0)
            v_tick = v_grown + rbias_dt.float()
            if tick == 0:
                err_e_tick0_ref = err_energy.detach()

            with torch.amp.autocast(device_type="cuda", enabled=False):
                if bool(getattr(cfg, "use_epistemic_homeo_skimming", False)):
                    if tick == n_ticks - 1:
                        qt = torch.ones_like(rem_p)
                    else:
                        sc_ref = float(getattr(cfg, "logit_reversal_softcap", 0.0))
                        v_eff_r = (sc_ref * torch.tanh(v_tick / sc_ref)) if sc_ref > 0.0 else v_tick
                        lse_r = torch.logsumexp(v_eff_r.detach(), dim=-1)
                        t2_vals_r, t2_idx_r = torch.topk(v_eff_r.detach(), k=2, dim=-1)
                        vg1_r = v_grown.detach().gather(1, t2_idx_r[:, :1]).squeeze(1)
                        qt = self.compute_epistemic_homeo_qt(
                            lse_r, t2_vals_r[:, 0], t2_vals_r[:, 1], vg1_r, err_energy, flux_t, tick
                        )
                else:
                    top2 = torch.topk(v_tick, k=2, dim=-1).values
                    ch_mod = self.charge_halt_proj(z_sub).squeeze(-1)
                    flux_term = (0.25 * F.softplus(self.flux_halt_drive.float()) * flux_t) if self.flux_halt_drive is not None else 0.0
                    if self.use_divisive_prob_halting:
                        lse_det = torch.logsumexp(v_tick, dim=-1).detach()
                        v1_p = torch.exp((top2[:, 0] - lse_det).clamp(max=0.0))
                        v2_p = torch.exp((top2[:, 1] - lse_det).clamp(max=0.0))
                        gap_phys = v1_p - v2_p
                        err_term = 0.16 * F.softplus(self.err_halt_drive) * err_energy if self.use_predictive_residual_backflow else 0.0
                        theta_eff = cfg.halt_theta_min + torch.sigmoid(self.fire_theta) * cfg.halt_theta_span + err_term + flux_term
                        beta = self.fire_beta.clamp(1.2, 10.0)
                        qt_raw = torch.sigmoid(6.0 * beta * (gap_phys - theta_eff) + 0.20 * ch_mod)
                    else:
                        v1_p = torch.tanh(top2[:, 0] / self.e_max_reversal)
                        v2_p = torch.tanh(top2[:, 1] / self.e_max_reversal)
                        gap_phys = v1_p - v2_p
                        err_term = 0.30 * F.softplus(self.err_halt_drive) * err_energy if self.use_predictive_residual_backflow else 0.0
                        theta_eff = torch.sigmoid(self.fire_theta) * 0.55 + err_term + flux_term
                        beta = self.fire_beta.clamp(0.6, 8.0)
                        qt_raw = torch.sigmoid(4.0 * beta * (gap_phys - theta_eff) + 0.25 * ch_mod)

                    qt = torch.ones_like(rem_p) if (tick == n_ticks - 1) else qt_raw
                early_break_ref = False
                if hard_early_exit_thresh is not None and float(hard_early_exit_thresh) > 0.0 and tick < n_ticks - 1:
                    thr_ee = float(hard_early_exit_thresh)
                    cum_halt = 1.0 - rem_p * (1.0 - qt)
                    halt_now = (qt >= thr_ee) | (cum_halt >= thr_ee)
                    qt = torch.where(halt_now, torch.ones_like(qt), qt)
                    if (
                        (not self.use_inter_tick_cort_mem)
                        and (not accumulate_hebbian_growth)
                        and (not acc_wm_ref)
                        and (eval_dist_hist is None)
                        and not (idx.is_cuda and torch.cuda.is_current_stream_capturing())
                    ):
                        early_break_ref = bool((rem_p * (1.0 - qt) <= 1.0e-6).all().item())
                ph = rem_p * qt
                volt_s = volt_s + v_tick * ph.unsqueeze(1)
                if h_agg_r160 is not None:
                    h_agg_r160 = h_agg_r160 + h_fin_n.float() * ph.view(1, m_tok, 1)
                rem_p = rem_p * (1.0 - qt)
                if self.use_bt_two_stage_deep_write and tick == 0:
                    dist_post0 = (
                        dist_fin
                        if self.use_normed_dist_feat
                        else torch.bmm(h_sub, col_align_dt).view(D, P_d, m_tok, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_tok, D * d_ca)
                    )
                    h_ctrl_0 = F.linear(dist_post0, self.aligned_ctrl_proj.weight.to(dtype=dist_post0.dtype)).float()
                    deep_ctx = self._compute_bt_deep_ctx(xc32, h_ctrl_0)
                    gk_eff, bt, ge, dec, v_sub_seq = self._compute_endo_gates_and_v(deep_ctx, s_sub_seq)
                    ge = self._apply_bt_deep_dyn_ge(ge, h_ctrl_0, bsz, seq_len=seq_len)
                    k_sub_seq = self._compute_bt_contextual_key(deep_ctx, s_sub_seq)
                    v_eff_seq = v_sub_seq if v_sub_seq is not None else (
                        s_sub_seq if (self.use_bt_contextual_key or self.use_bt_head_selective_recall) else None
                    )
                    if bool(getattr(self, "_use_bt_surprise_write", False)):
                        v_sp = v_sub_seq if v_sub_seq is not None else s_sub_seq
                        g_bt = self._compute_bt_surprise_gate(hub_read, v_sp, ndim_bt=bt.ndim)
                        bt = bt * g_bt
                    if self.bt_memory_mode == "deltaproduct_nh2":
                        from weave.v4_memory_ops import deltaproduct_nh2_scan
                        assert self.dp_k2_proj is not None and self.dp_bt2_gate is not None
                        k2_seq = self.dp_k2_proj(deep_ctx).view(bsz, seq_len, K_e, D_sub)
                        bt2_seq = 1.8 * torch.sigmoid(self.dp_bt2_gate(deep_ctx))
                        v_dp = v_eff_seq if v_eff_seq is not None else s_sub_seq
                        if capture_final_state:
                            B_flat, e_flat, B_fin, e_fin = deltaproduct_nh2_scan(
                                k_sub_seq, k2_seq, gk_eff, bt, bt2_seq, ge, dec, v_dp,
                                doc_keep=doc_keep, init_B=init_B_st, init_e=init_e_st, return_final_state=True,
                            )
                            if hasattr(self, "_last_stream_state") and isinstance(self._last_stream_state, dict):
                                self._last_stream_state["B_state"] = B_fin.detach()
                                self._last_stream_state["e_state"] = e_fin.detach()
                        else:
                            B_flat, e_flat = deltaproduct_nh2_scan(
                                k_sub_seq, k2_seq, gk_eff, bt, bt2_seq, ge, dec, v_dp,
                                doc_keep=doc_keep, init_B=init_B_st, init_e=init_e_st, return_final_state=False,
                            )
                        if ablate_bt:
                            B_flat = torch.zeros_like(B_flat)
                            e_flat = torch.zeros_like(e_flat)
                    else:
                        if capture_final_state:
                            B_flat, e_flat, B_fin, e_fin = batched_multihead_endo_scan(
                                k_sub_seq, gk_eff, bt, ge, dec, doc_keep=doc_keep,
                                init_B=init_B_st, init_e=init_e_st, return_final_state=True,
                                v_sub_seq=v_eff_seq,
                            )
                            if hasattr(self, "_last_stream_state") and isinstance(self._last_stream_state, dict):
                                self._last_stream_state["B_state"] = B_fin.detach()
                                self._last_stream_state["e_state"] = e_fin.detach()
                        else:
                            B_flat, e_flat = batched_multihead_endo_scan(
                                k_sub_seq, gk_eff, bt, ge, dec, doc_keep=doc_keep,
                                init_B=init_B_st, init_e=init_e_st, return_final_state=False,
                                v_sub_seq=v_eff_seq,
                            )
                        if ablate_bt:
                            B_flat = torch.zeros_like(B_flat)
                            e_flat = torch.zeros_like(e_flat)
                    p_sub = self._compute_anchor_p_sub(xc32.reshape(m_tok, -1), sym_hub, e_flat, sym_dir)
                    q_bt = p_sub
                if early_break_ref:
                    break

            # R125 Inter-Tick Cross-Token Cortical Memory: carry Tick-k emergent semantics -> next token's Tick-(k+1)!
            if (
                self.use_cortical_cross_token_memory
                and self.use_inter_tick_cort_mem
                and (tick < n_ticks - 1)
                and f_cort_cm is not None
                and g_scale_cm is not None
            ):
                with torch.amp.autocast(device_type="cuda", enabled=False):
                    hk_f = h_sub.float()
                    w_drive = torch.bmm(hk_f, self.cort_mem_write.float())
                    w_seq = w_drive.permute(1, 0, 2).reshape(bsz, seq_len, P * self.d_cort_mem)
                    u_cort = g_scale_cm * torch.tanh(w_seq)
                    m_cort_seq = triton_linear_recurrence(f_cort_cm, u_cort)
                    m_prev = torch.cat([torch.zeros_like(m_cort_seq[:, :1, :]), m_cort_seq[:, :-1, :]], dim=1)
                    if doc_keep is not None:
                        m_prev = m_prev * doc_keep.unsqueeze(-1)
                    m_pmd = m_prev.reshape(m_tok, P, self.d_cort_mem).permute(1, 0, 2).contiguous()
                    dend_carry = torch.bmm(m_pmd, self.cort_mem_read.float()).to(dtype=amp_dt)
                h_sub = h_sub + dend_carry
                next_normed_dist = None

        if accumulate_hebbian_growth and targets is not None and last_dist_energy is not None and last_h_fin_n is not None:
            with torch.no_grad():
                t_flat = targets.reshape(-1)
                valid = (t_flat >= 0) & (t_flat < cfg.vocab_size)
                if loss_mask is not None:
                    valid = valid & (loss_mask.reshape(-1) > 0)
                if hebbian_sample_mask is not None:
                    hm = hebbian_sample_mask
                    if hm.ndim == 1:
                        hm = hm.unsqueeze(1).expand(bsz, seq_len)
                    valid = valid & (hm.reshape(-1) > 0.5)
                if bool(valid.any().item()):
                    tv = t_flat[valid]
                    de = last_dist_energy[valid].detach()
                    h_last_f = last_h_fin_n.detach().float()
                    col_e = h_last_f.pow(2).mean(dim=-1).t()
                    col_e_val = col_e[valid]
                    valid_idx = valid.nonzero(as_tuple=False).squeeze(-1)
                    p_star = W + col_e_val[:, W:].argmax(dim=-1)
                    chan_peak = h_last_f[p_star, valid_idx, :]
                    prof_add = h_last_f[:, valid_idx, :].mean(dim=1)
                    if bool(
                        (
                            torch.isfinite(de).all()
                            & torch.isfinite(col_e_val).all()
                            & torch.isfinite(chan_peak).all()
                            & torch.isfinite(prof_add).all()
                        ).item()
                    ):
                        self.postnatal_district_affinity.index_add_(0, tv, de)
                        self.postnatal_tok_counts.index_add_(0, tv, torch.ones_like(tv, dtype=torch.float32))
                        self.postnatal_col_affinity.index_add_(0, tv, col_e_val)
                        # Single peak non-L0 column channel vector per token (zero cross-column polarity cancellation!)
                        self.postnatal_chan_affinity.index_add_(0, tv, chan_peak)
                        self.postnatal_col_chan_profile.add_(prof_add)

        if wm_act_d_ref is not None and last_h_fin_n is not None:
            self.accumulate_white_matter_plasticity_(
                last_h_fin_n, wm_act_d_ref, x_s, wm_err_vec_ref, targets, loss_mask=loss_mask
            )

        if eval_dist_hist is not None:
            if next_normed_dist is not None:
                self._live_tick4_dist_fin = next_normed_dist.detach().float()
            self._live_tick4_col_rms = h_sub.detach().float().pow(2).mean(dim=-1).sqrt()
            self._live_eval_dist_probs = (eval_dist_hist / eval_dist_hist.sum().clamp(min=1.0)).detach()
            self._live_eval_ever_act_dist = eval_ever_act_dist.detach() if eval_ever_act_dist is not None else None
            self._live_eval_h_fin = safe_rms_norm_3d(h_sub.detach(), self.norm_w).float()

        self.last_exp_ticks_2d = exp_t_s.detach().view(bsz, seq_len)
        self.stage_epistemic_skim_stats_(exp_t_s, locals().get("err_e_tick0_ref", None), loss_mask=loss_mask)
        sc_cap = float(getattr(cfg, "logit_reversal_softcap", 0.0))
        if sc_cap > 0.0:
            volt_s = sc_cap * torch.tanh(volt_s / sc_cap)
        if eval_dist_hist is not None:
            self._live_eval_max_abs_logit = float(volt_s.detach().abs().max().item())
        logits = volt_s.view(bsz, seq_len, cfg.vocab_size)
        burst_loss_ref = torch.zeros((), device=idx.device, dtype=torch.float32)
        if int(getattr(cfg, "multi_pulse_k", 1)) >= 2 and (targets is not None or bool(getattr(self, "_capture_ref_burst_logits", False))):
            burst_loss_ref, v_t2_ref, v_t3_ref = self._compute_multi_pulse_loss(
                idx, targets, loss_mask, volt_s.detach(),
                h_sub, p_sub, z_sub,
                u_cur.reshape(m_tok, cfg.d_embed),
                u_prev.reshape(m_tok, cfg.d_embed),
                h_ctx_step.reshape(m_tok, cfg.d_embed),
                amp_dt, use_turbo_tick=False,
            )
            self._last_ref_burst_logits = (v_t2_ref, v_t3_ref)
        if targets is None:
            if self.use_threshold_ignition and ti_act_sum_ref is not None and n_ticks > 0:
                self._record_threshold_ignition_telemetry_(
                    ti_act_sum_ref / float(n_ticks),
                    ti_fb_sum_ref / float(n_ticks),
                    per_tok_err=(ti_err_sum_ref / float(n_ticks)) if ti_err_sum_ref is not None else None,
                )
            return logits, None

        if self.use_r160_local_readout and torch.is_grad_enabled() and h_agg_r160 is not None:
            ce_raw = self._compute_r160_local_readout_loss(
                h_agg_r160.permute(1, 0, 2).reshape(m_tok, P * d),
                targets.reshape(-1),
                sc_cap,
            )
        else:
            ce_raw = F.cross_entropy(volt_s, targets.reshape(-1), reduction="none")
        if self.use_threshold_ignition and ti_act_sum_ref is not None and n_ticks > 0:
            self._record_threshold_ignition_telemetry_(
                ti_act_sum_ref / float(n_ticks),
                ti_fb_sum_ref / float(n_ticks),
                per_tok_nll=ce_raw,
                per_tok_err=(ti_err_sum_ref / float(n_ticks)) if ti_err_sum_ref is not None else None,
            )
        if eval_dist_hist is not None:
            self._live_eval_ce_per_tok = ce_raw.detach().float()
        if loss_mask is not None:
            mf = loss_mask.reshape(-1).float()
            ce_loss = (ce_raw * mf).sum() / mf.sum().clamp(min=1.0)
        else:
            ce_loss = ce_raw.mean()
        if int(getattr(cfg, "multi_pulse_k", 1)) >= 2:
            ce_loss = ce_loss + burst_loss_ref

        if self.sensory_stem is not None and torch.is_grad_enabled():
            ce_loss = ce_loss + self.sensory_stem.ddp_zero_touch()

        if include_topdown_aux and torch.is_grad_enabled():
            aux_loss = self.compute_topdown_aux_loss()
            return logits, ce_loss + aux_loss
        return logits, ce_loss

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        sensory_override: Optional[torch.Tensor] = None,
        sensory_mask: Optional[torch.Tensor] = None,
        media_pack: Optional[Dict[str, Any]] = None,
        forced_max_ticks: Optional[int] = None,
        accumulate_hebbian_growth: bool = False,
        hebbian_sample_mask: Optional[torch.Tensor] = None,
        accumulate_wm_plasticity: bool = False,
        ter_version: int = 1,
        return_per_sample_ce: bool = False,
        override_dtype: Optional[torch.dtype] = None,
        use_turbo: bool = True,
        include_topdown_aux: bool = False,
        ablate_lateral_edges: bool = False,
        init_state: Optional[Dict[str, torch.Tensor]] = None,
        capture_final_state: bool = False,
        hard_early_exit_thresh: Optional[float] = None,
        async_mean_ticks: bool = False,
    ):
        """Unified Entrypoint:
        - Automatically materializes batched retinal + auditory pulses via `self.sensory_stem` when `media_pack` is given!
        - When `targets is not None and use_turbo and idx.is_cuda and not ablate_lateral_edges`: executes the
          zero-materialization `R117` fused Triton engine (`weave_pure_r117_turbo_forward_loss`).
        - When `targets is None` or `not use_turbo` or `ablate_lateral_edges`: executes `forward_reference(...)`."""
        with self._maybe_bind_personal_capsule():
            if torch.is_grad_enabled():
                self._last_rb_valid_mask = None
            if media_pack is not None and self.sensory_stem is not None and sensory_override is None:
                amp_dt = (
                    override_dtype
                    if override_dtype is not None
                    else (torch.get_autocast_dtype("cuda") if (idx.is_cuda and torch.is_autocast_enabled()) else torch.float32)
                )
                sensory_override, sensory_mask = self.sensory_stem.materialize_override(
                    idx.size(0), idx.size(1), media_pack, idx.device, amp_dt
                )

            if (
                (targets is None)
                or (not use_turbo)
                or (not idx.is_cuda)
                or ablate_lateral_edges
                or (hard_early_exit_thresh is not None)
            ):
                return self.forward_reference(
                    idx=idx,
                    targets=targets,
                    loss_mask=loss_mask,
                    sensory_override=sensory_override,
                    sensory_mask=sensory_mask,
                    forced_max_ticks=forced_max_ticks,
                    accumulate_hebbian_growth=accumulate_hebbian_growth,
                    hebbian_sample_mask=hebbian_sample_mask,
                    accumulate_wm_plasticity=accumulate_wm_plasticity,
                    override_dtype=override_dtype,
                    include_topdown_aux=include_topdown_aux,
                    ablate_lateral_edges=ablate_lateral_edges,
                    init_state=init_state,
                    capture_final_state=capture_final_state,
                    hard_early_exit_thresh=hard_early_exit_thresh,
                )

            if bool(getattr(self, "use_cortical_wave_cadence", False)):
                from weave.cortical_wave_cadence import forward_wave_turbo_loss
                out = forward_wave_turbo_loss(
                    self,
                    idx=idx,
                    targets=targets,
                    loss_mask=loss_mask,
                    sensory_override=sensory_override,
                    sensory_mask=sensory_mask,
                    forced_max_ticks=forced_max_ticks,
                    accumulate_hebbian_growth=accumulate_hebbian_growth,
                    hebbian_sample_mask=hebbian_sample_mask,
                    ter_version=ter_version,
                    return_per_sample_ce=return_per_sample_ce,
                    override_dtype=override_dtype,
                    init_state=init_state,
                    capture_final_state=capture_final_state,
                )
            elif bool(getattr(self, "use_hierarchical_slow_clock", False)):
                from weave.hierarchical_slow_clock import forward_slow_clock_turbo_loss
                out = forward_slow_clock_turbo_loss(
                    self,
                    idx=idx,
                    targets=targets,
                    loss_mask=loss_mask,
                    sensory_override=sensory_override,
                    sensory_mask=sensory_mask,
                    forced_max_ticks=forced_max_ticks,
                    accumulate_hebbian_growth=accumulate_hebbian_growth,
                    hebbian_sample_mask=hebbian_sample_mask,
                    ter_version=ter_version,
                    return_per_sample_ce=return_per_sample_ce,
                    override_dtype=override_dtype,
                    init_state=init_state,
                    capture_final_state=capture_final_state,
                    async_mean_ticks=async_mean_ticks,
                )
            else:
                out = weave_pure_r117_turbo_forward_loss(
                    self,
                    idx=idx,
                    targets=targets,
                    loss_mask=loss_mask,
                    sensory_override=sensory_override,
                    sensory_mask=sensory_mask,
                    forced_max_ticks=forced_max_ticks,
                    accumulate_hebbian_growth=accumulate_hebbian_growth,
                    hebbian_sample_mask=hebbian_sample_mask,
                    accumulate_wm_plasticity=accumulate_wm_plasticity,
                    ter_version=ter_version,
                    return_per_sample_ce=return_per_sample_ce,
                    override_dtype=override_dtype,
                    init_state=init_state,
                    capture_final_state=capture_final_state,
                    async_mean_ticks=async_mean_ticks,
                )
            stem_touch = (
                self.sensory_stem.ddp_zero_touch()
                if (self.sensory_stem is not None and torch.is_grad_enabled())
                else 0.0
            )
            if include_topdown_aux and torch.is_grad_enabled():
                if return_per_sample_ce:
                    ce_loss, mean_ticks, per_sample_ce = out
                else:
                    ce_loss, mean_ticks = out
                    per_sample_ce = None
                aux_loss = self.compute_topdown_aux_loss()
                total_bwd_loss = ce_loss + aux_loss + stem_touch
                if return_per_sample_ce:
                    return total_bwd_loss, ce_loss.detach(), mean_ticks, aux_loss.detach(), per_sample_ce
                return total_bwd_loss, ce_loss.detach(), mean_ticks, aux_loss.detach()

            if torch.is_grad_enabled() and self.sensory_stem is not None:
                if return_per_sample_ce:
                    ce_loss, mean_ticks, per_sample_ce = out
                    return ce_loss + stem_touch, mean_ticks, per_sample_ce
                ce_loss, mean_ticks = out
                return ce_loss + stem_touch, mean_ticks
            return out


# ==============================================================================
# 5. Honest Parameter/FLOPs Accounting & Mechanical Equivalence Gates (2A & 2B)
# ==============================================================================
def compute_weave_cortex_accounting(model: WeaveCortex) -> Dict[str, Any]:
    """Exact honest parameter, FLOPs/token, and living state accounting (AGENTS.md §4.3)."""
    cfg = model.cfg
    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_sensory = sum(p.numel() for p in model.sensory_stem.parameters()) if model.sensory_stem is not None else 0
    n_embed = model.tok_emb.weight.numel() + model.grown_syn_w.numel()
    n_non_embed = n_total - n_embed

    act_frac = float(cfg.k_active_districts) / float(cfg.n_districts)
    n_ticks = int(cfg.max_ticks)
    d_ff_eff = int(getattr(model, "d_ff_eff", cfg.d_ff))
    is_allo = getattr(cfg, "allometric_ffn_mode", "uniform") == "slim_fast_fat_slow"
    if is_allo:
        assert model.mlp_gu_fast is not None and model.mlp_down_fast is not None
        assert model.mlp_gu_slow is not None and model.mlp_down_slow is not None
        mlp_fast_elems = model.mlp_gu_fast.numel() + model.mlp_down_fast.numel()
        mlp_slow_elems = model.mlp_gu_slow.numel() + model.mlp_down_slow.numel()
        mlp_param_elems = mlp_fast_elems + mlp_slow_elems
        eff_mlp_mac_elems = mlp_param_elems
        p_fast_acct = int(model.p_fast)
        p_slow_acct = int(model.p_slow)
        dff_fast_acct = int(model.d_ff_fast)
        dff_slow_acct = int(model.d_ff_slow)
    else:
        eff_mlp_mac_elems = cfg.num_columns * cfg.d_node * (3 * d_ff_eff)
        mlp_param_elems = (
            model.mlp_gu.numel()
            + model.mlp_down.numel()
            + (model.mlp_shared_gu.numel() + model.mlp_shared_down.numel() if getattr(model, "mlp_shared_gu", None) is not None else 0)
        )
        ag_ref = solve_allometric_ffn_widths(
            cfg.num_columns, cfg.nodes_per_layer, cfg.n_districts, cfg.d_ff,
            fast_frac=float(getattr(cfg, "allometric_fast_frac", 0.25)),
            fast_dff_ratio=float(getattr(cfg, "allometric_fast_dff_ratio", 0.50)),
        )
        p_fast_acct = int(ag_ref["p_fast"])
        p_slow_acct = int(ag_ref["p_slow"])
        dff_fast_acct = int(cfg.d_ff)
        dff_slow_acct = int(cfg.d_ff)
        mlp_fast_elems = p_fast_acct * cfg.d_node * (3 * dff_fast_acct)
        mlp_slow_elems = p_slow_acct * cfg.d_node * (3 * dff_slow_acct)

    non_mlp_col_elems = (
        model.gru_w.numel()
        + model.dend_u.numel()
        + model.dend_v.numel()
        + model.edge_router_w.numel()
        + model.cort_axon_coord.numel()
    )
    cort_tick_macs = (non_mlp_col_elems + eff_mlp_mac_elems) * act_frac * n_ticks

    # Analytical active FLOPs under R145 Fixed 4x Slow-Clock (`P_fast` @ 100% tokens, `P_slow` @ 25% tokens):
    f_fast_col = float(p_fast_acct) / float(max(1, cfg.num_columns))
    f_slow_col = float(p_slow_acct) / float(max(1, cfg.num_columns))
    r145_mlp_macs = (1.0 * float(mlp_fast_elems) + 0.25 * float(mlp_slow_elems)) * act_frac * n_ticks
    r145_unif_mlp_macs = (
        (1.0 * float(p_fast_acct) + 0.25 * float(p_slow_acct))
        * float(cfg.d_node * 3 * cfg.d_ff)
        * act_frac
        * n_ticks
    )
    r145_non_mlp_macs = (1.0 * f_fast_col + 0.25 * f_slow_col) * float(non_mlp_col_elems) * act_frac * n_ticks
    r145_cort_tick_macs = r145_non_mlp_macs + r145_mlp_macs
    r145_unif_cort_tick_macs = r145_non_mlp_macs + r145_unif_mlp_macs

    lfp_macs = model.col_align.numel() * n_ticks
    once_params = (
        n_trainable
        - n_sensory
        - model.tok_emb.weight.numel()
        - model.grown_syn_w.numel()
        - model.gru_w.numel()
        - mlp_param_elems
        - model.dend_u.numel()
        - model.dend_v.numel()
        - model.edge_router_w.numel()
        - model.cort_axon_coord.numel()
    )
    bt_mem_mode = str(getattr(model, "bt_memory_mode", "linear"))
    bt_scan_mult = 2 if bt_mem_mode == "deltaproduct_nh2" else 1
    scan_macs = 4 * (cfg.m_hub * (2 * cfg.d_hub + cfg.d_sym) + bt_scan_mult * model.n_endo_heads * (model.d_sub ** 2))
    if bool(getattr(cfg, "use_cortical_wave_cadence", False)):
        from weave.cortical_wave_cadence import compute_wave_analytical_macs_per_byte
        total_macs_per_tok = compute_wave_analytical_macs_per_byte(
            model, wave_ratio=float(getattr(model, "last_chunk_ratio", 3.5))
        )
        r145_total_macs_per_tok = total_macs_per_tok
    elif bool(getattr(cfg, "use_hierarchical_slow_clock", False)):
        from weave.hierarchical_slow_clock import (
            compute_slow_clock_analytical_macs_per_token,
            resolve_slow_clock_geometry,
        )
        total_macs_per_tok = compute_slow_clock_analytical_macs_per_token(model)
        r145_total_macs_per_tok = total_macs_per_tok
    else:
        total_macs_per_tok = (
            float(once_params)
            + float(cort_tick_macs)
            + float(lfp_macs)
            + float(scan_macs)
            + float(cfg.vocab_size * model.k_grown * n_ticks)
            + float((cfg.num_columns * cfg.d_node * max(0, n_ticks - 1)) if bool(getattr(cfg, "use_tick0_cortical_vres", False)) else 0)
        )
        r145_total_macs_per_tok = (
            float(once_params)
            + float(r145_cort_tick_macs)
            + float(lfp_macs) * (1.0 * f_fast_col + 0.25 * f_slow_col)
            + float(scan_macs)
            + float(cfg.vocab_size * model.k_grown * n_ticks)
        )
    train_flops_per_tok = 6.0 * total_macs_per_tok
    r145_train_flops_per_tok = 6.0 * r145_total_macs_per_tok
    organs = model.organ_state_breakdown_kb()

    acct_out = {
        "n_total": int(n_total),
        "n_trainable": int(n_trainable),
        "n_sensory_stem": int(n_sensory),
        "n_non_embed": int(n_non_embed),
        "max_ticks": n_ticks,
        "k_active_districts": int(cfg.k_active_districts),
        "n_districts": int(cfg.n_districts),
        "active_district_frac": round(act_frac, 6),
        "k_grown": int(model.k_grown),
        "col_align_dim": int(cfg.col_align_dim),
        "d_cort_mem": int(cfg.d_cort_mem),
        "dend_rank": int(cfg.dend_rank),
        "cort_mem_max_decay": float(cfg.cort_mem_max_decay),
        "d_ff": int(cfg.d_ff),
        "allometric_ffn_mode": str(getattr(cfg, "allometric_ffn_mode", "uniform")),
        "p_fast": p_fast_acct,
        "p_slow": p_slow_acct,
        "d_ff_fast": dff_fast_acct,
        "d_ff_slow": dff_slow_acct,
        "d_ff_priv": int(getattr(model, "d_ff_priv", cfg.d_ff)),
        "d_ff_shared": int(getattr(model, "d_ff_shared", 0)),
        "d_ff_eff": d_ff_eff,
        "use_macrocolumn_shared_ffn": bool(getattr(cfg, "use_macrocolumn_shared_ffn", False)),
        "use_cortical_wave_cadence": bool(getattr(cfg, "use_cortical_wave_cadence", False)),
        "wave_k_active_intra": int(getattr(cfg, "wave_k_active_intra", 3)),
        "use_hierarchical_slow_clock": bool(getattr(cfg, "use_hierarchical_slow_clock", False)),
        "use_tick0_cortical_vres": bool(getattr(cfg, "use_tick0_cortical_vres", False)),
        "use_hub_headwise_gate": bool(getattr(cfg, "use_hub_headwise_gate", False)),
        "revive_unitary_bt": bool(getattr(model, "revive_unitary_bt", False)),
        "unchoke_cort_mem": bool(getattr(model, "unchoke_cort_mem", False)),
        "endo_decoupled_kv": bool(getattr(model, "endo_decoupled_kv", False)),
        "use_long_recall_slow_memory": bool(getattr(model, "use_long_recall_slow_memory", False)),
        "use_bt_contextual_key": bool(getattr(model, "use_bt_contextual_key", False)),
        "use_bt_head_selective_recall": bool(getattr(model, "use_bt_head_selective_recall", False)),
        "use_bt_householder_beta": bool(getattr(model, "use_bt_householder_beta", False)),
        "use_bt_sharp_chain_heads": bool(getattr(model, "use_bt_sharp_chain_heads", False)),
        "bt_sharp_chain_lock_literal": bool(getattr(model, "bt_sharp_chain_lock_literal", False)),
        "bt_sharp_chain_n_heads": int(getattr(model, "bt_sharp_chain_n_heads", 0)),
        "bt_sharp_chain_beta_bias": float(getattr(model, "bt_sharp_chain_beta_bias", 0.0)),
        "use_bt_decoupled_1hop_query": bool(getattr(model, "use_bt_decoupled_1hop_query", False)),
        "use_bt_read_ctrl": bool(getattr(model, "use_bt_read_ctrl", False)),
        "use_bt_two_stage_deep_write": bool(getattr(model, "use_bt_two_stage_deep_write", False)),
        "use_bt_deep_dyn_ge": bool(getattr(model, "use_bt_deep_dyn_ge", False)),
        "bt_memory_mode": bt_mem_mode,
        "use_endo_wakeup_gate": bool(getattr(model, "use_endo_wakeup_gate", False)),
        "decode_state_kb": organs["total_decode_state_kb"],
        "organ_state_kb": organs,
        "train_flops_per_token": round(train_flops_per_tok, 1),
        "train_mflops_per_token": round(train_flops_per_tok / 1e6, 4),
        "r145_4x_train_flops_per_token": round(r145_train_flops_per_tok, 1),
        "r145_4x_mlp_flops_delta_vs_uniform_pct": round(
            100.0 * (r145_mlp_macs - r145_unif_mlp_macs) / max(1.0, r145_unif_mlp_macs), 3
        ),
        "r145_4x_cortical_flops_delta_vs_uniform_pct": round(
            100.0 * (r145_cort_tick_macs - r145_unif_cort_tick_macs) / max(1.0, r145_unif_cort_tick_macs), 3
        ),
    }
    if bool(getattr(cfg, "use_hierarchical_slow_clock", False)):
        df_sc, ds_sc, pf_sc, ps_sc, kf_sc, ks_sc = resolve_slow_clock_geometry(cfg)
        acct_out["slow_clock"] = {
            "mode": str(cfg.slow_clock_mode),
            "period": int(cfg.slow_clock_period),
            "fast_districts": int(df_sc),
            "slow_districts": int(ds_sc),
            "fast_columns": int(pf_sc),
            "slow_columns": int(ps_sc),
            "k_fast": int(kf_sc),
            "k_slow": int(ks_sc),
            "min_span": int(cfg.slow_clock_min_span),
            "max_span": int(cfg.slow_clock_max_span),
            "target_fire_band": [float(cfg.slow_clock_target_min), float(cfg.slow_clock_target_max)],
        }
    return acct_out


def verify_weave_cortex_fp32_parity(
    model: WeaveCortex,
    device: torch.device,
    bsz: int = 2,
    seq_len: int = 64,
    include_topdown_aux: bool = True,
) -> Dict[str, Any]:
    """Mechanical Gate 2A: Strict IEEE FP32 (`allow_tf32=False`) Loss & Full-Parameter Gradient Parity Check
    (including `<|endoftext|>` document-boundary resets, cortical flux halting damping, and `WeaveSensoryStem`!)."""
    prev_cuda_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    was_train = model.training
    model.eval()
    try:
        g = torch.Generator(device="cpu").manual_seed(20260401)
        xb = torch.randint(32, model.cfg.vocab_size, (bsz, seq_len), generator=g, dtype=torch.int64).to(device)
        yb = torch.randint(32, model.cfg.vocab_size, (bsz, seq_len), generator=g, dtype=torch.int64).to(device)
        # Inject explicit `<|endoftext|>` boundary inside the sequence so `<|eos|>` resets are exercised in parity!
        if seq_len >= 16:
            xb[0, seq_len // 2] = int(model.cfg.eos_token_id)

        media_pack = None
        if model.sensory_stem is not None and seq_len >= 24:
            media_pack = {
                "has_any": True,
                "still_periph": torch.randint(0, 256, (1, 3, 64, 64), generator=g, dtype=torch.uint8),
                "still_fovea": torch.randint(0, 256, (1, 3, 128, 128), generator=g, dtype=torch.uint8),
                "still_spans": [(0, 2)],
                "video_frames": torch.randint(0, 256, (1, 8, 3, 64, 64), generator=g, dtype=torch.uint8),
                "video_spans": [(min(1, bsz - 1), 2)],
                "audio_spec": torch.randn((1, 24, 32), generator=g, dtype=torch.float32),
                "audio_dts": torch.full((1, 24), 0.08, dtype=torch.float32),
                "audio_spans": [(0, 12)],
            }

        model.zero_grad(set_to_none=True)
        with torch.backends.cudnn.flags(enabled=False):
            _, loss_ref = model(
                xb, yb, media_pack=media_pack, override_dtype=torch.float32,
                use_turbo=False, include_topdown_aux=include_topdown_aux,
            )
            loss_ref.backward()

        missing_ref = [nm for nm, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert len(missing_ref) == 0, f"Reference forward left unused trainable params: {missing_ref}"
        grads_ref = {nm: p.grad.detach().float().clone() for nm, p in model.named_parameters() if p.requires_grad}

        model.zero_grad(set_to_none=True)
        with torch.backends.cudnn.flags(enabled=False):
            out_turbo = model(
                xb, yb, media_pack=media_pack, ter_version=9901, override_dtype=torch.float32,
                use_turbo=True, include_topdown_aux=include_topdown_aux,
            )
            loss_turbo = out_turbo[0] if device.type == "cuda" else out_turbo[1]
            loss_turbo.backward()

        missing_turbo = [nm for nm, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert len(missing_turbo) == 0, f"Turbo forward left unused trainable params (would break DDP!): {missing_turbo}"
        grads_turbo = {nm: p.grad.detach().float().clone() for nm, p in model.named_parameters() if p.requires_grad}

        vec_ref = torch.cat([grads_ref[k].reshape(-1) for k in grads_ref])
        vec_tur = torch.cat([grads_turbo[k].reshape(-1) for k in grads_ref])
        cos_all = float(F.cosine_similarity(vec_ref.unsqueeze(0), vec_tur.unsqueeze(0)).item())
        loss_diff = abs(float(loss_turbo.item()) - float(loss_ref.item()))

        per_param_min_cos = 1.0
        worst_param = ""
        for k in grads_ref:
            nr = float(grads_ref[k].norm().item())
            nt = float(grads_turbo[k].norm().item())
            if nr > 1e-6 or nt > 1e-6:
                c = float(F.cosine_similarity(grads_ref[k].reshape(1, -1), grads_turbo[k].reshape(1, -1)).item())
                if c < per_param_min_cos:
                    per_param_min_cos = c
                    worst_param = k

        return {
            "fp32_loss_ref": round(float(loss_ref.item()), 6),
            "fp32_loss_turbo": round(float(loss_turbo.item()), 6),
            "fp32_loss_diff": float(f"{loss_diff:.3e}"),
            "fp32_grad_cos_all": round(cos_all, 7),
            "fp32_min_param_cos": round(per_param_min_cos, 7),
            "worst_param_name": worst_param,
            "zero_unused_trainable_params": True,
        }
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_cuda_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        if was_train:
            model.train()


@torch.no_grad()
def verify_weave_cortex_o1_step_parity(
    model: WeaveCortex,
    device: torch.device,
    bsz: int = 2,
    seq_len: int = 32,
    include_sensory_override: bool = True,
) -> Dict[str, Any]:
    """Mechanical Gate 2B: Verifies strict `O(1)` `init_state() + forward_step()` equivalence (`< 1e-5` max abs diff)
    against full parallel `forward_reference()`, including `<|endoftext|>` resets AND sensory pulse overrides!"""
    prev_cuda_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    was_train = model.training
    model.eval()
    try:
        g = torch.Generator(device="cpu").manual_seed(20260808)
        xb = torch.randint(32, model.cfg.vocab_size, (bsz, seq_len), generator=g, dtype=torch.int64).to(device)
        if seq_len >= 12:
            xb[0, seq_len // 3] = int(model.cfg.eos_token_id)
            xb[min(1, bsz - 1), (2 * seq_len) // 3] = int(model.cfg.eos_token_id)

        if include_sensory_override:
            sens_ov = torch.randn((bsz, seq_len, model.cfg.d_embed), generator=g, dtype=torch.float32).to(device) * 0.5
            sens_mk = torch.zeros((bsz, seq_len), dtype=torch.float32, device=device)
            if seq_len >= 8:
                sens_mk[:, 1:5] = 1.0
        else:
            sens_ov = None
            sens_mk = None

        logits_par, _ = model.forward_reference(
            xb, sensory_override=sens_ov, sensory_mask=sens_mk, override_dtype=torch.float32
        )
        ticks_par = model.last_exp_ticks_2d.clone()

        state = model.init_state(batch_size=bsz, device=device, dtype=torch.float32)
        step_logits_list = []
        step_ticks_list = []
        for t in range(seq_len):
            lg_t, state, tk_t = model.forward_step(
                xb[:, t],
                state=state,
                sensory_override_t=(sens_ov[:, t] if sens_ov is not None else None),
                sensory_mask_t=(sens_mk[:, t] if sens_mk is not None else None),
                override_dtype=torch.float32,
            )
            step_logits_list.append(lg_t)
            step_ticks_list.append(tk_t)

        logits_step = torch.stack(step_logits_list, dim=1)
        ticks_step = torch.stack(step_ticks_list, dim=1)

        max_logit_diff = float((logits_par - logits_step).abs().max().item())
        mean_logit_diff = float((logits_par - logits_step).abs().mean().item())
        max_tick_diff = float((ticks_par - ticks_step).abs().max().item())
        argmax_match = float((logits_par.argmax(dim=-1) == logits_step.argmax(dim=-1)).float().mean().item() * 100.0)

        return {
            "max_logit_abs_diff": float(f"{max_logit_diff:.3e}"),
            "mean_logit_abs_diff": float(f"{mean_logit_diff:.3e}"),
            "max_tick_abs_diff": float(f"{max_tick_diff:.3e}"),
            "argmax_match_pct": round(argmax_match, 3),
            "passed": bool(max_logit_diff < 1.0e-5 and argmax_match == 100.0),
        }
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_cuda_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        if was_train:
            model.train()



@torch.no_grad()
def verify_weave_cortex_prefill_to_step_parity(
    model: WeaveCortex,
    device: torch.device,
    bsz: int = 2,
    prefill_len: int = 16,
    decode_len: int = 16,
) -> Dict[str, Any]:
    """Verifies seamless `hub_state` & 5-organ handoff from parallel prefill (`init_state -> forward(..., capture_final_state=True)`)
    directly into incremental `O(1)` `forward_step()` decoding (`< 1e-5` max abs diff vs full parallel forward)."""
    prev_cuda_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    was_train = model.training
    model.eval()
    try:
        seq_len = prefill_len + decode_len
        g = torch.Generator(device="cpu").manual_seed(20261202)
        xb = torch.randint(32, model.cfg.vocab_size, (bsz, seq_len), generator=g, dtype=torch.int64).to(device)
        if prefill_len >= 4:
            xb[0, prefill_len - 1] = int(model.cfg.eos_token_id)  # Exact prefill-boundary EOS reset test!
        if decode_len >= 6 and bsz >= 2:
            xb[1, prefill_len + decode_len // 2] = int(model.cfg.eos_token_id)

        logits_full, _ = model.forward_reference(xb, override_dtype=torch.float32)

        s0 = model.init_state(batch_size=bsz, device=device, dtype=torch.float32)
        logits_pre, _ = model(
            xb[:, :prefill_len],
            targets=None,
            init_state=s0,
            capture_final_state=True,
            override_dtype=torch.float32,
            use_turbo=False,
        )
        st_carry = {k: v.clone() for k, v in model._last_stream_state.items()}
        assert st_carry["hub_state"].shape == s0["hub_state"].shape, (
            f"hub_state shape mismatch: {st_carry['hub_state'].shape} vs {s0['hub_state'].shape}"
        )

        dec_logits = []
        for t in range(prefill_len, seq_len):
            lg_t, st_carry, _ = model.forward_step(xb[:, t], state=st_carry, override_dtype=torch.float32)
            dec_logits.append(lg_t)
        logits_handoff = torch.cat([logits_pre, torch.stack(dec_logits, dim=1)], dim=1)

        max_diff = float((logits_full - logits_handoff).abs().max().item())
        decode_max_diff = float((logits_full[:, prefill_len:] - logits_handoff[:, prefill_len:]).abs().max().item())
        argmax_pct = float((logits_full.argmax(dim=-1) == logits_handoff.argmax(dim=-1)).float().mean().item() * 100.0)
        return {
            "hub_state_shape": list(s0["hub_state"].shape),
            "max_logit_abs_diff": float(f"{max_diff:.3e}"),
            "decode_max_logit_abs_diff": float(f"{decode_max_diff:.3e}"),
            "argmax_match_pct": round(argmax_pct, 3),
            "passed": bool(max_diff < 1.0e-5 and argmax_pct == 100.0),
        }
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_cuda_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        if was_train:
            model.train()


def verify_weave_cortex_all_gates(
    scale: str,
    device: torch.device,
    vocab_size: Optional[int] = None,
    multi_pulse_k: int = 1,
    use_cortical_wave_cadence: bool = False,
    wave_k_active_intra: Optional[int] = None,
    wave_max_ascii_bytes: int = 4,
    wave_hard_cap_bytes: int = 4,
    use_hierarchical_slow_clock: bool = False,
    slow_clock_mode: str = "surprise",
    slow_clock_period: int = 4,
    seed: int = 2026133,
) -> Dict[str, Any]:
    """Runs Gate 2A (FP32 grad_cos), Gate 2B (O(1) < 1e-5), Prefill->Step Handoff (< 1e-5), AND Camp 3 Capsule Step-0 Identity (== 0.0)."""
    cfg, sp = WeaveCortexConfig.from_unified_scale(
        scale=scale,
        vocab_size=vocab_size,
        max_seq_len=16384 if (vocab_size == 288) else 4096,
        max_ticks=3,
        use_sensory_stem=True,
        use_damped_homeostasis=True,
        use_hub_qk_norm=True,
        logit_reversal_softcap=30.0,
        voltage_gain_max=4.0,
        use_epistemic_homeo_skimming=True,
        skim_homeo_min_rate=0.10,
        skim_homeo_max_rate=0.25,
        use_cortical_wave_cadence=use_cortical_wave_cadence,
        wave_k_active_intra=wave_k_active_intra,
        wave_max_ascii_bytes=wave_max_ascii_bytes,
        wave_hard_cap_bytes=wave_hard_cap_bytes,
        use_hierarchical_slow_clock=use_hierarchical_slow_clock,
        slow_clock_mode=slow_clock_mode,
        slow_clock_period=slow_clock_period,
        reset_state_on_eos=True,
        seed=seed,
    )
    cfg.multi_pulse_k = int(multi_pulse_k)
    m = WeaveCortex(cfg).to(device)
    g2a = verify_weave_cortex_fp32_parity(m, device, bsz=2, seq_len=32, include_topdown_aux=True)
    g2b = verify_weave_cortex_o1_step_parity(m, device, bsz=2, seq_len=24)
    g_handoff = verify_weave_cortex_prefill_to_step_parity(m, device, bsz=2, prefill_len=12, decode_len=12)

    m.eval()
    x_chk = torch.randint(32, cfg.vocab_size, (2, 16), device=device, dtype=torch.int64)
    with torch.no_grad():
        v_mother, _ = m.forward_reference(x_chk, targets=None, override_dtype=torch.float32)
        cap = m.create_personal_capsule("hybrid_dend_ffn")
        m.attach_personal_capsule(cap, freeze_mother=False)
        v_cap, _ = m.forward_reference(x_chk, targets=None, override_dtype=torch.float32)
        m.detach_personal_capsule()
        cap_step0_diff = float((v_mother.float() - v_cap.float()).abs().max().item())

    wave_checks: Optional[Dict[str, Any]] = None
    wave_ok = True
    if use_cortical_wave_cadence:
        with torch.no_grad():
            # 1) 2x24 streaming carry seam equivalence vs single L=48 forward (< 1e-5)
            g_w = torch.Generator(device="cpu").manual_seed(20261334)
            x48 = torch.randint(32, cfg.vocab_size, (2, 48), generator=g_w, dtype=torch.int64).to(device)
            x48[0, 19] = int(cfg.eos_token_id)
            lg_48, _ = m.forward_reference(x48, override_dtype=torch.float32)
            st0 = m.init_state(2, device=device, dtype=torch.float32)
            lg_a, _ = m.forward_reference(x48[:, :24], init_state=st0, capture_final_state=True, override_dtype=torch.float32)
            st_mid = {k: v.clone() for k, v in m._last_stream_state.items()}
            lg_b, _ = m.forward_reference(x48[:, 24:], init_state=st_mid, capture_final_state=True, override_dtype=torch.float32)
            seam_diff = float((lg_48 - torch.cat([lg_a, lg_b], dim=1)).abs().max().item())

            # 2) Space-token `B_t` / `e_state` non-collision ("apple " vs "zebra ")
            t_apple = torch.tensor([[32 + b for b in b"apple "]], device=device, dtype=torch.int64)
            t_zebra = torch.tensor([[32 + b for b in b"zebra "]], device=device, dtype=torch.int64)
            m.forward_reference(t_apple, init_state=m.init_state(1, device=device, dtype=torch.float32), capture_final_state=True, override_dtype=torch.float32)
            e_apple = m._last_stream_state["e_state"].reshape(1, -1)
            m.forward_reference(t_zebra, init_state=m.init_state(1, device=device, dtype=torch.float32), capture_final_state=True, override_dtype=torch.float32)
            e_zebra = m._last_stream_state["e_state"].reshape(1, -1)
            space_cos = float(F.cosine_similarity(e_apple, e_zebra).item())

            cg_rep: Optional[Dict[str, Any]] = None
            if device.type == "cuda":
                from weave.cortical_wave_cadence import WeaveDualCadenceCUDAGraphRunner
                cg_runner = WeaveDualCadenceCUDAGraphRunner(m, device=device, amp_dt=torch.float32)
                cg_rep = cg_runner.verify_parity(x48[0, :32], max_tol=1.0e-5)
                del cg_runner

            wave_checks = {
                "seam_2x24_max_abs_diff": float(f"{seam_diff:.3e}"),
                "space_word_e_state_cos": round(space_cos, 4),
                "cuda_graph_parity": cg_rep,
            }
            wave_ok = (seam_diff < 1.0e-5) and (space_cos < 0.85) and (cg_rep is None or bool(cg_rep["passed"]))

    slow_checks: Optional[Dict[str, Any]] = None
    slow_ok = True
    if use_hierarchical_slow_clock:
        with torch.no_grad():
            g_sc = torch.Generator(device="cpu").manual_seed(20261450)
            x48_sc = torch.randint(32, cfg.vocab_size, (2, 48), generator=g_sc, dtype=torch.int64).to(device)
            x48_sc[0, 19] = int(cfg.eos_token_id)
            lg_48_sc, _ = m.forward_reference(x48_sc, override_dtype=torch.float32)
            st0_sc = m.init_state(2, device=device, dtype=torch.float32)
            lg_a_sc, _ = m.forward_reference(x48_sc[:, :24], init_state=st0_sc, capture_final_state=True, override_dtype=torch.float32)
            st_mid_sc = {k: v.clone() for k, v in m._last_stream_state.items()}
            lg_b_sc, _ = m.forward_reference(x48_sc[:, 24:], init_state=st_mid_sc, capture_final_state=True, override_dtype=torch.float32)
            seam_sc_diff = float((lg_48_sc - torch.cat([lg_a_sc, lg_b_sc], dim=1)).abs().max().item())
            slow_checks = {
                "mode": str(cfg.slow_clock_mode),
                "period": int(cfg.slow_clock_period),
                "seam_2x24_max_abs_diff": float(f"{seam_sc_diff:.3e}"),
            }
            slow_ok = seam_sc_diff < 1.0e-5

    actual_params = sum(p.numel() for p in m.parameters())
    state_kb = m.decode_state_kb()
    passed = (
        g2a["fp32_loss_diff"] < 2e-5
        and g2a["fp32_grad_cos_all"] > 0.99999
        and g2a["zero_unused_trainable_params"]
        and g2b["passed"]
        and g_handoff["passed"]
        and cap_step0_diff == 0.0
        and wave_ok
        and slow_ok
    )
    del m, cap
    if device.type == "cuda":
        torch.cuda.empty_cache()
    out_d = {
        "scale": scale,
        "vocab_size": int(cfg.vocab_size),
        "d_ff": int(cfg.d_ff),
        "actual_params": actual_params,
        "nominal_target_params": int(sp["nominal_target_params"]),
        "decode_state_kb": state_kb,
        "voltage_gain_max": float(cfg.voltage_gain_max),
        "multi_pulse_k": int(cfg.multi_pulse_k),
        "use_cortical_wave_cadence": bool(use_cortical_wave_cadence),
        "use_hierarchical_slow_clock": bool(use_hierarchical_slow_clock),
        "gate2a": g2a,
        "gate2b": g2b,
        "prefill_to_step_handoff": g_handoff,
        "camp3_capsule_step0_diff": cap_step0_diff,
        "passed": bool(passed),
    }
    if wave_checks is not None:
        out_d["wave_cadence_checks"] = wave_checks
    if slow_checks is not None:
        out_d["slow_clock_checks"] = slow_checks
    return out_d
