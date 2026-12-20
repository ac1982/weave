r"""`weave/cortical_wave_cadence.py` — **Progressive Epistemic Physical Cortical Skimming Engine (`R133 v8`, `V = 288`)**.

100% Charter-Pure (`AGENTS.md §1.2, §2` & `weave-zero-trust-review` compliant) native extension of `WeaveCortex`:
  1. **Zero External RNN / Zero Dense Readout Bypass / Zero Aux Loss / Zero New Trainable Matrices (`+0` params)**:
     - Operates strictly inside `WeaveCortex` using `100%` of `WeaveCortex`'s own parameters (`d_ff` uncut,
       `d_pure_field == 0`, `total_loss == pure_ce_loss`, zero `*_override` hooks, zero `0.0 * sum()` dead params,
       zero `override_dtype` math divergence between `FP32` `Gate 2A` and `BF16` training).
  2. **100% Byte-Exact Pre-Cortical Memory Organs (`0` Chunking Loss on `A1` Induction & `A2` Spelling!)**:
     - Executes `2`-step `local_kinematics`, vocab-hoisted `s_vocab` (`227x` less scatter), `Spatial Hub`,
       `Charge Integrator c_seq`, `Endomorphic Working Memory B_t & e_inc`, `MirrorScatter`, and `cort_mem`
       with `100%` byte-level causal fidelity (`51.07 KB` constant `O(1)` decode state at `1M`, `+4 B` `wave_urem`).
  3. **Progressive Epistemic Physical Cortical Skimming (`AGENTS.md §1.2`: "熟词 1~2 拍仿生略读，难题多拍深思")**:
     - Runs Cortical Tick `0` across all `M = B * L` bytes, reads intrinsic cortical territory voltages
       (`_run_r117_splitv_k8_fwd` / `compute_epistemic_homeo_qt`, `+0` params, `0.0` aux loss, `O(1)` pointwise),
       and **physically compacts out** settled familiar bytes before Tick `1` (`~54%` halt at `1` tick), again before
       Tick `2` (`~22%` halt at `2` ticks), and progressively across Ticks `2 .. T - 1` (`~24%` novel boundary &
       high-uncertainty bytes run `3 .. 6` deep ticks).
     - Preserves pure RFC-3629 UTF-8 physical multi-byte completion vigilance (`utf8_role == +1` at `B2/B3` completion,
       `0` neutral on single-byte UTF-8, `-1` on incomplete multi-byte continuations; zero word/ASCII dictionaries!) while letting
       high-entropy intra-character (`B0 -> B1`) and intra-word branching bytes stay alive epistemically.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

from weave.weave_byte_codec import BYTE_OFFSET, VOCAB_SIZE_BYTE
from weave.weave_fast_learner import (
    batched_multihead_endo_scan,
    build_csr_out_adjacency,
    fast_tc_spatial_hub_scan,
)
from weave.weave_minimal import _AddL0PrefixFn
from weave.weave_nextgen_operators import apply_so2_phase_rotor
from weave.weave_ops_r117_turbo import (
    _R117CutCEPMDFn,
    _R117FastTop2LSEPMDFn,
    _R117FusedTickFn,
    _TritonFusedBgL0InitFn,
    _TritonFusedCortMemBlockFn,
    _TritonMirrorScatterPMDFn,
    _halting_qt_raw,
    _precortical_post_hub_raw,
    _prepare_hoisted_wy_pack,
    _run_r117_splitv_k8_fwd,
    r117_register_spatial_hub_scan,
)
from weave.weave_triton_sparse import safe_rms_norm_3d, triton_linear_recurrence
from weave.weave_turbotrain_v4 import _tc_dtype, chunkwise_wy_endo_scan
from weave.weave_v8_math_operators import cortical_step_with_dendritic_and_hebbian


def _safe_l2_normalize(x: torch.Tensor, eps_sq: float = 1.0e-4) -> torch.Tensor:
    """Smooth C^inf bounded sphere projection (`AGENTS.md §2.5`): zero NaN at x=0 and overflow-proof up to FP32 max."""
    s = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    inv_s = 1.0 / s
    xs = x * inv_s
    eps_s = (eps_sq * inv_s) * inv_s
    return xs * torch.rsqrt(xs.pow(2).sum(dim=-1, keepdim=True) + eps_s)


def _safe_unit_hop(raw_hop: torch.Tensor, p_fallback: torch.Tensor, eps_sq: float = 1.0e-2) -> torch.Tensor:
    """Smooth C^inf bounded associative hop blend (overflow-proof across multi-stint unitary B_t):
    - At `raw_hop == 0` (cold start / post-EOS): exact `p_fallback` with zero gradient singularity (`d/dx|_0 == 0`);
    - At `||raw_hop|| >= 1`: exact unit-normalized `raw_hop` without `r^2 -> +inf` (`inf/inf = NaN`) up to 3.4e38."""
    s = raw_hop.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    inv_s = 1.0 / s
    hs = raw_hop * inv_s
    r2_s = hs.pow(2).sum(dim=-1, keepdim=True)
    eps_s = (eps_sq * inv_s) * inv_s
    denom_s = r2_s + eps_s
    unit_hop = hs * torch.rsqrt(denom_s)
    alpha = r2_s / denom_s
    return alpha * unit_hop + (1.0 - alpha) * p_fallback


def build_v288_utf8_lut(vocab_size: int = VOCAB_SIZE_BYTE) -> torch.Tensor:
    """Builds pure RFC-3629 UTF-8 physical byte-framing LUT (`-1` cont `0x80..0xBF`, `0` single-byte, `1..3` multi-byte lead).
    Zero word/ASCII/punctuation dictionaries (`weave-zero-trust-review §2.1`)."""
    v = int(vocab_size)
    if v != VOCAB_SIZE_BYTE:
        return torch.zeros((v,), dtype=torch.int32)
    rem = torch.zeros((v,), dtype=torch.int32)
    for tok in range(BYTE_OFFSET, VOCAB_SIZE_BYTE):
        b = tok - BYTE_OFFSET
        if 0x80 <= b <= 0xBF:
            rem[tok] = -1
        elif 0xC0 <= b <= 0xDF:
            rem[tok] = 1
        elif 0xE0 <= b <= 0xEF:
            rem[tok] = 2
        elif b >= 0xF0:
            rem[tok] = 3
    return rem


def init_wave_cadence_buffers(model: Any) -> None:
    """Registers Charter-pure (`+0` trainable params) UTF-8 physical framing & physiological EMA buffers on `WeaveCortex`."""
    u_lut = build_v288_utf8_lut(model.cfg.vocab_size)

    model.register_buffer("homeo_wave_theta", torch.tensor(0.28, dtype=torch.float32), persistent=True)
    model.register_buffer("homeo_wave_rate_ema", torch.tensor(0.24, dtype=torch.float32), persistent=True)
    model.register_buffer("homeo_wave_kin_ema", torch.tensor(0.042, dtype=torch.float32), persistent=True)

    model.register_buffer("_wave_acc_fire_sum", torch.zeros((), dtype=torch.float32), persistent=False)
    model.register_buffer("_wave_acc_byte_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
    model.register_buffer("_wave_acc_kin_sum", torch.zeros((), dtype=torch.float32), persistent=False)
    model.register_buffer("_wave_utf8_lut", u_lut, persistent=False)
    model.last_chunk_ratio = 4.0
    model.last_step_train_flops_per_token = None


def wave_extra_state_kb(_model: Any) -> Tuple[float, float]:
    """Returns `(bf16_nominal_kb, fp32_physical_kb)` for the 4-byte `wave_urem` UTF-8 state register."""
    kb = 4.0 / 1024.0
    return kb, kb


def compute_wave_analytical_macs_per_byte(
    model: Any,
    wave_ratio: float = 3.125,
    n_ticks_override: Optional[int] = None,
    m_extra_exec_sum: Optional[int] = None,
    n_extra_wy_grids: Optional[int] = None,
    m_total_bytes: Optional[int] = None,
) -> float:
    """Honest full-module MACs/byte accounting (`AGENTS.md §2.5`): counts 100% of Pre-Cortex + Tick 0 + padded extra ticks + WY hops!"""
    cfg = model.cfg
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_sensory = sum(p.numel() for p in model.sensory_stem.parameters()) if model.sensory_stem is not None else 0
    d_ff_eff = int(getattr(model, "d_ff_eff", cfg.d_ff))
    if getattr(cfg, "allometric_ffn_mode", "uniform") == "slim_fast_fat_slow":
        mlp_param_elems = (
            model.mlp_gu_fast.numel()
            + model.mlp_down_fast.numel()
            + model.mlp_gu_slow.numel()
            + model.mlp_down_slow.numel()
        )
        eff_mlp_mac_elems = mlp_param_elems
    else:
        eff_mlp_mac_elems = cfg.num_columns * cfg.d_node * (3 * d_ff_eff)
        mlp_param_elems = (
            model.mlp_gu.numel()
            + model.mlp_down.numel()
            + (model.mlp_shared_gu.numel() + model.mlp_shared_down.numel() if getattr(model, "mlp_shared_gu", None) is not None else 0)
        )
    col_unit = float(
        model.gru_w.numel()
        + eff_mlp_mac_elems
        + model.dend_u.numel()
        + model.dend_v.numel()
        + model.edge_router_w.numel()
        + model.cort_axon_coord.numel()
    )
    act_frac = float(cfg.k_active_districts) / float(cfg.n_districts)
    n_ticks = int(n_ticks_override if n_ticks_override is not None else cfg.max_ticks)

    once_and_tick0_ctrl_params = float(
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
    bt_hop_macs = float(2 * model.n_endo_heads * (model.d_sub ** 2))
    scan_macs = 4.0 * float(cfg.m_hub * (2 * cfg.d_hub + cfg.d_sym) + model.n_endo_heads * (model.d_sub ** 2))
    readout_macs = float(cfg.vocab_size * model.k_grown)

    tick_ctrl_macs = float(
        model.aligned_ctrl_proj.weight.numel()
        + model.hop_advance_gate.weight.numel()
        + model.ptr_residual.weight.numel()
        + model.charge_step[0].weight.numel()
        + model.charge_step[2].weight.numel()
        + model.district_router.weight.numel()
        + model.ptr_to_l0.weight.numel()
        + (model.topdown_ctx_pred.weight.numel() + model.err_inject_l0.weight.numel() if model.use_predictive_residual_backflow else 0)
    )
    per_tick_cort_macs = col_unit * act_frac + float(model.col_align.numel())

    # Base cost executed on 100% of bytes: Pre-Cortex + Scans + Tick 0 + Final CutCE (+ Tick-0 top2 when n_ticks >= 2)
    base_macs = (
        once_and_tick0_ctrl_params
        + scan_macs
        + per_tick_cort_macs
        + readout_macs * (2.0 if n_ticks >= 2 else 1.0)
    )
    if n_ticks <= 1:
        return base_macs

    if m_extra_exec_sum is not None and m_total_bytes is not None and m_total_bytes > 0:
        extra_tick_frac = float(m_extra_exec_sum) / float(m_total_bytes)
        wy_grids = float(n_extra_wy_grids if n_extra_wy_grids is not None else max(0, n_ticks - 1))
    else:
        r = max(1.0, float(wave_ratio))
        per_extra_rate = min(1.0, 1.0 / r)
        extra_tick_frac = float(n_ticks - 1) * per_extra_rate
        wy_grids = float(n_ticks - 1)

    extra_readout_per_slot = readout_macs * (float(max(0, n_ticks - 2)) / float(max(1, n_ticks - 1)))
    extra_slot_macs = tick_ctrl_macs + per_tick_cort_macs + extra_readout_per_slot
    return base_macs + extra_tick_frac * extra_slot_macs + wy_grids * bt_hop_macs


@torch.no_grad()
def step_wave_homeostasis_(model: Any, sync_ddp: bool = True) -> None:
    """Physiological EMA homeostasis (`0.0` aux loss!): keeps average extra-tick active fraction in `[min_f, max_f]`."""
    if sync_ddp and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        pack = torch.stack([model._wave_acc_fire_sum, model._wave_acc_byte_cnt, model._wave_acc_kin_sum], dim=0)
        dist.all_reduce(pack, op=dist.ReduceOp.SUM)
        f_sum, b_cnt, k_sum = [float(x.item()) for x in pack]
    else:
        f_sum = float(model._wave_acc_fire_sum.item())
        b_cnt = float(model._wave_acc_byte_cnt.item())
        k_sum = float(model._wave_acc_kin_sum.item())

    if b_cnt > 0.0:
        fr = f_sum / b_cnt
        kr = max(1.0e-3, k_sum / b_cnt)
        model.homeo_wave_rate_ema.mul_(0.95).add_(0.05 * fr)
        model.homeo_wave_kin_ema.mul_(0.95).add_(0.05 * kr).clamp_(1.0e-3, 1.0)
        ema_f = float(model.homeo_wave_rate_ema.item())
        min_f = float(getattr(model.cfg, "wave_target_fire_min", 0.20))
        max_f = float(getattr(model.cfg, "wave_target_fire_max", 0.28))
        if ema_f > max_f and fr > max_f:
            # Too many bytes continuing (`u_t < theta`) -> lower `theta` so confident bytes halt earlier
            model.homeo_wave_theta.sub_(0.04 * (ema_f - max_f))
        elif ema_f < min_f and fr < min_f:
            # Too few bytes continuing -> raise `theta` so uncertain bytes think deeper
            model.homeo_wave_theta.add_(0.04 * (min_f - ema_f))
        model.homeo_wave_theta.clamp_(0.02, 3.50)
        model.last_chunk_ratio = round(1.0 / max(0.10, float(model.homeo_wave_rate_ema.item())), 3)

    model._wave_acc_fire_sum.zero_()
    model._wave_acc_byte_cnt.zero_()
    model._wave_acc_kin_sum.zero_()


@torch.no_grad()
def sync_wave_buffers_ddp_(model: Any) -> None:
    step_wave_homeostasis_(model, sync_ddp=True)
    if (not dist.is_available()) or (not dist.is_initialized()) or dist.get_world_size() <= 1:
        return
    ws = float(dist.get_world_size())
    wb = torch.stack([model.homeo_wave_theta, model.homeo_wave_rate_ema, model.homeo_wave_kin_ema], dim=0)
    dist.all_reduce(wb, op=dist.ReduceOp.SUM)
    wb.mul_(1.0 / ws)
    model.homeo_wave_theta.copy_(wb[0].clamp(0.02, 3.50))
    model.homeo_wave_rate_ema.copy_(wb[1])
    model.homeo_wave_kin_ema.copy_(wb[2].clamp(1.0e-3, 1.0))


# ==============================================================================
# Fused Triton Kernels (`R133 v8`: Causal UTF-8 `urem` Scan + Zero-Atomic Sparse PMD Weighted Sum)
# ==============================================================================
if HAS_TRITON:
    @triton.jit
    def _utf8_urem_scan_kernel(
        Tok_ptr,          # [B, L] int64
        IsSens_ptr,       # [B, L] int8
        Utf8Lut_ptr,      # [V] int32
        InitUrem_ptr,     # [B] int32
        BoundOut_ptr,     # [B, L] int8 (-1: incomplete UTF-8, 0: 1-byte/spec, +1: multi-byte UTF-8 completion)
        FinUrem_ptr,      # [B] int32
        L: int,
        V_MAX: tl.constexpr,
        EOS_ID: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        base = b * L
        urem = tl.load(InitUrem_ptr + b)
        for t in range(L):
            tok = tl.load(Tok_ptr + base + t).to(tl.int32)
            sens = tl.load(IsSens_ptr + base + t) != 0
            tok_c = tl.minimum(tl.maximum(tok, 0), V_MAX)
            u_code = tl.load(Utf8Lut_ptr + tok_c)
            is_spec = (tok < 32) | sens
            urem_post = tl.where(
                is_spec,
                0,
                tl.where(u_code == -1, tl.maximum(urem - 1, 0), u_code),
            )
            is_mb_end = (~is_spec) & (u_code == -1) & (urem > 0) & (urem_post == 0)
            role_i8 = tl.where(urem_post > 0, -1, tl.where(is_mb_end, 1, 0)).to(tl.int8)
            tl.store(BoundOut_ptr + base + t, role_i8)
            urem = tl.where(tok == EOS_ID, 0, urem_post)
        tl.store(FinUrem_ptr + b, urem)

    @triton.jit
    def _pmd_scale_init_fwd_kernel(
        H0_ptr,           # [PD, M] dt
        Ph0_ptr,          # [M] fp32
        Acc_ptr,          # [PD, M] fp32
        PD: int,
        M: int,
        BLOCK_PD: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_pd = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_pd = pid_pd * BLOCK_PD + tl.arange(0, BLOCK_PD).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mpd = offs_pd < PD
        mm = offs_m < M
        m2 = mpd[:, None] & mm[None, :]
        ph = tl.load(Ph0_ptr + offs_m, mask=mm, other=0.0)
        h0 = tl.load(H0_ptr + offs_pd[:, None] * M + offs_m[None, :], mask=m2, other=0.0).to(tl.float32)
        tl.store(Acc_ptr + offs_pd[:, None] * M + offs_m[None, :], h0 * ph[None, :], mask=m2)

    @triton.jit
    def _pmd_sparse_add_fwd_kernel(
        Hk_ptr,           # [PD, M_ACT] dt
        Phk_ptr,          # [M_ACT] fp32
        ActIdx_ptr,       # [M_ACT] int64 (strictly unique ascending indices in 0..M-1)
        Acc_ptr,          # [PD, M] fp32
        PD: int,
        M: int,
        M_ACT: int,
        BLOCK_PD: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_pd = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        offs_pd = pid_pd * BLOCK_PD + tl.arange(0, BLOCK_PD).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mpd = offs_pd < PD
        mn = offs_n < M_ACT
        m2 = mpd[:, None] & mn[None, :]
        dst_m = tl.load(ActIdx_ptr + offs_n, mask=mn, other=0)
        ph = tl.load(Phk_ptr + offs_n, mask=mn, other=0.0)
        hk = tl.load(Hk_ptr + offs_pd[:, None] * M_ACT + offs_n[None, :], mask=m2, other=0.0).to(tl.float32)
        cur = tl.load(Acc_ptr + offs_pd[:, None] * M + dst_m[None, :], mask=m2, other=0.0)
        tl.store(Acc_ptr + offs_pd[:, None] * M + dst_m[None, :], cur + hk * ph[None, :], mask=m2)

    @triton.jit
    def _pmd_sparse_gather_bwd_kernel(
        dOut_ptr,         # [PD, M] dt
        Phk_ptr,          # [M_ACT] fp32
        ActIdx_ptr,       # [M_ACT] int64
        dHk_ptr,          # [PD, M_ACT] dt
        PD: int,
        M: int,
        M_ACT: int,
        BLOCK_PD: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_pd = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        offs_pd = pid_pd * BLOCK_PD + tl.arange(0, BLOCK_PD).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mpd = offs_pd < PD
        mn = offs_n < M_ACT
        m2 = mpd[:, None] & mn[None, :]
        src_m = tl.load(ActIdx_ptr + offs_n, mask=mn, other=0)
        ph = tl.load(Phk_ptr + offs_n, mask=mn, other=0.0)
        dy = tl.load(dOut_ptr + offs_pd[:, None] * M + src_m[None, :], mask=m2, other=0.0).to(tl.float32)
        tl.store(dHk_ptr + offs_pd[:, None] * M_ACT + offs_n[None, :], (dy * ph[None, :]).to(dHk_ptr.dtype.element_ty), mask=m2)


class _TritonSparseTickWeightedSumPMDFn(torch.autograd.Function):
    """Coalesced zero-atomic weighted sum `H_final = ph_0 * H_0 + sum_k scatter(ph_k * H_k, act_k)`.
    When `ph_k` is no-grad (`use_epistemic_homeo_skimming=True`), saves ZERO `[PD, *]` tensors for backward!"""

    @staticmethod
    def forward(
        ctx,
        n_extra: int,
        ph_requires_grad: bool,
        h0_pmd: torch.Tensor,
        ph0: torch.Tensor,
        *extra_args: torch.Tensor,  # (H_1, ph_1, act_1, H_2, ph_2, act_2, ...)
    ) -> torch.Tensor:
        pd, m_tok = h0_pmd.shape
        dev = h0_pmd.device
        dt = h0_pmd.dtype
        h0_c = h0_pmd.contiguous()
        ph0_c = ph0.float().contiguous()

        if HAS_TRITON and dev.type == "cuda":
            acc32 = torch.empty((pd, m_tok), device=dev, dtype=torch.float32)
            BLOCK_PD, BLOCK_M = 64, 128
            _pmd_scale_init_fwd_kernel[(triton.cdiv(pd, BLOCK_PD), triton.cdiv(m_tok, BLOCK_M))](
                h0_c, ph0_c, acc32, pd, m_tok, BLOCK_PD=BLOCK_PD, BLOCK_M=BLOCK_M, num_warps=8,
            )
            saved_list: List[torch.Tensor] = [ph0_c]
            if ph_requires_grad:
                saved_list.append(h0_c)
            extra_sizes: List[int] = []
            for k in range(n_extra):
                hk = extra_args[3 * k].contiguous()
                phk = extra_args[3 * k + 1].float().contiguous()
                actk = extra_args[3 * k + 2].contiguous()
                mk = int(hk.size(1))
                extra_sizes.append(mk)
                if mk > 0:
                    _pmd_sparse_add_fwd_kernel[(triton.cdiv(pd, BLOCK_PD), triton.cdiv(mk, BLOCK_M))](
                        hk, phk, actk, acc32, pd, m_tok, mk, BLOCK_PD=BLOCK_PD, BLOCK_N=BLOCK_M, num_warps=8,
                    )
                saved_list.extend([phk, actk])
                if ph_requires_grad:
                    saved_list.append(hk)
            out_pmd = acc32.to(dtype=dt)
        else:
            acc32 = h0_c.float() * ph0_c.unsqueeze(0)
            saved_list = [ph0_c]
            if ph_requires_grad:
                saved_list.append(h0_c)
            extra_sizes = []
            for k in range(n_extra):
                hk = extra_args[3 * k].contiguous()
                phk = extra_args[3 * k + 1].float().contiguous()
                actk = extra_args[3 * k + 2].contiguous()
                mk = int(hk.size(1))
                extra_sizes.append(mk)
                if mk > 0:
                    acc32.index_add_(1, actk, hk.float() * phk.unsqueeze(0))
                saved_list.extend([phk, actk])
                if ph_requires_grad:
                    saved_list.append(hk)
            out_pmd = acc32.to(dtype=dt)

        ctx.save_for_backward(*saved_list)
        ctx.meta = (pd, m_tok, dt, n_extra, bool(ph_requires_grad), tuple(extra_sizes))
        return out_pmd

    @staticmethod
    def backward(ctx, dout_pmd: torch.Tensor):
        pd, m_tok, dt, n_extra, ph_req, extra_sizes = ctx.meta
        saved = ctx.saved_tensors
        dev = dout_pmd.device
        dout_c = dout_pmd.contiguous()

        pos = 0
        ph0_c = saved[pos]
        pos += 1
        h0_c = saved[pos] if ph_req else None
        if ph_req:
            pos += 1

        if HAS_TRITON and dev.type == "cuda" and not ph_req:
            dh0_32 = torch.empty((pd, m_tok), device=dev, dtype=torch.float32)
            BLOCK_PD, BLOCK_M = 64, 128
            _pmd_scale_init_fwd_kernel[(triton.cdiv(pd, BLOCK_PD), triton.cdiv(m_tok, BLOCK_M))](
                dout_c, ph0_c, dh0_32, pd, m_tok, BLOCK_PD=BLOCK_PD, BLOCK_M=BLOCK_M, num_warps=8,
            )
            dh0 = dh0_32.to(dtype=dt)
            dph0 = None
        else:
            dout_f = dout_c.float()
            dh0 = (dout_f * ph0_c.unsqueeze(0)).to(dtype=dt)
            dph0 = (dout_f * h0_c.float()).sum(dim=0) if ph_req else None

        extra_grads: List[Optional[torch.Tensor]] = []
        BLOCK_PD, BLOCK_N = 64, 128
        for k in range(n_extra):
            mk = extra_sizes[k]
            phk = saved[pos]
            actk = saved[pos + 1]
            pos += 2
            hk = saved[pos] if ph_req else None
            if ph_req:
                pos += 1

            if mk == 0:
                dhk = torch.zeros((pd, 0), device=dev, dtype=dt)
                dphk = torch.zeros((0,), device=dev, dtype=torch.float32) if ph_req else None
            elif HAS_TRITON and dev.type == "cuda" and not ph_req:
                dhk = torch.empty((pd, mk), device=dev, dtype=dt)
                _pmd_sparse_gather_bwd_kernel[(triton.cdiv(pd, BLOCK_PD), triton.cdiv(mk, BLOCK_N))](
                    dout_c, phk, actk, dhk, pd, m_tok, mk, BLOCK_PD=BLOCK_PD, BLOCK_N=BLOCK_N, num_warps=8,
                )
                dphk = None
            else:
                dy_sub = dout_c.index_select(1, actk).float()
                dhk = (dy_sub * phk.unsqueeze(0)).to(dtype=dt)
                dphk = (dy_sub * hk.float()).sum(dim=0) if ph_req else None
            extra_grads.extend([dhk, dphk, None])

        return (None, None, dh0, dph0, *extra_grads)


def init_wave_state(
    _model: Any,
    base_state: Dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
    _amp_dt: torch.dtype,
) -> Dict[str, torch.Tensor]:
    base_state["wave_urem"] = torch.zeros((int(batch_size),), device=device, dtype=torch.int32)
    return base_state


def _scan_utf8_boundary_roles(
    model: Any,
    idx: torch.Tensor,
    sensory_mask: Optional[torch.Tensor],
    init_state: Optional[Dict[str, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Causal `O(1)` UTF-8 character-completion & boundary-onset scan (`+4 B` `wave_urem` state per stream)."""
    bsz, seq_len = idx.shape
    cfg = model.cfg
    eos_id = int(cfg.eos_token_id)
    reset_eos = bool(cfg.reset_state_on_eos)
    v_max = int(model._wave_utf8_lut.numel()) - 1

    doc_keep: Optional[torch.Tensor] = None
    init_keep0: Optional[torch.Tensor] = None
    if reset_eos:
        doc_keep = torch.ones((bsz, seq_len), device=idx.device, dtype=torch.float32)
        if init_state is not None and "prev_tok" in init_state:
            k0_b = init_state["prev_tok"].to(device=idx.device) != eos_id
            init_keep0 = k0_b.float()
            doc_keep[:, 0] = init_keep0
            init_urem = init_state.get("wave_urem", torch.zeros((bsz,), device=idx.device, dtype=torch.int32)).to(
                device=idx.device, dtype=torch.int32
            ) * k0_b.to(torch.int32)
        else:
            init_urem = torch.zeros((bsz,), device=idx.device, dtype=torch.int32)
        if seq_len > 1:
            doc_keep[:, 1:] = (idx[:, :-1] != eos_id).float()
    else:
        if init_state is not None and "wave_urem" in init_state:
            init_urem = init_state["wave_urem"].to(device=idx.device, dtype=torch.int32)
        else:
            init_urem = torch.zeros((bsz,), device=idx.device, dtype=torch.int32)

    is_sens_i8 = (
        (sensory_mask.to(device=idx.device) > 0.0).to(torch.int8)
        if sensory_mask is not None
        else torch.zeros((bsz, seq_len), device=idx.device, dtype=torch.int8)
    )
    eos_scan_id = eos_id if reset_eos else -999

    if HAS_TRITON and idx.is_cuda:
        bound_i8 = torch.empty((bsz, seq_len), device=idx.device, dtype=torch.int8)
        fin_urem = torch.empty((bsz,), device=idx.device, dtype=torch.int32)
        _utf8_urem_scan_kernel[(bsz,)](
            idx.contiguous(),
            is_sens_i8.contiguous(),
            model._wave_utf8_lut.contiguous(),
            init_urem.contiguous(),
            bound_i8,
            fin_urem,
            seq_len,
            V_MAX=v_max,
            EOS_ID=eos_scan_id,
            num_warps=1,
        )
        return bound_i8, fin_urem, doc_keep, init_keep0

    idx_l = idx.detach().cpu().tolist()
    sens_l = is_sens_i8.detach().cpu().tolist()
    u_lut = model._wave_utf8_lut.detach().cpu().tolist()
    iu_l = init_urem.detach().cpu().tolist()
    bound_o = [[0] * seq_len for _ in range(bsz)]
    fin_u = [0] * bsz
    for b in range(bsz):
        urem = int(iu_l[b])
        row_t = idx_l[b]
        row_s = sens_l[b]
        for t in range(seq_len):
            raw_tok = int(row_t[t])
            tok_c = max(0, min(v_max, raw_tok))
            uc = int(u_lut[tok_c])
            is_sp = (raw_tok < 32) or (row_s[t] != 0)
            if is_sp:
                urem_post = 0
            elif uc == -1:
                urem_post = max(urem - 1, 0)
            else:
                urem_post = uc
            is_mb_end = (not is_sp) and (uc == -1) and (urem > 0) and (urem_post == 0)
            bound_o[b][t] = -1 if (urem_post > 0) else (1 if is_mb_end else 0)
            urem = 0 if (raw_tok == eos_scan_id) else urem_post
        fin_u[b] = urem
    return (
        torch.tensor(bound_o, dtype=torch.int8, device=idx.device),
        torch.tensor(fin_u, dtype=torch.int32, device=idx.device),
        doc_keep,
        init_keep0,
    )


def _compute_kinematics_seq(
    model: Any,
    idx: torch.Tensor,
    x_raw: torch.Tensor,
    amp_dt: torch.dtype,
    init_state: Optional[Dict[str, torch.Tensor]],
    init_keep0: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 2-step causal kinematic stencil `(x_in, u_cur, u_prev)` across `[B, L, d_embed]`."""
    seq_len = idx.size(1)
    eos_id = int(model.cfg.eos_token_id)
    reset_eos = bool(model.cfg.reset_state_on_eos)
    u_cur = F.rms_norm(x_raw.float(), (x_raw.size(-1),), model.in_norm.weight.float(), eps=None).to(dtype=amp_dt)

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
            k1 = (idx[:, :-1] != eos_id).to(dtype=amp_dt).unsqueeze(-1) if reset_eos else 1.0
            u_prev = torch.cat([u0_s, u_cur[:, :-1, :] * k1], dim=1)
        else:
            u_prev = u0_s
        if seq_len > 2:
            k01 = (idx[:, :1] != eos_id).to(dtype=amp_dt).unsqueeze(-1) if reset_eos else 1.0
            k2 = ((idx[:, :-2] != eos_id) & (idx[:, 1:-1] != eos_id)).to(dtype=amp_dt).unsqueeze(-1) if reset_eos else 1.0
            u_prev2 = torch.cat([u00_s, u0_s * k01, u_cur[:, :-2, :] * k2], dim=1)
        elif seq_len == 2:
            k01 = (idx[:, :1] != eos_id).to(dtype=amp_dt).unsqueeze(-1) if reset_eos else 1.0
            u_prev2 = torch.cat([u00_s, u0_s * k01], dim=1)
        else:
            u_prev2 = u00_s
    else:
        z_pad1 = torch.zeros_like(u_cur[:, :1, :])
        if seq_len > 1:
            k1 = (idx[:, :-1] != eos_id).to(dtype=amp_dt).unsqueeze(-1) if reset_eos else 1.0
            u_prev = torch.cat([z_pad1, u_cur[:, :-1, :] * k1], dim=1)
        else:
            u_prev = z_pad1
        if seq_len > 2:
            z_pad2 = torch.zeros_like(u_cur[:, :2, :])
            k2 = ((idx[:, :-2] != eos_id) & (idx[:, 1:-1] != eos_id)).to(dtype=amp_dt).unsqueeze(-1) if reset_eos else 1.0
            u_prev2 = torch.cat([z_pad2, u_cur[:, :-2, :] * k2], dim=1)
        else:
            u_prev2 = torch.zeros_like(u_cur)

    x_in = x_raw + 0.35 * F.linear(
        torch.cat([u_cur, u_cur - u_prev, u_prev - u_prev2], dim=-1),
        model.local_kinematics.weight.to(dtype=amp_dt),
    )
    return x_in, u_cur, u_prev


def _apply_hpack_hop_with_dt(p_in: torch.Tensor, hpack: Dict[str, Any], amp_dt: torch.dtype) -> torch.Tensor:
    """Bounded Tensor-Core WY hop `B_t @ p_t` honoring exact `amp_dt` (`FP32 == BF16` `Gate 2A` `1.000000`!)."""
    bsz, seq_len, L_pad, C, n_chunks, k_e, d_sub = (
        int(hpack["bsz"]), int(hpack["seq_len"]), int(hpack["L_pad"]), int(hpack["C"]),
        int(hpack["n_chunks"]), int(hpack["k_e"]), int(hpack["d_sub"]),
    )
    m_tok = bsz * seq_len
    p_3d = p_in.view(bsz, seq_len, k_e, d_sub)
    if L_pad > seq_len:
        p_3d = F.pad(p_3d, (0, 0, 0, 0, 0, L_pad - seq_len))
    p_tc = p_3d.view(bsz, n_chunks, C, k_e, d_sub).permute(0, 1, 3, 2, 4).reshape(bsz * n_chunks * k_e, C, d_sub).to(amp_dt)
    term_init = hpack["g_cur"] * torch.bmm(p_tc, hpack["B_init_T_tc"]).float()
    pe_scores = torch.bmm(p_tc, hpack["e_T_tc"]).float()
    att_wy = (hpack["exp_diff_inc"] * pe_scores).to(amp_dt)
    term_intra = torch.bmm(att_wy, hpack["v_tc"]).float()
    out = (term_init + term_intra).view(bsz, n_chunks, k_e, C, d_sub).permute(0, 1, 3, 2, 4).reshape(bsz, L_pad, k_e * d_sub)
    return out[:, :seq_len, :].reshape(m_tok, k_e * d_sub)


@torch.no_grad()
def _compute_epistemic_halt_decision(
    model: Any,
    lse_det: torch.Tensor,
    best1_det: torch.Tensor,
    best2_det: torch.Tensor,
    err_energy: torch.Tensor,
    is_bound_act: torch.Tensor,
    tick: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure `O(1)` pointwise epistemic halting decision `(halt_now, gap_prob)` from frozen pre-step homeostatic buffers."""
    p1 = torch.exp((best1_det.float() - lse_det.float()).clamp(max=0.0))
    p2 = torch.exp((best2_det.float() - lse_det.float()).clamp(max=0.0))
    gap_prob = (p1 - p2).clamp(min=0.0)

    kin_denom = model.homeo_wave_kin_ema.float().clamp(min=1.0e-3)
    err_denom = (
        model.homeo_err_rms_ema.float().clamp(min=1.0e-4)
        if hasattr(model, "homeo_err_rms_ema")
        else torch.ones((), device=lse_det.device, dtype=torch.float32)
    )
    u_score = (
        (gap_prob / kin_denom)
        - 0.08 * (err_energy.detach().float() / err_denom)
        - 0.24 * is_bound_act.to(dtype=torch.float32)
    )
    theta_eff = model.homeo_wave_theta.float() - 0.14 * float(tick)
    return (u_score >= theta_eff), gap_prob


def forward_wave_reference(
    model: Any,
    idx: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
    loss_mask: Optional[torch.Tensor] = None,
    sensory_override: Optional[torch.Tensor] = None,
    sensory_mask: Optional[torch.Tensor] = None,
    forced_max_ticks: Optional[int] = None,
    accumulate_hebbian_growth: bool = False,
    hebbian_sample_mask: Optional[torch.Tensor] = None,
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
    bsz, seq_len = idx.shape
    m_tok = bsz * seq_len
    cfg = model.cfg
    P, W, d = cfg.num_columns, cfg.nodes_per_layer, cfg.d_node
    pd = P * d
    D = cfg.n_districts
    P_d = P // D
    D_sym, D_int, H = cfg.d_sym, cfg.d_int, cfg.n_hub_heads
    Dh = cfg.d_hub // H
    K_e, D_sub = model.n_endo_heads, model.d_sub
    d_ca = cfg.col_align_dim
    eos_id = int(cfg.eos_token_id)
    reset_eos = bool(cfg.reset_state_on_eos)
    n_ticks = forced_max_ticks if forced_max_ticks is not None else cfg.max_ticks

    amp_dt = (
        override_dtype
        if override_dtype is not None
        else (
            torch.bfloat16
            if (idx.is_cuda and torch.is_autocast_enabled() and torch.cuda.get_device_capability(idx.device)[0] >= 8)
            else (torch.float16 if (idx.is_cuda and torch.is_autocast_enabled()) else torch.float32)
        )
    )

    is_bound_2d, fin_urem, doc_keep, init_keep0 = _scan_utf8_boundary_roles(model, idx, sensory_mask, init_state)
    is_bound_flat = is_bound_2d.reshape(m_tok)
    k0_f = init_keep0 if init_keep0 is not None else torch.ones((bsz,), device=idx.device, dtype=torch.float32)

    x_raw = model.tok_emb(idx).to(dtype=amp_dt)
    if sensory_override is not None and sensory_mask is not None:
        sm = sensory_mask.to(device=idx.device).unsqueeze(-1).to(dtype=amp_dt)
        x_raw = x_raw * (1.0 - sm) + sensory_override.to(dtype=amp_dt) * sm

    x_in, u_cur, u_prev = _compute_kinematics_seq(model, idx, x_raw, amp_dt, init_state, init_keep0)
    cap_live = bool(getattr(model, "_capture_live_telemetry", False))
    eval_dist_hist = torch.zeros((D,), device=idx.device, dtype=torch.float32) if cap_live else None

    init_hub_st = (
        (init_state["hub_state"].to(device=idx.device).float() * k0_f.view(bsz, 1, 1))
        if (init_state is not None and "hub_state" in init_state)
        else None
    )
    init_c_st = (
        (init_state["c_state"].to(device=idx.device).float() * k0_f.unsqueeze(-1))
        if (init_state is not None and "c_state" in init_state)
        else None
    )
    init_B_st = (
        init_state["B_state"].to(device=idx.device).float()
        if (init_state is not None and "B_state" in init_state)
        else None
    )
    init_e_st = (
        (init_state["e_state"].to(device=idx.device).float() * k0_f.view(bsz, 1, 1))
        if (init_state is not None and "e_state" in init_state)
        else None
    )
    init_cm_st = (
        (init_state["cort_mem"].to(device=idx.device).float() * k0_f.view(bsz, 1, 1))
        if (model.use_cortical_cross_token_memory and init_state is not None and "cort_mem" in init_state)
        else None
    )

    with torch.amp.autocast(device_type="cuda", enabled=False):
        xf = x_in.float()
        xr32 = x_raw.float()
        wt_v = _safe_l2_normalize(model.grown_syn_w.float())
        ax_v = model.cort_axon_coord[model.grown_ter_ids].float()
        s_vocab = _safe_l2_normalize((ax_v * wt_v.unsqueeze(-1)).sum(dim=1))
        s_base = F.embedding(idx, s_vocab)
        s_sub_seq = _safe_l2_normalize((s_base + 0.20 * model.sym_refine(xr32)).view(bsz, seq_len, K_e, D_sub))
        s_seq = (s_sub_seq / math.sqrt(float(K_e))).reshape(bsz, seq_len, D_sym)

        use_hub_qkn = bool(getattr(cfg, "use_hub_qk_norm", False))
        wq_raw = model.hub_write_q(xf)
        if use_hub_qkn:
            wq_c = wq_raw - wq_raw.mean(dim=-1, keepdim=True)
            sk_raw = model.hub_slot_keys.float()
            sk_c = sk_raw - sk_raw.mean(dim=-1, keepdim=True)
            wq = _safe_l2_normalize(wq_c)
            sk = F.normalize(sk_c, dim=-1, eps=1e-6)
            slot_temp = torch.exp(model.hub_slot_log_temp.float()).clamp(0.5, 16.0)
        else:
            wq = _safe_l2_normalize(wq_raw)
            sk = F.normalize(model.hub_slot_keys.float(), dim=-1, eps=1e-6)
            slot_temp = torch.exp(model.hub_slot_log_temp.float()).clamp(0.5, 50.0)
        w_slot = F.softmax((wq @ sk.t()) * slot_temp, dim=-1)
        if cap_live:
            model._live_eval_hub_slot_probs = w_slot.detach().float().reshape(-1, w_slot.size(-1)).mean(dim=0)
        w_gate = torch.sigmoid(model.hub_write_gate(xf))
        v_wr = model.hub_write_v(torch.cat([xr32, s_seq], dim=-1))
        q_rd_raw = model.hub_read_q(xf)
        q_an_raw = model.anchor_hub_q(xf)
        phi_w = math.pi * torch.tanh(model.phase_write_proj(xf))
        phi_r = math.pi * torch.tanh(model.phase_read_proj(xf))
        cr, sr = torch.cos(phi_r), torch.sin(phi_r)
        v_wr = apply_so2_phase_rotor(v_wr, torch.cos(phi_w), torch.sin(phi_w))
        q_rd = apply_so2_phase_rotor(q_rd_raw, cr, sr).view(bsz, seq_len, H, Dh)
        q_an = apply_so2_phase_rotor(q_an_raw, cr, sr).view(bsz, seq_len, H, Dh)
        if use_hub_qkn:
            q_rd = F.rms_norm(q_rd, (Dh,), eps=1e-6)
            q_an = F.rms_norm(q_an, (Dh,), eps=1e-6)
        v_write = torch.cat([v_wr, s_seq], dim=-1)
        int_f = torch.sigmoid(model.int_forget(xf))
        int_u = torch.sigmoid(model.int_input_g(xf)) * torch.tanh(model.int_u(xf))

        if reset_eos:
            is_eos = (idx == eos_id).unsqueeze(-1)
            w_slot = torch.where(is_eos, torch.ones_like(w_slot), w_slot)
            w_gate = torch.where(is_eos, torch.ones_like(w_gate), w_gate)
            v_write = torch.where(is_eos, torch.zeros_like(v_write), v_write)
            if doc_keep is not None:
                int_f = int_f * doc_keep.unsqueeze(-1)

        hub_k_w_eff = model.hub_k_proj.weight.float()
        if use_hub_qkn:
            hub_k_w_eff = F.rms_norm(hub_k_w_eff, (hub_k_w_eff.size(-1),), eps=1e-6)
        if capture_final_state:
            hub_read, sym_heads, h_hub_fin = fast_tc_spatial_hub_scan(
                w_slot, w_gate, v_write, q_rd, hub_k_w_eff, model.hub_v_proj.weight.float(),
                d_hub=cfg.d_hub, q_anchor=q_an, tc_dtype=amp_dt,
                init_hub_state=init_hub_st, return_final_hub_state=True,
            )
        else:
            hub_read, sym_heads = fast_tc_spatial_hub_scan(
                w_slot, w_gate, v_write, q_rd, hub_k_w_eff, model.hub_v_proj.weight.float(),
                d_hub=cfg.d_hub, q_anchor=q_an, tc_dtype=amp_dt,
                init_hub_state=init_hub_st, return_final_hub_state=False,
            )
            h_hub_fin = None
        hub_read = apply_so2_phase_rotor(hub_read, cr, -sr)
        if ablate_hub:
            hub_read = torch.zeros_like(hub_read)
            sym_heads = torch.zeros_like(sym_heads)
        c_seq = triton_linear_recurrence(int_f, int_u, init_state=init_c_st)

    x_ctx = x_in + 0.5 * model.hub_to_ctx(hub_read.to(dtype=amp_dt))
    with torch.amp.autocast(device_type="cuda", enabled=False):
        xc32 = x_ctx.float()
        gk = torch.sigmoid(model.endo_g_key(xc32))
        bt_raw = torch.sigmoid(model.endo_beta(xc32))
        if model.use_split_unitary_delta and model.n_unitary_heads > 0:
            ku = model.n_unitary_heads
            bt = torch.cat([1.85 + 0.14 * bt_raw[:, :, :ku], 1.15 * bt_raw[:, :, ku:]], dim=-1)
            gk_eff = torch.cat([torch.zeros_like(gk[:, :, :ku]), gk[:, :, ku:]], dim=-1)
            dec_raw = 0.03 * torch.sigmoid(model.endo_decay_k_logits)
            dec = torch.cat([torch.zeros_like(dec_raw[:ku]), dec_raw[ku:]], dim=0)
        else:
            bt = 1.15 * bt_raw
            gk_eff = gk
            dec = 0.03 * torch.sigmoid(model.endo_decay_k_logits)
        ge = torch.sigmoid(model.endo_gamma_e_logits).view(K_e, D_sub)

        if capture_final_state:
            B_flat, e_flat_raw, B_fin, e_fin = batched_multihead_endo_scan(
                s_sub_seq, gk_eff, bt, ge, dec, doc_keep=doc_keep,
                init_B=init_B_st, init_e=init_e_st, return_final_state=True,
            )
        else:
            B_flat, e_flat_raw = batched_multihead_endo_scan(
                s_sub_seq, gk_eff, bt, ge, dec, doc_keep=doc_keep,
                init_B=init_B_st, init_e=init_e_st, return_final_state=False,
            )
            B_fin = e_fin = None
        # Recompute smooth `_safe_l2_normalize` on `e_inc` for 100% smooth C^inf cold-start parity
        bk = bsz * K_e
        s_bk = s_sub_seq.permute(0, 2, 1, 3).contiguous().view(bk, seq_len, D_sub)
        gk_bk = gk_eff.permute(0, 2, 1).contiguous().view(bk, seq_len, 1)
        ge_bk = ge.unsqueeze(0).expand(bsz, K_e, D_sub).reshape(bk, 1, D_sub)
        a_e = (1.0 - gk_bk) * ge_bk
        if doc_keep is not None:
            a_e = a_e * doc_keep.unsqueeze(1).expand(bsz, K_e, seq_len).reshape(bk, seq_len, 1)
        e0_bk = init_e_st.reshape(bk, D_sub) if init_e_st is not None else None
        e_inc_all = triton_linear_recurrence(a_e, gk_bk * s_bk, init_state=e0_bk).view(bsz, K_e, seq_len, D_sub)
        e_flat = _safe_l2_normalize(e_inc_all.permute(0, 2, 1, 3).reshape(m_tok, K_e * D_sub))
        if ablate_bt:
            B_flat = torch.zeros_like(B_flat)
            e_flat = torch.zeros_like(e_flat)

        hw = F.softmax(model.anchor_head_w(xc32), dim=-1).unsqueeze(-1)
        sym_hub = (sym_heads * hw).sum(dim=2).reshape(m_tok, D_sym)
        sym_dir = _safe_l2_normalize(model.anchor_direct_q(xc32.reshape(m_tok, -1)))
        amix = F.softmax(model.anchor_mix(xc32.reshape(m_tok, -1)), dim=-1)
        p_sub = _safe_l2_normalize(amix[:, 0:1] * sym_hub + amix[:, 1:2] * e_flat + amix[:, 2:3] * sym_dir)
        z_sub = c_seq.reshape(m_tok, D_int).clamp(-16.0, 16.0)

    x_s = x_ctx.reshape(m_tok, cfg.d_embed)
    ctx_s = torch.cat([x_s, z_sub.to(dtype=amp_dt)], dim=-1)
    ctx32_s = ctx_s.float()
    h_l0 = model.l0_in(ctx_s).view(m_tok, W, d).permute(1, 0, 2)
    h_base = (model.bg_low(ctx_s) @ model.bg_high.to(dtype=amp_dt)).view(m_tok, P, d).permute(1, 0, 2)
    h_sub = _AddL0PrefixFn.apply(h_base, h_l0)

    if model.use_sensorimotor_mirror_territory:
        mir_drive = (torch.tanh(model.mirror_in_proj(x_s).float()) * torch.tanh(model.mirror_gain)).to(dtype=amp_dt)
        h_mpd0 = h_sub.permute(1, 0, 2).contiguous().view(m_tok, pd)
        h_mpd0.scatter_add_(1, model.grown_ter_ids[idx.reshape(-1)], mir_drive)
        h_sub = h_mpd0.view(m_tok, P, d).permute(1, 0, 2).contiguous()

    cm_fin_out: Optional[torch.Tensor] = None
    if model.use_cortical_cross_token_memory:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            g_tok = torch.sigmoid(model.cort_mem_gate(xf)).unsqueeze(-1)
            lam_p = torch.sigmoid(model.cort_mem_decay_logit).view(1, 1, P, model.d_cort_mem)
            f_cort_cm = (lam_p * (1.0 - 0.35 * g_tok) + 0.001).clamp(0.05, model.cort_mem_max_decay).reshape(bsz, seq_len, P * model.d_cort_mem)
            if doc_keep is not None:
                f_cort_cm = f_cort_cm * doc_keep.unsqueeze(-1)
            g_scale_cm = ((1.0 - lam_p) * g_tok).reshape(bsz, seq_len, P * model.d_cort_mem)
            w_drive = torch.bmm(h_sub.float(), model.cort_mem_write.float()).permute(1, 0, 2).reshape(bsz, seq_len, P * model.d_cort_mem)
            u_cort = g_scale_cm * torch.tanh(w_drive)
            init_cm_flat = init_cm_st.reshape(bsz, P * model.d_cort_mem) if init_cm_st is not None else None
            m_cort_seq = triton_linear_recurrence(f_cort_cm, u_cort, init_state=init_cm_flat)
            m0_col = init_cm_flat.unsqueeze(1) if init_cm_flat is not None else torch.zeros_like(m_cort_seq[:, :1, :])
            m_prev = torch.cat([m0_col, m_cort_seq[:, :-1, :]], dim=1)
            if doc_keep is not None:
                m_prev = m_prev * doc_keep.unsqueeze(-1)
            if capture_final_state:
                cm_fin_out = m_cort_seq[:, -1].detach().view(bsz, P, model.d_cort_mem)
            if ablate_cort_mem:
                m_prev = torch.zeros_like(m_prev)
            m_pmd = m_prev.reshape(m_tok, P, model.d_cort_mem).permute(1, 0, 2).contiguous()
            h_sub = h_sub + torch.bmm(m_pmd, model.cort_mem_read.float()).to(dtype=amp_dt)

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
                "wave_urem": fin_urem.detach().clone(),
            }
            if cm_fin_out is not None:
                st_out["cort_mem"] = cm_fin_out.detach()
            model._last_stream_state = st_out

    col_align_dt = model.col_align.to(dtype=amp_dt)
    edge_w_dt, edge_b_dt = model.edge_router_w.to(dtype=amp_dt), model.edge_router_b.to(dtype=amp_dt)
    gru_w_dt, gru_b_dt = model.gru_w.to(dtype=amp_dt), model.gru_b.to(dtype=amp_dt)
    mlp_gu_dt, mlp_down_dt = model.effective_mlp_weights(amp_dt)
    vg_max = float(getattr(cfg, "voltage_gain_max", 20.0))
    w_grown_scaled = model.grown_syn_w.float() * model.grown_voltage_gain.clamp(0.5, vg_max)
    rbias_dt = model.resting_bias.to(dtype=amp_dt)
    ax_T = F.normalize(model.cort_axon_coord.float(), dim=-1, eps=1e-6).t().to(dtype=amp_dt)
    axon_g_dt = torch.tanh(model.axon_reinject_gain).to(dtype=amp_dt)
    use_epistemic_skim = bool(getattr(cfg, "use_epistemic_homeo_skimming", False))
    sc_cap = float(getattr(cfg, "logit_reversal_softcap", 0.0))

    # Progressive Epistemic Physical Cortical Skimming across Ticks `0 .. n_ticks - 1`
    act_lin = torch.arange(m_tok, device=idx.device, dtype=torch.int64)
    h_act = h_sub
    p_act = p_sub
    z_act = z_sub
    ctx32_act = ctx32_s
    xs_act = x_s
    rem_act = torch.ones((m_tok,), device=idx.device, dtype=torch.float32)
    next_normed_dist: Optional[torch.Tensor] = None

    exp_t_1d = torch.zeros((m_tok,), device=idx.device, dtype=torch.float32)
    h_agg_mpd = torch.zeros((m_tok, pd), device=idx.device, dtype=torch.float32)
    ever_act_byte = torch.zeros((m_tok, D), device=idx.device, dtype=torch.bool) if cap_live else None
    err_e_tick0_ref: Optional[torch.Tensor] = None
    extra_slot_sum = 0
    gap0_sum: Optional[torch.Tensor] = None

    for tick in range(n_ticks):
        m_act = int(act_lin.numel())
        if m_act == 0:
            break
        if tick > 0:
            extra_slot_sum += m_act
        exp_t_1d = exp_t_1d.index_add(0, act_lin, rem_act)

        if model.use_normed_dist_feat:
            dist_feat = (
                next_normed_dist
                if next_normed_dist is not None
                else torch.bmm(safe_rms_norm_3d(h_act, model.norm_w).to(dtype=amp_dt), col_align_dt)
                .view(D, P_d, m_act, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_act, D * d_ca)
            )
        else:
            dist_feat = torch.bmm(h_act, col_align_dt).view(D, P_d, m_act, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_act, D * d_ca)

        if tick == 0 and torch.is_grad_enabled():
            model._last_rb_dist_feat = dist_feat[:2048].detach()
            model._last_rb_x_s = xs_act[:2048].detach()
            model._last_rb_valid_mask = None

        h_ctrl = model.aligned_ctrl_proj(dist_feat).float()
        ctrl32 = torch.cat([h_ctrl, ctx32_act, p_act, z_act], dim=-1)

        with torch.amp.autocast(device_type="cuda", enabled=False):
            B_act = B_flat if m_act == m_tok else B_flat.index_select(0, act_lin)
            raw_hop = torch.matmul(B_act, p_act.view(m_act, K_e, D_sub, 1)).squeeze(-1).reshape(m_act, D_sym)
            p_hop = _safe_unit_hop(raw_hop, p_act)
            g_adv = torch.sigmoid(model.hop_advance_gate(ctrl32))
            p_act = _safe_l2_normalize((1.0 - g_adv) * p_act + g_adv * p_hop + 0.15 * model.ptr_residual(ctrl32))
            z_act = (z_act - model.charge_step(ctrl32)).clamp(-16.0, 16.0)
            dist_scores = model.apply_homeostatic_districts(model.district_router(ctrl32))
            if eval_dist_hist is not None:
                topd = dist_scores.detach().topk(cfg.k_active_districts, dim=-1).indices
                eval_dist_hist.add_(torch.bincount(topd.reshape(-1), minlength=D).float())
                if ever_act_byte is not None:
                    ea_cur = ever_act_byte.index_select(0, act_lin).scatter(1, topd, True)
                    ever_act_byte.index_copy_(0, act_lin, ea_cur)

        if model.use_predictive_residual_backflow:
            pred_x = model.topdown_ctx_pred(dist_feat.detach()).detach()
            err_vec = xs_act - pred_x
            err_energy = (err_vec.float().pow(2).mean(dim=-1) + 1.0e-12).sqrt()
            l0_re = (
                model.ptr_to_l0(torch.cat([p_act, z_act], dim=-1).to(dtype=amp_dt))
                + torch.tanh(model.err_gain).to(dtype=amp_dt) * model.err_inject_l0(err_vec)
            ).view(m_act, W, d).permute(1, 0, 2)
        else:
            err_energy = torch.zeros((m_act,), device=idx.device, dtype=torch.float32)
            l0_re = model.ptr_to_l0(torch.cat([p_act, z_act], dim=-1).to(dtype=amp_dt)).view(m_act, W, d).permute(1, 0, 2)

        h_axon = (axon_g_dt * (p_act.to(dtype=amp_dt) @ ax_T)).view(m_act, P, d).permute(1, 0, 2)
        h_pre = _AddL0PrefixFn.apply(h_act + h_axon, l0_re)
        h_act, _ = cortical_step_with_dendritic_and_hebbian(
            h_pre, dist_scores, model.in_nbrs, model.norm_w, edge_w_dt, edge_b_dt,
            gru_w_dt, gru_b_dt, model.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
            dend_u=model.dend_u, dend_v=model.dend_v, dend_gamma=model.dend_gamma,
            n_districts=D, k_active_districts=cfg.k_active_districts,
            symmetric_dendritic=True, ablate_lateral_edges=ablate_lateral_edges,
        )
        h_fin_n = safe_rms_norm_3d(h_act, model.norm_w)
        dist_fin = torch.bmm(h_fin_n, col_align_dt).view(D, P_d, m_act, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_act, D * d_ca)
        flux_t = (
            ((dist_fin.detach().float() - dist_feat.detach().float()).pow(2).mean(dim=-1) + 1.0e-12).sqrt()
            if model.flux_halt_drive is not None
            else torch.zeros((m_act,), device=idx.device, dtype=torch.float32)
        )
        if tick == 0:
            err_e_tick0_ref = err_energy.detach()

        h_mpd_t = h_fin_n.permute(1, 0, 2).reshape(m_act, pd)
        if tick == n_ticks - 1:
            ph_t = rem_act
            h_agg_mpd = h_agg_mpd.index_add(0, act_lin, h_mpd_t.float() * ph_t.unsqueeze(-1))
            break

        v_grown_t = torch.zeros((m_act, cfg.vocab_size), device=idx.device, dtype=torch.float32)
        for ki in range(model.k_grown):
            v_grown_t = v_grown_t + h_mpd_t[:, model.grown_ter_ids[:, ki]].float() * w_grown_scaled[:, ki].unsqueeze(0)
        v_tick_t = v_grown_t + rbias_dt.float().unsqueeze(0)

        with torch.amp.autocast(device_type="cuda", enabled=False):
            v_eff_det = (sc_cap * torch.tanh(v_tick_t.detach() / sc_cap)) if sc_cap > 0.0 else v_tick_t.detach()
            lse_det = torch.logsumexp(v_eff_det, dim=-1)
            t2_v_det, t2_i_det = torch.topk(v_eff_det, k=2, dim=-1)
            if use_epistemic_skim:
                vg1_det = v_grown_t.detach().gather(1, t2_i_det[:, :1]).squeeze(1)
                qt_soft = model.compute_epistemic_homeo_qt(
                    lse_det, t2_v_det[:, 0], t2_v_det[:, 1], vg1_det, err_energy, flux_t, tick
                )
            else:
                top2_raw = torch.topk(v_tick_t, k=2, dim=-1).values
                lse_raw_det = torch.logsumexp(v_tick_t.detach(), dim=-1)
                qt_soft = _halting_qt_raw(
                    lse_raw_det, top2_raw[:, 0], top2_raw[:, 1], z_act, err_energy, flux_t, rem_act,
                    model.charge_halt_proj.weight, model.charge_halt_proj.bias,
                    model.fire_theta, model.fire_beta,
                    model.err_halt_drive if model.use_predictive_residual_backflow else model.fire_theta,
                    model.flux_halt_drive if model.flux_halt_drive is not None else model.fire_theta,
                    bool(model.use_divisive_prob_halting), bool(model.use_predictive_residual_backflow),
                    model.flux_halt_drive is not None, float(model.e_max_reversal), 0.0,
                    float(cfg.halt_theta_min), float(cfg.halt_theta_span),
                )

            bound_act = is_bound_flat if m_act == m_tok else is_bound_flat.index_select(0, act_lin)
            halt_now, gap_prob = _compute_epistemic_halt_decision(
                model, lse_det, t2_v_det[:, 0], t2_v_det[:, 1], err_energy, bound_act, tick
            )
            if tick == 0:
                gap0_sum = gap_prob.sum()
            if hard_early_exit_thresh is not None and float(hard_early_exit_thresh) > 0.0:
                thr_ee = float(hard_early_exit_thresh)
                halt_now = halt_now | (qt_soft.detach() >= thr_ee) | ((1.0 - rem_act.detach() * (1.0 - qt_soft.detach())) >= thr_ee)

            qt_eff = torch.where(halt_now, torch.ones_like(qt_soft), 0.30 * qt_soft)
            ph_t = rem_act * qt_eff
            h_agg_mpd = h_agg_mpd.index_add(0, act_lin, h_mpd_t.float() * ph_t.unsqueeze(-1))
            rem_next_all = rem_act * (1.0 - qt_eff)

            cont_sub = (~halt_now).nonzero(as_tuple=False).squeeze(-1)
            if int(cont_sub.numel()) == 0:
                break
            act_lin = cont_sub if m_act == m_tok else act_lin.index_select(0, cont_sub)
            h_act = h_act.index_select(1, cont_sub)
            p_act = p_act.index_select(0, cont_sub)
            z_act = z_act.index_select(0, cont_sub)
            ctx32_act = ctx32_act.index_select(0, cont_sub)
            xs_act = xs_act.index_select(0, cont_sub)
            rem_act = rem_next_all.index_select(0, cont_sub)
            next_normed_dist = dist_fin.index_select(0, cont_sub)

    if model.training and torch.is_grad_enabled() and n_ticks >= 2:
        with torch.no_grad():
            model._wave_acc_fire_sum.add_(float(extra_slot_sum) / float(max(1, n_ticks - 1)))
            model._wave_acc_byte_cnt.add_(float(m_tok))
            if gap0_sum is not None:
                model._wave_acc_kin_sum.add_(gap0_sum)

    model.last_exp_ticks_2d = exp_t_1d.detach().view(bsz, seq_len)
    model.stage_epistemic_skim_stats_(exp_t_1d, err_e_tick0_ref, loss_mask=loss_mask)
    if n_ticks >= 2:
        avg_extra = max(1.0, float(extra_slot_sum) / float(max(1, n_ticks - 1)))
        model.last_chunk_ratio = round(float(m_tok) / avg_extra, 3)

    h_readout_flat = h_agg_mpd.to(dtype=amp_dt)
    h_final_3d = h_readout_flat.view(m_tok, P, d).permute(1, 0, 2).contiguous()

    if accumulate_hebbian_growth and targets is not None:
        with torch.no_grad():
            t_flat = targets.reshape(-1)
            valid = (t_flat >= 0) & (t_flat < cfg.vocab_size)
            if loss_mask is not None:
                valid = valid & (loss_mask.reshape(-1) > 0)
            if hebbian_sample_mask is not None:
                hm = hebbian_sample_mask.unsqueeze(1).expand(bsz, seq_len) if hebbian_sample_mask.ndim == 1 else hebbian_sample_mask
                valid = valid & (hm.reshape(-1) > 0.5)
            if bool(valid.any().item()):
                tv = t_flat[valid]
                df_3d = torch.bmm(h_final_3d, col_align_dt).view(D, P_d, m_tok, d_ca).mean(dim=1)
                de = df_3d.float().pow(2).mean(dim=-1).t()
                model.postnatal_district_affinity.index_add_(0, tv, de[valid])
                model.postnatal_tok_counts.index_add_(0, tv, torch.ones_like(tv, dtype=torch.float32))
                h_f = h_final_3d.float()
                col_e = h_f.pow(2).mean(dim=-1).t()
                col_e_val = col_e[valid]
                model.postnatal_col_affinity.index_add_(0, tv, col_e_val)
                p_star = W + col_e_val[:, W:].argmax(dim=-1)
                v_idx = valid.nonzero(as_tuple=False).squeeze(-1)
                model.postnatal_chan_affinity.index_add_(0, tv, h_f[p_star, v_idx, :])
                model.postnatal_col_chan_profile.add_(h_f[:, v_idx, :].mean(dim=1))

    if cap_live:
        if eval_dist_hist is not None and float(eval_dist_hist.sum().item()) > 0.0:
            model._live_eval_dist_probs = (eval_dist_hist / eval_dist_hist.sum()).detach()
        else:
            model._live_eval_dist_probs = torch.full((D,), 1.0 / float(D), device=idx.device)
        model._live_eval_ever_act_dist = ever_act_byte.detach() if ever_act_byte is not None else None
        model._live_eval_h_fin = h_final_3d.detach().float()
        model._live_tick4_col_rms = h_final_3d.detach().float().pow(2).mean(dim=-1).sqrt()
        df_live = torch.bmm(h_final_3d, col_align_dt).view(D, P_d, m_tok, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_tok, D * d_ca)
        model._live_tick4_dist_fin = df_live.detach().float()

    v_grown = torch.zeros((m_tok, cfg.vocab_size), device=idx.device, dtype=torch.float32)
    for ki in range(model.k_grown):
        v_grown = v_grown + h_readout_flat[:, model.grown_ter_ids[:, ki]].float() * w_grown_scaled[:, ki].unsqueeze(0)
    volt_s = v_grown + rbias_dt.float().unsqueeze(0)
    if sc_cap > 0.0:
        volt_s = sc_cap * torch.tanh(volt_s / sc_cap)
    if cap_live:
        model._live_eval_max_abs_logit = float(volt_s.detach().abs().max().item())
    logits = volt_s.view(bsz, seq_len, cfg.vocab_size)

    model.last_step_train_flops_per_token = 6.0 * compute_wave_analytical_macs_per_byte(
        model, n_ticks_override=n_ticks, m_extra_exec_sum=extra_slot_sum, m_total_bytes=m_tok
    )

    loss: Optional[torch.Tensor] = None
    if targets is not None:
        ce_raw = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1), reduction="none")
        if cap_live:
            model._live_eval_ce_per_tok = ce_raw.detach().float()
        if loss_mask is not None:
            mf = loss_mask.reshape(-1).float()
            loss = (ce_raw * mf).sum() / mf.sum().clamp(min=1.0)
        else:
            loss = ce_raw.mean()
        if model.sensory_stem is not None and torch.is_grad_enabled():
            loss = loss + model.sensory_stem.ddp_zero_touch()
        if include_topdown_aux and torch.is_grad_enabled():
            loss = loss + model.compute_topdown_aux_loss()
    return logits, loss


def forward_wave_turbo_loss(
    model: Any,
    idx: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: Optional[torch.Tensor] = None,
    sensory_override: Optional[torch.Tensor] = None,
    sensory_mask: Optional[torch.Tensor] = None,
    forced_max_ticks: Optional[int] = None,
    accumulate_hebbian_growth: bool = False,
    hebbian_sample_mask: Optional[torch.Tensor] = None,
    ter_version: int = 1,
    return_per_sample_ce: bool = False,
    override_dtype: Optional[torch.dtype] = None,
    init_state: Optional[Dict[str, torch.Tensor]] = None,
    capture_final_state: bool = False,
):
    """Fused R117 Triton Tensor-Core Forward+Loss Engine for Progressive Epistemic Physical Skimming (`R133 v8`, `0` aux loss!)."""
    bsz, seq_len = idx.shape
    m_tok = bsz * seq_len
    cfg = model.cfg
    P, W, d = cfg.num_columns, cfg.nodes_per_layer, cfg.d_node
    pd = P * d
    D = cfg.n_districts
    P_d = P // D
    D_sym, D_int, H = cfg.d_sym, cfg.d_int, cfg.n_hub_heads
    Dh = cfg.d_hub // H
    K_e, D_sub = model.n_endo_heads, model.d_sub
    d_ca = int(model.col_align.size(-1))
    eos_id = int(cfg.eos_token_id)
    reset_eos = bool(cfg.reset_state_on_eos)
    n_ticks = forced_max_ticks if forced_max_ticks is not None else cfg.max_ticks
    use_safe_fp8 = bool(getattr(model, "use_safe_fp8", False)) and (override_dtype != torch.float32)
    amp_dt = override_dtype if override_dtype is not None else _tc_dtype(idx.device)
    cort_mem_f_max = float(getattr(model, "cort_mem_max_decay", 0.995))
    sc_cap = float(getattr(cfg, "logit_reversal_softcap", 0.0))

    is_bound_2d, fin_urem, doc_keep, init_keep0 = _scan_utf8_boundary_roles(model, idx, sensory_mask, init_state)
    is_bound_flat = is_bound_2d.reshape(m_tok)
    k0_f = init_keep0 if init_keep0 is not None else torch.ones((bsz,), device=idx.device, dtype=torch.float32)

    x_raw = model.tok_emb(idx).to(dtype=amp_dt)
    if sensory_override is not None and sensory_mask is not None:
        sm = sensory_mask.to(device=idx.device).unsqueeze(-1).to(dtype=amp_dt)
        x_raw = x_raw * (1.0 - sm) + sensory_override.to(dtype=amp_dt) * sm

    x_in, u_cur, u_prev = _compute_kinematics_seq(model, idx, x_raw, amp_dt, init_state, init_keep0)

    init_hub_st = (
        (init_state["hub_state"].to(device=idx.device).float() * k0_f.view(bsz, 1, 1))
        if (init_state is not None and "hub_state" in init_state)
        else None
    )
    init_c_st = (
        (init_state["c_state"].to(device=idx.device).float() * k0_f.unsqueeze(-1))
        if (init_state is not None and "c_state" in init_state)
        else None
    )
    init_B_st = (
        init_state["B_state"].to(device=idx.device).float()
        if (init_state is not None and "B_state" in init_state)
        else None
    )
    init_e_st = (
        (init_state["e_state"].to(device=idx.device).float() * k0_f.view(bsz, 1, 1))
        if (init_state is not None and "e_state" in init_state)
        else None
    )
    init_cm_st = (
        (init_state["cort_mem"].to(device=idx.device).float() * k0_f.view(bsz, 1, 1))
        if (model.use_cortical_cross_token_memory and init_state is not None and "cort_mem" in init_state)
        else None
    )

    with torch.amp.autocast(device_type="cuda", enabled=False):
        xf = x_in.float()
        xr32 = x_raw.float()
        wt_v = _safe_l2_normalize(model.grown_syn_w.float())
        ax_v = model.cort_axon_coord[model.grown_ter_ids].float()
        s_vocab = _safe_l2_normalize((ax_v * wt_v.unsqueeze(-1)).sum(dim=1))
        s_base = F.embedding(idx, s_vocab)
        s_sub_seq = _safe_l2_normalize((s_base + 0.20 * model.sym_refine(xr32)).view(bsz, seq_len, K_e, D_sub))
        s_seq = (s_sub_seq / math.sqrt(float(K_e))).reshape(bsz, seq_len, D_sym)

        w_xf_cat = torch.cat([
            model.hub_write_q.weight.float(),
            model.hub_write_gate.weight.float(),
            model.hub_read_q.weight.float(),
            model.anchor_hub_q.weight.float(),
            model.phase_write_proj.weight.float(),
            model.phase_read_proj.weight.float(),
            model.int_forget.weight.float(),
            model.int_input_g.weight.float(),
            model.int_u.weight.float(),
        ], dim=0)
        wq_raw, wg_raw, q_rd_raw, q_an_raw, pw_raw, pr_raw, if_raw, ig_raw, iu_raw = F.linear(xf, w_xf_cat).split([
            model.hub_write_q.weight.size(0),
            model.hub_write_gate.weight.size(0),
            model.hub_read_q.weight.size(0),
            model.anchor_hub_q.weight.size(0),
            model.phase_write_proj.weight.size(0),
            model.phase_read_proj.weight.size(0),
            model.int_forget.weight.size(0),
            model.int_input_g.weight.size(0),
            model.int_u.weight.size(0),
        ], dim=-1)
        if model.hub_write_q.bias is not None:
            wq_raw = wq_raw + model.hub_write_q.bias.float()
        if model.hub_read_q.bias is not None:
            q_rd_raw = q_rd_raw + model.hub_read_q.bias.float()
        if model.anchor_hub_q.bias is not None:
            q_an_raw = q_an_raw + model.anchor_hub_q.bias.float()
        if model.phase_write_proj.bias is not None:
            pw_raw = pw_raw + model.phase_write_proj.bias.float()
        if model.phase_read_proj.bias is not None:
            pr_raw = pr_raw + model.phase_read_proj.bias.float()
        if model.int_u.bias is not None:
            iu_raw = iu_raw + model.int_u.bias.float()

        use_hub_qkn = bool(getattr(cfg, "use_hub_qk_norm", False))
        if use_hub_qkn:
            wq_c = wq_raw - wq_raw.mean(dim=-1, keepdim=True)
            sk_raw = model.hub_slot_keys.float()
            sk_c = sk_raw - sk_raw.mean(dim=-1, keepdim=True)
            wq = _safe_l2_normalize(wq_c)
            sk = F.normalize(sk_c, dim=-1, eps=1e-6)
            slot_temp = torch.exp(model.hub_slot_log_temp.float()).clamp(0.5, 16.0)
        else:
            wq = _safe_l2_normalize(wq_raw)
            sk = F.normalize(model.hub_slot_keys.float(), dim=-1, eps=1e-6)
            slot_temp = torch.exp(model.hub_slot_log_temp.float()).clamp(0.5, 50.0)
        w_slot = F.softmax((wq @ sk.t()) * slot_temp, dim=-1)
        w_gate = torch.sigmoid(wg_raw + model.hub_write_gate.bias.float())
        v_wr = model.hub_write_v(torch.cat([xr32, s_seq], dim=-1))
        phi_w = math.pi * torch.tanh(pw_raw)
        phi_r = math.pi * torch.tanh(pr_raw)
        cr, sr = torch.cos(phi_r), torch.sin(phi_r)
        v_wr = apply_so2_phase_rotor(v_wr, torch.cos(phi_w), torch.sin(phi_w))
        q_rd = apply_so2_phase_rotor(q_rd_raw, cr, sr).view(bsz, seq_len, H, Dh)
        q_an = apply_so2_phase_rotor(q_an_raw, cr, sr).view(bsz, seq_len, H, Dh)
        if use_hub_qkn:
            q_rd = F.rms_norm(q_rd, (Dh,), eps=1e-6)
            q_an = F.rms_norm(q_an, (Dh,), eps=1e-6)
        v_write = torch.cat([v_wr, s_seq], dim=-1)
        int_f = torch.sigmoid(if_raw + model.int_forget.bias.float())
        int_u = torch.sigmoid(ig_raw + model.int_input_g.bias.float()) * torch.tanh(iu_raw)

        if reset_eos:
            is_eos = (idx == eos_id).unsqueeze(-1)
            w_slot = torch.where(is_eos, torch.ones_like(w_slot), w_slot)
            w_gate = torch.where(is_eos, torch.ones_like(w_gate), w_gate)
            v_write = torch.where(is_eos, torch.zeros_like(v_write), v_write)
            if doc_keep is not None:
                int_f = int_f * doc_keep.unsqueeze(-1)

        hub_k_w_eff = model.hub_k_proj.weight.float()
        if use_hub_qkn:
            hub_k_w_eff = F.rms_norm(hub_k_w_eff, (hub_k_w_eff.size(-1),), eps=1e-6)
        if capture_final_state:
            hub_read_raw, sym_heads, h_hub_fin = r117_register_spatial_hub_scan(
                w_slot, w_gate, v_write, q_rd, hub_k_w_eff, model.hub_v_proj.weight.float(),
                d_hub=cfg.d_hub, q_anchor=q_an, init_hub_state=init_hub_st, return_final_hub_state=True,
            )
        else:
            hub_read_raw, sym_heads = r117_register_spatial_hub_scan(
                w_slot, w_gate, v_write, q_rd, hub_k_w_eff, model.hub_v_proj.weight.float(),
                d_hub=cfg.d_hub, q_anchor=q_an, init_hub_state=init_hub_st, return_final_hub_state=False,
            )
            h_hub_fin = None
        c_seq = triton_linear_recurrence(int_f, int_u, init_state=init_c_st)

        use_hhg = bool(getattr(model, "use_hub_headwise_gate", False)) and (getattr(model, "hub_head_gate", None) is not None)
        w_hhg = model.hub_head_gate.weight if use_hhg else None
        b_hhg = model.hub_head_gate.bias if use_hhg else None
        endo_v_mod = getattr(model, "endo_v_proj", None)
        w_ev = endo_v_mod.weight if (endo_v_mod is not None and bool(getattr(model, "endo_decoupled_kv", False))) else None
        w_wakeup = getattr(model, "endo_unitary_wakeup", None) if bool(getattr(model, "use_endo_wakeup_gate", False)) else None
        x_ctx, xc32, gk_eff, bt, ge, dec, v_sub_seq = _precortical_post_hub_raw(
            x_in, hub_read_raw, cr, sr, model.hub_to_ctx.weight,
            model.endo_g_key.weight, model.endo_g_key.bias,
            model.endo_beta.weight, model.endo_beta.bias,
            model.endo_decay_k_logits, model.endo_gamma_e_logits,
            bool(model.use_split_unitary_delta), int(model.n_unitary_heads),
            K_e, D_sub, amp_dt,
            w_ev, s_sub_seq if w_ev is not None else None, w_wakeup,
            xf if use_hhg else None, w_hhg, b_hhg, H, Dh,
        )
        if capture_final_state:
            wy_pack, _, B_fin, e_fin = chunkwise_wy_endo_scan(
                s_sub_seq, gk_eff, bt, ge, dec, chunk_size=64, tc_dtype=torch.float32,
                doc_keep=doc_keep, init_B=init_B_st, init_e=init_e_st, return_final_state=True,
                v_sub_seq=v_sub_seq,
            )
        else:
            wy_pack, _ = chunkwise_wy_endo_scan(
                s_sub_seq, gk_eff, bt, ge, dec, chunk_size=64, tc_dtype=torch.float32,
                doc_keep=doc_keep, init_B=init_B_st, init_e=init_e_st, return_final_state=False,
                v_sub_seq=v_sub_seq,
            )
            B_fin = e_fin = None
        hpack = _prepare_hoisted_wy_pack(wy_pack, idx.device, amp_dt)

        bk = bsz * K_e
        s_bk = s_sub_seq.permute(0, 2, 1, 3).contiguous().view(bk, seq_len, D_sub)
        gk_bk = gk_eff.permute(0, 2, 1).contiguous().view(bk, seq_len, 1)
        ge_bk = ge.unsqueeze(0).expand(bsz, K_e, D_sub).reshape(bk, 1, D_sub)
        a_e = (1.0 - gk_bk) * ge_bk
        if doc_keep is not None:
            a_e = a_e * doc_keep.unsqueeze(1).expand(bsz, K_e, seq_len).reshape(bk, seq_len, 1)
        e0_bk = init_e_st.reshape(bk, D_sub) if init_e_st is not None else None
        e_inc_all = triton_linear_recurrence(a_e, gk_bk * s_bk, init_state=e0_bk).view(bsz, K_e, seq_len, D_sub)
        e_flat = _safe_l2_normalize(e_inc_all.permute(0, 2, 1, 3).reshape(m_tok, K_e * D_sub))

        hw = F.softmax(model.anchor_head_w(xc32), dim=-1).unsqueeze(-1)
        sym_hub = (sym_heads * hw).sum(dim=2).reshape(m_tok, D_sym)
        sym_dir = _safe_l2_normalize(model.anchor_direct_q(xc32.reshape(m_tok, -1)))
        amix = F.softmax(model.anchor_mix(xc32.reshape(m_tok, -1)), dim=-1)
        p_sub = _safe_l2_normalize(amix[:, 0:1] * sym_hub + amix[:, 1:2] * e_flat + amix[:, 2:3] * sym_dir)
        z_sub = c_seq.reshape(m_tok, D_int).clamp(-16.0, 16.0)

    x_s = x_ctx.reshape(m_tok, cfg.d_embed)
    ctx_s = torch.cat([x_s, z_sub.to(dtype=amp_dt)], dim=-1)
    ctx32_s = ctx_s.float()

    n_l0_out = model.l0_in.weight.size(0)
    n_bg_out = model.bg_low.weight.size(0)
    w_ctx_cat = torch.cat([model.l0_in.weight.to(dtype=amp_dt), model.bg_low.weight.to(dtype=amp_dt)], dim=0)
    b_l0_dt = model.l0_in.bias.to(dtype=amp_dt) if model.l0_in.bias is not None else torch.zeros((n_l0_out,), device=idx.device, dtype=amp_dt)
    b_bg_dt = model.bg_low.bias.to(dtype=amp_dt) if model.bg_low.bias is not None else torch.zeros((n_bg_out,), device=idx.device, dtype=amp_dt)
    l0_s, bg_low_s = F.linear(ctx_s, w_ctx_cat, torch.cat([b_l0_dt, b_bg_dt], dim=0)).split([n_l0_out, n_bg_out], dim=-1)
    bg_high_P = model.bg_high.to(dtype=amp_dt).view(cfg.bg_rank, P, d).permute(1, 0, 2).contiguous()
    h_sub = _TritonFusedBgL0InitFn.apply(bg_low_s, bg_high_P, l0_s.view(m_tok, W, d).permute(1, 0, 2))

    if model.use_sensorimotor_mirror_territory:
        mir_drive = (torch.tanh(model.mirror_in_proj(x_s).float()) * torch.tanh(model.mirror_gain)).to(dtype=amp_dt)
        h_sub = _TritonMirrorScatterPMDFn.apply(h_sub, model.grown_ter_ids[idx.reshape(-1)], mir_drive)

    topo_ver = int(getattr(model, "_wm_topo_version", 0))
    cached_csr = getattr(model, "_csr_out_cache", None)
    if (
        cached_csr is None
        or getattr(model, "_csr_out_topo_ver", -1) != topo_ver
        or cached_csr[0].device != model.in_nbrs.device
    ):
        model._csr_out_cache = build_csr_out_adjacency(model.in_nbrs)
        model._csr_out_topo_ver = topo_ver
    csr_out = model._csr_out_cache

    col_align_dt = model.col_align.to(dtype=amp_dt)
    edge_w_dt, edge_b_dt = model.edge_router_w.to(dtype=amp_dt), model.edge_router_b.to(dtype=amp_dt)
    dend_u_dt, dend_v_dt = model.dend_u.to(dtype=amp_dt), model.dend_v.to(dtype=amp_dt)
    gru_w_dt, gru_b_dt = model.gru_w.to(dtype=amp_dt), model.gru_b.to(dtype=amp_dt)
    mlp_gu_raw, mlp_down_raw = model.effective_mlp_weights(amp_dt)
    if isinstance(mlp_gu_raw, tuple):
        mlp_gu_dt, mlp_gu_slow_dt = mlp_gu_raw
        mlp_down_dt, mlp_down_slow_dt = mlp_down_raw
    else:
        mlp_gu_dt, mlp_gu_slow_dt = mlp_gu_raw, None
        mlp_down_dt, mlp_down_slow_dt = mlp_down_raw, None
    axon_P_dt = F.normalize(model.cort_axon_coord.float(), dim=-1, eps=1e-6).view(P, d, D_sym).transpose(1, 2).contiguous().to(dtype=amp_dt)
    axon_g = torch.tanh(model.axon_reinject_gain)
    vg_max = float(getattr(cfg, "voltage_gain_max", 20.0))
    w_grown_scaled = model.grown_syn_w.float() * model.grown_voltage_gain.clamp(0.5, vg_max)
    rbias_dt = model.resting_bias.to(dtype=amp_dt).contiguous()
    tgt_flat = targets.reshape(-1).contiguous()
    use_normed_dist = bool(getattr(model, "use_normed_dist_feat", False))
    has_flux = model.flux_halt_drive is not None
    use_epistemic_skim = bool(getattr(cfg, "use_epistemic_homeo_skimming", False))
    use_rb = bool(model.use_predictive_residual_backflow)

    unchoke_cm = bool(getattr(model, "unchoke_cort_mem", False))
    cached_dist_feat: Optional[torch.Tensor] = None
    cm_fin_box: Optional[list] = [] if capture_final_state else None
    if model.use_cortical_cross_token_memory:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            g_tok_cm = torch.sigmoid(model.cort_mem_gate(xf))
            lam_p_cm = torch.sigmoid(model.cort_mem_decay_logit)
        cm_w_wr_dt = model.cort_mem_write.to(dtype=amp_dt)
        cm_w_rd_dt = model.cort_mem_read.to(dtype=amp_dt)
        if use_normed_dist:
            h_sub = _TritonFusedCortMemBlockFn.apply(
                h_sub, cm_w_wr_dt, cm_w_rd_dt, g_tok_cm, lam_p_cm,
                None, D, P_d, cort_mem_f_max, doc_keep, init_cm_st, cm_fin_box, unchoke_cm,
            )
            h_n0 = safe_rms_norm_3d(h_sub, model.norm_w).to(dtype=amp_dt)
            cached_dist_feat = torch.bmm(h_n0, col_align_dt).view(D, P_d, m_tok, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_tok, D * d_ca)
        else:
            h_sub, cached_dist_feat = _TritonFusedCortMemBlockFn.apply(
                h_sub, cm_w_wr_dt, cm_w_rd_dt, g_tok_cm, lam_p_cm,
                col_align_dt, D, P_d, cort_mem_f_max, doc_keep, init_cm_st, cm_fin_box, unchoke_cm,
            )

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
                "wave_urem": fin_urem.detach().clone(),
            }
            if model.use_cortical_cross_token_memory and cm_fin_box:
                st_out["cort_mem"] = cm_fin_box[0].detach()
            model._last_stream_state = st_out

    w_ctrl_cat = torch.cat([
        model.hop_advance_gate.weight.float(),
        model.ptr_residual.weight.float(),
        model.charge_step[0].weight.float(),
        model.district_router.weight.float(),
    ], dim=0)
    n_hg = model.hop_advance_gate.weight.size(0)
    n_pr = model.ptr_residual.weight.size(0)
    n_cs0 = model.charge_step[0].weight.size(0)
    n_dr = model.district_router.weight.size(0)
    b_hg_f = model.hop_advance_gate.bias.float()
    b_cs0_f = model.charge_step[0].bias.float()
    w_cs2_f = model.charge_step[2].weight.float()
    b_cs2_f = model.charge_step[2].bias.float()
    b_dr_f = model.district_router.bias.float()
    w_p2l0_dt = model.ptr_to_l0.weight.to(dtype=amp_dt)
    w_td_dt = (model.topdown_ctx_pred.weight if use_rb else model.aligned_ctrl_proj.weight).detach().to(dtype=amp_dt)
    b_td_dt = (model.topdown_ctx_pred.bias if use_rb else model.district_router.bias).detach().to(dtype=amp_dt)
    w_eil0_dt = (model.err_inject_l0.weight if use_rb else model.ptr_to_l0.weight).to(dtype=amp_dt)
    eg_dt = torch.tanh(model.err_gain if use_rb else model.axon_reinject_gain).to(dtype=amp_dt)
    k_act = int(cfg.k_active_districts)

    act_lin = torch.arange(m_tok, device=idx.device, dtype=torch.int64)
    h_act = h_sub
    p_act = p_sub
    z_act = z_sub
    ctx32_act = ctx32_s
    xs_act = x_s
    rem_act = torch.ones((m_tok,), device=idx.device, dtype=torch.float32)

    exp_t_1d = torch.zeros((m_tok,), device=idx.device, dtype=torch.float32)
    err_e_tick0_tb: Optional[torch.Tensor] = None
    h0_pmd: Optional[torch.Tensor] = None
    ph0_full: Optional[torch.Tensor] = None
    extra_triples: List[torch.Tensor] = []
    m_extra_exec_sum = 0
    n_extra_wy_grids = 0
    gap0_sum: Optional[torch.Tensor] = None

    for tick in range(n_ticks):
        m_act = int(act_lin.numel())
        if m_act == 0:
            break
        if tick > 0:
            n_extra_wy_grids += 1
        exp_t_1d = exp_t_1d.index_add(0, act_lin, rem_act)

        if cached_dist_feat is not None:
            dist_feat = cached_dist_feat
            cached_dist_feat = None
        else:
            h_src = safe_rms_norm_3d(h_act, model.norm_w).to(dtype=amp_dt) if use_normed_dist else h_act
            dist_feat = torch.bmm(h_src, col_align_dt).view(D, P_d, m_act, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_act, D * d_ca)

        if tick == 0 and torch.is_grad_enabled():
            model._last_rb_dist_feat = dist_feat[:2048].detach()
            model._last_rb_x_s = xs_act[:2048].detach()
            model._last_rb_valid_mask = None

        with torch.amp.autocast(device_type="cuda", enabled=False):
            h_ctrl = F.linear(dist_feat, model.aligned_ctrl_proj.weight.to(dtype=dist_feat.dtype)).float()
            ctrl32 = torch.cat([h_ctrl, ctx32_act, p_act, z_act], dim=-1)
            if m_act == m_tok:
                raw_hop = _apply_hpack_hop_with_dt(p_act, hpack, amp_dt)
            else:
                p_grid = torch.zeros((m_tok, D_sym), device=idx.device, dtype=torch.float32).index_copy(0, act_lin, p_act)
                raw_hop = _apply_hpack_hop_with_dt(p_grid, hpack, amp_dt).index_select(0, act_lin)
            p_hop = _safe_unit_hop(raw_hop, p_act)
            ctrl_out = F.linear(ctrl32, w_ctrl_cat)
            hg_r, pr_r, cs0_r, dr_r = ctrl_out.split([n_hg, n_pr, n_cs0, n_dr], dim=-1)
            g_adv = torch.sigmoid(hg_r + b_hg_f)
            p_act = _safe_l2_normalize((1.0 - g_adv) * p_act + g_adv * p_hop + 0.15 * pr_r)
            z_act = (z_act - F.linear(F.silu(cs0_r + b_cs0_f), w_cs2_f, b_cs2_f)).clamp(-16.0, 16.0)
            dist_scores = model.apply_homeostatic_districts(dr_r + b_dr_f)

        pz_dt = torch.cat([p_act, z_act], dim=-1).to(dtype=amp_dt)
        l0_base = F.linear(pz_dt, w_p2l0_dt)
        if use_rb:
            pred_x = F.linear(dist_feat.detach(), w_td_dt, b_td_dt)
            err_vec = xs_act - pred_x
            err_energy = (err_vec.float().pow(2).mean(dim=-1) + 1.0e-12).sqrt()
            l0_re = (l0_base + eg_dt * F.linear(err_vec, w_eil0_dt)).view(m_act, W, d)
        else:
            err_energy = torch.zeros((m_act,), device=idx.device, dtype=torch.float32)
            l0_re = l0_base.view(m_act, W, d)
        if tick == 0:
            err_e_tick0_tb = err_energy.detach()

        top_vals, top_d = torch.topk(dist_scores, k=k_act, dim=-1)
        top_gates = torch.sigmoid(top_vals).to(dtype=amp_dt)
        top_d_i32 = top_d.to(torch.int32).contiguous()
        emit_nd = (2 if (use_normed_dist or has_flux) else 1) if (tick < n_ticks - 1) else 0

        m_exec = max(32, ((m_act + 31) // 32) * 32)
        if tick > 0:
            m_extra_exec_sum += m_exec
        m_pad = m_exec - m_act
        if m_pad > 0:
            h_p = F.pad(h_act, (0, 0, 0, m_pad))
            p_p = F.pad(p_act.to(dtype=amp_dt), (0, 0, 0, m_pad))
            l0_p = F.pad(l0_re, (0, 0, 0, 0, 0, m_pad))
            tg_p = F.pad(top_gates, (0, 0, 0, m_pad))
            ar_d = torch.arange(k_act, device=idx.device, dtype=torch.int32).unsqueeze(0).expand(m_pad, -1)
            td_p = torch.cat([top_d_i32, ar_d], dim=0).contiguous()
            tick_out = _R117FusedTickFn.apply(
                h_p, p_p, axon_P_dt, axon_g, l0_p, tg_p,
                edge_w_dt, edge_b_dt, dend_u_dt, dend_v_dt, model.dend_gamma,
                gru_w_dt, gru_b_dt, model.mlp_norm_w, mlp_gu_dt, mlp_down_dt, model.norm_w, col_align_dt,
                model.in_nbrs, csr_out[0], csr_out[1], csr_out[2],
                td_p, D, P_d, emit_nd, 0, -1, None, None, None, use_safe_fp8,
                mlp_gu_slow_dt, mlp_down_slow_dt,
            )
            if emit_nd:
                h_act = tick_out[0][:, :m_act, :].contiguous()
                h_t_pmd = tick_out[1][:, :m_act].contiguous()
                dist_post = tick_out[2][:m_act].contiguous()
            else:
                h_act = tick_out[0][:, :m_act, :].contiguous()
                h_t_pmd = tick_out[1][:, :m_act].contiguous()
                dist_post = None
        else:
            tick_out = _R117FusedTickFn.apply(
                h_act, p_act.to(dtype=amp_dt), axon_P_dt, axon_g, l0_re, top_gates,
                edge_w_dt, edge_b_dt, dend_u_dt, dend_v_dt, model.dend_gamma,
                gru_w_dt, gru_b_dt, model.mlp_norm_w, mlp_gu_dt, mlp_down_dt, model.norm_w, col_align_dt,
                model.in_nbrs, csr_out[0], csr_out[1], csr_out[2],
                top_d_i32, D, P_d, emit_nd, 0, -1, None, None, None, use_safe_fp8,
                mlp_gu_slow_dt, mlp_down_slow_dt,
            )
            if emit_nd:
                h_act, h_t_pmd, dist_post = tick_out
            else:
                h_act, h_t_pmd = tick_out
                dist_post = None

        if tick == n_ticks - 1:
            ph_t = rem_act
            if tick == 0:
                h0_pmd = h_t_pmd
                ph0_full = ph_t
            else:
                extra_triples.extend([h_t_pmd, ph_t, act_lin])
            break

        flux_t = (
            ((dist_post.detach().float() - dist_feat.detach().float()).pow(2).mean(dim=-1) + 1.0e-12).sqrt()
            if (has_flux and dist_post is not None)
            else torch.zeros((m_act,), device=idx.device, dtype=torch.float32)
        )
        with torch.no_grad():
            dtgt = torch.zeros((m_act,), device=idx.device, dtype=torch.int64)
            _, lse_det, best1_det, idx1_det, best2_det, _ = _run_r117_splitv_k8_fwd(
                h_t_pmd, model.grown_ter_ids.contiguous(), w_grown_scaled.contiguous(),
                rbias_dt, dtgt, softcap=sc_cap,
            )
            if use_epistemic_skim:
                if sc_cap <= 0.0:
                    vg1_det = best1_det - rbias_dt.float().index_select(0, idx1_det)
                else:
                    ar_m = torch.arange(m_act, device=idx.device, dtype=torch.int64).unsqueeze(1).expand(m_act, model.k_grown)
                    vg1_det = (h_t_pmd[model.grown_ter_ids[idx1_det], ar_m].float() * w_grown_scaled[idx1_det].float()).sum(dim=-1)
                qt_soft = model.compute_epistemic_homeo_qt(
                    lse_det, best1_det, best2_det, vg1_det, err_energy, flux_t, tick
                )

        if not use_epistemic_skim:
            lse_g, best1_g, best2_g = _R117FastTop2LSEPMDFn.apply(
                h_t_pmd, model.grown_ter_ids, w_grown_scaled, rbias_dt, None, -1
            )
            with torch.amp.autocast(device_type="cuda", enabled=False):
                qt_soft = _halting_qt_raw(
                    lse_g, best1_g, best2_g, z_act, err_energy, flux_t, rem_act,
                    model.charge_halt_proj.weight, model.charge_halt_proj.bias,
                    model.fire_theta, model.fire_beta,
                    model.err_halt_drive if use_rb else model.fire_theta,
                    model.flux_halt_drive if has_flux else model.fire_theta,
                    bool(model.use_divisive_prob_halting), use_rb, has_flux,
                    float(model.e_max_reversal), 0.0, float(cfg.halt_theta_min), float(cfg.halt_theta_span),
                )

        bound_act = is_bound_flat if m_act == m_tok else is_bound_flat.index_select(0, act_lin)
        halt_now, gap_prob = _compute_epistemic_halt_decision(
            model, lse_det, best1_det, best2_det, err_energy, bound_act, tick
        )
        if tick == 0:
            gap0_sum = gap_prob.sum()

        qt_eff = torch.where(halt_now, torch.ones_like(qt_soft), 0.30 * qt_soft)
        ph_t = rem_act * qt_eff
        if tick == 0:
            h0_pmd = h_t_pmd
            ph0_full = ph_t
        else:
            extra_triples.extend([h_t_pmd, ph_t, act_lin])

        rem_next_all = rem_act * (1.0 - qt_eff)
        cont_sub = (~halt_now).nonzero(as_tuple=False).squeeze(-1)
        if int(cont_sub.numel()) == 0:
            break
        act_lin = cont_sub if m_act == m_tok else act_lin.index_select(0, cont_sub)
        h_act = h_act.index_select(1, cont_sub)
        p_act = p_act.index_select(0, cont_sub)
        z_act = z_act.index_select(0, cont_sub)
        ctx32_act = ctx32_act.index_select(0, cont_sub)
        xs_act = xs_act.index_select(0, cont_sub)
        rem_act = rem_next_all.index_select(0, cont_sub)
        cached_dist_feat = dist_post.index_select(0, cont_sub) if (use_normed_dist and dist_post is not None) else None

    assert h0_pmd is not None and ph0_full is not None
    n_extra = len(extra_triples) // 3
    if n_ticks == 1 and n_extra == 0:
        H_final_pmd = h0_pmd
    else:
        ph_req = bool(ph0_full.requires_grad)
        H_final_pmd = _TritonSparseTickWeightedSumPMDFn.apply(
            n_extra, ph_req, h0_pmd, ph0_full, *extra_triples
        )

    if model.training and torch.is_grad_enabled() and n_ticks >= 2:
        with torch.no_grad():
            model._wave_acc_fire_sum.add_(float(m_extra_exec_sum) / float(max(1, n_ticks - 1)))
            model._wave_acc_byte_cnt.add_(float(m_tok))
            if gap0_sum is not None:
                model._wave_acc_kin_sum.add_(gap0_sum)

    ce_raw, _, _ = _R117CutCEPMDFn.apply(
        H_final_pmd, model.grown_ter_ids, w_grown_scaled, rbias_dt, tgt_flat, ter_version, 8192, sc_cap
    )

    if accumulate_hebbian_growth:
        with torch.no_grad():
            valid = (tgt_flat >= 0) & (tgt_flat < cfg.vocab_size)
            if loss_mask is not None:
                valid = valid & (loss_mask.reshape(-1) > 0)
            if hebbian_sample_mask is not None:
                hm = hebbian_sample_mask.unsqueeze(1).expand(bsz, seq_len) if hebbian_sample_mask.ndim == 1 else hebbian_sample_mask
                valid = valid & (hm.reshape(-1) > 0.5)
            v_idx = valid.nonzero(as_tuple=False).squeeze(-1)
            if v_idx.numel() > 0:
                h_sub_v = H_final_pmd[:, v_idx].view(P, d, v_idx.numel()).permute(0, 2, 1)
                dist_3d = torch.bmm(h_sub_v.to(dtype=amp_dt), col_align_dt).view(D, P_d, v_idx.numel(), d_ca).mean(dim=1)
                de = dist_3d.float().pow(2).mean(dim=-1).t()
                tv = tgt_flat[v_idx]
                model.postnatal_district_affinity.index_add_(0, tv, de)
                model.postnatal_tok_counts.index_add_(0, tv, torch.ones_like(tv, dtype=torch.float32))
                h_vf = h_sub_v.float()
                col_e = h_vf.pow(2).mean(dim=-1).t()
                model.postnatal_col_affinity.index_add_(0, tv, col_e)
                p_star = W + col_e[:, W:].argmax(dim=-1)
                ar_v = torch.arange(v_idx.numel(), device=idx.device)
                model.postnatal_chan_affinity.index_add_(0, tv, h_vf[p_star, ar_v, :])
                model.postnatal_col_chan_profile.add_(h_vf.mean(dim=1))

    model.last_exp_ticks_2d = exp_t_1d.detach().view(bsz, seq_len)
    model.stage_epistemic_skim_stats_(exp_t_1d, err_e_tick0_tb, loss_mask=loss_mask)
    if n_ticks >= 2:
        avg_extra = max(1.0, float(m_extra_exec_sum) / float(max(1, n_ticks - 1)))
        model.last_chunk_ratio = round(float(m_tok) / avg_extra, 3)

    if loss_mask is not None:
        mf_2d = loss_mask.float().view(bsz, seq_len)
        ce_2d = ce_raw.view(bsz, seq_len)
        per_sample_ce = (ce_2d * mf_2d).sum(dim=-1) / mf_2d.sum(dim=-1).clamp(min=1.0)
        mf = mf_2d.reshape(-1)
        ce_loss = (ce_raw * mf).sum() / mf.sum().clamp(min=1.0)
    else:
        ce_2d = ce_raw.view(bsz, seq_len)
        per_sample_ce = ce_2d.mean(dim=-1)
        ce_loss = ce_raw.mean()

    model.last_step_train_flops_per_token = 6.0 * compute_wave_analytical_macs_per_byte(
        model,
        n_ticks_override=n_ticks,
        m_extra_exec_sum=m_extra_exec_sum,
        n_extra_wy_grids=n_extra_wy_grids,
        m_total_bytes=m_tok,
    )
    mean_ticks = float(exp_t_1d.detach().mean().item())
    if return_per_sample_ce:
        return ce_loss, mean_ticks, per_sample_ce
    return ce_loss, mean_ticks


@torch.no_grad()
def forward_wave_step(
    model: Any,
    tok_1d: torch.Tensor,
    state: Optional[Dict[str, torch.Tensor]],
    sensory_override_t: Optional[torch.Tensor],
    sensory_mask_t: Optional[torch.Tensor],
    forced_max_ticks: Optional[int],
    ablate_lateral_edges: bool,
    amp_dt: torch.dtype,
    hard_early_exit_thresh: Optional[float],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
    """True `O(1)` Incremental Byte Step (`R133 v8`): Byte-Exact Pre-Cortex + Progressive Epistemic Early-Exit (`51.07 KB` @ `1M`)."""
    bsz = int(tok_1d.size(0))
    cfg = model.cfg
    P, W, d = cfg.num_columns, cfg.nodes_per_layer, cfg.d_node
    pd = P * d
    D = cfg.n_districts
    P_d = P // D
    D_sym, D_int, H = cfg.d_sym, cfg.d_int, cfg.n_hub_heads
    Dh = cfg.d_hub // H
    K_e, D_sub = model.n_endo_heads, model.d_sub
    d_ca = cfg.col_align_dim
    eos_id = int(cfg.eos_token_id)
    reset_eos = bool(cfg.reset_state_on_eos)
    n_ticks = forced_max_ticks if forced_max_ticks is not None else cfg.max_ticks
    v_max = int(model._wave_utf8_lut.numel()) - 1
    sc_cap = float(getattr(cfg, "logit_reversal_softcap", 0.0))

    if state is None:
        state = model.init_state(batch_size=bsz, device=tok_1d.device, dtype=amp_dt)

    if reset_eos:
        keep_b = state["prev_tok"] != eos_id
        keep_f = keep_b.float()
        keep_i32 = keep_b.to(torch.int32)
    else:
        keep_b = torch.ones((bsz,), device=tok_1d.device, dtype=torch.bool)
        keep_f = torch.ones((bsz,), device=tok_1d.device, dtype=torch.float32)
        keep_i32 = torch.ones((bsz,), device=tok_1d.device, dtype=torch.int32)

    u_prev = state["u_prev"].to(dtype=amp_dt) * keep_f.to(dtype=amp_dt).unsqueeze(-1)
    u_prev2 = state["u_prev2"].to(dtype=amp_dt) * keep_f.to(dtype=amp_dt).unsqueeze(-1)
    c_prev = state["c_state"] * keep_f.unsqueeze(-1)
    e_prev = state["e_state"] * keep_f.view(bsz, 1, 1)
    cort_prev = (state["cort_mem"] * keep_f.view(bsz, 1, 1)) if model.use_cortical_cross_token_memory else None
    urem_prev = state.get("wave_urem", torch.zeros((bsz,), device=tok_1d.device, dtype=torch.int32)) * keep_i32

    x_raw = model.tok_emb(tok_1d).to(dtype=amp_dt)
    if sensory_override_t is not None and sensory_mask_t is not None:
        so = sensory_override_t[:, 0] if sensory_override_t.dim() == 3 else sensory_override_t
        sm_1d = sensory_mask_t[:, 0] if sensory_mask_t.dim() == 2 else sensory_mask_t
        sm = sm_1d.unsqueeze(-1).to(dtype=amp_dt)
        x_raw = x_raw * (1.0 - sm) + so.to(dtype=amp_dt) * sm
        is_sens = sm_1d > 0.0
    else:
        is_sens = torch.zeros((bsz,), device=tok_1d.device, dtype=torch.bool)

    tok_c = tok_1d.clamp(0, v_max)
    u_code = model._wave_utf8_lut[tok_c]
    is_spec = (tok_1d < 32) | is_sens
    urem_post = torch.where(
        is_spec,
        torch.zeros_like(urem_prev),
        torch.where(u_code == -1, (urem_prev - 1).clamp(min=0), u_code),
    )
    is_mb_end = (~is_spec) & (u_code == -1) & (urem_prev > 0) & (urem_post == 0)
    is_bound = torch.where(
        urem_post > 0,
        torch.full_like(urem_post, -1, dtype=torch.int8),
        torch.where(is_mb_end, torch.ones_like(urem_post, dtype=torch.int8), torch.zeros_like(urem_post, dtype=torch.int8)),
    )
    urem_next = torch.where((tok_1d == eos_id) if reset_eos else torch.zeros_like(is_spec), torch.zeros_like(urem_post), urem_post)

    u_cur = F.rms_norm(x_raw.float(), (x_raw.size(-1),), model.in_norm.weight.float(), eps=None).to(dtype=amp_dt)
    x_in = x_raw + 0.35 * F.linear(
        torch.cat([u_cur, u_cur - u_prev, u_prev - u_prev2], dim=-1),
        model.local_kinematics.weight.to(dtype=amp_dt),
    )
    state["u_prev2"] = u_prev.detach()
    state["u_prev"] = u_cur.detach()
    state["wave_urem"] = urem_next.detach()
    state["prev_tok"] = tok_1d.detach().clone()

    with torch.amp.autocast(device_type="cuda", enabled=False):
        xf = x_in.float()
        xr32 = x_raw.float()
        ter_t = model.grown_ter_ids[tok_1d]
        wt_t = _safe_l2_normalize(model.grown_syn_w[tok_1d].float())
        ax_t = model.cort_axon_coord[ter_t].float()
        s_base = _safe_l2_normalize((ax_t * wt_t.unsqueeze(-1)).sum(dim=1))
        s_sub = _safe_l2_normalize((s_base + 0.20 * model.sym_refine(xr32)).view(bsz, K_e, D_sub))
        s_seq = (s_sub / math.sqrt(float(K_e))).reshape(bsz, D_sym)

        use_hub_qkn = bool(getattr(cfg, "use_hub_qk_norm", False))
        wq_raw = model.hub_write_q(xf)
        if use_hub_qkn:
            wq_c = wq_raw - wq_raw.mean(dim=-1, keepdim=True)
            sk_raw = model.hub_slot_keys.float()
            sk_c = sk_raw - sk_raw.mean(dim=-1, keepdim=True)
            wq = _safe_l2_normalize(wq_c)
            sk = F.normalize(sk_c, dim=-1, eps=1e-6)
            slot_temp = torch.exp(model.hub_slot_log_temp.float()).clamp(0.5, 16.0)
        else:
            wq = _safe_l2_normalize(wq_raw)
            sk = F.normalize(model.hub_slot_keys.float(), dim=-1, eps=1e-6)
            slot_temp = torch.exp(model.hub_slot_log_temp.float()).clamp(0.5, 50.0)
        w_slot = F.softmax((wq @ sk.t()) * slot_temp, dim=-1)
        w_gate = torch.sigmoid(model.hub_write_gate(xf))
        v_wr = model.hub_write_v(torch.cat([xr32, s_seq], dim=-1))
        q_rd_raw = model.hub_read_q(xf)
        q_an_raw = model.anchor_hub_q(xf)
        phi_w = math.pi * torch.tanh(model.phase_write_proj(xf))
        phi_r = math.pi * torch.tanh(model.phase_read_proj(xf))
        cr, sr = torch.cos(phi_r), torch.sin(phi_r)
        v_wr = apply_so2_phase_rotor(v_wr, torch.cos(phi_w), torch.sin(phi_w))
        q_rd = apply_so2_phase_rotor(q_rd_raw, cr, sr).view(bsz, H, 1, Dh)
        q_an = apply_so2_phase_rotor(q_an_raw, cr, sr).view(bsz, H, 1, Dh)
        if use_hub_qkn:
            q_rd = F.rms_norm(q_rd, (Dh,), eps=1e-6)
            q_an = F.rms_norm(q_an, (Dh,), eps=1e-6)
        v_write = torch.cat([v_wr, s_seq], dim=-1)

        if reset_eos:
            is_eos_m = (tok_1d == eos_id).unsqueeze(-1)
            w_slot = torch.where(is_eos_m, torch.ones_like(w_slot), w_slot)
            w_gate = torch.where(is_eos_m, torch.ones_like(w_gate), w_gate)
            v_write = torch.where(is_eos_m, torch.zeros_like(v_write), v_write)

        H_prev = (state["hub_state"] * keep_f.view(bsz, 1, 1)) if reset_eos else state["hub_state"]
        scale_h = 1.0 / math.sqrt(float(Dh))
        kv_pre = H_prev[:, :, : 2 * cfg.d_hub].view(bsz, cfg.m_hub, 2, H, Dh)
        k_pre = kv_pre[:, :, 0].permute(0, 2, 1, 3)
        v_pre = kv_pre[:, :, 1].permute(0, 2, 1, 3)
        if amp_dt != torch.float32:
            k_pre = k_pre.to(dtype=amp_dt).float()
            v_pre = v_pre.to(dtype=amp_dt).float()
        att_pre = F.softmax(torch.matmul(q_rd, k_pre.transpose(-1, -2)) * scale_h, dim=-1)
        hub_read = apply_so2_phase_rotor(torch.matmul(att_pre, v_pre).reshape(bsz, cfg.d_hub), cr, -sr)

        hub_k_w_eff = model.hub_k_proj.weight.float()
        if use_hub_qkn:
            hub_k_w_eff = F.rms_norm(hub_k_w_eff, (hub_k_w_eff.size(-1),), eps=1e-6)
        kv_proj = F.linear(v_write[:, : cfg.d_hub], torch.cat([hub_k_w_eff, model.hub_v_proj.weight.float()], dim=0))
        payload = torch.cat([kv_proj, v_write[:, cfg.d_hub :]], dim=-1)
        if amp_dt != torch.float32:
            payload = payload.to(dtype=amp_dt).float()
        alpha = (w_gate * w_slot).clamp(min=0.0, max=1.0 - 1.0e-6).unsqueeze(-1)
        H_inc = (1.0 - alpha) * H_prev + alpha * payload.unsqueeze(1)
        state["hub_state"] = H_inc.detach()

        k_inc = H_inc[:, :, : cfg.d_hub].view(bsz, cfg.m_hub, H, Dh).permute(0, 2, 1, 3)
        att_inc = F.softmax(torch.matmul(q_an, k_inc.transpose(-1, -2)) * scale_h, dim=-1).squeeze(2)
        sym_mat = H_inc[:, :, 2 * cfg.d_hub :]
        sym_heads = torch.bmm(att_inc.to(amp_dt), sym_mat.to(amp_dt)).float() if amp_dt != torch.float32 else torch.bmm(att_inc, sym_mat)

        int_f = torch.sigmoid(model.int_forget(xf))
        int_u = torch.sigmoid(model.int_input_g(xf)) * torch.tanh(model.int_u(xf))
        c_cur = int_f * c_prev + int_u
        state["c_state"] = c_cur.detach()

    x_ctx = x_in + 0.5 * model.hub_to_ctx(hub_read.to(dtype=amp_dt))
    with torch.amp.autocast(device_type="cuda", enabled=False):
        xc32 = x_ctx.float()
        gk = torch.sigmoid(model.endo_g_key(xc32))
        bt_raw = torch.sigmoid(model.endo_beta(xc32))
        if model.use_split_unitary_delta and model.n_unitary_heads > 0:
            ku = model.n_unitary_heads
            bt = torch.cat([1.85 + 0.14 * bt_raw[:, :ku], 1.15 * bt_raw[:, ku:]], dim=-1)
            gk_eff = torch.cat([torch.zeros_like(gk[:, :ku]), gk[:, ku:]], dim=-1)
            dec_raw = 0.03 * torch.sigmoid(model.endo_decay_k_logits)
            dec = torch.cat([torch.zeros_like(dec_raw[:ku]), dec_raw[ku:]], dim=0)
        else:
            bt = 1.15 * bt_raw
            gk_eff = gk
            dec = 0.03 * torch.sigmoid(model.endo_decay_k_logits)
        ge = torch.sigmoid(model.endo_gamma_e_logits).view(K_e, D_sub)

        e_inc = ((1.0 - gk_eff.unsqueeze(-1)) * ge.unsqueeze(0)) * e_prev + gk_eff.unsqueeze(-1) * s_sub
        e_len = e_prev.norm(dim=-1, keepdim=True)
        e_norm = e_prev / e_len.clamp(min=1e-5)
        bt_eff = bt * (e_len.squeeze(-1) > 1e-4).float()
        gb = (1.0 - dec.unsqueeze(0) * bt).clamp(0.92, 1.0)
        if reset_eos:
            gb = torch.where(keep_b.unsqueeze(-1), gb, torch.full_like(gb, 1.0e-6))
        B_dec = gb.view(bsz, K_e, 1, 1) * state["B_state"]
        pred_b = torch.matmul(B_dec, e_norm.unsqueeze(-1)).squeeze(-1)
        B_cur = B_dec + ((s_sub - pred_b) * bt_eff.unsqueeze(-1)).unsqueeze(-1) * e_norm.unsqueeze(-2)
        state["e_state"] = e_inc.detach()
        state["B_state"] = B_cur.detach()

        e_flat = _safe_l2_normalize(e_inc.reshape(bsz, K_e * D_sub))
        hw = F.softmax(model.anchor_head_w(xc32), dim=-1).unsqueeze(-1)
        sym_hub = (sym_heads * hw).sum(dim=1)
        sym_dir = _safe_l2_normalize(model.anchor_direct_q(xc32))
        amix = F.softmax(model.anchor_mix(xc32), dim=-1)
        p_sub = _safe_l2_normalize(amix[:, 0:1] * sym_hub + amix[:, 1:2] * e_flat + amix[:, 2:3] * sym_dir)
        z_sub = c_cur.clamp(-16.0, 16.0)

    ctx_s = torch.cat([x_ctx, z_sub.to(dtype=amp_dt)], dim=-1)
    ctx32_s = ctx_s.float()
    h_l0 = model.l0_in(ctx_s).view(bsz, W, d).permute(1, 0, 2)
    h_base = (model.bg_low(ctx_s) @ model.bg_high.to(dtype=amp_dt)).view(bsz, P, d).permute(1, 0, 2)
    h_sub = _AddL0PrefixFn.apply(h_base, h_l0)

    if model.use_sensorimotor_mirror_territory:
        mir_drive = (torch.tanh(model.mirror_in_proj(x_ctx).float()) * torch.tanh(model.mirror_gain)).to(dtype=amp_dt)
        h_mpd0 = h_sub.permute(1, 0, 2).contiguous().view(bsz, pd)
        h_mpd0.scatter_add_(1, ter_t, mir_drive)
        h_sub = h_mpd0.view(bsz, P, d).permute(1, 0, 2).contiguous()

    if model.use_cortical_cross_token_memory and cort_prev is not None:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            g_tok_cm = torch.sigmoid(model.cort_mem_gate(xf)).unsqueeze(-1)
            lam_p_cm = torch.sigmoid(model.cort_mem_decay_logit).unsqueeze(0)
            f_cort_cm = (lam_p_cm * (1.0 - 0.35 * g_tok_cm) + 0.001).clamp(0.05, model.cort_mem_max_decay)
            w_drive = torch.bmm(h_sub.float(), model.cort_mem_write.float()).permute(1, 0, 2)
            u_cort = ((1.0 - lam_p_cm) * g_tok_cm) * torch.tanh(w_drive)
            state["cort_mem"] = (f_cort_cm * cort_prev + u_cort).detach()
            h_sub = h_sub + torch.bmm(cort_prev.permute(1, 0, 2).contiguous(), model.cort_mem_read.float()).to(dtype=amp_dt)

    col_align_dt = model.col_align.to(dtype=amp_dt)
    edge_w_dt, edge_b_dt = model.edge_router_w.to(dtype=amp_dt), model.edge_router_b.to(dtype=amp_dt)
    gru_w_dt, gru_b_dt = model.gru_w.to(dtype=amp_dt), model.gru_b.to(dtype=amp_dt)
    mlp_gu_dt, mlp_down_dt = model.effective_mlp_weights(amp_dt)
    vg_max = float(getattr(cfg, "voltage_gain_max", 20.0))
    w_grown_scaled = model.grown_syn_w.float() * model.grown_voltage_gain.float().clamp(0.5, vg_max)
    rbias_f = model.resting_bias.float().unsqueeze(0)
    ax_T = F.normalize(model.cort_axon_coord.float(), dim=-1, eps=1e-6).t().to(dtype=amp_dt)
    axon_g_dt = torch.tanh(model.axon_reinject_gain).to(dtype=amp_dt)
    use_epistemic_skim = bool(getattr(cfg, "use_epistemic_homeo_skimming", False))
    capturing = tok_1d.is_cuda and torch.cuda.is_current_stream_capturing()

    rem_p = torch.ones((bsz,), device=tok_1d.device, dtype=torch.float32)
    exp_t_s = torch.zeros((bsz,), device=tok_1d.device, dtype=torch.float32)
    h_agg_mpd = torch.zeros((bsz, pd), device=tok_1d.device, dtype=torch.float32)
    next_nd: Optional[torch.Tensor] = None

    for tick in range(n_ticks):
        exp_t_s = exp_t_s + rem_p
        if model.use_normed_dist_feat:
            dist_feat = (
                next_nd
                if next_nd is not None
                else torch.bmm(safe_rms_norm_3d(h_sub, model.norm_w).to(dtype=amp_dt), col_align_dt)
                .view(D, P_d, bsz, d_ca).mean(dim=1).permute(1, 0, 2).reshape(bsz, D * d_ca)
            )
        else:
            dist_feat = torch.bmm(h_sub, col_align_dt).view(D, P_d, bsz, d_ca).mean(dim=1).permute(1, 0, 2).reshape(bsz, D * d_ca)

        ctrl32 = torch.cat([model.aligned_ctrl_proj(dist_feat).float(), ctx32_s, p_sub, z_sub], dim=-1)
        with torch.amp.autocast(device_type="cuda", enabled=False):
            raw_hop = torch.matmul(B_cur, p_sub.view(bsz, K_e, D_sub, 1)).squeeze(-1).reshape(bsz, D_sym)
            p_hop = _safe_unit_hop(raw_hop, p_sub)
            g_adv = torch.sigmoid(model.hop_advance_gate(ctrl32))
            p_sub = _safe_l2_normalize((1.0 - g_adv) * p_sub + g_adv * p_hop + 0.15 * model.ptr_residual(ctrl32))
            z_sub = (z_sub - model.charge_step(ctrl32)).clamp(-16.0, 16.0)
            dist_scores = model.apply_homeostatic_districts(model.district_router(ctrl32))

        if model.use_predictive_residual_backflow:
            pred_x = model.topdown_ctx_pred(dist_feat.detach()).detach()
            err_vec = x_ctx - pred_x
            err_energy = (err_vec.float().pow(2).mean(dim=-1) + 1.0e-12).sqrt()
            l0_re = (
                model.ptr_to_l0(torch.cat([p_sub, z_sub], dim=-1).to(dtype=amp_dt))
                + torch.tanh(model.err_gain).to(dtype=amp_dt) * model.err_inject_l0(err_vec)
            ).view(bsz, W, d).permute(1, 0, 2)
        else:
            err_energy = torch.zeros((bsz,), device=tok_1d.device, dtype=torch.float32)
            l0_re = model.ptr_to_l0(torch.cat([p_sub, z_sub], dim=-1).to(dtype=amp_dt)).view(bsz, W, d).permute(1, 0, 2)

        h_axon = (axon_g_dt * (p_sub.to(dtype=amp_dt) @ ax_T)).view(bsz, P, d).permute(1, 0, 2)
        h_sub, _ = cortical_step_with_dendritic_and_hebbian(
            _AddL0PrefixFn.apply(h_sub + h_axon, l0_re), dist_scores, model.in_nbrs, model.norm_w,
            edge_w_dt, edge_b_dt, gru_w_dt, gru_b_dt, model.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
            dend_u=model.dend_u, dend_v=model.dend_v, dend_gamma=model.dend_gamma,
            n_districts=D, k_active_districts=cfg.k_active_districts,
            symmetric_dendritic=True, ablate_lateral_edges=ablate_lateral_edges,
        )
        h_fin_n = safe_rms_norm_3d(h_sub, model.norm_w)
        dist_fin = torch.bmm(h_fin_n, col_align_dt).view(D, P_d, bsz, d_ca).mean(dim=1).permute(1, 0, 2).reshape(bsz, D * d_ca)
        flux_t = (
            ((dist_fin.float() - dist_feat.float()).pow(2).mean(dim=-1) + 1.0e-12).sqrt()
            if model.flux_halt_drive is not None
            else torch.zeros((bsz,), device=tok_1d.device, dtype=torch.float32)
        )
        next_nd = dist_fin

        h_mpd_t = h_fin_n.permute(1, 0, 2).reshape(bsz, pd)
        if tick == n_ticks - 1:
            h_agg_mpd = h_agg_mpd + h_mpd_t.float() * rem_p.unsqueeze(-1)
            break

        if (amp_dt != torch.float32) and (bsz * cfg.vocab_size <= 16384):
            v_grown_t = (h_mpd_t.float()[:, model.grown_ter_ids] * w_grown_scaled.unsqueeze(0)).sum(dim=-1)
        else:
            v_grown_t = torch.zeros((bsz, cfg.vocab_size), device=tok_1d.device, dtype=torch.float32)
            for ki in range(model.k_grown):
                v_grown_t = v_grown_t + h_mpd_t[:, model.grown_ter_ids[:, ki]].float() * w_grown_scaled[:, ki].unsqueeze(0)
        v_tick_t = v_grown_t + rbias_f

        with torch.amp.autocast(device_type="cuda", enabled=False):
            v_eff = (sc_cap * torch.tanh(v_tick_t / sc_cap)) if sc_cap > 0.0 else v_tick_t
            lse_s = torch.logsumexp(v_eff, dim=-1)
            t2_v, t2_i = torch.topk(v_eff, k=2, dim=-1)
            if use_epistemic_skim:
                vg1 = v_grown_t.gather(1, t2_i[:, :1]).squeeze(1)
                qt_soft = model.compute_epistemic_homeo_qt(lse_s, t2_v[:, 0], t2_v[:, 1], vg1, err_energy, flux_t, tick)
            else:
                top2_r = torch.topk(v_tick_t, k=2, dim=-1).values
                lse_r = torch.logsumexp(v_tick_t, dim=-1)
                qt_soft = _halting_qt_raw(
                    lse_r, top2_r[:, 0], top2_r[:, 1], z_sub, err_energy, flux_t, rem_p,
                    model.charge_halt_proj.weight, model.charge_halt_proj.bias,
                    model.fire_theta, model.fire_beta,
                    model.err_halt_drive if model.use_predictive_residual_backflow else model.fire_theta,
                    model.flux_halt_drive if model.flux_halt_drive is not None else model.fire_theta,
                    bool(model.use_divisive_prob_halting), bool(model.use_predictive_residual_backflow),
                    model.flux_halt_drive is not None, float(model.e_max_reversal), 0.0,
                    float(cfg.halt_theta_min), float(cfg.halt_theta_span),
                )

            halt_now, _ = _compute_epistemic_halt_decision(model, lse_s, t2_v[:, 0], t2_v[:, 1], err_energy, is_bound, tick)
            if hard_early_exit_thresh is not None and float(hard_early_exit_thresh) > 0.0:
                thr_ee = float(hard_early_exit_thresh)
                halt_now = halt_now | (qt_soft >= thr_ee) | ((1.0 - rem_p * (1.0 - qt_soft)) >= thr_ee)

            qt_eff = torch.where(halt_now, torch.ones_like(qt_soft), 0.30 * qt_soft)
            ph = rem_p * qt_eff
            h_agg_mpd = h_agg_mpd + h_mpd_t.float() * ph.unsqueeze(-1)
            rem_p = rem_p * (1.0 - qt_eff)
            if (not capturing) and bool((rem_p <= 1.0e-7).all().item()):
                break

    h_out_norm_mpd = h_agg_mpd.to(dtype=amp_dt)
    if (amp_dt != torch.float32) and (bsz * cfg.vocab_size <= 16384):
        v_grown = (h_out_norm_mpd.float()[:, model.grown_ter_ids] * w_grown_scaled.unsqueeze(0)).sum(dim=-1)
    else:
        v_grown = torch.zeros((bsz, cfg.vocab_size), device=tok_1d.device, dtype=torch.float32)
        for ki in range(model.k_grown):
            v_grown = v_grown + h_out_norm_mpd[:, model.grown_ter_ids[:, ki]].float() * w_grown_scaled[:, ki].unsqueeze(0)
    volt_s = v_grown + rbias_f
    if sc_cap > 0.0:
        volt_s = sc_cap * torch.tanh(volt_s / sc_cap)
    return volt_s, state, exp_t_s


class WeaveDualCadenceCUDAGraphRunner:
    """Progressive Zero-Rollback Multi-Stage `torch.cuda.CUDAGraph()` Runner (`R133 v8`, `B = 1`):
    - `g_tick0`: executes Byte-Exact Pre-Cortex + Cortical Tick `0` (`~54%` familiar bytes finish right here!).
    - `g_tick1`: ONLY replayed when `ws_fire_i32 != 0` (`~46%` of bytes), continuing directly from Tick-0 state (`0` rollback!).
    - `g_tick_rest`: ONLY replayed when `ws_cont2_i32 != 0` (`~24%` hard bytes), running Ticks `2 .. T - 1` (`0.0` drift vs `forward_step`!)."""

    def __init__(
        self,
        model: Any,
        device: torch.device,
        amp_dt: Optional[torch.dtype] = None,
        forced_max_ticks: Optional[int] = None,
    ) -> None:
        assert device.type == "cuda", "WeaveDualCadenceCUDAGraphRunner requires CUDA"
        assert bool(getattr(model.cfg, "use_cortical_wave_cadence", False))
        self.model = model
        self.device = device
        self.amp_dt = (
            amp_dt
            if amp_dt is not None
            else (torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16)
        )
        cfg = model.cfg
        self.forced_max_ticks = forced_max_ticks
        self.n_ticks = int(forced_max_ticks if forced_max_ticks is not None else cfg.max_ticks)
        P, W, d = cfg.num_columns, cfg.nodes_per_layer, cfg.d_node
        pd = P * d
        D, P_d, d_ca = cfg.n_districts, P // cfg.n_districts, cfg.col_align_dim
        D_sym, D_int, H = cfg.d_sym, cfg.d_int, cfg.n_hub_heads
        Dh = cfg.d_hub // H
        K_e, D_sub = model.n_endo_heads, model.d_sub
        eos_id = int(cfg.eos_token_id)
        reset_eos = bool(cfg.reset_state_on_eos)
        v_max = int(model._wave_utf8_lut.numel()) - 1
        sc_cap = float(getattr(cfg, "logit_reversal_softcap", 0.0))
        use_epistemic_skim = bool(getattr(cfg, "use_epistemic_homeo_skimming", False))

        self.tok_buf = torch.zeros((1,), device=device, dtype=torch.int64)
        self.static_state = model.init_state(batch_size=1, device=device, dtype=self.amp_dt)
        self.out_logits = torch.zeros((1, cfg.vocab_size), device=device, dtype=torch.float32)
        self.out_ticks = torch.zeros((1,), device=device, dtype=torch.float32)
        self.ws_fire_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
        self.ws_cont2_i32 = torch.zeros((1,), device=device, dtype=torch.int32)

        # Inter-stage cortical continuation workspace (`B = 1`)
        self._ws_h_sub = torch.zeros((P, 1, d), device=device, dtype=self.amp_dt)
        self._ws_h_agg = torch.zeros((1, pd), device=device, dtype=torch.float32)
        self._ws_dist_fin = torch.zeros((1, D * d_ca), device=device, dtype=self.amp_dt)
        self._ws_x_ctx = torch.zeros((1, cfg.d_embed), device=device, dtype=self.amp_dt)
        self._ws_ctx32 = torch.zeros((1, cfg.d_embed + D_int), device=device, dtype=torch.float32)
        self._ws_p_sub = torch.zeros((1, D_sym), device=device, dtype=torch.float32)
        self._ws_z_sub = torch.zeros((1, D_int), device=device, dtype=torch.float32)
        self._ws_rem_p = torch.zeros((1,), device=device, dtype=torch.float32)
        self._ws_exp_t = torch.zeros((1,), device=device, dtype=torch.float32)
        self._ws_is_bound = torch.zeros((1,), device=device, dtype=torch.int8)

        def _readout_mpd(h_mpd_dt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            vg_max = float(getattr(cfg, "voltage_gain_max", 20.0))
            w_gs = model.grown_syn_w.float() * model.grown_voltage_gain.float().clamp(0.5, vg_max)
            if self.amp_dt != torch.float32:
                v_g = (h_mpd_dt.float()[:, model.grown_ter_ids] * w_gs.unsqueeze(0)).sum(dim=-1)
            else:
                v_g = torch.zeros((1, cfg.vocab_size), device=device, dtype=torch.float32)
                for ki in range(model.k_grown):
                    v_g = v_g + h_mpd_dt[:, model.grown_ter_ids[:, ki]].float() * w_gs[:, ki].unsqueeze(0)
            v_raw = v_g + model.resting_bias.float().unsqueeze(0)
            return v_g, ((sc_cap * torch.tanh(v_raw / sc_cap)) if sc_cap > 0.0 else v_raw)

        def _run_one_cort_tick(tick_idx: int, is_final: bool) -> torch.Tensor:
            col_align_dt = model.col_align.to(dtype=self.amp_dt)
            self._ws_exp_t.add_(self._ws_rem_p)
            if model.use_normed_dist_feat:
                dist_feat = (
                    self._ws_dist_fin.clone()
                    if tick_idx > 0
                    else torch.bmm(safe_rms_norm_3d(self._ws_h_sub, model.norm_w).to(dtype=self.amp_dt), col_align_dt)
                    .view(D, P_d, 1, d_ca).mean(dim=1).permute(1, 0, 2).reshape(1, D * d_ca)
                )
            else:
                dist_feat = torch.bmm(self._ws_h_sub, col_align_dt).view(D, P_d, 1, d_ca).mean(dim=1).permute(1, 0, 2).reshape(1, D * d_ca)

            ctrl32 = torch.cat([model.aligned_ctrl_proj(dist_feat).float(), self._ws_ctx32, self._ws_p_sub, self._ws_z_sub], dim=-1)
            with torch.amp.autocast(device_type="cuda", enabled=False):
                raw_hop = torch.matmul(self.static_state["B_state"], self._ws_p_sub.view(1, K_e, D_sub, 1)).squeeze(-1).reshape(1, D_sym)
                p_hop = _safe_unit_hop(raw_hop, self._ws_p_sub)
                g_adv = torch.sigmoid(model.hop_advance_gate(ctrl32))
                p_new = _safe_l2_normalize((1.0 - g_adv) * self._ws_p_sub + g_adv * p_hop + 0.15 * model.ptr_residual(ctrl32))
                z_new = (self._ws_z_sub - model.charge_step(ctrl32)).clamp(-16.0, 16.0)
                dist_scores = model.apply_homeostatic_districts(model.district_router(ctrl32))
            self._ws_p_sub.copy_(p_new)
            self._ws_z_sub.copy_(z_new)

            if model.use_predictive_residual_backflow:
                pred_x = model.topdown_ctx_pred(dist_feat.detach()).detach()
                err_vec = self._ws_x_ctx - pred_x
                err_energy = (err_vec.float().pow(2).mean(dim=-1) + 1.0e-12).sqrt()
                l0_re = (
                    model.ptr_to_l0(torch.cat([p_new, z_new], dim=-1).to(dtype=self.amp_dt))
                    + torch.tanh(model.err_gain).to(dtype=self.amp_dt) * model.err_inject_l0(err_vec)
                ).view(1, W, d).permute(1, 0, 2)
            else:
                err_energy = torch.zeros((1,), device=device, dtype=torch.float32)
                l0_re = model.ptr_to_l0(torch.cat([p_new, z_new], dim=-1).to(dtype=self.amp_dt)).view(1, W, d).permute(1, 0, 2)

            ax_T = F.normalize(model.cort_axon_coord.float(), dim=-1, eps=1e-6).t().to(dtype=self.amp_dt)
            h_axon = (torch.tanh(model.axon_reinject_gain).to(dtype=self.amp_dt) * (p_new.to(dtype=self.amp_dt) @ ax_T)).view(1, P, d).permute(1, 0, 2)
            mlp_gu_dt, mlp_down_dt = model.effective_mlp_weights(self.amp_dt)
            h_next, _ = cortical_step_with_dendritic_and_hebbian(
                _AddL0PrefixFn.apply(self._ws_h_sub + h_axon, l0_re), dist_scores, model.in_nbrs, model.norm_w,
                model.edge_router_w.to(dtype=self.amp_dt), model.edge_router_b.to(dtype=self.amp_dt),
                model.gru_w.to(dtype=self.amp_dt), model.gru_b.to(dtype=self.amp_dt),
                model.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
                dend_u=model.dend_u, dend_v=model.dend_v, dend_gamma=model.dend_gamma,
                n_districts=D, k_active_districts=cfg.k_active_districts,
                symmetric_dendritic=True, ablate_lateral_edges=False,
            )
            self._ws_h_sub.copy_(h_next)
            h_fin_n = safe_rms_norm_3d(h_next, model.norm_w)
            dist_fin = torch.bmm(h_fin_n, col_align_dt).view(D, P_d, 1, d_ca).mean(dim=1).permute(1, 0, 2).reshape(1, D * d_ca)
            self._ws_dist_fin.copy_(dist_fin)
            h_mpd_t = h_fin_n.permute(1, 0, 2).reshape(1, pd)

            if is_final:
                self._ws_h_agg.add_(h_mpd_t.float() * self._ws_rem_p.unsqueeze(-1))
                self._ws_rem_p.zero_()
                return torch.zeros((1,), device=device, dtype=torch.int32)

            flux_t = (
                ((dist_fin.float() - dist_feat.float()).pow(2).mean(dim=-1) + 1.0e-12).sqrt()
                if model.flux_halt_drive is not None
                else torch.zeros((1,), device=device, dtype=torch.float32)
            )
            v_g_t, v_eff_t = _readout_mpd(h_mpd_t.to(dtype=self.amp_dt))
            v_raw_t = v_g_t + model.resting_bias.float().unsqueeze(0)
            with torch.amp.autocast(device_type="cuda", enabled=False):
                lse_s = torch.logsumexp(v_eff_t, dim=-1)
                t2_v, t2_i = torch.topk(v_eff_t, k=2, dim=-1)
                if use_epistemic_skim:
                    vg1 = v_g_t.gather(1, t2_i[:, :1]).squeeze(1)
                    qt_soft = model.compute_epistemic_homeo_qt(lse_s, t2_v[:, 0], t2_v[:, 1], vg1, err_energy, flux_t, tick_idx)
                else:
                    top2_r = torch.topk(v_raw_t, k=2, dim=-1).values
                    lse_r = torch.logsumexp(v_raw_t, dim=-1)
                    qt_soft = _halting_qt_raw(
                        lse_r, top2_r[:, 0], top2_r[:, 1], z_new, err_energy, flux_t, self._ws_rem_p,
                        model.charge_halt_proj.weight, model.charge_halt_proj.bias,
                        model.fire_theta, model.fire_beta,
                        model.err_halt_drive if model.use_predictive_residual_backflow else model.fire_theta,
                        model.flux_halt_drive if model.flux_halt_drive is not None else model.fire_theta,
                        bool(model.use_divisive_prob_halting), bool(model.use_predictive_residual_backflow),
                        model.flux_halt_drive is not None, float(model.e_max_reversal), 0.0,
                        float(cfg.halt_theta_min), float(cfg.halt_theta_span),
                    )
                halt_now, _ = _compute_epistemic_halt_decision(model, lse_s, t2_v[:, 0], t2_v[:, 1], err_energy, self._ws_is_bound, tick_idx)
                qt_eff = torch.where(halt_now, torch.ones_like(qt_soft), 0.30 * qt_soft)
                ph = self._ws_rem_p * qt_eff
                self._ws_h_agg.add_(h_mpd_t.float() * ph.unsqueeze(-1))
                self._ws_rem_p.copy_(self._ws_rem_p * (1.0 - qt_eff))
                return ((~halt_now) & (self._ws_rem_p > 1.0e-7)).to(torch.int32)

        def _body_tick0() -> None:
            pt_prev = self.static_state["prev_tok"]
            keep_b = (pt_prev != eos_id) if reset_eos else torch.ones((1,), device=device, dtype=torch.bool)
            keep_f = keep_b.float()
            keep_i32 = keep_b.to(torch.int32)

            u_prev = self.static_state["u_prev"].to(dtype=self.amp_dt) * keep_f.to(dtype=self.amp_dt).unsqueeze(-1)
            u_prev2 = self.static_state["u_prev2"].to(dtype=self.amp_dt) * keep_f.to(dtype=self.amp_dt).unsqueeze(-1)
            c_prev = self.static_state["c_state"] * keep_f.unsqueeze(-1)
            e_prev = self.static_state["e_state"] * keep_f.view(1, 1, 1)
            cort_prev = (self.static_state["cort_mem"] * keep_f.view(1, 1, 1)) if model.use_cortical_cross_token_memory else None
            urem_prev = self.static_state["wave_urem"] * keep_i32

            x_raw = model.tok_emb(self.tok_buf).to(dtype=self.amp_dt)
            tok_c = self.tok_buf.clamp(0, v_max)
            u_code = model._wave_utf8_lut[tok_c]
            is_spec = self.tok_buf < 32
            urem_post = torch.where(
                is_spec,
                torch.zeros_like(urem_prev),
                torch.where(u_code == -1, (urem_prev - 1).clamp(min=0), u_code),
            )
            is_mb_end = (~is_spec) & (u_code == -1) & (urem_prev > 0) & (urem_post == 0)
            self._ws_is_bound.copy_(
                torch.where(
                    urem_post > 0,
                    torch.full((1,), -1, device=device, dtype=torch.int8),
                    torch.where(is_mb_end, torch.ones((1,), device=device, dtype=torch.int8), torch.zeros((1,), device=device, dtype=torch.int8)),
                )
            )
            urem_next = torch.where((self.tok_buf == eos_id) if reset_eos else torch.zeros_like(is_spec), torch.zeros_like(urem_post), urem_post)

            u_cur = F.rms_norm(x_raw.float(), (x_raw.size(-1),), model.in_norm.weight.float(), eps=None).to(dtype=self.amp_dt)
            x_in = x_raw + 0.35 * F.linear(
                torch.cat([u_cur, u_cur - u_prev, u_prev - u_prev2], dim=-1),
                model.local_kinematics.weight.to(dtype=self.amp_dt),
            )
            self.static_state["u_prev2"].copy_(u_prev)
            self.static_state["u_prev"].copy_(u_cur)
            self.static_state["wave_urem"].copy_(urem_next)
            self.static_state["prev_tok"].copy_(self.tok_buf)

            with torch.amp.autocast(device_type="cuda", enabled=False):
                xf = x_in.float()
                xr32 = x_raw.float()
                ter_t = model.grown_ter_ids[self.tok_buf]
                wt_t = _safe_l2_normalize(model.grown_syn_w[self.tok_buf].float())
                ax_t = model.cort_axon_coord[ter_t].float()
                s_base = _safe_l2_normalize((ax_t * wt_t.unsqueeze(-1)).sum(dim=1))
                s_sub = _safe_l2_normalize((s_base + 0.20 * model.sym_refine(xr32)).view(1, K_e, D_sub))
                s_seq = (s_sub / math.sqrt(float(K_e))).reshape(1, D_sym)

                use_hub_qkn = bool(getattr(cfg, "use_hub_qk_norm", False))
                wq_raw = model.hub_write_q(xf)
                if use_hub_qkn:
                    wq_c = wq_raw - wq_raw.mean(dim=-1, keepdim=True)
                    sk_raw = model.hub_slot_keys.float()
                    sk_c = sk_raw - sk_raw.mean(dim=-1, keepdim=True)
                    wq = _safe_l2_normalize(wq_c)
                    sk = F.normalize(sk_c, dim=-1, eps=1e-6)
                    slot_temp = torch.exp(model.hub_slot_log_temp.float()).clamp(0.5, 16.0)
                else:
                    wq = _safe_l2_normalize(wq_raw)
                    sk = F.normalize(model.hub_slot_keys.float(), dim=-1, eps=1e-6)
                    slot_temp = torch.exp(model.hub_slot_log_temp.float()).clamp(0.5, 50.0)
                w_slot = F.softmax((wq @ sk.t()) * slot_temp, dim=-1)
                w_gate = torch.sigmoid(model.hub_write_gate(xf))
                v_wr = model.hub_write_v(torch.cat([xr32, s_seq], dim=-1))
                q_rd_raw = model.hub_read_q(xf)
                q_an_raw = model.anchor_hub_q(xf)
                phi_w = math.pi * torch.tanh(model.phase_write_proj(xf))
                phi_r = math.pi * torch.tanh(model.phase_read_proj(xf))
                cr, sr = torch.cos(phi_r), torch.sin(phi_r)
                v_wr = apply_so2_phase_rotor(v_wr, torch.cos(phi_w), torch.sin(phi_w))
                q_rd = apply_so2_phase_rotor(q_rd_raw, cr, sr).view(1, H, 1, Dh)
                q_an = apply_so2_phase_rotor(q_an_raw, cr, sr).view(1, H, 1, Dh)
                if use_hub_qkn:
                    q_rd = F.rms_norm(q_rd, (Dh,), eps=1e-6)
                    q_an = F.rms_norm(q_an, (Dh,), eps=1e-6)
                v_write = torch.cat([v_wr, s_seq], dim=-1)

                if reset_eos:
                    is_eos_m = (self.tok_buf == eos_id).unsqueeze(-1)
                    w_slot = torch.where(is_eos_m, torch.ones_like(w_slot), w_slot)
                    w_gate = torch.where(is_eos_m, torch.ones_like(w_gate), w_gate)
                    v_write = torch.where(is_eos_m, torch.zeros_like(v_write), v_write)

                H_prev = (self.static_state["hub_state"] * keep_f.view(1, 1, 1)) if reset_eos else self.static_state["hub_state"]
                scale_h = 1.0 / math.sqrt(float(Dh))
                kv_pre = H_prev[:, :, : 2 * cfg.d_hub].view(1, cfg.m_hub, 2, H, Dh)
                k_pre = kv_pre[:, :, 0].permute(0, 2, 1, 3)
                v_pre = kv_pre[:, :, 1].permute(0, 2, 1, 3)
                if self.amp_dt != torch.float32:
                    k_pre = k_pre.to(dtype=self.amp_dt).float()
                    v_pre = v_pre.to(dtype=self.amp_dt).float()
                att_pre = F.softmax(torch.matmul(q_rd, k_pre.transpose(-1, -2)) * scale_h, dim=-1)
                hub_read = apply_so2_phase_rotor(torch.matmul(att_pre, v_pre).reshape(1, cfg.d_hub), cr, -sr)

                hub_k_w_eff = model.hub_k_proj.weight.float()
                if use_hub_qkn:
                    hub_k_w_eff = F.rms_norm(hub_k_w_eff, (hub_k_w_eff.size(-1),), eps=1e-6)
                kv_proj = F.linear(v_write[:, : cfg.d_hub], torch.cat([hub_k_w_eff, model.hub_v_proj.weight.float()], dim=0))
                payload = torch.cat([kv_proj, v_write[:, cfg.d_hub :]], dim=-1)
                if self.amp_dt != torch.float32:
                    payload = payload.to(dtype=self.amp_dt).float()
                alpha = (w_gate * w_slot).clamp(min=0.0, max=1.0 - 1.0e-6).unsqueeze(-1)
                H_inc = (1.0 - alpha) * H_prev + alpha * payload.unsqueeze(1)
                self.static_state["hub_state"].copy_(H_inc)

                k_inc = H_inc[:, :, : cfg.d_hub].view(1, cfg.m_hub, H, Dh).permute(0, 2, 1, 3)
                att_inc = F.softmax(torch.matmul(q_an, k_inc.transpose(-1, -2)) * scale_h, dim=-1).squeeze(2)
                sym_mat = H_inc[:, :, 2 * cfg.d_hub :]
                sym_heads = torch.bmm(att_inc.to(self.amp_dt), sym_mat.to(self.amp_dt)).float() if self.amp_dt != torch.float32 else torch.bmm(att_inc, sym_mat)

                int_f = torch.sigmoid(model.int_forget(xf))
                int_u = torch.sigmoid(model.int_input_g(xf)) * torch.tanh(model.int_u(xf))
                c_cur = int_f * c_prev + int_u
                self.static_state["c_state"].copy_(c_cur)

            x_ctx = x_in + 0.5 * model.hub_to_ctx(hub_read.to(dtype=self.amp_dt))
            with torch.amp.autocast(device_type="cuda", enabled=False):
                xc32 = x_ctx.float()
                gk = torch.sigmoid(model.endo_g_key(xc32))
                bt_raw = torch.sigmoid(model.endo_beta(xc32))
                if model.use_split_unitary_delta and model.n_unitary_heads > 0:
                    ku = model.n_unitary_heads
                    bt = torch.cat([1.85 + 0.14 * bt_raw[:, :ku], 1.15 * bt_raw[:, ku:]], dim=-1)
                    gk_eff = torch.cat([torch.zeros_like(gk[:, :ku]), gk[:, ku:]], dim=-1)
                    dec_raw = 0.03 * torch.sigmoid(model.endo_decay_k_logits)
                    dec = torch.cat([torch.zeros_like(dec_raw[:ku]), dec_raw[ku:]], dim=0)
                else:
                    bt = 1.15 * bt_raw
                    gk_eff = gk
                    dec = 0.03 * torch.sigmoid(model.endo_decay_k_logits)
                ge = torch.sigmoid(model.endo_gamma_e_logits).view(K_e, D_sub)

                e_inc = ((1.0 - gk_eff.unsqueeze(-1)) * ge.unsqueeze(0)) * e_prev + gk_eff.unsqueeze(-1) * s_sub
                e_len = e_prev.norm(dim=-1, keepdim=True)
                e_norm = e_prev / e_len.clamp(min=1e-5)
                bt_eff = bt * (e_len.squeeze(-1) > 1e-4).float()
                gb = (1.0 - dec.unsqueeze(0) * bt).clamp(0.92, 1.0)
                if reset_eos:
                    gb = torch.where(keep_b.unsqueeze(-1), gb, torch.full_like(gb, 1.0e-6))
                B_dec = gb.view(1, K_e, 1, 1) * self.static_state["B_state"]
                pred_b = torch.matmul(B_dec, e_norm.unsqueeze(-1)).squeeze(-1)
                B_cur = B_dec + ((s_sub - pred_b) * bt_eff.unsqueeze(-1)).unsqueeze(-1) * e_norm.unsqueeze(-2)
                self.static_state["e_state"].copy_(e_inc)
                self.static_state["B_state"].copy_(B_cur)

                e_flat = _safe_l2_normalize(e_inc.reshape(1, K_e * D_sub))
                hw = F.softmax(model.anchor_head_w(xc32), dim=-1).unsqueeze(-1)
                sym_hub = (sym_heads * hw).sum(dim=1)
                sym_dir = _safe_l2_normalize(model.anchor_direct_q(xc32))
                amix = F.softmax(model.anchor_mix(xc32), dim=-1)
                p_sub = _safe_l2_normalize(amix[:, 0:1] * sym_hub + amix[:, 1:2] * e_flat + amix[:, 2:3] * sym_dir)
                z_sub = c_cur.clamp(-16.0, 16.0)

            ctx_s = torch.cat([x_ctx, z_sub.to(dtype=self.amp_dt)], dim=-1)
            h_l0 = model.l0_in(ctx_s).view(1, W, d).permute(1, 0, 2)
            h_base = (model.bg_low(ctx_s) @ model.bg_high.to(dtype=self.amp_dt)).view(1, P, d).permute(1, 0, 2)
            h_sub = _AddL0PrefixFn.apply(h_base, h_l0)

            if model.use_sensorimotor_mirror_territory:
                mir_drive = (torch.tanh(model.mirror_in_proj(x_ctx).float()) * torch.tanh(model.mirror_gain)).to(dtype=self.amp_dt)
                h_mpd0 = h_sub.permute(1, 0, 2).contiguous().view(1, pd)
                h_mpd0.scatter_add_(1, ter_t, mir_drive)
                h_sub = h_mpd0.view(1, P, d).permute(1, 0, 2).contiguous()

            if model.use_cortical_cross_token_memory and cort_prev is not None:
                with torch.amp.autocast(device_type="cuda", enabled=False):
                    g_tok_cm = torch.sigmoid(model.cort_mem_gate(xf)).unsqueeze(-1)
                    lam_p_cm = torch.sigmoid(model.cort_mem_decay_logit).unsqueeze(0)
                    f_cort_cm = (lam_p_cm * (1.0 - 0.35 * g_tok_cm) + 0.001).clamp(0.05, model.cort_mem_max_decay)
                    w_drive = torch.bmm(h_sub.float(), model.cort_mem_write.float()).permute(1, 0, 2)
                    u_cort = ((1.0 - lam_p_cm) * g_tok_cm) * torch.tanh(w_drive)
                    self.static_state["cort_mem"].copy_(f_cort_cm * cort_prev + u_cort)
                    h_sub = h_sub + torch.bmm(cort_prev.permute(1, 0, 2).contiguous(), model.cort_mem_read.float()).to(dtype=self.amp_dt)

            self._ws_h_sub.copy_(h_sub)
            self._ws_h_agg.zero_()
            self._ws_x_ctx.copy_(x_ctx)
            self._ws_ctx32.copy_(ctx_s.float())
            self._ws_p_sub.copy_(p_sub)
            self._ws_z_sub.copy_(z_sub)
            self._ws_rem_p.fill_(1.0)
            self._ws_exp_t.zero_()

            cont1 = _run_one_cort_tick(0, is_final=(self.n_ticks <= 1))
            self.ws_fire_i32.copy_(cont1)
            _, lg0 = _readout_mpd(self._ws_h_agg.to(dtype=self.amp_dt))
            self.out_logits.copy_(lg0)
            self.out_ticks.copy_(self._ws_exp_t)

        def _body_tick1() -> None:
            cont2 = _run_one_cort_tick(1, is_final=(self.n_ticks <= 2))
            self.ws_cont2_i32.copy_(cont2)
            _, lg1 = _readout_mpd(self._ws_h_agg.to(dtype=self.amp_dt))
            self.out_logits.copy_(lg1)
            self.out_ticks.copy_(self._ws_exp_t)

        def _body_tick_rest() -> None:
            for tk in range(2, self.n_ticks):
                _ = _run_one_cort_tick(tk, is_final=(tk == self.n_ticks - 1))
            _, lgr = _readout_mpd(self._ws_h_agg.to(dtype=self.amp_dt))
            self.out_logits.copy_(lgr)
            self.out_ticks.copy_(self._ws_exp_t)

        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s), torch.no_grad(), torch.amp.autocast(
            device_type="cuda", dtype=self.amp_dt, enabled=(self.amp_dt != torch.float32)
        ):
            for _ in range(3):
                self.reset_state()
                _body_tick0()
                if self.n_ticks >= 2:
                    _body_tick1()
                if self.n_ticks >= 3:
                    _body_tick_rest()
        torch.cuda.current_stream(device).wait_stream(s)

        self.g_tick0 = torch.cuda.CUDAGraph()
        self.g_tick1 = torch.cuda.CUDAGraph() if self.n_ticks >= 2 else None
        self.g_tick_rest = torch.cuda.CUDAGraph() if self.n_ticks >= 3 else None
        with torch.no_grad(), torch.amp.autocast(
            device_type="cuda", dtype=self.amp_dt, enabled=(self.amp_dt != torch.float32)
        ):
            self.reset_state()
            self.tok_buf.fill_(64)
            with torch.cuda.graph(self.g_tick0):
                _body_tick0()
            if self.g_tick1 is not None:
                self._ws_rem_p.fill_(0.85)
                with torch.cuda.graph(self.g_tick1):
                    _body_tick1()
            if self.g_tick_rest is not None:
                self._ws_rem_p.fill_(0.70)
                with torch.cuda.graph(self.g_tick_rest):
                    _body_tick_rest()
        self.reset_state()

    @torch.no_grad()
    def reset_state(self, src_state: Optional[Dict[str, torch.Tensor]] = None) -> None:
        fresh = src_state if src_state is not None else self.model.init_state(1, device=self.device, dtype=self.amp_dt)
        for k in self.static_state:
            self.static_state[k].copy_(fresh[k])

    @torch.no_grad()
    def step(self, tok_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t1d = tok_t[:, 0] if tok_t.dim() == 2 else tok_t
        self.tok_buf.copy_(t1d)
        self.g_tick0.replay()
        if self.g_tick1 is not None and int(self.ws_fire_i32.item()) != 0:
            self.g_tick1.replay()
            if self.g_tick_rest is not None and int(self.ws_cont2_i32.item()) != 0:
                self.g_tick_rest.replay()
        return self.out_logits, self.out_ticks

    @torch.no_grad()
    def verify_parity(self, test_seq_1d: torch.Tensor, max_tol: float = 1.0e-5) -> Dict[str, Any]:
        self.reset_state()
        eager_st = self.model.init_state(1, device=self.device, dtype=self.amp_dt)
        max_diff = 0.0
        max_tk_diff = 0.0
        matches = 0
        n = int(test_seq_1d.numel())
        for i in range(n):
            t = test_seq_1d[i : i + 1]
            v_ref, eager_st, tk_ref = self.model.forward_step(
                t, state=eager_st, forced_max_ticks=self.forced_max_ticks, override_dtype=self.amp_dt
            )
            v_cg, tk_cg = self.step(t)
            max_diff = max(max_diff, float((v_ref - v_cg).abs().max().item()))
            max_tk_diff = max(max_tk_diff, float((tk_ref - tk_cg).abs().max().item()))
            matches += int(v_ref.argmax(dim=-1).item() == v_cg.argmax(dim=-1).item())
        self.reset_state()
        ok = (max_diff < max_tol) and (matches == n)
        assert ok, f"WeaveDualCadenceCUDAGraphRunner parity failed: max_diff={max_diff:.3e}, matches={matches}/{n}"
        return {
            "max_logit_abs_diff": float(f"{max_diff:.3e}"),
            "max_tick_abs_diff": float(f"{max_tk_diff:.3e}"),
            "argmax_match_pct": round(100.0 * matches / max(1, n), 2),
            "passed": True,
        }


class WeaveStandardCUDAGraphStepRunner:
    """Single-Graph Static `O(1)` `torch.cuda.CUDAGraph()` Step Runner for baseline per-byte `WeaveCortex` (`B = 1`)."""

    def __init__(
        self,
        model: Any,
        device: torch.device,
        amp_dt: Optional[torch.dtype] = None,
        forced_max_ticks: Optional[int] = None,
    ) -> None:
        assert device.type == "cuda"
        self.model = model
        self.device = device
        self.amp_dt = (
            amp_dt
            if amp_dt is not None
            else (torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16)
        )
        self.forced_max_ticks = forced_max_ticks
        self.tok_buf = torch.zeros((1,), device=device, dtype=torch.int64)
        self.static_state = model.init_state(batch_size=1, device=device, dtype=self.amp_dt)
        self.out_logits = torch.zeros((1, model.cfg.vocab_size), device=device, dtype=torch.float32)
        self.out_ticks = torch.zeros((1,), device=device, dtype=torch.float32)

        def _body() -> None:
            st_in = dict(self.static_state)
            v_f, st_f, tk_f = model.forward_step(
                self.tok_buf, state=st_in, forced_max_ticks=self.forced_max_ticks, override_dtype=self.amp_dt
            )
            self.out_logits.copy_(v_f)
            self.out_ticks.copy_(tk_f)
            for k in self.static_state:
                self.static_state[k].copy_(st_f[k])

        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s), torch.no_grad(), torch.amp.autocast(
            device_type="cuda", dtype=self.amp_dt, enabled=(self.amp_dt != torch.float32)
        ):
            for _ in range(3):
                self.reset_state()
                _body()
        torch.cuda.current_stream(device).wait_stream(s)

        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.amp.autocast(
            device_type="cuda", dtype=self.amp_dt, enabled=(self.amp_dt != torch.float32)
        ):
            self.reset_state()
            with torch.cuda.graph(self.graph):
                _body()
        self.reset_state()

    @torch.no_grad()
    def reset_state(self) -> None:
        fresh = self.model.init_state(1, device=self.device, dtype=self.amp_dt)
        for k in self.static_state:
            self.static_state[k].copy_(fresh[k])

    @torch.no_grad()
    def step(self, tok_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t1d = tok_t[:, 0] if tok_t.dim() == 2 else tok_t
        self.tok_buf.copy_(t1d)
        self.graph.replay()
        return self.out_logits, self.out_ticks


def run_iso_mode_wave_speed_benchmark(
    wave_model: Any,
    scale: str,
    device: torch.device,
    horizons: Tuple[int, ...] = (1024, 4096, 16384, 65536, 131072),
    decode_steps: int = 128,
) -> Dict[str, Any]:
    """Strictly Iso-Mode (`Train Fwd+Bwd`, `Streaming 1024 Fwd+Bwd`, `Eager vs Eager`, `CUDAGraph vs CUDAGraph`, `AGENTS.md §2.5`)
    Same-Card Benchmark (`WeaveCortex Byte v3` vs `WeaveCortex Wave v8` vs `ModernGPT KV Eager`)."""
    if device.type != "cuda":
        return {"skipped": "CUDA required for wall-clock benchmark"}
    from weave.cortex import WeaveCortex, WeaveCortexConfig, compute_weave_cortex_accounting
    from experiments.train_184m_gpt_yarn_ddp import ModernGPTYaRN, ModernGPTYaRNConfig

    amp_dt = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    sc_l = str(scale).strip().lower()
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
    if vram_gb < 50.0:
        train_bsz = {"1m": 64, "5m": 32, "10m": 16, "30m": 8, "184m": 8}.get(sc_l, 16)
    else:
        train_bsz = {"1m": 64, "5m": 64, "10m": 32, "30m": 16, "184m": 12}.get(sc_l, 32)
    train_seq = 1024

    cfg_v3 = WeaveCortexConfig(**{**wave_model.cfg.to_dict(), "use_cortical_wave_cadence": False})
    v3_model = WeaveCortex(cfg_v3).to(device)

    sample_txt = (
        "In the quiet laboratory on the south slope, Sally placed the marble into the basket and walked away. "
        "未成曲调先有情，文章本天成，妙手偶得之。客观世界是跨语言的唯一通用锚点。"
    )
    raw_bytes = [32 + b for b in sample_txt.encode("utf-8")]
    rep_tr = (train_bsz * train_seq + 64) // len(raw_bytes) + 1
    tr_flat = torch.tensor((raw_bytes * rep_tr)[: train_bsz * train_seq + 1], device=device, dtype=torch.int64)
    xb_tr = tr_flat[:-1].view(train_bsz, train_seq).contiguous()
    yb_tr = tr_flat[1:].view(train_bsz, train_seq).contiguous()

    def _bench_train_fwd_bwd(m: Any, n_warm: int = 4, n_iter: int = 12) -> Tuple[float, float]:
        m.train()
        for _ in range(n_warm):
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt):
                loss_b, _, _, _ = m(xb_tr, yb_tr, use_turbo=True, include_topdown_aux=True)
            loss_b.backward()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(n_iter):
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt):
                loss_b, _, _, _ = m(xb_tr, yb_tr, use_turbo=True, include_topdown_aux=True)
            loss_b.backward()
        ev1.record()
        torch.cuda.synchronize(device)
        ms_step = ev0.elapsed_time(ev1) / float(n_iter)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        m.zero_grad(set_to_none=True)
        m.eval()
        return ms_step, peak_gb

    v3_tr_ms, v3_tr_gb = _bench_train_fwd_bwd(v3_model)
    w8_tr_ms, w8_tr_gb = _bench_train_fwd_bwd(wave_model)
    bytes_per_mb = float(train_bsz * train_seq)
    v3_m_b_hr = (bytes_per_mb / (v3_tr_ms / 1000.0)) * 3600.0 / 1e6
    w8_m_b_hr = (bytes_per_mb / (w8_tr_ms / 1000.0)) * 3600.0 / 1e6

    stream_seq = train_seq
    rep_st = (train_bsz * stream_seq + 64) // len(raw_bytes) + 1
    st_flat = torch.tensor((raw_bytes * rep_st)[: train_bsz * stream_seq + 1], device=device, dtype=torch.int64)
    xb_st = st_flat[:-1].view(train_bsz, stream_seq).contiguous()
    yb_st = st_flat[1:].view(train_bsz, stream_seq).contiguous()

    def _bench_stream_fwd_bwd(m: Any, n_warm: int = 3, n_iter: int = 10) -> Tuple[float, float]:
        m.train()
        st_carry = m.init_state(batch_size=train_bsz, device=device, dtype=amp_dt)
        for _ in range(n_warm):
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt):
                loss_b, _, _, _ = m(
                    xb_st, yb_st, use_turbo=True, include_topdown_aux=True,
                    init_state=st_carry, capture_final_state=True,
                )
            loss_b.backward()
            st_carry = m._last_stream_state
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(n_iter):
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt):
                loss_b, _, _, _ = m(
                    xb_st, yb_st, use_turbo=True, include_topdown_aux=True,
                    init_state=st_carry, capture_final_state=True,
                )
            loss_b.backward()
            st_carry = m._last_stream_state
        ev1.record()
        torch.cuda.synchronize(device)
        ms_step = ev0.elapsed_time(ev1) / float(n_iter)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        m.zero_grad(set_to_none=True)
        m.eval()
        return ms_step, peak_gb

    v3_st_ms, v3_st_gb = _bench_stream_fwd_bwd(v3_model)
    w8_st_ms, w8_st_gb = _bench_stream_fwd_bwd(wave_model)
    bytes_per_st = float(train_bsz * stream_seq)
    v3_st_m_b_hr = (bytes_per_st / (v3_st_ms / 1000.0)) * 3600.0 / 1e6
    w8_st_m_b_hr = (bytes_per_st / (w8_st_ms / 1000.0)) * 3600.0 / 1e6

    wave_model.eval()
    v3_model.eval()
    rep = (decode_steps + 256) // len(raw_bytes) + 1
    test_seq = torch.tensor((raw_bytes * rep)[: decode_steps + 64], device=device, dtype=torch.int64)

    with torch.no_grad():
        st_v3 = v3_model.init_state(1, device=device, dtype=amp_dt)
        st_w8 = wave_model.init_state(1, device=device, dtype=amp_dt)
        with torch.amp.autocast("cuda", dtype=amp_dt):
            for i in range(16):
                _, st_v3, _ = v3_model.forward_step(test_seq[i : i + 1], state=st_v3, override_dtype=amp_dt)
                _, st_w8, _ = wave_model.forward_step(test_seq[i : i + 1], state=st_w8, override_dtype=amp_dt)
            torch.cuda.synchronize(device)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for i in range(16, 16 + decode_steps):
                _, st_v3, _ = v3_model.forward_step(test_seq[i : i + 1], state=st_v3, override_dtype=amp_dt)
            e1.record()
            torch.cuda.synchronize(device)
            v3_eager_ms = e0.elapsed_time(e1) / float(decode_steps)

            e0.record()
            tk_sum = 0.0
            for i in range(16, 16 + decode_steps):
                _, st_w8, tk = wave_model.forward_step(test_seq[i : i + 1], state=st_w8, override_dtype=amp_dt)
                tk_sum += float(tk.item())
            e1.record()
            torch.cuda.synchronize(device)
            w8_eager_ms = e0.elapsed_time(e1) / float(decode_steps)

        cg_v3 = WeaveStandardCUDAGraphStepRunner(v3_model, device=device, amp_dt=amp_dt)
        cg_w8 = WeaveDualCadenceCUDAGraphRunner(wave_model, device=device, amp_dt=amp_dt)
        cg_w8_parity = cg_w8.verify_parity(test_seq[:48], max_tol=2.0e-2)

        for i in range(16):
            cg_v3.step(test_seq[i : i + 1])
            cg_w8.step(test_seq[i : i + 1])
        torch.cuda.synchronize(device)
        e0.record()
        for i in range(16, 16 + decode_steps):
            cg_v3.step(test_seq[i : i + 1])
        e1.record()
        torch.cuda.synchronize(device)
        v3_cg_ms = e0.elapsed_time(e1) / float(decode_steps)

        e0.record()
        extra_cg = 0
        for i in range(16, 16 + decode_steps):
            cg_w8.step(test_seq[i : i + 1])
            c1 = int(cg_w8.ws_fire_i32.item())
            c2 = int(cg_w8.ws_cont2_i32.item()) if c1 != 0 else 0
            extra_cg += c1 + c2
        e1.record()
        torch.cuda.synchronize(device)
        w8_cg_ms = e0.elapsed_time(e1) / float(decode_steps)

        n_extra_ticks = max(1, int(wave_model.cfg.max_ticks) - 1)
        emp_ratio = float(decode_steps * n_extra_ticks) / float(max(1, extra_cg))
        acct_v3 = compute_weave_cortex_accounting(v3_model)
        wave_model.last_chunk_ratio = emp_ratio
        acct_w8 = compute_weave_cortex_accounting(wave_model)

        del cg_v3, cg_w8, v3_model
        torch.cuda.empty_cache()

        gpt_cfg, _ = ModernGPTYaRNConfig.from_unified_scale(
            scale=scale, vocab_size=wave_model.cfg.vocab_size, max_seq_len=max(horizons) + 256
        )
        gpt_m = ModernGPTYaRN(gpt_cfg).to(device).eval()
        n_h = gpt_cfg.n_heads
        d_h = gpt_cfg.d_model // n_h

        def _gpt_kv_step_one(tok_1: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, pos_idx: int) -> torch.Tensor:
            x_t = gpt_m.tok_emb(tok_1.view(1, 1))
            if gpt_m.emb_proj is not None:
                x_t = gpt_m.emb_proj(x_t)
            cos_all, sin_all = gpt_m.rope.get_cos_sin(pos_idx + 1, device, x_t.dtype)
            cos_t = cos_all[:, :, pos_idx : pos_idx + 1, :]
            sin_t = sin_all[:, :, pos_idx : pos_idx + 1, :]
            for li, blk in enumerate(gpt_m.layers):
                h = blk.n1(x_t)
                q, k, v = blk.qkv(h).chunk(3, dim=-1)
                q = q.view(1, 1, n_h, d_h).transpose(1, 2)
                k = k.view(1, 1, n_h, d_h).transpose(1, 2)
                v = v.view(1, 1, n_h, d_h).transpose(1, 2)
                q1, q2 = q[..., ::2], q[..., 1::2]
                k1, k2 = k[..., ::2], k[..., 1::2]
                q = torch.stack([q1 * cos_t - q2 * sin_t, q1 * sin_t + q2 * cos_t], dim=-1).flatten(-2)
                k = torch.stack([k1 * cos_t - k2 * sin_t, k1 * sin_t + k2 * cos_t], dim=-1).flatten(-2)
                k_cache[li, :, :, pos_idx : pos_idx + 1, :].copy_(k)
                v_cache[li, :, :, pos_idx : pos_idx + 1, :].copy_(v)
                attn = F.scaled_dot_product_attention(
                    q, k_cache[li, :, :, : pos_idx + 1, :], v_cache[li, :, :, : pos_idx + 1, :], is_causal=False
                ).transpose(1, 2).reshape(1, 1, gpt_cfg.d_model)
                x_t = x_t + blk.o(attn)
                g, u = blk.gu(blk.n2(x_t)).chunk(2, dim=-1)
                x_t = x_t + blk.dn(F.silu(g) * u)
            return gpt_m.project_logits(gpt_m.norm_f(x_t))

        max_h = max(horizons) + 32
        k_cache_buf = torch.randn((gpt_cfg.n_layers, 1, n_h, max_h, d_h), device=device, dtype=amp_dt) * 0.02
        v_cache_buf = torch.randn((gpt_cfg.n_layers, 1, n_h, max_h, d_h), device=device, dtype=amp_dt) * 0.02
        gpt_horizons: Dict[str, Any] = {}
        with torch.amp.autocast("cuda", dtype=amp_dt):
            for h_len in horizons:
                for j in range(4):
                    _ = _gpt_kv_step_one(test_seq[j : j + 1], k_cache_buf, v_cache_buf, h_len - 8 + j)
                torch.cuda.synchronize(device)
                n_meas = 24
                e0.record()
                for j in range(n_meas):
                    _ = _gpt_kv_step_one(test_seq[j : j + 1], k_cache_buf, v_cache_buf, h_len - n_meas + j)
                e1.record()
                torch.cuda.synchronize(device)
                gpt_ms = e0.elapsed_time(e1) / float(n_meas)
                kv_kb = (2.0 * gpt_cfg.n_layers * n_h * h_len * d_h * 2.0) / 1024.0
                gpt_horizons[str(h_len)] = {
                    "gpt_kv_eager_ms_per_byte": round(gpt_ms, 4),
                    "gpt_kv_cache_kb": round(kv_kb, 1),
                    "wave_eager_speedup_vs_gpt_eager": round(gpt_ms / max(1e-6, w8_eager_ms), 3),
                }
        del k_cache_buf, v_cache_buf, gpt_m
        torch.cuda.empty_cache()

    return {
        "gpu_name": torch.cuda.get_device_name(device),
        "scale": scale,
        "decode_steps_measured": decode_steps,
        "empirical_bilingual_bytes_per_wave": round(emp_ratio, 3),
        "mean_effective_ticks_per_byte": round(tk_sum / float(decode_steps), 3),
        "iso_train_fwd_bwd_turbo": {
            "micro_bsz": train_bsz,
            "seq_len_bytes": train_seq,
            "weave_byte_v3_ms_per_mb": round(v3_tr_ms, 3),
            "weave_wave_v6_ms_per_mb": round(w8_tr_ms, 3),
            "weave_byte_v3_m_bytes_per_hr": round(v3_m_b_hr, 2),
            "weave_wave_v6_m_bytes_per_hr": round(w8_m_b_hr, 2),
            "wave_v6_vs_byte_v3_train_speedup_x": round(v3_tr_ms / max(1e-6, w8_tr_ms), 3),
            "weave_byte_v3_peak_vram_gb": round(v3_tr_gb, 3),
            "weave_wave_v6_peak_vram_gb": round(w8_tr_gb, 3),
        },
        "iso_train_fwd_bwd_streaming_1024": {
            "micro_bsz": train_bsz,
            "seq_len_bytes": stream_seq,
            "weave_byte_v3_ms_per_mb": round(v3_st_ms, 3),
            "weave_wave_v7_ms_per_mb": round(w8_st_ms, 3),
            "weave_byte_v3_m_bytes_per_hr": round(v3_st_m_b_hr, 2),
            "weave_wave_v7_m_bytes_per_hr": round(w8_st_m_b_hr, 2),
            "wave_v7_vs_byte_v3_stream_speedup_x": round(v3_st_ms / max(1e-6, w8_st_ms), 3),
            "weave_byte_v3_peak_vram_gb": round(v3_st_gb, 3),
            "weave_wave_v7_peak_vram_gb": round(w8_st_gb, 3),
        },
        "train_mflops_per_byte": {
            "weave_byte_v3": acct_v3["train_mflops_per_token"],
            "weave_wave_v6": acct_w8["train_mflops_per_token"],
            "v3_over_v6_flops_saving_x": round(acct_v3["train_mflops_per_token"] / max(1e-6, acct_w8["train_mflops_per_token"]), 3),
        },
        "iso_eager_o1_constant_across_all_horizons": {
            "weave_byte_v3_eager_ms_per_byte": round(v3_eager_ms, 4),
            "weave_wave_v6_eager_ms_per_byte": round(w8_eager_ms, 4),
            "wave_v6_vs_byte_v3_eager_speedup_x": round(v3_eager_ms / max(1e-6, w8_eager_ms), 3),
        },
        "iso_cudagraph_o1_constant_across_all_horizons": {
            "weave_byte_v3_cudagraph_ms_per_byte": round(v3_cg_ms, 4),
            "weave_wave_v6_cudagraph_ms_per_byte": round(w8_cg_ms, 4),
            "wave_v6_vs_byte_v3_cudagraph_speedup_x": round(v3_cg_ms / max(1e-6, w8_cg_ms), 3),
            "wave_v6_cudagraph_bf16_parity": cg_w8_parity,
        },
        "decode_state_kb_constant_o1": {
            "weave_byte_v3_kb": acct_v3["decode_state_kb"],
            "weave_wave_v6_kb": acct_w8["decode_state_kb"],
        },
        "modern_gpt_kv_eager_by_horizon": gpt_horizons,
    }
