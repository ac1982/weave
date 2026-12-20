r"""R166-D Fused Sparse Decode & CUDA Graph Engine (`weave/kernels/decode_engine.py`).

Phase E-par (`R166-D` Wave 4) single-token and batched incremental decode engine for `WeaveCortex` (`Cortex v3`):
  1. **Zero-Sync, Static-Shape Execution**: Eliminates all per-tick `.item()` and `torch.nonzero()` host-device syncs
     and dynamic `M_cap` packing, making the entire `forward_step` 100% `torch.cuda.CUDAGraph`-capturable.
  2. **Pre-Cached Inference Weight Views**: Materializes `amp_dt` cortical weights, normalized `ax_T`, scaled territory
     weights `w_grown_scaled`, hub slot keys, and lateral masks ONCE at engine build (refreshable via `refresh_weights()`),
     eliminating ~700 MB+ of redundant per-step FP32->BF16 weight casting and `cort_axon_coord` normalization.
  3. **Fused Sparse Triton Decode Kernels** (static grid + 1-byte `active_mask` early-exit):
     - `_decode_fuse_pre_and_norm_kernel`: fuses `h_in_tick + h_axon + l0_re` + `SafeRMSNorm` in 1 pass (zero permutes/clones).
     - `_decode_sparse_dend_prologue_kernel`: early-exits inactive `(p, b_tile)` blocks; fuses edge router + 3-nbr message +
       symmetric dendritic coincidence (`dend_u`, `dend_v`, `dend_gamma`).
     - `_decode_sparse_gru_gemm_kernel` + `_decode_sparse_gru_act_norm_kernel`: early-exits inactive blocks; reads
       `[hn_self, msg_agg]` directly without `torch.cat`, fuses GRU gate update (in-place into `h_pre`) + `SafeRMSNorm`.
     - `_decode_sparse_mlp_swiglu_kernel` + `_decode_sparse_mlp_down_residual_kernel`: early-exits inactive blocks;
       supports both `R155` hetero microcolumns (`slim_fast_fat_slow`: 25% fast / 75% slow) and uniform/shared FFN;
       fuses SwiGLU activation and in-place residual update `h_pre = h_mid + gate * mlp_down(swiglu)`.
     - `_decode_territory_readout_kernel`: replaces the 24-iteration Python gather loop with 1 coalesced Triton kernel
       reading `h_fin_n` directly in `[P, B, d]` layout (zero permute).
  4. **Exact Mathematical Parity**: Bit-compatible with `WeaveCortex._forward_step_impl` across `Arm E` threshold ignition,
     `R155` hetero FFN, `R152` HubGate, `R157` dynamic white matter, `R163-C/D` sharp chain heads & head-selective recall,
     `EOS` document reset, `ti_flux_reflex_gain`, `PreTick0` & inter-tick `CortMem`, and `forced_max_ticks` (`T=4, 8, ...`).
  5. **SM120 (Blackwell RTX PRO 6000) Shared-Memory Safe**: All Triton tiles use `<= 20 KiB` shared memory (`<< 99 KiB` limit)
     and power-of-2 block dimensions with explicit masks for non-power-of-2 `d_ff` (e.g. `96, 176, 224, 384, 736`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from weave.kernels.common import HAS_TRITON, tl, triton
from weave.v4_memory_ops import deltaproduct_nh2_step
from weave.weave_fast_learner import hub_sparse_threshold_weights
from weave.weave_nextgen_operators import apply_so2_phase_rotor
from weave.weave_triton_sparse import safe_rms_norm_3d


def _next_pow2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


# ==============================================================================
# 1. FUSED SPARSE TRITON DECODE KERNELS (ZERO SYNC, STATIC GRID, EARLY-EXIT)
# ==============================================================================
if HAS_TRITON:
    @triton.jit
    def _decode_fuse_pre_and_norm_kernel(
        h_sub_ptr,
        raw_axon_ptr,
        axon_gain_ptr,
        l0_re_ptr,
        h_tick0_ptr,
        vres_scale_ptr,
        norm_w_ptr,
        h_pre_out_ptr,
        h_norm_out_ptr,
        P_cols,
        B_size,
        W_l0: tl.constexpr,
        D_COL: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_VRES: tl.constexpr,
    ):
        """Fuses `h_pre = (h_sub + vres_scale * h_tick0) + axon_gain * raw_axon + l0_re`
        AND `h_all_n = SafeRMSNorm(h_pre, norm_w)` in ONE pass!
        Layouts:
          - `h_sub`, `h_tick0`, `h_pre_out`, `h_norm_out`: `[P, B, d]`
          - `raw_axon`: `[B, P, d]` (zero permute!)
          - `l0_re`: `[B, W, d]` (zero permute!)
          - `vres_scale`: `[P]` (when `HAS_VRES`)
          - `norm_w`: `[P, d]`
        Grid: `(P, B)`.
        """
        p = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < D_COL

        pb_off = (p * B_size + b) * D_COL + offs_d
        bp_off = (b * P_cols + p) * D_COL + offs_d

        h_val = tl.load(h_sub_ptr + pb_off, mask=mask_d, other=0.0)
        if HAS_VRES:
            vs = tl.load(vres_scale_ptr + p).to(h_val.dtype)
            hv0 = tl.load(h_tick0_ptr + pb_off, mask=mask_d, other=0.0)
            h_val = (h_val.to(tl.float32) + (vs * hv0).to(tl.float32)).to(h_val.dtype)

        ag = tl.load(axon_gain_ptr).to(h_val.dtype)
        ax = tl.load(raw_axon_ptr + bp_off, mask=mask_d, other=0.0)
        h_pre = (h_val.to(tl.float32) + (ag * ax).to(tl.float32)).to(h_pre_out_ptr.dtype.element_ty)

        if p < W_l0:
            l0_off = (b * W_l0 + p) * D_COL + offs_d
            l0_v = tl.load(l0_re_ptr + l0_off, mask=mask_d, other=0.0)
            h_pre = (h_pre.to(tl.float32) + l0_v.to(tl.float32)).to(h_pre_out_ptr.dtype.element_ty)

        tl.store(h_pre_out_ptr + pb_off, h_pre, mask=mask_d)

        hf = h_pre.to(tl.float32)
        mean_sq = tl.sum(hf * hf, axis=0) / D_COL
        rstd = tl.rsqrt(0.05 + mean_sq)
        nw = tl.load(norm_w_ptr + p * D_COL + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        h_n = (hf * rstd * nw).to(h_norm_out_ptr.dtype.element_ty)
        tl.store(h_norm_out_ptr + pb_off, h_n, mask=mask_d)

    @triton.jit
    def _decode_sparse_dend_prologue_b1_kernel(
        hn_ptr,
        in_nbrs_ptr,
        edge_w_ptr,
        edge_b_ptr,
        dend_u_ptr,
        dend_v_ptr,
        dend_gam_ptr,
        active_mask_ptr,
        msg_out_ptr,
        B_size,
        D_DIST: tl.constexpr,
        P_d: tl.constexpr,
        D_COL: tl.constexpr,
        BLOCK_D: tl.constexpr,
        R_DEND: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_DEND: tl.constexpr,
    ):
        """`B=1` (or per-(p, b)) zero-smem register-GEMV sparse prologue:
        Early-exits immediately if `active_mask[b, p // P_d] == 0`!
        Fuses: edge_router (3-way softmax) + 3-neighbor gather & mix + symmetric dendritic coincidence.
        Grid: `(P, B)`.
        """
        p = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        dist_id = p // P_d
        act = tl.load(active_mask_ptr + b * D_DIST + dist_id)
        if act == 0:
            return

        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < D_COL
        pb_off = (p * B_size + b) * D_COL + offs_d

        hns = tl.load(hn_ptr + pb_off, mask=mask_d, other=0.0).to(tl.float32)

        # Edge router: rl[e] = sum_k hns[k] * edge_w[p, k, e] + edge_b[p, e]
        ew_base = p * D_COL * 3 + offs_d * 3
        ew0 = tl.load(edge_w_ptr + ew_base + 0, mask=mask_d, other=0.0).to(tl.float32)
        ew1 = tl.load(edge_w_ptr + ew_base + 1, mask=mask_d, other=0.0).to(tl.float32)
        ew2 = tl.load(edge_w_ptr + ew_base + 2, mask=mask_d, other=0.0).to(tl.float32)
        rl0 = tl.sum(hns * ew0, axis=0) + tl.load(edge_b_ptr + p * 3 + 0).to(tl.float32)
        rl1 = tl.sum(hns * ew1, axis=0) + tl.load(edge_b_ptr + p * 3 + 1).to(tl.float32)
        rl2 = tl.sum(hns * ew2, axis=0) + tl.load(edge_b_ptr + p * 3 + 2).to(tl.float32)

        m_rl = tl.maximum(tl.maximum(rl0, rl1), rl2)
        e0 = tl.exp(rl0 - m_rl)
        e1 = tl.exp(rl1 - m_rl)
        e2 = tl.exp(rl2 - m_rl)
        inv_s = 1.0 / (e0 + e1 + e2)
        rp0 = (e0 * inv_s).to(hn_ptr.dtype.element_ty).to(tl.float32)
        rp1 = (e1 * inv_s).to(hn_ptr.dtype.element_ty).to(tl.float32)
        rp2 = (e2 * inv_s).to(hn_ptr.dtype.element_ty).to(tl.float32)

        n0_id = tl.load(in_nbrs_ptr + p * 3 + 0).to(tl.int64)
        n1_id = tl.load(in_nbrs_ptr + p * 3 + 1).to(tl.int64)
        n2_id = tl.load(in_nbrs_ptr + p * 3 + 2).to(tl.int64)
        v0 = tl.load(hn_ptr + (n0_id * B_size + b) * D_COL + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        v1 = tl.load(hn_ptr + (n1_id * B_size + b) * D_COL + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        v2 = tl.load(hn_ptr + (n2_id * B_size + b) * D_COL + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        msg = rp0 * v0 + rp1 * v1 + rp2 * v2

        if HAS_DEND:
            offs_r = tl.arange(0, BLOCK_R).to(tl.int64)
            mask_r = offs_r < R_DEND
            ap_lat = tl.zeros([BLOCK_R], dtype=tl.float32)
            for k0 in tl.static_range(0, D_COL, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
                mk = offs_k < D_COL
                du_tile = tl.load(
                    dend_u_ptr + (p * D_COL + offs_k[:, None]) * R_DEND + offs_r[None, :],
                    mask=mk[:, None] & mask_r[None, :],
                    other=0.0,
                ).to(tl.float32)
                hns_k = tl.load(hn_ptr + (p * B_size + b) * D_COL + offs_k, mask=mk, other=0.0).to(tl.float32)
                v0_k = tl.load(hn_ptr + (n0_id * B_size + b) * D_COL + offs_k, mask=mk, other=0.0).to(tl.float32)
                v1_k = tl.load(hn_ptr + (n1_id * B_size + b) * D_COL + offs_k, mask=mk, other=0.0).to(tl.float32)
                v2_k = tl.load(hn_ptr + (n2_id * B_size + b) * D_COL + offs_k, mask=mk, other=0.0).to(tl.float32)
                m_ap_k = ((rp0 * v0_k + rp1 * v1_k + rp2 * v2_k) + 0.5 * hns_k).to(hn_ptr.dtype.element_ty).to(tl.float32)
                ap_lat += tl.sum(m_ap_k[:, None] * du_tile, axis=0)

            ap_lat = ap_lat.to(hn_ptr.dtype.element_ty).to(tl.float32)

            # g_ap_pre[d] = sum_r ap_lat[r] * dend_v[p, r, d]
            dv_tile = tl.load(
                dend_v_ptr + (p * R_DEND + offs_r[:, None]) * D_COL + offs_d[None, :],
                mask=mask_r[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            gp = tl.sum(ap_lat[:, None] * dv_tile, axis=0)
            t_gp = 2.0 * gp
            ep = tl.exp(tl.minimum(tl.maximum(t_gp, -30.0), 30.0))
            g_ap = (ep - 1.0) / (ep + 1.0)
            gam = tl.load(dend_gam_ptr + p * D_COL + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            msg = msg + gam * (msg * g_ap)

        tl.store(msg_out_ptr + pb_off, msg.to(msg_out_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _decode_sparse_dend_prologue_batched_kernel(
        hn_ptr,
        in_nbrs_ptr,
        edge_w_ptr,
        edge_b_ptr,
        dend_u_ptr,
        dend_v_ptr,
        dend_gam_ptr,
        active_mask_ptr,
        msg_out_ptr,
        B_size,
        D_DIST: tl.constexpr,
        P_d: tl.constexpr,
        D_COL: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_D: tl.constexpr,
        R_DEND: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_DEND: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        """Batched (`B >= 2`) Tensor-Core sparse prologue:
        Early-exits the entire `(p, pid_b)` tile if NO batch item in `offs_b` activates district `p // P_d`!
        Grid: `(P, cdiv(B, BLOCK_B))` with `BLOCK_B = 16`.
        """
        p = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
        mask_b = offs_b < B_size
        dist_id = p // P_d

        act_b = tl.load(active_mask_ptr + offs_b * D_DIST + dist_id, mask=mask_b, other=0)
        if tl.sum(act_b.to(tl.int32), axis=0) == 0:
            return
        act = mask_b & (act_b != 0)

        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < D_COL
        pb_off = (p * B_size + offs_b[:, None]) * D_COL + offs_d[None, :]
        m_bd = act[:, None] & mask_d[None, :]

        hns = tl.load(hn_ptr + pb_off, mask=m_bd, other=0.0).to(tl.float32)

        ew_base = p * D_COL * 3 + offs_d * 3
        ew0 = tl.load(edge_w_ptr + ew_base + 0, mask=mask_d, other=0.0).to(tl.float32)
        ew1 = tl.load(edge_w_ptr + ew_base + 1, mask=mask_d, other=0.0).to(tl.float32)
        ew2 = tl.load(edge_w_ptr + ew_base + 2, mask=mask_d, other=0.0).to(tl.float32)
        rl0 = tl.sum(hns * ew0[None, :], axis=1) + tl.load(edge_b_ptr + p * 3 + 0).to(tl.float32)
        rl1 = tl.sum(hns * ew1[None, :], axis=1) + tl.load(edge_b_ptr + p * 3 + 1).to(tl.float32)
        rl2 = tl.sum(hns * ew2[None, :], axis=1) + tl.load(edge_b_ptr + p * 3 + 2).to(tl.float32)

        m_rl = tl.maximum(tl.maximum(rl0, rl1), rl2)
        e0 = tl.exp(rl0 - m_rl)
        e1 = tl.exp(rl1 - m_rl)
        e2 = tl.exp(rl2 - m_rl)
        inv_s = 1.0 / (e0 + e1 + e2)
        rp0 = (e0 * inv_s).to(hn_ptr.dtype.element_ty).to(tl.float32)[:, None]
        rp1 = (e1 * inv_s).to(hn_ptr.dtype.element_ty).to(tl.float32)[:, None]
        rp2 = (e2 * inv_s).to(hn_ptr.dtype.element_ty).to(tl.float32)[:, None]

        n0_id = tl.load(in_nbrs_ptr + p * 3 + 0).to(tl.int64)
        n1_id = tl.load(in_nbrs_ptr + p * 3 + 1).to(tl.int64)
        n2_id = tl.load(in_nbrs_ptr + p * 3 + 2).to(tl.int64)
        v0 = tl.load(hn_ptr + (n0_id * B_size + offs_b[:, None]) * D_COL + offs_d[None, :], mask=m_bd, other=0.0).to(tl.float32)
        v1 = tl.load(hn_ptr + (n1_id * B_size + offs_b[:, None]) * D_COL + offs_d[None, :], mask=m_bd, other=0.0).to(tl.float32)
        v2 = tl.load(hn_ptr + (n2_id * B_size + offs_b[:, None]) * D_COL + offs_d[None, :], mask=m_bd, other=0.0).to(tl.float32)

        msg = rp0 * v0 + rp1 * v1 + rp2 * v2

        if HAS_DEND:
            offs_r = tl.arange(0, BLOCK_R).to(tl.int64)
            mask_r = offs_r < R_DEND
            ap_lat = tl.zeros([BLOCK_B, BLOCK_R], dtype=tl.float32)
            dt_el = hn_ptr.dtype.element_ty
            for k0 in tl.static_range(0, D_COL, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
                mk = offs_k < D_COL
                m_bk = act[:, None] & mk[None, :]
                hns_k = tl.load(hn_ptr + (p * B_size + offs_b[:, None]) * D_COL + offs_k[None, :], mask=m_bk, other=0.0).to(tl.float32)
                v0_k = tl.load(hn_ptr + (n0_id * B_size + offs_b[:, None]) * D_COL + offs_k[None, :], mask=m_bk, other=0.0).to(tl.float32)
                v1_k = tl.load(hn_ptr + (n1_id * B_size + offs_b[:, None]) * D_COL + offs_k[None, :], mask=m_bk, other=0.0).to(tl.float32)
                v2_k = tl.load(hn_ptr + (n2_id * B_size + offs_b[:, None]) * D_COL + offs_k[None, :], mask=m_bk, other=0.0).to(tl.float32)
                m_ap_k = ((rp0 * v0_k + rp1 * v1_k + rp2 * v2_k) + 0.5 * hns_k).to(dt_el)
                du_tile = tl.load(
                    dend_u_ptr + (p * D_COL + offs_k[:, None]) * R_DEND + offs_r[None, :],
                    mask=mk[:, None] & mask_r[None, :],
                    other=0.0,
                )
                ap_lat += tl.dot(m_ap_k, du_tile, input_precision="ieee") if USE_IEEE else tl.dot(m_ap_k, du_tile)

            ap_lat_dt = ap_lat.to(dt_el)
            dv_tile = tl.load(
                dend_v_ptr + (p * R_DEND + offs_r[:, None]) * D_COL + offs_d[None, :],
                mask=mask_r[:, None] & mask_d[None, :],
                other=0.0,
            )
            gp = tl.dot(ap_lat_dt, dv_tile, input_precision="ieee") if USE_IEEE else tl.dot(ap_lat_dt, dv_tile)
            t_gp = 2.0 * gp
            ep = tl.exp(tl.minimum(tl.maximum(t_gp, -30.0), 30.0))
            g_ap = (ep - 1.0) / (ep + 1.0)
            gam = tl.load(dend_gam_ptr + p * D_COL + offs_d, mask=mask_d, other=0.0).to(tl.float32)[None, :]
            msg = msg + gam * (msg * g_ap)

        tl.store(msg_out_ptr + pb_off, msg.to(msg_out_ptr.dtype.element_ty), mask=m_bd)

    @triton.jit
    def _decode_sparse_gru_gemm_kernel(
        hn_ptr,
        msg_ptr,
        gru_w_ptr,
        gru_b_ptr,
        active_mask_ptr,
        zc_out_ptr,
        B_size,
        D_DIST: tl.constexpr,
        P_d: tl.constexpr,
        D_COL: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_B1: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        """Sparse GRU projection `zc = [hn_self, msg_agg] @ gru_w + gru_b` with ZERO `torch.cat`!
        Early-exits inactive `(p, pid_b)` tiles before touching `gru_w`!
        Grid: `(P, cdiv(B, BLOCK_B), cdiv(2 * D_COL, BLOCK_N))`.
        """
        p = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        pid_n = tl.program_id(2).to(tl.int64)
        dist_id = p // P_d

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        TWO_D: tl.constexpr = 2 * D_COL
        mask_n = offs_n < TWO_D

        if IS_B1:
            b = pid_b
            act = tl.load(active_mask_ptr + b * D_DIST + dist_id)
            if act == 0:
                return
            acc = tl.load(gru_b_ptr + p * TWO_D + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            for k0 in tl.static_range(0, D_COL, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
                mk = offs_k < D_COL
                x_h = tl.load(hn_ptr + (p * B_size + b) * D_COL + offs_k, mask=mk, other=0.0).to(tl.float32)
                w_h = tl.load(
                    gru_w_ptr + (p * TWO_D + offs_k[:, None]) * TWO_D + offs_n[None, :],
                    mask=mk[:, None] & mask_n[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.sum(x_h[:, None] * w_h, axis=0)
            for k0 in tl.static_range(0, D_COL, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
                mk = offs_k < D_COL
                x_m = tl.load(msg_ptr + (p * B_size + b) * D_COL + offs_k, mask=mk, other=0.0).to(tl.float32)
                w_m = tl.load(
                    gru_w_ptr + (p * TWO_D + (D_COL + offs_k[:, None])) * TWO_D + offs_n[None, :],
                    mask=mk[:, None] & mask_n[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.sum(x_m[:, None] * w_m, axis=0)
            tl.store(zc_out_ptr + (p * B_size + b) * TWO_D + offs_n, acc.to(zc_out_ptr.dtype.element_ty), mask=mask_n)
        else:
            offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
            mask_b = offs_b < B_size
            act_b = tl.load(active_mask_ptr + offs_b * D_DIST + dist_id, mask=mask_b, other=0)
            if tl.sum(act_b.to(tl.int32), axis=0) == 0:
                return
            act = mask_b & (act_b != 0)
            bias = tl.load(gru_b_ptr + p * TWO_D + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = tl.zeros([BLOCK_B, BLOCK_N], dtype=tl.float32) + bias[None, :]
            for k0 in tl.static_range(0, D_COL, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
                mk = offs_k < D_COL
                x_h = tl.load(
                    hn_ptr + (p * B_size + offs_b[:, None]) * D_COL + offs_k[None, :],
                    mask=act[:, None] & mk[None, :],
                    other=0.0,
                )
                w_h = tl.load(
                    gru_w_ptr + (p * TWO_D + offs_k[:, None]) * TWO_D + offs_n[None, :],
                    mask=mk[:, None] & mask_n[None, :],
                    other=0.0,
                )
                acc += tl.dot(x_h, w_h, input_precision="ieee") if USE_IEEE else tl.dot(x_h, w_h)
            for k0 in tl.static_range(0, D_COL, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
                mk = offs_k < D_COL
                x_m = tl.load(
                    msg_ptr + (p * B_size + offs_b[:, None]) * D_COL + offs_k[None, :],
                    mask=act[:, None] & mk[None, :],
                    other=0.0,
                )
                w_m = tl.load(
                    gru_w_ptr + (p * TWO_D + (D_COL + offs_k[:, None])) * TWO_D + offs_n[None, :],
                    mask=mk[:, None] & mask_n[None, :],
                    other=0.0,
                )
                acc += tl.dot(x_m, w_m, input_precision="ieee") if USE_IEEE else tl.dot(x_m, w_m)
            tl.store(
                zc_out_ptr + (p * B_size + offs_b[:, None]) * TWO_D + offs_n[None, :],
                acc.to(zc_out_ptr.dtype.element_ty),
                mask=act[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _decode_sparse_gru_act_norm_kernel(
        h_pre_io_ptr,
        zc_ptr,
        active_mask_ptr,
        active_gates_ptr,
        mlp_norm_w_ptr,
        hm_n_out_ptr,
        B_size,
        D_DIST: tl.constexpr,
        P_d: tl.constexpr,
        D_COL: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fuses GRU gate update (in-place into `h_pre_io_ptr`) + `SafeRMSNorm(h_mid, mlp_norm_w)`.
        Early-exits inactive `(p, b)` leaving `h_pre_io_ptr` untouched!
        Grid: `(P, B)`.
        """
        p = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        dist_id = p // P_d
        act = tl.load(active_mask_ptr + b * D_DIST + dist_id)
        if act == 0:
            return

        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < D_COL
        pb_off = (p * B_size + b) * D_COL + offs_d
        zc_base = (p * B_size + b) * (2 * D_COL) + offs_d

        hs = tl.load(h_pre_io_ptr + pb_off, mask=mask_d, other=0.0).to(tl.float32)
        gp = tl.load(active_gates_ptr + b * D_DIST + dist_id).to(tl.float32)
        z_raw = tl.load(zc_ptr + zc_base, mask=mask_d, other=0.0).to(tl.float32)
        c_raw = tl.load(zc_ptr + zc_base + D_COL, mask=mask_d, other=0.0).to(tl.float32)

        z_sig = tl.sigmoid(z_raw)
        tc = 2.0 * c_raw
        e2c = tl.exp(tl.minimum(tl.maximum(tc, -30.0), 30.0))
        c_tanh = (e2c - 1.0) / (e2c + 1.0)

        hm = hs + gp * (z_sig * (c_tanh - hs))
        hm_dt = hm.to(h_pre_io_ptr.dtype.element_ty)
        tl.store(h_pre_io_ptr + pb_off, hm_dt, mask=mask_d)

        hm_f = hm_dt.to(tl.float32)
        mean_sq = tl.sum(hm_f * hm_f, axis=0) / D_COL
        rstd = tl.rsqrt(0.05 + mean_sq)
        nw = tl.load(mlp_norm_w_ptr + p * D_COL + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        hm_n = (hm_f * rstd * nw).to(hm_n_out_ptr.dtype.element_ty)
        tl.store(hm_n_out_ptr + pb_off, hm_n, mask=mask_d)

    @triton.jit
    def _decode_sparse_mlp_swiglu_kernel(
        hm_n_ptr,
        mlp_gu_ptr,
        active_mask_ptr,
        swiglu_out_ptr,
        B_size,
        p_offset,
        D_DIST: tl.constexpr,
        P_d: tl.constexpr,
        D_COL: tl.constexpr,
        D_FF: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_F: tl.constexpr,
        IS_B1: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        """Sparse fused `SwiGLU(hm_n @ mlp_gu)` with early-exit on inactive districts!
        Works identically for `R155` hetero zones (`p_offset=0, D_FF=d_ff_fast` and `p_offset=p_fast, D_FF=d_ff_slow`)
        and uniform FFN (`p_offset=0, D_FF=d_ff`).
        Grid: `(P_zone, cdiv(B, BLOCK_B), cdiv(D_FF, BLOCK_F))`.
        """
        p_loc = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        pid_f = tl.program_id(2).to(tl.int64)
        p_glob = p_offset + p_loc
        dist_id = p_glob // P_d

        offs_f = pid_f * BLOCK_F + tl.arange(0, BLOCK_F).to(tl.int64)
        mask_f = offs_f < D_FF
        TWO_F: tl.constexpr = 2 * D_FF

        if IS_B1:
            b = pid_b
            act = tl.load(active_mask_ptr + b * D_DIST + dist_id)
            if act == 0:
                return
            acc_g = tl.zeros([BLOCK_F], dtype=tl.float32)
            acc_u = tl.zeros([BLOCK_F], dtype=tl.float32)
            for k0 in tl.static_range(0, D_COL, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
                mk = offs_k < D_COL
                x = tl.load(hm_n_ptr + (p_glob * B_size + b) * D_COL + offs_k, mask=mk, other=0.0).to(tl.float32)
                wg = tl.load(
                    mlp_gu_ptr + (p_loc * D_COL + offs_k[:, None]) * TWO_F + offs_f[None, :],
                    mask=mk[:, None] & mask_f[None, :],
                    other=0.0,
                ).to(tl.float32)
                wu = tl.load(
                    mlp_gu_ptr + (p_loc * D_COL + offs_k[:, None]) * TWO_F + (D_FF + offs_f[None, :]),
                    mask=mk[:, None] & mask_f[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc_g += tl.sum(x[:, None] * wg, axis=0)
                acc_u += tl.sum(x[:, None] * wu, axis=0)
            y = (acc_g * tl.sigmoid(acc_g)) * acc_u
            tl.store(swiglu_out_ptr + (p_loc * B_size + b) * D_FF + offs_f, y.to(swiglu_out_ptr.dtype.element_ty), mask=mask_f)
        else:
            offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
            mask_b = offs_b < B_size
            act_b = tl.load(active_mask_ptr + offs_b * D_DIST + dist_id, mask=mask_b, other=0)
            if tl.sum(act_b.to(tl.int32), axis=0) == 0:
                return
            act = mask_b & (act_b != 0)
            acc_g = tl.zeros([BLOCK_B, BLOCK_F], dtype=tl.float32)
            acc_u = tl.zeros([BLOCK_B, BLOCK_F], dtype=tl.float32)
            for k0 in tl.static_range(0, D_COL, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
                mk = offs_k < D_COL
                x = tl.load(
                    hm_n_ptr + (p_glob * B_size + offs_b[:, None]) * D_COL + offs_k[None, :],
                    mask=act[:, None] & mk[None, :],
                    other=0.0,
                )
                wg = tl.load(
                    mlp_gu_ptr + (p_loc * D_COL + offs_k[:, None]) * TWO_F + offs_f[None, :],
                    mask=mk[:, None] & mask_f[None, :],
                    other=0.0,
                )
                wu = tl.load(
                    mlp_gu_ptr + (p_loc * D_COL + offs_k[:, None]) * TWO_F + (D_FF + offs_f[None, :]),
                    mask=mk[:, None] & mask_f[None, :],
                    other=0.0,
                )
                acc_g += tl.dot(x, wg, input_precision="ieee") if USE_IEEE else tl.dot(x, wg)
                acc_u += tl.dot(x, wu, input_precision="ieee") if USE_IEEE else tl.dot(x, wu)
            y = (acc_g * tl.sigmoid(acc_g)) * acc_u
            tl.store(
                swiglu_out_ptr + (p_loc * B_size + offs_b[:, None]) * D_FF + offs_f[None, :],
                y.to(swiglu_out_ptr.dtype.element_ty),
                mask=act[:, None] & mask_f[None, :],
            )

    @triton.jit
    def _decode_sparse_mlp_down_residual_kernel(
        swiglu_ptr,
        mlp_down_ptr,
        active_mask_ptr,
        active_gates_ptr,
        h_io_ptr,
        B_size,
        p_offset,
        D_DIST: tl.constexpr,
        P_d: tl.constexpr,
        D_FF: tl.constexpr,
        D_COL: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_B1: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        """Sparse fused `h_out = h_mid + gate * (swiglu @ mlp_down)` in-place into `h_io_ptr`!
        Early-exits inactive `(p, pid_b)` tiles before touching `mlp_down`!
        Grid: `(P_zone, cdiv(B, BLOCK_B), cdiv(D_COL, BLOCK_N))`.
        """
        p_loc = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        pid_n = tl.program_id(2).to(tl.int64)
        p_glob = p_offset + p_loc
        dist_id = p_glob // P_d

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask_n = offs_n < D_COL

        if IS_B1:
            b = pid_b
            act = tl.load(active_mask_ptr + b * D_DIST + dist_id)
            if act == 0:
                return
            acc = tl.zeros([BLOCK_N], dtype=tl.float32)
            for k0 in tl.static_range(0, D_FF, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
                mk = offs_k < D_FF
                x = tl.load(swiglu_ptr + (p_loc * B_size + b) * D_FF + offs_k, mask=mk, other=0.0).to(tl.float32)
                wd = tl.load(
                    mlp_down_ptr + (p_loc * D_FF + offs_k[:, None]) * D_COL + offs_n[None, :],
                    mask=mk[:, None] & mask_n[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.sum(x[:, None] * wd, axis=0)
            gp = tl.load(active_gates_ptr + b * D_DIST + dist_id).to(tl.float32)
            h_off = (p_glob * B_size + b) * D_COL + offs_n
            hm = tl.load(h_io_ptr + h_off, mask=mask_n, other=0.0).to(tl.float32)
            h_out = hm + gp * acc
            tl.store(h_io_ptr + h_off, h_out.to(h_io_ptr.dtype.element_ty), mask=mask_n)
        else:
            offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
            mask_b = offs_b < B_size
            act_b = tl.load(active_mask_ptr + offs_b * D_DIST + dist_id, mask=mask_b, other=0)
            if tl.sum(act_b.to(tl.int32), axis=0) == 0:
                return
            act = mask_b & (act_b != 0)
            acc = tl.zeros([BLOCK_B, BLOCK_N], dtype=tl.float32)
            for k0 in tl.static_range(0, D_FF, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
                mk = offs_k < D_FF
                x = tl.load(
                    swiglu_ptr + (p_loc * B_size + offs_b[:, None]) * D_FF + offs_k[None, :],
                    mask=act[:, None] & mk[None, :],
                    other=0.0,
                )
                wd = tl.load(
                    mlp_down_ptr + (p_loc * D_FF + offs_k[:, None]) * D_COL + offs_n[None, :],
                    mask=mk[:, None] & mask_n[None, :],
                    other=0.0,
                )
                acc += tl.dot(x, wd, input_precision="ieee") if USE_IEEE else tl.dot(x, wd)
            gp = tl.load(active_gates_ptr + offs_b * D_DIST + dist_id, mask=act, other=0.0).to(tl.float32)[:, None]
            h_off = (p_glob * B_size + offs_b[:, None]) * D_COL + offs_n[None, :]
            hm = tl.load(h_io_ptr + h_off, mask=act[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
            h_out = hm + gp * acc
            tl.store(h_io_ptr + h_off, h_out.to(h_io_ptr.dtype.element_ty), mask=act[:, None] & mask_n[None, :])

    @triton.jit
    def _decode_territory_readout_kernel(
        h_fin_n_ptr,
        ter_ids_ptr,
        w_scaled_ptr,
        rbias_ptr,
        v_tick_out_ptr,
        v_grown_out_ptr,
        B_size,
        V_size,
        D_COL: tl.constexpr,
        K_GROWN: tl.constexpr,
        BLOCK_V: tl.constexpr,
        WRITE_GROWN: tl.constexpr,
    ):
        """Fused sparse territory readout directly from `[P, B, d]` `h_fin_n` (ZERO permute, ZERO 24-iter loop!).
        Grid: `(cdiv(V, BLOCK_V), B)`.
        """
        pid_v = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        mask_v = offs_v < V_size

        acc = tl.zeros([BLOCK_V], dtype=tl.float32)
        for ki in tl.static_range(0, K_GROWN):
            t_off = offs_v * K_GROWN + ki
            tid = tl.load(ter_ids_ptr + t_off, mask=mask_v, other=0).to(tl.int64)
            w = tl.load(w_scaled_ptr + t_off, mask=mask_v, other=0.0).to(tl.float32)
            p_id = tid // D_COL
            c_id = tid - p_id * D_COL
            h_val = tl.load(h_fin_n_ptr + (p_id * B_size + b) * D_COL + c_id, mask=mask_v, other=0.0).to(tl.float32)
            acc += h_val * w

        out_off = b * V_size + offs_v
        if WRITE_GROWN:
            tl.store(v_grown_out_ptr + out_off, acc, mask=mask_v)
        rb = tl.load(rbias_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)
        tl.store(v_tick_out_ptr + out_off, acc + rb, mask=mask_v)


# ==============================================================================
# 2. STATIC-MASK PYTORCH FALLBACK CORTICAL STEP (CPU & EAGER_STATIC PARITY)
# ==============================================================================
def _static_sparse_cortical_step_pytorch(
    h_pre: torch.Tensor,            # [P, B, d]
    active_mask: torch.Tensor,      # [B, D] bool
    active_gates: torch.Tensor,     # [B, D] fp32
    in_nbrs: torch.Tensor,          # [P, 3] int64
    norm_w: torch.Tensor,           # [P, d]
    edge_w: torch.Tensor,           # [P, d, 3]
    edge_b: torch.Tensor,           # [P, 3]
    gru_w: torch.Tensor,            # [P, 2*d, 2*d]
    gru_b: torch.Tensor,            # [P, 2*d]
    mlp_norm_w: torch.Tensor,       # [P, d]
    mlp_gu: Any,                    # [P, d, 2*d_ff] or (fast, slow)
    mlp_down: Any,                  # [P, d_ff, d] or (fast, slow)
    dend_u: Optional[torch.Tensor],
    dend_v: Optional[torch.Tensor],
    dend_gam: Optional[torch.Tensor],
    n_districts: int,
) -> torch.Tensor:
    """Zero-sync, static-shape pure PyTorch reference for sparse cortical step (CPU & `eager_static` mode)."""
    P, B, d = h_pre.shape
    D = n_districts
    P_d = P // D
    dt = h_pre.dtype

    mask_p = active_mask.t().unsqueeze(1).expand(D, P_d, B).reshape(P, B, 1)
    gate_p = (
        (active_gates * active_mask.to(dtype=active_gates.dtype))
        .t()
        .unsqueeze(1)
        .expand(D, P_d, B)
        .reshape(P, B, 1)
        .to(dtype=dt)
    )

    hn = safe_rms_norm_3d(h_pre, norm_w)
    rl = torch.bmm(hn, edge_w) + edge_b.unsqueeze(1)
    rp = F.softmax(rl.float(), dim=-1).to(dtype=dt)

    n0 = hn[in_nbrs[:, 0]]
    n1 = hn[in_nbrs[:, 1]]
    n2 = hn[in_nbrs[:, 2]]
    msg_agg = rp[:, :, 0:1] * n0 + rp[:, :, 1:2] * n1 + rp[:, :, 2:3] * n2

    if dend_u is not None and dend_v is not None and dend_gam is not None:
        m_ap = msg_agg + 0.5 * hn
        ap_lat = torch.bmm(m_ap, dend_u)
        g_ap = torch.tanh(torch.bmm(ap_lat, dend_v))
        msg_agg = msg_agg + dend_gam.unsqueeze(1) * (msg_agg * g_ap)

    zc = torch.bmm(torch.cat([hn, msg_agg], dim=-1), gru_w) + gru_b.unsqueeze(1)
    z_g, c_g = zc.chunk(2, dim=-1)
    h_mid = h_pre + gate_p * (torch.sigmoid(z_g) * (torch.tanh(c_g) - h_pre))

    hm_n = safe_rms_norm_3d(h_mid, mlp_norm_w)
    if isinstance(mlp_gu, tuple):
        gu_f_w, gu_s_w = mlp_gu
        dn_f_w, dn_s_w = mlp_down
        p_fast = int(gu_f_w.size(0))
        gu_f = torch.bmm(hm_n[:p_fast], gu_f_w)
        gf_f, uf_f = gu_f.chunk(2, dim=-1)
        out_f = torch.bmm(F.silu(gf_f) * uf_f, dn_f_w)
        gu_s = torch.bmm(hm_n[p_fast:], gu_s_w)
        gf_s, uf_s = gu_s.chunk(2, dim=-1)
        out_s = torch.bmm(F.silu(gf_s) * uf_s, dn_s_w)
        mlp_out = torch.cat([out_f, out_s], dim=0)
    else:
        gu = torch.bmm(hm_n, mlp_gu)
        g_f, u_f = gu.chunk(2, dim=-1)
        mlp_out = torch.bmm(F.silu(g_f) * u_f, mlp_down)

    h_cand = h_mid + gate_p * mlp_out
    return torch.where(mask_p, h_cand, h_pre)


# ==============================================================================
# 3. WEAVE DECODE ENGINE (EAGER_STATIC / FUSED / CUDA_GRAPH)
# ==============================================================================
class WeaveDecodeEngine:
    """High-throughput, zero-sync incremental decode engine for `WeaveCortex` (`Cortex v3`).

    Modes:
      - `"eager_static"`: Zero-sync static-shape PyTorch execution with pre-cached weights (works on CPU & GPU).
      - `"fused"`: Fused sparse Triton decode kernels (early-exit inactive districts, fused territory readout) without CUDA Graph.
      - `"cuda_graph"`: Fused sparse Triton decode kernels captured into a static `torch.cuda.CUDAGraph` for minimal launch latency.

    Automatically falls back to `"eager_static"` on CPU or if Triton is unavailable, and delegates unsupported legacy
    options (`use_cortical_wave_cadence`, `use_hierarchical_slow_clock`, `ablate_lateral_edges`, `sensory_override_t`)
    to `model._forward_step_impl`.
    """

    def __init__(
        self,
        model: Any,
        batch_size: int = 1,
        max_ticks: Optional[int] = None,
        dtype: Optional[torch.dtype] = None,
        mode: str = "cuda_graph",
        hard_early_exit_thresh: Optional[float] = None,
        warmup_steps: int = 3,
    ) -> None:
        if mode not in ("eager_static", "fused", "cuda_graph"):
            raise ValueError(f"Unknown decode engine mode={mode!r}; expected 'eager_static', 'fused', or 'cuda_graph'")

        self.model = model
        self.cfg = model.cfg
        self.batch_size = int(batch_size)
        self.max_ticks = int(max_ticks if max_ticks is not None else self.cfg.max_ticks)
        self.hard_early_exit_thresh = float(hard_early_exit_thresh) if hard_early_exit_thresh is not None else None
        self.device = model.tok_emb.weight.device

        if dtype is not None:
            self.amp_dt = dtype
        elif self.device.type == "cuda":
            self.amp_dt = torch.bfloat16 if torch.cuda.get_device_capability(self.device)[0] >= 8 else torch.float16
        else:
            self.amp_dt = torch.float32

        self._legacy_unsupported = bool(
            getattr(model, "use_cortical_wave_cadence", False)
            or getattr(model, "use_hierarchical_slow_clock", False)
        )

        # Resolve effective runtime mode
        if self._legacy_unsupported:
            self.mode = "eager_static"
        elif self.device.type != "cuda":
            self.mode = "eager_static"
        elif mode in ("fused", "cuda_graph") and not HAS_TRITON:
            self.mode = "eager_static"
        else:
            self.mode = mode

        self.use_triton = (self.mode in ("fused", "cuda_graph")) and HAS_TRITON and (self.device.type == "cuda")

        # Dimensions
        self.P = int(self.cfg.num_columns)
        self.W = int(self.cfg.nodes_per_layer)
        self.d = int(self.cfg.d_node)
        self.D = int(self.cfg.n_districts)
        self.P_d = self.P // self.D
        self.V = int(self.cfg.vocab_size)
        self.d_ca = int(self.cfg.col_align_dim)
        self.k_grown = int(model.k_grown)
        self.is_b1 = (self.batch_size == 1)
        self.use_ieee = (self.amp_dt == torch.float32)

        # Pre-cache static inference weights & scratch buffers
        self._weights: Dict[str, Any] = {}
        self._scratch: Dict[str, torch.Tensor] = {}
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._static_tok_1d: Optional[torch.Tensor] = None
        self._static_state: Optional[Dict[str, torch.Tensor]] = None
        self._static_logits: Optional[torch.Tensor] = None
        self._static_exp_ticks: Optional[torch.Tensor] = None

        if not self._legacy_unsupported:
            self.refresh_weights()
            self._alloc_scratch()
            if self.mode == "cuda_graph":
                self._capture_cuda_graph(warmup_steps=max(2, int(warmup_steps)))

    @torch.no_grad()
    def refresh_weights(self) -> None:
        """Caches pre-cast static inference weight views & primes lazy model caches (call after weight edits/loads)."""
        m = self.model
        cfg = self.cfg
        dt = self.amp_dt
        dev = self.device

        # Prime lazy Python caches so zero `.item()` ever runs during CUDA Graph capture
        if getattr(m, "use_threshold_ignition", False):
            if getattr(m, "_homeo_theta_calibrated_py", None) is None and hasattr(m, "_homeo_theta_calibrated"):
                m._homeo_theta_calibrated_py = bool(m._homeo_theta_calibrated.item())
        if getattr(m, "_active_ti_reflex", False) and str(getattr(m, "ti_reflex_mode", "relu")) in ("topo_wm", "signed_topo_wm"):
            m._get_wm_district_adj(dev)

        mlp_gu_dt, mlp_down_dt = m.effective_mlp_weights(dt)
        if isinstance(mlp_gu_dt, tuple):
            mlp_gu_cached: Any = (mlp_gu_dt[0].contiguous(), mlp_gu_dt[1].contiguous())
            mlp_down_cached: Any = (mlp_down_dt[0].contiguous(), mlp_down_dt[1].contiguous())
        else:
            mlp_gu_cached = mlp_gu_dt.contiguous()
            mlp_down_cached = mlp_down_dt.contiguous()

        vg_max = float(getattr(cfg, "voltage_gain_max", 20.0))
        w_grown_scaled = (m.grown_syn_w.float() * m.grown_voltage_gain.float().clamp(0.5, vg_max)).contiguous()
        ax_T_dt = F.normalize(m.cort_axon_coord.float(), dim=-1, eps=1e-6).t().contiguous().to(dtype=dt)

        use_hub_qkn = bool(getattr(cfg, "use_hub_qk_norm", False))
        sk_raw = m.hub_slot_keys.float()
        if use_hub_qkn:
            sk_norm = F.normalize(sk_raw - sk_raw.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6).contiguous()
            slot_temp = torch.exp(m.hub_slot_log_temp.float()).clamp(0.5, 16.0)
            hub_k_w_eff = F.rms_norm(m.hub_k_proj.weight.float(), (m.hub_k_proj.weight.size(-1),), eps=1e-6)
        else:
            sk_norm = F.normalize(sk_raw, dim=-1).contiguous()
            slot_temp = torch.exp(m.hub_slot_log_temp.float()).clamp(0.5, 50.0)
            hub_k_w_eff = m.hub_k_proj.weight.float()
        hub_kv_w_f = torch.cat([hub_k_w_eff, m.hub_v_proj.weight.float()], dim=0).contiguous()

        has_dend = (m.dend_u is not None) and (m.dend_v is not None) and (m.dend_gamma is not None)
        dend_u_dt = m.dend_u.to(dtype=dt).contiguous() if has_dend else None
        dend_v_dt = m.dend_v.to(dtype=dt).contiguous() if has_dend else None
        dend_gam_dt = torch.tanh(m.dend_gamma).to(dtype=dt).contiguous() if has_dend else None

        vres_col_scale = m._compute_tick0_vres_col_scale(dt)
        vres_scale_1d = vres_col_scale.reshape(self.P).contiguous() if vres_col_scale is not None else None

        self._weights = {
            "col_align_dt": m.col_align.to(dtype=dt).contiguous(),
            "edge_w_dt": m.edge_router_w.to(dtype=dt).contiguous(),
            "edge_b_dt": m.edge_router_b.to(dtype=dt).contiguous(),
            "gru_w_dt": m.gru_w.to(dtype=dt).contiguous(),
            "gru_b_dt": m.gru_b.to(dtype=dt).contiguous(),
            "mlp_gu_dt": mlp_gu_cached,
            "mlp_down_dt": mlp_down_cached,
            "dend_u_dt": dend_u_dt,
            "dend_v_dt": dend_v_dt,
            "dend_gam_dt": dend_gam_dt,
            "norm_w": m.norm_w.contiguous(),
            "mlp_norm_w": m.mlp_norm_w.contiguous(),
            "in_nbrs_i64": m.in_nbrs.contiguous(),
            "in_nbrs_i32": m.in_nbrs.to(dtype=torch.int32).contiguous(),
            "bg_high_dt": m.bg_high.to(dtype=dt).contiguous(),
            "ax_T_dt": ax_T_dt,
            "axon_gain_dt": torch.tanh(m.axon_reinject_gain).to(dtype=dt).contiguous(),
            "err_gain_dt": torch.tanh(m.err_gain).to(dtype=dt).contiguous() if m.use_predictive_residual_backflow else None,
            "w_grown_scaled": w_grown_scaled,
            "grown_ter_ids_i32": m.grown_ter_ids.to(dtype=torch.int32).contiguous(),
            "rbias_1d": m.resting_bias.float().contiguous(),
            "rbias_f": m.resting_bias.float().unsqueeze(0).contiguous(),
            "sk_norm": sk_norm,
            "slot_temp": slot_temp,
            "hub_kv_w_f": hub_kv_w_f,
            "vres_col_scale": vres_col_scale,
            "vres_scale_1d": vres_scale_1d,
            "lam_p_cm": torch.sigmoid(m.cort_mem_decay_logit).unsqueeze(0).contiguous() if m.use_cortical_cross_token_memory else None,
            "cort_mem_write_f": m.cort_mem_write.float().contiguous() if m.use_cortical_cross_token_memory else None,
            "cort_mem_read_f": m.cort_mem_read.float().contiguous() if m.use_cortical_cross_token_memory else None,
            "hub_head_gate_w": m.hub_head_gate.weight.float().contiguous() if (m.use_hub_headwise_gate and m.hub_head_gate is not None) else None,
            "hub_head_gate_b": m.hub_head_gate.bias.float().contiguous() if (m.use_hub_headwise_gate and m.hub_head_gate is not None) else None,
        }

    def _alloc_scratch(self) -> None:
        """Pre-allocates static per-tick scratch buffers so the tick loop does zero HBM allocations."""
        B, P, d, V = self.batch_size, self.P, self.d, self.V
        dt, dev = self.amp_dt, self.device
        mlp_gu = self._weights["mlp_gu_dt"]
        self._scratch = {
            "h_pre": torch.empty((P, B, d), device=dev, dtype=dt),
            "h_all_n": torch.empty((P, B, d), device=dev, dtype=dt),
            "msg_agg": torch.empty((P, B, d), device=dev, dtype=dt),
            "zc": torch.empty((P, B, 2 * d), device=dev, dtype=dt),
            "hm_n": torch.empty((P, B, d), device=dev, dtype=dt),
            "v_tick": torch.empty((B, V), device=dev, dtype=torch.float32),
            "v_grown": torch.empty((B, V), device=dev, dtype=torch.float32),
        }
        if isinstance(mlp_gu, tuple):
            p_fast = int(mlp_gu[0].size(0))
            d_ff_fast = int(mlp_gu[0].size(-1)) // 2
            p_slow = int(mlp_gu[1].size(0))
            d_ff_slow = int(mlp_gu[1].size(-1)) // 2
            self._scratch["swiglu_fast"] = torch.empty((p_fast, B, d_ff_fast), device=dev, dtype=dt)
            self._scratch["swiglu_slow"] = torch.empty((p_slow, B, d_ff_slow), device=dev, dtype=dt)
        else:
            d_ff = int(mlp_gu.size(-1)) // 2
            self._scratch["swiglu"] = torch.empty((P, B, d_ff), device=dev, dtype=dt)

    @torch.no_grad()
    def init_state(self, batch_size: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """Creates a fresh `O(1)` decode state dict compatible with `WeaveCortex.init_state`."""
        bsz = self.batch_size if batch_size is None else int(batch_size)
        state = self.model.init_state(batch_size=bsz, device=self.device, dtype=self.amp_dt)
        if self.model.use_cortical_cross_token_memory and self.model.use_inter_tick_cort_mem:
            need_slots = max(1, self.max_ticks - 1)
            cm = state["cort_mem"]
            if cm.dim() == 3:
                cm = cm.unsqueeze(1)
            if cm.size(1) < need_slots:
                pad_s = torch.zeros(
                    (bsz, need_slots - cm.size(1), self.P, self.model.d_cort_mem),
                    device=self.device,
                    dtype=cm.dtype,
                )
                cm = torch.cat([cm, pad_s], dim=1)
            state["cort_mem"] = cm.contiguous()
        return state

    @torch.no_grad()
    def reset_state(self) -> Dict[str, torch.Tensor]:
        """Resets internal static state (for `cuda_graph` mode) or returns a fresh zero state."""
        fresh = self.init_state(batch_size=self.batch_size)
        if self._static_state is not None:
            for k, v in fresh.items():
                if k in self._static_state:
                    self._static_state[k].copy_(v)
                else:
                    self._static_state[k] = v.clone()
            return self._static_state
        return fresh

    @torch.no_grad()
    def load_state(self, state: Dict[str, torch.Tensor]) -> None:
        """Copies an external state dict into the CUDA Graph static state buffers (e.g. after prefill)."""
        if self._static_state is None:
            return
        for k, dst in self._static_state.items():
            if k in state:
                src = state[k]
                if k == "cort_mem" and self.model.use_inter_tick_cort_mem and src.dim() == 3:
                    src = src.unsqueeze(1)
                if src.shape == dst.shape:
                    dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
                elif k == "cort_mem" and self.model.use_inter_tick_cort_mem and src.size(1) < dst.size(1):
                    dst.zero_()
                    dst[:, : src.size(1)].copy_(src.to(device=dst.device, dtype=dst.dtype))
                else:
                    raise ValueError(f"State tensor {k!r} shape mismatch: got {tuple(src.shape)}, expected {tuple(dst.shape)}")

    @torch.no_grad()
    def get_state(self, clone: bool = True) -> Optional[Dict[str, torch.Tensor]]:
        """Returns the current CUDA Graph static state dict (cloned by default for safety)."""
        if self._static_state is None:
            return None
        if not clone:
            return self._static_state
        return {k: v.clone() for k, v in self._static_state.items()}

    def _run_triton_cortical_step(
        self,
        h_sub: torch.Tensor,            # [P, B, d]
        raw_axon: torch.Tensor,         # [B, P, d]
        l0_re_bwd: torch.Tensor,        # [B, W, d]
        h_tick0_vres: Optional[torch.Tensor],
        active_mask_u8: torch.Tensor,   # [B, D] uint8
        active_gates: torch.Tensor,     # [B, D] fp32
    ) -> torch.Tensor:
        """Runs ONE full cortical microcolumn tick via 5 fused sparse Triton kernels (in-place into `h_pre`)."""
        w = self._weights
        sc = self._scratch
        P, B, d, D, P_d = self.P, self.batch_size, self.d, self.D, self.P_d
        h_pre = sc["h_pre"]
        h_all_n = sc["h_all_n"]
        msg_agg = sc["msg_agg"]
        zc = sc["zc"]
        hm_n = sc["hm_n"]

        has_vres = (h_tick0_vres is not None) and (w["vres_scale_1d"] is not None)
        block_d = _next_pow2(d)

        # 1. Fused (h_in_tick + h_axon + l0_re) + SafeRMSNorm -> (h_pre, h_all_n)
        _decode_fuse_pre_and_norm_kernel[(P, B)](
            h_sub,
            raw_axon,
            w["axon_gain_dt"],
            l0_re_bwd,
            h_tick0_vres if has_vres else h_sub,
            w["vres_scale_1d"] if has_vres else w["axon_gain_dt"],
            w["norm_w"],
            h_pre,
            h_all_n,
            P,
            B,
            W_l0=self.W,
            D_COL=d,
            BLOCK_D=block_d,
            HAS_VRES=has_vres,
            num_warps=4,
            num_stages=1,
        )

        # 2. Sparse Dendritic Prologue (edge router + 3-nbr + symmetric dendritic coincidence)
        has_dend = w["dend_u_dt"] is not None
        r_dend = int(w["dend_u_dt"].size(-1)) if has_dend else 16
        block_r = max(16, _next_pow2(r_dend))
        block_k = 32 if d >= 32 else _next_pow2(d)
        dend_u_arg = w["dend_u_dt"] if has_dend else h_all_n
        dend_v_arg = w["dend_v_dt"] if has_dend else h_all_n
        dend_gam_arg = w["dend_gam_dt"] if has_dend else h_all_n

        if self.is_b1:
            _decode_sparse_dend_prologue_b1_kernel[(P, B)](
                h_all_n,
                w["in_nbrs_i32"],
                w["edge_w_dt"],
                w["edge_b_dt"],
                dend_u_arg,
                dend_v_arg,
                dend_gam_arg,
                active_mask_u8,
                msg_agg,
                B,
                D_DIST=D,
                P_d=P_d,
                D_COL=d,
                BLOCK_D=block_d,
                R_DEND=r_dend,
                BLOCK_R=block_r,
                BLOCK_K=block_k,
                HAS_DEND=has_dend,
                num_warps=4,
                num_stages=1,
            )
            block_b = 1
            grid_b = B
        else:
            block_b = 16
            grid_b = (B + block_b - 1) // block_b
            _decode_sparse_dend_prologue_batched_kernel[(P, grid_b)](
                h_all_n,
                w["in_nbrs_i32"],
                w["edge_w_dt"],
                w["edge_b_dt"],
                dend_u_arg,
                dend_v_arg,
                dend_gam_arg,
                active_mask_u8,
                msg_agg,
                B,
                D_DIST=D,
                P_d=P_d,
                D_COL=d,
                BLOCK_B=block_b,
                BLOCK_D=block_d,
                R_DEND=r_dend,
                BLOCK_R=block_r,
                BLOCK_K=block_k,
                HAS_DEND=has_dend,
                USE_IEEE=self.use_ieee,
                num_warps=4,
                num_stages=1,
            )

        # 3A. Sparse GRU GEMM (reads hn_self + msg_agg directly, zero torch.cat)
        block_n_gru = 64 if (2 * d) >= 64 else _next_pow2(2 * d)
        grid_n_gru = (2 * d + block_n_gru - 1) // block_n_gru
        _decode_sparse_gru_gemm_kernel[(P, grid_b, grid_n_gru)](
            h_all_n,
            msg_agg,
            w["gru_w_dt"],
            w["gru_b_dt"],
            active_mask_u8,
            zc,
            B,
            D_DIST=D,
            P_d=P_d,
            D_COL=d,
            BLOCK_B=block_b,
            BLOCK_K=block_k,
            BLOCK_N=block_n_gru,
            IS_B1=self.is_b1,
            USE_IEEE=self.use_ieee,
            num_warps=4,
            num_stages=1,
        )

        # 3B. Sparse GRU Gate Update (in-place into h_pre) + SafeRMSNorm -> hm_n
        _decode_sparse_gru_act_norm_kernel[(P, B)](
            h_pre,
            zc,
            active_mask_u8,
            active_gates,
            w["mlp_norm_w"],
            hm_n,
            B,
            D_DIST=D,
            P_d=P_d,
            D_COL=d,
            BLOCK_D=block_d,
            num_warps=4,
            num_stages=1,
        )

        # 4 & 5. Sparse MLP SwiGLU + Down-Proj Residual (in-place into h_pre)
        mlp_gu = w["mlp_gu_dt"]
        mlp_down = w["mlp_down_dt"]
        block_n_dn = 64 if d >= 64 else _next_pow2(d)
        grid_n_dn = (d + block_n_dn - 1) // block_n_dn

        if isinstance(mlp_gu, tuple):
            zones = [
                (0, int(mlp_gu[0].size(0)), int(mlp_gu[0].size(-1)) // 2, mlp_gu[0], mlp_down[0], sc["swiglu_fast"]),
                (int(mlp_gu[0].size(0)), int(mlp_gu[1].size(0)), int(mlp_gu[1].size(-1)) // 2, mlp_gu[1], mlp_down[1], sc["swiglu_slow"]),
            ]
        else:
            zones = [(0, P, int(mlp_gu.size(-1)) // 2, mlp_gu, mlp_down, sc["swiglu"])]

        for p_off, p_zone, d_ff_z, gu_z, dn_z, sw_buf in zones:
            block_f = 32 if d_ff_z >= 32 else max(16, _next_pow2(d_ff_z))
            grid_f = (d_ff_z + block_f - 1) // block_f
            _decode_sparse_mlp_swiglu_kernel[(p_zone, grid_b, grid_f)](
                hm_n,
                gu_z,
                active_mask_u8,
                sw_buf,
                B,
                p_off,
                D_DIST=D,
                P_d=P_d,
                D_COL=d,
                D_FF=d_ff_z,
                BLOCK_B=block_b,
                BLOCK_K=block_k,
                BLOCK_F=block_f,
                IS_B1=self.is_b1,
                USE_IEEE=self.use_ieee,
                num_warps=4,
                num_stages=1,
            )
            block_kf = 32 if d_ff_z >= 32 else max(16, _next_pow2(d_ff_z))
            _decode_sparse_mlp_down_residual_kernel[(p_zone, grid_b, grid_n_dn)](
                sw_buf,
                dn_z,
                active_mask_u8,
                active_gates,
                h_pre,
                B,
                p_off,
                D_DIST=D,
                P_d=P_d,
                D_FF=d_ff_z,
                D_COL=d,
                BLOCK_B=block_b,
                BLOCK_K=block_kf,
                BLOCK_N=block_n_dn,
                IS_B1=self.is_b1,
                USE_IEEE=self.use_ieee,
                num_warps=4,
                num_stages=1,
            )

        return h_pre

    def _run_territory_readout(
        self,
        h_fin_n: torch.Tensor,  # [P, B, d]
        need_v_grown: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Computes `(v_tick [B, V], v_grown_or_None [B, V])` in 1 Triton kernel on CUDA or vectorized PyTorch on CPU."""
        w = self._weights
        B, V, d = self.batch_size, self.V, self.d
        if self.use_triton:
            v_tick = self._scratch["v_tick"]
            v_grown = self._scratch["v_grown"]
            block_v = 128
            grid_v = (V + block_v - 1) // block_v
            _decode_territory_readout_kernel[(grid_v, B)](
                h_fin_n,
                w["grown_ter_ids_i32"],
                w["w_grown_scaled"],
                w["rbias_1d"],
                v_tick,
                v_grown,
                B,
                V,
                D_COL=d,
                K_GROWN=self.k_grown,
                BLOCK_V=block_v,
                WRITE_GROWN=need_v_grown,
                num_warps=4,
                num_stages=1,
            )
            return v_tick, (v_grown if need_v_grown else None)

        h_mpd = h_fin_n.permute(1, 0, 2).reshape(B, self.P * d)
        if B * V <= 16384:
            v_grown_t = (h_mpd.float()[:, self.model.grown_ter_ids] * w["w_grown_scaled"].unsqueeze(0)).sum(dim=-1)
        else:
            v_grown_t = torch.zeros((B, V), device=h_fin_n.device, dtype=torch.float32)
            for ki in range(self.k_grown):
                v_grown_t = v_grown_t + h_mpd[:, self.model.grown_ter_ids[:, ki]].float() * w["w_grown_scaled"][:, ki].unsqueeze(0)
        return v_grown_t + w["rbias_f"], v_grown_t

    @torch.no_grad()
    def _forward_step_core(
        self,
        tok_1d: torch.Tensor,
        state: Dict[str, torch.Tensor],
        inplace_state: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        """Zero-sync static-shape step core (`100%` math parity with `WeaveCortex._forward_step_impl`)."""
        if tok_1d.is_cuda and self.amp_dt != torch.float32:
            with torch.amp.autocast(device_type="cuda", dtype=self.amp_dt, enabled=True):
                return self._forward_step_core_inner(tok_1d, state, inplace_state=inplace_state)
        return self._forward_step_core_inner(tok_1d, state, inplace_state=inplace_state)

    @torch.no_grad()
    def _forward_step_core_inner(
        self,
        tok_1d: torch.Tensor,
        state: Dict[str, torch.Tensor],
        inplace_state: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        m = self.model
        cfg = self.cfg
        w = self._weights
        bsz = self.batch_size
        P, W, d = self.P, self.W, self.d
        D, P_d = self.D, self.P_d
        D_sym, H = cfg.d_sym, cfg.n_hub_heads
        Dh = cfg.d_hub // H
        K_e, D_sub = m.n_endo_heads, m.d_sub
        d_ca = self.d_ca
        amp_dt = self.amp_dt

        # 1. Causal `<|endoftext|>` document-boundary reset
        if cfg.reset_state_on_eos:
            keep_b = (state["prev_tok"] != int(cfg.eos_token_id))
            keep_f = keep_b.float()
            u_prev = state["u_prev"].to(dtype=amp_dt) * keep_f.to(dtype=amp_dt).unsqueeze(-1)
            u_prev2 = state["u_prev2"].to(dtype=amp_dt) * keep_f.to(dtype=amp_dt).unsqueeze(-1)
            c_prev = state["c_state"] * keep_f.unsqueeze(-1)
            e_prev = state["e_state"] * keep_f.view(bsz, 1, 1)
            if m.use_cortical_cross_token_memory:
                cm_st = state["cort_mem"]
                cort_prev = cm_st * (keep_f.view(bsz, 1, 1, 1) if cm_st.dim() == 4 else keep_f.view(bsz, 1, 1))
            else:
                cort_prev = None
        else:
            keep_b = torch.ones((bsz,), device=tok_1d.device, dtype=torch.bool)
            keep_f = keep_b.float()
            u_prev = state["u_prev"].to(dtype=amp_dt)
            u_prev2 = state["u_prev2"].to(dtype=amp_dt)
            c_prev = state["c_state"]
            e_prev = state["e_state"]
            cort_prev = state["cort_mem"] if m.use_cortical_cross_token_memory else None

        # 2. Embedding + Local Kinematics
        x_raw = m.tok_emb(tok_1d).to(dtype=amp_dt)
        u_cur = m.in_norm(x_raw.float()).to(dtype=amp_dt)
        x_in = x_raw + 0.35 * m.local_kinematics(torch.cat([u_cur, u_cur - u_prev, u_prev - u_prev2], dim=-1))

        def _write_state(key: str, val: torch.Tensor) -> None:
            if inplace_state:
                state[key].copy_(val)
            else:
                state[key] = val.detach()

        _write_state("u_prev2", u_prev)
        _write_state("u_prev", u_cur)

        # 3. Spatial Hub Read/Write + Charge Integrator (FP32)
        with torch.amp.autocast(device_type="cuda", enabled=False):
            xf = x_in.float()
            xr32 = x_raw.float()
            ter_t = m.grown_ter_ids[tok_1d]
            wt_t = F.normalize(m.grown_syn_w[tok_1d].float(), dim=-1, eps=1e-6)
            ax_t = m.cort_axon_coord[ter_t].float()
            s_base = F.normalize((ax_t * wt_t.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6)
            s_sub = F.normalize((s_base + 0.20 * m.sym_refine(xr32)).view(bsz, K_e, D_sub), dim=-1, eps=1e-6)
            s_seq = (s_sub / math.sqrt(float(K_e))).reshape(bsz, D_sym)

            use_hub_qkn = bool(getattr(cfg, "use_hub_qk_norm", False))
            wq_raw = m.hub_write_q(xf)
            if use_hub_qkn:
                wq = F.normalize(wq_raw - wq_raw.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
            else:
                wq = F.normalize(wq_raw, dim=-1)
            slot_scores = (wq @ w["sk_norm"].t()) * w["slot_temp"]
            if m.use_hub_sparse_threshold:
                w_slot = hub_sparse_threshold_weights(slot_scores, m.hub_write_theta)
            else:
                w_slot = F.softmax(slot_scores, dim=-1)

            w_gate = torch.sigmoid(m.hub_write_gate(xf))
            if bool(getattr(m, "_use_hub_surprise_write", False)):
                ema_prev = state["hub_surp_ema"]
                if cfg.reset_state_on_eos:
                    ema_prev = ema_prev * keep_f.unsqueeze(-1)
                pred_xf = F.linear(c_prev, m.hub_surp_pred.weight.float())
                s_hub_raw = (xf - pred_xf).norm(dim=-1, keepdim=True) / (xf.norm(dim=-1, keepdim=True) + 1e-5)
                s_hub_ema = 0.5 * ema_prev + 0.5 * s_hub_raw
                _write_state("hub_surp_ema", s_hub_ema)
                s_hub_eff = torch.maximum(s_hub_raw, s_hub_ema)
                g_surp_hub = 0.15 + 0.85 * torch.sigmoid(m.hub_surp_alpha.float() * s_hub_eff + m.hub_surp_beta.float())
                w_gate = w_gate * g_surp_hub

            v_wr = m.hub_write_v(torch.cat([xr32, s_seq], dim=-1))
            q_rd_raw = m.hub_read_q(xf)
            q_an_raw = m.anchor_hub_q(xf)
            phi_w = math.pi * torch.tanh(m.phase_write_proj(xf))
            phi_r = math.pi * torch.tanh(m.phase_read_proj(xf))
            cos_w, sin_w = torch.cos(phi_w), torch.sin(phi_w)
            cos_r, sin_r = torch.cos(phi_r), torch.sin(phi_r)
            v_wr = apply_so2_phase_rotor(v_wr, cos_w, sin_w)
            q_rd = apply_so2_phase_rotor(q_rd_raw, cos_r, sin_r).view(bsz, H, 1, Dh)
            q_an = apply_so2_phase_rotor(q_an_raw, cos_r, sin_r).view(bsz, H, 1, Dh)
            if use_hub_qkn:
                q_rd = F.rms_norm(q_rd, (Dh,), eps=1e-6)
                q_an = F.rms_norm(q_an, (Dh,), eps=1e-6)
            v_write = torch.cat([v_wr, s_seq], dim=-1)

            if cfg.reset_state_on_eos:
                is_eos = (tok_1d == int(cfg.eos_token_id)).unsqueeze(-1)
                w_slot = torch.where(is_eos, torch.ones_like(w_slot), w_slot)
                w_gate = torch.where(is_eos, torch.ones_like(w_gate), w_gate)
                v_write = torch.where(is_eos, torch.zeros_like(v_write), v_write)

            H_prev = (state["hub_state"] * keep_f.view(bsz, 1, 1)) if cfg.reset_state_on_eos else state["hub_state"]
            scale_h = 1.0 / math.sqrt(float(Dh))
            kv_pre = H_prev[:, :, : 2 * cfg.d_hub].view(bsz, cfg.m_hub, 2, H, Dh)
            k_pre = kv_pre[:, :, 0].permute(0, 2, 1, 3)
            v_pre = kv_pre[:, :, 1].permute(0, 2, 1, 3)
            if amp_dt != torch.float32:
                k_pre = k_pre.to(dtype=amp_dt).float()
                v_pre = v_pre.to(dtype=amp_dt).float()
            pre_scores = torch.matmul(q_rd, k_pre.transpose(-1, -2)) * scale_h
            if m.use_hub_sparse_threshold:
                att_pre = hub_sparse_threshold_weights(pre_scores, m.hub_read_theta)
            else:
                att_pre = F.softmax(pre_scores, dim=-1)
            hub_read_raw = torch.matmul(att_pre, v_pre).reshape(bsz, cfg.d_hub)
            hub_read = apply_so2_phase_rotor(hub_read_raw, cos_r, -sin_r)
            if m.use_hub_headwise_gate and w["hub_head_gate_w"] is not None:
                g_hub = 2.0 * torch.sigmoid(F.linear(xf, w["hub_head_gate_w"], w["hub_head_gate_b"]))
                hub_read = (hub_read.view(bsz, H, Dh) * g_hub.unsqueeze(-1)).reshape(bsz, cfg.d_hub)

            kv_proj = F.linear(v_write[:, : cfg.d_hub], w["hub_kv_w_f"])
            payload = torch.cat([kv_proj, v_write[:, cfg.d_hub :]], dim=-1)
            if amp_dt != torch.float32:
                payload = payload.to(dtype=amp_dt).float()
            alpha = (w_gate * w_slot).clamp(min=0.0, max=1.0 - 1.0e-6).unsqueeze(-1)
            H_inc = (1.0 - alpha) * H_prev + alpha * payload.unsqueeze(1)
            _write_state("hub_state", H_inc)

            k_inc = H_inc[:, :, : cfg.d_hub].view(bsz, cfg.m_hub, H, Dh).permute(0, 2, 1, 3)
            inc_scores = torch.matmul(q_an, k_inc.transpose(-1, -2)) * scale_h
            if m.use_hub_sparse_threshold:
                att_inc = hub_sparse_threshold_weights(inc_scores, m.hub_anchor_theta).squeeze(2)
            else:
                att_inc = F.softmax(inc_scores, dim=-1).squeeze(2)
            sym_mat = H_inc[:, :, 2 * cfg.d_hub :]
            if amp_dt != torch.float32:
                sym_heads = torch.bmm(att_inc.to(amp_dt), sym_mat.to(amp_dt)).float()
            else:
                sym_heads = torch.bmm(att_inc, sym_mat)

            int_f = torch.sigmoid(m.int_forget(xf))
            int_u = torch.sigmoid(m.int_input_g(xf)) * torch.tanh(m.int_u(xf))
            c_cur = int_f * c_prev + int_u
            _write_state("c_state", c_cur)

        # 4. Endomorphic B_t & e_t Update + Anchor p_sub
        h_ctx_step = 0.5 * m.hub_to_ctx(hub_read.to(dtype=amp_dt))
        x_ctx = x_in + h_ctx_step
        with torch.amp.autocast(device_type="cuda", enabled=False):
            xc32 = x_ctx.float()
            B_cur: Optional[torch.Tensor] = None
            if not m.use_bt_two_stage_deep_write:
                gk_eff, bt, ge, dec, v_sub_opt = m._compute_endo_gates_and_v(xc32, s_sub)
                k_sub = m._compute_bt_contextual_key(xc32, s_sub)
                v_sub = v_sub_opt if v_sub_opt is not None else s_sub
                if bool(getattr(m, "_use_bt_surprise_write", False)):
                    g_bt = m._compute_bt_surprise_gate(hub_read, v_sub, ndim_bt=bt.ndim)
                    bt = bt * g_bt
                    if bool(getattr(m, "use_surprise_gated_key_elig", False)):
                        gk_eff, ge = m._apply_bt_key_elig_surprise_gate(gk_eff, ge, g_bt)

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
                _write_state("e_state", e_inc)
                _write_state("B_state", B_cur)
                e_flat = F.normalize(e_inc.reshape(bsz, K_e * D_sub), dim=-1, eps=1e-5)
            else:
                e_flat = torch.zeros((bsz, K_e * D_sub), device=tok_1d.device, dtype=torch.float32)

            hw = F.softmax(m.anchor_head_w(xc32), dim=-1).unsqueeze(-1)
            sym_hub = (sym_heads * hw).sum(dim=1).reshape(bsz, D_sym)
            q_dir_step = xf if m.use_clean_bt_query else xc32
            sym_dir = F.normalize(m.anchor_direct_q(q_dir_step), dim=-1, eps=1e-5)
            p_sub = m._compute_anchor_p_sub(xc32, sym_hub, e_flat, sym_dir)
            q_bt = p_sub
            z_sub = c_cur

        # 5. Pre-Cortical Bg + L0 Init + Mirror Territory + PreTick0 CortMem
        x_s = x_ctx.reshape(bsz, cfg.d_embed)
        ctx_s = torch.cat([x_s, z_sub.to(dtype=amp_dt)], dim=-1)
        ctx32_s = ctx_s.float()

        h_l0 = m.l0_in(ctx_s).view(bsz, W, d).permute(1, 0, 2)
        h_sub = (m.bg_low(ctx_s) @ w["bg_high_dt"]).view(bsz, P, d).permute(1, 0, 2).contiguous()
        h_sub[:W].add_(h_l0)

        if m.use_sensorimotor_mirror_territory:
            mir_drive = (torch.tanh(m.mirror_in_proj(x_s).float()) * torch.tanh(m.mirror_gain)).to(dtype=amp_dt)
            h_mpd0 = h_sub.permute(1, 0, 2).contiguous().view(bsz, P * d)
            h_mpd0.scatter_add_(1, ter_t, mir_drive)
            h_sub = h_mpd0.view(bsz, P, d).permute(1, 0, 2).contiguous()

        h_tick0_vres: Optional[torch.Tensor] = (
            h_sub.clone() if (m.use_tick0_cortical_vres and m.tick0_vres_alpha is not None) else None
        )
        vres_col_scale = w["vres_col_scale"]

        g_tok_cm: Optional[torch.Tensor] = None
        lam_p_cm: Optional[torch.Tensor] = w["lam_p_cm"]
        f_cort_cm: Optional[torch.Tensor] = None
        if m.use_cortical_cross_token_memory and cort_prev is not None:
            with torch.amp.autocast(device_type="cuda", enabled=False):
                g_tok_cm = torch.sigmoid(m.cort_mem_gate(xf)).unsqueeze(-1)
                f_cort_cm, g_scale_cm = m._compute_cort_mem_gates(g_tok_cm, lam_p_cm)
                if not m.use_inter_tick_cort_mem:
                    h0_f = h_sub.float()
                    w_drive = torch.bmm(h0_f, w["cort_mem_write_f"]).permute(1, 0, 2)
                    m_pmd = cort_prev.permute(1, 0, 2).contiguous()
                    dend_carry = torch.bmm(m_pmd, w["cort_mem_read_f"]).to(dtype=amp_dt)
                    u_cort = g_scale_cm * torch.tanh(w_drive)
                    _write_state("cort_mem", f_cort_cm * cort_prev + u_cort)
                    h_sub = h_sub + dend_carry

        if inplace_state:
            state["prev_tok"].copy_(tok_1d)
        else:
            state["prev_tok"] = tok_1d.detach().clone()

        # 6. Multi-Tick Cortical Loop (Static Shape, Zero Host Sync!)
        n_ticks = self.max_ticks
        if m.use_cortical_cross_token_memory and m.use_inter_tick_cort_mem and cort_prev is not None:
            need_slots = max(1, n_ticks - 1)
            if cort_prev.dim() == 3:
                cort_prev = cort_prev.unsqueeze(1)
            if cort_prev.size(1) < need_slots:
                pad_s = torch.zeros(
                    (bsz, need_slots - cort_prev.size(1), P, m.d_cort_mem),
                    device=cort_prev.device,
                    dtype=cort_prev.dtype,
                )
                cort_prev = torch.cat([cort_prev, pad_s], dim=1)
            new_cort_slots: Optional[torch.Tensor] = cort_prev.clone()
        else:
            new_cort_slots = None

        col_align_dt = w["col_align_dt"]
        ax_T_dt = w["ax_T_dt"]
        axon_gain_dt = w["axon_gain_dt"]
        err_gain_dt = w["err_gain_dt"]
        use_epistemic_skim = bool(getattr(cfg, "use_epistemic_homeo_skimming", False))
        sc_cap = float(getattr(cfg, "logit_reversal_softcap", 0.0))

        rem_p = torch.ones((bsz,), device=tok_1d.device, dtype=torch.float32)
        exp_t_s = torch.zeros((bsz,), device=tok_1d.device, dtype=torch.float32)
        volt_s = torch.zeros((bsz, self.V), device=tok_1d.device, dtype=torch.float32)
        next_normed_dist: Optional[torch.Tensor] = None
        ti_a_prev_step: Optional[torch.Tensor] = None
        ti_flux_prev_step: Optional[torch.Tensor] = None

        for tick in range(n_ticks):
            exp_t_s = exp_t_s + rem_p
            if m.use_normed_dist_feat:
                if next_normed_dist is not None:
                    dist_feat = next_normed_dist
                else:
                    h_n0 = safe_rms_norm_3d(h_sub, w["norm_w"]).to(dtype=amp_dt)
                    dist_feat = torch.bmm(h_n0, col_align_dt).view(D, P_d, bsz, d_ca).mean(dim=1).permute(1, 0, 2).reshape(bsz, D * d_ca)
            else:
                dist_feat = torch.bmm(h_sub, col_align_dt).view(D, P_d, bsz, d_ca).mean(dim=1).permute(1, 0, 2).reshape(bsz, D * d_ca)

            h_ctrl = m.aligned_ctrl_proj(dist_feat).float()
            ctrl32 = torch.cat([h_ctrl, ctx32_s, p_sub, z_sub], dim=-1)

            if m.use_predictive_residual_backflow:
                pred_x = m.topdown_ctx_pred(dist_feat)
                err_vec = x_s - pred_x
                err_energy = err_vec.float().pow(2).mean(dim=-1).add(1e-8).sqrt()
            else:
                err_vec = None
                err_energy = torch.zeros((bsz,), device=tok_1d.device, dtype=torch.float32)

            with torch.amp.autocast(device_type="cuda", enabled=False):
                if m.use_bt_two_stage_deep_write and tick == 0:
                    raw_hop = torch.zeros_like(p_sub)
                else:
                    assert B_cur is not None
                    q_cur = m._compute_bt_query(q_bt, p_sub, tick, h_ctrl=h_ctrl)
                    raw_hop = torch.matmul(B_cur, q_cur.view(bsz, K_e, D_sub, 1)).squeeze(-1).reshape(bsz, D_sym)
                p_sub = m._compute_bt_hop_update(raw_hop, p_sub, ctrl32)
                z_sub = z_sub - m.charge_step(ctrl32)
                raw_axon = (p_sub.to(dtype=amp_dt) @ ax_T_dt).view(bsz, P, d)
                raw_dist_step = m.district_router(ctrl32)

                if m._active_ti_axon_wake:
                    e_axon = raw_axon.float().view(bsz, D, P_d, d).pow(2).mean(dim=(2, 3)).add(1e-8).sqrt()
                    e_axon_c = e_axon - e_axon.mean(dim=-1, keepdim=True)
                    if raw_dist_step.size(-1) > D:
                        raw_dist_step = torch.cat(
                            [raw_dist_step[:, :D] + m.ti_axon_wake_alpha.float() * e_axon_c, raw_dist_step[:, D:]],
                            dim=-1,
                        )
                    else:
                        raw_dist_step = raw_dist_step + m.ti_axon_wake_alpha.float() * e_axon_c

                ti_reflex_z_step: Optional[torch.Tensor] = None
                if m._active_ti_err_stats:
                    err_z = (
                        (err_energy - m.ti_err_ema_mean.float())
                        / m.ti_err_ema_var.float().clamp(min=1e-4).sqrt()
                    ).clamp(-4.0, 4.0)
                    if m._active_ti_err_ignite:
                        raw_dist_step = raw_dist_step + m.ti_err_ignite_alpha.float() * err_z.unsqueeze(-1)
                    if m._active_ti_reflex:
                        rz_step = m._compute_ti_reflex_pulse(err_z, ti_a_prev_step)
                        if m._active_ti_norm_reflex:
                            ti_reflex_z_step = rz_step
                        else:
                            raw_dist_step = raw_dist_step + float(m.ti_reflex_gain) * rz_step

                ti_flux_z_step: Optional[torch.Tensor] = None
                if m._active_ti_flux_reflex and tick >= 1 and ti_flux_prev_step is not None:
                    ti_flux_z_step = (
                        (ti_flux_prev_step - m.ti_flux_ema_mean.float())
                        / m.ti_flux_ema_var.float().add(1e-4).sqrt()
                    ).clamp(-3.0, 3.0)

                if m.use_threshold_ignition:
                    active_mask, active_gates, ti_a_prev_step, _ = m._compute_threshold_ignition_routing(
                        raw_dist_step,
                        ti_a_prev_step,
                        record_homeo=False,
                        allow_auto_calibrate=False,
                        reflex_z=ti_reflex_z_step,
                        flux_z=ti_flux_z_step,
                    )
                else:
                    dist_scores = m.apply_homeostatic_districts(raw_dist_step)
                    top_vals, top_d = torch.topk(dist_scores, k=cfg.k_active_districts, dim=-1)
                    top_gates = torch.sigmoid(top_vals).to(dtype=amp_dt).float()
                    active_mask = torch.zeros((bsz, D), device=tok_1d.device, dtype=torch.bool)
                    active_mask.scatter_(1, top_d, True)
                    active_gates = torch.zeros((bsz, D), device=tok_1d.device, dtype=torch.float32)
                    active_gates.scatter_(1, top_d, top_gates)

            if m.use_predictive_residual_backflow and err_vec is not None and err_gain_dt is not None:
                l0_re_bwd = (
                    m.ptr_to_l0(torch.cat([p_sub, z_sub], dim=-1).to(dtype=amp_dt))
                    + err_gain_dt * m.err_inject_l0(err_vec)
                ).view(bsz, W, d)
            else:
                l0_re_bwd = m.ptr_to_l0(torch.cat([p_sub, z_sub], dim=-1).to(dtype=amp_dt)).view(bsz, W, d)

            # Sparse Cortical Microcolumn Step
            if self.use_triton:
                active_mask_u8 = active_mask.to(dtype=torch.uint8).contiguous()
                h_sub = self._run_triton_cortical_step(
                    h_sub=h_sub,
                    raw_axon=raw_axon.contiguous(),
                    l0_re_bwd=l0_re_bwd.contiguous(),
                    h_tick0_vres=(h_tick0_vres if tick >= 1 else None),
                    active_mask_u8=active_mask_u8,
                    active_gates=active_gates.contiguous(),
                )
            else:
                h_axon = (axon_gain_dt * raw_axon).permute(1, 0, 2)
                h_in_tick = (
                    (h_sub + vres_col_scale * h_tick0_vres)
                    if (tick >= 1 and h_tick0_vres is not None and vres_col_scale is not None)
                    else h_sub
                )
                h_pre = (h_in_tick + h_axon).clone()
                h_pre[:W].add_(l0_re_bwd.permute(1, 0, 2))
                h_sub = _static_sparse_cortical_step_pytorch(
                    h_pre=h_pre,
                    active_mask=active_mask,
                    active_gates=active_gates,
                    in_nbrs=w["in_nbrs_i64"],
                    norm_w=w["norm_w"],
                    edge_w=w["edge_w_dt"],
                    edge_b=w["edge_b_dt"],
                    gru_w=w["gru_w_dt"],
                    gru_b=w["gru_b_dt"],
                    mlp_norm_w=w["mlp_norm_w"],
                    mlp_gu=w["mlp_gu_dt"],
                    mlp_down=w["mlp_down_dt"],
                    dend_u=w["dend_u_dt"],
                    dend_v=w["dend_v_dt"],
                    dend_gam=w["dend_gam_dt"],
                    n_districts=D,
                )

            # Post-norm + district feature + flux
            h_fin_n = safe_rms_norm_3d(h_sub, w["norm_w"])
            dist_fin_3d = torch.bmm(h_fin_n, col_align_dt).view(D, P_d, bsz, d_ca).mean(dim=1)
            dist_fin = dist_fin_3d.permute(1, 0, 2).reshape(bsz, D * d_ca)
            flux_t: Any = (
                (dist_fin.float() - dist_feat.float()).pow(2).mean(dim=-1).sqrt()
                if (m.flux_halt_drive is not None or m._active_ti_flux_reflex)
                else 0.0
            )
            if m._active_ti_flux_reflex and torch.is_tensor(flux_t):
                ti_flux_prev_step = flux_t
            next_normed_dist = dist_fin

            # Territory readout (1 fused Triton kernel on GPU)
            v_tick, v_grown_opt = self._run_territory_readout(h_fin_n, need_v_grown=use_epistemic_skim)

            # Halting & voltage accumulation (FP32)
            with torch.amp.autocast(device_type="cuda", enabled=False):
                if use_epistemic_skim:
                    if tick == n_ticks - 1:
                        qt = torch.ones_like(rem_p)
                    else:
                        v_eff_s = (sc_cap * torch.tanh(v_tick / sc_cap)) if sc_cap > 0.0 else v_tick
                        lse_s = torch.logsumexp(v_eff_s, dim=-1)
                        t2_vals, t2_idx = torch.topk(v_eff_s, k=2, dim=-1)
                        assert v_grown_opt is not None
                        vg1_s = v_grown_opt.gather(1, t2_idx[:, :1]).squeeze(1)
                        qt = m.compute_epistemic_homeo_qt(
                            lse_s, t2_vals[:, 0], t2_vals[:, 1], vg1_s, err_energy, flux_t, tick
                        )
                else:
                    top2 = torch.topk(v_tick, k=2, dim=-1).values
                    ch_mod = m.charge_halt_proj(z_sub).squeeze(-1)
                    flux_term = (0.25 * F.softplus(m.flux_halt_drive.float()) * flux_t) if m.flux_halt_drive is not None else 0.0
                    if m.use_divisive_prob_halting:
                        lse_det = torch.logsumexp(v_tick, dim=-1)
                        v1_p = torch.exp((top2[:, 0] - lse_det).clamp(max=0.0))
                        v2_p = torch.exp((top2[:, 1] - lse_det).clamp(max=0.0))
                        gap_phys = v1_p - v2_p
                        err_term = 0.16 * F.softplus(m.err_halt_drive) * err_energy if m.use_predictive_residual_backflow else 0.0
                        theta_eff = cfg.halt_theta_min + torch.sigmoid(m.fire_theta) * cfg.halt_theta_span + err_term + flux_term
                        beta = m.fire_beta.clamp(1.2, 10.0)
                        qt_raw = torch.sigmoid(6.0 * beta * (gap_phys - theta_eff) + 0.20 * ch_mod)
                    else:
                        v1_p = torch.tanh(top2[:, 0] / m.e_max_reversal)
                        v2_p = torch.tanh(top2[:, 1] / m.e_max_reversal)
                        gap_phys = v1_p - v2_p
                        err_term = 0.30 * F.softplus(m.err_halt_drive) * err_energy if m.use_predictive_residual_backflow else 0.0
                        theta_eff = torch.sigmoid(m.fire_theta) * 0.55 + err_term + flux_term
                        beta = m.fire_beta.clamp(0.6, 8.0)
                        qt_raw = torch.sigmoid(4.0 * beta * (gap_phys - theta_eff) + 0.25 * ch_mod)
                    qt = torch.ones_like(rem_p) if (tick == n_ticks - 1) else qt_raw

                early_break_step = False
                if self.hard_early_exit_thresh is not None and self.hard_early_exit_thresh > 0.0 and tick < n_ticks - 1:
                    thr_ee = self.hard_early_exit_thresh
                    cum_halt = 1.0 - rem_p * (1.0 - qt)
                    halt_now = (qt >= thr_ee) | (cum_halt >= thr_ee)
                    qt = torch.where(halt_now, torch.ones_like(qt), qt)
                    if self.mode != "cuda_graph" and not (tok_1d.is_cuda and torch.cuda.is_current_stream_capturing()):
                        if bsz == 1:
                            early_break_step = bool(halt_now[0].item())
                        else:
                            early_break_step = bool((rem_p * (1.0 - qt) <= 1.0e-6).all().item())

                ph = rem_p * qt
                volt_s = volt_s + v_tick * ph.unsqueeze(1)
                rem_p = rem_p * (1.0 - qt)
                if m.use_bt_two_stage_deep_write and tick == 0:
                    dist_post0 = (
                        dist_fin
                        if m.use_normed_dist_feat
                        else torch.bmm(h_sub, col_align_dt).view(D, P_d, bsz, d_ca).mean(dim=1).permute(1, 0, 2).reshape(bsz, D * d_ca)
                    )
                    h_ctrl_0 = F.linear(dist_post0, m.aligned_ctrl_proj.weight.to(dtype=dist_post0.dtype)).float()
                    deep_ctx = m._compute_bt_deep_ctx(xc32, h_ctrl_0)
                    gk_eff, bt, ge, dec, v_sub_opt = m._compute_endo_gates_and_v(deep_ctx, s_sub)
                    ge = m._apply_bt_deep_dyn_ge(ge, h_ctrl_0, bsz)
                    k_sub = m._compute_bt_contextual_key(deep_ctx, s_sub)
                    v_sub = v_sub_opt if v_sub_opt is not None else s_sub
                    if bool(getattr(m, "_use_bt_surprise_write", False)):
                        g_bt = m._compute_bt_surprise_gate(hub_read, v_sub, ndim_bt=bt.ndim)
                        bt = bt * g_bt
                    if getattr(m, "bt_memory_mode", "linear") == "deltaproduct_nh2":
                        assert m.dp_k2_proj is not None and m.dp_bt2_gate is not None
                        k2 = m.dp_k2_proj(deep_ctx).view(bsz, K_e, D_sub)
                        bt2 = 1.8 * torch.sigmoid(m.dp_bt2_gate(deep_ctx))
                        B_cur, e_inc, e_flat = deltaproduct_nh2_step(
                            state["B_state"], e_prev, k_sub, k2, gk_eff, bt, bt2, ge, dec, v_sub,
                            keep_b=keep_b if cfg.reset_state_on_eos else None,
                        )
                        _write_state("e_state", e_inc)
                        _write_state("B_state", B_cur)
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
                        _write_state("e_state", e_inc)
                        _write_state("B_state", B_cur)
                        e_flat = F.normalize(e_inc.reshape(bsz, K_e * D_sub), dim=-1, eps=1e-5)
                    p_sub = m._compute_anchor_p_sub(xc32, sym_hub, e_flat, sym_dir)
                    q_bt = p_sub
                if early_break_step and not m.use_inter_tick_cort_mem:
                    break

            # R125 Inter-Tick Cross-Token Cortical Memory
            if (
                m.use_cortical_cross_token_memory
                and m.use_inter_tick_cort_mem
                and (tick < n_ticks - 1)
                and new_cort_slots is not None
                and g_tok_cm is not None
                and lam_p_cm is not None
                and f_cort_cm is not None
                and cort_prev is not None
            ):
                with torch.amp.autocast(device_type="cuda", enabled=False):
                    hk_f = h_sub.float()
                    w_drive = torch.bmm(hk_f, w["cort_mem_write_f"]).permute(1, 0, 2)
                    m_prev_k = cort_prev[:, tick]
                    m_pmd = m_prev_k.permute(1, 0, 2).contiguous()
                    dend_carry = torch.bmm(m_pmd, w["cort_mem_read_f"]).to(dtype=amp_dt)
                    u_cort = ((1.0 - lam_p_cm) * g_tok_cm) * torch.tanh(w_drive)
                    new_cort_slots[:, tick] = f_cort_cm * m_prev_k + u_cort
                h_sub = h_sub + dend_carry
                next_normed_dist = None

        if new_cort_slots is not None:
            _write_state("cort_mem", new_cort_slots)

        if sc_cap > 0.0:
            volt_s = sc_cap * torch.tanh(volt_s / sc_cap)

        return volt_s, state, exp_t_s

    @torch.no_grad()
    def _capture_cuda_graph(self, warmup_steps: int = 3) -> None:
        """Warms up Triton JIT & captures the static-buffer `_forward_step_core` into a `torch.cuda.CUDAGraph`."""
        dev = self.device
        self._static_tok_1d = torch.zeros((self.batch_size,), device=dev, dtype=torch.int64)
        self._static_state = self.init_state(batch_size=self.batch_size)
        self._static_logits = torch.empty((self.batch_size, self.V), device=dev, dtype=torch.float32)
        self._static_exp_ticks = torch.empty((self.batch_size,), device=dev, dtype=torch.float32)

        # Warmup on a side stream (PyTorch recommended CUDA Graph capture protocol)
        s_warm = torch.cuda.Stream(device=dev)
        s_warm.wait_stream(torch.cuda.current_stream(device=dev))
        with torch.cuda.stream(s_warm):
            for _ in range(warmup_steps):
                v_out, _, et_out = self._forward_step_core(self._static_tok_1d, self._static_state, inplace_state=True)
                self._static_logits.copy_(v_out)
                self._static_exp_ticks.copy_(et_out)
        torch.cuda.current_stream(device=dev).wait_stream(s_warm)
        torch.cuda.synchronize(dev)

        # Reset state before capture so initial graph capture sees clean state
        self.reset_state()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            v_out, _, et_out = self._forward_step_core(self._static_tok_1d, self._static_state, inplace_state=True)
            self._static_logits.copy_(v_out)
            self._static_exp_ticks.copy_(et_out)
        torch.cuda.synchronize(dev)
        self._graph = g

        # Reset state to clean zeros after capture replay side-effects
        self.reset_state()

    @torch.no_grad()
    def step(
        self,
        tok_t: torch.Tensor,
        state: Optional[Dict[str, torch.Tensor]] = None,
        clone_outputs: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        """Executes ONE incremental decode step for `tok_t` (`[B]` or `[B, 1]`).

        Returns `(logits [B, V], state, exp_ticks [B])`.
        In `mode="cuda_graph"`, uses the engine's internal static state buffers (call `reset_state()` or
        `load_state(state)` before a new sequence; pass `clone_outputs=True` if you retain logits across steps).
        """
        if tok_t.dim() == 2:
            assert tok_t.size(1) == 1, f"step expects [B] or [B, 1], got {tuple(tok_t.shape)}"
            tok_1d = tok_t[:, 0]
        else:
            tok_1d = tok_t

        if self._legacy_unsupported or int(tok_1d.size(0)) != self.batch_size:
            return self.model.forward_step(
                tok_1d,
                state=state,
                forced_max_ticks=self.max_ticks,
                override_dtype=self.amp_dt,
                hard_early_exit_thresh=self.hard_early_exit_thresh,
            )

        if self.mode == "cuda_graph" and self._graph is not None:
            assert self._static_tok_1d is not None and self._static_state is not None
            assert self._static_logits is not None and self._static_exp_ticks is not None
            if state is not None and state is not self._static_state:
                self.load_state(state)
            self._static_tok_1d.copy_(tok_1d)
            self._graph.replay()
            if clone_outputs:
                return (
                    self._static_logits.clone(),
                    {k: v.clone() for k, v in self._static_state.items()},
                    self._static_exp_ticks.clone(),
                )
            return self._static_logits, self._static_state, self._static_exp_ticks

        if state is None:
            state = self.init_state(batch_size=self.batch_size)
        return self._forward_step_core(tok_1d, state, inplace_state=False)

    @torch.no_grad()
    def generate_greedy(
        self,
        first_tok: torch.Tensor,
        max_new_tokens: int,
        state: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Zero-host-sync greedy generation loop (keeps argmax token on GPU across all `max_new_tokens` steps!).
        `first_tok`: `[B]` int64 (last prompt token). Returns `(generated_tokens [B, max_new_tokens], final_state)`."""
        B = self.batch_size
        out_toks = torch.empty((B, int(max_new_tokens)), device=self.device, dtype=torch.int64)
        cur_tok = first_tok.to(device=self.device, dtype=torch.int64).reshape(B)
        cur_state = state
        for step_i in range(int(max_new_tokens)):
            logits, cur_state, _ = self.step(cur_tok, state=cur_state, clone_outputs=False)
            next_tok = logits.argmax(dim=-1)
            out_toks[:, step_i].copy_(next_tok)
            cur_tok = next_tok
        assert cur_state is not None
        return out_toks, cur_state
