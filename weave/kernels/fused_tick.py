r"""Pillar 7: Super-Fused Full-Tick Engine, Safe-FP8 3D BMM & Compiled Pre-Cortical/Halting Graphs (`weave/kernels/fused_tick.py`)."""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from weave.weave_fast_learner import hub_sparse_threshold_weights
from weave.kernels.common import (
    HAS_TRITON,
    _TritonGatePackFn,
    _get_route_side_resources,
    _get_wy_masks,
    _is_pre_ampere,
    apply_so2_phase_rotor,
    build_csr_out_adjacency,
    tl,
    triton,
)
from weave.kernels.cortical_step import _R117ExactCorticalStepWithNormFn
from weave.kernels.precortical_norm import _TritonSafeRMSNormToPMDFn
from weave.kernels.r148_ragged import (
    can_use_r148_ragged,
    get_r148_mode,
    run_r148_phase1_backward,
    run_r148_phase1_forward,
    run_r148_phase2_backward,
    run_r148_phase2_forward,
    set_r148_mode,
)
if HAS_TRITON:
    from weave.kernels.cortical_step import (
        _fused_3nbr_msg_and_map_fwd_kernel,
        _fused_dend_cat_bwd_kernel,
        _fused_dend_cat_fwd_kernel,
        _fused_gru_saferms_bwd_kernel,
        _fused_gru_saferms_fwd_kernel,
        _fused_swiglu_2d_bwd_kernel,
        _fused_swiglu_2d_fwd_kernel,
    )
    from weave.kernels.precortical_norm import (
        _TritonAxonPrepFn,
        _fused_add_l0_norm_fwd_kernel,
        _fused_axon_bwd_dp_kernel,
        _fused_axon_l0_norm_fwd_kernel,
        _wsum_add_upto8_fwd_kernel,
        _wsum_upto8_dph_only_bwd_kernel,
        fused_axon_bwd_dgain_scale,
    )


# ==============================================================================
# PILLAR 7 (V5): Full-Tick Super-Fusion (`AxonL0Norm + Cortical + PostNorm + NextDist`)
# Kills: 4x 671 MB `dhn`, 4x 671 MB `dh_fresh`, 3x 671 MB `go_c`, 4x `dist_feat` HBM,
#        `_disjoint_write_bwd_active`, `dma_cat.add_`, `dhns_cat.add_`, `dhns_cat.baddbmm_`,
#        `drl` eager softmax bwd, `hm` saved tensor (-1.0 GB VRAM), and `dl0.clone()`!
# ==============================================================================
if HAS_TRITON:
    @triton.jit
    def _fused_3nbr_dm_drl_bwd_kernel(
        dma_cat_ptr, dm_ap_in_ptr, hn_ptr, rp_ptr, in_nbrs_ptr, tok_idx_ptr, counts_ptr,
        drl_out_ptr,
        M_rows, M_cap, P_d: tl.constexpr, d: tl.constexpr,
        BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        """Fuses `dma_cat += dm_ap_in` (in-place on active slots only!) + 3-nbr `drp` + softmax `drl` bwd in ONE pass!"""
        p = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        mask_s = offs_s < M_cap
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < d

        dist_id = p // P_d
        cnt = tl.load(counts_ptr + dist_id).to(tl.int64)
        drl_base = (p * M_cap + offs_s) * 3
        if pid_s * BLOCK_S >= cnt:
            z = tl.zeros([BLOCK_S], dtype=drl_out_ptr.dtype.element_ty)
            tl.store(drl_out_ptr + drl_base + 0, z, mask=mask_s)
            tl.store(drl_out_ptr + drl_base + 1, z, mask=mask_s)
            tl.store(drl_out_ptr + drl_base + 2, z, mask=mask_s)
            return

        active_s = offs_s < cnt
        in_m = active_s[:, None] & mask_d[None, :]
        pad_off = (p * M_cap + offs_s[:, None]) * d + offs_d[None, :]

        dma_a = tl.load(dma_cat_ptr + pad_off, mask=in_m, other=0.0).to(tl.float32)
        dma_b = tl.load(dm_ap_in_ptr + pad_off, mask=in_m, other=0.0).to(tl.float32)
        dma = dma_a + dma_b
        tl.store(dma_cat_ptr + pad_off, dma.to(dma_cat_ptr.dtype.element_ty), mask=in_m)

        tok = tl.load(tok_idx_ptr + dist_id * M_cap + offs_s, mask=active_s, other=0).to(tl.int64)
        n0 = tl.load(in_nbrs_ptr + p * 3 + 0).to(tl.int64)
        n1 = tl.load(in_nbrs_ptr + p * 3 + 1).to(tl.int64)
        n2 = tl.load(in_nbrs_ptr + p * 3 + 2).to(tl.int64)

        v0 = tl.load(hn_ptr + (n0 * M_rows + tok[:, None]) * d + offs_d[None, :], mask=in_m, other=0.0).to(tl.float32)
        v1 = tl.load(hn_ptr + (n1 * M_rows + tok[:, None]) * d + offs_d[None, :], mask=in_m, other=0.0).to(tl.float32)
        v2 = tl.load(hn_ptr + (n2 * M_rows + tok[:, None]) * d + offs_d[None, :], mask=in_m, other=0.0).to(tl.float32)

        drp0 = tl.sum(dma * v0, axis=1)
        drp1 = tl.sum(dma * v1, axis=1)
        drp2 = tl.sum(dma * v2, axis=1)

        r0 = tl.load(rp_ptr + drl_base + 0, mask=active_s, other=0.0).to(tl.float32)
        r1 = tl.load(rp_ptr + drl_base + 1, mask=active_s, other=0.0).to(tl.float32)
        r2 = tl.load(rp_ptr + drl_base + 2, mask=active_s, other=0.0).to(tl.float32)
        dot_r = r0 * drp0 + r1 * drp1 + r2 * drp2

        drl0 = tl.where(active_s, r0 * (drp0 - dot_r), 0.0)
        drl1 = tl.where(active_s, r1 * (drp1 - dot_r), 0.0)
        drl2 = tl.where(active_s, r2 * (drp2 - dot_r), 0.0)

        tl.store(drl_out_ptr + drl_base + 0, drl0.to(drl_out_ptr.dtype.element_ty), mask=mask_s)
        tl.store(drl_out_ptr + drl_base + 1, drl1.to(drl_out_ptr.dtype.element_ty), mask=mask_s)
        tl.store(drl_out_ptr + drl_base + 2, drl2.to(drl_out_ptr.dtype.element_ty), mask=mask_s)

    @triton.jit
    def _disjoint_write_norm_dist_fwd_kernel(
        h_base_ptr, hm_ptr, mlp_ptr, gp_ptr, nw_ptr, ca_ptr, slot_of_dm_ptr,
        out_h_ptr, out_pmd_ptr, rstd_out_ptr, dist3d_out_ptr,
        M_rows, M_cap, P_d: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_M: tl.constexpr, EMIT_DIST: tl.constexpr, USE_IEEE: tl.constexpr = False,
        GP_IS_DIST: tl.constexpr = False, DIST_ON_NORM: tl.constexpr = False,
        D_CA: tl.constexpr = 16,
    ):
        """Fuses Disjoint Overwrite + Post-NormToPMD + Next-Tick `dist_3d = out_h @ col_align` in ONE pass!"""
        p = tl.program_id(0).to(tl.int64)
        offs_m = (tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        mask_m = offs_m < M_rows
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        dist_id = p // P_d
        s = tl.load(slot_of_dm_ptr + dist_id * M_rows + offs_m, mask=mask_m, other=-1).to(tl.int64)
        act = mask_m & (s >= 0)
        inact = mask_m & (s < 0)
        s_c = tl.where(act, s, 0)

        base_off = (p * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :]
        pad_off = (p * M_cap + s_c[:, None]) * D_COL + offs_d[None, :]

        hv = tl.load(h_base_ptr + base_off, mask=inact[:, None], other=0.0).to(tl.float32)
        hm_v = tl.load(hm_ptr + pad_off, mask=act[:, None], other=0.0).to(tl.float32)
        mlp_v = tl.load(mlp_ptr + pad_off, mask=act[:, None], other=0.0).to(tl.float32)
        gp_row = dist_id if GP_IS_DIST else p
        gp_v = tl.load(gp_ptr + gp_row * M_cap + s_c, mask=act, other=0.0).to(tl.float32)[:, None]

        val = tl.where(act[:, None], hm_v + gp_v * mlp_v, hv)
        val_dt = val.to(out_h_ptr.dtype.element_ty)
        tl.store(out_h_ptr + base_off, val_dt, mask=mask_m[:, None])

        ms = tl.sum(val * val, axis=1) / D_COL
        rstd = tl.rsqrt(0.05 + ms)
        tl.store(rstd_out_ptr + p * M_rows + offs_m, rstd, mask=mask_m)
        nw = tl.load(nw_ptr + p * D_COL + offs_d).to(tl.float32)
        y_n = (val * rstd[:, None]) * nw[None, :]
        y_dt = y_n.to(out_pmd_ptr.dtype.element_ty)
        y_T = tl.trans(y_dt)
        pmd_off = (p * D_COL + offs_d[:, None]) * M_rows + offs_m[None, :]
        tl.store(out_pmd_ptr + pmd_off, y_T, mask=mask_m[None, :])

        if EMIT_DIST:
            offs_k = tl.arange(0, D_CA).to(tl.int64)
            ca = tl.load(ca_ptr + (p * D_COL + offs_d[:, None]) * D_CA + offs_k[None, :])
            d_src = y_dt if DIST_ON_NORM else val_dt
            d3 = tl.dot(d_src, ca, input_precision="ieee") if USE_IEEE else tl.dot(d_src, ca)
            tl.store(dist3d_out_ptr + (p * M_rows + offs_m[:, None]) * D_CA + offs_k[None, :], d3.to(dist3d_out_ptr.dtype.element_ty), mask=mask_m[:, None])

    @triton.jit
    def _disjoint_write_norm_wsum_n_fwd_kernel(
        h_base_ptr, hm_ptr, mlp_ptr, gp_ptr, nw_ptr, slot_of_dm_ptr,
        h0_pmd_ptr, h1_pmd_ptr, h2_pmd_ptr, h3_pmd_ptr,
        h4_pmd_ptr, h5_pmd_ptr, h6_pmd_ptr, h7_pmd_ptr,
        ph_prev_mat_ptr, ph_last_ptr,
        out_h_ptr, out_h_agg_ptr, rstd_out_ptr,
        M_rows, M_cap, P_d: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_M: tl.constexpr, N_PREV: tl.constexpr, GP_IS_DIST: tl.constexpr = False,
    ):
        """Generalized Final-Tick Fused Disjoint Overwrite + Post-Norm + Wsum-N `H_agg`:
        Computes `y_{T-1}` in registers and fuses `H_agg = ph_{T-1}*y_{T-1} + sum_{k=0}^{N_PREV-1} ph_k*h_k`
        directly (`1 <= N_PREV <= 8` in one pass; overflow `> 8` accumulated in FP32)!
        Eliminates `h_pmd_{T-1}` allocation AND standalone multi-tick wsum kernel for ALL `T`!"""
        p = tl.program_id(0).to(tl.int64)
        offs_m = (tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        mask_m = offs_m < M_rows
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        dist_id = p // P_d
        s = tl.load(slot_of_dm_ptr + dist_id * M_rows + offs_m, mask=mask_m, other=-1).to(tl.int64)
        act = mask_m & (s >= 0)
        inact = mask_m & (s < 0)
        s_c = tl.where(act, s, 0)

        base_off = (p * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :]
        pad_off = (p * M_cap + s_c[:, None]) * D_COL + offs_d[None, :]

        hv = tl.load(h_base_ptr + base_off, mask=inact[:, None], other=0.0).to(tl.float32)
        hm_v = tl.load(hm_ptr + pad_off, mask=act[:, None], other=0.0).to(tl.float32)
        mlp_v = tl.load(mlp_ptr + pad_off, mask=act[:, None], other=0.0).to(tl.float32)
        gp_row = dist_id if GP_IS_DIST else p
        gp_v = tl.load(gp_ptr + gp_row * M_cap + s_c, mask=act, other=0.0).to(tl.float32)[:, None]

        val = tl.where(act[:, None], hm_v + gp_v * mlp_v, hv)
        tl.store(out_h_ptr + base_off, val.to(out_h_ptr.dtype.element_ty), mask=mask_m[:, None])

        ms = tl.sum(val * val, axis=1) / D_COL
        rstd = tl.rsqrt(0.05 + ms)
        tl.store(rstd_out_ptr + p * M_rows + offs_m, rstd, mask=mask_m)
        nw = tl.load(nw_ptr + p * D_COL + offs_d).to(tl.float32)
        y_last_T = tl.trans((val * rstd[:, None]) * nw[None, :])

        p_last = tl.load(ph_last_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)[None, :]
        pmd_off = (p * D_COL + offs_d[:, None]) * M_rows + offs_m[None, :]
        acc = p_last * y_last_T

        p0 = tl.load(ph_prev_mat_ptr + 0 * M_rows + offs_m, mask=mask_m, other=0.0).to(tl.float32)[None, :]
        acc += p0 * tl.load(h0_pmd_ptr + pmd_off, mask=mask_m[None, :], other=0.0).to(tl.float32)
        if N_PREV >= 2:
            p1 = tl.load(ph_prev_mat_ptr + 1 * M_rows + offs_m, mask=mask_m, other=0.0).to(tl.float32)[None, :]
            acc += p1 * tl.load(h1_pmd_ptr + pmd_off, mask=mask_m[None, :], other=0.0).to(tl.float32)
        if N_PREV >= 3:
            p2 = tl.load(ph_prev_mat_ptr + 2 * M_rows + offs_m, mask=mask_m, other=0.0).to(tl.float32)[None, :]
            acc += p2 * tl.load(h2_pmd_ptr + pmd_off, mask=mask_m[None, :], other=0.0).to(tl.float32)
        if N_PREV >= 4:
            p3 = tl.load(ph_prev_mat_ptr + 3 * M_rows + offs_m, mask=mask_m, other=0.0).to(tl.float32)[None, :]
            acc += p3 * tl.load(h3_pmd_ptr + pmd_off, mask=mask_m[None, :], other=0.0).to(tl.float32)
        if N_PREV >= 5:
            p4 = tl.load(ph_prev_mat_ptr + 4 * M_rows + offs_m, mask=mask_m, other=0.0).to(tl.float32)[None, :]
            acc += p4 * tl.load(h4_pmd_ptr + pmd_off, mask=mask_m[None, :], other=0.0).to(tl.float32)
        if N_PREV >= 6:
            p5 = tl.load(ph_prev_mat_ptr + 5 * M_rows + offs_m, mask=mask_m, other=0.0).to(tl.float32)[None, :]
            acc += p5 * tl.load(h5_pmd_ptr + pmd_off, mask=mask_m[None, :], other=0.0).to(tl.float32)
        if N_PREV >= 7:
            p6 = tl.load(ph_prev_mat_ptr + 6 * M_rows + offs_m, mask=mask_m, other=0.0).to(tl.float32)[None, :]
            acc += p6 * tl.load(h6_pmd_ptr + pmd_off, mask=mask_m[None, :], other=0.0).to(tl.float32)
        if N_PREV >= 8:
            p7 = tl.load(ph_prev_mat_ptr + 7 * M_rows + offs_m, mask=mask_m, other=0.0).to(tl.float32)[None, :]
            acc += p7 * tl.load(h7_pmd_ptr + pmd_off, mask=mask_m[None, :], other=0.0).to(tl.float32)
        tl.store(out_h_agg_ptr + pmd_off, acc.to(out_h_agg_ptr.dtype.element_ty), mask=mask_m[None, :])

    @triton.jit
    def _fused_postnorm_dist_disjoint_bwd_kernel(
        out_h_ptr, nw_ptr, rstd_ptr, dy_pmd_ptr, dh_in_ptr,
        dd_next_ptr, ca_ptr, mlp_ptr, gp_ptr, slot_of_dm_ptr, counts_ptr,
        ph_ptr,
        go_inact_ptr, dhm_out_ptr, dmlp_out_ptr, dgp_mlp_out_ptr,
        dnw_part_ptr, dcol_part_ptr, dph_part_ptr,
        M_rows, M_cap, P_d: tl.constexpr, N_SPLITS: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_M: tl.constexpr, HAS_DH_IN: tl.constexpr, HAS_DIST: tl.constexpr,
        USE_IEEE: tl.constexpr = False,
        USE_PH_SCALE: tl.constexpr = False, COMPUTE_DPH: tl.constexpr = False,
        GP_IS_DIST: tl.constexpr = False, DD_IS_MD16: tl.constexpr = False, D_dist: tl.constexpr = 16,
        DIST_ON_NORM: tl.constexpr = False, D_CA: tl.constexpr = 16,
    ):
        """V5/V8 SUPER-KERNEL 1:
        Fuses Post-SafeRMSNormToPMD bwd (with optional Zero-Write-dH `dy = dH_agg * ph_t` & free `dph_3`!)
        + Next-Tick `dist_feat` bwd (`go += dd @ ca.T` AND `dcol = out_h.T @ dd`)
        + Disjoint Active Gather (`dhm, dmlp_out, dgp_mlp`) + Inactive `go_inact` Store + `dmlp_out` Pad-Zeroing!
        Grid = `(P, N_SPLITS)` -> ZERO atomics, 100% deterministic, ZERO 671 MB `go_c` active write!"""
        p = tl.program_id(0).to(tl.int64)
        pid_sp = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        dist_id = p // P_d

        nw = tl.load(nw_ptr + p * D_COL + offs_d).to(tl.float32)
        dnw_acc = tl.zeros([D_COL], dtype=tl.float32)

        HOIST_CA: tl.constexpr = (D_COL * D_CA < 16384)
        if HAS_DIST:
            offs_k = tl.arange(0, D_CA).to(tl.int64)
            if HOIST_CA:
                ca = tl.load(ca_ptr + (p * D_COL + offs_d[:, None]) * D_CA + offs_k[None, :])
                ca_T = tl.trans(ca)
            dcol_acc = tl.zeros([D_COL, D_CA], dtype=tl.float32)

        n_m_tiles = (M_rows + BLOCK_M - 1) // BLOCK_M
        tiles_per_sp = (n_m_tiles + N_SPLITS - 1) // N_SPLITS
        t_start = pid_sp * tiles_per_sp
        t_end = tl.minimum(n_m_tiles, t_start + tiles_per_sp)

        for t_idx in range(t_start, t_end):
            offs_m = t_idx * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            mm = offs_m < M_rows
            h_off = (p * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :]

            dy_off = (p * D_COL + offs_d[:, None]) * M_rows + offs_m[None, :]
            g_T = tl.load(dy_pmd_ptr + dy_off, mask=mm[None, :], other=0.0).to(tl.float32)
            g = tl.trans(g_T)
            if USE_PH_SCALE:
                ph_v = tl.load(ph_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)
                dy = g * ph_v[:, None]
            else:
                dy = g

            x_dt = tl.load(out_h_ptr + h_off, mask=mm[:, None], other=0.0)
            x = x_dt.to(tl.float32)
            rstd = tl.load(rstd_ptr + p * M_rows + offs_m, mask=mm, other=0.0).to(tl.float32)

            x_norm = x * rstd[:, None]
            if COMPUTE_DPH:
                tl.store(dph_part_ptr + p * M_rows + offs_m, tl.sum(g * (x_norm * nw[None, :]), axis=1), mask=mm)

            if HAS_DIST:
                if DD_IS_MD16:
                    dd_raw = tl.load(dd_next_ptr + (offs_m[:, None] * D_dist + dist_id) * D_CA + offs_k[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
                    dd = (dd_raw * (1.0 / P_d)).to(x_dt.dtype)
                else:
                    dd = tl.load(dd_next_ptr + (p * M_rows + offs_m[:, None]) * D_CA + offs_k[None, :], mask=mm[:, None], other=0.0)
                if DIST_ON_NORM:
                    y_dt = (x_norm * nw[None, :]).to(x_dt.dtype)
                    if HOIST_CA:
                        dy += tl.dot(dd, ca_T, input_precision="ieee") if USE_IEEE else tl.dot(dd, ca_T)
                    else:
                        ca_cur = tl.load(ca_ptr + (p * D_COL + offs_d[:, None]) * D_CA + offs_k[None, :])
                        dy += tl.dot(dd, tl.trans(ca_cur), input_precision="ieee") if USE_IEEE else tl.dot(dd, tl.trans(ca_cur))
                    dcol_acc += tl.dot(tl.trans(y_dt), dd, input_precision="ieee") if USE_IEEE else tl.dot(tl.trans(y_dt), dd)

            dnw_acc += tl.sum(dy * x_norm, axis=0)
            dyw = dy * nw[None, :]
            dot = tl.sum(dyw * x, axis=1)
            coeff = (rstd * rstd * rstd / D_COL) * dot
            go = dyw * rstd[:, None] - x * coeff[:, None]

            if HAS_DH_IN:
                go += tl.load(dh_in_ptr + h_off, mask=mm[:, None], other=0.0).to(tl.float32)

            if HAS_DIST and (not DIST_ON_NORM):
                if HOIST_CA:
                    go += tl.dot(dd, ca_T, input_precision="ieee") if USE_IEEE else tl.dot(dd, ca_T)
                else:
                    ca_cur = tl.load(ca_ptr + (p * D_COL + offs_d[:, None]) * D_CA + offs_k[None, :])
                    go += tl.dot(dd, tl.trans(ca_cur), input_precision="ieee") if USE_IEEE else tl.dot(dd, tl.trans(ca_cur))
                dcol_acc += tl.dot(tl.trans(x_dt), dd, input_precision="ieee") if USE_IEEE else tl.dot(tl.trans(x_dt), dd)

            s = tl.load(slot_of_dm_ptr + dist_id * M_rows + offs_m, mask=mm, other=-1).to(tl.int64)
            act = mm & (s >= 0)
            inact = mm & (s < 0)
            s_c = tl.where(act, s, 0)

            tl.store(go_inact_ptr + h_off, go.to(go_inact_ptr.dtype.element_ty), mask=inact[:, None])

            pad_off = (p * M_cap + s_c[:, None]) * D_COL + offs_d[None, :]
            mlp_v = tl.load(mlp_ptr + pad_off, mask=act[:, None], other=0.0).to(tl.float32)
            gp_row = dist_id if GP_IS_DIST else p
            gp_v = tl.load(gp_ptr + gp_row * M_cap + s_c, mask=act, other=0.0).to(tl.float32)[:, None]

            tl.store(dhm_out_ptr + pad_off, go.to(dhm_out_ptr.dtype.element_ty), mask=act[:, None])
            tl.store(dmlp_out_ptr + pad_off, (go * gp_v).to(dmlp_out_ptr.dtype.element_ty), mask=act[:, None])
            tl.store(dgp_mlp_out_ptr + p * M_cap + s_c, tl.sum(go * mlp_v, axis=1), mask=act)

        tl.store(dnw_part_ptr + (p * N_SPLITS + pid_sp) * D_COL + offs_d, dnw_acc)
        if HAS_DIST:
            dcol_off = ((p * N_SPLITS + pid_sp) * D_COL + offs_d[:, None]) * D_CA + offs_k[None, :]
            tl.store(dcol_part_ptr + dcol_off, dcol_acc)

        # Zero padded slots of `dmlp_out[p, cnt..M_cap)` across N_SPLITS so `bmm(sw.T, dmlp_out)` is 100% NaN-safe!
        cnt = tl.load(counts_ptr + dist_id).to(tl.int64)
        n_pad = M_cap - cnt
        if n_pad > 0:
            pad_tiles = (n_pad + BLOCK_M - 1) // BLOCK_M
            pt_per_sp = (pad_tiles + N_SPLITS - 1) // N_SPLITS
            pt_start = pid_sp * pt_per_sp
            pt_end = tl.minimum(pad_tiles, pt_start + pt_per_sp)
            z_pad = tl.zeros([BLOCK_M, D_COL], dtype=dmlp_out_ptr.dtype.element_ty)
            for pt in range(pt_start, pt_end):
                offs_s = cnt + pt * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
                ms_p = offs_s < M_cap
                tl.store(dmlp_out_ptr + (p * M_cap + offs_s[:, None]) * D_COL + offs_d[None, :], z_pad, mask=ms_p[:, None])

    @triton.jit
    def _top2_sparse_saferms_bwd_kernel(
        out_h_ptr, nw_ptr, rstd_ptr, mlp_ptr, gp_ptr, slot_of_dm_ptr,
        idx1_ptr, db1_ptr, idx2_ptr, db2_ptr, ter_ptr, wt_ptr,
        go_inact_ptr, dhm_out_ptr, dmlp_out_ptr, dgp_mlp_out_ptr, dnw_f32_ptr,
        M_rows, M_cap, P_d: tl.constexpr, D_COL: tl.constexpr, K_SLOTS: tl.constexpr,
        GP_IS_DIST: tl.constexpr = False,
    ):
        """V8 Exact Linear Sparse Top-2 SafeRMSNorm Backward:
        Exploits exact linearity of `SafeRMSNorm` bwd in `dy = dH_agg*ph + top2_sparse`!
        Grid = `(M_rows,)`: 1 block per token `m` -> ZERO races on `go_inact/dhm/dmlp_out/dgp_mlp`!
        Touches only 16 sparse coords/token (0.078% density = 67 MB vs 2.68 GB dense `dh_0..3`!)."""
        m = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)

        i1 = tl.load(idx1_ptr + m).to(tl.int64)
        g1 = tl.load(db1_ptr + m).to(tl.float32)
        i2 = tl.load(idx2_ptr + m).to(tl.int64)
        g2 = tl.load(db2_ptr + m).to(tl.float32)

        for pair_idx in tl.static_range(0, 2):
            vid = i1 if pair_idx == 0 else i2
            gv = g1 if pair_idx == 0 else g2
            if gv != 0.0:
                for ks in tl.static_range(0, K_SLOTS):
                    cid = tl.load(ter_ptr + vid * K_SLOTS + ks).to(tl.int64)
                    wk = tl.load(wt_ptr + vid * K_SLOTS + ks).to(tl.float32)
                    dy_s = gv * wk
                    p = cid // D_COL
                    j = cid - p * D_COL
                    rstd = tl.load(rstd_ptr + p * M_rows + m).to(tl.float32)
                    h_base = (p * M_rows + m) * D_COL
                    x_vec = tl.load(out_h_ptr + h_base + offs_d).to(tl.float32)
                    x_j = tl.load(out_h_ptr + h_base + j).to(tl.float32)
                    nw_j = tl.load(nw_ptr + p * D_COL + j).to(tl.float32)

                    tl.atomic_add(dnw_f32_ptr + cid, dy_s * x_j * rstd)

                    dyw_s = dy_s * nw_j
                    coeff = (rstd * rstd * rstd / D_COL) * (dyw_s * x_j)
                    dgo = tl.where(offs_d == j, dyw_s * rstd, 0.0) - x_vec * coeff

                    dist_id = p // P_d
                    s = tl.load(slot_of_dm_ptr + dist_id * M_rows + m).to(tl.int64)
                    if s < 0:
                        prev = tl.load(go_inact_ptr + h_base + offs_d).to(tl.float32)
                        tl.store(go_inact_ptr + h_base + offs_d, (prev + dgo).to(go_inact_ptr.dtype.element_ty))
                    else:
                        pad_base = (p * M_cap + s) * D_COL
                        prev_hm = tl.load(dhm_out_ptr + pad_base + offs_d).to(tl.float32)
                        tl.store(dhm_out_ptr + pad_base + offs_d, (prev_hm + dgo).to(dhm_out_ptr.dtype.element_ty))
                        gp_row = dist_id if GP_IS_DIST else p
                        gp_v = tl.load(gp_ptr + gp_row * M_cap + s).to(tl.float32)
                        prev_mlp = tl.load(dmlp_out_ptr + pad_base + offs_d).to(tl.float32)
                        tl.store(dmlp_out_ptr + pad_base + offs_d, (prev_mlp + dgo * gp_v).to(dmlp_out_ptr.dtype.element_ty))
                        mlp_vec = tl.load(mlp_ptr + pad_base + offs_d).to(tl.float32)
                        prev_dgp = tl.load(dgp_mlp_out_ptr + p * M_cap + s).to(tl.float32)
                        tl.store(dgp_mlp_out_ptr + p * M_cap + s, prev_dgp + tl.sum(dgo * mlp_vec, axis=0))

    @triton.jit
    def _r117_route_tile_count_kernel(
        top_d_ptr, tile_counts_ptr, slot_dm_ptr,
        M_rows, n_tiles, D_dist: tl.constexpr, BLOCK_D: tl.constexpr,
        K_ACT: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        """V8 Direction-D Fused Routing Pass 1:
        Computes per-tile district counts & local slots directly from `top_d [M, K_ACT]`!
        Eliminates `is_act_i32`, `scatter_`, `sum`, `cumsum`, `where`, `full_like`!"""
        pid_t = tl.program_id(0).to(tl.int64)
        offs_m = pid_t * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mm = offs_m < M_rows
        offs_d = tl.arange(0, BLOCK_D).to(tl.int32)
        md = offs_d < D_dist

        act = tl.zeros([BLOCK_D, BLOCK_M], dtype=tl.int32)
        for k in tl.static_range(0, K_ACT):
            td_k = tl.load(top_d_ptr + offs_m * K_ACT + k, mask=mm, other=-1).to(tl.int32)
            hit = mm[None, :] & (td_k[None, :] == offs_d[:, None])
            act = tl.where(hit, 1, act)

        tc = tl.sum(act, axis=1)
        tl.store(tile_counts_ptr + offs_d.to(tl.int64) * n_tiles + pid_t, tc, mask=md)

        loc_s = tl.cumsum(act, axis=1) - 1
        slot_val = tl.where(act == 1, loc_s, -1)
        tl.store(slot_dm_ptr + offs_d.to(tl.int64)[:, None] * M_rows + offs_m[None, :], slot_val, mask=md[:, None] & mm[None, :])

    @triton.jit
    def _r117_route_prefix_max_kernel(
        tile_counts_ptr, tile_offsets_ptr, counts_ptr, max_c_ptr,
        n_tiles, D_dist: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_T: tl.constexpr,
    ):
        """V8 Direction-D Fused Routing Pass 2 (1-block, ~5 us):
        Prefix-sums tile counts -> `tile_offsets`, `counts`, and `max_c` on GPU for async side-stream DtoH!"""
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        offs_t = tl.arange(0, BLOCK_T).to(tl.int64)
        md = offs_d < D_dist
        mt = offs_t < n_tiles
        m2 = md[:, None] & mt[None, :]

        tc = tl.load(tile_counts_ptr + offs_d[:, None] * n_tiles + offs_t[None, :], mask=m2, other=0)
        cs = tl.cumsum(tc, axis=1)
        offs = cs - tc
        tl.store(tile_offsets_ptr + offs_d[:, None] * n_tiles + offs_t[None, :], offs, mask=m2)

        cnts = tl.sum(tc, axis=1)
        tl.store(counts_ptr + offs_d, cnts, mask=md)
        mc = tl.max(tl.where(md, cnts, 0), axis=0)
        tl.store(max_c_ptr, mc)

    @triton.jit
    def _r117_route_finalize_pack_kernel(
        tile_offsets_ptr, slot_dm_ptr, top_d_ptr, top_gates_ptr,
        tok_idx_ptr, gate_pack_ptr,
        M_rows, M_cap, n_tiles, K_ACT: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        """V8 Direction-D Fused Routing Pass 3:
        Finalizes global `slot_of_dm`, scatters `tok_idx_2d` AND packs `gate_pack` in ONE fused kernel!"""
        d = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        offs_m = pid_t * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mm = offs_m < M_rows

        base_off = tl.load(tile_offsets_ptr + d * n_tiles + pid_t).to(tl.int32)
        loc_s = tl.load(slot_dm_ptr + d * M_rows + offs_m, mask=mm, other=-1)
        act = mm & (loc_s >= 0)
        glob_s = tl.where(act, base_off + loc_s, -1)
        tl.store(slot_dm_ptr + d * M_rows + offs_m, glob_s, mask=mm)

        s64 = tl.where(act, glob_s.to(tl.int64), 0)
        tl.store(tok_idx_ptr + d * M_cap + s64, offs_m.to(tl.int32), mask=act)

        g_val = tl.zeros([BLOCK_M], dtype=tl.float32)
        d32 = d.to(tl.int32)
        for k in tl.static_range(0, K_ACT):
            td_k = tl.load(top_d_ptr + offs_m * K_ACT + k, mask=act, other=-1).to(tl.int32)
            tg_k = tl.load(top_gates_ptr + offs_m * K_ACT + k, mask=act, other=0.0).to(tl.float32)
            g_val = tl.where(td_k == d32, tg_k, g_val)
        tl.store(gate_pack_ptr + d * M_cap + s64, g_val.to(gate_pack_ptr.dtype.element_ty), mask=act)

    @triton.jit
    def _r117_route_gate_bwd_kernel(
        dgp_d_ptr, top_d_ptr, slot_dm_ptr, dtop_gates_ptr,
        M_rows, M_cap, K_ACT: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mm = offs_m < M_rows
        for k in tl.static_range(0, K_ACT):
            dk = tl.load(top_d_ptr + offs_m * K_ACT + k, mask=mm, other=-1).to(tl.int64)
            valid_d = mm & (dk >= 0)
            dk_c = tl.where(valid_d, dk, 0)
            sk = tl.load(slot_dm_ptr + dk_c * M_rows + offs_m, mask=valid_d, other=-1).to(tl.int64)
            act = valid_d & (sk >= 0)
            s_c = tl.where(act, sk, 0)
            val = tl.load(dgp_d_ptr + dk_c * M_cap + s_c, mask=act, other=0.0)
            tl.store(dtop_gates_ptr + offs_m * K_ACT + k, val.to(dtop_gates_ptr.dtype.element_ty), mask=mm)

    @triton.jit
    def _r117_pack_h_hn_router_fwd_kernel(
        h_pre_ptr, hn_ptr, ew_ptr, eb_ptr, tok_idx_ptr, counts_ptr,
        h_self_ptr, hn_self_ptr, rp_out_ptr,
        M_rows, M_cap, P_d: tl.constexpr, D_COL: tl.constexpr, BLOCK_S: tl.constexpr,
    ):
        """V6 Fused Pack + Edge-Router + 3-Way Softmax with pad-tile early exit!
        Eliminates `bmm(hn_self, edge_w)` + `+ edge_b` + `F.softmax` + `h_self` pad writes!"""
        p = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        ms = offs_s < M_cap
        pad_off = (p * M_cap + offs_s[:, None]) * D_COL + offs_d[None, :]

        dist_id = p // P_d
        cnt = tl.load(counts_ptr + dist_id).to(tl.int64)
        if pid_s * BLOCK_S >= cnt:
            # Zero-store ONLY `hn_self` (for `dedge_w = bmm(hn_self.T, drl)` NaN-safety)!
            z = tl.zeros([BLOCK_S, D_COL], dtype=hn_self_ptr.dtype.element_ty)
            tl.store(hn_self_ptr + pad_off, z, mask=ms[:, None])
            return

        act = offs_s < cnt
        tok = tl.load(tok_idx_ptr + dist_id * M_cap + offs_s, mask=act, other=0).to(tl.int64)
        in_off = (p * M_rows + tok[:, None]) * D_COL + offs_d[None, :]
        hs = tl.load(h_pre_ptr + in_off, mask=act[:, None], other=0.0)
        hns = tl.load(hn_ptr + in_off, mask=act[:, None], other=0.0)
        tl.store(h_self_ptr + pad_off, hs, mask=act[:, None])
        tl.store(hn_self_ptr + pad_off, hns, mask=ms[:, None])

        hns_f = hns.to(tl.float32)
        ew_base = p * (D_COL * 3) + offs_d * 3
        ew0 = tl.load(ew_ptr + ew_base + 0).to(tl.float32)[None, :]
        ew1 = tl.load(ew_ptr + ew_base + 1).to(tl.float32)[None, :]
        ew2 = tl.load(ew_ptr + ew_base + 2).to(tl.float32)[None, :]
        eb0 = tl.load(eb_ptr + p * 3 + 0).to(tl.float32)
        eb1 = tl.load(eb_ptr + p * 3 + 1).to(tl.float32)
        eb2 = tl.load(eb_ptr + p * 3 + 2).to(tl.float32)

        r0 = tl.sum(hns_f * ew0, axis=1) + eb0
        r1 = tl.sum(hns_f * ew1, axis=1) + eb1
        r2 = tl.sum(hns_f * ew2, axis=1) + eb2
        rm = tl.maximum(r0, tl.maximum(r1, r2))
        e0 = tl.exp(r0 - rm)
        e1 = tl.exp(r1 - rm)
        e2 = tl.exp(r2 - rm)
        inv = 1.0 / (e0 + e1 + e2)

        rp_base = (p * M_cap + offs_s) * 3
        tl.store(rp_out_ptr + rp_base + 0, (e0 * inv).to(rp_out_ptr.dtype.element_ty), mask=act)
        tl.store(rp_out_ptr + rp_base + 1, (e1 * inv).to(rp_out_ptr.dtype.element_ty), mask=act)
        tl.store(rp_out_ptr + rp_base + 2, (e2 * inv).to(rp_out_ptr.dtype.element_ty), mask=act)

    @triton.jit
    def _fused_3nbr_msg_and_aplat_fwd_kernel(
        hn_ptr, hn_self_ptr, in_nbrs_ptr, rp_ptr, du_ptr, tok_idx_ptr, counts_ptr,
        msg_out_ptr, aplat_out_ptr,
        M_rows, M_cap, P_d: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_S: tl.constexpr, USE_IEEE: tl.constexpr = False,
        DEND_R: tl.constexpr = 16,
    ):
        """V6 Zero-Materialization Dendritic Forward #1:
        Computes `msg_agg` AND `ap_lat = (msg_agg + 0.5 * hn_self) @ dend_u` directly in registers!
        Eliminates `m_ap_in` (4x 244 MB = 976 MB VRAM!) AND `bmm(m_ap_in, dend_u)`!"""
        p = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        offs_k = tl.arange(0, DEND_R).to(tl.int64)
        ms = offs_s < M_cap

        dist_id = p // P_d
        cnt = tl.load(counts_ptr + dist_id).to(tl.int64)
        if pid_s * BLOCK_S >= cnt:
            return

        act = offs_s < cnt
        tok = tl.load(tok_idx_ptr + dist_id * M_cap + offs_s, mask=act, other=0).to(tl.int64)
        n0 = tl.load(in_nbrs_ptr + p * 3 + 0).to(tl.int64)
        n1 = tl.load(in_nbrs_ptr + p * 3 + 1).to(tl.int64)
        n2 = tl.load(in_nbrs_ptr + p * 3 + 2).to(tl.int64)

        rp_base = (p * M_cap + offs_s) * 3
        w0 = tl.load(rp_ptr + rp_base + 0, mask=act, other=0.0).to(tl.float32)[:, None]
        w1 = tl.load(rp_ptr + rp_base + 1, mask=act, other=0.0).to(tl.float32)[:, None]
        w2 = tl.load(rp_ptr + rp_base + 2, mask=act, other=0.0).to(tl.float32)[:, None]

        pad_off = (p * M_cap + offs_s[:, None]) * D_COL + offs_d[None, :]
        v0 = tl.load(hn_ptr + (n0 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
        v1 = tl.load(hn_ptr + (n1 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
        v2 = tl.load(hn_ptr + (n2 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
        hns = tl.load(hn_self_ptr + pad_off, mask=act[:, None], other=0.0).to(tl.float32)

        msg = w0 * v0 + w1 * v1 + w2 * v2
        tl.store(msg_out_ptr + pad_off, msg.to(msg_out_ptr.dtype.element_ty), mask=act[:, None])

        m_ap_dt = (msg + 0.5 * hns).to(aplat_out_ptr.dtype.element_ty)
        du = tl.load(du_ptr + (p * D_COL + offs_d[:, None]) * DEND_R + offs_k[None, :])
        ap_lat = tl.dot(m_ap_dt, du, input_precision="ieee") if USE_IEEE else tl.dot(m_ap_dt, du)
        tl.store(aplat_out_ptr + (p * M_cap + offs_s[:, None]) * DEND_R + offs_k[None, :], ap_lat.to(aplat_out_ptr.dtype.element_ty), mask=act[:, None])

    @triton.jit
    def _fused_dend_cat_k16_fwd_kernel(
        hns_ptr, ma_ptr, aplat_ptr, dv_ptr, gam_ptr, counts_ptr, gru_in_ptr,
        M_cap, P_d: tl.constexpr, D_COL: tl.constexpr, BLOCK_S: tl.constexpr,
        USE_IEEE: tl.constexpr = False, DEND_R: tl.constexpr = 16,
    ):
        """V6 Zero-Materialization Dendritic Forward #2:
        Computes `g_pre = ap_lat @ dend_v` directly in registers!
        Eliminates `g_pre` (4x 244 MB = 976 MB VRAM!) AND `bmm(ap_lat, dend_v)`!"""
        p = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        ms = offs_s < M_cap
        out_base = (p * M_cap + offs_s[:, None]) * (2 * D_COL) + offs_d[None, :]

        cnt = tl.load(counts_ptr + (p // P_d)).to(tl.int64)
        if pid_s * BLOCK_S >= cnt:
            z = tl.zeros([BLOCK_S, D_COL], dtype=gru_in_ptr.dtype.element_ty)
            tl.store(gru_in_ptr + out_base, z, mask=ms[:, None])
            tl.store(gru_in_ptr + out_base + D_COL, z, mask=ms[:, None])
            return

        act = offs_s < cnt
        off_d = (p * M_cap + offs_s[:, None]) * D_COL + offs_d[None, :]
        offs_k = tl.arange(0, DEND_R).to(tl.int64)
        ap = tl.load(aplat_ptr + (p * M_cap + offs_s[:, None]) * DEND_R + offs_k[None, :], mask=act[:, None], other=0.0)
        dv = tl.load(dv_ptr + (p * DEND_R + offs_k[:, None]) * D_COL + offs_d[None, :])
        gp = tl.dot(ap, dv, input_precision="ieee") if USE_IEEE else tl.dot(ap, dv)

        hns = tl.load(hns_ptr + off_d, mask=act[:, None], other=0.0)
        ma = tl.load(ma_ptr + off_d, mask=act[:, None], other=0.0).to(tl.float32)
        gam_raw = tl.load(gam_ptr + p * D_COL + offs_d).to(tl.float32)

        t_gam = 2.0 * gam_raw
        eg = tl.exp(tl.minimum(tl.maximum(t_gam, -30.0), 30.0))
        gam = ((eg - 1.0) / (eg + 1.0))[None, :]

        t_gp = 2.0 * gp
        ep = tl.exp(tl.minimum(tl.maximum(t_gp, -30.0), 30.0))
        g_ap = (ep - 1.0) / (ep + 1.0)

        ma_d = tl.where(act[:, None], ma + gam * (ma * g_ap), 0.0)
        tl.store(gru_in_ptr + out_base, hns, mask=ms[:, None])
        tl.store(gru_in_ptr + out_base + D_COL, ma_d.to(gru_in_ptr.dtype.element_ty), mask=ms[:, None])

    @triton.jit
    def _fused_dend_cat_k16_bwd_kernel(
        ma_ptr, aplat_ptr, dv_ptr, gam_ptr, dgru_in_ptr, counts_ptr,
        dhns_out_ptr, dma_out_ptr, daplat_out_ptr, dgam_part_ptr, ddv_part_ptr,
        M_cap, N_SPLITS: tl.constexpr, P_d: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_S: tl.constexpr, USE_IEEE: tl.constexpr = False,
        DEND_R: tl.constexpr = 16,
    ):
        """V6 Zero-Materialization Dendritic Backward #1:
        Recomputes `g_pre = ap_lat @ dv`, computes `dap_lat = dgpre @ dv.T` AND `ddv_part = sum(ap_lat.T @ dgpre)`!
        Eliminates `dgpre` (4x 244 MB!) + `bmm(ap_lat.T, dgpre)` + `bmm(dgpre, dend_v.T)`!"""
        p = tl.program_id(0).to(tl.int64)
        pid_sp = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        offs_k = tl.arange(0, DEND_R).to(tl.int64)

        cnt = tl.load(counts_ptr + (p // P_d)).to(tl.int64)
        n_act_tiles = (cnt + BLOCK_S - 1) // BLOCK_S
        tiles_per_sp = (n_act_tiles + N_SPLITS - 1) // N_SPLITS
        t_start = pid_sp * tiles_per_sp
        t_end = tl.minimum(n_act_tiles, t_start + tiles_per_sp)

        dv = tl.load(dv_ptr + (p * DEND_R + offs_k[:, None]) * D_COL + offs_d[None, :])
        dv_T = tl.trans(dv)
        gam_raw = tl.load(gam_ptr + p * D_COL + offs_d).to(tl.float32)
        t_gam = 2.0 * gam_raw
        eg = tl.exp(tl.minimum(tl.maximum(t_gam, -30.0), 30.0))
        gam = (eg - 1.0) / (eg + 1.0)
        one_m_gam2 = 1.0 - gam * gam

        dgam_acc = tl.zeros([D_COL], dtype=tl.float32)
        ddv_acc = tl.zeros([DEND_R, D_COL], dtype=tl.float32)

        for t_idx in range(t_start, t_end):
            offs_s = t_idx * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
            act = offs_s < cnt
            off_d = (p * M_cap + offs_s[:, None]) * D_COL + offs_d[None, :]
            in_base = (p * M_cap + offs_s[:, None]) * (2 * D_COL) + offs_d[None, :]

            ap = tl.load(aplat_ptr + (p * M_cap + offs_s[:, None]) * DEND_R + offs_k[None, :], mask=act[:, None], other=0.0)
            gp = tl.dot(ap, dv, input_precision="ieee") if USE_IEEE else tl.dot(ap, dv)

            dhns = tl.load(dgru_in_ptr + in_base, mask=act[:, None], other=0.0)
            dmad = tl.load(dgru_in_ptr + in_base + D_COL, mask=act[:, None], other=0.0).to(tl.float32)
            ma = tl.load(ma_ptr + off_d, mask=act[:, None], other=0.0).to(tl.float32)

            t_gp = 2.0 * gp
            ep = tl.exp(tl.minimum(tl.maximum(t_gp, -30.0), 30.0))
            g_ap = (ep - 1.0) / (ep + 1.0)

            dma = tl.where(act[:, None], dmad * (1.0 + gam[None, :] * g_ap), 0.0)
            dgpre = tl.where(act[:, None], dmad * (gam[None, :] * ma) * (1.0 - g_ap * g_ap), 0.0)
            dgpre_dt = dgpre.to(daplat_out_ptr.dtype.element_ty)

            dgam_acc += tl.sum(tl.where(act[:, None], dmad * (ma * g_ap), 0.0), axis=0)
            dap = tl.dot(dgpre_dt, dv_T, input_precision="ieee") if USE_IEEE else tl.dot(dgpre_dt, dv_T)
            ddv_acc += tl.dot(tl.trans(ap), dgpre_dt, input_precision="ieee") if USE_IEEE else tl.dot(tl.trans(ap), dgpre_dt)

            tl.store(dhns_out_ptr + off_d, dhns, mask=act[:, None])
            tl.store(dma_out_ptr + off_d, dma.to(dma_out_ptr.dtype.element_ty), mask=act[:, None])
            tl.store(daplat_out_ptr + (p * M_cap + offs_s[:, None]) * DEND_R + offs_k[None, :], dap.to(daplat_out_ptr.dtype.element_ty), mask=act[:, None])

        tl.store(dgam_part_ptr + (p * N_SPLITS + pid_sp) * D_COL + offs_d, dgam_acc * one_m_gam2)
        tl.store(ddv_part_ptr + ((p * N_SPLITS + pid_sp) * DEND_R + offs_k[:, None]) * D_COL + offs_d[None, :], ddv_acc)

    @triton.jit
    def _fused_3nbr_dm_drl_k16_bwd_kernel(
        dma_cat_ptr, dhns_cat_ptr, msg_agg_ptr, hn_self_ptr, daplat_ptr, du_ptr,
        hn_ptr, rp_ptr, in_nbrs_ptr, tok_idx_ptr, counts_ptr,
        drl_out_ptr, ddu_part_ptr, dew_part_ptr, deb_part_ptr,
        M_rows, M_cap, N_SPLITS: tl.constexpr, P_d: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_S: tl.constexpr, USE_IEEE: tl.constexpr = False,
        DEND_R: tl.constexpr = 16,
    ):
        """V6/V9 Zero-Materialization Dendritic Backward #2:
        Computes `dm_ap_in = dap_lat @ du.T` in registers, accumulates `ddu_part = sum(m_ap_in.T @ dap_lat)`,
        updates `dma_cat += dm_ap_in` AND `dhns_cat += 0.5 * dm_ap_in` in-place, computes `drp -> drl`,
        AND V9-fuses `dedge_w = sum(hn_self.T @ drl)` + `dedge_b = sum(drl)` right in registers!
        Eliminates `4x bmm(hn_self.T, drl)` + `4x drl.sum(dim=1)` + `4x 120 MB` `hn_self` HBM reads!"""
        p = tl.program_id(0).to(tl.int64)
        pid_sp = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        offs_k = tl.arange(0, DEND_R).to(tl.int64)

        dist_id = p // P_d
        cnt = tl.load(counts_ptr + dist_id).to(tl.int64)
        n_act_tiles = (cnt + BLOCK_S - 1) // BLOCK_S
        tiles_per_sp = (n_act_tiles + N_SPLITS - 1) // N_SPLITS
        t_start = pid_sp * tiles_per_sp
        t_end = tl.minimum(n_act_tiles, t_start + tiles_per_sp)

        du = tl.load(du_ptr + (p * D_COL + offs_d[:, None]) * DEND_R + offs_k[None, :])
        du_T = tl.trans(du)
        ddu_acc = tl.zeros([D_COL, DEND_R], dtype=tl.float32)
        dew0_acc = tl.zeros([D_COL], dtype=tl.float32)
        dew1_acc = tl.zeros([D_COL], dtype=tl.float32)
        dew2_acc = tl.zeros([D_COL], dtype=tl.float32)
        deb0_acc = 0.0
        deb1_acc = 0.0
        deb2_acc = 0.0

        n0 = tl.load(in_nbrs_ptr + p * 3 + 0).to(tl.int64)
        n1 = tl.load(in_nbrs_ptr + p * 3 + 1).to(tl.int64)
        n2 = tl.load(in_nbrs_ptr + p * 3 + 2).to(tl.int64)

        for t_idx in range(t_start, t_end):
            offs_s = t_idx * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
            act = offs_s < cnt
            pad_off = (p * M_cap + offs_s[:, None]) * D_COL + offs_d[None, :]

            dap = tl.load(daplat_ptr + (p * M_cap + offs_s[:, None]) * DEND_R + offs_k[None, :], mask=act[:, None], other=0.0)
            dm_ap = tl.dot(dap, du_T, input_precision="ieee") if USE_IEEE else tl.dot(dap, du_T)

            msg = tl.load(msg_agg_ptr + pad_off, mask=act[:, None], other=0.0).to(tl.float32)
            hns = tl.load(hn_self_ptr + pad_off, mask=act[:, None], other=0.0).to(tl.float32)
            m_ap_dt = tl.where(act[:, None], msg + 0.5 * hns, 0.0).to(daplat_ptr.dtype.element_ty)
            ddu_acc += tl.dot(tl.trans(m_ap_dt), dap, input_precision="ieee") if USE_IEEE else tl.dot(tl.trans(m_ap_dt), dap)

            dhns_old = tl.load(dhns_cat_ptr + pad_off, mask=act[:, None], other=0.0).to(tl.float32)
            tl.store(dhns_cat_ptr + pad_off, (dhns_old + 0.5 * dm_ap).to(dhns_cat_ptr.dtype.element_ty), mask=act[:, None])

            dma_old = tl.load(dma_cat_ptr + pad_off, mask=act[:, None], other=0.0).to(tl.float32)
            dma = dma_old + dm_ap
            tl.store(dma_cat_ptr + pad_off, dma.to(dma_cat_ptr.dtype.element_ty), mask=act[:, None])

            tok = tl.load(tok_idx_ptr + dist_id * M_cap + offs_s, mask=act, other=0).to(tl.int64)
            v0 = tl.load(hn_ptr + (n0 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
            v1 = tl.load(hn_ptr + (n1 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
            v2 = tl.load(hn_ptr + (n2 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)

            drp0 = tl.sum(dma * v0, axis=1)
            drp1 = tl.sum(dma * v1, axis=1)
            drp2 = tl.sum(dma * v2, axis=1)

            drl_base = (p * M_cap + offs_s) * 3
            r0 = tl.load(rp_ptr + drl_base + 0, mask=act, other=0.0).to(tl.float32)
            r1 = tl.load(rp_ptr + drl_base + 1, mask=act, other=0.0).to(tl.float32)
            r2 = tl.load(rp_ptr + drl_base + 2, mask=act, other=0.0).to(tl.float32)
            dot_r = r0 * drp0 + r1 * drp1 + r2 * drp2

            drl0 = tl.where(act, r0 * (drp0 - dot_r), 0.0)
            drl1 = tl.where(act, r1 * (drp1 - dot_r), 0.0)
            drl2 = tl.where(act, r2 * (drp2 - dot_r), 0.0)
            tl.store(drl_out_ptr + drl_base + 0, drl0.to(drl_out_ptr.dtype.element_ty), mask=act)
            tl.store(drl_out_ptr + drl_base + 1, drl1.to(drl_out_ptr.dtype.element_ty), mask=act)
            tl.store(drl_out_ptr + drl_base + 2, drl2.to(drl_out_ptr.dtype.element_ty), mask=act)

            dew0_acc += tl.sum(hns * drl0[:, None], axis=0)
            dew1_acc += tl.sum(hns * drl1[:, None], axis=0)
            dew2_acc += tl.sum(hns * drl2[:, None], axis=0)
            deb0_acc += tl.sum(drl0, axis=0)
            deb1_acc += tl.sum(drl1, axis=0)
            deb2_acc += tl.sum(drl2, axis=0)

        tl.store(ddu_part_ptr + ((p * N_SPLITS + pid_sp) * D_COL + offs_d[:, None]) * DEND_R + offs_k[None, :], ddu_acc)
        dew_base = ((p * N_SPLITS + pid_sp) * D_COL + offs_d) * 3
        tl.store(dew_part_ptr + dew_base + 0, dew0_acc)
        tl.store(dew_part_ptr + dew_base + 1, dew1_acc)
        tl.store(dew_part_ptr + dew_base + 2, dew2_acc)
        deb_base = (p * N_SPLITS + pid_sp) * 3
        tl.store(deb_part_ptr + deb_base + 0, deb0_acc)
        tl.store(deb_part_ptr + deb_base + 1, deb1_acc)
        tl.store(deb_part_ptr + deb_base + 2, deb2_acc)

    @triton.jit
    def _fused_3nbr_dend_gruin_k16_fwd_kernel(
        hn_ptr, hn_self_ptr, in_nbrs_ptr, rp_ptr, du_ptr, dv_ptr, gam_ptr, tok_idx_ptr, counts_ptr,
        msg_out_ptr, aplat_out_ptr, gru_in_ptr,
        M_rows, M_cap, P_d: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_S: tl.constexpr, USE_IEEE: tl.constexpr = False,
        DEND_R: tl.constexpr = 16,
    ):
        """V10 Mega-Fused Dendritic Forward:
        Fuses `3-nbr msg_agg + ap_lat = (msg + 0.5*hns) @ du + gp = ap_lat @ dv + ma_d + gru_in = [hns, ma_d]`
        into ONE single kernel! Eliminates 4x `hn_self`, 4x `msg_agg`, and 4x `ap_lat` redundant HBM reads (-2.04 GB on G4!)."""
        p = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        offs_k = tl.arange(0, DEND_R).to(tl.int64)
        ms = offs_s < M_cap
        out_base = (p * M_cap + offs_s[:, None]) * (2 * D_COL) + offs_d[None, :]

        dist_id = p // P_d
        cnt = tl.load(counts_ptr + dist_id).to(tl.int64)
        if pid_s * BLOCK_S >= cnt:
            z = tl.zeros([BLOCK_S, D_COL], dtype=gru_in_ptr.dtype.element_ty)
            tl.store(gru_in_ptr + out_base, z, mask=ms[:, None])
            tl.store(gru_in_ptr + out_base + D_COL, z, mask=ms[:, None])
            return

        act = offs_s < cnt
        tok = tl.load(tok_idx_ptr + dist_id * M_cap + offs_s, mask=act, other=0).to(tl.int64)
        n0 = tl.load(in_nbrs_ptr + p * 3 + 0).to(tl.int64)
        n1 = tl.load(in_nbrs_ptr + p * 3 + 1).to(tl.int64)
        n2 = tl.load(in_nbrs_ptr + p * 3 + 2).to(tl.int64)

        rp_base = (p * M_cap + offs_s) * 3
        w0 = tl.load(rp_ptr + rp_base + 0, mask=act, other=0.0).to(tl.float32)[:, None]
        w1 = tl.load(rp_ptr + rp_base + 1, mask=act, other=0.0).to(tl.float32)[:, None]
        w2 = tl.load(rp_ptr + rp_base + 2, mask=act, other=0.0).to(tl.float32)[:, None]

        pad_off = (p * M_cap + offs_s[:, None]) * D_COL + offs_d[None, :]
        v0 = tl.load(hn_ptr + (n0 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
        v1 = tl.load(hn_ptr + (n1 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
        v2 = tl.load(hn_ptr + (n2 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
        hns_dt = tl.load(hn_self_ptr + pad_off, mask=act[:, None], other=0.0)
        hns = hns_dt.to(tl.float32)

        msg = w0 * v0 + w1 * v1 + w2 * v2
        tl.store(msg_out_ptr + pad_off, msg.to(msg_out_ptr.dtype.element_ty), mask=act[:, None])

        m_ap_dt = (msg + 0.5 * hns).to(aplat_out_ptr.dtype.element_ty)
        du = tl.load(du_ptr + (p * D_COL + offs_d[:, None]) * DEND_R + offs_k[None, :])
        ap_lat = tl.dot(m_ap_dt, du, input_precision="ieee") if USE_IEEE else tl.dot(m_ap_dt, du)
        ap_dt = ap_lat.to(aplat_out_ptr.dtype.element_ty)
        tl.store(aplat_out_ptr + (p * M_cap + offs_s[:, None]) * DEND_R + offs_k[None, :], ap_dt, mask=act[:, None])

        dv = tl.load(dv_ptr + (p * DEND_R + offs_k[:, None]) * D_COL + offs_d[None, :])
        gp = tl.dot(ap_dt, dv, input_precision="ieee") if USE_IEEE else tl.dot(ap_dt, dv)

        gam_raw = tl.load(gam_ptr + p * D_COL + offs_d).to(tl.float32)
        t_gam = 2.0 * gam_raw
        eg = tl.exp(tl.minimum(tl.maximum(t_gam, -30.0), 30.0))
        gam = ((eg - 1.0) / (eg + 1.0))[None, :]

        t_gp = 2.0 * gp
        ep = tl.exp(tl.minimum(tl.maximum(t_gp, -30.0), 30.0))
        g_ap = (ep - 1.0) / (ep + 1.0)

        ma_d = tl.where(act[:, None], msg + gam * (msg * g_ap), 0.0)
        tl.store(gru_in_ptr + out_base, tl.where(act[:, None], hns_dt, 0.0), mask=ms[:, None])
        tl.store(gru_in_ptr + out_base + D_COL, ma_d.to(gru_in_ptr.dtype.element_ty), mask=ms[:, None])

    @triton.jit
    def _fused_dend_3nbr_edge_k16_bwd_kernel(
        msg_agg_ptr, hn_self_ptr, aplat_ptr, du_ptr, dv_ptr, gam_ptr, dgru_in_ptr,
        hn_ptr, rp_ptr, in_nbrs_ptr, tok_idx_ptr, counts_ptr,
        dhns_out_ptr, dma_out_ptr, drl_out_ptr,
        dgam_part_ptr, ddv_part_ptr, ddu_part_ptr, dew_part_ptr, deb_part_ptr,
        M_rows, M_cap, N_SPLITS: tl.constexpr, P_d: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_S: tl.constexpr, USE_IEEE: tl.constexpr = False,
        DEND_R: tl.constexpr = 16,
    ):
        """V10 Mega-Fused Dendritic + 3-Nbr + Edge-Router Backward:
        Merges `_fused_dend_cat_k16_bwd_kernel` + `_fused_3nbr_dm_drl_k16_bwd_kernel` into ONE pass!
        Eliminates `dap_lat`, intermediate `dhns_cat`/`dma_cat` HBM round-trips, and second `msg_agg` read (-4.92 GB on G4!)."""
        p = tl.program_id(0).to(tl.int64)
        pid_sp = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        offs_k = tl.arange(0, DEND_R).to(tl.int64)

        dist_id = p // P_d
        cnt = tl.load(counts_ptr + dist_id).to(tl.int64)
        n_act_tiles = (cnt + BLOCK_S - 1) // BLOCK_S
        tiles_per_sp = (n_act_tiles + N_SPLITS - 1) // N_SPLITS
        t_start = pid_sp * tiles_per_sp
        t_end = tl.minimum(n_act_tiles, t_start + tiles_per_sp)

        dv = tl.load(dv_ptr + (p * DEND_R + offs_k[:, None]) * D_COL + offs_d[None, :])
        dv_T = tl.trans(dv)
        du = tl.load(du_ptr + (p * D_COL + offs_d[:, None]) * DEND_R + offs_k[None, :])
        du_T = tl.trans(du)

        gam_raw = tl.load(gam_ptr + p * D_COL + offs_d).to(tl.float32)
        t_gam = 2.0 * gam_raw
        eg = tl.exp(tl.minimum(tl.maximum(t_gam, -30.0), 30.0))
        gam = (eg - 1.0) / (eg + 1.0)
        one_m_gam2 = 1.0 - gam * gam

        dgam_acc = tl.zeros([D_COL], dtype=tl.float32)
        ddv_acc = tl.zeros([DEND_R, D_COL], dtype=tl.float32)
        ddu_acc = tl.zeros([D_COL, DEND_R], dtype=tl.float32)
        dew0_acc = tl.zeros([D_COL], dtype=tl.float32)
        dew1_acc = tl.zeros([D_COL], dtype=tl.float32)
        dew2_acc = tl.zeros([D_COL], dtype=tl.float32)
        deb0_acc = 0.0
        deb1_acc = 0.0
        deb2_acc = 0.0

        n0 = tl.load(in_nbrs_ptr + p * 3 + 0).to(tl.int64)
        n1 = tl.load(in_nbrs_ptr + p * 3 + 1).to(tl.int64)
        n2 = tl.load(in_nbrs_ptr + p * 3 + 2).to(tl.int64)
        dt_ty = aplat_ptr.dtype.element_ty

        for t_idx in range(t_start, t_end):
            offs_s = t_idx * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
            act = offs_s < cnt
            pad_off = (p * M_cap + offs_s[:, None]) * D_COL + offs_d[None, :]
            in_base = (p * M_cap + offs_s[:, None]) * (2 * D_COL) + offs_d[None, :]

            ap = tl.load(aplat_ptr + (p * M_cap + offs_s[:, None]) * DEND_R + offs_k[None, :], mask=act[:, None], other=0.0)
            gp = tl.dot(ap, dv, input_precision="ieee") if USE_IEEE else tl.dot(ap, dv)

            dhns_0 = tl.load(dgru_in_ptr + in_base, mask=act[:, None], other=0.0).to(tl.float32)
            dmad = tl.load(dgru_in_ptr + in_base + D_COL, mask=act[:, None], other=0.0).to(tl.float32)
            ma = tl.load(msg_agg_ptr + pad_off, mask=act[:, None], other=0.0).to(tl.float32)

            t_gp = 2.0 * gp
            ep = tl.exp(tl.minimum(tl.maximum(t_gp, -30.0), 30.0))
            g_ap = (ep - 1.0) / (ep + 1.0)

            dma_0 = tl.where(act[:, None], dmad * (1.0 + gam[None, :] * g_ap), 0.0)
            dgpre = tl.where(act[:, None], dmad * (gam[None, :] * ma) * (1.0 - g_ap * g_ap), 0.0)
            dgpre_dt = dgpre.to(dt_ty)

            dgam_acc += tl.sum(tl.where(act[:, None], dmad * (ma * g_ap), 0.0), axis=0)
            dap = (tl.dot(dgpre_dt, dv_T, input_precision="ieee") if USE_IEEE else tl.dot(dgpre_dt, dv_T)).to(dt_ty)
            ddv_acc += tl.dot(tl.trans(ap), dgpre_dt, input_precision="ieee") if USE_IEEE else tl.dot(tl.trans(ap), dgpre_dt)

            dm_ap = tl.dot(dap, du_T, input_precision="ieee") if USE_IEEE else tl.dot(dap, du_T)
            hns = tl.load(hn_self_ptr + pad_off, mask=act[:, None], other=0.0).to(tl.float32)
            m_ap_dt = tl.where(act[:, None], ma + 0.5 * hns, 0.0).to(dt_ty)
            ddu_acc += tl.dot(tl.trans(m_ap_dt), dap, input_precision="ieee") if USE_IEEE else tl.dot(tl.trans(m_ap_dt), dap)

            dhns_fin = dhns_0 + 0.5 * dm_ap
            dma_fin = dma_0 + dm_ap
            tl.store(dhns_out_ptr + pad_off, dhns_fin.to(dhns_out_ptr.dtype.element_ty), mask=act[:, None])
            tl.store(dma_out_ptr + pad_off, dma_fin.to(dma_out_ptr.dtype.element_ty), mask=act[:, None])

            tok = tl.load(tok_idx_ptr + dist_id * M_cap + offs_s, mask=act, other=0).to(tl.int64)
            v0 = tl.load(hn_ptr + (n0 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
            v1 = tl.load(hn_ptr + (n1 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
            v2 = tl.load(hn_ptr + (n2 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)

            drp0 = tl.sum(dma_fin * v0, axis=1)
            drp1 = tl.sum(dma_fin * v1, axis=1)
            drp2 = tl.sum(dma_fin * v2, axis=1)

            drl_base = (p * M_cap + offs_s) * 3
            r0 = tl.load(rp_ptr + drl_base + 0, mask=act, other=0.0).to(tl.float32)
            r1 = tl.load(rp_ptr + drl_base + 1, mask=act, other=0.0).to(tl.float32)
            r2 = tl.load(rp_ptr + drl_base + 2, mask=act, other=0.0).to(tl.float32)
            dot_r = r0 * drp0 + r1 * drp1 + r2 * drp2

            drl0 = tl.where(act, r0 * (drp0 - dot_r), 0.0)
            drl1 = tl.where(act, r1 * (drp1 - dot_r), 0.0)
            drl2 = tl.where(act, r2 * (drp2 - dot_r), 0.0)
            tl.store(drl_out_ptr + drl_base + 0, drl0.to(drl_out_ptr.dtype.element_ty), mask=act)
            tl.store(drl_out_ptr + drl_base + 1, drl1.to(drl_out_ptr.dtype.element_ty), mask=act)
            tl.store(drl_out_ptr + drl_base + 2, drl2.to(drl_out_ptr.dtype.element_ty), mask=act)

            dew0_acc += tl.sum(hns * drl0[:, None], axis=0)
            dew1_acc += tl.sum(hns * drl1[:, None], axis=0)
            dew2_acc += tl.sum(hns * drl2[:, None], axis=0)
            deb0_acc += tl.sum(drl0, axis=0)
            deb1_acc += tl.sum(drl1, axis=0)
            deb2_acc += tl.sum(drl2, axis=0)

        tl.store(dgam_part_ptr + (p * N_SPLITS + pid_sp) * D_COL + offs_d, dgam_acc * one_m_gam2)
        tl.store(ddv_part_ptr + ((p * N_SPLITS + pid_sp) * DEND_R + offs_k[:, None]) * D_COL + offs_d[None, :], ddv_acc)
        tl.store(ddu_part_ptr + ((p * N_SPLITS + pid_sp) * D_COL + offs_d[:, None]) * DEND_R + offs_k[None, :], ddu_acc)
        dew_base = ((p * N_SPLITS + pid_sp) * D_COL + offs_d) * 3
        tl.store(dew_part_ptr + dew_base + 0, dew0_acc)
        tl.store(dew_part_ptr + dew_base + 1, dew1_acc)
        tl.store(dew_part_ptr + dew_base + 2, dew2_acc)
        deb_base = (p * N_SPLITS + pid_sp) * 3
        tl.store(deb_part_ptr + deb_base + 0, deb0_acc)
        tl.store(deb_part_ptr + deb_base + 1, deb1_acc)
        tl.store(deb_part_ptr + deb_base + 2, deb2_acc)

    @triton.jit
    def _fused_csr_disjoint_norm_bwd_kernel(
        dhns_cat_ptr, dm_ap_in_ptr, drl_ptr, edge_w_ptr,
        dma_cat_ptr, rp_ptr, out_row_ptr, out_dst_ptr, out_slot_ptr, slot_of_dm_ptr,
        dhs_ptr, go_inact_ptr, h_pre_ptr, nw_ptr, rstd_pre_ptr,
        dh_tot_out_ptr, dl0_out_ptr, dnw_part_ptr,
        M_rows, M_cap, n_m_tiles, W_l0: tl.constexpr, P_d: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_M: tl.constexpr, HAS_DM_AP: tl.constexpr = False,
        L0_IS_MWD: tl.constexpr = False,
    ):
        """V5/V6 SUPER-KERNEL 2:
        Combines 5 passes into ONE single HBM sweep (with `HAS_DM_AP=False`, skips `dm_ap_in` HBM read!):
          1. `dhns_tot = dhns_cat + drl @ edge_w.T`
          2. CSR rich-club `dhn` gather (ZERO 671 MB `dhn` buffer!)
          3. Disjoint `dh_fresh` (ZERO 671 MB `dh_fresh` buffer!)
          4. Pre-SafeRMSNorm backward + `dh_fresh` add -> `dh_tot`
          5. Direct `dl0` store for `p < W_l0` (ZERO `dl0.clone()`!)"""
        p = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mm = offs_m < M_rows
        offs_d = tl.arange(0, D_COL).to(tl.int64)

        dist_p = p // P_d
        s_self = tl.load(slot_of_dm_ptr + dist_p * M_rows + offs_m, mask=mm, other=-1).to(tl.int64)
        act_self = mm & (s_self >= 0)
        inact_self = mm & (s_self < 0)
        s_c = tl.where(act_self, s_self, 0)
        pad_off_self = (p * M_cap + s_c[:, None]) * D_COL + offs_d[None, :]

        # 1. Self active contribution to `dhn`: `dhns_cat (+ 0.5*dm_ap_in) + drl @ edge_w.T`
        dhns_v = tl.load(dhns_cat_ptr + pad_off_self, mask=act_self[:, None], other=0.0).to(tl.float32)
        if HAS_DM_AP:
            dhns_v = dhns_v + 0.5 * tl.load(dm_ap_in_ptr + pad_off_self, mask=act_self[:, None], other=0.0).to(tl.float32)
        ew_base = p * (D_COL * 3) + offs_d * 3
        ew0 = tl.load(edge_w_ptr + ew_base + 0).to(tl.float32)[None, :]
        ew1 = tl.load(edge_w_ptr + ew_base + 1).to(tl.float32)[None, :]
        ew2 = tl.load(edge_w_ptr + ew_base + 2).to(tl.float32)[None, :]
        drl_base = (p * M_cap + s_c) * 3
        dr0 = tl.load(drl_ptr + drl_base + 0, mask=act_self, other=0.0).to(tl.float32)[:, None]
        dr1 = tl.load(drl_ptr + drl_base + 1, mask=act_self, other=0.0).to(tl.float32)[:, None]
        dr2 = tl.load(drl_ptr + drl_base + 2, mask=act_self, other=0.0).to(tl.float32)[:, None]

        dhn_acc = tl.where(act_self[:, None], dhns_v + dr0 * ew0 + dr1 * ew1 + dr2 * ew2, 0.0)

        # 2. CSR rich-club outgoing edges contribution to `dhn`
        e_start = tl.load(out_row_ptr + p).to(tl.int64)
        e_end = tl.load(out_row_ptr + p + 1).to(tl.int64)
        for e in range(e_start, e_end):
            dst = tl.load(out_dst_ptr + e).to(tl.int64)
            slot = tl.load(out_slot_ptr + e).to(tl.int64)
            sd = tl.load(slot_of_dm_ptr + (dst // P_d) * M_rows + offs_m, mask=mm, other=-1).to(tl.int64)
            act_d = mm & (sd >= 0)
            sd_c = tl.where(act_d, sd, 0)
            dm_val = tl.load(dma_cat_ptr + (dst * M_cap + sd_c[:, None]) * D_COL + offs_d[None, :], mask=act_d[:, None], other=0.0).to(tl.float32)
            r_val = tl.load(rp_ptr + (dst * M_cap + sd_c) * 3 + slot, mask=act_d, other=0.0).to(tl.float32)[:, None]
            dhn_acc += tl.where(act_d[:, None], dm_val * r_val, 0.0)

        # 3. Disjoint `dh_fresh` (active -> dhs, inactive -> go_inact)
        h_off = (p * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :]
        v_act = tl.load(dhs_ptr + pad_off_self, mask=act_self[:, None], other=0.0).to(tl.float32)
        v_inact = tl.load(go_inact_ptr + h_off, mask=inact_self[:, None], other=0.0).to(tl.float32)
        dh_in = tl.where(act_self[:, None], v_act, v_inact)

        # 4. Pre-SafeRMSNorm backward + add `dh_in`
        x = tl.load(h_pre_ptr + h_off, mask=mm[:, None], other=0.0).to(tl.float32)
        w = tl.load(nw_ptr + p * D_COL + offs_d).to(tl.float32)
        rstd = tl.load(rstd_pre_ptr + p * M_rows + offs_m, mask=mm, other=0.0).to(tl.float32)

        dnw_t = tl.sum(dhn_acc * (x * rstd[:, None]), axis=0)
        tl.store(dnw_part_ptr + (p * n_m_tiles + pid_m) * D_COL + offs_d, dnw_t)

        dyw = dhn_acc * w[None, :]
        dot = tl.sum(dyw * x, axis=1)
        coeff = (rstd * rstd * rstd / D_COL) * dot
        dx = dh_in + dyw * rstd[:, None] - x * coeff[:, None]
        dx_dt = dx.to(dh_tot_out_ptr.dtype.element_ty)

        tl.store(dh_tot_out_ptr + h_off, dx_dt, mask=mm[:, None])
        if p < W_l0:
            if L0_IS_MWD:
                dl0_off = (offs_m[:, None] * W_l0 + p) * D_COL + offs_d[None, :]
            else:
                dl0_off = h_off
            tl.store(dl0_out_ptr + dl0_off, dx_dt, mask=mm[:, None])


_TRITON_FP8_3D_CAP_CACHE: Dict[int, bool] = {}

if HAS_TRITON:
    @triton.jit
    def _triton_fp8_bmm_3d_kernel(
        a_ptr, b_ptr, sa_ptr, sb_ptr, out_ptr,
        M_rows, N_cols, K_dim,
        sa_p, sa_m, sa_k, sb_p, sb_k, sb_n, so_p, so_m, so_n,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        p = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        pid_n = tl.program_id(2).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        mm = offs_m < M_rows
        mn = offs_n < N_cols

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        a_base = a_ptr + p * sa_p + offs_m[:, None] * sa_m
        b_base = b_ptr + p * sb_p + offs_n[None, :] * sb_n
        for k0 in range(0, K_dim, BLOCK_K):
            k_cur = k0 + offs_k
            mk = k_cur < K_dim
            a_tile = tl.load(a_base + k_cur[None, :] * sa_k, mask=mm[:, None] & mk[None, :], other=0.0)
            b_tile = tl.load(b_base + k_cur[:, None] * sb_k, mask=mk[:, None] & mn[None, :], other=0.0)
            acc += tl.dot(a_tile, b_tile)

        scale = tl.load(sa_ptr + p) * tl.load(sb_ptr + p)
        out_val = (acc * scale).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + p * so_p + offs_m[:, None] * so_m + offs_n[None, :] * so_n, out_val, mask=mm[:, None] & mn[None, :])


def _supports_triton_fp8_3d(device: torch.device) -> bool:
    if (not HAS_TRITON) or device.type != "cuda" or not hasattr(torch, "float8_e4m3fn"):
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _TRITON_FP8_3D_CAP_CACHE:
        return _TRITON_FP8_3D_CAP_CACHE[idx]
    major, minor = torch.cuda.get_device_capability(device)
    if not ((major > 8) or (major == 8 and minor >= 9)):
        _TRITON_FP8_3D_CAP_CACHE[idx] = False
        return False
    try:
        # Smoke-test BOTH `BLOCK_K=64` (184M/1B multiples of 64) and `BLOCK_K=32` (1B `d_ff=672`) with non-zero inputs!
        for k_dim, bk in ((64, 64), (96, 32)):
            a = torch.ones((2, 64, k_dim), device=device, dtype=torch.float32).to(torch.float8_e4m3fn)
            b = torch.ones((2, k_dim, 64), device=device, dtype=torch.float32).to(torch.float8_e4m3fn)
            s = torch.ones((2,), device=device, dtype=torch.float32)
            out = torch.empty((2, 64, 64), device=device, dtype=torch.bfloat16)
            _triton_fp8_bmm_3d_kernel[(2, 1, 1)](
                a, b, s, s, out, 64, 64, k_dim,
                a.stride(0), a.stride(1), a.stride(2),
                b.stride(0), b.stride(1), b.stride(2),
                out.stride(0), out.stride(1), out.stride(2),
                BLOCK_M=64, BLOCK_N=64, BLOCK_K=bk, num_warps=4, num_stages=2,
            )
            if (not bool(torch.isfinite(out).all().item())) or float((out.float() - float(k_dim)).abs().max().item()) > 1.0:
                _TRITON_FP8_3D_CAP_CACHE[idx] = False
                return False
        _TRITON_FP8_3D_CAP_CACHE[idx] = True
    except Exception:
        _TRITON_FP8_3D_CAP_CACHE[idx] = False
    return _TRITON_FP8_3D_CAP_CACHE[idx]


def _safe_fp8_or_bf16_bmm(a: torch.Tensor, b: torch.Tensor, use_fp8: bool) -> torch.Tensor:
    """Optional Blackwell/Ada Safe FP8 3D batched matmul (`gru_w`, `mlp_gu`, `mlp_down` ONLY;
    subject to 200-step real-corpus Gate-3 poison test in `r124_pro6000_184m_preflight.py`!)."""
    if (
        (not use_fp8)
        or (a.ndim != 3)
        or (b.ndim != 3)
        or (a.size(0) == 0)
        or (a.dtype != torch.bfloat16)
        or (b.dtype != torch.bfloat16)
        or (a.size(1) < 64)
        or (a.size(2) < 64)
        or (b.size(2) < 64)
        or (a.size(2) % 32 != 0)
        or (b.size(2) % 32 != 0)
        or (not _supports_triton_fp8_3d(a.device))
    ):
        return torch.bmm(a, b)
    P, M, K = a.shape
    N = b.size(2)
    sa = (a.detach().abs().amax(dim=(1, 2)).float().clamp(min=1e-8) / 448.0).contiguous()
    sb = (b.detach().abs().amax(dim=(1, 2)).float().clamp(min=1e-8) / 448.0).contiguous()
    a_f8 = (a.float() / sa.view(P, 1, 1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    b_f8 = (b.float() / sb.view(P, 1, 1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    out = torch.empty((P, M, N), device=a.device, dtype=a.dtype)
    bm, bn, bk = 64, 64, (64 if K % 64 == 0 else 32)
    _triton_fp8_bmm_3d_kernel[(P, triton.cdiv(M, bm), triton.cdiv(N, bn))](
        a_f8, b_f8, sa, sb, out, M, N, K,
        a_f8.stride(0), a_f8.stride(1), a_f8.stride(2),
        b_f8.stride(0), b_f8.stride(1), b_f8.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=4, num_stages=2,
    )
    return out


_PINNED_COUNTS_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}
_PINNED_ORDER_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}
_LAST_COUNTS_BY_DEV: Dict[torch.device, torch.Tensor] = {}
_PENDING_N_DIST_RAG_BY_DEV: Dict[torch.device, int] = {}


def _get_pinned_counts_buf(dev: torch.device, D: int) -> torch.Tensor:
    idx = dev.index if dev.index is not None else 0
    key = (idx, int(D))
    buf = _PINNED_COUNTS_CACHE.get(key)
    if buf is None:
        buf = torch.empty((int(D),), device="cpu", dtype=torch.int32, pin_memory=True)
        _PINNED_COUNTS_CACHE[key] = buf
    return buf


def _get_pinned_order_buf(dev: torch.device, D: int) -> torch.Tensor:
    idx = dev.index if dev.index is not None else 0
    key = (idx, int(D))
    buf = _PINNED_ORDER_CACHE.get(key)
    if buf is None:
        buf = torch.empty((int(D),), device="cpu", dtype=torch.long, pin_memory=True)
        _PINNED_ORDER_CACHE[key] = buf
    return buf


def _plan_2bucket_split(counts_list: List[int], D: int, M_cap: int) -> Tuple[bool, List[int], int, int, int, bool]:
    """R140 Dynamic Knee + Canonical Zero-Copy Prefix 2-Bucket Planner.
    Sweeps `D_hi in 1..D//2` to minimize total padded token-slot rows `D_hi * M_cap + (D - D_hi) * M_lo`,
    and sorts `hi_dists` & `lo_dists` into ascending district IDs so L0-skewed steps (`[0..D_hi-1]`)
    become a contiguous prefix (`is_prefix == True`) requiring ZERO weight/hot-bucket `index_select` copies!
    Returns `(use_2bucket, d_order_list, D_hi, M_hi, M_lo, is_prefix)`."""
    if D < 4 or M_cap <= 0:
        return False, [], 0, M_cap, 0, False
    d_sorted = sorted(range(D), key=lambda i: counts_list[i], reverse=True)
    if int(counts_list[d_sorted[0]]) <= 0:
        return False, [], 0, M_cap, 0, False

    M_hi = M_cap
    base_cost = D * M_hi
    max_k = min(D - 1, max(2, D // 4))
    best_k = max(1, D // 4)
    best_m_lo = M_hi
    best_cost = base_cost + 1

    for k in range(1, max_k + 1):
        c_lo_max = max(0, int(counts_list[d_sorted[k]]))
        m_lo = min(M_hi, max(16, ((c_lo_max + 15) // 16) * 16))
        cost = k * M_hi + (D - k) * m_lo
        if cost < best_cost:
            best_cost = cost
            best_k = k
            best_m_lo = m_lo

    if int(counts_list[d_sorted[best_k]]) <= 0:
        return False, d_sorted, best_k, M_hi, 0, False

    hi_dists = sorted(d_sorted[:best_k])
    lo_dists = sorted(d_sorted[best_k:])
    d_order = hi_dists + lo_dists
    is_prefix = hi_dists == list(range(best_k))
    if is_prefix:
        use_2b = (M_hi - best_m_lo >= 64) and (best_cost <= int(0.80 * base_cost))
    else:
        use_2b = (M_hi - best_m_lo >= 64) and (best_m_lo <= int(0.72 * M_hi)) and (best_cost <= int(0.75 * base_cost))
    return use_2b, d_order, best_k, M_hi, best_m_lo, is_prefix


def _allometric_2zone_gru_mlp_fwd(
    h_self: torch.Tensor,
    gru_in: torch.Tensor,
    gru_w: torch.Tensor,
    gru_b: torch.Tensor,
    mnw_f: torch.Tensor,
    gp_c: torch.Tensor,
    counts: torch.Tensor,
    counts_list: List[int],
    mlp_gu_fast: torch.Tensor,
    mlp_down_fast: torch.Tensor,
    mlp_gu_slow: torch.Tensor,
    mlp_down_slow: torch.Tensor,
    M_cap: int,
    P_d: int,
    BLOCK_S: int,
    fp8_ok: bool,
):
    """R155 2-Zone Allometric Heterogeneous GRU + SwiGLU MLP Forward (`[:P_fast]` slim `d_ff_fast`, `[P_fast:]` fat `d_ff_slow`).
    Uses zero-copy contiguous prefix slicing (`M_fast` & `M_slow` per-zone active slot caps) so slow associative districts
    never waste padding up to `L0`'s `100%` `M_cap`, and stays ready for `R148` per-zone `torch._grouped_mm` compaction."""
    dev = h_self.device
    dt = h_self.dtype
    P = int(h_self.size(0))
    d = int(h_self.size(2))
    P_fast = int(mlp_gu_fast.size(0))
    P_slow = P - P_fast
    D_fast = P_fast // P_d
    d_ff_fast = int(mlp_gu_fast.size(-1) // 2)
    d_ff_slow = int(mlp_gu_slow.size(-1) // 2)
    BLOCK_F_fast = min(256, max(16, triton.next_power_of_2(d_ff_fast)))
    BLOCK_F_slow = min(256, max(16, triton.next_power_of_2(d_ff_slow)))

    c_fast_max = max((int(c) for c in counts_list[:D_fast]), default=0)
    c_slow_max = max((int(c) for c in counts_list[D_fast:]), default=0)
    M_fast = min(M_cap, max(16, ((c_fast_max + 15) // 16) * 16))
    M_slow = min(M_cap, max(16, ((c_slow_max + 15) // 16) * 16))
    n_s_fast = triton.cdiv(M_fast, BLOCK_S)
    n_s_slow = triton.cdiv(M_slow, BLOCK_S)

    counts_fast = counts[:D_fast]
    counts_slow = counts[D_fast:]
    gp_fast = gp_c[:D_fast] if M_fast == M_cap else gp_c[:D_fast, :M_fast].contiguous()
    gp_slow = gp_c[D_fast:] if M_slow == M_cap else gp_c[D_fast:, :M_slow].contiguous()

    hm = torch.empty((P, M_cap, d), device=dev, dtype=dt)
    mlp_out = torch.empty((P, M_cap, d), device=dev, dtype=dt)

    # Fast / Sensory Zone (`[:P_fast]`, slim `d_ff_fast`)
    if M_fast == M_cap:
        zc_f = _safe_fp8_or_bf16_bmm(gru_in[:P_fast], gru_w[:P_fast], fp8_ok)
        hmn_f = torch.empty((P_fast, M_fast, d), device=dev, dtype=dt)
        rstd_f = torch.empty((P_fast, M_fast), device=dev, dtype=torch.float32)
        _fused_gru_saferms_fwd_kernel[(P_fast, n_s_fast)](
            h_self[:P_fast], zc_f, gru_b[:P_fast], gp_fast, mnw_f[:P_fast], counts_fast,
            hm[:P_fast], hmn_f, rstd_f, M_fast, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, GP_IS_DIST=True, num_warps=4,
        )
        gu_f = _safe_fp8_or_bf16_bmm(hmn_f, mlp_gu_fast, fp8_ok)
        sw_f = torch.empty((P_fast, M_fast, d_ff_fast), device=dev, dtype=dt)
        _fused_swiglu_2d_fwd_kernel[(P_fast, n_s_fast)](
            gu_f, counts_fast, sw_f, M_fast, P_d=P_d, D_FF=d_ff_fast, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F_fast, num_warps=4,
        )
        if not fp8_ok:
            torch.bmm(sw_f, mlp_down_fast, out=mlp_out[:P_fast])
        else:
            mlp_out[:P_fast].copy_(_safe_fp8_or_bf16_bmm(sw_f, mlp_down_fast, fp8_ok))
    else:
        hs_f = h_self[:P_fast, :M_fast, :].contiguous()
        gi_f = gru_in[:P_fast, :M_fast, :].contiguous()
        zc_f = _safe_fp8_or_bf16_bmm(gi_f, gru_w[:P_fast], fp8_ok)
        del gi_f
        hm_f = torch.empty((P_fast, M_fast, d), device=dev, dtype=dt)
        hmn_f = torch.empty((P_fast, M_fast, d), device=dev, dtype=dt)
        rstd_f = torch.empty((P_fast, M_fast), device=dev, dtype=torch.float32)
        _fused_gru_saferms_fwd_kernel[(P_fast, n_s_fast)](
            hs_f, zc_f, gru_b[:P_fast], gp_fast, mnw_f[:P_fast], counts_fast,
            hm_f, hmn_f, rstd_f, M_fast, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, GP_IS_DIST=True, num_warps=4,
        )
        del hs_f
        gu_f = _safe_fp8_or_bf16_bmm(hmn_f, mlp_gu_fast, fp8_ok)
        sw_f = torch.empty((P_fast, M_fast, d_ff_fast), device=dev, dtype=dt)
        _fused_swiglu_2d_fwd_kernel[(P_fast, n_s_fast)](
            gu_f, counts_fast, sw_f, M_fast, P_d=P_d, D_FF=d_ff_fast, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F_fast, num_warps=4,
        )
        mo_f = _safe_fp8_or_bf16_bmm(sw_f, mlp_down_fast, fp8_ok)
        hm[:P_fast, :M_fast, :].copy_(hm_f)
        mlp_out[:P_fast, :M_fast, :].copy_(mo_f)
        del hm_f, mo_f

    # Slow / Deep Associative Zone (`[P_fast:]`, fat `d_ff_slow`)
    if M_slow == M_cap:
        zc_s = _safe_fp8_or_bf16_bmm(gru_in[P_fast:], gru_w[P_fast:], fp8_ok)
        hmn_s = torch.empty((P_slow, M_slow, d), device=dev, dtype=dt)
        rstd_s = torch.empty((P_slow, M_slow), device=dev, dtype=torch.float32)
        _fused_gru_saferms_fwd_kernel[(P_slow, n_s_slow)](
            h_self[P_fast:], zc_s, gru_b[P_fast:], gp_slow, mnw_f[P_fast:], counts_slow,
            hm[P_fast:], hmn_s, rstd_s, M_slow, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, GP_IS_DIST=True, num_warps=4,
        )
        gu_s = _safe_fp8_or_bf16_bmm(hmn_s, mlp_gu_slow, fp8_ok)
        sw_s = torch.empty((P_slow, M_slow, d_ff_slow), device=dev, dtype=dt)
        _fused_swiglu_2d_fwd_kernel[(P_slow, n_s_slow)](
            gu_s, counts_slow, sw_s, M_slow, P_d=P_d, D_FF=d_ff_slow, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F_slow, num_warps=4,
        )
        if not fp8_ok:
            torch.bmm(sw_s, mlp_down_slow, out=mlp_out[P_fast:])
        else:
            mlp_out[P_fast:].copy_(_safe_fp8_or_bf16_bmm(sw_s, mlp_down_slow, fp8_ok))
    else:
        hs_s = h_self[P_fast:, :M_slow, :].contiguous()
        gi_s = gru_in[P_fast:, :M_slow, :].contiguous()
        zc_s = _safe_fp8_or_bf16_bmm(gi_s, gru_w[P_fast:], fp8_ok)
        del gi_s
        hm_s = torch.empty((P_slow, M_slow, d), device=dev, dtype=dt)
        hmn_s = torch.empty((P_slow, M_slow, d), device=dev, dtype=dt)
        rstd_s = torch.empty((P_slow, M_slow), device=dev, dtype=torch.float32)
        _fused_gru_saferms_fwd_kernel[(P_slow, n_s_slow)](
            hs_s, zc_s, gru_b[P_fast:], gp_slow, mnw_f[P_fast:], counts_slow,
            hm_s, hmn_s, rstd_s, M_slow, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, GP_IS_DIST=True, num_warps=4,
        )
        del hs_s
        gu_s = _safe_fp8_or_bf16_bmm(hmn_s, mlp_gu_slow, fp8_ok)
        sw_s = torch.empty((P_slow, M_slow, d_ff_slow), device=dev, dtype=dt)
        _fused_swiglu_2d_fwd_kernel[(P_slow, n_s_slow)](
            gu_s, counts_slow, sw_s, M_slow, P_d=P_d, D_FF=d_ff_slow, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F_slow, num_warps=4,
        )
        mo_s = _safe_fp8_or_bf16_bmm(sw_s, mlp_down_slow, fp8_ok)
        hm[P_fast:, :M_slow, :].copy_(hm_s)
        mlp_out[P_fast:, :M_slow, :].copy_(mo_s)
        del hm_s, mo_s

    return (
        hm, mlp_out,
        zc_f, hmn_f, rstd_f, gu_f, sw_f,
        zc_s, hmn_s, rstd_s, gu_s, sw_s,
        counts_fast, counts_slow, gp_fast, gp_slow,
        D_fast, M_fast, M_slow, d_ff_slow, BLOCK_F_slow,
    )


def _allometric_2zone_gru_mlp_bwd(
    h_self: torch.Tensor,
    gru_in: torch.Tensor,
    gru_w: torch.Tensor,
    gru_b: torch.Tensor,
    mnw_f: torch.Tensor,
    dhm: torch.Tensor,
    dmlp_out: torch.Tensor,
    dgp_mlp: torch.Tensor,
    zc_f: torch.Tensor,
    hmn_f: torch.Tensor,
    rstd_f: torch.Tensor,
    gu_f: torch.Tensor,
    sw_f: torch.Tensor,
    zc_s: torch.Tensor,
    hmn_s: torch.Tensor,
    rstd_s: torch.Tensor,
    gu_s: torch.Tensor,
    sw_s: torch.Tensor,
    counts_fast: torch.Tensor,
    counts_slow: torch.Tensor,
    gp_fast: torch.Tensor,
    gp_slow: torch.Tensor,
    mlp_gu_fast: torch.Tensor,
    mlp_down_fast: torch.Tensor,
    mlp_gu_slow: torch.Tensor,
    mlp_down_slow: torch.Tensor,
    D: int,
    D_fast: int,
    M_cap: int,
    M_fast: int,
    M_slow: int,
    P_d: int,
    d_ff_fast: int,
    d_ff_slow: int,
    BLOCK_S: int,
    BLOCK_F_fast: int,
    BLOCK_F_slow: int,
    mnw_dt: torch.dtype,
    fp8_ok: bool,
):
    """R155 2-Zone Allometric Heterogeneous GRU + SwiGLU MLP Backward."""
    dev = h_self.device
    dt = h_self.dtype
    P = int(h_self.size(0))
    d = int(h_self.size(2))
    P_fast = D_fast * P_d
    P_slow = P - P_fast
    D_slow = D - D_fast
    n_s_fast = triton.cdiv(M_fast, BLOCK_S)
    n_s_slow = triton.cdiv(M_slow, BLOCK_S)

    dhs = torch.empty((P, M_cap, d), device=dev, dtype=dt)
    dgru_in = torch.empty((P, M_cap, 2 * d), device=dev, dtype=dt)
    dgp_d = torch.zeros((D, M_cap), device=dev, dtype=torch.float32)

    # Fast Zone Backward
    dmo_f = dmlp_out[:P_fast] if M_fast == M_cap else dmlp_out[:P_fast, :M_fast, :].contiguous()
    dmlp_down_fast = _safe_fp8_or_bf16_bmm(sw_f.transpose(1, 2), dmo_f, fp8_ok)
    dsw_f = _safe_fp8_or_bf16_bmm(dmo_f, mlp_down_fast.transpose(1, 2), fp8_ok)
    dgu_f = gu_f
    _fused_swiglu_2d_bwd_kernel[(P_fast, n_s_fast)](
        gu_f, dsw_f, counts_fast, dgu_f, M_fast, P_d=P_d, D_FF=d_ff_fast, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F_fast, num_warps=4,
    )
    del dsw_f
    dmlp_gu_fast = _safe_fp8_or_bf16_bmm(hmn_f.transpose(1, 2), dgu_f, fp8_ok)
    dhmn_f = _safe_fp8_or_bf16_bmm(dgu_f, mlp_gu_fast.transpose(1, 2), fp8_ok)

    dhm_f = dhm[:P_fast] if M_fast == M_cap else dhm[:P_fast, :M_fast, :].contiguous()
    dgpm_f = dgp_mlp[:P_fast] if M_fast == M_cap else dgp_mlp[:P_fast, :M_fast].contiguous()
    hs_f = h_self[:P_fast] if M_fast == M_cap else h_self[:P_fast, :M_fast, :].contiguous()
    gi_f = gru_in[:P_fast] if M_fast == M_cap else gru_in[:P_fast, :M_fast, :].contiguous()
    dhs_f_dst = dhs[:P_fast] if M_fast == M_cap else torch.empty((P_fast, M_fast, d), device=dev, dtype=dt)
    dzc_f = zc_f
    dgp_f = torch.empty((P_fast, M_fast), device=dev, dtype=dt)
    dmnw_pf = torch.empty((P_fast, n_s_fast, d), device=dev, dtype=torch.float32)
    dgb_pf = torch.empty((P_fast, n_s_fast, 2 * d), device=dev, dtype=torch.float32)
    _fused_gru_saferms_bwd_kernel[(P_fast, n_s_fast)](
        hs_f, zc_f, gru_b[:P_fast], gp_fast, mnw_f[:P_fast], rstd_f, counts_fast,
        dhm_f, dhmn_f, dgpm_f, dhs_f_dst, dzc_f, dgp_f, dmnw_pf, dgb_pf,
        M_fast, n_s_fast, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, GP_IS_DIST=True, num_warps=4,
    )
    del dhmn_f
    dgru_w_f = _safe_fp8_or_bf16_bmm(gi_f.transpose(1, 2), dzc_f, fp8_ok)
    if M_fast == M_cap and not fp8_ok:
        torch.bmm(dzc_f, gru_w[:P_fast].transpose(1, 2), out=dgru_in[:P_fast])
    else:
        dgi_f = _safe_fp8_or_bf16_bmm(dzc_f, gru_w[:P_fast].transpose(1, 2), fp8_ok)
        dgru_in[:P_fast, :M_fast, :].copy_(dgi_f)
        if M_fast < M_cap:
            dhs[:P_fast, :M_fast, :].copy_(dhs_f_dst)
        del dgi_f
    dgp_d[:D_fast, :M_fast].copy_(dgp_f.float().view(D_fast, P_d, M_fast).sum(dim=1))
    del dgp_f

    # Slow Zone Backward
    dmo_s = dmlp_out[P_fast:] if M_slow == M_cap else dmlp_out[P_fast:, :M_slow, :].contiguous()
    dmlp_down_slow = _safe_fp8_or_bf16_bmm(sw_s.transpose(1, 2), dmo_s, fp8_ok)
    dsw_s = _safe_fp8_or_bf16_bmm(dmo_s, mlp_down_slow.transpose(1, 2), fp8_ok)
    dgu_s = gu_s
    _fused_swiglu_2d_bwd_kernel[(P_slow, n_s_slow)](
        gu_s, dsw_s, counts_slow, dgu_s, M_slow, P_d=P_d, D_FF=d_ff_slow, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F_slow, num_warps=4,
    )
    del dsw_s
    dmlp_gu_slow = _safe_fp8_or_bf16_bmm(hmn_s.transpose(1, 2), dgu_s, fp8_ok)
    dhmn_s = _safe_fp8_or_bf16_bmm(dgu_s, mlp_gu_slow.transpose(1, 2), fp8_ok)

    dhm_s = dhm[P_fast:] if M_slow == M_cap else dhm[P_fast:, :M_slow, :].contiguous()
    dgpm_s = dgp_mlp[P_fast:] if M_slow == M_cap else dgp_mlp[P_fast:, :M_slow].contiguous()
    hs_s = h_self[P_fast:] if M_slow == M_cap else h_self[P_fast:, :M_slow, :].contiguous()
    gi_s = gru_in[P_fast:] if M_slow == M_cap else gru_in[P_fast:, :M_slow, :].contiguous()
    dhs_s_dst = dhs[P_fast:] if M_slow == M_cap else torch.empty((P_slow, M_slow, d), device=dev, dtype=dt)
    dzc_s = zc_s
    dgp_s = torch.empty((P_slow, M_slow), device=dev, dtype=dt)
    dmnw_ps = torch.empty((P_slow, n_s_slow, d), device=dev, dtype=torch.float32)
    dgb_ps = torch.empty((P_slow, n_s_slow, 2 * d), device=dev, dtype=torch.float32)
    _fused_gru_saferms_bwd_kernel[(P_slow, n_s_slow)](
        hs_s, zc_s, gru_b[P_fast:], gp_slow, mnw_f[P_fast:], rstd_s, counts_slow,
        dhm_s, dhmn_s, dgpm_s, dhs_s_dst, dzc_s, dgp_s, dmnw_ps, dgb_ps,
        M_slow, n_s_slow, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, GP_IS_DIST=True, num_warps=4,
    )
    del dhmn_s
    dgru_w_s = _safe_fp8_or_bf16_bmm(gi_s.transpose(1, 2), dzc_s, fp8_ok)
    if M_slow == M_cap and not fp8_ok:
        torch.bmm(dzc_s, gru_w[P_fast:].transpose(1, 2), out=dgru_in[P_fast:])
    else:
        dgi_s = _safe_fp8_or_bf16_bmm(dzc_s, gru_w[P_fast:].transpose(1, 2), fp8_ok)
        dgru_in[P_fast:, :M_slow, :].copy_(dgi_s)
        if M_slow < M_cap:
            dhs[P_fast:, :M_slow, :].copy_(dhs_s_dst)
        del dgi_s
    dgp_d[D_fast:, :M_slow].copy_(dgp_s.float().view(D_slow, P_d, M_slow).sum(dim=1))
    del dgp_s

    dmlp_norm_w = torch.cat([dmnw_pf.sum(dim=1), dmnw_ps.sum(dim=1)], dim=0).to(dtype=mnw_dt)
    dgru_b = torch.cat([dgb_pf.sum(dim=1), dgb_ps.sum(dim=1)], dim=0).to(dtype=gru_b.dtype)
    dgru_w = torch.cat([dgru_w_f, dgru_w_s], dim=0)
    return dmlp_gu_fast, dmlp_down_fast, dmlp_gu_slow, dmlp_down_slow, dmlp_norm_w, dgru_w, dgru_b, dhs, dgru_in, dgp_d


class _R117FusedTickFn(torch.autograd.Function):
    """V8 Full-Tick Super-Fused Autograd Node:
    Fuses `Direction-D Triton Routing + Side-Stream Sync Hiding + AxonL0Norm + PackRouter
    + Zero-Mat Dendritic + GRU/MLP + Direction-A Zero-Wsum4 / Zero-Write-dH + Exact Sparse Top-2 SafeRMSNorm`!
    100.0000% FP32-IEEE exact!"""

    @staticmethod
    def forward(
        ctx,
        h_sub, p_sub_dt, axon_P, axon_g, l0_re, top_gates,
        edge_w, edge_b, dend_u, dend_v, dend_gamma,
        gru_w, gru_b, mlp_norm_w, mlp_gu, mlp_down, norm_w, col_align,
        in_nbrs, out_row_ptr, out_dst, out_slot,
        top_d_i32,
        D: int, P_d: int, emit_next_dist: bool,
        wsum4_mode: int, tick_id: int,
        pmd_box: Optional[Dict[int, torch.Tensor]],
        wsum_bwd_box: Optional[Dict[str, Any]],
        top2_grad_box: Optional[Dict[int, tuple]],
        use_safe_fp8: bool,
        mlp_gu_slow: Optional[torch.Tensor],
        mlp_down_slow: Optional[torch.Tensor],
        *links_and_phs,
    ):
        ctx.set_materialize_grads(False)
        n_dist_rag_override = _PENDING_N_DIST_RAG_BY_DEV.pop(h_sub.device, None)
        P, M, d = h_sub.shape
        D_sym = p_sub_dt.size(1)
        W = l0_re.size(1)  # V9: l0_re is directly `[M, W, d]` (ZERO permute/copy!)
        k_act = top_d_i32.size(1)
        is_allometric = (mlp_gu_slow is not None) and (mlp_down_slow is not None)
        d_ff = mlp_gu.size(-1) // 2
        d_ff_slow_chk = (mlp_gu_slow.size(-1) // 2) if is_allometric else 0
        dend_r = dend_u.size(-1)
        d_ca = int(col_align.size(-1))
        dt = h_sub.dtype
        dev = h_sub.device
        use_ieee = (dt == torch.float32)
        is_sm75 = _is_pre_ampere(dev)
        r148_mode = can_use_r148_ragged(
            dev, is_sm75, use_safe_fp8, d, d_ff, dend_r, dend_r in (16, 32, 64), d_ff_slow=d_ff_slow_chk
        )
        if r148_mode == 2:
            return run_r148_phase2_forward(
                ctx,
                h_sub, p_sub_dt, axon_P, axon_g, l0_re, top_gates,
                edge_w, edge_b, dend_u, dend_v, dend_gamma,
                gru_w, gru_b, mlp_norm_w, mlp_gu, mlp_down, norm_w, col_align,
                in_nbrs, out_row_ptr, out_dst, out_slot,
                top_d_i32,
                D, P_d, emit_next_dist,
                wsum4_mode, tick_id,
                pmd_box, wsum_bwd_box, top2_grad_box,
                _LAST_COUNTS_BY_DEV,
                mlp_gu_slow, mlp_down_slow,
                n_dist_rag_override,
                *links_and_phs,
            )
        if r148_mode == 1:
            return run_r148_phase1_forward(
                ctx,
                h_sub, p_sub_dt, axon_P, axon_g, l0_re, top_gates,
                edge_w, edge_b, dend_u, dend_v, dend_gamma,
                gru_w, gru_b, mlp_norm_w, mlp_gu, mlp_down, norm_w, col_align,
                in_nbrs, out_row_ptr, out_dst, out_slot,
                top_d_i32,
                D, P_d, emit_next_dist,
                wsum4_mode, tick_id,
                pmd_box, wsum_bwd_box, top2_grad_box,
                _LAST_COUNTS_BY_DEV,
                mlp_gu_slow, mlp_down_slow,
                n_dist_rag_override,
                *links_and_phs,
            )
        ctx.r148_mode = 0
        BLOCK_D = max(16, triton.next_power_of_2(d))
        BLOCK_S = 16 if (d * dend_r >= 16384) else 32

        h_c = h_sub.contiguous()
        p_c = p_sub_dt.contiguous()
        ax_c = axon_P.contiguous()
        g_c = axon_g.float().contiguous()
        l0_c = l0_re.contiguous()
        nw_f = norm_w.float().contiguous()
        top_d_c = top_d_i32.contiguous()
        top_gates_c = top_gates.contiguous()
        ew_c = edge_w.contiguous()
        eb_c = edge_b.contiguous()
        du_c = dend_u.contiguous()
        dv_c = dend_v.contiguous()

        # 0. V8 Direction-D: Fused Routing Pass 1 & 2 + Side-Stream Async `max_c` DtoH Copy!
        ROUTE_BM = 128
        n_rtiles = triton.cdiv(M, ROUTE_BM)
        BLOCK_D_R = max(16, triton.next_power_of_2(D))
        BLOCK_T_R = max(16, triton.next_power_of_2(n_rtiles))
        tile_counts = torch.empty((D, n_rtiles), device=dev, dtype=torch.int32)
        tile_offsets = torch.empty((D, n_rtiles), device=dev, dtype=torch.int32)
        slot_of_dm = torch.empty((D, M), device=dev, dtype=torch.int32)
        counts = torch.empty((D,), device=dev, dtype=torch.int32)
        max_c_gpu = torch.empty((1,), device=dev, dtype=torch.int32)

        nw_rt_cnt = 8 if BLOCK_D_R >= 128 else 4
        nw_rt_pfx = 8 if (BLOCK_D_R * BLOCK_T_R >= 8192) else 4
        _r117_route_tile_count_kernel[(n_rtiles,)](
            top_d_c, tile_counts, slot_of_dm,
            M, n_rtiles, D_dist=D, BLOCK_D=BLOCK_D_R, K_ACT=k_act, BLOCK_M=ROUTE_BM, num_warps=nw_rt_cnt,
        )
        _r117_route_prefix_max_kernel[(1,)](
            tile_counts, tile_offsets, counts, max_c_gpu,
            n_rtiles, D_dist=D, BLOCK_D=BLOCK_D_R, BLOCK_T=BLOCK_T_R, num_warps=nw_rt_pfx,
        )
        _LAST_COUNTS_BY_DEV[dev] = counts.detach()

        cur_stream = torch.cuda.current_stream(dev)
        side_stream, pinned_max_c, ev_route, ev_dtoh = _get_route_side_resources(dev)
        pinned_counts = _get_pinned_counts_buf(dev, D)
        max_c_gpu.record_stream(side_stream)
        counts.record_stream(side_stream)
        ev_route.record(cur_stream)
        with torch.cuda.stream(side_stream):
            side_stream.wait_event(ev_route)
            pinned_max_c.copy_(max_c_gpu, non_blocking=True)
            pinned_counts.copy_(counts, non_blocking=True)
            ev_dtoh.record(side_stream)

        # 1. Fused Axon + L0 (direct `[M, W, d]`) + Pre-SafeRMSNorm (overlaps side-stream `max_c` DtoH copy!)
        h_pre = torch.empty_like(h_c)
        hn = torch.empty_like(h_c)
        rstd_pre = torch.empty((P, M), device=dev, dtype=torch.float32)
        if is_sm75:
            ax_acc = torch.bmm(p_c.unsqueeze(0).expand(P, M, D_sym), ax_c)
            _fused_add_l0_norm_fwd_kernel[(P, triton.cdiv(M, 32))](
                h_c, ax_acc, l0_c, nw_f, h_pre, hn, rstd_pre, g_c,
                M, W_l0=W, D_COL=d, BLOCK_M=32, L0_IS_MWD=True, num_warps=4,
            )
            del ax_acc
        else:
            BLOCK_M_AX = 32 if (use_ieee or d >= 256) else 64
            BLOCK_K_AX = 32 if d >= 256 else (64 if (D_sym % 64 == 0) else 32)
            st_ax = 1 if use_ieee else 2
            nw_ax = 8 if BLOCK_M_AX >= 64 else 4
            grp_p_ax = 8 if P >= 32 else 1
            _fused_axon_l0_norm_fwd_kernel[(P, triton.cdiv(M, BLOCK_M_AX))](
                h_c, p_c, ax_c, l0_c, nw_f, h_pre, hn, rstd_pre, g_c,
                M, W_l0=W, D_SYM=D_sym, D_COL=d, BLOCK_M=BLOCK_M_AX, BLOCK_K=BLOCK_K_AX, USE_IEEE=use_ieee,
                L0_IS_MWD=True, GROUP_P=grp_p_ax, num_warps=nw_ax, num_stages=st_ax,
            )

        # Finish Direction-D Routing Pass 3 after hidden DtoH copy! (V9: keep `gate_pack [D, M_cap]` directly — ZERO 10x expand!)
        ev_dtoh.synchronize()
        max_c = int(pinned_max_c.item())
        M_cap = max(max_c, min(M, max(16, ((max_c + 15) // 16) * 16)))
        n_s_tiles = triton.cdiv(M_cap, BLOCK_S)

        tok_idx_2d = torch.empty((D, M_cap), device=dev, dtype=torch.int32)
        gate_pack = torch.empty((D, M_cap), device=dev, dtype=dt)
        _r117_route_finalize_pack_kernel[(D, n_rtiles)](
            tile_offsets, slot_of_dm, top_d_c, top_gates_c,
            tok_idx_2d, gate_pack,
            M, M_cap, n_rtiles, K_ACT=k_act, BLOCK_M=ROUTE_BM, num_warps=4,
        )
        gp_c = gate_pack  # `[D, M_cap]` directly (10x smaller, 100% L1/L2 resident!)

        # 2. V6 Fused Pack + Edge-Router + 3-Way Softmax
        h_self = torch.empty((P, M_cap, d), device=dev, dtype=dt)
        hn_self = torch.empty((P, M_cap, d), device=dev, dtype=dt)
        rp = torch.empty((P, M_cap, 3), device=dev, dtype=dt)
        _r117_pack_h_hn_router_fwd_kernel[(P, n_s_tiles)](
            h_pre, hn, ew_c, eb_c, tok_idx_2d, counts, h_self, hn_self, rp,
            M, M_cap, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, num_warps=4,
        )

        # 3. V6/V9 Zero-Materialization Dendritic (`ap_lat` & `g_pre` in registers; single fused `gru_in [P, M_cap, 2*d]`!)
        msg_agg = torch.empty((P, M_cap, d), device=dev, dtype=dt)
        gru_in = torch.empty((P, M_cap, 2 * d), device=dev, dtype=dt)
        use_k16_dend = (dend_r in (16, 32, 64))
        st_tc = 1 if (use_ieee or d >= 256) else 2
        if use_k16_dend:
            ap_lat = torch.empty((P, M_cap, dend_r), device=dev, dtype=dt)
            _fused_3nbr_msg_and_aplat_fwd_kernel[(P, n_s_tiles)](
                hn, hn_self, in_nbrs, rp, du_c, tok_idx_2d, counts, msg_agg, ap_lat,
                M, M_cap, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, USE_IEEE=use_ieee, DEND_R=dend_r, num_warps=4, num_stages=st_tc,
            )
            _fused_dend_cat_k16_fwd_kernel[(P, n_s_tiles)](
                hn_self, msg_agg, ap_lat, dv_c, dend_gamma.float().contiguous(), counts, gru_in,
                M_cap, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, USE_IEEE=use_ieee, DEND_R=dend_r, num_warps=4, num_stages=st_tc,
            )
            m_ap_in = torch.empty((1,), device=dev, dtype=dt)
            g_pre = torch.empty((1,), device=dev, dtype=dt)
        else:
            m_ap_in = torch.empty((P, M_cap, d), device=dev, dtype=dt)
            _fused_3nbr_msg_and_map_fwd_kernel[(P, n_s_tiles)](
                hn, hn_self, in_nbrs, rp, tok_idx_2d, counts, msg_agg, m_ap_in,
                M, M_cap, P_d=P_d, d=d, BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D,
            )
            ap_lat = torch.bmm(m_ap_in, du_c)
            g_pre = torch.bmm(ap_lat, dv_c)
            _fused_dend_cat_fwd_kernel[(P, n_s_tiles)](
                hn_self, msg_agg, g_pre, dend_gamma.float().contiguous(), counts, gru_in,
                M_cap, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, num_warps=4,
            )

        # 3b. Phase 2.1 + R140 + R155: Dynamic 2-Bucket Knee OR 2-Zone Allometric Heterogeneous GRU/MLP
        fp8_ok = bool(use_safe_fp8) and (not use_ieee)
        mnw_f = mlp_norm_w.float().contiguous()
        BLOCK_F = min(256, max(16, triton.next_power_of_2(d_ff)))
        counts_list = pinned_counts.tolist()
        if is_allometric:
            use_2bucket = False
            is_prefix = True
            (
                hm, mlp_out,
                zc, hmn, rstd_gru, gu, sw,
                zc_lo, hmn_lo, rstd_gru_lo, gu_lo, sw_lo,
                counts_hi, counts_lo, gp_hi, gp_lo,
                D_hi, M_hi, M_lo, d_ff_slow, BLOCK_F_slow,
            ) = _allometric_2zone_gru_mlp_fwd(
                h_self, gru_in, gru_w, gru_b, mnw_f, gp_c, counts, counts_list,
                mlp_gu, mlp_down, mlp_gu_slow, mlp_down_slow,
                M_cap, P_d, BLOCK_S, fp8_ok,
            )
            d_hi_idx = torch.empty((1,), device=dev, dtype=torch.long)
            d_lo_idx = d_hi_idx
            col_hi = d_hi_idx
            col_lo = d_hi_idx
            mlp_gu_slow_s = mlp_gu_slow
            mlp_down_slow_s = mlp_down_slow
        else:
            M_hi = M_cap
            d_ff_slow = 0
            BLOCK_F_slow = 16
            mlp_gu_slow_s = torch.empty((1,), device=dev, dtype=dt)
            mlp_down_slow_s = mlp_gu_slow_s
            use_2bucket, d_order_list, D_hi, M_hi, M_lo, is_prefix = _plan_2bucket_split(
                counts_list, D, M_cap
            )

        if (not is_allometric) and (not use_2bucket):
            zc = _safe_fp8_or_bf16_bmm(gru_in, gru_w, fp8_ok)
            hm = torch.empty((P, M_cap, d), device=dev, dtype=dt)
            hmn = torch.empty((P, M_cap, d), device=dev, dtype=dt)
            rstd_gru = torch.empty((P, M_cap), device=dev, dtype=torch.float32)
            _fused_gru_saferms_fwd_kernel[(P, n_s_tiles)](
                h_self, zc, gru_b, gp_c, mnw_f, counts, hm, hmn, rstd_gru,
                M_cap, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, GP_IS_DIST=True, num_warps=4,
            )
            gu = _safe_fp8_or_bf16_bmm(hmn, mlp_gu, fp8_ok)
            sw = torch.empty((P, M_cap, d_ff), device=dev, dtype=dt)
            _fused_swiglu_2d_fwd_kernel[(P, n_s_tiles)](
                gu, counts, sw, M_cap, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            mlp_out = _safe_fp8_or_bf16_bmm(sw, mlp_down, fp8_ok)

            zc_lo = torch.empty((1,), device=dev, dtype=dt)
            hmn_lo = torch.empty((1,), device=dev, dtype=dt)
            rstd_gru_lo = torch.empty((1,), device=dev, dtype=torch.float32)
            gu_lo = torch.empty((1,), device=dev, dtype=dt)
            sw_lo = torch.empty((1,), device=dev, dtype=dt)
            d_hi_idx = torch.empty((1,), device=dev, dtype=torch.long)
            d_lo_idx = torch.empty((1,), device=dev, dtype=torch.long)
            col_hi = torch.empty((1,), device=dev, dtype=torch.long)
            col_lo = torch.empty((1,), device=dev, dtype=torch.long)
            counts_hi = torch.empty((1,), device=dev, dtype=torch.int32)
            counts_lo = torch.empty((1,), device=dev, dtype=torch.int32)
            gp_hi = torch.empty((1,), device=dev, dtype=dt)
            gp_lo = torch.empty((1,), device=dev, dtype=dt)
        elif (not is_allometric) and is_prefix:
            # Contiguous L0 prefix (`[0..D_hi-1]`): ZERO weight `index_select` copies & ZERO hot-bucket copies!
            P_hi = D_hi * P_d
            P_lo = P - P_hi
            n_s_hi = triton.cdiv(M_hi, BLOCK_S)
            n_s_lo = triton.cdiv(M_lo, BLOCK_S)

            d_hi_idx = torch.empty((1,), device=dev, dtype=torch.long)
            d_lo_idx = d_hi_idx
            col_hi = d_hi_idx
            col_lo = d_hi_idx
            counts_hi = counts[:D_hi]
            counts_lo = counts[D_hi:]
            gp_hi = gp_c[:D_hi]
            gp_lo = gp_c[D_hi:, :M_lo].contiguous()

            hm = torch.empty((P, M_cap, d), device=dev, dtype=dt)
            mlp_out = torch.empty((P, M_cap, d), device=dev, dtype=dt)

            # Hot Bucket (`[:P_hi]`, `M_hi = M_cap`) — direct slice views!
            zc = _safe_fp8_or_bf16_bmm(gru_in[:P_hi], gru_w[:P_hi], fp8_ok)
            hmn = torch.empty((P_hi, M_hi, d), device=dev, dtype=dt)
            rstd_gru = torch.empty((P_hi, M_hi), device=dev, dtype=torch.float32)
            _fused_gru_saferms_fwd_kernel[(P_hi, n_s_hi)](
                h_self[:P_hi], zc, gru_b[:P_hi], gp_hi, mnw_f[:P_hi], counts_hi, hm[:P_hi], hmn, rstd_gru,
                M_hi, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, GP_IS_DIST=True, num_warps=4,
            )
            gu = _safe_fp8_or_bf16_bmm(hmn, mlp_gu[:P_hi], fp8_ok)
            sw = torch.empty((P_hi, M_hi, d_ff), device=dev, dtype=dt)
            _fused_swiglu_2d_fwd_kernel[(P_hi, n_s_hi)](
                gu, counts_hi, sw, M_hi, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            if not fp8_ok:
                torch.bmm(sw, mlp_down[:P_hi], out=mlp_out[:P_hi])
            else:
                mlp_out[:P_hi].copy_(_safe_fp8_or_bf16_bmm(sw, mlp_down[:P_hi], fp8_ok))

            # Normal Bucket (`[P_hi:]`, `M_lo < M_cap`) — zero weight copies!
            h_self_lo = h_self[P_hi:, :M_lo, :].contiguous()
            gru_in_lo = gru_in[P_hi:, :M_lo, :].contiguous()
            zc_lo = _safe_fp8_or_bf16_bmm(gru_in_lo, gru_w[P_hi:], fp8_ok)
            del gru_in_lo
            hm_lo = torch.empty((P_lo, M_lo, d), device=dev, dtype=dt)
            hmn_lo = torch.empty((P_lo, M_lo, d), device=dev, dtype=dt)
            rstd_gru_lo = torch.empty((P_lo, M_lo), device=dev, dtype=torch.float32)
            _fused_gru_saferms_fwd_kernel[(P_lo, n_s_lo)](
                h_self_lo, zc_lo, gru_b[P_hi:], gp_lo, mnw_f[P_hi:], counts_lo, hm_lo, hmn_lo, rstd_gru_lo,
                M_lo, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, GP_IS_DIST=True, num_warps=4,
            )
            del h_self_lo
            gu_lo = _safe_fp8_or_bf16_bmm(hmn_lo, mlp_gu[P_hi:], fp8_ok)
            sw_lo = torch.empty((P_lo, M_lo, d_ff), device=dev, dtype=dt)
            _fused_swiglu_2d_fwd_kernel[(P_lo, n_s_lo)](
                gu_lo, counts_lo, sw_lo, M_lo, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            mlp_out_lo = _safe_fp8_or_bf16_bmm(sw_lo, mlp_down[P_hi:], fp8_ok)
            hm[P_hi:, :M_lo, :].copy_(hm_lo)
            mlp_out[P_hi:, :M_lo, :].copy_(mlp_out_lo)
            del hm_lo, mlp_out_lo
        elif not is_allometric:
            pinned_order = _get_pinned_order_buf(dev, D)
            for idx_o, val_o in enumerate(d_order_list):
                pinned_order[idx_o] = val_o
            d_order_t = pinned_order.to(device=dev, non_blocking=True)
            d_hi_idx = d_order_t[:D_hi].contiguous()
            d_lo_idx = d_order_t[D_hi:].contiguous()
            col_order = (d_order_t.unsqueeze(1) * P_d + torch.arange(P_d, device=dev, dtype=torch.long).unsqueeze(0)).reshape(P)
            P_hi = D_hi * P_d
            P_lo = P - P_hi
            col_hi = col_order[:P_hi].contiguous()
            col_lo = col_order[P_hi:].contiguous()
            counts_hi = counts.index_select(0, d_hi_idx).contiguous()
            counts_lo = counts.index_select(0, d_lo_idx).contiguous()
            gp_hi = gp_c.index_select(0, d_hi_idx).contiguous()
            gp_lo = gp_c.index_select(0, d_lo_idx)[:, :M_lo].contiguous()

            # Hot Bucket (`P_hi`, `M_hi = M_cap`)
            n_s_hi = triton.cdiv(M_hi, BLOCK_S)
            h_self_hi = h_self.index_select(0, col_hi)
            gru_in_hi = gru_in.index_select(0, col_hi)
            gru_w_hi = gru_w.index_select(0, col_hi)
            gru_b_hi = gru_b.index_select(0, col_hi)
            mnw_hi = mnw_f.index_select(0, col_hi)
            mlp_gu_hi = mlp_gu.index_select(0, col_hi)
            mlp_down_hi = mlp_down.index_select(0, col_hi)

            zc = _safe_fp8_or_bf16_bmm(gru_in_hi, gru_w_hi, fp8_ok)
            del gru_in_hi, gru_w_hi
            hm_hi = torch.empty((P_hi, M_hi, d), device=dev, dtype=dt)
            hmn = torch.empty((P_hi, M_hi, d), device=dev, dtype=dt)
            rstd_gru = torch.empty((P_hi, M_hi), device=dev, dtype=torch.float32)
            _fused_gru_saferms_fwd_kernel[(P_hi, n_s_hi)](
                h_self_hi, zc, gru_b_hi, gp_hi, mnw_hi, counts_hi, hm_hi, hmn, rstd_gru,
                M_hi, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, GP_IS_DIST=True, num_warps=4,
            )
            del h_self_hi, gru_b_hi, mnw_hi
            gu = _safe_fp8_or_bf16_bmm(hmn, mlp_gu_hi, fp8_ok)
            del mlp_gu_hi
            sw = torch.empty((P_hi, M_hi, d_ff), device=dev, dtype=dt)
            _fused_swiglu_2d_fwd_kernel[(P_hi, n_s_hi)](
                gu, counts_hi, sw, M_hi, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            mlp_out_hi = _safe_fp8_or_bf16_bmm(sw, mlp_down_hi, fp8_ok)
            del mlp_down_hi

            # Normal Bucket (`P_lo`, `M_lo < M_cap`)
            n_s_lo = triton.cdiv(M_lo, BLOCK_S)
            h_self_lo = h_self.index_select(0, col_lo).narrow(1, 0, M_lo).contiguous()
            gru_in_lo = gru_in.index_select(0, col_lo).narrow(1, 0, M_lo).contiguous()
            gru_w_lo = gru_w.index_select(0, col_lo)
            gru_b_lo = gru_b.index_select(0, col_lo)
            mnw_lo = mnw_f.index_select(0, col_lo)
            mlp_gu_lo = mlp_gu.index_select(0, col_lo)
            mlp_down_lo = mlp_down.index_select(0, col_lo)

            zc_lo = _safe_fp8_or_bf16_bmm(gru_in_lo, gru_w_lo, fp8_ok)
            del gru_in_lo, gru_w_lo
            hm_lo = torch.empty((P_lo, M_lo, d), device=dev, dtype=dt)
            hmn_lo = torch.empty((P_lo, M_lo, d), device=dev, dtype=dt)
            rstd_gru_lo = torch.empty((P_lo, M_lo), device=dev, dtype=torch.float32)
            _fused_gru_saferms_fwd_kernel[(P_lo, n_s_lo)](
                h_self_lo, zc_lo, gru_b_lo, gp_lo, mnw_lo, counts_lo, hm_lo, hmn_lo, rstd_gru_lo,
                M_lo, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, GP_IS_DIST=True, num_warps=4,
            )
            del h_self_lo, gru_b_lo, mnw_lo
            gu_lo = _safe_fp8_or_bf16_bmm(hmn_lo, mlp_gu_lo, fp8_ok)
            del mlp_gu_lo
            sw_lo = torch.empty((P_lo, M_lo, d_ff), device=dev, dtype=dt)
            _fused_swiglu_2d_fwd_kernel[(P_lo, n_s_lo)](
                gu_lo, counts_lo, sw_lo, M_lo, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            mlp_out_lo = _safe_fp8_or_bf16_bmm(sw_lo, mlp_down_lo, fp8_ok)
            del mlp_down_lo

            # Unpermute active slots back into `[P, M_cap, d]` layout (slots >= M_lo for `col_lo` are never read!)
            hm = torch.empty((P, M_cap, d), device=dev, dtype=dt)
            hm.index_copy_(0, col_hi, hm_hi)
            hm.narrow(1, 0, M_lo).index_copy_(0, col_lo, hm_lo)
            del hm_hi, hm_lo

            mlp_out = torch.empty((P, M_cap, d), device=dev, dtype=dt)
            mlp_out.index_copy_(0, col_hi, mlp_out_hi)
            mlp_out.narrow(1, 0, M_lo).index_copy_(0, col_lo, mlp_out_lo)
            del mlp_out_hi, mlp_out_lo

        # 4. Fused Disjoint Overwrite + Post-Norm (+ Next-Tick `dist_3d` OR V8 Tick-3 Fused `H_agg`!)
        out_h = torch.empty_like(h_c)
        out_pmd = torch.empty((P * d, M), device=dev, dtype=dt)
        rstd_post = torch.empty((P, M), device=dev, dtype=torch.float32)
        bm_dw = (
            16
            if (use_ieee and bool(emit_next_dist) and d * d_ca >= 16384)
            else (32 if (use_ieee or is_sm75 or d >= 256) else (64 if (bool(emit_next_dist) and d_ca > 16) else 128))
        )
        nw_dw = 4 if (use_ieee or is_sm75 or d >= 256) else 8

        if wsum4_mode == 2:
            n_prev = int(tick_id)
            assert n_prev >= 1 and len(links_and_phs) == 2 * n_prev + 1, (
                f"wsum_mode=2 expected {2 * n_prev + 1} variadic (links + phs), got {len(links_and_phs)}"
            )
            ph_raw_list = links_and_phs[n_prev:]
            need_ph_grad = any(bool(p.requires_grad) for p in ph_raw_list)
            ph_f_list = [p.float().contiguous() for p in ph_raw_list]
            ph_prev_mat = torch.stack(ph_f_list[:-1], dim=0).contiguous()  # [n_prev, M]
            ph_last_f = ph_f_list[-1]
            h_prev_all = [pmd_box[k] for k in range(n_prev)]

            first_n = min(8, n_prev)
            h_first8 = h_prev_all[:first_n] + [h_prev_all[0]] * (8 - first_n)
            agg_target = out_pmd if n_prev <= 8 else torch.empty((P * d, M), device=dev, dtype=torch.float32)
            _disjoint_write_norm_wsum_n_fwd_kernel[(P, triton.cdiv(M, bm_dw))](
                h_pre, hm, mlp_out, gp_c, nw_f, slot_of_dm,
                h_first8[0], h_first8[1], h_first8[2], h_first8[3],
                h_first8[4], h_first8[5], h_first8[6], h_first8[7],
                ph_prev_mat, ph_last_f,
                out_h, agg_target, rstd_post,
                M, M_cap, P_d=P_d, D_COL=d, BLOCK_M=bm_dw, N_PREV=first_n, GP_IS_DIST=True, num_warps=nw_dw,
            )
            if n_prev > 8:
                PD = P * d
                BLOCK_PD, BLOCK_MW = 64, 128
                for b0 in range(8, n_prev, 8):
                    cur_hs = h_prev_all[b0 : min(n_prev, b0 + 8)]
                    n_cur = len(cur_hs)
                    h_pad = cur_hs + [cur_hs[0]] * (8 - n_cur)
                    _wsum_add_upto8_fwd_kernel[(triton.cdiv(PD, BLOCK_PD), triton.cdiv(M, BLOCK_MW))](
                        agg_target,
                        h_pad[0], h_pad[1], h_pad[2], h_pad[3],
                        h_pad[4], h_pad[5], h_pad[6], h_pad[7],
                        ph_prev_mat[b0 : b0 + n_cur].contiguous(), PD, M,
                        int(agg_target.stride(0)), int(h_pad[0].stride(0)),
                        BLOCK_PD=BLOCK_PD, BLOCK_M=BLOCK_MW, N_CUR=n_cur, num_warps=8,
                    )
                out_pmd = agg_target.to(dtype=dt)
            if not need_ph_grad:
                # Zero-grad skimming (`ph.requires_grad == False`): free `2~5 GB` `[PD, M]` tensors immediately in forward!
                del h_prev_all, h_first8
                pmd_box.clear()
            ca_c = torch.empty((1,), device=dev, dtype=dt)
            dist3d = torch.empty((1,), device=dev, dtype=dt)
            ph_dt_saved = ph_raw_list[0].dtype
        else:
            need_ph_grad = False
            emit_flag = bool(emit_next_dist)
            dist_on_norm = (int(emit_next_dist) == 2)
            ca_c = col_align.contiguous() if emit_flag else torch.empty((1,), device=dev, dtype=dt)
            dist3d = torch.empty((P, M, d_ca), device=dev, dtype=dt) if emit_flag else torch.empty((1,), device=dev, dtype=dt)
            _disjoint_write_norm_dist_fwd_kernel[(P, triton.cdiv(M, bm_dw))](
                h_pre, hm, mlp_out, gp_c, nw_f, ca_c, slot_of_dm,
                out_h, out_pmd, rstd_post, dist3d,
                M, M_cap, P_d=P_d, D_COL=d, BLOCK_M=bm_dw, EMIT_DIST=emit_flag, USE_IEEE=use_ieee,
                GP_IS_DIST=True, DIST_ON_NORM=dist_on_norm, D_CA=d_ca, num_warps=nw_dw, num_stages=st_tc,
            )
            ph_f_list = []
            ph_dt_saved = torch.float32

        del hm  # Recomputed in 2 FMAs during GRU backward (-1.0 GB VRAM!)

        ctx.save_for_backward(
            h_pre, hn, rstd_pre, p_c, ax_c, g_c,
            h_self, hn_self, msg_agg, rp, m_ap_in, ap_lat, g_pre, gru_in,
            zc, hmn, rstd_gru, gu, sw,
            zc_lo, hmn_lo, rstd_gru_lo, gu_lo, sw_lo,
            d_hi_idx, d_lo_idx, col_hi, col_lo, counts_hi, counts_lo, gp_hi, gp_lo,
            mlp_out, gp_c, out_h, rstd_post,
            ew_c, du_c, dv_c, dend_gamma.float().contiguous(),
            gru_w, gru_b, mnw_f, mlp_gu, mlp_down, mlp_gu_slow_s, mlp_down_slow_s, nw_f, ca_c,
            in_nbrs, out_row_ptr, out_dst, out_slot, top_d_c, tok_idx_2d, counts, slot_of_dm,
            *ph_f_list,
        )
        ctx.meta = (
            P, M, d, W, D_sym, k_act, d_ff, d_ff_slow, dend_r, d_ca, M_cap, D, P_d, BLOCK_S, BLOCK_D, BLOCK_F, BLOCK_F_slow,
            dt, axon_g.dtype, dend_gamma.dtype, mlp_norm_w.dtype, norm_w.dtype, col_align.dtype,
            emit_next_dist, use_ieee, use_k16_dend, wsum4_mode, tick_id, ph_dt_saved, fp8_ok,
            use_2bucket, D_hi, M_hi, M_lo, is_prefix, need_ph_grad, is_allometric,
        )
        ctx.pmd_box = pmd_box
        ctx.wsum_bwd_box = wsum_bwd_box
        ctx.top2_grad_box = top2_grad_box

        if wsum4_mode == 1:
            pmd_box[tick_id] = out_pmd
            tick_link = torch.empty((1,), device=dev, dtype=torch.float32)
            if emit_next_dist:
                next_dist = dist3d.view(D, P_d, M, d_ca).mean(dim=1).permute(1, 0, 2).reshape(M, D * d_ca)
                return out_h, tick_link, next_dist
            return out_h, tick_link

        if emit_next_dist:
            next_dist = dist3d.view(D, P_d, M, d_ca).mean(dim=1).permute(1, 0, 2).reshape(M, D * d_ca)
            return out_h, out_pmd, next_dist
        return out_h, out_pmd

    @staticmethod
    def backward(ctx, *grad_outputs):
        r148_mode = getattr(ctx, "r148_mode", 0)
        if r148_mode == 2:
            return run_r148_phase2_backward(ctx, *grad_outputs)
        if r148_mode == 1:
            return run_r148_phase1_backward(ctx, *grad_outputs)
        (
            h_pre, hn, rstd_pre, p_c, ax_c, g_c,
            h_self, hn_self, msg_agg, rp, m_ap_in, ap_lat, g_pre, gru_in,
            zc, hmn, rstd_gru, gu, sw,
            zc_lo, hmn_lo, rstd_gru_lo, gu_lo, sw_lo,
            d_hi_idx, d_lo_idx, col_hi, col_lo, counts_hi, counts_lo, gp_hi, gp_lo,
            mlp_out, gp_c, out_h, rstd_post,
            ew_c, du_c, dv_c, dend_gam_f,
            gru_w, gru_b, mnw_f, mlp_gu, mlp_down, mlp_gu_slow_s, mlp_down_slow_s, nw_f, ca_c,
            in_nbrs, out_row_ptr, out_dst, out_slot, top_d_c, tok_idx_2d, counts, slot_of_dm,
            *ph_f_list,
        ) = ctx.saved_tensors
        (
            P, M, d, W, D_sym, k_act, d_ff, d_ff_slow, dend_r, d_ca, M_cap, D, P_d, BLOCK_S, BLOCK_D, BLOCK_F, BLOCK_F_slow,
            dt, g_dt, dgam_dt, mnw_dt, nw_dt, ca_dt, emit_next_dist, use_ieee, use_k16_dend,
            wsum4_mode, tick_id, ph_dt_saved, fp8_ok,
            use_2bucket, D_hi, M_hi, M_lo, is_prefix, need_ph_grad, is_allometric,
        ) = ctx.meta
        dev = out_h.device
        is_sm75 = _is_pre_ampere(dev)
        n_s_tiles = triton.cdiv(M_cap, BLOCK_S)
        n_m_tiles = triton.cdiv(M, BLOCK_S)

        if emit_next_dist:
            dh_sub_in, dy_pmd_in, ddist_next_in = grad_outputs
        else:
            dh_sub_in, dy_pmd_in = grad_outputs
            ddist_next_in = None

        has_dh_in = dh_sub_in is not None
        has_dist = bool(emit_next_dist) and (ddist_next_in is not None)
        dist_on_norm = (int(emit_next_dist) == 2)
        if has_dh_in:
            go_inact = dh_sub_in.contiguous()
            dh_in_buf = go_inact
        else:
            go_inact = torch.empty_like(out_h)
            dh_in_buf = torch.empty((1,), device=dev, dtype=dt)

        N_SPLITS = 8 if (not use_ieee and not is_sm75) else 16
        bm_pn = (
            16
            if (use_ieee and has_dist and d * d_ca >= 16384)
            else ((32 if (has_dist and d * d_ca > 8192) else 64) if (not use_ieee and not is_sm75) else 32)
        )
        nw_pn = 8 if bm_pn >= 64 else 4
        if has_dist:
            dd_next = ddist_next_in.contiguous()  # V9: direct `[M, D, d_ca]` (ZERO expansion copy!)
            dcol_part = torch.empty((P, N_SPLITS, d, d_ca), device=dev, dtype=torch.float32)
        else:
            dd_next = torch.empty((1,), device=dev, dtype=dt)
            dcol_part = torch.empty((1,), device=dev, dtype=torch.float32)

        dlinks_out: List[torch.Tensor] = []
        dphs_prev_out: List[torch.Tensor] = []
        dph_last = None

        # Generalized Zero-Write-dH Wsum-N Backward for ANY `T >= 2`!
        if wsum4_mode == 2:
            n_prev = int(tick_id)
            dH_agg = dy_pmd_in.contiguous()
            if need_ph_grad:
                PD = P * d
                BLOCK_PD, BLOCK_MW = 64, 128
                n_pd = triton.cdiv(PD, BLOCK_PD)
                for b0 in range(0, n_prev, 8):
                    b1 = min(n_prev, b0 + 8)
                    cur_hs = [ctx.pmd_box.pop(k) for k in range(b0, b1)]
                    n_cur = len(cur_hs)
                    h_pad = cur_hs + [cur_hs[0]] * (8 - n_cur)
                    dph_chunk_p = torch.empty((n_cur, n_pd, M), device=dev, dtype=torch.float32)
                    _wsum_upto8_dph_only_bwd_kernel[(n_pd, triton.cdiv(M, BLOCK_MW))](
                        h_pad[0], h_pad[1], h_pad[2], h_pad[3],
                        h_pad[4], h_pad[5], h_pad[6], h_pad[7],
                        dH_agg, dph_chunk_p,
                        PD, M, int(h_pad[0].stride(0)), int(dH_agg.stride(0)),
                        BLOCK_PD=BLOCK_PD, BLOCK_M=BLOCK_MW, N_CUR=n_cur, num_warps=8,
                    )
                    del cur_hs, h_pad  # Immediately free popped `[PD, M]` tensors at start of backward!
                    dph_chunk = dph_chunk_p.sum(dim=1).to(dtype=ph_dt_saved)
                    for ci in range(n_cur):
                        dphs_prev_out.append(dph_chunk[ci])
                ctx.pmd_box.clear()
                compute_dph = True
                dph3_part = torch.empty((P, M), device=dev, dtype=torch.float32)
            else:
                if ctx.pmd_box is not None:
                    ctx.pmd_box.clear()
                dphs_prev_out = [None] * n_prev
                compute_dph = False
                dph3_part = torch.empty((1,), device=dev, dtype=torch.float32)

            ctx.wsum_bwd_box["dH_agg"] = dH_agg
            ctx.wsum_bwd_box["ph"] = tuple(ph_f_list[:-1])

            dy_src = dH_agg
            ph_cur = ph_f_list[-1]
            use_ph_scale = True
            z_link = torch.zeros((1,), device=dev, dtype=torch.float32)
            dlinks_out = [z_link] * n_prev
        elif wsum4_mode == 1:
            dy_src = ctx.wsum_bwd_box["dH_agg"]
            ph_cur = ctx.wsum_bwd_box["ph"][tick_id]
            use_ph_scale = True
            compute_dph = False
            dph3_part = torch.empty((1,), device=dev, dtype=torch.float32)
        else:
            dy_src = dy_pmd_in.contiguous()
            ph_cur = torch.empty((1,), device=dev, dtype=torch.float32)
            use_ph_scale = False
            compute_dph = False
            dph3_part = torch.empty((1,), device=dev, dtype=torch.float32)

        # 1. SUPER-KERNEL 1 (V9: direct `[M, D, 16]` dd_next + direct `[D, M_cap]` gp_c + swept bm=64, nsp=8, warps=8!)
        dhm = torch.empty((P, M_cap, d), device=dev, dtype=dt)
        dmlp_out = torch.empty((P, M_cap, d), device=dev, dtype=dt)
        dgp_mlp = torch.empty((P, M_cap), device=dev, dtype=torch.float32)
        dnw_post_p = torch.empty((P, N_SPLITS, d), device=dev, dtype=torch.float32)

        st_tc_bwd = 1 if (use_ieee or d >= 256) else 2
        _fused_postnorm_dist_disjoint_bwd_kernel[(P, N_SPLITS)](
            out_h, nw_f, rstd_post, dy_src, dh_in_buf,
            dd_next, ca_c, mlp_out, gp_c, slot_of_dm, counts,
            ph_cur,
            go_inact, dhm, dmlp_out, dgp_mlp,
            dnw_post_p, dcol_part, dph3_part,
            M, M_cap, P_d=P_d, N_SPLITS=N_SPLITS, D_COL=d,
            BLOCK_M=bm_pn, HAS_DH_IN=has_dh_in, HAS_DIST=has_dist, USE_IEEE=use_ieee,
            USE_PH_SCALE=use_ph_scale, COMPUTE_DPH=compute_dph,
            GP_IS_DIST=True, DD_IS_MD16=True, D_dist=D, DIST_ON_NORM=dist_on_norm, D_CA=d_ca, num_warps=nw_pn, num_stages=st_tc_bwd,
        )
        dnw_post = dnw_post_p.sum(dim=1).contiguous()
        if compute_dph:
            dph_last = dph3_part.sum(dim=0).to(dtype=ph_dt_saved)
        dcol_align = dcol_part.sum(dim=1).to(dtype=ca_dt) if has_dist else None

        # V8 Exact Linear Sparse Top-2 SafeRMSNorm Backward for Ticks 0, 1, 2!
        if wsum4_mode == 1:
            t2_info = ctx.top2_grad_box.pop(tick_id, None) if ctx.top2_grad_box is not None else None
            if t2_info is not None:
                idx1, idx2, db1_f, db2_f, ter_ids_c, w_ter_c = t2_info
                K_SLOTS = ter_ids_c.size(1)
                _top2_sparse_saferms_bwd_kernel[(M,)](
                    out_h, nw_f, rstd_post, mlp_out, gp_c, slot_of_dm,
                    idx1, db1_f, idx2, db2_f, ter_ids_c, w_ter_c,
                    go_inact, dhm, dmlp_out, dgp_mlp, dnw_post,
                    M, M_cap, P_d=P_d, D_COL=d, K_SLOTS=K_SLOTS, GP_IS_DIST=True, num_warps=4,
                )
            if tick_id == 0 and ctx.wsum_bwd_box is not None:
                ctx.wsum_bwd_box.clear()  # Free shared `dH_agg` right after Tick 0 uses it!

        # 2-4. Phase 2.1 + R155: MLP + GRU + Single Fused `gru_w` Backward
        dmlp_gu_slow = None
        dmlp_down_slow = None
        if is_allometric:
            (
                dmlp_gu, dmlp_down, dmlp_gu_slow, dmlp_down_slow,
                dmlp_norm_w, dgru_w, dgru_b, dhs, dgru_in, dgp_d,
            ) = _allometric_2zone_gru_mlp_bwd(
                h_self, gru_in, gru_w, gru_b, mnw_f, dhm, dmlp_out, dgp_mlp,
                zc, hmn, rstd_gru, gu, sw,
                zc_lo, hmn_lo, rstd_gru_lo, gu_lo, sw_lo,
                counts_hi, counts_lo, gp_hi, gp_lo,
                mlp_gu, mlp_down, mlp_gu_slow_s, mlp_down_slow_s,
                D, D_hi, M_cap, M_hi, M_lo, P_d, d_ff, d_ff_slow,
                BLOCK_S, BLOCK_F, BLOCK_F_slow, mnw_dt, fp8_ok,
            )
        elif not use_2bucket:
            dmlp_down = _safe_fp8_or_bf16_bmm(sw.transpose(1, 2), dmlp_out, fp8_ok)
            dsw = _safe_fp8_or_bf16_bmm(dmlp_out, mlp_down.transpose(1, 2), fp8_ok)
            dgu = gu
            _fused_swiglu_2d_bwd_kernel[(P, n_s_tiles)](
                gu, dsw, counts, dgu, M_cap, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            dmlp_gu = _safe_fp8_or_bf16_bmm(hmn.transpose(1, 2), dgu, fp8_ok)
            dhmn = _safe_fp8_or_bf16_bmm(dgu, mlp_gu.transpose(1, 2), fp8_ok)

            dhs = torch.empty((P, M_cap, d), device=dev, dtype=dt)
            dzc = zc
            dgp = torch.empty((P, M_cap), device=dev, dtype=dt)
            dmnw_p = torch.empty((P, n_s_tiles, d), device=dev, dtype=torch.float32)
            dgb_p = torch.empty((P, n_s_tiles, 2 * d), device=dev, dtype=torch.float32)
            _fused_gru_saferms_bwd_kernel[(P, n_s_tiles)](
                h_self, zc, gru_b, gp_c, mnw_f, rstd_gru, counts, dhm, dhmn, dgp_mlp,
                dhs, dzc, dgp, dmnw_p, dgb_p, M_cap, n_s_tiles, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S,
                GP_IS_DIST=True, num_warps=4,
            )
            dmlp_norm_w = dmnw_p.sum(dim=1).to(dtype=mnw_dt)
            dgru_b = dgb_p.sum(dim=1).to(dtype=gru_b.dtype)
            dgp_d = dgp.float().view(D, P_d, M_cap).sum(dim=1).contiguous()

            dgru_w = _safe_fp8_or_bf16_bmm(gru_in.transpose(1, 2), dzc, fp8_ok)
            dgru_in = _safe_fp8_or_bf16_bmm(dzc, gru_w.transpose(1, 2), fp8_ok)
        elif (not is_allometric) and is_prefix:
            P_hi = D_hi * P_d
            P_lo = P - P_hi
            D_lo = D - D_hi
            M_hi = M_cap
            n_s_hi = triton.cdiv(M_hi, BLOCK_S)
            n_s_lo = triton.cdiv(M_lo, BLOCK_S)

            dhs = torch.empty((P, M_cap, d), device=dev, dtype=dt)
            dgru_in = torch.empty((P, M_cap, 2 * d), device=dev, dtype=dt)
            dgp_d = torch.zeros((D, M_cap), device=dev, dtype=torch.float32)

            # Hot Bucket (`[:P_hi]`, `M_hi = M_cap`) — zero-copy slice views!
            dmlp_down_hi = _safe_fp8_or_bf16_bmm(sw.transpose(1, 2), dmlp_out[:P_hi], fp8_ok)
            dsw_hi = _safe_fp8_or_bf16_bmm(dmlp_out[:P_hi], mlp_down[:P_hi].transpose(1, 2), fp8_ok)
            dgu_hi = gu
            _fused_swiglu_2d_bwd_kernel[(P_hi, n_s_hi)](
                gu, dsw_hi, counts_hi, dgu_hi, M_hi, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            del dsw_hi
            dmlp_gu_hi = _safe_fp8_or_bf16_bmm(hmn.transpose(1, 2), dgu_hi, fp8_ok)
            dhmn_hi = _safe_fp8_or_bf16_bmm(dgu_hi, mlp_gu[:P_hi].transpose(1, 2), fp8_ok)

            dzc_hi = zc
            dgp_hi = torch.empty((P_hi, M_hi), device=dev, dtype=dt)
            dmnw_p_hi = torch.empty((P_hi, n_s_hi, d), device=dev, dtype=torch.float32)
            dgb_p_hi = torch.empty((P_hi, n_s_hi, 2 * d), device=dev, dtype=torch.float32)
            _fused_gru_saferms_bwd_kernel[(P_hi, n_s_hi)](
                h_self[:P_hi], zc, gru_b[:P_hi], gp_hi, mnw_f[:P_hi], rstd_gru, counts_hi,
                dhm[:P_hi], dhmn_hi, dgp_mlp[:P_hi],
                dhs[:P_hi], dzc_hi, dgp_hi, dmnw_p_hi, dgb_p_hi, M_hi, n_s_hi, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S,
                GP_IS_DIST=True, num_warps=4,
            )
            del dhmn_hi
            dgru_w_hi = _safe_fp8_or_bf16_bmm(gru_in[:P_hi].transpose(1, 2), dzc_hi, fp8_ok)
            if not fp8_ok:
                torch.bmm(dzc_hi, gru_w[:P_hi].transpose(1, 2), out=dgru_in[:P_hi])
            else:
                dgru_in[:P_hi].copy_(_safe_fp8_or_bf16_bmm(dzc_hi, gru_w[:P_hi].transpose(1, 2), fp8_ok))

            # Normal Bucket (`[P_hi:]`, `M_lo < M_cap`) — zero weight copies!
            dmlp_out_lo = dmlp_out[P_hi:, :M_lo, :].contiguous()
            dhm_lo = dhm[P_hi:, :M_lo, :].contiguous()
            dgp_mlp_lo = dgp_mlp[P_hi:, :M_lo].contiguous()
            h_self_lo = h_self[P_hi:, :M_lo, :].contiguous()
            gru_in_lo = gru_in[P_hi:, :M_lo, :].contiguous()

            dmlp_down_lo = _safe_fp8_or_bf16_bmm(sw_lo.transpose(1, 2), dmlp_out_lo, fp8_ok)
            dsw_lo = _safe_fp8_or_bf16_bmm(dmlp_out_lo, mlp_down[P_hi:].transpose(1, 2), fp8_ok)
            del dmlp_out_lo
            dgu_lo = gu_lo
            _fused_swiglu_2d_bwd_kernel[(P_lo, n_s_lo)](
                gu_lo, dsw_lo, counts_lo, dgu_lo, M_lo, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            del dsw_lo
            dmlp_gu_lo = _safe_fp8_or_bf16_bmm(hmn_lo.transpose(1, 2), dgu_lo, fp8_ok)
            dhmn_lo = _safe_fp8_or_bf16_bmm(dgu_lo, mlp_gu[P_hi:].transpose(1, 2), fp8_ok)

            dhs_lo = torch.empty((P_lo, M_lo, d), device=dev, dtype=dt)
            dzc_lo = zc_lo
            dgp_lo = torch.empty((P_lo, M_lo), device=dev, dtype=dt)
            dmnw_p_lo = torch.empty((P_lo, n_s_lo, d), device=dev, dtype=torch.float32)
            dgb_p_lo = torch.empty((P_lo, n_s_lo, 2 * d), device=dev, dtype=torch.float32)
            _fused_gru_saferms_bwd_kernel[(P_lo, n_s_lo)](
                h_self_lo, zc_lo, gru_b[P_hi:], gp_lo, mnw_f[P_hi:], rstd_gru_lo, counts_lo,
                dhm_lo, dhmn_lo, dgp_mlp_lo,
                dhs_lo, dzc_lo, dgp_lo, dmnw_p_lo, dgb_p_lo, M_lo, n_s_lo, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S,
                GP_IS_DIST=True, num_warps=4,
            )
            del h_self_lo, dhm_lo, dhmn_lo, dgp_mlp_lo
            dgru_w_lo = _safe_fp8_or_bf16_bmm(gru_in_lo.transpose(1, 2), dzc_lo, fp8_ok)
            dgru_in_lo = _safe_fp8_or_bf16_bmm(dzc_lo, gru_w[P_hi:].transpose(1, 2), fp8_ok)
            del gru_in_lo

            dmlp_down = torch.cat([dmlp_down_hi, dmlp_down_lo], dim=0)
            del dmlp_down_hi, dmlp_down_lo
            dmlp_gu = torch.cat([dmlp_gu_hi, dmlp_gu_lo], dim=0)
            del dmlp_gu_hi, dmlp_gu_lo
            dmlp_norm_w = torch.cat([dmnw_p_hi.sum(dim=1), dmnw_p_lo.sum(dim=1)], dim=0).to(dtype=mnw_dt)
            del dmnw_p_hi, dmnw_p_lo
            dgru_b = torch.cat([dgb_p_hi.sum(dim=1), dgb_p_lo.sum(dim=1)], dim=0).to(dtype=gru_b.dtype)
            del dgb_p_hi, dgb_p_lo
            dgru_w = torch.cat([dgru_w_hi, dgru_w_lo], dim=0)
            del dgru_w_hi, dgru_w_lo

            dhs[P_hi:, :M_lo, :].copy_(dhs_lo)
            del dhs_lo
            dgp_d[:D_hi].copy_(dgp_hi.float().view(D_hi, P_d, M_hi).sum(dim=1))
            dgp_d[D_hi:, :M_lo].copy_(dgp_lo.float().view(D_lo, P_d, M_lo).sum(dim=1))
            del dgp_hi, dgp_lo
            dgru_in[P_hi:, :M_lo, :].copy_(dgru_in_lo)
            del dgru_in_lo
        else:
            P_hi = D_hi * P_d
            P_lo = P - P_hi
            D_lo = D - D_hi
            M_hi = M_cap
            n_s_hi = triton.cdiv(M_hi, BLOCK_S)
            n_s_lo = triton.cdiv(M_lo, BLOCK_S)

            # Hot Bucket (`P_hi`, `M_hi = M_cap`) — lazy staged `index_select` to minimize peak VRAM!
            dmlp_out_hi = dmlp_out.index_select(0, col_hi)
            mlp_down_hi = mlp_down.index_select(0, col_hi)
            dmlp_down_hi = _safe_fp8_or_bf16_bmm(sw.transpose(1, 2), dmlp_out_hi, fp8_ok)
            dsw_hi = _safe_fp8_or_bf16_bmm(dmlp_out_hi, mlp_down_hi.transpose(1, 2), fp8_ok)
            del dmlp_out_hi, mlp_down_hi
            dgu_hi = gu
            _fused_swiglu_2d_bwd_kernel[(P_hi, n_s_hi)](
                gu, dsw_hi, counts_hi, dgu_hi, M_hi, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            del dsw_hi
            mlp_gu_hi = mlp_gu.index_select(0, col_hi)
            dmlp_gu_hi = _safe_fp8_or_bf16_bmm(hmn.transpose(1, 2), dgu_hi, fp8_ok)
            dhmn_hi = _safe_fp8_or_bf16_bmm(dgu_hi, mlp_gu_hi.transpose(1, 2), fp8_ok)
            del mlp_gu_hi

            dhm_hi = dhm.index_select(0, col_hi)
            dgp_mlp_hi = dgp_mlp.index_select(0, col_hi)
            gru_b_hi = gru_b.index_select(0, col_hi)
            mnw_hi = mnw_f.index_select(0, col_hi)
            h_self_hi = h_self.index_select(0, col_hi)
            dhs_hi = torch.empty((P_hi, M_hi, d), device=dev, dtype=dt)
            dzc_hi = zc
            dgp_hi = torch.empty((P_hi, M_hi), device=dev, dtype=dt)
            dmnw_p_hi = torch.empty((P_hi, n_s_hi, d), device=dev, dtype=torch.float32)
            dgb_p_hi = torch.empty((P_hi, n_s_hi, 2 * d), device=dev, dtype=torch.float32)
            _fused_gru_saferms_bwd_kernel[(P_hi, n_s_hi)](
                h_self_hi, zc, gru_b_hi, gp_hi, mnw_hi, rstd_gru, counts_hi, dhm_hi, dhmn_hi, dgp_mlp_hi,
                dhs_hi, dzc_hi, dgp_hi, dmnw_p_hi, dgb_p_hi, M_hi, n_s_hi, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S,
                GP_IS_DIST=True, num_warps=4,
            )
            del h_self_hi, gru_b_hi, mnw_hi, dhm_hi, dhmn_hi, dgp_mlp_hi
            gru_in_hi = gru_in.index_select(0, col_hi)
            gru_w_hi = gru_w.index_select(0, col_hi)
            dgru_w_hi = _safe_fp8_or_bf16_bmm(gru_in_hi.transpose(1, 2), dzc_hi, fp8_ok)
            dgru_in_hi = _safe_fp8_or_bf16_bmm(dzc_hi, gru_w_hi.transpose(1, 2), fp8_ok)
            del gru_in_hi, gru_w_hi

            # Normal Bucket (`P_lo`, `M_lo < M_cap`) — free full `dmlp_out/dhm/dgp_mlp` as soon as sliced!
            dmlp_out_lo = dmlp_out.index_select(0, col_lo)[:, :M_lo, :].contiguous()
            del dmlp_out
            mlp_down_lo = mlp_down.index_select(0, col_lo)
            dmlp_down_lo = _safe_fp8_or_bf16_bmm(sw_lo.transpose(1, 2), dmlp_out_lo, fp8_ok)
            dsw_lo = _safe_fp8_or_bf16_bmm(dmlp_out_lo, mlp_down_lo.transpose(1, 2), fp8_ok)
            del dmlp_out_lo, mlp_down_lo
            dgu_lo = gu_lo
            _fused_swiglu_2d_bwd_kernel[(P_lo, n_s_lo)](
                gu_lo, dsw_lo, counts_lo, dgu_lo, M_lo, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            del dsw_lo
            mlp_gu_lo = mlp_gu.index_select(0, col_lo)
            dmlp_gu_lo = _safe_fp8_or_bf16_bmm(hmn_lo.transpose(1, 2), dgu_lo, fp8_ok)
            dhmn_lo = _safe_fp8_or_bf16_bmm(dgu_lo, mlp_gu_lo.transpose(1, 2), fp8_ok)
            del mlp_gu_lo

            dhm_lo = dhm.index_select(0, col_lo)[:, :M_lo, :].contiguous()
            del dhm
            dgp_mlp_lo = dgp_mlp.index_select(0, col_lo)[:, :M_lo].contiguous()
            del dgp_mlp
            gru_b_lo = gru_b.index_select(0, col_lo)
            mnw_lo = mnw_f.index_select(0, col_lo)
            h_self_lo = h_self.index_select(0, col_lo).narrow(1, 0, M_lo).contiguous()
            gru_in_lo = gru_in.index_select(0, col_lo).narrow(1, 0, M_lo).contiguous()
            gru_w_lo = gru_w.index_select(0, col_lo)

            dhs_lo = torch.empty((P_lo, M_lo, d), device=dev, dtype=dt)
            dzc_lo = zc_lo
            dgp_lo = torch.empty((P_lo, M_lo), device=dev, dtype=dt)
            dmnw_p_lo = torch.empty((P_lo, n_s_lo, d), device=dev, dtype=torch.float32)
            dgb_p_lo = torch.empty((P_lo, n_s_lo, 2 * d), device=dev, dtype=torch.float32)
            _fused_gru_saferms_bwd_kernel[(P_lo, n_s_lo)](
                h_self_lo, zc_lo, gru_b_lo, gp_lo, mnw_lo, rstd_gru_lo, counts_lo, dhm_lo, dhmn_lo, dgp_mlp_lo,
                dhs_lo, dzc_lo, dgp_lo, dmnw_p_lo, dgb_p_lo, M_lo, n_s_lo, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S,
                GP_IS_DIST=True, num_warps=4,
            )
            del h_self_lo, gru_b_lo, mnw_lo, dhm_lo, dhmn_lo, dgp_mlp_lo
            dgru_w_lo = _safe_fp8_or_bf16_bmm(gru_in_lo.transpose(1, 2), dzc_lo, fp8_ok)
            dgru_in_lo = _safe_fp8_or_bf16_bmm(dzc_lo, gru_w_lo.transpose(1, 2), fp8_ok)
            del gru_in_lo, gru_w_lo

            # Unpermute parameter & activation grads back to original `[P, ...]` layout
            dmlp_down = torch.empty_like(mlp_down)
            dmlp_down.index_copy_(0, col_hi, dmlp_down_hi)
            dmlp_down.index_copy_(0, col_lo, dmlp_down_lo)
            del dmlp_down_hi, dmlp_down_lo

            dmlp_gu = torch.empty_like(mlp_gu)
            dmlp_gu.index_copy_(0, col_hi, dmlp_gu_hi)
            dmlp_gu.index_copy_(0, col_lo, dmlp_gu_lo)
            del dmlp_gu_hi, dmlp_gu_lo

            dmlp_norm_w = torch.empty((P, d), device=dev, dtype=mnw_dt)
            dmlp_norm_w.index_copy_(0, col_hi, dmnw_p_hi.sum(dim=1).to(dtype=mnw_dt))
            dmlp_norm_w.index_copy_(0, col_lo, dmnw_p_lo.sum(dim=1).to(dtype=mnw_dt))
            del dmnw_p_hi, dmnw_p_lo

            dgru_b = torch.empty_like(gru_b)
            dgru_b.index_copy_(0, col_hi, dgb_p_hi.sum(dim=1).to(dtype=gru_b.dtype))
            dgru_b.index_copy_(0, col_lo, dgb_p_lo.sum(dim=1).to(dtype=gru_b.dtype))
            del dgb_p_hi, dgb_p_lo

            dgru_w = torch.empty_like(gru_w)
            dgru_w.index_copy_(0, col_hi, dgru_w_hi)
            dgru_w.index_copy_(0, col_lo, dgru_w_lo)
            del dgru_w_hi, dgru_w_lo

            dhs = torch.empty((P, M_cap, d), device=dev, dtype=dt)
            dhs.index_copy_(0, col_hi, dhs_hi)
            dhs.narrow(1, 0, M_lo).index_copy_(0, col_lo, dhs_lo)
            del dhs_hi, dhs_lo

            dgp_d = torch.zeros((D, M_cap), device=dev, dtype=torch.float32)
            dgp_d.index_copy_(0, d_hi_idx, dgp_hi.float().view(D_hi, P_d, M_hi).sum(dim=1))
            dgp_d.narrow(1, 0, M_lo).index_copy_(0, d_lo_idx, dgp_lo.float().view(D_lo, P_d, M_lo).sum(dim=1))
            del dgp_hi, dgp_lo

            dgru_in = torch.empty((P, M_cap, 2 * d), device=dev, dtype=dt)
            dgru_in.index_copy_(0, col_hi, dgru_in_hi)
            dgru_in.narrow(1, 0, M_lo).index_copy_(0, col_lo, dgru_in_lo)
            del dgru_in_hi, dgru_in_lo

        # V8 Direction-D: Direct `dtop_gates` gather from `dgp_d` (ZERO `_TritonGatePackFn`!)
        dtop_gates = torch.empty((M, k_act), device=dev, dtype=dt)
        _r117_route_gate_bwd_kernel[(triton.cdiv(M, 256),)](
            dgp_d, top_d_c, slot_of_dm, dtop_gates,
            M, M_cap, K_ACT=k_act, BLOCK_M=256, num_warps=4,
        )

        # 5. V6/V9 Zero-Materialization Dendritic & Fused `dedge_w/dedge_b` Backward!
        dhns_cat = torch.empty((P, M_cap, d), device=dev, dtype=dt)
        dma_cat = torch.empty((P, M_cap, d), device=dev, dtype=dt)
        drl = torch.empty((P, M_cap, 3), device=dev, dtype=dt)

        if use_k16_dend:
            N_SP_D = 16
            dap_lat = torch.empty((P, M_cap, dend_r), device=dev, dtype=dt)
            dgam_p = torch.empty((P, N_SP_D, d), device=dev, dtype=torch.float32)
            ddv_p = torch.empty((P, N_SP_D, dend_r, d), device=dev, dtype=torch.float32)
            _fused_dend_cat_k16_bwd_kernel[(P, N_SP_D)](
                msg_agg, ap_lat, dv_c, dend_gam_f, dgru_in, counts,
                dhns_cat, dma_cat, dap_lat, dgam_p, ddv_p,
                M_cap, N_SPLITS=N_SP_D, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, USE_IEEE=use_ieee, DEND_R=dend_r, num_warps=4, num_stages=st_tc_bwd,
            )
            ddend_gamma = dgam_p.sum(dim=1).to(dtype=dgam_dt)
            ddend_v = ddv_p.sum(dim=1).to(dtype=dv_c.dtype)

            ddu_p = torch.empty((P, N_SP_D, d, dend_r), device=dev, dtype=torch.float32)
            dew_p = torch.empty((P, N_SP_D, d, 3), device=dev, dtype=torch.float32)
            deb_p = torch.empty((P, N_SP_D, 3), device=dev, dtype=torch.float32)
            _fused_3nbr_dm_drl_k16_bwd_kernel[(P, N_SP_D)](
                dma_cat, dhns_cat, msg_agg, hn_self, dap_lat, du_c,
                hn, rp, in_nbrs, tok_idx_2d, counts, drl, ddu_p, dew_p, deb_p,
                M, M_cap, N_SPLITS=N_SP_D, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, USE_IEEE=use_ieee, DEND_R=dend_r, num_warps=4, num_stages=st_tc_bwd,
            )
            ddend_u = ddu_p.sum(dim=1).to(dtype=du_c.dtype)
            dedge_w = dew_p.sum(dim=1).to(dtype=ew_c.dtype)
            dedge_b = deb_p.sum(dim=1).to(dtype=drl.dtype)
            dm_ap_in_dummy = torch.empty((1,), device=dev, dtype=dt)
        else:
            dgpre = torch.empty((P, M_cap, d), device=dev, dtype=dt)
            dgam_p = torch.empty((P, n_s_tiles, d), device=dev, dtype=torch.float32)
            _fused_dend_cat_bwd_kernel[(P, n_s_tiles)](
                msg_agg, g_pre, dend_gam_f, dgru_in, counts, dhns_cat, dma_cat, dgpre, dgam_p,
                M_cap, n_s_tiles, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, num_warps=4,
            )
            ddend_gamma = dgam_p.sum(dim=1).to(dtype=dgam_dt)
            ddend_v = torch.bmm(ap_lat.transpose(1, 2), dgpre)
            dap_lat = torch.bmm(dgpre, dv_c.transpose(1, 2))
            ddend_u = torch.bmm(m_ap_in.transpose(1, 2), dap_lat)
            dm_ap_in_dummy = torch.bmm(dap_lat, du_c.transpose(1, 2))
            _fused_3nbr_dm_drl_bwd_kernel[(P, n_s_tiles)](
                dma_cat, dm_ap_in_dummy, hn, rp, in_nbrs, tok_idx_2d, counts, drl,
                M, M_cap, P_d=P_d, d=d, BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D,
            )
            dedge_w = torch.bmm(hn_self.transpose(1, 2), drl)
            dedge_b = drl.sum(dim=1)

        # 6. SUPER-KERNEL 2 (V9: swept bm=128, warps=8 + direct `[M, W, d]` dl0!)
        bm_csr = 32 if (use_ieee or is_sm75) else 128
        nw_csr = 4 if (use_ieee or is_sm75) else 8
        n_m_csr = triton.cdiv(M, bm_csr)
        dh_tot = torch.empty_like(h_pre)
        dl0 = torch.empty((M, W, d), device=dev, dtype=dt)
        dnw_pre_p = torch.empty((P, n_m_csr, d), device=dev, dtype=torch.float32)
        _fused_csr_disjoint_norm_bwd_kernel[(P, n_m_csr)](
            dhns_cat, dm_ap_in_dummy, drl, ew_c,
            dma_cat, rp, out_row_ptr, out_dst, out_slot, slot_of_dm,
            dhs, go_inact, h_pre, nw_f, rstd_pre,
            dh_tot, dl0, dnw_pre_p,
            M, M_cap, n_m_csr, W_l0=W, P_d=P_d, D_COL=d, BLOCK_M=bm_csr,
            HAS_DM_AP=(not use_k16_dend), L0_IS_MWD=True, num_warps=nw_csr,
        )
        dnorm_w = (dnw_post + dnw_pre_p.sum(dim=1)).to(dtype=nw_dt)

        # 7. Axon backward (`dax`, `dgain`, `dp`) from `dh_tot`
        p_T_exp = p_c.t().unsqueeze(0).expand(P, D_sym, M)
        dax_unscaled = torch.bmm(p_T_exp, dh_tot)
        if HAS_TRITON and dt == torch.bfloat16 and not use_ieee:
            dgain, dax = fused_axon_bwd_dgain_scale(dax_unscaled, ax_c, g_c, g_dt)
        else:
            dgain = (dax_unscaled.float() * ax_c.float()).sum().to(dtype=g_dt)
            dax = dax_unscaled * g_c.to(dtype=dt)

        if is_sm75:
            dp_acc = torch.zeros((M, D_sym), device=dev, dtype=torch.float32)
            for p0 in range(0, P, 40):
                p1 = min(P, p0 + 40)
                dp_acc.add_(torch.bmm(dh_tot[p0:p1], ax_c[p0:p1].transpose(1, 2)).float().sum(dim=0))
            dp = (dp_acc * g_c).to(dtype=p_c.dtype)
        else:
            P_CHUNK = 64 if (P >= 256 and M >= 2048) else (32 if (P >= 128 and M >= 1024) else 16)
            n_ps = triton.cdiv(P, P_CHUNK)
            dp_bm = 16 if use_ieee else 64
            dp_bk = 64 if (D_sym % 64 == 0) else 32
            dp_bd = min(d, 128) if (d <= 128 and not use_ieee) else 64
            dp_stages = 1 if use_ieee else 2
            nw_dp = 8 if (not use_ieee and dp_bm >= 64) else 4
            dp_part = torch.empty((n_ps, M, D_sym), device=dev, dtype=torch.float32)
            _fused_axon_bwd_dp_kernel[(n_ps, triton.cdiv(M, dp_bm), triton.cdiv(D_sym, 2 * dp_bk))](
                dh_tot, ax_c, dp_part, g_c,
                P, M, P_CHUNK=P_CHUNK, D_SYM=D_sym, D_COL=d,
                BLOCK_M=dp_bm, BLOCK_K=dp_bk, BLOCK_D=dp_bd, USE_IEEE=use_ieee, num_warps=nw_dp, num_stages=dp_stages,
            )
            dp = dp_part.sum(dim=0).to(dtype=p_c.dtype)

        fixed_grads = (
            dh_tot, dp, dax, dgain, dl0, dtop_gates,
            dedge_w, dedge_b, ddend_u, ddend_v, ddend_gamma,
            dgru_w, dgru_b, dmlp_norm_w, dmlp_gu, dmlp_down, dnorm_w, dcol_align,
            None, None, None, None,
            None,
            None, None, None,
            None, None, None, None, None, None,
            dmlp_gu_slow, dmlp_down_slow,
        )
        if wsum4_mode == 2:
            return (*fixed_grads, *dlinks_out, *dphs_prev_out, dph_last)
        return fixed_grads


def _r117_v5_fused_tick(
    h_sub: torch.Tensor,
    p_sub_dt: torch.Tensor,
    axon_P_dt: torch.Tensor,
    axon_g: torch.Tensor,
    l0_re: torch.Tensor,
    router_scores: torch.Tensor,
    model,
    edge_w_dt, edge_b_dt, dend_u_dt, dend_v_dt,
    gru_w_dt, gru_b_dt, mlp_gu_dt, mlp_down_dt, col_align_dt,
    emit_next_dist: bool,
    wsum4_mode: int = 0,
    tick_id: int = -1,
    pmd_box: Optional[Dict[int, torch.Tensor]] = None,
    wsum_bwd_box: Optional[Dict[str, Any]] = None,
    top2_grad_box: Optional[Dict[int, tuple]] = None,
    links: Optional[List[torch.Tensor]] = None,
    phs: Optional[List[torch.Tensor]] = None,
    use_safe_fp8: bool = False,
    accum_homeo_cnt: bool = False,
    top_d_override: Optional[torch.Tensor] = None,
    top_gates_override: Optional[torch.Tensor] = None,
    n_dist_rag_override: Optional[int] = None,
):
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

    P, M, d = h_sub.shape
    D = model.cfg.n_districts
    k_act = model.cfg.k_active_districts
    P_d = P // D
    dt = h_sub.dtype

    if top_d_override is not None and top_gates_override is not None:
        top_d_i32 = top_d_override.to(torch.int32).contiguous()
        top_gates = top_gates_override.to(dtype=dt).contiguous()
    else:
        top_vals, top_d = torch.topk(router_scores, k=k_act, dim=-1)
        top_gates = torch.sigmoid(top_vals).to(dtype=dt)
        top_d_i32 = top_d.to(torch.int32).contiguous()

    if isinstance(mlp_gu_dt, tuple):
        mlp_gu_fast_dt, mlp_gu_slow_dt = mlp_gu_dt
        mlp_down_fast_dt, mlp_down_slow_dt = mlp_down_dt
    else:
        mlp_gu_fast_dt, mlp_gu_slow_dt = mlp_gu_dt, None
        mlp_down_fast_dt, mlp_down_slow_dt = mlp_down_dt, None

    extra_args = (*(links or ()), *(phs or ())) if wsum4_mode == 2 else ()
    try:
        if n_dist_rag_override is not None:
            _PENDING_N_DIST_RAG_BY_DEV[h_sub.device] = int(n_dist_rag_override)
        out_res = _R117FusedTickFn.apply(
            h_sub, p_sub_dt, axon_P_dt, axon_g, l0_re, top_gates,
            edge_w_dt, edge_b_dt, dend_u_dt, dend_v_dt, model.dend_gamma,
            gru_w_dt, gru_b_dt, model.mlp_norm_w, mlp_gu_fast_dt, mlp_down_fast_dt, model.norm_w, col_align_dt,
            model.in_nbrs, csr_out[0], csr_out[1], csr_out[2],
            top_d_i32,
            D, P_d, emit_next_dist,
            wsum4_mode, tick_id,
            pmd_box, wsum_bwd_box, top2_grad_box,
            bool(use_safe_fp8),
            mlp_gu_slow_dt, mlp_down_slow_dt,
            *extra_args,
        )
        cnt_gpu = _LAST_COUNTS_BY_DEV.pop(h_sub.device, None)
        if accum_homeo_cnt and cnt_gpu is not None and model.training and torch.is_grad_enabled() and getattr(model, "use_homeostatic_districts", False):
            model._homeo_acc_cnt_sum.add_(cnt_gpu.float())
        return out_res
    except BaseException:
        _PENDING_N_DIST_RAG_BY_DEV.pop(h_sub.device, None)
        if pmd_box is not None:
            pmd_box.clear()
        if wsum_bwd_box is not None:
            wsum_bwd_box.clear()
        if top2_grad_box is not None:
            top2_grad_box.clear()
        raise


def _prepare_hoisted_wy_tensors_raw(
    B_init: torch.Tensor,
    v: torch.Tensor,
    e: torch.Tensor,
    log_g: torch.Tensor,
    incl_tril: torch.Tensor,
    bnk: int,
    C: int,
    d_sub: int,
    tc_dt: torch.dtype,
    stride: int = 1,
):
    B_init_T_tc = B_init.reshape(bnk, d_sub, d_sub).to(tc_dt).transpose(1, 2).contiguous()
    v_tc = v.permute(0, 1, 3, 2, 4).reshape(bnk, C, d_sub).to(tc_dt).contiguous()
    e_T_tc = e.permute(0, 1, 3, 2, 4).reshape(bnk, C, d_sub).to(tc_dt).transpose(1, 2).contiguous()
    lg_f = log_g.permute(0, 1, 3, 2).reshape(bnk, C).contiguous()
    g_cur = torch.exp(lg_f).unsqueeze(-1)
    diff_inc = (lg_f.unsqueeze(-1) - lg_f.unsqueeze(-2)).masked_fill(~incl_tril.view(1, C, C), -1e30)
    exp_diff_inc = torch.exp(diff_inc)
    if stride > 1:
        g_cur = g_cur[:, stride - 1 :: stride, :].contiguous()
        exp_diff_inc = exp_diff_inc[:, stride - 1 :: stride, :].contiguous()
    return B_init_T_tc, v_tc, e_T_tc, g_cur, exp_diff_inc


def _prepare_hoisted_wy_pack(wy_pack: dict, dev: torch.device, tc_dt: torch.dtype, hoist_fn=None) -> dict:
    bsz, seq_len, L_pad, C, n_chunks, k_e, d_sub = (
        wy_pack["bsz"], wy_pack["seq_len"], wy_pack["L_pad"], wy_pack["C"],
        wy_pack["n_chunks"], wy_pack["k_e"], wy_pack["d_sub"],
    )
    stride = int(wy_pack.get("stride", 1))
    bnk = bsz * n_chunks * k_e
    _, incl_tril, _ = _get_wy_masks(dev, C)
    # Preserve cancellation between initial state and updates at large beta.
    tc_dt = torch.float32
    fn = hoist_fn if hoist_fn is not None else _prepare_hoisted_wy_tensors_raw
    B_init_T_tc, v_tc, e_T_tc, g_cur, exp_diff_inc = fn(
        wy_pack["B_init"], wy_pack["v"], wy_pack["e"], wy_pack["log_g"],
        incl_tril, bnk, C, d_sub, tc_dt, stride,
    )
    return {
        **wy_pack,
        "C": C // stride,
        "L_pad": L_pad // stride,
        "B_init_T_tc": B_init_T_tc,
        "v_tc": v_tc,
        "e_T_tc": e_T_tc,
        "g_cur": g_cur,
        "exp_diff_inc": exp_diff_inc,
        "tc_dt": tc_dt,
    }


def _apply_hoisted_wy_hop(p_in: torch.Tensor, hpack: dict) -> torch.Tensor:
    bsz, seq_len, L_pad, C, n_chunks, k_e, d_sub = (
        hpack["bsz"], hpack["seq_len"], hpack["L_pad"], hpack["C"],
        hpack["n_chunks"], hpack["k_e"], hpack["d_sub"],
    )
    tc_dt = hpack["tc_dt"]
    m_tok = bsz * seq_len
    p_3d = p_in.view(bsz, seq_len, k_e, d_sub)
    if L_pad > seq_len:
        p_3d = F.pad(p_3d, (0, 0, 0, 0, 0, L_pad - seq_len))
    p_tc = p_3d.view(bsz, n_chunks, C, k_e, d_sub).permute(0, 1, 3, 2, 4).reshape(bsz * n_chunks * k_e, C, d_sub).to(tc_dt)
    with torch.autocast(device_type=p_tc.device.type, enabled=False):
        term_init = hpack["g_cur"] * torch.bmm(p_tc, hpack["B_init_T_tc"]).float()
        pe_scores = torch.bmm(p_tc, hpack["e_T_tc"]).float()
        att_wy = (hpack["exp_diff_inc"] * pe_scores).to(tc_dt)
        term_intra = torch.bmm(att_wy, hpack["v_tc"]).float()
    out = (term_init + term_intra).view(bsz, n_chunks, k_e, C, d_sub).permute(0, 1, 3, 2, 4).reshape(bsz, L_pad, k_e * d_sub)
    return out[:, :seq_len, :].reshape(m_tok, k_e * d_sub)


def _r117_v4_cortical_step_with_norm(
    h_fresh: torch.Tensor,
    hn: torch.Tensor,
    router_scores: torch.Tensor,
    model,
    edge_w_dt, edge_b_dt, dend_u_dt, dend_v_dt,
    gru_w_dt, gru_b_dt, mlp_gu_dt, mlp_down_dt,
    active_mask_override: Optional[torch.Tensor] = None,
    active_gates_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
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

    P, M, d = h_fresh.shape
    D = model.cfg.n_districts
    k_act = model.cfg.k_active_districts
    P_d = P // D
    dt = h_fresh.dtype

    if active_mask_override is not None and active_gates_override is not None:
        is_act_i32 = active_mask_override.t().to(torch.int32).contiguous()
        counts = is_act_i32.sum(dim=1, dtype=torch.int32).contiguous()
        max_c = int(counts.max().item())
        if max_c == 0:
            return h_fresh, _TritonSafeRMSNormToPMDFn.apply(h_fresh, model.norm_w)
        M_cap = max(max_c, min(M, max(16, ((max_c + 15) // 16) * 16)))
        slot_zero = torch.cumsum(is_act_i32, dim=1, dtype=torch.int32) - 1
        slot_of_dm = torch.where(is_act_i32 == 1, slot_zero, torch.full_like(slot_zero, -1)).contiguous()
        m_flat_l, d_flat_l = torch.nonzero(active_mask_override, as_tuple=True)
        s_flat = slot_zero[d_flat_l, m_flat_l]
        tok_idx = torch.zeros((D * M_cap,), device=h_fresh.device, dtype=torch.int32)
        tok_idx[d_flat_l * M_cap + s_flat.to(torch.long)] = m_flat_l.to(torch.int32)
        tok_idx_2d = tok_idx.view(D, M_cap).contiguous()
        gate_pack = torch.zeros((D * M_cap,), device=h_fresh.device, dtype=dt)
        gate_pack[d_flat_l * M_cap + s_flat.to(torch.long)] = active_gates_override[m_flat_l, d_flat_l].to(dtype=dt)
        gate_p = gate_pack.view(D, 1, M_cap, 1).expand(D, P_d, M_cap, 1).reshape(P, M_cap, 1)
    else:
        top_vals, top_d = torch.topk(router_scores, k=k_act, dim=-1)
        top_gates = torch.sigmoid(top_vals).to(dtype=dt)

        is_act_i32 = torch.zeros((D, M), device=h_fresh.device, dtype=torch.int32)
        is_act_i32.scatter_(0, top_d.t(), 1)
        counts = is_act_i32.sum(dim=1, dtype=torch.int32).contiguous()
        max_c = int(counts.max().item())
        if max_c == 0:
            return h_fresh, _TritonSafeRMSNormToPMDFn.apply(h_fresh, model.norm_w)
        M_cap = max(max_c, min(M, max(16, ((max_c + 15) // 16) * 16)))

        slot_zero = torch.cumsum(is_act_i32, dim=1, dtype=torch.int32) - 1
        slot_of_dm = torch.where(is_act_i32 == 1, slot_zero, torch.full_like(slot_zero, -1)).contiguous()
        d_flat = top_d.reshape(-1)
        m_flat = torch.arange(M, device=h_fresh.device, dtype=torch.int32).unsqueeze(1).expand(M, k_act).reshape(-1)
        s_flat = slot_zero[d_flat, m_flat]

        tok_idx = torch.zeros((D * M_cap,), device=h_fresh.device, dtype=torch.int32)
        tok_idx[d_flat * M_cap + s_flat.to(torch.long)] = m_flat
        tok_idx_2d = tok_idx.view(D, M_cap).contiguous()

        gate_pack = _TritonGatePackFn.apply(top_gates, top_d.to(torch.int32), s_flat, D, M_cap)
        gate_p = gate_pack.view(D, 1, M_cap, 1).expand(D, P_d, M_cap, 1).reshape(P, M_cap, 1)

    if isinstance(mlp_gu_dt, tuple):
        gu_f, gu_s = mlp_gu_dt
        dn_f, dn_s = mlp_down_dt
        return _R117ExactCorticalStepWithNormFn.apply(
            h_fresh, hn, gate_p,
            edge_w_dt, edge_b_dt, dend_u_dt, dend_v_dt, model.dend_gamma,
            gru_w_dt, gru_b_dt, model.mlp_norm_w, gu_f, dn_f, model.norm_w,
            model.in_nbrs, csr_out[0], csr_out[1], csr_out[2],
            tok_idx_2d, counts, slot_of_dm, P_d,
            True,
            gu_s, dn_s,
        )
    return _R117ExactCorticalStepWithNormFn.apply(
        h_fresh, hn, gate_p,
        edge_w_dt, edge_b_dt, dend_u_dt, dend_v_dt, model.dend_gamma,
        gru_w_dt, gru_b_dt, model.mlp_norm_w, mlp_gu_dt, mlp_down_dt, model.norm_w,
        model.in_nbrs, csr_out[0], csr_out[1], csr_out[2],
        tok_idx_2d, counts, slot_of_dm, P_d,
        True,
    )


def _tick_ctrl_and_l0_raw(
    dist_feat, ctx32_s, x_s, p_sub, z_sub,
    B_init_T_tc, v_tc, e_T_tc, g_cur, exp_diff_inc,
    w_ac, w_hg, b_hg, w_pr, w_cs0, b_cs0, w_cs2, b_cs2,
    w_dr, b_dr, w_p2l0,
    w_td, b_td, w_eil0, err_gain,
    bsz: int, seq_len: int, L_pad: int, C: int, n_chunks: int,
    k_e: int, d_sub: int, W: int, d: int, use_rb: bool, amp_dt: torch.dtype,
    w_hrg: Optional[torch.Tensor] = None,
    b_hrg: Optional[torch.Tensor] = None,
    use_bt_head_selective_recall: bool = False,
    q_bt_query: Optional[torch.Tensor] = None,
    h_ctrl_precomp: Optional[torch.Tensor] = None,
):
    m_tok = bsz * seq_len
    h_ctrl = F.linear(dist_feat, w_ac.to(dtype=dist_feat.dtype)).float() if h_ctrl_precomp is None else h_ctrl_precomp
    ctrl32 = torch.cat([h_ctrl, ctx32_s, p_sub, z_sub], dim=-1)

    q_src = p_sub if q_bt_query is None else q_bt_query
    p_3d = q_src.view(bsz, seq_len, k_e, d_sub)
    if L_pad > seq_len:
        p_3d = F.pad(p_3d, (0, 0, 0, 0, 0, L_pad - seq_len))
    p_tc = p_3d.view(bsz, n_chunks, C, k_e, d_sub).permute(0, 1, 3, 2, 4).reshape(bsz * n_chunks * k_e, C, d_sub).to(B_init_T_tc.dtype)
    with torch.autocast(device_type=p_tc.device.type, enabled=False):
        term_init = g_cur * torch.bmm(p_tc, B_init_T_tc).float()
        pe_scores = torch.bmm(p_tc, e_T_tc).float()
        att_wy = (exp_diff_inc * pe_scores).to(v_tc.dtype)
        term_intra = torch.bmm(att_wy, v_tc).float()
    raw_hop = (term_init + term_intra).view(bsz, n_chunks, k_e, C, d_sub).permute(0, 1, 3, 2, 4).reshape(bsz, L_pad, k_e * d_sub)[:, :seq_len, :].reshape(m_tok, k_e * d_sub)

    if use_bt_head_selective_recall and w_hrg is not None and b_hrg is not None:
        n_hg, n_hrg, n_pr, n_cs0, n_dr = w_hg.size(0), w_hrg.size(0), w_pr.size(0), w_cs0.size(0), w_dr.size(0)
        w_ctrl_cat = torch.cat([w_hg.float(), w_hrg.float(), w_pr.float(), w_cs0.float(), w_dr.float()], dim=0)
        ctrl_out = F.linear(ctrl32, w_ctrl_cat)
        hg_raw, hrg_raw, pr_raw, cs0_raw, dr_raw = ctrl_out.split([n_hg, n_hrg, n_pr, n_cs0, n_dr], dim=-1)
        raw_hop_h = raw_hop.view(m_tok, k_e, d_sub)
        p_hop_h = raw_hop_h * torch.rsqrt((raw_hop_h * raw_hop_h).sum(dim=-1, keepdim=True) + 0.05)
        g_adv_h = torch.sigmoid(hg_raw + b_hg.float()).unsqueeze(-1)
        w_read_h = (2.0 * torch.sigmoid(hrg_raw + b_hrg.float())).unsqueeze(-1)
        p_sub_h = p_sub.view(m_tok, k_e, d_sub)
        p_new_h = (1.0 - g_adv_h) * p_sub_h + g_adv_h * w_read_h * p_hop_h
        p_new = F.normalize(p_new_h.reshape(m_tok, k_e * d_sub) + 0.15 * pr_raw, dim=-1, eps=1e-5)
    else:
        hn_sq = (raw_hop * raw_hop).sum(dim=-1, keepdim=True)
        hn_denom = hn_sq + 4e-6
        p_hop = (torch.sqrt(hn_sq + 1e-12) / hn_denom) * raw_hop + (4e-6 / hn_denom) * p_sub

        # V9 Fusion-4: 4 separate `F.linear(ctrl32, ...)` -> 1 fused `F.linear(ctrl32, W_ctrl_cat)`!
        n_hg, n_pr, n_cs0, n_dr = w_hg.size(0), w_pr.size(0), w_cs0.size(0), w_dr.size(0)
        w_ctrl_cat = torch.cat([w_hg.float(), w_pr.float(), w_cs0.float(), w_dr.float()], dim=0)
        ctrl_out = F.linear(ctrl32, w_ctrl_cat)
        hg_raw, pr_raw, cs0_raw, dr_raw = ctrl_out.split([n_hg, n_pr, n_cs0, n_dr], dim=-1)
        g_adv = torch.sigmoid(hg_raw + b_hg.float())
        p_new = F.normalize((1.0 - g_adv) * p_sub + g_adv * p_hop + 0.15 * pr_raw, dim=-1, eps=1e-5)
    cs_h = F.silu(cs0_raw + b_cs0.float())
    z_new = z_sub - F.linear(cs_h, w_cs2.float(), b_cs2.float())
    dist_scores = dr_raw + b_dr.float()

    pz_dt = torch.cat([p_new, z_new], dim=-1).to(dtype=amp_dt)
    l0_base = F.linear(pz_dt, w_p2l0.to(dtype=amp_dt))
    if use_rb:
        pred_x = F.linear(dist_feat.detach(), w_td.detach().to(dtype=amp_dt), b_td.detach().to(dtype=amp_dt))
        err_vec = x_s - pred_x
        err_energy = err_vec.float().pow(2).mean(dim=-1).add(1e-8).sqrt()
        # V9: emit directly in `[M, W, d]` — ZERO `.permute(1, 0, 2).contiguous()`!
        l0_re = (l0_base + torch.tanh(err_gain).to(dtype=amp_dt) * F.linear(err_vec, w_eil0.to(dtype=amp_dt))).view(m_tok, W, d)
    else:
        err_energy = torch.zeros((m_tok,), device=dist_feat.device, dtype=torch.float32)
        l0_re = l0_base.view(m_tok, W, d)
    return p_new, z_new, dist_scores, l0_re, err_energy


try:
    torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
    _COMPILED_TICK_CTRL_AND_L0 = torch.compile(_tick_ctrl_and_l0_raw, fullgraph=False, dynamic=False)
except Exception:
    _COMPILED_TICK_CTRL_AND_L0 = _tick_ctrl_and_l0_raw


@torch.compiler.disable
def _gather_synapses(idx_f, ter_ids, syn_w, axon_coord):
    # Repeated tokens and shared territories must sum gradients in a stable
    # order. Inductor lowers even embedding backward to atomic index_put.
    ter_t = ter_ids[idx_f]
    return ter_t, F.embedding(idx_f, syn_w), F.embedding(ter_t, axon_coord)


def _precortical_pre_hub_raw(
    x_raw, idx_f, ter_ids, syn_w, axon_coord,
    in_norm_w, w_kin, w_sr, w_hwq, hub_slot_keys, hub_slot_log_temp,
    w_hwg, b_hwg, w_hwv, w_hrq, w_ahq,
    w_pw, b_pw, w_pr, b_pr,
    w_if, b_if, w_ig, b_ig, w_iu,
    doc_keep,
    bsz: int, seq_len: int, D_sym: int, K_e: int, D_sub: int, H: int, Dh: int, amp_dt: torch.dtype,
    reset_on_eos: bool = False, eos_token_id: int = 0,
    use_hub_qk_norm: bool = False,
    init_u_prev: Optional[torch.Tensor] = None,
    init_u_prev2: Optional[torch.Tensor] = None,
    init_keep0: Optional[torch.Tensor] = None,
    use_hub_sparse_threshold: bool = False,
    hub_write_theta: Optional[torch.Tensor] = None,
):
    xr32 = x_raw.float()
    u_cur = F.rms_norm(xr32, (xr32.size(-1),), in_norm_w.float(), eps=None).to(dtype=amp_dt)
    idx_2d = idx_f.view(bsz, seq_len)
    if init_u_prev is not None:
        u0 = init_u_prev.to(dtype=amp_dt)
        u00 = init_u_prev2.to(dtype=amp_dt) if init_u_prev2 is not None else torch.zeros_like(u0)
        if init_keep0 is not None:
            k0_dt = init_keep0.to(dtype=amp_dt).unsqueeze(-1)
            u0 = u0 * k0_dt
            u00 = u00 * k0_dt
        u0_s = u0.unsqueeze(1)
        u00_s = u00.unsqueeze(1)
        if seq_len > 1:
            if reset_on_eos:
                k1 = (idx_2d[:, :-1] != eos_token_id).to(dtype=amp_dt).unsqueeze(-1)
                u_prev = torch.cat([u0_s, u_cur[:, :-1, :] * k1], dim=1)
            else:
                u_prev = torch.cat([u0_s, u_cur[:, :-1, :]], dim=1)
        else:
            u_prev = u0_s
        if seq_len > 2:
            k01 = (idx_2d[:, :1] != eos_token_id).to(dtype=amp_dt).unsqueeze(-1) if reset_on_eos else 1.0
            u_p2_1 = u0_s * k01
            if reset_on_eos:
                k2 = ((idx_2d[:, :-2] != eos_token_id) & (idx_2d[:, 1:-1] != eos_token_id)).to(dtype=amp_dt).unsqueeze(-1)
                u_prev2 = torch.cat([u00_s, u_p2_1, u_cur[:, :-2, :] * k2], dim=1)
            else:
                u_prev2 = torch.cat([u00_s, u_p2_1, u_cur[:, :-2, :]], dim=1)
        elif seq_len == 2:
            k01 = (idx_2d[:, :1] != eos_token_id).to(dtype=amp_dt).unsqueeze(-1) if reset_on_eos else 1.0
            u_prev2 = torch.cat([u00_s, u0_s * k01], dim=1)
        else:
            u_prev2 = u00_s
    else:
        if reset_on_eos and seq_len > 1:
            k1 = (idx_2d[:, :-1] != eos_token_id).to(dtype=amp_dt).unsqueeze(-1)
            u_prev = torch.cat([torch.zeros_like(u_cur[:, :1, :]), u_cur[:, :-1, :] * k1], dim=1)
        else:
            u_prev = torch.cat([torch.zeros_like(u_cur[:, :1, :]), u_cur[:, :-1, :]], dim=1)
        if reset_on_eos and seq_len > 2:
            k2 = ((idx_2d[:, :-2] != eos_token_id) & (idx_2d[:, 1:-1] != eos_token_id)).to(dtype=amp_dt).unsqueeze(-1)
            u_prev2 = torch.cat([torch.zeros_like(u_cur[:, :2, :]), u_cur[:, :-2, :] * k2], dim=1)
        else:
            u_prev2 = torch.cat([torch.zeros_like(u_cur[:, :2, :]), u_cur[:, :-2, :]], dim=1)
    x_in = x_raw + 0.35 * F.linear(torch.cat([u_cur, u_cur - u_prev, u_prev - u_prev2], dim=-1), w_kin.to(dtype=amp_dt))

    xf = x_in.float()
    ter_t, syn_t, ax_t = _gather_synapses(idx_f, ter_ids, syn_w, axon_coord)
    wt_t = F.normalize(syn_t.float(), dim=-1, eps=1e-6)
    ax_t = ax_t.float()
    s_base = F.normalize((ax_t * wt_t.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6).view(bsz, seq_len, D_sym)
    s_sub_seq = F.normalize((s_base + 0.20 * F.linear(xr32, w_sr.float())).view(bsz, seq_len, K_e, D_sub), dim=-1, eps=1e-6)
    s_seq = (s_sub_seq / math.sqrt(K_e)).reshape(bsz, seq_len, D_sym)

    # V9 Fusion-4: 9 separate `F.linear(xf, ...)` -> 1 fused `F.linear(xf, W_xf_cat)`!
    w_xf_cat = torch.cat([
        w_hwq.float(), w_hwg.float(), w_hrq.float(), w_ahq.float(),
        w_pw.float(), w_pr.float(), w_if.float(), w_ig.float(), w_iu.float(),
    ], dim=0)
    xf_proj = F.linear(xf, w_xf_cat)
    wq_raw, wg_raw, q_rd_raw, q_an_raw, pw_raw, pr_raw, if_raw, ig_raw, iu_raw = xf_proj.split([
        w_hwq.size(0), w_hwg.size(0), w_hrq.size(0), w_ahq.size(0),
        w_pw.size(0), w_pr.size(0), w_if.size(0), w_ig.size(0), w_iu.size(0),
    ], dim=-1)

    if use_hub_qk_norm:
        wq_c = wq_raw - wq_raw.mean(dim=-1, keepdim=True)
        sk_raw = hub_slot_keys.float()
        sk_c = sk_raw - sk_raw.mean(dim=-1, keepdim=True)
        wq = F.normalize(wq_c, dim=-1, eps=1e-6)
        sk = F.normalize(sk_c, dim=-1, eps=1e-6)
        slot_temp = torch.exp(hub_slot_log_temp.float()).clamp(0.5, 16.0) if hub_slot_log_temp is not None else 6.0
    else:
        wq = F.normalize(wq_raw, dim=-1)
        sk = F.normalize(hub_slot_keys.float(), dim=-1)
        slot_temp = torch.exp(hub_slot_log_temp.float()).clamp(0.5, 50.0) if hub_slot_log_temp is not None else 6.0
    slot_scores = (wq @ sk.t()) * slot_temp
    if use_hub_sparse_threshold:
        assert hub_write_theta is not None, "use_hub_sparse_threshold=True requires hub_write_theta"
        w_slot = hub_sparse_threshold_weights(slot_scores, hub_write_theta)
    else:
        w_slot = F.softmax(slot_scores, dim=-1)
    w_gate = torch.sigmoid(wg_raw + b_hwg.float())
    v_wr_raw = F.linear(torch.cat([xr32, s_seq], dim=-1), w_hwv.float())
    phi_w = math.pi * torch.tanh(pw_raw + b_pw.float() if b_pw is not None else pw_raw)
    phi_r = math.pi * torch.tanh(pr_raw + b_pr.float() if b_pr is not None else pr_raw)
    cw, sw = torch.cos(phi_w), torch.sin(phi_w)
    cr, sr = torch.cos(phi_r), torch.sin(phi_r)
    v_wr = apply_so2_phase_rotor(v_wr_raw, cw, sw)
    q_rd = apply_so2_phase_rotor(q_rd_raw, cr, sr).view(bsz, seq_len, H, Dh)
    q_an = apply_so2_phase_rotor(q_an_raw, cr, sr).view(bsz, seq_len, H, Dh)
    if use_hub_qk_norm:
        q_rd = F.rms_norm(q_rd, (Dh,), eps=1e-6)
        q_an = F.rms_norm(q_an, (Dh,), eps=1e-6)
    v_write = torch.cat([v_wr, s_seq], dim=-1)
    int_f = torch.sigmoid(if_raw + b_if.float())
    int_u = torch.sigmoid(ig_raw + b_ig.float()) * torch.tanh(iu_raw)
    if reset_on_eos:
        is_eos = (idx_2d == eos_token_id).unsqueeze(-1)
        w_slot = torch.where(is_eos, torch.ones_like(w_slot), w_slot)
        w_gate = torch.where(is_eos, torch.ones_like(w_gate), w_gate)
        v_write = torch.where(is_eos, torch.zeros_like(v_write), v_write)
        if doc_keep is not None:
            int_f = int_f * doc_keep.unsqueeze(-1)
    return x_in, xf, ter_t, s_sub_seq, w_slot, w_gate, v_write, q_rd, q_an, cr, sr, int_f, int_u


def _precortical_post_hub_raw(
    x_in, hub_read_raw, cr, sr, w_h2c,
    w_egk, b_egk, w_ebt, b_ebt, endo_decay_k_logits, endo_gamma_e_logits,
    use_split: bool, ku: int, K_e: int, D_sub: int, amp_dt: torch.dtype,
    w_ev: Optional[torch.Tensor] = None,
    s_sub_seq: Optional[torch.Tensor] = None,
    w_wakeup: Optional[torch.Tensor] = None,
    xf: Optional[torch.Tensor] = None,
    w_hhg: Optional[torch.Tensor] = None,
    b_hhg: Optional[torch.Tensor] = None,
    H: int = 4,
    Dh: int = 32,
    w_bt_sp: Optional[torch.Tensor] = None,
    bt_sp_alpha: Optional[torch.Tensor] = None,
    bt_sp_beta: Optional[torch.Tensor] = None,
    bt_sp_floor: Optional[torch.Tensor] = None,
    bt_scale: float = 1.15,
    w_ekp: Optional[torch.Tensor] = None,
    w_ekg: Optional[torch.Tensor] = None,
    b_ekg: Optional[torch.Tensor] = None,
    endo_k_alpha: Optional[torch.Tensor] = None,
    bt_chain_lock_start: int = 0,
    bt_chain_lock_end: int = 0,
    return_k_sub: bool = False,
    use_surprise_gated_key_elig: bool = False,
):
    hub_read = apply_so2_phase_rotor(hub_read_raw, cr, -sr)
    if w_hhg is not None and b_hhg is not None and xf is not None:
        g_hub = 2.0 * torch.sigmoid(F.linear(xf, w_hhg.float(), b_hhg.float()))
        hub_read = (hub_read.view(xf.size(0), xf.size(1), H, Dh) * g_hub.unsqueeze(-1)).reshape_as(hub_read)
    x_ctx = x_in + 0.5 * F.linear(hub_read.to(dtype=amp_dt), w_h2c.to(dtype=amp_dt))
    xc32 = x_ctx.float()
    # V9 Fusion-4 + R166-A: Fuse all `xc32` linear projections (`endo_g_key`, `endo_beta`,
    # optional `endo_v_proj`, optional R163-C `endo_k_gate` + `endo_k_proj`) into ONE `F.linear`!
    w_xc_parts = [w_egk.float(), w_ebt.float()]
    w_xc_sizes = [w_egk.size(0), w_ebt.size(0)]
    has_ev = (w_ev is not None) and (s_sub_seq is not None)
    has_ek_hsr = (
        return_k_sub
        and (w_ekp is not None)
        and (w_ekg is not None)
        and (b_ekg is not None)
        and (s_sub_seq is not None)
    )
    has_ek_ctx = (
        return_k_sub
        and (not has_ek_hsr)
        and (w_ekp is not None)
        and (endo_k_alpha is not None)
        and (s_sub_seq is not None)
    )
    if has_ev:
        w_xc_parts.append(w_ev.float())
        w_xc_sizes.append(w_ev.size(0))
    if has_ek_hsr:
        w_xc_parts.append(w_ekg.float())
        w_xc_sizes.append(w_ekg.size(0))
        w_xc_parts.append(w_ekp.float())
        w_xc_sizes.append(w_ekp.size(0))
    elif has_ek_ctx:
        w_xc_parts.append(w_ekp.float())
        w_xc_sizes.append(w_ekp.size(0))
    xc_outs = F.linear(xc32, torch.cat(w_xc_parts, dim=0)).split(w_xc_sizes, dim=-1)
    gk_raw, bt_lin = xc_outs[0], xc_outs[1]
    out_idx = 2
    if has_ev:
        v_lin = xc_outs[out_idx]
        out_idx += 1
        v_sub_seq: Optional[torch.Tensor] = F.normalize(
            s_sub_seq + v_lin.view(s_sub_seq.size(0), s_sub_seq.size(1), K_e, D_sub),
            dim=-1,
            eps=1e-6,
        )
    else:
        v_sub_seq = None
    if has_ek_hsr:
        ekg_raw = xc_outs[out_idx]
        ekp_raw = xc_outs[out_idx + 1]
        g_sem = torch.sigmoid(ekg_raw + b_ekg.float()).unsqueeze(-1)
        if bt_chain_lock_end > bt_chain_lock_start:
            mask_g = torch.ones((K_e, 1), device=g_sem.device, dtype=g_sem.dtype)
            mask_g[bt_chain_lock_start:bt_chain_lock_end, :] = 0.0
            g_sem = g_sem * mask_g
        k_sem_raw = ekp_raw.view_as(s_sub_seq)
        k_sem = k_sem_raw * torch.rsqrt((k_sem_raw * k_sem_raw).sum(dim=-1, keepdim=True) + 0.05)
        k_sub_seq: Optional[torch.Tensor] = F.normalize((1.0 - g_sem) * s_sub_seq + g_sem * k_sem, dim=-1, eps=1e-6)
    elif has_ek_ctx:
        ekp_raw = xc_outs[out_idx]
        k_delta = ekp_raw.view_as(s_sub_seq)
        k_scale = torch.tanh(endo_k_alpha.float()).view(1, 1, K_e, 1)
        k_sub_seq = F.normalize(s_sub_seq + k_scale * k_delta, dim=-1, eps=1e-6)
    else:
        k_sub_seq = s_sub_seq
    gk = torch.sigmoid(gk_raw + b_egk.float())
    bt_raw = torch.sigmoid(bt_lin + b_ebt.float())
    if use_split and ku > 0:
        bt = torch.cat([1.85 + 0.14 * bt_raw[:, :, :ku], bt_scale * bt_raw[:, :, ku:]], dim=-1)
        gk_eff = torch.cat([torch.zeros_like(gk[:, :, :ku]), gk[:, :, ku:]], dim=-1)
        dec_raw = 0.03 * torch.sigmoid(endo_decay_k_logits.float())
        dec = torch.cat([torch.zeros_like(dec_raw[:ku]), dec_raw[ku:]], dim=0)
    else:
        bt = bt_scale * bt_raw
        if w_wakeup is not None and ku > 0:
            w_u = torch.tanh(10.0 * w_wakeup.float()).view(1, 1, ku)
            gk_eff = torch.cat([w_u * gk[:, :, :ku], gk[:, :, ku:]], dim=-1)
        else:
            gk_eff = gk
        dec = 0.03 * torch.sigmoid(endo_decay_k_logits.float())
    ge = torch.sigmoid(endo_gamma_e_logits.float()).view(K_e, D_sub)
    if w_bt_sp is not None and bt_sp_alpha is not None and bt_sp_beta is not None and s_sub_seq is not None:
        v_eff = v_sub_seq if v_sub_seq is not None else s_sub_seq
        pred_v = F.linear(hub_read.float(), w_bt_sp.float()).view_as(v_eff)
        s_bt = (v_eff - pred_v).norm(dim=-1) / (v_eff.norm(dim=-1) + 1e-5)
        sig_bt = torch.sigmoid(
            bt_sp_alpha.float().view(1, 1, K_e) * s_bt + bt_sp_beta.float().view(1, 1, K_e)
        )
        if bt_sp_floor is not None:
            f_bt = bt_sp_floor.float().view(1, 1, K_e)
            g_bt = f_bt + (1.0 - f_bt) * sig_bt
        else:
            g_bt = 0.15 + 0.85 * sig_bt
        bt = bt * g_bt
        if use_surprise_gated_key_elig:
            gk_eff = gk_eff * g_bt
            ge = 1.0 - g_bt.unsqueeze(-1) * (1.0 - ge.unsqueeze(0).unsqueeze(0))
    if return_k_sub:
        return x_ctx, xc32, gk_eff, bt, ge, dec, v_sub_seq, k_sub_seq
    return x_ctx, xc32, gk_eff, bt, ge, dec, v_sub_seq


def _halting_qt_raw(
    lse_t, best1_t, best2_t, z_t, err_e_t, flux_t, rem_t,
    w_ch, b_ch, fire_theta, fire_beta, err_halt_drive, flux_halt_drive,
    use_div_prob: bool, use_rb: bool, has_flux: bool, e_max_rev: float, skim_eps: float,
    halt_theta_min: float = 0.22, halt_theta_span: float = 0.42,
):
    ch_mod = F.linear(z_t, w_ch.float(), b_ch.float()).squeeze(-1)
    flux_term = (0.25 * F.softplus(flux_halt_drive.float()) * flux_t) if has_flux else 0.0
    if use_div_prob:
        lse_d = lse_t.detach()
        v1_p = torch.exp((best1_t - lse_d).clamp(max=0.0))
        v2_p = torch.exp((best2_t - lse_d).clamp(max=0.0))
        gap_phys = v1_p - v2_p
        err_term = 0.16 * F.softplus(err_halt_drive.float()) * err_e_t if use_rb else 0.0
        theta_eff = halt_theta_min + torch.sigmoid(fire_theta.float()) * halt_theta_span + err_term + flux_term
        beta = fire_beta.float().clamp(1.2, 10.0)
        qt_raw = torch.sigmoid(6.0 * beta * (gap_phys - theta_eff) + 0.20 * ch_mod)
    else:
        v1_p = torch.tanh(best1_t / e_max_rev)
        v2_p = torch.tanh(best2_t / e_max_rev)
        gap_phys = v1_p - v2_p
        err_term = 0.30 * F.softplus(err_halt_drive.float()) * err_e_t if use_rb else 0.0
        theta_eff = torch.sigmoid(fire_theta.float()) * 0.55 + err_term + flux_term
        beta = fire_beta.float().clamp(0.6, 8.0)
        qt_raw = torch.sigmoid(4.0 * beta * (gap_phys - theta_eff) + 0.25 * ch_mod)
    if skim_eps > 0.0:
        return torch.where(rem_t * (1.0 - qt_raw) <= skim_eps, torch.ones_like(qt_raw), qt_raw)
    return qt_raw


def _precortical_pre_hub_carry_raw(
    x_raw, idx_f, ter_ids, syn_w, axon_coord,
    in_norm_w, w_kin, w_sr, w_hwq, hub_slot_keys, hub_slot_log_temp,
    w_hwg, b_hwg, w_hwv, w_hrq, w_ahq,
    w_pw, b_pw, w_pr, b_pr,
    w_if, b_if, w_ig, b_ig, w_iu,
    doc_keep,
    bsz: int, seq_len: int, D_sym: int, K_e: int, D_sub: int, H: int, Dh: int, amp_dt: torch.dtype,
    reset_on_eos: bool, eos_token_id: int, use_hub_qk_norm: bool,
    init_u_prev: Optional[torch.Tensor],
    init_u_prev2: Optional[torch.Tensor],
    init_keep0: Optional[torch.Tensor],
    use_hub_sparse_threshold: bool = False,
    hub_write_theta: Optional[torch.Tensor] = None,
):
    return _precortical_pre_hub_raw(
        x_raw, idx_f, ter_ids, syn_w, axon_coord,
        in_norm_w, w_kin, w_sr, w_hwq, hub_slot_keys, hub_slot_log_temp,
        w_hwg, b_hwg, w_hwv, w_hrq, w_ahq,
        w_pw, b_pw, w_pr, b_pr,
        w_if, b_if, w_ig, b_ig, w_iu,
        doc_keep,
        bsz, seq_len, D_sym, K_e, D_sub, H, Dh, amp_dt,
        reset_on_eos=reset_on_eos, eos_token_id=eos_token_id, use_hub_qk_norm=use_hub_qk_norm,
        init_u_prev=init_u_prev, init_u_prev2=init_u_prev2, init_keep0=init_keep0,
        use_hub_sparse_threshold=use_hub_sparse_threshold,
        hub_write_theta=hub_write_theta,
    )


def _anchor_mix_only_raw(
    xc32, sym_heads, e_flat,
    w_ahw, b_ahw, w_adq, w_amix, b_amix,
    m_tok: int, D_sym: int,
    q_dir_in=None,
    use_bt_head_selective_recall: bool = False,
    k_e: int = 0,
    d_sub: int = 0,
):
    hw = F.softmax(F.linear(xc32, w_ahw.float(), b_ahw.float()), dim=-1).unsqueeze(-1)
    sym_hub = (sym_heads * hw).sum(dim=2).reshape(m_tok, D_sym)
    xc_2d = xc32.reshape(m_tok, -1)
    qd_2d = q_dir_in.reshape(m_tok, -1) if q_dir_in is not None else xc_2d
    sym_dir = F.normalize(F.linear(qd_2d, w_adq.float()), dim=-1, eps=1e-5)
    if use_bt_head_selective_recall:
        sh_h = sym_hub.view(m_tok, k_e, d_sub)
        sh_h = sh_h * torch.rsqrt((sh_h * sh_h).sum(dim=-1, keepdim=True) + 0.05)
        ef_h = e_flat.view(m_tok, k_e, d_sub)
        ef_h = ef_h * torch.rsqrt((ef_h * ef_h).sum(dim=-1, keepdim=True) + 0.05)
        sd_h = sym_dir.view(m_tok, k_e, d_sub)
        sd_h = sd_h * torch.rsqrt((sd_h * sd_h).sum(dim=-1, keepdim=True) + 0.05)
        amix_ph = F.softmax(F.linear(xc_2d, w_amix.float(), b_amix.float()).view(m_tok, k_e, 3), dim=-1)
        p_mix_h = amix_ph[..., 0:1] * sh_h + amix_ph[..., 1:2] * ef_h + amix_ph[..., 2:3] * sd_h
        return F.normalize(p_mix_h.reshape(m_tok, D_sym), dim=-1, eps=1e-5)
    amix = F.softmax(F.linear(xc_2d, w_amix.float(), b_amix.float()), dim=-1)
    return F.normalize(amix[:, 0:1] * sym_hub + amix[:, 1:2] * e_flat + amix[:, 2:3] * sym_dir, dim=-1, eps=1e-5)


def _axon_prep_only_raw(cort_axon_coord, axon_reinject_gain, P: int, d: int, D_sym: int, amp_dt: torch.dtype):
    if HAS_TRITON and cort_axon_coord.is_cuda and amp_dt == torch.bfloat16:
        axon_P_dt = _TritonAxonPrepFn.apply(cort_axon_coord, P, d, D_sym)
    else:
        axon_P_dt = (
            F.normalize(cort_axon_coord.float(), dim=-1, eps=1e-6)
            .view(P, d, D_sym)
            .transpose(1, 2)
            .contiguous()
            .to(dtype=amp_dt)
        )
    axon_g = torch.tanh(axon_reinject_gain)
    return axon_P_dt, axon_g


def _anchor_and_axon_prep_raw(
    xc32, sym_heads, e_flat,
    w_ahw, b_ahw, w_adq, w_amix, b_amix,
    cort_axon_coord, axon_reinject_gain,
    m_tok: int, D_sym: int, P: int, d: int, amp_dt: torch.dtype,
):
    p_sub = _anchor_mix_only_raw(xc32, sym_heads, e_flat, w_ahw, b_ahw, w_adq, w_amix, b_amix, m_tok, D_sym)
    axon_P_dt, axon_g = _axon_prep_only_raw(cort_axon_coord, axon_reinject_gain, P, d, D_sym, amp_dt)
    return p_sub, axon_P_dt, axon_g


def _damped_homeo_adjust_raw(dist_scores: torch.Tensor, homeo_bias: torch.Tensor) -> torch.Tensor:
    mu_tok = dist_scores.mean(dim=-1, keepdim=True)
    diff = dist_scores - mu_tok
    rms_tok = diff.pow(2).mean(dim=-1, keepdim=True).add(1e-4).sqrt()
    normed = diff / rms_tok
    bounded = 2.5 * torch.tanh(normed / 2.5)
    return bounded + homeo_bias.to(dtype=dist_scores.dtype).unsqueeze(0)


def _threshold_ignition_routing_raw(
    dist_logits: torch.Tensor,
    homeo_theta: torch.Tensor,
    homeo_bias: Optional[torch.Tensor],
    a_prev: Optional[torch.Tensor],
    lateral_excite_w: Optional[torch.Tensor],
    lateral_off_diag_mask: Optional[torch.Tensor],
    reflex_z: Optional[torch.Tensor],
    flux_z: Optional[torch.Tensor],
    ti_d_arange: torch.Tensor,
    D_real: int,
    use_norm_proj: bool,
    use_thermo_v2: bool,
    use_res_gate: bool,
    max_k: int,
    tau_g: float,
    k_target: float,
    ti_reflex_gain: float,
    ti_flux_reflex_gain: float,
    use_avalanche_lat: bool,
    sqrt_D: float,
    amp_dt: torch.dtype,
    ti_lat_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure, graph-break-free Arm E Threshold Ignition router compiled under `regional_static` / `regional_dynamic`.
    Zero mutation of `homeo_theta` or EMA buffers; exact 100% math parity with `_compute_threshold_ignition_routing`."""
    raw_f = dist_logits.float()
    if use_norm_proj:
        mu_tok = raw_f.mean(dim=-1, keepdim=True)
        diff_tok = raw_f - mu_tok
        rms_tok = diff_tok.pow(2).mean(dim=-1, keepdim=True).add(0.05).sqrt()
        logits_all = diff_tok / rms_tok
        logits_f = logits_all[:, :D_real] if logits_all.size(-1) > D_real else logits_all
    elif use_thermo_v2:
        logits_f = 8.0 * torch.tanh(raw_f[:, :D_real] / 8.0) if raw_f.size(-1) > D_real else 8.0 * torch.tanh(raw_f / 8.0)
    else:
        logits_f = raw_f[:, :D_real] if raw_f.size(-1) > D_real else raw_f

    u = logits_f - homeo_theta.float().unsqueeze(0)
    if homeo_bias is not None:
        u = u + homeo_bias.float().unsqueeze(0)
    if a_prev is not None and lateral_excite_w is not None and lateral_off_diag_mask is not None:
        w_lat = lateral_excite_w.float() * lateral_off_diag_mask.float()
        u = u + torch.matmul(a_prev.float(), w_lat)
    if reflex_z is not None:
        u_det = u.detach()
        u_std = (u_det - u_det.mean(dim=-1, keepdim=True)).pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        rz_f = reflex_z.float().unsqueeze(-1) if reflex_z.ndim == 1 else reflex_z.float()
        u = u + (ti_reflex_gain * rz_f) * u_std
    if flux_z is not None:
        u_det_f = u.detach()
        u_std_f = (u_det_f - u_det_f.mean(dim=-1, keepdim=True)).pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        fz_f = flux_z.float().unsqueeze(-1) if flux_z.ndim == 1 else flux_z.float()
        u = u + (ti_flux_reflex_gain * fz_f) * u_std_f

    active_mask = u > 0.0
    a = F.relu(u)

    if use_res_gate and max_k < D_real:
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
        active_gates = torch.tanh(a / tau_g)
    else:
        active_gates = torch.tanh(k_target * w_norm)

    if use_avalanche_lat:
        a_lat = active_gates / sqrt_D
        if ti_lat_scale != 1.0:
            a_lat = a_lat * ti_lat_scale
    else:
        a_lat = w_norm
    neg1 = ti_d_arange.new_full((), -1)
    top_d_ov = torch.where(active_mask, ti_d_arange.unsqueeze(0), neg1)
    top_gates_ov = active_gates.to(dtype=amp_dt)
    logits_sum = logits_f.detach().sum(dim=0)
    cnt_sum = active_mask.detach().float().sum(dim=0)
    act_per_tok = active_mask.detach().float().sum(dim=-1)
    return active_mask, top_d_ov, top_gates_ov, a_lat, fb_frac_t, logits_sum, cnt_sum, act_per_tok


try:
    _COMPILED_PRECORTICAL_PRE_HUB = torch.compile(_precortical_pre_hub_raw, fullgraph=False, dynamic=False)
    _COMPILED_PRECORTICAL_PRE_HUB_CARRY = torch.compile(_precortical_pre_hub_carry_raw, fullgraph=False, dynamic=False)
    _COMPILED_PRECORTICAL_POST_HUB = torch.compile(_precortical_post_hub_raw, fullgraph=False, dynamic=False)
    _COMPILED_HALTING_QT = torch.compile(_halting_qt_raw, fullgraph=False, dynamic=False)
    # Keep `_axon_prep_only_raw` eager: Inductor AOTAutograd on `[P*d, D_sym]` `F.normalize` pins +1.65~3.4 GB FP32 saved buffers!
    _COMPILED_ANCHOR_AND_AXON_PREP = _anchor_and_axon_prep_raw
except Exception:
    _COMPILED_PRECORTICAL_PRE_HUB = _precortical_pre_hub_raw
    _COMPILED_PRECORTICAL_PRE_HUB_CARRY = _precortical_pre_hub_carry_raw
    _COMPILED_PRECORTICAL_POST_HUB = _precortical_post_hub_raw
    _COMPILED_HALTING_QT = _halting_qt_raw
    _COMPILED_ANCHOR_AND_AXON_PREP = _anchor_and_axon_prep_raw


_REGIONAL_COMPILE_MODE_OVERRIDE: Optional[str] = None
_REGIONAL_BUNDLE_CACHE: Dict[str, Dict[str, Any]] = {}


def set_regional_compile_mode(mode: Optional[str]) -> None:
    """Set regional compile policy: `'eager'`, `'trunk'` (default), `'regional_static'`, or `'regional_dynamic'`."""
    global _REGIONAL_COMPILE_MODE_OVERRIDE
    if mode is not None and mode not in ("eager", "trunk", "regional_static", "regional_dynamic"):
        raise ValueError(f"Unknown regional compile mode: {mode!r}")
    _REGIONAL_COMPILE_MODE_OVERRIDE = mode


def get_regional_compile_mode() -> str:
    if _REGIONAL_COMPILE_MODE_OVERRIDE is not None:
        return _REGIONAL_COMPILE_MODE_OVERRIDE
    env_m = (
        os.environ.get("WEAVE_REGIONAL_COMPILE_MODE", "").strip()
        or os.environ.get("WEAVE_REGIONAL_COMPILE", "").strip()
        or "trunk"
    )
    if env_m in ("eager", "trunk", "regional_static", "regional_dynamic"):
        return env_m
    return "trunk"


def get_regional_fn_bundle(allow_compile: bool) -> Dict[str, Any]:
    mode = get_regional_compile_mode() if allow_compile else "eager"
    cached = _REGIONAL_BUNDLE_CACHE.get(mode)
    if cached is not None:
        return cached
    if mode == "eager":
        bundle = {
            "mode": "eager",
            "pre_hub": _precortical_pre_hub_raw,
            "pre_hub_carry": _precortical_pre_hub_carry_raw,
            "post_hub": _precortical_post_hub_raw,
            "hoist_wy": _prepare_hoisted_wy_tensors_raw,
            "anchor_mix": _anchor_mix_only_raw,
            "tick_ctrl": _tick_ctrl_and_l0_raw,
            "damped_homeo": None,
            "ti_router": None,
            "halt_qt": _halting_qt_raw,
        }
    elif mode == "trunk":
        bundle = {
            "mode": "trunk",
            "pre_hub": _COMPILED_PRECORTICAL_PRE_HUB,
            "pre_hub_carry": _COMPILED_PRECORTICAL_PRE_HUB_CARRY,
            "post_hub": _COMPILED_PRECORTICAL_POST_HUB,
            "hoist_wy": _prepare_hoisted_wy_tensors_raw,
            "anchor_mix": _anchor_mix_only_raw,
            "tick_ctrl": _COMPILED_TICK_CTRL_AND_L0,
            "damped_homeo": None,
            "ti_router": None,
            "halt_qt": _COMPILED_HALTING_QT,
        }
    else:
        is_dyn = (mode == "regional_dynamic")
        bundle = {
            "mode": mode,
            "pre_hub": (
                torch.compile(_precortical_pre_hub_raw, fullgraph=False, dynamic=True)
                if is_dyn
                else _COMPILED_PRECORTICAL_PRE_HUB
            ),
            "pre_hub_carry": (
                torch.compile(_precortical_pre_hub_carry_raw, fullgraph=False, dynamic=True)
                if is_dyn
                else _COMPILED_PRECORTICAL_PRE_HUB_CARRY
            ),
            "post_hub": (
                torch.compile(_precortical_post_hub_raw, fullgraph=False, dynamic=True)
                if is_dyn
                else _COMPILED_PRECORTICAL_POST_HUB
            ),
            "hoist_wy": torch.compile(_prepare_hoisted_wy_tensors_raw, fullgraph=False, dynamic=is_dyn),
            "anchor_mix": torch.compile(_anchor_mix_only_raw, fullgraph=False, dynamic=is_dyn),
            "tick_ctrl": (
                torch.compile(_tick_ctrl_and_l0_raw, fullgraph=False, dynamic=True)
                if is_dyn
                else _COMPILED_TICK_CTRL_AND_L0
            ),
            "damped_homeo": torch.compile(_damped_homeo_adjust_raw, fullgraph=False, dynamic=is_dyn),
            "ti_router": torch.compile(_threshold_ignition_routing_raw, fullgraph=False, dynamic=is_dyn),
            "halt_qt": (
                torch.compile(_halting_qt_raw, fullgraph=False, dynamic=True)
                if is_dyn
                else _COMPILED_HALTING_QT
            ),
        }
    _REGIONAL_BUNDLE_CACHE[mode] = bundle
    return bundle


