r"""Pillar 6: Exact Fused Cortical Step with Norm (`weave/kernels/cortical_step.py`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from weave.kernels.common import (
    HAS_TRITON,
    tl,
    triton,
)
if HAS_TRITON:
    from weave.kernels.common import (
        _csr_richclub_hn_bwd_kernel,
        _fused_3nbr_msg_bwd_rp_kernel,
        _pack_h_hn_fwd_kernel,
    )
    from weave.kernels.precortical_norm import _safe_rms_norm_to_pmd_bwd_kernel


# ==============================================================================
# PILLAR 6 (V4): Unified Cortical Step + Fused Post-NormToPMD + Pad-Tile Early-Exit!
# ==============================================================================
if HAS_TRITON:
    @triton.jit
    def _fused_3nbr_msg_and_map_fwd_kernel(
        hn_ptr, hn_self_ptr, in_nbrs_ptr, rp_ptr, tok_idx_ptr, counts_ptr,
        msg_out_ptr, map_out_ptr,
        M_rows, M_cap, P_d: tl.constexpr, d: tl.constexpr,
        BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        """Computes `msg_agg = sum_e rp_e * hn[in_nbr_e]` AND `m_ap_in = msg_agg + 0.5 * hn_self` in ONE pass!
        Early-exits with zero-store on padded tiles (`pid_s * BLOCK_S >= cnt`)!"""
        p = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        mask_s = offs_s < M_cap
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < d
        out_off = (p * M_cap + offs_s[:, None]) * d + offs_d[None, :]
        out_m = mask_s[:, None] & mask_d[None, :]

        dist_id = p // P_d
        cnt = tl.load(counts_ptr + dist_id).to(tl.int64)
        if pid_s * BLOCK_S >= cnt:
            z = tl.zeros([BLOCK_S, BLOCK_D], dtype=msg_out_ptr.dtype.element_ty)
            tl.store(msg_out_ptr + out_off, z, mask=out_m)
            tl.store(map_out_ptr + out_off, z, mask=out_m)
            return

        active_s = offs_s < cnt
        tok = tl.load(tok_idx_ptr + dist_id * M_cap + offs_s, mask=active_s, other=0).to(tl.int64)

        n0 = tl.load(in_nbrs_ptr + p * 3 + 0).to(tl.int64)
        n1 = tl.load(in_nbrs_ptr + p * 3 + 1).to(tl.int64)
        n2 = tl.load(in_nbrs_ptr + p * 3 + 2).to(tl.int64)

        rp_base = (p * M_cap + offs_s) * 3
        w0 = tl.load(rp_ptr + rp_base + 0, mask=active_s, other=0.0).to(tl.float32)[:, None]
        w1 = tl.load(rp_ptr + rp_base + 1, mask=active_s, other=0.0).to(tl.float32)[:, None]
        w2 = tl.load(rp_ptr + rp_base + 2, mask=active_s, other=0.0).to(tl.float32)[:, None]

        in_m = active_s[:, None] & mask_d[None, :]
        v0 = tl.load(hn_ptr + (n0 * M_rows + tok[:, None]) * d + offs_d[None, :], mask=in_m, other=0.0).to(tl.float32)
        v1 = tl.load(hn_ptr + (n1 * M_rows + tok[:, None]) * d + offs_d[None, :], mask=in_m, other=0.0).to(tl.float32)
        v2 = tl.load(hn_ptr + (n2 * M_rows + tok[:, None]) * d + offs_d[None, :], mask=in_m, other=0.0).to(tl.float32)
        hns = tl.load(hn_self_ptr + out_off, mask=in_m, other=0.0).to(tl.float32)

        msg = w0 * v0 + w1 * v1 + w2 * v2
        m_ap = msg + 0.5 * hns
        tl.store(msg_out_ptr + out_off, msg.to(msg_out_ptr.dtype.element_ty), mask=out_m)
        tl.store(map_out_ptr + out_off, m_ap.to(map_out_ptr.dtype.element_ty), mask=out_m)

    @triton.jit
    def _fused_dend_cat_fwd_kernel(
        hns_ptr, ma_ptr, gpre_ptr, gam_ptr, counts_ptr, gru_in_ptr,
        M_cap, P_d: tl.constexpr, D_COL: tl.constexpr, BLOCK_S: tl.constexpr,
    ):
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
        hns = tl.load(hns_ptr + off_d, mask=act[:, None], other=0.0)
        ma = tl.load(ma_ptr + off_d, mask=act[:, None], other=0.0).to(tl.float32)
        gp = tl.load(gpre_ptr + off_d, mask=act[:, None], other=0.0).to(tl.float32)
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
    def _fused_dend_cat_bwd_kernel(
        ma_ptr, gpre_ptr, gam_ptr, dgru_in_ptr, counts_ptr,
        dhns_out_ptr, dma_out_ptr, dgpre_out_ptr, dgam_part_ptr,
        M_cap, n_s_tiles, P_d: tl.constexpr, D_COL: tl.constexpr, BLOCK_S: tl.constexpr,
    ):
        p = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        ms = offs_s < M_cap
        off_d = (p * M_cap + offs_s[:, None]) * D_COL + offs_d[None, :]

        cnt = tl.load(counts_ptr + (p // P_d)).to(tl.int64)
        if pid_s * BLOCK_S >= cnt:
            z = tl.zeros([BLOCK_S, D_COL], dtype=dgpre_out_ptr.dtype.element_ty)
            tl.store(dgpre_out_ptr + off_d, z, mask=ms[:, None])
            tl.store(dgam_part_ptr + (p * n_s_tiles + pid_s) * D_COL + offs_d, tl.zeros([D_COL], dtype=tl.float32))
            return

        act = offs_s < cnt
        in_base = (p * M_cap + offs_s[:, None]) * (2 * D_COL) + offs_d[None, :]
        dhns = tl.load(dgru_in_ptr + in_base, mask=act[:, None], other=0.0)
        dmad = tl.load(dgru_in_ptr + in_base + D_COL, mask=act[:, None], other=0.0).to(tl.float32)

        ma = tl.load(ma_ptr + off_d, mask=act[:, None], other=0.0).to(tl.float32)
        gp = tl.load(gpre_ptr + off_d, mask=act[:, None], other=0.0).to(tl.float32)
        gam_raw = tl.load(gam_ptr + p * D_COL + offs_d).to(tl.float32)

        t_gam = 2.0 * gam_raw
        eg = tl.exp(tl.minimum(tl.maximum(t_gam, -30.0), 30.0))
        gam = (eg - 1.0) / (eg + 1.0)

        t_gp = 2.0 * gp
        ep = tl.exp(tl.minimum(tl.maximum(t_gp, -30.0), 30.0))
        g_ap = (ep - 1.0) / (ep + 1.0)

        dma = tl.where(act[:, None], dmad * (1.0 + gam[None, :] * g_ap), 0.0)
        dgpre = tl.where(act[:, None], dmad * (gam[None, :] * ma) * (1.0 - g_ap * g_ap), 0.0)
        dgam_t = tl.sum(tl.where(act[:, None], dmad * (ma * g_ap), 0.0), axis=0) * (1.0 - gam * gam)

        tl.store(dhns_out_ptr + off_d, dhns, mask=ms[:, None])
        tl.store(dma_out_ptr + off_d, dma.to(dma_out_ptr.dtype.element_ty), mask=ms[:, None])
        tl.store(dgpre_out_ptr + off_d, dgpre.to(dgpre_out_ptr.dtype.element_ty), mask=ms[:, None])
        tl.store(dgam_part_ptr + (p * n_s_tiles + pid_s) * D_COL + offs_d, dgam_t)

    @triton.jit
    def _fused_gru_saferms_fwd_kernel(
        hs_ptr, zc_ptr, gb_ptr, gp_ptr, mnw_ptr, counts_ptr,
        hm_out_ptr, hmn_out_ptr, rstd_out_ptr,
        M_cap, P_d: tl.constexpr, D_COL: tl.constexpr, BLOCK_S: tl.constexpr,
        GP_IS_DIST: tl.constexpr = False,
    ):
        p = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        ms_mask = offs_s < M_cap
        off_d = (p * M_cap + offs_s[:, None]) * D_COL + offs_d[None, :]

        dist_id = p // P_d
        cnt = tl.load(counts_ptr + dist_id).to(tl.int64)
        if pid_s * BLOCK_S >= cnt:
            # Pad slots are never read by disjoint_write and have dgu=0 in bwd, so zero-storing hmn suffices!
            z = tl.zeros([BLOCK_S, D_COL], dtype=hmn_out_ptr.dtype.element_ty)
            tl.store(hmn_out_ptr + off_d, z, mask=ms_mask[:, None])
            return

        act = offs_s < cnt
        hs = tl.load(hs_ptr + off_d, mask=act[:, None], other=0.0).to(tl.float32)
        gp_row = dist_id if GP_IS_DIST else p
        gp = tl.load(gp_ptr + gp_row * M_cap + offs_s, mask=act, other=0.0).to(tl.float32)[:, None]

        off_z = (p * M_cap + offs_s[:, None]) * (2 * D_COL) + offs_d[None, :]
        off_c = off_z + D_COL
        bz = tl.load(gb_ptr + p * (2 * D_COL) + offs_d).to(tl.float32)[None, :]
        bc = tl.load(gb_ptr + p * (2 * D_COL) + D_COL + offs_d).to(tl.float32)[None, :]
        z_raw = tl.load(zc_ptr + off_z, mask=act[:, None], other=0.0).to(tl.float32) + bz
        c_raw = tl.load(zc_ptr + off_c, mask=act[:, None], other=0.0).to(tl.float32) + bc

        z_sig = tl.sigmoid(z_raw)
        tc = 2.0 * c_raw
        e2c = tl.exp(tl.minimum(tl.maximum(tc, -30.0), 30.0))
        c_tanh = (e2c - 1.0) / (e2c + 1.0)

        hm = tl.where(act[:, None], hs + gp * (z_sig * (c_tanh - hs)), 0.0)
        tl.store(hm_out_ptr + off_d, hm.to(hm_out_ptr.dtype.element_ty), mask=ms_mask[:, None])

        mean_sq = tl.sum(hm * hm, axis=1) / D_COL
        rstd = tl.rsqrt(0.05 + mean_sq)
        tl.store(rstd_out_ptr + p * M_cap + offs_s, rstd, mask=ms_mask)

        nw = tl.load(mnw_ptr + p * D_COL + offs_d).to(tl.float32)[None, :]
        hmn = tl.where(act[:, None], (hm * rstd[:, None]) * nw, 0.0)
        tl.store(hmn_out_ptr + off_d, hmn.to(hmn_out_ptr.dtype.element_ty), mask=ms_mask[:, None])

    @triton.jit
    def _fused_gru_saferms_bwd_kernel(
        hs_ptr, zc_ptr, gb_ptr, gp_ptr, mnw_ptr, rstd_ptr, counts_ptr,
        dhm_in_ptr, dhmn_in_ptr, dgp_mlp_ptr,
        dhs_out_ptr, dzc_out_ptr, dgp_out_ptr, dmnw_part_ptr, dgb_part_ptr,
        M_cap, n_s_tiles, P_d: tl.constexpr, D_COL: tl.constexpr, BLOCK_S: tl.constexpr,
        GP_IS_DIST: tl.constexpr = False,
    ):
        """Recomputes `hm = hs + gp * z_sig * (c_tanh - hs)` in registers — ZERO `hm` HBM load & -1.0 GB VRAM!"""
        p = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        ms_mask = offs_s < M_cap
        off_z = (p * M_cap + offs_s[:, None]) * (2 * D_COL) + offs_d[None, :]
        off_c = off_z + D_COL
        gb_base = (p * n_s_tiles + pid_s) * (2 * D_COL)

        dist_id = p // P_d
        cnt = tl.load(counts_ptr + dist_id).to(tl.int64)
        if pid_s * BLOCK_S >= cnt:
            z = tl.zeros([BLOCK_S, D_COL], dtype=dzc_out_ptr.dtype.element_ty)
            tl.store(dzc_out_ptr + off_z, z, mask=ms_mask[:, None])
            tl.store(dzc_out_ptr + off_c, z, mask=ms_mask[:, None])
            tl.store(dgp_out_ptr + p * M_cap + offs_s, tl.zeros([BLOCK_S], dtype=dgp_out_ptr.dtype.element_ty), mask=ms_mask)
            tl.store(dmnw_part_ptr + (p * n_s_tiles + pid_s) * D_COL + offs_d, tl.zeros([D_COL], dtype=tl.float32))
            tl.store(dgb_part_ptr + gb_base + offs_d, tl.zeros([D_COL], dtype=tl.float32))
            tl.store(dgb_part_ptr + gb_base + D_COL + offs_d, tl.zeros([D_COL], dtype=tl.float32))
            return

        act = offs_s < cnt
        off_d = (p * M_cap + offs_s[:, None]) * D_COL + offs_d[None, :]
        hs = tl.load(hs_ptr + off_d, mask=act[:, None], other=0.0).to(tl.float32)
        gp_row = dist_id if GP_IS_DIST else p
        gp = tl.load(gp_ptr + gp_row * M_cap + offs_s, mask=act, other=0.0).to(tl.float32)[:, None]
        bz = tl.load(gb_ptr + p * (2 * D_COL) + offs_d).to(tl.float32)[None, :]
        bc = tl.load(gb_ptr + p * (2 * D_COL) + D_COL + offs_d).to(tl.float32)[None, :]
        z_raw = tl.load(zc_ptr + off_z, mask=act[:, None], other=0.0).to(tl.float32) + bz
        c_raw = tl.load(zc_ptr + off_c, mask=act[:, None], other=0.0).to(tl.float32) + bc

        z_sig = tl.sigmoid(z_raw)
        tc = 2.0 * c_raw
        e2c = tl.exp(tl.minimum(tl.maximum(tc, -30.0), 30.0))
        c_tanh = (e2c - 1.0) / (e2c + 1.0)
        diff = c_tanh - hs
        hm = tl.where(act[:, None], hs + gp * (z_sig * diff), 0.0)

        rstd = tl.load(rstd_ptr + p * M_cap + offs_s, mask=act, other=0.0).to(tl.float32)
        nw = tl.load(mnw_ptr + p * D_COL + offs_d).to(tl.float32)
        dhmn = tl.load(dhmn_in_ptr + off_d, mask=act[:, None], other=0.0).to(tl.float32)
        dhm_ext = tl.load(dhm_in_ptr + off_d, mask=act[:, None], other=0.0).to(tl.float32)

        dmnw_t = tl.sum(tl.where(act[:, None], dhmn * (hm * rstd[:, None]), 0.0), axis=0)
        tl.store(dmnw_part_ptr + (p * n_s_tiles + pid_s) * D_COL + offs_d, dmnw_t)

        dyw = dhmn * nw[None, :]
        dot = tl.sum(dyw * hm, axis=1)
        coeff = (rstd * rstd * rstd / D_COL) * dot
        dhm = tl.where(act[:, None], dhm_ext + dyw * rstd[:, None] - hm * coeff[:, None], 0.0)

        dhs = tl.where(act[:, None], dhm * (1.0 - gp * z_sig), 0.0)
        dgp_mlp = tl.load(dgp_mlp_ptr + p * M_cap + offs_s, mask=act, other=0.0).to(tl.float32)
        dgp = tl.where(act, dgp_mlp + tl.sum(dhm * (z_sig * diff), axis=1), 0.0)
        dz = tl.where(act[:, None], dhm * (gp * diff) * (z_sig * (1.0 - z_sig)), 0.0)
        dc = tl.where(act[:, None], dhm * (gp * z_sig) * (1.0 - c_tanh * c_tanh), 0.0)

        tl.store(dhs_out_ptr + off_d, dhs.to(dhs_out_ptr.dtype.element_ty), mask=act[:, None])
        tl.store(dgp_out_ptr + p * M_cap + offs_s, dgp.to(dgp_out_ptr.dtype.element_ty), mask=ms_mask)
        tl.store(dzc_out_ptr + off_z, dz.to(dzc_out_ptr.dtype.element_ty), mask=ms_mask[:, None])
        tl.store(dzc_out_ptr + off_c, dc.to(dzc_out_ptr.dtype.element_ty), mask=ms_mask[:, None])

        tl.store(dgb_part_ptr + gb_base + offs_d, tl.sum(dz, axis=0))
        tl.store(dgb_part_ptr + gb_base + D_COL + offs_d, tl.sum(dc, axis=0))

    @triton.jit
    def _fused_swiglu_2d_fwd_kernel(
        gu_ptr, counts_ptr, out_ptr,
        M_cap, P_d: tl.constexpr, D_FF: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_F: tl.constexpr,
    ):
        """2D Grid `(P, cdiv(M_cap, BLOCK_S))` with early-exit pad-tile skip and `BLOCK_F <= 256` register tiling!"""
        p = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        ms = offs_s < M_cap

        cnt = tl.load(counts_ptr + (p // P_d)).to(tl.int64)
        if pid_s * BLOCK_S >= cnt:
            z = tl.zeros([BLOCK_S, BLOCK_F], dtype=out_ptr.dtype.element_ty)
            for f0 in tl.static_range(0, D_FF, BLOCK_F):
                offs_f = f0 + tl.arange(0, BLOCK_F).to(tl.int64)
                out_m = ms[:, None] & (offs_f < D_FF)[None, :]
                out_off = (p * M_cap + offs_s[:, None]) * D_FF + offs_f[None, :]
                tl.store(out_ptr + out_off, z, mask=out_m)
            return

        act = offs_s < cnt
        for f0 in tl.static_range(0, D_FF, BLOCK_F):
            offs_f = f0 + tl.arange(0, BLOCK_F).to(tl.int64)
            mf = offs_f < D_FF
            out_m = ms[:, None] & mf[None, :]
            m2 = act[:, None] & mf[None, :]
            out_off = (p * M_cap + offs_s[:, None]) * D_FF + offs_f[None, :]
            base_g = (p * M_cap + offs_s[:, None]) * (2 * D_FF) + offs_f[None, :]
            g = tl.load(gu_ptr + base_g, mask=m2, other=0.0).to(tl.float32)
            u = tl.load(gu_ptr + base_g + D_FF, mask=m2, other=0.0).to(tl.float32)
            y = tl.where(m2, (g * tl.sigmoid(g)) * u, 0.0)
            tl.store(out_ptr + out_off, y.to(out_ptr.dtype.element_ty), mask=out_m)

    @triton.jit
    def _fused_swiglu_2d_bwd_kernel(
        gu_ptr, dy_ptr, counts_ptr, dgu_ptr,
        M_cap, P_d: tl.constexpr, D_FF: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_F: tl.constexpr,
    ):
        p = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        ms = offs_s < M_cap

        cnt = tl.load(counts_ptr + (p // P_d)).to(tl.int64)
        if pid_s * BLOCK_S >= cnt:
            z = tl.zeros([BLOCK_S, BLOCK_F], dtype=dgu_ptr.dtype.element_ty)
            for f0 in tl.static_range(0, D_FF, BLOCK_F):
                offs_f = f0 + tl.arange(0, BLOCK_F).to(tl.int64)
                out_m = ms[:, None] & (offs_f < D_FF)[None, :]
                base_g = (p * M_cap + offs_s[:, None]) * (2 * D_FF) + offs_f[None, :]
                tl.store(dgu_ptr + base_g, z, mask=out_m)
                tl.store(dgu_ptr + base_g + D_FF, z, mask=out_m)
            return

        act = offs_s < cnt
        for f0 in tl.static_range(0, D_FF, BLOCK_F):
            offs_f = f0 + tl.arange(0, BLOCK_F).to(tl.int64)
            mf = offs_f < D_FF
            out_m = ms[:, None] & mf[None, :]
            m2 = act[:, None] & mf[None, :]
            base_g = (p * M_cap + offs_s[:, None]) * (2 * D_FF) + offs_f[None, :]
            g = tl.load(gu_ptr + base_g, mask=m2, other=0.0).to(tl.float32)
            u = tl.load(gu_ptr + base_g + D_FF, mask=m2, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + (p * M_cap + offs_s[:, None]) * D_FF + offs_f[None, :], mask=m2, other=0.0).to(tl.float32)
            sg = tl.sigmoid(g)
            silu_g = g * sg
            du = tl.where(m2, dy * silu_g, 0.0)
            dg = tl.where(m2, dy * u * (sg * (1.0 + g * (1.0 - sg))), 0.0)
            tl.store(dgu_ptr + base_g, dg.to(dgu_ptr.dtype.element_ty), mask=out_m)
            tl.store(dgu_ptr + base_g + D_FF, du.to(dgu_ptr.dtype.element_ty), mask=out_m)

    @triton.jit
    def _disjoint_write_and_norm_fwd_kernel(
        h_base_ptr, hm_ptr, mlp_ptr, gp_ptr, nw_ptr, slot_of_dm_ptr,
        out_h_ptr, out_pmd_ptr, rstd_out_ptr,
        M_rows, M_cap, P_d: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_M: tl.constexpr, WRITE_PMD: tl.constexpr,
    ):
        """Fuses Disjoint Overwrite (`hm + gp * mlp` on active 25%, `h_base` on inactive 75%)
        WITH Post-Norm + SRAM Transpose `[P, M, d] -> [P*d, M]` in ONE SINGLE KERNEL!
        Eliminates 4x 671 MB HBM reads of `h_sub`!"""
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
        gp_v = tl.load(gp_ptr + p * M_cap + s_c, mask=act, other=0.0).to(tl.float32)[:, None]

        val = tl.where(act[:, None], hm_v + gp_v * mlp_v, hv)
        tl.store(out_h_ptr + base_off, val.to(out_h_ptr.dtype.element_ty), mask=mask_m[:, None])

        if WRITE_PMD:
            ms = tl.sum(val * val, axis=1) / D_COL
            rstd = tl.rsqrt(0.05 + ms)
            tl.store(rstd_out_ptr + p * M_rows + offs_m, rstd, mask=mask_m)
            nw = tl.load(nw_ptr + p * D_COL + offs_d).to(tl.float32)
            y_T = tl.trans((val * rstd[:, None]) * nw[None, :])
            pmd_off = (p * D_COL + offs_d[:, None]) * M_rows + offs_m[None, :]
            tl.store(out_pmd_ptr + pmd_off, y_T.to(out_pmd_ptr.dtype.element_ty), mask=mask_m[None, :])

    @triton.jit
    def _disjoint_write_bwd_active_kernel(
        grad_out_ptr, mlp_ptr, gp_ptr, tok_idx_ptr, counts_ptr,
        dhm_out_ptr, dmlp_out_ptr, dgp_mlp_out_ptr,
        M_rows, M_cap, P_d: tl.constexpr, d: tl.constexpr,
        BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        p = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        mask_s = offs_s < M_cap
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < d
        pad_off = (p * M_cap + offs_s[:, None]) * d + offs_d[None, :]
        out_m = mask_s[:, None] & mask_d[None, :]

        dist_id = p // P_d
        cnt = tl.load(counts_ptr + dist_id).to(tl.int64)
        if pid_s * BLOCK_S >= cnt:
            z = tl.zeros([BLOCK_S, BLOCK_D], dtype=dmlp_out_ptr.dtype.element_ty)
            tl.store(dmlp_out_ptr + pad_off, z, mask=out_m)
            return

        act_s = offs_s < cnt
        tok = tl.load(tok_idx_ptr + dist_id * M_cap + offs_s, mask=act_s, other=0).to(tl.int64)
        go_off = (p * M_rows + tok[:, None]) * d + offs_d[None, :]
        in_m = act_s[:, None] & mask_d[None, :]

        go = tl.load(grad_out_ptr + go_off, mask=in_m, other=0.0).to(tl.float32)
        mlp_v = tl.load(mlp_ptr + pad_off, mask=in_m, other=0.0).to(tl.float32)
        gp_v = tl.load(gp_ptr + p * M_cap + offs_s, mask=act_s, other=0.0).to(tl.float32)[:, None]

        tl.store(dhm_out_ptr + pad_off, go.to(dhm_out_ptr.dtype.element_ty), mask=out_m)
        tl.store(dmlp_out_ptr + pad_off, (go * gp_v).to(dmlp_out_ptr.dtype.element_ty), mask=out_m)
        tl.store(dgp_mlp_out_ptr + p * M_cap + offs_s, tl.sum(go * mlp_v, axis=1), mask=mask_s)

    @triton.jit
    def _disjoint_dh_fresh_bwd_kernel(
        grad_out_ptr, dhs_ptr, slot_of_dm_ptr, dh_fresh_out_ptr,
        M_rows, M_cap, P_d: tl.constexpr, d: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        p = tl.program_id(0).to(tl.int64)
        offs_m = (tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        mask_m = offs_m < M_rows
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < d
        dist_id = p // P_d
        s = tl.load(slot_of_dm_ptr + dist_id * M_rows + offs_m, mask=mask_m, other=-1).to(tl.int64)
        act = mask_m & (s >= 0)
        inact = mask_m & (s < 0)
        s_c = tl.where(act, s, 0)

        base_off = (p * M_rows + offs_m[:, None]) * d + offs_d[None, :]
        pad_off = (p * M_cap + s_c[:, None]) * d + offs_d[None, :]
        v_inact = tl.load(grad_out_ptr + base_off, mask=inact[:, None] & mask_d[None, :], other=0.0)
        v_act = tl.load(dhs_ptr + pad_off, mask=act[:, None] & mask_d[None, :], other=0.0)
        val = tl.where(act[:, None], v_act, v_inact)
        tl.store(dh_fresh_out_ptr + base_off, val, mask=mask_m[:, None] & mask_d[None, :])


class _R117ExactCorticalStepWithNormFn(torch.autograd.Function):
    """Unified V4 Cortical Step + Fused Post-NormToPMD:
    Returns `(h_sub_out [P, M, d], h_fin_pmd [P*d, M])` in ONE pass with ZERO extra 671 MB HBM read
    and ZERO `aten::add_` between `dh_sub` and `dh_fin_pmd` in backward!"""

    @staticmethod
    def forward(
        ctx,
        h_fresh, hn, gate_p,
        edge_w, edge_b, dend_u, dend_v, dend_gamma,
        gru_w, gru_b, mlp_norm_w, mlp_gu, mlp_down, norm_w,
        in_nbrs, out_row_ptr, out_dst, out_slot,
        tok_idx_2d, counts, slot_of_dm, P_d: int,
        emit_pmd: bool = True,
        *opt_slow_mlp,
    ):
        assert len(opt_slow_mlp) in (0, 2), f"Expected 0 or 2 optional slow-zone MLP tensors, got {len(opt_slow_mlp)}"
        mlp_gu_slow = opt_slow_mlp[0] if len(opt_slow_mlp) == 2 else None
        mlp_down_slow = opt_slow_mlp[1] if len(opt_slow_mlp) == 2 else None
        is_allometric = mlp_gu_slow is not None and mlp_down_slow is not None
        P, M, d = h_fresh.shape
        _, M_cap = tok_idx_2d.shape
        d_ff = mlp_gu.size(-1) // 2
        d_ff_slow = (mlp_gu_slow.size(-1) // 2) if is_allometric else 0
        P_fast = int(mlp_gu.size(0))
        dt = h_fresh.dtype
        BLOCK_D = max(16, triton.next_power_of_2(d))
        BLOCK_S = 32
        n_s_tiles = triton.cdiv(M_cap, BLOCK_S)

        h_c = h_fresh.contiguous()
        hn_c = hn.contiguous()
        gp_c = gate_p.contiguous()

        h_self = torch.empty((P, M_cap, d), device=h_c.device, dtype=dt)
        hn_self = torch.empty((P, M_cap, d), device=h_c.device, dtype=dt)
        _pack_h_hn_fwd_kernel[(P, n_s_tiles)](
            h_c, hn_c, tok_idx_2d, counts, h_self, hn_self,
            M, M_cap, P_d=P_d, d=d, BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D,
        )
        rl = torch.bmm(hn_self, edge_w) + edge_b.unsqueeze(1)
        rp = F.softmax(rl.float(), dim=-1).to(dtype=dt).contiguous()

        # Fused 3-nbr message + `m_ap_in = msg_agg + 0.5 * hn_self` + pad-tile early exit!
        msg_agg = torch.empty((P, M_cap, d), device=h_c.device, dtype=dt)
        m_ap_in = torch.empty((P, M_cap, d), device=h_c.device, dtype=dt)
        _fused_3nbr_msg_and_map_fwd_kernel[(P, n_s_tiles)](
            hn_c, hn_self, in_nbrs, rp, tok_idx_2d, counts, msg_agg, m_ap_in,
            M, M_cap, P_d=P_d, d=d, BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D,
        )

        ap_lat = torch.bmm(m_ap_in, dend_u)
        g_pre = torch.bmm(ap_lat, dend_v)
        gru_in = torch.empty((P, M_cap, 2 * d), device=h_c.device, dtype=dt)
        _fused_dend_cat_fwd_kernel[(P, n_s_tiles)](
            hn_self, msg_agg, g_pre, dend_gamma.float().contiguous(), counts, gru_in,
            M_cap, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, num_warps=4,
        )

        zc = torch.bmm(gru_in, gru_w)
        hm = torch.empty((P, M_cap, d), device=h_c.device, dtype=dt)
        hmn = torch.empty((P, M_cap, d), device=h_c.device, dtype=dt)
        rstd_gru = torch.empty((P, M_cap), device=h_c.device, dtype=torch.float32)
        mnw_f = mlp_norm_w.float().contiguous()
        _fused_gru_saferms_fwd_kernel[(P, n_s_tiles)](
            h_self, zc, gru_b, gp_c, mnw_f, counts, hm, hmn, rstd_gru,
            M_cap, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, num_warps=4,
        )

        BLOCK_F = min(256, max(16, triton.next_power_of_2(d_ff)))
        if not is_allometric:
            gu = torch.bmm(hmn, mlp_gu)
            sw = torch.empty((P, M_cap, d_ff), device=h_c.device, dtype=dt)
            _fused_swiglu_2d_fwd_kernel[(P, n_s_tiles)](
                gu, counts, sw, M_cap, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            mlp_out = torch.bmm(sw, mlp_down)
            gu_slow_s = torch.empty((1,), device=h_c.device, dtype=dt)
            sw_slow_s = gu_slow_s
            mlp_gu_slow_s = gu_slow_s
            mlp_down_slow_s = gu_slow_s
            BLOCK_F_slow = 16
        else:
            P_slow = P - P_fast
            D_fast = P_fast // P_d
            BLOCK_F_slow = min(256, max(16, triton.next_power_of_2(d_ff_slow)))
            gu = torch.bmm(hmn[:P_fast], mlp_gu)
            sw = torch.empty((P_fast, M_cap, d_ff), device=h_c.device, dtype=dt)
            _fused_swiglu_2d_fwd_kernel[(P_fast, n_s_tiles)](
                gu, counts[:D_fast], sw, M_cap, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            gu_slow_s = torch.bmm(hmn[P_fast:], mlp_gu_slow)
            sw_slow_s = torch.empty((P_slow, M_cap, d_ff_slow), device=h_c.device, dtype=dt)
            _fused_swiglu_2d_fwd_kernel[(P_slow, n_s_tiles)](
                gu_slow_s, counts[D_fast:], sw_slow_s, M_cap, P_d=P_d, D_FF=d_ff_slow,
                BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F_slow, num_warps=4,
            )
            mlp_out = torch.empty((P, M_cap, d), device=h_c.device, dtype=dt)
            torch.bmm(sw, mlp_down, out=mlp_out[:P_fast])
            torch.bmm(sw_slow_s, mlp_down_slow, out=mlp_out[P_fast:])
            mlp_gu_slow_s = mlp_gu_slow
            mlp_down_slow_s = mlp_down_slow

        # Fused Disjoint Overwrite + Post-NormToPMD in ONE pass!
        out_h = torch.empty_like(h_c)
        nw_f = norm_w.float().contiguous()
        if emit_pmd:
            out_pmd = torch.empty((P * d, M), device=h_c.device, dtype=dt)
            rstd_post = torch.empty((P, M), device=h_c.device, dtype=torch.float32)
        else:
            out_pmd = torch.empty((1,), device=h_c.device, dtype=dt)
            rstd_post = torch.empty((1,), device=h_c.device, dtype=torch.float32)

        _disjoint_write_and_norm_fwd_kernel[(P, triton.cdiv(M, 64))](
            h_c, hm, mlp_out, gp_c, nw_f, slot_of_dm,
            out_h, out_pmd, rstd_post,
            M, M_cap, P_d=P_d, D_COL=d, BLOCK_M=64, WRITE_PMD=emit_pmd, num_warps=4,
        )

        ctx.save_for_backward(
            hn_c, h_self, hn_self, msg_agg, rp, m_ap_in, ap_lat, g_pre, gru_in,
            zc, hmn, rstd_gru, gu, sw, gu_slow_s, sw_slow_s, mlp_out, gp_c, out_h, rstd_post,
            edge_w, dend_u, dend_v, dend_gamma.float().contiguous(),
            gru_w, gru_b, mnw_f, mlp_gu, mlp_down, mlp_gu_slow_s, mlp_down_slow_s, nw_f,
            in_nbrs, out_row_ptr, out_dst, out_slot, tok_idx_2d, counts, slot_of_dm,
        )
        ctx.meta = (
            P, P_fast, M, d, d_ff, d_ff_slow, M_cap, P_d, BLOCK_S, BLOCK_D, BLOCK_F, BLOCK_F_slow,
            dt, dend_gamma.dtype, mlp_norm_w.dtype, norm_w.dtype, emit_pmd, is_allometric, len(opt_slow_mlp),
        )
        if emit_pmd:
            return out_h, out_pmd
        return out_h

    @staticmethod
    def backward(ctx, *grad_outputs):
        (
            hn_c, h_self, hn_self, msg_agg, rp, m_ap_in, ap_lat, g_pre, gru_in,
            zc, hmn, rstd_gru, gu, sw, gu_slow_s, sw_slow_s, mlp_out, gp_c, out_h, rstd_post,
            edge_w, dend_u, dend_v, dend_gam_f,
            gru_w, gru_b, mnw_f, mlp_gu, mlp_down, mlp_gu_slow_s, mlp_down_slow_s, nw_f,
            in_nbrs, out_row_ptr, out_dst, out_slot, tok_idx_2d, counts, slot_of_dm,
        ) = ctx.saved_tensors
        (
            P, P_fast, M, d, d_ff, d_ff_slow, M_cap, P_d, BLOCK_S, BLOCK_D, BLOCK_F, BLOCK_F_slow,
            dt, dgam_dt, mnw_dt, nw_dt, emit_pmd, is_allometric, n_opt_slow,
        ) = ctx.meta
        n_s_tiles = triton.cdiv(M_cap, BLOCK_S)
        n_m_tiles = triton.cdiv(M, BLOCK_S)

        if emit_pmd:
            dh_sub_in, dy_pmd_in = grad_outputs
            BLOCK_M_N = 64
            n_mn = triton.cdiv(M, BLOCK_M_N)
            dnw_part = torch.empty((P, n_mn, d), device=out_h.device, dtype=torch.float32)
            if dh_sub_in is not None:
                # Accumulate SafeRMSNormToPMD bwd DIRECTLY IN-PLACE onto dh_sub_in (ZERO 671 MB alloc + ZERO aten::add_!)
                go_c = dh_sub_in.contiguous()
                _safe_rms_norm_to_pmd_bwd_kernel[(P, n_mn)](
                    out_h, nw_f, rstd_post, dy_pmd_in.contiguous(), go_c, dnw_part,
                    M, n_mn, D_COL=d, BLOCK_M=BLOCK_M_N, ADD_INPLACE=True, num_warps=4,
                )
            else:
                go_c = torch.empty_like(out_h)
                _safe_rms_norm_to_pmd_bwd_kernel[(P, n_mn)](
                    out_h, nw_f, rstd_post, dy_pmd_in.contiguous(), go_c, dnw_part,
                    M, n_mn, D_COL=d, BLOCK_M=BLOCK_M_N, ADD_INPLACE=False, num_warps=4,
                )
            dnorm_w = dnw_part.sum(dim=1).to(dtype=nw_dt)
        else:
            go_c = grad_outputs[0].contiguous()
            dnorm_w = None

        # 1. Disjoint active gather with pad-tile early exit!
        dhm = torch.empty((P, M_cap, d), device=go_c.device, dtype=dt)
        dmlp_out = torch.empty((P, M_cap, d), device=go_c.device, dtype=dt)
        dgp_mlp = torch.empty((P, M_cap), device=go_c.device, dtype=torch.float32)
        _disjoint_write_bwd_active_kernel[(P, n_s_tiles)](
            go_c, mlp_out, gp_c, tok_idx_2d, counts, dhm, dmlp_out, dgp_mlp,
            M, M_cap, P_d=P_d, d=d, BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D,
        )

        # 2. MLP backward
        if not is_allometric:
            dmlp_down = torch.bmm(sw.transpose(1, 2), dmlp_out)
            dsw = torch.bmm(dmlp_out, mlp_down.transpose(1, 2))
            dgu = torch.empty_like(gu)
            _fused_swiglu_2d_bwd_kernel[(P, n_s_tiles)](
                gu, dsw, counts, dgu, M_cap, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            dmlp_gu = torch.bmm(hmn.transpose(1, 2), dgu)
            dhmn = torch.bmm(dgu, mlp_gu.transpose(1, 2))
            dmlp_gu_slow = None
            dmlp_down_slow = None
        else:
            P_slow = P - P_fast
            D_fast = P_fast // P_d
            dmlp_down = torch.bmm(sw.transpose(1, 2), dmlp_out[:P_fast])
            dsw_f = torch.bmm(dmlp_out[:P_fast], mlp_down.transpose(1, 2))
            dgu_f = torch.empty_like(gu)
            _fused_swiglu_2d_bwd_kernel[(P_fast, n_s_tiles)](
                gu, dsw_f, counts[:D_fast], dgu_f, M_cap, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            dmlp_gu = torch.bmm(hmn[:P_fast].transpose(1, 2), dgu_f)

            dmlp_down_slow = torch.bmm(sw_slow_s.transpose(1, 2), dmlp_out[P_fast:])
            dsw_s = torch.bmm(dmlp_out[P_fast:], mlp_down_slow_s.transpose(1, 2))
            dgu_s = torch.empty_like(gu_slow_s)
            _fused_swiglu_2d_bwd_kernel[(P_slow, n_s_tiles)](
                gu_slow_s, dsw_s, counts[D_fast:], dgu_s, M_cap, P_d=P_d, D_FF=d_ff_slow,
                BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F_slow, num_warps=4,
            )
            dmlp_gu_slow = torch.bmm(hmn[P_fast:].transpose(1, 2), dgu_s)

            dhmn = torch.empty((P, M_cap, d), device=go_c.device, dtype=dt)
            torch.bmm(dgu_f, mlp_gu.transpose(1, 2), out=dhmn[:P_fast])
            torch.bmm(dgu_s, mlp_gu_slow_s.transpose(1, 2), out=dhmn[P_fast:])

        # 3. Fused GRU + SafeRMSNorm backward (pad-tile early exit!)
        dhs = torch.empty((P, M_cap, d), device=go_c.device, dtype=dt)
        dzc = torch.empty_like(zc)
        dgp = torch.empty_like(gp_c)
        dmnw_p = torch.empty((P, n_s_tiles, d), device=go_c.device, dtype=torch.float32)
        dgb_p = torch.empty((P, n_s_tiles, 2 * d), device=go_c.device, dtype=torch.float32)
        _fused_gru_saferms_bwd_kernel[(P, n_s_tiles)](
            h_self, zc, gru_b, gp_c, mnw_f, rstd_gru, counts, dhm, dhmn, dgp_mlp,
            dhs, dzc, dgp, dmnw_p, dgb_p, M_cap, n_s_tiles, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, num_warps=4,
        )
        dmlp_norm_w = dmnw_p.sum(dim=1).to(dtype=mnw_dt)
        dgru_b = dgb_p.sum(dim=1).to(dtype=gru_b.dtype)

        # 4. GRU input GEMM + Fused DendCat backward (pad-tile early exit!)
        dgru_w = torch.bmm(gru_in.transpose(1, 2), dzc)
        dgru_in = torch.bmm(dzc, gru_w.transpose(1, 2))

        dhns_cat = torch.empty((P, M_cap, d), device=go_c.device, dtype=dt)
        dma_cat = torch.empty((P, M_cap, d), device=go_c.device, dtype=dt)
        dgpre = torch.empty((P, M_cap, d), device=go_c.device, dtype=dt)
        dgam_p = torch.empty((P, n_s_tiles, d), device=go_c.device, dtype=torch.float32)
        _fused_dend_cat_bwd_kernel[(P, n_s_tiles)](
            msg_agg, g_pre, dend_gam_f, dgru_in, counts, dhns_cat, dma_cat, dgpre, dgam_p,
            M_cap, n_s_tiles, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, num_warps=4,
        )
        ddend_gamma = dgam_p.sum(dim=1).to(dtype=dgam_dt)

        ddend_v = torch.bmm(ap_lat.transpose(1, 2), dgpre)
        dap_lat = torch.bmm(dgpre, dend_v.transpose(1, 2))
        ddend_u = torch.bmm(m_ap_in.transpose(1, 2), dap_lat)
        dm_ap_in = torch.bmm(dap_lat, dend_u.transpose(1, 2))

        # Accumulate dm_ap_in in-place into dma_cat & dhns_cat!
        dma_cat.add_(dm_ap_in)
        dhns_cat.add_(dm_ap_in, alpha=0.5)

        # 5. 3-nbr message + CSR rich-club backward
        drp = torch.empty((P, M_cap, 3), device=go_c.device, dtype=torch.float32)
        _fused_3nbr_msg_bwd_rp_kernel[(P, n_s_tiles)](
            dma_cat, hn_c, in_nbrs, tok_idx_2d, counts, drp,
            M, M_cap, P_d=P_d, d=d, BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D,
        )
        rp_f = rp.float()
        drl_f = rp_f * (drp - (drp * rp_f).sum(dim=-1, keepdim=True))
        s_ar = torch.arange(M_cap, device=go_c.device, dtype=torch.int32).unsqueeze(0)
        valid_dm = (s_ar < counts.unsqueeze(1)).unsqueeze(1).expand(counts.size(0), P_d, M_cap).reshape(P, M_cap, 1)
        drl = (drl_f * valid_dm).to(dtype=dt)

        dedge_w = torch.bmm(hn_self.transpose(1, 2), drl)
        dedge_b = drl.sum(dim=1)
        dhns_cat.baddbmm_(drl, edge_w.transpose(1, 2))

        dhn = torch.empty_like(hn_c)
        _csr_richclub_hn_bwd_kernel[(P, n_m_tiles)](
            dhns_cat, dma_cat, rp,
            out_row_ptr, out_dst, out_slot, slot_of_dm, dhn,
            M, M_cap, P_d=P_d, d=d, BLOCK_M=BLOCK_S, BLOCK_D=BLOCK_D,
        )

        # 6. Disjoint dh_fresh (dhs on active 25%, go_c on inactive 75%)
        dh_fresh = torch.empty_like(go_c)
        _disjoint_dh_fresh_bwd_kernel[(P, n_m_tiles)](
            go_c, dhs, slot_of_dm, dh_fresh,
            M, M_cap, P_d=P_d, d=d, BLOCK_M=BLOCK_S, BLOCK_D=BLOCK_D,
        )

        base_grads = (
            dh_fresh, dhn, dgp,
            dedge_w, dedge_b, ddend_u, ddend_v, ddend_gamma,
            dgru_w, dgru_b, dmlp_norm_w, dmlp_gu, dmlp_down, dnorm_w,
            None, None, None, None,
            None, None, None, None,
            None,
        )
        if n_opt_slow == 2:
            return (*base_grads, dmlp_gu_slow, dmlp_down_slow)
        return base_grads


# Backward-compat alias for unit test script
class _R117ExactCorticalStepFn:
    @staticmethod
    def apply(
        h_fresh, hn, gate_p,
        edge_w, edge_b, dend_u, dend_v, dend_gamma,
        gru_w, gru_b, mlp_norm_w, mlp_gu, mlp_down,
        in_nbrs, out_row_ptr, out_dst, out_slot,
        tok_idx_2d, counts, slot_of_dm, P_d: int,
    ):
        dummy_nw = torch.ones((h_fresh.size(0), h_fresh.size(2)), device=h_fresh.device, dtype=torch.float32)
        if isinstance(mlp_gu, tuple):
            gu_f, gu_s = mlp_gu
            dn_f, dn_s = mlp_down
            return _R117ExactCorticalStepWithNormFn.apply(
                h_fresh, hn, gate_p,
                edge_w, edge_b, dend_u, dend_v, dend_gamma,
                gru_w, gru_b, mlp_norm_w, gu_f, dn_f, dummy_nw,
                in_nbrs, out_row_ptr, out_dst, out_slot,
                tok_idx_2d, counts, slot_of_dm, P_d,
                False,
                gu_s, dn_s,
            )
        return _R117ExactCorticalStepWithNormFn.apply(
            h_fresh, hn, gate_p,
            edge_w, edge_b, dend_u, dend_v, dend_gamma,
            gru_w, gru_b, mlp_norm_w, mlp_gu, mlp_down, dummy_nw,
            in_nbrs, out_row_ptr, out_dst, out_slot,
            tok_idx_2d, counts, slot_of_dm, P_d,
            False,
        )


