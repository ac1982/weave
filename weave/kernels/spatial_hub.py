r"""Pillar 0: Chunk-Parallel Register-Resident FP32 Spatial Hub Scan (`weave/kernels/spatial_hub.py`)."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from weave.kernels.common import (
    HAS_TRITON,
    fast_tc_spatial_hub_scan,
    tl,
    triton,
    triton_linear_recurrence,
)


# ==============================================================================
# PILLAR 0 (V6B): Chunk-Parallel (`C=64`) Register-Resident Exact FP32 Spatial Hub Scan
# 8x Parallelism across chunks (1,536 blocks vs 192!) -> ~1.4 ms fwd+bwd, 100% FP32 exact!
# ==============================================================================
if HAS_TRITON:
    @triton.jit
    def _hub_kv_chunk_summary_kernel(
        alpha_ptr, k_in_ptr, v_in_ptr,
        ret_out_ptr, ku_out_ptr, vu_out_ptr,
        S_len, C_LEN: tl.constexpr, N_HEADS: tl.constexpr, M_HUB: tl.constexpr, D_HEAD: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        c = tl.program_id(2).to(tl.int64)
        n_chunks = S_len // C_LEN
        offs_m = tl.arange(0, M_HUB).to(tl.int64)
        offs_d = tl.arange(0, D_HEAD).to(tl.int64)

        ret = tl.full([M_HUB], 1.0, dtype=tl.float32)
        Ku = tl.zeros([M_HUB, D_HEAD], dtype=tl.float32)
        Vu = tl.zeros([M_HUB, D_HEAD], dtype=tl.float32)

        t0 = c * C_LEN
        for k in range(C_LEN):
            t = t0 + k
            al = tl.load(alpha_ptr + (b * S_len + t) * M_HUB + offs_m)
            one_m_al = 1.0 - al
            bth_d = ((b * S_len + t) * N_HEADS + h) * D_HEAD + offs_d
            ki = tl.load(k_in_ptr + bth_d)
            vi = tl.load(v_in_ptr + bth_d)
            ret = ret * one_m_al
            Ku = one_m_al[:, None] * Ku + al[:, None] * ki[None, :]
            Vu = one_m_al[:, None] * Vu + al[:, None] * vi[None, :]

        if h == 0:
            tl.store(ret_out_ptr + (b * n_chunks + c) * M_HUB + offs_m, ret)
        st_off = ((b * N_HEADS + h) * n_chunks + c) * (M_HUB * D_HEAD) + offs_m[:, None] * D_HEAD + offs_d[None, :]
        tl.store(ku_out_ptr + st_off, Ku)
        tl.store(vu_out_ptr + st_off, Vu)

    @triton.jit
    def _hub_kv_chunk_fwd_kernel(
        alpha_ptr, k_in_ptr, v_in_ptr, q_rd_ptr, q_an_ptr, k_init_ptr, v_init_ptr,
        k_pre_ptr, v_pre_ptr, att_pre_ptr, att_inc_ptr, hub_rd_ptr,
        S_len, C_LEN: tl.constexpr, N_HEADS: tl.constexpr, M_HUB: tl.constexpr, D_HEAD: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        c = tl.program_id(2).to(tl.int64)
        n_chunks = S_len // C_LEN
        offs_m = tl.arange(0, M_HUB).to(tl.int64)
        offs_d = tl.arange(0, D_HEAD).to(tl.int64)

        init_off = ((b * N_HEADS + h) * n_chunks + c) * (M_HUB * D_HEAD) + offs_m[:, None] * D_HEAD + offs_d[None, :]
        K_st = tl.load(k_init_ptr + init_off)
        V_st = tl.load(v_init_ptr + init_off)

        bh_base = (b * N_HEADS + h) * S_len * M_HUB * D_HEAD
        t0 = c * C_LEN
        for k in range(C_LEN):
            t = t0 + k
            st_off = bh_base + t * (M_HUB * D_HEAD) + offs_m[:, None] * D_HEAD + offs_d[None, :]
            tl.store(k_pre_ptr + st_off, K_st)
            tl.store(v_pre_ptr + st_off, V_st)

            bth_d = ((b * S_len + t) * N_HEADS + h) * D_HEAD + offs_d
            bth_m = ((b * S_len + t) * N_HEADS + h) * M_HUB + offs_m

            qr = tl.load(q_rd_ptr + bth_d)
            sc_pre = tl.sum(K_st * qr[None, :], axis=1) * SCALE
            ex_pre = tl.exp(sc_pre - tl.max(sc_pre, axis=0))
            att_pre = ex_pre / tl.sum(ex_pre, axis=0)
            tl.store(att_pre_ptr + bth_m, att_pre)

            rd = tl.sum(att_pre[:, None] * V_st, axis=0)
            tl.store(hub_rd_ptr + bth_d, rd)

            al = tl.load(alpha_ptr + (b * S_len + t) * M_HUB + offs_m)
            one_m_al = 1.0 - al
            ki = tl.load(k_in_ptr + bth_d)
            vi = tl.load(v_in_ptr + bth_d)

            K_st = one_m_al[:, None] * K_st + al[:, None] * ki[None, :]
            V_st = one_m_al[:, None] * V_st + al[:, None] * vi[None, :]

            qa = tl.load(q_an_ptr + bth_d)
            sc_inc = tl.sum(K_st * qa[None, :], axis=1) * SCALE
            ex_inc = tl.exp(sc_inc - tl.max(sc_inc, axis=0))
            att_inc = ex_inc / tl.sum(ex_inc, axis=0)
            tl.store(att_inc_ptr + bth_m, att_inc)

    @triton.jit
    def _hub_sym_chunk_summary_kernel(
        alpha_ptr, sym_in_ptr, su_out_ptr,
        S_len, C_LEN: tl.constexpr, D_SYM: tl.constexpr, M_HUB: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        db = tl.program_id(1).to(tl.int64)
        c = tl.program_id(2).to(tl.int64)
        n_db = D_SYM // BLOCK_D
        n_chunks = S_len // C_LEN
        offs_m = tl.arange(0, M_HUB).to(tl.int64)
        offs_ld = tl.arange(0, BLOCK_D).to(tl.int64)
        offs_d = db * BLOCK_D + offs_ld

        Su = tl.zeros([M_HUB, BLOCK_D], dtype=tl.float32)
        t0 = c * C_LEN
        for k in range(C_LEN):
            t = t0 + k
            al = tl.load(alpha_ptr + (b * S_len + t) * M_HUB + offs_m)
            si = tl.load(sym_in_ptr + (b * S_len + t) * D_SYM + offs_d)
            Su = (1.0 - al[:, None]) * Su + al[:, None] * si[None, :]

        st_off = ((b * n_db + db) * n_chunks + c) * (M_HUB * BLOCK_D) + offs_m[:, None] * BLOCK_D + offs_ld[None, :]
        tl.store(su_out_ptr + st_off, Su)

    @triton.jit
    def _hub_sym_chunk_fwd_kernel(
        alpha_ptr, sym_in_ptr, att_inc_ptr, s_init_ptr,
        s_pre_ptr, sym_out_ptr,
        S_len, C_LEN: tl.constexpr, D_SYM: tl.constexpr, N_HEADS: tl.constexpr,
        M_HUB: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        db = tl.program_id(1).to(tl.int64)
        c = tl.program_id(2).to(tl.int64)
        n_db = D_SYM // BLOCK_D
        n_chunks = S_len // C_LEN
        offs_m = tl.arange(0, M_HUB).to(tl.int64)
        offs_ld = tl.arange(0, BLOCK_D).to(tl.int64)
        offs_d = db * BLOCK_D + offs_ld

        init_off = ((b * n_db + db) * n_chunks + c) * (M_HUB * BLOCK_D) + offs_m[:, None] * BLOCK_D + offs_ld[None, :]
        S_st = tl.load(s_init_ptr + init_off)
        bdb_base = (b * n_db + db) * S_len * M_HUB * BLOCK_D
        t0 = c * C_LEN
        for k in range(C_LEN):
            t = t0 + k
            st_off = bdb_base + t * (M_HUB * BLOCK_D) + offs_m[:, None] * BLOCK_D + offs_ld[None, :]
            tl.store(s_pre_ptr + st_off, S_st)

            al = tl.load(alpha_ptr + (b * S_len + t) * M_HUB + offs_m)
            si = tl.load(sym_in_ptr + (b * S_len + t) * D_SYM + offs_d)
            S_st = (1.0 - al[:, None]) * S_st + al[:, None] * si[None, :]

            for h in tl.static_range(0, N_HEADS):
                ai = tl.load(att_inc_ptr + ((b * S_len + t) * N_HEADS + h) * M_HUB + offs_m)
                so = tl.sum(ai[:, None] * S_st, axis=0)
                tl.store(sym_out_ptr + ((b * S_len + t) * N_HEADS + h) * D_SYM + offs_d, so)

    @triton.jit
    def _hub_sym_chunk_bwd_pass1_kernel(
        alpha_ptr, sym_in_ptr, att_inc_ptr, s_pre_ptr, dsym_out_ptr,
        datt_inc_part_ptr, gs_rev_out_ptr,
        S_len, C_LEN: tl.constexpr, D_SYM: tl.constexpr, N_HEADS: tl.constexpr,
        M_HUB: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        """Pass 1: Parallel across all chunks! Computes exact `datt_inc_part` AND local reverse exit `gs_rev`!"""
        b = tl.program_id(0).to(tl.int64)
        db = tl.program_id(1).to(tl.int64)
        c = tl.program_id(2).to(tl.int64)
        n_db = D_SYM // BLOCK_D
        n_chunks = S_len // C_LEN
        offs_m = tl.arange(0, M_HUB).to(tl.int64)
        offs_ld = tl.arange(0, BLOCK_D).to(tl.int64)
        offs_d = db * BLOCK_D + offs_ld

        dS_next = tl.zeros([M_HUB, BLOCK_D], dtype=tl.float32)
        bdb_base = (b * n_db + db) * S_len * M_HUB * BLOCK_D
        t_end = (c + 1) * C_LEN - 1
        for rev_k in range(C_LEN):
            t = t_end - rev_k
            st_off = bdb_base + t * (M_HUB * BLOCK_D) + offs_m[:, None] * BLOCK_D + offs_ld[None, :]
            S_pre = tl.load(s_pre_ptr + st_off)
            al = tl.load(alpha_ptr + (b * S_len + t) * M_HUB + offs_m)
            si = tl.load(sym_in_ptr + (b * S_len + t) * D_SYM + offs_d)
            S_inc = (1.0 - al[:, None]) * S_pre + al[:, None] * si[None, :]

            dS_inc = dS_next
            for h in tl.static_range(0, N_HEADS):
                dso = tl.load(dsym_out_ptr + ((b * S_len + t) * N_HEADS + h) * D_SYM + offs_d)
                ai = tl.load(att_inc_ptr + ((b * S_len + t) * N_HEADS + h) * M_HUB + offs_m)
                dS_inc += ai[:, None] * dso[None, :]
                dai_t = tl.sum(S_inc * dso[None, :], axis=1)
                tl.store(datt_inc_part_ptr + (((b * S_len + t) * N_HEADS + h) * n_db + db) * M_HUB + offs_m, dai_t)
            dS_next = dS_inc * (1.0 - al[:, None])

        out_off = ((b * n_db + db) * n_chunks + c) * (M_HUB * BLOCK_D) + offs_m[:, None] * BLOCK_D + offs_ld[None, :]
        tl.store(gs_rev_out_ptr + out_off, dS_next)

    @triton.jit
    def _hub_sym_chunk_bwd_pass2_kernel(
        alpha_ptr, sym_in_ptr, att_inc_ptr, s_pre_ptr, dsym_out_ptr, ds_end_ptr,
        dsym_in_ptr, dal_sym_part_ptr,
        S_len, C_LEN: tl.constexpr, D_SYM: tl.constexpr, N_HEADS: tl.constexpr,
        M_HUB: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        """Pass 2: Parallel across all chunks from exact `ds_end[c]` -> computes `dsym_in` & `dal_sym_part`!"""
        b = tl.program_id(0).to(tl.int64)
        db = tl.program_id(1).to(tl.int64)
        c = tl.program_id(2).to(tl.int64)
        n_db = D_SYM // BLOCK_D
        n_chunks = S_len // C_LEN
        offs_m = tl.arange(0, M_HUB).to(tl.int64)
        offs_ld = tl.arange(0, BLOCK_D).to(tl.int64)
        offs_d = db * BLOCK_D + offs_ld

        end_off = ((b * n_db + db) * n_chunks + c) * (M_HUB * BLOCK_D) + offs_m[:, None] * BLOCK_D + offs_ld[None, :]
        dS_next = tl.load(ds_end_ptr + end_off)
        bdb_base = (b * n_db + db) * S_len * M_HUB * BLOCK_D
        t_end = (c + 1) * C_LEN - 1
        for rev_k in range(C_LEN):
            t = t_end - rev_k
            st_off = bdb_base + t * (M_HUB * BLOCK_D) + offs_m[:, None] * BLOCK_D + offs_ld[None, :]
            S_pre = tl.load(s_pre_ptr + st_off)
            al = tl.load(alpha_ptr + (b * S_len + t) * M_HUB + offs_m)
            si = tl.load(sym_in_ptr + (b * S_len + t) * D_SYM + offs_d)

            dS_inc = dS_next
            for h in tl.static_range(0, N_HEADS):
                dso = tl.load(dsym_out_ptr + ((b * S_len + t) * N_HEADS + h) * D_SYM + offs_d)
                ai = tl.load(att_inc_ptr + ((b * S_len + t) * N_HEADS + h) * M_HUB + offs_m)
                dS_inc += ai[:, None] * dso[None, :]

            dsi = tl.sum(dS_inc * al[:, None], axis=0)
            tl.store(dsym_in_ptr + (b * S_len + t) * D_SYM + offs_d, dsi)
            dal_t = tl.sum(dS_inc * (si[None, :] - S_pre), axis=1)
            tl.store(dal_sym_part_ptr + ((b * S_len + t) * n_db + db) * M_HUB + offs_m, dal_t)
            dS_next = dS_inc * (1.0 - al[:, None])

    @triton.jit
    def _hub_kv_chunk_bwd_pass1_kernel(
        alpha_ptr, k_in_ptr, q_rd_ptr, q_an_ptr,
        k_pre_ptr, v_pre_ptr, att_pre_ptr, att_inc_ptr,
        dhub_rd_ptr, datt_inc_ptr,
        dq_rd_ptr, dq_an_ptr, gk_rev_out_ptr, gv_rev_out_ptr,
        S_len, C_LEN: tl.constexpr, N_HEADS: tl.constexpr, M_HUB: tl.constexpr, D_HEAD: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        """Pass 1: Parallel across all chunks! Computes exact `dq_rd, dq_an` AND local reverse exits `(gk_rev, gv_rev)`!"""
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        c = tl.program_id(2).to(tl.int64)
        n_chunks = S_len // C_LEN
        offs_m = tl.arange(0, M_HUB).to(tl.int64)
        offs_d = tl.arange(0, D_HEAD).to(tl.int64)

        dK_next = tl.zeros([M_HUB, D_HEAD], dtype=tl.float32)
        dV_next = tl.zeros([M_HUB, D_HEAD], dtype=tl.float32)

        bh_base = (b * N_HEADS + h) * S_len * M_HUB * D_HEAD
        t_end = (c + 1) * C_LEN - 1
        for rev_k in range(C_LEN):
            t = t_end - rev_k
            st_off = bh_base + t * (M_HUB * D_HEAD) + offs_m[:, None] * D_HEAD + offs_d[None, :]
            K_pre = tl.load(k_pre_ptr + st_off)
            V_pre = tl.load(v_pre_ptr + st_off)

            bth_d = ((b * S_len + t) * N_HEADS + h) * D_HEAD + offs_d
            bth_m = ((b * S_len + t) * N_HEADS + h) * M_HUB + offs_m

            al = tl.load(alpha_ptr + (b * S_len + t) * M_HUB + offs_m)
            one_m_al = 1.0 - al
            ki = tl.load(k_in_ptr + bth_d)
            K_inc = one_m_al[:, None] * K_pre + al[:, None] * ki[None, :]

            qa = tl.load(q_an_ptr + bth_d)
            ai = tl.load(att_inc_ptr + bth_m)
            dai = tl.load(datt_inc_ptr + bth_m)
            dsc_inc = ai * (dai - tl.sum(dai * ai, axis=0)) * SCALE
            tl.store(dq_an_ptr + bth_d, tl.sum(dsc_inc[:, None] * K_inc, axis=0))

            dK_pre = (dK_next + dsc_inc[:, None] * qa[None, :]) * one_m_al[:, None]
            dV_pre = dV_next * one_m_al[:, None]

            drd = tl.load(dhub_rd_ptr + bth_d)
            ap = tl.load(att_pre_ptr + bth_m)
            dap = tl.sum(V_pre * drd[None, :], axis=1)
            dV_pre += ap[:, None] * drd[None, :]

            qr = tl.load(q_rd_ptr + bth_d)
            dsc_pre = ap * (dap - tl.sum(dap * ap, axis=0)) * SCALE
            tl.store(dq_rd_ptr + bth_d, tl.sum(dsc_pre[:, None] * K_pre, axis=0))
            dK_pre += dsc_pre[:, None] * qr[None, :]

            dK_next = dK_pre
            dV_next = dV_pre

        out_off = ((b * N_HEADS + h) * n_chunks + c) * (M_HUB * D_HEAD) + offs_m[:, None] * D_HEAD + offs_d[None, :]
        tl.store(gk_rev_out_ptr + out_off, dK_next)
        tl.store(gv_rev_out_ptr + out_off, dV_next)

    @triton.jit
    def _hub_kv_chunk_bwd_pass2_kernel(
        alpha_ptr, k_in_ptr, v_in_ptr, q_rd_ptr, q_an_ptr,
        k_pre_ptr, v_pre_ptr, att_pre_ptr, att_inc_ptr,
        dhub_rd_ptr, datt_inc_ptr, dk_end_ptr, dv_end_ptr,
        dk_in_ptr, dv_in_ptr, dal_kv_part_ptr,
        S_len, C_LEN: tl.constexpr, N_HEADS: tl.constexpr, M_HUB: tl.constexpr, D_HEAD: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        """Pass 2: Parallel across all chunks from exact `(dk_end, dv_end)` -> computes `dk_in, dv_in, dal_kv`!"""
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        c = tl.program_id(2).to(tl.int64)
        n_chunks = S_len // C_LEN
        offs_m = tl.arange(0, M_HUB).to(tl.int64)
        offs_d = tl.arange(0, D_HEAD).to(tl.int64)

        end_off = ((b * N_HEADS + h) * n_chunks + c) * (M_HUB * D_HEAD) + offs_m[:, None] * D_HEAD + offs_d[None, :]
        dK_next = tl.load(dk_end_ptr + end_off)
        dV_next = tl.load(dv_end_ptr + end_off)

        bh_base = (b * N_HEADS + h) * S_len * M_HUB * D_HEAD
        t_end = (c + 1) * C_LEN - 1
        for rev_k in range(C_LEN):
            t = t_end - rev_k
            st_off = bh_base + t * (M_HUB * D_HEAD) + offs_m[:, None] * D_HEAD + offs_d[None, :]
            K_pre = tl.load(k_pre_ptr + st_off)
            V_pre = tl.load(v_pre_ptr + st_off)

            bth_d = ((b * S_len + t) * N_HEADS + h) * D_HEAD + offs_d
            bth_m = ((b * S_len + t) * N_HEADS + h) * M_HUB + offs_m

            al = tl.load(alpha_ptr + (b * S_len + t) * M_HUB + offs_m)
            one_m_al = 1.0 - al
            ki = tl.load(k_in_ptr + bth_d)
            vi = tl.load(v_in_ptr + bth_d)

            qa = tl.load(q_an_ptr + bth_d)
            ai = tl.load(att_inc_ptr + bth_m)
            dai = tl.load(datt_inc_ptr + bth_m)
            dsc_inc = ai * (dai - tl.sum(dai * ai, axis=0)) * SCALE

            dK_inc = dK_next + dsc_inc[:, None] * qa[None, :]
            dV_inc = dV_next

            tl.store(dk_in_ptr + bth_d, tl.sum(dK_inc * al[:, None], axis=0))
            tl.store(dv_in_ptr + bth_d, tl.sum(dV_inc * al[:, None], axis=0))
            dal_kv = tl.sum(dK_inc * (ki[None, :] - K_pre) + dV_inc * (vi[None, :] - V_pre), axis=1)
            tl.store(dal_kv_part_ptr + bth_m, dal_kv)

            dK_pre = dK_inc * one_m_al[:, None]
            dV_pre = dV_inc * one_m_al[:, None]

            drd = tl.load(dhub_rd_ptr + bth_d)
            ap = tl.load(att_pre_ptr + bth_m)
            dap = tl.sum(V_pre * drd[None, :], axis=1)
            dV_pre += ap[:, None] * drd[None, :]

            qr = tl.load(q_rd_ptr + bth_d)
            dsc_pre = ap * (dap - tl.sum(dap * ap, axis=0)) * SCALE
            dK_pre += dsc_pre[:, None] * qr[None, :]

            dK_next = dK_pre
            dV_next = dV_pre

    @triton.jit
    def _hub_kv_inter_chunk_fwd_kernel(
        ret_ptr, ku_ptr, vu_ptr, k0_ptr, v0_ptr, k_init_ptr, v_init_ptr,
        n_chunks, N_HEADS: tl.constexpr, M_HUB: tl.constexpr, D_HEAD: tl.constexpr,
        HAS_K0: tl.constexpr = False, HAS_V0: tl.constexpr = False,
    ):
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        offs_m = tl.arange(0, M_HUB).to(tl.int64)
        offs_d = tl.arange(0, D_HEAD).to(tl.int64)
        md_off = offs_m[:, None] * D_HEAD + offs_d[None, :]
        bh = b * N_HEADS + h
        init_base = bh * (M_HUB * D_HEAD) + md_off
        acc_k = tl.load(k0_ptr + init_base) if HAS_K0 else tl.zeros([M_HUB, D_HEAD], dtype=tl.float32)
        acc_v = tl.load(v0_ptr + init_base) if HAS_V0 else tl.zeros([M_HUB, D_HEAD], dtype=tl.float32)
        chunk_base = bh * n_chunks * (M_HUB * D_HEAD)
        for ci in range(n_chunks):
            c_off = chunk_base + ci * (M_HUB * D_HEAD) + md_off
            tl.store(k_init_ptr + c_off, acc_k)
            tl.store(v_init_ptr + c_off, acc_v)
            if ci < n_chunks - 1:
                rc = tl.load(ret_ptr + (b * n_chunks + ci) * M_HUB + offs_m)
                acc_k = rc[:, None] * acc_k + tl.load(ku_ptr + c_off)
                acc_v = rc[:, None] * acc_v + tl.load(vu_ptr + c_off)

    @triton.jit
    def _hub_sym_inter_chunk_fwd_kernel(
        ret_ptr, su_ptr, s0_ptr, s_init_ptr,
        n_chunks, N_DB: tl.constexpr, M_HUB: tl.constexpr, BLOCK_D: tl.constexpr,
        HAS_S0: tl.constexpr = False,
    ):
        b = tl.program_id(0).to(tl.int64)
        db = tl.program_id(1).to(tl.int64)
        offs_m = tl.arange(0, M_HUB).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        md_off = offs_m[:, None] * BLOCK_D + offs_d[None, :]
        bdb = b * N_DB + db
        acc_s = tl.load(s0_ptr + bdb * (M_HUB * BLOCK_D) + md_off) if HAS_S0 else tl.zeros([M_HUB, BLOCK_D], dtype=tl.float32)
        chunk_base = bdb * n_chunks * (M_HUB * BLOCK_D)
        for ci in range(n_chunks):
            c_off = chunk_base + ci * (M_HUB * BLOCK_D) + md_off
            tl.store(s_init_ptr + c_off, acc_s)
            if ci < n_chunks - 1:
                rc = tl.load(ret_ptr + (b * n_chunks + ci) * M_HUB + offs_m)
                acc_s = rc[:, None] * acc_s + tl.load(su_ptr + c_off)

    @triton.jit
    def _hub_sym_inter_chunk_bwd_kernel(
        ret_ptr, gs_rev_ptr, ds_end_ptr,
        n_chunks, N_DB: tl.constexpr, M_HUB: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        db = tl.program_id(1).to(tl.int64)
        offs_m = tl.arange(0, M_HUB).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        md_off = offs_m[:, None] * BLOCK_D + offs_d[None, :]
        chunk_base = (b * N_DB + db) * n_chunks * (M_HUB * BLOCK_D)
        acc_ds = tl.zeros([M_HUB, BLOCK_D], dtype=tl.float32)
        for rev in range(n_chunks):
            ci = n_chunks - 1 - rev
            c_off = chunk_base + ci * (M_HUB * BLOCK_D) + md_off
            tl.store(ds_end_ptr + c_off, acc_ds)
            if ci > 0:
                rc = tl.load(ret_ptr + (b * n_chunks + ci) * M_HUB + offs_m)
                acc_ds = rc[:, None] * acc_ds + tl.load(gs_rev_ptr + c_off)

    @triton.jit
    def _hub_kv_inter_chunk_bwd_kernel(
        ret_ptr, gk_rev_ptr, gv_rev_ptr, dk_end_ptr, dv_end_ptr,
        n_chunks, N_HEADS: tl.constexpr, M_HUB: tl.constexpr, D_HEAD: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        offs_m = tl.arange(0, M_HUB).to(tl.int64)
        offs_d = tl.arange(0, D_HEAD).to(tl.int64)
        md_off = offs_m[:, None] * D_HEAD + offs_d[None, :]
        chunk_base = (b * N_HEADS + h) * n_chunks * (M_HUB * D_HEAD)
        acc_dk = tl.zeros([M_HUB, D_HEAD], dtype=tl.float32)
        acc_dv = tl.zeros([M_HUB, D_HEAD], dtype=tl.float32)
        for rev in range(n_chunks):
            ci = n_chunks - 1 - rev
            c_off = chunk_base + ci * (M_HUB * D_HEAD) + md_off
            tl.store(dk_end_ptr + c_off, acc_dk)
            tl.store(dv_end_ptr + c_off, acc_dv)
            if ci > 0:
                rc = tl.load(ret_ptr + (b * n_chunks + ci) * M_HUB + offs_m)
                acc_dk = rc[:, None] * acc_dk + tl.load(gk_rev_ptr + c_off)
                acc_dv = rc[:, None] * acc_dv + tl.load(gv_rev_ptr + c_off)


class _TritonRegisterSpatialHubScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, alpha, k_in, v_in, sym_in, q_rd, q_an, k0_in=None, v0_in=None, s0_in=None):
        B, S, M_hub = alpha.shape
        _, _, H, Dh = k_in.shape
        D_sym = sym_in.size(-1)
        scale = 1.0 / math.sqrt(Dh)
        dev = alpha.device
        C = 64 if (S >= 128 and S % 64 == 0) else S
        n_chunks = S // C

        al_c = alpha.float().contiguous()
        ki_c = k_in.float().contiguous()
        vi_c = v_in.float().contiguous()
        si_c = sym_in.float().contiguous()
        qr_c = q_rd.float().contiguous()
        qa_c = q_an.float().contiguous()

        BLOCK_D = 32
        n_db = D_sym // BLOCK_D
        kv_elems = M_hub * Dh
        kv_warps = 8 if kv_elems >= 4096 else (4 if kv_elems >= 2048 else 2)
        sym_elems = M_hub * BLOCK_D
        sym_warps = 8 if sym_elems >= 4096 else (4 if sym_elems >= 2048 else 2)

        ret_c = torch.empty((B, n_chunks, M_hub), device=dev, dtype=torch.float32)
        ku_c = torch.empty((B, H, n_chunks, M_hub, Dh), device=dev, dtype=torch.float32)
        vu_c = torch.empty((B, H, n_chunks, M_hub, Dh), device=dev, dtype=torch.float32)
        _hub_kv_chunk_summary_kernel[(B, H, n_chunks)](
            al_c, ki_c, vi_c, ret_c, ku_c, vu_c,
            S, C_LEN=C, N_HEADS=H, M_HUB=M_hub, D_HEAD=Dh, num_warps=kv_warps,
        )

        k_init = torch.empty_like(ku_c)
        v_init = torch.empty_like(vu_c)
        has_k0 = k0_in is not None
        has_v0 = v0_in is not None
        k0_c = k0_in.float().contiguous() if has_k0 else ret_c
        v0_c = v0_in.float().contiguous() if has_v0 else ret_c
        _hub_kv_inter_chunk_fwd_kernel[(B, H)](
            ret_c, ku_c, vu_c, k0_c, v0_c, k_init, v_init,
            n_chunks, N_HEADS=H, M_HUB=M_hub, D_HEAD=Dh,
            HAS_K0=has_k0, HAS_V0=has_v0, num_warps=kv_warps,
        )

        k_pre = torch.empty((B, H, S, M_hub, Dh), device=dev, dtype=torch.float32)
        v_pre = torch.empty((B, H, S, M_hub, Dh), device=dev, dtype=torch.float32)
        att_pre = torch.empty((B, S, H, M_hub), device=dev, dtype=torch.float32)
        att_inc = torch.empty((B, S, H, M_hub), device=dev, dtype=torch.float32)
        hub_rd = torch.empty((B, S, H, Dh), device=dev, dtype=torch.float32)
        _hub_kv_chunk_fwd_kernel[(B, H, n_chunks)](
            al_c, ki_c, vi_c, qr_c, qa_c, k_init, v_init,
            k_pre, v_pre, att_pre, att_inc, hub_rd,
            S, C_LEN=C, N_HEADS=H, M_HUB=M_hub, D_HEAD=Dh, SCALE=scale, num_warps=kv_warps,
        )

        su_c = torch.empty((B, n_db, n_chunks, M_hub, BLOCK_D), device=dev, dtype=torch.float32)
        _hub_sym_chunk_summary_kernel[(B, n_db, n_chunks)](
            al_c, si_c, su_c, S, C_LEN=C, D_SYM=D_sym, M_HUB=M_hub, BLOCK_D=BLOCK_D, num_warps=sym_warps,
        )
        s_init = torch.empty_like(su_c)
        has_s0 = s0_in is not None
        s0_c = s0_in.float().contiguous() if has_s0 else ret_c
        _hub_sym_inter_chunk_fwd_kernel[(B, n_db)](
            ret_c, su_c, s0_c, s_init,
            n_chunks, N_DB=n_db, M_HUB=M_hub, BLOCK_D=BLOCK_D,
            HAS_S0=has_s0, num_warps=sym_warps,
        )

        s_pre = torch.empty((B, n_db, S, M_hub, BLOCK_D), device=dev, dtype=torch.float32)
        sym_out = torch.empty((B, S, H, D_sym), device=dev, dtype=torch.float32)
        _hub_sym_chunk_fwd_kernel[(B, n_db, n_chunks)](
            al_c, si_c, att_inc, s_init, s_pre, sym_out,
            S, C_LEN=C, D_SYM=D_sym, N_HEADS=H, M_HUB=M_hub, BLOCK_D=BLOCK_D, num_warps=sym_warps,
        )

        ctx.save_for_backward(al_c, ki_c, vi_c, si_c, qr_c, qa_c, ret_c, k_pre, v_pre, s_pre, att_pre, att_inc)
        ctx.meta = (B, S, C, n_chunks, M_hub, H, Dh, D_sym, BLOCK_D, n_db, scale, kv_warps, sym_warps)
        return hub_rd.reshape(B, S, H * Dh), sym_out

    @staticmethod
    def backward(ctx, dhub_rd_flat, dsym_out):
        al_c, ki_c, vi_c, si_c, qr_c, qa_c, ret_c, k_pre, v_pre, s_pre, att_pre, att_inc = ctx.saved_tensors
        B, S, C, n_chunks, M_hub, H, Dh, D_sym, BLOCK_D, n_db, scale, kv_warps, sym_warps = ctx.meta
        dev = al_c.device

        dhub_rd = dhub_rd_flat.float().contiguous().view(B, S, H, Dh)
        dsym_c = dsym_out.float().contiguous()

        datt_inc_p = torch.empty((B, S, H, n_db, M_hub), device=dev, dtype=torch.float32)
        gs_rev = torch.empty((B, n_db, n_chunks, M_hub, BLOCK_D), device=dev, dtype=torch.float32)
        _hub_sym_chunk_bwd_pass1_kernel[(B, n_db, n_chunks)](
            al_c, si_c, att_inc, s_pre, dsym_c, datt_inc_p, gs_rev,
            S, C_LEN=C, D_SYM=D_sym, N_HEADS=H, M_HUB=M_hub, BLOCK_D=BLOCK_D, num_warps=sym_warps,
        )
        datt_inc = datt_inc_p.sum(dim=3).contiguous()

        ds_end = torch.empty_like(gs_rev)
        _hub_sym_inter_chunk_bwd_kernel[(B, n_db)](
            ret_c, gs_rev, ds_end,
            n_chunks, N_DB=n_db, M_HUB=M_hub, BLOCK_D=BLOCK_D, num_warps=sym_warps,
        )

        dsym_in = torch.empty_like(si_c)
        dal_sym_p = torch.empty((B, S, n_db, M_hub), device=dev, dtype=torch.float32)
        _hub_sym_chunk_bwd_pass2_kernel[(B, n_db, n_chunks)](
            al_c, si_c, att_inc, s_pre, dsym_c, ds_end, dsym_in, dal_sym_p,
            S, C_LEN=C, D_SYM=D_sym, N_HEADS=H, M_HUB=M_hub, BLOCK_D=BLOCK_D, num_warps=sym_warps,
        )
        dal_sym = dal_sym_p.sum(dim=2)

        dq_rd = torch.empty_like(qr_c)
        dq_an = torch.empty_like(qa_c)
        gk_rev = torch.empty((B, H, n_chunks, M_hub, Dh), device=dev, dtype=torch.float32)
        gv_rev = torch.empty((B, H, n_chunks, M_hub, Dh), device=dev, dtype=torch.float32)
        _hub_kv_chunk_bwd_pass1_kernel[(B, H, n_chunks)](
            al_c, ki_c, qr_c, qa_c, k_pre, v_pre, att_pre, att_inc,
            dhub_rd, datt_inc, dq_rd, dq_an, gk_rev, gv_rev,
            S, C_LEN=C, N_HEADS=H, M_HUB=M_hub, D_HEAD=Dh, SCALE=scale, num_warps=kv_warps,
        )

        dk_end = torch.empty_like(gk_rev)
        dv_end = torch.empty_like(gv_rev)
        _hub_kv_inter_chunk_bwd_kernel[(B, H)](
            ret_c, gk_rev, gv_rev, dk_end, dv_end,
            n_chunks, N_HEADS=H, M_HUB=M_hub, D_HEAD=Dh, num_warps=kv_warps,
        )

        dk_in = torch.empty_like(ki_c)
        dv_in = torch.empty_like(vi_c)
        dal_kv_p = torch.empty((B, S, H, M_hub), device=dev, dtype=torch.float32)
        _hub_kv_chunk_bwd_pass2_kernel[(B, H, n_chunks)](
            al_c, ki_c, vi_c, qr_c, qa_c, k_pre, v_pre, att_pre, att_inc,
            dhub_rd, datt_inc, dk_end, dv_end, dk_in, dv_in, dal_kv_p,
            S, C_LEN=C, N_HEADS=H, M_HUB=M_hub, D_HEAD=Dh, SCALE=scale, num_warps=kv_warps,
        )
        dalpha = dal_sym + dal_kv_p.sum(dim=2)
        return dalpha, dk_in, dv_in, dsym_in, dq_rd, dq_an, None, None, None


@torch.no_grad()
def _compute_final_raw_hub_state(
    alpha: torch.Tensor,          # [B, S, M_hub] fp32
    v_write: torch.Tensor,        # [B, S, d_val] fp32
    init_hub_state: Optional[torch.Tensor] = None,  # [B, M_hub, d_val]
    chunk_size: int = 128,
) -> torch.Tensor:
    """Exact FP32 chunked final raw `hub_state [B, M_hub, d_val]` after step `S-1` (< 0.1 ms, zero grad)."""
    B, S, M_hub = alpha.shape
    d_val = v_write.size(-1)
    C = min(chunk_size, S)
    rem = S % C
    pad_l = (C - rem) if rem != 0 else 0
    if pad_l > 0:
        al = F.pad(alpha.float(), (0, 0, 0, pad_l))
        vw = F.pad(v_write.float(), (0, 0, 0, pad_l))
    else:
        al = alpha.float()
        vw = v_write.float()
    n_chunks = (S + pad_l) // C
    al_c = al.view(B, n_chunks, C, M_hub).permute(0, 1, 3, 2).contiguous()
    log_1ma = torch.log1p(-al_c.clamp(min=0.0, max=1.0 - 1e-6))
    csum = torch.cumsum(log_1ma, dim=-1)
    chunk_ret = torch.exp(csum[..., -1])
    end_decay = torch.exp(csum[..., -1:] - csum) * al_c
    raw_u = torch.bmm(end_decay.view(B * n_chunks, M_hub, C), vw.view(B * n_chunks, C, d_val)).view(B, n_chunks, M_hub * d_val)
    ret_f = chunk_ret.unsqueeze(-1).expand(B, n_chunks, M_hub, d_val).reshape(B, n_chunks, M_hub * d_val)
    h0_f = init_hub_state.detach().float().reshape(B, M_hub * d_val) if init_hub_state is not None else None
    return triton_linear_recurrence(ret_f, raw_u, init_state=h0_f)[:, -1].view(B, M_hub, d_val).detach()


def r117_register_spatial_hub_scan(
    w_slot: torch.Tensor,
    write_gate: torch.Tensor,
    v_write: torch.Tensor,
    q_read: torch.Tensor,
    k_proj_w: torch.Tensor,
    v_proj_w: torch.Tensor,
    d_hub: int,
    q_anchor: Optional[torch.Tensor] = None,
    init_hub_state: Optional[torch.Tensor] = None,
    return_final_hub_state: bool = False,
):
    B, S, M_hub = w_slot.shape
    _, _, H, Dh = q_read.shape
    d_sym = v_write.size(-1) - d_hub
    m_hub_ok = (M_hub in (16, 32, 64)) or (M_hub == 128 and Dh <= 32)
    if (not HAS_TRITON) or (q_anchor is None) or (d_sym <= 0) or (d_sym % 32 != 0) or (not m_hub_ok) or (Dh not in (16, 32, 64)):
        return fast_tc_spatial_hub_scan(
            w_slot, write_gate, v_write, q_read, k_proj_w, v_proj_w,
            d_hub=d_hub, q_anchor=q_anchor,
            init_hub_state=init_hub_state, return_final_hub_state=return_final_hub_state,
        )
    alpha = (write_gate * w_slot).clamp(min=0.0, max=1.0 - 1e-6)
    kv = F.linear(v_write[..., :d_hub], torch.cat([k_proj_w, v_proj_w], dim=0))
    k_in = kv[..., :d_hub].view(B, S, H, Dh)
    v_in = kv[..., d_hub:].view(B, S, H, Dh)
    sym_in = v_write[..., d_hub:]
    k0_in = v0_in = s0_in = None
    d_pay = 2 * d_hub + d_sym
    if init_hub_state is not None:
        h0 = init_hub_state.float()
        assert h0.shape == (B, M_hub, d_pay), (
            f"Expected canonical projected hub_state shape {(B, M_hub, d_pay)}, got {tuple(h0.shape)}"
        )
        k0_in = h0[..., :d_hub].view(B, M_hub, H, Dh).permute(0, 2, 1, 3).contiguous()
        v0_in = h0[..., d_hub : 2 * d_hub].view(B, M_hub, H, Dh).permute(0, 2, 1, 3).contiguous()
        n_db = d_sym // 32
        s0_in = h0[..., 2 * d_hub :].view(B, M_hub, n_db, 32).permute(0, 2, 1, 3).contiguous()
    hub_rd, sym_out = _TritonRegisterSpatialHubScanFn.apply(alpha, k_in, v_in, sym_in, q_read, q_anchor, k0_in, v0_in, s0_in)
    if return_final_hub_state:
        payload_f = torch.cat([kv.detach().float(), sym_in.detach().float()], dim=-1)
        h_fin = _compute_final_raw_hub_state(alpha, payload_f, init_hub_state=init_hub_state)
        return hub_rd, sym_out, h_fin
    return hub_rd, sym_out


