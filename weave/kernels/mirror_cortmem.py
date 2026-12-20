r"""Pillars 1 & 2: Mirror Territory Scatter & Super-Fused Cortical Cross-Token Memory (`weave/kernels/mirror_cortmem.py`)."""

from __future__ import annotations

from typing import Optional

import torch

from weave.kernels.common import (
    HAS_TRITON,
    _has_datacenter_smem,
    _is_pre_ampere,
    tl,
    triton,
)
from weave.kernels.r148_ragged import get_r148_mode


# ==============================================================================
# PILLAR 1: Direct `[P, M, d]` Sensorimotor Mirror Territory Scatter
# ==============================================================================
if HAS_TRITON:
    @triton.jit
    def _mirror_scatter_pmd_fwd_kernel(
        h_ptr, ter_ptr, drive_ptr,
        M_rows, d_col: tl.constexpr, K_SLOTS: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mm = offs_m < M_rows
        for ks in tl.static_range(0, K_SLOTS):
            cid = tl.load(ter_ptr + offs_m * K_SLOTS + ks, mask=mm, other=0).to(tl.int64)
            dv = tl.load(drive_ptr + offs_m * K_SLOTS + ks, mask=mm, other=0.0).to(tl.float32)
            p = cid // d_col
            r = cid - p * d_col
            addr = (p * M_rows + offs_m) * d_col + r
            prev = tl.load(h_ptr + addr, mask=mm, other=0.0).to(tl.float32)
            tl.store(h_ptr + addr, (prev + dv).to(h_ptr.dtype.element_ty), mask=mm)

    @triton.jit
    def _mirror_scatter_pmd_bwd_kernel(
        dh_ptr, ter_ptr, ddrive_ptr,
        M_rows, d_col: tl.constexpr, K_SLOTS: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mm = offs_m < M_rows
        for ks in tl.static_range(0, K_SLOTS):
            cid = tl.load(ter_ptr + offs_m * K_SLOTS + ks, mask=mm, other=0).to(tl.int64)
            p = cid // d_col
            r = cid - p * d_col
            addr = (p * M_rows + offs_m) * d_col + r
            g = tl.load(dh_ptr + addr, mask=mm, other=0.0)
            tl.store(ddrive_ptr + offs_m * K_SLOTS + ks, g.to(ddrive_ptr.dtype.element_ty), mask=mm)


class _TritonMirrorScatterPMDFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_sub: torch.Tensor, ter_tok: torch.Tensor, mir_drive: torch.Tensor) -> torch.Tensor:
        P, M, d = h_sub.shape
        K = ter_tok.size(1)
        out = h_sub.contiguous()
        ter_c = ter_tok.contiguous()
        drv_c = mir_drive.contiguous()
        _mirror_scatter_pmd_fwd_kernel[(triton.cdiv(M, 128),)](
            out, ter_c, drv_c, M, d_col=d, K_SLOTS=K, BLOCK_M=128, num_warps=4
        )
        ctx.save_for_backward(ter_c)
        ctx.meta = (M, d, K, mir_drive.dtype)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (ter_c,) = ctx.saved_tensors
        M, d, K, drv_dt = ctx.meta
        go_c = grad_out.contiguous()
        ddrive = torch.empty((M, K), device=go_c.device, dtype=drv_dt)
        _mirror_scatter_pmd_bwd_kernel[(triton.cdiv(M, 128),)](
            go_c, ter_c, ddrive, M, d_col=d, K_SLOTS=K, BLOCK_M=128, num_warps=4
        )
        return go_c, None, ddrive


# ==============================================================================
# PILLAR 2: Fused Register-Resident Cortical Cross-Token Memory Scan + Zero-Add BMM
# ==============================================================================
if HAS_TRITON:
    @triton.jit
    def _fused_cort_mem_scan_fwd_kernel(
        w_ptr, g_ptr, lam_ptr, keep_ptr, m_init_ptr, m_prev_ptr, m_fin_ptr,
        P_cols, B_sz, L_seq, D_M: tl.constexpr, F_MAX: tl.constexpr = 0.995,
        HAS_KEEP: tl.constexpr = False, HAS_INIT: tl.constexpr = False, STORE_FIN: tl.constexpr = False,
        UNCHOKE: tl.constexpr = False,
    ):
        p = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, D_M).to(tl.int64)
        lam = tl.load(lam_ptr + p * D_M + offs_d).to(tl.float32)
        one_m_lam = 1.0 - lam
        if HAS_INIT:
            z = tl.load(m_init_ptr + (b * P_cols + p) * D_M + offs_d).to(tl.float32)
        else:
            z = tl.zeros([D_M], dtype=tl.float32)
        M_rows = B_sz * L_seq
        pb_base = (p * M_rows + b * L_seq) * D_M
        g_base = b * L_seq * P_cols + p
        k_base = b * L_seq

        for t in range(L_seq):
            if HAS_KEEP:
                keep_t = tl.load(keep_ptr + k_base + t).to(tl.float32)
                z = z * keep_t
            off_w = pb_base + t * D_M + offs_d
            tl.store(m_prev_ptr + off_w, z.to(m_prev_ptr.dtype.element_ty))
            w_t = tl.load(w_ptr + off_w).to(tl.float32)
            g_t = tl.load(g_ptr + g_base + t * P_cols).to(tl.float32)
            if UNCHOKE:
                f_raw = 1.0 - one_m_lam * g_t
            else:
                f_raw = lam * (1.0 - 0.35 * g_t) + 0.001
            f_t = tl.minimum(tl.maximum(f_raw, 0.05), F_MAX)
            tw = 2.0 * w_t
            e2w = tl.exp(tl.minimum(tl.maximum(tw, -30.0), 30.0))
            th_w = (e2w - 1.0) / (e2w + 1.0)
            z = f_t * z + (one_m_lam * g_t) * th_w
        if STORE_FIN:
            tl.store(m_fin_ptr + (b * P_cols + p) * D_M + offs_d, z)

    @triton.jit
    def _fused_cort_mem_scan_bwd_kernel(
        w_ptr, g_ptr, lam_ptr, keep_ptr, m_prev_ptr, dm_prev_ptr,
        dw_ptr, dg_ptr, dlam_part_ptr,
        P_cols, B_sz, L_seq, D_M: tl.constexpr, F_MAX: tl.constexpr = 0.995, HAS_KEEP: tl.constexpr = False,
        UNCHOKE: tl.constexpr = False,
    ):
        p = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, D_M).to(tl.int64)
        lam = tl.load(lam_ptr + p * D_M + offs_d).to(tl.float32)
        one_m_lam = 1.0 - lam
        dz_next = tl.zeros([D_M], dtype=tl.float32)
        dlam_acc = tl.zeros([D_M], dtype=tl.float32)
        M_rows = B_sz * L_seq
        pb_base = (p * M_rows + b * L_seq) * D_M
        g_base = b * L_seq * P_cols + p
        k_base = b * L_seq

        for rev in range(L_seq):
            t = L_seq - 1 - rev
            off_w = pb_base + t * D_M + offs_d
            z_prev = tl.load(m_prev_ptr + off_w).to(tl.float32)
            w_t = tl.load(w_ptr + off_w).to(tl.float32)
            g_t = tl.load(g_ptr + g_base + t * P_cols).to(tl.float32)
            if UNCHOKE:
                f_raw = 1.0 - one_m_lam * g_t
            else:
                f_raw = lam * (1.0 - 0.35 * g_t) + 0.001
            in_bounds = (f_raw >= 0.05) & (f_raw <= F_MAX)
            f_t = tl.minimum(tl.maximum(f_raw, 0.05), F_MAX)
            tw = 2.0 * w_t
            e2w = tl.exp(tl.minimum(tl.maximum(tw, -30.0), 30.0))
            th_w = (e2w - 1.0) / (e2w + 1.0)
            dz_t = dz_next
            df_t = tl.where(in_bounds, dz_t * z_prev, 0.0)
            du_t = dz_t
            dw_t = du_t * (one_m_lam * g_t) * (1.0 - th_w * th_w)
            tl.store(dw_ptr + off_w, dw_t.to(dw_ptr.dtype.element_ty))
            if UNCHOKE:
                dg_t = tl.sum(df_t * (-one_m_lam) + du_t * (one_m_lam * th_w), axis=0)
                dlam_acc += df_t * g_t + du_t * (-g_t * th_w)
            else:
                dg_t = tl.sum(df_t * (-0.35 * lam) + du_t * (one_m_lam * th_w), axis=0)
                dlam_acc += df_t * (1.0 - 0.35 * g_t) + du_t * (-g_t * th_w)
            tl.store(dg_ptr + g_base + t * P_cols, dg_t)
            dm_t = tl.load(dm_prev_ptr + off_w).to(tl.float32)
            dz_pre = dm_t + f_t * dz_t
            if HAS_KEEP:
                keep_t = tl.load(keep_ptr + k_base + t).to(tl.float32)
                dz_next = keep_t * dz_pre
            else:
                dz_next = dz_pre

        tl.store(dlam_part_ptr + (p * B_sz + b) * D_M + offs_d, dlam_acc)

    @triton.jit
    def _cort_mem_chunk_summary_fwd_kernel(
        w_ptr, g_ptr, lam_ptr, keep_ptr, a_chunk_ptr, u_chunk_ptr,
        P_cols, B_sz, L_seq, N_CHUNKS,
        CHUNK_C: tl.constexpr, D_M: tl.constexpr, F_MAX: tl.constexpr = 0.995,
        HAS_KEEP: tl.constexpr = False, UNCHOKE: tl.constexpr = False,
    ):
        p = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        c = tl.program_id(2).to(tl.int64)
        offs_d = tl.arange(0, D_M).to(tl.int64)
        lam = tl.load(lam_ptr + p * D_M + offs_d).to(tl.float32)
        one_m_lam = 1.0 - lam
        M_rows = B_sz * L_seq
        t0 = c * CHUNK_C
        pb_base = (p * M_rows + b * L_seq + t0) * D_M
        g_base = (b * L_seq + t0) * P_cols + p
        k_base = b * L_seq + t0

        a_acc = tl.full([D_M], 1.0, dtype=tl.float32)
        u_acc = tl.zeros([D_M], dtype=tl.float32)
        for s in range(CHUNK_C):
            keep_s = tl.load(keep_ptr + k_base + s).to(tl.float32) if HAS_KEEP else 1.0
            w_s = tl.load(w_ptr + pb_base + s * D_M + offs_d).to(tl.float32)
            g_s = tl.load(g_ptr + g_base + s * P_cols).to(tl.float32)
            if UNCHOKE:
                f_raw = 1.0 - one_m_lam * g_s
            else:
                f_raw = lam * (1.0 - 0.35 * g_s) + 0.001
            f_s = tl.minimum(tl.maximum(f_raw, 0.05), F_MAX)
            tw = 2.0 * w_s
            e2w = tl.exp(tl.minimum(tl.maximum(tw, -30.0), 30.0))
            th_w = (e2w - 1.0) / (e2w + 1.0)
            a_step = f_s * keep_s
            u_step = (one_m_lam * g_s) * th_w
            a_acc = a_step * a_acc
            u_acc = a_step * u_acc + u_step

        c_off = ((p * B_sz + b) * N_CHUNKS + c) * D_M + offs_d
        tl.store(a_chunk_ptr + c_off, a_acc)
        tl.store(u_chunk_ptr + c_off, u_acc)

    @triton.jit
    def _cort_mem_inter_chunk_fwd_kernel(
        a_chunk_ptr, u_chunk_ptr, m_init_ptr, z_start_ptr, m_fin_ptr,
        P_cols, B_sz, N_CHUNKS, D_M: tl.constexpr,
        HAS_INIT: tl.constexpr = False, STORE_FIN: tl.constexpr = False,
    ):
        p = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, D_M).to(tl.int64)
        if HAS_INIT:
            z = tl.load(m_init_ptr + (b * P_cols + p) * D_M + offs_d).to(tl.float32)
        else:
            z = tl.zeros([D_M], dtype=tl.float32)
        base_pb = (p * B_sz + b) * N_CHUNKS * D_M
        for c in range(N_CHUNKS):
            c_off = base_pb + c * D_M + offs_d
            tl.store(z_start_ptr + c_off, z)
            a_c = tl.load(a_chunk_ptr + c_off).to(tl.float32)
            u_c = tl.load(u_chunk_ptr + c_off).to(tl.float32)
            z = a_c * z + u_c
        if STORE_FIN:
            tl.store(m_fin_ptr + (b * P_cols + p) * D_M + offs_d, z)

    @triton.jit
    def _cort_mem_chunk_write_fwd_kernel(
        w_ptr, g_ptr, lam_ptr, keep_ptr, z_start_ptr, m_prev_ptr,
        P_cols, B_sz, L_seq, N_CHUNKS,
        CHUNK_C: tl.constexpr, D_M: tl.constexpr, F_MAX: tl.constexpr = 0.995,
        HAS_KEEP: tl.constexpr = False, UNCHOKE: tl.constexpr = False,
    ):
        p = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        c = tl.program_id(2).to(tl.int64)
        offs_d = tl.arange(0, D_M).to(tl.int64)
        lam = tl.load(lam_ptr + p * D_M + offs_d).to(tl.float32)
        one_m_lam = 1.0 - lam
        M_rows = B_sz * L_seq
        t0 = c * CHUNK_C
        pb_base = (p * M_rows + b * L_seq + t0) * D_M
        g_base = (b * L_seq + t0) * P_cols + p
        k_base = b * L_seq + t0
        c_off = ((p * B_sz + b) * N_CHUNKS + c) * D_M + offs_d
        z = tl.load(z_start_ptr + c_off).to(tl.float32)

        for s in range(CHUNK_C):
            if HAS_KEEP:
                z = z * tl.load(keep_ptr + k_base + s).to(tl.float32)
            off_w = pb_base + s * D_M + offs_d
            tl.store(m_prev_ptr + off_w, z.to(m_prev_ptr.dtype.element_ty))
            w_s = tl.load(w_ptr + off_w).to(tl.float32)
            g_s = tl.load(g_ptr + g_base + s * P_cols).to(tl.float32)
            if UNCHOKE:
                f_raw = 1.0 - one_m_lam * g_s
            else:
                f_raw = lam * (1.0 - 0.35 * g_s) + 0.001
            f_s = tl.minimum(tl.maximum(f_raw, 0.05), F_MAX)
            tw = 2.0 * w_s
            e2w = tl.exp(tl.minimum(tl.maximum(tw, -30.0), 30.0))
            th_w = (e2w - 1.0) / (e2w + 1.0)
            z = f_s * z + (one_m_lam * g_s) * th_w

    @triton.jit
    def _cort_mem_chunk_summary_bwd_kernel(
        g_ptr, lam_ptr, keep_ptr, dm_prev_ptr, a_chunk_ptr, b_chunk_ptr,
        P_cols, B_sz, L_seq, N_CHUNKS,
        CHUNK_C: tl.constexpr, D_M: tl.constexpr, F_MAX: tl.constexpr = 0.995,
        HAS_KEEP: tl.constexpr = False, UNCHOKE: tl.constexpr = False,
    ):
        p = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        c = tl.program_id(2).to(tl.int64)
        offs_d = tl.arange(0, D_M).to(tl.int64)
        lam = tl.load(lam_ptr + p * D_M + offs_d).to(tl.float32)
        one_m_lam = 1.0 - lam
        M_rows = B_sz * L_seq
        t0 = c * CHUNK_C
        pb_base = (p * M_rows + b * L_seq + t0) * D_M
        g_base = (b * L_seq + t0) * P_cols + p
        k_base = b * L_seq + t0

        a_acc = tl.full([D_M], 1.0, dtype=tl.float32)
        b_acc = tl.zeros([D_M], dtype=tl.float32)
        for rev in range(CHUNK_C):
            s = CHUNK_C - 1 - rev
            g_s = tl.load(g_ptr + g_base + s * P_cols).to(tl.float32)
            if UNCHOKE:
                f_raw = 1.0 - one_m_lam * g_s
            else:
                f_raw = lam * (1.0 - 0.35 * g_s) + 0.001
            f_s = tl.minimum(tl.maximum(f_raw, 0.05), F_MAX)
            dm_s = tl.load(dm_prev_ptr + pb_base + s * D_M + offs_d).to(tl.float32)
            keep_s = tl.load(keep_ptr + k_base + s).to(tl.float32) if HAS_KEEP else 1.0
            a_step = keep_s * f_s
            b_step = keep_s * dm_s
            a_acc = a_step * a_acc
            b_acc = a_step * b_acc + b_step

        c_off = ((p * B_sz + b) * N_CHUNKS + c) * D_M + offs_d
        tl.store(a_chunk_ptr + c_off, a_acc)
        tl.store(b_chunk_ptr + c_off, b_acc)

    @triton.jit
    def _cort_mem_inter_chunk_bwd_kernel(
        a_chunk_ptr, b_chunk_ptr, dz_end_ptr,
        B_sz, N_CHUNKS, D_M: tl.constexpr,
    ):
        p = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, D_M).to(tl.int64)
        dz = tl.zeros([D_M], dtype=tl.float32)
        base_pb = (p * B_sz + b) * N_CHUNKS * D_M
        for rev_c in range(N_CHUNKS):
            c = N_CHUNKS - 1 - rev_c
            c_off = base_pb + c * D_M + offs_d
            tl.store(dz_end_ptr + c_off, dz)
            a_c = tl.load(a_chunk_ptr + c_off).to(tl.float32)
            b_c = tl.load(b_chunk_ptr + c_off).to(tl.float32)
            dz = a_c * dz + b_c

    @triton.jit
    def _cort_mem_chunk_grad_bwd_kernel(
        w_ptr, g_ptr, lam_ptr, keep_ptr, m_prev_ptr, dm_prev_ptr, dz_end_ptr,
        dw_ptr, dg_ptr, dlam_part_ptr,
        P_cols, B_sz, L_seq, N_CHUNKS,
        CHUNK_C: tl.constexpr, D_M: tl.constexpr, F_MAX: tl.constexpr = 0.995,
        HAS_KEEP: tl.constexpr = False, UNCHOKE: tl.constexpr = False,
    ):
        p = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        c = tl.program_id(2).to(tl.int64)
        offs_d = tl.arange(0, D_M).to(tl.int64)
        lam = tl.load(lam_ptr + p * D_M + offs_d).to(tl.float32)
        one_m_lam = 1.0 - lam
        M_rows = B_sz * L_seq
        t0 = c * CHUNK_C
        pb_base = (p * M_rows + b * L_seq + t0) * D_M
        g_base = (b * L_seq + t0) * P_cols + p
        k_base = b * L_seq + t0
        c_off = ((p * B_sz + b) * N_CHUNKS + c) * D_M + offs_d
        dz_next = tl.load(dz_end_ptr + c_off).to(tl.float32)
        dlam_acc = tl.zeros([D_M], dtype=tl.float32)

        for rev in range(CHUNK_C):
            s = CHUNK_C - 1 - rev
            off_w = pb_base + s * D_M + offs_d
            z_prev = tl.load(m_prev_ptr + off_w).to(tl.float32)
            w_s = tl.load(w_ptr + off_w).to(tl.float32)
            g_s = tl.load(g_ptr + g_base + s * P_cols).to(tl.float32)
            if UNCHOKE:
                f_raw = 1.0 - one_m_lam * g_s
            else:
                f_raw = lam * (1.0 - 0.35 * g_s) + 0.001
            in_bounds = (f_raw >= 0.05) & (f_raw <= F_MAX)
            f_s = tl.minimum(tl.maximum(f_raw, 0.05), F_MAX)
            tw = 2.0 * w_s
            e2w = tl.exp(tl.minimum(tl.maximum(tw, -30.0), 30.0))
            th_w = (e2w - 1.0) / (e2w + 1.0)
            dz_t = dz_next
            df_t = tl.where(in_bounds, dz_t * z_prev, 0.0)
            dw_s = dz_t * (one_m_lam * g_s) * (1.0 - th_w * th_w)
            tl.store(dw_ptr + off_w, dw_s.to(dw_ptr.dtype.element_ty))
            if UNCHOKE:
                dg_s = tl.sum(df_t * (-one_m_lam) + dz_t * (one_m_lam * th_w), axis=0)
                dlam_acc += df_t * g_s + dz_t * (-g_s * th_w)
            else:
                dg_s = tl.sum(df_t * (-0.35 * lam) + dz_t * (one_m_lam * th_w), axis=0)
                dlam_acc += df_t * (1.0 - 0.35 * g_s) + dz_t * (-g_s * th_w)
            tl.store(dg_ptr + g_base + s * P_cols, dg_s)
            dm_s = tl.load(dm_prev_ptr + off_w).to(tl.float32)
            dz_pre = dm_s + f_s * dz_t
            if HAS_KEEP:
                dz_next = tl.load(keep_ptr + k_base + s).to(tl.float32) * dz_pre
            else:
                dz_next = dz_pre

        tl.store(dlam_part_ptr + c_off, dlam_acc)

    @triton.jit
    def _fused_baddbmm_k16_and_dist_fwd_kernel(
        h_ptr, m_ptr, wrd_ptr, ca_ptr, out_ptr, dist3d_ptr,
        M_rows, D_COL: tl.constexpr, BLOCK_M: tl.constexpr,
        EMIT_DIST: tl.constexpr, USE_IEEE: tl.constexpr = False,
        D_M: tl.constexpr = 16, D_CA: tl.constexpr = 16,
    ):
        """Fuses `out = h + m_prev @ w_rd` (eliminating aten::baddbmm's 671 MB copy!)
        AND Tick-0 `dist_3d = out @ col_align` (eliminating Tick-0 671 MB HBM read!) in ONE pass!"""
        p = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        offs_km = tl.arange(0, D_M).to(tl.int64)
        mm = offs_m < M_rows

        h_off = (p * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :]
        h_t = tl.load(h_ptr + h_off, mask=mm[:, None], other=0.0).to(tl.float32)
        m_t = tl.load(m_ptr + (p * M_rows + offs_m[:, None]) * D_M + offs_km[None, :], mask=mm[:, None], other=0.0)
        w_t = tl.load(wrd_ptr + (p * D_M + offs_km[:, None]) * D_COL + offs_d[None, :])
        delta = tl.dot(m_t, w_t, input_precision="ieee") if USE_IEEE else tl.dot(m_t, w_t)
        out_f = h_t + delta
        out_dt = out_f.to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + h_off, out_dt, mask=mm[:, None])

        if EMIT_DIST:
            offs_kca = tl.arange(0, D_CA).to(tl.int64)
            ca_t = tl.load(ca_ptr + (p * D_COL + offs_d[:, None]) * D_CA + offs_kca[None, :])
            d3 = tl.dot(out_dt, ca_t, input_precision="ieee") if USE_IEEE else tl.dot(out_dt, ca_t)
            tl.store(dist3d_ptr + (p * M_rows + offs_m[:, None]) * D_CA + offs_kca[None, :], d3.to(dist3d_ptr.dtype.element_ty), mask=mm[:, None])

    @triton.jit
    def _fused_add_dist_bwd_kernel(
        go_ptr, out_ptr, dd_ptr, ca_ptr, dcol_part_ptr,
        M_rows, N_SPLITS: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_M: tl.constexpr, USE_IEEE: tl.constexpr = False,
    ):
        """Fuses `go += dd @ col_align.T` (in-place!) AND `dcol_part = sum(out.T @ dd)` in ONE pass!"""
        p = tl.program_id(0).to(tl.int64)
        pid_sp = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        offs_k = tl.arange(0, 16).to(tl.int64)

        ca = tl.load(ca_ptr + (p * D_COL + offs_d[:, None]) * 16 + offs_k[None, :])
        ca_T = tl.trans(ca)
        dcol_acc = tl.zeros([D_COL, 16], dtype=tl.float32)

        n_m_tiles = (M_rows + BLOCK_M - 1) // BLOCK_M
        tiles_per_sp = (n_m_tiles + N_SPLITS - 1) // N_SPLITS
        t_start = pid_sp * tiles_per_sp
        t_end = tl.minimum(n_m_tiles, t_start + tiles_per_sp)

        for t_idx in range(t_start, t_end):
            offs_m = t_idx * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            mm = offs_m < M_rows
            h_off = (p * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :]
            dd = tl.load(dd_ptr + (p * M_rows + offs_m[:, None]) * 16 + offs_k[None, :], mask=mm[:, None], other=0.0)
            go = tl.load(go_ptr + h_off, mask=mm[:, None], other=0.0).to(tl.float32)
            x_dt = tl.load(out_ptr + h_off, mask=mm[:, None], other=0.0)

            dgo = tl.dot(dd, ca_T, input_precision="ieee") if USE_IEEE else tl.dot(dd, ca_T)
            tl.store(go_ptr + h_off, (go + dgo).to(go_ptr.dtype.element_ty), mask=mm[:, None])
            dcol_acc += tl.dot(tl.trans(x_dt), dd, input_precision="ieee") if USE_IEEE else tl.dot(tl.trans(x_dt), dd)

        dcol_off = ((p * N_SPLITS + pid_sp) * D_COL + offs_d[:, None]) * 16 + offs_k[None, :]
        tl.store(dcol_part_ptr + dcol_off, dcol_acc)

    @triton.jit
    def _fused_baddbmm_k16_bwd_kernel(
        go_ptr, a_ptr, b_ptr, out_ptr,
        M_rows, D_COL: tl.constexpr, BLOCK_M: tl.constexpr, USE_IEEE: tl.constexpr = False,
    ):
        """Computes `out = go + a @ b` (`K=16`) in ONE pass with ZERO 671 MB `aten::copy_`!"""
        p = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        offs_k = tl.arange(0, 16).to(tl.int64)
        mm = offs_m < M_rows

        h_off = (p * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :]
        go = tl.load(go_ptr + h_off, mask=mm[:, None], other=0.0).to(tl.float32)
        a_t = tl.load(a_ptr + (p * M_rows + offs_m[:, None]) * 16 + offs_k[None, :], mask=mm[:, None], other=0.0)
        b_t = tl.load(b_ptr + (p * D_COL + offs_d[None, :]) * 16 + offs_k[:, None])  # W_wr [P, D_COL, 16] transposed -> [16, D_COL]
        delta = tl.dot(a_t, b_t, input_precision="ieee") if USE_IEEE else tl.dot(a_t, b_t)
        tl.store(out_ptr + h_off, (go + delta).to(out_ptr.dtype.element_ty), mask=mm[:, None])

    @triton.jit
    def _fused_cortmem_dist_rd_bwd_kernel(
        go_ptr, out_ptr, ddist_ptr, ca_ptr, m_prev_ptr, wrd_ptr,
        dm_prev_ptr, dcol_part_ptr, dwrd_part_ptr,
        M_rows, D_dist: tl.constexpr, P_d: tl.constexpr,
        N_SPLITS: tl.constexpr, D_COL: tl.constexpr, BLOCK_M: tl.constexpr,
        HAS_DIST: tl.constexpr, USE_IEEE: tl.constexpr = False,
        D_M: tl.constexpr = 16, D_CA: tl.constexpr = 16,
    ):
        """V9 Super-Fused CortMem Backward Pass 1:
        Fuses `go += ddist[m, p//P_d] @ ca.T` (ZERO 10x `dd` copy!) + `dcol_part = sum(out.T @ dd)`
        + `dw_rd_part = sum(m_prev.T @ go)` + `dm_prev = go @ w_rd.T` into ONE single HBM sweep!"""
        p = tl.program_id(0).to(tl.int64)
        pid_sp = tl.program_id(1).to(tl.int64)
        BLOCK_D: tl.constexpr = 128 if D_COL >= 256 else D_COL
        offs_km = tl.arange(0, D_M).to(tl.int64)
        offs_kca = tl.arange(0, D_CA).to(tl.int64)
        dist_id = p // P_d
        inv_pd = 1.0 / P_d

        n_m_tiles = (M_rows + BLOCK_M - 1) // BLOCK_M
        tiles_per_sp = (n_m_tiles + N_SPLITS - 1) // N_SPLITS
        t_start = pid_sp * tiles_per_sp
        t_end = tl.minimum(n_m_tiles, t_start + tiles_per_sp)
        dt_ty = go_ptr.dtype.element_ty

        for d0 in tl.static_range(0, D_COL, BLOCK_D):
            offs_d = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
            if HAS_DIST:
                ca = tl.load(ca_ptr + (p * D_COL + offs_d[:, None]) * D_CA + offs_kca[None, :])
                ca_T = tl.trans(ca)
                dcol_acc = tl.zeros([BLOCK_D, D_CA], dtype=tl.float32)

            wrd = tl.load(wrd_ptr + (p * D_M + offs_km[:, None]) * D_COL + offs_d[None, :])
            wrd_T = tl.trans(wrd)
            dwrd_acc = tl.zeros([D_M, BLOCK_D], dtype=tl.float32)

            for t_idx in range(t_start, t_end):
                offs_m = t_idx * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
                mm = offs_m < M_rows
                h_off = (p * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :]
                k_off = (p * M_rows + offs_m[:, None]) * D_M + offs_km[None, :]

                go = tl.load(go_ptr + h_off, mask=mm[:, None], other=0.0).to(tl.float32)
                if HAS_DIST:
                    dd_raw = tl.load(ddist_ptr + (offs_m[:, None] * D_dist + dist_id) * D_CA + offs_kca[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
                    dd = (dd_raw * inv_pd).to(dt_ty)
                    x_dt = tl.load(out_ptr + h_off, mask=mm[:, None], other=0.0)
                    go += tl.dot(dd, ca_T, input_precision="ieee") if USE_IEEE else tl.dot(dd, ca_T)
                    dcol_acc += tl.dot(tl.trans(x_dt), dd, input_precision="ieee") if USE_IEEE else tl.dot(tl.trans(x_dt), dd)
                    go_dt = go.to(dt_ty)
                    tl.store(go_ptr + h_off, go_dt, mask=mm[:, None])
                else:
                    go_dt = go.to(dt_ty)

                mp_t = tl.load(m_prev_ptr + k_off, mask=mm[:, None], other=0.0)
                dwrd_acc += tl.dot(tl.trans(mp_t), go_dt, input_precision="ieee") if USE_IEEE else tl.dot(tl.trans(mp_t), go_dt)
                dm_part = tl.dot(go_dt, wrd_T, input_precision="ieee") if USE_IEEE else tl.dot(go_dt, wrd_T)
                if d0 == 0:
                    tl.store(dm_prev_ptr + k_off, dm_part.to(dm_prev_ptr.dtype.element_ty), mask=mm[:, None])
                else:
                    dm_acc_prev = tl.load(dm_prev_ptr + k_off, mask=mm[:, None], other=0.0).to(tl.float32)
                    tl.store(dm_prev_ptr + k_off, (dm_acc_prev + dm_part).to(dm_prev_ptr.dtype.element_ty), mask=mm[:, None])

            if HAS_DIST:
                tl.store(dcol_part_ptr + ((p * N_SPLITS + pid_sp) * D_COL + offs_d[:, None]) * D_CA + offs_kca[None, :], dcol_acc)
            tl.store(dwrd_part_ptr + ((p * N_SPLITS + pid_sp) * D_M + offs_km[:, None]) * D_COL + offs_d[None, :], dwrd_acc)

    @triton.jit
    def _fused_cortmem_wr_bwd_kernel(
        go_ptr, h_ptr, dw_drive_ptr, wwr_ptr, dwwr_part_ptr,
        M_rows, N_SPLITS: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_M: tl.constexpr, USE_IEEE: tl.constexpr = False,
        D_M: tl.constexpr = 16,
    ):
        """V9 Super-Fused CortMem Backward Pass 2:
        Fuses `dw_wr_part = sum(h_c.T @ dw_drive)` + `go_c += dw_drive @ w_wr.T` in ONE sweep!"""
        p = tl.program_id(0).to(tl.int64)
        pid_sp = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        offs_k = tl.arange(0, D_M).to(tl.int64)

        wwr = tl.load(wwr_ptr + (p * D_COL + offs_d[:, None]) * D_M + offs_k[None, :])
        wwr_T = tl.trans(wwr)
        dwwr_acc = tl.zeros([D_COL, D_M], dtype=tl.float32)

        n_m_tiles = (M_rows + BLOCK_M - 1) // BLOCK_M
        tiles_per_sp = (n_m_tiles + N_SPLITS - 1) // N_SPLITS
        t_start = pid_sp * tiles_per_sp
        t_end = tl.minimum(n_m_tiles, t_start + tiles_per_sp)

        for t_idx in range(t_start, t_end):
            offs_m = t_idx * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            mm = offs_m < M_rows
            h_off = (p * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :]
            k_off = (p * M_rows + offs_m[:, None]) * D_M + offs_k[None, :]

            go = tl.load(go_ptr + h_off, mask=mm[:, None], other=0.0).to(tl.float32)
            h_dt = tl.load(h_ptr + h_off, mask=mm[:, None], other=0.0)
            dwd = tl.load(dw_drive_ptr + k_off, mask=mm[:, None], other=0.0)

            dwwr_acc += tl.dot(tl.trans(h_dt), dwd, input_precision="ieee") if USE_IEEE else tl.dot(tl.trans(h_dt), dwd)
            delta = tl.dot(dwd, wwr_T, input_precision="ieee") if USE_IEEE else tl.dot(dwd, wwr_T)
            tl.store(go_ptr + h_off, (go + delta).to(go_ptr.dtype.element_ty), mask=mm[:, None])

        tl.store(dwwr_part_ptr + ((p * N_SPLITS + pid_sp) * D_COL + offs_d[:, None]) * D_M + offs_k[None, :], dwwr_acc)


def _run_cort_mem_scan_fwd(
    w_c: torch.Tensor,
    g_c: torch.Tensor,
    lam_c: torch.Tensor,
    keep_c: torch.Tensor,
    m_init_c: torch.Tensor,
    m_prev: torch.Tensor,
    m_fin_c: torch.Tensor,
    P: int,
    B: int,
    L: int,
    D_M: int,
    f_max: float,
    has_keep: bool,
    has_init: bool,
    store_fin: bool,
    unchoke_cm: bool = False,
) -> None:
    nw_scan = 2 if D_M > 32 else 1
    if L >= 128 and (L % 64 == 0):
        CHUNK_C = 64
        n_chunks = L // CHUNK_C
        dev = w_c.device
        a_chunk = torch.empty((P, B, n_chunks, D_M), device=dev, dtype=torch.float32)
        u_chunk = torch.empty((P, B, n_chunks, D_M), device=dev, dtype=torch.float32)
        z_start = torch.empty((P, B, n_chunks, D_M), device=dev, dtype=torch.float32)
        _cort_mem_chunk_summary_fwd_kernel[(P, B, n_chunks)](
            w_c, g_c, lam_c, keep_c, a_chunk, u_chunk,
            P, B, L, n_chunks, CHUNK_C=CHUNK_C, D_M=D_M, F_MAX=float(f_max),
            HAS_KEEP=has_keep, UNCHOKE=bool(unchoke_cm), num_warps=nw_scan,
        )
        _cort_mem_inter_chunk_fwd_kernel[(P, B)](
            a_chunk, u_chunk, m_init_c, z_start, m_fin_c,
            P, B, n_chunks, D_M=D_M, HAS_INIT=has_init, STORE_FIN=store_fin, num_warps=nw_scan,
        )
        del a_chunk, u_chunk
        _cort_mem_chunk_write_fwd_kernel[(P, B, n_chunks)](
            w_c, g_c, lam_c, keep_c, z_start, m_prev,
            P, B, L, n_chunks, CHUNK_C=CHUNK_C, D_M=D_M, F_MAX=float(f_max),
            HAS_KEEP=has_keep, UNCHOKE=bool(unchoke_cm), num_warps=nw_scan,
        )
    else:
        _fused_cort_mem_scan_fwd_kernel[(P, B)](
            w_c, g_c, lam_c, keep_c, m_init_c, m_prev, m_fin_c, P, B, L,
            D_M=D_M, F_MAX=float(f_max), HAS_KEEP=has_keep, HAS_INIT=has_init,
            STORE_FIN=store_fin, UNCHOKE=bool(unchoke_cm), num_warps=nw_scan,
        )


def _run_cort_mem_scan_bwd(
    w_c: torch.Tensor,
    g_c: torch.Tensor,
    lam_c: torch.Tensor,
    keep_c: torch.Tensor,
    m_prev: torch.Tensor,
    dm_c: torch.Tensor,
    dw: torch.Tensor,
    dg: torch.Tensor,
    P: int,
    B: int,
    L: int,
    D_M: int,
    f_max: float,
    has_keep: bool,
    unchoke_cm: bool = False,
) -> torch.Tensor:
    nw_scan = 2 if D_M > 32 else 1
    dev = w_c.device
    if L >= 128 and (L % 64 == 0):
        CHUNK_C = 64
        n_chunks = L // CHUNK_C
        a_chunk = torch.empty((P, B, n_chunks, D_M), device=dev, dtype=torch.float32)
        b_chunk = torch.empty((P, B, n_chunks, D_M), device=dev, dtype=torch.float32)
        dz_end = torch.empty((P, B, n_chunks, D_M), device=dev, dtype=torch.float32)
        _cort_mem_chunk_summary_bwd_kernel[(P, B, n_chunks)](
            g_c, lam_c, keep_c, dm_c, a_chunk, b_chunk,
            P, B, L, n_chunks, CHUNK_C=CHUNK_C, D_M=D_M, F_MAX=float(f_max),
            HAS_KEEP=has_keep, UNCHOKE=bool(unchoke_cm), num_warps=nw_scan,
        )
        _cort_mem_inter_chunk_bwd_kernel[(P, B)](
            a_chunk, b_chunk, dz_end, B, n_chunks, D_M=D_M, num_warps=nw_scan,
        )
        del a_chunk, b_chunk
        dlam_part = torch.empty((P, B * n_chunks, D_M), device=dev, dtype=torch.float32)
        _cort_mem_chunk_grad_bwd_kernel[(P, B, n_chunks)](
            w_c, g_c, lam_c, keep_c, m_prev, dm_c, dz_end, dw, dg, dlam_part,
            P, B, L, n_chunks, CHUNK_C=CHUNK_C, D_M=D_M, F_MAX=float(f_max),
            HAS_KEEP=has_keep, UNCHOKE=bool(unchoke_cm), num_warps=nw_scan,
        )
        return dlam_part.sum(dim=1)
    dlam_part = torch.empty((P, B, D_M), device=dev, dtype=torch.float32)
    _fused_cort_mem_scan_bwd_kernel[(P, B)](
        w_c, g_c, lam_c, keep_c, m_prev, dm_c, dw, dg, dlam_part,
        P, B, L, D_M=D_M, F_MAX=float(f_max), HAS_KEEP=has_keep, UNCHOKE=bool(unchoke_cm), num_warps=nw_scan,
    )
    return dlam_part.sum(dim=1)


class _TritonFusedCortMemScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        w_drive: torch.Tensor,
        g_tok: torch.Tensor,
        lam_p: torch.Tensor,
        f_max: float = 0.995,
        doc_keep: Optional[torch.Tensor] = None,
        unchoke_cm: bool = False,
    ) -> torch.Tensor:
        P, M, D_M = w_drive.shape
        B, L, _ = g_tok.shape
        w_c = w_drive.contiguous()
        g_c = g_tok.float().contiguous()
        lam_c = lam_p.float().contiguous()
        has_keep = doc_keep is not None
        keep_c = doc_keep.float().contiguous() if has_keep else torch.empty((1,), device=w_c.device, dtype=torch.float32)
        m_prev = torch.empty_like(w_c)
        dummy_f32 = torch.empty((1,), device=w_c.device, dtype=torch.float32)
        _run_cort_mem_scan_fwd(
            w_c, g_c, lam_c, keep_c, dummy_f32, m_prev, dummy_f32,
            P, B, L, D_M=D_M, f_max=float(f_max), has_keep=has_keep,
            has_init=False, store_fin=False, unchoke_cm=bool(unchoke_cm),
        )
        ctx.save_for_backward(w_c, g_c, lam_c, keep_c, m_prev)
        ctx.meta = (P, B, L, D_M, float(f_max), has_keep, bool(unchoke_cm))
        return m_prev

    @staticmethod
    def backward(ctx, dm_prev: torch.Tensor):
        w_c, g_c, lam_c, keep_c, m_prev = ctx.saved_tensors
        P, B, L, D_M, f_max, has_keep, unchoke_cm = ctx.meta
        dm_c = dm_prev.contiguous()
        dw = torch.empty_like(w_c)
        dg = torch.empty_like(g_c)
        dlam = _run_cort_mem_scan_bwd(
            w_c, g_c, lam_c, keep_c, m_prev, dm_c, dw, dg,
            P, B, L, D_M=D_M, f_max=f_max, has_keep=has_keep, unchoke_cm=unchoke_cm,
        )
        return dw, dg, dlam, None, None, None


class _TritonFusedCortMemBlockFn(torch.autograd.Function):
    """V5 Fused Cortical Cross-Token Memory Block + Tick-0 `dist_feat`!
    Eliminates `aten::baddbmm`'s 2x 671 MB `aten::copy_` AND Tick-0's `dist_feat` 671 MB HBM read & bwd!"""

    @staticmethod
    def forward(
        ctx,
        h_in: torch.Tensor,
        w_wr: torch.Tensor,
        w_rd: torch.Tensor,
        g_tok: torch.Tensor,
        lam_p: torch.Tensor,
        col_align: Optional[torch.Tensor] = None,
        D: int = 16,
        P_d: int = 10,
        f_max: float = 0.995,
        doc_keep: Optional[torch.Tensor] = None,
        init_cort_mem: Optional[torch.Tensor] = None,
        fin_out_box: Optional[list] = None,
        unchoke_cm: bool = False,
    ):
        P, M, d = h_in.shape
        B, L, _ = g_tok.shape
        D_M = w_wr.size(-1)
        d_ca = int(col_align.size(-1)) if col_align is not None else 16
        h_c = h_in.contiguous()
        w_wr_c = w_wr.contiguous()
        w_rd_c = w_rd.contiguous()
        w_drive = torch.bmm(h_c, w_wr_c)
        g_c = g_tok.float().contiguous()
        lam_c = lam_p.float().contiguous()
        has_keep = doc_keep is not None
        keep_c = doc_keep.float().contiguous() if has_keep else torch.empty((1,), device=h_c.device, dtype=torch.float32)
        has_init = init_cort_mem is not None
        store_fin = fin_out_box is not None
        m_init_c = init_cort_mem.float().contiguous().view(B, P, D_M) if has_init else torch.empty((1,), device=h_c.device, dtype=torch.float32)
        m_fin_c = torch.empty((B, P, D_M), device=h_c.device, dtype=torch.float32) if store_fin else torch.empty((1,), device=h_c.device, dtype=torch.float32)
        m_prev = torch.empty_like(w_drive)
        _run_cort_mem_scan_fwd(
            w_drive, g_c, lam_c, keep_c, m_init_c, m_prev, m_fin_c,
            P, B, L, D_M=D_M, f_max=float(f_max), has_keep=has_keep,
            has_init=has_init, store_fin=store_fin, unchoke_cm=bool(unchoke_cm),
        )
        if store_fin:
            fin_out_box.append(m_fin_c.detach())
        use_tc_cm = (D_M in (16, 32, 64)) and (d_ca in (16, 32, 64))
        emit_dist = (col_align is not None) and use_tc_cm
        use_ieee = (h_c.dtype == torch.float32)
        is_sm75 = _is_pre_ampere(h_c.device)
        if use_tc_cm:
            out = torch.empty_like(h_c)
            ca_c = col_align.contiguous() if emit_dist else torch.empty((1,), device=h_c.device, dtype=h_c.dtype)
            dist3d = torch.empty((P, M, d_ca), device=h_c.device, dtype=h_c.dtype) if emit_dist else torch.empty((1,), device=h_c.device, dtype=h_c.dtype)
            cm_prod = d * (max(D_M, d_ca) if emit_dist else D_M)
            high_smem_cm = (get_r148_mode() == 2) and _has_datacenter_smem(h_c.device) and (not use_ieee)
            bm = 64 if high_smem_cm else (16 if (use_ieee and cm_prod >= 16384) else (32 if (use_ieee or is_sm75 or cm_prod > 8192) else 64))
            nw_cm_f = 8 if bm >= 64 else 4
            st_cm = 2 if high_smem_cm else (1 if (use_ieee or is_sm75 or d >= 256) else 2)
            _fused_baddbmm_k16_and_dist_fwd_kernel[(P, triton.cdiv(M, bm))](
                h_c, m_prev, w_rd_c, ca_c, out, dist3d,
                M, D_COL=d, BLOCK_M=bm, EMIT_DIST=emit_dist, USE_IEEE=use_ieee,
                D_M=D_M, D_CA=d_ca, num_warps=nw_cm_f, num_stages=st_cm,
            )
            dist_feat = dist3d.view(D, P_d, M, d_ca).mean(dim=1).permute(1, 0, 2).reshape(M, D * d_ca) if emit_dist else None
        else:
            out = torch.baddbmm(h_c, m_prev, w_rd_c)
            ca_c = col_align.contiguous() if col_align is not None else torch.empty((1,), device=h_c.device, dtype=h_c.dtype)
            dist_feat = torch.bmm(out, ca_c).view(D, P_d, M, d_ca).mean(dim=1).permute(1, 0, 2).reshape(M, D * d_ca) if col_align is not None else None

        ctx.save_for_backward(h_c, out if emit_dist else torch.empty((1,), device=h_c.device, dtype=h_c.dtype), w_wr_c, w_rd_c, w_drive, g_c, lam_c, keep_c, m_prev, ca_c)
        ctx.meta = (P, B, L, M, d, D_M, d_ca, D, P_d, g_tok.dtype, lam_p.dtype, emit_dist, col_align is not None, use_ieee, use_tc_cm, float(f_max), has_keep, bool(unchoke_cm))
        if col_align is not None:
            return out, dist_feat
        return out

    @staticmethod
    def backward(ctx, *grad_outputs):
        h_c, out_saved, w_wr_c, w_rd_c, w_drive, g_c, lam_c, keep_c, m_prev, ca_c = ctx.saved_tensors
        P, B, L, M, d, D_M, d_ca, D, P_d, g_dt, lam_dt, emit_dist, has_ca, use_ieee, use_tc_cm, f_max, has_keep, unchoke_cm = ctx.meta
        if has_ca:
            grad_out, ddist_feat = grad_outputs
        else:
            grad_out, ddist_feat = grad_outputs[0], None
        go_c = grad_out.contiguous()
        dev = go_c.device
        is_sm75 = _is_pre_ampere(dev)

        dcol_align = None
        high_smem_cm = (get_r148_mode() == 2) and _has_datacenter_smem(dev) and (not use_ieee)
        st_cm_bwd = 2 if high_smem_cm else (1 if (use_ieee or is_sm75 or d >= 256) else 2)
        if use_tc_cm:
            has_dist_g = emit_dist and (ddist_feat is not None)
            N_SPLITS = 8 if (not use_ieee and not is_sm75) else 16
            cm_b1_prod = d * (max(D_M, d_ca) if has_dist_g else D_M)
            bm_cm = 64 if high_smem_cm else (16 if (use_ieee and cm_b1_prod >= 16384) else (32 if (use_ieee or is_sm75 or cm_b1_prod > 8192) else 64))
            nw_cm = 8 if bm_cm >= 64 else 4
            dd_in = ddist_feat.contiguous() if has_dist_g else torch.empty((1,), device=dev, dtype=go_c.dtype)
            dcol_part = torch.empty((P, N_SPLITS, d, d_ca), device=dev, dtype=torch.float32) if has_dist_g else torch.empty((1,), device=dev, dtype=torch.float32)
            dwrd_part = torch.empty((P, N_SPLITS, D_M, d), device=dev, dtype=torch.float32)
            dm_prev = torch.empty((P, M, D_M), device=dev, dtype=torch.float32 if d >= 256 else m_prev.dtype)
            _fused_cortmem_dist_rd_bwd_kernel[(P, N_SPLITS)](
                go_c, out_saved, dd_in, ca_c, m_prev, w_rd_c,
                dm_prev, dcol_part, dwrd_part,
                M, D_dist=D, P_d=P_d, N_SPLITS=N_SPLITS, D_COL=d, BLOCK_M=bm_cm,
                HAS_DIST=has_dist_g, USE_IEEE=use_ieee, D_M=D_M, D_CA=d_ca, num_warps=nw_cm, num_stages=st_cm_bwd,
            )
            dw_rd = dwrd_part.sum(dim=1).to(dtype=w_rd_c.dtype)
            if has_dist_g:
                dcol_align = dcol_part.sum(dim=1).to(dtype=ca_c.dtype)
        else:
            if has_ca and ddist_feat is not None:
                dd = (ddist_feat.view(M, D, d_ca).permute(1, 0, 2).unsqueeze(1) * (1.0 / float(P_d))).expand(D, P_d, M, d_ca).reshape(P, M, d_ca).contiguous()
                dcol_align = torch.bmm(out_saved.transpose(1, 2), dd)
                go_c = go_c.baddbmm(dd, ca_c.transpose(1, 2))
            dw_rd = torch.bmm(m_prev.transpose(1, 2), go_c)
            dm_prev = torch.bmm(go_c, w_rd_c.transpose(1, 2))

        dw_drive = torch.empty_like(w_drive)
        dg = torch.empty_like(g_c)
        dlam = _run_cort_mem_scan_bwd(
            w_drive, g_c, lam_c, keep_c, m_prev, dm_prev, dw_drive, dg,
            P, B, L, D_M=D_M, f_max=f_max, has_keep=has_keep, unchoke_cm=unchoke_cm,
        )
        if use_tc_cm:
            N_SPLITS = 8 if (not use_ieee and not is_sm75) else 16
            cm_b2_prod = d * D_M
            bm_cm2 = 64 if high_smem_cm else (16 if (use_ieee and cm_b2_prod >= 16384) else (32 if (use_ieee or is_sm75 or cm_b2_prod > 8192) else 64))
            nw_cm2 = 8 if bm_cm2 >= 64 else 4
            dwwr_part = torch.empty((P, N_SPLITS, d, D_M), device=dev, dtype=torch.float32)
            _fused_cortmem_wr_bwd_kernel[(P, N_SPLITS)](
                go_c, h_c, dw_drive, w_wr_c, dwwr_part,
                M, N_SPLITS=N_SPLITS, D_COL=d, BLOCK_M=bm_cm2, USE_IEEE=use_ieee, D_M=D_M, num_warps=nw_cm2, num_stages=st_cm_bwd,
            )
            dw_wr = dwwr_part.sum(dim=1).to(dtype=w_wr_c.dtype)
            dh_in = go_c
        else:
            dw_wr = torch.bmm(h_c.transpose(1, 2), dw_drive)
            dh_in = torch.baddbmm(go_c, dw_drive, w_wr_c.transpose(1, 2))
        return dh_in, dw_wr, dw_rd, dg.to(dtype=g_dt), dlam.to(dtype=lam_dt), dcol_align, None, None, None, None, None, None, None


