r"""Pillar 5: Split-V Top-2 LSE & Coalesced Cut-CE Backward (`weave/kernels/cut_ce.py`)."""

from __future__ import annotations

from typing import Dict, Optional

import torch

from weave.kernels.common import (
    HAS_TRITON,
    _get_pure_k_territory_csr,
    tl,
    triton,
)
from weave.weave_pure_turbotrain import _PURE_CSR_TER_CACHE


# ==============================================================================
# PILLAR 5: Coalesced `[V, M]` Cut-CE & Zero-Add In-Place Top-2 on `h_pmd`
# ==============================================================================
if HAS_TRITON:
    @triton.jit
    def _r117_splitv_k8_fwd_kernel(
        h_pmd_ptr, ter_ptr, wt_ptr, rb_ptr, tgt_ptr,
        part_m_ptr, part_s_ptr, part_vt_ptr, part_b1_ptr, part_i1_ptr, part_b2_ptr, part_i2_ptr,
        M_rows, V_total, softcap_val, stride_h_m,
        USE_SOFTCAP: tl.constexpr, V_SPLIT, K_SLOTS,
        BLOCK_M: tl.constexpr, BLOCK_V: tl.constexpr,
        N_SPLITS=1, GROUP_M: tl.constexpr = 4,
    ):
        # L2-cache-friendly GROUP_M swizzle: all N_SPLITS for a GROUP_M tile of M share h_pmd[:, offs_m] in L2!
        pid = tl.program_id(0).to(tl.int64)
        num_pid_m = tl.cdiv(M_rows, BLOCK_M)
        num_pid_in_group = GROUP_M * N_SPLITS
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_in_group = pid % num_pid_in_group
        pid_m = first_pid_m + (pid_in_group % group_size_m)
        pid_s = pid_in_group // group_size_m
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mm = offs_m < M_rows
        v0_base = pid_s * V_SPLIT

        t_m = tl.load(tgt_ptr + offs_m, mask=mm, other=-1).to(tl.int64)
        m_cur = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        s_exp = tl.zeros([BLOCK_M], dtype=tl.float32)
        v_tgt = tl.zeros([BLOCK_M], dtype=tl.float32)
        b1 = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        i1 = tl.zeros([BLOCK_M], dtype=tl.int64)
        b2 = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        i2 = tl.full([BLOCK_M], 1, dtype=tl.int64)
        ar_v = tl.arange(0, BLOCK_V)

        for v_rel in range(0, V_SPLIT, BLOCK_V):
            g_offs = v0_base + v_rel + ar_v.to(tl.int64)
            mv = g_offs < V_total
            m2 = mv[:, None] & mm[None, :]

            rb_v = tl.load(rb_ptr + g_offs, mask=mv, other=0.0).to(tl.float32)
            acc = tl.zeros([BLOCK_V, BLOCK_M], dtype=tl.float32) + rb_v[:, None]
            for ks in range(K_SLOTS):
                cid = tl.load(ter_ptr + g_offs * K_SLOTS + ks, mask=mv, other=0).to(tl.int64)
                wk = tl.load(wt_ptr + g_offs * K_SLOTS + ks, mask=mv, other=0.0).to(tl.float32)
                ak = tl.load(h_pmd_ptr + cid[:, None] * stride_h_m + offs_m[None, :], mask=m2, other=0.0).to(tl.float32)
                acc += ak * wk[:, None]
            if USE_SOFTCAP:
                x_sc = acc / softcap_val
                ax_sc = tl.abs(x_sc)
                e2 = tl.exp(-2.0 * ax_sc)
                th = tl.where(x_sc >= 0.0, 1.0, -1.0) * (1.0 - e2) / (1.0 + e2)
                acc_eff = softcap_val * th
            else:
                acc_eff = acc
            val = tl.where(m2, acc_eff, -1.0e30)

            is_t = m2 & (g_offs[:, None] == t_m[None, :])
            v_tgt += tl.sum(tl.where(is_t, val, 0.0), axis=0)

            t_m1, t_r1 = tl.max(val, axis=0, return_indices=True)
            t_i1 = v0_base + v_rel + t_r1.to(tl.int64)
            val_no1 = tl.where(ar_v[:, None] == t_r1[None, :], -1.0e30, val)
            t_m2, t_r2 = tl.max(val_no1, axis=0, return_indices=True)
            t_i2 = v0_base + v_rel + t_r2.to(tl.int64)

            take1 = t_m1 > b1
            cand_v = tl.where(take1, b1, t_m1)
            cand_i = tl.where(take1, i1, t_i1)
            take2a = cand_v > b2
            tb2 = tl.where(take2a, cand_v, b2)
            ti2 = tl.where(take2a, cand_i, i2)
            take2b = take1 & (t_m2 > tb2)
            b2 = tl.where(take2b, t_m2, tb2)
            i2 = tl.where(take2b, t_i2, ti2)
            b1 = tl.where(take1, t_m1, b1)
            i1 = tl.where(take1, t_i1, i1)

            new_m = tl.maximum(m_cur, t_m1)
            resc = tl.exp(m_cur - new_m)
            ev = tl.where(mv[:, None], tl.exp(val - new_m[None, :]), 0.0)
            s_exp = s_exp * resc + tl.sum(ev, axis=0)
            m_cur = new_m

        out_off = pid_s * M_rows + offs_m
        tl.store(part_m_ptr + out_off, m_cur, mask=mm)
        tl.store(part_s_ptr + out_off, s_exp, mask=mm)
        tl.store(part_vt_ptr + out_off, v_tgt, mask=mm)
        tl.store(part_b1_ptr + out_off, b1, mask=mm)
        tl.store(part_i1_ptr + out_off, i1, mask=mm)
        tl.store(part_b2_ptr + out_off, b2, mask=mm)
        tl.store(part_i2_ptr + out_off, i2, mask=mm)

    @triton.jit
    def _r117_splitv_reduce_kernel(
        part_m_ptr, part_s_ptr, part_vt_ptr, part_b1_ptr, part_i1_ptr, part_b2_ptr, part_i2_ptr,
        ce_ptr, lse_ptr, best1_ptr, idx1_ptr, best2_ptr, idx2_ptr,
        M_rows, N_SPLITS, BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mm = offs_m < M_rows

        m_cur = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        s_exp = tl.zeros([BLOCK_M], dtype=tl.float32)
        v_tgt = tl.zeros([BLOCK_M], dtype=tl.float32)
        b1 = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        i1 = tl.zeros([BLOCK_M], dtype=tl.int64)
        b2 = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        i2 = tl.full([BLOCK_M], 1, dtype=tl.int64)

        for s in range(0, N_SPLITS):
            off = s * M_rows + offs_m
            tm = tl.load(part_m_ptr + off, mask=mm, other=-1.0e30).to(tl.float32)
            ts = tl.load(part_s_ptr + off, mask=mm, other=0.0).to(tl.float32)
            tvt = tl.load(part_vt_ptr + off, mask=mm, other=0.0).to(tl.float32)
            tb1_in = tl.load(part_b1_ptr + off, mask=mm, other=-1.0e30).to(tl.float32)
            ti1_in = tl.load(part_i1_ptr + off, mask=mm, other=0).to(tl.int64)
            tb2_in = tl.load(part_b2_ptr + off, mask=mm, other=-1.0e30).to(tl.float32)
            ti2_in = tl.load(part_i2_ptr + off, mask=mm, other=1).to(tl.int64)

            v_tgt += tvt
            new_m = tl.maximum(m_cur, tm)
            s_exp = s_exp * tl.exp(m_cur - new_m) + ts * tl.exp(tm - new_m)
            m_cur = new_m

            take1 = tb1_in > b1
            cand_v = tl.where(take1, b1, tb1_in)
            cand_i = tl.where(take1, i1, ti1_in)
            take2a = cand_v > b2
            tb2 = tl.where(take2a, cand_v, b2)
            ti2 = tl.where(take2a, cand_i, i2)
            take2b = take1 & (tb2_in > tb2)
            b2 = tl.where(take2b, tb2_in, tb2)
            i2 = tl.where(take2b, ti2_in, ti2)
            b1 = tl.where(take1, tb1_in, b1)
            i1 = tl.where(take1, ti1_in, i1)

        lse = m_cur + tl.log(s_exp)
        tl.store(lse_ptr + offs_m, lse, mask=mm)
        tl.store(ce_ptr + offs_m, lse - v_tgt, mask=mm)
        tl.store(best1_ptr + offs_m, b1, mask=mm)
        tl.store(idx1_ptr + offs_m, i1, mask=mm)
        tl.store(best2_ptr + offs_m, b2, mask=mm)
        tl.store(idx2_ptr + offs_m, i2, mask=mm)

    @triton.jit
    def _r117_top2_scatter_dh_pmd_kernel(
        idx1_ptr, db1_ptr, idx2_ptr, db2_ptr, ter_ptr, wt_ptr,
        dh_pmd_ptr, M_rows, K_SLOTS: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mm = offs_m < M_rows

        i1 = tl.load(idx1_ptr + offs_m, mask=mm, other=0).to(tl.int64)
        g1 = tl.load(db1_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)
        i2 = tl.load(idx2_ptr + offs_m, mask=mm, other=0).to(tl.int64)
        g2 = tl.load(db2_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)

        for ks in tl.static_range(0, K_SLOTS):
            c1 = tl.load(ter_ptr + i1 * K_SLOTS + ks, mask=mm, other=0).to(tl.int64)
            w1 = tl.load(wt_ptr + i1 * K_SLOTS + ks, mask=mm, other=0.0).to(tl.float32)
            addr1 = c1 * M_rows + offs_m
            prev1 = tl.load(dh_pmd_ptr + addr1, mask=mm, other=0.0).to(tl.float32)
            tl.store(dh_pmd_ptr + addr1, (prev1 + g1 * w1).to(dh_pmd_ptr.dtype.element_ty), mask=mm)

        for ks in tl.static_range(0, K_SLOTS):
            c2 = tl.load(ter_ptr + i2 * K_SLOTS + ks, mask=mm, other=0).to(tl.int64)
            w2 = tl.load(wt_ptr + i2 * K_SLOTS + ks, mask=mm, other=0.0).to(tl.float32)
            addr2 = c2 * M_rows + offs_m
            prev2 = tl.load(dh_pmd_ptr + addr2, mask=mm, other=0.0).to(tl.float32)
            tl.store(dh_pmd_ptr + addr2, (prev2 + g2 * w2).to(dh_pmd_ptr.dtype.element_ty), mask=mm)

    @triton.jit
    def _r117_cut_ce_k8_bwd_vm_kernel(
        h_pmd_ptr, ter_ptr, wt_ptr, rb_ptr,
        lse_ptr, dce_ptr, db1_ptr, db2_ptr, tgt_ptr, idx1_ptr, idx2_ptr,
        dv_vm_ptr, drbias_ptr,
        M_rows, vc, v0_base, softcap_val, stride_h_m,
        USE_SOFTCAP: tl.constexpr, K_SLOTS,
        BLOCK_M: tl.constexpr, BLOCK_V: tl.constexpr,
        PARTIAL_DRBIAS: tl.constexpr = False, GROUP_M: tl.constexpr = 2,
    ):
        pid = tl.program_id(0).to(tl.int64)
        num_pid_m = tl.cdiv(M_rows, BLOCK_M)
        num_pid_v = tl.cdiv(vc, BLOCK_V)
        num_pid_in_group = GROUP_M * num_pid_v
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_in_group = pid % num_pid_in_group
        pid_m = first_pid_m + (pid_in_group % group_size_m)
        pid_v = pid_in_group // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        mm = offs_m < M_rows
        mv = offs_v < vc
        m2 = mv[:, None] & mm[None, :]

        dce = tl.load(dce_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)
        db1 = tl.load(db1_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)
        db2 = tl.load(db2_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)
        if tl.max(tl.abs(dce) + tl.abs(db1) + tl.abs(db2), axis=0) == 0.0:
            z_vm = tl.zeros([BLOCK_V, BLOCK_M], dtype=dv_vm_ptr.dtype.element_ty)
            tl.store(dv_vm_ptr + offs_v[:, None] * M_rows + offs_m[None, :], z_vm, mask=m2)
            if PARTIAL_DRBIAS:
                tl.store(drbias_ptr + pid_m * vc + offs_v, tl.zeros([BLOCK_V], dtype=tl.float32), mask=mv)
            return

        rb_v = tl.load(rb_ptr + offs_v, mask=mv, other=0.0).to(tl.float32)
        vc_f = tl.zeros([BLOCK_V, BLOCK_M], dtype=tl.float32) + rb_v[:, None]
        for ks in range(K_SLOTS):
            cid = tl.load(ter_ptr + offs_v * K_SLOTS + ks, mask=mv, other=0).to(tl.int64)
            wk = tl.load(wt_ptr + offs_v * K_SLOTS + ks, mask=mv, other=0.0).to(tl.float32)
            ak = tl.load(h_pmd_ptr + cid[:, None] * stride_h_m + offs_m[None, :], mask=m2, other=0.0).to(tl.float32)
            vc_f += ak * wk[:, None]

        if USE_SOFTCAP:
            x_sc = vc_f / softcap_val
            ax_sc = tl.abs(x_sc)
            e2 = tl.exp(-2.0 * ax_sc)
            th = tl.where(x_sc >= 0.0, 1.0, -1.0) * (1.0 - e2) / (1.0 + e2)
            vc_cap = softcap_val * th
            sech2 = 1.0 - th * th
        else:
            vc_cap = vc_f
            sech2 = 1.0

        lse = tl.load(lse_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)
        tgt = tl.load(tgt_ptr + offs_m, mask=mm, other=-1).to(tl.int64)
        i1 = tl.load(idx1_ptr + offs_m, mask=mm, other=-1).to(tl.int64)
        i2 = tl.load(idx2_ptr + offs_m, mask=mm, other=-1).to(tl.int64)

        g_v = v0_base + offs_v[:, None]
        dv_cap = dce[None, :] * tl.exp(vc_cap - lse[None, :])
        dv_cap = tl.where(g_v == tgt[None, :], dv_cap - dce[None, :], dv_cap)
        dv_cap = tl.where(g_v == i1[None, :], dv_cap + db1[None, :], dv_cap)
        dv_cap = tl.where(g_v == i2[None, :], dv_cap + db2[None, :], dv_cap)
        dv = tl.where(m2, dv_cap * sech2, 0.0)

        tl.store(dv_vm_ptr + offs_v[:, None] * M_rows + offs_m[None, :], dv.to(dv_vm_ptr.dtype.element_ty), mask=m2)
        drb_tile = tl.sum(dv, axis=1)
        if PARTIAL_DRBIAS:
            tl.store(drbias_ptr + pid_m * vc + offs_v, drb_tile, mask=mv)
        else:
            tl.atomic_add(drbias_ptr + offs_v, drb_tile, mask=mv)

    @triton.jit
    def _r117_top2_owner_reduce_kernel(
        v_offsets_ptr, perm_ptr, db_all_ptr, aks_all_ptr,
        drbias_ptr, dw_ter_ptr,
        V_total, K_SLOTS: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_R: tl.constexpr,
    ):
        """Zero-atomic, zero-sync owner-parallel reduction over `V` for Top-2 `drbias` & `dw_ter`."""
        v = tl.program_id(0).to(tl.int64)
        if v >= V_total:
            return
        beg = tl.load(v_offsets_ptr + v).to(tl.int64)
        end = tl.load(v_offsets_ptr + v + 1).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        mk = offs_k < K_SLOTS
        drb_acc = 0.0
        dw_acc = tl.zeros([BLOCK_K], dtype=tl.float32)
        if end > beg:
            for r0 in range(beg, end, BLOCK_R):
                offs_r = r0 + tl.arange(0, BLOCK_R).to(tl.int64)
                mr = offs_r < end
                src = tl.load(perm_ptr + offs_r, mask=mr, other=0).to(tl.int64)
                db_v = tl.load(db_all_ptr + src, mask=mr, other=0.0).to(tl.float32)
                drb_acc += tl.sum(db_v, axis=0)
                ak_v = tl.load(
                    aks_all_ptr + src[:, None] * K_SLOTS + offs_k[None, :],
                    mask=mr[:, None] & mk[None, :],
                    other=0.0,
                ).to(tl.float32)
                dw_acc += tl.sum(db_v[:, None] * ak_v, axis=0)
        tl.store(drbias_ptr + v, drb_acc)
        tl.store(dw_ter_ptr + v * K_SLOTS + offs_k, dw_acc, mask=mk)

    @triton.jit
    def _r117_csr_ter_bwd_coalesced_kernel(
        dv_vm_ptr, h_pmd_ptr, wt_chunk_ptr, u_cols_ptr, csr_ptr, v_rel_ptr, slot_ptr,
        dh_pmd_ptr, dw_part_ptr, M_rows, vc, U_cols, stride_h_m, K_SLOTS: tl.constexpr, BLOCK_M: tl.constexpr,
        ACCUM_DH: tl.constexpr = True,
    ):
        """Fused zero-atomic coalesced backward for BOTH `dh_pmd` and `dw_ter` partial sums!
        Loads `h_pmd[u_col, offs_m]` ONCE (100% coalesced) and writes unique `(pid_m, vr, sl)` partial dots."""
        pid_u = tl.program_id(0)
        pid_m = tl.program_id(1).to(tl.int64)
        if pid_u >= U_cols:
            return
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mm = offs_m < M_rows
        u_col = tl.load(u_cols_ptr + pid_u).to(tl.int64)
        k_beg = tl.load(csr_ptr + pid_u)
        k_end = tl.load(csr_ptr + pid_u + 1)
        h_u = tl.load(h_pmd_ptr + u_col * stride_h_m + offs_m, mask=mm, other=0.0).to(tl.float32)
        acc = tl.zeros([BLOCK_M], dtype=tl.float32)
        for ki in range(k_end - k_beg):
            vr = tl.load(v_rel_ptr + k_beg + ki).to(tl.int64)
            sl = tl.load(slot_ptr + k_beg + ki).to(tl.int64)
            wv = tl.load(wt_chunk_ptr + vr * K_SLOTS + sl).to(tl.float32)
            dv_m = tl.load(dv_vm_ptr + vr * M_rows + offs_m, mask=mm, other=0.0).to(tl.float32)
            acc += dv_m * wv
            dw_tile = tl.sum(dv_m * h_u, axis=0)
            tl.store(dw_part_ptr + (pid_m * vc + vr) * K_SLOTS + sl, dw_tile)
        dst = dh_pmd_ptr + u_col * M_rows + offs_m
        if ACCUM_DH:
            prev = tl.load(dst, mask=mm, other=0.0).to(tl.float32)
            tl.store(dst, (prev + acc).to(dh_pmd_ptr.dtype.element_ty), mask=mm)
        else:
            tl.store(dst, acc.to(dh_pmd_ptr.dtype.element_ty), mask=mm)


_TOP2_BOUNDARY_CACHE: Dict[tuple, torch.Tensor] = {}


def _get_top2_boundaries(dev: torch.device, V: int, dtype: torch.dtype) -> torch.Tensor:
    key = (dev.type, dev.index if dev.index is not None else -1, int(V), dtype)
    buf = _TOP2_BOUNDARY_CACHE.get(key)
    if buf is None:
        buf = torch.arange(V + 1, device=dev, dtype=dtype)
        _TOP2_BOUNDARY_CACHE[key] = buf
    return buf


def _atomic_free_top2_reduce(
    idx1: torch.Tensor,
    idx2: torch.Tensor,
    db1_f: torch.Tensor,
    db2_f: torch.Tensor,
    aks1: torch.Tensor,
    aks2: torch.Tensor,
    V: int,
):
    """Zero-atomic, zero-sync, bit-deterministic reduction of Top-2 gradients into `(drbias [V], dw_ter [V, K])`."""
    dev = idx1.device
    K_SLOTS = int(aks1.size(1))
    idx_all = torch.cat([idx1, idx2], dim=0).contiguous()
    db_all = torch.cat([db1_f, db2_f], dim=0).contiguous()
    aks_all = torch.cat([aks1, aks2], dim=0).contiguous()

    sorted_idx, perm = torch.sort(idx_all)
    boundaries = _get_top2_boundaries(dev, V, sorted_idx.dtype)
    v_offsets = torch.searchsorted(sorted_idx, boundaries).contiguous()

    drbias = torch.empty((V,), device=dev, dtype=torch.float32)
    dw_ter = torch.empty((V, K_SLOTS), device=dev, dtype=torch.float32)
    if HAS_TRITON and idx1.is_cuda:
        block_k = max(16, triton.next_power_of_2(K_SLOTS))
        _r117_top2_owner_reduce_kernel[(V,)](
            v_offsets, perm.contiguous(), db_all, aks_all,
            drbias, dw_ter,
            V, K_SLOTS=K_SLOTS, BLOCK_K=block_k, BLOCK_R=32, num_warps=4,
        )
        return drbias, dw_ter

    # Pure-PyTorch CPU/fallback deterministic path using the exact same `v_offsets` & `perm`.
    db_sorted = db_all.index_select(0, perm).double()
    dw_sorted = db_sorted.unsqueeze(1) * aks_all.double().index_select(0, perm)
    beg = v_offsets[:-1]
    end = v_offsets[1:]
    cs_db = torch.cat([torch.zeros((1,), device=dev, dtype=torch.float64), db_sorted.cumsum(dim=0)], dim=0)
    cs_dw = torch.cat([torch.zeros((1, K_SLOTS), device=dev, dtype=torch.float64), dw_sorted.cumsum(dim=0)], dim=0)
    drbias.copy_((cs_db.index_select(0, end) - cs_db.index_select(0, beg)).float())
    dw_ter.copy_((cs_dw.index_select(0, end) - cs_dw.index_select(0, beg)).float())
    return drbias, dw_ter


def _get_ter_ids_i32(ter_ids: torch.Tensor, ter_version: int = -1) -> torch.Tensor:
    if ter_ids.dtype == torch.int32:
        return ter_ids.contiguous()
    if ter_version < 0:
        return ter_ids.to(torch.int32).contiguous()
    dev_idx = ter_ids.device.index if ter_ids.device.index is not None else -1
    key = ("ter_i32", ter_ids.device.type, dev_idx, ter_ids.data_ptr(), int(ter_version), tuple(ter_ids.shape))
    cached = _PURE_CSR_TER_CACHE.get(key)
    if cached is None:
        cached = ter_ids.to(torch.int32).contiguous()
        _PURE_CSR_TER_CACHE[key] = cached
    return cached


def _get_ter_perm_v(ter_ids: torch.Tensor, ter_version: int):
    dev_idx = ter_ids.device.index if ter_ids.device.index is not None else -1
    key = ("ter_perm_v", ter_ids.device.type, dev_idx, ter_ids.data_ptr(), int(ter_version), tuple(ter_ids.shape))
    cached = _PURE_CSR_TER_CACHE.get(key)
    if cached is None:
        ter_i32 = _get_ter_ids_i32(ter_ids, ter_version=ter_version)
        V = int(ter_i32.size(0))
        bucket = ter_i32[:, 0] // 128
        perm_v = torch.argsort(bucket, stable=True).contiguous()
        inv_perm_v = torch.empty_like(perm_v)
        inv_perm_v.scatter_(0, perm_v, torch.arange(V, device=ter_ids.device, dtype=perm_v.dtype))
        ter_perm_i32 = ter_i32.index_select(0, perm_v).contiguous()
        cached = (perm_v, inv_perm_v, ter_perm_i32)
        _PURE_CSR_TER_CACHE[key] = cached
    return cached


def _run_r117_splitv_k8_fwd(h_pmd, ter_ids, w_ter, rbias, tgt, softcap: float = 0.0, ter_version: int = -1):
    M = h_pmd.size(1)
    V, K_SLOTS = ter_ids.shape
    dev = h_pmd.device
    stride_h_m = int(h_pmd.stride(0))
    if int(ter_version) >= 0 and V >= 256:
        perm_v, inv_perm_v, ter_use = _get_ter_perm_v(ter_ids, ter_version=int(ter_version))
        w_use = w_ter.index_select(0, perm_v).contiguous()
        rb_use = rbias.index_select(0, perm_v).contiguous()
        valid_t = (tgt >= 0) & (tgt < V)
        tgt_use = torch.where(valid_t, inv_perm_v[tgt.clamp(0, V - 1)], torch.full_like(tgt, -1))
    else:
        perm_v = None
        ter_use = _get_ter_ids_i32(ter_ids, ter_version=ter_version)
        w_use = w_ter
        rb_use = rbias
        tgt_use = tgt
    N_SPLITS = 1 if V <= 512 else (64 if V <= 8192 else 256)
    V_SPLIT = ((triton.cdiv(V, N_SPLITS) + 31) // 32) * 32
    part_m = torch.empty((N_SPLITS, M), device=dev, dtype=torch.float32)
    part_s = torch.empty((N_SPLITS, M), device=dev, dtype=torch.float32)
    part_vt = torch.empty((N_SPLITS, M), device=dev, dtype=torch.float32)
    part_b1 = torch.empty((N_SPLITS, M), device=dev, dtype=torch.float32)
    part_i1 = torch.empty((N_SPLITS, M), device=dev, dtype=torch.int64)
    part_b2 = torch.empty((N_SPLITS, M), device=dev, dtype=torch.float32)
    part_i2 = torch.empty((N_SPLITS, M), device=dev, dtype=torch.int64)

    use_sc = float(softcap) > 0.0
    sc_val = float(softcap) if use_sc else 1.0
    bm_fwd = 64
    gm_fwd = 2 if M >= 256 else 4
    _r117_splitv_k8_fwd_kernel[(triton.cdiv(M, bm_fwd) * N_SPLITS,)](
        h_pmd, ter_use, w_use, rb_use, tgt_use,
        part_m, part_s, part_vt, part_b1, part_i1, part_b2, part_i2,
        M, V, sc_val, stride_h_m, USE_SOFTCAP=use_sc, V_SPLIT=V_SPLIT, K_SLOTS=K_SLOTS,
        BLOCK_M=bm_fwd, BLOCK_V=32, N_SPLITS=N_SPLITS, GROUP_M=gm_fwd, num_warps=4,
    )
    ce = torch.empty((M,), device=dev, dtype=torch.float32)
    lse = torch.empty((M,), device=dev, dtype=torch.float32)
    best1 = torch.empty((M,), device=dev, dtype=torch.float32)
    idx1 = torch.empty((M,), device=dev, dtype=torch.int64)
    best2 = torch.empty((M,), device=dev, dtype=torch.float32)
    idx2 = torch.empty((M,), device=dev, dtype=torch.int64)
    _r117_splitv_reduce_kernel[(triton.cdiv(M, 128),)](
        part_m, part_s, part_vt, part_b1, part_i1, part_b2, part_i2,
        ce, lse, best1, idx1, best2, idx2,
        M, N_SPLITS=N_SPLITS, BLOCK_M=128, num_warps=4,
    )
    if perm_v is not None:
        idx1 = perm_v.index_select(0, idx1)
        idx2 = perm_v.index_select(0, idx2)
    return ce, lse, best1, idx1, best2, idx2


class _R117FastTop2LSEPMDFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_pmd,
        ter_ids,
        w_ter,
        rbias,
        shared_dh_box: Optional[Dict[int, torch.Tensor]] = None,
        tick_id: int = -1,
        pmd_box: Optional[Dict[int, torch.Tensor]] = None,
        top2_grad_box: Optional[Dict[int, tuple]] = None,
        ter_version: int = -1,
    ):
        ctx.set_materialize_grads(False)
        h_real = pmd_box[tick_id] if (pmd_box is not None and tick_id >= 0) else h_pmd
        PD, M = h_real.shape
        V, K_SLOTS = ter_ids.shape
        dev = h_real.device
        out_dt = h_real.dtype
        dummy_tgt = torch.zeros((M,), device=dev, dtype=torch.int64)
        _, lse, best1, idx1, best2, idx2 = _run_r117_splitv_k8_fwd(
            h_real, ter_ids.contiguous(), w_ter.contiguous(), rbias.contiguous(), dummy_tgt,
            ter_version=int(ter_version),
        )
        ar_m = torch.arange(M, device=dev, dtype=torch.int64).unsqueeze(1).expand(M, K_SLOTS)
        aks1 = h_real[ter_ids[idx1], ar_m].contiguous()
        aks2 = h_real[ter_ids[idx2], ar_m].contiguous()
        ctx.save_for_backward(ter_ids, w_ter, idx1, idx2, aks1, aks2)
        ctx.meta = (PD, M, V, K_SLOTS, out_dt, rbias.dtype)
        ctx.shared_dh_box = shared_dh_box
        ctx.tick_id = tick_id
        ctx.top2_grad_box = top2_grad_box
        ctx.mark_non_differentiable(lse)
        return lse, best1, best2

    @staticmethod
    def backward(ctx, _dlse, db1, db2):
        PD, M, V, K_SLOTS, out_dt, rb_dt = ctx.meta
        ter_ids, w_ter, idx1, idx2, aks1, aks2 = ctx.saved_tensors
        dev = ter_ids.device
        db1_f = (db1.float() if db1 is not None else torch.zeros((M,), device=dev, dtype=torch.float32)).contiguous()
        db2_f = (db2.float() if db2 is not None else torch.zeros((M,), device=dev, dtype=torch.float32)).contiguous()

        if ctx.top2_grad_box is not None and ctx.tick_id >= 0:
            # V8 Zero-Write-dH Sparse Top-2 SafeRMSNorm Backward: stash 0.5 MB sparse descriptors!
            ctx.top2_grad_box[ctx.tick_id] = (idx1, idx2, db1_f, db2_f, ter_ids.contiguous(), w_ter.contiguous())
            dh_ret = torch.zeros((1,), device=dev, dtype=torch.float32)
        else:
            target_dh = ctx.shared_dh_box.pop(ctx.tick_id, None) if (ctx.shared_dh_box is not None and ctx.tick_id >= 0) else None
            if target_dh is not None:
                _r117_top2_scatter_dh_pmd_kernel[(triton.cdiv(M, 128),)](
                    idx1, db1_f, idx2, db2_f, ter_ids.contiguous(), w_ter.contiguous(),
                    target_dh, M, K_SLOTS=K_SLOTS, BLOCK_M=128, num_warps=4,
                )
                dh_ret = None
            else:
                dh_pmd = torch.zeros((PD, M), device=dev, dtype=out_dt)
                _r117_top2_scatter_dh_pmd_kernel[(triton.cdiv(M, 128),)](
                    idx1, db1_f, idx2, db2_f, ter_ids.contiguous(), w_ter.contiguous(),
                    dh_pmd, M, K_SLOTS=K_SLOTS, BLOCK_M=128, num_warps=4,
                )
                dh_ret = dh_pmd

        drbias, dw_ter = _atomic_free_top2_reduce(idx1, idx2, db1_f, db2_f, aks1, aks2, V)
        return dh_ret, None, dw_ter.to(w_ter.dtype), drbias.to(rb_dt), None, None, None, None, None


class _R117CutCEPMDFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_pmd, ter_ids, w_ter, rbias, tgt, ter_version, v_chunk_size=8192, softcap: float = 0.0):
        ctx.set_materialize_grads(False)
        PD, M = h_pmd.shape
        V, K_SLOTS = ter_ids.shape
        out_dt = h_pmd.dtype
        ce, lse, best1, idx1, best2, idx2 = _run_r117_splitv_k8_fwd(
            h_pmd, ter_ids.contiguous(), w_ter.contiguous(), rbias.contiguous(), tgt.contiguous(),
            softcap=float(softcap), ter_version=int(ter_version),
        )
        ctx.save_for_backward(h_pmd, ter_ids, w_ter, rbias, tgt, lse, idx1, idx2)
        ctx.meta = (PD, M, V, K_SLOTS, v_chunk_size, out_dt, ter_version, float(softcap))
        return ce, best1, best2

    @staticmethod
    def backward(ctx, dce, db1, db2):
        PD, M, V, K_SLOTS, v_chunk_size, out_dt, ter_version, softcap = ctx.meta
        h_pmd, ter_ids, w_ter, rbias, tgt, lse, idx1, idx2 = ctx.saved_tensors
        dev = h_pmd.device
        dce_f = (dce.float() if dce is not None else torch.zeros((M,), device=dev, dtype=torch.float32)).contiguous()
        db1_f = (db1.float() if db1 is not None else torch.zeros((M,), device=dev, dtype=torch.float32)).contiguous()
        db2_f = (db2.float() if db2 is not None else torch.zeros((M,), device=dev, dtype=torch.float32)).contiguous()

        dh_pmd = torch.zeros((PD, M), device=dev, dtype=out_dt)
        dw_ter = torch.zeros_like(w_ter, dtype=torch.float32)
        drbias = torch.zeros((V,), device=dev, dtype=torch.float32)
        # Fit dv_vm within ~128 MiB so V=24576, M=2048 (BF16) executes in 1 single CSR pass
        # (avoids redundant h_pmd reads & dh_pmd read-modify-writes across chunks).
        elem_bytes = 2 if out_dt in (torch.float16, torch.bfloat16) else 4
        max_vc_mem = max(v_chunk_size, (128 * 1024 * 1024) // max(M * elem_bytes, 1))
        eff_v_chunk = min(V, max(v_chunk_size, (max_vc_mem // 1024) * 1024)) if V > v_chunk_size else v_chunk_size
        chunks_csr = _get_pure_k_territory_csr(ter_ids, ter_version, PD, eff_v_chunk)
        use_sc = float(softcap) > 0.0
        sc_val = float(softcap) if use_sc else 1.0

        bwd_bm = 1024 if M >= 1024 else (512 if M >= 512 else (256 if M >= 256 else 128))
        bwd_nw = 2 if bwd_bm >= 512 else 4
        n_m_tiles = triton.cdiv(M, bwd_bm)
        vm_bm = 128 if M >= 256 else 64
        vm_bv = 16 if M >= 256 else 32
        vm_gm = 1 if M >= 256 else 4
        n_m_vm = triton.cdiv(M, vm_bm)
        ter_i32 = _get_ter_ids_i32(ter_ids, ter_version=int(ter_version))
        stride_h_m = int(h_pmd.stride(0))
        for ci, v0 in enumerate(range(0, V, eff_v_chunk)):
            v1 = min(V, v0 + eff_v_chunk)
            vc = v1 - v0
            n_v_vm = triton.cdiv(vc, vm_bv)
            wt_c = w_ter[v0:v1].contiguous()
            dv_vm = torch.empty((vc, M), device=dev, dtype=out_dt)
            drbias_part = torch.empty((n_m_vm, vc), device=dev, dtype=torch.float32)
            _r117_cut_ce_k8_bwd_vm_kernel[(n_m_vm * n_v_vm,)](
                h_pmd, ter_i32[v0:v1].contiguous(), wt_c, rbias[v0:v1].contiguous(),
                lse, dce_f, db1_f, db2_f, tgt, idx1, idx2,
                dv_vm, drbias_part,
                M, vc, v0, sc_val, stride_h_m, USE_SOFTCAP=use_sc, K_SLOTS=K_SLOTS,
                BLOCK_M=vm_bm, BLOCK_V=vm_bv, PARTIAL_DRBIAS=True, GROUP_M=vm_gm, num_warps=4,
            )
            drbias[v0:v1].copy_(drbias_part.sum(dim=0))
            del drbias_part
            u_cols, c_ptr, v_rel_s, slot_s = chunks_csr[ci]
            if u_cols.numel() > 0:
                if n_m_tiles == 1:
                    _r117_csr_ter_bwd_coalesced_kernel[(u_cols.numel(), 1)](
                        dv_vm, h_pmd, wt_c, u_cols, c_ptr, v_rel_s, slot_s,
                        dh_pmd, dw_ter[v0:v1], M, vc, u_cols.numel(), stride_h_m,
                        K_SLOTS=K_SLOTS, BLOCK_M=bwd_bm, ACCUM_DH=(ci > 0), num_warps=bwd_nw,
                    )
                else:
                    dw_part = torch.empty((n_m_tiles, vc, K_SLOTS), device=dev, dtype=torch.float32)
                    _r117_csr_ter_bwd_coalesced_kernel[(u_cols.numel(), n_m_tiles)](
                        dv_vm, h_pmd, wt_c, u_cols, c_ptr, v_rel_s, slot_s,
                        dh_pmd, dw_part, M, vc, u_cols.numel(), stride_h_m,
                        K_SLOTS=K_SLOTS, BLOCK_M=bwd_bm, ACCUM_DH=(ci > 0), num_warps=bwd_nw,
                    )
                    dw_ter[v0:v1].copy_(dw_part.sum(dim=0))
                    del dw_part
            del dv_vm

        return dh_pmd, None, dw_ter.to(w_ter.dtype), drbias.to(rbias.dtype), None, None, None, None


