r"""Pillars 3A, 3B & 4: Fused Bg+L0 Init, Axon/L0 Norm & Multi-Tick Weighted Sum (`weave/kernels/precortical_norm.py`)."""

from __future__ import annotations

from typing import Dict, Optional

import torch

from weave.kernels.common import (
    HAS_TRITON,
    _is_pre_ampere,
    tl,
    triton,
)


# ==============================================================================
# PILLAR 3A: Fused `Bg + L0` Init directly in `[P, M, d]`
# ==============================================================================
if HAS_TRITON:
    @triton.jit
    def _fused_bg_l0_init_fwd_kernel(
        bg_low_ptr, bg_high_ptr, l0_ptr, out_ptr,
        M_rows, W_l0: tl.constexpr, BG_R: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr,
        USE_IEEE: tl.constexpr = False,
    ):
        p = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        pid_d = tl.program_id(2).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        mm = offs_m < M_rows
        md = offs_d < D_COL

        res = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        for k0 in range(0, BG_R, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            mk = offs_k < BG_R
            bl = tl.load(bg_low_ptr + offs_m[:, None] * BG_R + offs_k[None, :], mask=mm[:, None] & mk[None, :], other=0.0)
            bh = tl.load(bg_high_ptr + (p * BG_R + offs_k[:, None]) * D_COL + offs_d[None, :], mask=mk[:, None] & md[None, :], other=0.0)
            res += tl.dot(bl, bh, input_precision="ieee") if USE_IEEE else tl.dot(bl, bh)
        h_off = (p * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :]
        if p < W_l0:
            res = res + tl.load(l0_ptr + h_off, mask=mm[:, None] & md[None, :], other=0.0).to(tl.float32)
        tl.store(out_ptr + h_off, res.to(out_ptr.dtype.element_ty), mask=mm[:, None] & md[None, :])

    @triton.jit
    def _fused_bg_bwd_dlow_kernel(
        dh_ptr, bg_high_ptr, dlow_part_ptr,
        P_cols, M_rows, P_CHUNK: tl.constexpr,
        BG_R: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr,
        USE_IEEE: tl.constexpr = False,
    ):
        pid_ps = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        pid_r = tl.program_id(2).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_k = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        mm = offs_m < M_rows
        mk = offs_k < BG_R
        p_start = pid_ps * P_CHUNK
        acc = tl.zeros([BLOCK_M, BLOCK_R], dtype=tl.float32)
        for dp_i in range(P_CHUNK):
            p = p_start + dp_i
            if p < P_cols:
                for d0 in range(0, D_COL, BLOCK_D):
                    offs_d = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                    md = offs_d < D_COL
                    dh_t = tl.load(dh_ptr + (p * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :], mask=mm[:, None] & md[None, :], other=0.0)
                    bh_T = tl.load(bg_high_ptr + (p * BG_R + offs_k[None, :]) * D_COL + offs_d[:, None], mask=md[:, None] & mk[None, :], other=0.0)
                    acc += tl.dot(dh_t, bh_T, input_precision="ieee") if USE_IEEE else tl.dot(dh_t, bh_T)
        tl.store(dlow_part_ptr + (pid_ps * M_rows + offs_m[:, None]) * BG_R + offs_k[None, :], acc, mask=mm[:, None] & mk[None, :])


def _next_pow2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def _select_bg_l0_fwd_tiles(R: int, d: int, use_ieee: bool, is_sm75: bool):
    """Select `(BLOCK_M, BLOCK_K, BLOCK_D, num_stages)` for `_fused_bg_l0_init_fwd_kernel`.
    - For `BG_R <= 128 and D_COL <= 128` (184M and smaller, BF16 Ampere/Blackwell): single-iteration fast path (`BLOCK_K=R`, `BLOCK_D=d`).
    - For `BG_R > 128 or D_COL > 128` (1B+): tiles `(64, 64, 128)` keeping shared memory `<= 49 KB < 101 KB`."""
    r_p2 = max(16, _next_pow2(R))
    d_p2 = max(16, _next_pow2(d))
    if use_ieee or is_sm75:
        return 32, min(r_p2, 32), min(d_p2, 64), 1
    if R <= 128 and d <= 128:
        return 64, r_p2, d_p2, 2
    return 64, min(r_p2, 64), min(d_p2, 128), 2


def _select_bg_l0_bwd_tiles(R: int, d: int, use_ieee: bool):
    """Select `(BLOCK_M, BLOCK_R, BLOCK_D, num_stages)` for `_fused_bg_bwd_dlow_kernel`."""
    r_p2 = max(16, _next_pow2(R))
    d_p2 = max(16, _next_pow2(d))
    if use_ieee:
        return 32, min(r_p2, 64), min(d_p2, 32), 1
    if R <= 128 and d <= 128:
        return 64, r_p2, d_p2, 2
    return 64, min(r_p2, 128), min(d_p2, 64), 2


class _TritonFusedBgL0InitFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bg_low: torch.Tensor, bg_high_P: torch.Tensor, l0: torch.Tensor) -> torch.Tensor:
        P, R, d = bg_high_P.shape
        M = bg_low.size(0)
        W = l0.size(0)
        bl_c = bg_low.contiguous()
        bh_c = bg_high_P.contiguous()
        l0_c = l0.contiguous()
        out = torch.empty((P, M, d), device=bl_c.device, dtype=bl_c.dtype)
        use_ieee = (bl_c.dtype == torch.float32)
        is_sm75 = _is_pre_ampere(bl_c.device)
        if is_sm75 and use_ieee and (R * d >= 16384):
            out = torch.matmul(bl_c, bh_c.permute(1, 0, 2).reshape(R, P * d)).view(M, P, d).permute(1, 0, 2).contiguous()
            out[:W].add_(l0_c)
        else:
            bm_bg, bk_bg, bd_bg, st_bg = _select_bg_l0_fwd_tiles(R, d, use_ieee, is_sm75)
            _fused_bg_l0_init_fwd_kernel[(P, triton.cdiv(M, bm_bg), triton.cdiv(d, bd_bg))](
                bl_c, bh_c, l0_c, out, M, W_l0=W, BG_R=R, D_COL=d,
                BLOCK_M=bm_bg, BLOCK_K=bk_bg, BLOCK_D=bd_bg,
                USE_IEEE=use_ieee, num_warps=4, num_stages=st_bg,
            )
        ctx.save_for_backward(bl_c, bh_c)
        ctx.meta = (P, M, R, d, W, use_ieee)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        bl_c, bh_c = ctx.saved_tensors
        P, M, R, d, W, use_ieee = ctx.meta
        go_c = grad_out.contiguous()
        dl0 = go_c[:W]
        dbh = torch.bmm(bl_c.t().unsqueeze(0).expand(P, R, M), go_c)
        is_sm75 = _is_pre_ampere(go_c.device)
        if is_sm75:
            dlow_acc = torch.zeros((M, R), device=go_c.device, dtype=torch.float32)
            for p0 in range(0, P, 40):
                p1 = min(P, p0 + 40)
                dlow_acc.add_(torch.bmm(go_c[p0:p1], bh_c[p0:p1].transpose(1, 2)).float().sum(dim=0))
            return dlow_acc.to(dtype=bl_c.dtype), dbh, dl0
        P_CHUNK = 16
        n_ps = triton.cdiv(P, P_CHUNK)
        dlow_part = torch.empty((n_ps, M, R), device=go_c.device, dtype=torch.float32)
        bm_bg, br_bg, bd_bg, st_bg = _select_bg_l0_bwd_tiles(R, d, use_ieee)
        _fused_bg_bwd_dlow_kernel[(n_ps, triton.cdiv(M, bm_bg), triton.cdiv(R, br_bg))](
            go_c, bh_c, dlow_part, P, M, P_CHUNK=P_CHUNK, BG_R=R, D_COL=d,
            BLOCK_M=bm_bg, BLOCK_R=br_bg, BLOCK_D=bd_bg,
            USE_IEEE=use_ieee, num_warps=4, num_stages=st_bg,
        )
        return dlow_part.sum(dim=0).to(dtype=bl_c.dtype), dbh, dl0


# ==============================================================================
# PILLAR 3B: Zero-Add `dist_feat` + Fused `Axon + L0 + SafeRMSNorm`
# ==============================================================================
class _TritonZeroAddDistFeatFn(torch.autograd.Function):
    """Computes `dist_feat = bmm(h_sub, col_align).view(D, P_d, M, d_ca).mean(1).permute(1, 0, 2).reshape(M, D*d_ca)`.
    In backward, uses `dh_sub_box[tick]` with `baddbmm_` to fuse `dh_sub += ddist_3d @ col_align.T` IN-PLACE,
    eliminating 4x `671 MB` temporary buffers AND 4x `671 MB` autograd `aten::add_`!"""

    @staticmethod
    def forward(ctx, h_sub: torch.Tensor, col_align: torch.Tensor, D: int, P_d: int, dh_sub_box: Optional[Dict[int, torch.Tensor]], tick_id: int):
        P, M, d = h_sub.shape
        d_ca = int(col_align.size(-1))
        out_3d = torch.bmm(h_sub, col_align)  # [P, M, d_ca]
        dist_feat = out_3d.view(D, P_d, M, d_ca).mean(dim=1).permute(1, 0, 2).reshape(M, D * d_ca)
        ctx.save_for_backward(h_sub, col_align)
        ctx.meta = (P, M, d, d_ca, D, P_d)
        ctx.dh_sub_box = dh_sub_box
        ctx.tick_id = tick_id
        return dist_feat

    @staticmethod
    def backward(ctx, ddist_feat: torch.Tensor):
        h_sub, col_align = ctx.saved_tensors
        P, M, d, d_ca, D, P_d = ctx.meta
        # Expand mean gradient [M, D, d_ca] -> [P, M, d_ca]
        dd = (ddist_feat.view(M, D, d_ca).permute(1, 0, 2).unsqueeze(1) * (1.0 / float(P_d))).expand(D, P_d, M, d_ca).reshape(P, M, d_ca).contiguous()
        dcol_align = torch.bmm(h_sub.transpose(1, 2), dd)
        if ctx.dh_sub_box is not None and ctx.tick_id >= 0:
            existing = ctx.dh_sub_box.get(ctx.tick_id, None)
            if existing is not None:
                # Fused cuBLAS in-place accumulate: ZERO 671 MB alloc, ZERO aten::add_!
                existing.baddbmm_(dd, col_align.transpose(1, 2))
                return None, dcol_align, None, None, None, None
            dh = torch.bmm(dd, col_align.transpose(1, 2))
            ctx.dh_sub_box[ctx.tick_id] = dh
            return dh, dcol_align, None, None, None, None
        dh = torch.bmm(dd, col_align.transpose(1, 2))
        return dh, dcol_align, None, None, None, None


if HAS_TRITON:
    @triton.jit
    def _fused_axon_l0_norm_fwd_kernel(
        h_ptr, p_ptr, axon_ptr, l0_ptr, nw_ptr,
        h_pre_ptr, hn_ptr, rstd_ptr, gain_ptr,
        M_rows, W_l0: tl.constexpr, D_SYM: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, USE_IEEE: tl.constexpr = False,
        L0_IS_MWD: tl.constexpr = False, GROUP_P: tl.constexpr = 1,
    ):
        pid_0 = tl.program_id(0).to(tl.int64)
        pid_1 = tl.program_id(1).to(tl.int64)
        EFF_GROUP_P: tl.constexpr = 32 if (GROUP_P > 1 and D_COL >= 256 and not USE_IEEE) else GROUP_P
        if EFF_GROUP_P > 1:
            num_p = tl.num_programs(0).to(tl.int64)
            num_m = tl.num_programs(1).to(tl.int64)
            pid_flat = pid_1 * num_p + pid_0
            num_in_grp = EFF_GROUP_P * num_m
            grp_id = pid_flat // num_in_grp
            first_p = grp_id * EFF_GROUP_P
            gsz_p = tl.minimum(num_p - first_p, EFF_GROUP_P)
            local_id = pid_flat - grp_id * num_in_grp
            p = first_p + (local_id % gsz_p)
            pid_m = local_id // gsz_p
        else:
            p = pid_0
            pid_m = pid_1
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D_COL)
        mm = offs_m < M_rows

        K_STEP: tl.constexpr = 32 if (D_COL >= 256 and BLOCK_K >= 64 and not USE_IEEE) else BLOCK_K
        LOOP_STAGES: tl.constexpr = 1 if USE_IEEE else (3 if (D_COL >= 256 and BLOCK_M >= 64 and K_STEP <= 32) else 2)
        p_base = p_ptr + offs_m[:, None].to(tl.int64) * D_SYM
        ax_base = axon_ptr + p * (D_SYM * D_COL)
        acc = tl.zeros([BLOCK_M, D_COL], dtype=tl.float32)
        for k0 in tl.range(0, D_SYM, K_STEP, num_stages=LOOP_STAGES):
            offs_k = k0 + tl.arange(0, K_STEP)
            if D_SYM % K_STEP == 0:
                p_tile = tl.load(p_base + offs_k[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_last")
                a_tile = tl.load(ax_base + offs_k[:, None] * D_COL + offs_d[None, :])
            else:
                mk = offs_k < D_SYM
                p_tile = tl.load(p_base + offs_k[None, :], mask=mm[:, None] & mk[None, :], other=0.0, eviction_policy="evict_last")
                a_tile = tl.load(ax_base + offs_k[:, None] * D_COL + offs_d[None, :], mask=mk[:, None], other=0.0)
            acc += tl.dot(p_tile, a_tile, input_precision="ieee") if USE_IEEE else tl.dot(p_tile, a_tile)

        gain = tl.load(gain_ptr).to(tl.float32)
        h_off = (p * M_rows.to(tl.int64) + offs_m[:, None].to(tl.int64)) * D_COL + offs_d[None, :]
        hv = tl.load(h_ptr + h_off, mask=mm[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        res = hv + gain * acc
        if p < W_l0:
            if L0_IS_MWD:
                l0_off = (offs_m[:, None].to(tl.int64) * W_l0 + p) * D_COL + offs_d[None, :]
            else:
                l0_off = h_off
            res = res + tl.load(l0_ptr + l0_off, mask=mm[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)

        tl.store(h_pre_ptr + h_off, res.to(h_pre_ptr.dtype.element_ty), mask=mm[:, None], eviction_policy="evict_first")

        ms = tl.sum(res * res, axis=1) / D_COL
        rstd = tl.rsqrt(0.05 + ms)
        tl.store(rstd_ptr + p * M_rows.to(tl.int64) + offs_m, rstd, mask=mm)
        nw = tl.load(nw_ptr + p * D_COL + offs_d, eviction_policy="evict_last").to(tl.float32)
        hn_val = (res * rstd[:, None]) * nw[None, :]
        tl.store(hn_ptr + h_off, hn_val.to(hn_ptr.dtype.element_ty), mask=mm[:, None], eviction_policy="evict_first")

    @triton.jit
    def _fused_add_l0_norm_fwd_kernel(
        h_ptr, acc_ptr, l0_ptr, nw_ptr,
        h_pre_ptr, hn_ptr, rstd_ptr, gain_ptr,
        M_rows, W_l0: tl.constexpr, D_COL: tl.constexpr, BLOCK_M: tl.constexpr,
        L0_IS_MWD: tl.constexpr = False,
    ):
        """SM75 Turing fast path: fuses `h + gain*acc + l0 -> SafeRMSNorm` after cuBLAS `bmm(p, axon_P)`."""
        p = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        mm = offs_m < M_rows
        h_off = (p * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :]
        gain = tl.load(gain_ptr).to(tl.float32)
        hv = tl.load(h_ptr + h_off, mask=mm[:, None], other=0.0).to(tl.float32)
        av = tl.load(acc_ptr + h_off, mask=mm[:, None], other=0.0).to(tl.float32)
        res = hv + gain * av
        if p < W_l0:
            if L0_IS_MWD:
                l0_off = (offs_m[:, None] * W_l0 + p) * D_COL + offs_d[None, :]
            else:
                l0_off = h_off
            res = res + tl.load(l0_ptr + l0_off, mask=mm[:, None], other=0.0).to(tl.float32)
        tl.store(h_pre_ptr + h_off, res.to(h_pre_ptr.dtype.element_ty), mask=mm[:, None])
        ms = tl.sum(res * res, axis=1) / D_COL
        rstd = tl.rsqrt(0.05 + ms)
        tl.store(rstd_ptr + p * M_rows + offs_m, rstd, mask=mm)
        nw = tl.load(nw_ptr + p * D_COL + offs_d).to(tl.float32)
        hn_val = (res * rstd[:, None]) * nw[None, :]
        tl.store(hn_ptr + h_off, hn_val.to(hn_ptr.dtype.element_ty), mask=mm[:, None])

    @triton.jit
    def _fused_norm_add_bwd_kernel(
        h_pre_ptr, nw_ptr, rstd_ptr, dh_pre_in_ptr, dhn_in_ptr,
        dh_tot_ptr, dnw_part_ptr,
        M_rows, n_m_tiles, D_COL: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        p = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        mm = offs_m < M_rows

        h_off = (p * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :]
        dy = tl.load(dhn_in_ptr + h_off, mask=mm[:, None], other=0.0).to(tl.float32)
        dh_in = tl.load(dh_pre_in_ptr + h_off, mask=mm[:, None], other=0.0).to(tl.float32)
        need_norm = mm & (tl.max(tl.abs(dy), axis=1) > 0.0)
        if tl.max(need_norm.to(tl.int32), axis=0) == 0:
            tl.store(dnw_part_ptr + (p * n_m_tiles + pid_m) * D_COL + offs_d, tl.zeros([D_COL], dtype=tl.float32))
            tl.store(dh_tot_ptr + h_off, dh_in.to(dh_tot_ptr.dtype.element_ty), mask=mm[:, None])
            return

        x = tl.load(h_pre_ptr + h_off, mask=need_norm[:, None], other=0.0).to(tl.float32)
        w = tl.load(nw_ptr + p * D_COL + offs_d).to(tl.float32)
        rstd = tl.load(rstd_ptr + p * M_rows + offs_m, mask=need_norm, other=0.0).to(tl.float32)

        dnw_t = tl.sum(dy * (x * rstd[:, None]), axis=0)
        tl.store(dnw_part_ptr + (p * n_m_tiles + pid_m) * D_COL + offs_d, dnw_t)

        dyw = dy * w[None, :]
        dot = tl.sum(dyw * x, axis=1)
        coeff = (rstd * rstd * rstd / D_COL) * dot
        dx = dh_in + dyw * rstd[:, None] - x * coeff[:, None]
        tl.store(dh_tot_ptr + h_off, dx.to(dh_tot_ptr.dtype.element_ty), mask=mm[:, None])

    @triton.jit
    def _fused_axon_bwd_dp_kernel(
        dh_ptr, axon_ptr, dp_part_ptr, gain_ptr,
        P_cols, M_rows, P_CHUNK: tl.constexpr,
        D_SYM: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr = 64, USE_IEEE: tl.constexpr = False,
    ):
        n_ps = tl.num_programs(0).to(tl.int64)
        n_m = tl.num_programs(1).to(tl.int64)
        n_k = tl.num_programs(2).to(tl.int64)
        p0 = tl.program_id(0).to(tl.int64)
        p1 = tl.program_id(1).to(tl.int64)
        p2 = tl.program_id(2).to(tl.int64)
        pid_flat = (p2 * n_m + p1) * n_ps + p0
        mk_sz = n_m * n_k
        pid_ps = pid_flat // mk_sz
        rem = pid_flat - pid_ps * mk_sz
        GROUP_M: tl.constexpr = 16
        grp_sz = GROUP_M * n_k
        grp_id = rem // grp_sz
        first_m = grp_id * GROUP_M
        gm = tl.minimum(n_m - first_m, GROUP_M)
        loc = rem - grp_id * grp_sz
        pid_m = first_m + (loc % gm)
        pid_k = loc // gm

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mm = offs_m < M_rows
        K2: tl.constexpr = 2 * BLOCK_K
        offs_k = pid_k * K2 + tl.arange(0, K2)
        mk = offs_k < D_SYM

        p_start = pid_ps * P_CHUNK
        n_p_cur = tl.minimum(P_CHUNK, P_cols - p_start)
        N_D: tl.constexpr = (D_COL + BLOCK_D - 1) // BLOCK_D
        total_iters = n_p_cur * N_D
        LOOP_STAGES: tl.constexpr = 1 if USE_IEEE else (3 if (D_COL >= 256 and BLOCK_D <= 64 and BLOCK_K <= 64 and BLOCK_M <= 64) else 2)

        dh_stride_p = M_rows.to(tl.int64) * D_COL
        ax_stride_p = D_SYM * D_COL
        dh_base = dh_ptr + p_start * dh_stride_p + offs_m[:, None].to(tl.int64) * D_COL
        ax_base = axon_ptr + p_start * ax_stride_p + offs_k[:, None].to(tl.int64) * D_COL

        acc = tl.zeros([BLOCK_M, K2], dtype=tl.float32)
        for it in tl.range(0, total_iters, num_stages=LOOP_STAGES):
            dp_i = it // N_D
            d_idx = it - dp_i * N_D
            offs_d = d_idx * BLOCK_D + tl.arange(0, BLOCK_D)
            if D_COL % BLOCK_D == 0:
                dh_tile = tl.load(dh_base + dp_i * dh_stride_p + offs_d[None, :], mask=mm[:, None], other=0.0)
                if D_SYM % K2 == 0:
                    a_tile = tl.load(ax_base + dp_i * ax_stride_p + offs_d[None, :])
                else:
                    a_tile = tl.load(ax_base + dp_i * ax_stride_p + offs_d[None, :], mask=mk[:, None], other=0.0)
            else:
                md = offs_d < D_COL
                dh_tile = tl.load(dh_base + dp_i * dh_stride_p + offs_d[None, :], mask=mm[:, None] & md[None, :], other=0.0)
                a_tile = tl.load(ax_base + dp_i * ax_stride_p + offs_d[None, :], mask=mk[:, None] & md[None, :], other=0.0)
            acc += tl.dot(dh_tile, tl.trans(a_tile), input_precision="ieee") if USE_IEEE else tl.dot(dh_tile, tl.trans(a_tile))

        gain = tl.load(gain_ptr).to(tl.float32)
        out_ptr = dp_part_ptr + (pid_ps * M_rows.to(tl.int64) + offs_m[:, None].to(tl.int64)) * D_SYM + offs_k[None, :]
        tl.store(out_ptr, gain * acc, mask=mm[:, None] & mk[None, :], eviction_policy="evict_first")


class _TritonFusedAxonL0NormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_sub, p_sub_dt, axon_P, axon_g, l0_re, norm_w, dh_sub_box: Optional[Dict[int, torch.Tensor]] = None, tick_id: int = -1):
        P, M, d = h_sub.shape
        D_sym = p_sub_dt.size(1)
        W = l0_re.size(0)
        h_c = h_sub.contiguous()
        p_c = p_sub_dt.contiguous()
        ax_c = axon_P.contiguous()
        g_c = axon_g.float().contiguous()
        l0_c = l0_re.contiguous()
        nw_c = norm_w.float().contiguous()

        h_pre = torch.empty_like(h_c)
        hn = torch.empty_like(h_c)
        rstd = torch.empty((P, M), device=h_c.device, dtype=torch.float32)
        use_ieee = (h_c.dtype == torch.float32)
        is_sm75 = _is_pre_ampere(h_c.device)
        BLOCK_M = 32 if (use_ieee or is_sm75 or d >= 256) else 64
        BLOCK_K = 32 if (is_sm75 or d >= 256) else (64 if (D_sym % 64 == 0) else 32)
        st_ax = 1 if (use_ieee or is_sm75) else 2
        nw_ax = 8 if BLOCK_M >= 64 else 4
        grp_p = 8 if (not is_sm75 and P >= 32) else 1
        _fused_axon_l0_norm_fwd_kernel[(P, triton.cdiv(M, BLOCK_M))](
            h_c, p_c, ax_c, l0_c, nw_c, h_pre, hn, rstd, g_c,
            M, W_l0=W, D_SYM=D_sym, D_COL=d, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, USE_IEEE=use_ieee,
            GROUP_P=grp_p, num_warps=nw_ax, num_stages=st_ax,
        )
        ctx.save_for_backward(h_pre, p_c, ax_c, g_c, nw_c, rstd)
        ctx.meta = (P, M, d, W, D_sym, axon_g.dtype, norm_w.dtype, use_ieee)
        ctx.dh_sub_box = dh_sub_box
        ctx.tick_id = tick_id
        return h_pre, hn

    @staticmethod
    def backward(ctx, dh_pre_in, dhn_in):
        h_pre, p_c, ax_c, g_c, nw_c, rstd = ctx.saved_tensors
        P, M, d, W, D_sym, g_dt, nw_dt, use_ieee = ctx.meta
        BLOCK_M = 32 if d >= 256 else 64
        n_m_tiles = triton.cdiv(M, BLOCK_M)
        dh_tot = torch.empty_like(h_pre)
        dnw_part = torch.empty((P, n_m_tiles, d), device=h_pre.device, dtype=torch.float32)
        _fused_norm_add_bwd_kernel[(P, n_m_tiles)](
            h_pre, nw_c, rstd, dh_pre_in.contiguous(), dhn_in.contiguous(),
            dh_tot, dnw_part, M, n_m_tiles, D_COL=d, BLOCK_M=BLOCK_M, num_warps=4
        )
        dnw = dnw_part.sum(dim=1).to(dtype=nw_dt)
        dl0 = dh_tot[:W].clone()

        p_T_exp = p_c.t().unsqueeze(0).expand(P, D_sym, M)
        dax_unscaled = torch.bmm(p_T_exp, dh_tot)
        dgain = (dax_unscaled.float() * ax_c.float()).sum().to(dtype=g_dt)
        dax = dax_unscaled * g_c.to(dtype=dh_tot.dtype)

        is_sm75 = _is_pre_ampere(dh_tot.device)
        P_CHUNK = 16 if is_sm75 else (64 if (P >= 256 and M >= 2048) else (32 if (P >= 128 and M >= 1024) else 16))
        n_ps = triton.cdiv(P, P_CHUNK)
        dp_bm = 16 if (use_ieee or is_sm75) else BLOCK_M
        dp_bk = 32 if is_sm75 else (64 if (D_sym % 64 == 0) else 32)
        dp_bd = min(d, 128) if (d <= 128 and not use_ieee) else 64
        dp_stages = 1 if (use_ieee or is_sm75) else 2
        nw_dp = 8 if (not use_ieee and not is_sm75 and dp_bm >= 64) else 4
        dp_part = torch.empty((n_ps, M, D_sym), device=dh_tot.device, dtype=torch.float32)
        _fused_axon_bwd_dp_kernel[(n_ps, triton.cdiv(M, dp_bm), triton.cdiv(D_sym, 2 * dp_bk))](
            dh_tot, ax_c, dp_part, g_c,
            P, M, P_CHUNK=P_CHUNK, D_SYM=D_sym, D_COL=d,
            BLOCK_M=dp_bm, BLOCK_K=dp_bk, BLOCK_D=dp_bd, USE_IEEE=use_ieee, num_warps=nw_dp, num_stages=dp_stages,
        )
        dp = dp_part.sum(dim=0).to(dtype=p_c.dtype)

        # Register dh_tot into dh_sub_box[tick_id] so dist_feat.backward fuses via baddbmm_!
        if ctx.dh_sub_box is not None and ctx.tick_id >= 0:
            existing = ctx.dh_sub_box.get(ctx.tick_id, None)
            if existing is not None:
                existing.add_(dh_tot)
                return None, dp, dax, dgain, dl0, dnw, None, None
            ctx.dh_sub_box[ctx.tick_id] = dh_tot
            return dh_tot, dp, dax, dgain, dl0, dnw, None, None
        return dh_tot, dp, dax, dgain, dl0, dnw, None, None


# ==============================================================================
# PILLAR 4: SafeRMSNormToPMD (standalone for unit tests & skim) + Multi-Tick Wsum4
# ==============================================================================
if HAS_TRITON:
    @triton.jit
    def _safe_rms_norm_to_pmd_fwd_kernel(
        h_ptr, nw_ptr, out_pmd_ptr, rstd_ptr,
        M_rows, D_COL: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        p = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        mm = offs_m < M_rows

        h_off = (p * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :]
        x = tl.load(h_ptr + h_off, mask=mm[:, None], other=0.0).to(tl.float32)
        w = tl.load(nw_ptr + p * D_COL + offs_d).to(tl.float32)

        ms = tl.sum(x * x, axis=1) / D_COL
        rstd = tl.rsqrt(0.05 + ms)
        tl.store(rstd_ptr + p * M_rows + offs_m, rstd, mask=mm)

        y = (x * rstd[:, None]) * w[None, :]
        y_T = tl.trans(y)
        out_off = (p * D_COL + offs_d[:, None]) * M_rows + offs_m[None, :]
        tl.store(out_pmd_ptr + out_off, y_T.to(out_pmd_ptr.dtype.element_ty), mask=mm[None, :])

    @triton.jit
    def _safe_rms_norm_to_pmd_bwd_kernel(
        h_ptr, nw_ptr, rstd_ptr, dy_pmd_ptr,
        dh_ptr, dnw_part_ptr,
        M_rows, n_m_tiles, D_COL: tl.constexpr, BLOCK_M: tl.constexpr,
        ADD_INPLACE: tl.constexpr = False,
    ):
        p = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        mm = offs_m < M_rows

        dy_off = (p * D_COL + offs_d[:, None]) * M_rows + offs_m[None, :]
        dy_T = tl.load(dy_pmd_ptr + dy_off, mask=mm[None, :], other=0.0).to(tl.float32)
        dy = tl.trans(dy_T)

        h_off = (p * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :]
        x = tl.load(h_ptr + h_off, mask=mm[:, None], other=0.0).to(tl.float32)
        w = tl.load(nw_ptr + p * D_COL + offs_d).to(tl.float32)
        rstd = tl.load(rstd_ptr + p * M_rows + offs_m, mask=mm, other=0.0).to(tl.float32)

        dnw_t = tl.sum(dy * (x * rstd[:, None]), axis=0)
        tl.store(dnw_part_ptr + (p * n_m_tiles + pid_m) * D_COL + offs_d, dnw_t)

        dyw = dy * w[None, :]
        dot = tl.sum(dyw * x, axis=1)
        coeff = (rstd * rstd * rstd / D_COL) * dot
        dx = dyw * rstd[:, None] - x * coeff[:, None]
        if ADD_INPLACE:
            prev = tl.load(dh_ptr + h_off, mask=mm[:, None], other=0.0).to(tl.float32)
            dx = prev + dx
        tl.store(dh_ptr + h_off, dx.to(dh_ptr.dtype.element_ty), mask=mm[:, None])

    @triton.jit
    def _multi_tick_wsum4_fwd_kernel(
        h0_ptr, h1_ptr, h2_ptr, h3_ptr,
        ph0_ptr, ph1_ptr, ph2_ptr, ph3_ptr,
        out_ptr, PD_rows, M_cols,
        BLOCK_PD: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid_pd = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_pd = pid_pd * BLOCK_PD + tl.arange(0, BLOCK_PD).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mpd = offs_pd < PD_rows
        mm = offs_m < M_cols
        m2 = mpd[:, None] & mm[None, :]
        off = offs_pd[:, None] * M_cols + offs_m[None, :]

        p0 = tl.load(ph0_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
        p1 = tl.load(ph1_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
        p2 = tl.load(ph2_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
        p3 = tl.load(ph3_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]

        acc = p0 * tl.load(h0_ptr + off, mask=m2, other=0.0).to(tl.float32)
        acc += p1 * tl.load(h1_ptr + off, mask=m2, other=0.0).to(tl.float32)
        acc += p2 * tl.load(h2_ptr + off, mask=m2, other=0.0).to(tl.float32)
        acc += p3 * tl.load(h3_ptr + off, mask=m2, other=0.0).to(tl.float32)
        tl.store(out_ptr + off, acc.to(out_ptr.dtype.element_ty), mask=m2)

    @triton.jit
    def _multi_tick_wsum4_bwd_kernel(
        h0_ptr, h1_ptr, h2_ptr, h3_ptr,
        ph0_ptr, ph1_ptr, ph2_ptr, ph3_ptr,
        dout_ptr,
        dh0_ptr, dh1_ptr, dh2_ptr, dh3_ptr,
        dph0_part_ptr, dph1_part_ptr, dph2_part_ptr, dph3_part_ptr,
        PD_rows, M_cols,
        BLOCK_PD: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid_pd = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_pd = pid_pd * BLOCK_PD + tl.arange(0, BLOCK_PD).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mpd = offs_pd < PD_rows
        mm = offs_m < M_cols
        m2 = mpd[:, None] & mm[None, :]
        off = offs_pd[:, None] * M_cols + offs_m[None, :]

        g = tl.load(dout_ptr + off, mask=m2, other=0.0).to(tl.float32)
        p0 = tl.load(ph0_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
        p1 = tl.load(ph1_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
        p2 = tl.load(ph2_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
        p3 = tl.load(ph3_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]

        tl.store(dh0_ptr + off, (g * p0).to(dh0_ptr.dtype.element_ty), mask=m2)
        tl.store(dh1_ptr + off, (g * p1).to(dh1_ptr.dtype.element_ty), mask=m2)
        tl.store(dh2_ptr + off, (g * p2).to(dh2_ptr.dtype.element_ty), mask=m2)
        tl.store(dh3_ptr + off, (g * p3).to(dh3_ptr.dtype.element_ty), mask=m2)

        d0 = tl.sum(g * tl.load(h0_ptr + off, mask=m2, other=0.0).to(tl.float32), axis=0)
        d1 = tl.sum(g * tl.load(h1_ptr + off, mask=m2, other=0.0).to(tl.float32), axis=0)
        d2 = tl.sum(g * tl.load(h2_ptr + off, mask=m2, other=0.0).to(tl.float32), axis=0)
        d3 = tl.sum(g * tl.load(h3_ptr + off, mask=m2, other=0.0).to(tl.float32), axis=0)

        part_off = pid_pd * M_cols + offs_m
        tl.store(dph0_part_ptr + part_off, d0, mask=mm)
        tl.store(dph1_part_ptr + part_off, d1, mask=mm)
        tl.store(dph2_part_ptr + part_off, d2, mask=mm)
        tl.store(dph3_part_ptr + part_off, d3, mask=mm)

    @triton.jit
    def _wsum_upto8_dph_only_bwd_kernel(
        h0_ptr, h1_ptr, h2_ptr, h3_ptr, h4_ptr, h5_ptr, h6_ptr, h7_ptr,
        dout_ptr, dph_part_ptr,
        PD_rows, M_cols, stride_h_m, stride_dout_m,
        BLOCK_PD: tl.constexpr, BLOCK_M: tl.constexpr, N_CUR: tl.constexpr,
    ):
        """Generalized Zero-Write-dH Wsum-N Backward: computes `dph[0..N_CUR-1]` (`1 <= N_CUR <= 8`)
        from `(dout, h0..h_{N_CUR-1})` in a single pass over `dout` with ZERO `dh` allocations or HBM writes!"""
        pid_pd = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        n_pd_tiles = tl.num_programs(0).to(tl.int64)
        offs_pd = pid_pd * BLOCK_PD + tl.arange(0, BLOCK_PD).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mpd = offs_pd < PD_rows
        mm = offs_m < M_cols
        m2 = mpd[:, None] & mm[None, :]
        off_h = offs_pd[:, None] * stride_h_m + offs_m[None, :]
        off_dout = offs_pd[:, None] * stride_dout_m + offs_m[None, :]
        stride_slot = n_pd_tiles * M_cols
        part_off = pid_pd * M_cols + offs_m

        g = tl.load(dout_ptr + off_dout, mask=m2, other=0.0).to(tl.float32)
        d0 = tl.sum(g * tl.load(h0_ptr + off_h, mask=m2, other=0.0).to(tl.float32), axis=0)
        tl.store(dph_part_ptr + 0 * stride_slot + part_off, d0, mask=mm)
        if N_CUR >= 2:
            d1 = tl.sum(g * tl.load(h1_ptr + off_h, mask=m2, other=0.0).to(tl.float32), axis=0)
            tl.store(dph_part_ptr + 1 * stride_slot + part_off, d1, mask=mm)
        if N_CUR >= 3:
            d2 = tl.sum(g * tl.load(h2_ptr + off_h, mask=m2, other=0.0).to(tl.float32), axis=0)
            tl.store(dph_part_ptr + 2 * stride_slot + part_off, d2, mask=mm)
        if N_CUR >= 4:
            d3 = tl.sum(g * tl.load(h3_ptr + off_h, mask=m2, other=0.0).to(tl.float32), axis=0)
            tl.store(dph_part_ptr + 3 * stride_slot + part_off, d3, mask=mm)
        if N_CUR >= 5:
            d4 = tl.sum(g * tl.load(h4_ptr + off_h, mask=m2, other=0.0).to(tl.float32), axis=0)
            tl.store(dph_part_ptr + 4 * stride_slot + part_off, d4, mask=mm)
        if N_CUR >= 6:
            d5 = tl.sum(g * tl.load(h5_ptr + off_h, mask=m2, other=0.0).to(tl.float32), axis=0)
            tl.store(dph_part_ptr + 5 * stride_slot + part_off, d5, mask=mm)
        if N_CUR >= 7:
            d6 = tl.sum(g * tl.load(h6_ptr + off_h, mask=m2, other=0.0).to(tl.float32), axis=0)
            tl.store(dph_part_ptr + 6 * stride_slot + part_off, d6, mask=mm)
        if N_CUR >= 8:
            d7 = tl.sum(g * tl.load(h7_ptr + off_h, mask=m2, other=0.0).to(tl.float32), axis=0)
            tl.store(dph_part_ptr + 7 * stride_slot + part_off, d7, mask=mm)

    @triton.jit
    def _wsum_add_upto8_fwd_kernel(
        acc_fp32_ptr,
        h0_ptr, h1_ptr, h2_ptr, h3_ptr, h4_ptr, h5_ptr, h6_ptr, h7_ptr,
        ph_mat_ptr, PD_rows, M_cols, stride_acc_m, stride_h_m,
        BLOCK_PD: tl.constexpr, BLOCK_M: tl.constexpr, N_CUR: tl.constexpr,
    ):
        """Overflow helper for `T >= 10` (`N_PREV > 8`): accumulates additional up-to-8 tick states in exact FP32."""
        pid_pd = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_pd = pid_pd * BLOCK_PD + tl.arange(0, BLOCK_PD).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mpd = offs_pd < PD_rows
        mm = offs_m < M_cols
        m2 = mpd[:, None] & mm[None, :]
        off_acc = offs_pd[:, None] * stride_acc_m + offs_m[None, :]
        off_h = offs_pd[:, None] * stride_h_m + offs_m[None, :]

        acc = tl.load(acc_fp32_ptr + off_acc, mask=m2, other=0.0).to(tl.float32)
        p0 = tl.load(ph_mat_ptr + 0 * M_cols + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
        acc += p0 * tl.load(h0_ptr + off_h, mask=m2, other=0.0).to(tl.float32)
        if N_CUR >= 2:
            p1 = tl.load(ph_mat_ptr + 1 * M_cols + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
            acc += p1 * tl.load(h1_ptr + off_h, mask=m2, other=0.0).to(tl.float32)
        if N_CUR >= 3:
            p2 = tl.load(ph_mat_ptr + 2 * M_cols + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
            acc += p2 * tl.load(h2_ptr + off_h, mask=m2, other=0.0).to(tl.float32)
        if N_CUR >= 4:
            p3 = tl.load(ph_mat_ptr + 3 * M_cols + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
            acc += p3 * tl.load(h3_ptr + off_h, mask=m2, other=0.0).to(tl.float32)
        if N_CUR >= 5:
            p4 = tl.load(ph_mat_ptr + 4 * M_cols + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
            acc += p4 * tl.load(h4_ptr + off_h, mask=m2, other=0.0).to(tl.float32)
        if N_CUR >= 6:
            p5 = tl.load(ph_mat_ptr + 5 * M_cols + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
            acc += p5 * tl.load(h5_ptr + off_h, mask=m2, other=0.0).to(tl.float32)
        if N_CUR >= 7:
            p6 = tl.load(ph_mat_ptr + 6 * M_cols + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
            acc += p6 * tl.load(h6_ptr + off_h, mask=m2, other=0.0).to(tl.float32)
        if N_CUR >= 8:
            p7 = tl.load(ph_mat_ptr + 7 * M_cols + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
            acc += p7 * tl.load(h7_ptr + off_h, mask=m2, other=0.0).to(tl.float32)
        tl.store(acc_fp32_ptr + off_acc, acc, mask=m2)


class _TritonSafeRMSNormToPMDFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_sub: torch.Tensor, norm_w: torch.Tensor) -> torch.Tensor:
        P, M, d = h_sub.shape
        h_c = h_sub.contiguous()
        nw_c = norm_w.float().contiguous()
        out_pmd = torch.empty((P * d, M), device=h_c.device, dtype=h_c.dtype)
        rstd = torch.empty((P, M), device=h_c.device, dtype=torch.float32)
        BLOCK_M = 32 if d >= 256 else 64
        _safe_rms_norm_to_pmd_fwd_kernel[(P, triton.cdiv(M, BLOCK_M))](
            h_c, nw_c, out_pmd, rstd, M, D_COL=d, BLOCK_M=BLOCK_M, num_warps=4
        )
        ctx.save_for_backward(h_c, nw_c, rstd)
        ctx.meta = (P, M, d, BLOCK_M, norm_w.dtype)
        return out_pmd

    @staticmethod
    def backward(ctx, dy_pmd: torch.Tensor):
        h_c, nw_c, rstd = ctx.saved_tensors
        P, M, d, BLOCK_M, nw_dt = ctx.meta
        dy_c = dy_pmd.contiguous()
        n_m_tiles = triton.cdiv(M, BLOCK_M)
        dh = torch.empty_like(h_c)
        dnw_part = torch.empty((P, n_m_tiles, d), device=h_c.device, dtype=torch.float32)
        _safe_rms_norm_to_pmd_bwd_kernel[(P, n_m_tiles)](
            h_c, nw_c, rstd, dy_c, dh, dnw_part,
            M, n_m_tiles, D_COL=d, BLOCK_M=BLOCK_M, ADD_INPLACE=False, num_warps=4
        )
        return dh, dnw_part.sum(dim=1).to(dtype=nw_dt)


class _TritonMultiTickWeightedSum4PMDFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h0, h1, h2, h3, ph0, ph1, ph2, ph3, shared_dh_box: Optional[Dict[int, torch.Tensor]] = None):
        h0, h1, h2, h3 = h0.contiguous(), h1.contiguous(), h2.contiguous(), h3.contiguous()
        PD, M = h0.shape
        out = torch.empty_like(h0)
        BLOCK_PD, BLOCK_M = 64, 128
        _multi_tick_wsum4_fwd_kernel[(triton.cdiv(PD, BLOCK_PD), triton.cdiv(M, BLOCK_M))](
            h0, h1, h2, h3, ph0.float().contiguous(), ph1.float().contiguous(), ph2.float().contiguous(), ph3.float().contiguous(),
            out, PD, M, BLOCK_PD=BLOCK_PD, BLOCK_M=BLOCK_M, num_warps=8
        )
        ctx.save_for_backward(h0, h1, h2, h3, ph0.float().contiguous(), ph1.float().contiguous(), ph2.float().contiguous(), ph3.float().contiguous())
        ctx.meta = (PD, M, BLOCK_PD, BLOCK_M, ph0.dtype)
        ctx.shared_dh_box = shared_dh_box
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        h0, h1, h2, h3, ph0, ph1, ph2, ph3 = ctx.saved_tensors
        PD, M, BLOCK_PD, BLOCK_M, ph_dt = ctx.meta
        dout_c = dout.contiguous()
        n_pd = triton.cdiv(PD, BLOCK_PD)
        dh0 = torch.empty_like(h0)
        dh1 = torch.empty_like(h1)
        dh2 = torch.empty_like(h2)
        dh3 = torch.empty_like(h3)
        dph0_p = torch.empty((n_pd, M), device=h0.device, dtype=torch.float32)
        dph1_p = torch.empty((n_pd, M), device=h0.device, dtype=torch.float32)
        dph2_p = torch.empty((n_pd, M), device=h0.device, dtype=torch.float32)
        dph3_p = torch.empty((n_pd, M), device=h0.device, dtype=torch.float32)
        _multi_tick_wsum4_bwd_kernel[(n_pd, triton.cdiv(M, BLOCK_M))](
            h0, h1, h2, h3, ph0, ph1, ph2, ph3, dout_c,
            dh0, dh1, dh2, dh3, dph0_p, dph1_p, dph2_p, dph3_p,
            PD, M, BLOCK_PD=BLOCK_PD, BLOCK_M=BLOCK_M, num_warps=8
        )
        if ctx.shared_dh_box is not None:
            ctx.shared_dh_box[0] = dh0
            ctx.shared_dh_box[1] = dh1
            ctx.shared_dh_box[2] = dh2
        return (
            dh0, dh1, dh2, dh3,
            dph0_p.sum(dim=0).to(dtype=ph_dt),
            dph1_p.sum(dim=0).to(dtype=ph_dt),
            dph2_p.sum(dim=0).to(dtype=ph_dt),
            dph3_p.sum(dim=0).to(dtype=ph_dt),
            None,
        )


if HAS_TRITON:
    @triton.jit
    def _fused_axon_norm_transpose_fwd_kernel(
        X_ptr, OUT_ptr, NORM_ptr,
        P, D_COL, D_SYM,
        BLOCK_D: tl.constexpr, BLOCK_S: tl.constexpr,
    ):
        p = tl.program_id(0).to(tl.int64)
        dt_id = tl.program_id(1).to(tl.int64)
        d_offs = dt_id * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D_COL
        row_base = p * D_COL + d_offs

        sq_sum = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for s0 in range(0, D_SYM, BLOCK_S):
            s_offs = s0 + tl.arange(0, BLOCK_S)
            m_in = d_mask[:, None] & (s_offs[None, :] < D_SYM)
            x = tl.load(X_ptr + row_base[:, None] * D_SYM + s_offs[None, :], mask=m_in, other=0.0).to(tl.float32)
            sq_sum += tl.sum(x * x, axis=1)

        norm = tl.sqrt(sq_sum)
        tl.store(NORM_ptr + row_base, norm, mask=d_mask)
        denom = tl.maximum(norm, 1e-6)

        out_base = p * (D_SYM * D_COL)
        for s0 in range(0, D_SYM, BLOCK_S):
            s_offs = s0 + tl.arange(0, BLOCK_S)
            m_in = d_mask[:, None] & (s_offs[None, :] < D_SYM)
            x = tl.load(X_ptr + row_base[:, None] * D_SYM + s_offs[None, :], mask=m_in, other=0.0).to(tl.float32)
            y = (x / denom[:, None]).to(tl.bfloat16)
            m_out = (s_offs[:, None] < D_SYM) & d_mask[None, :]
            tl.store(OUT_ptr + out_base + s_offs[:, None] * D_COL + d_offs[None, :], tl.trans(y), mask=m_out)


    @triton.jit
    def _fused_axon_norm_transpose_bwd_kernel(
        DY_ptr, X_ptr, NORM_ptr, DX_ptr,
        P, D_COL, D_SYM,
        BLOCK_D: tl.constexpr, BLOCK_S: tl.constexpr,
    ):
        p = tl.program_id(0).to(tl.int64)
        dt_id = tl.program_id(1).to(tl.int64)
        d_offs = dt_id * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D_COL
        row_base = p * D_COL + d_offs

        norm = tl.load(NORM_ptr + row_base, mask=d_mask, other=1.0).to(tl.float32)
        inv_denom = 1.0 / tl.maximum(norm, 1e-6)

        dy_base = p * (D_SYM * D_COL)
        dot = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for s0 in range(0, D_SYM, BLOCK_S):
            s_offs = s0 + tl.arange(0, BLOCK_S)
            m_dy = (s_offs[:, None] < D_SYM) & d_mask[None, :]
            dy_T = tl.load(DY_ptr + dy_base + s_offs[:, None] * D_COL + d_offs[None, :], mask=m_dy, other=0.0).to(tl.float32)
            m_x = d_mask[:, None] & (s_offs[None, :] < D_SYM)
            x = tl.load(X_ptr + row_base[:, None] * D_SYM + s_offs[None, :], mask=m_x, other=0.0).to(tl.float32)
            dot += tl.sum(x * tl.trans(dy_T), axis=1)

        proj = tl.where(norm > 1e-6, dot * (inv_denom * inv_denom), 0.0)
        for s0 in range(0, D_SYM, BLOCK_S):
            s_offs = s0 + tl.arange(0, BLOCK_S)
            m_dy = (s_offs[:, None] < D_SYM) & d_mask[None, :]
            dy_T = tl.load(DY_ptr + dy_base + s_offs[:, None] * D_COL + d_offs[None, :], mask=m_dy, other=0.0).to(tl.float32)
            m_x = d_mask[:, None] & (s_offs[None, :] < D_SYM)
            x = tl.load(X_ptr + row_base[:, None] * D_SYM + s_offs[None, :], mask=m_x, other=0.0).to(tl.float32)
            dx = (tl.trans(dy_T) - x * proj[:, None]) * inv_denom[:, None]
            tl.store(DX_ptr + row_base[:, None] * D_SYM + s_offs[None, :], dx, mask=m_x)


    @triton.jit
    def _fused_axon_bwd_dgain_scale_kernel(
        DAX_U_ptr, AX_ptr, G_ptr, DAX_ACC_ptr, DGAIN_PART_ptr,
        N_TOT, CHUNK_SIZE: tl.constexpr, BLOCK_E: tl.constexpr, ACCUM: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        start = pid * CHUNK_SIZE
        end = tl.minimum(start + CHUNK_SIZE, N_TOT)
        g_bf16 = tl.load(G_ptr).to(tl.float32).to(tl.bfloat16).to(tl.float32)
        acc_dg = 0.0
        off = start
        while off < end:
            idx = off + tl.arange(0, BLOCK_E)
            m = idx < end
            du = tl.load(DAX_U_ptr + idx, mask=m, other=0.0).to(tl.float32)
            ax = tl.load(AX_ptr + idx, mask=m, other=0.0).to(tl.float32)
            acc_dg += tl.sum(du * ax, axis=0)
            scaled = (du * g_bf16).to(tl.bfloat16)
            if ACCUM:
                prev = tl.load(DAX_ACC_ptr + idx, mask=m, other=0.0).to(tl.float32)
                tl.store(DAX_ACC_ptr + idx, (prev + scaled.to(tl.float32)).to(tl.bfloat16), mask=m)
            else:
                tl.store(DAX_U_ptr + idx, scaled, mask=m)
            off += BLOCK_E
        tl.store(DGAIN_PART_ptr + pid, acc_dg)


class _TritonAxonPrepFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, cort_axon_coord: torch.Tensor, P: int, d: int, D_sym: int):
        x_c = cort_axon_coord.contiguous()
        out = torch.empty((P, D_sym, d), device=x_c.device, dtype=torch.bfloat16)
        norm = torch.empty((P * d,), device=x_c.device, dtype=torch.float32)
        BLOCK_D, BLOCK_S = 32, 64
        _fused_axon_norm_transpose_fwd_kernel[(P, triton.cdiv(d, BLOCK_D))](
            x_c, out, norm, P, d, D_sym,
            BLOCK_D=BLOCK_D, BLOCK_S=BLOCK_S, num_warps=4,
        )
        ctx.save_for_backward(x_c, norm)
        ctx.meta = (P, d, D_sym, cort_axon_coord.dtype)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, norm = ctx.saved_tensors
        P, d, D_sym, in_dt = ctx.meta
        dy_c = grad_out.contiguous()
        dx = torch.empty((P * d, D_sym), device=x_c.device, dtype=torch.float32)
        BLOCK_D, BLOCK_S = 32, 64
        _fused_axon_norm_transpose_bwd_kernel[(P, triton.cdiv(d, BLOCK_D))](
            dy_c, x_c, norm, dx, P, d, D_sym,
            BLOCK_D=BLOCK_D, BLOCK_S=BLOCK_S, num_warps=4,
        )
        if dx.dtype != in_dt:
            dx = dx.to(dtype=in_dt)
        return dx, None, None, None


def fused_axon_bwd_dgain_scale(
    dax_unscaled: torch.Tensor,
    ax_c: torch.Tensor,
    g_c: torch.Tensor,
    g_dt: torch.dtype,
    dax_acc: Optional[torch.Tensor] = None,
):
    """Fused deterministic dgain reduction + in-place dax scaling (and optional cross-tick BF16 accumulation)."""
    n_tot = dax_unscaled.numel()
    chunk_size = 65536
    block_e = 2048
    n_blocks = triton.cdiv(n_tot, chunk_size)
    dgain_part = torch.empty((n_blocks,), device=dax_unscaled.device, dtype=torch.float32)
    accum = dax_acc is not None
    acc_buf = dax_acc if accum else dax_unscaled
    _fused_axon_bwd_dgain_scale_kernel[(n_blocks,)](
        dax_unscaled, ax_c, g_c, acc_buf, dgain_part,
        n_tot, CHUNK_SIZE=chunk_size, BLOCK_E=block_e, ACCUM=accum, num_warps=8,
    )
    dgain = dgain_part.sum().to(dtype=g_dt)
    return dgain, acc_buf



