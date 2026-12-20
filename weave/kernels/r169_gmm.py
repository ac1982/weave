"""SM120 packed BF16 GEMMs for the manually differentiated R148 tick.

Use contiguous, unpadded inputs and the existing inclusive end offsets.
Triton owns a full output tile per CTA, with monotonic, FP32-accumulated
reduction and no atomics. No implicit autograd support.
"""
import torch
import triton
import triton.language as tl


def eligible(x, b, offsets, out, chunks):
    if not x.is_cuda or torch.cuda.get_device_capability(x.device) != (12, 0):
        return False
    # Validated Gen 2 GRU and allometric FFN only (legacy + Cortex v3.2 1.5B native).
    # The callers also exclude wide forward/dX reductions that differ under native BF16.
    shape = tuple(b.shape[1:])
    if shape not in {
        (512, 512),
        (256, 704), (352, 256), (256, 1728), (864, 256),
        (256, 768), (384, 256), (256, 1792), (896, 256),
    }:
        return False
    if torch.is_grad_enabled() and (x.requires_grad or b.requires_grad or (out is not None and out.requires_grad)):
        return False
    if offsets.dtype != torch.int32 or offsets.ndim != 1 or not offsets.is_contiguous() or offsets.device != x.device:
        return False
    if chunks is not None and (not chunks or chunks[-1][1] != offsets.numel() or chunks[-1][3] != x.size(0)):
        return False
    return all(t.device == x.device and t.dtype == torch.bfloat16 and t.is_contiguous()
               for t in (x, b, out) if t is not None)


@triton.jit
def _r169_tile_groups(Ends, Groups, BM: tl.constexpr):
    # Group p owns [p + floor(begin/BM), p+1 + floor(end/BM)).
    # This has enough space for ceil((end-begin)/BM) tiles and at most
    # one extra CTA per group per output stripe, which returns before GEMM.
    p = tl.program_id(0)
    begin = tl.load(Ends + p - 1, mask=p > 0, other=0)
    end = tl.load(Ends + p)
    lo = p + begin // BM
    hi = p + 1 + end // BM
    for i in range(lo, hi, 32):
        slots = i + tl.arange(0, 32)
        tl.store(Groups + slots, p, mask=slots < hi)


@triton.jit
def _r169_fwd_dx(X, W, Ends, Groups, Y,
                  K: tl.constexpr, N: tl.constexpr, DX: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0) // tl.cdiv(N, BN)
    n = tl.program_id(0) % tl.cdiv(N, BN)
    p = tl.load(Groups + tile).to(tl.int64)
    begin = tl.load(Ends + p - 1, mask=p > 0, other=0).to(tl.int64)
    end = tl.load(Ends + p).to(tl.int64)
    m0 = begin + (tile - p - begin // BM) * BM
    if m0 >= end:
        return
    rows = m0 + tl.arange(0, BM)
    cols = n * BN + tl.arange(0, BN)
    cols_safe = cols % N
    accum = tl.zeros((BM, BN), dtype=tl.float32)
    for t in range(tl.cdiv(K, BK)):
        k = t * BK + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + k[None, :],
                    mask=(rows[:, None] < end) & (k[None, :] < K), other=0.)
        if DX:
            woff = cols_safe[None, :] * K + k[:, None]
        else:
            woff = k[:, None] * N + cols_safe[None, :]
        w = tl.load(W + p * (K * N) + woff, mask=k[:, None] < K, other=0.)
        accum = tl.dot(x, w, accum)
    tl.store(Y + rows[:, None] * N + cols[None, :], accum,
             mask=(rows[:, None] < end) & (cols[None, :] < N))


def fwd_dx(x, w, ends, out, *, dx):
    rows, k = x.shape
    n = w.size(1 if dx else 2)
    if out is None:
        out = x.new_empty((rows, n))
    bm, bn, bk = 64, 128, 32
    groups = ends.new_empty((ends.numel() + rows // bm,))
    _r169_tile_groups[(ends.numel(),)](ends, groups, BM=bm, num_warps=1)
    _r169_fwd_dx[(groups.numel() * triton.cdiv(n, bn),)](
        x, w, ends, groups, out, K=k, N=n, DX=dx, BM=bm, BN=bn, BK=bk, num_warps=4, num_stages=3)
    return out


@triton.jit
def _r169_fwd_swiglu(X, W, Ends, Groups, GU, SW,
                     K: tl.constexpr, D_FF: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     LO: tl.constexpr, HI: tl.constexpr):
    """Fused SM120 grouped GEMM + SwiGLU forward: writes BF16 `GU` and `SW` in one pass.
    Shares `X` loads across `g` and `u` halves and computes `SW` from BF16-rounded `g, u`
    for exact bitwise parity with unfused `_r169_fwd_dx` + `_r148_dense_swiglu_fwd_kernel`."""
    n_tiles = tl.cdiv(D_FF, BN)
    tile = tl.program_id(0) // n_tiles
    n = tl.program_id(0) % n_tiles
    p = tl.load(Groups + tile).to(tl.int64)
    begin = tl.load(Ends + p - 1, mask=p > 0, other=0).to(tl.int64)
    end = tl.load(Ends + p).to(tl.int64)
    length = end - begin
    if length < LO or length > HI:
        return
    m0 = begin + (tile - p - begin // BM) * BM
    if m0 >= end:
        return
    rows = m0 + tl.arange(0, BM)
    cols = n * BN + tl.arange(0, BN)
    cols_safe = cols % D_FF
    N = 2 * D_FF
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    w_base = W + p * (K * N)
    for t in range(tl.cdiv(K, BK)):
        k = t * BK + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + k[None, :],
                    mask=(rows[:, None] < end) & (k[None, :] < K), other=0.)
        wg = tl.load(w_base + k[:, None] * N + cols_safe[None, :], mask=k[:, None] < K, other=0.)
        wu = tl.load(w_base + k[:, None] * N + (cols_safe + D_FF)[None, :], mask=k[:, None] < K, other=0.)
        acc_g = tl.dot(x, wg, acc_g)
        acc_u = tl.dot(x, wu, acc_u)
    m_out = (rows[:, None] < end) & (cols[None, :] < D_FF)
    g_bf = acc_g.to(tl.bfloat16)
    u_bf = acc_u.to(tl.bfloat16)
    gu_off = rows[:, None] * N + cols[None, :]
    tl.store(GU + gu_off, g_bf, mask=m_out, eviction_policy="evict_first")
    tl.store(GU + gu_off + D_FF, u_bf, mask=m_out, eviction_policy="evict_first")
    g_f = g_bf.to(tl.float32)
    u_f = u_bf.to(tl.float32)
    sw = (g_f * tl.sigmoid(g_f)) * u_f
    tl.store(SW + rows[:, None] * D_FF + cols[None, :], sw.to(tl.bfloat16), mask=m_out)


@triton.jit
def _r169_dx_swiglu_bwd(X, W, Ends, Groups, GU,
                        K: tl.constexpr, D_FF: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                        LO: tl.constexpr, HI: tl.constexpr):
    """Fused SM120 grouped dX (`dout @ mlp_down.T`) + in-place SwiGLU backward on `GU`.
    Eliminates `dsw` HBM allocation, write, and read; skips groups outside `[LO, HI]`
    so native fallback spans observe intact `GU`."""
    n_tiles = tl.cdiv(D_FF, BN)
    tile = tl.program_id(0) // n_tiles
    n = tl.program_id(0) % n_tiles
    p = tl.load(Groups + tile).to(tl.int64)
    begin = tl.load(Ends + p - 1, mask=p > 0, other=0).to(tl.int64)
    end = tl.load(Ends + p).to(tl.int64)
    length = end - begin
    if length < LO or length > HI:
        return
    m0 = begin + (tile - p - begin // BM) * BM
    if m0 >= end:
        return
    rows = m0 + tl.arange(0, BM)
    cols = n * BN + tl.arange(0, BN)
    cols_safe = cols % D_FF
    accum = tl.zeros((BM, BN), dtype=tl.float32)
    w_base = W + p * (D_FF * K)
    for t in range(tl.cdiv(K, BK)):
        k = t * BK + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + k[None, :],
                    mask=(rows[:, None] < end) & (k[None, :] < K), other=0.)
        w = tl.load(w_base + cols_safe[None, :] * K + k[:, None], mask=k[:, None] < K, other=0.)
        accum = tl.dot(x, w, accum)
    m_out = (rows[:, None] < end) & (cols[None, :] < D_FF)
    dy = accum.to(tl.bfloat16).to(tl.float32)
    gu_off = rows[:, None] * (2 * D_FF) + cols[None, :]
    g = tl.load(GU + gu_off, mask=m_out, other=0.0, eviction_policy="evict_first").to(tl.float32)
    u = tl.load(GU + gu_off + D_FF, mask=m_out, other=0.0, eviction_policy="evict_first").to(tl.float32)
    sg = tl.sigmoid(g)
    silu_g = g * sg
    du = dy * silu_g
    dg = dy * u * (sg * (1.0 + g * (1.0 - sg)))
    tl.store(GU + gu_off, dg.to(tl.bfloat16), mask=m_out)
    tl.store(GU + gu_off + D_FF, du.to(tl.bfloat16), mask=m_out)


def fwd_swiglu(x, w, ends, gu, sw, *, lo=2, hi=1000):
    rows, k = x.shape
    d_ff = w.size(2) // 2
    bm, bn, bk = 64, 64, 64
    groups = ends.new_empty((ends.numel() + rows // bm,))
    _r169_tile_groups[(ends.numel(),)](ends, groups, BM=bm, num_warps=1)
    _r169_fwd_swiglu[(groups.numel() * triton.cdiv(d_ff, bn),)](
        x, w, ends, groups, gu, sw,
        K=k, D_FF=d_ff, BM=bm, BN=bn, BK=bk, LO=lo, HI=hi, num_warps=4, num_stages=3)
    return gu, sw


def dx_swiglu_bwd(dout, w_down, ends, gu, *, lo=2, hi=1000):
    rows, k = dout.shape
    d_ff = w_down.size(1)
    bm, bn, bk = 128, 64, 32
    groups = ends.new_empty((ends.numel() + rows // bm,))
    _r169_tile_groups[(ends.numel(),)](ends, groups, BM=bm, num_warps=1)
    _r169_dx_swiglu_bwd[(groups.numel() * triton.cdiv(d_ff, bn),)](
        dout, w_down, ends, groups, gu,
        K=k, D_FF=d_ff, BM=bm, BN=bn, BK=bk, LO=lo, HI=hi, num_warps=8, num_stages=3)
    return gu
