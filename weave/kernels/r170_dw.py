"""Experimental packed dW with a leading reduction residue for SM120."""
from itertools import accumulate, groupby

import torch
import triton
import triton.language as tl


_BUILD_CU128 = ("2.9.1+cu128", "3.5.1")
_BUILD_CU130 = ("2.14.1+cu130", "3.8.0")
_SUPPORTED_BUILDS = (_BUILD_CU128, _BUILD_CU130)


def _build_id():
    pair = (torch.__version__, triton.__version__)
    if pair == _BUILD_CU128:
        return 0
    if pair == _BUILD_CU130:
        return 1
    return -1


@triton.jit
def _r170_dw(X, DY, Ends, DW, K: tl.constexpr, N: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
              ACCUM: tl.constexpr = False, BUILD: tl.constexpr = 0):
    pid = tl.program_id(0)
    p = (pid // (tl.cdiv(K, BK) * tl.cdiv(N, BN))).to(tl.int64)
    i = (pid // tl.cdiv(N, BN)) % tl.cdiv(K, BK)
    j = pid % tl.cdiv(N, BN)
    begin = tl.load(Ends + p - 1, mask=p > 0, other=0).to(tl.int64)
    end = tl.load(Ends + p).to(tl.int64)
    k = i * BK + tl.arange(0, BK)
    n = j * BN + tl.arange(0, BN)
    acc = tl.zeros((BK, BN), dtype=tl.float32)
    length = end - begin
    # Long reductions and mixed-band lengths are delegated to native _grouped_mm below.
    if length > 768:
        return
    if ACCUM and length == 0:
        return
    if BUILD == 0:
        if K == 512 and N == 512 and ((length >= 236 and length <= 241) or (length >= 449 and length <= 464)):
            return
        if K == 256 and N == 704 and ((length >= 160 and length <= 192) or (length >= 225 and length <= 240)):
            return
        if K == 256 and N == 768 and ((length >= 97 and length <= 102) or (length >= 361 and length <= 383)):
            return
        # CUTLASS NT SM120 starts with a partial K tile. Where two kernel
        # sizes give the same residue (e.g. length % 128 < 64), coalesce
        # the dispatch bands. Mixed bands are excluded by the host planner.
        if K == 512 and N == 512:
            tile = tl.where(length <= 64, 64, tl.where(length <= 235, 32,
                            tl.where(length <= 448, 64, 128)))
        elif K == 256 and N == 704:
            tile = tl.where(length <= 224, 64, 128)
        elif K == 256 and N == 768:
            tile = tl.where(length <= 96, 64, tl.where(length <= 208, 32,
                            tl.where(length <= 384, 64, 128)))
        elif (K == 352 and N == 256) or (K == 384 and N == 256):
            tile = tl.where(length <= 256, 64, 128)
        elif K == 864 and N == 256:
            tile = tl.where(length <= 93, 64, tl.where(length <= 224, 32,
                            tl.where(length <= 384, 64, 128)))
        elif K == 896 and N == 256:
            tile = tl.where(length <= 92, 64, tl.where(length <= 226, 32,
                            tl.where(length <= 392, 64, 128)))
        else:
            tl.static_assert(K == 256 and (N == 1728 or N == 1792))
            tile = 32
    else:
        tl.static_assert(BUILD == 1)
        if K == 256 and N == 704 and (length >= 2 and length <= 34):
            return
        if K == 256 and N == 768 and (length >= 2 and length <= 31):
            return
        if (K == 512 and N == 512) or (K == 864 and N == 256) or (K == 896 and N == 256):
            tile = 32
        elif K == 256 and N == 704:
            tile = tl.where(length <= 64, 64, tl.where(length <= 80, 128,
                            tl.where(length <= 328, 64, 128)))
        elif K == 256 and N == 768:
            tile = 64
        elif K == 352 and N == 256:
            tile = tl.where(length <= 160, 64, 128)
        elif K == 384 and N == 256:
            tile = tl.where(length <= 168, 64, 128)
        elif K == 256 and N == 1728:
            tile = tl.where(length <= 128, 64, 32)
        else:
            tl.static_assert(K == 256 and N == 1792)
            tile = tl.where((length <= 120) | ((length >= 124) & (length <= 128)), 64, 32)
    residue = length & (tile - 1)
    shift = (16 - residue % 16) % 16
    for t in range(tl.cdiv(length + shift, BM)):
        idx = t * BM + tl.arange(0, BM)
        rows = begin + tl.where(idx < residue, idx, idx - shift)
        valid = (idx < residue) | ((idx >= residue + shift) & (rows < end))
        x = tl.load(X + rows[:, None] * K + (k % K)[None, :], mask=valid[:, None], other=0.)
        dy = tl.load(DY + rows[:, None] * N + (n % N)[None, :], mask=valid[:, None], other=0.)
        acc = tl.dot(tl.trans(x), dy, acc)
    dw_ptr = DW + p * (K * N) + k[:, None] * N + n[None, :]
    dw_mask = (k[:, None] < K) & (n[None, :] < N)
    if ACCUM:
        prev = tl.load(dw_ptr, mask=dw_mask, other=0.0).to(tl.float32)
        tl.store(dw_ptr, (prev + acc.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16), mask=dw_mask)
    else:
        tl.store(dw_ptr, acc, mask=dw_mask)


def eligible(x, dy, ends, out, chunks, host_counts, P_d):
    return ((x.size(1), dy.size(1)) in {
                (512, 512),
                (256, 704), (352, 256), (256, 1728), (864, 256),
                (256, 768), (384, 256), (256, 1792), (896, 256),
            }
            and _compatible(x, dy, ends, out, chunks, host_counts, P_d))


def _compatible(x, dy, ends, out, chunks, host_counts, P_d):
    if not x.is_cuda or torch.cuda.get_device_capability(x.device) != (12, 0):
        return False
    # Algorithm choice can change with the CUDA build and SM count.
    # Before using a new image, verify scripts.test_r170_dw --production.
    if (_build_id() < 0
            or torch.cuda.get_device_name(x.device) != "NVIDIA RTX PRO 6000 Blackwell Server Edition"
            or not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction):
        return False
    if torch.is_grad_enabled() and (x.requires_grad or dy.requires_grad or (out is not None and out.requires_grad)):
        return False
    if ends.dtype != torch.int32 or ends.ndim != 1 or not ends.is_contiguous() or ends.device != x.device:
        return False
    if chunks is not None and (not chunks or chunks[-1][1] != ends.numel() or chunks[-1][3] != x.size(0)):
        return False
    if not 0 < P_d <= 1000 or not isinstance(host_counts, (list, tuple)) or len(host_counts)*P_d != ends.numel():
        return False
    if not all(type(c) is int and c >= 0 for c in host_counts) or sum(host_counts)*P_d != x.size(0):
        return False
    return all(t.device == x.device and t.dtype == torch.bfloat16 and t.is_contiguous()
               for t in (x,dy,out) if t is not None)


def native_required(k, n, length):
    # Do not model split-K or mixed CTA dispatch windows. Retain native
    # reductions there even if a particular random input happens to agree.
    if length > 768:
        return True
    if _build_id() == 1:
        if k == 256 and n == 704:
            return 2 <= length <= 34
        if k == 256 and n == 768:
            return 2 <= length <= 31
        return False
    if k == 512 and n == 512:
        return 236 <= length <= 241 or 449 <= length <= 464
    if k == 256 and n == 704:
        return 160 <= length <= 192 or 225 <= length <= 240
    if k == 256 and n == 768:
        return 97 <= length <= 102 or 361 <= length <= 383
    return False


def dw(x, dy, ends, out=None, *, host_counts, P_d, accum=False):
    k, n = x.size(1), dy.size(1)
    if out is None:
        if accum:
            raise ValueError("r170_dw.dw(accum=True) requires an explicit out buffer")
        out = x.new_empty((ends.numel(), k, n))
    # One launch for all groups, followed by native corrections for outliers.
    # The district histogram is already available from the route async copy.
    bm, bn, bk = 32, 128, 64
    grid = (ends.numel() * triton.cdiv(k, bk) * triton.cdiv(n, bn),)
    _r170_dw[grid](x, dy, ends, out, K=k, N=n, BM=bm, BN=bn, BK=bk, ACCUM=accum,
                   BUILD=_build_id(), num_warps=4, num_stages=3)
    native = [native_required(k, n, c) for c in host_counts]
    for p0,p1,r0,r1 in _spans(native, host_counts, P_d):
        gmm_out = torch._grouped_mm(x[r0:r1].t(), dy[r0:r1], offs=ends[p0:p1] - r0)
        if accum:
            out[p0:p1].add_(gmm_out)
        else:
            out[p0:p1].copy_(gmm_out)
    return out


def _spans(native, counts, width):
    """Contiguous runs of fallback districts, capped at the grouped_mm limit."""
    if not any(native):
        return
    prefix = list(accumulate(counts, initial=0))
    for required, run in groupby(range(len(native)), key=native.__getitem__):
        if required:
            span = list(run)
            for a in range(span[0], span[-1] + 1, 1000 // width):
                b = min(span[-1] + 1, a + 1000 // width)
                yield a * width, b * width, prefix[a] * width, prefix[b] * width


def grouped(x, w, ends, out, chunks, counts, *, dx, wide):
    """Run only verified reduction lengths. Unknown metadata uses native GEMM."""
    from weave.kernels.r169_gmm import eligible as supported, fwd_dx
    if not counts or not supported(x, w, ends, out, chunks):
        return None
    width = ends.numel() // len(counts)
    if not _compatible(x, w, ends, out, chunks, counts, width):
        return None
    # Native code can select split-K at small or particularly long lengths.
    # All bounds below were checked with test_r170_wide on this exact build.
    if _build_id() == 1:
        if x.size(1) > 768:
            if not wide or dx:
                return None
            lo, hi = (10, 1000)
        else:
            lo, hi = (17, 1000)
    elif x.size(1) > 768:
        if not wide:
            return None
        if dx:
            lo, hi = (384, 758) if x.size(1) == 1792 else (384, 880)
        else:
            lo, hi = (32, 1000)
    else:
        lo, hi = 2, 1000
    if not any(lo <= c <= hi for c in counts):
        return None
    out = fwd_dx(x, w, ends, out, dx=dx)
    native = [bool(c and not lo <= c <= hi) for c in counts]
    weight = w.mT if dx else w
    for p0, p1, r0, r1 in _spans(native, counts, width):
        out[r0:r1].copy_(torch._grouped_mm(x[r0:r1], weight[p0:p1], offs=ends[p0:p1] - r0))
    return out
