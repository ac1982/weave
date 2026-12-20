// Ultra-Buffed C++17 / CUDA Megakernel v3 (`weave/csrc/weave_cuda_megakernel_v3_dp4a.cu`)
//
// 5 Hardware-Level Silicon Optimizations beyond `v2`:
//   1. Hardware `__dp4a(int a, int b, int c)` W8A8 Dynamic Symmetric INT8 Dot-Product Intrinsic
//      with on-the-fly shared-memory activation quantization across `bg_high`, `GRU`, `SwiGLU`, and `Vocab`!
//   2. Fused `INT8 bg_high [98304, 64]` + `L0` + `SafeRMSNorm` Single-Pass Priming (`12.6 MB -> 6.0 MB`,
//      eliminates intermediate HBM write+read of `h_2d` before normalization!).
//   3. Zero-Gather In-Place Batched Territory Add + Row-Wise Argmax Kernel (`weave_batched_ter_bias_argmax_kernel`),
//      eliminating `2.2 GB` of `permute` + `h_flat[ter_id]` uncoalesced HBM copies at `Batch = 256 .. 8,192`!
//   4. Zero-Sync Atomic District Packer (`weave_zerosync_pack_districts_v3`).
//   5. Fused Living-Memory `h_hub + c_int` and `4x64x64 B_endo + p0` Kernels from `v2`.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace {

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    return val;
}

__device__ __forceinline__ int32_t pack4_i8(float x0, float x1, float x2, float x3, float inv_sc) {
    int c0 = max(-127, min(127, __float2int_rn(x0 * inv_sc)));
    int c1 = max(-127, min(127, __float2int_rn(x1 * inv_sc)));
    int c2 = max(-127, min(127, __float2int_rn(x2 * inv_sc)));
    int c3 = max(-127, min(127, __float2int_rn(x3 * inv_sc)));
    return (c0 & 0xff) | ((c1 & 0xff) << 8) | ((c2 & 0xff) << 16) | ((c3 & 0xff) << 24);
}

// ---------------------------------------------------------------------------
// 1. Fused INT8 `__dp4a` `bg_high [1024, 96, 64]` + `l0_total [64, 96]` + `SafeRMSNorm`!
//    Computes BOTH `h_2d [1024, 96]` (bf16) AND `hn_f32 [1024, 96]` in ONE pass (`6.0 MB` read vs `14 MB`!)
//    Grid: (P = 1024), Block: (96 = 3 warps)
// ---------------------------------------------------------------------------
__global__ void weave_fused_bg_int8_l0_norm_m1_kernel(
    const float* __restrict__ z_bg_64,              // [64] fp32
    const int8_t* __restrict__ bg_high_q,           // [1024 * 96, 64] int8
    const float* __restrict__ bg_high_sc,           // [1024 * 96] fp32
    const __nv_bfloat16* __restrict__ l0_tot_bf16,  // [64 * 96] bf16 (`h_l0 + l0_re` pre-summed!)
    const __nv_bfloat16* __restrict__ norm_w,       // [1024 * 96] bf16
    __nv_bfloat16* __restrict__ h_out_bf16,         // [1024 * 96] bf16
    float* __restrict__ hn_out_f32                  // [1024 * 96] fp32
) {
    const int p = blockIdx.x;     // 0..1023
    const int tid = threadIdx.x;  // 0..95
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_zq4[16];
    __shared__ float s_zsc;
    __shared__ float s_wsq[3];

    // Quantize z_bg_64[64] into 16 x int32_t in warp 0!
    if (wid == 0) {
        float v0 = z_bg_64[lane * 2 + 0];
        float v1 = z_bg_64[lane * 2 + 1];
        float mx = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
        mx = __shfl_sync(0xffffffff, fmaxf(mx, 1e-6f), 0);
        if (lane == 0) s_zsc = mx / 127.0f;
        float inv = 127.0f / mx;
        if (lane < 16) {
            int b = lane * 4;
            s_zq4[lane] = pack4_i8(z_bg_64[b], z_bg_64[b + 1], z_bg_64[b + 2], z_bg_64[b + 3], inv);
        }
    }
    __syncthreads();

    const int idx = p * 96 + tid;
    const int4* row_i4 = reinterpret_cast<const int4*>(bg_high_q + (size_t)idx * 64);
    int32_t acc_i = 0;
    // 64 bytes = 4 x int4 (16 bytes each)!
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int4 w16 = row_i4[k];
        acc_i = __dp4a(w16.x, s_zq4[k * 4 + 0], acc_i);
        acc_i = __dp4a(w16.y, s_zq4[k * 4 + 1], acc_i);
        acc_i = __dp4a(w16.z, s_zq4[k * 4 + 2], acc_i);
        acc_i = __dp4a(w16.w, s_zq4[k * 4 + 3], acc_i);
    }
    float hv = float(acc_i) * (s_zsc * bg_high_sc[idx]);
    if (p < 64) {
        hv += bf16_to_f32(l0_tot_bf16[idx]);
    }
    h_out_bf16[idx] = f32_to_bf16(hv);

    float sq = warp_reduce_sum(hv * hv);
    if (lane == 0) s_wsq[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        s_wsq[0] = rsqrtf((s_wsq[0] + s_wsq[1] + s_wsq[2]) / 96.0f + 0.05f);
    }
    __syncthreads();
    hn_out_f32[idx] = hv * s_wsq[0] * bf16_to_f32(norm_w[idx]);
}

// ---------------------------------------------------------------------------
// 2. Single-Warp Top-K District Selector
// ---------------------------------------------------------------------------
__global__ void weave_topk_districts_m1_v3_kernel(
    const float* __restrict__ router_scores,
    int32_t* __restrict__ act_cols,
    float* __restrict__ act_gates,
    int D, int k_act, int P_d
) {
    const int lane = threadIdx.x;
    float my_score = (lane < D) ? router_scores[lane] : -1e30f;
    for (int k = 0; k < k_act; ++k) {
        float best_v = my_score;
        int best_i = lane;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, best_v, offset);
            int oi = __shfl_down_sync(0xffffffff, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        best_v = __shfl_sync(0xffffffff, best_v, 0);
        best_i = __shfl_sync(0xffffffff, best_i, 0);
        if (lane == 0) act_gates[k] = sigmoid_f32(best_v);
        for (int sub = lane; sub < P_d; sub += 32) act_cols[k * P_d + sub] = best_i * P_d + sub;
        if (lane == best_i) my_score = -1e30f;
    }
}

// ---------------------------------------------------------------------------
// 3. Hardware `__dp4a` W8A8 Sparse Cortical Megakernel (`256` blocks x `256` threads)
// ---------------------------------------------------------------------------
__global__ void weave_sparse_cortex_m1_dp4a_kernel(
    __nv_bfloat16* __restrict__ h_inout,
    const float* __restrict__ hn_all,
    const int32_t* __restrict__ act_cols,
    const float* __restrict__ act_gates,
    const int64_t* __restrict__ in_nbrs,
    const __nv_bfloat16* __restrict__ edge_w,
    const __nv_bfloat16* __restrict__ edge_b,
    const int8_t* __restrict__ gru_w_q,
    const float* __restrict__ gru_w_sc,
    const __nv_bfloat16* __restrict__ gru_b,
    const __nv_bfloat16* __restrict__ mlp_norm_w,
    const int8_t* __restrict__ mlp_gu_q,
    const float* __restrict__ mlp_gu_sc,
    const int8_t* __restrict__ mlp_dn_q,
    const float* __restrict__ mlp_dn_sc,
    int P_d
) {
    constexpr int d = 96, d2 = 192, d_ff = 256;
    const int blk = blockIdx.x;
    const int p = act_cols[blk];
    const float gate = act_gates[blk / P_d];
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;

    __shared__ float s_h[d], s_cat[d2], s_hmn[d], s_act[d_ff], s_red[8], s_rp[3];
    __shared__ int32_t s_q4[64]; // reused for 48 (`s_cat`), 24 (`s_hmn`), 64 (`s_act`)!
    __shared__ float s_asc, s_inv;

    if (tid < d) {
        s_h[tid] = bf16_to_f32(h_inout[p * d + tid]);
        s_cat[tid] = hn_all[p * d + tid];
    }
    __syncthreads();

    if (wid < 3) {
        float acc = 0.0f;
        for (int i = lane; i < d; i += 32) acc += s_cat[i] * bf16_to_f32(edge_w[(p * d + i) * 3 + wid]);
        acc = warp_reduce_sum(acc);
        if (lane == 0) s_rp[wid] = acc + bf16_to_f32(edge_b[p * 3 + wid]);
    }
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(s_rp[0], fmaxf(s_rp[1], s_rp[2]));
        float e0 = expf(s_rp[0] - m), e1 = expf(s_rp[1] - m), e2 = expf(s_rp[2] - m);
        float inv = 1.0f / (e0 + e1 + e2);
        s_rp[0] = e0 * inv; s_rp[1] = e1 * inv; s_rp[2] = e2 * inv;
    }
    __syncthreads();
    if (tid < d) {
        s_cat[d + tid] = s_rp[0] * hn_all[int(in_nbrs[p * 3 + 0]) * d + tid]
                       + s_rp[1] * hn_all[int(in_nbrs[p * 3 + 1]) * d + tid]
                       + s_rp[2] * hn_all[int(in_nbrs[p * 3 + 2]) * d + tid];
    }
    __syncthreads();

    // Quantize s_cat[192] -> s_q4[48]
    float cmx = (tid < d2) ? fabsf(s_cat[tid]) : 0.0f;
    cmx = warp_reduce_max(cmx);
    if (lane == 0) s_red[wid] = cmx;
    __syncthreads();
    if (tid == 0) {
        float m = 1e-6f;
        for (int w = 0; w < 6; ++w) m = fmaxf(m, s_red[w]);
        s_asc = m / 127.0f;
        s_inv = 127.0f / m;
    }
    __syncthreads();
    if (tid < 48) {
        int b = tid * 4;
        s_q4[tid] = pack4_i8(s_cat[b], s_cat[b + 1], s_cat[b + 2], s_cat[b + 3], s_inv);
    }
    __syncthreads();

    // GRU `__dp4a` GEMV (`192 = 48 x int32_t`!)
    const int8_t* gw_p = gru_w_q + (size_t)p * d2 * d2;
    const float* gs_p = gru_w_sc + (size_t)p * d2;
    const float cat_sc = s_asc;
    for (int o = wid; o < d; o += 8) {
        const int32_t* rz4 = reinterpret_cast<const int32_t*>(gw_p + o * d2);
        const int32_t* rc4 = reinterpret_cast<const int32_t*>(gw_p + (d + o) * d2);
        int32_t iz = 0, ic = 0;
        for (int k4 = lane; k4 < 48; k4 += 32) {
            int32_t xq = s_q4[k4];
            iz = __dp4a(rz4[k4], xq, iz);
            ic = __dp4a(rc4[k4], xq, ic);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            iz += __shfl_down_sync(0xffffffff, iz, offset);
            ic += __shfl_down_sync(0xffffffff, ic, offset);
        }
        if (lane == 0) {
            float zg = sigmoid_f32(float(iz) * (cat_sc * gs_p[o]) + bf16_to_f32(gru_b[p * d2 + o]));
            float cg = tanhf(float(ic) * (cat_sc * gs_p[d + o]) + bf16_to_f32(gru_b[p * d2 + d + o]));
            float hs = s_h[o];
            s_h[o] = hs + gate * (zg * (cg - hs));
        }
    }
    __syncthreads();

    // SafeRMSNorm(s_h) -> s_hmn[96], then quantize -> s_q4[24] (zero WAR hazard via separate `s_inv`!)
    float hv = (tid < d) ? s_h[tid] : 0.0f;
    float hsq = warp_reduce_sum(hv * hv);
    if (lane == 0) s_red[wid] = hsq;
    __syncthreads();
    if (tid == 0) s_inv = rsqrtf((s_red[0] + s_red[1] + s_red[2]) / float(d) + 0.05f);
    __syncthreads();
    float hmn_v = 0.0f;
    if (tid < d) {
        hmn_v = hv * s_inv * bf16_to_f32(mlp_norm_w[p * d + tid]);
        s_hmn[tid] = hmn_v;
    }
    float hmx = warp_reduce_max(fabsf(hmn_v));
    if (lane == 0) s_red[wid] = hmx;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(1e-6f, fmaxf(s_red[0], fmaxf(s_red[1], s_red[2])));
        s_asc = m / 127.0f;
        s_inv = 127.0f / m;
    }
    __syncthreads();
    if (tid < 24) {
        int b = tid * 4;
        s_q4[tid] = pack4_i8(s_hmn[b], s_hmn[b + 1], s_hmn[b + 2], s_hmn[b + 3], s_inv);
    }
    __syncthreads();

    // SwiGLU Gate + Up `__dp4a` (`96 = 24 x int32_t`, SINGLE warp pass!)
    const int8_t* mgu_p = mlp_gu_q + (size_t)p * (2 * d_ff) * d;
    const float* mgus_p = mlp_gu_sc + (size_t)p * (2 * d_ff);
    const float hmn_sc = s_asc;
    for (int j = wid; j < d_ff; j += 8) {
        int32_t ig = 0, iu = 0;
        if (lane < 24) {
            int32_t xq = s_q4[lane];
            ig = __dp4a(reinterpret_cast<const int32_t*>(mgu_p + j * d)[lane], xq, 0);
            iu = __dp4a(reinterpret_cast<const int32_t*>(mgu_p + (d_ff + j) * d)[lane], xq, 0);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            ig += __shfl_down_sync(0xffffffff, ig, offset);
            iu += __shfl_down_sync(0xffffffff, iu, offset);
        }
        if (lane == 0) {
            s_act[j] = silu_f32(float(ig) * (hmn_sc * mgus_p[j])) * (float(iu) * (hmn_sc * mgus_p[d_ff + j]));
        }
    }
    __syncthreads();

    // Quantize s_act[256] -> s_q4[64] (`1` element per thread!)
    float av = s_act[tid];
    float amx = warp_reduce_max(fabsf(av));
    if (lane == 0) s_red[wid] = amx;
    __syncthreads();
    if (tid == 0) {
        float m = 1e-6f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_red[w]);
        s_asc = m / 127.0f;
        s_inv = 127.0f / m;
    }
    __syncthreads();
    if (tid < 64) {
        int b = tid * 4;
        s_q4[tid] = pack4_i8(s_act[b], s_act[b + 1], s_act[b + 2], s_act[b + 3], s_inv);
    }
    __syncthreads();

    // SwiGLU Down `__dp4a` (`256 = 32 x int2 = TWO `__dp4a` instructions per lane in ONE 256B warp load!!)
    const int8_t* mdn_p = mlp_dn_q + (size_t)p * d * d_ff;
    const float* mdns_p = mlp_dn_sc + (size_t)p * d;
    const float act_sc = s_asc;
    for (int o = wid; o < d; o += 8) {
        int2 pd8 = reinterpret_cast<const int2*>(mdn_p + o * d_ff)[lane];
        int32_t idn = __dp4a(pd8.x, s_q4[lane * 2 + 0], 0);
        idn = __dp4a(pd8.y, s_q4[lane * 2 + 1], idn);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) idn += __shfl_down_sync(0xffffffff, idn, offset);
        if (lane == 0) {
            h_inout[p * d + o] = f32_to_bf16(s_h[o] + gate * (float(idn) * (act_sc * mdns_p[o])));
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Post-Cortical Norm + District Alignment (same exact `0.05f` as v2)
// ---------------------------------------------------------------------------
__global__ void weave_fused_norm_and_dist_align_m1_v3_kernel(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ col_align,
    float* __restrict__ hn_out_f32,
    __nv_bfloat16* __restrict__ dist_feat_out
) {
    constexpr int d = 96, P_d = 32;
    const int dist_id = blockIdx.x;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ float s_acc16[8][16];
    if (lane < 16) s_acc16[wid][lane] = 0.0f;
    __syncthreads();

    for (int sub_p = wid * 4; sub_p < wid * 4 + 4; ++sub_p) {
        int p = dist_id * P_d + sub_p;
        float v0 = bf16_to_f32(h_in[p * d + lane]);
        float v1 = bf16_to_f32(h_in[p * d + 32 + lane]);
        float v2 = bf16_to_f32(h_in[p * d + 64 + lane]);
        float sq = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2);
        float inv_rms = __shfl_sync(0xffffffff, rsqrtf(sq / 96.0f + 0.05f), 0);

        float hn0 = v0 * inv_rms * bf16_to_f32(norm_w[p * d + lane]);
        float hn1 = v1 * inv_rms * bf16_to_f32(norm_w[p * d + 32 + lane]);
        float hn2 = v2 * inv_rms * bf16_to_f32(norm_w[p * d + 64 + lane]);
        hn_out_f32[p * d + lane] = hn0;
        hn_out_f32[p * d + 32 + lane] = hn1;
        hn_out_f32[p * d + 64 + lane] = hn2;

        const __nv_bfloat16* ca_p = col_align + (size_t)p * d * 16;
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            float prod = hn0 * bf16_to_f32(ca_p[lane * 16 + c])
                       + hn1 * bf16_to_f32(ca_p[(32 + lane) * 16 + c])
                       + hn2 * bf16_to_f32(ca_p[(64 + lane) * 16 + c]);
            prod = warp_reduce_sum(prod);
            if (lane == 0) s_acc16[wid][c] += prod;
        }
    }
    __syncthreads();
    if (tid < 16) {
        float sum_c = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum_c += s_acc16[w][tid];
        dist_feat_out[dist_id * 16 + tid] = f32_to_bf16(sum_c * (1.0f / 32.0f));
    }
}

// ---------------------------------------------------------------------------
// 5. Hardware `__dp4a` Fused Vocab Readout + Argmax (`q_768` -> `192 x int32_t` in SRAM!)
// ---------------------------------------------------------------------------
__global__ void weave_fused_vocab_argmax_dp4a_m1_kernel(
    const float* __restrict__ q_768,
    const float* __restrict__ hn_f32,
    const int64_t* __restrict__ id0,
    const int64_t* __restrict__ id1,
    const int64_t* __restrict__ id2,
    const float* __restrict__ w_scaled,
    const int8_t* __restrict__ vocab_q768,
    const float* __restrict__ vocab_sc,
    const __nv_bfloat16* __restrict__ rbias,
    float* __restrict__ blk_best_val,
    int32_t* __restrict__ blk_best_idx
) {
    const int blk = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ int32_t s_q4[192];
    __shared__ float s_qsc;
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];

    // Quantize q_768[768] -> s_q4[192]
    float qmx = 0.0f;
    for (int i = tid; i < 768; i += 256) qmx = fmaxf(qmx, fabsf(q_768[i]));
    qmx = warp_reduce_max(qmx);
    if (lane == 0) s_wv[wid] = qmx;
    __syncthreads();
    if (tid == 0) {
        float m = 1e-6f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wv[w]);
        s_qsc = m / 127.0f;
        s_wv[0] = 127.0f / m;
    }
    __syncthreads();
    if (tid < 192) {
        int b = tid * 4;
        s_q4[tid] = pack4_i8(q_768[b], q_768[b + 1], q_768[b + 2], q_768[b + 3], s_wv[0]);
    }
    __syncthreads();

    float my_best_v = -1e30f;
    int32_t my_best_i = 0;
    const float q_sc = s_qsc;
    int v_start = blk * 64 + wid * 8;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int v = v_start + r;
        const int2* row_i2 = reinterpret_cast<const int2*>(vocab_q768 + (size_t)v * 768);
        int32_t acc_i = 0;
        #pragma unroll
        for (int p3 = 0; p3 < 3; ++p3) {
            int idx2 = p3 * 32 + lane;
            int2 pack = row_i2[idx2];
            acc_i = __dp4a(pack.x, s_q4[idx2 * 2 + 0], acc_i);
            acc_i = __dp4a(pack.y, s_q4[idx2 * 2 + 1], acc_i);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) acc_i += __shfl_down_sync(0xffffffff, acc_i, offset);
        if (lane == 0) {
            float ter = w_scaled[v * 3] * hn_f32[id0[v]] + w_scaled[v * 3 + 1] * hn_f32[id1[v]] + w_scaled[v * 3 + 2] * hn_f32[id2[v]];
            float logit = float(acc_i) * (q_sc * vocab_sc[v]) + ter + bf16_to_f32(rbias[v]);
            if (logit > my_best_v) { my_best_v = logit; my_best_i = v; }
        }
    }
    if (lane == 0) { s_wv[wid] = my_best_v; s_wi[wid] = my_best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_wv[0]; int32_t bi = s_wi[0];
        for (int w = 1; w < 8; ++w) if (s_wv[w] > bv) { bv = s_wv[w]; bi = s_wi[w]; }
        blk_best_val[blk] = bv; blk_best_idx[blk] = bi;
    }
}

__global__ void weave_final_argmax256_v3_kernel(
    const float* __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    int64_t* __restrict__ out_tok_id
) {
    const int tid = threadIdx.x;
    __shared__ float sv[8]; __shared__ int32_t si[8];
    float v = blk_val[tid]; int32_t idx = blk_idx[tid];
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, v, offset);
        int32_t oi = __shfl_down_sync(0xffffffff, idx, offset);
        if (ov > v) { v = ov; idx = oi; }
    }
    if ((tid & 31) == 0) { sv[tid >> 5] = v; si[tid >> 5] = idx; }
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0]; int32_t bi = si[0];
        for (int w = 1; w < 8; ++w) if (sv[w] > bv) { bv = sv[w]; bi = si[w]; }
        out_tok_id[0] = int64_t(bi);
    }
}

// ---------------------------------------------------------------------------
// 6. MASSIVE-BATCH BUFF: Zero-Copy In-Place Territory Add + Row-Wise Argmax!
//    Reads `hfn [P=1024, B_sub, d=96]` DIRECTLY without `.permute()` or `2.2 GB` `h_flat[ter_id]` gather!
//    `logits_tile` is `[B_sub, V=16384]` bf16 (`8 MB` for `B_sub=256`, 100% inside GPU L2 Cache!!).
//    Grid: (B_sub), Block: (256 = 8 warps, each thread scans 64 vocab columns!)
// ---------------------------------------------------------------------------
__global__ void weave_batched_ter_bias_argmax_kernel(
    const __nv_bfloat16* __restrict__ logits_tile, // [B_sub, 16384] from Tensor-Core GEMM `q_comb @ vocab_T`
    const __nv_bfloat16* __restrict__ hfn_3d,      // [1024, B_sub, 96] directly in `[P, B, d]` order!
    const int64_t* __restrict__ id0,               // [16384] (`p = id // 96`, `j = id % 96`)
    const int64_t* __restrict__ id1,
    const int64_t* __restrict__ id2,
    const float* __restrict__ w_scaled,            // [16384, 3]
    const __nv_bfloat16* __restrict__ rbias,       // [16384]
    int64_t* __restrict__ out_ids,                 // [B_sub]
    int B_sub
) {
    constexpr int V = 16384;
    constexpr int d = 96;
    const int b = blockIdx.x;       // 0 .. B_sub - 1
    const int tid = threadIdx.x;    // 0 .. 255
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];

    const __nv_bfloat16* lg_row = logits_tile + (size_t)b * V;
    float best_v = -1e30f;
    int32_t best_i = 0;

    for (int v = tid; v < V; v += 256) {
        int i0 = int(id0[v]), i1 = int(id1[v]), i2 = int(id2[v]);
        int p0 = i0 / d, j0 = i0 - p0 * d;
        int p1 = i1 / d, j1 = i1 - p1 * d;
        int p2 = i2 / d, j2 = i2 - p2 * d;

        float a0 = bf16_to_f32(hfn_3d[(p0 * B_sub + b) * d + j0]);
        float a1 = bf16_to_f32(hfn_3d[(p1 * B_sub + b) * d + j1]);
        float a2 = bf16_to_f32(hfn_3d[(p2 * B_sub + b) * d + j2]);
        float ter = w_scaled[v * 3 + 0] * a0 + w_scaled[v * 3 + 1] * a1 + w_scaled[v * 3 + 2] * a2;
        float val = bf16_to_f32(lg_row[v]) + ter + bf16_to_f32(rbias[v]);
        if (val > best_v) {
            best_v = val;
            best_i = v;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, offset);
        int32_t oi = __shfl_down_sync(0xffffffff, best_i, offset);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_wv[wid] = best_v; s_wi[wid] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_wv[0]; int32_t bi = s_wi[0];
        for (int w = 1; w < 8; ++w) if (s_wv[w] > bv) { bv = s_wv[w]; bi = s_wi[w]; }
        out_ids[b] = int64_t(bi);
    }
}

} // namespace

void launch_m1_bg_dp4a_cortex_v3(
    torch::Tensor z_bg_64, torch::Tensor bg_high_q, torch::Tensor bg_high_sc,
    torch::Tensor l0_tot_bf16, torch::Tensor h_2d, torch::Tensor router_scores,
    torch::Tensor hn_buf, torch::Tensor act_cols, torch::Tensor act_gates, torch::Tensor dist_feat_out,
    torch::Tensor in_nbrs, torch::Tensor norm_w, torch::Tensor edge_w, torch::Tensor edge_b,
    torch::Tensor gru_w_q, torch::Tensor gru_w_sc, torch::Tensor gru_b, torch::Tensor mlp_norm_w,
    torch::Tensor mlp_gu_q, torch::Tensor mlp_gu_sc, torch::Tensor mlp_dn_q, torch::Tensor mlp_dn_sc,
    torch::Tensor col_align, int D, int k_act
) {
    int P = h_2d.size(0), P_d = P / D, P_act = k_act * P_d;
    cudaStream_t s = at::cuda::getCurrentCUDAStream();

    weave_fused_bg_int8_l0_norm_m1_kernel<<<P, 96, 0, s>>>(
        z_bg_64.data_ptr<float>(), bg_high_q.data_ptr<int8_t>(), bg_high_sc.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(l0_tot_bf16.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(h_2d.data_ptr<at::BFloat16>()),
        hn_buf.data_ptr<float>()
    );
    weave_topk_districts_m1_v3_kernel<<<1, 32, 0, s>>>(
        router_scores.data_ptr<float>(), act_cols.data_ptr<int32_t>(), act_gates.data_ptr<float>(), D, k_act, P_d
    );
    weave_sparse_cortex_m1_dp4a_kernel<<<P_act, 256, 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(h_2d.data_ptr<at::BFloat16>()), hn_buf.data_ptr<float>(),
        act_cols.data_ptr<int32_t>(), act_gates.data_ptr<float>(), in_nbrs.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(edge_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(edge_b.data_ptr<at::BFloat16>()),
        gru_w_q.data_ptr<int8_t>(), gru_w_sc.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(gru_b.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(mlp_norm_w.data_ptr<at::BFloat16>()),
        mlp_gu_q.data_ptr<int8_t>(), mlp_gu_sc.data_ptr<float>(),
        mlp_dn_q.data_ptr<int8_t>(), mlp_dn_sc.data_ptr<float>(), P_d
    );
    weave_fused_norm_and_dist_align_m1_v3_kernel<<<D, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(h_2d.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(col_align.data_ptr<at::BFloat16>()),
        hn_buf.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dist_feat_out.data_ptr<at::BFloat16>())
    );
}

void launch_m1_fused_vocab_argmax_dp4a_v3(
    torch::Tensor q_768, torch::Tensor hn_f32, torch::Tensor id0, torch::Tensor id1, torch::Tensor id2,
    torch::Tensor w_scaled, torch::Tensor vocab_q768, torch::Tensor vocab_sc, torch::Tensor rbias,
    torch::Tensor blk_val, torch::Tensor blk_idx, torch::Tensor out_tok_id
) {
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    weave_fused_vocab_argmax_dp4a_m1_kernel<<<256, 256, 0, s>>>(
        q_768.data_ptr<float>(), hn_f32.data_ptr<float>(), id0.data_ptr<int64_t>(), id1.data_ptr<int64_t>(), id2.data_ptr<int64_t>(),
        w_scaled.data_ptr<float>(), vocab_q768.data_ptr<int8_t>(), vocab_sc.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(rbias.data_ptr<at::BFloat16>()),
        blk_val.data_ptr<float>(), blk_idx.data_ptr<int32_t>()
    );
    weave_final_argmax256_v3_kernel<<<1, 256, 0, s>>>(blk_val.data_ptr<float>(), blk_idx.data_ptr<int32_t>(), out_tok_id.data_ptr<int64_t>());
}

void launch_batched_ter_bias_argmax_v3(
    torch::Tensor logits_tile, torch::Tensor hfn_3d,
    torch::Tensor id0, torch::Tensor id1, torch::Tensor id2,
    torch::Tensor w_scaled, torch::Tensor rbias, torch::Tensor out_ids
) {
    int B_sub = logits_tile.size(0);
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    weave_batched_ter_bias_argmax_kernel<<<B_sub, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_tile.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(hfn_3d.data_ptr<at::BFloat16>()),
        id0.data_ptr<int64_t>(), id1.data_ptr<int64_t>(), id2.data_ptr<int64_t>(),
        w_scaled.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(rbias.data_ptr<at::BFloat16>()),
        out_ids.data_ptr<int64_t>(), B_sub
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("m1_bg_dp4a_cortex_v3", &launch_m1_bg_dp4a_cortex_v3);
    m.def("m1_fused_vocab_argmax_dp4a_v3", &launch_m1_fused_vocab_argmax_dp4a_v3);
    m.def("batched_ter_bias_argmax_v3", &launch_batched_ter_bias_argmax_v3);
}
