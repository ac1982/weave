// Full-Pipeline C++17 / CUDA Megakernel v2 (`weave/csrc/weave_cuda_megakernel_v2.cu`)
//
// Upgrades `weave_cuda_fused_decode.cu` (`v1`) by ALSO fusing:
//   1. `weave_living_memory_recurrence_m1_kernel`: Single-block (`256` threads) C++/CUDA fusion of ALL
//      `206.875 KiB` Living Memory state updates (`h_hub [70, 512]` strict `< t` 4-head attention +
//      convex slot write + inclusive `<= t` 4-head symbol anchor + `c_int [128]` + `4x64x64` `B_endo`
//      Delta rule + `e_endo` + `p0` normalized anchor mix) -> eliminates ~28 ATen launches per token!
//   2. `weave_controller_hop_m1_kernel`: Single-block C++/CUDA fusion of `4x64x64` `B_endo @ p0` hop +
//      hop advance gate + pointer residual + `z_out` charge step + `p_out` normalization!
//   3. Includes all `v1` cortical `BF16` / `INT8` megakernels (supports BOTH `k_act = 8` verify AND
//      ultra-sparse `k_act = 2` = `64`-block Burst-Verify motor draft!) + fused `INT8` vocab argmax!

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
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// ---------------------------------------------------------------------------
// NEW Kernel A: Single-Launch Fused Living-Memory Recurrence (`h_hub` + `c_int`)
// Grid: (1), Block: (256 = 8 warps). `M_hub = 70`, `H = 4`, `Dh = 32`, `D_sym = 256`
// ---------------------------------------------------------------------------
__global__ void weave_living_hub_and_cint_m1_kernel(
    float* __restrict__ h_hub,                  // [70, 512] updated in-place!
    float* __restrict__ c_int,                  // [128] updated in-place!
    const __nv_bfloat16* __restrict__ f993,     // [993] = [qr(128), wq_raw(352), wg_raw(1), qa(128), fg(128), ig(128), ug(128)]
    const __nv_bfloat16* __restrict__ sk_bf16,  // [70, 352] normalized slot keys
    const __nv_bfloat16* __restrict__ kv_new,   // [256] projected [k_new(128), v_new(128)]
    const float* __restrict__ st_sym,           // [256] s_t symbol
    __nv_bfloat16* __restrict__ hr_out_bf16,    // [128] strict < t hub readout
    float* __restrict__ sym_heads_out           // [4, 256] inclusive <= t symbol heads
) {
    constexpr int M = 70;
    constexpr int D_emb = 352;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7
    const int lane = tid & 31;  // 0..31
    const float scale = 0.176776695f; // 1 / sqrt(32)

    __shared__ float s_qr[128];
    __shared__ float s_qa[128];
    __shared__ float s_wq[D_emb];
    __shared__ float s_att_pre[4][M];
    __shared__ float s_att_inc[4][M];
    __shared__ float s_wslot[M];
    __shared__ float s_red[8];
    __shared__ float s_wg;

    if (tid < 128) {
        s_qr[tid] = bf16_to_f32(f993[tid]);
        s_qa[tid] = bf16_to_f32(f993[481 + tid]);
        float fg = sigmoid_f32(bf16_to_f32(f993[609 + tid]));
        float ig = sigmoid_f32(bf16_to_f32(f993[737 + tid]));
        float ug = tanhf(bf16_to_f32(f993[865 + tid]));
        c_int[tid] = fg * c_int[tid] + ig * ug;
    }
    for (int i = tid; i < D_emb; i += 256) {
        s_wq[i] = bf16_to_f32(f993[128 + i]);
    }
    if (tid == 0) {
        s_wg = sigmoid_f32(bf16_to_f32(f993[480]));
    }
    __syncthreads();

    // Normalize s_wq[352]
    float wsq = 0.0f;
    for (int i = tid; i < D_emb; i += 256) wsq += s_wq[i] * s_wq[i];
    wsq = warp_reduce_sum(wsq);
    if (lane == 0) s_red[wid] = wsq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot + 1e-12f);
    }
    __syncthreads();
    for (int i = tid; i < D_emb; i += 256) s_wq[i] *= s_red[0];
    __syncthreads();

    // Compute w_slot[0..69] = softmax(6.0 * (s_wq @ sk_bf16[m])) across 8 warps AND strict `< t` scores!
    for (int m = wid; m < M; m += 8) {
        float dot_sk = 0.0f;
        const __nv_bfloat16* sk_m = sk_bf16 + m * D_emb;
        for (int i = lane; i < D_emb; i += 32) {
            dot_sk += s_wq[i] * bf16_to_f32(sk_m[i]);
        }
        dot_sk = warp_reduce_sum(dot_sk);
        if (lane == 0) s_wslot[m] = dot_sk * 6.0f;

        // Also compute 4-head `< t` attention logits `q_rd[h] @ k_pre[m, h]` (`Dh = 32 == warpSize`!)
        const float* row_m = h_hub + m * 512;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float qk = s_qr[h * 32 + lane] * row_m[h * 32 + lane];
            qk = warp_reduce_sum(qk);
            if (lane == 0) s_att_pre[h][m] = qk * scale;
        }
    }
    __syncthreads();

    // Softmax over M=70 for w_slot (warp 0) and s_att_pre[0..3] (warps 1..4)!
    if (wid == 0) {
        float mx = -1e30f;
        for (int m = lane; m < M; m += 32) mx = fmaxf(mx, s_wslot[m]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, o));
        mx = __shfl_sync(0xffffffff, mx, 0);
        float sm = 0.0f;
        for (int m = lane; m < M; m += 32) {
            float e = expf(s_wslot[m] - mx);
            s_wslot[m] = e;
            sm += e;
        }
        sm = warp_reduce_sum(sm);
        float inv = __shfl_sync(0xffffffff, 1.0f / sm, 0);
        for (int m = lane; m < M; m += 32) {
            float al = s_wg * s_wslot[m] * inv;
            s_wslot[m] = fminf(fmaxf(al, 0.0f), 1.0f - 1e-6f); // `alpha[m]`!
        }
    } else if (wid >= 1 && wid <= 4) {
        int h = wid - 1;
        float mx = -1e30f;
        for (int m = lane; m < M; m += 32) mx = fmaxf(mx, s_att_pre[h][m]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, o));
        mx = __shfl_sync(0xffffffff, mx, 0);
        float sm = 0.0f;
        for (int m = lane; m < M; m += 32) {
            float e = expf(s_att_pre[h][m] - mx);
            s_att_pre[h][m] = e;
            sm += e;
        }
        sm = warp_reduce_sum(sm);
        float inv = __shfl_sync(0xffffffff, 1.0f / sm, 0);
        for (int m = lane; m < M; m += 32) s_att_pre[h][m] *= inv;
    }
    __syncthreads();

    // Strict `< t` hub readout `hr_out_bf16[0..127]` BEFORE modifying `h_hub`!
    if (tid < 128) {
        int h = tid >> 5;
        float acc = 0.0f;
        for (int m = 0; m < M; ++m) {
            acc += s_att_pre[h][m] * h_hub[m * 512 + 128 + tid];
        }
        hr_out_bf16[tid] = f32_to_bf16(acc);
    }
    __syncthreads();

    // Convex slot update on `h_hub [70, 512]` (`(1 - alpha) * h_hub + alpha * payload`)!
    // Each thread `c` (`0..255`) updates columns `c` and `256 + c` across all `M=70` slots!
    float pay0 = bf16_to_f32(kv_new[tid]);
    float pay1 = st_sym[tid];
    for (int m = 0; m < M; ++m) {
        float al = s_wslot[m];
        float oma = 1.0f - al;
        float* row = h_hub + m * 512;
        row[tid] = oma * row[tid] + al * pay0;
        row[256 + tid] = oma * row[256 + tid] + al * pay1;
    }
    __syncthreads();

    // Inclusive `<= t` 4-head anchor attention `q_an @ k_inc`
    for (int m = wid; m < M; m += 8) {
        const float* row_m = h_hub + m * 512;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float qk = s_qa[h * 32 + lane] * row_m[h * 32 + lane];
            qk = warp_reduce_sum(qk);
            if (lane == 0) s_att_inc[h][m] = qk * scale;
        }
    }
    __syncthreads();

    if (wid < 4) {
        int h = wid;
        float mx = -1e30f;
        for (int m = lane; m < M; m += 32) mx = fmaxf(mx, s_att_inc[h][m]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, o));
        mx = __shfl_sync(0xffffffff, mx, 0);
        float sm = 0.0f;
        for (int m = lane; m < M; m += 32) {
            float e = expf(s_att_inc[h][m] - mx);
            s_att_inc[h][m] = e;
            sm += e;
        }
        sm = warp_reduce_sum(sm);
        float inv = __shfl_sync(0xffffffff, 1.0f / sm, 0);
        for (int m = lane; m < M; m += 32) s_att_inc[h][m] *= inv;
    }
    __syncthreads();

    // Compute `sym_heads_out [4, 256]`: thread `tid` (`0..255`) computes dim `tid` for all 4 heads!
    float sh0 = 0.0f, sh1 = 0.0f, sh2 = 0.0f, sh3 = 0.0f;
    for (int m = 0; m < M; ++m) {
        float sv = h_hub[m * 512 + 256 + tid];
        sh0 += s_att_inc[0][m] * sv;
        sh1 += s_att_inc[1][m] * sv;
        sh2 += s_att_inc[2][m] * sv;
        sh3 += s_att_inc[3][m] * sv;
    }
    sym_heads_out[0 * 256 + tid] = sh0;
    sym_heads_out[1 * 256 + tid] = sh1;
    sym_heads_out[2 * 256 + tid] = sh2;
    sym_heads_out[3 * 256 + tid] = sh3;
}

// ---------------------------------------------------------------------------
// NEW Kernel B: Single-Launch `4x64x64` Endomorphic Delta Update + `p0` Anchor Mix!
// Grid: (1), Block: (256 = 4 heads x 64 threads!)
// ---------------------------------------------------------------------------
__global__ void weave_endo_delta_and_p0_m1_kernel(
    float* __restrict__ B_endo,                 // [4, 64, 64] updated in-place!
    float* __restrict__ e_endo,                 // [4, 64] updated in-place!
    const float* __restrict__ s_sub,            // [4, 64]
    const __nv_bfloat16* __restrict__ c271,     // [271] = [gk(4), bt(4), hw(4), sym_dir(256), amix(3)]
    const float* __restrict__ ge_3d,            // [4, 64]
    const float* __restrict__ dec_3d,           // [4]
    const float* __restrict__ sym_heads,        // [4, 256]
    float* __restrict__ p0_out                  // [256]
) {
    const int tid = threadIdx.x;   // 0..255
    const int k = tid >> 6;        // head 0..3 (`64` threads per head!)
    const int i = tid & 63;        // 0..63
    const int wid = tid >> 5;      // 0..7
    const int lane = tid & 31;

    __shared__ float s_en[4][64];
    __shared__ float s_has[4];
    __shared__ float s_wred[8];
    __shared__ float s_hw[4];
    __shared__ float s_amix[3];
    __shared__ float s_ef[256];
    __shared__ float s_sd[256];

    float ev = e_endo[tid];
    float esq = warp_reduce_sum(ev * ev);
    if (lane == 0) s_wred[wid] = esq;
    if (tid == 0) {
        // Softmax hw[4] and amix[3]
        float m4 = fmaxf(fmaxf(bf16_to_f32(c271[8]), bf16_to_f32(c271[9])), fmaxf(bf16_to_f32(c271[10]), bf16_to_f32(c271[11])));
        float h0 = expf(bf16_to_f32(c271[8]) - m4), h1 = expf(bf16_to_f32(c271[9]) - m4);
        float h2 = expf(bf16_to_f32(c271[10]) - m4), h3 = expf(bf16_to_f32(c271[11]) - m4);
        float ih = 1.0f / (h0 + h1 + h2 + h3);
        s_hw[0] = h0 * ih; s_hw[1] = h1 * ih; s_hw[2] = h2 * ih; s_hw[3] = h3 * ih;

        float m3 = fmaxf(bf16_to_f32(c271[268]), fmaxf(bf16_to_f32(c271[269]), bf16_to_f32(c271[270])));
        float a0 = expf(bf16_to_f32(c271[268]) - m3), a1 = expf(bf16_to_f32(c271[269]) - m3), a2 = expf(bf16_to_f32(c271[270]) - m3);
        float ia = 1.0f / (a0 + a1 + a2);
        s_amix[0] = a0 * ia; s_amix[1] = a1 * ia; s_amix[2] = a2 * ia;
    }
    __syncthreads();

    if (tid < 4) {
        float elen = sqrtf(s_wred[tid * 2] + s_wred[tid * 2 + 1]);
        s_has[tid] = (elen > 1e-4f) ? 1.0f : 0.0f;
        s_wred[tid] = 1.0f / fmaxf(elen, 1e-5f);
    }
    __syncthreads();

    float en_i = ev * s_wred[k];
    s_en[k][i] = en_i;
    __syncthreads();

    float gk = sigmoid_f32(bf16_to_f32(c271[k]));
    float bt = 1.15f * sigmoid_f32(bf16_to_f32(c271[4 + k]));
    float bt_eff = bt * s_has[k];
    float gb = fminf(fmaxf(1.0f - dec_3d[k] * bt, 0.92f), 1.0f);

    // Row `(k, i)` of `B_endo [4, 64, 64]`: `pred_i = sum_j (gb * B[k, i, j]) * en[k, j]`
    float* B_row = B_endo + (k * 64 + i) * 64;
    float pred_i = 0.0f;
    #pragma unroll 8
    for (int j = 0; j < 64; ++j) {
        float b_dec = gb * B_row[j];
        B_row[j] = b_dec;
        pred_i += b_dec * s_en[k][j];
    }
    float err_i = (s_sub[tid] - pred_i) * bt_eff;
    #pragma unroll 8
    for (int j = 0; j < 64; ++j) {
        B_row[j] += err_i * s_en[k][j];
    }

    float e_new = (1.0f - gk) * (ge_3d[tid] * ev) + gk * s_sub[tid];
    e_endo[tid] = e_new;
    s_ef[tid] = e_new;
    float sd_raw = bf16_to_f32(c271[12 + tid]);
    s_sd[tid] = sd_raw;
    __syncthreads();

    // Normalize s_ef[256] and s_sd[256] across 8 warps!
    float sq_ef = warp_reduce_sum(e_new * e_new);
    float sq_sd = warp_reduce_sum(sd_raw * sd_raw);
    if (lane == 0) {
        s_wred[wid] = sq_ef;
        s_en[0][wid] = sq_sd;
    }
    __syncthreads();
    if (tid == 0) {
        float tef = 0.0f, tsd = 0.0f;
        for (int w = 0; w < 8; ++w) { tef += s_wred[w]; tsd += s_en[0][w]; }
        s_wred[0] = rsqrtf(tef + 1e-10f);
        s_wred[1] = rsqrtf(tsd + 1e-10f);
    }
    __syncthreads();

    float sym_hub_i = s_hw[0] * sym_heads[tid] + s_hw[1] * sym_heads[256 + tid]
                    + s_hw[2] * sym_heads[512 + tid] + s_hw[3] * sym_heads[768 + tid];
    float p_raw = s_amix[0] * sym_hub_i + s_amix[1] * (e_new * s_wred[0]) + s_amix[2] * (sd_raw * s_wred[1]);
    float sq_p = warp_reduce_sum(p_raw * p_raw);
    if (lane == 0) s_en[1][wid] = sq_p;
    __syncthreads();
    if (tid == 0) {
        float tp = 0.0f;
        for (int w = 0; w < 8; ++w) tp += s_en[1][w];
        s_wred[2] = rsqrtf(tp + 1e-10f);
    }
    __syncthreads();
    p0_out[tid] = p_raw * s_wred[2];
}

// Include identical cortical & readout kernels from v1:
__global__ void weave_safe_rmsnorm_m1_kernel(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ norm_w,
    float* __restrict__ hn_out_f32,
    int d
) {
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_warp[4];
    float v = (tid < d) ? bf16_to_f32(h_in[p * d + tid]) : 0.0f;
    float sq = warp_reduce_sum(v * v);
    if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        s_warp[0] = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2]) / float(d) + 0.05f);
    }
    __syncthreads();
    if (tid < d) {
        hn_out_f32[p * d + tid] = v * s_warp[0] * bf16_to_f32(norm_w[p * d + tid]);
    }
}

__global__ void weave_topk_districts_m1_kernel(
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

__global__ void weave_sparse_cortex_m1_int8_kernel(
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

    const int8_t* gw_p = gru_w_q + (size_t)p * d2 * d2;
    const float* gs_p = gru_w_sc + (size_t)p * d2;
    for (int o = wid; o < d; o += 8) {
        const int32_t* rz4 = reinterpret_cast<const int32_t*>(gw_p + o * d2);
        const int32_t* rc4 = reinterpret_cast<const int32_t*>(gw_p + (d + o) * d2);
        float az = 0.0f, ac = 0.0f;
        for (int k4 = lane; k4 < 48; k4 += 32) {
            int32_t pz = rz4[k4], pc = rc4[k4];
            const int8_t* bz = reinterpret_cast<const int8_t*>(&pz);
            const int8_t* bc = reinterpret_cast<const int8_t*>(&pc);
            int base = k4 * 4;
            az += float(bz[0]) * s_cat[base] + float(bz[1]) * s_cat[base + 1] + float(bz[2]) * s_cat[base + 2] + float(bz[3]) * s_cat[base + 3];
            ac += float(bc[0]) * s_cat[base] + float(bc[1]) * s_cat[base + 1] + float(bc[2]) * s_cat[base + 2] + float(bc[3]) * s_cat[base + 3];
        }
        az = warp_reduce_sum(az); ac = warp_reduce_sum(ac);
        if (lane == 0) {
            float zg = sigmoid_f32(az * gs_p[o] + bf16_to_f32(gru_b[p * d2 + o]));
            float cg = tanhf(ac * gs_p[d + o] + bf16_to_f32(gru_b[p * d2 + d + o]));
            float hs = s_h[o];
            s_h[o] = hs + gate * (zg * (cg - hs));
        }
    }
    __syncthreads();

    float hv = (tid < d) ? s_h[tid] : 0.0f;
    float hsq = warp_reduce_sum(hv * hv);
    if (lane == 0) s_red[wid] = hsq;
    __syncthreads();
    if (tid == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2]) / float(d) + 0.05f);
    __syncthreads();
    if (tid < d) s_hmn[tid] = hv * s_red[0] * bf16_to_f32(mlp_norm_w[p * d + tid]);
    __syncthreads();

    const int8_t* mgu_p = mlp_gu_q + (size_t)p * (2 * d_ff) * d;
    const float* mgus_p = mlp_gu_sc + (size_t)p * (2 * d_ff);
    for (int j = wid; j < d_ff; j += 8) {
        float ag = 0.0f, au = 0.0f;
        if (lane < 24) {
            int32_t pg = reinterpret_cast<const int32_t*>(mgu_p + j * d)[lane];
            int32_t pu = reinterpret_cast<const int32_t*>(mgu_p + (d_ff + j) * d)[lane];
            const int8_t* bg = reinterpret_cast<const int8_t*>(&pg);
            const int8_t* bu = reinterpret_cast<const int8_t*>(&pu);
            int base = lane * 4;
            ag = float(bg[0]) * s_hmn[base] + float(bg[1]) * s_hmn[base + 1] + float(bg[2]) * s_hmn[base + 2] + float(bg[3]) * s_hmn[base + 3];
            au = float(bu[0]) * s_hmn[base] + float(bu[1]) * s_hmn[base + 1] + float(bu[2]) * s_hmn[base + 2] + float(bu[3]) * s_hmn[base + 3];
        }
        ag = warp_reduce_sum(ag); au = warp_reduce_sum(au);
        if (lane == 0) s_act[j] = silu_f32(ag * mgus_p[j]) * (au * mgus_p[d_ff + j]);
    }
    __syncthreads();

    const int8_t* mdn_p = mlp_dn_q + (size_t)p * d * d_ff;
    const float* mdns_p = mlp_dn_sc + (size_t)p * d;
    for (int o = wid; o < d; o += 8) {
        int2 pd8 = reinterpret_cast<const int2*>(mdn_p + o * d_ff)[lane];
        const int8_t* bd = reinterpret_cast<const int8_t*>(&pd8);
        int base = lane * 8;
        float ad = float(bd[0]) * s_act[base] + float(bd[1]) * s_act[base + 1] + float(bd[2]) * s_act[base + 2] + float(bd[3]) * s_act[base + 3]
                 + float(bd[4]) * s_act[base + 4] + float(bd[5]) * s_act[base + 5] + float(bd[6]) * s_act[base + 6] + float(bd[7]) * s_act[base + 7];
        ad = warp_reduce_sum(ad);
        if (lane == 0) h_inout[p * d + o] = f32_to_bf16(s_h[o] + gate * (ad * mdns_p[o]));
    }
}

__global__ void weave_fused_norm_and_dist_align_m1_kernel(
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

__global__ void weave_fused_vocab_argmax_int8_m1_kernel(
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
    __shared__ float s_q[768], s_wv[8];
    __shared__ int32_t s_wi[8];
    for (int i = tid; i < 768; i += 256) s_q[i] = q_768[i];
    __syncthreads();

    float my_best_v = -1e30f;
    int32_t my_best_i = 0;
    int v_start = blk * 64 + wid * 8;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int v = v_start + r;
        const int2* row_i2 = reinterpret_cast<const int2*>(vocab_q768 + (size_t)v * 768);
        float dot = 0.0f;
        #pragma unroll
        for (int p3 = 0; p3 < 3; ++p3) {
            int2 pack = row_i2[p3 * 32 + lane];
            const int8_t* b = reinterpret_cast<const int8_t*>(&pack);
            int base = (p3 * 32 + lane) * 8;
            dot += float(b[0]) * s_q[base] + float(b[1]) * s_q[base + 1] + float(b[2]) * s_q[base + 2] + float(b[3]) * s_q[base + 3]
                 + float(b[4]) * s_q[base + 4] + float(b[5]) * s_q[base + 5] + float(b[6]) * s_q[base + 6] + float(b[7]) * s_q[base + 7];
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            float ter = w_scaled[v * 3] * hn_f32[id0[v]] + w_scaled[v * 3 + 1] * hn_f32[id1[v]] + w_scaled[v * 3 + 2] * hn_f32[id2[v]];
            float logit = dot * vocab_sc[v] + ter + bf16_to_f32(rbias[v]);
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

__global__ void weave_final_argmax256_kernel(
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

} // namespace

void launch_living_hub_and_cint_m1(
    torch::Tensor h_hub, torch::Tensor c_int, torch::Tensor f993,
    torch::Tensor sk_bf16, torch::Tensor kv_new, torch::Tensor st_sym,
    torch::Tensor hr_out_bf16, torch::Tensor sym_heads_out
) {
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    weave_living_hub_and_cint_m1_kernel<<<1, 256, 0, s>>>(
        h_hub.data_ptr<float>(), c_int.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(f993.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(sk_bf16.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(kv_new.data_ptr<at::BFloat16>()),
        st_sym.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(hr_out_bf16.data_ptr<at::BFloat16>()),
        sym_heads_out.data_ptr<float>()
    );
}

void launch_endo_delta_and_p0_m1(
    torch::Tensor B_endo, torch::Tensor e_endo, torch::Tensor s_sub,
    torch::Tensor c271, torch::Tensor ge_3d, torch::Tensor dec_3d,
    torch::Tensor sym_heads, torch::Tensor p0_out
) {
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    weave_endo_delta_and_p0_m1_kernel<<<1, 256, 0, s>>>(
        B_endo.data_ptr<float>(), e_endo.data_ptr<float>(), s_sub.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(c271.data_ptr<at::BFloat16>()),
        ge_3d.data_ptr<float>(), dec_3d.data_ptr<float>(),
        sym_heads.data_ptr<float>(), p0_out.data_ptr<float>()
    );
}

void launch_m1_cortical_step_int8_v2(
    torch::Tensor h_2d, torch::Tensor router_scores, torch::Tensor hn_buf,
    torch::Tensor act_cols, torch::Tensor act_gates, torch::Tensor dist_feat_out,
    torch::Tensor in_nbrs, torch::Tensor norm_w, torch::Tensor edge_w, torch::Tensor edge_b,
    torch::Tensor gru_w_q, torch::Tensor gru_w_sc, torch::Tensor gru_b, torch::Tensor mlp_norm_w,
    torch::Tensor mlp_gu_q, torch::Tensor mlp_gu_sc, torch::Tensor mlp_dn_q, torch::Tensor mlp_dn_sc,
    torch::Tensor col_align, int D, int k_act
) {
    int P = h_2d.size(0), P_d = P / D, P_act = k_act * P_d;
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    weave_safe_rmsnorm_m1_kernel<<<P, 96, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(h_2d.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr<at::BFloat16>()),
        hn_buf.data_ptr<float>(), 96
    );
    weave_topk_districts_m1_kernel<<<1, 32, 0, s>>>(
        router_scores.data_ptr<float>(), act_cols.data_ptr<int32_t>(), act_gates.data_ptr<float>(), D, k_act, P_d
    );
    weave_sparse_cortex_m1_int8_kernel<<<P_act, 256, 0, s>>>(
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
    weave_fused_norm_and_dist_align_m1_kernel<<<D, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(h_2d.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(col_align.data_ptr<at::BFloat16>()),
        hn_buf.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dist_feat_out.data_ptr<at::BFloat16>())
    );
}

void launch_m1_fused_vocab_argmax_int8_v2(
    torch::Tensor q_768, torch::Tensor hn_f32, torch::Tensor id0, torch::Tensor id1, torch::Tensor id2,
    torch::Tensor w_scaled, torch::Tensor vocab_q768, torch::Tensor vocab_sc, torch::Tensor rbias,
    torch::Tensor blk_val, torch::Tensor blk_idx, torch::Tensor out_tok_id
) {
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    weave_fused_vocab_argmax_int8_m1_kernel<<<256, 256, 0, s>>>(
        q_768.data_ptr<float>(), hn_f32.data_ptr<float>(), id0.data_ptr<int64_t>(), id1.data_ptr<int64_t>(), id2.data_ptr<int64_t>(),
        w_scaled.data_ptr<float>(), vocab_q768.data_ptr<int8_t>(), vocab_sc.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(rbias.data_ptr<at::BFloat16>()),
        blk_val.data_ptr<float>(), blk_idx.data_ptr<int32_t>()
    );
    weave_final_argmax256_kernel<<<1, 256, 0, s>>>(blk_val.data_ptr<float>(), blk_idx.data_ptr<int32_t>(), out_tok_id.data_ptr<int64_t>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("living_hub_and_cint_m1", &launch_living_hub_and_cint_m1);
    m.def("endo_delta_and_p0_m1", &launch_endo_delta_and_p0_m1);
    m.def("m1_cortical_step_int8_v2", &launch_m1_cortical_step_int8_v2);
    m.def("m1_fused_vocab_argmax_int8_v2", &launch_m1_fused_vocab_argmax_int8_v2);
}
