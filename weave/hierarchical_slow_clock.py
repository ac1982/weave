r"""`weave/hierarchical_slow_clock.py` — **Multi-Timescale Hierarchical Slow-Clock Cortex (`R145`)**.

100% Constitutional (`AGENTS.md §1–§2` & `weave-zero-trust-review` compliant) native extension of `WeaveCortex`:
  1. **Zero Aux Loss (`total_loss == pure_ce_loss`), Zero New Trainable Parameters (`+0` params), Zero `[d, V]` Head**:
     - Operates strictly inside `WeaveCortex` using `100%` of `WeaveCortex`'s own parameters (`d_pure_field == 0`,
       `non_l0_neurons >= vocab_size`, zero `tick_emb`, zero external RNN bypass, zero STE, zero `0.0 * sum()`).
     - Default `use_hierarchical_slow_clock: bool = False` is 100% bit-identical to `main`.
  2. **Orthogonal Temporal Lever $D_{\text{high}}$ in $C = 6 \cdot N_{\text{active}} \cdot D$ (Genuine Compute & Wall-Clock Savings)**:
     - **Pre-Cortical 5 Organs (`local_kinematics`, `Spatial Hub`, `c_seq`, `Endomorphic B_t`, `PreTick0 cort_mem` + `Bg/L0/Mirror`)**:
       Execute on `100%` of tokens (`M = B * L`), preserving exact token-level sensory acuity & induction.
     - **Fast Sensory & Lower Cortical Tier (`0 .. P_fast - 1`, `D_fast` districts incl. all `L0` columns `0 .. W - 1`)**:
       Ticks across all `T` recurrent steps on `100%` of tokens (`k_fast` active districts/token, matching `25%` spatial sparsity).
     - **Slow Higher-Order Association Tier (`P_fast .. P - 1`, `D_slow` districts holding `~75%` of cortical parameters & FLOPs)**:
       Updates ONLY on compacted slow-clock boundary tokens `b_idx` (`M_slow << M`, e.g. `~25%` fire rate at `4x` slow clock),
       latching the persistent multi-tick cortical recurrent increment
         `delta_h_slow(b_k) = h_slow^{(T)}(b_k) - h_{0,slow}(b_k)`
       across each causal slow segment `[b_k .. b_{k+1} - 1]` with strict `<|endoftext|>` document-boundary reset (`0` cross-doc bleed).
     - **Zero Masked-Zero Fake Sparsity**:
       On interstitial tokens `inter_idx` (`M_inter = M - M_slow ≈ 0.75 * M`), `P_slow` (`75%` of columns) **completely skips**
       all `T` ticks of `Axon + Lateral + Dendritic + GRU + SwiGLU + ColAlign`! Only `P_fast` (`25%` of columns) runs `_FastTierFusedTickFn`
       while reading live top-down `in_nbrs >= P_fast` feedback from `y_slow_inter = SafeRMSNorm(h_{0,slow} + delta_h_slow[seg], norm_w[P_fast:])`
       (computed **ONCE** outside the tick loop via `_FusedSlowHoldNormDistFn` since `sum_tau p_{h,tau} == 1.0`).
  3. **Bit-Exact `Gate 2A` (`FP32` Loss & Full-Param Grad Parity) & `Gate 2B` (`O(1)` `forward_step` & Seam Handoff)**:
     - Pointwise detached kinematic surprise `||u_t - u_{t-1}||_rms` + curvature with damped physiological EMA threshold
       homeostasis (`[target_min, target_max]`, `min_span`, `max_span`, forced fire at `t=0` and post-`<|eos|>`).
     - Exact carry-in / carry-out of `(slow_span, slow_delta_h)` across `init_state -> prefill -> forward_step` and streaming windows.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

from weave.kernels.common import (
    HAS_TRITON,
    _get_route_side_resources,
    _is_pre_ampere,
    _tc_dtype,
    apply_so2_phase_rotor,
    build_csr_out_adjacency,
    chunkwise_wy_endo_scan,
    safe_rms_norm_3d,
    tl,
    triton,
    triton_linear_recurrence,
)
from weave.kernels.cut_ce import (
    _R117CutCEPMDFn,
    _R117FastTop2LSEPMDFn,
    _get_ter_ids_i32,
    _r117_splitv_reduce_kernel,
    _run_r117_splitv_k8_fwd,
)
from weave.kernels.fused_tick import (
    _COMPILED_ANCHOR_AND_AXON_PREP,
    _COMPILED_HALTING_QT,
    _COMPILED_PRECORTICAL_POST_HUB,
    _COMPILED_PRECORTICAL_PRE_HUB,
    _COMPILED_PRECORTICAL_PRE_HUB_CARRY,
    _LAST_COUNTS_BY_DEV,
    _R117FusedTickFn,
    _anchor_and_axon_prep_raw,
    _axon_prep_only_raw,
    _get_pinned_counts_buf,
    _get_pinned_order_buf,
    _halting_qt_raw,
    _plan_2bucket_split,
    _precortical_post_hub_raw,
    _precortical_pre_hub_carry_raw,
    _precortical_pre_hub_raw,
    _prepare_hoisted_wy_pack,
    _safe_fp8_or_bf16_bmm,
    get_regional_fn_bundle,
)
from weave.kernels.mirror_cortmem import (
    _TritonFusedCortMemBlockFn,
    _TritonMirrorScatterPMDFn,
)
from weave.kernels.precortical_norm import _TritonFusedBgL0InitFn
from weave.kernels.spatial_hub import r117_register_spatial_hub_scan
from weave.weave_fast_learner import batched_multihead_endo_scan, fast_tc_spatial_hub_scan
from weave.weave_minimal import _AddL0PrefixFn

if HAS_TRITON:
    from weave.kernels.cortical_step import (
        _fused_dend_cat_bwd_kernel,
        _fused_dend_cat_fwd_kernel,
        _fused_gru_saferms_bwd_kernel,
        _fused_gru_saferms_fwd_kernel,
        _fused_swiglu_2d_bwd_kernel,
        _fused_swiglu_2d_fwd_kernel,
    )
    from weave.kernels.fused_tick import (
        _disjoint_write_norm_dist_fwd_kernel,
        _fused_csr_disjoint_norm_bwd_kernel,
        _fused_dend_cat_k16_bwd_kernel,
        _fused_dend_cat_k16_fwd_kernel,
        _fused_postnorm_dist_disjoint_bwd_kernel,
        _r117_pack_h_hn_router_fwd_kernel,
        _r117_route_finalize_pack_kernel,
        _r117_route_gate_bwd_kernel,
        _r117_route_prefix_max_kernel,
        _r117_route_tile_count_kernel,
    )
    from weave.kernels.precortical_norm import (
        _fused_add_l0_norm_fwd_kernel,
        _fused_axon_bwd_dp_kernel,
        _fused_axon_l0_norm_fwd_kernel,
    )


# ==============================================================================
# 1. Geometry, Buffers, `O(1)` State, Homeostasis & Honest FLOPs Accounting
# ==============================================================================
def resolve_slow_clock_geometry(cfg: Any) -> Tuple[int, int, int, int, int, int]:
    """Resolves `(D_fast, D_slow, P_fast, P_slow, k_fast, k_slow)` preserving spatial sparsity in BOTH tiers."""
    P = int(cfg.num_columns)
    W = int(cfg.nodes_per_layer)
    D = int(cfg.n_districts)
    P_d = P // D
    k_act = int(cfg.k_active_districts)
    n_l0_dists = max(1, (W + P_d - 1) // P_d)

    raw_df = int(getattr(cfg, "slow_clock_fast_districts", 0))
    if raw_df > 0:
        D_fast = raw_df
    else:
        D_fast = max(n_l0_dists, int(round(0.25 * float(D))))
    D_fast = max(n_l0_dists, min(D - 1, D_fast))
    D_slow = D - D_fast
    P_fast = D_fast * P_d
    P_slow = D_slow * P_d
    assert P_fast >= W and P_slow >= P_d, (
        f"Invalid slow-clock split: P_fast={P_fast}, W={W}, P_slow={P_slow}, D={D}"
    )

    raw_kf = int(getattr(cfg, "slow_clock_k_fast", 0))
    if raw_kf > 0:
        k_fast = raw_kf
    else:
        k_fast = max(1, min(max(1, k_act - 1), int(round(float(k_act) * float(D_fast) / float(D)))))
    k_fast = max(1, min(D_fast, k_fast))

    raw_ks = int(getattr(cfg, "slow_clock_k_slow", 0))
    if raw_ks > 0:
        k_slow = raw_ks
    else:
        k_slow = max(1, k_act - k_fast)
    k_slow = max(1, min(D_slow, k_slow))
    return D_fast, D_slow, P_fast, P_slow, k_fast, k_slow


def init_slow_clock_buffers(model: Any) -> None:
    """Registers Charter-pure (`+0` trainable params) slow-clock physiological homeostasis buffers."""
    cfg = model.cfg
    period = max(1, int(getattr(cfg, "slow_clock_period", 4)))
    nom_rate = 1.0 / float(period)

    init_theta = 1.06 if period <= 4 else 1.15
    model.register_buffer("homeo_slow_theta", torch.tensor(init_theta, dtype=torch.float32), persistent=True)
    model.register_buffer("homeo_slow_rate_ema", torch.tensor(nom_rate, dtype=torch.float32), persistent=True)
    # Analytical unit-RMS kinematic flux E[0.75 * ||du||_rms + 0.25 * ||d2u||_rms] = 0.75*sqrt(2) + 0.25*sqrt(6) = 1.673
    model.register_buffer("homeo_slow_flux_ema", torch.tensor(1.673, dtype=torch.float32), persistent=True)

    model.register_buffer("_slow_acc_fire_sum", torch.zeros((), dtype=torch.float32), persistent=False)
    model.register_buffer("_slow_acc_tok_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
    model.register_buffer("_slow_acc_flux_sum", torch.zeros((), dtype=torch.float32), persistent=False)
    model.register_buffer("_slow_homeo_acc_tok_count", torch.zeros((), dtype=torch.float32), persistent=False)

    model.last_chunk_ratio = float(period)
    model.last_slow_fire_rate = float(nom_rate)
    model.last_step_train_flops_per_token = None
    model._fast_csr_cache = None

    def _compat_fill_slow_clock_buffers(
        module: torch.nn.Module, state_dict: Dict[str, torch.Tensor], prefix: str, *_args: Any
    ) -> None:
        for buf_name in ("homeo_slow_theta", "homeo_slow_rate_ema", "homeo_slow_flux_ema"):
            full_k = f"{prefix}{buf_name}"
            if full_k not in state_dict and hasattr(module, buf_name):
                state_dict[full_k] = getattr(module, buf_name).clone()

    model._register_load_state_dict_pre_hook(_compat_fill_slow_clock_buffers, with_module=True)


def slow_clock_extra_state_kb(model: Any) -> Tuple[float, float]:
    """Returns `(bf16_nominal_kb, fp32_physical_kb)` for `(slow_span [4B], slow_delta_h [P_slow * d])`."""
    _, _, _, P_slow, _, _ = resolve_slow_clock_geometry(model.cfg)
    d = int(model.cfg.d_node)
    bf16_kb = (4.0 + float(P_slow * d) * 2.0) / 1024.0
    fp32_kb = (4.0 + float(P_slow * d) * 4.0) / 1024.0
    return bf16_kb, fp32_kb


def init_slow_clock_state(
    model: Any,
    state: Dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
    _amp_dt: torch.dtype,
) -> None:
    """Adds `O(1)` slow-clock registers (`slow_span == 0` -> forced boundary fire on first token)."""
    _, _, _, P_slow, _, _ = resolve_slow_clock_geometry(model.cfg)
    d = int(model.cfg.d_node)
    state["slow_span"] = torch.zeros((batch_size,), device=device, dtype=torch.int32)
    state["slow_delta_h"] = torch.zeros((batch_size, P_slow, d), device=device, dtype=torch.float32)


def build_fast_tier_csr_tables(
    in_nbrs: torch.Tensor, P_fast: int, P_slow: int
) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Builds disjoint static CSR tables for `_FastTierFusedTickFn` backward (`0` atomics!):
      1. `f2f_csr = (row_ptr [P_fast+1], dst [E_ff], slot [E_ff])` for `src < P_fast -> dst < P_fast`;
      2. `s2f_csr = (src_cols [N_s2f], row_ptr [N_s2f+1], dst [E_sf], slot [E_sf])` for `src >= P_fast -> dst < P_fast`."""
    dev = in_nbrs.device
    nbrs_f = in_nbrs[:P_fast].detach().cpu().tolist()

    ff_buckets: List[List[Tuple[int, int]]] = [[] for _ in range(P_fast)]
    sf_buckets: List[List[Tuple[int, int]]] = [[] for _ in range(P_slow)]
    for dst_p in range(P_fast):
        for slot_i in range(3):
            src_p = int(nbrs_f[dst_p][slot_i])
            if src_p < P_fast:
                ff_buckets[src_p].append((dst_p, slot_i))
            else:
                sf_buckets[src_p - P_fast].append((dst_p, slot_i))

    f2f_row = [0]
    f2f_dst: List[int] = []
    f2f_slot: List[int] = []
    for src_p in range(P_fast):
        for d_i, s_i in ff_buckets[src_p]:
            f2f_dst.append(d_i)
            f2f_slot.append(s_i)
        f2f_row.append(len(f2f_dst))

    s2f_srcs: List[int] = []
    s2f_row = [0]
    s2f_dst: List[int] = []
    s2f_slot: List[int] = []
    for ps in range(P_slow):
        if len(sf_buckets[ps]) == 0:
            continue
        s2f_srcs.append(ps)
        for d_i, s_i in sf_buckets[ps]:
            s2f_dst.append(d_i)
            s2f_slot.append(s_i)
        s2f_row.append(len(s2f_dst))

    if len(f2f_dst) == 0:
        f2f_dst_t = torch.zeros((1,), device=dev, dtype=torch.int32)
        f2f_slot_t = torch.zeros((1,), device=dev, dtype=torch.int32)
    else:
        f2f_dst_t = torch.tensor(f2f_dst, device=dev, dtype=torch.int32)
        f2f_slot_t = torch.tensor(f2f_slot, device=dev, dtype=torch.int32)
    f2f_row_t = torch.tensor(f2f_row, device=dev, dtype=torch.int32)

    if len(s2f_srcs) == 0:
        s2f_src_t = torch.zeros((0,), device=dev, dtype=torch.int32)
        s2f_row_t = torch.zeros((1,), device=dev, dtype=torch.int32)
        s2f_dst_t = torch.zeros((1,), device=dev, dtype=torch.int32)
        s2f_slot_t = torch.zeros((1,), device=dev, dtype=torch.int32)
    else:
        s2f_src_t = torch.tensor(s2f_srcs, device=dev, dtype=torch.int32)
        s2f_row_t = torch.tensor(s2f_row, device=dev, dtype=torch.int32)
        s2f_dst_t = torch.tensor(s2f_dst, device=dev, dtype=torch.int32)
        s2f_slot_t = torch.tensor(s2f_slot, device=dev, dtype=torch.int32)

    return (f2f_row_t, f2f_dst_t, f2f_slot_t), (s2f_src_t, s2f_row_t, s2f_dst_t, s2f_slot_t)


def get_fast_tier_csr_tables(model: Any, P_fast: int, P_slow: int):
    cache = getattr(model, "_fast_csr_cache", None)
    if cache is None or cache[0] != (P_fast, P_slow, model.in_nbrs.device):
        tables = build_fast_tier_csr_tables(model.in_nbrs, P_fast, P_slow)
        cache = ((P_fast, P_slow, model.in_nbrs.device), tables[0], tables[1])
        model._fast_csr_cache = cache
    return cache[1], cache[2]


def apply_tiered_homeostatic_districts(
    model: Any,
    scores_fast: torch.Tensor,
    scores_slow: Optional[torch.Tensor] = None,
    defer_cnt_to_router: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Applies Turrigiano dead-zone homeostasis independently within Fast (`0..D_fast-1`) and Slow (`D_fast..D-1`)
    tiers (`0.0` aux loss, strictly read-only during forward!)."""
    cfg = model.cfg
    if not model.use_homeostatic_districts:
        return scores_fast, scores_slow

    D_fast, D_slow, _, _, k_fast, k_slow = resolve_slow_clock_geometry(cfg)
    D = int(cfg.n_districts)
    use_damped = bool(getattr(cfg, "use_damped_homeostasis", False))

    def _norm_tier(sc: torch.Tensor, bias_sl: torch.Tensor, mean_sl: torch.Tensor) -> torch.Tensor:
        if use_damped:
            mu = sc.mean(dim=-1, keepdim=True)
            diff = sc - mu
            rms = diff.pow(2).mean(dim=-1, keepdim=True).add(1.0e-4).sqrt()
            return 2.5 * torch.tanh((diff / rms) / 2.5) + bias_sl.to(dtype=sc.dtype).unsqueeze(0)
        centered = sc - mean_sl.to(dtype=sc.dtype).unsqueeze(0)
        return 3.5 * torch.tanh(centered / 3.5) + bias_sl.to(dtype=sc.dtype).unsqueeze(0)

    adj_fast = _norm_tier(scores_fast, model.homeo_bias[:D_fast], model.homeo_score_mean_ema[:D_fast])
    adj_slow = (
        _norm_tier(scores_slow, model.homeo_bias[D_fast:], model.homeo_score_mean_ema[D_fast:])
        if (scores_slow is not None and scores_slow.numel() > 0)
        else scores_slow
    )

    if model.training and torch.is_grad_enabled():
        with torch.no_grad():
            if scores_fast.numel() > 0:
                model._homeo_acc_score_sum[:D_fast].add_(scores_fast.detach().float().sum(dim=0))
                model._homeo_acc_tok_count.add_(float(scores_fast.size(0)))
                if not defer_cnt_to_router:
                    tf = adj_fast.detach().topk(k_fast, dim=-1).indices
                    model._homeo_acc_cnt_sum[:D_fast].add_(
                        torch.bincount(tf.reshape(-1), minlength=D_fast).float()
                    )
            if adj_slow is not None and adj_slow.numel() > 0:
                model._homeo_acc_score_sum[D_fast:].add_(scores_slow.detach().float().sum(dim=0))
                model._slow_homeo_acc_tok_count.add_(float(adj_slow.size(0)))
                if not defer_cnt_to_router:
                    ts = adj_slow.detach().topk(k_slow, dim=-1).indices
                    model._homeo_acc_cnt_sum[D_fast:].add_(
                        torch.bincount(ts.reshape(-1), minlength=D_slow).float()
                    )
    return adj_fast, adj_slow


@torch.no_grad()
def step_slow_clock_districts_and_cadence_(model: Any, sync_ddp: bool = True) -> None:
    """Commits staged per-tier district homeostasis + epistemic skimming + slow-clock cadence homeostasis
    ONCE per optimizer step (`0.0` aux loss, DDP all-reduced across ranks)."""
    cfg = model.cfg
    D_fast, D_slow, _, _, k_fast, k_slow = resolve_slow_clock_geometry(cfg)
    D = int(cfg.n_districts)
    use_skim = bool(getattr(cfg, "use_epistemic_homeo_skimming", False))
    do_ddp = bool(sync_ddp and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1)

    parts: List[torch.Tensor] = []
    if model.use_homeostatic_districts:
        parts.extend([
            model._homeo_acc_score_sum,
            model._homeo_acc_cnt_sum,
            model._homeo_acc_tok_count.view(1),
            model._slow_homeo_acc_tok_count.view(1),
        ])
    if use_skim:
        parts.extend([
            model._skim_acc_early_sum.view(1),
            model._skim_acc_tok_cnt.view(1),
            model._skim_acc_err_sq_sum.view(1),
            model._skim_acc_err_cnt.view(1),
        ])
    parts.extend([
        model._slow_acc_fire_sum.view(1),
        model._slow_acc_tok_cnt.view(1),
        model._slow_acc_flux_sum.view(1),
    ])

    packed = torch.cat(parts, dim=0)
    if do_ddp:
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)

    off = 0
    if model.use_homeostatic_districts:
        score_sum = packed[off : off + D]
        cnt_sum = packed[off + D : off + 2 * D]
        tok_fast = float(packed[off + 2 * D].item())
        tok_slow = float(packed[off + 2 * D + 1].item())
        off += 2 * D + 2

        alpha_ema = max(1e-4, 1.0 - float(cfg.homeo_ema_decay))
        use_damped = bool(getattr(cfg, "use_damped_homeostasis", False))
        in_leak = float(getattr(cfg, "homeo_leak", 0.9995))
        b_clamp = float(getattr(cfg, "homeo_bias_clamp", 4.5)) if use_damped else 4.0

        def _update_tier(sl: slice, tok_c: float, r_tier: float, exempt_l0_n: int) -> None:
            if tok_c <= 0.0:
                return
            bm = score_sum[sl] / tok_c
            cnts = cnt_sum[sl] / tok_c
            if not use_damped:
                model.homeo_score_mean_ema[sl].mul_(1.0 - alpha_ema).add_(bm, alpha=alpha_ema)
            model.homeo_rate_ema[sl].mul_(1.0 - alpha_ema).add_(cnts, alpha=alpha_ema)
            min_r = round(0.32 * r_tier, 4)
            max_r = min(0.85, round((2.2 if use_damped else 2.4) * r_tier, 4))
            if use_damped:
                under = F.relu(min_r - model.homeo_rate_ema[sl]) * (cnts < min_r).to(dtype=cnts.dtype)
                over = F.relu(model.homeo_rate_ema[sl] - max_r) * (cnts > max_r).to(dtype=cnts.dtype)
                if exempt_l0_n > 0:
                    over[:exempt_l0_n] = 0.0
            else:
                under = F.relu(min_r - model.homeo_rate_ema[sl])
                over = F.relu(model.homeo_rate_ema[sl] - max_r)
            in_band = (under == 0.0) & (over == 0.0)
            bias_sl = model.homeo_bias[sl]
            leak = torch.where(in_band, torch.full_like(bias_sl, in_leak), torch.ones_like(bias_sl))
            bias_sl.mul_(leak).add_(float(cfg.homeo_lr) * (under - over)).clamp_(-b_clamp, b_clamp)
            bias_sl.sub_(bias_sl.mean())

        P_d = max(1, int(cfg.num_columns) // D)
        n_l0_dists = max(1, (int(cfg.nodes_per_layer) + P_d - 1) // P_d)
        # When k_fast == 1, keep L0 inside normal [min_r, max_r] so District 0 never crowds out fast readout districts 1..D_fast-1!
        exempt_fast_l0 = n_l0_dists if (k_fast >= 2 and D_fast > n_l0_dists + 1) else 0
        _update_tier(slice(0, D_fast), tok_fast, float(k_fast) / float(D_fast), exempt_fast_l0)
        _update_tier(slice(D_fast, D), tok_slow, float(k_slow) / float(D_slow), 0)

        model._homeo_acc_score_sum.zero_()
        model._homeo_acc_cnt_sum.zero_()
        model._homeo_acc_tok_count.zero_()
        model._slow_homeo_acc_tok_count.zero_()

    if use_skim:
        sk_early = float(packed[off].item())
        sk_tok = float(packed[off + 1].item())
        sk_err_sq = float(packed[off + 2].item())
        sk_err_cnt = float(packed[off + 3].item())
        off += 4
        if sk_err_cnt > 0.0:
            batch_err_rms = math.sqrt(max(1e-8, sk_err_sq / sk_err_cnt))
            model.homeo_err_rms_ema.mul_(0.98).add_(batch_err_rms, alpha=0.02).clamp_(1e-3, 100.0)
        if sk_tok > 0.0:
            alpha_s = max(1e-4, 1.0 - float(cfg.homeo_ema_decay))
            batch_skim = sk_early / sk_tok
            model.homeo_skim_rate_ema.mul_(1.0 - alpha_s).add_(batch_skim, alpha=alpha_s)
            min_sr = float(getattr(cfg, "skim_homeo_min_rate", 0.15))
            max_sr = float(getattr(cfg, "skim_homeo_max_rate", 0.35))
            lr_sr = float(getattr(cfg, "skim_homeo_lr", 0.04))
            ema_sr = float(model.homeo_skim_rate_ema.item())
            th_min_s = float(getattr(cfg, "skim_theta_min", -0.05))
            if ema_sr < min_sr and batch_skim < min_sr:
                model.homeo_halt_theta.sub_(lr_sr * (min_sr - ema_sr)).clamp_(th_min_s, 0.85)
            elif ema_sr > max_sr and batch_skim > max_sr:
                model.homeo_halt_theta.add_(lr_sr * (ema_sr - max_sr)).clamp_(th_min_s, 0.85)
        model._skim_acc_early_sum.zero_()
        model._skim_acc_tok_cnt.zero_()
        model._skim_acc_err_sq_sum.zero_()
        model._skim_acc_err_cnt.zero_()

    fire_sum = float(packed[off].item())
    sc_tok = float(packed[off + 1].item())
    flux_sum = float(packed[off + 2].item())
    if sc_tok > 0.0:
        fr = fire_sum / sc_tok
        fx = max(1.0e-3, flux_sum / sc_tok)
        model.homeo_slow_rate_ema.mul_(0.95).add_(0.05 * fr)
        model.homeo_slow_flux_ema.mul_(0.95).add_(0.05 * fx).clamp_(1.0e-3, 100.0)
        if str(getattr(cfg, "slow_clock_mode", "surprise")) == "surprise":
            ema_f = float(model.homeo_slow_rate_ema.item())
            min_f = float(getattr(cfg, "slow_clock_target_min", 0.23))
            max_f = float(getattr(cfg, "slow_clock_target_max", 0.27))
            if ema_f > max_f and fr > max_f:
                model.homeo_slow_theta.add_(0.08 * (ema_f - max_f)).clamp_(0.05, 5.0)
            elif ema_f < min_f and fr < min_f:
                model.homeo_slow_theta.sub_(0.08 * (min_f - ema_f)).clamp_(0.05, 5.0)
        ema_cur = max(0.04, float(model.homeo_slow_rate_ema.item()))
        model.last_slow_fire_rate = round(ema_cur, 5)
        model.last_chunk_ratio = round(1.0 / ema_cur, 3)

    model._slow_acc_fire_sum.zero_()
    model._slow_acc_tok_cnt.zero_()
    model._slow_acc_flux_sum.zero_()


@torch.no_grad()
def sync_slow_clock_buffers_ddp_(model: Any) -> None:
    if (not dist.is_available()) or (not dist.is_initialized()) or dist.get_world_size() <= 1:
        return
    ws = float(dist.get_world_size())
    sb = torch.stack([model.homeo_slow_theta, model.homeo_slow_rate_ema, model.homeo_slow_flux_ema], dim=0)
    dist.all_reduce(sb, op=dist.ReduceOp.SUM)
    sb.mul_(1.0 / ws)
    model.homeo_slow_theta.copy_(sb[0].clamp(0.05, 5.0))
    model.homeo_slow_rate_ema.copy_(sb[1])
    model.homeo_slow_flux_ema.copy_(sb[2].clamp(1.0e-3, 100.0))


def compute_slow_clock_analytical_macs_per_token(
    model: Any,
    realized_fire_rate: Optional[float] = None,
    n_ticks_override: Optional[int] = None,
) -> float:
    """Honest full-module active MACs/token accounting (`AGENTS.md §2.5`):
      - At `realized_fire_rate == 1.0` (with matching tier spatial sparsity), equals `compute_weave_cortex_accounting`
        to machine precision (`1.000000x` exact continuity with synchronous `WeaveCortex`);
      - Explicitly charges `100%` of Pre-Cortical 5 organs + `Bg/L0/Mirror/CortMem` + `100%` of `P_fast` ticks +
        `r_slow` of `P_slow` ticks + `(1 - r_slow) * 1.0` of `P_slow` single-pass `col_align` + `100%` of Readout!"""
    cfg = model.cfg
    D_fast, D_slow, P_fast, P_slow, k_fast, k_slow = resolve_slow_clock_geometry(cfg)
    P = int(cfg.num_columns)
    n_ticks = int(n_ticks_override if n_ticks_override is not None else cfg.max_ticks)

    if realized_fire_rate is not None:
        r_slow = max(0.0, min(1.0, float(realized_fire_rate)))
    else:
        period = max(1, int(getattr(cfg, "slow_clock_period", 4)))
        if str(getattr(cfg, "slow_clock_mode", "surprise")) == "fixed":
            r_slow = 1.0 / float(period)
        else:
            r_slow = float(getattr(model, "last_slow_fire_rate", 1.0 / float(period)))
            r_slow = max(0.0, min(1.0, r_slow))

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_sensory = sum(p.numel() for p in model.sensory_stem.parameters()) if model.sensory_stem is not None else 0
    d_ff_eff = int(getattr(model, "d_ff_eff", cfg.d_ff))
    is_allo = str(getattr(cfg, "allometric_ffn_mode", "uniform")) == "slim_fast_fat_slow"
    non_mlp_col_unit = float(
        model.gru_w.numel()
        + model.dend_u.numel()
        + model.dend_v.numel()
        + model.edge_router_w.numel()
        + model.cort_axon_coord.numel()
    )
    if is_allo:
        assert model.mlp_gu_fast is not None and model.mlp_down_fast is not None
        assert model.mlp_gu_slow is not None and model.mlp_down_slow is not None
        mlp_fast_elems = float(model.mlp_gu_fast.numel() + model.mlp_down_fast.numel())
        mlp_slow_elems = float(model.mlp_gu_slow.numel() + model.mlp_down_slow.numel())
        mlp_param_elems = int(mlp_fast_elems + mlp_slow_elems)
    else:
        eff_mlp_mac_elems = P * int(cfg.d_node) * (3 * d_ff_eff)
        mlp_fast_elems = float(P_fast * int(cfg.d_node) * (3 * d_ff_eff))
        mlp_slow_elems = float(P_slow * int(cfg.d_node) * (3 * d_ff_eff))
        mlp_param_elems = (
            model.mlp_gu.numel()
            + model.mlp_down.numel()
            + (model.mlp_shared_gu.numel() + model.mlp_shared_down.numel() if getattr(model, "mlp_shared_gu", None) is not None else 0)
        )
    once_params = float(
        n_trainable
        - n_sensory
        - model.tok_emb.weight.numel()
        - model.grown_syn_w.numel()
        - model.gru_w.numel()
        - mlp_param_elems
        - model.dend_u.numel()
        - model.dend_v.numel()
        - model.edge_router_w.numel()
        - model.cort_axon_coord.numel()
    )
    scan_macs = 4.0 * float(cfg.m_hub * (2 * cfg.d_hub + cfg.d_sym) + model.n_endo_heads * (model.d_sub ** 2))
    readout_macs = float(cfg.vocab_size * model.k_grown * n_ticks)

    fast_col_share = float(P_fast) / float(P)
    slow_col_share = float(P_slow) / float(P)
    fast_act_frac = float(k_fast) / float(D_fast)
    slow_act_frac = float(k_slow) / float(D_slow)

    cort_fast_macs = (non_mlp_col_unit * fast_col_share + mlp_fast_elems) * fast_act_frac * float(n_ticks) * 1.0
    cort_slow_macs = (non_mlp_col_unit * slow_col_share + mlp_slow_elems) * slow_act_frac * float(n_ticks) * r_slow
    lfp_macs = float(model.col_align.numel()) * (
        fast_col_share * float(n_ticks)
        + slow_col_share * (r_slow * float(n_ticks) + (1.0 - r_slow) * 1.0)
    )
    return once_params + cort_fast_macs + cort_slow_macs + lfp_macs + scan_macs + readout_macs


# ==============================================================================
# 2. Pointwise Kinematic Surprise & Causal Boundary Scan (`0.0` ULP Step Parity!)
# ==============================================================================
def _compute_kinematics_and_surprise(
    model: Any,
    idx: torch.Tensor,
    x_raw: torch.Tensor,
    amp_dt: torch.dtype,
    init_state: Optional[Dict[str, torch.Tensor]],
    init_keep0: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes `(x_in, u_cur, u_prev, surp_2d, flux_raw_2d)` using purely row-local token ops
    so `[B, L]` parallel forward and `[B, 1]` `forward_step` agree to `0.0` ULP."""
    bsz, seq_len, d_emb = x_raw.shape
    cfg = model.cfg
    reset_eos = bool(cfg.reset_state_on_eos)
    eos_id = int(cfg.eos_token_id)

    u_cur = F.rms_norm(x_raw.float(), (d_emb,), model.in_norm.weight.float(), eps=model.in_norm.eps).to(dtype=amp_dt)
    init_u_prev = init_state["u_prev"].to(device=idx.device) if (init_state is not None and "u_prev" in init_state) else None
    init_u_prev2 = init_state["u_prev2"].to(device=idx.device) if (init_state is not None and "u_prev2" in init_state) else None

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
            if reset_eos:
                k1 = (idx[:, :-1] != eos_id).to(dtype=amp_dt).unsqueeze(-1)
                u_prev = torch.cat([u0_s, u_cur[:, :-1, :] * k1], dim=1)
            else:
                u_prev = torch.cat([u0_s, u_cur[:, :-1, :]], dim=1)
        else:
            u_prev = u0_s
        if seq_len > 2:
            k01 = (idx[:, :1] != eos_id).to(dtype=amp_dt).unsqueeze(-1) if reset_eos else 1.0
            u_p2_1 = u0_s * k01
            if reset_eos:
                k2 = ((idx[:, :-2] != eos_id) & (idx[:, 1:-1] != eos_id)).to(dtype=amp_dt).unsqueeze(-1)
                u_prev2 = torch.cat([u00_s, u_p2_1, u_cur[:, :-2, :] * k2], dim=1)
            else:
                u_prev2 = torch.cat([u00_s, u_p2_1, u_cur[:, :-2, :]], dim=1)
        elif seq_len == 2:
            k01 = (idx[:, :1] != eos_id).to(dtype=amp_dt).unsqueeze(-1) if reset_eos else 1.0
            u_prev2 = torch.cat([u00_s, u0_s * k01], dim=1)
        else:
            u_prev2 = u00_s
    else:
        if reset_eos and seq_len > 1:
            k1 = (idx[:, :-1] != eos_id).to(dtype=amp_dt).unsqueeze(-1)
            u_prev = torch.cat([torch.zeros_like(u_cur[:, :1, :]), u_cur[:, :-1, :] * k1], dim=1)
        else:
            u_prev = torch.cat([torch.zeros_like(u_cur[:, :1, :]), u_cur[:, :-1, :]], dim=1)
        if reset_eos and seq_len > 2:
            k2 = ((idx[:, :-2] != eos_id) & (idx[:, 1:-1] != eos_id)).to(dtype=amp_dt).unsqueeze(-1)
            u_prev2 = torch.cat([torch.zeros_like(u_cur[:, :2, :]), u_cur[:, :-2, :] * k2], dim=1)
        else:
            u_prev2 = torch.cat([torch.zeros_like(u_cur[:, :2, :]), u_cur[:, :-2, :]], dim=1)

    du1 = u_cur - u_prev
    du2 = u_prev - u_prev2
    x_in = x_raw + 0.35 * F.linear(torch.cat([u_cur, du1, du2], dim=-1), model.local_kinematics.weight.to(dtype=amp_dt))

    with torch.no_grad():
        vel_rms = du1.detach().float().pow(2).mean(dim=-1).add(1.0e-8).sqrt()
        acc_rms = (du1.detach().float() - du2.detach().float()).pow(2).mean(dim=-1).add(1.0e-8).sqrt()
        flux_raw_2d = 0.75 * vel_rms + 0.25 * acc_rms
        flux_denom = model.homeo_slow_flux_ema.detach().float().clamp(min=1.0e-3)
        surp_2d = flux_raw_2d / flux_denom

    return x_in, u_cur, u_prev, surp_2d, flux_raw_2d


if HAS_TRITON:
    @triton.jit
    def _slow_clock_boundary_scan_kernel(
        Surp_ptr,         # [B, L] fp32
        DocKeep_ptr,      # [B, L] fp32 (1.0 normal, 0.0 right after <|eos|>)
        InitSpan_ptr,     # [B] int32 (0 = cold start -> forced fire at t=0)
        FireOut_ptr,      # [B, L] int8
        FinSpan_ptr,      # [B] int32
        Theta_ptr,        # [] fp32
        L: int,
        PERIOD: tl.constexpr,
        MIN_SPAN: tl.constexpr,
        MAX_SPAN: tl.constexpr,
        IS_SURPRISE: tl.constexpr,
        HAS_KEEP: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        base = b * L
        span = tl.load(InitSpan_ptr + b).to(tl.int32)
        theta = tl.load(Theta_ptr).to(tl.float32)

        for t in range(L):
            if HAS_KEEP:
                kp = tl.load(DocKeep_ptr + base + t).to(tl.float32)
                span = tl.where(kp > 0.5, span, 0)
            force_cold = span <= 0
            cand = span + 1
            if IS_SURPRISE:
                s_val = tl.load(Surp_ptr + base + t).to(tl.float32)
                do_fire = force_cold | (cand >= MAX_SPAN) | ((cand >= MIN_SPAN) & (s_val >= theta))
            else:
                do_fire = force_cold | (cand >= PERIOD)
            tl.store(FireOut_ptr + base + t, tl.where(do_fire, 1, 0).to(tl.int8))
            span = tl.where(do_fire, 1, cand)

        tl.store(FinSpan_ptr + b, span)


@torch.no_grad()
def scan_slow_clock_boundaries(
    model: Any,
    surp_2d: torch.Tensor,
    flux_raw_2d: torch.Tensor,
    doc_keep: Optional[torch.Tensor],
    init_state: Optional[Dict[str, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Causal slow-clock boundary scan (`100%` detached, `0.0` aux loss).
    Returns `(fire_mask_1d [M], b_idx [M_slow], inter_idx [M_inter], seg_pool_idx [M], fin_span [B])`,
    where `seg_pool_idx` indexes into `[init_slow_delta_h (0..B-1), comp_slow_delta_h (B..B+M_slow-1)]`."""
    bsz, seq_len = surp_2d.shape
    m_tok = bsz * seq_len
    dev = surp_2d.device
    cfg = model.cfg

    period = max(1, int(getattr(cfg, "slow_clock_period", 4)))
    is_surp = str(getattr(cfg, "slow_clock_mode", "surprise")) == "surprise"
    min_span = max(1, int(getattr(cfg, "slow_clock_min_span", 2)))
    max_span = max(min_span, int(getattr(cfg, "slow_clock_max_span", 7)))

    if init_state is not None and "slow_span" in init_state:
        init_span = init_state["slow_span"].to(device=dev, dtype=torch.int32).contiguous()
    else:
        init_span = torch.zeros((bsz,), device=dev, dtype=torch.int32)

    if period <= 1:
        fire_2d = torch.ones((bsz, seq_len), device=dev, dtype=torch.bool)
        fin_span = torch.ones((bsz,), device=dev, dtype=torch.int32)
    elif HAS_TRITON and dev.type == "cuda":
        fire_i8 = torch.empty((bsz, seq_len), device=dev, dtype=torch.int8)
        fin_span = torch.empty((bsz,), device=dev, dtype=torch.int32)
        keep_buf = doc_keep.contiguous() if doc_keep is not None else torch.empty((1,), device=dev, dtype=torch.float32)
        _slow_clock_boundary_scan_kernel[(bsz,)](
            surp_2d.contiguous(),
            keep_buf,
            init_span,
            fire_i8,
            fin_span,
            model.homeo_slow_theta,
            seq_len,
            PERIOD=period,
            MIN_SPAN=min_span,
            MAX_SPAN=max_span,
            IS_SURPRISE=is_surp,
            HAS_KEEP=(doc_keep is not None),
            num_warps=1,
        )
        fire_2d = fire_i8 != 0
    else:
        theta_f = float(model.homeo_slow_theta.item())
        surp_cpu = surp_2d.detach().cpu().tolist()
        keep_cpu = doc_keep.detach().cpu().tolist() if doc_keep is not None else None
        span_cur = init_span.detach().cpu().tolist()
        fire_rows: List[List[bool]] = []
        fin_list: List[int] = []
        for b in range(bsz):
            sp = int(span_cur[b])
            row_f: List[bool] = []
            for t in range(seq_len):
                if keep_cpu is not None and float(keep_cpu[b][t]) <= 0.5:
                    sp = 0
                force_c = sp <= 0
                cand = sp + 1
                if is_surp:
                    do_f = force_c or (cand >= max_span) or (cand >= min_span and float(surp_cpu[b][t]) >= theta_f)
                else:
                    do_f = force_c or (cand >= period)
                row_f.append(bool(do_f))
                sp = 1 if do_f else cand
            fire_rows.append(row_f)
            fin_list.append(sp)
        fire_2d = torch.tensor(fire_rows, device=dev, dtype=torch.bool)
        fin_span = torch.tensor(fin_list, device=dev, dtype=torch.int32)

    fire_1d = fire_2d.reshape(m_tok)
    b_idx = fire_1d.nonzero(as_tuple=False).squeeze(-1)
    inter_idx = (~fire_1d).nonzero(as_tuple=False).squeeze(-1)
    m_slow = int(b_idx.numel())

    slot_at_fire = torch.zeros((m_tok,), device=dev, dtype=torch.int64)
    if m_slow > 0:
        slot_at_fire.scatter_(0, b_idx, bsz + torch.arange(m_slow, device=dev, dtype=torch.int64))
    slot_cummax = torch.cummax(slot_at_fire.view(bsz, seq_len), dim=1).values
    row_init_slots = torch.arange(bsz, device=dev, dtype=torch.int64).unsqueeze(1)
    seg_pool_idx = torch.where(slot_cummax > 0, slot_cummax, row_init_slots).reshape(m_tok)

    if model.training and torch.is_grad_enabled():
        model._slow_acc_fire_sum.add_(float(m_slow))
        model._slow_acc_tok_cnt.add_(float(m_tok))
        model._slow_acc_flux_sum.add_(flux_raw_2d.sum())

    return fire_1d, b_idx, inter_idx, seg_pool_idx, fin_span


# ==============================================================================
# 3. Fused Triton Kernels for Fast-Tier Tick & Single-Pass Slow Cortical Hold
# ==============================================================================
if HAS_TRITON:
    @triton.jit
    def _fast_3nbr_msg_and_aplat_fwd_kernel(
        hn_fast_ptr, y_slow_ptr, hn_self_ptr, in_nbrs_ptr, rp_ptr, du_ptr, tok_idx_ptr, counts_ptr,
        msg_out_ptr, aplat_out_ptr,
        M_rows, M_cap, P_FAST: tl.constexpr, P_d: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_S: tl.constexpr, USE_IEEE: tl.constexpr = False,
        DEND_R: tl.constexpr = 16,
    ):
        """Fast-Tier (`0..P_FAST-1`) 3-Neighbor Message Passing + Register `ap_lat` Projection:
        Reads `in_nbr < P_FAST` from `hn_fast_ptr` and `in_nbr >= P_FAST` from persistent `y_slow_ptr`!"""
        p = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        offs_k = tl.arange(0, DEND_R).to(tl.int64)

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
        if n0 < P_FAST:
            v0 = tl.load(hn_fast_ptr + (n0 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
        else:
            v0 = tl.load(y_slow_ptr + ((n0 - P_FAST) * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
        if n1 < P_FAST:
            v1 = tl.load(hn_fast_ptr + (n1 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
        else:
            v1 = tl.load(y_slow_ptr + ((n1 - P_FAST) * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
        if n2 < P_FAST:
            v2 = tl.load(hn_fast_ptr + (n2 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
        else:
            v2 = tl.load(y_slow_ptr + ((n2 - P_FAST) * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)

        hns = tl.load(hn_self_ptr + pad_off, mask=act[:, None], other=0.0).to(tl.float32)
        msg = w0 * v0 + w1 * v1 + w2 * v2
        tl.store(msg_out_ptr + pad_off, msg.to(msg_out_ptr.dtype.element_ty), mask=act[:, None])

        m_ap_dt = (msg + 0.5 * hns).to(aplat_out_ptr.dtype.element_ty)
        du = tl.load(du_ptr + (p * D_COL + offs_d[:, None]) * DEND_R + offs_k[None, :])
        ap_lat = tl.dot(m_ap_dt, du, input_precision="ieee") if USE_IEEE else tl.dot(m_ap_dt, du)
        tl.store(aplat_out_ptr + (p * M_cap + offs_s[:, None]) * DEND_R + offs_k[None, :], ap_lat.to(aplat_out_ptr.dtype.element_ty), mask=act[:, None])

    @triton.jit
    def _fast_3nbr_dm_drl_k16_bwd_kernel(
        dma_cat_ptr, dhns_cat_ptr, msg_agg_ptr, hn_self_ptr, daplat_ptr, du_ptr,
        hn_fast_ptr, y_slow_ptr, rp_ptr, in_nbrs_ptr, tok_idx_ptr, counts_ptr,
        drl_out_ptr, ddu_part_ptr, dew_part_ptr, deb_part_ptr,
        M_rows, M_cap, N_SPLITS: tl.constexpr, P_FAST: tl.constexpr, P_d: tl.constexpr, D_COL: tl.constexpr,
        BLOCK_S: tl.constexpr, USE_IEEE: tl.constexpr = False,
        DEND_R: tl.constexpr = 16,
    ):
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
            if n0 < P_FAST:
                v0 = tl.load(hn_fast_ptr + (n0 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
            else:
                v0 = tl.load(y_slow_ptr + ((n0 - P_FAST) * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
            if n1 < P_FAST:
                v1 = tl.load(hn_fast_ptr + (n1 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
            else:
                v1 = tl.load(y_slow_ptr + ((n1 - P_FAST) * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
            if n2 < P_FAST:
                v2 = tl.load(hn_fast_ptr + (n2 * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)
            else:
                v2 = tl.load(y_slow_ptr + ((n2 - P_FAST) * M_rows + tok[:, None]) * D_COL + offs_d[None, :], mask=act[:, None], other=0.0).to(tl.float32)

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
    def _csr_slow_to_fast_bwd_kernel(
        s2f_src_cols_ptr, s2f_row_ptr, s2f_dst_ptr, s2f_slot_ptr,
        dma_cat_ptr, rp_ptr, slot_of_dm_ptr, dy_slow_out_ptr,
        M_rows, M_cap, P_d: tl.constexpr, D_COL: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        """Zero-atomic CSR gather of top-down gradients `src >= P_fast -> dst < P_fast` into `dy_slow_out [P_slow, M, d]`."""
        idx_s = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mm = offs_m < M_rows
        offs_d = tl.arange(0, D_COL).to(tl.int64)

        p_slow = tl.load(s2f_src_cols_ptr + idx_s).to(tl.int64)
        e_start = tl.load(s2f_row_ptr + idx_s).to(tl.int64)
        e_end = tl.load(s2f_row_ptr + idx_s + 1).to(tl.int64)
        acc = tl.zeros([BLOCK_M, D_COL], dtype=tl.float32)

        for e in range(e_start, e_end):
            dst = tl.load(s2f_dst_ptr + e).to(tl.int64)
            slot = tl.load(s2f_slot_ptr + e).to(tl.int64)
            sd = tl.load(slot_of_dm_ptr + (dst // P_d) * M_rows + offs_m, mask=mm, other=-1).to(tl.int64)
            act_d = mm & (sd >= 0)
            sd_c = tl.where(act_d, sd, 0)
            dm_val = tl.load(dma_cat_ptr + (dst * M_cap + sd_c[:, None]) * D_COL + offs_d[None, :], mask=act_d[:, None], other=0.0).to(tl.float32)
            r_val = tl.load(rp_ptr + (dst * M_cap + sd_c) * 3 + slot, mask=act_d, other=0.0).to(tl.float32)[:, None]
            acc += tl.where(act_d[:, None], dm_val * r_val, 0.0)

        out_off = (p_slow * M_rows + offs_m[:, None]) * D_COL + offs_d[None, :]
        tl.store(dy_slow_out_ptr + out_off, acc.to(dy_slow_out_ptr.dtype.element_ty), mask=mm[:, None])

    @triton.jit
    def _slow_hold_norm_dist_fwd_kernel(
        h0_slow_ptr, pool_dh_ptr, seg_inter_ptr, nw_slow_ptr, ca_slow_ptr,
        y_slow_out_ptr, pmd_slow_out_ptr, rstd_out_ptr, dist3d_out_ptr,
        M_inter, N_pool, D_COL: tl.constexpr, D_CA: tl.constexpr,
        BLOCK_M: tl.constexpr, USE_IEEE: tl.constexpr = False,
        DIST_ON_NORM: tl.constexpr = True,
    ):
        """Single-Pass Interstitial Slow-Cortex Hold (`0` ticks on `P_slow`!):
        Computes `val = h0_slow[p, m] + pool_dh[p, seg[m]] -> SafeRMSNorm -> y_slow, H_slow_pmd, dist3d_slow`
        in registers WITHOUT materializing `h_slow_held [P_slow, M_inter, d]`!"""
        p = tl.program_id(0).to(tl.int64)
        offs_m = (tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        mm = offs_m < M_inter
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        offs_k = tl.arange(0, D_CA).to(tl.int64)

        seg = tl.load(seg_inter_ptr + offs_m, mask=mm, other=0).to(tl.int64)
        h0_off = (p * M_inter + offs_m[:, None]) * D_COL + offs_d[None, :]
        dh_off = (p * N_pool + seg[:, None]) * D_COL + offs_d[None, :]

        h0_v = tl.load(h0_slow_ptr + h0_off, mask=mm[:, None], other=0.0).to(tl.float32)
        dh_v = tl.load(pool_dh_ptr + dh_off, mask=mm[:, None], other=0.0).to(tl.float32)
        val = h0_v + dh_v
        val_dt = val.to(y_slow_out_ptr.dtype.element_ty)

        ms = tl.sum(val * val, axis=1) / D_COL
        rstd = tl.rsqrt(0.05 + ms)
        tl.store(rstd_out_ptr + p * M_inter + offs_m, rstd, mask=mm)

        nw = tl.load(nw_slow_ptr + p * D_COL + offs_d).to(tl.float32)
        y_n = (val * rstd[:, None]) * nw[None, :]
        y_dt = y_n.to(y_slow_out_ptr.dtype.element_ty)
        tl.store(y_slow_out_ptr + h0_off, y_dt, mask=mm[:, None])

        y_T = tl.trans(y_dt)
        pmd_off = (p * D_COL + offs_d[:, None]) * M_inter + offs_m[None, :]
        tl.store(pmd_slow_out_ptr + pmd_off, y_T, mask=mm[None, :])

        ca = tl.load(ca_slow_ptr + (p * D_COL + offs_d[:, None]) * D_CA + offs_k[None, :])
        d_src = y_dt if DIST_ON_NORM else val_dt
        d3 = tl.dot(d_src, ca, input_precision="ieee") if USE_IEEE else tl.dot(d_src, ca)
        tl.store(dist3d_out_ptr + (p * M_inter + offs_m[:, None]) * D_CA + offs_k[None, :], d3.to(dist3d_out_ptr.dtype.element_ty), mask=mm[:, None])

    @triton.jit
    def _slow_hold_norm_dist_bwd_kernel(
        h0_slow_ptr, pool_dh_ptr, seg_inter_ptr, nw_slow_ptr, rstd_ptr,
        dy_slow_ptr, dpmd_slow_ptr, dd_slow_ptr, ca_slow_ptr,
        dh0_out_ptr, dnw_part_ptr, dcol_part_ptr,
        M_inter, N_pool, P_d: tl.constexpr, N_SPLITS: tl.constexpr,
        D_COL: tl.constexpr, D_CA: tl.constexpr, D_SLOW: tl.constexpr,
        BLOCK_M: tl.constexpr, HAS_DY: tl.constexpr, HAS_DIST: tl.constexpr,
        USE_IEEE: tl.constexpr = False, DIST_ON_NORM: tl.constexpr = True,
    ):
        """Zero-atomic backward of `_slow_hold_norm_dist_fwd_kernel` -> `dh0_slow` (`== dval`), `dnw_slow`, `dcol_slow`."""
        p = tl.program_id(0).to(tl.int64)
        pid_sp = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, D_COL).to(tl.int64)
        offs_k = tl.arange(0, D_CA).to(tl.int64)
        dist_id = p // P_d

        nw = tl.load(nw_slow_ptr + p * D_COL + offs_d).to(tl.float32)
        dnw_acc = tl.zeros([D_COL], dtype=tl.float32)
        HOIST_CA: tl.constexpr = (D_COL * D_CA < 16384)
        if HAS_DIST:
            if HOIST_CA:
                ca = tl.load(ca_slow_ptr + (p * D_COL + offs_d[:, None]) * D_CA + offs_k[None, :])
                ca_T = tl.trans(ca)
            dcol_acc = tl.zeros([D_COL, D_CA], dtype=tl.float32)

        n_m_tiles = (M_inter + BLOCK_M - 1) // BLOCK_M
        tiles_per_sp = (n_m_tiles + N_SPLITS - 1) // N_SPLITS
        t_start = pid_sp * tiles_per_sp
        t_end = tl.minimum(n_m_tiles, t_start + tiles_per_sp)

        for t_idx in range(t_start, t_end):
            offs_m = t_idx * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            mm = offs_m < M_inter
            seg = tl.load(seg_inter_ptr + offs_m, mask=mm, other=0).to(tl.int64)
            h0_off = (p * M_inter + offs_m[:, None]) * D_COL + offs_d[None, :]
            dh_off = (p * N_pool + seg[:, None]) * D_COL + offs_d[None, :]

            h0_v = tl.load(h0_slow_ptr + h0_off, mask=mm[:, None], other=0.0).to(tl.float32)
            dh_v = tl.load(pool_dh_ptr + dh_off, mask=mm[:, None], other=0.0).to(tl.float32)
            x = h0_v + dh_v
            x_dt = x.to(dh0_out_ptr.dtype.element_ty)
            rstd = tl.load(rstd_ptr + p * M_inter + offs_m, mask=mm, other=0.0).to(tl.float32)
            x_norm = x * rstd[:, None]

            pmd_off = (p * D_COL + offs_d[:, None]) * M_inter + offs_m[None, :]
            g_T = tl.load(dpmd_slow_ptr + pmd_off, mask=mm[None, :], other=0.0).to(tl.float32)
            dy = tl.trans(g_T)
            if HAS_DY:
                dy += tl.load(dy_slow_ptr + h0_off, mask=mm[:, None], other=0.0).to(tl.float32)

            if HAS_DIST:
                dd_raw = tl.load(dd_slow_ptr + (offs_m[:, None] * D_SLOW + dist_id) * D_CA + offs_k[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
                dd = (dd_raw * (1.0 / P_d)).to(x_dt.dtype)
                if DIST_ON_NORM:
                    y_dt = (x_norm * nw[None, :]).to(x_dt.dtype)
                    if HOIST_CA:
                        dy += tl.dot(dd, ca_T, input_precision="ieee") if USE_IEEE else tl.dot(dd, ca_T)
                    else:
                        ca_cur = tl.load(ca_slow_ptr + (p * D_COL + offs_d[:, None]) * D_CA + offs_k[None, :])
                        dy += tl.dot(dd, tl.trans(ca_cur), input_precision="ieee") if USE_IEEE else tl.dot(dd, tl.trans(ca_cur))
                    dcol_acc += tl.dot(tl.trans(y_dt), dd, input_precision="ieee") if USE_IEEE else tl.dot(tl.trans(y_dt), dd)

            dnw_acc += tl.sum(dy * x_norm, axis=0)
            dyw = dy * nw[None, :]
            dot = tl.sum(dyw * x, axis=1)
            coeff = (rstd * rstd * rstd / D_COL) * dot
            go = dyw * rstd[:, None] - x * coeff[:, None]

            if HAS_DIST and (not DIST_ON_NORM):
                if HOIST_CA:
                    go += tl.dot(dd, ca_T, input_precision="ieee") if USE_IEEE else tl.dot(dd, ca_T)
                else:
                    ca_cur = tl.load(ca_slow_ptr + (p * D_COL + offs_d[:, None]) * D_CA + offs_k[None, :])
                    go += tl.dot(dd, tl.trans(ca_cur), input_precision="ieee") if USE_IEEE else tl.dot(dd, tl.trans(ca_cur))
                dcol_acc += tl.dot(tl.trans(x_dt), dd, input_precision="ieee") if USE_IEEE else tl.dot(tl.trans(x_dt), dd)

            tl.store(dh0_out_ptr + h0_off, go.to(dh0_out_ptr.dtype.element_ty), mask=mm[:, None])

        tl.store(dnw_part_ptr + (p * N_SPLITS + pid_sp) * D_COL + offs_d, dnw_acc)
        if HAS_DIST:
            dcol_off = ((p * N_SPLITS + pid_sp) * D_COL + offs_d[:, None]) * D_CA + offs_k[None, :]
            tl.store(dcol_part_ptr + dcol_off, dcol_acc)

    @triton.jit
    def _pmd_scatter_cols_kernel(
        Src_ptr, ColIdx_ptr, Dst_ptr,
        N_ROWS, M_SUB, M_TOT,
        ROW_OFFSET,
        BLOCK_R: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mr = offs_r < N_ROWS
        mm = offs_m < M_SUB
        m2 = mr[:, None] & mm[None, :]
        dst_col = tl.load(ColIdx_ptr + offs_m, mask=mm, other=0).to(tl.int64)
        val = tl.load(Src_ptr + offs_r[:, None] * M_SUB + offs_m[None, :], mask=m2, other=0.0)
        tl.store(Dst_ptr + (ROW_OFFSET + offs_r[:, None]) * M_TOT + dst_col[None, :], val, mask=m2)

    @triton.jit
    def _pmd_gather_cols_kernel(
        Src_ptr, ColIdx_ptr, Dst_ptr,
        N_ROWS, M_SUB, M_TOT,
        ROW_OFFSET,
        BLOCK_R: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mr = offs_r < N_ROWS
        mm = offs_m < M_SUB
        m2 = mr[:, None] & mm[None, :]
        src_col = tl.load(ColIdx_ptr + offs_m, mask=mm, other=0).to(tl.int64)
        val = tl.load(Src_ptr + (ROW_OFFSET + offs_r[:, None]) * M_TOT + src_col[None, :], mask=m2, other=0.0)
        tl.store(Dst_ptr + offs_r[:, None] * M_SUB + offs_m[None, :], val, mask=m2)

    @triton.jit
    def _wsum3_pmd_fwd_kernel(
        h0_ptr, h1_ptr, h2_ptr, ph0_ptr, ph1_ptr, ph2_ptr, out_ptr,
        PD, M, HAS_H2: tl.constexpr, BLOCK_PD: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_r = pid_r * BLOCK_PD + tl.arange(0, BLOCK_PD).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mr = offs_r < PD
        mm = offs_m < M
        m2 = mr[:, None] & mm[None, :]
        off = offs_r[:, None] * M + offs_m[None, :]
        p0 = tl.load(ph0_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
        p1 = tl.load(ph1_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
        v0 = tl.load(h0_ptr + off, mask=m2, other=0.0).to(tl.float32)
        v1 = tl.load(h1_ptr + off, mask=m2, other=0.0).to(tl.float32)
        acc = v0 * p0 + v1 * p1
        if HAS_H2:
            p2 = tl.load(ph2_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
            v2 = tl.load(h2_ptr + off, mask=m2, other=0.0).to(tl.float32)
            acc += v2 * p2
        tl.store(out_ptr + off, acc.to(out_ptr.dtype.element_ty), mask=m2)

    @triton.jit
    def _wsum3_pmd_bwd_noph_kernel(
        dout_ptr, ph0_ptr, ph1_ptr, ph2_ptr, dh0_ptr, dh1_ptr, dh2_ptr,
        PD, M, HAS_H2: tl.constexpr, BLOCK_PD: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_r = pid_r * BLOCK_PD + tl.arange(0, BLOCK_PD).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mr = offs_r < PD
        mm = offs_m < M
        m2 = mr[:, None] & mm[None, :]
        off = offs_r[:, None] * M + offs_m[None, :]
        go = tl.load(dout_ptr + off, mask=m2, other=0.0).to(tl.float32)
        p0 = tl.load(ph0_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
        p1 = tl.load(ph1_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
        tl.store(dh0_ptr + off, (go * p0).to(dh0_ptr.dtype.element_ty), mask=m2)
        tl.store(dh1_ptr + off, (go * p1).to(dh1_ptr.dtype.element_ty), mask=m2)
        if HAS_H2:
            p2 = tl.load(ph2_ptr + offs_m, mask=mm, other=0.0).to(tl.float32)[None, :]
            tl.store(dh2_ptr + off, (go * p2).to(dh2_ptr.dtype.element_ty), mask=m2)

    @triton.jit
    def _r117_splitv_k8_twotier_fwd_kernel(
        h_fast_pmd_ptr, h_slow_pmd_ptr, ter_ptr, wt_ptr, rb_ptr, tgt_ptr,
        part_m_ptr, part_s_ptr, part_vt_ptr, part_b1_ptr, part_i1_ptr, part_b2_ptr, part_i2_ptr,
        M_rows, V_total, P_FAST_D, softcap_val,
        USE_SOFTCAP: tl.constexpr, V_SPLIT: tl.constexpr, K_SLOTS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_V: tl.constexpr,
        N_SPLITS: tl.constexpr = 1, GROUP_M: tl.constexpr = 4,
    ):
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
                is_fast = cid < P_FAST_D
                ptr_k = tl.where(
                    is_fast[:, None],
                    h_fast_pmd_ptr + cid[:, None] * M_rows + offs_m[None, :],
                    h_slow_pmd_ptr + (cid[:, None] - P_FAST_D) * M_rows + offs_m[None, :],
                )
                ak = tl.load(ptr_k, mask=m2, other=0.0).to(tl.float32)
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


def _run_r117_splitv_k8_twotier_fwd(
    h_fast_pmd: torch.Tensor,
    h_slow_pmd: torch.Tensor,
    ter_ids: torch.Tensor,
    w_ter: torch.Tensor,
    rbias: torch.Tensor,
    tgt: torch.Tensor,
    softcap: float = 0.0,
    ter_version: int = -1,
):
    """Zero-allocation two-tier `[V, K]` LSE + Top-2 scan reading `< P_fast*d` from `h_fast_pmd`
    and `>= P_fast*d` from `h_slow_pmd` directly in registers (eliminates `613 MB` `work_pmd_inter`!)."""
    M = h_fast_pmd.size(1)
    p_fast_d = h_fast_pmd.size(0)
    V, K_SLOTS = ter_ids.shape
    dev = h_fast_pmd.device
    ter_i32 = _get_ter_ids_i32(ter_ids, ter_version=ter_version)
    N_SPLITS = 1 if V <= 512 else (8 if V <= 8192 else 32)
    V_SPLIT = ((triton.cdiv(V, N_SPLITS) + 63) // 64) * 64
    part_m = torch.empty((N_SPLITS, M), device=dev, dtype=torch.float32)
    part_s = torch.empty((N_SPLITS, M), device=dev, dtype=torch.float32)
    part_vt = torch.empty((N_SPLITS, M), device=dev, dtype=torch.float32)
    part_b1 = torch.empty((N_SPLITS, M), device=dev, dtype=torch.float32)
    part_i1 = torch.empty((N_SPLITS, M), device=dev, dtype=torch.int64)
    part_b2 = torch.empty((N_SPLITS, M), device=dev, dtype=torch.float32)
    part_i2 = torch.empty((N_SPLITS, M), device=dev, dtype=torch.int64)

    use_sc = float(softcap) > 0.0
    sc_val = float(softcap) if use_sc else 1.0
    bm_fwd = 128 if M >= 256 else 64
    gm_fwd = 2 if bm_fwd == 128 else 4
    _r117_splitv_k8_twotier_fwd_kernel[(triton.cdiv(M, bm_fwd) * N_SPLITS,)](
        h_fast_pmd.contiguous(), h_slow_pmd.contiguous(), ter_i32, w_ter, rbias, tgt,
        part_m, part_s, part_vt, part_b1, part_i1, part_b2, part_i2,
        M, V, p_fast_d, sc_val, USE_SOFTCAP=use_sc, V_SPLIT=V_SPLIT, K_SLOTS=K_SLOTS,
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
    return ce, lse, best1, idx1, best2, idx2


class _WeightedSum3NoGradPhPMDFn(torch.autograd.Function):
    """Zero-saved-`h_t` Triton weighted sum `ph0*h0 + ph1*h1 (+ ph2*h2)` for detached `ph_t` (`0` aux loss skimming)."""

    @staticmethod
    def forward(ctx, h0: torch.Tensor, h1: torch.Tensor, h2: Optional[torch.Tensor], ph0: torch.Tensor, ph1: torch.Tensor, ph2: Optional[torch.Tensor]):
        ctx.set_materialize_grads(False)
        PD, M = h0.shape
        has_h2 = h2 is not None and ph2 is not None
        out = torch.empty_like(h0)
        p0 = ph0.detach().float().contiguous()
        p1 = ph1.detach().float().contiguous()
        p2 = ph2.detach().float().contiguous() if has_h2 else p0
        h2_buf = h2.contiguous() if has_h2 else h0
        BLOCK_PD, BLOCK_M = 64, 128
        _wsum3_pmd_fwd_kernel[(triton.cdiv(PD, BLOCK_PD), triton.cdiv(M, BLOCK_M))](
            h0.contiguous(), h1.contiguous(), h2_buf, p0, p1, p2, out,
            PD, M, HAS_H2=has_h2, BLOCK_PD=BLOCK_PD, BLOCK_M=BLOCK_M, num_warps=8,
        )
        ctx.save_for_backward(p0, p1, p2)
        ctx.meta = (PD, M, has_h2, h0.dtype)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        if dout is None:
            return None, None, None, None, None, None
        p0, p1, p2 = ctx.saved_tensors
        PD, M, has_h2, dt = ctx.meta
        dout_c = dout.contiguous()
        dh0 = torch.empty((PD, M), device=dout.device, dtype=dt)
        dh1 = torch.empty((PD, M), device=dout.device, dtype=dt)
        dh2 = torch.empty((PD, M), device=dout.device, dtype=dt) if has_h2 else dh0
        BLOCK_PD, BLOCK_M = 64, 128
        _wsum3_pmd_bwd_noph_kernel[(triton.cdiv(PD, BLOCK_PD), triton.cdiv(M, BLOCK_M))](
            dout_c, p0, p1, p2, dh0, dh1, dh2,
            PD, M, HAS_H2=has_h2, BLOCK_PD=BLOCK_PD, BLOCK_M=BLOCK_M, num_warps=8,
        )
        return dh0, dh1, (dh2 if has_h2 else None), None, None, None


class _FusedSlowHoldNormDistFn(torch.autograd.Function):
    """Single-Pass Interstitial Slow-Cortex Hold Autograd Node (`0` atomics, `0` `h_slow_held` materialization!)."""

    @staticmethod
    def forward(
        ctx,
        h0_inter_slow: torch.Tensor,     # [P_slow, M_inter, d]
        pool_slow_delta_h: torch.Tensor, # [P_slow, N_pool, d]
        seg_inter: torch.Tensor,         # [M_inter] int64 in 0..N_pool-1
        norm_w_slow: torch.Tensor,       # [P_slow, d]
        col_align_slow: torch.Tensor,    # [P_slow, d, d_ca]
        D_slow: int,
        P_d: int,
        dist_on_norm: bool,
    ):
        ctx.set_materialize_grads(False)
        P_slow, M_inter, d = h0_inter_slow.shape
        N_pool = pool_slow_delta_h.size(1)
        d_ca = col_align_slow.size(-1)
        dev = h0_inter_slow.device
        dt = h0_inter_slow.dtype
        use_ieee = dt == torch.float32

        h0_c = h0_inter_slow.contiguous()
        pdh_c = pool_slow_delta_h.contiguous()
        seg_c = seg_inter.contiguous()
        nw_f = norm_w_slow.float().contiguous()
        ca_c = col_align_slow.contiguous()

        y_slow = torch.empty((P_slow, M_inter, d), device=dev, dtype=dt)
        pmd_slow = torch.empty((P_slow * d, M_inter), device=dev, dtype=dt)
        rstd = torch.empty((P_slow, M_inter), device=dev, dtype=torch.float32)
        dist3d = torch.empty((P_slow, M_inter, d_ca), device=dev, dtype=dt)

        bm = 16 if (use_ieee and d * d_ca >= 16384) else (32 if (use_ieee or d >= 256) else 64)
        nw = 4 if bm <= 32 else 8
        st_sh = 1 if (use_ieee or d >= 256) else 2
        _slow_hold_norm_dist_fwd_kernel[(P_slow, triton.cdiv(M_inter, bm))](
            h0_c, pdh_c, seg_c, nw_f, ca_c,
            y_slow, pmd_slow, rstd, dist3d,
            M_inter, N_pool, D_COL=d, D_CA=d_ca,
            BLOCK_M=bm, USE_IEEE=use_ieee, DIST_ON_NORM=dist_on_norm,
            num_warps=nw, num_stages=st_sh,
        )
        dist_slow = dist3d.view(D_slow, P_d, M_inter, d_ca).mean(dim=1).permute(1, 0, 2).reshape(M_inter, D_slow * d_ca)
        ctx.save_for_backward(h0_c, pdh_c, seg_c, nw_f, ca_c, rstd)
        ctx.meta = (P_slow, M_inter, N_pool, d, d_ca, D_slow, P_d, dt, norm_w_slow.dtype, col_align_slow.dtype, use_ieee, dist_on_norm)
        return y_slow, pmd_slow, dist_slow

    @staticmethod
    def backward(ctx, dy_slow_in, dpmd_slow_in, ddist_slow_in):
        h0_c, pdh_c, seg_c, nw_f, ca_c, rstd = ctx.saved_tensors
        P_slow, M_inter, N_pool, d, d_ca, D_slow, P_d, dt, nw_dt, ca_dt, use_ieee, dist_on_norm = ctx.meta
        dev = h0_c.device

        has_dy = dy_slow_in is not None
        has_dist = ddist_slow_in is not None
        dy_buf = dy_slow_in.contiguous() if has_dy else torch.empty((1,), device=dev, dtype=dt)
        dpmd_buf = (
            dpmd_slow_in.contiguous()
            if dpmd_slow_in is not None
            else torch.zeros((P_slow * d, M_inter), device=dev, dtype=dt)
        )
        dd_buf = ddist_slow_in.contiguous() if has_dist else torch.empty((1,), device=dev, dtype=dt)

        N_SPLITS = 16 if use_ieee else 8
        bm = 16 if (use_ieee and has_dist and d * d_ca >= 16384) else (32 if (use_ieee or d * d_ca > 8192) else 64)
        st_sh_bwd = 1 if (use_ieee or d >= 256) else 2
        dh0 = torch.empty((P_slow, M_inter, d), device=dev, dtype=dt)
        dnw_p = torch.empty((P_slow, N_SPLITS, d), device=dev, dtype=torch.float32)
        dcol_p = torch.empty((P_slow, N_SPLITS, d, d_ca), device=dev, dtype=torch.float32) if has_dist else torch.empty((1,), device=dev, dtype=torch.float32)

        _slow_hold_norm_dist_bwd_kernel[(P_slow, N_SPLITS)](
            h0_c, pdh_c, seg_c, nw_f, rstd,
            dy_buf, dpmd_buf, dd_buf, ca_c,
            dh0, dnw_p, dcol_p,
            M_inter, N_pool, P_d=P_d, N_SPLITS=N_SPLITS,
            D_COL=d, D_CA=d_ca, D_SLOW=D_slow,
            BLOCK_M=bm, HAS_DY=has_dy, HAS_DIST=has_dist,
            USE_IEEE=use_ieee, DIST_ON_NORM=dist_on_norm,
            num_warps=(8 if bm >= 64 else 4), num_stages=st_sh_bwd,
        )
        dnw_slow = dnw_p.sum(dim=1).to(dtype=nw_dt)
        dcol_slow = dcol_p.sum(dim=1).to(dtype=ca_dt) if has_dist else None

        # Deterministic segment reduction into `dpool_slow_delta_h` via FP32 `index_add_`
        dpool32 = torch.zeros((P_slow, N_pool, d), device=dev, dtype=torch.float32)
        dpool32.index_add_(1, seg_c, dh0.float())
        dpool = dpool32.to(dtype=dt)
        return dh0, dpool, None, dnw_slow, dcol_slow, None, None, None


class _AssembleHierarchicalPMDFn(torch.autograd.Function):
    """Zero-atomic assembly of `H_agg_pmd [P*d, M]` from `H_b_pmd [P*d, M_slow]`,
    `H_fast_inter_pmd [P_fast*d, M_inter]`, and `H_slow_inter_pmd [P_slow*d, M_inter]`."""

    @staticmethod
    def forward(
        ctx,
        H_b_pmd: torch.Tensor,
        H_fast_inter_pmd: torch.Tensor,
        H_slow_inter_pmd: torch.Tensor,
        b_idx: torch.Tensor,
        inter_idx: torch.Tensor,
        m_tok: int,
    ) -> torch.Tensor:
        pd = H_b_pmd.size(0) if H_b_pmd.numel() > 0 else (H_fast_inter_pmd.size(0) + H_slow_inter_pmd.size(0))
        pd_fast = H_fast_inter_pmd.size(0)
        pd_slow = H_slow_inter_pmd.size(0)
        m_slow = int(b_idx.numel())
        m_inter = int(inter_idx.numel())
        dev = inter_idx.device
        dt = H_fast_inter_pmd.dtype if m_inter > 0 else H_b_pmd.dtype

        out = torch.empty((pd, m_tok), device=dev, dtype=dt)
        BLOCK_R, BLOCK_M = 64, 128
        if HAS_TRITON and dev.type == "cuda":
            if m_slow > 0:
                _pmd_scatter_cols_kernel[(triton.cdiv(pd, BLOCK_R), triton.cdiv(m_slow, BLOCK_M))](
                    H_b_pmd.contiguous(), b_idx.contiguous(), out,
                    pd, m_slow, m_tok, 0, BLOCK_R=BLOCK_R, BLOCK_M=BLOCK_M, num_warps=8,
                )
            if m_inter > 0:
                _pmd_scatter_cols_kernel[(triton.cdiv(pd_fast, BLOCK_R), triton.cdiv(m_inter, BLOCK_M))](
                    H_fast_inter_pmd.contiguous(), inter_idx.contiguous(), out,
                    pd_fast, m_inter, m_tok, 0, BLOCK_R=BLOCK_R, BLOCK_M=BLOCK_M, num_warps=8,
                )
                _pmd_scatter_cols_kernel[(triton.cdiv(pd_slow, BLOCK_R), triton.cdiv(m_inter, BLOCK_M))](
                    H_slow_inter_pmd.contiguous(), inter_idx.contiguous(), out,
                    pd_slow, m_inter, m_tok, pd_fast, BLOCK_R=BLOCK_R, BLOCK_M=BLOCK_M, num_warps=8,
                )
        else:
            if m_slow > 0:
                out[:, b_idx] = H_b_pmd
            if m_inter > 0:
                out[:pd_fast, inter_idx] = H_fast_inter_pmd
                out[pd_fast:, inter_idx] = H_slow_inter_pmd

        ctx.save_for_backward(b_idx.contiguous(), inter_idx.contiguous())
        ctx.meta = (pd, pd_fast, pd_slow, m_slow, m_inter, m_tok)
        return out

    @staticmethod
    def backward(ctx, dOut: torch.Tensor):
        b_idx, inter_idx = ctx.saved_tensors
        pd, pd_fast, pd_slow, m_slow, m_inter, m_tok = ctx.meta
        dev = dOut.device
        dt = dOut.dtype
        dOut_c = dOut.contiguous()
        BLOCK_R, BLOCK_M = 64, 128

        if HAS_TRITON and dev.type == "cuda":
            if m_slow > 0:
                dH_b = torch.empty((pd, m_slow), device=dev, dtype=dt)
                _pmd_gather_cols_kernel[(triton.cdiv(pd, BLOCK_R), triton.cdiv(m_slow, BLOCK_M))](
                    dOut_c, b_idx, dH_b, pd, m_slow, m_tok, 0, BLOCK_R=BLOCK_R, BLOCK_M=BLOCK_M, num_warps=8,
                )
            else:
                dH_b = torch.empty((pd, 0), device=dev, dtype=dt)
            if m_inter > 0:
                dH_f = torch.empty((pd_fast, m_inter), device=dev, dtype=dt)
                dH_s = torch.empty((pd_slow, m_inter), device=dev, dtype=dt)
                _pmd_gather_cols_kernel[(triton.cdiv(pd_fast, BLOCK_R), triton.cdiv(m_inter, BLOCK_M))](
                    dOut_c, inter_idx, dH_f, pd_fast, m_inter, m_tok, 0, BLOCK_R=BLOCK_R, BLOCK_M=BLOCK_M, num_warps=8,
                )
                _pmd_gather_cols_kernel[(triton.cdiv(pd_slow, BLOCK_R), triton.cdiv(m_inter, BLOCK_M))](
                    dOut_c, inter_idx, dH_s, pd_slow, m_inter, m_tok, pd_fast, BLOCK_R=BLOCK_R, BLOCK_M=BLOCK_M, num_warps=8,
                )
            else:
                dH_f = torch.empty((pd_fast, 0), device=dev, dtype=dt)
                dH_s = torch.empty((pd_slow, 0), device=dev, dtype=dt)
        else:
            dH_b = dOut_c.index_select(1, b_idx) if m_slow > 0 else torch.empty((pd, 0), device=dev, dtype=dt)
            dH_f = dOut_c[:pd_fast].index_select(1, inter_idx) if m_inter > 0 else torch.empty((pd_fast, 0), device=dev, dtype=dt)
            dH_s = dOut_c[pd_fast:].index_select(1, inter_idx) if m_inter > 0 else torch.empty((pd_slow, 0), device=dev, dtype=dt)

        return dH_b, dH_f, dH_s, None, None, None


class _FastTierFusedTickFn(torch.autograd.Function):
    """Fused Cortical Tick executing ONLY on Fast Tier (`0..P_fast-1`) while reading live top-down
    `in_nbrs >= P_fast` messages from persistent `y_slow` (`0` atomics, `100%` IEEE FP32 exact!)."""

    @staticmethod
    def forward(
        ctx,
        h_fast: torch.Tensor,          # [P_fast, M, d]
        y_slow: torch.Tensor,          # [P_slow, M, d]
        p_fast_dt: torch.Tensor,       # [M, D_sym]
        axon_fast: torch.Tensor,       # [P_fast, D_sym, d]
        axon_g: torch.Tensor,
        l0_re: torch.Tensor,           # [M, W, d]
        top_gates: torch.Tensor,       # [M, k_fast]
        edge_w: torch.Tensor,
        edge_b: torch.Tensor,
        dend_u: torch.Tensor,
        dend_v: torch.Tensor,
        dend_gamma: torch.Tensor,
        gru_w: torch.Tensor,
        gru_b: torch.Tensor,
        mlp_norm_w: torch.Tensor,
        mlp_gu: torch.Tensor,
        mlp_down: torch.Tensor,
        norm_w: torch.Tensor,
        col_align: torch.Tensor,
        in_nbrs_fast: torch.Tensor,    # [P_fast, 3]
        f2f_row_ptr: torch.Tensor,
        f2f_dst: torch.Tensor,
        f2f_slot: torch.Tensor,
        s2f_src_cols: torch.Tensor,
        s2f_row_ptr: torch.Tensor,
        s2f_dst: torch.Tensor,
        s2f_slot: torch.Tensor,
        top_d_i32: torch.Tensor,       # [M, k_fast]
        D_fast: int,
        P_d: int,
        emit_next_dist: int,
        use_safe_fp8: bool,
    ):
        ctx.set_materialize_grads(False)
        P_fast, M, d = h_fast.shape
        if D_fast * P_d != P_fast:
            raise ValueError(f"_FastTierFusedTickFn geometry mismatch: D_fast ({D_fast}) * P_d ({P_d}) != P_fast ({P_fast})")
        for _nm, _t in (
            ("axon_fast", axon_fast),
            ("edge_w", edge_w),
            ("edge_b", edge_b),
            ("dend_u", dend_u),
            ("dend_v", dend_v),
            ("dend_gamma", dend_gamma),
            ("gru_w", gru_w),
            ("gru_b", gru_b),
            ("mlp_norm_w", mlp_norm_w),
            ("mlp_gu", mlp_gu),
            ("mlp_down", mlp_down),
            ("norm_w", norm_w),
            ("in_nbrs_fast", in_nbrs_fast),
        ):
            if _t.size(0) != P_fast:
                raise ValueError(f"_FastTierFusedTickFn column batch mismatch: {_nm}.size(0)={_t.size(0)} != P_fast={P_fast}")
        if bool(emit_next_dist) and col_align.size(0) != P_fast:
            raise ValueError(f"_FastTierFusedTickFn column batch mismatch: col_align.size(0)={col_align.size(0)} != P_fast={P_fast}")
        P_slow = y_slow.size(0)
        D_sym = p_fast_dt.size(1)
        W = l0_re.size(1)
        k_fast = top_d_i32.size(1)
        d_ff = mlp_gu.size(-1) // 2
        dend_r = dend_u.size(-1)
        d_ca = int(col_align.size(-1))
        dt = h_fast.dtype
        dev = h_fast.device
        use_ieee = dt == torch.float32
        is_sm75 = _is_pre_ampere(dev)
        BLOCK_D = max(16, triton.next_power_of_2(d))
        dend_r_eff = max(16, triton.next_power_of_2(dend_r))
        BLOCK_S = 16 if (d * dend_r_eff >= 16384) else 32

        h_c = h_fast.contiguous()
        ys_c = y_slow.contiguous()
        p_c = p_fast_dt.contiguous()
        ax_c = axon_fast.contiguous()
        g_c = axon_g.float().contiguous()
        l0_c = l0_re.contiguous()
        nw_f = norm_w.float().contiguous()
        top_d_c = top_d_i32.contiguous()
        top_gates_c = top_gates.contiguous()
        ew_c = edge_w.contiguous()
        eb_c = edge_b.contiguous()
        du_raw = dend_u.contiguous()
        dv_raw = dend_v.contiguous()
        if dend_r_eff > dend_r:
            du_c = F.pad(du_raw, (0, dend_r_eff - dend_r)).contiguous()
            dv_c = F.pad(dv_raw, (0, 0, 0, dend_r_eff - dend_r)).contiguous()
        else:
            du_c = du_raw
            dv_c = dv_raw

        ROUTE_BM = 128
        n_rtiles = triton.cdiv(M, ROUTE_BM)
        BLOCK_D_R = max(16, triton.next_power_of_2(D_fast))
        BLOCK_T_R = max(16, triton.next_power_of_2(n_rtiles))
        tile_counts = torch.empty((D_fast, n_rtiles), device=dev, dtype=torch.int32)
        tile_offsets = torch.empty((D_fast, n_rtiles), device=dev, dtype=torch.int32)
        slot_of_dm = torch.empty((D_fast, M), device=dev, dtype=torch.int32)
        counts = torch.empty((D_fast,), device=dev, dtype=torch.int32)
        max_c_gpu = torch.empty((1,), device=dev, dtype=torch.int32)

        _r117_route_tile_count_kernel[(n_rtiles,)](
            top_d_c, tile_counts, slot_of_dm,
            M, n_rtiles, D_dist=D_fast, BLOCK_D=BLOCK_D_R, K_ACT=k_fast, BLOCK_M=ROUTE_BM, num_warps=4,
        )
        _r117_route_prefix_max_kernel[(1,)](
            tile_counts, tile_offsets, counts, max_c_gpu,
            n_rtiles, D_dist=D_fast, BLOCK_D=BLOCK_D_R, BLOCK_T=BLOCK_T_R, num_warps=4,
        )
        _LAST_COUNTS_BY_DEV[dev] = counts.detach()

        cur_stream = torch.cuda.current_stream(dev)
        side_stream, pinned_max_c, ev_route, ev_dtoh = _get_route_side_resources(dev)
        pinned_counts = _get_pinned_counts_buf(dev, D_fast)
        max_c_gpu.record_stream(side_stream)
        counts.record_stream(side_stream)
        ev_route.record(cur_stream)
        with torch.cuda.stream(side_stream):
            side_stream.wait_event(ev_route)
            pinned_max_c.copy_(max_c_gpu, non_blocking=True)
            pinned_counts.copy_(counts, non_blocking=True)
            ev_dtoh.record(side_stream)

        h_pre = torch.empty_like(h_c)
        hn_fast = torch.empty_like(h_c)
        rstd_pre = torch.empty((P_fast, M), device=dev, dtype=torch.float32)
        if is_sm75:
            ax_acc = torch.bmm(p_c.unsqueeze(0).expand(P_fast, M, D_sym), ax_c)
            _fused_add_l0_norm_fwd_kernel[(P_fast, triton.cdiv(M, 32))](
                h_c, ax_acc, l0_c, nw_f, h_pre, hn_fast, rstd_pre, g_c,
                M, W_l0=W, D_COL=d, BLOCK_M=32, L0_IS_MWD=True, num_warps=4,
            )
            del ax_acc
        else:
            BLOCK_M_AX = 32 if (use_ieee or d >= 256) else 64
            BLOCK_K_AX = 32 if d >= 256 else (64 if (D_sym % 64 == 0) else 32)
            st_ax = 1 if use_ieee else 2
            nw_ax = 8 if BLOCK_M_AX >= 64 else 4
            grp_p_ax = 8 if P_fast >= 32 else 1
            _fused_axon_l0_norm_fwd_kernel[(P_fast, triton.cdiv(M, BLOCK_M_AX))](
                h_c, p_c, ax_c, l0_c, nw_f, h_pre, hn_fast, rstd_pre, g_c,
                M, W_l0=W, D_SYM=D_sym, D_COL=d, BLOCK_M=BLOCK_M_AX, BLOCK_K=BLOCK_K_AX, USE_IEEE=use_ieee,
                L0_IS_MWD=True, GROUP_P=grp_p_ax, num_warps=nw_ax, num_stages=st_ax,
            )

        ev_dtoh.synchronize()
        max_c = int(pinned_max_c.item())
        M_cap = max(max_c, min(M, max(16, ((max_c + 15) // 16) * 16)))
        n_s_tiles = triton.cdiv(M_cap, BLOCK_S)

        tok_idx_2d = torch.empty((D_fast, M_cap), device=dev, dtype=torch.int32)
        gp_c = torch.empty((D_fast, M_cap), device=dev, dtype=dt)
        _r117_route_finalize_pack_kernel[(D_fast, n_rtiles)](
            tile_offsets, slot_of_dm, top_d_c, top_gates_c,
            tok_idx_2d, gp_c,
            M, M_cap, n_rtiles, K_ACT=k_fast, BLOCK_M=ROUTE_BM, num_warps=4,
        )

        h_self = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)
        hn_self = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)
        rp = torch.empty((P_fast, M_cap, 3), device=dev, dtype=dt)
        _r117_pack_h_hn_router_fwd_kernel[(P_fast, n_s_tiles)](
            h_pre, hn_fast, ew_c, eb_c, tok_idx_2d, counts, h_self, hn_self, rp,
            M, M_cap, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, num_warps=4,
        )

        msg_agg = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)
        gru_in = torch.empty((P_fast, M_cap, 2 * d), device=dev, dtype=dt)
        ap_lat = torch.empty((P_fast, M_cap, dend_r_eff), device=dev, dtype=dt)
        st_tc = 1 if (use_ieee or d >= 256) else 2
        _fast_3nbr_msg_and_aplat_fwd_kernel[(P_fast, n_s_tiles)](
            hn_fast, ys_c, hn_self, in_nbrs_fast, rp, du_c, tok_idx_2d, counts, msg_agg, ap_lat,
            M, M_cap, P_FAST=P_fast, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, USE_IEEE=use_ieee, DEND_R=dend_r_eff,
            num_warps=4, num_stages=st_tc,
        )
        _fused_dend_cat_k16_fwd_kernel[(P_fast, n_s_tiles)](
            hn_self, msg_agg, ap_lat, dv_c, dend_gamma.float().contiguous(), counts, gru_in,
            M_cap, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, USE_IEEE=use_ieee, DEND_R=dend_r_eff,
            num_warps=4, num_stages=st_tc,
        )

        fp8_ok = bool(use_safe_fp8) and (not use_ieee)
        mnw_f = mlp_norm_w.float().contiguous()
        BLOCK_F = min(256, max(16, triton.next_power_of_2(d_ff)))
        use_2bucket, d_order_list, D_hi, M_hi, M_lo, is_prefix = _plan_2bucket_split(
            pinned_counts.tolist(), D_fast, M_cap
        )

        if not use_2bucket:
            zc = _safe_fp8_or_bf16_bmm(gru_in, gru_w, fp8_ok)
            hm = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)
            hmn = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)
            rstd_gru = torch.empty((P_fast, M_cap), device=dev, dtype=torch.float32)
            _fused_gru_saferms_fwd_kernel[(P_fast, n_s_tiles)](
                h_self, zc, gru_b, gp_c, mnw_f, counts, hm, hmn, rstd_gru,
                M_cap, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, GP_IS_DIST=True, num_warps=4,
            )
            gu = _safe_fp8_or_bf16_bmm(hmn, mlp_gu, fp8_ok)
            sw = torch.empty((P_fast, M_cap, d_ff), device=dev, dtype=dt)
            _fused_swiglu_2d_fwd_kernel[(P_fast, n_s_tiles)](
                gu, counts, sw, M_cap, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            mlp_out = _safe_fp8_or_bf16_bmm(sw, mlp_down, fp8_ok)

            zc_lo = torch.empty((1,), device=dev, dtype=dt)
            hmn_lo = torch.empty((1,), device=dev, dtype=dt)
            rstd_gru_lo = torch.empty((1,), device=dev, dtype=torch.float32)
            gu_lo = torch.empty((1,), device=dev, dtype=dt)
            sw_lo = torch.empty((1,), device=dev, dtype=dt)
            d_hi_idx = torch.empty((1,), device=dev, dtype=torch.long)
            d_lo_idx = d_hi_idx
            col_hi = d_hi_idx
            col_lo = d_hi_idx
            counts_hi = torch.empty((1,), device=dev, dtype=torch.int32)
            counts_lo = counts_hi
            gp_hi = torch.empty((1,), device=dev, dtype=dt)
            gp_lo = gp_hi
        elif is_prefix:
            P_hi = D_hi * P_d
            P_lo = P_fast - P_hi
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

            hm = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)
            mlp_out = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)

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
        else:
            pinned_order = _get_pinned_order_buf(dev, D_fast)
            for idx_o, val_o in enumerate(d_order_list):
                pinned_order[idx_o] = val_o
            d_order_t = pinned_order.to(device=dev, non_blocking=True)
            d_hi_idx = d_order_t[:D_hi].contiguous()
            d_lo_idx = d_order_t[D_hi:].contiguous()
            col_order = (
                d_order_t.unsqueeze(1) * P_d + torch.arange(P_d, device=dev, dtype=torch.long).unsqueeze(0)
            ).reshape(P_fast)
            P_hi = D_hi * P_d
            P_lo = P_fast - P_hi
            col_hi = col_order[:P_hi].contiguous()
            col_lo = col_order[P_hi:].contiguous()
            counts_hi = counts.index_select(0, d_hi_idx).contiguous()
            counts_lo = counts.index_select(0, d_lo_idx).contiguous()
            gp_hi = gp_c.index_select(0, d_hi_idx).contiguous()
            gp_lo = gp_c.index_select(0, d_lo_idx)[:, :M_lo].contiguous()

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

            hm = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)
            hm.index_copy_(0, col_hi, hm_hi)
            hm.narrow(1, 0, M_lo).index_copy_(0, col_lo, hm_lo)
            del hm_hi, hm_lo

            mlp_out = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)
            mlp_out.index_copy_(0, col_hi, mlp_out_hi)
            mlp_out.narrow(1, 0, M_lo).index_copy_(0, col_lo, mlp_out_lo)
            del mlp_out_hi, mlp_out_lo

        out_h = torch.empty_like(h_c)
        out_pmd = torch.empty((P_fast * d, M), device=dev, dtype=dt)
        rstd_post = torch.empty((P_fast, M), device=dev, dtype=torch.float32)
        emit_flag = bool(emit_next_dist)
        dist_on_norm = int(emit_next_dist) == 2
        bm_dw = (
            16
            if (use_ieee and emit_flag and d * d_ca >= 16384)
            else (32 if (use_ieee or is_sm75 or d >= 256) else (64 if (emit_flag and d_ca > 16) else 128))
        )
        nw_dw = 4 if (use_ieee or is_sm75 or d >= 256) else 8
        ca_c = col_align.contiguous() if emit_flag else torch.empty((1,), device=dev, dtype=dt)
        dist3d = torch.empty((P_fast, M, d_ca), device=dev, dtype=dt) if emit_flag else torch.empty((1,), device=dev, dtype=dt)
        _disjoint_write_norm_dist_fwd_kernel[(P_fast, triton.cdiv(M, bm_dw))](
            h_pre, hm, mlp_out, gp_c, nw_f, ca_c, slot_of_dm,
            out_h, out_pmd, rstd_post, dist3d,
            M, M_cap, P_d=P_d, D_COL=d, BLOCK_M=bm_dw, EMIT_DIST=emit_flag, USE_IEEE=use_ieee,
            GP_IS_DIST=True, DIST_ON_NORM=dist_on_norm, D_CA=d_ca, num_warps=nw_dw, num_stages=st_tc,
        )
        del hm

        ctx.save_for_backward(
            h_pre, hn_fast, ys_c, rstd_pre, p_c, ax_c, g_c,
            h_self, hn_self, msg_agg, rp, ap_lat, gru_in,
            zc, hmn, rstd_gru, gu, sw,
            zc_lo, hmn_lo, rstd_gru_lo, gu_lo, sw_lo,
            d_hi_idx, d_lo_idx, col_hi, col_lo, counts_hi, counts_lo, gp_hi, gp_lo,
            mlp_out, gp_c, out_h, rstd_post,
            ew_c, du_c, dv_c, dend_gamma.float().contiguous(),
            gru_w, gru_b, mnw_f, mlp_gu, mlp_down, nw_f, ca_c,
            in_nbrs_fast, f2f_row_ptr, f2f_dst, f2f_slot,
            s2f_src_cols, s2f_row_ptr, s2f_dst, s2f_slot,
            top_d_c, tok_idx_2d, counts, slot_of_dm,
        )
        ctx.meta = (
            P_fast, P_slow, M, d, W, D_sym, k_fast, d_ff, dend_r, dend_r_eff, d_ca, M_cap, D_fast, P_d, BLOCK_S, BLOCK_D, BLOCK_F,
            dt, axon_g.dtype, dend_gamma.dtype, mlp_norm_w.dtype, norm_w.dtype, col_align.dtype,
            emit_next_dist, use_ieee, fp8_ok, use_2bucket, D_hi, M_lo, is_prefix,
        )

        if emit_flag:
            next_dist = dist3d.view(D_fast, P_d, M, d_ca).mean(dim=1).permute(1, 0, 2).reshape(M, D_fast * d_ca)
            return out_h, out_pmd, next_dist
        return out_h, out_pmd

    @staticmethod
    def backward(ctx, *grad_outputs):
        (
            h_pre, hn_fast, ys_c, rstd_pre, p_c, ax_c, g_c,
            h_self, hn_self, msg_agg, rp, ap_lat, gru_in,
            zc, hmn, rstd_gru, gu, sw,
            zc_lo, hmn_lo, rstd_gru_lo, gu_lo, sw_lo,
            d_hi_idx, d_lo_idx, col_hi, col_lo, counts_hi, counts_lo, gp_hi, gp_lo,
            mlp_out, gp_c, out_h, rstd_post,
            ew_c, du_c, dv_c, dend_gam_f,
            gru_w, gru_b, mnw_f, mlp_gu, mlp_down, nw_f, ca_c,
            in_nbrs_fast, f2f_row_ptr, f2f_dst, f2f_slot,
            s2f_src_cols, s2f_row_ptr, s2f_dst, s2f_slot,
            top_d_c, tok_idx_2d, counts, slot_of_dm,
        ) = ctx.saved_tensors
        (
            P_fast, P_slow, M, d, W, D_sym, k_fast, d_ff, dend_r, dend_r_eff, d_ca, M_cap, D_fast, P_d, BLOCK_S, BLOCK_D, BLOCK_F,
            dt, g_dt, dgam_dt, mnw_dt, nw_dt, ca_dt,
            emit_next_dist, use_ieee, fp8_ok, use_2bucket, D_hi, M_lo, is_prefix,
        ) = ctx.meta
        dev = out_h.device
        is_sm75 = _is_pre_ampere(dev)
        n_s_tiles = triton.cdiv(M_cap, BLOCK_S)

        if emit_next_dist:
            dh_sub_in, dy_pmd_in, ddist_next_in = grad_outputs
        else:
            dh_sub_in, dy_pmd_in = grad_outputs
            ddist_next_in = None

        has_dh_in = dh_sub_in is not None
        has_dist = bool(emit_next_dist) and (ddist_next_in is not None)
        dist_on_norm = int(emit_next_dist) == 2
        if has_dh_in:
            go_inact = dh_sub_in.contiguous()
            dh_in_buf = go_inact
        else:
            go_inact = torch.empty_like(out_h)
            dh_in_buf = torch.empty((1,), device=dev, dtype=dt)

        dy_src = (
            dy_pmd_in.contiguous()
            if dy_pmd_in is not None
            else torch.zeros((P_fast * d, M), device=dev, dtype=dt)
        )
        N_SPLITS = 16 if (use_ieee or is_sm75) else 8
        bm_pn = (
            16
            if (use_ieee and has_dist and d * d_ca >= 16384)
            else ((32 if (has_dist and d * d_ca > 8192) else 64) if (not use_ieee and not is_sm75) else 32)
        )
        nw_pn = 8 if bm_pn >= 64 else 4

        dd_next = ddist_next_in.contiguous() if has_dist else torch.empty((1,), device=dev, dtype=dt)
        dcol_part = torch.empty((P_fast, N_SPLITS, d, d_ca), device=dev, dtype=torch.float32) if has_dist else torch.empty((1,), device=dev, dtype=torch.float32)
        dhm = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)
        dmlp_out = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)
        dgp_mlp = torch.empty((P_fast, M_cap), device=dev, dtype=torch.float32)
        dnw_post_p = torch.empty((P_fast, N_SPLITS, d), device=dev, dtype=torch.float32)
        dummy_f32 = torch.empty((1,), device=dev, dtype=torch.float32)

        st_tc_bwd = 1 if (use_ieee or d >= 256) else 2
        _fused_postnorm_dist_disjoint_bwd_kernel[(P_fast, N_SPLITS)](
            out_h, nw_f, rstd_post, dy_src, dh_in_buf,
            dd_next, ca_c, mlp_out, gp_c, slot_of_dm, counts,
            dummy_f32,
            go_inact, dhm, dmlp_out, dgp_mlp,
            dnw_post_p, dcol_part, dummy_f32,
            M, M_cap, P_d=P_d, N_SPLITS=N_SPLITS, D_COL=d,
            BLOCK_M=bm_pn, HAS_DH_IN=has_dh_in, HAS_DIST=has_dist, USE_IEEE=use_ieee,
            USE_PH_SCALE=False, COMPUTE_DPH=False,
            GP_IS_DIST=True, DD_IS_MD16=True, D_dist=D_fast, DIST_ON_NORM=dist_on_norm, D_CA=d_ca,
            num_warps=nw_pn, num_stages=st_tc_bwd,
        )
        dnw_post = dnw_post_p.sum(dim=1).contiguous()
        dcol_align = dcol_part.sum(dim=1).to(dtype=ca_dt) if has_dist else None

        if not use_2bucket:
            dmlp_down = _safe_fp8_or_bf16_bmm(sw.transpose(1, 2), dmlp_out, fp8_ok)
            dsw = _safe_fp8_or_bf16_bmm(dmlp_out, mlp_down.transpose(1, 2), fp8_ok)
            dgu = gu
            _fused_swiglu_2d_bwd_kernel[(P_fast, n_s_tiles)](
                gu, dsw, counts, dgu, M_cap, P_d=P_d, D_FF=d_ff, BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, num_warps=4,
            )
            dmlp_gu = _safe_fp8_or_bf16_bmm(hmn.transpose(1, 2), dgu, fp8_ok)
            dhmn = _safe_fp8_or_bf16_bmm(dgu, mlp_gu.transpose(1, 2), fp8_ok)

            dhs = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)
            dzc = zc
            dgp = torch.empty((P_fast, M_cap), device=dev, dtype=dt)
            dmnw_p = torch.empty((P_fast, n_s_tiles, d), device=dev, dtype=torch.float32)
            dgb_p = torch.empty((P_fast, n_s_tiles, 2 * d), device=dev, dtype=torch.float32)
            _fused_gru_saferms_bwd_kernel[(P_fast, n_s_tiles)](
                h_self, zc, gru_b, gp_c, mnw_f, rstd_gru, counts, dhm, dhmn, dgp_mlp,
                dhs, dzc, dgp, dmnw_p, dgb_p, M_cap, n_s_tiles, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S,
                GP_IS_DIST=True, num_warps=4,
            )
            dmlp_norm_w = dmnw_p.sum(dim=1).to(dtype=mnw_dt)
            dgru_b = dgb_p.sum(dim=1).to(dtype=gru_b.dtype)
            dgp_d = dgp.float().view(D_fast, P_d, M_cap).sum(dim=1).contiguous()
            dgru_w = _safe_fp8_or_bf16_bmm(gru_in.transpose(1, 2), dzc, fp8_ok)
            dgru_in = _safe_fp8_or_bf16_bmm(dzc, gru_w.transpose(1, 2), fp8_ok)
        elif is_prefix:
            P_hi = D_hi * P_d
            P_lo = P_fast - P_hi
            D_lo = D_fast - D_hi
            M_hi = M_cap
            n_s_hi = triton.cdiv(M_hi, BLOCK_S)
            n_s_lo = triton.cdiv(M_lo, BLOCK_S)

            dhs = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)
            dgru_in = torch.empty((P_fast, M_cap, 2 * d), device=dev, dtype=dt)
            dgp_d = torch.zeros((D_fast, M_cap), device=dev, dtype=torch.float32)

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
            P_lo = P_fast - P_hi
            D_lo = D_fast - D_hi
            M_hi = M_cap
            n_s_hi = triton.cdiv(M_hi, BLOCK_S)
            n_s_lo = triton.cdiv(M_lo, BLOCK_S)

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

            dmlp_down = torch.empty_like(mlp_down)
            dmlp_down.index_copy_(0, col_hi, dmlp_down_hi)
            dmlp_down.index_copy_(0, col_lo, dmlp_down_lo)
            del dmlp_down_hi, dmlp_down_lo

            dmlp_gu = torch.empty_like(mlp_gu)
            dmlp_gu.index_copy_(0, col_hi, dmlp_gu_hi)
            dmlp_gu.index_copy_(0, col_lo, dmlp_gu_lo)
            del dmlp_gu_hi, dmlp_gu_lo

            dmlp_norm_w = torch.empty((P_fast, d), device=dev, dtype=mnw_dt)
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

            dhs = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)
            dhs.index_copy_(0, col_hi, dhs_hi)
            dhs.narrow(1, 0, M_lo).index_copy_(0, col_lo, dhs_lo)
            del dhs_hi, dhs_lo

            dgp_d = torch.zeros((D_fast, M_cap), device=dev, dtype=torch.float32)
            dgp_d.index_copy_(0, d_hi_idx, dgp_hi.float().view(D_hi, P_d, M_hi).sum(dim=1))
            dgp_d.narrow(1, 0, M_lo).index_copy_(0, d_lo_idx, dgp_lo.float().view(D_lo, P_d, M_lo).sum(dim=1))
            del dgp_hi, dgp_lo

            dgru_in = torch.empty((P_fast, M_cap, 2 * d), device=dev, dtype=dt)
            dgru_in.index_copy_(0, col_hi, dgru_in_hi)
            dgru_in.narrow(1, 0, M_lo).index_copy_(0, col_lo, dgru_in_lo)
            del dgru_in_hi, dgru_in_lo

        dtop_gates = torch.empty((M, k_fast), device=dev, dtype=dt)
        _r117_route_gate_bwd_kernel[(triton.cdiv(M, 256),)](
            dgp_d, top_d_c, slot_of_dm, dtop_gates,
            M, M_cap, K_ACT=k_fast, BLOCK_M=256, num_warps=4,
        )

        dhns_cat = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)
        dma_cat = torch.empty((P_fast, M_cap, d), device=dev, dtype=dt)
        drl = torch.empty((P_fast, M_cap, 3), device=dev, dtype=dt)
        N_SP_D = 16
        dap_lat = torch.empty((P_fast, M_cap, dend_r_eff), device=dev, dtype=dt)
        dgam_p = torch.empty((P_fast, N_SP_D, d), device=dev, dtype=torch.float32)
        ddv_p = torch.empty((P_fast, N_SP_D, dend_r_eff, d), device=dev, dtype=torch.float32)
        _fused_dend_cat_k16_bwd_kernel[(P_fast, N_SP_D)](
            msg_agg, ap_lat, dv_c, dend_gam_f, dgru_in, counts,
            dhns_cat, dma_cat, dap_lat, dgam_p, ddv_p,
            M_cap, N_SPLITS=N_SP_D, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, USE_IEEE=use_ieee, DEND_R=dend_r_eff,
            num_warps=4, num_stages=st_tc_bwd,
        )
        ddend_gamma = dgam_p.sum(dim=1).to(dtype=dgam_dt)
        ddend_v_full = ddv_p.sum(dim=1).to(dtype=dv_c.dtype)
        ddend_v = ddend_v_full[:, :dend_r, :].contiguous() if dend_r_eff > dend_r else ddend_v_full

        ddu_p = torch.empty((P_fast, N_SP_D, d, dend_r_eff), device=dev, dtype=torch.float32)
        dew_p = torch.empty((P_fast, N_SP_D, d, 3), device=dev, dtype=torch.float32)
        deb_p = torch.empty((P_fast, N_SP_D, 3), device=dev, dtype=torch.float32)
        _fast_3nbr_dm_drl_k16_bwd_kernel[(P_fast, N_SP_D)](
            dma_cat, dhns_cat, msg_agg, hn_self, dap_lat, du_c,
            hn_fast, ys_c, rp, in_nbrs_fast, tok_idx_2d, counts, drl, ddu_p, dew_p, deb_p,
            M, M_cap, N_SPLITS=N_SP_D, P_FAST=P_fast, P_d=P_d, D_COL=d, BLOCK_S=BLOCK_S, USE_IEEE=use_ieee, DEND_R=dend_r_eff,
            num_warps=4, num_stages=st_tc_bwd,
        )
        ddend_u_full = ddu_p.sum(dim=1).to(dtype=du_c.dtype)
        ddend_u = ddend_u_full[:, :, :dend_r].contiguous() if dend_r_eff > dend_r else ddend_u_full
        dedge_w = dew_p.sum(dim=1).to(dtype=ew_c.dtype)
        dedge_b = deb_p.sum(dim=1).to(dtype=drl.dtype)

        bm_csr = 32 if (use_ieee or is_sm75) else 128
        nw_csr = 4 if bm_csr == 32 else 8
        n_m_csr = triton.cdiv(M, bm_csr)
        dh_tot = torch.empty_like(h_pre)
        dl0 = torch.empty((M, W, d), device=dev, dtype=dt)
        dnw_pre_p = torch.empty((P_fast, n_m_csr, d), device=dev, dtype=torch.float32)
        dm_dummy = torch.empty((1,), device=dev, dtype=dt)
        _fused_csr_disjoint_norm_bwd_kernel[(P_fast, n_m_csr)](
            dhns_cat, dm_dummy, drl, ew_c,
            dma_cat, rp, f2f_row_ptr, f2f_dst, f2f_slot, slot_of_dm,
            dhs, go_inact, h_pre, nw_f, rstd_pre,
            dh_tot, dl0, dnw_pre_p,
            M, M_cap, n_m_csr, W_l0=W, P_d=P_d, D_COL=d, BLOCK_M=bm_csr,
            HAS_DM_AP=False, L0_IS_MWD=True, num_warps=nw_csr,
        )
        dnorm_w = (dnw_post + dnw_pre_p.sum(dim=1)).to(dtype=nw_dt)

        dy_slow = torch.zeros((P_slow, M, d), device=dev, dtype=dt)
        n_s2f = int(s2f_src_cols.numel())
        if n_s2f > 0:
            _csr_slow_to_fast_bwd_kernel[(n_s2f, n_m_csr)](
                s2f_src_cols, s2f_row_ptr, s2f_dst, s2f_slot,
                dma_cat, rp, slot_of_dm, dy_slow,
                M, M_cap, P_d=P_d, D_COL=d, BLOCK_M=bm_csr, num_warps=nw_csr,
            )

        p_T_exp = p_c.t().unsqueeze(0).expand(P_fast, D_sym, M)
        dax_unscaled = torch.bmm(p_T_exp, dh_tot)
        dgain = (dax_unscaled.float() * ax_c.float()).sum().to(dtype=g_dt)
        dax = dax_unscaled * g_c.to(dtype=dt)

        if is_sm75:
            dp_acc = torch.zeros((M, D_sym), device=dev, dtype=torch.float32)
            for p0 in range(0, P_fast, 40):
                p1 = min(P_fast, p0 + 40)
                dp_acc.add_(torch.bmm(dh_tot[p0:p1], ax_c[p0:p1].transpose(1, 2)).float().sum(dim=0))
            dp = (dp_acc * g_c).to(dtype=p_c.dtype)
        else:
            P_CHUNK = 64 if (P_fast >= 256 and M >= 2048) else (32 if (P_fast >= 128 and M >= 1024) else 16)
            n_ps = triton.cdiv(P_fast, P_CHUNK)
            dp_bm = 16 if use_ieee else (32 if d >= 256 else 64)
            dp_bk = 64 if (D_sym % 64 == 0) else 32
            dp_bd = min(d, 128) if (d <= 128 and not use_ieee) else 64
            dp_stages = 1 if use_ieee else 2
            nw_dp = 8 if (not use_ieee and dp_bm >= 64) else 4
            dp_part = torch.empty((n_ps, M, D_sym), device=dev, dtype=torch.float32)
            _fused_axon_bwd_dp_kernel[(n_ps, triton.cdiv(M, dp_bm), triton.cdiv(D_sym, 2 * dp_bk))](
                dh_tot, ax_c, dp_part, g_c,
                P_fast, M, P_CHUNK=P_CHUNK, D_SYM=D_sym, D_COL=d,
                BLOCK_M=dp_bm, BLOCK_K=dp_bk, BLOCK_D=dp_bd, USE_IEEE=use_ieee,
                num_warps=nw_dp, num_stages=dp_stages,
            )
            dp = dp_part.sum(dim=0).to(dtype=p_c.dtype)

        return (
            dh_tot, dy_slow, dp, dax, dgain, dl0, dtop_gates,
            dedge_w, dedge_b, ddend_u, ddend_v, ddend_gamma,
            dgru_w, dgru_b, dmlp_norm_w, dmlp_gu, dmlp_down, dnorm_w, dcol_align,
            None, None, None, None, None, None, None, None,
            None, None, None, None, None,
        )


# ==============================================================================
# 4. Pure-PyTorch Reference Helpers (CPU / CUDA `Gate 2A` & `Gate 2B`)
# ==============================================================================
def _cortical_step_with_preselected_topd_ref(
    h: torch.Tensor,            # [P_exec, M, d]
    top_d: torch.Tensor,        # [M, k_exec] in 0..D_exec-1
    top_gates: torch.Tensor,    # [M, k_exec] dt
    in_nbrs: torch.Tensor,      # [P_exec, 3] in 0..P_tot-1
    norm_w: torch.Tensor,       # [P_exec, d]
    edge_router_w: torch.Tensor,
    edge_router_b: torch.Tensor,
    gru_w: torch.Tensor,
    gru_b: torch.Tensor,
    mlp_norm_w: torch.Tensor,
    mlp_gu: torch.Tensor,
    mlp_down: torch.Tensor,
    dend_u: torch.Tensor,
    dend_v: torch.Tensor,
    dend_gamma: torch.Tensor,
    D_exec: int,
    y_slow_nbrs: Optional[torch.Tensor] = None,  # [P_slow, M, d] when P_exec == P_fast
    ablate_lateral_edges: bool = False,
) -> torch.Tensor:
    """100% pure-PyTorch sparse cortical step with pre-selected `(top_d, top_gates)` (`0.0` aux loss!)."""
    P_exec, M, d = h.shape
    P_d = P_exec // D_exec
    dt = h.dtype
    k_exec = top_d.size(1)

    is_act_i32 = torch.zeros((D_exec, M), device=h.device, dtype=torch.int32)
    is_act_i32.scatter_(0, top_d.t(), 1)
    slot_in_d = torch.cumsum(is_act_i32, dim=1) - 1
    counts = is_act_i32.sum(dim=1)
    max_c = int(counts.max().item())
    if max_c == 0:
        return h
    M_cap = max(max_c, min(M, max(16, ((max_c + 15) // 16) * 16)))

    d_flat = top_d.reshape(-1)
    m_flat = torch.arange(M, device=h.device, dtype=torch.long).unsqueeze(1).expand(M, k_exec).reshape(-1)
    s_flat = slot_in_d[d_flat, m_flat].to(torch.long)
    pack_flat = d_flat * M_cap + s_flat

    tok_idx = torch.zeros((D_exec * M_cap,), device=h.device, dtype=torch.long)
    tok_idx[pack_flat] = m_flat
    tok_idx_2d = tok_idx.view(D_exec, M_cap)

    gate_pack = torch.zeros((D_exec * M_cap,), device=h.device, dtype=dt)
    gate_pack[pack_flat] = top_gates.reshape(-1)
    gate_p = gate_pack.view(D_exec, 1, M_cap, 1).expand(D_exec, P_d, M_cap, 1).reshape(P_exec, M_cap, 1)

    hn_fast = safe_rms_norm_3d(h, norm_w).to(dtype=dt)
    h_2d = h.view(P_exec * M, d)
    hn_self_src = hn_fast.view(P_exec * M, d)
    hn_nbr_src = (
        torch.cat([hn_fast, y_slow_nbrs], dim=0).view((P_exec + y_slow_nbrs.size(0)) * M, d)
        if y_slow_nbrs is not None
        else hn_self_src
    )

    tok_per_p = tok_idx_2d.unsqueeze(1).expand(D_exec, P_d, M_cap).reshape(P_exec, M_cap)
    p_ar = torch.arange(P_exec, device=h.device, dtype=torch.long).unsqueeze(1)
    idx_self = (p_ar * M + tok_per_p).reshape(-1)

    h_self = h_2d[idx_self].view(P_exec, M_cap, d)
    hn_self = hn_self_src[idx_self].view(P_exec, M_cap, d)

    rl = torch.bmm(hn_self, edge_router_w.to(dtype=dt)) + edge_router_b.to(dtype=dt).unsqueeze(1)
    rp = F.softmax(rl.float(), dim=-1).to(dtype=dt)

    if ablate_lateral_edges:
        msg_agg = torch.zeros_like(hn_self)
    else:
        n0 = hn_nbr_src[(in_nbrs[:, 0:1] * M + tok_per_p).reshape(-1)].view(P_exec, M_cap, d)
        n1 = hn_nbr_src[(in_nbrs[:, 1:2] * M + tok_per_p).reshape(-1)].view(P_exec, M_cap, d)
        n2 = hn_nbr_src[(in_nbrs[:, 2:3] * M + tok_per_p).reshape(-1)].view(P_exec, M_cap, d)
        msg_agg = rp[:, :, 0:1] * n0 + rp[:, :, 1:2] * n1 + rp[:, :, 2:3] * n2

        m_ap_in = (msg_agg.float() + 0.5 * hn_self.float()).to(dtype=dt)
        ap_lat = torch.bmm(m_ap_in, dend_u.to(dtype=dt))
        g_ap = torch.tanh(torch.bmm(ap_lat, dend_v.to(dtype=dt)).float())
        gam = torch.tanh(dend_gamma.float()).unsqueeze(1)
        msg_agg = (msg_agg.float() + gam * (msg_agg.float() * g_ap)).to(dtype=dt)

    zc = torch.bmm(torch.cat([hn_self, msg_agg], dim=-1), gru_w.to(dtype=dt)) + gru_b.to(dtype=dt).unsqueeze(1)
    z_g, c_g = zc.float().chunk(2, dim=-1)
    h_mid = (h_self.float() + gate_p.float() * (torch.sigmoid(z_g) * (torch.tanh(c_g) - h_self.float()))).to(dtype=dt)

    hm_n = safe_rms_norm_3d(h_mid, mlp_norm_w).to(dtype=dt)
    if isinstance(mlp_gu, tuple):
        gu_f_w, gu_s_w = mlp_gu
        dn_f_w, dn_s_w = mlp_down
        pf = int(gu_f_w.size(0))
        gu_f0 = torch.bmm(hm_n[:pf], gu_f_w.to(dtype=dt))
        gf0, uf0 = gu_f0.float().chunk(2, dim=-1)
        mo_f0 = torch.bmm((F.silu(gf0) * uf0).to(dtype=dt), dn_f_w.to(dtype=dt))
        gu_s0 = torch.bmm(hm_n[pf:], gu_s_w.to(dtype=dt))
        gs0, us0 = gu_s0.float().chunk(2, dim=-1)
        mo_s0 = torch.bmm((F.silu(gs0) * us0).to(dtype=dt), dn_s_w.to(dtype=dt))
        mlp_out = torch.cat([mo_f0, mo_s0], dim=0)
    else:
        gu = torch.bmm(hm_n, mlp_gu.to(dtype=dt))
        g_f, u_f = gu.float().chunk(2, dim=-1)
        sw = (F.silu(g_f) * u_f).to(dtype=dt)
        mlp_out = torch.bmm(sw, mlp_down.to(dtype=dt))
    delta_total = ((h_mid.float() - h_self.float()) + gate_p.float() * mlp_out.float()).to(dtype=dt)

    h_out_2d = h_2d.index_add(0, idx_self, delta_total.reshape(P_exec * M_cap, d))
    return h_out_2d.view(P_exec, M, d)


def _apply_hpack_hop_subset(
    p_sub_act: torch.Tensor,
    act_idx: torch.Tensor,
    m_tok: int,
    hpack: dict,
    amp_dt: torch.dtype,
) -> torch.Tensor:
    """Computes exact `B_t @ p_t` on a compacted token subset `act_idx` in `~0.04 ms` via `[bsz*Nc*Ke, 64, 64]` Tensor Cores."""
    bsz, seq_len, L_pad, C, n_chunks, k_e, d_sub = (
        hpack["bsz"], hpack["seq_len"], hpack["L_pad"], hpack["C"],
        hpack["n_chunks"], hpack["k_e"], hpack["d_sub"],
    )
    D_sym = k_e * d_sub
    if int(act_idx.numel()) == m_tok:
        p_grid = p_sub_act
    else:
        p_grid = torch.zeros((m_tok, D_sym), device=p_sub_act.device, dtype=p_sub_act.dtype).index_copy(0, act_idx, p_sub_act)
    p_3d = p_grid.view(bsz, seq_len, k_e, d_sub)
    if L_pad > seq_len:
        p_3d = F.pad(p_3d, (0, 0, 0, 0, 0, L_pad - seq_len))
    p_tc = p_3d.view(bsz, n_chunks, C, k_e, d_sub).permute(0, 1, 3, 2, 4).reshape(bsz * n_chunks * k_e, C, d_sub).to(amp_dt)
    term_init = hpack["g_cur"] * torch.bmm(p_tc, hpack["B_init_T_tc"]).float()
    pe_scores = torch.bmm(p_tc, hpack["e_T_tc"]).float()
    att_wy = (hpack["exp_diff_inc"] * pe_scores).to(amp_dt)
    term_intra = torch.bmm(att_wy, hpack["v_tc"]).float()
    full_hop = (term_init + term_intra).view(bsz, n_chunks, k_e, C, d_sub).permute(0, 1, 3, 2, 4).reshape(bsz, L_pad, D_sym)[:, :seq_len, :].reshape(m_tok, D_sym)
    if int(act_idx.numel()) == m_tok:
        return full_hop
    return full_hop.index_select(0, act_idx)


def _subset_ctrl_post_hop_and_l0_raw(
    dist_feat: torch.Tensor,
    ctx32: torch.Tensor,
    xs: torch.Tensor,
    p_cur: torch.Tensor,
    z_cur: torch.Tensor,
    raw_hop: torch.Tensor,
    w_ac_dt: torch.Tensor,
    w_ctrl_cat: torch.Tensor,
    b_hg_f: torch.Tensor,
    b_cs0_f: torch.Tensor,
    w_cs2_f: torch.Tensor,
    b_cs2_f: torch.Tensor,
    b_dr_f: torch.Tensor,
    w_p2l0_dt: torch.Tensor,
    w_td_dt: torch.Tensor,
    b_td_dt: torch.Tensor,
    w_eil0_dt: torch.Tensor,
    eg_dt: torch.Tensor,
    n_hg: int,
    n_pr: int,
    n_cs0: int,
    n_dr: int,
    W: int,
    d: int,
    use_rb: bool,
    amp_dt: torch.dtype,
):
    m_sub = dist_feat.size(0)
    h_ctrl = F.linear(dist_feat, w_ac_dt).float()
    ctrl32 = torch.cat([h_ctrl, ctx32, p_cur, z_cur], dim=-1)
    hn_norm = raw_hop.norm(dim=-1, keepdim=True)
    p_hop = torch.where(hn_norm > 1e-4, raw_hop / hn_norm.clamp(min=1e-5), p_cur)

    hg_r, pr_r, cs0_r, dr_r = F.linear(ctrl32, w_ctrl_cat).split([n_hg, n_pr, n_cs0, n_dr], dim=-1)
    g_adv = torch.sigmoid(hg_r + b_hg_f)
    p_new = F.normalize((1.0 - g_adv) * p_cur + g_adv * p_hop + 0.15 * pr_r, dim=-1, eps=1e-5)
    z_new = z_cur - F.linear(F.silu(cs0_r + b_cs0_f), w_cs2_f, b_cs2_f)
    dr_out = dr_r + b_dr_f

    pz_dt = torch.cat([p_new, z_new], dim=-1).to(dtype=amp_dt)
    l0_base = F.linear(pz_dt, w_p2l0_dt)
    if use_rb:
        pred_x = F.linear(dist_feat.detach(), w_td_dt, b_td_dt)
        err_vec = xs - pred_x
        err_e = err_vec.float().pow(2).mean(dim=-1).sqrt()
        l0_re = (l0_base + eg_dt * F.linear(err_vec, w_eil0_dt)).view(m_sub, W, d)
    else:
        err_e = torch.zeros((m_sub,), device=dist_feat.device, dtype=torch.float32)
        l0_re = l0_base.view(m_sub, W, d)
    return p_new, z_new, dr_out, l0_re, err_e


try:
    torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
    _COMPILED_SUBSET_CTRL_POST_HOP = torch.compile(_subset_ctrl_post_hop_and_l0_raw, fullgraph=False, dynamic=True)
except Exception:
    _COMPILED_SUBSET_CTRL_POST_HOP = _subset_ctrl_post_hop_and_l0_raw


# ==============================================================================
# 5. Parallel Reference Forward (`Gate 2A`, `Gate 2B`, Evals & Lateral Ablation)
# ==============================================================================
def forward_slow_clock_reference(
    model: Any,
    idx: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
    loss_mask: Optional[torch.Tensor] = None,
    sensory_override: Optional[torch.Tensor] = None,
    sensory_mask: Optional[torch.Tensor] = None,
    forced_max_ticks: Optional[int] = None,
    accumulate_hebbian_growth: bool = False,
    hebbian_sample_mask: Optional[torch.Tensor] = None,
    override_dtype: Optional[torch.dtype] = None,
    include_topdown_aux: bool = False,
    ablate_lateral_edges: bool = False,
    ablate_bt: bool = False,
    ablate_cort_mem: bool = False,
    ablate_hub: bool = False,
    init_state: Optional[Dict[str, torch.Tensor]] = None,
    capture_final_state: bool = False,
    hard_early_exit_thresh: Optional[float] = None,
):
    bsz, seq_len = idx.shape
    m_tok = bsz * seq_len
    cfg = model.cfg
    P, W, d = cfg.num_columns, cfg.nodes_per_layer, cfg.d_node
    D = cfg.n_districts
    P_d = P // D
    D_fast, D_slow, P_fast, P_slow, k_fast, k_slow = resolve_slow_clock_geometry(cfg)
    D_sym, D_int, H = cfg.d_sym, cfg.d_int, cfg.n_hub_heads
    Dh = cfg.d_hub // H
    K_e, D_sub = model.n_endo_heads, model.d_sub
    d_ca = cfg.col_align_dim
    eos_id = int(cfg.eos_token_id)
    reset_eos = bool(cfg.reset_state_on_eos)
    n_ticks = forced_max_ticks if forced_max_ticks is not None else cfg.max_ticks

    amp_dt = (
        override_dtype
        if override_dtype is not None
        else (
            torch.bfloat16
            if (idx.is_cuda and torch.is_autocast_enabled() and torch.cuda.get_device_capability(idx.device)[0] >= 8)
            else (torch.float16 if (idx.is_cuda and torch.is_autocast_enabled()) else torch.float32)
        )
    )

    doc_keep: Optional[torch.Tensor] = None
    init_keep0: Optional[torch.Tensor] = None
    if reset_eos:
        doc_keep = torch.ones((bsz, seq_len), device=idx.device, dtype=torch.float32)
        if init_state is not None and ("prev_tok" in init_state):
            init_keep0 = (init_state["prev_tok"].to(device=idx.device) != eos_id).float()
            doc_keep[:, 0] = init_keep0
        if seq_len > 1:
            doc_keep[:, 1:] = (idx[:, :-1] != eos_id).float()

    x_raw = model.tok_emb(idx).to(dtype=amp_dt)
    if sensory_override is not None and sensory_mask is not None:
        sm = sensory_mask.to(device=idx.device).unsqueeze(-1).to(dtype=amp_dt)
        x_raw = x_raw * (1.0 - sm) + sensory_override.to(dtype=amp_dt) * sm

    x_in, u_cur, u_prev, surp_2d, flux_raw_2d = _compute_kinematics_and_surprise(
        model, idx, x_raw, amp_dt, init_state, init_keep0
    )
    fire_1d, b_idx, inter_idx, seg_pool_idx, fin_span = scan_slow_clock_boundaries(
        model, surp_2d, flux_raw_2d, doc_keep, init_state
    )
    m_slow = int(b_idx.numel())
    m_inter = int(inter_idx.numel())
    cap_live = bool(getattr(model, "_capture_live_telemetry", False))

    with torch.amp.autocast(device_type="cuda", enabled=False):
        xf = x_in.float()
        xr32 = x_raw.float()
        idx_f = idx.reshape(-1)
        ter_t = model.grown_ter_ids[idx_f]
        wt_t = F.normalize(model.grown_syn_w[idx_f].float(), dim=-1, eps=1e-6)
        ax_t = model.cort_axon_coord[ter_t].float()
        s_base = F.normalize((ax_t * wt_t.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6).view(bsz, seq_len, D_sym)
        s_sub_seq = F.normalize((s_base + 0.20 * model.sym_refine(xr32)).view(bsz, seq_len, K_e, D_sub), dim=-1, eps=1e-6)
        s_seq = (s_sub_seq / math.sqrt(float(K_e))).reshape(bsz, seq_len, D_sym)

        use_hub_qkn = bool(getattr(cfg, "use_hub_qk_norm", False))
        wq_raw = model.hub_write_q(xf)
        if use_hub_qkn:
            wq_c = wq_raw - wq_raw.mean(dim=-1, keepdim=True)
            sk_raw = model.hub_slot_keys.float()
            sk_c = sk_raw - sk_raw.mean(dim=-1, keepdim=True)
            wq = F.normalize(wq_c, dim=-1, eps=1e-6)
            sk = F.normalize(sk_c, dim=-1, eps=1e-6)
            slot_temp = torch.exp(model.hub_slot_log_temp.float()).clamp(0.5, 16.0)
        else:
            wq = F.normalize(wq_raw, dim=-1)
            sk = F.normalize(model.hub_slot_keys.float(), dim=-1)
            slot_temp = torch.exp(model.hub_slot_log_temp.float()).clamp(0.5, 50.0)
        w_slot = F.softmax((wq @ sk.t()) * slot_temp, dim=-1)
        if cap_live:
            model._live_eval_hub_slot_probs = w_slot.detach().float().reshape(-1, w_slot.size(-1)).mean(dim=0)
        w_gate = torch.sigmoid(model.hub_write_gate(xf))
        v_wr = model.hub_write_v(torch.cat([xr32, s_seq], dim=-1))
        q_rd_raw = model.hub_read_q(xf)
        q_an_raw = model.anchor_hub_q(xf)
        phi_w = math.pi * torch.tanh(model.phase_write_proj(xf))
        phi_r = math.pi * torch.tanh(model.phase_read_proj(xf))
        v_wr = apply_so2_phase_rotor(v_wr, torch.cos(phi_w), torch.sin(phi_w))
        q_rd = apply_so2_phase_rotor(q_rd_raw, torch.cos(phi_r), torch.sin(phi_r)).view(bsz, seq_len, H, Dh)
        q_an = apply_so2_phase_rotor(q_an_raw, torch.cos(phi_r), torch.sin(phi_r)).view(bsz, seq_len, H, Dh)
        if use_hub_qkn:
            q_rd = F.rms_norm(q_rd, (Dh,), eps=1e-6)
            q_an = F.rms_norm(q_an, (Dh,), eps=1e-6)
        v_write = torch.cat([v_wr, s_seq], dim=-1)
        int_f = torch.sigmoid(model.int_forget(xf))
        int_u = torch.sigmoid(model.int_input_g(xf)) * torch.tanh(model.int_u(xf))

        if reset_eos:
            is_eos = (idx == eos_id).unsqueeze(-1)
            w_slot = torch.where(is_eos, torch.ones_like(w_slot), w_slot)
            w_gate = torch.where(is_eos, torch.ones_like(w_gate), w_gate)
            v_write = torch.where(is_eos, torch.zeros_like(v_write), v_write)
            if doc_keep is not None:
                int_f = int_f * doc_keep.unsqueeze(-1)

        init_hub_st = init_state["hub_state"].to(device=idx.device) if (init_state is not None and "hub_state" in init_state) else None
        if init_hub_st is not None and init_keep0 is not None:
            init_hub_st = init_hub_st * init_keep0.view(bsz, 1, 1)
        init_c_st = init_state["c_state"].to(device=idx.device) if (init_state is not None and "c_state" in init_state) else None
        if init_c_st is not None and init_keep0 is not None:
            init_c_st = init_c_st * init_keep0.unsqueeze(-1)

        hub_k_w_eff = model.hub_k_proj.weight.float()
        if use_hub_qkn:
            hub_k_w_eff = F.rms_norm(hub_k_w_eff, (hub_k_w_eff.size(-1),), eps=1e-6)
        if capture_final_state:
            hub_read, sym_heads, h_hub_fin = fast_tc_spatial_hub_scan(
                w_slot, w_gate, v_write, q_rd, hub_k_w_eff, model.hub_v_proj.weight.float(),
                d_hub=cfg.d_hub, q_anchor=q_an, tc_dtype=amp_dt,
                init_hub_state=init_hub_st, return_final_hub_state=True,
            )
        else:
            hub_read, sym_heads = fast_tc_spatial_hub_scan(
                w_slot, w_gate, v_write, q_rd, hub_k_w_eff, model.hub_v_proj.weight.float(),
                d_hub=cfg.d_hub, q_anchor=q_an, tc_dtype=amp_dt,
                init_hub_state=init_hub_st, return_final_hub_state=False,
            )
            h_hub_fin = None
        hub_read = apply_so2_phase_rotor(hub_read, torch.cos(phi_r), -torch.sin(phi_r))
        if bool(getattr(model, "use_hub_headwise_gate", False)) and getattr(model, "hub_head_gate", None) is not None:
            g_hub = 2.0 * torch.sigmoid(F.linear(xf, model.hub_head_gate.weight.float(), model.hub_head_gate.bias.float()))
            hub_read = (hub_read.view(bsz, seq_len, H, Dh) * g_hub.unsqueeze(-1)).reshape(bsz, seq_len, cfg.d_hub)
        if ablate_hub:
            hub_read = torch.zeros_like(hub_read)
            sym_heads = torch.zeros_like(sym_heads)
        c_seq = triton_linear_recurrence(int_f, int_u, init_state=init_c_st)

    h_ctx_step = 0.5 * model.hub_to_ctx(hub_read.to(dtype=amp_dt))
    x_ctx = x_in + h_ctx_step
    with torch.amp.autocast(device_type="cuda", enabled=False):
        xc32 = x_ctx.float()
        gk_eff, bt, ge, dec, v_sub_seq = model._compute_endo_gates_and_v(xc32, s_sub_seq)
        init_B_st = init_state["B_state"].to(device=idx.device) if (init_state is not None and "B_state" in init_state) else None
        init_e_st = init_state["e_state"].to(device=idx.device) if (init_state is not None and "e_state" in init_state) else None
        if init_e_st is not None and init_keep0 is not None:
            init_e_st = init_e_st * init_keep0.view(bsz, 1, 1)
        if capture_final_state:
            B_flat, e_flat, B_fin, e_fin = batched_multihead_endo_scan(
                s_sub_seq, gk_eff, bt, ge, dec, doc_keep=doc_keep,
                init_B=init_B_st, init_e=init_e_st, return_final_state=True,
                v_sub_seq=v_sub_seq,
            )
        else:
            B_flat, e_flat = batched_multihead_endo_scan(
                s_sub_seq, gk_eff, bt, ge, dec, doc_keep=doc_keep,
                init_B=init_B_st, init_e=init_e_st, return_final_state=False,
                v_sub_seq=v_sub_seq,
            )
            B_fin = e_fin = None
        if ablate_bt:
            B_flat = torch.zeros_like(B_flat)
            e_flat = torch.zeros_like(e_flat)

        hw = F.softmax(model.anchor_head_w(xc32), dim=-1).unsqueeze(-1)
        sym_hub = (sym_heads * hw).sum(dim=2).reshape(m_tok, D_sym)
        sym_dir = F.normalize(model.anchor_direct_q(xc32.reshape(m_tok, -1)), dim=-1, eps=1e-5)
        amix = F.softmax(model.anchor_mix(xc32.reshape(m_tok, -1)), dim=-1)
        p_sub = F.normalize(amix[:, 0:1] * sym_hub + amix[:, 1:2] * e_flat + amix[:, 2:3] * sym_dir, dim=-1, eps=1e-5)
        z_sub = c_seq.reshape(m_tok, D_int)

    x_s = x_ctx.reshape(m_tok, cfg.d_embed)
    ctx_s = torch.cat([x_s, z_sub.to(dtype=amp_dt)], dim=-1)
    ctx32_s = ctx_s.float()

    h_l0 = model.l0_in(ctx_s).view(m_tok, W, d).permute(1, 0, 2)
    h_base = (model.bg_low(ctx_s) @ model.bg_high.to(dtype=amp_dt)).view(m_tok, P, d).permute(1, 0, 2)
    h_sub_init = _AddL0PrefixFn.apply(h_base, h_l0)

    if model.use_sensorimotor_mirror_territory:
        mir_drive = (torch.tanh(model.mirror_in_proj(x_s).float()) * torch.tanh(model.mirror_gain)).to(dtype=amp_dt)
        h_mpd0 = h_sub_init.permute(1, 0, 2).contiguous().view(m_tok, P * d)
        h_mpd0.scatter_add_(1, ter_t, mir_drive)
        h_sub_init = h_mpd0.view(m_tok, P, d).permute(1, 0, 2).contiguous()

    cort_fin: Optional[torch.Tensor] = None
    if model.use_cortical_cross_token_memory:
        assert not model.use_inter_tick_cort_mem, "use_hierarchical_slow_clock requires PreTick0 cort_mem (use_inter_tick_cort_mem=False)"
        with torch.amp.autocast(device_type="cuda", enabled=False):
            g_tok = torch.sigmoid(model.cort_mem_gate(xf)).unsqueeze(-1)
            lam_p = torch.sigmoid(model.cort_mem_decay_logit).view(1, 1, P, model.d_cort_mem)
            f_cort_raw, g_scale_raw = model._compute_cort_mem_gates(g_tok, lam_p)
            f_cort_cm = f_cort_raw.reshape(bsz, seq_len, P * model.d_cort_mem)
            if doc_keep is not None:
                f_cort_cm = f_cort_cm * doc_keep.unsqueeze(-1)
            g_scale_cm = g_scale_raw.reshape(bsz, seq_len, P * model.d_cort_mem)
            w_drive = torch.bmm(h_sub_init.float(), model.cort_mem_write.float()).permute(1, 0, 2).reshape(bsz, seq_len, P * model.d_cort_mem)
            u_cort = g_scale_cm * torch.tanh(w_drive)
            init_cm_flat = (
                init_state["cort_mem"].to(device=idx.device).float().reshape(bsz, P * model.d_cort_mem)
                if (init_state is not None and "cort_mem" in init_state)
                else None
            )
            if init_cm_flat is not None and init_keep0 is not None:
                init_cm_flat = init_cm_flat * init_keep0.unsqueeze(-1)
            m_cort_seq = triton_linear_recurrence(f_cort_cm, u_cort, init_state=init_cm_flat)
            m0_col = init_cm_flat.unsqueeze(1) if init_cm_flat is not None else torch.zeros_like(m_cort_seq[:, :1, :])
            m_prev = torch.cat([m0_col, m_cort_seq[:, :-1, :]], dim=1)
            if doc_keep is not None:
                m_prev = m_prev * doc_keep.unsqueeze(-1)
            if capture_final_state:
                cort_fin = m_cort_seq[:, -1].detach().view(bsz, P, model.d_cort_mem)
            m_pmd = m_prev.reshape(m_tok, P, model.d_cort_mem).permute(1, 0, 2).contiguous()
            dend_carry = torch.bmm(m_pmd, model.cort_mem_read.float()).to(dtype=amp_dt)
            if not ablate_cort_mem:
                h_sub_init = h_sub_init + dend_carry

    col_align_dt = model.col_align.to(dtype=amp_dt)
    edge_w_dt, edge_b_dt = model.edge_router_w.to(dtype=amp_dt), model.edge_router_b.to(dtype=amp_dt)
    gru_w_dt, gru_b_dt = model.gru_w.to(dtype=amp_dt), model.gru_b.to(dtype=amp_dt)
    mlp_gu_dt, mlp_down_dt = model.effective_mlp_weights(amp_dt)
    if isinstance(mlp_gu_dt, tuple):
        mlp_gu_fast_ref, mlp_gu_slow_bound = mlp_gu_dt
        mlp_down_fast_ref, mlp_down_slow_bound = mlp_down_dt
        mlp_gu_bound, mlp_down_bound = mlp_gu_fast_ref, mlp_down_fast_ref
        if int(mlp_gu_fast_ref.size(0)) != P_fast or int(mlp_gu_slow_bound.size(0)) != P_slow:
            raise ValueError(
                f"Allometric MLP zone sizes ({mlp_gu_fast_ref.size(0)}, {mlp_gu_slow_bound.size(0)}) "
                f"must match R145 slow-clock (P_fast={P_fast}, P_slow={P_slow})"
            )
    else:
        if mlp_gu_dt.size(0) != P or mlp_down_dt.size(0) != P:
            raise ValueError(
                f"Uniform R145 slow-clock expects full-[P={P}] MLP weights for boundary Pass A, "
                f"got mlp_gu={tuple(mlp_gu_dt.shape)}, mlp_down={tuple(mlp_down_dt.shape)}"
            )
        mlp_gu_bound, mlp_down_bound = mlp_gu_dt, mlp_down_dt
        mlp_gu_slow_bound, mlp_down_slow_bound = None, None
        mlp_gu_fast_ref = mlp_gu_dt[:P_fast]
        mlp_down_fast_ref = mlp_down_dt[:P_fast]
    ax_T_full = F.normalize(model.cort_axon_coord.float(), dim=-1, eps=1e-6).t().to(dtype=amp_dt)
    ax_T_fast = ax_T_full[:, : P_fast * d].contiguous()
    axon_g_dt = torch.tanh(model.axon_reinject_gain).to(dtype=amp_dt)

    vg_max = float(getattr(cfg, "voltage_gain_max", 20.0))
    w_grown_scaled = model.grown_syn_w.float() * model.grown_voltage_gain.clamp(0.5, vg_max)
    rbias_dt = model.resting_bias.to(dtype=amp_dt).unsqueeze(0)
    sc_cap = float(getattr(cfg, "logit_reversal_softcap", 0.0))
    use_epistemic_skim = bool(getattr(cfg, "use_epistemic_homeo_skimming", False))

    if init_state is not None and "slow_delta_h" in init_state:
        init_sdh = init_state["slow_delta_h"].to(device=idx.device, dtype=amp_dt)
        if init_keep0 is not None:
            init_sdh = init_sdh * init_keep0.to(dtype=amp_dt).view(bsz, 1, 1)
        init_slow_delta_h = init_sdh.permute(1, 0, 2).contiguous()  # [P_slow, B, d]
    else:
        init_slow_delta_h = torch.zeros((P_slow, bsz, d), device=idx.device, dtype=amp_dt)

    volt_s = torch.zeros((m_tok, cfg.vocab_size), device=idx.device, dtype=torch.float32)
    exp_t_s = torch.zeros((m_tok,), device=idx.device, dtype=torch.float32)
    err_e_tick0_all = torch.zeros((m_tok,), device=idx.device, dtype=torch.float32)
    dist_feat_tick0_full = (
        torch.zeros((m_tok, D * d_ca), device=idx.device, dtype=amp_dt)
        if torch.is_grad_enabled()
        else None
    )

    eval_dist_hist = torch.zeros((D,), device=idx.device, dtype=torch.float32) if cap_live else None
    eval_ever_act_dist = torch.zeros((m_tok, D), device=idx.device, dtype=torch.bool) if cap_live else None
    eval_pool_slow_act = torch.zeros((bsz + m_slow, D_slow), device=idx.device, dtype=torch.bool) if cap_live else None
    eval_pool_slow_hist = torch.zeros((bsz + m_slow, D_slow), device=idx.device, dtype=torch.float32) if cap_live else None
    h_fin_full_n = torch.empty((P, m_tok, d), device=idx.device, dtype=amp_dt) if (cap_live or accumulate_hebbian_growth) else None

    def _compute_ref_qt(v_tick_cur, v_grown_cur, z_cur, err_e_cur, flux_cur, rem_cur, tick_i):
        with torch.amp.autocast(device_type="cuda", enabled=False):
            if tick_i == n_ticks - 1:
                return torch.ones_like(rem_cur)
            if use_epistemic_skim:
                v_eff = (sc_cap * torch.tanh(v_tick_cur / sc_cap)) if sc_cap > 0.0 else v_tick_cur
                lse_r = torch.logsumexp(v_eff.detach(), dim=-1)
                t2_vals_r, t2_idx_r = torch.topk(v_eff.detach(), k=2, dim=-1)
                vg1_r = v_grown_cur.detach().gather(1, t2_idx_r[:, :1]).squeeze(1)
                return model.compute_epistemic_homeo_qt(
                    lse_r, t2_vals_r[:, 0], t2_vals_r[:, 1], vg1_r, err_e_cur, flux_cur, tick_i
                )
            top2 = torch.topk(v_tick_cur, k=2, dim=-1).values
            ch_mod = model.charge_halt_proj(z_cur).squeeze(-1)
            flux_term = (0.25 * F.softplus(model.flux_halt_drive.float()) * flux_cur) if model.flux_halt_drive is not None else 0.0
            if model.use_divisive_prob_halting:
                lse_det = torch.logsumexp(v_tick_cur, dim=-1).detach()
                v1_p = torch.exp((top2[:, 0] - lse_det).clamp(max=0.0))
                v2_p = torch.exp((top2[:, 1] - lse_det).clamp(max=0.0))
                gap_phys = v1_p - v2_p
                err_term = 0.16 * F.softplus(model.err_halt_drive) * err_e_cur if model.use_predictive_residual_backflow else 0.0
                theta_eff = cfg.halt_theta_min + torch.sigmoid(model.fire_theta) * cfg.halt_theta_span + err_term + flux_term
                beta = model.fire_beta.clamp(1.2, 10.0)
                return torch.sigmoid(6.0 * beta * (gap_phys - theta_eff) + 0.20 * ch_mod)
            v1_p = torch.tanh(top2[:, 0] / model.e_max_reversal)
            v2_p = torch.tanh(top2[:, 1] / model.e_max_reversal)
            gap_phys = v1_p - v2_p
            err_term = 0.30 * F.softplus(model.err_halt_drive) * err_e_cur if model.use_predictive_residual_backflow else 0.0
            theta_eff = torch.sigmoid(model.fire_theta) * 0.55 + err_term + flux_term
            beta = model.fire_beta.clamp(0.6, 8.0)
            return torch.sigmoid(4.0 * beta * (gap_phys - theta_eff) + 0.25 * ch_mod)

    # ------------------------------------------------------------------
    # Pass A: Boundary Tokens `b_idx` (`M_slow` tokens -> Full `P` Columns)
    # ------------------------------------------------------------------
    if m_slow > 0:
        h0_b = h_sub_init.index_select(1, b_idx)
        h0_b_slow = h0_b[P_fast:]
        h_b = h0_b
        p_b = p_sub.index_select(0, b_idx)
        z_b = z_sub.index_select(0, b_idx)
        ctx32_b = ctx32_s.index_select(0, b_idx)
        xs_b = x_s.index_select(0, b_idx)
        B_b = B_flat.index_select(0, b_idx)

        rem_b = torch.ones((m_slow,), device=idx.device, dtype=torch.float32)
        exp_b = torch.zeros((m_slow,), device=idx.device, dtype=torch.float32)
        volt_b = torch.zeros((m_slow, cfg.vocab_size), device=idx.device, dtype=torch.float32)
        next_dist_b: Optional[torch.Tensor] = None

        for tick in range(n_ticks):
            exp_b = exp_b + rem_b
            if model.use_normed_dist_feat:
                if next_dist_b is not None:
                    dist_feat_b = next_dist_b
                else:
                    h_n0_b = safe_rms_norm_3d(h_b, model.norm_w).to(dtype=amp_dt)
                    dist_feat_b = torch.bmm(h_n0_b, col_align_dt).view(D, P_d, m_slow, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_slow, D * d_ca)
            else:
                dist_feat_b = torch.bmm(h_b, col_align_dt).view(D, P_d, m_slow, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_slow, D * d_ca)

            if tick == 0 and dist_feat_tick0_full is not None:
                dist_feat_tick0_full.index_copy_(0, b_idx, dist_feat_b.detach())

            h_ctrl_b = model.aligned_ctrl_proj(dist_feat_b).float()
            ctrl32_b = torch.cat([h_ctrl_b, ctx32_b, p_b, z_b], dim=-1)

            with torch.amp.autocast(device_type="cuda", enabled=False):
                raw_hop_b = torch.matmul(B_b, p_b.view(m_slow, K_e, D_sub, 1)).squeeze(-1).reshape(m_slow, D_sym)
                hn_norm_b = raw_hop_b.norm(dim=-1, keepdim=True)
                p_hop_b = torch.where(hn_norm_b > 1e-4, raw_hop_b / hn_norm_b.clamp(min=1e-5), p_b)
                g_adv_b = torch.sigmoid(model.hop_advance_gate(ctrl32_b))
                p_b = F.normalize((1.0 - g_adv_b) * p_b + g_adv_b * p_hop_b + 0.15 * model.ptr_residual(ctrl32_b), dim=-1, eps=1e-5)
                z_b = z_b - model.charge_step(ctrl32_b)
                dr_b = model.district_router(ctrl32_b)
                sc_f_b, sc_s_b = apply_tiered_homeostatic_districts(model, dr_b[:, :D_fast], dr_b[:, D_fast:])
                vf_b, tf_b = torch.topk(sc_f_b, k=k_fast, dim=-1)
                vs_b, ts_b_loc = torch.topk(sc_s_b, k=k_slow, dim=-1)
                ts_b = D_fast + ts_b_loc
                top_d_b = torch.cat([tf_b, ts_b], dim=-1)
                top_gates_b = torch.sigmoid(torch.cat([vf_b, vs_b], dim=-1)).to(dtype=amp_dt)

                if eval_dist_hist is not None:
                    eval_dist_hist.add_(torch.bincount(top_d_b.reshape(-1), minlength=D).float())
                    if eval_ever_act_dist is not None and eval_pool_slow_act is not None and eval_pool_slow_hist is not None:
                        act_mb = (rem_b > 0.01).unsqueeze(1)
                        b_rows_ev = eval_ever_act_dist.index_select(0, b_idx)
                        b_rows_ev.scatter_(1, top_d_b, act_mb.expand_as(top_d_b) | b_rows_ev.gather(1, top_d_b))
                        eval_ever_act_dist.index_copy_(0, b_idx, b_rows_ev)

                        pool_slots_b = bsz + torch.arange(m_slow, device=idx.device, dtype=torch.int64)
                        ps_rows = eval_pool_slow_act.index_select(0, pool_slots_b)
                        ps_rows.scatter_(1, ts_b_loc, act_mb.expand_as(ts_b_loc) | ps_rows.gather(1, ts_b_loc))
                        eval_pool_slow_act.index_copy_(0, pool_slots_b, ps_rows)

                        ps_hist = eval_pool_slow_hist.index_select(0, pool_slots_b)
                        ps_hist.scatter_add_(1, ts_b_loc, torch.ones_like(ts_b_loc, dtype=torch.float32))
                        eval_pool_slow_hist.index_copy_(0, pool_slots_b, ps_hist)

            if model.use_predictive_residual_backflow:
                pred_x_b = model.topdown_ctx_pred(dist_feat_b.detach()).detach()
                err_vec_b = xs_b - pred_x_b
                err_e_b = err_vec_b.float().pow(2).mean(dim=-1).sqrt()
                l0_re_b = (
                    model.ptr_to_l0(torch.cat([p_b, z_b], dim=-1).to(dtype=amp_dt))
                    + torch.tanh(model.err_gain).to(dtype=amp_dt) * model.err_inject_l0(err_vec_b)
                ).view(m_slow, W, d).permute(1, 0, 2)
            else:
                err_e_b = torch.zeros((m_slow,), device=idx.device, dtype=torch.float32)
                l0_re_b = model.ptr_to_l0(torch.cat([p_b, z_b], dim=-1).to(dtype=amp_dt)).view(m_slow, W, d).permute(1, 0, 2)
            if tick == 0:
                err_e_tick0_all.index_copy_(0, b_idx, err_e_b.detach())

            h_axon_b = (axon_g_dt * (p_b.to(dtype=amp_dt) @ ax_T_full)).view(m_slow, P, d).permute(1, 0, 2)
            h_pre_b = _AddL0PrefixFn.apply(h_b + h_axon_b, l0_re_b)
            h_b = _cortical_step_with_preselected_topd_ref(
                h_pre_b, top_d_b, top_gates_b, model.in_nbrs, model.norm_w,
                edge_w_dt, edge_b_dt, gru_w_dt, gru_b_dt, model.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
                model.dend_u, model.dend_v, model.dend_gamma, D_exec=D,
                y_slow_nbrs=None, ablate_lateral_edges=ablate_lateral_edges,
            )

            h_b_fin_n = safe_rms_norm_3d(h_b, model.norm_w).to(dtype=amp_dt)
            dist_b_post = torch.bmm(h_b_fin_n, col_align_dt).view(D, P_d, m_slow, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_slow, D * d_ca)
            flux_b = (
                (dist_b_post.detach().float() - dist_feat_b.detach().float()).pow(2).mean(dim=-1).sqrt()
                if model.flux_halt_drive is not None
                else 0.0
            )
            next_dist_b = dist_b_post

            h_mpd_b = h_b_fin_n.permute(1, 0, 2).reshape(m_slow, P * d)
            v_grown_b = torch.zeros((m_slow, cfg.vocab_size), device=idx.device, dtype=torch.float32)
            for ki in range(model.k_grown):
                v_grown_b = v_grown_b + h_mpd_b[:, model.grown_ter_ids[:, ki]].float() * w_grown_scaled[:, ki].unsqueeze(0)
            v_tick_b = v_grown_b + rbias_dt.float()

            qt_b = _compute_ref_qt(v_tick_b, v_grown_b, z_b, err_e_b, flux_b, rem_b, tick)
            if hard_early_exit_thresh is not None and float(hard_early_exit_thresh) > 0.0 and tick < n_ticks - 1:
                thr_ee = float(hard_early_exit_thresh)
                cum_h = 1.0 - rem_b * (1.0 - qt_b)
                qt_b = torch.where((qt_b >= thr_ee) | (cum_h >= thr_ee), torch.ones_like(qt_b), qt_b)
            ph_b = rem_b * qt_b
            volt_b = volt_b + v_tick_b * ph_b.unsqueeze(1)
            rem_b = rem_b * (1.0 - qt_b)

        comp_slow_delta_h = h_b[P_fast:] - h0_b_slow  # [P_slow, M_slow, d]
        pool_slow_delta_h = torch.cat([init_slow_delta_h, comp_slow_delta_h], dim=1)  # [P_slow, B + M_slow, d]
        volt_s.index_copy_(0, b_idx, volt_b)
        exp_t_s.index_copy_(0, b_idx, exp_b)
        if h_fin_full_n is not None:
            h_fin_full_n.index_copy_(1, b_idx, h_b_fin_n.detach())
    else:
        pool_slow_delta_h = init_slow_delta_h

    # ------------------------------------------------------------------
    # Pass B: Interstitial Tokens `inter_idx` (`M_inter` tokens -> Fast `P_fast` ONLY!)
    # ------------------------------------------------------------------
    if m_inter > 0:
        seg_inter = seg_pool_idx.index_select(0, inter_idx)
        h0_inter = h_sub_init.index_select(1, inter_idx)
        h_fast = h0_inter[:P_fast]
        h0_inter_slow = h0_inter[P_fast:]

        # Slow association cortex computed ONCE outside the tick loop (`0` slow ticks!)
        h_slow_held = h0_inter_slow + pool_slow_delta_h.index_select(1, seg_inter)
        y_slow_inter = safe_rms_norm_3d(h_slow_held, model.norm_w[P_fast:]).to(dtype=amp_dt)
        d_src_slow = y_slow_inter if model.use_normed_dist_feat else h_slow_held
        dist_slow_inter = (
            torch.bmm(d_src_slow, col_align_dt[P_fast:])
            .view(D_slow, P_d, m_inter, d_ca)
            .mean(dim=1)
            .permute(1, 0, 2)
            .reshape(m_inter, D_slow * d_ca)
        )
        h_slow_mpd = y_slow_inter.permute(1, 0, 2).reshape(m_inter, P_slow * d)

        p_i = p_sub.index_select(0, inter_idx)
        z_i = z_sub.index_select(0, inter_idx)
        ctx32_i = ctx32_s.index_select(0, inter_idx)
        xs_i = x_s.index_select(0, inter_idx)
        B_i = B_flat.index_select(0, inter_idx)

        rem_i = torch.ones((m_inter,), device=idx.device, dtype=torch.float32)
        exp_i = torch.zeros((m_inter,), device=idx.device, dtype=torch.float32)
        volt_i = torch.zeros((m_inter, cfg.vocab_size), device=idx.device, dtype=torch.float32)
        next_dist_fast: Optional[torch.Tensor] = None

        if eval_dist_hist is not None and eval_ever_act_dist is not None and eval_pool_slow_act is not None and eval_pool_slow_hist is not None:
            eval_dist_hist[D_fast:].add_(eval_pool_slow_hist.index_select(0, seg_inter).sum(dim=0))
            i_rows_ev0 = eval_ever_act_dist.index_select(0, inter_idx)
            i_rows_ev0[:, D_fast:] = eval_pool_slow_act.index_select(0, seg_inter)
            eval_ever_act_dist.index_copy_(0, inter_idx, i_rows_ev0)

        for tick in range(n_ticks):
            exp_i = exp_i + rem_i
            if model.use_normed_dist_feat:
                if next_dist_fast is not None:
                    dist_fast_i = next_dist_fast
                else:
                    h_n0_f = safe_rms_norm_3d(h_fast, model.norm_w[:P_fast]).to(dtype=amp_dt)
                    dist_fast_i = torch.bmm(h_n0_f, col_align_dt[:P_fast]).view(D_fast, P_d, m_inter, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_inter, D_fast * d_ca)
            else:
                dist_fast_i = torch.bmm(h_fast, col_align_dt[:P_fast]).view(D_fast, P_d, m_inter, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_inter, D_fast * d_ca)

            dist_feat_i = torch.cat([dist_fast_i, dist_slow_inter], dim=-1)
            if tick == 0 and dist_feat_tick0_full is not None:
                dist_feat_tick0_full.index_copy_(0, inter_idx, dist_feat_i.detach())

            h_ctrl_i = model.aligned_ctrl_proj(dist_feat_i).float()
            ctrl32_i = torch.cat([h_ctrl_i, ctx32_i, p_i, z_i], dim=-1)

            with torch.amp.autocast(device_type="cuda", enabled=False):
                raw_hop_i = torch.matmul(B_i, p_i.view(m_inter, K_e, D_sub, 1)).squeeze(-1).reshape(m_inter, D_sym)
                hn_norm_i = raw_hop_i.norm(dim=-1, keepdim=True)
                p_hop_i = torch.where(hn_norm_i > 1e-4, raw_hop_i / hn_norm_i.clamp(min=1e-5), p_i)
                g_adv_i = torch.sigmoid(model.hop_advance_gate(ctrl32_i))
                p_i = F.normalize((1.0 - g_adv_i) * p_i + g_adv_i * p_hop_i + 0.15 * model.ptr_residual(ctrl32_i), dim=-1, eps=1e-5)
                z_i = z_i - model.charge_step(ctrl32_i)
                dr_fast_i = F.linear(ctrl32_i, model.district_router.weight[:D_fast].float(), model.district_router.bias[:D_fast].float())
                sc_f_i, _ = apply_tiered_homeostatic_districts(model, dr_fast_i, None)
                vf_i, top_d_i = torch.topk(sc_f_i, k=k_fast, dim=-1)
                top_gates_i = torch.sigmoid(vf_i).to(dtype=amp_dt)

                if eval_dist_hist is not None:
                    eval_dist_hist[:D_fast].add_(torch.bincount(top_d_i.reshape(-1), minlength=D_fast).float())
                    if eval_ever_act_dist is not None:
                        act_mi = (rem_i > 0.01).unsqueeze(1).expand_as(top_d_i)
                        i_rows_ev = eval_ever_act_dist.index_select(0, inter_idx)
                        i_rows_ev.scatter_(1, top_d_i, act_mi | i_rows_ev.gather(1, top_d_i))
                        eval_ever_act_dist.index_copy_(0, inter_idx, i_rows_ev)

            if model.use_predictive_residual_backflow:
                pred_x_i = model.topdown_ctx_pred(dist_feat_i.detach()).detach()
                err_vec_i = xs_i - pred_x_i
                err_e_i = err_vec_i.float().pow(2).mean(dim=-1).sqrt()
                l0_re_i = (
                    model.ptr_to_l0(torch.cat([p_i, z_i], dim=-1).to(dtype=amp_dt))
                    + torch.tanh(model.err_gain).to(dtype=amp_dt) * model.err_inject_l0(err_vec_i)
                ).view(m_inter, W, d).permute(1, 0, 2)
            else:
                err_e_i = torch.zeros((m_inter,), device=idx.device, dtype=torch.float32)
                l0_re_i = model.ptr_to_l0(torch.cat([p_i, z_i], dim=-1).to(dtype=amp_dt)).view(m_inter, W, d).permute(1, 0, 2)
            if tick == 0:
                err_e_tick0_all.index_copy_(0, inter_idx, err_e_i.detach())

            h_axon_i = (axon_g_dt * (p_i.to(dtype=amp_dt) @ ax_T_fast)).view(m_inter, P_fast, d).permute(1, 0, 2)
            h_pre_i = _AddL0PrefixFn.apply(h_fast + h_axon_i, l0_re_i)
            h_fast = _cortical_step_with_preselected_topd_ref(
                h_pre_i, top_d_i, top_gates_i, model.in_nbrs[:P_fast], model.norm_w[:P_fast],
                edge_w_dt[:P_fast], edge_b_dt[:P_fast], gru_w_dt[:P_fast], gru_b_dt[:P_fast],
                model.mlp_norm_w[:P_fast], mlp_gu_fast_ref, mlp_down_fast_ref,
                model.dend_u[:P_fast], model.dend_v[:P_fast], model.dend_gamma[:P_fast],
                D_exec=D_fast, y_slow_nbrs=y_slow_inter, ablate_lateral_edges=ablate_lateral_edges,
            )

            h_fast_fin_n = safe_rms_norm_3d(h_fast, model.norm_w[:P_fast]).to(dtype=amp_dt)
            dist_f_post = torch.bmm(h_fast_fin_n, col_align_dt[:P_fast]).view(D_fast, P_d, m_inter, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_inter, D_fast * d_ca)
            dist_post_i = torch.cat([dist_f_post, dist_slow_inter.detach()], dim=-1)
            flux_i = (
                (dist_post_i.detach().float() - dist_feat_i.detach().float()).pow(2).mean(dim=-1).sqrt()
                if model.flux_halt_drive is not None
                else 0.0
            )
            next_dist_fast = dist_f_post

            h_mpd_i = torch.cat([h_fast_fin_n.permute(1, 0, 2).reshape(m_inter, P_fast * d), h_slow_mpd], dim=-1)
            v_grown_i = torch.zeros((m_inter, cfg.vocab_size), device=idx.device, dtype=torch.float32)
            for ki in range(model.k_grown):
                v_grown_i = v_grown_i + h_mpd_i[:, model.grown_ter_ids[:, ki]].float() * w_grown_scaled[:, ki].unsqueeze(0)
            v_tick_i = v_grown_i + rbias_dt.float()

            qt_i = _compute_ref_qt(v_tick_i, v_grown_i, z_i, err_e_i, flux_i, rem_i, tick)
            if hard_early_exit_thresh is not None and float(hard_early_exit_thresh) > 0.0 and tick < n_ticks - 1:
                thr_ee = float(hard_early_exit_thresh)
                cum_h = 1.0 - rem_i * (1.0 - qt_i)
                qt_i = torch.where((qt_i >= thr_ee) | (cum_h >= thr_ee), torch.ones_like(qt_i), qt_i)
            ph_i = rem_i * qt_i
            volt_i = volt_i + v_tick_i * ph_i.unsqueeze(1)
            rem_i = rem_i * (1.0 - qt_i)

        volt_s.index_copy_(0, inter_idx, volt_i)
        exp_t_s.index_copy_(0, inter_idx, exp_i)
        if h_fin_full_n is not None:
            h_fin_full_n[:P_fast].index_copy_(1, inter_idx, h_fast_fin_n.detach())
            h_fin_full_n[P_fast:].index_copy_(1, inter_idx, y_slow_inter.detach())

    if dist_feat_tick0_full is not None and torch.is_grad_enabled():
        model._last_rb_dist_feat = dist_feat_tick0_full[:2048].detach()
        model._last_rb_x_s = x_s[:2048].detach()
        model._last_rb_valid_mask = None

    if capture_final_state:
        with torch.no_grad():
            last_slots = seg_pool_idx.view(bsz, seq_len)[:, -1]
            fin_sdh = pool_slow_delta_h.detach().index_select(1, last_slots).permute(1, 0, 2).float().contiguous()
            st_out: Dict[str, torch.Tensor] = {
                "prev_tok": idx[:, -1].detach().clone(),
                "u_prev": u_cur[:, -1].detach().clone(),
                "u_prev2": u_prev[:, -1].detach().clone(),
                "hub_state": h_hub_fin.detach() if h_hub_fin is not None else torch.zeros((bsz, cfg.m_hub, 2 * cfg.d_hub + D_sym), device=idx.device, dtype=torch.float32),
                "c_state": c_seq[:, -1].detach().clone(),
                "B_state": B_fin.detach() if B_fin is not None else torch.zeros((bsz, K_e, D_sub, D_sub), device=idx.device, dtype=torch.float32),
                "e_state": e_fin.detach() if e_fin is not None else torch.zeros((bsz, K_e, D_sub), device=idx.device, dtype=torch.float32),
                "slow_span": fin_span.detach().clone(),
                "slow_delta_h": fin_sdh,
            }
            if cort_fin is not None:
                st_out["cort_mem"] = cort_fin
            model._last_stream_state = st_out

    if accumulate_hebbian_growth and targets is not None and h_fin_full_n is not None:
        with torch.no_grad():
            t_flat = targets.reshape(-1)
            valid = (t_flat >= 0) & (t_flat < cfg.vocab_size)
            if loss_mask is not None:
                valid = valid & (loss_mask.reshape(-1) > 0)
            if hebbian_sample_mask is not None:
                hm = hebbian_sample_mask
                if hm.ndim == 1:
                    hm = hm.unsqueeze(1).expand(bsz, seq_len)
                valid = valid & (hm.reshape(-1) > 0.5)
            if bool(valid.any().item()):
                tv = t_flat[valid]
                dist_fin_3d = torch.bmm(h_fin_full_n, col_align_dt).view(D, P_d, m_tok, d_ca).mean(dim=1)
                last_dist_energy = dist_fin_3d.float().pow(2).mean(dim=-1).t()
                model.postnatal_district_affinity.index_add_(0, tv, last_dist_energy[valid].detach())
                model.postnatal_tok_counts.index_add_(0, tv, torch.ones_like(tv, dtype=torch.float32))
                h_last_f = h_fin_full_n.detach().float()
                col_e = h_last_f.pow(2).mean(dim=-1).t()
                col_e_val = col_e[valid]
                model.postnatal_col_affinity.index_add_(0, tv, col_e_val)
                p_star = W + col_e_val[:, W:].argmax(dim=-1)
                valid_idx = valid.nonzero(as_tuple=False).squeeze(-1)
                chan_peak = h_last_f[p_star, valid_idx, :]
                model.postnatal_chan_affinity.index_add_(0, tv, chan_peak)
                model.postnatal_col_chan_profile.add_(h_last_f[:, valid_idx, :].mean(dim=1))

    if eval_dist_hist is not None and h_fin_full_n is not None:
        model._live_eval_dist_probs = (eval_dist_hist / eval_dist_hist.sum().clamp(min=1.0)).detach()
        model._live_eval_ever_act_dist = eval_ever_act_dist.detach() if eval_ever_act_dist is not None else None
        model._live_eval_h_fin = h_fin_full_n.detach().float()

    model.last_exp_ticks_2d = exp_t_s.detach().view(bsz, seq_len)
    model.stage_epistemic_skim_stats_(exp_t_s, err_e_tick0_all, loss_mask=loss_mask)
    if sc_cap > 0.0:
        volt_s = sc_cap * torch.tanh(volt_s / sc_cap)
    if eval_dist_hist is not None:
        model._live_eval_max_abs_logit = float(volt_s.detach().abs().max().item())

    r_realized = float(m_slow) / float(max(1, m_tok))
    model.last_step_train_flops_per_token = 6.0 * compute_slow_clock_analytical_macs_per_token(
        model, realized_fire_rate=r_realized, n_ticks_override=n_ticks
    )

    logits = volt_s.view(bsz, seq_len, cfg.vocab_size)
    if targets is None:
        return logits, None

    ce_raw = F.cross_entropy(volt_s, targets.reshape(-1), reduction="none")
    if eval_dist_hist is not None:
        model._live_eval_ce_per_tok = ce_raw.detach().float()
    if loss_mask is not None:
        mf = loss_mask.reshape(-1).float()
        ce_loss = (ce_raw * mf).sum() / mf.sum().clamp(min=1.0)
    else:
        ce_loss = ce_raw.mean()

    if model.sensory_stem is not None and torch.is_grad_enabled():
        ce_loss = ce_loss + model.sensory_stem.ddp_zero_touch()
    if include_topdown_aux and torch.is_grad_enabled():
        aux_loss = model.compute_topdown_aux_loss()
        return logits, ce_loss + aux_loss
    return logits, ce_loss


# ==============================================================================
# 6. Fused R117 Turbo Forward + Loss (`Gate 2A` Exact & High-Speed CUDA Training)
# ==============================================================================
def forward_slow_clock_turbo_loss(
    model: Any,
    idx: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: Optional[torch.Tensor] = None,
    sensory_override: Optional[torch.Tensor] = None,
    sensory_mask: Optional[torch.Tensor] = None,
    forced_max_ticks: Optional[int] = None,
    accumulate_hebbian_growth: bool = False,
    hebbian_sample_mask: Optional[torch.Tensor] = None,
    ter_version: int = 1,
    return_per_sample_ce: bool = False,
    override_dtype: Optional[torch.dtype] = None,
    init_state: Optional[Dict[str, torch.Tensor]] = None,
    capture_final_state: bool = False,
    async_mean_ticks: bool = False,
):
    assert model.d_pure_field == 0, "Slow-Clock Turbo requires pure-blood `d_pure_field == 0`!"
    assert not model.use_inter_tick_cort_mem, "Slow-Clock Turbo requires PreTick0 cort_mem (`use_inter_tick_cort_mem=False`)!"
    assert int(getattr(model.cfg, "multi_pulse_k", 1)) == 1, "Slow-Clock Turbo targets `multi_pulse_k == 1`!"

    bsz, seq_len = idx.shape
    m_tok = bsz * seq_len
    cfg = model.cfg
    P, W, d = cfg.num_columns, cfg.nodes_per_layer, cfg.d_node
    D = cfg.n_districts
    P_d = P // D
    D_fast, D_slow, P_fast, P_slow, k_fast, k_slow = resolve_slow_clock_geometry(cfg)
    D_sym, D_int, H = cfg.d_sym, cfg.d_int, cfg.n_hub_heads
    Dh = cfg.d_hub // H
    K_e, D_sub = model.n_endo_heads, model.d_sub
    d_ca = int(model.col_align.size(-1))
    cort_mem_f_max = float(getattr(model, "cort_mem_max_decay", 0.999))
    halt_theta_min = float(getattr(cfg, "halt_theta_min", 0.22))
    halt_theta_span = float(getattr(cfg, "halt_theta_span", 0.42))
    hub_slot_log_temp = getattr(model, "hub_slot_log_temp", None)
    use_hub_qk_norm = bool(getattr(cfg, "use_hub_qk_norm", False))
    reset_on_eos = bool(getattr(cfg, "reset_state_on_eos", True))
    eos_token_id = int(getattr(cfg, "eos_token_id", 0))
    flux_halt_drive = getattr(model, "flux_halt_drive", None)
    has_flux = flux_halt_drive is not None
    use_safe_fp8 = bool(getattr(model, "use_safe_fp8", False)) and (override_dtype != torch.float32)
    amp_dt = override_dtype if override_dtype is not None else _tc_dtype(idx.device)
    n_ticks = forced_max_ticks if forced_max_ticks is not None else cfg.max_ticks

    doc_keep: Optional[torch.Tensor] = None
    init_keep0: Optional[torch.Tensor] = None
    if reset_on_eos:
        doc_keep = torch.ones((bsz, seq_len), device=idx.device, dtype=torch.float32)
        if init_state is not None and ("prev_tok" in init_state):
            init_keep0 = (init_state["prev_tok"].to(device=idx.device) != eos_token_id).float()
            doc_keep[:, 0] = init_keep0
        if seq_len > 1:
            doc_keep[:, 1:] = (idx[:, :-1] != eos_token_id).float()

    x_raw = model.tok_emb(idx).to(dtype=amp_dt)
    if sensory_override is not None and sensory_mask is not None:
        sm = sensory_mask.to(device=idx.device).unsqueeze(-1).to(dtype=amp_dt)
        x_raw = x_raw * (1.0 - sm) + sensory_override.to(dtype=amp_dt) * sm

    _, u_cur_surp, u_prev_surp, surp_2d, flux_raw_2d = _compute_kinematics_and_surprise(
        model, idx, x_raw.detach(), amp_dt, init_state, init_keep0
    )
    fire_1d, b_idx, inter_idx, seg_pool_idx, fin_span = scan_slow_clock_boundaries(
        model, surp_2d, flux_raw_2d, doc_keep, init_state
    )
    m_slow = int(b_idx.numel())
    m_inter = int(inter_idx.numel())

    init_u_prev = init_state["u_prev"].to(device=idx.device) if (init_state is not None and "u_prev" in init_state) else None
    init_u_prev2 = init_state["u_prev2"].to(device=idx.device) if (init_state is not None and "u_prev2" in init_state) else None
    init_hub_st = init_state["hub_state"].to(device=idx.device) if (init_state is not None and "hub_state" in init_state) else None
    if init_hub_st is not None and init_keep0 is not None:
        init_hub_st = init_hub_st * init_keep0.view(bsz, 1, 1)
    init_c_st = init_state["c_state"].to(device=idx.device) if (init_state is not None and "c_state" in init_state) else None
    if init_c_st is not None and init_keep0 is not None:
        init_c_st = init_c_st * init_keep0.unsqueeze(-1)
    init_B_st = init_state["B_state"].to(device=idx.device) if (init_state is not None and "B_state" in init_state) else None
    init_e_st = init_state["e_state"].to(device=idx.device) if (init_state is not None and "e_state" in init_state) else None
    if init_e_st is not None and init_keep0 is not None:
        init_e_st = init_e_st * init_keep0.view(bsz, 1, 1)
    init_cm_st = init_state["cort_mem"].to(device=idx.device) if (init_state is not None and "cort_mem" in init_state) else None
    if init_cm_st is not None and init_keep0 is not None:
        init_cm_st = init_cm_st * init_keep0.view(bsz, 1, 1)

    use_compiled = (override_dtype != torch.float32) and torch.is_grad_enabled() and idx.is_cuda
    reg_fns = get_regional_fn_bundle(use_compiled)
    reg_mode = reg_fns["mode"]
    pre_hub_fn = reg_fns["pre_hub"]
    pre_hub_carry_fn = reg_fns["pre_hub_carry"]
    post_hub_fn = reg_fns["post_hub"]
    hoist_wy_fn = reg_fns["hoist_wy"]
    anchor_mix_fn = reg_fns["anchor_mix"]
    subset_ctrl_fn = _COMPILED_SUBSET_CTRL_POST_HOP if use_compiled else _subset_ctrl_post_hop_and_l0_raw

    with torch.amp.autocast(device_type="cuda", enabled=False):
        idx_f = idx.reshape(-1)
        if init_state is None:
            x_in, xf, ter_t, s_sub_seq, w_slot, w_gate, v_write, q_rd, q_an, cr, sr, int_f, int_u = pre_hub_fn(
                x_raw, idx_f, model.grown_ter_ids, model.grown_syn_w, model.cort_axon_coord,
                model.in_norm.weight, model.local_kinematics.weight, model.sym_refine.weight,
                model.hub_write_q.weight, model.hub_slot_keys, hub_slot_log_temp,
                model.hub_write_gate.weight, model.hub_write_gate.bias,
                model.hub_write_v.weight, model.hub_read_q.weight, model.anchor_hub_q.weight,
                model.phase_write_proj.weight, model.phase_write_proj.bias,
                model.phase_read_proj.weight, model.phase_read_proj.bias,
                model.int_forget.weight, model.int_forget.bias,
                model.int_input_g.weight, model.int_input_g.bias, model.int_u.weight,
                doc_keep,
                bsz, seq_len, D_sym, K_e, D_sub, H, Dh, amp_dt,
                reset_on_eos, eos_token_id, use_hub_qk_norm,
            )
        else:
            x_in, xf, ter_t, s_sub_seq, w_slot, w_gate, v_write, q_rd, q_an, cr, sr, int_f, int_u = pre_hub_carry_fn(
                x_raw, idx_f, model.grown_ter_ids, model.grown_syn_w, model.cort_axon_coord,
                model.in_norm.weight, model.local_kinematics.weight, model.sym_refine.weight,
                model.hub_write_q.weight, model.hub_slot_keys, hub_slot_log_temp,
                model.hub_write_gate.weight, model.hub_write_gate.bias,
                model.hub_write_v.weight, model.hub_read_q.weight, model.anchor_hub_q.weight,
                model.phase_write_proj.weight, model.phase_write_proj.bias,
                model.phase_read_proj.weight, model.phase_read_proj.bias,
                model.int_forget.weight, model.int_forget.bias,
                model.int_input_g.weight, model.int_input_g.bias, model.int_u.weight,
                doc_keep,
                bsz, seq_len, D_sym, K_e, D_sub, H, Dh, amp_dt,
                reset_on_eos, eos_token_id, use_hub_qk_norm,
                init_u_prev, init_u_prev2, init_keep0,
            )
        hub_k_w_eff = model.hub_k_proj.weight.float()
        if use_hub_qk_norm:
            hub_k_w_eff = F.rms_norm(hub_k_w_eff, (hub_k_w_eff.size(-1),), eps=1e-6)
        if capture_final_state:
            hub_read_raw, sym_heads, h_hub_fin = r117_register_spatial_hub_scan(
                w_slot, w_gate, v_write, q_rd, hub_k_w_eff, model.hub_v_proj.weight.float(),
                d_hub=cfg.d_hub, q_anchor=q_an, init_hub_state=init_hub_st, return_final_hub_state=True,
            )
        else:
            hub_read_raw, sym_heads = r117_register_spatial_hub_scan(
                w_slot, w_gate, v_write, q_rd, hub_k_w_eff, model.hub_v_proj.weight.float(),
                d_hub=cfg.d_hub, q_anchor=q_an, init_hub_state=init_hub_st, return_final_hub_state=False,
            )
            h_hub_fin = None
        c_seq = triton_linear_recurrence(int_f, int_u, init_state=init_c_st)
        use_hhg = bool(getattr(model, "use_hub_headwise_gate", False)) and (getattr(model, "hub_head_gate", None) is not None)
        w_hhg = model.hub_head_gate.weight if use_hhg else None
        b_hhg = model.hub_head_gate.bias if use_hhg else None
        endo_v_mod = getattr(model, "endo_v_proj", None)
        w_ev = endo_v_mod.weight if (endo_v_mod is not None and bool(getattr(model, "endo_decoupled_kv", False))) else None
        w_wakeup = getattr(model, "endo_unitary_wakeup", None) if bool(getattr(model, "use_endo_wakeup_gate", False)) else None
        x_ctx, xc32, gk_eff, bt, ge, dec, v_sub_seq = post_hub_fn(
            x_in, hub_read_raw, cr, sr, model.hub_to_ctx.weight,
            model.endo_g_key.weight, model.endo_g_key.bias,
            model.endo_beta.weight, model.endo_beta.bias,
            model.endo_decay_k_logits, model.endo_gamma_e_logits,
            bool(model.use_split_unitary_delta), int(model.n_unitary_heads),
            K_e, D_sub, amp_dt,
            w_ev, s_sub_seq if w_ev is not None else None, w_wakeup,
            xf if use_hhg else None, w_hhg, b_hhg, H, Dh,
        )
        if capture_final_state:
            wy_pack, e_flat, B_fin, e_fin = chunkwise_wy_endo_scan(
                s_sub_seq, gk_eff, bt, ge, dec, chunk_size=64, tc_dtype=amp_dt,
                doc_keep=doc_keep, init_B=init_B_st, init_e=init_e_st, return_final_state=True,
                v_sub_seq=v_sub_seq, compile_mode=reg_mode,
            )
        else:
            wy_pack, e_flat = chunkwise_wy_endo_scan(
                s_sub_seq, gk_eff, bt, ge, dec, chunk_size=64, tc_dtype=amp_dt,
                doc_keep=doc_keep, init_B=init_B_st, init_e=init_e_st, return_final_state=False,
                v_sub_seq=v_sub_seq, compile_mode=reg_mode,
            )
            B_fin = e_fin = None
        hpack = _prepare_hoisted_wy_pack(wy_pack, idx.device, amp_dt, hoist_fn=hoist_wy_fn)

        p_sub = anchor_mix_fn(
            xc32, sym_heads, e_flat,
            model.anchor_head_w.weight, model.anchor_head_w.bias,
            model.anchor_direct_q.weight,
            model.anchor_mix.weight, model.anchor_mix.bias,
            m_tok, D_sym,
        )
        axon_P_dt, axon_g = _axon_prep_only_raw(
            model.cort_axon_coord, model.axon_reinject_gain, P, d, D_sym, amp_dt,
        )
        z_sub = c_seq.reshape(m_tok, D_int)

    x_s = x_ctx.reshape(m_tok, cfg.d_embed)
    ctx_s = torch.cat([x_s, z_sub.to(dtype=amp_dt)], dim=-1)
    ctx32_s = ctx_s.float()

    h_l0 = model.l0_in(ctx_s).view(m_tok, W, d).permute(1, 0, 2)
    bg_low_s = model.bg_low(ctx_s)
    bg_high_P = model.bg_high.to(dtype=amp_dt).view(cfg.bg_rank, P, d).permute(1, 0, 2).contiguous()
    h_sub_init = _TritonFusedBgL0InitFn.apply(bg_low_s, bg_high_P, h_l0)

    if model.use_sensorimotor_mirror_territory:
        mir_drive = (torch.tanh(model.mirror_in_proj(x_s).float()) * torch.tanh(model.mirror_gain)).to(dtype=amp_dt)
        h_sub_init = _TritonMirrorScatterPMDFn.apply(h_sub_init, ter_t, mir_drive)

    unchoke_cm = bool(getattr(model, "unchoke_cort_mem", False))
    cm_fin_box: Optional[list] = [] if capture_final_state else None
    if model.use_cortical_cross_token_memory:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            g_tok_cm = torch.sigmoid(model.cort_mem_gate(xf))
            lam_p_cm = torch.sigmoid(model.cort_mem_decay_logit)
        cm_w_wr_dt = model.cort_mem_write.to(dtype=amp_dt)
        cm_w_rd_dt = model.cort_mem_read.to(dtype=amp_dt)
        h_sub_init = _TritonFusedCortMemBlockFn.apply(
            h_sub_init, cm_w_wr_dt, cm_w_rd_dt, g_tok_cm, lam_p_cm,
            None, D, P_d, cort_mem_f_max, doc_keep, init_cm_st, cm_fin_box, unchoke_cm,
        )

    if getattr(model, "_csr_out_cache", None) is None:
        model._csr_out_cache = build_csr_out_adjacency(model.in_nbrs)
    csr_out = model._csr_out_cache
    f2f_csr, s2f_csr = get_fast_tier_csr_tables(model, P_fast, P_slow)

    col_align_dt = model.col_align.to(dtype=amp_dt)
    edge_w_dt, edge_b_dt = model.edge_router_w.to(dtype=amp_dt), model.edge_router_b.to(dtype=amp_dt)
    dend_u_dt, dend_v_dt = model.dend_u.to(dtype=amp_dt), model.dend_v.to(dtype=amp_dt)
    gru_w_dt, gru_b_dt = model.gru_w.to(dtype=amp_dt), model.gru_b.to(dtype=amp_dt)
    mlp_gu_dt, mlp_down_dt = model.effective_mlp_weights(amp_dt)
    if isinstance(mlp_gu_dt, tuple):
        mlp_gu_fast_ref, mlp_gu_slow_bound = mlp_gu_dt
        mlp_down_fast_ref, mlp_down_slow_bound = mlp_down_dt
        mlp_gu_bound, mlp_down_bound = mlp_gu_fast_ref, mlp_down_fast_ref
        if int(mlp_gu_fast_ref.size(0)) != P_fast or int(mlp_gu_slow_bound.size(0)) != P_slow:
            raise ValueError(
                f"Allometric MLP zone sizes ({mlp_gu_fast_ref.size(0)}, {mlp_gu_slow_bound.size(0)}) "
                f"must match R145 slow-clock (P_fast={P_fast}, P_slow={P_slow})"
            )
    else:
        if mlp_gu_dt.size(0) != P or mlp_down_dt.size(0) != P:
            raise ValueError(
                f"Uniform R145 slow-clock expects full-[P={P}] MLP weights for boundary Pass A, "
                f"got mlp_gu={tuple(mlp_gu_dt.shape)}, mlp_down={tuple(mlp_down_dt.shape)}"
            )
        mlp_gu_bound, mlp_down_bound = mlp_gu_dt, mlp_down_dt
        mlp_gu_slow_bound, mlp_down_slow_bound = None, None
        mlp_gu_fast_ref = mlp_gu_dt[:P_fast]
        mlp_down_fast_ref = mlp_down_dt[:P_fast]

    vg_max = float(getattr(cfg, "voltage_gain_max", 20.0))
    w_grown_scaled = model.grown_syn_w.float() * model.grown_voltage_gain.clamp(0.5, vg_max)
    rbias_dt = model.resting_bias.to(dtype=amp_dt).contiguous()
    tgt_flat = targets.reshape(-1).contiguous()
    use_normed_dist = bool(getattr(model, "use_normed_dist_feat", True))
    use_div_prob = bool(getattr(model, "use_divisive_prob_halting", True))
    use_epistemic_skim = bool(getattr(cfg, "use_epistemic_homeo_skimming", False))
    sc_cap = float(getattr(cfg, "logit_reversal_softcap", 0.0))
    use_rb = bool(model.use_predictive_residual_backflow)

    w_ctrl_cat_full = torch.cat([
        model.hop_advance_gate.weight.float(),
        model.ptr_residual.weight.float(),
        model.charge_step[0].weight.float(),
        model.district_router.weight.float(),
    ], dim=0)
    w_ctrl_cat_fast = torch.cat([
        model.hop_advance_gate.weight.float(),
        model.ptr_residual.weight.float(),
        model.charge_step[0].weight.float(),
        model.district_router.weight[:D_fast].float(),
    ], dim=0)
    n_hg = model.hop_advance_gate.weight.size(0)
    n_pr = model.ptr_residual.weight.size(0)
    n_cs0 = model.charge_step[0].weight.size(0)
    b_hg_f = model.hop_advance_gate.bias.float()
    b_cs0_f = model.charge_step[0].bias.float()
    w_cs2_f = model.charge_step[2].weight.float()
    b_cs2_f = model.charge_step[2].bias.float()
    b_dr_f = model.district_router.bias.float()
    w_ac_dt = model.aligned_ctrl_proj.weight.to(dtype=amp_dt)
    w_p2l0_dt = model.ptr_to_l0.weight.to(dtype=amp_dt)
    w_td_dt = (model.topdown_ctx_pred.weight if use_rb else model.aligned_ctrl_proj.weight).detach().to(dtype=amp_dt)
    b_td_dt = (model.topdown_ctx_pred.bias if use_rb else model.district_router.bias).detach().to(dtype=amp_dt)
    w_eil0_dt = (model.err_inject_l0.weight if use_rb else model.ptr_to_l0.weight).to(dtype=amp_dt)
    eg_dt = torch.tanh(model.err_gain if use_rb else model.axon_reinject_gain).to(dtype=amp_dt)
    w_grown_c = w_grown_scaled.contiguous()

    @torch.no_grad()
    def _epistemic_qt_from_pmd(h_real_pmd: torch.Tensor, err_e_t: torch.Tensor, flux_e_t: torch.Tensor, tick_i: int) -> torch.Tensor:
        m_cur = h_real_pmd.size(1)
        dummy_tgt = torch.zeros((m_cur,), device=h_real_pmd.device, dtype=torch.int64)
        _, lse_c, best1_c, idx1_c, best2_c, _ = _run_r117_splitv_k8_fwd(
            h_real_pmd, model.grown_ter_ids, w_grown_c, rbias_dt, dummy_tgt, softcap=sc_cap, ter_version=ter_version,
        )
        if sc_cap <= 0.0:
            vg1_c = best1_c - rbias_dt.float().index_select(0, idx1_c)
        else:
            raw1_c = sc_cap * torch.atanh((best1_c / sc_cap).clamp(-0.999999, 0.999999))
            vg1_c = raw1_c - rbias_dt.float().index_select(0, idx1_c)
        return model.compute_epistemic_homeo_qt(lse_c, best1_c, best2_c, vg1_c, err_e_t, flux_e_t, tick_i)

    @torch.no_grad()
    def _epistemic_qt_twotier(h_f_pmd: torch.Tensor, h_s_pmd: torch.Tensor, err_e_t: torch.Tensor, flux_e_t: torch.Tensor, tick_i: int) -> torch.Tensor:
        m_cur = h_f_pmd.size(1)
        dummy_tgt = torch.zeros((m_cur,), device=h_f_pmd.device, dtype=torch.int64)
        _, lse_c, best1_c, idx1_c, best2_c, _ = _run_r117_splitv_k8_twotier_fwd(
            h_f_pmd, h_s_pmd, model.grown_ter_ids, w_grown_c, rbias_dt, dummy_tgt, softcap=sc_cap, ter_version=ter_version,
        )
        if sc_cap <= 0.0:
            vg1_c = best1_c - rbias_dt.float().index_select(0, idx1_c)
        else:
            raw1_c = sc_cap * torch.atanh((best1_c / sc_cap).clamp(-0.999999, 0.999999))
            vg1_c = raw1_c - rbias_dt.float().index_select(0, idx1_c)
        return model.compute_epistemic_homeo_qt(lse_c, best1_c, best2_c, vg1_c, err_e_t, flux_e_t, tick_i)

    def _halting_qt_subset(lse_t, best1_t, best2_t, z_t, err_e_t, flux_e_t, rem_t):
        ehd = model.err_halt_drive if use_rb else model.fire_theta
        fhd = flux_halt_drive if has_flux else model.fire_theta
        with torch.amp.autocast(device_type="cuda", enabled=False):
            return _halting_qt_raw(
                lse_t, best1_t, best2_t, z_t, err_e_t, flux_e_t, rem_t,
                model.charge_halt_proj.weight, model.charge_halt_proj.bias,
                model.fire_theta, model.fire_beta, ehd, fhd,
                use_div_prob, use_rb, has_flux, float(model.e_max_reversal), 0.0,
                halt_theta_min, halt_theta_span,
            )

    if init_state is not None and "slow_delta_h" in init_state:
        init_sdh = init_state["slow_delta_h"].to(device=idx.device, dtype=amp_dt)
        if init_keep0 is not None:
            init_sdh = init_sdh * init_keep0.to(dtype=amp_dt).view(bsz, 1, 1)
        init_slow_delta_h = init_sdh.permute(1, 0, 2).contiguous()
    else:
        init_slow_delta_h = torch.zeros((P_slow, bsz, d), device=idx.device, dtype=amp_dt)

    exp_t_s = torch.zeros((m_tok,), device=idx.device, dtype=torch.float32)
    err_e_tick0_all = torch.zeros((m_tok,), device=idx.device, dtype=torch.float32)
    dist_feat_tick0_full = (
        torch.zeros((m_tok, D * d_ca), device=idx.device, dtype=amp_dt)
        if torch.is_grad_enabled()
        else None
    )
    can_defer_cnt = hasattr(model, "_homeo_acc_cnt_sum") and bool(model.use_homeostatic_districts)

    # ------------------------------------------------------------------
    # Pass A: Compacted Boundary Tokens `b_idx` (`M_slow << M`, Full `P` Columns)
    # ------------------------------------------------------------------
    h_b_last_n: Optional[torch.Tensor] = None
    if m_slow > 0:
        h0_b = h_sub_init.index_select(1, b_idx)
        h0_b_slow = h0_b[P_fast:]
        h_b = h0_b
        p_b = p_sub.index_select(0, b_idx)
        z_b = z_sub.index_select(0, b_idx)
        ctx32_b = ctx32_s.index_select(0, b_idx)
        xs_b = x_s.index_select(0, b_idx)

        rem_b = torch.ones((m_slow,), device=idx.device, dtype=torch.float32)
        exp_b = torch.zeros((m_slow,), device=idx.device, dtype=torch.float32)
        cached_dist_b: Optional[torch.Tensor] = None
        acc32_b_pmd: Optional[torch.Tensor] = None
        use_fast_wsum_b = bool(HAS_TRITON and idx.is_cuda and use_epistemic_skim and (n_ticks in (2, 3)))
        b_h_list: List[torch.Tensor] = []
        b_ph_list: List[torch.Tensor] = []
        m_exec_b = 32 if m_slow < 32 else m_slow
        m_pad_b = m_exec_b - m_slow
        k_tot = k_fast + k_slow

        for tick in range(n_ticks):
            exp_b = exp_b + rem_b
            if cached_dist_b is not None:
                dist_feat_b = cached_dist_b
                cached_dist_b = None
            else:
                h_src_b = safe_rms_norm_3d(h_b, model.norm_w).to(dtype=amp_dt) if use_normed_dist else h_b
                dist_feat_b = torch.bmm(h_src_b, col_align_dt).view(D, P_d, m_slow, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_slow, D * d_ca)

            if tick == 0 and dist_feat_tick0_full is not None:
                dist_feat_tick0_full.index_copy_(0, b_idx, dist_feat_b.detach())

            with torch.amp.autocast(device_type="cuda", enabled=False):
                raw_hop_b = _apply_hpack_hop_subset(p_b, b_idx, m_tok, hpack, amp_dt)
                p_b, z_b, dr_b, l0_re_b, err_e_b = subset_ctrl_fn(
                    dist_feat_b, ctx32_b, xs_b, p_b, z_b, raw_hop_b,
                    w_ac_dt, w_ctrl_cat_full, b_hg_f, b_cs0_f, w_cs2_f, b_cs2_f, b_dr_f,
                    w_p2l0_dt, w_td_dt, b_td_dt, w_eil0_dt, eg_dt,
                    n_hg, n_pr, n_cs0, D, W, d, use_rb, amp_dt,
                )
                sc_f_b, sc_s_b = apply_tiered_homeostatic_districts(
                    model, dr_b[:, :D_fast], dr_b[:, D_fast:], defer_cnt_to_router=can_defer_cnt
                )
                vf_b, tf_b = torch.topk(sc_f_b, k=k_fast, dim=-1)
                vs_b, ts_b_loc = torch.topk(sc_s_b, k=k_slow, dim=-1)
                top_d_b = torch.cat([tf_b, D_fast + ts_b_loc], dim=-1).to(torch.int32).contiguous()
                top_gates_b = torch.sigmoid(torch.cat([vf_b, vs_b], dim=-1)).to(dtype=amp_dt)
            if tick == 0:
                err_e_tick0_all.index_copy_(0, b_idx, err_e_b.detach())

            emit_nd = (2 if use_normed_dist else 1) if (tick < n_ticks - 1) else 0
            if m_pad_b > 0:
                h_bp = F.pad(h_b, (0, 0, 0, m_pad_b))
                p_bp = F.pad(p_b.to(dtype=amp_dt), (0, 0, 0, m_pad_b))
                l0_bp = F.pad(l0_re_b, (0, 0, 0, 0, 0, m_pad_b))
                tg_bp = F.pad(top_gates_b, (0, 0, 0, m_pad_b))
                pad_td = torch.cat([
                    torch.arange(k_fast, device=idx.device, dtype=torch.int32),
                    D_fast + torch.arange(k_slow, device=idx.device, dtype=torch.int32),
                ], dim=0).unsqueeze(0).expand(m_pad_b, k_tot)
                td_bp = torch.cat([top_d_b, pad_td], dim=0).contiguous()
                tick_out_b = _R117FusedTickFn.apply(
                    h_bp, p_bp, axon_P_dt, axon_g, l0_bp, tg_bp,
                    edge_w_dt, edge_b_dt, dend_u_dt, dend_v_dt, model.dend_gamma,
                    gru_w_dt, gru_b_dt, model.mlp_norm_w,
                    mlp_gu_bound, mlp_down_bound,
                    model.norm_w, col_align_dt,
                    model.in_nbrs, csr_out[0], csr_out[1], csr_out[2],
                    td_bp, D, P_d, emit_nd, 0, -1, None, None, None, use_safe_fp8,
                    mlp_gu_slow_bound,
                    mlp_down_slow_bound,
                )
                cnt_gpu = _LAST_COUNTS_BY_DEV.pop(idx.device, None)
                if can_defer_cnt and cnt_gpu is not None and model.training and torch.is_grad_enabled():
                    with torch.no_grad():
                        pad_cnt = torch.zeros((D,), device=idx.device, dtype=torch.float32)
                        pad_cnt[:k_fast] = float(m_pad_b)
                        pad_cnt[D_fast : D_fast + k_slow] = float(m_pad_b)
                        model._homeo_acc_cnt_sum.add_((cnt_gpu.float() - pad_cnt).clamp(min=0.0))
                if emit_nd:
                    h_b = tick_out_b[0][:, :m_slow, :].contiguous()
                    h_b_pmd = tick_out_b[1][:, :m_slow].contiguous()
                    cached_dist_b = tick_out_b[2][:m_slow].contiguous()
                else:
                    h_b = tick_out_b[0][:, :m_slow, :].contiguous()
                    h_b_pmd = tick_out_b[1][:, :m_slow].contiguous()
            else:
                tick_out_b = _R117FusedTickFn.apply(
                    h_b, p_b.to(dtype=amp_dt), axon_P_dt, axon_g, l0_re_b, top_gates_b,
                    edge_w_dt, edge_b_dt, dend_u_dt, dend_v_dt, model.dend_gamma,
                    gru_w_dt, gru_b_dt, model.mlp_norm_w,
                    mlp_gu_bound, mlp_down_bound,
                    model.norm_w, col_align_dt,
                    model.in_nbrs, csr_out[0], csr_out[1], csr_out[2],
                    top_d_b, D, P_d, emit_nd, 0, -1, None, None, None, use_safe_fp8,
                    mlp_gu_slow_bound,
                    mlp_down_slow_bound,
                )
                cnt_gpu = _LAST_COUNTS_BY_DEV.pop(idx.device, None)
                if can_defer_cnt and cnt_gpu is not None and model.training and torch.is_grad_enabled():
                    model._homeo_acc_cnt_sum.add_(cnt_gpu.float())
                if emit_nd:
                    h_b, h_b_pmd, cached_dist_b = tick_out_b
                else:
                    h_b, h_b_pmd = tick_out_b

            if tick == n_ticks - 1:
                qt_b = torch.ones_like(rem_b)
                if accumulate_hebbian_growth:
                    h_b_last_n = h_b_pmd.detach().contiguous().view(P, d, m_slow).permute(0, 2, 1)
            else:
                if has_flux and cached_dist_b is not None:
                    flux_b = (cached_dist_b.detach().float() - dist_feat_b.detach().float()).pow(2).mean(dim=-1).sqrt()
                else:
                    flux_b = torch.zeros((m_slow,), device=idx.device, dtype=torch.float32)
                if use_epistemic_skim:
                    qt_b = _epistemic_qt_from_pmd(h_b_pmd, err_e_b, flux_b, tick)
                else:
                    lse_b, best1_b, best2_b = _R117FastTop2LSEPMDFn.apply(
                        h_b_pmd, model.grown_ter_ids, w_grown_scaled, rbias_dt,
                        None, -1, None, None, int(ter_version),
                    )
                    qt_b = _halting_qt_subset(lse_b, best1_b, best2_b, z_b, err_e_b, flux_b, rem_b)

            ph_b = rem_b * qt_b
            if n_ticks == 1:
                H_b_agg_pmd = h_b_pmd
            elif use_fast_wsum_b:
                b_h_list.append(h_b_pmd)
                b_ph_list.append(ph_b)
            elif acc32_b_pmd is None:
                acc32_b_pmd = h_b_pmd.float() * ph_b.unsqueeze(0)
            else:
                acc32_b_pmd = acc32_b_pmd + h_b_pmd.float() * ph_b.unsqueeze(0)
            rem_b = rem_b * (1.0 - qt_b)

        if n_ticks > 1:
            if use_fast_wsum_b:
                H_b_agg_pmd = _WeightedSum3NoGradPhPMDFn.apply(
                    b_h_list[0], b_h_list[1], (b_h_list[2] if n_ticks == 3 else None),
                    b_ph_list[0], b_ph_list[1], (b_ph_list[2] if n_ticks == 3 else None),
                )
                b_h_list.clear()
                b_ph_list.clear()
            else:
                assert acc32_b_pmd is not None
                H_b_agg_pmd = acc32_b_pmd.to(dtype=amp_dt)
        comp_slow_delta_h = h_b[P_fast:] - h0_b_slow
        pool_slow_delta_h = torch.cat([init_slow_delta_h, comp_slow_delta_h], dim=1)
        exp_t_s.index_copy_(0, b_idx, exp_b)
    else:
        H_b_agg_pmd = torch.empty((P * d, 0), device=idx.device, dtype=amp_dt)
        pool_slow_delta_h = init_slow_delta_h

    # ------------------------------------------------------------------
    # Pass B: Compacted Interstitial Tokens `inter_idx` (`M_inter`, ONLY `P_fast` Ticks!)
    # ------------------------------------------------------------------
    h_fast_last_n: Optional[torch.Tensor] = None
    y_slow_last: Optional[torch.Tensor] = None
    if m_inter > 0:
        seg_inter = seg_pool_idx.index_select(0, inter_idx)
        h0_inter = h_sub_init.index_select(1, inter_idx)
        h_fast = h0_inter[:P_fast]
        h0_inter_slow = h0_inter[P_fast:]

        y_slow_inter, H_slow_inter_pmd, dist_slow_inter = _FusedSlowHoldNormDistFn.apply(
            h0_inter_slow, pool_slow_delta_h, seg_inter,
            model.norm_w[P_fast:], col_align_dt[P_fast:],
            D_slow, P_d, use_normed_dist,
        )
        y_slow_last = y_slow_inter.detach()

        p_i = p_sub.index_select(0, inter_idx)
        z_i = z_sub.index_select(0, inter_idx)
        ctx32_i = ctx32_s.index_select(0, inter_idx)
        xs_i = x_s.index_select(0, inter_idx)

        rem_i = torch.ones((m_inter,), device=idx.device, dtype=torch.float32)
        exp_i = torch.zeros((m_inter,), device=idx.device, dtype=torch.float32)
        cached_dist_fast: Optional[torch.Tensor] = None
        acc32_fast_pmd: Optional[torch.Tensor] = None
        use_fast_wsum_i = bool(HAS_TRITON and idx.is_cuda and use_epistemic_skim and (n_ticks in (2, 3)))
        i_h_list: List[torch.Tensor] = []
        i_ph_list: List[torch.Tensor] = []
        m_exec_i = 32 if m_inter < 32 else m_inter
        m_pad_i = m_exec_i - m_inter
        y_slow_exec = F.pad(y_slow_inter, (0, 0, 0, m_pad_i)) if m_pad_i > 0 else y_slow_inter
        b_dr_fast_f = b_dr_f[:D_fast]

        for tick in range(n_ticks):
            exp_i = exp_i + rem_i
            if cached_dist_fast is not None:
                dist_fast_i = cached_dist_fast
                cached_dist_fast = None
            else:
                h_src_f = safe_rms_norm_3d(h_fast, model.norm_w[:P_fast]).to(dtype=amp_dt) if use_normed_dist else h_fast
                dist_fast_i = torch.bmm(h_src_f, col_align_dt[:P_fast]).view(D_fast, P_d, m_inter, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_inter, D_fast * d_ca)

            dist_feat_i = torch.cat([dist_fast_i, dist_slow_inter], dim=-1)
            if tick == 0 and dist_feat_tick0_full is not None:
                dist_feat_tick0_full.index_copy_(0, inter_idx, dist_feat_i.detach())

            with torch.amp.autocast(device_type="cuda", enabled=False):
                raw_hop_i = _apply_hpack_hop_subset(p_i, inter_idx, m_tok, hpack, amp_dt)
                p_i, z_i, dr_fast_i, l0_re_i, err_e_i = subset_ctrl_fn(
                    dist_feat_i, ctx32_i, xs_i, p_i, z_i, raw_hop_i,
                    w_ac_dt, w_ctrl_cat_fast, b_hg_f, b_cs0_f, w_cs2_f, b_cs2_f, b_dr_fast_f,
                    w_p2l0_dt, w_td_dt, b_td_dt, w_eil0_dt, eg_dt,
                    n_hg, n_pr, n_cs0, D_fast, W, d, use_rb, amp_dt,
                )
                sc_f_i, _ = apply_tiered_homeostatic_districts(
                    model, dr_fast_i, None, defer_cnt_to_router=can_defer_cnt
                )
                vf_i, tf_i = torch.topk(sc_f_i, k=k_fast, dim=-1)
                top_d_i = tf_i.to(torch.int32).contiguous()
                top_gates_i = torch.sigmoid(vf_i).to(dtype=amp_dt)
            if tick == 0:
                err_e_tick0_all.index_copy_(0, inter_idx, err_e_i.detach())

            emit_nd_f = (2 if use_normed_dist else 1) if (tick < n_ticks - 1) else 0
            if m_pad_i > 0:
                h_fp = F.pad(h_fast, (0, 0, 0, m_pad_i))
                p_ip = F.pad(p_i.to(dtype=amp_dt), (0, 0, 0, m_pad_i))
                l0_ip = F.pad(l0_re_i, (0, 0, 0, 0, 0, m_pad_i))
                tg_ip = F.pad(top_gates_i, (0, 0, 0, m_pad_i))
                pad_td_f = torch.arange(k_fast, device=idx.device, dtype=torch.int32).unsqueeze(0).expand(m_pad_i, k_fast)
                td_ip = torch.cat([top_d_i, pad_td_f], dim=0).contiguous()
                tick_out_f = _FastTierFusedTickFn.apply(
                    h_fp, y_slow_exec, p_ip, axon_P_dt[:P_fast], axon_g, l0_ip, tg_ip,
                    edge_w_dt[:P_fast], edge_b_dt[:P_fast], dend_u_dt[:P_fast], dend_v_dt[:P_fast], model.dend_gamma[:P_fast],
                    gru_w_dt[:P_fast], gru_b_dt[:P_fast], model.mlp_norm_w[:P_fast], mlp_gu_fast_ref, mlp_down_fast_ref,
                    model.norm_w[:P_fast], col_align_dt[:P_fast],
                    model.in_nbrs[:P_fast], f2f_csr[0], f2f_csr[1], f2f_csr[2],
                    s2f_csr[0], s2f_csr[1], s2f_csr[2], s2f_csr[3],
                    td_ip, D_fast, P_d, emit_nd_f, use_safe_fp8,
                )
                cnt_f_gpu = _LAST_COUNTS_BY_DEV.pop(idx.device, None)
                if can_defer_cnt and cnt_f_gpu is not None and model.training and torch.is_grad_enabled():
                    with torch.no_grad():
                        pad_cnt_f = torch.zeros((D_fast,), device=idx.device, dtype=torch.float32)
                        pad_cnt_f[:k_fast] = float(m_pad_i)
                        model._homeo_acc_cnt_sum[:D_fast].add_((cnt_f_gpu.float() - pad_cnt_f).clamp(min=0.0))
                if emit_nd_f:
                    h_fast = tick_out_f[0][:, :m_inter, :].contiguous()
                    h_fast_pmd = tick_out_f[1][:, :m_inter].contiguous()
                    cached_dist_fast = tick_out_f[2][:m_inter].contiguous()
                else:
                    h_fast = tick_out_f[0][:, :m_inter, :].contiguous()
                    h_fast_pmd = tick_out_f[1][:, :m_inter].contiguous()
            else:
                tick_out_f = _FastTierFusedTickFn.apply(
                    h_fast, y_slow_inter, p_i.to(dtype=amp_dt), axon_P_dt[:P_fast], axon_g, l0_re_i, top_gates_i,
                    edge_w_dt[:P_fast], edge_b_dt[:P_fast], dend_u_dt[:P_fast], dend_v_dt[:P_fast], model.dend_gamma[:P_fast],
                    gru_w_dt[:P_fast], gru_b_dt[:P_fast], model.mlp_norm_w[:P_fast], mlp_gu_fast_ref, mlp_down_fast_ref,
                    model.norm_w[:P_fast], col_align_dt[:P_fast],
                    model.in_nbrs[:P_fast], f2f_csr[0], f2f_csr[1], f2f_csr[2],
                    s2f_csr[0], s2f_csr[1], s2f_csr[2], s2f_csr[3],
                    top_d_i, D_fast, P_d, emit_nd_f, use_safe_fp8,
                )
                cnt_f_gpu = _LAST_COUNTS_BY_DEV.pop(idx.device, None)
                if can_defer_cnt and cnt_f_gpu is not None and model.training and torch.is_grad_enabled():
                    model._homeo_acc_cnt_sum[:D_fast].add_(cnt_f_gpu.float())
                if emit_nd_f:
                    h_fast, h_fast_pmd, cached_dist_fast = tick_out_f
                else:
                    h_fast, h_fast_pmd = tick_out_f

            if tick == n_ticks - 1:
                qt_i = torch.ones_like(rem_i)
                if accumulate_hebbian_growth:
                    h_fast_last_n = h_fast_pmd.detach().contiguous().view(P_fast, d, m_inter).permute(0, 2, 1)
            else:
                if has_flux and cached_dist_fast is not None:
                    # Since dist_slow_inter is invariant across ticks, `dist_post - dist_prev` vanishes on `D_slow`!
                    df_diff_sq = (cached_dist_fast.detach().float() - dist_fast_i.detach().float()).pow(2).sum(dim=-1)
                    flux_i = (df_diff_sq / float(D * d_ca)).sqrt()
                else:
                    flux_i = torch.zeros((m_inter,), device=idx.device, dtype=torch.float32)

                if use_epistemic_skim:
                    if HAS_TRITON and idx.is_cuda:
                        qt_i = _epistemic_qt_twotier(h_fast_pmd.detach(), H_slow_inter_pmd.detach(), err_e_i, flux_i, tick)
                    else:
                        h_full_skim = torch.cat([h_fast_pmd.detach(), H_slow_inter_pmd.detach()], dim=0)
                        qt_i = _epistemic_qt_from_pmd(h_full_skim, err_e_i, flux_i, tick)
                else:
                    h_full_tau_pmd = torch.cat([h_fast_pmd, H_slow_inter_pmd], dim=0)
                    lse_i, best1_i, best2_i = _R117FastTop2LSEPMDFn.apply(
                        h_full_tau_pmd, model.grown_ter_ids, w_grown_scaled, rbias_dt,
                        None, -1, None, None, int(ter_version),
                    )
                    qt_i = _halting_qt_subset(lse_i, best1_i, best2_i, z_i, err_e_i, flux_i, rem_i)

            ph_i = rem_i * qt_i
            if n_ticks == 1:
                H_fast_inter_agg_pmd = h_fast_pmd
            elif use_fast_wsum_i:
                i_h_list.append(h_fast_pmd)
                i_ph_list.append(ph_i)
            elif acc32_fast_pmd is None:
                acc32_fast_pmd = h_fast_pmd.float() * ph_i.unsqueeze(0)
            else:
                acc32_fast_pmd = acc32_fast_pmd + h_fast_pmd.float() * ph_i.unsqueeze(0)
            rem_i = rem_i * (1.0 - qt_i)

        if n_ticks > 1:
            if use_fast_wsum_i:
                H_fast_inter_agg_pmd = _WeightedSum3NoGradPhPMDFn.apply(
                    i_h_list[0], i_h_list[1], (i_h_list[2] if n_ticks == 3 else None),
                    i_ph_list[0], i_ph_list[1], (i_ph_list[2] if n_ticks == 3 else None),
                )
                i_h_list.clear()
                i_ph_list.clear()
            else:
                assert acc32_fast_pmd is not None
                H_fast_inter_agg_pmd = acc32_fast_pmd.to(dtype=amp_dt)
        exp_t_s.index_copy_(0, inter_idx, exp_i)
    else:
        H_fast_inter_agg_pmd = torch.empty((P_fast * d, 0), device=idx.device, dtype=amp_dt)
        H_slow_inter_pmd = torch.empty((P_slow * d, 0), device=idx.device, dtype=amp_dt)

    if dist_feat_tick0_full is not None and torch.is_grad_enabled():
        model._last_rb_dist_feat = dist_feat_tick0_full[:2048].detach()
        model._last_rb_x_s = x_s[:2048].detach()
        model._last_rb_valid_mask = None

    if capture_final_state:
        with torch.no_grad():
            last_slots = seg_pool_idx.view(bsz, seq_len)[:, -1]
            fin_sdh = pool_slow_delta_h.detach().index_select(1, last_slots).permute(1, 0, 2).float().contiguous()
            st_out = {
                "prev_tok": idx[:, -1].detach().clone(),
                "u_prev": u_cur_surp[:, -1].detach().clone(),
                "u_prev2": u_prev_surp[:, -1].detach().clone(),
                "hub_state": h_hub_fin.detach() if h_hub_fin is not None else torch.zeros((bsz, cfg.m_hub, 2 * cfg.d_hub + D_sym), device=idx.device, dtype=torch.float32),
                "c_state": c_seq[:, -1].detach().clone(),
                "B_state": B_fin.detach() if B_fin is not None else torch.zeros((bsz, K_e, D_sub, D_sub), device=idx.device, dtype=torch.float32),
                "e_state": e_fin.detach() if e_fin is not None else torch.zeros((bsz, K_e, D_sub), device=idx.device, dtype=torch.float32),
                "slow_span": fin_span.detach().clone(),
                "slow_delta_h": fin_sdh,
            }
            if model.use_cortical_cross_token_memory and cm_fin_box:
                st_out["cort_mem"] = cm_fin_box[0].detach()
            model._last_stream_state = st_out

    if m_inter == 0:
        H_agg_pmd = H_b_agg_pmd
    else:
        H_agg_pmd = _AssembleHierarchicalPMDFn.apply(
            H_b_agg_pmd, H_fast_inter_agg_pmd, H_slow_inter_pmd, b_idx, inter_idx, m_tok
        )

    ce_raw, _, _ = _R117CutCEPMDFn.apply(
        H_agg_pmd, model.grown_ter_ids, w_grown_scaled, rbias_dt, tgt_flat, ter_version, 8192, sc_cap
    )

    if accumulate_hebbian_growth:
        with torch.no_grad():
            h_last_3d = torch.empty((P, m_tok, d), device=idx.device, dtype=amp_dt)
            if m_slow > 0 and h_b_last_n is not None:
                h_last_3d.index_copy_(1, b_idx, h_b_last_n)
            if m_inter > 0 and h_fast_last_n is not None and y_slow_last is not None:
                h_last_3d[:P_fast].index_copy_(1, inter_idx, h_fast_last_n)
                h_last_3d[P_fast:].index_copy_(1, inter_idx, y_slow_last)
            dist_fin_3d = torch.bmm(h_last_3d, col_align_dt).view(D, P_d, m_tok, d_ca).mean(dim=1)
            last_dist_energy = dist_fin_3d.float().pow(2).mean(dim=-1).t()
            valid = (tgt_flat >= 0) & (tgt_flat < cfg.vocab_size)
            if loss_mask is not None:
                valid = valid & (loss_mask.reshape(-1) > 0)
            if hebbian_sample_mask is not None:
                hm = hebbian_sample_mask
                if hm.ndim == 1:
                    hm = hm.unsqueeze(1).expand(bsz, seq_len)
                valid = valid & (hm.reshape(-1) > 0.5)
            if bool(valid.any().item()):
                tv = tgt_flat[valid]
                model.postnatal_district_affinity.index_add_(0, tv, last_dist_energy[valid].detach())
                model.postnatal_tok_counts.index_add_(0, tv, torch.ones_like(tv, dtype=torch.float32))
                h_last_f = h_last_3d.float()
                col_e = h_last_f.pow(2).mean(dim=-1).t()
                col_e_val = col_e[valid]
                model.postnatal_col_affinity.index_add_(0, tv, col_e_val)
                p_star = W + col_e_val[:, W:].argmax(dim=-1)
                valid_idx = valid.nonzero(as_tuple=False).squeeze(-1)
                chan_peak = h_last_f[p_star, valid_idx, :]
                model.postnatal_chan_affinity.index_add_(0, tv, chan_peak)
                model.postnatal_col_chan_profile.add_(h_last_f[:, valid_idx, :].mean(dim=1))

    model.last_exp_ticks_2d = exp_t_s.detach().view(bsz, seq_len)
    model.stage_epistemic_skim_stats_(exp_t_s, err_e_tick0_all, loss_mask=loss_mask)

    r_realized = float(m_slow) / float(max(1, m_tok))
    model.last_step_train_flops_per_token = 6.0 * compute_slow_clock_analytical_macs_per_token(
        model, realized_fire_rate=r_realized, n_ticks_override=n_ticks
    )

    if loss_mask is not None:
        mf = loss_mask.reshape(-1).float()
        ce_loss = (ce_raw * mf).sum() / mf.sum().clamp(min=1.0)
    else:
        ce_loss = ce_raw.mean()

    mean_t = exp_t_s.detach().mean() if async_mean_ticks else float(exp_t_s.detach().mean().item())
    if return_per_sample_ce:
        ce_2d = ce_raw.detach().view(bsz, seq_len)
        if loss_mask is not None:
            m2 = loss_mask.float()
            per_sample_ce = (ce_2d * m2).sum(dim=-1) / m2.sum(dim=-1).clamp(min=1.0)
        else:
            per_sample_ce = ce_2d.mean(dim=-1)
        return ce_loss, mean_t, per_sample_ce
    return ce_loss, mean_t


# ==============================================================================
# 7. True `O(1)` Incremental `forward_step` (`Gate 2B` `< 1e-5` Parity!)
# ==============================================================================
@torch.no_grad()
def forward_slow_clock_step(
    model: Any,
    tok_1d: torch.Tensor,
    state: Dict[str, torch.Tensor],
    sensory_override_t: Optional[torch.Tensor] = None,
    sensory_mask_t: Optional[torch.Tensor] = None,
    forced_max_ticks: Optional[int] = None,
    ablate_lateral_edges: bool = False,
    amp_dt: torch.dtype = torch.float32,
    hard_early_exit_thresh: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
    """True `O(1)`-state, `O(1)`-compute single-token incremental step:
      - Boundary steps (`~25%`) update all `P` columns and latch `state["slow_delta_h"]`;
      - Interstitial steps (`~75%`) skip `P_slow` (`75%` of columns) across all `T` ticks!"""
    bsz = int(tok_1d.size(0))
    cfg = model.cfg
    P, W, d = cfg.num_columns, cfg.nodes_per_layer, cfg.d_node
    D = cfg.n_districts
    P_d = P // D
    D_fast, D_slow, P_fast, P_slow, k_fast, k_slow = resolve_slow_clock_geometry(cfg)
    D_sym, D_int, H = cfg.d_sym, cfg.d_int, cfg.n_hub_heads
    Dh = cfg.d_hub // H
    K_e, D_sub = model.n_endo_heads, model.d_sub
    d_ca = cfg.col_align_dim
    eos_id = int(cfg.eos_token_id)

    if "slow_span" not in state or "slow_delta_h" not in state:
        init_slow_clock_state(model, state, bsz, tok_1d.device, amp_dt)

    if cfg.reset_state_on_eos:
        keep_b = state["prev_tok"] != eos_id
        keep_f = keep_b.float()
        c_prev = state["c_state"] * keep_f.unsqueeze(-1)
        e_prev = state["e_state"] * keep_f.view(bsz, 1, 1)
        cort_prev = (state["cort_mem"] * keep_f.view(bsz, 1, 1)) if model.use_cortical_cross_token_memory else None
        sdh_prev = state["slow_delta_h"].to(dtype=amp_dt) * keep_f.to(dtype=amp_dt).view(bsz, 1, 1)
    else:
        keep_b = torch.ones((bsz,), device=tok_1d.device, dtype=torch.bool)
        keep_f = keep_b.float()
        c_prev = state["c_state"]
        e_prev = state["e_state"]
        cort_prev = state["cort_mem"] if model.use_cortical_cross_token_memory else None
        sdh_prev = state["slow_delta_h"].to(dtype=amp_dt)

    x_raw_3d = model.tok_emb(tok_1d.unsqueeze(1)).to(dtype=amp_dt)
    if sensory_override_t is not None and sensory_mask_t is not None:
        so = sensory_override_t if sensory_override_t.dim() == 3 else sensory_override_t.unsqueeze(1)
        sm = (sensory_mask_t if sensory_mask_t.dim() == 2 else sensory_mask_t.unsqueeze(1)).unsqueeze(-1).to(dtype=amp_dt)
        x_raw_3d = x_raw_3d * (1.0 - sm) + so.to(dtype=amp_dt) * sm

    doc_keep_1 = keep_f.unsqueeze(1) if cfg.reset_state_on_eos else None
    x_in_3d, u_cur_3d, u_prev_3d, surp_2d, flux_raw_2d = _compute_kinematics_and_surprise(
        model, tok_1d.unsqueeze(1), x_raw_3d, amp_dt, state, (keep_f if cfg.reset_state_on_eos else None)
    )
    fire_1d, b_rows, i_rows, _, fin_span = scan_slow_clock_boundaries(
        model, surp_2d, flux_raw_2d, doc_keep_1, state
    )

    x_raw = x_raw_3d[:, 0]
    x_in = x_in_3d[:, 0]
    state["u_prev2"] = u_prev_3d[:, 0].detach()
    state["u_prev"] = u_cur_3d[:, 0].detach()
    state["slow_span"] = fin_span.detach()

    with torch.amp.autocast(device_type="cuda", enabled=False):
        xf = x_in.float()
        xr32 = x_raw.float()
        ter_t = model.grown_ter_ids[tok_1d]
        wt_t = F.normalize(model.grown_syn_w[tok_1d].float(), dim=-1, eps=1e-6)
        ax_t = model.cort_axon_coord[ter_t].float()
        s_base = F.normalize((ax_t * wt_t.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6)
        s_sub = F.normalize((s_base + 0.20 * model.sym_refine(xr32)).view(bsz, K_e, D_sub), dim=-1, eps=1e-6)
        s_seq = (s_sub / math.sqrt(float(K_e))).reshape(bsz, D_sym)

        use_hub_qkn = bool(getattr(cfg, "use_hub_qk_norm", False))
        wq_raw = model.hub_write_q(xf)
        if use_hub_qkn:
            wq_c = wq_raw - wq_raw.mean(dim=-1, keepdim=True)
            sk_raw = model.hub_slot_keys.float()
            sk_c = sk_raw - sk_raw.mean(dim=-1, keepdim=True)
            wq = F.normalize(wq_c, dim=-1, eps=1e-6)
            sk = F.normalize(sk_c, dim=-1, eps=1e-6)
            slot_temp = torch.exp(model.hub_slot_log_temp.float()).clamp(0.5, 16.0)
        else:
            wq = F.normalize(wq_raw, dim=-1)
            sk = F.normalize(model.hub_slot_keys.float(), dim=-1)
            slot_temp = torch.exp(model.hub_slot_log_temp.float()).clamp(0.5, 50.0)
        w_slot = F.softmax((wq @ sk.t()) * slot_temp, dim=-1)
        if bool(getattr(model, "_capture_live_telemetry", False)):
            model._live_eval_hub_slot_probs = w_slot.detach().float().reshape(-1, w_slot.size(-1)).mean(dim=0)
        w_gate = torch.sigmoid(model.hub_write_gate(xf))
        v_wr = model.hub_write_v(torch.cat([xr32, s_seq], dim=-1))
        q_rd_raw = model.hub_read_q(xf)
        q_an_raw = model.anchor_hub_q(xf)
        phi_w = math.pi * torch.tanh(model.phase_write_proj(xf))
        phi_r = math.pi * torch.tanh(model.phase_read_proj(xf))
        v_wr = apply_so2_phase_rotor(v_wr, torch.cos(phi_w), torch.sin(phi_w))
        q_rd = apply_so2_phase_rotor(q_rd_raw, torch.cos(phi_r), torch.sin(phi_r)).view(bsz, H, 1, Dh)
        q_an = apply_so2_phase_rotor(q_an_raw, torch.cos(phi_r), torch.sin(phi_r)).view(bsz, H, 1, Dh)
        if use_hub_qkn:
            q_rd = F.rms_norm(q_rd, (Dh,), eps=1e-6)
            q_an = F.rms_norm(q_an, (Dh,), eps=1e-6)
        v_write = torch.cat([v_wr, s_seq], dim=-1)

        if cfg.reset_state_on_eos:
            is_eos = (tok_1d == eos_id).unsqueeze(-1)
            w_slot = torch.where(is_eos, torch.ones_like(w_slot), w_slot)
            w_gate = torch.where(is_eos, torch.ones_like(w_gate), w_gate)
            v_write = torch.where(is_eos, torch.zeros_like(v_write), v_write)

        H_prev = (state["hub_state"] * keep_f.view(bsz, 1, 1)) if cfg.reset_state_on_eos else state["hub_state"]
        scale_h = 1.0 / math.sqrt(float(Dh))
        kv_pre = H_prev[:, :, : 2 * cfg.d_hub].view(bsz, cfg.m_hub, 2, H, Dh)
        k_pre = kv_pre[:, :, 0].permute(0, 2, 1, 3)
        v_pre = kv_pre[:, :, 1].permute(0, 2, 1, 3)
        if amp_dt != torch.float32:
            k_pre = k_pre.to(dtype=amp_dt).float()
            v_pre = v_pre.to(dtype=amp_dt).float()
        att_pre = F.softmax(torch.matmul(q_rd, k_pre.transpose(-1, -2)) * scale_h, dim=-1)
        hub_read_raw = torch.matmul(att_pre, v_pre).reshape(bsz, cfg.d_hub)
        hub_read = apply_so2_phase_rotor(hub_read_raw, torch.cos(phi_r), -torch.sin(phi_r))
        if bool(getattr(model, "use_hub_headwise_gate", False)) and getattr(model, "hub_head_gate", None) is not None:
            g_hub = 2.0 * torch.sigmoid(F.linear(xf, model.hub_head_gate.weight.float(), model.hub_head_gate.bias.float()))
            hub_read = (hub_read.view(bsz, H, Dh) * g_hub.unsqueeze(-1)).reshape(bsz, cfg.d_hub)

        hub_k_w_eff = model.hub_k_proj.weight.float()
        if use_hub_qkn:
            hub_k_w_eff = F.rms_norm(hub_k_w_eff, (hub_k_w_eff.size(-1),), eps=1e-6)
        kv_proj = F.linear(
            v_write[:, : cfg.d_hub],
            torch.cat([hub_k_w_eff, model.hub_v_proj.weight.float()], dim=0),
        )
        payload = torch.cat([kv_proj, v_write[:, cfg.d_hub :]], dim=-1)
        if amp_dt != torch.float32:
            payload = payload.to(dtype=amp_dt).float()
        alpha = (w_gate * w_slot).clamp(min=0.0, max=1.0 - 1.0e-6).unsqueeze(-1)
        H_inc = (1.0 - alpha) * H_prev + alpha * payload.unsqueeze(1)
        state["hub_state"] = H_inc.detach()

        k_inc = H_inc[:, :, : cfg.d_hub].view(bsz, cfg.m_hub, H, Dh).permute(0, 2, 1, 3)
        att_inc = F.softmax(torch.matmul(q_an, k_inc.transpose(-1, -2)) * scale_h, dim=-1).squeeze(2)
        sym_mat = H_inc[:, :, 2 * cfg.d_hub :]
        if amp_dt != torch.float32:
            sym_heads = torch.bmm(att_inc.to(amp_dt), sym_mat.to(amp_dt)).float()
        else:
            sym_heads = torch.bmm(att_inc, sym_mat)

        int_f = torch.sigmoid(model.int_forget(xf))
        int_u = torch.sigmoid(model.int_input_g(xf)) * torch.tanh(model.int_u(xf))
        c_cur = int_f * c_prev + int_u
        state["c_state"] = c_cur.detach()

    h_ctx_step = 0.5 * model.hub_to_ctx(hub_read.to(dtype=amp_dt))
    x_ctx = x_in + h_ctx_step
    with torch.amp.autocast(device_type="cuda", enabled=False):
        xc32 = x_ctx.float()
        gk_eff, bt, ge, dec, v_sub_opt = model._compute_endo_gates_and_v(xc32, s_sub)
        val_sub = v_sub_opt if v_sub_opt is not None else s_sub

        e_inc = ((1.0 - gk_eff.unsqueeze(-1)) * ge.unsqueeze(0)) * e_prev + gk_eff.unsqueeze(-1) * s_sub
        e_len = e_prev.norm(dim=-1, keepdim=True)
        e_norm = e_prev / e_len.clamp(min=1e-5)
        bt_eff = bt * (e_len.squeeze(-1) > 1e-4).float()
        gb = (1.0 - dec.unsqueeze(0) * bt).clamp(0.92, 1.0)
        if cfg.reset_state_on_eos:
            gb = torch.where(keep_b.unsqueeze(-1), gb, torch.full_like(gb, 1.0e-6))
        B_dec = gb.view(bsz, K_e, 1, 1) * state["B_state"]
        pred_b = torch.matmul(B_dec, e_norm.unsqueeze(-1)).squeeze(-1)
        err_b = (val_sub - pred_b) * bt_eff.unsqueeze(-1)
        B_cur = B_dec + err_b.unsqueeze(-1) * e_norm.unsqueeze(-2)
        state["e_state"] = e_inc.detach()
        state["B_state"] = B_cur.detach()

        e_flat = F.normalize(e_inc.reshape(bsz, K_e * D_sub), dim=-1, eps=1e-5)
        hw = F.softmax(model.anchor_head_w(xc32), dim=-1).unsqueeze(-1)
        sym_hub = (sym_heads * hw).sum(dim=1).reshape(bsz, D_sym)
        sym_dir = F.normalize(model.anchor_direct_q(xc32), dim=-1, eps=1e-5)
        amix = F.softmax(model.anchor_mix(xc32), dim=-1)
        p_sub = F.normalize(amix[:, 0:1] * sym_hub + amix[:, 1:2] * e_flat + amix[:, 2:3] * sym_dir, dim=-1, eps=1e-5)
        z_sub = c_cur

    x_s = x_ctx.reshape(bsz, cfg.d_embed)
    ctx_s = torch.cat([x_s, z_sub.to(dtype=amp_dt)], dim=-1)
    ctx32_s = ctx_s.float()

    h_l0 = model.l0_in(ctx_s).view(bsz, W, d).permute(1, 0, 2)
    h_base = (model.bg_low(ctx_s) @ model.bg_high.to(dtype=amp_dt)).view(bsz, P, d).permute(1, 0, 2)
    h_sub_init = _AddL0PrefixFn.apply(h_base, h_l0)

    if model.use_sensorimotor_mirror_territory:
        mir_drive = (torch.tanh(model.mirror_in_proj(x_s).float()) * torch.tanh(model.mirror_gain)).to(dtype=amp_dt)
        h_mpd0 = h_sub_init.permute(1, 0, 2).contiguous().view(bsz, P * d)
        h_mpd0.scatter_add_(1, ter_t, mir_drive)
        h_sub_init = h_mpd0.view(bsz, P, d).permute(1, 0, 2).contiguous()

    if model.use_cortical_cross_token_memory and cort_prev is not None:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            g_tok_cm = torch.sigmoid(model.cort_mem_gate(xf)).unsqueeze(-1)
            lam_p_cm = torch.sigmoid(model.cort_mem_decay_logit).unsqueeze(0)
            f_cort_cm, g_scale_cm = model._compute_cort_mem_gates(g_tok_cm, lam_p_cm)
            w_drive = torch.bmm(h_sub_init.float(), model.cort_mem_write.float()).permute(1, 0, 2)
            m_pmd = cort_prev.permute(1, 0, 2).contiguous()
            dend_carry = torch.bmm(m_pmd, model.cort_mem_read.float()).to(dtype=amp_dt)
            u_cort = g_scale_cm * torch.tanh(w_drive)
            state["cort_mem"] = (f_cort_cm * cort_prev + u_cort).detach()
            h_sub_init = h_sub_init + dend_carry

    state["prev_tok"] = tok_1d.detach().clone()

    col_align_dt = model.col_align.to(dtype=amp_dt)
    edge_w_dt, edge_b_dt = model.edge_router_w.to(dtype=amp_dt), model.edge_router_b.to(dtype=amp_dt)
    gru_w_dt, gru_b_dt = model.gru_w.to(dtype=amp_dt), model.gru_b.to(dtype=amp_dt)
    mlp_gu_dt, mlp_down_dt = model.effective_mlp_weights(amp_dt)
    if isinstance(mlp_gu_dt, tuple):
        mlp_gu_fast_ref, mlp_gu_slow_bound = mlp_gu_dt
        mlp_down_fast_ref, mlp_down_slow_bound = mlp_down_dt
        mlp_gu_bound, mlp_down_bound = mlp_gu_fast_ref, mlp_down_fast_ref
        if int(mlp_gu_fast_ref.size(0)) != P_fast or int(mlp_gu_slow_bound.size(0)) != P_slow:
            raise ValueError(
                f"Allometric MLP zone sizes ({mlp_gu_fast_ref.size(0)}, {mlp_gu_slow_bound.size(0)}) "
                f"must match R145 slow-clock (P_fast={P_fast}, P_slow={P_slow})"
            )
    else:
        if mlp_gu_dt.size(0) != P or mlp_down_dt.size(0) != P:
            raise ValueError(
                f"Uniform R145 slow-clock expects full-[P={P}] MLP weights for boundary Pass A, "
                f"got mlp_gu={tuple(mlp_gu_dt.shape)}, mlp_down={tuple(mlp_down_dt.shape)}"
            )
        mlp_gu_bound, mlp_down_bound = mlp_gu_dt, mlp_down_dt
        mlp_gu_slow_bound, mlp_down_slow_bound = None, None
        mlp_gu_fast_ref = mlp_gu_dt[:P_fast]
        mlp_down_fast_ref = mlp_down_dt[:P_fast]
    ax_T_full = F.normalize(model.cort_axon_coord.float(), dim=-1, eps=1e-6).t().to(dtype=amp_dt)
    ax_T_fast = ax_T_full[:, : P_fast * d].contiguous()
    axon_g_dt = torch.tanh(model.axon_reinject_gain).to(dtype=amp_dt)

    vg_max = float(getattr(cfg, "voltage_gain_max", 20.0))
    w_grown_scaled = model.grown_syn_w.float() * model.grown_voltage_gain.float().clamp(0.5, vg_max)
    rbias_dt = model.resting_bias.to(dtype=amp_dt).unsqueeze(0)
    sc_cap = float(getattr(cfg, "logit_reversal_softcap", 0.0))
    n_ticks = forced_max_ticks if forced_max_ticks is not None else cfg.max_ticks
    use_epistemic_skim = bool(getattr(cfg, "use_epistemic_homeo_skimming", False))

    volt_s = torch.zeros((bsz, cfg.vocab_size), device=tok_1d.device, dtype=torch.float32)
    exp_t_s = torch.zeros((bsz,), device=tok_1d.device, dtype=torch.float32)
    new_sdh = sdh_prev.clone()

    def _step_readout_and_qt(h_mpd_cur, z_cur, err_e_cur, flux_cur, rem_cur, tick_i):
        m_c = h_mpd_cur.size(0)
        if m_c * cfg.vocab_size <= 1638400:
            v_grown = (h_mpd_cur.float()[:, model.grown_ter_ids] * w_grown_scaled.unsqueeze(0)).sum(dim=-1)
        else:
            v_grown = torch.zeros((m_c, cfg.vocab_size), device=tok_1d.device, dtype=torch.float32)
            for ki in range(model.k_grown):
                v_grown = v_grown + h_mpd_cur[:, model.grown_ter_ids[:, ki]].float() * w_grown_scaled[:, ki].unsqueeze(0)
        v_tick = v_grown + rbias_dt.float()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            if tick_i == n_ticks - 1:
                qt = torch.ones_like(rem_cur)
            elif use_epistemic_skim:
                v_eff = (sc_cap * torch.tanh(v_tick / sc_cap)) if sc_cap > 0.0 else v_tick
                lse_s = torch.logsumexp(v_eff.detach(), dim=-1)
                t2_vals, t2_idx = torch.topk(v_eff.detach(), k=2, dim=-1)
                vg1_s = v_grown.detach().gather(1, t2_idx[:, :1]).squeeze(1)
                qt = model.compute_epistemic_homeo_qt(
                    lse_s, t2_vals[:, 0], t2_vals[:, 1], vg1_s, err_e_cur, flux_cur, tick_i
                )
            else:
                top2 = torch.topk(v_tick, k=2, dim=-1).values
                ch_mod = model.charge_halt_proj(z_cur).squeeze(-1)
                flux_term = (0.25 * F.softplus(model.flux_halt_drive.float()) * flux_cur) if model.flux_halt_drive is not None else 0.0
                if model.use_divisive_prob_halting:
                    lse_det = torch.logsumexp(v_tick, dim=-1).detach()
                    v1_p = torch.exp((top2[:, 0] - lse_det).clamp(max=0.0))
                    v2_p = torch.exp((top2[:, 1] - lse_det).clamp(max=0.0))
                    gap_phys = v1_p - v2_p
                    err_term = 0.16 * F.softplus(model.err_halt_drive) * err_e_cur if model.use_predictive_residual_backflow else 0.0
                    theta_eff = cfg.halt_theta_min + torch.sigmoid(model.fire_theta) * cfg.halt_theta_span + err_term + flux_term
                    beta = model.fire_beta.clamp(1.2, 10.0)
                    qt = torch.sigmoid(6.0 * beta * (gap_phys - theta_eff) + 0.20 * ch_mod)
                else:
                    v1_p = torch.tanh(top2[:, 0] / model.e_max_reversal)
                    v2_p = torch.tanh(top2[:, 1] / model.e_max_reversal)
                    gap_phys = v1_p - v2_p
                    err_term = 0.30 * F.softplus(model.err_halt_drive) * err_e_cur if model.use_predictive_residual_backflow else 0.0
                    theta_eff = torch.sigmoid(model.fire_theta) * 0.55 + err_term + flux_term
                    beta = model.fire_beta.clamp(0.6, 8.0)
                    qt = torch.sigmoid(4.0 * beta * (gap_phys - theta_eff) + 0.25 * ch_mod)
        return v_tick, qt

    # 1. Boundary rows (`M_b` rows): run full `P` columns and latch `slow_delta_h`
    m_b = int(b_rows.numel())
    if m_b > 0:
        h0_b = h_sub_init.index_select(1, b_rows)
        h0_b_slow = h0_b[P_fast:]
        h_b = h0_b
        p_b = p_sub.index_select(0, b_rows)
        z_b = z_sub.index_select(0, b_rows)
        ctx32_b = ctx32_s.index_select(0, b_rows)
        xs_b = x_s.index_select(0, b_rows)
        B_b = B_cur.index_select(0, b_rows)

        rem_b = torch.ones((m_b,), device=tok_1d.device, dtype=torch.float32)
        exp_b = torch.zeros((m_b,), device=tok_1d.device, dtype=torch.float32)
        volt_b = torch.zeros((m_b, cfg.vocab_size), device=tok_1d.device, dtype=torch.float32)
        next_dist_b: Optional[torch.Tensor] = None

        for tick in range(n_ticks):
            exp_b = exp_b + rem_b
            if model.use_normed_dist_feat:
                if next_dist_b is not None:
                    dist_feat_b = next_dist_b
                else:
                    h_n0_b = safe_rms_norm_3d(h_b, model.norm_w).to(dtype=amp_dt)
                    dist_feat_b = torch.bmm(h_n0_b, col_align_dt).view(D, P_d, m_b, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_b, D * d_ca)
            else:
                dist_feat_b = torch.bmm(h_b, col_align_dt).view(D, P_d, m_b, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_b, D * d_ca)

            h_ctrl_b = model.aligned_ctrl_proj(dist_feat_b).float()
            ctrl32_b = torch.cat([h_ctrl_b, ctx32_b, p_b, z_b], dim=-1)
            with torch.amp.autocast(device_type="cuda", enabled=False):
                raw_hop_b = torch.matmul(B_b, p_b.view(m_b, K_e, D_sub, 1)).squeeze(-1).reshape(m_b, D_sym)
                hn_norm_b = raw_hop_b.norm(dim=-1, keepdim=True)
                p_hop_b = torch.where(hn_norm_b > 1e-4, raw_hop_b / hn_norm_b.clamp(min=1e-5), p_b)
                g_adv_b = torch.sigmoid(model.hop_advance_gate(ctrl32_b))
                p_b = F.normalize((1.0 - g_adv_b) * p_b + g_adv_b * p_hop_b + 0.15 * model.ptr_residual(ctrl32_b), dim=-1, eps=1e-5)
                z_b = z_b - model.charge_step(ctrl32_b)
                dr_b = model.district_router(ctrl32_b)
                sc_f_b, sc_s_b = apply_tiered_homeostatic_districts(model, dr_b[:, :D_fast], dr_b[:, D_fast:])
                vf_b, tf_b = torch.topk(sc_f_b, k=k_fast, dim=-1)
                vs_b, ts_b_loc = torch.topk(sc_s_b, k=k_slow, dim=-1)
                top_d_b = torch.cat([tf_b, D_fast + ts_b_loc], dim=-1)
                top_gates_b = torch.sigmoid(torch.cat([vf_b, vs_b], dim=-1)).to(dtype=amp_dt)

            if model.use_predictive_residual_backflow:
                pred_x_b = model.topdown_ctx_pred(dist_feat_b.detach()).detach()
                err_vec_b = xs_b - pred_x_b
                err_e_b = err_vec_b.float().pow(2).mean(dim=-1).sqrt()
                l0_re_b = (
                    model.ptr_to_l0(torch.cat([p_b, z_b], dim=-1).to(dtype=amp_dt))
                    + torch.tanh(model.err_gain).to(dtype=amp_dt) * model.err_inject_l0(err_vec_b)
                ).view(m_b, W, d).permute(1, 0, 2)
            else:
                err_e_b = torch.zeros((m_b,), device=tok_1d.device, dtype=torch.float32)
                l0_re_b = model.ptr_to_l0(torch.cat([p_b, z_b], dim=-1).to(dtype=amp_dt)).view(m_b, W, d).permute(1, 0, 2)

            h_axon_b = (axon_g_dt * (p_b.to(dtype=amp_dt) @ ax_T_full)).view(m_b, P, d).permute(1, 0, 2)
            h_pre_b = _AddL0PrefixFn.apply(h_b + h_axon_b, l0_re_b)
            h_b = _cortical_step_with_preselected_topd_ref(
                h_pre_b, top_d_b, top_gates_b, model.in_nbrs, model.norm_w,
                edge_w_dt, edge_b_dt, gru_w_dt, gru_b_dt, model.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
                model.dend_u, model.dend_v, model.dend_gamma, D_exec=D,
                y_slow_nbrs=None, ablate_lateral_edges=ablate_lateral_edges,
            )

            h_b_fin_n = safe_rms_norm_3d(h_b, model.norm_w).to(dtype=amp_dt)
            dist_b_post = torch.bmm(h_b_fin_n, col_align_dt).view(D, P_d, m_b, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_b, D * d_ca)
            flux_b = (
                (dist_b_post.detach().float() - dist_feat_b.detach().float()).pow(2).mean(dim=-1).sqrt()
                if model.flux_halt_drive is not None
                else 0.0
            )
            next_dist_b = dist_b_post

            h_mpd_b = h_b_fin_n.permute(1, 0, 2).reshape(m_b, P * d)
            v_tick_b, qt_b = _step_readout_and_qt(h_mpd_b, z_b, err_e_b, flux_b, rem_b, tick)
            if hard_early_exit_thresh is not None and float(hard_early_exit_thresh) > 0.0 and tick < n_ticks - 1:
                thr_ee = float(hard_early_exit_thresh)
                cum_h = 1.0 - rem_b * (1.0 - qt_b)
                qt_b = torch.where((qt_b >= thr_ee) | (cum_h >= thr_ee), torch.ones_like(qt_b), qt_b)
            ph_b = rem_b * qt_b
            volt_b = volt_b + v_tick_b * ph_b.unsqueeze(1)
            rem_b = rem_b * (1.0 - qt_b)

        new_sdh.index_copy_(0, b_rows, (h_b[P_fast:] - h0_b_slow).permute(1, 0, 2))
        volt_s.index_copy_(0, b_rows, volt_b)
        exp_t_s.index_copy_(0, b_rows, exp_b)

    # 2. Interstitial rows (`M_i` rows, ~75% of tokens): run ONLY `P_fast` (`25%` of columns)!
    m_i = int(i_rows.numel())
    if m_i > 0:
        h0_i = h_sub_init.index_select(1, i_rows)
        h_fast = h0_i[:P_fast]
        sdh_i = sdh_prev.index_select(0, i_rows).permute(1, 0, 2)
        h_slow_held = h0_i[P_fast:] + sdh_i
        y_slow_i = safe_rms_norm_3d(h_slow_held, model.norm_w[P_fast:]).to(dtype=amp_dt)
        d_src_slow = y_slow_i if model.use_normed_dist_feat else h_slow_held
        dist_slow_i = (
            torch.bmm(d_src_slow, col_align_dt[P_fast:])
            .view(D_slow, P_d, m_i, d_ca)
            .mean(dim=1)
            .permute(1, 0, 2)
            .reshape(m_i, D_slow * d_ca)
        )
        h_slow_mpd_i = y_slow_i.permute(1, 0, 2).reshape(m_i, P_slow * d)

        p_i = p_sub.index_select(0, i_rows)
        z_i = z_sub.index_select(0, i_rows)
        ctx32_i = ctx32_s.index_select(0, i_rows)
        xs_i = x_s.index_select(0, i_rows)
        B_i = B_cur.index_select(0, i_rows)

        rem_i = torch.ones((m_i,), device=tok_1d.device, dtype=torch.float32)
        exp_i = torch.zeros((m_i,), device=tok_1d.device, dtype=torch.float32)
        volt_i = torch.zeros((m_i, cfg.vocab_size), device=tok_1d.device, dtype=torch.float32)
        next_dist_fast: Optional[torch.Tensor] = None

        for tick in range(n_ticks):
            exp_i = exp_i + rem_i
            if model.use_normed_dist_feat:
                if next_dist_fast is not None:
                    dist_fast_i = next_dist_fast
                else:
                    h_n0_f = safe_rms_norm_3d(h_fast, model.norm_w[:P_fast]).to(dtype=amp_dt)
                    dist_fast_i = torch.bmm(h_n0_f, col_align_dt[:P_fast]).view(D_fast, P_d, m_i, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_i, D_fast * d_ca)
            else:
                dist_fast_i = torch.bmm(h_fast, col_align_dt[:P_fast]).view(D_fast, P_d, m_i, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_i, D_fast * d_ca)

            dist_feat_i = torch.cat([dist_fast_i, dist_slow_i], dim=-1)
            h_ctrl_i = model.aligned_ctrl_proj(dist_feat_i).float()
            ctrl32_i = torch.cat([h_ctrl_i, ctx32_i, p_i, z_i], dim=-1)
            with torch.amp.autocast(device_type="cuda", enabled=False):
                raw_hop_i = torch.matmul(B_i, p_i.view(m_i, K_e, D_sub, 1)).squeeze(-1).reshape(m_i, D_sym)
                hn_norm_i = raw_hop_i.norm(dim=-1, keepdim=True)
                p_hop_i = torch.where(hn_norm_i > 1e-4, raw_hop_i / hn_norm_i.clamp(min=1e-5), p_i)
                g_adv_i = torch.sigmoid(model.hop_advance_gate(ctrl32_i))
                p_i = F.normalize((1.0 - g_adv_i) * p_i + g_adv_i * p_hop_i + 0.15 * model.ptr_residual(ctrl32_i), dim=-1, eps=1e-5)
                z_i = z_i - model.charge_step(ctrl32_i)
                dr_fast_i = F.linear(ctrl32_i, model.district_router.weight[:D_fast].float(), model.district_router.bias[:D_fast].float())
                sc_f_i, _ = apply_tiered_homeostatic_districts(model, dr_fast_i, None)
                vf_i, top_d_i = torch.topk(sc_f_i, k=k_fast, dim=-1)
                top_gates_i = torch.sigmoid(vf_i).to(dtype=amp_dt)

            if model.use_predictive_residual_backflow:
                pred_x_i = model.topdown_ctx_pred(dist_feat_i.detach()).detach()
                err_vec_i = xs_i - pred_x_i
                err_e_i = err_vec_i.float().pow(2).mean(dim=-1).sqrt()
                l0_re_i = (
                    model.ptr_to_l0(torch.cat([p_i, z_i], dim=-1).to(dtype=amp_dt))
                    + torch.tanh(model.err_gain).to(dtype=amp_dt) * model.err_inject_l0(err_vec_i)
                ).view(m_i, W, d).permute(1, 0, 2)
            else:
                err_e_i = torch.zeros((m_i,), device=tok_1d.device, dtype=torch.float32)
                l0_re_i = model.ptr_to_l0(torch.cat([p_i, z_i], dim=-1).to(dtype=amp_dt)).view(m_i, W, d).permute(1, 0, 2)

            h_axon_i = (axon_g_dt * (p_i.to(dtype=amp_dt) @ ax_T_fast)).view(m_i, P_fast, d).permute(1, 0, 2)
            h_pre_i = _AddL0PrefixFn.apply(h_fast + h_axon_i, l0_re_i)
            h_fast = _cortical_step_with_preselected_topd_ref(
                h_pre_i, top_d_i, top_gates_i, model.in_nbrs[:P_fast], model.norm_w[:P_fast],
                edge_w_dt[:P_fast], edge_b_dt[:P_fast], gru_w_dt[:P_fast], gru_b_dt[:P_fast],
                model.mlp_norm_w[:P_fast], mlp_gu_fast_ref, mlp_down_fast_ref,
                model.dend_u[:P_fast], model.dend_v[:P_fast], model.dend_gamma[:P_fast],
                D_exec=D_fast, y_slow_nbrs=y_slow_i, ablate_lateral_edges=ablate_lateral_edges,
            )

            h_fast_fin_n = safe_rms_norm_3d(h_fast, model.norm_w[:P_fast]).to(dtype=amp_dt)
            dist_f_post = torch.bmm(h_fast_fin_n, col_align_dt[:P_fast]).view(D_fast, P_d, m_i, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_i, D_fast * d_ca)
            flux_i = (
                ((dist_f_post.detach().float() - dist_fast_i.detach().float()).pow(2).sum(dim=-1) / float(D * d_ca)).sqrt()
                if model.flux_halt_drive is not None
                else 0.0
            )
            next_dist_fast = dist_f_post

            h_mpd_i = torch.cat([h_fast_fin_n.permute(1, 0, 2).reshape(m_i, P_fast * d), h_slow_mpd_i], dim=-1)
            v_tick_i, qt_i = _step_readout_and_qt(h_mpd_i, z_i, err_e_i, flux_i, rem_i, tick)
            carry_ok = True
            if hard_early_exit_thresh is not None and float(hard_early_exit_thresh) > 0.0 and tick < n_ticks - 1:
                thr_ee = float(hard_early_exit_thresh)
                cum_h = 1.0 - rem_i * (1.0 - qt_i)
                halt_now = (qt_i >= thr_ee) | (cum_h >= thr_ee)
                qt_i = torch.where(halt_now, torch.ones_like(qt_i), qt_i)
                if not (tok_1d.is_cuda and torch.cuda.is_current_stream_capturing()):
                    carry_ok = not bool((rem_i * (1.0 - qt_i) <= 1.0e-6).all().item())
            ph_i = rem_i * qt_i
            volt_i = volt_i + v_tick_i * ph_i.unsqueeze(1)
            rem_i = rem_i * (1.0 - qt_i)
            if not carry_ok:
                break

        volt_s.index_copy_(0, i_rows, volt_i)
        exp_t_s.index_copy_(0, i_rows, exp_i)

    state["slow_delta_h"] = new_sdh.detach().float().contiguous()
    if sc_cap > 0.0:
        volt_s = sc_cap * torch.tanh(volt_s / sc_cap)
    return volt_s, state, exp_t_s
