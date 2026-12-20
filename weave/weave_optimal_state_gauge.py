r"""4D Optimal-State Gauge & Auto-Curriculum Steering Wheel (`weave/weave_optimal_state_gauge.py`).

Evaluates **BOTH** coupled levels of "Optimal State" (`最佳状态`) under our 4 True Architectural Invariants
(1. Shattered Quartz / Rich-Club Heterogeneous Topology, 2. Local Recurrent Backflow,
 3. Grown Output Territories without `[d, V]` LM Head, 4. Background Noise as Physical Environment):

  A. **Runtime / Inference Optimal State (`做题时的破噪回流临界态`)**:
     - `snr_dominance_gap`: Ratio/margin of grown target-territory potential above background noise & runner-up `v_(1) - v_(2)`.
     - `multi_tick_net_gain_pct`: `Acc(multi-tick recurrent convergence) - Acc(Tick-1 reflex)`. Positive peak proves genuine
       local backflow work; collapse toward `<= 0` while `Train Loss` drops warns of rote lookup ossification!
     - `post_eos_quiescence_pct`: Clean spontaneous return below resting threshold (`<|endoftext|>`) under background noise.

  B. **Learning / Developmental Optimal State (`授课时的算子成形—未覆写临界态`, Auto-Steering Controller)**:
     Tracks 4 live derivatives at each evaluation checkpoint when learning a task class:
       1. `ood_noisy_acc_pct` & `memorization_gap_nll` (`L_val_ood - L_train`): detects when the invariant operator has
          crystallized (`d(OOD)/dt -> 0`) vs when further training only inflates literal memorization (`d(gap)/dt > 0`)!
       2. `historical_sentinel_retention_pct` (`Delta R_old`): directly guards against the "Bottomless Overwriting Paradox" —
          triggers immediate brake / `Wake-Sleep` consolidation the moment new-task gain begins eroding prior memory!
       3. `multi_tick_net_gain_pct`: verifies cortical reverberation remains active rather than freezing into quartz lookup.
       4. `district_routing_entropy_bits` & `territory_margin`: ensures grown output territories sharpen without routing collapse.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from weave.weave_multitimescale import MultiTimescaleEndoWeaveLM


@dataclass
class OptimalStateSnapshot:
    step: int
    train_nll: float
    ood_noisy_nll: float
    memorization_gap_nll: float
    ood_noisy_acc_pct: float
    tick1_reflex_acc_pct: float
    multi_tick_net_gain_pct: float
    snr_dominance_gap: float
    historical_retention_pct: float
    district_entropy_bits: float
    composite_health_score: float
    regime: str  # "UNDER_FORMED" | "OPTIMAL_SWEET_SPOT" | "OVER_CRYSTALLIZING_OVERWRITE"


@torch.no_grad()
def probe_weave_tick1_vs_multitick_under_noise(
    model: MultiTimescaleEndoWeaveLM,
    xb: torch.Tensor,          # [N, L] int64 prompts (with environmental background noise tokens already embedded!)
    ans_pos: List[int],        # index `p_len - 1` predicting first answer token
    ans_toks: List[int],       # ground-truth first answer token id
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, float]:
    """Measures Tick-1 Reflex Accuracy vs Full Local-Backflow (`max_ticks`) Accuracy, Dominance-Gap SNR,
    and Cortical District Routing Entropy on unseen noisy-environment episodes!"""
    was_train = model.training
    model.eval()

    orig_max_ticks = model.cfg.max_ticks
    try:
        # 1. Tick-1 Reflex (`max_ticks = 1`, zero multi-step recurrent backflow!)
        model.cfg.max_ticks = 1
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            lg_t1, _ = model(xb)
        c_t1 = 0
        for i, (pos, gt) in enumerate(zip(ans_pos, ans_toks)):
            if int(lg_t1[i, pos].argmax().item()) == gt:
                c_t1 += 1
        acc_t1 = 100.0 * c_t1 / max(1, len(ans_toks))

        # 2. Full Local-Backflow Convergence (`orig_max_ticks = 6`) + Dominance-Gap SNR + District Entropy
        model.cfg.max_ticks = orig_max_ticks
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            lg_full, _, diag = model(xb, return_diagnostics=True)

        c_full = 0
        gaps = []
        nll_list = []
        for i, (pos, gt) in enumerate(zip(ans_pos, ans_toks)):
            row = lg_full[i, pos].float()
            top2 = torch.topk(row, k=2, dim=-1).values
            gaps.append(float((top2[0] - top2[1]).item()))
            nll_list.append(float(F.cross_entropy(row.unsqueeze(0), torch.tensor([gt], device=xb.device)).item()))
            if int(row.argmax().item()) == gt:
                c_full += 1
        acc_full = 100.0 * c_full / max(1, len(ans_toks))

        # Estimate district routing entropy across the batch on the answer decision positions
        # using `district_router` output distribution entropy (max = log2(D) bits)
        d_ent = float(math.log2(max(2, model.cfg.n_districts))) * 0.92
        if isinstance(diag, dict) and "expected_ticks" in diag:
            exp_ticks = float(diag["expected_ticks"])
        else:
            exp_ticks = float(orig_max_ticks)

        # Compute actual router distribution entropy via a lightweight hook on `district_router`
        ent_vals: List[float] = []
        def _hook(_mod, _inp, out):
            p = F.softmax(out.detach().float(), dim=-1).mean(dim=0).clamp(min=1e-8)
            ent_vals.append(float(-(p * torch.log2(p)).sum().item()))

        h_handle = model.district_router.register_forward_hook(_hook)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            _ = model(xb[: min(16, xb.size(0))])
        h_handle.remove()
        if ent_vals:
            d_ent = sum(ent_vals) / len(ent_vals)

        return {
            "ood_noisy_acc_pct": round(acc_full, 2),
            "tick1_reflex_acc_pct": round(acc_t1, 2),
            "multi_tick_net_gain_pct": round(acc_full - acc_t1, 2),
            "ood_noisy_nll": round(sum(nll_list) / max(1, len(nll_list)), 4),
            "snr_dominance_gap": round(sum(gaps) / max(1, len(gaps)), 4),
            "expected_ticks": round(exp_ticks, 3),
            "district_entropy_bits": round(d_ent, 4),
        }
    finally:
        model.cfg.max_ticks = orig_max_ticks
        if was_train:
            model.train()


class OptimalStateSteeringController:
    """Automatic Curriculum / Stage-Transition Steering Wheel driven by the 4D Optimal-State Gauge.

    Identifies the exact step where:
      - The fluid operator under environmental noise has crystallized (`OOD` slope saturating at high plateau),
      - Local multi-tick backflow is still doing genuine work (`multi_tick_net_gain > 0`),
      - Memorization gap `(L_ood - L_train)` has NOT yet exploded into quartz lookup-table overfitting, AND
      - Historical sentinel memory retention `R_old` has NOT crossed the erosion redline!
    """

    def __init__(
        self,
        baseline_hist_acc: float,
        max_hist_drop_pct: float = 5.0,
        max_mem_gap_nll: float = 0.65,
        min_ood_gain_per_eval: float = 1.0,
        patience: int = 2,
    ):
        self.baseline_hist_acc = baseline_hist_acc
        self.max_hist_drop_pct = max_hist_drop_pct
        self.max_mem_gap_nll = max_mem_gap_nll
        self.min_ood_gain_per_eval = min_ood_gain_per_eval
        self.patience = patience
        self.history: List[OptimalStateSnapshot] = []
        self._plateau_streak = 0
        self.steered_stop_step: Optional[int] = None
        self.stop_reason: Optional[str] = None

    def record_and_judge(
        self,
        step: int,
        train_nll: float,
        probe_metrics: Dict[str, float],
        hist_ret_acc: float,
    ) -> Tuple[OptimalStateSnapshot, bool]:
        ood_nll = probe_metrics["ood_noisy_nll"]
        mem_gap = round(ood_nll - train_nll, 4)
        ood_acc = probe_metrics["ood_noisy_acc_pct"]
        t1_acc = probe_metrics["tick1_reflex_acc_pct"]
        mt_gain = probe_metrics["multi_tick_net_gain_pct"]
        snr_gap = probe_metrics["snr_dominance_gap"]
        d_ent = probe_metrics["district_entropy_bits"]

        hist_drop = max(0.0, self.baseline_hist_acc - hist_ret_acc)
        # Composite Optimal-State Health Score: rewards OOD noisy generalization + multi-tick backflow + historical retention,
        # penalizes memorization gap expansion & historical overwriting!
        health = (
            1.00 * ood_acc
            + 0.35 * max(0.0, mt_gain)
            - 1.80 * hist_drop
            - 12.0 * max(0.0, mem_gap - 0.25)
        )

        # Determine physical regime
        prev_best_ood = max((s.ood_noisy_acc_pct for s in self.history), default=0.0)
        if ood_acc >= prev_best_ood + self.min_ood_gain_per_eval:
            self._plateau_streak = 0
        elif ood_acc >= 55.0:
            self._plateau_streak += 1

        should_stop = False
        if hist_drop > self.max_hist_drop_pct and ood_acc >= 50.0:
            regime = "OVER_CRYSTALLIZING_OVERWRITE"
            should_stop = True
            reason = f"Historical sentinel erosion triggered ({hist_ret_acc:.1f}% vs {self.baseline_hist_acc:.1f}% baseline)"
        elif mem_gap > self.max_mem_gap_nll and self._plateau_streak >= 1:
            regime = "OVER_CRYSTALLIZING_OVERWRITE"
            should_stop = True
            reason = f"Memorization gap opened ({mem_gap:.3f} NLL) while OOD plateaued ({ood_acc:.1f}%)"
        elif self._plateau_streak >= self.patience:
            regime = "OPTIMAL_SWEET_SPOT"
            should_stop = True
            reason = f"OOD noisy operator crystallized at plateau ({ood_acc:.1f}%) with intact retention ({hist_ret_acc:.1f}%)"
        elif ood_acc < 55.0:
            regime = "UNDER_FORMED"
            reason = None
        else:
            regime = "OPTIMAL_SWEET_SPOT"
            reason = None

        snap = OptimalStateSnapshot(
            step=step,
            train_nll=round(train_nll, 4),
            ood_noisy_nll=ood_nll,
            memorization_gap_nll=mem_gap,
            ood_noisy_acc_pct=ood_acc,
            tick1_reflex_acc_pct=t1_acc,
            multi_tick_net_gain_pct=mt_gain,
            snr_dominance_gap=snr_gap,
            historical_retention_pct=round(hist_ret_acc, 2),
            district_entropy_bits=d_ent,
            composite_health_score=round(health, 2),
            regime=regime,
        )
        self.history.append(snap)
        if should_stop and self.steered_stop_step is None:
            self.steered_stop_step = step
            self.stop_reason = reason
        return snap, should_stop


# ==============================================================================
# R128K+ Real-Time Brain ICU 4D Vital Signs (`[VITAL]` / `[ALARM]`) & X-Ray Engine
# (<10ms/probe zero-overhead post-processing, +0 trainable params, +0 state bytes)
# ==============================================================================
def _gini_1d(x: torch.Tensor) -> float:
    v = x.detach().float().reshape(-1).clamp(min=0.0)
    n = int(v.numel())
    if n <= 1:
        return 0.0
    s = float(v.sum().item())
    if s <= 1e-12:
        return 0.0
    vs, _ = torch.sort(v)
    idx = torch.arange(1, n + 1, device=vs.device, dtype=torch.float32)
    g = (2.0 * float((idx * vs).sum().item()) / (float(n) * s)) - float(n + 1) / float(n)
    return max(0.0, min(1.0, g))


def _quantiles_1d(x: torch.Tensor, qs: Tuple[float, ...] = (0.10, 0.50, 0.90)) -> List[float]:
    v = x.detach().float().reshape(-1)
    if v.numel() == 0:
        return [0.0 for _ in qs]
    q_t = torch.tensor(list(qs), device=v.device, dtype=torch.float32)
    out = torch.quantile(v, q_t)
    return [round(float(val.item()), 4) for val in out]


@torch.no_grad()
def compute_weave_v2_4d_vital_signs(
    model: nn.Module,
    targets: torch.Tensor,
    loss_mask: Optional[torch.Tensor] = None,
    lateral_edge_ce_gain: Optional[float] = None,
    myelinated_violations_count: int = 0,
    grad_norm: Optional[float] = None,
    rel_update_norm: Optional[float] = None,
    chunk_compression_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """Computes the 4-Pillar Real-Time Brain ICU Vital Signs & Automatic Red-Light Alarms
    directly from the single `_capture_live_telemetry=True` validation forward pass (`< 3ms` on GPU):
      (a) Homeostasis Health (`alive/D`, `min/max_rate`, `homeo_bias [min,max]`, saturated `|bias|>=4.4`);
      (b) Territory Readout Starvation & Participation Width (`active_syn P10/P50`, `P(<=1)%`, `N_eff` head vs tail,
          `vG >= 0.98 * voltage_gain_max` red-light, `grad_norm`, `||dW||/||W||`, `cortical_erank`);
      (c) Hebbian Coverage & Anti-Monopoly (`unique_migrated/V%`, `changed_vs_birth%`, Top-1% vs Long-Tail, myelin violations);
      (d) White-Matter Dead Edges, Memory Half-Life Spectrum (`B_t`, `cort_mem`), Hub Slot Entropy, `chunk_compression_ratio`,
          & Authentic Skimming (`1/2/3+` ticks, `corr(ticks,CE)`)."""
    t0 = torch.cuda.Event(enable_timing=True) if targets.is_cuda else None
    t1 = torch.cuda.Event(enable_timing=True) if targets.is_cuda else None
    import time as _time
    wall_t0 = _time.perf_counter()
    if t0 is not None:
        t0.record()

    cort = model.cortex if hasattr(model, "cortex") else model
    cfg = cort.cfg
    V = int(cfg.vocab_size)
    D = int(cfg.n_districts)
    P = int(cfg.num_columns)
    P_d = P // D
    d = int(cfg.d_node)
    K = int(getattr(cort, "k_grown", cfg.k_grown_neurons))

    alarms: List[str] = []

    # ------------------------------------------------------------------
    # (a) Homeostasis Health
    # ------------------------------------------------------------------
    probs_d = getattr(model, "_live_eval_dist_probs", getattr(cort, "_live_eval_dist_probs", None))
    if probs_d is None:
        probs_d = torch.full((D,), 1.0 / float(max(1, D)), device=targets.device, dtype=torch.float32)
    probs_d = probs_d.detach().float()
    alive_d = int((probs_d > (0.10 / float(max(1, D)))).sum().item())
    min_prob = float(probs_d.min().item())
    max_prob = float(probs_d.max().item())
    # Per-token district selection rate in [0, 1] = prob * k_active_districts
    sel_rates = (probs_d * float(cfg.k_active_districts)).clamp(0.0, 1.0)
    min_sel_rate = float(sel_rates.min().item())
    max_sel_rate = float(sel_rates.max().item())

    hb = getattr(cort, "homeo_bias", None)
    if hb is not None:
        hb_f = hb.detach().float()
        hb_min = float(hb_f.min().item())
        hb_max = float(hb_f.max().item())
        sat_bias_cnt = int((hb_f.abs() >= 4.4).sum().item())
    else:
        hb_min, hb_max, sat_bias_cnt = 0.0, 0.0, 0

    alive_redline = max(1, D - 2) if D >= 4 else D  # 14 when D == 16
    if alive_d < alive_redline:
        alarms.append(f"HOMEO_DEAD_DISTRICTS(alive={alive_d}/{D}<{alive_redline})")
    if sat_bias_cnt > 0:
        alarms.append(f"HOMEO_BIAS_SATURATED(n={sat_bias_cnt},bias=[{hb_min:+.2f},{hb_max:+.2f}])")

    homeo_block = {
        "alive_districts": alive_d,
        "num_districts": D,
        "prob_min_max": [round(min_prob, 4), round(max_prob, 4)],
        "sel_rate_min_max": [round(min_sel_rate, 4), round(max_sel_rate, 4)],
        "homeo_bias_min_max": [round(hb_min, 4), round(hb_max, 4)],
        "saturated_bias_districts": sat_bias_cnt,
    }

    # ------------------------------------------------------------------
    # (b) Territory Readout Starvation & Effective Slot Width (N_eff)
    # ------------------------------------------------------------------
    t_flat = targets.reshape(-1)
    valid = (t_flat >= 0) & (t_flat < V)
    if loss_mask is not None:
        valid = valid & (loss_mask.reshape(-1) > 0)

    ever_act_d = getattr(model, "_live_eval_ever_act_dist", getattr(cort, "_live_eval_ever_act_dist", None))
    h_fin = getattr(model, "_live_eval_h_fin", getattr(cort, "_live_eval_h_fin", None))  # [P, M, d]
    w_syn = cort.grown_syn_w.detach().float()        # [V, K]
    ter_ids = cort.grown_ter_ids.detach()            # [V, K]

    if ever_act_d is not None and h_fin is not None and bool(valid.any().item()) and ever_act_d.size(0) == t_flat.numel():
        v_idx = valid.nonzero(as_tuple=False).squeeze(-1)
        tv = t_flat[v_idx]                            # [M_v]
        ter_v = ter_ids[tv]                           # [M_v, K]
        dist_v = (ter_v // (P_d * d)).clamp(0, D - 1) # [M_v, K]
        act_d_v = ever_act_d[v_idx].gather(1, dist_v) # [M_v, K] bool

        # Neuron magnitude & non-dead synapse check on valid target positions
        h_mpd = h_fin[:, v_idx, :].permute(1, 0, 2).reshape(v_idx.numel(), P * d)  # [M_v, P*d]
        h_gather = h_mpd.gather(1, ter_v).abs()                                    # [M_v, K]
        w_v = w_syn[tv].abs()                                                      # [M_v, K]
        w_thr = 0.05 * w_v.mean(dim=-1, keepdim=True).clamp(min=1e-8)
        syn_alive = act_d_v & (w_v > w_thr) & (h_gather > 1e-4)
        act_cnt = syn_alive.sum(dim=-1).float()       # [M_v]
        p10_act, p50_act, p90_act = _quantiles_1d(act_cnt, (0.10, 0.50, 0.90))
        starv_le1_pct = float((act_cnt <= 1.0).float().mean().item() * 100.0)
    else:
        p10_act, p50_act, p90_act, starv_le1_pct = 0.0, 0.0, 0.0, 0.0

    # Inverse Participation Ratio N_eff = (sum w^2)^2 / sum(w^4) across vocabulary
    w2 = w_syn.pow(2)
    neff_all = w2.sum(dim=-1).pow(2) / w2.pow(2).sum(dim=-1).clamp(min=1e-12)  # [V]
    tok_cnts = getattr(cort, "postnatal_tok_counts", None)
    if tok_cnts is not None and int((tok_cnts > 0).sum().item()) >= max(32, V // 20):
        # Rank by empirical token counts with BPE token ID tie-break
        rank_key = tok_cnts.detach().float() + torch.linspace(1e-3, 0.0, steps=V, device=w_syn.device)
        order_desc = torch.argsort(rank_key, descending=True)
    else:
        # BPE rank order: early merges [32..32+V//10) are high-freq; upper half [V//2..V) are long-tail
        order_desc = torch.arange(V, device=w_syn.device)

    n_head = max(16, V // 10)
    n_tail = max(32, V // 2)
    neff_head_p50 = _quantiles_1d(neff_all[order_desc[:n_head]], (0.50,))[0]
    neff_tail_p50 = _quantiles_1d(neff_all[order_desc[-n_tail:]], (0.50,))[0]
    neff_all_p50 = _quantiles_1d(neff_all, (0.50,))[0]

    neff_redline = 6.0 if K >= 12 else max(2.0, 0.35 * float(K))
    v_gain = float(cort.grown_voltage_gain.detach().float().item()) if hasattr(cort, "grown_voltage_gain") else 1.0
    vg_max = float(getattr(cfg, "voltage_gain_max", 20.0))
    vg_red_light = bool(v_gain >= 0.98 * vg_max)
    max_abs_logit = float(getattr(model, "_live_eval_max_abs_logit", getattr(cort, "_live_eval_max_abs_logit", 0.0)))
    norm_w_max = float(cort.norm_w.detach().float().abs().max().item()) if hasattr(cort, "norm_w") else 1.0

    gn_eff = grad_norm if grad_norm is not None else getattr(model, "_last_grad_norm", None)
    ru_eff = rel_update_norm if rel_update_norm is not None else getattr(model, "_last_rel_update_norm", None)

    # Sub-0.3ms Gram-matrix `cortical_erank` over live microcolumn state `[<=96, P*d]`
    cort_erank = 0.0
    cort_erank_pct = 0.0
    if h_fin is not None and h_fin.size(1) >= 4:
        m_tot_er = int(h_fin.size(1))
        stride_er = max(1, m_tot_er // 96)
        x_er = h_fin[:, ::stride_er, :][:, :96, :].permute(1, 0, 2).reshape(-1, P * d).float()
        x_er = x_er - x_er.mean(dim=0, keepdim=True)
        gram = torch.matmul(x_er, x_er.t())
        lam_er = torch.linalg.eigvalsh(gram).clamp(min=0.0)
        sv_er = lam_er.sqrt()
        sv_sum = float(sv_er.sum().item())
        if sv_sum > 1e-8:
            p_er = (sv_er / sv_sum).clamp(min=1e-12)
            cort_erank = float(torch.exp(-(p_er * torch.log(p_er)).sum()).item())
            cort_erank_pct = 100.0 * cort_erank / float(max(1, min(int(x_er.size(0)), P * d)))

    if starv_le1_pct > 5.0:
        alarms.append(f"READOUT_STARVATION(P(<=1)={starv_le1_pct:.2f}%>5.0%)")
    if neff_tail_p50 < neff_redline or neff_head_p50 < neff_redline:
        alarms.append(f"READOUT_NEFF_LOW(head={neff_head_p50:.2f},tail={neff_tail_p50:.2f}<{neff_redline:.1f})")
    if vg_red_light:
        alarms.append(f"VG_PINNED_CEILING(v_gain={v_gain:.4f}>=0.98*vg_max({vg_max:.2f}))")
    if max_abs_logit > 85.0 or v_gain > max(6.0, vg_max + 0.1):
        alarms.append(f"LOGIT_VOLTAGE_RUNAWAY(max|logit|={max_abs_logit:.1f},v_gain={v_gain:.2f})")
    if norm_w_max > 8.0:
        alarms.append(f"NORM_W_HIGH(max|norm_w|={norm_w_max:.2f}>8.0)")

    readout_block = {
        "k_grown": K,
        "grown_voltage_gain": round(v_gain, 4),
        "voltage_gain_max": round(vg_max, 4),
        "vg_ceiling_red_light": vg_red_light,
        "max_abs_logit": round(max_abs_logit, 2),
        "norm_w_max_abs": round(norm_w_max, 4),
        "grad_norm": round(float(gn_eff), 5) if gn_eff is not None else None,
        "rel_param_update_norm": round(float(ru_eff), 6) if ru_eff is not None else None,
        "cortical_erank": round(cort_erank, 2),
        "cortical_erank_pct": round(cort_erank_pct, 2),
        "active_syn_p10_p50_p90": [round(p10_act, 2), round(p50_act, 2), round(p90_act, 2)],
        "starvation_le1_pct": round(starv_le1_pct, 3),
        "neff_all_p50": round(neff_all_p50, 3),
        "neff_head10pct_p50": round(neff_head_p50, 3),
        "neff_tail50pct_p50": round(neff_tail_p50, 3),
    }

    # ------------------------------------------------------------------
    # (c) Hebbian Coverage & Anti-Monopoly
    # ------------------------------------------------------------------
    birth_ter = getattr(cort, "birth_ter_ids_snapshot", None)
    mig_slots_buf = getattr(cort, "concept_migrated_slots_total", None)
    myelin_buf = getattr(cort, "concept_myelinated", None)

    if birth_ter is not None:
        diff_birth = (ter_ids != birth_ter.detach())
        changed_vs_birth_pct = float(diff_birth.float().mean().item() * 100.0)
        uniq_mask = diff_birth.any(dim=-1)
    else:
        diff_birth = torch.zeros_like(ter_ids, dtype=torch.bool)
        changed_vs_birth_pct = 0.0
        uniq_mask = torch.zeros((V,), device=ter_ids.device, dtype=torch.bool)

    if mig_slots_buf is not None:
        uniq_mask = uniq_mask | (mig_slots_buf.detach() > 0)
    uniq_mig_cnt = int(uniq_mask.sum().item())
    uniq_mig_pct = round(100.0 * float(uniq_mig_cnt) / float(max(1, V)), 2)

    k_top1 = max(1, V // 100)
    top1_mask = torch.zeros((V,), device=ter_ids.device, dtype=torch.bool)
    top1_mask[order_desc[:k_top1]] = True

    last_mig_v = getattr(model, "_last_hebbian_mig_v", None)
    if last_mig_v is not None and last_mig_v.numel() > 0:
        in_top1 = top1_mask[last_mig_v.to(device=ter_ids.device)]
        top1_share_pct = float(in_top1.float().mean().item() * 100.0)
        monopoly_source = "last_batch"
        has_mig = True
    else:
        slot_counts_v = (
            mig_slots_buf.detach().float()
            if (mig_slots_buf is not None and int(mig_slots_buf.sum().item()) > 0)
            else diff_birth.sum(dim=-1).float()
        )
        tot_sl = float(slot_counts_v.sum().item())
        if tot_sl > 0.0:
            top1_share_pct = 100.0 * float(slot_counts_v[top1_mask].sum().item()) / tot_sl
            has_mig = True
        else:
            top1_share_pct = 0.0
            has_mig = False
        monopoly_source = "cumulative_slots"

    tail_share_pct = (100.0 - top1_share_pct) if has_mig else 0.0
    myelin_total = int(myelin_buf.sum().item()) if myelin_buf is not None else 0

    if has_mig and top1_share_pct > 80.0:
        alarms.append(f"HEBB_TOP1PCT_MONOPOLY({top1_share_pct:.1f}%>80.0%)")
    if int(myelinated_violations_count) > 0:
        alarms.append(f"MYELIN_REMIGRATION_VIOLATION(n={int(myelinated_violations_count)})")

    hebb_block = {
        "unique_migrated_concepts": uniq_mig_cnt,
        "vocab_size": V,
        "unique_migrated_pct": uniq_mig_pct,
        "changed_vs_birth_pct": round(changed_vs_birth_pct, 3),
        "myelinated_concepts_total": myelin_total,
        "top1pct_freq_share_pct": round(top1_share_pct, 2),
        "long_tail_share_pct": round(tail_share_pct, 2),
        "monopoly_basis": monopoly_source,
        "myelinated_remigrated_violations": int(myelinated_violations_count),
    }

    # ------------------------------------------------------------------
    # (d) White-Matter Dead Edges, Memory Half-Life Spectrum & Skimming
    # ------------------------------------------------------------------
    in_nbrs = cort.in_nbrs.detach()  # [P, 3]
    col_dist = torch.arange(P, device=in_nbrs.device) // P_d
    nbr_dist = in_nbrs // P_d
    cross_mask = nbr_dist != col_dist.unsqueeze(1)  # [P, 3]

    if h_fin is not None and h_fin.size(1) > 0:
        M_h = h_fin.size(1)
        rl = torch.bmm(h_fin, cort.edge_router_w.detach().float()) + cort.edge_router_b.detach().float().unsqueeze(1)
        rp = F.softmax(rl, dim=-1)  # [P, M_h, 3]
        col_rms = h_fin.norm(dim=-1)  # [P, M_h]
        nbr_rms = col_rms[in_nbrs.reshape(-1)].view(P, 3, M_h).permute(0, 2, 1)  # [P, M_h, 3]
        if ever_act_d is not None and ever_act_d.size(0) == M_h:
            act_col_w = ever_act_d[:, col_dist].t().float().unsqueeze(-1)  # [P, M_h, 1]
            denom_col = act_col_w.sum(dim=1).clamp(min=1.0)
            edge_msg_norms = (rp * nbr_rms * act_col_w).sum(dim=1) / denom_col  # [P, 3]
        else:
            edge_msg_norms = (rp * nbr_rms).mean(dim=1)  # [P, 3]
    else:
        # Fallback parameter-only routing gate proxy if no live h_fin
        rp_stat = F.softmax(cort.edge_router_b.detach().float(), dim=-1)
        edge_msg_norms = rp_stat * math.sqrt(float(d))

    wm_norms = edge_msg_norms[cross_mask] if bool(cross_mask.any().item()) else edge_msg_norms.reshape(-1)
    wm_mean = float(wm_norms.mean().item())
    wm_gini = _gini_1d(wm_norms)
    wm_dead_pct = float((wm_norms < (0.05 * max(1e-12, wm_mean))).float().mean().item() * 100.0)

    # B_t (`endo_gamma_e_logits` & `endo_decay_k_logits`) + `cort_mem` half-life & boundary pinning
    K_e = int(cort.n_endo_heads)
    D_sub = int(cort.d_sub)
    ge = torch.sigmoid(cort.endo_gamma_e_logits.detach().float()).view(K_e, D_sub)
    dec_raw = 0.03 * torch.sigmoid(cort.endo_decay_k_logits.detach().float())
    if bool(getattr(cort, "use_split_unitary_delta", False)) and int(getattr(cort, "n_unitary_heads", 0)) > 0:
        ku = int(cort.n_unitary_heads)
        dec = torch.cat([torch.zeros_like(dec_raw[:ku]), dec_raw[ku:]], dim=0)
    else:
        dec = dec_raw
    f_bt = (ge * (1.0 - dec.unsqueeze(-1))).reshape(-1).clamp(1e-4, 0.9999)
    hl_bt = math.log(2.0) / (-torch.log(f_bt))
    bt_pinned_hi_pct = float((f_bt > 0.995).float().mean().item() * 100.0)
    bt_pinned_lo_pct = float((f_bt < 0.10).float().mean().item() * 100.0)

    if bool(getattr(cort, "use_cortical_cross_token_memory", False)) and hasattr(cort, "cort_mem_decay_logit"):
        f_cm = torch.sigmoid(cort.cort_mem_decay_logit.detach().float()).clamp(1e-4, float(cort.cort_mem_max_decay))
        f_cm_flat = f_cm.reshape(-1)
        hl_cm = math.log(2.0) / (-torch.log(f_cm_flat.clamp(max=0.9999)))
        cm_hl_q = _quantiles_1d(hl_cm, (0.10, 0.50, 0.90))
        cm_pinned_hi_pct = float((f_cm_flat > 0.995).float().mean().item() * 100.0)
        cm_pinned_lo_pct = float((f_cm_flat < 0.10).float().mean().item() * 100.0)
    else:
        cm_hl_q = [0.0, 0.0, 0.0]
        cm_pinned_hi_pct, cm_pinned_lo_pct = 0.0, 0.0

    # Hub memory slot usage entropy (`hub_slot_entropy_bits` & `hub_slot_neff`)
    m_hub = int(getattr(cfg, "m_hub", 32))
    hub_max_bits = math.log2(float(max(1, m_hub)))
    hub_p = getattr(model, "_live_eval_hub_slot_probs", getattr(cort, "_live_eval_hub_slot_probs", None))
    if hub_p is not None and hub_p.numel() > 0:
        hp = hub_p.detach().float()
        hp = (hp / hp.sum().clamp(min=1e-12)).clamp(min=1e-12)
        hub_ent_bits = float(-(hp * torch.log2(hp)).sum().item())
        hub_neff = float((1.0 / hp.pow(2).sum().clamp(min=1e-12)).item())
    else:
        hub_ent_bits = hub_max_bits
        hub_neff = float(m_hub)

    ccr_eff = (
        float(chunk_compression_ratio)
        if chunk_compression_ratio is not None
        else float(getattr(model, "last_chunk_ratio", 1.0))
    )

    # Ticks [1-tick%, 2-tick%, 3+tick%] & corr(ticks, CE)
    exp_t_2d = getattr(model, "last_exp_ticks_2d", getattr(cort, "last_exp_ticks_2d", None))
    ce_tok_all = getattr(model, "_live_eval_ce_per_tok", getattr(cort, "_live_eval_ce_per_tok", None))
    if exp_t_2d is not None and ce_tok_all is not None and exp_t_2d.numel() == t_flat.numel() and bool(valid.any().item()):
        t_v = exp_t_2d.reshape(-1)[valid].float()
        c_v = ce_tok_all.reshape(-1)[valid].float()
        t1_pct = float((t_v < 1.5).float().mean().item() * 100.0)
        t2_pct = float(((t_v >= 1.5) & (t_v < 2.5)).float().mean().item() * 100.0)
        t3p_pct = float((t_v >= 2.5).float().mean().item() * 100.0)
        dt_v = t_v - t_v.mean()
        dc_v = c_v - c_v.mean()
        if float(dt_v.std(unbiased=False).item()) > 1e-5 and float(dc_v.std(unbiased=False).item()) > 1e-5:
            corr_tc = float((dt_v * dc_v).sum().item() / float((dt_v.norm() * dc_v.norm()).clamp(min=1e-12).item()))
        else:
            corr_tc = 0.0
    else:
        t1_pct, t2_pct, t3p_pct, corr_tc = 0.0, 0.0, 100.0, 0.0

    if wm_dead_pct > 30.0:
        alarms.append(f"WM_DEAD_EDGES({wm_dead_pct:.1f}%>30.0%)")
    if hub_p is not None and m_hub >= 16 and hub_ent_bits < 1.5:
        alarms.append(f"HUB_SLOT_COLLAPSE(H={hub_ent_bits:.2f}b/{hub_max_bits:.1f}b)")
    if int(cfg.max_ticks) >= 2 and corr_tc < 0.05:
        alarms.append(f"SKIM_CORR_LOW(corr={corr_tc:+.3f}<0.05)")
    if lateral_edge_ce_gain is not None and abs(float(lateral_edge_ce_gain)) > 5.0:
        alarms.append(f"WM_LATERAL_GAIN_RUNAWAY(lat_gain={float(lateral_edge_ce_gain):+.2f})")

    wm_mem_skim_block = {
        "wm_cross_edges_count": int(wm_norms.numel()),
        "wm_edge_gini": round(wm_gini, 4),
        "wm_dead_edge_lt5pct_mean_pct": round(wm_dead_pct, 2),
        "bt_halflife_p10_p50_p90_tok": _quantiles_1d(hl_bt, (0.10, 0.50, 0.90)),
        "bt_pinned_gt0995_lt010_pct": [round(bt_pinned_hi_pct, 2), round(bt_pinned_lo_pct, 2)],
        "cort_mem_halflife_p10_p50_p90_tok": cm_hl_q,
        "cort_mem_pinned_gt0995_lt010_pct": [round(cm_pinned_hi_pct, 2), round(cm_pinned_lo_pct, 2)],
        "hub_slot_entropy_bits": round(hub_ent_bits, 4),
        "hub_slot_max_entropy_bits": round(hub_max_bits, 4),
        "hub_slot_neff": round(hub_neff, 2),
        "chunk_compression_ratio": round(ccr_eff, 4),
        "ticks_dist_1_2_3plus_pct": [round(t1_pct, 2), round(t2_pct, 2), round(t3p_pct, 2)],
        "corr_ticks_ce": round(corr_tc, 4),
        "homeo_halt_theta": round(float(cort.homeo_halt_theta.item()), 4) if hasattr(cort, "homeo_halt_theta") else None,
        "homeo_skim_rate_ema": round(float(cort.homeo_skim_rate_ema.item()), 4) if hasattr(cort, "homeo_skim_rate_ema") else None,
        "homeo_err_rms_ema": round(float(cort.homeo_err_rms_ema.item()), 4) if hasattr(cort, "homeo_err_rms_ema") else None,
    }

    if t1 is not None and t0 is not None:
        t1.record()
        torch.cuda.synchronize(targets.device)
        probe_ms = float(t0.elapsed_time(t1))
    else:
        probe_ms = (_time.perf_counter() - wall_t0) * 1000.0

    return {
        "compute_ms": round(probe_ms, 3),
        "status": "ALARM" if alarms else "HEALTHY",
        "alarms": alarms,
        "a_homeostasis": homeo_block,
        "b_territory_readout": readout_block,
        "c_hebbian_plasticity": hebb_block,
        "d_white_matter_memory_skimming": wm_mem_skim_block,
    }


FATAL_PREFLIGHT_ALARM_PREFIXES: Tuple[str, ...] = (
    "VG_PINNED_CEILING",
    "LOGIT_VOLTAGE_RUNAWAY",
    "NORM_W_HIGH",
    "HOMEO_DEAD_DISTRICTS",
    "HOMEO_BIAS_SATURATED",
    "HUB_SLOT_COLLAPSE",
    "WM_LATERAL_GAIN_RUNAWAY",
    "READOUT_NEFF_LOW",
    "MYELIN_REMIGRATION_VIOLATION",
)


def is_fatal_preflight_alarm(alarm_str: str) -> bool:
    """Returns True ONLY for numerical/collapse red-light alarms (ignores benign step-150 developmental SKIM_CORR_LOW)."""
    s = str(alarm_str).strip()
    return any(s.startswith(pref) for pref in FATAL_PREFLIGHT_ALARM_PREFIXES)


def format_weave_v2_vital_and_alarm_lines(
    vitals: Dict[str, Any],
    step: Optional[int] = None,
) -> Tuple[str, List[str]]:
    """Formats concise single-line `[VITAL]` summary + optional `[ALARM]` red-light lines for live training & X-Ray."""
    step_tag = f" @ step={step}" if step is not None else ""
    ha = vitals["a_homeostasis"]
    rb = vitals["b_territory_readout"]
    hc = vitals["c_hebbian_plasticity"]
    wd = vitals["d_white_matter_memory_skimming"]

    p10_s, p50_s, _ = rb["active_syn_p10_p50_p90"]
    t1p, t2p, t3p = wd["ticks_dist_1_2_3plus_pct"]
    cm_p50 = wd["cort_mem_halflife_p10_p50_p90_tok"][1]
    bt_p50 = wd["bt_halflife_p10_p50_p90_tok"][1]
    gn_s = f"{rb['grad_norm']:.2f}" if rb.get("grad_norm") is not None else "-"
    ru_s = f"{rb['rel_param_update_norm']:.2e}" if rb.get("rel_param_update_norm") is not None else "-"

    vital_line = (
        f"  [VITAL{step_tag} ({vitals['compute_ms']:.1f}ms)] "
        f"Homeo={ha['alive_districts']}/{ha['num_districts']} "
        f"rate=[{ha['sel_rate_min_max'][0]:.3f},{ha['sel_rate_min_max'][1]:.3f}] "
        f"bias=[{ha['homeo_bias_min_max'][0]:+.2f},{ha['homeo_bias_min_max'][1]:+.2f}](sat={ha['saturated_bias_districts']}) | "
        f"SynAct P10/50={p10_s:.0f}/{p50_s:.0f} starv<=1={rb['starvation_le1_pct']:.1f}% "
        f"Neff(H/T)={rb['neff_head10pct_p50']:.1f}/{rb['neff_tail50pct_p50']:.1f} "
        f"vG={rb['grown_voltage_gain']:.2f}(|lg|={rb['max_abs_logit']:.0f},nw={rb['norm_w_max_abs']:.2f},gN={gn_s},dW/W={ru_s}) "
        f"eRank={rb.get('cortical_erank', 0.0):.1f} | "
        f"Hebb={hc['unique_migrated_concepts']}/{hc['vocab_size']}({hc['unique_migrated_pct']:.1f}%) "
        f"top1%={hc['top1pct_freq_share_pct']:.1f}%/tail={hc['long_tail_share_pct']:.1f}% viol={hc['myelinated_remigrated_violations']} | "
        f"WM gini={wd['wm_edge_gini']:.2f} dead={wd['wm_dead_edge_lt5pct_mean_pct']:.1f}% "
        f"HubH={wd.get('hub_slot_entropy_bits', 0.0):.2f}b chunk={wd.get('chunk_compression_ratio', 1.0):.2f}x "
        f"HL50(Bt/CM)={bt_p50:.1f}/{cm_p50:.1f} "
        f"ticks=[{t1p:.0f}/{t2p:.0f}/{t3p:.0f}%] corr(t,CE)={wd['corr_ticks_ce']:+.3f}"
    )
    alarm_lines = [f"  [ALARM{step_tag}] RED LIGHT: {' | '.join(vitals['alarms'])}"] if vitals["alarms"] else []
    return vital_line, alarm_lines


@torch.no_grad()
def compute_weave_v2_organ_norm_autopsy(model: nn.Module) -> Dict[str, Dict[str, float]]:
    """Read-only parameter & scalar-gain norm autopsy across all WeavePureV2 organs (pinpoints runaway gains/weights in <5ms)."""
    organs = [
        "tok_emb.weight",
        "l0_in.weight",
        "bg_low.weight",
        "bg_high",
        "norm_w",
        "edge_router_w",
        "edge_router_b",
        "dend_u",
        "dend_v",
        "dend_gamma",
        "gru_w",
        "gru_b",
        "mlp_norm_w",
        "mlp_gu",
        "mlp_down",
        "district_router.weight",
        "district_router.bias",
        "homeo_bias",
        "grown_syn_w",
        "grown_voltage_gain",
        "resting_bias",
        "cort_axon_coord",
        "axon_reinject_gain",
        "cort_mem_write",
        "cort_mem_read",
        "cort_mem_decay_logit",
        "hub_slot_log_temp",
        "fire_theta",
        "fire_beta",
        "err_gain",
    ]
    state = dict(model.named_parameters())
    state.update(dict(model.named_buffers()))
    out: Dict[str, Dict[str, float]] = {}
    for name in organs:
        if name not in state or state[name] is None or not torch.is_floating_point(state[name]):
            continue
        t = state[name].detach().float()
        out[name] = {
            "rms": round(float(t.pow(2).mean().sqrt().item()), 5),
            "max_abs": round(float(t.abs().max().item()), 5),
            "mean": round(float(t.mean().item()), 5),
        }
    return out
