#!/usr/bin/env python3
"""Universal AGI Relation Composition Scaling Cost Table Trainer.

Supports built-in arms (cortex_v33_T4, moderngpt, north_dp) and pluggable external arms via:
  --custom-arm pure_v2_orig_T3=experiments.pure2_health.arms:build_pure_v2_orig_T3

Strict protocol (docs/AGI_RELATION_QUEUE_20261218.md):
  - Locked 5 scale targets: 1M (1,526,031 actual 1.53M), 3M (3,000,000), 5M (5,010,866),
    10M (10,428,134), 30M (30,148,998).
  - Shared deterministic training stream per seed (SHA256 logged), bsz=64, 4000 steps, Cosine lr=0.008.
  - Dev evaluation every 200 steps on fixed dev set (256 graphs): runs 4-query first, and once
    all4 >= 95% runs j2 & j3 16-query swap; requires 3 consecutive eval points with all three >= 95%.
  - Independent unseen final test set (256 graphs, distinct seed) evaluated on ckpt_first_hit.pt
    (if reached) AND ckpt_final.pt, with masked-suffix invariance check (x[:, 86:] = TOK_PAD).
  - Pure arms automatically attach experiments.pure2_health.monitor.HealthTrace:
    observe(model) after loss.backward() and before zero_grad/homeostasis;
    flush(model) every 200 steps after homeostasis into curve.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.agi_relation_scaling.models import (
    BUILTIN_FACTORIES,
    SCALE_LABELS,
    SCALE_TARGETS,
    load_custom_factory,
)
from experiments.north_south_30m.cortex_diagnostics_round2 import (
    HOP_BASE,
    TAG_PTR,
    TOK_ARROW,
    TOK_EOS,
    TOK_EQ,
    TOK_PAD,
    TOK_Q,
    TOK_SEMI,
    _atomic_write_json,
    _predict_argmax,
    cosine_lr,
    gen_fixed_len5_var_k_graph,
    pack_sequence,
)
from weave.cortex import WeaveCortex
from weave.optim.muon_hybrid import WeaveMuonHybridOptimizer

H200_USD_PER_HOUR = 2.10
VOCAB_SIZE = 288
SEQ_LEN = 128
N_SYMS = 48


def _build_shared_train_stream(seed: int, steps: int, bsz: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    rng = np.random.default_rng(seed * 77 + 13)
    tx = np.full((steps, bsz, SEQ_LEN), TOK_PAD, dtype=np.int64)
    ty = np.full((steps, bsz, SEQ_LEN), TOK_PAD, dtype=np.int64)
    tm = np.zeros((steps, bsz, SEQ_LEN), dtype=np.float32)
    non_pad_per_step = np.zeros((steps,), dtype=np.int64)
    for st in range(steps):
        for b in range(bsz):
            chains, edges = gen_fixed_len5_var_k_graph(rng, n_syms=N_SYMS)
            seq = [TAG_PTR]
            for e_i in rng.permutation(len(edges)):
                u, v = edges[int(e_i)]
                seq.extend([u, TOK_ARROW, v, TOK_SEMI])
            q_c = int(rng.integers(0, 4))
            k_q = int(rng.integers(1, 5))
            seq.extend([TOK_Q, TAG_PTR, HOP_BASE + k_q, chains[q_c][0], TOK_EQ, chains[q_c][k_q], TOK_EOS])
            x1, y1, p1 = pack_sequence(seq, len(seq) - 2, SEQ_LEN)
            tx[st, b], ty[st, b], tm[st, b, p1] = x1, y1, 1.0
        non_pad_per_step[st] = int((tx[st] != TOK_PAD).sum())
    data_meta = {
        "x_sha256": hashlib.sha256(tx).hexdigest(),
        "y_sha256": hashlib.sha256(ty).hexdigest(),
        "mask_sha256": hashlib.sha256(tm).hexdigest(),
        "non_pad_tokens_per_step_mean": round(float(non_pad_per_step.mean()), 2),
        "non_pad_tokens_cumsum": np.cumsum(non_pad_per_step),
    }
    return tx, ty, tm, data_meta


def _build_eval_bundle(eval_seed: int, n_ev: int = 256) -> Dict[str, Any]:
    erng = np.random.default_rng(eval_seed)
    ev_graphs = [gen_fixed_len5_var_k_graph(erng, n_syms=N_SYMS) for _ in range(n_ev)]
    ev_perms = [erng.permutation(20) for _ in range(n_ev)]

    # Base 4-query (k=1..4 on Chain 0)
    x_a = np.full((n_ev * 4, SEQ_LEN), TOK_PAD, dtype=np.int64)
    p_a = np.zeros((n_ev * 4,), dtype=np.int64)
    t_a = np.zeros((n_ev * 4,), dtype=np.int64)
    sinks_a = np.zeros((n_ev * 4, 4), dtype=np.int64)
    for i in range(n_ev):
        chains, edges = ev_graphs[i]
        perm = ev_perms[i]
        prefix = [TAG_PTR]
        for e_i in perm:
            u, v = edges[int(e_i)]
            prefix.extend([u, TOK_ARROW, v, TOK_SEMI])
        sk = [ch[5] for ch in chains]
        for k_idx, k_val in enumerate((1, 2, 3, 4)):
            row = i * 4 + k_idx
            seq = list(prefix) + [TOK_Q, TAG_PTR, HOP_BASE + k_val, chains[0][0], TOK_EQ, chains[0][k_val], TOK_EOS]
            x1, _, p1 = pack_sequence(seq, len(seq) - 2, SEQ_LEN)
            x_a[row], p_a[row], t_a[row], sinks_a[row] = x1, p1, chains[0][k_val], sk

    # j2 & j3 16-query edge swap
    swaps: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for j_edge in (2, 3):
        x_b = np.full((n_ev * 16, SEQ_LEN), TOK_PAD, dtype=np.int64)
        p_b = np.zeros((n_ev * 16,), dtype=np.int64)
        t_b = np.zeros((n_ev * 16,), dtype=np.int64)
        for i in range(n_ev):
            chains, edges_orig = ev_graphs[i]
            perm = ev_perms[i]
            edges_swap = list(edges_orig)
            edges_swap[0 * 5 + (j_edge - 1)] = (chains[0][j_edge - 1], chains[1][j_edge])
            edges_swap[1 * 5 + (j_edge - 1)] = (chains[1][j_edge - 1], chains[0][j_edge])
            pref_orig, pref_swap = [TAG_PTR], [TAG_PTR]
            for e_i in perm:
                u0, v0 = edges_orig[int(e_i)]
                u1, v1 = edges_swap[int(e_i)]
                pref_orig.extend([u0, TOK_ARROW, v0, TOK_SEMI])
                pref_swap.extend([u1, TOK_ARROW, v1, TOK_SEMI])
            base_row = i * 16
            for c_q in (0, 1):
                for k_idx, k_val in enumerate((1, 2, 3, 4)):
                    r = base_row + c_q * 4 + k_idx
                    ans = chains[c_q][k_val]
                    seq = list(pref_orig) + [TOK_Q, TAG_PTR, HOP_BASE + k_val, chains[c_q][0], TOK_EQ, ans, TOK_EOS]
                    x1, _, p1 = pack_sequence(seq, len(seq) - 2, SEQ_LEN)
                    x_b[r], p_b[r], t_b[r] = x1, p1, ans
            for c_q in (0, 1):
                other_c = 1 - c_q
                for k_idx, k_val in enumerate((1, 2, 3, 4)):
                    r = base_row + 8 + c_q * 4 + k_idx
                    ans = chains[c_q][k_val] if k_val < j_edge else chains[other_c][k_val]
                    seq = list(pref_swap) + [TOK_Q, TAG_PTR, HOP_BASE + k_val, chains[c_q][0], TOK_EQ, ans, TOK_EOS]
                    x1, _, p1 = pack_sequence(seq, len(seq) - 2, SEQ_LEN)
                    x_b[r], p_b[r], t_b[r] = x1, p1, ans
        swaps[j_edge] = (x_b, p_b, t_b)

    return {
        "n_ev": n_ev,
        "eval_seed": eval_seed,
        "base": (x_a, p_a, t_a, sinks_a),
        "swaps": swaps,
        "base_sha256": hashlib.sha256(x_a[:, :86].tobytes()).hexdigest(),
    }


def _eval_bundle(
    model: nn.Module,
    bundle: Dict[str, Any],
    device: torch.device,
    *,
    run_swaps: bool = True,
    verify_masked_suffix: bool = False,
    capture_raw: bool = False,
) -> Tuple[Dict[str, Any], Optional[Dict[str, np.ndarray]], float]:
    t0 = time.perf_counter()
    n_ev = int(bundle["n_ev"])
    x_a, p_a, t_a, sinks_a = bundle["base"]
    assert (p_a == 85).all()
    pr_a = _predict_argmax(model, x_a, p_a, device)
    masked_ok = True
    if verify_masked_suffix:
        xb_mask = x_a.copy()
        xb_mask[:, 86:] = TOK_PAD
        masked_ok = bool(np.array_equal(_predict_argmax(model, xb_mask, p_a, device), pr_a))
        assert masked_ok, "Masked-suffix invariance check FAILED on base 4-query!"

    corr_a = (pr_a == t_a).reshape(n_ev, 4)
    sink_hit_a = (pr_a[:, None] == sinks_a).any(axis=1)
    res_a = {
        "k1_acc": round(100.0 * float(corr_a[:, 0].mean()), 2),
        "k2_acc": round(100.0 * float(corr_a[:, 1].mean()), 2),
        "k3_acc": round(100.0 * float(corr_a[:, 2].mean()), 2),
        "k4_acc": round(100.0 * float(corr_a[:, 3].mean()), 2),
        "same_graph_all4_k_exact_pct": round(100.0 * float((corr_a.sum(axis=1) == 4).mean()), 2),
        "pct_pred_wrongly_hitting_chain_sinks": round(100.0 * float(sink_hit_a.mean()), 2),
    }

    raw_npz: Optional[Dict[str, np.ndarray]] = None
    if capture_raw:
        raw_npz = {"base_x": x_a[:, :86], "base_answer": t_a, "base_pred": pr_a}

    swap_res: Dict[str, Any] = {}
    if run_swaps:
        for j_edge in (2, 3):
            x_b, p_b, t_b = bundle["swaps"][j_edge]
            pr_raw = _predict_argmax(model, x_b, p_b, device)
            if verify_masked_suffix:
                xb_m = x_b.copy()
                xb_m[:, 86:] = TOK_PAD
                ok_j = bool(np.array_equal(_predict_argmax(model, xb_m, p_b, device), pr_raw))
                assert ok_j, f"Masked-suffix invariance check FAILED on j{j_edge} swap!"
                masked_ok = masked_ok and ok_j
            if raw_npz is not None:
                raw_npz[f"j{j_edge}_x"] = x_b[:, :86]
                raw_npz[f"j{j_edge}_answer"] = t_b
                raw_npz[f"j{j_edge}_pred"] = pr_raw
            pr_b = (pr_raw == t_b).reshape(n_ev, 4, 4)
            orig_ok, swap_ok = pr_b[:, 0:2, :], pr_b[:, 2:4, :]
            lt_mask = [kv < j_edge for kv in (1, 2, 3, 4)]
            ge_mask = [kv >= j_edge for kv in (1, 2, 3, 4)]
            paired_chain_pass = (orig_ok.all(axis=-1) & swap_ok.all(axis=-1))
            swap_res[f"swap_edge_j{j_edge}"] = {
                "orig_all_k_acc": round(100.0 * float(orig_ok.mean()), 2),
                "post_swap_k_lt_j_unchanged_acc": round(100.0 * float(swap_ok[:, :, lt_mask].mean()), 2),
                "post_swap_k_ge_j_switched_acc": round(100.0 * float(swap_ok[:, :, ge_mask].mean()), 2),
                "strict_paired_orig4_and_swap4_pass_pct": round(100.0 * float(paired_chain_pass.mean()), 2),
                "strict_paired_both_chains_16of16_pct": round(100.0 * float(paired_chain_pass.all(axis=-1).mean()), 2),
            }

    # Always restore model.train() immediately after evaluation!
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    el = time.perf_counter() - t0
    return {
        "same_graph_var_k": res_a,
        "edge_swap_causal": swap_res,
        "masked_suffix_invariant": masked_ok if verify_masked_suffix else None,
    }, raw_npz, el


def run_one_cell(
    arm_tag: str,
    factory_fn,
    scale_tag: str,
    train_pack,
    dev_bundle: Dict[str, Any],
    test_bundle: Dict[str, Any],
    out_dir: Path,
    device: torch.device,
    *,
    seed: int = 2026,
    steps: int = 4000,
    eval_every: int = 200,
    muon_lr: float = 0.008,
    adamw_lr: float = 0.0008,
    target_threshold: float = 95.0,
    usd_per_hour: float = H200_USD_PER_HOUR,
    train_ticks: Optional[List[int]] = None,
    journal=None,
) -> Dict[str, Any]:
    tx, ty, tm, data_meta = train_pack
    bsz = int(tx.shape[1])
    target_params = SCALE_TARGETS[scale_tag]
    cell_dir = out_dir / f"{arm_tag}_{scale_tag}_seed{seed}"
    cell_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    model, meta = factory_fn(
        scale_tag=scale_tag,
        target_params=target_params,
        vocab_size=VOCAB_SIZE,
        max_seq_len=512,
        eos_token_id=TOK_EOS,
        seed=seed,
    )
    n_params = sum(p.numel() for p in model.parameters())
    assert meta["n_params"] == n_params and meta["arm"] == arm_tag
    ratio = n_params / float(target_params)
    assert abs(ratio - 1.0) <= 0.01, f"{arm_tag}@{scale_tag}: n_params={n_params} deviates >1% from target={target_params}"
    model = model.to(device)
    is_cortex = isinstance(model, WeaveCortex)
    clock_flops = None
    if train_ticks is not None:
        if not is_cortex or model.cfg.max_ticks != 4 or len(train_ticks) != steps or set(train_ticks) - {4, 5}:
            raise ValueError("expected one 4/5 tick entry per Cortex T4 training batch")
        from experiments.agi_relation_scaling.models import compute_cortex_state_and_flops
        from experiments.agi_relation_scaling.trace_fourth import snapshot
        try:
            model.cfg.max_ticks = 5
            flops5 = compute_cortex_state_and_flops(model)["flops_per_tok"]
        finally:
            model.cfg.max_ticks = 4
        by_tick = {4: meta["flops_per_tok"], 5: flops5}
        clock_flops = np.cumsum([by_tick[t] for t in train_ticks], dtype=np.int64)
        meta["tick_experiment"] = dict(initial_state_sha256=snapshot(model),
                                       schedule_sha256=hashlib.sha256(bytes(train_ticks)).hexdigest(),
                                       batches_t5=train_ticks.count(5), eval_ticks=4,
                                       forward_flops_by_cap=by_tick)
        np.save(cell_dir / "train_ticks.npy", np.array(train_ticks, dtype=np.uint8))

    # Pure-only HealthTrace hook (observe after backward before zero_grad/homeostasis; flush every eval_every after homeostasis)
    use_health_trace = bool(arm_tag.startswith("pure_v2") or meta.get("enable_health_trace", False))
    trace = None
    if use_health_trace:
        from experiments.pure2_health.monitor import HealthTrace
        trace = HealthTrace(model)

    opt = WeaveMuonHybridOptimizer(model, muon_lr=muon_lr, adamw_lr=adamw_lr, weight_decay=0.01, edge_router_wd=0.1)
    hebb_every = max(50, steps // 16)
    wm_locked = False
    loss_ema = 0.0
    nan_skips = 0
    curve: List[Dict[str, Any]] = []

    consec_pass = 0
    cand_first_hit_step: Optional[int] = None
    cand_first_hit_state: Optional[Dict[str, torch.Tensor]] = None
    cand_first_hit_train_s: float = 0.0
    first_hit_step: Optional[int] = None
    confirm3_step: Optional[int] = None
    first_hit_train_s: Optional[float] = None
    k1_first_95_step: Optional[int] = None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    train_gpu_s = 0.0
    cell_start = time.perf_counter()
    eval_gpu_s = 0.0
    start_step = 0
    if journal is not None:
        saved = journal.open(cell_dir, model, opt, meta, device)
        if saved is not None:
            curve = saved["curve"]
            start_step = curve[-1]["step"] if curve else 0
            train_gpu_s, eval_gpu_s = saved["train_gpu_s"], saved["eval_gpu_s"]
            cell_start -= saved["elapsed"]
            loss_ema = saved["loss_ema"]
            wm_locked = saved["wm_locked"]
            consec_pass = saved["consec_pass"]
            first_hit_step, confirm3_step = saved["first_hit_step"], saved["confirm3_step"]
            first_hit_train_s = saved["first_hit_train_s"]
            k1_first_95_step = saved["k1_first_95_step"]
            cand_first_hit_step = saved["cand_first_hit_step"]
            cand_first_hit_train_s = saved["cand_first_hit_train_s"]
            if cand_first_hit_step is not None:
                cand_first_hit_state = journal.weights(cand_first_hit_step)["model_state_dict"]
        else:
            journal.save(0, model, opt, dict(
                curve=[], elapsed=0., train_gpu_s=0., eval_gpu_s=0., loss_ema=0.,
                wm_locked=False, consec_pass=0, first_hit_step=None, confirm3_step=None,
                first_hit_train_s=None, k1_first_95_step=None, cand_first_hit_step=None,
                cand_first_hit_train_s=0.))
    print(
        f"\n=== [SCALING] {arm_tag} @ {scale_tag} ({SCALE_LABELS[scale_tag]}) | "
        f"n={n_params:,} (ratio={ratio:.4f}) active={meta.get('active_params_per_tok', n_params):,} ===",
        flush=True,
    )

    model.train()
    for step in range(start_step, steps):
        t_st = time.perf_counter()
        progress = float(step) / float(steps)
        lr_m = cosine_lr(step, steps)
        opt.zero_grad(set_to_none=True)
        xb = torch.from_numpy(tx[step]).to(device, non_blocking=True)
        yb = torch.from_numpy(ty[step]).to(device, non_blocking=True)
        mb = torch.from_numpy(tm[step]).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if is_cortex:
                out = model(
                    xb, targets=yb, loss_mask=mb,
                    forced_max_ticks=None if train_ticks is None else train_ticks[step],
                    accumulate_hebbian_growth=(progress <= 0.30 and (step % 4 == 0)),
                    accumulate_wm_plasticity=(progress <= 0.30 and (step % 4 == 0)),
                    include_topdown_aux=False,  # Strict Pure CE!
                )
                bwd = out[0] if device.type == "cuda" else out[1]
                ce_v = float(bwd.detach().item())
            else:
                out = model(xb, targets=yb, loss_mask=mb)
                bwd = out[1] if isinstance(out, tuple) else out
                ce_v = float(bwd.detach().item())

        bwd.backward()
        if trace is not None:
            trace.observe(model)

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if math.isfinite(ce_v) and math.isfinite(float(gn)):
            opt.step(lr_scale=lr_m)
            if is_cortex:
                model.step_homeostatic_districts_(sync_ddp=False)
                if progress <= 0.30 and (step + 1) % hebb_every == 0:
                    model.grow_territories_hebbian_(adamw_opt=opt.adamw)
                    model.step_white_matter_plasticity_(adamw_opt=opt.adamw)
                elif (not wm_locked) and progress > 0.30:
                    model.lock_white_matter_myelination_()
                    wm_locked = True
        else:
            if journal is not None:
                raise FloatingPointError(f"non-finite loss or gradient at step {step + 1}")
            nan_skips += 1
            opt.zero_grad()
            if is_cortex:
                model.reset_staged_homeo_accumulators_()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_gpu_s += time.perf_counter() - t_st
        loss_ema = ce_v if step == 0 else (0.95 * loss_ema + 0.05 * ce_v)

        if (step + 1) % eval_every == 0 or step == steps - 1:
            ht_rec = trace.flush(model) if trace is not None else None
            # Dev eval: run 4-query first; if all4 >= 95% (or final step), run j2 & j3 16-query!
            dev_base, _, ev_s1 = _eval_bundle(model, dev_bundle, device, run_swaps=False)
            eval_gpu_s += ev_s1
            sg = dev_base["same_graph_var_k"]
            if k1_first_95_step is None and sg["k1_acc"] >= target_threshold:
                k1_first_95_step = step + 1

            need_swaps = (sg["same_graph_all4_k_exact_pct"] >= target_threshold) or (step == steps - 1)
            j2_16, j3_16 = None, None
            if need_swaps:
                dev_full, _, ev_s2 = _eval_bundle(model, dev_bundle, device, run_swaps=True)
                eval_gpu_s += ev_s2
                sg = dev_full["same_graph_var_k"]
                j2_16 = dev_full["edge_swap_causal"]["swap_edge_j2"]["strict_paired_both_chains_16of16_pct"]
                j3_16 = dev_full["edge_swap_causal"]["swap_edge_j3"]["strict_paired_both_chains_16of16_pct"]

            step_passed = (
                sg["same_graph_all4_k_exact_pct"] >= target_threshold
                and j2_16 is not None and j2_16 >= target_threshold
                and j3_16 is not None and j3_16 >= target_threshold
            )
            if first_hit_step is None:
                if step_passed:
                    if consec_pass == 0:
                        cand_first_hit_step = step + 1
                        cand_first_hit_train_s = train_gpu_s
                        cand_first_hit_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    consec_pass += 1
                    if consec_pass >= 3:
                        first_hit_step = cand_first_hit_step
                        confirm3_step = step + 1
                        first_hit_train_s = cand_first_hit_train_s
                        torch.save(
                            {"arm": arm_tag, "scale": scale_tag, "seed": seed, "step": first_hit_step, "confirm3_step": confirm3_step, "meta": meta, "model_state_dict": cand_first_hit_state},
                            cell_dir / "ckpt_first_hit.pt",
                        )
                else:
                    consec_pass = 0
                    cand_first_hit_step = None
                    cand_first_hit_state = None

            pt: Dict[str, Any] = {
                "step": step + 1,
                "episodes": int((step + 1) * bsz),
                "non_pad_tokens": int(data_meta["non_pad_tokens_cumsum"][step]),
                "train_gpu_s": round(train_gpu_s, 2),
                "ema": round(loss_ema, 4),
                "k1": sg["k1_acc"],
                "k2": sg["k2_acc"],
                "k3": sg["k3_acc"],
                "k4": sg["k4_acc"],
                "dev_all4": sg["same_graph_all4_k_exact_pct"],
                "dev_j2_16": j2_16,
                "dev_j3_16": j3_16,
                "passed_95": step_passed,
            }
            if ht_rec is not None:
                pt["health_trace"] = ht_rec
            if hasattr(model, "wm_obs_steps"):
                pt["wm_obs_steps"] = int(model.wm_obs_steps)
                pt["wm_rewires"] = int(model.wm_edge_rewire_count.sum())
                if bsz >= 4 and model.use_dynamic_white_matter and pt["wm_obs_steps"] == 0:
                    raise RuntimeError("No dynamic white-matter observations. Check the deployed sampler.")
            curve.append(pt)
            _atomic_write_json(cell_dir / "curve.json", {"dev_curve": curve})
            if journal is not None:
                journal.save(step + 1, model, opt, dict(
                    curve=curve, elapsed=time.perf_counter() - cell_start,
                    train_gpu_s=train_gpu_s, eval_gpu_s=eval_gpu_s, loss_ema=loss_ema,
                    wm_locked=wm_locked, consec_pass=consec_pass, first_hit_step=first_hit_step,
                    confirm3_step=confirm3_step, first_hit_train_s=first_hit_train_s,
                    k1_first_95_step=k1_first_95_step, cand_first_hit_step=cand_first_hit_step,
                    cand_first_hit_train_s=cand_first_hit_train_s))
            elif step + 1 < steps:
                torch.save({"arm": arm_tag, "scale": scale_tag, "seed": seed, "step": step + 1,
                            "meta": meta, "model_state_dict": model.state_dict()},
                           cell_dir / f"ckpt_dev_{step+1:04d}.pt")
            print(
                f"  [{arm_tag}@{scale_tag}] step {step+1:4d}/{steps} ema={loss_ema:.4f} "
                f"k1..4=({sg['k1_acc']:.0f},{sg['k2_acc']:.0f},{sg['k3_acc']:.0f},{sg['k4_acc']:.0f}) "
                f"all4={sg['same_graph_all4_k_exact_pct']:5.1f}% j2_16={j2_16} j3_16={j3_16} t={train_gpu_s:.1f}s",
                flush=True,
            )

    if device.type == "cuda":
        peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    else:
        peak_vram_mib = 0.0

    # Save final checkpoint
    final_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"arm": arm_tag, "scale": scale_tag, "seed": seed, "step": steps, "meta": meta, "model_state_dict": final_sd}, cell_dir / "ckpt_final.pt")

    # Independent unseen final test on ckpt_final.pt (with masked-suffix verification & raw NPZ)
    final_test, raw_final, ev_sf = _eval_bundle(
        model, test_bundle, device, run_swaps=True, verify_masked_suffix=True, capture_raw=True
    )
    eval_gpu_s += ev_sf
    if raw_final is not None:
        np.savez_compressed(cell_dir / "preds_final.npz", **raw_final)

    # Independent unseen final test on ckpt_first_hit.pt (if reached!)
    first_hit_test = None
    if first_hit_step is not None and cand_first_hit_state is not None:
        model.load_state_dict(cand_first_hit_state)
        first_hit_test, raw_fh, ev_sfh = _eval_bundle(
            model, test_bundle, device, run_swaps=True, verify_masked_suffix=True, capture_raw=True
        )
        eval_gpu_s += ev_sfh
        if raw_fh is not None:
            np.savez_compressed(cell_dir / "preds_first_hit.npz", **raw_fh)

    # Accounting at reach point (or full budget if unreached)
    flops_per_tok = int(meta.get("flops_per_tok", 0))
    wm_obs_steps = curve[-1].get("wm_obs_steps")
    total_non_pad = int(data_meta["non_pad_tokens_cumsum"][steps - 1])

    if first_hit_step is not None:
        hit_non_pad = int(data_meta["non_pad_tokens_cumsum"][first_hit_step - 1])
        hit_episodes = int(first_hit_step * bsz)
        hit_extra_eps_after_k1 = int((first_hit_step - k1_first_95_step) * bsz) if k1_first_95_step is not None else None
        hit_train_flops = int(3 * flops_per_tok * hit_episodes * SEQ_LEN) if clock_flops is None else (
            3 * int(clock_flops[first_hit_step - 1]) * bsz * SEQ_LEN)
        hit_usd = round(float(first_hit_train_s) / 3600.0 * usd_per_hour, 4)
    else:
        hit_non_pad = None
        hit_episodes = None
        hit_extra_eps_after_k1 = None
        hit_train_flops = None
        hit_usd = None

    result: Dict[str, Any] = {
        "arm": arm_tag,
        "scale_tag": scale_tag,
        "scale_label": SCALE_LABELS[scale_tag],
        "target_params": target_params,
        "param_ratio": round(ratio, 5),
        "seed": seed,
        "steps_budget": steps,
        "bsz": bsz,
        "eval_every": eval_every,
        "meta": meta,
        "wm_obs_steps": wm_obs_steps,
        "wm_rewires": curve[-1].get("wm_rewires"),
        "optimizer": {"muon_lr": muon_lr, "adamw_lr": adamw_lr, "weight_decay": 0.01,
                      "edge_router_wd": 0.1, "schedule": "cosine"},
        "cost_basis": {"usd_per_hour": usd_per_hour, "gpu": torch.cuda.get_device_name(device)
                       if device.type == "cuda" else None, "device": str(device),
                       "flops": "estimate over all processed positions including padding",
                       "usd": "estimated from synchronized elapsed time, excludes checkpoints and idle time"},
        "data_sha256": {k: v for k, v in data_meta.items() if k != "non_pad_tokens_cumsum"},
        "dev_base_sha256": dev_bundle["base_sha256"],
        "test_base_sha256": test_bundle["base_sha256"],
        "reached_within_budget": first_hit_step is not None,
        "k1_first_95_step": k1_first_95_step,
        "first_hit_step": first_hit_step,
        "confirm3_step": confirm3_step,
        "reach_cost": {
            "episodes": hit_episodes,
            "extra_episodes_after_k1_95": hit_extra_eps_after_k1,
            "non_pad_tokens": hit_non_pad,
            "processed_positions": hit_episodes * SEQ_LEN if hit_episodes is not None else None,
            "train_flops_full_module": hit_train_flops,
            "train_gpu_s": round(first_hit_train_s, 2) if first_hit_train_s is not None else None,
            "train_usd": hit_usd,
        },
        "full_budget_cost": {
            "elapsed_s_including_eval_and_saves": round(time.perf_counter() - cell_start, 2),
            "episodes": int(steps * bsz),
            "non_pad_tokens": total_non_pad,
            "processed_positions": int(steps * bsz * SEQ_LEN),
            "train_flops_full_module": 3 * bsz * SEQ_LEN * (
                flops_per_tok * steps if clock_flops is None else int(clock_flops[-1])),
            "train_gpu_s": round(train_gpu_s, 2),
            "train_usd": round(train_gpu_s / 3600.0 * usd_per_hour, 4),
            "eval_gpu_s": round(eval_gpu_s, 2),
            "eval_usd": round(eval_gpu_s / 3600.0 * usd_per_hour, 4),
            "peak_vram_mib": peak_vram_mib,
            "nan_skips": nan_skips,
            "final_test_infer_s_256graphs": round(ev_sf, 3),
        },
        "first_hit_unseen_test": first_hit_test,
        "final_unseen_test": final_test,
        "dev_curve": curve,
    }
    _atomic_write_json(cell_dir / "result.json", result)
    del model, opt, final_sd, cand_first_hit_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=str, default="cortex_v33_T4,moderngpt,north_dp")
    ap.add_argument("--custom-arm", action="append", default=[], help="Repeatable: arm_tag=module.path:factory_fn")
    ap.add_argument("--scales", type=str, default="1M,3M,10M")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bsz", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--muon-lr", type=float, default=0.008)
    ap.add_argument("--adamw-lr", type=float, default=0.0008)
    ap.add_argument("--usd-per-hour", type=float, default=H200_USD_PER_HOUR)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    factories = dict(BUILTIN_FACTORIES)
    for spec in args.custom_arm:
        tag, fn = load_custom_factory(spec)
        factories[tag] = fn

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    for a in arms:
        assert a in factories, f"Unknown arm '{a}'. Available: {sorted(factories)}"
    for s in scales:
        assert s in SCALE_TARGETS, f"Unknown scale '{s}'. Available: {list(SCALE_TARGETS)}"

    if not torch.cuda.is_available() or not (0 < args.usd_per_hour < math.inf):
        ap.error("Cost runs require a CUDA device and a positive GPU hourly rate")
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_pack = _build_shared_train_stream(args.seed, steps=args.steps, bsz=args.bsz)
    dev_bundle = _build_eval_bundle(args.seed + 333_000, n_ev=256)
    test_bundle = _build_eval_bundle(args.seed + 444_000, n_ev=256)

    summary_path = args.out_dir / f"summary_seed{args.seed}.json"
    summary: Dict[str, Any] = {"seed": args.seed, "scales": scales, "arms": arms, "cells": {}}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        summary["arms"] = list(dict.fromkeys(summary["arms"] + arms))
        summary["scales"] = list(dict.fromkeys(summary["scales"] + scales))
    for scale_tag in scales:
        for arm_tag in arms:
            res = run_one_cell(
                arm_tag,
                factories[arm_tag],
                scale_tag,
                train_pack,
                dev_bundle,
                test_bundle,
                args.out_dir,
                device,
                seed=args.seed,
                steps=args.steps,
                eval_every=args.eval_every,
                muon_lr=args.muon_lr,
                adamw_lr=args.adamw_lr,
                usd_per_hour=args.usd_per_hour,
            )
            summary["cells"][f"{arm_tag}_{scale_tag}"] = {
                "n_params": res["meta"]["n_params"],
                "active_params_per_tok": res["meta"].get("active_params_per_tok"),
                "reached": res["reached_within_budget"],
                "first_hit_step": res["first_hit_step"],
                "confirm3_step": res["confirm3_step"],
                "reach_usd": res["reach_cost"]["train_usd"],
                "full_usd": res["full_budget_cost"]["train_usd"],
                "final_all4": res["final_unseen_test"]["same_graph_var_k"]["same_graph_all4_k_exact_pct"],
                "final_j2_16": res["final_unseen_test"]["edge_swap_causal"]["swap_edge_j2"]["strict_paired_both_chains_16of16_pct"],
                "final_j3_16": res["final_unseen_test"]["edge_swap_causal"]["swap_edge_j3"]["strict_paired_both_chains_16of16_pct"],
            }
            _atomic_write_json(summary_path, summary)
            # Finish and archive this cell before withholding wider runs for diagnosis.
            traces = [p["health_trace"] for p in res["dev_curve"] if "health_trace" in p]
            if traces and (res["full_budget_cost"]["nan_skips"] or any(
                    h["zero_selection_districts"] or h["edge_router_w_nonfinite_steps"]
                    or h["edge_router_w_missing_steps"] == h["attempted_steps"] for h in traces)):
                raise RuntimeError(f"Review archived Pure v2 traces for {arm_tag}/{scale_tag} before expanding")

    print(f"\n[AGI RELATION SCALING BATCH COMPLETE] Saved to {args.out_dir / f'summary_seed{args.seed}.json'}", flush=True)


if __name__ == "__main__":
    main()
