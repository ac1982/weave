#!/usr/bin/env python3
"""Round-2 Diagnostics & Controllable Hop-Tracking Experiment Suite (Items 1, 2, 3).

1. `--mode audit_existing` (Item 3 — Zero-Retrain Audit on saved 3-seed matrix checkpoints):
   - Separates format shift from hop-hint reliance via:
     * `normal_hint` (`? [PTR] <HOP_k> <start> =`)
     * `deleted_hint` (`? [PTR] <start> =`)
     * `neutral_placeholder_same_len` (`? [PTR] <UNK_K> <start> =`)
     * `wrong_k_same_len` (`? [PTR] <HOP_wrong> <start> =`)
   - Reports exact `pct_pred_in_4_sinks`, `pct_pred_in_all_graph_nodes`, and `pct_pred_in_target_chain`
     across `k = 1..7` for all checkpoints (including Seed 2028 T2).

2. `--mode t4_diag` (Item 1 — `T=4` Convergence Diagnosis & Single-Factor OFAT Isolation):
   - Part 1a: Single-seed extended-budget `T=4` (`9,600` steps, WSD) under exact new protocol, recording
     `h1/h2/h3/h4` learning curves every `400` steps + resumable checkpoint + per-item predictions.
   - Part 1b: Controlled OFAT isolation between old `h3=100%` and new `h3=25.4%` (`k in {1..4}` matched
     per-`k` samples, `3` vs `4` chains, split `NODE/VAL` vs homogeneous symbols, compact `N_SYMS=40` vs `160`).

3. `--mode var_k_midnode` (Item 2 — Controllable Step-by-Step Tracking vs Sink-Finding):
   - Fixed `4`-chain, `L=5` homogeneous graph (`s_0 -> s_1 -> s_2 -> s_3 -> s_4 -> s_5`, 20 shuffled edges).
   - Queries `k in {1, 2, 3, 4}` from the SAME start `s_0` (strictly internal nodes, NEVER the chain sink `s_5`!).
   - Evaluates:
     * Same-Graph 4-Query Simultaneous Exact Match (`k=1,2,3,4` all 4 right on same graph & start);
     * Hop-`j` Edge-Swap Causal Intervention (`j=2` and `j=3`): swap destination of the `j`-th edge between
       Chain 0 and Chain 1 -> `k < j` MUST remain unchanged, `k >= j` (inclusive!) MUST switch to opposite chain!
     * Paired head-to-head: `WeaveCortex v3.3 (T=4, 5, 6)` vs `NorthDeltaProduct (L=8)` vs `ModernGPT+YaRN (L=8)`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.north_south_30m.cortex_tick_hop_matrix import (
    HOP_BASE,
    N_SYMS,
    SYM_BASE,
    TAG_PTR,
    TOK_ARROW,
    TOK_EOS,
    TOK_EQ,
    TOK_PAD,
    TOK_Q,
    TOK_SEMI,
    VOCAB_SIZE,
    _atomic_write_json,
    build_hop_eval_set,
    build_matrix_model,
    cosine_lr,
    evaluate_hop_curve,
    gen_homogeneous_ptr_episode,
    pack_sequence,
)
from weave.cortex import WeaveCortex
from weave.optim.muon_hybrid import WeaveMuonHybridOptimizer

TOK_UNK_K = 225  # Neutral unseen equal-length placeholder token for Item 3!


def wsd_lr(step: int, total_steps: int, warmup_frac: float = 0.03, decay_frac: float = 0.15, min_mult: float = 0.05) -> float:
    warm = max(1, int(total_steps * warmup_frac))
    dec = max(1, int(total_steps * decay_frac))
    if step < warm:
        return float(step + 1) / float(warm)
    if step >= total_steps - dec:
        p = float(step - (total_steps - dec)) / float(max(1, dec))
        return min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * min(1.0, p)))
    return 1.0


@torch.no_grad()
def _predict_argmax(model: nn.Module, x_np: np.ndarray, pos_np: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    n = x_np.shape[0]
    preds = np.empty((n,), dtype=np.int64)
    for s in range(0, n, 128):
        xb = torch.from_numpy(x_np[s : s + 128]).to(device)
        pb = torch.from_numpy(pos_np[s : s + 128]).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(xb)
            logits = out[0] if isinstance(out, tuple) else out
        preds[s : s + 128] = logits[torch.arange(xb.size(0), device=device), pb].argmax(dim=-1).cpu().numpy()
    return preds


# ==============================================================================
# ITEM 3: Zero-Retrain Audit on Existing Matrix Checkpoints
# ==============================================================================
def run_audit_existing(matrix_dir: Path, out_dir: Path, device: torch.device) -> None:
    ckpt_dir = matrix_dir / "ckpts"
    ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"))
    assert ckpts, f"No checkpoints found in {ckpt_dir}"

    # Pre-build deterministic eval sets for k = 1..7 with full chain metadata
    eval_by_k: Dict[int, Dict[str, Any]] = {}
    for k in range(1, 8):
        rng = np.random.default_rng(910_000 + k * 131)
        n = 512
        seq_len = 128
        xs = np.full((n, seq_len), TOK_PAD, dtype=np.int64)
        ps = np.zeros((n,), dtype=np.int64)
        tg = np.zeros((n,), dtype=np.int64)
        sinks = np.zeros((n, 4), dtype=np.int64)
        tchain = np.zeros((n, k + 1), dtype=np.int64)
        all_nd = np.zeros((n, 4 * (k + 1)), dtype=np.int64)
        for i in range(n):
            seq, ans_pos, _, chains, q_c = gen_homogeneous_ptr_episode(rng, hops=k, n_chains=4, order_mode="shuffled")
            x1, _, p1 = pack_sequence(seq, ans_pos, seq_len)
            xs[i], ps[i], tg[i] = x1, p1, chains[q_c][k]
            sinks[i] = [ch[k] for ch in chains]
            tchain[i] = chains[q_c]
            all_nd[i] = [nd for ch in chains for nd in ch]
        eval_by_k[k] = {"x": xs, "pos": ps, "target": tg, "sinks": sinks, "tchain": tchain, "all_nd": all_nd}

    # Build S6 hint-control sets for k in (2, 3, 5)
    hint_sets: Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for k in (2, 3, 5):
        rng = np.random.default_rng(920_000 + k * 97)
        n = 256
        seq_len = 128
        x_norm = np.full((n, seq_len), TOK_PAD, dtype=np.int64)
        p_norm = np.zeros((n,), dtype=np.int64)
        x_del = np.full((n, seq_len), TOK_PAD, dtype=np.int64)
        p_del = np.zeros((n,), dtype=np.int64)
        x_unk = np.full((n, seq_len), TOK_PAD, dtype=np.int64)
        p_unk = np.zeros((n,), dtype=np.int64)
        x_wrong = np.full((n, seq_len), TOK_PAD, dtype=np.int64)
        p_wrong = np.zeros((n,), dtype=np.int64)
        tg = np.zeros((n,), dtype=np.int64)
        sinks = np.zeros((n, 4), dtype=np.int64)
        wrong_k = 1 if k != 1 else 4
        if k == 2:
            wrong_k = 5
        elif k == 3:
            wrong_k = 6
        elif k == 5:
            wrong_k = 2
        for i in range(n):
            seq, ans_pos, _, chains, q_c = gen_homogeneous_ptr_episode(rng, hops=k, n_chains=4, order_mode="shuffled")
            q_idx = seq.index(TOK_Q)
            prefix = seq[:q_idx]
            st_nd, ans_nd = chains[q_c][0], chains[q_c][k]
            sinks[i] = [ch[k] for ch in chains]
            tg[i] = ans_nd

            s_norm = prefix + [TOK_Q, TAG_PTR, HOP_BASE + k, st_nd, TOK_EQ, ans_nd, TOK_EOS]
            s_del = prefix + [TOK_Q, TAG_PTR, st_nd, TOK_EQ, ans_nd, TOK_EOS]
            s_unk = prefix + [TOK_Q, TAG_PTR, TOK_UNK_K, st_nd, TOK_EQ, ans_nd, TOK_EOS]
            s_wrong = prefix + [TOK_Q, TAG_PTR, HOP_BASE + wrong_k, st_nd, TOK_EQ, ans_nd, TOK_EOS]

            x_norm[i], _, p_norm[i] = pack_sequence(s_norm, len(s_norm) - 2, seq_len)
            x_del[i], _, p_del[i] = pack_sequence(s_del, len(s_del) - 2, seq_len)
            x_unk[i], _, p_unk[i] = pack_sequence(s_unk, len(s_unk) - 2, seq_len)
            x_wrong[i], _, p_wrong[i] = pack_sequence(s_wrong, len(s_wrong) - 2, seq_len)

        hint_sets[k] = {
            "normal_hint": (x_norm, p_norm, tg, sinks),
            "deleted_hint": (x_del, p_del, tg, sinks),
            "neutral_placeholder_same_len": (x_unk, p_unk, tg, sinks),
            "wrong_k_same_len": (x_wrong, p_wrong, tg, sinks),
        }

    c_ref, c_meta, _ = build_matrix_model("cortex_T4", 2026, 10_467_337)
    target_n = int(c_meta["n_params"])
    del c_ref

    report: Dict[str, Any] = {}
    for cp in ckpts:
        blob = torch.load(cp, map_location="cpu", weights_only=False)
        arm = str(blob["arm"])
        seed = int(blob["seed"])
        key = f"{arm}_seed{seed}"
        model, _, _ = build_matrix_model(arm, seed, target_n)
        model.load_state_dict(blob["state_dict"], strict=True)
        model = model.to(device)

        sink_audit: Dict[str, Any] = {}
        for k in range(1, 8):
            sp = eval_by_k[k]
            pr = _predict_argmax(model, sp["x"], sp["pos"], device)
            acc = round(100.0 * float((pr == sp["target"]).mean()), 2)
            in_sinks = round(100.0 * float((pr[:, None] == sp["sinks"]).any(axis=1).mean()), 2)
            in_tchain = round(100.0 * float((pr[:, None] == sp["tchain"]).any(axis=1).mean()), 2)
            in_graph = round(100.0 * float((pr[:, None] == sp["all_nd"]).any(axis=1).mean()), 2)
            sink_audit[f"hop_{k}"] = {
                "acc": acc,
                "pct_pred_in_4_sinks": in_sinks,
                "pct_pred_in_target_chain": in_tchain,
                "pct_pred_in_all_graph_nodes": in_graph,
            }

        hint_audit: Dict[str, Any] = {}
        for k in (2, 3, 5):
            k_res: Dict[str, Any] = {}
            for cname, (xm, pm, tg, sk) in hint_sets[k].items():
                pr = _predict_argmax(model, xm, pm, device)
                k_res[cname] = {
                    "acc": round(100.0 * float((pr == tg).mean()), 2),
                    "pct_pred_in_4_sinks": round(100.0 * float((pr[:, None] == sk).any(axis=1).mean()), 2),
                }
            hint_audit[f"hop_{k}"] = k_res

        report[key] = {"arm": arm, "seed": seed, "sink_distribution_by_hop": sink_audit, "hint_controls": hint_audit}
        print(
            f"[AUDIT {key}] h2={sink_audit['hop_2']['acc']}% (sink={sink_audit['hop_2']['pct_pred_in_4_sinks']}%) "
            f"h3={sink_audit['hop_3']['acc']}% (sink={sink_audit['hop_3']['pct_pred_in_4_sinks']}%) | "
            f"h2 hint: norm={hint_audit['hop_2']['normal_hint']['acc']}% del={hint_audit['hop_2']['deleted_hint']['acc']}% "
            f"unk={hint_audit['hop_2']['neutral_placeholder_same_len']['acc']}% wrongK={hint_audit['hop_2']['wrong_k_same_len']['acc']}%",
            flush=True,
        )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _atomic_write_json(out_dir / "audit_item3_existing_ckpts.json", report)
    print(f"[AUDIT COMPLETE] Saved {len(report)} checkpoint audits to {out_dir / 'audit_item3_existing_ckpts.json'}", flush=True)


# ==============================================================================
# ITEM 1: `T=4` Convergence Curve (9,600 steps) + Controlled OFAT Isolation
# ==============================================================================
def _gen_custom_ptr_episode(
    rng: np.random.Generator,
    k: int,
    n_chains: int,
    n_syms: int,
    split_vocab: bool,
) -> Tuple[List[int], int]:
    if split_vocab:
        # Separate intermediate NODE pool (20..119) and terminal VAL pool (120..199)
        n_int = n_chains * k
        nodes = [SYM_BASE + int(x) for x in rng.choice(n_syms, size=n_int, replace=False)]
        vals = [SYM_BASE + 100 + int(x) for x in rng.choice(min(60, n_syms), size=n_chains, replace=False)]
        chains = []
        ptr = 0
        for c in range(n_chains):
            ch = nodes[ptr : ptr + k] + [vals[c]]
            ptr += k
            chains.append(ch)
    else:
        need = n_chains * (k + 1)
        picked = [SYM_BASE + int(x) for x in rng.choice(n_syms, size=need, replace=False)]
        chains = [picked[c * (k + 1) : (c + 1) * (k + 1)] for c in range(n_chains)]

    edges = [(ch[h], ch[h + 1]) for ch in chains for h in range(k)]
    seq = [TAG_PTR]
    for e_i in rng.permutation(len(edges)):
        u, v = edges[int(e_i)]
        seq.extend([u, TOK_ARROW, v, TOK_SEMI])
    q_c = int(rng.integers(0, n_chains))
    seq.extend([TOK_Q, TAG_PTR, HOP_BASE + k, chains[q_c][0], TOK_EQ, chains[q_c][k], TOK_EOS])
    return seq, len(seq) - 2


def run_t4_diag(out_dir: Path, device: torch.device, seed: int = 2026) -> None:
    c_ref, c_meta, _ = build_matrix_model("cortex_T4", seed, 10_467_337)
    target_n = int(c_meta["n_params"])
    del c_ref

    seq_len = 128
    bsz = 64

    def _run_one_t4_config(
        tag: str,
        steps: int,
        k_max: int,
        n_chains: int,
        n_syms: int,
        split_vocab: bool,
        use_wsd: bool,
        eval_every: int,
        save_resumable: bool = False,
    ) -> Dict[str, Any]:
        rng_tr = np.random.default_rng(seed * 1000 + abs(hash(tag)) % 997)
        tx = np.full((steps, bsz, seq_len), TOK_PAD, dtype=np.int64)
        ty = np.full((steps, bsz, seq_len), TOK_PAD, dtype=np.int64)
        tm = np.zeros((steps, bsz, seq_len), dtype=np.float32)
        for st in range(steps):
            for b in range(bsz):
                k_pick = int(rng_tr.integers(1, k_max + 1))
                seq, ans_pos = _gen_custom_ptr_episode(rng_tr, k_pick, n_chains, n_syms, split_vocab)
                x1, y1, p1 = pack_sequence(seq, ans_pos, seq_len)
                tx[st, b], ty[st, b], tm[st, b, p1] = x1, y1, 1.0

        # Build matching eval sets for k=1..4
        ev_sets: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for k_ev in range(1, 5):
            erng = np.random.default_rng(880_000 + k_ev * 131)
            xs = np.full((256, seq_len), TOK_PAD, dtype=np.int64)
            ps = np.zeros((256,), dtype=np.int64)
            tg = np.zeros((256,), dtype=np.int64)
            for i in range(256):
                seq, ans_pos = _gen_custom_ptr_episode(erng, k_ev, n_chains, n_syms, split_vocab)
                x1, y1, p1 = pack_sequence(seq, ans_pos, seq_len)
                xs[i], ps[i], tg[i] = x1, p1, y1[p1]
            ev_sets[k_ev] = (xs, ps, tg)

        model, meta, _ = build_matrix_model("cortex_T4", seed, target_n)
        model = model.to(device)
        assert isinstance(model, WeaveCortex)
        opt = WeaveMuonHybridOptimizer(model, muon_lr=0.012, adamw_lr=0.0012, weight_decay=0.01, edge_router_wd=0.1)
        hebb_every = max(50, steps // 16)
        wm_locked = False
        curve: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        loss_ema = 0.0
        skips = 0

        print(f"\n=== [T4-DIAG] {tag} (steps={steps}, k=1..{k_max}, chains={n_chains}, syms={n_syms}, split={split_vocab}, wsd={use_wsd}) ===", flush=True)
        for step in range(steps):
            model.train()
            progress = float(step) / float(steps)
            lr_m = wsd_lr(step, steps) if use_wsd else cosine_lr(step, steps)
            opt.zero_grad(set_to_none=True)
            xb = torch.from_numpy(tx[step]).to(device, non_blocking=True)
            yb = torch.from_numpy(ty[step]).to(device, non_blocking=True)
            mb = torch.from_numpy(tm[step]).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(
                    xb, targets=yb, loss_mask=mb, forced_max_ticks=None,
                    accumulate_hebbian_growth=(progress <= 0.30 and (step % 4 == 0)),
                    accumulate_wm_plasticity=(progress <= 0.30 and (step % 4 == 0)),
                    include_topdown_aux=True,
                )
                bwd = out[0] if device.type == "cuda" else out[1]
                ce_v = float(out[1].detach().item())
            bwd.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if math.isfinite(ce_v) and math.isfinite(float(gn)):
                opt.step(lr_scale=lr_m)
                model.step_homeostatic_districts_(sync_ddp=False)
                if progress <= 0.30 and (step + 1) % hebb_every == 0:
                    model.grow_territories_hebbian_(adamw_opt=opt.adamw)
                    model.step_white_matter_plasticity_(adamw_opt=opt.adamw)
                elif (not wm_locked) and progress > 0.30:
                    model.lock_white_matter_myelination_()
                    wm_locked = True
            else:
                skips += 1
                opt.zero_grad()
                model.reset_staged_homeo_accumulators_()

            loss_ema = ce_v if step == 0 else (0.95 * loss_ema + 0.05 * ce_v)
            if (step + 1) % eval_every == 0 or step == steps - 1:
                pt = {"step": step + 1, "ema": round(loss_ema, 4), "lr_m": round(lr_m, 4), "el_s": round(time.perf_counter() - t0, 1)}
                for k_ev in range(1, 5):
                    xm, pm, tg = ev_sets[k_ev]
                    pr = _predict_argmax(model, xm, pm, device)
                    pt[f"h{k_ev}"] = round(100.0 * float((pr == tg).mean()), 2)
                curve.append(pt)
                print(f"  [{tag}] step {step+1:4d}/{steps} ema={loss_ema:.4f} h1={pt['h1']:5.1f} h2={pt['h2']:5.1f} h3={pt['h3']:5.1f} h4={pt['h4']:5.1f}", flush=True)

        per_item_preds: Optional[Dict[str, Any]] = None
        if save_resumable:
            ck_p = out_dir / f"ckpt_{tag}_seed{seed}.pt"
            torch.save({
                "tag": tag, "seed": seed, "steps": steps,
                "model_state_dict": model.state_dict(),
                "adamw_state_dict": opt.adamw.state_dict(),
            }, ck_p)
            per_item_preds = {}
            for k_ev in (2, 3, 4):
                xm, pm, tg = ev_sets[k_ev]
                pr = _predict_argmax(model, xm, pm, device)
                per_item_preds[f"h{k_ev}"] = {"target": tg.tolist(), "pred": pr.tolist()}

        res = {
            "tag": tag,
            "steps": steps,
            "effective_queries_per_k": int(round(steps * bsz / float(k_max))),
            "k_max": k_max,
            "n_chains": n_chains,
            "n_syms": n_syms,
            "split_vocab": split_vocab,
            "schedule": "wsd" if use_wsd else "cosine",
            "train_elapsed_s": round(time.perf_counter() - t0, 2),
            "nan_skips": skips,
            "learning_curve": curve,
            "final": curve[-1],
        }
        if per_item_preds is not None:
            _atomic_write_json(out_dir / f"preds_{tag}_seed{seed}.json", per_item_preds)
        del model, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return res

    out_all: Dict[str, Any] = {}
    # 1a. Extended budget `T=4` (9,600 steps WSD) under exact new protocol (`k=1..7, 4 chains, 160 homo syms`)
    out_all["t4_new_protocol_9600_wsd"] = _run_one_t4_config(
        "t4_new_protocol_9600_wsd", steps=9600, k_max=7, n_chains=4, n_syms=160, split_vocab=False, use_wsd=True, eval_every=400, save_resumable=True
    )
    _atomic_write_json(out_dir / f"item1_t4_diag_seed{seed}.json", out_all)

    # 1b. Single-factor OFAT isolation controlling effective queries/k (~21,950 queries/k vs 38,400 queries/k)
    ofat_specs = [
        ("ofat_k1to4_matched_per_k", 1372, 4, 4, 160, False, False),   # same ~21,952 queries/k, removes unsolvable k=5..7!
        ("ofat_k1to4_matched_steps", 2400, 4, 4, 160, False, False),   # same 2,400 total steps, k=1..4
        ("ofat_3chains_only",        2400, 7, 3, 160, False, False),   # only changes n_chains 4 -> 3
        ("ofat_split_vocab_only",    2400, 7, 4, 36,  True,  False),   # only changes to split NODE(36)+VAL(36)
        ("ofat_compact_homo_40",     2400, 7, 4, 40,  False, False),   # only changes N_SYMS 160 -> 40 (still homogeneous!)
    ]
    for tag, st, km, nc, ns, spv, wsd in ofat_specs:
        out_all[tag] = _run_one_t4_config(tag, st, km, nc, ns, spv, wsd, eval_every=600, save_resumable=False)
        _atomic_write_json(out_dir / f"item1_t4_diag_seed{seed}.json", out_all)

    print(f"[ITEM 1 COMPLETE] Saved to {out_dir / f'item1_t4_diag_seed{seed}.json'}", flush=True)


# ==============================================================================
# ITEM 2: Controllable Step-by-Step Tracking (`4` chains `L=5`, varying `k=1..4` + Hop-`j` Edge Swap)
# ==============================================================================
def gen_fixed_len5_var_k_graph(rng: np.random.Generator, n_syms: int = 48) -> Tuple[List[List[int]], List[Tuple[int, int]]]:
    """Generates `4` disjoint chains of fixed length `L=5` (`s_0->s_1->s_2->s_3->s_4->s_5`, 24 homogeneous symbols, 20 edges)."""
    picked = [SYM_BASE + int(x) for x in rng.choice(n_syms, size=4 * 6, replace=False)]
    chains = [picked[c * 6 : (c + 1) * 6] for c in range(4)]
    edges = [(ch[h], ch[h + 1]) for ch in chains for h in range(5)]
    return chains, edges


def run_var_k_midnode(out_dir: Path, device: torch.device, seed: int = 2026, steps: int = 4000) -> None:
    """Trains & compares Cortex v3.3 (`T=4, 5, 6`) vs `NorthDeltaProduct L=8` vs `ModernGPT L=8` on
    fixed `4`-chain `L=5` graphs queried at variable internal hop `k in {1, 2, 3, 4}`."""
    seq_len = 128
    bsz = 64
    n_syms = 48  # Homogeneous single symbol pool (zero sink-vocabulary shortcut; 24/48 symbols per graph)

    rng_tr = np.random.default_rng(seed * 77 + 13)
    tx = np.full((steps, bsz, seq_len), TOK_PAD, dtype=np.int64)
    ty = np.full((steps, bsz, seq_len), TOK_PAD, dtype=np.int64)
    tm = np.zeros((steps, bsz, seq_len), dtype=np.float32)
    for st in range(steps):
        for b in range(bsz):
            chains, edges = gen_fixed_len5_var_k_graph(rng_tr, n_syms=n_syms)
            seq = [TAG_PTR]
            for e_i in rng_tr.permutation(len(edges)):
                u, v = edges[int(e_i)]
                seq.extend([u, TOK_ARROW, v, TOK_SEMI])
            q_c = int(rng_tr.integers(0, 4))
            k_q = int(rng_tr.integers(1, 5))  # strictly internal nodes k in {1, 2, 3, 4} (NEVER sink s_5!)
            seq.extend([TOK_Q, TAG_PTR, HOP_BASE + k_q, chains[q_c][0], TOK_EQ, chains[q_c][k_q], TOK_EOS])
            x1, y1, p1 = pack_sequence(seq, len(seq) - 2, seq_len)
            tx[st, b], ty[st, b], tm[st, b, p1] = x1, y1, 1.0

    # Pre-generate 256 unseen test graphs for:
    # (A) Same-graph 4-query (k=1,2,3,4) simultaneous exact match from same start s_0
    # (B) Hop-j edge-swap causal intervention (j=2 and j=3): swap destination of j-th edge between Chain 0 & Chain 1!
    erng = np.random.default_rng(seed + 444_000)
    n_ev = 256
    ev_graphs = [gen_fixed_len5_var_k_graph(erng, n_syms=n_syms) for _ in range(n_ev)]
    ev_perms = [erng.permutation(20) for _ in range(n_ev)]

    def _eval_var_k_suite(model: nn.Module) -> Dict[str, Any]:
        # (A) Same-graph 4-query (k=1,2,3,4) on Chain 0 start `c0[0]`
        x_a = np.full((n_ev * 4, seq_len), TOK_PAD, dtype=np.int64)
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
                x1, _, p1 = pack_sequence(seq, len(seq) - 2, seq_len)
                x_a[row], p_a[row], t_a[row], sinks_a[row] = x1, p1, chains[0][k_val], sk

        pr_a = _predict_argmax(model, x_a, p_a, device)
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

        # (B) Hop-j edge-swap causal intervention (`j = 2` and `j = 3`)
        # Edge `j` (1-indexed) connects `ch[j-1] -> ch[j]`. Swapping destinations between Chain 0 and Chain 1:
        #   edge `(c0[j-1] -> c1[j])` and `(c1[j-1] -> c0[j])`
        # For Chain 0 (`c0[0]`): `k < j` MUST stay `c0[k]`; `k >= j` (inclusive!) MUST switch to `c1[k]`!
        # Symmetrically for Chain 1 (`c1[0]`): `k < j` MUST stay `c1[k]`; `k >= j` MUST switch to `c0[k]`!
        swap_report: Dict[str, Any] = {}
        for j_edge in (2, 3):
            # 16 rows per graph: [orig_c0(k=1..4), orig_c1(k=1..4), swap_c0(k=1..4), swap_c1(k=1..4)]
            x_b = np.full((n_ev * 16, seq_len), TOK_PAD, dtype=np.int64)
            p_b = np.zeros((n_ev * 16,), dtype=np.int64)
            t_b = np.zeros((n_ev * 16,), dtype=np.int64)
            for i in range(n_ev):
                chains, edges_orig = ev_graphs[i]
                perm = ev_perms[i]
                edges_swap = list(edges_orig)
                idx0 = 0 * 5 + (j_edge - 1)
                idx1 = 1 * 5 + (j_edge - 1)
                edges_swap[idx0] = (chains[0][j_edge - 1], chains[1][j_edge])
                edges_swap[idx1] = (chains[1][j_edge - 1], chains[0][j_edge])

                pref_orig = [TAG_PTR]
                pref_swap = [TAG_PTR]
                for e_i in perm:
                    u0, v0 = edges_orig[int(e_i)]
                    u1, v1 = edges_swap[int(e_i)]
                    pref_orig.extend([u0, TOK_ARROW, v0, TOK_SEMI])
                    pref_swap.extend([u1, TOK_ARROW, v1, TOK_SEMI])

                base_row = i * 16
                # orig c0 & c1
                for c_q in (0, 1):
                    for k_idx, k_val in enumerate((1, 2, 3, 4)):
                        r = base_row + c_q * 4 + k_idx
                        ans = chains[c_q][k_val]
                        seq = list(pref_orig) + [TOK_Q, TAG_PTR, HOP_BASE + k_val, chains[c_q][0], TOK_EQ, ans, TOK_EOS]
                        x1, _, p1 = pack_sequence(seq, len(seq) - 2, seq_len)
                        x_b[r], p_b[r], t_b[r] = x1, p1, ans
                # swap c0 & c1
                for c_q in (0, 1):
                    other_c = 1 - c_q
                    for k_idx, k_val in enumerate((1, 2, 3, 4)):
                        r = base_row + 8 + c_q * 4 + k_idx
                        ans = chains[c_q][k_val] if k_val < j_edge else chains[other_c][k_val]
                        seq = list(pref_swap) + [TOK_Q, TAG_PTR, HOP_BASE + k_val, chains[c_q][0], TOK_EQ, ans, TOK_EOS]
                        x1, _, p1 = pack_sequence(seq, len(seq) - 2, seq_len)
                        x_b[r], p_b[r], t_b[r] = x1, p1, ans

            pr_b = (_predict_argmax(model, x_b, p_b, device) == t_b).reshape(n_ev, 4, 4)  # [N, 4_groups(orig0,orig1,swap0,swap1), 4_k]
            orig_ok = pr_b[:, 0:2, :]  # [N, 2, 4]
            swap_ok = pr_b[:, 2:4, :]  # [N, 2, 4]
            lt_mask = [k_val < j_edge for k_val in (1, 2, 3, 4)]
            ge_mask = [k_val >= j_edge for k_val in (1, 2, 3, 4)]
            # Paired per chain: all 4 orig right AND all 4 swap (k<j unchanged & k>=j switched) right!
            paired_chain_pass = (orig_ok.all(axis=-1) & swap_ok.all(axis=-1))  # [N, 2]
            swap_report[f"swap_edge_j{j_edge}"] = {
                "orig_all_k_acc": round(100.0 * float(orig_ok.mean()), 2),
                "post_swap_k_lt_j_unchanged_acc": round(100.0 * float(swap_ok[:, :, lt_mask].mean()), 2),
                "post_swap_k_ge_j_switched_acc": round(100.0 * float(swap_ok[:, :, ge_mask].mean()), 2),
                "strict_paired_orig4_and_swap4_pass_pct": round(100.0 * float(paired_chain_pass.mean()), 2),
                "strict_paired_both_chains_16of16_pct": round(100.0 * float(paired_chain_pass.all(axis=-1).mean()), 2),
            }
        return {"same_graph_var_k": res_a, "edge_swap_causal": swap_report}

    c_ref, c_meta, _ = build_matrix_model("cortex_T4", seed, 10_467_337)
    target_n = int(c_meta["n_params"])
    del c_ref

    arms = ("cortex_T4", "cortex_T5", "cortex_T6", "north_dp_L8", "moderngpt_L8_isostep")
    results: Dict[str, Any] = {}
    for arm in arms:
        model, meta, _ = build_matrix_model(arm, seed, target_n)
        model = model.to(device)
        is_cortex = isinstance(model, WeaveCortex)
        opt = WeaveMuonHybridOptimizer(model, muon_lr=0.012, adamw_lr=0.0012, weight_decay=0.01, edge_router_wd=0.1)
        hebb_every = max(50, steps // 16)
        wm_locked = False
        t0 = time.perf_counter()
        loss_ema = 0.0
        skips = 0
        print(f"\n=== [ITEM 2 VAR-K MIDNODE] {arm} ({meta['n_params']:,} params, {steps} steps) ===", flush=True)

        model.train()
        for step in range(steps):
            progress = float(step) / float(steps)
            lr_m = wsd_lr(step, steps)
            opt.zero_grad(set_to_none=True)
            xb = torch.from_numpy(tx[step]).to(device, non_blocking=True)
            yb = torch.from_numpy(ty[step]).to(device, non_blocking=True)
            mb = torch.from_numpy(tm[step]).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if is_cortex:
                    out = model(
                        xb, targets=yb, loss_mask=mb, forced_max_ticks=None,
                        accumulate_hebbian_growth=(progress <= 0.30 and (step % 4 == 0)),
                        accumulate_wm_plasticity=(progress <= 0.30 and (step % 4 == 0)),
                        include_topdown_aux=True,
                    )
                    bwd = out[0] if device.type == "cuda" else out[1]
                    ce_v = float(out[1].detach().item())
                else:
                    out = model(xb, targets=yb, loss_mask=mb)
                    bwd = out[1] if isinstance(out, tuple) else out
                    ce_v = float(bwd.detach().item())
            bwd.backward()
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
                skips += 1
                opt.zero_grad()
                if is_cortex:
                    model.reset_staged_homeo_accumulators_()
            loss_ema = ce_v if step == 0 else (0.95 * loss_ema + 0.05 * ce_v)
            if (step + 1) % 1000 == 0 or step == 0:
                print(f"  [{arm}] step {step+1:4d}/{steps} ema={loss_ema:.4f} el={time.perf_counter()-t0:.1f}s", flush=True)

        ev = _eval_var_k_suite(model)
        results[arm] = {
            "meta": meta,
            "train_elapsed_s": round(time.perf_counter() - t0, 2),
            "final_ema": round(loss_ema, 4),
            "nan_skips": skips,
            **ev,
        }
        _atomic_write_json(out_dir / f"item2_var_k_midnode_seed{seed}.json", results)
        sg = ev["same_graph_var_k"]
        j2 = ev["edge_swap_causal"]["swap_edge_j2"]
        j3 = ev["edge_swap_causal"]["swap_edge_j3"]
        print(
            f"  [{arm} DONE] k1..4=({sg['k1_acc']},{sg['k2_acc']},{sg['k3_acc']},{sg['k4_acc']}) "
            f"All4={sg['same_graph_all4_k_exact_pct']}% sink_err={sg['pct_pred_wrongly_hitting_chain_sinks']}% | "
            f"j2_swap(lt={j2['post_swap_k_lt_j_unchanged_acc']}%, ge={j2['post_swap_k_ge_j_switched_acc']}%, pair={j2['strict_paired_orig4_and_swap4_pass_pct']}%) | "
            f"j3_swap(lt={j3['post_swap_k_lt_j_unchanged_acc']}%, ge={j3['post_swap_k_ge_j_switched_acc']}%, pair={j3['strict_paired_orig4_and_swap4_pass_pct']}%)",
            flush=True,
        )
        del model, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"[ITEM 2 COMPLETE] Saved to {out_dir / f'item2_var_k_midnode_seed{seed}.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, required=True, choices=["audit_existing", "t4_diag", "var_k_midnode"])
    ap.add_argument("--matrix-dir", type=Path, default=ROOT / "results/north_south_30m/tick_hop_matrix")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/north_south_30m/tick_hop_matrix/round2_diag")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--steps", type=int, default=4000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "audit_existing":
        run_audit_existing(args.matrix_dir, args.out_dir, device)
    elif args.mode == "t4_diag":
        run_t4_diag(args.out_dir, device, seed=args.seed)
    elif args.mode == "var_k_midnode":
        run_var_k_midnode(args.out_dir, device, seed=args.seed, steps=args.steps)


if __name__ == "__main__":
    main()
