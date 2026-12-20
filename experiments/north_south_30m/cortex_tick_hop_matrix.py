#!/usr/bin/env python3
"""Cortical Evolution Time (`T`) vs Relational Composition Depth (`k`) Matrix & Adversarial Audit.

Executes the unified multi-seed experiment testing whether internal cortical evolution time `T`
in headless `WeaveCortex v3.3` governs relational composition depth `k` predictably and intervenably:

1. **Primary `T x Hop` Matrix (`k in {1..7}`, unified training range, fixed `n_chains=4`, homogeneous symbols)**:
   - South-Face Pure-Blood `WeaveCortex v3.3` (`10.47M` params, `V=288`, zero `5%` tail-tick noise):
     `T in {2, 3, 4, 5, 6, 8}`
   - North-Face Iso-Param & Iso-Compute Controls:
     `moderngpt_L8_isostep`, `moderngpt_L8_isocompute` (`4x` steps),
     `north_dp_L4`, `north_dp_L8`, `north_dp_L8_isocompute` (`2x` steps)

2. **Per-Tick Intermediate Node Readout & Causal Tick Intervention (`forced_max_ticks = 1..8`)**:
   - Directly observes which intermediate node `[u_0, u_1, ..., u_k]` along the chain holds peak
     physical cortical territory potential at every internal tick `tau = 1 .. T` (zero linear probe!).
   - Intervenes on frozen `WeaveCortex` weights at test time (`tau != T_train`) to test causal control.

3. **Astra's 8 Zero-Retrain Adversarial Invariance & Counterfactual Stress Tests (frozen weights)**:
   - S1 `perm_100x`            : Same graph shuffled 100 times (mean acc & 100/100 exact invariance)
   - S2 `strict_forward`       : Edges sorted in strict forward topological order
   - S3 `strict_reverse`       : Edges sorted in strict reverse topological order (100% anti-causal)
   - S4 `hetero_2_3_5`         : Heterogeneous chain lengths (2, 3, 5 hops in same graph)
   - S5 `distractor_5_total_6` : Increase distractor chains from 3 to 5 (6 chains total)
   - S6 `drop_hop_hint`        : Delete hop-count hint token from query (`? [PTR] <start> =`)
   - S7 `mid_edge_swap`        : Swap ONLY 1 middle edge between 2 chains; require BOTH answers to flip!
   - S8 `same_graph_all_starts`: Same graph prefix, query all 4 chain starts; require 4/4 all-correct!

4. **Shortcut-Free Automorphic 3-Track `S_3`-Bijection Graph Reachability Re-Test (`--run-reach-fix`)**:
   - Eliminates the in-degree shortcut (`in_deg(t)==1` and `out_deg(t)==0` identically for 100% of YES & NO),
     with automated degree-classifier sanity audit asserting ~50% chance baseline.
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.north_south_30m.north_deltaproduct import (
    NorthDeltaProductLM,
    solve_north_deltaproduct_config,
)
from experiments.train_184m_gpt_yarn_ddp import ModernGPTYaRN, ModernGPTYaRNConfig
from weave.cortex import WeaveCortex, WeaveCortexConfig
from weave.optim.muon_hybrid import WeaveMuonHybridOptimizer
from weave.recipe import compute_unified_gpt_yarn_recipe, compute_unified_weave_recipe

# ==============================================================================
# 1. Homogeneous Atomic Vocabulary (`V = 288`, zero separate answer-symbol space!)
# ==============================================================================
VOCAB_SIZE = 288
TOK_EOS = 0
TOK_PAD = 1
TAG_PTR = 2
TAG_RCH = 5
TOK_Q = 6
TOK_EQ = 7
TOK_SEMI = 8
TOK_ARROW = 9
TOK_NO = 13
TOK_YES = 14

# Single unified symbol space for ALL start, intermediate, and terminal nodes (eliminates symbol-class shortcut!)
SYM_BASE = 20
N_SYMS = 160       # 20..179
HOP_BASE = 200     # 200..219 (hop integer hint tokens 1..15)

MATRIX_ARMS = (
    "cortex_T2",
    "cortex_T3",
    "cortex_T4",
    "cortex_T5",
    "cortex_T6",
    "cortex_T8",
    "moderngpt_L8_isostep",
    "moderngpt_L8_isocompute",
    "north_dp_L4",
    "north_dp_L8",
    "north_dp_L8_isocompute",
)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# ==============================================================================
# 2. Unified Homogeneous Pointer-Chasing & 8 Adversarial Stress Generators
# ==============================================================================
def gen_homogeneous_ptr_episode(
    rng: np.random.Generator,
    hops: Optional[int] = None,
    n_chains: int = 4,
    order_mode: str = "shuffled",  # "shuffled" | "forward" | "reverse"
    include_hop_hint: bool = True,
) -> Tuple[List[int], int, int, List[List[int]], int]:
    """Generates `n_chains` disjoint chains of length `k in {1..7}` over ONE homogeneous symbol pool.

    Returns `(seq, ans_pos, k, chains_nodes, q_chain_idx)` where `chains_nodes[c]` has length `k + 1`
    (`[s_{c,0}, s_{c,1}, ..., s_{c,k}]`).
    """
    k = int(rng.integers(1, 8)) if hops is None else int(hops)
    need = n_chains * (k + 1)
    picked = [SYM_BASE + int(x) for x in rng.choice(N_SYMS, size=need, replace=False)]

    chains: List[List[int]] = []
    edges_by_depth: List[List[Tuple[int, int]]] = [[] for _ in range(k)]
    ptr = 0
    for _ in range(n_chains):
        c_nodes = picked[ptr : ptr + k + 1]
        ptr += k + 1
        chains.append(c_nodes)
        for h_i in range(k):
            edges_by_depth[h_i].append((c_nodes[h_i], c_nodes[h_i + 1]))

    edges: List[Tuple[int, int]] = []
    if order_mode == "shuffled":
        flat = [e for layer in edges_by_depth for e in layer]
        for idx in rng.permutation(len(flat)):
            edges.append(flat[int(idx)])
    elif order_mode == "forward":
        for layer in edges_by_depth:
            for idx in rng.permutation(len(layer)):
                edges.append(layer[int(idx)])
    elif order_mode == "reverse":
        for layer in reversed(edges_by_depth):
            for idx in rng.permutation(len(layer)):
                edges.append(layer[int(idx)])
    else:
        raise ValueError(f"Unknown order_mode={order_mode}")

    seq: List[int] = [TAG_PTR]
    for u, v in edges:
        seq.extend([u, TOK_ARROW, v, TOK_SEMI])

    q_c = int(rng.integers(0, n_chains))
    s_start = chains[q_c][0]
    s_ans = chains[q_c][k]
    if include_hop_hint:
        seq.extend([TOK_Q, TAG_PTR, HOP_BASE + k, s_start, TOK_EQ, s_ans, TOK_EOS])
    else:
        seq.extend([TOK_Q, TAG_PTR, s_start, TOK_EQ, s_ans, TOK_EOS])
    return seq, len(seq) - 2, k, chains, q_c


def pack_sequence(seq: Sequence[int], ans_pos: int, seq_len: int) -> Tuple[np.ndarray, np.ndarray, int]:
    span = seq_len + 1
    assert len(seq) <= span, f"Episode len {len(seq)} exceeds span {span}"
    toks = np.full((span,), TOK_PAD, dtype=np.int64)
    toks[: len(seq)] = np.asarray(seq, dtype=np.int64)
    return toks[:-1], toks[1:], ans_pos - 1


def build_training_batches(steps: int, batch_size: int, seq_len: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unified `k in {1..7}` training stream (`n_chains=4`, strict `{0,1}` answer-only `loss_mask`)."""
    rng = np.random.default_rng(seed)
    tx = np.full((steps, batch_size, seq_len), TOK_PAD, dtype=np.int64)
    ty = np.full((steps, batch_size, seq_len), TOK_PAD, dtype=np.int64)
    tm = np.zeros((steps, batch_size, seq_len), dtype=np.float32)

    for st in range(steps):
        for b in range(batch_size):
            # Single clean episode per row (or 2 short ones if k<=2, keeping distribution strictly uniform over k=1..7!)
            k_pick = int(rng.integers(1, 8))
            seq, ans_pos, _, _, _ = gen_homogeneous_ptr_episode(rng, hops=k_pick, n_chains=4, order_mode="shuffled")
            x1, y1, p1 = pack_sequence(seq, ans_pos, seq_len)
            tx[st, b] = x1
            ty[st, b] = y1
            tm[st, b, p1] = 1.0
    return tx, ty, tm


def build_hop_eval_set(
    hops: int,
    n_episodes: int,
    seq_len: int,
    seed: int,
    n_chains: int = 4,
    order_mode: str = "shuffled",
    include_hop_hint: bool = True,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    xs = np.full((n_episodes, seq_len), TOK_PAD, dtype=np.int64)
    ys = np.full((n_episodes, seq_len), TOK_PAD, dtype=np.int64)
    ps = np.zeros((n_episodes,), dtype=np.int64)
    target_chains: List[List[int]] = []
    all_ep_nodes: List[List[int]] = []

    for i in range(n_episodes):
        seq, ans_pos, _, chains, q_c = gen_homogeneous_ptr_episode(
            rng, hops=hops, n_chains=n_chains, order_mode=order_mode, include_hop_hint=include_hop_hint
        )
        x1, y1, p1 = pack_sequence(seq, ans_pos, seq_len)
        xs[i] = x1
        ys[i] = y1
        ps[i] = p1
        target_chains.append(chains[q_c])
        all_ep_nodes.append([nd for ch in chains for nd in ch])

    return {
        "x": torch.from_numpy(xs),
        "y": torch.from_numpy(ys),
        "pos": torch.from_numpy(ps),
        "target_chains": torch.tensor(target_chains, dtype=torch.long),  # [N, hops + 1]
        "all_nodes": torch.tensor(all_ep_nodes, dtype=torch.long),       # [N, n_chains * (hops + 1)]
        "hops": hops,
    }


# ==============================================================================
# 3. Astra's 8 Zero-Retrain Adversarial Stress Test Builders
# ==============================================================================
def run_astra_8_stress_tests(
    model: nn.Module,
    device: torch.device,
    eval_hop: int = 3,
    seq_len: int = 192,
    seed: int = 777_000,
) -> Dict[str, Any]:
    """Runs all 8 zero-retrain adversarial invariance & counterfactual tests at `eval_hop` (default 3-hop)."""
    model.eval()
    k = int(eval_hop)

    def _predict_batch(x_np: np.ndarray, pos_np: np.ndarray) -> np.ndarray:
        n = x_np.shape[0]
        preds = np.empty((n,), dtype=np.int64)
        for s in range(0, n, 128):
            xb = torch.from_numpy(x_np[s : s + 128]).to(device)
            pb = torch.from_numpy(pos_np[s : s + 128]).to(device)
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(xb)
                logits = out[0] if isinstance(out, tuple) else out
            q_l = logits[torch.arange(xb.size(0), device=device), pb]
            preds[s : s + 128] = q_l.argmax(dim=-1).cpu().numpy()
        return preds

    # S1: Same problem shuffled 100 times (`64` base graphs x `100` random edge shuffles = `6,400` trials)
    rng1 = np.random.default_rng(seed + 1)
    n_base = 64
    n_shuf = 100
    x_s1 = np.full((n_base * n_shuf, seq_len), TOK_PAD, dtype=np.int64)
    p_s1 = np.zeros((n_base * n_shuf,), dtype=np.int64)
    t_s1 = np.zeros((n_base * n_shuf,), dtype=np.int64)
    for g_i in range(n_base):
        picked = [SYM_BASE + int(x) for x in rng1.choice(N_SYMS, size=4 * (k + 1), replace=False)]
        chains = [picked[c * (k + 1) : (c + 1) * (k + 1)] for c in range(4)]
        base_edges = [(ch[h], ch[h + 1]) for ch in chains for h in range(k)]
        q_c = int(rng1.integers(0, 4))
        s_start, s_ans = chains[q_c][0], chains[q_c][k]
        for r_i in range(n_shuf):
            idx = g_i * n_shuf + r_i
            seq = [TAG_PTR]
            for e_i in rng1.permutation(len(base_edges)):
                u, v = base_edges[int(e_i)]
                seq.extend([u, TOK_ARROW, v, TOK_SEMI])
            seq.extend([TOK_Q, TAG_PTR, HOP_BASE + k, s_start, TOK_EQ, s_ans, TOK_EOS])
            x1, _, p1 = pack_sequence(seq, len(seq) - 2, seq_len)
            x_s1[idx], p_s1[idx], t_s1[idx] = x1, p1, s_ans
    pr_s1 = _predict_batch(x_s1, p_s1)
    corr_s1 = (pr_s1 == t_s1).reshape(n_base, n_shuf)
    s1_mean_acc = round(100.0 * float(corr_s1.mean()), 2)
    s1_all100_rate = round(100.0 * float((corr_s1.sum(axis=1) == n_shuf).mean()), 2)
    s1_ge95_rate = round(100.0 * float((corr_s1.sum(axis=1) >= 95).mean()), 2)

    # S2 & S3: Strict Forward Order vs Strict Reverse Order (256 episodes each)
    sp_fwd = build_hop_eval_set(k, 256, seq_len, seed + 2, n_chains=4, order_mode="forward")
    pr_fwd = _predict_batch(sp_fwd["x"].numpy(), sp_fwd["pos"].numpy())
    tg_fwd = sp_fwd["y"].numpy()[np.arange(256), sp_fwd["pos"].numpy()]
    s2_fwd_acc = round(100.0 * float((pr_fwd == tg_fwd).mean()), 2)

    sp_rev = build_hop_eval_set(k, 256, seq_len, seed + 3, n_chains=4, order_mode="reverse")
    pr_rev = _predict_batch(sp_rev["x"].numpy(), sp_rev["pos"].numpy())
    tg_rev = sp_rev["y"].numpy()[np.arange(256), sp_rev["pos"].numpy()]
    s3_rev_acc = round(100.0 * float((pr_rev == tg_rev).mean()), 2)

    # S4: Heterogeneous chain lengths [2, 3, 5, (k)] in the SAME graph (256 episodes, querying the k-hop chain!)
    rng4 = np.random.default_rng(seed + 4)
    x_s4 = np.full((256, seq_len), TOK_PAD, dtype=np.int64)
    p_s4 = np.zeros((256,), dtype=np.int64)
    t_s4 = np.zeros((256,), dtype=np.int64)
    other_lens = [2, 3, 5]
    if k in other_lens:
        other_lens.remove(k)
        other_lens.append(4)
    lens_4 = [k] + other_lens  # 4 unequal/hetero chains!
    tot_nodes_4 = sum(L_c + 1 for L_c in lens_4)
    for i in range(256):
        picked = [SYM_BASE + int(x) for x in rng4.choice(N_SYMS, size=tot_nodes_4, replace=False)]
        ptr = 0
        chains4 = []
        edges4 = []
        for L_c in lens_4:
            ch = picked[ptr : ptr + L_c + 1]
            ptr += L_c + 1
            chains4.append(ch)
            for h_i in range(L_c):
                edges4.append((ch[h_i], ch[h_i + 1]))
        seq = [TAG_PTR]
        for e_i in rng4.permutation(len(edges4)):
            u, v = edges4[int(e_i)]
            seq.extend([u, TOK_ARROW, v, TOK_SEMI])
        # Chain 0 has length `k`
        s_start, s_ans = chains4[0][0], chains4[0][k]
        seq.extend([TOK_Q, TAG_PTR, HOP_BASE + k, s_start, TOK_EQ, s_ans, TOK_EOS])
        x1, _, p1 = pack_sequence(seq, len(seq) - 2, seq_len)
        x_s4[i], p_s4[i], t_s4[i] = x1, p1, s_ans
    s4_hetero_acc = round(100.0 * float((_predict_batch(x_s4, p_s4) == t_s4).mean()), 2)

    # S5: Increase distractor chains to 5 (`n_chains = 6` total, never seen during `n_chains = 4` training!)
    sp_d5 = build_hop_eval_set(k, 256, seq_len, seed + 5, n_chains=6, order_mode="shuffled")
    pr_d5 = _predict_batch(sp_d5["x"].numpy(), sp_d5["pos"].numpy())
    tg_d5 = sp_d5["y"].numpy()[np.arange(256), sp_d5["pos"].numpy()]
    s5_dist5_acc = round(100.0 * float((pr_d5 == tg_d5).mean()), 2)

    # S6: Delete hop-count hint token (`? [PTR] <start> =`, testing pure sink traversal without `k` token!)
    sp_nohint = build_hop_eval_set(k, 256, seq_len, seed + 6, n_chains=4, order_mode="shuffled", include_hop_hint=False)
    pr_nh = _predict_batch(sp_nohint["x"].numpy(), sp_nohint["pos"].numpy())
    tg_nh = sp_nohint["y"].numpy()[np.arange(256), sp_nohint["pos"].numpy()]
    s6_no_hint_acc = round(100.0 * float((pr_nh == tg_nh).mean()), 2)

    # S7: Swap ONLY 1 middle edge between Chain 0 and Chain 1 (`k >= 2`); require BOTH queries to flip cleanly!
    rng7 = np.random.default_rng(seed + 7)
    k_s7 = max(2, k)
    mid_h = k_s7 // 2  # internal edge index `mid_h -> mid_h + 1`
    x_s7 = np.full((256 * 4, seq_len), TOK_PAD, dtype=np.int64)
    p_s7 = np.zeros((256 * 4,), dtype=np.int64)
    t_s7 = np.zeros((256 * 4,), dtype=np.int64)
    for i in range(256):
        picked = [SYM_BASE + int(x) for x in rng7.choice(N_SYMS, size=4 * (k_s7 + 1), replace=False)]
        chains = [picked[c * (k_s7 + 1) : (c + 1) * (k_s7 + 1)] for c in range(4)]
        edges_orig = [(ch[h], ch[h + 1]) for ch in chains for h in range(k_s7)]
        # Build counterfactual edge list with ONLY `(c0[mid_h]->c0[mid_h+1])` and `(c1[mid_h]->c1[mid_h+1])` crossed!
        edges_swap = list(edges_orig)
        idx_e0 = 0 * k_s7 + mid_h
        idx_e1 = 1 * k_s7 + mid_h
        edges_swap[idx_e0] = (chains[0][mid_h], chains[1][mid_h + 1])
        edges_swap[idx_e1] = (chains[1][mid_h], chains[0][mid_h + 1])
        perm = rng7.permutation(len(edges_orig))

        cases = [
            (edges_orig, chains[0][0], chains[0][k_s7]),  # orig A -> ans0
            (edges_orig, chains[1][0], chains[1][k_s7]),  # orig D -> ans1
            (edges_swap, chains[0][0], chains[1][k_s7]),  # swap A -> ans1!
            (edges_swap, chains[1][0], chains[0][k_s7]),  # swap D -> ans0!
        ]
        for c_off, (elist, st_nd, ans_nd) in enumerate(cases):
            seq = [TAG_PTR]
            for e_i in perm:
                u, v = elist[int(e_i)]
                seq.extend([u, TOK_ARROW, v, TOK_SEMI])
            seq.extend([TOK_Q, TAG_PTR, HOP_BASE + k_s7, st_nd, TOK_EQ, ans_nd, TOK_EOS])
            x1, _, p1 = pack_sequence(seq, len(seq) - 2, seq_len)
            row = i * 4 + c_off
            x_s7[row], p_s7[row], t_s7[row] = x1, p1, ans_nd
    pr_s7 = (_predict_batch(x_s7, p_s7) == t_s7).reshape(256, 4)
    s7_swap_single_acc = round(100.0 * float(pr_s7[:, 2:].mean()), 2)
    s7_all4_flip_acc = round(100.0 * float((pr_s7.sum(axis=1) == 4).mean()), 2)

    # S8: Keep EXACT same shuffled graph, query all 4 starting nodes separately -> require 4/4 simultaneous exact match!
    rng8 = np.random.default_rng(seed + 8)
    x_s8 = np.full((256 * 4, seq_len), TOK_PAD, dtype=np.int64)
    p_s8 = np.zeros((256 * 4,), dtype=np.int64)
    t_s8 = np.zeros((256 * 4,), dtype=np.int64)
    for i in range(256):
        picked = [SYM_BASE + int(x) for x in rng8.choice(N_SYMS, size=4 * (k + 1), replace=False)]
        chains = [picked[c * (k + 1) : (c + 1) * (k + 1)] for c in range(4)]
        edges = [(ch[h], ch[h + 1]) for ch in chains for h in range(k)]
        perm = rng8.permutation(len(edges))
        prefix = [TAG_PTR]
        for e_i in perm:
            u, v = edges[int(e_i)]
            prefix.extend([u, TOK_ARROW, v, TOK_SEMI])
        for c_q in range(4):
            seq = list(prefix) + [TOK_Q, TAG_PTR, HOP_BASE + k, chains[c_q][0], TOK_EQ, chains[c_q][k], TOK_EOS]
            x1, _, p1 = pack_sequence(seq, len(seq) - 2, seq_len)
            row = i * 4 + c_q
            x_s8[row], p_s8[row], t_s8[row] = x1, p1, chains[c_q][k]
    pr_s8 = (_predict_batch(x_s8, p_s8) == t_s8).reshape(256, 4)
    s8_per_query_acc = round(100.0 * float(pr_s8.mean()), 2)
    s8_all4_starts_acc = round(100.0 * float((pr_s8.sum(axis=1) == 4).mean()), 2)

    return {
        "eval_hop": k,
        "S1_perm_100x_mean_acc": s1_mean_acc,
        "S1_perm_100x_all100_invariant_pct": s1_all100_rate,
        "S1_perm_100x_ge95_invariant_pct": s1_ge95_rate,
        "S2_strict_forward_acc": s2_fwd_acc,
        "S3_strict_reverse_acc": s3_rev_acc,
        "S4_hetero_lengths_2_3_5_acc": s4_hetero_acc,
        "S5_distractor_5_total_6_acc": s5_dist5_acc,
        "S6_drop_hop_hint_acc": s6_no_hint_acc,
        "S7_mid_edge_swap_acc": s7_swap_single_acc,
        "S7_mid_edge_swap_all4_flip_pct": s7_all4_flip_acc,
        "S8_same_graph_per_start_acc": s8_per_query_acc,
        "S8_same_graph_all4_starts_exact_pct": s8_all4_starts_acc,
    }


# ==============================================================================
# 4. Per-Tick Intermediate Chain-Node Readout & Causal Tick Intervention
# ==============================================================================
@torch.no_grad()
def inspect_cortex_per_tick_chain_readout(
    model: WeaveCortex,
    eval_sets_by_hop: Dict[int, Dict[str, Any]],
    device: torch.device,
    max_eval_tick: int = 8,
) -> Dict[str, Any]:
    """Observes which node `[s_0, s_1, ..., s_k]` along the target chain peaks in cortical voltage at each tick `tau=1..max_eval_tick`,
    AND builds the full Test-Time Causal Intervention table (`forced_max_ticks = tau` vs `hop k = 1..7`)."""
    model.eval()
    causal_intervention_acc: Dict[str, Dict[str, float]] = {}
    tick_wave_on_7hop: Dict[str, Any] = {}

    for tau in range(1, max_eval_tick + 1):
        row_acc: Dict[str, float] = {}
        for k in range(1, 8):
            sp = eval_sets_by_hop[k]
            x_all, y_all, pos_all = sp["x"], sp["y"], sp["pos"]
            t_chains = sp["target_chains"]  # [N, k + 1]
            all_nodes = sp["all_nodes"]     # [N, 4 * (k + 1)]
            n = int(x_all.size(0))
            corr = 0
            chain_pos_wins = np.zeros((k + 1,), dtype=np.int64)
            top1_among_all32_by_pos = np.zeros((k + 1,), dtype=np.int64)

            for s in range(0, n, 128):
                xb = x_all[s : s + 128].to(device)
                yb = y_all[s : s + 128].to(device)
                pb = pos_all[s : s + 128].to(device)
                tc_b = t_chains[s : s + 128].to(device)
                an_b = all_nodes[s : s + 128].to(device)
                bsz = int(xb.size(0))

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(xb, forced_max_ticks=tau)
                    logits = out[0] if isinstance(out, tuple) else out
                q_l = logits[torch.arange(bsz, device=device), pb].float()  # [bsz, V]
                preds = q_l.argmax(dim=-1)
                corr += int((preds == yb[torch.arange(bsz, device=device), pb]).sum().item())

                if k in (3, 5, 7):
                    # Which node `s_0 .. s_k` along the queried chain has highest cortical voltage at tick `tau`?
                    chain_voltages = q_l.gather(-1, tc_b)  # [bsz, k+1]
                    win_pos = chain_voltages.argmax(dim=-1).cpu().numpy()
                    for wp in win_pos:
                        chain_pos_wins[int(wp)] += 1
                    # Also check exact Top-1 among ALL `4*(k+1)` graph symbols!
                    all_voltages = q_l.gather(-1, an_b)
                    top_sym = an_b.gather(-1, all_voltages.argmax(dim=-1, keepdim=True)).squeeze(-1)  # [bsz]
                    for m_pos in range(k + 1):
                        top1_among_all32_by_pos[m_pos] += int((top_sym == tc_b[:, m_pos]).sum().item())

            row_acc[f"hop_{k}"] = round(100.0 * float(corr) / float(max(1, n)), 2)
            if k in (3, 5, 7):
                tick_wave_on_7hop.setdefault(f"query_hop_{k}", {})[f"tick_{tau}"] = {
                    "within_chain_peak_pct_s0_to_sk": [round(100.0 * float(c) / float(n), 2) for c in chain_pos_wins],
                    "all_graph_top1_hit_pct_s0_to_sk": [round(100.0 * float(c) / float(n), 2) for c in top1_among_all32_by_pos],
                    "dominant_chain_hop_index": int(chain_pos_wins.argmax()),
                }
            elif k in (1, 2, 4, 6):
                pass
        causal_intervention_acc[f"forced_T{tau}"] = row_acc

    # Also record the unconditioned (no hop-hint token) 7-hop travelling wave across ticks tau = 1..max_eval_tick!
    sp_nh7 = build_hop_eval_set(7, 256, int(eval_sets_by_hop[7]["x"].size(1)), seed=991_777, n_chains=4, order_mode="shuffled", include_hop_hint=False)
    for tau in range(1, max_eval_tick + 1):
        xb = sp_nh7["x"].to(device)
        pb = sp_nh7["pos"].to(device)
        tc_b = sp_nh7["target_chains"].to(device)
        an_b = sp_nh7["all_nodes"].to(device)
        n_nh = int(xb.size(0))
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(xb, forced_max_ticks=tau)
            logits = out[0] if isinstance(out, tuple) else out
        q_l = logits[torch.arange(n_nh, device=device), pb].float()
        win_pos = q_l.gather(-1, tc_b).argmax(dim=-1).cpu().numpy()
        c_wins = [round(100.0 * float((win_pos == m_p).sum()) / float(n_nh), 2) for m_p in range(8)]
        top_sym = an_b.gather(-1, q_l.gather(-1, an_b).argmax(dim=-1, keepdim=True)).squeeze(-1)
        all_hits = [round(100.0 * float((top_sym == tc_b[:, m_p]).sum().item()) / float(n_nh), 2) for m_p in range(8)]
        tick_wave_on_7hop.setdefault("query_hop_7_no_hint", {})[f"tick_{tau}"] = {
            "within_chain_peak_pct_s0_to_s7": c_wins,
            "all_graph_top1_hit_pct_s0_to_s7": all_hits,
            "dominant_chain_hop_index": int(np.argmax(c_wins)),
        }

    return {
        "causal_tick_intervention_table": causal_intervention_acc,
        "per_tick_chain_node_wave": tick_wave_on_7hop,
    }


# ==============================================================================
# 5. Shortcut-Free Automorphic 3-Track `S_3`-Bijection Graph Reachability Re-Test
# ==============================================================================
def gen_automorphic_reach_episode(rng: np.random.Generator, dist: Optional[int] = None) -> Tuple[List[int], int, int, int]:
    """3-track `S_3` random-bijection DAG (`d in {1..7}`).
    Every source has `(in=0, out=1)`, every internal node `(in=1, out=1)`, every target-layer node `(in=1, out=0)`.
    100.0% degree-automorphic between `YES` and `NO`!"""
    d = int(rng.integers(1, 8)) if dist is None else int(dist)
    n_tot = 3 * (d + 1)
    picked = [SYM_BASE + int(x) for x in rng.choice(N_SYMS, size=n_tot, replace=False)]
    layers = [picked[3 * r : 3 * (r + 1)] for r in range(d + 1)]

    track_map = [0, 1, 2]
    edges: List[Tuple[int, int]] = []
    for r in range(d):
        perm = rng.permutation(3)
        for j in range(3):
            edges.append((layers[r][j], layers[r + 1][int(perm[j])]))
        track_map = [int(perm[t]) for t in track_map]

    is_yes = int(rng.integers(0, 2)) == 1
    j_start = int(rng.integers(0, 3))
    s_node = layers[0][j_start]
    t_reach = layers[d][track_map[j_start]]
    if is_yes:
        t_node = t_reach
        ans = TOK_YES
    else:
        unreach = [nd for nd in layers[d] if nd != t_reach]
        t_node = unreach[int(rng.integers(0, 2))]
        ans = TOK_NO

    seq = [TAG_RCH]
    for e_i in rng.permutation(len(edges)):
        u, v = edges[int(e_i)]
        seq.extend([u, TOK_ARROW, v, TOK_SEMI])
    seq.extend([TOK_Q, TAG_RCH, s_node, t_node, TOK_EQ, ans, TOK_EOS])
    return seq, len(seq) - 2, d, int(is_yes)


def verify_reach_zero_degree_shortcut(seed: int = 909) -> Dict[str, Any]:
    """Audits 2,000 automorphic reachability episodes to prove degree statistics carry 0.0 bits of shortcut leakage."""
    rng = np.random.default_rng(seed)
    yes_degs, no_degs = set(), set()
    n_yes = 0
    for _ in range(2000):
        seq, _, _, is_yes = gen_automorphic_reach_episode(rng)
        # Parse edges `u > v ;` up to `TOK_Q`
        q_idx = seq.index(TOK_Q)
        in_d: Dict[int, int] = {}
        out_d: Dict[int, int] = {}
        i = 1
        while i + 3 <= q_idx:
            u, _, v, _ = seq[i], seq[i + 1], seq[i + 2], seq[i + 3]
            out_d[u] = out_d.get(u, 0) + 1
            in_d[v] = in_d.get(v, 0) + 1
            i += 4
        s_nd, t_nd = seq[q_idx + 2], seq[q_idx + 3]
        sig = (in_d.get(s_nd, 0), out_d.get(s_nd, 0), in_d.get(t_nd, 0), out_d.get(t_nd, 0))
        if is_yes:
            yes_degs.add(sig)
            n_yes += 1
        else:
            no_degs.add(sig)
    assert yes_degs == {(0, 1, 1, 0)} and no_degs == {(0, 1, 1, 0)}, f"Degree leak: {yes_degs} vs {no_degs}"
    return {
        "episodes_audited": 2000,
        "yes_fraction": round(n_yes / 2000.0, 4),
        "unique_s_t_degree_signature_yes": list(yes_degs)[0],
        "unique_s_t_degree_signature_no": list(no_degs)[0],
        "bayes_optimal_degree_shortcut_acc_pct": 50.0,
    }


# ==============================================================================
# 6. Model Builders & Training Loop
# ==============================================================================
def build_matrix_model(arm: str, seed: int, target_params: int) -> Tuple[nn.Module, Dict[str, Any], int]:
    """Returns `(model, meta, step_multiplier)`."""
    if arm.startswith("cortex_T"):
        t_val = int(arm.split("T", 1)[1])
        kw, _ = compute_unified_weave_recipe(
            scale="10m",
            vocab_size=VOCAB_SIZE,
            max_seq_len=512,
            max_ticks=t_val,
            use_sensory_stem=False,
            use_inter_tick_cort_mem=False,
            allometric_ffn_mode="slim_fast_fat_slow",
            use_hub_headwise_gate=True,
            unchoke_long_memory=True,
            use_damped_homeostasis=True,
            use_hub_qk_norm=True,
            reset_state_on_eos=True,
            seed=seed,
        )
        kw.update({
            "use_threshold_ignition": True,
            "use_dynamic_white_matter": True,
            "use_long_recall_slow_memory": True,
            "use_surprise_gated_write": True,
            "surprise_write_mode": "bt_only",
            "use_bt_head_selective_recall": True,
            "use_bt_sharp_chain_heads": True,
            "use_bt_read_ctrl": True,
            "use_bt_two_stage_deep_write": True,
            "use_bt_deep_dyn_ge": True,
            "bt_memory_mode": "deltaproduct_nh2",
            "logit_reversal_softcap": 30.0,
            "voltage_gain_max": 4.0,
        })
        cfg = WeaveCortexConfig(**kw)
        m = WeaveCortex(cfg)
        return m, {
            "arch": f"WeaveCortex_v3.3_T{t_val}",
            "family": "cortex",
            "T_train": t_val,
            "n_params": sum(p.numel() for p in m.parameters()),
        }, 1

    if arm in ("moderngpt_L8_isostep", "moderngpt_L8_isocompute"):
        mult = 4 if arm.endswith("isocompute") else 1
        kw, _ = compute_unified_gpt_yarn_recipe(
            scale="10m",
            vocab_size=VOCAB_SIZE,
            base_seq_len=256,
            max_seq_len=4096,
            target_params_override=target_params,
            use_sensory_stem=False,
            reset_doc_on_eos=True,
            seed=seed,
        )
        cfg = ModernGPTYaRNConfig(**kw)
        m = ModernGPTYaRN(cfg)
        return m, {
            "arch": f"ModernGPT_L{cfg.n_layers}_{'4xSteps_IsoCompute' if mult==4 else '1xSteps'}",
            "family": "moderngpt",
            "n_layers": int(cfg.n_layers),
            "n_params": sum(p.numel() for p in m.parameters()),
            "step_multiplier": mult,
        }, mult

    if arm in ("north_dp_L4", "north_dp_L8", "north_dp_L8_isocompute"):
        n_lay = 4 if "L4" in arm else 8
        mult = 2 if arm.endswith("isocompute") else 1
        cfg = solve_north_deltaproduct_config(
            target_params=target_params,
            vocab_size=VOCAB_SIZE,
            d_model=256,
            n_heads=4,
            n_layers=n_lay,
            tie_word_embeddings=True,
            max_seq_len=512,
            seed=seed,
        )
        m = NorthDeltaProductLM(cfg)
        return m, {
            "arch": f"NorthDeltaProduct_L{n_lay}_{'2xSteps_IsoCompute' if mult==2 else '1xSteps'}",
            "family": "north_dp",
            "n_layers": n_lay,
            "n_params": sum(p.numel() for p in m.parameters()),
            "step_multiplier": mult,
        }, mult

    raise ValueError(f"Unknown arm={arm}")


def cosine_lr(step: int, total_steps: int, warmup_frac: float = 0.03, min_mult: float = 0.05) -> float:
    warm = max(1, int(total_steps * warmup_frac))
    if step < warm:
        return float(step + 1) / float(warm)
    p = float(step - warm) / float(max(1, total_steps - warm))
    return min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * min(1.0, p)))


@torch.no_grad()
def evaluate_hop_curve(
    model: nn.Module,
    eval_sets: Dict[int, Dict[str, Any]],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    res: Dict[str, float] = {}
    for k in range(1, 8):
        sp = eval_sets[k]
        x_all, y_all, pos_all = sp["x"], sp["y"], sp["pos"]
        n = int(x_all.size(0))
        corr = 0
        for s in range(0, n, 128):
            xb = x_all[s : s + 128].to(device)
            yb = y_all[s : s + 128].to(device)
            pb = pos_all[s : s + 128].to(device)
            bsz = int(xb.size(0))
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(xb)
                logits = out[0] if isinstance(out, tuple) else out
            q_l = logits[torch.arange(bsz, device=device), pb]
            corr += int((q_l.argmax(dim=-1) == yb[torch.arange(bsz, device=device), pb]).sum().item())
        res[f"hop_{k}"] = round(100.0 * float(corr) / float(max(1, n)), 2)
    res["mean_1_to_7"] = round(sum(res[f"hop_{k}"] for k in range(1, 8)) / 7.0, 2)
    return res


def run_automorphic_reach_experiment(out_dir: Path, device: torch.device, base_steps: int, batch_size: int, seed: int, target_n: int) -> Dict[str, Any]:
    """Re-runs Graph Reachability with the 100% shortcut-free Automorphic 3-Track `S_3`-Bijection DAG (`d=1..7`)."""
    audit = verify_reach_zero_degree_shortcut(seed + 11)
    print(f"\n[REACH-V2 AUDIT] Degree-shortcut sanity check passed: {audit}", flush=True)

    seq_len = 128
    rng = np.random.default_rng(seed + 555_000)
    tx = np.full((base_steps, batch_size, seq_len), TOK_PAD, dtype=np.int64)
    ty = np.full((base_steps, batch_size, seq_len), TOK_PAD, dtype=np.int64)
    tm = np.zeros((base_steps, batch_size, seq_len), dtype=np.float32)
    for st in range(base_steps):
        for b in range(batch_size):
            seq, ans_pos, _, _ = gen_automorphic_reach_episode(rng)
            x1, y1, p1 = pack_sequence(seq, ans_pos, seq_len)
            tx[st, b], ty[st, b], tm[st, b, p1] = x1, y1, 1.0

    eval_by_d: Dict[int, Dict[str, torch.Tensor]] = {}
    for d in range(1, 8):
        erng = np.random.default_rng(seed + 666_000 + d * 97)
        xs = np.full((512, seq_len), TOK_PAD, dtype=np.int64)
        ys = np.full((512, seq_len), TOK_PAD, dtype=np.int64)
        ps = np.zeros((512,), dtype=np.int64)
        for i in range(512):
            seq, ans_pos, _, _ = gen_automorphic_reach_episode(erng, dist=d)
            x1, y1, p1 = pack_sequence(seq, ans_pos, seq_len)
            xs[i], ys[i], ps[i] = x1, y1, p1
        eval_by_d[d] = {"x": torch.from_numpy(xs), "y": torch.from_numpy(ys), "pos": torch.from_numpy(ps)}

    reach_arms = ("cortex_T2", "cortex_T4", "cortex_T6", "cortex_T8", "moderngpt_L8_isostep", "north_dp_L8")
    reach_results: Dict[str, Any] = {"degree_shortcut_audit": audit, "arms": {}}
    for arm in reach_arms:
        model, meta, _ = build_matrix_model(arm, seed, target_n)
        model = model.to(device)
        is_cortex = isinstance(model, WeaveCortex)
        opt = WeaveMuonHybridOptimizer(model, muon_lr=0.012, adamw_lr=0.0012, weight_decay=0.01, edge_router_wd=0.1)
        hebb_every = max(50, base_steps // 16)
        wm_locked = False
        t0 = time.perf_counter()
        model.train()
        for step in range(base_steps):
            progress = float(step) / float(base_steps)
            lr_m = cosine_lr(step, base_steps)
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
                opt.zero_grad()

        d_curve = evaluate_hop_curve(model, eval_by_d, device)  # type: ignore[arg-type]
        reach_results["arms"][arm] = {
            "meta": meta,
            "train_elapsed_s": round(time.perf_counter() - t0, 2),
            "dist_1_to_7_acc": d_curve,
        }
        print(f"  [REACH-V2 {arm}] {d_curve}", flush=True)
        _atomic_write_json(out_dir / f"automorphic_reach_seed{seed}.json", reach_results)
        del model, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return reach_results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/north_south_30m/tick_hop_matrix")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--arms", type=str, default=",".join(MATRIX_ARMS))
    ap.add_argument("--base-steps", type=int, default=2400)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--eval-episodes", type=int, default=512)
    ap.add_argument("--muon-lr", type=float, default=0.012)
    ap.add_argument("--adamw-lr", type=float, default=0.0012)
    ap.add_argument("--save-ckpts", action="store_true")
    ap.add_argument("--run-reach-fix", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    c_ref, c_meta, _ = build_matrix_model("cortex_T4", args.seed, 10_467_337)
    target_n = int(c_meta["n_params"])
    del c_ref

    print(f"[MATRIX seed={args.seed}] Building deterministic k=1..7 eval sets (n={args.eval_episodes}/hop, n_chains=4)...", flush=True)
    eval_shuf = {
        k: build_hop_eval_set(k, args.eval_episodes, args.seq_len, seed=900_000 + k * 131, n_chains=4, order_mode="shuffled")
        for k in range(1, 8)
    }
    eval_rev = {
        k: build_hop_eval_set(k, 256, args.seq_len, seed=950_000 + k * 131, n_chains=4, order_mode="reverse")
        for k in range(1, 8)
    }

    max_mult = 4
    tot_gen = args.base_steps * max_mult
    print(f"[MATRIX seed={args.seed}] Pre-generating {tot_gen} unified k=1..7 training batches...", flush=True)
    t_g0 = time.perf_counter()
    train_x, train_y, train_m = build_training_batches(tot_gen, args.batch_size, args.seq_len, seed=args.seed * 100 + 7)
    print(f"[MATRIX seed={args.seed}] Batches ready in {time.perf_counter()-t_g0:.1f}s | Iso-Params={target_n:,}", flush=True)

    seed_summary_path = args.out_dir / f"matrix_seed{args.seed}.json"
    seed_results: Dict[str, Any] = {}
    if seed_summary_path.is_file():
        try:
            seed_results = json.loads(seed_summary_path.read_text(encoding="utf-8")).get("arms", {})
        except Exception:
            seed_results = {}

    for arm in arms:
        model, meta, mult = build_matrix_model(arm, args.seed, target_n)
        model = model.to(device)
        is_cortex = isinstance(model, WeaveCortex)
        n_steps = args.base_steps * mult
        opt = WeaveMuonHybridOptimizer(
            model, muon_lr=args.muon_lr, adamw_lr=args.adamw_lr, weight_decay=0.01, edge_router_wd=0.1
        )
        print(f"\n==================== [SEED {args.seed}] {arm} ({meta['n_params']:,} params, {n_steps} steps) ====================", flush=True)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        hebb_every = max(50, n_steps // 16)
        wm_locked = False
        loss_ema = 0.0
        skips = 0

        model.train()
        for step in range(n_steps):
            progress = float(step) / float(max(1, n_steps))
            lr_m = cosine_lr(step, n_steps)
            opt.zero_grad(set_to_none=True)

            xb = torch.from_numpy(train_x[step]).to(device, non_blocking=True)
            yb = torch.from_numpy(train_y[step]).to(device, non_blocking=True)
            mb = torch.from_numpy(train_m[step]).to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if is_cortex:
                    # Strictly pure `max_ticks = T` (`forced_max_ticks=None`, NO 5% tail-tick override!)
                    out = model(
                        xb,
                        targets=yb,
                        loss_mask=mb,
                        forced_max_ticks=None,
                        accumulate_hebbian_growth=(progress <= 0.30 and (step % 4 == 0)),
                        accumulate_wm_plasticity=(progress <= 0.30 and (step % 4 == 0)),
                        include_topdown_aux=True,
                    )
                    bwd = out[0] if device.type == "cuda" else out[1]
                    ce_val = float(out[1].detach().item())
                else:
                    out = model(xb, targets=yb, loss_mask=mb)
                    bwd = out[1] if isinstance(out, tuple) else out
                    ce_val = float(bwd.detach().item())

            bwd.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if math.isfinite(ce_val) and math.isfinite(float(gn)):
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

            loss_ema = ce_val if step == 0 else (0.95 * loss_ema + 0.05 * ce_val)
            if (step + 1) % max(1, n_steps // 4) == 0 or step == 0:
                el = time.perf_counter() - t0
                tps = ((step + 1) * args.batch_size * args.seq_len) / max(1e-6, el)
                print(f"  [{arm}] step {step+1:5d}/{n_steps} ema={loss_ema:.4f} tok/s={tps:,.0f} el={el:.1f}s skips={skips}", flush=True)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_s = time.perf_counter() - t0
        peak_vram = (torch.cuda.max_memory_allocated(device) / (1024.0**3)) if device.type == "cuda" else 0.0

        if args.save_ckpts:
            ckpt_dir = args.out_dir / "ckpts"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"arm": arm, "seed": args.seed, "meta": meta, "state_dict": model.state_dict()}, ckpt_dir / f"ckpt_{arm}_seed{args.seed}.pt")

        hop_shuf = evaluate_hop_curve(model, eval_shuf, device)
        hop_rev = evaluate_hop_curve(model, eval_rev, device)

        # Run Astra's 8 Zero-Retrain Adversarial Stress Tests at hop=3 AND (for Cortex T>=5 / 8L controls) hop=min(7, T-1 or 5)
        stress_3hop = run_astra_8_stress_tests(model, device, eval_hop=3, seq_len=192, seed=777_000)
        frontier_k = min(7, max(1, int(meta.get("T_train", 6)) - 1)) if is_cortex else 5
        stress_frontier = run_astra_8_stress_tests(model, device, eval_hop=frontier_k, seq_len=192, seed=888_000) if frontier_k != 3 else stress_3hop

        tick_xray = inspect_cortex_per_tick_chain_readout(model, eval_shuf, device, max_eval_tick=8) if is_cortex else None

        payload: Dict[str, Any] = {
            "arm": arm,
            "seed": args.seed,
            "meta": meta,
            "train": {
                "steps": n_steps,
                "train_elapsed_s": round(train_s, 2),
                "tok_per_sec": round((n_steps * args.batch_size * args.seq_len) / max(1e-6, train_s), 1),
                "peak_vram_gb": round(peak_vram, 3),
                "final_loss_ema": round(loss_ema, 4),
                "nan_skips": skips,
            },
            "hop_acc_shuffled": hop_shuf,
            "hop_acc_strict_reverse": hop_rev,
            "astra_8_stress_3hop": stress_3hop,
            "astra_8_stress_frontier": stress_frontier,
            "per_tick_xray": tick_xray,
        }
        _atomic_write_json(args.out_dir / f"cell_{arm}_seed{args.seed}.json", payload)
        seed_results[arm] = payload
        _atomic_write_json(seed_summary_path, {"seed": args.seed, "target_params": target_n, "arms": seed_results})

        hops_str = " ".join(f"h{k}={hop_shuf[f'hop_{k}']:5.1f}" for k in range(1, 8))
        print(
            f"  [{arm} DONE {train_s:.1f}s] {hops_str} | "
            f"S1(100x)={stress_3hop['S1_perm_100x_mean_acc']}%({stress_3hop['S1_perm_100x_all100_invariant_pct']}% all100) "
            f"S3(rev)={stress_3hop['S3_strict_reverse_acc']}% S4(2/3/5)={stress_3hop['S4_hetero_lengths_2_3_5_acc']}% "
            f"S5(6ch)={stress_3hop['S5_distractor_5_total_6_acc']}% S6(noK)={stress_3hop['S6_drop_hop_hint_acc']}% "
            f"S7(swap4)={stress_3hop['S7_mid_edge_swap_all4_flip_pct']}% S8(all4)={stress_3hop['S8_same_graph_all4_starts_exact_pct']}%",
            flush=True,
        )

        del model, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.run_reach_fix:
        run_automorphic_reach_experiment(args.out_dir, device, args.base_steps, args.batch_size, args.seed, target_n)

    print(f"\n==================== [MATRIX SEED {args.seed} COMPLETE] ====================", flush=True)


if __name__ == "__main__":
    main()
