r"""`weave/cortical_mitosis.py` — **R136 Exact Zero-Shock Cortical Mitosis for Headless `WeaveCortex` (`d_pure_field == 0`)**.

Implements mathematically exact, Charter-compliant embryonic cell division on `WeaveCortex`:
  1. **`mitosis_columns_2x()`** — Cyclic-Edge Cayley 2-Cover Column Division (`P -> 2*P`, `W -> 2*W`, `P_d -> 2*P_d`):
     - Works on ANY guarded rich-club `in_deg == 3` directed graph (`min_out_deg >= 1`, `self_loops == 0`),
       rotating the parity-flipping incoming edge `e_flip = generation_idx % 3` to prevent `R88`-style
       two-hemisphere disconnection (`connected_components == 1` verified by BFS/Tarjan).
     - Preserves exact twin invariance `h'[2p] == h'[2p+1] == h[p]` across EVERY `WeaveCortex` organ:
       `bg_high`, `l0_in`, `ptr_to_l0`, `err_inject_l0`, `cort_axon_coord`, `cort_mem_{write,read,decay_logit,gate}`,
       `dend_{u,v,gamma}`, `gru_{w,b}`, `mlp_{norm_w,gu,down}`, `edge_router_{w,b}`, `norm_w`, `col_align`.
     - **Headless Local Territory & Mirror Split (`double_k_grown=True`)**: splits every concept's `K` readout
       neurons `(p, j)` with weight `w` into twin neurons `(2p, j)` and `(2p+1, j)` each with weight `w / 2`
       (`K -> 2K`), and duplicates `mirror_in_proj` rows so sensorimotor mirror drive hits BOTH twins identically.
       Guarantees **Step-0 `max |Δlogit| < 1e-5` (exact functional equivalence)** in pure FP32 even with
       `use_sensorimotor_mirror_territory=True` and `d_pure_field == 0`, with ZERO duplicate territory IDs.
     - **Antisymmetric Symmetry Breaking + Stiefel-Preserving Cayley Rotation**:
       * Zero-sum `+eps / -eps` on twin columns `{2p, 2p+1}` for `mlp_gu`, `gru_w`, `dend_u`;
       * Optional Stiefel-preserving orthogonal rotation `Q_+ = (I - A)(I + A)^{-1}`, `Q_- = Q_+^T` on frozen
         `col_align` (`avg(Q_+, Q_-) = I + O(eps^2)`), breaking frozen-basis twin degeneracy at `O(eps^2)` cost.
  2. **`mitosis_ffn_wider()`** — Exact SwiGLU Net2Wider FFN Mitosis (`d_ff -> target_d_ff >= d_ff`):
     - Duplicates SwiGLU gate/up neurons `j -> {j'}` with multiplicity `c_j` and scales `mlp_down` rows by `1 / c_j`,
       achieving exact `Step-0 Δlogit == 0` for arbitrary `target_d_ff >= d_ff` so `1M -> 5M`, `5M -> 10M`, and
       `184M -> 1B` can hit exact parameter targets without changing `d_node`.
  3. **`audit_mitosis_topology_and_parity()` & `measure_twin_differentiation()`**:
     - Verifies single connected component (`cc == 1`), `in_deg == 3`, `min_out_deg >= 1`, `0` self-loops,
       `0` duplicate territory IDs, `non_l0_neurons >= vocab_size`, pure FP32 `Δlogit` & `Δloss`,
       `Gate 2A` (`fp32_grad_cos_all > 0.9999`), `Gate 2B` (`O(1)` step parity `< 1e-5`), and tracks
       post-mitosis twin column cosine similarity to verify real differentiation (no symmetry lock).
"""

from __future__ import annotations

from collections import deque
import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from weave.cortex import (
    WeaveCortex,
    WeaveCortexConfig,
    verify_weave_cortex_fp32_parity,
    verify_weave_cortex_o1_step_parity,
)
from weave.weave_pure_turbotrain import invalidate_pure_territory_csr_cache


def audit_directed_cortical_topology(in_nbrs: torch.Tensor) -> Dict[str, Any]:
    """Audits directed graph properties of `in_nbrs [P, 3]` (connectivity, out-degree, self-loops)."""
    arr = in_nbrs.detach().cpu().numpy().astype(np.int64)
    P, deg = arr.shape
    assert deg == 3, f"Expected in_deg == 3, got {deg}"

    self_loops = int(sum(1 for p in range(P) if p in arr[p]))
    out_deg = np.bincount(arr.reshape(-1), minlength=P)
    min_out = int(out_deg.min())
    max_out = int(out_deg.max())
    dead_out = int((out_deg == 0).sum())

    # Build undirected adjacency for weakly connected components & directed adjacency for reachability
    undir: List[List[int]] = [[] for _ in range(P)]
    dir_out: List[List[int]] = [[] for _ in range(P)]
    for dst in range(P):
        for e in range(3):
            src = int(arr[dst, e])
            undir[src].append(dst)
            undir[dst].append(src)
            dir_out[src].append(dst)

    visited = [False] * P
    n_cc = 0
    for start in range(P):
        if visited[start]:
            continue
        n_cc += 1
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            for v in undir[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)

    # Directed reachability from column 0
    dist = [-1] * P
    dist[0] = 0
    q = deque([0])
    while q:
        u = q.popleft()
        for v in dir_out[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(v)
    reached = sum(1 for d in dist if d >= 0)
    max_hops = max(dist) if reached > 0 else -1

    return {
        "num_columns_P": int(P),
        "in_deg": int(deg),
        "directed_edges": int(P * deg),
        "self_loops": self_loops,
        "min_out_deg": min_out,
        "max_out_deg": max_out,
        "dead_out_cols": dead_out,
        "weak_connected_components": int(n_cc),
        "directed_reachable_from_col0_pct": round(100.0 * float(reached) / float(max(1, P)), 2),
        "directed_max_hops_from_col0": int(max_hops),
    }


def _cayley_orthogonal_pair(
    P: int, d: int, eps: float, seed: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Constructs `(Q_+, Q_-)` of shape `[P, d, d]` with `Q_+ = (I - A)(I + A)^{-1}` and `Q_- = Q_+^T`,
    where `A` is skew-symmetric with `||A||_F ~ eps`. Exact orthogonal matrices satisfying
    `0.5 * (Q_+ + Q_-) = I + O(eps^2)` so Step-0 district mean error is second-order tiny!"""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    raw = torch.randn((P, d, d), generator=gen, dtype=torch.float32)
    skew = 0.5 * (raw - raw.transpose(-1, -2))
    # Normalize each [d, d] skew matrix to Frobenius norm == eps
    frob = skew.flatten(1).norm(dim=-1).clamp(min=1e-8).view(P, 1, 1)
    A = skew * (float(eps) / frob)
    eye = torch.eye(d, dtype=torch.float32).unsqueeze(0).expand(P, d, d)
    # Solve (I + A) Q_+ = (I - A)
    q_plus = torch.linalg.solve(eye + A, eye - A)
    q_minus = q_plus.transpose(-1, -2).contiguous()
    return q_plus.to(device=device), q_minus.to(device=device)


def _split_lateral_excite_w(w_p: torch.Tensor, s: int, avalanche: bool) -> torch.Tensor:
    """Exact zero-shock district-split mapping for Arm E `lateral_excite_w [D, D] -> [s*D, s*D]`.

    Zeros the parent diagonal FIRST so sibling daughter districts `(s*j + c1, s*j + c2)` receive
    exact `0.0` (the daughter's `1 - I_{sD}` mask only masks self-edges, not sibling edges), then
    scales off-diagonal parent blocks by:
      - `1 / sqrt(s)` when `use_ti_avalanche_lateral=True` (`a_lat = active_gates / sqrt(D)`),
      - `1.0` when `use_ti_avalanche_lateral=False` (`a_lat = w_norm`, already sums to 1).
    """
    D_old = int(w_p.size(0))
    eye_mask = 1.0 - torch.eye(D_old, device=w_p.device, dtype=torch.float32)
    scale = (1.0 / math.sqrt(float(s))) if avalanche else 1.0
    w_clean = w_p.float() * eye_mask * scale
    return (
        w_clean.view(D_old, 1, D_old, 1)
        .expand(D_old, s, D_old, s)
        .reshape(D_old * s, D_old * s)
        .contiguous()
        .to(dtype=w_p.dtype)
    )


def _cayley_2cover_edge_table(
    p_edges: torch.Tensor, dst0_cpu: np.ndarray, dst1_cpu: np.ndarray, e_flip: int
) -> torch.Tensor:
    """Maps a `[P, 3]` column-index edge table through the Cyclic-Edge Cayley 2-Cover."""
    P = int(p_edges.size(0))
    p_np = p_edges.detach().cpu().numpy().astype(np.int64)
    d_np = np.zeros((2 * P, 3), dtype=np.int64)
    for p in range(P):
        c0 = int(dst0_cpu[p])
        c1 = int(dst1_cpu[p])
        for e in range(3):
            q = int(p_np[p, e])
            q0 = int(dst0_cpu[q])
            q1 = int(dst1_cpu[q])
            if e == e_flip:
                d_np[c0, e] = q1
                d_np[c1, e] = q0
            else:
                d_np[c0, e] = q0
                d_np[c1, e] = q1
    return torch.from_numpy(d_np).to(device=p_edges.device, dtype=p_edges.dtype)


@torch.no_grad()
def mitosis_columns_2x(
    parent: WeaveCortex,
    generation_idx: int = 0,
    symmetry_break_eps: float = 0.0,
    col_align_rot_eps: float = 0.0,
    syn_asym_eps: float = 0.0,
    double_k_grown: bool = True,
    split_districts_2x: bool = False,
    reset_hebbian_trackers: bool = True,
    seed: int = 2026136,
) -> Tuple[WeaveCortex, Dict[str, Any]]:
    """Exact 2x cortical column mitosis (`W -> 2*W`, `P -> 2*P`) on headless `WeaveCortex`.

    - When `split_districts_2x == False` (default): `D` stays constant and `P_d -> 2*P_d` (`p -> {2p, 2p+1}`).
    - When `split_districts_2x == True` (`1B -> 5B` Co-Mitosis): `D -> 2*D`, `k_active_districts -> 2*k_active`,
      and `P_d` stays constant (`p = d*P_d + r -> {(2d)*P_d + r, (2d+1)*P_d + r}`, requires `W % P_d == 0`).
    - Supports both `"uniform"` (`mlp_gu/mlp_down`) and `"slim_fast_fat_slow"` (`mlp_{gu,down}_{fast,slow}`).
    - When `symmetry_break_eps == 0.0`, `col_align_rot_eps == 0.0`, and `double_k_grown == True`,
      the daughter model is mathematically identical to the parent at Step 0 (`max |Δlogit| < 1e-5` in FP32).
    """
    pcfg = parent.cfg
    assert pcfg.d_pure_field == 0, f"Charter violation: parent d_pure_field={pcfg.d_pure_field} != 0"
    assert not bool(getattr(pcfg, "use_macrocolumn_shared_ffn", False)), (
        "mitosis_columns_2x requires use_macrocolumn_shared_ffn=False"
    )

    P = int(pcfg.num_columns)
    W = int(pcfg.nodes_per_layer)
    D_parent = int(pcfg.n_districts)
    P_d = P // D_parent
    d = int(pcfg.d_node)
    K = int(pcfg.k_grown_neurons)
    if split_districts_2x:
        assert W % P_d == 0, (
            f"mitosis_columns_2x(split_districts_2x=True) requires W ({W}) % P_d ({P_d}) == 0 so L0 stays contiguous"
        )

    dcfg = copy.deepcopy(pcfg)
    dcfg.nodes_per_layer = int(pcfg.nodes_per_layer) * 2
    dcfg.k_grown_neurons = int(pcfg.k_grown_neurons) * 2 if double_k_grown else int(pcfg.k_grown_neurons)
    dcfg.rich_club_hubs = int(pcfg.rich_club_hubs) * 2
    if split_districts_2x:
        dcfg.n_districts = D_parent * 2
        dcfg.k_active_districts = int(pcfg.k_active_districts) * 2
    if str(getattr(pcfg, "allometric_ffn_mode", "uniform")) == "slim_fast_fat_slow":
        p_allo = pcfg.resolve_allometric_ffn_geometry()
        dcfg.allometric_fast_frac = float(p_allo["p_fast"]) / float(P)
        dcfg.d_ff_fast_override = int(p_allo["d_ff_fast"])
        dcfg.d_ff_slow_override = int(p_allo["d_ff_slow"])

    dev = next(parent.parameters()).device
    daughter = WeaveCortex(dcfg).to(device=dev)

    psd = parent.state_dict()
    dsd = daughter.state_dict()

    # Twin column index map `p -> (dst0[p], dst1[p])`
    p_arange = torch.arange(P, device=dev, dtype=torch.long)
    if split_districts_2x:
        dist_of_p = torch.div(p_arange, P_d, rounding_mode="floor")
        rem_of_p = p_arange % P_d
        dst0 = (2 * dist_of_p) * P_d + rem_of_p
        dst1 = (2 * dist_of_p + 1) * P_d + rem_of_p
    else:
        dst0 = 2 * p_arange
        dst1 = 2 * p_arange + 1
    dst0_cpu = dst0.detach().cpu().numpy().astype(np.int64)
    dst1_cpu = dst1.detach().cpu().numpy().astype(np.int64)

    # 1. Copy all shape-identical non-column parameters & buffers verbatim
    column_special = {
        "in_nbrs",
        "out_nbrs",
        "bg_high",
        "l0_in.weight",
        "l0_in.bias",
        "ptr_to_l0.weight",
        "ptr_to_l0.bias",
        "err_inject_l0.weight",
        "err_inject_l0.bias",
        "cort_axon_coord",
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
        "mlp_gu_fast",
        "mlp_down_fast",
        "mlp_gu_slow",
        "mlp_down_slow",
        "col_align",
        "cort_mem_write",
        "cort_mem_read",
        "cort_mem_decay_logit",
        "cort_mem_gate.weight",
        "cort_mem_gate.bias",
        "grown_ter_ids",
        "birth_ter_ids_snapshot",
        "grown_syn_w",
        "mirror_in_proj.weight",
        "mirror_in_proj.bias",
        "postnatal_district_affinity",
        "postnatal_col_affinity",
        "postnatal_chan_affinity",
        "postnatal_tok_counts",
        "postnatal_col_chan_profile",
        "concept_myelinated",
        "concept_migrated_slots_total",
        "birth_in_nbrs_snapshot",
        "wm_edge_util_ema",
        "wm_col_sketch_ema",
        "wm_edge_rewire_count",
        "wm_edge_myelinated",
    }
    if split_districts_2x:
        column_special.update({
            "district_router.weight",
            "district_router.bias",
            "aligned_ctrl_proj.weight",
            "topdown_ctx_pred.weight",
            "homeo_rate_ema",
            "homeo_bias",
            "homeo_score_mean_ema",
            "homeo_theta",
            "lateral_excite_w",
            "tick0_vres_alpha",
        })
    for k, v in psd.items():
        if k not in column_special and k in dsd:
            assert dsd[k].shape == v.shape, f"Unexpected shape mismatch for non-special key {k}: {dsd[k].shape} vs {v.shape}"
            dsd[k].copy_(v)

    def _scatter_twins(pv_src: torch.Tensor, idx0: torch.Tensor, idx1: torch.Tensor, noise_t: Optional[torch.Tensor] = None) -> torch.Tensor:
        out_t = torch.empty((2 * pv_src.size(0), *pv_src.shape[1:]), device=pv_src.device, dtype=pv_src.dtype)
        if noise_t is not None:
            out_t[idx0] = pv_src + noise_t
            out_t[idx1] = pv_src - noise_t
        else:
            out_t[idx0] = pv_src
            out_t[idx1] = pv_src
        return out_t

    # 2. Split `[P, ...]` (and allometric `[P_fast, ...]` / `[P_slow, ...]`) per-column tensors
    per_col_keys = [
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
        "col_align",
    ]
    if pcfg.use_cortical_cross_token_memory:
        per_col_keys.extend(["cort_mem_write", "cort_mem_read", "cort_mem_decay_logit"])

    sym_break_keys = {"mlp_gu", "mlp_gu_fast", "mlp_gu_slow", "gru_w", "dend_u"}
    for idx_k, k in enumerate(per_col_keys):
        if k not in psd:
            continue
        pv = psd[k]
        noise = None
        if symmetry_break_eps > 0.0 and k in sym_break_keys:
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1000 * (generation_idx + 1) + idx_k)
            rms = float(pv.float().pow(2).mean().sqrt().clamp(min=1e-4).item())
            noise = torch.randn(pv.shape, generator=gen, dtype=torch.float32).to(device=pv.device, dtype=pv.dtype) * (
                float(symmetry_break_eps) * rms
            )
        dsd[k].copy_(_scatter_twins(pv, dst0, dst1, noise_t=noise))

    # Split Allometric Fast/Slow MLP stacks cleanly when present
    if "mlp_gu_fast" in psd and "mlp_gu_fast" in dsd:
        p_fast = psd["mlp_gu_fast"].size(0)
        p_slow = psd["mlp_gu_slow"].size(0)
        dst0_fast, dst1_fast = dst0[:p_fast], dst1[:p_fast]
        dst0_slow, dst1_slow = dst0[p_fast:] - (2 * p_fast), dst1[p_fast:] - (2 * p_fast)
        for off_idx, (k_zone, i0, i1, n_rows) in enumerate((
            ("mlp_gu_fast", dst0_fast, dst1_fast, p_fast),
            ("mlp_down_fast", dst0_fast, dst1_fast, p_fast),
            ("mlp_gu_slow", dst0_slow, dst1_slow, p_slow),
            ("mlp_down_slow", dst0_slow, dst1_slow, p_slow),
        )):
            pv = psd[k_zone]
            assert pv.size(0) == n_rows
            noise = None
            if symmetry_break_eps > 0.0 and k_zone in sym_break_keys:
                gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1100 * (generation_idx + 1) + off_idx)
                rms = float(pv.float().pow(2).mean().sqrt().clamp(min=1e-4).item())
                noise = torch.randn(pv.shape, generator=gen, dtype=torch.float32).to(device=pv.device, dtype=pv.dtype) * (
                    float(symmetry_break_eps) * rms
                )
            dsd[k_zone].copy_(_scatter_twins(pv, i0, i1, noise_t=noise))

    # Optional Stiefel-preserving antisymmetric Cayley rotation on frozen `col_align`
    if col_align_rot_eps > 0.0:
        q_plus, q_minus = _cayley_orthogonal_pair(
            P, d, eps=float(col_align_rot_eps), seed=int(seed) + 7777 * (generation_idx + 1), device=dev
        )
        ca_p = psd["col_align"].float()  # [P, d, d_ca]
        ca_even = torch.bmm(q_plus, ca_p)
        ca_odd = torch.bmm(q_minus, ca_p)
        ca_out = torch.empty((2 * P, d, ca_p.size(-1)), device=dev, dtype=psd["col_align"].dtype)
        ca_out[dst0] = ca_even.to(dtype=ca_out.dtype)
        ca_out[dst1] = ca_odd.to(dtype=ca_out.dtype)
        dsd["col_align"].copy_(ca_out)

    # 2b. If `split_districts_2x`, apply exact zero-shock daughter-district split (`col_align` unchanged, `0.5x` on `aligned_ctrl_proj` & `topdown_ctx_pred` -> exact `flux_t` & `ctrl32` invariance!)
    if split_districts_2x:
        d_ca = int(pcfg.col_align_dim)
        w_ac = psd["aligned_ctrl_proj.weight"].view(d, D_parent, d_ca).float() * 0.5
        dsd["aligned_ctrl_proj.weight"].copy_(
            w_ac.unsqueeze(2).expand(d, D_parent, 2, d_ca).reshape(d, 2 * D_parent * d_ca).to(
                dtype=dsd["aligned_ctrl_proj.weight"].dtype
            )
        )
        if "topdown_ctx_pred.weight" in psd and "topdown_ctx_pred.weight" in dsd:
            w_td = psd["topdown_ctx_pred.weight"].view(-1, D_parent, d_ca).float() * 0.5
            dsd["topdown_ctx_pred.weight"].copy_(
                w_td.unsqueeze(2).expand(w_td.size(0), D_parent, 2, d_ca).reshape(w_td.size(0), 2 * D_parent * d_ca).to(
                    dtype=dsd["topdown_ctx_pred.weight"].dtype
                )
            )
        rw = psd["district_router.weight"]
        dsd["district_router.weight"].copy_(rw.unsqueeze(1).expand(D_parent, 2, rw.size(1)).reshape(2 * D_parent, rw.size(1)))
        if "district_router.bias" in psd and "district_router.bias" in dsd:
            rb = psd["district_router.bias"]
            dsd["district_router.bias"].copy_(rb.unsqueeze(1).expand(D_parent, 2).reshape(2 * D_parent))
        for hk in ("homeo_rate_ema", "homeo_bias", "homeo_score_mean_ema", "homeo_theta", "tick0_vres_alpha"):
            if hk in psd and hk in dsd:
                hv = psd[hk]
                dsd[hk].copy_(hv.unsqueeze(1).expand(D_parent, 2).reshape(2 * D_parent))
        if "lateral_excite_w" in psd and "lateral_excite_w" in dsd:
            dsd["lateral_excite_w"].copy_(
                _split_lateral_excite_w(
                    psd["lateral_excite_w"],
                    s=2,
                    avalanche=bool(getattr(pcfg, "use_ti_avalanche_lateral", False)),
                )
            )

    # 3. Split `cort_mem_gate` (`[P, d_embed]` & `[P]`)
    if pcfg.use_cortical_cross_token_memory and "cort_mem_gate.weight" in psd:
        w_cm = psd["cort_mem_gate.weight"]
        b_cm = psd["cort_mem_gate.bias"]
        dsd["cort_mem_gate.weight"].copy_(_scatter_twins(w_cm, dst0, dst1))
        dsd["cort_mem_gate.bias"].copy_(_scatter_twins(b_cm, dst0, dst1))

    # 4. Split `bg_high [bg_rank, P*d]` -> `[bg_rank, 2*P*d]` and `cort_axon_coord [P*d, D_sym]` -> `[2*P*d, D_sym]`
    bg_p = psd["bg_high"].view(pcfg.bg_rank, P, d)
    bg_out = torch.empty((pcfg.bg_rank, 2 * P, d), device=bg_p.device, dtype=bg_p.dtype)
    bg_out[:, dst0, :] = bg_p
    bg_out[:, dst1, :] = bg_p
    dsd["bg_high"].copy_(bg_out.reshape(pcfg.bg_rank, 2 * P * d))

    ax_p = psd["cort_axon_coord"].view(P, d, -1)
    dsd["cort_axon_coord"].copy_(_scatter_twins(ax_p, dst0, dst1).reshape(2 * P * d, ax_p.size(-1)))

    # 5. Split L0 injection linear layers (`l0_in`, `ptr_to_l0`, `err_inject_l0`): `[W*d, in_dim]` -> `[2*W*d, in_dim]`
    dst0_l0 = dst0[:W]
    dst1_l0 = dst1[:W]
    for lk in ("l0_in", "ptr_to_l0", "err_inject_l0"):
        wk = f"{lk}.weight"
        if wk in psd and wk in dsd:
            pw = psd[wk].view(W, d, -1)
            dsd[wk].copy_(_scatter_twins(pw, dst0_l0, dst1_l0).reshape(2 * W * d, pw.size(-1)))
        bk = f"{lk}.bias"
        if bk in psd and bk in dsd:
            pb = psd[bk].view(W, d)
            dsd[bk].copy_(_scatter_twins(pb, dst0_l0, dst1_l0).reshape(2 * W * d))

    # 6. Cyclic-Edge Cayley 2-Cover Wiring (`e_flip = generation_idx % 3`) on guarded rich-club `in_nbrs [2P, 3]`
    e_flip = int(generation_idx) % 3
    p_in = psd["in_nbrs"].detach().cpu().numpy().astype(np.int64)
    d_in = np.zeros((2 * P, 3), dtype=np.int64)
    for p in range(P):
        c0 = int(dst0_cpu[p])
        c1 = int(dst1_cpu[p])
        for e in range(3):
            q = int(p_in[p, e])
            q0 = int(dst0_cpu[q])
            q1 = int(dst1_cpu[q])
            if e == e_flip:
                d_in[c0, e] = q1
                d_in[c1, e] = q0
            else:
                d_in[c0, e] = q0
                d_in[c1, e] = q1

    # Populate legacy `out_nbrs [2P, 3]` buffer cleanly with valid outgoing column IDs
    out_lists: List[List[int]] = [[] for _ in range(2 * P)]
    for dst_p in range(2 * P):
        for e in range(3):
            out_lists[int(d_in[dst_p, e])].append(dst_p)
    d_out = np.zeros((2 * P, 3), dtype=np.int64)
    for src_q in range(2 * P):
        outs = out_lists[src_q]
        assert len(outs) >= 1, f"Dead-end column {src_q} after mitosis!"
        for e in range(3):
            d_out[src_q, e] = outs[e % len(outs)]

    dsd["in_nbrs"].copy_(torch.from_numpy(d_in).to(device=dsd["in_nbrs"].device, dtype=dsd["in_nbrs"].dtype))
    dsd["out_nbrs"].copy_(torch.from_numpy(d_out).to(device=dsd["out_nbrs"].device, dtype=dsd["out_nbrs"].dtype))

    # 6b. R157 Dynamic White Matter per-column buffers (`[P, ...]` -> `[2P, ...]`)
    if "birth_in_nbrs_snapshot" in psd and "birth_in_nbrs_snapshot" in dsd:
        dsd["birth_in_nbrs_snapshot"].copy_(
            _cayley_2cover_edge_table(psd["birth_in_nbrs_snapshot"], dst0_cpu, dst1_cpu, e_flip)
        )
    for wk in ("wm_edge_util_ema", "wm_col_sketch_ema", "wm_edge_rewire_count", "wm_edge_myelinated"):
        if wk in psd and wk in dsd:
            dsd[wk].copy_(_scatter_twins(psd[wk], dst0, dst1))

    # 7. Headless Local Territory (`grown_ter_ids`, `grown_syn_w`) + Sensorimotor Mirror (`mirror_in_proj`)
    old_ter = psd["grown_ter_ids"]  # [V, K], values in [W*d, P*d)
    p_col = torch.div(old_ter, d, rounding_mode="floor")
    j_dim = old_ter % d
    old_syn_w = psd["grown_syn_w"]  # [V, K]
    dst0_ter = dst0.to(device=old_ter.device, dtype=old_ter.dtype)[p_col.long()]
    dst1_ter = dst1.to(device=old_ter.device, dtype=old_ter.dtype)[p_col.long()]

    if double_k_grown:
        new_ter = torch.empty((pcfg.vocab_size, 2 * K), device=old_ter.device, dtype=old_ter.dtype)
        new_ter[:, 0::2] = dst0_ter * d + j_dim
        new_ter[:, 1::2] = dst1_ter * d + j_dim
        dsd["grown_ter_ids"].copy_(new_ter)
        dsd["birth_ter_ids_snapshot"].copy_(new_ter)

        new_syn_w = torch.empty((pcfg.vocab_size, 2 * K), device=old_syn_w.device, dtype=old_syn_w.dtype)
        if abs(float(syn_asym_eps)) > 0.0:
            # Exact zero-shock alternating readout asymmetry: `(0.5 + a*s)*w + (0.5 - a*s)*w == 1.0*w`
            # Guarantees Step-0 `Δlogit == 0` while giving twin columns `{2p, 2p+1}` distinct concept gradients from Step 1!
            asym = float(syn_asym_eps)
            assert abs(asym) < 0.45, f"syn_asym_eps={asym} out of safe range (-0.45, 0.45)"
            slot_sign = torch.tensor(
                [1.0 if (ki % 2 == 0) else -1.0 for ki in range(K)],
                device=old_syn_w.device,
                dtype=torch.float32,
            ).unsqueeze(0)
            new_syn_w[:, 0::2] = (old_syn_w.float() * (0.5 + asym * slot_sign)).to(dtype=old_syn_w.dtype)
            new_syn_w[:, 1::2] = (old_syn_w.float() * (0.5 - asym * slot_sign)).to(dtype=old_syn_w.dtype)
        else:
            new_syn_w[:, 0::2] = old_syn_w * 0.5
            new_syn_w[:, 1::2] = old_syn_w * 0.5
        dsd["grown_syn_w"].copy_(new_syn_w)

        if pcfg.use_sensorimotor_mirror_territory and "mirror_in_proj.weight" in psd:
            mw = psd["mirror_in_proj.weight"]  # [K, d_embed]
            mb = psd["mirror_in_proj.bias"]    # [K]
            dsd["mirror_in_proj.weight"].copy_(mw.unsqueeze(1).expand(K, 2, mw.size(1)).reshape(2 * K, mw.size(1)))
            dsd["mirror_in_proj.bias"].copy_(mb.unsqueeze(1).expand(K, 2).reshape(2 * K))
    else:
        # Interleave even slots -> dst0, odd slots -> dst1 (keeps K fixed; note mirror_in_proj causes small Step-0 diff)
        even_m = (torch.arange(K, device=old_ter.device) % 2 == 0).unsqueeze(0)
        new_ter = torch.where(even_m, dst0_ter, dst1_ter) * d + j_dim
        dsd["grown_ter_ids"].copy_(new_ter)
        dsd["birth_ter_ids_snapshot"].copy_(new_ter)
        dsd["grown_syn_w"].copy_(old_syn_w)
        if pcfg.use_sensorimotor_mirror_territory and "mirror_in_proj.weight" in psd:
            dsd["mirror_in_proj.weight"].copy_(psd["mirror_in_proj.weight"])
            dsd["mirror_in_proj.bias"].copy_(psd["mirror_in_proj.bias"])

    # 8. Postnatal Hebbian affinity trackers (reset cleanly or preserve/duplicate onto daughter columns)
    if reset_hebbian_trackers:
        for bk in (
            "postnatal_district_affinity",
            "postnatal_col_affinity",
            "postnatal_chan_affinity",
            "postnatal_tok_counts",
            "postnatal_col_chan_profile",
            "concept_migrated_slots_total",
        ):
            if bk in dsd:
                dsd[bk].zero_()
        if "concept_myelinated" in dsd:
            dsd["concept_myelinated"].fill_(False)
    else:
        for bk in (
            "postnatal_chan_affinity",
            "postnatal_tok_counts",
            "concept_myelinated",
            "concept_migrated_slots_total",
        ):
            if bk in psd and bk in dsd:
                dsd[bk].copy_(psd[bk])
        if "postnatal_district_affinity" in psd and "postnatal_district_affinity" in dsd:
            pda = psd["postnatal_district_affinity"]  # [V, D_parent]
            if split_districts_2x:
                dsd["postnatal_district_affinity"].copy_(
                    pda.unsqueeze(2).expand(pda.size(0), D_parent, 2).reshape(pda.size(0), 2 * D_parent)
                )
            else:
                dsd["postnatal_district_affinity"].copy_(pda)
        if "postnatal_col_affinity" in psd and "postnatal_col_affinity" in dsd:
            pca = psd["postnatal_col_affinity"]  # [V, P]
            pca_out = torch.empty((pca.size(0), 2 * P), device=pca.device, dtype=pca.dtype)
            pca_out[:, dst0] = pca
            pca_out[:, dst1] = pca
            dsd["postnatal_col_affinity"].copy_(pca_out)
        if "postnatal_col_chan_profile" in psd and "postnatal_col_chan_profile" in dsd:
            pcp = psd["postnatal_col_chan_profile"]  # [P, d]
            dsd["postnatal_col_chan_profile"].copy_(_scatter_twins(pcp, dst0, dst1))

    daughter.load_state_dict(dsd, strict=True)
    invalidate_pure_territory_csr_cache()

    topo_info = audit_directed_cortical_topology(daughter.in_nbrs)
    # Verify zero duplicate territory IDs and strictly non-L0
    ter_cpu = daughter.grown_ter_ids.detach().cpu()
    sorted_ter, _ = torch.sort(ter_cpu, dim=-1)
    dup_slots = int((sorted_ter[:, 1:] == sorted_ter[:, :-1]).sum().item())
    min_ter = int(ter_cpu.min().item())
    max_ter = int(ter_cpu.max().item())
    assert dup_slots == 0, f"Mitosis produced {dup_slots} duplicate territory neurons!"
    assert min_ter >= (2 * W * d) and max_ter < (2 * P * d), (
        f"Territory ID out of non-L0 bounds [{2*W*d}, {2*P*d}): [{min_ter}, {max_ter}]"
    )

    info = {
        "op": "mitosis_columns_2x",
        "generation_idx": int(generation_idx),
        "e_flip": int(e_flip),
        "parent_P": P,
        "daughter_P": 2 * P,
        "parent_D": D_parent,
        "daughter_D": int(dcfg.n_districts),
        "split_districts_2x": bool(split_districts_2x),
        "parent_k_grown": K,
        "daughter_k_grown": int(dcfg.k_grown_neurons),
        "symmetry_break_eps": float(symmetry_break_eps),
        "col_align_rot_eps": float(col_align_rot_eps),
        "syn_asym_eps": float(syn_asym_eps),
        "double_k_grown": bool(double_k_grown),
        "duplicate_territory_slots": dup_slots,
        "topology": topo_info,
    }
    return daughter, info


@torch.no_grad()
def mitosis_ffn_wider(
    parent: WeaveCortex,
    target_d_ff: int,
    symmetry_break_eps: float = 0.0,
    seed: int = 2026137,
    *,
    allometric_ffn_mode: Optional[str] = None,
    d_ff_fast_override: Optional[int] = None,
    d_ff_slow_override: Optional[int] = None,
    allometric_fast_frac: Optional[float] = None,
) -> Tuple[WeaveCortex, Dict[str, Any]]:
    """Exact Net2Wider SwiGLU FFN width mitosis (`d_ff -> target_d_ff >= d_ff`) with Step-0 `Δlogit == 0`.

    Supports uniform -> uniform, allometric -> allometric, AND uniform -> allometric (`"slim_fast_fat_slow"`,
    e.g. `Weave-1B` `d_ff=512` -> `Weave-5B` `d_ff_fast=896, d_ff_slow=2176, 0.25*896 + 0.75*2176 == 1856`
    with exact `0.00%` param diff and Step-0 `Δloss == 0.0`!)."""
    pcfg = parent.cfg
    old_dff = int(pcfg.d_ff)
    new_dff = int(target_d_ff)
    target_allo_mode = str(
        allometric_ffn_mode if allometric_ffn_mode is not None else getattr(pcfg, "allometric_ffn_mode", "uniform")
    )
    assert target_allo_mode in ("uniform", "slim_fast_fat_slow"), (
        f"Unsupported allometric_ffn_mode={target_allo_mode!r}"
    )
    assert new_dff >= old_dff, f"mitosis_ffn_wider requires target_d_ff ({new_dff}) >= parent d_ff ({old_dff})"
    assert not bool(getattr(pcfg, "use_macrocolumn_shared_ffn", False)), (
        "mitosis_ffn_wider requires use_macrocolumn_shared_ffn=False"
    )

    same_allo = (
        target_allo_mode == str(getattr(pcfg, "allometric_ffn_mode", "uniform"))
        and d_ff_fast_override is None
        and d_ff_slow_override is None
        and allometric_fast_frac is None
    )
    if new_dff == old_dff and same_allo:
        return copy.deepcopy(parent), {
            "op": "mitosis_ffn_wider_noop",
            "old_d_ff": old_dff,
            "new_d_ff": new_dff,
            "allometric_ffn_mode": target_allo_mode,
        }

    dcfg = copy.deepcopy(pcfg)
    dcfg.d_ff = new_dff
    dcfg.allometric_ffn_mode = target_allo_mode
    if allometric_fast_frac is not None:
        dcfg.allometric_fast_frac = float(allometric_fast_frac)
    if target_allo_mode == "slim_fast_fat_slow":
        dcfg.d_ff_fast_override = int(d_ff_fast_override) if d_ff_fast_override is not None else None
        dcfg.d_ff_slow_override = int(d_ff_slow_override) if d_ff_slow_override is not None else None
    else:
        dcfg.d_ff_fast_override = None
        dcfg.d_ff_slow_override = None
    dev = next(parent.parameters()).device
    daughter = WeaveCortex(dcfg).to(device=dev)

    psd = parent.state_dict()
    dsd = daughter.state_dict()
    mlp_keys = {"mlp_gu", "mlp_down", "mlp_gu_fast", "mlp_down_fast", "mlp_gu_slow", "mlp_down_slow"}
    for k, v in psd.items():
        if k not in mlp_keys and k in dsd:
            dsd[k].copy_(v)

    def _widen_mlp_pair(
        p_gu_t: torch.Tensor, p_down_t: torch.Tensor, o_df: int, n_df: int, seed_off: int
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        assert n_df >= o_df, f"mitosis_ffn_wider zone requires n_df ({n_df}) >= o_df ({o_df})"
        n_cols_z, d_col_z = int(p_gu_t.size(0)), int(p_gu_t.size(1))
        src_idx = torch.arange(n_df, dtype=torch.int64, device=dev) % o_df
        mult = torch.bincount(src_idx, minlength=o_df).float().to(device=dev)
        inv_mult = (1.0 / mult[src_idx]).view(1, n_df, 1)
        p_gate = p_gu_t[:, :, :o_df]
        p_up = p_gu_t[:, :, o_df:]
        n_gate = p_gate.index_select(2, src_idx).clone()
        n_up = p_up.index_select(2, src_idx).clone()
        n_down = (p_down_t.index_select(1, src_idx).float() * inv_mult).to(dtype=p_down_t.dtype)
        if symmetry_break_eps > 0.0:
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + seed_off)
            rms = float(p_gu_t.float().pow(2).mean().sqrt().clamp(min=1e-4).item())
            for j in range(o_df):
                slots = [jp for jp in range(n_df) if (jp % o_df) == j]
                if len(slots) <= 1:
                    continue
                raw_g = torch.randn((n_cols_z, d_col_z, len(slots)), generator=gen, dtype=torch.float32)
                raw_u = torch.randn((n_cols_z, d_col_z, len(slots)), generator=gen, dtype=torch.float32)
                raw_g = (raw_g - raw_g.mean(dim=-1, keepdim=True)) * (float(symmetry_break_eps) * rms)
                raw_u = (raw_u - raw_u.mean(dim=-1, keepdim=True)) * (float(symmetry_break_eps) * rms)
                for si, jp in enumerate(slots):
                    n_gate[:, :, jp].add_(raw_g[:, :, si].to(device=dev, dtype=n_gate.dtype))
                    n_up[:, :, jp].add_(raw_u[:, :, si].to(device=dev, dtype=n_up.dtype))
        return torch.cat([n_gate, n_up], dim=-1), n_down, int(mult.max().item())

    if "mlp_gu" in psd and "mlp_gu" in dsd:
        gu_new, down_new, max_mult = _widen_mlp_pair(psd["mlp_gu"], psd["mlp_down"], old_dff, new_dff, seed_off=0)
        dsd["mlp_gu"].copy_(gu_new)
        dsd["mlp_down"].copy_(down_new)
    elif "mlp_gu" in psd and "mlp_gu_fast" in dsd:
        # Uniform parent (e.g. Weave-1B-20B d_ff=512) -> 2-zone Allometric daughter (e.g. Weave-5B 896 / 2176)
        p_fast_z = int(dsd["mlp_gu_fast"].size(0))
        p_slow_z = int(dsd["mlp_gu_slow"].size(0))
        assert p_fast_z + p_slow_z == int(psd["mlp_gu"].size(0)), (
            f"Allometric p_fast ({p_fast_z}) + p_slow ({p_slow_z}) != parent P ({psd['mlp_gu'].size(0)})"
        )
        gu_f, dn_f, mm_f = _widen_mlp_pair(
            psd["mlp_gu"][:p_fast_z],
            psd["mlp_down"][:p_fast_z],
            old_dff,
            int(dsd["mlp_down_fast"].size(1)),
            seed_off=10,
        )
        gu_s, dn_s, mm_s = _widen_mlp_pair(
            psd["mlp_gu"][p_fast_z:],
            psd["mlp_down"][p_fast_z:],
            old_dff,
            int(dsd["mlp_down_slow"].size(1)),
            seed_off=20,
        )
        dsd["mlp_gu_fast"].copy_(gu_f)
        dsd["mlp_down_fast"].copy_(dn_f)
        dsd["mlp_gu_slow"].copy_(gu_s)
        dsd["mlp_down_slow"].copy_(dn_s)
        max_mult = max(mm_f, mm_s)
    else:
        gu_f, dn_f, mm_f = _widen_mlp_pair(
            psd["mlp_gu_fast"],
            psd["mlp_down_fast"],
            psd["mlp_down_fast"].size(1),
            dsd["mlp_down_fast"].size(1),
            seed_off=10,
        )
        gu_s, dn_s, mm_s = _widen_mlp_pair(
            psd["mlp_gu_slow"],
            psd["mlp_down_slow"],
            psd["mlp_down_slow"].size(1),
            dsd["mlp_down_slow"].size(1),
            seed_off=20,
        )
        dsd["mlp_gu_fast"].copy_(gu_f)
        dsd["mlp_down_fast"].copy_(dn_f)
        dsd["mlp_gu_slow"].copy_(gu_s)
        dsd["mlp_down_slow"].copy_(dn_s)
        max_mult = max(mm_f, mm_s)

    daughter.load_state_dict(dsd, strict=True)
    invalidate_pure_territory_csr_cache()

    info_out: Dict[str, Any] = {
        "op": "mitosis_ffn_wider",
        "old_d_ff": old_dff,
        "new_d_ff": new_dff,
        "allometric_ffn_mode": target_allo_mode,
        "max_multiplicity": int(max_mult),
        "symmetry_break_eps": float(symmetry_break_eps),
    }
    if target_allo_mode == "slim_fast_fat_slow":
        info_out["allometric_geometry"] = dcfg.resolve_allometric_ffn_geometry()
    return daughter, info_out


@torch.no_grad()
def mitosis_districts_subsplit(
    parent: WeaveCortex,
    factor: int = 2,
    router_sym_break_eps: float = 0.0,
    reset_hebbian_trackers: bool = False,
    seed: int = 2026155,
) -> Tuple[WeaveCortex, Dict[str, Any]]:
    """Exact Zero-Shock District Sub-Splitting (`D -> factor * D`, `k_active -> factor * k_active`, `P_d -> P_d // factor`)
    at fixed total columns `P` (`Step-0 |Δloss| < 1e-5` in pure FP32!).

    Used both for `D`-granularity curriculum refinement and `1B -> 5B` Co-Mitosis (`D=32 -> D=64` via `2x` or `D=128` via `4x`).
    Preserves exact Stiefel scaling (`col_align / sqrt(factor)`) and district summary readout (`aligned_ctrl_proj / sqrt(factor)`,
    `topdown_ctx_pred / sqrt(factor)`).
    """
    s = int(factor)
    assert s >= 1, f"mitosis_districts_subsplit requires factor >= 1, got {s}"
    if s == 1:
        return copy.deepcopy(parent), {
            "op": "mitosis_districts_subsplit_noop",
            "factor": 1,
            "parent_D": int(parent.cfg.n_districts),
            "daughter_D": int(parent.cfg.n_districts),
        }

    pcfg = parent.cfg
    P = int(pcfg.num_columns)
    D_old = int(pcfg.n_districts)
    P_d_old = P // D_old
    assert P_d_old % s == 0 and (P_d_old // s) >= 1, (
        f"Cannot sub-split P_d={P_d_old} (P={P}, D={D_old}) by factor={s}: P_d must be divisible by factor"
    )
    D_new = D_old * s
    P_d_new = P_d_old // s

    dcfg = copy.deepcopy(pcfg)
    dcfg.n_districts = D_new
    dcfg.k_active_districts = int(pcfg.k_active_districts) * s
    if str(getattr(pcfg, "allometric_ffn_mode", "uniform")) == "slim_fast_fat_slow":
        p_allo = pcfg.resolve_allometric_ffn_geometry()
        dcfg.allometric_fast_frac = float(p_allo["p_fast"]) / float(P)
        dcfg.d_ff_fast_override = int(p_allo["d_ff_fast"])
        dcfg.d_ff_slow_override = int(p_allo["d_ff_slow"])

    dev = next(parent.parameters()).device
    daughter = WeaveCortex(dcfg).to(device=dev)

    psd = parent.state_dict()
    dsd = daughter.state_dict()
    dist_special = {
        "col_align",
        "district_router.weight",
        "district_router.bias",
        "aligned_ctrl_proj.weight",
        "topdown_ctx_pred.weight",
        "homeo_rate_ema",
        "homeo_bias",
        "homeo_score_mean_ema",
        "homeo_theta",
        "lateral_excite_w",
        "tick0_vres_alpha",
        "postnatal_district_affinity",
    }
    for k, v in psd.items():
        if k not in dist_special and k in dsd:
            assert dsd[k].shape == v.shape, f"Unexpected shape mismatch in district subsplit for {k}: {dsd[k].shape} vs {v.shape}"
            dsd[k].copy_(v)

    inv_sqrt_s = 1.0 / math.sqrt(float(s))
    d_node = int(pcfg.d_node)
    d_ca = int(pcfg.col_align_dim)

    # 1. Scale `col_align` by `1 / sqrt(s)` so `sqrt(P_d_new)` Stiefel norm & expected `flux_t` stay invariant
    dsd["col_align"].copy_((psd["col_align"].float() * inv_sqrt_s).to(dtype=dsd["col_align"].dtype))

    # 2. Sub-split `aligned_ctrl_proj [d_node, D_old * d_ca] -> [d_node, D_new * d_ca]` with `1 / sqrt(s)`
    w_ac = psd["aligned_ctrl_proj.weight"].view(d_node, D_old, d_ca).float() * inv_sqrt_s
    dsd["aligned_ctrl_proj.weight"].copy_(
        w_ac.unsqueeze(2).expand(d_node, D_old, s, d_ca).reshape(d_node, D_new * d_ca).to(
            dtype=dsd["aligned_ctrl_proj.weight"].dtype
        )
    )

    # 3. Sub-split `topdown_ctx_pred [d_embed, D_old * d_ca] -> [d_embed, D_new * d_ca]` with `1 / sqrt(s)`
    if "topdown_ctx_pred.weight" in psd and "topdown_ctx_pred.weight" in dsd:
        w_td = psd["topdown_ctx_pred.weight"].view(-1, D_old, d_ca).float() * inv_sqrt_s
        dsd["topdown_ctx_pred.weight"].copy_(
            w_td.unsqueeze(2).expand(w_td.size(0), D_old, s, d_ca).reshape(w_td.size(0), D_new * d_ca).to(
                dtype=dsd["topdown_ctx_pred.weight"].dtype
            )
        )

    # 4. Duplicate `district_router` & physiological homeostasis trackers `d -> s*d + c`
    rw = psd["district_router.weight"]  # [D_old, in_dim]
    rw_rep = rw.unsqueeze(1).expand(D_old, s, rw.size(1)).clone()
    if router_sym_break_eps > 0.0:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        rms = float(rw.float().pow(2).mean().sqrt().clamp(min=1e-4).item())
        raw = torch.randn((D_old, s, rw.size(1)), generator=gen, dtype=torch.float32)
        raw = (raw - raw.mean(dim=1, keepdim=True)) * (float(router_sym_break_eps) * rms)
        rw_rep.add_(raw.to(device=rw.device, dtype=rw.dtype))
    dsd["district_router.weight"].copy_(rw_rep.reshape(D_new, rw.size(1)))

    if "district_router.bias" in psd and "district_router.bias" in dsd:
        rb = psd["district_router.bias"]
        dsd["district_router.bias"].copy_(rb.unsqueeze(1).expand(D_old, s).reshape(D_new))

    for hk in ("homeo_rate_ema", "homeo_bias", "homeo_score_mean_ema", "homeo_theta", "tick0_vres_alpha"):
        if hk in psd and hk in dsd:
            hv = psd[hk]
            dsd[hk].copy_(hv.unsqueeze(1).expand(D_old, s).reshape(D_new))
    if "lateral_excite_w" in psd and "lateral_excite_w" in dsd:
        dsd["lateral_excite_w"].copy_(
            _split_lateral_excite_w(
                psd["lateral_excite_w"],
                s=s,
                avalanche=bool(getattr(pcfg, "use_ti_avalanche_lateral", False)),
            )
        )

    if "postnatal_district_affinity" in psd and "postnatal_district_affinity" in dsd:
        if reset_hebbian_trackers:
            dsd["postnatal_district_affinity"].zero_()
        else:
            pda = psd["postnatal_district_affinity"]  # [V, D_old]
            dsd["postnatal_district_affinity"].copy_(
                pda.unsqueeze(2).expand(pda.size(0), D_old, s).reshape(pda.size(0), D_new)
            )

    daughter.load_state_dict(dsd, strict=True)
    invalidate_pure_territory_csr_cache()
    return daughter, {
        "op": f"mitosis_districts_{s}x",
        "factor": s,
        "parent_D": D_old,
        "daughter_D": D_new,
        "parent_k_active": int(pcfg.k_active_districts),
        "daughter_k_active": int(dcfg.k_active_districts),
        "parent_P_d": P_d_old,
        "daughter_P_d": P_d_new,
        "router_sym_break_eps": float(router_sym_break_eps),
    }


@torch.no_grad()
def mitosis_districts_2x(
    parent: WeaveCortex,
    generation_idx: int = 2,
    k_active_districts_daughter: Optional[int] = None,
    symmetry_break_eps: float = 0.0,
    col_align_rot_eps: float = 0.0,
    syn_asym_eps: float = 0.0,
    router_asym_eps: float = 0.0,
    double_k_grown: bool = True,
    reset_hebbian_trackers: bool = True,
    seed: int = 2026150,
) -> Tuple[WeaveCortex, Dict[str, Any]]:
    """Daughter-District Cayley 2-Cover Mitosis (`D -> 2*D`, `P -> 2*P`, `W -> 2*W`, keeping `P_d` fixed!).

    Maps each parent column `p = d_idx * P_d + c` (`d_idx in 0..D-1, c in 0..P_d-1`) to twin columns:
      - `p_even = (2 * d_idx) * P_d + c`     in daughter District `2 * d_idx`
      - `p_odd  = (2 * d_idx + 1) * P_d + c` in daughter District `2 * d_idx + 1`

    Supports BOTH `"uniform"` and `"slim_fast_fat_slow"` allometric cortical columns, AND:
      - **Mode A (Exact Zero-Shock Identity)**: `k_active_districts_daughter = 2 * parent.k_active_districts`,
        `double_k_grown=True`, `symmetry_break_eps=0.0`, `router_asym_eps=0.0` -> **Step-0 `Δloss == 0.0`
        (`max |Δlogit| <= 2e-5` in pure FP32)**!
      - **Mode B (`R147` Mild-Sparsity Sweet Spot, e.g. `D: 32 -> 64, k_active = 8 [12.5%]`)**:
        `k_active_districts_daughter = 8`, `generation_idx = 2 -> e_flip = 2 mod 3 == 2` (`cc == 1` single connected
        component after `184M -> 1B`'s 2 prior Cayley generations!), rescaling physiological `homeo_rate_ema`,
        `homeo_min_rate`, and `homeo_max_rate` cleanly to the daughter's active-district ratio.
    """
    pcfg = parent.cfg
    assert pcfg.d_pure_field == 0, f"Charter violation: parent d_pure_field={pcfg.d_pure_field} != 0"
    assert not bool(getattr(pcfg, "use_macrocolumn_shared_ffn", False)), (
        "mitosis_districts_2x requires use_macrocolumn_shared_ffn=False"
    )

    P = int(pcfg.num_columns)
    D = int(pcfg.n_districts)
    P_d = P // D
    W = int(pcfg.nodes_per_layer)
    d = int(pcfg.d_node)
    K = int(pcfg.k_grown_neurons)
    d_ca = int(pcfg.col_align_dim)
    assert W % P_d == 0, (
        f"mitosis_districts_2x requires L0 width W ({W}) to be a whole multiple of P_d ({P_d}) "
        f"so L0 columns [0..2*W) map bijectively onto daughter Districts [0..2*(W//P_d))."
    )

    new_D = 2 * D
    new_k_act = int(2 * pcfg.k_active_districts if k_active_districts_daughter is None else k_active_districts_daughter)
    assert 1 <= new_k_act <= new_D, f"Invalid k_active_districts_daughter={new_k_act} for new_D={new_D}"

    dcfg = copy.deepcopy(pcfg)
    dcfg.nodes_per_layer = 2 * W
    dcfg.rich_club_hubs = int(pcfg.rich_club_hubs) * 2
    dcfg.n_districts = new_D
    dcfg.k_active_districts = new_k_act
    dcfg.k_grown_neurons = 2 * K if double_k_grown else K
    if str(getattr(pcfg, "allometric_ffn_mode", "uniform")) == "slim_fast_fat_slow":
        p_allo = pcfg.resolve_allometric_ffn_geometry()
        dcfg.allometric_fast_frac = float(p_allo["p_fast"]) / float(P)
        dcfg.d_ff_fast_override = int(p_allo["d_ff_fast"])
        dcfg.d_ff_slow_override = int(p_allo["d_ff_slow"])

    # Recompute physiological homeostasis rate bounds for the new active-district fraction `r_act_d = new_k_act / new_D`
    r_act_p = float(pcfg.k_active_districts) / float(D)
    r_act_d = float(new_k_act) / float(new_D)
    if abs(r_act_d - r_act_p) > 1e-9:
        dcfg.homeo_min_rate = round(0.32 * r_act_d, 4)
        mult_max = 2.2 if bool(getattr(dcfg, "use_damped_homeostasis", False)) else 2.4
        dcfg.homeo_max_rate = min(0.85, round(mult_max * r_act_d, 4))

    dev = next(parent.parameters()).device
    daughter = WeaveCortex(dcfg).to(device=dev)

    psd = parent.state_dict()
    dsd = daughter.state_dict()

    p_arange = torch.arange(P, device=dev, dtype=torch.long)
    d_idx_col = torch.div(p_arange, P_d, rounding_mode="floor")
    c_in_d = p_arange % P_d
    even_idx = (2 * d_idx_col) * P_d + c_in_d
    odd_idx = (2 * d_idx_col + 1) * P_d + c_in_d

    district_and_column_special = {
        "in_nbrs",
        "out_nbrs",
        "bg_high",
        "l0_in.weight",
        "l0_in.bias",
        "ptr_to_l0.weight",
        "ptr_to_l0.bias",
        "err_inject_l0.weight",
        "err_inject_l0.bias",
        "cort_axon_coord",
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
        "mlp_gu_fast",
        "mlp_down_fast",
        "mlp_gu_slow",
        "mlp_down_slow",
        "col_align",
        "aligned_ctrl_proj.weight",
        "topdown_ctx_pred.weight",
        "district_router.weight",
        "district_router.bias",
        "homeo_rate_ema",
        "homeo_bias",
        "homeo_score_mean_ema",
        "homeo_theta",
        "lateral_excite_w",
        "tick0_vres_alpha",
        "cort_mem_write",
        "cort_mem_read",
        "cort_mem_decay_logit",
        "cort_mem_gate.weight",
        "cort_mem_gate.bias",
        "grown_ter_ids",
        "birth_ter_ids_snapshot",
        "grown_syn_w",
        "mirror_in_proj.weight",
        "mirror_in_proj.bias",
        "postnatal_district_affinity",
        "postnatal_col_affinity",
        "postnatal_chan_affinity",
        "postnatal_tok_counts",
        "postnatal_col_chan_profile",
        "concept_myelinated",
        "concept_migrated_slots_total",
        "birth_in_nbrs_snapshot",
        "wm_edge_util_ema",
        "wm_col_sketch_ema",
        "wm_edge_rewire_count",
        "wm_edge_myelinated",
    }
    for k, v in psd.items():
        if k not in district_and_column_special and k in dsd:
            assert dsd[k].shape == v.shape, f"Unexpected shape mismatch for key {k}: {dsd[k].shape} vs {v.shape}"
            dsd[k].copy_(v)

    # 2. Split `[P, ...]` per-column tensors onto `(even_idx[p], odd_idx[p])`
    per_col_keys = [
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
        "col_align",
    ]
    if pcfg.use_cortical_cross_token_memory:
        per_col_keys.extend(["cort_mem_write", "cort_mem_read", "cort_mem_decay_logit"])

    sym_break_keys = {"mlp_gu", "mlp_gu_fast", "mlp_gu_slow", "gru_w", "dend_u"}
    for idx_k, k in enumerate(per_col_keys):
        if k not in psd:
            continue
        pv = psd[k]
        out_t = torch.empty((2 * P, *pv.shape[1:]), device=pv.device, dtype=pv.dtype)
        if symmetry_break_eps > 0.0 and k in sym_break_keys:
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1000 * (generation_idx + 1) + idx_k)
            rms = float(pv.float().pow(2).mean().sqrt().clamp(min=1e-4).item())
            noise = torch.randn(pv.shape, generator=gen, dtype=torch.float32).to(device=pv.device, dtype=pv.dtype) * (
                float(symmetry_break_eps) * rms
            )
            out_t.index_copy_(0, even_idx, pv + noise)
            out_t.index_copy_(0, odd_idx, pv - noise)
        else:
            out_t.index_copy_(0, even_idx, pv)
            out_t.index_copy_(0, odd_idx, pv)
        dsd[k].copy_(out_t)

    if "mlp_gu_fast" in psd and "mlp_gu_fast" in dsd:
        p_fast = psd["mlp_gu_fast"].size(0)
        p_slow = psd["mlp_gu_slow"].size(0)
        even_f, odd_f = even_idx[:p_fast], odd_idx[:p_fast]
        even_s, odd_s = even_idx[p_fast:] - (2 * p_fast), odd_idx[p_fast:] - (2 * p_fast)
        for off_idx, (k_zone, i_ev, i_od, n_rows) in enumerate((
            ("mlp_gu_fast", even_f, odd_f, p_fast),
            ("mlp_down_fast", even_f, odd_f, p_fast),
            ("mlp_gu_slow", even_s, odd_s, p_slow),
            ("mlp_down_slow", even_s, odd_s, p_slow),
        )):
            pv = psd[k_zone]
            assert pv.size(0) == n_rows
            out_z = torch.empty((2 * n_rows, *pv.shape[1:]), device=pv.device, dtype=pv.dtype)
            if symmetry_break_eps > 0.0 and k_zone in sym_break_keys:
                gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1100 * (generation_idx + 1) + off_idx)
                rms = float(pv.float().pow(2).mean().sqrt().clamp(min=1e-4).item())
                noise = torch.randn(pv.shape, generator=gen, dtype=torch.float32).to(device=pv.device, dtype=pv.dtype) * (
                    float(symmetry_break_eps) * rms
                )
                out_z.index_copy_(0, i_ev, pv + noise)
                out_z.index_copy_(0, i_od, pv - noise)
            else:
                out_z.index_copy_(0, i_ev, pv)
                out_z.index_copy_(0, i_od, pv)
            dsd[k_zone].copy_(out_z)

    if col_align_rot_eps > 0.0:
        q_plus, q_minus = _cayley_orthogonal_pair(
            P, d, eps=float(col_align_rot_eps), seed=int(seed) + 7777 * (generation_idx + 1), device=dev
        )
        ca_p = psd["col_align"].float()
        ca_out = torch.empty((2 * P, d, d_ca), device=dev, dtype=psd["col_align"].dtype)
        ca_out.index_copy_(0, even_idx, torch.bmm(q_plus, ca_p).to(dtype=ca_out.dtype))
        ca_out.index_copy_(0, odd_idx, torch.bmm(q_minus, ca_p).to(dtype=ca_out.dtype))
        dsd["col_align"].copy_(ca_out)

    # 3. Split `cort_mem_gate` (`[P, d_embed]` & `[P]`)
    if pcfg.use_cortical_cross_token_memory and "cort_mem_gate.weight" in psd:
        w_cm = psd["cort_mem_gate.weight"]
        b_cm = psd["cort_mem_gate.bias"]
        w_cm_out = torch.empty((2 * P, w_cm.size(1)), device=w_cm.device, dtype=w_cm.dtype)
        b_cm_out = torch.empty((2 * P,), device=b_cm.device, dtype=b_cm.dtype)
        w_cm_out.index_copy_(0, even_idx, w_cm)
        w_cm_out.index_copy_(0, odd_idx, w_cm)
        b_cm_out.index_copy_(0, even_idx, b_cm)
        b_cm_out.index_copy_(0, odd_idx, b_cm)
        dsd["cort_mem_gate.weight"].copy_(w_cm_out)
        dsd["cort_mem_gate.bias"].copy_(b_cm_out)

    # 4. Split `bg_high [bg_rank, P*d] -> [bg_rank, 2*P*d]` and `cort_axon_coord [P*d, D_sym] -> [2*P*d, D_sym]`
    bg_p = psd["bg_high"].view(pcfg.bg_rank, P, d)
    bg_out = torch.empty((pcfg.bg_rank, 2 * P, d), device=bg_p.device, dtype=bg_p.dtype)
    bg_out.index_copy_(1, even_idx, bg_p)
    bg_out.index_copy_(1, odd_idx, bg_p)
    dsd["bg_high"].copy_(bg_out.reshape(pcfg.bg_rank, 2 * P * d))

    ax_p = psd["cort_axon_coord"].view(P, d, -1)
    ax_out = torch.empty((2 * P, d, ax_p.size(-1)), device=ax_p.device, dtype=ax_p.dtype)
    ax_out.index_copy_(0, even_idx, ax_p)
    ax_out.index_copy_(0, odd_idx, ax_p)
    dsd["cort_axon_coord"].copy_(ax_out.reshape(2 * P * d, ax_p.size(-1)))

    # 5. Split L0 injection linear layers (`l0_in`, `ptr_to_l0`, `err_inject_l0`) onto `even_idx[:W], odd_idx[:W] in [0..2*W)`
    even_l0 = even_idx[:W]
    odd_l0 = odd_idx[:W]
    assert int(even_l0.max().item()) < 2 * W and int(odd_l0.max().item()) < 2 * W
    for lk in ("l0_in", "ptr_to_l0", "err_inject_l0"):
        wk = f"{lk}.weight"
        if wk in psd and wk in dsd:
            pw = psd[wk].view(W, d, -1)
            dw = torch.empty((2 * W, d, pw.size(-1)), device=pw.device, dtype=pw.dtype)
            dw.index_copy_(0, even_l0, pw)
            dw.index_copy_(0, odd_l0, pw)
            dsd[wk].copy_(dw.reshape(2 * W * d, pw.size(-1)))
        bk = f"{lk}.bias"
        if bk in psd and bk in dsd:
            pb = psd[bk].view(W, d)
            db = torch.empty((2 * W, d), device=pb.device, dtype=pb.dtype)
            db.index_copy_(0, even_l0, pb)
            db.index_copy_(0, odd_l0, pb)
            dsd[bk].copy_(db.reshape(2 * W * d))

    # 6. Split District-Level Controllers & Homeostasis (`D -> 2*D`)
    # `aligned_ctrl_proj.weight`: `[d, D*d_ca] -> [d, 2*D*d_ca]` with 0.5x per daughter twin district -> exact sum!
    w_acp = psd["aligned_ctrl_proj.weight"].view(d, D, d_ca)
    dsd["aligned_ctrl_proj.weight"].copy_(
        (w_acp.float() * 0.5).to(dtype=w_acp.dtype).unsqueeze(2).expand(d, D, 2, d_ca).reshape(d, new_D * d_ca)
    )
    if "topdown_ctx_pred.weight" in psd and "topdown_ctx_pred.weight" in dsd:
        w_td = psd["topdown_ctx_pred.weight"].view(pcfg.d_embed, D, d_ca)
        dsd["topdown_ctx_pred.weight"].copy_(
            (w_td.float() * 0.5).to(dtype=w_td.dtype).unsqueeze(2).expand(pcfg.d_embed, D, 2, d_ca).reshape(pcfg.d_embed, new_D * d_ca)
        )

    w_dr = psd["district_router.weight"]  # [D, ctrl_d]
    b_dr = psd["district_router.bias"]    # [D]
    w_dr_rep = w_dr.unsqueeze(1).expand(D, 2, w_dr.size(1)).reshape(new_D, w_dr.size(1)).clone()
    if abs(float(router_asym_eps)) > 0.0:
        gen_r = torch.Generator(device="cpu").manual_seed(int(seed) + 4242)
        rms_dr = float(w_dr.float().pow(2).mean().sqrt().clamp(min=1e-4).item())
        r_noise = torch.randn(w_dr.shape, generator=gen_r, dtype=torch.float32).to(device=w_dr.device, dtype=w_dr.dtype) * (
            float(router_asym_eps) * rms_dr
        )
        w_dr_rep[0::2].add_(r_noise)
        w_dr_rep[1::2].sub_(r_noise)
    dsd["district_router.weight"].copy_(w_dr_rep)
    dsd["district_router.bias"].copy_(b_dr.unsqueeze(1).expand(D, 2).reshape(new_D))

    if "homeo_bias" in psd and "homeo_bias" in dsd:
        hb = psd["homeo_bias"]
        dsd["homeo_bias"].copy_(hb.unsqueeze(1).expand(D, 2).reshape(new_D))
    if "homeo_score_mean_ema" in psd and "homeo_score_mean_ema" in dsd:
        hm = psd["homeo_score_mean_ema"]
        dsd["homeo_score_mean_ema"].copy_(hm.unsqueeze(1).expand(D, 2).reshape(new_D))
    if "homeo_rate_ema" in psd and "homeo_rate_ema" in dsd:
        hr_scale = r_act_d / max(1e-8, r_act_p)
        hr = (psd["homeo_rate_ema"].float() * hr_scale).to(dtype=psd["homeo_rate_ema"].dtype)
        dsd["homeo_rate_ema"].copy_(hr.unsqueeze(1).expand(D, 2).reshape(new_D))
    if "tick0_vres_alpha" in psd and "tick0_vres_alpha" in dsd:
        va = psd["tick0_vres_alpha"]
        dsd["tick0_vres_alpha"].copy_(va.unsqueeze(1).expand(D, 2).reshape(new_D))
    if "homeo_theta" in psd and "homeo_theta" in dsd:
        ht = psd["homeo_theta"]
        dsd["homeo_theta"].copy_(ht.unsqueeze(1).expand(D, 2).reshape(new_D))
    if "lateral_excite_w" in psd and "lateral_excite_w" in dsd:
        dsd["lateral_excite_w"].copy_(
            _split_lateral_excite_w(
                psd["lateral_excite_w"],
                s=2,
                avalanche=bool(getattr(pcfg, "use_ti_avalanche_lateral", False)),
            )
        )

    # 7. 3rd-Gen Cyclic-Edge Cayley 2-Cover Wiring (`e_flip = generation_idx % 3`)
    e_flip = int(generation_idx) % 3
    even_np = even_idx.detach().cpu().numpy().astype(np.int64)
    odd_np = odd_idx.detach().cpu().numpy().astype(np.int64)
    p_in = psd["in_nbrs"].detach().cpu().numpy().astype(np.int64)
    d_in = np.zeros((2 * P, 3), dtype=np.int64)
    for p in range(P):
        pe = int(even_np[p])
        po = int(odd_np[p])
        for e in range(3):
            q = int(p_in[p, e])
            qe = int(even_np[q])
            qo = int(odd_np[q])
            if e == e_flip:
                d_in[pe, e] = qo
                d_in[po, e] = qe
            else:
                d_in[pe, e] = qe
                d_in[po, e] = qo

    out_lists: List[List[int]] = [[] for _ in range(2 * P)]
    for dst_p in range(2 * P):
        for e in range(3):
            out_lists[int(d_in[dst_p, e])].append(dst_p)
    d_out = np.zeros((2 * P, 3), dtype=np.int64)
    for src_q in range(2 * P):
        outs = out_lists[src_q]
        assert len(outs) >= 1, f"Dead-end column {src_q} after mitosis_districts_2x!"
        for e in range(3):
            d_out[src_q, e] = outs[e % len(outs)]

    dsd["in_nbrs"].copy_(torch.from_numpy(d_in).to(device=dsd["in_nbrs"].device, dtype=dsd["in_nbrs"].dtype))
    dsd["out_nbrs"].copy_(torch.from_numpy(d_out).to(device=dsd["out_nbrs"].device, dtype=dsd["out_nbrs"].dtype))

    # 7b. R157 Dynamic White Matter per-column buffers (`[P, ...]` -> `[2P, ...]`)
    if "birth_in_nbrs_snapshot" in psd and "birth_in_nbrs_snapshot" in dsd:
        dsd["birth_in_nbrs_snapshot"].copy_(
            _cayley_2cover_edge_table(psd["birth_in_nbrs_snapshot"], even_np, odd_np, e_flip)
        )
    for wk in ("wm_edge_util_ema", "wm_col_sketch_ema", "wm_edge_rewire_count", "wm_edge_myelinated"):
        if wk in psd and wk in dsd:
            pw = psd[wk]
            dw = torch.empty((2 * P, *pw.shape[1:]), device=pw.device, dtype=pw.dtype)
            dw.index_copy_(0, even_idx, pw)
            dw.index_copy_(0, odd_idx, pw)
            dsd[wk].copy_(dw)

    # 8. Headless Local Territory (`grown_ter_ids`, `grown_syn_w`) + Sensorimotor Mirror (`mirror_in_proj`)
    old_ter = psd["grown_ter_ids"]  # [V, K]
    p_col = torch.div(old_ter, d, rounding_mode="floor")
    j_dim = old_ter % d
    p_even_ter = even_idx[p_col]
    p_odd_ter = odd_idx[p_col]
    old_syn_w = psd["grown_syn_w"]

    if double_k_grown:
        new_ter = torch.empty((pcfg.vocab_size, 2 * K), device=old_ter.device, dtype=old_ter.dtype)
        new_ter[:, 0::2] = p_even_ter * d + j_dim
        new_ter[:, 1::2] = p_odd_ter * d + j_dim
        dsd["grown_ter_ids"].copy_(new_ter)
        dsd["birth_ter_ids_snapshot"].copy_(new_ter)

        new_syn_w = torch.empty((pcfg.vocab_size, 2 * K), device=old_syn_w.device, dtype=old_syn_w.dtype)
        if abs(float(syn_asym_eps)) > 0.0:
            asym = float(syn_asym_eps)
            assert abs(asym) < 0.45, f"syn_asym_eps={asym} out of safe range (-0.45, 0.45)"
            slot_sign = torch.tensor(
                [1.0 if (ki % 2 == 0) else -1.0 for ki in range(K)],
                device=old_syn_w.device,
                dtype=torch.float32,
            ).unsqueeze(0)
            new_syn_w[:, 0::2] = (old_syn_w.float() * (0.5 + asym * slot_sign)).to(dtype=old_syn_w.dtype)
            new_syn_w[:, 1::2] = (old_syn_w.float() * (0.5 - asym * slot_sign)).to(dtype=old_syn_w.dtype)
        else:
            new_syn_w[:, 0::2] = old_syn_w * 0.5
            new_syn_w[:, 1::2] = old_syn_w * 0.5
        dsd["grown_syn_w"].copy_(new_syn_w)

        if pcfg.use_sensorimotor_mirror_territory and "mirror_in_proj.weight" in psd:
            mw = psd["mirror_in_proj.weight"]
            mb = psd["mirror_in_proj.bias"]
            dsd["mirror_in_proj.weight"].copy_(mw.unsqueeze(1).expand(K, 2, mw.size(1)).reshape(2 * K, mw.size(1)))
            dsd["mirror_in_proj.bias"].copy_(mb.unsqueeze(1).expand(K, 2).reshape(2 * K))
    else:
        choose_odd = (torch.arange(K, device=old_ter.device) % 2 == 1).unsqueeze(0)
        p_sel = torch.where(choose_odd, p_odd_ter, p_even_ter)
        new_ter = p_sel * d + j_dim
        dsd["grown_ter_ids"].copy_(new_ter)
        dsd["birth_ter_ids_snapshot"].copy_(new_ter)
        dsd["grown_syn_w"].copy_(old_syn_w)
        if pcfg.use_sensorimotor_mirror_territory and "mirror_in_proj.weight" in psd:
            dsd["mirror_in_proj.weight"].copy_(psd["mirror_in_proj.weight"])
            dsd["mirror_in_proj.bias"].copy_(psd["mirror_in_proj.bias"])

    # 9. Postnatal Hebbian affinity trackers
    if reset_hebbian_trackers:
        for bk in (
            "postnatal_district_affinity",
            "postnatal_col_affinity",
            "postnatal_chan_affinity",
            "postnatal_tok_counts",
            "postnatal_col_chan_profile",
            "concept_migrated_slots_total",
        ):
            if bk in dsd:
                dsd[bk].zero_()
        if "concept_myelinated" in dsd:
            dsd["concept_myelinated"].fill_(False)
    else:
        for bk in ("postnatal_chan_affinity", "postnatal_tok_counts", "concept_myelinated", "concept_migrated_slots_total"):
            if bk in psd and bk in dsd:
                dsd[bk].copy_(psd[bk])
        if "postnatal_district_affinity" in psd and "postnatal_district_affinity" in dsd:
            pda = psd["postnatal_district_affinity"]
            dsd["postnatal_district_affinity"].copy_(pda.unsqueeze(2).expand(pda.size(0), D, 2).reshape(pda.size(0), new_D))
        if "postnatal_col_affinity" in psd and "postnatal_col_affinity" in dsd:
            pca = psd["postnatal_col_affinity"]
            pca_out = torch.empty((pca.size(0), 2 * P), device=pca.device, dtype=pca.dtype)
            pca_out.index_copy_(1, even_idx, pca)
            pca_out.index_copy_(1, odd_idx, pca)
            dsd["postnatal_col_affinity"].copy_(pca_out)
        if "postnatal_col_chan_profile" in psd and "postnatal_col_chan_profile" in dsd:
            pcp = psd["postnatal_col_chan_profile"]
            pcp_out = torch.empty((2 * P, pcp.size(1)), device=pcp.device, dtype=pcp.dtype)
            pcp_out.index_copy_(0, even_idx, pcp)
            pcp_out.index_copy_(0, odd_idx, pcp)
            dsd["postnatal_col_chan_profile"].copy_(pcp_out)

    daughter.load_state_dict(dsd, strict=True)
    invalidate_pure_territory_csr_cache()

    topo_info = audit_directed_cortical_topology(daughter.in_nbrs)
    ter_cpu = daughter.grown_ter_ids.detach().cpu()
    sorted_ter, _ = torch.sort(ter_cpu, dim=-1)
    dup_slots = int((sorted_ter[:, 1:] == sorted_ter[:, :-1]).sum().item())
    min_ter = int(ter_cpu.min().item())
    max_ter = int(ter_cpu.max().item())
    assert dup_slots == 0, f"mitosis_districts_2x produced {dup_slots} duplicate territory neurons!"
    assert min_ter >= (2 * W * d) and max_ter < (2 * P * d), (
        f"Territory ID out of non-L0 bounds [{2*W*d}, {2*P*d}): [{min_ter}, {max_ter}]"
    )

    info = {
        "op": "mitosis_districts_2x",
        "generation_idx": int(generation_idx),
        "e_flip": int(e_flip),
        "parent_P": P,
        "daughter_P": 2 * P,
        "parent_D": D,
        "daughter_D": new_D,
        "P_d": P_d,
        "parent_k_active": int(pcfg.k_active_districts),
        "daughter_k_active": new_k_act,
        "daughter_active_district_pct": round(100.0 * r_act_d, 3),
        "parent_k_grown": K,
        "daughter_k_grown": int(dcfg.k_grown_neurons),
        "symmetry_break_eps": float(symmetry_break_eps),
        "col_align_rot_eps": float(col_align_rot_eps),
        "syn_asym_eps": float(syn_asym_eps),
        "router_asym_eps": float(router_asym_eps),
        "double_k_grown": bool(double_k_grown),
        "duplicate_territory_slots": dup_slots,
        "topology": topo_info,
    }
    return daughter, info


@torch.no_grad()
def mitosis_districts_4x(
    parent: WeaveCortex,
    generation_idx: int = 2,
    k_active_districts_daughter: Optional[int] = None,
    symmetry_break_eps: float = 0.0,
    col_align_rot_eps: float = 0.0,
    syn_asym_eps: float = 0.0,
    router_asym_eps: float = 0.0,
    double_k_grown: bool = True,
    reset_hebbian_trackers: bool = True,
    seed: int = 2026155,
) -> Tuple[WeaveCortex, Dict[str, Any]]:
    """Two-generation Daughter-District Cayley 4-Cover Mitosis (`D -> 4*D`, `P -> 4*P`, `W -> 4*W`, keeping `P_d` fixed)
    with Step-0 `Δloss == 0.0` (`< 1e-5` in FP32)!"""
    mid_k = None if k_active_districts_daughter is None else max(1, int(k_active_districts_daughter) // 2)
    mid, _ = mitosis_districts_2x(
        parent,
        generation_idx=generation_idx,
        k_active_districts_daughter=mid_k,
        symmetry_break_eps=0.0,
        col_align_rot_eps=0.0,
        syn_asym_eps=0.0,
        router_asym_eps=0.0,
        double_k_grown=double_k_grown,
        reset_hebbian_trackers=reset_hebbian_trackers,
        seed=seed,
    )
    daughter, info2 = mitosis_districts_2x(
        mid,
        generation_idx=generation_idx + 1,
        k_active_districts_daughter=k_active_districts_daughter,
        symmetry_break_eps=symmetry_break_eps,
        col_align_rot_eps=col_align_rot_eps,
        syn_asym_eps=syn_asym_eps,
        router_asym_eps=router_asym_eps,
        double_k_grown=double_k_grown,
        reset_hebbian_trackers=reset_hebbian_trackers,
        seed=seed + 1,
    )
    info2["op"] = "mitosis_districts_4x"
    info2["parent_P"] = int(parent.cfg.num_columns)
    info2["parent_D"] = int(parent.cfg.n_districts)
    info2["parent_k_active"] = int(parent.cfg.k_active_districts)
    info2["parent_k_grown"] = int(parent.cfg.k_grown_neurons)
    return daughter, info2


@torch.no_grad()
def measure_daughter_district_differentiation(model: WeaveCortex) -> Dict[str, Any]:
    """Measures cosine similarity between twin columns `(2*d_idx)*P_d + c` and `(2*d_idx+1)*P_d + c`
    produced by `mitosis_districts_2x`, plus twin rows of `district_router.weight`."""
    P = int(model.cfg.num_columns)
    D = int(model.cfg.n_districts)
    P_d = P // D
    assert D % 2 == 0, f"Expected even D for daughter-district differentiation, got {D}"
    p_half = P // 2
    ref_dev = model.gru_w.device
    p_arange = torch.arange(p_half, device=ref_dev, dtype=torch.long)
    d_idx = torch.div(p_arange, P_d, rounding_mode="floor")
    c_in_d = p_arange % P_d
    even_idx = (2 * d_idx) * P_d + c_in_d
    odd_idx = (2 * d_idx + 1) * P_d + c_in_d

    out: Dict[str, Any] = {"num_twin_column_pairs": p_half, "num_twin_district_pairs": D // 2}
    for name in ("mlp_gu", "mlp_down", "gru_w", "dend_u", "col_align"):
        t_raw = getattr(model, name, None)
        if t_raw is None:
            continue
        t = t_raw.detach().float()
        even = t.index_select(0, even_idx).reshape(p_half, -1)
        odd = t.index_select(0, odd_idx).reshape(p_half, -1)
        cos = F.cosine_similarity(even, odd, dim=-1, eps=1e-8)
        out[name] = {
            "mean_cos": round(float(cos.mean().item()), 5),
            "min_cos": round(float(cos.min().item()), 5),
            "max_cos": round(float(cos.max().item()), 5),
            "frac_below_0_99": round(float((cos < 0.99).float().mean().item()), 4),
            "frac_below_0_95": round(float((cos < 0.95).float().mean().item()), 4),
        }
    if getattr(model, "mlp_gu_fast", None) is not None and getattr(model, "mlp_gu_slow", None) is not None:
        pf_half = int(model.mlp_gu_fast.size(0)) // 2
        ps_half = int(model.mlp_gu_slow.size(0)) // 2
        ev_f, od_f = even_idx[:pf_half], odd_idx[:pf_half]
        ev_s = even_idx[pf_half:] - int(model.mlp_gu_fast.size(0))
        od_s = odd_idx[pf_half:] - int(model.mlp_gu_fast.size(0))
        for name_z, idx_ev, idx_od, n_h in (
            ("mlp_gu_fast", ev_f, od_f, pf_half),
            ("mlp_down_fast", ev_f, od_f, pf_half),
            ("mlp_gu_slow", ev_s, od_s, ps_half),
            ("mlp_down_slow", ev_s, od_s, ps_half),
        ):
            t_z = getattr(model, name_z, None)
            if t_z is None or n_h <= 0:
                continue
            tz = t_z.detach().float()
            cos_z = F.cosine_similarity(tz.index_select(0, idx_ev).reshape(n_h, -1), tz.index_select(0, idx_od).reshape(n_h, -1), dim=-1, eps=1e-8)
            out[name_z] = {
                "mean_cos": round(float(cos_z.mean().item()), 5),
                "min_cos": round(float(cos_z.min().item()), 5),
                "max_cos": round(float(cos_z.max().item()), 5),
                "frac_below_0_99": round(float((cos_z < 0.99).float().mean().item()), 4),
                "frac_below_0_95": round(float((cos_z < 0.95).float().mean().item()), 4),
            }
    dr_w = model.district_router.weight.detach().float()
    dr_cos = F.cosine_similarity(dr_w[0::2], dr_w[1::2], dim=-1, eps=1e-8)
    out["district_router"] = {
        "mean_cos": round(float(dr_cos.mean().item()), 5),
        "min_cos": round(float(dr_cos.min().item()), 5),
        "max_cos": round(float(dr_cos.max().item()), 5),
        "frac_below_0_99": round(float((dr_cos < 0.99).float().mean().item()), 4),
    }
    return out


@torch.no_grad()
def measure_twin_differentiation(model: WeaveCortex) -> Dict[str, Any]:
    """Measures cosine similarity between adjacent twin daughter columns `{2p, 2p+1}` across key cortical weights.
    `cos == 1.0` means symmetry-locked; lower cosine indicates healthy post-mitosis functional differentiation."""
    P = int(model.cfg.num_columns)
    assert P % 2 == 0, f"Expected even P for twin differentiation, got {P}"
    out: Dict[str, Any] = {"num_twin_pairs": P // 2}
    for name in (
        "mlp_gu",
        "mlp_down",
        "mlp_gu_fast",
        "mlp_down_fast",
        "mlp_gu_slow",
        "mlp_down_slow",
        "gru_w",
        "dend_u",
        "col_align",
    ):
        t_raw = getattr(model, name, None)
        if t_raw is None:
            continue
        t = t_raw.detach().float()
        n_pairs = t.size(0) // 2
        if n_pairs <= 0:
            continue
        even = t[0::2][:n_pairs].reshape(n_pairs, -1)
        odd = t[1::2][:n_pairs].reshape(n_pairs, -1)
        cos = F.cosine_similarity(even, odd, dim=-1, eps=1e-8)
        out[name] = {
            "mean_cos": round(float(cos.mean().item()), 5),
            "min_cos": round(float(cos.min().item()), 5),
            "max_cos": round(float(cos.max().item()), 5),
            "frac_below_0_99": round(float((cos < 0.99).float().mean().item()), 4),
            "frac_below_0_95": round(float((cos < 0.95).float().mean().item()), 4),
        }
    return out


def audit_mitosis_zero_shock_parity(
    parent: WeaveCortex,
    daughter: WeaveCortex,
    dev: torch.device,
    bsz: int = 2,
    seq_len: int = 32,
    seed: int = 2026136,
    run_full_gates: bool = True,
) -> Dict[str, Any]:
    """Strict pure-FP32 (`allow_tf32=False`) Step-0 functional equivalence audit between parent and daughter,
    plus optional Gate 2A (FP32 Turbo grad parity) and Gate 2B (O(1) incremental step parity) on daughter."""
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_dn = torch.backends.cudnn.allow_tf32
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        V = int(parent.cfg.vocab_size)
        xb = torch.randint(32, min(V, 256), (bsz, seq_len), generator=gen).to(dev)
        yb = torch.randint(32, min(V, 256), (bsz, seq_len), generator=gen).to(dev)

        parent.eval()
        daughter.eval()
        with torch.no_grad():
            _, loss_p = parent(xb, yb, use_turbo=False, override_dtype=torch.float32)
            _, loss_d = daughter(xb, yb, use_turbo=False, override_dtype=torch.float32)

            # Also compare exact token-by-token O(1) logits at every position!
            st_p = parent.init_state(bsz, dev, dtype=torch.float32)
            st_d = daughter.init_state(bsz, dev, dtype=torch.float32)
            max_logit_diff = 0.0
            argmax_match = 0
            argmax_total = 0
            for t in range(min(seq_len, 16)):
                lg_p, st_p, _ = parent.forward_step(xb[:, t], st_p, override_dtype=torch.float32)
                lg_d, st_d, _ = daughter.forward_step(xb[:, t], st_d, override_dtype=torch.float32)
                diff = float((lg_p.float() - lg_d.float()).abs().max().item())
                if diff > max_logit_diff:
                    max_logit_diff = diff
                argmax_match += int((lg_p.argmax(dim=-1) == lg_d.argmax(dim=-1)).sum().item())
                argmax_total += bsz

        rep: Dict[str, Any] = {
            "parent_fp32_loss": round(float(loss_p.item()), 6),
            "daughter_fp32_loss": round(float(loss_d.item()), 6),
            "abs_loss_diff": float(abs(float(loss_p.item()) - float(loss_d.item()))),
            "max_logit_abs_diff": float(max_logit_diff),
            "argmax_match_pct": round(100.0 * float(argmax_match) / float(max(1, argmax_total)), 2),
            "daughter_topology": audit_directed_cortical_topology(daughter.in_nbrs),
            "daughter_d_pure_field": int(daughter.cfg.d_pure_field),
            "daughter_non_l0_neurons": int((daughter.cfg.num_columns - daughter.cfg.nodes_per_layer) * daughter.cfg.d_node),
            "vocab_size": int(V),
        }

        if run_full_gates:
            g2a = verify_weave_cortex_fp32_parity(daughter, dev, bsz=2, seq_len=32, include_topdown_aux=True)
            g2b = verify_weave_cortex_o1_step_parity(daughter, dev, bsz=2, seq_len=16)
            rep["gate2a_fp32"] = g2a
            rep["gate2b_o1_step"] = g2b
            rep["gates_passed"] = bool(
                g2a["fp32_loss_diff"] < 2e-5
                and g2a["fp32_grad_cos_all"] > 0.9999
                and g2a["zero_unused_trainable_params"]
                and g2b["passed"]
                and g2b["max_logit_abs_diff"] < 1e-5
            )
        return rep
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_dn
