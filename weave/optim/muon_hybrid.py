r"""Batched 3D/2D Newton-Schulz `WeaveMuonHybridOptimizer` and State Serialization Helpers (`weave/optim/muon_hybrid.py`)."""

from __future__ import annotations

import math
import os
import socket
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from weave.optim.muon_triton import (
    has_triton_muon,
    muon_div_norm_bf16_inplace,
    muon_post_ns5_update_fp32,
    muon_pre_ns5_pack_bf16,
    triton_ns5_bf16,
)


def _use_triton_muon() -> bool:
    return has_triton_muon() and os.environ.get("WEAVE_TRITON_MUON", "1").strip() not in ("0", "false", "False", "no")

# Process-level cache for intra-node NVLink Muon sharding group:
# `(world_group_ref, local_group_or_None, local_world_size, local_rank)`.
_MUON_LOCAL_PG_STATE: Optional[Tuple[Any, Optional[Any], int, int]] = None


def _get_muon_local_process_group() -> Tuple[Optional[Any], int, int]:
    """Returns `(local_group, local_world_size, local_rank)` for intra-node Muon sharding.

    - Single-node (all ranks share 1 hostname): returns `(None, world_size, rank)` (default WORLD group, zero overhead).
    - Multi-node (e.g. 2x8 / 4x8 / 8x8 DDP): deterministically creates one process group per sorted hostname across ALL
      ranks in identical order (deadlock-free) and caches the calling rank's intra-node group, eliminating 100% of
      cross-node InfiniBand `all_gather` traffic in Muon!
    - Single-GPU-per-node (`local_world_size == 1`): returns `(None, 1, 0)` so caller takes the zero-comm local path.
    - Cache is keyed by `dist.group.WORLD` object identity so re-init cleanly rebuilds."""
    global _MUON_LOCAL_PG_STATE
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return None, 1, 0
    world_pg = torch.distributed.group.WORLD
    world_size = torch.distributed.get_world_size()
    if world_size <= 1:
        return None, 1, 0

    if _MUON_LOCAL_PG_STATE is not None and _MUON_LOCAL_PG_STATE[0] is world_pg:
        return _MUON_LOCAL_PG_STATE[1], _MUON_LOCAL_PG_STATE[2], _MUON_LOCAL_PG_STATE[3]

    node_id = os.environ.get("WEAVE_MUON_NODE_ID_OVERRIDE", "").strip() or socket.gethostname()
    my_global_rank = torch.distributed.get_rank()
    gathered: list[Optional[Tuple[str, int]]] = [None] * world_size
    torch.distributed.all_gather_object(gathered, (node_id, my_global_rank))

    node_to_ranks: Dict[str, list[int]] = {}
    for item in gathered:
        assert item is not None
        nid, gr = item
        node_to_ranks.setdefault(str(nid), []).append(int(gr))

    if len(node_to_ranks) == 1:
        my_pg: Optional[Any] = None
        my_local_ws = world_size
        my_local_rank = my_global_rank
    else:
        my_pg = None
        my_local_ws = 1
        my_local_rank = 0
        for nid in sorted(node_to_ranks.keys()):
            node_ranks = sorted(node_to_ranks[nid])
            if len(node_ranks) > 1:
                pg = torch.distributed.new_group(ranks=node_ranks)
                if my_global_rank in node_ranks:
                    my_pg = pg
                    my_local_ws = len(node_ranks)
                    my_local_rank = node_ranks.index(my_global_rank)
            elif my_global_rank == node_ranks[0]:
                my_pg = None
                my_local_ws = 1
                my_local_rank = 0

    _MUON_LOCAL_PG_STATE = (world_pg, my_pg, my_local_ws, my_local_rank)
    return my_pg, my_local_ws, my_local_rank


# ==============================================================================
# 1. Batched 3D/2D Newton-Schulz `WeaveMuon` Optimizer (`50%` Less Matrix Opt VRAM!)
# ==============================================================================
@torch.no_grad()
def _zeropower_ns5_local_eager(G: torch.Tensor, steps: int, tc_dt: torch.dtype, out_dt: torch.dtype) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.to(dtype=tc_dt)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)
    # Normalize spectral norm upper bound `||X||_F` per matrix in the `[P, ...]` stack!
    norm = X.float().norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7).to(dtype=tc_dt)
    X = X / norm
    for _ in range(steps):
        A = torch.matmul(X, X.transpose(-2, -1))
        B = b * A + c * torch.matmul(A, A)
        X = a * X + torch.matmul(B, X)
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(dtype=out_dt)


def _zeropower_ns5_5step_core(G: torch.Tensor, tc_dt: torch.dtype, out_dt: torch.dtype) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.to(dtype=tc_dt)
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.transpose(-2, -1)
    norm = X.float().norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7).to(dtype=tc_dt)
    X = X / norm
    for _ in range(5):
        A = torch.matmul(X, X.transpose(-2, -1))
        B = b * A + c * torch.matmul(A, A)
        X = a * X + torch.matmul(B, X)
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(dtype=out_dt)


try:
    _COMPILED_ZEROPOWER_NS5_CORE = torch.compile(_zeropower_ns5_5step_core, fullgraph=False, dynamic=False)
except Exception:
    _COMPILED_ZEROPOWER_NS5_CORE = _zeropower_ns5_5step_core


@torch.no_grad()
def _zeropower_ns5_local(
    G: torch.Tensor,
    steps: int,
    tc_dt: torch.dtype,
    out_dt: torch.dtype,
    use_compiled: bool = False,
) -> torch.Tensor:
    if use_compiled and steps == 5 and G.is_cuda:
        if tc_dt == torch.bfloat16 and _use_triton_muon():
            was_2d = G.ndim == 2
            X = (G.unsqueeze(0) if was_2d else G).to(dtype=torch.bfloat16)
            transposed = X.size(-2) > X.size(-1)
            if transposed:
                X = X.transpose(-2, -1).contiguous()
            else:
                X = X.contiguous()
            norm = X.float().norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7).to(dtype=torch.bfloat16)
            X = X / norm
            U = triton_ns5_bf16(X, steps=5, inplace_x=True)
            if transposed:
                U = U.transpose(-2, -1)
            if was_2d:
                U = U.squeeze(0)
            return U.to(dtype=out_dt)
        return _COMPILED_ZEROPOWER_NS5_CORE(G, tc_dt, out_dt)
    return _zeropower_ns5_local_eager(G, steps=steps, tc_dt=tc_dt, out_dt=out_dt)


@torch.no_grad()
def zeropower_via_newtonschulz5_batched(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Batched 2D (`[K, N]`) OR 3D (`[P, K, N]` `640`-column stack!) quintic Newton-Schulz orthogonalization on Tensor Cores!
    Under multi-GPU DDP, shards 3D `[P, K, N]` orthogonalization across ranks along `P` and `all_gather`s in working dtype
    (bit-identical math to single-GPU, `world_size×` faster on multi-GPU!)."""
    assert G.ndim in (2, 3)
    orig_dt = G.dtype
    if G.device.type == "cuda":
        tc_dt = torch.bfloat16 if torch.cuda.get_device_capability(G.device)[0] >= 8 else torch.float16
    else:
        tc_dt = torch.float32
    if (
        G.ndim == 3
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        pg, local_ws, local_rank = _get_muon_local_process_group()
        P = G.size(0)
        if local_ws > 1 and P >= local_ws:
            chunk = (P + local_ws - 1) // local_ws
            p0 = local_rank * chunk
            p1 = min(P, p0 + chunk)
            if p0 < p1:
                local_upd = _zeropower_ns5_local(G[p0:p1], steps=steps, tc_dt=tc_dt, out_dt=tc_dt)
                if (p1 - p0) < chunk:
                    pad = torch.zeros((chunk - (p1 - p0), G.size(1), G.size(2)), device=G.device, dtype=tc_dt)
                    local_upd = torch.cat([local_upd, pad], dim=0)
            else:
                local_upd = torch.zeros((chunk, G.size(1), G.size(2)), device=G.device, dtype=tc_dt)
            gathered = torch.empty((local_ws * chunk, G.size(1), G.size(2)), device=G.device, dtype=tc_dt)
            torch.distributed.all_gather_into_tensor(gathered, local_upd.contiguous(), group=pg)
            return gathered[:P].to(dtype=orig_dt)
    return _zeropower_ns5_local(G, steps=steps, tc_dt=tc_dt, out_dt=orig_dt)


@torch.no_grad()
def _zeropower_ns5_multi(
    nesterov_list: list[torch.Tensor],
    steps: int = 5,
    use_compiled: bool = False,
) -> list[torch.Tensor]:
    """R140 Coalesced Batched 3D/2D Newton-Schulz Orthogonalizer:
      - Single-GPU / CPU: batches same-`(K, N)` 2D & 3D Nesterov matrices into 3D stacks `[B_grp, K, N]`,
        collapsing dozens of tiny 2D GEMM launches into a handful of Tensor-Core BMMs.
      - Multi-GPU DDP (`world_size > 1`): shards 3D cortical stacks along `P` AND load-balances 2D matrices
        across ranks, batches same-shape tasks per rank, and exchanges ALL orthogonalized updates in **1 single
        `torch.distributed.all_gather_into_tensor`** (0 cross-rank drift, `world_size×` faster!)."""
    if not nesterov_list:
        return []
    dev = nesterov_list[0].device
    if dev.type == "cuda":
        tc_dt = torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16
    else:
        tc_dt = torch.float32

    allow_cpu_ddp = os.environ.get("WEAVE_MUON_ALLOW_CPU_DDP", "") == "1"
    use_ddp_shard = (
        (dev.type == "cuda" or allow_cpu_ddp)
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )
    pg: Optional[Any] = None
    local_ws = 1
    local_rank = 0
    if use_ddp_shard:
        pg, local_ws, local_rank = _get_muon_local_process_group()
        if local_ws <= 1:
            use_ddp_shard = False
    if not use_ddp_shard:
        out_single: list[Optional[torch.Tensor]] = [None] * len(nesterov_list)
        shape_groups: Dict[Tuple[int, int], list[int]] = {}
        for idx, gn in enumerate(nesterov_list):
            shape_groups.setdefault((int(gn.size(-2)), int(gn.size(-1))), []).append(idx)
        for (_, _), idx_list in shape_groups.items():
            if len(idx_list) == 1:
                i0 = idx_list[0]
                gn0 = nesterov_list[i0]
                out_single[i0] = _zeropower_ns5_local(
                    gn0, steps=steps, tc_dt=tc_dt, out_dt=gn0.dtype, use_compiled=use_compiled
                )
            else:
                pieces = [
                    nesterov_list[i].unsqueeze(0) if nesterov_list[i].ndim == 2 else nesterov_list[i]
                    for i in idx_list
                ]
                stacked = torch.cat(pieces, dim=0)
                orth = _zeropower_ns5_local(
                    stacked, steps=steps, tc_dt=tc_dt, out_dt=tc_dt, use_compiled=use_compiled
                )
                b_cur = 0
                for i in idx_list:
                    gn_i = nesterov_list[i]
                    if gn_i.ndim == 2:
                        out_single[i] = orth[b_cur].to(dtype=gn_i.dtype)
                        b_cur += 1
                    else:
                        cnt = int(gn_i.size(0))
                        out_single[i] = orth[b_cur : b_cur + cnt].to(dtype=gn_i.dtype)
                        b_cur += cnt
        return out_single  # type: ignore[return-value]

    world_size = local_ws
    my_rank = local_rank
    rank_loads = [0] * world_size
    rank_tasks: list[list[Tuple[int, int, int, int, int]]] = [[] for _ in range(world_size)]

    for idx, gn in enumerate(nesterov_list):
        K, N = int(gn.size(-2)), int(gn.size(-1))
        per_mat_cost = min(K, N) * min(K, N) * max(K, N)
        if gn.ndim == 3 and gn.size(0) >= world_size:
            P = int(gn.size(0))
            chunk = (P + world_size - 1) // world_size
            for r in range(world_size):
                p0 = min(P, r * chunk)
                p1 = min(P, p0 + chunk)
                if p1 > p0:
                    rank_tasks[r].append((idx, p0, p1, K, N))
                    rank_loads[r] += (p1 - p0) * per_mat_cost
        elif gn.ndim == 3:
            P = int(gn.size(0))
            r_best = min(range(world_size), key=lambda r: rank_loads[r])
            rank_tasks[r_best].append((idx, 0, P, K, N))
            rank_loads[r_best] += P * per_mat_cost
        else:
            r_best = min(range(world_size), key=lambda r: rank_loads[r])
            rank_tasks[r_best].append((idx, -1, 0, K, N))
            rank_loads[r_best] += per_mat_cost

    rank_offsets: list[list[int]] = [[] for _ in range(world_size)]
    rank_totals = [0] * world_size
    for r in range(world_size):
        off = 0
        for (_, p0, p1, K, N) in rank_tasks[r]:
            cnt = 1 if p0 < 0 else (p1 - p0)
            rank_offsets[r].append(off)
            off += cnt * K * N
        rank_totals[r] = off

    max_elems = max(rank_totals) if rank_totals else 0
    if max_elems == 0:
        return [torch.zeros_like(gn) for gn in nesterov_list]

    local_flat = torch.zeros((max_elems,), device=dev, dtype=tc_dt)
    my_groups: Dict[Tuple[int, int], list[int]] = {}
    for tp, (_, _, _, K, N) in enumerate(rank_tasks[my_rank]):
        my_groups.setdefault((K, N), []).append(tp)

    for (K, N), tp_list in my_groups.items():
        pieces = []
        for tp in tp_list:
            idx, p0, p1, _, _ = rank_tasks[my_rank][tp]
            gn = nesterov_list[idx]
            pieces.append(gn.unsqueeze(0) if p0 < 0 else gn[p0:p1])
        stacked = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
        orth = _zeropower_ns5_local(
            stacked, steps=steps, tc_dt=tc_dt, out_dt=tc_dt, use_compiled=use_compiled
        ).contiguous()
        b_cur = 0
        for tp in tp_list:
            _, p0, p1, _, _ = rank_tasks[my_rank][tp]
            cnt = 1 if p0 < 0 else (p1 - p0)
            dst_off = rank_offsets[my_rank][tp]
            n_el = cnt * K * N
            local_flat[dst_off : dst_off + n_el].copy_(orth[b_cur : b_cur + cnt].reshape(-1))
            b_cur += cnt

    gathered_flat = torch.empty((world_size * max_elems,), device=dev, dtype=tc_dt)
    torch.distributed.all_gather_into_tensor(gathered_flat, local_flat, group=pg)

    out_list: list[Optional[torch.Tensor]] = [None] * len(nesterov_list)
    for idx, gn in enumerate(nesterov_list):
        if gn.ndim == 3 and gn.size(0) >= world_size:
            out_list[idx] = torch.empty_like(gn, dtype=tc_dt)

    for r in range(world_size):
        r_base = r * max_elems
        for tp, (idx, p0, p1, K, N) in enumerate(rank_tasks[r]):
            src_off = r_base + rank_offsets[r][tp]
            orig_dt = nesterov_list[idx].dtype
            if p0 < 0:
                out_list[idx] = gathered_flat[src_off : src_off + K * N].view(K, N).to(dtype=orig_dt)
            elif nesterov_list[idx].size(0) >= world_size:
                cnt = p1 - p0
                out_list[idx][p0:p1].copy_(gathered_flat[src_off : src_off + cnt * K * N].view(cnt, K, N))
            else:
                cnt = p1 - p0
                out_list[idx] = gathered_flat[src_off : src_off + cnt * K * N].view(cnt, K, N).to(dtype=orig_dt)

    for idx, gn in enumerate(nesterov_list):
        if gn.ndim == 3 and gn.size(0) >= world_size:
            out_list[idx] = out_list[idx].to(dtype=gn.dtype)
    return out_list  # type: ignore[return-value]


class WeaveMuonHybridOptimizer:
    """Hybrid `Batched-3D Muon` (for cortical `[P, K, N]` microcolumn stacks & non-embedding 2D matrices)
    + `AdamW` (for `tok_emb`, `sym_embryo`, `receptor_coords`, 1D norms, territories, & scalar gates)."""

    def __init__(
        self,
        model: nn.Module,
        muon_lr: float = 0.018,
        adamw_lr: float = 1.5e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        exclude_prefixes: Tuple[str, ...] = (),
        compile_muon: Optional[bool] = None,
        edge_router_wd: float = 0.1,
    ):
        self.muon_lr = muon_lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.edge_router_wd = float(edge_router_wd)
        self.ns_steps = ns_steps
        self.graph_ns5 = os.environ.get("WEAVE_MUON_GRAPH", "0") == "1"
        self.graph_replays = 0
        self.graph_checks = 0
        self._ns5_cache = {}
        self.compile_muon = (
            bool(compile_muon)
            if compile_muon is not None
            else (os.environ.get("WEAVE_COMPILE_MUON", "0").strip() in ("1", "true", "True", "yes"))
        )

        self.muon_params: list[nn.Parameter] = []
        self._zero_grad_skip_params: list[nn.Parameter] = []
        adam_decay_params: list[nn.Parameter] = []
        adam_nodecay_params: list[nn.Parameter] = []
        adam_edge_router_params: list[nn.Parameter] = []
        skip_muon_leaves = {
            "sym_embryo", "receptor_coords", "pure_receptors",
            "cort_axon_coord", "bg_high", "hub_slot_keys", "territory_syn_w", "grown_syn_w",
            # Keep orthogonal district readout basis & slow cross-token dendritic EMA projections on AdamW
            # (prevents 2.83x Muon step from blowing slow DC drift 240x above current-token thalamic input!)
            "col_align", "cort_mem_write", "cort_mem_read",
            # Stacked 1D per-column norms, biases, dendritic elementwise gates, and decay logits (`[P, d]`) — NEVER orthogonalize!
            "norm_w", "mlp_norm_w", "gru_b", "dend_gamma", "cort_mem_decay_logit", "edge_router_b", "tick0_vres_alpha",
            "lateral_excite_w",
        }
        skip_muon_tail2 = {
            "tok_emb.weight", "lm_head.weight", "emb_proj.weight", "untied_emb_head.weight", "out_proj.weight",
            "hub_head_gate.weight",
            # Keep district_router.weight on smooth AdamW so Muon Newton-Schulz does not amplify tiny
            # post-mitosis twin-pair gradient diffs to unit singular value 1.0 and split twins into alive/dead halves.
            "district_router.weight",
            # Keep zero-init DeltaProduct n_h=2 micro-step-2 beta gate on smooth AdamW at all scales (incl. K_e >= 16).
            "dp_bt2_gate.weight",
        }
        # Note: `edge_router_b` is intentionally NOT in `nodecay_leaves` (Phase G-1 WM dead-edge 3-arm OFAT):
        # giving `edge_router_w/b` natural metabolic decay (`edge_router_wd=0.1`, zero hard cap) prevents
        # unbounded softmax sharpening over 50K–230K steps while improving 4-floor Val CE (-0.0043) & lateral gain (+18.3%).
        nodecay_leaves = {"norm_w", "mlp_norm_w", "gru_b", "dend_gamma", "cort_mem_decay_logit", "tick0_vres_alpha", "bias"}
        edge_router_leaves = {"edge_router_w", "edge_router_b"}
        sensory_prefixes = ("sensory_stem.", "sens_proj.")

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            clean_name = name[7:] if name.startswith("module.") else name
            if exclude_prefixes and any(
                clean_name.startswith(pref) or name.startswith(pref) or (f".{pref}" in clean_name)
                for pref in exclude_prefixes
            ):
                continue
            parts = clean_name.split(".")
            leaf = clean_name.rsplit(".", 1)[-1]
            tail2 = ".".join(parts[-2:]) if len(parts) >= 2 else clean_name
            has_emb_tok = any("emb" in seg.lower() for seg in parts)
            is_sensory = (
                clean_name.startswith(sensory_prefixes)
                or (".sensory_stem." in clean_name)
                or (".sens_proj." in clean_name)
            )
            is_skip_muon = (leaf in skip_muon_leaves) or (tail2 in skip_muon_tail2) or has_emb_tok
            is_nodecay = (p.ndim <= 1) or (leaf in nodecay_leaves) or any("norm" in seg.lower() for seg in parts)
            if is_sensory:
                # P0 Stage-3 Sensory Organ Guard: NEVER put sparse-modality sensory stems on Muon (zero-grad
                # `ddp_zero_touch()` + stale momentum would trigger full-norm Newton-Schulz blowup!), and
                # track for exact zero-grad skip in AdamW (zero weight-decay / zero momentum drift on text-only steps!).
                self._zero_grad_skip_params.append(p)
                if is_nodecay:
                    adam_nodecay_params.append(p)
                else:
                    adam_decay_params.append(p)
            elif leaf in edge_router_leaves:
                adam_edge_router_params.append(p)
            elif (not is_skip_muon) and p.ndim in (2, 3) and min(p.shape[-2], p.shape[-1]) >= 16:
                self.muon_params.append(p)
            elif is_nodecay:
                adam_nodecay_params.append(p)
            else:
                adam_decay_params.append(p)

        self.muon_bufs = {p: torch.zeros_like(p) for p in self.muon_params}
        all_adam = adam_decay_params + adam_nodecay_params + adam_edge_router_params
        use_fused = bool(all_adam) and all_adam[0].is_cuda
        param_groups = []
        if adam_decay_params:
            param_groups.append({"params": adam_decay_params, "lr": adamw_lr, "weight_decay": weight_decay})
        if adam_nodecay_params:
            param_groups.append({"params": adam_nodecay_params, "lr": adamw_lr, "weight_decay": 0.0})
        if adam_edge_router_params:
            param_groups.append({"params": adam_edge_router_params, "lr": adamw_lr, "weight_decay": self.edge_router_wd})
        self.adamw = torch.optim.AdamW(param_groups, lr=adamw_lr, betas=(0.9, 0.95), fused=use_fused)

    @torch.no_grad()
    def _graph_updates(self, xs):
        """Replay only the pure Newton-Schulz math. Output is consumed before next step."""
        def eager(inputs):
            return _zeropower_ns5_multi(inputs, steps=self.ns_steps, use_compiled=False)

        dev = xs[0].device
        if (dev.type != "cuda" or any(x.device != dev for x in xs)
                or (torch.distributed.is_available() and torch.distributed.is_initialized())):
            return eager(xs)
        with torch.cuda.device(dev):
            if torch.cuda.is_current_stream_capturing():
                return eager(xs)
            key = (dev, torch.cuda.current_stream().cuda_stream, self.ns_steps,
                   tuple((x.shape, x.stride(), x.dtype) for x in xs))
            entry = self._ns5_cache.get(key, 0)
            check = isinstance(entry, int) or self.graph_replays % 128 == 0
            if isinstance(entry, int):
                # Warm real shapes before capture. Bound memory if zero-grad skips vary.
                if entry == 0 and len(self._ns5_cache) >= 4:
                    return eager(xs)
                if entry < 2:
                    self._ns5_cache[key] = entry + 1
                    return eager(xs)
                buf = [torch.empty_like(x) for x in xs]
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = eager(buf)
                self._ns5_cache[key] = entry = (graph, buf, out)
            graph, buf, out = entry
            torch._foreach_copy_(buf, xs)
            graph.replay()
            if check:
                # Compare actual update tensors before applying them to parameters.
                ref = eager(xs)
                if len(out) != len(ref) or not all(torch.equal(a, b) for a, b in zip(out, ref)):
                    raise RuntimeError("Muon graph differs from eager on identical inputs")
                self.graph_checks += 1
            self.graph_replays += 1
            return out

    def optimizer_state_mb(self) -> float:
        muon_bytes = sum(b.numel() * b.element_size() for b in self.muon_bufs.values())
        # AdamW stores 2 fp32 tensors (`exp_avg`, `exp_avg_sq`) per parameter once initialized
        adam_elems = sum(p.numel() for pg in self.adamw.param_groups for p in pg["params"])
        return round((muon_bytes + 2 * 4 * adam_elems) / 1e6, 2)

    def zero_grad(self, set_to_none: bool = True) -> None:
        if set_to_none:
            for p in self.muon_params:
                p.grad = None
        else:
            grads = [p.grad for p in self.muon_params if p.grad is not None]
            if grads:
                if grads[0].is_cuda:
                    torch._foreach_zero_(grads)
                else:
                    for g in grads:
                        g.zero_()
        self.adamw.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, lr_scale: float = 1.0) -> None:
        # R140 Single-sync batched zero-grad guard for BOTH absent-modality sensory AdamW params AND Muon params
        # (1 single `.tolist()` per step + coalesced 3D/2D Newton-Schulz & single DDP `all_gather_into_tensor`!).
        cand_skip = [p for p in self._zero_grad_skip_params if p.grad is not None]
        cand_muon = [p for p in self.muon_params if p.grad is not None]
        cand_all = cand_skip + cand_muon
        if not cand_all:
            nz_all: list[bool] = []
        else:
            if self.compile_muon and cand_all[0].is_cuda:
                # Fused single multi-tensor CUDA kernel (`torch._foreach_norm`) instead of `2 * N` individual `ne` + `any` launches!
                norms_t = torch.stack(torch._foreach_norm([p.grad for p in cand_all]))
                nz_t = (norms_t > 0.0) | torch.isnan(norms_t)
            else:
                nz_t = torch.stack([(p.grad != 0).any() for p in cand_all])
            nz_all = nz_t.tolist()

        n_skip = len(cand_skip)
        for p, is_nz in zip(cand_skip, nz_all[:n_skip]):
            if not is_nz:
                p.grad = None

        for pg in self.adamw.param_groups:
            if "base_lr" not in pg:
                pg["base_lr"] = pg["lr"]
            pg["lr"] = pg["base_lr"] * lr_scale
        self.adamw.step()

        active_muon = [p for p, is_nz in zip(cand_muon, nz_all[n_skip:]) if is_nz]
        if not active_muon:
            return

        eff_lr = self.muon_lr * lr_scale
        if self.compile_muon and active_muon[0].is_cuda:
            dev = active_muon[0].device
            use_ddp_shard = (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and torch.distributed.get_world_size() > 1
                and _get_muon_local_process_group()[1] > 1
            )
            if (
                not use_ddp_shard
                and self.ns_steps == 5
                and _use_triton_muon()
                and torch.cuda.get_device_capability(dev)[0] >= 8
                and all(
                    p.dtype == torch.float32
                    and p.is_contiguous()
                    and p.grad.dtype == torch.float32
                    and p.grad.is_contiguous()
                    and self.muon_bufs[p].dtype == torch.float32
                    and self.muon_bufs[p].is_contiguous()
                    for p in active_muon
                )
            ):
                # Fused zero-copy single-GPU path:
                # 1. Pre-NS5 Triton: FP32 momentum + Nesterov + BF16 pack (+ coalesced transpose) + norm_sq
                # 2. Compact symmetric Triton NS5 (or baddbmm for tiny batches)
                # 3. Post-NS5 Triton: decoupled WD + FP32 param update directly from BF16 U
                shape_groups: Dict[Tuple[int, int], list[nn.Parameter]] = {}
                for p in active_muon:
                    shape_groups.setdefault((int(p.size(-2)), int(p.size(-1))), []).append(p)
                wd_mul = (1.0 - eff_lr * self.weight_decay) if self.weight_decay > 0.0 else 1.0
                for (K, N), p_grp in shape_groups.items():
                    transposed = K > N
                    M, L = (N, K) if transposed else (K, N)
                    B_grp = sum(1 if p.ndim == 2 else int(p.size(0)) for p in p_grp)
                    X_bf16 = torch.empty((B_grp, M, L), device=dev, dtype=torch.bfloat16)
                    norm_sq = torch.zeros((B_grp,), device=dev, dtype=torch.float32)
                    b_cur = 0
                    for p in p_grp:
                        cnt = 1 if p.ndim == 2 else int(p.size(0))
                        muon_pre_ns5_pack_bf16(
                            p.grad,  # type: ignore[arg-type]
                            self.muon_bufs[p],
                            X_bf16[b_cur : b_cur + cnt],
                            norm_sq[b_cur : b_cur + cnt],
                            self.momentum,
                            transposed,
                        )
                        b_cur += cnt
                    muon_div_norm_bf16_inplace(X_bf16, norm_sq)
                    U_bf16 = triton_ns5_bf16(X_bf16, steps=5, inplace_x=True)
                    b_cur = 0
                    for p in p_grp:
                        cnt = 1 if p.ndim == 2 else int(p.size(0))
                        if p.ndim == 3:
                            d_in, d_out = p.shape[-2], p.shape[-1]
                        else:
                            d_out, d_in = p.shape[-2], p.shape[-1]
                        scale = math.sqrt(max(1.0, float(d_out) / float(d_in)))
                        muon_post_ns5_update_fp32(
                            p,
                            U_bf16[b_cur : b_cur + cnt],
                            wd_mul,
                            eff_lr * scale,
                            transposed,
                        )
                        b_cur += cnt
                    del X_bf16, U_bf16, norm_sq
                return

            grads = [p.grad for p in active_muon]  # type: ignore[misc]
            bufs = [self.muon_bufs[p] for p in active_muon]
            torch._foreach_mul_(bufs, self.momentum)
            torch._foreach_add_(bufs, grads)
            nesterov_list = list(torch._foreach_add(grads, bufs, alpha=self.momentum))
            upd_list = _zeropower_ns5_multi(nesterov_list, steps=self.ns_steps, use_compiled=True)
            if self.weight_decay > 0.0:
                torch._foreach_mul_(active_muon, 1.0 - eff_lr * self.weight_decay)
            scale_groups: Dict[float, Tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
            for p, upd in zip(active_muon, upd_list):
                if p.ndim == 3:
                    d_in, d_out = p.shape[-2], p.shape[-1]
                else:
                    d_out, d_in = p.shape[-2], p.shape[-1]
                scale = math.sqrt(max(1.0, float(d_out) / float(d_in)))
                grp = scale_groups.get(scale)
                if grp is None:
                    scale_groups[scale] = ([p], [upd])
                else:
                    grp[0].append(p)
                    grp[1].append(upd)
            for scale, (p_grp, u_grp) in scale_groups.items():
                torch._foreach_add_(p_grp, u_grp, alpha=-eff_lr * scale)
            return

        nesterov_list = []
        for p in active_muon:
            g = p.grad
            buf = self.muon_bufs[p]
            buf.mul_(self.momentum).add_(g)
            nesterov_list.append(g.add(buf, alpha=self.momentum))

        upd_list = (self._graph_updates(nesterov_list) if self.graph_ns5 else
                    _zeropower_ns5_multi(nesterov_list, steps=self.ns_steps, use_compiled=False))
        for p, upd in zip(active_muon, upd_list):
            # RMS-matched aspect-ratio scaling (`sqrt(max(1, d_out / d_in))` — Moonlight / Keller Jordan scaling!):
            # Note: 3D cortical `bmm` stacks (`x @ W`) have shape `[P, d_in, d_out]`, whereas 2D `nn.Linear` has `[d_out, d_in]`.
            if p.ndim == 3:
                d_in, d_out = p.shape[-2], p.shape[-1]
            else:
                d_out, d_in = p.shape[-2], p.shape[-1]
            scale = math.sqrt(max(1.0, float(d_out) / float(d_in)))
            if self.weight_decay > 0.0:
                p.mul_(1.0 - eff_lr * self.weight_decay)
            p.add_(upd, alpha=-eff_lr * scale)


# ==============================================================================
# 2. Hybrid Optimizer State Serialization & Live-Memory Growth Inheritance
# ==============================================================================
def export_hybrid_optimizer_state(model: nn.Module, opt: WeaveMuonHybridOptimizer) -> Dict[str, Any]:
    id_to_name = {id(p): nm for nm, p in model.named_parameters()}
    muon_named = {id_to_name[id(p)]: buf.detach().cpu() for p, buf in opt.muon_bufs.items() if id(p) in id_to_name}
    return {
        "adamw": opt.adamw.state_dict(),
        "muon_bufs": muon_named,
    }


def load_hybrid_optimizer_state(model: nn.Module, opt: WeaveMuonHybridOptimizer, state: Dict[str, Any], device: torch.device) -> None:
    if "adamw" in state:
        opt.adamw.load_state_dict(state["adamw"])
    muon_named = state.get("muon_bufs", {})
    name_to_param = dict(model.named_parameters())
    for nm, buf_cpu in muon_named.items():
        p = name_to_param.get(nm)
        if p is not None and p in opt.muon_bufs and opt.muon_bufs[p].shape == buf_cpu.shape:
            opt.muon_bufs[p].copy_(buf_cpu.to(device=device, dtype=opt.muon_bufs[p].dtype))


def snapshot_hybrid_optimizer_by_name(
    model: nn.Module, opt: WeaveMuonHybridOptimizer
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, torch.Tensor]]:
    """Snapshots AdamW & Muon momentum tensors keyed by parameter name (for zero-shock `grow_live_memory`!)."""
    id_to_name = {id(p): nm for nm, p in model.named_parameters()}
    adamw_snap: Dict[str, Dict[str, Any]] = {}
    for p, st in opt.adamw.state.items():
        nm = id_to_name.get(id(p))
        if nm is None:
            continue
        adamw_snap[nm] = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in st.items()}
    muon_snap: Dict[str, torch.Tensor] = {}
    for p, buf in opt.muon_bufs.items():
        nm = id_to_name.get(id(p))
        if nm is not None:
            muon_snap[nm] = buf.detach().clone()
    return adamw_snap, muon_snap


def rebuild_hybrid_optimizer_preserving_state(
    model: nn.Module,
    adamw_snap: Dict[str, Dict[str, Any]],
    muon_snap: Dict[str, torch.Tensor],
    muon_lr: float,
    adamw_lr: float,
    weight_decay: float,
    ns_steps: int = 5,
) -> Tuple[WeaveMuonHybridOptimizer, Dict[str, int]]:
    """Rebuilds `WeaveMuonHybridOptimizer` after `grow_live_memory()`, inheriting old momentum tensors
    (exact copy for unchanged tensors, zero-padded leading-slice copy for expanded tensors!)."""
    new_opt = WeaveMuonHybridOptimizer(
        model, muon_lr=muon_lr, adamw_lr=adamw_lr, weight_decay=weight_decay, ns_steps=ns_steps
    )
    adamw_params = {id(p) for grp in new_opt.adamw.param_groups for p in grp["params"]}
    n_exact, n_sliced = 0, 0
    for nm, p in model.named_parameters():
        if nm in muon_snap and p in new_opt.muon_bufs:
            old_b = muon_snap[nm]
            dst = new_opt.muon_bufs[p]
            if old_b.shape == dst.shape:
                dst.copy_(old_b.to(device=dst.device, dtype=dst.dtype))
                n_exact += 1
            elif old_b.ndim == dst.ndim and all(ns >= os_ for ns, os_ in zip(dst.shape, old_b.shape)):
                dst.zero_()
                sl = tuple(slice(0, os_) for os_ in old_b.shape)
                dst[sl].copy_(old_b.to(device=dst.device, dtype=dst.dtype))
                n_sliced += 1
        elif nm in adamw_snap and id(p) in adamw_params:
            old_st = adamw_snap[nm]
            new_st: Dict[str, Any] = {}
            matched_kind = 0
            for k, v in old_st.items():
                if not torch.is_tensor(v) or v.ndim == 0:
                    new_st[k] = v.to(device=p.device) if torch.is_tensor(v) else v
                elif v.shape == p.shape:
                    new_st[k] = v.to(device=p.device, dtype=p.dtype).clone()
                    matched_kind = max(matched_kind, 1)
                elif v.ndim == p.ndim and all(ns >= os_ for ns, os_ in zip(p.shape, v.shape)):
                    buf_new = torch.zeros_like(p.data)
                    sl = tuple(slice(0, os_) for os_ in v.shape)
                    buf_new[sl].copy_(v.to(device=p.device, dtype=p.dtype))
                    new_st[k] = buf_new
                    matched_kind = max(matched_kind, 2)
            if "exp_avg" in new_st and "exp_avg_sq" in new_st:
                new_opt.adamw.state[p] = new_st
                if matched_kind == 1:
                    n_exact += 1
                elif matched_kind == 2:
                    n_sliced += 1
    return new_opt, {"inherited_exact": n_exact, "inherited_sliced": n_sliced}
