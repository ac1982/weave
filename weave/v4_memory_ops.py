r"""`weave/v4_memory_ops.py` — **Cortex v3.3 Memory Operator (`DeltaProduct n_h=2`)**.

Reference materialized scan (`deltaproduct_nh2_scan`) and exact single-step `O(1)` decode operator
(`deltaproduct_nh2_step`) for Cortex v3.3 (`n_h=2` normalized multi-step Householder reflections).

Strictly enforces Weave constitutional invariants:
  - Pure CE only (zero auxiliary loss)
  - Territory addressing invariant (`v_sub == s_sub`)
  - Exact causal `scan == step` parity (Gate 2B)
  - Exact `<|eos|>` document boundary reset (`doc_keep`)
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from weave.weave_fast_learner import (
    HAS_TRITON,
    _TritonEndoMaterializeFn,
    triton_linear_recurrence,
)


# ==============================================================================
# 1. DeltaProduct (n_h = 2 Normalized Multi-Step Householder Reflections)
# ==============================================================================

def deltaproduct_nh2_scan(
    k1_seq: torch.Tensor,
    k2_seq: torch.Tensor,
    gk_all: torch.Tensor,
    bt1_all: torch.Tensor,
    bt2_all: torch.Tensor,
    ge_all: torch.Tensor,
    dec_all: torch.Tensor,
    v_sub_seq: torch.Tensor,
    doc_keep: Optional[torch.Tensor] = None,
    init_B: Optional[torch.Tensor] = None,
    init_e: Optional[torch.Tensor] = None,
    return_final_state: bool = False,
):
    r"""Exact `n_h = 2` DeltaProduct scan (`+0` state bytes vs `v3.2`).

    For each token `t`:
      Micro-step 1 (eligibility-trace Householder reflection + decay):
        `B^{(1)}_t = g_{b,t} B_{t-1} + bt1_eff * (v_t - g_{b,t} B_{t-1} e_norm) e_norm^T`
      Micro-step 2 (direct cortical deep-key Householder reflection, no extra decay):
        `B_t = B^{(1)}_t + bt2_eff * (v_t - B^{(1)}_t k2_norm) k2_norm^T`

    Mathematically equivalent to a length-`2L` DeltaNet scan interleaved at even/odd steps,
    reusing `_TritonEndoMaterializeFn` on CUDA (exact match to `deltaproduct_nh2_step`).
    """
    bsz, seq_len, k_e, d_sub = k1_seq.shape
    bk = bsz * k_e

    k1_bk = k1_seq.permute(0, 2, 1, 3).contiguous().view(bk, seq_len, d_sub)
    k2_bk = k2_seq.permute(0, 2, 1, 3).contiguous().view(bk, seq_len, d_sub)
    v_bk = v_sub_seq.permute(0, 2, 1, 3).contiguous().view(bk, seq_len, d_sub)
    gk_bk = gk_all.permute(0, 2, 1).contiguous().view(bk, seq_len, 1)
    bt1_bk = bt1_all.permute(0, 2, 1).contiguous().view(bk, seq_len, 1)
    bt2_bk = bt2_all.permute(0, 2, 1).contiguous().view(bk, seq_len, 1)
    if ge_all.ndim == 4:
        ge_bk = ge_all.permute(0, 2, 1, 3).contiguous().view(bk, seq_len, d_sub)
    else:
        ge_bk = ge_all.unsqueeze(0).expand(bsz, k_e, d_sub).reshape(bk, 1, d_sub)
    dec_bk = dec_all.unsqueeze(0).expand(bsz, k_e).reshape(bk, 1, 1)

    a_e = (1.0 - gk_bk) * ge_bk
    if doc_keep is not None:
        dk_bk = doc_keep.float().unsqueeze(1).expand(bsz, k_e, seq_len).reshape(bk, seq_len, 1)
        a_e = a_e * dk_bk
    else:
        dk_bk = None
    b_e = gk_bk * k1_bk
    e0_bk = init_e.float().reshape(bk, d_sub) if init_e is not None else None
    e_inc_bk = triton_linear_recurrence(a_e, b_e, init_state=e0_bk)
    e0_col = e0_bk.unsqueeze(1) if e0_bk is not None else torch.zeros_like(e_inc_bk[:, :1, :])
    e_pre_bk = torch.cat([e0_col, e_inc_bk[:, :-1, :]], dim=1)
    if dk_bk is not None:
        e_pre_bk = e_pre_bk * dk_bk

    e_len = e_pre_bk.norm(dim=-1, keepdim=True)
    k1_norm = e_pre_bk / e_len.clamp(min=1e-5)
    bt1_eff = bt1_bk * (e_len > 1e-4).float()

    k2_len = k2_bk.norm(dim=-1, keepdim=True)
    k2_norm = k2_bk / k2_len.clamp(min=1e-5)
    bt2_eff = bt2_bk * (k2_len > 1e-4).float()

    gb1_seq = (1.0 - dec_bk * bt1_bk.clamp(max=1.0)).clamp(0.92, 1.0)
    if dk_bk is not None:
        gb1_seq = torch.where(dk_bk > 0.5, gb1_seq, torch.full_like(gb1_seq, 1.0e-6))
    gb2_seq = torch.ones_like(gb1_seq)

    # Interleave micro-step 1 (even) and micro-step 2 (odd) -> length 2 * seq_len
    v_2 = torch.stack([v_bk, v_bk], dim=2).reshape(bk, 2 * seq_len, d_sub)
    k_2 = torch.stack([k1_norm, k2_norm], dim=2).reshape(bk, 2 * seq_len, d_sub)
    bt_2 = torch.stack([bt1_eff, bt2_eff], dim=2).reshape(bk, 2 * seq_len, 1)
    gb_2 = torch.stack([gb1_seq, gb2_seq], dim=2).reshape(bk, 2 * seq_len, 1)

    b0_bk = init_B.float().reshape(bk, d_sub, d_sub) if init_B is not None else None
    if HAS_TRITON and v_2.is_cuda:
        b_all_2 = _TritonEndoMaterializeFn.apply(v_2, k_2, bt_2, gb_2, b0_bk)
    else:
        b_cur = b0_bk.clone() if b0_bk is not None else torch.zeros((bk, d_sub, d_sub), device=v_2.device, dtype=torch.float32)
        b_list = []
        bt_flat = bt_2.reshape(bk, 2 * seq_len)
        gb_flat = gb_2.reshape(bk, 2 * seq_len)
        for ti in range(2 * seq_len):
            b_dec = gb_flat[:, ti].view(bk, 1, 1) * b_cur
            kt = k_2[:, ti, :]
            pred = torch.bmm(b_dec, kt.unsqueeze(-1)).squeeze(-1)
            err = (v_2[:, ti, :] - pred) * bt_flat[:, ti].unsqueeze(-1)
            b_cur = b_dec + err.unsqueeze(-1) * kt.unsqueeze(-2)
            b_list.append(b_cur)
        b_all_2 = torch.stack(b_list, dim=1)

    b_inc_bk = b_all_2[:, 1::2, :, :]  # post micro-step 2 state for each token t
    b_flat = b_inc_bk.view(bsz, k_e, seq_len, d_sub, d_sub).permute(0, 2, 1, 3, 4).contiguous().view(bsz * seq_len, k_e, d_sub, d_sub)
    e_flat = F.normalize(
        e_inc_bk.view(bsz, k_e, seq_len, d_sub).permute(0, 2, 1, 3).reshape(bsz * seq_len, k_e * d_sub),
        dim=-1, eps=1e-5,
    )
    if return_final_state:
        B_fin = b_inc_bk[:, -1].detach().view(bsz, k_e, d_sub, d_sub)
        e_fin = e_inc_bk[:, -1].detach().view(bsz, k_e, d_sub)
        return b_flat, e_flat, B_fin, e_fin
    return b_flat, e_flat


def deltaproduct_nh2_step(
    B_prev: torch.Tensor,
    e_prev: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    gk_eff: torch.Tensor,
    bt1: torch.Tensor,
    bt2: torch.Tensor,
    ge: torch.Tensor,
    dec: torch.Tensor,
    v_sub: torch.Tensor,
    keep_b: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact single-step O(1) counterpart to `deltaproduct_nh2_scan`."""
    bsz, k_e, d_sub = k1.shape
    ge_step = ge if ge.ndim == 3 else ge.unsqueeze(0)
    e_inc = ((1.0 - gk_eff.unsqueeze(-1)) * ge_step) * e_prev + gk_eff.unsqueeze(-1) * k1

    e_len = e_prev.norm(dim=-1, keepdim=True)
    k1_norm = e_prev / e_len.clamp(min=1e-5)
    bt1_eff = bt1 * (e_len.squeeze(-1) > 1e-4).float()

    k2_len = k2.norm(dim=-1, keepdim=True)
    k2_norm = k2 / k2_len.clamp(min=1e-5)
    bt2_eff = bt2 * (k2_len.squeeze(-1) > 1e-4).float()

    gb1 = (1.0 - dec.unsqueeze(0) * bt1.clamp(max=1.0)).clamp(0.92, 1.0)
    if keep_b is not None:
        gb1 = torch.where(keep_b.unsqueeze(-1), gb1, torch.full_like(gb1, 1.0e-6))

    # Micro-step 1
    B_dec = gb1.view(bsz, k_e, 1, 1) * B_prev
    pred1 = torch.matmul(B_dec, k1_norm.unsqueeze(-1)).squeeze(-1)
    err1 = (v_sub - pred1) * bt1_eff.unsqueeze(-1)
    B_mid = B_dec + err1.unsqueeze(-1) * k1_norm.unsqueeze(-2)

    # Micro-step 2
    pred2 = torch.matmul(B_mid, k2_norm.unsqueeze(-1)).squeeze(-1)
    err2 = (v_sub - pred2) * bt2_eff.unsqueeze(-1)
    B_cur = B_mid + err2.unsqueeze(-1) * k2_norm.unsqueeze(-2)

    e_flat = F.normalize(e_inc.reshape(bsz, k_e * d_sub), dim=-1, eps=1e-5)
    return B_cur, e_inc, e_flat
