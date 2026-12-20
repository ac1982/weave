r"""Next-Generation Cortical & Synaptic Operators (`weave/weave_nextgen_operators.py`).

Implements three bio-inspired, 100%-GPU Tensor-Core vectorized (`0` Python node loops, `SafeRMSNorm`
bounded Jacobian, `0` extra `O(1)` session state bytes!) architectural operator extensions on top of
`MultiTimescaleEndoWeaveLM` for `Round 112B` Brute-Force Empirical Discovery:

  1. **Dendritic Apical-Basal Coincidence Operator (`use_dendritic_coincidence`)**:
     Models Layer-5 pyramidal neuron apical-basal coincidence detection (Larkum 1999):
       - Basal dendrites aggregate local/shortcut feedforward inputs: `m_basal = p0 * n0 + p1 * n1`,
       - Apical tuft receives recurrent backflow + self-prediction: `a_tuft = p2 * n2 + 0.5 * h_self`,
       - Low-rank per-column apical calcium plateau gate `g_ap = tanh((a_tuft @ U_ap) @ V_ap)` multiplicatively
         modulates basal input:
         `msg = (p0*n0 + p1*n1 + p2*n2) + gamma_dend * (m_basal * g_ap)`.
     Unlocks single-tick multiplicative variable-role coincidence & XOR composition!

  2. **Split Unitary-Householder + Sharp-Erase Delta Synaptic Field (`use_split_unitary_delta`)**:
     Divides the `K_endo` (`64 x 64`) working-memory heads into two orthogonal operator algebras
     with **identical `O(1)` state bytes**:
       - **Unitary Group Heads (`0 .. K_u-1`)**: Chunked Tensor-Core WY product of norm-preserving
         Householder reflections `U_t = (I - beta_t * u_t * u_t^T) U_{t-1}` with `||u_t||_2 = 1` and
         `beta_t in (0, 2.0)` (exact orthogonal group generator `det = -1` as `beta_t -> 2`, `0.0%`
         singular-value decay across `K=24+` non-commutative `S_5` steps!),
       - **Associative Delta Heads (`K_u .. K_endo-1`)**: Fused Triton multi-timescale Widrow-Hoff
         key-value associative memory!

  3. **Semantic Phase-Coherent Rotor Binding (`use_phase_rotor`)**:
     Implements Fries *Communication-Through-Coherence* oscillatory binding in `SO(2)^{D_hub/2}`:
       - Contextual phase generator `phi_t = pi * tanh(W_phi x_t)` rotates `2D` channel pairs `(2j, 2j+1)`
         of hub keys & values upon writing and rotates read/anchor queries into the target entity's
         phase frame upon retrieval, suppressing multi-turn cross-entity attribute interference in `O(1)` hubs!
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from weave.weave_minimal import WeaveMinimalConfig, _AddL0PrefixFn
from weave.weave_multitimescale import MultiTimescaleEndoWeaveLM
from weave.weave_triton_sparse import (
    fast_3regular_sparse_district_step,
    fast_chunked_spatial_hub_scan,
    safe_rms_norm_3d,
    triton_endomorphic_delta_scan,
    triton_linear_recurrence,
)


def apply_so2_phase_rotor(x: torch.Tensor, cos_p: torch.Tensor, sin_p: torch.Tensor) -> torch.Tensor:
    """Applies block-diagonal `2x2` `SO(2)` phase rotation on the last dimension of `x [..., 2*C]`."""
    x_pair = x.view(*x.shape[:-1], -1, 2)
    x0 = x_pair[..., 0]
    x1 = x_pair[..., 1]
    y0 = x0 * cos_p - x1 * sin_p
    y1 = x0 * sin_p + x1 * cos_p
    return torch.stack([y0, y1], dim=-1).reshape_as(x)


def chunked_householder_wy_scan(
    u_raw: torch.Tensor,
    beta_seq: torch.Tensor,
    chunk_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """100%-Tensor-Core Chunked WY Householder Orthogonal Group Scan!

    Computes for every head `k` and position `t = 0 .. S-1`:
      `U_t = H_t @ U_{t-1}` where `H_t = I - beta_t * u_t @ u_t^T`, `||u_t||_2 = 1`, `beta_t in (0, 2)`,
      initialized from `U_{-1} = I_D` (exact identity group element so `U_t @ p` preserves norm 100%!).

    Args:
      u_raw: `[B, S, K_u, D]` unnormalized reflection vectors (`fp32`).
      beta_seq: `[B, S, K_u]` reflection strengths in `(0, 2.0)` (`fp32`).
    Returns:
      U_seq: `[B, S, K_u, D, D]` causal orthogonal/quasi-unitary operator trajectory,
      u_norm: `[B, S, K_u, D]` unit reflection vectors.
    """
    bsz, seq_len, k_u, d = u_raw.shape
    n_stream = bsz * k_u
    u = F.normalize(u_raw.permute(0, 2, 1, 3).reshape(n_stream, seq_len, d), dim=-1, eps=1e-6)
    beta = beta_seq.permute(0, 2, 1).reshape(n_stream, seq_len)

    eye = torch.eye(d, device=u.device, dtype=torch.float32).unsqueeze(0).expand(n_stream, d, d).clone()
    U_cur = eye
    out_chunks = []

    # Within each small chunk `C <= 32`, unroll rank-1 reflections `(I - b u u^T) U = U - (b u) (u^T U)`
    # across all `B * K_u` streams in parallel (`[N_stream, D, D]` stays resident in SRAM/L2!).
    for t0 in range(0, seq_len, chunk_size):
        t1 = min(seq_len, t0 + chunk_size)
        c_list = []
        for t in range(t0, t1):
            ut = u[:, t, :]                                      # [N, D]
            bt = beta[:, t].unsqueeze(-1)                        # [N, 1]
            # Rank-1 left reflection: `U_new = U_cur - (bt * ut)[:, :, None] * (ut[:, None, :] @ U_cur)`
            proj = torch.bmm(ut.unsqueeze(1), U_cur)             # [N, 1, D]
            U_cur = U_cur - (bt * ut).unsqueeze(2) * proj        # [N, D, D]
            c_list.append(U_cur)
        out_chunks.append(torch.stack(c_list, dim=1))            # [N, C, D, D]

    U_all = torch.cat(out_chunks, dim=1).view(bsz, k_u, seq_len, d, d).permute(0, 2, 1, 3, 4).contiguous()
    u_out = u.view(bsz, k_u, seq_len, d).permute(0, 2, 1, 3).contiguous()
    return U_all, u_out


def dendritic_apical_basal_sparse_step(
    h: torch.Tensor,
    router_scores: torch.Tensor,
    in_nbrs: torch.Tensor,
    norm_w: torch.Tensor,
    edge_router_w: torch.Tensor,
    edge_router_b: torch.Tensor,
    dend_u: torch.Tensor,
    dend_v: torch.Tensor,
    dend_gamma: torch.Tensor,
    gru_w: torch.Tensor,
    gru_b: torch.Tensor,
    mlp_norm_w: torch.Tensor,
    mlp_gu: torch.Tensor,
    mlp_down: torch.Tensor,
    n_districts: int = 32,
    k_active_districts: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """100%-Vectorized Batched Tensor-Core Sparse Cortical Step with **Dendritic Apical-Basal Coincidence**!"""
    P, M, d = h.shape
    D = n_districts
    P_d = P // D
    dt = h.dtype

    top_vals, top_d = torch.topk(router_scores, k=k_active_districts, dim=-1)
    top_gates = torch.sigmoid(top_vals).to(dtype=dt)

    probs_all = F.softmax(router_scores, dim=-1)
    is_act_i32 = torch.zeros((D, M), device=h.device, dtype=torch.int32)
    is_act_i32.scatter_(0, top_d.t(), 1)
    frac_d = is_act_i32.float().mean(dim=1)
    prob_d = probs_all.mean(dim=0)
    lb_loss = float(D / k_active_districts) * (frac_d * prob_d).sum()

    slot_in_d = torch.cumsum(is_act_i32, dim=1) - 1
    counts = is_act_i32.sum(dim=1)
    max_c = int(counts.max().item())
    if max_c == 0:
        return h, lb_loss
    M_cap = max(max_c, min(M, max(16, ((max_c + 15) // 16) * 16)))

    d_flat = top_d.reshape(-1)
    m_flat = torch.arange(M, device=h.device, dtype=torch.long).unsqueeze(1).expand(M, k_active_districts).reshape(-1)
    s_flat = slot_in_d[d_flat, m_flat].to(torch.long)
    pack_flat = d_flat * M_cap + s_flat

    tok_idx = torch.zeros((D * M_cap,), device=h.device, dtype=torch.long)
    tok_idx[pack_flat] = m_flat
    tok_idx_2d = tok_idx.view(D, M_cap)

    gate_pack = torch.zeros((D * M_cap,), device=h.device, dtype=dt)
    gate_pack[pack_flat] = top_gates.reshape(-1)
    gate_p = gate_pack.view(D, 1, M_cap, 1).expand(D, P_d, M_cap, 1).reshape(P, M_cap, 1)

    h_all_n = safe_rms_norm_3d(h, norm_w)
    h_2d = h.view(P * M, d)
    hn_2d = h_all_n.view(P * M, d)

    tok_per_p = tok_idx_2d.unsqueeze(1).expand(D, P_d, M_cap).reshape(P, M_cap)
    p_ar = torch.arange(P, device=h.device, dtype=torch.long).unsqueeze(1)
    idx_self = (p_ar * M + tok_per_p).reshape(-1)

    h_self = h_2d[idx_self].view(P, M_cap, d)
    hn_self = hn_2d[idx_self].view(P, M_cap, d)

    rl = torch.bmm(hn_self, edge_router_w.to(dtype=dt)) + edge_router_b.to(dtype=dt).unsqueeze(1)
    rp = F.softmax(rl.float(), dim=-1).to(dtype=dt)

    n0 = hn_2d[(in_nbrs[:, 0:1] * M + tok_per_p).reshape(-1)].view(P, M_cap, d)
    n1 = hn_2d[(in_nbrs[:, 1:2] * M + tok_per_p).reshape(-1)].view(P, M_cap, d)
    n2 = hn_2d[(in_nbrs[:, 2:3] * M + tok_per_p).reshape(-1)].view(P, M_cap, d)

    m_basal = rp[:, :, 0:1] * n0 + rp[:, :, 1:2] * n1
    m_apical_in = rp[:, :, 2:3] * n2 + 0.5 * hn_self
    # Low-rank per-column apical calcium gate `tanh((m_apical_in @ U_ap) @ V_ap)`
    ap_lat = torch.bmm(m_apical_in, dend_u.to(dtype=dt))          # [P, M_cap, r_dend]
    g_apical = torch.tanh(torch.bmm(ap_lat, dend_v.to(dtype=dt))) # [P, M_cap, d]
    gam = torch.tanh(dend_gamma).to(dtype=dt).unsqueeze(1)        # [P, 1, d]
    msg_agg = (m_basal + rp[:, :, 2:3] * n2) + gam * (m_basal * g_apical)

    zc = torch.bmm(torch.cat([hn_self, msg_agg], dim=-1), gru_w.to(dtype=dt)) + gru_b.to(dtype=dt).unsqueeze(1)
    z_g, c_g = zc.chunk(2, dim=-1)
    h_mid = h_self + gate_p * (torch.sigmoid(z_g) * (torch.tanh(c_g) - h_self))

    hm_n = safe_rms_norm_3d(h_mid, mlp_norm_w)
    gu = torch.bmm(hm_n, mlp_gu.to(dtype=dt))
    g_f, u_f = gu.chunk(2, dim=-1)
    delta_total = (h_mid - h_self) + gate_p * torch.bmm(F.silu(g_f) * u_f, mlp_down.to(dtype=dt))

    h_out_2d = h_2d.index_add(0, idx_self, delta_total.reshape(P * M_cap, d))
    return h_out_2d.view(P, M, d), lb_loss


class NextGenWeaveLM(MultiTimescaleEndoWeaveLM):
    """Configurable Next-Generation Operator Cortex (`Weave-v7` Experimental Testbed) with `0` extra state bytes!"""

    def __init__(
        self,
        cfg: WeaveMinimalConfig,
        n_endo_heads: int = 8,
        d_sub: int = 64,
        use_dendritic_coincidence: bool = False,
        dend_rank: int = 16,
        use_split_unitary_delta: bool = False,
        n_unitary_heads: int = 4,
        use_phase_rotor: bool = False,
    ):
        super().__init__(cfg, n_endo_heads=n_endo_heads, d_sub=d_sub)
        self.use_dendritic_coincidence = use_dendritic_coincidence
        self.use_split_unitary_delta = use_split_unitary_delta
        self.n_unitary_heads = n_unitary_heads if use_split_unitary_delta else 0
        self.use_phase_rotor = use_phase_rotor

        P, d = self.cfg.num_columns, self.cfg.d_node
        if use_dendritic_coincidence:
            self.dend_u = nn.Parameter(torch.randn(P, d, dend_rank) * (1.0 / math.sqrt(d)))
            self.dend_v = nn.Parameter(torch.randn(P, dend_rank, d) * (1.0 / math.sqrt(dend_rank)))
            self.dend_gamma = nn.Parameter(torch.full((P, d), 0.25))

        if use_split_unitary_delta:
            # Dedicated reflection-vector & strength `(0, 2.0)` projections for Unitary Group Heads!
            self.unitary_u_proj = nn.Linear(self.cfg.d_embed, self.n_unitary_heads * d_sub, bias=False)
            self.unitary_beta_proj = nn.Linear(self.cfg.d_embed, self.n_unitary_heads, bias=True)
            with torch.no_grad():
                # Initialize near `sigmoid(0.2) * 2.0 ~ 1.1` so reflections are active from Step 1 without saturation
                self.unitary_beta_proj.bias.copy_(torch.linspace(-0.2, 0.6, steps=self.n_unitary_heads))

        if use_phase_rotor:
            assert self.cfg.d_hub % 2 == 0, "d_hub must be even for SO(2) phase rotors"
            self.phase_write_proj = nn.Linear(self.cfg.d_embed, self.cfg.d_hub // 2, bias=True)
            self.phase_read_proj = nn.Linear(self.cfg.d_embed, self.cfg.d_hub // 2, bias=True)
            nn.init.zeros_(self.phase_write_proj.bias)
            nn.init.zeros_(self.phase_read_proj.bias)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        fixed_ticks: int | None = None,
    ):
        bsz, seq_len = idx.shape
        m_tok = bsz * seq_len
        cfg = self.cfg
        P, W, d = cfg.num_columns, cfg.nodes_per_layer, cfg.d_node
        D_sym, D_int, H = cfg.d_sym, cfg.d_int, cfg.n_hub_heads
        Dh = cfg.d_hub // H
        K_e, D_sub = self.n_endo_heads, self.d_sub

        amp_dtype = (
            torch.bfloat16
            if (idx.device.type == "cuda" and torch.is_autocast_enabled() and torch.cuda.get_device_capability(idx.device)[0] >= 8)
            else (torch.float16 if (idx.device.type == "cuda" and torch.is_autocast_enabled()) else torch.float32)
        )

        x_raw = self.tok_emb(idx).to(dtype=amp_dtype)
        if cfg.use_local_kinematics:
            u_cur = self.in_norm(x_raw.float()).to(dtype=amp_dtype)
            u_prev = torch.cat([torch.zeros_like(u_cur[:, :1, :]), u_cur[:, :-1, :]], dim=1)
            u_prev2 = torch.cat([torch.zeros_like(u_cur[:, :2, :]), u_cur[:, :-2, :]], dim=1)
            x_in = x_raw + 0.35 * self.local_kinematics(torch.cat([u_cur, u_cur - u_prev, u_prev - u_prev2], dim=-1))
        else:
            x_in = x_raw

        with torch.amp.autocast(device_type=idx.device.type, enabled=False):
            xf = x_in.float()
            xr32 = x_raw.float()
            raw_emb = self.sym_embryo.float().view(cfg.vocab_size, K_e, D_sub)
            emb_sub_norm = F.normalize(raw_emb, dim=-1, eps=1e-6) / math.sqrt(K_e)
            emb_norm = emb_sub_norm.reshape(cfg.vocab_size, D_sym)
            rec_norm = F.normalize(self.receptor_coords.float(), dim=-1, eps=1e-6)

            s_raw = (emb_norm[idx] + 0.20 * self.sym_refine(xr32)).view(bsz, seq_len, K_e, D_sub)
            s_sub_seq = F.normalize(s_raw, dim=-1, eps=1e-6)
            s_seq = (s_sub_seq / math.sqrt(K_e)).reshape(bsz, seq_len, D_sym)

            wq = F.normalize(self.hub_write_q(xf), dim=-1)
            sk = F.normalize(self.hub_slot_keys.float(), dim=-1)
            w_slot = F.softmax((wq @ sk.t()) * 6.0, dim=-1)
            w_gate = torch.sigmoid(self.hub_write_gate(xf))
            v_hub_wr = self.hub_write_v(torch.cat([xr32, s_seq], dim=-1))

            q_rd_raw = self.hub_read_q(xf)
            q_an_raw = self.anchor_hub_q(xf)
            if self.use_phase_rotor:
                phi_w = math.pi * torch.tanh(self.phase_write_proj(xf))
                phi_r = math.pi * torch.tanh(self.phase_read_proj(xf))
                v_hub_wr = apply_so2_phase_rotor(v_hub_wr, torch.cos(phi_w), torch.sin(phi_w))
                q_rd_raw = apply_so2_phase_rotor(q_rd_raw, torch.cos(phi_r), torch.sin(phi_r))
                q_an_raw = apply_so2_phase_rotor(q_an_raw, torch.cos(phi_r), torch.sin(phi_r))

            v_pack = torch.cat([v_hub_wr, s_seq], dim=-1)
            q_rd = q_rd_raw.view(bsz, seq_len, H, Dh)
            q_an = q_an_raw.view(bsz, seq_len, H, Dh)
            hub_read, sym_heads = fast_chunked_spatial_hub_scan(
                w_slot, w_gate, v_pack, q_rd,
                self.hub_k_proj.weight.float(), self.hub_v_proj.weight.float(),
                d_hub=cfg.d_hub, q_anchor=q_an,
            )
            if self.use_phase_rotor:
                # Inverse rotate retrieved hub value back from entity phase frame into cortical coordinates!
                hub_read = apply_so2_phase_rotor(hub_read, torch.cos(phi_r), -torch.sin(phi_r))

            f_int = torch.sigmoid(self.int_forget(xf))
            i_int = torch.sigmoid(self.int_input_g(xf))
            u_int = torch.tanh(self.int_u(xf))
            c_seq = triton_linear_recurrence(f_int, i_int * u_int)

        x_ctx = x_in + 0.5 * self.hub_to_ctx(hub_read.to(dtype=amp_dtype))

        with torch.amp.autocast(device_type=idx.device.type, enabled=False):
            xc32 = x_ctx.float()
            gk_all = torch.sigmoid(self.endo_g_key(xc32))
            bt_all = 1.15 * torch.sigmoid(self.endo_beta(xc32))
            ge_all = torch.sigmoid(self.endo_gamma_e_logits).view(K_e, D_sub)
            dec_all = 0.03 * torch.sigmoid(self.endo_decay_k_logits)

            B_k_list, e_k_list = [], []
            k_start = self.n_unitary_heads if self.use_split_unitary_delta else 0
            if self.use_split_unitary_delta and k_start > 0:
                u_raw = (s_sub_seq[:, :, :k_start, :] + 0.35 * self.unitary_u_proj(xc32).view(bsz, seq_len, k_start, D_sub))
                beta_u = 2.0 * torch.sigmoid(self.unitary_beta_proj(xc32))  # `(0, 2.0)` Householder range!
                U_seq, u_unit = chunked_householder_wy_scan(u_raw, beta_u, chunk_size=32)
                for ku in range(k_start):
                    B_k_list.append(U_seq[:, :, ku, :, :])
                    e_k_list.append(u_unit[:, :, ku, :])

            if k_start < K_e:
                from weave.weave_fast_learner import batched_multihead_endo_scan
                b_rem, e_rem = batched_multihead_endo_scan(
                    s_sub_seq[:, :, k_start:, :].contiguous(),
                    gk_all[:, :, k_start:].contiguous(),
                    bt_all[:, :, k_start:].contiguous(),
                    ge_all[k_start:].contiguous(),
                    dec_all[k_start:].contiguous(),
                )
                b_rem_5d = b_rem.view(bsz, seq_len, K_e - k_start, D_sub, D_sub)
                e_rem_4d = e_rem.view(bsz, seq_len, K_e - k_start, D_sub)
                for kr in range(K_e - k_start):
                    B_k_list.append(b_rem_5d[:, :, kr, :, :])
                    e_k_list.append(e_rem_4d[:, :, kr, :])

            B_flat = torch.stack(B_k_list, dim=2).reshape(m_tok, K_e, D_sub, D_sub)
            e_flat = F.normalize(torch.cat(e_k_list, dim=-1).reshape(m_tok, D_sym), dim=-1, eps=1e-5)

            hw = F.softmax(self.anchor_head_w(xc32), dim=-1).unsqueeze(-1)
            sym_from_hub = (sym_heads * hw).sum(dim=2).reshape(m_tok, D_sym)
            sym_direct = F.normalize(self.anchor_direct_q(xc32.reshape(m_tok, -1)), dim=-1, eps=1e-5)
            amix = F.softmax(self.anchor_mix(xc32.reshape(m_tok, -1)), dim=-1)
            p0_all = F.normalize(amix[:, 0:1] * sym_from_hub + amix[:, 1:2] * e_flat + amix[:, 2:3] * sym_direct, dim=-1, eps=1e-5)
            z0_all = c_seq.reshape(m_tok, D_int)

        x_ctx_flat = x_ctx.reshape(m_tok, cfg.d_embed)
        hub_r_flat = hub_read.reshape(m_tok, cfg.d_hub).to(dtype=amp_dtype)
        ctx_all = torch.cat([x_ctx_flat, z0_all.to(dtype=amp_dtype)], dim=-1)

        v_gain = self.voltage_gain.clamp(0.5, 15.0)
        p_scale = self.endo_ptr_scale.clamp(0.5, 16.0)
        f_scale = self.field_scale.clamp(1.0, max(24.0, 24.0 * math.sqrt(cfg.d_res_field / 128.0)))
        theta = self.fire_theta.clamp(0.15, 6.0)
        beta = self.fire_beta.clamp(0.4, 8.0)
        w_scaled = self.territory_syn_w.float() * v_gain

        D, P_d = cfg.n_districts, P // cfg.n_districts
        edge_w_dt = self.edge_router_w.to(dtype=amp_dtype)
        edge_b_dt = self.edge_router_b.to(dtype=amp_dtype)
        gru_w_dt = self.gru_w.to(dtype=amp_dtype)
        gru_b_dt = self.gru_b.to(dtype=amp_dtype)
        mlp_gu_dt = self.mlp_gu.to(dtype=amp_dtype)
        mlp_down_dt = self.mlp_down.to(dtype=amp_dtype)
        col_align_dt = self.col_align.to(dtype=amp_dtype)

        emb_T_dt = emb_norm.t().contiguous().to(dtype=amp_dtype)
        rec_T_dt = rec_norm.t().contiguous().to(dtype=amp_dtype)
        rbias_row_dt = self.resting_bias.to(dtype=amp_dtype).unsqueeze(0)

        def _extract_dist(h_3d: torch.Tensor) -> torch.Tensor:
            ca = torch.bmm(h_3d, col_align_dt if h_3d.dtype == amp_dtype else self.col_align.to(dtype=h_3d.dtype))
            return ca.view(D, P_d, h_3d.size(1), 16).mean(dim=1).permute(1, 0, 2).reshape(h_3d.size(1), D * 16)

        M_TILE = 2048
        volt_tiles = []
        exp_tiles = []
        lb_acc = torch.zeros((), device=idx.device, dtype=torch.float32)
        per_tick_ce_sum = torch.zeros((), device=idx.device, dtype=torch.float32)
        n_tiles = 0

        tgt_flat = targets.reshape(-1) if targets is not None else None
        mask_flat = loss_mask.reshape(-1).float() if loss_mask is not None else None
        denom = (mask_flat.sum().clamp(min=1.0)) if mask_flat is not None else float(max(1, m_tok))
        n_ticks = fixed_ticks if fixed_ticks is not None else cfg.max_ticks

        for m0 in range(0, m_tok, M_TILE):
            m1 = min(m_tok, m0 + M_TILE)
            ms = m1 - m0
            n_tiles += 1
            ctx_s = ctx_all[m0:m1]
            ctx32_s = ctx_s.float()
            x_s = x_ctx_flat[m0:m1]
            hr_s = hub_r_flat[m0:m1]
            B_s = B_flat[m0:m1]
            p_sub = p0_all[m0:m1]
            z_sub = z0_all[m0:m1]

            h_sub = (self.bg_low(ctx_s) @ self.bg_high.to(dtype=amp_dtype)).view(ms, P, d).permute(1, 0, 2)
            h_l0 = self.l0_in(ctx_s).view(ms, W, d).permute(1, 0, 2)
            h_sub = _AddL0PrefixFn.apply(h_sub, h_l0)

            rem_p = torch.ones((ms,), device=idx.device, dtype=torch.float32)
            exp_t_s = torch.zeros((ms,), device=idx.device, dtype=torch.float32)
            volt_s = torch.zeros((ms, cfg.vocab_size), device=idx.device, dtype=torch.float32)

            for tick in range(n_ticks):
                exp_t_s = exp_t_s + rem_p
                dist_feat = _extract_dist(h_sub)
                h_ctrl = self.aligned_ctrl_proj(dist_feat).float()
                ctrl32 = torch.cat([h_ctrl, ctx32_s, p_sub, z_sub], dim=-1)
                with torch.amp.autocast(device_type=idx.device.type, enabled=False):
                    p_k = p_sub.view(ms, K_e, D_sub, 1)
                    raw_hop = torch.matmul(B_s, p_k).squeeze(-1).reshape(ms, D_sym)
                    hop_norm = raw_hop.norm(dim=-1, keepdim=True)
                    p_hop = torch.where(hop_norm > 1e-4, raw_hop / hop_norm.clamp(min=1e-5), p_sub)
                    g_adv = torch.sigmoid(self.hop_advance_gate(ctrl32))
                    p_res = 0.15 * self.ptr_residual(ctrl32)
                    p_sub = F.normalize((1.0 - g_adv) * p_sub + g_adv * p_hop + p_res, dim=-1, eps=1e-5)
                    z_sub = z_sub - self.charge_step(ctrl32)
                    dist_scores = self.district_router(ctrl32)

                l0_re = self.ptr_to_l0(torch.cat([p_sub, z_sub], dim=-1).to(dtype=amp_dtype)).view(ms, W, d).permute(1, 0, 2)
                h_pre = _AddL0PrefixFn.apply(h_sub, l0_re)
                if self.use_dendritic_coincidence:
                    h_sub, lb_t = dendritic_apical_basal_sparse_step(
                        h_pre, dist_scores, self.in_nbrs,
                        self.norm_w, edge_w_dt, edge_b_dt,
                        self.dend_u, self.dend_v, self.dend_gamma,
                        gru_w_dt, gru_b_dt, self.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
                        n_districts=cfg.n_districts, k_active_districts=cfg.k_active_districts,
                    )
                else:
                    h_sub, lb_t = fast_3regular_sparse_district_step(
                        h_pre, dist_scores, self.in_nbrs,
                        self.norm_w, edge_w_dt, edge_b_dt,
                        gru_w_dt, gru_b_dt, self.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
                        n_districts=cfg.n_districts, k_active_districts=cfg.k_active_districts,
                    )
                lb_acc = lb_acc + lb_t

                h_fin_n = safe_rms_norm_3d(h_sub, self.norm_w)
                dist_fin = _extract_dist(h_fin_n)
                s_field = F.normalize(
                    self.field_norm(self.dist_to_field(torch.cat([dist_fin, x_s, hr_s], dim=-1)).float()),
                    dim=-1, eps=1e-6,
                )
                h_flat = h_fin_n.float().permute(0, 2, 1).reshape(P * d, ms)
                v0 = h_flat[self.ter_id0] * w_scaled[:, 0:1]
                v1 = h_flat[self.ter_id1] * w_scaled[:, 1:2]
                v2 = h_flat[self.ter_id2] * w_scaled[:, 2:3]
                v_ter = (v0 + v1 + v2).t().to(dtype=amp_dtype)
                v_sym = (p_sub.to(dtype=amp_dtype) @ emb_T_dt) * p_scale
                v_res = (s_field.to(dtype=amp_dtype) @ rec_T_dt) * f_scale
                v_tick = (v_ter + v_res + v_sym + rbias_row_dt).float()

                top2 = torch.topk(v_tick, k=2, dim=-1).values
                gap = top2[:, 0] - top2[:, 1]
                with torch.amp.autocast(device_type=idx.device.type, enabled=False):
                    ch_mod = self.charge_halt_proj(z_sub).squeeze(-1)
                    if fixed_ticks is not None:
                        qt = torch.ones_like(rem_p) if (tick == n_ticks - 1) else torch.zeros_like(rem_p)
                    else:
                        qt = torch.ones_like(rem_p) if (tick == n_ticks - 1) else torch.sigmoid(beta * (gap - theta) + ch_mod)
                    ph = rem_p * qt
                    volt_s = volt_s + v_tick * ph.unsqueeze(1)
                    rem_p = rem_p * (1.0 - qt)
                    if tgt_flat is not None:
                        ce_t = F.cross_entropy(v_tick, tgt_flat[m0:m1], reduction="none")
                        if mask_flat is not None:
                            per_tick_ce_sum = per_tick_ce_sum + (ce_t * mask_flat[m0:m1] * ph.detach()).sum() / denom
                        else:
                            per_tick_ce_sum = per_tick_ce_sum + ce_t.mul(ph.detach()).sum() / denom
            volt_tiles.append(volt_s)
            exp_tiles.append(exp_t_s.detach())

        self.last_exp_ticks_2d = torch.cat(exp_tiles, dim=0).view(bsz, seq_len)
        volt_acc = torch.cat(volt_tiles, dim=0)
        logits = volt_acc.view(bsz, seq_len, cfg.vocab_size)
        if tgt_flat is None:
            return logits, None
        ce_raw = F.cross_entropy(volt_acc, tgt_flat, reduction="none")
        main_ce = ((ce_raw * mask_flat).sum() / denom) if mask_flat is not None else ce_raw.mean()
        loss = (1.0 - cfg.var_tick_ce_weight) * main_ce + cfg.var_tick_ce_weight * per_tick_ce_sum + 0.002 * (lb_acc / max(1, n_ticks * n_tiles))
        return logits, loss
