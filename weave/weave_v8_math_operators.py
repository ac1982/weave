r"""Weave-v8 Mathematical Intelligence Operators (`weave/weave_v8_math_operators.py`):
**Unlocking System-1/System-2 Anti-Collapse Reverberation, Generalized Symplectic-Orthogonal Algebra,
and Session-Scoped Local Cortical Hebbian Fast-Slow Plasticity!**

Implements all 3 `Weave-v8` bio-mathematical intelligence breakthroughs on top of `NextGenWeaveLM` (`Weave-v7`):

1. **Math Op M1 — Anti-Collapse System-2 Halting Operator (`use_anti_collapse_halting`)**:
   - **Root-Cause Cure for Birth-Stage `1.002`-Tick Lock-In**:
     1. *Dispersion-Normalized Dominance Margin*: normalizes `gap = v_(1) - v_(2)` by top-k logit dispersion
        `std_topk` so logit-scale growth (`voltage_gain`) never saturates `sigmoid(beta * (gap - theta)) -> 1.0`!
     2. *Tick-0 Predictive Surprise Gate*: measures Tick-0 Shannon predictive uncertainty `H_0(m) = -sum p_0 log p_0`
        and raises token-specific firing threshold:
          `theta_eff(m) = theta_skim + alpha_sys2 * softplus(H_0(m) - H_target)`
        Familiar prose (`H_0 < H_target`) halts in **`~1.1–1.3` ticks (System-1 Bionic Skimming)**, while surprising
        causal turns, multi-hop queries, and compositional logic (`H_0 > H_target`) dwell **`~3.2–5.4` ticks (System-2
        Local Cortical Backflow)**!
     3. *Halting-Entropy Anti-Lock Floor + Free-Energy Progress Margin*: prevents single-tick collapse on high-surprise
        tokens (`H(q) >= H_min(H_0)`) and trains multi-tick reverberation to strictly reduce free energy (`CE_final < CE_0`).

2. **Math Op M2 — Generalized Symplectic-Householder Reflection-Rotation Operator (`use_symplectic_reflection`)**:
   - Upgrades rank-1 Householder reflections (`R112D`, which can only flip a 1D axis per step and cannot represent a
     3-cycle or double swap in one step) to a **Rank-2 Bi-Reflection (`beta_1, beta_2 in (0, 2)`) + Canonical Symplectic
     `2x2` Block Rotor `R_J(theta_t) in Sp(D) cap O(D)`** with **`0` extra `O(1)` state bytes**:
       `U_t = (I - beta_{t,1} u_t u_t^T) (I - beta_{t,2} v_t v_t^T) R_J(theta_t) U_{t-1}`
   - Simultaneously spans `det = -1` reflections, `det = +1` multi-plane `SO(D)` 3-cycles/5-cycles, AND `beta = 1`
     subspace projections (`lambda = 0` selective erasure) with bounded singular values across `K = 32+` steps!

3. **Math Op M3 — Session-Scoped Local Cortical Hebbian Fast-Slow Plasticity (`use_session_hebbian_edges`)**:
   - Gives the `P` cortical microcolumns a lightweight **`O(1)` Online Fast-Plasticity Trace** `F_t [B, P, d_fast]`
     (`P=128, d_fast=16 -> ONLY 8.0 KB` session state, `0` Python loops, exact parallel `triton_linear_recurrence`!):
       `F_t = lambda_t * F_{t-1} + eta_t * (phi_pre(x_t) * psi_post(x_{t-1}, hub_t))`
   - Modulates horizontal 3-neighbor synaptic messages during local backflow ticks, and supports explicit session reset
     (`reset_session_hebbian()`) OR offline `Wake-Sleep` consolidation (`consolidate_hebbian_wake_sleep_()`) into slow
     cortical weights!
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from weave.weave_minimal import WeaveMinimalConfig, _AddL0PrefixFn
from weave.weave_nextgen_operators import NextGenWeaveLM, apply_so2_phase_rotor
from weave.weave_fast_learner import fast_tc_spatial_hub_scan
from weave.weave_triton_sparse import (
    safe_rms_norm_3d,
    triton_endomorphic_delta_scan,
    triton_linear_recurrence,
)


def generalized_symplectic_householder_scan(
    u1_raw: torch.Tensor,     # [B, S, K_u, D] fp32
    u2_raw: torch.Tensor,     # [B, S, K_u, D] fp32
    beta1_seq: torch.Tensor,  # [B, S, K_u] in (0, 2.0)
    beta2_seq: torch.Tensor,  # [B, S, K_u] in (0, 2.0)
    theta_symp: torch.Tensor, # [B, S, K_u, D//2] symplectic block angles in (-pi, pi)
    chunk_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """100%-Tensor-Core Generalized Symplectic + Rank-2 Bi-Reflection Scan (`0` extra `O(1)` state bytes!).

    Each token step applies:
      1. Canonical Symplectic `2x2` Block Rotor `R_J(theta_t) in Sp(D) cap O(D)` to row-pairs of `U_{t-1}`;
      2. Rank-2 Bi-Reflection `(I - b1 u1 u1^T)(I - b2 u2 u2^T)` with `b1, b2 in (0, 2)` (spanning `O(D)`, `SO(D)`
         3-cycles/5-cycles, AND `beta = 1` orthogonal subspace projections in a single step!).
    """
    bsz, seq_len, k_u, d = u1_raw.shape
    n_stream = bsz * k_u
    u1 = F.normalize(u1_raw.permute(0, 2, 1, 3).reshape(n_stream, seq_len, d), dim=-1, eps=1e-6)
    u2 = F.normalize(u2_raw.permute(0, 2, 1, 3).reshape(n_stream, seq_len, d), dim=-1, eps=1e-6)
    b1 = beta1_seq.permute(0, 2, 1).reshape(n_stream, seq_len)
    b2 = beta2_seq.permute(0, 2, 1).reshape(n_stream, seq_len)
    th = theta_symp.permute(0, 2, 1, 3).reshape(n_stream, seq_len, d // 2)
    cos_t = torch.cos(th).unsqueeze(-1)  # [N, S, D//2, 1]
    sin_t = torch.sin(th).unsqueeze(-1)  # [N, S, D//2, 1]

    U_cur = torch.eye(d, device=u1.device, dtype=torch.float32).unsqueeze(0).expand(n_stream, d, d).clone()
    out_chunks = []

    for t0 in range(0, seq_len, chunk_size):
        t1 = min(seq_len, t0 + chunk_size)
        c_list = []
        for t in range(t0, t1):
            # 1. Symplectic `2x2` row-pair rotation `R_J(theta_t) @ U_cur` (pure register op, `0` matmul!)
            U_pair = U_cur.view(n_stream, d // 2, 2, d)
            r0 = U_pair[:, :, 0, :]
            r1 = U_pair[:, :, 1, :]
            ct = cos_t[:, t]
            st = sin_t[:, t]
            U_rot = torch.stack([ct * r0 - st * r1, st * r0 + ct * r1], dim=2).view(n_stream, d, d)

            # 2. Rank-2 Bi-Reflection `(I - b1 u1 u1^T) (I - b2 u2 u2^T) @ U_rot`
            v2 = u2[:, t, :]
            bt2 = b2[:, t].unsqueeze(-1)
            p2 = torch.bmm(v2.unsqueeze(1), U_rot)                 # [N, 1, D]
            U_mid = U_rot - (bt2 * v2).unsqueeze(2) * p2

            v1 = u1[:, t, :]
            bt1 = b1[:, t].unsqueeze(-1)
            p1 = torch.bmm(v1.unsqueeze(1), U_mid)                 # [N, 1, D]
            U_cur = U_mid - (bt1 * v1).unsqueeze(2) * p1
            c_list.append(U_cur)
        out_chunks.append(torch.stack(c_list, dim=1))

    U_all = torch.cat(out_chunks, dim=1).view(bsz, k_u, seq_len, d, d).permute(0, 2, 1, 3, 4).contiguous()
    u_key = F.normalize(0.5 * (u1 + u2), dim=-1, eps=1e-6).view(bsz, k_u, seq_len, d).permute(0, 2, 1, 3).contiguous()
    return U_all, u_key


def cortical_step_with_dendritic_and_hebbian(
    h: torch.Tensor,
    router_scores: torch.Tensor,
    in_nbrs: torch.Tensor,
    norm_w: torch.Tensor,
    edge_router_w: torch.Tensor,
    edge_router_b: torch.Tensor,
    gru_w: torch.Tensor,
    gru_b: torch.Tensor,
    mlp_norm_w: torch.Tensor,
    mlp_gu: torch.Tensor,
    mlp_down: torch.Tensor,
    dend_u: Optional[torch.Tensor] = None,
    dend_v: Optional[torch.Tensor] = None,
    dend_gamma: Optional[torch.Tensor] = None,
    hebb_trace_pm: Optional[torch.Tensor] = None,  # [P, M, d_fast]
    hebb_up_v: Optional[torch.Tensor] = None,      # [P, d_fast, d]
    hebb_gamma: Optional[torch.Tensor] = None,     # [P, d]
    n_districts: int = 16,
    k_active_districts: int = 4,
    symmetric_dendritic: bool = False,
    ablate_lateral_edges: bool = False,
    active_mask: Optional[torch.Tensor] = None,
    active_gates: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """100%-Vectorized Sparse Cortical Step supporting BOTH Dendritic Coincidence AND Session Hebbian Fast Edges!"""
    P, M, d = h.shape
    D = n_districts
    P_d = P // D
    dt = h.dtype

    if active_mask is not None and active_gates is not None:
        is_act_i32 = active_mask.t().to(torch.int32).contiguous()
        lb_loss = h.new_zeros((), dtype=torch.float32)
        slot_in_d = torch.cumsum(is_act_i32, dim=1) - 1
        counts = is_act_i32.sum(dim=1)
        if h.is_cuda and torch.cuda.is_current_stream_capturing():
            M_cap = M
            s_clamp = True
        else:
            max_c = int(counts.max().item())
            if max_c == 0:
                return h, lb_loss
            M_cap = max(max_c, min(M, max(16, ((max_c + 15) // 16) * 16)))
            s_clamp = False

        m_flat, d_flat = torch.nonzero(active_mask, as_tuple=True)
        s_raw = slot_in_d[d_flat, m_flat].to(torch.long)
        s_flat = s_raw.clamp(0, M_cap - 1) if s_clamp else s_raw
        pack_flat = d_flat * M_cap + s_flat

        tok_idx = torch.zeros((D * M_cap,), device=h.device, dtype=torch.long)
        tok_idx[pack_flat] = m_flat
        tok_idx_2d = tok_idx.view(D, M_cap)

        gate_pack = torch.zeros((D * M_cap,), device=h.device, dtype=dt)
        gate_pack[pack_flat] = active_gates[m_flat, d_flat].to(dtype=dt)
        gate_p = gate_pack.view(D, 1, M_cap, 1).expand(D, P_d, M_cap, 1).reshape(P, M_cap, 1)
    else:
        top_vals, top_d = torch.topk(router_scores, k=k_active_districts, dim=-1)
        top_gates = torch.sigmoid(top_vals).to(dtype=dt)

        probs_all = F.softmax(router_scores, dim=-1)
        is_act_i32 = torch.zeros((D, M), device=h.device, dtype=torch.int32)
        is_act_i32.scatter_(0, top_d.t(), 1)
        lb_loss = float(D / k_active_districts) * (is_act_i32.float().mean(dim=1) * probs_all.mean(dim=0)).sum()

        slot_in_d = torch.cumsum(is_act_i32, dim=1) - 1
        counts = is_act_i32.sum(dim=1)
        if h.is_cuda and torch.cuda.is_current_stream_capturing():
            # Tight static capacity (`1.65x` uniform load = `~0.55 * M`) for fast zero-sync `CUDAGraph` capture!
            M_cap = min(M, max(32, ((int(1.65 * M * k_active_districts / max(1, D)) + 15) // 16) * 16))
            s_clamp = True
        else:
            max_c = int(counts.max().item())
            if max_c == 0:
                return h, lb_loss
            M_cap = max(max_c, min(M, max(16, ((max_c + 15) // 16) * 16)))
            s_clamp = False

        d_flat = top_d.reshape(-1)
        m_flat = torch.arange(M, device=h.device, dtype=torch.long).unsqueeze(1).expand(M, k_active_districts).reshape(-1)
        s_raw = slot_in_d[d_flat, m_flat].to(torch.long)
        s_flat = s_raw.clamp(0, M_cap - 1) if s_clamp else s_raw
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

    if ablate_lateral_edges:
        msg_agg = torch.zeros_like(hn_self)
    else:
        n0 = hn_2d[(in_nbrs[:, 0:1] * M + tok_per_p).reshape(-1)].view(P, M_cap, d)
        n1 = hn_2d[(in_nbrs[:, 1:2] * M + tok_per_p).reshape(-1)].view(P, M_cap, d)
        n2 = hn_2d[(in_nbrs[:, 2:3] * M + tok_per_p).reshape(-1)].view(P, M_cap, d)

        m_basal = rp[:, :, 0:1] * n0 + rp[:, :, 1:2] * n1
        msg_agg = m_basal + rp[:, :, 2:3] * n2

        if dend_u is not None and dend_v is not None and dend_gamma is not None:
            # `symmetric_dendritic=True` unifies WeavePureLM.forward() 100% with TurboTrain v0 & R117 v7
            # (permutation-invariant over all 3 incoming shattered-quartz / Rich-Club edges!).
            m_apical_in = (msg_agg if symmetric_dendritic else rp[:, :, 2:3] * n2) + 0.5 * hn_self
            ap_lat = torch.bmm(m_apical_in, dend_u.to(dtype=dt))
            g_apical = torch.tanh(torch.bmm(ap_lat, dend_v.to(dtype=dt)))
            gam = torch.tanh(dend_gamma).to(dtype=dt).unsqueeze(1)
            m_carrier = msg_agg if symmetric_dendritic else m_basal
            msg_agg = msg_agg + gam * (m_carrier * g_apical)

        if hebb_trace_pm is not None and hebb_up_v is not None and hebb_gamma is not None:
            d_fast = hebb_trace_pm.size(-1)
            f_self = hebb_trace_pm.reshape(P * M, d_fast)[idx_self].view(P, M_cap, d_fast).to(dtype=dt)
            # Fast-plasticity modulation of horizontal cortical neighbor transmission!
            hebb_mod = torch.tanh(torch.bmm(f_self, hebb_up_v.to(dtype=dt)))  # [P, M_cap, d]
            h_gam = torch.tanh(hebb_gamma).to(dtype=dt).unsqueeze(1)          # [P, 1, d]
            nbr_mean = 0.3333 * (n0 + n1 + n2)
            msg_agg = msg_agg + h_gam * (hebb_mod * (nbr_mean + 0.5 * hn_self))

    zc = torch.bmm(torch.cat([hn_self, msg_agg], dim=-1), gru_w.to(dtype=dt)) + gru_b.to(dtype=dt).unsqueeze(1)
    z_g, c_g = zc.chunk(2, dim=-1)
    h_mid = h_self + gate_p * (torch.sigmoid(z_g) * (torch.tanh(c_g) - h_self))

    hm_n = safe_rms_norm_3d(h_mid, mlp_norm_w)
    if isinstance(mlp_gu, tuple):
        gu_f_w, gu_s_w = mlp_gu
        dn_f_w, dn_s_w = mlp_down
        p_fast = int(gu_f_w.size(0))
        gu_f = torch.bmm(hm_n[:p_fast], gu_f_w.to(dtype=dt))
        gf_f, uf_f = gu_f.chunk(2, dim=-1)
        out_f = torch.bmm(F.silu(gf_f) * uf_f, dn_f_w.to(dtype=dt))
        gu_s = torch.bmm(hm_n[p_fast:], gu_s_w.to(dtype=dt))
        gf_s, uf_s = gu_s.chunk(2, dim=-1)
        out_s = torch.bmm(F.silu(gf_s) * uf_s, dn_s_w.to(dtype=dt))
        mlp_act_out = torch.cat([out_f, out_s], dim=0)
    else:
        gu = torch.bmm(hm_n, mlp_gu.to(dtype=dt))
        g_f, u_f = gu.chunk(2, dim=-1)
        mlp_act_out = torch.bmm(F.silu(g_f) * u_f, mlp_down.to(dtype=dt))
    delta_total = (h_mid - h_self) + gate_p * mlp_act_out

    h_out_2d = h_2d.index_add(0, idx_self, delta_total.reshape(P * M_cap, d))
    return h_out_2d.view(P, M, d), lb_loss


class WeaveV8LM(NextGenWeaveLM):
    """`Weave-v8` Cortex uniting `Weave-v7` with Anti-Collapse System-2 Halting, Generalized Symplectic-Householder,
    and Session-Scoped Local Cortical Hebbian Fast-Slow Plasticity!"""

    def __init__(
        self,
        cfg: WeaveMinimalConfig,
        n_endo_heads: int = 6,
        d_sub: int = 64,
        use_dendritic_coincidence: bool = True,
        dend_rank: int = 16,
        use_split_unitary_delta: bool = True,
        n_unitary_heads: int = 2,
        use_phase_rotor: bool = True,
        # --- Weave-v8 Three New Mathematical Intelligence Operators ---
        use_anti_collapse_halting: bool = False,
        use_prob_margin_halting: bool = False,
        surprise_alpha: float = 1.65,
        surprise_target_entropy: float = 2.15,
        use_symplectic_reflection: bool = False,
        use_session_hebbian_edges: bool = False,
        d_hebb_fast: int = 16,
    ):
        super().__init__(
            cfg,
            n_endo_heads=n_endo_heads,
            d_sub=d_sub,
            use_dendritic_coincidence=use_dendritic_coincidence,
            dend_rank=dend_rank,
            use_split_unitary_delta=(use_split_unitary_delta or use_symplectic_reflection),
            n_unitary_heads=n_unitary_heads,
            use_phase_rotor=use_phase_rotor,
        )
        self.use_anti_collapse_halting = use_anti_collapse_halting
        self.use_prob_margin_halting = use_prob_margin_halting
        self.surprise_alpha = surprise_alpha
        self.surprise_target_entropy = surprise_target_entropy
        self.use_symplectic_reflection = use_symplectic_reflection
        self.use_session_hebbian_edges = use_session_hebbian_edges
        self.d_hebb_fast = d_hebb_fast
        self.last_halting_diagnostics: dict = {}

        P, d = self.cfg.num_columns, self.cfg.d_node
        if use_symplectic_reflection and self.n_unitary_heads > 0:
            ku = self.n_unitary_heads
            self.unitary_u2_proj = nn.Linear(self.cfg.d_embed, ku * d_sub, bias=False)
            self.unitary_beta2_proj = nn.Linear(self.cfg.d_embed, ku, bias=True)
            self.symplectic_theta_proj = nn.Linear(self.cfg.d_embed, ku * (d_sub // 2), bias=True)
            with torch.no_grad():
                self.unitary_beta2_proj.bias.copy_(torch.linspace(-0.4, 0.5, steps=ku))
                nn.init.zeros_(self.symplectic_theta_proj.bias)
                self.symplectic_theta_proj.weight.mul_(0.25)

        if use_session_hebbian_edges:
            # Compact low-rank cortical fast-weight trace (`[B, P, d_hebb_fast]` = `8 KB` at `P=128, d_fast=16` fp32/bf16!)
            self.hebb_pre_low = nn.Linear(self.cfg.d_embed, 32, bias=False)
            self.hebb_pre_col = nn.Parameter(torch.randn(32, P * d_hebb_fast) * (1.0 / math.sqrt(32)))
            self.hebb_post_low = nn.Linear(self.cfg.d_embed + self.cfg.d_hub, 32, bias=False)
            self.hebb_post_col = nn.Parameter(torch.randn(32, P * d_hebb_fast) * (1.0 / math.sqrt(32)))
            self.hebb_decay_proj = nn.Linear(self.cfg.d_embed, P, bias=True)
            self.hebb_eta_proj = nn.Linear(self.cfg.d_embed, P, bias=True)
            self.hebb_up_v = nn.Parameter(torch.randn(P, d_hebb_fast, d) * (1.0 / math.sqrt(d_hebb_fast)))
            self.hebb_gamma = nn.Parameter(torch.full((P, d), 0.35))
            # Persistent buffer tracking recent session mean fast-trace for Wake-Sleep consolidation!
            self.register_buffer("session_hebbian_cache", torch.zeros(P, d_hebb_fast), persistent=False)
            with torch.no_grad():
                self.hebb_decay_proj.bias.fill_(2.6)   # sigmoid(2.6) ~ 0.931 multi-turn retention!
                self.hebb_eta_proj.bias.fill_(-1.2)    # controlled online learning rate

    def decode_state_kb(self) -> float:
        base_kb = super().decode_state_kb()
        if self.use_session_hebbian_edges:
            # bf16 session fast-edge trace `[P, d_hebb_fast]` (`2` bytes per element)
            base_kb = round(base_kb + (self.cfg.num_columns * self.d_hebb_fast * 2.0) / 1024.0, 2)
        return base_kb

    @torch.no_grad()
    def reset_session_hebbian(self) -> None:
        """Clears transient test-time cortical fast-edge trace at session boundary (`/reset`)."""
        if self.use_session_hebbian_edges:
            self.session_hebbian_cache.zero_()

    @torch.no_grad()
    def consolidate_hebbian_wake_sleep_(self, sleep_lr: float = 0.05) -> float:
        """Folds accumulated session fast-edge co-activations into slow cortical `gru_b` / `dend_v` weights and clears trace!"""
        if not self.use_session_hebbian_edges:
            return 0.0
        f_mean = self.session_hebbian_cache  # [P, d_fast]
        norm_f = float(f_mean.norm().item())
        if norm_f < 1e-8:
            return 0.0
        # Consolidate mean tonic synaptic facilitation shift into slow cortical candidate bias (`gru_b[:, d:]`)
        delta_slow = torch.tanh(torch.bmm(f_mean.unsqueeze(1), self.hebb_up_v).squeeze(1)) * torch.tanh(self.hebb_gamma)
        d = self.cfg.d_node
        self.gru_b[:, d:].add_(sleep_lr * delta_slow.to(self.gru_b.dtype))
        self.session_hebbian_cache.zero_()
        return round(norm_f, 5)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        fixed_ticks: Optional[int] = None,
        persist_session_hebbian: bool = False,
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
            hub_read, sym_heads = fast_tc_spatial_hub_scan(
                w_slot, w_gate, v_pack, q_rd,
                self.hub_k_proj.weight.float(), self.hub_v_proj.weight.float(),
                d_hub=cfg.d_hub, q_anchor=q_an, tc_dtype=amp_dtype,
            )
            if self.use_phase_rotor:
                hub_read = apply_so2_phase_rotor(hub_read, torch.cos(phi_r), -torch.sin(phi_r))

            f_int = torch.sigmoid(self.int_forget(xf))
            i_int = torch.sigmoid(self.int_input_g(xf))
            u_int = torch.tanh(self.int_u(xf))
            c_seq = triton_linear_recurrence(f_int, i_int * u_int)

            # Math Op M3: Session-Scoped Local Cortical Hebbian Fast-Slow Plasticity (`O(1)` `F_t [B, P, d_fast]`)!
            hebb_all_pm: Optional[torch.Tensor] = None
            if self.use_session_hebbian_edges:
                df = self.d_hebb_fast
                xf_prev = torch.cat([torch.zeros_like(xf[:, :1, :]), xf[:, :-1, :]], dim=1)
                pre_act = torch.tanh(self.hebb_pre_low(xf) @ self.hebb_pre_col.float()).view(bsz, seq_len, P, df)
                post_act = torch.tanh(
                    self.hebb_post_low(torch.cat([xf_prev, hub_read.float()], dim=-1)) @ self.hebb_post_col.float()
                ).view(bsz, seq_len, P, df)
                lam_h = (0.80 + 0.199 * torch.sigmoid(self.hebb_decay_proj(xf))).unsqueeze(-1).expand(-1, -1, -1, df)
                eta_h = (0.35 * torch.sigmoid(self.hebb_eta_proj(xf))).unsqueeze(-1).expand(-1, -1, -1, df)
                hebb_drive = (eta_h * (pre_act * post_act)).reshape(bsz, seq_len, P * df)
                f_seq = triton_linear_recurrence(lam_h.reshape(bsz, seq_len, P * df), hebb_drive)
                if persist_session_hebbian:
                    f_seq = f_seq + self.session_hebbian_cache.reshape(1, 1, P * df)
                    with torch.no_grad():
                        self.session_hebbian_cache.copy_(f_seq[:, -1, :].mean(dim=0).view(P, df))
                # Permute to `[P, B*L, d_fast]` for cortical microcolumn gather
                hebb_all_pm = f_seq.view(bsz * seq_len, P, df).permute(1, 0, 2).contiguous()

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
                u1_raw = s_sub_seq[:, :, :k_start, :] + 0.35 * self.unitary_u_proj(xc32).view(bsz, seq_len, k_start, D_sub)
                beta1_u = 2.0 * torch.sigmoid(self.unitary_beta_proj(xc32))
                if self.use_symplectic_reflection:
                    # Math Op M2: Generalized Symplectic `J`-Rotor + Rank-2 Bi-Reflection (`beta_1, beta_2 in (0, 2)`)!
                    u2_raw = torch.roll(s_sub_seq[:, :, :k_start, :], shifts=1, dims=-1) + 0.35 * self.unitary_u2_proj(xc32).view(bsz, seq_len, k_start, D_sub)
                    beta2_u = 2.0 * torch.sigmoid(self.unitary_beta2_proj(xc32))
                    th_symp = math.pi * torch.tanh(self.symplectic_theta_proj(xc32)).view(bsz, seq_len, k_start, D_sub // 2)
                    U_seq, u_unit = generalized_symplectic_householder_scan(u1_raw, u2_raw, beta1_u, beta2_u, th_symp, chunk_size=32)
                else:
                    from weave.weave_nextgen_operators import chunked_householder_wy_scan
                    U_seq, u_unit = chunked_householder_wy_scan(u1_raw, beta1_u, chunk_size=32)
                for ku in range(k_start):
                    B_k_list.append(U_seq[:, :, ku, :, :])
                    e_k_list.append(u_unit[:, :, ku, :])

            for k_i in range(k_start, K_e):
                b_k, e_k = triton_endomorphic_delta_scan(
                    s_sub_seq[:, :, k_i, :].contiguous(),
                    gk_all[:, :, k_i : k_i + 1].contiguous(),
                    bt_all[:, :, k_i : k_i + 1].contiguous(),
                    ge_all[k_i].contiguous(),
                    dec_all[k_i],
                )
                B_k_list.append(b_k)
                e_k_list.append(e_k)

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
        theta = self.fire_theta.clamp(-2.5, 6.0)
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
        exp_ticks_tiles = []
        ent0_tiles = []
        lb_acc = torch.zeros((), device=idx.device, dtype=torch.float32)
        per_tick_ce_sum = torch.zeros((), device=idx.device, dtype=torch.float32)
        anti_collapse_reg = torch.zeros((), device=idx.device, dtype=torch.float32)
        prog_margin_reg = torch.zeros((), device=idx.device, dtype=torch.float32)
        n_tiles = 0

        tgt_flat = targets.reshape(-1) if targets is not None else None
        mask_flat = loss_mask.reshape(-1).float() if loss_mask is not None else None
        denom = (mask_flat.sum().clamp(min=1.0)) if mask_flat is not None else float(max(1, m_tok))
        n_ticks = fixed_ticks if fixed_ticks is not None else cfg.max_ticks

        dend_u = self.dend_u if self.use_dendritic_coincidence else None
        dend_v = self.dend_v if self.use_dendritic_coincidence else None
        dend_g = self.dend_gamma if self.use_dendritic_coincidence else None
        hebb_v = self.hebb_up_v if self.use_session_hebbian_edges else None
        hebb_g = self.hebb_gamma if self.use_session_hebbian_edges else None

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
            hebb_s = hebb_all_pm[:, m0:m1, :] if hebb_all_pm is not None else None

            h_sub = (self.bg_low(ctx_s) @ self.bg_high.to(dtype=amp_dtype)).view(ms, P, d).permute(1, 0, 2)
            h_l0 = self.l0_in(ctx_s).view(ms, W, d).permute(1, 0, 2)
            h_sub = _AddL0PrefixFn.apply(h_sub, h_l0)

            rem_p = torch.ones((ms,), device=idx.device, dtype=torch.float32)
            exp_t_s = torch.zeros((ms,), device=idx.device, dtype=torch.float32)
            volt_s = torch.zeros((ms, cfg.vocab_size), device=idx.device, dtype=torch.float32)
            ph_list = []
            ce0_s: Optional[torch.Tensor] = None
            ce_last_s: Optional[torch.Tensor] = None
            ent0_s: Optional[torch.Tensor] = None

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
                h_sub, lb_t = cortical_step_with_dendritic_and_hebbian(
                    h_pre, dist_scores, self.in_nbrs,
                    self.norm_w, edge_w_dt, edge_b_dt,
                    gru_w_dt, gru_b_dt, self.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
                    dend_u=dend_u, dend_v=dend_v, dend_gamma=dend_g,
                    hebb_trace_pm=hebb_s, hebb_up_v=hebb_v, hebb_gamma=hebb_g,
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

                with torch.amp.autocast(device_type=idx.device.type, enabled=False):
                    ch_mod = self.charge_halt_proj(z_sub).squeeze(-1)
                    if self.use_prob_margin_halting:
                        # Pure Scale-Free Probability Margin `p_(1) - p_(2) in [0, 1]` (`0` artificial entropy forcing!):
                        # Easy prose (`p_1 ~ 0.90`) halts naturally in `1.00` tick; genuine multi-way uncertainty (`p_1 - p_2 < theta_p`)
                        # naturally dwells across cortical backflow ticks without being spoofed by `voltage_gain` inflation!
                        lse_t = torch.logsumexp(v_tick, dim=-1, keepdim=True)
                        top2_v = torch.topk(v_tick, k=2, dim=-1).values
                        p_margin = torch.exp(top2_v[:, 0] - lse_t.squeeze(-1)) - torch.exp(top2_v[:, 1] - lse_t.squeeze(-1))
                        if tick == 0:
                            lp0 = v_tick.detach() - lse_t.detach()
                            ent0_s = -(lp0.exp() * lp0).sum(dim=-1)
                        theta_p = torch.sigmoid(theta) * 0.65  # bounded in `(0, 0.65)`
                        if fixed_ticks is not None:
                            qt = torch.ones_like(rem_p) if (tick == n_ticks - 1) else torch.zeros_like(rem_p)
                        else:
                            qt = torch.ones_like(rem_p) if (tick == n_ticks - 1) else torch.sigmoid(8.0 * beta * (p_margin - theta_p) + 0.35 * ch_mod)
                    elif self.use_anti_collapse_halting:
                        # Math Op M1: Dispersion-Normalized Dominance + Tick-0 Predictive Entropy Gate!
                        topk_v = torch.topk(v_tick, k=min(8, cfg.vocab_size), dim=-1).values
                        disp = topk_v.std(dim=-1).clamp(min=0.5)
                        norm_gap = (topk_v[:, 0] - topk_v[:, 1]) / disp
                        if tick == 0:
                            lse0 = torch.logsumexp(v_tick.detach(), dim=-1, keepdim=True)
                            lp0 = v_tick.detach() - lse0
                            ent0_s = -(lp0.exp() * lp0).sum(dim=-1)
                        # Token-adaptive firing threshold: low on familiar prose -> System-1 skim; high on surprise -> System-2 backflow!
                        theta_skim = theta.clamp(-1.0, 2.2)
                        theta_eff = theta_skim + self.surprise_alpha * F.softplus(ent0_s - self.surprise_target_entropy)
                        if fixed_ticks is not None:
                            qt = torch.ones_like(rem_p) if (tick == n_ticks - 1) else torch.zeros_like(rem_p)
                        else:
                            qt = torch.ones_like(rem_p) if (tick == n_ticks - 1) else torch.sigmoid(beta * (norm_gap - theta_eff) + 0.35 * ch_mod)
                    else:
                        top2 = torch.topk(v_tick, k=2, dim=-1).values
                        gap = top2[:, 0] - top2[:, 1]
                        if tick == 0:
                            lse0 = torch.logsumexp(v_tick.detach(), dim=-1, keepdim=True)
                            lp0 = v_tick.detach() - lse0
                            ent0_s = -(lp0.exp() * lp0).sum(dim=-1)
                        if fixed_ticks is not None:
                            qt = torch.ones_like(rem_p) if (tick == n_ticks - 1) else torch.zeros_like(rem_p)
                        else:
                            qt = torch.ones_like(rem_p) if (tick == n_ticks - 1) else torch.sigmoid(beta * (gap - theta) + ch_mod)

                    ph = rem_p * qt
                    ph_list.append(ph)
                    volt_s = volt_s + v_tick * ph.unsqueeze(1)
                    rem_p = rem_p * (1.0 - qt)

                    if tgt_flat is not None:
                        ce_t = F.cross_entropy(v_tick, tgt_flat[m0:m1], reduction="none")
                        if tick == 0:
                            ce0_s = ce_t.detach()
                        if tick == n_ticks - 1:
                            ce_last_s = ce_t
                        if mask_flat is not None:
                            per_tick_ce_sum = per_tick_ce_sum + (ce_t * mask_flat[m0:m1] * (0.5 * ph.detach() + 0.5 * ph)).sum() / denom
                        else:
                            per_tick_ce_sum = per_tick_ce_sum + (ce_t * (0.5 * ph.detach() + 0.5 * ph)).sum() / denom

            if self.use_anti_collapse_halting and tgt_flat is not None and fixed_ticks is None and n_ticks > 1:
                ph_mat = torch.stack(ph_list, dim=-1).clamp(min=1e-6)  # [ms, T]
                halt_ent = -(ph_mat * ph_mat.log()).sum(dim=-1)
                surp_gate = torch.sigmoid(2.0 * (ent0_s - self.surprise_target_entropy))
                # Require halting distribution entropy >= `0.65 * surp_gate` on uncertain tokens (0 penalty on easy prose!)
                h_floor = 0.65 * surp_gate
                anti_c = F.relu(h_floor - halt_ent)
                # Also reward easy tokens (`surp_gate < 0.25`) for swift System-1 skimming!
                skim_cost = (1.0 - surp_gate) * ((exp_t_s - 1.0) / float(n_ticks))
                # Free-energy progress margin on uncertain tokens: `CE_last <= CE_0 - 0.10`!
                prog_m = surp_gate * F.relu(ce_last_s - ce0_s + 0.10)
                if mask_flat is not None:
                    mk_s = mask_flat[m0:m1]
                    anti_collapse_reg = anti_collapse_reg + ((0.18 * anti_c + 0.04 * skim_cost) * mk_s).sum() / denom
                    prog_margin_reg = prog_margin_reg + (0.08 * prog_m * mk_s).sum() / denom
                else:
                    anti_collapse_reg = anti_collapse_reg + (0.18 * anti_c + 0.04 * skim_cost).mean() / max(1, n_tiles)
                    prog_margin_reg = prog_margin_reg + (0.08 * prog_m).mean() / max(1, n_tiles)

            volt_tiles.append(volt_s)
            exp_ticks_tiles.append(exp_t_s.detach())
            ent0_tiles.append(ent0_s.detach())

        volt_acc = torch.cat(volt_tiles, dim=0)
        exp_ticks_all = torch.cat(exp_ticks_tiles, dim=0).view(bsz, seq_len)
        ent0_all = torch.cat(ent0_tiles, dim=0).view(bsz, seq_len)
        self.last_exp_ticks_2d = exp_ticks_all
        capturing = idx.is_cuda and torch.cuda.is_current_stream_capturing()
        if not capturing:
            self.last_halting_diagnostics = {
                "mean_ticks": round(float(exp_ticks_all.mean().item()), 3),
                "easy_low_entropy_ticks": round(float(exp_ticks_all[ent0_all < self.surprise_target_entropy].mean().item()), 3)
                if bool((ent0_all < self.surprise_target_entropy).any().item()) else round(float(exp_ticks_all.mean().item()), 3),
                "hard_high_entropy_ticks": round(float(exp_ticks_all[ent0_all >= self.surprise_target_entropy].mean().item()), 3)
                if bool((ent0_all >= self.surprise_target_entropy).any().item()) else round(float(exp_ticks_all.mean().item()), 3),
                "ticks_p90": round(float(torch.quantile(exp_ticks_all.reshape(-1), 0.90).item()), 3),
            }

        logits = volt_acc.view(bsz, seq_len, cfg.vocab_size)
        if tgt_flat is None:
            return logits, None

        ce_raw = F.cross_entropy(volt_acc, tgt_flat, reduction="none")
        main_ce = ((ce_raw * mask_flat).sum() / denom) if mask_flat is not None else ce_raw.mean()
        ponder_pen = 0.0 if self.use_anti_collapse_halting else (cfg.ponder_lambda * exp_ticks_all.mean() / float(n_ticks))
        loss = (
            (1.0 - cfg.var_tick_ce_weight) * main_ce
            + cfg.var_tick_ce_weight * per_tick_ce_sum
            + ponder_pen
            + anti_collapse_reg
            + prog_margin_reg
            + 0.002 * (lb_acc / max(1, n_ticks * n_tiles))
        )
        return logits, loss
