"""Multi-Timescale Block-Diagonal Endomorphic Subclass (`weave/weave_multitimescale.py`).

Implements `MultiTimescaleEndoWeaveLM` (`K x (D_sub x D_sub)` block-diagonal Endomorphic Delta working memory,
discovered in `Round 46` and scaled to `147.6M` in `Round 53 / 55`), keeping `weave/weave_minimal.py` 100% untouched.
Supports both fused CUDA Triton Turbo execution and pure-PyTorch CPU/GPU fallback for HuggingFace `AutoModelForCausalLM`.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .weave_minimal import WeaveMinimalConfig, WeaveMinimalLM, _AddL0PrefixFn
    from .weave_triton_sparse import (
        fast_3regular_sparse_district_step,
        fast_chunked_spatial_hub_scan,
        safe_rms_norm_3d,
        triton_endomorphic_delta_scan,
        triton_linear_recurrence,
    )
except ImportError:
    from weave.weave_minimal import WeaveMinimalConfig, WeaveMinimalLM, _AddL0PrefixFn
    from weave.weave_triton_sparse import (
        fast_3regular_sparse_district_step,
        fast_chunked_spatial_hub_scan,
        safe_rms_norm_3d,
        triton_endomorphic_delta_scan,
        triton_linear_recurrence,
    )


class MultiTimescaleEndoWeaveLM(WeaveMinimalLM):
    """`K x (D_sub x D_sub)` Block-Diagonal Endomorphic Working Memory + Proportional High-Dim Harmonic Field."""

    def __init__(self, cfg: WeaveMinimalConfig, n_endo_heads: int = 4, d_sub: int = 64):
        cfg_mod = WeaveMinimalConfig(**{**cfg.__dict__, "d_sym": n_endo_heads * d_sub})
        super().__init__(cfg_mod)
        self.n_endo_heads = n_endo_heads
        self.d_sub = d_sub

        self.endo_g_key = nn.Linear(cfg_mod.d_embed, n_endo_heads, bias=True)
        self.endo_beta = nn.Linear(cfg_mod.d_embed, n_endo_heads, bias=True)
        with torch.no_grad():
            self.endo_g_key.bias.copy_(torch.linspace(0.1, -1.1, steps=n_endo_heads))
            self.endo_beta.bias.copy_(torch.linspace(0.0, -0.8, steps=n_endo_heads))
            self.endo_decay_k_logits = nn.Parameter(torch.linspace(-1.8, -3.6, steps=n_endo_heads))
            ge_list = []
            spans = [(0.35, 0.75), (0.55, 0.88), (0.75, 0.96), (0.88, 0.992)]
            for h_i in range(n_endo_heads):
                lo, hi = spans[min(h_i, len(spans) - 1)]
                g_h = torch.linspace(lo, hi, steps=d_sub)
                ge_list.append(torch.log(g_h / (1.0 - g_h)))
            self.endo_gamma_e_logits.copy_(torch.cat(ge_list, dim=0))
            if cfg_mod.use_resonant_field and cfg_mod.d_res_field >= 256:
                self.field_scale.fill_(16.0)

    def decode_state_kb(self) -> float:
        cfg = self.cfg
        hub_bytes = cfg.m_hub * (2 * cfg.d_hub + cfg.d_sym) * 2
        int_bytes = cfg.d_int * 4
        endo_bytes = self.n_endo_heads * (self.d_sub * self.d_sub + self.d_sub) * 4
        return round((hub_bytes + int_bytes + endo_bytes) / 1024.0, 2)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        physical_early_exit: bool = False,
        return_diagnostics: bool = False,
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
            rec_norm = F.normalize(self.receptor_coords.float(), dim=-1, eps=1e-6) if cfg.use_resonant_field else None

            s_raw = (emb_norm[idx] + 0.20 * self.sym_refine(xr32)).view(bsz, seq_len, K_e, D_sub)
            s_sub_seq = F.normalize(s_raw, dim=-1, eps=1e-6)
            s_seq = (s_sub_seq / math.sqrt(K_e)).reshape(bsz, seq_len, D_sym)

            wq = F.normalize(self.hub_write_q(xf), dim=-1)
            sk = F.normalize(self.hub_slot_keys.float(), dim=-1)
            w_slot = F.softmax((wq @ sk.t()) * 6.0, dim=-1)
            w_gate = torch.sigmoid(self.hub_write_gate(xf))
            v_hub_wr = self.hub_write_v(torch.cat([xr32, s_seq], dim=-1))
            v_pack = torch.cat([v_hub_wr, s_seq], dim=-1)

            q_rd = self.hub_read_q(xf).view(bsz, seq_len, H, Dh)
            q_an = self.anchor_hub_q(xf).view(bsz, seq_len, H, Dh)
            hub_read, sym_heads = fast_chunked_spatial_hub_scan(
                w_slot, w_gate, v_pack, q_rd,
                self.hub_k_proj.weight.float(), self.hub_v_proj.weight.float(),
                d_hub=cfg.d_hub, q_anchor=q_an,
            )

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
            for k_i in range(K_e):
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
        hub_r_flat = hub_read.reshape(m_tok, cfg.d_hub).to(dtype=amp_dtype) if cfg.use_resonant_field else None
        ctx_all = torch.cat([x_ctx_flat, z0_all.to(dtype=amp_dtype)], dim=-1)

        v_gain = self.voltage_gain.clamp(0.5, 15.0)
        p_scale = self.endo_ptr_scale.clamp(0.5, 16.0)
        f_scale = self.field_scale.clamp(1.0, max(24.0, 24.0 * math.sqrt(cfg.d_res_field / 128.0))) if cfg.use_resonant_field else None
        theta = self.fire_theta.clamp(0.15, 6.0)
        beta = self.fire_beta.clamp(0.4, 8.0)
        w_scaled = self.territory_syn_w.float() * v_gain

        use_ckpt = self.training and cfg.checkpoint_ticks and ctx_all.requires_grad
        use_turbo_cuda = bool(cfg.use_turbo and idx.is_cuda)
        total_vram_gb = (torch.cuda.get_device_properties(idx.device).total_memory / (1024 ** 3)) if idx.is_cuda else 64.0
        M_TILE = 1024 if total_vram_gb < 35.0 else ((4096 if m_tok <= 4096 else 2048) if use_turbo_cuda else 2048)
        D, P_d = cfg.n_districts, P // cfg.n_districts

        edge_w_dt = self.edge_router_w.to(dtype=amp_dtype)
        edge_b_dt = self.edge_router_b.to(dtype=amp_dtype)
        gru_w_dt = self.gru_w.to(dtype=amp_dtype)
        gru_b_dt = self.gru_b.to(dtype=amp_dtype)
        mlp_gu_dt = self.mlp_gu.to(dtype=amp_dtype)
        mlp_down_dt = self.mlp_down.to(dtype=amp_dtype)
        col_align_dt = self.col_align.to(dtype=amp_dtype) if cfg.use_resonant_field else None

        if use_turbo_cuda:
            try:
                from .weave_triton_turbo import (
                    triton_row_top2_gap,
                    triton_territory_readout,
                    turbo_3regular_sparse_district_step,
                )
            except ImportError:
                from weave.weave_triton_turbo import (
                    triton_row_top2_gap,
                    triton_territory_readout,
                    turbo_3regular_sparse_district_step,
                )

        def _extract_aligned_districts(h_3d: torch.Tensor) -> torch.Tensor:
            ca = torch.bmm(h_3d, col_align_dt if h_3d.dtype == amp_dtype else self.col_align.to(dtype=h_3d.dtype))
            return ca.view(D, P_d, h_3d.size(1), 16).mean(dim=1).permute(1, 0, 2).reshape(h_3d.size(1), D * 16)

        def _tick_tile(h_in, p_in, z_in, ctx_t32, B_sub_k):
            m_sub = h_in.size(1)
            dist_feat = _extract_aligned_districts(h_in)
            h_ctrl = self.aligned_ctrl_proj(dist_feat).float()
            ctrl32 = torch.cat([h_ctrl, ctx_t32, p_in, z_in], dim=-1)
            with torch.amp.autocast(device_type=idx.device.type, enabled=False):
                p_k = p_in.view(m_sub, K_e, D_sub, 1)
                raw_hop = torch.matmul(B_sub_k, p_k).squeeze(-1).reshape(m_sub, D_sym)
                hop_norm = raw_hop.norm(dim=-1, keepdim=True)
                p_hop = torch.where(hop_norm > 1e-4, raw_hop / hop_norm.clamp(min=1e-5), p_in)
                g_adv = torch.sigmoid(self.hop_advance_gate(ctrl32))
                p_res = 0.15 * self.ptr_residual(ctrl32)
                p_out = F.normalize((1.0 - g_adv) * p_in + g_adv * p_hop + p_res, dim=-1, eps=1e-5)
                z_out = z_in - self.charge_step(ctrl32)
                dist_scores = self.district_router(ctrl32)

            l0_re = self.ptr_to_l0(torch.cat([p_out, z_out], dim=-1).to(dtype=amp_dtype)).view(m_sub, W, d).permute(1, 0, 2)
            h_pre = _AddL0PrefixFn.apply(h_in, l0_re)
            if use_turbo_cuda:
                h_out, lb_t = turbo_3regular_sparse_district_step(
                    h_pre, dist_scores, self.in_nbrs, self.out_nbrs,
                    self.norm_w, edge_w_dt, edge_b_dt,
                    gru_w_dt, gru_b_dt, self.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
                    n_districts=cfg.n_districts, k_active_districts=cfg.k_active_districts,
                )
            else:
                h_out, lb_t = fast_3regular_sparse_district_step(
                    h_pre, dist_scores, self.in_nbrs,
                    self.norm_w, edge_w_dt, edge_b_dt,
                    gru_w_dt, gru_b_dt, self.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
                    n_districts=cfg.n_districts, k_active_districts=cfg.k_active_districts,
                )
            return h_out, p_out, z_out, lb_t

        tgt_flat = targets.reshape(-1) if targets is not None else None
        mask_flat = loss_mask.reshape(-1).float() if loss_mask is not None else None
        emb_T_dt = emb_norm.t().contiguous().to(dtype=amp_dtype)
        rec_T_dt = rec_norm.t().contiguous().to(dtype=amp_dtype)
        rbias_row_dt = self.resting_bias.to(dtype=amp_dtype).unsqueeze(0)

        logits_tiles = []
        exp_ticks_sum = torch.zeros((), device=idx.device, dtype=torch.float32)
        lb_loss_acc = torch.zeros((), device=idx.device, dtype=torch.float32)
        ce_main_sum = torch.zeros((), device=idx.device, dtype=torch.float32)
        per_tick_ce_sum = torch.zeros((), device=idx.device, dtype=torch.float32)
        denom_sum = torch.zeros((), device=idx.device, dtype=torch.float32)
        n_tiles = 0
        phys_steps = 0
        gap_curve: list[float] = []

        for m0 in range(0, m_tok, M_TILE):
            m1 = min(m_tok, m0 + M_TILE)
            m_sub = m1 - m0
            n_tiles += 1
            ctx_sub = ctx_all[m0:m1]
            ctx_sub32 = ctx_sub.float()
            x_sub = x_ctx_flat[m0:m1]
            hr_sub = hub_r_flat[m0:m1]
            B_sub_k = B_flat[m0:m1]
            p_sub = p0_all[m0:m1]
            z_sub = z0_all[m0:m1]

            h_sub = (self.bg_low(ctx_sub) @ self.bg_high.to(dtype=amp_dtype)).view(m_sub, P, d).permute(1, 0, 2)
            h_l0 = self.l0_in(ctx_sub).view(m_sub, W, d).permute(1, 0, 2)
            h_sub = _AddL0PrefixFn.apply(h_sub, h_l0)

            rem_p = torch.ones((m_sub,), device=idx.device, dtype=torch.float32)
            exp_t_sub = torch.zeros((m_sub,), device=idx.device, dtype=torch.float32)
            volt_sub = torch.zeros((m_sub, cfg.vocab_size), device=idx.device, dtype=torch.float32)
            lb_sub = torch.zeros((), device=idx.device, dtype=torch.float32)
            tile_phys = 0

            for tick in range(cfg.max_ticks):
                tile_phys += 1
                if use_ckpt:
                    h_sub, p_sub, z_sub, lb_t = torch.utils.checkpoint.checkpoint(
                        _tick_tile, h_sub, p_sub, z_sub, ctx_sub32, B_sub_k, use_reentrant=False
                    )
                else:
                    h_sub, p_sub, z_sub, lb_t = _tick_tile(h_sub, p_sub, z_sub, ctx_sub32, B_sub_k)
                lb_sub = lb_sub + lb_t

                h_fin_n = safe_rms_norm_3d(h_sub, self.norm_w)
                dist_fin = _extract_aligned_districts(h_fin_n)
                s_field_vec = F.normalize(
                    self.field_norm(self.dist_to_field(torch.cat([dist_fin, x_sub, hr_sub], dim=-1)).float()),
                    dim=-1, eps=1e-6,
                )
                if use_turbo_cuda:
                    v_ter_r = triton_territory_readout(h_fin_n, self.ter_id0, self.ter_id1, self.ter_id2, w_scaled)
                else:
                    h_flat = h_fin_n.float().permute(0, 2, 1).reshape(P * d, m_sub)
                    v0 = h_flat[self.ter_id0] * w_scaled[:, 0:1]
                    v1 = h_flat[self.ter_id1] * w_scaled[:, 1:2]
                    v2 = h_flat[self.ter_id2] * w_scaled[:, 2:3]
                    v_ter_r = (v0 + v1 + v2).t().to(dtype=amp_dtype)

                v_sym_r = (p_sub.to(dtype=amp_dtype) @ emb_T_dt) * p_scale.to(dtype=amp_dtype)
                v_res_r = (s_field_vec.to(dtype=amp_dtype) @ rec_T_dt) * f_scale.to(dtype=amp_dtype)
                v_tick_r = v_ter_r + v_res_r + v_sym_r + rbias_row_dt

                if use_turbo_cuda:
                    gap = triton_row_top2_gap(v_tick_r)
                else:
                    top2 = torch.topk(v_tick_r.float(), k=2, dim=-1).values
                    gap = top2[:, 0] - top2[:, 1]

                if return_diagnostics and m1 == m_tok:
                    gap_curve.append(round(float(gap[-1].item()), 4))

                with torch.amp.autocast(device_type=idx.device.type, enabled=False):
                    charge_mod = self.charge_halt_proj(z_sub).squeeze(-1)
                    if physical_early_exit and not self.training:
                        can_exit = bool(((beta * (gap - theta) + charge_mod) > 3.8).all().item())
                    else:
                        can_exit = False
                    qt = torch.ones_like(rem_p) if (tick == cfg.max_ticks - 1 or can_exit) else torch.sigmoid(beta * (gap - theta) + charge_mod)
                    ph = rem_p * qt
                    exp_t_sub = exp_t_sub + rem_p
                    v_tick_f = v_tick_r.float()
                    volt_sub = volt_sub + v_tick_f * ph.unsqueeze(1)
                    rem_p = rem_p * (1.0 - qt)
                    if targets is not None and cfg.var_tick_ce_weight > 0.0:
                        ce_t = F.cross_entropy(v_tick_f, tgt_flat[m0:m1], reduction="none")
                        if mask_flat is not None:
                            ce_t = ce_t * mask_flat[m0:m1]
                        per_tick_ce_sum = per_tick_ce_sum + ((0.5 * ph.detach() + 0.5 * ph) * ce_t).sum()
                    if can_exit:
                        break

            phys_steps = max(phys_steps, tile_phys)
            exp_ticks_sum = exp_ticks_sum + exp_t_sub.sum()
            lb_loss_acc = lb_loss_acc + (lb_sub / float(max(1, tile_phys)))
            if targets is not None:
                ce_vec = F.cross_entropy(volt_sub, tgt_flat[m0:m1], reduction="none")
                if mask_flat is not None:
                    w_m = mask_flat[m0:m1]
                    ce_main_sum = ce_main_sum + (ce_vec * w_m).sum()
                    denom_sum = denom_sum + w_m.sum()
                else:
                    ce_main_sum = ce_main_sum + ce_vec.sum()
                    denom_sum = denom_sum + float(m_sub)
            logits_tiles.append(volt_sub.to(dtype=amp_dtype) if m_tok > M_TILE else volt_sub)

        logits = torch.cat(logits_tiles, dim=0).view(bsz, seq_len, cfg.vocab_size)
        exp_ticks_mean = exp_ticks_sum / float(m_tok)
        loss = None
        if targets is not None:
            denom = denom_sum.clamp(min=1.0)
            ce_main = ce_main_sum / denom
            per_tick_ce = per_tick_ce_sum / denom
            conf = torch.exp(-ce_main.detach()).clamp(0.0, 1.0)
            loss = (
                (1.0 - cfg.var_tick_ce_weight) * ce_main
                + cfg.var_tick_ce_weight * per_tick_ce
                + cfg.ponder_lambda * conf * (exp_ticks_mean / float(cfg.max_ticks))
                + 0.008 * (lb_loss_acc / float(n_tiles))
            )
        if return_diagnostics:
            return logits, loss, {
                "mean_expected_ticks": round(float(exp_ticks_mean.item()), 3),
                "physical_steps_executed": int(phys_steps),
                "tick_mean_dominance_gap": gap_curve,
                "decode_state_kb": self.decode_state_kb(),
            }
        return logits, loss
