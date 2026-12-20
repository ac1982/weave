r"""Master Entrypoint: `weave_pure_r117_turbo_forward_loss` (`weave/kernels/forward_loss.py`)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from weave.kernels.common import (
    _tc_dtype,
    apply_chunkwise_wy_hop,
    chunkwise_wy_deltaproduct_nh2_scan,
    chunkwise_wy_endo_scan,
    safe_rms_norm_3d,
    triton_linear_recurrence,
)
from weave.kernels.cut_ce import (
    _R117CutCEPMDFn,
    _R117FastTop2LSEPMDFn,
    _run_r117_splitv_k8_fwd,
)
from weave.kernels.fused_tick import (
    _axon_prep_only_raw,
    _halting_qt_raw,
    _prepare_hoisted_wy_pack,
    _r117_v4_cortical_step_with_norm,
    _r117_v5_fused_tick,
    get_regional_fn_bundle,
)
from weave.kernels.mirror_cortmem import (
    _TritonFusedCortMemBlockFn,
    _TritonMirrorScatterPMDFn,
)
from weave.kernels.precortical_norm import (
    _TritonFusedAxonL0NormFn,
    _TritonFusedBgL0InitFn,
    _TritonMultiTickWeightedSum4PMDFn,
)
from weave.kernels.spatial_hub import r117_register_spatial_hub_scan
from weave.weave_fast_learner import fast_tc_spatial_hub_scan


# ==============================================================================
# MASTER ENTRYPOINT: `weave_pure_r117_turbo_forward_loss` (R117 v7!)
# ==============================================================================
def weave_pure_r117_turbo_forward_loss(
    model,
    idx: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: Optional[torch.Tensor] = None,
    sensory_override: Optional[torch.Tensor] = None,
    sensory_mask: Optional[torch.Tensor] = None,
    forced_max_ticks: Optional[int] = None,
    accumulate_hebbian_growth: bool = False,
    hebbian_sample_mask: Optional[torch.Tensor] = None,
    accumulate_wm_plasticity: bool = False,
    ter_version: int = 1,
    return_per_sample_ce: bool = False,
    override_dtype: Optional[torch.dtype] = None,
    enable_zero_wsum4: bool = True,
    init_state: Optional[Dict[str, torch.Tensor]] = None,
    capture_final_state: bool = False,
    async_mean_ticks: bool = False,
):
    """100.0000% FP32-Exact R117 v4 Fused Training Engine for Pure-Blood `WeavePureLM / WeavePureV2 (d_pure_field == 0)`!"""
    assert model.d_pure_field == 0, "R117 turbo engine targets pure-blood `d_pure_field == 0`!"
    assert model.k_grown >= 1, "R117 turbo engine requires `k_grown >= 1`!"

    bsz, seq_len = idx.shape
    m_tok = bsz * seq_len
    cfg = model.cfg
    P, W, d = cfg.num_columns, cfg.nodes_per_layer, cfg.d_node
    D = cfg.n_districts
    P_d = P // D
    D_sym, D_int, H = cfg.d_sym, cfg.d_int, cfg.n_hub_heads
    Dh = cfg.d_hub // H
    K_e, D_sub = model.n_endo_heads, model.d_sub
    d_ca = int(model.col_align.size(-1))
    cort_mem_f_max = float(getattr(model, "cort_mem_max_decay", 0.995))
    halt_theta_min = float(getattr(cfg, "halt_theta_min", 0.22))
    halt_theta_span = float(getattr(cfg, "halt_theta_span", 0.42))
    hub_slot_log_temp = getattr(model, "hub_slot_log_temp", None)
    use_hub_qk_norm = bool(getattr(cfg, "use_hub_qk_norm", False))
    reset_on_eos = bool(getattr(cfg, "reset_state_on_eos", False))
    eos_token_id = int(getattr(cfg, "eos_token_id", 0))
    flux_halt_drive = getattr(model, "flux_halt_drive", None)
    has_flux = flux_halt_drive is not None
    use_safe_fp8 = bool(getattr(model, "use_safe_fp8", False)) and (override_dtype != torch.float32)
    amp_dt = override_dtype if override_dtype is not None else _tc_dtype(idx.device)

    doc_keep: Optional[torch.Tensor] = None
    init_keep0: Optional[torch.Tensor] = None
    if reset_on_eos:
        doc_keep = torch.ones((bsz, seq_len), device=idx.device, dtype=torch.float32)
        if init_state is not None and ("prev_tok" in init_state):
            init_keep0 = (init_state["prev_tok"].to(device=idx.device) != eos_token_id).float()
            doc_keep[:, 0] = init_keep0
        if seq_len > 1:
            doc_keep[:, 1:] = (idx[:, :-1] != eos_token_id).float()

    x_raw = model.tok_emb(idx).to(dtype=amp_dt)
    if sensory_override is not None and sensory_mask is not None:
        sm = sensory_mask.unsqueeze(-1).to(dtype=amp_dt)
        x_raw = x_raw * (1.0 - sm) + sensory_override.to(dtype=amp_dt) * sm

    use_compiled = (override_dtype != torch.float32) and torch.is_grad_enabled() and idx.is_cuda
    reg_fns = get_regional_fn_bundle(use_compiled)
    reg_mode = reg_fns["mode"]
    pre_hub_fn = reg_fns["pre_hub"]
    pre_hub_carry_fn = reg_fns["pre_hub_carry"]
    post_hub_fn = reg_fns["post_hub"]
    hoist_wy_fn = reg_fns["hoist_wy"]
    anchor_mix_fn = reg_fns["anchor_mix"]
    ctrl_fn_bundle = reg_fns["tick_ctrl"]
    damped_homeo_fn = reg_fns["damped_homeo"]
    ti_router_fn = reg_fns.get("ti_router", None)
    halt_fn = reg_fns["halt_qt"]

    init_u_prev = init_state["u_prev"].to(device=idx.device) if (init_state is not None and "u_prev" in init_state) else None
    init_u_prev2 = init_state["u_prev2"].to(device=idx.device) if (init_state is not None and "u_prev2" in init_state) else None
    init_hub_st = init_state["hub_state"].to(device=idx.device) if (init_state is not None and "hub_state" in init_state) else None
    if init_hub_st is not None and init_keep0 is not None:
        init_hub_st = init_hub_st * init_keep0.view(bsz, 1, 1)
    init_c_st = init_state["c_state"].to(device=idx.device) if (init_state is not None and "c_state" in init_state) else None
    init_B_st = init_state["B_state"].to(device=idx.device) if (init_state is not None and "B_state" in init_state) else None
    init_e_st = init_state["e_state"].to(device=idx.device) if (init_state is not None and "e_state" in init_state) else None
    init_cm_st = init_state["cort_mem"].to(device=idx.device) if (init_state is not None and "cort_mem" in init_state) else None

    with torch.amp.autocast(device_type="cuda", enabled=False):
        idx_f = idx.reshape(-1)
        use_bt_rc = bool(getattr(model, "use_bt_read_ctrl", False))
        use_bt_two_stage = bool(getattr(model, "use_bt_two_stage_deep_write", False))
        hub_read: Optional[torch.Tensor] = None
        use_hub_sparse = bool(getattr(model, "use_hub_sparse_threshold", False))
        hub_write_theta = getattr(model, "hub_write_theta", None) if use_hub_sparse else None
        if init_state is None:
            x_in, xf, ter_t, s_sub_seq, w_slot, w_gate, v_write, q_rd, q_an, cr, sr, int_f, int_u = pre_hub_fn(
                x_raw, idx_f, model.grown_ter_ids, model.grown_syn_w, model.cort_axon_coord,
                model.in_norm.weight, model.local_kinematics.weight, model.sym_refine.weight,
                model.hub_write_q.weight, model.hub_slot_keys, hub_slot_log_temp,
                model.hub_write_gate.weight, model.hub_write_gate.bias,
                model.hub_write_v.weight, model.hub_read_q.weight, model.anchor_hub_q.weight,
                model.phase_write_proj.weight, model.phase_write_proj.bias,
                model.phase_read_proj.weight, model.phase_read_proj.bias,
                model.int_forget.weight, model.int_forget.bias,
                model.int_input_g.weight, model.int_input_g.bias, model.int_u.weight,
                doc_keep,
                bsz, seq_len, D_sym, K_e, D_sub, H, Dh, amp_dt,
                reset_on_eos, eos_token_id, use_hub_qk_norm,
                None, None, None,
                use_hub_sparse, hub_write_theta,
            )
        else:
            x_in, xf, ter_t, s_sub_seq, w_slot, w_gate, v_write, q_rd, q_an, cr, sr, int_f, int_u = pre_hub_carry_fn(
                x_raw, idx_f, model.grown_ter_ids, model.grown_syn_w, model.cort_axon_coord,
                model.in_norm.weight, model.local_kinematics.weight, model.sym_refine.weight,
                model.hub_write_q.weight, model.hub_slot_keys, hub_slot_log_temp,
                model.hub_write_gate.weight, model.hub_write_gate.bias,
                model.hub_write_v.weight, model.hub_read_q.weight, model.anchor_hub_q.weight,
                model.phase_write_proj.weight, model.phase_write_proj.bias,
                model.phase_read_proj.weight, model.phase_read_proj.bias,
                model.int_forget.weight, model.int_forget.bias,
                model.int_input_g.weight, model.int_input_g.bias, model.int_u.weight,
                doc_keep,
                bsz, seq_len, D_sym, K_e, D_sub, H, Dh, amp_dt,
                reset_on_eos, eos_token_id, use_hub_qk_norm,
                init_u_prev, init_u_prev2, init_keep0,
                use_hub_sparse, hub_write_theta,
            )
        c_seq = triton_linear_recurrence(int_f, int_u, init_state=init_c_st)
        hub_surp_ema_fin: Optional[torch.Tensor] = None
        if bool(getattr(model, "_use_hub_surprise_write", False)):
            init_hs_ema = (
                init_state["hub_surp_ema"].to(device=idx.device)
                if (init_state is not None and "hub_surp_ema" in init_state)
                else None
            )
            is_eos_tb = (idx == eos_token_id).unsqueeze(-1) if reset_on_eos else None
            w_gate, hub_surp_ema_fin = model._apply_hub_surprise_gate_seq(
                w_gate, xf, c_seq, init_c_st, init_hs_ema, doc_keep, reset_on_eos, is_eos_tb,
            )
        hub_k_w_eff = model.hub_k_proj.weight.float()
        if use_hub_qk_norm:
            hub_k_w_eff = F.rms_norm(hub_k_w_eff, (hub_k_w_eff.size(-1),), eps=1e-6)
        if use_hub_sparse:
            # R159-A: Bypass softmax-hardcoded Triton hub kernel and execute the exact shared pure-PyTorch
            # chunked sparse-threshold scan so FP32 Gate 2A (`grad_cos >= 0.99999`) & Gate 2B (`O(1)`) match bit-for-bit.
            if capture_final_state:
                hub_read_raw, sym_heads, h_hub_fin = fast_tc_spatial_hub_scan(
                    w_slot, w_gate, v_write, q_rd,
                    hub_k_w_eff, model.hub_v_proj.weight.float(),
                    d_hub=cfg.d_hub, q_anchor=q_an, tc_dtype=amp_dt,
                    init_hub_state=init_hub_st, return_final_hub_state=True,
                    use_sparse_threshold=True,
                    read_theta=model.hub_read_theta,
                    anchor_theta=model.hub_anchor_theta,
                )
            else:
                hub_read_raw, sym_heads = fast_tc_spatial_hub_scan(
                    w_slot, w_gate, v_write, q_rd,
                    hub_k_w_eff, model.hub_v_proj.weight.float(),
                    d_hub=cfg.d_hub, q_anchor=q_an, tc_dtype=amp_dt,
                    init_hub_state=init_hub_st, return_final_hub_state=False,
                    use_sparse_threshold=True,
                    read_theta=model.hub_read_theta,
                    anchor_theta=model.hub_anchor_theta,
                )
                h_hub_fin = None
        elif capture_final_state:
            hub_read_raw, sym_heads, h_hub_fin = r117_register_spatial_hub_scan(
                w_slot, w_gate, v_write, q_rd,
                hub_k_w_eff, model.hub_v_proj.weight.float(),
                d_hub=cfg.d_hub, q_anchor=q_an,
                init_hub_state=init_hub_st, return_final_hub_state=True,
            )
        else:
            hub_read_raw, sym_heads = r117_register_spatial_hub_scan(
                w_slot, w_gate, v_write, q_rd,
                hub_k_w_eff, model.hub_v_proj.weight.float(),
                d_hub=cfg.d_hub, q_anchor=q_an,
                init_hub_state=init_hub_st, return_final_hub_state=False,
            )
            h_hub_fin = None
        use_hhg = bool(getattr(model, "use_hub_headwise_gate", False)) and (getattr(model, "hub_head_gate", None) is not None)
        w_hhg = model.hub_head_gate.weight if use_hhg else None
        b_hhg = model.hub_head_gate.bias if use_hhg else None
        endo_v_mod = getattr(model, "endo_v_proj", None)
        w_ev = endo_v_mod.weight if (endo_v_mod is not None and bool(getattr(model, "endo_decoupled_kv", False))) else None
        w_wakeup = getattr(model, "endo_unitary_wakeup", None) if bool(getattr(model, "use_endo_wakeup_gate", False)) else None
        use_bt_surp = bool(getattr(model, "_use_bt_surprise_write", False))
        w_bt_sp = model.bt_surp_pred.weight if use_bt_surp else None
        bt_sp_alpha = model.bt_surp_alpha if use_bt_surp else None
        bt_sp_beta = model.bt_surp_beta if use_bt_surp else None
        bt_sp_floor = getattr(model, "_bt_surp_floor", None) if use_bt_surp else None
        bt_scale = 1.98 if bool(getattr(model, "use_bt_householder_beta", False)) else 1.15
        use_bt_hsr = bool(getattr(model, "use_bt_head_selective_recall", False))
        use_bt_ctx_k = bool(getattr(model, "use_bt_contextual_key", False))
        endo_kp_mod = getattr(model, "endo_k_proj", None)
        endo_kg_mod = getattr(model, "endo_k_gate", None)
        if use_bt_hsr and endo_kp_mod is not None and endo_kg_mod is not None:
            w_ekp = endo_kp_mod.weight
            w_ekg = endo_kg_mod.weight
            b_ekg = endo_kg_mod.bias
            ek_alpha = None
            if (
                bool(getattr(model, "use_bt_sharp_chain_heads", False))
                and bool(getattr(model, "bt_sharp_chain_lock_literal", False))
                and int(model.n_endo_heads) >= 2
            ):
                bt_cl_start, bt_cl_end = model._bt_sharp_chain_head_ranges()
            else:
                bt_cl_start, bt_cl_end = 0, 0
        elif use_bt_ctx_k and endo_kp_mod is not None and getattr(model, "endo_k_alpha", None) is not None:
            w_ekp = endo_kp_mod.weight
            w_ekg = None
            b_ekg = None
            ek_alpha = model.endo_k_alpha
            bt_cl_start, bt_cl_end = 0, 0
        else:
            w_ekp = w_ekg = b_ekg = ek_alpha = None
            bt_cl_start, bt_cl_end = 0, 0
        wy_pack = None
        hpack = None
        B_fin = e_fin = None
        if use_bt_two_stage:
            from weave.weave_nextgen_operators import apply_so2_phase_rotor
            hub_read = apply_so2_phase_rotor(hub_read_raw, cr, -sr)
            if use_hhg and w_hhg is not None and b_hhg is not None:
                g_hub = 2.0 * torch.sigmoid(F.linear(xf, w_hhg.float(), b_hhg.float()))
                hub_read = (hub_read.view(bsz, seq_len, H, Dh) * g_hub.unsqueeze(-1)).reshape(bsz, seq_len, cfg.d_hub)
            x_ctx = x_in + 0.5 * F.linear(hub_read.to(dtype=amp_dt), model.hub_to_ctx.weight.to(dtype=amp_dt))
            xc32 = x_ctx.float()
            e_flat = torch.zeros((m_tok, D_sym), device=idx.device, dtype=torch.float32)
        else:
            x_ctx, xc32, gk_eff, bt, ge, dec, v_sub_seq, k_sub_seq = post_hub_fn(
                x_in, hub_read_raw, cr, sr, model.hub_to_ctx.weight,
                model.endo_g_key.weight, model.endo_g_key.bias,
                model.endo_beta.weight, model.endo_beta.bias,
                model.endo_decay_k_logits, model.endo_gamma_e_logits,
                bool(model.use_split_unitary_delta), int(model.n_unitary_heads),
                K_e, D_sub, amp_dt,
                w_ev, s_sub_seq, w_wakeup,
                xf if use_hhg else None, w_hhg, b_hhg, H, Dh,
                w_bt_sp, bt_sp_alpha, bt_sp_beta, bt_sp_floor, bt_scale,
                w_ekp, w_ekg, b_ekg, ek_alpha, bt_cl_start, bt_cl_end, True,
                bool(getattr(model, "use_surprise_gated_key_elig", False)),
            )
            v_eff_seq = v_sub_seq if v_sub_seq is not None else (
                s_sub_seq if (use_bt_ctx_k or use_bt_hsr) else None
            )
            if capture_final_state:
                wy_pack, e_flat, B_fin, e_fin = chunkwise_wy_endo_scan(
                    k_sub_seq, gk_eff, bt, ge, dec, chunk_size=64, tc_dtype=amp_dt,
                    doc_keep=doc_keep, init_B=init_B_st, init_e=init_e_st, return_final_state=True,
                    v_sub_seq=v_eff_seq, compile_mode=reg_mode,
                )
            else:
                wy_pack, e_flat = chunkwise_wy_endo_scan(
                    k_sub_seq, gk_eff, bt, ge, dec, chunk_size=64, tc_dtype=amp_dt,
                    doc_keep=doc_keep, init_B=init_B_st, init_e=init_e_st, return_final_state=False,
                    v_sub_seq=v_eff_seq, compile_mode=reg_mode,
                )
                B_fin = e_fin = None
            hpack = _prepare_hoisted_wy_pack(wy_pack, idx.device, amp_dt, hoist_fn=hoist_wy_fn)

        amix_mod = model.anchor_mix_ph if use_bt_hsr else model.anchor_mix
        p_sub = anchor_mix_fn(
            xc32, sym_heads, e_flat,
            model.anchor_head_w.weight, model.anchor_head_w.bias,
            model.anchor_direct_q.weight,
            amix_mod.weight, amix_mod.bias,
            m_tok, D_sym,
            q_dir_in=(xf if bool(getattr(model, "use_clean_bt_query", False)) else None),
            use_bt_head_selective_recall=use_bt_hsr,
            k_e=K_e,
            d_sub=D_sub,
        )
        use_bt_1hop_q = bool(getattr(model, "use_bt_decoupled_1hop_query", False))
        q_bt = p_sub
        axon_P_dt, axon_g = _axon_prep_only_raw(
            model.cort_axon_coord, model.axon_reinject_gain, P, d, D_sym, amp_dt,
        )
        z_sub = c_seq.reshape(m_tok, D_int)

    x_s = x_ctx.reshape(m_tok, cfg.d_embed)
    ctx_s = torch.cat([x_s, z_sub.to(dtype=amp_dt)], dim=-1)
    ctx32_s = ctx_s.float()

    # Fused `Bg + L0` Init directly in `[P, M, d]`
    h_l0 = model.l0_in(ctx_s).view(m_tok, W, d).permute(1, 0, 2)
    bg_low_s = model.bg_low(ctx_s)
    bg_high_P = model.bg_high.to(dtype=amp_dt).view(cfg.bg_rank, P, d).permute(1, 0, 2).contiguous()
    h_sub = _TritonFusedBgL0InitFn.apply(bg_low_s, bg_high_P, h_l0)

    # Zero-Transpose Mirror Territory Scatter
    if model.use_sensorimotor_mirror_territory:
        mir_drive = (torch.tanh(model.mirror_in_proj(x_s).float()) * torch.tanh(model.mirror_gain)).to(dtype=amp_dt)
        h_sub = _TritonMirrorScatterPMDFn.apply(h_sub, ter_t, mir_drive)

    use_tick0_vres = bool(getattr(model, "use_tick0_cortical_vres", False)) and (getattr(model, "tick0_vres_alpha", None) is not None)
    h_tick0_vres: Optional[torch.Tensor] = h_sub if use_tick0_vres else None
    vres_col_scale: Optional[torch.Tensor] = (
        torch.tanh(model.tick0_vres_alpha.float())
        .view(D, 1, 1, 1)
        .expand(D, P_d, 1, 1)
        .reshape(P, 1, 1)
        .to(dtype=amp_dt)
        if use_tick0_vres
        else None
    )

    # Hoist all BF16 weight casts ONCE per step
    col_align_dt = model.col_align.to(dtype=amp_dt)
    edge_w_dt, edge_b_dt = model.edge_router_w.to(dtype=amp_dt), model.edge_router_b.to(dtype=amp_dt)
    dend_u_dt, dend_v_dt = model.dend_u.to(dtype=amp_dt), model.dend_v.to(dtype=amp_dt)
    gru_w_dt, gru_b_dt = model.gru_w.to(dtype=amp_dt), model.gru_b.to(dtype=amp_dt)
    if hasattr(model, "effective_mlp_weights"):
        mlp_gu_dt, mlp_down_dt = model.effective_mlp_weights(amp_dt)
    else:
        mlp_gu_dt, mlp_down_dt = model.mlp_gu.to(dtype=amp_dt), model.mlp_down.to(dtype=amp_dt)

    use_normed_dist = bool(getattr(model, "use_normed_dist_feat", False))
    use_inter_tick_cm = bool(getattr(model, "use_inter_tick_cort_mem", False))
    unchoke_cm = bool(getattr(model, "unchoke_cort_mem", False))
    # Zero-Add Fused Cortical Cross-Token Memory Block (either pre-Tick-0 or R125 inter-tick!)
    cached_dist_feat: Optional[torch.Tensor] = None
    g_tok_cm: Optional[torch.Tensor] = None
    lam_p_cm: Optional[torch.Tensor] = None
    cm_w_wr_dt: Optional[torch.Tensor] = None
    cm_w_rd_dt: Optional[torch.Tensor] = None
    cm_fin_box: Optional[list] = [] if capture_final_state else None
    if model.use_cortical_cross_token_memory:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            g_tok_cm = torch.sigmoid(model.cort_mem_gate(xf))
            lam_p_cm = torch.sigmoid(model.cort_mem_decay_logit)
        cm_w_wr_dt = model.cort_mem_write.to(dtype=amp_dt)
        cm_w_rd_dt = model.cort_mem_read.to(dtype=amp_dt)
        if not use_inter_tick_cm:
            if use_normed_dist:
                h_sub = _TritonFusedCortMemBlockFn.apply(
                    h_sub, cm_w_wr_dt, cm_w_rd_dt, g_tok_cm, lam_p_cm,
                    None, D, P_d, cort_mem_f_max, doc_keep, init_cm_st, cm_fin_box, unchoke_cm,
                )
                h_n0 = safe_rms_norm_3d(h_sub, model.norm_w).to(dtype=amp_dt)
                cached_dist_feat = torch.bmm(h_n0, col_align_dt).view(D, P_d, m_tok, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_tok, D * d_ca)
            else:
                h_sub, cached_dist_feat = _TritonFusedCortMemBlockFn.apply(
                    h_sub, cm_w_wr_dt, cm_w_rd_dt, g_tok_cm, lam_p_cm,
                    col_align_dt, D, P_d, cort_mem_f_max, doc_keep, init_cm_st, cm_fin_box, unchoke_cm,
                )

    if capture_final_state:
        with torch.no_grad():
            u_cur_end = F.rms_norm(x_raw[:, -1:].float(), (x_raw.size(-1),), model.in_norm.weight.float(), eps=None).squeeze(1).to(dtype=amp_dt)
            if seq_len >= 2:
                u_prev_end = F.rms_norm(x_raw[:, -2:-1].float(), (x_raw.size(-1),), model.in_norm.weight.float(), eps=None).squeeze(1).to(dtype=amp_dt)
                if reset_on_eos:
                    u_prev_end = u_prev_end * (idx[:, -2] != eos_token_id).to(dtype=amp_dt).unsqueeze(-1)
            elif init_u_prev is not None:
                u_prev_end = init_u_prev.to(dtype=amp_dt)
                if init_keep0 is not None:
                    u_prev_end = u_prev_end * init_keep0.to(dtype=amp_dt).unsqueeze(-1)
            else:
                u_prev_end = torch.zeros_like(u_cur_end)
            st_out: Dict[str, torch.Tensor] = {
                "prev_tok": idx[:, -1].detach().clone(),
                "u_prev": u_cur_end.detach(),
                "u_prev2": u_prev_end.detach(),
                "hub_state": h_hub_fin.detach() if h_hub_fin is not None else torch.zeros((bsz, cfg.m_hub, 2 * cfg.d_hub + D_sym), device=idx.device, dtype=torch.float32),
                "c_state": c_seq[:, -1].detach().clone(),
                "B_state": B_fin.detach() if B_fin is not None else torch.zeros((bsz, K_e, D_sub, D_sub), device=idx.device, dtype=torch.float32),
                "e_state": e_fin.detach() if e_fin is not None else torch.zeros((bsz, K_e, D_sub), device=idx.device, dtype=torch.float32),
            }
            if model.use_cortical_cross_token_memory and cm_fin_box:
                st_out["cort_mem"] = cm_fin_box[0].detach()
            if hub_surp_ema_fin is not None:
                st_out["hub_surp_ema"] = hub_surp_ema_fin
            model._last_stream_state = st_out

    vg_max = float(getattr(cfg, "voltage_gain_max", 20.0))
    w_grown_scaled = model.grown_syn_w.float() * model.grown_voltage_gain.clamp(0.5, vg_max)
    rbias_dt = model.resting_bias.to(dtype=amp_dt).contiguous()
    tgt_flat = targets.reshape(-1).contiguous()
    use_div_prob = bool(getattr(model, "use_divisive_prob_halting", False))
    skim_eps = float(getattr(model, "bionic_skim_eps", 0.0))

    n_ticks = forced_max_ticks if forced_max_ticks is not None else cfg.max_ticks
    rem_p = torch.ones((m_tok,), device=idx.device, dtype=torch.float32)
    exp_t_s = torch.zeros((m_tok,), device=idx.device, dtype=torch.float32)

    full_h_list: List[torch.Tensor] = []
    full_link_list: List[torch.Tensor] = []
    full_ph_list: List[torch.Tensor] = []
    shared_dh_box: Dict[int, torch.Tensor] = {}
    pmd_box: Dict[int, torch.Tensor] = {}
    wsum_bwd_box: Dict[str, Any] = {}
    use_epistemic_skim = bool(getattr(cfg, "use_epistemic_homeo_skimming", False))
    sc_cap = float(getattr(cfg, "logit_reversal_softcap", 0.0))
    top2_grad_box: Optional[Dict[int, tuple]] = None if use_epistemic_skim else {}
    use_wsum_n = (n_ticks >= 2) and (skim_eps == 0.0)
    # Keep zero-materialization `use_zero_wsum_n` ALWAYS enabled even when `accumulate_hebbian_growth=True`!
    # Postnatal Hebbian energy is computed strictly under `torch.no_grad()` from final `h_sub`, eliminating the +8~12 GB FP32 OOM spike!
    use_zero_wsum_n = enable_zero_wsum4 and use_wsum_n
    H_agg_pmd: Optional[torch.Tensor] = None
    last_h_fin_pmd: Optional[torch.Tensor] = None
    err_e_tick0_turbo: Optional[torch.Tensor] = None
    acc_wm_tb = bool(accumulate_wm_plasticity) and bool(getattr(model, "use_dynamic_white_matter", False))
    wm_act_d_tb = torch.zeros((D, m_tok), device=idx.device, dtype=torch.float32) if acc_wm_tb else None
    wm_err_vec_tb: Optional[torch.Tensor] = None

    @torch.no_grad()
    def _compute_epistemic_qt_from_hpmd(h_real_pmd: torch.Tensor, err_e_t: torch.Tensor, flux_e_t: torch.Tensor, tick_i: int) -> torch.Tensor:
        m_cur = h_real_pmd.size(1)
        dummy_tgt = torch.zeros((m_cur,), device=h_real_pmd.device, dtype=torch.int64)
        _, lse_c, best1_c, idx1_c, best2_c, _ = _run_r117_splitv_k8_fwd(
            h_real_pmd,
            model.grown_ter_ids.contiguous(),
            w_grown_scaled.contiguous(),
            rbias_dt.contiguous(),
            dummy_tgt,
            softcap=sc_cap,
            ter_version=int(ter_version),
        )
        if sc_cap <= 0.0:
            vg1_c = best1_c - rbias_dt.float().index_select(0, idx1_c)
        else:
            # Exact analytic inverse of `best1_c = sc_cap * tanh((vg1_c + rbias[idx1_c]) / sc_cap)`
            # avoids eager `[M, K]` fancy-index gather from `h_real_pmd` & `w_grown_scaled`.
            raw1_c = sc_cap * torch.atanh((best1_c / sc_cap).clamp(-0.999999, 0.999999))
            vg1_c = raw1_c - rbias_dt.float().index_select(0, idx1_c)
        return model.compute_epistemic_homeo_qt(lse_c, best1_c, best2_c, vg1_c, err_e_t, flux_e_t, tick_i)

    def _compute_halting_qt(lse_t, best1_t, best2_t, z_t, err_e_t, flux_e_t, rem_t):
        use_rb_h = bool(model.use_predictive_residual_backflow)
        ehd = model.err_halt_drive if use_rb_h else model.fire_theta
        fhd = flux_halt_drive if has_flux else model.fire_theta
        fn_h = halt_fn if (lse_t.numel() == m_tok) else _halting_qt_raw
        with torch.amp.autocast(device_type="cuda", enabled=False):
            return fn_h(
                lse_t, best1_t, best2_t, z_t, err_e_t, flux_e_t, rem_t,
                model.charge_halt_proj.weight, model.charge_halt_proj.bias,
                model.fire_theta, model.fire_beta, ehd, fhd,
                use_div_prob, use_rb_h, has_flux, float(model.e_max_reversal), skim_eps,
                halt_theta_min, halt_theta_span,
            )

    use_ti = bool(getattr(model, "use_threshold_ignition", False))
    use_ti_axon_wake = bool(getattr(model, "_active_ti_axon_wake", False))
    use_ti_err_ignite = bool(getattr(model, "_active_ti_err_ignite", False))
    use_ti_reflex = bool(getattr(model, "_active_ti_reflex", False))
    use_ti_norm_reflex = bool(getattr(model, "_active_ti_norm_reflex", False))
    use_ti_err_stats = bool(getattr(model, "_active_ti_err_stats", False))
    use_ti_flux_reflex = bool(getattr(model, "_active_ti_flux_reflex", False))
    ti_reflex_g = float(getattr(model, "ti_reflex_gain", 0.0))
    ti_flux_reflex_g = float(getattr(model, "ti_flux_reflex_gain", 0.0))
    if use_ti:
        ti_d_arange_dev = model._ti_d_arange.to(device=idx.device)
        ti_neg1_dev = ti_d_arange_dev.new_full((), -1)
        ti_use_norm_proj = bool(getattr(model, "use_ti_norm_reflex", False)) or int(getattr(model, "ti_n_null_districts", 0)) > 0
        ti_use_thermo_v2 = bool(getattr(cfg, "use_ti_thermostat_v2", False))
        ti_use_res_gate = bool(getattr(cfg, "use_ti_resonance_gate", False))
        ti_max_k = max(1, min(D, int(round(float(getattr(cfg, "ti_max_active_frac", 1.0)) * D))))
        ti_tau_g = max(1e-4, float(getattr(cfg, "ti_resonance_tau", 0.30)))
        ti_p_tgt = float(model._threshold_ignition_target_frac())
        ti_k_target = ti_p_tgt * float(D)
        ti_use_avalanche_lat = bool(getattr(cfg, "use_ti_avalanche_lateral", False))
        ti_sqrt_D = math.sqrt(float(max(1, D)))
        ti_lat_scale = (
            min(4.0, 0.25 / max(ti_p_tgt, 0.05))
            if (ti_use_avalanche_lat and bool(getattr(cfg, "use_ti_density_norm_lateral", False)))
            else 1.0
        )
    else:
        ti_d_arange_dev = ti_neg1_dev = None
        ti_use_norm_proj = ti_use_thermo_v2 = ti_use_res_gate = ti_use_avalanche_lat = False
        ti_max_k = D
        ti_tau_g = 0.30
        ti_k_target = float(cfg.k_active_districts)
        ti_sqrt_D = 1.0
        ti_lat_scale = 1.0
    ax_T_ti = axon_P_dt.permute(1, 0, 2).reshape(D_sym, P * d) if use_ti_axon_wake else None
    ti_a_prev: Optional[torch.Tensor] = None
    ti_flux_prev: Optional[torch.Tensor] = None
    ti_act_sum: Optional[torch.Tensor] = (
        torch.zeros((m_tok,), device=idx.device, dtype=torch.float32) if use_ti else None
    )
    ti_err_sum: Optional[torch.Tensor] = (
        torch.zeros((m_tok,), device=idx.device, dtype=torch.float32)
        if (use_ti and model.use_predictive_residual_backflow)
        else None
    )
    ti_fb_sum = torch.zeros((), device=idx.device, dtype=torch.float32)
    ti_ticks_run = 0

    for tick in range(n_ticks):
        act_idx: Optional[torch.Tensor] = None
        if (skim_eps > 0.0) and (tick > 0):
            act_idx = (rem_p > 0.0).nonzero(as_tuple=False).squeeze(-1)
            M_a = int(act_idx.numel())
            if M_a == 0:
                break
            if M_a >= int(0.84 * m_tok):
                act_idx = None

        if act_idx is not None:
            if H_agg_pmd is None and len(full_h_list) > 0:
                H_agg_pmd = full_h_list[0] * full_ph_list[0].to(dtype=amp_dt).unsqueeze(0)
                for hi, phi in zip(full_h_list[1:], full_ph_list[1:]):
                    H_agg_pmd = H_agg_pmd + hi * phi.to(dtype=amp_dt).unsqueeze(0)
                full_h_list.clear()
                full_ph_list.clear()

            M_a = int(act_idx.numel())
            rem_a = rem_p.index_select(0, act_idx)
            exp_t_s = exp_t_s.index_add(0, act_idx, rem_a)
            h_a = h_sub.index_select(1, act_idx)
            if tick >= 1 and h_tick0_vres is not None and vres_col_scale is not None:
                h_a = h_a + vres_col_scale * h_tick0_vres.index_select(1, act_idx)
            p_a = p_sub.index_select(0, act_idx)
            z_a = z_sub.index_select(0, act_idx)
            ctx32_a = ctx32_s.index_select(0, act_idx)
            xs_a = x_s.index_select(0, act_idx)

            h_a_src = safe_rms_norm_3d(h_a, model.norm_w).to(dtype=amp_dt) if use_normed_dist else h_a
            dist_feat_a = torch.bmm(h_a_src, col_align_dt).view(D, P_d, M_a, d_ca).mean(dim=1).permute(1, 0, 2).reshape(M_a, D * d_ca)
            h_ctrl_a = model.aligned_ctrl_proj(dist_feat_a).float()
            ctrl32_a = torch.cat([h_ctrl_a, ctx32_a, p_a, z_a], dim=-1)

            if model.use_predictive_residual_backflow:
                pred_x_a = model.topdown_ctx_pred(dist_feat_a.detach()).detach()
                err_vec_a = xs_a - pred_x_a
                err_energy_a = err_vec_a.float().pow(2).mean(dim=-1).add(1e-8).sqrt()
            else:
                err_vec_a = None
                err_energy_a = torch.zeros((M_a,), device=idx.device, dtype=torch.float32)

            with torch.amp.autocast(device_type="cuda", enabled=False):
                q_a = model._compute_bt_query(q_bt.index_select(0, act_idx), p_a, tick, h_ctrl=h_ctrl_a) if (use_bt_1hop_q or use_bt_rc) else p_a
                raw_hop_a = apply_chunkwise_wy_hop(q_a, wy_pack, active_tok_idx=act_idx)
                p_a_new = model._compute_bt_hop_update(raw_hop_a, p_a, ctrl32_a)
                z_a_new = z_a - model.charge_step(ctrl32_a)
                dist_scores_a = model.district_router(ctrl32_a)
                if use_ti_axon_wake and ax_T_ti is not None:
                    raw_axon_a = (p_a_new.to(dtype=amp_dt) @ ax_T_ti).view(M_a, P, d)
                    e_axon_a = raw_axon_a.float().view(M_a, D, P_d, d).pow(2).mean(dim=(2, 3)).add(1e-8).sqrt()
                    e_axon_ac = e_axon_a - e_axon_a.mean(dim=-1, keepdim=True)
                    if dist_scores_a.size(-1) > D:
                        dist_scores_a = torch.cat(
                            [dist_scores_a[:, :D] + model.ti_axon_wake_alpha.float() * e_axon_ac, dist_scores_a[:, D:]],
                            dim=-1,
                        )
                    else:
                        dist_scores_a = dist_scores_a + model.ti_axon_wake_alpha.float() * e_axon_ac
                a_prev_slice = ti_a_prev.index_select(0, act_idx) if (use_ti and ti_a_prev is not None) else None
                ti_reflex_z_a: Optional[torch.Tensor] = None
                if use_ti_err_stats:
                    if model.training and torch.is_grad_enabled():
                        with torch.no_grad():
                            ee_a_det = err_energy_a.detach().float()
                            model._ti_err_acc_sum.add_(ee_a_det.sum())
                            model._ti_err_acc_sq_sum.add_(ee_a_det.pow(2).sum())
                            model._ti_err_acc_cnt.add_(float(ee_a_det.numel()))
                    err_z_a = (
                        (err_energy_a - model.ti_err_ema_mean.float())
                        / model.ti_err_ema_var.float().clamp(min=1e-4).sqrt()
                    ).clamp(-4.0, 4.0)
                    if use_ti_err_ignite:
                        dist_scores_a = dist_scores_a + model.ti_err_ignite_alpha.float() * err_z_a.unsqueeze(-1)
                    if use_ti_reflex:
                        rz_a = model._compute_ti_reflex_pulse(err_z_a, a_prev_slice)
                        if use_ti_norm_reflex:
                            ti_reflex_z_a = rz_a
                        else:
                            dist_scores_a = dist_scores_a + ti_reflex_g * rz_a
                ti_flux_z_a: Optional[torch.Tensor] = None
                if use_ti_flux_reflex and tick >= 1 and ti_flux_prev is not None:
                    fp_a = ti_flux_prev.index_select(0, act_idx)
                    if model.training and torch.is_grad_enabled():
                        with torch.no_grad():
                            fp_a_det = fp_a.detach().float()
                            model._ti_flux_acc_sum.add_(fp_a_det.sum())
                            model._ti_flux_acc_sq_sum.add_(fp_a_det.pow(2).sum())
                            model._ti_flux_acc_cnt.add_(float(fp_a_det.numel()))
                    ti_flux_z_a = (
                        (fp_a - model.ti_flux_ema_mean.float())
                        / model.ti_flux_ema_var.float().add(1e-4).sqrt()
                    ).clamp(-3.0, 3.0)
                act_mask_a: Optional[torch.Tensor] = None
                act_gates_a: Optional[torch.Tensor] = None
                if use_ti:
                    act_mask_a, act_gates_a, a_prev_new_a, fb_a = model._compute_threshold_ignition_routing(
                        dist_scores_a, a_prev_slice, record_homeo=True, allow_auto_calibrate=True,
                        reflex_z=ti_reflex_z_a, flux_z=ti_flux_z_a,
                    )
                    if ti_a_prev is None:
                        ti_a_prev = torch.zeros((m_tok, D), device=idx.device, dtype=a_prev_new_a.dtype)
                    ti_a_prev = ti_a_prev.index_copy(0, act_idx, a_prev_new_a)
                    if ti_act_sum is not None:
                        ti_act_sum = ti_act_sum.index_add(0, act_idx, act_mask_a.detach().float().sum(dim=-1))
                    if ti_err_sum is not None:
                        ti_err_sum = ti_err_sum.index_add(0, act_idx, err_energy_a.detach().float())
                    ti_fb_sum = ti_fb_sum + fb_a
                    ti_ticks_run += 1
                elif getattr(model, "use_homeostatic_districts", False):
                    dist_scores_a = model.apply_homeostatic_districts(dist_scores_a)
                if wm_act_d_tb is not None:
                    if use_ti and act_mask_a is not None:
                        sub_add = act_mask_a.detach().t().float() * rem_a.detach().unsqueeze(0)
                    else:
                        topd_wma = dist_scores_a.detach().topk(cfg.k_active_districts, dim=-1).indices
                        sub_add = torch.zeros((D, M_a), device=idx.device, dtype=torch.float32)
                        sub_add.scatter_add_(0, topd_wma.t(), rem_a.detach().unsqueeze(0).expand(cfg.k_active_districts, M_a))
                    wm_act_d_tb.index_add_(1, act_idx, sub_add)

            if model.use_predictive_residual_backflow:
                l0_re_a = (
                    model.ptr_to_l0(torch.cat([p_a_new, z_a_new], dim=-1).to(dtype=amp_dt))
                    + torch.tanh(model.err_gain).to(dtype=amp_dt) * model.err_inject_l0(err_vec_a)
                ).view(M_a, W, d).permute(1, 0, 2)
            else:
                l0_re_a = model.ptr_to_l0(torch.cat([p_a_new, z_a_new], dim=-1).to(dtype=amp_dt)).view(M_a, W, d).permute(1, 0, 2)

            h_pre_a, hn_a = _TritonFusedAxonL0NormFn.apply(h_a, p_a_new.to(dtype=amp_dt), axon_P_dt, axon_g, l0_re_a, model.norm_w, None, -1)
            h_a_out, h_fin_a_pmd = _r117_v4_cortical_step_with_norm(
                h_pre_a, hn_a, dist_scores_a, model,
                edge_w_dt, edge_b_dt, dend_u_dt, dend_v_dt,
                gru_w_dt, gru_b_dt, mlp_gu_dt, mlp_down_dt,
                active_mask_override=act_mask_a,
                active_gates_override=act_gates_a,
            )
            if tick == n_ticks - 1:
                qt_a = torch.ones_like(rem_a)
            else:
                lse_a, best1_a, best2_a = _R117FastTop2LSEPMDFn.apply(
                    h_fin_a_pmd, model.grown_ter_ids, w_grown_scaled, rbias_dt,
                    None, -1, None, None, int(ter_version),
                )
                if has_flux or use_ti_flux_reflex:
                    with torch.no_grad():
                        hf_a_3d = h_fin_a_pmd.detach().contiguous().view(P, d, M_a).permute(0, 2, 1)
                        df_a_post = torch.bmm(hf_a_3d, col_align_dt).view(D, P_d, M_a, d_ca).mean(dim=1).permute(1, 0, 2).reshape(M_a, D * d_ca)
                        flux_a = (df_a_post.float() - dist_feat_a.detach().float()).pow(2).mean(dim=-1).sqrt()
                    if use_ti_flux_reflex:
                        if ti_flux_prev is None:
                            ti_flux_prev = torch.zeros((m_tok,), device=idx.device, dtype=torch.float32)
                        ti_flux_prev = ti_flux_prev.index_copy(0, act_idx, flux_a)
                else:
                    flux_a = torch.zeros((M_a,), device=idx.device, dtype=torch.float32)
                qt_a = _compute_halting_qt(lse_a, best1_a, best2_a, z_a_new, err_energy_a, flux_a, rem_a)

            ph_a = rem_a * qt_a
            H_agg_pmd = H_agg_pmd.index_add(1, act_idx, h_fin_a_pmd * ph_a.to(dtype=amp_dt).unsqueeze(0))
            rem_p = rem_p.index_copy(0, act_idx, rem_a * (1.0 - qt_a))
            if tick < n_ticks - 1:
                h_sub = h_sub.index_copy(1, act_idx, h_a_out)
                p_sub = p_sub.index_copy(0, act_idx, p_a_new)
                z_sub = z_sub.index_copy(0, act_idx, z_a_new)
            continue

        exp_t_s = exp_t_s + rem_p
        if cached_dist_feat is not None:
            dist_feat = cached_dist_feat
            cached_dist_feat = None
        else:
            h_src = safe_rms_norm_3d(h_sub, model.norm_w).to(dtype=amp_dt) if use_normed_dist else h_sub
            dist_feat = torch.bmm(h_src, col_align_dt).view(D, P_d, m_tok, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_tok, D * d_ca)
        if tick == 0 and torch.is_grad_enabled():
            model._last_rb_dist_feat = dist_feat[:2048].detach()
            model._last_rb_x_s = x_s[:2048].detach()

        ctrl_fn = ctrl_fn_bundle
        use_rb = bool(model.use_predictive_residual_backflow)
        w_td = model.topdown_ctx_pred.weight if use_rb else model.aligned_ctrl_proj.weight
        b_td = model.topdown_ctx_pred.bias if use_rb else model.district_router.bias
        w_eil0 = model.err_inject_l0.weight if use_rb else model.ptr_to_l0.weight
        eg_t = model.err_gain if use_rb else model.axon_reinject_gain
        hadv_mod = model.hop_adv_ph if use_bt_hsr else model.hop_advance_gate
        w_hrg_t = model.hop_read_gate_ph.weight if use_bt_hsr else None
        b_hrg_t = model.hop_read_gate_ph.bias if use_bt_hsr else None
        with torch.amp.autocast(device_type="cuda", enabled=False):
            if use_bt_two_stage and tick == 0:
                h_ctrl_t0 = F.linear(dist_feat, model.aligned_ctrl_proj.weight.to(dtype=dist_feat.dtype)).float()
                ctrl32_t0 = torch.cat([h_ctrl_t0, ctx32_s, p_sub, z_sub], dim=-1)
                raw_hop_t0 = torch.zeros_like(p_sub)
                p_sub = model._compute_bt_hop_update(raw_hop_t0, p_sub, ctrl32_t0)
                z_sub = z_sub - model.charge_step(ctrl32_t0)
                dist_scores = model.district_router(ctrl32_t0)
                pz_dt_t0 = torch.cat([p_sub, z_sub], dim=-1).to(dtype=amp_dt)
                l0_base_t0 = F.linear(pz_dt_t0, model.ptr_to_l0.weight.to(dtype=amp_dt))
                if use_rb:
                    pred_x_t0 = F.linear(dist_feat.detach(), w_td.detach().to(dtype=amp_dt), b_td.detach().to(dtype=amp_dt))
                    err_vec_t0 = x_s - pred_x_t0
                    err_energy = err_vec_t0.float().pow(2).mean(dim=-1).add(1e-8).sqrt()
                    l0_re = (l0_base_t0 + torch.tanh(eg_t).to(dtype=amp_dt) * F.linear(err_vec_t0, w_eil0.to(dtype=amp_dt))).view(m_tok, W, d)
                else:
                    err_energy = torch.zeros((m_tok,), device=dist_feat.device, dtype=torch.float32)
                    l0_re = l0_base_t0.view(m_tok, W, d)
            else:
                if use_bt_rc and tick >= 1:
                    h_ctrl_t = F.linear(dist_feat, model.aligned_ctrl_proj.weight.to(dtype=dist_feat.dtype)).float()
                else:
                    h_ctrl_t = None
                q_cur_t = model._compute_bt_query(q_bt, p_sub, tick, h_ctrl=h_ctrl_t) if (use_bt_1hop_q or (use_bt_rc and tick >= 1)) else None
                p_sub, z_sub, dist_scores, l0_re, err_energy = ctrl_fn(
                    dist_feat, ctx32_s, x_s, p_sub, z_sub,
                    hpack["B_init_T_tc"], hpack["v_tc"], hpack["e_T_tc"], hpack["g_cur"], hpack["exp_diff_inc"],
                    model.aligned_ctrl_proj.weight,
                    hadv_mod.weight, hadv_mod.bias,
                    model.ptr_residual.weight,
                    model.charge_step[0].weight, model.charge_step[0].bias,
                    model.charge_step[2].weight, model.charge_step[2].bias,
                    model.district_router.weight, model.district_router.bias,
                    model.ptr_to_l0.weight,
                    w_td, b_td, w_eil0, eg_t,
                    bsz, seq_len, hpack["L_pad"], hpack["C"], hpack["n_chunks"],
                    K_e, D_sub, W, d, use_rb, amp_dt,
                    w_hrg_t, b_hrg_t, use_bt_hsr, q_cur_t, h_ctrl_t,
                )
            can_defer_cnt = hasattr(model, "_homeo_acc_cnt_sum") and (not use_ti)
            top_d_ov: Optional[torch.Tensor] = None
            top_gates_ov: Optional[torch.Tensor] = None
            n_dist_rag_ov: Optional[int] = None
            act_mask_t: Optional[torch.Tensor] = None
            if use_ti_axon_wake and ax_T_ti is not None:
                raw_axon_t = (p_sub.to(dtype=amp_dt) @ ax_T_ti).view(m_tok, P, d)
                e_axon_t = raw_axon_t.float().view(m_tok, D, P_d, d).pow(2).mean(dim=(2, 3)).add(1e-8).sqrt()
                e_axon_tc = e_axon_t - e_axon_t.mean(dim=-1, keepdim=True)
                if dist_scores.size(-1) > D:
                    dist_scores = torch.cat(
                        [dist_scores[:, :D] + model.ti_axon_wake_alpha.float() * e_axon_tc, dist_scores[:, D:]],
                        dim=-1,
                    )
                else:
                    dist_scores = dist_scores + model.ti_axon_wake_alpha.float() * e_axon_tc
            ti_reflex_z_t: Optional[torch.Tensor] = None
            if use_ti_err_stats:
                if model.training and torch.is_grad_enabled():
                    with torch.no_grad():
                        ee_t_det = err_energy.detach().float()
                        model._ti_err_acc_sum.add_(ee_t_det.sum())
                        model._ti_err_acc_sq_sum.add_(ee_t_det.pow(2).sum())
                        model._ti_err_acc_cnt.add_(float(ee_t_det.numel()))
                err_z_t = (
                    (err_energy - model.ti_err_ema_mean.float())
                    / model.ti_err_ema_var.float().clamp(min=1e-4).sqrt()
                ).clamp(-4.0, 4.0)
                if use_ti_err_ignite:
                    dist_scores = dist_scores + model.ti_err_ignite_alpha.float() * err_z_t.unsqueeze(-1)
                if use_ti_reflex:
                    rz_t = model._compute_ti_reflex_pulse(err_z_t, ti_a_prev)
                    if use_ti_norm_reflex:
                        ti_reflex_z_t = rz_t
                    else:
                        dist_scores = dist_scores + ti_reflex_g * rz_t
            ti_flux_z_t: Optional[torch.Tensor] = None
            if use_ti_flux_reflex and tick >= 1 and ti_flux_prev is not None:
                if model.training and torch.is_grad_enabled():
                    with torch.no_grad():
                        fp_t_det = ti_flux_prev.detach().float()
                        model._ti_flux_acc_sum.add_(fp_t_det.sum())
                        model._ti_flux_acc_sq_sum.add_(fp_t_det.pow(2).sum())
                        model._ti_flux_acc_cnt.add_(float(fp_t_det.numel()))
                ti_flux_z_t = (
                    (ti_flux_prev - model.ti_flux_ema_mean.float())
                    / model.ti_flux_ema_var.float().add(1e-4).sqrt()
                ).clamp(-3.0, 3.0)
            if use_ti:
                if (
                    ti_router_fn is not None
                    and getattr(model, "_ti_collect_logits_box", None) is None
                    and getattr(model, "_homeo_theta_calibrated_py", None) is True
                ):
                    act_mask_t, top_d_ov, top_gates_ov, ti_a_prev, fb_t, ti_l_sum, ti_c_sum, ti_act_tok = ti_router_fn(
                        dist_scores,
                        model.homeo_theta,
                        getattr(model, "homeo_bias", None),
                        ti_a_prev,
                        model.lateral_excite_w if ti_a_prev is not None else None,
                        model._lateral_off_diag_mask if ti_a_prev is not None else None,
                        ti_reflex_z_t if use_ti_norm_reflex else None,
                        ti_flux_z_t if use_ti_flux_reflex else None,
                        ti_d_arange_dev,
                        D,
                        ti_use_norm_proj,
                        ti_use_thermo_v2,
                        ti_use_res_gate,
                        ti_max_k,
                        ti_tau_g,
                        ti_k_target,
                        ti_reflex_g,
                        ti_flux_reflex_g,
                        ti_use_avalanche_lat,
                        ti_sqrt_D,
                        amp_dt,
                        ti_lat_scale,
                    )
                    if model.training and torch.is_grad_enabled():
                        with torch.no_grad():
                            model._homeo_acc_score_sum.add_(ti_l_sum)
                            model._homeo_acc_cnt_sum.add_(ti_c_sum)
                            model._homeo_acc_tok_count.add_(float(dist_scores.size(0)))
                    n_dist_rag_ov = -1
                    if ti_act_sum is not None:
                        ti_act_sum = ti_act_sum + ti_act_tok
                else:
                    act_mask_t, act_gates_t, ti_a_prev, fb_t = model._compute_threshold_ignition_routing(
                        dist_scores, ti_a_prev, record_homeo=True, allow_auto_calibrate=True,
                        reflex_z=ti_reflex_z_t, flux_z=ti_flux_z_t,
                    )
                    d_ar = ti_d_arange_dev.unsqueeze(0).expand(m_tok, D)
                    top_d_ov = torch.where(act_mask_t, d_ar, ti_neg1_dev)
                    top_gates_ov = act_gates_t.to(dtype=amp_dt)
                    n_dist_rag_ov = -1
                    if ti_act_sum is not None:
                        ti_act_sum = ti_act_sum + act_mask_t.detach().float().sum(dim=-1)
                if ti_err_sum is not None:
                    ti_err_sum = ti_err_sum + err_energy.detach().float()
                ti_fb_sum = ti_fb_sum + fb_t
                ti_ticks_run += 1
            elif getattr(model, "use_homeostatic_districts", False):
                if damped_homeo_fn is not None and bool(getattr(cfg, "use_damped_homeostasis", False)) and can_defer_cnt:
                    out_adj = damped_homeo_fn(dist_scores, model.homeo_bias)
                    if model.training and torch.is_grad_enabled():
                        with torch.no_grad():
                            model._homeo_acc_score_sum.add_(dist_scores.detach().float().sum(dim=0))
                            model._homeo_acc_tok_count.add_(float(out_adj.size(0)))
                    dist_scores = out_adj
                elif can_defer_cnt:
                    dist_scores = model.apply_homeostatic_districts(dist_scores, defer_cnt_to_router=True)
                else:
                    dist_scores = model.apply_homeostatic_districts(dist_scores)
            if tick == 0:
                err_e_tick0_turbo = err_energy.detach()
                if wm_act_d_tb is not None:
                    with torch.no_grad():
                        if use_rb:
                            pred_wm = F.linear(
                                dist_feat.detach().float(),
                                model.topdown_ctx_pred.weight.float(),
                                model.topdown_ctx_pred.bias.float() if model.topdown_ctx_pred.bias is not None else None,
                            )
                            wm_err_vec_tb = x_s.detach().float() - pred_wm
                        else:
                            wm_err_vec_tb = x_s.detach().float()
            if wm_act_d_tb is not None:
                if use_ti and act_mask_t is not None:
                    wm_act_d_tb.add_(act_mask_t.detach().t().float() * rem_p.detach().unsqueeze(0))
                else:
                    topd_wmt = dist_scores.detach().topk(cfg.k_active_districts, dim=-1).indices
                    wm_act_d_tb.scatter_add_(
                        0,
                        topd_wmt.t(),
                        rem_p.detach().unsqueeze(0).expand(cfg.k_active_districts, m_tok),
                    )

        # V9 Full-Tick Super-Fused Node (Direction-D Sync-Hiding Routing + Generalized Zero-Wsum-N + Optional Normed Dist!)
        emit_nd = ((2 if use_normed_dist else 1) if ((tick < n_ticks - 1) and (skim_eps == 0.0)) else 0)
        h_in_tick = (
            (h_sub + vres_col_scale * h_tick0_vres)
            if (tick >= 1 and h_tick0_vres is not None and vres_col_scale is not None)
            else h_sub
        )
        def _run_bt_two_stage_post0(
            h_sub_p0: torch.Tensor,
            cached_df_p0: Optional[torch.Tensor],
        ):
            with torch.amp.autocast(device_type="cuda", enabled=False):
                if cached_df_p0 is not None:
                    dist_post0 = cached_df_p0
                else:
                    h_src_p0 = safe_rms_norm_3d(h_sub_p0, model.norm_w).to(dtype=amp_dt) if use_normed_dist else h_sub_p0
                    dist_post0 = torch.bmm(h_src_p0, col_align_dt).view(D, P_d, m_tok, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_tok, D * d_ca)
                h_ctrl_0 = F.linear(dist_post0, model.aligned_ctrl_proj.weight.to(dtype=dist_post0.dtype)).float()
                deep_ctx = model._compute_bt_deep_ctx(xc32, h_ctrl_0)
                gk_eff_p0, bt_p0, ge_p0, dec_p0, v_sub_seq_p0 = model._compute_endo_gates_and_v(deep_ctx, s_sub_seq)
                ge_p0 = model._apply_bt_deep_dyn_ge(ge_p0, h_ctrl_0, bsz, seq_len=seq_len)
                bt_mem_mode = str(getattr(model, "bt_memory_mode", "linear"))
                if bt_mem_mode == "deltaproduct_nh2":
                    assert model.dp_k2_proj is not None and model.dp_bt2_gate is not None
                    # P1.2: Fuse deep_ctx projections into a single batched GEMM without altering state_dict keys.
                    if use_bt_hsr and endo_kp_mod is not None and endo_kg_mod is not None:
                        w_dp_cat = torch.cat(
                            [
                                endo_kp_mod.weight.float(),
                                model.dp_k2_proj.weight.float(),
                                endo_kg_mod.weight.float(),
                                model.dp_bt2_gate.weight.float(),
                            ],
                            dim=0,
                        )
                        dp_out = F.linear(deep_ctx, w_dp_cat)
                        k_sem_flat, k2_flat, g_sem_raw, bt2_raw = dp_out.split([D_sym, D_sym, K_e, K_e], dim=-1)
                        g_sem = torch.sigmoid(g_sem_raw + endo_kg_mod.bias.float()).unsqueeze(-1)
                        if (
                            bool(getattr(model, "use_bt_sharp_chain_heads", False))
                            and bool(getattr(model, "bt_sharp_chain_lock_literal", False))
                            and int(model.n_endo_heads) >= 2
                        ):
                            n_sem, n_chain_end = model._bt_sharp_chain_head_ranges()
                            if n_chain_end > n_sem:
                                mask_g = torch.ones((int(model.n_endo_heads), 1), device=g_sem.device, dtype=g_sem.dtype)
                                mask_g[n_sem:n_chain_end, :] = 0.0
                                g_sem = g_sem * mask_g
                        k_sem_raw = k_sem_flat.view_as(s_sub_seq)
                        k_sem = k_sem_raw * torch.rsqrt((k_sem_raw * k_sem_raw).sum(dim=-1, keepdim=True) + 0.05)
                        k_sub_seq_p0 = F.normalize((1.0 - g_sem) * s_sub_seq + g_sem * k_sem, dim=-1, eps=1e-6)
                    elif use_bt_ctx_k and endo_kp_mod is not None and getattr(model, "endo_k_alpha", None) is not None:
                        w_dp_cat = torch.cat(
                            [
                                endo_kp_mod.weight.float(),
                                model.dp_k2_proj.weight.float(),
                                model.dp_bt2_gate.weight.float(),
                            ],
                            dim=0,
                        )
                        dp_out = F.linear(deep_ctx, w_dp_cat)
                        k_sem_flat, k2_flat, bt2_raw = dp_out.split([D_sym, D_sym, K_e], dim=-1)
                        k_scale = torch.tanh(model.endo_k_alpha.float()).view(1, 1, K_e, 1)
                        k_sub_seq_p0 = F.normalize(s_sub_seq + k_scale * k_sem_flat.view_as(s_sub_seq), dim=-1, eps=1e-6)
                    else:
                        w_dp_cat = torch.cat(
                            [model.dp_k2_proj.weight.float(), model.dp_bt2_gate.weight.float()],
                            dim=0,
                        )
                        dp_out = F.linear(deep_ctx, w_dp_cat)
                        k2_flat, bt2_raw = dp_out.split([D_sym, K_e], dim=-1)
                        k_sub_seq_p0 = s_sub_seq
                    k2_seq_p0 = k2_flat.view(bsz, seq_len, K_e, D_sub)
                    bt2_seq_p0 = 1.8 * torch.sigmoid(bt2_raw + model.dp_bt2_gate.bias.float())
                    v_eff_seq_p0 = v_sub_seq_p0 if v_sub_seq_p0 is not None else (
                        s_sub_seq if (use_bt_ctx_k or use_bt_hsr) else None
                    )
                    if bool(getattr(model, "_use_bt_surprise_write", False)):
                        v_sp_p0 = v_sub_seq_p0 if v_sub_seq_p0 is not None else s_sub_seq
                        g_bt_p0 = model._compute_bt_surprise_gate(hub_read, v_sp_p0, ndim_bt=bt_p0.ndim)
                        bt_p0 = bt_p0 * g_bt_p0
                    v_dp_p0 = v_eff_seq_p0 if v_eff_seq_p0 is not None else s_sub_seq
                    if capture_final_state:
                        wy_pack_p0, e_flat_p0, B_fin_p0, e_fin_p0 = chunkwise_wy_deltaproduct_nh2_scan(
                            k_sub_seq_p0, k2_seq_p0, gk_eff_p0, bt_p0, bt2_seq_p0, ge_p0, dec_p0,
                            v_sub_seq=v_dp_p0, chunk_size=64, tc_dtype=amp_dt,
                            doc_keep=doc_keep, init_B=init_B_st, init_e=init_e_st,
                            return_final_state=True, compile_mode=reg_mode,
                        )
                        if hasattr(model, "_last_stream_state") and isinstance(model._last_stream_state, dict):
                            model._last_stream_state["B_state"] = B_fin_p0.detach()
                            model._last_stream_state["e_state"] = e_fin_p0.detach()
                    else:
                        wy_pack_p0, e_flat_p0 = chunkwise_wy_deltaproduct_nh2_scan(
                            k_sub_seq_p0, k2_seq_p0, gk_eff_p0, bt_p0, bt2_seq_p0, ge_p0, dec_p0,
                            v_sub_seq=v_dp_p0, chunk_size=64, tc_dtype=amp_dt,
                            doc_keep=doc_keep, init_B=init_B_st, init_e=init_e_st,
                            return_final_state=False, compile_mode=reg_mode,
                        )
                    hpack_p0 = _prepare_hoisted_wy_pack(wy_pack_p0, idx.device, amp_dt, hoist_fn=hoist_wy_fn)
                else:
                    k_sub_seq_p0 = model._compute_bt_contextual_key(deep_ctx, s_sub_seq)
                    v_eff_seq_p0 = v_sub_seq_p0 if v_sub_seq_p0 is not None else (
                        s_sub_seq if (use_bt_ctx_k or use_bt_hsr) else None
                    )
                    if bool(getattr(model, "_use_bt_surprise_write", False)):
                        v_sp_p0 = v_sub_seq_p0 if v_sub_seq_p0 is not None else s_sub_seq
                        g_bt_p0 = model._compute_bt_surprise_gate(hub_read, v_sp_p0, ndim_bt=bt_p0.ndim)
                        bt_p0 = bt_p0 * g_bt_p0
                    if capture_final_state:
                        wy_pack_p0, e_flat_p0, B_fin_p0, e_fin_p0 = chunkwise_wy_endo_scan(
                            k_sub_seq_p0, gk_eff_p0, bt_p0, ge_p0, dec_p0, chunk_size=64, tc_dtype=amp_dt,
                            doc_keep=doc_keep, init_B=init_B_st, init_e=init_e_st, return_final_state=True,
                            v_sub_seq=v_eff_seq_p0, compile_mode=reg_mode,
                        )
                        if hasattr(model, "_last_stream_state") and isinstance(model._last_stream_state, dict):
                            model._last_stream_state["B_state"] = B_fin_p0.detach()
                            model._last_stream_state["e_state"] = e_fin_p0.detach()
                    else:
                        wy_pack_p0, e_flat_p0 = chunkwise_wy_endo_scan(
                            k_sub_seq_p0, gk_eff_p0, bt_p0, ge_p0, dec_p0, chunk_size=64, tc_dtype=amp_dt,
                            doc_keep=doc_keep, init_B=init_B_st, init_e=init_e_st, return_final_state=False,
                            v_sub_seq=v_eff_seq_p0, compile_mode=reg_mode,
                        )
                    hpack_p0 = _prepare_hoisted_wy_pack(wy_pack_p0, idx.device, amp_dt, hoist_fn=hoist_wy_fn)
                amix_mod_p0 = model.anchor_mix_ph if use_bt_hsr else model.anchor_mix
                p_sub_p0 = anchor_mix_fn(
                    xc32, sym_heads, e_flat_p0,
                    model.anchor_head_w.weight, model.anchor_head_w.bias,
                    model.anchor_direct_q.weight,
                    amix_mod_p0.weight, amix_mod_p0.bias,
                    m_tok, D_sym,
                    q_dir_in=(xf if bool(getattr(model, "use_clean_bt_query", False)) else None),
                    use_bt_head_selective_recall=use_bt_hsr,
                    k_e=K_e,
                    d_sub=D_sub,
                )
                return wy_pack_p0, hpack_p0, p_sub_p0, p_sub_p0

        if use_zero_wsum_n and tick < n_ticks - 1:
            tick_out = _r117_v5_fused_tick(
                h_in_tick, p_sub.to(dtype=amp_dt), axon_P_dt, axon_g, l0_re, dist_scores, model,
                edge_w_dt, edge_b_dt, dend_u_dt, dend_v_dt,
                gru_w_dt, gru_b_dt, mlp_gu_dt, mlp_down_dt, col_align_dt,
                emit_next_dist=emit_nd,
                wsum4_mode=1, tick_id=tick,
                pmd_box=pmd_box, wsum_bwd_box=wsum_bwd_box, top2_grad_box=top2_grad_box,
                use_safe_fp8=use_safe_fp8,
                accum_homeo_cnt=can_defer_cnt,
                top_d_override=top_d_ov,
                top_gates_override=top_gates_ov,
                n_dist_rag_override=n_dist_rag_ov,
            )
            h_sub, tick_link, cached_dist_feat = tick_out
            flux_t = (
                (cached_dist_feat.detach().float() - dist_feat.detach().float()).pow(2).mean(dim=-1).sqrt()
                if (has_flux or use_ti_flux_reflex)
                else torch.zeros((m_tok,), device=idx.device, dtype=torch.float32)
            )
            if use_ti_flux_reflex:
                ti_flux_prev = flux_t
            if use_epistemic_skim:
                qt = _compute_epistemic_qt_from_hpmd(pmd_box[tick], err_energy, flux_t, tick)
            else:
                lse_t, best1_t, best2_t = _R117FastTop2LSEPMDFn.apply(
                    tick_link, model.grown_ter_ids, w_grown_scaled, rbias_dt,
                    None, tick, pmd_box, top2_grad_box, int(ter_version),
                )
                qt = _compute_halting_qt(lse_t, best1_t, best2_t, z_sub, err_energy, flux_t, rem_p)
            ph = rem_p * qt
            full_link_list.append(tick_link)
            full_ph_list.append(ph)
            rem_p = rem_p * (1.0 - qt)
            if use_bt_two_stage and tick == 0:
                wy_pack, hpack, p_sub, q_bt = _run_bt_two_stage_post0(h_sub, cached_dist_feat)
            if model.use_cortical_cross_token_memory and use_inter_tick_cm:
                h_sub = _TritonFusedCortMemBlockFn.apply(
                    h_sub, cm_w_wr_dt, cm_w_rd_dt, g_tok_cm, lam_p_cm,
                    None, D, P_d, cort_mem_f_max, doc_keep, None, None, unchoke_cm,
                )
                cached_dist_feat = None
        elif use_zero_wsum_n and tick == n_ticks - 1:
            qt = torch.ones_like(rem_p)
            ph_last = rem_p * qt
            h_sub, H_agg_pmd = _r117_v5_fused_tick(
                h_in_tick, p_sub.to(dtype=amp_dt), axon_P_dt, axon_g, l0_re, dist_scores, model,
                edge_w_dt, edge_b_dt, dend_u_dt, dend_v_dt,
                gru_w_dt, gru_b_dt, mlp_gu_dt, mlp_down_dt, col_align_dt,
                emit_next_dist=False,
                wsum4_mode=2, tick_id=tick,
                pmd_box=pmd_box, wsum_bwd_box=wsum_bwd_box, top2_grad_box=top2_grad_box,
                links=full_link_list,
                phs=full_ph_list + [ph_last],
                use_safe_fp8=use_safe_fp8,
                accum_homeo_cnt=can_defer_cnt,
                top_d_override=top_d_ov,
                top_gates_override=top_gates_ov,
                n_dist_rag_override=n_dist_rag_ov,
            )
            if not torch.is_grad_enabled():
                pmd_box.clear()
            rem_p = rem_p * (1.0 - qt)
        else:
            tick_out = _r117_v5_fused_tick(
                h_in_tick, p_sub.to(dtype=amp_dt), axon_P_dt, axon_g, l0_re, dist_scores, model,
                edge_w_dt, edge_b_dt, dend_u_dt, dend_v_dt,
                gru_w_dt, gru_b_dt, mlp_gu_dt, mlp_down_dt, col_align_dt,
                emit_next_dist=emit_nd,
                use_safe_fp8=use_safe_fp8,
                accum_homeo_cnt=can_defer_cnt,
                top_d_override=top_d_ov,
                top_gates_override=top_gates_ov,
                n_dist_rag_override=n_dist_rag_ov,
            )
            if emit_nd:
                h_sub, h_fin_pmd, cached_dist_feat = tick_out
            else:
                h_sub, h_fin_pmd = tick_out

            if tick == n_ticks - 1:
                qt = torch.ones_like(rem_p)
                last_h_fin_pmd = h_fin_pmd
            else:
                if has_flux or use_ti_flux_reflex:
                    if emit_nd and cached_dist_feat is not None:
                        flux_t = (cached_dist_feat.detach().float() - dist_feat.detach().float()).pow(2).mean(dim=-1).sqrt()
                    else:
                        with torch.no_grad():
                            hf_3d = h_fin_pmd.detach().contiguous().view(P, d, m_tok).permute(0, 2, 1)
                            df_post = torch.bmm(hf_3d, col_align_dt).view(D, P_d, m_tok, d_ca).mean(dim=1).permute(1, 0, 2).reshape(m_tok, D * d_ca)
                            flux_t = (df_post.float() - dist_feat.detach().float()).pow(2).mean(dim=-1).sqrt()
                    if use_ti_flux_reflex:
                        ti_flux_prev = flux_t
                else:
                    flux_t = torch.zeros((m_tok,), device=idx.device, dtype=torch.float32)
                if use_epistemic_skim:
                    qt = _compute_epistemic_qt_from_hpmd(h_fin_pmd, err_energy, flux_t, tick)
                else:
                    lse_t, best1_t, best2_t = _R117FastTop2LSEPMDFn.apply(
                        h_fin_pmd, model.grown_ter_ids, w_grown_scaled, rbias_dt,
                        shared_dh_box if (n_ticks == 4 and skim_eps == 0.0) else None, tick,
                        None, None, int(ter_version),
                    )
                    qt = _compute_halting_qt(lse_t, best1_t, best2_t, z_sub, err_energy, flux_t, rem_p)

            ph = rem_p * qt
            if H_agg_pmd is None:
                full_h_list.append(h_fin_pmd)
                full_ph_list.append(ph)
            else:
                H_agg_pmd = H_agg_pmd + h_fin_pmd * ph.to(dtype=amp_dt).unsqueeze(0)
            rem_p = rem_p * (1.0 - qt)
            if use_bt_two_stage and tick == 0:
                wy_pack, hpack, p_sub, q_bt = _run_bt_two_stage_post0(h_sub, cached_dist_feat)
            if model.use_cortical_cross_token_memory and use_inter_tick_cm and (tick < n_ticks - 1):
                h_sub = _TritonFusedCortMemBlockFn.apply(
                    h_sub, cm_w_wr_dt, cm_w_rd_dt, g_tok_cm, lam_p_cm,
                    None, D, P_d, cort_mem_f_max, doc_keep, None, None, unchoke_cm,
                )
                cached_dist_feat = None

    if H_agg_pmd is None:
        if len(full_h_list) == 1:
            H_agg_pmd = full_h_list[0]
        elif len(full_h_list) == 4:
            H_agg_pmd = _TritonMultiTickWeightedSum4PMDFn.apply(
                full_h_list[0], full_h_list[1], full_h_list[2], full_h_list[3],
                full_ph_list[0], full_ph_list[1], full_ph_list[2], full_ph_list[3],
                shared_dh_box if (n_ticks == 4 and skim_eps == 0.0) else None,
            )
        else:
            acc32 = full_h_list[0].float() * full_ph_list[0].float().unsqueeze(0)
            for hi, phi in zip(full_h_list[1:], full_ph_list[1:]):
                acc32 = acc32 + hi.float() * phi.float().unsqueeze(0)
            H_agg_pmd = acc32.to(dtype=amp_dt)

    if bool(getattr(model, "use_r160_local_readout", False)) and torch.is_grad_enabled():
        ce_raw = model._compute_r160_local_readout_loss(H_agg_pmd.t(), tgt_flat, sc_cap)
    else:
        ce_raw, _, _ = _R117CutCEPMDFn.apply(
            H_agg_pmd, model.grown_ter_ids, w_grown_scaled, rbias_dt, tgt_flat, ter_version, 8192, sc_cap
        )

    if use_ti and ti_act_sum is not None and ti_ticks_run > 0:
        model._record_threshold_ignition_telemetry_(
            ti_act_sum / float(ti_ticks_run),
            ti_fb_sum / float(ti_ticks_run),
            per_tok_nll=ce_raw,
            per_tok_err=(ti_err_sum / float(ti_ticks_run)) if ti_err_sum is not None else None,
        )

    burst_loss_tb = torch.zeros((), device=idx.device, dtype=torch.float32)
    if int(getattr(cfg, "multi_pulse_k", 1)) >= 2 and seq_len >= 2:
        with torch.no_grad():
            _, _, _, spike_1_tb, _, _ = _run_r117_splitv_k8_fwd(
                H_agg_pmd.detach(), model.grown_ter_ids, w_grown_scaled.detach(), rbias_dt.detach(),
                tgt_flat, softcap=sc_cap, ter_version=int(ter_version),
            )
        u_cur_tb = model.in_norm(x_raw.float()).to(dtype=amp_dt)
        u_p0_tb = init_u_prev.to(dtype=amp_dt).unsqueeze(1) if init_u_prev is not None else torch.zeros_like(u_cur_tb[:, :1, :])
        if init_u_prev is not None and init_keep0 is not None:
            u_p0_tb = u_p0_tb * init_keep0.to(dtype=amp_dt).view(bsz, 1, 1)
        u_prev_tb = torch.cat([u_p0_tb, u_cur_tb[:, :-1, :]], dim=1)
        if doc_keep is not None:
            u_prev_tb = u_prev_tb * doc_keep.to(dtype=amp_dt).unsqueeze(-1)
        h_ctx_tb = (x_ctx - x_in).reshape(m_tok, cfg.d_embed)
        burst_loss_tb, _, _ = model._compute_multi_pulse_loss(
            idx, targets, loss_mask, spike_1_tb,
            h_sub, p_sub, z_sub,
            u_cur_tb.reshape(m_tok, cfg.d_embed),
            u_prev_tb.reshape(m_tok, cfg.d_embed),
            h_ctx_tb,
            amp_dt, use_turbo_tick=True,
        )

    if accumulate_hebbian_growth or wm_act_d_tb is not None:
        with torch.no_grad():
            if last_h_fin_pmd is not None:
                h_last_3d = last_h_fin_pmd.detach().contiguous().view(P, d, m_tok).permute(0, 2, 1)
            else:
                h_last_3d = safe_rms_norm_3d(h_sub.detach(), model.norm_w).to(dtype=amp_dt)
            if accumulate_hebbian_growth:
                dist_fin_3d = torch.bmm(h_last_3d, col_align_dt).view(D, P_d, m_tok, d_ca).mean(dim=1)
                last_dist_energy = dist_fin_3d.float().pow(2).mean(dim=-1).t()
                valid = (tgt_flat >= 0) & (tgt_flat < cfg.vocab_size)
                if loss_mask is not None:
                    valid = valid & (loss_mask.reshape(-1) > 0)
                if hebbian_sample_mask is not None:
                    hm = hebbian_sample_mask
                    if hm.ndim == 1:
                        hm = hm.unsqueeze(1).expand(bsz, seq_len)
                    valid = valid & (hm.reshape(-1) > 0.5)
                if bool(valid.any().item()):
                    tv = tgt_flat[valid]
                    de = last_dist_energy[valid]
                    h_last_f = h_last_3d.float()
                    col_e = h_last_f.pow(2).mean(dim=-1).t()
                    col_e_val = col_e[valid]
                    valid_idx = valid.nonzero(as_tuple=False).squeeze(-1)
                    p_star = W + col_e_val[:, W:].argmax(dim=-1)
                    chan_peak = h_last_f[p_star, valid_idx, :]
                    prof_add = h_last_f[:, valid_idx, :].mean(dim=1)
                    if bool(
                        (
                            torch.isfinite(de).all()
                            & torch.isfinite(col_e_val).all()
                            & torch.isfinite(chan_peak).all()
                            & torch.isfinite(prof_add).all()
                        ).item()
                    ):
                        model.postnatal_district_affinity.index_add_(0, tv, de)
                        model.postnatal_tok_counts.index_add_(0, tv, torch.ones_like(tv, dtype=torch.float32))
                        col_aff = getattr(model, "postnatal_col_affinity", None)
                        if col_aff is not None:
                            col_aff.index_add_(0, tv, col_e_val)
                        chan_aff = getattr(model, "postnatal_chan_affinity", None)
                        if chan_aff is not None:
                            chan_aff.index_add_(0, tv, chan_peak)
                        col_chan_prof = getattr(model, "postnatal_col_chan_profile", None)
                        if col_chan_prof is not None:
                            col_chan_prof.add_(prof_add)
            if wm_act_d_tb is not None and hasattr(model, "accumulate_white_matter_plasticity_"):
                model.accumulate_white_matter_plasticity_(
                    h_last_3d, wm_act_d_tb, x_s, wm_err_vec_tb, targets, loss_mask=loss_mask
                )

    model.last_exp_ticks_2d = exp_t_s.detach().view(bsz, seq_len)
    if hasattr(model, "stage_epistemic_skim_stats_"):
        model.stage_epistemic_skim_stats_(exp_t_s, err_e_tick0_turbo, loss_mask=loss_mask)
    if loss_mask is not None:
        mf_2d = loss_mask.float().view(bsz, seq_len)
        ce_2d = ce_raw.view(bsz, seq_len)
        per_sample_ce = (ce_2d * mf_2d).sum(dim=-1) / mf_2d.sum(dim=-1).clamp(min=1.0)
        mf = mf_2d.reshape(-1)
        ce_loss = (ce_raw * mf).sum() / mf.sum().clamp(min=1.0)
    else:
        ce_2d = ce_raw.view(bsz, seq_len)
        per_sample_ce = ce_2d.mean(dim=-1)
        ce_loss = ce_raw.mean()

    atp_cost = model.metabolic_spike_cost * (exp_t_s.mean() / float(max(1, n_ticks))) if model.metabolic_spike_cost > 0.0 else 0.0
    total_loss = ce_loss + burst_loss_tb + atp_cost
    mean_ticks_t = exp_t_s.detach().mean()
    mean_ticks: Any = mean_ticks_t if async_mean_ticks else float(mean_ticks_t.item())
    if return_per_sample_ce:
        return total_loss, mean_ticks, per_sample_ce
    return total_loss, mean_ticks
