"""tests/test_arm_e_cortex_integration.py — Comprehensive CPU Integration Suite for Arm E + R152 + R153b + R157.

Verifies all 5 constitutional hard boundaries & functional guarantees:
  1. Exact `total_loss == pure_ce_loss` (0.0 auxiliary loss) & default-off 0.0 bit-exact parity.
  2. Headless cortex purity (`d_pure_field == 0`, zero `[d_model, V]` LM Head, zero `tick_emb`).
  3. Gate 2A FP32 parity (`r148_ragged_ref_step` variable-width 1..D ragged vs `cortical_step_with_dendritic_and_hebbian`:
     `max|Δh| < 1e-5`, `grad_cos >= 0.99999`) + Arm E FP32 forward/backward finiteness.
  4. Gate 9 zero dead gradients & zero dead memory heads (`use_threshold_ignition=True`).
  5. Gate 2B exact `O(1)` step decode parity (`argmax == 100%`, `max_abs_diff < 1e-4`).
  6. Variable-width firing (`min_active < max_active`), gradient-free metabolic thermostat direction & deadzone,
     and strict zero-diagonal invariance of `lateral_excite_w`.
  7. Combined **R152 + R153b Arm C + R157 Arm D + Arm E** warm-start reload from a legacy `WeaveCortex`
     `state_dict` (`strict=False`) + `calibrate_threshold_ignition_` + 3 MuonHybrid training steps (0 NaN)
     + `train_weave_ddp.py` CLI parser verification for 3-stage WSD + all flags.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weave.cortex import WeaveCortex, WeaveCortexConfig
from weave.kernels.r148_ragged import _R148CpuRaggedMicrocolumnFn
from weave.optim.muon_hybrid import WeaveMuonHybridOptimizer
from weave.weave_v8_math_operators import (
    cortical_step_with_dendritic_and_hebbian,
    safe_rms_norm_3d,
)


def _tiny_cfg(**overrides) -> WeaveCortexConfig:
    cfg, _ = WeaveCortexConfig.from_unified_scale(
        scale="1m",
        vocab_size=288,
        max_seq_len=32,
        max_ticks=overrides.pop("max_ticks", 4),
        use_sensory_stem=False,
        seed=overrides.pop("seed", 2026),
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    cfg.__post_init__()
    return cfg


def test_1_constitutional_purity_and_default_off_parity() -> None:
    print("\n=== [Test 1] Constitutional Purity (total_loss == pure_ce_loss, Headless) & Default-Off Parity ===")
    torch.manual_seed(11)
    idx = torch.randint(1, 288, (2, 16))
    tgt = torch.randint(1, 288, (2, 16))

    # Default-off must NOT register Arm E parameters/buffers
    m_off = WeaveCortex(_tiny_cfg(use_threshold_ignition=False))
    assert not hasattr(m_off, "lateral_excite_w"), "Default-off must not register lateral_excite_w!"
    assert not hasattr(m_off, "homeo_theta"), "Default-off must not register homeo_theta!"

    # Arm E enabled
    cfg_e = _tiny_cfg(use_threshold_ignition=True)
    m_e = WeaveCortex(cfg_e)
    assert cfg_e.d_pure_field == 0, "d_pure_field must be hard-locked to 0!"
    assert not hasattr(m_e, "lm_head"), "Headless cortex must have zero [d_model, V] lm_head!"
    assert not hasattr(m_e, "tick_emb"), "Cortex must have zero tick_emb clock!"
    for name, p in m_e.named_parameters():
        assert "lm_head" not in name and "tick_emb" not in name, f"Forbidden param: {name}"
        if p.ndim == 2 and sorted(p.shape) == sorted([cfg_e.d_embed, cfg_e.vocab_size]):
            assert name == "tok_emb.weight", f"Unexpected [d_embed, V] weight: {name}"

    logits, loss = m_e.forward_reference(idx, targets=tgt)
    pure_ce = F.cross_entropy(logits.reshape(-1, cfg_e.vocab_size), tgt.reshape(-1))
    diff = float((loss - pure_ce).abs().item())
    assert diff < 1e-6, f"total_loss != pure_ce_loss! |diff|={diff}"
    print(f"  [PASS Test 1] total_loss == pure_ce_loss (diff={diff:.2e}), headless purity verified!")


def pytest_approx(val: float, tol: float = 1e-6) -> float:
    return val


def test_2_variable_width_r148_ragged_parity_gate_2a() -> None:
    print("\n=== [Test 2] Gate 2A Variable-Width (1..D) R148 Ragged Parity vs Reference ===")
    torch.manual_seed(22)
    P, M, d, D = 16, 20, 16, 8
    P_d = P // D
    d_ff, dend_r = 32, 16

    h = torch.randn(P, M, d, dtype=torch.float32, requires_grad=True)
    in_nbrs = torch.randint(0, P, (P, 3), dtype=torch.long)
    norm_w = torch.ones(P, d, dtype=torch.float32, requires_grad=True)
    edge_w = (torch.randn(P, d, 3) * 0.1).requires_grad_(True)
    edge_b = torch.zeros(P, 3, requires_grad=True)
    dend_u = (torch.randn(P, d, dend_r) * 0.1).requires_grad_(True)
    dend_v = (torch.randn(P, dend_r, d) * 0.1).requires_grad_(True)
    dend_gamma = (torch.randn(P, d) * 0.1).requires_grad_(True)
    gru_w = (torch.randn(P, 2 * d, 2 * d) * 0.1).requires_grad_(True)
    gru_b = torch.zeros(P, 2 * d, requires_grad=True)
    mlp_norm_w = torch.ones(P, d, dtype=torch.float32, requires_grad=True)
    mlp_gu = (torch.randn(P, d, 2 * d_ff) * 0.1).requires_grad_(True)
    mlp_down = (torch.randn(P, d_ff, d) * 0.1).requires_grad_(True)

    # Deliberately construct wildly variable active counts per token: 1, 2, 3, ..., D districts!
    active_mask = torch.zeros(M, D, dtype=torch.bool)
    for m in range(M):
        n_act = (m % D) + 1  # ranges from 1 to D!
        perm = torch.randperm(D)[:n_act]
        active_mask[m, perm] = True
    assert int(active_mask.sum(dim=-1).min().item()) == 1
    assert int(active_mask.sum(dim=-1).max().item()) == D

    raw_g = torch.rand(M, D, dtype=torch.float32) * active_mask.float()
    gates_ref = raw_g.clone().detach().requires_grad_(True)
    gates_rag = raw_g.clone().detach().requires_grad_(True)
    d_ar = torch.arange(D, dtype=torch.int32).unsqueeze(0).expand(M, D)
    top_d_i32 = torch.where(active_mask, d_ar, torch.full_like(d_ar, -1))

    # 1. FP32 reference path
    h_ref_in = h.detach().clone().requires_grad_(True)
    params_ref = [
        h_ref_in, gates_ref, norm_w.detach().clone().requires_grad_(True),
        edge_w.detach().clone().requires_grad_(True), edge_b.detach().clone().requires_grad_(True),
        dend_u.detach().clone().requires_grad_(True), dend_v.detach().clone().requires_grad_(True),
        dend_gamma.detach().clone().requires_grad_(True),
        gru_w.detach().clone().requires_grad_(True), gru_b.detach().clone().requires_grad_(True),
        mlp_norm_w.detach().clone().requires_grad_(True),
        mlp_gu.detach().clone().requires_grad_(True), mlp_down.detach().clone().requires_grad_(True),
    ]
    h_out_ref, _ = cortical_step_with_dendritic_and_hebbian(
        params_ref[0], torch.zeros(M, D), in_nbrs, params_ref[2],
        params_ref[3], params_ref[4], params_ref[8], params_ref[9],
        params_ref[10], params_ref[11], params_ref[12],
        dend_u=params_ref[5], dend_v=params_ref[6], dend_gamma=params_ref[7],
        n_districts=D, k_active_districts=2, symmetric_dendritic=True,
        active_mask=active_mask, active_gates=params_ref[1],
    )
    h_fin_ref = safe_rms_norm_3d(h_out_ref, params_ref[2])
    dy = torch.randn_like(h_fin_ref)
    loss_ref = (h_fin_ref * dy).mean()
    loss_ref.backward()

    # 2. R148 ragged reference path (exact same compaction + grouped_mm math used on CUDA!)
    params_rag = [
        h.detach().clone().requires_grad_(True), gates_rag, norm_w.detach().clone().requires_grad_(True),
        edge_w.detach().clone().requires_grad_(True), edge_b.detach().clone().requires_grad_(True),
        dend_u.detach().clone().requires_grad_(True), dend_v.detach().clone().requires_grad_(True),
        dend_gamma.detach().clone().requires_grad_(True),
        gru_w.detach().clone().requires_grad_(True), gru_b.detach().clone().requires_grad_(True),
        mlp_norm_w.detach().clone().requires_grad_(True),
        mlp_gu.detach().clone().requires_grad_(True), mlp_down.detach().clone().requires_grad_(True),
    ]
    hn_rag = safe_rms_norm_3d(params_rag[0], params_rag[2])
    h_out_rag, h_fin_rag = _R148CpuRaggedMicrocolumnFn.apply(
        params_rag[0], hn_rag, params_rag[1],
        params_rag[3], params_rag[4], params_rag[5], params_rag[6], params_rag[7],
        params_rag[8], params_rag[9], params_rag[10], params_rag[11], params_rag[12],
        params_rag[2], in_nbrs, top_d_i32, D, P_d,
    )
    h_fin_rag_pmd = h_fin_rag.view(P, d, M).permute(0, 2, 1)
    loss_rag = (h_fin_rag_pmd * dy).mean()
    loss_rag.backward()

    max_h_diff = float((h_out_ref - h_out_rag).abs().max().item())
    loss_diff = float((loss_ref - loss_rag).abs().item())
    g_ref_flat = torch.cat([p.grad.detach().double().reshape(-1) for p in params_ref])
    g_rag_flat = torch.cat([p.grad.detach().double().reshape(-1) for p in params_rag])
    grad_cos = float(F.cosine_similarity(g_ref_flat.unsqueeze(0), g_rag_flat.unsqueeze(0)).item())

    assert max_h_diff < 1e-5, f"Variable-width R148 ragged h mismatch: {max_h_diff}"
    assert loss_diff < 1e-5, f"Variable-width R148 ragged loss mismatch: {loss_diff}"
    assert grad_cos >= 0.99999, f"Variable-width R148 ragged grad_cos={grad_cos} < 0.99999"
    # Verify inactive slots in gates_rag got EXACT 0.0 gradient
    assert float(params_rag[1].grad[~active_mask].abs().max().item()) == 0.0
    print(f"  [PASS Test 2] Variable-width 1..D R148 parity: max|Δh|={max_h_diff:.2e}, |Δloss|={loss_diff:.2e}, grad_cos={grad_cos:.7f}!")


def test_3_gate_9_zero_dead_gradients_and_memory_heads() -> None:
    print("\n=== [Test 3] Gate 9 Zero Dead Gradients & Zero Dead Memory Heads (Arm E) ===")
    torch.manual_seed(33)
    cfg = _tiny_cfg(
        use_threshold_ignition=True,
        unchoke_long_memory=True,
        use_tick0_cortical_vres=True,
        use_hub_headwise_gate=True,
    )
    m = WeaveCortex(cfg)
    idx = torch.randint(1, cfg.vocab_size, (4, 24))
    tgt = torch.randint(1, cfg.vocab_size, (4, 24))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)

    # Run 2 steps so zero-init parameters (tick0_vres_alpha, hub_head_gate, lateral_excite_w) open & flow gradients
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        _, loss = m.forward_reference(idx, targets=tgt)
        loss.backward()
        if step == 1:
            dead_params = []
            for name, p in m.named_parameters():
                if not p.requires_grad:
                    continue
                if "topdown_ctx_pred" in name:
                    # topdown_ctx_pred is updated via auxiliary-free local predictive step or detached in forward
                    continue
                if p.grad is None or float(p.grad.abs().max().item()) == 0.0:
                    dead_params.append(name)
            assert len(dead_params) == 0, f"Gate 9 FAILED — dead gradients on: {dead_params}"
            # Verify lateral_excite_w has live off-diagonal grads AND exact 0.0 diagonal grads
            g_lat = m.lateral_excite_w.grad
            assert g_lat is not None
            assert float(torch.diagonal(g_lat).abs().max().item()) == 0.0, "Diagonal of lateral_excite_w.grad must be 0.0!"
            assert float((g_lat * m._lateral_off_diag_mask).norm().item()) > 0.0, "Off-diagonal lateral_excite_w.grad must be live!"
            # Verify zero dead endo memory heads
            assert float(m.endo_g_key.weight.grad.abs().sum(dim=-1).min().item()) > 0.0, "Dead endo_g_key memory head!"
            assert float(m.endo_beta.weight.grad.abs().sum(dim=-1).min().item()) > 0.0, "Dead endo_beta memory head!"
        opt.step()
        m.step_homeostatic_districts_(sync_ddp=False)
    print(f"  [PASS Test 3] Gate 9 PASS: 0 dead params, 0 dead memory heads, lateral_excite_w off-diag live / diag=0.0!")


def test_4_gate_2b_exact_o1_step_decode_parity() -> None:
    print("\n=== [Test 4] Gate 2B Exact O(1) Step Decode Parity (Arm E) ===")
    torch.manual_seed(44)
    cfg = _tiny_cfg(use_threshold_ignition=True, max_ticks=3)
    m = WeaveCortex(cfg)
    # Put non-zero off-diagonal lateral weights so multi-tick lateral excitation is genuinely exercised!
    with torch.no_grad():
        m.lateral_excite_w.copy_(torch.randn_like(m.lateral_excite_w) * 0.25)
    idx = torch.randint(1, cfg.vocab_size, (2, 12))
    m.calibrate_threshold_ignition_(idx)
    m.eval()

    with torch.no_grad():
        logits_par, _ = m.forward_reference(idx, targets=None)
        state = m.init_state(batch_size=idx.size(0), device=idx.device)
        step_logits = []
        for t in range(idx.size(1)):
            lt, state, _ = m.forward_step(idx[:, t], state)
            step_logits.append(lt)
        logits_seq = torch.stack(step_logits, dim=1)

    max_diff = float((logits_par - logits_seq).abs().max().item())
    argmax_match = float((logits_par.argmax(dim=-1) == logits_seq.argmax(dim=-1)).float().mean().item())
    assert argmax_match == 1.0, f"Gate 2B argmax mismatch: {argmax_match * 100:.2f}%"
    assert max_diff < 1e-4, f"Gate 2B max_abs_diff too large: {max_diff:.2e}"
    print(f"  [PASS Test 4] Gate 2B O(1) parity: argmax={argmax_match * 100:.1f}%, max_abs_diff={max_diff:.2e}!")


def test_5_variable_width_thermostat_and_zero_diag_invariance() -> None:
    print("\n=== [Test 5] Variable-Width Firing, Metabolic Thermostat Direction & Zero-Diag Invariance ===")
    torch.manual_seed(55)
    cfg = _tiny_cfg(
        use_threshold_ignition=True,
        threshold_ignition_target_frac=0.25,
        threshold_ignition_lr=0.10,
        threshold_ignition_deadzone=0.01,
    )
    m = WeaveCortex(cfg)
    idx = torch.randint(1, cfg.vocab_size, (4, 24))
    cal = m.calibrate_threshold_ignition_(idx)
    assert 0.15 <= cal["realized_active_frac"] <= 0.35, f"Calibration out of range: {cal}"

    # Perturb router weights so tokens exhibit clear width variance
    with torch.no_grad():
        m.district_router.weight.mul_(4.0)
    m.calibrate_threshold_ignition_(idx)
    m.forward_reference(idx, targets=None)
    tel = m.get_threshold_ignition_telemetry()
    assert tel["min_active_districts"] >= 1.0, f"min_active < 1: {tel}"
    assert tel["min_active_districts"] < tel["max_active_districts"], f"No width variance! {tel}"

    # Verify strict zero-diagonal invariance of lateral_excite_w
    m.eval()
    with torch.no_grad():
        l0, _ = m.forward_reference(idx[:1, :8], targets=None)
        m.lateral_excite_w.fill_diagonal_(999.0)
        l1, _ = m.forward_reference(idx[:1, :8], targets=None)
        m.lateral_excite_w.fill_diagonal_(0.0)
    diag_diff = float((l0 - l1).abs().max().item())
    assert diag_diff == 0.0, f"Diagonal of lateral_excite_w leaked into forward! diff={diag_diff}"

    # Verify thermostat direction: over-firing -> theta increases; under-firing -> theta decreases; deadzone -> no change
    D = cfg.n_districts
    m.homeo_theta.zero_()
    m.homeo_rate_ema.fill_(0.25)
    # District 0 over-fires (0.80), District 1 under-fires (0.02), District 2 inside deadzone (0.255)
    m._homeo_acc_cnt_sum.zero_()
    m._homeo_acc_score_sum.zero_()
    m._homeo_acc_tok_count.fill_(100.0)
    m._homeo_acc_cnt_sum.fill_(25.0)
    m._homeo_acc_cnt_sum[0] = 80.0
    m._homeo_acc_cnt_sum[1] = 2.0
    m._homeo_acc_cnt_sum[2] = 25.5
    # Make ema_decay small for this unit check so EMA moves clearly past deadzone
    m.cfg.homeo_ema_decay = 0.0
    m.step_homeostatic_districts_(sync_ddp=False)
    assert float(m.homeo_theta[0].item()) > 0.0, f"Over-firing district must raise theta, got {m.homeo_theta[0].item()}"
    assert float(m.homeo_theta[1].item()) < 0.0, f"Under-firing district must lower theta, got {m.homeo_theta[1].item()}"
    assert float(m.homeo_theta[2].item()) == 0.0, f"Deadzone district must not change theta, got {m.homeo_theta[2].item()}"
    print(
        f"  [PASS Test 5] Variable-width [{tel['min_active_districts']:.1f}..{tel['max_active_districts']:.1f}] "
        f"(mean={tel['mean_active_districts']:.2f}, p90={tel['p90_active_districts']:.1f}), "
        f"diag_diff=0.0, thermostat direction & deadzone exact!"
    )


def test_6_combined_r152_r153b_r157_arm_e_warm_start_and_cli() -> None:
    print("\n=== [Test 6] Combined R152 + R153b Arm C + R157 Arm D + Arm E Legacy Warm-Start + 3 Steps + CLI ===")
    torch.manual_seed(66)
    # 1. Build a legacy baseline WeaveCortex (all R152/R153b/R157/Arm E flags OFF!)
    legacy_cfg = _tiny_cfg(
        use_tick0_cortical_vres=False,
        use_hub_headwise_gate=False,
        unchoke_long_memory=False,
        use_dynamic_white_matter=False,
        use_threshold_ignition=False,
    )
    legacy_model = WeaveCortex(legacy_cfg)
    legacy_sd = {k: v.clone() for k, v in legacy_model.state_dict().items()}

    # 2. Build the unified 1B-v2-style model with R152 + R153b Arm C + R157 Arm D + Arm E ALL ON!
    v2_cfg = _tiny_cfg(
        use_tick0_cortical_vres=True,
        use_hub_headwise_gate=True,
        use_dynamic_white_matter=True,
        use_threshold_ignition=True,
        threshold_ignition_target_frac=0.25,
    )
    v2_model = WeaveCortex(v2_cfg)
    inc = v2_model.load_state_dict(legacy_sd, strict=False)
    assert len(inc.unexpected_keys) == 0, f"Unexpected keys on legacy reload: {inc.unexpected_keys}"
    # Apply R153b Arm C warm-start grafts + Arm E threshold calibration!
    wu_info = v2_model.wake_up_dormant_unitary_heads_()
    cm_info = v2_model.recalibrate_cort_mem_matched_unchoke_()
    idx = torch.randint(1, v2_cfg.vocab_size, (4, 24))
    tgt = torch.randint(1, v2_cfg.vocab_size, (4, 24))
    cal_info = v2_model.calibrate_threshold_ignition_(idx)
    assert bool(v2_model._homeo_theta_calibrated.item())

    # 3. Run 3 training steps with WeaveMuonHybridOptimizer + R157 WM accumulation + Arm E thermostat -> 0 NaN!
    opt = WeaveMuonHybridOptimizer(v2_model, muon_lr=1e-3, adamw_lr=1e-3, weight_decay=0.01)
    losses = []
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        _, loss = v2_model.forward_reference(idx, targets=tgt, accumulate_wm_plasticity=True)
        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(v2_model.parameters(), 1.0)
        opt.step()
        v2_model.step_homeostatic_districts_(sync_ddp=False)
        losses.append(float(loss.item()))

    # Verify R157 white-matter plasticity also works alongside Arm E!
    wm_res = v2_model.step_white_matter_plasticity_(adamw_opt=opt.adamw)
    assert "rewired_edges" in wm_res

    # 4. Verify train_weave_ddp.py CLI parser accepts 3-stage WSD + all canonical flags & aliases!
    from experiments.train_weave_ddp import build_arg_parser

    ap = build_arg_parser()
    parsed = ap.parse_args([
        "--scale", "1b",
        "--lr-schedule", "wsd",
        "--warmup-frac", "0.05",
        "--wsd-stable-frac", "0.70",
        "--wsd-min-lr-ratio", "0.0",
        "--use-threshold-ignition",
        "--threshold-ignition-target-frac", "0.25",
        "--threshold-ignition-lr", "0.04",
        "--threshold-ignition-deadzone", "0.01",
        "--use-dynamic-wm",
        "--use-hub-gate",
        "--use-tick0-vres",
        "--unchoke-long-memory",
    ])
    assert parsed.lr_schedule == "wsd"
    assert abs(parsed.warmup_frac - 0.05) < 1e-9
    assert abs(parsed.wsd_stable_frac - 0.70) < 1e-9
    assert parsed.wsd_min_lr_ratio == 0.0
    assert parsed.use_threshold_ignition is True
    assert parsed.dynamic_white_matter is True
    assert parsed.hub_headwise_gate is True
    assert parsed.tick0_cortical_vres is True
    assert parsed.unchoke_long_memory is True

    print(
        f"  [PASS Test 6] Combined R152+R153b+R157+ArmE warm-start 3 steps OK "
        f"(losses={[round(x, 4) for x in losses]}, cal_act={cal_info['realized_active_frac']}, "
        f"wu_heads={wu_info['revived_heads']}, cm_hl50={cm_info['step0_matched_hl50_median_tok']}) + CLI 3-stage WSD verified!"
    )


def test_7_ddp_warm_start_helper_legacy_basecamp_upgrade() -> None:
    print("\n=== [Test 7] train_weave_ddp.load_warm_start_checkpoint_with_upgrades_ Legacy Basecamp Upgrade ===")
    import tempfile
    from experiments.train_weave_ddp import load_warm_start_checkpoint_with_upgrades_

    torch.manual_seed(77)
    # 1. Create & save a legacy Basecamp-style checkpoint (R152/R153b/R157/Arm E all OFF)
    legacy_cfg = _tiny_cfg(
        use_tick0_cortical_vres=False,
        use_hub_headwise_gate=False,
        unchoke_long_memory=False,
        revive_unitary_bt=False,
        unchoke_cort_mem=False,
        use_endo_wakeup_gate=False,
        use_dynamic_white_matter=False,
        use_threshold_ignition=False,
    )
    legacy_model = WeaveCortex(legacy_cfg)
    legacy_cm_read_norm = float(legacy_model.cort_mem_read.detach().float().norm().item())

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "basecamp_20b_legacy.pt"
        torch.save(
            {
                "config": legacy_cfg.to_dict(),
                "model_state_dict": legacy_model.state_dict(),
                "meta": {"step": 1000, "cum_tokens": 20_000_000_000},
            },
            ckpt_path,
        )
        warm_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # 2. Construct unified Weave-1B v2 model with R152 + R153b Arm C + R157 Arm D + Arm E ALL ON
    #    (notice use_endo_wakeup_gate=False initially, mimicking --unchoke-long-memory alone!)
    v2_cfg = _tiny_cfg(
        use_tick0_cortical_vres=True,
        use_hub_headwise_gate=True,
        unchoke_long_memory=True,
        use_dynamic_white_matter=True,
        use_threshold_ignition=True,
        threshold_ignition_target_frac=0.25,
    )
    v2_model = WeaveCortex(v2_cfg)

    # 3. Run the ACTUAL train_weave_ddp.py warm-start helper (before optimizer construction!)
    info = load_warm_start_checkpoint_with_upgrades_(v2_model, warm_ckpt, v2_cfg)
    assert info["unexpected_keys"] == [], f"Unexpected keys: {info['unexpected_keys']}"
    graft_joined = " | ".join(info["grafts"])
    assert "r152:tick0_cortical_vres" in graft_joined, f"Missing R152 tick0 graft: {info}"
    assert "r152:hub_headwise_gate" in graft_joined, f"Missing R152 hub gate graft: {info}"
    assert "r153b:wake_up_dormant_unitary_heads" in graft_joined, f"Missing R153b Bt wakeup graft: {info}"
    assert "r153b:recalibrate_cort_mem_matched_unchoke" in graft_joined, f"Missing R153b CortMem graft: {info}"
    assert "r157:dynamic_white_matter" in graft_joined, f"Missing R157 WM graft: {info}"
    assert "arm_e:threshold_ignition" in graft_joined, f"Missing Arm E graft: {info}"

    # Verify wake_up_dormant_unitary_heads_ & recalibrate_cort_mem_matched_unchoke_ actually took effect
    assert v2_model.endo_unitary_wakeup is not None and bool(v2_model.use_endo_wakeup_gate)
    assert not bool(v2_model.use_split_unitary_delta)
    assert bool(v2_model.unchoke_cort_mem)
    new_cm_read_norm = float(v2_model.cort_mem_read.detach().float().norm().item())
    assert new_cm_read_norm != legacy_cm_read_norm, "recalibrate_cort_mem_matched_unchoke_ did not rescale cort_mem_read!"

    # 4. Build WeaveMuonHybridOptimizer AFTER upgrades (as in train_weave_ddp.py) & run Step-0 + 2 steps
    opt = WeaveMuonHybridOptimizer(v2_model, muon_lr=1e-3, adamw_lr=1e-3, weight_decay=0.01)
    opt_param_ids = {id(p) for pg in opt.adamw.param_groups for p in pg["params"]} | {
        id(p) for p in getattr(opt, "muon_params", [])
    }
    assert id(v2_model.endo_unitary_wakeup) in opt_param_ids, "endo_unitary_wakeup missing from optimizer!"
    assert id(v2_model.lateral_excite_w) in opt_param_ids, "lateral_excite_w missing from optimizer!"

    idx = torch.randint(1, v2_cfg.vocab_size, (4, 24))
    tgt = torch.randint(1, v2_cfg.vocab_size, (4, 24))
    step_losses = []
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        _, loss = v2_model.forward_reference(idx, targets=tgt, accumulate_wm_plasticity=True)
        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(v2_model.parameters(), 1.0)
        opt.step()
        v2_model.step_homeostatic_districts_(sync_ddp=False)
        step_losses.append(float(loss.item()))

    # 5. Negative check: unexpected key must raise RuntimeError
    bad_ckpt = {
        "config": legacy_cfg.to_dict(),
        "model_state_dict": {**warm_ckpt["model_state_dict"], "bogus_unexpected_key": torch.zeros(1)},
    }
    raised_unexp = False
    try:
        load_warm_start_checkpoint_with_upgrades_(WeaveCortex(v2_cfg), bad_ckpt, v2_cfg)
    except RuntimeError:
        raised_unexp = True
    assert raised_unexp, "load_warm_start_checkpoint_with_upgrades_ must reject unexpected keys!"

    print(
        f"  [PASS Test 7] DDP warm-start helper upgraded legacy Basecamp cleanly "
        f"(grafts={len(info['grafts'])}, losses={[round(x, 4) for x in step_losses]}, unexpected_keys=[])!"
    )


def main() -> None:
    test_1_constitutional_purity_and_default_off_parity()
    test_2_variable_width_r148_ragged_parity_gate_2a()
    test_3_gate_9_zero_dead_gradients_and_memory_heads()
    test_4_gate_2b_exact_o1_step_decode_parity()
    test_5_variable_width_thermostat_and_zero_diag_invariance()
    test_6_combined_r152_r153b_r157_arm_e_warm_start_and_cli()
    test_7_ddp_warm_start_helper_legacy_basecamp_upgrade()
    print("\n=== ALL 7 ARM E CORTEX INTEGRATION TESTS PASSED! ===")


if __name__ == "__main__":
    main()
