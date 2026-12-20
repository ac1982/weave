"""Cortex v3 recipe construction and checkpoint configuration compatibility."""

from __future__ import annotations

import argparse
from typing import Any, Dict, Sequence, Tuple

from weave.cortex import WeaveCortexConfig


def build_weave_cfg_and_sched(args: argparse.Namespace, use_sens: bool) -> Tuple[WeaveCortexConfig, Dict[str, Any]]:
    scale_lc = str(args.scale).strip().lower()
    live_mem_presets = {
        "r122_sweet": (5, 32, 128),
        "balanced_200kb": (6, 32, 192),
        "flagship_235kb": (8, 32, 256),
        "expanded_300kb": (8, 64, 256),
    }
    n_endo_ov, m_hub_ov, d_hub_ov = args.n_endo, args.m_hub, args.d_hub
    if scale_lc == "184m" and args.live_mem in live_mem_presets:
        p_ke, p_mh, p_dh = live_mem_presets[args.live_mem]
        if n_endo_ov is None:
            n_endo_ov = p_ke
        if m_hub_ov is None:
            m_hub_ov = p_mh
        if d_hub_ov is None:
            d_hub_ov = p_dh
    cfg_out, sched_out = WeaveCortexConfig.from_unified_scale(
        scale=scale_lc,
        vocab_size=args.vocab_size,
        max_seq_len=max(4096, args.seq_len, int(args.seq_len_after_switch)),
        max_ticks=args.max_ticks,
        target_params_override=args.target_params,
        use_sensory_stem=use_sens,
        use_inter_tick_cort_mem=bool(args.inter_tick_cort_mem),
        cort_mem_max_decay=float(args.cort_mem_max_decay),
        use_damped_homeostasis=bool(args.damped_homeostasis),
        use_macrocolumn_shared_ffn=bool(args.macrocolumn_shared_ffn),
        use_hub_qk_norm=bool(getattr(args, "hub_qk_norm", False)),
        k_active_districts_override=args.k_active_districts,
        k_grown_override=args.k_grown_neurons,
        n_districts_override=getattr(args, "n_districts", None),
        target_active_frac=getattr(args, "target_active_frac", None),
        nodes_per_layer_override=getattr(args, "nodes_per_layer", None),
        col_align_dim_override=getattr(args, "col_align_dim", None),
        d_cort_mem_override=getattr(args, "d_cort_mem", None),
        allometric_ffn_mode=str(getattr(args, "allometric_ffn_mode", "uniform")),
        allometric_fast_frac=float(getattr(args, "allometric_fast_frac", 0.25)),
        allometric_fast_dff_ratio=float(getattr(args, "allometric_fast_dff_ratio", 0.50)),
        use_safe_fp8=args.use_safe_fp8,
        align_dff_multiple=(
            int(args.align_dff_multiple)
            if getattr(args, "align_dff_multiple", None) is not None
            else (32 if args.use_safe_fp8 else None)
        ),
        d_ff_override=args.d_ff,
        n_endo_override=n_endo_ov,
        m_hub_override=m_hub_ov,
        d_hub_override=d_hub_ov,
        logit_reversal_softcap=float(args.logit_reversal_softcap),
        voltage_gain_max=float(args.voltage_gain_max),
        use_epistemic_homeo_skimming=bool(args.epistemic_homeo_skimming),
        skim_homeo_min_rate=float(args.skim_homeo_min_rate),
        skim_homeo_max_rate=float(args.skim_homeo_max_rate),
        use_cortical_wave_cadence=bool(getattr(args, "wave_cadence", False)),
        wave_k_active_intra=int(getattr(args, "wave_k_active_intra", 0)),
        wave_max_ascii_bytes=int(getattr(args, "wave_max_ascii_bytes", 4)),
        wave_hard_cap_bytes=int(getattr(args, "wave_hard_cap_bytes", 4)),
        use_hierarchical_slow_clock=bool(getattr(args, "hierarchical_slow_clock", False)),
        slow_clock_mode=str(getattr(args, "slow_clock_mode", "surprise")),
        slow_clock_period=int(getattr(args, "slow_clock_period", 4)),
        slow_clock_fast_districts=int(getattr(args, "slow_clock_fast_districts", 0)),
        slow_clock_min_span=int(getattr(args, "slow_clock_min_span", 2)),
        slow_clock_max_span=int(getattr(args, "slow_clock_max_span", 7)),
        slow_clock_target_min=float(getattr(args, "slow_clock_target_min", 0.23)),
        slow_clock_target_max=float(getattr(args, "slow_clock_target_max", 0.27)),
        use_tick0_cortical_vres=bool(getattr(args, "tick0_cortical_vres", False)),
        use_hub_headwise_gate=bool(getattr(args, "hub_headwise_gate", False)),
        unchoke_long_memory=bool(getattr(args, "unchoke_long_memory", False)),
        revive_unitary_bt=bool(getattr(args, "revive_unitary_bt", False) or getattr(args, "unchoke_long_memory", False)),
        unchoke_cort_mem=bool(getattr(args, "unchoke_cort_mem", False) or getattr(args, "unchoke_long_memory", False)),
        endo_decoupled_kv=bool(getattr(args, "endo_decoupled_kv", False)),
        use_endo_wakeup_gate=bool(getattr(args, "endo_wakeup_gate", False)),
        use_dynamic_white_matter=bool(getattr(args, "dynamic_white_matter", False)),
        wm_plastic_slots=str(getattr(args, "wm_plastic_slots", "slot1")),
        wm_plastic_until_frac=float(getattr(args, "wm_plastic_until_frac", 0.30)),
        wm_myelination_lock=bool(getattr(args, "wm_myelination_lock", True)),
        wm_max_rewire_frac=float(getattr(args, "wm_max_rewire_frac", 0.3334)),
        wm_dead_util_thresh=float(getattr(args, "wm_dead_util_thresh", 0.14)),
        wm_birth_share=float(getattr(args, "wm_birth_share", 0.04)),
        use_threshold_ignition=bool(getattr(args, "use_threshold_ignition", False)),
        threshold_ignition_target_frac=float(getattr(args, "threshold_ignition_target_frac", 0.0)),
        threshold_ignition_lr=float(getattr(args, "threshold_ignition_lr", 0.04)),
        threshold_ignition_deadzone=float(getattr(args, "threshold_ignition_deadzone", 0.01)),
        use_ti_thermostat_v2=bool(getattr(args, "use_ti_thermostat_v2", False)),
        use_ti_resonance_gate=bool(getattr(args, "use_ti_resonance_gate", False)),
        ti_resonance_tau=float(getattr(args, "ti_resonance_tau", 0.30)),
        ti_max_active_frac=float(getattr(args, "ti_max_active_frac", 1.0)),
        use_ti_axon_wake=bool(getattr(args, "use_ti_axon_wake", False)),
        use_ti_err_ignite=bool(getattr(args, "use_ti_err_ignite", False)),
        use_ti_avalanche_lateral=bool(getattr(args, "use_ti_avalanche_lateral", False)),
        use_ti_norm_reflex=bool(getattr(args, "use_ti_norm_reflex", False)),
        ti_reflex_gain=float(getattr(args, "ti_reflex_gain", 0.0)),
        ti_reflex_deadzone=float(getattr(args, "ti_reflex_deadzone", 0.0)),
        ti_reflex_power=float(getattr(args, "ti_reflex_power", 1.0)),
        ti_reflex_mode=str(getattr(args, "ti_reflex_mode", "relu")),
        use_clean_bt_query=bool(getattr(args, "use_clean_bt_query", False)),
        use_steep_slow_bt_gate=bool(getattr(args, "use_steep_slow_bt_gate", False)),
        use_hub_sparse_threshold=bool(getattr(args, "hub_sparse_threshold", False)),
        hub_sparse_init_theta=float(getattr(args, "hub_sparse_init_theta", 0.0)),
        use_surprise_gated_write=bool(getattr(args, "use_surprise_gated_write", False)),
        surprise_write_mode=str(getattr(args, "surprise_write_mode", "both")),
        use_r160_local_readout=bool(getattr(args, "use_r160_local_readout", False)),
        r160_k_local=int(getattr(args, "r160_k_local", 512)),
        use_long_recall_slow_memory=bool(getattr(args, "use_long_recall_slow_memory", False)),
        use_bt_contextual_key=bool(getattr(args, "use_bt_contextual_key", False)),
        use_bt_head_selective_recall=bool(getattr(args, "use_bt_head_selective_recall", False)),
        use_bt_sharp_chain_heads=bool(getattr(args, "use_bt_sharp_chain_heads", False)),
        use_bt_read_ctrl=bool(getattr(args, "use_bt_read_ctrl", True)),
        use_bt_two_stage_deep_write=bool(getattr(args, "use_bt_two_stage_deep_write", True)),
        use_bt_deep_dyn_ge=bool(getattr(args, "use_bt_deep_dyn_ge", True)),
        bt_memory_mode=str(getattr(args, "bt_memory_mode", "linear")),
        reset_state_on_eos=True,
        seed=args.seed,
    )
    cfg_out.multi_pulse_k = int(args.multi_pulse_k)
    cfg_out.multi_pulse_w2 = float(args.multi_pulse_w2)
    cfg_out.multi_pulse_w3 = float(args.multi_pulse_w3)
    return cfg_out, sched_out


def explicit_option_names(argv: Sequence[str]) -> set[str]:
    """Keep complete flags, never substrings of paths or other option values."""
    return {arg.partition("=")[0] for arg in argv if arg.startswith("--") and arg != "--"}


def config_from_checkpoint(
    args: argparse.Namespace, saved_config: Dict[str, Any], argv: Sequence[str],
) -> WeaveCortexConfig:
    """Keep saved model geometry. Apply only historically supported explicit CLI overrides."""
    valid_c_fields = set(WeaveCortexConfig.__dataclass_fields__.keys())
    cfg = WeaveCortexConfig(**{k: v for k, v in saved_config.items() if k in valid_c_fields})
    raw_argv = explicit_option_names(argv)
    if "--logit-reversal-softcap" in raw_argv:
        cfg.logit_reversal_softcap = float(args.logit_reversal_softcap)
    if "--voltage-gain-max" in raw_argv:
        cfg.voltage_gain_max = float(args.voltage_gain_max)
    if "--epistemic-homeo-skimming" in raw_argv or "--no-epistemic-homeo-skimming" in raw_argv:
        cfg.use_epistemic_homeo_skimming = bool(args.epistemic_homeo_skimming)
        cfg.skim_homeo_min_rate = float(args.skim_homeo_min_rate)
        cfg.skim_homeo_max_rate = float(args.skim_homeo_max_rate)
    if "--multi-pulse-k" in raw_argv:
        cfg.multi_pulse_k = int(args.multi_pulse_k)
        cfg.multi_pulse_w2 = float(args.multi_pulse_w2)
        cfg.multi_pulse_w3 = float(args.multi_pulse_w3)
    if "--hub-qk-norm" in raw_argv or "--no-hub-qk-norm" in raw_argv:
        cfg.use_hub_qk_norm = bool(args.hub_qk_norm)
    if "--wave-cadence" in raw_argv or "--no-wave-cadence" in raw_argv:
        cfg.use_cortical_wave_cadence = bool(args.wave_cadence)
    if "--wave-k-active-intra" in raw_argv:
        cfg.wave_k_active_intra = int(args.wave_k_active_intra)
    if "--wave-max-ascii-bytes" in raw_argv:
        cfg.wave_max_ascii_bytes = int(args.wave_max_ascii_bytes)
    if "--wave-hard-cap-bytes" in raw_argv:
        cfg.wave_hard_cap_bytes = int(args.wave_hard_cap_bytes)
    if "--hierarchical-slow-clock" in raw_argv or "--no-hierarchical-slow-clock" in raw_argv:
        cfg.use_hierarchical_slow_clock = bool(args.hierarchical_slow_clock)
    if "--slow-clock-mode" in raw_argv:
        cfg.slow_clock_mode = str(args.slow_clock_mode)
    if "--slow-clock-period" in raw_argv:
        cfg.slow_clock_period = int(args.slow_clock_period)
    if "--slow-clock-fast-districts" in raw_argv:
        cfg.slow_clock_fast_districts = int(args.slow_clock_fast_districts)
    if "--slow-clock-min-span" in raw_argv:
        cfg.slow_clock_min_span = int(args.slow_clock_min_span)
    if "--slow-clock-max-span" in raw_argv:
        cfg.slow_clock_max_span = int(args.slow_clock_max_span)
    if "--slow-clock-target-min" in raw_argv:
        cfg.slow_clock_target_min = float(args.slow_clock_target_min)
    if "--slow-clock-target-max" in raw_argv:
        cfg.slow_clock_target_max = float(args.slow_clock_target_max)
    if (
        "--tick0-cortical-vres" in raw_argv
        or "--no-tick0-cortical-vres" in raw_argv
        or "--use-tick0-vres" in raw_argv
        or "--no-use-tick0-vres" in raw_argv
    ):
        cfg.use_tick0_cortical_vres = bool(args.tick0_cortical_vres)
    if (
        "--hub-headwise-gate" in raw_argv
        or "--no-hub-headwise-gate" in raw_argv
        or "--hub-head-gate" in raw_argv
        or "--no-hub-head-gate" in raw_argv
        or "--use-hub-gate" in raw_argv
        or "--no-use-hub-gate" in raw_argv
    ):
        cfg.use_hub_headwise_gate = bool(args.hub_headwise_gate)
        cfg.use_hub_head_gate = bool(args.hub_headwise_gate)
    if "--unchoke-long-memory" in raw_argv or "--no-unchoke-long-memory" in raw_argv:
        cfg.unchoke_long_memory = bool(args.unchoke_long_memory)
        cfg.revive_unitary_bt = bool(args.unchoke_long_memory)
        cfg.unchoke_cort_mem = bool(args.unchoke_long_memory)
    if "--revive-unitary-bt" in raw_argv or "--no-revive-unitary-bt" in raw_argv:
        cfg.revive_unitary_bt = bool(args.revive_unitary_bt)
    if "--unchoke-cort-mem" in raw_argv or "--no-unchoke-cort-mem" in raw_argv:
        cfg.unchoke_cort_mem = bool(args.unchoke_cort_mem)
    if "--endo-decoupled-kv" in raw_argv or "--no-endo-decoupled-kv" in raw_argv:
        cfg.endo_decoupled_kv = bool(args.endo_decoupled_kv)
    if "--endo-wakeup-gate" in raw_argv or "--no-endo-wakeup-gate" in raw_argv:
        cfg.use_endo_wakeup_gate = bool(args.endo_wakeup_gate)
    if (
        "--dynamic-white-matter" in raw_argv
        or "--no-dynamic-white-matter" in raw_argv
        or "--use-dynamic-wm" in raw_argv
        or "--no-use-dynamic-wm" in raw_argv
    ):
        cfg.use_dynamic_white_matter = bool(args.dynamic_white_matter)
    if "--wm-plastic-slots" in raw_argv:
        cfg.wm_plastic_slots = str(args.wm_plastic_slots)
    if "--wm-plastic-until-frac" in raw_argv:
        cfg.wm_plastic_until_frac = float(args.wm_plastic_until_frac)
    if "--wm-myelination-lock" in raw_argv or "--no-wm-myelination-lock" in raw_argv:
        cfg.wm_myelination_lock = bool(args.wm_myelination_lock)
    if "--wm-max-rewire-frac" in raw_argv:
        cfg.wm_max_rewire_frac = float(args.wm_max_rewire_frac)
    if "--wm-dead-util-thresh" in raw_argv:
        cfg.wm_dead_util_thresh = float(args.wm_dead_util_thresh)
    if "--wm-birth-share" in raw_argv:
        cfg.wm_birth_share = float(args.wm_birth_share)
    if (
        "--use-threshold-ignition" in raw_argv
        or "--no-use-threshold-ignition" in raw_argv
        or "--threshold-ignition" in raw_argv
        or "--no-threshold-ignition" in raw_argv
    ):
        cfg.use_threshold_ignition = bool(args.use_threshold_ignition)
    if "--threshold-ignition-target-frac" in raw_argv:
        cfg.threshold_ignition_target_frac = float(args.threshold_ignition_target_frac)
    if "--threshold-ignition-lr" in raw_argv:
        cfg.threshold_ignition_lr = float(args.threshold_ignition_lr)
    if "--threshold-ignition-deadzone" in raw_argv:
        cfg.threshold_ignition_deadzone = float(args.threshold_ignition_deadzone)
    if (
        "--use-ti-thermostat-v2" in raw_argv
        or "--no-use-ti-thermostat-v2" in raw_argv
        or "--ti-thermostat-v2" in raw_argv
        or "--no-ti-thermostat-v2" in raw_argv
    ):
        cfg.use_ti_thermostat_v2 = bool(args.use_ti_thermostat_v2)
    if (
        "--use-ti-resonance-gate" in raw_argv
        or "--no-use-ti-resonance-gate" in raw_argv
        or "--ti-resonance-gate" in raw_argv
        or "--no-ti-resonance-gate" in raw_argv
    ):
        cfg.use_ti_resonance_gate = bool(args.use_ti_resonance_gate)
    if "--ti-resonance-tau" in raw_argv:
        cfg.ti_resonance_tau = float(args.ti_resonance_tau)
    if "--ti-max-active-frac" in raw_argv:
        cfg.ti_max_active_frac = float(args.ti_max_active_frac)
    if (
        "--use-ti-axon-wake" in raw_argv
        or "--no-use-ti-axon-wake" in raw_argv
        or "--ti-axon-wake" in raw_argv
        or "--no-ti-axon-wake" in raw_argv
    ):
        cfg.use_ti_axon_wake = bool(args.use_ti_axon_wake)
    if (
        "--use-ti-err-ignite" in raw_argv
        or "--no-use-ti-err-ignite" in raw_argv
        or "--ti-err-ignite" in raw_argv
        or "--no-ti-err-ignite" in raw_argv
    ):
        cfg.use_ti_err_ignite = bool(args.use_ti_err_ignite)
    if (
        "--use-ti-avalanche-lateral" in raw_argv
        or "--no-use-ti-avalanche-lateral" in raw_argv
        or "--ti-avalanche-lateral" in raw_argv
        or "--no-ti-avalanche-lateral" in raw_argv
    ):
        cfg.use_ti_avalanche_lateral = bool(args.use_ti_avalanche_lateral)
    if (
        "--use-ti-norm-reflex" in raw_argv
        or "--no-use-ti-norm-reflex" in raw_argv
        or "--ti-norm-reflex" in raw_argv
        or "--no-ti-norm-reflex" in raw_argv
    ):
        cfg.use_ti_norm_reflex = bool(args.use_ti_norm_reflex)
    if "--ti-reflex-gain" in raw_argv:
        cfg.ti_reflex_gain = float(args.ti_reflex_gain)
    if "--ti-reflex-deadzone" in raw_argv:
        cfg.ti_reflex_deadzone = float(args.ti_reflex_deadzone)
    if "--ti-reflex-power" in raw_argv:
        cfg.ti_reflex_power = float(args.ti_reflex_power)
    if "--ti-reflex-mode" in raw_argv:
        cfg.ti_reflex_mode = str(args.ti_reflex_mode)
    if (
        "--use-clean-bt-query" in raw_argv
        or "--no-use-clean-bt-query" in raw_argv
        or "--clean-bt-query" in raw_argv
        or "--no-clean-bt-query" in raw_argv
    ):
        cfg.use_clean_bt_query = bool(args.use_clean_bt_query)
    if (
        "--use-steep-slow-bt-gate" in raw_argv
        or "--no-use-steep-slow-bt-gate" in raw_argv
        or "--steep-slow-bt-gate" in raw_argv
        or "--no-steep-slow-bt-gate" in raw_argv
    ):
        cfg.use_steep_slow_bt_gate = bool(args.use_steep_slow_bt_gate)
    if (
        "--hub-sparse-threshold" in raw_argv
        or "--no-hub-sparse-threshold" in raw_argv
        or "--use-hub-sparse-threshold" in raw_argv
        or "--no-use-hub-sparse-threshold" in raw_argv
    ):
        cfg.use_hub_sparse_threshold = bool(args.hub_sparse_threshold)
    if "--hub-sparse-init-theta" in raw_argv:
        cfg.hub_sparse_init_theta = float(args.hub_sparse_init_theta)
    if (
        "--use-surprise-gated-write" in raw_argv
        or "--no-use-surprise-gated-write" in raw_argv
        or "--surprise-gated-write" in raw_argv
        or "--no-surprise-gated-write" in raw_argv
    ):
        cfg.use_surprise_gated_write = bool(args.use_surprise_gated_write)
    if "--surprise-write-mode" in raw_argv:
        cfg.surprise_write_mode = str(args.surprise_write_mode)
    if (
        "--use-r160-local-readout" in raw_argv
        or "--no-use-r160-local-readout" in raw_argv
        or "--r160-local-readout" in raw_argv
        or "--no-r160-local-readout" in raw_argv
    ):
        cfg.use_r160_local_readout = bool(args.use_r160_local_readout)
    if "--r160-k-local" in raw_argv:
        cfg.r160_k_local = int(args.r160_k_local)
    if (
        "--use-long-recall-slow-memory" in raw_argv
        or "--no-use-long-recall-slow-memory" in raw_argv
    ):
        cfg.use_long_recall_slow_memory = bool(args.use_long_recall_slow_memory)
        if cfg.use_long_recall_slow_memory:
            cfg.cort_mem_max_decay = max(float(cfg.cort_mem_max_decay), 0.99985)
    if (
        "--use-bt-contextual-key" in raw_argv
        or "--no-use-bt-contextual-key" in raw_argv
    ):
        cfg.use_bt_contextual_key = bool(args.use_bt_contextual_key)
    if "--use-bt-head-selective-recall" in raw_argv:
        cfg.use_bt_head_selective_recall = bool(args.use_bt_head_selective_recall)
    if "--use-bt-sharp-chain-heads" in raw_argv:
        cfg.use_bt_sharp_chain_heads = bool(args.use_bt_sharp_chain_heads)
    if (
        "--use-bt-read-ctrl" in raw_argv
        or "--no-use-bt-read-ctrl" in raw_argv
    ):
        cfg.use_bt_read_ctrl = bool(args.use_bt_read_ctrl)
    if (
        "--use-bt-two-stage-deep-write" in raw_argv
        or "--no-use-bt-two-stage-deep-write" in raw_argv
    ):
        cfg.use_bt_two_stage_deep_write = bool(args.use_bt_two_stage_deep_write)
    if (
        "--use-bt-deep-dyn-ge" in raw_argv
        or "--no-use-bt-deep-dyn-ge" in raw_argv
    ):
        cfg.use_bt_deep_dyn_ge = bool(args.use_bt_deep_dyn_ge)
    if "--bt-memory-mode" in raw_argv:
        cfg.bt_memory_mode = str(args.bt_memory_mode)
    return cfg
