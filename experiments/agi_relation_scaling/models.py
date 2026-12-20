"""Model builders & accounting for AGI Relation Composition Scaling Cost Table."""
from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, Tuple

import torch
import torch.nn as nn

from experiments.north_south_30m.cortex_diagnostics_round2 import TOK_EOS
from experiments.north_south_30m.north_deltaproduct import (
    NorthDeltaProductLM,
    solve_north_deltaproduct_config,
)
from experiments.train_184m_gpt_yarn_ddp import (
    ModernGPTYaRN,
    ModernGPTYaRNConfig,
)
from weave.cortex import WeaveCortex, WeaveCortexConfig, compute_weave_cortex_accounting
from weave.recipe import compute_unified_gpt_yarn_recipe, compute_unified_weave_recipe

# Canonical scale targets (vocab_size=288, max_seq_len=512).
# Note: 1M tier is explicitly labeled actual ~1.53M (1m geometry P=80, d=32, d_ff=56);
#       3M tier uses 1m geometry (P=80, d=32) with FFN tuned to 3,000,000.
SCALE_TARGETS: Dict[str, int] = {
    "1M": 1_526_031,
    "3M": 3_000_000,
    "5M": 5_010_866,
    "10M": 10_428_134,
    "30M": 30_148_998,
    "80M": 80_000_000,
}

SCALE_LABELS: Dict[str, str] = {
    "1M": "1M (actual 1.53M, P80 d32)",
    "3M": "3M (actual 3.00M, P80 d32)",
    "5M": "5M (actual 5.01M, P80 d64)",
    "10M": "10M (actual 10.43M, P128 d64)",
    "30M": "30M (actual 30.15M, P416 d64)",
    "80M": "80M (R185, P256 d128)",
}


def compute_cortex_active_params_per_tok(model: WeaveCortex) -> Dict[str, Any]:
    """Canonical sparse-routing active_params_per_tok shared by Cortex v3.3 and Pure v2."""
    cfg = model.cfg
    n_params = int(sum(p.numel() for p in model.parameters()))
    ffn_params = int(
        sum(
            p.numel()
            for n, p in model.named_parameters()
            if ("mlp_gate_up" in n or "mlp_down" in n or "mlp_gu" in n)
        )
    )
    active_frac = float(cfg.k_active_districts) / float(max(1, cfg.n_districts))
    active_params = n_params - int(round(ffn_params * (1.0 - active_frac)))
    return {
        "n_params": n_params,
        "ffn_params": ffn_params,
        "active_ffn_frac": round(active_frac, 6),
        "active_params_per_tok": int(active_params),
    }


def compute_cortex_state_and_flops(model: WeaveCortex) -> Dict[str, Any]:
    """Unified theoretical accounting shared by Cortex v3.3 and Pure v2.

    - flops_per_tok: forward FLOPs/tok = compute_weave_cortex_accounting(model)["train_flops_per_token"] / 3
      (training total multiplies by 3 exactly once).
    - state_bytes_fp32: sum(x.numel() * x.element_size() for x in model.init_state(batch_size=1, dtype=torch.float32).values()).
    """
    acct = compute_weave_cortex_accounting(model)
    fwd_flops = int(round(float(acct["train_flops_per_token"]) / 3.0))
    init_st = model.init_state(batch_size=1, dtype=torch.float32)
    state_bytes = int(sum(x.numel() * x.element_size() for x in init_st.values()))
    return {
        "state_bytes_fp32": state_bytes,
        "flops_per_tok": fwd_flops,
        "accounting_basis": "theoretical_estimate",
    }


def _solve_dff(base_kw: Dict[str, Any], target_params: int) -> int:
    """Match the resolved Cortex architecture after enabling the v3.3 options."""
    # Count fixed costs on a real module. The recipe estimate misses some v3.3 organs.
    with torch.random.fork_rng(devices=[]):
        reference = WeaveCortex(WeaveCortexConfig(**base_kw))
        info = compute_cortex_active_params_per_tok(reference)
    fixed = info["n_params"] - info["ffn_params"]
    step = 4 * 3 * reference.cfg.num_columns * reference.cfg.d_node
    return 4 * max(1, round((target_params - fixed) / step))


def build_cortex_v33_T4(
    *,
    scale_tag: str,
    target_params: int,
    vocab_size: int = 288,
    max_seq_len: int = 512,
    eos_token_id: int = TOK_EOS,
    seed: int = 2026,
) -> Tuple[nn.Module, Dict[str, Any]]:
    torch.manual_seed(seed)
    recipe_scale = "1m" if scale_tag in ("1M", "3M") else scale_tag.lower()
    kw, _ = compute_unified_weave_recipe(
        scale=recipe_scale,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        max_ticks=4,
        target_params_override=None if scale_tag in ("1M", "3M") else target_params,
        align_dff_multiple=4,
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
        "eos_token_id": int(eos_token_id),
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
    kw["d_ff"] = _solve_dff(kw, target_params)
    cfg = WeaveCortexConfig(**kw)
    model = WeaveCortex(cfg)
    act = compute_cortex_active_params_per_tok(model)
    sf = compute_cortex_state_and_flops(model)
    meta = {
        "arm": "cortex_v33_T4",
        "family": "cortex",
        "version": "v3.3_T4_wmfix_purece",
        "scale_tag": scale_tag,
        "scale_label": SCALE_LABELS.get(scale_tag, scale_tag),
        **act,
        **sf,
        "use_dynamic_white_matter": bool(cfg.use_dynamic_white_matter),
        "non_l0_neurons": int((cfg.num_columns - cfg.nodes_per_layer) * cfg.d_node),
        "config": cfg.to_dict(),
    }
    return model, meta


def build_moderngpt(
    *,
    scale_tag: str,
    target_params: int,
    vocab_size: int = 288,
    max_seq_len: int = 512,
    eos_token_id: int = TOK_EOS,
    seed: int = 2026,
) -> Tuple[nn.Module, Dict[str, Any]]:
    torch.manual_seed(seed)
    recipe_scale = {"1M": "1m", "3M": "5m", "5M": "5m", "10M": "10m",
                    "30M": "30m", "80M": "80m"}[scale_tag]
    kw, _ = compute_unified_gpt_yarn_recipe(
        scale=recipe_scale,
        vocab_size=vocab_size,
        base_seq_len=256,
        max_seq_len=max(max_seq_len, 4096),
        target_params_override=target_params,
        use_sensory_stem=False,
        reset_doc_on_eos=True,
        seed=seed,
    )
    kw["eos_token_id"] = int(eos_token_id)
    kw["explicit_eval_doc_mask"] = True
    if scale_tag == "80M":
        # Preserve tied embeddings and head width 64 across the generic recipe's 80M cutoff.
        kw.update(d_model=640, n_heads=10, n_layers=14, tie_word_embeddings=True)
    # The shared recipe matches a particular Weave build, which may itself
    # exceed the requested budget. Solve against this experiment's actual target.
    d, layers = kw["d_model"], kw["n_layers"]
    fixed = vocab_size * d + d + layers * (2 * d + 4 * d * d)
    kw["d_ff"] = max(64, 16 * round((target_params - fixed) / (16 * layers * 3 * d)))
    cfg = ModernGPTYaRNConfig(**kw)
    model = ModernGPTYaRN(cfg)
    n_params = int(sum(p.numel() for p in model.parameters()))
    # KV cache state at L=128 (fp32): 2 * n_layers * n_kv_heads * head_dim * 128 * 4
    d_head = cfg.d_model // cfg.n_heads
    n_kv = int(getattr(cfg, "n_kv_heads", cfg.n_heads))
    state_bytes = int(2 * cfg.n_layers * n_kv * d_head * 128 * 4)
    # Full-module FLOPs/tok at L=128: ~2 * n_params + 4 * n_layers * d_model * 128
    flops_per_tok = int(2 * n_params + 4 * cfg.n_layers * cfg.d_model * 128)
    meta = {
        "arm": "moderngpt",
        "family": "moderngpt",
        "version": f"ModernGPT_YaRN_L{cfg.n_layers}",
        "scale_tag": scale_tag,
        "scale_label": SCALE_LABELS.get(scale_tag, scale_tag),
        "n_params": n_params,
        "active_params_per_tok": n_params,
        "state_bytes_fp32": state_bytes,
        "flops_per_tok": flops_per_tok,
        "accounting_basis": "theoretical_estimate",
        "config": cfg.__dict__.copy(),
    }
    return model, meta


def build_north_dp(
    *,
    scale_tag: str,
    target_params: int,
    vocab_size: int = 288,
    max_seq_len: int = 512,
    eos_token_id: int = TOK_EOS,
    seed: int = 2026,
) -> Tuple[nn.Module, Dict[str, Any]]:
    torch.manual_seed(seed)
    geom = {
        "1M": (128, 2, 4),
        "3M": (192, 3, 6),
        "5M": (192, 3, 6),
        "10M": (256, 4, 8),
        "30M": (384, 6, 10),
        "80M": (576, 9, 14),
    }[scale_tag]
    d_model, n_heads, n_layers = geom
    cfg = solve_north_deltaproduct_config(
        target_params=target_params,
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        tie_word_embeddings=True,
        max_seq_len=max_seq_len,
        seed=seed,
    )
    model = NorthDeltaProductLM(cfg)
    n_params = int(sum(p.numel() for p in model.parameters()))
    d_head = d_model // n_heads
    # Preserve d_head=64 for the CUDA WY path. Include the causal Q,K1,K2,V buffers.
    state_bytes = 4 * n_layers * (n_heads * d_head**2 + 4 * d_model * max(0, cfg.conv_kernel - 1))
    # Full-module FLOPs/tok: 2 * n_params + DeltaProduct state update (6 * n_layers * n_heads * d_head^2)
    flops_per_tok = int(2 * n_params + 12 * n_layers * n_heads * d_head * d_head)
    meta = {
        "arm": "north_dp",
        "family": "north_dp",
        "version": f"NorthDeltaProduct_L{n_layers}",
        "scale_tag": scale_tag,
        "scale_label": SCALE_LABELS.get(scale_tag, scale_tag),
        "n_params": n_params,
        "active_params_per_tok": n_params,
        "state_bytes_fp32": state_bytes,
        "flops_per_tok": flops_per_tok,
        "accounting_basis": "theoretical_estimate",
        "config": cfg.__dict__.copy(),
    }
    return model, meta


BUILTIN_FACTORIES: Dict[str, Callable[..., Tuple[nn.Module, Dict[str, Any]]]] = {
    "cortex_v33_T4": build_cortex_v33_T4,
    "moderngpt": build_moderngpt,
    "north_dp": build_north_dp,
}


def load_custom_factory(spec: str) -> Tuple[str, Callable[..., Tuple[nn.Module, Dict[str, Any]]]]:
    """Parses 'arm_tag=module.path:fn_name' and returns (arm_tag, callable)."""
    if "=" not in spec or ":" not in spec.split("=", 1)[1]:
        raise ValueError(f"Invalid --custom-arm spec '{spec}'; expected 'arm_tag=module.path:fn_name'")
    arm_tag, mod_fn = spec.split("=", 1)
    mod_name, fn_name = mod_fn.rsplit(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name)
    return arm_tag.strip(), fn
