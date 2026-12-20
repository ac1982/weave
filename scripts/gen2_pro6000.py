"""Launch the existing DDP trainer with the verified Gen 2 execution settings.

Run from the repository root via
    torchrun --standalone --nproc-per-node=1 --module scripts.gen2_pro6000 <trainer args>
or python -m scripts.gen2_pro6000 <trainer args> for one process.

Supply the Cortex v3.2 Gen 2 recipe explicitly, e.g. --generation gen2 (or --scale 1.5b
--max-ticks 4 --allometric-ffn-mode slim_fast_fat_slow --use-threshold-ignition).
The measured batch shape is --micro-bsz 1 --seq-len 2048. The launcher leaves
training arguments, batch sizes, data paths and checkpoint handling to the trainer.
"""
import os


PROFILE = {
    "WEAVE_GEN2_PRO6000": "1",
    "WEAVE_DISABLE_R148_RAGGED": "0",
    "WEAVE_R148_MODE": "2",
    "WEAVE_REGIONAL_COMPILE": "regional_static",
    "WEAVE_REGIONAL_COMPILE_MODE": "regional_static",
    "WEAVE_COMPILE_MUON": "1",
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
    "WEAVE_R168_DEND": "1",
    "WEAVE_R169_POST": "1",
    "WEAVE_R169_STATE": "1",
    "WEAVE_R169_GMM": "1",
    "WEAVE_R170_DW": "1",
    "WEAVE_R170_WIDE": "1",
    "WEAVE_R171_CSR": "1",
}
GPU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"


SUPPORTED_RUNTIMES = (
    (GPU, (12, 0), "2.9.1+cu128", "12.8", "3.5.1"),
    (GPU, (12, 0), "2.14.1+cu130", "13.0", "3.8.0"),
)


def check_runtime(name, capability, torch_version, cuda_version, triton_version):
    actual = (name, capability, torch_version, cuda_version, triton_version)
    if actual not in SUPPORTED_RUNTIMES:
        raise RuntimeError(f"Gen 2 PRO 6000 requires one of {SUPPORTED_RUNTIMES}, got {actual}")


def check_config(args, cfg):
    """Check the final resolved config, including any checkpoint-sourced geometry."""
    if args.scale != "1.5b" or args.target_params not in (None, 1_500_000_000):
        raise ValueError("Gen 2 requires --generation gen2 or --scale 1.5b")
    expected = dict(
        vocab_size=24576, num_columns=1280, nodes_per_layer=80, d_node=256,
        d_sym=512, d_int=256, n_districts=64, k_active_districts=16, k_grown_neurons=128,
        col_align_dim=64, dend_rank=64, d_ff=768, max_ticks=4,
        allometric_ffn_mode="slim_fast_fat_slow", use_safe_fp8=False,
        use_threshold_ignition=True, use_normed_dist_feat=True,
        use_epistemic_homeo_skimming=True, bionic_skim_eps=0.0,
        use_macrocolumn_shared_ffn=False, use_cortical_wave_cadence=False,
        use_hierarchical_slow_clock=False,
    )
    wrong = [f"{k}={getattr(cfg, k)!r} (need {v!r})" for k, v in expected.items() if getattr(cfg, k) != v]
    if wrong:
        raise ValueError("Unsupported R170 Gen 2 configuration: " + ", ".join(wrong))
    geom = cfg.resolve_allometric_ffn_geometry()
    if tuple(geom[k] for k in ("p_fast", "p_slow", "d_ff_fast", "d_ff_slow")) != (320, 960, 384, 896):
        raise ValueError(f"Unsupported Gen 2 FFN geometry: {geom}")


def validate(args, cfg, device):
    """Per-rank guard after the trainer has selected its device and read its config."""
    import torch
    import triton
    from weave.kernels import fused_tick, r148_ragged
    from weave.optim import muon_hybrid

    if device.type != "cuda":
        raise RuntimeError("Gen 2 PRO 6000 requires a CUDA device")
    name = torch.cuda.get_device_name(device)
    check_runtime(name, torch.cuda.get_device_capability(device), torch.__version__,
                  torch.version.cuda, triton.__version__)
    check_config(args, cfg)
    if not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction:
        raise RuntimeError("BF16 reduction mode differs from the validated grouped matmul build")
    for key, value in PROFILE.items():
        if os.getenv(key) != value:
            raise RuntimeError(f"Gen 2 requires {key}={value}, launch via scripts.gen2_pro6000")
    for key in ("TORCHDYNAMO_DISABLE", "TORCH_COMPILE_DISABLE"):
        if os.getenv(key, "").strip().lower() in ("1", "true", "yes"):
            raise RuntimeError(f"Compilation disabled by {key}")
    if (fused_tick.get_regional_compile_mode() != "regional_static"
            or fused_tick._COMPILED_PRECORTICAL_PRE_HUB is fused_tick._precortical_pre_hub_raw
            or fused_tick._COMPILED_TICK_CTRL_AND_L0 is fused_tick._tick_ctrl_and_l0_raw
            or muon_hybrid._COMPILED_ZEROPOWER_NS5_CORE is muon_hybrid._zeropower_ns5_5step_core):
        raise RuntimeError("Gen 2 requires regional_static and compiled Muon")
    if r148_ragged.can_use_r148_ragged(device, False, False, 256, 384, 64, True, 896) != 2:
        raise RuntimeError("Gen 2 requires R148 mode 2")
    print(f"[Gen 2] {device} {name} R171 CSR on, regional_static, compiled Muon", flush=True)


def main():
    # Inductor reads its configuration on import. Leave argv and rank selection to the trainer.
    os.environ.update(PROFILE)
    from experiments import train_weave_ddp
    train_weave_ddp.main()


if __name__ == "__main__":
    main()
