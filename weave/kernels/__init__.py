r"""Weave R117 v9 Triton & Fused Kernel Submodules (`weave.kernels`)."""

from weave.kernels.common import (
    HAS_TRITON,
    _get_route_side_resources,
    _is_pre_ampere,
    fast_tc_spatial_hub_scan,
)
from weave.kernels.cortical_step import (
    _R117ExactCorticalStepFn,
    _R117ExactCorticalStepWithNormFn,
)
from weave.kernels.cut_ce import (
    _R117CutCEPMDFn,
    _R117FastTop2LSEPMDFn,
    _run_r117_splitv_k8_fwd,
)
from weave.kernels.decode_engine import WeaveDecodeEngine
from weave.kernels.forward_loss import weave_pure_r117_turbo_forward_loss
from weave.kernels.fused_tick import (
    _R117FusedTickFn,
    _apply_hoisted_wy_hop,
    _halting_qt_raw,
    _precortical_post_hub_raw,
    _precortical_pre_hub_raw,
    _prepare_hoisted_wy_pack,
    _r117_v4_cortical_step_with_norm,
    _r117_v5_fused_tick,
    _safe_fp8_or_bf16_bmm,
    _supports_triton_fp8_3d,
    _tick_ctrl_and_l0_raw,
)
from weave.kernels.mirror_cortmem import (
    _TritonFusedCortMemBlockFn,
    _TritonFusedCortMemScanFn,
    _TritonMirrorScatterPMDFn,
)
from weave.kernels.precortical_norm import (
    _TritonFusedAxonL0NormFn,
    _TritonFusedBgL0InitFn,
    _TritonMultiTickWeightedSum4PMDFn,
    _TritonSafeRMSNormToPMDFn,
    _TritonZeroAddDistFeatFn,
)
from weave.kernels.r148_ragged import (
    get_r148_mode,
    set_r148_mode,
)
from weave.kernels.spatial_hub import (
    _TritonRegisterSpatialHubScanFn,
    _compute_final_raw_hub_state,
    r117_register_spatial_hub_scan,
)

__all__ = [
    "HAS_TRITON",
    "_is_pre_ampere",
    "_get_route_side_resources",
    "fast_tc_spatial_hub_scan",
    "_TritonRegisterSpatialHubScanFn",
    "_compute_final_raw_hub_state",
    "r117_register_spatial_hub_scan",
    "_TritonMirrorScatterPMDFn",
    "_TritonFusedCortMemScanFn",
    "_TritonFusedCortMemBlockFn",
    "_TritonFusedBgL0InitFn",
    "_TritonZeroAddDistFeatFn",
    "_TritonFusedAxonL0NormFn",
    "_TritonSafeRMSNormToPMDFn",
    "_TritonMultiTickWeightedSum4PMDFn",
    "_run_r117_splitv_k8_fwd",
    "_R117FastTop2LSEPMDFn",
    "_R117CutCEPMDFn",
    "_R117ExactCorticalStepWithNormFn",
    "_R117ExactCorticalStepFn",
    "_supports_triton_fp8_3d",
    "_safe_fp8_or_bf16_bmm",
    "_R117FusedTickFn",
    "_r117_v5_fused_tick",
    "_prepare_hoisted_wy_pack",
    "_apply_hoisted_wy_hop",
    "_r117_v4_cortical_step_with_norm",
    "_tick_ctrl_and_l0_raw",
    "_precortical_pre_hub_raw",
    "_precortical_post_hub_raw",
    "_halting_qt_raw",
    "weave_pure_r117_turbo_forward_loss",
    "get_r148_mode",
    "set_r148_mode",
    "WeaveDecodeEngine",
]
