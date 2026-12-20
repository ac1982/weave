r"""Backward-compatible re-export shim for `weave.kernels` (`weave/weave_ops_r117_turbo.py`)."""

from __future__ import annotations

from weave.kernels.common import (  # noqa: F401
    math,
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    torch,
    nn,
    F,
    triton,
    tl,
    HAS_TRITON,
    build_csr_out_adjacency,
    fast_tc_spatial_hub_scan,
    apply_so2_phase_rotor,
    _get_pure_k_territory_csr,
    safe_rms_norm_3d,
    triton_linear_recurrence,
    _FAST_COMPILED_HUB_SCAN,
    _TritonGatePackFn,
    _get_wy_masks,
    _tc_dtype,
    apply_chunkwise_wy_hop,
    chunkwise_wy_endo_scan,
    _SM_MAJOR_CACHE,
    _ROUTE_SIDE_CACHE,
    _is_pre_ampere,
    _get_route_side_resources,
)
from weave.kernels.spatial_hub import (  # noqa: F401
    _TritonRegisterSpatialHubScanFn,
    _compute_final_raw_hub_state,
    r117_register_spatial_hub_scan,
)
from weave.kernels.mirror_cortmem import (  # noqa: F401
    _TritonMirrorScatterPMDFn,
    _TritonFusedCortMemScanFn,
    _TritonFusedCortMemBlockFn,
)
from weave.kernels.precortical_norm import (  # noqa: F401
    _TritonFusedBgL0InitFn,
    _TritonZeroAddDistFeatFn,
    _TritonFusedAxonL0NormFn,
    _TritonSafeRMSNormToPMDFn,
    _TritonMultiTickWeightedSum4PMDFn,
)
from weave.kernels.cut_ce import (  # noqa: F401
    _run_r117_splitv_k8_fwd,
    _R117FastTop2LSEPMDFn,
    _R117CutCEPMDFn,
)
from weave.kernels.cortical_step import (  # noqa: F401
    _R117ExactCorticalStepWithNormFn,
    _R117ExactCorticalStepFn,
)
from weave.kernels.fused_tick import (  # noqa: F401
    _TRITON_FP8_3D_CAP_CACHE,
    _supports_triton_fp8_3d,
    _safe_fp8_or_bf16_bmm,
    _R117FusedTickFn,
    _r117_v5_fused_tick,
    _prepare_hoisted_wy_pack,
    _apply_hoisted_wy_hop,
    _r117_v4_cortical_step_with_norm,
    _tick_ctrl_and_l0_raw,
    _COMPILED_TICK_CTRL_AND_L0,
    _precortical_pre_hub_raw,
    _precortical_post_hub_raw,
    _halting_qt_raw,
    _COMPILED_PRECORTICAL_PRE_HUB,
    _COMPILED_PRECORTICAL_POST_HUB,
    _COMPILED_HALTING_QT,
)
from weave.kernels.forward_loss import (  # noqa: F401
    weave_pure_r117_turbo_forward_loss,
)

if HAS_TRITON:
    from weave.kernels.common import (  # noqa: F401
        _csr_richclub_hn_bwd_kernel,
        _fused_3nbr_msg_bwd_rp_kernel,
        _pack_h_hn_fwd_kernel,
    )
    from weave.kernels.spatial_hub import (  # noqa: F401
        _hub_kv_chunk_summary_kernel,
        _hub_kv_chunk_fwd_kernel,
        _hub_sym_chunk_summary_kernel,
        _hub_sym_chunk_fwd_kernel,
        _hub_sym_chunk_bwd_pass1_kernel,
        _hub_sym_chunk_bwd_pass2_kernel,
        _hub_kv_chunk_bwd_pass1_kernel,
        _hub_kv_chunk_bwd_pass2_kernel,
    )
    from weave.kernels.mirror_cortmem import (  # noqa: F401
        _mirror_scatter_pmd_fwd_kernel,
        _mirror_scatter_pmd_bwd_kernel,
        _fused_cort_mem_scan_fwd_kernel,
        _fused_cort_mem_scan_bwd_kernel,
        _fused_baddbmm_k16_and_dist_fwd_kernel,
        _fused_add_dist_bwd_kernel,
        _fused_baddbmm_k16_bwd_kernel,
        _fused_cortmem_dist_rd_bwd_kernel,
        _fused_cortmem_wr_bwd_kernel,
    )
    from weave.kernels.precortical_norm import (  # noqa: F401
        _fused_bg_l0_init_fwd_kernel,
        _fused_bg_bwd_dlow_kernel,
        _fused_axon_l0_norm_fwd_kernel,
        _fused_add_l0_norm_fwd_kernel,
        _fused_norm_add_bwd_kernel,
        _fused_axon_bwd_dp_kernel,
        _safe_rms_norm_to_pmd_fwd_kernel,
        _safe_rms_norm_to_pmd_bwd_kernel,
        _multi_tick_wsum4_fwd_kernel,
        _multi_tick_wsum4_bwd_kernel,
        _wsum_upto8_dph_only_bwd_kernel,
        _wsum_add_upto8_fwd_kernel,
    )
    from weave.kernels.cut_ce import (  # noqa: F401
        _r117_splitv_k8_fwd_kernel,
        _r117_splitv_reduce_kernel,
        _r117_top2_scatter_dh_pmd_kernel,
        _r117_cut_ce_k8_bwd_vm_kernel,
        _r117_csr_ter_bwd_coalesced_kernel,
    )
    from weave.kernels.cortical_step import (  # noqa: F401
        _fused_3nbr_msg_and_map_fwd_kernel,
        _fused_dend_cat_fwd_kernel,
        _fused_dend_cat_bwd_kernel,
        _fused_gru_saferms_fwd_kernel,
        _fused_gru_saferms_bwd_kernel,
        _fused_swiglu_2d_fwd_kernel,
        _fused_swiglu_2d_bwd_kernel,
        _disjoint_write_and_norm_fwd_kernel,
        _disjoint_write_bwd_active_kernel,
        _disjoint_dh_fresh_bwd_kernel,
    )
    from weave.kernels.fused_tick import (  # noqa: F401
        _fused_3nbr_dm_drl_bwd_kernel,
        _disjoint_write_norm_dist_fwd_kernel,
        _disjoint_write_norm_wsum_n_fwd_kernel,
        _fused_postnorm_dist_disjoint_bwd_kernel,
        _top2_sparse_saferms_bwd_kernel,
        _r117_route_tile_count_kernel,
        _r117_route_prefix_max_kernel,
        _r117_route_finalize_pack_kernel,
        _r117_route_gate_bwd_kernel,
        _r117_pack_h_hn_router_fwd_kernel,
        _fused_3nbr_msg_and_aplat_fwd_kernel,
        _fused_dend_cat_k16_fwd_kernel,
        _fused_dend_cat_k16_bwd_kernel,
        _fused_3nbr_dm_drl_k16_bwd_kernel,
        _fused_3nbr_dend_gruin_k16_fwd_kernel,
        _fused_dend_3nbr_edge_k16_bwd_kernel,
        _fused_csr_disjoint_norm_bwd_kernel,
        _triton_fp8_bmm_3d_kernel,
    )
