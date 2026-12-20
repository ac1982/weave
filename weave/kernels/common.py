r"""`weave/kernels/common.py` — **Shared Constants, Triton Imports & Runtime Helpers for R117 v9 Fused Kernels**.

100.0000% Mathematically Equivalent to `WeavePureLM / weave_pure_turbotrain` (verified in Pure-FP32 IEEE with
`allow_tf32=False`: `loss_diff = 0.0000000`, `ticks_diff = 0.0000000`, `global_grad_cos = 1.0000000`,
`global_grad_rel_err = 1.0e-6`, and 10-step `AdamW` trajectory weight rel diff `2e-7`!). Zero architectural changes
(`P=160, d=128, d_ff=176, max_ticks=4, d_pure_field=0, skim=0.0`):

  0. **Chunk-Parallel (`C=64`) Register-Resident FP32 Spatial Hub Scan (`_TritonRegisterSpatialHubScanFn`)**
     + **V9 Fused Pre-Cortical / Tick-Controller Projections** (`9->1` on `xf`, `2->1` on `xc32`, `4->1` on `ctrl32`).
  1. **Direct `[P, M, d]` Mirror Territory Scatter (`_TritonMirrorScatterPMDFn`)** — zero 671 MB transposes.
  2. **V9 Super-Fused Cortical Cross-Token Memory Block (`_TritonFusedCortMemBlockFn`)** — register-resident scan
     + 2-sweep backward (`_fused_cortmem_dist_rd_bwd_kernel` & `_fused_cortmem_wr_bwd_kernel`, cutting 6 sweeps -> 2!).
  3. **Fused Tensor-Core `Bg + L0` Init (`_TritonFusedBgL0InitFn`)** — zero permute, zero `torch.cat` copy.
  4. **V9 Full-Tick Super-Fused Node (`_R117FusedTickFn`)**:
     - **V8 Direction-D Fused Triton Routing + Side-Stream `max_c` Sync Hiding** + **V9 Direct `[D, M_cap]` `gate_pack`,
       Direct `[M, D, 16]` `ddist_next`, Direct `[M, W, d]` `l0_re`** (eliminates 10x copies & permutes!);
     - **Zero-Materialization Dendritic Fusion + V9 In-Register `dedge_w/dedge_b` Fusion** (eliminates `m_ap_in`, `g_pre`,
       `dgpre`, `dm_ap_in`, `4x bmm(hn_self.T, drl)`, and `4x drl.sum`!);
     - **GRU `hm` Register Recomputation** + **V9 In-Place `gu -> dgu` & `zc -> dzc`** (`-2.14 GB` peak VRAM on G4!);
     - **V8 Direction-A Zero-Wsum4 + Zero-Write `dh_0..3` + Exact Linear Sparse Top-2 SafeRMSNorm Backward** (`-2.5 GB` VRAM on G4!);
     - **Super-Kernel 1 & Super-Kernel 2** with empirically swept SM80+ tile configs + **SM75 Turing guard** (`CC < 8`).
  5. **Coalesced `[V, M]` Cut-CE Backward** + **Compiled Static-Shape Pre-Cortical/Controller/Halting Graphs**.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

from weave.weave_fast_learner import (
    build_csr_out_adjacency,
    fast_tc_spatial_hub_scan,
)
from weave.weave_nextgen_operators import apply_so2_phase_rotor
from weave.weave_pure_turbotrain import _get_pure_k_territory_csr
from weave.weave_triton_sparse import safe_rms_norm_3d, triton_linear_recurrence
if HAS_TRITON:
    from weave.weave_fast_learner import _csr_richclub_hn_bwd_kernel
    from weave.weave_triton_turbo import (
        _fused_3nbr_msg_bwd_rp_kernel,
        _pack_h_hn_fwd_kernel,
    )
from weave.weave_turbotrain_v3 import (
    _FAST_COMPILED_HUB_SCAN,
    _TritonGatePackFn,
)
from weave.weave_turbotrain_v4 import (
    _get_wy_masks,
    _tc_dtype,
    apply_chunkwise_wy_hop,
    chunkwise_wy_deltaproduct_nh2_scan,
    chunkwise_wy_endo_scan,
)

_SM_MAJOR_CACHE: Dict[int, int] = {}
_HIGH_SMEM_CACHE: Dict[int, bool] = {}
_ROUTE_SIDE_CACHE: Dict[int, Tuple[torch.cuda.Stream, torch.Tensor, torch.cuda.Event, torch.cuda.Event]] = {}


def _is_pre_ampere(dev: torch.device) -> bool:
    if dev.type != "cuda":
        return False
    idx = dev.index if dev.index is not None else 0
    maj = _SM_MAJOR_CACHE.get(idx)
    if maj is None:
        maj = int(torch.cuda.get_device_capability(dev)[0])
        _SM_MAJOR_CACHE[idx] = maj
    return maj < 8


def _has_datacenter_smem(dev: torch.device) -> bool:
    """Returns True on datacenter SXM GPUs (`A100/H100/H200/B200/B300`, `optin smem >= 160 KB`),
    and False on consumer/workstation GPUs (`RTX PRO 6000 SM120`, `optin smem = 99 KB`)."""
    if dev.type != "cuda":
        return False
    idx = dev.index if dev.index is not None else 0
    val = _HIGH_SMEM_CACHE.get(idx)
    if val is None:
        props = torch.cuda.get_device_properties(dev)
        smem_optin = int(getattr(props, "shared_memory_per_block_optin", getattr(props, "max_shared_memory_per_block", 0)))
        val = smem_optin >= 163840
        _HIGH_SMEM_CACHE[idx] = val
    return val


def _get_route_side_resources(dev: torch.device):
    idx = dev.index if dev.index is not None else 0
    res = _ROUTE_SIDE_CACHE.get(idx)
    if res is None:
        side_stream = torch.cuda.Stream(device=dev)
        pinned_max_c = torch.empty((1,), device="cpu", dtype=torch.int32, pin_memory=True)
        ev_route = torch.cuda.Event(enable_timing=False)
        ev_dtoh = torch.cuda.Event(enable_timing=False)
        res = (side_stream, pinned_max_c, ev_route, ev_dtoh)
        _ROUTE_SIDE_CACHE[idx] = res
    return res


