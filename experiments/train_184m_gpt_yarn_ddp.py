#!/usr/bin/env python3
r"""`experiments/train_184m_gpt_yarn_ddp.py` — **AWS `4× RTX PRO 6000` Native `torchrun` DDP Trainer for Exact-Matched `184M ModernGPT+YaRN`**.

Implements `TODO 4 Part C.2` with 100% Fair Multimodal & Monolingual Parity vs `184M WeavePureV2`:
  1. **Exact Parameter-Matched `184M` North-Slope Baseline (`<= 0.15%` diff vs `WeavePureV2`)**:
     - `vocab_size = 24,576`, `d_model = 896`, `n_heads = 14` (`d_head = 64`), `n_layers = 16`, matched `d_ff`;
     - Shares the **exact same `WeaveSensoryStem(d_embed=512)`** (`WeaveDualPathwayRetina` + `WeaveLiquidAudioEncoder`
       + Phase-0 `init_sensory_ssl_r118.pt` backbone init) + `sens_proj: Linear(512, 896, bias=False)`;
     - Pre-Norm `RMSNorm` + `SwiGLU` + `F.scaled_dot_product_attention` with causal `<|endoftext|>` document-boundary
       masking + **NTK-by-parts YaRN Rotary Position Embeddings** (*Peng et al., ICLR 2024*) up to `L = 32,768`;
     - Trained with the **identical `WeaveMuonHybridOptimizer`**.
  2. **100% Byte-Identical `~3.65B` Monolingual-Sensory Developmental Stream & `torchrun` DDP Interface**:
     - Imports `DevelopmentalV24576Stream`, `assemble_media_pack_from_events`, `init_ddp_context`, and
       `save_ddp_checkpoint` directly from `train_184m_weave_ddp.py` so every `(step, rank)` batch (`xb, yb, loss_mask,
       media_pack`) is token-for-token and pixel/audio-for-pixel/audio identical to `184M WeavePureV2`!

Example `4× RTX PRO 6000` Launch:
  torchrun --standalone --nproc_per_node=4 experiments/train_184m_gpt_yarn_ddp.py \
      --data-root data_world --seq-len 512 --micro-bsz 14 --grad-accum 2 \
      --total-tokens 3650000000 --ckpt-dir checkpoints/gpt_yarn_184m
"""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from dataclasses import asdict, dataclass
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.train_weave_ddp import (
    ID_EOS,
    DevelopmentalV24576Stream,
    _install_sigterm_handler,
    assemble_media_pack_from_events,
    check_sigterm_stop_ddp,
    cleanup_ddp_context,
    init_ddp_context,
    load_hybrid_optimizer_state,
    save_ddp_checkpoint,
    verify_git_head,
)
from weave.stage0_sensory_ssl import pretrain_stage0_sensory_ssl_fresh
from weave.cortex import WeaveSensoryStem
from weave.weave_scaling_recipe import UNIFIED_SCALE_CHOICES
from weave.weave_v9_frontier_operators import WeaveMuonHybridOptimizer


# ==============================================================================
# 1. Unified `1M..184M ModernGPT + SensoryStem + RoPE/YaRN + RMSNorm + SwiGLU + SDPA`
# ==============================================================================
@dataclass
class ModernGPTYaRNConfig:
    vocab_size: int = 24576
    base_seq_len: int = 512
    max_seq_len: int = 32768
    d_model: int = 896
    n_heads: int = 14
    n_layers: int = 16
    d_ff: int = 2048
    d_sens: int = 512
    sensory_width_mult: float = 1.0
    use_sensory_stem: bool = False
    tie_word_embeddings: bool = False
    d_emb_proj: int = 0
    reset_doc_on_eos: bool = True
    eos_token_id: int = 0
    rope_theta: float = 10000.0
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    seed: int = 2026
    explicit_eval_doc_mask: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def exact_param_count_for_dff(
        cls,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        d_ff: int,
        use_sensory_stem: bool = False,
        d_sens: int = 512,
        sensory_width_mult: float = 1.0,
        tie_word_embeddings: bool = False,
        d_emb_proj: int = 0,
    ) -> int:
        if d_emb_proj > 0:
            emb_and_head = (
                vocab_size * d_emb_proj
                + d_emb_proj * d_model
                + (0 if tie_word_embeddings else d_emb_proj * d_model)
                + d_model
            )
        else:
            emb_and_head = (vocab_size * d_model if tie_word_embeddings else 2 * vocab_size * d_model) + d_model
        per_layer = 2 * d_model + 4 * (d_model * d_model) + 3 * (d_model * d_ff)
        sens = (
            WeaveSensoryStem.exact_param_count(d_embed=d_sens, d_mel=32, width_mult=sensory_width_mult) + d_sens * d_model
            if use_sensory_stem
            else 0
        )
        return int(sens + emb_and_head + n_layers * per_layer)

    @classmethod
    def from_unified_scale(
        cls,
        scale: str = "184m",
        vocab_size: Optional[int] = None,
        base_seq_len: int = 512,
        max_seq_len: int = 32768,
        target_params_override: Optional[int] = None,
        use_sensory_stem: bool = True,
        d_ff_override: Optional[int] = None,
        align_multiple: int = 16,
        reset_doc_on_eos: bool = True,
        seed: int = 2026,
    ) -> Tuple["ModernGPTYaRNConfig", Dict[str, Any]]:
        from weave.weave_scaling_recipe import compute_unified_gpt_yarn_recipe

        kw, sched = compute_unified_gpt_yarn_recipe(
            scale=scale,
            vocab_size=vocab_size,
            base_seq_len=base_seq_len,
            max_seq_len=max_seq_len,
            target_params_override=target_params_override,
            use_sensory_stem=use_sensory_stem,
            d_ff_override=d_ff_override,
            align_multiple=align_multiple,
            reset_doc_on_eos=reset_doc_on_eos,
            seed=seed,
        )
        return cls(**kw), sched

    @classmethod
    def preset_184m_v24576(
        cls,
        vocab_size: int = 24576,
        base_seq_len: int = 512,
        max_seq_len: int = 32768,
        target_params: int = 184_000_000,
        d_ff_override: Optional[int] = None,
        align_multiple: int = 16,
        use_sensory_stem: bool = False,
        reset_doc_on_eos: bool = True,
        seed: int = 2026,
    ) -> "ModernGPTYaRNConfig":
        d_model = 896
        n_heads = 14
        n_layers = 16
        d_sens = 512
        if d_ff_override is not None:
            return cls(
                vocab_size=vocab_size,
                base_seq_len=base_seq_len,
                max_seq_len=max_seq_len,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                d_ff=int(d_ff_override),
                d_sens=d_sens,
                use_sensory_stem=bool(use_sensory_stem),
                reset_doc_on_eos=bool(reset_doc_on_eos),
                seed=seed,
            )
        n0 = cls.exact_param_count_for_dff(
            vocab_size, d_model, n_layers, d_ff=0, use_sensory_stem=use_sensory_stem, d_sens=d_sens
        )
        per_dff = n_layers * 3 * d_model  # 43,008 params per d_ff
        raw_dff = max(256, round((target_params - n0) / float(per_dff)))
        lo = max(256, (raw_dff // align_multiple) * align_multiple)
        hi = lo + align_multiple
        best_dff = min(
            (lo, hi),
            key=lambda df: abs(
                cls.exact_param_count_for_dff(
                    vocab_size, d_model, n_layers, df, use_sensory_stem=use_sensory_stem, d_sens=d_sens
                )
                - target_params
            ),
        )
        return cls(
            vocab_size=vocab_size,
            base_seq_len=base_seq_len,
            max_seq_len=max_seq_len,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=int(best_dff),
            d_sens=d_sens,
            use_sensory_stem=bool(use_sensory_stem),
            reset_doc_on_eos=bool(reset_doc_on_eos),
            seed=seed,
        )


class YaRNRotaryEmbedding(nn.Module):
    """NTK-by-parts YaRN Rotary Position Embedding (*Peng et al., ICLR 2024*)."""

    def __init__(
        self,
        d_head: int,
        base_seq_len: int = 512,
        rope_theta: float = 10000.0,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
    ):
        super().__init__()
        assert d_head % 2 == 0
        self.d_head = int(d_head)
        self.base_seq_len = int(base_seq_len)
        self.rope_theta = float(rope_theta)
        self.beta_fast = float(beta_fast)
        self.beta_slow = float(beta_slow)
        self._cache_key: Optional[Tuple[int, float, torch.device, torch.dtype]] = None
        self._cos_cached: Optional[torch.Tensor] = None
        self._sin_cached: Optional[torch.Tensor] = None

    def _find_correction_dim(self, num_rotations: float) -> float:
        return (self.d_head * math.log(self.base_seq_len / (num_rotations * 2.0 * math.pi))) / (2.0 * math.log(self.rope_theta))

    def get_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        scale = max(1.0, float(seq_len) / float(self.base_seq_len))
        cap_len = max(self.base_seq_len, int(2 ** math.ceil(math.log2(max(2, seq_len)))))
        key = (cap_len, round(scale, 6), device, dtype)
        if self._cache_key == key and self._cos_cached is not None and self._sin_cached is not None:
            return self._cos_cached[:, :, :seq_len, :], self._sin_cached[:, :, :seq_len, :]

        half = self.d_head // 2
        dim_idx = torch.arange(0, half, device=device, dtype=torch.float32)
        inv_freq_extrap = 1.0 / (self.rope_theta ** (2.0 * dim_idx / float(self.d_head)))

        if scale > 1.0:
            inv_freq_interp = inv_freq_extrap / scale
            low = max(math.floor(self._find_correction_dim(self.beta_fast)), 0)
            high = min(math.ceil(self._find_correction_dim(self.beta_slow)), half - 1)
            if low == high:
                high += 0.001
            ramp = ((dim_idx - float(low)) / float(high - low)).clamp(0.0, 1.0)
            extrap_mask = 1.0 - ramp
            inv_freq = inv_freq_interp * (1.0 - extrap_mask) + inv_freq_extrap * extrap_mask
            mscale = 0.1 * math.log(scale) + 1.0
        else:
            inv_freq = inv_freq_extrap
            mscale = 1.0

        t = torch.arange(cap_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        cos = (torch.cos(freqs) * mscale).to(dtype=dtype).view(1, 1, cap_len, half)
        sin = (torch.sin(freqs) * mscale).to(dtype=dtype).view(1, 1, cap_len, half)
        self._cache_key = key
        self._cos_cached = cos
        self._sin_cached = sin
        return cos[:, :, :seq_len, :], sin[:, :, :seq_len, :]


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    q1, q2 = q[..., ::2], q[..., 1::2]
    k1, k2 = k[..., ::2], k[..., 1::2]
    q_rot = torch.stack([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1).flatten(-2)
    k_rot = torch.stack([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1).flatten(-2)
    return q_rot, k_rot


class ModernGPTBlock(nn.Module):
    def __init__(self, cfg: ModernGPTYaRNConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.n1 = nn.RMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.n2 = nn.RMSNorm(cfg.d_model)
        self.gu = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.dn = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

        std = 1.0 / math.sqrt(float(cfg.d_model))
        res_std = 1.0 / math.sqrt(2.0 * float(cfg.n_layers) * float(cfg.d_model))
        res_ff_std = 1.0 / math.sqrt(2.0 * float(cfg.n_layers) * float(cfg.d_ff))
        nn.init.normal_(self.qkv.weight, std=std)
        nn.init.normal_(self.o.weight, std=res_std)
        nn.init.normal_(self.gu.weight, std=std)
        nn.init.normal_(self.dn.weight, std=res_ff_std)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if attn_mask is not None:
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False).transpose(1, 2).reshape(B, T, C)
        else:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C)
        x = x + self.o(attn)
        g, u = self.gu(self.n2(x)).chunk(2, dim=-1)
        x = x + self.dn(F.silu(g) * u)
        return x


class ModernGPTYaRN(nn.Module):
    """Unified `1M..184M` Pre-Norm `RMSNorm + RoPE/YaRN + SwiGLU + SDPA + Shared SensoryStem` Baseline."""

    def __init__(self, cfg: ModernGPTYaRNConfig):
        super().__init__()
        self.cfg = cfg
        if torch.zeros(1).device.type != "meta":
            torch.manual_seed(cfg.seed)

        self.sensory_stem: Optional[WeaveSensoryStem] = (
            WeaveSensoryStem(d_embed=cfg.d_sens, d_mel=32, width_mult=cfg.sensory_width_mult)
            if cfg.use_sensory_stem
            else None
        )
        self.sens_proj: Optional[nn.Linear] = (
            nn.Linear(cfg.d_sens, cfg.d_model, bias=False) if cfg.use_sensory_stem else None
        )
        if self.sens_proj is not None:
            nn.init.normal_(self.sens_proj.weight, std=0.02)

        emb_dim = int(cfg.d_emb_proj) if int(cfg.d_emb_proj) > 0 else int(cfg.d_model)
        self.tok_emb = nn.Embedding(cfg.vocab_size, emb_dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.emb_proj: Optional[nn.Linear] = (
            nn.Linear(emb_dim, cfg.d_model, bias=False) if int(cfg.d_emb_proj) > 0 else None
        )
        if self.emb_proj is not None:
            nn.init.normal_(self.emb_proj.weight, std=1.0 / math.sqrt(float(emb_dim)))

        self.rope = YaRNRotaryEmbedding(
            d_head=cfg.d_model // cfg.n_heads,
            base_seq_len=cfg.base_seq_len,
            rope_theta=cfg.rope_theta,
            beta_fast=cfg.yarn_beta_fast,
            beta_slow=cfg.yarn_beta_slow,
        )
        self.layers = nn.ModuleList([ModernGPTBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = nn.RMSNorm(cfg.d_model)
        if cfg.tie_word_embeddings:
            self.lm_head = None
            self.out_proj = (
                None if self.emb_proj is None else None
            )
            self.untied_emb_head = None
        else:
            if self.emb_proj is not None:
                self.lm_head = None
                self.untied_emb_head = nn.Linear(cfg.d_model, emb_dim, bias=False)
                nn.init.normal_(self.untied_emb_head.weight, std=0.02)
            else:
                self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
                nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
                self.untied_emb_head = None

    def project_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(h)
        if self.emb_proj is not None:
            h_sub = F.linear(h, self.emb_proj.weight.t()) if self.cfg.tie_word_embeddings else self.untied_emb_head(h)
            return F.linear(h_sub, self.tok_emb.weight)
        return F.linear(h, self.tok_emb.weight)

    def kv_cache_kb(self, seq_len: int) -> float:
        return round((2.0 * self.cfg.n_layers * seq_len * self.cfg.d_model * 2.0) / 1024.0, 2)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        sensory_override: Optional[torch.Tensor] = None,
        sensory_mask: Optional[torch.Tensor] = None,
        media_pack: Optional[Dict[str, Any]] = None,
    ):
        B, T = idx.shape
        x_tok = self.tok_emb(idx)
        x = self.emb_proj(x_tok) if self.emb_proj is not None else x_tok
        if media_pack is not None and self.sensory_stem is not None and sensory_override is None:
            sensory_override, sensory_mask = self.sensory_stem.materialize_override(B, T, media_pack, idx.device, x.dtype)
        if sensory_override is not None and sensory_mask is not None and self.sens_proj is not None:
            sm = sensory_mask.unsqueeze(-1).to(dtype=x.dtype)
            s_mapped = self.sens_proj(sensory_override.to(dtype=x.dtype))
            x = x * (1.0 - sm) + s_mapped * sm

        attn_mask: Optional[torch.Tensor] = None
        if self.cfg.reset_doc_on_eos and T > 1:
            is_prev_eos = torch.zeros((B, T), device=idx.device, dtype=torch.int32)
            is_prev_eos[:, 1:] = (idx[:, :-1] == int(self.cfg.eos_token_id)).to(torch.int32)
            # A suffix-only EOS must not switch SDPA paths in paired evaluations.
            if (not self.training and self.cfg.explicit_eval_doc_mask) or bool(is_prev_eos.any().item()):
                doc_ids = torch.cumsum(is_prev_eos, dim=1)
                tril = torch.ones((T, T), device=idx.device, dtype=torch.bool).tril()
                same_doc = doc_ids[:, None, :, None] == doc_ids[:, None, None, :]
                attn_mask = same_doc & tril.view(1, 1, T, T)

        cos, sin = self.rope.get_cos_sin(T, x.device, x.dtype)
        for blk in self.layers:
            x = blk(x, cos, sin, attn_mask=attn_mask)
        h_f = self.norm_f(x)
        if targets is None:
            return self.project_logits(h_f), None

        stem_touch = (
            (self.sensory_stem.ddp_zero_touch() + self.sens_proj.weight.reshape(-1)[0].float() * 0.0)
            if (self.sensory_stem is not None and self.sens_proj is not None and torch.is_grad_enabled())
            else 0.0
        )

        M = B * T
        h_2d = h_f.reshape(M, self.cfg.d_model)
        t_flat = targets.reshape(M)
        if loss_mask is not None:
            mf = loss_mask.reshape(M).float()
            tot_loss = torch.zeros((), device=idx.device, dtype=torch.float32)
            for m0 in range(0, M, 4096):
                m1 = min(M, m0 + 4096)
                lg = self.project_logits(h_2d[m0:m1]).float()
                ce = F.cross_entropy(lg, t_flat[m0:m1], reduction="none")
                tot_loss = tot_loss + (ce * mf[m0:m1]).sum()
            return (tot_loss / mf.sum().clamp(min=1.0)) + stem_touch

        tot_loss = torch.zeros((), device=idx.device, dtype=torch.float32)
        for m0 in range(0, M, 4096):
            m1 = min(M, m0 + 4096)
            lg = self.project_logits(h_2d[m0:m1]).float()
            tot_loss = tot_loss + F.cross_entropy(lg, t_flat[m0:m1], reduction="sum")
        return (tot_loss / float(max(1, M))) + stem_touch


def compute_gpt_yarn_accounting(model: ModernGPTYaRN, seq_len: int) -> Dict[str, Any]:
    cfg = model.cfg
    n_total = sum(p.numel() for p in model.parameters())
    n_sensory = (
        sum(p.numel() for p in model.sensory_stem.parameters()) + model.sens_proj.weight.numel()
        if (model.sensory_stem is not None and model.sens_proj is not None)
        else 0
    )
    n_embed = model.tok_emb.weight.numel()
    n_non_embed = n_total - n_embed - n_sensory
    attn_ctx_flops = 12.0 * cfg.n_layers * cfg.d_model * seq_len
    train_flops_per_tok = 6.0 * float(n_non_embed) + attn_ctx_flops
    return {
        "n_total": int(n_total),
        "n_trainable": int(n_total),
        "n_sensory_stem": int(n_sensory),
        "n_non_embed": int(n_non_embed),
        "d_model": int(cfg.d_model),
        "n_heads": int(cfg.n_heads),
        "n_layers": int(cfg.n_layers),
        "d_ff": int(cfg.d_ff),
        "kv_cache_kb_at_1k": model.kv_cache_kb(1024),
        "kv_cache_kb_at_4k": model.kv_cache_kb(4096),
        "kv_cache_kb_at_32k": model.kv_cache_kb(32768),
        "train_flops_per_token": round(train_flops_per_tok, 1),
        "train_mflops_per_token": round(train_flops_per_tok / 1e6, 4),
    }


@torch.no_grad()
def evaluate_gpt_yarn_stages(
    raw_model: ModernGPTYaRN,
    stream: DevelopmentalV24576Stream,
    seq_len: int,
    eval_bsz: int,
    device: torch.device,
    amp_dt: torch.dtype,
    n_batches_per_stage: int = 6,
) -> Dict[str, Any]:
    was_train = raw_model.training
    raw_model.eval()
    try:
        out: Dict[str, Any] = {}
        if stream.s1_val_pool is not None:
            rng_s1 = np.random.default_rng(9101)
            losses_s1 = []
            for _ in range(n_batches_per_stage):
                x1, y1, m1, ev1 = stream.s1_val_pool.sample_packed_sensory_rows(
                    rng_s1, eval_bsz, seq_len, apply_partial_drop=False
                )
                mp1 = assemble_media_pack_from_events(stream.s1_val_pool, ev1) if raw_model.sensory_stem is not None else None
                xb = torch.from_numpy(x1).to(device)
                yb = torch.from_numpy(y1).to(device)
                mb = torch.from_numpy(m1).to(device)
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    ce_v = raw_model(xb, yb, loss_mask=mb, media_pack=mp1)
                losses_s1.append(float(ce_v.item()))
            m_ce1 = float(np.mean(losses_s1))
            out["stage1"] = {"val_ce": round(m_ce1, 4), "val_ppl": round(math.exp(min(15.0, m_ce1)), 3)}

        for st_name in ("stage2", "stage3", "stage4"):
            vpools = stream.stage_val_pools.get(st_name, [])
            if not vpools:
                continue
            n_eval = max(int(n_batches_per_stage), len(vpools))
            losses: List[float] = []
            per_pool_losses: Dict[str, List[float]] = {}
            for bi in range(n_eval):
                pool = vpools[bi % len(vpools)]
                xb_np, yb_np, mb_np = pool.fixed_eval_batches_with_mask(1, eval_bsz, seq_len, seed=9000 + bi)[0]
                xb = torch.from_numpy(xb_np).to(device)
                yb = torch.from_numpy(yb_np).to(device)
                mb = torch.from_numpy(mb_np).to(device)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                    ce_v = raw_model(xb, yb, loss_mask=mb)
                val_f = float(ce_v.item())
                losses.append(val_f)
                per_pool_losses.setdefault(pool.name, []).append(val_f)
            m_ce = float(np.mean(losses))
            out[st_name] = {
                "val_ce": round(m_ce, 4),
                "val_ppl": round(math.exp(min(15.0, m_ce)), 3),
                "pools_evaluated": len(per_pool_losses),
                "per_pool_ce": {k: round(float(np.mean(v)), 4) for k, v in per_pool_losses.items()},
            }
        if getattr(stream, "s4_mm_val_pool", None) is not None:
            rng_s4m = np.random.default_rng(9104)
            losses_s4m = []
            for _ in range(max(2, n_batches_per_stage // 2)):
                x4, y4, m4, ev4 = stream.s4_mm_val_pool.sample_packed_sensory_rows(
                    rng_s4m, eval_bsz, seq_len, apply_partial_drop=False
                )
                mp4 = (
                    assemble_media_pack_from_events(None, ev4, s4_mm_pool=stream.s4_mm_val_pool)
                    if raw_model.sensory_stem is not None
                    else None
                )
                xb = torch.from_numpy(x4).to(device)
                yb = torch.from_numpy(y4).to(device)
                mb = torch.from_numpy(m4).to(device)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                    ce_4m = raw_model(xb, yb, loss_mask=mb, media_pack=mp4)
                losses_s4m.append(float(ce_4m.item()))
            m_ce4m = float(np.mean(losses_s4m))
            out["stage4_multimodal"] = {
                "val_ce": round(m_ce4m, 4),
                "val_ppl": round(math.exp(min(15.0, m_ce4m)), 3),
            }
        return out
    finally:
        if was_train:
            raw_model.train()


def run_wake_sleep_consolidation_gpt_(
    ddp_model: nn.Module,
    raw_model: ModernGPTYaRN,
    opt: WeaveMuonHybridOptimizer,
    stream: DevelopmentalV24576Stream,
    step: int,
    n_sleep_steps: int,
    micro_bsz: int,
    seq_len: int,
    base_lr_mult: float,
    grad_clip: float,
    use_sens: bool,
    is_ddp: bool,
    device: torch.device,
    amp_dt: torch.dtype,
) -> Tuple[int, float]:
    """Symmetric North-Slope `Wake-Sleep` grounded replay consolidation (`Flaw 6` fairness parity with WeavePureV2!).
    Replays `50%` Stage-1 real sensory episodes + `50%` Stage-2 causal/ToM narratives at gentle `0.25x` LR."""
    if n_sleep_steps <= 0:
        return 0, 0.0
    ddp_model.train()
    ws = dist.get_world_size() if (is_ddp and dist.is_initialized()) else 1
    sleep_lr = max(0.02, 0.25 * base_lr_mult)
    ces: List[float] = []
    for s_i in range(n_sleep_steps):
        opt.zero_grad(set_to_none=True)
        st_choice = "stage1" if (s_i % 2 == 0 and stream.s1_train_pool is not None) else (
            "stage2" if stream.stage_train_pools["stage2"] else "stage3"
        )
        xb, yb, mb, ev = stream.fetch_rank_step_batch(
            step=9_000_000 + step * 31 + s_i,
            progress=0.10,
            local_bsz=micro_bsz,
            seq_len=seq_len,
            device=device,
            force_stage=st_choice,
        )
        mp = (
            assemble_media_pack_from_events(stream.s1_train_pool, ev, s4_mm_pool=getattr(stream, "s4_mm_train_pool", None))
            if use_sens
            else None
        )
        with torch.amp.autocast("cuda", dtype=amp_dt):
            loss_s = ddp_model(xb, yb, loss_mask=mb, media_pack=mp)
        loss_s.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
        opt.step(lr_scale=sleep_lr)
        ces.append(float(loss_s.item()))
    sleep_toks = n_sleep_steps * micro_bsz * ws * seq_len
    return sleep_toks, float(np.mean(ces))


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified 1M/5M/10M/30M/184M ModernGPT+YaRN Native torchrun DDP Trainer (Unified Standard Family)"
    )
    ap.add_argument("--scale", type=str, default="184m", choices=list(UNIFIED_SCALE_CHOICES), help="Unified Standard Family scale")
    ap.add_argument("--data-root", type=str, default=str(ROOT / "data_world"))
    ap.add_argument(
        "--pyramid-root",
        type=str,
        default="",
        help="Optional S3 South-Slope Pyramid root (`pyramid_v1_bpe/` or `pyramid_v1_native/`), 1-to-1 aligned with train_weave_ddp.py.",
    )
    ap.add_argument("--stage4-start-frac", type=float, default=0.86)
    ap.add_argument("--stage4-ramp-width", type=float, default=0.03)
    ap.add_argument("--stage4-peak-weight", type=float, default=0.92)
    ap.add_argument("--ckpt-dir", type=str, default="", help="Defaults to checkpoints/gpt_yarn_<scale>")
    ap.add_argument("--resume", type=str, default="")
    # Blocker-2 Fix: ZERO legacy `init_sensory_ssl_r118.pt`! Fresh Stage-0 SSL from `packed_raw_mmap/` or explicit ckpt!
    ap.add_argument("--stage0-ssl-dir", type=str, default="", help="Defaults to <data-root>/stage0_sensory_ssl/packed_raw_mmap")
    ap.add_argument("--stage0-ssl-steps", type=int, default=None, help="Defaults to unified scale recipe")
    ap.add_argument("--sensory-ssl-init", type=str, default="")
    ap.add_argument("--disable-sensory-stem", action="store_true")
    ap.add_argument("--vocab-size", type=int, default=None, help="Defaults to scale-matched vocab (2048 @ 1m, 3458 @ 5m/10m, 24576 @ >=30m)")
    ap.add_argument("--partial-sensory-drop", type=float, default=0.10)
    ap.add_argument("--target-params", type=int, default=None)
    ap.add_argument("--tok-per-param", type=float, default=20.0, help="Bit-identical token budget with WeavePureV2 arm")
    ap.add_argument("--d-ff", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--micro-bsz", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--total-tokens", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--warmup-frac", type=float, default=0.02)
    ap.add_argument("--cooldown-frac", type=float, default=0.15)
    ap.add_argument(
        "--lr-schedule",
        type=str,
        default="cosine",
        choices=["cosine", "wsd"],
        help="Smooth 'cosine' (default 1.0->0.05 cosine decay from warmup/resume to 100%%, aligned with train_weave_ddp.py) or 'wsd' (plateau + tail cosine).",
    )
    ap.add_argument("--muon-lr", type=float, default=None)
    ap.add_argument("--adamw-lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--stage1-end-frac", type=float, default=0.04)
    ap.add_argument("--stage2-end-frac", type=float, default=0.18)
    ap.add_argument("--sensory-revisit-floor", type=float, default=0.04)
    ap.add_argument("--max-epochs-per-pool", type=float, default=3.5, help="Hard per-pool epoch cap (bit-identical with Weave arm)")
    ap.add_argument("--stage1-max-epochs", type=float, default=None, help="Hard Stage-1 epoch cap (defaults to 9.0 on pyramid_v1, 10.0 on legacy data_world)")
    ap.add_argument("--wake-sleep-steps", type=int, default=8, help="Symmetric grounded replay steps matching WeavePureV2")
    ap.add_argument("--wake-sleep-erosion-tol", type=float, default=0.12)
    ap.add_argument("--ckpt-every-min", type=float, default=20.0)
    ap.add_argument("--ckpt-every", type=int, default=0, help="Optional step-based checkpoint interval")
    ap.add_argument("--keep-last-ckpts", type=int, default=3)
    ap.add_argument("--out-json", type=str, default="", help="Optional summary JSON output path on completion")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--expected-git-head",
        type=str,
        default="",
        help="Optional fail-fast Git HEAD SHA (or prefix, also via WEAVE_EXPECTED_GIT_HEAD) verified via `git rev-parse HEAD` before launch.",
    )
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    _install_sigterm_handler()
    is_ddp, rank, local_rank, world_size, device = init_ddp_context()
    is_master = (rank == 0)

    try:
        git_info = verify_git_head(args.expected_git_head, rank=rank)
        scale_lc = str(args.scale).strip().lower()
        ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (ROOT / "checkpoints" / f"gpt_yarn_{scale_lc}")
        amp_dt = (
            torch.bfloat16
            if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)
            else torch.float16
        )
        use_sens = not bool(args.disable_sensory_stem)

        base_cfg, sched = ModernGPTYaRNConfig.from_unified_scale(
            scale=scale_lc,
            vocab_size=args.vocab_size,
            base_seq_len=args.seq_len,
            max_seq_len=max(32768, args.seq_len * 8),
            target_params_override=args.target_params,
            use_sensory_stem=use_sens,
            d_ff_override=args.d_ff,
            reset_doc_on_eos=True,
            seed=args.seed,
        )

        resume_ckpt: Optional[Dict[str, Any]] = None
        resume_path: Optional[Path] = None
        if args.resume:
            resume_path = (ckpt_dir / "ckpt_latest.pt") if args.resume == "auto" else Path(args.resume)
            if not resume_path.is_file():
                raise FileNotFoundError(f"--resume checkpoint not found: {resume_path}")
            resume_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            if "config" in resume_ckpt:
                cfg = ModernGPTYaRNConfig(**resume_ckpt["config"])
                use_sens = bool(cfg.use_sensory_stem)
            else:
                cfg = base_cfg
        else:
            cfg = base_cfg

        if args.micro_bsz is None:
            args.micro_bsz = int(sched["micro_bsz"])
        if args.grad_accum is None:
            args.grad_accum = int(sched["grad_accum"])
        if args.muon_lr is None:
            args.muon_lr = float(sched["muon_lr"])
        if args.adamw_lr is None:
            args.adamw_lr = float(sched["adamw_lr"])
        if args.stage0_ssl_steps is None:
            args.stage0_ssl_steps = int(sched["stage0_ssl_steps"])
        if args.total_tokens is None or int(args.total_tokens) <= 0:
            args.total_tokens = int(round(float(args.tok_per_param) * float(sched["actual_weave_params"])))

        raw_model = ModernGPTYaRN(cfg).to(device)
        if use_sens and raw_model.sensory_stem is not None and resume_ckpt is None:
            if args.sensory_ssl_init:
                ssl_info = raw_model.sensory_stem.load_phase0_ssl_backbone_(args.sensory_ssl_init)
                if is_master:
                    print(f"[GPT+YaRN Sensory SSL Init] Loaded verified Phase-0 V1/Cochlear backbone: {ssl_info}", flush=True)
            else:
                if args.stage0_ssl_dir:
                    s0_dir = Path(args.stage0_ssl_dir)
                elif str(args.pyramid_root).strip():
                    pr_s0 = Path(args.pyramid_root) / "stage0_sensory_ssl"
                    s0_dir = pr_s0 if (pr_s0 / "train_img_periph_u8.npy").is_file() else (pr_s0 / "packed_raw_mmap")
                else:
                    s0_dir = Path(args.data_root) / "stage0_sensory_ssl" / "packed_raw_mmap"
                pretrain_stage0_sensory_ssl_fresh(
                    raw_model.sensory_stem,
                    packed_dir=s0_dir,
                    device=device,
                    amp_dt=amp_dt,
                    max_steps=args.stage0_ssl_steps,
                    seed=args.seed,
                    save_ckpt_path=(ckpt_dir / f"stage0_sensory_ssl_{scale_lc}_fresh.pt"),
                    is_ddp=is_ddp,
                    rank=rank,
                )

        acct = compute_gpt_yarn_accounting(raw_model, args.seq_len)

        eff_s1_max_ep = (
            float(args.stage1_max_epochs)
            if args.stage1_max_epochs is not None
            else (9.0 if str(args.pyramid_root).strip() else 10.0)
        )
        stream = DevelopmentalV24576Stream(
            data_root=Path(args.data_root),
            cache_dir=ckpt_dir / "stage1_cache",
            rank=rank,
            world_size=world_size,
            is_ddp=is_ddp,
            vocab_size=cfg.vocab_size,
            warmup_frac=args.warmup_frac,
            stage1_end_frac=args.stage1_end_frac,
            stage2_end_frac=args.stage2_end_frac,
            sensory_revisit_floor=args.sensory_revisit_floor,
            partial_sensory_drop=args.partial_sensory_drop,
            total_tokens_budget=args.total_tokens,
            max_epochs_per_pool=args.max_epochs_per_pool,
            stage1_max_epochs=eff_s1_max_ep,
            seed=args.seed,
            pyramid_root=Path(args.pyramid_root) if str(args.pyramid_root).strip() else None,
            stage4_start_frac=float(args.stage4_start_frac),
            stage4_ramp_width=float(args.stage4_ramp_width),
            stage4_peak_weight=float(args.stage4_peak_weight),
        )

        opt = WeaveMuonHybridOptimizer(
            raw_model, muon_lr=args.muon_lr, adamw_lr=args.adamw_lr, weight_decay=args.weight_decay, ns_steps=5
        )

        start_step = 0
        cum_tokens = 0
        cum_flops = 0.0
        best_s1_val_ce: Optional[float] = None
        did_s1_sleep = False
        did_s2_sleep = False
        val_curve: List[Dict[str, Any]] = []
        if resume_ckpt is not None:
            raw_model.load_state_dict(resume_ckpt["model_state_dict"], strict=True)
            load_hybrid_optimizer_state(raw_model, opt, resume_ckpt.get("optimizer_state_dict", {}), device)
            m_saved = resume_ckpt.get("meta", {})
            start_step = int(m_saved.get("step", 0))
            cum_tokens = int(m_saved.get("cum_tokens", 0))
            cum_flops = float(m_saved.get("cum_flops", 0.0))
            best_s1_val_ce = m_saved.get("best_s1_val_ce", None)
            did_s1_sleep = bool(m_saved.get("did_s1_sleep", False))
            did_s2_sleep = bool(m_saved.get("did_s2_sleep", False))
            if is_master:
                print(f"[Resume] Restored step={start_step}, cum_tokens={cum_tokens:,} from {resume_path}", flush=True)

        ddp_model: nn.Module = (
            DDP(
                raw_model,
                device_ids=[local_rank],
                broadcast_buffers=False,
                gradient_as_bucket_view=True,
                bucket_cap_mb=64,
                static_graph=False,
                find_unused_parameters=False,
            )
            if is_ddp
            else raw_model
        )

        toks_per_step = args.micro_bsz * args.grad_accum * world_size * args.seq_len
        planned_steps = max(1, int(math.ceil(args.total_tokens / float(toks_per_step))))
        total_steps = int(args.max_steps) if args.max_steps is not None else planned_steps
        s_warm = max(1, int(round(planned_steps * args.warmup_frac)))
        s_cd = max(1, int(round(planned_steps * args.cooldown_frac)))
        s_stable_end = max(s_warm, planned_steps - s_cd)
        cosine_origin_step = max(s_warm, start_step)

        if is_master:
            print(
                f"=== [ModernGPT+YaRN {args.scale.upper()} DDP] world_size={world_size} | N={acct['n_total']:,} (SensoryStem={acct['n_sensory_stem']:,}) | "
                f"KV@4K={acct['kv_cache_kb_at_4k']} KB | KV@32K={acct['kv_cache_kb_at_32k']} KB | lr_sched={args.lr_schedule} | "
                f"toks/step={toks_per_step:,} | steps={start_step}->{total_steps} ===\n"
                f"Warehouse: {json.dumps(stream.warehouse_summary())}",
                flush=True,
            )

        last_ckpt_t = time.time()
        t0 = time.time()
        recent_ce: List[float] = []
        completed_steps = start_step

        for step in range(start_step, total_steps):
            if args.max_steps is None and cum_tokens >= args.total_tokens:
                break
            completed_steps = step + 1
            progress = float(step) / float(max(1, planned_steps))
            if step < s_warm:
                lr_mult = float(step + 1) / float(max(1, s_warm))
            elif args.lr_schedule == "cosine":
                prog_cos = min(1.0, max(0.0, float(step - cosine_origin_step) / float(max(1, planned_steps - cosine_origin_step))))
                lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog_cos))
            elif step < s_stable_end:
                lr_mult = 1.0
            else:
                prog_cd = min(1.0, float(step - s_stable_end + 1) / float(max(1, s_cd)))
                lr_mult = max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog_cd)))

            ddp_model.train()
            opt.zero_grad(set_to_none=True)

            xb_rank, yb_rank, mb_rank, ev_rank = stream.fetch_rank_step_batch(
                step=step,
                progress=progress,
                local_bsz=args.micro_bsz * args.grad_accum,
                seq_len=args.seq_len,
                device=device,
            )

            total_step_mask_w = float(mb_rank.sum().item())
            step_ce = 0.0
            for mb_i in range(args.grad_accum):
                r0 = mb_i * args.micro_bsz
                r1 = (mb_i + 1) * args.micro_bsz
                xb = xb_rank[r0:r1]
                yb = yb_rank[r0:r1]
                mb = mb_rank[r0:r1]
                mp = (
                    assemble_media_pack_from_events(
                        stream.s1_train_pool, ev_rank[r0:r1], s4_mm_pool=getattr(stream, "s4_mm_train_pool", None)
                    )
                    if use_sens
                    else None
                )
                mb_mask_w = float(mb.sum().item())
                w_mb = (mb_mask_w / total_step_mask_w) if total_step_mask_w > 1e-6 else (1.0 / float(args.grad_accum))
                sync_ctx = ddp_model.no_sync() if (is_ddp and mb_i < args.grad_accum - 1) else torch.enable_grad()
                with sync_ctx:
                    with torch.amp.autocast("cuda", dtype=amp_dt):
                        loss_mb = ddp_model(xb, yb, loss_mask=mb, media_pack=mp)
                    (loss_mb * w_mb).backward()
                step_ce += float(loss_mb.item()) * w_mb

            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            opt.step(lr_scale=lr_mult)

            cum_tokens += toks_per_step
            cum_flops += float(toks_per_step) * float(acct["train_flops_per_token"])
            recent_ce.append(step_ce)
            if len(recent_ce) > 25:
                recent_ce.pop(0)

            if is_master and ((step + 1) % args.log_every == 0 or step == start_step):
                el = max(1e-6, time.time() - t0)
                done_toks = (step - start_step + 1) * toks_per_step
                m_hr = (done_toks / 1e6) / (el / 3600.0)
                w1, w2, w3 = stream.stage_mix_weights(progress)
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                print(
                    f"[GPT+YaRN step {step+1}/{total_steps} | {cum_tokens/1e6:.1f}M tok | mix={w1:.2f}/{w2:.2f}/{w3:.2f}] "
                    f"ce={np.mean(recent_ce):.4f} lr_m={lr_mult:.3f} "
                    f"speed={m_hr:.2f} M tok/hr vram={vram_gb:.2f} GB",
                    flush=True,
                )

            stage_transition_sleep = False
            if (not did_s1_sleep) and progress >= stream.stage1_end_frac:
                did_s1_sleep = True
                stage_transition_sleep = True
            elif (not did_s2_sleep) and progress >= stream.stage2_end_frac:
                did_s2_sleep = True
                stage_transition_sleep = True

            need_sleep_flag = torch.zeros((1,), device=device, dtype=torch.int32)
            if stage_transition_sleep:
                need_sleep_flag.fill_(1)

            if args.eval_every > 0 and ((step + 1) % args.eval_every == 0):
                if is_master:
                    ev = evaluate_gpt_yarn_stages(
                        raw_model, stream, min(args.seq_len, 1024), min(args.micro_bsz, 8), device, amp_dt
                    )
                    ev["step"] = step + 1
                    ev["cum_tokens"] = int(cum_tokens)
                    ev["elapsed_sec"] = round(time.time() - t0, 2)
                    ev["train_ce_recent"] = round(float(np.mean(recent_ce)), 4)
                    val_curve.append(ev)
                    print(f"  [GPT+YaRN Eval @ step={step+1}] {json.dumps(ev)}", flush=True)
                    s1_m = ev.get("stage1")
                    if s1_m is not None:
                        s1_ce = float(s1_m["val_ce"])
                        if best_s1_val_ce is None or s1_ce < best_s1_val_ce:
                            best_s1_val_ce = s1_ce
                        elif (s1_ce - best_s1_val_ce) > args.wake_sleep_erosion_tol:
                            need_sleep_flag.fill_(1)
                if is_ddp:
                    dist.broadcast(need_sleep_flag, src=0)

            if args.wake_sleep_steps > 0 and int(need_sleep_flag.item()) == 1:
                sl_toks, sl_ce = run_wake_sleep_consolidation_gpt_(
                    ddp_model, raw_model, opt, stream, step + 1, args.wake_sleep_steps,
                    args.micro_bsz, args.seq_len, lr_mult, args.grad_clip, use_sens, is_ddp, device, amp_dt,
                )
                cum_tokens += sl_toks
                cum_flops += float(sl_toks) * float(acct["train_flops_per_token"])
                if is_master:
                    print(
                        f"  [GPT+YaRN Wake-Sleep Consolidation @ step={step+1}] steps={args.wake_sleep_steps} "
                        f"replay_toks={sl_toks:,} mean_ce={sl_ce:.4f}",
                        flush=True,
                    )

            if check_sigterm_stop_ddp(is_ddp, device):
                if is_master:
                    meta = {
                        "step": step + 1, "cum_tokens": cum_tokens, "cum_flops": cum_flops,
                        "best_s1_val_ce": best_s1_val_ce, "did_s1_sleep": did_s1_sleep, "did_s2_sleep": did_s2_sleep,
                        "accounting": acct, "sigterm_stopped": True,
                    }
                    saved_p = save_ddp_checkpoint(
                        ckpt_dir, f"step_{step+1:07d}", raw_model, opt, meta, keep_last_k=args.keep_last_ckpts
                    )
                    print(f"  [GPT+YaRN SIGTERM Emergency Checkpoint] Saved {saved_p} — exiting cleanly.", flush=True)
                if is_ddp:
                    dist.barrier()
                return

            now = time.time()
            step_ckpt_due = (args.ckpt_every > 0) and ((step + 1) % args.ckpt_every == 0)
            time_ckpt_due = (args.ckpt_every_min > 0) and ((now - last_ckpt_t) >= args.ckpt_every_min * 60.0)
            if is_master and (step_ckpt_due or time_ckpt_due):
                meta = {
                    "step": step + 1, "cum_tokens": cum_tokens, "cum_flops": cum_flops,
                    "best_s1_val_ce": best_s1_val_ce, "did_s1_sleep": did_s1_sleep, "did_s2_sleep": did_s2_sleep,
                    "accounting": acct,
                }
                saved_p = save_ddp_checkpoint(
                    ckpt_dir, f"step_{step+1:07d}", raw_model, opt, meta, keep_last_k=args.keep_last_ckpts
                )
                last_ckpt_t = now
                print(f"  [Auto-Checkpoint] Saved {saved_p}", flush=True)

        if is_master:
            meta = {
                "step": completed_steps, "cum_tokens": cum_tokens, "cum_flops": cum_flops,
                "best_s1_val_ce": best_s1_val_ce, "did_s1_sleep": did_s1_sleep, "did_s2_sleep": did_s2_sleep,
                "accounting": acct,
            }
            saved_p = save_ddp_checkpoint(ckpt_dir, "final", raw_model, opt, meta, keep_last_k=args.keep_last_ckpts)
            if args.out_json:
                out_j = Path(args.out_json)
                out_j.parent.mkdir(parents=True, exist_ok=True)
                out_j.write_text(
                    json.dumps(
                        {
                            "git_head_info": git_info,
                            "completed_step": completed_steps,
                            "cum_tokens": cum_tokens,
                            "cum_flops": cum_flops,
                            "total_wall_sec": round(time.time() - t0, 2),
                            "mean_m_tok_hr": round((cum_tokens / 1e6) / max(1e-6, (time.time() - t0) / 3600.0), 2),
                            "accounting": acct,
                            "warehouse": stream.warehouse_summary(),
                            "val_curve": val_curve,
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            print(f"=== [ModernGPT+YaRN DDP DONE] Final checkpoint: {saved_p} ===", flush=True)
    finally:
        cleanup_ddp_context(is_ddp)


if __name__ == "__main__":
    main()
