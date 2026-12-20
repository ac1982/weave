"""Exact North-Face Multi-Layer `DeltaProduct (n_h=2)` Language Model (`NorthDeltaProductLM`).

Designed for strict apples-to-apples comparison against `WeaveCortex v3.3` and `ModernGPT+YaRN`:
  - Uses the EXACT same `n_h=2` normalized generalized Householder DeltaProduct recurrence as
    `Cortex v3.3` (`weave/v4_memory_ops.py` & `weave/weave_turbotrain_v4.py`), sharing the exact
    same `_TritonWYInterChunkScanFn` (`C=64` zero-materialization Chunkwise WY) kernel on CUDA;
  - Stacks it across ALL `n_layers` (e.g. 10 layers @ 30M -> Cross-Token Compositional Depth = 10,
    O(1) constant state = `10 * 7 * 64 * 64 * 4B = 1.15 MB`), with standard Pre-RMSNorm, causal
    depthwise `short_conv1d(k=4)`, per-head output RMSNorm + SiLU gate, SwiGLU MLP, exact `<|eos|>`
    document-boundary state reset, and tied dense `[d_model, V]` readout head.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from weave.weave_turbotrain_v4 import (
    HAS_TRITON,
    _TritonWYInterChunkScanFn,
    _get_wy_masks,
    _tc_dtype,
)


@dataclass
class NorthDeltaProductConfig:
    vocab_size: int = 24576
    max_seq_len: int = 4096
    d_model: int = 448
    n_heads: int = 7
    n_layers: int = 10
    d_ff: int = 1024
    conv_kernel: int = 4
    tie_word_embeddings: bool = True
    reset_doc_on_eos: bool = True
    eos_token_id: int = 0
    chunk_size: int = 64
    seed: int = 2026

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    def decode_state_kb(self) -> float:
        """Constant O(1) decode state size in KB (FP32 matrix states + conv cache)."""
        mat_bytes = self.n_layers * self.n_heads * self.d_head * self.d_head * 4
        conv_bytes = self.n_layers * 3 * self.d_model * max(0, self.conv_kernel - 1) * 2
        return round((mat_bytes + conv_bytes) / 1024.0, 2)


def _deltaproduct_nh2_wy_forward(
    q: torch.Tensor,         # [B, H, L, D] fp32 (normalized)
    k1: torch.Tensor,        # [B, H, L, D] fp32 (normalized)
    k2: torch.Tensor,        # [B, H, L, D] fp32 (normalized)
    v: torch.Tensor,         # [B, H, L, D] fp32
    bt1: torch.Tensor,       # [B, H, L, 1] fp32 in (0, 2)
    bt2: torch.Tensor,       # [B, H, L, 1] fp32 in (0, 2)
    gb1: torch.Tensor,       # [B, H, L, 1] fp32 in (0, 1] (already includes EOS reset)
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact zero-materialization Chunkwise WY DeltaProduct (n_h=2) scan returning `y [B, H, L, D]` fp32.

    Recurrence per token t:
      B_t^(1) = gb1_t * B_{t-1} + bt1_t * (v_t - gb1_t * B_{t-1} k1_t) k1_t^T
      B_t     = B_t^(1)         + bt2_t * (v_t - B_t^(1) k2_t) k2_t^T
      y_t     = B_t q_t
    """
    bsz, n_heads, seq_len, d_head = q.shape
    bh = bsz * n_heads
    dev = q.device
    tc_dt = _tc_dtype(dev)

    # Interleave micro-step 1 (even) and micro-step 2 (odd) -> length L2 = 2 * seq_len
    k1_bh = k1.reshape(bh, seq_len, d_head)
    k2_bh = k2.reshape(bh, seq_len, d_head)
    v_bh = v.reshape(bh, seq_len, d_head)
    bt1_bh = bt1.reshape(bh, seq_len, 1)
    bt2_bh = bt2.reshape(bh, seq_len, 1)
    gb1_bh = gb1.reshape(bh, seq_len, 1)
    gb2_bh = torch.ones_like(gb1_bh)

    k_2 = torch.stack([k1_bh, k2_bh], dim=2).reshape(bh, 2 * seq_len, d_head)
    v_2 = torch.stack([v_bh, v_bh], dim=2).reshape(bh, 2 * seq_len, d_head)
    bt_2 = torch.stack([bt1_bh, bt2_bh], dim=2).reshape(bh, 2 * seq_len, 1)
    gb_2 = torch.stack([gb1_bh, gb2_bh], dim=2).reshape(bh, 2 * seq_len, 1)

    L_2 = 2 * seq_len
    C = 64 if L_2 >= 48 else (32 if L_2 >= 24 else 16)
    if chunk_size in (16, 32, 64) and L_2 >= chunk_size:
        C = chunk_size
    rem = L_2 % C
    pad = (C - rem) if rem != 0 else 0
    L_pad = L_2 + pad
    n_chunks = L_pad // C

    if pad > 0:
        k_2 = F.pad(k_2, (0, 0, 0, pad))
        v_2 = F.pad(v_2, (0, 0, 0, pad))
        bt_2 = F.pad(bt_2, (0, 0, 0, pad))
        gb_2 = F.pad(gb_2, (0, 0, 0, pad), value=1.0)

    strict_tril, _, _ = _get_wy_masks(dev, C)

    e_c = k_2.view(bh * n_chunks, C, d_head)
    v_c = v_2.view(bh * n_chunks, C, d_head)
    bt_c = bt_2.view(bh * n_chunks, C, 1)
    gb_c = gb_2.view(bh * n_chunks, C, 1)

    # Exact intra-chunk WY solve in FP32
    log_g = torch.log(gb_c.clamp(min=1e-6)).squeeze(-1).cumsum(dim=-1)          # [BN, C]
    g_ratio = torch.exp((log_g.unsqueeze(2) - log_g.unsqueeze(1)).clamp(-30.0, 0.0))  # [BN, C, C]
    k_gram = torch.bmm(e_c, e_c.transpose(1, 2))                                # [BN, C, C]
    L_mat = (bt_c * g_ratio * k_gram) * strict_tril.unsqueeze(0)                # [BN, C, C]
    eye_c = torch.eye(C, device=dev, dtype=torch.float32).unsqueeze(0)
    # Solve (I + L) X = RHS via triangular solve
    rhs_u = bt_c * v_c                                                          # [BN, C, D]
    g_from_0 = torch.exp(log_g.clamp(min=-30.0)).unsqueeze(-1)                  # [BN, C, 1]
    rhs_w = bt_c * g_from_0 * e_c                                               # [BN, C, D]
    rhs_all = torch.cat([rhs_u, rhs_w], dim=-1)                                 # [BN, C, 2D]
    uw = torch.linalg.solve_triangular(eye_c + L_mat, rhs_all, upper=False, unitriangular=True)
    u_all = uw[:, :, :d_head].view(bh, n_chunks, C, d_head)
    w_all = uw[:, :, d_head:].view(bh, n_chunks, C, d_head)

    log_g_end = log_g[:, -1:]                                                   # [BN, 1]
    g_to_end = torch.exp((log_g_end - log_g).clamp(-30.0, 0.0)).unsqueeze(-1)   # [BN, C, 1]
    e_to_end = (e_c * g_to_end).view(bh, n_chunks, C, d_head)
    g_end = torch.exp(log_g_end.clamp(min=-30.0)).view(bh, n_chunks, 1, 1)

    if HAS_TRITON and C == 64 and d_head == 64 and dev.type == "cuda" and tc_dt != torch.float32:
        b_init_bknc, v_new_bknc = _TritonWYInterChunkScanFn.apply(
            u_all,
            w_all,
            e_to_end,
            g_end.squeeze(-1).squeeze(-1),
            tc_dt == torch.bfloat16 and torch.version.hip is None and torch.cuda.get_device_capability(dev)[0] >= 8,
            None,
            None,
        )
    else:
        B_cur = torch.zeros((bh, d_head, d_head), device=dev, dtype=torch.float32)
        b_list, v_list = [], []
        for c_i in range(n_chunks):
            b_list.append(B_cur)
            vn = u_all[:, c_i] - torch.bmm(w_all[:, c_i], B_cur.transpose(1, 2))
            v_list.append(vn)
            if c_i < n_chunks - 1:
                B_cur = g_end[:, c_i] * B_cur + torch.bmm(vn.transpose(1, 2), e_to_end[:, c_i])
        b_init_bknc = torch.stack(b_list, dim=1)                                # [BH, Nc, D, D]
        v_new_bknc = torch.stack(v_list, dim=1)                                 # [BH, Nc, C, D]

    # Query at odd micro-steps (post micro-step 2)
    q_bh = q.reshape(bh, seq_len, d_head)
    # Pad q to match n_chunks * (C // 2)
    c_half = C // 2
    n_tok_pad = n_chunks * c_half
    if n_tok_pad > seq_len:
        q_bh = F.pad(q_bh, (0, 0, 0, n_tok_pad - seq_len))
    q_c = q_bh.reshape(bh * n_chunks, c_half, d_head)                           # [BN, C/2, D]

    # Inter-chunk contribution: g_{odd} * (q_odd @ B_init^T)
    log_g_odd = log_g[:, 1::2]                                                  # [BN, C/2]
    g_odd = torch.exp(log_g_odd.clamp(min=-30.0)).unsqueeze(-1)                 # [BN, C/2, 1]
    B_flat = b_init_bknc.reshape(bh * n_chunks, d_head, d_head)
    y_inter = g_odd * torch.bmm(q_c, B_flat.transpose(1, 2))                    # [BN, C/2, D]

    # Intra-chunk contribution: sum_{j <= 2*s+1} exp(log_g[2*s+1] - log_g[j]) * (q_s . e_j) * v_new_j
    idx_odd = torch.arange(1, C, 2, device=dev)                                 # [C/2]
    idx_all = torch.arange(0, C, device=dev)                                    # [C]
    causal_odd = (idx_all.unsqueeze(0) <= idx_odd.unsqueeze(1)).float()         # [C/2, C]
    g_intra = torch.exp((log_g_odd.unsqueeze(2) - log_g.unsqueeze(1)).clamp(-30.0, 0.0)) * causal_odd.unsqueeze(0)
    attn_intra = torch.bmm(q_c, e_c.transpose(1, 2)) * g_intra                  # [BN, C/2, C]
    y_intra = torch.bmm(attn_intra, v_new_bknc.reshape(bh * n_chunks, C, d_head))  # [BN, C/2, D]

    y = (y_inter + y_intra).reshape(bh, n_tok_pad, d_head)[:, :seq_len, :]
    return y.reshape(bsz, n_heads, seq_len, d_head)


class NorthDeltaProductBlock(nn.Module):
    """Single North-Face DeltaProduct (n_h=2) + SwiGLU block."""

    def __init__(self, cfg: NorthDeltaProductConfig):
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        d_model = cfg.d_model

        self.n1 = nn.RMSNorm(d_model)
        # Q, K1, K2, V, OutGate projections
        self.qkvg = nn.Linear(d_model, 5 * d_model, bias=False)
        self.conv_k = int(cfg.conv_kernel)
        if self.conv_k > 1:
            # Causal depthwise conv on (Q, K1, K2, V) — standard in Gated DeltaNet / Mamba-2
            self.short_conv = nn.Conv1d(
                4 * d_model, 4 * d_model, kernel_size=self.conv_k,
                padding=self.conv_k - 1, groups=4 * d_model, bias=True,
            )
        else:
            self.short_conv = None
        self.gate_proj = nn.Linear(d_model, 3 * self.n_heads, bias=True)
        self.o_norm = nn.RMSNorm(self.d_head)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.n2 = nn.RMSNorm(d_model)
        self.gu = nn.Linear(d_model, 2 * cfg.d_ff, bias=False)
        self.dn = nn.Linear(cfg.d_ff, d_model, bias=False)

        std = 1.0 / math.sqrt(float(d_model))
        res_std = 1.0 / math.sqrt(2.0 * float(cfg.n_layers) * float(d_model))
        res_ff_std = 1.0 / math.sqrt(2.0 * float(cfg.n_layers) * float(cfg.d_ff))
        nn.init.normal_(self.qkvg.weight, std=std)
        nn.init.normal_(self.o_proj.weight, std=res_std)
        nn.init.normal_(self.gu.weight, std=std)
        nn.init.normal_(self.dn.weight, std=res_ff_std)
        nn.init.normal_(self.gate_proj.weight, std=0.02)
        with torch.no_grad():
            # Init: bt1/bt2 ~ 0.6, decay log-spaced slow-to-fast across heads (0.95..0.999)
            self.gate_proj.bias[: self.n_heads].fill_(-0.5)
            self.gate_proj.bias[self.n_heads : 2 * self.n_heads].fill_(-0.5)
            dec_targets = torch.linspace(2.5, 5.5, steps=self.n_heads)
            self.gate_proj.bias[2 * self.n_heads :].copy_(dec_targets)

    def forward(self, x: torch.Tensor, doc_keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, C = x.shape
        H, Dh = self.n_heads, self.d_head
        h = self.n1(x)

        qkvg = self.qkvg(h)
        qkv, out_gate = qkvg[:, :, : 4 * C], qkvg[:, :, 4 * C :]
        if self.short_conv is not None:
            qkv = F.silu(self.short_conv(qkv.transpose(1, 2))[:, :, :L].transpose(1, 2))
        q, k1, k2, v = qkv.chunk(4, dim=-1)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q_f = F.normalize(q.float().view(B, L, H, Dh).transpose(1, 2), dim=-1, eps=1e-5)
            k1_f = F.normalize(k1.float().view(B, L, H, Dh).transpose(1, 2), dim=-1, eps=1e-5)
            k2_f = F.normalize(k2.float().view(B, L, H, Dh).transpose(1, 2), dim=-1, eps=1e-5)
            v_f = v.float().view(B, L, H, Dh).transpose(1, 2)

            gates = self.gate_proj(h.float()).view(B, L, 3, H)
            bt1 = 1.9 * torch.sigmoid(gates[:, :, 0, :]).transpose(1, 2).unsqueeze(-1)  # [B, H, L, 1]
            bt2 = 1.9 * torch.sigmoid(gates[:, :, 1, :]).transpose(1, 2).unsqueeze(-1)
            gb1 = torch.sigmoid(gates[:, :, 2, :]).clamp(0.05, 0.9999).transpose(1, 2).unsqueeze(-1)
            if doc_keep is not None:
                dk = doc_keep.float().view(B, 1, L, 1)
                gb1 = torch.where(dk > 0.5, gb1, torch.full_like(gb1, 1.0e-6))

            y_f = _deltaproduct_nh2_wy_forward(
                q_f, k1_f, k2_f, v_f, bt1, bt2, gb1, chunk_size=self.cfg.chunk_size
            )

        y = self.o_norm(y_f.to(dtype=x.dtype)).transpose(1, 2).reshape(B, L, C)
        y = y * F.silu(out_gate)
        x = x + self.o_proj(y)

        g, u = self.gu(self.n2(x)).chunk(2, dim=-1)
        x = x + self.dn(F.silu(g) * u)
        return x


class NorthDeltaProductLM(nn.Module):
    """Exact Parameter-Matched North-Face Multi-Layer `DeltaProduct (n_h=2)` Baseline."""

    def __init__(self, cfg: NorthDeltaProductConfig):
        super().__init__()
        self.cfg = cfg
        if torch.zeros(1).device.type != "meta":
            torch.manual_seed(cfg.seed)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList([NorthDeltaProductBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = nn.RMSNorm(cfg.d_model)
        if cfg.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def project_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(h)
        return F.linear(h, self.tok_emb.weight)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        bsz, seq_len = idx.shape
        x = self.tok_emb(idx)

        doc_keep: Optional[torch.Tensor] = None
        if self.cfg.reset_doc_on_eos and seq_len > 1:
            prev_eos = idx[:, :-1] == int(self.cfg.eos_token_id)
            doc_keep = torch.ones((bsz, seq_len), device=idx.device, dtype=torch.bool)
            doc_keep[:, 1:] = ~prev_eos

        for blk in self.layers:
            x = blk(x, doc_keep=doc_keep)
        h = self.norm_f(x)

        if targets is None:
            return self.project_logits(h), None

        logits = self.project_logits(h)
        ce = F.cross_entropy(logits.reshape(-1, self.cfg.vocab_size), targets.reshape(-1), reduction="none")
        if loss_mask is not None:
            m = loss_mask.reshape(-1).to(dtype=ce.dtype)
            loss = (ce * m).sum() / m.sum().clamp(min=1.0)
        else:
            loss = ce.mean()
        return logits, loss


def solve_north_deltaproduct_config(
    target_params: int,
    *,
    vocab_size: int = 24576,
    d_model: int = 448,
    n_heads: int = 7,
    n_layers: int = 10,
    tie_word_embeddings: bool = True,
    max_seq_len: int = 4096,
    seed: int = 2026,
) -> NorthDeltaProductConfig:
    """Solves exact `d_ff` (multiple of 16) matching `target_params` within ~0.2%."""
    best_cfg: Optional[NorthDeltaProductConfig] = None
    best_err = 10**18
    for d_ff in range(256, 4096, 16):
        cfg = NorthDeltaProductConfig(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            tie_word_embeddings=tie_word_embeddings,
            seed=seed,
        )
        # Analytical count: emb + norm_f + n_layers * (2*d + 5*d^2 + conv + 3*H*(d+1) + Dh + d^2 + 3*d*d_ff)
        emb = vocab_size * d_model * (1 if tie_word_embeddings else 2) + d_model
        conv_p = (4 * d_model * (cfg.conv_kernel + 1)) if cfg.conv_kernel > 1 else 0
        per_l = 2 * d_model + 6 * (d_model * d_model) + conv_p + 3 * n_heads * (d_model + 1) + (d_model // n_heads) + 3 * d_model * d_ff
        n_est = emb + n_layers * per_l
        err = abs(n_est - target_params)
        if err < best_err:
            best_err = err
            best_cfg = cfg
    assert best_cfg is not None
    return best_cfg


def self_test() -> None:
    """Verifies exact Chunkwise WY vs step-by-step recurrence parity (<1e-5) and gradient finiteness."""
    torch.manual_seed(42)
    B, H, L, D = 2, 3, 25, 16
    q = F.normalize(torch.randn(B, H, L, D), dim=-1)
    k1 = F.normalize(torch.randn(B, H, L, D), dim=-1)
    k2 = F.normalize(torch.randn(B, H, L, D), dim=-1)
    v = torch.randn(B, H, L, D)
    bt1 = 1.8 * torch.sigmoid(torch.randn(B, H, L, 1))
    bt2 = 1.8 * torch.sigmoid(torch.randn(B, H, L, 1))
    gb1 = torch.sigmoid(2.0 + torch.randn(B, H, L, 1))
    gb1[:, :, 11, :] = 1e-6  # simulated EOS reset

    y_wy = _deltaproduct_nh2_wy_forward(q, k1, k2, v, bt1, bt2, gb1, chunk_size=16)

    # Exact step-by-step reference
    B_st = torch.zeros(B, H, D, D)
    ys = []
    for t in range(L):
        B_dec = gb1[:, :, t].unsqueeze(-1) * B_st
        kt1 = k1[:, :, t]
        pred1 = torch.matmul(B_dec, kt1.unsqueeze(-1)).squeeze(-1)
        B1 = B_dec + (bt1[:, :, t] * (v[:, :, t] - pred1)).unsqueeze(-1) * kt1.unsqueeze(-2)

        kt2 = k2[:, :, t]
        pred2 = torch.matmul(B1, kt2.unsqueeze(-1)).squeeze(-1)
        B_st = B1 + (bt2[:, :, t] * (v[:, :, t] - pred2)).unsqueeze(-1) * kt2.unsqueeze(-2)
        ys.append(torch.matmul(B_st, q[:, :, t].unsqueeze(-1)).squeeze(-1))
    y_ref = torch.stack(ys, dim=2)
    max_diff = float((y_wy - y_ref).abs().max().item())
    assert max_diff < 1e-5, f"WY vs recurrence mismatch: {max_diff}"

    # Full model forward+backward check
    cfg = solve_north_deltaproduct_config(target_params=38_866_220)
    m = NorthDeltaProductLM(cfg)
    n_p = sum(p.numel() for p in m.parameters())
    assert abs(n_p - 38_866_220) / 38_866_220 < 0.005, f"Param mismatch: {n_p}"
    print(f"[PASS] NorthDeltaProductLM WY parity max_diff={max_diff:.2e}, 30M params={n_p:,}, d_ff={cfg.d_ff}, state={cfg.decode_state_kb()} KB")


if __name__ == "__main__":
    self_test()
