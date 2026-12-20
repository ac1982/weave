"""Weight-Shared Looped `DeltaProduct (n_h=2)` Models for Exact Telescopic Attribution.

Implements two exact-parameter-matched (`~39.3M`) weight-shared `T=4` looped models sharing the
EXACT same `_TritonWYInterChunkScanFn` (`C=64`, `d_head=64`) kernel and `[d_model, V]` tied head:
  1. `looped_dp_1tickwrite` (`wavefront_write=False`):
     - 1 shared fat super-block (`d_model=768, n_heads=12, d_head=64`) looped `T=4` ticks;
     - Writes to `DeltaProduct` memory `B_t` ONLY on Tick 0; Ticks 1..3 generate fresh queries
       `q^(tick)` from updated hidden states and re-query the SAME Tick-0 `B_t` (Cross-Token Depth = 1,
       exact dense/headed structural clone of `Cortex v3.3`!).
  2. `looped_dp_wavefront` (`wavefront_write=True`):
     - Identical parameter tensors (`0` parameter delta vs `looped_dp_1tickwrite`!);
     - Runs a `DeltaProduct` WY write+read scan on EVERY tick `0, 1, 2, 3` across `t=1..L`,
       raising Cross-Token Compositional Depth from `1` to `4` (100% GPU parallel WY scan) —
       serving both as the exact OFAT test of wavefront multi-tick writeback AND as the
       Option-2 ("Looped Dense Hybrid") prototype!
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Optional, Tuple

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
class LoopedDeltaProductConfig:
    vocab_size: int = 24576
    max_seq_len: int = 4096
    d_model: int = 768
    n_heads: int = 12
    n_ticks: int = 4
    d_ff: int = 7296
    conv_kernel: int = 4
    wavefront_write: bool = True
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
        n_mem_layers = self.n_ticks if self.wavefront_write else 1
        mat_bytes = n_mem_layers * self.n_heads * self.d_head * self.d_head * 4
        conv_bytes = n_mem_layers * 4 * self.d_model * max(0, self.conv_kernel - 1) * 2
        return round((mat_bytes + conv_bytes) / 1024.0, 2)


def _wy_prepare_pack(
    k1: torch.Tensor,        # [B, H, L, D] fp32 (normalized)
    k2: torch.Tensor,        # [B, H, L, D] fp32 (normalized)
    v: torch.Tensor,         # [B, H, L, D] fp32
    bt1: torch.Tensor,       # [B, H, L, 1] fp32
    bt2: torch.Tensor,       # [B, H, L, 1] fp32
    gb1: torch.Tensor,       # [B, H, L, 1] fp32
    chunk_size: int = 64,
) -> Dict[str, Any]:
    """Solves zero-materialization Chunkwise WY pack for `B_t`, reusable across multiple tick queries."""
    bsz, n_heads, seq_len, d_head = k1.shape
    bh = bsz * n_heads
    dev = k1.device
    tc_dt = _tc_dtype(dev)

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
    e_c = k_2.reshape(bh * n_chunks, C, d_head)
    v_c = v_2.reshape(bh * n_chunks, C, d_head)
    bt_c = bt_2.reshape(bh * n_chunks, C, 1)
    gb_c = gb_2.reshape(bh * n_chunks, C, 1)

    log_g = torch.log(gb_c.clamp(min=1e-6)).squeeze(-1).cumsum(dim=-1)
    g_ratio = torch.exp((log_g.unsqueeze(2) - log_g.unsqueeze(1)).clamp(-30.0, 0.0))
    k_gram = torch.bmm(e_c, e_c.transpose(1, 2))
    L_mat = (bt_c * g_ratio * k_gram) * strict_tril.unsqueeze(0)
    eye_c = torch.eye(C, device=dev, dtype=torch.float32).unsqueeze(0)
    rhs_u = bt_c * v_c
    g_from_0 = torch.exp(log_g.clamp(min=-30.0)).unsqueeze(-1)
    rhs_w = bt_c * g_from_0 * e_c
    rhs_all = torch.cat([rhs_u, rhs_w], dim=-1)
    uw = torch.linalg.solve_triangular(eye_c + L_mat, rhs_all, upper=False, unitriangular=True)
    u_all = uw[:, :, :d_head].reshape(bh, n_chunks, C, d_head)
    w_all = uw[:, :, d_head:].reshape(bh, n_chunks, C, d_head)

    log_g_end = log_g[:, -1:]
    g_to_end = torch.exp((log_g_end - log_g).clamp(-30.0, 0.0)).unsqueeze(-1)
    e_to_end = (e_c * g_to_end).reshape(bh, n_chunks, C, d_head)
    g_end = torch.exp(log_g_end.clamp(min=-30.0)).reshape(bh, n_chunks, 1, 1)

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
        b_init_bknc = torch.stack(b_list, dim=1)
        v_new_bknc = torch.stack(v_list, dim=1)

    return {
        "bsz": bsz,
        "n_heads": n_heads,
        "bh": bh,
        "seq_len": seq_len,
        "d_head": d_head,
        "C": C,
        "n_chunks": n_chunks,
        "b_init": b_init_bknc.reshape(bh * n_chunks, d_head, d_head),
        "v_new": v_new_bknc.reshape(bh * n_chunks, C, d_head),
        "e_c": e_c,
        "log_g": log_g,
    }


def _wy_query_pack(pack: Dict[str, Any], q: torch.Tensor) -> torch.Tensor:
    """Queries a prepared WY pack `B_t` with `q [B, H, L, D]` fp32 -> `y [B, H, L, D]` fp32."""
    bsz, n_heads, seq_len, d_head = pack["bsz"], pack["n_heads"], pack["seq_len"], pack["d_head"]
    bh, C, n_chunks = pack["bh"], pack["C"], pack["n_chunks"]
    dev = q.device

    q_bh = q.reshape(bh, seq_len, d_head)
    c_half = C // 2
    n_tok_pad = n_chunks * c_half
    if n_tok_pad > seq_len:
        q_bh = F.pad(q_bh, (0, 0, 0, n_tok_pad - seq_len))
    q_c = q_bh.reshape(bh * n_chunks, c_half, d_head)

    log_g = pack["log_g"]
    log_g_odd = log_g[:, 1::2]
    g_odd = torch.exp(log_g_odd.clamp(min=-30.0)).unsqueeze(-1)
    y_inter = g_odd * torch.bmm(q_c, pack["b_init"].transpose(1, 2))

    idx_odd = torch.arange(1, C, 2, device=dev)
    idx_all = torch.arange(0, C, device=dev)
    causal_odd = (idx_all.unsqueeze(0) <= idx_odd.unsqueeze(1)).float()
    g_intra = torch.exp((log_g_odd.unsqueeze(2) - log_g.unsqueeze(1)).clamp(-30.0, 0.0)) * causal_odd.unsqueeze(0)
    attn_intra = torch.bmm(q_c, pack["e_c"].transpose(1, 2)) * g_intra
    y_intra = torch.bmm(attn_intra, pack["v_new"])

    y = (y_inter + y_intra).reshape(bh, n_tok_pad, d_head)[:, :seq_len, :]
    return y.reshape(bsz, n_heads, seq_len, d_head)


class LoopedDeltaProductLM(nn.Module):
    """Weight-Shared `T`-Tick Looped DeltaProduct LM (`1tickwrite` vs `wavefront`)."""

    def __init__(self, cfg: LoopedDeltaProductConfig):
        super().__init__()
        self.cfg = cfg
        if torch.zeros(1).device.type != "meta":
            torch.manual_seed(cfg.seed)

        d_model = cfg.d_model
        H, Dh = cfg.n_heads, cfg.d_head
        T = cfg.n_ticks

        self.tok_emb = nn.Embedding(cfg.vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        # Per-tick lightweight RMSNorms (keeps multi-tick shared-weight dynamics well-conditioned)
        self.n1_ticks = nn.ModuleList([nn.RMSNorm(d_model) for _ in range(T)])
        self.n2_ticks = nn.ModuleList([nn.RMSNorm(d_model) for _ in range(T)])

        # Shared Cortical Super-Block Weights (reused across all T ticks!)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k1k2v_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.g_out_proj = nn.Linear(d_model, d_model, bias=False)
        self.conv_k = int(cfg.conv_kernel)
        if self.conv_k > 1:
            self.q_conv = nn.Conv1d(d_model, d_model, kernel_size=self.conv_k, padding=self.conv_k - 1, groups=d_model, bias=True)
            self.kv_conv = nn.Conv1d(3 * d_model, 3 * d_model, kernel_size=self.conv_k, padding=self.conv_k - 1, groups=3 * d_model, bias=True)
        else:
            self.q_conv = None
            self.kv_conv = None

        self.gate_proj = nn.Linear(d_model, 3 * H, bias=True)
        self.o_norm = nn.RMSNorm(Dh)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.gu = nn.Linear(d_model, 2 * cfg.d_ff, bias=False)
        self.dn = nn.Linear(cfg.d_ff, d_model, bias=False)

        self.norm_f = nn.RMSNorm(d_model)
        self.lm_head = None if cfg.tie_word_embeddings else nn.Linear(d_model, cfg.vocab_size, bias=False)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

        std = 1.0 / math.sqrt(float(d_model))
        res_std = 1.0 / math.sqrt(2.0 * float(T) * float(d_model))
        res_ff_std = 1.0 / math.sqrt(2.0 * float(T) * float(cfg.d_ff))
        nn.init.normal_(self.q_proj.weight, std=std)
        nn.init.normal_(self.k1k2v_proj.weight, std=std)
        nn.init.normal_(self.g_out_proj.weight, std=std)
        nn.init.normal_(self.o_proj.weight, std=res_std)
        nn.init.normal_(self.gu.weight, std=std)
        nn.init.normal_(self.dn.weight, std=res_ff_std)
        nn.init.normal_(self.gate_proj.weight, std=0.02)
        with torch.no_grad():
            self.gate_proj.bias[:H].fill_(-0.5)
            self.gate_proj.bias[H : 2 * H].fill_(-0.5)
            self.gate_proj.bias[2 * H :].copy_(torch.linspace(2.5, 5.5, steps=H))

    def project_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(h)
        return F.linear(h, self.tok_emb.weight)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        num_ticks: Optional[int] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, L = idx.shape
        C = self.cfg.d_model
        H, Dh = self.cfg.n_heads, self.cfg.d_head
        x = self.tok_emb(idx)

        doc_keep: Optional[torch.Tensor] = None
        if self.cfg.reset_doc_on_eos and L > 1:
            prev_eos = idx[:, :-1] == int(self.cfg.eos_token_id)
            doc_keep = torch.ones((B, L), device=idx.device, dtype=torch.bool)
            doc_keep[:, 1:] = ~prev_eos

        cached_pack: Optional[Dict[str, Any]] = None
        n_run = int(num_ticks if num_ticks is not None else self.cfg.n_ticks)
        # Ensure all parameters receive gradients even in 1tickwrite mode (tick 0 writes k1k2v & gate_proj)
        for tick in range(n_run):
            t_norm = min(tick, self.cfg.n_ticks - 1)
            h = self.n1_ticks[t_norm](x)
            q_raw = self.q_proj(h)
            if self.q_conv is not None:
                q_raw = F.silu(self.q_conv(q_raw.transpose(1, 2))[:, :, :L].transpose(1, 2))
            out_gate = self.g_out_proj(h)

            do_write = bool(self.cfg.wavefront_write) or (tick == 0)
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                q_f = F.normalize(q_raw.float().view(B, L, H, Dh).transpose(1, 2), dim=-1, eps=1e-5)
                if do_write:
                    kv_raw = self.k1k2v_proj(h)
                    if self.kv_conv is not None:
                        kv_raw = F.silu(self.kv_conv(kv_raw.transpose(1, 2))[:, :, :L].transpose(1, 2))
                    k1, k2, v = kv_raw.chunk(3, dim=-1)
                    k1_f = F.normalize(k1.float().view(B, L, H, Dh).transpose(1, 2), dim=-1, eps=1e-5)
                    k2_f = F.normalize(k2.float().view(B, L, H, Dh).transpose(1, 2), dim=-1, eps=1e-5)
                    v_f = v.float().view(B, L, H, Dh).transpose(1, 2)

                    gates = self.gate_proj(h.float()).view(B, L, 3, H)
                    bt1 = 1.9 * torch.sigmoid(gates[:, :, 0, :]).transpose(1, 2).unsqueeze(-1)
                    bt2 = 1.9 * torch.sigmoid(gates[:, :, 1, :]).transpose(1, 2).unsqueeze(-1)
                    gb1 = torch.sigmoid(gates[:, :, 2, :]).clamp(0.05, 0.9999).transpose(1, 2).unsqueeze(-1)
                    if doc_keep is not None:
                        dk = doc_keep.float().view(B, 1, L, 1)
                        gb1 = torch.where(dk > 0.5, gb1, torch.full_like(gb1, 1.0e-6))

                    cached_pack = _wy_prepare_pack(
                        k1_f, k2_f, v_f, bt1, bt2, gb1, chunk_size=self.cfg.chunk_size
                    )
                assert cached_pack is not None
                y_f = _wy_query_pack(cached_pack, q_f)

            y = self.o_norm(y_f.to(dtype=x.dtype)).transpose(1, 2).reshape(B, L, C)
            y = y * F.silu(out_gate)
            x = x + self.o_proj(y)

            g, u = self.gu(self.n2_ticks[t_norm](x)).chunk(2, dim=-1)
            x = x + self.dn(F.silu(g) * u)

        h_fin = self.norm_f(x)
        if targets is None:
            return self.project_logits(h_fin), None

        logits = self.project_logits(h_fin)
        ce = F.cross_entropy(logits.reshape(-1, self.cfg.vocab_size), targets.reshape(-1), reduction="none")
        if loss_mask is not None:
            m = loss_mask.reshape(-1).to(dtype=ce.dtype)
            loss = (ce * m).sum() / m.sum().clamp(min=1.0)
        else:
            loss = ce.mean()
        return logits, loss


def solve_looped_deltaproduct_config(
    target_params: int,
    *,
    wavefront_write: bool,
    vocab_size: int = 24576,
    d_model: int = 768,
    n_heads: int = 12,
    n_ticks: int = 4,
    tie_word_embeddings: bool = True,
    max_seq_len: int = 4096,
    seed: int = 2026,
) -> LoopedDeltaProductConfig:
    """Solves exact `d_ff` (multiple of 16) matching `target_params` identically for both modes."""
    best_cfg: Optional[LoopedDeltaProductConfig] = None
    best_err = 10**18
    for d_ff in range(512, 16384, 16):
        cfg = LoopedDeltaProductConfig(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            d_model=d_model,
            n_heads=n_heads,
            n_ticks=n_ticks,
            d_ff=d_ff,
            wavefront_write=wavefront_write,
            tie_word_embeddings=tie_word_embeddings,
            seed=seed,
        )
        emb = vocab_size * d_model * (1 if tie_word_embeddings else 2) + d_model
        norms = 2 * n_ticks * d_model + (d_model // n_heads)
        conv_p = (4 * d_model * (cfg.conv_kernel + 1)) if cfg.conv_kernel > 1 else 0
        shared = 6 * (d_model * d_model) + conv_p + 3 * n_heads * (d_model + 1) + 3 * d_model * d_ff
        n_est = emb + norms + shared
        err = abs(n_est - target_params)
        if err < best_err:
            best_err = err
            best_cfg = cfg
    assert best_cfg is not None
    return best_cfg


def self_test() -> None:
    torch.manual_seed(7)
    target = 39_295_005
    c1 = solve_looped_deltaproduct_config(target, wavefront_write=False)
    c2 = solve_looped_deltaproduct_config(target, wavefront_write=True)
    m1 = LoopedDeltaProductLM(c1)
    m2 = LoopedDeltaProductLM(c2)
    n1 = sum(p.numel() for p in m1.parameters())
    n2 = sum(p.numel() for p in m2.parameters())
    assert n1 == n2, f"Param count must be identical: {n1} vs {n2}"
    idx = torch.randint(1, 1000, (2, 32))
    tgt = torch.randint(1, 1000, (2, 32))
    _, l1 = m1(idx, targets=tgt)
    l1.backward()
    _, l2 = m2(idx, targets=tgt)
    l2.backward()
    print(f"[PASS] LoopedDeltaProductLM exact iso-param={n1:,} (d_ff={c1.d_ff}), 1tick_state={c1.decode_state_kb()} KB, wf_state={c2.decode_state_kb()} KB")


if __name__ == "__main__":
    self_test()
