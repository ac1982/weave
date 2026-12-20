"""`DeltaFlowLoopLM` — From-Scratch Dynamic Out-of-Order Operator Orchestration (`Delta` Flow Loop).

Implements the exact paired comparison for "Idea 2" (From-Scratch Scientific Falsification of
`Delta`-orchestrated out-of-order dynamic looping, e.g. `Op_5 -> Op_1 -> Op_0 -> Op_1 -> EXIT`):
  1. `Prelude` (`1` fixed `NorthDeltaProductBlock`) + `Pool` of `M` distinct `FlowPoolOperator`
     blocks executed for `K` recurrent flow steps + `Coda` (`1` fixed `NorthDeltaProductBlock`).
  2. Two strictly matched modes (`Iso-Params` + `Iso-FLOPs` + `Zero Aux Loss`, `total_loss == pure_ce_loss`):
     - `flow_mode="fixed_order"` (Baseline 2):
       Executes pool operators in deterministic cyclic order `0 -> 1 -> ... -> M-1 -> 0 -> 1 ...`
       for `K` steps (`1 + K + 1` total block executions/token).
     - `flow_mode="delta_flow"` (Ours — `Delta(h^(k))` Free Out-of-Order Flow Loop):
       At each step `k = 0 .. K-1`, `Delta(h_t^(k))` dynamically picks `1` operator `m* in {0..M-1}`
       per token via Top-1 multiplicative sigmoid gating (`2 * sigmoid(s_{m*})`, `= 1.0` at zero-init)
       with DeepSeek-V3 / Weave Zero-Aux-Loss Homeostatic Bias EMA (`router_bias` updated under
       `torch.no_grad()` so `total_loss == pure_ce_loss` and zero router collapse!), plus a continuous
       `Continue / Exit` gate (`p_cont in (0, 1)`) allowing easy tokens to early-exit (`dx -> 0`,
       memory write `beta -> 0`) and hard tokens to iterate or run extra steps `K_eval > K_train` at
       inference time.
  3. Tracks rich empirical flow diagnostics (`operator_usage`, `[M, M]` step-to-step `transition_matrix`,
     `back_jump_rate` `P(j < i)`, `self_repeat_rate` `P(j == i)`, `cyclic_next_rate`, and per-step
     `continue_prob`) for zero-trust auditing.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.north_south_30m.north_deltaproduct import (
    NorthDeltaProductBlock,
    NorthDeltaProductConfig,
    _deltaproduct_nh2_wy_forward,
)


@dataclass
class DeltaFlowLoopConfig:
    vocab_size: int = 24576
    max_seq_len: int = 4096
    d_model: int = 448
    n_heads: int = 7
    n_pool_ops: int = 6          # M distinct operators in the shared pool
    n_pool_steps: int = 8        # K recurrent steps through the pool (total depth = 1 + K + 1 = 10!)
    d_ff: int = 1632
    conv_kernel: int = 4
    flow_mode: str = "delta_flow"  # "fixed_order" | "delta_flow"
    use_exit_gate: bool = True
    homeo_bias_lr: float = 0.001
    homeo_bias_clip: float = 0.30
    tie_word_embeddings: bool = True
    reset_doc_on_eos: bool = True
    eos_token_id: int = 0
    chunk_size: int = 64
    seed: int = 2026

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def total_exec_steps(self) -> int:
        return 2 + int(self.n_pool_steps)

    def decode_state_kb(self, n_pool_steps: Optional[int] = None) -> float:
        k_steps = int(n_pool_steps if n_pool_steps is not None else self.n_pool_steps)
        n_total_steps = 2 + k_steps
        mat_bytes = n_total_steps * self.n_heads * self.d_head * self.d_head * 4
        conv_bytes = n_total_steps * 4 * self.d_model * max(0, self.conv_kernel - 1) * 2
        return round((mat_bytes + conv_bytes) / 1024.0, 2)


class FlowPoolOperator(nn.Module):
    """Single distinct specialist operator `Op_m` inside the `M`-operator pool."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, total_steps: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ff = d_ff

        self.qkvg = nn.Linear(d_model, 5 * d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, 3 * n_heads, bias=True)
        self.o_norm = nn.RMSNorm(self.d_head)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.gu = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.dn = nn.Linear(d_ff, d_model, bias=False)

        std = 1.0 / math.sqrt(float(d_model))
        res_std = 1.0 / math.sqrt(2.0 * float(total_steps) * float(d_model))
        res_ff_std = 1.0 / math.sqrt(2.0 * float(total_steps) * float(d_ff))
        nn.init.normal_(self.qkvg.weight, std=std)
        nn.init.normal_(self.o_proj.weight, std=res_std)
        nn.init.normal_(self.gu.weight, std=std)
        nn.init.normal_(self.dn.weight, std=res_ff_std)
        nn.init.normal_(self.gate_proj.weight, std=0.02)
        with torch.no_grad():
            self.gate_proj.bias[:n_heads].fill_(-0.5)
            self.gate_proj.bias[n_heads : 2 * n_heads].fill_(-0.5)
            self.gate_proj.bias[2 * n_heads :].copy_(torch.linspace(2.5, 5.5, steps=n_heads))


class DeltaFlowLoopLM(nn.Module):
    """Prelude + `M`-Operator Pool (`fixed_order` vs `delta_flow`) + Coda Language/Reasoning Model."""

    def __init__(self, cfg: DeltaFlowLoopConfig):
        super().__init__()
        assert cfg.flow_mode in ("fixed_order", "delta_flow"), f"Unknown flow_mode={cfg.flow_mode}"
        self.cfg = cfg
        if torch.zeros(1).device.type != "meta":
            torch.manual_seed(cfg.seed)

        d_model = cfg.d_model
        M = cfg.n_pool_ops
        K = cfg.n_pool_steps
        tot_steps = cfg.total_exec_steps

        self.tok_emb = nn.Embedding(cfg.vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        blk_cfg = NorthDeltaProductConfig(
            vocab_size=cfg.vocab_size,
            max_seq_len=cfg.max_seq_len,
            d_model=d_model,
            n_heads=cfg.n_heads,
            n_layers=tot_steps,
            d_ff=cfg.d_ff,
            conv_kernel=cfg.conv_kernel,
            tie_word_embeddings=cfg.tie_word_embeddings,
            reset_doc_on_eos=cfg.reset_doc_on_eos,
            eos_token_id=cfg.eos_token_id,
            chunk_size=cfg.chunk_size,
            seed=cfg.seed,
        )
        self.prelude = NorthDeltaProductBlock(blk_cfg)
        self.coda = NorthDeltaProductBlock(blk_cfg)

        self.pool_ops = nn.ModuleList(
            [FlowPoolOperator(d_model, cfg.n_heads, cfg.d_ff, tot_steps) for _ in range(M)]
        )
        # Per-flow-step norms & continuous causal short convolutions in shared QKV space
        self.step_n1 = nn.ModuleList([nn.RMSNorm(d_model) for _ in range(K)])
        self.step_n2 = nn.ModuleList([nn.RMSNorm(d_model) for _ in range(K)])
        if cfg.conv_kernel > 1:
            self.step_convs = nn.ModuleList([
                nn.Conv1d(
                    4 * d_model, 4 * d_model,
                    kernel_size=cfg.conv_kernel,
                    padding=cfg.conv_kernel - 1,
                    groups=4 * d_model,
                    bias=True,
                )
                for _ in range(K)
            ])
        else:
            self.step_convs = None

        if cfg.flow_mode == "delta_flow":
            # Named `district_router` / `*_emb` so WeaveMuonHybridOptimizer automatically places small
            # routing projections on smooth AdamW rather than unit-singular-value Newton-Schulz Muon.
            self.step_cue_emb = nn.Parameter(torch.zeros(K, d_model))
            self.district_router = nn.Linear(d_model, M, bias=False)
            nn.init.normal_(self.district_router.weight, mean=0.0, std=0.01)
            if cfg.use_exit_gate:
                self.exit_router_emb = nn.Linear(d_model, 1, bias=True)
                nn.init.zeros_(self.exit_router_emb.weight)
                nn.init.constant_(self.exit_router_emb.bias, 2.2)  # sigmoid(2.2) ~ 0.90 initial continue
            else:
                self.exit_router_emb = None
        else:
            self.step_cue_emb = None
            self.district_router = None
            self.exit_router_emb = None

        # Zero-Aux-Loss physiological homeostatic buffers & empirical flow counters
        self.register_buffer("router_bias", torch.zeros(M, dtype=torch.float32))
        self.register_buffer("op_load_ema", torch.full((M,), 1.0 / float(M), dtype=torch.float32))
        self.register_buffer("op_counts", torch.zeros(M, dtype=torch.float64), persistent=False)
        self.register_buffer("trans_counts", torch.zeros((M, M), dtype=torch.float64), persistent=False)
        self.register_buffer("step_cont_sum", torch.zeros(K, dtype=torch.float64), persistent=False)
        self.register_buffer("step_tok_count", torch.zeros(1, dtype=torch.float64), persistent=False)

        self.norm_f = nn.RMSNorm(d_model)
        if cfg.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(d_model, cfg.vocab_size, bias=False)
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def reset_flow_stats(self) -> None:
        with torch.no_grad():
            self.op_counts.zero_()
            self.trans_counts.zero_()
            self.step_cont_sum.zero_()
            self.step_tok_count.zero_()

    @torch.no_grad()
    def get_flow_diagnostics(self) -> Dict[str, Any]:
        M = self.cfg.n_pool_ops
        K = self.cfg.n_pool_steps
        tot_op = float(self.op_counts.sum().item())
        if tot_op <= 0.0:
            usage = [round(1.0 / M, 4)] * M
        else:
            usage = [round(float(c / tot_op), 4) for c in self.op_counts.cpu().tolist()]

        tc = self.trans_counts.cpu()
        tot_tr = float(tc.sum().item())
        if tot_tr > 0.0:
            row_sums = tc.sum(dim=-1, keepdim=True).clamp(min=1.0)
            tmat = (tc / row_sums).tolist()
            tmat_round = [[round(float(v), 4) for v in row] for row in tmat]
            back_jumps = 0.0
            self_rep = 0.0
            cyc_next = 0.0
            fwd_skip = 0.0
            for i in range(M):
                for j in range(M):
                    v = float(tc[i, j].item())
                    if j == i:
                        self_rep += v
                    elif j == ((i + 1) % M):
                        cyc_next += v
                    elif j < i:
                        back_jumps += v
                    else:
                        fwd_skip += v
            back_rate = round(back_jumps / tot_tr, 4)
            rep_rate = round(self_rep / tot_tr, 4)
            cyc_rate = round(cyc_next / tot_tr, 4)
            skip_rate = round(fwd_skip / tot_tr, 4)
        else:
            tmat_round = [[0.0] * M for _ in range(M)]
            back_rate = rep_rate = cyc_rate = skip_rate = 0.0

        n_tok = max(1.0, float(self.step_tok_count.item()))
        step_p = [round(float(v / n_tok), 4) for v in self.step_cont_sum[:K].cpu().tolist()]
        u_t = torch.tensor(usage, dtype=torch.float64).clamp(min=1e-9)
        u_t = u_t / u_t.sum()
        ent_bits = float(-(u_t * torch.log2(u_t)).sum().item())
        max_bits = math.log2(float(M)) if M > 1 else 1.0

        return {
            "flow_mode": self.cfg.flow_mode,
            "n_pool_ops": M,
            "n_pool_steps": K,
            "operator_usage": usage,
            "operator_entropy_bits": round(ent_bits, 4),
            "operator_entropy_norm": round(ent_bits / max(1e-9, max_bits), 4),
            "alive_operators_gt_5pct": int(sum(1 for u in usage if u >= 0.05)),
            "back_jump_rate": back_rate,
            "self_repeat_rate": rep_rate,
            "cyclic_next_rate": cyc_rate,
            "forward_skip_rate": skip_rate,
            "step_continue_probs": step_p,
            "mean_effective_pool_steps": round(float(sum(step_p)), 3),
            "router_bias": [round(float(b), 4) for b in self.router_bias.cpu().tolist()],
            "transition_matrix": tmat_round,
        }

    def project_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(h)
        return F.linear(h, self.tok_emb.weight)

    def _run_fixed_step(
        self,
        x: torch.Tensor,
        step_idx: int,
        op_idx: int,
        doc_keep: Optional[torch.Tensor],
    ) -> torch.Tensor:
        B, L, C = x.shape
        H, Dh = self.cfg.n_heads, self.cfg.d_head
        k_norm = min(step_idx, self.cfg.n_pool_steps - 1)
        op = self.pool_ops[op_idx]

        h = self.step_n1[k_norm](x)
        qkvg = op.qkvg(h)
        qkv, out_gate = qkvg[:, :, : 4 * C], qkvg[:, :, 4 * C :]
        if self.step_convs is not None:
            qkv = F.silu(self.step_convs[k_norm](qkv.transpose(1, 2))[:, :, :L].transpose(1, 2))
        q, k1, k2, v = qkv.chunk(4, dim=-1)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q_f = F.normalize(q.float().reshape(B, L, H, Dh).transpose(1, 2), dim=-1, eps=1e-5)
            k1_f = F.normalize(k1.float().reshape(B, L, H, Dh).transpose(1, 2), dim=-1, eps=1e-5)
            k2_f = F.normalize(k2.float().reshape(B, L, H, Dh).transpose(1, 2), dim=-1, eps=1e-5)
            v_f = v.float().reshape(B, L, H, Dh).transpose(1, 2)

            gates = op.gate_proj(h.float()).reshape(B, L, 3, H)
            bt1 = 1.9 * torch.sigmoid(gates[:, :, 0, :]).transpose(1, 2).unsqueeze(-1)
            bt2 = 1.9 * torch.sigmoid(gates[:, :, 1, :]).transpose(1, 2).unsqueeze(-1)
            gb1 = torch.sigmoid(gates[:, :, 2, :]).clamp(0.05, 0.9999).transpose(1, 2).unsqueeze(-1)
            if doc_keep is not None:
                dk = doc_keep.float().reshape(B, 1, L, 1)
                gb1 = torch.where(dk > 0.5, gb1, torch.full_like(gb1, 1.0e-6))

            y_f = _deltaproduct_nh2_wy_forward(
                q_f, k1_f, k2_f, v_f, bt1, bt2, gb1, chunk_size=self.cfg.chunk_size
            )

        y = op.o_norm(y_f.to(dtype=x.dtype)).transpose(1, 2).reshape(B, L, C)
        y = y * F.silu(out_gate)
        x = x + op.o_proj(y)

        g_ff, u_ff = op.gu(self.step_n2[k_norm](x)).chunk(2, dim=-1)
        x = x + op.dn(F.silu(g_ff) * u_ff)
        return x

    def _run_delta_step(
        self,
        x: torch.Tensor,
        step_idx: int,
        prev_sel: Optional[torch.Tensor],
        doc_keep: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, C = x.shape
        N = B * L
        M = self.cfg.n_pool_ops
        H, Dh = self.cfg.n_heads, self.cfg.d_head
        k_norm = min(step_idx, self.cfg.n_pool_steps - 1)

        h = self.step_n1[k_norm](x)
        assert self.district_router is not None and self.step_cue_emb is not None
        r_in = h + self.step_cue_emb[k_norm].to(dtype=h.dtype)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            g_raw = torch.sigmoid(self.district_router(r_in.float()))  # [B, L, M] in (0, 1)
            sel_idx = (g_raw + self.router_bias.view(1, 1, M)).argmax(dim=-1)  # [B, L]
            g_sel = g_raw.gather(-1, sel_idx.unsqueeze(-1))  # [B, L, 1]
            op_scale = 2.0 * g_sel  # 1.0 at zero-init!
            if self.exit_router_emb is not None:
                p_cont = torch.sigmoid(self.exit_router_emb(r_in.float()))  # [B, L, 1]
            else:
                p_cont = torch.ones_like(op_scale)
            step_alpha = op_scale * p_cont  # [B, L, 1]

        # Zero-Aux-Loss homeostatic bias update & diagnostics (strictly no_grad)
        with torch.no_grad():
            flat_sel = sel_idx.reshape(-1)
            bc = torch.bincount(flat_sel, minlength=M).to(dtype=torch.float32)
            frac = bc / float(max(1, N))
            if self.training and self.cfg.homeo_bias_lr > 0.0:
                target = 1.0 / float(M)
                self.op_load_ema.mul_(0.99).add_(frac, alpha=0.01)
                delta_b = self.cfg.homeo_bias_lr * torch.sign(target - frac)
                self.router_bias.add_(delta_b).clamp_(-self.cfg.homeo_bias_clip, self.cfg.homeo_bias_clip)
                self.router_bias.sub_(self.router_bias.mean())

            self.op_counts.add_(bc.to(dtype=torch.float64))
            if step_idx < self.cfg.n_pool_steps:
                self.step_cont_sum[step_idx].add_(p_cont.sum().to(dtype=torch.float64))
                if step_idx == 0:
                    self.step_tok_count.add_(float(N))
            if prev_sel is not None:
                pair_idx = prev_sel.reshape(-1) * M + flat_sel
                t_bc = torch.bincount(pair_idx, minlength=M * M).to(dtype=torch.float64)
                self.trans_counts.add_(t_bc.view(M, M))

        # Grouped contiguous token dispatch over M=6 operators for QKVG + Gates
        flat_sel = sel_idx.reshape(-1)
        perm = torch.argsort(flat_sel)
        counts = torch.bincount(flat_sel, minlength=M).cpu().tolist()

        h_flat = h.reshape(N, C)
        h_sorted = h_flat[perm]

        qkvg_sorted = torch.empty((N, 5 * C), device=x.device, dtype=h.dtype)
        gates_sorted = torch.empty((N, 3 * H), device=x.device, dtype=torch.float32)

        off = 0
        for m_i in range(M):
            cnt = int(counts[m_i])
            if cnt > 0:
                op = self.pool_ops[m_i]
                hm = h_sorted[off : off + cnt]
                qkvg_sorted[off : off + cnt] = op.qkvg(hm)
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    gates_sorted[off : off + cnt] = op.gate_proj(hm.float())
                off += cnt

        qkvg_flat = torch.empty_like(qkvg_sorted)
        qkvg_flat[perm] = qkvg_sorted
        qkvg = qkvg_flat.reshape(B, L, 5 * C)

        gates_flat = torch.empty_like(gates_sorted)
        gates_flat[perm] = gates_sorted
        gates = gates_flat.reshape(B, L, 3, H)

        qkv, out_gate = qkvg[:, :, : 4 * C], qkvg[:, :, 4 * C :]
        if self.step_convs is not None:
            qkv = F.silu(self.step_convs[k_norm](qkv.transpose(1, 2))[:, :, :L].transpose(1, 2))
        q, k1, k2, v = qkv.chunk(4, dim=-1)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q_f = F.normalize(q.float().reshape(B, L, H, Dh).transpose(1, 2), dim=-1, eps=1e-5)
            k1_f = F.normalize(k1.float().reshape(B, L, H, Dh).transpose(1, 2), dim=-1, eps=1e-5)
            k2_f = F.normalize(k2.float().reshape(B, L, H, Dh).transpose(1, 2), dim=-1, eps=1e-5)
            v_f = v.float().reshape(B, L, H, Dh).transpose(1, 2)

            p_cont_hl = p_cont.transpose(1, 2).unsqueeze(-1)  # [B, 1, L, 1]
            bt1 = (1.9 * torch.sigmoid(gates[:, :, 0, :]).transpose(1, 2).unsqueeze(-1)) * p_cont_hl
            bt2 = (1.9 * torch.sigmoid(gates[:, :, 1, :]).transpose(1, 2).unsqueeze(-1)) * p_cont_hl
            gb1 = torch.sigmoid(gates[:, :, 2, :]).clamp(0.05, 0.9999).transpose(1, 2).unsqueeze(-1)
            if doc_keep is not None:
                dk = doc_keep.float().reshape(B, 1, L, 1)
                gb1 = torch.where(dk > 0.5, gb1, torch.full_like(gb1, 1.0e-6))

            y_f = _deltaproduct_nh2_wy_forward(
                q_f, k1_f, k2_f, v_f, bt1, bt2, gb1, chunk_size=self.cfg.chunk_size
            )

        # Grouped contiguous dispatch for specialist o_norm + o_proj
        y_tok = y_f.to(dtype=x.dtype).transpose(1, 2).reshape(N, H, Dh)
        og_flat = F.silu(out_gate).reshape(N, C)
        y_sorted = y_tok[perm]
        og_sorted = og_flat[perm]
        dx_mem_sorted = torch.empty((N, C), device=x.device, dtype=x.dtype)

        off = 0
        for m_i in range(M):
            cnt = int(counts[m_i])
            if cnt > 0:
                op = self.pool_ops[m_i]
                ym = op.o_norm(y_sorted[off : off + cnt]).reshape(cnt, C) * og_sorted[off : off + cnt]
                dx_mem_sorted[off : off + cnt] = op.o_proj(ym)
                off += cnt

        dx_mem_flat = torch.empty_like(dx_mem_sorted)
        dx_mem_flat[perm] = dx_mem_sorted
        alpha_dt = step_alpha.to(dtype=x.dtype)
        x = x + alpha_dt * dx_mem_flat.reshape(B, L, C)

        # Grouped contiguous dispatch for specialist SwiGLU FFN
        h2_flat = self.step_n2[k_norm](x).reshape(N, C)
        h2_sorted = h2_flat[perm]
        dx_ffn_sorted = torch.empty((N, C), device=x.device, dtype=x.dtype)

        off = 0
        for m_i in range(M):
            cnt = int(counts[m_i])
            if cnt > 0:
                op = self.pool_ops[m_i]
                g_ff, u_ff = op.gu(h2_sorted[off : off + cnt]).chunk(2, dim=-1)
                dx_ffn_sorted[off : off + cnt] = op.dn(F.silu(g_ff) * u_ff)
                off += cnt

        dx_ffn_flat = torch.empty_like(dx_ffn_sorted)
        dx_ffn_flat[perm] = dx_ffn_sorted
        x = x + alpha_dt * dx_ffn_flat.reshape(B, L, C)
        return x, sel_idx

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        num_pool_steps: Optional[int] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        bsz, seq_len = idx.shape
        x = self.tok_emb(idx)

        doc_keep: Optional[torch.Tensor] = None
        if self.cfg.reset_doc_on_eos and seq_len > 1:
            prev_eos = idx[:, :-1] == int(self.cfg.eos_token_id)
            doc_keep = torch.ones((bsz, seq_len), device=idx.device, dtype=torch.bool)
            doc_keep[:, 1:] = ~prev_eos

        x = self.prelude(x, doc_keep=doc_keep)

        k_run = int(num_pool_steps if num_pool_steps is not None else self.cfg.n_pool_steps)
        M = self.cfg.n_pool_ops
        prev_sel: Optional[torch.Tensor] = None
        for k_i in range(k_run):
            if self.cfg.flow_mode == "fixed_order":
                op_i = k_i % M
                x = self._run_fixed_step(x, step_idx=k_i, op_idx=op_i, doc_keep=doc_keep)
                with torch.no_grad():
                    n_tok = float(bsz * seq_len)
                    self.op_counts[op_i].add_(n_tok)
                    if k_i < self.cfg.n_pool_steps:
                        self.step_cont_sum[k_i].add_(n_tok)
                        if k_i == 0:
                            self.step_tok_count.add_(n_tok)
                    if k_i > 0:
                        prev_op = (k_i - 1) % M
                        self.trans_counts[prev_op, op_i].add_(n_tok)
            else:
                x, prev_sel = self._run_delta_step(x, step_idx=k_i, prev_sel=prev_sel, doc_keep=doc_keep)

        x = self.coda(x, doc_keep=doc_keep)
        h = self.norm_f(x)

        logits = self.project_logits(h)
        if targets is None:
            return logits, None

        ce = F.cross_entropy(logits.reshape(-1, self.cfg.vocab_size), targets.reshape(-1), reduction="none")
        if loss_mask is not None:
            m = loss_mask.reshape(-1).to(dtype=ce.dtype)
            loss = (ce * m).sum() / m.sum().clamp(min=1.0)
        else:
            loss = ce.mean()
        return None, loss


def solve_delta_flow_config(
    target_params: int,
    vocab_size: int = 24576,
    d_model: int = 448,
    n_heads: int = 7,
    n_pool_ops: int = 6,
    n_pool_steps: int = 8,
    flow_mode: str = "delta_flow",
    use_exit_gate: bool = True,
    tie_word_embeddings: bool = True,
    max_seq_len: int = 4096,
    align_multiple: int = 16,
    seed: int = 2026,
) -> DeltaFlowLoopConfig:
    """Solves `d_ff` (aligned to `align_multiple`) so total parameters match `target_params` (<0.2%)."""
    best_dff = align_multiple
    best_diff = 10**18
    for cand in range(align_multiple, 16384, align_multiple):
        cfg_try = DeltaFlowLoopConfig(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            d_model=d_model,
            n_heads=n_heads,
            n_pool_ops=n_pool_ops,
            n_pool_steps=n_pool_steps,
            d_ff=cand,
            flow_mode=flow_mode,
            use_exit_gate=use_exit_gate,
            tie_word_embeddings=tie_word_embeddings,
            seed=seed,
        )
        with torch.device("meta"):
            m_try = DeltaFlowLoopLM(cfg_try)
            n_p = sum(p.numel() for p in m_try.parameters())
        diff = abs(n_p - target_params)
        if diff < best_diff:
            best_diff = diff
            best_dff = cand
    return DeltaFlowLoopConfig(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        d_model=d_model,
        n_heads=n_heads,
        n_pool_ops=n_pool_ops,
        n_pool_steps=n_pool_steps,
        d_ff=best_dff,
        flow_mode=flow_mode,
        use_exit_gate=use_exit_gate,
        tie_word_embeddings=tie_word_embeddings,
        seed=seed,
    )


def self_test() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target = 39_295_005
    cfg_fix = solve_delta_flow_config(target_params=target, flow_mode="fixed_order")
    cfg_del = solve_delta_flow_config(target_params=target, flow_mode="delta_flow")
    m_fix = DeltaFlowLoopLM(cfg_fix).to(dev)
    m_del = DeltaFlowLoopLM(cfg_del).to(dev)
    p_fix = sum(p.numel() for p in m_fix.parameters())
    p_del = sum(p.numel() for p in m_del.parameters())
    print(f"[DeltaFlowLoop self_test] fixed={p_fix:,} (d_ff={cfg_fix.d_ff}) | delta={p_del:,} (d_ff={cfg_del.d_ff})")
    assert abs(p_fix - target) / target < 0.005
    assert abs(p_del - target) / target < 0.005

    x = torch.randint(0, cfg_del.vocab_size, (2, 128), device=dev)
    y = torch.randint(0, cfg_del.vocab_size, (2, 128), device=dev)
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        _, loss_fix = m_fix(x, targets=y)
        _, loss_del = m_del(x, targets=y)
    assert loss_fix is not None and torch.isfinite(loss_fix)
    assert loss_del is not None and torch.isfinite(loss_del)
    loss_del.backward()
    assert m_del.district_router is not None and m_del.district_router.weight.grad is not None
    assert float(m_del.district_router.weight.grad.abs().max().item()) > 0.0
    assert m_del.exit_router_emb is not None and m_del.exit_router_emb.weight.grad is not None

    # Test inference-time recursive depth extrapolation (num_pool_steps = 12 > K_train = 8)
    m_del.eval()
    with torch.no_grad():
        logits_ext, _ = m_del(x, num_pool_steps=12)
        assert logits_ext is not None and logits_ext.shape == (2, 128, cfg_del.vocab_size)
    print("[DeltaFlowLoop self_test] diagnostics:", m_del.get_flow_diagnostics())
    print("[DeltaFlowLoop self_test] ALL CHECKS PASSED.")


if __name__ == "__main__":
    self_test()
