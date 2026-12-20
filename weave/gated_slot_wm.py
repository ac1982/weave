r"""`weave/gated_slot_wm.py` — **Card 1: Prefrontal Gated Slot Working Memory (`R162-A`)**.

Self-contained `nn.Module` implementing discrete prefrontal working memory slots
with **Semantic-Context Keying**, **Winner-Take-All Selective Overwrite** (explicit
erasure of stale demo/old values — zero linear-superposition smear), and
**Multi-Step Sequential Slot Readout** (for verbatim multi-token code dereferencing
across 256+ tokens of distractors).

Constitutional invariants (`AGENTS.md`):
  - Zero auxiliary loss (`total_loss == pure_ce_loss`).
  - Zero `[d_model, V]` LM head (100% headless cortical axon injection into `p_sub`
    before `cort_axon_coord.T` -> `h_axon` -> `grown_syn_w` territory readout).
  - Zero traditional RNN (`nn.GRU` / `nn.LSTM` / `nn.RNN`).
  - `O(1)` constant state per sequence (`< 8 KB` even in FP32 for `K=8, M=8, d=24`).
  - Causal `<|eos|>` state reset via `doc_keep`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GatedSlotWMConfig:
    d_ctx: int = 192
    d_sym: int = 128
    num_slots: int = 8
    seq_bank_len: int = 8
    d_key: int = 24
    d_val: int = 24
    d_hidden: int = 64
    init_gate_bias: float = -2.5
    init_theta_match: float = 0.50
    init_tau_w: float = 12.0
    init_tau_alloc: float = 30.0
    init_tau_r: float = 12.0
    init_beta_match: float = 8.0
    init_read_scale: float = 6.0
    lru_decay_on_open: float = 0.02
    alloc_tie_step: float = 2.0


def _inv_softplus(y: float) -> float:
    y_c = max(float(y), 1e-4)
    if y_c > 20.0:
        return y_c
    return math.log(math.expm1(y_c))


def _shift_right_clamped(pos: torch.Tensor) -> torch.Tensor:
    """Shift a `[B, M]` soft sequential cursor right by 1 step (clamped at `M-1`)."""
    if pos.size(-1) <= 1:
        return pos
    zeros = torch.zeros_like(pos[:, :1])
    shifted = torch.cat([zeros, pos[:, :-1]], dim=-1)
    # Accumulate tail mass at the final bank slot to keep cursor normalized.
    shifted[:, -1] = shifted[:, -1] + pos[:, -1]
    return shifted


class GatedSlotWorkingMemory(nn.Module):
    """Prefrontal Discrete Working Memory (`K` slots x `M` sequential value bank).

    State tensors per sequence (`O(1)` constant memory):
      - `slot_keys`     : `[B, K, d_key]`
      - `slot_vals`     : `[B, K, M, d_val]`
      - `slot_strength` : `[B, K]` (occupancy / LRU freshness in `[0, 1]`)
      - `active_w_slot` : `[B, K]`
      - `active_w_pos`  : `[B, M]`
      - `active_r_slot` : `[B, K]`
      - `active_r_pos`  : `[B, M]`

    For default `K=8, M=8, d_key=24, d_val=24`:
      - FP32 state = `7,072` bytes (`6.91 KB < 8 KB`).
      - BF16 state = `3,536` bytes (`3.45 KB`).
    """

    def __init__(self, cfg: GatedSlotWMConfig):
        super().__init__()
        self.cfg = cfg
        K = int(cfg.num_slots)
        M = int(cfg.seq_bank_len)
        d_ctx = int(cfg.d_ctx)
        d_sym = int(cfg.d_sym)
        d_key = int(cfg.d_key)
        d_val = int(cfg.d_val)
        d_hid = int(cfg.d_hidden)

        self.ctx_norm = nn.RMSNorm(d_ctx)

        # Semantic-context write key & read query (from contextual cortical state h_ctx).
        self.key_net = nn.Sequential(
            nn.Linear(d_ctx, d_hid, bias=True),
            nn.GELU(),
            nn.Linear(d_hid, d_key, bias=False),
        )
        self.query_net = nn.Sequential(
            nn.Linear(d_ctx, d_hid, bias=True),
            nn.GELU(),
            nn.Linear(d_hid, d_key, bias=False),
        )

        # Headless cortical axon value codec (d_sym <-> d_val; ZERO vocab V dimension!).
        self.val_proj = nn.Linear(d_sym, d_val, bias=False)
        self.val_out_proj = nn.Linear(d_val, d_sym, bias=False)
        nn.init.orthogonal_(self.val_proj.weight)
        with torch.no_grad():
            self.val_out_proj.weight.copy_(self.val_proj.weight.t())

        # 5 physiological control gates from contextual cortical state:
        # [g_open, g_val, g_read_open, g_read_step, g_out]
        self.gate_hid = nn.Linear(d_ctx, d_hid, bias=True)
        self.gate_out = nn.Linear(d_hid, 5, bias=True)
        nn.init.constant_(self.gate_out.bias, float(cfg.init_gate_bias))

        # Sharpness / threshold scalars (positive via softplus).
        self.raw_tau_w = nn.Parameter(torch.tensor(_inv_softplus(cfg.init_tau_w), dtype=torch.float32))
        self.raw_tau_alloc = nn.Parameter(torch.tensor(_inv_softplus(cfg.init_tau_alloc), dtype=torch.float32))
        self.raw_tau_r = nn.Parameter(torch.tensor(_inv_softplus(cfg.init_tau_r), dtype=torch.float32))
        self.raw_beta_match = nn.Parameter(torch.tensor(_inv_softplus(cfg.init_beta_match), dtype=torch.float32))
        self.theta_match = nn.Parameter(torch.tensor(float(cfg.init_theta_match), dtype=torch.float32))
        self.raw_read_scale = nn.Parameter(torch.tensor(_inv_softplus(cfg.init_read_scale), dtype=torch.float32))

        # Deterministic tie-breaker so empty slots allocate cleanly in index order.
        tie = -float(cfg.alloc_tie_step) * torch.arange(K, dtype=torch.float32)
        self.register_buffer("alloc_tie_break", tie, persistent=False)

        e0 = torch.zeros(M, dtype=torch.float32)
        e0[0] = 1.0
        self.register_buffer("e0_pos", e0, persistent=False)

    def state_numel_per_seq(self) -> int:
        c = self.cfg
        return (
            c.num_slots * c.d_key
            + c.num_slots * c.seq_bank_len * c.d_val
            + c.num_slots
            + c.num_slots
            + c.seq_bank_len
            + c.num_slots
            + c.seq_bank_len
        )

    def state_bytes_per_seq(self, dtype: torch.dtype = torch.float32) -> int:
        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        return self.state_numel_per_seq() * elem_bytes

    def state_kb_per_seq(self, dtype: torch.dtype = torch.float32) -> float:
        return float(self.state_bytes_per_seq(dtype=dtype)) / 1024.0

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        c = self.cfg
        return {
            "slot_keys": torch.zeros((batch_size, c.num_slots, c.d_key), device=device, dtype=dtype),
            "slot_vals": torch.zeros((batch_size, c.num_slots, c.seq_bank_len, c.d_val), device=device, dtype=dtype),
            "slot_strength": torch.zeros((batch_size, c.num_slots), device=device, dtype=dtype),
            "active_w_slot": torch.zeros((batch_size, c.num_slots), device=device, dtype=dtype),
            "active_w_pos": torch.zeros((batch_size, c.seq_bank_len), device=device, dtype=dtype),
            "active_r_slot": torch.zeros((batch_size, c.num_slots), device=device, dtype=dtype),
            "active_r_pos": torch.zeros((batch_size, c.seq_bank_len), device=device, dtype=dtype),
        }

    def _step_core(
        self,
        k_t: torch.Tensor,
        q_t: torch.Tensor,
        v_t: torch.Tensor,
        g_open: torch.Tensor,
        g_val: torch.Tensor,
        g_read_open: torch.Tensor,
        g_read_step: torch.Tensor,
        slot_keys: torch.Tensor,
        slot_vals: torch.Tensor,
        slot_strength: torch.Tensor,
        active_w_slot: torch.Tensor,
        active_w_pos: torch.Tensor,
        active_r_slot: torch.Tensor,
        active_r_pos: torch.Tensor,
        tau_w: torch.Tensor,
        tau_alloc: torch.Tensor,
        tau_r: torch.Tensor,
        beta_match: torch.Tensor,
        theta_match: torch.Tensor,
        e0: torch.Tensor,
        tie: torch.Tensor,
        keep_t: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Single recurrence step in FP32 for exact numerical stability."""
        if keep_t is not None:
            k1 = keep_t.unsqueeze(-1)
            k2 = k1.unsqueeze(-1)
            k3 = k2.unsqueeze(-1)
            slot_keys = slot_keys * k2
            slot_vals = slot_vals * k3
            slot_strength = slot_strength * k1
            active_w_slot = active_w_slot * k1
            active_w_pos = active_w_pos * k1
            active_r_slot = active_r_slot * k1
            active_r_pos = active_r_pos * k1

        # 1. Semantic key match vs empty/LRU slot allocation (Winner-Take-All).
        raw_sim = (slot_keys * k_t.unsqueeze(1)).sum(dim=-1)  # [B, K]
        # Occupied slots use cosine sim; empty slots are pushed to -1.0 so they never false-match.
        occ = slot_strength.clamp(0.0, 1.0)
        eff_sim = raw_sim * occ - (1.0 - occ)
        max_sim = eff_sim.max(dim=-1, keepdim=True).values  # [B, 1]
        p_match = torch.sigmoid(beta_match * (max_sim - theta_match))  # [B, 1]

        w_match = F.softmax(tau_w * eff_sim, dim=-1)
        w_alloc = F.softmax(-tau_alloc * slot_strength + tie.unsqueeze(0), dim=-1)
        w_slot = p_match * w_match + (1.0 - p_match) * w_alloc  # [B, K]

        # 2. Selective Overwrite & Explicit Erasure when g_open fires.
        eff_open = g_open * w_slot  # [B, K]
        slot_keys_new = (1.0 - eff_open.unsqueeze(-1)) * slot_keys + eff_open.unsqueeze(-1) * k_t.unsqueeze(1)
        # Keep occupied keys unit-norm without amplifying empty zero slots (eps inside sqrt avoids 0*NaN backward).
        key_norm = torch.sqrt((slot_keys_new * slot_keys_new).sum(dim=-1, keepdim=True) + 1e-12)
        slot_keys = slot_keys_new / key_norm.clamp(min=1.0)

        # Explicit erasure of old value bank in the overwritten slot (zero linear smear!).
        slot_vals = (1.0 - eff_open.unsqueeze(-1).unsqueeze(-1)) * slot_vals

        # Gentle LRU freshness aging ONLY when a new slot write opens (zero decay on distractors!).
        lru_keep = 1.0 - float(self.cfg.lru_decay_on_open) * g_open
        slot_strength = (1.0 - eff_open) * (slot_strength * lru_keep) + eff_open

        active_w_slot = (1.0 - g_open) * active_w_slot + g_open * w_slot
        active_w_pos = (1.0 - g_open) * active_w_pos + g_open * e0.unsqueeze(0)

        # 3. Sequential Multi-Token Value Write into (active_w_slot, active_w_pos).
        w_km = g_val.unsqueeze(-1) * active_w_slot.unsqueeze(-1) * active_w_pos.unsqueeze(1)  # [B, K, M]
        slot_vals = (1.0 - w_km.unsqueeze(-1)) * slot_vals + w_km.unsqueeze(-1) * v_t.unsqueeze(1).unsqueeze(2)
        active_w_pos = (1.0 - g_val) * active_w_pos + g_val * _shift_right_clamped(active_w_pos)

        # 4. Semantic-Context Readout + Sequential Multi-Token Read Cursor.
        r_sim = (slot_keys * q_t.unsqueeze(1)).sum(dim=-1)  # [B, K]
        r_logits = tau_r * r_sim + torch.log(slot_strength.clamp(min=1e-4))
        r_slot_new = F.softmax(r_logits, dim=-1)

        active_r_slot = (1.0 - g_read_open) * active_r_slot + g_read_open * r_slot_new
        active_r_pos = (1.0 - g_read_open) * active_r_pos + g_read_open * e0.unsqueeze(0)

        # Read value at current (active_r_slot, active_r_pos) to predict next token.
        v_read = torch.einsum("bk,bm,bkmd->bd", active_r_slot, active_r_pos, slot_vals)

        # Advance sequential read cursor for the next token.
        adv_r = (g_read_open + g_read_step - g_read_open * g_read_step).clamp(0.0, 1.0)
        active_r_pos = (1.0 - adv_r) * active_r_pos + adv_r * _shift_right_clamped(active_r_pos)

        return (
            v_read,
            slot_keys,
            slot_vals,
            slot_strength,
            active_w_slot,
            active_w_pos,
            active_r_slot,
            active_r_pos,
        )

    def _project_readout_drive(
        self,
        v_read: torch.Tensor,
        g_out: torch.Tensor,
    ) -> torch.Tensor:
        """Headless cortical axon readout vector in `R^{d_sym}` (ZERO `[d, V]` head!)."""
        read_scale = F.softplus(self.raw_read_scale).clamp(0.5, 30.0)
        # Bounded safe normalization: empty slot (v_read == 0) produces exactly 0.0 drive!
        v_norm = v_read / torch.sqrt((v_read * v_read).sum(dim=-1, keepdim=True) + 0.05)
        return (g_out * read_scale) * self.val_out_proj(v_norm)

    def forward_step(
        self,
        h_ctx_t: torch.Tensor,
        x_val_t: torch.Tensor,
        state: Dict[str, torch.Tensor],
        doc_keep_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Exact `O(1)` single-step incremental update & headless cortical axon drive."""
        h_n = self.ctx_norm(h_ctx_t.float())
        k_t = F.normalize(self.key_net(h_n), dim=-1, eps=1e-5)
        q_t = F.normalize(self.query_net(h_n), dim=-1, eps=1e-5)
        v_t = F.normalize(self.val_proj(x_val_t.float()), dim=-1, eps=1e-5)
        gates = torch.sigmoid(self.gate_out(F.gelu(self.gate_hid(h_n))))
        g_open = gates[:, 0:1]
        g_val = gates[:, 1:2]
        g_read_open = gates[:, 2:3]
        g_read_step = gates[:, 3:4]
        g_out = gates[:, 4:5]

        tau_w = F.softplus(self.raw_tau_w).clamp(1.0, 60.0)
        tau_alloc = F.softplus(self.raw_tau_alloc).clamp(5.0, 60.0)
        tau_r = F.softplus(self.raw_tau_r).clamp(1.0, 60.0)
        beta_match = F.softplus(self.raw_beta_match).clamp(1.0, 30.0)
        theta_match = self.theta_match.clamp(-0.5, 0.95)

        (
            v_read,
            slot_keys,
            slot_vals,
            slot_strength,
            active_w_slot,
            active_w_pos,
            active_r_slot,
            active_r_pos,
        ) = self._step_core(
            k_t=k_t,
            q_t=q_t,
            v_t=v_t,
            g_open=g_open,
            g_val=g_val,
            g_read_open=g_read_open,
            g_read_step=g_read_step,
            slot_keys=state["slot_keys"],
            slot_vals=state["slot_vals"],
            slot_strength=state["slot_strength"],
            active_w_slot=state["active_w_slot"],
            active_w_pos=state["active_w_pos"],
            active_r_slot=state["active_r_slot"],
            active_r_pos=state["active_r_pos"],
            tau_w=tau_w,
            tau_alloc=tau_alloc,
            tau_r=tau_r,
            beta_match=beta_match,
            theta_match=theta_match,
            e0=self.e0_pos,
            tie=self.alloc_tie_break,
            keep_t=doc_keep_t.float() if doc_keep_t is not None else None,
        )
        slot_drive = self._project_readout_drive(v_read, g_out)
        new_state = {
            "slot_keys": slot_keys,
            "slot_vals": slot_vals,
            "slot_strength": slot_strength,
            "active_w_slot": active_w_slot,
            "active_w_pos": active_w_pos,
            "active_r_slot": active_r_slot,
            "active_r_pos": active_r_pos,
        }
        return slot_drive, new_state

    def forward(
        self,
        h_ctx: torch.Tensor,
        x_val: torch.Tensor,
        state: Optional[Dict[str, torch.Tensor]] = None,
        doc_keep: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]], Dict[str, float]]:
        """Parallel projection + vectorized per-timestep slot recurrence over `[B, L, ...]`.

        Args:
            h_ctx: `[B, L, d_ctx]` contextual cortical state.
            x_val: `[B, L, d_sym]` headless cortical axon signature of input tokens.
            state: optional initial `O(1)` slot state dict.
            doc_keep: optional `[B, L]` float/bool mask (`0` resets state on `<|eos|>`).
            return_state: if True, returns detached final `O(1)` state dict.
        """
        bsz, seq_len, _ = h_ctx.shape
        device = h_ctx.device

        # Compute all projections in parallel across [B, L].
        h_n = self.ctx_norm(h_ctx.float())
        k_seq = F.normalize(self.key_net(h_n), dim=-1, eps=1e-5)  # [B, L, d_key]
        q_seq = F.normalize(self.query_net(h_n), dim=-1, eps=1e-5)  # [B, L, d_key]
        v_seq = F.normalize(self.val_proj(x_val.float()), dim=-1, eps=1e-5)  # [B, L, d_val]
        gates = torch.sigmoid(self.gate_out(F.gelu(self.gate_hid(h_n))))  # [B, L, 5]

        g_open_seq = gates[..., 0:1]
        g_val_seq = gates[..., 1:2]
        g_read_open_seq = gates[..., 2:3]
        g_read_step_seq = gates[..., 3:4]
        g_out_seq = gates[..., 4:5]

        tau_w = F.softplus(self.raw_tau_w).clamp(1.0, 60.0)
        tau_alloc = F.softplus(self.raw_tau_alloc).clamp(5.0, 60.0)
        tau_r = F.softplus(self.raw_tau_r).clamp(1.0, 60.0)
        beta_match = F.softplus(self.raw_beta_match).clamp(1.0, 30.0)
        theta_match = self.theta_match.clamp(-0.5, 0.95)

        if state is None:
            st = self.init_state(bsz, device=device, dtype=torch.float32)
        else:
            st = {k: v.to(device=device, dtype=torch.float32) for k, v in state.items()}

        slot_keys = st["slot_keys"]
        slot_vals = st["slot_vals"]
        slot_strength = st["slot_strength"]
        active_w_slot = st["active_w_slot"]
        active_w_pos = st["active_w_pos"]
        active_r_slot = st["active_r_slot"]
        active_r_pos = st["active_r_pos"]

        e0 = self.e0_pos
        tie = self.alloc_tie_break
        dk_f = doc_keep.float() if doc_keep is not None else None

        v_reads = []
        for t in range(seq_len):
            keep_t = dk_f[:, t] if dk_f is not None else None
            (
                v_read_t,
                slot_keys,
                slot_vals,
                slot_strength,
                active_w_slot,
                active_w_pos,
                active_r_slot,
                active_r_pos,
            ) = self._step_core(
                k_t=k_seq[:, t],
                q_t=q_seq[:, t],
                v_t=v_seq[:, t],
                g_open=g_open_seq[:, t],
                g_val=g_val_seq[:, t],
                g_read_open=g_read_open_seq[:, t],
                g_read_step=g_read_step_seq[:, t],
                slot_keys=slot_keys,
                slot_vals=slot_vals,
                slot_strength=slot_strength,
                active_w_slot=active_w_slot,
                active_w_pos=active_w_pos,
                active_r_slot=active_r_slot,
                active_r_pos=active_r_pos,
                tau_w=tau_w,
                tau_alloc=tau_alloc,
                tau_r=tau_r,
                beta_match=beta_match,
                theta_match=theta_match,
                e0=e0,
                tie=tie,
                keep_t=keep_t,
            )
            v_reads.append(v_read_t)

        v_read_seq = torch.stack(v_reads, dim=1)  # [B, L, d_val]
        slot_drive = self._project_readout_drive(v_read_seq, g_out_seq)

        final_state = (
            {
                "slot_keys": slot_keys.detach(),
                "slot_vals": slot_vals.detach(),
                "slot_strength": slot_strength.detach(),
                "active_w_slot": active_w_slot.detach(),
                "active_w_pos": active_w_pos.detach(),
                "active_r_slot": active_r_slot.detach(),
                "active_r_pos": active_r_pos.detach(),
            }
            if return_state
            else None
        )
        telemetry = {
            "mean_g_open": float(g_open_seq.detach().mean().item()),
            "mean_g_val": float(g_val_seq.detach().mean().item()),
            "mean_g_read_open": float(g_read_open_seq.detach().mean().item()),
            "mean_g_read_step": float(g_read_step_seq.detach().mean().item()),
            "mean_g_out": float(g_out_seq.detach().mean().item()),
            "mean_slot_strength": float(slot_strength.detach().mean().item()),
            "theta_match": float(theta_match.detach().item()),
        }
        return slot_drive, final_state, telemetry


class WeaveCortexWithGatedSlotWM(nn.Module):
    """Non-invasive 100% headless wrapper attaching `GatedSlotWorkingMemory` to `WeaveCortex`.

    Injects the prefrontal slot readout `slot_drive` (`[B*L, d_sym]`) directly into
    `cortex.ptr_residual` BEFORE `cort_axon_coord.T` -> `h_axon` -> cortical ticks ->
    `grown_syn_w` territory readout (`volt_s`). Zero edits to `weave/cortex.py`,
    ZERO `[d, V]` LM head bypass, and 100% pure Cross-Entropy loss.
    """

    def __init__(self, cortex: nn.Module, wm_cfg: Optional[GatedSlotWMConfig] = None):
        super().__init__()
        self.cortex = cortex
        c_cfg = cortex.cfg
        d_ctx = int(c_cfg.d_embed) + int(c_cfg.d_node)
        d_sym = int(c_cfg.d_sym)
        if wm_cfg is None:
            wm_cfg = GatedSlotWMConfig(d_ctx=d_ctx, d_sym=d_sym)
        else:
            assert int(wm_cfg.d_ctx) == d_ctx, f"Expected d_ctx={d_ctx}, got {wm_cfg.d_ctx}"
            assert int(wm_cfg.d_sym) == d_sym, f"Expected d_sym={d_sym}, got {wm_cfg.d_sym}"
        self.slot_wm = GatedSlotWorkingMemory(wm_cfg)
        self.last_wm_telemetry: Dict[str, float] = {}

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        use_turbo: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len = idx.shape
        c_cfg = self.cortex.cfg
        d_embed = int(c_cfg.d_embed)
        d_node = int(c_cfg.d_node)
        d_sym = int(c_cfg.d_sym)

        # Headless cortical axon signature of input tokens (exact same formula as WeaveCortex).
        idx_f = idx.reshape(-1)
        ter_t = self.cortex.grown_ter_ids[idx_f]
        wt_t = F.normalize(self.cortex.grown_syn_w[idx_f].float(), dim=-1, eps=1e-6)
        ax_t = self.cortex.cort_axon_coord[ter_t].float()
        s_base = F.normalize((ax_t * wt_t.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6).view(bsz, seq_len, d_sym)

        doc_keep: Optional[torch.Tensor] = None
        if bool(getattr(c_cfg, "reset_state_on_eos", True)):
            doc_keep = torch.ones((bsz, seq_len), device=idx.device, dtype=torch.float32)
            if seq_len > 1:
                doc_keep[:, 1:] = (idx[:, :-1] != int(c_cfg.eos_token_id)).float()

        cached: Dict[str, Optional[torch.Tensor]] = {"slot_drive": None}

        def _hook_ptr_residual(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
            # inputs[0] is ctrl32 = cat([h_ctrl (d_node), x_s (d_embed), z_sub (d_int), p_sub (d_sym), z_sub], dim=-1)
            if cached["slot_drive"] is None:
                ctrl32 = inputs[0]
                h_ctrl = ctrl32[:, :d_node].view(bsz, seq_len, d_node)
                x_ctx = ctrl32[:, d_node : d_node + d_embed].view(bsz, seq_len, d_embed)
                h_ctx = torch.cat([x_ctx, h_ctrl], dim=-1)
                slot_drive, _, telemetry = self.slot_wm(
                    h_ctx=h_ctx,
                    x_val=s_base,
                    doc_keep=doc_keep,
                    return_state=False,
                )
                cached["slot_drive"] = slot_drive.reshape(bsz * seq_len, d_sym)
                self.last_wm_telemetry = telemetry
            return out + cached["slot_drive"].to(dtype=out.dtype)

        h_ptr = self.cortex.ptr_residual.register_forward_hook(_hook_ptr_residual)
        try:
            # 100% of logits emerge naturally from WeaveCortex's headless grown territories (volt_s)!
            logits, ce_loss = self.cortex.forward_reference(idx=idx, targets=targets, loss_mask=loss_mask)
        finally:
            h_ptr.remove()

        assert cached["slot_drive"] is not None, "Failed to inject headless slot_drive via ptr_residual hook"
        return logits, ce_loss
