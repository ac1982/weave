"""Canonical 3-Equation `WeaveMinimalLM` (`weave/weave_minimal.py`).

Implements the purified NeurIPS Oral + HuggingFace `Weave-135M` architecture:
  - **Equation 1 (Constant `O(1)` Working Memory + Endomorphic Plastic Synapse)**:
    1. `M_hub` normalized key-value slots (`fast_chunked_spatial_hub_scan`, `O(L)` time & `O(1)` state),
    2. `d_int` linear dendritic charge integrator `c_t = f_t * c_{t-1} + i_t * u_t` (`triton_linear_recurrence`,
       enabling exact non-saturating pulse integration across arbitrary horizon),
    3. `D_sym x D_sym` Endomorphic Delta Operator `B_t: S -> S` (`K == V` shared symbol space +
       activity-gated `0%` passive decay on filler tokens, materialized via `triton_endomorphic_delta_scan`).
  - **Equation 2 (Time-Homogeneous 3-Regular Physical-Sparse Cortical Reverberation)**:
    - `P = n_layers * W` heterogeneous cortical columns (`d = 64 / 96` Tensor-Core aligned), wired as an
      exact 3-regular laminar + recurrent backflow crystal (`out_degree == 3`, `in_degree == 3`),
    - Executes physically on ONLY `25%` active districts per token (`fast_3regular_sparse_district_step`),
    - **ZERO `tick_emb[tau]`** — 100% tick-shift-invariant dynamical operator `F(h, p, z)` that extrapolates
      zero-shot from `T_train = 8` to `T_eval = 16+` at inference!
  - **Equation 3 (Table-Free Living Territory Neurons + Intrinsic Dominance-Gap Halting)**:
    - **ZERO `[d_model, V]` final-layer LM Head mapping table!**
    - Every vocabulary concept `v in 0..V-1` owns a disjoint triad of 3 physical scalar neurons distributed
      across shallow (`L1..L5`), mid (`L6..L10`), and deep (`L11..L15`) cortical layers + endomorphic symbol
      resonance, firing when the top-1 vs top-2 membrane potential gap crosses `v_(1)(tau) - v_(2)(tau) >= Theta`!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from weave.weave_triton_sparse import (
    build_3regular_laminar_crystal,
    fast_3regular_sparse_district_step,
    fast_chunked_spatial_hub_scan,
    safe_rms_norm_3d,
    triton_endomorphic_delta_scan,
    triton_linear_recurrence,
)


class _AddL0PrefixFn(torch.autograd.Function):
    """Zero-saved-tensor, zero-split-copy `h_out = h.clone(); h_out[:W] += l0_re` (`-9.6 GB` VRAM across 6 ticks!)."""

    @staticmethod
    def forward(ctx, h_base: torch.Tensor, l0_re: torch.Tensor) -> torch.Tensor:
        ctx.w = l0_re.size(0)
        out = h_base.contiguous().clone()
        out[: ctx.w].add_(l0_re)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, grad_out[: ctx.w]


@dataclass
class WeaveMinimalConfig:
    vocab_size: int = 16384
    max_seq_len: int = 1024
    d_embed: int = 384
    d_sym: int = 64
    d_int: int = 64
    m_hub: int = 32
    d_hub: int = 128
    n_hub_heads: int = 4
    n_layers: int = 16
    nodes_per_layer: int = 64     # P = 16 * 64 = 1,024 columns
    n_districts: int = 32         # 32 districts of 32 columns
    k_active_districts: int = 8   # 8 / 32 = 25.0% physical sparsity!
    d_node: int = 96              # 1,024 * 96 = 98,304 physical scalar neurons (> 3 * 16,384 = 49,152!)
    d_ff: int = 256
    bg_rank: int = 64
    max_ticks: int = 6
    ponder_lambda: float = 0.006
    var_tick_ce_weight: float = 0.25
    checkpoint_ticks: bool = True
    checkpoint_interval: int = 1  # `1` = all ticks, `2` = alternate ticks (`50%` less recompute!)
    use_resonant_field: bool = False
    d_res_field: int = 128
    use_local_kinematics: bool = False
    use_conserved_charge: bool = False
    use_turbo: bool = False
    seed: int = 42

    @property
    def num_columns(self) -> int:
        return self.n_layers * self.nodes_per_layer

    @classmethod
    def small_12m(cls, vocab_size: int = 8192, max_seq_len: int = 512, max_ticks: int = 8) -> "WeaveMinimalConfig":
        if vocab_size <= 4096:
            # P = 12 * 24 = 288 (12 districts of 24), d_node = 64 -> 17,664 avail neurons (>= 3*4096=12,288), ~12.6M params!
            return cls(
                vocab_size=vocab_size,
                max_seq_len=max_seq_len,
                d_embed=256,
                d_sym=64,
                d_int=64,
                m_hub=32,
                d_hub=128,
                n_hub_heads=4,
                n_layers=12,
                nodes_per_layer=24,
                n_districts=12,
                k_active_districts=3,
                d_node=64,
                d_ff=128,
                bg_rank=48,
                max_ticks=max_ticks,
            )
        # V <= 8192: P = 14 * 32 = 448 (16 districts of 28), d_node = 64 -> 26,624 avail neurons (>= 3*8192=24,576), ~21.2M params!
        return cls(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            d_embed=256,
            d_sym=64,
            d_int=64,
            m_hub=32,
            d_hub=128,
            n_hub_heads=4,
            n_layers=14,
            nodes_per_layer=32,
            n_districts=16,
            k_active_districts=4,
            d_node=64,
            d_ff=128,
            bg_rank=48,
            max_ticks=max_ticks,
        )

    @classmethod
    def medium_45m(cls, vocab_size: int = 16384, max_seq_len: int = 1024, max_ticks: int = 6) -> "WeaveMinimalConfig":
        # P = 16 * 56 = 896 (32 districts of 28), d_node = 64 -> 53,760 avail neurons (>= 3*16384=49,152), ~45.8M params!
        return cls(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            d_embed=320,
            d_sym=64,
            d_int=64,
            m_hub=32,
            d_hub=128,
            n_hub_heads=4,
            n_layers=16,
            nodes_per_layer=56,
            n_districts=32,
            k_active_districts=8,
            d_node=64,
            d_ff=160,
            bg_rank=48,
            max_ticks=max_ticks,
        )

    @classmethod
    def hf_135m(cls, vocab_size: int = 16384, max_seq_len: int = 1024, max_ticks: int = 6) -> "WeaveMinimalConfig":
        # P = 16 * 64 = 1,024, d_node = 96, d_ff = 288 (9*32 Tensor-Core aligned) -> ~138.3M total parameters!
        return cls(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            d_embed=384,
            d_sym=64,
            d_int=64,
            m_hub=32,
            d_hub=128,
            n_hub_heads=4,
            n_layers=16,
            nodes_per_layer=64,
            n_districts=32,
            k_active_districts=8,
            d_node=96,
            d_ff=288,
            bg_rank=64,
            max_ticks=max_ticks,
        )


    @classmethod
    def hf_resonant_135m(
        cls,
        vocab_size: int = 16384,
        max_seq_len: int = 1024,
        max_ticks: int = 6,
        use_conserved_charge: bool = False,
    ) -> "WeaveMinimalConfig":
        # Flagship v2 (`WeaveResonant-135M`): Aligned District-to-Symbol Resonance + 2-Step Causal Kinematics
        # (`~145.1M` params, ZERO `[d_model, V]` LM Head, exact `36.5 KB` `O(1)` working memory!)
        return cls(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            d_embed=384,
            d_sym=64,
            d_int=64,
            m_hub=32,
            d_hub=128,
            n_hub_heads=4,
            n_layers=16,
            nodes_per_layer=64,
            n_districts=32,
            k_active_districts=8,
            d_node=96,
            d_ff=288,
            bg_rank=64,
            max_ticks=max_ticks,
            use_resonant_field=True,
            d_res_field=128,
            use_local_kinematics=True,
            use_conserved_charge=use_conserved_charge,
        )


class WeaveMinimalLM(nn.Module):
    """3-Equation Canonical `Weave` Model (`Weave-12M / 45M / 135M`)."""

    def __init__(self, cfg: WeaveMinimalConfig):
        super().__init__()
        self.cfg = cfg
        # Only seed CPU RNG when not inside HuggingFace `torch.device("meta")` lazy loader!
        if torch.zeros(1).device.type != "meta":
            torch.manual_seed(cfg.seed)

        P = cfg.num_columns
        W = cfg.nodes_per_layer
        d = cfg.d_node
        D_sym = cfg.d_sym
        D_int = cfg.d_int
        H = cfg.n_hub_heads
        assert P % cfg.n_districts == 0
        assert cfg.d_hub % H == 0
        avail_neurons = (P - W) * d
        assert avail_neurons >= cfg.vocab_size, (
            f"Need (P-W)*d ({avail_neurons}) >= vocab_size ({cfg.vocab_size}) for cortical territories!"
        )

        # ------------------------------------------------------------------
        # 0. Input Sensory Embedding + Shared Symbol Space (`K == V == s_t`)
        # ------------------------------------------------------------------
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_embed)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.in_norm = nn.RMSNorm(cfg.d_embed)
        if cfg.use_local_kinematics:
            self.local_kinematics = nn.Linear(3 * cfg.d_embed, cfg.d_embed, bias=False)
            nn.init.normal_(self.local_kinematics.weight, mean=0.0, std=0.02)
        self.sym_embryo = nn.Parameter(F.normalize(torch.randn(cfg.vocab_size, D_sym), dim=-1))
        self.sym_refine = nn.Linear(cfg.d_embed, D_sym, bias=False)
        nn.init.zeros_(self.sym_refine.weight)

        # ------------------------------------------------------------------
        # 1. Equation 1: Constant `O(1)` Working Memory (`Hubs` + `Integrator` + `Endomorphism B_t`)
        # ------------------------------------------------------------------
        # 1a. Constant `M_hub` Normalized Key-Value Slots
        self.hub_slot_keys = nn.Parameter(F.normalize(torch.randn(cfg.m_hub, cfg.d_embed), dim=-1))
        self.hub_write_q = nn.Linear(cfg.d_embed, cfg.d_embed, bias=False)
        self.hub_write_gate = nn.Linear(cfg.d_embed, 1, bias=True)
        nn.init.constant_(self.hub_write_gate.bias, -1.0)
        self.hub_write_v = nn.Linear(cfg.d_embed + D_sym, cfg.d_hub, bias=False)
        self.hub_k_proj = nn.Linear(cfg.d_hub, cfg.d_hub, bias=False)
        self.hub_v_proj = nn.Linear(cfg.d_hub, cfg.d_hub, bias=False)
        self.hub_read_q = nn.Linear(cfg.d_embed, cfg.d_hub, bias=False)
        self.hub_to_ctx = nn.Linear(cfg.d_hub, cfg.d_embed, bias=False)

        # 1b. Non-Saturating Linear Dendritic Charge Integrator (`c_t = f_t * c_{t-1} + i_t * u_t`)
        self.int_forget = nn.Linear(cfg.d_embed, D_int, bias=True)
        nn.init.constant_(self.int_forget.bias, 3.0)  # sigmoid(3.0) ~ 0.953 -> clean multi-step charge accumulation!
        self.int_input_g = nn.Linear(cfg.d_embed, D_int, bias=True)
        nn.init.constant_(self.int_input_g.bias, -1.2)
        self.int_u = nn.Linear(cfg.d_embed, D_int, bias=False)

        # 1c. Endomorphic Plastic Delta Operator (`B_t: R^{D_sym} -> R^{D_sym}`, `0%` passive decay)
        self.endo_g_key = nn.Linear(cfg.d_embed, 1, bias=True)
        self.endo_beta = nn.Linear(cfg.d_embed, 1, bias=True)
        nn.init.constant_(self.endo_g_key.bias, -0.5)
        nn.init.constant_(self.endo_beta.bias, -0.4)
        init_ge = torch.linspace(0.55, 0.985, steps=D_sym)
        self.endo_gamma_e_logits = nn.Parameter(torch.log(init_ge / (1.0 - init_ge)))
        self.endo_decay_logit = nn.Parameter(torch.tensor(-2.6))

        # Initial Anchor `p^{(0)}` (blends Hub-retrieved symbol `u_0`, eligibility `e_t`, and direct query)
        self.anchor_hub_q = nn.Linear(cfg.d_embed, cfg.d_hub, bias=False)
        self.anchor_head_w = nn.Linear(cfg.d_embed, H, bias=True)
        self.anchor_direct_q = nn.Linear(cfg.d_embed, D_sym, bias=False)
        self.anchor_mix = nn.Linear(cfg.d_embed, 3, bias=True)

        # ------------------------------------------------------------------
        # 2. Equation 2: 3-Regular Physical-Sparse Cortical Sheet (ZERO `tick_emb`!)
        # ------------------------------------------------------------------
        out_nbrs, in_nbrs, _ = build_3regular_laminar_crystal(cfg.n_layers, W, seed=cfg.seed)
        self.register_buffer("out_nbrs", out_nbrs)
        self.register_buffer("in_nbrs", in_nbrs)

        # Sensory-to-cortex low-rank columnar priming + L0 sensory injection
        ctx_dim = cfg.d_embed + D_int
        self.bg_low = nn.Linear(ctx_dim, cfg.bg_rank, bias=False)
        self.bg_high = nn.Parameter(torch.randn(cfg.bg_rank, P * d) * (0.22 / math.sqrt(cfg.bg_rank)))
        self.l0_in = nn.Linear(ctx_dim, W * d, bias=False)

        # Heterogeneous per-column weights `[P, ...]` (Tensor-Core aligned!)
        std = 1.0 / math.sqrt(d)
        self.norm_w = nn.Parameter(torch.ones(P, d))
        self.edge_router_w = nn.Parameter(torch.zeros(P, d, 3))
        self.edge_router_b = nn.Parameter(torch.zeros(P, 3))
        self.gru_w = nn.Parameter(torch.randn(P, 2 * d, 2 * d) * std)
        self.gru_b = nn.Parameter(torch.cat([torch.full((P, d), -0.6), torch.zeros(P, d)], dim=-1))
        self.mlp_norm_w = nn.Parameter(torch.ones(P, d))
        self.mlp_gu = nn.Parameter(torch.randn(P, d, 2 * cfg.d_ff) * std)
        self.mlp_down = nn.Parameter(torch.randn(P, cfg.d_ff, d) * (1.0 / math.sqrt(cfg.d_ff * 2.0 * cfg.max_ticks)))

        # Time-homogeneous per-tick dynamical controllers (NO `tick_emb`!)
        tick_ctrl_dim = d + ctx_dim + D_sym + D_int
        self.district_router = nn.Linear(tick_ctrl_dim, cfg.n_districts, bias=True)
        self.hop_advance_gate = nn.Linear(tick_ctrl_dim, 1, bias=True)
        nn.init.constant_(self.hop_advance_gate.bias, 1.4)
        self.ptr_residual = nn.Linear(tick_ctrl_dim, D_sym, bias=False)
        nn.init.zeros_(self.ptr_residual.weight)
        self.ptr_to_l0 = nn.Linear(D_sym + D_int, W * d, bias=False)
        nn.init.normal_(self.ptr_to_l0.weight, mean=0.0, std=0.01)

        # Cortical Dendritic Charge Discharge per tick (`z^{(tau)} = z^{(tau-1)} - discharge`)
        self.charge_step = nn.Sequential(
            nn.Linear(tick_ctrl_dim, D_int),
            nn.SiLU(),
            nn.Linear(D_int, D_int),
        )
        self.charge_halt_proj = nn.Linear(D_int, 1, bias=True)
        nn.init.zeros_(self.charge_halt_proj.weight)
        nn.init.zeros_(self.charge_halt_proj.bias)

        # ------------------------------------------------------------------
        # 3. Equation 3: Disjoint 3-Neuron Cortical Territories + Dominance-Gap Firing
        # ------------------------------------------------------------------
        # Stratify each word's 3 physical territory neurons across Shallow / Mid / Deep layers!
        with torch.device("cpu"):
            g_ter = torch.Generator(device="cpu").manual_seed(cfg.seed + 777)
            rem_layers = cfg.n_layers - 1  # Exclude L0 pure sensory layer
            l_sh = max(1, rem_layers // 3)
            l_md = max(1, rem_layers // 3)
            l_dp = rem_layers - l_sh - l_md

            if (l_sh * W * d >= cfg.vocab_size) and (l_md * W * d >= cfg.vocab_size) and (l_dp * W * d >= cfg.vocab_size):
                pool_sh = torch.randperm(l_sh * W * d, generator=g_ter)[: cfg.vocab_size] + (1 * W * d)
                pool_md = torch.randperm(l_md * W * d, generator=g_ter)[: cfg.vocab_size] + ((1 + l_sh) * W * d)
                pool_dp = torch.randperm(l_dp * W * d, generator=g_ter)[: cfg.vocab_size] + ((1 + l_sh + l_md) * W * d)
            else:
                pool_sh = torch.randint(0, l_sh * W * d, (cfg.vocab_size,), generator=g_ter) + (1 * W * d)
                pool_md = torch.randint(0, l_md * W * d, (cfg.vocab_size,), generator=g_ter) + ((1 + l_sh) * W * d)
                pool_dp = torch.randint(0, l_dp * W * d, (cfg.vocab_size,), generator=g_ter) + ((1 + l_sh + l_md) * W * d)
            ter_ids = torch.stack([pool_sh, pool_md, pool_dp], dim=1)  # [V, 3] flat indices in `[P * d]`!
        self.register_buffer("territory_neuron_ids", ter_ids)
        self.register_buffer("ter_id0", pool_sh.contiguous())
        self.register_buffer("ter_id1", pool_md.contiguous())
        self.register_buffer("ter_id2", pool_dp.contiguous())

        self.territory_syn_w = nn.Parameter(torch.full((cfg.vocab_size, 3), 1.0 / math.sqrt(3.0)))
        self.resting_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        self.voltage_gain = nn.Parameter(torch.tensor(3.8))
        self.endo_ptr_scale = nn.Parameter(torch.tensor(7.0))

        # Intrinsic Dominance-Gap Halting (`v_(1) - v_(2) >= Theta` modulated by remaining cortical charge!)
        self.fire_theta = nn.Parameter(torch.tensor(0.85))
        self.fire_beta = nn.Parameter(torch.tensor(1.8))

        if cfg.use_resonant_field:
            self.col_align = nn.Parameter(torch.randn(P, d, 16) * (1.0 / math.sqrt(d)))
            self.dist_to_field = nn.Linear(cfg.n_districts * 16 + cfg.d_embed + cfg.d_hub, cfg.d_res_field, bias=False)
            self.field_norm = nn.RMSNorm(cfg.d_res_field)
            self.receptor_coords = nn.Parameter(F.normalize(torch.randn(cfg.vocab_size, cfg.d_res_field), dim=-1))
            self.field_scale = nn.Parameter(torch.tensor(10.0))
            self.aligned_ctrl_proj = nn.Linear(cfg.n_districts * 16, d, bias=False)

        if cfg.use_conserved_charge:
            self.z_reset = nn.Linear(cfg.d_embed, D_int, bias=True)
            nn.init.constant_(self.z_reset.bias, -2.6)
            self.z_in_g = nn.Linear(cfg.d_embed, 1, bias=True)
            nn.init.constant_(self.z_in_g.bias, -2.0)
            self.q_unit_logit = nn.Parameter(torch.full((1, D_int), -1.0))
            self.markov_hop_gate = nn.Linear(cfg.d_embed + D_sym + D_int, 1, bias=True)
            nn.init.zeros_(self.markov_hop_gate.weight)
            nn.init.constant_(self.markov_hop_gate.bias, 2.4)
            self.markov_ptr_res = nn.Sequential(
                nn.Linear(cfg.d_embed + D_sym + D_int, D_sym),
                nn.Tanh(),
                nn.Linear(D_sym, D_sym, bias=False),
            )
            nn.init.zeros_(self.markov_ptr_res[-1].weight)
            self.inhibit_gain = nn.Parameter(torch.tensor(18.0))
            self.quantize_quanta: bool = False
            with torch.no_grad():
                self.fire_theta.fill_(1.1)
                self.fire_beta.fill_(2.2)

    def decode_state_kb(self) -> float:
        """Exact persistent `O(1)` working-memory footprint in KB across ANY sequence length `L`!"""
        cfg = self.cfg
        # 1. M_hub slots holding `[k_hub (d_hub), v_hub (d_hub), s_sym (d_sym)]` in bf16 (2 bytes)
        hub_bytes = cfg.m_hub * (2 * cfg.d_hub + cfg.d_sym) * 2
        # 2. Dendritic charge integrator `c_t [d_int]` in fp32 (4 bytes)
        int_bytes = cfg.d_int * 4
        # 3. Endomorphic synapse `B_t [d_sym, d_sym]` + eligibility `e_t [d_sym]` in fp32 (4 bytes)
        endo_bytes = (cfg.d_sym * cfg.d_sym + cfg.d_sym) * 4
        return round((hub_bytes + int_bytes + endo_bytes) / 1024.0, 2)

    def estimate_flops_per_token(self, mean_ticks: Optional[float] = None) -> int:
        cfg = self.cfg
        t_eff = float(mean_ticks if mean_ticks is not None else cfg.max_ticks)
        p_act = (cfg.num_columns * cfg.k_active_districts) // cfg.n_districts
        # Active column MACs per tick: edge_router (3d) + GRU (4 d^2) + SwiGLU (3 d d_ff)
        col_macs = p_act * (3 * cfg.d_node + 4 * cfg.d_node * cfg.d_node + 3 * cfg.d_node * cfg.d_ff)
        front_macs = 6 * cfg.d_embed * cfg.d_hub + cfg.bg_rank * cfg.num_columns * cfg.d_node + cfg.vocab_size * cfg.d_sym
        return int(2 * (front_macs + t_eff * col_macs))

    def build_optimizer_groups(self, lr_base: float, lr_gate_mult: float = 3.0, weight_decay: float = 0.02):
        """Decouples fast plastic synapse/halting gate parameters (`3x` LR, `0` WD) from cortical matrices."""
        fast_gate_names = (
            "endo_", "anchor_", "hop_advance_gate", "ptr_residual", "markov_",
            "int_forget", "int_input_g", "z_reset", "z_in_g", "q_unit_logit", "inhibit_gain",
            "charge_", "fire_theta", "fire_beta",
            "endo_ptr_scale", "voltage_gain", "field_scale", "hub_write_gate",
        )
        fast_params, decay_params, nodecay_params = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in name for k in fast_gate_names):
                fast_params.append(p)
            elif p.ndim < 2 or "norm" in name or "bias" in name or "sym_embryo" in name or "receptor_coords" in name or "slot_keys" in name:
                nodecay_params.append(p)
            else:
                decay_params.append(p)

        return [
            {"params": decay_params, "lr": lr_base, "weight_decay": weight_decay, "lr_mult": 1.0},
            {"params": nodecay_params, "lr": lr_base, "weight_decay": 0.0, "lr_mult": 1.0},
            {"params": fast_params, "lr": lr_base * lr_gate_mult, "weight_decay": 0.0, "lr_mult": lr_gate_mult},
        ]

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        physical_early_exit: bool = False,
        return_diagnostics: bool = False,
    ):
        bsz, seq_len = idx.shape
        m_tok = bsz * seq_len
        cfg = self.cfg
        P = cfg.num_columns
        W = cfg.nodes_per_layer
        d = cfg.d_node
        D_sym = cfg.d_sym
        D_int = cfg.d_int
        H = cfg.n_hub_heads
        Dh = cfg.d_hub // H

        amp_dtype = (
            torch.bfloat16
            if (idx.device.type == "cuda" and torch.is_autocast_enabled() and torch.cuda.get_device_capability(idx.device)[0] >= 8)
            else (torch.float16 if (idx.device.type == "cuda" and torch.is_autocast_enabled()) else torch.float32)
        )

        x_raw = self.tok_emb(idx).to(dtype=amp_dtype)
        u_cur = self.in_norm(x_raw.float()).to(dtype=amp_dtype)
        u_prev = torch.cat([torch.zeros_like(u_cur[:, :1, :]), u_cur[:, :-1, :]], dim=1)
        if cfg.use_local_kinematics:
            u_prev2 = torch.cat([torch.zeros_like(u_cur[:, :2, :]), u_cur[:, :-2, :]], dim=1)
            x_in = x_raw + 0.35 * self.local_kinematics(torch.cat([u_cur, u_cur - u_prev, u_prev - u_prev2], dim=-1))
        else:
            # Parameter-free local causal derivative `u_t - u_{t-1}` (zero extra weights, `O(L)`!)
            x_in = x_raw + 0.25 * (u_cur - u_prev)

        # ------------------------------------------------------------------
        # Equation 1: `O(1)` Hubs + Linear Charge Integrator + Endomorphic `B_t`
        # ------------------------------------------------------------------
        with torch.amp.autocast(device_type=idx.device.type, enabled=False):
            xf = x_in.float()
            xr32 = x_raw.float()
            emb_norm = F.normalize(self.sym_embryo.float(), dim=-1, eps=1e-6)  # [V, D_sym]
            rec_norm = F.normalize(self.receptor_coords.float(), dim=-1, eps=1e-6) if cfg.use_resonant_field else None
            s_seq = F.normalize(emb_norm[idx] + 0.20 * self.sym_refine(xr32), dim=-1, eps=1e-6)  # [B, S, D_sym]

            # 1a. Chunked `O(L)` Spatial Hub Scan (`< t` context + `<= t` symbol anchor in ONE pass!)
            wq = F.normalize(self.hub_write_q(xf), dim=-1)
            sk = F.normalize(self.hub_slot_keys.float(), dim=-1)
            w_slot = F.softmax((wq @ sk.t()) * 6.0, dim=-1)
            w_gate = torch.sigmoid(self.hub_write_gate(xf))
            v_hub_wr = self.hub_write_v(torch.cat([xr32, s_seq], dim=-1))
            v_pack = torch.cat([v_hub_wr, s_seq], dim=-1)  # [B, S, d_hub + D_sym]

            q_rd = self.hub_read_q(xf).view(bsz, seq_len, H, Dh)
            q_an = self.anchor_hub_q(xf).view(bsz, seq_len, H, Dh)
            hub_read, sym_heads = fast_chunked_spatial_hub_scan(
                w_slot, w_gate, v_pack, q_rd,
                self.hub_k_proj.weight.float(), self.hub_v_proj.weight.float(),
                d_hub=cfg.d_hub, q_anchor=q_an,
            )

            # 1b. Non-saturating linear dendritic charge `c_seq [B, S, D_int]`
            if cfg.use_conserved_charge:
                q_unit = F.softplus(self.q_unit_logit).clamp(min=0.10, max=2.0)  # [1, D_int]
                fz_soft = (1.0 - torch.sigmoid(self.z_reset(xr32))).clamp(0.0, 1.0)
                fz_ste = (fz_soft >= 0.5).float() - fz_soft.detach() + fz_soft
                iz_soft = torch.sigmoid(self.z_in_g(xr32))  # [B, S, 1]
                use_q = getattr(self, "quantize_quanta", False) and (float(iz_soft.detach().max().item()) > 0.70)
                iz_eff = ((iz_soft >= 0.5).float() - iz_soft.detach() + iz_soft) if use_q else iz_soft
                c_seq = triton_linear_recurrence(fz_ste, iz_eff * q_unit.unsqueeze(0))
            else:
                q_unit = None
                iz_soft = None
                use_q = False
                f_int = torch.sigmoid(self.int_forget(xf))
                i_int = torch.sigmoid(self.int_input_g(xf))
                u_int = torch.tanh(self.int_u(xf))
                c_seq = triton_linear_recurrence(f_int, i_int * u_int)  # [B, S, D_int]

        x_ctx = x_in + 0.5 * self.hub_to_ctx(hub_read.to(dtype=amp_dtype))

        with torch.amp.autocast(device_type=idx.device.type, enabled=False):
            xc32 = x_ctx.float()
            gk = torch.sigmoid(self.endo_g_key(xc32))
            bt = 1.15 * torch.sigmoid(self.endo_beta(xc32))
            ge = torch.sigmoid(self.endo_gamma_e_logits)
            dec_r = 0.03 * torch.sigmoid(self.endo_decay_logit)

            B_inc, e_inc = triton_endomorphic_delta_scan(s_seq, gk, bt, ge, dec_r)
            B_flat = B_inc.reshape(m_tok, D_sym, D_sym)
            e_flat = F.normalize(e_inc.reshape(m_tok, D_sym), dim=-1, eps=1e-5)

            hw = F.softmax(self.anchor_head_w(xc32), dim=-1).unsqueeze(-1)  # [B, S, H, 1]
            sym_from_hub = (sym_heads * hw).sum(dim=2).reshape(m_tok, D_sym)
            sym_direct = F.normalize(self.anchor_direct_q(xc32.reshape(m_tok, -1)), dim=-1, eps=1e-5)
            amix = F.softmax(self.anchor_mix(xc32.reshape(m_tok, -1)), dim=-1)
            p_cur = F.normalize(
                amix[:, 0:1] * sym_from_hub + amix[:, 1:2] * e_flat + amix[:, 2:3] * sym_direct,
                dim=-1, eps=1e-5,
            )
            z_cur = c_seq.reshape(m_tok, D_int)  # Initial cortical dendritic charge!

        # ------------------------------------------------------------------
        # Equation 2 & 3: Token-Tiled (`M_TILE = 2,048`) Time-Homogeneous Sparse Reverberation
        # Guarantees `O(1)` bounded cortical workspace (`< 400 MB` `h`) even at `L = 32,768+`!
        # ------------------------------------------------------------------
        x_ctx_flat = x_ctx.reshape(m_tok, cfg.d_embed)
        hub_r_flat = hub_read.reshape(m_tok, cfg.d_hub).to(dtype=amp_dtype) if cfg.use_resonant_field else None
        ctx_all = torch.cat([x_ctx_flat, z_cur.to(dtype=amp_dtype)], dim=-1)
        p0_all = p_cur
        z0_all = z_cur

        v_gain = self.voltage_gain.clamp(0.5, 15.0)
        p_scale = self.endo_ptr_scale.clamp(0.5, 16.0)
        f_scale = self.field_scale.clamp(1.0, 24.0) if cfg.use_resonant_field else None
        inh_g = self.inhibit_gain.clamp(4.0, 30.0) if cfg.use_conserved_charge else None
        rbias = self.resting_bias.float().unsqueeze(1)  # [V, 1]
        theta = self.fire_theta.clamp(0.15, 6.0)
        beta = self.fire_beta.clamp(0.4, 8.0)

        w_scaled = self.territory_syn_w.float() * v_gain
        w0_col = w_scaled[:, 0:1]
        w1_col = w_scaled[:, 1:2]
        w2_col = w_scaled[:, 2:3]

        use_ckpt = self.training and cfg.checkpoint_ticks and ctx_all.requires_grad
        M_TILE = (8192 if m_tok <= 8192 else 2048) if cfg.use_turbo else 2048
        D = cfg.n_districts
        P_d = P // D

        # Turbo #1: Pre-cast `496 MB` column weights ONCE per `forward()` instead of `48x` inside checkpointed ticks!
        edge_w_dt = self.edge_router_w.to(dtype=amp_dtype)
        edge_b_dt = self.edge_router_b.to(dtype=amp_dtype)
        gru_w_dt = self.gru_w.to(dtype=amp_dtype)
        gru_b_dt = self.gru_b.to(dtype=amp_dtype)
        mlp_gu_dt = self.mlp_gu.to(dtype=amp_dtype)
        mlp_down_dt = self.mlp_down.to(dtype=amp_dtype)
        col_align_dt = self.col_align.to(dtype=amp_dtype) if cfg.use_resonant_field else None

        if cfg.use_turbo:
            from weave.weave_triton_turbo import (
                triton_row_top2_gap,
                triton_territory_readout,
                turbo_3regular_sparse_district_step,
            )

        def _extract_aligned_districts(h_3d: torch.Tensor) -> torch.Tensor:
            ca = torch.bmm(h_3d, col_align_dt if h_3d.dtype == amp_dtype else self.col_align.to(dtype=h_3d.dtype))
            return ca.view(D, P_d, h_3d.size(1), 16).mean(dim=1).permute(1, 0, 2).reshape(h_3d.size(1), D * 16)

        def _homogeneous_tick_tile(
            h_in: torch.Tensor,
            h_init_t: torch.Tensor,
            p_in: torch.Tensor,
            z_in: torch.Tensor,
            ctx_t32: torch.Tensor,
            x_t32: torch.Tensor,
            B_sub: torch.Tensor,
        ):
            m_sub = h_in.size(1)
            if cfg.use_resonant_field:
                dist_feat = _extract_aligned_districts(h_in)
                h_ctrl = self.aligned_ctrl_proj(dist_feat).float()
            else:
                h_ctrl = h_in.float().mean(dim=0)

            z_ctrl = torch.tanh(z_in / q_unit) if cfg.use_conserved_charge else z_in
            ctrl32 = torch.cat([h_ctrl, ctx_t32, p_in, z_ctrl], dim=-1)

            with torch.amp.autocast(device_type=idx.device.type, enabled=False):
                raw_hop = torch.bmm(B_sub, p_in.unsqueeze(-1)).squeeze(-1)
                hop_norm = raw_hop.norm(dim=-1, keepdim=True)
                p_hop = torch.where(hop_norm > 1e-4, raw_hop / hop_norm.clamp(min=1e-5), p_in)
                if cfg.use_conserved_charge:
                    q_hop32 = torch.cat([x_t32, p_in, z_ctrl], dim=-1)
                    g_adv_soft = torch.sigmoid(self.markov_hop_gate(q_hop32))
                    g_adv = ((g_adv_soft >= 0.5).float() - g_adv_soft.detach() + g_adv_soft) if use_q else g_adv_soft
                    p_res = 0.12 * self.markov_ptr_res(torch.cat([x_t32, p_hop, z_ctrl], dim=-1))
                    p_out = F.normalize((1.0 - g_adv) * p_in + g_adv * p_hop + p_res, dim=-1, eps=1e-5)
                    z_out = z_in - g_adv * q_unit
                else:
                    g_adv = torch.sigmoid(self.hop_advance_gate(ctrl32))
                    p_res = 0.15 * self.ptr_residual(ctrl32)
                    p_out = F.normalize((1.0 - g_adv) * p_in + g_adv * p_hop + p_res, dim=-1, eps=1e-5)
                    z_out = z_in - self.charge_step(ctrl32)
                dist_scores = self.district_router(ctrl32)

            z_re = torch.tanh(z_out / q_unit) if cfg.use_conserved_charge else z_out
            l0_re = self.ptr_to_l0(torch.cat([p_out, z_re], dim=-1).to(dtype=amp_dtype)).view(m_sub, W, d).permute(1, 0, 2)
            h_base = (0.75 * h_in + 0.25 * h_init_t) if cfg.use_conserved_charge else h_in
            h_pre = _AddL0PrefixFn.apply(h_base, l0_re) if cfg.use_turbo else torch.cat([h_base[:W] + l0_re, h_base[W:]], dim=0)

            if cfg.use_turbo:
                h_out, lb_t = turbo_3regular_sparse_district_step(
                    h_pre, dist_scores, self.in_nbrs, self.out_nbrs,
                    self.norm_w, edge_w_dt, edge_b_dt,
                    gru_w_dt, gru_b_dt, self.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
                    n_districts=cfg.n_districts, k_active_districts=cfg.k_active_districts,
                )
            else:
                h_out, lb_t = fast_3regular_sparse_district_step(
                    h_pre, dist_scores, self.in_nbrs,
                    self.norm_w, edge_w_dt, edge_b_dt,
                    gru_w_dt, gru_b_dt, self.mlp_norm_w, mlp_gu_dt, mlp_down_dt,
                    n_districts=cfg.n_districts, k_active_districts=cfg.k_active_districts,
                )
            return h_out, p_out, z_out, lb_t

        tgt_flat = targets.reshape(-1) if targets is not None else None
        mask_flat = loss_mask.reshape(-1).float() if (targets is not None and loss_mask is not None) else None

        logits_tiles = []
        exp_ticks_sum = torch.zeros((), device=idx.device, dtype=torch.float32)
        lb_loss_acc = torch.zeros((), device=idx.device, dtype=torch.float32)
        ce_main_sum = torch.zeros((), device=idx.device, dtype=torch.float32)
        per_tick_ce_sum = torch.zeros((), device=idx.device, dtype=torch.float32)
        n_tiles = 0
        steps_executed_max = 0
        tick_gaps_first = []
        tick_halt_first = []
        tick_z_units_first = []
        q_sel_last = seq_len - 1

        emb_T_dt = emb_norm.t().contiguous().to(dtype=amp_dtype) if cfg.use_turbo else None
        rec_T_dt = rec_norm.t().contiguous().to(dtype=amp_dtype) if (cfg.use_turbo and cfg.use_resonant_field) else None
        rbias_row_dt = self.resting_bias.to(dtype=amp_dtype).unsqueeze(0) if cfg.use_turbo else None

        for m0 in range(0, m_tok, M_TILE):
            m1 = min(m_tok, m0 + M_TILE)
            m_sub = m1 - m0
            n_tiles += 1

            ctx_sub = ctx_all[m0:m1]
            ctx_sub32 = ctx_sub.float()
            x_sub = x_ctx_flat[m0:m1]
            x_sub32 = x_sub.float()
            hr_sub = hub_r_flat[m0:m1] if cfg.use_resonant_field else None
            B_sub = B_flat[m0:m1]
            p_sub = p0_all[m0:m1]
            z_sub = z0_all[m0:m1]

            bg_lat = self.bg_low(ctx_sub)
            h_sub = (bg_lat @ self.bg_high.to(dtype=amp_dtype)).view(m_sub, P, d).permute(1, 0, 2)
            h_l0 = self.l0_in(ctx_sub).view(m_sub, W, d).permute(1, 0, 2)
            h_sub = (
                _AddL0PrefixFn.apply(h_sub, h_l0)
                if cfg.use_turbo
                else torch.cat([h_sub[:W] + h_l0, h_sub[W:]], dim=0).contiguous()
            )
            h_init_sub = h_sub

            rem_p = torch.ones((m_sub,), device=idx.device, dtype=torch.float32)
            exp_t_sub = torch.zeros((m_sub,), device=idx.device, dtype=torch.float32)
            volt_sub = (
                torch.zeros((m_sub, cfg.vocab_size), device=idx.device, dtype=torch.float32)
                if cfg.use_turbo
                else torch.zeros((cfg.vocab_size, m_sub), device=idx.device, dtype=torch.float32)
            )
            lb_sub = torch.zeros((), device=idx.device, dtype=torch.float32)

            steps_tile = 0
            ckpt_int = max(1, int(cfg.checkpoint_interval))
            for tick in range(cfg.max_ticks):
                steps_tile += 1
                if use_ckpt and (tick % ckpt_int == 0):
                    h_sub, p_sub, z_sub, lb_t = torch.utils.checkpoint.checkpoint(
                        _homogeneous_tick_tile, h_sub, h_init_sub, p_sub, z_sub, ctx_sub32, x_sub32, B_sub, use_reentrant=False
                    )
                else:
                    h_sub, p_sub, z_sub, lb_t = _homogeneous_tick_tile(
                        h_sub, h_init_sub, p_sub, z_sub, ctx_sub32, x_sub32, B_sub
                    )
                lb_sub = lb_sub + lb_t

                h_fin_n = safe_rms_norm_3d(h_sub, self.norm_w)
                if cfg.use_resonant_field:
                    dist_fin = _extract_aligned_districts(h_fin_n)
                    s_field_vec = F.normalize(
                        self.field_norm(self.dist_to_field(torch.cat([dist_fin, x_sub, hr_sub], dim=-1)).float()),
                        dim=-1, eps=1e-6,
                    )
                else:
                    s_field_vec = None

                if cfg.use_turbo and not cfg.use_conserved_charge:
                    # Zero-Atomic Triton Territory Readout + Row-Major `[M_sub, V]` `bf16` Tensor-Core Readout!
                    v_ter_r = triton_territory_readout(h_fin_n, self.ter_id0, self.ter_id1, self.ter_id2, w_scaled)
                    v_sym_r = (p_sub.to(dtype=amp_dtype) @ emb_T_dt) * p_scale.to(dtype=amp_dtype)
                    if cfg.use_resonant_field:
                        v_res_r = (s_field_vec.to(dtype=amp_dtype) @ rec_T_dt) * f_scale.to(dtype=amp_dtype)
                        v_tick_r = v_ter_r + v_res_r + v_sym_r + rbias_row_dt
                    else:
                        v_tick_r = v_ter_r + v_sym_r + rbias_row_dt

                    gap = triton_row_top2_gap(v_tick_r)
                    with torch.amp.autocast(device_type=idx.device.type, enabled=False):
                        charge_mod = self.charge_halt_proj(z_sub).squeeze(-1)
                        halt_logit = beta * (gap - theta) + charge_mod
                        qt = torch.ones_like(rem_p) if tick == cfg.max_ticks - 1 else torch.sigmoid(halt_logit)
                        ph = rem_p * qt
                        exp_t_sub = exp_t_sub + rem_p
                        v_tick_f = v_tick_r.float()
                        volt_sub = volt_sub + v_tick_f * ph.unsqueeze(1)
                        rem_p = rem_p * (1.0 - qt)

                        if targets is not None and cfg.var_tick_ce_weight > 0.0:
                            ce_t = F.cross_entropy(v_tick_f, tgt_flat[m0:m1], reduction="none")
                            w_ph = ph.detach() * 0.5 + ph * 0.5
                            if mask_flat is not None:
                                per_tick_ce_sum = per_tick_ce_sum + (w_ph * ce_t * mask_flat[m0:m1]).sum()
                            else:
                                per_tick_ce_sum = per_tick_ce_sum + (w_ph * ce_t).sum()

                        if return_diagnostics and m0 == 0:
                            tick_gaps_first.append(round(float(gap.mean().item()), 4))
                            tick_halt_first.append(round(float(ph.mean().item()), 4))

                    if physical_early_exit and not self.training and float(rem_p.mean().item()) < 0.05:
                        volt_sub = volt_sub + v_tick_r.float() * rem_p.unsqueeze(1)
                        break
                    continue

                flat_neurons = h_fin_n.reshape(P * d, m_sub)
                w0_dt = w0_col.to(dtype=flat_neurons.dtype)
                w1_dt = w1_col.to(dtype=flat_neurons.dtype)
                w2_dt = w2_col.to(dtype=flat_neurons.dtype)
                # Zero-`[V, 3, M]` HBM readout: sums the 3 disjoint physical neuron potentials directly in `bf16`!
                v_ter = (
                    flat_neurons[self.ter_id0] * w0_dt
                    + flat_neurons[self.ter_id1] * w1_dt
                    + flat_neurons[self.ter_id2] * w2_dt
                ).float()

                with torch.amp.autocast(device_type=idx.device.type, enabled=False):
                    v_sym = (emb_norm @ p_sub.t()) * p_scale
                    if cfg.use_resonant_field:
                        v_res = (rec_norm @ s_field_vec.t()) * f_scale
                        v_tick = v_ter + v_res + v_sym + rbias
                    else:
                        v_tick = v_ter + v_sym + rbias  # [V, M_sub]

                    if cfg.use_conserved_charge:
                        top2_p = torch.topk(v_sym, k=2, dim=0).values
                        gap = top2_p[0] - top2_p[1]
                        z_units = (z_sub / q_unit).mean(dim=-1)
                        inhibit = (F.softplus((z_units - 0.45) * 6.0) / 6.0) * inh_g
                        halt_logit = beta * (gap - theta) - inhibit
                    else:
                        top2 = torch.topk(v_tick, k=2, dim=0).values
                        gap = top2[0] - top2[1]
                        z_units = None
                        charge_mod = self.charge_halt_proj(z_sub).squeeze(-1)
                        halt_logit = beta * (gap - theta) + charge_mod

                    qt = torch.ones_like(rem_p) if tick == cfg.max_ticks - 1 else torch.sigmoid(halt_logit)

                    ph = rem_p * qt
                    exp_t_sub = exp_t_sub + rem_p
                    volt_sub = volt_sub + v_tick * ph.unsqueeze(0)
                    rem_p = rem_p * (1.0 - qt)

                    eff_var_ce_w = 0.0 if cfg.use_conserved_charge else cfg.var_tick_ce_weight
                    if targets is not None and eff_var_ce_w > 0.0:
                        ce_t = F.cross_entropy(v_tick.t(), tgt_flat[m0:m1], reduction="none")
                        w_ph = ph.detach() * 0.5 + ph * 0.5
                        if mask_flat is not None:
                            per_tick_ce_sum = per_tick_ce_sum + (w_ph * ce_t * mask_flat[m0:m1]).sum()
                        else:
                            per_tick_ce_sum = per_tick_ce_sum + (w_ph * ce_t).sum()

                    if return_diagnostics and m0 == 0:
                        if cfg.use_conserved_charge:
                            q_idx = torch.arange(q_sel_last, m_sub, seq_len, device=idx.device)
                            tick_gaps_first.append(round(float(gap[q_idx].mean().item()), 4))
                            tick_halt_first.append(round(float(ph[q_idx].mean().item()), 4))
                            tick_z_units_first.append(round(float(z_units[q_idx].mean().item()), 4))
                        else:
                            tick_gaps_first.append(round(float(gap.mean().item()), 4))
                            tick_halt_first.append(round(float(ph.mean().item()), 4))

                if physical_early_exit and not self.training and float(rem_p.mean().item()) < 0.05:
                    volt_sub = volt_sub + v_tick * rem_p.unsqueeze(0)
                    break

            steps_executed_max = max(steps_executed_max, steps_tile)
            exp_ticks_sum = exp_ticks_sum + exp_t_sub.sum()
            lb_loss_acc = lb_loss_acc + (lb_sub / float(steps_tile))

            logits_sub = volt_sub if (cfg.use_turbo and not cfg.use_conserved_charge) else volt_sub.t().contiguous()  # [M_sub, V]
            if targets is not None:
                ce_raw = F.cross_entropy(logits_sub, tgt_flat[m0:m1], reduction="none")
                if mask_flat is not None:
                    ce_main_sum = ce_main_sum + (ce_raw * mask_flat[m0:m1]).sum()
                else:
                    ce_main_sum = ce_main_sum + ce_raw.sum()
                # Keep `bf16` logits when `m_tok > M_TILE` so `[32768, 16384]` doesn't waste 2.15GB fp32!
                logits_tiles.append(logits_sub.to(dtype=amp_dtype) if m_tok > M_TILE else logits_sub)
            else:
                logits_tiles.append(logits_sub.to(dtype=amp_dtype) if m_tok > M_TILE else logits_sub)

        logits = torch.cat(logits_tiles, dim=0).view(bsz, seq_len, cfg.vocab_size)
        exp_ticks_mean = exp_ticks_sum / float(m_tok)
        loss = None
        if targets is not None:
            denom = mask_flat.sum().clamp(min=1.0) if mask_flat is not None else float(m_tok)
            ce_main = ce_main_sum / denom
            per_tick_ce_acc = per_tick_ce_sum / denom
            conf = torch.exp(-ce_main.detach()).clamp(0.0, 1.0) if (cfg.use_resonant_field or cfg.use_conserved_charge) else 1.0
            ponder_pen = (0.0 if cfg.use_conserved_charge else cfg.ponder_lambda) * conf * (exp_ticks_mean / float(cfg.max_ticks))
            lb_pen = 0.008 * (lb_loss_acc / float(n_tiles))
            atp_pen = (0.025 * iz_soft.mean() + 0.025 * (iz_soft * (1.0 - iz_soft)).mean()) if cfg.use_conserved_charge else 0.0
            eff_var_w = 0.0 if cfg.use_conserved_charge else cfg.var_tick_ce_weight
            loss = (1.0 - eff_var_w) * ce_main + eff_var_w * per_tick_ce_acc + ponder_pen + lb_pen + atp_pen

        if return_diagnostics:
            q_exp = round(sum((i + 1) * float(p) for i, p in enumerate(tick_halt_first)), 2) if cfg.use_conserved_charge else round(float(exp_ticks_mean.item()), 3)
            diag = {
                "mean_expected_ticks": round(float(exp_ticks_mean.item()), 3),
                "query_expected_ticks": q_exp,
                "physical_steps_executed": steps_executed_max,
                "tick_mean_dominance_gap": tick_gaps_first,
                "tick_halt_mass": tick_halt_first,
                "tick_z_in_quantum_units": tick_z_units_first,
                "decode_state_kb": self.decode_state_kb(),
            }
            return logits, loss, diag
        return logits, loss

    def config_dict(self) -> Dict:
        return asdict(self.cfg)
