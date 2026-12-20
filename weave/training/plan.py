"""Resolve the scalar training schedule once for preflight, execution and prefetch."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from typing import Any, Mapping

from weave.generations import resolve_seq_switch_batch


@dataclass(frozen=True)
class BatchGeometry:
    micro_bsz: int
    grad_accum: int
    seq_len: int

    @property
    def lanes(self) -> int:
        return self.micro_bsz * self.grad_accum

    @property
    def tokens_per_rank(self) -> int:
        return self.lanes * self.seq_len


@dataclass(frozen=True)
class TrainingPlan:
    """Resolved launch defaults. Runtime optimizer state and FLOPs accounting stay in the trainer."""

    phase1: BatchGeometry
    phase2: BatchGeometry | None
    seq_len_switch_frac: float
    muon_lr: float
    adamw_lr: float
    stage0_ssl_steps: int
    total_tokens: int
    tok_per_param: float | None  # Only automatic budgets follow the materialized parameter count.

    @staticmethod
    def progress_at(effective_step: int, planned_steps: int) -> float:
        return float(effective_step) / float(max(1, planned_steps))

    def geometry_at(self, effective_step: int, planned_steps: int) -> BatchGeometry:
        """R128M uses the effective update count, including the exact switch boundary."""
        if self.phase2 is not None and self.progress_at(effective_step, planned_steps) >= self.seq_len_switch_frac:
            return self.phase2
        return self.phase1

    def with_actual_params(self, n_total: int) -> TrainingPlan:
        if self.tok_per_param is None:
            return self
        return replace(self, total_tokens=int(round(self.tok_per_param * float(n_total))))

    def apply_to(self, args: argparse.Namespace) -> None:
        """Populate legacy trainer fields consumed by logging, checkpoints and the optimizer."""
        args.micro_bsz = self.phase1.micro_bsz
        args.grad_accum = self.phase1.grad_accum
        if self.phase2 is not None:
            args.micro_bsz_after_switch = self.phase2.micro_bsz
            args.grad_accum_after_switch = self.phase2.grad_accum
        args.muon_lr = self.muon_lr
        args.adamw_lr = self.adamw_lr
        args.stage0_ssl_steps = self.stage0_ssl_steps
        args.total_tokens = self.total_tokens


def resolve_training_plan(args: argparse.Namespace, sched: Mapping[str, Any]) -> TrainingPlan:
    """Honor explicit overrides, then use scale defaults. Leave the input namespace untouched."""
    def resolved(name: str) -> Any:
        value = getattr(args, name)
        return sched[name] if value is None else value

    first = BatchGeometry(int(resolved("micro_bsz")), int(resolved("grad_accum")), int(args.seq_len))
    frac = float(args.seq_len_switch_frac)
    sl2 = int(args.seq_len_after_switch)
    mb2, ga2, switch = resolve_seq_switch_batch(
        first.micro_bsz, first.grad_accum, first.seq_len, sl2, frac,
        int(args.micro_bsz_after_switch), int(args.grad_accum_after_switch),
    )
    explicit = args.total_tokens is not None and int(args.total_tokens) > 0
    plan = TrainingPlan(
        phase1=first,
        phase2=BatchGeometry(mb2, ga2, sl2) if switch else None,
        seq_len_switch_frac=frac,
        muon_lr=float(resolved("muon_lr")),
        adamw_lr=float(resolved("adamw_lr")),
        stage0_ssl_steps=int(resolved("stage0_ssl_steps")),
        total_tokens=int(args.total_tokens) if explicit else 0,
        tok_per_param=None if explicit else float(args.tok_per_param),
    )
    return plan if explicit else plan.with_actual_params(sched["actual_weave_params"])
