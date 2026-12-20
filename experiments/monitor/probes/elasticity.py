"""Spatiotemporal Elasticity ("Save & Overclock") Slope & Lightweight ΔICL Probe (`elasticity`).

Top-level imports are 100% pure Python stdlib so `build_elasticity_tasks`, `build_icl_tasks`,
and `summarize_elasticity_scores` can be unit-tested without importing `torch`.
"""
from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from experiments.monitor import schema
except ImportError:
    import schema  # type: ignore[no-redef]

DEFAULT_TICKS: Tuple[int, ...] = (2, 4, 8, 12)
DEFAULT_RELAX_SHIFT = 0.50

_HOP_CHAINS: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("Zorvax", "Kelnor", "Vireth", "Mordak", "key"),
    ("Talyx", "Brevon", "Quorin", "Selvar", "seal"),
    ("Nethra", "Dolvik", "Orynex", "Faelor", "coin"),
    ("Calyx", "Draven", "Ysora", "Pellix", "map"),
    ("Rovik", "Tamsin", "Jorath", "Velin", "lamp"),
    ("Lyrak", "Sovren", "Haldor", "Xelva", "ring"),
    ("Mavik", "Seltor", "Branik", "Ovelin", "card"),
    ("Koreth", "Dalmir", "Vexon", "Talor", "stone"),
)

_STATE_CHAINS: Tuple[Tuple[str, str, str, str], ...] = (
    ("alpha", "gamma", "delta", "beta"),
    ("north", "east", "south", "west"),
    ("amber", "cobalt", "jade", "ruby"),
    ("copper", "silver", "iron", "gold"),
    ("cedar", "birch", "maple", "oak"),
    ("flint", "slate", "quartz", "onyx"),
    ("sparrow", "falcon", "heron", "owl"),
    ("river", "canyon", "meadow", "ridge"),
)

_ICL_CLASSES: Tuple[Tuple[str, str], ...] = (
    ("zx", " North"),
    ("kr", " South"),
    ("vt", " East"),
    ("md", " West"),
)

_ICL_DEMO_SUFFIXES: Tuple[str, ...] = ("11", "24", "37", "48")
_ICL_EVAL_SUFFIXES: Tuple[str, ...] = ("63", "79", "92")


def build_elasticity_tasks() -> List[Dict[str, Any]]:
    """Build 16 deterministic unseen multi-step reasoning tasks (zero train/val leakage)."""
    tasks: List[Dict[str, Any]] = []
    for idx, (a, b, c, d, item) in enumerate(_HOP_CHAINS):
        prompt = (
            f"Rule: {a} passes the {item} to {b}. "
            f"{b} passes the {item} to {c}. "
            f"Question: Who holds the {item} now? Answer:"
        )
        cands = [f" {c}", f" {a}", f" {b}", f" {d}"]
        shift = idx % 4
        if shift:
            cands = cands[-shift:] + cands[:-shift]
        tasks.append({
            "id": f"hop_{idx:02d}",
            "prompt": prompt,
            "candidates": cands,
            "target_idx": shift,
        })
    for idx, (s0, s1, s2, s3) in enumerate(_STATE_CHAINS):
        prompt = (
            f"State starts at {s0}. "
            f"Rule 1: {s0} becomes {s1}. "
            f"Rule 2: {s1} becomes {s2}. "
            f"Rule 3: {s2} becomes {s3}. "
            "Question: Final state is"
        )
        cands = [f" {s3}", f" {s0}", f" {s1}", f" {s2}"]
        shift = idx % 4
        if shift:
            cands = cands[-shift:] + cands[:-shift]
        tasks.append({
            "id": f"chain_{idx:02d}",
            "prompt": prompt,
            "candidates": cands,
            "target_idx": shift,
        })
    return tasks


def build_icl_tasks() -> List[Dict[str, Any]]:
    """Build 12 unseen 4-class cipher ICL tasks evaluated at 0-shot, 4-shot, and 16-shot."""
    demos: List[str] = []
    for suf in _ICL_DEMO_SUFFIXES:
        for prefix, label in _ICL_CLASSES:
            demos.append(f"Code {prefix}{suf} ->{label}")

    prefix_4 = "\n".join(demos[:4]) + "\n"
    prefix_16 = "\n".join(demos[:16]) + "\n"
    candidates = [label for _, label in _ICL_CLASSES]

    tasks: List[Dict[str, Any]] = []
    for s_idx, suf in enumerate(_ICL_EVAL_SUFFIXES):
        for c_idx, (prefix, _) in enumerate(_ICL_CLASSES):
            query = f"Code {prefix}{suf} ->"
            tasks.append({
                "id": f"icl_{s_idx}_{c_idx}",
                "prompt_0": query,
                "prompt_4": prefix_4 + query,
                "prompt_16": prefix_16 + query,
                "candidates": list(candidates),
                "target_idx": c_idx,
            })
    return tasks


def _check_finite_number(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"non-finite elasticity metric {label!r}: {val!r}")
    return float(val)


def summarize_elasticity_scores(
    tick_scores: Optional[Dict[int, Dict[str, float]]] = None,
    width_scores: Optional[Dict[str, Dict[str, float]]] = None,
    icl_scores: Optional[Dict[int, Dict[str, float]]] = None,
) -> Tuple[Dict[str, Optional[float]], List[str]]:
    """Pure-Python summary of temporal/spatial overclocking slopes and ΔICL metrics."""
    metrics: Dict[str, Optional[float]] = {}
    alerts: List[str] = []

    # A. Temporal overclocking slope
    for t in DEFAULT_TICKS:
        entry = (tick_scores or {}).get(t)
        if entry is not None:
            metrics[f"tick_acc_t{t}"] = round(_check_finite_number(entry["acc"], f"tick_acc_t{t}"), 6)
            metrics[f"tick_nll_t{t}"] = round(_check_finite_number(entry["nll"], f"tick_nll_t{t}"), 6)
        else:
            metrics[f"tick_acc_t{t}"] = None
            metrics[f"tick_nll_t{t}"] = None

    if metrics["tick_acc_t4"] is not None and metrics["tick_acc_t12"] is not None:
        metrics["depth_acc_gain_t12_vs_t4"] = round(
            float(metrics["tick_acc_t12"]) - float(metrics["tick_acc_t4"]), 6
        )
        metrics["depth_nll_gain_t12_vs_t4"] = round(
            float(metrics["tick_nll_t4"]) - float(metrics["tick_nll_t12"]), 6
        )
    else:
        metrics["depth_acc_gain_t12_vs_t4"] = None
        metrics["depth_nll_gain_t12_vs_t4"] = None

    # B. Spatial overclocking slope
    if width_scores and "default" in width_scores and "wide" in width_scores:
        def_acc = _check_finite_number(width_scores["default"]["acc"], "width_default_acc")
        def_nll = _check_finite_number(width_scores["default"]["nll"], "width_default_nll")
        wide_acc = _check_finite_number(width_scores["wide"]["acc"], "width_wide_acc")
        wide_nll = _check_finite_number(width_scores["wide"]["nll"], "width_wide_nll")
        metrics["width_default_nll"] = round(def_nll, 6)
        metrics["width_wide_nll"] = round(wide_nll, 6)
        metrics["width_relax_delta_nll"] = round(wide_nll - def_nll, 6)
        metrics["width_default_acc"] = round(def_acc, 6)
        metrics["width_wide_acc"] = round(wide_acc, 6)
        metrics["width_relax_acc_gain"] = round(wide_acc - def_acc, 6)
    else:
        metrics["width_default_nll"] = None
        metrics["width_wide_nll"] = None
        metrics["width_relax_delta_nll"] = None
        metrics["width_default_acc"] = None
        metrics["width_wide_acc"] = None
        metrics["width_relax_acc_gain"] = None

    # C. Lightweight ΔICL leading indicator
    for shots in (0, 4, 16):
        entry = (icl_scores or {}).get(shots)
        if entry is not None:
            metrics[f"icl_acc_{shots}shot"] = round(
                _check_finite_number(entry["acc"], f"icl_acc_{shots}shot"), 6
            )
            if shots in (0, 16):
                metrics[f"icl_nll_{shots}shot"] = round(
                    _check_finite_number(entry["nll"], f"icl_nll_{shots}shot"), 6
                )
        else:
            metrics[f"icl_acc_{shots}shot"] = None
            if shots in (0, 16):
                metrics[f"icl_nll_{shots}shot"] = None

    if metrics["icl_acc_0shot"] is not None and metrics["icl_acc_16shot"] is not None:
        metrics["delta_icl_acc_16_vs_0"] = round(
            float(metrics["icl_acc_16shot"]) - float(metrics["icl_acc_0shot"]), 6
        )
        metrics["delta_icl_nll_16_vs_0"] = round(
            float(metrics["icl_nll_0shot"]) - float(metrics["icl_nll_16shot"]), 6
        )
    else:
        metrics["delta_icl_acc_16_vs_0"] = None
        metrics["delta_icl_nll_16_vs_0"] = None

    # Honest alerts
    depth_nll_gain = metrics["depth_nll_gain_t12_vs_t4"]
    if depth_nll_gain is not None and depth_nll_gain < -0.05:
        alerts.append(
            f"deep ticks degraded NLL: depth_nll_gain_t12_vs_t4={depth_nll_gain:.4f} < -0.05"
        )
    width_delta = metrics["width_relax_delta_nll"]
    if width_delta is not None and width_delta > 0.15:
        alerts.append(
            f"wide-brain relaxation NLL drift: width_relax_delta_nll={width_delta:.4f} > 0.15"
        )
    delta_icl_nll = metrics["delta_icl_nll_16_vs_0"]
    if delta_icl_nll is not None and delta_icl_nll <= 0.0:
        alerts.append(
            f"no positive few-shot ICL signal: delta_icl_nll_16_vs_0={delta_icl_nll:.4f} <= 0.0"
        )

    return metrics, alerts


def mean_candidate_logprob(tok_logprobs: Sequence[float]) -> float:
    """Length-normalized mean log-probability for a candidate continuation."""
    if not tok_logprobs:
        raise ValueError("empty candidate token logprobs")
    total_lp = 0.0
    for lp in tok_logprobs:
        val = float(lp)
        if not math.isfinite(val):
            raise ValueError(f"non-finite candidate logprob: {lp!r}")
        total_lp += val
    mean_lp = total_lp / len(tok_logprobs)
    if not math.isfinite(mean_lp):
        raise ValueError(f"non-finite candidate mean logprob: {mean_lp!r}")
    return mean_lp


def score_choice_tie_strict(
    cand_scores: Sequence[float],
    target_idx: int,
    *,
    tie_atol: float = 1e-9,
) -> bool:
    """Return True iff `cand_scores[target_idx]` strictly beats every distractor (ties get 0)."""
    if not cand_scores or target_idx < 0 or target_idx >= len(cand_scores):
        return False
    target_score = cand_scores[target_idx]
    distractor_scores = [s for i, s in enumerate(cand_scores) if i != target_idx]
    return bool(distractor_scores) and (target_score - max(distractor_scores)) > tie_atol


def _score_choice_tasks(
    model: Any,
    codec: Any,
    tasks: Sequence[Tuple[str, Sequence[str], int]],
    device: Any,
    max_seq_len: int,
    forced_max_ticks: Optional[int] = None,
) -> Optional[Dict[str, float]]:
    try:
        from experiments.monitor.probes.common import candidate_logprob_batches
    except ImportError:
        from probes.common import candidate_logprob_batches  # type: ignore[no-redef]

    pairs = []
    questions = []
    for prompt_text, candidates, target_idx in tasks:
        prompt_ids = codec.encode(prompt_text)
        cand_id_lists = [codec.encode(c) for c in candidates]
        if not prompt_ids or any(not ids for ids in cand_id_lists):
            continue
        if max_seq_len > 0 and any(len(prompt_ids) + len(ids) > max_seq_len for ids in cand_id_lists):
            continue
        # Identical answers must tie even if different batch rows round differently.
        by_tokens = {}
        choices = []
        for ids in cand_id_lists:
            key = tuple(ids)
            if key not in by_tokens:
                by_tokens[key] = len(pairs)
                pairs.append((prompt_ids, ids))
            choices.append(by_tokens[key])
        questions.append((choices, target_idx))

    scores = [math.nan] * len(pairs)
    for indices, token_lps in candidate_logprob_batches(model, pairs, device, forced_max_ticks=forced_max_ticks):
        for i, values in zip(indices, token_lps.tolist(), strict=True):
            scores[i] = mean_candidate_logprob(values)

    hits = 0
    nlls: List[float] = []
    for choices, target_idx in questions:
        cand_scores = [scores[i] for i in choices]
        if not 0 <= target_idx < len(cand_scores) or not math.isfinite(cand_scores[target_idx]):
            continue
        if score_choice_tie_strict(cand_scores, target_idx):
            hits += 1
        nlls.append(-cand_scores[target_idx])

    if not nlls:
        return None
    return {"acc": hits / len(nlls), "nll": sum(nlls) / len(nlls)}


def run_elasticity(
    *,
    ckpt: Path,
    output: Path,
    draft: Path,
    tokenizer: Path,
    device: str,
    tasks: str = "",
    ticks: Sequence[int] = DEFAULT_TICKS,
    relax_shift: float = DEFAULT_RELAX_SHIFT,
) -> Dict[str, Any]:
    """Run read-only spatiotemporal elasticity & ΔICL probe and return schema v1 report."""
    del output, draft, tasks  # handled by evaluate.py staging
    import torch

    try:
        from experiments.monitor.probes.common import load_checkpoint_model
    except ImportError:
        from probes.common import load_checkpoint_model  # type: ignore[no-redef]

    model, codec, meta = load_checkpoint_model(ckpt, tokenizer, device)
    if not codec.ready:
        raise ValueError(f"elasticity probe requires a loaded tokenizer (checked {tokenizer})")

    first_param = next(model.parameters(), None)
    torch_device = first_param.device if first_param is not None else torch.device(
        "cuda:0" if str(device).strip().lower() == "auto" and torch.cuda.is_available() else (
            "cpu" if str(device).strip().lower() == "auto" else device
        )
    )
    max_seq_len = int(meta.get("max_seq_len") or 0)
    model.eval()

    reasoning_tasks = [
        (t["prompt"], t["candidates"], int(t["target_idx"]))
        for t in build_elasticity_tasks()
    ]

    # A. Temporal overclocking slope (graceful skip if `forced_max_ticks` unsupported)
    forward_params = inspect.signature(model.forward).parameters
    tick_scores: Optional[Dict[int, Dict[str, float]]] = None
    if "forced_max_ticks" in forward_params:
        tick_scores = {}
        for t in ticks:
            scored = _score_choice_tasks(
                model, codec, reasoning_tasks, torch_device, max_seq_len, forced_max_ticks=int(t)
            )
            if scored is not None:
                tick_scores[int(t)] = scored

    # B. Spatial overclocking slope via strict read-only `homeo_theta` relaxation
    width_scores: Optional[Dict[str, Dict[str, float]]] = None
    homeo_theta = getattr(model, "homeo_theta", None)
    if isinstance(homeo_theta, torch.Tensor):
        orig_homeo_theta = homeo_theta.detach().clone()
        default_scored = _score_choice_tasks(
            model, codec, reasoning_tasks, torch_device, max_seq_len, forced_max_ticks=None
        )
        wide_scored: Optional[Dict[str, float]] = None
        try:
            with torch.no_grad():
                homeo_theta.copy_(orig_homeo_theta - float(relax_shift))
            wide_scored = _score_choice_tasks(
                model, codec, reasoning_tasks, torch_device, max_seq_len, forced_max_ticks=None
            )
        finally:
            with torch.no_grad():
                homeo_theta.copy_(orig_homeo_theta)
            if not torch.equal(homeo_theta, orig_homeo_theta):
                raise RuntimeError("homeo_theta was not bit-identically restored after elasticity probe")
        if default_scored is not None and wide_scored is not None:
            width_scores = {"default": default_scored, "wide": wide_scored}

    # C. Lightweight ΔICL (0-shot -> 4-shot -> 16-shot)
    icl_raw = build_icl_tasks()
    icl_scores: Dict[int, Dict[str, float]] = {}
    for shots in (0, 4, 16):
        shot_tasks = [
            (t[f"prompt_{shots}"], t["candidates"], int(t["target_idx"]))
            for t in icl_raw
        ]
        scored = _score_choice_tasks(
            model, codec, shot_tasks, torch_device, max_seq_len, forced_max_ticks=None
        )
        if scored is not None:
            icl_scores[shots] = scored

    metrics, alerts = summarize_elasticity_scores(
        tick_scores=tick_scores,
        width_scores=width_scores,
        icl_scores=icl_scores,
    )

    report_meta: Dict[str, Any] = {
        "step": int(meta["step"]),
        "n_params": int(meta["n_params"]),
        "arch": str(meta.get("arch", "unknown")),
        "ckpt_path": str(ckpt),
        "contract": {
            "suite": schema.PROBE_SUITES["elasticity"],
            "ticks": [int(t) for t in ticks],
            "relax_shift": float(relax_shift),
        },
    }
    if meta.get("cum_tokens") is not None:
        report_meta["cum_tokens"] = int(meta["cum_tokens"])
    if meta.get("milestone_tokens") is not None:
        report_meta["milestone_tokens"] = int(meta["milestone_tokens"])

    report = {
        "schema_version": schema.SCHEMA_VERSION,
        "probe": "elasticity",
        "meta": report_meta,
        "metrics": metrics,
        "alerts": alerts,
    }
    schema.validate_probe_report(report)
    return report
