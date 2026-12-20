"""Architecture-agnostic organ health, gradient liveness, and memory retention probe.

Read-only diagnostic plugin for `experiments/monitor/evaluate.py`:
- Zero architecture-specific field hardcoding (works across Cortex v3, v3.2, v4+).
- Zero weight mutation, zero optimizer steps, zero train/val data access.
- Top-level imports are 100% pure Python stdlib so timescale & dead-head helpers can be
  unit-tested without importing `torch`.
"""
from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from experiments.monitor import schema
except ImportError:
    import schema  # type: ignore[no-redef]

DEFAULT_GAPS: Tuple[int, ...] = (0, 64, 256, 512, 1024)
DEFAULT_GRAD_SEQ_LEN = 64
DORMANT_RMS_THRESHOLD = 1e-6
CLOSED_GATE_RMS_THRESHOLD = 1e-3
CLOSED_GATE_BIAS_THRESHOLD = -8.0
SATURATED_GAIN_THRESHOLD = 8.0
_TIMESCALE_ATTRS: Tuple[str, ...] = ("endo_gamma_e_logits", "cort_mem_decay_logit")
_MEMORY_GATE_ATTRS: Tuple[str, ...] = ("endo_beta", "endo_g_key", "endo_wakeup_gate")
_NONTEXT_PARAM_PREFIXES: Tuple[str, ...] = ("sensory_stem.", "topdown_ctx_pred.")
_SYNTHETIC_ENTITIES: Tuple[Tuple[str, str], ...] = (
    ("Zorvax", "7419"),
    ("Kelnor", "2853"),
    ("Vireth", "9164"),
    ("Mordak", "3608"),
)
_SYNTHETIC_FILLER = " The river flows calmly across the quiet valley."


def _finite_or_none(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _sigmoid_clamped(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        val = 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        val = z / (1.0 + z)
    return min(max(val, 1e-6), 1.0 - 1e-6)


def summarize_timescale_logits(
    values: Sequence[float],
    n_heads: Optional[int] = None,
) -> Dict[str, Any]:
    """Pure-stdlib decay/half-life summary at true head granularity when `n_heads` divides `len(values)`."""
    raw = [float(v) for v in values]
    total = len(raw)
    if total == 0:
        return {"half_lives": [], "dormant_head_count": 0, "n_units": 0}

    use_heads = (
        isinstance(n_heads, int)
        and not isinstance(n_heads, bool)
        and n_heads > 0
        and total % n_heads == 0
    )
    decays: List[float] = []
    if use_heads:
        stride = total // int(n_heads)
        for h in range(int(n_heads)):
            chunk = [v for v in raw[h * stride : (h + 1) * stride] if math.isfinite(v)]
            if not chunk:
                continue
            mean_decay = sum(_sigmoid_clamped(v) for v in chunk) / len(chunk)
            decays.append(min(max(mean_decay, 1e-6), 1.0 - 1e-6))
    else:
        for v in raw:
            if math.isfinite(v):
                decays.append(_sigmoid_clamped(v))

    half_lives = [-math.log(2.0) / math.log(d) for d in decays]
    dormant = sum(1 for d in decays if d < 0.05 or d > 0.9999)
    return {
        "half_lives": half_lives,
        "dormant_head_count": int(dormant),
        "n_units": len(decays),
    }


def summarize_memory_timescales(
    *,
    endo_logits: Optional[Sequence[float]] = None,
    cort_mem_logits: Optional[Sequence[float]] = None,
    n_endo_heads: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Pure-stdlib summary separating head-level memory (`endo_gamma_e_logits`) from CortMem channels."""
    half_lives: List[float] = []
    found_attrs: List[str] = []
    metrics: Dict[str, Any] = {}

    dormant_heads: Optional[int] = None
    if endo_logits is not None and len(endo_logits) > 0:
        summary = summarize_timescale_logits(endo_logits, n_heads=n_endo_heads)
        if summary["half_lives"]:
            found_attrs.append("endo_gamma_e_logits")
            half_lives.extend(summary["half_lives"])
            dormant_heads = int(summary["dormant_head_count"])

    dormant_cort_mem_frac: Optional[float] = None
    if cort_mem_logits is not None and len(cort_mem_logits) > 0:
        summary = summarize_timescale_logits(cort_mem_logits, n_heads=None)
        if summary["half_lives"]:
            found_attrs.append("cort_mem_decay_logit")
            half_lives.extend(summary["half_lives"])
            n_units = int(summary["n_units"])
            dormant_cort_mem_frac = round(float(summary["dormant_head_count"]) / max(1, n_units), 6)

    if half_lives:
        metrics.update({
            "memory_half_life_min": _finite_or_none(min(half_lives)),
            "memory_half_life_median": _finite_or_none(float(statistics.median(half_lives))),
            "memory_half_life_max": _finite_or_none(max(half_lives)),
        })
    if dormant_heads is not None:
        metrics["dormant_memory_head_count"] = dormant_heads
    if dormant_cort_mem_frac is not None:
        metrics["dormant_cort_mem_frac"] = dormant_cort_mem_frac
    return metrics, found_attrs


def detect_dead_write_heads(
    weight_rows: Sequence[Sequence[float]],
    bias: Optional[Sequence[float]] = None,
) -> List[int]:
    """Pure-stdlib per-head dead write-gate detector for 2D `[n_heads, in_dim]` projections.

    Flags a head as dead if:
      - `bias` is provided for head `h`: its row weight RMS < `CLOSED_GATE_RMS_THRESHOLD`
        AND its bias < `CLOSED_GATE_BIAS_THRESHOLD` (permanently closed gate; zero-init
        open gates with e.g. `bias == 0.0` where `sigmoid(0) == 0.5` are NOT flagged), OR
      - `bias is None`: its row weight RMS < `DORMANT_RMS_THRESHOLD` (zero / identically-dormant weights).
    """
    dead: List[int] = []
    for h, row in enumerate(weight_rows):
        if not row:
            continue
        vals = [float(v) for v in row]
        if not all(math.isfinite(v) for v in vals):
            continue
        rms = math.sqrt(sum(v * v for v in vals) / len(vals))
        if bias is not None and h < len(bias):
            bval = float(bias[h])
            if math.isfinite(bval) and rms < CLOSED_GATE_RMS_THRESHOLD and bval < CLOSED_GATE_BIAS_THRESHOLD:
                dead.append(h)
        elif bias is None:
            if rms < DORMANT_RMS_THRESHOLD:
                dead.append(h)
    return dead


def summarize_dead_memory_heads(
    per_gate_dead: Sequence[Tuple[str, Sequence[int]]],
) -> Tuple[int, List[str]]:
    """Deduplicate dead logical memory head indices across multiple gate projections."""
    unique_head_ids: set[int] = set()
    details: List[str] = []
    for attr, head_idxs in per_gate_dead:
        for h in head_idxs:
            hi = int(h)
            unique_head_ids.add(hi)
            details.append(f"{attr}:head_{hi}")
    return len(unique_head_ids), details


def _read_scalar_rows(rows: Sequence[Sequence[Any]]) -> List[List[float]]:
    """Read only reduced scalars once per device, restoring the original row order."""
    import torch

    by_device: Dict[Any, List[int]] = {}
    for i, row in enumerate(rows):
        by_device.setdefault(row[0].device, []).append(i)
    result = [[] for _ in rows]
    for indices in by_device.values():
        values = iter(torch.stack([v for i in indices for v in rows[i]]).tolist())
        for i in indices:
            result[i] = [next(values) for _ in rows[i]]
    return result


def audit_parameters(model: Any) -> Tuple[Dict[str, Any], List[str], Dict[str, Any]]:
    """Section A: Architecture-agnostic parameter dormancy & gain/bias saturation audit."""
    import torch
    names: List[str] = []
    rows = []
    dormant_params: List[Tuple[str, float]] = []
    nonfinite_params: List[str] = []
    max_abs_gain: Optional[float] = None
    max_gain_name: Optional[str] = None
    max_abs_bias: Optional[float] = None

    with torch.no_grad():
        for name, param in model.named_parameters():
            if not param.is_floating_point() or param.numel() == 0:
                continue
            names.append(name)
            t = param.detach().float()
            row = [torch.isfinite(t).all(), torch.sqrt(torch.mean(t * t))]
            low = name.lower()
            if "gain" in low or "bias" in low:
                row.append(t.abs().max())
            rows.append(row)

    total_tensors = len(names)
    for name, (finite, rms, *peak) in zip(names, _read_scalar_rows(rows), strict=True):
        if not finite:
            nonfinite_params.append(name)
            continue
        if math.isfinite(rms) and rms < DORMANT_RMS_THRESHOLD:
            dormant_params.append((name, rms))
        low = name.lower()
        if "gain" in low and (max_abs_gain is None or peak[0] > max_abs_gain):
            max_abs_gain = peak[0]
            max_gain_name = name
        if "bias" in low and (max_abs_bias is None or peak[0] > max_abs_bias):
            max_abs_bias = peak[0]

    dormant_count = len(dormant_params)
    dormant_frac = float(dormant_count / max(1, total_tensors))
    nonfinite_count = len(nonfinite_params)

    metrics: Dict[str, Any] = {
        "total_param_tensors": total_tensors,
        "dormant_param_count": dormant_count,
        "dormant_param_frac": round(dormant_frac, 6),
        "nonfinite_param_count": nonfinite_count,
        "max_abs_gain": _finite_or_none(max_abs_gain),
        "max_abs_bias": _finite_or_none(max_abs_bias),
    }

    alerts: List[str] = []
    if nonfinite_count > 0:
        alerts.append(f"non-finite parameter tensors detected ({nonfinite_count})")
    if max_abs_gain is not None and max_abs_gain > SATURATED_GAIN_THRESHOLD:
        alerts.append(
            f"saturated gain parameter: max_abs_gain={max_abs_gain:.3f} > "
            f"{SATURATED_GAIN_THRESHOLD:.1f} ({max_gain_name})"
        )
    if dormant_frac > 0.05:
        alerts.append(
            f"high dormant parameter fraction: {dormant_count}/{total_tensors} "
            f"({dormant_frac:.3f})"
        )

    dormant_params.sort(key=lambda item: item[1])
    details = {
        "dormant_params": [n for n, _ in dormant_params[:10]],
        "nonfinite_params": nonfinite_params[:10],
        "max_gain_param": max_gain_name,
    }
    return metrics, alerts, details


def audit_gradient_liveness(
    model: Any,
    vocab_size: int,
    device: Any,
    seq_len: int = DEFAULT_GRAD_SEQ_LEN,
    max_seq_len: int = 0,
) -> Tuple[Dict[str, Any], List[str], Dict[str, Any]]:
    """Section B: Gate-9-style read-only single-step gradient liveness scan."""
    import torch
    import torch.nn.functional as F

    try:
        from experiments.monitor.probes.common import forward_logits
    except ImportError:
        from probes.common import forward_logits  # type: ignore[no-redef]

    eff_len = max(2, int(seq_len))
    if max_seq_len >= 2:
        eff_len = min(eff_len, int(max_seq_len))
    eff_vocab = max(2, int(vocab_size))
    offset = 32 if eff_vocab > 64 else 0

    was_training = model.training

    alive_count = 0
    skipped_nontext_params = 0
    dead_params: List[str] = []
    nonfinite_grads: List[str] = []
    max_grad_norm = 0.0
    has_memory_gates = False
    per_gate_dead_grads: List[Tuple[str, List[int]]] = []

    try:
        model.eval()
        model.zero_grad(set_to_none=True)

        span = max(1, eff_vocab - offset)
        idx = (torch.arange(eff_len, device=device, dtype=torch.long) % span) + offset
        idx = idx.unsqueeze(0)

        with torch.enable_grad():
            logits = forward_logits(model, idx)
            loss = F.cross_entropy(
                logits[:, :-1, :].float().reshape(-1, logits.size(-1)),
                idx[:, 1:].reshape(-1),
            )
            loss.backward()

        grad_slots = []
        grad_rows = []
        for name, p in model.named_parameters():
            if not p.requires_grad or not p.is_floating_point() or p.numel() == 0:
                continue
            if name.startswith(_NONTEXT_PARAM_PREFIXES):
                skipped_nontext_params += 1
                continue
            g = p.grad
            grad_slots.append((name, g is not None))
            if g is not None:
                gf = g.detach().float()
                grad_rows.append((torch.isfinite(gf).all(), gf.norm(), gf.abs().max()))

        total_params = len(grad_slots)
        grad_stats = iter(_read_scalar_rows(grad_rows))
        for name, has_grad in grad_slots:
            if not has_grad:
                dead_params.append(name)
                continue
            finite, gnorm, peak = next(grad_stats)
            if not finite:
                nonfinite_grads.append(name)
                continue
            if math.isfinite(gnorm) and gnorm > max_grad_norm:
                max_grad_norm = gnorm
            if peak > 0.0:
                alive_count += 1
            else:
                dead_params.append(name)

        # Per-head gradient liveness check on exposed memory write-gate projections (duck-typed).
        gate_masks: Dict[Any, List[Tuple[str, Any]]] = {}
        dead_by_gate: Dict[str, List[int]] = {}
        for attr in _MEMORY_GATE_ATTRS:
            proj = getattr(model, attr, None)
            if proj is None:
                continue
            weight = getattr(proj, "weight", proj if isinstance(proj, torch.Tensor) else None)
            if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.shape[0] == 0:
                continue
            if not weight.requires_grad:
                continue
            has_memory_gates = True
            wg = weight.grad
            if wg is None:
                dead_by_gate[attr] = list(range(int(weight.shape[0])))
                continue
            wgf = wg.detach().float()
            row_max = wgf.abs().amax(dim=1)
            row_finite = torch.isfinite(wgf).all(dim=1)
            gate_masks.setdefault(wgf.device, []).append((attr, row_finite & (row_max <= 0.0)))
        for masks in gate_masks.values():
            flags = torch.cat([mask for _, mask in masks]).tolist()
            offset = 0
            for attr, mask in masks:
                end = offset + mask.numel()
                dead_by_gate[attr] = [h for h, dead in enumerate(flags[offset:end]) if dead]
                offset = end
        for attr in _MEMORY_GATE_ATTRS:
            if dead_by_gate.get(attr):
                per_gate_dead_grads.append((attr, dead_by_gate[attr]))
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)

    dead_count = len(dead_params)
    nonfinite_count = len(nonfinite_grads)
    alive_frac = float(alive_count / max(1, total_params))
    dead_mem_grad_count, dead_memory_grad_heads = summarize_dead_memory_heads(per_gate_dead_grads)

    metrics: Dict[str, Any] = {
        "alive_grad_param_frac": round(alive_frac, 6),
        "dead_grad_param_count": dead_count,
        "max_grad_norm": _finite_or_none(max_grad_norm),
        "nonfinite_grad_count": nonfinite_count,
    }
    if has_memory_gates:
        metrics["dead_memory_grad_head_count"] = dead_mem_grad_count

    alerts: List[str] = []
    if nonfinite_count > 0:
        alerts.append(f"non-finite gradients detected ({nonfinite_count} tensors)")
    dead_threshold = max(2, int(0.05 * total_params))
    if dead_count > dead_threshold or (total_params > 0 and alive_frac < 0.90):
        alerts.append(
            f"dead gradient tensors detected ({dead_count}/{total_params}, "
            f"alive_frac={alive_frac:.3f})"
        )
    if has_memory_gates and dead_mem_grad_count > 0:
        alerts.append(
            f"dead memory gate gradient heads detected ({dead_mem_grad_count}: "
            f"{', '.join(dead_memory_grad_heads[:6])})"
        )

    details: Dict[str, Any] = {
        "dead_grad_params": dead_params[:10],
        "nonfinite_grad_params": nonfinite_grads[:10],
        "skipped_nontext_params": skipped_nontext_params,
    }
    if has_memory_gates:
        details["dead_memory_grad_heads"] = dead_memory_grad_heads[:16]
    return metrics, alerts, details


def _build_synthetic_trial(
    entity: str,
    code: str,
    gap: int,
    codec: Optional[Any],
    vocab_size: int,
    trial_idx: int,
) -> Tuple[List[int], List[int]]:
    if codec is not None and codec.ready:
        fact_ids = codec.encode(f"Record: {entity} code is {code}.")
        query_ids = codec.encode(f" Question: {entity} code is")
        target_ids = codec.encode(f" {code}")
        filler_unit = codec.encode(_SYNTHETIC_FILLER)
        if fact_ids and query_ids and target_ids and filler_unit:
            filler: List[int] = []
            while len(filler) < gap:
                filler.extend(filler_unit)
            return fact_ids + filler[:gap] + query_ids, target_ids

    # Pure token-ID synthetic fallback when no tokenizer is attached.
    eff_vocab = max(64, int(vocab_size))
    base = 32 if eff_vocab > 64 else 4
    span = max(16, eff_vocab - base)
    key_tok = base + ((trial_idx * 7 + 1) % span)
    val_tok = base + ((trial_idx * 7 + 3) % span)
    filler = [base + ((trial_idx * 13 + i + 5) % span) for i in range(gap)]
    return [key_tok, val_tok] + filler + [key_tok], [val_tok]


def audit_memory_retention(
    model: Any,
    codec: Optional[Any],
    vocab_size: int,
    device: Any,
    gaps: Sequence[int] = DEFAULT_GAPS,
    max_seq_len: int = 0,
) -> Tuple[Dict[str, Any], List[str]]:
    """Section C1: Isolated synthetic single-entity retention probe across token gaps."""
    import torch
    import torch.nn.functional as F

    try:
        from experiments.monitor.probes.common import forward_logits
    except ImportError:
        from probes.common import forward_logits  # type: ignore[no-redef]

    metrics: Dict[str, Any] = {}
    alerts: List[str] = []

    with torch.inference_mode():
        for gap in gaps:
            accs: List[float] = []
            lps: List[float] = []
            for trial_idx, (entity, code) in enumerate(_SYNTHETIC_ENTITIES):
                prompt_ids, target_ids = _build_synthetic_trial(
                    entity=entity,
                    code=code,
                    gap=int(gap),
                    codec=codec,
                    vocab_size=vocab_size,
                    trial_idx=trial_idx,
                )
                seq_ids = prompt_ids + target_ids
                if len(seq_ids) < 2 or not target_ids:
                    continue
                if max_seq_len > 0 and len(seq_ids) > max_seq_len:
                    continue
                inp = torch.tensor(seq_ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
                logits = forward_logits(model, inp)
                k = len(target_ids)
                cont_logits = logits[0, -k:, :].float()
                log_probs = F.log_softmax(cont_logits, dim=-1)
                tgt = torch.tensor(target_ids, dtype=torch.long, device=device)
                tok_lps = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                preds = cont_logits.argmax(dim=-1)
                exact = float(bool((preds == tgt).all().item()))
                mean_lp = float(tok_lps.mean().item())
                if math.isfinite(mean_lp):
                    accs.append(exact)
                    lps.append(mean_lp)

            if accs:
                metrics[f"retention_acc_gap_{gap}"] = round(sum(accs) / len(accs), 6)
                metrics[f"retention_logprob_gap_{gap}"] = round(sum(lps) / len(lps), 6)
            else:
                metrics[f"retention_acc_gap_{gap}"] = None
                metrics[f"retention_logprob_gap_{gap}"] = None

    return metrics, alerts


def audit_memory_timescales(model: Any) -> Tuple[Dict[str, Any], List[str], Dict[str, Any]]:
    """Section C2: Duck-typed memory timescale half-life & write-gate head audit (omitted if absent)."""
    import torch

    endo_vals: Optional[List[float]] = None
    cort_vals: Optional[List[float]] = None
    inspected_gates: List[str] = []
    per_gate_dead_writes: List[Tuple[str, List[int]]] = []

    raw_n_heads = getattr(model, "n_endo_heads", None)
    n_endo_heads = (
        int(raw_n_heads)
        if isinstance(raw_n_heads, int) and not isinstance(raw_n_heads, bool) and raw_n_heads > 0
        else None
    )

    with torch.no_grad():
        endo_tensor = getattr(model, "endo_gamma_e_logits", None)
        if isinstance(endo_tensor, torch.Tensor) and endo_tensor.numel() > 0:
            endo_vals = endo_tensor.detach().float().reshape(-1).tolist()
        cort_tensor = getattr(model, "cort_mem_decay_logit", None)
        if isinstance(cort_tensor, torch.Tensor) and cort_tensor.numel() > 0:
            cort_vals = cort_tensor.detach().float().reshape(-1).tolist()

        for attr in _MEMORY_GATE_ATTRS:
            proj = getattr(model, attr, None)
            if proj is None:
                continue
            weight = getattr(proj, "weight", proj if isinstance(proj, torch.Tensor) else None)
            if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.shape[0] == 0 or weight.shape[1] == 0:
                continue
            inspected_gates.append(attr)
            bias_tensor = getattr(proj, "bias", None)
            bias_list: Optional[List[float]] = None
            if isinstance(bias_tensor, torch.Tensor) and bias_tensor.ndim == 1 and bias_tensor.shape[0] == weight.shape[0]:
                bias_list = bias_tensor.detach().float().tolist()
            dead_idxs = detect_dead_write_heads(weight.detach().float().tolist(), bias=bias_list)
            if dead_idxs:
                per_gate_dead_writes.append((attr, dead_idxs))

    dead_write_head_count, dead_write_heads = summarize_dead_memory_heads(per_gate_dead_writes)
    metrics, found_attrs = summarize_memory_timescales(
        endo_logits=endo_vals,
        cort_mem_logits=cort_vals,
        n_endo_heads=n_endo_heads,
    )
    alerts: List[str] = []
    if inspected_gates:
        metrics["dead_memory_write_head_count"] = dead_write_head_count
        if dead_write_head_count > 0:
            alerts.append(
                f"dead memory write heads detected ({dead_write_head_count}: "
                f"{', '.join(dead_write_heads[:6])})"
            )

    details: Dict[str, Any] = {
        "timescale_tensors": found_attrs,
        "memory_gate_projections": inspected_gates,
    }
    if inspected_gates:
        details["dead_memory_write_heads"] = dead_write_heads[:16]
    return metrics, alerts, details


def run_organ_health(
    *,
    ckpt: Path,
    output: Path,
    draft: Path,
    tokenizer: Path,
    device: str,
    tasks: str = "",
    gaps: Sequence[int] = DEFAULT_GAPS,
    grad_seq_len: int = DEFAULT_GRAD_SEQ_LEN,
) -> Dict[str, Any]:
    """Run full read-only organ health & memory retention audit and return a schema v1 report."""
    del output, draft, tasks  # handled by evaluate.py staging
    import torch

    try:
        from experiments.monitor.probes.common import load_checkpoint_model
    except ImportError:
        from probes.common import load_checkpoint_model  # type: ignore[no-redef]

    model, codec, meta = load_checkpoint_model(ckpt, tokenizer, device)
    first_param = next(model.parameters(), None)
    torch_device = first_param.device if first_param is not None else torch.device(
        "cuda:0" if str(device).strip().lower() == "auto" and torch.cuda.is_available() else (
            "cpu" if str(device).strip().lower() == "auto" else device
        )
    )
    vocab_size = int(meta.get("vocab_size") or 256)
    max_seq_len = int(meta.get("max_seq_len") or 0)

    param_metrics, param_alerts, param_details = audit_parameters(model)
    grad_metrics, grad_alerts, grad_details = audit_gradient_liveness(
        model,
        vocab_size=vocab_size,
        device=torch_device,
        seq_len=grad_seq_len,
        max_seq_len=max_seq_len,
    )
    ret_metrics, ret_alerts = audit_memory_retention(
        model,
        codec=codec,
        vocab_size=vocab_size,
        device=torch_device,
        gaps=gaps,
        max_seq_len=max_seq_len,
    )
    ts_metrics, ts_alerts, ts_details = audit_memory_timescales(model)

    metrics: Dict[str, Any] = {}
    metrics.update(param_metrics)
    metrics.update(grad_metrics)
    metrics.update(ret_metrics)
    metrics.update(ts_metrics)

    alerts = param_alerts + grad_alerts + ret_alerts + ts_alerts
    details: Dict[str, Any] = {}
    details.update(param_details)
    details.update(grad_details)
    details.update(ts_details)

    report_meta: Dict[str, Any] = {
        "step": int(meta["step"]),
        "n_params": int(meta["n_params"]),
        "arch": str(meta.get("arch", "unknown")),
        "ckpt_path": str(ckpt),
        "contract": {
            "suite": schema.PROBE_SUITES["organ_health"],
            "gaps": [int(g) for g in gaps],
            "grad_seq_len": int(grad_seq_len),
        },
    }
    if meta.get("cum_tokens") is not None:
        report_meta["cum_tokens"] = int(meta["cum_tokens"])
    if meta.get("milestone_tokens") is not None:
        report_meta["milestone_tokens"] = int(meta["milestone_tokens"])

    report = {
        "schema_version": schema.SCHEMA_VERSION,
        "probe": "organ_health",
        "meta": report_meta,
        "metrics": metrics,
        "alerts": alerts,
        "details": details,
    }
    schema.validate_probe_report(report)
    return report
