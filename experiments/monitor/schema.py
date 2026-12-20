"""Pure-stdlib schema validation and atomic JSON utilities for Weave monitor probes."""
import json
import math
from pathlib import Path
from typing import Any, Dict

SCHEMA_VERSION = 1
PROBE_SUITES = {"binding": "r172_synthetic_v2", "elasticity": "elasticity_icl_v2", "organ_health": "organ_health_v2"}


def checkpoint_stamp(path: Path) -> list:
    """The trainer atomically replaces a milestone on rewrite."""
    stat = path.stat()
    return [stat.st_mtime_ns, stat.st_size, stat.st_ino]


def checkpoint_in_run(stamp, output: Path, since_ns=None) -> bool:
    if not since_ns:
        # Untagged external logs have only the launcher's latest resume marker.
        marker = output / (".run_start" if since_ns is None else ".resume_start")
        if not marker.is_file():
            return True
        since_ns = marker.stat().st_mtime_ns
    return bool(stamp and stamp[0] > since_ns)


def report_is_current(meta: dict, report: Path, since_ns=None) -> bool:
    if not checkpoint_in_run(meta.get("ckpt_stamp"), report.parent, since_ns):
        return False
    # Archived reports and remote observers may have no local checkpoint.
    path = meta.get("ckpt_path")
    if not path or not Path(path).is_file():
        return True
    stamp = checkpoint_stamp(Path(path))
    if "ckpt_stamp" in meta:
        return meta["ckpt_stamp"] == stamp
    return stamp[0] <= report.stat().st_mtime_ns


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _assert_finite_tree(value: Any, path: str) -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float at {path}: {value!r}")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            _assert_finite_tree(v, f"{path}.{k}")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _assert_finite_tree(item, f"{path}[{idx}]")


def atomic_write_json(path: Path, payload: dict) -> None:
    """Atomically write a JSON dict via `.tmp` + `.replace()` with NaN/Inf forbidden."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(serialized, encoding="utf-8")
    tmp.replace(target)


def validate_probe_report(data: dict) -> None:
    """Validate a unified probe report against SCHEMA_VERSION."""
    if not isinstance(data, dict):
        raise ValueError("probe report must be a JSON object")

    version = data.get("schema_version")
    if not _is_int(version) or version != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {version!r} (expected {SCHEMA_VERSION})")

    probe = data.get("probe")
    if not isinstance(probe, str) or not probe.strip():
        raise ValueError("probe report requires non-empty string field 'probe'")

    meta = data.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("probe report requires dict field 'meta'")

    step = meta.get("step")
    if not _is_int(step) or step < 0:
        raise ValueError(f"meta.step must be a non-negative integer, got {step!r}")

    n_params = meta.get("n_params")
    if not _is_int(n_params) or n_params <= 0:
        raise ValueError(f"meta.n_params must be a positive integer, got {n_params!r}")
    _assert_finite_tree(meta, "meta")

    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("probe report requires dict field 'metrics'")
    for key, value in metrics.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"metric key must be a non-empty string, got {key!r}")
        if value is None:
            continue
        if not _is_real_number(value) or not math.isfinite(float(value)):
            raise ValueError(f"metric {key!r} must be a finite number or null, got {value!r}")

    alerts = data.get("alerts")
    if not isinstance(alerts, list) or not all(isinstance(a, str) for a in alerts):
        raise ValueError("probe report requires list[str] field 'alerts'")


def extract_scalar_metrics(metrics: dict) -> Dict[str, float]:
    """Return finite numeric scalar metrics from a probe metrics dict."""
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be a dict")
    scalars: Dict[str, float] = {}
    for key, value in metrics.items():
        if value is None:
            continue
        if not _is_real_number(value):
            continue
        fval = float(value)
        if math.isfinite(fval):
            scalars[key] = fval
    return scalars
