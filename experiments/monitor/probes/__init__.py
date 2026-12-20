"""Pure-stdlib plugin registry for read-only evaluation probes (lazy-imported)."""
import importlib
from typing import Callable, Dict, List, Tuple

ProbeRunner = Callable[..., object]

_REGISTRY: Dict[str, ProbeRunner] = {}
_LAZY_PROBES: Dict[str, Tuple[str, str]] = {
    "binding": (".binding", "run_binding"),
    "elasticity": (".elasticity", "run_elasticity"),
    "lm_eval": (".lm_eval", "run_lm_eval"),
    "organ_health": (".organ_health", "run_organ_health"),
}


def register_probe(name: str, runner: ProbeRunner) -> None:
    """Register a probe runner callable under `name`."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("probe name must be a non-empty string")
    if not callable(runner):
        raise TypeError(f"probe runner for {name!r} must be callable")
    _REGISTRY[name] = runner


def get_probe(name: str) -> ProbeRunner:
    """Return the probe runner callable for `name`, lazy-importing built-ins on demand."""
    if name in _REGISTRY:
        return _REGISTRY[name]
    if name in _LAZY_PROBES:
        rel_mod, attr = _LAZY_PROBES[name]
        mod = importlib.import_module(rel_mod, __package__)
        return getattr(mod, attr)
    raise KeyError(f"unknown probe: {name!r} (available: {available_probes()})")


def available_probes() -> List[str]:
    """Return sorted list of all registered and built-in probe names."""
    return sorted(set(_REGISTRY) | set(_LAZY_PROBES))
