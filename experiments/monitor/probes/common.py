"""Shared checkpoint, tokenizer, and forward helpers for torch-based monitor probes.

Lazy-imported only by probes that require PyTorch. Never imported by `watch.py`,
`schema.py`, or `probes/__init__.py`.
"""
from __future__ import annotations

import dataclasses
import inspect
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_MILESTONE_STEP_RE = re.compile(r"ckpt_milestone_(\d+)")
_BYTE_VOCAB_SIZE = 288
_BYTE_OFFSET = 32


class ProbeCodec:
    """Minimal read-only text codec compatible with Weave BPE and byte checkpoints."""

    def __init__(
        self,
        vocab_size: int,
        tokenizer_dir: Optional[Path] = None,
        ckpt_path: Optional[Path] = None,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.is_byte_mode = self.vocab_size == _BYTE_VOCAB_SIZE
        self.tok = None
        self.tokenizer_path: Optional[Path] = None

        if not self.is_byte_mode:
            tp = self._resolve_tokenizer_path(tokenizer_dir=tokenizer_dir, ckpt_path=ckpt_path)
            if tp is not None and tp.is_file():
                from tokenizers import Tokenizer

                self.tok = Tokenizer.from_file(str(tp))
                self.tokenizer_path = tp

    def _resolve_tokenizer_path(
        self,
        tokenizer_dir: Optional[Path],
        ckpt_path: Optional[Path],
    ) -> Optional[Path]:
        cands: List[Path] = []
        if tokenizer_dir is not None:
            td = Path(tokenizer_dir)
            if td.is_file():
                cands.append(td)
            else:
                cands.extend([
                    td / "tokenizer.json",
                    td / "tokenizer" / "tokenizer.json",
                    td / f"tokenizer_bilingual_v{self.vocab_size}" / "tokenizer.json",
                ])
        if ckpt_path is not None:
            cp = Path(ckpt_path)
            cands.extend([
                cp.parent / "tokenizer.json",
                cp.parent / "tokenizer" / "tokenizer.json",
            ])
        cands.extend([
            Path("/data/pyramid_v1_bpe/tokenizer/tokenizer.json"),
            ROOT / "data_assets" / "tokenizers" / f"tokenizer_bilingual_v{self.vocab_size}" / "tokenizer.json",
            ROOT / "data_assets" / "tokenizers" / "tokenizer_bilingual_v24576" / "tokenizer.json",
            ROOT / "data_world" / f"tokenizer_bilingual_v{self.vocab_size}" / "tokenizer.json",
            ROOT / "data_world" / "tokenizer_bilingual_v24576" / "tokenizer.json",
        ])
        for p in cands:
            if p.is_file():
                return p
        return None

    @property
    def ready(self) -> bool:
        return self.is_byte_mode or self.tok is not None

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        if self.is_byte_mode:
            return [_BYTE_OFFSET + b for b in text.encode("utf-8")]
        if self.tok is None:
            raise RuntimeError("BPE tokenizer not loaded")
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return [int(i) for i in ids if 0 <= int(i) < self.vocab_size]


def _resolve_device(device: str) -> torch.device:
    if str(device).strip().lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _strip_state_dict_prefixes(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {}
    prefixes = ("_orig_mod.", "module.")
    for k, v in state_dict.items():
        nk = k
        while True:
            for prefix in prefixes:
                if nk.startswith(prefix):
                    nk = nk[len(prefix):]
                    break
            else:
                break
        cleaned[nk] = v
    return cleaned


def _infer_step(ckpt: Dict[str, Any], ckpt_path: Path) -> int:
    meta_d = ckpt.get("meta") if isinstance(ckpt.get("meta"), dict) else {}
    raw_step = ckpt.get("step", meta_d.get("step"))
    if raw_step is not None:
        return int(raw_step)
    m = _MILESTONE_STEP_RE.search(ckpt_path.stem)
    if m:
        return int(m.group(1))
    return 0


def load_checkpoint_model(
    ckpt_path: Path,
    tokenizer_dir: Optional[Path],
    device: str,
) -> Tuple[torch.nn.Module, ProbeCodec, Dict[str, Any]]:
    """Load a Weave checkpoint into strict read-only `eval()` mode with deterministic seeds."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    torch_device = _resolve_device(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Checkpoint {ckpt_path} must be a dict")

    state_dict = ckpt.get("model_state_dict") or ckpt.get("model")
    raw_cfg = ckpt.get("config") or ckpt.get("weave_config")
    if state_dict is None or raw_cfg is None:
        raise ValueError(
            f"Checkpoint {ckpt_path} must contain config/weave_config and model_state_dict/model"
        )

    from weave.cortex import WeaveCortex, WeaveCortexConfig

    cfg_d = dataclasses.asdict(raw_cfg) if dataclasses.is_dataclass(raw_cfg) else dict(raw_cfg)
    valid_fields = set(WeaveCortexConfig.__dataclass_fields__.keys())
    kw = {k: v for k, v in cfg_d.items() if k in valid_fields}
    model = WeaveCortex(WeaveCortexConfig(**kw))
    clean_sd = _strip_state_dict_prefixes(state_dict)
    # A compatibility hook may initialize absent parameters. Never score those as learned.
    missing_trainable = [k for k, p in model.named_parameters() if p.requires_grad and k not in clean_sd]
    incompat = model.load_state_dict(clean_sd, strict=False)
    model_keys = set(model.state_dict().keys())
    param_keys = {name for name, _ in model.named_parameters()}
    matched_params = param_keys & set(clean_sd.keys())
    if (
        missing_trainable
        or len(incompat.missing_keys) > len(model_keys) / 2.0
        or (len(incompat.missing_keys) > 0 and len(matched_params) == 0)
    ):
        raise ValueError(
            f"Checkpoint {ckpt_path} failed to match model weights: "
            f"missing_trainable={missing_trainable[:5]}, "
            f"missing={len(incompat.missing_keys)}/{len(model_keys)} "
            f"(sample={incompat.missing_keys[:5]}), "
            f"unexpected={len(incompat.unexpected_keys)} "
            f"(sample={incompat.unexpected_keys[:5]})"
        )
    model = model.to(torch_device)
    model.eval()

    vocab_size = int(getattr(model.cfg, "vocab_size", cfg_d.get("vocab_size", 0)))
    max_seq_len = int(getattr(model.cfg, "max_seq_len", cfg_d.get("max_seq_len", 0)))
    codec = ProbeCodec(vocab_size=vocab_size, tokenizer_dir=tokenizer_dir, ckpt_path=ckpt_path)

    meta_d = ckpt.get("meta") if isinstance(ckpt.get("meta"), dict) else {}
    cum_tokens = ckpt.get("cum_tokens", meta_d.get("cum_tokens"))
    milestone_tokens = ckpt.get("milestone_tokens", meta_d.get("milestone_tokens"))
    meta: Dict[str, Any] = {
        "step": _infer_step(ckpt, ckpt_path),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "vocab_size": vocab_size,
        "max_seq_len": max_seq_len,
        "arch": type(model).__name__,
        "ckpt_path": str(ckpt_path),
    }
    if cum_tokens is not None:
        meta["cum_tokens"] = int(cum_tokens)
    if milestone_tokens is not None:
        meta["milestone_tokens"] = int(milestone_tokens)

    return model, codec, meta


def forward_logits(
    model: torch.nn.Module,
    idx: torch.Tensor,
    forced_max_ticks: Optional[int] = None,
) -> torch.Tensor:
    """Architecture-agnostic forward call returning `[B, L, V]` logits tensor."""
    params = inspect.signature(model.forward).parameters
    kwargs: Dict[str, Any] = {}
    if "targets" in params:
        kwargs["targets"] = None
    if "use_turbo" in params:
        kwargs["use_turbo"] = False
    if "init_state" in params:
        kwargs["init_state"] = None
    if forced_max_ticks is not None and "forced_max_ticks" in params:
        kwargs["forced_max_ticks"] = int(forced_max_ticks)
    out = model(idx, **kwargs)
    if isinstance(out, tuple):
        return out[0]
    return out


def candidate_logprob_batches(
    model: torch.nn.Module,
    pairs: Sequence[Tuple[List[int], List[int]]],
    device: torch.device,
    forced_max_ticks: Optional[int] = None,
) -> Iterator[Tuple[List[int], torch.Tensor]]:
    """Yield original indices and FP32 per-token log probabilities without padding."""
    budget = int(os.getenv("WEAVE_MONITOR_BATCH_TOKENS", "256"))
    if budget < 1:
        raise ValueError("WEAVE_MONITOR_BATCH_TOKENS must be >= 1")
    groups: Dict[Tuple[int, int], List[int]] = {}
    for i, (prompt, candidate) in enumerate(pairs):
        groups.setdefault((len(prompt) + len(candidate), len(candidate)), []).append(i)

    for (length, k), indices in groups.items():
        batch_size = max(1, min(16, budget // length))
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            seq = torch.tensor([pairs[i][0] + pairs[i][1] for i in batch], dtype=torch.long, device=device)
            with torch.no_grad():
                logits = forward_logits(model, seq[:, :-1].contiguous(), forced_max_ticks=forced_max_ticks)
                log_probs = torch.log_softmax(logits[:, -k:, :].float(), dim=-1)
                token_lps = log_probs.gather(-1, seq[:, -k:].unsqueeze(-1)).squeeze(-1)
                del logits, log_probs
            yield batch, token_lps
