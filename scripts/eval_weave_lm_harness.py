#!/usr/bin/env python3
r"""`scripts/eval_weave_lm_harness.py` — **Read-Only `lm-evaluation-harness` Base & `5F` Evaluator for WeaveCortex**.

Wraps any `WeaveCortex` checkpoint (`V=24,576` BPE or `V=288` Native UTF-8 Byte) in the standard
`lm_eval.api.model.LM` interface with strict mathematical and constitutional guarantees:
  - Read-only `model.eval()` + `torch.inference_mode()` (zero parameter/homeostasis mutation);
  - Zero cross-sample state leakage (every sample starts from fresh `S=0`, independent causal forward);
  - Exact `(context, continuation)` tokenization with `--chat-template {none,weave_5f,auto}`:
      * `none` (default): 100% bit-identical legacy base-model evaluation;
      * `weave_5f`: wraps prompt context in `[ID_USER(2)] <context> [ID_ASSISTANT(3)]` token boundaries
        while scoring/generating ONLY the assistant continuation (stopping cleanly on `ID_EOS(0)` / `ID_USER(2)`
        as well as task `until` strings);
      * `auto`: inspects checkpoint `"phase"` in `{"5f_sft", "5f_rlvr"}` to select `weave_5f` vs `none`;
  - First-class **`GPQA Diamond`** support (`--include-gpqa-diamond` or task alias `gpqa_diamond` /
    `gpqa_diamond_zeroshot`), forwarding authenticated `HF_TOKEN` when present and handling gated-repo
    access errors transparently and honestly without ever bypassing access controls;
  - Sliding-window `loglikelihood_rolling()` (for `wikitext`, `pg19`, etc.) and O(1) `forward_step()`
    `generate_until()` support;
  - Clean fallback when `lm-eval` is not installed locally (enables standalone `--smoke-test` verification
    and prints clear installation instructions for full harness runs).

Default 6-benchmark zero-shot suite (`num_fewshot=0`):
  `lambada_openai,piqa,hellaswag,arc_easy,winogrande,sciq`

Examples:
  # Full 6-benchmark 184M-BPE base evaluation on GPU:
  python3 scripts/eval_weave_lm_harness.py \
      --ckpt checkpoints/weave_184m_bpe/ckpt_final.pt \
      --tokenizer-dir data_world/tokenizer_bilingual_v24576 \
      --batch-size 8 --device cuda --dtype bf16 \
      --out-json results/weave_184m_bpe_lm_harness.json

  # 5F post-trained evaluation with weave_5f chat template + GPQA Diamond:
  python3 scripts/eval_weave_lm_harness.py \
      --ckpt checkpoints/weave_184m_bpe_v2_5f/ckpt_5f_rlvr.pt \
      --chat-template auto --include-gpqa-diamond \
      --batch-size 8 --device cuda --dtype bf16 \
      --out-json results/weave_184m_bpe_v2_5f_lm_harness.json

  # Built-in zero-mock CPU smoke test (no checkpoint or lm-eval required):
  python3 scripts/eval_weave_lm_harness.py --smoke-test --device cpu
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weave.cortex import WeaveCortex, WeaveCortexConfig  # noqa: E402
from weave.weave_byte_codec import (  # noqa: E402
    BYTE_OFFSET,
    SPECIAL_ID_TO_STR,
    VOCAB_SIZE_BYTE,
)

try:
    import lm_eval
    from lm_eval.api.model import LM as _LMEvalBase

    HAS_LM_EVAL = True
except ImportError:
    lm_eval = None  # type: ignore[assignment]
    HAS_LM_EVAL = False

    class _LMEvalBase:  # type: ignore[no-redef]
        """Minimal compatible fallback base when `lm-eval` is not installed."""

        def __init__(self) -> None:
            self._rank = 0
            self._world_size = 1
            self.cache_hook = None

        @property
        def rank(self) -> int:
            return self._rank

        @property
        def world_size(self) -> int:
            return self._world_size


ID_EOS = 0
ID_PAD = 1
ID_USER = 2
ID_ASSISTANT = 3

DEFAULT_TASKS = "lambada_openai,piqa,hellaswag,arc_easy,winogrande,sciq"
DEFAULT_TOKENIZER_DIR = "data_assets/tokenizers/tokenizer_bilingual_v24576"
CHAT_TEMPLATE_CHOICES = ("none", "weave_5f", "auto")
POSTTRAIN_5F_PHASES = frozenset({"5f_sft", "5f_rlvr"})
GPQA_TASK_ALIASES: Dict[str, str] = {
    "gpqa": "gpqa_diamond_zeroshot",
    "gpqa_diamond": "gpqa_diamond_zeroshot",
    "gpqa_main": "gpqa_main_zeroshot",
    "gpqa_extended": "gpqa_extended_zeroshot",
}


def ensure_hf_token_from_cache() -> bool:
    """Propagates standard HuggingFace authentication token into `HF_TOKEN` if cached locally.
    Never logs or prints token values; never bypasses access controls."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            os.environ["HF_TOKEN"] = val
            return True
    cache_tok_path = Path.home() / ".cache" / "huggingface" / "token"
    if cache_tok_path.is_file():
        val = cache_tok_path.read_text(encoding="utf-8", errors="ignore").strip()
        if val:
            os.environ["HF_TOKEN"] = val
            return True
    return False


def resolve_chat_template(chat_template_arg: str, ckpt_info: Optional[Dict[str, Any]] = None) -> str:
    mode = str(chat_template_arg or "none").strip().lower()
    if mode not in CHAT_TEMPLATE_CHOICES:
        raise ValueError(f"Unsupported --chat-template={chat_template_arg!r}; expected one of {CHAT_TEMPLATE_CHOICES}.")
    if mode == "auto":
        phase = str((ckpt_info or {}).get("phase") or "").strip().lower()
        return "weave_5f" if phase in POSTTRAIN_5F_PHASES else "none"
    return mode


def resolve_eval_tasks(tasks_raw: str, include_gpqa_diamond: bool = False) -> List[str]:
    resolved: List[str] = []
    for raw in str(tasks_raw).split(","):
        t = raw.strip()
        if not t:
            continue
        canon = GPQA_TASK_ALIASES.get(t.lower(), t)
        if canon not in resolved:
            resolved.append(canon)
    if include_gpqa_diamond and "gpqa_diamond_zeroshot" not in resolved:
        resolved.append("gpqa_diamond_zeroshot")
    return resolved


def _is_gpqa_task(task_name: str) -> bool:
    return str(task_name).strip().lower().startswith("gpqa")


def _is_gated_or_auth_error(exc: BaseException) -> bool:
    """Detects HuggingFace gated-repository / missing-credential errors honestly."""
    cur: Optional[BaseException] = exc
    seen: set[int] = set()
    auth_markers = (
        "gatedrepoerror",
        "gated dataset",
        "gated repo",
        "cannot access gated",
        "401 client error",
        "403 client error",
        "must be authenticated",
        "access to dataset idavidrein/gpqa is restricted",
    )
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        cls_low = type(cur).__name__.lower()
        msg_low = f"{cls_low}: {cur}".lower()
        if any(m in msg_low for m in auth_markers):
            return True
        if "idavidrein/gpqa" in msg_low and ("datasetnotfounderror" in msg_low or "authenticated" in msg_low):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


# ==============================================================================
# 1. Unified Codec & Checkpoint Loader (Consistent with `scripts/chat_weave_live.py`)
# ==============================================================================
class WeaveEvalCodec:
    """Thin codec wrapping `V=288` Native UTF-8 Byte Stream or BPE `tokenizer.json`."""

    def __init__(
        self,
        vocab_size: int,
        tokenizer_dir: Optional[Path] = None,
        ckpt_path: Optional[Path] = None,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.is_byte_mode = self.vocab_size == VOCAB_SIZE_BYTE
        self.tok = None
        self.tokenizer_path: Optional[Path] = None

        if not self.is_byte_mode:
            from tokenizers import Tokenizer

            tp = self._resolve_tokenizer_path(tokenizer_dir=tokenizer_dir, ckpt_path=ckpt_path)
            if tp is None or not tp.is_file():
                raise FileNotFoundError(
                    f"BPE model (V={self.vocab_size}) requires tokenizer.json; "
                    f"pass --tokenizer-dir <dir_or_json> (checked {tokenizer_dir})."
                )
            self.tok = Tokenizer.from_file(str(tp))
            tok_v = int(self.tok.get_vocab_size())
            if tok_v > self.vocab_size:
                raise ValueError(
                    f"Tokenizer vocab_size ({tok_v}) exceeds model vocab_size ({self.vocab_size})! "
                    f"Tokenizer path: {tp}"
                )
            self.tokenizer_path = tp

    def _resolve_tokenizer_path(
        self,
        tokenizer_dir: Optional[Path],
        ckpt_path: Optional[Path],
    ) -> Optional[Path]:
        cands: List[Path] = []
        if tokenizer_dir is not None:
            if tokenizer_dir.is_file():
                cands.append(tokenizer_dir)
            else:
                cands.extend(
                    [
                        tokenizer_dir / "tokenizer.json",
                        tokenizer_dir / "tokenizer" / "tokenizer.json",
                        tokenizer_dir / f"tokenizer_bilingual_v{self.vocab_size}" / "tokenizer.json",
                    ]
                )
        if ckpt_path is not None:
            cands.extend(
                [
                    ckpt_path.parent / "tokenizer.json",
                    ckpt_path.parent / "tokenizer" / "tokenizer.json",
                ]
            )
        cands.extend(
            [
                Path("/data/pyramid_v1_bpe/tokenizer/tokenizer.json"),
                ROOT / "data_assets" / "tokenizers" / f"tokenizer_bilingual_v{self.vocab_size}" / "tokenizer.json",
                ROOT / "data_assets" / "tokenizers" / "tokenizer_bilingual_v24576" / "tokenizer.json",
                ROOT / "data_world" / f"tokenizer_bilingual_v{self.vocab_size}" / "tokenizer.json",
                ROOT / "data_world" / "tokenizer_bilingual_v24576" / "tokenizer.json",
                ROOT / "data_world" / "tokenizer_bilingual_v8192" / "tokenizer.json",
                ROOT / "data_world" / "tokenizer_bilingual_v2048" / "tokenizer.json",
            ]
        )
        for p in cands:
            if p.is_file():
                return p
        return None

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        if self.is_byte_mode:
            return [BYTE_OFFSET + b for b in text.encode("utf-8")]
        assert self.tok is not None
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return [int(i) for i in ids if 0 <= int(i) < self.vocab_size]

    def decode(self, ids: Sequence[int]) -> str:
        if not ids:
            return ""
        if self.is_byte_mode:
            out: List[str] = []
            buf = bytearray()
            for t in ids:
                ti = int(t)
                if BYTE_OFFSET <= ti < VOCAB_SIZE_BYTE:
                    buf.append(ti - BYTE_OFFSET)
                else:
                    if buf:
                        out.append(bytes(buf).decode("utf-8", errors="replace"))
                        buf.clear()
                    if ti not in (ID_EOS, ID_PAD):
                        out.append(SPECIAL_ID_TO_STR.get(ti, ""))
            if buf:
                out.append(bytes(buf).decode("utf-8", errors="replace"))
            return "".join(out)
        assert self.tok is not None
        clean = [int(t) for t in ids if int(t) >= 32]
        return self.tok.decode(clean, skip_special_tokens=True)


def resolve_device_and_dtype(device_arg: str, dtype_arg: str) -> Tuple[torch.device, torch.dtype]:
    if device_arg == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    d_low = dtype_arg.strip().lower()
    if d_low == "auto":
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
            dtype = torch.bfloat16
        else:
            dtype = torch.float32
    elif d_low in ("bf16", "bfloat16"):
        dtype = torch.bfloat16
    elif d_low in ("fp16", "float16", "half"):
        dtype = torch.float16
    elif d_low in ("fp32", "float32", "float"):
        dtype = torch.float32
    else:
        raise ValueError(f"Unsupported --dtype={dtype_arg!r}; expected auto|bf16|fp16|fp32.")
    return device, dtype


def load_weave_checkpoint(
    ckpt_path: Path,
    device: torch.device,
) -> Tuple[WeaveCortex, Dict[str, Any]]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "config" not in ckpt or "model_state_dict" not in ckpt:
        raise ValueError(f"Checkpoint {ckpt_path} must contain `config` and `model_state_dict`!")

    import dataclasses as _dc
    raw_cfg = ckpt["config"]
    cfg_d = _dc.asdict(raw_cfg) if _dc.is_dataclass(raw_cfg) else dict(raw_cfg)
    valid_fields = set(WeaveCortexConfig.__dataclass_fields__.keys())
    kw = {k: v for k, v in cfg_d.items() if k in valid_fields}
    model = WeaveCortex(WeaveCortexConfig(**kw))
    incompat = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if incompat.missing_keys or incompat.unexpected_keys:
        print(
            f"[WARN] load_state_dict(strict=False): missing={len(incompat.missing_keys)} "
            f"({incompat.missing_keys[:5]}), unexpected={len(incompat.unexpected_keys)} "
            f"({incompat.unexpected_keys[:5]})",
            flush=True,
        )
    model = model.to(device)
    model.eval()

    meta_d = ckpt.get("meta") if isinstance(ckpt.get("meta"), dict) else {}
    raw_phase = ckpt.get("phase", meta_d.get("phase", "pretrain"))
    info = {
        "ckpt_path": str(ckpt_path),
        "arch": "WeaveCortex",
        "vocab_size": int(model.cfg.vocab_size),
        "max_seq_len": int(model.cfg.max_seq_len),
        "max_ticks": int(model.cfg.max_ticks),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "use_hub_qk_norm": bool(getattr(model.cfg, "use_hub_qk_norm", False)),
        "step": ckpt.get("step", meta_d.get("step")),
        "phase": str(raw_phase) if raw_phase is not None else "pretrain",
        "decode_state_kb": model.decode_state_kb() if hasattr(model, "decode_state_kb") else None,
    }
    return model, info


# ==============================================================================
# 2. `lm_eval.api.model.LM` Wrapper for WeaveCortex
# ==============================================================================
def _unwrap_args(req: Any) -> Tuple[Any, ...]:
    if hasattr(req, "args"):
        return tuple(req.args)
    if isinstance(req, tuple):
        return req
    return (req,)


def _build_rolling_windows(
    token_list: List[int],
    prefix_token: int,
    max_seq_len: int,
    context_len: int = 1,
) -> List[Tuple[List[int], List[int]]]:
    """Exact sliding-window splitter matching `lm_eval.utils.get_rolling_token_windows`.

    Every token in `token_list` is scored once and only once, and every window satisfies
    `len(context) + len(continuation) - 1 <= max_seq_len`.
    """
    if not token_list:
        return []
    assert 1 <= context_len <= max_seq_len
    windows: List[Tuple[List[int], List[int]]] = []

    # Window 0: conditioned on prefix_token (`<|endoftext|>`)
    first_cont = token_list[:max_seq_len]
    windows.append(([prefix_token], first_cont))

    pos = len(first_cont)
    step = max(1, max_seq_len - context_len + 1)
    while pos < len(token_list):
        cont = token_list[pos : pos + step]
        ctx_start = max(0, pos - context_len)
        ctx = token_list[ctx_start:pos]
        if not ctx:
            ctx = [prefix_token]
        windows.append((ctx, cont))
        pos += len(cont)
    return windows


class WeaveCortexLM(_LMEvalBase):
    """Standard `lm-evaluation-harness` `LM` adapter for `WeaveCortex`."""

    def __init__(
        self,
        model: WeaveCortex,
        codec: WeaveEvalCodec,
        device: torch.device,
        override_dtype: torch.dtype,
        batch_size: int = 8,
        max_length: Optional[int] = None,
        max_gen_toks: int = 256,
        forced_ticks: Optional[int] = None,
        rolling_context_len: int = 1,
        chat_template: str = "none",
    ) -> None:
        super().__init__()
        if chat_template not in ("none", "weave_5f"):
            raise ValueError(f"WeaveCortexLM chat_template must be resolved to 'none' or 'weave_5f', got {chat_template!r}")
        self.model = model
        self.model.eval()
        self.codec = codec
        self._device = device
        self._override_dtype = override_dtype
        self._batch_size = max(1, int(batch_size))
        model_max = int(getattr(model.cfg, "max_seq_len", 4096))
        self._max_length = int(max_length) if (max_length is not None and int(max_length) > 0) else model_max
        self._max_gen_toks = max(1, int(max_gen_toks))
        self._forced_ticks = int(forced_ticks) if (forced_ticks is not None and int(forced_ticks) > 0) else None
        self._rolling_context_len = max(1, min(int(rolling_context_len), self._max_length))
        self._chat_template = chat_template

    @property
    def chat_template(self) -> str:
        return self._chat_template

    @property
    def eot_token_id(self) -> int:
        return ID_EOS

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def max_gen_toks(self) -> int:
        return self._max_gen_toks

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def tokenizer_name(self) -> str:
        if self.codec.is_byte_mode:
            return "weave_native_utf8_v288"
        return str(self.codec.tokenizer_path or f"weave_bpe_v{self.codec.vocab_size}")

    def tok_encode(self, string: str, **kwargs: Any) -> List[int]:
        return self.codec.encode(string)

    def tok_decode(self, tokens: Sequence[int], **kwargs: Any) -> str:
        return self.codec.decode(tokens)

    def _encode_pair(self, context: str, continuation: str) -> Tuple[List[int], List[int]]:
        """Tokenize `(context, continuation)`:
          - `chat_template == 'none'`: 100% legacy HFLM-compatible BPE whitespace boundary preservation.
          - `chat_template == 'weave_5f'`: wraps stripped user prompt in `[ID_USER(2)] <ctx> [ID_ASSISTANT(3)]`
            and scores ONLY the assistant continuation (stripping inter-field leading whitespace to match
            `s5_posttrain_v1/v2` `[ID_ASSISTANT]` turn-start distribution)."""
        if self._chat_template == "weave_5f":
            ctx_clean = context.strip()
            cont_clean = continuation.lstrip()
            if cont_clean == "" and continuation != "":
                cont_clean = continuation
            ctx_body = self.tok_encode(ctx_clean) if ctx_clean else []
            context_enc = [ID_USER] + ctx_body + [ID_ASSISTANT]
            continuation_enc = self.tok_encode(cont_clean)
            return context_enc, continuation_enc

        if context == "":
            return [self.eot_token_id], self.tok_encode(continuation)

        # Move trailing spaces from context onto continuation so ByteLevel BPE merges properly.
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]

        if context == "":
            return [self.eot_token_id], self.tok_encode(continuation)

        whole_enc = self.tok_encode(context + continuation)
        context_enc = self.tok_encode(context)

        if len(context_enc) == 0:
            context_enc = [self.eot_token_id]
            continuation_enc = self.tok_encode(continuation)
            return context_enc, continuation_enc

        continuation_enc = whole_enc[len(context_enc) :]
        # Guard against BPE merging the boundary token into a single token (leaving empty slice)
        if len(continuation_enc) == 0 and continuation != "":
            continuation_enc = self.tok_encode(continuation)
        return context_enc, continuation_enc

    @torch.inference_mode()
    def _score_token_pairs(
        self,
        items: List[Tuple[List[int], List[int]]],
    ) -> List[Tuple[float, bool]]:
        """Core batched causal scorer. Strictly stateless (`S=0` per sample, `model.eval()`)."""
        self.model.eval()
        n = len(items)
        results: List[Tuple[float, bool]] = [(0.0, True)] * n

        # Prepare truncated inputs and sort by input length descending to minimize padding waste.
        prepared: List[Tuple[int, List[int], List[int]]] = []
        for orig_idx, (ctx_enc, cont_enc) in enumerate(items):
            if len(cont_enc) == 0:
                results[orig_idx] = (0.0, True)
                continue
            if len(ctx_enc) == 0:
                ctx_enc = [self.eot_token_id]

            full = ctx_enc + cont_enc
            # Causal shift: inp[t] predicts full[t + 1]; keep rightmost max_length input tokens.
            inp = full[-(self._max_length + 1) : -1]
            if len(inp) == 0:
                inp = [self.eot_token_id]
            elif (
                self._chat_template == "weave_5f"
                and ctx_enc[0] == ID_USER
                and len(inp) >= 2
                and len(cont_enc) < len(inp)
                and inp[0] != ID_USER
            ):
                # Preserve opening ID_USER delimiter when right-truncating over-length 5F prompts
                inp = [ID_USER] + inp[1:]
            score_len = min(len(cont_enc), len(inp))
            target_ids = cont_enc[-score_len:]
            prepared.append((orig_idx, inp, target_ids))

        prepared.sort(key=lambda x: (-len(x[1]), x[0]))

        bs = self._batch_size
        # Cap CUDA forward_reference token budget at 4,096 tokens/batch so long GPQA/rolling
        # contexts (~1.5k-4k tokens) never OOM on 184M or 1B checkpoints at large --batch-size.
        max_batch_toks = 4096 if self._device.type == "cuda" else 1_000_000_000
        pos = 0
        while pos < len(prepared):
            lead_l = max(1, len(prepared[pos][1]))
            eff_bs = max(1, min(bs, max_batch_toks // lead_l))
            chunk = prepared[pos : pos + eff_bs]
            pos += len(chunk)
            max_l = max(len(x[1]) for x in chunk)
            idx_t = torch.tensor(
                [inp + [ID_PAD] * (max_l - len(inp)) for _, inp, _ in chunk],
                dtype=torch.long, device=self._device,
            )
            targets = torch.tensor(
                [tid for _, _, ids in chunk for tid in ids], dtype=torch.long, device=self._device,
            )

            # `targets=None` + `init_state=None` guarantees fresh S=0 per batch element and returns [B, L, V].
            use_amp = self._device.type == "cuda" and self._override_dtype in (torch.bfloat16, torch.float16)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=self._override_dtype):
                logits, aux = self.model(
                    idx_t,
                    targets=None,
                    forced_max_ticks=self._forced_ticks,
                    override_dtype=self._override_dtype,
                    use_turbo=False,
                    init_state=None,
                )
            del aux

            scalars = []
            offset = 0
            for bi, (_, inp, target_ids) in enumerate(chunk):
                L = len(inp)
                K = len(target_ids)
                cont_logits = logits[bi, L - K : L, :].float()  # [K, V] in FP32
                log_probs = F.log_softmax(cont_logits, dim=-1)
                tgt = targets[offset:offset + K]
                offset += K
                tok_lp = log_probs.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
                greedy_ids = cont_logits.argmax(dim=-1)
                scalars.extend((tok_lp.sum(), (greedy_ids == tgt).all()))
                del cont_logits, log_probs, tok_lp, greedy_ids, tgt
            del logits, idx_t, targets
            scores = torch.stack(scalars).view(-1, 2).tolist()
            for (orig_idx, _, _), (ll, is_greedy) in zip(chunk, scores, strict=True):
                results[orig_idx] = (float(ll), bool(is_greedy))

        return results

    def loglikelihood(self, requests: List[Any], disable_tqdm: bool = False) -> List[Tuple[float, bool]]:
        encoded_pairs: List[Tuple[List[int], List[int]]] = []
        raw_args: List[Tuple[Any, ...]] = []
        for req in requests:
            args = _unwrap_args(req)
            context, continuation = str(args[0]), str(args[1])
            encoded_pairs.append(self._encode_pair(context, continuation))
            raw_args.append(args)

        res = self._score_token_pairs(encoded_pairs)
        if getattr(self, "cache_hook", None) is not None:
            for args, r in zip(raw_args, res):
                self.cache_hook.add_partial("loglikelihood", args, r)
        return res

    def loglikelihood_rolling(self, requests: List[Any], disable_tqdm: bool = False) -> List[float]:
        all_windows: List[Tuple[List[int], List[int]]] = []
        req_slices: List[Tuple[int, int]] = []
        raw_args: List[Tuple[Any, ...]] = []

        for req in requests:
            args = _unwrap_args(req)
            text = str(args[0])
            raw_args.append(args)
            toks = self.tok_encode(text)
            wins = _build_rolling_windows(
                toks,
                prefix_token=self.eot_token_id,
                max_seq_len=self._max_length,
                context_len=self._rolling_context_len,
            )
            lo = len(all_windows)
            all_windows.extend(wins)
            req_slices.append((lo, len(all_windows)))

        win_scores = self._score_token_pairs(all_windows) if all_windows else []
        out: List[float] = []
        for (lo, hi), args in zip(req_slices, raw_args):
            total_ll = float(sum(win_scores[i][0] for i in range(lo, hi)))
            out.append(total_ll)
            if getattr(self, "cache_hook", None) is not None:
                self.cache_hook.add_partial("loglikelihood_rolling", args, total_ll)
        return out

    def _prefill_batch(
        self,
        ctx_ids_list: List[List[int]],
        use_amp: bool,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Chunked parallel prefill returning `(last_logits [B, V], state_dict)` for a batch of prompts.

        If all prompts in the batch share the same length, prefills them together in chunks capped at
        `B * eff_chunk <= 2048`. Otherwise prefills each prompt in chunks of 1024 and concatenates the
        captured `O(1)` states along `dim=0` so there is zero padding contamination.
        """
        bsz = len(ctx_ids_list)
        lengths = [len(c) for c in ctx_ids_list]
        if len(set(lengths)) == 1:
            seq_len = lengths[0]
            eff_chunk = max(16, min(1024, 2048 // max(1, bsz)))
            idx_b = torch.tensor(ctx_ids_list, device=self._device, dtype=torch.long)
            state = self.model.init_state(batch_size=bsz, device=self._device, dtype=self._override_dtype)
            last_logits: Optional[torch.Tensor] = None
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=self._override_dtype):
                for pos in range(0, seq_len, eff_chunk):
                    chunk = idx_b[:, pos : min(seq_len, pos + eff_chunk)]
                    lg_c, _ = self.model(
                        chunk,
                        targets=None,
                        init_state=state,
                        capture_final_state=True,
                        forced_max_ticks=self._forced_ticks,
                        override_dtype=self._override_dtype,
                        use_turbo=False,
                    )
                    state = {k: v.clone() for k, v in self.model._last_stream_state.items()}
                    if pos + eff_chunk >= seq_len:
                        last_logits = lg_c[:, -1, :].clone()
                    del lg_c
            assert last_logits is not None
            return last_logits, state

        states: List[Dict[str, torch.Tensor]] = []
        last_logits_list: List[torch.Tensor] = []
        chunk_sz = 1024
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=self._override_dtype):
            for ctx_ids in ctx_ids_list:
                idx_1 = torch.tensor([ctx_ids], device=self._device, dtype=torch.long)
                st_1 = self.model.init_state(batch_size=1, device=self._device, dtype=self._override_dtype)
                lg_last_1: Optional[torch.Tensor] = None
                seq_len = len(ctx_ids)
                for pos in range(0, seq_len, chunk_sz):
                    chunk = idx_1[:, pos : min(seq_len, pos + chunk_sz)]
                    lg_c, _ = self.model(
                        chunk,
                        targets=None,
                        init_state=st_1,
                        capture_final_state=True,
                        forced_max_ticks=self._forced_ticks,
                        override_dtype=self._override_dtype,
                        use_turbo=False,
                    )
                    st_1 = {k: v.clone() for k, v in self.model._last_stream_state.items()}
                    if pos + chunk_sz >= seq_len:
                        lg_last_1 = lg_c[:, -1, :].clone()
                    del lg_c
                assert lg_last_1 is not None
                states.append(st_1)
                last_logits_list.append(lg_last_1)

        batched_state = {k: torch.cat([s[k] for s in states], dim=0) for k in states[0]}
        batched_logits = torch.cat(last_logits_list, dim=0)
        return batched_logits, batched_state

    @torch.inference_mode()
    def generate_until(self, requests: List[Any], disable_tqdm: bool = False) -> List[str]:
        """Batched chunked-prefill + O(1)-state `forward_step()` greedy generation."""
        self.model.eval()
        n = len(requests)
        if n == 0:
            return []

        outputs: List[str] = [""] * n
        raw_args_list: List[Tuple[Any, ...]] = []
        prepared: List[Tuple[int, List[int], List[str], int]] = []

        for orig_idx, req in enumerate(requests):
            args = _unwrap_args(req)
            raw_args_list.append(args)
            context = str(args[0])
            gen_kwargs: Dict[str, Any] = dict(args[1]) if len(args) > 1 and isinstance(args[1], dict) else {}

            until_raw = gen_kwargs.get("until", [])
            if isinstance(until_raw, str):
                until_list = [until_raw]
            elif isinstance(until_raw, Iterable):
                until_list = [str(u) for u in until_raw if u]
            else:
                until_list = []

            raw_max = gen_kwargs.get("max_gen_toks")
            max_new = max(0, int(raw_max) if raw_max is not None else self._max_gen_toks)
            if max_new == 0:
                outputs[orig_idx] = ""
                continue

            max_ctx = max(1, self._max_length - max_new)
            if self._chat_template == "weave_5f":
                ctx_clean = context.strip()
                ctx_body = self.tok_encode(ctx_clean) if ctx_clean else []
                if max_ctx >= 3:
                    if len(ctx_body) > max_ctx - 2:
                        ctx_body = ctx_body[-(max_ctx - 2) :]
                    ctx_ids = [ID_USER] + ctx_body + [ID_ASSISTANT]
                elif max_ctx == 2:
                    ctx_ids = [ID_USER, ID_ASSISTANT]
                else:
                    ctx_ids = [ID_ASSISTANT]
            else:
                ctx_ids = self.tok_encode(context)
                if not ctx_ids:
                    ctx_ids = [self.eot_token_id]
                ctx_ids = ctx_ids[-max_ctx:]
            prepared.append((orig_idx, ctx_ids, until_list, max_new))

        # Sort by prompt length descending so same-length prompts naturally batch together.
        prepared.sort(key=lambda x: (-len(x[1]), -x[3], x[0]))

        use_amp = self._device.type == "cuda" and self._override_dtype in (torch.bfloat16, torch.float16)
        bs = self._batch_size

        for start in range(0, len(prepared), bs):
            batch = prepared[start : start + bs]
            B = len(batch)
            ctx_list = [item[1] for item in batch]
            until_lists = [item[2] for item in batch]
            max_news = [item[3] for item in batch]
            batch_max_new = max(max_news)

            logits_last, state = self._prefill_batch(ctx_list, use_amp=use_amp)

            gen_ids: List[List[int]] = [[] for _ in range(B)]
            texts: List[str] = ["" for _ in range(B)]
            active_slots: List[int] = list(range(B))

            for step_i in range(batch_max_new):
                if not active_slots:
                    break
                nxt_tokens = logits_last.float().argmax(dim=-1)  # [cur_B]
                nxt_ids = nxt_tokens.tolist()
                next_active_local: List[int] = []

                for local_i, slot_i in enumerate(active_slots):
                    nxt = nxt_ids[local_i]
                    if nxt == self.eot_token_id or (self._chat_template == "weave_5f" and nxt == ID_USER):
                        continue
                    gen_ids[slot_i].append(nxt)
                    txt = self.tok_decode(gen_ids[slot_i])

                    stopped = False
                    for stop_s in until_lists[slot_i]:
                        idx_s = txt.find(stop_s)
                        if idx_s != -1:
                            txt = txt[:idx_s]
                            stopped = True
                            break
                    texts[slot_i] = txt
                    if (not stopped) and (step_i + 1 < max_news[slot_i]):
                        next_active_local.append(local_i)

                if not next_active_local:
                    break

                if len(next_active_local) < len(active_slots):
                    keep_t = torch.tensor(next_active_local, device=self._device, dtype=torch.long)
                    state = {k: v.index_select(0, keep_t) for k, v in state.items()}
                    step_toks = nxt_tokens.index_select(0, keep_t)
                    active_slots = [active_slots[i] for i in next_active_local]
                else:
                    step_toks = nxt_tokens

                with torch.amp.autocast("cuda", enabled=use_amp, dtype=self._override_dtype):
                    logits_last, state, _ = self.model.forward_step(
                        step_toks,
                        state=state,
                        forced_max_ticks=self._forced_ticks,
                        override_dtype=self._override_dtype,
                    )

            for slot_i, (orig_idx, _, _, _) in enumerate(batch):
                outputs[orig_idx] = texts[slot_i]

        if getattr(self, "cache_hook", None) is not None:
            for args, text in zip(raw_args_list, outputs):
                self.cache_hook.add_partial("generate_until", args, text)

        return outputs


# ==============================================================================
# 3. Built-in Real CPU/GPU Smoke Test (Zero Mock)
# ==============================================================================
def run_smoke_test(device: torch.device, dtype: torch.dtype, batch_size: int = 4) -> Dict[str, Any]:
    """End-to-end real WeaveCortex smoke test (no mocks):
      1. Instantiates a real Charter-compliant `scale='1m'` (`V=2048`) `WeaveCortex`, saves a temp `.pt`
         checkpoint, and reloads via `load_weave_checkpoint()` (verifying exact load path);
      2. Loads real `data_world/tokenizer_bilingual_v2048/tokenizer.json` BPE tokenizer;
      3. Verifies `loglikelihood()`, `loglikelihood_rolling()`, `generate_until()`, empty-context handling,
         over-length truncation, batch invariance (`bs=1` vs `bs=4`), and zero cross-sample state leakage.
    """
    t0 = time.time()
    max_len = 64
    cfg, _ = WeaveCortexConfig.from_unified_scale(
        scale="1m",
        max_seq_len=max_len,
        max_ticks=2,
        use_sensory_stem=False,
    )
    torch.manual_seed(2026)
    tmp_model = WeaveCortex(cfg)

    with tempfile.TemporaryDirectory(prefix="weave_lm_harness_smoke_") as td:
        ckpt_p = Path(td) / "smoke_1m_v2048.pt"
        ckpt_5f_p = Path(td) / "smoke_1m_v2048_5f.pt"
        state_d = tmp_model.state_dict()
        torch.save(
            {
                "config": cfg.to_dict(),
                "model_state_dict": state_d,
                "meta": {"step": 0, "smoke_test": True},
            },
            ckpt_p,
        )
        torch.save(
            {
                "config": cfg.to_dict(),
                "model_state_dict": state_d,
                "step": 42,
                "phase": "5f_rlvr",
                "meta": {"step": 42, "phase": "5f_rlvr", "smoke_test": True},
            },
            ckpt_5f_p,
        )
        del tmp_model

        model, info = load_weave_checkpoint(ckpt_p, device=device)
        _, info_5f = load_weave_checkpoint(ckpt_5f_p, device=device)

    assert resolve_chat_template("auto", info) == "none", f"Expected 'none' for pretrain ckpt, got {info}"
    assert resolve_chat_template("auto", info_5f) == "weave_5f", f"Expected 'weave_5f' for 5f_rlvr ckpt, got {info_5f}"
    assert resolve_chat_template("none", info_5f) == "none"
    assert resolve_chat_template("weave_5f", info) == "weave_5f"

    # Verify GPQA task alias resolution & honest gated-error classifier
    tasks_resolved = resolve_eval_tasks("sciq,gpqa_diamond", include_gpqa_diamond=True)
    assert tasks_resolved == ["sciq", "gpqa_diamond_zeroshot"], f"Unexpected GPQA alias resolution: {tasks_resolved}"
    assert _is_gated_or_auth_error(RuntimeError("GatedRepoError: 401 Client Error: Cannot access gated repo Idavidrein/gpqa"))
    assert not _is_gated_or_auth_error(ValueError("Unrelated tensor shape error"))

    tok_dir = ROOT / "data_world" / f"tokenizer_bilingual_v{info['vocab_size']}"
    codec = WeaveEvalCodec(vocab_size=info["vocab_size"], tokenizer_dir=tok_dir)

    lm_bs1 = WeaveCortexLM(
        model=model,
        codec=codec,
        device=device,
        override_dtype=dtype,
        batch_size=1,
        max_length=max_len,
    )
    lm_bsn = WeaveCortexLM(
        model=model,
        codec=codec,
        device=device,
        override_dtype=dtype,
        batch_size=max(2, batch_size),
        max_length=max_len,
    )

    # 1. loglikelihood: normal, trailing space, empty context, over-length truncation (> max_len)
    long_ctx = ("The quick brown fox jumps over the lazy dog. " * 12).strip()
    ll_reqs = [
        ("The sun rises in the", " east."),
        ("Water boils at 100 degrees ", "Celsius."),
        ("", "Hello world!"),
        (long_ctx, " The end."),
    ]
    res_bs1 = lm_bs1.loglikelihood(ll_reqs)
    res_bsn = lm_bsn.loglikelihood(ll_reqs)
    res_rev = lm_bsn.loglikelihood(list(reversed(ll_reqs)))
    res_rev_aligned = list(reversed(res_rev))

    max_batch_diff = 0.0
    max_order_diff = 0.0
    for i, ((lp1, g1), (lpn, gn), (lpr, gr)) in enumerate(zip(res_bs1, res_bsn, res_rev_aligned)):
        assert isinstance(lp1, float) and math.isfinite(lp1) and lp1 <= 0.0, f"Invalid logprob[{i}]: {lp1}"
        assert isinstance(g1, bool) and isinstance(gn, bool), f"Invalid is_greedy[{i}]: {g1}, {gn}"
        assert g1 == gn == gr, f"is_greedy mismatch at [{i}]: bs1={g1}, bsn={gn}, rev={gr}"
        max_batch_diff = max(max_batch_diff, abs(lp1 - lpn))
        max_order_diff = max(max_order_diff, abs(lp1 - lpr))

    tol = 1e-4 if dtype == torch.float32 else 2e-2
    assert max_batch_diff <= tol, f"Batch invariance violated: max_batch_diff={max_batch_diff} > {tol}"
    assert max_order_diff <= tol, f"Zero-leakage order invariance violated: max_order_diff={max_order_diff} > {tol}"

    # 2. loglikelihood_rolling: short string + multi-window string (> 2 * max_len)
    roll_reqs = [
        ("Short sentence for rolling perplexity.",),
        ("Intelligence emerges from structured complexity across cortical columns. " * 14,),
    ]
    roll_res = lm_bsn.loglikelihood_rolling(roll_reqs)
    for i, rlp in enumerate(roll_res):
        assert isinstance(rlp, float) and math.isfinite(rlp) and rlp <= 0.0, f"Invalid rolling lp[{i}]: {rlp}"

    # 3. generate_until: batched chunked-prefill + O(1) living state parity & max_gen_toks=None handling
    gen_reqs = [
        ("The sun rises in the", {"until": ["\n"], "max_gen_toks": 6}),
        ("Water boils at 100 degrees Celsius and", {"until": ["."], "max_gen_toks": None}),
        ("Short", {"until": ["\n"], "max_gen_toks": 4}),
        ("The sun rises in the", {"until": ["\n"], "max_gen_toks": 6}),
    ]
    lm_bs1._max_gen_toks = 6
    lm_bsn._max_gen_toks = 6
    gen_res_bs1 = lm_bs1.generate_until(gen_reqs)
    gen_res_bsn = lm_bsn.generate_until(gen_reqs)
    assert len(gen_res_bs1) == len(gen_reqs) and all(isinstance(s, str) for s in gen_res_bs1)
    assert gen_res_bs1 == gen_res_bsn, f"Batched generate_until parity mismatch: bs1={gen_res_bs1!r} vs bsn={gen_res_bsn!r}"
    gen_res = gen_res_bs1

    # 4. `--chat-template weave_5f` verification: boundary integrity, over-length truncation,
    #    GPQA-style 4-choice graduate science MCQ scoring, and `generate_until` parity.
    lm_5f_bs1 = WeaveCortexLM(
        model=model,
        codec=codec,
        device=device,
        override_dtype=dtype,
        batch_size=1,
        max_length=max_len,
        chat_template="weave_5f",
    )
    lm_5f_bsn = WeaveCortexLM(
        model=model,
        codec=codec,
        device=device,
        override_dtype=dtype,
        batch_size=max(2, batch_size),
        max_length=max_len,
        chat_template="weave_5f",
    )

    c_enc, k_enc = lm_5f_bs1._encode_pair("Question: What is H2O?\nAnswer: ", " (A)")
    assert c_enc[0] == ID_USER and c_enc[-1] == ID_ASSISTANT, f"Missing 5F delimiters in ctx: {c_enc}"
    assert len(k_enc) > 0 and all(t >= 4 for t in k_enc), f"Unexpected 5F continuation tokens: {k_enc}"
    assert k_enc == codec.encode("(A)"), f"Leading space was not stripped on 5F continuation: {k_enc}"

    gpqa_stem = (
        "Question: In quantum chromodynamics, asymptotic freedom arises because the non-Abelian SU(3) "
        "beta function at one loop has which sign when N_f < 16.5?\n"
        "Choices:\n(A) Strictly positive\n(B) Strictly negative\n(C) Identically zero\n(D) Imaginary\nAnswer:"
    )
    gpqa_choices = [" (A)", " (B)", " (C)", " (D)"]
    gpqa_reqs = [(gpqa_stem, ch) for ch in gpqa_choices] + [(long_ctx, " (B)")]

    res_5f_bs1 = lm_5f_bs1.loglikelihood(gpqa_reqs)
    res_5f_bsn = lm_5f_bsn.loglikelihood(gpqa_reqs)
    res_5f_rev = list(reversed(lm_5f_bsn.loglikelihood(list(reversed(gpqa_reqs)))))
    res_none_gpqa = lm_bsn.loglikelihood(gpqa_reqs[:4])

    max_5f_batch_diff = 0.0
    max_5f_order_diff = 0.0
    for i, ((lp1, g1), (lpn, gn), (lpr, gr)) in enumerate(zip(res_5f_bs1, res_5f_bsn, res_5f_rev)):
        assert isinstance(lp1, float) and math.isfinite(lp1) and lp1 <= 0.0, f"Invalid 5F logprob[{i}]: {lp1}"
        assert g1 == gn == gr, f"5F is_greedy mismatch at [{i}]: {g1}, {gn}, {gr}"
        max_5f_batch_diff = max(max_5f_batch_diff, abs(lp1 - lpn))
        max_5f_order_diff = max(max_5f_order_diff, abs(lp1 - lpr))
    assert max_5f_batch_diff <= tol, f"5F batch invariance violated: {max_5f_batch_diff} > {tol}"
    assert max_5f_order_diff <= tol, f"5F order invariance violated: {max_5f_order_diff} > {tol}"
    # Verify `weave_5f` wraps prompt distinctly from `none`
    assert any(abs(res_5f_bs1[j][0] - res_none_gpqa[j][0]) > 1e-6 for j in range(4)), (
        "Expected weave_5f loglikelihood to differ from bare none mode on GPQA 4-choice prompt!"
    )

    lm_5f_bs1._max_gen_toks = 6
    lm_5f_bsn._max_gen_toks = 6
    gen_5f_bs1 = lm_5f_bs1.generate_until(gen_reqs)
    gen_5f_bsn = lm_5f_bsn.generate_until(gen_reqs)
    assert gen_5f_bs1 == gen_5f_bsn, f"5F generate_until batch parity mismatch: {gen_5f_bs1!r} vs {gen_5f_bsn!r}"

    summary = {
        "status": "PASS",
        "device": str(device),
        "dtype": str(dtype),
        "n_params": info["n_params"],
        "vocab_size": info["vocab_size"],
        "tokenizer": str(codec.tokenizer_path),
        "max_length": max_len,
        "loglikelihood_results": [{"ll": round(lp, 6), "is_greedy": g} for lp, g in res_bs1],
        "gpqa_4choice_5f_results": [
            {"choice": gpqa_choices[j].strip(), "ll_5f": round(res_5f_bs1[j][0], 6), "ll_none": round(res_none_gpqa[j][0], 6)}
            for j in range(4)
        ],
        "rolling_results": [round(r, 6) for r in roll_res],
        "max_batch_diff": max_batch_diff,
        "max_order_diff": max_order_diff,
        "max_5f_batch_diff": max_5f_batch_diff,
        "max_5f_order_diff": max_5f_order_diff,
        "chat_template_auto_verified": True,
        "gpqa_alias_and_gated_guard_verified": True,
        "generate_sample_len": len(gen_res[0]),
        "generate_5f_sample_len": len(gen_5f_bs1[0]),
        "wall_sec": round(time.time() - t0, 3),
        "has_lm_eval": HAS_LM_EVAL,
    }
    print(f"[SMOKE PASS] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


# ==============================================================================
# 4. CLI Entrypoint
# ==============================================================================
def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.dtype):
        return str(obj)
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def _parse_limit(raw: Optional[str]) -> Optional[Union[int, float]]:
    if raw is None or str(raw).strip() == "":
        return None
    s = str(raw).strip()
    val = float(s)
    if val <= 0:
        raise ValueError(f"--limit must be > 0, got {raw!r}")
    return int(val) if val.is_integer() and "." not in s else val


def _parse_num_fewshot(raw: Optional[str]) -> Optional[int]:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in ("", "none", "null", "auto", "-1"):
        return None
    val = int(s)
    if val < 0:
        return None
    return val


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Read-only lm-evaluation-harness 6-benchmark evaluator for WeaveCortex."
    )
    ap.add_argument("--ckpt", type=str, default="", help="Path to WeaveCortex checkpoint .pt")
    ap.add_argument(
        "--tokenizer-dir",
        type=str,
        default=DEFAULT_TOKENIZER_DIR,
        help="Directory containing tokenizer.json (or path to tokenizer.json); ignored for V=288 byte models.",
    )
    ap.add_argument(
        "--tasks",
        type=str,
        default=DEFAULT_TASKS,
        help=f"Comma-separated lm-eval tasks (default: {DEFAULT_TASKS}; supports alias gpqa_diamond)",
    )
    ap.add_argument(
        "--include-gpqa-diamond",
        action="store_true",
        help="Append `gpqa_diamond_zeroshot` (Idavidrein/gpqa) to the evaluated task suite.",
    )
    ap.add_argument(
        "--chat-template",
        type=str,
        default="none",
        choices=list(CHAT_TEMPLATE_CHOICES),
        help="Prompt wrapping mode: 'none' (default base LM), 'weave_5f' ([ID_USER] ctx [ID_ASSISTANT]), or 'auto' (from ckpt phase).",
    )
    ap.add_argument(
        "--allow-gated-skip",
        action="store_true",
        help="Exit 0 with explicit SKIPPED_GATED_NO_ACCESS record if ONLY gated GPQA tasks were requested without HF credentials.",
    )
    ap.add_argument(
        "--num-fewshot",
        type=str,
        default="0",
        help="Number of few-shot examples (default: 0; pass -1 or none to use task-native few-shot counts)",
    )
    ap.add_argument("--limit", type=str, default="", help="Optional per-task sample limit (int or fraction)")
    ap.add_argument("--batch-size", type=int, default=8, help="Batch size for loglikelihood & generation")
    ap.add_argument("--max-gen-toks", type=int, default=256, help="Default max generated tokens when task omits it")
    ap.add_argument("--device", type=str, default="auto", help="auto | cuda | cpu")
    ap.add_argument("--dtype", type=str, default="auto", help="auto | bf16 | fp16 | fp32")
    ap.add_argument("--max-length", type=int, default=0, help="Override max context length (0 = model.cfg.max_seq_len)")
    ap.add_argument("--ticks", type=int, default=0, help="Override thinking ticks (0 = model default max_ticks)")
    ap.add_argument("--rolling-context-len", type=int, default=1, help="Context overlap for loglikelihood_rolling")
    ap.add_argument(
        "--log-samples",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Persist 100%% of raw generated samples to <out_json_stem>_samples.jsonl (Charter §2.5, default: True)",
    )
    ap.add_argument("--out-json", type=str, default="", help="Optional path to write evaluation JSON report")
    ap.add_argument("--ti-flux-reflex-gain", type=float, default=0.0, help="Optional inference-time elastic width flux gain (0.0=default)")
    ap.add_argument("--ti-flux-mean", type=float, default=0.093033, help="Calibrated flux_t mean when --ti-flux-reflex-gain > 0")
    ap.add_argument("--ti-flux-var", type=float, default=0.001521, help="Calibrated flux_t var when --ti-flux-reflex-gain > 0")
    ap.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run built-in zero-mock WeaveCortex smoke test (loglikelihood + rolling + batch invariance).",
    )
    args = ap.parse_args()

    device, dtype = resolve_device_and_dtype(args.device, args.dtype)

    if args.smoke_test:
        summary = run_smoke_test(device=device, dtype=dtype, batch_size=int(args.batch_size))
        if str(args.out_json).strip():
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
        return

    if not str(args.ckpt).strip():
        ap.error("--ckpt is required unless --smoke-test is specified.")

    if not HAS_LM_EVAL:
        print(
            "[ERROR] `lm_eval` (EleutherAI lm-evaluation-harness) is not installed in this Python environment.\n"
            f"  Current Python: {sys.executable}\n"
            "  Install with:   pip install lm-eval\n"
            "  Or run local smoke test without lm-eval:\n"
            f"    {sys.executable} scripts/eval_weave_lm_harness.py --smoke-test --device cpu",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(2)

    ckpt_p = Path(args.ckpt)
    tok_dir_p = Path(args.tokenizer_dir) if str(args.tokenizer_dir).strip() else None
    tasks = resolve_eval_tasks(str(args.tasks), include_gpqa_diamond=bool(args.include_gpqa_diamond))
    if not tasks:
        ap.error("--tasks must contain at least one task name.")
    limit = _parse_limit(args.limit)
    num_fewshot = _parse_num_fewshot(args.num_fewshot)

    has_gpqa = any(_is_gpqa_task(t) for t in tasks)
    hf_token_present = ensure_hf_token_from_cache() if has_gpqa else bool(os.environ.get("HF_TOKEN"))

    t0 = time.time()
    model, info = load_weave_checkpoint(ckpt_p, device=device)
    if float(args.ti_flux_reflex_gain) > 0.0:
        model.ti_flux_reflex_gain = float(args.ti_flux_reflex_gain)
        model._active_ti_flux_reflex = True
        model.register_buffer("ti_flux_ema_mean", torch.tensor(float(args.ti_flux_mean), device=device, dtype=torch.float32))
        model.register_buffer("ti_flux_ema_var", torch.tensor(float(args.ti_flux_var), device=device, dtype=torch.float32))
        print(f"[Elastic Width] Enabled ti_flux_reflex_gain={args.ti_flux_reflex_gain} (mean={args.ti_flux_mean}, var={args.ti_flux_var})", flush=True)
    resolved_chat_template = resolve_chat_template(args.chat_template, info)
    codec = WeaveEvalCodec(vocab_size=info["vocab_size"], tokenizer_dir=tok_dir_p, ckpt_path=ckpt_p)
    lm_obj = WeaveCortexLM(
        model=model,
        codec=codec,
        device=device,
        override_dtype=dtype,
        batch_size=int(args.batch_size),
        max_length=int(args.max_length) if int(args.max_length) > 0 else None,
        max_gen_toks=int(args.max_gen_toks),
        forced_ticks=int(args.ticks) if int(args.ticks) > 0 else None,
        rolling_context_len=int(args.rolling_context_len),
        chat_template=resolved_chat_template,
    )

    print(
        f"=== WeaveCortex lm-eval | N={info['n_params']:,} | V={info['vocab_size']} | phase={info['phase']} "
        f"| chat_template={resolved_chat_template} (arg={args.chat_template}) "
        f"| max_len={lm_obj.max_length} | bs={lm_obj.batch_size} | dev={device} | dtype={dtype} "
        f"| tasks={tasks} | fewshot={num_fewshot} | limit={limit} | log_samples={bool(args.log_samples)} ===",
        flush=True,
    )

    gpqa_status: Optional[Dict[str, Any]] = None
    eval_out: Dict[str, Any] = {}
    gpqa_tasks = [t for t in tasks if _is_gpqa_task(t)]
    non_gpqa_tasks = [t for t in tasks if not _is_gpqa_task(t)]

    try:
        raw_eval = lm_eval.simple_evaluate(
            model=lm_obj,
            tasks=tasks,
            num_fewshot=num_fewshot,
            limit=limit,
            batch_size=int(args.batch_size),
            log_samples=bool(args.log_samples),
        )
        eval_out = raw_eval if isinstance(raw_eval, dict) else {}
        if gpqa_tasks:
            gpqa_status = {
                "status": "EVALUATED",
                "repo": "Idavidrein/gpqa",
                "tasks": gpqa_tasks,
                "hf_token_present": hf_token_present,
            }
    except Exception as exc:
        if gpqa_tasks and _is_gated_or_auth_error(exc):
            gpqa_status = {
                "status": "SKIPPED_GATED_NO_ACCESS",
                "repo": "Idavidrein/gpqa",
                "tasks_affected": gpqa_tasks,
                "hf_token_present": hf_token_present,
                "error_type": type(exc).__name__,
                "message": (
                    "Idavidrein/gpqa is a gated HuggingFace dataset. Authenticate with an authorized "
                    "account (`export HF_TOKEN=...` or `~/.cache/huggingface/token`) after accepting "
                    "the dataset gate at https://huggingface.co/datasets/Idavidrein/gpqa."
                ),
            }
            print(
                f"[GPQA GATED] Could not access gated dataset `Idavidrein/gpqa` ({type(exc).__name__}: {exc}).\n"
                "  Never bypassing access controls. Authenticate via `export HF_TOKEN=...` after accepting "
                "terms at https://huggingface.co/datasets/Idavidrein/gpqa.",
                file=sys.stderr,
                flush=True,
            )
            if non_gpqa_tasks:
                print(f"[GPQA GATED] Continuing evaluation on remaining non-gated tasks: {non_gpqa_tasks}", flush=True)
                raw_eval = lm_eval.simple_evaluate(
                    model=lm_obj,
                    tasks=non_gpqa_tasks,
                    num_fewshot=num_fewshot,
                    limit=limit,
                    batch_size=int(args.batch_size),
                    log_samples=bool(args.log_samples),
                )
                eval_out = raw_eval if isinstance(raw_eval, dict) else {}
                tasks = non_gpqa_tasks
            else:
                wall_sec = round(time.time() - t0, 2)
                gated_payload = {
                    "weave_meta": {
                        **info,
                        "chat_template_arg": args.chat_template,
                        "chat_template_resolved": resolved_chat_template,
                        "requested_tasks": gpqa_tasks,
                        "tasks": [],
                        "gpqa_status": gpqa_status,
                        "wall_sec": wall_sec,
                    },
                    "results": {},
                }
                if str(args.out_json).strip():
                    out_p = Path(args.out_json)
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(json.dumps(gated_payload, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
                    print(f"[Saved Gated Report] {out_p}", flush=True)
                if not bool(args.allow_gated_skip):
                    sys.exit(3)
                return
        else:
            raise

    wall_sec = round(time.time() - t0, 2)
    results_table = eval_out.get("results", {}) if isinstance(eval_out, dict) else {}

    print("\n=== lm-evaluation-harness Results ===", flush=True)
    for task_name, metrics in results_table.items():
        clean_m = {
            k: round(float(v), 5) if isinstance(v, (int, float)) else v
            for k, v in metrics.items()
            if not str(k).startswith("alias")
        }
        print(f"  {task_name:18s}: {clean_m}", flush=True)
    print(f"=== Completed in {wall_sec}s ===", flush=True)

    samples_path_str: Optional[str] = None
    num_samples_saved = 0
    raw_samples = eval_out.get("samples") if isinstance(eval_out, dict) else None
    if bool(args.log_samples) and isinstance(raw_samples, dict) and raw_samples and str(args.out_json).strip():
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        samples_p = out_p.parent / f"{out_p.stem}_samples.jsonl"
        with samples_p.open("w", encoding="utf-8") as sf:
            for task_name, task_samples in raw_samples.items():
                if not isinstance(task_samples, list):
                    continue
                for s_rec in task_samples:
                    row = {"task": task_name, **(s_rec if isinstance(s_rec, dict) else {"sample": s_rec})}
                    sf.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
                    num_samples_saved += 1
        samples_path_str = str(samples_p)
        print(f"[Saved Samples] {samples_p} ({num_samples_saved} records)", flush=True)

    payload = {
        "weave_meta": {
            **info,
            "tokenizer": lm_obj.tokenizer_name,
            "device": str(device),
            "dtype": str(dtype),
            "batch_size": lm_obj.batch_size,
            "max_length": lm_obj.max_length,
            "max_gen_toks": lm_obj.max_gen_toks,
            "forced_ticks": lm_obj._forced_ticks,
            "chat_template_arg": args.chat_template,
            "chat_template_resolved": resolved_chat_template,
            "tasks": tasks,
            "gpqa_status": gpqa_status,
            "num_fewshot": num_fewshot,
            "limit": limit,
            "log_samples": bool(args.log_samples),
            "samples_path": samples_path_str,
            "num_samples_saved": num_samples_saved,
            "wall_sec": wall_sec,
            "lm_eval_version": getattr(lm_eval, "__version__", "unknown"),
        },
        "results": results_table,
    }
    if isinstance(eval_out, dict) and "versions" in eval_out:
        payload["versions"] = eval_out["versions"]

    if str(args.out_json).strip():
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
        print(f"[Saved] {out_p}", flush=True)


if __name__ == "__main__":
    main()
