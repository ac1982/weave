r"""`weave/weave_unified_eval_byte.py` — **R129 Tokenizer-Free Native Byte-Stream 3-Ruler Yardstick (`V = 288`)**.

Transparent, zero-cheat equivalent of `weave/weave_unified_eval.py` (which remains 100% UNMODIFIED!)
for `V = 288` (`0..31` multimodal control tokens + `32..287` raw UTF-8 bytes):

  - **Ruler 1 (Short-Window Bilingual `EN + ZH` UTF-8 Word-Boundary Bucket A/B Dissection + Byte Skimming Anatomy)**:
      * Exact physical `BPB = byte_ce / ln(2)` (strictly 1 byte per token; reports both all-valid & text-bytes-only `y >= 32`);
      * Segments each byte sequence along true UTF-8 word/character boundaries (`A1` exact bigram word induction,
        `A2` repeated content word/char, `B1` first-appearance content word/char, `B2` syntax/whitespace/punct/function words);
      * Evaluates `seq_len = 1024 bytes` (`pos >= 64` ≈ `256` BPE `pos >= 16`) AND `seq_len = 256 bytes` cold-start;
      * **NEW R129 Intra-Word vs. Word-Boundary/Transition Skimming Anatomy**: compares `mean_ticks`,
        `P(tick < 1.5)%`, `P(tick >= 2.5)%`, `bpb`, and `corr(ticks, CE)` between predictable intra-word bytes
        (`intra_word_ascii` + `intra_utf8_cont`) vs. high-surprise word-boundary/transition bytes
        (`word_start_ascii` + `utf8_lead_char` + `ws_punct`)!
  - **Ruler 2 (Dual-Horizon Zero-Shot Long-Stream `O(1)` Extrapolation: `4K bytes` AND `16K bytes`)**:
      * `4K bytes` (`[0..256, 256..512, 512..1024, 1024..2048, 2048..4096]`)
      * `16K bytes` (`[0..1K, 1K..2K, 2K..4K, 4K..8K, 8K..16K]` — equal physical text horizon to `4K` BPE tokens!)
      * Plus FP32 `O(1) forward_step` exactness parity check (`< 1e-5`).
  - **Ruler 3 (Same Sealed `.blind_referee_vault` Embodied Feel + `4`-Cup Swaps `K=2,3,4,6` + `tom_clean` Val BPB)**:
      * Pure `temperature=0` raw `argmax` `O(1)` byte-by-byte decoding (ZERO repetition penalty, ZERO vocab mask),
        scored with the exact same `concept_hit` / `cup_hit` functions from `weave_unified_eval.py`.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.train_weave_ddp import (
    ID_ASSISTANT,
    ID_EOS,
    ID_LANG_EN,
    ID_LANG_ZH,
    ID_USER,
)
from weave.weave_byte_codec import (
    BYTE_OFFSET,
    ROLE_BOUNDARY_WS_PUNCT,
    ROLE_INTRA_UTF8_CONT,
    ROLE_INTRA_WORD_ASCII,
    ROLE_SPECIAL,
    ROLE_UTF8_LEAD_CHAR,
    ROLE_WORD_START_ASCII,
    SPECIAL_CUTOFF,
    VOCAB_SIZE_BYTE,
    WeaveByteCodec,
    classify_byte_roles,
)
from weave.cortex import compute_weave_cortex_accounting
from weave.weave_unified_eval import (
    LN2,
    _amp_dtype,
    _build_sensory_prefix_v24576,
    _fixed_windows,
    _resolve_blind_vault_dir,
    _resolve_eval_shard,
    concept_hit,
    cup_hit,
    load_unified_checkpoint,
    make_blind_cup_swaps,
)
from weave.weave_vocab_adapter import ensure_adapted_1d_shard


def _segment_utf8_words_from_byte_ids(seq_ids: np.ndarray) -> List[Tuple[int, int, str, bool]]:
    """Segments a 1D `V = 288` byte-ID sequence into true UTF-8 word/character spans.

    Returns a list of `(start_idx, end_idx, unit_key, is_content_unit)`:
      - Contiguous ASCII `[a-zA-Z0-9_]` runs -> lowercased EN word (`is_content_unit=True`)
      - Complete multi-byte UTF-8 CJK/Unicode char (`0xC0..0xF7` + continuation bytes `0x80..0xBF`) -> char (`is_content_unit=True` if not CJK punctuation)
      - Control tokens `< 32`, ASCII whitespace, punctuation -> glue (`is_content_unit=False`)
    """
    n = int(seq_ids.shape[0])
    spans: List[Tuple[int, int, str, bool]] = []
    i = 0
    while i < n:
        tid = int(seq_ids[i])
        if tid < SPECIAL_CUTOFF:
            spans.append((i, i + 1, f"<sp:{tid}>", False))
            i += 1
            continue
        b = tid - BYTE_OFFSET
        # ASCII alphanumeric word run
        if (48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122) or (b == 95):
            j = i + 1
            buf = [b]
            while j < n:
                tj = int(seq_ids[j])
                if tj < SPECIAL_CUTOFF:
                    break
                bj = tj - BYTE_OFFSET
                if (48 <= bj <= 57) or (65 <= bj <= 90) or (97 <= bj <= 122) or (bj == 95):
                    buf.append(bj)
                    j += 1
                else:
                    break
            word = bytes(buf).decode("ascii", errors="ignore").lower()
            spans.append((i, j, word, True))
            i = j
            continue
        # Multi-byte UTF-8 sequence (lead byte 0xC0..0xF7)
        if 0xC0 <= b <= 0xF7:
            exp_len = 2 if b < 0xE0 else (3 if b < 0xF0 else 4)
            j = i + 1
            buf = [b]
            while j < n and len(buf) < exp_len:
                tj = int(seq_ids[j])
                if tj < SPECIAL_CUTOFF:
                    break
                bj = tj - BYTE_OFFSET
                if 0x80 <= bj <= 0xBF:
                    buf.append(bj)
                    j += 1
                else:
                    break
            ch = bytes(buf).decode("utf-8", errors="replace")
            # CJK/Unicode punctuation vs content character
            is_punct = (len(ch) == 1) and (ch in "，。！？、；：“”‘’（）《》【】—…·　")
            spans.append((i, j, ch, not is_punct))
            i = j
            continue
        # Stray continuation byte or ASCII whitespace/punctuation
        spans.append((i, i + 1, chr(b) if b < 128 else f"<0x{b:02x}>", False))
        i += 1
    return spans


def get_top_function_units_byte(ref_arr: np.ndarray, top_k: int = 80) -> set[str]:
    """Extracts top-K frequent UTF-8 words/chars (function/glue units) from the reference train byte shard."""
    sample = np.asarray(ref_arr[: min(1_500_000, int(ref_arr.shape[0]))], dtype=np.int32)
    spans = _segment_utf8_words_from_byte_ids(sample)
    cnt = Counter(u for _, _, u, is_c in spans if is_c)
    return {u for u, _ in cnt.most_common(top_k)}


def classify_byte_sequence_buckets(
    x_np: np.ndarray,
    y_np: np.ndarray,
    func_units: set[str],
) -> np.ndarray:
    """Classifies every predicted byte `(b, t)` into mutually exclusive semantic buckets by UTF-8 word boundary:
      - `0`: `A1_induction`     (exact word-level bigram repeat of content word, or 3-gram copy)
      - `1`: `A2_entity_repeat` (repeated content word/char previously seen earlier in context)
      - `2`: `B1_first_content` (first-appearance content word/char in context)
      - `3`: `B2_syntax_glue`   (whitespace, punctuation, control tokens, or top function words)
    """
    B, L = x_np.shape
    bucket = np.full((B, L), 3, dtype=np.int8)
    for b in range(B):
        # Full sequence of length L+1: `[x[0], y[0], y[1], ..., y[L-1]]`
        full = np.empty((L + 1,), dtype=np.int32)
        full[0] = int(x_np[b, 0])
        full[1:] = y_np[b].astype(np.int32)
        spans = _segment_utf8_words_from_byte_ids(full)

        seen_units: set[str] = set()
        bigram_next: Dict[str, set[str]] = {}
        prev_unit: Optional[str] = None
        prev2_unit: Optional[str] = None
        trigram_seen: set[Tuple[str, str, str]] = set()

        for s0, s1, unit, is_content in spans:
            is_func = (not is_content) or (unit in func_units)
            # Determine word-level bucket for bytes predicting positions `t` where `y[t] == full[t+1]`
            if (not is_func) and (prev_unit is not None) and (unit in bigram_next.get(prev_unit, ())):
                bk = 0  # A1 exact induction copy
            elif is_func:
                if (prev2_unit is not None) and (prev_unit is not None) and ((prev2_unit, prev_unit, unit) in trigram_seen):
                    bk = 0
                else:
                    bk = 3  # B2 syntax/function glue
            elif unit in seen_units:
                bk = 1  # A2 entity/word repeat
            else:
                bk = 2  # B1 first-appearance content word

            # Assign bucket to every predicted byte index `t = pos - 1` inside `[s0, s1)`
            t_lo = max(0, s0 - 1)
            t_hi = min(L, s1 - 1)
            if t_hi > t_lo:
                bucket[b, t_lo:t_hi] = bk

            # Update causal history AFTER scoring this unit
            if prev_unit is not None:
                bigram_next.setdefault(prev_unit, set()).add(unit)
                if prev2_unit is not None:
                    trigram_seen.add((prev2_unit, prev_unit, unit))
            seen_units.add(unit)
            prev2_unit = prev_unit
            prev_unit = unit
    return bucket


@torch.no_grad()
def _eval_byte_nll_topk_and_ticks(
    model: nn.Module,
    xs: np.ndarray,
    ys: np.ndarray,
    device: torch.device,
    forced_ticks: Optional[int] = None,
    bsz: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluates per-byte `bits = ce / ln(2)`, `top1`, `top5`, and `exp_ticks` (`[N, L]`)."""
    model.eval()
    amp_dt = _amp_dtype(device)
    n_seq, seq_len = xs.shape
    bits = np.empty((n_seq, seq_len), dtype=np.float32)
    top1 = np.empty((n_seq, seq_len), dtype=bool)
    top5 = np.empty((n_seq, seq_len), dtype=bool)
    ticks = np.full((n_seq, seq_len), float(getattr(model.cfg, "max_ticks", 3)), dtype=np.float32)

    for i0 in range(0, n_seq, bsz):
        i1 = min(n_seq, i0 + bsz)
        xb = torch.from_numpy(xs[i0:i1]).to(device)
        yb = torch.from_numpy(ys[i0:i1]).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            logits, _ = model(xb, targets=None, forced_max_ticks=forced_ticks, use_turbo=False)
        lg = logits.float()
        nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)), yb.reshape(-1), reduction="none")
        bits[i0:i1] = (nll.view(i1 - i0, seq_len) / LN2).cpu().numpy()
        t5 = lg.topk(5, dim=-1).indices
        top1[i0:i1] = (t5[..., 0] == yb).cpu().numpy()
        top5[i0:i1] = (t5 == yb.unsqueeze(-1)).any(dim=-1).cpu().numpy()
        et = getattr(model, "last_exp_ticks_2d", None)
        if et is not None and tuple(et.shape) == (i1 - i0, seq_len):
            ticks[i0:i1] = et.float().cpu().numpy()
    return bits, top1, top5, ticks


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 4:
        return 0.0
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = math.sqrt(float((af * af).sum() * (bf * bf).sum()))
    if denom < 1e-12:
        return 0.0
    return float((af * bf).sum() / denom)


def _summarize_skimming_byte_anatomy(
    bits: np.ndarray,
    ticks: np.ndarray,
    roles: np.ndarray,
    valid: np.ndarray,
) -> Dict[str, Any]:
    """Dissects skimming tick allocation across intra-word bytes vs word-boundary/transition bytes."""
    ce = bits * float(LN2)

    def _pack(mask: np.ndarray) -> Dict[str, float]:
        m = mask & valid
        cnt = int(m.sum())
        if cnt == 0:
            return {"count": 0, "mean_ticks": 0.0, "pct_tick1": 0.0, "pct_tick3": 0.0, "bpb": 0.0, "corr_ticks_ce": 0.0}
        t_sub = ticks[m]
        b_sub = bits[m]
        c_sub = ce[m]
        return {
            "count": cnt,
            "mean_ticks": round(float(t_sub.mean()), 4),
            "pct_tick1": round(float((t_sub < 1.5).mean() * 100.0), 2),
            "pct_tick2": round(float(((t_sub >= 1.5) & (t_sub < 2.5)).mean() * 100.0), 2),
            "pct_tick3": round(float((t_sub >= 2.5).mean() * 100.0), 2),
            "bpb": round(float(b_sub.mean()), 4),
            "corr_ticks_ce": round(_pearson_corr(t_sub, c_sub), 4),
        }

    m_intra = (roles == ROLE_INTRA_WORD_ASCII) | (roles == ROLE_INTRA_UTF8_CONT)
    m_bound = (roles == ROLE_WORD_START_ASCII) | (roles == ROLE_UTF8_LEAD_CHAR) | (roles == ROLE_BOUNDARY_WS_PUNCT)
    intra_s = _pack(m_intra)
    bound_s = _pack(m_bound)
    return {
        "overall_text_bytes": _pack(roles != ROLE_SPECIAL),
        "intra_word_all": intra_s,
        "boundary_transition_all": bound_s,
        "delta_ticks_boundary_minus_intra": round(bound_s["mean_ticks"] - intra_s["mean_ticks"], 4),
        "delta_bpb_boundary_minus_intra": round(bound_s["bpb"] - intra_s["bpb"], 4),
        "by_role": {
            "intra_word_ascii": _pack(roles == ROLE_INTRA_WORD_ASCII),
            "intra_utf8_cont": _pack(roles == ROLE_INTRA_UTF8_CONT),
            "word_start_ascii": _pack(roles == ROLE_WORD_START_ASCII),
            "utf8_lead_char": _pack(roles == ROLE_UTF8_LEAD_CHAR),
            "ws_punct": _pack(roles == ROLE_BOUNDARY_WS_PUNCT),
        },
    }


# ==============================================================================
# RULER 1: Bilingual Byte-Stream UTF-8 Word-Boundary Bucket A/B + Skim Anatomy
# ==============================================================================
def eval_ruler1_byte_bucket_ab(
    model: nn.Module,
    data_root: Path,
    device: torch.device,
    seq_len: int = 1024,
    n_seqs: int = 128,
    bsz: int = 8,
    pos_warmup_bytes: int = 64,
) -> Dict[str, Any]:
    assert int(model.cfg.vocab_size) == VOCAB_SIZE_BYTE, f"Expected V=288, got {model.cfg.vocab_size}"
    out: Dict[str, Any] = {
        "seq_len_bytes": seq_len,
        "n_seqs": n_seqs,
        "pos_warmup_bytes": pos_warmup_bytes,
        "vocab_size": VOCAB_SIZE_BYTE,
        "bpb_formula": "byte_ce / ln(2) (exact 1.0 physical byte per token)",
    }
    splits = [
        (
            "en",
            _resolve_eval_shard(
                data_root,
                "stage2_embodied_narrative_tom/shards_u16_v24576/train_0000.npy",
                "stage2_narrative_tom/narrative/train_0000.npy",
            ),
            _resolve_eval_shard(
                data_root,
                "stage2_embodied_narrative_tom/shards_u16_v24576/val_0000.npy",
                "stage2_narrative_tom/narrative/val_0000.npy",
            ),
            26101,
        ),
        (
            "zh",
            _resolve_eval_shard(
                data_root,
                "stage2_embodied_narrative_tom/zh_public_domain_literary/shards_u16_v24576/train_0001.npy",
                "stage2_embodied_narrative_tom/zh_public_domain_literary/shards_u16_v24576/train_0000.npy",
                "stage2_narrative_tom/zh_literary/train_0000.npy",
            ),
            _resolve_eval_shard(
                data_root,
                "stage2_embodied_narrative_tom/zh_public_domain_literary/shards_u16_v24576/val_0001.npy",
                "stage2_embodied_narrative_tom/zh_public_domain_literary/shards_u16_v24576/val_0000.npy",
                "stage2_narrative_tom/zh_literary/val_0000.npy",
            ),
            26202,
        ),
    ]
    for lang, tr_p, va_p, seed in splits:
        if not va_p.is_file():
            alt = va_p.parent / "val_0000.npy"
            if alt.is_file():
                va_p = alt
            else:
                continue
        va_use = ensure_adapted_1d_shard(data_root, va_p, VOCAB_SIZE_BYTE, max_src_tokens=0)
        tr_use = ensure_adapted_1d_shard(data_root, tr_p, VOCAB_SIZE_BYTE, max_src_tokens=4_000_000) if tr_p.is_file() else va_use
        va_arr = np.load(va_use, mmap_mode="r")
        ref_arr = np.load(tr_use, mmap_mode="r")
        if int(va_arr.shape[0]) <= seq_len + 2:
            continue

        xs, ys = _fixed_windows(va_arr, n_seqs, seq_len, seed=seed)
        func_units = get_top_function_units_byte(ref_arr, top_k=80)
        buckets = classify_byte_sequence_buckets(xs, ys, func_units)
        roles = classify_byte_roles(xs, ys)

        bits_full, top1, top5, ticks_full = _eval_byte_nll_topk_and_ticks(model, xs, ys, device, forced_ticks=None, bsz=bsz)
        bits_t1, _, _, _ = _eval_byte_nll_topk_and_ticks(model, xs, ys, device, forced_ticks=1, bsz=bsz)

        valid = (xs != ID_EOS)
        text_only = valid & (ys >= SPECIAL_CUTOFF)
        pos_grid = np.broadcast_to(np.arange(seq_len)[None, :], (n_seqs, seq_len))
        m_warm = pos_grid >= pos_warmup_bytes

        def _stat(mask: np.ndarray) -> Dict[str, float]:
            m = mask & valid
            cnt = int(m.sum())
            if cnt == 0:
                return {"bytes": 0, "bpb": 0.0, "top1_pct": 0.0, "top5_pct": 0.0, "t1_bpb": 0.0, "multitick_gain_bpb": 0.0, "mean_ticks": 0.0}
            bpb_f = float(bits_full[m].mean())
            bpb_1 = float(bits_t1[m].mean())
            return {
                "bytes": cnt,
                "bpb": round(bpb_f, 4),
                "top1_pct": round(float(top1[m].mean() * 100.0), 2),
                "top5_pct": round(float(top5[m].mean() * 100.0), 2),
                "t1_bpb": round(bpb_1, 4),
                "multitick_gain_bpb": round(bpb_1 - bpb_f, 4),
                "mean_ticks": round(float(ticks_full[m].mean()), 4),
            }

        out[lang] = {
            "overall": _stat(np.ones_like(valid, dtype=bool)),
            "overall_text_bytes_only": _stat(text_only),
            "warm_overall": _stat(m_warm),
            "warm_A1_induction": _stat((buckets == 0) & m_warm),
            "warm_A2_entity_repeat": _stat((buckets == 1) & m_warm),
            "warm_B1_first_content": _stat((buckets == 2) & m_warm),
            "warm_B2_syntax_glue": _stat((buckets == 3) & m_warm),
            "skimming_byte_anatomy": _summarize_skimming_byte_anatomy(bits_full, ticks_full, roles, valid & m_warm),
        }
    return out


# ==============================================================================
# RULER 2: Dual-Horizon `O(1)` Long-Stream Extrapolation (`4K bytes` & `16K bytes`)
# ==============================================================================
@torch.no_grad()
def _eval_single_long_horizon_byte(
    model: nn.Module,
    va_arr: np.ndarray,
    device: torch.device,
    total_len: int,
    n_streams: int,
    horizons: List[Tuple[int, int]],
    seed: int,
    verify_o1: bool = False,
) -> Dict[str, Any]:
    model.eval()
    amp_dt = _amp_dtype(device)
    eff_len = min(int(total_len), max(256, int(va_arr.shape[0]) - 2))
    xs, ys = _fixed_windows(va_arr, n_streams, eff_len, seed=seed)

    bits_all = np.empty((n_streams, eff_len), dtype=np.float32)
    ticks_all = np.full((n_streams, eff_len), float(getattr(model.cfg, "max_ticks", 3)), dtype=np.float32)
    for i in range(n_streams):
        xb = torch.from_numpy(xs[i : i + 1]).to(device)
        yb = torch.from_numpy(ys[i : i + 1]).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            logits, _ = model(xb, targets=None, use_turbo=False)
        nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="none")
        bits_all[i] = (nll / LN2).cpu().numpy()
        et = getattr(model, "last_exp_ticks_2d", None)
        if et is not None and tuple(et.shape) == (1, eff_len):
            ticks_all[i] = et[0].float().cpu().numpy()

    o1_diff: Optional[float] = None
    if verify_o1:
        L_chk = min(64, eff_len)
        xb_chk = torch.from_numpy(xs[:1, :L_chk]).to(device)
        lg_par, _ = model.forward_reference(xb_chk, override_dtype=torch.float32)
        st = model.init_state(batch_size=1, device=device, dtype=torch.float32)
        lg_steps = []
        for t in range(L_chk):
            lgt, st, _ = model.forward_step(xb_chk[:, t], state=st, override_dtype=torch.float32)
            lg_steps.append(lgt)
        lg_st = torch.stack(lg_steps, dim=1)
        o1_diff = float((lg_par - lg_st).abs().max().item())

    valid = (xs != ID_EOS)
    segs: Dict[str, Dict[str, float]] = {}
    for s0, s1 in horizons:
        if s0 >= eff_len:
            break
        e1 = min(eff_len, s1)
        m = valid[:, s0:e1]
        b_sub = bits_all[:, s0:e1][m]
        t_sub = ticks_all[:, s0:e1][m]
        bpb_seg = float(b_sub.mean()) if b_sub.size > 0 else 0.0
        ce_mean = bpb_seg * float(LN2)
        segs[f"pos_{s0}_{e1 - 1}"] = {
            "bpb": round(bpb_seg, 4),
            "ce": round(ce_mean, 4),
            "ppl_per_byte": round(math.exp(min(15.0, ce_mean)), 3),
            "mean_ticks": round(float(t_sub.mean()), 4) if t_sub.size > 0 else 0.0,
        }
    keys = list(segs.keys())
    gain = round(segs[keys[0]]["bpb"] - segs[keys[-1]]["bpb"], 4) if len(keys) >= 2 else 0.0
    out: Dict[str, Any] = {
        "stream_len_bytes": eff_len,
        "n_streams": n_streams,
        "segments": segs,
        "long_context_gain_bpb_first_minus_last": gain,
    }
    if verify_o1:
        acct = compute_weave_cortex_accounting(model)
        out["memory_profile_kb"] = {
            "constant_o1_state_kb_at_4k_bytes": acct["decode_state_kb"],
            "constant_o1_state_kb_at_16k_bytes": acct["decode_state_kb"],
            "constant_o1_state_kb_at_128k_bytes": acct["decode_state_kb"],
            "actual_fp32_init_state_kb": acct["organ_state_kb"]["actual_fp32_init_state_kb"],
            "o1_forward_step_max_logit_diff_fp32": o1_diff,
        }
    return out


def eval_ruler2_byte_long_stream(
    model: nn.Module,
    data_root: Path,
    device: torch.device,
    n_streams_4k: int = 8,
    n_streams_16k: int = 4,
) -> Dict[str, Any]:
    va_p = _resolve_eval_shard(
        data_root,
        "stage2_embodied_narrative_tom/shards_u16_v24576/val_0000.npy",
        "stage2_narrative_tom/narrative/val_0000.npy",
    )
    if not va_p.is_file():
        return {"skipped": f"Missing {va_p}"}
    va_use = ensure_adapted_1d_shard(data_root, va_p, VOCAB_SIZE_BYTE, max_src_tokens=0)
    va_arr = np.load(va_use, mmap_mode="r")

    r_4k = _eval_single_long_horizon_byte(
        model,
        va_arr,
        device,
        total_len=4096,
        n_streams=n_streams_4k,
        horizons=[(0, 256), (256, 512), (512, 1024), (1024, 2048), (2048, 4096)],
        seed=264096,
        verify_o1=True,
    )
    r_16k = _eval_single_long_horizon_byte(
        model,
        va_arr,
        device,
        total_len=16384,
        n_streams=n_streams_16k,
        horizons=[(0, 1024), (1024, 2048), (2048, 4096), (4096, 8192), (8192, 16384)],
        seed=2616384,
        verify_o1=False,
    )
    return {
        "horizon_4k_bytes": r_4k,
        "horizon_16k_bytes_eq_4k_bpe": r_16k,
    }


# ==============================================================================
# RULER 3: Sealed `.blind_referee_vault` Embodied Feel + 4-Cup + ToM (V = 288)
# ==============================================================================
@torch.no_grad()
def greedy_decode_byte_o1(
    model: nn.Module,
    codec: WeaveByteCodec,
    prompts_ids: List[List[int]],
    vis_pulses: Optional[torch.Tensor],
    aud_pulses: Optional[torch.Tensor],
    vis_pos: int,
    aud_pos: int,
    device: torch.device,
    max_new_bytes: int = 40,
    forced_max_ticks: Optional[int] = None,
    bsz: int = 32,
) -> List[str]:
    """Pure `temperature=0` raw `argmax` `O(1)` `forward_step` byte-by-byte decoding (ZERO masks/penalties!)."""
    model.eval()
    amp_dt = _amp_dtype(device)
    d_sens = int(model.cfg.d_embed)
    replies: List[str] = []

    for i0 in range(0, len(prompts_ids), bsz):
        batch_p = prompts_ids[i0 : i0 + bsz]
        B = len(batch_p)
        vp_b = vis_pulses[i0 : i0 + bsz] if vis_pulses is not None else None
        ap_b = aud_pulses[i0 : i0 + bsz] if aud_pulses is not None else None
        gen_ids: List[List[int]] = [[] for _ in range(B)]

        max_p = max(len(p) for p in batch_p)
        if all(len(p) == max_p for p in batch_p):
            p_mat = torch.tensor(batch_p, device=device, dtype=torch.int64)
            ov = torch.zeros((B, max_p, d_sens), device=device, dtype=amp_dt)
            sm = torch.zeros((B, max_p), device=device, dtype=torch.float32)
            if vp_b is not None and vis_pos >= 0:
                ov[:, vis_pos : vis_pos + 8] = vp_b.to(device=device, dtype=amp_dt)
                sm[:, vis_pos : vis_pos + 8] = 1.0
            if ap_b is not None and aud_pos >= 0:
                ov[:, aud_pos : aud_pos + 4] = ap_b.to(device=device, dtype=amp_dt)
                sm[:, aud_pos : aud_pos + 4] = 1.0

            st = model.init_state(batch_size=B, device=device, dtype=amp_dt)
            lg_t = None
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                for t in range(max_p):
                    lg_t, st, _ = model.forward_step(
                        p_mat[:, t],
                        state=st,
                        sensory_override_t=ov[:, t],
                        sensory_mask_t=sm[:, t],
                        forced_max_ticks=forced_max_ticks,
                        override_dtype=amp_dt,
                    )
                done = torch.zeros((B,), device=device, dtype=torch.bool)
                for _ in range(max_new_bytes):
                    nxt = lg_t.argmax(dim=-1)
                    for b_k in range(B):
                        if not bool(done[b_k].item()):
                            tid = int(nxt[b_k].item())
                            if tid == ID_EOS:
                                done[b_k] = True
                            else:
                                gen_ids[b_k].append(tid)
                    if bool(done.all().item()):
                        break
                    lg_t, st, _ = model.forward_step(
                        nxt, state=st, forced_max_ticks=forced_max_ticks, override_dtype=amp_dt
                    )
        else:
            for b_k, p_seq in enumerate(batch_p):
                Lp = len(p_seq)
                pt = torch.tensor([p_seq], device=device, dtype=torch.int64)
                ov_k = torch.zeros((1, Lp, d_sens), device=device, dtype=amp_dt)
                sm_k = torch.zeros((1, Lp), device=device, dtype=torch.float32)
                if vp_b is not None and vis_pos >= 0 and vis_pos + 8 <= Lp:
                    ov_k[0, vis_pos : vis_pos + 8] = vp_b[b_k].to(device=device, dtype=amp_dt)
                    sm_k[0, vis_pos : vis_pos + 8] = 1.0
                if ap_b is not None and aud_pos >= 0 and aud_pos + 4 <= Lp:
                    ov_k[0, aud_pos : aud_pos + 4] = ap_b[b_k].to(device=device, dtype=amp_dt)
                    sm_k[0, aud_pos : aud_pos + 4] = 1.0
                st = model.init_state(batch_size=1, device=device, dtype=amp_dt)
                lg_t = None
                with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                    for t in range(Lp):
                        lg_t, st, _ = model.forward_step(
                            pt[:, t],
                            state=st,
                            sensory_override_t=ov_k[:, t],
                            sensory_mask_t=sm_k[:, t],
                            forced_max_ticks=forced_max_ticks,
                            override_dtype=amp_dt,
                        )
                    for _ in range(max_new_bytes):
                        nxt = lg_t.argmax(dim=-1)
                        tid = int(nxt[0].item())
                        if tid == ID_EOS:
                            break
                        gen_ids[b_k].append(tid)
                        lg_t, st, _ = model.forward_step(
                            nxt, state=st, forced_max_ticks=forced_max_ticks, override_dtype=amp_dt
                        )
        for g in gen_ids:
            replies.append(codec.decode_ids(g, skip_special_tokens=True))
    return replies


@torch.no_grad()
def eval_ruler3_byte_blind_vault_and_mind(
    model: nn.Module,
    data_root: Path,
    device: torch.device,
    max_per_split: Optional[int] = None,
    cup_n_per_lang: int = 24,
) -> Dict[str, Any]:
    model.eval()
    codec = WeaveByteCodec()
    amp_dt = _amp_dtype(device)
    vault_dir = _resolve_blind_vault_dir(data_root)
    stem = getattr(model, "sensory_stem", None)
    out: Dict[str, Any] = {}

    if stem is not None and (vault_dir / "vault_manifest.json").is_file():
        manifest = json.loads((vault_dir / "vault_manifest.json").read_text())
        rng_shuf = np.random.default_rng(2026999)

        for split_key, npz_name, meta_key in (
            ("visual_unseen", "blind_visual.npz", "visual_meta"),
            ("visual_ood_food101", "blind_visual_ood.npz", "visual_ood_meta"),
        ):
            if (vault_dir / npz_name).is_file() and meta_key in manifest:
                z_vis = np.load(vault_dir / npz_name)
                vp_arr, vf_arr = z_vis["periph_u8"], z_vis["fovea_u8"]
                v_meta = manifest[meta_key]
                if max_per_split is not None:
                    n_v = min(len(v_meta), int(max_per_split))
                    vp_arr, vf_arr, v_meta = vp_arr[:n_v], vf_arr[:n_v], v_meta[:n_v]

                sp_t = torch.from_numpy(vp_arr).to(device=device, dtype=torch.float32) * (1.0 / 255.0)
                sf_t = torch.from_numpy(vf_arr).to(device=device, dtype=torch.float32) * (1.0 / 255.0)
                pp, fp = stem.retina.encode_still(sp_t, sf_t)
                vis_pulses = torch.cat([pp, fp], dim=1).to(dtype=amp_dt)
                vis_shuf = vis_pulses[torch.from_numpy(rng_shuf.permutation(len(v_meta))).to(device)]

                pref_v, vp_pos, ap_pos = _build_sensory_prefix_v24576(True, False)
                q_en = pref_v + [ID_LANG_EN, ID_USER] + codec.encode_text("What is this?") + [ID_ASSISTANT]
                q_zh = pref_v + [ID_LANG_ZH, ID_USER] + codec.encode_text("这是什么？") + [ID_ASSISTANT]

                rep_en = greedy_decode_byte_o1(model, codec, [q_en] * len(v_meta), vis_pulses, None, vp_pos, ap_pos, device, max_new_bytes=40)
                rep_zh = greedy_decode_byte_o1(model, codec, [q_zh] * len(v_meta), vis_pulses, None, vp_pos, ap_pos, device, max_new_bytes=40)
                shf_en = greedy_decode_byte_o1(model, codec, [q_en] * len(v_meta), vis_shuf, None, vp_pos, ap_pos, device, max_new_bytes=40)

                hits_en = [concept_hit(r, m["category"], "en", m["en"]) for r, m in zip(rep_en, v_meta)]
                hits_zh = [concept_hit(r, m["category"], "zh", m["zh"]) for r, m in zip(rep_zh, v_meta)]
                hits_sh = [concept_hit(r, m["category"], "en", m["en"]) for r, m in zip(shf_en, v_meta)]
                en_pct = round(float(np.mean(hits_en) * 100.0), 2)
                zh_pct = round(float(np.mean(hits_zh) * 100.0), 2)
                sh_pct = round(float(np.mean(hits_sh) * 100.0), 2)
                out[split_key] = {
                    "n": len(v_meta),
                    "en_acc_pct": en_pct,
                    "zh_acc_pct": zh_pct,
                    "both_right_pct": round(float(np.mean([a and b for a, b in zip(hits_en, hits_zh)]) * 100.0), 2),
                    "shuffled_en_acc_pct": sh_pct,
                    "delta_visual_feel_pct": round(en_pct - sh_pct, 2),
                }

        if (vault_dir / "blind_audio.npz").is_file():
            z_aud = np.load(vault_dir / "blind_audio.npz")
            a_sp, a_dt = z_aud["audio_spec_f16"], z_aud["audio_dts_f16"]
            a_meta = manifest["audio_meta"]
            if max_per_split is not None:
                n_a = min(len(a_meta), int(max_per_split))
                a_sp, a_dt, a_meta = a_sp[:n_a], a_dt[:n_a], a_meta[:n_a]
            aud_pulses = stem.audio_enc(
                torch.from_numpy(a_sp.astype(np.float32)).to(device),
                torch.from_numpy(a_dt.astype(np.float32)).to(device),
            ).to(dtype=amp_dt)
            aud_shuf = aud_pulses[torch.from_numpy(rng_shuf.permutation(len(a_meta))).to(device)]
            pref_a, vp_pos, ap_pos = _build_sensory_prefix_v24576(False, True)
            q_en = pref_a + [ID_LANG_EN, ID_USER] + codec.encode_text("What sound is this?") + [ID_ASSISTANT]
            q_zh = pref_a + [ID_LANG_ZH, ID_USER] + codec.encode_text("这是什么声音？") + [ID_ASSISTANT]

            rep_en = greedy_decode_byte_o1(model, codec, [q_en] * len(a_meta), None, aud_pulses, vp_pos, ap_pos, device, max_new_bytes=40)
            rep_zh = greedy_decode_byte_o1(model, codec, [q_zh] * len(a_meta), None, aud_pulses, vp_pos, ap_pos, device, max_new_bytes=40)
            shf_en = greedy_decode_byte_o1(model, codec, [q_en] * len(a_meta), None, aud_shuf, vp_pos, ap_pos, device, max_new_bytes=40)

            a_cats = [m["category"] if str(m["category"]).startswith("sound:") else f"sound:{m['category']}" for m in a_meta]
            hits_en = [concept_hit(r, c, "en", m["en"]) for r, c, m in zip(rep_en, a_cats, a_meta)]
            hits_zh = [concept_hit(r, c, "zh", m["zh"]) for r, c, m in zip(rep_zh, a_cats, a_meta)]
            hits_sh = [concept_hit(r, c, "en", m["en"]) for r, c, m in zip(shf_en, a_cats, a_meta)]
            en_pct = round(float(np.mean(hits_en) * 100.0), 2)
            sh_pct = round(float(np.mean(hits_sh) * 100.0), 2)
            out["audio_unseen"] = {
                "n": len(a_meta),
                "en_acc_pct": en_pct,
                "zh_acc_pct": round(float(np.mean(hits_zh) * 100.0), 2),
                "shuffled_en_acc_pct": sh_pct,
                "delta_audio_feel_pct": round(en_pct - sh_pct, 2),
            }

        if (vault_dir / "blind_action.npz").is_file():
            z_act = np.load(vault_dir / "blind_action.npz")
            ac_v, ac_sp, ac_dt = z_act["video_u8"], z_act["audio_spec_f16"], z_act["audio_dts_f16"]
            ac_meta = manifest["action_meta"]
            if max_per_split is not None:
                n_c = min(len(ac_meta), int(max_per_split))
                ac_v, ac_sp, ac_dt, ac_meta = ac_v[:n_c], ac_sp[:n_c], ac_dt[:n_c], ac_meta[:n_c]
            vv_t = torch.from_numpy(ac_v).to(device=device, dtype=torch.float32) * (1.0 / 255.0)
            vp_p, vf_p = stem.retina.encode_video(vv_t)
            vis_av = torch.cat([vp_p, vf_p], dim=1).to(dtype=amp_dt)
            aud_av = stem.audio_enc(
                torch.from_numpy(ac_sp.astype(np.float32)).to(device),
                torch.from_numpy(ac_dt.astype(np.float32)).to(device),
            ).to(dtype=amp_dt)
            perm_c = torch.from_numpy(rng_shuf.permutation(len(ac_meta))).to(device)
            pref_av, vp_pos, ap_pos = _build_sensory_prefix_v24576(True, True)
            q_en = pref_av + [ID_LANG_EN, ID_USER] + codec.encode_text("What happened?") + [ID_ASSISTANT]
            q_zh = pref_av + [ID_LANG_ZH, ID_USER] + codec.encode_text("发生了什么？") + [ID_ASSISTANT]

            rep_full = greedy_decode_byte_o1(model, codec, [q_en] * len(ac_meta), vis_av, aud_av, vp_pos, ap_pos, device, max_new_bytes=40)
            rep_zh = greedy_decode_byte_o1(model, codec, [q_zh] * len(ac_meta), vis_av, aud_av, vp_pos, ap_pos, device, max_new_bytes=40)
            rep_shuf = greedy_decode_byte_o1(model, codec, [q_en] * len(ac_meta), vis_av[perm_c], aud_av[perm_c], vp_pos, ap_pos, device, max_new_bytes=40)
            ac_cats = [m["category"] if str(m["category"]).startswith("action:") else f"action:{m['category']}" for m in ac_meta]
            hits_f = [concept_hit(r, c, "en", m["en"]) for r, c, m in zip(rep_full, ac_cats, ac_meta)]
            hits_zh = [concept_hit(r, c, "zh", m["zh"]) for r, c, m in zip(rep_zh, ac_cats, ac_meta)]
            hits_s = [concept_hit(r, c, "en", m["en"]) for r, c, m in zip(rep_shuf, ac_cats, ac_meta)]
            f_pct = round(float(np.mean(hits_f) * 100.0), 2)
            s_pct = round(float(np.mean(hits_s) * 100.0), 2)
            out["action_physics_unseen"] = {
                "n": len(ac_meta),
                "en_acc_pct": f_pct,
                "zh_acc_pct": round(float(np.mean(hits_zh) * 100.0), 2),
                "shuffled_en_acc_pct": s_pct,
                "delta_action_feel_pct": round(f_pct - s_pct, 2),
            }
    else:
        out["embodied_vault_note"] = "Skipped (sensory_stem disabled or .blind_referee_vault absent)"

    # 3B. Multi-Step 4-Cup Swaps (K=2, 3, 4, 6) + Sally-Anne ToM (1024 bytes ≈ 256 BPE tokens)
    cup_res: Dict[str, Any] = {}
    for k in (2, 3, 4, 6):
        eps = make_blind_cup_swaps(k, n_per_lang=cup_n_per_lang, seed=999126)
        p_ids = [
            [(ID_LANG_ZH if e["lang"] == "zh" else ID_LANG_EN), ID_USER] + codec.encode_text(e["q"]) + [ID_ASSISTANT]
            for e in eps
        ]
        reps = greedy_decode_byte_o1(model, codec, p_ids, None, None, -1, -1, device, max_new_bytes=24)
        hits = [cup_hit(r, e["lang"], e["gt"]) for r, e in zip(reps, eps)]
        cup_res[f"K={k}"] = {"acc_pct": round(float(np.mean(hits) * 100.0), 2), "n": len(eps)}
    out["multi_step_cup_swaps_4cup"] = cup_res

    tom_val_p = _resolve_eval_shard(
        data_root,
        "stage2_embodied_narrative_tom/tom_clean/shards_u16_v24576/val_0000.npy",
        "stage2_narrative_tom/tom/val_0000.npy",
    )
    if tom_val_p.is_file():
        tom_use = ensure_adapted_1d_shard(data_root, tom_val_p, VOCAB_SIZE_BYTE, max_src_tokens=0)
        tom_arr = np.load(tom_use, mmap_mode="r")
        if int(tom_arr.shape[0]) > 1030:
            tx, ty = _fixed_windows(tom_arr, 64, 1024, seed=26777)
            t_bits, t_top1, _, t_ticks = _eval_byte_nll_topk_and_ticks(model, tx, ty, device, forced_ticks=None, bsz=8)
            t1_bits, _, _, _ = _eval_byte_nll_topk_and_ticks(model, tx, ty, device, forced_ticks=1, bsz=8)
            m_t = (tx != ID_EOS)
            t_bpb = float(t_bits[m_t].mean())
            t1_bpb = float(t1_bits[m_t].mean())
            t_roles = classify_byte_roles(tx, ty)
            out["sally_anne_tom_val"] = {
                "seq_len_bytes": 1024,
                "tom_val_bpb": round(t_bpb, 4),
                "tom_val_top1_pct": round(float(t_top1[m_t].mean() * 100.0), 2),
                "tom_t1_bpb": round(t1_bpb, 4),
                "tom_multitick_gain_bpb": round(t1_bpb - t_bpb, 4),
                "tom_mean_ticks": round(float(t_ticks[m_t].mean()), 4),
                "tom_skimming_byte_anatomy": _summarize_skimming_byte_anatomy(t_bits, t_ticks, t_roles, m_t),
            }
    return out


def run_full_byte_yardstick(
    model: nn.Module,
    data_root: Path,
    device: torch.device,
    short_seq_len_bytes: int = 1024,
    short_n_seqs: int = 128,
    n_streams_4k: int = 8,
    n_streams_16k: int = 4,
    vault_max_per_split: Optional[int] = None,
    cup_n_per_lang: int = 24,
) -> Dict[str, Any]:
    r1_1024 = eval_ruler1_byte_bucket_ab(
        model, Path(data_root), device, seq_len=short_seq_len_bytes, n_seqs=short_n_seqs, pos_warmup_bytes=64
    )
    r1_256 = eval_ruler1_byte_bucket_ab(
        model, Path(data_root), device, seq_len=256, n_seqs=short_n_seqs, pos_warmup_bytes=16
    )
    r2 = eval_ruler2_byte_long_stream(
        model, Path(data_root), device, n_streams_4k=n_streams_4k, n_streams_16k=n_streams_16k
    )
    r3 = eval_ruler3_byte_blind_vault_and_mind(
        model, Path(data_root), device, max_per_split=vault_max_per_split, cup_n_per_lang=cup_n_per_lang
    )
    return {
        "architecture": "WeaveCortex_Byte_V288",
        "vocab_size": int(model.cfg.vocab_size),
        "total_params": int(sum(p.numel() for p in model.parameters())),
        "ruler1_byte_1024_bucket_ab": r1_1024,
        "ruler1_byte_256_coldstart": r1_256,
        "ruler2_byte_long_stream_o1": r2,
        "ruler3_byte_blind_vault_and_mind": r3,
    }
