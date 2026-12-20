r"""`weave/weave_unified_eval.py` — **Unified Standard Family 3-Ruler Evaluation Yardstick (`1M..184M`, `v24576`)**.

Evaluates ANY `1m / 5m / 10m / 30m / 184m` `WeavePureV2` or `ModernGPT+YaRN` model or checkpoint under the
exact same zero-cheat, coach-blind 3-Ruler Yardstick:

  - **Ruler 1 (Short-Window Surgical Bucket A/B Dissection, `EN + ZH`)**:
      Exact `v24576` ByteLevel BPE byte table (`special_cutoff = 32`); decomposes validation BPB into
      `A1` (exact induction copy), `A2` (entity repeat), `B1` (first-appearance content words), and
      `B2` (syntax/function glue), plus `Multi-Tick Net Gain (T=1 -> T=T*)`.
  - **Ruler 2 (Zero-Shot Long-Stream `O(1)` Extrapolation `L = 256 -> 512 -> 1,024 -> 2,048 -> 4,096`)**:
      Continuous unseen narrative stream BPB / PPL across 5 context horizons + `long_context_gain_bpb` +
      constant `O(1)` `decode_state_kb` vs `O(L)` `kv_cache_kb`.
  - **Ruler 3 (Sealed `.blind_referee_vault` Embodied Sensory Feel + Multi-Step Mind/State Tracking)**:
      Pure `temperature=0` raw `argmax` greedy generation (`O(1)` `forward_step` on Weave, ZERO repetition
      penalty, ZERO vocab mask) on unseen Visual (`45` cls + `Food-101` OOD), Audio (`21` cls), and `8`-frame
      Action (`8` verbs + Muted/Blindfolded) with Shuffled-Media Anti-Cheat Controls (`ΔFeel = Real - Shuffled`),
      plus Bilingual Multi-Step `4`-Cup State Tracking (`K in {2, 3, 4, 6}`) & `tom_clean` Theory-of-Mind BPB!
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from experiments.train_184m_gpt_yarn_ddp import ModernGPTYaRN, ModernGPTYaRNConfig
from experiments.train_weave_ddp import (
    ID_ASSISTANT,
    ID_AUDIO,
    ID_EOS,
    ID_EVENT_END,
    ID_EVENT_START,
    ID_FOVEA,
    ID_LANG_EN,
    ID_LANG_ZH,
    ID_MISSING_AUDIO,
    ID_MISSING_VISION,
    ID_PAD,
    ID_PERIPH,
    ID_STAGE1,
    ID_USER,
    ID_VISION,
)
from weave.cortex import (
    N_AUDIO_PULSES,
    N_FOVEA_PULSES,
    N_PERIPH_PULSES,
    WeaveCortex,
    WeaveCortexConfig,
    compute_weave_cortex_accounting,
)
from weave.weave_vocab_adapter import ensure_adapted_1d_shard, load_tokenizer_for_vocab

LN2 = math.log(2.0)


def _resolve_eval_shard(data_root: Path, *rel_candidates: str) -> Path:
    for rel in rel_candidates:
        p = Path(data_root) / rel
        if p.is_file():
            return p
    return Path(data_root) / rel_candidates[0]


def _resolve_blind_vault_dir(data_root: Path) -> Path:
    cands = [
        Path(data_root) / ".blind_referee_vault",
        Path(__file__).resolve().parents[1] / "data_world" / ".blind_referee_vault",
    ]
    return next((d for d in cands if (d / "vault_manifest.json").is_file()), cands[0])


def detect_special_cutoff(tok: Tokenizer) -> int:
    """Auto-detects contiguous leading special token cutoff (`24` for v12288, `32` for v24576)."""
    added = tok.get_added_tokens_decoder()
    if not added:
        return 32 if tok.get_vocab_size() >= 24576 else 24
    cutoff = 0
    while cutoff in added:
        cutoff += 1
    return max(cutoff, 24)


def build_token_byte_lengths(tok: Tokenizer, vocab_size: int, special_cutoff: Optional[int] = None) -> np.ndarray:
    """Builds exact raw BPE UTF-8 byte lengths per token ID (`tid < special_cutoff` -> 1 structural byte).
    For ByteLevel BPE tokens (`tokenizer_bilingual_v24576`), uses `len(tok.id_to_token(tid))` so split
    multi-byte UTF-8 continuation tokens count their true raw byte length instead of `U+FFFD` (3 bytes)."""
    sc = detect_special_cutoff(tok) if special_cutoff is None else int(special_cutoff)
    is_byte_level = (tok.decoder is not None and "ByteLevel" in type(tok.decoder).__name__)
    byte_lens = np.ones((vocab_size,), dtype=np.float32)
    for tid in range(vocab_size):
        if tid < sc:
            byte_lens[tid] = 1.0
        else:
            raw_tok = tok.id_to_token(tid)
            if is_byte_level and raw_tok is not None and len(raw_tok) > 0:
                byte_lens[tid] = float(len(raw_tok))
            else:
                s = tok.decode([tid], skip_special_tokens=False)
                byte_lens[tid] = float(max(1, len(s.encode("utf-8"))))
    return byte_lens


def get_top_function_punct_ids(arr: np.ndarray, top_k: int = 80, special_cutoff: int = 32) -> set[int]:
    sample = arr[: min(2_000_000, arr.size)]
    cnt = Counter(int(x) for x in sample.tolist() if int(x) >= special_cutoff)
    return {tid for tid, _ in cnt.most_common(top_k)}


def classify_sequence_tokens(
    x_np: np.ndarray,
    y_np: np.ndarray,
    func_ids: set[int],
    rare_ids: set[int],
    special_cutoff: int = 32,
) -> Dict[str, np.ndarray]:
    """Exact classification of every `(b, t)` prediction into mutually exclusive A1, A2, B1, B2."""
    B, L = x_np.shape
    bucket = np.zeros((B, L), dtype=np.int8)
    ind_long = np.zeros((B, L), dtype=bool)
    b1_rare = np.zeros((B, L), dtype=bool)
    for b in range(B):
        xb = x_np[b]
        yb = y_np[b]
        seen_tokens: set[int] = set()
        bigram_next: Dict[int, Dict[int, int]] = {}
        for t in range(L):
            cur_x = int(xb[t])
            tgt_y = int(yb[t])
            seen_tokens.add(cur_x)
            if t >= 1:
                prev_x = int(xb[t - 1])
                d_map = bigram_next.get(prev_x)
                if d_map is None:
                    bigram_next[prev_x] = {cur_x: t - 1}
                elif cur_x not in d_map:
                    d_map[cur_x] = t - 1

            prev_occ = bigram_next.get(cur_x)
            if tgt_y >= special_cutoff and prev_occ is not None and (tgt_y in prev_occ) and (tgt_y not in func_ids):
                bucket[b, t] = 0
                if (t - prev_occ[tgt_y]) > 16:
                    ind_long[b, t] = True
            elif tgt_y < special_cutoff or (tgt_y in func_ids):
                is_3gram_copy = False
                if t >= 2 and tgt_y >= special_cutoff:
                    p1 = int(xb[t - 1])
                    for k in range(1, t):
                        if int(xb[k - 1]) == p1 and int(xb[k]) == cur_x and int(xb[k + 1]) == tgt_y:
                            is_3gram_copy = True
                            if (t - k) > 16:
                                ind_long[b, t] = True
                            break
                bucket[b, t] = 0 if is_3gram_copy else 3
            elif tgt_y in seen_tokens:
                bucket[b, t] = 1
            else:
                bucket[b, t] = 2
                if tgt_y in rare_ids:
                    b1_rare[b, t] = True
    return {"bucket": bucket, "ind_long": ind_long, "b1_rare": b1_rare}


EN_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "airplane": ("airplane", "plane", "jet", "aircraft"),
    "apple": ("apple",),
    "backpack": ("backpack", "bag", "pack"),
    "ball": ("ball", "soccer", "basketball", "tennis", "baseball"),
    "banana": ("banana",),
    "bear": ("bear",),
    "bed": ("bed",),
    "bicycle": ("bicycle", "bike", "cycle"),
    "bird": ("bird", "duck", "owl", "eagle", "pigeon"),
    "boat": ("boat", "ship", "kayak", "canoe"),
    "book": ("book",),
    "bottle": ("bottle",),
    "bowl": ("bowl",),
    "broccoli": ("broccoli",),
    "bus": ("bus",),
    "cake": ("cake", "cupcake"),
    "car": ("car", "auto", "sedan", "suv"),
    "carrot": ("carrot",),
    "cat": ("cat", "kitten", "kitty"),
    "chair": ("chair", "stool", "seat"),
    "clock": ("clock", "watch"),
    "cow": ("cow", "cattle", "bull", "calf"),
    "cup": ("cup", "mug", "glass"),
    "dog": ("dog", "puppy", "hound"),
    "donut": ("donut", "doughnut"),
    "elephant": ("elephant",),
    "fork": ("fork",),
    "giraffe": ("giraffe",),
    "hamburger": ("hamburger", "burger"),
    "horse": ("horse", "pony"),
    "ice_cream": ("ice cream", "icecream", "gelato", "cone"),
    "motorcycle": ("motorcycle", "motorbike", "moped", "scooter"),
    "orange": ("orange", "tangerine", "citrus"),
    "phone": ("phone", "cellphone", "mobile", "smartphone"),
    "pizza": ("pizza",),
    "sandwich": ("sandwich", "sub"),
    "scissors": ("scissors", "scissor"),
    "sheep": ("sheep", "lamb"),
    "spoon": ("spoon",),
    "teddy_bear": ("teddy", "stuffed bear", "plush"),
    "toothbrush": ("toothbrush", "brush"),
    "train": ("train", "locomotive"),
    "truck": ("truck", "pickup", "lorry"),
    "umbrella": ("umbrella",),
    "zebra": ("zebra",),
    "sushi": ("sushi", "maki", "nigiri"),
    "waffles": ("waffle", "waffles"),
    "french_fries": ("fries", "french fries", "fry"),
    "sound:airplane": ("airplane", "plane", "jet"),
    "sound:baby_crying": ("baby", "cry", "crying"),
    "sound:bell": ("bell", "chime", "ring"),
    "sound:bird_chirping": ("bird", "chirp", "tweet"),
    "sound:car_horn": ("horn", "honk", "car"),
    "sound:cat_meowing": ("cat", "meow", "meowing"),
    "sound:clapping": ("clap", "clapping", "applause"),
    "sound:clock_ticking": ("clock", "tick", "ticking"),
    "sound:coughing": ("cough", "coughing"),
    "sound:dog_barking": ("dog", "bark", "barking"),
    "sound:drum": ("drum", "drumming"),
    "sound:fire": ("fire", "crackle", "crackling", "flame"),
    "sound:footsteps": ("footstep", "footsteps", "step", "walk", "walking"),
    "sound:glass_breaking": ("glass", "break", "breaking", "shatter"),
    "sound:knocking": ("knock", "knocking", "door"),
    "sound:laughing": ("laugh", "laughing", "giggle"),
    "sound:rain": ("rain", "raining", "raindrop"),
    "sound:thunder": ("thunder", "storm"),
    "sound:train": ("train",),
    "sound:water": ("water", "splash", "pour", "pouring", "stream", "wave"),
    "sound:wind": ("wind", "breeze", "blowing"),
    "action:broke": ("broke", "break", "broken", "shatter", "cracked"),
    "action:bounced": ("bounce", "bounced", "hop", "rebound"),
    "action:fell": ("fell", "fall", "drop", "dropped", "slip"),
    "action:floated": ("float", "floated", "floating"),
    "action:melted": ("melt", "melted", "melting"),
    "action:rolled": ("roll", "rolled", "rolling"),
    "action:sank": ("sank", "sink", "sinking", "sunk"),
    "action:stopped": ("stop", "stopped", "still", "slow"),
}

ZH_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "airplane": ("飞机",),
    "apple": ("苹果",),
    "backpack": ("书包", "背包"),
    "ball": ("球",),
    "banana": ("香蕉",),
    "bear": ("熊",),
    "bed": ("床",),
    "bicycle": ("自行车", "单车", "脚踏车"),
    "bird": ("鸟", "小鸟"),
    "boat": ("船", "小船"),
    "book": ("书",),
    "bottle": ("瓶", "瓶子"),
    "bowl": ("碗",),
    "broccoli": ("西兰花", "花椰菜"),
    "bus": ("公交", "巴士", "大巴", "公共汽车"),
    "cake": ("蛋糕",),
    "car": ("汽车", "小车", "轿车", "车"),
    "carrot": ("胡萝卜", "萝卜"),
    "cat": ("猫",),
    "chair": ("椅", "凳"),
    "clock": ("钟", "表"),
    "cow": ("牛",),
    "cup": ("杯",),
    "dog": ("狗",),
    "donut": ("甜甜圈",),
    "elephant": ("大象", "象"),
    "fork": ("叉",),
    "giraffe": ("长颈鹿",),
    "hamburger": ("汉堡",),
    "horse": ("马",),
    "ice_cream": ("冰淇淋", "冰激凌", "雪糕"),
    "motorcycle": ("摩托",),
    "orange": ("橘子", "橙子", "柑橘"),
    "phone": ("手机", "电话"),
    "pizza": ("披萨", "比萨"),
    "sandwich": ("三明治",),
    "scissors": ("剪刀",),
    "sheep": ("羊",),
    "spoon": ("勺", "调羹"),
    "teddy_bear": ("泰迪", "毛绒熊", "小熊", "熊"),
    "toothbrush": ("牙刷",),
    "train": ("火车", "列车"),
    "truck": ("卡车", "货车"),
    "umbrella": ("伞",),
    "zebra": ("斑马",),
    "sushi": ("寿司",),
    "waffles": ("华夫",),
    "french_fries": ("薯条",),
    "sound:airplane": ("飞机",),
    "sound:baby_crying": ("哭", "宝宝"),
    "sound:bell": ("铃", "钟"),
    "sound:bird_chirping": ("鸟",),
    "sound:car_horn": ("喇叭", "鸣笛", "汽车"),
    "sound:cat_meowing": ("猫", "喵"),
    "sound:clapping": ("鼓掌", "拍手", "掌声"),
    "sound:clock_ticking": ("钟", "滴答", "表"),
    "sound:coughing": ("咳嗽", "咳"),
    "sound:dog_barking": ("狗", "汪"),
    "sound:drum": ("鼓",),
    "sound:fire": ("火", "燃烧"),
    "sound:footsteps": ("脚步", "走路"),
    "sound:glass_breaking": ("玻璃", "碎"),
    "sound:knocking": ("敲门", "敲"),
    "sound:laughing": ("笑",),
    "sound:rain": ("雨",),
    "sound:thunder": ("雷",),
    "sound:train": ("火车",),
    "sound:water": ("水", "海浪", "波浪"),
    "sound:wind": ("风",),
    "action:broke": ("碎", "破", "裂"),
    "action:bounced": ("弹", "跳"),
    "action:fell": ("掉", "落", "摔"),
    "action:floated": ("浮", "漂"),
    "action:melted": ("融", "化"),
    "action:rolled": ("滚",),
    "action:sank": ("沉",),
    "action:stopped": ("停", "刹"),
}

COLORS_BI = [
    ("red", "红"), ("blue", "蓝"), ("green", "绿"), ("yellow", "黄"),
    ("black", "黑"), ("white", "白"), ("orange", "橙"), ("purple", "紫"),
    ("pink", "粉"), ("brown", "棕"),
]
OBJS_BI = [
    ("ball", "球"), ("apple", "苹果"), ("key", "钥匙"), ("coin", "硬币"),
    ("star", "星星"), ("ring", "戒指"), ("toy", "玩具"), ("marble", "弹珠"),
]


def concept_hit(reply: str, cat: str, lang: str, fallback_text: str) -> bool:
    """Strict short-reply concept match (checks ONLY first 6 words EN / first 10 chars ZH!)."""
    s = reply.strip()
    if not s:
        return False
    if lang == "en":
        words = re.findall(r"[a-z]+", s.lower())[:6]
        window = " ".join(words)
        kws = EN_SYNONYMS.get(cat, (fallback_text.lower(),))
        return any(re.search(r"\b" + re.escape(k) + r"\b", window) or (k in window and len(k) >= 4) for k in kws)
    window = s[:10]
    kws = ZH_SYNONYMS.get(cat, (fallback_text,))
    return any(k in window for k in kws)


def make_blind_cup_swaps(k_swaps: int, n_per_lang: int, seed: int) -> List[Dict[str, Any]]:
    """Generates coach-blind 4-cup swap episodes (random chance = 25.0%) in EN and ZH."""
    rng = np.random.default_rng(seed + k_swaps * 1009)
    clean_items: List[Dict[str, Any]] = []
    for lang in ("en", "zh"):
        for _ in range(n_per_lang):
            c_idx = rng.choice(len(COLORS_BI), size=4, replace=False)
            cups = [COLORS_BI[int(i)] for i in c_idx]
            obj_en, obj_zh = OBJS_BI[int(rng.integers(0, len(OBJS_BI)))]
            init_pos = int(rng.integers(0, 4))
            pos = init_pos
            swap_strs_en, swap_strs_zh = [], []
            touched = False
            for s_i in range(k_swaps):
                if s_i == k_swaps - 1 and not touched:
                    a = pos
                    b = int(rng.choice([j for j in range(4) if j != a]))
                else:
                    a, b = [int(x) for x in rng.choice(4, size=2, replace=False)]
                swap_strs_en.append(f"Swap {cups[a][0]} and {cups[b][0]}.")
                swap_strs_zh.append(f"交换{cups[a][1]}杯和{cups[b][1]}杯。")
                if a == pos:
                    pos = b
                    touched = True
                elif b == pos:
                    pos = a
                    touched = True
            ans_en, ans_zh = cups[pos]
            if lang == "en":
                q = f"The {obj_en} is under the {cups[init_pos][0]} cup. " + " ".join(swap_strs_en) + f" Where is the {obj_en}?"
                gt = ans_en
            else:
                q = f"{obj_zh}在{cups[init_pos][1]}杯子下面。" + "".join(swap_strs_zh) + f"{obj_zh}在哪个杯子里？"
                gt = ans_zh
            clean_items.append({"lang": lang, "k": k_swaps, "q": q, "gt": gt, "cup_en": ans_en, "cup_zh": ans_zh})
    return clean_items


def cup_hit(reply: str, lang: str, gt: str) -> bool:
    s = reply.strip().lower() if lang == "en" else reply.strip()
    if not s:
        return False
    if lang == "en":
        w = re.findall(r"[a-z]+", s)[:4]
        return gt in w or (len(w) > 0 and gt in " ".join(w))
    return gt in s[:6]


def load_unified_checkpoint(ckpt_path: str | Path, device: torch.device) -> Tuple[nn.Module, bool, Dict[str, Any]]:
    """Loads ANY `1m..184m` `WeavePureV2` or `ModernGPTYaRN` checkpoint strictly from `ckpt['config']`."""
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Unified checkpoint not found: {p}")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    assert "config" in ck and "model_state_dict" in ck, f"Checkpoint {p} missing 'config' or 'model_state_dict'!"
    cfg_d = ck["config"]
    is_weave = ("n_endo_heads" in cfg_d) or ("k_grown_neurons" in cfg_d)
    if is_weave:
        valid_w = WeaveCortexConfig.__dataclass_fields__
        cfg = WeaveCortexConfig(**{k: v for k, v in cfg_d.items() if k in valid_w})
        assert cfg.d_pure_field == 0 and cfg.bionic_skim_eps == 0.0 and cfg.metabolic_spike_cost == 0.0
        model: nn.Module = WeaveCortex(cfg).to(device)
    else:
        valid_g = ModernGPTYaRNConfig.__dataclass_fields__
        cfg_g = ModernGPTYaRNConfig(**{k: v for k, v in cfg_d.items() if k in valid_g})
        model = ModernGPTYaRN(cfg_g).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    return model, is_weave, ck.get("meta", {})


def _amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    return torch.float32


# ==============================================================================
# RULER 1: Short-Window Bilingual (`EN + ZH`) Surgical Bucket A/B Dissection
# ==============================================================================
def _fixed_windows(arr: np.ndarray, n_seqs: int, seq_len: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    span = seq_len + 1
    max_off = max(1, int(arr.shape[0]) - span)
    xs = np.empty((n_seqs, seq_len), dtype=np.int64)
    ys = np.empty((n_seqs, seq_len), dtype=np.int64)
    for i in range(n_seqs):
        off = int(rng.integers(0, max_off))
        ch = arr[off : off + span].astype(np.int64)
        xs[i], ys[i] = ch[:-1], ch[1:]
    return xs, ys


@torch.no_grad()
def _eval_nll_and_topk(
    model: nn.Module,
    is_weave: bool,
    xs: np.ndarray,
    ys: np.ndarray,
    device: torch.device,
    forced_ticks: Optional[int] = None,
    bsz: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    amp_dt = _amp_dtype(device)
    n_seq, seq_len = xs.shape
    bits = np.empty((n_seq, seq_len), dtype=np.float32)
    top1 = np.empty((n_seq, seq_len), dtype=bool)
    top5 = np.empty((n_seq, seq_len), dtype=bool)
    for i0 in range(0, n_seq, bsz):
        i1 = min(n_seq, i0 + bsz)
        xb = torch.from_numpy(xs[i0:i1]).to(device)
        yb = torch.from_numpy(ys[i0:i1]).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            if is_weave:
                logits, _ = model(xb, targets=None, forced_max_ticks=forced_ticks, use_turbo=False)
            else:
                logits, _ = model(xb, targets=None)
        lg = logits.float()
        nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)), yb.reshape(-1), reduction="none")
        bits[i0:i1] = (nll.view(i1 - i0, seq_len) / LN2).cpu().numpy()
        t5 = lg.topk(5, dim=-1).indices
        top1[i0:i1] = (t5[..., 0] == yb).cpu().numpy()
        top5[i0:i1] = (t5 == yb.unsqueeze(-1)).any(dim=-1).cpu().numpy()
    return bits, top1, top5


def eval_ruler1_short_window_bucket_ab(
    model: nn.Module,
    is_weave: bool,
    data_root: Path,
    tok: Tokenizer,
    device: torch.device,
    seq_len: int = 256,
    n_seqs: int = 128,
    bsz: int = 16,
) -> Dict[str, Any]:
    vocab_size = int(model.cfg.vocab_size)
    sc = detect_special_cutoff(tok)
    byte_lens = build_token_byte_lengths(tok, vocab_size, special_cutoff=sc)

    out: Dict[str, Any] = {"seq_len": seq_len, "n_seqs": n_seqs, "special_cutoff": sc}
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
            alt_va = va_p.parent / "val_0000.npy"
            if alt_va.is_file():
                va_p = alt_va
            else:
                continue
        va_use = ensure_adapted_1d_shard(data_root, va_p, vocab_size, max_src_tokens=0)
        tr_use = ensure_adapted_1d_shard(data_root, tr_p, vocab_size, max_src_tokens=4_000_000) if tr_p.is_file() else va_use
        va_arr = np.load(va_use, mmap_mode="r")
        ref_arr = np.load(tr_use, mmap_mode="r")
        if int(va_arr.shape[0]) <= seq_len + 2:
            continue

        xs, ys = _fixed_windows(va_arr, n_seqs, seq_len, seed=seed)
        func_k = min(80, max(32, vocab_size // 40))
        func_ids = get_top_function_punct_ids(ref_arr, top_k=func_k, special_cutoff=sc)
        cnt = Counter(int(x) for x in ref_arr[: min(2_000_000, ref_arr.size)].tolist() if int(x) >= sc)
        top_common = {k for k, _ in cnt.most_common(min(1500, max(256, vocab_size // 2)))}
        rare_ids = {tid for tid in range(sc, vocab_size) if tid not in top_common}
        buckets = classify_sequence_tokens(xs, ys, func_ids, rare_ids, special_cutoff=sc)["bucket"]

        bits_full, top1, top5 = _eval_nll_and_topk(model, is_weave, xs, ys, device, forced_ticks=None, bsz=bsz)
        bits_t1 = (
            _eval_nll_and_topk(model, True, xs, ys, device, forced_ticks=1, bsz=bsz)[0]
            if is_weave
            else None
        )

        valid = (xs != ID_EOS)
        pos_grid = np.broadcast_to(np.arange(seq_len)[None, :], (n_seqs, seq_len))
        m_pos16 = pos_grid >= 16
        tok_bytes = byte_lens[ys].astype(np.float64)

        def _stat(mask: np.ndarray) -> Dict[str, float]:
            m = mask & valid
            denom_b = max(1.0, float(tok_bytes[m].sum()))
            bpb_f = float(bits_full[m].sum() / denom_b)
            res = {
                "tokens": int(m.sum()),
                "bpb": round(bpb_f, 4),
                "top1_pct": round(float(top1[m].mean() * 100.0), 2) if m.any() else 0.0,
                "top5_pct": round(float(top5[m].mean() * 100.0), 2) if m.any() else 0.0,
            }
            if bits_t1 is not None:
                bpb_1 = float(bits_t1[m].sum() / denom_b)
                res["t1_bpb"] = round(bpb_1, 4)
                res["multitick_gain_bpb"] = round(bpb_1 - bpb_f, 4)
            return res

        out[lang] = {
            "overall": _stat(np.ones_like(valid, dtype=bool)),
            "pos16_overall": _stat(m_pos16),
            "pos16_A1_induction": _stat((buckets == 0) & m_pos16),
            "pos16_A2_entity_repeat": _stat((buckets == 1) & m_pos16),
            "pos16_B1_first_content": _stat((buckets == 2) & m_pos16),
            "pos16_B2_syntax_glue": _stat((buckets == 3) & m_pos16),
        }
    return out


# ==============================================================================
# RULER 2: Zero-Shot `8x / 16x` Long-Stream `O(1)` Extrapolation (`L = 4,096`)
# ==============================================================================
@torch.no_grad()
def eval_ruler2_long_stream_extrapolation(
    model: nn.Module,
    is_weave: bool,
    data_root: Path,
    tok: Tokenizer,
    device: torch.device,
    total_len: int = 4096,
    n_streams: int = 8,
    verify_o1_step_stream: bool = True,
) -> Dict[str, Any]:
    model.eval()
    amp_dt = _amp_dtype(device)
    sc = detect_special_cutoff(tok)
    byte_lens = build_token_byte_lengths(tok, int(model.cfg.vocab_size), special_cutoff=sc)

    va_p = _resolve_eval_shard(
        data_root,
        "stage2_embodied_narrative_tom/shards_u16_v24576/val_0000.npy",
        "stage2_narrative_tom/narrative/val_0000.npy",
    )
    if not va_p.is_file():
        return {"skipped": f"Missing {va_p}"}
    va_use = ensure_adapted_1d_shard(data_root, va_p, int(model.cfg.vocab_size), max_src_tokens=0)
    va_arr = np.load(va_use, mmap_mode="r")
    eff_len = min(int(total_len), max(256, int(va_arr.shape[0]) - 2))
    xs, ys = _fixed_windows(va_arr, n_streams, eff_len, seed=264096)

    bits_all = np.empty((n_streams, eff_len), dtype=np.float32)
    for i in range(n_streams):
        xb = torch.from_numpy(xs[i : i + 1]).to(device)
        yb = torch.from_numpy(ys[i : i + 1]).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            if is_weave:
                logits, _ = model(xb, targets=None, use_turbo=False)
            else:
                logits, _ = model(xb, targets=None)
        nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="none")
        bits_all[i] = (nll / LN2).cpu().numpy()

    # Verify exact O(1) `forward_step` streaming state carry on a 64-token slice for WeavePureV2
    o1_stream_max_diff: Optional[float] = None
    if is_weave and verify_o1_step_stream:
        L_chk = min(64, eff_len)
        xb_chk = torch.from_numpy(xs[:1, :L_chk]).to(device)
        lg_par, _ = model.forward_reference(xb_chk, override_dtype=torch.float32)
        st = model.init_state(batch_size=1, device=device, dtype=torch.float32)
        lg_steps = []
        for t in range(L_chk):
            lgt, st, _ = model.forward_step(xb_chk[:, t], state=st, override_dtype=torch.float32)
            lg_steps.append(lgt)
        lg_st = torch.stack(lg_steps, dim=1)
        o1_stream_max_diff = float((lg_par - lg_st).abs().max().item())

    valid = (xs != ID_EOS)
    tok_bytes = byte_lens[ys].astype(np.float64)
    horizons = [(0, 256), (256, 512), (512, 1024), (1024, 2048), (2048, 4096)]
    segs: Dict[str, Dict[str, float]] = {}
    for s0, s1 in horizons:
        if s0 >= eff_len:
            break
        e1 = min(eff_len, s1)
        m = valid[:, s0:e1]
        b_sub = bits_all[:, s0:e1][m]
        by_sub = tok_bytes[:, s0:e1][m]
        ce_mean = float(b_sub.mean() * LN2) if b_sub.size > 0 else 0.0
        bpb_seg = float(b_sub.sum() / max(1.0, float(by_sub.sum())))
        segs[f"pos_{s0}_{e1 - 1}"] = {
            "bpb": round(bpb_seg, 4),
            "ce": round(ce_mean, 4),
            "ppl": round(math.exp(min(15.0, ce_mean)), 3),
        }

    first_key = "pos_0_255"
    last_key = list(segs.keys())[-1]
    gain_bpb = round(segs[first_key]["bpb"] - segs[last_key]["bpb"], 4) if first_key in segs else 0.0

    if is_weave:
        acct = compute_weave_cortex_accounting(model)
        mem_info = {
            "constant_o1_state_kb_at_1k": acct["decode_state_kb"],
            "constant_o1_state_kb_at_4k": acct["decode_state_kb"],
            "constant_o1_state_kb_at_32k": acct["decode_state_kb"],
            "actual_fp32_init_state_kb": acct["organ_state_kb"]["actual_fp32_init_state_kb"],
            "o1_forward_step_max_logit_diff_fp32": o1_stream_max_diff,
        }
    else:
        mem_info = {
            "kv_cache_kb_at_1k": model.kv_cache_kb(1024),
            "kv_cache_kb_at_4k": model.kv_cache_kb(4096),
            "kv_cache_kb_at_32k": model.kv_cache_kb(32768),
        }

    return {
        "stream_len": eff_len,
        "n_streams": n_streams,
        "segments": segs,
        "long_context_gain_bpb_first_minus_last": gain_bpb,
        "memory_profile_kb": mem_info,
    }


# ==============================================================================
# RULER 3: Sealed `.blind_referee_vault` Embodied Feel + Multi-Step Mind Exam
# ==============================================================================
def _build_sensory_prefix_v24576(has_vis: bool, has_aud: bool) -> Tuple[List[int], int, int]:
    toks = [ID_STAGE1, ID_EVENT_START]
    vp, ap = -1, -1
    if has_vis:
        toks.append(ID_VISION)
        vp = len(toks)
        toks.extend([ID_PERIPH] * N_PERIPH_PULSES)
        toks.extend([ID_FOVEA] * N_FOVEA_PULSES)
    else:
        toks.append(ID_MISSING_VISION)
    if has_aud:
        toks.append(ID_AUDIO)
        ap = len(toks)
        toks.extend([ID_AUDIO] * N_AUDIO_PULSES)
    else:
        toks.append(ID_MISSING_AUDIO)
    toks.append(ID_EVENT_END)
    return toks, vp, ap


@torch.no_grad()
def greedy_decode_unified(
    model: nn.Module,
    is_weave: bool,
    tok: Tokenizer,
    prompts_ids: List[List[int]],
    vis_pulses: Optional[torch.Tensor],
    aud_pulses: Optional[torch.Tensor],
    vis_pos: int,
    aud_pos: int,
    device: torch.device,
    max_new_tokens: int = 12,
    forced_max_ticks: Optional[int] = None,
    bsz: int = 32,
) -> List[str]:
    """Pure `temperature=0` raw `argmax` greedy generation (`O(1)` `forward_step` on `WeavePureV2`,
    ZERO repetition penalty, ZERO vocabulary masking!)."""
    model.eval()
    amp_dt = _amp_dtype(device)
    d_sens = int(model.cfg.d_embed if is_weave else model.cfg.d_sens)
    replies: List[str] = []

    for i0 in range(0, len(prompts_ids), bsz):
        batch_p = prompts_ids[i0 : i0 + bsz]
        B = len(batch_p)
        vp_b = vis_pulses[i0 : i0 + bsz] if vis_pulses is not None else None
        ap_b = aud_pulses[i0 : i0 + bsz] if aud_pulses is not None else None

        if is_weave:
            # Group by prompt length or run exact per-sample/batched `forward_step` O(1) decoding!
            max_p = max(len(p) for p in batch_p)
            gen_ids: List[List[int]] = [[] for _ in range(B)]
            # Fast exact O(1) streaming when all prompts in batch share length (true for modality probes!)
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
                    for _ in range(max_new_tokens):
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
                        for _ in range(max_new_tokens):
                            nxt = lg_t.argmax(dim=-1)
                            tid = int(nxt[0].item())
                            if tid == ID_EOS:
                                break
                            gen_ids[b_k].append(tid)
                            lg_t, st, _ = model.forward_step(
                                nxt, state=st, forced_max_ticks=forced_max_ticks, override_dtype=amp_dt
                            )
            for g in gen_ids:
                replies.append(tok.decode(g, skip_special_tokens=True))
        else:
            for b_k, p_seq in enumerate(batch_p):
                cur = list(p_seq)
                Lp = len(cur)
                gen: List[int] = []
                for _ in range(max_new_tokens):
                    xt = torch.tensor([cur], device=device, dtype=torch.int64)
                    ov = None
                    sm = None
                    if (vp_b is not None and vis_pos >= 0) or (ap_b is not None and aud_pos >= 0):
                        ov = torch.zeros((1, len(cur), d_sens), device=device, dtype=amp_dt)
                        sm = torch.zeros((1, len(cur)), device=device, dtype=torch.float32)
                        if vp_b is not None and vis_pos >= 0 and vis_pos + 8 <= Lp:
                            ov[0, vis_pos : vis_pos + 8] = vp_b[b_k].to(device=device, dtype=amp_dt)
                            sm[0, vis_pos : vis_pos + 8] = 1.0
                        if ap_b is not None and aud_pos >= 0 and aud_pos + 4 <= Lp:
                            ov[0, aud_pos : aud_pos + 4] = ap_b[b_k].to(device=device, dtype=amp_dt)
                            sm[0, aud_pos : aud_pos + 4] = 1.0
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                        lg, _ = model(xt, targets=None, sensory_override=ov, sensory_mask=sm)
                    tid = int(lg[0, -1].argmax().item())
                    if tid == ID_EOS:
                        break
                    gen.append(tid)
                    cur.append(tid)
                replies.append(tok.decode(gen, skip_special_tokens=True))
    return replies


@torch.no_grad()
def eval_ruler3_blind_vault_and_mind(
    model: nn.Module,
    is_weave: bool,
    data_root: Path,
    tok: Tokenizer,
    device: torch.device,
    max_per_split: Optional[int] = None,
    cup_n_per_lang: int = 24,
) -> Dict[str, Any]:
    model.eval()
    amp_dt = _amp_dtype(device)
    vault_dir = _resolve_blind_vault_dir(data_root)
    stem = getattr(model, "sensory_stem", None)
    out: Dict[str, Any] = {}

    # 3A. Sealed `.blind_referee_vault` Embodied Visual / Audio / Action Feel (when sensory_stem & vault present)
    if stem is not None and (vault_dir / "vault_manifest.json").is_file():
        manifest = json.loads((vault_dir / "vault_manifest.json").read_text())
        rng_shuf = np.random.default_rng(2026999)

        # Visual unseen + Food-101 OOD (exact Stage-1 training order: `<|event_end|> <|lang_*> <|user|> ... <|assistant|>`)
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
                shuf_perm = rng_shuf.permutation(len(v_meta))
                vis_shuf = vis_pulses[torch.from_numpy(shuf_perm).to(device)]

                pref_v, vp_pos, ap_pos = _build_sensory_prefix_v24576(True, False)
                q_en = pref_v + [ID_LANG_EN, ID_USER] + tok.encode("What is this?").ids + [ID_ASSISTANT]
                q_zh = pref_v + [ID_LANG_ZH, ID_USER] + tok.encode("这是什么？").ids + [ID_ASSISTANT]

                rep_en = greedy_decode_unified(model, is_weave, tok, [q_en] * len(v_meta), vis_pulses, None, vp_pos, ap_pos, device)
                rep_zh = greedy_decode_unified(model, is_weave, tok, [q_zh] * len(v_meta), vis_pulses, None, vp_pos, ap_pos, device)
                shf_en = greedy_decode_unified(model, is_weave, tok, [q_en] * len(v_meta), vis_shuf, None, vp_pos, ap_pos, device)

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

        # Audio unseen (avoid double `"sound:sound:"` prefix & match exact `[ID_LANG_*, ID_USER]` training order!)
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
            q_en = pref_a + [ID_LANG_EN, ID_USER] + tok.encode("What sound is this?").ids + [ID_ASSISTANT]
            q_zh = pref_a + [ID_LANG_ZH, ID_USER] + tok.encode("这是什么声音？").ids + [ID_ASSISTANT]

            rep_en = greedy_decode_unified(model, is_weave, tok, [q_en] * len(a_meta), None, aud_pulses, vp_pos, ap_pos, device)
            rep_zh = greedy_decode_unified(model, is_weave, tok, [q_zh] * len(a_meta), None, aud_pulses, vp_pos, ap_pos, device)
            shf_en = greedy_decode_unified(model, is_weave, tok, [q_en] * len(a_meta), None, aud_shuf, vp_pos, ap_pos, device)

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

        # Action 8-frame physics AV unseen (avoid double `"action:action:"` prefix & match `[ID_LANG_*, ID_USER]`!)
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
            q_en = pref_av + [ID_LANG_EN, ID_USER] + tok.encode("What happened?").ids + [ID_ASSISTANT]
            q_zh = pref_av + [ID_LANG_ZH, ID_USER] + tok.encode("发生了什么？").ids + [ID_ASSISTANT]

            rep_full = greedy_decode_unified(model, is_weave, tok, [q_en] * len(ac_meta), vis_av, aud_av, vp_pos, ap_pos, device)
            rep_zh = greedy_decode_unified(model, is_weave, tok, [q_zh] * len(ac_meta), vis_av, aud_av, vp_pos, ap_pos, device)
            rep_shuf = greedy_decode_unified(model, is_weave, tok, [q_en] * len(ac_meta), vis_av[perm_c], aud_av[perm_c], vp_pos, ap_pos, device)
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

    # 3B. Mind & Multi-Step State Tracking (`4`-cup swap depth extrapolation `K in {2, 3, 4, 6}` + `tom_clean` val BPB)
    # Pure text dialogue format (`[<|lang_*|>, <|user|>, ..., <|assistant|>]`), ZERO unseen `ID_EYES_CLOSED (13)` ghost token!
    cup_res: Dict[str, Any] = {}
    for k in (2, 3, 4, 6):
        eps = make_blind_cup_swaps(k, n_per_lang=cup_n_per_lang, seed=999126)
        p_ids = [
            [(ID_LANG_ZH if e["lang"] == "zh" else ID_LANG_EN), ID_USER] + tok.encode(e["q"]).ids + [ID_ASSISTANT]
            for e in eps
        ]
        reps = greedy_decode_unified(model, is_weave, tok, p_ids, None, None, -1, -1, device, max_new_tokens=8)
        hits = [cup_hit(r, e["lang"], e["gt"]) for r, e in zip(reps, eps)]
        cup_res[f"K={k}"] = {"acc_pct": round(float(np.mean(hits) * 100.0), 2), "n": len(eps)}
    out["multi_step_cup_swaps_4cup"] = cup_res

    tom_val_p = _resolve_eval_shard(
        data_root,
        "stage2_embodied_narrative_tom/tom_clean/shards_u16_v24576/val_0000.npy",
        "stage2_narrative_tom/tom/val_0000.npy",
    )
    if tom_val_p.is_file():
        tom_use = ensure_adapted_1d_shard(data_root, tom_val_p, int(model.cfg.vocab_size), max_src_tokens=0)
        tom_arr = np.load(tom_use, mmap_mode="r")
        if int(tom_arr.shape[0]) > 260:
            sc = detect_special_cutoff(tok)
            byte_lens = build_token_byte_lengths(tok, int(model.cfg.vocab_size), special_cutoff=sc)
            tx, ty = _fixed_windows(tom_arr, 64, 256, seed=26777)
            t_bits, t_top1, _ = _eval_nll_and_topk(model, is_weave, tx, ty, device, forced_ticks=None, bsz=16)
            m_t = (tx != ID_EOS)
            t_bpb = float(t_bits[m_t].sum() / max(1.0, float(byte_lens[ty][m_t].sum())))
            tom_entry: Dict[str, float] = {
                "tom_val_bpb": round(t_bpb, 4),
                "tom_val_top1_pct": round(float(t_top1[m_t].mean() * 100.0), 2),
            }
            if is_weave:
                t1_bits, _, _ = _eval_nll_and_topk(model, True, tx, ty, device, forced_ticks=1, bsz=16)
                t1_bpb = float(t1_bits[m_t].sum() / max(1.0, float(byte_lens[ty][m_t].sum())))
                tom_entry["tom_t1_bpb"] = round(t1_bpb, 4)
                tom_entry["tom_multitick_gain_bpb"] = round(t1_bpb - t_bpb, 4)
            out["sally_anne_tom_val"] = tom_entry

    return out


def run_full_unified_yardstick(
    model: nn.Module,
    is_weave: bool,
    data_root: Path,
    device: torch.device,
    short_seq_len: int = 256,
    short_n_seqs: int = 128,
    long_stream_len: int = 4096,
    long_n_streams: int = 8,
    vault_max_per_split: Optional[int] = None,
    cup_n_per_lang: int = 24,
) -> Dict[str, Any]:
    tok = load_tokenizer_for_vocab(Path(data_root), int(model.cfg.vocab_size))

    r1 = eval_ruler1_short_window_bucket_ab(
        model, is_weave, Path(data_root), tok, device, seq_len=short_seq_len, n_seqs=short_n_seqs
    )
    r2 = eval_ruler2_long_stream_extrapolation(
        model, is_weave, Path(data_root), tok, device, total_len=long_stream_len, n_streams=long_n_streams
    )
    r3 = eval_ruler3_blind_vault_and_mind(
        model, is_weave, Path(data_root), tok, device,
        max_per_split=vault_max_per_split, cup_n_per_lang=cup_n_per_lang,
    )
    return {
        "architecture": "WeaveCortex" if is_weave else "ModernGPTYaRN",
        "vocab_size": int(model.cfg.vocab_size),
        "total_params": int(sum(p.numel() for p in model.parameters())),
        "ruler1_short_window_bucket_ab": r1,
        "ruler2_long_stream_o1_extrapolation": r2,
        "ruler3_blind_vault_and_mind": r3,
    }
