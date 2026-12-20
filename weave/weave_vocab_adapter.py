r"""`weave/weave_vocab_adapter.py` — **Zero-Leakage Multi-Scale BPE Shard Adapter (`V=2048 | 3458 | 12288 | 24576`)**.

Enables smaller unified scales (`1m` at `V=2,048`, `5m/10m` at `V=3,458`) to train and evaluate on the
EXACT SAME audited, zero-overlap Stage-1/2/3 `data_world/` documents & multimodal assets as `30m/184m` (`V=24,576`)
while strictly satisfying the Charter physical territory invariant `(P - W) * d_node >= vocab_size` (`0` crowding!):
  - Preserves all special tokens `0..31` (`<|endoftext|>`, `<|vision|>`, `<|periph|>`, `<|fovea|>`, `<|audio|>`,
    `<|lang_en|>`, `<|lang_zh|>`, `<|user|>`, `<|assistant|>`, etc.) 1-to-1 without shifting Stage-1 `vis_pos`/`aud_pos`;
  - Decodes contiguous non-special BPE spans (`tid >= 32`) in batches and re-encodes via Rust `Tokenizer.encode_batch`;
  - Symlinks the `4.68 GB` Stage-1 raw pixel/audio `.npy` arrays (`0` duplicate media storage!).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import List, Tuple

import numpy as np
from tokenizers import Tokenizer

try:
    from weave.weave_scaling_recipe import VOCAB_TO_TOKENIZER_DIR
except Exception:
    VOCAB_TO_TOKENIZER_DIR = {
        2048: "tokenizer_bilingual_v2048",
        3458: "tokenizer_bilingual_v8192",
        12288: "tokenizer_bilingual_v12288",
        24576: "tokenizer_bilingual_v24576",
    }

SPECIAL_CUTOFF = 32
ID_ASSISTANT = 3


def load_tokenizer_for_vocab(data_root: Path, vocab_size: int) -> Tokenizer:
    v = int(vocab_size)
    subdir = VOCAB_TO_TOKENIZER_DIR.get(v)
    if subdir is None:
        raise ValueError(f"Unsupported vocab_size={v}; available: {sorted(VOCAB_TO_TOKENIZER_DIR)}")
    root_p = Path(data_root)
    cands = [root_p / subdir / "tokenizer.json"]
    if v == 24576:
        cands.append(root_p / "tokenizer" / "tokenizer.json")
    cands.append(Path(__file__).resolve().parents[1] / "data_world" / subdir / "tokenizer.json")
    tok_path = next((p for p in cands if p.is_file()), cands[0])
    if not tok_path.is_file():
        raise FileNotFoundError(f"Tokenizer file not found (searched {[str(p) for p in cands]})")
    tok = Tokenizer.from_file(str(tok_path))
    assert tok.get_vocab_size() == v, f"Expected vocab_size={v}, got {tok.get_vocab_size()} in {tok_path}"
    return tok


def retokenize_1d_array(
    arr_v24576: np.ndarray,
    tok_src: Tokenizer,
    tok_dst: Tokenizer,
    max_src_tokens: int = 0,
    chunk_spans: int = 16384,
) -> np.ndarray:
    """Losslessly trans-tokenizes a 1D `uint16` `v24576` token stream into `tok_dst` while preserving
    every special token `0..31` at its exact structural boundary (snapped cleanly to `<|endoftext|>` == 0)."""
    n_src = int(arr_v24576.shape[0])
    if max_src_tokens > 0 and n_src > max_src_tokens:
        # Snap cut point to an exact `<|endoftext|>` (0) document boundary so zero partial docs exist
        tail = arr_v24576[max_src_tokens : min(n_src, max_src_tokens + 16384)]
        z_idx = np.where(tail == 0)[0]
        n_src = (max_src_tokens + int(z_idx[0]) + 1) if z_idx.size > 0 else max_src_tokens

    src = np.asarray(arr_v24576[:n_src], dtype=np.int64)
    is_sp = src < SPECIAL_CUTOFF
    sp_positions = np.nonzero(is_sp)[0]

    # Collect non-empty text spans `[s_i, e_i)` with `tid >= 32`
    spans: List[Tuple[int, int]] = []
    prev = 0
    for pos in sp_positions.tolist():
        if pos > prev:
            spans.append((prev, pos))
        prev = pos + 1
    if prev < n_src:
        spans.append((prev, n_src))

    reencoded_spans: List[List[int]] = []
    for c0 in range(0, len(spans), chunk_spans):
        sub_spans = spans[c0 : c0 + chunk_spans]
        seqs = [src[s:e].tolist() for s, e in sub_spans]
        texts = tok_src.decode_batch(seqs, skip_special_tokens=False)
        encs = tok_dst.encode_batch(texts, add_special_tokens=False)
        reencoded_spans.extend(e.ids for e in encs)

    out_chunks: List[np.ndarray] = []
    span_cursor = 0
    cur_pos = 0
    sp_list = sp_positions.tolist()
    # Fast linear stitch of special runs + re-encoded text spans
    i_sp = 0
    n_sp = len(sp_list)
    out_flat: List[int] = []
    while cur_pos < n_src:
        if i_sp < n_sp and sp_list[i_sp] == cur_pos:
            out_flat.append(int(src[cur_pos]))
            cur_pos += 1
            i_sp += 1
        else:
            s, e = spans[span_cursor]
            out_flat.extend(reencoded_spans[span_cursor])
            cur_pos = e
            span_cursor += 1

    return np.asarray(out_flat, dtype=np.uint16)


def ensure_adapted_1d_shard(
    data_root: Path,
    src_shard_path: Path,
    vocab_size: int,
    max_src_tokens: int = 0,
) -> Path:
    """Returns `src_shard_path` if `vocab_size == 24576`, else builds/caches the adapted `.npy` shard."""
    v = int(vocab_size)
    if v == 24576:
        return src_shard_path
    rel = src_shard_path.resolve().relative_to(Path(data_root).resolve())
    uncapped_dst = Path(data_root) / f".adapted_v{v}" / rel.parent / f"{src_shard_path.stem}.npy"
    if uncapped_dst.is_file():
        return uncapped_dst
    cap_tag = f"_cap{max_src_tokens // 1_000_000}m" if max_src_tokens > 0 else ""
    dst_path = Path(data_root) / f".adapted_v{v}" / rel.parent / f"{src_shard_path.stem}{cap_tag}.npy"
    if dst_path.is_file():
        return dst_path

    if v == 288:
        arr_probe = np.load(src_shard_path, mmap_mode="r")
        if int(arr_probe.shape[0]) > 0 and int(arr_probe[: min(65536, int(arr_probe.shape[0]))].max()) < 288:
            return src_shard_path
        from weave.weave_byte_codec import build_v24576_to_v288_lut, transcode_v24576_array_to_v288

        tok_cands = [
            Path(data_root) / "tokenizer_bilingual_v24576" / "tokenizer.json",
            Path(data_root) / "tokenizer" / "tokenizer.json",
            Path(__file__).resolve().parents[1] / "data_world" / "tokenizer_bilingual_v24576" / "tokenizer.json",
        ]
        tok_p = next((p for p in tok_cands if p.is_file()), tok_cands[0])
        lut = build_v24576_to_v288_lut(tok_p)
        arr_src = np.load(src_shard_path, mmap_mode="r")
        arr_dst = transcode_v24576_array_to_v288(arr_src, lut, max_src_tokens=max_src_tokens)
    else:
        tok_src = load_tokenizer_for_vocab(data_root, 24576)
        tok_dst = load_tokenizer_for_vocab(data_root, v)
        arr_src = np.load(src_shard_path, mmap_mode="r")
        arr_dst = retokenize_1d_array(arr_src, tok_src, tok_dst, max_src_tokens=max_src_tokens)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst_path.with_name(f".tmp_{os.getpid()}_{dst_path.name}")
    np.save(tmp_p, arr_dst)
    os.replace(tmp_p, dst_path)
    return dst_path


def ensure_adapted_stage1_packed_dir(data_root: Path, vocab_size: int) -> Path:
    """Builds/caches an adapted `packed_ddp_v{V}` directory with zero-copy symlinked media arrays
    and exact updated `offsets.npy` & `ans_start_rel` metadata."""
    src_dir = Path(data_root) / "stage1_unified_184m" / "packed_ddp_v24576"
    v = int(vocab_size)
    if v == 24576:
        return src_dir

    dst_dir = Path(data_root) / f".adapted_v{v}" / "stage1_unified_184m" / f"packed_ddp_v{v}"
    done_flag = dst_dir / "_ADAPTED_DONE"
    if done_flag.is_file():
        return dst_dir

    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_dir / "loader.py", dst_dir / "loader.py")
    media_files = (
        "img_periph_u8.npy",
        "img_fovea_u8.npy",
        "aud_spec_f16.npy",
        "aud_dts_f16.npy",
        "av_video_u8.npy",
        "av_aud_spec_f16.npy",
        "av_aud_dts_f16.npy",
    )
    for mf in media_files:
        link_p = dst_dir / mf
        target_p = (src_dir / mf).resolve()
        rel_target = os.path.relpath(target_p, start=dst_dir.resolve())
        if not link_p.exists():
            try:
                os.symlink(rel_target, link_p)
            except OSError:
                shutil.copy2(target_p, link_p)

    if v == 288:
        from weave.weave_byte_codec import build_v24576_to_v288_lut, transcode_v24576_array_to_v288

        tok_cands = [
            Path(data_root) / "tokenizer_bilingual_v24576" / "tokenizer.json",
            Path(data_root) / "tokenizer" / "tokenizer.json",
            Path(__file__).resolve().parents[1] / "data_world" / "tokenizer_bilingual_v24576" / "tokenizer.json",
        ]
        tok_p = next((p for p in tok_cands if p.is_file()), tok_cands[0])
        lut = build_v24576_to_v288_lut(tok_p)
        for split in ("train", "val"):
            toks_s = np.load(src_dir / f"{split}_toks.npy", mmap_mode="r")
            offs_s = np.load(src_dir / f"{split}_offsets.npy", mmap_mode="r")
            meta_s = np.array(np.load(src_dir / f"{split}_meta.npy"), dtype=np.int32, copy=True)
            n_ep = int(meta_s.shape[0])

            # Bit-exact vectorized transcode of the entire split, then locate exact episode & <|assistant|> boundaries!
            flat_out = transcode_v24576_array_to_v288(toks_s, lut, max_src_tokens=0)
            _, _, lens_i32 = lut
            # Compute exact output offsets from src episode slices via prefix sum of per-token byte lengths
            src_lens = lens_i32[np.asarray(toks_s, dtype=np.int64)]
            src_cum = np.empty((int(toks_s.shape[0]) + 1,), dtype=np.int64)
            src_cum[0] = 0
            np.cumsum(src_lens, dtype=np.int64, out=src_cum[1:])
            new_offs = src_cum[np.asarray(offs_s, dtype=np.int64)]
            assert int(new_offs[-1]) == int(flat_out.shape[0]), (
                f"Stage-1 v288 offset mismatch: {new_offs[-1]} vs {flat_out.shape[0]}"
            )
            # Update `meta_s[i, 5]` (`ans_start_rel` = exact index right after `ID_ASSISTANT (3)`)
            for i in range(n_ep):
                s0 = int(new_offs[i])
                s1 = int(new_offs[i + 1])
                ep_view = flat_out[s0:s1]
                a_hits = np.nonzero(ep_view == ID_ASSISTANT)[0]
                assert a_hits.size > 0, f"Stage-1 {split} episode {i} missing ID_ASSISTANT!"
                meta_s[i, 5] = int(a_hits[0]) + 1

            np.save(dst_dir / f"{split}_toks.npy", flat_out)
            np.save(dst_dir / f"{split}_offsets.npy", new_offs)
            np.save(dst_dir / f"{split}_meta.npy", meta_s)

        done_flag.write_text("ok\n", encoding="utf-8")
        return dst_dir

    tok_src = load_tokenizer_for_vocab(data_root, 24576)
    tok_dst = load_tokenizer_for_vocab(data_root, v)

    for split in ("train", "val"):
        toks_s = np.load(src_dir / f"{split}_toks.npy", mmap_mode="r")
        offs_s = np.load(src_dir / f"{split}_offsets.npy", mmap_mode="r")
        meta_s = np.array(np.load(src_dir / f"{split}_meta.npy"), dtype=np.int32, copy=True)
        n_ep = int(meta_s.shape[0])

        # Each episode structure: `[prefix_specials..., <|user|>, q_toks..., <|assistant|>, a_toks..., <|endoftext|>]`
        q_texts: List[str] = []
        a_texts: List[str] = []
        prefixes: List[List[int]] = []
        for i in range(n_ep):
            ep = toks_s[int(offs_s[i]) : int(offs_s[i + 1])].tolist()
            # Find `<|user|>` (2) and `<|assistant|>` (3)
            u_idx = ep.index(2)
            a_idx = ep.index(3, u_idx + 1)
            end_idx = len(ep) - 1 if (ep and ep[-1] == 0) else len(ep)
            prefixes.append(ep[: u_idx + 1])
            q_ids = [t for t in ep[u_idx + 1 : a_idx] if t >= SPECIAL_CUTOFF]
            a_ids = [t for t in ep[a_idx + 1 : end_idx] if t >= SPECIAL_CUTOFF]
            q_texts.append(tok_src.decode(q_ids, skip_special_tokens=False) if q_ids else "")
            a_texts.append(tok_src.decode(a_ids, skip_special_tokens=False) if a_ids else "")

        q_encs = [e.ids for e in tok_dst.encode_batch(q_texts, add_special_tokens=False)]
        a_encs = [e.ids for e in tok_dst.encode_batch(a_texts, add_special_tokens=False)]

        new_offs = np.empty((n_ep + 1,), dtype=np.int64)
        new_offs[0] = 0
        flat_out: List[int] = []
        for i in range(n_ep):
            pref = prefixes[i]
            qi = q_encs[i]
            ai = a_encs[i]
            ans_start_rel = len(pref) + len(qi) + 1  # exact index right after `ID_ASSISTANT (3)`!
            meta_s[i, 5] = ans_start_rel
            ep_new = pref + qi + [ID_ASSISTANT] + ai + [0]
            flat_out.extend(ep_new)
            new_offs[i + 1] = len(flat_out)

        np.save(dst_dir / f"{split}_toks.npy", np.asarray(flat_out, dtype=np.uint16))
        np.save(dst_dir / f"{split}_offsets.npy", new_offs)
        np.save(dst_dir / f"{split}_meta.npy", meta_s)

    done_flag.write_text("ok\n", encoding="utf-8")
    return dst_dir
