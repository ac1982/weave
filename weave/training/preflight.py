"""Fast data checks before NCCL/GPU initialization. This module uses only the standard library."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import struct
import time
from typing import Any, Dict, List, Optional, Tuple, Union

from weave.data.curriculum import is_v3_datasets_mode
from weave.data.datasets_v3_registry import (
    DATASETS_V3_POOLS,
    GEN2_V3_30B_WEIGHTS,
    validate_v3_epoch_budget,
)
from weave.data.schema import (
    REQUIRED_STAGE0_FILES,
    REQUIRED_STAGE0_V3_AV_FILES,
    STAGE0_FILES,
    STAGE0_PAIRED_GROUPS,
    STAGE0_V3_AV_FILES,
    STAGE0_V3_AV_PAIRED_GROUPS,
    stage1_core_files,
    stage1_files,
)

_REQUIRED_1F_FILES = stage1_files("train")
_REQUIRED_1F_NONEMPTY_FILES = stage1_core_files("train")


def _parse_npy_itemsize(descr: Any, path: Path) -> int:
    """Parses byte itemsize from a NumPy `.npy` header `descr` string (numeric dtypes only)."""
    if not isinstance(descr, str) or not descr:
        raise ValueError(f"Unsupported non-string/structured .npy descr {descr!r} in {path}")
    s = descr[1:] if descr[0] in ("<", ">", "=", "|") else descr
    if len(s) < 2 or s[0] not in ("b", "i", "u", "f", "c") or not s[1:].isdigit():
        raise ValueError(f"Unsupported non-numeric/object .npy descr {descr!r} in {path}")
    itemsize = int(s[1:])
    if itemsize <= 0:
        raise ValueError(f"Invalid .npy itemsize {itemsize} from descr {descr!r} in {path}")
    return itemsize


def _read_npy_header_info(path: Path) -> Tuple[int, Tuple[int, ...], str]:
    """Reads `(num_elements, shape, descr)` from a NumPy `.npy` header and verifies payload size in pure stdlib."""
    with path.open("rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"Invalid .npy magic header in {path}")
        ver = f.read(2)
        if len(ver) != 2:
            raise ValueError(f"Truncated .npy version header in {path}")
        major = ver[0]
        if major == 1:
            hlen_raw = f.read(2)
            if len(hlen_raw) != 2:
                raise ValueError(f"Truncated .npy v1 header length in {path}")
            hlen = struct.unpack("<H", hlen_raw)[0]
        elif major in (2, 3):
            hlen_raw = f.read(4)
            if len(hlen_raw) != 4:
                raise ValueError(f"Truncated .npy v{major} header length in {path}")
            hlen = struct.unpack("<I", hlen_raw)[0]
        else:
            raise ValueError(f"Unsupported .npy major version {major} in {path}")
        hdr_bytes = f.read(hlen)
        if len(hdr_bytes) != hlen:
            raise ValueError(f"Truncated .npy header payload in {path}")
        header_end = f.tell()
    hdr = ast.literal_eval(hdr_bytes.decode("latin1").strip())
    if not isinstance(hdr, dict):
        raise ValueError(f"Malformed .npy header dict in {path}")
    descr = hdr.get("descr")
    itemsize = _parse_npy_itemsize(descr, path)
    shape = hdr.get("shape")
    if not isinstance(shape, (tuple, list)):
        raise ValueError(f"Malformed .npy shape {shape!r} in {path}")
    shape_dims: List[int] = []
    n = 1
    for dim in shape:
        d = int(dim)
        if d < 0:
            raise ValueError(f"Negative dimension {d} in .npy shape {shape!r} in {path}")
        shape_dims.append(d)
        n *= d
    expected_bytes = header_end + n * itemsize
    actual_bytes = path.stat().st_size
    if actual_bytes < expected_bytes:
        raise ValueError(
            f"Truncated .npy file {path}: size={actual_bytes} B < expected={expected_bytes} B "
            f"(header={header_end} B, elements={n}, itemsize={itemsize} B)"
        )
    return int(n), tuple(shape_dims), str(descr)


def _read_npy_num_elements(path: Path) -> int:
    """Reads exact element count from a NumPy `.npy` header and verifies payload size in pure stdlib."""
    return _read_npy_header_info(path)[0]


def resolve_stage0_ssl_dir(
    pyramid_root: Optional[Union[str, Path]],
    stage0_ssl_dir: Optional[Union[str, Path]] = None,
    data_root: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolves the Stage-0 sensory SSL directory across legacy `stage0_sensory_ssl/` and `datasets_v3/0f_sensory_ssl/`."""
    s0_str = str(stage0_ssl_dir or "").strip()
    if s0_str:
        return Path(s0_str)
    pr_str = str(pyramid_root or "").strip()
    if pr_str:
        pr = Path(pr_str)
        pr_s0 = pr / "stage0_sensory_ssl"
        if (pr_s0 / "train_img_periph_u8.npy").is_file():
            return pr_s0
        if (pr_s0 / "packed_raw_mmap" / "train_img_periph_u8.npy").is_file():
            return pr_s0 / "packed_raw_mmap"
        pr_0f = pr / "0f_sensory_ssl"
        if pr_0f.is_dir():
            return pr_0f
        return pr_s0 / "packed_raw_mmap"
    if data_root is not None and str(data_root).strip():
        return Path(str(data_root)) / "stage0_sensory_ssl" / "packed_raw_mmap"
    raise FileNotFoundError(
        "Preflight FAIL: Stage-0 SSL will run, but neither --stage0-ssl-dir, "
        "--pyramid-root, nor --data-root was provided."
    )


def _validate_stage0_file_set(
    target_dir: Path,
    required_files: Tuple[str, ...],
    file_specs: Dict[str, Any],
    paired_groups: Tuple[Tuple[str, Tuple[str, ...]], ...],
) -> None:
    missing_s0 = [fn for fn in required_files if not (target_dir / fn).is_file()]
    if missing_s0:
        raise FileNotFoundError(
            f"Preflight FAIL: Stage-0 SSL missing {len(missing_s0)}/{len(required_files)} "
            f"required file(s) in {target_dir}: {', '.join(missing_s0[:5])} "
            f"(pass --stage0-ssl-dir <dir> or --sensory-ssl-init <ckpt>)"
        )
    s0_shapes: Dict[str, Tuple[int, ...]] = {}
    for fn in required_files:
        s0_n, s0_shape, s0_descr = _read_npy_header_info(target_dir / fn)
        if s0_n <= 0:
            raise ValueError(f"Preflight FAIL: Stage-0 SSL file is empty (0 elements): {target_dir / fn}")
        spec = file_specs[fn]
        exp_trails, exp_dtype = spec.shapes, spec.dtype
        if len(s0_shape) < 1 or s0_shape[1:] not in exp_trails:
            raise ValueError(
                f"Preflight FAIL: Stage-0 SSL file {target_dir / fn} has shape={s0_shape} "
                f"(trailing={s0_shape[1:] if len(s0_shape) >= 1 else None}), "
                f"expected trailing shape in {exp_trails}"
            )
        norm_dtype = s0_descr.lstrip("<>=|")
        if norm_dtype != exp_dtype:
            raise ValueError(
                f"Preflight FAIL: Stage-0 SSL file {target_dir / fn} has dtype={s0_descr!r} "
                f"(normalized={norm_dtype!r}), expected {exp_dtype!r}"
            )
        s0_shapes[fn] = s0_shape
    for grp_name, grp_files in paired_groups:
        lead_dims = {fn: s0_shapes[fn][0] for fn in grp_files}
        if len(set(lead_dims.values())) != 1:
            detail = ", ".join(f"{fn}:{s0_shapes[fn]}" for fn in grp_files)
            raise ValueError(
                f"Preflight FAIL: Stage-0 SSL paired group {grp_name!r} has mismatched leading "
                f"dimension shape[0] in {target_dir}: {detail}"
            )


def _validate_stage0(s0_dir: Path) -> None:
    if not s0_dir.is_dir():
        raise FileNotFoundError(
            f"Preflight FAIL: Stage-0 SSL directory not found: {s0_dir} "
            f"(pass --stage0-ssl-dir <dir> or --sensory-ssl-init <ckpt>)"
        )
    # 1. Legacy flat 16-file layout (`stage0_sensory_ssl/` or `packed_raw_mmap/`)
    if (s0_dir / "train_img_periph_u8.npy").is_file():
        _validate_stage0_file_set(s0_dir, REQUIRED_STAGE0_FILES, STAGE0_FILES, STAGE0_PAIRED_GROUPS)
        return
    # 2. Single-pool `datasets_v3` AV layout
    if (s0_dir / "train_av_video_u8.npy").is_file():
        _validate_stage0_file_set(s0_dir, REQUIRED_STAGE0_V3_AV_FILES, STAGE0_V3_AV_FILES, STAGE0_V3_AV_PAIRED_GROUPS)
        return
    # 3. Multi-pool `datasets_v3/0f_sensory_ssl/<pool>/` layout
    pool_dirs = sorted(
        p for p in s0_dir.iterdir()
        if p.is_dir() and ((p / "train_av_video_u8.npy").is_file() or (p / "manifest.json").is_file())
    )
    if pool_dirs:
        for pdir in pool_dirs:
            _validate_stage0_file_set(pdir, REQUIRED_STAGE0_V3_AV_FILES, STAGE0_V3_AV_FILES, STAGE0_V3_AV_PAIRED_GROUPS)
        return
    # Fallback to legacy error reporting for missing flat files
    _validate_stage0_file_set(s0_dir, REQUIRED_STAGE0_FILES, STAGE0_FILES, STAGE0_PAIRED_GROUPS)


def run_fast_data_preflight(
    pyramid_root: Optional[Union[str, Path]],
    stage0_ssl_dir: Optional[Union[str, Path]],
    curriculum_mode: str,
    total_tokens: int,
    skip_stage0_ssl: bool,
    sensory_ssl_init: str,
    has_resume_or_init: bool,
    *,
    disable_sensory_stem: bool = False,
    data_root: Optional[Union[str, Path]] = None,
    max_epochs_per_pool: float = 3.5,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Stdlib-only `<5s` fail-fast data preflight executed BEFORE NCCL / GPU init / Stage-0 SSL.

    Verifies:
      1. `pyramid_root` exists and contains `tokenizer/tokenizer.json`.
      2. ZERO residual `*.npy.zst` compressed files anywhere under `pyramid_root` (train/val/1F/0F).
      3. Stage-0 files have valid payloads, shapes, dtypes and paired counts for fresh SSL
         (or `--sensory-ssl-init` file exists if explicitly supplied).
      4. When `is_v3_datasets_mode(curriculum_mode)`: scans all live `datasets_v3` pools, fails fast
         on missing/incomplete required files, and runs `validate_v3_epoch_budget()` on live vs catalog.
    """
    t0 = time.monotonic()
    pr_str = str(pyramid_root or "").strip()
    pr: Optional[Path] = Path(pr_str) if pr_str else None
    report: Dict[str, Any] = {
        "ok": False,
        "pyramid_root": str(pr) if pr is not None else "",
        "curriculum_mode": str(curriculum_mode),
        "total_tokens": int(total_tokens),
        "residual_zst_count": 0,
        "stage0_ssl_checked": False,
        "stage0_ssl_dir": "",
        "v3_mode": is_v3_datasets_mode(curriculum_mode),
        "live_v3_report": None,
        "catalog_v3_report": None,
        "missing_v3_pools": [],
        "elapsed_ms": 0.0,
    }

    # 0. V3 curriculum modes strictly require --pyramid-root (never silently fall back to legacy data_world/)
    if is_v3_datasets_mode(curriculum_mode) and pr is None:
        raise FileNotFoundError(
            f"Preflight FAIL: --pyramid-root is required for v3 curriculum mode "
            f"{curriculum_mode!r} (refusing silent fallback to legacy data_world/)."
        )

    # 1 & 2. Pyramid root, tokenizer, and zero residual *.npy.zst check
    if pr is not None:
        if not pr.is_dir():
            raise FileNotFoundError(f"Preflight FAIL: --pyramid-root directory not found: {pr}")
        tok_path = pr / "tokenizer" / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(
                f"Preflight FAIL: tokenizer file missing at {tok_path} "
                f"(expected <pyramid-root>/tokenizer/tokenizer.json)"
            )
        zst_found: List[str] = []
        for dirpath, _dirnames, filenames in os.walk(pr):
            for fn in filenames:
                if fn.endswith(".npy.zst"):
                    zst_found.append(os.path.join(dirpath, fn))
        report["residual_zst_count"] = len(zst_found)
        if zst_found:
            sample = ", ".join(zst_found[:5])
            raise RuntimeError(
                f"Preflight FAIL: found {len(zst_found)} residual compressed *.npy.zst file(s) "
                f"under {pr} (first: {sample}). Decompress all shards before GPU launch!"
            )

    # 3. Stage-0 SSL data check (only when sensory stem is enabled & not resuming/initializing from ckpt)
    ssl_init_str = str(sensory_ssl_init or "").strip()
    if not disable_sensory_stem and not has_resume_or_init:
        if ssl_init_str:
            ssl_init_path = Path(ssl_init_str)
            if not ssl_init_path.is_file():
                raise FileNotFoundError(
                    f"Preflight FAIL: --sensory-ssl-init checkpoint not found: {ssl_init_path}"
                )
            report["stage0_ssl_checked"] = True
            report["stage0_ssl_dir"] = str(ssl_init_path)
        elif not skip_stage0_ssl:
            s0_dir = resolve_stage0_ssl_dir(pr, stage0_ssl_dir, data_root)
            _validate_stage0(s0_dir)
            report["stage0_ssl_checked"] = True
            report["stage0_ssl_dir"] = str(s0_dir)

    # 4. Live `datasets_v3` pool scan + `validate_v3_epoch_budget()` live vs catalog audit
    if pr is not None and is_v3_datasets_mode(curriculum_mode):
        live_pool_tokens: Dict[str, int] = {}
        missing_pools: List[str] = []
        incomplete_1f: List[str] = []
        empty_text_pools: List[str] = []

        for pname, spec in DATASETS_V3_POOLS.items():
            fl = str(spec["floor"])
            if fl not in ("1f", "2f", "3f", "4f"):
                continue
            if float(GEN2_V3_30B_WEIGHTS.get(pname, 0.0)) <= 0.0:
                continue
            pdir = pr / str(spec["rel_dir"])
            if not pdir.is_dir():
                missing_pools.append(pname)
                continue
            if spec["modality"] == "sensory_1f":
                missing_files = [fn for fn in _REQUIRED_1F_FILES if not (pdir / fn).is_file()]
                if missing_files:
                    incomplete_1f.append(f"{pname} (missing {', '.join(missing_files[:3])})")
                    continue
                toks = 0
                empty_core_fn: Optional[str] = None
                for fn in _REQUIRED_1F_FILES:
                    n_el, _shp, _ = _read_npy_header_info(pdir / fn)
                    if fn == "train_toks.npy":
                        toks = n_el
                    if fn in _REQUIRED_1F_NONEMPTY_FILES and n_el <= 0:
                        empty_core_fn = fn
                if empty_core_fn is not None:
                    incomplete_1f.append(f"{pname} (empty {empty_core_fn})")
                    continue
                live_pool_tokens[pname] = toks
            else:
                tr_shards = sorted(pdir.glob("train_*.npy"))
                if not tr_shards:
                    empty_text_pools.append(f"{pname} ({pdir})")
                    continue
                toks = sum(_read_npy_num_elements(fp) for fp in tr_shards)
                if toks <= 0:
                    empty_text_pools.append(f"{pname} (0 tokens in train_*.npy)")
                    continue
                live_pool_tokens[pname] = toks

        if incomplete_1f:
            raise FileNotFoundError(
                f"Preflight FAIL: incomplete 1F sensory pool(s) under {pr}: {'; '.join(incomplete_1f)}"
            )
        if empty_text_pools:
            raise FileNotFoundError(
                f"Preflight FAIL: datasets_v3 pool dir(s) present but missing train_*.npy shards: "
                f"{'; '.join(empty_text_pools[:5])}"
            )
        if not live_pool_tokens:
            raise FileNotFoundError(
                f"Preflight FAIL: 0 live datasets_v3 train pools found under {pr} "
                f"(mode={curriculum_mode!r})"
            )

        cap_ep = float(max_epochs_per_pool) if float(max_epochs_per_pool) > 0.0 else 3.5
        live_rep = validate_v3_epoch_budget(
            total_tokens=int(total_tokens),
            max_epochs=cap_ep,
            pool_tokens=live_pool_tokens,
            weights=GEN2_V3_30B_WEIGHTS,
        )
        cat_rep = validate_v3_epoch_budget(
            total_tokens=int(total_tokens),
            max_epochs=cap_ep,
            pool_tokens=None,
            weights=GEN2_V3_30B_WEIGHTS,
        )
        report["live_v3_report"] = live_rep
        report["catalog_v3_report"] = cat_rep
        report["missing_v3_pools"] = missing_pools
        report["live_total_tokens"] = int(sum(live_pool_tokens.values()))

        if verbose:
            live_b = report["live_total_tokens"] / 1.0e9
            print(
                f"[Preflight v3] live={live_rep['num_active_pools']}/{cat_rep['num_active_pools']} pools "
                f"({live_b:.2f}B tok on disk) | budget={int(total_tokens)/1e9:.2f}B tok | "
                f"max_ep live={live_rep['max_planned_epochs']:.3f} vs catalog={cat_rep['max_planned_epochs']:.3f} "
                f"(cap={cap_ep:.2f}, within_cap={live_rep['all_within_cap']}) | "
                f"floors(live)={live_rep['floor_totals']} | capped={len(live_rep['capped_pools'])}",
                flush=True,
            )
            if missing_pools:
                print(
                    f"[Preflight v3] absent optional pools ({len(missing_pools)}, redistributed to 2F backbone): "
                    f"{', '.join(missing_pools[:8])}{' ...' if len(missing_pools) > 8 else ''}",
                    flush=True,
                )

    report["elapsed_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
    report["ok"] = True
    report["stage0_status"] = report["stage0_ssl_dir"] or (
        "pending checkpoint validation" if has_resume_or_init else "skipped"
    )
    if verbose:
        print(
            f"[Preflight PASS] pyramid_root={report['pyramid_root'] or '<none>'} | "
            f"zst=0 | stage0_ssl={report['stage0_status']} | "
            f"{report['elapsed_ms']:.1f} ms",
            flush=True,
        )
    return report
