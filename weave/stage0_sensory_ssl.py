r"""`weave/stage0_sensory_ssl.py` — **True Fresh Step-0 Zero-Language Stage-0 Sensory SSL Pretrainer**.

Directly mounts Data Group's clean `data_world/stage0_sensory_ssl/packed_raw_mmap/` zero-copy `.npy` memmaps
(`0` CLEVRER contamination, `0` Stage-1 val asset overlap, `0` pretrained weights, `0` language tokens) to
pretrain `WeaveSensoryStem(d_embed=512)` (`WeaveDualPathwayRetina` + `WeaveLiquidAudioEncoder`) from Step 0:
  1. Still-image Peripheral -> Foveal high-acuity quadrant predictive coding + variance floor;
  2. 8-frame Video temporal future (`t=0..3 -> t=4..7`) predictive coding;
  3. Continuous-time Liquid-`dt` acoustic future envelope (`t=0..15 -> t=16..23`) predictive coding;
  4. Audio-Visual Synchrony InfoNCE (`av_obs_mask_u8` respected).

STRICT FAIL-FAST GUARD (Blocker-2):
  If `packed_raw_mmap/` or ANY required `.npy` memmap file is missing, raises `FileNotFoundError` immediately
  (NEVER silently falls back to uninitialized sensory weights!).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from weave.data.schema import REQUIRED_STAGE0_FILES, REQUIRED_STAGE0_V3_AV_FILES


def validate_stage0_report(report: Any, source: str, sensory_stem: Optional[nn.Module]) -> str:
    """Return the verified report kind using the target model's sensory geometry."""
    def positive(value: Any) -> bool:
        return type(value) is int and value > 0

    if (sensory_stem is not None and isinstance(report, dict) and not report.get("skipped")
            and positive(report.get("steps_completed"))):
        if report.get("fresh_from_step0") is True and "loaded_from" not in report:
            return "fresh"
        path = report.get("loaded_from")
        retina = report.get("loaded_retina_tensors")
        audio = report.get("loaded_audio_tensors")
        if (not report.get("fresh_from_step0") and isinstance(path, str) and path.strip()
                and positive(retina) and retina == len(sensory_stem.retina.state_dict())
                and positive(audio) and audio == len(sensory_stem.audio_enc.state_dict())):
            return "loaded"
    raise RuntimeError(
        f"Stage-0 (0F) missing, skipped or incomplete in {source}. Formal training requires "
        "a checkpoint with its own verified meta.stage0_ssl or a fresh run with 0F."
    )


class Stage0PackedRawMMap:
    """Zero-copy memmap reader for legacy `stage0_sensory_ssl/` AND `datasets_v3/0f_sensory_ssl/` (strict fail-fast)."""

    def __init__(self, packed_dir: str | Path):
        self.dir = Path(packed_dir)
        if not self.dir.is_dir():
            raise FileNotFoundError(
                f"Stage-0 packed_raw_mmap directory not found: {self.dir} (silent cold-start is strictly forbidden!)"
            )

        # Detect layout: legacy 16-file flat vs `datasets_v3/0f_sensory_ssl` AV pool(s)
        self.is_v3_av_multipool = False
        self.v3_pools: list[dict[str, Any]] = []

        if (self.dir / "train_img_periph_u8.npy").is_file():
            self._init_legacy_flat()
        elif (self.dir / "train_av_video_u8.npy").is_file():
            self._init_v3_av_pools([self.dir])
        else:
            pool_dirs = sorted(
                p for p in self.dir.iterdir()
                if p.is_dir() and ((p / "train_av_video_u8.npy").is_file() or (p / "manifest.json").is_file())
            )
            if pool_dirs:
                self._init_v3_av_pools(pool_dirs)
            else:
                missing = [fn for fn in REQUIRED_STAGE0_FILES if not (self.dir / fn).is_file()]
                raise FileNotFoundError(
                    f"Stage-0 packed_raw_mmap missing required files in {self.dir}: {missing}"
                )

    def _init_legacy_flat(self) -> None:
        missing = [fn for fn in REQUIRED_STAGE0_FILES if not (self.dir / fn).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Stage-0 packed_raw_mmap missing required files in {self.dir}: {missing}"
            )
        for filename in REQUIRED_STAGE0_FILES:
            attr = filename.rsplit("_", 1)[0]
            setattr(self, attr, np.load(self.dir / filename, mmap_mode="r"))

        # Indices where both video & audio are observed (mask == 3 or bit0 & bit1)
        tr_m = np.asarray(self.train_av_obs_mask)
        if tr_m.ndim == 2 and tr_m.shape[1] >= 2:
            self.train_av_both_idx = np.where((tr_m[:, 0] > 0) & (tr_m[:, 1] > 0))[0]
        else:
            self.train_av_both_idx = np.where((tr_m == 3) | (tr_m == 1))[0]
        if self.train_av_both_idx.size == 0:
            self.train_av_both_idx = np.arange(self.train_av_video.shape[0], dtype=np.int64)

        self.n_train_img = int(self.train_img_periph.shape[0])
        self.n_train_aud = int(self.train_aud_spec.shape[0])
        self.n_train_av = int(self.train_av_video.shape[0])
        self.n_val_img = int(self.val_img_periph.shape[0])
        self.n_val_aud = int(self.val_aud_spec.shape[0])
        self.n_val_av = int(self.val_av_video.shape[0])
        assert self.n_train_img > 0 and self.n_train_aud > 0 and self.n_train_av > 0, (
            f"Empty Stage-0 packed_raw_mmap split in {self.dir}"
        )

    def _init_v3_av_pools(self, pool_dirs: list[Path]) -> None:
        self.is_v3_av_multipool = True
        tr_vis_p, tr_vis_i = [], []
        tr_aud_p, tr_aud_i = [], []
        tr_both_p, tr_both_i = [], []
        va_vis_p, va_vis_i = [], []
        va_aud_p, va_aud_i = [], []
        va_both_p, va_both_i = [], []

        for pi, pdir in enumerate(pool_dirs):
            missing = [fn for fn in REQUIRED_STAGE0_V3_AV_FILES if not (pdir / fn).is_file()]
            if missing:
                raise FileNotFoundError(
                    f"Stage-0 v3 AV pool missing required files in {pdir}: {missing}"
                )
            entry: dict[str, Any] = {"name": pdir.name}
            for filename in REQUIRED_STAGE0_V3_AV_FILES:
                attr = filename.rsplit("_", 1)[0]
                entry[attr] = np.load(pdir / filename, mmap_mode="r")
            self.v3_pools.append(entry)

            for split, vp, vi, ap, ai, bp, bi in (
                ("train", tr_vis_p, tr_vis_i, tr_aud_p, tr_aud_i, tr_both_p, tr_both_i),
                ("val", va_vis_p, va_vis_i, va_aud_p, va_aud_i, va_both_p, va_both_i),
            ):
                m = np.asarray(entry[f"{split}_av_obs_mask"])
                if m.ndim == 2 and m.shape[1] >= 2:
                    vis_ok = np.where(m[:, 0] > 0)[0]
                    aud_ok = np.where(m[:, 1] > 0)[0]
                    both_ok = np.where((m[:, 0] > 0) & (m[:, 1] > 0))[0]
                else:
                    vis_ok = np.arange(m.shape[0], dtype=np.int64)
                    aud_ok = np.arange(m.shape[0], dtype=np.int64)
                    both_ok = np.arange(m.shape[0], dtype=np.int64)
                if vis_ok.size:
                    vp.append(np.full(vis_ok.size, pi, dtype=np.int32))
                    vi.append(vis_ok.astype(np.int64, copy=False))
                if aud_ok.size:
                    ap.append(np.full(aud_ok.size, pi, dtype=np.int32))
                    ai.append(aud_ok.astype(np.int64, copy=False))
                if both_ok.size:
                    bp.append(np.full(both_ok.size, pi, dtype=np.int32))
                    bi.append(both_ok.astype(np.int64, copy=False))

        self._tr_vis_p = np.concatenate(tr_vis_p) if tr_vis_p else np.empty((0,), dtype=np.int32)
        self._tr_vis_i = np.concatenate(tr_vis_i) if tr_vis_i else np.empty((0,), dtype=np.int64)
        self._tr_aud_p = np.concatenate(tr_aud_p) if tr_aud_p else np.empty((0,), dtype=np.int32)
        self._tr_aud_i = np.concatenate(tr_aud_i) if tr_aud_i else np.empty((0,), dtype=np.int64)
        self._tr_both_p = np.concatenate(tr_both_p) if tr_both_p else np.empty((0,), dtype=np.int32)
        self._tr_both_i = np.concatenate(tr_both_i) if tr_both_i else np.empty((0,), dtype=np.int64)

        self._va_vis_p = np.concatenate(va_vis_p) if va_vis_p else np.empty((0,), dtype=np.int32)
        self._va_vis_i = np.concatenate(va_vis_i) if va_vis_i else np.empty((0,), dtype=np.int64)
        self._va_aud_p = np.concatenate(va_aud_p) if va_aud_p else np.empty((0,), dtype=np.int32)
        self._va_aud_i = np.concatenate(va_aud_i) if va_aud_i else np.empty((0,), dtype=np.int64)
        self._va_both_p = np.concatenate(va_both_p) if va_both_p else np.empty((0,), dtype=np.int32)
        self._va_both_i = np.concatenate(va_both_i) if va_both_i else np.empty((0,), dtype=np.int64)

        self.n_train_img = int(self._tr_vis_i.size)
        self.n_train_av = int(self._tr_vis_i.size)
        self.n_train_aud = int(self._tr_aud_i.size)
        self.train_av_both_idx = np.arange(self._tr_both_i.size, dtype=np.int64)
        self.n_val_img = int(self._va_vis_i.size)
        self.n_val_av = int(self._va_vis_i.size)
        self.n_val_aud = int(self._va_aud_i.size)
        assert self.n_train_img > 0 and self.n_train_aud > 0, (
            f"Empty Stage-0 v3 AV split in {self.dir} (vis={self.n_train_img}, aud={self.n_train_aud})"
        )

    def _gather_v3(self, pool_ids: np.ndarray, local_ids: np.ndarray, key: str, dtype: Any) -> np.ndarray:
        n = int(pool_ids.size)
        first = self.v3_pools[int(pool_ids[0])][key]
        out = np.empty((n,) + first.shape[1:], dtype=dtype)
        for pi in np.unique(pool_ids):
            mask = pool_ids == pi
            out[mask] = np.asarray(self.v3_pools[int(pi)][key][local_ids[mask]], dtype=dtype)
        return out

    def fetch_still(self, idx: np.ndarray, is_val: bool = False) -> tuple[np.ndarray, Optional[np.ndarray]]:
        if not self.is_v3_av_multipool:
            ip_src = self.val_img_periph if is_val else self.train_img_periph
            if_src = self.val_img_fovea if is_val else self.train_img_fovea
            return np.asarray(ip_src[idx], dtype=np.uint8), np.asarray(if_src[idx], dtype=np.uint8)
        p_arr = self._va_vis_p[idx] if is_val else self._tr_vis_p[idx]
        i_arr = self._va_vis_i[idx] if is_val else self._tr_vis_i[idx]
        vids = self._gather_v3(p_arr, i_arr, "val_av_video" if is_val else "train_av_video", np.uint8)
        # Use middle frame (t=3) as 64x64 peripheral image; caller upsamples to 128x128 fovea on GPU
        return vids[:, 3], None

    def fetch_video(self, idx: np.ndarray, is_val: bool = False) -> np.ndarray:
        if not self.is_v3_av_multipool:
            v_src = self.val_av_video if is_val else self.train_av_video
            return np.asarray(v_src[idx], dtype=np.uint8)
        p_arr = self._va_vis_p[idx] if is_val else self._tr_vis_p[idx]
        i_arr = self._va_vis_i[idx] if is_val else self._tr_vis_i[idx]
        return self._gather_v3(p_arr, i_arr, "val_av_video" if is_val else "train_av_video", np.uint8)

    def fetch_audio(self, idx: np.ndarray, is_val: bool = False) -> tuple[np.ndarray, np.ndarray]:
        if not self.is_v3_av_multipool:
            as_src = self.val_aud_spec if is_val else self.train_aud_spec
            ad_src = self.val_aud_dts if is_val else self.train_aud_dts
            return np.asarray(as_src[idx], dtype=np.float32), np.asarray(ad_src[idx], dtype=np.float32)
        p_arr = self._va_aud_p[idx] if is_val else self._tr_aud_p[idx]
        i_arr = self._va_aud_i[idx] if is_val else self._tr_aud_i[idx]
        sp = self._gather_v3(p_arr, i_arr, "val_av_aud_spec" if is_val else "train_av_aud_spec", np.float32)
        dt = self._gather_v3(p_arr, i_arr, "val_av_aud_dts" if is_val else "train_av_aud_dts", np.float32)
        return sp, dt

    def fetch_av_both(self, idx: np.ndarray, is_val: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.is_v3_av_multipool:
            v_src = self.val_av_video if is_val else self.train_av_video
            as_src = self.val_av_aud_spec if is_val else self.train_av_aud_spec
            ad_src = self.val_av_aud_dts if is_val else self.train_av_aud_dts
            return (
                np.asarray(v_src[idx], dtype=np.uint8),
                np.asarray(as_src[idx], dtype=np.float32),
                np.asarray(ad_src[idx], dtype=np.float32),
            )
        p_arr = self._va_both_p[idx] if is_val else self._tr_both_p[idx]
        i_arr = self._va_both_i[idx] if is_val else self._tr_both_i[idx]
        vv = self._gather_v3(p_arr, i_arr, "val_av_video" if is_val else "train_av_video", np.uint8)
        sp = self._gather_v3(p_arr, i_arr, "val_av_aud_spec" if is_val else "train_av_aud_spec", np.float32)
        dt = self._gather_v3(p_arr, i_arr, "val_av_aud_dts" if is_val else "train_av_aud_dts", np.float32)
        return vv, sp, dt


class Stage0SSLHeads(nn.Module):
    """Temporary predictive-coding & cross-modal synchrony heads for Stage 0 (discarded after SSL)."""

    def __init__(self, d_embed: int = 512):
        super().__init__()
        self.periph_to_fovea_stats = nn.Sequential(nn.Linear(d_embed, d_embed), nn.GELU(), nn.Linear(d_embed, 12))
        self.fovea_recon = nn.Sequential(nn.Linear(d_embed, d_embed), nn.GELU(), nn.Linear(d_embed, 12))
        self.vid_future_pred = nn.Sequential(nn.Linear(d_embed * 2, d_embed), nn.GELU(), nn.Linear(d_embed, 48))
        self.aud_future_pred = nn.Sequential(nn.Linear(d_embed, d_embed), nn.GELU(), nn.Linear(d_embed, 64))
        self.vis_sync_proj = nn.Linear(d_embed * 2, 128, bias=False)
        self.aud_sync_proj = nn.Linear(d_embed, 128, bias=False)


def _fovea_quadrant_stats(fovea_f: torch.Tensor) -> torch.Tensor:
    dx = (fovea_f[:, :, :, 1:] - fovea_f[:, :, :, :-1]).abs()
    dy = (fovea_f[:, :, 1:, :] - fovea_f[:, :, :-1, :]).abs()
    quads = []
    for qi in range(2):
        for qj in range(2):
            sub = fovea_f[:, :, qi * 64 : (qi + 1) * 64, qj * 64 : (qj + 1) * 64]
            s_dx = dx[:, :, qi * 64 : (qi + 1) * 64, qj * 63 : (qj + 1) * 63].mean(dim=(2, 3))
            s_dy = dy[:, :, qi * 63 : (qi + 1) * 63, qj * 64 : (qj + 1) * 64].mean(dim=(2, 3))
            quads.append(torch.cat([sub.mean(dim=(2, 3)), sub.std(dim=(2, 3)), s_dx, s_dy], dim=-1))
    return torch.stack(quads, dim=1)  # [B, 4, 12]


def _variance_floor_loss(z: torch.Tensor) -> torch.Tensor:
    zf = z.float().reshape(-1, z.size(-1))
    if zf.size(0) < 4:
        return zf.new_tensor(0.0)
    std = torch.sqrt(zf.var(dim=0) + 1e-4)
    return F.relu(0.85 - std).mean()


def pretrain_stage0_sensory_ssl_fresh(
    sensory_stem: nn.Module,
    packed_dir: str | Path,
    device: torch.device,
    amp_dt: torch.dtype = torch.bfloat16,
    max_steps: int = 1200,
    batch_size: int = 48,
    eval_every: int = 200,
    lr: float = 1.5e-3,
    seed: int = 2026,
    save_ckpt_path: Optional[str | Path] = None,
    is_ddp: bool = False,
    rank: int = 0,
) -> Dict[str, Any]:
    """Fresh Step-0 zero-language Stage-0 sensory SSL pretraining on `packed_raw_mmap/`.

    Runs on `rank == 0` (fail-fast if `packed_dir` is missing on any rank), then broadcasts all
    `sensory_stem` weights across DDP ranks so every rank begins Stage 1 with bit-identical fresh
    Phase-0 `d_embed=512` V1/Cochlear weights!
    """
    # Validate data presence on ALL ranks first (fail-fast, never silent cold start!)
    ds = Stage0PackedRawMMap(packed_dir)

    report: Dict[str, Any] = {}
    if rank == 0:
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed) + 12500)
        retina = sensory_stem.retina
        audio_enc = sensory_stem.audio_enc
        heads = Stage0SSLHeads(d_embed=int(sensory_stem.d_embed)).to(device)
        params = list(retina.parameters()) + list(audio_enc.parameters()) + list(heads.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))

        def _ssl_loss(
            img_idx: np.ndarray,
            vid_idx: np.ndarray,
            aud_idx: np.ndarray,
            av_idx: np.ndarray,
            is_val: bool = False,
        ) -> torch.Tensor:
            loss_tot = torch.zeros((), device=device, dtype=torch.float32)

            # A. Still-image Peripheral -> Fovea predictive coding
            if img_idx.size > 0:
                p_np, f_np = ds.fetch_still(img_idx, is_val=is_val)
                p_f = torch.from_numpy(p_np).to(device=device, dtype=amp_dt) * (1.0 / 255.0)
                if f_np is not None:
                    f_f = torch.from_numpy(f_np).to(device=device, dtype=amp_dt) * (1.0 / 255.0)
                else:
                    f_f = F.interpolate(p_f.float(), size=(128, 128), mode="bilinear", align_corners=False).to(dtype=amp_dt)
                gt_q = _fovea_quadrant_stats(f_f.float())
                pp, fp = retina.encode_still(p_f, f_f)
                loss_tot = (
                    loss_tot
                    + F.mse_loss(heads.periph_to_fovea_stats(pp).float(), gt_q)
                    + 0.5 * F.mse_loss(heads.fovea_recon(fp).float(), gt_q)
                    + 0.15 * (_variance_floor_loss(pp) + _variance_floor_loss(fp))
                )

            # B. Video temporal future-half (`t=0..3 -> t=4..7`) predictive coding
            if vid_idx.size > 0:
                v_np = ds.fetch_video(vid_idx, is_val=is_val)
                v_all = torch.from_numpy(v_np).to(device=device, dtype=amp_dt) * (1.0 / 255.0)
                v_past, v_fut = v_all[:, :4], v_all[:, 4:]
                pp_v, fp_v = retina.encode_video(v_past)
                fut_pool = F.adaptive_avg_pool2d(v_fut.float().mean(dim=1), (4, 4)).reshape(v_all.size(0), 48)
                v_lat = torch.cat([pp_v.mean(dim=1), fp_v.mean(dim=1)], dim=-1)
                loss_tot = (
                    loss_tot
                    + F.mse_loss(heads.vid_future_pred(v_lat).float(), fut_pool)
                    + 0.10 * _variance_floor_loss(pp_v)
                )

            # C. Liquid-`dt` acoustic future envelope prediction (`t=0..15 -> t=16..23`)
            if aud_idx.size > 0:
                sp_np, dt_np = ds.fetch_audio(aud_idx, is_val=is_val)
                sp = torch.nan_to_num(torch.from_numpy(sp_np).to(device=device, dtype=amp_dt), nan=0.0, posinf=0.0, neginf=0.0)
                dt = torch.nan_to_num(torch.from_numpy(dt_np).to(device=device), nan=0.05, posinf=1.0, neginf=0.01).clamp(min=1e-4, max=5.0)
                ap_past = audio_enc(sp[:, :16], dt[:, :16])
                fut_sp = torch.cat([sp[:, 16:].float().mean(dim=1), sp[:, 16:].float().std(dim=1)], dim=-1)
                loss_tot = (
                    loss_tot
                    + F.mse_loss(heads.aud_future_pred(ap_past[:, -1]).float(), fut_sp)
                    + 0.10 * _variance_floor_loss(ap_past)
                )

            # D. Audio-Visual Synchrony InfoNCE
            if av_idx.size >= 8:
                vv_np, sp_np, dt_np = ds.fetch_av_both(av_idx, is_val=is_val)
                vv = torch.from_numpy(vv_np).to(device=device, dtype=amp_dt) * (1.0 / 255.0)
                sp = torch.nan_to_num(torch.from_numpy(sp_np).to(device=device, dtype=amp_dt), nan=0.0, posinf=0.0, neginf=0.0)
                dt = torch.nan_to_num(torch.from_numpy(dt_np).to(device=device), nan=0.05, posinf=1.0, neginf=0.01).clamp(min=1e-4, max=5.0)
                pp_av, fp_av = retina.encode_video(vv)
                ap_av = audio_enc(sp, dt)
                zv = F.normalize(heads.vis_sync_proj(torch.cat([pp_av.mean(dim=1), fp_av.mean(dim=1)], dim=-1)).float(), dim=-1)
                za = F.normalize(heads.aud_sync_proj(ap_av.mean(dim=1)).float(), dim=-1)
                logits_av = (zv @ za.t()) * 10.0
                lbl = torch.arange(zv.size(0), device=device)
                loss_tot = loss_tot + 0.25 * 0.5 * (F.cross_entropy(logits_av, lbl) + F.cross_entropy(logits_av.t(), lbl))

            return loss_tot

        @torch.no_grad()
        def _eval_val() -> float:
            retina.eval()
            audio_enc.eval()
            heads.eval()
            losses = []
            n_img = min(192, ds.n_val_img)
            n_vid = min(192, ds.n_val_av)
            n_aud = min(192, ds.n_val_aud)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                for i0 in range(0, n_img, 32):
                    ii = np.arange(i0, min(n_img, i0 + 32))
                    vi = np.arange(i0 % max(1, n_vid), min(n_vid, (i0 % max(1, n_vid)) + 32))
                    ai = np.arange(i0 % max(1, n_aud), min(n_aud, (i0 % max(1, n_aud)) + 32))
                    losses.append(float(_ssl_loss(ii, vi, ai, np.empty((0,), dtype=np.int64), is_val=True).item()))
            return float(np.mean(losses)) if losses else 0.0

        t0 = time.time()
        val_init = _eval_val()
        curve = [{"step": 0, "val_ssl_loss": round(val_init, 5)}]
        print(
            f"=== [Stage 0 Fresh SSL: d_embed={sensory_stem.d_embed}] "
            f"train=(img={ds.n_train_img}, aud={ds.n_train_aud}, av={ds.n_train_av}) | "
            f"val=(img={ds.n_val_img}, aud={ds.n_val_aud}, av={ds.n_val_av}) | init_val={val_init:.4f} ===",
            flush=True,
        )

        prev_val = val_init
        plateau_hits = 0
        eval_int = max(1, min(eval_every, max_steps))
        for st in range(1, max_steps + 1):
            retina.train()
            audio_enc.train()
            heads.train()
            opt.zero_grad(set_to_none=True)

            ii = rng.integers(0, ds.n_train_img, size=batch_size)
            vi = rng.integers(0, ds.n_train_av, size=max(4, batch_size // 2))
            ai = rng.integers(0, ds.n_train_aud, size=batch_size)
            avi = rng.choice(ds.train_av_both_idx, size=min(24, ds.train_av_both_idx.size), replace=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                loss = _ssl_loss(ii, vi, ai, avi, is_val=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            if st % eval_int == 0 or st == max_steps:
                v_ssl = _eval_val()
                rel_imp = (prev_val - v_ssl) / max(1e-6, abs(prev_val))
                curve.append(
                    {
                        "step": st,
                        "train_ssl_loss": round(float(loss.item()), 5),
                        "val_ssl_loss": round(v_ssl, 5),
                        "rel_improv": round(rel_imp, 4),
                    }
                )
                print(
                    f"  [Stage 0 SSL step={st}/{max_steps}] train={loss.item():.4f} | val={v_ssl:.4f} "
                    f"(rel_improv={rel_imp*100:.2f}%, {time.time()-t0:.1f}s)",
                    flush=True,
                )
                if st >= 600 and rel_imp < 0.015:
                    plateau_hits += 1
                    if plateau_hits >= 2:
                        print(f"  [Stage 0 SSL] Plateau reached at step={st}!", flush=True)
                        break
                else:
                    plateau_hits = 0
                prev_val = min(prev_val, v_ssl)

        report = {
            "source": str(ds.dir),
            "fresh_from_step0": True,
            "d_embed": int(sensory_stem.d_embed),
            "steps_completed": int(curve[-1]["step"]),
            "init_val_ssl_loss": round(val_init, 5),
            "final_val_ssl_loss": float(curve[-1]["val_ssl_loss"]),
            "elapsed_sec": round(time.time() - t0, 2),
            "curve": curve,
        }
        if save_ckpt_path is not None:
            sp = Path(save_ckpt_path)
            sp.parent.mkdir(parents=True, exist_ok=True)
            tmp = sp.parent / f".tmp_{sp.name}"
            torch.save(
                {
                    "retina": retina.state_dict(),
                    "audio_enc": audio_enc.state_dict(),
                    "d_embed": int(sensory_stem.d_embed),
                    "ssl_report": report,
                },
                tmp,
            )
            tmp.replace(sp)
            print(f"  [Stage 0 SSL] Saved fresh d_embed={sensory_stem.d_embed} sensory checkpoint -> {sp}", flush=True)

    # Broadcast fresh Stage-0 weights identically to all DDP ranks
    if is_ddp and dist.is_initialized() and dist.get_world_size() > 1:
        with torch.no_grad():
            for p in sensory_stem.parameters():
                dist.broadcast(p.data, src=0)
            for b in sensory_stem.buffers():
                dist.broadcast(b.data, src=0)
        dist.barrier()

    return report


def main() -> None:
    from weave.cortex import WeaveSensoryStem

    ap = argparse.ArgumentParser(description="Fresh Step-0 Zero-Language Stage-0 Sensory SSL Pretrainer (d_embed=512)")
    ap.add_argument("--packed-dir", type=str, default="data_world/stage0_sensory_ssl/packed_raw_mmap")
    ap.add_argument("--d-embed", type=int, default=512)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-ckpt", type=str, default="checkpoints/stage0_sensory_ssl_d512_fresh.pt")
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8) else torch.float32
    stem = WeaveSensoryStem(d_embed=args.d_embed, d_mel=32).to(dev)
    rep = pretrain_stage0_sensory_ssl_fresh(
        stem,
        packed_dir=args.packed_dir,
        device=dev,
        amp_dt=amp_dt,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        lr=args.lr,
        seed=args.seed,
        save_ckpt_path=args.out_ckpt,
    )
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
