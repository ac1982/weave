"""On-disk sensory file contracts shared by packing, CPU preflight and mmap readers.

Keep this module stdlib-only. Stage 0 splits all tensors. In 1F the token, offset
and metadata arrays are split, while media are shared and may have zero rows.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SensoryTensor:
    group: str
    dtype: str
    shape: tuple[int, ...]  # trailing dimensions, excluding the sample count
    alternate_shapes: tuple[tuple[int, ...], ...] = ()

    @property
    def shapes(self) -> tuple[tuple[int, ...], ...]:
        return (self.shape, *self.alternate_shapes)


# Names include the storage suffix. The stem before it is also the loader attribute.
MEDIA = {
    "img_periph_u8": SensoryTensor("img", "u1", (3, 64, 64)),
    "img_fovea_u8": SensoryTensor("img", "u1", (3, 128, 128)),
    "aud_spec_f16": SensoryTensor("aud", "f2", (24, 32)),
    "aud_dts_f16": SensoryTensor("aud", "f2", (24,)),
    "av_video_u8": SensoryTensor("av", "u1", (8, 3, 64, 64)),
    "av_aud_spec_f16": SensoryTensor("av", "f2", (24, 32)),
    "av_aud_dts_f16": SensoryTensor("av", "f2", (24,)),
}

STAGE0_TENSORS = {
    **MEDIA,
    # Current packer writes two observation flags. Historical packs use a bit mask.
    "av_obs_mask_u8": SensoryTensor("av", "u1", (2,), ((),)),
}
STAGE0_FILES = {
    f"{split}_{name}.npy": spec
    for split in ("train", "val")
    for name, spec in STAGE0_TENSORS.items()
}
REQUIRED_STAGE0_FILES = tuple(STAGE0_FILES)
STAGE0_PAIRED_GROUPS = tuple(
    (f"{split}_{group}", tuple(
        f"{split}_{name}.npy" for name, spec in STAGE0_TENSORS.items() if spec.group == group
    ))
    for split in ("train", "val")
    for group in ("img", "aud", "av")
)

# `datasets_v3/0f_sensory_ssl/<pool>/` multi-pool AV layout (8 files per pool subdirectory)
STAGE0_V3_AV_TENSORS = {
    name: spec for name, spec in STAGE0_TENSORS.items() if spec.group == "av"
}
STAGE0_V3_AV_FILES = {
    f"{split}_{name}.npy": spec
    for split in ("train", "val")
    for name, spec in STAGE0_V3_AV_TENSORS.items()
}
REQUIRED_STAGE0_V3_AV_FILES = tuple(STAGE0_V3_AV_FILES)
STAGE0_V3_AV_PAIRED_GROUPS = tuple(
    (f"{split}_av", tuple(f"{split}_{name}.npy" for name in STAGE0_V3_AV_TENSORS))
    for split in ("train", "val")
)


def stage1_core_files(split: str) -> tuple[str, ...]:
    return tuple(f"{split}_{field}.npy" for field in ("toks", "offsets", "meta"))


def stage1_files(split: str) -> tuple[str, ...]:
    return stage1_core_files(split) + tuple(f"{name}.npy" for name in MEDIA)
