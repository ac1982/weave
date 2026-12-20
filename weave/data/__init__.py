"""Public data APIs. Importing schemas and curricula needs only the standard library."""

from importlib import import_module

# Keep legacy package exports without importing torch during CPU-only preflight.
_EXPORTS = {
    # Special Token IDs
    "ID_EOS": "weave.data.pyramid",
    "ID_PAD": "weave.data.pyramid",
    "ID_USER": "weave.data.pyramid",
    "ID_ASSISTANT": "weave.data.pyramid",
    "ID_VISION": "weave.data.pyramid",
    "ID_AUDIO": "weave.data.pyramid",
    "ID_FOVEA": "weave.data.pyramid",
    "ID_PERIPH": "weave.data.pyramid",
    "ID_MISSING_VISION": "weave.data.pyramid",
    "ID_MISSING_AUDIO": "weave.data.pyramid",
    "ID_EYES_CLOSED": "weave.data.pyramid",
    "ID_LANG_EN": "weave.data.pyramid",
    "ID_LANG_ZH": "weave.data.pyramid",
    "ID_EVENT_START": "weave.data.pyramid",
    "ID_EVENT_END": "weave.data.pyramid",
    "ID_STAGE1": "weave.data.pyramid",
    # Pool Constants
    "STAGE2_POOLS_V24576": "weave.data.pyramid",
    "STAGE3_POOLS_V24576": "weave.data.pyramid",
    "FACT_HEBBIAN_POOLS": "weave.data.pyramid",
    "COGNITIVE_MASKED_POOLS": "weave.data.pyramid",
    "PYRAMID_V1_STAGE2_POOLS": "weave.data.pyramid",
    "PYRAMID_V1_STAGE3_POOLS": "weave.data.pyramid",
    "PYRAMID_V1_STAGE4_TEXT_POOLS": "weave.data.pyramid",
    "PYRAMID_V1_P0_V2_ADDON_POOLS": "weave.data.pyramid",
    "DATASETS_V3_S3_ROOT": "weave.data.datasets_v3_registry",
    "DATASETS_V3_POOLS": "weave.data.datasets_v3_registry",
    "DATASETS_V3_BACKBONE_POOLS": "weave.data.datasets_v3_registry",
    "GEN2_V3_30B_FLOOR_TARGETS": "weave.data.datasets_v3_registry",
    "GEN2_V3_30B_WEIGHTS": "weave.data.datasets_v3_registry",
    "validate_v3_epoch_budget": "weave.data.datasets_v3_registry",
    # Pyramid & Developmental Loaders
    "PyramidStage1MMapDataset": "weave.data.pyramid",
    "PyramidStage4MultimodalDataset": "weave.data.pyramid",
    "_load_pyramid_stage1_dataset": "weave.data.pyramid",
    "_load_pyramid_stage4_multimodal_dataset": "weave.data.pyramid",
    "_load_stage1_packed_dataset": "weave.data.pyramid",
    "PackedMMapSensoryStage1Pool": "weave.data.pyramid",
    "assemble_media_pack_from_events": "weave.data.pyramid",
    "ShardPoolMMap": "weave.data.pyramid",
    "_normalize_row_loss_mask": "weave.data.pyramid",
    "DevelopmentalV24576Stream": "weave.data.pyramid",
    # Byte Codec
    "VOCAB_SIZE_BYTE": "weave.weave_byte_codec",
    "SPECIAL_CUTOFF": "weave.weave_byte_codec",
    "BYTE_OFFSET": "weave.weave_byte_codec",
    "SPECIAL_TOKENS_V288": "weave.weave_byte_codec",
    "SPECIAL_STR_TO_ID": "weave.weave_byte_codec",
    "SPECIAL_ID_TO_STR": "weave.weave_byte_codec",
    "ROLE_SPECIAL": "weave.weave_byte_codec",
    "ROLE_INTRA_WORD_ASCII": "weave.weave_byte_codec",
    "ROLE_INTRA_UTF8_CONT": "weave.weave_byte_codec",
    "ROLE_WORD_START_ASCII": "weave.weave_byte_codec",
    "ROLE_UTF8_LEAD_CHAR": "weave.weave_byte_codec",
    "ROLE_BOUNDARY_WS_PUNCT": "weave.weave_byte_codec",
    "WeaveByteCodec": "weave.weave_byte_codec",
    "build_v24576_to_v288_lut": "weave.weave_byte_codec",
    "transcode_v24576_array_to_v288": "weave.weave_byte_codec",
    "classify_byte_roles": "weave.weave_byte_codec",
    "run_byte_codec_selftest": "weave.weave_byte_codec",
    # Vocab Adapter
    "load_tokenizer_for_vocab": "weave.weave_vocab_adapter",
    "retokenize_1d_array": "weave.weave_vocab_adapter",
    "ensure_adapted_1d_shard": "weave.weave_vocab_adapter",
    "ensure_adapted_stage1_packed_dir": "weave.weave_vocab_adapter",
    # Stage-0 Sensory SSL
    "REQUIRED_STAGE0_FILES": "weave.data.schema",
    "Stage0PackedRawMMap": "weave.stage0_sensory_ssl",
    "Stage0SSLHeads": "weave.stage0_sensory_ssl",
    "pretrain_stage0_sensory_ssl_fresh": "weave.stage0_sensory_ssl",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
