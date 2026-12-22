"""Audio front-end: FFmpeg decoding, Silero VAD and chunk planning."""

from voice2srt.audio.vad import (
    VAD_CONTEXT_SIZE,
    VAD_FRAME_SIZE,
    SpeechSegment,
    SileroVad,
    VadResult,
    bundled_vad_model_path,
)
from voice2srt.audio.decoder import (
    DecodedAudio,
    check_ffmpeg_available,
    decode_audio,
    ffmpeg_executable,
    validate_audio_path,
)
from voice2srt.audio.chunk_planner import (
    CHUNK_OVERLAP_SAMPLES,
    AudioChunk,
    dedupe_units_by_chunk_ownership,
    local_to_global_units,
    merge_chunk_units,
    plan_chunks,
)

__all__ = [
    "CHUNK_OVERLAP_SAMPLES",
    "AudioChunk",
    "dedupe_units_by_chunk_ownership",
    "local_to_global_units",
    "merge_chunk_units",
    "plan_chunks",
    "DecodedAudio",
    "check_ffmpeg_available",
    "decode_audio",
    "ffmpeg_executable",
    "validate_audio_path",
    "VAD_CONTEXT_SIZE",
    "VAD_FRAME_SIZE",
    "SpeechSegment",
    "SileroVad",
    "VadResult",
    "bundled_vad_model_path",
]
