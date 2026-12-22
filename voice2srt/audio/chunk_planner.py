"""Chunk planning over the full decoded PCM stream (design 7.1).

Speech segments come from frame-level VAD. Adjacent segments are grouped into
contiguous PCM slices: normally chunks are cut at the center of a silent gap
(preferring a long pause near the 30 s target), never inside speech, and keep
all pauses inside the slice at their original sample positions.

If one continuous speech span exceeds the hard maximum (60 s), there is no
silent frame to cut at. Such spans are split near the 30 s target at the
lowest-energy 100 ms window, with one second of overlap on each side of the
cut. Overlap chunks carry ``owned_start_sample`` / ``owned_end_sample``;
aligned units are assigned to the chunk that owns their midpoint, which
removes duplicates from the overlap region.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from voice2srt.config import SAMPLE_RATE, ChunkingConfig
from voice2srt.core.models import AlignedUnit
from voice2srt.audio.vad import VadResult

CHUNK_OVERLAP_SAMPLES = SAMPLE_RATE  # 1 s on each side of an energy-fallback cut
ENERGY_WINDOW_SAMPLES = SAMPLE_RATE // 10  # 100 ms
ENERGY_WINDOW_HALF = ENERGY_WINDOW_SAMPLES // 2
ENERGY_HOP_SAMPLES = SAMPLE_RATE // 100  # 10 ms
ENERGY_SEARCH_RADIUS_SAMPLES = 2 * SAMPLE_RATE  # search +/-2 s around target
TARGET_TOLERANCE_SAMPLES = 2 * SAMPLE_RATE  # pauses within +/-2 s count as "near target"


@dataclass(frozen=True)
class AudioChunk:
    """One contiguous PCM slice and its ownership range.

    ``[start_sample, end_sample)`` is the slice fed to ASR/alignment.
    ``[owned_start_sample, owned_end_sample)`` is the core range used for
    midpoint ownership; for normal chunks the two ranges are identical. For
    an energy-fallback cut at ``c`` with overlap ``O``, the left chunk's slice
    ends at ``c + O`` while its owned range ends at ``c``; the right chunk's
    slice starts at ``c - O`` while its owned range starts at ``c``.
    """

    index: int
    start_sample: int
    end_sample: int
    owned_start_sample: int
    owned_end_sample: int

    def __post_init__(self) -> None:
        for name in ("index", "start_sample", "end_sample", "owned_start_sample", "owned_end_sample"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"AudioChunk.{name} 必须是整数")
        if self.index < 0:
            raise ValueError("AudioChunk.index 不能为负")
        if self.start_sample < 0 or self.end_sample <= self.start_sample:
            raise ValueError("AudioChunk 音频区间无效")
        if self.owned_start_sample < self.start_sample:
            raise ValueError("AudioChunk 归属区间必须位于音频区间内")
        if self.owned_end_sample > self.end_sample:
            raise ValueError("AudioChunk 归属区间必须位于音频区间内")
        if self.owned_end_sample <= self.owned_start_sample:
            raise ValueError("AudioChunk 归属区间不能为空")

    @property
    def length_samples(self) -> int:
        return self.end_sample - self.start_sample

    @property
    def owned_length_samples(self) -> int:
        return self.owned_end_sample - self.owned_start_sample

    @property
    def overlap_before_samples(self) -> int:
        """Samples at the slice start that precede the owned core."""
        return self.owned_start_sample - self.start_sample

    @property
    def overlap_after_samples(self) -> int:
        """Samples at the slice end that follow the owned core."""
        return self.end_sample - self.owned_end_sample

    @property
    def has_overlap(self) -> bool:
        return self.overlap_before_samples > 0 or self.overlap_after_samples > 0

    def slice_pcm(self, pcm: object) -> np.ndarray:
        """Return a copy of this chunk's PCM samples."""
        return np.array(pcm[self.start_sample : self.end_sample], dtype=np.float32, copy=True)  # type: ignore[index]


@dataclass(frozen=True)
class _Cut:
    position: int
    left_overlap: int  # how far the left chunk extends past the cut
    right_overlap: int  # how far the right chunk starts before the cut


def _clamp(value: float, low: float, high: float) -> int:
    return int(min(high, max(low, value)))


def _choose_candidate(
    candidates: Sequence[tuple[int, int, int]],
    target_samples: int,
) -> int | None:
    """Pick a cut among ``(cut, gap_length, duration)`` candidates.

    Candidates within +/-2 s of the target are considered "near target"; among
    them the longest pause wins (ties: closer to target, then earlier cut).
    Otherwise the candidate closest to the target wins (ties: longer pause,
    then earlier cut).
    """
    if not candidates:
        return None
    close = [item for item in candidates if abs(item[2] - target_samples) <= TARGET_TOLERANCE_SAMPLES]
    if close:
        best = max(close, key=lambda item: (item[1], -abs(item[2] - target_samples), -item[0]))
    else:
        best = min(
            candidates,
            key=lambda item: (abs(item[2] - target_samples), -item[1], item[0]),
        )
    return best[0]


def _window_energy(pcm: object, start: int, end: int) -> float:
    window = np.asarray(pcm[start:end], dtype=np.float64)  # type: ignore[index]
    if window.size == 0:
        return math.inf
    return float(np.dot(window, window) / window.size)


def _choose_energy_cut(
    pcm: object | None,
    *,
    segment_start: int,
    segment_end: int,
    chunk_start: int,
    audio_start: int,
    target_samples: int,
    max_samples: int,
    overlap_samples: int,
) -> int:
    """Cut inside a continuous speech span near the target or lowest energy."""
    desired = chunk_start + target_samples
    hard_low = max(segment_start + ENERGY_WINDOW_HALF, chunk_start + 1)
    hard_high = min(
        segment_end - ENERGY_WINDOW_HALF,
        audio_start + max_samples - overlap_samples,
    )
    if hard_low > hard_high:
        # Degenerate short/edge case: clamp to a valid interior sample.
        fallback_high = max(chunk_start + 1, min(segment_end - 1, audio_start + max_samples - overlap_samples))
        return _clamp(desired, chunk_start + 1, fallback_high)

    search_low = max(hard_low, desired - ENERGY_SEARCH_RADIUS_SAMPLES)
    search_high = min(hard_high, desired + ENERGY_SEARCH_RADIUS_SAMPLES)
    if search_low > search_high:
        search_low = search_high = _clamp(desired, hard_low, hard_high)

    if pcm is None:
        return _clamp(desired, search_low, search_high)

    try:
        pcm_length = len(pcm)  # type: ignore[arg-type]
    except TypeError:
        pcm_length = 0

    centers = list(range(int(math.ceil(search_low)), int(math.floor(search_high)) + 1, ENERGY_HOP_SAMPLES))
    if not centers or centers[-1] < search_high:
        centers.append(int(search_high))
    best_center: int | None = None
    best_key: tuple[float, int, int] | None = None
    for center in centers:
        if center < search_low or center > search_high:
            continue
        window_start = center - ENERGY_WINDOW_HALF
        window_end = center + ENERGY_WINDOW_HALF
        if window_start < 0 or (pcm_length and window_end > pcm_length):
            continue
        energy = _window_energy(pcm, window_start, window_end)
        key = (energy, abs(center - desired), center)
        if best_key is None or key < best_key:
            best_key = key
            best_center = center
    if best_center is None:
        return _clamp(desired, search_low, search_high)
    return int(best_center)


def _normalize_speech_segments(
    vad: VadResult | None,
    total_samples: int,
) -> tuple[tuple[int, int], ...]:
    if vad is None or not vad.available:
        return ((0, total_samples),)
    if vad.total_samples not in (0, total_samples):
        raise ValueError("VadResult.total_samples 与 total_samples 不一致")
    segments: list[tuple[int, int]] = []
    for segment in vad.speech_segments:
        start = max(0, min(segment.start_sample, total_samples))
        end = max(0, min(segment.end_sample, total_samples))
        if end > start:
            segments.append((start, end))
    segments.sort()
    # Defensive: merge overlapping segments from hand-built VadResult objects.
    merged: list[tuple[int, int]] = []
    for start, end in segments:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    if not merged:
        # Silence-only or VAD-detected no speech: treat the stream as one
        # continuous span so fallback splitting still bounds chunk length.
        return ((0, total_samples),)
    return tuple(merged)


def plan_chunks(
    total_samples: int,
    vad: VadResult | None,
    *,
    pcm: object | None = None,
    chunking: ChunkingConfig | None = None,
) -> list[AudioChunk]:
    """Plan contiguous ASR/alignment chunks over the decoded PCM stream.

    Args:
        total_samples: Number of 16 kHz samples in the decoded audio.
        vad: Frame-level VAD result; ``None`` or unavailable degrades to
            treating the whole file as one continuous speech span.
        pcm: Optional 1-D PCM array/memmap used to find the lowest-energy
            100 ms window for >max continuous speech. Without it the cut is
            placed at the target position.
        chunking: Target/max chunk durations (defaults: 30 s / 60 s).
    """
    if isinstance(total_samples, bool) or not isinstance(total_samples, int):
        raise TypeError("total_samples 必须是整数")
    if total_samples <= 0:
        raise ValueError("total_samples 必须为正")
    if vad is not None and vad.total_samples not in (0, total_samples):
        raise ValueError("VadResult.total_samples 与 total_samples 不一致")
    cfg = chunking if chunking is not None else ChunkingConfig()
    target_samples = max(1, int(round(cfg.target_s * SAMPLE_RATE)))
    max_samples = max(target_samples, int(round(cfg.max_s * SAMPLE_RATE)))

    if total_samples <= target_samples:
        return [AudioChunk(0, 0, total_samples, 0, total_samples)]

    overlap_samples = CHUNK_OVERLAP_SAMPLES
    segments = list(_normalize_speech_segments(vad, total_samples))
    cuts: list[_Cut] = []
    chunk_start = 0
    prev_right_overlap = 0
    index = 0
    final_end = total_samples

    while index < len(segments):
        while index < len(segments) and segments[index][1] <= chunk_start:
            index += 1
        if index >= len(segments):
            final_end = total_samples
            break

        audio_start = max(0, chunk_start - prev_right_overlap)
        remaining_speech_end = segments[-1][1]

        # The rest fits one target-sized chunk (include trailing silence if it
        # still respects the hard maximum; otherwise trim at last speech).
        if remaining_speech_end - audio_start <= target_samples:
            final_end = (
                total_samples if total_samples - audio_start <= max_samples else remaining_speech_end
            )
            break

        candidates: list[tuple[int, int, int]] = []
        for j in range(index, len(segments) - 1):
            gap_start = segments[j][1]
            gap_end = segments[j + 1][0]
            if gap_end <= gap_start:
                continue
            low = max(gap_start, chunk_start + 1)
            high = min(gap_end, audio_start + max_samples)
            if low > high:
                continue
            center = (gap_start + gap_end) // 2
            cut_position = _clamp(center, low, high)
            if cut_position <= chunk_start or cut_position > total_samples:
                continue
            duration = cut_position - audio_start
            if duration > max_samples:
                continue
            candidates.append((cut_position, gap_end - gap_start, duration))

        chosen = _choose_candidate(candidates, target_samples)
        if chosen is not None:
            cuts.append(_Cut(chosen, 0, 0))
            chunk_start = chosen
            prev_right_overlap = 0
            while index < len(segments) and segments[index][1] <= chosen:
                index += 1
            continue

        # No silent gap can be used. Either the remaining speech still fits
        # the hard maximum, or we must cut in leading silence / inside speech.
        if remaining_speech_end - audio_start <= max_samples:
            final_end = (
                total_samples if total_samples - audio_start <= max_samples else remaining_speech_end
            )
            break

        seg_start, seg_end = segments[index]
        desired = chunk_start + target_samples

        if seg_start > chunk_start:
            desired_inside_speech = (
                seg_start + ENERGY_WINDOW_HALF < desired < seg_end - ENERGY_WINDOW_HALF
                and desired <= audio_start + max_samples - overlap_samples
            )
            if not desired_inside_speech:
                if seg_start <= audio_start + max_samples:
                    cut_position = seg_start
                else:
                    cut_position = audio_start + target_samples
                cut_position = _clamp(
                    cut_position,
                    chunk_start + 1,
                    min(seg_start, audio_start + max_samples),
                )
                cuts.append(_Cut(cut_position, 0, 0))
                chunk_start = cut_position
                prev_right_overlap = 0
                continue

        # Continuous speech > max: energy-lowest 100 ms window near target,
        # one second of overlap on both sides of the cut.
        cut_position = _choose_energy_cut(
            pcm,
            segment_start=seg_start,
            segment_end=seg_end,
            chunk_start=chunk_start,
            audio_start=audio_start,
            target_samples=target_samples,
            max_samples=max_samples,
            overlap_samples=overlap_samples,
        )
        if cut_position <= chunk_start or cut_position >= seg_end:
            # Should be unreachable for spans longer than max; keep a safe cut.
            cut_position = max(chunk_start + 1, min(seg_end - 1, chunk_start + target_samples))
        cuts.append(_Cut(cut_position, overlap_samples, overlap_samples))
        segments[index : index + 1] = [(seg_start, cut_position), (cut_position, seg_end)]
        index += 1  # point at the right remainder
        chunk_start = cut_position
        prev_right_overlap = overlap_samples
        continue

    chunks: list[AudioChunk] = []
    cut_count = len(cuts)
    for chunk_index in range(cut_count + 1):
        owned_start = 0 if chunk_index == 0 else cuts[chunk_index - 1].position
        owned_end = final_end if chunk_index == cut_count else cuts[chunk_index].position
        if owned_end <= owned_start:
            continue
        audio_start = owned_start - (cuts[chunk_index - 1].right_overlap if chunk_index > 0 else 0)
        audio_end = owned_end + (cuts[chunk_index].left_overlap if chunk_index < cut_count else 0)
        audio_start = max(0, audio_start)
        audio_end = min(total_samples, audio_end)
        chunks.append(
            AudioChunk(
                index=len(chunks),
                start_sample=audio_start,
                end_sample=audio_end,
                owned_start_sample=owned_start,
                owned_end_sample=owned_end,
            )
        )
    return chunks


# ---------------------------------------------------------------------------
# Alignment unit mapping / overlap deduplication
# ---------------------------------------------------------------------------


def local_to_global_units(chunk: AudioChunk, units: Sequence[AlignedUnit]) -> list[AlignedUnit]:
    """Offset chunk-local aligned units by the chunk's absolute start sample."""
    result: list[AlignedUnit] = []
    length = chunk.length_samples
    for unit in units:
        if unit.start_sample < 0 or unit.end_sample > length:
            raise ValueError(
                f"对齐单元超出分块 {chunk.index} 范围："
                f"[{unit.start_sample}, {unit.end_sample}) 不在 [0, {length}) 内"
            )
        result.append(
            AlignedUnit(
                text=unit.text,
                char_start=unit.char_start,
                char_end=unit.char_end,
                start_sample=chunk.start_sample + unit.start_sample,
                end_sample=chunk.start_sample + unit.end_sample,
                confidence=unit.confidence,
            )
        )
    return result


def _unit_in_owned_range(
    unit: AlignedUnit,
    chunk: AudioChunk,
    *,
    is_last: bool,
) -> bool:
    # Compare midpoints without floating point: midpoint*2 = start + end.
    midpoint2 = unit.start_sample + unit.end_sample
    if midpoint2 < chunk.owned_start_sample * 2:
        return False
    if is_last:
        return midpoint2 <= chunk.owned_end_sample * 2
    return midpoint2 < chunk.owned_end_sample * 2


def dedupe_units_by_chunk_ownership(
    chunks: Sequence[AudioChunk],
    global_units_by_chunk: Mapping[int, Sequence[AlignedUnit]],
) -> list[AlignedUnit]:
    """Keep each global unit only in the chunk that owns its time midpoint.

    Units in the overlap region exist in both neighboring chunks after
    alignment; midpoint ownership assigns each unit to exactly one chunk and
    removes the duplicate. Chunks outside their owned range are ignored.
    """
    ordered = sorted(chunks, key=lambda chunk: chunk.index)
    if not ordered:
        return []
    result: list[AlignedUnit] = []
    for position, chunk in enumerate(ordered):
        units = global_units_by_chunk.get(chunk.index, ())
        is_last = position == len(ordered) - 1
        kept = [unit for unit in units if _unit_in_owned_range(unit, chunk, is_last=is_last)]
        kept.sort(key=lambda unit: (unit.start_sample, unit.end_sample))
        result.extend(kept)
    return result


def merge_chunk_units(
    chunks: Sequence[AudioChunk],
    local_units_by_chunk: Mapping[int, Sequence[AlignedUnit]],
) -> list[AlignedUnit]:
    """Convert local aligned units to global time and deduplicate overlaps."""
    ordered = sorted(chunks, key=lambda chunk: chunk.index)
    global_units: dict[int, list[AlignedUnit]] = {}
    for chunk in ordered:
        local_units = local_units_by_chunk.get(chunk.index, ())
        global_units[chunk.index] = local_to_global_units(chunk, local_units)
    return dedupe_units_by_chunk_ownership(ordered, global_units)


__all__ = [
    "CHUNK_OVERLAP_SAMPLES",
    "ENERGY_HOP_SAMPLES",
    "ENERGY_SEARCH_RADIUS_SAMPLES",
    "ENERGY_WINDOW_HALF",
    "ENERGY_WINDOW_SAMPLES",
    "TARGET_TOLERANCE_SAMPLES",
    "AudioChunk",
    "dedupe_units_by_chunk_ownership",
    "local_to_global_units",
    "merge_chunk_units",
    "plan_chunks",
]
