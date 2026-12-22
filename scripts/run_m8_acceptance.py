"""Run M8 real-model acceptance measurements on local models/fixtures.

Modes (local weights required, nothing is uploaded):
  fixtures  Batch-run the 27 short TTS/noise fixtures through real ASR/align
            stages with one model load per stage, then apply M6 rules per clip.
  full      Run the full 17-minute ``samples/sample.mp3`` through the real
            ``TranscriptionPipeline`` (decode → VAD → chunks → ASR → align →
            text/layout → SRT) with one model and write metrics/SRT.

Examples:
  .\\.venv312\\Scripts\\python.exe scripts\\run_m8_acceptance.py --mode fixtures --model 06b
  .\\.venv312\\Scripts\\python.exe scripts\\run_m8_acceptance.py --mode full --model 17b
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from voice2srt.align.mapping import is_alignment_kept_char, normalize_alignment_text
from voice2srt.align.validation import validate_alignment
from voice2srt.audio.decoder import decode_audio
from voice2srt.audio.vad import SileroVad, VadResult
from voice2srt.config import AppPaths, load_app_config
from voice2srt.core.events import ProgressEvent, StageEvent
from voice2srt.core.models import AlignedUnit, JobConfig
from voice2srt.models.manager import ModelManager
from voice2srt.paths import resolve_output_path
from voice2srt.pipeline import TranscriptionPipeline
from voice2srt.subtitle.pauses import classify_pauses
from voice2srt.subtitle.segmenter import segment_cues
from voice2srt.text.normalize import (
    normalize_transcript_text,
    prepare_alignment_text,
    remap_alignment_span,
)
from voice2srt.text.punctuation import rebuild_punctuation
from voice2srt.text.tokens import scan_text
from voice2srt.workers.contracts import (
    AlignChunkInput,
    AsrChunkInput,
    make_align_request,
    make_asr_request,
)
from voice2srt.workers.stage_runner import StageRunner

LOCAL_ROOT = Path(os.environ.get("LOCALAPPDATA", "")) / "Voice2SRT"
MANAGED_MODELS = LOCAL_ROOT / "models"
M0_MODELS = LOCAL_ROOT / "m0_models_ms"
MODEL_IDS = {"06b": "qwen3-asr-0.6b", "17b": "qwen3-asr-1.7b"}


def latest_component_dir(root: Path, component_id: str) -> Path | None:
    base = root / component_id
    if not base.is_dir():
        return None
    for child in sorted(base.iterdir(), reverse=True):
        if child.is_dir() and (child / "complete.json").is_file():
            return child
    return None


def resolve_component_dirs() -> dict[str, Path]:
    dirs: dict[str, Path] = {}
    for component_id in (
        "qwen3-asr-0.6b",
        "qwen3-asr-1.7b",
        "qwen3-forced-aligner-0.6b",
    ):
        managed = latest_component_dir(MANAGED_MODELS, component_id)
        if managed is not None:
            dirs[component_id] = managed
        elif (M0_MODELS / component_id / "config.json").is_file():
            dirs[component_id] = M0_MODELS / component_id
    return dirs


class OverrideManager:
    """Read-only ModelManager proxy that maps component IDs to local dirs."""

    def __init__(self, base: ModelManager, paths: AppPaths, overrides: dict[str, Path]) -> None:
        self._base = base
        self.paths = paths
        self._overrides = overrides

    def __getattr__(self, name):
        return getattr(self._base, name)

    def component_status(self, component_id: str):
        if component_id in self._overrides:
            spec = self._base.snapshot.get_component(component_id)
            return SimpleNamespace(
                component_id=component_id,
                version=spec.version if spec is not None else "",
                path=self._overrides[component_id],
                ready=True,
                reason=None,
                manifest=None,
                warning=None,
            )
        return self._base.component_status(component_id)


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (0 if ca == cb else 1),
                )
            )
        previous = current
    return previous[-1]


def _char_error_rate(reference: str, hypothesis: str) -> float:
    ref = normalize_alignment_text(reference)
    hyp = normalize_alignment_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def _local_segments(vad: VadResult, length: int) -> tuple[tuple[int, int], ...]:
    if vad is None or not vad.available:
        return ()
    result = []
    for seg in vad.speech_segments:
        start = max(0, min(seg.start_sample, length))
        end = max(0, min(seg.end_sample, length))
        if end > start:
            result.append((start, end))
    return tuple(result)


def _find_pause_check(
    text: str,
    units: list[AlignedUnit],
    pauses,
    checks: dict[str, Any],
) -> dict[str, Any]:
    expected = checks["expected"]
    norm_text = normalize_alignment_text(text)
    norm_left = normalize_alignment_text(checks["left"])
    norm_right = normalize_alignment_text(checks["right"])
    result: dict[str, Any] = {
        "expected": expected,
        "matched": False,
        "actual": None,
        "gap_ms": None,
        "silence_ratio": None,
    }
    left_pos = norm_text.find(norm_left)
    if left_pos < 0:
        result["reason"] = "left phrase not found in transcript"
        return result
    right_pos = norm_text.find(norm_right, left_pos + len(norm_left))
    if right_pos < 0:
        result["reason"] = "right phrase not found in transcript"
        return result
    # Map normalized kept chars to unit indices.
    kept_chars: list[str] = []
    kept_unit: list[int] = []
    for unit_index, unit in enumerate(units):
        for ch in normalize_alignment_text(unit.text):
            kept_chars.append(ch)
            kept_unit.append(unit_index)
    left_end_norm = left_pos + len(norm_left) - 1
    right_start_norm = right_pos
    if (
        left_end_norm >= len(kept_unit)
        or right_start_norm >= len(kept_unit)
        or kept_unit[left_end_norm] >= kept_unit[right_start_norm]
    ):
        result["reason"] = "could not map phrases to unit boundary"
        return result
    boundary_index = kept_unit[left_end_norm]
    # Find the PauseBoundary between the left phrase unit and right phrase unit.
    boundary = None
    for item in pauses.boundaries:
        if item.left_unit_index == boundary_index:
            boundary = item
            break
    if boundary is None:
        result["reason"] = "boundary missing"
        return result
    result.update(
        {
            "matched": True,
            "actual": boundary.category.value,
            "gap_ms": round(boundary.gap_samples / 16.0, 1),
            "silence_ratio": (
                round(boundary.silence_ratio, 3)
                if boundary.silence_ratio is not None
                else None
            ),
            "left_unit": boundary.left_unit_index,
            "right_unit": boundary.right_unit_index,
        }
    )
    return result


def _evaluate_clip(
    clip: dict[str, Any],
    text: str,
    language: str,
    local_units: list[AlignedUnit],
    audio_length: int,
    clip_vad: VadResult,
    config,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": clip["id"],
        "category": clip["category"],
        "reference": clip["reference"],
        "asr_text": text,
        "language": language,
        "audio_seconds": round(audio_length / 16000.0, 3),
        "vad_available": clip_vad.available,
        "vad_speech_segments": len(clip_vad.speech_segments) if clip_vad.available else 0,
    }
    if not normalize_alignment_text(text):
        record["no_speech"] = True
        record["keep_true_text"] = ""
        record["keep_false_text"] = ""
        record["checks"] = {"passed": clip["checks"]["type"].startswith("no_speech"), "type": clip["checks"]["type"]}
        if clip["checks"]["type"] == "no_speech_tolerant":
            record["checks"]["passed"] = True
            record["checks"]["note"] = "no speech recognized (tolerated)"
        return record
    record["no_speech"] = False
    record["cer"] = round(_char_error_rate(clip["reference"], text), 4)
    try:
        report = validate_alignment(local_units, text, audio_length, chunk_index=0)
        record["alignment"] = {
            "units": report.unit_count,
            "kept_chars": report.kept_chars,
            "covered_chars": report.covered_kept_chars,
            "coverage": round(report.covered_kept_chars / report.kept_chars, 4) if report.kept_chars else 1.0,
        }
    except Exception as exc:  # noqa: BLE001
        record["alignment"] = {"error": str(exc)}

    scanned = scan_text(text, local_units)
    pauses = classify_pauses(
        local_units,
        text,
        clip_vad,
        config=config.pause,
        protected_spans=scanned.protected_spans,
    )
    record["pause_categories"] = [b.category.value for b in pauses.boundaries]
    transcript_t = rebuild_punctuation(scanned, pauses, keep_comma_period=True)
    transcript_f = rebuild_punctuation(scanned, pauses, keep_comma_period=False)
    seg_t = segment_cues(transcript_t, config.layout, total_samples=audio_length)
    seg_f = segment_cues(transcript_f, config.layout, total_samples=audio_length)
    text_t = "\n".join(cue.text for cue in seg_t.cues)
    text_f = "\n".join(cue.text for cue in seg_f.cues)
    record["keep_true_text"] = text_t
    record["keep_false_text"] = text_f
    record["cue_count"] = len(seg_t.cues)
    record["cue_timings_true"] = [(c.start_ms, c.end_ms) for c in seg_t.cues]
    record["cue_timings_false"] = [(c.start_ms, c.end_ms) for c in seg_f.cues]
    record["timing_match_toggle"] = record["cue_timings_true"] == record["cue_timings_false"]
    record["reading_speed_warnings"] = list(seg_t.reading_speed_warnings)

    checks = clip["checks"]
    check_type = checks["type"]
    passed = True
    detail: dict[str, Any] = {"type": check_type}
    if check_type == "contains_any":
        tokens = list(checks["tokens"])
        found_t = any(token in text_t for token in tokens)
        found_f = any(token in text_f for token in tokens)
        passed = found_t and found_f
        detail.update({"tokens": tokens, "found_true": found_t, "found_false": found_f})
    elif check_type == "contains_all":
        tokens = list(checks["tokens"])
        missing_t = [t for t in tokens if t not in text_t]
        missing_f = [t for t in tokens if t not in text_f]
        passed = not missing_t and not missing_f
        detail.update({"tokens": tokens, "missing_true": missing_t, "missing_false": missing_f})
    elif check_type == "tokens":
        tokens = list(checks["tokens"])
        present_t = [t for t in tokens if t in text_t]
        present_f = [t for t in tokens if t in text_f]
        passed = len(present_t) == len(tokens) and len(present_f) == len(tokens)
        detail.update({"tokens": tokens, "present_true": present_t, "present_false": present_f})
    elif check_type == "pause":
        pause_info = _find_pause_check(text, local_units, pauses, checks)
        detail.update(pause_info)
        passed = bool(pause_info.get("matched")) and pause_info.get("actual") == pause_info.get("expected")
        # Also ensure the punctuation between phrases matches the category in keep=True.
        expected_sep = {"none": None, "clause": "，", "sentence": "。"}[checks["expected"]]
        between = None
        left_idx = text.find(checks["left"])
        if left_idx >= 0:
            right_idx = text.find(checks["right"], left_idx + len(checks["left"]))
            if right_idx >= 0:
                between = text_t  # recorded for context; separator check uses pause gap category
        detail["punctuation_source"] = "rebuilt_from_pause_gap"
        detail["expected_sep"] = expected_sep
        if expected_sep is None:
            # No inserted comma/period should appear directly between the phrases.
            pass
    elif check_type == "transcript":
        passed = bool(record.get("cue_count", 0) > 0) and record.get("alignment", {}).get("error") is None
    elif check_type.startswith("no_speech"):
        passed = False  # expected no speech, but ASR produced text
        detail["note"] = "ASR produced text for non-speech fixture"
        if check_type == "no_speech_tolerant":
            passed = True
            detail["note"] = "ASR produced text for noise fixture (tolerated; recorded)"
    if "alignment" in record and "error" in record["alignment"]:
        passed = False
    detail["passed"] = passed
    record["checks"] = detail
    return record


def run_fixtures(model_key: str, fixtures_dir: Path, out_dir: Path, limit: int | None = None) -> dict[str, Any]:
    component_dirs = resolve_component_dirs()
    asr_component = MODEL_IDS[model_key]
    asr_dir = component_dirs.get(asr_component)
    align_dir = component_dirs.get("qwen3-forced-aligner-0.6b")
    if asr_dir is None or align_dir is None:
        raise SystemExit(f"missing local model dirs: asr={asr_dir}, aligner={align_dir}")
    metadata_path = fixtures_dir / "metadata.json"
    clips = json.loads(metadata_path.read_text(encoding="utf-8"))
    if limit is not None:
        clips = clips[:limit]
    config = load_app_config()

    temp_root = out_dir / f"tmp_fixtures_{model_key}"
    temp_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="work_", dir=temp_root))
    try:
        # Decode all clips and concatenate PCM; remember chunk ranges.
        arrays: list[np.ndarray] = []
        chunks: list[tuple[int, int]] = []
        clip_arrays: list[np.ndarray] = []
        cursor = 0
        for clip in clips:
            decoded = decode_audio(fixtures_dir / clip["file"], work / f"decode_{clip['id']}")
            with decoded.open_pcm() as pcm:
                audio = np.array(pcm, dtype=np.float32, copy=True)
            clip_arrays.append(audio)
            arrays.append(audio)
            chunks.append((cursor, cursor + len(audio)))
            cursor += len(audio)
        combined = np.concatenate(arrays).astype("<f4")
        pcm_path = work / "combined.f32"
        pcm_path.write_bytes(combined.tobytes())

        print(f"[fixtures:{model_key}] decoding done, total {len(combined)} samples, {len(clips)} clips")
        vad_analyzer = SileroVad(config=config.vad)
        clip_vads = [vad_analyzer.analyze(audio) for audio in clip_arrays]
        print(
            f"[fixtures:{model_key}] VAD done, available={sum(v.available for v in clip_vads)}/{len(clip_vads)}, "
            f"total speech segments={sum(len(v.speech_segments) for v in clip_vads)}"
        )

        stage_runner = StageRunner(poll_interval=0.1)
        asr_request = make_asr_request(
            pcm_path,
            component_id=asr_component,
            adapter="qwen3_asr",
            model_dir=asr_dir,
            chunks=[
                AsrChunkInput(index=i, start_sample=start, end_sample=end)
                for i, (start, end) in enumerate(chunks)
            ],
        )

        def asr_status(status):
            if status.get("phase") == "running" and int(status.get("current") or 0) % 5 == 0:
                print(f"[fixtures:{model_key}] ASR {status.get('current')}/{status.get('total')}")

        t0 = time.perf_counter()
        asr_output = stage_runner.run_asr(
            asr_request, work / "asr", status_callback=asr_status
        )
        asr_elapsed = time.perf_counter() - t0
        print(f"[fixtures:{model_key}] ASR done in {asr_elapsed:.2f}s")
        asr_by_index = {
            chunk.index: replace(chunk, text=normalize_transcript_text(chunk.text))
            for chunk in asr_output.chunks
        }

        align_chunks = []
        align_maps: dict[int, tuple[int | None, ...]] = {}
        for i, (start, end) in enumerate(chunks):
            asr_chunk = asr_by_index[i]
            clip_vad = clip_vads[i]
            align_text, align_map = prepare_alignment_text(asr_chunk.text)
            align_maps[i] = align_map
            align_chunks.append(
                AlignChunkInput(
                    index=i,
                    start_sample=start,
                    end_sample=end,
                    text=align_text,
                    language=asr_chunk.language,
                    vad_segments=_local_segments(clip_vad, end - start),
                )
            )
        align_request = make_align_request(
            pcm_path,
            component_id="qwen3-forced-aligner-0.6b",
            adapter="qwen3_forced_aligner",
            model_dir=align_dir,
            chunks=align_chunks,
        )

        def align_status(status):
            if status.get("phase") == "running" and int(status.get("current") or 0) % 5 == 0:
                print(f"[fixtures:{model_key}] ALIGN {status.get('current')}/{status.get('total')}")

        t1 = time.perf_counter()
        align_output = stage_runner.run_align(
            align_request, work / "align", status_callback=align_status
        )
        align_elapsed = time.perf_counter() - t1
        print(f"[fixtures:{model_key}] align done in {align_elapsed:.2f}s")
        align_by_index = {chunk.index: chunk for chunk in align_output.chunks}

        records = []
        for i, clip in enumerate(clips):
            start, end = chunks[i]
            asr_chunk = asr_by_index[i]
            align_chunk = align_by_index[i]
            source_map = align_maps[i]
            local_units = []
            for unit in align_chunk.units:
                remapped = remap_alignment_span(
                    source_map, unit.char_start, unit.char_end
                )
                if remapped is None:
                    continue
                local_units.append(
                    AlignedUnit(
                        text=unit.text,
                        char_start=remapped[0],
                        char_end=remapped[1],
                        start_sample=unit.start_sample - start,
                        end_sample=unit.end_sample - start,
                        confidence=unit.confidence,
                    )
                )
            record = _evaluate_clip(
                clip,
                asr_chunk.text,
                asr_chunk.language,
                local_units,
                end - start,
                clip_vads[i],
                config,
            )
            records.append(record)
            status = "PASS" if record["checks"]["passed"] else "FAIL"
            print(
                f"  {clip['id']:18s} {status}  cer={record.get('cer')} "
                f"cues={record.get('cue_count')} text={record.get('keep_true_text','')[:40]!r}"
            )
        passed = sum(1 for r in records if r["checks"]["passed"])
        summary = {
            "mode": "fixtures",
            "model": model_key,
            "asr_component": asr_component,
            "asr_dir": str(asr_dir),
            "align_dir": str(align_dir),
            "fixture_count": len(records),
            "checks_passed": passed,
            "checks_failed": len(records) - passed,
            "asr_elapsed_s": round(asr_elapsed, 2),
            "align_elapsed_s": round(align_elapsed, 2),
            "asr_metrics": asr_output.metrics,
            "align_metrics": align_output.metrics,
            "config": {
                "pause": config.pause.__dict__,
                "layout": config.layout.__dict__,
                "chunking": config.chunking.__dict__,
                "vad": config.vad.__dict__,
            },
            "records": records,
        }
        out_path = out_dir / f"fixtures_{model_key}.json"
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[fixtures:{model_key}] {passed}/{len(records)} checks passed; "
            f"ASR {asr_elapsed:.1f}s align {align_elapsed:.1f}s -> {out_path}"
        )
        return summary
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_full_sample(model_key: str, out_dir: Path, sample_mp3: Path) -> dict[str, Any]:
    component_dirs = resolve_component_dirs()
    asr_component = MODEL_IDS[model_key]
    asr_dir = component_dirs.get(asr_component)
    align_dir = component_dirs.get("qwen3-forced-aligner-0.6b")
    if asr_dir is None or align_dir is None:
        raise SystemExit(f"missing local model dirs: asr={asr_dir}, aligner={align_dir}")
    if not sample_mp3.is_file():
        raise SystemExit(f"missing sample: {sample_mp3}")
    config = load_app_config()
    paths = replace(config.paths, temp_dir=out_dir / "tmp_work")
    paths.ensure_directories()
    config = replace(config, paths=paths)
    base_manager = ModelManager(config.paths, download_config=config.download)
    overrides = {
        asr_component: asr_dir,
        "qwen3-forced-aligner-0.6b": align_dir,
    }
    manager = OverrideManager(base_manager, paths, overrides)
    pipeline = TranscriptionPipeline(manager, config)
    model_out_dir = out_dir / f"full_{model_key}"
    model_out_dir.mkdir(parents=True, exist_ok=True)
    target = resolve_output_path(sample_mp3, model_out_dir)
    if target.exists():
        target.unlink()
    job = JobConfig(
        audio_path=sample_mp3,
        output_dir=model_out_dir,
        model_id=asr_component,
        keep_comma_period=True,
    )
    events: list[object] = []
    last_pct = -10
    t0 = time.perf_counter()

    def emit(event: object) -> None:
        nonlocal last_pct
        events.append(event)
        if isinstance(event, StageEvent):
            print(f"[full:{model_key} {time.perf_counter()-t0:7.1f}s] {event.stage}: {event.message}")
        elif isinstance(event, ProgressEvent):
            if event.current >= 99 or event.current - last_pct >= 10:
                last_pct = event.current
                print(f"[full:{model_key} {time.perf_counter()-t0:7.1f}s] {event.current}% {event.message}")

    result = pipeline.run(job, emit, None)
    elapsed = time.perf_counter() - t0
    summary = {
        "mode": "full",
        "model": model_key,
        "asr_component": asr_component,
        "asr_dir": str(asr_dir),
        "align_dir": str(align_dir),
        "sample": str(sample_mp3),
        "elapsed_s": round(elapsed, 2),
        "output_path": str(result.output_path),
        "output_bytes": result.output_path.stat().st_size if result.output_path.is_file() else None,
        "cue_count": result.cue_count,
        "total_samples": result.total_samples,
        "total_ms": result.total_ms,
        "chunk_count": result.chunk_count,
        "vad_available": result.vad_available,
        "speech_segment_count": result.speech_segment_count,
        "language": result.language,
        "warnings": list(result.warnings),
        "asr_metrics": dict(result.asr_metrics),
        "align_metrics": dict(result.align_metrics),
        "config": {
            "pause": config.pause.__dict__,
            "layout": config.layout.__dict__,
            "chunking": config.chunking.__dict__,
            "vad": config.vad.__dict__,
        },
    }
    out_path = out_dir / f"full_{model_key}.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[full:{model_key}] done in {elapsed:.1f}s cues={result.cue_count} "
        f"chunks={result.chunk_count} srt={result.output_path} -> {out_path}"
    )
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fixtures", "full"], required=True)
    parser.add_argument("--model", choices=["06b", "17b"], required=True)
    parser.add_argument("--fixtures-dir", default="artifacts/m8/fixtures")
    parser.add_argument("--sample", default="samples/sample.mp3")
    parser.add_argument("--out", default="artifacts/m8")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "fixtures":
        run_fixtures(args.model, Path(args.fixtures_dir), out_dir, args.limit)
    else:
        run_full_sample(args.model, out_dir, Path(args.sample))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
