"""M0 feasibility spike: Qwen3-ASR + Qwen3-ForcedAligner on one 16 kHz mono WAV clip.

This is a throw-away validation script, not the application implementation.
It loads the ASR model, transcribes, releases it, then loads the aligner and
aligns the transcript, so the two-stage (low-VRAM) loading path is exercised.

Usage:
    .venv312\\Scripts\\python.exe scripts\\spike_asr.py ^
        --audio path\\to\\clip.wav ^
        --asr-dir path\\to\\Qwen3-ASR-1.7B ^
        --aligner-dir path\\to\\Qwen3-ForcedAligner-0.6B ^
        --out artifacts\\m0_1.7b.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path

# Must be set before importing huggingface/transformers/qwen_asr.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _sync_cuda() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _vram_stats(torch, device: str) -> dict:
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return {}
    free, total = torch.cuda.mem_get_info()
    return {
        "max_memory_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "max_memory_reserved_mb": round(torch.cuda.max_memory_reserved() / 1024**2, 1),
        "free_vram_mb_after": round(free / 1024**2, 1),
        "total_vram_mb": round(total / 1024**2, 1),
    }


def _release_model(model, torch, device: str) -> None:
    del model
    gc.collect()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--asr-dir", required=True, type=Path)
    parser.add_argument("--aligner-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0" if __import__("torch").cuda.is_available() else "cpu")
    parser.add_argument("--language", default=None, help="Optional ASR language hint, e.g. Chinese")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--asr-only", action="store_true", help="Run only stage 1 (ASR); skip the aligner")
    parser.add_argument("--aligner-only", action="store_true", help="Run only stage 2 (aligner), using --text or --text-file")
    parser.add_argument("--text", default=None, help="Transcript for --aligner-only")
    parser.add_argument("--text-file", type=Path, default=None, help="JSON result from a previous --asr-only run, or a plain UTF-8 text file")
    parser.add_argument("--aligner-language", default="Chinese", help="Aligner language for --aligner-only (default: Chinese)")
    args = parser.parse_args()
    if args.asr_only and args.aligner_only:
        parser.error("--asr-only and --aligner-only are mutually exclusive")

    import torch
    from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner

    if not args.audio.is_file():
        raise FileNotFoundError(args.audio)
    if not args.asr_dir.is_dir():
        raise FileNotFoundError(args.asr_dir)
    if not args.aligner_dir.is_dir():
        raise FileNotFoundError(args.aligner_dir)

    wav, sr = sf.read(args.audio, dtype="float32", always_2d=False)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim != 1:
        raise ValueError(f"expected mono WAV, got shape {wav.shape}")
    if sr != 16000:
        raise ValueError(f"expected 16 kHz WAV, got {sr} Hz")

    on_cuda = str(args.device).startswith("cuda") and torch.cuda.is_available()
    dtype = torch.bfloat16 if on_cuda else torch.float32
    result: dict = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "device_used": args.device,
            "dtype": str(dtype),
            "transformers": __import__("transformers").__version__,
            "offline_env": {
                k: os.environ.get(k)
                for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
            },
        },
        "inputs": {
            "audio": str(args.audio.resolve()),
            "sample_rate": sr,
            "samples": int(len(wav)),
            "duration_s": round(len(wav) / sr, 3),
            "asr_dir": str(args.asr_dir.resolve()),
            "aligner_dir": str(args.aligner_dir.resolve()),
            "language_hint": args.language,
        },
    }
    print(f"[env] torch={torch.__version__} cuda={torch.cuda.is_available()} device={args.device} dtype={dtype}")
    print(f"[audio] {args.audio} duration={len(wav) / sr:.3f}s samples={len(wav)}")

    text = ""
    asr_lang = ""
    align_lang = ""

    # ---------------- Stage 1: ASR ----------------
    if args.aligner_only:
        if args.text_file is not None:
            raw = args.text_file.read_text(encoding="utf-8")
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                text = raw.strip()
            else:
                if isinstance(parsed, dict) and isinstance(parsed.get("asr"), dict):
                    text = (parsed["asr"].get("text") or "").strip()
                elif isinstance(parsed, dict) and isinstance(parsed.get("text"), str):
                    text = parsed["text"].strip()
                else:
                    raise ValueError("--text-file JSON must contain asr.text or text")
        elif args.text:
            text = args.text.strip()
        else:
            raise SystemExit("--aligner-only requires --text or --text-file")
        asr_lang = args.aligner_language
        result["asr"] = {"text": text, "language": asr_lang, "skipped": True}
        print(f"[asr] skipped (separate-process aligner-only mode); text_len={len(text)}")
    else:
        if on_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        asr = Qwen3ASRModel.from_pretrained(
            str(args.asr_dir.resolve()),
            dtype=dtype,
            device_map=args.device,
            max_inference_batch_size=1,
            max_new_tokens=args.max_new_tokens,
        )
        _sync_cuda()
        t_load_asr = time.perf_counter() - t0
        t1 = time.perf_counter()
        asr_results = asr.transcribe(audio=(wav, sr), language=args.language, return_time_stamps=False)
        _sync_cuda()
        t_asr = time.perf_counter() - t1
        asr_result = asr_results[0]
        text = (asr_result.text or "").strip()
        asr_lang = (asr_result.language or "").strip()

        result["asr"] = {
            "text": text,
            "language": asr_lang,
            "load_s": round(t_load_asr, 2),
            "infer_s": round(t_asr, 2),
            "rtf_infer": round(t_asr / (len(wav) / sr), 3),
            "vram": _vram_stats(torch, args.device),
        }
        print(f"[asr] language={asr_lang!r} load={t_load_asr:.2f}s infer={t_asr:.2f}s")
        print(f"[asr] text={text}")
        if result["asr"]["vram"]:
            print(f"[asr] vram={result['asr']['vram']}")
        _release_model(asr, torch, args.device)

    # ---------------- Stage 2: Forced aligner ----------------
    primary_lang = asr_lang.split(",")[0].strip() if asr_lang else "Chinese"
    if not primary_lang or primary_lang.lower() in {"none", "unknown"}:
        primary_lang = "Chinese"
    align_lang = "Chinese" if any("\u4e00" <= ch <= "\u9fff" for ch in text) else primary_lang
    result["aligner"] = {
        "language_used": align_lang,
        "units": [],
    }

    if args.asr_only:
        result["aligner"]["skipped"] = True
        print("[aligner] skipped (--asr-only)")
    elif text:
        if on_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        aligner = Qwen3ForcedAligner.from_pretrained(
            str(args.aligner_dir.resolve()),
            dtype=dtype,
            device_map=args.device,
        )
        _sync_cuda()
        t_load_aligner = time.perf_counter() - t0
        t1 = time.perf_counter()
        aligned = aligner.align(audio=(wav, sr), text=text, language=align_lang)
        _sync_cuda()
        t_align = time.perf_counter() - t1
        units = [
            {
                "text": item.text,
                "start_s": float(item.start_time),
                "end_s": float(item.end_time),
            }
            for item in aligned[0]
        ]
        result["aligner"].update(
            {
                "load_s": round(t_load_aligner, 2),
                "infer_s": round(t_align, 2),
                "rtf_infer": round(t_align / (len(wav) / sr), 3),
                "unit_count": len(units),
                "vram": _vram_stats(torch, args.device),
                "units": units,
            }
        )
        print(f"[aligner] lang={align_lang} units={len(units)} load={t_load_aligner:.2f}s infer={t_align:.2f}s")
        if result["aligner"]["vram"]:
            print(f"[aligner] vram={result['aligner']['vram']}")
        for unit in units:
            print(f"  {unit['start_s']:7.3f} -> {unit['end_s']:7.3f}  {unit['text']}")
        _release_model(aligner, torch, args.device)
    else:
        print("[aligner] skipped: empty transcript")

    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
