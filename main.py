"""Voice2SRT desktop entry point (GUI plus internal stage/frozen smoke modes)."""

from __future__ import annotations

import sys
from collections.abc import Sequence


def _run_stage_mode(argv: list[str]) -> int:
    """Dispatch a frozen/self-contained stage child process."""
    if len(argv) < 3 or argv[2] not in ("asr", "align"):
        print("用法: Voice2SRT --voice2srt-stage <asr|align> --request ... --result ... --error ...", file=sys.stderr)
        return 2
    stage = argv[2]
    stage_args = argv[3:]
    # Register any external CUDA/cuDNN runtime directory before torch is imported.
    from voice2srt.gpu_runtime import configure_cuda_runtime

    configure_cuda_runtime()
    if stage == "asr":
        from voice2srt.workers.asr_stage import main as stage_main
    else:
        from voice2srt.workers.align_stage import main as stage_main
    return stage_main(stage_args)


def _run_smoke_mode(argv: list[str]) -> int:
    """Built-in packaging smoke runner (real window + real pipeline, no dialogs)."""
    if len(argv) < 5:
        print(
            "用法: Voice2SRT --voice2srt-smoke <audio.mp3|wav> <output_dir> <result.json> [model_id]",
            file=sys.stderr,
        )
        return 2
    from voice2srt.app import run_smoke

    model_id = argv[5] if len(argv) > 5 else None
    return run_smoke(argv[2], argv[3], argv[4], model_id=model_id)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv if argv is None else argv)
    if len(args) >= 2 and args[1] == "--voice2srt-stage":
        return _run_stage_mode(args)
    if len(args) >= 2 and args[1] == "--voice2srt-smoke":
        return _run_smoke_mode(args)
    from voice2srt.app import main as app_main

    return app_main()


if __name__ == "__main__":
    raise SystemExit(main())
