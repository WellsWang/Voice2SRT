"""Split the M9 full package into a lite package + external CUDA/cuDNN runtime pack.

Usage:
  python scripts/prepare_m9_cuda_runtime.py \
      --full-dir dist/Voice2SRT \
      --lite-dir dist/Voice2SRT-lite \
      --runtime-dir dist/Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9

The lite package keeps PyTorch's own core DLLs (torch_cuda.dll, torch_cpu.dll,
...) but removes the CUDA/cuDNN runtime DLLs into the external runtime folder,
which includes a runtime_manifest.json used for version verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voice2srt.gpu_runtime import (  # noqa: E402
    MANIFEST_FILENAME,
    REQUIRED_EXTERNAL_DLLS,
    RUNTIME_DISPLAY_NAME,
    RUNTIME_ID,
    RUNTIME_PACK_FOLDER,
    TORCH_BUILD,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dir_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def prepare(full_dir: Path, lite_dir: Path, runtime_dir: Path, *, clean: bool) -> None:
    full_dir = full_dir.resolve()
    lite_dir = lite_dir.resolve()
    runtime_dir = runtime_dir.resolve()
    full_torch_lib = full_dir / "_internal" / "torch" / "lib"
    if not (full_dir / "Voice2SRT.exe").is_file():
        raise SystemExit(f"full package not found: {full_dir}")
    if not full_torch_lib.is_dir():
        raise SystemExit(f"torch/lib not found in full package: {full_torch_lib}")
    missing = [name for name in REQUIRED_EXTERNAL_DLLS if not (full_torch_lib / name).is_file()]
    if missing:
        raise SystemExit(f"full package is missing external CUDA DLLs: {missing}")

    if clean and lite_dir.exists():
        shutil.rmtree(lite_dir)
    if lite_dir.exists():
        shutil.rmtree(lite_dir)
    print(f"copying full package -> lite package: {full_dir} -> {lite_dir}")
    shutil.copytree(full_dir, lite_dir)

    runtime_dir.mkdir(parents=True, exist_ok=True)
    for old in runtime_dir.iterdir():
        if old.is_file() and old.name.lower().endswith(".dll"):
            old.unlink()
    lite_torch_lib = lite_dir / "_internal" / "torch" / "lib"
    files_manifest: list[dict[str, object]] = []
    moved_bytes = 0
    for name in sorted(REQUIRED_EXTERNAL_DLLS, key=str.lower):
        source = lite_torch_lib / name
        if not source.is_file():
            raise SystemExit(f"lite torch/lib missing expected DLL: {source}")
        target = runtime_dir / name
        shutil.move(str(source), str(target))
        size = target.stat().st_size
        moved_bytes += size
        files_manifest.append(
            {
                "name": name,
                "size": size,
                "sha256": _sha256(target),
            }
        )
        print(f"externalized {name} ({size / 1048576:.1f} MiB)")

    remaining = [
        name for name in REQUIRED_EXTERNAL_DLLS if (lite_torch_lib / name).exists()
    ]
    if remaining:
        raise SystemExit(f"external DLLs still present in lite package: {remaining}")
    if not (lite_torch_lib / "torch_cuda.dll").is_file():
        raise SystemExit("lite package lost torch_cuda.dll (core PyTorch DLL)")

    manifest = {
        "schema_version": 1,
        "runtime_id": RUNTIME_ID,
        "display_name": "Voice2SRT GPU Runtime " + RUNTIME_DISPLAY_NAME,
        "pack_folder": RUNTIME_PACK_FOLDER,
        "cuda_version": "12.8",
        "cudnn_version": "9.10.2",
        "torch_build": TORCH_BUILD,
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "files": files_manifest,
    }
    manifest_path = runtime_dir / MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lite_mib = _dir_bytes(lite_dir) / 1024**2
    runtime_mib = _dir_bytes(runtime_dir) / 1024**2
    print(f"lite package: {lite_dir} ({lite_mib:.1f} MiB)")
    print(f"runtime pack: {runtime_dir} ({runtime_mib:.1f} MiB, {len(files_manifest)} DLLs)")
    print(f"moved external DLLs: {moved_bytes / 1024**2:.1f} MiB")
    print(f"manifest: {manifest_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-dir", default="dist/Voice2SRT")
    parser.add_argument("--lite-dir", default="dist/Voice2SRT-lite")
    parser.add_argument(
        "--runtime-dir",
        default=f"dist/{RUNTIME_PACK_FOLDER}",
    )
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args(argv)
    prepare(
        Path(args.full_dir),
        Path(args.lite_dir),
        Path(args.runtime_dir),
        clean=args.clean,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
