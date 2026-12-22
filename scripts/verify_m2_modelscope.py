"""M2 real-network verification: install a small default model via ModelScope.

This script performs the first-run flow with the real ModelInstaller and the
default user paths (``%APPDATA%\\Voice2SRT`` / ``%LOCALAPPDATA%\\Voice2SRT``):

* seeds ``models.toml`` from the bundled template if missing,
* resolves the missing components of the selected model,
* downloads/verifies/commits them (ModelScope primary),
* rescans local state and prints the updated dropdown labels.

It downloads about 3.6 GiB for the default ``qwen3-asr-0.6b`` model
(0.6B ASR + shared 0.6B aligner). Use ``--dry-run`` to only show the plan.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from voice2srt.config import AppPaths, load_app_config
from voice2srt.core.errors import Voice2SRTError
from voice2srt.core.events import DownloadProgressEvent
from voice2srt.models.installer import ModelInstaller
from voice2srt.models.manager import ModelManager


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="qwen3-asr-0.6b")
    parser.add_argument("--dry-run", action="store_true", help="show plan and sizes without downloading")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    config = load_app_config()
    paths: AppPaths = config.paths
    paths.ensure_directories()
    print(f"config_dir={paths.config_dir}")
    print(f"models_dir={paths.models_dir}")
    print(f"settings={paths.settings_path} exists={paths.settings_path.exists()}")
    print(f"models.toml={paths.models_config_path} exists={paths.models_config_path.exists()}")

    manager = ModelManager(paths, download_config=config.download)
    state = manager.catalog_state
    print(f"catalog: origin={state.snapshot.origin} enabled={state.snapshot.enabled_ids} "
          f"selected={manager.selected_model_id} errors={len(state.snapshot.errors)} "
          f"warnings={len(state.snapshot.warnings)}")
    print("options before:", [(o.id, o.label) for o in manager.options])
    missing = manager.missing_components(args.model_id)
    print("missing:", [(c.id, c.version) for c in missing])
    if not missing:
        print("already local; nothing to download")
        return 0

    if args.dry_run:
        installer = ModelInstaller(paths.models_dir, config=config.download)
        plan = installer.build_plan(missing)
        for cp in plan.components:
            print(f"plan {cp.component.id}@{cp.component.version}: source={cp.source} repo={cp.repo} "
                  f"revision={cp.revision[:12]}… files={len(cp.files)} bytes={cp.total_bytes}")
        print(f"plan total: {plan.total_bytes / 1024**2:.1f} MiB")
        return 0

    last_print = {"time": 0.0}

    def on_progress(event: DownloadProgressEvent) -> None:
        now = time.monotonic()
        if now - last_print["time"] < 3.0:
            return
        last_print["time"] = now
        pct = event.overall_percent
        pct_text = f"{pct:5.1f}%" if pct is not None else "  ?  "
        speed = f"{event.speed_bps / 1024**2:6.1f} MiB/s" if event.speed_bps else "   -   "
        print(
            f"[{event.component_index}/{event.component_count}] {event.component_id}: "
            f"component {event.bytes_downloaded}/{event.bytes_total} B | overall {pct_text} | {speed} | {event.message}",
            flush=True,
        )

    started = time.monotonic()
    try:
        result = manager.download_model(args.model_id, progress_callback=on_progress)
    except Voice2SRTError as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}")
        return 1
    except KeyboardInterrupt:
        print("cancelled by user")
        return 130

    elapsed = time.monotonic() - started
    print(f"installed: {[(c.component_id, c.version, c.source, c.repo, c.revision[:12] + '…') for c in result.installed]}")
    downloaded_bytes = sum(f.size for c in result.installed for f in c.manifest.files)
    print(f"elapsed: {elapsed:.1f}s; downloaded bytes: {downloaded_bytes}")
    print("options after:", [(o.id, o.label) for o in manager.options])
    print("selected_label:", manager.model_label(args.model_id))
    print("local_warnings:", [(w.code, w.component_id) for w in manager.local_warnings])
    for comp_id in [c.component_id for c in result.installed]:
        status = manager.component_status(comp_id)
        print(f"component {comp_id}: ready={status.ready} path={status.path} manifest_source={status.manifest.source if status.manifest else None}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
