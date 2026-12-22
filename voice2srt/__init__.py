"""Voice2SRT: local Chinese/English speech-to-SRT desktop application.

The package is split into UI-agnostic core modules (config, paths, models,
audio, ASR/alignment protocols, subtitle generation) so the Tkinter layer can
be added or replaced without touching the processing logic.
"""

from __future__ import annotations

__version__ = "0.1.0.dev0"

__all__ = ["__version__"]
