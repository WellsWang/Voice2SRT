"""Process-isolated inference stages and their main-process supervisor."""

from voice2srt.workers.model_binding import BoundComponent, BoundModel, bind_model

__all__ = ["BoundComponent", "BoundModel", "bind_model"]
