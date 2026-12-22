from __future__ import annotations

import re
from collections.abc import Sequence

from voice2srt.core.models import AlignedUnit

_TOKEN_RE = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf]|[A-Za-z0-9]+(?:[.,:/'-][A-Za-z0-9]+)*"
)


def auto_spans(text: str) -> list[tuple[int, int]]:
    """Tokenize text into CJK characters and alnum/protected-looking words."""
    return [(match.start(), match.end()) for match in _TOKEN_RE.finditer(text)]


def make_units(
    text: str,
    *,
    spans: Sequence[tuple[int, int]] | None = None,
    gaps: Sequence[int] | None = None,
    start_sample: int = 0,
    unit_samples: int = 1000,
    durations: Sequence[int] | None = None,
) -> list[AlignedUnit]:
    """Build aligned units with controllable gaps (samples between units)."""
    resolved_spans = list(spans) if spans is not None else auto_spans(text)
    units: list[AlignedUnit] = []
    cursor = start_sample
    count = len(resolved_spans)
    for index, (char_start, char_end) in enumerate(resolved_spans):
        duration = durations[index] if durations is not None else unit_samples
        start = cursor
        end = start + duration
        units.append(
            AlignedUnit(
                text=text[char_start:char_end],
                char_start=char_start,
                char_end=char_end,
                start_sample=start,
                end_sample=end,
            )
        )
        gap = gaps[index] if gaps is not None and index < len(gaps) else 0
        cursor = end + gap if index < count - 1 else end
    return units


def unit_by_text(text: str, needle: str, occurrence: int = 0) -> AlignedUnit:
    """Helper: find char index and make a single unit covering ``needle``."""
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(needle, start + 1)
    return AlignedUnit(
        text=needle,
        char_start=start,
        char_end=start + len(needle),
        start_sample=0,
        end_sample=1000,
    )
