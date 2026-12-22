"""Text rules: token/protected-span scanning, punctuation rebuilding and wrapping.

Submodules are imported directly (``voice2srt.text.punctuation`` etc.) to avoid
a circular import between punctuation rebuilding and subtitle pause types.
"""

from voice2srt.text.tokens import (
    DEFAULT_ABBREVIATIONS,
    ProtectedSpan,
    PunctuationKind,
    ScannedText,
    TextToken,
    TokenKind,
    classify_punctuation_char,
    contains_han,
    find_protected_spans,
    is_boundary_protected,
    scan_text,
)

__all__ = [
    "DEFAULT_ABBREVIATIONS",
    "ProtectedSpan",
    "PunctuationKind",
    "ScannedText",
    "TextToken",
    "TokenKind",
    "classify_punctuation_char",
    "contains_han",
    "find_protected_spans",
    "is_boundary_protected",
    "scan_text",
]
