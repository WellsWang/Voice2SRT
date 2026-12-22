from __future__ import annotations

import pytest

from voice2srt.core.models import AlignedUnit
from voice2srt.text.tokens import (
    PunctuationKind,
    TokenKind,
    classify_punctuation_char,
    contains_han,
    find_protected_spans,
    is_boundary_protected,
    scan_text,
)
from tests.text.helpers import make_units

pytestmark = pytest.mark.unit


def _span_texts(text: str, **kwargs):
    return [(span.text, span.kind) for span in find_protected_spans(text, **kwargs)]


# ---------------------------------------------------------------------------
# Protected spans
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "needle", "kind"),
    [
        ("圆周率是3.14。", "3.14", "decimal"),
        ("准确率是98.5%。", "98.5%", "decimal"),
        ("版本v1.2.3已发布", "v1.2.3", "version"),
        ("订单1,000件", "1,000", "thousands"),
        ("金额1,234,567元", "1,234,567", "thousands"),
        ("会议12:30开始", "12:30", "ratio"),
        ("比例1:2", "1:2", "ratio"),
        ("日期2026-12-22", "2026-12-22", "date"),
        ("电话138-1234-5678", "138-1234-5678", "phone"),
        ("型号A100", "A100", "model"),
        ("网络5G", "5G", "model"),
        ("型号ASR-33", "ASR-33", "model"),
        ("Mr. Smith", "Mr.", "abbreviation"),
        ("Dr. Li", "Dr.", "abbreviation"),
        ("U.S. Army", "U.S.", "abbreviation"),
        ("e.g. example", "e.g.", "abbreviation"),
        ("etc. and more", "etc.", "abbreviation"),
        ("No. 5", "No.", "abbreviation"),
    ],
)
def test_find_protected_spans_recognizes_patterns(text, needle, kind):
    spans = find_protected_spans(text)
    start = text.index(needle)
    matching = [span for span in spans if span.start == start and span.end == start + len(needle)]
    assert matching, spans
    assert matching[0].kind == kind
    assert matching[0].text == needle


def test_protected_spans_do_not_cover_sentence_punctuation():
    text = "订单1,000件，金额3.14万元。"
    spans = find_protected_spans(text)
    texts = [span.text for span in spans]
    assert "1,000" in texts and "3.14" in texts
    covered = set()
    for span in spans:
        covered.update(range(span.start, span.end))
    # Clause comma and final full stop remain unprotected punctuation.
    assert text.index("，") not in covered
    assert text.index("。") not in covered
    # No span includes the comma between clauses or the period after 万元.
    assert all("，" not in span.text and "。" not in span.text for span in spans)


def test_protected_spans_prioritize_longer_matches_and_custom_abbreviations():
    text = "v1.2.3 and 1,000.50"
    spans = find_protected_spans(text)
    assert [(s.text, s.kind) for s in spans] == [
        ("v1.2.3", "version"),
        ("1,000.50", "thousands"),
    ]
    # Not protected by default; protected when configured.
    assert _span_texts("Acme Inc. works") == []
    custom = _span_texts("Acme Inc. works", abbreviations=("Inc.",))
    assert custom == [("Inc.", "abbreviation")]
    # Empty abbreviation list disables abbreviation spans.
    assert _span_texts("Mr. Smith", abbreviations=()) == []


def test_ellipsis_is_not_a_protected_span_and_percent_preserved():
    spans = find_protected_spans("等等……还有...然后")
    assert [span.text for span in spans] == []


# ---------------------------------------------------------------------------
# Character classification / Han detection
# ---------------------------------------------------------------------------


def test_classify_punctuation_char():
    assert classify_punctuation_char("，") is PunctuationKind.COMMA
    assert classify_punctuation_char(",") is PunctuationKind.COMMA
    assert classify_punctuation_char("。") is PunctuationKind.PERIOD
    assert classify_punctuation_char(".") is PunctuationKind.PERIOD
    assert classify_punctuation_char("．") is PunctuationKind.PERIOD
    assert classify_punctuation_char("｡") is PunctuationKind.PERIOD
    assert classify_punctuation_char("？") is PunctuationKind.TERMINAL
    assert classify_punctuation_char("?") is PunctuationKind.TERMINAL
    assert classify_punctuation_char("！") is PunctuationKind.TERMINAL
    assert classify_punctuation_char("!") is PunctuationKind.TERMINAL
    assert classify_punctuation_char("…") is PunctuationKind.ELLIPSIS
    assert classify_punctuation_char("“") is PunctuationKind.OPEN_QUOTE
    assert classify_punctuation_char("（") is PunctuationKind.OPEN_QUOTE
    assert classify_punctuation_char("”") is PunctuationKind.CLOSE_QUOTE
    assert classify_punctuation_char("）") is PunctuationKind.CLOSE_QUOTE
    assert classify_punctuation_char("、") is PunctuationKind.OTHER
    assert classify_punctuation_char("；") is PunctuationKind.OTHER
    assert classify_punctuation_char("：") is PunctuationKind.OTHER
    assert classify_punctuation_char("—") is PunctuationKind.OTHER
    assert classify_punctuation_char("$") is PunctuationKind.OTHER
    # Straight quotes are context sensitive.
    assert classify_punctuation_char('"', previous_char="") is PunctuationKind.OPEN_QUOTE
    assert classify_punctuation_char('"', previous_char=" ") is PunctuationKind.OPEN_QUOTE
    assert classify_punctuation_char('"', previous_char="a") is PunctuationKind.CLOSE_QUOTE
    assert classify_punctuation_char("'", previous_char="s") is PunctuationKind.CLOSE_QUOTE


def test_contains_han():
    assert contains_han("你好")
    assert contains_han("Hello 世界")
    assert not contains_han("Hello world 123.")
    assert not contains_han("こんにちは")


# ---------------------------------------------------------------------------
# scan_text
# ---------------------------------------------------------------------------


def test_scan_text_covers_input_and_aligns_words_to_units():
    text = "你好，ASR-33！ 世界..."
    units = make_units(text)
    scanned = scan_text(text, units)
    assert "".join(token.text for token in scanned.tokens) == text
    assert len(scanned.unit_tokens()) == len(units)
    word_tokens = scanned.unit_tokens()
    # ASR-33 is one aligned word; raw slice preserves the hyphen.
    assert word_tokens[2].text == "ASR-33"
    assert word_tokens[2].unit_index == 2
    assert word_tokens[2].start_sample == units[2].start_sample
    assert word_tokens[2].end_sample == units[2].end_sample
    # Punctuation around words is tokenized with kinds.
    puncts = [(t.text, t.punct_kind) for t in scanned.tokens if t.kind is TokenKind.PUNCT]
    assert ("，", PunctuationKind.COMMA) in puncts
    assert ("！", PunctuationKind.TERMINAL) in puncts
    assert ("...", PunctuationKind.ELLIPSIS) in puncts
    spaces = [t.text for t in scanned.tokens if t.kind is TokenKind.SPACE]
    assert spaces == [" "]
    # Protected span covers ASR-33.
    assert any(span.text == "ASR-33" for span in scanned.protected_spans)


def test_scan_text_protects_decimal_split_across_units_and_abbreviation():
    text = "3.14"
    units = [
        AlignedUnit("3", 0, 1, 0, 1000),
        AlignedUnit("14", 2, 4, 2000, 3000),
    ]
    scanned = scan_text(text, units)
    assert [token.kind for token in scanned.tokens] == [
        TokenKind.WORD,
        TokenKind.LITERAL,
        TokenKind.WORD,
    ]
    assert [token.text for token in scanned.tokens] == ["3", ".", "14"]
    assert scanned.tokens[1].protected is True
    assert scanned.boundary_is_protected(0, 1) is True

    text2 = "Mr. Smith"
    units2 = make_units(text2)
    scanned2 = scan_text(text2, units2)
    assert "".join(token.text for token in scanned2.tokens) == text2
    # The period after Mr is a protected literal, not removable punctuation.
    literal = [token for token in scanned2.tokens if token.kind is TokenKind.LITERAL]
    assert [(token.text, token.protected) for token in literal] == [(".", True)]
    assert scanned2.boundary_is_protected(0, 1) is True


def test_scan_text_ellipsis_runs_are_single_tokens():
    scanned = scan_text("等……还有...然后")
    ellipses = [t for t in scanned.tokens if t.kind is TokenKind.PUNCT]
    assert [(t.text, t.punct_kind) for t in ellipses] == [
        ("……", PunctuationKind.ELLIPSIS),
        ("...", PunctuationKind.ELLIPSIS),
    ]
    # Two dots are not an ellipsis token.
    scanned2 = scan_text("a..b")
    puncts2 = [t for t in scanned2.tokens if t.kind is TokenKind.PUNCT]
    assert [t.text for t in puncts2] == [".", "."]


def test_scan_text_without_units_preserves_everything():
    text = "你好，world！ 3.14。"
    scanned = scan_text(text)
    assert "".join(token.text for token in scanned.tokens) == text
    assert scanned.units == ()
    # All alnum runs not in protected spans are LITERAL tokens.
    literals = [t for t in scanned.tokens if t.kind is TokenKind.LITERAL]
    assert any(t.text == "world" for t in literals)
    # Protected decimal appears as a protected literal.
    assert any(t.text == "3.14" and t.protected for t in literals)


def test_scan_text_validation_errors():
    with pytest.raises(ValueError, match="字符区间超出文本范围"):
        scan_text("abc", [AlignedUnit("a", 0, 5, 0, 10)])
    with pytest.raises(ValueError, match="重叠或乱序"):
        scan_text(
            "abc",
            [
                AlignedUnit("a", 0, 2, 0, 10),
                AlignedUnit("b", 1, 3, 10, 20),
            ],
        )


def test_is_boundary_protected_endpoint_semantics():
    spans = find_protected_spans("3.14")
    assert is_boundary_protected(spans, 0, 1) is True  # boundary after '3' inside
    assert is_boundary_protected(spans, 2, 4) is True  # boundary before '14' inside
    assert is_boundary_protected(spans, 0, 4) is False  # enclosing span, endpoints outside? 0/4 are edges
    assert is_boundary_protected(spans, 4, 5) is False
    assert is_boundary_protected((), 1, 2) is False
