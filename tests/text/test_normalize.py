from __future__ import annotations

import pytest

from voice2srt.text.normalize import (
    chinese_numeral_to_arabic,
    is_han_char,
    normalize_transcript_text,
    prepare_alignment_text,
    remap_alignment_span,
)

pytestmark = pytest.mark.unit


def test_removes_spaces_between_chinese_characters_but_keeps_english_spaces():
    assert normalize_transcript_text("今 天 天 气 不 错") == "今天天气不错"
    assert normalize_transcript_text("这\u3000是\t测试") == "这是测试"
    assert normalize_transcript_text("Hello, world. This is fine!") == "Hello, world. This is fine!"
    assert normalize_transcript_text("还有 devpty，SSH 去会话") == "还有 devpty，SSH 去会话"
    assert normalize_transcript_text("Intel 8035 芯片") == "Intel 8035 芯片"


def test_removes_spaces_around_cjk_punctuation_and_collapses_whitespace():
    assert normalize_transcript_text("你好 ， 世界 ！") == "你好，世界！"
    assert normalize_transcript_text("他说 ：“ 今天 下雨 。 ” 然后 走了 。") == "他说：“今天下雨。”然后走了。"
    assert normalize_transcript_text("  a    b  ") == "a b"
    assert normalize_transcript_text("") == ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("一百", "100"),
        ("三三", "33"),
        ("五零", "50"),
        ("二三二", "232"),
        ("八零三五", "8035"),
        ("九幺零", "910"),
        ("十二", "12"),
        ("二十", "20"),
        ("两百", "200"),
        ("一百零一", "101"),
        ("三点六四", "3.64"),
        ("三点一四", "3.14"),
        ("〇", "0"),
    ],
)
def test_chinese_numeral_to_arabic_parsing(raw, expected):
    assert chinese_numeral_to_arabic(raw) == expected


def test_rejects_non_numerals():
    assert chinese_numeral_to_arabic("你好") is None
    assert chinese_numeral_to_arabic("") is None
    assert chinese_numeral_to_arabic("三点") is None
    assert not is_han_char("A")
    assert is_han_char("中")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("这台Freedom一百终端", "这台Freedom 100终端"),
        ("这是Liberty的Freedom一百，", "这是Liberty的Freedom 100，"),
        ("ADM三A", "ADM3A"),
        ("也就是常被称为ASR三三的电传打字机", "也就是常被称为ASR33的电传打字机"),
        ("最初也是连接ASR三三", "最初也是连接ASR33"),
        ("亚终端VT五零", "亚终端VT50"),
        ("推出VT五二智能终端", "推出VT52智能终端"),
        ("随后一九七六年LSI的ADM三A加速", "随后一九七六年LSI的ADM3A加速"),
        ("直到现在还能看到VT 一百的身影", "直到现在还能看到VT100的身影"),
        ("有着RS二三二串口", "有着RS232串口"),
        ("根据Intel八零三五芯片", "根据Intel 8035芯片"),
        ("关注下DB零到DB七", "关注下DB0到DB7"),
        ("它和AL一一样", "它和AL1一样"),
        ("可以用ESP三二来做翻译", "可以用ESP32来做翻译"),
        ("为ANSI X三点六四标准", "为ANSI X3.64标准"),
        ("Televideo九幺零等", "Televideo 910等"),
        ("Web coding一个游戏", "Web coding一个游戏"),
        ("API一些接口", "API一些接口"),
        ("一九七五年，DC在亚终端", "一九七五年，DC在亚终端"),
        ("四十多年前Freedom一百是人们", "四十多年前Freedom 100是人们"),
        ("ADM三协议", "ADM3协议"),
        ("ASR-33", "ASR-33"),
        ("3.14", "3.14"),
    ],
)
def test_normalizes_numerals_attached_to_latin_words(raw, expected):
    assert normalize_transcript_text(raw) == expected


def test_prepare_alignment_text_spaces_punctuation_next_to_ascii_and_remaps():
    source = "Mac OS的Terminal，Linux。3.14，版本v1.2.3，"
    spaced, mapping = prepare_alignment_text(source)
    assert spaced == "Mac OS的Terminal ， Linux 。 3.14 ，版本v1.2.3 ，"
    assert len(spaced) == len(mapping)
    # Alignment offsets on the spaced text map back to source character indices.
    start = spaced.index("Linux")
    end = start + len("Linux")
    assert remap_alignment_span(mapping, start, end) == (
        source.index("Linux"),
        source.index("Linux") + len("Linux"),
    )
    start = spaced.index("Terminal")
    assert remap_alignment_span(mapping, start, start + len("Terminal")) == (
        source.index("Terminal"),
        source.index("Terminal") + len("Terminal"),
    )
    # Protected decimal/version punctuation is never split by inserted spaces.
    assert "3.14" in spaced and "v1.2.3" in spaced
    assert prepare_alignment_text("你好，世界。")[0] == "你好，世界。"
    assert prepare_alignment_text("") == ("", ())


def test_normalization_combines_cjk_spacing_and_numeral_fixes():
    raw = " 这 台 Freedom 一百 终端 ， ADM 三A 和 RS 二三二 串口 。 "
    assert normalize_transcript_text(raw) == "这台 Freedom 100 终端，ADM3A 和 RS232 串口。"
