"""Generate the M8 local short-audio acceptance fixture set with Windows SAPI TTS.

Usage:
    .\\.venv312\\Scripts\\python.exe scripts\\generate_m8_fixtures.py
    .\\.venv312\\Scripts\\python.exe scripts\\generate_m8_fixtures.py --out artifacts/m8/fixtures

Audio files and metadata are written under ``artifacts/`` (not committed). The
script uses the offline Windows System.Speech voices (Huihui zh-CN / Zira en-US)
and deterministic Python-generated silence/noise clips so the set can be
recreated without network access.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import wave
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

ZH_VOICE = "Microsoft Huihui Desktop"
EN_VOICE = "Microsoft Zira Desktop"


def _ssml(body: str, lang: str) -> str:
    return (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
        f'xml:lang="{lang}">{body}</speak>'
    )


def build_specs():
    """Return fixture specs with SSML bodies, reference text and metadata checks."""

    def zh(fid, body, category, ref, checks, rate=0):
        return {
            "id": fid,
            "voice": "zh",
            "rate": rate,
            "ssml": _ssml(body, "zh-CN"),
            "reference": ref,
            "category": category,
            "checks": checks,
        }

    def en(fid, body, category, ref, checks, rate=0):
        return {
            "id": fid,
            "voice": "en",
            "rate": rate,
            "ssml": _ssml(body, "en-US"),
            "reference": ref,
            "category": category,
            "checks": checks,
        }

    p_left = "今天天气不错"
    p_right = "我们一起去公园散步"
    pause_ref = p_left + p_right
    specs = [
        zh(
            "zh_pause_100",
            f'{p_left}<break time="100ms"/>{p_right}',
            "pause",
            pause_ref,
            {"type": "pause", "left": p_left, "right": p_right, "expected": "none"},
        ),
        zh(
            "zh_pause_400",
            f'{p_left}<break time="400ms"/>{p_right}',
            "pause",
            pause_ref,
            {"type": "pause", "left": p_left, "right": p_right, "expected": "clause"},
        ),
        zh(
            "zh_pause_900",
            f'{p_left}<break time="900ms"/>{p_right}',
            "pause",
            pause_ref,
            {"type": "pause", "left": p_left, "right": p_right, "expected": "sentence"},
        ),
        zh(
            "zh_question",
            "今天天气怎么样？",
            "punctuation",
            "今天天气怎么样？",
            {"type": "contains_any", "tokens": ["？", "?"]},
        ),
        zh(
            "zh_exclamation",
            "太棒了！",
            "punctuation",
            "太棒了！",
            {"type": "contains_any", "tokens": ["！", "!"]},
        ),
        zh(
            "zh_quotes",
            '他说：“今天下雨。”然后走了。',
            "punctuation",
            "他说：“今天下雨。”然后走了。",
            {"type": "contains_all", "tokens": ["“", "”"]},
        ),
        zh(
            "zh_dunhao",
            "苹果、香蕉和橘子。",
            "punctuation",
            "苹果、香蕉和橘子。",
            {"type": "contains_any", "tokens": ["、"]},
        ),
        zh(
            "zh_ellipsis",
            "等等……还有一件事。",
            "punctuation",
            "等等……还有一件事。",
            {"type": "contains_any", "tokens": ["……", "…", "..."]},
        ),
        en(
            "en_decimal",
            "Pi is approximately 3.14.",
            "protected",
            "Pi is approximately 3.14.",
            {"type": "contains_any", "tokens": ["3.14"]},
        ),
        zh(
            "zh_decimal",
            "圆周率约等于3.14。",
            "protected",
            "圆周率约等于3.14。",
            {"type": "contains_any", "tokens": ["3.14", "三点一四"]},
        ),
        en(
            "en_thousands",
            "The order has 1,000 items.",
            "protected",
            "The order has 1,000 items.",
            {"type": "contains_any", "tokens": ["1,000", "1000", "一千"]},
        ),
        en(
            "en_version",
            "The current version is v1.2.3.",
            "protected",
            "The current version is v1.2.3.",
            {"type": "contains_any", "tokens": ["v1.2.3", "1.2.3"]},
        ),
        en(
            "en_time",
            "The meeting starts at 12:30.",
            "protected",
            "The meeting starts at 12:30.",
            {"type": "contains_any", "tokens": ["12:30", "十二点三十分", "十二点半"]},
        ),
        en(
            "en_phone",
            "Call 138-1234-5678 now.",
            "protected",
            "Call 138-1234-5678 now.",
            {"type": "contains_any", "tokens": ["138-1234-5678", "13812345678", "一三八一二三四五六七八"]},
        ),
        en(
            "en_abbreviation",
            "Mr. Smith arrived at 5 p.m.",
            "protected",
            "Mr. Smith arrived at 5 p.m.",
            {"type": "contains_any", "tokens": ["Mr.", "Mr"]},
        ),
        en(
            "en_question",
            "How are you today?",
            "punctuation",
            "How are you today?",
            {"type": "contains_any", "tokens": ["?"]},
        ),
        en(
            "en_exclamation",
            "What a beautiful day!",
            "punctuation",
            "What a beautiful day!",
            {"type": "contains_any", "tokens": ["!"]},
        ),
        en(
            "en_quotes",
            'He said, "I am fine."',
            "punctuation",
            'He said, "I am fine."',
            {"type": "contains_any", "tokens": ['"', "“", "”"]},
        ),
        en(
            "en_ellipsis",
            "Wait... I need to think.",
            "punctuation",
            "Wait... I need to think.",
            {"type": "contains_any", "tokens": ["...", "…"]},
        ),
        en(
            "en_digits",
            "The year 2026 has 365 days and 12 months.",
            "digits",
            "The year 2026 has 365 days and 12 months.",
            {"type": "tokens", "tokens": ["2026", "365", "12"]},
        ),
        zh(
            "mixed_tech",
            "现在的TTY缩写也是从Teletype留下来的。",
            "mixed",
            "现在的TTY缩写也是从Teletype留下来的。",
            {"type": "contains_any", "tokens": ["TTY", "Teletype"]},
        ),
        zh(
            "mixed_digits",
            "Altair 8800 是一九七零年代的产品。",
            "mixed",
            "Altair 8800 是一九七零年代的产品。",
            {"type": "contains_any", "tokens": ["8800", "八八零零", "Altair"]},
        ),
        zh(
            "zh_fast",
            "快速说话测试今天天气很好我们一起去公园散步",
            "fast",
            "快速说话测试今天天气很好我们一起去公园散步",
            {"type": "transcript"},
            rate=3,
        ),
        zh(
            "zh_slow",
            "慢速说话测试今天天气不错。",
            "slow",
            "慢速说话测试今天天气不错。",
            {"type": "transcript"},
            rate=-3,
        ),
        zh(
            "zh_news",
            "二零二六年十二月二十二日发布了新版本。",
            "digits",
            "二零二六年十二月二十二日发布了新版本。",
            {"type": "transcript"},
        ),
    ]
    return specs


def _write_tts_ps1(path: Path, specs, out_dir: Path) -> None:
    lines = [
        "Add-Type -AssemblyName System.Speech",
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)",
    ]
    for spec in specs:
        voice = ZH_VOICE if spec["voice"] == "zh" else EN_VOICE
        wav = out_dir / f"{spec['id']}.wav"
        ssml_path = out_dir / f".{spec['id']}.ssml"
        ssml_path.write_text(spec["ssml"], encoding="utf-8")
        lines.extend(
            [
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
                f"$s.SelectVoice('{voice}')",
                f"$s.Rate = {int(spec['rate'])}",
                f"$s.SetOutputToWaveFile('{str(wav)}', $fmt)",
                f"$ssml = [System.IO.File]::ReadAllText('{str(ssml_path)}', [System.Text.Encoding]::UTF8)",
                "$s.SpeakSsml($ssml)",
                "$s.SetOutputToNull()",
                "$s.Dispose()",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def _write_pcm_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> None:
    pcm = np.clip(np.asarray(samples, dtype=np.float64), -1.0, 1.0)
    pcm = np.rint(pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts/m8/fixtures")
    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = build_specs()
    with tempfile.TemporaryDirectory(prefix="v2s_m8_tts_") as temp_dir:
        ps1 = Path(temp_dir) / "generate.ps1"
        _write_tts_ps1(ps1, specs, out_dir.resolve())
        result = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            check=False,
        )
        if result.returncode != 0:
            print(result.stdout)
            print(result.stderr)
            raise SystemExit(f"PowerShell TTS failed: {result.returncode}")
    # Clean up temporary SSML sidecar files.
    for ssml_file in out_dir.glob(".*.ssml"):
        ssml_file.unlink(missing_ok=True)

    # Deterministic non-speech fixtures.
    sample_rate = 16000
    silence = np.zeros(sample_rate * 2, dtype=np.float32)
    _write_pcm_wav(out_dir / "silence.wav", silence, sample_rate)
    rng = np.random.default_rng(20261222)
    noise = rng.normal(0.0, 0.08, size=sample_rate * 2).astype(np.float32)
    _write_pcm_wav(out_dir / "noise.wav", noise, sample_rate)

    specs.append(
        {
            "id": "silence",
            "voice": "python",
            "rate": 0,
            "ssml": "",
            "reference": "",
            "category": "no_speech",
            "checks": {"type": "no_speech"},
        }
    )
    specs.append(
        {
            "id": "noise",
            "voice": "python",
            "rate": 0,
            "ssml": "",
            "reference": "",
            "category": "noise",
            "checks": {"type": "no_speech_tolerant"},
        }
    )
    metadata = []
    for spec in specs:
        wav = out_dir / f"{spec['id']}.wav"
        if not wav.is_file() or wav.stat().st_size < 100:
            raise SystemExit(f"missing generated fixture: {wav}")
        with wave.open(str(wav), "rb") as handle:
            samples = handle.getnframes()
            sr = handle.getframerate()
        metadata.append(
            {
                "id": spec["id"],
                "file": wav.name,
                "voice": spec["voice"],
                "rate": spec["rate"],
                "category": spec["category"],
                "reference": spec["reference"],
                "checks": spec["checks"],
                "sample_rate": sr,
                "samples": samples,
            }
        )
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"generated {len(metadata)} fixtures in {out_dir}")
    for item in metadata:
        print(f"  {item['id']:18s} {item['category']:14s} {item['samples']/item['sample_rate']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
