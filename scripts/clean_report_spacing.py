"""Remove spaces between Chinese characters and ASCII alphanumerics in the report.

English word spacing, operators, code spans/blocks and full-width separators are
left untouched.
"""
from __future__ import annotations

import re
from pathlib import Path

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
SOURCE = PROJECT / "report" / "期末报告_v2.md"

CJK = r"\u4e00-\u9fff"
ASCII = "A-Za-z0-9\ue000\ue001"
PATTERNS = (
    re.compile(rf"([{CJK}])[ \t]+([{ASCII}])"),
    re.compile(rf"([{ASCII}])[ \t]+([{CJK}])"),
)
FENCE = re.compile(r"```.*?```", re.S)
INLINE = re.compile(r"`[^`\n]+`")
HEADING = re.compile(rf"(^#{{1,6}} \d+(?:\.\d+)*)([{CJK}])", re.M)


def _clean_segment(text: str) -> str:
    for pattern in PATTERNS:
        text = pattern.sub(r"\1\2", text)
    return HEADING.sub(r"\1 \2", text)


def clean(text: str) -> str:
    protected: list[str] = []

    def stash(match: re.Match[str]) -> str:
        protected.append(match.group(0))
        return f"\ue000{len(protected) - 1}\ue001"

    text = FENCE.sub(stash, text)
    text = INLINE.sub(stash, text)
    text = _clean_segment(text)
    for index, value in enumerate(protected):
        text = text.replace(f"\ue000{index}\ue001", value)
    return text


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Remove CJK/ASCII spacing in the report.")
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--output", default=None, help="defaults to in-place")
    args = parser.parse_args()
    source = Path(args.source)
    target = Path(args.output) if args.output else source
    text = source.read_text(encoding="utf-8")
    cleaned = clean(text)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(cleaned)
    print(f"cleaned {source} -> {target}")


if __name__ == "__main__":
    main()
