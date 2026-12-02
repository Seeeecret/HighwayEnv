"""Static QA for the final Markdown report.

Checks table/figure numbering, image existence, remaining placeholders and the
column count of every Markdown table.  Run before generating the docx.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
SOURCE = PROJECT / "report" / "期末报告_v2.md"


def main() -> int:
    text = SOURCE.read_text(encoding="utf-8")
    lines = text.splitlines()
    problems: list[str] = []

    for marker in ("INSERT_", "{{", "TODO", "待补"):
        if marker in text:
            problems.append(f"placeholder remains: {marker}")

    table_caps = [
        (int(a), int(b), line.strip())
        for line in lines
        if (m := re.match(r"\*\*表(\d+)-(\d+)　", line.strip()))
        for a, b in [m.groups()]
    ]
    figure_caps = [
        (int(a), int(b), alt)
        for line in lines
        if (m := re.match(r"!\[图(\d+)-(\d+)　(.*?)\]\((.*?)\)", line.strip()))
        for a, b, alt, _ in [m.groups()]
    ]

    for name, caps in (("table", table_caps), ("figure", figure_caps)):
        expected = 1
        for chapter, number, _ in caps:
            if chapter != 7:
                continue
            if number != expected:
                problems.append(
                    f"{name} numbering: expected 7-{expected}, got 7-{number}"
                )
            expected = number + 1
        if expected - 1 != len([c for c in caps if c[0] == 7]):
            problems.append(f"{name} count mismatch in chapter 7")

    image_paths = re.findall(r"!\[.*?\]\((.*?)\)", text)
    for rel in image_paths:
        if not (PROJECT / rel).exists():
            problems.append(f"missing image: {rel}")

    # Markdown table header/separator/body column counts.
    index = 0
    while index < len(lines):
        if lines[index].strip().startswith("|"):
            block = []
            start = index
            while index < len(lines) and lines[index].strip().startswith("|"):
                block.append(lines[index].strip())
                index += 1
            counts = {len(row.strip("|").split("|")) for row in block}
            if len(counts) != 1:
                problems.append(
                    f"table at line {start + 1} has inconsistent columns: {sorted(counts)}"
                )
            if len(block) < 2 or not re.fullmatch(r"\|[-:|\s]+\|", block[1]):
                problems.append(f"table at line {start + 1} lacks a separator row")
        else:
            index += 1

    if problems:
        print(f"{len(problems)} issue(s):")
        for problem in problems:
            print(" -", problem)
        return 1
    print(
        f"OK: {len(table_caps)} table captions, {len(figure_caps)} figure captions, "
        f"{len(image_paths)} image links"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
