"""Check that every number in the report's result tables matches the final analysis.

The report is written by hand from ``report/_qa/controlled_tables.md``, which
``scripts/render_report_tables.py`` generates from
``results_controlled/analysis/analysis.json``.  Hand-copied digits go stale when
a cache is refreshed, so this script compares the two files table by table and
writes a UTF-8 diff report.  Exit code is non-zero when any table disagrees.

Usage::

    D:/Anaconda/python.exe scripts/check_table_numbers.py [--verbose]
"""
from __future__ import annotations

import argparse
import io
import re
import sys
from pathlib import Path

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
REPORT = PROJECT / "report" / "期末报告_v2.md"
RENDER = PROJECT / "report" / "_qa" / "controlled_tables.md"
OUTPUT = PROJECT / "report" / "_qa" / "table_number_diff.txt"

# report caption prefix -> heading of the block written by render_report_tables.py
PAIRS = (
    ("**表7-2", "## 主消融安全与效率"),
    ("**表7-3", "## 主消融机制指标"),
    ("**表7-4", "## 相对A的变化"),
    ("**表7-5", "## 主消融配对差值"),
    ("**表7-6", "## 目标核对"),
    ("**表7-7", "## 逐训练种子碰撞率"),
    ("**表7-8", "## 表7-8"),
    ("**表7-9", "## 表7-9"),
    ("**表7-10", "## 表7-10"),
    ("**表7-11", "## 表7-11"),
    ("**表7-17", "## 表7-17"),
    ("**表7-16", "## 阈值敏感性"),
    ("**表7-18", "## 观测噪声"),
    ("**表7-19", "## 交通行为泛化"),
    ("**表7-20", "## 分场景结果"),
    ("**表7-21", "## 分密度结果"),
    ("**表7-22", "## 决策时延"),
)

NUMBER = re.compile(r"[+−-]?\d+(?:\.\d+)?")


def normalise(token: str) -> str:
    token = token.replace("−", "-").replace("+", "")
    if token.startswith("-0") and float(token) == 0.0:
        token = "0"
    return token


def numbers(text: str) -> list[float]:
    values = []
    for token in NUMBER.findall(text):
        try:
            values.append(round(float(normalise(token)), 4))
        except ValueError:
            continue
    return values


def table_after(lines: list[str], index: int) -> list[str]:
    """Collect the markdown table that follows ``lines[index]``."""
    rows: list[str] = []
    for line in lines[index + 1:]:
        if line.startswith("|---") or line.startswith("|-"):
            continue
        if not line.strip():
            if rows:
                break
            continue
        if line.startswith("|"):
            rows.append(line)
        elif rows:
            break
    return rows


def row_key(cells: list[str]) -> str:
    """Key a row by its leading label cells (cells that hold no values)."""
    labels: list[str] = []
    for cell in cells:
        if any(character.isdigit() for character in cell) or "—" in cell or "[" in cell:
            break
        labels.append(cell)
    if not labels:
        labels = [cells[0]]
    return "|".join(labels)


def key_rows(rows: list[str]) -> dict[str, str]:
    keyed: dict[str, str] = {}
    for row in rows:
        cells = [cell.strip().replace(" ", "").replace("−", "-") for cell in row.strip().strip("|").split("|")]
        keyed.setdefault(row_key(cells), row)
    return keyed


def compare(report: list[str], render: list[str], label: str) -> tuple[list[str], list[str]]:
    """Compare the report table with the freshly rendered one.

    Rows are keyed by their first cell.  Rows present in both are compared
    number by number; a row only in the report is a problem (stale or invented
    data), a row only in the render is informational because the report may
    deliberately omit or merge rows.  When the two tables share no key at all,
    fall back to requiring that every rendered number appears in the report.
    """
    problems: list[str] = []
    notes: list[str] = []
    a, b = key_rows(report), key_rows(render)
    common = [key for key in a if key in b]
    if common:
        for key in common:
            left, right = numbers(a[key]), numbers(b[key])
            cells_left = a[key].strip().strip("|").split("|")
            cells_right = b[key].strip().strip("|").split("|")
            if len(cells_left) != len(cells_right):
                notes.append(
                    f"{label}: row {key} has {len(cells_left)} report cells vs "
                    f"{len(cells_right)} render cells; compared as number sequences"
                )
            if left != right:
                problems.append(
                    f"{label}: row {key}\n    report: {a[key].strip()}\n    render: {b[key].strip()}"
                )
        for key in a:
            if key not in b:
                problems.append(
                    f"{label}: report-only row {key}: {a[key].strip()}"
                )
        for key in b:
            if key not in a:
                notes.append(f"{label}: render-only row {key} (not in the report)")
        return problems, notes

    left = sorted(value for row in report for value in numbers(row))
    right = sorted(value for row in render for value in numbers(row))
    missing = [
        value
        for value in right
        if right.count(value) > left.count(value)
    ]
    extra = [
        value
        for value in left
        if left.count(value) > right.count(value)
    ]
    if missing or extra:
        problems.append(
            f"{label}: no shared row keys; rendered numbers missing from the report "
            f"{sorted(set(missing))}, report numbers absent from the render {sorted(set(extra))}"
        )
    else:
        notes.append(f"{label}: keys differ, but every rendered number appears in the report")
    return problems, notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    report_lines = REPORT.read_text(encoding="utf-8").splitlines()
    render_lines = RENDER.read_text(encoding="utf-8").splitlines()

    problems: list[str] = []
    notes: list[str] = []
    checked: list[str] = []
    for caption, heading in PAIRS:
        report_hit = next(
            (i for i, line in enumerate(report_lines) if line.startswith(caption)), None
        )
        render_hit = next(
            (i for i, line in enumerate(render_lines) if line.startswith(heading)), None
        )
        if report_hit is None:
            problems.append(f"{caption}: caption not found in the report")
            continue
        if render_hit is None:
            problems.append(f"{heading}: block not found in the render")
            continue
        rows_report = table_after(report_lines, report_hit)
        rows_render = table_after(render_lines, render_hit)
        if len(rows_report) < 2 or len(rows_render) < 2:
            problems.append(
                f"{caption}: empty table (report {len(rows_report)} rows, render {len(rows_render)} rows)"
            )
            continue
        if rows_report[0].replace(" ", "") != rows_render[0].replace(" ", ""):
            notes.append(
                f"{caption}: header differs\n    report: {rows_report[0].strip()}\n"
                f"    render: {rows_render[0].strip()}"
            )
        checked.append(
            f"{caption}: {len(rows_report) - 1} data rows vs render {len(rows_render) - 1}"
        )
        table_problems, table_notes = compare(rows_report[1:], rows_render[1:], caption)
        problems.extend(table_problems)
        notes.extend(table_notes)

    text = "\n".join(
        [
            f"report   : {REPORT}",
            f"render   : {RENDER}",
            f"tables   : {len(PAIRS)} compared",
            "",
            "## checked",
            *checked,
            "",
            "## problems" if problems else "## problems: none",
            *(problems or ["OK: every compared table matches the final analysis output."]),
            "",
            "## notes",
            *(notes or ["none"]),
        ]
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(text + "\n", encoding="utf-8")
    stream = sys.stdout
    stream.buffer.write((text + "\n").encode("utf-8", "replace"))
    if args.verbose:
        print(f"wrote {OUTPUT}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.stdout = sys.stdout if isinstance(sys.stdout, io.TextIOWrapper) else sys.stdout
    raise SystemExit(main())
