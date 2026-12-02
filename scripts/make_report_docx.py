"""Convert the Markdown report into a formatted Chinese Word document."""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
SOURCE = PROJECT / "report" / "期末报告_v2.md"
OUTPUT = PROJECT / "report" / "期末报告.docx"


def _set_run_font(run, size: float = 10.5, bold: bool = False, east_asia: str = "宋体",
                  latin: str = "Times New Roman", italic: bool = False, color=None) -> None:
    run.font.name = latin
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), east_asia)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)


def _add_field(paragraph, instruction: str) -> None:
    run = paragraph.add_run()
    fld_char_begin = OxmlElement("w:fldChar")
    fld_char_begin.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = instruction
    fld_char_separate = OxmlElement("w:fldChar")
    fld_char_separate.set(qn("w:fldCharType"), "separate")
    fld_char_end = OxmlElement("w:fldChar")
    fld_char_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char_begin)
    run._r.append(instr_text)
    run._r.append(fld_char_separate)
    run._r.append(fld_char_end)


def _setup_document(document: Document) -> None:
    section = document.sections[0]
    section.top_margin = Cm(2.4)
    section.bottom_margin = Cm(2.4)
    section.left_margin = Cm(2.6)
    section.right_margin = Cm(2.4)
    normal = document.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.paragraph_format.line_spacing = 1.45
    normal.paragraph_format.space_after = Pt(2)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_field(footer, " PAGE ")


def _add_inline(paragraph, text: str, size: float = 10.5, base_bold: bool = False) -> None:
    """Render **bold** and `code` inline spans."""
    tokens = re.split(r"(\*\*.+?\*\*|`.+?`)", text)
    for token in tokens:
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            _set_run_font(run, size=size, bold=True)
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            _set_run_font(run, size=size - 0.5, east_asia="等线", latin="Consolas")
        else:
            _add_plain_with_math(paragraph, token, size, base_bold)


def _add_math(paragraph, text: str, size: float = 10.5) -> None:
    """Render display math with real subscripts (e.g. r_t, A_{t+1})."""
    text = text.strip().rstrip("，。；,;")
    position = 0
    while position < len(text):
        if text[position] == "_" and position + 1 < len(text):
            if text[position + 1] == "{":
                depth = 1
                end = position + 2
                while end < len(text) and depth:
                    if text[end] == "{":
                        depth += 1
                    elif text[end] == "}":
                        depth -= 1
                    end += 1
                subscript = text[position + 2:end - 1]
                subscript = re.sub(r"[_{}]", "", subscript)
                position = end
            else:
                subscript = text[position + 1]
                position += 2
            run = paragraph.add_run(subscript)
            _set_run_font(run, size=size - 1.2, italic=True, latin="Cambria Math")
            run.font.subscript = True
            continue
        run = paragraph.add_run(text[position])
        _set_run_font(run, size=size, italic=True, latin="Cambria Math")
        position += 1


_INLINE_MATH = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"A_\{t\+1\}|R_TTC|R_gap|R_rear|R_conflict|r_base|v_max|"
    r"B_t|A_t|L_t|d_t|r_t|y_t|λ_h|λ_l"
    r")(?![A-Za-z0-9_])"
)


def _add_math_token(paragraph, token: str, size: float, bold: bool) -> None:
    base, separator, subscript = token.partition("_")
    run = paragraph.add_run(base)
    _set_run_font(run, size=size, bold=bold, italic=True, latin="Cambria Math")
    if separator:
        run = paragraph.add_run(subscript.strip("{}"))
        _set_run_font(run, size=size - 1.2, bold=bold, italic=True, latin="Cambria Math")
        run.font.subscript = True


def _add_plain_with_math(paragraph, text: str, size: float, bold: bool) -> None:
    position = 0
    for match in _INLINE_MATH.finditer(text):
        if match.start() > position:
            run = paragraph.add_run(text[position:match.start()])
            _set_run_font(run, size=size, bold=bold)
        _add_math_token(paragraph, match.group(0), size, bold)
        position = match.end()
    if position < len(text):
        run = paragraph.add_run(text[position:])
        _set_run_font(run, size=size, bold=bold)


def _add_body(document: Document, text: str, indent: bool = True) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.line_spacing = 1.45
    if indent:
        paragraph.paragraph_format.first_line_indent = Pt(21)
    _add_inline(paragraph, text, size=10.5)


def _set_outline_level(paragraph, level: int) -> None:
    """Give a hand-styled heading an outline level so Word's TOC can see it."""
    p_pr = paragraph._p.get_or_add_pPr()
    if p_pr.find(qn("w:outlineLvl")) is not None:
        return
    outline = OxmlElement("w:outlineLvl")
    outline.set(qn("w:val"), str(max(0, level - 1)))
    p_pr.append(outline)


def _add_toc(document: Document) -> None:
    """Insert a real TOC field; page numbers are filled in by Word on update."""
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.line_spacing = 1.0
    _add_field(paragraph, ' TOC \\o "1-3" \\h \\z \\u ')


def _add_heading(document: Document, text: str, level: int, in_toc: bool = True) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(12 if level <= 2 else 8)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.keep_with_next = True
    sizes = {1: 16, 2: 14, 3: 12, 4: 11}
    run = paragraph.add_run(text)
    _set_run_font(run, size=sizes.get(level, 11), bold=True, east_asia="黑体", latin="Arial")
    if level == 1:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if in_toc:
        _set_outline_level(paragraph, level)


def _add_table(document: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    columns = max(len(row) for row in rows)
    rows = [row + [""] * (columns - len(row)) for row in rows]
    table = document.add_table(rows=len(rows), cols=columns)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for i, row in enumerate(rows):
        tr_pr = table.rows[i]._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
        if i == 0:
            tbl_header = OxmlElement("w:tblHeader")
            tbl_header.set(qn("w:val"), "true")
            tr_pr.append(tbl_header)
        for j, cell_text in enumerate(row):
            cell = table.cell(i, j)
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.space_after = Pt(0)
            if i < len(rows) - 1:
                paragraph.paragraph_format.keep_with_next = True
            _add_inline(paragraph, cell_text.strip(), size=8, base_bold=(i == 0))
            if i == 0:
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "E8EEF7")
                cell._tc.get_or_add_tcPr().append(shading)
    document.add_paragraph().paragraph_format.space_after = Pt(2)


def _add_image(document: Document, alt: str, path: Path, width_cm: float = 15.2) -> None:
    if not path.exists():
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(f"[缺图：{path}]")
        _set_run_font(run, size=9, italic=True, color=RGBColor(0x99, 0x00, 0x00))
        return
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    if alt:
        caption = document.add_paragraph()
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_run = caption.add_run(alt)
        _set_run_font(cap_run, size=9, east_asia="宋体")


def _add_code_block(document: Document, lines: list[str]) -> None:
    for position, line in enumerate(lines):
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.left_indent = Cm(0.6)
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.space_after = Pt(0)
        if position < len(lines) - 1:
            paragraph.paragraph_format.keep_with_next = True
        run = paragraph.add_run(line if line else " ")
        _set_run_font(run, size=8.5, east_asia="等线", latin="Consolas")


def _parse_table(lines: list[str], start: int) -> tuple[list[list[str]], int]:
    rows: list[list[str]] = []
    index = start
    while index < len(lines) and lines[index].strip().startswith("|"):
        line = lines[index].strip()
        if not re.fullmatch(r"\|[-:|\s]+\|", line):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            rows.append(cells)
        index += 1
    return rows, index


def convert(source: Path | None = None, output: Path | None = None) -> None:
    source = source or SOURCE
    output = output or OUTPUT
    text = source.read_text(encoding="utf-8")
    lines = text.splitlines()
    document = Document()
    _setup_document(document)

    index = 0
    first_heading = True
    metadata_mode = False
    while index < len(lines):
        line = lines[index].rstrip()
        stripped = line.strip()

        if not stripped:
            index += 1
            continue

        if stripped == "<!--TOC-->":
            _add_toc(document)
            index += 1
            continue

        if stripped in ("<!--PAGEBREAK-->", "<!--pagebreak-->"):
            document.add_page_break()
            index += 1
            continue

        if stripped == "---":
            if metadata_mode:
                metadata_mode = False
                document.add_page_break()
            else:
                document.add_paragraph().paragraph_format.space_after = Pt(2)
            index += 1
            continue

        if stripped.startswith("# "):
            title = stripped[2:].strip()
            if first_heading:
                first_heading = False
                metadata_mode = True
                paragraph = document.add_paragraph()
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                paragraph.paragraph_format.space_before = Pt(60)
                paragraph.paragraph_format.space_after = Pt(18)
                run = paragraph.add_run(title)
                _set_run_font(run, size=22, bold=True, east_asia="黑体", latin="Arial")
                index += 1
                continue
            _add_heading(document, title, 1)
            index += 1
            continue

        if metadata_mode:
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_after = Pt(4)
            _add_inline(paragraph, stripped, size=12)
            index += 1
            continue

        if stripped.startswith("## "):
            heading = stripped[3:].strip()
            _add_heading(document, heading, 2, in_toc=heading not in ("目录", "Contents"))
            index += 1
            continue
        if stripped.startswith("### "):
            _add_heading(document, stripped[4:].strip(), 3)
            index += 1
            continue
        if stripped.startswith("#### "):
            _add_heading(document, stripped[5:].strip(), 4)
            index += 1
            continue

        if stripped.startswith("```"):
            code_lines: list[str] = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            index += 1
            _add_code_block(document, code_lines)
            continue

        image_match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", stripped)
        if image_match:
            alt, path_text = image_match.groups()
            _add_image(document, alt, PROJECT / path_text)
            index += 1
            continue

        if stripped.startswith("|"):
            if document.paragraphs and document.paragraphs[-1].text.strip().startswith("表"):
                document.paragraphs[-1].paragraph_format.keep_with_next = True
            rows, index = _parse_table(lines, index)
            _add_table(document, rows)
            continue

        if stripped.startswith(">"):
            content = stripped.lstrip("> ").strip()
            if "=" in content and len(content) < 160:
                paragraph = document.add_paragraph()
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                paragraph.paragraph_format.space_before = Pt(3)
                paragraph.paragraph_format.space_after = Pt(5)
                _add_math(paragraph, content)
            else:
                paragraph = document.add_paragraph()
                paragraph.paragraph_format.left_indent = Cm(0.8)
                paragraph.paragraph_format.right_indent = Cm(0.8)
                paragraph.paragraph_format.line_spacing = 1.35
                _add_inline(paragraph, content, size=9.5)
            index += 1
            continue

        if re.match(r"^[-*] ", stripped):
            paragraph = document.add_paragraph(style="List Bullet")
            paragraph.paragraph_format.line_spacing = 1.35
            _add_inline(paragraph, stripped[2:].strip(), size=10.5)
            index += 1
            continue

        if re.match(r"^\d+\. ", stripped):
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            paragraph.paragraph_format.left_indent = Cm(0.74)
            paragraph.paragraph_format.first_line_indent = Cm(-0.74)
            paragraph.paragraph_format.line_spacing = 1.35
            _add_inline(paragraph, stripped, size=10.5)
            index += 1
            continue

        _add_body(document, stripped)
        index += 1

    document.core_properties.title = "基于 HighwayEnv 的风险自适应强化学习驾驶决策与鲁棒性评测"
    document.core_properties.author = "白浩然"
    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)
    print(f"wrote {output}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Render the report Markdown as a Chinese Word document.")
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()
    convert(Path(args.source), Path(args.output))
