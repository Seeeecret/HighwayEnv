"""Populate the Word TOC field in the delivered docx and export a QA PDF.

python-docx can only insert an empty ``TOC`` field; the entries and page
numbers exist once Word has laid the document out.  This helper drives Word
through COM to update the field, save the document (so the delivered .docx
already shows a filled 目录) and export a PDF for page-level QA.
"""
from __future__ import annotations

import argparse
from pathlib import Path

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")


def run(docx: Path, pdf: Path | None) -> None:
    docx = docx.resolve()
    pdf = pdf.resolve() if pdf is not None else None
    import pythoncom  # type: ignore
    import win32com.client  # type: ignore

    pythoncom.CoInitialize()
    app = win32com.client.DispatchEx("Word.Application")
    app.Visible = False
    app.DisplayAlerts = 0
    try:
        document = app.Documents.Open(str(docx), ReadOnly=False)
        try:
            document.Repaginate()
            contents = document.TablesOfContents
            print(f"tables of contents: {contents.Count}")
            for index in range(1, contents.Count + 1):
                contents.Item(index).Update()
            document.Fields.Update()
            entries = contents.Item(1).Range.Paragraphs.Count if contents.Count else 0
            print(f"toc entries: {entries}")
            document.Save()
            if pdf is not None:
                pdf.parent.mkdir(parents=True, exist_ok=True)
                # (FileName, FileFormat=17 wdFormatPDF, ExcludeDocProps, Intent)
                document.ExportAsFixedFormat(str(pdf), 17, False, 0)
                print(f"pages: {document.ComputeStatistics(2)}")
                print(f"wrote {pdf}")
        finally:
            document.Close(False)
    finally:
        app.Quit()
        pythoncom.CoUninitialize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docx", default=str(PROJECT / "report" / "期末报告.docx"))
    parser.add_argument("--pdf", default=None, help="Optional QA PDF output path.")
    args = parser.parse_args()
    # Word resolves bare names against its own working directory, so only
    # absolute paths are safe here.
    run(Path(args.docx).resolve(), Path(args.pdf).resolve() if args.pdf else None)
