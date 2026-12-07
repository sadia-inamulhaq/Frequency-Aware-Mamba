"""Export the built manuscript to PDF.

The submission may be either Word or PDF, so the PDF is produced from the very
same .docx the build writes rather than typeset separately: anything else
risks the two disagreeing about what the paper says.

Word is tried first because the document is authored for Word and renders its
tables and spacing exactly as a marker opening the .docx would see them.
LibreOffice is the fallback for machines without Office; its output is close
but not identical, mostly in line breaking.

    python -m paper.export_pdf
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "paper" / "FAMamba_manuscript.docx"
PDF = DOCX.with_suffix(".pdf")

#: Word's enumeration for "save a copy as PDF".
WD_FORMAT_PDF = 17


def _via_word(source: Path, target: Path) -> bool:
    try:
        import win32com.client
    except ImportError:
        return False

    word = None
    try:
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = False
        # ReadOnly, and no automatic repagination prompts: this must not be
        # able to modify the file the rest of the pipeline treats as output.
        document = word.Documents.Open(str(source), ReadOnly=True,
                                       AddToRecentFiles=False)
        try:
            document.SaveAs(str(target), FileFormat=WD_FORMAT_PDF)
        finally:
            document.Close(SaveChanges=False)
    except Exception as error:               # noqa: BLE001 - reported, not hidden
        print(f"  Word export failed ({error}); trying LibreOffice")
        return False
    finally:
        if word is not None:
            try:
                word.Quit()
            except Exception:                # noqa: BLE001
                pass
    return target.exists()


def _via_libreoffice(source: Path, target: Path) -> bool:
    binary = shutil.which("soffice") or shutil.which("libreoffice")
    if binary is None:
        candidate = Path(r"C:\Program Files\LibreOffice\program\soffice.exe")
        binary = str(candidate) if candidate.exists() else None
    if binary is None:
        return False
    subprocess.run([binary, "--headless", "--convert-to", "pdf",
                    "--outdir", str(target.parent), str(source)],
                   check=True, capture_output=True, timeout=600)
    return target.exists()


def main() -> int:
    if not DOCX.exists():
        print(f"{DOCX.name} not found; run python -m paper.build_manuscript first")
        return 1
    if PDF.exists():
        PDF.unlink()

    if not (_via_word(DOCX, PDF) or _via_libreoffice(DOCX, PDF)):
        print("no converter available: install Microsoft Word or LibreOffice")
        return 1

    print(f"wrote {PDF}  ({PDF.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
