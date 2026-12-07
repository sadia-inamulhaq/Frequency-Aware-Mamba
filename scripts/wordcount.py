"""Word count of the manuscript, broken down by section.

The brief caps the paper at 10,000 words, and the count only moves in one
direction as results arrive and pending facts are replaced by sentences. This
reports where the words actually are so that trimming is aimed rather than
guessed at.
"""

from __future__ import annotations

import sys
from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "paper" / "FAMamba_manuscript.docx"
CAP = 10_000


def words(text: str) -> int:
    return len(text.split())


def main() -> int:
    if not DOCX.exists():
        print(f"no manuscript at {DOCX}; run python -m paper.build_manuscript")
        return 1

    document = Document(DOCX)
    sections: list[list] = [["(front matter)", 0, 0]]

    for paragraph in document.paragraphs:
        style = paragraph.style.name if paragraph.style is not None else ""
        if style.startswith("Heading 1"):
            sections.append([paragraph.text.strip(), 0, 0])
        count = words(paragraph.text)
        sections[-1][1] += count
        if style.startswith("Caption"):
            sections[-1][2] += count

    captions = [p.text.strip() for p in document.paragraphs
                if (p.style.name if p.style is not None else "").startswith("Caption")
                and p.text.strip().lower().startswith("table")]

    table_words = 0
    per_table: list[tuple[str, int]] = []
    for index, table in enumerate(document.tables):
        count = sum(words(cell.text) for row in table.rows for cell in row.cells)
        label = captions[index] if index < len(captions) else f"table {index + 1}"
        per_table.append((label, count))
        table_words += count

    body = sum(section[1] for section in sections)
    print(f"{'section':<44}{'words':>8}{'captions':>10}")
    print("-" * 62)
    for name, count, caption in sections:
        if count:
            print(f"{name[:43]:<44}{count:>8}{caption:>10}")
    print("-" * 62)
    for label, count in per_table:
        print(f"  {label[:41]:<42}{count:>8}")
    print("-" * 62)
    print(f"{'paragraphs':<44}{body:>8}")
    print(f"{'table cells':<44}{table_words:>8}")
    print(f"{'TOTAL':<44}{body + table_words:>8}   cap {CAP:,}")

    over = body + table_words - CAP
    print(f"\n{'OVER by ' + str(over) if over > 0 else 'under cap by ' + str(-over)} words")
    return 0


if __name__ == "__main__":
    sys.exit(main())
