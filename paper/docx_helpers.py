"""Word-document primitives: headings, numbered equations, tables and figures.

Kept separate from the prose so that the manuscript module reads as text rather
than as formatting calls. Everything produced here is native Word content:
tables are real tables with real cells, not pictures of tables, which the
assignment requires explicitly.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

BODY_FONT = "Times New Roman"
MONO_FONT = "Consolas"


class Numbering:
    """Sequential counters for equations, tables and figures.

    The manuscript refers to items by name (``eq.pole``) and this class turns
    those into numbers, so inserting an equation renumbers every later
    reference automatically instead of silently desynchronising the text.
    """

    def __init__(self) -> None:
        self._counters: dict[str, int] = {}
        self._assigned: dict[str, int] = {}

    def number(self, kind: str, key: str) -> int:
        token = f"{kind}:{key}"
        if token not in self._assigned:
            self._counters[kind] = self._counters.get(kind, 0) + 1
            self._assigned[token] = self._counters[kind]
        return self._assigned[token]

    def ref(self, kind: str, key: str) -> str:
        return str(self.number(kind, key))

    def total(self, kind: str) -> int:
        return self._counters.get(kind, 0)


def setup_styles(document) -> None:
    """Single-column body text, consistent fonts, modest spacing."""
    normal = document.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    # East-Asian font binding, or Word silently substitutes for some glyphs.
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), BODY_FONT)

    for name, size, bold in [("Heading 1", 13, True), ("Heading 2", 11.5, True),
                             ("Heading 3", 10.5, True)]:
        style = document.styles[name]
        style.font.name = BODY_FONT
        style.font.size = Pt(size)
        style.font.bold = bold
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(10)
        style.paragraph_format.space_after = Pt(4)

    for section in document.sections:
        section.left_margin = section.right_margin = Inches(1.0)
        section.top_margin = section.bottom_margin = Inches(1.0)


def title_block(document, title: str, authors: str, affiliation: str) -> None:
    """The first thing on page one, as required: no cover page."""
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(title)
    run.bold = True
    run.font.size = Pt(15)
    paragraph.paragraph_format.space_after = Pt(8)

    for text, size, italic in [(authors, 10.5, False), (affiliation, 9.5, True)]:
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(text)
        run.font.size = Pt(size)
        run.italic = italic
        paragraph.paragraph_format.space_after = Pt(2)


#: ``**bold**``, ``*italic*``, and a symbol with a one-character subscript.
#:
#: The subscript arm is deliberately narrow. Prose here carries both maths
#: (``c_k``, ``Delta_t``, ``jDeltaomega_n``) and identifiers
#: (``val_max_batches``, ``run_main``, ``make_figures``), and lowering part
#: of a script name would be worse than leaving a symbol flat. Requiring the
#: subscript to be a single character with no word character after it
#: excludes every identifier in the paper, and refusing a neighbouring ``.``
#: or ``/`` keeps paths such as ``analysis/make_tables.py`` intact.
_INLINE = re.compile(
    r"\*\*(?P<bold>.+?)\*\*"
    r"|\*(?P<italic>.+?)\*"
    # The stem admits combining marks so that λ̄_n, where the macron is its
    # own non-word codepoint, is still seen as a symbol carrying a subscript.
    r"|(?<![\w./])(?P<stem>[\w\u0300-\u036f]{1,4})"
    r"(?:_(?P<sub>\w)|\^(?:\((?P<supgroup>[^()]{1,12})\)|(?P<sup>\w)))"
    r"(?!\w|\.\w|/)",
    re.DOTALL,
)


def _inline_runs(text: str):
    """Split body text into ``(chunk, bold, italic, script)`` spans.

    Splitting on ``**`` alone, as this used to, left single asterisks
    untouched, so the paper printed *initialisation* with its asterisks
    showing in seven places.
    """
    position = 0
    for match in _INLINE.finditer(text):
        if match.start() > position:
            yield text[position:match.start()], False, False, None
        group = match.groupdict()
        if group["bold"] is not None:
            yield group["bold"], True, False, None
        elif group["italic"] is not None:
            yield group["italic"], False, True, None
        else:
            yield group["stem"], False, False, None
            if group["sub"] is not None:
                yield group["sub"], False, False, "sub"
            else:
                yield group["supgroup"] or group["sup"], False, False, "sup"
        position = match.end()
    if position < len(text):
        yield text[position:], False, False, None


def para(document, text: str, justify: bool = True, size: float | None = None,
         italic: bool = False, space_after: float | None = None):
    """A body paragraph. ``**bold**`` and ``*italic*`` spans are honoured."""
    paragraph = document.add_paragraph()
    if justify:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for chunk, is_bold, is_italic, script in _inline_runs(text):
        if not chunk:
            continue
        run = paragraph.add_run(chunk)
        run.bold = is_bold
        run.italic = italic or is_italic
        run.font.subscript = script == "sub"
        run.font.superscript = script == "sup"
        if size:
            run.font.size = Pt(size)
    if space_after is not None:
        paragraph.paragraph_format.space_after = Pt(space_after)
    return paragraph


def bullet(document, text: str):
    paragraph = document.add_paragraph(style="List Bullet")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for chunk, is_bold, is_italic, script in _inline_runs(text):
        if not chunk:
            continue
        run = paragraph.add_run(chunk)
        run.bold = is_bold
        run.italic = is_italic
        run.font.subscript = script == "sub"
        run.font.superscript = script == "sup"
    return paragraph


def proposition(document, label: str, body: str):
    """A formal statement, set off from the prose it sits in.

    The two propositions carry the paper's claims about pole geometry and are
    cited by number in the Discussion, so a reader has to be able to find
    them. Left as ordinary paragraphs they were indistinguishable from the
    argument around them, and Proposition 1 in particular read as the tail of
    a sentence rather than a statement.
    """
    paragraph = para(document, f"**{label}** {body}")
    layout = paragraph.paragraph_format
    layout.space_before = Pt(10)
    layout.space_after = Pt(10)
    layout.left_indent = Inches(0.25)
    layout.right_indent = Inches(0.25)
    return paragraph


#: Characters with a dedicated Unicode sub- or superscript form, used for a
#: script inside another script, which Word cannot nest.
_SUBSCRIPTABLE = str.maketrans("0123456789+-=()aehijklmnoprstuvx",
                               "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ")
_SUPERSCRIPTABLE = str.maketrans("0123456789+-=()abcdefghijklmnoprstuvwxyz",
                                 "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ")

#: ``_x``, ``_{xyz}``, ``^x`` and ``^{xyz}`` in an equation body.
_SCRIPT = re.compile(r"([_^])(?:\{([^{}]*)\}|(.))")


def _fold_nested_scripts(text: str) -> str:
    """Resolve a script inside a script, which Word has no run flag for.

    The outer script becomes a real run; anything marked inside it is folded
    to its Unicode form, so ``e^{j(Omega_n - theta)}`` keeps its subscript n
    instead of printing the underscore.
    """
    def swap(match: re.Match) -> str:
        inner = match.group(2) if match.group(2) is not None else match.group(3)
        table = _SUBSCRIPTABLE if match.group(1) == "_" else _SUPERSCRIPTABLE
        return inner.translate(table)
    return _SCRIPT.sub(swap, text)


def _equation_runs(body: str):
    """Split an equation into ``(chunk, script)`` spans."""
    position = 0
    for match in _SCRIPT.finditer(body):
        if match.start() > position:
            yield body[position:match.start()], None
        content = match.group(2) if match.group(2) is not None else match.group(3)
        kind = "sub" if match.group(1) == "_" else "sup"
        yield _fold_nested_scripts(content), kind
        position = match.end()
    if position < len(body):
        yield body[position:], None


def equation(document, body: str, number: int):
    """A centred equation with a right-aligned number, via tab stops.

    Subscripts and superscripts are set as such rather than left as the
    ``h_{t-1}`` and ``e^{j\u03b8}`` source markup, which the page used to show
    verbatim.
    """
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(6)
    stops = paragraph.paragraph_format.tab_stops
    stops.add_tab_stop(Inches(3.1), WD_TAB_ALIGNMENT.CENTER)
    stops.add_tab_stop(Inches(6.4), WD_TAB_ALIGNMENT.RIGHT)

    paragraph.add_run("\t").italic = True
    for chunk, script in _equation_runs(body):
        if not chunk:
            continue
        run = paragraph.add_run(chunk)
        run.italic = True
        if script == "sub":
            run.font.subscript = True
        elif script == "sup":
            run.font.superscript = True
    paragraph.add_run(f"\t({number})").italic = True
    return paragraph


def caption(document, text: str, above: bool = False):
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = paragraph.add_run(text)
    run.font.size = Pt(9)
    run.italic = True
    paragraph.paragraph_format.space_before = Pt(2 if not above else 8)
    paragraph.paragraph_format.space_after = Pt(8 if not above else 2)
    return paragraph


def _shade(cell, hex_colour: str) -> None:
    element = OxmlElement("w:shd")
    element.set(qn("w:fill"), hex_colour)
    cell._tc.get_or_add_tcPr().append(element)


#: Printable width between the one-inch margins set in :func:`setup_styles`.
TEXT_WIDTH = 6.5


def _repeat_header(row) -> None:
    """Mark a row as a header so Word reprints it after a page break."""
    marker = OxmlElement("w:tblHeader")
    marker.set(qn("w:val"), "true")
    row._tr.get_or_add_trPr().append(marker)


def _fixed_layout(table) -> None:
    """Hold the measured column widths.

    Word's default is to re-fit columns to its own estimate of the content,
    which on a nine-column table collapses the numeric columns to fit the
    long model names in the header. The widths here are already measured, so
    the layout is pinned and Word is told not to help.
    """
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    table._tbl.tblPr.append(layout)
    table.autofit = False


#: Mean advance width of Times New Roman as a fraction of the point size, and
#: the cell padding Word adds either side. Both are estimates; they only have
#: to be close enough to stop a column being given less room than its longest
#: unbreakable word.
_CHAR_WIDTH = 0.52
_CELL_PADDING = 0.14


def _column_widths(rows: list[list[str]], size: float) -> list[float]:
    """Divide the page between columns, measured in inches.

    Each column first claims a floor: the width of its longest single word,
    header included. Below that a column cannot wrap, it can only break words,
    which is what turned the heading "Variables" into "Vari able s". Whatever
    is left over is then offered to the columns whose cells are longer than
    one word, since those are the ones that wrap gracefully.
    """
    char = _CHAR_WIDTH * size / 72.0
    ncols = max(len(r) for r in rows)
    # One pathological token -- a dataset name like
    # ElectricityLoadDiagrams20112014 -- would otherwise claim a third of the
    # page as its floor and leave every other column at its minimum. Past
    # this cap the token is left to Word to break.
    ceiling = max(0.55, 1.5 * TEXT_WIDTH / ncols)
    floors, wants = [], []
    for index in range(ncols):
        cells = [r[index] for r in rows if index < len(r)]
        word = max((len(w) for cell in cells for w in cell.split()), default=3)
        whole = max((len(cell) for cell in cells), default=3)
        floors.append(min(word * char + _CELL_PADDING, ceiling))
        wants.append(whole * char + _CELL_PADDING)

    if sum(floors) >= TEXT_WIDTH:
        scale = TEXT_WIDTH / sum(floors)
        return [value * scale for value in floors]

    appetite = [max(w - f, 0.0) for w, f in zip(wants, floors)]
    slack = TEXT_WIDTH - sum(floors)
    share = min(1.0, slack / sum(appetite)) if sum(appetite) else 0.0
    widths = [f + a * share for f, a in zip(floors, appetite)]
    spare = (TEXT_WIDTH - sum(widths)) / ncols
    return [w + spare for w in widths]


def _auto_font(rows: list[list[str]]) -> float:
    """The largest size the widest column can still hold a few words of."""
    ncols = max(len(r) for r in rows)
    for limit, size in [(4, 9.0), (6, 8.5), (8, 8.0)]:
        if ncols <= limit:
            return size
    return 7.5


def csv_table(document, path: Path, caption_text: str,
              font_size: float | None = None,
              max_rows: int | None = None, bold_min_column: bool = False):
    """Insert a CSV as a real, editable Word table.

    A table whose runs have not finished renders as a visible marker rather
    than silently vanishing, so an incomplete draft cannot be mistaken for a
    complete one.
    """
    if not Path(path).exists():
        caption(document, caption_text, above=True)
        para(document, f"[table pending: {Path(path).name} not yet generated]",
             italic=True)
        return None
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return None
    if max_rows and len(rows) > max_rows + 1:
        rows = rows[: max_rows + 1] + [["..."] * len(rows[0])]

    size = font_size if font_size is not None else _auto_font(rows)
    widths = _column_widths(rows, size)

    caption(document, caption_text, above=True)
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _fixed_layout(table)
    _repeat_header(table.rows[0])

    # Numeric columns are right-aligned so the decimal points line up, and are
    # also where the per-row best value is looked for.
    numeric: list[int] = []
    for index in range(len(rows[0])):
        values = [r[index] for r in rows[1:] if index < len(r)]
        if values and all(_is_number(v) for v in values):
            numeric.append(index)

    for row_index, row in enumerate(rows):
        best = None
        if bold_min_column and row_index > 0 and numeric:
            candidates = [(float(row[i]), i) for i in numeric
                          if i < len(row) and _is_number(row[i])]
            best = min(candidates)[1] if candidates else None
        for col_index, value in enumerate(row):
            cell = table.cell(row_index, col_index)
            # Width lives on the cell, not the column: Word reads the first
            # cell of each column and ignores a column-level width.
            cell.width = Inches(widths[col_index])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(1.5)
            paragraph.paragraph_format.space_before = Pt(1.5)
            if col_index in numeric:
                paragraph.alignment = (WD_ALIGN_PARAGRAPH.CENTER if row_index == 0
                                       else WD_ALIGN_PARAGRAPH.RIGHT)
            run = paragraph.add_run(value)
            run.font.size = Pt(size)
            run.font.name = BODY_FONT
            if row_index == 0:
                run.bold = True
                _shade(cell, "E8EEF4")
            elif col_index == best:
                run.bold = True
    return table


def _is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def figure(document, path: Path, caption_text: str, width_inches: float = 6.4):
    if not Path(path).exists():
        para(document, f"[figure missing: {Path(path).name}]", italic=True)
        return None
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Inches(width_inches))
    paragraph.paragraph_format.space_before = Pt(8)
    paragraph.paragraph_format.space_after = Pt(2)
    caption(document, caption_text)
    return paragraph


def code_block(document, text: str):
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.left_indent = Inches(0.25)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.space_before = Pt(2)
    run = paragraph.add_run(text)
    run.font.name = MONO_FONT
    run.font.size = Pt(8.5)
    return paragraph


def algorithm_block(document, title: str, lines: list[str]):
    """A boxed, monospaced algorithm listing."""
    table = document.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    cell = table.cell(0, 0)
    cell.text = ""

    heading = cell.paragraphs[0]
    heading.paragraph_format.space_after = Pt(3)
    run = heading.add_run(title)
    run.bold = True
    run.font.size = Pt(9)

    for line in lines:
        paragraph = cell.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.space_before = Pt(0)
        # Leading spaces are the algorithm's indentation and Word collapses
        # them, so they are re-expanded as non-breaking spaces.
        stripped = line.lstrip(" ")
        indent = len(line) - len(stripped)
        run = paragraph.add_run("\u00a0" * indent + stripped)
        run.font.name = MONO_FONT
        run.font.size = Pt(8.5)
    return table


def word_count(document) -> int:
    """Body words, counting table cells once each."""
    total = sum(len(p.text.split()) for p in document.paragraphs)
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                total += sum(len(p.text.split()) for p in cell.paragraphs)
    return total
