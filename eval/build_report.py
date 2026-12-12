"""Generate the formatted academic Word (.docx) final report from verified benchmark_results.json."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = PROJECT_ROOT / "eval" / "benchmark_results.json"
FIG_DIR = PROJECT_ROOT / "eval" / "figures"
OUTPUT_DOCX = (
    PROJECT_ROOT
    / "Laporan_Projek_Akhir_Pengolahan_Citra_Muhammad_Taufik_41524010012.docx"
)


# ---------------------------------------------------------------------------
# Low-level XML & Styling Helpers (Academic Indonesian A4, 4-3-3-3, TNR 12)
# ---------------------------------------------------------------------------


def _fmt_id(val: float, decimals: int = 2) -> str:
    """Format float with Indonesian comma decimal separator."""
    return f"{val:.{decimals}f}".replace(".", ",")


def _fmt_int_id(val: int) -> str:
    """Format integer with Indonesian dot thousands separator (e.g. 1.000)."""
    return f"{val:,}".replace(",", ".")


def _set_run_font(
    run,
    name: str = "Times New Roman",
    size_pt: float = 12.0,
    bold: bool = False,
    italic: bool = False,
    color: Tuple[int, int, int] = (0, 0, 0),
) -> None:
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(*color)


def _configure_section_margins(section) -> None:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(3.0)
    section.bottom_margin = Cm(3.0)
    section.left_margin = Cm(4.0)
    section.right_margin = Cm(3.0)


def _set_page_number_format(section, fmt: str = "decimal", start: int = 1) -> None:
    sectPr = section._sectPr
    for child in list(sectPr):
        if child.tag == qn("w:pgNumType"):
            sectPr.remove(child)
    pg_num = OxmlElement("w:pgNumType")
    pg_num.set(qn("w:fmt"), fmt)
    pg_num.set(qn("w:start"), str(start))
    sectPr.append(pg_num)


def _add_page_number_footer(section) -> None:
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    r_begin = p.add_run()
    _set_run_font(r_begin, size_pt=11.0)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    r_begin._r.append(fld_begin)

    r_instr = p.add_run()
    _set_run_font(r_instr, size_pt=11.0)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    r_instr._r.append(instr)

    r_sep = p.add_run()
    _set_run_font(r_sep, size_pt=11.0)
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fld_sep)

    r_end = p.add_run()
    _set_run_font(r_end, size_pt=11.0)
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r_end._r.append(fld_end)


def _enable_update_fields_on_open(doc: Document) -> None:
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        upd = OxmlElement("w:updateFields")
        upd.set(qn("w:val"), "true")
        settings.append(upd)


def _add_toc_field(doc: Document) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    r1 = p.add_run()
    _set_run_font(r1, size_pt=11.0)
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    r1._r.append(fld1)

    r2 = p.add_run()
    _set_run_font(r2, size_pt=11.0)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-3" \\h \\z \\u '
    r2._r.append(instr)

    r3 = p.add_run()
    _set_run_font(r3, size_pt=11.0)
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "separate")
    r3._r.append(fld3)

    r_hint = p.add_run(
        "[Klik kanan pada bidang ini di Microsoft Word lalu pilih 'Update Field' untuk memperbarui nomor halaman otomatis.]"
    )
    _set_run_font(r_hint, size_pt=10.5, italic=True, color=(90, 95, 105))

    r4 = p.add_run()
    _set_run_font(r4, size_pt=11.0)
    fld4 = OxmlElement("w:fldChar")
    fld4.set(qn("w:fldCharType"), "end")
    r4._r.append(fld4)


# Inline token parser for **bold**, *italic*, `code`, _{sub}, and ^{sup}
_INLINE_TOKEN_RE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|_\{[^}]+\}|\^\{[^}]+\})")


def add_rich_runs(
    p,
    text: str,
    size_pt: float = 12.0,
    base_bold: bool = False,
    base_italic: bool = False,
    color: Tuple[int, int, int] = (0, 0, 0),
) -> None:
    for token in _INLINE_TOKEN_RE.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            r = p.add_run(token[2:-2])
            _set_run_font(r, size_pt=size_pt, bold=True, italic=base_italic, color=color)
        elif token.startswith("*") and token.endswith("*"):
            r = p.add_run(token[1:-1])
            _set_run_font(r, size_pt=size_pt, bold=base_bold, italic=True, color=color)
        elif token.startswith("`") and token.endswith("`"):
            r = p.add_run(token[1:-1])
            _set_run_font(
                r,
                name="Consolas",
                size_pt=max(9.0, size_pt - 1.5),
                bold=base_bold,
                italic=False,
                color=(25, 35, 50),
            )
        elif token.startswith("_{") and token.endswith("}"):
            r = p.add_run(token[2:-1])
            _set_run_font(r, size_pt=size_pt, bold=base_bold, italic=False, color=color)
            r.font.subscript = True
        elif token.startswith("^{") and token.endswith("}"):
            r = p.add_run(token[2:-1])
            _set_run_font(r, size_pt=size_pt, bold=base_bold, italic=False, color=color)
            r.font.superscript = True
        else:
            r = p.add_run(token)
            _set_run_font(r, size_pt=size_pt, bold=base_bold, italic=base_italic, color=color)


def add_body_p(
    doc: Document,
    text: str,
    indent: bool = True,
    space_after: float = 4.0,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    line_spacing: float = 1.5,
):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    if indent:
        pf.first_line_indent = Cm(1.25)
    add_rich_runs(p, text, size_pt=12.0)
    return p


def add_numbered_item(doc: Document, num_label: str, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.left_indent = Cm(1.0)
    pf.first_line_indent = Cm(-0.6)
    pf.space_before = Pt(0)
    pf.space_after = Pt(3)
    r_num = p.add_run(f"{num_label}\t")
    _set_run_font(r_num, size_pt=12.0)
    add_rich_runs(p, text, size_pt=12.0)
    return p


def add_chapter_heading(doc: Document, bab_num: str, title: str, page_break: bool = True):
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.page_break_before = page_break
    pf.space_before = Pt(0)
    pf.space_after = Pt(14)
    pf.line_spacing = 1.25
    pf.keep_with_next = True
    full = f"{bab_num}\n{title}" if bab_num else title
    r = p.add_run(full)
    _set_run_font(r, size_pt=14.0, bold=True)
    return p


def add_h2(doc: Document, text: str):
    p = doc.add_paragraph(style="Heading 2")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(12)
    pf.space_after = Pt(4)
    pf.line_spacing = 1.25
    pf.keep_with_next = True
    r = p.add_run(text)
    _set_run_font(r, size_pt=12.0, bold=True)
    return p


def add_h3(doc: Document, text: str):
    p = doc.add_paragraph(style="Heading 3")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(8)
    pf.space_after = Pt(3)
    pf.line_spacing = 1.25
    pf.keep_with_next = True
    r = p.add_run(text)
    _set_run_font(r, size_pt=12.0, bold=True)
    return p


# ---------------------------------------------------------------------------
# Native Microsoft Word OMML Equation Builders (<m:oMath>)
# ---------------------------------------------------------------------------

_M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _m_el(tag: str) -> OxmlElement:
    from lxml import etree

    return etree.Element(f"{{{_M_NS}}}{tag}", nsmap={"m": _M_NS, "w": _W_NS})


def _mr(text: str, normal: bool = False, size_half_pt: int = 21) -> OxmlElement:
    """Create an OMML math run (<m:r>) in Cambria Math."""
    from lxml import etree

    r = _m_el("r")
    if normal:
        m_rpr = _m_el("rPr")
        m_rpr.append(_m_el("nor"))
        r.append(m_rpr)
    w_rpr = etree.Element(f"{{{_W_NS}}}rPr")
    rfonts = etree.Element(f"{{{_W_NS}}}rFonts")
    rfonts.set(f"{{{_W_NS}}}ascii", "Cambria Math")
    rfonts.set(f"{{{_W_NS}}}hAnsi", "Cambria Math")
    w_rpr.append(rfonts)
    sz = etree.Element(f"{{{_W_NS}}}sz")
    sz.set(f"{{{_W_NS}}}val", str(size_half_pt))
    w_rpr.append(sz)
    r.append(w_rpr)

    t = _m_el("t")
    t.set(qn("xml:space"), "preserve")
    t.text = text
    r.append(t)
    return r


def _m_wrap(tag: str, items: Sequence[OxmlElement]) -> OxmlElement:
    el = _m_el(tag)
    for it in items:
        el.append(it)
    return el


def _mfrac(num: Sequence[OxmlElement], den: Sequence[OxmlElement]) -> OxmlElement:
    f = _m_el("f")
    f.append(_m_wrap("num", num))
    f.append(_m_wrap("den", den))
    return f


def _msqrt(body: Sequence[OxmlElement]) -> OxmlElement:
    rad = _m_el("rad")
    pr = _m_el("radPr")
    dh = _m_el("degHide")
    dh.set(f"{{{_M_NS}}}val", "1")
    pr.append(dh)
    rad.append(pr)
    rad.append(_m_el("deg"))
    rad.append(_m_wrap("e", body))
    return rad


def _msub(base: Sequence[OxmlElement], sub: Sequence[OxmlElement]) -> OxmlElement:
    el = _m_el("sSub")
    el.append(_m_wrap("e", base))
    el.append(_m_wrap("sub", sub))
    return el


def _msup(base: Sequence[OxmlElement], sup: Sequence[OxmlElement]) -> OxmlElement:
    el = _m_el("sSup")
    el.append(_m_wrap("e", base))
    el.append(_m_wrap("sup", sup))
    return el


def _msubsup(
    base: Sequence[OxmlElement], sub: Sequence[OxmlElement], sup: Sequence[OxmlElement]
) -> OxmlElement:
    el = _m_el("sSubSup")
    el.append(_m_wrap("e", base))
    el.append(_m_wrap("sub", sub))
    el.append(_m_wrap("sup", sup))
    return el


def _mdel(body: Sequence[OxmlElement], beg: str = "(", end: str = ")") -> OxmlElement:
    d = _m_el("d")
    pr = _m_el("dPr")
    bc = _m_el("begChr")
    bc.set(f"{{{_M_NS}}}val", beg)
    ec = _m_el("endChr")
    ec.set(f"{{{_M_NS}}}val", end)
    pr.append(bc)
    pr.append(ec)
    d.append(pr)
    d.append(_m_wrap("e", body))
    return d


def _msum(sub: Sequence[OxmlElement], body: Sequence[OxmlElement]) -> OxmlElement:
    nary = _m_el("nary")
    pr = _m_el("naryPr")
    ch = _m_el("chr")
    ch.set(f"{{{_M_NS}}}val", "∑")
    ll = _m_el("limLoc")
    ll.set(f"{{{_M_NS}}}val", "undOvr")
    sh = _m_el("supHide")
    sh.set(f"{{{_M_NS}}}val", "1")
    pr.append(ch)
    pr.append(ll)
    pr.append(sh)
    nary.append(pr)
    nary.append(_m_wrap("sub", sub))
    nary.append(_m_el("sup"))
    nary.append(_m_wrap("e", body))
    return nary


def add_omml_equation(
    doc: Document, omath_lines: Sequence[Sequence[OxmlElement]], eq_num: str
):
    """Insert one or more native Word OMML (<m:oMath>) lines with right-aligned equation number."""
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
        )
    )

    widths = [Cm(12.8), Cm(1.2)]
    row = tbl.rows[0]
    for cell, w in zip(row.cells, widths):
        cell.width = w
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    for idx, elements in enumerate(omath_lines):
        p_f = row.cells[0].paragraphs[0] if idx == 0 else row.cells[0].add_paragraph()
        p_f.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_f.paragraph_format.space_before = Pt(3)
        p_f.paragraph_format.space_after = Pt(3)
        p_f.paragraph_format.line_spacing = 1.15
        omath = _m_wrap("oMath", elements)
        p_f._p.append(omath)

    p_n = row.cells[1].paragraphs[0]
    p_n.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_n.paragraph_format.space_before = Pt(3)
    p_n.paragraph_format.space_after = Pt(3)
    r_n = p_n.add_run(f"({eq_num})")
    _set_run_font(r_n, size_pt=11.0)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(2)


def add_pseudocode_block(doc: Document, title: str, lines: Sequence[str]):
    """Clean monospace pseudocode box with light left border and subtle gray shading."""
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.rows[0].cells[0]
    cell.width = Cm(14.0)

    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>'))
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="4" w:color="CBD5E1"/>'
            '<w:bottom w:val="single" w:sz="4" w:color="CBD5E1"/>'
            '<w:left w:val="single" w:sz="16" w:color="475569"/>'
            '<w:right w:val="single" w:sz="4" w:color="CBD5E1"/>'
            "</w:tcBorders>"
        )
    )
    tcPr.append(
        parse_xml(
            f'<w:tcMar {nsdecls("w")}>'
            '<w:top w:w="100" w:type="dxa"/><w:bottom w:w="100" w:type="dxa"/>'
            '<w:left w:w="160" w:type="dxa"/><w:right w:w="140" w:type="dxa"/>'
            "</w:tcMar>"
        )
    )

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(4)
    p0.paragraph_format.line_spacing = 1.15
    rt = p0.add_run(title)
    _set_run_font(rt, name="Consolas", size_pt=9.5, bold=True, color=(15, 23, 42))

    p_code = cell.add_paragraph()
    p_code.paragraph_format.space_before = Pt(0)
    p_code.paragraph_format.space_after = Pt(0)
    p_code.paragraph_format.line_spacing = 1.15
    rc = p_code.add_run("\n".join(lines))
    _set_run_font(rc, name="Consolas", size_pt=9.0, color=(30, 41, 59))

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_academic_table(
    doc: Document,
    caption_num: str,
    caption_title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths_cm: Optional[Sequence[float]] = None,
    right_align_cols: Sequence[int] = (),
    table_registry: Optional[List[Tuple[str, str]]] = None,
):
    """Academic booktabs-style table (caption above, clean horizontal rules, subtle gray header)."""
    if table_registry is not None:
        table_registry.append((caption_num, caption_title))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_cap.paragraph_format.space_before = Pt(8)
    p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.line_spacing = 1.2
    p_cap.paragraph_format.keep_with_next = True
    r_num = p_cap.add_run(f"{caption_num} ")
    _set_run_font(r_num, size_pt=10.5, bold=True)
    add_rich_runs(p_cap, caption_title, size_pt=10.5)

    n_cols = len(headers)
    tbl = doc.add_table(rows=1, cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    tblPr = tbl._tbl.tblPr
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="12" w:color="1F2937"/>'
            '<w:bottom w:val="single" w:sz="12" w:color="1F2937"/>'
            '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            '<w:insideH w:val="single" w:sz="4" w:color="D1D5DB"/>'
            "</w:tblBorders>"
        )
    )

    if col_widths_cm is None:
        col_widths_cm = [14.0 / n_cols] * n_cols

    # Header row
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))

    for c_idx, (cell, text, w_cm) in enumerate(zip(hdr_row.cells, headers, col_widths_cm)):
        cell.width = Cm(w_cm)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F1F5F9"/>'))
        tcPr.append(
            parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                '<w:bottom w:val="single" w:sz="8" w:color="374151"/>'
                "</w:tcBorders>"
            )
        )
        tcPr.append(
            parse_xml(
                f'<w:tcMar {nsdecls("w")}>'
                '<w:top w:w="70" w:type="dxa"/><w:bottom w:w="70" w:type="dxa"/>'
                '<w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/>'
                "</w:tcMar>"
            )
        )
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if c_idx in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(str(text))
        _set_run_font(r, size_pt=9.5, bold=True)

    # Data rows
    for r_data in rows:
        row = tbl.add_row()
        r_trPr = row._tr.get_or_add_trPr()
        r_trPr.append(OxmlElement("w:cantSplit"))
        for c_idx, (cell, val, w_cm) in enumerate(zip(row.cells, r_data, col_widths_cm)):
            cell.width = Cm(w_cm)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            tcPr = cell._tc.get_or_add_tcPr()
            tcPr.append(
                parse_xml(
                    f'<w:tcMar {nsdecls("w")}>'
                    '<w:top w:w="55" w:type="dxa"/><w:bottom w:w="55" w:type="dxa"/>'
                    '<w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/>'
                    "</w:tcMar>"
                )
            )
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if c_idx in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            add_rich_runs(p, str(val), size_pt=9.5)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(6)


def add_figure(
    doc: Document,
    image_path: Path,
    caption_num: str,
    caption_title: str,
    width_cm: float = 13.5,
    figure_registry: Optional[List[Tuple[str, str]]] = None,
):
    """Centered academic figure with caption below and keep_with_next anti-orphan guard."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")
    if figure_registry is not None:
        figure_registry.append((caption_num, caption_title))

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(image_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    p_cap.paragraph_format.line_spacing = 1.2
    r_num = p_cap.add_run(f"{caption_num} ")
    _set_run_font(r_num, size_pt=10.5, bold=True)
    add_rich_runs(p_cap, caption_title, size_pt=10.5)


# ---------------------------------------------------------------------------
# Report Content Builder (Compact Practical Academic Style — Anti-AI-Slop)
# ---------------------------------------------------------------------------


def build_report(results: Dict, output_path: Path = OUTPUT_DOCX) -> Path:
    doc = Document()
    _enable_update_fields_on_open(doc)

    # Configure base Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = RGBColor(0, 0, 0)

    # Pre-declare registries so Daftar Tabel & Daftar Gambar can be populated cleanly in two passes
    # or placed after collecting titles (we generate exact lists from known captions below)
    sm = results["smoke"]
    cd_jpg = results["copydays_jpeg_only"]
    cd_all = results["copydays_jpeg_crop"]
    tid = results["tid2013"]
    cb = results["custom_burst"]

    # Helper to lookup TID2013 distortion rows cleanly
    tid_by_name = {row["Jenis Distorsi"]: row for row in tid["per_distortion"]}

    # =========================================================================
    # SECTION 1 — HALAMAN SAMPUL (TANPA NOMOR HALAMAN)
    # =========================================================================
    sec_cover = doc.sections[0]
    _configure_section_margins(sec_cover)
    sec_cover.different_first_page_header_footer = True

    def cover_line(text: str, size: float = 12.0, bold: bool = False, after: float = 4.0, before: float = 0.0):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.line_spacing = 1.35
        r = p.add_run(text)
        _set_run_font(r, size_pt=size, bold=bold)
        return p

    cover_line("LAPORAN PROJEK AKHIR", size=14, bold=True, after=2)
    cover_line("MATA KULIAH PENGOLAHAN CITRA", size=13, bold=True, after=26)

    cover_line(
        "PERANCANGAN DAN IMPLEMENTASI SISTEM DETEKSI FOTO SERUPA\n"
        "DAN PEMILIHAN KUALITAS CITRA TERBAIK MENGGUNAKAN\n"
        "METODE PENGOLAHAN CITRA DIGITAL KLASIK",
        size=14,
        bold=True,
        after=36,
    )

    # Clean framed space for official university logo (no fake drawn logo)
    logo_tbl = doc.add_table(rows=1, cols=1)
    logo_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    logo_tbl.autofit = False
    lcell = logo_tbl.rows[0].cells[0]
    lcell.width = Cm(4.2)
    lcell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    lcell._tc.get_or_add_tcPr().append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:top w:val="dashed" w:sz="4" w:color="9CA3AF"/>'
            '<w:bottom w:val="dashed" w:sz="4" w:color="9CA3AF"/>'
            '<w:left w:val="dashed" w:sz="4" w:color="9CA3AF"/>'
            '<w:right w:val="dashed" w:sz="4" w:color="9CA3AF"/>'
            "</w:tcBorders>"
        )
    )
    lp = lcell.paragraphs[0]
    lp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    lp.paragraph_format.space_before = Pt(34)
    lp.paragraph_format.space_after = Pt(34)
    lr = lp.add_run("[Logo Resmi\nUniversitas Mercu Buana]")
    _set_run_font(lr, size_pt=9.5, italic=True, color=(120, 125, 135))

    cover_line("Disusun oleh:", size=12, bold=False, before=36, after=6)
    cover_line("Muhammad Taufik", size=12, bold=True, after=2)
    cover_line("NIM: 41524010012", size=12, bold=False, after=26)

    cover_line("Dosen Pengampu:", size=12, bold=False, after=4)
    cover_line("Dr. Ir. Hadi Santoso, S.Kom., M.Kom.", size=12, bold=True, after=48)

    cover_line("PROGRAM STUDI TEKNIK INFORMATIKA", size=13, bold=True, after=2)
    cover_line("FAKULTAS ILMU KOMPUTER", size=13, bold=True, after=2)
    cover_line("UNIVERSITAS MERCU BUANA", size=13, bold=True, after=2)
    cover_line("SEMESTER GASAL 2026/2027", size=12, bold=True, after=0)

    # =========================================================================
    # SECTION 2 — HALAMAN AWAL (ANGKA ROMAWI: i, ii, iii, iv)
    # =========================================================================
    sec_front = doc.add_section(WD_SECTION.NEW_PAGE)
    _configure_section_margins(sec_front)
    sec_front.different_first_page_header_footer = False
    _set_page_number_format(sec_front, fmt="lowerRoman", start=1)
    _add_page_number_footer(sec_front)

    # --- ABSTRAK ---
    add_chapter_heading(doc, "", "ABSTRAK", page_break=False)

    add_body_p(
        doc,
        "Pengambilan foto berulang kali pada satu momen sering menghasilkan banyak berkas gambar yang nyaris sama, "
        "baik akibat mode *burst*, pergeseran kamera ringan, maupun kompresi ulang dari aplikasi perpesanan. "
        "Penyaringan foto secara manual membutuhkan waktu lama dan rentan salah pilih terhadap foto yang sedikit kabur. "
        "Projek akhir ini merancang dan mengimplementasikan aplikasi lokal untuk mengelompokkan foto serupa sekaligus "
        "memilih satu foto dengan kualitas teknis terbaik sepenuhnya berbasis pengolahan citra digital klasik tanpa pelatihan "
        "model *deep learning*.",
        line_spacing=1.25,
    )
    add_body_p(
        doc,
        "Deteksi kemiripan bekerja dalam dua tahap: saringan cepat menggunakan hash *SHA-256*, *perceptual hash* berbasis "
        "transformasi DCT dua dimensi (*2D-DCT*), dan histogram warna HSV dengan stabilisasi *hue* pada piksel akromatik, "
        "dilanjutkan verifikasi struktural *SSIM* serta pencocokan fitur lokal *ORB* dengan uji rasio Lowe dan *RANSAC homography*. "
        "Pengelompokan memakai *agglomerative clustering* (*average* dan *complete linkage*) untuk mencegah efek rantai (*chaining*). "
        "Kualitas setiap foto dinilai tanpa referensi (*No-Reference Image Quality Assessment* / NR-IQA) pada skala 0–100 dari "
        "lima pilar: ketajaman berbasis blok 6×6 (*Tenengrad*, *structure tensor*, *Laplacian*) yang tahan efek *bokeh* dan derau, "
        "keseimbangan pencahayaan histogram, estimasi derau *MAD-Immerkaer* berbasis blok homogen, kontras serta entropi Shannon, "
        "dan resolusi asli beserta deteksi *blockiness* JPEG 8×8.",
        line_spacing=1.25,
    )
    add_body_p(
        doc,
        f"Pengujian dilakukan pada empat sumber data: *Smoke Benchmark* ({sm['n_photos']} foto), *INRIA Copydays* "
        f"(25 grup, {cd_all['n_photos']} foto), *TID2013* ({_fmt_int_id(tid['n_images'])} citra dari {tid['n_references']} referensi pada 8 distorsi inti), "
        f"dan studi kasus {cb['n_valid']} foto *burst* kamera *smartphone*. Pada *INRIA Copydays*, klastering mencapai *Pairwise F1* "
        f"dan *B-Cubed F1* sebesar {_fmt_id(cd_all['pairwise_f1'], 4)} ({cd_all['exact_groups']} grup tepat) stabil pada ambang 0,50–0,85, "
        f"dengan akurasi pemilihan citra asli *Top-1* sebesar {_fmt_id(cd_jpg['e2e_top1_accuracy']*100, 1)}% pada variasi kompresi JPEG "
        f"dan {_fmt_id(cd_all['e2e_top1_accuracy']*100, 1)}% saat variasi potongan tepi (*crop* 10–30%) disertakan. Pada *TID2013*, "
        f"korelasi peringkat *within-scene SRCC* mencapai {_fmt_id(tid_by_name['JPEG compression']['Mean Within-Scene SRCC'], 3)} "
        f"untuk kompresi JPEG, {_fmt_id(tid_by_name['Additive Gaussian noise']['Mean Within-Scene SRCC'], 3)} untuk derau Gaussian, "
        f"dan {_fmt_id(tid_by_name['Gaussian blur']['Mean Within-Scene SRCC'], 3)} untuk kabur Gaussian. Pada {cb['n_valid']} foto "
        f"*smartphone*, sistem memproses dalam {_fmt_id(cb['elapsed_seconds'], 1)} detik, membentuk {cb['similar_groups_count']} grup *burst* "
        f"dan {cb['unique_count']} foto tunggal dengan potensi penghematan ruang sebesar {_fmt_id(cb['saved_mb'], 1)} MB "
        f"({_fmt_id(cb['saved_pct'], 1)}%) secara *lossless*.",
        line_spacing=1.25,
    )

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_kw.paragraph_format.space_before = Pt(8)
    p_kw.paragraph_format.space_after = Pt(0)
    p_kw.paragraph_format.line_spacing = 1.25
    add_rich_runs(
        p_kw,
        "**Kata Kunci**: deteksi foto serupa, *perceptual hash*, *ORB-RANSAC*, *agglomerative clustering*, "
        "penilaian kualitas citra tanpa referensi, pengolahan citra klasik.",
        size_pt=11.5,
    )

    # --- DAFTAR ISI ---
    add_chapter_heading(doc, "", "DAFTAR ISI", page_break=True)
    _add_toc_field(doc)

    # Placeholders for Daftar Tabel & Daftar Gambar (we fill them right after generating the body!)
    add_chapter_heading(doc, "", "DAFTAR TABEL", page_break=True)
    daftar_tabel_anchor = doc.add_paragraph()
    daftar_tabel_anchor.paragraph_format.space_after = Pt(0)

    add_chapter_heading(doc, "", "DAFTAR GAMBAR", page_break=True)
    daftar_gambar_anchor = doc.add_paragraph()
    daftar_gambar_anchor.paragraph_format.space_after = Pt(0)

    table_registry: List[Tuple[str, str]] = []
    figure_registry: List[Tuple[str, str]] = []

    # =========================================================================
    # SECTION 3 — ISI LAPORAN (ANGKA ARAB: 1, 2, 3, ...)
    # =========================================================================
    sec_body = doc.add_section(WD_SECTION.NEW_PAGE)
    _configure_section_margins(sec_body)
    sec_body.different_first_page_header_footer = False
    _set_page_number_format(sec_body, fmt="decimal", start=1)
    _add_page_number_footer(sec_body)

    # -------------------------------------------------------------------------
    # BAB I — PENDAHULUAN
    # -------------------------------------------------------------------------
    add_chapter_heading(doc, "BAB I", "PENDAHULUAN", page_break=False)

    add_h2(doc, "1.1 Latar Belakang")
    add_body_p(
        doc,
        "Kebiasaan memotret satu subjek berulang kali untuk menghindari hasil yang kabur atau pencahayaan kurang pas "
        "sering menyisakan puluhan berkas foto yang hampir identik dalam satu folder. Situasi serupa juga muncul ketika "
        "foto yang sama tersimpan kembali setelah mengalami kompresi ulang dan pengecilan resolusi lewat aplikasi perpesanan. "
        "Jika dibiarkan, foto duplikat dan jepretan beruntun (*burst*) membebani penyimpanan serta menyulitkan pemilihan "
        "foto yang benar-benar paling tajam saat hendak dicetak atau dibagikan.",
    )
    add_body_p(
        doc,
        "Pembandingan manual satu per satu pada layar kecil mudah keliru, terutama ketika perbedaan ketajaman, derau (*noise*), "
        "atau artefak kompresi JPEG hanya terlihat jelas saat diperbesar. Di sisi lain, solusi berbasis *deep learning* seperti "
        "*vision embeddings* atau model estetika saraf membutuhkan bobot model berukuran besar, komputasi berat, dan bekerja "
        "seperti kotak hitam sehingga alasan pemilihan satu foto sulit ditelusuri secara matematis.",
    )
    add_body_p(
        doc,
        "Permasalahan deteksi *near-duplicate* hingga *burst* ringan serta penilaian kualitas teknis citra sejatinya dapat "
        "diselesaikan secara transparan menggunakan metode pengolahan citra digital klasik. Kombinasi domain frekuensi (*2D-DCT*), "
        "statistik histogram warna dan luminansi, pencocokan fitur lokal (*ORB* dan *RANSAC*), *agglomerative clustering*, "
        "serta metrik gradien spasial memungkinkan sistem berjalan lokal tanpa pelatihan model, ringan pada CPU biasa, "
        "dan dapat diaudit setiap parameternya.",
    )

    add_h2(doc, "1.2 Rumusan Masalah")
    add_body_p(doc, "Berdasarkan uraian latar belakang di atas, rumusan masalah pada projek akhir ini adalah:", indent=False)
    add_numbered_item(
        doc,
        "1.",
        "Bagaimana mengelompokkan foto *near-duplicate* (kompresi ulang, ubah ukuran, beda kecerahan) sekaligus foto *burst* "
        "dengan pergeseran sudut atau potongan ringan menggunakan fitur pengolahan citra klasik tanpa mengalami *chaining effect*?",
    )
    add_numbered_item(
        doc,
        "2.",
        "Bagaimana merancang penilaian kualitas citra tanpa referensi (*NR-IQA*) yang mampu memilih foto terbaik secara objektif "
        "tanpa terkecoh oleh derau frekuensi tinggi, latar *bokeh*, maupun artefak blok JPEG 8×8?",
    )
    add_numbered_item(
        doc,
        "3.",
        "Bagaimana menyajikan hasil pengelompokan, inspeksi teknis citra, dan ekspor berkas asli secara aman (*non-destructive*) "
        "dalam antarmuka web lokal yang mudah digunakan?",
    )

    add_h2(doc, "1.3 Batasan Masalah")
    add_body_p(doc, "Agar perancangan dan pengujian terukur, ruang lingkup sistem dibatasi sebagai berikut:", indent=False)
    add_numbered_item(
        doc,
        "1.",
        "Jenis kemiripan yang ditargetkan adalah *Level 1* (duplikat identik, kompresi ulang, perubahan resolusi, pergeseran "
        "pencahayaan) dan *Level 2* (foto *burst* dari momen yang sama dengan geseran sudut, rotasi kecil, atau *crop* ringan hingga 30%). "
        "Foto dari sudut pengambilan yang sangat berbeda atau kemiripan semantik lintas lokasi berada di luar cakupan.",
    )
    add_numbered_item(
        doc,
        "2.",
        "Target citra adalah foto umum campuran berformat `JPG/JPEG`, `PNG`, `WEBP`, dan `BMP` untuk skala 5–200 foto per sesi. "
        "Penilaian kualitas berfokus pada sifat teknis citra universal tanpa modul deteksi wajah atau ekspresi manusia.",
    )
    add_numbered_item(
        doc,
        "3.",
        "Sistem bersifat *non-destructive*: berkas sumber asli tidak pernah dihapus atau dimodifikasi; foto terpilih disalin "
        "utuh bit-per-bit ke arsip ZIP atau folder keluaran lokal.",
    )

    add_h2(doc, "1.4 Tujuan")
    add_body_p(
        doc,
        "Projek akhir ini bertujuan membangun aplikasi kurasi foto berbasis Python (OpenCV, NumPy, SciPy, scikit-image, FastAPI) "
        "yang dapat mendeteksi grup foto serupa, menentukan foto dengan kualitas teknis tertinggi secara terukur, menyediakan "
        "visualisasi diagnostik pengolahan citra pada mode lanjutan, serta memvalidasi kinerjanya secara kuantitatif pada "
        "dataset publik *INRIA Copydays*, *TID2013*, dan foto *burst* kamera *smartphone*.",
    )

    add_h2(doc, "1.5 Manfaat")
    add_body_p(
        doc,
        "Secara praktis, aplikasi ini membantu pengguna menyaring tumpukan foto *burst* dan duplikat lebih cepat tanpa khawatir "
        "kehilangan berkas asli. Secara akademis, projek ini mendemonstrasikan integrasi langsung materi kuliah Pengolahan Citra "
        "(histogram, konvolusi, domain frekuensi, deteksi tepi, fitur lokal, dan kompresi) ke dalam sistem teruji dengan "
        "validasi terhadap penilaian persepsi manusia.",
    )

    # -------------------------------------------------------------------------
    # BAB II — LANDASAN TEORI (RINGKAS & PADAT — GAYA LAPORAN PRAKTIKUM PADAT)
    # -------------------------------------------------------------------------
    add_chapter_heading(doc, "BAB II", "LANDASAN TEORI", page_break=True)

    add_h2(doc, "2.1 Representasi Citra, Orientasi EXIF, dan Ruang Warna HSV")
    add_body_p(
        doc,
        "Citra digital berwarna umumnya direpresentasikan sebagai matriks tiga kanal RGB dengan nilai intensitas 0–255 per piksel "
        "(Gonzalez & Woods, 2018). Untuk analisis luminansi, citra dikonversi ke citra keabuan (*grayscale*) sehingga operasi "
        "gradien, frekuensi, dan histogram menjadi lebih efisien. Pada foto kamera *smartphone*, orientasi potret sering disimpan "
        "dalam metadata *EXIF Orientation* (tag 274) tanpa memutar piksel fisiknya, sehingga transposisi EXIF wajib dilakukan "
        "sebelum ekstraksi fitur agar dua foto berorientasi sama tidak terbaca miring 90 derajat.",
    )
    add_body_p(
        doc,
        "Untuk membandingkan distribusi warna antar foto yang mengalami perubahan kecerahan ringan, ruang warna *Hue-Saturation-Value* "
        "(HSV) memisahkan informasi kromatik (*H* dan *S*) dari intensitas cahaya (*V*). Kemiripan dua histogram ternormalisasi "
        "*H*_{1} dan *H*_{2} dihitung memakai jarak Bhattacharyya yang nilainya berada tepat pada selang [0, 1]:",
    )
    add_omml_equation(
        doc,
        [
            [
                _msub([_mr("d")], [_mr("B")]),
                _mdel([_msub([_mr("H")], [_mr("1")]), _mr(", "), _msub([_mr("H")], [_mr("2")])]),
                _mr(" = "),
                _msqrt(
                    [
                        _mr("1 − "),
                        _msum(
                            [_mr("i")],
                            [
                                _msqrt(
                                    [
                                        _msub([_mr("H")], [_mr("1")]),
                                        _mdel([_mr("i")]),
                                        _mr(" · "),
                                        _msub([_mr("H")], [_mr("2")]),
                                        _mdel([_mr("i")]),
                                    ]
                                )
                            ],
                        ),
                    ]
                ),
                _mr(" ,   "),
                _msub([_mr("S")], [_mr("HSV", normal=True)]),
                _mr(" = 1 − "),
                _msub([_mr("d")], [_mr("B")]),
                _mdel([_msub([_mr("H")], [_mr("1")]), _mr(", "), _msub([_mr("H")], [_mr("2")])]),
            ]
        ],
        "2.1",
    )

    add_h2(doc, "2.2 Transformasi DCT-2D dan Perceptual Hash (pHash)")
    add_body_p(
        doc,
        "Berbeda dari hash kriptografis seperti *SHA-256* yang berubah total akibat perbedaan satu bit, *perceptual hash* (pHash) "
        "menghasilkan sidik jari biner 64-bit yang tetap dekat meski citra dikompresi ulang atau diubah ukurannya (Zauner, 2010). "
        "Citra keabuan diperkecil menjadi 32×32 piksel lalu ditransformasikan dengan *Discrete Cosine Transform* dua dimensi (2D-DCT). "
        "Energi struktur utama citra terkonsentrasi pada blok frekuensi rendah 8×8 di sudut kiri atas. Koefisien DC pada indeks (0,0) "
        "mewakili rata-rata kecerahan global sehingga diabaikan; 63 koefisien AC sisanya dibandingkan terhadap nilai median untuk "
        "membentuk bit biner pHash. Kemiripan dua pHash dihitung dari jarak Hamming ternormalisasi:",
    )
    add_omml_equation(
        doc,
        [
            [
                _msub([_mr("S")], [_mr("pHash", normal=True)]),
                _mdel([_mr("a"), _mr(", "), _mr("b")]),
                _mr(" = 1 − "),
                _mfrac(
                    [
                        _mr("Hamming", normal=True),
                        _mdel(
                            [
                                _msub([_mr("a")], [_mr("AC", normal=True)]),
                                _mr(", "),
                                _msub([_mr("b")], [_mr("AC", normal=True)]),
                            ]
                        ),
                    ],
                    [_mr("63")],
                ),
            ]
        ],
        "2.2",
    )

    add_h2(doc, "2.3 Structural Similarity Index (SSIM)")
    add_body_p(
        doc,
        "Wang et al. (2004) merumuskan *Structural Similarity Index* (SSIM) untuk membandingkan dua citra berdasarkan "
        "tiga komponen lokal: luminansi (μ), kontras (σ), dan korelasi struktur (σ_{xy}). Pada pembandingan *near-duplicate* "
        "atau foto *burst* yang mengalami kabur berat (ketika titik sudut fitur lokal menghilang), SSIM tetap menangkap kemiripan "
        "struktur makro citra:",
    )
    add_omml_equation(
        doc,
        [
            [
                _mr("SSIM", normal=True),
                _mdel([_mr("x"), _mr(", "), _mr("y")]),
                _mr(" = "),
                _mfrac(
                    [
                        _mdel([_mr("2"), _msub([_mr("μ")], [_mr("x")]), _msub([_mr("μ")], [_mr("y")]), _mr(" + "), _msub([_mr("C")], [_mr("1")])]),
                        _mdel([_mr("2"), _msub([_mr("σ")], [_mr("xy")]), _mr(" + "), _msub([_mr("C")], [_mr("2")])]),
                    ],
                    [
                        _mdel([_msubsup([_mr("μ")], [_mr("x")], [_mr("2")]), _mr(" + "), _msubsup([_mr("μ")], [_mr("y")], [_mr("2")]), _mr(" + "), _msub([_mr("C")], [_mr("1")])]),
                        _mdel([_msubsup([_mr("σ")], [_mr("x")], [_mr("2")]), _mr(" + "), _msubsup([_mr("σ")], [_mr("y")], [_mr("2")]), _mr(" + "), _msub([_mr("C")], [_mr("2")])]),
                    ],
                ),
            ]
        ],
        "2.3",
    )

    add_h2(doc, "2.4 Ekstraksi Fitur ORB dan Validasi Geometri RANSAC")
    add_body_p(
        doc,
        "Ketika kamera sedikit bergeser, miring, atau citra terpotong (*crop*) 10–30%, pembandingan berbasis piksel sejajar "
        "seperti pHash dan SSIM menurun drastis. Untuk menangani perubahan geometri tersebut digunakan detektor *Oriented FAST "
        "and Rotated BRIEF* (ORB) yang cepat, bebas paten, dan tahan rotasi (Rublee et al., 2011). Deskriptor biner ORB "
        "dicocokkan memakai jarak Hamming dengan uji rasio Lowe (*d*_{1} < 0,78 · *d*_{2}), lalu pasangan kandidat diverifikasi secara "
        "geometris dengan estimasi matriks *homography* 3×3 menggunakan *Random Sample Consensus* (RANSAC) guna membuang "
        "kecocokan acak (*outliers*) (Fischler & Bolles, 1981).",
    )

    add_h2(doc, "2.5 Agglomerative Clustering Anti-Chaining")
    add_body_p(
        doc,
        "Pengelompokan berbasis komponen terhubung (*single-linkage*) rawan mengalami *chaining effect*: jika foto A mirip B "
        "dan B mirip C, ketiganya digabung walau A dan C berasal dari momen berbeda. *Agglomerative hierarchical clustering* "
        "dengan kriteria *average linkage* (UPGMA) atau *complete linkage* mengatasi masalah ini dengan mensyaratkan rata-rata "
        "atau jarak maksimum antar seluruh anggota dua klaster tetap berada di bawah ambang jarak *t* = 1 − τ sebelum digabung.",
    )

    add_h2(doc, "2.6 Penilaian Kualitas Citra Tanpa Referensi (NR-IQA)")
    add_body_p(
        doc,
        "Pada kurasi foto nyata tidak tersedia citra referensi ideal, sehingga metrik referensi penuh seperti PSNR tidak dapat "
        "diterapkan. Kualitas teknis dinilai langsung dari sifat statistik citra tunggal (*No-Reference IQA*) melalui lima konsep "
        "utama pengolahan citra: (a) gradien Sobel (*Tenengrad*), nilai eigen minor *structure tensor* 2×2 (Harris & Stephens, 1988) "
        "untuk menangkap kabur gerak satu arah (*1D motion blur*), serta variansi *Laplacian* untuk ketajaman; (b) distribusi "
        "histogram luminansi dan rasio piksel terpotong (*clipping*) pada ujung gelap/terang untuk eksposur; (c) operator konvolusi "
        "3×3 Immerkaer (1996) untuk estimasi simpangan baku derau Gaussian; (d) kontras RMS, rentang persentil P95–P5, dan entropi "
        "Shannon (1948) untuk kekayaan informasi tonal; serta (e) rasio diskontinuitas batas blok 8×8 terhadap piksel interior "
        "untuk mendeteksi artefak kompresi JPEG (Wang, Sheikh, & Bovik, 2002).",
    )

    # -------------------------------------------------------------------------
    # BAB III — METODOLOGI DAN PERANCANGAN SISTEM
    # -------------------------------------------------------------------------
    add_chapter_heading(doc, "BAB III", "METODOLOGI DAN PERANCANGAN SISTEM", page_break=True)

    add_h2(doc, "3.1 Arsitektur Umum Sistem")
    add_body_p(
        doc,
        "Sistem dirancang secara modular dengan memisahkan mesin pengolahan citra (`core/`), antarmuka web lokal (`web/`), "
        "dan modul evaluasi eksperimen (`eval/`). Pemisahan ini memastikan pengujian pada *notebook* dan aplikasi web "
        "menjalankan logika algoritma yang sama persis. Agar penggunaan memori tetap rendah hingga 200 foto beresolusi tinggi, "
        "citra diekstrak satu per satu secara *streaming*: hanya *thumbnail* (maksimal 480 piksel) dan vektor fitur ringkas "
        "yang disimpan di memori, sedangkan citra penuh dimuat ulang hanya ketika pengguna membuka inspeksi atau ekspor. "
        "Alur menyeluruh pipeline diperlihatkan pada Gambar 3.1.",
    )
    add_figure(
        doc,
        FIG_DIR / "arch_pipeline.png",
        "Gambar 3.1",
        "Arsitektur pipeline pengolahan citra klasik untuk deteksi foto serupa dan pemilihan kualitas terbaik.",
        width_cm=13.8,
        figure_registry=figure_registry,
    )

    add_h2(doc, "3.2 Prapemrosesan Citra dan Normalisasi EXIF")
    add_body_p(
        doc,
        "Setiap berkas masukan diperiksa ekstensinya (`JPG/JPEG`, `PNG`, `WEBP`, `BMP`) dan dihitung hash *SHA-256* langsung "
        "dari byte asli. Pembacaan gambar menggunakan Pillow dengan `ImageOps.exif_transpose` sehingga rotasi EXIF otomatis "
        "dinormalisasi sebelum konversi ke larik BGR OpenCV. Berkas yang rusak, korup, berukuran kurang dari 8×8 piksel, "
        "atau berformat tidak didukung dilewati tanpa menghentikan proses dan dicatat pada daftar peringatan.",
    )

    add_h2(doc, "3.3 Pipeline Deteksi Kemiripan 2-Tahap dan Adaptive Fusion")
    add_body_p(
        doc,
        "Untuk menyeimbangkan kecepatan pada skala 5–200 foto sekaligus akurasi pada kasus *near-duplicate* dan *burst* bergeser, "
        "perbandingan antar pasangan citra menggunakan penyaringan bertingkat. Pada tahap awal, pasangan dengan hash *SHA-256* "
        "identik langsung diberi skor 1,00. Pasangan lain dihitung *S*_{pHash} (Persamaan 2.2) dan *S*_{HSV} yang menggabungkan "
        "histogram global 2D H–S (bobot 0,55, tahan perubahan eksposur) dengan histogram grid spasial 2×2 HSV (bobot 0,45). "
        "Sebelum perhitungan histogram, piksel akromatik ber-saturasi rendah (*S* < 20) distabilkan nilai *Hue*-nya ke nol "
        "agar derau kroma kompresi JPEG pada foto keabuan atau aspal tidak merusak skor warna.",
    )
    add_body_p(
        doc,
        "Pasangan lolos ke Tahap 2 melalui gerbang OR (*S*_{pHash} ≥ *gate*_{pHash} atau *S*_{HSV} ≥ *gate*_{HSV}), sehingga foto yang "
        "berubah kecerahan drastis tetap terjaring lewat pHash, sedangkan foto *crop* 10–30% tetap terjaring lewat histogram warna. "
        "Pada Tahap 2 dihitung *SSIM* (pada citra keabuan 256×256) dan *ORB + RANSAC* (600 *keypoints*, sisi maks 640 piksel, "
        "uji rasio 0,78, ambang reproyeksi 5 piksel). Matriks *homography* divalidasi secara geometris dengan menolak determinan "
        "afine di luar [0,15; 6,5], distorsi perspektif ekstrem, dan sebaran spasial *inlier* kurang dari 12 piksel (mencegah "
        "kecocokan palsu dari *watermark* kamera). Skor ORB dihitung jika jumlah *inlier* minimal 10:",
    )
    def _mr19(text: str, normal: bool = False) -> OxmlElement:
        return _mr(text, normal=normal, size_half_pt=19)

    add_omml_equation(
        doc,
        [
            [
                _msub([_mr19("S")], [_mr19("ORB", normal=True)]),
                _mr19(" = 0,60"),
                _mdel(
                    [
                        _mr19("1 − "),
                        _msup(
                            [_mr19("e")],
                            [
                                _mr19("−"),
                                _mfrac(
                                    [_msub([_mr19("n")], [_mr19("in", normal=True)]), _mr19(" − 8")],
                                    [_mr19("20")],
                                ),
                            ],
                        ),
                    ]
                ),
                _mr19(" + 0,25 "),
                _mr19("min", normal=True),
                _mdel(
                    [
                        _mr19("1, "),
                        _mfrac(
                            [_msub([_mr19("n")], [_mr19("in", normal=True)])],
                            [
                                _mr19("max", normal=True),
                                _mdel([_mr19("20, 0,16 "), _msub([_mr19("K")], [_mr19("min", normal=True)])]),
                            ],
                        ),
                    ]
                ),
                _mr19(" + 0,15 "),
                _mfrac(
                    [_msub([_mr19("n")], [_mr19("in", normal=True)])],
                    [_msub([_mr19("n")], [_mr19("good", normal=True)])],
                ),
            ]
        ],
        "3.1",
    )
    add_body_p(
        doc,
        "Penggabungan skor menggunakan skema *adaptive fusion* dua jalur: jalur struktural (*S*_{aligned}) menangkap foto "
        "identik, kompresi ulang, dan foto kabur parah yang minim *keypoint* ORB, sedangkan jalur geometris (*S*_{geom}) menangkap "
        "foto *burst* yang bergeser atau terpotong ringan:",
    )
    add_omml_equation(
        doc,
        [
            [
                _msub([_mr("S")], [_mr("aligned", normal=True)]),
                _mr(" = 0,45 "),
                _msub([_mr("S")], [_mr("pHash", normal=True)]),
                _mr(" + 0,40 "),
                _msub([_mr("S")], [_mr("SSIM", normal=True)]),
                _mr(" + 0,15 "),
                _msub([_mr("S")], [_mr("HSV", normal=True)]),
            ],
            [
                _msub([_mr("S")], [_mr("geom", normal=True)]),
                _mr(" = 0,78 "),
                _msub([_mr("S")], [_mr("ORB", normal=True)]),
                _mr(" + 0,12 "),
                _msub([_mr("S")], [_mr("HSV", normal=True)]),
                _mr(" + 0,10 "),
                _mr("max", normal=True),
                _mdel(
                    [
                        _msub([_mr("S")], [_mr("pHash", normal=True)]),
                        _mr(", "),
                        _msub([_mr("S")], [_mr("SSIM", normal=True)]),
                    ]
                ),
            ],
        ],
        "3.2",
    )
    add_body_p(
        doc,
        "Skor akhir pasangan adalah *S*_{final} = min(1, max(*S*_{aligned}, *S*_{geom}) + *bonus*) dengan bonus konfirmasi 0,04 apabila "
        "kedua jalur sama-sama mencapai minimal 0,65. Untuk menjaga respons antarmuka dan *threshold sweep*, matriks kemiripan "
        "yang sudah dihitung disimpan dalam *cache* pada objek `ExtractedBatch` sehingga perubahan ambang batas atau bobot "
        "kualitas tidak mengulang perhitungan Tahap 2.",
    )

    add_pseudocode_block(
        doc,
        "Algoritma 3.1 — Perbandingan Pasangan Citra 2-Tahap dan Adaptive Fusion",
        [
            "Input : Fitur citra (feat_a, feat_b), preset (threshold, phash_gate, hsv_gate)",
            "Output: Skor kemiripan S_final dalam [0, 1] beserta jalur kecocokan",
            "1. Jika feat_a.sha256 == feat_b.sha256 -> kembalikan S_final = 1.00",
            "2. Hitung S_pHash (2D-DCT 63 bit AC) dan S_HSV (0.55*HS + 0.45*Grid2x2)",
            "3. Jika S_pHash < phash_gate DAN S_HSV < hsv_gate -> tolak cepat (S_final <= 0.45)",
            "4. Hitung S_SSIM pada grayscale 256x256",
            "5. Cocokkan ORB (BFMatcher Hamming + Lowe ratio 0.78) -> RANSAC Homography",
            "6. Validasi determinan H dan sebaran spasial inlier -> hitung S_ORB",
            "7. Hitung S_aligned (pHash+SSIM+HSV) dan S_geom (ORB+HSV jika inliers >= 12)",
            "8. S_final = max(S_aligned, S_geom) + (0.04 jika keduanya >= 0.65)",
            "9. Kembalikan clamp(S_final, 0.0, 1.0)",
        ],
    )

    add_h2(doc, "3.4 Pengelompokan Agglomerative Anti-Chaining")
    add_body_p(
        doc,
        "Matriks kemiripan simetris *S* berukuran *N × N* diubah menjadi matriks jarak *D* = 1 − *S* lalu dikelompokkan "
        "memakai fungsi `linkage` pada pustaka SciPy (`scipy.cluster.hierarchy`) dengan opsi *average linkage* (default "
        "pada preset Seimbang dan Longgar) atau *complete linkage* (pada preset Ketat). Dendrogram dipotong pada jarak "
        "*t* = 1 − τ menggunakan `fcluster`. Klaster beranggotakan dua foto atau lebih dipisahkan sebagai grup foto serupa "
        "(`G01, G02, ...`), sementara klaster beranggotakan satu foto masuk sebagai foto tunggal (`U01, U02, ...`). "
        "Preset sensitivitas sistem dirangkum pada Tabel 3.1.",
    )
    add_academic_table(
        doc,
        "Tabel 3.1",
        "Konfigurasi preset sensitivitas deteksi kemiripan dan klastering.",
        headers=["Preset", "Ambang (τ)", "Gerbang pHash", "Gerbang HSV", "Metode Linkage"],
        rows=[
            ["Ketat (*Near-Duplicate*)", "0,82", "0,68", "0,68", "*Complete linkage*"],
            ["Seimbang (Default)", "0,70", "0,56", "0,58", "*Average linkage*"],
            ["Longgar (*Burst* Lebar)", "0,58", "0,46", "0,46", "*Average linkage*"],
        ],
        col_widths_cm=[4.2, 2.2, 2.5, 2.4, 2.7],
        right_align_cols=[1, 2, 3],
        table_registry=table_registry,
    )

    add_h2(doc, "3.5 Model Penilaian Kualitas Citra Tanpa Referensi (NR-IQA 5 Pilar)")
    add_body_p(
        doc,
        "Seluruh foto dinilai secara absolut pada rentang 0–100 (bukan normalisasi *min-max* antar anggota grup) agar kualitas "
        "setiap foto terbaca konsisten lintas grup. Empat pilar pertama dihitung pada resolusi kerja maksimal 1024 piksel "
        "supaya metrik gradien adil antar foto berbeda dimensi, sedangkan pilar kelima dihitung pada citra asli tanpa *resize* "
        "agar batas blok JPEG 8×8 tidak bergeser. Skor akhir merupakan jumlah terbobot lima pilar:",
    )
    add_omml_equation(
        doc,
        [
            [
                _msub([_mr("Q")], [_mr("total", normal=True)]),
                _mr(" = 0,35 "),
                _msub([_mr("Q")], [_mr("sharp", normal=True)]),
                _mr(" + 0,20 "),
                _msub([_mr("Q")], [_mr("exp", normal=True)]),
                _mr(" + 0,15 "),
                _msub([_mr("Q")], [_mr("noise", normal=True)]),
                _mr(" + 0,15 "),
                _msub([_mr("Q")], [_mr("cont", normal=True)]),
                _mr(" + 0,15 "),
                _msub([_mr("Q")], [_mr("res", normal=True)]),
            ]
        ],
        "3.3",
    )

    add_h3(doc, "3.5.1 Kebersihan Derau (Homogeneous-Block MAD-Immerkaer — 15%)")
    add_body_p(
        doc,
        "Pilar derau dihitung lebih awal karena estimasi simpangan baku derau (σ_{n}) dipakai pula untuk mengompensasi "
        "perhitungan ketajaman. Citra keabuan dikonvolusi dengan kernel 3×3 Immerkaer `[[1,-2,1],[-2,4,-2],[1,-2,1]]` yang "
        "memiliki jumlah kuadrat koefisien 36. Agar tekstur halus alami (seperti bulu atau dedaunan) tidak keliru dinilai "
        "sebagai derau sensor, citra dibagi menjadi grid blok 8×8, dihitung *median absolute deviation* per blok non-jenuh, "
        "lalu diambil rata-rata 20% blok paling homogen:",
    )
    add_omml_equation(
        doc,
        [
            [
                _msub([_mr("σ")], [_mr("b")]),
                _mr(" = "),
                _mfrac(
                    [
                        _mr("median", normal=True),
                        _mdel(
                            [
                                _mdel(
                                    [_msub([_mr("M")], [_mr("Imm", normal=True)]), _mr(" * "), _msub([_mr("I")], [_mr("b")])],
                                    beg="|",
                                    end="|",
                                )
                            ]
                        ),
                    ],
                    [_mr("4,0469")],
                ),
                _mr(" ,   "),
                _msub([_mr("Q")], [_mr("noise", normal=True)]),
                _mr(" = 100 · "),
                _mr("exp", normal=True),
                _mdel(
                    [
                        _mr("−"),
                        _mfrac(
                            [_mr("max", normal=True), _mdel([_mr("0, "), _msub([_mr("σ")], [_mr("n")]), _mr(" − 1,5")])],
                            [_mr("14")],
                        ),
                    ]
                ),
            ]
        ],
        "3.4",
    )

    add_h3(doc, "3.5.2 Ketajaman Berbasis Blok 6×6 dan Structure Tensor (35%)")
    add_body_p(
        doc,
        "Citra keabuan terlebih dahulu dihaluskan ringan dengan filter Gaussian 3×3 (σ = 0,8) untuk meredam derau satu piksel. "
        "Selanjutnya dihitung gradien Sobel (*g*_{x}, *g*_{y}) dan respons *Laplacian*. Pada setiap blok dalam grid 6×6 (36 blok), "
        "dibentuk matriks *structure tensor* 2×2 (*J*_{xx}, *J*_{yy}, *J*_{xy}) untuk memperoleh energi total (*trace* = *J*_{xx} + *J*_{yy}) "
        "dan nilai eigen minor λ_{min}. Nilai 2·λ_{min} tetap tinggi pada tepi tajam multi-arah namun anjlok mendekati nol pada "
        "*1D motion blur*. Untuk menangani foto *bokeh* bersubjek tajam di atas latar kabur, skor agregat menggabungkan 70% "
        "rata-rata **Top-30% blok tertajam** dengan 30% skor global, lalu dikurangi lantai energi derau analitis "
        "(7,5·σ_{n}^{2} pada gradien dan 6,0·σ_{n}^{2} pada *Laplacian*):",
    )
    add_omml_equation(
        doc,
        [
            [
                _msub([_mr("Q")], [_mr("sharp", normal=True)]),
                _mr(" = 100 "),
                _mdel(
                    [
                        _mr("0,60 "),
                        _mfrac(
                            [_msub([_mr("G")], [_mr("eff", normal=True)])],
                            [_msub([_mr("G")], [_mr("eff", normal=True)]), _mr(" + 36")],
                        ),
                        _mr(" + 0,40 "),
                        _mfrac(
                            [_msub([_mr("L")], [_mr("std", normal=True)])],
                            [_msub([_mr("L")], [_mr("std", normal=True)]), _mr(" + 13")],
                        ),
                    ],
                    beg="[",
                    end="]",
                ),
                _mr(" · "),
                _msub([_mr("P")], [_mr("noise", normal=True)]),
                _mr(" · "),
                _msub([_mr("P")], [_mr("block", normal=True)]),
            ]
        ],
        "3.5",
    )
    add_body_p(
        doc,
        "Faktor *P*_{noise} = 1 / (1 + (max(0, σ_{n} − 3,5) / 14)^{2}) mencegah foto berbintik berat mengalahkan foto bersih, "
        "sedangkan *P*_{block} = 1 / (1 + (max(0, *B*_{ratio} − 1,25) / 0,75)^{2}) menurunkan ketajaman semu yang timbul akibat "
        "garis kotak keras dari kompresi JPEG berat.",
    )

    add_h3(doc, "3.5.3 Keseimbangan Pencahayaan (20%) dan Kontras (15%)")
    add_body_p(
        doc,
        "Kualitas eksposur dinilai dari kedekatan rata-rata luminansi (μ) terhadap tengah rentang 127,5 dengan dataran toleransi "
        "±18 (bobot 50%), penalti proporsi piksel *clipping* gelap (≤ 5) dan terang (≥ 250) melebihi 1% (bobot 35%), serta "
        "proporsi piksel *midtone* [25, 230] (bobot 15%). Pilar kontras menggabungkan kontras RMS 100·(1 − exp(−σ_{I}/28)) "
        "(40%), rentang dinamis persentil *P*_{95} − *P*_{5} ternormalisasi terhadap 210 (35%), serta entropi Shannon histogram "
        "luminansi ternormalisasi terhadap 7,5 bit (25%).",
    )

    add_h3(doc, "3.5.4 Resolusi Asli, Deteksi Blok JPEG 8×8 (15%), dan Tie-Breaker")
    add_body_p(
        doc,
        "Resolusi asli (*MP* = *W* · *H* / 10^{6}) dipetakan secara logaritmik 100·ln(1 + 2,5·*MP*) / ln(31) sehingga foto resolusi penuh "
        "unggul jelas atas salinan diperkecil tanpa menenggelamkan faktor ketajaman. Artefak blok JPEG diukur pada citra "
        "asli (atau jendela tengah berpenjajaran kelipatan 8 maksimal 1536×1536) sebagai rasio rata-rata gradien antar-batas "
        "blok (indeks 7, 15, 23, ...) terhadap gradien interior (*B*_{ratio}), lalu dikonversi menjadi 100·exp(−2,4·max(0, *B*_{ratio} − 1,06)). "
        "Apabila dua kandidat teratas dalam satu grup berselisih kurang dari 0,25 poin, *tie-breaker* deterministik memilih "
        "berurutan berdasarkan: (1) resolusi piksel lebih besar, (2) ketajaman lebih tinggi, (3) ukuran berkas lebih besar, "
        "dan (4) urutan nama berkas.",
    )

    add_h2(doc, "3.6 Perancangan Antarmuka Web dan Struktur Modul")
    add_body_p(
        doc,
        "Antarmuka dibangun memakai FastAPI dengan HTML, CSS, dan JavaScript murni bergaya *darkroom* minimalis (latar abu gelap "
        "netral `#0E0F11` agar penilaian kontras dan ketajaman tidak terganggu silau latar putih). Antarmuka menerapkan prinsip "
        "*progressive disclosure* melalui sakelar **Mode lanjutan** yang mati secara bawaan: pengguna umum hanya melihat "
        "zona unggah/folder, galeri grup bersih, tombol ganti pilihan (*override*), modal **Bandingkan** (*berdampingan* atau "
        "*slider geser*), serta dialog ekspor *lossless* (ZIP atau salin folder + `summary_report.csv`). Saat **Mode lanjutan** "
        "diaktifkan, pengguna dapat mengubah ambang kemiripan, *linkage*, bobot 5 pilar, serta membuka tab peta ketajaman 6×6, "
        "histogram luminansi, dan pencocokan ORB + 2D-DCT secara *on-demand*. Ringkasan modul program disajikan pada Tabel 3.2.",
    )
    add_academic_table(
        doc,
        "Tabel 3.2",
        "Struktur modul perangkat lunak dan tanggung jawab fungsional.",
        headers=["Modul / Direktori", "Komponen Utama", "Peran dalam Sistem"],
        rows=[
            ["`core/io_utils.py`", "Loader, EXIF, SHA-256", "Membaca folder/upload, auto-rotasi EXIF, validasi berkas korup, thumbnail"],
            ["`core/similarity.py`", "pHash, HSV, SSIM, ORB", "Ekstraksi fitur klasik dan perbandingan 2-tahap + *adaptive fusion*"],
            ["`core/clustering.py`", "Agglomerative, Ranking", "Klastering anti-*chaining*, pemisahan foto tunggal, dan *tie-breaker* (0,25)"],
            ["`core/quality.py`", "NR-IQA 5 Pilar", "Menghitung skor absolut 0–100 ketajaman, eksposur, derau, kontras, res/JPEG"],
            ["`core/pipeline.py`", "Orkestrator & Cache", "Menjalankan ekstraksi *streaming* dan *caching* matriks kemiripan"],
            ["`core/visualize.py`", "Plot Diagnostik", "Menghasilkan peta ketajaman 6×6, histogram, visual ORB, dan spektrum DCT"],
            ["`core/exporter.py`", "Ekspor *Lossless*", "Menyalin byte asli ke ZIP/folder tanpa re-encode + `summary_report.csv`"],
            ["`web/server.py`, `static/`", "FastAPI + UI *Darkroom*", "REST API lokal, galeri kurasi, modal Bandingkan, dan *Mode lanjutan*"],
            ["`eval/`, `evaluation.ipynb`", "Loader & Metrik Uji", "Evaluasi Copydays, TID2013, foto *burst*, *threshold sweep*, grafik laporan"],
        ],
        col_widths_cm=[3.6, 3.6, 6.8],
        table_registry=table_registry,
    )

    add_h2(doc, "3.7 Skenario dan Metrik Evaluasi")
    add_body_p(
        doc,
        "Evaluasi dilakukan pada empat skenario yang saling melengkapi: (1) *Smoke Benchmark* (20 foto nyata dengan 6 degradasi "
        "terkontrol termasuk *1D motion blur* dan *burst* geser), (2) *INRIA Copydays* (Jégou et al., 2008) subset 25 grup "
        "(150 foto skenario kompresi JPEG murni dan 175 foto skenario JPEG + *crop* 10–30%), (3) *TID2013* (Ponomarenko et al., "
        "2015) seluruh 25 citra referensi × 8 distorsi kamera/kompresi inti = 1.000 citra berlabel *Mean Opinion Score* (MOS) "
        "dari 971 pengamat manusia, serta (4) studi kasus 39 foto *burst* kamera *smartphone* beresolusi 2160×3840 piksel. "
        "Kinerja klastering diukur dengan *Pairwise Precision/Recall/F1*, *B-Cubed F1*, dan *Exact Group Rate*; pemilihan "
        "foto terbaik diukur dengan *Top-1 Accuracy*; sedangkan validitas NR-IQA terhadap persepsi manusia diukur menggunakan "
        "*Spearman Rank-Order Correlation Coefficient* (SRCC) global maupun rata-rata dalam satu adegan (*Mean Within-Scene SRCC*), "
        "*Pearson* (PLCC), dan *Kendall* (KRCC). Seluruh fungsi inti, API web, dan modul evaluasi juga diuji otomatis memakai "
        "8 rangkaian pengujian `pytest` (`tests/`), seluruhnya lulus 100%.",
    )

    # -------------------------------------------------------------------------
    # BAB IV — HASIL DAN PEMBAHASAN
    # -------------------------------------------------------------------------
    add_chapter_heading(doc, "BAB IV", "HASIL DAN PEMBAHASAN", page_break=True)

    add_h2(doc, "4.1 Implementasi Antarmuka Web Darkroom")
    add_body_p(
        doc,
        "Aplikasi dijalankan secara lokal melalui `run_app.bat` (server Uvicorn pada lingkungan `.venv` terisolasi Python 3.10.6) "
        "dan diakses langsung dari peramban tanpa koneksi internet. Gambar 4.1 memperlihatkan halaman awal yang langsung "
        "menyediakan pilihan unggah berkas maupun pemindaian folder lokal. Setelah folder 39 foto *smartphone* dipindai, "
        "antarmuka menampilkan grup foto serupa secara terstruktur dengan kartu foto bersih, tanda terpilih, serta ringkasan "
        "jumlah foto dan penghematan ruang pada bilah atas (Gambar 4.2).",
    )
    add_figure(
        doc,
        FIG_DIR / "ui_01_landing.png",
        "Gambar 4.1",
        "Tampilan halaman awal aplikasi Kurasi Foto dengan opsi unggah berkas dan pindai folder lokal.",
        width_cm=13.6,
        figure_registry=figure_registry,
    )
    add_figure(
        doc,
        FIG_DIR / "ui_02_groups.png",
        "Gambar 4.2",
        "Tampilan galeri hasil pengelompokan 39 foto *burst* kamera *smartphone* pada tema *darkroom*.",
        width_cm=13.6,
        figure_registry=figure_registry,
    )
    add_body_p(
        doc,
        "Untuk memverifikasi pilihan sistem secara visual, tombol *Bandingkan* membuka modal perbandingan beresolusi besar "
        "dalam mode berdampingan maupun *slider* geser disertai bar perbandingan lima aspek kualitas (Gambar 4.3). Ketika "
        "sakelar **Mode lanjutan** diaktifkan, sistem memuat visualisasi teknis secara *on-demand*, termasuk peta ketajaman "
        "grid 6×6 dengan kotak hijau penanda 30% area tertajam (Gambar 4.4) serta pencocokan titik *ORB + RANSAC* dan "
        "spektrum *2D-DCT pHash* (Gambar 4.5).",
    )
    add_figure(
        doc,
        FIG_DIR / "ui_03_compare_standard.png",
        "Gambar 4.3",
        "Modal perbandingan mode standar (berdampingan dan bar ringkas 5 aspek kualitas) pada Grup 2 foto *smartphone*.",
        width_cm=13.6,
        figure_registry=figure_registry,
    )
    add_figure(
        doc,
        FIG_DIR / "ui_04_compare_adv_heatmap.png",
        "Gambar 4.4",
        "Modal perbandingan **Mode lanjutan** menampilkan peta ketajaman grid 6×6 dengan sorotan Top-30% blok tertajam.",
        width_cm=13.6,
        figure_registry=figure_registry,
    )
    add_figure(
        doc,
        FIG_DIR / "ui_05_compare_adv_features.png",
        "Gambar 4.5",
        "Modal perbandingan **Mode lanjutan** menampilkan pencocokan fitur lokal *ORB + RANSAC* dan pola *2D-DCT pHash*.",
        width_cm=13.6,
        figure_registry=figure_registry,
    )

    add_h2(doc, "4.2 Hasil Smoke Benchmark dan Visualisasi Tahapan Algoritma")
    add_body_p(
        doc,
        f"Pengujian awal dilakukan pada *Smoke Benchmark* ({sm['n_photos']} foto: 3 adegan foto nyata × 6 variasi meliputi "
        "asli, kompresi JPEG q=15, kabur Gaussian, *1D motion blur* horizontal, derau Gaussian σ=20, dan *burst* bergeser + "
        "rotasi 3° + *crop* + redup, ditambah 2 foto unik sebagai kontrol negatif). Pada preset Seimbang (τ = 0,70), "
        f"proses selesai dalam {_fmt_id(sm['elapsed_seconds'], 2)} detik dengan *Pairwise Precision*, *Recall*, *F1*, dan "
        f"*B-Cubed F1* mencapai {_fmt_id(sm['pairwise_f1'], 4)} ({sm['exact_groups']} grup tepat). Seluruh foto asli terpilih "
        f"di peringkat pertama (*NR-IQA Top-1* dan *End-to-End Top-1* = {_fmt_id(sm['e2e_top1_accuracy']*100, 1)}%), "
        "membuktikan bahwa derau σ=20, *1D motion blur*, maupun artefak blok JPEG q=15 tidak mampu mengalahkan foto asli. "
        "Visualisasi perbandingan tahapan pengolahan citra pada salah satu grup diperlihatkan pada Gambar 4.6.",
    )
    add_figure(
        doc,
        FIG_DIR / "smoke_algorithm_walkthrough.png",
        "Gambar 4.6",
        "Visualisasi tahapan pengolahan citra pada *Smoke Benchmark*: foto asli vs terdegradasi, bar 5 pilar, peta ketajaman 6×6, dan *ORB-RANSAC*.",
        width_cm=13.8,
        figure_registry=figure_registry,
    )

    add_h2(doc, "4.3 Hasil Pengujian pada Dataset INRIA Copydays")
    add_body_p(
        doc,
        "Dataset *INRIA Copydays* diuji pada 25 grup pertama untuk mencocokkan skala desain 5–200 foto per sesi dalam dua "
        "skenario: Skenario A (150 foto: `original` + variasi kompresi `jpegqual` q10–q75) dan Skenario B (175 foto: "
        "`original` + `jpegqual` + `crop` ringan c10–c30). Ringkasan hasil kuantitatif disajikan pada Tabel 4.1.",
    )
    add_academic_table(
        doc,
        "Tabel 4.1",
        "Hasil evaluasi pengelompokan dan pemilihan foto asli (*Top-1*) pada *INRIA Copydays* (25 grup, preset Seimbang τ = 0,70).",
        headers=[
            "Skenario Uji",
            "Foto",
            "Waktu (dtk)",
            "Pairwise F1",
            "B-Cubed F1",
            "Grup Tepat",
            "Top-1 Asli",
        ],
        rows=[
            [
                "A: Original + JPEG (`q10–q75`)",
                str(cd_jpg["n_photos"]),
                _fmt_id(cd_jpg["elapsed_seconds"], 1),
                _fmt_id(cd_jpg["pairwise_f1"], 4),
                _fmt_id(cd_jpg["bcubed_f1"], 4),
                cd_jpg["exact_groups"],
                f"{cd_jpg['nriqa_top1_hits']}/{cd_jpg['evaluated_groups']} ({_fmt_id(cd_jpg['e2e_top1_accuracy']*100, 1)}%)",
            ],
            [
                "B: Original + JPEG + *Crop* (`c10–c30`)",
                str(cd_all["n_photos"]),
                _fmt_id(cd_all["elapsed_seconds"], 1),
                _fmt_id(cd_all["pairwise_f1"], 4),
                _fmt_id(cd_all["bcubed_f1"], 4),
                cd_all["exact_groups"],
                f"{cd_all['nriqa_top1_hits']}/{cd_all['evaluated_groups']} ({_fmt_id(cd_all['e2e_top1_accuracy']*100, 1)}%)",
            ],
        ],
        col_widths_cm=[4.0, 1.0, 1.5, 1.8, 1.7, 1.4, 2.6],
        right_align_cols=[1, 2, 3, 4, 5, 6],
        table_registry=table_registry,
    )
    add_body_p(
        doc,
        f"Pada aspek deteksi kemiripan dan klastering, kedua skenario mencapai *Pairwise Precision*, *Recall*, *F1*, dan "
        f"*B-Cubed F1* sebesar {_fmt_id(cd_all['pairwise_f1'], 4)} dengan seluruh {cd_all['exact_groups']} grup terpisah "
        f"sempurna tanpa *false positive*. Distribusi skor pada Gambar 4.7 memperlihatkan celah pemisah yang lebar: skor "
        f"kemiripan terendah antar pasangan satu grup bernilai {_fmt_id(cd_all['min_same_sim'], 3)} (rata-rata "
        f"{_fmt_id(cd_all['mean_same_sim'], 3)}), sementara skor tertinggi antar pasangan berbeda hanya "
        f"{_fmt_id(cd_all['max_diff_sim'], 3)} (rata-rata {_fmt_id(cd_all['mean_diff_sim'], 3)}). Karena jarak pemisah "
        "tersebut, kurva *threshold sweep* pada Gambar 4.8 tetap stabil di F1 = 1,0000 pada rentang ambang yang lebar.",
    )
    add_figure(
        doc,
        FIG_DIR / "copydays_similarity_dist.png",
        "Gambar 4.7",
        "Distribusi skor kemiripan pasangan satu grup vs pasangan berbeda pada *INRIA Copydays* (175 foto).",
        width_cm=13.2,
        figure_registry=figure_registry,
    )
    add_figure(
        doc,
        FIG_DIR / "copydays_threshold_sweep.png",
        "Gambar 4.8",
        "Kurva sensitivitas ambang batas kemiripan (*threshold sweep*) pada *INRIA Copydays* (175 foto).",
        width_cm=13.2,
        figure_registry=figure_registry,
    )
    add_body_p(
        doc,
        f"Pada pemilihan kualitas terbaik (*Top-1*), Skenario A (*original* vs variasi kompresi JPEG `q10–q75`) memperoleh "
        f"akurasi {_fmt_id(cd_jpg['e2e_top1_accuracy']*100, 1)}% ({cd_jpg['nriqa_top1_hits']}/{cd_jpg['evaluated_groups']} grup). "
        f"Ketika variasi *crop* 10–30% ditambahkan (Skenario B), akurasi pemilihan `original` menjadi "
        f"{_fmt_id(cd_all['e2e_top1_accuracy']*100, 1)}% ({cd_all['nriqa_top1_hits']}/{cd_all['evaluated_groups']} grup). "
        "Penelusuran per grup memperlihatkan dua pola penyebab yang konsisten: pertama, pemotongan tepi 10% (`crop/c10`) "
        "membuang area pinggir seperti langit atau latar polos sehingga kerapatan gradien rata-rata sedikit naik dibanding "
        "bingkai penuhnya meski resolusi piksel sedikit turun; kedua, beberapa foto asli *Copydays* sudah berupa JPEG kamera "
        "dengan derau halus sehingga penyimpanan ulang pada `q75` menurunkan sedikit derau tanpa menimbulkan blok 8×8 yang "
        "mencolok. Perilaku ini wajar untuk NR-IQA tanpa referensi bingkai asli dan dapat disesuaikan pengguna lewat preset "
        "*Prioritas Resolusi & Asli* di panel pengaturan.",
    )

    add_h2(doc, "4.4 Validasi NR-IQA pada Dataset TID2013 (1.000 Citra vs MOS Manusia)")
    add_body_p(
        doc,
        f"Untuk menguji seberapa selaras skor NR-IQA 5-pilar dengan penilaian subjektif manusia, dilakukan evaluasi pada "
        f"{_fmt_int_id(tid['n_images'])} citra *TID2013* (seluruh {tid['n_references']} citra referensi × 8 distorsi kamera dan kompresi "
        f"inti × 5 tingkat keparahan) dengan waktu total {_fmt_id(tid['elapsed_seconds'], 1)} detik. Rincian korelasi peringkat "
        "per jenis distorsi tercantum pada Tabel 4.2 serta divisualisasikan pada Gambar 4.9 dan Gambar 4.10.",
    )
    tid_table_rows = [
        [
            r["Jenis Distorsi"],
            str(r["n"]),
            _fmt_id(r["Overall SRCC"], 4),
            _fmt_id(r["Mean Within-Scene SRCC"], 4),
            _fmt_id(r["PLCC"], 4),
            f"{r['Top-1 Hits']} ({_fmt_id(r['Top-1 Acc']*100, 1)}%)",
        ]
        for r in tid["per_distortion"]
    ]
    tid_table_rows.append(
        [
            "**Gabungan 8 Distorsi Inti**",
            f"**{_fmt_int_id(tid['n_images'])}**",
            f"**{_fmt_id(tid['overall_srcc'], 4)}**",
            f"**{_fmt_id(tid['mean_within_scene_srcc'], 4)}**",
            f"**{_fmt_id(tid['overall_plcc'], 4)}**",
            f"**{_fmt_id(tid['within_scene_top1_accuracy']*100, 1)}%**",
        ]
    )
    add_academic_table(
        doc,
        "Tabel 4.2",
        "Korelasi skor NR-IQA 5-pilar terhadap *Mean Opinion Score* (MOS) manusia pada *TID2013* (25 referensi, 1.000 citra).",
        headers=["Jenis Distorsi", "n", "Overall SRCC", "Within-Scene SRCC", "PLCC", "Top-1 Acc"],
        rows=tid_table_rows,
        col_widths_cm=[4.2, 1.2, 1.8, 2.2, 1.6, 3.0],
        right_align_cols=[1, 2, 3, 4, 5],
        table_registry=table_registry,
    )
    add_figure(
        doc,
        FIG_DIR / "tid2013_per_distortion_srcc.png",
        "Gambar 4.9",
        "Perbandingan *Mean Within-Scene SRCC* dan akurasi *Top-1* pada 8 distorsi inti *TID2013*.",
        width_cm=13.5,
        figure_registry=figure_registry,
    )
    add_figure(
        doc,
        FIG_DIR / "tid2013_nriqa_vs_mos.png",
        "Gambar 4.10",
        "Sebaran skor prediksi NR-IQA 5-pilar terhadap skor MOS manusia pada 1.000 citra *TID2013*.",
        width_cm=13.5,
        figure_registry=figure_registry,
    )
    add_body_p(
        doc,
        "Metrik paling relevan bagi kurasi grup foto serupa adalah *Mean Within-Scene SRCC* karena sistem selalu membandingkan "
        "beberapa versi dari adegan yang sama, bukan lintas adegan berbeda. Pada enam distorsi utama kamera dan kompresi "
        "(kompresi JPEG, derau Gaussian aditif, derau frekuensi tinggi, kabur Gaussian, derau multiplikatif, dan JPEG2000), "
        "model NR-IQA klasik tanpa pelatihan ini mencapai *Within-Scene SRCC* antara **0,905 hingga 0,996** dengan akurasi "
        "*Top-1* **88%–100%**. Khusus kompresi JPEG (`0,9960`) dan derau aditif (`0,9840`, Top-1 `100%`), urutan kualitas "
        "yang dihasilkan hampir identik dengan konsensus pengamat manusia.",
    )
    add_body_p(
        doc,
        f"Sebaliknya, korelasi lebih moderat pada *Contrast change* ({_fmt_id(tid_by_name['Contrast change']['Mean Within-Scene SRCC'], 4)}) "
        f"dan *Mean shift / exposure shift* ({_fmt_id(tid_by_name['Mean shift (exposure shift)']['Mean Within-Scene SRCC'], 4)}). "
        "Pada *TID2013*, MOS diukur dengan membandingkan citra terdistorsi terhadap citra referensinya (*full-reference*). "
        "Jika sebuah citra referensi memang bernuansa gelap, pergeseran eksposur ke arah lebih terang menurunkan MOS manusia "
        "karena menyimpang dari referensi, tetapi dinilai lebih seimbang oleh metrik NR-IQA tanpa referensi yang membidik "
        "rata-rata luminansi 127,5. Hal serupa terjadi pada peningkatan kontras sedang yang kerap memicu penilaian berbeda "
        "antara preferensi estetika dan kesetiaan terhadap referensi.",
    )

    add_h2(doc, "4.5 Studi Kasus 39 Foto Burst Kamera Smartphone")
    add_body_p(
        doc,
        f"Untuk menguji skenario penggunaan sehari-hari, aplikasi dijalankan pada {cb['n_valid']} berkas foto nyata hasil "
        f"pengambilan kamera *smartphone* (`2160×3840` piksel, 8,29 MP, total {_fmt_id(cb['total_mb'], 2)} MB) ditambah satu "
        "tangkapan layar (`Screenshot_20261207-150011.jpg`) di dalam `datasets/custom_burst/`. Pada preset Seimbang (τ = 0,70), "
        f"seluruh {cb['n_valid']} foto diproses dalam **{_fmt_id(cb['elapsed_seconds'], 2)} detik** tanpa berkas gagal baca, "
        f"menghasilkan **{cb['similar_groups_count']} grup foto** *burst* ({cb['photos_in_similar_groups']} foto) dan "
        f"**{cb['unique_count']} foto tunggal** (termasuk tangkapan layar yang berhasil diisolasi sebagai foto tunggal). "
        f"Dengan memilih satu foto terbaik tiap grup dan tetap mempertahankan {cb['unique_count']} foto tunggal, sistem "
        f"menyisihkan **{cb['redundant_photos']} foto duplikat/kalah** sehingga memangkas ruang penyimpanan dari "
        f"{_fmt_id(cb['total_mb'], 2)} MB menjadi {_fmt_id(cb['kept_mb'], 2)} MB (hemat **{_fmt_id(cb['saved_mb'], 2)} MB** "
        f"atau **{_fmt_id(cb['saved_pct'], 1)}%**) tanpa kompresi ulang. Rincian 12 grup dirangkum pada Tabel 4.3 dan "
        "contoh perbandingan visualnya ditampilkan pada Gambar 4.11.",
    )
    burst_rows = [
        [
            g["group_id"],
            str(g["size"]),
            f"{_fmt_id(g['avg_sim'], 2)} ({_fmt_id(g['min_sim'], 2)})",
            g["best_file"],
            _fmt_id(g["best_score"], 1),
            _fmt_id(g["best_sharpness"], 1),
            _fmt_id(g["worst_score"], 1),
        ]
        for g in cb["groups"]
    ]
    add_academic_table(
        doc,
        "Tabel 4.3",
        f"Ringkasan 12 grup foto *burst* hasil pemindaian {cb['n_valid']} foto kamera *smartphone* (preset Seimbang, τ = 0,70).",
        headers=["Grup", "n", "Kemiripan Avg (Min)", "Foto Terpilih", "Skor Terbaik", "Tajam", "Skor Terendah"],
        rows=burst_rows,
        col_widths_cm=[1.1, 0.7, 2.5, 4.9, 1.6, 1.4, 1.8],
        right_align_cols=[1, 2, 4, 5, 6],
        table_registry=table_registry,
    )
    add_figure(
        doc,
        FIG_DIR / "burst_case_study.png",
        "Gambar 4.11",
        "Contoh perbandingan foto terpilih vs foto skor terendah pada tiga grup *burst* kamera *smartphone* dengan selisih skor terbesar.",
        width_cm=13.5,
        figure_registry=figure_registry,
    )
    add_body_p(
        doc,
        "Seluruh 12 grup yang terbentuk sesuai dengan urutan jeda waktu pengambilan 1–5 detik antar jepretan dan tidak "
        "ditemukan penggabungan keliru antar adegan berbeda. Pada Grup G02, foto dengan pencahayaan atau fokus kurang stabil "
        f"(skor {_fmt_id(cb['groups'][1]['worst_score'], 1)}) terdeteksi jelas di bawah foto terbaiknya (skor "
        f"{_fmt_id(cb['groups'][1]['best_score'], 1)}). Perbaikan *tie-breaker* (`margin = 0,25` dengan prioritas ketajaman "
        "di atas ukuran byte untuk resolusi sama) juga memastikan pada grup dengan skor berdekatan (seperti G08 dan G10) "
        "foto yang lebih tajam dan berskor total lebih tinggi tetap keluar sebagai pemenang. Satu foto jepretan "
        "(`IMG_20261209_163352_428.jpg`) dipisahkan sebagai foto tunggal karena pergeseran komposisi yang lebih besar "
        "dibanding dua jepretan sebelumnya, dan langsung dapat digabungkan kembali jika pengguna menurunkan preset ke Longgar.",
    )

    add_h2(doc, "4.6 Analisis Keterbatasan Sistem")
    add_body_p(
        doc,
        "Pengujian menyeluruh juga mengungkap beberapa keterbatasan yang perlu dicatat secara objektif. Pertama, penilaian "
        "kualitas murni berbasis sinyal citra belum mempertimbangkan semantik subjek manusia seperti mata terpejam atau "
        "ekspresi wajah, sehingga fitur ganti pilihan manual (*override*) di antarmuka tetap diperlukan. Kedua, sebagaimana "
        "terlihat pada *Copydays* Skenario B, potongan tepi 10% yang membuang area latar polos dapat sedikit menaikkan skor "
        "ketajaman rata-rata dibanding bingkai penuhnya. Ketiga, pada *TID2013*, NR-IQA tanpa referensi tidak dapat mengetahui "
        "apakah suatu adegan memang sengaja dibuat gelap/redup (*low-key*) sehingga skor eksposur lebih moderat pada distorsi "
        "*mean shift*. Keempat, meskipun penyaringan dua tahap dan *caching* matriks kemiripan menjaga waktu proses tetap "
        f"praktis untuk 5–200 foto (~{_fmt_id(cb['elapsed_seconds'], 0)} detik untuk {cb['n_valid']} foto 4K; ~{_fmt_id(cd_all['elapsed_seconds'], 0)} detik total untuk {cd_all['n_photos']} foto Copydays), "
        "kompleksitas pembandingan pasangan masih bersifat `O(N²)` sehingga untuk ribuan foto diperlukan struktur indeks "
        "seperti *VP-Tree* atau *Locality-Sensitive Hashing* (LSH).",
    )

    # -------------------------------------------------------------------------
    # BAB V — KESIMPULAN DAN SARAN
    # -------------------------------------------------------------------------
    add_chapter_heading(doc, "BAB V", "KESIMPULAN DAN SARAN", page_break=True)

    add_h2(doc, "5.1 Kesimpulan")
    add_numbered_item(
        doc,
        "1.",
        "Pipeline deteksi kemiripan dua tahap klasik (*SHA-256*, *pHash 2D-DCT*, *HSV* terstabilisasi → *SSIM* dan "
        "*ORB-RANSAC* dengan *adaptive fusion*) dipadukan *agglomerative clustering* berhasil mengelompokkan foto "
        "*near-duplicate* maupun *burst* ringan tanpa efek *chaining*. Pada *INRIA Copydays* (25 grup, 175 foto) dan "
        "*Smoke Benchmark* (20 foto), klastering memperoleh *Pairwise F1* dan *B-Cubed F1* sebesar **1,0000** dengan "
        "pemisahan lebar antara skor pasangan serupa dan berbeda.",
    )
    add_numbered_item(
        doc,
        "2.",
        "Model NR-IQA 5-pilar tanpa pelatihan (*patch-based sharpness* dengan *structure tensor*, histogram eksposur, "
        "*block MAD-Immerkaer*, kontras-entropi, dan resolusi + deteksi blok JPEG 8×8) terbukti selaras dengan persepsi "
        "manusia pada distorsi teknis utama di *TID2013* (1.000 citra), dengan *Mean Within-Scene SRCC* mencapai **0,996** "
        "(kompresi JPEG), **0,984** (derau Gaussian aditif), dan **0,968** (kabur Gaussian), serta akurasi *Top-1* "
        f"**{_fmt_id(cd_jpg['e2e_top1_accuracy']*100, 1)}%** pada variasi kompresi JPEG *Copydays*.",
    )
    add_numbered_item(
        doc,
        "3.",
        f"Implementasi antarmuka web *darkroom* (FastAPI + HTML/CSS/JS) dengan pemisahan mode standar dan **Mode lanjutan** "
        f"berjalan stabil pada uji 39 foto *burst* kamera *smartphone* ({_fmt_id(cb['elapsed_seconds'], 2)} detik, "
        f"{cb['similar_groups_count']} grup, hemat {_fmt_id(cb['saved_mb'], 2)} MB / {_fmt_id(cb['saved_pct'], 1)}%), "
        "dilengkapi ekspor *lossless* tanpa re-encode dan lulus 8/8 pengujian otomatis `pytest`.",
    )

    add_h2(doc, "5.2 Saran Pengembangan")
    add_numbered_item(
        doc,
        "1.",
        "Menambahkan pengindeksan *BK-Tree* / *VP-Tree* pada bit *pHash* serta paralelisasi multi-inti (*multiprocessing*) "
        "untuk mendukung pemindaian galeri berskala ribuan foto.",
    )
    add_numbered_item(
        doc,
        "2.",
        "Menambahkan modul opsional deteksi ketajaman area wajah dan keterbukaan mata (*eye-openness*) yang hanya aktif "
        "pada foto potret manusia tanpa mengubah standar penilaian untuk foto umum.",
    )
    add_numbered_item(
        doc,
        "3.",
        "Memperluas dukungan format berkas kamera modern seperti `HEIC` dan RAW (`DNG`/`CR3`) serta menambahkan metrik "
        "kesesuaian komposisi relatif (*field-of-view coverage*) agar variasi *crop* 10% tidak mengungguli bingkai penuh.",
    )

    # -------------------------------------------------------------------------
    # DAFTAR PUSTAKA
    # -------------------------------------------------------------------------
    add_chapter_heading(doc, "", "DAFTAR PUSTAKA", page_break=True)

    refs = [
        "Fischler, M. A., & Bolles, R. C. (1981). Random sample consensus: A paradigm for model fitting with applications to image analysis and automated cartography. *Communications of the ACM*, 24(6), 381–395.",
        "Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson.",
        "Harris, C., & Stephens, M. (1988). A combined corner and edge detector. *Proceedings of the 4th Alvey Vision Conference*, 147–151.",
        "Immerkaer, J. (1996). Fast noise variance estimation. *Computer Vision and Image Understanding*, 64(2), 300–302.",
        "Jégou, H., Douze, M., & Schmid, C. (2008). Hamming embedding and weak geometric consistency for large scale image search. *European Conference on Computer Vision (ECCV)*, 304–317.",
        "Lowe, D. G. (2004). Distinctive image features from scale-invariant keypoints. *International Journal of Computer Vision*, 60(2), 91–110.",
        "Ponomarenko, N., Jin, L., Ieremeiev, O., Lukin, V., Egiazarian, K., Astola, J., Vozel, B., Chehdi, K., Carli, M., Battisti, F., & Kuo, C.-C. J. (2015). Image database TID2013: Peculiarities, results and perspectives. *Signal Processing: Image Communication*, 30, 57–77.",
        "Rublee, E., Rabaud, V., Konolige, K., & Bradski, G. (2011). ORB: An efficient alternative to SIFT or SURF. *IEEE International Conference on Computer Vision (ICCV)*, 2564–2571.",
        "Shannon, C. E. (1948). A mathematical theory of communication. *Bell System Technical Journal*, 27(3), 379–423.",
        "Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. *IEEE Transactions on Image Processing*, 13(4), 600–612.",
        "Wang, Z., Sheikh, H. R., & Bovik, A. C. (2002). No-reference perceptual quality assessment of JPEG compressed images. *Proceedings of IEEE International Conference on Image Processing (ICIP)*, 1, 477–480.",
        "Zauner, C. (2010). *Implementation and Benchmarking of Perceptual Image Hash Functions* (Master's thesis). University of Applied Sciences Upper Austria.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf = p.paragraph_format
        pf.line_spacing = 1.35
        pf.left_indent = Cm(1.0)
        pf.first_line_indent = Cm(-1.0)
        pf.space_before = Pt(0)
        pf.space_after = Pt(6)
        add_rich_runs(p, ref, size_pt=11.5)

    # =========================================================================
    # POPULATE DAFTAR TABEL & DAFTAR GAMBAR IN PLACE AT FRONT MATTER ANCHORS
    # =========================================================================
    def fill_list(anchor_p, entries: List[Tuple[str, str]]) -> None:
        from docx.text.paragraph import Paragraph

        parent = anchor_p._p.getparent()
        insert_pos = list(parent).index(anchor_p._p)
        for idx, (num, title) in enumerate(entries):
            if idx == 0:
                p = anchor_p
            else:
                new_p_el = OxmlElement("w:p")
                parent.insert(insert_pos + idx, new_p_el)
                p = Paragraph(new_p_el, anchor_p._parent)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.4
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(3)
            r_n = p.add_run(f"{num}  ")
            _set_run_font(r_n, size_pt=11.5, bold=True)
            add_rich_runs(p, title, size_pt=11.5)

    fill_list(daftar_tabel_anchor, table_registry)
    fill_list(daftar_gambar_anchor, figure_registry)

    doc.save(str(output_path))
    print(f"REPORT_SAVED: {output_path} ({output_path.stat().st_size / 1024:.1f} KB)")
    print(f"Tables: {len(table_registry)} | Figures: {len(figure_registry)}")
    return output_path


def main() -> None:
    import sys

    if not RESULTS_JSON.is_file():
        raise FileNotFoundError(
            f"{RESULTS_JSON} belum ada. Jalankan eval/run_official_benchmarks.py terlebih dahulu."
        )
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUT_DOCX
    results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    build_report(results, output_path=out)


if __name__ == "__main__":
    main()
