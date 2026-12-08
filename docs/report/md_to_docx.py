"""Konversi technical_report_draft.md menjadi dokumen Word (.docx) bergaya akademik lengkap dengan tabel & grafik."""

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

REPORT_DIR = Path(__file__).resolve().parent
MD_PATH = REPORT_DIR / "technical_report_draft.md"
OUT_PATH = REPORT_DIR / "Technical_Report_Deep_Learning.docx"


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "BFBFBF")
        borders.append(el)
    tblPr.append(borders)


def add_formatted_runs(p, text: str, base_size: float = 11.0, bold_default: bool = False, color_rgb=None) -> None:
    """Parse inline **bold**, *italic*, `code`, and simple LaTeX math ($...$) cleanly."""
    # Rapikan simbol LaTeX sederhana agar terbaca natural di Word
    text = text.replace(r"$\Delta\text{AUC}", "ΔAUC").replace(r"$\Delta$", "Δ").replace(r"\Delta", "Δ")
    text = text.replace(r"\ge", "≥").replace(r"\le", "≤").replace(r"\times", "×").replace(r"\rightarrow", "→")
    text = text.replace(r"\in", "∈").replace(r"\sigma", "σ").replace("$", "")

    token_re = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    parts = token_re.split(text)
    for part in parts:
        if not part:
            continue
        run = p.add_run()
        run.font.name = "Calibri"
        run.font.size = Pt(base_size)
        if color_rgb:
            run.font.color.rgb = RGBColor(*color_rgb)

        if part.startswith("**") and part.endswith("**"):
            run.text = part[2:-2]
            run.bold = True
        elif part.startswith("*") and part.endswith("*"):
            run.text = part[1:-1]
            run.italic = True
            run.bold = bold_default
        elif part.startswith("`") and part.endswith("`"):
            run.text = part[1:-1]
            run.font.name = "Consolas"
            run.font.size = Pt(max(base_size - 1.0, 8.5))
            if "[TODO" in part:
                run.font.color.rgb = RGBColor(180, 80, 0)
                run.bold = True
        else:
            run.text = part
            run.bold = bold_default


def add_markdown_table(doc: Document, table_lines: list[str]) -> None:
    rows_raw = []
    for ln in table_lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        rows_raw.append(cells)

    if len(rows_raw) < 2:
        return
    header = rows_raw[0]
    body = [r for r in rows_raw[2:] if len(r) == len(header)]

    table = doc.add_table(rows=1 + len(body), cols=len(header))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    font_size = 8.5 if len(header) >= 8 else 9.5

    for j, h_text in enumerate(header):
        cell = table.rows[0].cells[j]
        set_cell_shading(cell, "1F4E79")
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        add_formatted_runs(p, h_text, base_size=font_size, bold_default=True, color_rgb=(255, 255, 255))

    for i, r_data in enumerate(body):
        fill = "F2F6FA" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(r_data):
            cell = table.rows[i + 1].cells[j]
            set_cell_shading(cell, fill)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            add_formatted_runs(p, val, base_size=font_size)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def convert() -> None:
    doc = Document()

    # Margin 1 inci
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)
    normal_style.paragraph_format.line_spacing = 1.15
    normal_style.paragraph_format.space_after = Pt(6)

    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    i = 0
    first_hr_seen = False
    fig_num = 1

    while i < len(lines):
        line = lines[i].rstrip()

        if not line.strip():
            i += 1
            continue

        # Horizontal rule -> page break after Title Page, skip subsequent HRs
        if line.strip() == "---":
            if not first_hr_seen:
                doc.add_page_break()
                first_hr_seen = True
            i += 1
            continue

        # Table block
        if line.lstrip().startswith("|") and i + 1 < len(lines) and "---" in lines[i + 1]:
            t_lines = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                t_lines.append(lines[i])
                i += 1
            add_markdown_table(doc, t_lines)
            continue

        # Image block ![Caption](path)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line.strip())
        if m_img:
            caption, rel_path = m_img.group(1), m_img.group(2)
            img_path = REPORT_DIR / rel_path
            if img_path.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(2)
                p_img.add_run().add_picture(str(img_path), width=Inches(5.8))

                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_after = Pt(10)
                add_formatted_runs(p_cap, f"*Gambar {fig_num}. {caption}*", base_size=9.5, color_rgb=(80, 80, 80))
                fig_num += 1
            i += 1
            continue

        # Headings
        if line.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(36)
            p.paragraph_format.space_after = Pt(16)
            add_formatted_runs(p, line[2:].strip(), base_size=18, bold_default=True, color_rgb=(31, 78, 121))
            i += 1
            continue
        if line.startswith("## "):
            h = doc.add_heading(level=1)
            h.paragraph_format.space_before = Pt(14)
            h.paragraph_format.space_after = Pt(6)
            add_formatted_runs(h, line[3:].strip(), base_size=14, bold_default=True, color_rgb=(31, 78, 121))
            i += 1
            continue
        if line.startswith("### "):
            h = doc.add_heading(level=2)
            h.paragraph_format.space_before = Pt(10)
            h.paragraph_format.space_after = Pt(4)
            add_formatted_runs(h, line[4:].strip(), base_size=12, bold_default=True, color_rgb=(46, 116, 181))
            i += 1
            continue
        if line.startswith("#### "):
            h = doc.add_heading(level=3)
            h.paragraph_format.space_before = Pt(8)
            h.paragraph_format.space_after = Pt(3)
            add_formatted_runs(h, line[5:].strip(), base_size=11, bold_default=True, color_rgb=(60, 60, 60))
            i += 1
            continue

        # Blockquote (TODO highlight)
        if line.lstrip().startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.3)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            add_formatted_runs(p, line.lstrip()[2:], base_size=10.5, color_rgb=(160, 70, 0))
            i += 1
            continue

        # Bullet list
        if line.lstrip().startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(3)
            add_formatted_runs(p, line.lstrip()[2:], base_size=11)
            i += 1
            continue

        # Numbered list
        m_num = re.match(r"^\s*(\d+)\.\s+(.*)$", line)
        if m_num:
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.space_after = Pt(3)
            add_formatted_runs(p, m_num.group(2), base_size=11)
            i += 1
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        if not first_hr_seen:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_formatted_runs(p, line, base_size=11)
        i += 1

    doc.save(OUT_PATH)
    print(f"Berhasil membuat {OUT_PATH} ({round(OUT_PATH.stat().st_size / 1024, 1)} KB, {fig_num - 1} grafik tertanam)")


if __name__ == "__main__":
    convert()
