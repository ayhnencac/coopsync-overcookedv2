"""Compile OVERCOOKED_COOPSYNC_REPORT.md into a clean publication-style PDF via ReportLab."""
import os
import re
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _md_inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.+?)`", r"<font name='Courier' size='8.5'>\1</font>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    text = re.sub(r"\$\$(.+?)\$\$", r"<i>\1</i>", text)
    text = re.sub(r"\$(.+?)\$", r"<i>\1</i>", text)
    return text


def build_pdf(md_path: str, out_pdf: str) -> None:
    doc = SimpleDocTemplate(
        out_pdf,
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("TitleCustom", parent=styles["Heading1"], fontSize=15, leading=19, spaceAfter=8, textColor=colors.HexColor("#0f172a"))
    s_h2 = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=12, leading=15, spaceBefore=10, spaceAfter=5, textColor=colors.HexColor("#1e293b"))
    s_h3 = ParagraphStyle("H3Custom", parent=styles["Heading3"], fontSize=10.2, leading=13, spaceBefore=7, spaceAfter=3, textColor=colors.HexColor("#334155"))
    s_body = ParagraphStyle("BodyCustom", parent=styles["BodyText"], fontSize=9.2, leading=12.8, spaceAfter=4, textColor=colors.HexColor("#1e293b"))
    s_bullet = ParagraphStyle("BulletCustom", parent=s_body, leftIndent=14, firstLineIndent=-8, spaceAfter=2.5)
    s_tbl = ParagraphStyle("TblCell", parent=styles["BodyText"], fontSize=7.8, leading=10, textColor=colors.HexColor("#0f172a"))
    s_tbl_hdr = ParagraphStyle("TblHdr", parent=s_tbl, fontName="Helvetica-Bold", textColor=colors.white)

    base_dir = os.path.dirname(os.path.abspath(md_path))
    max_w = letter[0] - 1.2 * inch

    with open(md_path) as f:
        lines = f.read().splitlines()

    story = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line == "---":
            i += 1
            continue

        # Image: ![alt](path)
        m_img = re.match(r"!\[.*?\]\((.+?)\)", line)
        if m_img:
            img_rel = m_img.group(1)
            img_path = os.path.normpath(os.path.join(base_dir, img_rel))
            if os.path.exists(img_path):
                with PILImage.open(img_path) as pim:
                    iw, ih = pim.size
                scale = min(max_w / iw, (4.2 * inch) / ih)
                story.append(Spacer(1, 4))
                story.append(Image(img_path, width=iw * scale, height=ih * scale))
                story.append(Spacer(1, 6))
            i += 1
            continue

        # Table
        if line.startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows = []
            for r_idx, tl in enumerate(tbl_lines):
                if re.match(r"^\|[\s\-:|]+\|$", tl):
                    continue
                cells = [c.strip() for c in tl.strip("|").split("|")]
                st = s_tbl_hdr if not rows else s_tbl
                rows.append([Paragraph(_md_inline(c), st) for c in cells])
            if rows:
                ncols = len(rows[0])
                col_w = [max_w / ncols] * ncols
                if ncols >= 2:
                    col_w[0] = max_w * 0.28
                    rem = max_w - col_w[0]
                    for j in range(1, ncols):
                        col_w[j] = rem / (ncols - 1)
                t = Table(rows, colWidths=col_w, repeatRows=1)
                t.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]))
                story.append(t)
                story.append(Spacer(1, 6))
            continue

        if line.startswith("# "):
            story.append(Paragraph(_md_inline(line[2:]), s_title))
        elif line.startswith("## "):
            story.append(Paragraph(_md_inline(line[3:]), s_h2))
        elif line.startswith("### "):
            story.append(Paragraph(_md_inline(line[4:]), s_h3))
        elif line.startswith("- ") or re.match(r"^\d+\.\s", line):
            txt = re.sub(r"^(\-|\d+\.)\s+", "• ", line)
            story.append(Paragraph(_md_inline(txt), s_bullet))
        else:
            story.append(Paragraph(_md_inline(line), s_body))
        i += 1

    doc.build(story)
    print(f"BUILT_PDF {out_pdf}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    build_pdf(
        os.path.join(here, "OVERCOOKED_COOPSYNC_REPORT.md"),
        os.path.join(here, "overcooked_coopsync_report.pdf"),
    )
