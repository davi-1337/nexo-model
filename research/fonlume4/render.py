# /// script
# requires-python = ">=3.11"
# dependencies = ["reportlab==4.4.10", "pypdf==6.21.4"]
# ///
"""Render paper.md and its two figures. Run with uv run render.py."""

import os
import re
from datetime import UTC, datetime
from html import escape
from pathlib import Path

from figures import GRID, INK, MUTED, ROOT, TEAL, draw_figures
from pypdf import PdfReader
from reportlab.lib.colors import HexColor as color
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

WIDTH, HEIGHT = 612, 792
LEFT, RIGHT = 62, 550
LINE = RIGHT - LEFT
TOP, BOTTOM = 730, 58
TEXT = "#192C39"
AUTHOR = "Davi Antonio + GPT 6.3 ASTRA"
TITLE = "FonLume 4"
SUBTITLE = "Selective editing of Portuguese and English dictation"


def fonts():
    mac = Path("/System/Library/Fonts/Supplemental")
    linux = Path("/usr/share/fonts/truetype/liberation2")
    files = [
        ("Serif", "Times New Roman", "LiberationSerif-Regular"),
        ("SerifBold", "Times New Roman Bold", "LiberationSerif-Bold"),
        ("Sans", "Arial", "LiberationSans-Regular"),
        ("SansBold", "Arial Bold", "LiberationSans-Bold"),
    ]
    for name, native, libre in files:
        path = mac / (native + ".ttf")
        if not path.is_file():
            path = linux / (libre + ".ttf")
        pdfmetrics.registerFont(TTFont(name, str(path)))
    for name in ("Serif", "Sans"):
        pdfmetrics.registerFontFamily(name, normal=name, bold=name + "Bold")


def inline(s):
    value = escape(s.replace("<br>", ""), quote=False).replace("\n", "<br/>")
    value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)
    return re.sub(
        r"\[([^\]]+)\]\((https://[^)]+)\)",
        lambda match: f'<a href="{match[2]}" color="{TEAL}">{match[1]}</a>',
        value,
    )


def grid(text, scale):
    rows = [
        [c.strip() for c in row.strip("|").split("|")]
        for row in text.splitlines()
        if not row.startswith("|---")
    ]
    size, height = 9.7 * scale, 18.5 * scale
    minima = [
        max(pdfmetrics.stringWidth(v, "SansBold", size) for v in col) + 13
        for col in zip(*rows, strict=True)
    ]
    if sum(minima) > LINE:
        raise ValueError("Table does not fit")
    widths = [
        w + (LINE - sum(minima)) * (0.42 if i == 0 else 0.58 / (len(minima) - 1))
        for i, w in enumerate(minima)
    ]

    def draw(pdf, y):
        for i, row in enumerate(rows):
            y -= height
            selected = row[0] in {
                "Routed with check",
                "Expanded, repeat",
                "Expanded total",
                "Combined",
                "All",
            }
            if selected or i == 0 or i % 2 == 0:
                bg = INK if i == 0 else ("#E2F3EF" if selected else "#F2F6F8")
                pdf.setFillColor(color(bg))
                pdf.rect(LEFT, y, LINE, height, fill=1, stroke=0)
            pdf.setFont("SansBold" if not i or selected else "Sans", size)
            pdf.setFillColor(color("#FFFFFF" if i == 0 else INK))
            x = LEFT
            for j, cell in enumerate(row):
                baseline = y + (height - size) / 2 + 1.7
                if j and not (row[0] and j == 1 and rows[0][1] == "Language"):
                    pdf.drawRightString(x + widths[j] - 6, baseline, cell)
                else:
                    pdf.drawString(x + 6, baseline, cell)
                x += widths[j]
        pdf.setStrokeColor(color(GRID))
        pdf.setLineWidth(0.65)
        pdf.line(LEFT, y, RIGHT, y)

    return len(rows) * height + 5, draw


def block(text, page, index, scale, plots):
    if text.startswith("|"):
        return grid(text, scale)
    if text.startswith("!["):
        key = re.search(r"figures/(\w+)\.svg", text)[1]
        plot = plots[key]
        ratio = min(scale, 1.0)
        extent = plot.height * ratio
        return extent + 5, lambda pdf, y: plot.draw(
            pdf, LEFT + LINE * (1 - ratio) / 2, y - extent, ratio
        )

    gap = 9.6
    size = 11.9
    leading = 1.30
    font, fill = "Serif", TEXT
    quote = text.startswith("> ")
    indent = 0
    hang = 0
    head = text.startswith("## ")
    before = 0
    if text.startswith("# "):
        text = text[2:]
        font, size, leading, gap, fill = "SerifBold", 34, 1.05, 2, INK
    elif page == 1 and index == 1:
        text = text.strip("*")
        font, size, gap, fill = "SerifBold", 18.5, 11, INK
    elif text == AUTHOR:
        font, size, gap, fill = "SansBold", 11.3, 2, TEAL
    elif text.startswith("Independent research"):
        font, size, gap, fill = "Sans", 9.5, 17, MUTED
    elif head:
        text = text[3:]
        font, size, leading, gap, fill = "SerifBold", 21.5, 1.13, 12, INK
        if page == 1:
            size, gap = 15.5, 5
    elif text.startswith("### "):
        text = text[4:].replace("  ", " ")
        font, size, gap, before, fill = "SansBold", 12.4, 5.8, 4, TEAL
    elif quote:
        text = "\n".join(s.removeprefix("> ").rstrip() for s in text.splitlines())
        size, fill, gap = 11.5, INK, 12
    elif text.startswith(("**Table ", "**Figure ", "**Authorship.", "[Code and")):
        font, size, fill, gap = "Sans", 9.65, MUTED, 11
    elif page == 10:
        size, leading, gap, indent, hang = 10.95, 1.19, 8.3, 21, -21
    elif page == 1:
        size, gap = 11.4, 10

    style = ParagraphStyle(
        "copy",
        fontName=font,
        fontSize=size * scale,
        leading=size * leading * scale,
        textColor=color(fill),
        leftIndent=indent,
        firstLineIndent=hang,
        allowWidows=0,
        allowOrphans=0,
    )
    box = Paragraph(inline(text), style)
    inset, pad = (12, 8) if quote else (0, 0)
    _, h = box.wrap(LINE - 2 * inset, HEIGHT)

    def draw(pdf, y):
        y -= before
        if quote:
            pdf.setFillColor(color("#EFF8F6"))
            pdf.rect(LEFT, y - h - 2 * pad, LINE, h + 2 * pad, fill=1, stroke=0)
            pdf.setFillColor(color(TEAL))
            pdf.rect(LEFT, y - h - 2 * pad, 2, h + 2 * pad, fill=1, stroke=0)
        box.drawOn(pdf, LEFT + inset, y - h - pad)

    return h + 2 * pad + (before + gap) * scale, draw


def fit_page(source, page, plots):
    parts = source.strip().split("\n\n")
    for step in range(106, 81, -1):
        scale = step / 100
        blocks = [block(s, page, i, scale, plots) for i, s in enumerate(parts)]
        if sum(h for h, _ in blocks) <= TOP - BOTTOM:
            return blocks, scale
    raise ValueError(f"Page {page} overflow")


def frame(pdf, page, count, head):
    pdf.setLineWidth(0.6)
    pdf.setStrokeColor(color(GRID))
    for y in (747, 46):
        pdf.line(LEFT, y, RIGHT, y)
    pdf.setFont("SansBold", 8.4)
    pdf.setFillColor(color(TEAL))
    pdf.drawString(LEFT, 756, "FONLUME 4")
    pdf.setFillColor(color(MUTED))
    pdf.setFont("Sans", 8.4)
    pdf.drawRightString(
        RIGHT, 756, "Speech recognition and text editing    /    Technical report"
    )
    pdf.drawString(LEFT, 30, "Davi Antonio de Oliveira     ·     December 2026")
    pdf.drawRightString(RIGHT, 30, f"{page}    /    {count}")
    anchor = f"section{page}"
    pdf.bookmarkPage(anchor)
    pdf.addOutlineEntry(head, anchor)


def render():
    fonts()
    plots = draw_figures()
    source = (ROOT / "paper.md").read_text(encoding="utf-8")
    pages = source.split("<!-- page -->")
    assert AUTHOR in pages[0] and len(pages) == 10
    output = ROOT / "paper.pdf"
    os.environ.setdefault(
        "SOURCE_DATE_EPOCH",
        str(int(datetime(2026, 12, 16, tzinfo=UTC).timestamp())),
    )
    pdf = Canvas(str(output), pagesize=(WIDTH, HEIGHT), pageCompression=1, invariant=1)
    pdf.setTitle(f"{TITLE}. {SUBTITLE}")
    pdf.setAuthor(AUTHOR)
    pdf.setSubject("Bilingual dictation, recurrence and error preservation")
    pdf.setCreator("FonLume research · reportlab")
    for page, source_page in enumerate(pages, 1):
        head = source_page.strip().splitlines()[0].lstrip("# ")
        frame(pdf, page, len(pages), head)
        blocks, scale = fit_page(source_page, page, plots)
        y = TOP
        for h, draw in blocks:
            draw(pdf, y)
            y -= h
        print(page, head, "scale", scale, "bottom", round(y))
        assert y >= BOTTOM
        pdf.showPage()
    pdf.save()
    reader = PdfReader(output)
    assert len(reader.pages) == len(pages)
    for page in reader.pages:
        assert len(page.extract_text()) > 600
    assert AUTHOR in reader.pages[0].extract_text()
    assert "[19]" in reader.pages[-1].extract_text()


if __name__ == "__main__":
    render()
