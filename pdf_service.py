"""Matn va kod fayllarini PDF hujjatga aylantirish xizmati."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from fpdf import FPDF

logger = logging.getLogger(__name__)

MAX_PDF_TEXT_CHARS = 200_000
LINE_HEIGHT = 4.5
FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
    "/system/fonts/DroidSansMono.ttf",
)


class _CodePDF(FPDF):
    """Sahifa raqamlari bilan kod hujjati."""

    def __init__(self, title: str, font_family: str) -> None:
        super().__init__(format="A4")
        self._doc_title = title
        self._font_family = font_family

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font(self._font_family, size=8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"{self.page_no()}-sahifa", align="C")


def find_unicode_font() -> str | None:
    """Unicode matnni qo'llab-quvvatlaydigan monospace shriftni topadi."""
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


def text_to_pdf(text: str, title: str = "Kod") -> bytes:
    """Matn yoki kodni A4 PDF baytlariga aylantiradi."""
    content = (text or "").strip("\n")[:MAX_PDF_TEXT_CHARS]
    font_path = find_unicode_font()

    pdf = _CodePDF(title, "Helvetica")
    pdf.set_auto_page_break(auto=True, margin=15)

    if font_path:
        pdf.add_font("CodeFont", "", font_path)
        family = "CodeFont"
        logger.debug("PDF uchun shrift: %s", font_path)
    else:
        family = "Helvetica"
        content = content.encode("latin-1", "replace").decode("latin-1")
        title = title.encode("latin-1", "replace").decode("latin-1")

    pdf._font_family = family
    pdf.add_page()

    pdf.set_font(family, size=14)
    pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(family, size=8)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(
        0,
        6,
        datetime.now().strftime("%Y-%m-%d %H:%M"),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)

    pdf.set_text_color(0, 0, 0)
    pdf.set_font(family, size=9)
    for raw_line in content.splitlines() or [""]:
        line = raw_line.expandtabs(4).rstrip()
        if not line:
            pdf.ln(LINE_HEIGHT)
            continue
        pdf.multi_cell(0, LINE_HEIGHT, line, new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())
