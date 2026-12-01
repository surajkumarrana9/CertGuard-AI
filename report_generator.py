"""
A4 PDF Forensic Audit Report Generator using FPDF2.

Generates a self-contained, in-memory executive PDF report containing:
- CertGuard-AI header & timestamp
- Document metadata (filename, format, resolution, SHA-256 digest)
- Overall Authenticity Score, Forensic Score (70%), OCR Score (30%), and Verdict badge
- Side-by-side embedded visual evidence (Original, ELA JET Heatmap, Hotspot Overlay)
- Extracted & validated academic fields table with confidence scores
- Hotspot telemetry summary, screening disclaimer, and academic attribution
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Dict, Tuple

from fpdf import FPDF
from fpdf.enums import XPos, YPos
from PIL import Image

import config
from forensics import ForensicsResult
from ocr_engine import OCRResult
from utils import DocumentPayload, FusionVerdict, format_file_size


def _safe_text(text: object) -> str:
    """Sanitize Unicode text for core PDF Latin-1 fonts."""
    s = str(text) if text is not None else ""
    replacements = {
        "\u2013": "-",
        "\u2014": "--",
        "\u2022": "*",
        "\u00b2": "^2",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2265": ">=",
        "\u2264": "<=",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", "replace").decode("latin-1")


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """Convert #RRGGBB hex string into an (R, G, B) tuple."""
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (56, 189, 248)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _image_to_jpeg_stream(image: Image.Image, max_width: int = 1400) -> io.BytesIO:
    """Convert PIL Image to an in-memory JPEG BytesIO stream sized for PDF embedding."""
    rgb = image.convert("RGB")
    if rgb.width > max_width:
        scale = max_width / float(rgb.width)
        rgb = rgb.resize(
            (max_width, max(1, int(round(rgb.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=92)
    buf.seek(0)
    return buf


class _AuditPDF(FPDF):
    """Custom A4 FPDF2 document with branded header and footer."""

    def header(self) -> None:
        self.set_fill_color(11, 15, 25)
        self.rect(0, 0, 210, 22, style="F")

        self.set_xy(12, 5)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(56, 189, 248)
        self.cell(
            95,
            6,
            "CERTGUARD-AI  |  FORENSIC AUDIT REPORT",
            new_x=XPos.RIGHT,
            new_y=YPos.TOP,
        )

        self.set_font("Helvetica", "", 8)
        self.set_text_color(203, 213, 225)
        self.cell(
            91,
            6,
            _safe_text(f"v{config.APP_VERSION}  |  100% In-Memory Screening"),
            align="R",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

        self.set_x(12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(148, 163, 184)
        self.cell(
            186,
            5,
            _safe_text(
                "AI-Based Academic Certificate Verification & Digital Image Forensics"
            ),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_draw_color(56, 189, 248)
        self.set_line_width(0.4)
        self.line(12, 22, 198, 22)
        self.ln(6)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_draw_color(203, 213, 225)
        self.set_line_width(0.2)
        self.line(12, self.get_y(), 198, self.get_y())
        self.set_font("Helvetica", "", 7.5)
        self.set_text_color(100, 116, 139)
        self.cell(
            140,
            6,
            _safe_text(
                "Developed by Suraj Kumar Rana & Krishna Mahto | Dept. of CSE, "
                "Sarala Birla University, Ranchi"
            ),
            new_x=XPos.RIGHT,
            new_y=YPos.TOP,
        )
        self.cell(46, 6, f"Page {self.page_no()}/{{nb}}", align="R")


def generate_audit_pdf(
    doc_payload: DocumentPayload,
    forensics_res: ForensicsResult,
    ocr_res: OCRResult,
    verdict: FusionVerdict,
    generated_at: datetime | None = None,
) -> bytes:
    """
    Build the complete A4 PDF Forensic Audit Report in memory and return raw PDF bytes.
    """
    ts = generated_at or datetime.now()
    timestamp_str = ts.strftime("%Y-%m-%d %H:%M:%S")

    pdf = _AuditPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(12, 26, 12)
    pdf.add_page()

    # -------------------------------------------------------------------------
    # Section 1: Verdict Banner & Score Summary
    # -------------------------------------------------------------------------
    vr, vg, vb = _hex_to_rgb(verdict.verdict_color)

    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(203, 213, 225)
    pdf.rect(12, pdf.get_y(), 186, 26, style="DF")

    banner_y = pdf.get_y()
    pdf.set_xy(15, banner_y + 3)
    pdf.set_font("Helvetica", "B", 8.2)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(
        52, 5, "OVERALL AUTHENTICITY SCORE", new_x=XPos.RIGHT, new_y=YPos.TOP
    )

    pdf.set_xy(68, banner_y + 3)
    pdf.cell(
        51, 5, "FORENSIC INTEGRITY (70%)", new_x=XPos.RIGHT, new_y=YPos.TOP
    )

    pdf.set_xy(120, banner_y + 3)
    pdf.cell(45, 5, "OCR CONFIDENCE (30%)", new_x=XPos.RIGHT, new_y=YPos.TOP)

    # Verdict Pill Badge on top right (no overlap with OCR label)
    pdf.set_fill_color(vr, vg, vb)
    pdf.set_xy(167, banner_y + 4)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(28, 8, _safe_text(verdict.verdict_label), align="C", fill=True)

    # Numeric KPI values
    pdf.set_xy(15, banner_y + 9)
    pdf.set_font("Helvetica", "B", 15.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(
        52, 8, f"{verdict.overall_score:.1f}%", new_x=XPos.RIGHT, new_y=YPos.TOP
    )

    pdf.set_xy(68, banner_y + 9)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(
        51,
        8,
        f"{verdict.forensic_score:.1f}% ({forensics_res.hotspot_count} hotspots)",
        new_x=XPos.RIGHT,
        new_y=YPos.TOP,
    )

    pdf.set_xy(120, banner_y + 9)
    pdf.set_font("Helvetica", "B", 12.5)
    pdf.cell(
        45, 8, f"{verdict.ocr_score:.1f}%", new_x=XPos.RIGHT, new_y=YPos.TOP
    )

    pdf.set_xy(15, banner_y + 18)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(
        180,
        5,
        _safe_text(f"Assessment: {verdict.verdict_description}"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_y(banner_y + 30)

    # -------------------------------------------------------------------------
    # Section 2: Document & Cryptographic Integrity Metadata
    # -------------------------------------------------------------------------
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(
        186,
        6,
        "1. Document & Cryptographic Metadata",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    meta_rows: Tuple[Tuple[str, str], ...] = (
        ("Audit Timestamp", timestamp_str),
        ("Source Filename", doc_payload.filename),
        (
            "Format / Size",
            f"{doc_payload.detected_format}  |  {format_file_size(doc_payload.size_bytes)}  |  "
            f"Pages: {doc_payload.page_count}",
        ),
        ("Analyzed Resolution", f"{doc_payload.width} x {doc_payload.height} px"),
        ("SHA-256 Digest", doc_payload.sha256_hash),
    )
    pdf.set_font("Helvetica", "", 8.5)
    for label, val in meta_rows:
        is_sha = label == "SHA-256 Digest"
        pdf.set_fill_color(248, 250, 252)
        pdf.set_text_color(51, 65, 85)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(42, 6, _safe_text(label), border=1, fill=True)
        pdf.set_font("Courier" if is_sha else "Helvetica", "", 7.8 if is_sha else 8.2)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(
            144,
            6,
            val if is_sha else _safe_text(val),
            border=1,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

    pdf.ln(4)

    # -------------------------------------------------------------------------
    # Section 3: Large Side-by-Side Visual Forensic Evidence (2x2 Grid)
    # -------------------------------------------------------------------------
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(
        186,
        6,
        "2. Visual Forensic Evidence (Original vs. ELA Heatmap vs. Hotspot Overlay)",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    col_w = 91.0
    gap = 4.0
    aspect = doc_payload.height / max(1, doc_payload.width)
    img_h = min(68.0, max(44.0, col_w * aspect))

    def _draw_evidence_panel(x_pos: float, top_y: float, title: str, img: Image.Image) -> None:
        pdf.set_xy(x_pos, top_y)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_text_color(51, 65, 85)
        pdf.cell(col_w, 5, title, align="C")

        box_y = top_y + 5.2
        pdf.set_draw_color(148, 163, 184)
        pdf.set_fill_color(248, 250, 252)
        pdf.rect(x_pos, box_y, col_w, img_h, style="DF")

        # Preserve aspect ratio cleanly inside the frame
        max_inner_w = col_w - 1.2
        max_inner_h = img_h - 1.2
        if (max_inner_w * aspect) <= max_inner_h:
            draw_w = max_inner_w
            draw_h = max_inner_w * aspect
        else:
            draw_h = max_inner_h
            draw_w = max_inner_h / max(0.01, aspect)
        offset_x = x_pos + (col_w - draw_w) / 2.0
        offset_y = box_y + (img_h - draw_h) / 2.0
        pdf.image(
            _image_to_jpeg_stream(img),
            x=offset_x,
            y=offset_y,
            w=draw_w,
            h=draw_h,
        )

    row1_y = pdf.get_y() + 1.0
    _draw_evidence_panel(12.0, row1_y, "Original Certificate", forensics_res.original_image)
    _draw_evidence_panel(
        12.0 + col_w + gap,
        row1_y,
        "ELA COLORMAP_JET Heatmap",
        forensics_res.heatmap_image,
    )

    row2_y = row1_y + 5.2 + img_h + 4.0
    _draw_evidence_panel(
        12.0,
        row2_y,
        "Hotspot Bounding-Box Overlay",
        forensics_res.overlay_image,
    )

    # Diagnostic Summary Card beside Hotspot Overlay
    stat_x = 12.0 + col_w + gap
    pdf.set_xy(stat_x, row2_y)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(col_w, 5, "ELA Diagnostic Telemetry & Legend", align="C")

    stat_box_y = row2_y + 5.2
    pdf.set_draw_color(203, 213, 225)
    pdf.set_fill_color(248, 250, 252)
    pdf.rect(stat_x, stat_box_y, col_w, img_h, style="DF")

    diag_lines = (
        ("Re-compression Quality", f"JPEG Q = {config.ELA_JPEG_QUALITY}"),
        ("ELA Mean / Std Dev", f"{forensics_res.ela_mean:.3f}  /  {forensics_res.ela_std:.3f}"),
        ("Adaptive Threshold", f"{forensics_res.adaptive_threshold:.3f} (floor 8.50)"),
        ("Detected Hotspots", f"{forensics_res.hotspot_count} region(s)"),
        ("Tampered Area Ratio", f"{forensics_res.tampered_area_ratio * 100:.3f}%"),
        ("Score Contributions", f"Forensic +{verdict.forensic_contribution:.1f}  |  OCR +{verdict.ocr_contribution:.1f}"),
    )
    cursor_y = stat_box_y + 4.5
    for k, v in diag_lines:
        pdf.set_xy(stat_x + 4, cursor_y)
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(71, 85, 105)
        pdf.cell(38, 5.5, _safe_text(k))
        pdf.set_font("Courier", "B", 8)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(col_w - 46, 5.5, _safe_text(v), align="R")
        cursor_y += 6.2

    pdf.set_xy(stat_x + 4, stat_box_y + img_h - 13)
    pdf.set_font("Helvetica", "I", 7.6)
    pdf.set_text_color(71, 85, 105)
    pdf.multi_cell(
        col_w - 8,
        4.0,
        _safe_text(
            "Heatmap Legend: Blue/Cyan = uniform compression residuals; "
            "Yellow/Red + Crimson boxes = localized high-frequency tampering anomalies."
        ),
    )

    # Start Page 2 cleanly for OCR Table, Hotspot Telemetry & Disclaimer
    pdf.add_page()

    # -------------------------------------------------------------------------
    # Section 4: Extracted & Domain-Validated Academic Fields
    # -------------------------------------------------------------------------
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(
        186,
        6,
        "3. Extracted & Validated Academic Fields (EasyOCR)",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    col_widths = (46, 74, 24, 22, 20)
    headers = ("Academic Field", "Extracted Value", "Conf.", "Status", "Weight")
    pdf.set_fill_color(15, 23, 42)
    pdf.set_text_color(248, 250, 252)
    pdf.set_font("Helvetica", "B", 8.5)
    for w, h_txt in zip(col_widths, headers):
        pdf.cell(w, 6.5, h_txt, border=1, align="C" if w < 30 else "L", fill=True)
    pdf.ln()

    status_colors: Dict[str, Tuple[int, int, int]] = {
        "VALID": (16, 185, 129),
        "CHECK": (245, 158, 11),
        "NOT FOUND": (239, 68, 68),
    }

    pdf.set_font("Helvetica", "", 8.2)
    for row_idx, fld in enumerate(ocr_res.fields):
        bg = (248, 250, 252) if row_idx % 2 == 0 else (255, 255, 255)
        pdf.set_fill_color(*bg)
        pdf.set_text_color(15, 23, 42)

        val_text = fld.value if fld.value else "Not Detected"
        if len(val_text) > 42:
            val_text = val_text[:39] + "..."
        conf_text = f"{fld.confidence_pct:.1f}%" if fld.status != "NOT FOUND" else "-"
        wt_text = "20%" if fld.status == "VALID" else ("10%" if fld.status == "CHECK" else "0%")

        pdf.cell(col_widths[0], 6, _safe_text(fld.field_name), border=1, fill=True)
        pdf.cell(col_widths[1], 6, _safe_text(val_text), border=1, fill=True)
        pdf.cell(col_widths[2], 6, conf_text, border=1, align="C", fill=True)

        sr, sg, sb = status_colors.get(fld.status, (71, 85, 105))
        pdf.set_text_color(sr, sg, sb)
        pdf.set_font("Helvetica", "B", 8)
        pdf.cell(col_widths[3], 6, _safe_text(fld.status), border=1, align="C", fill=True)

        pdf.set_text_color(15, 23, 42)
        pdf.set_font("Helvetica", "", 8.2)
        pdf.cell(col_widths[4], 6, wt_text, border=1, align="C", fill=True)
        pdf.ln()

    pdf.ln(3)

    # -------------------------------------------------------------------------
    # Section 5: Hotspot Breakdown (if any) & Screening Disclaimer
    # -------------------------------------------------------------------------
    if forensics_res.hotspots:
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(
            186,
            6,
            "4. Detected Forensic Hotspot Telemetry (Top 6)",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.set_fill_color(30, 41, 59)
        pdf.set_text_color(248, 250, 252)
        pdf.set_font("Helvetica", "B", 8)
        hs_widths = (22, 64, 34, 33, 33)
        for w, h_txt in zip(
            hs_widths,
            ("ID", "Bounding Box (x, y, w, h)", "Area (px^2)", "Mean ELA", "Peak ELA"),
        ):
            pdf.cell(w, 6, h_txt, border=1, align="C", fill=True)
        pdf.ln()

        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(15, 23, 42)
        for hs in forensics_res.hotspots[:6]:
            pdf.cell(hs_widths[0], 5.5, f"#{hs.hotspot_id}", border=1, align="C")
            pdf.cell(
                hs_widths[1],
                5.5,
                f"({hs.x}, {hs.y}, {hs.width}, {hs.height})",
                border=1,
                align="C",
            )
            pdf.cell(hs_widths[2], 5.5, f"{hs.area_px}", border=1, align="C")
            pdf.cell(hs_widths[3], 5.5, f"{hs.mean_intensity:.2f}", border=1, align="C")
            pdf.cell(hs_widths[4], 5.5, f"{hs.max_intensity:.2f}", border=1, align="C")
            pdf.ln()
        pdf.ln(3)

    # Screening Disclaimer & Academic Credits Box
    pdf.set_fill_color(254, 249, 195)
    pdf.set_draw_color(234, 179, 8)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(113, 63, 18)
    pdf.multi_cell(
        186,
        4.5,
        _safe_text(
            "SCREENING DISCLAIMER: CertGuard-AI performs automated Error Level Analysis (ELA) "
            "and OCR-based consistency screening in memory. Results are probabilistic indicators "
            "of localized re-compression or text anomalies and should be corroborated with the "
            "issuing university registry before formal disciplinary or legal decisions.\n"
            f"Developers: {', '.join(config.DEVELOPERS)} | {config.PROGRAM_INSTITUTION} | "
            f"Guided by: {config.GUIDE_NAME}"
        ),
        border=1,
        fill=True,
    )

    return bytes(pdf.output())
