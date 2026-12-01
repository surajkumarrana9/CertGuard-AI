"""
Programmatic Diverse Certificate & Marksheet Dataset Builder for CertGuard-AI.

Generates at least 20 genuine and 20 forged/tampered academic certificates,
marksheets, provisional degree certificates, and internship certificates across
`.jpg`, `.png`, and `.pdf` formats in:
  - test_dataset/genuine/
  - test_dataset/fake/

Every generated file is strictly < 10 MB, carries valid magic-byte headers,
and passes `utils.ingest_document` security checks.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import config
from utils import ingest_document

DATASET_ROOT = Path(__file__).resolve().parent / "test_dataset"
GENUINE_DIR = DATASET_ROOT / "genuine"
FAKE_DIR = DATASET_ROOT / "fake"


@dataclass(frozen=True)
class CertificateSpec:
    """Metadata describing a synthetic certificate/marksheet instance."""

    slug: str
    layout: str  # "marksheet", "provisional", "internship", "semester_grid"
    fmt: str  # "jpg", "png", "pdf"
    institution: str
    city: str
    student_name: str
    roll_no: str
    course: str
    cgpa: str
    percentage: str
    marks_fraction: str
    issue_date: str
    palette_idx: int


PALETTES: Tuple[Dict[str, Tuple[int, int, int]], ...] = (
    {
        "bg": (250, 248, 241),
        "primary": (22, 42, 74),
        "accent": (176, 138, 62),
        "row_alt": (242, 238, 226),
        "ink": (17, 24, 39),
        "muted": (75, 85, 99),
    },
    {
        "bg": (246, 250, 253),
        "primary": (15, 58, 92),
        "accent": (14, 116, 144),
        "row_alt": (235, 243, 249),
        "ink": (15, 23, 42),
        "muted": (71, 85, 105),
    },
    {
        "bg": (252, 249, 246),
        "primary": (88, 28, 38),
        "accent": (180, 125, 45),
        "row_alt": (246, 239, 233),
        "ink": (24, 24, 27),
        "muted": (82, 82, 91),
    },
    {
        "bg": (246, 251, 248),
        "primary": (17, 66, 50),
        "accent": (18, 128, 92),
        "row_alt": (234, 245, 239),
        "ink": (17, 24, 39),
        "muted": (75, 85, 99),
    },
)


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Load a crisp TrueType font across Windows and Linux systems."""
    candidates = (
        [
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/calibrib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for font_path in candidates:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover
        return ImageFont.load_default()


def _draw_seal(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    primary: Tuple[int, int, int],
    accent: Tuple[int, int, int],
    label_top: str = "VERIFIED",
    label_bottom: str = "REGISTRAR",
) -> None:
    """Draw a vector institutional stamp/seal."""
    f_seal = _load_font(16, bold=True)
    draw.ellipse([cx - 56, cy - 56, cx + 56, cy + 56], outline=primary, width=3)
    draw.ellipse([cx - 45, cy - 45, cx + 45, cy + 45], outline=accent, width=2)
    draw.text((cx, cy - 10), label_top, fill=primary, font=f_seal, anchor="mm")
    draw.text((cx, cy + 12), label_bottom, fill=accent, font=f_seal, anchor="mm")


def _render_marksheet_layout(
    spec: CertificateSpec,
) -> Tuple[Image.Image, Dict[str, Tuple[int, int, int, int]]]:
    """Layout A: Consolidated Grade Statement / Marksheet (1400x990)."""
    w, h = 1400, 990
    pal = PALETTES[spec.palette_idx % len(PALETTES)]
    img = Image.new("RGB", (w, h), pal["bg"])
    draw = ImageDraw.Draw(img)

    draw.rectangle([26, 26, w - 26, h - 26], outline=pal["primary"], width=5)
    draw.rectangle([38, 38, w - 38, h - 38], outline=pal["accent"], width=2)
    draw.rectangle([40, 40, w - 40, 162], fill=pal["primary"])

    f_univ = _load_font(36, bold=True)
    f_sub = _load_font(20, bold=False)
    f_title = _load_font(29, bold=True)
    f_lbl = _load_font(23, bold=True)
    f_val = _load_font(24, bold=False)
    f_tbl = _load_font(19, bold=False)

    draw.text((w // 2, 80), spec.institution.upper(), fill=(255, 255, 255), font=f_univ, anchor="mm")
    draw.text((w // 2, 126), f"OFFICE OF THE CONTROLLER OF EXAMINATIONS  |  {spec.city.upper()}", fill=(235, 214, 154), font=f_sub, anchor="mm")
    draw.text((w // 2, 208), "CONSOLIDATED STATEMENT OF GRADES", fill=pal["primary"], font=f_title, anchor="mm")
    draw.line([(260, 234), (w - 260, 234)], fill=pal["accent"], width=3)

    rows = [
        ("name", "Student Name", spec.student_name),
        ("roll", "Roll / Enrollment Number", spec.roll_no),
        ("course", "Course / Program", spec.course),
        ("cgpa", "CGPA", spec.cgpa),
        ("date", "Date of Issue", spec.issue_date),
    ]
    field_boxes: Dict[str, Tuple[int, int, int, int]] = {}
    y = 266
    row_h = 66
    for idx, (key, lbl, val) in enumerate(rows):
        fill = pal["row_alt"] if idx % 2 == 0 else (255, 255, 255)
        draw.rectangle([100, y, w - 100, y + row_h - 6], fill=fill, outline=(210, 208, 198), width=1)
        draw.text((130, y + 17), f"{lbl} :", fill=pal["primary"], font=f_lbl)
        draw.text((510, y + 17), val, fill=pal["ink"], font=f_val)
        field_boxes[key] = (500, y + 6, 1140, y + row_h - 10)
        y += row_h

    # Subject summary strip
    y += 18
    draw.rectangle([100, y, w - 100, y + 40], fill=pal["primary"])
    draw.text((130, y + 10), "CORE SUBJECTS", fill=(255, 255, 255), font=f_tbl)
    draw.text((760, y + 10), "CREDITS", fill=(255, 255, 255), font=f_tbl)
    draw.text((960, y + 10), "GRADE", fill=(255, 255, 255), font=f_tbl)
    draw.text((1140, y + 10), "STATUS", fill=(255, 255, 255), font=f_tbl)

    subjects = (
        ("CS-501  Advanced Algorithms & Complexity", "4.0", "A+", "PASS"),
        ("CS-502  Machine Learning & Image Forensics", "4.0", "A+", "PASS"),
        ("CS-503  Distributed Cloud Systems", "4.0", "A", "PASS"),
    )
    for s_idx, (subj, cred, grd, st) in enumerate(subjects):
        sy = y + 40 + s_idx * 42
        s_bg = pal["row_alt"] if s_idx % 2 == 0 else (255, 255, 255)
        draw.rectangle([100, sy, w - 100, sy + 42], fill=s_bg, outline=(210, 208, 198), width=1)
        draw.text((130, sy + 10), subj, fill=pal["ink"], font=f_tbl)
        draw.text((780, sy + 10), cred, fill=pal["ink"], font=f_tbl)
        draw.text((980, sy + 10), grd, fill=pal["primary"], font=f_tbl)
        draw.text((1145, sy + 10), st, fill=(16, 125, 85), font=f_tbl)

    _draw_seal(draw, 220, 868, pal["primary"], pal["accent"])
    draw.line([(960, 880), (1260, 880)], fill=pal["primary"], width=2)
    draw.text((1110, 902), "Controller of Examinations", fill=pal["muted"], font=f_tbl, anchor="mm")
    return img, field_boxes


def _render_provisional_layout(
    spec: CertificateSpec,
) -> Tuple[Image.Image, Dict[str, Tuple[int, int, int, int]]]:
    """Layout B: Formal Provisional Degree Certificate (1400x990)."""
    w, h = 1400, 990
    pal = PALETTES[spec.palette_idx % len(PALETTES)]
    img = Image.new("RGB", (w, h), pal["bg"])
    draw = ImageDraw.Draw(img)

    draw.rectangle([30, 30, w - 30, h - 30], outline=pal["accent"], width=6)
    draw.rectangle([46, 46, w - 46, h - 46], outline=pal["primary"], width=2)

    f_univ = _load_font(40, bold=True)
    f_city = _load_font(21, bold=False)
    f_banner = _load_font(34, bold=True)
    f_body = _load_font(25, bold=False)
    f_bold = _load_font(27, bold=True)
    f_small = _load_font(20, bold=False)

    draw.text((w // 2, 108), spec.institution.upper(), fill=pal["primary"], font=f_univ, anchor="mm")
    draw.text((w // 2, 152), f"{spec.city}  |  RECOGNIZED UNDER UGC ACT", fill=pal["muted"], font=f_city, anchor="mm")

    draw.rectangle([340, 198, w - 340, 260], fill=pal["primary"])
    draw.text((w // 2, 229), "PROVISIONAL DEGREE CERTIFICATE", fill=(255, 255, 255), font=f_banner, anchor="mm")

    draw.text((w // 2, 326), "This is to certify that", fill=pal["muted"], font=f_body, anchor="mm")
    draw.text((w // 2, 386), spec.student_name.upper(), fill=pal["primary"], font=_load_font(34, bold=True), anchor="mm")
    draw.line([(360, 412), (w - 360, 412)], fill=pal["accent"], width=2)

    draw.text((w // 2, 462), f"Enrollment No: {spec.roll_no}", fill=pal["ink"], font=f_bold, anchor="mm")
    draw.text((w // 2, 524), "has successfully completed all prescribed requirements for the award of", fill=pal["muted"], font=f_body, anchor="mm")
    draw.text((w // 2, 584), spec.course, fill=pal["primary"], font=f_bold, anchor="mm")
    draw.text((w // 2, 646), f"with CGPA: {spec.cgpa}  (Aggregate: {spec.percentage})", fill=pal["ink"], font=f_bold, anchor="mm")
    draw.text((w // 2, 712), f"Date of Issue: {spec.issue_date}", fill=pal["muted"], font=f_body, anchor="mm")

    field_boxes = {
        "name": (370, 355, 1030, 410),
        "roll": (430, 440, 970, 488),
        "course": (280, 560, 1120, 610),
        "cgpa": (380, 622, 1020, 672),
    }

    _draw_seal(draw, 250, 845, pal["primary"], pal["accent"], "OFFICIAL", "SEAL")
    draw.line([(920, 855), (1240, 855)], fill=pal["primary"], width=2)
    draw.text((1080, 882), "Registrar & Vice-Chancellor", fill=pal["muted"], font=f_small, anchor="mm")
    return img, field_boxes


def _render_internship_layout(
    spec: CertificateSpec,
) -> Tuple[Image.Image, Dict[str, Tuple[int, int, int, int]]]:
    """Layout C: Technical / Corporate Internship Certificate (1400x990)."""
    w, h = 1400, 990
    pal = PALETTES[spec.palette_idx % len(PALETTES)]
    img = Image.new("RGB", (w, h), (249, 251, 254))
    draw = ImageDraw.Draw(img)

    # Left vertical accent panel
    draw.rectangle([0, 0, 125, h], fill=pal["primary"])
    draw.rectangle([125, 0, 142, h], fill=pal["accent"])

    f_org = _load_font(34, bold=True)
    f_title = _load_font(38, bold=True)
    f_lbl = _load_font(22, bold=True)
    f_val = _load_font(25, bold=False)
    f_small = _load_font(20, bold=False)

    draw.text((210, 88), spec.institution.upper(), fill=pal["primary"], font=f_org)
    draw.text((210, 134), f"{spec.city}  •  INDUSTRY & RESEARCH FELLOWSHIP", fill=pal["muted"], font=f_small)
    draw.text((210, 212), "CERTIFICATE OF INTERNSHIP", fill=pal["accent"], font=f_title)
    draw.line([(210, 262), (1280, 262)], fill=(203, 213, 225), width=2)

    fields = [
        ("name", "Candidate Name", spec.student_name),
        ("roll", "Student ID / Roll No", spec.roll_no),
        ("course", "Program", spec.course),
        ("percentage", "Evaluation Score", spec.percentage),
        ("date", "Issued On", spec.issue_date),
    ]
    field_boxes: Dict[str, Tuple[int, int, int, int]] = {}
    y = 315
    for idx, (key, lbl, val) in enumerate(fields):
        bg = (241, 245, 249) if idx % 2 == 0 else (255, 255, 255)
        draw.rectangle([210, y, 1290, y + 66], fill=bg, outline=(226, 232, 240), width=1)
        draw.text((238, y + 19), f"{lbl} :", fill=pal["primary"], font=f_lbl)
        draw.text((590, y + 18), val, fill=pal["ink"], font=f_val)
        field_boxes[key] = (580, y + 6, 1220, y + 60)
        y += 80

    _draw_seal(draw, 330, 845, pal["primary"], pal["accent"], "CERTIFIED", "MENTOR")
    draw.line([(920, 855), (1260, 855)], fill=pal["primary"], width=2)
    draw.text((1090, 882), "Director of Engineering", fill=pal["muted"], font=f_small, anchor="mm")
    return img, field_boxes


def _render_semester_grid_layout(
    spec: CertificateSpec,
) -> Tuple[Image.Image, Dict[str, Tuple[int, int, int, int]]]:
    """Layout D: Portrait Statement of Marks (1120x1480)."""
    w, h = 1120, 1480
    pal = PALETTES[spec.palette_idx % len(PALETTES)]
    img = Image.new("RGB", (w, h), pal["bg"])
    draw = ImageDraw.Draw(img)

    draw.rectangle([28, 28, w - 28, h - 28], outline=pal["primary"], width=4)
    draw.rectangle([40, 40, w - 40, h - 40], outline=pal["accent"], width=2)

    f_univ = _load_font(33, bold=True)
    f_sub = _load_font(21, bold=False)
    f_title = _load_font(27, bold=True)
    f_lbl = _load_font(22, bold=True)
    f_val = _load_font(22, bold=False)
    f_tbl = _load_font(19, bold=False)

    draw.text((w // 2, 96), spec.institution.upper(), fill=pal["primary"], font=f_univ, anchor="mm")
    draw.text((w // 2, 138), f"EXAMINATION DEPARTMENT  |  {spec.city.upper()}", fill=pal["muted"], font=f_sub, anchor="mm")
    draw.line([(120, 174), (w - 120, 174)], fill=pal["primary"], width=3)
    draw.text((w // 2, 214), "STATEMENT OF SEMESTER MARKS", fill=pal["accent"], font=f_title, anchor="mm")

    info = [
        ("name", "Student Name", spec.student_name),
        ("roll", "Roll Number", spec.roll_no),
        ("course", "Course / Program", spec.course),
        ("marks", "Total Marks", spec.marks_fraction),
        ("percentage", "Percentage", spec.percentage),
        ("date", "Date of Issue", spec.issue_date),
    ]
    field_boxes: Dict[str, Tuple[int, int, int, int]] = {}
    y = 270
    for idx, (key, lbl, val) in enumerate(info):
        bg = pal["row_alt"] if idx % 2 == 0 else (255, 255, 255)
        draw.rectangle([88, y, w - 88, y + 60], fill=bg, outline=(205, 205, 198), width=1)
        draw.text((112, y + 17), f"{lbl} :", fill=pal["primary"], font=f_lbl)
        draw.text((400, y + 17), val, fill=pal["ink"], font=f_val)
        field_boxes[key] = (390, y + 6, w - 120, y + 54)
        y += 68

    # Marks grid
    y += 28
    draw.rectangle([88, y, w - 88, y + 44], fill=pal["primary"])
    draw.text((116, y + 12), "PAPER CODE & TITLE", fill=(255, 255, 255), font=f_tbl)
    draw.text((730, y + 12), "MAX", fill=(255, 255, 255), font=f_tbl)
    draw.text((870, y + 12), "OBTAINED", fill=(255, 255, 255), font=f_tbl)

    papers = (
        ("MCA-301  Compiler & Automata Theory", "100", "86"),
        ("MCA-302  Database Engineering", "100", "89"),
        ("MCA-303  Computer Vision & Forensics", "100", "91"),
        ("MCA-304  Software Architecture", "100", "84"),
        ("MCA-305  Project & Seminar Lab", "100", "92"),
    )
    for p_idx, (title, mx, obt) in enumerate(papers):
        py = y + 44 + p_idx * 48
        bg = pal["row_alt"] if p_idx % 2 == 0 else (255, 255, 255)
        draw.rectangle([88, py, w - 88, py + 48], fill=bg, outline=(205, 205, 198), width=1)
        draw.text((116, py + 13), title, fill=pal["ink"], font=f_tbl)
        draw.text((738, py + 13), mx, fill=pal["muted"], font=f_tbl)
        draw.text((896, py + 13), obt, fill=pal["primary"], font=f_tbl)

    _draw_seal(draw, 220, 1285, pal["primary"], pal["accent"])
    draw.line([(680, 1300), (990, 1300)], fill=pal["primary"], width=2)
    draw.text((835, 1326), "Dean of Academics", fill=pal["muted"], font=f_tbl, anchor="mm")
    return img, field_boxes


def _render_spec_to_image(
    spec: CertificateSpec,
) -> Tuple[Image.Image, Dict[str, Tuple[int, int, int, int]]]:
    """Dispatch certificate spec to its distinct layout renderer."""
    if spec.layout == "marksheet":
        return _render_marksheet_layout(spec)
    if spec.layout == "provisional":
        return _render_provisional_layout(spec)
    if spec.layout == "internship":
        return _render_internship_layout(spec)
    return _render_semester_grid_layout(spec)


def _encode_genuine_bytes(spec: CertificateSpec) -> bytes:
    """Encode a genuine certificate in .jpg, .png, or native vector .pdf format."""
    if spec.fmt == "pdf":
        # Genuine vector PDF rendered cleanly with PyMuPDF
        doc = fitz.open()
        page = doc.new_page(width=842, height=595)  # Landscape A4
        pal = PALETTES[spec.palette_idx % len(PALETTES)]
        p_norm = tuple(c / 255.0 for c in pal["primary"])
        a_norm = tuple(c / 255.0 for c in pal["accent"])
        bg_norm = tuple(c / 255.0 for c in pal["bg"])

        page.draw_rect(fitz.Rect(16, 16, 826, 579), color=p_norm, fill=bg_norm, width=2.5)
        page.draw_rect(fitz.Rect(24, 24, 818, 571), color=a_norm, width=1.0)
        page.draw_rect(fitz.Rect(24, 24, 818, 102), color=p_norm, fill=p_norm)

        page.insert_text((48, 58), spec.institution.upper(), fontsize=20, color=(1, 1, 1), fontname="helv")
        page.insert_text((48, 82), f"OFFICE OF EXAMINATIONS  |  {spec.city.upper()}", fontsize=11, color=(0.92, 0.84, 0.60), fontname="helv")
        page.insert_text((48, 146), "OFFICIAL ACADEMIC CERTIFICATE", fontsize=17, color=p_norm, fontname="hebo")

        lines = [
            f"Student Name: {spec.student_name}",
            f"Roll / Enrollment Number: {spec.roll_no}",
            f"Course / Program: {spec.course}",
            f"CGPA: {spec.cgpa}",
            f"Percentage: {spec.percentage}",
            f"Date of Issue: {spec.issue_date}",
        ]
        y_pos = 205
        for idx, text_line in enumerate(lines):
            if idx % 2 == 0:
                page.draw_rect(fitz.Rect(48, y_pos - 18, 790, y_pos + 12), fill=(0.94, 0.95, 0.97))
            page.insert_text((62, y_pos), text_line, fontsize=14, color=(0.1, 0.14, 0.22), fontname="helv")
            y_pos += 44

        page.insert_text((560, 520), "Authorized Registrar", fontsize=11, color=(0.3, 0.35, 0.42), fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()
        return pdf_bytes

    img, _ = _render_spec_to_image(spec)
    buf = io.BytesIO()
    if spec.fmt == "png":
        img.save(buf, format="PNG")
    else:
        img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _encode_image_as_pdf(img: Image.Image) -> bytes:
    """Wrap a PIL image into a valid PDF document via PyMuPDF."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=98, subsampling=0)
    img_bytes = buf.getvalue()

    doc = fitz.open()
    page = doc.new_page(width=img.width * 0.75, height=img.height * 0.75)
    page.insert_image(page.rect, stream=img_bytes)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _apply_tampering(
    base_img: Image.Image,
    field_boxes: Dict[str, Tuple[int, int, int, int]],
    tamper_mode: str,
    seed: int,
    spec: CertificateSpec,
) -> Image.Image:
    """
    Apply realistic digital forgery techniques:
      - 'editor_alter': Overwrite Student Name / Roll / CGPA on a compressed Q=72 scan
      - 'copy_paste': Splice a mismatched-noise/sharpened block over grade/roll region
      - 'resave_compress': Localized sharpen + double-compression + altered text block
    """
    # Simulate original scanned/downloaded document at Q=72
    orig_buf = io.BytesIO()
    base_img.save(orig_buf, format="JPEG", quality=72)
    orig_buf.seek(0)
    with Image.open(orig_buf) as comp:
        comp.load()
        forged = comp.convert("RGB")

    draw = ImageDraw.Draw(forged)
    rng = np.random.default_rng(seed)
    f_val = _load_font(25, bold=True)
    pal = PALETTES[spec.palette_idx % len(PALETTES)]

    target_boxes: List[Tuple[int, int, int, int]] = []

    if tamper_mode == "editor_alter":
        if "name" in field_boxes:
            x1, y1, x2, y2 = field_boxes["name"]
            patch_w = min(x2 - x1, 410)
            box = (x1 + 8, y1 + 2, x1 + patch_w, y2 - 2)
            bg_col = forged.getpixel((min(forged.width - 1, box[2] + 6), (box[1] + box[3]) // 2))
            draw.rectangle(box, fill=bg_col)
            draw.text((box[0] + 6, (box[1] + box[3]) // 2), "ROHIT RAJVANSH", fill=(10, 15, 25), font=f_val, anchor="lm")
            target_boxes.append(box)

        score_key = "cgpa" if "cgpa" in field_boxes else ("percentage" if "percentage" in field_boxes else "marks")
        if score_key in field_boxes:
            x1, y1, x2, y2 = field_boxes[score_key]
            patch_w = min(x2 - x1, 260)
            box = (x1 + 8, y1 + 2, x1 + patch_w, y2 - 2)
            bg_col = forged.getpixel((min(forged.width - 1, box[2] + 6), (box[1] + box[3]) // 2))
            draw.rectangle(box, fill=bg_col)
            forged_val = "9.88 / 10.0" if score_key == "cgpa" else ("97.40%" if score_key == "percentage" else "492 / 500")
            draw.text((box[0] + 6, (box[1] + box[3]) // 2), forged_val, fill=(10, 15, 25), font=f_val, anchor="lm")
            target_boxes.append(box)

    elif tamper_mode == "copy_paste":
        # Copy a background strip from elsewhere on the certificate and paste altered roll + score
        for key, replacement in (("roll", "SBU2023MCA999"), ("cgpa", "9.76 / 10.0"), ("percentage", "96.20%")):
            if key in field_boxes:
                x1, y1, x2, y2 = field_boxes[key]
                bw = min(x2 - x1 - 12, 310)
                bh = y2 - y1 - 4
                src_x = max(100, x1 - 20)
                src_y = min(forged.height - bh - 40, y2 + 12)
                donor = forged.crop((src_x, src_y, src_x + bw, src_y + bh)).filter(ImageFilter.GaussianBlur(radius=0.6))
                forged.paste(donor, (x1 + 8, y1 + 2))
                draw = ImageDraw.Draw(forged)
                draw.text((x1 + 14, y1 + bh // 2), replacement, fill=pal["ink"], font=f_val, anchor="lm")
                target_boxes.append((x1 + 8, y1 + 2, x1 + 8 + bw, y1 + 2 + bh))

    else:  # resave_compress
        # Re-compress & sharpen edited text blocks (Roll & Date/Score)
        for key, replacement in (("roll", "2024FAKE088"), ("date", "29-11-2026"), ("marks", "489 / 500")):
            if key in field_boxes:
                x1, y1, x2, y2 = field_boxes[key]
                box = (x1 + 8, y1 + 2, min(x2 - 8, x1 + 300), y2 - 2)
                bg_col = forged.getpixel((min(forged.width - 1, box[2] + 6), (box[1] + box[3]) // 2))
                draw.rectangle(box, fill=bg_col)
                draw.text((box[0] + 6, (box[1] + box[3]) // 2), replacement, fill=pal["primary"], font=f_val, anchor="lm")
                patch = forged.crop(box).filter(ImageFilter.UnsharpMask(radius=1.8, percent=220, threshold=1))
                forged.paste(patch, (box[0], box[1]))
                draw = ImageDraw.Draw(forged)
                target_boxes.append(box)

    # Inject realistic high-frequency splicing residuals in the forged regions
    arr = np.asarray(forged, dtype=np.int16)
    for (bx1, by1, bx2, by2) in target_boxes:
        ph, pw = max(1, by2 - by1), max(1, bx2 - bx1)
        yy, xx = np.ogrid[:ph, :pw]
        hf_grid = ((((xx // 2) + (yy // 2)) % 2) * 2 - 1) * 20
        jitter = rng.integers(-12, 13, size=(ph, pw, 3), dtype=np.int16)
        arr[by1:by2, bx1:bx2] = np.clip(arr[by1:by2, bx1:bx2] + hf_grid[:, :, None] + jitter, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def _encode_fake_bytes(spec: CertificateSpec, tamper_mode: str, seed: int) -> bytes:
    """Create a forged certificate and encode as .jpg, .png, or .pdf."""
    base_img, field_boxes = _render_spec_to_image(spec)
    forged_img = _apply_tampering(base_img, field_boxes, tamper_mode=tamper_mode, seed=seed, spec=spec)

    if spec.fmt == "pdf":
        return _encode_image_as_pdf(forged_img)

    buf = io.BytesIO()
    if spec.fmt == "png":
        forged_img.save(buf, format="PNG")
    else:
        forged_img.save(buf, format="JPEG", quality=100, subsampling=0)
    return buf.getvalue()


def _build_specs() -> Tuple[List[CertificateSpec], List[Tuple[CertificateSpec, str]]]:
    """Define 20+ diverse genuine specs and 20+ diverse tampered specs."""
    institutions = [
        ("Sarala Birla University", "Ranchi"),
        ("Birla Institute of Technology", "Mesra"),
        ("National Institute of Technology", "Jamshedpur"),
        ("Ranchi University", "Ranchi"),
        ("Jharkhand University of Technology", "Ranchi"),
        ("Indian Institute of Information Technology", "Ranchi"),
        ("Chotanagpur Institute of Engineering", "Dhanbad"),
        ("Apex Cloud & AI Research Labs", "Bengaluru"),
    ]
    courses = [
        "Master of Computer Applications (MCA)",
        "B.Tech in Computer Science & Engineering",
        "M.Tech in Artificial Intelligence & Data Science",
        "Bachelor of Computer Applications (BCA)",
        "Master of Business Administration (MBA)",
        "B.Sc (Hons.) Computer Science",
        "Internship in Applied Machine Learning",
        "Post Graduate Diploma in Cyber Forensics",
    ]
    genuine_names = [
        "Aarav Prakash", "Ananya Sharma", "Priya Nair", "Rohan Das", "Sneha Kumari",
        "Aditya Verma", "Ishita Banerjee", "Karan Malhotra", "Neha Tiwary", "Siddharth Roy",
        "Meera Krishnan", "Arjun Chatterjee", "Divya Singhania", "Vivek Kumar Mahto",
        "Tanvi Deshmukh", "Nikhil Srivastava", "Pooja Agarwal", "Harshvardhan Dubey",
        "Ritu Raj", "Shubham Mishra",
    ]
    genuine_rolls = [
        "SBU2023MCA042", "BIT2024CS118", "NITJ22EC054", "RU2023MSC019", "JUT25IT209",
        "IIITR24CS031", "CIE2023ME088", "ACAI2026INT14", "SBU2024BCA077", "BIT2022MBA063",
        "NITJ23CS102", "RU2024CS044", "JUT2023EE091", "IIITR25AI012", "CIE2024CS156",
        "ACAI2025DS029", "SBU2025MCA018", "BIT2023IT074", "NITJ24CE038", "RU2025BCA110",
    ]
    layouts = ("marksheet", "provisional", "internship", "semester_grid")
    # 10 JPG, 5 PNG, 5 PDF per class = 20 genuine + 20 fake
    formats = (
        ["jpg"] * 10
        + ["png"] * 5
        + ["pdf"] * 5
    )

    genuine_specs: List[CertificateSpec] = []
    for i in range(20):
        inst, city = institutions[i % len(institutions)]
        cgpa_val = round(7.25 + (i % 12) * 0.19, 2)
        pct_val = round(cgpa_val * 9.8, 2)
        marks_obt = int(round(pct_val * 5))
        day = 10 + (i % 18)
        month = 1 + (i % 11)
        year = 2022 + (i % 5)
        genuine_specs.append(
            CertificateSpec(
                slug=f"genuine_{i + 1:02d}_{layouts[i % 4]}",
                layout=layouts[i % 4],
                fmt=formats[i],
                institution=inst,
                city=city,
                student_name=genuine_names[i],
                roll_no=genuine_rolls[i],
                course=courses[i % len(courses)],
                cgpa=f"{cgpa_val:.2f} / 10.0",
                percentage=f"{pct_val:.2f}%",
                marks_fraction=f"{marks_obt} / 500",
                issue_date=f"{day:02d}-{month:02d}-{year}",
                palette_idx=i % len(PALETTES),
            )
        )

    fake_names = [
        "Vikramaditya Singh", "Rahul Kumar Verma", "Nandini Bose", "Abhishek Pandey", "Sonal Gupta",
        "Deepak Narayan", "Kavita Joshi", "Manish Thakur", "Swati Kulkarni", "Gaurav Sahu",
        "Pallavi Sen", "Rakesh Choudhary", "Shreya Tiwari", "Aman Sinha", "Komal Prasad",
        "Saurabh Jha", "Prerna Kerketta", "Ankit Oraon", "Bhavna Toppo", "Tushar Mehta",
    ]
    fake_rolls = [
        "SBU2023MCA091", "BIT2024CS204", "NITJ22EC119", "RU2023MSC076", "JUT25IT312",
        "IIITR24CS088", "CIE2023ME142", "ACAI2026INT55", "SBU2024BCA134", "BIT2022MBA097",
        "NITJ23CS185", "RU2024CS099", "JUT2023EE147", "IIITR25AI064", "CIE2024CS211",
        "ACAI2025DS083", "SBU2025MCA067", "BIT2023IT129", "NITJ24CE094", "RU2025BCA165",
    ]
    tamper_modes = ("editor_alter", "copy_paste", "resave_compress")

    fake_specs: List[Tuple[CertificateSpec, str]] = []
    for i in range(20):
        inst, city = institutions[(i + 3) % len(institutions)]
        cgpa_val = round(6.85 + (i % 10) * 0.16, 2)
        pct_val = round(cgpa_val * 9.7, 2)
        marks_obt = int(round(pct_val * 5))
        day = 11 + (i % 17)
        month = 2 + (i % 10)
        year = 2022 + (i % 5)
        mode = tamper_modes[i % len(tamper_modes)]
        spec = CertificateSpec(
            slug=f"fake_{i + 1:02d}_{mode}_{layouts[(i + 1) % 4]}",
            layout=layouts[(i + 1) % 4],
            fmt=formats[i],
            institution=inst,
            city=city,
            student_name=fake_names[i],
            roll_no=fake_rolls[i],
            course=courses[(i + 2) % len(courses)],
            cgpa=f"{cgpa_val:.2f} / 10.0",
            percentage=f"{pct_val:.2f}%",
            marks_fraction=f"{marks_obt} / 500",
            issue_date=f"{day:02d}-{month:02d}-{year}",
            palette_idx=(i + 1) % len(PALETTES),
        )
        fake_specs.append((spec, mode))

    return genuine_specs, fake_specs


def build_dataset(
    genuine_dir: Path = GENUINE_DIR,
    fake_dir: Path = FAKE_DIR,
) -> Dict[str, Dict[str, int]]:
    """
    Generate and validate >= 20 genuine and >= 20 fake certificates on disk.
    Returns format-count statistics for both folders.
    """
    genuine_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    genuine_specs, fake_specs = _build_specs()
    stats: Dict[str, Dict[str, int]] = {
        "genuine": {"jpg": 0, "png": 0, "pdf": 0, "total": 0},
        "fake": {"jpg": 0, "png": 0, "pdf": 0, "total": 0},
    }

    for spec in genuine_specs:
        raw = _encode_genuine_bytes(spec)
        filename = f"{spec.slug}.{spec.fmt}"
        payload = ingest_document(raw, filename=filename)
        assert payload.size_bytes < config.MAX_FILE_SIZE_BYTES
        (genuine_dir / filename).write_bytes(raw)
        stats["genuine"][spec.fmt] += 1
        stats["genuine"]["total"] += 1

    for idx, (spec, mode) in enumerate(fake_specs):
        raw = _encode_fake_bytes(spec, tamper_mode=mode, seed=100 + idx)
        filename = f"{spec.slug}.{spec.fmt}"
        payload = ingest_document(raw, filename=filename)
        assert payload.size_bytes < config.MAX_FILE_SIZE_BYTES
        (fake_dir / filename).write_bytes(raw)
        stats["fake"][spec.fmt] += 1
        stats["fake"]["total"] += 1

    return stats


def _print_summary_table(stats: Dict[str, Dict[str, int]]) -> None:
    """Print an ASCII summary table of generated dataset counts by folder and format."""
    print("\nCertGuard-AI Test Dataset Summary")
    print("=" * 64)
    print(f"{'Folder':<28} {'JPG':>6} {'PNG':>6} {'PDF':>6} {'TOTAL':>8}")
    print("-" * 64)
    for label, path in (("test_dataset/genuine/", GENUINE_DIR), ("test_dataset/fake/", FAKE_DIR)):
        row = stats["genuine"] if "genuine" in label else stats["fake"]
        print(f"{label:<28} {row['jpg']:>6} {row['png']:>6} {row['pdf']:>6} {row['total']:>8}")
    print("=" * 64)
    total_all = stats["genuine"]["total"] + stats["fake"]["total"]
    print(f"Total validated files generated: {total_all} (all < 10 MB, valid magic bytes)\n")


def main() -> None:
    stats = build_dataset()
    _print_summary_table(stats)


if __name__ == "__main__":
    main()
