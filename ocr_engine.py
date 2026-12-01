"""
Generalized OCR & Academic Field Validation Engine (EasyOCR CRAFT + CRNN).

Provides aspect-preserving image resizing (max width 1600 px), cached EasyOCR
reader loading, bounding-box horizontal line grouping, generic spatial + regex
academic field extraction, domain validation, OCR Confidence Score calculation,
and annotated OCR confidence overlay generation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

import config

if TYPE_CHECKING:  # pragma: no cover
    import easyocr

try:
    import streamlit as st
except ImportError:  # pragma: no cover
    st = None  # type: ignore


@dataclass(frozen=True)
class OCRBox:
    """Single detected OCR bounding box with geometry and confidence."""

    text: str
    confidence: float  # 0.0 to 1.0
    x_min: int
    y_min: int
    x_max: int
    y_max: int

    @property
    def y_center(self) -> float:
        return (self.y_min + self.y_max) / 2.0

    @property
    def height(self) -> int:
        return max(1, self.y_max - self.y_min)


@dataclass(frozen=True)
class OCRLine:
    """Logical horizontal text line formed by grouping nearby OCR boxes."""

    text: str
    confidence: float  # Mean confidence 0.0 to 1.0
    y_center: float
    x_min: int
    x_max: int
    boxes: Tuple[OCRBox, ...]


@dataclass(frozen=True)
class ExtractedField:
    """Extracted and domain-validated academic certificate field."""

    field_name: str
    value: str
    confidence_pct: float  # 0.0 to 100.0
    status: str  # "VALID", "CHECK", or "NOT FOUND"
    validation_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "Field": self.field_name,
            "Extracted Value": self.value if self.value else "—",
            "OCR Confidence": f"{self.confidence_pct:.1f}%" if self.status != "NOT FOUND" else "—",
            "Status": self.status,
            "Notes": self.validation_note,
        }


@dataclass
class OCRResult:
    """Complete output of the OCR extraction & validation pipeline."""

    ocr_score: float
    mean_raw_confidence_pct: float
    field_completeness_pct: float
    boxes: List[OCRBox]
    lines: List[OCRLine]
    raw_text: str
    fields: List[ExtractedField] = field(default_factory=list)
    annotated_image: Optional[Image.Image] = None


def _load_easyocr_reader() -> "easyocr.Reader":
    """Instantiate CPU EasyOCR English reader with safe cache-path fallback."""
    import easyocr

    try:
        return easyocr.Reader(list(config.OCR_LANGUAGES), gpu=False, verbose=False)
    except PermissionError:
        from pathlib import Path

        local_cache = Path(__file__).resolve().parent / ".easyocr_cache"
        local_cache.mkdir(parents=True, exist_ok=True)
        return easyocr.Reader(
            list(config.OCR_LANGUAGES),
            gpu=False,
            verbose=False,
            model_storage_directory=str(local_cache),
        )


if st is not None:

    @st.cache_resource(show_spinner=False)
    def get_ocr_reader() -> "easyocr.Reader":
        """Cached EasyOCR English reader so model weights load only once."""
        return _load_easyocr_reader()

else:  # pragma: no cover

    def get_ocr_reader() -> "easyocr.Reader":
        return _load_easyocr_reader()


def resize_for_ocr(
    image: Image.Image,
    max_width: int = config.OCR_MAX_WIDTH,
) -> Tuple[Image.Image, float]:
    """
    Resize image preserving aspect ratio when width exceeds `max_width`.

    Returns:
        Tuple of (possibly resized RGB PIL Image, scale_factor).
    """
    rgb_img = image.convert("RGB")
    if rgb_img.width <= max_width:
        return rgb_img, 1.0

    scale = max_width / float(rgb_img.width)
    new_height = max(1, int(round(rgb_img.height * scale)))
    resized = rgb_img.resize((max_width, new_height), Image.Resampling.LANCZOS)
    return resized, scale


def group_boxes_into_lines(
    raw_detections: List[Tuple[Any, str, float]],
) -> Tuple[List[OCRBox], List[OCRLine]]:
    """
    Convert EasyOCR detections into structured OCRBox objects and group them
    into logical horizontal lines ordered top-to-bottom, left-to-right.
    """
    boxes: List[OCRBox] = []
    for bbox, text, conf in raw_detections:
        cleaned = (text or "").strip()
        if not cleaned:
            continue
        xs = [int(round(pt[0])) for pt in bbox]
        ys = [int(round(pt[1])) for pt in bbox]
        boxes.append(
            OCRBox(
                text=cleaned,
                confidence=max(0.0, min(1.0, float(conf))),
                x_min=min(xs),
                y_min=min(ys),
                x_max=max(xs),
                y_max=max(ys),
            )
        )

    if not boxes:
        return [], []

    sorted_boxes = sorted(boxes, key=lambda b: (b.y_center, b.x_min))
    groups: List[List[OCRBox]] = []

    for box in sorted_boxes:
        placed = False
        for group in groups:
            avg_y = sum(b.y_center for b in group) / len(group)
            avg_h = sum(b.height for b in group) / len(group)
            tolerance = max(avg_h, box.height) * config.OCR_LINE_Y_MERGE_FACTOR
            if abs(box.y_center - avg_y) <= tolerance:
                group.append(box)
                placed = True
                break
        if not placed:
            groups.append([box])

    lines: List[OCRLine] = []
    for group in groups:
        group_sorted = sorted(group, key=lambda b: b.x_min)
        joined_text = " ".join(b.text for b in group_sorted)
        mean_conf = sum(b.confidence for b in group_sorted) / len(group_sorted)
        avg_y = sum(b.y_center for b in group_sorted) / len(group_sorted)
        lines.append(
            OCRLine(
                text=joined_text,
                confidence=mean_conf,
                y_center=avg_y,
                x_min=min(b.x_min for b in group_sorted),
                x_max=max(b.x_max for b in group_sorted),
                boxes=tuple(group_sorted),
            )
        )

    lines.sort(key=lambda ln: ln.y_center)
    return boxes, lines


def _clean_captured_text(value: str) -> str:
    """Normalize punctuation and whitespace around extracted field values."""
    cleaned = re.sub(r"\s+", " ", value).strip(" \t\r\n:;-|,.")
    return cleaned


def _validate_student_name(name: str) -> Tuple[str, str]:
    """Validate extracted student name plausibility."""
    cleaned = _clean_captured_text(name)
    # Trim trailing narrative clauses if captured from a sentence
    cleaned = re.split(
        r"(?i)\b(?:roll\s*no|enrollment|reg(?:istration)?|bearing|son\s+of|"
        r"daughter\s+of|s/o|d/o|has\s+successfully|for\s+completing|secured)\b",
        cleaned,
        maxsplit=1,
    )[0].strip(" ,;:-.")

    blacklist = {
        "university",
        "institute",
        "college",
        "certificate",
        "marksheet",
        "transcript",
        "department",
        "grade",
        "cgpa",
        "percentage",
        "examination",
        "provisional",
    }
    words = [w for w in cleaned.split() if w]
    alpha_chars = sum(c.isalpha() for c in cleaned)
    has_digits = any(c.isdigit() for c in cleaned)

    if not cleaned or alpha_chars < 3:
        return "NOT FOUND", "No valid student name found."
    if has_digits or len(cleaned) > 60 or len(words) > 6:
        return "CHECK", "Captured name contains unexpected digits or length."
    if any(w.lower() in blacklist for w in words):
        return "CHECK", "Captured text overlaps institutional boilerplate."
    if len(words) < 2:
        return "CHECK", "Single-word name detected; verify full name manually."
    return "VALID", "Plausible full name format verified."


def _extract_student_name(lines: List[OCRLine], full_text: str) -> ExtractedField:
    """Extract Student Name using label regex, narrative patterns, and spatial fallback."""
    label_pattern = re.compile(config.REGEX_RULES["student_name_label"])
    pure_label_pattern = re.compile(
        r"(?i)^(?:student\s*name|candidate\s*name|name\s*of\s*(?:the\s*)?"
        r"(?:student|candidate|recipient)|name)\s*[:\-]?$"
    )

    for idx, line in enumerate(lines):
        match = label_pattern.search(line.text)
        if match:
            candidate = match.group(1)
            status, note = _validate_student_name(candidate)
            cleaned = _clean_captured_text(
                re.split(
                    r"(?i)\b(?:roll\s*no|enrollment|reg(?:istration)?|bearing|"
                    r"son\s+of|daughter\s+of|s/o|d/o|has\s+successfully|secured)\b",
                    candidate,
                    maxsplit=1,
                )[0]
            )
            if status in ("VALID", "CHECK") and cleaned:
                return ExtractedField(
                    field_name="Student Name",
                    value=cleaned,
                    confidence_pct=round(line.confidence * 100.0, 1),
                    status=status,
                    validation_note=note,
                )

        # Spatial next-line fallback
        if pure_label_pattern.match(line.text.strip()) and idx + 1 < len(lines):
            next_line = lines[idx + 1]
            status, note = _validate_student_name(next_line.text)
            if status in ("VALID", "CHECK"):
                return ExtractedField(
                    field_name="Student Name",
                    value=_clean_captured_text(next_line.text),
                    confidence_pct=round(next_line.confidence * 100.0, 1),
                    status=status,
                    validation_note=note,
                )

    # Narrative fallback across full text
    narrative_match = re.search(
        r"(?i)(?:certify\s+that|awarded\s+to|presented\s+to)\s+"
        r"(?:mr\.?|ms\.?|miss)?\s*([A-Z][A-Za-z\.\'\-\s]{2,45})",
        full_text,
    )
    if narrative_match:
        candidate = narrative_match.group(1)
        status, note = _validate_student_name(candidate)
        cleaned = _clean_captured_text(
            re.split(
                r"(?i)\b(?:roll|enrollment|reg|bearing|has|successfully|of)\b",
                candidate,
                maxsplit=1,
            )[0]
        )
        if status in ("VALID", "CHECK") and cleaned:
            mean_conf = (
                sum(ln.confidence for ln in lines) / len(lines) * 100.0 if lines else 0.0
            )
            return ExtractedField(
                field_name="Student Name",
                value=cleaned,
                confidence_pct=round(mean_conf, 1),
                status=status,
                validation_note=note,
            )

    return ExtractedField(
        field_name="Student Name",
        value="",
        confidence_pct=0.0,
        status="NOT FOUND",
        validation_note="Field not detected in document text.",
    )


def _is_valid_roll_token(token: str) -> bool:
    """
    Validate alphanumeric or numeric roll/enrollment identifiers (5-20 chars).
    Rejects calendar dates, year ranges, and plain grade/percentage numbers.
    """
    cleaned = token.strip(" \t\r\n:;,.").upper()
    if not (5 <= len(cleaned) <= 20):
        return False
    if not any(c.isdigit() for c in cleaned):
        return False
    # Reject calendar dates (e.g. 18-06-2026, 2026/06/18) and year ranges (2025-2027)
    if re.match(r"^\d{1,2}[\-\/\.]\d{1,2}[\-\/\.]\d{2,4}$", cleaned):
        return False
    if re.match(r"^\d{4}[\-\/\.]\d{1,2}[\-\/\.]\d{1,2}$", cleaned):
        return False
    if re.match(r"^(?:19|20)\d{2}[\-\/](?:19|20)\d{2}$", cleaned):
        return False
    return bool(
        re.match(r"^(?=[A-Z0-9\-\/]{5,20}$)(?=.*\d)[A-Z0-9]+(?:[\-\/][A-Z0-9]+)*$", cleaned)
    )


def _extract_roll_token_from_text(
    text: str,
    require_alpha: bool = False,
) -> Optional[str]:
    """Find the first valid roll/enrollment token inside `text`."""
    standalone_pattern = re.compile(config.REGEX_RULES["roll_standalone"])
    for match in standalone_pattern.finditer(text.upper()):
        cand = match.group(1) if match.lastindex else match.group(0)
        if not _is_valid_roll_token(cand):
            continue
        if require_alpha and not any(c.isalpha() for c in cand):
            continue
        return cand
    return None


def _extract_roll_number(
    lines: List[OCRLine],
    boxes: Optional[List[OCRBox]] = None,
) -> ExtractedField:
    """
    Extract and validate Roll / Enrollment / Registration Number using:
    1. Spatial box pairing across same-row label and value boxes (even if split).
    2. Line-level regex and adjacent-line label-value matching.
    3. Fallback scan across detected lines for contextual or roll-like tokens.
    """
    label_pattern = re.compile(config.REGEX_RULES["roll_number"])
    pure_label = re.compile(
        r"(?i)^(?:roll(?:\s*/\s*enroll(?:ment)?)?\s*(?:no\.?|number)?|"
        r"reg(?:istration)?\s*(?:no\.?|number)?|"
        r"enroll(?:ment)?(?:\s*/\s*roll)?\s*(?:no\.?|number)?|"
        r"enrolment\s*(?:no\.?|number)?|student\s*id|hall\s*ticket\s*(?:no\.?)?)"
        r"\s*[:\-]?$"
    )
    box_label_hint = re.compile(
        r"(?i)\b(?:roll|enroll(?:ment)?|enrolment|reg(?:istration)?|"
        r"student\s*id|hall\s*ticket)\b"
    )

    # Pass 1: Spatial horizontal pairing across raw OCR boxes
    if boxes:
        label_boxes = [b for b in boxes if box_label_hint.search(b.text)]
        for lbl in label_boxes:
            candidates = []
            for val in boxes:
                if val is lbl:
                    continue
                if val.x_min < (lbl.x_max - config.OCR_BOX_PAIR_X_MARGIN):
                    continue
                y_tol = max(lbl.height, val.height) * config.OCR_BOX_PAIR_Y_TOLERANCE_RATIO
                if abs(lbl.y_center - val.y_center) <= y_tol:
                    candidates.append(val)

            # Nearest box to the right first
            candidates.sort(key=lambda b: (b.x_min - lbl.x_max, abs(b.y_center - lbl.y_center)))
            for val in candidates:
                token = _extract_roll_token_from_text(val.text)
                if token:
                    conf_pct = round(((lbl.confidence + val.confidence) / 2.0) * 100.0, 1)
                    return ExtractedField(
                        field_name="Roll / Enrollment Number",
                        value=token,
                        confidence_pct=conf_pct,
                        status="VALID",
                        validation_note="Alphanumeric identifier paired horizontally from OCR boxes.",
                    )

    # Pass 2: Line-level regex & adjacent next-line fallback
    for idx, line in enumerate(lines):
        match = label_pattern.search(line.text)
        if match:
            candidate = _clean_captured_text(match.group(1)).upper()
            if _is_valid_roll_token(candidate):
                return ExtractedField(
                    field_name="Roll / Enrollment Number",
                    value=candidate,
                    confidence_pct=round(line.confidence * 100.0, 1),
                    status="VALID",
                    validation_note="Alphanumeric identifier pattern verified.",
                )

        if pure_label.match(line.text.strip()) and idx + 1 < len(lines):
            next_line = lines[idx + 1]
            token = _extract_roll_token_from_text(next_line.text)
            if token:
                return ExtractedField(
                    field_name="Roll / Enrollment Number",
                    value=token,
                    confidence_pct=round(next_line.confidence * 100.0, 1),
                    status="VALID",
                    validation_note="Identifier extracted from adjacent line.",
                )

    # Pass 3: Contextual line scan + alphanumeric roll-like token fallback
    for line in lines:
        if box_label_hint.search(line.text) or any(
            kw in line.text.lower() for kw in ("id", "sbu", "uid", "prn", "no.", "number")
        ):
            token = _extract_roll_token_from_text(line.text)
            if token:
                return ExtractedField(
                    field_name="Roll / Enrollment Number",
                    value=token,
                    confidence_pct=round(line.confidence * 100.0, 1),
                    status="VALID",
                    validation_note="Identifier matched via contextual line scan.",
                )

    for line in lines:
        token = _extract_roll_token_from_text(line.text, require_alpha=True)
        if token:
            return ExtractedField(
                field_name="Roll / Enrollment Number",
                value=token,
                confidence_pct=round(line.confidence * 100.0, 1),
                status="VALID",
                validation_note="Alphanumeric roll-like token matched via fallback scan.",
            )

    return ExtractedField(
        field_name="Roll / Enrollment Number",
        value="",
        confidence_pct=0.0,
        status="NOT FOUND",
        validation_note="Roll or enrollment identifier not detected.",
    )


def _extract_course_program(lines: List[OCRLine]) -> ExtractedField:
    """Extract and validate Course / Program / Degree."""
    label_pattern = re.compile(config.REGEX_RULES["course_label"])
    keyword_pattern = re.compile(config.REGEX_RULES["course_keywords"])
    pure_label = re.compile(
        r"(?i)^(?:course|program(?:me)?|degree|branch|discipline|specialization)"
        r"(?:\s*/\s*program(?:me)?)?\s*[:\-]?$"
    )

    for idx, line in enumerate(lines):
        match = label_pattern.search(line.text)
        if match:
            candidate = _clean_captured_text(match.group(1))
            candidate = re.split(
                r"(?i)\b(?:cgpa|sgpa|percentage|marks|date|issued|session|batch)\b",
                candidate,
                maxsplit=1,
            )[0].strip(" ,;:-.")
            if len(candidate) >= 2 and any(c.isalpha() for c in candidate):
                return ExtractedField(
                    field_name="Course / Program",
                    value=candidate,
                    confidence_pct=round(line.confidence * 100.0, 1),
                    status="VALID",
                    validation_note="Academic program field verified.",
                )

        if pure_label.match(line.text.strip()) and idx + 1 < len(lines):
            next_line = lines[idx + 1]
            candidate = _clean_captured_text(next_line.text)
            if len(candidate) >= 2 and any(c.isalpha() for c in candidate):
                return ExtractedField(
                    field_name="Course / Program",
                    value=candidate,
                    confidence_pct=round(next_line.confidence * 100.0, 1),
                    status="VALID",
                    validation_note="Program extracted from adjacent line.",
                )

    for line in lines:
        kw_match = keyword_pattern.search(line.text)
        if kw_match:
            candidate = _clean_captured_text(kw_match.group(0))
            return ExtractedField(
                field_name="Course / Program",
                value=candidate,
                confidence_pct=round(line.confidence * 100.0, 1),
                status="VALID",
                validation_note="Recognized academic degree/program keyword.",
            )

    return ExtractedField(
        field_name="Course / Program",
        value="",
        confidence_pct=0.0,
        status="NOT FOUND",
        validation_note="Course or program title not detected.",
    )


def _extract_academic_score(lines: List[OCRLine]) -> ExtractedField:
    """Extract and validate CGPA (0.0-10.0), Percentage (0-100%), or Marks."""
    cgpa_pattern = re.compile(config.REGEX_RULES["cgpa"])
    pct_pattern = re.compile(config.REGEX_RULES["percentage"])
    marks_pattern = re.compile(config.REGEX_RULES["marks_fraction"])

    for line in lines:
        cgpa_match = cgpa_pattern.search(line.text)
        if cgpa_match:
            try:
                val = float(cgpa_match.group(1))
                if config.CGPA_MIN <= val <= config.CGPA_MAX:
                    return ExtractedField(
                        field_name="CGPA / Percentage / Marks",
                        value=f"{val:.2f} CGPA",
                        confidence_pct=round(line.confidence * 100.0, 1),
                        status="VALID",
                        validation_note="CGPA within valid [0.0, 10.0] scale.",
                    )
                return ExtractedField(
                    field_name="CGPA / Percentage / Marks",
                    value=f"{val} CGPA",
                    confidence_pct=round(line.confidence * 100.0, 1),
                    status="CHECK",
                    validation_note="CGPA outside standard [0.0, 10.0] bounds.",
                )
            except ValueError:
                pass

    for line in lines:
        pct_match = pct_pattern.search(line.text)
        if pct_match:
            try:
                val = float(pct_match.group(1))
                if config.PERCENTAGE_MIN <= val <= config.PERCENTAGE_MAX:
                    return ExtractedField(
                        field_name="CGPA / Percentage / Marks",
                        value=f"{val:.2f}%",
                        confidence_pct=round(line.confidence * 100.0, 1),
                        status="VALID",
                        validation_note="Percentage within valid [0%, 100%] bounds.",
                    )
                return ExtractedField(
                    field_name="CGPA / Percentage / Marks",
                    value=f"{val}%",
                    confidence_pct=round(line.confidence * 100.0, 1),
                    status="CHECK",
                    validation_note="Percentage outside [0%, 100%] bounds.",
                )
            except ValueError:
                pass

    for line in lines:
        marks_match = marks_pattern.search(line.text)
        if marks_match:
            raw_frac = marks_match.group(1).replace(" ", "")
            parts = raw_frac.split("/")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                num, den = int(parts[0]), int(parts[1])
                if den > 0 and 0 <= num <= den:
                    return ExtractedField(
                        field_name="CGPA / Percentage / Marks",
                        value=raw_frac,
                        confidence_pct=round(line.confidence * 100.0, 1),
                        status="VALID",
                        validation_note="Marks fraction within valid bounds.",
                    )
                return ExtractedField(
                    field_name="CGPA / Percentage / Marks",
                    value=raw_frac,
                    confidence_pct=round(line.confidence * 100.0, 1),
                    status="CHECK",
                    validation_note="Obtained marks exceed total marks.",
                )

    return ExtractedField(
        field_name="CGPA / Percentage / Marks",
        value="",
        confidence_pct=0.0,
        status="NOT FOUND",
        validation_note="CGPA, percentage, or marks not detected.",
    )


def _is_plausible_date(date_str: str) -> bool:
    """Check whether a date string parses as a plausible calendar date."""
    normalized = re.sub(r"\s+", " ", date_str.replace(",", "")).strip()
    formats = (
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d/%m/%y",
        "%d-%m-%y",
        "%B %d %Y",
        "%b %d %Y",
        "%d %B %Y",
        "%d %b %Y",
    )
    for fmt in formats:
        try:
            dt = datetime.strptime(normalized, fmt)
            if 1950 <= dt.year <= 2035:
                return True
        except ValueError:
            continue
    return False


def _extract_issue_date(lines: List[OCRLine]) -> ExtractedField:
    """Extract and validate certificate Issue Date."""
    date_pattern = re.compile(config.REGEX_RULES["issue_date"])
    date_label_hint = re.compile(
        r"(?i)\b(?:date\s*of\s*issue|issued\s*on|issue\s*date|dated|date)\b"
    )

    # First pass: prioritize lines explicitly labeled with issue/date keywords
    prioritized = [ln for ln in lines if date_label_hint.search(ln.text)]
    others = [ln for ln in lines if not date_label_hint.search(ln.text)]

    for line in prioritized + others:
        match = date_pattern.search(line.text)
        if match:
            candidate = _clean_captured_text(match.group(1))
            if _is_plausible_date(candidate):
                return ExtractedField(
                    field_name="Issue Date",
                    value=candidate,
                    confidence_pct=round(line.confidence * 100.0, 1),
                    status="VALID",
                    validation_note="Calendar date format verified.",
                )
            return ExtractedField(
                field_name="Issue Date",
                value=candidate,
                confidence_pct=round(line.confidence * 100.0, 1),
                status="CHECK",
                validation_note="Date syntax unusual; manual verification advised.",
            )

    return ExtractedField(
        field_name="Issue Date",
        value="",
        confidence_pct=0.0,
        status="NOT FOUND",
        validation_note="Issue date not detected.",
    )


def extract_academic_fields(
    lines: List[OCRLine],
    boxes: Optional[List[OCRBox]] = None,
) -> List[ExtractedField]:
    """Extract and validate the five core academic fields generically."""
    full_text = "\n".join(line.text for line in lines)
    return [
        _extract_student_name(lines, full_text),
        _extract_roll_number(lines, boxes=boxes),
        _extract_course_program(lines),
        _extract_academic_score(lines),
        _extract_issue_date(lines),
    ]


def render_ocr_confidence_overlay(
    image: Image.Image,
    boxes: List[OCRBox],
) -> Image.Image:
    """Annotate detected text regions with color-coded confidence bounding boxes."""
    annotated = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    img_h, img_w = annotated.shape[:2]
    thickness = max(1, int(round(min(img_w, img_h) / 600)))

    for box in boxes:
        conf_pct = box.confidence * 100.0
        if conf_pct >= 80.0:
            color = (16, 185, 129)  # Emerald
        elif conf_pct >= 55.0:
            color = (245, 158, 11)  # Amber
        else:
            color = (239, 68, 68)  # Crimson

        cv2.rectangle(
            annotated,
            (box.x_min, box.y_min),
            (box.x_max, box.y_max),
            color,
            thickness,
        )
        tag = f"{conf_pct:.0f}%"
        font_scale = max(0.35, min(0.6, img_w / 2400.0))
        cv2.putText(
            annotated,
            tag,
            (box.x_min, max(12, box.y_min - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            1,
            cv2.LINE_AA,
        )

    return Image.fromarray(annotated, mode="RGB")


def compute_ocr_confidence_score(
    boxes: List[OCRBox],
    fields: List[ExtractedField],
) -> Tuple[float, float, float]:
    """
    Compute overall OCR Confidence Score (0-100) from mean box confidence
    and domain-validated field completeness.
    """
    if not boxes:
        return 0.0, 0.0, 0.0

    mean_raw_conf_pct = (sum(b.confidence for b in boxes) / len(boxes)) * 100.0

    max_points = max(1, len(fields)) * 20.0
    earned = 0.0
    for fld in fields:
        if fld.status == "VALID":
            earned += 20.0
        elif fld.status == "CHECK":
            earned += 10.0

    completeness_pct = (earned / max_points) * 100.0
    ocr_score = (
        config.OCR_RAW_CONF_WEIGHT * mean_raw_conf_pct
        + config.OCR_COMPLETENESS_WEIGHT * completeness_pct
    )
    ocr_score = max(0.0, min(100.0, ocr_score))
    return (
        round(ocr_score, 2),
        round(mean_raw_conf_pct, 2),
        round(completeness_pct, 2),
    )


def run_ocr_pipeline(
    image: Image.Image,
    reader: Optional[Any] = None,
) -> OCRResult:
    """
    Run full OCR detection, horizontal line grouping, generic field extraction,
    domain validation, and confidence visualization.
    """
    resized_img, _ = resize_for_ocr(image, max_width=config.OCR_MAX_WIDTH)
    ocr_reader = reader if reader is not None else get_ocr_reader()

    img_np = np.asarray(resized_img, dtype=np.uint8)
    raw_detections = ocr_reader.readtext(img_np, detail=1, paragraph=False)

    boxes, lines = group_boxes_into_lines(raw_detections)
    fields = extract_academic_fields(lines, boxes=boxes)
    ocr_score, mean_raw_conf_pct, completeness_pct = compute_ocr_confidence_score(
        boxes, fields
    )
    annotated_img = render_ocr_confidence_overlay(resized_img, boxes)
    raw_text = "\n".join(line.text for line in lines)

    return OCRResult(
        ocr_score=ocr_score,
        mean_raw_confidence_pct=mean_raw_conf_pct,
        field_completeness_pct=completeness_pct,
        boxes=boxes,
        lines=lines,
        raw_text=raw_text,
        fields=fields,
        annotated_image=annotated_img,
    )
