"""
Centralized configuration, thresholds, score weights, validation regex rules,
and Cyber-Forensic Lab theme palette for CertGuard-AI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


# =============================================================================
# Application & Academic Attribution Metadata
# =============================================================================
APP_NAME: str = "CertGuard-AI"
APP_TITLE: str = (
    "CertGuard-AI: An AI-Based Academic Certificate Verification "
    "and Forgery Detection System"
)
APP_VERSION: str = "1.0.0"

DEVELOPERS: Tuple[str, ...] = (
    "Suraj Kumar Rana (SBU2501684)",
    "Krishna Mahto (SBU2501763)",
)
PROGRAM_INSTITUTION: str = (
    "MCA (2025–2027), Department of CSE, Sarala Birla University, Ranchi"
)
GUIDE_NAME: str = "Dr. Rohit Kumar Yadav (Assistant Professor, CSE)"


# =============================================================================
# Security, Privacy & File Ingestion Limits
# =============================================================================
MAX_FILE_SIZE_MB: int = 10
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024  # 10 MB strict cap
PDF_RENDER_DPI: int = 200

ALLOWED_EXTENSIONS: Tuple[str, ...] = ("jpg", "jpeg", "png", "pdf")

# Magic-byte signatures to prevent spoofed file extensions
MAGIC_SIGNATURES: Dict[str, Tuple[bytes, ...]] = {
    "JPEG": (b"\xff\xd8\xff",),
    "PNG": (b"\x89PNG\r\n\x1a\n",),
    "PDF": (b"%PDF",),
}

EXTENSION_TO_FORMAT: Dict[str, str] = {
    "jpg": "JPEG",
    "jpeg": "JPEG",
    "png": "PNG",
    "pdf": "PDF",
}


# =============================================================================
# Image Forensics & ELA Hotspot Engine Configuration
# =============================================================================
ELA_JPEG_QUALITY: int = 90
ELA_AMPLIFY_SCALE: float = 18.0
ELA_THRESHOLD_STD_FACTOR: float = 3.0
ELA_THRESHOLD_FLOOR: float = 8.5

MORPH_KERNEL_SIZE: Tuple[int, int] = (7, 7)
MIN_HOTSPOT_AREA_PX: int = 120
MIN_HOTSPOT_CORE_PIXELS: int = 15
MAX_HOTSPOT_ASPECT_RATIO: float = 12.0
MIN_FILL_RATIO: float = 0.08
EDGE_BORDER_MARGIN_RATIO: float = 0.025
DEFAULT_OVERLAY_ALPHA: float = 0.45

# Forensic Integrity Score (0-100) penalty calibration
FORENSIC_BASE_SCORE: float = 100.0
FORENSIC_COUNT_PENALTY: float = 22.0
FORENSIC_AREA_PENALTY_FACTOR: float = 4500.0  # penalty per tampered area ratio
FORENSIC_INTENSITY_PENALTY_FACTOR: float = 2.0
FORENSIC_MEAN_INTENSITY_FACTOR: float = 2.2
FORENSIC_MAX_COUNT_PENALTY: float = 60.0
FORENSIC_MAX_AREA_PENALTY: float = 30.0
FORENSIC_MAX_INTENSITY_PENALTY: float = 35.0


# =============================================================================
# OCR & Domain Validation Configuration
# =============================================================================
OCR_MAX_WIDTH: int = 1600
OCR_LANGUAGES: Tuple[str, ...] = ("en",)
OCR_LINE_Y_MERGE_FACTOR: float = 0.55
OCR_BOX_PAIR_Y_TOLERANCE_RATIO: float = 0.75
OCR_BOX_PAIR_X_MARGIN: int = 15

# Domain validation bounds
CGPA_MIN: float = 0.0
CGPA_MAX: float = 10.0
PERCENTAGE_MIN: float = 0.0
PERCENTAGE_MAX: float = 100.0

# OCR Confidence Score weights (0-100)
OCR_RAW_CONF_WEIGHT: float = 0.60
OCR_COMPLETENESS_WEIGHT: float = 0.40

# Generic regex rules for academic certificate & marksheet field extraction
REGEX_RULES: Dict[str, str] = {
    "roll_number": (
        r"(?i)\b(?:roll\s*(?:/\s*enroll(?:ment)?\s*)?(?:no\.?|number)?|"
        r"reg(?:istration)?\s*(?:no\.?|number)?|"
        r"enroll(?:ment)?\s*(?:no\.?|number)?|enrolment\s*(?:no\.?|number)?|"
        r"student\s*id|hall\s*ticket\s*(?:no\.?)?|id\s*no\.?)"
        r"(?:\s*/\s*(?:roll|enroll(?:ment)?|reg(?:istration)?)\s*(?:no\.?|number)?)?"
        r"\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-\/]{4,19})"
    ),
    "roll_standalone": (
        r"\b(?=[A-Z0-9\-\/]{5,20}\b)(?=[A-Z0-9\-\/]*\d)"
        r"[A-Z0-9]+(?:[\-\/][A-Z0-9]+)*\b"
    ),
    "cgpa": (
        r"(?i)\b(?:cgpa|sgpa|gpa|grade\s*point\s*average)\b"
        r"(?:\s*(?:of|is|scored|obtained))?\s*[:\-]?\s*"
        r"(\d{1,2}(?:\.\d{1,2})?)(?:\s*/\s*(?:10(?:\.0+)?|4(?:\.0+)?))?"
    ),
    "percentage": (
        r"(?i)(?:\b(?:percentage|percent|marks\s*(?:obtained)?|aggregate|score)\b"
        r"\s*[:\-]?\s*)?(\d{1,3}(?:\.\d{1,2})?)\s*%"
    ),
    "marks_fraction": (
        r"(?i)\b(?:total\s*marks|marks\s*(?:obtained)?|grand\s*total)\b"
        r"\s*[:\-]?\s*(\d{2,4}\s*/\s*\d{2,4})"
    ),
    "issue_date": (
        r"(?i)(?:\b(?:date\s*of\s*issue|issued\s*on|issue\s*date|dated|date)\b"
        r"\s*[:\-]?\s*)?"
        r"("
        r"\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}"
        r"|\d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2}"
        r"|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
        r"dec(?:ember)?)\s+\d{1,2},?\s+\d{4}"
        r"|\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
        r"dec(?:ember)?)\s+\d{4}"
        r")"
    ),
    "student_name_label": (
        r"(?i)\b(?:student\s*name|candidate\s*name|name\s*of\s*(?:the\s*)?"
        r"(?:student|candidate|recipient)|awarded\s*to|certified\s*that|"
        r"this\s*is\s*to\s*certify\s*that|mr\.?|ms\.?|miss)\b"
        r"\s*[:\-]?\s*([A-Za-z][A-Za-z\.\'\-\s]{2,48})"
    ),
    "course_label": (
        r"(?i)\b(?:course|program(?:me)?|degree|branch|discipline|specialization|"
        r"master\s*of|bachelor\s*of|diploma\s*in)\b"
        r"\s*[:\-]?\s*([A-Za-z0-9\.\,\&\(\)\-\/\s]{3,70})"
    ),
    "course_keywords": (
        r"(?i)\b(B\.?Tech|M\.?Tech|B\.?E\.?|M\.?E\.?|MCA|BCA|MBA|BBA|B\.?Sc|M\.?Sc|"
        r"B\.?Com|M\.?Com|B\.?A\.?|M\.?A\.?|Ph\.?D|Bachelor\s+of\s+[A-Za-z\s&]+|"
        r"Master\s+of\s+[A-Za-z\s&]+|Diploma\s+in\s+[A-Za-z\s&]+|"
        r"Internship\s+(?:in|on)\s+[A-Za-z\s&]+)\b"
    ),
}


# =============================================================================
# Score Fusion & Verdict Engine Configuration
# =============================================================================
WEIGHT_FORENSIC: float = 0.70
WEIGHT_OCR: float = 0.30

VERDICT_VERIFIED_THRESHOLD: float = 75.0
VERDICT_MODERATE_THRESHOLD: float = 50.0


@dataclass(frozen=True)
class VerdictMeta:
    label: str
    color_hex: str
    description: str


VERDICT_METADATA: Dict[str, VerdictMeta] = {
    "VERIFIED": VerdictMeta(
        label="VERIFIED",
        color_hex="#10B981",
        description="Low risk; no significant tampering hotspots; clear, valid text.",
    ),
    "MODERATE": VerdictMeta(
        label="MODERATE",
        color_hex="#F59E0B",
        description=(
            "Minor compression anomalies or low OCR clarity; "
            "manual review recommended."
        ),
    ),
    "SUSPICIOUS": VerdictMeta(
        label="SUSPICIOUS",
        color_hex="#EF4444",
        description=(
            "Localized tampering hotspots detected; high likelihood of forgery."
        ),
    ),
}


# =============================================================================
# Cyber-Forensic Lab Dark UI Theme Palette
# =============================================================================
THEME: Dict[str, str] = {
    "bg_canvas": "#0B0F19",
    "bg_surface": "#111827",
    "bg_card": "rgba(17, 24, 39, 0.75)",
    "border_card": "rgba(56, 189, 248, 0.2)",
    "accent_cyan": "#38BDF8",
    "accent_emerald": "#10B981",
    "accent_amber": "#F59E0B",
    "accent_crimson": "#EF4444",
    "text_primary": "#F8FAFC",
    "text_secondary": "#CBD5E1",
    "text_muted": "#94A3B8",
}
