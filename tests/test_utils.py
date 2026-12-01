"""Unit and functional tests for utils.py (validation, PDF rendering, fusion)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pymupdf as fitz
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from utils import (
    FileValidationError,
    compute_sha256,
    compute_weighted_fusion,
    detect_magic_format,
    ingest_document,
    validate_magic_bytes_and_size,
)


def _make_jpeg_bytes(size: tuple[int, int] = (320, 220)) -> bytes:
    img = Image.new("RGB", size, (245, 245, 240))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_png_bytes(size: tuple[int, int] = (320, 220)) -> bytes:
    img = Image.new("RGB", size, (245, 245, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_pdf_bytes(text: str = "CertGuard-AI Test Certificate") -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 120), text, fontsize=18)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_magic_byte_detection_and_spoof_rejection() -> None:
    jpg = _make_jpeg_bytes()
    png = _make_png_bytes()
    pdf = _make_pdf_bytes()

    assert detect_magic_format(jpg) == "JPEG"
    assert detect_magic_format(png) == "PNG"
    assert detect_magic_format(pdf) == "PDF"
    assert detect_magic_format(b"MZ\x90\x00fake_exe") is None

    fmt, digest = validate_magic_bytes_and_size(jpg, "cert.jpg")
    assert fmt == "JPEG"
    assert digest == compute_sha256(jpg)

    # Spoofed extensions must be rejected
    with pytest.raises(FileValidationError, match="Spoofed file extension"):
        validate_magic_bytes_and_size(png, "certificate.jpg")

    with pytest.raises(FileValidationError, match="Spoofed file extension"):
        validate_magic_bytes_and_size(jpg, "certificate.pdf")

    with pytest.raises(FileValidationError, match="Unsupported or invalid file signature"):
        validate_magic_bytes_and_size(b"not a valid image", "fake.jpg")


def test_size_limit_and_empty_rejection() -> None:
    with pytest.raises(FileValidationError, match="empty"):
        validate_magic_bytes_and_size(b"", "empty.jpg")

    oversized = b"\xff\xd8\xff" + b"\x00" * config.MAX_FILE_SIZE_BYTES
    with pytest.raises(FileValidationError, match="exceeds"):
        validate_magic_bytes_and_size(oversized, "huge.jpg")


def test_corrupt_image_rejection() -> None:
    corrupt_jpg = b"\xff\xd8\xff\xe0corrupt_payload_bytes"
    with pytest.raises(FileValidationError, match="Corrupt"):
        ingest_document(corrupt_jpg, "corrupt.jpg")


def test_pdf_200_dpi_rendering() -> None:
    pdf_bytes = _make_pdf_bytes()
    payload = ingest_document(pdf_bytes, "transcript.pdf")
    assert payload.detected_format == "PDF"
    assert payload.page_count == 1
    # A4 width 595 pt = 8.26 in * 200 DPI ~= 1653 px
    assert 1600 <= payload.width <= 1700
    assert 2300 <= payload.height <= 2400
    assert payload.image.mode == "RGB"


def test_weighted_fusion_and_verdict_thresholds() -> None:
    verified = compute_weighted_fusion(forensic_score=90.0, ocr_score=80.0)
    # 0.70*90 + 0.30*80 = 63 + 24 = 87.0
    assert verified.overall_score == 87.0
    assert verified.verdict_label == "VERIFIED"

    moderate = compute_weighted_fusion(forensic_score=60.0, ocr_score=70.0)
    # 0.70*60 + 0.30*70 = 42 + 21 = 63.0
    assert moderate.overall_score == 63.0
    assert moderate.verdict_label == "MODERATE"

    suspicious = compute_weighted_fusion(forensic_score=20.0, ocr_score=90.0)
    # 0.70*20 + 0.30*90 = 14 + 27 = 41.0
    assert suspicious.overall_score == 41.0
    assert suspicious.verdict_label == "SUSPICIOUS"
