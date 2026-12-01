"""
Security-first in-memory file validation, cryptographic hashing, PDF rendering,
weighted score fusion, and verdict classification utilities for CertGuard-AI.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import pymupdf as fitz  # PyMuPDF
from PIL import Image, ImageOps, UnidentifiedImageError

import config


class FileValidationError(ValueError):
    """Raised when an uploaded file fails security, size, or format checks."""


@dataclass(frozen=True)
class DocumentPayload:
    """Validated in-memory document representation."""

    filename: str
    detected_format: str  # "JPEG", "PNG", or "PDF"
    size_bytes: int
    sha256_hash: str
    image: Image.Image  # RGB PIL Image (Page 1 at 200 DPI for PDF)
    width: int
    height: int
    page_count: int = 1


@dataclass(frozen=True)
class FusionVerdict:
    """Weighted score fusion output and risk verdict."""

    overall_score: float
    forensic_score: float
    ocr_score: float
    forensic_contribution: float
    ocr_contribution: float
    verdict_label: str
    verdict_color: str
    verdict_description: str


def compute_sha256(raw_bytes: bytes) -> str:
    """Compute the SHA-256 hex digest of raw document bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def detect_magic_format(raw_bytes: bytes) -> Optional[str]:
    """
    Identify file type strictly from leading magic bytes.

    Returns "JPEG", "PNG", "PDF", or None if unrecognized.
    """
    if not raw_bytes:
        return None
    for fmt, signatures in config.MAGIC_SIGNATURES.items():
        for sig in signatures:
            if raw_bytes.startswith(sig):
                return fmt
    return None


def validate_magic_bytes_and_size(
    raw_bytes: bytes,
    filename: Optional[str] = None,
    max_size_bytes: int = config.MAX_FILE_SIZE_BYTES,
) -> Tuple[str, str]:
    """
    Validate file size, magic bytes, and extension consistency.

    Args:
        raw_bytes: Raw uploaded file bytes.
        filename: Original filename (optional; used to detect spoofed extensions).
        max_size_bytes: Maximum allowed payload size in bytes.

    Returns:
        Tuple of (detected_format, sha256_digest).

    Raises:
        FileValidationError: On empty, oversized, unknown, or spoofed files.
    """
    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
        raise FileValidationError("Uploaded file is empty or unreadable.")

    raw_bytes = bytes(raw_bytes)
    size_bytes = len(raw_bytes)
    if size_bytes > max_size_bytes:
        size_mb = size_bytes / (1024 * 1024)
        max_mb = max_size_bytes / (1024 * 1024)
        raise FileValidationError(
            f"File size ({size_mb:.2f} MB) exceeds the strict {max_mb:.0f} MB limit."
        )

    detected_format = detect_magic_format(raw_bytes)
    if detected_format is None:
        raise FileValidationError(
            "Unsupported or invalid file signature. Only genuine JPG, PNG, and PDF "
            "files are permitted (magic-byte verification failed)."
        )

    if filename:
        ext = Path(filename).suffix.lstrip(".").lower()
        if not ext or ext not in config.EXTENSION_TO_FORMAT:
            raise FileValidationError(
                f"Unsupported file extension '.{ext}' for '{filename}'. "
                "Allowed: .jpg, .jpeg, .png, .pdf."
            )
        claimed_format = config.EXTENSION_TO_FORMAT[ext]
        if claimed_format != detected_format:
            raise FileValidationError(
                f"Spoofed file extension detected: '{filename}' claims to be "
                f"{claimed_format}, but its magic bytes indicate {detected_format}."
            )

    return detected_format, compute_sha256(raw_bytes)


def render_pdf_page_one(raw_bytes: bytes, dpi: int = config.PDF_RENDER_DPI) -> Tuple[Image.Image, int]:
    """
    Render Page 1 of an in-memory PDF into an RGB PIL Image at the target DPI.

    Returns:
        Tuple of (RGB PIL Image, total page count).
    """
    doc = None
    try:
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        if doc.page_count < 1:
            raise FileValidationError("PDF document contains zero pages.")
        page_count = doc.page_count
        page = doc.load_page(0)
        pixmap = page.get_pixmap(dpi=dpi, alpha=False)
        if pixmap.width <= 0 or pixmap.height <= 0:
            raise FileValidationError("Rendered PDF page has invalid dimensions.")
        img = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        return img.convert("RGB"), page_count
    except FileValidationError:
        raise
    except Exception as exc:
        raise FileValidationError(f"Failed to parse or render PDF in memory: {exc}") from exc
    finally:
        if doc is not None:
            doc.close()


def decode_image_bytes(raw_bytes: bytes) -> Image.Image:
    """Decode in-memory JPEG/PNG bytes into an EXIF-corrected RGB PIL Image."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            transposed = ImageOps.exif_transpose(img)
            rgb_img = transposed.convert("RGB")
            if rgb_img.width <= 0 or rgb_img.height <= 0:
                raise FileValidationError("Decoded image has zero dimensions.")
            return rgb_img
    except FileValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise FileValidationError(f"Corrupt or unreadable image data: {exc}") from exc


def ingest_document(
    raw_bytes: bytes,
    filename: str = "uploaded_document",
) -> DocumentPayload:
    """
    Validate and decode an uploaded certificate 100% in memory.

    Never writes user files to disk.
    """
    detected_format, sha256_hash = validate_magic_bytes_and_size(raw_bytes, filename=filename)

    if detected_format == "PDF":
        rgb_image, page_count = render_pdf_page_one(raw_bytes, dpi=config.PDF_RENDER_DPI)
    else:
        rgb_image = decode_image_bytes(raw_bytes)
        page_count = 1

    return DocumentPayload(
        filename=filename,
        detected_format=detected_format,
        size_bytes=len(raw_bytes),
        sha256_hash=sha256_hash,
        image=rgb_image,
        width=rgb_image.width,
        height=rgb_image.height,
        page_count=page_count,
    )


def compute_weighted_fusion(
    forensic_score: float,
    ocr_score: float,
) -> FusionVerdict:
    """
    Fuse Forensic Integrity Score (70%) and OCR Confidence Score (30%)
    and assign the final risk verdict.
    """
    f_clamped = max(0.0, min(100.0, float(forensic_score)))
    o_clamped = max(0.0, min(100.0, float(ocr_score)))

    f_contrib = round(config.WEIGHT_FORENSIC * f_clamped, 2)
    o_contrib = round(config.WEIGHT_OCR * o_clamped, 2)
    overall = round(max(0.0, min(100.0, config.WEIGHT_FORENSIC * f_clamped + config.WEIGHT_OCR * o_clamped)), 2)

    if overall >= config.VERDICT_VERIFIED_THRESHOLD:
        meta = config.VERDICT_METADATA["VERIFIED"]
    elif overall >= config.VERDICT_MODERATE_THRESHOLD:
        meta = config.VERDICT_METADATA["MODERATE"]
    else:
        meta = config.VERDICT_METADATA["SUSPICIOUS"]

    return FusionVerdict(
        overall_score=overall,
        forensic_score=round(f_clamped, 2),
        ocr_score=round(o_clamped, 2),
        forensic_contribution=f_contrib,
        ocr_contribution=o_contrib,
        verdict_label=meta.label,
        verdict_color=meta.color_hex,
        verdict_description=meta.description,
    )


def format_file_size(num_bytes: int) -> str:
    """Format byte size into human-readable KB or MB string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"
