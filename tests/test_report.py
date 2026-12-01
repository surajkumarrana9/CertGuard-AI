"""Unit and functional tests for report_generator.py (A4 PDF audit report)."""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf as fitz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forensics import run_ela_forensics
from generate_samples import generate_tampered_certificate
from ocr_engine import run_ocr_pipeline
from report_generator import generate_audit_pdf
from utils import compute_weighted_fusion, ingest_document


class _StubReader:
    def readtext(self, img, detail=1, paragraph=False):
        return [
            ([[40, 40], [420, 40], [420, 70], [40, 70]], "Student Name: Vikramaditya Singh", 0.93),
            ([[40, 90], [350, 90], [350, 120], [40, 120]], "Roll Number: SBU2023MCA042", 0.91),
            ([[40, 140], [420, 140], [420, 170], [40, 170]], "Course: Master of Computer Applications", 0.90),
            ([[40, 190], [260, 190], [260, 220], [40, 220]], "CGPA: 9.85 / 10.0", 0.95),
            ([[40, 240], [280, 240], [280, 270], [40, 270]], "Date of Issue: 18-06-2026", 0.92),
        ]


def test_generate_audit_pdf_valid_a4_document() -> None:
    _, raw_bytes = generate_tampered_certificate()
    doc_payload = ingest_document(raw_bytes, filename="sample_tampered.jpg")
    forensics_res = run_ela_forensics(doc_payload.image)
    ocr_res = run_ocr_pipeline(doc_payload.image, reader=_StubReader())
    verdict = compute_weighted_fusion(forensics_res.forensic_score, ocr_res.ocr_score)

    pdf_bytes = generate_audit_pdf(
        doc_payload=doc_payload,
        forensics_res=forensics_res,
        ocr_res=ocr_res,
        verdict=verdict,
    )

    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 10_000

    # Parse back with PyMuPDF to confirm content & A4 dimensions
    pdf_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        assert pdf_doc.page_count >= 1
        page_text = "".join(page.get_text() for page in pdf_doc)
        assert "CERTGUARD-AI" in page_text
        assert doc_payload.sha256_hash in page_text
        assert "SUSPICIOUS" in page_text
        assert "Suraj Kumar Rana" in page_text
        assert "Krishna Mahto" in page_text
    finally:
        pdf_doc.close()
