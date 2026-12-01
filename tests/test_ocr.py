"""Unit and functional tests for ocr_engine.py (resizing, grouping, extraction)."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from ocr_engine import (
    extract_academic_fields,
    group_boxes_into_lines,
    resize_for_ocr,
    run_ocr_pipeline,
)


def test_aspect_preserving_resize() -> None:
    large = Image.new("RGB", (2400, 1200), (255, 255, 255))
    resized, scale = resize_for_ocr(large, max_width=config.OCR_MAX_WIDTH)
    assert resized.width == config.OCR_MAX_WIDTH
    assert resized.height == 800
    assert abs(scale - (1600 / 2400)) < 1e-6

    small = Image.new("RGB", (1000, 700), (255, 255, 255))
    kept, scale_small = resize_for_ocr(small, max_width=config.OCR_MAX_WIDTH)
    assert kept.size == (1000, 700)
    assert scale_small == 1.0


def test_line_grouping_and_field_extraction_generic() -> None:
    detections = [
        ([[50, 40], [220, 40], [220, 70], [50, 70]], "Student Name :", 0.96),
        ([[240, 42], [460, 42], [460, 72], [240, 72]], "Priya Nair", 0.94),
        ([[50, 100], [230, 100], [230, 130], [50, 130]], "Enrollment No:", 0.95),
        ([[245, 100], [430, 100], [430, 130], [245, 130]], "25MCA1089", 0.92),
        ([[50, 160], [520, 160], [520, 190], [50, 190]], "Course: Master of Computer Applications", 0.91),
        ([[50, 220], [300, 220], [300, 250], [50, 250]], "CGPA: 9.12 / 10.0", 0.97),
        ([[50, 280], [320, 280], [320, 310], [50, 310]], "Date of Issue: 21-05-2026", 0.93),
    ]
    boxes, lines = group_boxes_into_lines(detections)
    assert len(boxes) == 7
    assert len(lines) == 5

    fields = {f.field_name: f for f in extract_academic_fields(lines)}
    assert fields["Student Name"].value == "Priya Nair"
    assert fields["Student Name"].status == "VALID"
    assert fields["Roll / Enrollment Number"].value == "25MCA1089"
    assert fields["Roll / Enrollment Number"].status == "VALID"
    assert "Master of Computer Applications" in fields["Course / Program"].value
    assert fields["Course / Program"].status == "VALID"
    assert fields["CGPA / Percentage / Marks"].value == "9.12 CGPA"
    assert fields["CGPA / Percentage / Marks"].status == "VALID"
    assert fields["Issue Date"].value == "21-05-2026"
    assert fields["Issue Date"].status == "VALID"


def test_out_of_bounds_cgpa_flags_check() -> None:
    detections = [
        ([[20, 20], [220, 20], [220, 50], [20, 50]], "CGPA: 12.40", 0.95),
    ]
    _, lines = group_boxes_into_lines(detections)
    fields = {f.field_name: f for f in extract_academic_fields(lines)}
    assert fields["CGPA / Percentage / Marks"].status == "CHECK"


def test_run_ocr_pipeline_with_mock_reader_and_empty_image() -> None:
    class _EmptyReader:
        def readtext(self, img, detail=1, paragraph=False):
            return []

    blank = Image.new("RGB", (600, 400), (255, 255, 255))
    res = run_ocr_pipeline(blank, reader=_EmptyReader())
    assert res.ocr_score == 0.0
    assert len(res.boxes) == 0
    assert all(f.status == "NOT FOUND" for f in res.fields)
    assert res.annotated_image is not None

    class _ValidReader:
        def readtext(self, img, detail=1, paragraph=False):
            return [
                ([[40, 40], [420, 40], [420, 70], [40, 70]], "Candidate Name: Rohan Das", 0.95),
                ([[40, 90], [320, 90], [320, 120], [40, 120]], "Roll No: SBU250999", 0.94),
                ([[40, 140], [280, 140], [280, 170], [40, 170]], "Program: B.Tech CSE", 0.90),
                ([[40, 190], [260, 190], [260, 220], [40, 220]], "Percentage: 88.5%", 0.92),
                ([[40, 240], [280, 240], [280, 270], [40, 270]], "Issued on: 12/06/2026", 0.91),
            ]

    res_valid = run_ocr_pipeline(blank, reader=_ValidReader())
    assert res_valid.ocr_score >= 90.0
    assert all(f.status == "VALID" for f in res_valid.fields)


def test_split_roll_enrollment_boxes_and_alphanumeric_codes() -> None:
    # Simulate EasyOCR splitting "Roll", "/", "Enrollment Number :", and "SBU2023MCA042"
    # with vertical offset > 0.55 * height (within 0.75 * height)
    detections = [
        ([[140, 440], [200, 440], [200, 470], [140, 470]], "Roll", 0.96),
        ([[210, 440], [490, 440], [490, 470], [210, 470]], "/ Enrollment Number :", 0.93),
        ([[530, 460], [790, 460], [790, 490], [530, 490]], "SBU2023MCA042", 0.95),
    ]
    boxes, lines = group_boxes_into_lines(detections)
    fields = {f.field_name: f for f in extract_academic_fields(lines, boxes=boxes)}
    assert fields["Roll / Enrollment Number"].value == "SBU2023MCA042"
    assert fields["Roll / Enrollment Number"].status == "VALID"

    # Also test numeric and fallback roll-like alphanumeric codes (e.g. 2023MCA001)
    for code in ("2023MCA001", "202501684"):
        det = [
            ([[100, 100], [260, 100], [260, 130], [100, 130]], "Enrollment No.", 0.92),
            ([[300, 105], [480, 105], [480, 135], [300, 135]], code, 0.94),
        ]
        b2, l2 = group_boxes_into_lines(det)
        f2 = {f.field_name: f for f in extract_academic_fields(l2, boxes=b2)}
        assert f2["Roll / Enrollment Number"].value == code
        assert f2["Roll / Enrollment Number"].status == "VALID"

    # Fallback scan when label is absent/garbled but alphanumeric ID is present
    _, l3 = group_boxes_into_lines(
        [([[100, 200], [340, 200], [340, 230], [100, 230]], "SBU2023MCA042", 0.91)]
    )
    f3 = {f.field_name: f for f in extract_academic_fields(l3)}
    assert f3["Roll / Enrollment Number"].value == "SBU2023MCA042"
    assert f3["Roll / Enrollment Number"].status == "VALID"
