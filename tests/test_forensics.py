"""Unit and functional tests for forensics.py (ELA & hotspot detection)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forensics import render_hotspot_overlay, run_ela_forensics
from generate_samples import generate_genuine_certificate, generate_tampered_certificate


def test_genuine_sample_passes_forensics() -> None:
    genuine_img, _ = generate_genuine_certificate()
    result = run_ela_forensics(genuine_img)
    assert result.hotspot_count == 0
    assert result.forensic_score >= 90.0
    assert result.adaptive_threshold >= 8.5
    assert result.heatmap_image.size == genuine_img.size
    assert result.overlay_image.size == genuine_img.size


def test_tampered_sample_detects_hotspots() -> None:
    tampered_img, _ = generate_tampered_certificate()
    result = run_ela_forensics(tampered_img)
    assert result.hotspot_count >= 2
    assert result.forensic_score < 35.0
    assert result.tampered_area_ratio > 0.0
    assert all(h.area_px >= 120 for h in result.hotspots)


def test_border_frame_does_not_trigger_false_positive() -> None:
    # Create an image with a sharp decorative border inside outer margin only
    img = Image.new("RGB", (800, 600), (248, 246, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([4, 4, 795, 595], outline=(20, 40, 80), width=4)
    # Re-compress once at Q=90 like a standard certificate
    import io

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    clean_img = Image.open(buf).convert("RGB")

    result = run_ela_forensics(clean_img)
    assert result.hotspot_count == 0
    assert result.forensic_score >= 95.0


def test_dynamic_overlay_alpha_rendering() -> None:
    tampered_img, _ = generate_tampered_certificate()
    res = run_ela_forensics(tampered_img, overlay_alpha=0.25)
    overlay_high = render_hotspot_overlay(
        res.original_image,
        res.heatmap_image,
        res.hotspots,
        alpha=0.75,
    )
    assert overlay_high.size == tampered_img.size
    assert not np.array_equal(
        np.asarray(res.overlay_image),
        np.asarray(overlay_high),
    )
