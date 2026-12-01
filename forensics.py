"""
Digital Image Forensics & Error Level Analysis (ELA) Hotspot Detection Engine.

Performs in-memory JPEG re-compression (Q=90), pixel-wise error amplification,
COLORMAP_JET heatmap generation, adaptive thresholding, morphological closing,
connected-component hotspot isolation with geometric border/speck filtering,
and Forensic Integrity Score computation.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageChops

import config


@dataclass(frozen=True)
class HotspotRegion:
    """Detected suspicious tampering hotspot metadata."""

    hotspot_id: int
    x: int
    y: int
    width: int
    height: int
    area_px: int
    mean_intensity: float
    max_intensity: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "Hotspot ID": f"#{self.hotspot_id}",
            "Coordinates (x, y, w, h)": f"({self.x}, {self.y}, {self.width}, {self.height})",
            "Area (px²)": int(self.area_px),
            "Mean Intensity": round(float(self.mean_intensity), 2),
            "Peak Intensity": round(float(self.max_intensity), 2),
        }


@dataclass
class ForensicsResult:
    """Complete output of the ELA forensic analysis pipeline."""

    forensic_score: float
    hotspot_count: int
    hotspots: List[HotspotRegion]
    original_image: Image.Image
    heatmap_image: Image.Image
    overlay_image: Image.Image
    ela_mean: float
    ela_std: float
    adaptive_threshold: float
    tampered_area_ratio: float


def _recompress_jpeg_in_memory(image: Image.Image, quality: int = config.ELA_JPEG_QUALITY) -> Image.Image:
    """Re-save an RGB image in memory as JPEG at `quality` and reload it."""
    rgb_img = image.convert("RGB")
    buffer = io.BytesIO()
    rgb_img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as recomp:
        recomp.load()
        return recomp.convert("RGB")


def _is_border_or_line_artifact(
    x: int,
    y: int,
    w: int,
    h: int,
    area: int,
    img_w: int,
    img_h: int,
) -> bool:
    """
    Filter out decorative certificate frame borders, thin divider lines,
    and edge-hugging compression strips so they do not trigger false positives.
    """
    if area < config.MIN_HOTSPOT_AREA_PX:
        return True

    short_side = max(1, min(w, h))
    long_side = max(w, h)
    aspect_ratio = long_side / short_side

    # Reject very thin elongated strokes/lines
    if aspect_ratio > config.MAX_HOTSPOT_ASPECT_RATIO:
        return True

    # Reject sparse hollow frames (bounding box mostly empty)
    bbox_area = max(1, w * h)
    fill_ratio = area / bbox_area
    if fill_ratio < config.MIN_FILL_RATIO and long_side > min(img_w, img_h) * 0.25:
        return True

    # Reject components sitting inside the outer border margin strip
    margin_x = max(6, int(img_w * config.EDGE_BORDER_MARGIN_RATIO))
    margin_y = max(6, int(img_h * config.EDGE_BORDER_MARGIN_RATIO))

    in_left_strip = (x + w) <= margin_x
    in_right_strip = x >= (img_w - margin_x)
    in_top_strip = (y + h) <= margin_y
    in_bottom_strip = y >= (img_h - margin_y)

    if in_left_strip or in_right_strip or in_top_strip or in_bottom_strip:
        return True

    # Also reject very thin strips that hug an image boundary
    touches_edge = x <= 2 or y <= 2 or (x + w) >= (img_w - 2) or (y + h) >= (img_h - 2)
    if touches_edge and (short_side <= 16 or aspect_ratio > 4.5):
        return True

    return False


def render_hotspot_overlay(
    original_image: Image.Image,
    heatmap_image: Image.Image,
    hotspots: List[HotspotRegion],
    alpha: float = config.DEFAULT_OVERLAY_ALPHA,
) -> Image.Image:
    """
    Create an alpha-blended tampering overlay on the original certificate with
    crisp bounding boxes drawn around each detected hotspot.
    """
    alpha_clamped = max(0.05, min(0.95, float(alpha)))
    orig_rgb = np.asarray(original_image.convert("RGB"), dtype=np.uint8)
    heat_rgb = np.asarray(heatmap_image.convert("RGB"), dtype=np.uint8)

    if orig_rgb.shape != heat_rgb.shape:
        heat_rgb = cv2.resize(
            heat_rgb,
            (orig_rgb.shape[1], orig_rgb.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    blended_rgb = cv2.addWeighted(
        orig_rgb,
        1.0 - alpha_clamped,
        heat_rgb,
        alpha_clamped,
        0.0,
    )

    # Draw crisp forensic bounding boxes + corner tags in RGB
    box_color = (239, 68, 68)  # Crimson #EF4444
    accent_color = (254, 240, 138)  # High-contrast pale yellow for label text
    img_h, img_w = blended_rgb.shape[:2]
    thickness = max(2, int(round(min(img_w, img_h) / 450)))

    for hs in hotspots:
        x1, y1 = hs.x, hs.y
        x2, y2 = min(img_w - 1, hs.x + hs.width), min(img_h - 1, hs.y + hs.height)
        cv2.rectangle(blended_rgb, (x1, y1), (x2, y2), box_color, thickness)

        label = f"#{hs.hotspot_id}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.45, min(0.85, img_w / 1800.0))
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)
        tag_y1 = max(0, y1 - th - baseline - 6)
        tag_y2 = tag_y1 + th + baseline + 6
        tag_x2 = min(img_w - 1, x1 + tw + 10)
        cv2.rectangle(blended_rgb, (x1, tag_y1), (tag_x2, tag_y2), box_color, -1)
        cv2.putText(
            blended_rgb,
            label,
            (x1 + 5, tag_y2 - baseline - 2),
            font,
            font_scale,
            accent_color,
            1,
            cv2.LINE_AA,
        )

    return Image.fromarray(blended_rgb, mode="RGB")


def _compute_forensic_score(
    hotspots: List[HotspotRegion],
    ela_mean: float,
    adaptive_threshold: float,
    total_pixels: int,
) -> Tuple[float, float]:
    """
    Compute calibrated Forensic Integrity Score (0-100) and tampered area ratio.
    """
    if not hotspots or total_pixels <= 0:
        # Clean image; mild baseline adjustment only if global noise is unusually high
        baseline_penalty = max(0.0, (ela_mean - 4.5) * 1.5)
        score = max(85.0, min(100.0, config.FORENSIC_BASE_SCORE - baseline_penalty))
        return round(score, 2), 0.0

    total_hotspot_area = sum(h.area_px for h in hotspots)
    tampered_area_ratio = min(1.0, total_hotspot_area / float(total_pixels))
    peak_intensity = max(h.max_intensity for h in hotspots)
    avg_hotspot_intensity = sum(h.mean_intensity for h in hotspots) / len(hotspots)

    count_penalty = min(
        config.FORENSIC_MAX_COUNT_PENALTY,
        len(hotspots) * config.FORENSIC_COUNT_PENALTY,
    )
    area_penalty = min(
        config.FORENSIC_MAX_AREA_PENALTY,
        tampered_area_ratio * config.FORENSIC_AREA_PENALTY_FACTOR,
    )
    peak_excess = max(0.0, peak_intensity - adaptive_threshold)
    mean_excess = max(0.0, avg_hotspot_intensity - (adaptive_threshold * 0.6))
    intensity_penalty = min(
        config.FORENSIC_MAX_INTENSITY_PENALTY,
        (peak_excess * config.FORENSIC_INTENSITY_PENALTY_FACTOR)
        + (mean_excess * config.FORENSIC_MEAN_INTENSITY_FACTOR),
    )

    score = config.FORENSIC_BASE_SCORE - (
        count_penalty + area_penalty + intensity_penalty
    )
    score = max(0.0, min(100.0, score))
    return round(score, 2), round(tampered_area_ratio, 6)


def run_ela_forensics(
    image: Image.Image,
    overlay_alpha: float = config.DEFAULT_OVERLAY_ALPHA,
    jpeg_quality: int = config.ELA_JPEG_QUALITY,
) -> ForensicsResult:
    """
    Execute the complete ELA forensic analysis pipeline on an RGB PIL image.
    """
    orig_rgb = image.convert("RGB")
    recomp_rgb = _recompress_jpeg_in_memory(orig_rgb, quality=jpeg_quality)

    # Pixel-wise absolute difference in [0, 255]
    diff_img = ImageChops.difference(orig_rgb, recomp_rgb)
    diff_arr = np.asarray(diff_img, dtype=np.float32)

    # Per-pixel ELA error intensity map
    ela_map = np.mean(diff_arr, axis=2)

    ela_mean = float(np.mean(ela_map))
    ela_std = float(np.std(ela_map))
    adaptive_threshold = max(
        ela_mean + config.ELA_THRESHOLD_STD_FACTOR * ela_std,
        config.ELA_THRESHOLD_FLOOR,
    )

    # Binary thresholding + morphological closing to connect edited strokes
    binary_mask = (ela_map > adaptive_threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, config.MORPH_KERNEL_SIZE)
    closed_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        closed_mask, connectivity=8
    )

    img_h, img_w = ela_map.shape
    raw_hotspots: List[Tuple[float, HotspotRegion]] = []

    for label_idx in range(1, num_labels):
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_idx, cv2.CC_STAT_AREA])

        if _is_border_or_line_artifact(x, y, w, h, area, img_w, img_h):
            continue

        roi_labels = labels[y : y + h, x : x + w]
        roi_ela = ela_map[y : y + h, x : x + w]
        component_pixels = roi_ela[roi_labels == label_idx]
        if component_pixels.size == 0:
            continue

        core_mask = component_pixels > adaptive_threshold
        core_pixels = int(np.sum(core_mask))
        if core_pixels < config.MIN_HOTSPOT_CORE_PIXELS:
            continue

        mean_int = float(np.mean(component_pixels[core_mask]))
        max_int = float(np.max(component_pixels))
        severity = area * mean_int

        raw_hotspots.append(
            (
                severity,
                HotspotRegion(
                    hotspot_id=0,
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    area_px=area,
                    mean_intensity=mean_int,
                    max_intensity=max_int,
                ),
            )
        )

    # Sort descending by severity and assign sequential IDs
    raw_hotspots.sort(key=lambda item: item[0], reverse=True)
    hotspots: List[HotspotRegion] = [
        HotspotRegion(
            hotspot_id=idx,
            x=reg.x,
            y=reg.y,
            width=reg.width,
            height=reg.height,
            area_px=reg.area_px,
            mean_intensity=reg.mean_intensity,
            max_intensity=reg.max_intensity,
        )
        for idx, (_, reg) in enumerate(raw_hotspots, start=1)
    ]

    # Generate amplified COLORMAP_JET forensic heatmap
    ela_amplified = np.clip(ela_map * config.ELA_AMPLIFY_SCALE, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(ela_amplified, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    heatmap_image = Image.fromarray(heatmap_rgb, mode="RGB")

    overlay_image = render_hotspot_overlay(
        orig_rgb,
        heatmap_image,
        hotspots,
        alpha=overlay_alpha,
    )

    forensic_score, tampered_area_ratio = _compute_forensic_score(
        hotspots=hotspots,
        ela_mean=ela_mean,
        adaptive_threshold=adaptive_threshold,
        total_pixels=img_w * img_h,
    )

    return ForensicsResult(
        forensic_score=forensic_score,
        hotspot_count=len(hotspots),
        hotspots=hotspots,
        original_image=orig_rgb,
        heatmap_image=heatmap_image,
        overlay_image=overlay_image,
        ela_mean=round(ela_mean, 3),
        ela_std=round(ela_std, 3),
        adaptive_threshold=round(adaptive_threshold, 3),
        tampered_area_ratio=tampered_area_ratio,
    )
