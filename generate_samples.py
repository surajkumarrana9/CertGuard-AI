"""
Programmatic Demo & Benchmark Certificate Generator for CertGuard-AI.

Creates realistic genuine and tampered academic certificates/marksheets
(with altered Student Name and CGPA on the tampered sample) so the Streamlit
application and benchmark suite work immediately out of the box.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
GENUINE_FILENAME = "sample_genuine.jpg"
TAMPERED_FILENAME = "sample_tampered.jpg"


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Load a crisp TrueType font across Windows and Linux environments."""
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
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - Pillow < 10 fallback
        return ImageFont.load_default()


def _draw_base_certificate(
    student_name: str = "AARAV PRAKASH",
    roll_no: str = "SBU2023MCA042",
    course_name: str = "Master of Computer Applications (MCA)",
    cgpa_text: str = "8.64 / 10.0",
    percentage_text: str = "86.40%",
    issue_date: str = "18-06-2026",
) -> Image.Image:
    """Render a realistic 1400x990 academic certificate / marksheet canvas."""
    width, height = 1400, 990
    # Warm off-white parchment canvas
    img = Image.new("RGB", (width, height), (249, 247, 240))
    draw = ImageDraw.Draw(img)

    # Outer and inner ornamental frames (well within outer margin)
    navy = (22, 42, 74)
    gold = (176, 138, 62)
    slate = (55, 65, 81)
    muted = (100, 116, 139)

    draw.rectangle([24, 24, width - 24, height - 24], outline=navy, width=5)
    draw.rectangle([36, 36, width - 36, height - 36], outline=gold, width=2)

    # Top institution header banner
    draw.rectangle([38, 38, width - 38, 165], fill=navy)
    font_univ = _load_font(40, bold=True)
    font_sub = _load_font(22, bold=False)
    font_title = _load_font(32, bold=True)
    font_label = _load_font(25, bold=True)
    font_value = _load_font(26, bold=False)
    font_small = _load_font(19, bold=False)

    draw.text(
        (width // 2, 78),
        "EASTERN INSTITUTE OF TECHNOLOGY & RESEARCH",
        fill=(255, 255, 255),
        font=font_univ,
        anchor="mm",
    )
    draw.text(
        (width // 2, 126),
        "OFFICE OF THE CONTROLLER OF EXAMINATIONS  |  RANCHI",
        fill=(226, 200, 130),
        font=font_sub,
        anchor="mm",
    )

    # Certificate title
    draw.text(
        (width // 2, 222),
        "CONSOLIDATED GRADE STATEMENT & PROVISIONAL CERTIFICATE",
        fill=navy,
        font=font_title,
        anchor="mm",
    )
    draw.line([(240, 252), (width - 240, 252)], fill=gold, width=3)

    # Certification prose line
    draw.text(
        (110, 290),
        "This is to certify that the academic record detailed below is officially verified:",
        fill=slate,
        font=font_sub,
    )

    # Structured academic field rows
    rows = [
        ("Student Name", student_name),
        ("Roll / Enrollment Number", roll_no),
        ("Course / Program", course_name),
        ("CGPA", cgpa_text),
        ("Percentage", percentage_text),
        ("Date of Issue", issue_date),
    ]

    row_y = 355
    row_h = 74
    for idx, (lbl, val) in enumerate(rows):
        bg_fill = (242, 239, 229) if idx % 2 == 0 else (252, 251, 247)
        draw.rectangle(
            [110, row_y, width - 110, row_y + row_h - 8],
            fill=bg_fill,
            outline=(214, 211, 200),
            width=1,
        )
        draw.text((140, row_y + 20), f"{lbl} :", fill=navy, font=font_label)
        draw.text((530, row_y + 20), val, fill=(17, 24, 39), font=font_value)
        row_y += row_h

    # Official Seal & Signatures footer
    seal_cx, seal_cy = 240, 865
    draw.ellipse(
        [seal_cx - 64, seal_cy - 64, seal_cx + 64, seal_cy + 64],
        outline=navy,
        width=3,
    )
    draw.ellipse(
        [seal_cx - 52, seal_cy - 52, seal_cx + 52, seal_cy + 52],
        outline=gold,
        width=2,
    )
    draw.text((seal_cx, seal_cy - 10), "VERIFIED", fill=navy, font=font_small, anchor="mm")
    draw.text((seal_cx, seal_cy + 14), "REGISTRAR", fill=gold, font=font_small, anchor="mm")

    draw.line([(930, 875), (1260, 875)], fill=navy, width=2)
    draw.text(
        (1095, 898),
        "Controller of Examinations",
        fill=slate,
        font=font_small,
        anchor="mm",
    )

    return img


def generate_genuine_certificate() -> Tuple[Image.Image, bytes]:
    """
    Generate a genuine certificate uniformly compressed at JPEG Q=90.
    Returns (PIL Image, raw JPEG bytes).
    """
    img = _draw_base_certificate()
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    raw_bytes = buf.getvalue()
    buf.seek(0)
    with Image.open(buf) as loaded:
        loaded.load()
        return loaded.convert("RGB"), raw_bytes


def generate_tampered_certificate() -> Tuple[Image.Image, bytes]:
    """
    Simulate realistic certificate tampering:
    1. Start from an authentic certificate compressed at JPEG Q=72.
    2. Alter Student Name and CGPA using crisp pasted/redrawn patches.
    3. Re-save at JPEG Q=98 so localized compression/edge anomalies stand out under ELA.
    """
    base_img = _draw_base_certificate(
        student_name="AARAV PRAKASH",
        cgpa_text="7.15 / 10.0",
        percentage_text="71.50%",
    )
    # Simulate original issued scan/JPEG compressed at Q=72
    orig_buf = io.BytesIO()
    base_img.save(orig_buf, format="JPEG", quality=72)
    orig_buf.seek(0)
    with Image.open(orig_buf) as compressed_base:
        compressed_base.load()
        tampered = compressed_base.convert("RGB")

    draw = ImageDraw.Draw(tampered)
    font_value = _load_font(26, bold=False)

    # Tampering Target 1: Overwrite Student Name row (row idx 0: y=355..421)
    name_box = [520, 362, 920, 414]
    draw.rectangle(name_box, fill=(242, 239, 229))
    draw.text((530, 375), "VIKRAMADITYA SINGH", fill=(10, 15, 28), font=font_value)

    # Tampering Target 2: Overwrite CGPA row (row idx 3: y=577..643)
    cgpa_box = [520, 584, 760, 636]
    draw.rectangle(cgpa_box, fill=(252, 251, 247))
    draw.text((530, 597), "9.85 / 10.0", fill=(10, 15, 28), font=font_value)

    # Simulate localized copy-paste / retouching high-frequency residuals
    # inside the two forged patches so ELA highlights both regions distinctly
    arr = np.asarray(tampered, dtype=np.int16)
    rng = np.random.default_rng(42)
    for (x1, y1, x2, y2) in (name_box, cgpa_box):
        patch_h, patch_w = y2 - y1, x2 - x1
        yy, xx = np.ogrid[:patch_h, :patch_w]
        # 2x2 micro-block splice texture + color-channel edge mismatch
        hf_grid = ((((xx // 2) + (yy // 2)) % 2) * 2 - 1) * 22
        jitter = rng.integers(-12, 13, size=(patch_h, patch_w, 3), dtype=np.int16)
        arr[y1:y2, x1:x2] = np.clip(
            arr[y1:y2, x1:x2] + hf_grid[:, :, None] + jitter, 0, 255
        )
    tampered = Image.fromarray(arr.astype(np.uint8), mode="RGB")

    final_buf = io.BytesIO()
    tampered.save(final_buf, format="JPEG", quality=100, subsampling=0)
    raw_bytes = final_buf.getvalue()
    final_buf.seek(0)
    with Image.open(final_buf) as loaded:
        loaded.load()
        return loaded.convert("RGB"), raw_bytes


def ensure_demo_samples(
    output_dir: Optional[Path | str] = None,
    force_regenerate: bool = False,
) -> Tuple[Path, Path]:
    """
    Ensure `sample_genuine.jpg` and `sample_tampered.jpg` exist on disk for
    the One-Click Demo Lab and return their Paths.
    """
    target_dir = Path(output_dir) if output_dir else DEFAULT_SAMPLES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    genuine_path = target_dir / GENUINE_FILENAME
    tampered_path = target_dir / TAMPERED_FILENAME

    if force_regenerate or not genuine_path.exists():
        _, genuine_bytes = generate_genuine_certificate()
        genuine_path.write_bytes(genuine_bytes)

    if force_regenerate or not tampered_path.exists():
        _, tampered_bytes = generate_tampered_certificate()
        tampered_path.write_bytes(tampered_bytes)

    return genuine_path, tampered_path


def main() -> None:
    """CLI entrypoint to generate initial genuine and tampered demo certificates."""
    genuine_path, tampered_path = ensure_demo_samples(force_regenerate=True)
    print(f"Generated genuine sample : {genuine_path} ({genuine_path.stat().st_size} bytes)")
    print(f"Generated tampered sample: {tampered_path} ({tampered_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
