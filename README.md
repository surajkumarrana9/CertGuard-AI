<div align="center">

# 🛡️ CertGuard-AI
### An AI-Based Academic Certificate Verification and Forgery Detection System

[![Python 3.11](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.56-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![OpenCV](https://img.shields.io/badge/OpenCV-ELA%20Forensics-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![EasyOCR](https://img.shields.io/badge/EasyOCR-CRAFT%20%2B%20CRNN-10B981?style=for-the-badge)](https://github.com/JaidedAI/EasyOCR)
[![Tests](https://img.shields.io/badge/Pytest-15%2F15%20Passing-10B981?style=for-the-badge&logo=pytest&logoColor=white)](#automated-testing)
[![CPU Ready](https://img.shields.io/badge/Inference-CPU%20Only-22D3EE?style=for-the-badge)](#)
[![In-Memory](https://img.shields.io/badge/Privacy-100%25%20In--Memory-10B981?style=for-the-badge)](#)

**100% In-Memory Processing • Zero Disk Persistence • SHA-256 Verified • Executive A4 PDF Audit Reports**

</div>

---

## Overview

**CertGuard-AI** is an end-to-end digital image forensics and optical character verification system built to screen academic certificates, consolidated marksheets, provisional degree certificates, and internship certificates for localized tampering and textual/domain anomalies on standard **CPU-only** hardware.

It fuses **Error Level Analysis (ELA)** computer-vision tampering localization (**70% weight**) with **EasyOCR (`CRAFT` + `CRNN`)** academic field extraction and domain validation (**30% weight**) inside an executive dark-mode **Cyber-Forensic Lab** dashboard, exporting a cryptographic **A4 PDF Forensic Audit Report**.

---

## Academic Credits

| Role | Details |
|---|---|
| **Developers** | **Suraj Kumar Rana** (`SBU2501684`) & **Krishna Mahto** (`SBU2501763`) |
| **Program & Institution** | MCA (2025–2027), Department of CSE, **Sarala Birla University, Ranchi** |
| **Project Guide** | **Dr. Rohit Kumar Yadav** (Assistant Professor, CSE) |

---

## Key Features

- **Privacy-First In-Memory Ingestion (`utils.py`)**
  - Strict **magic-byte signature verification** (`\xff\xd8\xff` JPEG, `\x89PNG\r\n\x1a\n` PNG, `%PDF` PDF) to reject spoofed file extensions.
  - Strict **10 MB** payload cap and real-time **SHA-256** cryptographic fingerprint.
  - Zero disk writes for uploaded certificates (`io.BytesIO`); Page 1 of uploaded PDFs rendered at **200 DPI** via **PyMuPDF**.
- **Digital Image Forensics & ELA Hotspot Engine (`forensics.py`)**
  - In-memory JPEG re-compression at Quality **`Q = 90`** and pixel-wise absolute difference (`ImageChops.difference` + NumPy).
  - Amplified **`COLORMAP_JET`** forensic heatmap and live alpha-blended tampering overlay (`α = 0.20–0.80`).
  - **Adaptive Thresholding:** $\text{threshold} = \max(\mu + 3.0\sigma,\; 8.5)$.
  - **Morphological Closing & Connected Components:** `cv2.MORPH_CLOSE` + `cv2.connectedComponentsWithStats` with geometric border-strip, aspect-ratio, and speck filtering so decorative certificate frames do not trigger false positives.
  - Calibrated **Forensic Integrity Score (0–100)**.
- **Generalized OCR & Academic Field Validation (`ocr_engine.py`)**
  - Aspect-preserving resize (`max_width = 1600 px`) and `@st.cache_resource` cached English **EasyOCR** reader.
  - Horizontal bounding-box line grouping + spatial box pairing (handling split `Roll` / `Enrollment Number` boxes) and generic regex extraction across varied templates for:
    - **Student Name**
    - **Roll / Enrollment Number** (5–20 char alphanumeric/numeric IDs such as `SBU2023MCA042`)
    - **Course / Program**
    - **CGPA / Percentage / Marks** (`0.0–10.0` CGPA, `0–100%` Percentage, marks fraction checks)
    - **Issue Date** (calendar validation)
- **Weighted Score Fusion & Verdict Engine (`utils.py` & `config.py`)**
  $$\text{Overall Score} = 0.70 \times \text{Forensic Integrity Score} + 0.30 \times \text{OCR Confidence Score}$$
  - **`>= 75%`** → **`VERIFIED`** (Low risk; no significant tampering hotspots; clear, valid text)
  - **`50% – 74%`** → **`MODERATE`** (Minor compression anomalies or low OCR clarity; manual review recommended)
  - **`< 50%`** → **`SUSPICIOUS`** (Localized tampering hotspots detected; high likelihood of forgery)
- **Executive A4 PDF Forensic Audit Report (`report_generator.py`)**
  - In-memory **FPDF2** report featuring non-overlapping verdict banner, raw 64-char SHA-256 digest, 2-column high-resolution visual evidence panels (`89.3 mm` wide: Original, ELA JET Heatmap, Hotspot Overlay, ELA Diagnostic Telemetry), academic fields audit table, hotspot coordinates table, and screening disclaimer.
- **Cyber-Forensic SaaS Dashboard (`app.py` & `.streamlit/config.toml`)**
  - Locked high-contrast dark theme (`#070B14` canvas, `#22D3EE` cyan & `#10B981` emerald accents, `Plus Jakarta Sans` + `Inter` + `JetBrains Mono`).
  - One-Click **Interactive Demo Lab** (`Load Genuine Sample` / `Load Tampered Sample`) + 3-tab Inspection Studio (`Forensic Inspection`, `OCR & Field Audit`, `SHA-256 & PDF Report`).

---

## System Architecture

```mermaid
flowchart LR
    A["Upload JPG / PNG / PDF (<= 10 MB)"] --> B["Magic-Byte & Size Check + SHA-256 (utils.py)"]
    B -->|PDF Page 1 @ 200 DPI| C["RGB In-Memory Image"]
    B -->|JPG / PNG| C
    C --> D["ELA Q=90 + JET Heatmap + Hotspot Engine (forensics.py)"]
    C --> E["EasyOCR CRAFT+CRNN + Field Validation (ocr_engine.py)"]
    D -->|70% Weight| F["Weighted Score Fusion & Verdict (utils.py)"]
    E -->|30% Weight| F
    F --> G["Cyber-Forensic Dashboard (app.py)"]
    F --> H["A4 PDF Forensic Audit Report (report_generator.py)"]
```

---

## Verified Benchmarks & Test Coverage

| Verification Check | Scope | Observed Result |
|---|---|---|
| **Pytest Suite (`pytest -v`)** | `tests/test_utils.py`, `test_forensics.py`, `test_ocr.py`, `test_report.py` | **15 / 15 passed** |
| **Demo Sample Benchmark** | `samples/sample_genuine.jpg` vs. `samples/sample_tampered.jpg` | Genuine: `100.0` Forensic (`0` hotspots); Tampered: `0.0` Forensic (`2` localized hotspots on Name & CGPA) |
| **Real EasyOCR Inference** | `samples/sample_genuine.jpg` | `OCR Score: 91.36%`; `SBU2023MCA042`, `Master of Computer Applications (MCA)`, `8.64 CGPA`, `18-06-2026` all `VALID` |
| **40-File Benchmark Dataset** | `test_dataset/genuine/` (20) & `test_dataset/fake/` (20) across JPG/PNG/PDF | `40 / 40` pass magic-byte & `< 10 MB` ingestion; `10/10` genuine JPGs score `100.0` (`0` hotspots); `20/20` fake files flag localized hotspots (`0.0` score) |

---

## Project Structure

```text
CertGuard-AI/
├── .streamlit/
│   └── config.toml           # Locked dark theme & 10 MB server upload limit
├── app.py                    # Executive Cyber-Forensic Streamlit dashboard
├── config.py                 # Thresholds, weights, regex rules, file limits, palette
├── utils.py                  # Magic-byte check, 10 MB cap, SHA-256, 200 DPI PDF, fusion
├── forensics.py              # ELA (Q=90), JET heatmap, adaptive hotspot detection & scoring
├── ocr_engine.py             # EasyOCR inference, spatial/line grouping & domain validation
├── report_generator.py       # FPDF2 A4 PDF Forensic Audit Report generator
├── generate_samples.py       # Programmatic demo generator (samples/)
├── build_test_dataset.py     # 40-file multi-format benchmark dataset generator (test_dataset/)
├── samples/                  # Pre-built demo samples (sample_genuine.jpg, sample_tampered.jpg)
├── test_dataset/
│   ├── genuine/              # 20 varied genuine certificates (.jpg, .png, .pdf)
│   └── fake/                 # 20 varied forged/tampered certificates (.jpg, .png, .pdf)
├── tests/                    # Pytest unit & functional test suite
│   ├── test_forensics.py
│   ├── test_ocr.py
│   ├── test_report.py
│   └── test_utils.py
├── Dockerfile                # Lightweight CPU-only container (Hugging Face Spaces ready)
├── requirements.txt          # CPU-compatible pinned dependencies
├── .gitignore
└── README.md
```

---

## Quick Start (Local CPU)

```bash
# 1. Clone the repository
git clone https://github.com/surajkumarrana9/CertGuard-AI.git
cd CertGuard-AI

# 2. (Recommended) Create and activate a Python 3.11 virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate demo samples & optional 40-file benchmark dataset
python generate_samples.py
python build_test_dataset.py

# 5. Run the automated Pytest suite
pytest -v

# 6. Launch the CertGuard-AI dashboard
streamlit run app.py
```

---

## Docker / Hugging Face Spaces Deployment

```bash
docker build -t certguard-ai .
docker run -p 7860:7860 certguard-ai
```
Open `http://localhost:7860` in your browser. The container runs as a non-root user on port `7860` with CPU-only PyTorch wheels.

---

## Automated Testing

Run the unit and functional test suite covering magic-byte/spoof validation, 200 DPI PDF rendering, ELA hotspot detection & border filtering, OCR line grouping & alphanumeric roll extraction, and A4 PDF report generation:

```bash
pytest -v
```

---

## Screening Disclaimer

CertGuard-AI performs automated Error Level Analysis (ELA) and OCR-based consistency screening in memory. Heavy social-media re-compression, low-DPI scans, or lossless vector exports can affect ELA residuals. Always corroborate flagged documents with the issuing university registry before taking formal action.
