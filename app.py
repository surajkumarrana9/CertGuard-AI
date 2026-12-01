"""
CertGuard-AI: An AI-Based Academic Certificate Verification and Forgery Detection System.

Executive Cyber-Forensic SaaS Dashboard & Interactive UI/UX.
Developed by: Suraj Kumar Rana (SBU2501684) & Krishna Mahto (SBU2501763)
Program & Institution: MCA (2025-2027), Dept. of CSE, Sarala Birla University, Ranchi
Guided by: Dr. Rohit Kumar Yadav (Assistant Professor, CSE)
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import streamlit as st

import config
from forensics import ForensicsResult, render_hotspot_overlay, run_ela_forensics
from generate_samples import ensure_demo_samples
from ocr_engine import OCRResult, get_ocr_reader, run_ocr_pipeline
from report_generator import generate_audit_pdf
from utils import (
    DocumentPayload,
    FileValidationError,
    FusionVerdict,
    compute_weighted_fusion,
    format_file_size,
    ingest_document,
)

# =============================================================================
# Page Configuration (Must be the first Streamlit call)
# =============================================================================
st.set_page_config(
    page_title="CertGuard-AI | Academic Certificate Forensics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# Executive Cyber-Forensic SaaS CSS Injection
# =============================================================================
def _inject_custom_css() -> None:
    """Inject high-contrast Cyber-Forensic SaaS typography, layout, and widget overrides."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        :root {
            --cg-bg: #070B14;
            --cg-surface: #0E1525;
            --cg-surface-elevated: rgba(14, 21, 37, 0.86);
            --cg-border: rgba(148, 163, 184, 0.14);
            --cg-border-accent: rgba(34, 211, 238, 0.34);
            --cg-cyan: #22D3EE;
            --cg-emerald: #10B981;
            --cg-amber: #F59E0B;
            --cg-rose: #F43F5E;
            --cg-text: #F1F5F9;
            --cg-text-muted: #94A3B8;
        }

        /* Base Canvas & Typography */
        html, body, [class*="css"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--cg-text);
        }

        .stApp {
            background:
                radial-gradient(ellipse 68% 42% at 20% 0%, rgba(34, 211, 238, 0.10) 0%, transparent 65%),
                radial-gradient(ellipse 52% 36% at 86% 6%, rgba(16, 185, 129, 0.07) 0%, transparent 60%),
                #070B14;
        }

        /* Clean Chrome & Generous Container Rhythm */
        #MainMenu, footer { visibility: hidden; }
        header[data-testid="stHeader"] {
            background: rgba(7, 11, 20, 0.65);
            backdrop-filter: blur(10px);
            border-bottom: 1px solid rgba(148, 163, 184, 0.08);
        }

        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2.8rem;
            max-width: 1360px;
        }

        h1, h2, h3, h4 {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
            color: #F8FAFC !important;
            letter-spacing: -0.02em;
        }

        code, pre, .mono {
            font-family: 'JetBrains Mono', monospace !important;
        }

        /* Sidebar Surface */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #090E1A 0%, #070B14 100%) !important;
            border-right: 1px solid var(--cg-border) !important;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem;
        }

        /* Hero Banner with Soft Ambient Glow */
        .cg-hero-shell {
            position: relative;
            border-radius: 16px;
            background: linear-gradient(135deg, rgba(14, 21, 37, 0.94) 0%, rgba(9, 14, 26, 0.98) 100%);
            border: 1px solid rgba(148, 163, 184, 0.16);
            padding: 1.35rem 1.7rem;
            margin-bottom: 1.5rem;
            box-shadow:
                0 0 0 1px rgba(34, 211, 238, 0.06),
                0 20px 50px -22px rgba(34, 211, 238, 0.25);
            overflow: hidden;
        }
        .cg-hero-shell::before {
            content: "";
            position: absolute;
            inset: 0 0 auto 0;
            height: 2px;
            background: linear-gradient(90deg, transparent 0%, #22D3EE 35%, #10B981 65%, transparent 100%);
            opacity: 0.85;
        }
        .cg-hero-flex {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1.15rem;
        }
        .cg-hero-eyebrow {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #22D3EE;
            margin-bottom: 0.35rem;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }
        .cg-hero-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #10B981;
            box-shadow: 0 0 8px #10B981;
            display: inline-block;
        }
        .cg-hero-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.75rem;
            font-weight: 800;
            color: #F8FAFC;
            margin: 0;
            line-height: 1.15;
            letter-spacing: -0.025em;
        }
        .cg-hero-sub {
            font-size: 0.92rem;
            color: #94A3B8;
            margin-top: 0.3rem;
            font-weight: 400;
        }
        .cg-pill-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
        }
        .cg-pill {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            padding: 0.36rem 0.72rem;
            border-radius: 999px;
            border: 1px solid var(--cg-border);
            background: rgba(15, 23, 42, 0.85);
            color: #CBD5E1;
            white-space: nowrap;
        }
        .cg-pill-emerald {
            border-color: rgba(16, 185, 129, 0.36);
            background: rgba(16, 185, 129, 0.10);
            color: #34D399;
        }
        .cg-pill-cyan {
            border-color: rgba(34, 211, 238, 0.36);
            background: rgba(34, 211, 238, 0.10);
            color: #67E8F9;
        }

        /* Executive Glass Cards (Subtle Hairline Borders) */
        .cg-card {
            background: var(--cg-surface-elevated);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid var(--cg-border);
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 0.9rem;
        }
        .cg-eyebrow {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #22D3EE;
            margin-bottom: 0.42rem;
        }
        .cg-card-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.02rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 0.25rem;
        }
        .cg-card-desc {
            font-size: 0.86rem;
            color: #94A3B8;
            line-height: 1.55;
        }

        /* =====================================================================
           CRITICAL OVERRIDE: File Uploader Dropzone (Zero White Flash / Contrast)
           ===================================================================== */
        [data-testid="stFileUploader"] {
            background: transparent !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background: linear-gradient(180deg, rgba(14, 21, 37, 0.92) 0%, rgba(10, 16, 29, 0.96) 100%) !important;
            border: 1px dashed rgba(34, 211, 238, 0.36) !important;
            border-radius: 14px !important;
            padding: 1.35rem 1.2rem !important;
            color: #E2E8F0 !important;
            transition: border-color 0.2s ease, background-color 0.2s ease, box-shadow 0.2s ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: rgba(34, 211, 238, 0.75) !important;
            background: rgba(15, 25, 45, 0.98) !important;
            box-shadow: 0 0 0 3px rgba(34, 211, 238, 0.09);
        }
        [data-testid="stFileUploaderDropzone"] * {
            color: #CBD5E1 !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] span {
            color: #F8FAFC !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] small {
            font-family: 'JetBrains Mono', monospace !important;
            color: #94A3B8 !important;
            font-size: 0.76rem !important;
        }
        [data-testid="stFileUploaderDropzone"] svg {
            fill: #22D3EE !important;
            color: #22D3EE !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background: #162238 !important;
            color: #F8FAFC !important;
            border: 1px solid rgba(34, 211, 238, 0.42) !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.84rem !important;
            padding: 0.42rem 0.95rem !important;
            transition: all 0.18s ease !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover,
        [data-testid="stFileUploaderDropzone"] button:focus {
            background: rgba(34, 211, 238, 0.18) !important;
            color: #FFFFFF !important;
            border-color: #22D3EE !important;
        }
        [data-testid="stFileUploaderFile"] {
            background: rgba(14, 21, 37, 0.95) !important;
            border: 1px solid var(--cg-border) !important;
            border-radius: 10px !important;
            padding: 0.55rem 0.75rem !important;
            color: #F1F5F9 !important;
        }
        [data-testid="stFileUploaderFile"] * {
            color: #E2E8F0 !important;
        }

        /* =====================================================================
           CRITICAL OVERRIDE: High-Contrast Buttons & Hover Elevation
           ===================================================================== */
        div.stButton > button,
        div.stDownloadButton > button {
            border-radius: 11px !important;
            font-family: 'Inter', sans-serif !important;
            font-weight: 700 !important;
            font-size: 0.88rem !important;
            letter-spacing: 0.01em !important;
            padding: 0.62rem 1.05rem !important;
            transition: transform 0.16s ease, box-shadow 0.2s ease, filter 0.18s ease, border-color 0.18s ease !important;
        }

        /* Primary Button (Load Genuine Sample & PDF Download CTA): Emerald -> Cyan gradient, sharp #04101A ink */
        div.stButton > button[kind="primary"],
        div.stButton > button[data-testid="stBaseButton-primary"],
        div.stDownloadButton > button {
            background: linear-gradient(135deg, #10B981 0%, #22D3EE 100%) !important;
            color: #04101A !important;
            border: 1px solid rgba(103, 232, 249, 0.65) !important;
            box-shadow: 0 8px 24px -8px rgba(34, 211, 238, 0.45) !important;
        }
        div.stButton > button[kind="primary"] *,
        div.stButton > button[data-testid="stBaseButton-primary"] *,
        div.stDownloadButton > button * {
            color: #04101A !important;
            font-weight: 700 !important;
        }
        div.stButton > button[kind="primary"]:hover,
        div.stButton > button[data-testid="stBaseButton-primary"]:hover,
        div.stDownloadButton > button:hover {
            transform: translateY(-1px) !important;
            filter: brightness(1.07) !important;
            box-shadow: 0 12px 28px -8px rgba(34, 211, 238, 0.6) !important;
            color: #04101A !important;
        }

        /* Secondary Button (Load Tampered Sample): Rose -> Amber high-contrast forensic alert style */
        div.stButton > button[kind="secondary"],
        div.stButton > button[data-testid="stBaseButton-secondary"] {
            background: linear-gradient(135deg, rgba(244, 63, 94, 0.22) 0%, rgba(245, 158, 11, 0.20) 100%) !important;
            color: #FFE4E6 !important;
            border: 1px solid rgba(244, 63, 94, 0.55) !important;
            box-shadow: 0 8px 22px -10px rgba(244, 63, 94, 0.42) !important;
        }
        div.stButton > button[kind="secondary"] *,
        div.stButton > button[data-testid="stBaseButton-secondary"] * {
            color: #FFE4E6 !important;
            font-weight: 700 !important;
        }
        div.stButton > button[kind="secondary"]:hover,
        div.stButton > button[data-testid="stBaseButton-secondary"]:hover {
            transform: translateY(-1px) !important;
            background: linear-gradient(135deg, rgba(244, 63, 94, 0.34) 0%, rgba(245, 158, 11, 0.30) 100%) !important;
            border-color: #FB7185 !important;
            box-shadow: 0 12px 26px -10px rgba(244, 63, 94, 0.58) !important;
            color: #FFFFFF !important;
        }
        div.stButton > button:active,
        div.stButton > button:focus-visible,
        div.stDownloadButton > button:active,
        div.stDownloadButton > button:focus-visible {
            outline: 2px solid #22D3EE !important;
            outline-offset: 2px !important;
        }

        /* Minimalist Forensic Radar Empty State */
        .cg-empty-stage {
            position: relative;
            border: 1px solid var(--cg-border);
            border-radius: 16px;
            background:
                radial-gradient(circle at 50% 42%, rgba(34, 211, 238, 0.08) 0%, transparent 55%),
                rgba(14, 21, 37, 0.62);
            padding: 2.6rem 1.5rem;
            text-align: center;
            margin-top: 0.75rem;
        }
        @keyframes radarPulse {
            0% { transform: scale(0.92); opacity: 0.75; }
            50% { transform: scale(1.04); opacity: 0.30; }
            100% { transform: scale(0.92); opacity: 0.75; }
        }
        .cg-radar-wrap {
            width: 78px;
            height: 78px;
            margin: 0 auto 1rem auto;
            display: flex;
            align-items: center;
            justify-content: center;
            position: relative;
        }
        .cg-radar-ring {
            position: absolute;
            inset: 0;
            border-radius: 50%;
            border: 1px solid rgba(34, 211, 238, 0.38);
            animation: radarPulse 3.2s ease-in-out infinite;
        }
        .cg-empty-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.15rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 0.35rem;
        }
        .cg-empty-desc {
            font-size: 0.88rem;
            color: #94A3B8;
            max-width: 560px;
            margin: 0 auto;
            line-height: 1.6;
        }

        /* 4-Card Executive Telemetry Strip */
        .cg-kpi {
            background: linear-gradient(180deg, rgba(14, 21, 37, 0.92) 0%, rgba(10, 16, 29, 0.95) 100%);
            border: 1px solid var(--cg-border);
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            min-height: 142px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 10px 28px -18px rgba(0, 0, 0, 0.7);
        }
        .cg-kpi-label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.70rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: #94A3B8;
        }
        .cg-kpi-num {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 2.05rem;
            font-weight: 800;
            line-height: 1.1;
            margin: 0.3rem 0;
            letter-spacing: -0.03em;
        }
        .cg-kpi-meta {
            font-size: 0.80rem;
            color: #CBD5E1;
            line-height: 1.4;
        }
        .cg-track {
            width: 100%;
            height: 7px;
            background: rgba(148, 163, 184, 0.14);
            border-radius: 999px;
            overflow: hidden;
            margin-top: 0.45rem;
            margin-bottom: 0.35rem;
        }
        @keyframes barShimmer {
            0% { background-position: 0% 50%; }
            100% { background-position: 200% 50%; }
        }
        .cg-fill {
            height: 100%;
            border-radius: 999px;
            background-size: 200% 100%;
            animation: barShimmer 3s linear infinite;
        }
        .cg-verdict-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.36rem 0.88rem;
            border-radius: 999px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.92rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            margin: 0.35rem 0;
        }

        /* Tabs Styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background: rgba(14, 21, 37, 0.85);
            padding: 5px;
            border-radius: 12px;
            border: 1px solid var(--cg-border);
            margin-bottom: 0.8rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            color: #94A3B8 !important;
            font-family: 'Inter', sans-serif;
            font-weight: 600;
            font-size: 0.88rem;
            padding: 8px 16px;
            border: 1px solid transparent;
        }
        .stTabs [aria-selected="true"] {
            background: rgba(34, 211, 238, 0.14) !important;
            color: #22D3EE !important;
            border: 1px solid rgba(34, 211, 238, 0.32) !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Forensic Telemetry Bar & Structured OCR Table */
        .cg-meta-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.75rem 1.4rem;
            align-items: center;
            background: rgba(14, 21, 37, 0.82);
            border: 1px solid var(--cg-border);
            border-radius: 12px;
            padding: 0.75rem 1.05rem;
            margin-bottom: 1rem;
            font-size: 0.82rem;
            color: #CBD5E1;
        }
        .cg-meta-item b {
            color: #94A3B8;
            font-weight: 600;
            margin-right: 0.25rem;
        }

        .cg-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.88rem;
            background: rgba(14, 21, 37, 0.78);
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid var(--cg-border);
        }
        .cg-table th {
            background: rgba(7, 11, 20, 0.92);
            color: #22D3EE;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            text-align: left;
            padding: 0.75rem 0.9rem;
            border-bottom: 1px solid var(--cg-border);
        }
        .cg-table td {
            padding: 0.72rem 0.9rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.09);
            color: #E2E8F0;
            vertical-align: middle;
        }
        .cg-table tr:last-child td {
            border-bottom: none;
        }
        .cg-status {
            font-family: 'JetBrains Mono', monospace;
            display: inline-block;
            padding: 0.2rem 0.58rem;
            border-radius: 999px;
            font-size: 0.71rem;
            font-weight: 700;
            letter-spacing: 0.05em;
        }
        .cg-status-valid {
            background: rgba(16, 185, 129, 0.14);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.38);
        }
        .cg-status-check {
            background: rgba(245, 158, 11, 0.14);
            color: #FBBF24;
            border: 1px solid rgba(245, 158, 11, 0.38);
        }
        .cg-status-missing {
            background: rgba(244, 63, 94, 0.14);
            color: #FDA4AF;
            border: 1px solid rgba(244, 63, 94, 0.38);
        }

        /* Sidebar Telemetry Badges */
        .cg-sb-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.5rem;
            margin-top: 0.45rem;
        }
        .cg-sb-badge {
            background: rgba(7, 11, 20, 0.78);
            border: 1px solid var(--cg-border);
            border-radius: 10px;
            padding: 0.52rem 0.62rem;
        }
        .cg-sb-k {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.64rem;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.07em;
        }
        .cg-sb-v {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            font-weight: 600;
            color: #F1F5F9;
            margin-top: 0.12rem;
        }

        /* Clean Expander & Metric Contrast */
        [data-testid="stMetric"] {
            background: rgba(14, 21, 37, 0.78);
            border: 1px solid var(--cg-border);
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
        }
        [data-testid="stMetricLabel"] { color: #94A3B8 !important; }
        [data-testid="stMetricValue"] {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            color: #F8FAFC !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_hero_header() -> None:
    """Render the executive Cyber-Forensic hero banner with ambient glow and status pills."""
    st.markdown(
        """
        <div class="cg-hero-shell">
            <div class="cg-hero-flex">
                <div>
                    <div class="cg-hero-eyebrow">
                        <span class="cg-hero-dot"></span>
                        DIGITAL DOCUMENT FORENSICS STUDIO
                    </div>
                    <h1 class="cg-hero-title">CertGuard-AI</h1>
                    <div class="cg-hero-sub">
                        Academic Certificate Authenticity &amp; Digital Tampering Lab
                    </div>
                </div>
                <div class="cg-pill-row">
                    <span class="cg-pill cg-pill-emerald">IN-MEMORY ONLY</span>
                    <span class="cg-pill cg-pill-cyan">SHA-256</span>
                    <span class="cg-pill">CPU READY</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> float:
    """Render compact telemetry badges, opacity slider, pipeline steps, and attribution."""
    with st.sidebar:
        st.markdown(
            """
            <div class="cg-card" style="padding: 0.95rem 1rem;">
                <div class="cg-eyebrow">System Telemetry</div>
                <div class="cg-sb-grid">
                    <div class="cg-sb-badge">
                        <div class="cg-sb-k">Compute</div>
                        <div class="cg-sb-v" style="color:#34D399;">CPU READY</div>
                    </div>
                    <div class="cg-sb-badge">
                        <div class="cg-sb-k">Privacy</div>
                        <div class="cg-sb-v" style="color:#67E8F9;">RAM ONLY</div>
                    </div>
                    <div class="cg-sb-badge">
                        <div class="cg-sb-k">Size Cap</div>
                        <div class="cg-sb-v">MAX 10 MB</div>
                    </div>
                    <div class="cg-sb-badge">
                        <div class="cg-sb-k">PDF Engine</div>
                        <div class="cg-sb-v">200 DPI</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="cg-eyebrow" style="margin-top:0.3rem;">Forensic Overlay</div>', unsafe_allow_html=True)
        overlay_alpha = st.slider(
            "ELA Overlay Opacity",
            min_value=0.20,
            max_value=0.80,
            value=config.DEFAULT_OVERLAY_ALPHA,
            step=0.05,
            help="Adjust COLORMAP_JET transparency over the original certificate.",
        )

        st.markdown(
            """
            <div class="cg-card" style="margin-top: 0.9rem; padding: 0.95rem 1rem;">
                <div class="cg-eyebrow">4-Step Pipeline</div>
                <ol style="font-size: 0.81rem; color: #CBD5E1; padding-left: 1.1rem; margin: 0.25rem 0 0; line-height: 1.65;">
                    <li><b>Magic-Byte Intake:</b> JPG/PNG/PDF &amp; SHA-256</li>
                    <li><b>ELA Engine (70%):</b> Q=90 diff &amp; hotspots</li>
                    <li><b>EasyOCR (30%):</b> CRAFT+CRNN field audit</li>
                    <li><b>Audit Export:</b> Executive A4 PDF dossier</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="cg-card" style="padding: 0.95rem 1rem;">
                <div class="cg-eyebrow">Academic Attribution</div>
                <div style="font-size: 0.80rem; color: #CBD5E1; line-height: 1.55;">
                    <div style="color:#F8FAFC; font-weight:600; margin-bottom:0.25rem;">Developers</div>
                    <div>• {html.escape(config.DEVELOPERS[0])}</div>
                    <div>• {html.escape(config.DEVELOPERS[1])}</div>
                    <div style="color:#F8FAFC; font-weight:600; margin:0.55rem 0 0.2rem;">Guidance &amp; Department</div>
                    <div>{html.escape(config.GUIDE_NAME)}</div>
                    <div style="color:#94A3B8; margin-top:0.2rem;">{html.escape(config.PROGRAM_INSTITUTION)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return float(overlay_alpha)


def _render_empty_state() -> None:
    """Render minimalist forensic radar empty stage with crisp vector reticle."""
    st.markdown(
        """
        <div class="cg-empty-stage">
            <div class="cg-radar-wrap">
                <div class="cg-radar-ring"></div>
                <svg width="46" height="46" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <circle cx="24" cy="24" r="18" stroke="#22D3EE" stroke-opacity="0.45" stroke-width="1.5" stroke-dasharray="4 3"/>
                    <circle cx="24" cy="24" r="10" stroke="#10B981" stroke-opacity="0.6" stroke-width="1.5"/>
                    <path d="M24 3V10M24 38V45M3 24H10M38 24H45" stroke="#22D3EE" stroke-width="1.6" stroke-linecap="round"/>
                    <circle cx="24" cy="24" r="2.8" fill="#22D3EE"/>
                </svg>
            </div>
            <div class="cg-empty-title">Awaiting Certificate Evidence</div>
            <div class="cg-empty-desc">
                Drop a <b>JPG</b>, <b>PNG</b>, or <b>PDF</b> certificate (up to <b>10 MB</b>) on the left
                or launch a benchmark sample on the right to inspect Error Level Analysis heatmaps,
                OCR field validation, and an A4 forensic audit PDF.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_row(
    verdict: FusionVerdict,
    forensics_res: ForensicsResult,
    ocr_res: OCRResult,
) -> None:
    """Render the 4-card executive telemetry strip."""
    valid_count = sum(1 for fld in ocr_res.fields if fld.status == "VALID")
    total_fields = len(ocr_res.fields)

    verdict_styles = {
        "VERIFIED": ("#10B981", "rgba(16, 185, 129, 0.14)", "linear-gradient(90deg, #10B981, #22D3EE, #10B981)"),
        "MODERATE": ("#F59E0B", "rgba(245, 158, 11, 0.14)", "linear-gradient(90deg, #F59E0B, #FBBF24, #F59E0B)"),
        "SUSPICIOUS": ("#F43F5E", "rgba(244, 63, 94, 0.15)", "linear-gradient(90deg, #F43F5E, #F59E0B, #F43F5E)"),
    }
    v_color, v_bg, bar_grad = verdict_styles.get(
        verdict.verdict_label,
        ("#22D3EE", "rgba(34, 211, 238, 0.14)", "linear-gradient(90deg, #22D3EE, #38BDF8, #22D3EE)"),
    )

    c1, c2, c3, c4 = st.columns(4, gap="medium")

    with c1:
        st.markdown(
            f"""
            <div class="cg-kpi">
                <div class="cg-kpi-label">Overall Authenticity Score</div>
                <div class="cg-kpi-num mono" style="color: {v_color};">{verdict.overall_score:.1f}%</div>
                <div>
                    <div class="cg-track">
                        <div class="cg-fill" style="width: {min(100.0, verdict.overall_score):.1f}%; background: {bar_grad};"></div>
                    </div>
                    <div class="cg-kpi-meta">Weighted 70 / 30 Score Fusion</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""
            <div class="cg-kpi">
                <div class="cg-kpi-label">Forensic Verdict</div>
                <div>
                    <span class="cg-verdict-pill" style="background: {v_bg}; color: {v_color}; border: 1px solid {v_color};">
                        {html.escape(verdict.verdict_label)}
                    </span>
                </div>
                <div class="cg-kpi-meta">{html.escape(verdict.verdict_description)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        hs_label = (
            f"{forensics_res.hotspot_count} hotspot"
            f"{'s' if forensics_res.hotspot_count != 1 else ''}"
        )
        st.markdown(
            f"""
            <div class="cg-kpi">
                <div class="cg-kpi-label">Forensic Integrity (70%)</div>
                <div class="cg-kpi-num mono" style="color: #22D3EE;">{verdict.forensic_score:.1f}%</div>
                <div class="cg-kpi-meta">
                    Detected: <b>{html.escape(hs_label)}</b> &bull; <span class="mono">+{verdict.forensic_contribution:.1f}</span> pts
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c4:
        st.markdown(
            f"""
            <div class="cg-kpi">
                <div class="cg-kpi-label">OCR Confidence (30%)</div>
                <div class="cg-kpi-num mono" style="color: #A78BFA;">{verdict.ocr_score:.1f}%</div>
                <div class="cg-kpi-meta">
                    Valid Fields: <b>{valid_count}/{total_fields}</b> &bull; <span class="mono">+{verdict.ocr_contribution:.1f}</span> pts
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_ocr_table(ocr_res: OCRResult) -> None:
    """Render styled HTML table for extracted & validated academic fields."""
    badge_map: Dict[str, str] = {
        "VALID": "cg-status-valid",
        "CHECK": "cg-status-check",
        "NOT FOUND": "cg-status-missing",
    }

    rows_html = []
    for fld in ocr_res.fields:
        cls = badge_map.get(fld.status, "cg-status-check")
        val_display = (
            html.escape(fld.value)
            if fld.value
            else "<span style='color:#64748B;'>Not Detected</span>"
        )
        conf_display = f"{fld.confidence_pct:.1f}%" if fld.status != "NOT FOUND" else "—"
        row_markup = (
            "<tr>"
            f"<td><b>{html.escape(fld.field_name)}</b></td>"
            f"<td>{val_display}</td>"
            f'<td class="mono" style="color:#67E8F9;">{conf_display}</td>'
            f'<td><span class="cg-status {cls}">{html.escape(fld.status)}</span></td>'
            f'<td style="color:#94A3B8; font-size:0.82rem;">{html.escape(fld.validation_note)}</td>'
            "</tr>"
        )
        rows_html.append(row_markup)

    raw_html = f"""
<table class="cg-table">
<thead>
<tr>
<th>Academic Field</th>
<th>Extracted Value</th>
<th>OCR Conf.</th>
<th>Status</th>
<th>Diagnostic Notes</th>
</tr>
</thead>
<tbody>
{"".join(rows_html)}
</tbody>
</table>
"""
    clean_html = "\n".join(line.lstrip() for line in raw_html.splitlines() if line.strip())
    st.markdown(clean_html, unsafe_allow_html=True)


def _run_analysis_pipeline(raw_bytes: bytes, filename: str) -> None:
    """Run in-memory ingestion, ELA forensics, OCR extraction, and score fusion."""
    doc_payload = ingest_document(raw_bytes=raw_bytes, filename=filename)

    with st.spinner("Running ELA compression forensics & adaptive hotspot detection..."):
        forensics_res = run_ela_forensics(
            doc_payload.image,
            overlay_alpha=config.DEFAULT_OVERLAY_ALPHA,
        )

    with st.spinner("Running EasyOCR (CRAFT + CRNN) & academic field validation..."):
        reader = get_ocr_reader()
        ocr_res = run_ocr_pipeline(doc_payload.image, reader=reader)

    verdict = compute_weighted_fusion(
        forensic_score=forensics_res.forensic_score,
        ocr_score=ocr_res.ocr_score,
    )

    st.session_state["analysis_result"] = {
        "doc_payload": doc_payload,
        "forensics_res": forensics_res,
        "ocr_res": ocr_res,
        "verdict": verdict,
    }


def main() -> None:
    """Streamlit main application entrypoint."""
    _inject_custom_css()
    _render_hero_header()
    overlay_alpha = _render_sidebar()

    # -------------------------------------------------------------------------
    # Two-Column Intake & Interactive Demo Lab
    # -------------------------------------------------------------------------
    col_upload, col_demo = st.columns([1.3, 1.0], gap="large")

    trigger_bytes: Optional[bytes] = None
    trigger_filename: Optional[str] = None
    trigger_key: Optional[str] = None

    with col_upload:
        st.markdown(
            """
            <div class="cg-card" style="margin-bottom: 0.65rem;">
                <div class="cg-eyebrow">01 / Certificate Intake</div>
                <div class="cg-card-title">Upload Document for Screening</div>
                <div class="cg-card-desc">
                    Accepted formats: <span class="mono" style="color:#E2E8F0;">JPG, PNG, PDF</span> &bull;
                    <span class="mono" style="color:#22D3EE;">Max 10 MB</span> &bull;
                    Verified via magic bytes &amp; SHA-256 in memory.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Upload certificate (JPG, PNG, PDF — Max 10 MB)",
            type=list(config.ALLOWED_EXTENSIONS),
            help="Max 10 MB. Magic-byte verified. Never written to disk.",
            label_visibility="collapsed",
        )
        if uploaded_file is not None:
            raw = uploaded_file.getvalue()
            cand_key = f"upload:{uploaded_file.name}:{len(raw)}"
            if st.session_state.get("last_processed_key") != cand_key:
                trigger_bytes = raw
                trigger_filename = uploaded_file.name
                trigger_key = cand_key

    with col_demo:
        st.markdown(
            """
            <div class="cg-card" style="margin-bottom: 0.75rem;">
                <div class="cg-eyebrow">02 / Interactive Demo Lab</div>
                <div class="cg-card-title">Instant Forensic Benchmarks</div>
                <div class="cg-card-desc">
                    Compare a single-compression genuine certificate against a forged document
                    with localized tampering on <b>Student Name</b> and <b>CGPA</b>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        btn_col1, btn_col2 = st.columns(2, gap="small")
        load_genuine = btn_col1.button(
            "Load Genuine Sample",
            width="stretch",
            type="primary",
        )
        load_tampered = btn_col2.button(
            "Load Tampered Sample",
            width="stretch",
            type="secondary",
        )

        if load_genuine or load_tampered:
            genuine_path, tampered_path = ensure_demo_samples()
            chosen_path: Path = genuine_path if load_genuine else tampered_path
            trigger_bytes = chosen_path.read_bytes()
            trigger_filename = chosen_path.name
            trigger_key = f"demo:{chosen_path.name}:{chosen_path.stat().st_mtime_ns}"

    # Execute pipeline when new document or sample is submitted
    if trigger_bytes is not None and trigger_filename is not None:
        try:
            _run_analysis_pipeline(trigger_bytes, trigger_filename)
            st.session_state["last_processed_key"] = trigger_key
            st.session_state.pop("last_error", None)
        except FileValidationError as err:
            st.session_state["last_error"] = str(err)
            st.session_state.pop("analysis_result", None)
        except Exception as err:
            st.session_state["last_error"] = f"Unexpected forensic processing error: {err}"
            st.session_state.pop("analysis_result", None)

    if st.session_state.get("last_error"):
        st.error(f"Security / Validation Alert: {st.session_state['last_error']}")

    analysis = st.session_state.get("analysis_result")
    if not analysis:
        _render_empty_state()
        return

    doc_payload: DocumentPayload = analysis["doc_payload"]
    forensics_res: ForensicsResult = analysis["forensics_res"]
    ocr_res: OCRResult = analysis["ocr_res"]
    verdict: FusionVerdict = analysis["verdict"]

    # Dynamically re-blend hotspot overlay when sidebar slider changes
    live_overlay = render_hotspot_overlay(
        forensics_res.original_image,
        forensics_res.heatmap_image,
        forensics_res.hotspots,
        alpha=overlay_alpha,
    )
    forensics_res.overlay_image = live_overlay

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    _render_kpi_row(verdict, forensics_res, ocr_res)
    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # Forensic Studio Tabs
    # -------------------------------------------------------------------------
    tab1, tab2, tab3 = st.tabs(
        [
            "Forensic Inspection",
            "OCR & Field Audit",
            "SHA-256 & PDF Report",
        ]
    )

    with tab1:
        st.markdown(
            f"""
            <div class="cg-meta-strip">
                <div class="cg-meta-item"><b>Document:</b> <span class="mono" style="color:#F8FAFC;">{html.escape(doc_payload.filename)}</span></div>
                <div class="cg-meta-item"><b>Format:</b> <span class="mono">{html.escape(doc_payload.detected_format)}</span></div>
                <div class="cg-meta-item"><b>Size:</b> <span class="mono">{format_file_size(doc_payload.size_bytes)}</span></div>
                <div class="cg-meta-item"><b>Resolution:</b> <span class="mono">{doc_payload.width} &times; {doc_payload.height} px</span></div>
                <div class="cg-meta-item"><b>ELA Threshold:</b> <span class="mono" style="color:#22D3EE;">{forensics_res.adaptive_threshold:.2f}</span>
                <span style="color:#94A3B8;">(Mean {forensics_res.ela_mean:.2f} / Std {forensics_res.ela_std:.2f})</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        img_c1, img_c2, img_c3 = st.columns(3, gap="medium")
        with img_c1:
            st.markdown('<div class="cg-eyebrow">Original Evidence</div>', unsafe_allow_html=True)
            st.image(forensics_res.original_image, width="stretch")
        with img_c2:
            st.markdown('<div class="cg-eyebrow">ELA COLORMAP_JET Heatmap</div>', unsafe_allow_html=True)
            st.image(forensics_res.heatmap_image, width="stretch")
        with img_c3:
            st.markdown(
                f'<div class="cg-eyebrow">Hotspot Bounding Overlay (&alpha; = {overlay_alpha:.2f})</div>',
                unsafe_allow_html=True,
            )
            st.image(live_overlay, width="stretch")

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### Hotspot Telemetry Breakdown")
        if forensics_res.hotspots:
            hs_df = pd.DataFrame([h.to_dict() for h in forensics_res.hotspots])
            st.dataframe(hs_df, width="stretch", hide_index=True)
        else:
            st.success(
                "No localized tampering hotspots exceeded the adaptive ELA threshold "
                f"({forensics_res.adaptive_threshold:.2f}) after geometric border filtering."
            )

    with tab2:
        ocr_left, ocr_right = st.columns([1.3, 1.0], gap="large")
        with ocr_left:
            st.markdown("#### Extracted & Domain-Validated Academic Fields")
            _render_ocr_table(ocr_res)

            st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Mean Box Confidence", f"{ocr_res.mean_raw_confidence_pct:.1f}%")
            m2.metric("Field Completeness", f"{ocr_res.field_completeness_pct:.1f}%")
            m3.metric("Detected Text Boxes", f"{len(ocr_res.boxes)}")

            with st.expander("View Grouped Horizontal OCR Lines"):
                if ocr_res.raw_text.strip():
                    st.text(ocr_res.raw_text)
                else:
                    st.warning("No readable text detected in the uploaded image.")

        with ocr_right:
            st.markdown("#### Annotated OCR Confidence Overlay")
            if ocr_res.annotated_image is not None:
                st.image(
                    ocr_res.annotated_image,
                    caption="Green >= 80% | Amber 55-79% | Red < 55%",
                    width="stretch",
                )

    with tab3:
        exp_left, exp_right = st.columns([1.25, 1.0], gap="large")
        with exp_left:
            st.markdown("#### Cryptographic Integrity Fingerprint (SHA-256)")
            st.code(doc_payload.sha256_hash, language=None)

            st.markdown("#### Weighted Score Fusion Breakdown")
            st.markdown(
                f"""
                <div class="cg-card">
                    <div style="font-size: 0.9rem; color: #E2E8F0; line-height: 1.85;">
                        <div><b>Formula:</b> <span class="mono" style="color:#22D3EE;">Overall = 0.70 × Forensic + 0.30 × OCR</span></div>
                        <div>• Forensic Integrity: <span class="mono">{verdict.forensic_score:.2f}%</span> × 0.70 = <b>{verdict.forensic_contribution:.2f}</b></div>
                        <div>• OCR Confidence: <span class="mono">{verdict.ocr_score:.2f}%</span> × 0.30 = <b>{verdict.ocr_contribution:.2f}</b></div>
                        <div style="margin-top: 0.55rem; padding-top: 0.55rem; border-top: 1px solid rgba(148, 163, 184, 0.14);">
                            <b>Final Authenticity Score:</b>
                            <span class="mono" style="color: {verdict.verdict_color}; font-weight: 700; font-size: 1.05rem;">
                                {verdict.overall_score:.2f}% ({verdict.verdict_label})
                            </span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.info(
                "**Screening Limitations Notice:** CertGuard-AI conducts automated ELA "
                "compression inconsistency and OCR consistency screening in memory. "
                "Heavily re-saved messaging forwards, low-DPI scans, or non-standard "
                "layouts may affect scores. Always verify final authenticity with the "
                "issuing academic institution."
            )

        with exp_right:
            st.markdown("#### Executive A4 PDF Audit Report")
            st.markdown(
                """
                <div class="cg-card">
                    <div class="cg-eyebrow">Exportable Dossier</div>
                    <div class="cg-card-desc">
                        Download a formal A4 forensic report generated in memory via <b>FPDF2</b>:
                        <ul style="margin: 0.5rem 0 0; padding-left: 1.15rem; line-height: 1.65;">
                            <li>Verdict badge &amp; component score breakdown</li>
                            <li>SHA-256 fingerprint &amp; file metadata</li>
                            <li>Side-by-side Original, Heatmap &amp; Overlay visuals</li>
                            <li>Extracted academic fields &amp; hotspot telemetry</li>
                        </ul>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            pdf_bytes = generate_audit_pdf(
                doc_payload=doc_payload,
                forensics_res=forensics_res,
                ocr_res=ocr_res,
                verdict=verdict,
            )
            short_digest = doc_payload.sha256_hash[:12]
            st.download_button(
                label="Download A4 PDF Forensic Audit Report",
                data=pdf_bytes,
                file_name=f"CertGuard_Audit_{short_digest}.pdf",
                mime="application/pdf",
                type="primary",
                width="stretch",
            )


if __name__ == "__main__":
    main()
