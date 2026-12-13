"""Dark-mode astronomy CSS styling for Constellation Vision."""

from __future__ import annotations

DARK_ASTRONOMY_CSS = """
<style>
    :root {
        --cv-bg: #070b14;
        --cv-surface: #0f172a;
        --cv-surface-alt: #131f38;
        --cv-border: #1e293b;
        --cv-accent: #38bdf8;
        --cv-accent-2: #818cf8;
        --cv-text: #e2e8f0;
        --cv-muted: #94a3b8;
        --cv-ok: #34d399;
        --cv-warn: #fbbf24;
        --cv-err: #f87171;
    }

    .stApp {
        background-color: var(--cv-bg);
        color: var(--cv-text);
    }

    section[data-testid="stSidebar"] {
        background-color: #0b1120;
        border-right: 1px solid var(--cv-border);
    }

    .cv-hero {
        background: linear-gradient(135deg, #0f172a 0%, #111c3a 60%, #1a1738 100%);
        border: 1px solid var(--cv-border);
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1rem;
    }

    .cv-hero h1 {
        margin: 0;
        font-size: 1.55rem;
        font-weight: 700;
        color: #f8fafc;
        letter-spacing: 0.01em;
    }

    .cv-hero p {
        margin: 0.3rem 0 0 0;
        color: var(--cv-muted);
        font-size: 0.92rem;
    }

    .cv-card {
        background-color: var(--cv-surface);
        border: 1px solid var(--cv-border);
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
    }

    .cv-card-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--cv-muted);
        margin-bottom: 0.25rem;
    }

    .cv-card-value {
        font-size: 1.25rem;
        font-weight: 600;
        color: #f8fafc;
        word-break: break-word;
    }

    .cv-badge {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        border: 1px solid transparent;
    }

    .cv-badge-ok {
        background: rgba(52, 211, 153, 0.14);
        color: #6ee7b7;
        border-color: rgba(52, 211, 153, 0.35);
    }

    .cv-badge-warn {
        background: rgba(251, 191, 36, 0.14);
        color: #fde68a;
        border-color: rgba(251, 191, 36, 0.35);
    }

    .cv-badge-err {
        background: rgba(248, 113, 113, 0.14);
        color: #fca5a5;
        border-color: rgba(248, 113, 113, 0.35);
    }

    .cv-badge-info {
        background: rgba(56, 189, 248, 0.14);
        color: #7dd3fc;
        border-color: rgba(56, 189, 248, 0.35);
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        border-bottom: 1px solid var(--cv-border);
    }

    .stTabs [data-baseweb="tab"] {
        background-color: var(--cv-surface);
        border-radius: 8px 8px 0 0;
        color: var(--cv-muted);
        padding: 0.45rem 0.85rem;
    }

    .stTabs [aria-selected="true"] {
        background-color: var(--cv-surface-alt) !important;
        color: var(--cv-accent) !important;
        border-bottom: 2px solid var(--cv-accent) !important;
    }
</style>
"""
