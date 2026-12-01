import logging
from pathlib import Path

import streamlit as st

logger = logging.getLogger(__name__)


def inject_custom_css():
    st.markdown(
        """
        <style>
        .main {
            background-color: #f3f7fb;
        }
        .card {
            background-color: #ffffff;
            padding: 18px;
            border-radius: 14px;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.08);
            margin-bottom: 16px;
        }
        .metric {
            font-size: 32px;
            font-weight: 700;
            color: #0d3b66;
        }
        .event-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 12px;
            padding: 14px;
            margin-bottom: 12px;
        }
        .small-text {
            font-size: 13px;
            color: #555;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_cards(alert_count: int, event_count: int, screenshot_count: int):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 🚨 Alerts")
        st.markdown(f'<div class="metric">{alert_count}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### ⚠️ Events")
        st.markdown(f'<div class="metric">{event_count}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 📸 Screenshots")
        st.markdown(f'<div class="metric">{screenshot_count}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


def render_event_cards(summary: dict):
    if not summary:
        return
    cols = st.columns(2)
    items = list(summary.items())
    for index, (label, data) in enumerate(items):
        with cols[index % 2]:
            st.markdown(
                f"""
                <div class="event-card">
                    <strong>{label.upper()}</strong><br>
                    Count: {data['count']}<br>
                    Max Heuristic Threat: {data['max_threat']}%<br>
                    Heuristic Risk: {'HIGH' if data['risk'] == 'HIGH' else 'LOW'}
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_screenshot_grid(image_paths):
    if not image_paths:
        return
    st.markdown("### 📸 Alert Screenshots")
    cols = st.columns(3)
    for idx, path in enumerate(image_paths):
        try:
            image = Path(path)
            with cols[idx % 3]:
                if image.exists() and image.stat().st_size > 0:
                    st.image(str(image), caption=image.name, use_container_width=True)
                else:
                    st.warning(f"Missing screenshot: {image.name}")
        except Exception as exc:
            logger.exception("Failed loading screenshot %s: %s", path, exc)
            st.warning(f"Unable to load screenshot {path}: {exc}")
