"""
HawkEye — AI Surveillance System (Streamlit App)
================================================
Entry point for both local and Hugging Face Spaces (Docker SDK) deployment.

Routing logic:
  DEPLOYMENT_MODE=True  (HF Spaces / SPACE_ID env var set)
      -> Live camera via streamlit-webrtc (browser WebRTC)
  DEPLOYMENT_MODE=False (localhost)
      -> Live camera via cv2.VideoCapture(0)

Upload Video mode works identically in both environments.
"""

import logging
import os
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import streamlit as st

from config.settings import (
    DEFAULT_MODEL_PATH,
    DEPLOYMENT_MODE,
    ENABLE_RECORDING,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    LOGO_FILE,
    MAX_SCREENSHOTS,
    REPORT_OUTPUT_DIR,
    SNAPSHOT_OUTPUT_DIR,
    THREAT_THRESHOLD,
    VIDEO_FRAME_STRIDE,
    VIDEO_OUTPUT_DIR,
)
from services.alerts import (
    capture_snapshot,
    ensure_alarm_sound,
    load_alarm_audio_bytes,
    should_alert,
    start_alarm,
    stop_alarm,
)
from services.analytics import build_risk_pie, build_threat_timeline
from services.detection import load_model, process_frame
from services.recording import VideoRecorder
from services.reporting import export_csv_report, export_txt_report, summarize_events
from utils.helpers import get_timestamp_string
from utils.ui import (
    inject_custom_css,
    render_event_cards,
    render_metric_cards,
    render_screenshot_grid,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── WebRTC (cloud-safe import with real diagnostics) ──────────────────────────
WEBRTC_AVAILABLE = False
WEBRTC_IMPORT_ERROR: Optional[str] = None
if DEPLOYMENT_MODE:
    try:
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
        from services.webrtc_config import WebRtcIceStatus, resolve_webrtc_ice_status
        from services.webrtc_processor import SharedState, SurveillanceProcessor

        WEBRTC_AVAILABLE = True
    except Exception as exc:
        WEBRTC_IMPORT_ERROR = str(exc)
        logger.exception("Failed to import streamlit-webrtc stack: %s", exc)

# ── Page config ───────────────────────────────────────────────────────────────
page_icon = str(LOGO_FILE) if LOGO_FILE.exists() and LOGO_FILE.stat().st_size > 0 else "🦅"
st.set_page_config(
    page_title="HawkEye – AI Surveillance System",
    page_icon=page_icon,
    layout="wide",
)
inject_custom_css()


# ─────────────────────────────────────────────────────────────────────────────
# Model loading (cached once, explicit status)
# ─────────────────────────────────────────────────────────────────────────────


@st.cache_resource(show_spinner="Loading YOLOv8n detection model...")
def _load_cached_model():
    return load_model()


def get_model_status():
    """Return (model_or_none, error_message_or_none) without masking failures."""
    try:
        model = _load_cached_model()
        return model, None
    except Exception as exc:
        logger.exception("Model loading failed: %s", exc)
        return None, str(exc)


# ─────────────────────────────────────────────────────────────────────────────
# Session state helpers
# ─────────────────────────────────────────────────────────────────────────────


def init_session_state():
    defaults = {
        "run_camera": False,
        "alarm_enabled": True,
        "alarm_muted": False,
        "alarm_volume": 80,
        "browser_audio_unlocked": False,
        "pending_alarm_play": False,
        "alert_count": 0,
        "suspicious_events": deque(maxlen=100),
        "threat_history": deque(maxlen=100),
        "screenshots": [],
        "video_path": None,
        "camera_active": False,
        "last_threat_score": 0,
        "analysis_complete": False,
        "upload_results": False,
        "alarm_active": False,
        "last_screenshot_time": 0.0,
        "webrtc_shared_state": None,
        "processed_video_frames": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def reset_session_state():
    if st.session_state.get("alarm_active", False):
        stop_alarm()

    st.session_state.alert_count = 0
    st.session_state.suspicious_events.clear()
    st.session_state.threat_history.clear()
    st.session_state.screenshots = []
    st.session_state.last_threat_score = 0
    st.session_state.analysis_complete = False
    st.session_state.upload_results = False
    st.session_state.video_path = None
    st.session_state.alarm_active = False
    st.session_state.last_screenshot_time = 0.0
    st.session_state.processed_video_frames = 0


# ─────────────────────────────────────────────────────────────────────────────
# Shared UI helpers
# ─────────────────────────────────────────────────────────────────────────────


def render_main_header(model, model_error: Optional[str], ice_status: Optional["WebRtcIceStatus"] = None):
    title_col1, title_col2 = st.columns([1, 10])
    with title_col1:
        if LOGO_FILE.exists() and LOGO_FILE.stat().st_size > 0:
            st.image(str(LOGO_FILE), width=64)
    with title_col2:
        st.markdown("<h1>🦅 HawkEye – AI Surveillance System</h1>", unsafe_allow_html=True)
        st.markdown(
            "<p>Real-time YOLOv8 object detection · Experimental threat-scoring heuristic · Analytics · Reports</p>",
            unsafe_allow_html=True,
        )

    st.info(
        "**Experimental Heuristic Notice:** Threat percentages and risk labels shown in HawkEye are "
        "computed from an experimental demonstration heuristic (COCO object classes and bounding-box proximity) "
        "and are **not** a validated security assessment."
    )

    # Real runtime diagnostics (never hardcoded)
    with st.expander("ℹ️ System Diagnostics", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            mode_text = "Cloud (HF / WebRTC)" if DEPLOYMENT_MODE else "Local (OpenCV)"
            st.info(f"🌐 Runtime Mode: {mode_text}")
        with col2:
            if model is not None:
                weights_ok = DEFAULT_MODEL_PATH.exists() and DEFAULT_MODEL_PATH.stat().st_size > 0
                weights_note = (
                    f"{DEFAULT_MODEL_PATH.name} ({DEFAULT_MODEL_PATH.stat().st_size // (1024 * 1024)} MB)"
                    if weights_ok
                    else "Loaded via Ultralytics"
                )
                st.success(f"✅ YOLOv8 Model Ready ({weights_note})")
            else:
                st.error(f"❌ Model Load Failed: {model_error}")
        with col3:
            if DEPLOYMENT_MODE:
                if not WEBRTC_AVAILABLE:
                    st.error(f"❌ WebRTC Unavailable: {WEBRTC_IMPORT_ERROR}")
                elif ice_status and ice_status.turn_configured:
                    st.success(f"✅ WebRTC ({ice_status.provider}) & OpenCV {cv2.__version__} Ready")
                elif ice_status and ice_status.error:
                    st.warning(f"⚠️ WebRTC STUN-Only ({ice_status.error}) · OpenCV {cv2.__version__}")
                else:
                    st.warning(f"⚠️ WebRTC STUN-Only (No TURN Relay Secret) · OpenCV {cv2.__version__}")
            else:
                st.success(f"✅ OpenCV {cv2.__version__} Ready")

    st.markdown("---")


def render_export_buttons(summary):
    if not summary:
        return
    col1, col2 = st.columns(2)
    with col1:
        csv_bytes = export_csv_report(
            summary, st.session_state.alert_count, len(st.session_state.screenshots)
        )
        st.download_button(
            "⬇ Download CSV Report",
            data=csv_bytes,
            file_name=f"surveillance_report_{get_timestamp_string()}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col2:
        txt_bytes = export_txt_report(
            summary, st.session_state.alert_count, len(st.session_state.screenshots)
        )
        st.download_button(
            "⬇ Download TXT Report",
            data=txt_bytes,
            file_name=f"surveillance_report_{get_timestamp_string()}.txt",
            mime="text/plain",
            use_container_width=True,
        )


def render_analysis_panel():
    st.markdown("---")
    st.markdown("## 📊 Analytics")
    summary = summarize_events(st.session_state.suspicious_events)
    render_metric_cards(
        st.session_state.alert_count,
        len(summary),
        len(st.session_state.screenshots),
    )
    if st.session_state.threat_history:
        st.plotly_chart(
            build_threat_timeline(st.session_state.threat_history),
            use_container_width=True,
        )
    if summary:
        pie = build_risk_pie(summary)
        if pie:
            st.plotly_chart(pie, use_container_width=True)
        render_event_cards(summary)
    render_export_buttons(summary)
    render_screenshot_grid(st.session_state.screenshots)


# ─────────────────────────────────────────────────────────────────────────────
# WebRTC helpers
# ─────────────────────────────────────────────────────────────────────────────


def _render_threat_gauge(threat_score: int):
    """Render a colour-coded live experimental threat bar."""
    color = "#ef4444" if threat_score >= THREAT_THRESHOLD else "#22c55e"
    label = "🔴 HIGH HEURISTIC SCORE" if threat_score >= THREAT_THRESHOLD else "🟢 BELOW THRESHOLD"
    st.markdown(
        f"""
        <div style="margin:8px 0 4px 0;display:flex;justify-content:space-between;">
            <span style="font-size:13px;color:#888;">Live Heuristic Threat Level (Experimental)</span>
            <span style="font-size:13px;font-weight:600;color:{color};">{label}</span>
        </div>
        <div style="background:#1e293b;border-radius:8px;height:24px;width:100%;overflow:hidden;">
            <div style="width:{threat_score}%;height:100%;background:{color};
                        border-radius:8px;transition:width 0.3s;"></div>
        </div>
        <div style="font-size:28px;font-weight:700;color:{color};margin-top:4px;">
            {threat_score}%
        </div>
        """,
        unsafe_allow_html=True,
    )


def _play_browser_alarm(autoplay: bool = True):
    """Render browser-side HTML5 WAV playback using assets/alarm.wav (respects mute/volume)."""
    try:
        ensure_alarm_sound()
    except FileNotFoundError as exc:
        st.error(f"❌ Alarm audio file unavailable: {exc}")
        return

    if st.session_state.alarm_muted or st.session_state.alarm_volume <= 0:
        st.info("🔇 Alarm audio is muted or volume is set to 0%.")
        return

    try:
        wav_bytes = load_alarm_audio_bytes(st.session_state.alarm_volume / 100.0)
        st.audio(wav_bytes, format="audio/wav", autoplay=autoplay)
    except Exception as exc:
        logger.exception("Failed rendering browser alarm audio: %s", exc)
        st.error(f"❌ Alarm audio playback failed: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# CLOUD CAMERA — streamlit-webrtc (non-blocking, fragment-refreshed)
# ─────────────────────────────────────────────────────────────────────────────


def _render_webrtc_live_metrics(shared: "SharedState"):
    """Render live WebRTC metrics snapshot inside an auto-refreshing fragment."""
    snap = shared.snapshot()

    st.session_state.threat_history = snap["threat_history"]
    st.session_state.suspicious_events = snap["suspicious_events"]
    st.session_state.alert_count = snap["alert_count"]
    st.session_state.screenshots = snap["screenshots"]

    if snap["last_error"]:
        st.error(f"❌ WebRTC frame processing error: {snap['last_error']}")

    st.caption(
        f"Auto-refreshing every 2s · Processed frames: {snap['processed_frames']}"
    )

    live_col1, live_col2 = st.columns([3, 2])
    with live_col1:
        _render_threat_gauge(snap["last_threat_score"])
        if snap["new_alert"]:
            st.error(
                f"🚨 **HEURISTIC THRESHOLD EXCEEDED!** Total alerts this session: {snap['alert_count']}"
            )
            if st.session_state.alarm_enabled:
                if st.session_state.alarm_muted or st.session_state.alarm_volume <= 0:
                    st.info("🔇 Alert triggered, but alarm audio is muted.")
                elif st.session_state.browser_audio_unlocked:
                    _play_browser_alarm(autoplay=True)
                else:
                    st.warning(
                        "⚠️ Alert triggered, but browser autoplay requires clicking "
                        "**Enable Audio** or **Test Alarm** first."
                    )
                    _play_browser_alarm(autoplay=False)
            shared.clear_new_alert()
        elif snap["alert_count"] > 0:
            st.warning(f"⚠️ {snap['alert_count']} alert(s) logged this session")
        elif snap["processed_frames"] > 0:
            st.success("✅ Monitoring active — below alert threshold")
        else:
            st.info("⏳ Waiting for WebRTC video frames from browser...")

    with live_col2:
        summary_live = summarize_events(snap["suspicious_events"])
        render_metric_cards(
            snap["alert_count"],
            len(summary_live),
            len(snap["screenshots"]),
        )

    if snap["threat_history"]:
        st.plotly_chart(
            build_threat_timeline(snap["threat_history"]),
            use_container_width=True,
        )

    render_screenshot_grid(snap["screenshots"])


@st.fragment(run_every=2)
def _webrtc_metrics_fragment(shared: "SharedState"):
    _render_webrtc_live_metrics(shared)


def render_webrtc_camera(model, ice_status: Optional["WebRtcIceStatus"] = None):
    """Cloud live camera using streamlit-webrtc."""
    if not WEBRTC_AVAILABLE:
        st.error(
            "⚠️ streamlit-webrtc is not available in this environment: "
            f"{WEBRTC_IMPORT_ERROR or 'missing dependency'}"
        )
        return
    if model is None:
        st.error("❌ Cannot start Live Camera because the YOLOv8 model failed to load.")
        return

    st.markdown(
        "<div class='card'><h2>📹 Live Browser Camera</h2></div>",
        unsafe_allow_html=True,
    )

    if ice_status and ice_status.turn_configured:
        st.info(
            f"🌐 **Cloud Camera Mode ({ice_status.provider})** — Click **START** below and allow "
            "browser webcam access when prompted. If your network blocks WebRTC, switch to **Upload Video** in the sidebar."
        )
    else:
        st.warning(
            "⚠️ **STUN-Only Mode (No TURN Relay Configured):** Hugging Face Spaces containers sit behind "
            "cloud NAT/UDP restrictions, so WebRTC camera connections usually time out without a TURN relay. "
            "Configure `CLOUDFLARE_TURN_KEY_ID` + `CLOUDFLARE_TURN_KEY_API_TOKEN` (free tier) or "
            "`METERED_TURN_DOMAIN` + `METERED_TURN_API_KEY` in Space Settings → Variables and secrets, "
            "or use **Upload Video** in the sidebar."
        )
        if ice_status and ice_status.error:
            st.error(f"TURN configuration error: {ice_status.error}")

    if st.session_state.webrtc_shared_state is None:
        st.session_state.webrtc_shared_state = SharedState()
    shared: SharedState = st.session_state.webrtc_shared_state

    col_r, col_a = st.columns(2)
    with col_r:
        if st.button("🔄 Reset Session", use_container_width=True, key="webrtc_reset"):
            shared.reset()
            reset_session_state()
            st.rerun()
        if st.button("🔄 Refresh Analytics", use_container_width=True, key="webrtc_refresh"):
            st.rerun()
    with col_a:
        if st.button("🔔 Test Alarm", use_container_width=True, key="webrtc_test_alarm"):
            st.session_state.browser_audio_unlocked = True
            st.session_state.pending_alarm_play = True
        if st.session_state.alarm_muted or st.session_state.alarm_volume <= 0:
            st.caption("🔇 Alarm muted (adjust in sidebar)")
        elif not st.session_state.browser_audio_unlocked:
            st.caption("⚠️ Click **Test Alarm** or **Enable Audio** in sidebar to unlock browser audio.")
        else:
            st.caption(f"🔊 Browser audio ready (Volume: {st.session_state.alarm_volume}%)")

    frontend_rtc = ice_status.frontend_rtc_configuration if ice_status else None
    server_rtc = ice_status.server_rtc_configuration if ice_status else None

    ctx = webrtc_streamer(
        key="surveillance-webrtc",
        mode=WebRtcMode.SENDRECV,
        frontend_rtc_configuration=frontend_rtc,
        server_rtc_configuration=server_rtc,
        video_processor_factory=lambda: SurveillanceProcessor(model, shared),
        media_stream_constraints={
            "video": {"width": {"ideal": FRAME_WIDTH}, "height": {"ideal": FRAME_HEIGHT}},
            "audio": False,
        },
        async_processing=True,
    )

    streaming = bool(ctx and ctx.state.playing)
    signalling = bool(ctx and ctx.state.signalling)
    snap = shared.snapshot()

    st.session_state.threat_history = snap["threat_history"]
    st.session_state.suspicious_events = snap["suspicious_events"]
    st.session_state.alert_count = snap["alert_count"]
    st.session_state.screenshots = snap["screenshots"]

    st.markdown("---")

    if streaming:
        st.session_state.camera_active = True
        _webrtc_metrics_fragment(shared)
    elif signalling:
        st.session_state.camera_active = False
        if ice_status and ice_status.turn_configured:
            st.info(
                f"🔄 Negotiating WebRTC peer connection via **{ice_status.provider}**... "
                "Please allow camera access if prompted."
            )
        else:
            st.warning(
                "🔄 Attempting STUN-only WebRTC negotiation... If this times out with "
                "*'Connection is taking longer than expected'*, add TURN relay secrets in Space Settings "
                "or switch to **Upload Video**."
            )
    else:
        st.session_state.camera_active = False
        if snap["alert_count"] > 0 or snap["threat_history"]:
            st.markdown("### 📊 Session Summary")
            render_analysis_panel()
        else:
            st.markdown(
                "<div style='text-align:center;padding:40px;color:#888;'>"
                "Click <strong>START</strong> to begin live camera detection, or select <strong>Upload Video</strong> in the sidebar.</div>",
                unsafe_allow_html=True,
            )


# ─────────────────────────────────────────────────────────────────────────────
# LOCALHOST CAMERA — cv2.VideoCapture
# ─────────────────────────────────────────────────────────────────────────────


def render_live_camera(model, ice_status: Optional["WebRtcIceStatus"] = None):
    """Route to WebRTC (cloud) or cv2 (localhost) based on DEPLOYMENT_MODE."""
    if DEPLOYMENT_MODE:
        render_webrtc_camera(model, ice_status)
        return

    if model is None:
        st.error("❌ Cannot start Live Camera because the YOLOv8 model failed to load.")
        return

    st.markdown(
        "<div class='card'><h2>📹 Live Camera</h2></div>",
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶ Start Camera", use_container_width=True, key="cam_start"):
            st.session_state.run_camera = True
            st.session_state.camera_active = True
            reset_session_state()
    with col2:
        if st.button("⏹ Stop Camera", use_container_width=True, key="cam_stop"):
            st.session_state.run_camera = False
            st.session_state.camera_active = False

    frame_placeholder = st.empty()
    status_placeholder = st.empty()
    alert_placeholder = st.empty()

    if st.session_state.run_camera:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("❌ Camera unavailable — check that a webcam is connected.")
            st.session_state.run_camera = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, 30)

        recorder = None
        if ENABLE_RECORDING:
            vid_path = VIDEO_OUTPUT_DIR / f"surveillance_{get_timestamp_string()}.avi"
            recorder = VideoRecorder(str(vid_path), (FRAME_WIDTH, FRAME_HEIGHT))
            if recorder.active:
                st.session_state.video_path = str(vid_path)
            else:
                st.warning("⚠️ Video recording failed to initialize; continuing without recording.")
                recorder = None

        status_placeholder.info("🔄 Camera active — processing frames…")

        try:
            while st.session_state.run_camera:
                ok, frame = cap.read()
                if not ok or frame is None:
                    status_placeholder.warning("⚠️ Camera feed ended or returned an empty frame.")
                    break

                annotated, detections, threat_score = process_frame(frame.copy(), model)
                st.session_state.threat_history.append(threat_score)

                if should_alert(st.session_state.last_threat_score, threat_score, THREAT_THRESHOLD):
                    st.session_state.alert_count += 1
                    for det in detections:
                        st.session_state.suspicious_events.append(
                            {
                                "label": det["label"],
                                "confidence": int(det["confidence"] * 100),
                                "threat": int(det.get("threat", 0)),
                            }
                        )

                if threat_score >= THREAT_THRESHOLD:
                    if st.session_state.alarm_enabled and not st.session_state.alarm_active:
                        start_alarm()
                    st.session_state.alarm_active = True
                    if (
                        time.time() - st.session_state.last_screenshot_time > 3.0
                        and len(st.session_state.screenshots) < MAX_SCREENSHOTS
                    ):
                        p = capture_snapshot(annotated, SNAPSHOT_OUTPUT_DIR, "camera_alert")
                        if p:
                            st.session_state.screenshots.append(str(p))
                            st.session_state.last_screenshot_time = time.time()
                elif st.session_state.alarm_active:
                    stop_alarm()
                    st.session_state.alarm_active = False

                st.session_state.last_threat_score = threat_score
                if recorder and recorder.active:
                    recorder.write(annotated)

                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

                if st.session_state.get("alarm_active", False):
                    alert_placeholder.markdown(
                        "<div style='background:#ffdddd;border:2px solid #ff4d4f;"
                        "padding:12px 16px;margin-bottom:8px;border-radius:8px;"
                        "font-weight:700;color:#a8071a;'>🚨 HEURISTIC THRESHOLD EXCEEDED - ALARM ACTIVE</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    alert_placeholder.empty()

                frame_placeholder.image(rgb, use_container_width=True)
                time.sleep(0.03)
        except Exception as exc:
            logger.exception("Local camera loop failed: %s", exc)
            st.error(f"❌ Camera processing error: {exc}")
        finally:
            cap.release()
            if recorder:
                recorder.stop()
            status_placeholder.success("✅ Camera stopped.")

    if not st.session_state.run_camera and (
        st.session_state.alert_count > 0 or st.session_state.threat_history
    ):
        render_analysis_panel()
        if ENABLE_RECORDING and st.session_state.video_path:
            st.markdown("---")
            st.markdown("## 📹 Recorded Video")
            vp = Path(st.session_state.video_path)
            if vp.exists() and vp.stat().st_size > 0:
                with open(str(vp), "rb") as f:
                    st.download_button(
                        "📥 Download Recorded Video",
                        data=f.read(),
                        file_name=vp.name,
                        mime="video/x-msvideo",
                        use_container_width=True,
                    )


# ─────────────────────────────────────────────────────────────────────────────
# UPLOAD VIDEO MODE
# ─────────────────────────────────────────────────────────────────────────────


def render_upload_mode(model):
    st.markdown(
        "<div class='card'><h2>📤 Upload Video</h2></div>",
        unsafe_allow_html=True,
    )
    if model is None:
        st.error("❌ Cannot analyze video because the YOLOv8 model failed to load.")
        return

    uploaded = st.file_uploader(
        "Choose a video file", type=["mp4", "avi", "mov", "mkv"], key="video_upload"
    )
    if uploaded is None:
        return

    if st.button("🔍 Analyze Video", use_container_width=True, key="analyze_btn"):
        safe_suffix = Path(uploaded.name).suffix or ".mp4"
        tmp_path: Optional[Path] = None
        cap = None

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=safe_suffix) as tmp_file:
                tmp_file.write(uploaded.getbuffer())
                tmp_path = Path(tmp_file.name)

            cap = cv2.VideoCapture(str(tmp_path))
            if not cap.isOpened():
                st.error("❌ Could not open the uploaded video file. Verify the video codec/format.")
                return

            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            progress = st.progress(0)
            status = st.empty()
            preview = st.empty()
            status.info("🔄 Processing video…")

            reset_session_state()
            raw_count = 0
            processed_count = 0
            last_shot = time.time() - 10

            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                raw_count += 1
                if (raw_count - 1) % VIDEO_FRAME_STRIDE != 0:
                    if total:
                        progress.progress(min(raw_count / total, 1.0))
                    continue

                processed_count += 1
                annotated, detections, threat_score = process_frame(frame.copy(), model)
                st.session_state.threat_history.append(threat_score)

                if processed_count == 1 or processed_count % 5 == 0:
                    preview.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        caption=f"Frame {raw_count} · Heuristic Score: {threat_score}%",
                        use_container_width=True,
                    )

                if threat_score >= THREAT_THRESHOLD:
                    st.session_state.alert_count += 1
                    for det in detections:
                        st.session_state.suspicious_events.append(
                            {
                                "label": det["label"],
                                "confidence": int(det["confidence"] * 100),
                                "threat": int(det.get("threat", 0)),
                            }
                        )
                    if time.time() - last_shot > 2.0:
                        p = capture_snapshot(annotated, SNAPSHOT_OUTPUT_DIR, "upload_alert")
                        if p:
                            st.session_state.screenshots.append(str(p))
                            last_shot = time.time()
                            while len(st.session_state.screenshots) > MAX_SCREENSHOTS:
                                oldest_shot = st.session_state.screenshots.pop(0)
                                try:
                                    if os.path.exists(oldest_shot):
                                        os.remove(oldest_shot)
                                except OSError as exc:
                                    logger.warning("Failed removing old snapshot %s: %s", oldest_shot, exc)

                if total:
                    progress.progress(min(raw_count / total, 1.0))

            if processed_count == 0:
                st.error("❌ Uploaded file contained 0 readable video frames.")
                return

            st.session_state.processed_video_frames = processed_count
            st.session_state.analysis_complete = True
            st.session_state.upload_results = True
            status.success(f"✅ Video analysis complete ({processed_count} frame(s) analyzed).")
        except Exception as exc:
            logger.exception("Uploaded video analysis failed: %s", exc)
            st.error(f"❌ Error analyzing video: {exc}")
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception as exc:
                    logger.warning("Error releasing VideoCapture: %s", exc)
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError as exc:
                    logger.warning("Failed deleting temp video %s: %s", tmp_path, exc)

    if st.session_state.upload_results:
        if st.session_state.alert_count == 0:
            st.info(
                f"Analyzed {st.session_state.processed_video_frames} frame(s): "
                f"no frames reached the experimental alert threshold ({THREAT_THRESHOLD}%)."
            )
        render_analysis_panel()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────


def main():
    init_session_state()
    model, model_error = get_model_status()
    ice_status = resolve_webrtc_ice_status() if (DEPLOYMENT_MODE and WEBRTC_AVAILABLE) else None
    render_main_header(model, model_error, ice_status)

    with st.sidebar:
        if LOGO_FILE.exists() and LOGO_FILE.stat().st_size > 0:
            st.image(str(LOGO_FILE), width=56)
        st.title("⚙️ Controls")
        mode = st.radio("Select mode", ["Live Camera", "Upload Video"], key="mode_radio")
        st.markdown("---")
        st.subheader("🔊 Alert Audio")
        st.session_state.alarm_enabled = st.checkbox(
            "🔔 Enable alarm alerts",
            value=st.session_state.alarm_enabled,
            key="alarm_enabled_sidebar",
        )
        st.session_state.alarm_muted = st.checkbox(
            "🔇 Mute alarm audio",
            value=st.session_state.alarm_muted,
            key="alarm_muted_sidebar",
        )
        st.session_state.alarm_volume = st.slider(
            "🎚️ Alarm volume (%)",
            min_value=0,
            max_value=100,
            value=st.session_state.alarm_volume,
            step=5,
            key="alarm_volume_sidebar",
        )
        aud_c1, aud_c2 = st.columns(2)
        with aud_c1:
            if st.button("🔊 Enable Audio", use_container_width=True, key="enable_audio_btn"):
                st.session_state.browser_audio_unlocked = True
                st.session_state.pending_alarm_play = True
        with aud_c2:
            if st.button("🔔 Test Alarm", use_container_width=True, key="test_alarm_btn"):
                st.session_state.browser_audio_unlocked = True
                st.session_state.pending_alarm_play = True

        if not st.session_state.alarm_enabled:
            st.caption("⏸️ Alarm alerts disabled")
        elif st.session_state.alarm_muted or st.session_state.alarm_volume <= 0:
            st.caption("🔇 Audio muted")
        elif not st.session_state.browser_audio_unlocked:
            st.caption("⚠️ Click Enable Audio or Test Alarm to allow browser playback.")
        else:
            st.caption(f"🔊 Browser audio unlocked ({st.session_state.alarm_volume}%)")

        st.markdown("---")
        mode_label = "ON ☁️ (WebRTC camera)" if DEPLOYMENT_MODE else "OFF 🖥️ (local webcam)"
        st.markdown(f"**Deployment mode:** {mode_label}")
        if ice_status is not None:
            st.markdown(f"**WebRTC ICE:** {ice_status.provider}")
        st.markdown(f"**Alert threshold (heuristic):** {THREAT_THRESHOLD}%")
        st.markdown("---")
        st.caption(f"Snapshots: {SNAPSHOT_OUTPUT_DIR}")
        st.caption(f"Reports: {REPORT_OUTPUT_DIR}")

    if st.session_state.pending_alarm_play:
        st.session_state.pending_alarm_play = False
        _play_browser_alarm(autoplay=True)

    if mode == "Live Camera":
        render_live_camera(model, ice_status)
    else:
        render_upload_mode(model)

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center;color:gray;font-size:12px;'>"
        "HawkEye AI Surveillance System · YOLOv8 · Streamlit · streamlit-webrtc · Experimental Heuristic Demo"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
