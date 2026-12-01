"""
SurveillanceProcessor — streamlit-webrtc VideoProcessorBase subclass.

This runs in a BACKGROUND THREAD (not the Streamlit main thread).
All shared state is protected by a threading.Lock.
"""

import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List

import av
import cv2

from config.settings import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    MAX_SCREENSHOTS,
    SNAPSHOT_OUTPUT_DIR,
    THREAT_THRESHOLD,
)
from services.alerts import capture_snapshot, should_alert
from services.detection import process_frame

logger = logging.getLogger(__name__)

try:
    from streamlit_webrtc import VideoProcessorBase

    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False

    class VideoProcessorBase:  # type: ignore[misc]
        """Stub — allows module to import safely without streamlit-webrtc."""

        def recv(self, frame):
            return frame


@dataclass
class SharedState:
    """Thread-safe container for live WebRTC metrics."""

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    threat_history: Deque[int] = field(default_factory=lambda: deque(maxlen=100))
    suspicious_events: Deque[dict] = field(default_factory=lambda: deque(maxlen=100))
    alert_count: int = 0
    screenshots: List[str] = field(default_factory=list)
    last_threat_score: int = 0
    last_frame_ts: float = 0.0
    processed_frames: int = 0
    new_alert: bool = False
    last_error: str = ""

    def snapshot(self) -> dict:
        """Return a consistent shallow copy — safe to call from main thread."""
        with self._lock:
            return {
                "threat_history": list(self.threat_history),
                "suspicious_events": list(self.suspicious_events),
                "alert_count": self.alert_count,
                "screenshots": list(self.screenshots),
                "last_threat_score": self.last_threat_score,
                "last_frame_ts": self.last_frame_ts,
                "processed_frames": self.processed_frames,
                "new_alert": self.new_alert,
                "last_error": self.last_error,
            }

    def clear_new_alert(self) -> None:
        with self._lock:
            self.new_alert = False

    def reset(self) -> None:
        with self._lock:
            self.threat_history.clear()
            self.suspicious_events.clear()
            self.alert_count = 0
            self.screenshots.clear()
            self.last_threat_score = 0
            self.last_frame_ts = 0.0
            self.processed_frames = 0
            self.new_alert = False
            self.last_error = ""


class SurveillanceProcessor(VideoProcessorBase):
    """WebRTC video processor (runs in background thread).

    IMPORTANT: Never call st.* functions here — this runs off the main thread.
    """

    def __init__(self, model, shared_state: SharedState) -> None:
        self.model = model
        self.state = shared_state
        self._last_screenshot_ts: float = 0.0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Process one incoming video frame and return the annotated version."""
        try:
            img = frame.to_ndarray(format="bgr24")
            img_resized = cv2.resize(img, (FRAME_WIDTH, FRAME_HEIGHT))

            annotated, detections, threat_score = process_frame(img_resized, self.model)
            now = time.time()

            with self.state._lock:
                self.state.processed_frames += 1
                self.state.last_error = ""
                self.state.threat_history.append(threat_score)

                prev_threat = self.state.last_threat_score
                self.state.last_threat_score = threat_score
                self.state.last_frame_ts = now

                if should_alert(prev_threat, threat_score, THREAT_THRESHOLD):
                    self.state.alert_count += 1
                    self.state.new_alert = True
                    for det in detections:
                        self.state.suspicious_events.append(
                            {
                                "label": det["label"],
                                "confidence": int(det["confidence"] * 100),
                                "threat": int(det.get("threat", 0)),
                            }
                        )

                if threat_score >= THREAT_THRESHOLD and now - self._last_screenshot_ts > 3.0:
                    path = capture_snapshot(annotated, SNAPSHOT_OUTPUT_DIR, "webrtc_alert")
                    if path:
                        self.state.screenshots.append(str(path))
                        self._last_screenshot_ts = now
                        while len(self.state.screenshots) > MAX_SCREENSHOTS:
                            oldest_shot = self.state.screenshots.pop(0)
                            try:
                                if os.path.exists(oldest_shot):
                                    os.remove(oldest_shot)
                            except OSError as exc:
                                logger.warning("Failed removing old screenshot %s: %s", oldest_shot, exc)

            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            return av.VideoFrame.from_ndarray(annotated_rgb, format="rgb24")

        except Exception as exc:
            logger.exception("WebRTC frame processing error: %s", exc)
            with self.state._lock:
                self.state.last_error = str(exc)
            return frame
