import array
import io
import logging
import os
import threading
import time
import wave
from pathlib import Path

# winsound is Windows-only — safe to import conditionally
try:
    import winsound
except ImportError:
    winsound = None

from config.settings import ALARM_COOLDOWN_SECONDS, ALARM_SOUND_FILE, DEPLOYMENT_MODE
from utils.helpers import ensure_folder, get_timestamp_string

logger = logging.getLogger(__name__)

# pygame for local desktop audio playback (skipped in headless cloud/Docker mode)
PYGAME_AVAILABLE = False
pygame = None
if not DEPLOYMENT_MODE:
    try:
        import pygame as _pygame

        pygame = _pygame
        PYGAME_AVAILABLE = True
    except Exception as exc:
        logger.warning("pygame unavailable for local audio alerts: %s", exc)

try:
    import numpy as np

    NUMPY_AVAILABLE = True
except Exception as exc:
    logger.warning("numpy import failed in alerts module: %s", exc)
    np = None
    NUMPY_AVAILABLE = False

# Global alarm state
_alarm_playing = False
_alarm_thread = None
_mixer_initialized = False


def _initialize_mixer_once():
    global _mixer_initialized, PYGAME_AVAILABLE
    if _mixer_initialized or not PYGAME_AVAILABLE or pygame is None:
        return
    try:
        pygame.mixer.init()
        _mixer_initialized = True
        logger.info("pygame mixer initialized")
    except Exception as exc:
        logger.warning("pygame mixer initialization failed: %s", exc)
        PYGAME_AVAILABLE = False
        _mixer_initialized = False


def _make_beep_sound(duration=0.35, freq=880, volume=0.5, sample_rate=44100):
    if not NUMPY_AVAILABLE or not PYGAME_AVAILABLE:
        return None
    samples = np.arange(int(sample_rate * duration), dtype=np.float32)
    wave = np.sin(2.0 * np.pi * freq * samples / sample_rate)
    audio = np.int16(wave * volume * 32767)
    return pygame.sndarray.make_sound(audio)


def _play_pygame_alarm():
    """Play alarm sound using pygame.mixer."""
    global _alarm_playing
    _initialize_mixer_once()
    try:
        sound = None
        if PYGAME_AVAILABLE and _mixer_initialized:
            if ALARM_SOUND_FILE.exists() and ALARM_SOUND_FILE.stat().st_size > 0:
                try:
                    sound = pygame.mixer.Sound(str(ALARM_SOUND_FILE))
                except Exception as exc:
                    logger.warning("Failed to load alarm sound file %s: %s", ALARM_SOUND_FILE, exc)
                    sound = None
            else:
                logger.warning("Alarm sound file missing or empty: %s", ALARM_SOUND_FILE)

        if sound is None and PYGAME_AVAILABLE and NUMPY_AVAILABLE:
            sound = _make_beep_sound()

        if sound is not None:
            sound.play(loops=-1)
            while _alarm_playing:
                time.sleep(0.1)
            try:
                pygame.mixer.stop()
            except Exception as exc:
                logger.debug("Error stopping pygame mixer: %s", exc)
        elif os.name == "nt":
            _play_windows_alarm()
        else:
            logger.info("No local audio backend available for alarm playback")
            while _alarm_playing:
                time.sleep(0.25)
    except Exception as exc:
        logger.exception("Alarm playback error: %s", exc)
        _play_windows_alarm()


def _play_windows_alarm():
    """Play a short beep sequence using winsound (Windows only)."""
    global _alarm_playing
    if not winsound:
        return
    try:
        while _alarm_playing:
            winsound.Beep(1000, 300)
            if not _alarm_playing:
                break
            winsound.Beep(1200, 300)
            time.sleep(0.1)
    except Exception as exc:
        logger.warning("winsound playback failed: %s", exc)


def start_alarm():
    """Start the alarm in a background thread."""
    global _alarm_playing, _alarm_thread

    if _alarm_playing:
        return
    _alarm_playing = True

    if PYGAME_AVAILABLE:
        _alarm_thread = threading.Thread(target=_play_pygame_alarm, daemon=True)
        _alarm_thread.start()
    elif os.name == "nt":
        _alarm_thread = threading.Thread(target=_play_windows_alarm, daemon=True)
        _alarm_thread.start()
    else:
        logger.info("No audio backend available to start local alarm")


def stop_alarm():
    """Stop the currently playing alarm."""
    global _alarm_playing, _alarm_thread
    _alarm_playing = False

    if pygame and pygame.mixer.get_init():
        try:
            pygame.mixer.stop()
        except Exception as exc:
            logger.debug("Error stopping pygame mixer: %s", exc)

    if _alarm_thread and _alarm_thread.is_alive():
        _alarm_thread.join(timeout=1.0)


def play_alarm():
    """Backward-compatible wrapper for starting the alarm."""
    start_alarm()


def ensure_alarm_sound() -> Path:
    if ALARM_SOUND_FILE.exists() and ALARM_SOUND_FILE.stat().st_size > 0:
        return ALARM_SOUND_FILE
    raise FileNotFoundError(f"Alarm sound missing or empty: {ALARM_SOUND_FILE}")


def load_alarm_audio_bytes(volume: float = 1.0) -> bytes:
    """Load assets/alarm.wav as valid WAV bytes scaled by volume (0.0 to 1.0)."""
    sound_path = ensure_alarm_sound()
    clamped = max(0.0, min(1.0, float(volume)))
    raw_bytes = sound_path.read_bytes()
    if clamped >= 0.999:
        return raw_bytes

    with wave.open(io.BytesIO(raw_bytes), "rb") as wf_in:
        params = wf_in.getparams()
        frames = wf_in.readframes(wf_in.getnframes())

    if params.sampwidth != 2:
        return raw_bytes

    samples = array.array("h")
    samples.frombytes(frames)
    scaled = array.array("h", (max(-32768, min(32767, int(s * clamped))) for s in samples))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf_out:
        wf_out.setparams(params)
        wf_out.writeframes(scaled.tobytes())
    return buf.getvalue()


def capture_snapshot(frame, output_dir, name_prefix="alert"):
    output_dir = ensure_folder(output_dir)
    filename = f"{name_prefix}_{get_timestamp_string()}.jpg"
    path = output_dir / filename
    try:
        import cv2

        ok = cv2.imwrite(str(path), frame)
        if not ok:
            logger.error("cv2.imwrite failed for snapshot %s", path)
            return None
    except Exception as exc:
        logger.exception("Snapshot capture failed for %s: %s", path, exc)
        return None
    return path


def should_alert(previous_threat: int, current_threat: int, threshold: int) -> bool:
    return current_threat >= threshold and previous_threat < threshold
