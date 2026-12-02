import array
import io
import os
import unittest
import wave

from services.alerts import ensure_alarm_sound, load_alarm_audio_bytes, should_alert
from services.detection import calculate_threat_score
from services.reporting import (
    classify_heuristic_risk,
    export_csv_report,
    export_txt_report,
    summarize_events,
)
from services.webrtc_config import prioritize_tcp_turn_servers, resolve_webrtc_ice_status


class TestHawkEyeCore(unittest.TestCase):
    def test_alarm_wav_and_volume_scaling(self):
        alarm_path = ensure_alarm_sound()
        self.assertTrue(alarm_path.exists())
        self.assertGreater(alarm_path.stat().st_size, 0)

        full_wav = load_alarm_audio_bytes(1.0)
        half_wav = load_alarm_audio_bytes(0.5)
        zero_wav = load_alarm_audio_bytes(0.0)

        def max_amp(data: bytes) -> int:
            with wave.open(io.BytesIO(data), "rb") as wf:
                samples = array.array("h")
                samples.frombytes(wf.readframes(wf.getnframes()))
                return max(abs(s) for s in samples)

        amp_full = max_amp(full_wav)
        amp_half = max_amp(half_wav)
        amp_zero = max_amp(zero_wav)
        self.assertGreater(amp_full, 5000)
        self.assertLessEqual(abs(amp_half - amp_full * 0.5), 50)
        self.assertEqual(amp_zero, 0)

    def test_threat_heuristic_and_alert_edge(self):
        self.assertEqual(calculate_threat_score([]), 0)
        score = calculate_threat_score(
            [
                {"label": "person", "confidence": 0.9, "bbox": (100, 100, 200, 300), "threat": 18},
                {"label": "cell phone", "confidence": 0.85, "bbox": (130, 150, 170, 200), "threat": 72},
            ]
        )
        self.assertGreaterEqual(score, 70)
        self.assertLessEqual(score, 100)
        self.assertTrue(should_alert(20, 75, 70))
        self.assertFalse(should_alert(72, 80, 70))

    def test_risk_classification_consistency(self):
        self.assertEqual(classify_heuristic_risk(18), "LOW")
        self.assertEqual(classify_heuristic_risk(40), "MEDIUM")
        self.assertEqual(classify_heuristic_risk(70), "HIGH")

        summary = summarize_events([{"label": "person", "confidence": 0.9, "threat": 18}])
        self.assertEqual(summary["person"]["risk"], "LOW")

        csv_bytes = export_csv_report(summary, 0, 0)
        txt_bytes = export_txt_report(summary, 0, 0)
        self.assertIn(b"Experimental demonstration heuristic", csv_bytes)
        self.assertIn(b"EXPERIMENTAL HEURISTIC", txt_bytes)

    def test_webrtc_turn_tcp_prioritization(self):
        metered = [
            {"urls": "stun:stun.relay.metered.ca:80"},
            {"urls": "turn:global.relay.metered.ca:80", "username": "u", "credential": "c"},
            {"urls": "turns:global.relay.metered.ca:443?transport=tcp", "username": "u", "credential": "c"},
        ]
        ordered = prioritize_tcp_turn_servers(metered)
        self.assertEqual(ordered[0]["urls"], "turns:global.relay.metered.ca:443?transport=tcp")

        saved = {k: os.environ.pop(k, None) for k in ("CLOUDFLARE_TURN_KEY_ID", "CLOUDFLARE_TURN_KEY_API_TOKEN", "METERED_TURN_DOMAIN", "METERED_TURN_API_KEY", "WEBRTC_TURN_URLS", "TWILIO_ACCOUNT_SID")}
        try:
            status = resolve_webrtc_ice_status()
            self.assertFalse(status.turn_configured)
            self.assertIn("STUN-only", status.provider)
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
