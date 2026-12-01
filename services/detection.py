import logging
import math
from pathlib import Path
from typing import Optional

import cv2
from ultralytics import YOLO

from config.settings import (
    CONFIDENCE_THRESHOLD,
    DEFAULT_MODEL_PATH,
    FALLBACK_MODEL_NAME,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    MODELS_DIR,
    THREAT_CLASS_SCORES,
    YOLO_IMGSZ,
)

logger = logging.getLogger(__name__)


def load_model(model_path: Optional[Path] = None):
    """Load the YOLOv8 model from disk, validating against empty/corrupt files."""
    target_path = Path(model_path or DEFAULT_MODEL_PATH)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.exists() and target_path.stat().st_size == 0:
        logger.warning("Removing empty 0-byte model file at %s", target_path)
        target_path.unlink()

    candidates = [str(target_path)]
    fallback_path = MODELS_DIR / f"{FALLBACK_MODEL_NAME}.pt"
    if str(fallback_path) != str(target_path):
        candidates.append(str(fallback_path))

    last_error: Optional[Exception] = None
    for candidate in candidates:
        try:
            logger.info("Loading YOLO model from %s", candidate)
            model = YOLO(candidate)
            return model
        except Exception as exc:
            logger.exception("Failed loading YOLO model from %s", candidate)
            last_error = exc

    raise RuntimeError(
        f"Unable to load YOLOv8 model ({target_path}). Last error: {last_error}"
    ) from last_error


def _bbox_center(bbox: tuple) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _normalize_label(label: str, bbox: tuple) -> str:
    if label == "laptop":
        x1, y1, x2, y2 = bbox
        area = (x2 - x1) * (y2 - y1)
        if area < 5000:
            return "cell phone"
    return label


def _base_threat(label: str, confidence: float) -> int:
    if label == "person":
        base = THREAT_CLASS_SCORES.get("person", 20)
    else:
        base = THREAT_CLASS_SCORES.get(label, 10)
    return min(int(base * confidence), 100)


def calculate_threat_score(detections) -> int:
    """Experimental demonstration heuristic based on COCO detections and proximity.

    This is NOT a validated security or risk assessment model.
    """
    threat = 0
    persons = [det for det in detections if det["label"] == "person"]
    objects = [det for det in detections if det["label"] != "person"]

    for det in detections:
        threat += _base_threat(det["label"], det["confidence"])

    # Heuristic multi-person proximity boost
    if len(persons) >= 2:
        crowd_bonus = min(len(persons) * 5, 20)
        threat += crowd_bonus
        for i in range(len(persons)):
            for j in range(i + 1, len(persons)):
                dist = _distance(
                    _bbox_center(persons[i]["bbox"]),
                    _bbox_center(persons[j]["bbox"]),
                )
                if dist < FRAME_WIDTH * 0.25:
                    threat += 18
                elif dist < FRAME_WIDTH * 0.45:
                    threat += 8

    # Person + object proximity heuristic
    for person in persons:
        pc = _bbox_center(person["bbox"])
        for obj in objects:
            oc = _bbox_center(obj["bbox"])
            dist = _distance(pc, oc)
            if dist < FRAME_WIDTH * 0.30:
                if obj["label"] == "cell phone":
                    threat += 30
                elif obj["label"] == "laptop":
                    threat += 22
                elif obj["label"] in {"backpack", "handbag", "suitcase"}:
                    threat += 18
                else:
                    threat += 6

    # Person + object co-occurrence boosts
    if persons and any(obj["label"] == "cell phone" for obj in objects):
        threat += 26
    if persons and any(obj["label"] == "laptop" for obj in objects):
        threat += 18
    if persons and any(obj["label"] in {"backpack", "handbag"} for obj in objects):
        threat += 12

    # Crowd count heuristic boost
    if len(persons) >= 4:
        threat += 18
    if len(persons) >= 6:
        threat += 12

    return min(int(threat), 100)


def draw_boxes(frame, detections):
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        label = detection["label"]
        conf = detection["confidence"]
        threat = detection.get("threat", 0)

        if threat >= 70:
            color = (0, 0, 255)
        elif threat >= 35:
            color = (0, 215, 255)
        else:
            color = (0, 255, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        label_text = f"{label} {conf:.2f} | H {threat}%"
        text_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        label_y = max(y1, 30)
        cv2.rectangle(frame, (x1, label_y - 30), (x1 + text_size[0] + 12, label_y), color, -1)
        cv2.putText(
            frame,
            label_text,
            (x1 + 5, label_y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
    return frame


def process_frame(frame, model):
    if frame is None:
        raise ValueError("Cannot process an empty frame.")
    if model is None:
        raise RuntimeError("YOLOv8 model is not loaded.")

    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

    try:
        results = model(frame, verbose=False, conf=CONFIDENCE_THRESHOLD, imgsz=YOLO_IMGSZ, half=False)
    except Exception as exc:
        logger.exception("YOLO inference failed")
        raise RuntimeError(f"YOLO inference failed: {exc}") from exc

    detections = []
    for result in results:
        if not hasattr(result, "boxes") or result.boxes is None:
            continue
        for box in result.boxes:
            xyxy = box.xyxy
            if xyxy is None or len(xyxy) == 0:
                continue
            bbox = tuple(map(int, xyxy[0].tolist()))
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if conf < CONFIDENCE_THRESHOLD:
                continue
            label = model.names[cls_id] if hasattr(model, "names") else str(cls_id)
            label = _normalize_label(label, bbox)
            detections.append(
                {
                    "label": label,
                    "confidence": conf,
                    "bbox": bbox,
                    "threat": _base_threat(label, conf),
                }
            )

    threat_score = calculate_threat_score(detections)
    annotated_frame = draw_boxes(frame.copy(), detections)
    return annotated_frame, detections, threat_score
