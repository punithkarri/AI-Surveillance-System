import logging
from pathlib import Path

import cv2

from config.settings import RECORDING_FPS, VIDEO_CODEC

logger = logging.getLogger(__name__)


class VideoRecorder:
    def __init__(self, output_path, frame_size, fps=RECORDING_FPS):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.frame_size = frame_size
        self.fps = fps
        fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
        writer = cv2.VideoWriter(str(self.output_path), fourcc, float(self.fps), self.frame_size)
        if not writer.isOpened():
            logger.error("Failed to open VideoWriter at %s", self.output_path)
            writer.release()
            self.writer = None
        else:
            self.writer = writer

    def write(self, frame):
        if self.writer is None:
            return
        try:
            self.writer.write(frame)
        except Exception as exc:
            logger.exception("Failed writing frame to %s: %s", self.output_path, exc)

    def stop(self):
        if self.writer is not None:
            try:
                self.writer.release()
            except Exception as exc:
                logger.warning("Error releasing VideoWriter %s: %s", self.output_path, exc)
            finally:
                self.writer = None

    @property
    def active(self):
        return self.writer is not None
