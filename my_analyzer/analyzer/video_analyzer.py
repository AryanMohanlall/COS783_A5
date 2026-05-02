from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from analyzer.content_analysis import ContentAnalyzer
from analyzer.face_recognition import FaceRecognizer
from analyzer.object_detection import ObjectDetector
from analyzer.tampering_detection import TamperingDetector


class VideoAnalyzer:
    """Extracts sampled frames, runs image analyzers, and detects abrupt scene cuts."""

    def __init__(self, sample_interval_seconds: float = 2.0) -> None:
        self.sample_interval_seconds = sample_interval_seconds
        self.object_detector = ObjectDetector()
        self.face_recognizer = FaceRecognizer()
        self.content_analyzer = ContentAnalyzer()
        self.tampering_detector = TamperingDetector()

    def analyze(self, video_path: str, mode: str = "all") -> Dict[str, Any]:
        try:
            import cv2
        except Exception as exc:
            return {"status": "error", "error": f"OpenCV unavailable: {type(exc).__name__}: {exc}"}

        capture = cv2.VideoCapture(str(Path(video_path)))
        if not capture.isOpened():
            return {"status": "error", "error": f"Unable to open video: {video_path}"}

        try:
            fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration_seconds = frame_count / fps if fps else 0.0
            interval_frames = max(1, int(fps * self.sample_interval_seconds))

            sampled_frames = []
            scene_cuts = []
            previous_hist = None
            frame_index = 0

            with tempfile.TemporaryDirectory() as temp_dir:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break

                    current_hist = self._frame_histogram(frame)
                    if previous_hist is not None:
                        diff = cv2.compareHist(previous_hist, current_hist, cv2.HISTCMP_BHATTACHARYYA)
                        if diff > 0.65:
                            scene_cuts.append(
                                {
                                    "frame": frame_index,
                                    "timestamp_seconds": round(frame_index / fps, 3),
                                    "difference_score": float(diff),
                                }
                            )
                    previous_hist = current_hist

                    if frame_index % interval_frames == 0:
                        frame_path = Path(temp_dir) / f"frame_{frame_index}.jpg"
                        cv2.imwrite(str(frame_path), frame)
                        sampled_frames.append(self._analyze_frame(frame_path, frame_index, fps, mode))

                    frame_index += 1

            return {
                "status": "ok",
                "video": {
                    "path": str(Path(video_path)),
                    "fps": fps,
                    "frame_count": frame_count,
                    "duration_seconds": duration_seconds,
                    "sample_interval_seconds": self.sample_interval_seconds,
                },
                "sampled_frames": sampled_frames,
                "scene_cuts": scene_cuts,
                "suspicious_cut_count": len(scene_cuts),
            }
        except Exception as exc:
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        finally:
            capture.release()

    def _analyze_frame(self, frame_path: Path, frame_index: int, fps: float, mode: str) -> Dict[str, Any]:
        frame_report: Dict[str, Any] = {
            "frame": frame_index,
            "timestamp_seconds": round(frame_index / fps, 3) if fps else math.nan,
        }

        if mode in ("all", "objects"):
            frame_report["objects"] = self.object_detector.analyze(str(frame_path))
        if mode in ("all", "faces"):
            frame_report["faces"] = self.face_recognizer.analyze(str(frame_path))
        if mode in ("all", "content"):
            frame_report["content"] = self.content_analyzer.analyze(str(frame_path))
        if mode in ("all", "tampering"):
            frame_report["tampering"] = self.tampering_detector.analyze(str(frame_path))

        return frame_report

    def _frame_histogram(self, frame: np.ndarray) -> np.ndarray:
        import cv2

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return hist


def analyze_video(video_path: str, mode: str = "all", sample_interval_seconds: float = 2.0) -> Dict[str, Any]:
    return VideoAnalyzer(sample_interval_seconds=sample_interval_seconds).analyze(video_path, mode=mode)
