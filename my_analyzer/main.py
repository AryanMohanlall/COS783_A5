import argparse
from pathlib import Path
from typing import Any, Dict

from analyzer.content_analysis import ContentAnalyzer
from analyzer.face_recognition import FaceRecognizer
from analyzer.object_detection import ObjectDetector
from analyzer.tampering_detection import TamperingDetector
from analyzer.video_analyzer import VideoAnalyzer
from utils.helpers import is_image_file, is_video_file, print_json


def analyze_image(file_path: str, mode: str) -> Dict[str, Any]:
    report: Dict[str, Any] = {"file": file_path, "type": "image", "mode": mode, "analysis": {}}

    if mode in ("all", "objects"):
        report["analysis"]["objects"] = ObjectDetector().analyze(file_path)
    if mode in ("all", "faces"):
        report["analysis"]["faces"] = FaceRecognizer().analyze(file_path)
    if mode in ("all", "content"):
        report["analysis"]["content"] = ContentAnalyzer().analyze(file_path)
    if mode in ("all", "tampering"):
        report["analysis"]["tampering"] = TamperingDetector().analyze(file_path)

    return report


def analyze_file(file_path: str, mode: str, sample_interval: float) -> Dict[str, Any]:
    path = Path(file_path)
    if not path.exists():
        return {"status": "error", "error": f"File does not exist: {file_path}"}

    try:
        if is_image_file(file_path):
            return analyze_image(file_path, mode)
        if is_video_file(file_path):
            return {
                "file": file_path,
                "type": "video",
                "mode": mode,
                "analysis": VideoAnalyzer(sample_interval_seconds=sample_interval).analyze(file_path, mode=mode),
            }
        return {"status": "error", "error": "Unsupported file type. Provide an image or video file."}
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prototype image and video analyzer")
    parser.add_argument("--file", required=True, help="Path to an image or video file")
    parser.add_argument(
        "--mode",
        default="all",
        choices=("all", "objects", "faces", "content", "tampering"),
        help="Analysis module to run",
    )
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=2.0,
        help="Seconds between sampled video frames",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = analyze_file(args.file, args.mode, args.sample_interval)
    print_json(report)


if __name__ == "__main__":
    main()
