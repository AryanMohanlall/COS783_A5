from pathlib import Path
from typing import Any, Dict, List, Optional


class ObjectDetector:
    """YOLOv8 object detector using ultralytics."""

    def __init__(self, model_name: str = "yolov8n.pt") -> None:
        self.model_name = model_name
        self.model = None
        self.load_error: Optional[str] = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO

            self.model = YOLO(self.model_name)
        except Exception as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"

    def analyze(self, image_path: str) -> Dict[str, Any]:
        if self.model is None:
            return {"status": "error", "error": self.load_error or "YOLO model is not loaded", "objects": []}

        try:
            results = self.model(str(Path(image_path)), verbose=False)
            detections: List[Dict[str, Any]] = []

            for result in results:
                names = result.names
                for box in result.boxes:
                    cls_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())
                    x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                    detections.append(
                        {
                            "label": names.get(cls_id, str(cls_id)),
                            "confidence": confidence,
                            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                        }
                    )

            return {"status": "ok", "model": self.model_name, "objects": detections}
        except Exception as exc:
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}", "objects": []}


def detect_objects(image_path: str, model_name: str = "yolov8n.pt") -> Dict[str, Any]:
    return ObjectDetector(model_name=model_name).analyze(image_path)
