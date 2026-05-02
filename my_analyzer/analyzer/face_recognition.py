from pathlib import Path
from typing import Any, Dict, List


class FaceRecognizer:
    """Face detection and demographic analysis using DeepFace."""

    def analyze(self, image_path: str) -> Dict[str, Any]:
        try:
            from deepface import DeepFace

            # enforce_detection=False keeps the pipeline alive when no face is found.
            raw_faces = DeepFace.analyze(
                img_path=str(Path(image_path)),
                actions=("age", "gender", "emotion"),
                enforce_detection=False,
                silent=True,
            )

            if isinstance(raw_faces, dict):
                raw_faces = [raw_faces]

            faces: List[Dict[str, Any]] = []
            for face in raw_faces:
                region = face.get("region", {})
                faces.append(
                    {
                        "location": {
                            "x": region.get("x"),
                            "y": region.get("y"),
                            "width": region.get("w"),
                            "height": region.get("h"),
                        },
                        "age": face.get("age"),
                        "gender": face.get("dominant_gender") or face.get("gender"),
                        "emotion": face.get("dominant_emotion"),
                        "emotion_scores": face.get("emotion"),
                        "face_confidence": face.get("face_confidence"),
                    }
                )

            return {"status": "ok", "faces": faces}
        except Exception as exc:
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}", "faces": []}


def analyze_faces(image_path: str) -> Dict[str, Any]:
    return FaceRecognizer().analyze(image_path)
