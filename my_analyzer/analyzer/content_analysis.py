from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_LABELS = [
    "a photo of people",
    "a photo of a vehicle",
    "a photo of an animal",
    "a photo of food",
    "a landscape photo",
    "an indoor scene",
    "an outdoor scene",
    "a document or screenshot",
    "violent or dangerous content",
    "medical content",
]


class ContentAnalyzer:
    """Scene and content understanding using CLIP through HuggingFace transformers."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", labels: Optional[List[str]] = None) -> None:
        self.model_name = model_name
        self.labels = labels or DEFAULT_LABELS
        self.processor = None
        self.model = None
        self.load_error: Optional[str] = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            from transformers import CLIPModel, CLIPProcessor

            self.processor = CLIPProcessor.from_pretrained(self.model_name)
            self.model = CLIPModel.from_pretrained(self.model_name)
        except Exception as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"

    def analyze(self, image_path: str) -> Dict[str, Any]:
        if self.model is None or self.processor is None:
            return {
                "status": "error",
                "error": self.load_error or "CLIP model is not loaded",
                "categories": [],
                "tags": [],
            }

        try:
            import torch
            from PIL import Image

            image = Image.open(Path(image_path)).convert("RGB")
            inputs = self.processor(text=self.labels, images=image, return_tensors="pt", padding=True)

            with torch.no_grad():
                outputs = self.model(**inputs)
                probabilities = outputs.logits_per_image.softmax(dim=1)[0]

            ranked = sorted(
                (
                    {"label": label, "score": float(probabilities[index].item())}
                    for index, label in enumerate(self.labels)
                ),
                key=lambda item: item["score"],
                reverse=True,
            )
            tags = [item["label"].replace("a photo of ", "").replace("an ", "") for item in ranked[:5]]

            return {"status": "ok", "model": self.model_name, "categories": ranked, "tags": tags}
        except Exception as exc:
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}", "categories": [], "tags": []}


def analyze_content(image_path: str, labels: Optional[List[str]] = None) -> Dict[str, Any]:
    return ContentAnalyzer(labels=labels).analyze(image_path)
