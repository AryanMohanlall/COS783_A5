import tempfile
from pathlib import Path
from typing import Any, Dict, List


class TamperingDetector:
    """Prototype tampering detector using ELA and EXIF consistency checks."""

    def analyze(self, image_path: str) -> Dict[str, Any]:
        ela_result = self.error_level_analysis(image_path)
        exif_result = self.analyze_exif(image_path)
        flags = self._collect_flags(ela_result, exif_result)
        confidence = self._score(ela_result, flags)

        return {
            "status": "ok",
            "tampering_confidence": confidence,
            "flags": flags,
            "ela": ela_result,
            "exif": exif_result,
        }

    def error_level_analysis(self, image_path: str, quality: int = 90) -> Dict[str, Any]:
        try:
            import numpy as np
            from PIL import Image, ImageChops, ImageEnhance

            original = Image.open(Path(image_path)).convert("RGB")
            with tempfile.NamedTemporaryFile(suffix=".jpg") as temp_file:
                original.save(temp_file.name, "JPEG", quality=quality)
                recompressed = Image.open(temp_file.name).convert("RGB")
                diff = ImageChops.difference(original, recompressed)

            extrema = diff.getextrema()
            max_diff = max(channel[1] for channel in extrema) or 1
            scale = 255.0 / max_diff
            ela_image = ImageEnhance.Brightness(diff).enhance(scale)
            ela_array = np.asarray(ela_image).astype(np.float32)
            mean_error = float(np.mean(ela_array))
            std_error = float(np.std(ela_array))
            high_error_ratio = float(np.mean(ela_array > 50.0))

            return {
                "status": "ok",
                "mean_error": mean_error,
                "std_error": std_error,
                "high_error_ratio": high_error_ratio,
                "quality": quality,
            }
        except Exception as exc:
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    def analyze_exif(self, image_path: str) -> Dict[str, Any]:
        try:
            import exifread

            with open(Path(image_path), "rb") as image_file:
                tags = exifread.process_file(image_file, details=False)

            extracted = {key: str(value) for key, value in tags.items()}
            expected_fields = ["Image Make", "Image Model", "EXIF DateTimeOriginal"]
            missing_expected = [field for field in expected_fields if field not in extracted]
            software = extracted.get("Image Software") or extracted.get("EXIF Software")

            return {
                "status": "ok",
                "metadata_present": bool(extracted),
                "field_count": len(extracted),
                "missing_expected_fields": missing_expected,
                "software": software,
                "tags": extracted,
            }
        except Exception as exc:
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}", "tags": {}}

    def _collect_flags(self, ela_result: Dict[str, Any], exif_result: Dict[str, Any]) -> List[str]:
        flags: List[str] = []

        if ela_result.get("status") == "ok":
            if ela_result.get("mean_error", 0) > 35:
                flags.append("high_average_ela_error")
            if ela_result.get("high_error_ratio", 0) > 0.08:
                flags.append("large_regions_with_high_ela_error")

        if exif_result.get("status") == "ok":
            if not exif_result.get("metadata_present"):
                flags.append("missing_exif_metadata")
            if exif_result.get("missing_expected_fields"):
                flags.append("missing_common_camera_exif_fields")
            software = (exif_result.get("software") or "").lower()
            if any(name in software for name in ["photoshop", "gimp", "lightroom", "snapseed"]):
                flags.append("editing_software_present_in_exif")

        return flags

    def _score(self, ela_result: Dict[str, Any], flags: List[str]) -> float:
        score = 0.0
        if ela_result.get("status") == "ok":
            score += min(float(ela_result.get("mean_error", 0)) / 80.0, 0.35)
            score += min(float(ela_result.get("high_error_ratio", 0)) * 3.0, 0.25)
        score += min(len(flags) * 0.12, 0.4)
        return round(min(score, 1.0), 3)


def analyze_tampering(image_path: str) -> Dict[str, Any]:
    return TamperingDetector().analyze(image_path)
