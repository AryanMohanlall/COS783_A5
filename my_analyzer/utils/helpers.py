import json
import mimetypes
from pathlib import Path
from typing import Any, Dict


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def is_image_file(file_path: str) -> bool:
    path = Path(file_path)
    mime_type, _ = mimetypes.guess_type(path.name)
    return path.suffix.lower() in IMAGE_EXTENSIONS or bool(mime_type and mime_type.startswith("image/"))


def is_video_file(file_path: str) -> bool:
    path = Path(file_path)
    mime_type, _ = mimetypes.guess_type(path.name)
    return path.suffix.lower() in VIDEO_EXTENSIONS or bool(mime_type and mime_type.startswith("video/"))


def make_error(module: str, error: Exception) -> Dict[str, Any]:
    return {
        "module": module,
        "status": "error",
        "error": f"{type(error).__name__}: {error}",
    }


def print_json(data: Dict[str, Any]) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))
