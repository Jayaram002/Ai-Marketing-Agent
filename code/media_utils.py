"""Multimodal media inspection utilities for images and videos."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import cv2
except ImportError:
    cv2 = None
from PIL import Image, ImageDraw, ImageFont

from config import CACHE_DIR, DATASET_DIR


def resolve_media_path(media_path: str) -> Optional[Path]:
    """Resolve a relative media path from ads.sqlite against dataset/."""
    if not media_path:
        return None
    p = Path(media_path)
    if p.is_absolute() and p.exists():
        return p
    candidate = DATASET_DIR / media_path
    if candidate.exists():
        return candidate
    candidate2 = DATASET_DIR / "media" / media_path
    if candidate2.exists():
        return candidate2
    return None


def get_video_metadata(video_path: Path) -> Dict[str, Any]:
    """Return duration, fps, frame count, and dimensions for an MP4 file."""
    if cv2 is None:
        return {"error": "OpenCV not available in this runtime."}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"error": f"Unable to open video: {video_path.name}"}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_sec = round(frame_count / fps, 2) if fps > 0 else 0.0
    cap.release()
    return {
        "duration_sec": duration_sec,
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "width": width,
        "height": height,
    }


def _annotate_frame(img: Image.Image, label: str) -> Image.Image:
    """Stamp a clear timestamp label in the top-left corner of a frame."""
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)
    pad = 6
    text_w = max(90, len(label) * 8 + 16)
    draw.rectangle([0, 0, text_w, 24], fill=(15, 23, 42))
    draw.text((pad, 5), label, fill=(248, 250, 252))
    return annotated


def extract_video_frames(
    video_path: Path,
    target_timestamps_ms: Optional[List[int]] = None,
    max_frames: int = 6,
    max_dim: int = 768,
) -> List[Tuple[str, bytes]]:
    """Extract JPEG-encoded key frames with timestamp labels from a video."""
    if cv2 is None:
        return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_ms = int((total_frames / fps) * 1000) if fps > 0 and total_frames > 0 else 0

    timestamps_ms: List[int] = []
    if target_timestamps_ms:
        for t in target_timestamps_ms:
            if 0 <= t <= max(duration_ms, t):
                timestamps_ms.append(int(t))

    # Always include evenly spaced coverage across the video up to max_frames
    if duration_ms > 0:
        n_even = max(3, max_frames - len(timestamps_ms))
        if n_even > 0:
            step = duration_ms / max(n_even, 1)
            for i in range(n_even):
                t = int(min(duration_ms - 100, i * step + 200)) if duration_ms > 300 else 0
                timestamps_ms.append(max(0, t))

    # Deduplicate timestamps within 400ms of each other and cap at max_frames
    deduped: List[int] = []
    for t in sorted(set(timestamps_ms)):
        if not deduped or abs(t - deduped[-1]) >= 400:
            deduped.append(t)
    deduped = deduped[:max_frames]

    frames: List[Tuple[str, bytes]] = []
    for t_ms in deduped:
        cap.set(cv2.CAP_PROP_POS_MSEC, t_ms)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        pil_img.thumbnail((max_dim, max_dim))
        sec = t_ms / 1000.0
        mm = int(sec // 60)
        ss = sec % 60
        ts_label = f"{mm:02d}:{ss:05.2f}"
        pil_img = _annotate_frame(pil_img, ts_label)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=85)
        frames.append((ts_label, buf.getvalue()))

    cap.release()
    return frames


def load_image_for_vlm(
    image_path: Path,
    max_dim: int = 1024,
    include_top_crop_pct: Optional[int] = None,
) -> Dict[str, Any]:
    """Load an image as JPEG bytes for Gemini Vision, optionally generating a top-crop preview."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size
        full_copy = rgb.copy()
        full_copy.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        full_copy.save(buf, format="JPEG", quality=90)
        result: Dict[str, Any] = {
            "width": orig_w,
            "height": orig_h,
            "full_bytes": buf.getvalue(),
            "mime_type": "image/jpeg",
        }
        if include_top_crop_pct and 10 <= include_top_crop_pct < 100:
            crop_h = int(orig_h * (include_top_crop_pct / 100.0))
            cropped = rgb.crop((0, 0, orig_w, crop_h))
            cropped.thumbnail((max_dim, max_dim))
            cbuf = io.BytesIO()
            cropped.save(cbuf, format="JPEG", quality=90)
            result["top_crop_pct"] = include_top_crop_pct
            result["top_crop_bytes"] = cbuf.getvalue()
        return result


def get_cached_media_analysis(cache_key: str) -> Optional[Dict[str, Any]]:
    """Load cached VLM media inspection result if available."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:24]
    path = CACHE_DIR / f"media_{h}.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def save_cached_media_analysis(cache_key: str, data: Dict[str, Any]) -> None:
    """Persist VLM media inspection result to local cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:24]
    path = CACHE_DIR / f"media_{h}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
