"""Private video storage, media validation, and audio extraction helpers."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

from fastapi import UploadFile

from .database import PROJECT_ROOT


_configured_storage = Path(os.getenv("INTELLIHIRE_VIDEO_STORAGE_DIR", str(PROJECT_ROOT / "uploads" / "videos"))).expanduser()
VIDEO_STORAGE_DIR = _configured_storage if _configured_storage.is_absolute() else PROJECT_ROOT / _configured_storage
MAX_VIDEO_BYTES = int(os.getenv("INTELLIHIRE_MAX_VIDEO_BYTES", str(100 * 1024 * 1024)))
MAX_VIDEO_DURATION_SECONDS = 300.0
FFMPEG_BINARY = os.getenv("INTELLIHIRE_FFMPEG_PATH", "ffmpeg")
FFPROBE_BINARY = os.getenv("INTELLIHIRE_FFPROBE_PATH", "ffprobe")
SUPPORTED_EXTENSIONS = {".mp4", ".mov"}
SUPPORTED_MIME_TYPES = {"video/mp4", "video/quicktime", "application/octet-stream"}


class VideoServiceError(ValueError):
    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


def private_storage_dir() -> Path:
    directory = VIDEO_STORAGE_DIR.resolve()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        directory.chmod(0o700)
    except OSError:
        pass
    return directory


def resolve_storage_key(storage_key: str) -> Path:
    if not storage_key or Path(storage_key).name != storage_key or storage_key in {".", ".."}:
        raise VideoServiceError("The stored video reference is invalid.", 404)
    path = (private_storage_dir() / storage_key).resolve()
    if private_storage_dir() not in path.parents or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise VideoServiceError("The stored video reference is invalid.", 404)
    return path


def _probe(path: Path) -> dict[str, Any]:
    command = [
        FFPROBE_BINARY,
        "-v", "error",
        "-show_entries", "format=format_name,duration:stream=codec_type,codec_name",
        "-of", "json", str(path),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    except subprocess.TimeoutExpired:
        raise VideoServiceError("Video validation timed out. Try a smaller or simpler MP4/MOV file.", 422) from None
    except OSError:
        raise VideoServiceError("FFprobe could not inspect the uploaded video.", 503) from None
    if result.returncode != 0:
        raise VideoServiceError("The uploaded file is corrupted or is not a supported MP4/MOV video.", 422)
    try:
        metadata = json.loads(result.stdout)
        media_format = metadata.get("format") or {}
        formats = {value.strip().lower() for value in (media_format.get("format_name") or "").split(",")}
        if not formats.intersection({"mov", "mp4", "m4a", "3gp", "3g2", "mj2"}):
            raise ValueError("unsupported container")
        duration = float(media_format.get("duration"))
        streams = metadata.get("streams") or []
        if not any(stream.get("codec_type") == "video" for stream in streams):
            raise ValueError("no video stream")
        if not any(stream.get("codec_type") == "audio" for stream in streams):
            raise VideoServiceError("The video has no extractable audio stream.", 422)
        if not (duration > 0):
            raise ValueError("invalid duration")
        if duration > MAX_VIDEO_DURATION_SECONDS:
            raise VideoServiceError("Video duration exceeds the 5-minute limit.", 413)
        container = path.suffix.lower().lstrip(".")
        # ISO Base Media files expose their major brand in the ftyp box. Use it
        # when available so a renamed MOV/MP4 receives the correct content type.
        with path.open("rb") as media_file:
            header = media_file.read(64)
        ftyp_offset = header.find(b"ftyp")
        if ftyp_offset >= 0 and len(header) >= ftyp_offset + 8:
            brand = header[ftyp_offset + 4:ftyp_offset + 8]
            if brand == b"qt  ":
                container = "mov"
            elif brand.startswith((b"iso", b"mp4", b"avc", b"dash", b"M4V ", b"M4VH", b"F4V ", b"MSNV")):
                container = "mp4"
            elif brand.startswith((b"3gp", b"3g2")):
                raise ValueError("unsupported container")
        if container not in {"mp4", "mov"}:
            raise ValueError("unsupported container")
        return {
            "duration_seconds": round(duration, 3),
            "container_format": container,
            "mime_type": "video/quicktime" if container == "mov" else "video/mp4",
            "audio_codec": next((stream.get("codec_name") for stream in streams if stream.get("codec_type") == "audio"), None),
        }
    except VideoServiceError:
        raise
    except (TypeError, ValueError, json.JSONDecodeError):
        raise VideoServiceError("The file does not contain valid supported video metadata.", 422) from None


def inspect_video(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise VideoServiceError("The stored video is missing or empty.", 422)
    return _probe(path)


async def save_video_upload(upload: UploadFile) -> tuple[str, str, int, dict[str, Any]]:
    original_name = (upload.filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    extension = Path(original_name).suffix.lower()
    if not original_name or extension not in SUPPORTED_EXTENSIONS:
        raise VideoServiceError("Upload a video in MP4 or MOV format.", 415)
    claimed_mime = (upload.content_type or "").lower().split(";", 1)[0].strip()
    if claimed_mime and claimed_mime not in SUPPORTED_MIME_TYPES:
        raise VideoServiceError("The uploaded MIME type is not supported. Use MP4 or MOV.", 415)
    if MAX_VIDEO_BYTES <= 0:
        raise VideoServiceError("The configured video upload limit is invalid.", 500)
    safe_original_name = "".join(ch for ch in original_name if ch >= " " and ch != "\x7f")[:180]
    storage_key = f"{uuid.uuid4().hex}{extension}"
    path = resolve_storage_key(storage_key)
    total = 0
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as output:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_VIDEO_BYTES:
                    raise VideoServiceError(f"Video exceeds the configured {MAX_VIDEO_BYTES // (1024 * 1024)} MiB upload limit.", 413)
                output.write(chunk)
        if total == 0:
            raise VideoServiceError("The uploaded video is empty.", 422)
        if not shutil.which(FFPROBE_BINARY):
            raise VideoServiceError("FFprobe is not installed or configured. Install FFmpeg to validate video files.", 503)
        metadata = await asyncio.to_thread(inspect_video, path)
        mime_type = metadata.get("mime_type") or ("video/quicktime" if extension == ".mov" else "video/mp4")
        return safe_original_name, storage_key, total, {**metadata, "mime_type": mime_type}
    except Exception:
        path.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()


def extract_audio_wav(video_path: Path, wav_path: Path) -> None:
    if not shutil.which(FFMPEG_BINARY):
        raise VideoServiceError("FFmpeg is not installed or configured. Install FFmpeg to process video audio.", 503)
    command = [
        FFMPEG_BINARY, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
    except subprocess.TimeoutExpired:
        raise VideoServiceError("Audio extraction timed out. Try processing the video again.", 422) from None
    except OSError:
        raise VideoServiceError("FFmpeg could not extract audio from this video.", 503) from None
    if result.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size <= 44:
        raise VideoServiceError("Audio extraction failed. Confirm the video contains playable audio and try again.", 422)
