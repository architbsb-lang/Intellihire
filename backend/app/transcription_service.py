"""Lazy, local faster-whisper transcription; no external transcription API calls."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from .video_service import VideoServiceError


logger = logging.getLogger(__name__)


WHISPER_MODEL_NAME = os.getenv("INTELLIHIRE_WHISPER_MODEL", "base").strip() or "base"
WHISPER_DEVICE = os.getenv("INTELLIHIRE_WHISPER_DEVICE", "cpu").strip() or "cpu"
WHISPER_COMPUTE_TYPE = os.getenv("INTELLIHIRE_WHISPER_COMPUTE_TYPE", "int8").strip() or "int8"
WHISPER_MODEL_DIR = os.getenv("INTELLIHIRE_WHISPER_MODEL_DIR") or None
_model = None
_model_lock = threading.Lock()
_inference_lock = threading.Lock()


def _get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    from faster_whisper import WhisperModel
                except ImportError:
                    raise VideoServiceError("Local transcription is unavailable. Install the faster-whisper dependency.", 503) from None
                try:
                    _model = WhisperModel(
                        WHISPER_MODEL_NAME,
                        device=WHISPER_DEVICE,
                        compute_type=WHISPER_COMPUTE_TYPE,
                        download_root=WHISPER_MODEL_DIR,
                    )
                except Exception as exc:
                    raise VideoServiceError(
                        f"The configured local Whisper model could not be loaded ({type(exc).__name__}). Check the model name and local model cache.",
                        503,
                    ) from None
    return _model


def transcribe_wav(wav_path: Path) -> dict:
    if not wav_path.is_file() or wav_path.stat().st_size <= 44:
        raise VideoServiceError("Extracted audio is empty or unavailable for transcription.", 422)
    model = _get_model()
    try:
        with _inference_lock:
            segments_iter, info = model.transcribe(str(wav_path), beam_size=5, vad_filter=True)
            segments = []
            text_parts = []
            for segment in segments_iter:
                text = (segment.text or "").strip()
                if not text:
                    continue
                start, end = float(segment.start), float(segment.end)
                if start < 0 or end < start:
                    continue
                segments.append({"start_seconds": round(start, 3), "end_seconds": round(end, 3), "text": text})
                text_parts.append(text)
    except VideoServiceError:
        raise
    except Exception as exc:
        logger.exception("Local Faster-Whisper transcription failed")
        raise VideoServiceError(f"Local transcription failed ({type(exc).__name__}). Try processing the video again.", 422) from None
    transcript = " ".join(text_parts).strip()
    if not transcript or not segments:
        raise VideoServiceError("No speech could be transcribed from this video.", 422)
    return {
        "transcript_text": transcript,
        "transcript_segments": segments,
        "language": getattr(info, "language", None),
        "model_identifier": f"faster-whisper:{WHISPER_MODEL_NAME}",
    }
