"""Central configuration for the separate video evidence score."""

from __future__ import annotations

import json
import math
import os


DEFAULT_VIDEO_EVIDENCE_WEIGHTS = {
    "required_skill_evidence": 0.35,
    "project_work_experience": 0.25,
    "responsibility_alignment": 0.20,
    "technical_domain_knowledge": 0.15,
    "specific_examples": 0.05,
}


def get_video_evidence_weights() -> dict[str, float]:
    """Read weights from one JSON environment variable and normalize them."""
    raw = os.getenv("INTELLIHIRE_VIDEO_EVIDENCE_WEIGHTS")
    if not raw:
        values = dict(DEFAULT_VIDEO_EVIDENCE_WEIGHTS)
    else:
        try:
            values = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("INTELLIHIRE_VIDEO_EVIDENCE_WEIGHTS must be a JSON object.") from exc
        if not isinstance(values, dict) or set(values) != set(DEFAULT_VIDEO_EVIDENCE_WEIGHTS):
            raise ValueError("Video evidence weights must define exactly the configured component names.")
    try:
        weights = {key: float(values[key]) for key in DEFAULT_VIDEO_EVIDENCE_WEIGHTS}
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError("Video evidence weights must be finite non-negative numbers.") from exc
    if any(not math.isfinite(value) or value < 0 for value in weights.values()):
        raise ValueError("Video evidence weights must be finite non-negative numbers.")
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("At least one video evidence weight must be greater than zero.")
    return {key: round(value / total, 10) for key, value in weights.items()}
