"""Two-component final candidate evaluation using existing ATS, matching, and video evidence."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from .analysis_versions import ATS_SCORING_VERSION, UNIFIED_SCORING_VERSION

TOP_LEVEL_WEIGHTS = {"resume_score": 0.80, "video_analysis_score": 0.20}
RESUME_SUBCOMPONENT_WEIGHTS = {"ats_score": 0.50, "semantic_similarity_score": 0.50}


class UnifiedScoreInputError(ValueError):
    pass


def _validate_score(name: str, value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 100:
        raise UnifiedScoreInputError(f"{name} must be between 0 and 100, or unavailable.")
    return float(value)


def _canonical_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def unified_source_fingerprints(*, resume: Any, job: Any, matching: Any = None, video_score: Any = None, ats_configuration: Any = None) -> dict[str, str | None]:
    """Fingerprint each input group and the unified configuration independently."""
    resume_data = resume or {}
    job_data = job or {}
    match_data = matching or {}
    video_data = video_score or {}
    resume_fingerprint = _canonical_hash({
        "resume": resume_data,
        "job": job_data,
        "ats_configuration": ats_configuration or {},
        "ats_scoring_version": ATS_SCORING_VERSION,
    })
    matching_fingerprint = None if not match_data else _canonical_hash({
        "id": match_data.get("application_id"),
        "source_hash": match_data.get("source_hash"),
        "version_metadata": match_data.get("version_metadata") or {},
        "semantic_similarity_score": match_data.get("semantic_similarity_score"),
        "analysis_status": match_data.get("analysis_status"),
        "model_identifier": match_data.get("model_identifier"),
        "is_stale": match_data.get("is_stale", False),
    })
    video_fingerprint = None if not video_data else _canonical_hash({
        "id": video_data.get("id"),
        "source_fingerprint": video_data.get("source_fingerprint"),
        "scoring_version": video_data.get("scoring_version"),
        "final_score": video_data.get("final_score"),
        "is_stale": video_data.get("is_stale", False),
    })
    return {
        "resume_source_fingerprint": resume_fingerprint,
        "matching_source_fingerprint": matching_fingerprint,
        "video_source_fingerprint": video_fingerprint,
        "source_fingerprint": _canonical_hash({
            "resume": resume_fingerprint,
            "matching": matching_fingerprint,
            "video": video_fingerprint,
            "top_level_weights": TOP_LEVEL_WEIGHTS,
            "resume_subcomponent_weights": RESUME_SUBCOMPONENT_WEIGHTS,
            "unified_scoring_version": UNIFIED_SCORING_VERSION,
        }),
    }


def calculate_unified_score(
    *,
    ats_score: Any,
    semantic_similarity_score: Any,
    video_analysis_score: Any,
    ats_details: dict | None = None,
    semantic_details: Any = None,
    video_details: dict | None = None,
    unavailable_reasons: dict[str, str] | None = None,
) -> dict:
    """Return two primary components with availability-aware weight renormalization."""
    ats = _validate_score("ATS score", ats_score)
    semantic = _validate_score("Semantic similarity score", semantic_similarity_score)
    video = _validate_score("Video Analysis Score", video_analysis_score)
    reasons = unavailable_reasons or {}

    resume_values = {"ats_score": ats, "semantic_similarity_score": semantic}
    available_resume = [key for key, value in resume_values.items() if value is not None]
    resume_weight_total = sum(RESUME_SUBCOMPONENT_WEIGHTS[key] for key in available_resume)
    resume_score = None
    resume_subcomponents = {}
    if resume_weight_total:
        resume_score = round(sum(
            float(resume_values[key]) * RESUME_SUBCOMPONENT_WEIGHTS[key] / resume_weight_total
            for key in available_resume
        ), 2)
    for key, value in resume_values.items():
        effective = RESUME_SUBCOMPONENT_WEIGHTS[key] / resume_weight_total if value is not None and resume_weight_total else 0.0
        resume_subcomponents[key] = {
            "score": value,
            "configured_weight": RESUME_SUBCOMPONENT_WEIGHTS[key],
            "effective_weight": effective,
            "contribution": round(value * effective, 4) if value is not None else None,
            "available": value is not None,
            "status": "available" if value is not None else "unavailable",
            "unavailable_reason": None if value is not None else reasons.get(key, "The source score is unavailable."),
        }

    primary_values = {"resume_score": resume_score, "video_analysis_score": video}
    available_primary = [key for key, value in primary_values.items() if value is not None]
    primary_weight_total = sum(TOP_LEVEL_WEIGHTS[key] for key in available_primary)
    effective_weights = {
        key: TOP_LEVEL_WEIGHTS[key] / primary_weight_total if value is not None and primary_weight_total else 0.0
        for key, value in primary_values.items()
    }
    contributions = {
        key: round(float(value) * effective_weights[key], 4) if value is not None else None
        for key, value in primary_values.items()
    }
    overall = round(sum(contributions[key] for key in available_primary), 2) if primary_weight_total else None

    resume_partial = resume_score is not None and len(available_resume) < len(resume_values)
    components = {
        "resume_score": {
            "label": "ATS + Semantic Resume Score",
            "score": resume_score,
            "configured_weight": TOP_LEVEL_WEIGHTS["resume_score"],
            "effective_weight": effective_weights["resume_score"],
            "contribution": contributions["resume_score"],
            "available": resume_score is not None,
            "status": "unavailable" if resume_score is None else "partial" if resume_partial else "available",
            "unavailable_reason": None if resume_score is not None else reasons.get("resume_score", "Both ATS and semantic evidence were unavailable."),
            "explanation": "ATS and semantic scores are equally weighted within the resume component; an unavailable subscore is omitted and the available subscore is renormalized.",
            "subcomponents": resume_subcomponents,
            "technical_breakdown": {"ats": ats_details or {}, "semantic": semantic_details or []},
        },
        "video_analysis_score": {
            "label": "Video Analysis Score",
            "score": video,
            "configured_weight": TOP_LEVEL_WEIGHTS["video_analysis_score"],
            "effective_weight": effective_weights["video_analysis_score"],
            "contribution": contributions["video_analysis_score"],
            "available": video is not None,
            "status": "available" if video is not None else "unavailable",
            "unavailable_reason": None if video is not None else reasons.get("video_analysis_score", "A current Phase 6.3 Video Evidence Score is unavailable."),
            "explanation": "Reuses the saved Phase 6.3 evidence-based video score; no additional video-scoring algorithm is applied.",
            "technical_breakdown": video_details or {},
        },
    }
    unavailable_primary = [key for key, value in primary_values.items() if value is None]
    status = "unavailable" if overall is None else "partial" if unavailable_primary or resume_partial else "completed"
    return {
        "overall_score": overall,
        "resume_score": resume_score,
        "video_analysis_score": video,
        "configured_weights": dict(TOP_LEVEL_WEIGHTS),
        "effective_weights": effective_weights,
        "contributions": contributions,
        "components": components,
        "available_components": available_primary,
        "unavailable_components": unavailable_primary,
        "available_component_count": len(available_primary),
        "unavailable_component_count": len(unavailable_primary),
        "analysis_status": status,
        "scoring_version": UNIFIED_SCORING_VERSION,
    }
