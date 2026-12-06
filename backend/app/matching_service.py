"""Orchestrates Phase 4 matching without touching legacy ATS/semantic scores."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from .embedding_engine import MODEL_IDENTIFIER, build_job_embedding_segments, build_resume_embedding_segments, cosine_similarity_score, generate_embedding
from .analysis_versions import matching_version_metadata, source_analyses_are_current
from .skill_matcher import match_skills


def source_fingerprint(resume: Any, job: Any, raw_resume_text: str, title: str, description: str) -> str:
    versions = matching_version_metadata(resume, job)
    resume_payload = {"structured": resume, "text": raw_resume_text or "", "analysis_versions": versions["sources"]["resume"]}
    jd_payload = {"structured": job, "title": title or "", "description": description or "", "analysis_versions": versions["sources"]["job_description"]}
    payload = {
        "resume_source_fingerprint": _json_hash(resume_payload),
        "jd_source_fingerprint": _json_hash(jd_payload),
        "resume": resume_payload,
        "job_description": jd_payload,
        "algorithms": versions["algorithms"],
        "embedding_model_identifier": MODEL_IDENTIFIER,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _json_hash(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":")).encode()).hexdigest()


def matching_artifact_versions(resume: Any, job: Any, raw_resume_text: str, title: str, description: str) -> dict:
    metadata = matching_version_metadata(resume, job)
    metadata["source_fingerprints"] = {
        "resume": _json_hash({"structured": resume, "text": raw_resume_text or ""}),
        "job_description": _json_hash({"structured": job, "title": title or "", "description": description or ""}),
    }
    return metadata


def matching_result_is_stale(record: Any, resume: Any, job: Any, raw_resume_text: str, title: str, description: str) -> bool:
    expected_hash = source_fingerprint(resume, job, raw_resume_text, title, description)
    expected_versions = matching_artifact_versions(resume, job, raw_resume_text, title, description)
    return (
        record.source_hash != expected_hash
        or getattr(record, "version_metadata", {}) != expected_versions
        or not source_analyses_are_current(resume, job)
        or record.model_identifier != MODEL_IDENTIFIER
    )


def analyze_match(*, application_id: int, candidate_id: int, job_id: int, resume: Any, job: Any, raw_resume_text: str, title: str, description: str) -> dict:
    resume_segments = build_resume_embedding_segments(resume)
    job_segments = build_job_embedding_segments(title, description, job)
    resume_vector, resume_warnings = generate_embedding(resume_segments)
    job_vector, job_warnings = generate_embedding(job_segments)
    warnings = list(resume_warnings) + list(job_warnings)
    if resume_vector is None or job_vector is None:
        semantic_score = 0.0
        warnings.append("Semantic similarity could not be calculated because source text is incomplete.")
    else:
        semantic_score, score_warnings = cosine_similarity_score(resume_vector, job_vector)
        warnings.extend(score_warnings)
    skill_results = match_skills(resume, job)
    warnings.extend(skill_results.pop("warnings"))
    warnings.extend(resume.get("extraction_warnings", []) if isinstance(resume, dict) else getattr(resume, "extraction_warnings", []))
    warnings.extend(job.get("extraction_warnings", []) if isinstance(job, dict) else getattr(job, "extraction_warnings", []))
    warnings = list(dict.fromkeys(warnings))
    for key, values in list(skill_results.items()):
        if isinstance(values, list):
            skill_results[key] = [
                value.model_dump(mode="json") if hasattr(value, "model_dump") else value
                for value in values
            ]
    fingerprint = source_fingerprint(resume, job, raw_resume_text, title, description)
    return {
        "application_id": application_id, "candidate_id": candidate_id, "job_id": job_id,
        "semantic_similarity_score": semantic_score, **skill_results, "warnings": warnings,
        "analysis_status": "completed" if resume_vector is not None and job_vector is not None else "partial",
        "model_identifier": MODEL_IDENTIFIER, "source_hash": fingerprint,
        "version_metadata": matching_artifact_versions(resume, job, raw_resume_text, title, description),
        "analyzed_at": datetime.now(timezone.utc),
    }
