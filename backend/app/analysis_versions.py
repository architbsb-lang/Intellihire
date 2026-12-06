"""Version identifiers for persisted analysis and matching artifacts."""

import hashlib
import json

RESUME_ANALYZER_VERSION = "1.1"
JD_ANALYZER_VERSION = "1.2"
SKILL_CATALOG_VERSION = "1.2"
SKILL_MATCHING_VERSION = "1.1"
SEMANTIC_MATCHING_VERSION = "1.0"
MATCHING_ALGORITHM_VERSION = "1.1"
ATS_SCORING_VERSION = "1.1"
CANDIDATE_SCORING_VERSION = "1.2"
VIDEO_INTELLIGENCE_VERSION = "1.0"
VIDEO_EVIDENCE_SCORING_VERSION = "1.0"
UNIFIED_SCORING_VERSION = "1.0"


def resume_analysis_source_fingerprint(text: str) -> str:
    return hashlib.sha256((text or "").encode()).hexdigest()


def jd_analysis_source_fingerprint(title: str, description: str) -> str:
    payload = {"title": title or "", "description": description or ""}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _analysis_versions(value) -> dict:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json", exclude_none=True)
    elif hasattr(value, "dict"):
        value = value.dict(exclude_none=True)
    return value.get("analysis_versions", {}) if isinstance(value, dict) else {}


def resume_source_versions(resume) -> dict[str, str]:
    stored = _analysis_versions(resume)
    return {"resume_analyzer": stored.get("resume_analyzer", "legacy"), "skill_catalog": stored.get("skill_catalog", "legacy")}


def jd_source_versions(job) -> dict[str, str]:
    stored = _analysis_versions(job)
    return {"jd_analyzer": stored.get("jd_analyzer", "legacy"), "skill_catalog": stored.get("skill_catalog", "legacy")}


def matching_version_metadata(resume, job) -> dict:
    return {
        "sources": {"resume": resume_source_versions(resume), "job_description": jd_source_versions(job)},
        "algorithms": {
            "resume_analyzer": RESUME_ANALYZER_VERSION,
            "jd_analyzer": JD_ANALYZER_VERSION,
            "skill_matching": SKILL_MATCHING_VERSION,
            "semantic_matching": SEMANTIC_MATCHING_VERSION,
            "matching": MATCHING_ALGORITHM_VERSION,
            "embedding_model": "all-MiniLM-L6-v2",
            "skill_catalog": SKILL_CATALOG_VERSION,
        },
    }


def scoring_version_metadata(resume, job) -> dict:
    result = matching_version_metadata(resume, job)
    result["algorithms"] = {**result["algorithms"], "ats_scoring": ATS_SCORING_VERSION, "candidate_scoring": CANDIDATE_SCORING_VERSION}
    return result


def source_analyses_are_current(resume, job) -> bool:
    return (
        resume_source_versions(resume) == {"resume_analyzer": RESUME_ANALYZER_VERSION, "skill_catalog": SKILL_CATALOG_VERSION}
        and jd_source_versions(job) == {"jd_analyzer": JD_ANALYZER_VERSION, "skill_catalog": SKILL_CATALOG_VERSION}
    )
