"""Central configuration for candidate scores and their versioned weights."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from .analysis_versions import CANDIDATE_SCORING_VERSION

# Phase 5.1 changes how relevant keywords and JD requirement confidence are
# evaluated. Versioned rows preserve the historical Phase 5.0 result.
SCORING_VERSION = CANDIDATE_SCORING_VERSION
DEFAULT_OVERALL_WEIGHTS = {
    "ats_score": 0.30,
    "semantic_similarity": 0.30,
    "mandatory_skill_coverage": 0.25,
    "preferred_skill_coverage": 0.10,
    "experience_relevance": 0.05,
}
DEFAULT_ATS_WEIGHTS = {
    "mandatory_skill_evidence": 0.40,
    "relevant_keywords": 0.20,
    "experience_project_relevance": 0.20,
    "resume_structure": 0.10,
    "education_certification": 0.10,
}
DEFAULT_GENERIC_KEYWORD_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "analysis", "application", "work", "development", "experience", "responsibilities", "responsibility",
    "project", "projects", "skills", "skill", "candidate", "job", "role", "team", "teams", "ability",
    "required", "preferred", "qualification", "qualifications", "knowledge", "strong", "good", "proficient",
    "using", "use", "build", "built", "develop", "developed", "maintain", "maintaining", "support", "etc",
})


@dataclass(frozen=True)
class ScoringConfiguration:
    scoring_version: str
    overall_weights: dict[str, float]
    ats_weights: dict[str, float]
    experience_source_weights: dict[str, float] = field(default_factory=lambda: {"employment": 1.0, "internship": 0.65, "unknown": 0.55, "project": 0.4})
    experience_relevance_weight: float = 0.75
    experience_duration_weight: float = 0.25
    generic_keyword_stopwords: frozenset[str] = field(default_factory=lambda: DEFAULT_GENERIC_KEYWORD_STOPWORDS)


def _validated_weights(defaults: dict[str, float], env_name: str) -> dict[str, float]:
    raw = os.getenv(env_name)
    if not raw:
        return dict(defaults)
    try:
        values = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{env_name} must be a JSON object of component weights.") from exc
    if not isinstance(values, dict) or set(values) != set(defaults):
        raise ValueError(f"{env_name} must contain exactly these keys: {', '.join(defaults)}.")
    result = {}
    for key, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Weight {key!r} in {env_name} must be a finite non-negative number.")
        result[key] = float(value)
    if not any(result.values()):
        raise ValueError(f"At least one weight in {env_name} must be positive.")
    return result


def get_scoring_configuration() -> ScoringConfiguration:
    version = os.getenv("INTELLIHIRE_SCORING_VERSION", SCORING_VERSION).strip()
    if not version or len(version) > 32:
        raise ValueError("INTELLIHIRE_SCORING_VERSION must be a non-empty value of at most 32 characters.")
    raw_stopwords = os.getenv("INTELLIHIRE_SCORING_STOPWORDS")
    stopwords = DEFAULT_GENERIC_KEYWORD_STOPWORDS
    if raw_stopwords:
        try:
            parsed_stopwords = json.loads(raw_stopwords)
        except json.JSONDecodeError as exc:
            raise ValueError("INTELLIHIRE_SCORING_STOPWORDS must be a JSON list of generic terms.") from exc
        if not isinstance(parsed_stopwords, list) or any(not isinstance(term, str) or not term.strip() for term in parsed_stopwords):
            raise ValueError("INTELLIHIRE_SCORING_STOPWORDS must be a JSON list of non-empty strings.")
        stopwords = frozenset(term.strip().casefold() for term in parsed_stopwords)
    return ScoringConfiguration(
        scoring_version=version,
        overall_weights=_validated_weights(DEFAULT_OVERALL_WEIGHTS, "INTELLIHIRE_SCORE_WEIGHTS"),
        ats_weights=_validated_weights(DEFAULT_ATS_WEIGHTS, "INTELLIHIRE_ATS_WEIGHTS"),
        generic_keyword_stopwords=stopwords,
    )
