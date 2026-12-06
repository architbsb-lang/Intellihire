"""Embedding preparation and numeric-safe semantic similarity for Phase 4."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .model_registry import get_sentence_transformer

MODEL_IDENTIFIER = "all-MiniLM-L6-v2"
EXPECTED_DIMENSIONS = 384


class EmbeddingError(ValueError):
    pass


def _dict(value: Any) -> dict:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if hasattr(value, "dict"):
        return value.dict(exclude_none=True)
    return value if isinstance(value, dict) else {}


def normalize_text(text: Any) -> str:
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", " ", text)
    text = re.sub(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _evidence_text(value: Any) -> str:
    if isinstance(value, str):
        return normalize_text(value)
    if isinstance(value, dict):
        if value.get("text") or value.get("name"):
            return normalize_text(value.get("text") or value.get("name"))
        evidence = value.get("evidence")
        evidence_text = _evidence_text(evidence) if evidence else ""
        minimum, maximum = value.get("minimum_years"), value.get("maximum_years")
        years = f"{minimum} years minimum" if minimum is not None else ""
        if maximum is not None:
            years = f"{years}, {maximum} years maximum" if years else f"up to {maximum} years"
        return normalize_text("; ".join(part for part in (years, evidence_text) if part))
    return ""


def build_resume_embedding_segments(structured: Any) -> list[str]:
    data = _dict(structured)
    segments: list[str] = []
    summary = _evidence_text(data.get("professional_summary"))
    if summary:
        segments.append("Professional summary: " + summary)
    for category, skills in (data.get("technical_skills") or {}).items():
        names = [_evidence_text(item) for item in (skills or [])]
        names = [name for name in names if name]
        if names:
            segments.append(f"{category}: " + ", ".join(dict.fromkeys(names)))
    for item in data.get("work_experience") or []:
        item = _dict(item)
        parts = [_evidence_text(item.get("job_title")), *_map_evidence(item.get("responsibilities")), *_map_evidence(item.get("technologies"))]
        parts = [p for p in parts if p]
        if parts:
            segments.append("Work experience: " + " — ".join(dict.fromkeys(parts)))
    for item in data.get("projects") or []:
        item = _dict(item)
        parts = [_evidence_text(item.get("title")), _evidence_text(item.get("description")), *_map_evidence(item.get("technologies")), *_map_evidence(item.get("relevant_skills"))]
        parts = [p for p in parts if p]
        if parts:
            segments.append("Project: " + " — ".join(dict.fromkeys(parts)))
    for item in data.get("education") or []:
        item = _dict(item)
        parts = [_evidence_text(item.get("degree")), _evidence_text(item.get("specialization"))]
        parts = [p for p in parts if p]
        if parts:
            segments.append("Education: " + " — ".join(dict.fromkeys(parts)))
    certs = [_evidence_text(item) for item in data.get("certifications") or []]
    if any(certs):
        segments.append("Certifications: " + ", ".join(dict.fromkeys(x for x in certs if x)))
    return _dedupe(segments)


def _map_evidence(values: Any) -> list[str]:
    result = []
    for value in values or []:
        text = _evidence_text(value)
        if text:
            result.append(text)
    return result


def _dedupe(values: list[str]) -> list[str]:
    seen, output = set(), []
    for value in values:
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            output.append(value)
    return output


def build_job_embedding_segments(title: str | None, description: str | None, structured: Any) -> list[str]:
    data = _dict(structured)
    raw = normalize_text(description)
    output = []
    if title and normalize_text(title):
        output.append("Job title: " + normalize_text(title))
    if raw:
        output.append("Job description: " + raw)
    candidates: list[tuple[str, list[str]]] = [
        ("Summary", [_evidence_text(data.get("summary"))]),
        ("Responsibilities", _map_evidence(data.get("responsibilities"))),
        ("Required skills", _map_evidence(data.get("required_skills"))),
        ("Preferred skills", _map_evidence(data.get("preferred_skills"))),
        ("Experience requirements", [_evidence_text(data.get("minimum_experience")), _evidence_text(data.get("preferred_experience"))]),
        ("Education requirements", _map_evidence(data.get("education_requirements"))),
        ("Certifications", _map_evidence(data.get("certifications"))),
        ("Domain knowledge", _map_evidence(data.get("domain_knowledge"))),
    ]
    raw_folded = raw.casefold()
    for label, values in candidates:
        unique = [v for v in _dedupe(values) if v.casefold() not in raw_folded]
        if unique:
            output.append(label + ": " + "; ".join(unique))
    return _dedupe(output)


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise EmbeddingError("Embedding is a zero or invalid vector.")
    return vector / norm


def generate_embedding(segments: list[str]) -> tuple[list[float] | None, list[str]]:
    cleaned = _dedupe([normalize_text(s) for s in segments if normalize_text(s)])
    if not cleaned:
        return None, ["No relevant text was available to generate an embedding."]
    warnings: list[str] = []
    chunks: list[str] = []
    for section in cleaned:
        if len(section) <= 1000:
            chunks.append(section)
        else:
            chunks.extend(section[i:i + 1000] for i in range(0, len(section), 1000))
    if len(chunks) > 96:
        chunks = chunks[:96]
        warnings.append("Long document was truncated for embedding generation.")
    model = get_sentence_transformer()
    encoded = np.asarray(model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)
    if encoded.ndim != 2 or encoded.shape[1] != EXPECTED_DIMENSIONS or not np.isfinite(encoded).all():
        raise EmbeddingError("The embedding model returned an invalid vector shape or value.")
    # Aggregate chunks by source section, then sections evenly, preventing one long section dominating.
    section_vectors = []
    index = 0
    for section in cleaned:
        count = max(1, (len(section) + 999) // 1000)
        count = min(count, len(chunks) - index)
        if count > 0:
            section_vectors.append(_unit(encoded[index:index + count].mean(axis=0)))
            index += count
        if index >= len(chunks):
            break
    vector = _unit(np.mean(section_vectors, axis=0))
    return vector.astype(float).tolist(), warnings


def cosine_similarity_score(left: Any, right: Any) -> tuple[float, list[str]]:
    warnings: list[str] = []
    try:
        a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    except (TypeError, ValueError):
        raise EmbeddingError("Embeddings must contain numeric values.")
    if a.ndim != 1 or b.ndim != 1 or a.size == 0 or b.size == 0:
        raise EmbeddingError("Embeddings must be non-empty vectors.")
    if a.shape != b.shape or a.size != EXPECTED_DIMENSIONS:
        raise EmbeddingError("Embedding dimensions do not match the configured model.")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise EmbeddingError("Embeddings contain invalid numeric values.")
    if np.linalg.norm(a) <= 1e-12 or np.linalg.norm(b) <= 1e-12:
        return 0.0, ["A zero vector was encountered; semantic similarity is unavailable."]
    cosine = float(cosine_similarity(a.reshape(1, -1), b.reshape(1, -1))[0, 0])
    # Similarity is cosine scaled to a bounded 0–100 display score, not a probability.
    return round(min(100.0, max(0.0, cosine * 100.0)), 2), warnings
