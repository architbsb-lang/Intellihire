"""Deterministic evidence score built only from saved Phase 6.2 analysis."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from .analysis_versions import VIDEO_EVIDENCE_SCORING_VERSION
from .skill_extraction import find_skills
from .skill_matcher import canonical
from .video_scoring_config import DEFAULT_VIDEO_EVIDENCE_WEIGHTS, get_video_evidence_weights


DISCLAIMER = (
    "This score measures job-relevant evidence communicated in the video transcript only. "
    "It does not measure candidate ability, personality, communication quality, or hiring suitability. "
    "Transcript claims are not independently verified; recruiters must verify evidence and make all hiring decisions."
)

_TOKEN = re.compile(r"[a-z0-9+#.]{3,}", re.I)
_STOP = {
    "the", "and", "with", "for", "from", "that", "this", "was", "were", "have", "has", "had", "into", "their", "they", "them", "using", "used", "working", "worked", "role", "responsible", "responsibilities", "experience", "project", "projects", "build", "built", "develop", "developed", "create", "created", "make", "made", "help", "helped", "team", "system", "systems", "solution", "solutions", "application", "applications", "work", "able", "ability", "knowledge", "skills", "skill", "candidate", "job", "company", "include", "including", "such", "also", "more", "some", "when", "where", "what", "which", "will", "would", "should", "must", "can", "could", "you", "your", "our", "their", "about", "through", "across", "within", "other", "ensure", "support", "supports", "supporting", "maintain", "maintaining", "improve", "improving", "perform", "performing", "provide", "providing", "manage", "managing", "deliver", "delivering", "design", "designing", "implement", "implementing", "analyze", "analyzing", "analysis", "data", "various", "multiple", "strong", "good", "able", "including", "etc",
}
_CLAIM = re.compile(r"\b(i (?:have|had|used|know|worked|built|developed|am proficient|am experienced|can use)|my experience with|proficient in|experienced in)\b", re.I)


class VideoEvidenceScoringInputError(ValueError):
    pass


def _dict(value: Any) -> dict:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json", exclude_none=True)
    elif hasattr(value, "dict"):
        value = value.dict(exclude_none=True)
    return value if isinstance(value, dict) else {}


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode()


def _hash(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _source_fields(data: dict, keys: tuple[str, ...]) -> dict:
    return {key: data.get(key) for key in keys if key in data}


def video_evidence_fingerprints(video: Any, intelligence_record: Any, resume_analysis: Any, job_analysis: Any, weights: dict[str, float] | None = None) -> dict[str, str]:
    """Fingerprint every actual input plus versions and configuration."""
    resume, job = _dict(resume_analysis), _dict(job_analysis)
    transcript = {
        "video_id": getattr(video, "id", None),
        "is_active": bool(getattr(video, "is_active", False)),
        "text": getattr(video, "transcript_text", None) or "",
        "segments": getattr(video, "transcript_segments", None) or [],
        "transcription_model": getattr(video, "transcription_model", None),
    }
    resume_source = {
        "source_fingerprint": resume.get("analysis_source_fingerprint"),
        "versions": resume.get("analysis_versions") or {},
        "analysis": _source_fields(resume, (
            "professional_summary", "technical_skills", "work_experience", "projects", "education",
            "certifications", "achievements", "publications", "extraction_warnings",
        )),
    }
    job_source = {
        "source_fingerprint": job.get("analysis_source_fingerprint"),
        "versions": job.get("analysis_versions") or {},
        "analysis": _source_fields(job, (
            "job_title", "summary", "required_skills", "preferred_skills", "mentioned_skills",
            "responsibilities", "domain_knowledge", "minimum_experience", "preferred_experience",
            "education_requirements", "certifications", "extraction_warnings",
        )),
    }
    intelligence = {
        "id": getattr(intelligence_record, "id", None),
        "source_fingerprint": getattr(intelligence_record, "source_fingerprint", None),
        "analyzer_version": getattr(intelligence_record, "analyzer_version", None),
        "skill_catalog_version": getattr(intelligence_record, "skill_catalog_version", None),
        "version_metadata": getattr(intelligence_record, "version_metadata", None) or {},
    }
    effective_weights = weights or get_video_evidence_weights()
    return {
        "transcript_fingerprint": _hash(transcript),
        "resume_analysis_fingerprint": _hash(resume_source),
        "jd_analysis_fingerprint": _hash(job_source),
        "source_fingerprint": _hash({
            "transcript": transcript,
            "video_intelligence": intelligence,
            "resume": resume_source,
            "job": job_source,
            "weights": effective_weights,
            "scoring_version": VIDEO_EVIDENCE_SCORING_VERSION,
        }),
    }


def video_evidence_score_is_stale(record: Any, video: Any | None, intelligence_record: Any | None, resume_analysis: Any | None, job_analysis: Any | None, weights: dict[str, float] | None = None) -> bool:
    if video is None or intelligence_record is None or resume_analysis is None or job_analysis is None:
        return True
    if not getattr(video, "is_active", False) or record.video_id != getattr(video, "id", None):
        return True
    if record.video_intelligence_analysis_id != getattr(intelligence_record, "id", None):
        return True
    try:
        current = video_evidence_fingerprints(video, intelligence_record, resume_analysis, job_analysis, weights)
    except (TypeError, ValueError):
        return True
    return (
        record.scoring_version != VIDEO_EVIDENCE_SCORING_VERSION
        or record.source_fingerprint != current["source_fingerprint"]
        or record.transcript_fingerprint != current["transcript_fingerprint"]
        or record.resume_analysis_fingerprint != current["resume_analysis_fingerprint"]
        or record.jd_analysis_fingerprint != current["jd_analysis_fingerprint"]
    )


def _normalize_excerpt(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").casefold()).strip()


def _reference_key(reference: dict) -> tuple[str, float | None, float | None]:
    start, end = reference.get("start_seconds"), reference.get("end_seconds")
    return (
        _normalize_excerpt(str(reference.get("excerpt") or "")),
        round(float(start), 3) if start is not None else None,
        round(float(end), 3) if end is not None else None,
    )


def _refs(items: Any) -> list[dict]:
    result = []
    for raw in items or []:
        item = _dict(raw)
        excerpt = str(item.get("excerpt") or "").strip()
        if excerpt:
            result.append({
                "excerpt": excerpt,
                "start_seconds": item.get("start_seconds"),
                "end_seconds": item.get("end_seconds"),
            })
    return result


def _tokens(value: str) -> set[str]:
    return {token.casefold() for token in _TOKEN.findall(value or "") if token.casefold() not in _STOP}


def _overlap(left: str, right: str) -> float:
    a, b = _tokens(left), _tokens(right)
    return len(a & b) / len(b) if b else 0.0


def _item_refs(item: dict) -> list[dict]:
    return _refs(item.get("evidence"))


def _all_skill_items(analysis: dict) -> dict[str, dict]:
    result = {}
    for key in ("skills_explicitly_mentioned", "technologies_and_tools"):
        for item in analysis.get(key) or []:
            data = _dict(item)
            name = str(data.get("canonical_skill_name") or data.get("information") or "").strip()
            if name:
                result[canonical(name).casefold()] = data
    return result


def _example_reference_keys(analysis: dict) -> set[tuple[str, float | None, float | None]]:
    keys = set()
    for section in (
        "relevant_work_experience", "internship_experience", "projects_discussed", "responsibilities",
        "problem_solving_examples", "achievements_and_outcomes", "technical_project_details_communicated",
    ):
        for item in analysis.get(section) or []:
            keys.update(_reference_key(reference) for reference in _item_refs(_dict(item)))
    return keys


def _classify_skill_evidence(reference: dict, example_keys: set, skill_item: dict | None) -> tuple[str, float, float]:
    key = _reference_key(reference)
    if key in example_keys:
        return "explicitly_demonstrated_through_example", 0.95, 100.0
    excerpt = reference["excerpt"]
    if _CLAIM.search(excerpt) or (skill_item and skill_item.get("evidence_classification") == "explicit_transcript_statement"):
        return "explicitly_claimed_by_candidate", 0.82, 60.0
    return "mentioned_without_supporting_detail", float((skill_item or {}).get("extraction_certainty", 0.75)), 30.0


def _evidence_row(*, information: str, category: str, reference: dict | None, requirement: str | None, status: str, explanation: str, classification: str, confidence: float) -> dict:
    return {
        "information": information,
        "category": category,
        "related_requirement": requirement,
        "evidence_status": status,
        "excerpt": reference.get("excerpt") if reference else None,
        "start_seconds": reference.get("start_seconds") if reference else None,
        "end_seconds": reference.get("end_seconds") if reference else None,
        "explanation": explanation,
        "evidence_classification": classification,
        "confidence": round(min(1.0, max(0.0, float(confidence))), 3),
    }


def _unique_rows(rows: list[dict]) -> list[dict]:
    seen = set()
    result = []
    for row in rows:
        reference = (row.get("excerpt") or "", row.get("start_seconds"), row.get("end_seconds"))
        key = (row.get("category"), row.get("information"), row.get("related_requirement"), reference)
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result


def _component(score: float | None, weight: float, evidence: list[dict], explanation: str, unavailable_reason: str | None = None) -> dict:
    return {
        "score": round(min(100.0, max(0.0, score)), 2) if score is not None else None,
        "configured_weight": weight,
        "effective_weight": 0.0,
        "contribution": 0.0 if score is not None else None,
        "available": score is not None,
        "evidence": _unique_rows(evidence),
        "explanation": explanation,
        "unavailable_reason": unavailable_reason,
    }


def _requirements(analysis: dict) -> list[dict]:
    relevance = analysis.get("job_relevance") or {}
    result = []
    for key, kind in (("mandatory_requirements", "mandatory"), ("preferred_requirements", "preferred")):
        coverage = relevance.get(key) or {}
        for item in coverage.get("items") or []:
            name = str(item.get("requirement_name") or "").strip()
            if name:
                result.append({**item, "requirement_name": canonical(name), "requirement_type": kind})
    return result


def _skill_component(analysis: dict, weights: dict[str, float], warnings: list[str]) -> tuple[dict, list[dict], list[str]]:
    requirements = _requirements(analysis)
    if not requirements:
        return _component(None, weights["required_skill_evidence"], [], "The video skill evidence component is unavailable because the JD has no explicitly classified mandatory or preferred skills.", "No explicit mandatory or preferred skills were classified in the JD."), [], []
    skill_items = _all_skill_items(analysis)
    examples = _example_reference_keys(analysis)
    rows, unaddressed, assessments = [], [], []
    for requirement in requirements:
        name = requirement["requirement_name"]
        kind = requirement["requirement_type"]
        key = canonical(name).casefold()
        skill_item = skill_items.get(key)
        references = _refs(requirement.get("evidence"))
        if not references and skill_item:
            references = _item_refs(skill_item)
        if not requirement.get("supporting_evidence_found") or not references:
            unaddressed.append({"requirement_name": name, "requirement_type": kind, "status": "not_addressed", "explanation": "No supporting transcript evidence was found. This does not establish that the candidate lacks the skill."})
            rows.append(_evidence_row(information=name, category="required_skill_evidence", reference=None, requirement=name, status="not_addressed", explanation="No supporting transcript evidence was found; absence from this introduction is not evidence that the candidate lacks the skill.", classification="not_addressed_in_transcript", confidence=1.0))
            assessments.append((0.0, 1.0 if kind == "mandatory" else 0.5))
            continue
        references = list({ _reference_key(reference): reference for reference in references }.values())
        best_quality = 0.0
        for reference in references:
            classification, confidence, quality = _classify_skill_evidence(reference, examples, skill_item)
            best_quality = max(best_quality, quality)
            rows.append(_evidence_row(
                information=name,
                category="required_skill_evidence" if kind == "mandatory" else "preferred_skill_evidence",
                reference=reference,
                requirement=name,
                status=classification,
                explanation=(
                    "A specific transcript example communicates this skill; the claim remains unverified."
                    if quality == 100 else
                    "The candidate explicitly claims or describes using this skill; this is not independently verified."
                    if quality == 60 else
                    "The skill is mentioned without supporting detail and is not treated as demonstrated proficiency."
                ),
                classification=classification,
                confidence=confidence,
            ))
        assessments.append((best_quality, 1.0 if kind == "mandatory" else 0.5))
    denom = sum(weight for _, weight in assessments)
    score = sum(value * weight for value, weight in assessments) / denom if denom else None
    if unaddressed:
        warnings.append("Unaddressed video requirements describe what was not discussed in the introduction; they do not establish that the candidate lacks those skills.")
    return _component(score, weights["required_skill_evidence"], rows, "Explicit mandatory and preferred requirements are scored by transcript evidence level: specific example 100, explicit claim 60, mention without detail 30, and not addressed 0. Mandatory items carry twice the within-component weight of preferred items. This is video evidence coverage, not a proficiency judgment."), unaddressed, []


def _example_quality(item: dict, analysis: dict, category: str) -> tuple[float, float]:
    refs = _item_refs(item)
    if not refs:
        return 0.0, float(item.get("extraction_certainty", 0.5))
    related_keys = set()
    for section in ("skills_explicitly_mentioned", "technologies_and_tools"):
        for skill in analysis.get(section) or []:
            skill_data = _dict(skill)
            if any(_reference_key(ref) in {_reference_key(existing) for existing in refs} for ref in _item_refs(skill_data)):
                related_keys.add(canonical(str(skill_data.get("canonical_skill_name") or skill_data.get("information") or "")).casefold())
    score = 50.0
    if related_keys:
        score += 20.0
    if category == "project":
        score += 10.0
    if item.get("kind") in {"problem_solving_example_claim", "achievement_or_outcome_claim"}:
        score += 20.0
    elif item.get("kind") == "technical_project_or_work_detail":
        score += 15.0
    return min(100.0, score), float(item.get("extraction_certainty", 0.75))


def _project_work_component(analysis: dict, weights: dict[str, float]) -> dict:
    relevance = analysis.get("job_relevance") or {}
    items = []
    for key, category in (("relevant_experience", "experience"), ("relevant_projects", "project")):
        for raw in relevance.get(key) or []:
            item = _dict(raw)
            for reference in _item_refs(item):
                quality, confidence = _example_quality(item, analysis, category)
                information = item.get("information") or reference["excerpt"]
                items.append((quality, _evidence_row(
                    information=str(information), category=category, reference=reference, requirement=None,
                    status="experience_example" if category == "experience" else "project_example",
                    explanation=("Phase 6.2 mapped this transcript claim to job-relevant skills. It is supporting evidence only; projects are not treated as employment." if category == "project" else "Phase 6.2 mapped this transcript claim to job-relevant skills. This claim is not independently verified."),
                    classification=str(item.get("evidence_classification") or "explicit_transcript_claim"), confidence=confidence,
                )))
    unique = {}
    for quality, row in items:
        key = (_normalize_excerpt(row.get("excerpt") or ""), row.get("start_seconds"), row.get("end_seconds"))
        if key not in unique or quality > unique[key][0]:
            unique[key] = quality, row
    evidence = [row for _, row in unique.values()]
    score = sum(quality for quality, _ in unique.values()) / len(unique) if unique else None
    reason = "Phase 6.2 found no transcript work, internship, or project example mapped to job-relevant skills." if not unique else None
    return _component(score, weights["project_work_experience"], evidence, "Uses only Phase 6.2 relevant experience/project claims. Project examples remain a separate source type and are never counted as employment.", reason)


def _job_responsibilities(job: dict) -> list[dict]:
    result, seen = [], set()
    for raw in job.get("responsibilities") or []:
        item = _dict(raw)
        text = str(item.get("text") or "").strip()
        if text and _normalize_excerpt(text) not in seen:
            seen.add(_normalize_excerpt(text))
            result.append({"text": text})
    return result


def _responsibility_component(analysis: dict, job: dict, weights: dict[str, float]) -> dict:
    targets = _job_responsibilities(job)
    transcript_responsibilities = []
    for item in analysis.get("responsibilities") or []:
        data = _dict(item)
        for reference in _item_refs(data):
            transcript_responsibilities.append((data, reference))
    if not targets:
        return _component(None, weights["responsibility_alignment"], [], "Responsibility alignment is unavailable because the structured JD contains no responsibility statements.", "No structured JD responsibilities were available.")
    if not transcript_responsibilities:
        return _component(None, weights["responsibility_alignment"], [], "Responsibility alignment is unavailable because the transcript contains no extracted responsibility claim.", "No responsibility claim was extracted from the transcript.")
    rows, values = [], []
    for target in targets:
        best = None
        best_similarity = 0.0
        for item, reference in transcript_responsibilities:
            similarity = _overlap(reference["excerpt"], target["text"])
            if similarity > best_similarity:
                best, best_similarity = (item, reference), similarity
        if best is None or best_similarity <= 0:
            values.append(0.0)
            rows.append(_evidence_row(information=target["text"], category="job_responsibility", reference=None, requirement=target["text"], status="not_addressed", explanation="No related responsibility statement was identified in this introduction; this does not establish that the candidate lacks this experience.", classification="not_addressed_in_transcript", confidence=1.0))
            continue
        item, reference = best
        score = min(100.0, round(best_similarity * 100, 2))
        values.append(score)
        rows.append(_evidence_row(information=target["text"], category="job_responsibility", reference=reference, requirement=target["text"], status="related_transcript_claim", explanation="A transcript responsibility claim shares job-relevant terms with this JD responsibility; this lexical comparison is a review aid, not proof of performance.", classification=str(item.get("evidence_classification") or "explicit_transcript_claim"), confidence=float(item.get("extraction_certainty", 0.7))))
    return _component(sum(values) / len(values), weights["responsibility_alignment"], rows, "Compares extracted transcript responsibility claims with structured JD responsibilities using normalized meaningful-term overlap. Unaddressed statements are shown explicitly and do not establish lack of experience.")


def _jd_mentioned_skills(job: dict) -> list[str]:
    required = {canonical(str(_dict(item).get("name") or "")).casefold() for key in ("required_skills", "preferred_skills") for item in job.get(key) or []}
    names = set()
    for item in job.get("mentioned_skills") or []:
        data = _dict(item)
        name = str(data.get("name") or "").strip()
        if name and canonical(name).casefold() not in required:
            names.add(canonical(name))
    for item in (job.get("responsibilities") or []) + (job.get("domain_knowledge") or []):
        text = str(_dict(item).get("text") or "")
        for skill in find_skills(text, source_section="job_description"):
            if canonical(skill.name).casefold() not in required:
                names.add(canonical(skill.name))
    return sorted(names, key=str.casefold)


def _technical_domain_component(analysis: dict, job: dict, weights: dict[str, float]) -> dict:
    targets = _jd_mentioned_skills(job)
    domain_targets = [str(_dict(item).get("text") or "").strip() for item in job.get("domain_knowledge") or []]
    domain_targets = list(dict.fromkeys(text for text in domain_targets if text))
    transcript_skills = {}
    relevance = analysis.get("job_relevance") or {}
    for raw in relevance.get("additional_relevant_skills") or []:
        item = _dict(raw)
        name = str(item.get("canonical_skill_name") or item.get("information") or "").strip()
        if name:
            transcript_skills[canonical(name).casefold()] = item
    mentioned = relevance.get("mentioned_requirements") or []
    for raw in mentioned:
        item = _dict(raw)
        name = str(item.get("requirement_name") or "").strip()
        if name and item.get("supporting_evidence_found"):
            transcript_skills[canonical(name).casefold()] = {
                "information": canonical(name), "canonical_skill_name": canonical(name), "evidence": item.get("evidence") or [],
                "extraction_certainty": 0.8, "kind": "skill_mention",
            }
    domain_evidence = []
    for raw in analysis.get("domain_knowledge") or []:
        item = _dict(raw)
        for reference in _item_refs(item):
            domain_evidence.append((item, reference))
    criteria = [("other_skill", name) for name in targets]
    criteria.extend(("domain_knowledge", text) for text in domain_targets)
    if not criteria:
        return _component(None, weights["technical_domain_knowledge"], [], "Technical/domain knowledge is unavailable because the structured JD has no classified other-skill or domain targets.", "No JD other-skill or domain targets were available.")
    rows, values = [], []
    for category, name in criteria:
        if category == "other_skill":
            item = transcript_skills.get(canonical(name).casefold())
            references = _item_refs(item or {})
            reference = references[0] if references else None
            supported = reference is not None
            score = 70.0 if supported else 0.0
            rows.append(_evidence_row(information=name, category=category, reference=reference, requirement=name, status="mentioned_without_supporting_detail" if supported else "not_addressed", explanation="This JD skill was classified as an other mention, not as mandatory or preferred. A mention is not proof of proficiency." if supported else "No transcript evidence for this other JD skill was found; this does not establish that the candidate lacks it.", classification="explicit_transcript_mention" if supported else "not_addressed_in_transcript", confidence=float((item or {}).get("extraction_certainty", 0.8)) if supported else 1.0))
        else:
            best, similarity = None, 0.0
            for item, ref in domain_evidence:
                current = _overlap(ref["excerpt"], name)
                if current > similarity:
                    best, similarity = (item, ref), current
            reference = best[1] if best and similarity > 0 else None
            supported = reference is not None
            score = min(100.0, round(similarity * 100, 2)) if supported else 0.0
            rows.append(_evidence_row(information=name, category=category, reference=reference, requirement=name, status="related_domain_mention" if supported else "not_addressed", explanation="The transcript domain mention overlaps the structured JD domain requirement; the claim is not independently verified." if supported else "No related domain statement was identified in this introduction; this does not establish lack of domain knowledge.", classification="explicit_transcript_statement" if supported else "not_addressed_in_transcript", confidence=float(best[0].get("extraction_certainty", 0.7)) if best else 1.0))
        values.append(score)
    return _component(sum(values) / len(values), weights["technical_domain_knowledge"], rows, "Uses Phase 6.2 mapped JD mentions and domain evidence. Mandatory/preferred skills are excluded here to avoid double counting.")


def _specific_examples_component(analysis: dict, job: dict, weights: dict[str, float]) -> dict:
    sources = (
        ("problem_solving_examples", "problem_solving_example"),
        ("achievements_and_outcomes", "achievement_claim"),
        ("technical_project_details_communicated", "technical_detail"),
    )
    relevant_terms = set()
    for requirement in _requirements(analysis):
        relevant_terms.update(_tokens(requirement["requirement_name"]))
    for item in job.get("responsibilities") or []:
        relevant_terms.update(_tokens(str(_dict(item).get("text") or "")))
    for item in job.get("domain_knowledge") or []:
        relevant_terms.update(_tokens(str(_dict(item).get("text") or "")))
    by_excerpt = {}
    for section, category in sources:
        for raw in analysis.get(section) or []:
            item = _dict(raw)
            for reference in _item_refs(item):
                key = _reference_key(reference)
                if not (_tokens(reference["excerpt"]) & relevant_terms):
                    continue
                by_excerpt.setdefault(key, {"item": item, "reference": reference, "categories": set()})["categories"].add(category)
    rows, values = [], []
    for entry in by_excerpt.values():
        reference, item = entry["reference"], entry["item"]
        terms = _tokens(reference["excerpt"])
        overlap = len(terms & relevant_terms)
        quality = min(100.0, 55.0 + min(25.0, overlap * 5.0) + (20.0 if entry["categories"] & {"problem_solving_example", "achievement_claim"} else 0.0))
        values.append(quality)
        rows.append(_evidence_row(information=reference["excerpt"], category=", ".join(sorted(entry["categories"])), reference=reference, requirement=None, status="specific_transcript_example", explanation="This is a transcript example or reported outcome that can support follow-up; it remains a candidate claim and has not been verified.", classification=str(item.get("evidence_classification") or "explicit_example_claim"), confidence=float(item.get("extraction_certainty", 0.7))))
    if not values:
        return _component(None, weights["specific_examples"], [], "Specific-example evidence is unavailable because Phase 6.2 extracted no problem-solving, achievement, or technical-detail example.", "No specific example was extracted from the transcript.")
    score = sum(values) / len(values)
    return _component(score, weights["specific_examples"], rows, "Uses unique Phase 6.2 problem-solving, achievement, and technical-detail excerpts. Duplicate excerpts are counted once; reported outcomes remain unverified claims.")


def score_video_evidence(video: Any, intelligence_record: Any, resume_analysis: Any, job_analysis: Any, weights: dict[str, float] | None = None) -> dict:
    """Score evidence disclosed in the introduction, not candidate ability."""
    transcript = str(getattr(video, "transcript_text", None) or "").strip()
    if not transcript:
        raise VideoEvidenceScoringInputError("The video transcript is empty; no evidence score can be generated.")
    if intelligence_record is None or not isinstance(getattr(intelligence_record, "analysis", None), dict):
        raise VideoEvidenceScoringInputError("Video transcript intelligence is unavailable; generate it before scoring.")
    analysis = intelligence_record.analysis
    resume, job = _dict(resume_analysis), _dict(job_analysis)
    configured = weights or get_video_evidence_weights()
    if not isinstance(configured, dict) or set(configured) != set(DEFAULT_VIDEO_EVIDENCE_WEIGHTS):
        raise ValueError("Video evidence weight configuration is invalid.")
    configured = {key: float(configured[key]) for key in DEFAULT_VIDEO_EVIDENCE_WEIGHTS}
    if any(not math.isfinite(value) or value < 0 for value in configured.values()):
        raise ValueError("Video evidence weights must be finite non-negative numbers.")
    total_weight = sum(configured.values())
    if total_weight <= 0:
        raise ValueError("At least one video evidence component must have a positive weight.")
    normalized = {key: float(value) / total_weight for key, value in configured.items()}
    warnings = list(analysis.get("warnings") or [])
    unaddressed = []
    components = {}
    components["required_skill_evidence"], skill_unaddressed, _ = _skill_component(analysis, normalized, warnings)
    unaddressed.extend(skill_unaddressed)
    components["project_work_experience"] = _project_work_component(analysis, normalized)
    components["responsibility_alignment"] = _responsibility_component(analysis, job, normalized)
    components["technical_domain_knowledge"] = _technical_domain_component(analysis, job, normalized)
    components["specific_examples"] = _specific_examples_component(analysis, job, normalized)

    available = [name for name, component in components.items() if component["available"]]
    unavailable = [name for name, component in components.items() if not component["available"]]
    available_total = sum(normalized[name] for name in available)
    final_score = None
    if available_total > 0:
        for name, component in components.items():
            if component["available"]:
                component["effective_weight"] = normalized[name] / available_total
                component["contribution"] = round(component["score"] * component["effective_weight"], 2)
        final_score = round(sum(components[name]["contribution"] for name in available), 2)
    coverage = round(available_total * 100, 2)
    consistency = analysis.get("resume_video_consistency") or {}
    verification_questions = []
    for item in unaddressed:
        verification_questions.append(f"Could you describe a specific example involving {item['requirement_name']}? This introduction did not address it.")
    for finding in consistency.get("potential_discrepancies") or []:
        if finding.get("information"):
            verification_questions.append(f"Could you clarify the difference in how {finding['information']} appears in the resume and introduction?")
    for finding in consistency.get("video_only_claims") or []:
        if finding.get("information"):
            verification_questions.append(f"Could you provide a supporting example for the video-only claim about {finding['information']}?")
    verification_questions = list(dict.fromkeys(verification_questions))
    warnings.extend([
        "This score measures evidence communicated in the video transcript only; it is not a measure of candidate ability or hiring suitability.",
        "A requirement not addressed in a short introduction is not evidence that the candidate lacks that skill or experience.",
        "Transcript statements, projects, responsibilities, and outcomes are candidate claims and require independent verification.",
        "Resume/video consistency findings are neutral verification aids and do not affect the score.",
        DISCLAIMER,
    ])
    if unavailable:
        warnings.append("This assessment is partial because one or more components had no assessable evidence or no structured JD target.")
    return {
        "final_score": final_score,
        "assessment_coverage": coverage,
        "available_component_count": len(available),
        "unavailable_component_count": len(unavailable),
        "components": components,
        "available_components": available,
        "unavailable_components": unavailable,
        "unaddressed_requirements": unaddressed,
        "verification_questions": verification_questions,
        "consistency_findings": consistency,
        "warnings": list(dict.fromkeys(warnings)),
        "analysis_status": "unavailable" if final_score is None else "partial" if unavailable else "completed",
        "scoring_version": VIDEO_EVIDENCE_SCORING_VERSION,
        "weights": normalized,
        "disclaimer": DISCLAIMER,
    }
