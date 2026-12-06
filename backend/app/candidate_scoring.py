"""Evidence-based ATS and overall score engine; legacy scoring remains untouched."""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from typing import Any

from .ats_scoring import extract_keywords
from .scoring_config import ScoringConfiguration, get_scoring_configuration
from .skill_matcher import _data, _evidence, canonical, match_skills
from .skill_extraction import SKILL_CATALOG, find_skills
from .analysis_versions import ATS_SCORING_VERSION, CANDIDATE_SCORING_VERSION, scoring_version_metadata


class InvalidScore(ValueError):
    pass


def _texts(values: Any) -> list[str]:
    output: list[str] = []
    for value in values or []:
        data = _data(value)
        text = data.get("text") or data.get("name")
        if isinstance(text, str) and text.strip():
            output.append(text.strip())
    return output


def _required_job_text(job: dict) -> str:
    values = [job.get("job_title"), job.get("summary"), job.get("description")]
    values.extend(_texts(job.get("responsibilities")))
    values.extend(_texts(job.get("domain_knowledge")))
    return " ".join(value for value in values if isinstance(value, str) and value.strip())


def _resume_relevant_text(resume: dict) -> str:
    values = _texts([resume.get("professional_summary")])
    for record in resume.get("work_experience") or []:
        data = _data(record)
        values.extend([str(data.get("job_title") or "")])
        values.extend(_texts(data.get("responsibilities")))
        values.extend(_texts(data.get("technologies")))
    for record in resume.get("projects") or []:
        data = _data(record)
        values.extend([str(data.get("title") or ""), str(data.get("description") or "")])
        values.extend(_texts(data.get("technologies")))
        values.extend(_texts(data.get("relevant_skills")))
    for skills in (resume.get("technical_skills") or {}).values():
        values.extend(_texts(skills))
    return " ".join(value for value in values if value.strip())


def _matching_terms(text: str, target: set[str]) -> tuple[float, list[str]]:
    present = extract_keywords(text) - get_scoring_configuration().generic_keyword_stopwords
    matched = sorted(present & target)
    return (round(len(matched) / len(target) * 100, 2) if target else 0.0), matched


_TECHNICAL_CONCEPTS = {
    "Software Engineering": ("software engineering", "software development lifecycle", "sdlc"),
    "Software Architecture": ("software architecture", "system architecture", "architecture patterns"),
    "System Design": ("system design", "distributed systems", "microservices"),
    "Object-Oriented Programming": ("object-oriented programming", "object oriented programming", "oop"),
    "Algorithms and Data Structures": ("algorithms", "data structures", "algorithm design"),
    "API Development": ("api development", "rest api", "restful api", "graphql"),
    "Deployment": ("model deployment", "application deployment", "production deployment", "cloud deployment", "deploying models", "deploying applications", "deploying services"),
    "Data Engineering": ("data engineering", "data pipelines", "etl pipelines"),
    "Testing": ("unit testing", "integration testing", "automated testing"),
    "Version Control": ("version control", "git"),
}


def _source_texts(resume: dict) -> list[tuple[str, str]]:
    sources: list[tuple[str, str]] = []
    summary = _texts([resume.get("professional_summary")])
    sources.extend(("professional_summary", text) for text in summary)
    for category, skills in (resume.get("technical_skills") or {}).items():
        for skill in skills or []:
            item = _data(skill)
            refs = _texts(item.get("references")) or [item.get("text") or item.get("name") or ""]
            sources.extend(("technical_skills", text) for text in refs if text)
    for raw in resume.get("work_experience") or []:
        item = _data(raw)
        for field in ("job_title", "role"):
            if item.get(field):
                sources.append(("work_experience", str(item[field])))
        for field in ("responsibilities", "technologies", "evidence"):
            sources.extend(("work_experience", text) for text in _texts(item.get(field)))
    for raw in resume.get("projects") or []:
        item = _data(raw)
        for field in ("title", "description", "role"):
            if item.get(field):
                sources.append(("projects", str(item[field])))
        for field in ("technologies", "relevant_skills", "evidence"):
            sources.extend(("projects", text) for text in _texts(item.get(field)))
    for record in resume.get("education") or []:
        item = _data(record)
        sources.extend(("education", str(item[key])) for key in ("degree", "specialization") if item.get(key))
    sources.extend(("certifications", text) for text in _texts(resume.get("certifications")))
    return sources


def _first_alias(canonical_name: str, text: str) -> str | None:
    aliases = SKILL_CATALOG.get(canonical_name, ("", ()))[1]
    for alias in sorted((canonical_name, *aliases), key=len, reverse=True):
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", text, re.I):
            return re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", text, re.I).group(0)
    return None


def _keyword_relevance(job: dict, resume: dict, stopwords: frozenset[str]) -> tuple[float | None, list[dict], str | None]:
    """Score unique catalog-backed technical terms, retaining both source excerpts."""
    job_sources: list[tuple[str, str]] = []
    for key, label in (("job_title", "job_title"), ("summary", "summary"), ("description", "description")):
        if job.get(key):
            job_sources.append((label, str(job[key])))
    for key in ("responsibilities", "domain_knowledge", "required_skills", "preferred_skills", "mentioned_skills"):
        job_sources.extend((key, text) for text in _texts(job.get(key)))
    job_skill_text = "\n".join(text for _, text in job_sources)
    target = {skill.name: skill for skill in find_skills(job_skill_text) if skill.name.casefold() not in stopwords}
    concept_target = {}
    for name, aliases in _TECHNICAL_CONCEPTS.items():
        if name.casefold() in stopwords:
            continue
        for alias in aliases:
            match = re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", job_skill_text, re.I)
            if match:
                target.setdefault(name, None)
                concept_target[name] = (match.group(0), job_skill_text[max(0, match.start()-100):match.end()+100].strip())
                break
    if not target:
        return None, [], "No catalog-backed technical skills or software-engineering concepts were found in the job description. Generic wording is excluded from keyword relevance."
    resume_sources = _source_texts(resume)
    if not resume_sources:
        return None, [], "Resume professional evidence was unavailable, so JD keywords could not be evaluated against candidate evidence."
    resume_skill_evidence: dict[str, tuple[str, str]] = {}
    for section, text in resume_sources:
        for skill in find_skills(text, source_section=section):
            resume_skill_evidence.setdefault(skill.name, (skill.references[0].text or text, section))
    for name, aliases in _TECHNICAL_CONCEPTS.items():
        for section, text in resume_sources:
            for alias in aliases:
                match = re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", text, re.I)
                if match:
                    resume_skill_evidence.setdefault(name, (text[max(0, match.start()-100):match.end()+100].strip(), section))
                    break
    evidence: list[dict] = []
    matched = 0
    for name, skill in target.items():
        jd_alias = None
        jd_excerpt = None
        jd_source_section = None
        category = "Software engineering concept"
        if skill is not None:
            prioritized_sources = sorted(job_sources, key=lambda pair: {"description": 0, "required_skills": 1, "preferred_skills": 2, "responsibilities": 3, "domain_knowledge": 4, "summary": 5, "job_title": 6}.get(pair[0], 7))
            for section, text in prioritized_sources:
                alias_match = next((match for alias in sorted((name, *SKILL_CATALOG.get(name, ("", ()))[1]), key=len, reverse=True) if (match := re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", text, re.I))), None)
                if alias_match:
                    jd_alias, jd_source_section = alias_match.group(0), section
                    jd_excerpt = next((line.strip()[:400] for line in text.splitlines() if re.search(rf"(?<![a-z0-9]){re.escape(jd_alias)}(?![a-z0-9])", line, re.I)), text[:400])
                    break
            category = SKILL_CATALOG.get(name, ("Technical skill", ()))[0]
        else:
            jd_alias, jd_excerpt = concept_target.get(name, (None, None))
        candidate = resume_skill_evidence.get(name)
        candidate_alias = _first_alias(name, candidate[0]) if candidate else None
        if candidate:
            matched += 1
        evidence.append({
            "canonical_keyword": name,
            "original_term": candidate_alias or jd_alias,
            "resume_evidence": [{"text": candidate[0], "source_section": candidate[1]}] if candidate else [],
            "job_description_evidence": [{"text": jd_excerpt, "source_section": jd_source_section or "description"} ] if jd_excerpt else [],
            "relevance_category": category,
            "matched": bool(candidate),
        })
    return round(matched / len(target) * 100, 2), evidence, None


def _score_record(data: dict, target_terms: set[str]) -> tuple[float, list[str], str]:
    parts = [data.get("job_title"), data.get("title"), data.get("description"), data.get("role")]
    parts.extend(_texts(data.get("responsibilities")))
    parts.extend(_texts(data.get("technologies")))
    parts.extend(_texts(data.get("relevant_skills")))
    parts.extend(_texts(data.get("evidence")))
    text = " ".join(part for part in parts if isinstance(part, str) and part.strip())
    score, terms = _matching_terms(text, target_terms)
    return score, terms, text


def _month_index(value: str) -> int | None:
    match = re.search(r"(?:(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+)?((?:19|20)\d{2})", value or "", re.I)
    if not match:
        if re.search(r"\b(present|current|now)\b", value or "", re.I):
            today = datetime.now(timezone.utc)
            return today.year * 12 + today.month - 1
        return None
    # Year-only ranges are too imprecise for month-based experience calculations.
    if not match.group(1):
        return None
    months = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
    month = months.get(match.group(1).lower(), 1) if match.group(1) else 1
    return int(match.group(2)) * 12 + month - 1


def _reliable_experience_months(records: list[Any]) -> tuple[float | None, list[str]]:
    month_weights: dict[int, float] = {}
    evidence: list[str] = []
    for raw in records:
        item = _data(raw)
        if item.get("experience_type") not in {"employment", "internship"} or not item.get("duration_evidence"):
            continue
        start, end = _month_index(item.get("start_date") or ""), _month_index(item.get("end_date") or "")
        if start is None or end is None or end < start:
            continue
        weight = 1.0 if item.get("experience_type") == "employment" else 0.5
        # Merge overlapping roles month by month; concurrent roles do not double count.
        for month in range(start, min(end, start + 600)):
            month_weights[month] = max(month_weights.get(month, 0), weight)
        evidence.append(str(item["duration_evidence"]))
    return (sum(month_weights.values()) if month_weights else None), evidence


def evaluate_experience_relevance(resume: Any, job: Any, config: ScoringConfiguration | None = None) -> dict:
    config = config or get_scoring_configuration()
    resume_data, job_data = _data(resume), _data(job)
    target = (extract_keywords(_required_job_text(job_data) + " " + " ".join(_texts(job_data.get("required_skills")) + _texts(job_data.get("preferred_skills")))) - config.generic_keyword_stopwords)
    if not target:
        return {"score": None, "summary": "Job relevance terms were insufficient to evaluate experience.", "evidence": [], "warnings": ["Experience relevance is unavailable because the job description has no usable role or responsibility terms."], "professional_experience_count": 0, "internship_count": 0, "project_count": 0, "reliable_weighted_months": None}

    work_entries: list[tuple[float, float, dict, list[str], str]] = []
    project_entries: list[tuple[float, float, dict, list[str], str]] = []
    for raw in resume_data.get("work_experience") or []:
        data = _data(raw)
        score, matched, text = _score_record(data, target)
        kind = data.get("experience_type", "unknown")
        source_weight = config.experience_source_weights.get(kind, config.experience_source_weights["unknown"])
        work_entries.append((score, source_weight, data, matched, text))
    for raw in resume_data.get("projects") or []:
        data = _data(raw)
        score, matched, text = _score_record(data, target)
        project_entries.append((score, config.experience_source_weights["project"], data, matched, text))

    entries = work_entries + project_entries
    if not entries:
        return {"score": None, "summary": "No structured work, internship, or project evidence was available.", "evidence": [], "warnings": ["Experience relevance is unavailable because no structured experience or project records were extracted."], "professional_experience_count": 0, "internship_count": 0, "project_count": 0, "reliable_weighted_months": None}

    # Source weights keep projects useful as evidence without treating them as employment.
    relevance = sum(score * weight for score, weight, *_ in entries) / sum(weight for _, weight, *_ in entries)
    months, duration_evidence = _reliable_experience_months(resume_data.get("work_experience") or [])
    min_exp = _data(job_data.get("minimum_experience"))
    min_years = min_exp.get("minimum_years")
    warnings = []
    duration_score = None
    if min_years and min_years > 0:
        if months is None:
            warnings.append("The JD includes a minimum experience requirement, but reliable explicit resume durations were unavailable; duration was not treated as zero.")
        else:
            duration_score = min(100.0, round(months / (float(min_years) * 12) * 100, 2))
    if duration_score is None:
        overall = relevance
    else:
        overall = config.experience_relevance_weight * relevance + config.experience_duration_weight * duration_score

    evidence = []
    for score, _, data, terms, text in entries:
        if score <= 0:
            continue
        is_project = any(data is entry[2] for entry in project_entries)
        kind = "project" if is_project else data.get("experience_type", "unknown")
        ref_items = data.get("evidence") or data.get("responsibilities") or []
        snippets = _texts(ref_items)
        evidence.append({"source_type": kind, "title": data.get("job_title") or data.get("title"), "relevance_score": score, "matched_job_terms": terms, "resume_evidence": snippets[:5], "duration_evidence": data.get("duration_evidence")})
    summary = f"Compared {len(work_entries)} work or internship record(s) and {len(project_entries)} project(s) against job requirements. Source weights: employment={config.experience_source_weights['employment']}, internship={config.experience_source_weights['internship']}, project={config.experience_source_weights['project']}; projects are supporting evidence, not employment."
    if duration_score is not None:
        summary += f" Explicit, non-overlapping employment/internship duration was {months:.1f} weighted month(s) against the stated minimum of {min_years} year(s)."
    if project_entries and not any(_data(x).get("project_type") for x in resume_data.get("projects") or []):
        warnings.append("Project records were not reliably classified as academic or personal projects; they are grouped as project evidence.")
    return {"score": round(min(100.0, max(0.0, overall)), 2), "summary": summary, "evidence": evidence, "warnings": warnings, "professional_experience_count": sum(1 for x in work_entries if x[2].get("experience_type") == "employment"), "internship_count": sum(1 for x in work_entries if x[2].get("experience_type") == "internship"), "project_count": len(project_entries), "reliable_weighted_months": round(months, 2) if months is not None else None, "duration_evidence": duration_evidence}


def calculate_evidence_ats_score(resume: Any, job: Any, experience: dict | None = None, ats_weights: dict[str, float] | None = None) -> dict:
    resume_data, job_data = _data(resume), _data(job)
    weights = ats_weights or get_scoring_configuration().ats_weights
    matching = match_skills(resume_data, job_data)
    required_count = len(matching["matched_mandatory_skills"]) + len(matching["missing_mandatory_skills"])
    components: dict[str, float | None] = {}
    evidence: dict[str, list[dict]] = {}
    warnings = list(resume_data.get("extraction_warnings") or []) + list(job_data.get("extraction_warnings") or [])

    components["mandatory_skill_evidence"] = matching["mandatory_skill_coverage"] if required_count else None
    evidence["mandatory_skill_evidence"] = [item.model_dump(mode="json") for item in matching["matching_evidence"] if item.requirement_type == "required"]
    if not required_count:
        warnings.append("ATS mandatory-skill evidence is unavailable because no mandatory JD skills were classified.")

    config = get_scoring_configuration()
    keyword_score, keyword_evidence, keyword_unavailable_reason = _keyword_relevance(
        job_data, resume_data, config.generic_keyword_stopwords
    )
    components["relevant_keywords"] = keyword_score
    evidence["relevant_keywords"] = keyword_evidence
    if keyword_unavailable_reason:
        warnings.append(keyword_unavailable_reason)
    elif keyword_score == 0:
        warnings.append("No catalog-backed technical keyword in the JD had resume evidence in the analyzed professional sections.")

    experience = experience or evaluate_experience_relevance(resume_data, job_data)
    components["experience_project_relevance"] = experience.get("score")
    evidence["experience_project_relevance"] = experience.get("evidence", [])
    warnings.extend(experience.get("warnings", []))

    core_sections = {
        "professional_summary": bool(_texts([resume_data.get("professional_summary")])),
        "technical_skills": any((resume_data.get("technical_skills") or {}).values()),
        "work_experience": bool(resume_data.get("work_experience")),
        "projects": bool(resume_data.get("projects")),
        "education": bool(resume_data.get("education")),
    }
    has_resume_content = any(core_sections.values()) or bool(resume_data.get("education") or resume_data.get("certifications"))
    if has_resume_content:
        components["resume_structure"] = round(sum(core_sections.values()) / len(core_sections) * 100, 2)
        evidence["resume_structure"] = [{"section": key, "present": value} for key, value in core_sections.items()]
    else:
        components["resume_structure"] = None
        evidence["resume_structure"] = []
        warnings.append("ATS structure assessment is unavailable because resume extraction produced no usable professional sections.")

    education_requirements = _texts(job_data.get("education_requirements"))
    certification_requirements = _texts(job_data.get("certifications"))
    requirements = education_requirements + certification_requirements
    if requirements:
        candidate_education = []
        for record in resume_data.get("education") or []:
            record = _data(record)
            candidate_education.extend(str(record.get(key) or "") for key in ("degree", "specialization"))
        candidate_education.extend(_texts(resume_data.get("certifications")))
        candidate_text = " ".join(candidate_education)
        req_terms = [extract_keywords(req) - config.generic_keyword_stopwords for req in requirements]
        candidate_terms = extract_keywords(candidate_text) - config.generic_keyword_stopwords
        if not candidate_text.strip():
            components["education_certification"] = None
            warnings.append("Education/certification scoring is unavailable because the resume contains no extracted education or certification evidence.")
        else:
            evaluable = [terms for terms in req_terms if terms]
            if evaluable:
                scores = [len(terms & candidate_terms) / len(terms) * 100 for terms in evaluable]
                components["education_certification"] = round(sum(scores) / len(scores), 2)
            else:
                components["education_certification"] = None
                warnings.append("Education/certification scoring is unavailable because requirement text contains no meaningful searchable terms.")
        evidence["education_certification"] = [{"requirement": req, "matched_terms": sorted((extract_keywords(req) - config.generic_keyword_stopwords) & candidate_terms), "candidate_evidence_available": bool(candidate_text.strip())} for req in requirements]
    else:
        components["education_certification"] = None
        evidence["education_certification"] = []
        warnings.append("Education/certification scoring was omitted because the JD did not state such a requirement.")

    relevance_components = ("mandatory_skill_evidence", "relevant_keywords", "experience_project_relevance", "education_certification")
    has_job_relevance_evidence = any(components[key] is not None for key in relevance_components)
    denominator = sum(weights[key] for key, value in components.items() if value is not None and weights[key] > 0) if has_job_relevance_evidence else 0.0
    if denominator <= 0 or not has_job_relevance_evidence:
        score = None
        warnings.append("ATS score is unavailable because no job-specific requirement or relevance evidence could be evaluated; resume structure alone is not treated as a job match.")
    else:
        score = round(sum(float(value) * weights[key] for key, value in components.items() if value is not None and weights[key] > 0) / denominator, 2)
    unavailable_reasons = {
        "mandatory_skill_evidence": "No mandatory JD skills were confidently classified.",
        "relevant_keywords": keyword_unavailable_reason,
        "experience_project_relevance": next(iter(experience.get("warnings", [])), "No structured experience or project evidence was available."),
        "resume_structure": "Resume extraction produced no usable professional sections.",
        "education_certification": "The JD did not state an education or certification requirement." if not requirements else "The resume contains no usable education or certification evidence, or the requirement text could not be evaluated.",
    }
    explanations = {
        "mandatory_skill_evidence": "Coverage of mandatory JD skills with candidate evidence; a mention is not a proficiency claim.",
        "relevant_keywords": "Unique catalog-backed technical skills and engineering concepts present in both the JD and professional resume evidence. Generic wording is excluded.",
        "experience_project_relevance": "Job-term relevance across separately identified employment, internships, and projects; projects are not counted as employment.",
        "resume_structure": "Presence of extracted summary, technical skills, and experience or project sections.",
        "education_certification": "Requirement-term overlap, evaluated only when the JD specifies education or certification criteria.",
    }
    breakdown = {}
    for key, value in components.items():
        available = value is not None
        effective_weight = weights[key] / denominator if available and denominator > 0 else 0.0
        breakdown[key] = {
            "score": value,
            "configured_weight": weights[key],
            "effective_weight": round(effective_weight, 8),
            "contribution": round(float(value) * effective_weight, 6) if available else 0.0,
            "availability_status": "available" if available else "unavailable",
            "unavailable_reason": None if available else (unavailable_reasons.get(key) or "Required evidence was unavailable."),
            "explanation": explanations[key],
            "evidence": evidence[key],
        }
    if score is not None:
        contribution_keys = [key for key, item in breakdown.items() if item["availability_status"] == "available" and item["effective_weight"] > 0]
        if contribution_keys:
            residual = round(score - sum(breakdown[key]["contribution"] for key in contribution_keys), 6)
            adjustment_key = max(contribution_keys, key=lambda key: breakdown[key]["effective_weight"])
            breakdown[adjustment_key]["contribution"] = round(breakdown[adjustment_key]["contribution"] + residual, 6)
    return {"score": score, "components": components, "weights": dict(weights), "breakdown": breakdown, "evidence": evidence, "warnings": list(dict.fromkeys(warnings))}


def _validated_component(name: str, score: Any) -> float | None:
    if score is None:
        return None
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or score < 0 or score > 100:
        raise InvalidScore(f"Score component {name!r} must be between 0 and 100, or unavailable.")
    return float(score)


def calculate_overall_score(components: dict[str, Any], weights: dict[str, float]) -> dict:
    normalized = {key: float(value) for key, value in weights.items()}
    if any(not math.isfinite(value) or value < 0 for value in normalized.values()):
        raise InvalidScore("Scoring weights must be finite and non-negative.")
    cleaned = {key: _validated_component(key, components.get(key)) for key in normalized}
    available = [key for key, value in cleaned.items() if value is not None]
    unavailable = [key for key, value in cleaned.items() if value is None]
    active = {key: weight for key, weight in normalized.items() if weight > 0 and cleaned[key] is not None}
    denominator = sum(active.values())
    if denominator <= 0:
        return {"overall_score": None, "contributions": {key: 0.0 for key in available}, "available_components": available, "unavailable_components": unavailable}
    contributions = {key: round(cleaned[key] * normalized[key] / denominator, 8) if normalized[key] > 0 else 0.0 for key in available}
    overall = round(sum(contributions.values()), 2)
    return {"overall_score": min(100.0, max(0.0, overall)), "contributions": contributions, "available_components": available, "unavailable_components": unavailable}


def score_fingerprint(resume: Any, job: Any, raw_resume_text: str, matching: Any, config: ScoringConfiguration, job_title: str = "", job_description: str = "") -> str:
    matching_data = _data(matching)
    matching_state = {key: matching_data.get(key) for key in ("source_hash", "semantic_similarity_score", "mandatory_skill_coverage", "preferred_skill_coverage", "analysis_status", "model_identifier", "analyzed_at", "matched_mandatory_skills", "missing_mandatory_skills", "matched_preferred_skills", "missing_preferred_skills")}
    payload = {"resume": _data(resume), "job": _data(job), "resume_text": raw_resume_text or "", "job_title": job_title or "", "job_description": job_description or "", "matching_result_fingerprint": matching_data.get("source_hash"), "matching_version_metadata": matching_data.get("version_metadata", {}), "matching_state": matching_state, "scoring_version": config.scoring_version, "ats_scoring_version": ATS_SCORING_VERSION, "candidate_scoring_version": CANDIDATE_SCORING_VERSION, "source_analysis_versions": scoring_version_metadata(resume, job)["sources"], "overall_weights": config.overall_weights, "ats_weights": config.ats_weights, "experience_source_weights": config.experience_source_weights, "experience_relevance_weight": config.experience_relevance_weight, "experience_duration_weight": config.experience_duration_weight, "generic_keyword_stopwords": sorted(config.generic_keyword_stopwords)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def analyze_candidate_score(*, application_id: int, candidate_id: int, job_id: int, resume: Any, job: Any, raw_resume_text: str, matching: Any, config: ScoringConfiguration | None = None, job_title: str = "", job_description: str = "") -> dict:
    config = config or get_scoring_configuration()
    resume_data, job_data, match_data = _data(resume), _data(job), _data(matching)
    scoring_job = dict(job_data)
    scoring_job["description"] = job_description or scoring_job.get("description", "")
    if job_title and not scoring_job.get("job_title"):
        scoring_job["job_title"] = job_title
    experience = evaluate_experience_relevance(resume_data, scoring_job, config)
    ats = calculate_evidence_ats_score(resume_data, scoring_job, experience, config.ats_weights)
    no_jd_requirements = not any(scoring_job.get(key) for key in ("required_skills", "preferred_skills", "mentioned_skills", "responsibilities", "domain_knowledge", "education_requirements", "minimum_experience"))
    jd_tokens = extract_keywords(_required_job_text(scoring_job)) - config.generic_keyword_stopwords
    warnings = list(ats["warnings"]) + list(match_data.get("warnings") or [])
    if no_jd_requirements or len(jd_tokens) < 8:
        warnings.append("Job description evidence is too incomplete for a reliable overall comparison; review the score with caution.")
    required_exists = bool(match_data.get("matched_mandatory_skills") or match_data.get("missing_mandatory_skills"))
    preferred_exists = bool(match_data.get("matched_preferred_skills") or match_data.get("missing_preferred_skills"))
    components = {
        "ats_score": ats["score"],
        "semantic_similarity": match_data.get("semantic_similarity_score") if match_data.get("analysis_status") == "completed" else None,
        "mandatory_skill_coverage": match_data.get("mandatory_skill_coverage") if required_exists else None,
        "preferred_skill_coverage": match_data.get("preferred_skill_coverage") if preferred_exists else None,
        "experience_relevance": experience.get("score"),
    }
    overall_result = calculate_overall_score(components, config.overall_weights)
    if overall_result["overall_score"] is None:
        warnings.append("No available component had a positive configured weight; an overall score could not be calculated.")
    if not required_exists:
        warnings.append("Mandatory skill coverage is unavailable because no mandatory skills were classified; its weight was excluded.")
    if not preferred_exists:
        warnings.append("Preferred skill coverage is unavailable because no preferred skills were classified; its weight was excluded.")
    if components["semantic_similarity"] is None:
        warnings.append("Semantic similarity is unavailable because Phase 4 matching did not complete.")

    strengths = []
    for item in match_data.get("matched_mandatory_skills") or []:
        strengths.append({"type": "matched_mandatory_skill", "label": item.get("skill_name"), "evidence": item.get("resume_evidence") or []})
    for item in match_data.get("matched_preferred_skills") or []:
        strengths.append({"type": "matched_preferred_skill", "label": item.get("skill_name"), "evidence": item.get("resume_evidence") or []})
    for item in experience.get("evidence", []):
        if item.get("relevance_score", 0) >= 50:
            strengths.append({"type": "relevant_experience_evidence", "label": item.get("title") or item.get("source_type"), "evidence": item.get("resume_evidence", [])})
    gaps = []
    for key in ("missing_mandatory_skills", "missing_preferred_skills"):
        gaps.extend(match_data.get(key) or [])
    warnings.extend(experience.get("warnings", []))
    verification_items = []
    for item in match_data.get("unclassified_skills") or []:
        verification_items.append({"reason": item.get("reason", "Skill classification is uncertain."), "skill_name": item.get("skill_name"), "source": item.get("source"), "evidence": item.get("evidence", [])})
    for item in (match_data.get("matched_mandatory_skills") or []) + (match_data.get("matched_preferred_skills") or []):
        if item.get("resume_classification") == "inferred":
            verification_items.append({"reason": "Skill evidence was inferred from project or experience text; verify directly with the candidate.", "skill_name": item.get("skill_name"), "evidence": item.get("resume_evidence", [])})
    unavailable_reasons = {
        "ats_score": "No job-specific ATS requirement or relevance criterion could be evaluated; a resume-structure score alone is not a job-match score.",
        "semantic_similarity": "Phase 4 semantic matching did not complete or did not return a score.",
        "mandatory_skill_coverage": "No mandatory skills were confidently classified in the job description.",
        "preferred_skill_coverage": "No preferred skills were confidently classified in the job description.",
        "experience_relevance": "No structured, relevant experience or project evidence could be evaluated.",
    }
    for item in overall_result["unavailable_components"]:
        verification_items.append({"reason": unavailable_reasons.get(item, "Required evidence was unavailable."), "component": item})
    for warning in warnings:
        if any(term in warning.lower() for term in ("ambiguous", "incomplete", "unavailable", "duration", "limited", "ocr")):
            verification_items.append({"reason": warning})
    incomplete = no_jd_requirements or len(jd_tokens) < 8
    if overall_result["overall_score"] is None:
        status = "incomplete"
    elif incomplete or overall_result["unavailable_components"]:
        status = "partial"
    else:
        status = "completed"
    fingerprint = score_fingerprint(resume_data, job_data, raw_resume_text, match_data, config, job_title, job_description)
    effective_denominator = sum(config.overall_weights[key] for key in overall_result["available_components"] if config.overall_weights.get(key, 0) > 0)
    component_descriptions = {
        "ats_score": "Evidence-based resume quality and job relevance assessment.",
        "semantic_similarity": "Phase 4 semantic similarity between structured resume and job text; not a selection probability.",
        "mandatory_skill_coverage": "Share of confidently mandatory JD skills with resume evidence.",
        "preferred_skill_coverage": "Share of confidently preferred JD skills with resume evidence.",
        "experience_relevance": "Job relevance of structured employment, internship, and project records; projects are not employment.",
    }
    component_explanations = {}
    for key, value in components.items():
        available = value is not None
        weight = config.overall_weights.get(key, 0)
        effective_weight = weight / effective_denominator if available and effective_denominator else 0.0
        component_explanations[key] = {
            "score": value,
            "configured_weight": weight,
            "effective_weight": round(effective_weight, 8),
            "contribution": overall_result["contributions"].get(key, 0.0),
            "availability_status": "available" if available else "unavailable",
            "unavailable_reason": None if available else unavailable_reasons.get(key, "Required evidence was unavailable."),
            "explanation": component_descriptions[key],
            "evidence": {
                "ats_score": ats["evidence"],
                "semantic_similarity": match_data.get("matching_evidence", []),
                "mandatory_skill_coverage": [item for item in match_data.get("matching_evidence", []) if _data(item).get("requirement_type") == "required"],
                "preferred_skill_coverage": [item for item in match_data.get("matching_evidence", []) if _data(item).get("requirement_type") == "preferred"],
                "experience_relevance": experience.get("evidence", []),
            }[key],
        }
    evidence = {
        "ats": ats["evidence"],
        "experience": experience["evidence"],
        "matching": match_data.get("matching_evidence", []),
        "component_explanations": component_explanations,
        "unavailable_reasons": {key: unavailable_reasons[key] for key in overall_result["unavailable_components"]},
    }
    return {
        "application_id": application_id, "candidate_id": candidate_id, "job_id": job_id,
        "overall_score": overall_result["overall_score"], "ats_score": components["ats_score"],
        "semantic_similarity_score": components["semantic_similarity"], "mandatory_skill_coverage": components["mandatory_skill_coverage"],
        "preferred_skill_coverage": components["preferred_skill_coverage"], "experience_relevance": components["experience_relevance"],
        "components": components, "weights": config.overall_weights, "contributions": overall_result["contributions"],
        "available_components": overall_result["available_components"], "unavailable_components": overall_result["unavailable_components"],
        "ats_breakdown": ats["breakdown"], "experience_analysis": experience,
        "strengths": strengths, "skill_gaps": gaps, "verification_items": verification_items, "evidence": evidence,
        "warnings": list(dict.fromkeys(warnings)), "analysis_status": status,
        "scoring_version": config.scoring_version, "source_fingerprint": fingerprint,
        "version_metadata": scoring_version_metadata(resume_data, job_data),
        "created_at": datetime.now(timezone.utc), "calculated_at": datetime.now(timezone.utc),
    }
