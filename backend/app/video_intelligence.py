"""Deterministic, transcript-grounded video introduction intelligence."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .analysis_versions import SKILL_CATALOG_VERSION, VIDEO_INTELLIGENCE_VERSION
from .schemas import (
    VideoConsistencyFinding,
    VideoEvidenceItem,
    VideoEvidenceReference,
    VideoIntelligenceAnalysis,
    VideoJobRelevance,
    VideoRequirementAnalysis,
    VideoRequirementCoverage,
    VideoResumeConsistency,
)
from .skill_extraction import SKILL_CATALOG, find_skills
from .skill_matcher import canonical


class VideoIntelligenceInputError(ValueError):
    pass


_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)")
_EXPERIENCE = re.compile(r"\b(worked at|worked as|work experience|professional experience|experience as|experience with|my role|employed at|joined|served as|\d+\s+years? (?:of )?experience)\b", re.I)
_INTERNSHIP = re.compile(r"\b(intern(?:ship)?|co[- ]?op|trainee)\b", re.I)
_PROJECT = re.compile(r"\b(project|capstone|prototype|personal project)\b", re.I)
_ACTION = re.compile(r"\b(built|developed|implemented|designed|created|deployed|integrated|trained|automated|architected)\b", re.I)
_RESPONSIBILITY = re.compile(r"\b(responsible for|my responsibility|my role|I led|I managed|I maintained|I supported|I designed|I delivered|I developed)\b", re.I)
_ACHIEVEMENT = re.compile(r"\b(improved|increased|reduced|achieved|delivered|saved|resulted in|optimized|reached|grew)\b|\b\d+(?:\.\d+)?\s*%", re.I)
_EDUCATION = re.compile(r"\b(bachelor|b\.?(?:tech|sc|e)|master|m\.?(?:tech|sc|e)|degree|graduated|university|college|ph\.?d|diploma|certified|certification|certificate|licensed)\b", re.I)
_PROBLEM = re.compile(r"\b(problem|challenge|issue|debugged|troubleshoot|solution|solved|resolved|root cause)\b", re.I)
_DOMAIN_TERMS = (
    "healthcare", "finance", "fintech", "banking", "cybersecurity", "retail", "logistics",
    "recruitment", "education", "manufacturing", "insurance", "telecommunications", "gaming",
)
_NEGATION = re.compile(r"\b(?:never|didn't|did not|haven't|have not|no longer|no experience with)\b.{0,48}\b(?:use|used|work(?:ed)? with|build|built with|implement(?:ed)?|know|experience with)\s*$", re.I)
_CLAIM_NEGATION = re.compile(r"\b(?:not|never|didn't|did not|wasn't|was not)\s+(?:involved in|my|responsible for|working on|worked on|build|built|create|created|lead|led)\s*$", re.I)
_ACTION_CUE = re.compile(r"\b(built|developed|implemented|designed|created|deployed|integrated|trained|automated|debugged|optimized|using|used|with)\b", re.I)


def _data(value: Any) -> dict:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json", exclude_none=True)
    elif hasattr(value, "dict"):
        value = value.dict(exclude_none=True)
    return value if isinstance(value, dict) else {}


def _version_map(analysis: dict) -> dict:
    value = analysis.get("analysis_versions") or {}
    return value if isinstance(value, dict) else {}


def _relevant_resume_source(resume: dict) -> dict:
    keys = (
        "professional_summary", "technical_skills", "work_experience", "projects", "education",
        "certifications", "achievements", "publications", "extraction_warnings",
        "analysis_versions", "analysis_source_fingerprint",
    )
    return {key: resume.get(key) for key in keys if key in resume}


def _relevant_job_source(job: dict) -> dict:
    keys = (
        "job_title", "summary", "required_skills", "preferred_skills", "mentioned_skills",
        "minimum_experience", "preferred_experience", "education_requirements", "certifications",
        "responsibilities", "domain_knowledge", "extraction_warnings",
        "analysis_versions", "analysis_source_fingerprint",
    )
    return {key: job.get(key) for key in keys if key in job}


def video_intelligence_version_metadata(video: Any, resume_analysis: Any, job_analysis: Any) -> dict:
    resume, job = _data(resume_analysis), _data(job_analysis)
    return {
        "video_intelligence": VIDEO_INTELLIGENCE_VERSION,
        "skill_catalog": SKILL_CATALOG_VERSION,
        "resume_analysis_versions": _version_map(resume),
        "job_analysis_versions": _version_map(job),
        "transcription_model": getattr(video, "transcription_model", None),
    }


def video_intelligence_source_fingerprint(video: Any, resume_analysis: Any, job_analysis: Any) -> str:
    resume, job = _data(resume_analysis), _data(job_analysis)
    transcript_segments = getattr(video, "transcript_segments", None) or []
    payload = {
        "transcript_text": getattr(video, "transcript_text", None) or "",
        "transcript_segments": transcript_segments,
        "transcription_model": getattr(video, "transcription_model", None),
        "resume_analysis": _relevant_resume_source(resume),
        "job_analysis": _relevant_job_source(job),
        "versions": video_intelligence_version_metadata(video, resume, job),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def video_analysis_is_stale(record: Any, video: Any, resume_analysis: Any, job_analysis: Any) -> bool:
    return (
        record.source_fingerprint != video_intelligence_source_fingerprint(video, resume_analysis, job_analysis)
        or record.version_metadata != video_intelligence_version_metadata(video, resume_analysis, job_analysis)
        or record.analyzer_version != VIDEO_INTELLIGENCE_VERSION
        or record.skill_catalog_version != SKILL_CATALOG_VERSION
    )


def _transcript_segments(text: str, values: Any) -> tuple[list[dict], list[str]]:
    warnings: list[str] = []
    result = []
    for value in values or []:
        item = _data(value)
        segment_text = str(item.get("text") or "").strip()
        if not segment_text:
            continue
        start, end = item.get("start_seconds"), item.get("end_seconds")
        try:
            start = float(start) if start is not None else None
            end = float(end) if end is not None else None
        except (TypeError, ValueError):
            start, end = None, None
            warnings.append("Some transcript timestamps were invalid and could not be retained.")
        result.append({"text": segment_text, "start_seconds": start, "end_seconds": end})
    if not result:
        result = [{"text": text.strip(), "start_seconds": None, "end_seconds": None}]
        warnings.append("Timestamped transcript segments were unavailable; evidence is linked to the transcript without a timestamp.")
    elif any(item["start_seconds"] is None or item["end_seconds"] is None for item in result):
        warnings.append("Some transcript evidence has no timestamp because the source segment did not include one.")
    return result, warnings


def _sentences(segment: dict) -> list[dict]:
    value = segment["text"]
    result = []
    for match in _SENTENCE.finditer(value):
        sentence = match.group(0).strip()
        if sentence:
            result.append({
                "text": sentence,
                "start_seconds": segment["start_seconds"],
                "end_seconds": segment["end_seconds"],
            })
    return result or [{"text": value, "start_seconds": segment["start_seconds"], "end_seconds": segment["end_seconds"]}]


def _reference(sentence: dict) -> VideoEvidenceReference:
    return VideoEvidenceReference(
        excerpt=sentence["text"],
        start_seconds=sentence.get("start_seconds"),
        end_seconds=sentence.get("end_seconds"),
    )


def _item(
    sentence: dict,
    *,
    information: str | None = None,
    kind: str | None = None,
    skill_name: str | None = None,
    category: str | None = None,
    classification: str = "explicit_transcript_statement",
    certainty: float = 0.88,
    warning: str | None = None,
) -> VideoEvidenceItem:
    return VideoEvidenceItem(
        information=information or sentence["text"],
        kind=kind,
        canonical_skill_name=skill_name,
        category=category,
        evidence_classification=classification,
        extraction_certainty=certainty,
        evidence=[_reference(sentence)],
        warning=warning,
    )


def _merge_skill(existing: VideoEvidenceItem | None, sentence: dict, name: str, category: str) -> VideoEvidenceItem:
    new_evidence = _reference(sentence)
    if existing is None:
        return _item(
            sentence,
            information=name,
            kind="skill_mention",
            skill_name=name,
            category=category,
            classification="explicit_transcript_mention",
            certainty=0.98,
            warning="A mention is not evidence of proficiency or verified ability.",
        )
    if new_evidence not in existing.evidence:
        existing.evidence.append(new_evidence)
    return existing


def _resume_skills(resume: dict) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}

    def add(raw: Any):
        item = _data(raw)
        name = str(item.get("name") or "").strip()
        if not name:
            return
        key = canonical(name).casefold()
        references = item.get("references") or []
        excerpts = [str(_data(reference).get("text") or "").strip() for reference in references]
        if item.get("text"):
            excerpts.append(str(item["text"]).strip())
        result.setdefault(key, [])
        result[key].extend(value for value in excerpts if value and value not in result[key])

    for values in (resume.get("technical_skills") or {}).values():
        for value in values or []:
            add(value)
    for section in ("work_experience", "projects"):
        for record in resume.get(section) or []:
            entry = _data(record)
            for field in ("technologies", "relevant_skills"):
                for value in entry.get(field) or []:
                    add(value)
    return result


def _resume_texts(value: Any) -> list[str]:
    item = _data(value)
    texts = []
    for key in ("text", "description", "title", "job_title", "company", "institution", "degree", "specialization", "name"):
        if isinstance(item.get(key), str) and item[key].strip():
            texts.append(item[key].strip())
    for key in ("evidence", "responsibilities", "outcomes"):
        for nested in item.get(key) or []:
            nested_data = _data(nested)
            if nested_data.get("text"):
                texts.append(str(nested_data["text"]).strip())
    if isinstance(value, str) and value.strip():
        texts.append(value.strip())
    return list(dict.fromkeys(texts))


def _resume_record_evidence(record: dict) -> list[str]:
    return _resume_texts(record)


def _job_skill_requirements(job: dict) -> dict[str, list[dict]]:
    result = {"required": [], "preferred": [], "mentioned": []}
    seen: set[tuple[str, str]] = set()
    for bucket, default_kind in (("required_skills", "required"), ("preferred_skills", "preferred"), ("mentioned_skills", "mentioned")):
        for raw in job.get(bucket) or []:
            item = _data(raw)
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            kind = item.get("requirement_type") or default_kind
            if kind not in result:
                kind = default_kind
            key = (kind, canonical(name).casefold())
            if key in seen:
                continue
            seen.add(key)
            job_text = item.get("text") or item.get("classification_evidence")
            if not job_text:
                refs = item.get("references") or []
                job_text = _data(refs[0]).get("text") if refs else name
            result[kind].append({"name": canonical(name), "category": item.get("category"), "evidence": str(job_text)})
    return result


def _requirement_analysis(requirement: dict, skill_evidence: dict[str, VideoEvidenceItem], kind: str) -> VideoRequirementAnalysis:
    evidence_item = skill_evidence.get(canonical(requirement["name"]).casefold())
    evidence = evidence_item.evidence if evidence_item else []
    if evidence_item:
        explanation = f"The transcript explicitly mentions {requirement['name']}. This is a mention, not proof of proficiency."
    else:
        explanation = f"No supporting mention of {requirement['name']} was found in this introduction; this does not establish that the candidate lacks it."
    return VideoRequirementAnalysis(
        requirement_name=requirement["name"],
        requirement_type=kind,
        supporting_evidence_found=bool(evidence_item),
        evidence=evidence,
        explanation=explanation,
    )


def _resume_project_entries(resume: dict) -> list[dict]:
    result = []
    for raw in resume.get("projects") or []:
        item = _data(raw)
        title = str(item.get("title") or "").strip()
        if title:
            result.append({"title": title, "evidence": _resume_record_evidence(item)})
    return result


def _resume_experience_entries(resume: dict) -> list[dict]:
    result = []
    for raw in resume.get("work_experience") or []:
        item = _data(raw)
        title = str(item.get("job_title") or "").strip()
        company = str(item.get("company") or "").strip()
        if title or company:
            result.append({"title": title, "company": company, "evidence": _resume_record_evidence(item)})
    return result


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def _canonical_display(value: str) -> str:
    return next((name for name in SKILL_CATALOG if name.casefold() == value.casefold()), value)


def analyze_video_transcript(
    transcript_text: str,
    transcript_segments: Any,
    resume_analysis: Any,
    job_analysis: Any,
) -> VideoIntelligenceAnalysis:
    """Extract direct evidence only; deterministic rules do not infer candidate ability."""
    text = (transcript_text or "").strip()
    if not text:
        raise VideoIntelligenceInputError("Video transcript is empty; no transcript analysis was generated.")
    resume, job = _data(resume_analysis), _data(job_analysis)
    segments, warnings = _transcript_segments(text, transcript_segments)
    sentences = [sentence for segment in segments for sentence in _sentences(segment)]
    skills_by_name: dict[str, VideoEvidenceItem] = {}
    work_items, internship_items, projects, responsibilities = [], [], [], []
    achievements, education, problem_solving, technical_details = [], [], [], []
    domain_items = []
    job_domains = [str(_data(item).get("text") or "").strip() for item in job.get("domain_knowledge") or []]
    domain_terms = list(dict.fromkeys(term for term in (*_DOMAIN_TERMS, *job_domains) if term))

    for sentence in sentences:
        sentence_text = sentence["text"]
        found = find_skills(sentence_text, source_section="video_transcript")
        for skill in found:
            name = canonical(skill.name)
            key = name.casefold()
            skills_by_name[key] = _merge_skill(skills_by_name.get(key), sentence, name, skill.category)

        skill_names = [canonical(skill.name) for skill in found]
        if _INTERNSHIP.search(sentence_text):
            internship_items.append(_item(sentence, kind="internship", certainty=0.82))
        elif _EXPERIENCE.search(sentence_text):
            work_items.append(_item(sentence, kind="professional_experience_claim", certainty=0.72, warning="Role, employer, and duration are only included when stated explicitly."))

        is_project = bool(
            _PROJECT.search(sentence_text)
            or (_ACTION.search(sentence_text) and skill_names and not (_EXPERIENCE.search(sentence_text) or _INTERNSHIP.search(sentence_text) or _RESPONSIBILITY.search(sentence_text)))
        )
        if is_project:
            projects.append(_item(sentence, kind="project_claim", certainty=0.78, warning="A project is not treated as professional employment."))
        if _RESPONSIBILITY.search(sentence_text):
            responsibilities.append(_item(sentence, kind="responsibility_claim", certainty=0.78))
        if _ACHIEVEMENT.search(sentence_text):
            achievements.append(_item(sentence, kind="achievement_or_outcome_claim", certainty=0.72, warning="Reported outcomes are transcript claims and have not been independently verified."))
        if _EDUCATION.search(sentence_text):
            education.append(_item(sentence, kind="education_or_certification_claim", certainty=0.72))
        if _PROBLEM.search(sentence_text) and (_ACTION.search(sentence_text) or re.search(r"\b(because|so that|by)\b", sentence_text, re.I)):
            problem_solving.append(_item(sentence, kind="problem_solving_example_claim", certainty=0.72))
        if skill_names and _ACTION_CUE.search(sentence_text) and (is_project or _EXPERIENCE.search(sentence_text) or _RESPONSIBILITY.search(sentence_text)):
            technical_details.append(_item(
                sentence,
                kind="technical_project_or_work_detail",
                certainty=0.82,
                warning="This indicates that technical details were stated in the transcript; it is not a communication-quality assessment.",
            ))
        lowered = sentence_text.casefold()
        if any(term.casefold() in lowered for term in domain_terms):
            domain_items.append(_item(sentence, kind="domain_knowledge_mention", certainty=0.8))

    resume_skill_evidence = _resume_skills(resume)
    resume_skills = set(resume_skill_evidence)
    transcript_skills = set(skills_by_name)
    consistent_skills = []
    video_only = []
    discrepancies = []
    for key, skill in skills_by_name.items():
        if key in resume_skills:
            consistent_skills.append(VideoConsistencyFinding(
                label="Consistent evidence", item_type="skill", information=skill.canonical_skill_name or skill.information,
                transcript_evidence=skill.evidence, resume_evidence=resume_skill_evidence[key],
                explanation="The skill is mentioned in both the transcript and structured resume analysis.",
            ))
            for reference in skill.evidence:
                match = re.search(re.escape(skill.canonical_skill_name or skill.information), reference.excerpt, re.I)
                if match and _NEGATION.search(reference.excerpt[max(0, match.start() - 60):match.start()]):
                    discrepancies.append(VideoConsistencyFinding(
                        label="Potential discrepancy requiring verification", item_type="skill",
                        information=skill.canonical_skill_name or skill.information,
                        transcript_evidence=[reference], resume_evidence=resume_skill_evidence[key],
                        explanation="The transcript contains a nearby negated use statement while the resume analysis contains this skill. Review both statements with the candidate; this is not a finding of dishonesty.",
                    ))
        else:
            video_only.append(VideoConsistencyFinding(
                label="Video-only claim", item_type="skill", information=skill.canonical_skill_name or skill.information,
                transcript_evidence=skill.evidence,
                explanation="This skill mention was not found in the structured resume analysis; it may warrant follow-up.",
            ))

    resume_projects = _resume_project_entries(resume)
    projects_in_both = []
    resume_project_only = []
    for project in projects:
        joined = " ".join(reference.excerpt for reference in project.evidence)
        match = next((entry for entry in resume_projects if _norm(entry["title"]) in _norm(joined)), None)
        if match:
            projects_in_both.append(VideoConsistencyFinding(
                label="Consistent evidence", item_type="project", information=match["title"],
                transcript_evidence=project.evidence, resume_evidence=match["evidence"],
                explanation="The project title is present in both sources.",
            ))
            for reference in project.evidence:
                position = _norm(reference.excerpt).find(_norm(match["title"]))
                normalized_excerpt = _norm(reference.excerpt)
                if position >= 0 and _CLAIM_NEGATION.search(normalized_excerpt[max(0, position - 48):position]):
                    discrepancies.append(VideoConsistencyFinding(
                        label="Potential discrepancy requiring verification", item_type="project", information=match["title"],
                        transcript_evidence=[reference], resume_evidence=match["evidence"],
                        explanation="The transcript contains a nearby negated project statement while the resume lists this project. Review both statements neutrally; this is not a finding of dishonesty.",
                    ))
        else:
            video_only.append(VideoConsistencyFinding(
                label="Video-only claim", item_type="project", information=project.information,
                transcript_evidence=project.evidence,
                explanation="This project statement was not matched to a project title in the resume analysis; project names may differ.",
            ))
    transcript_all = _norm(" ".join(sentence["text"] for sentence in sentences))
    for project in resume_projects:
        if _norm(project["title"]) not in transcript_all:
            resume_project_only.append(VideoConsistencyFinding(
                label="Resume-only information", item_type="project", information=project["title"],
                resume_evidence=project["evidence"],
                explanation="This resume project was not identified in the introduction; an introduction may not cover every project.",
            ))

    resume_experiences = _resume_experience_entries(resume)
    experiences_in_both = []
    resume_experience_only = []
    for experience in work_items + internship_items:
        sentence_text = " ".join(reference.excerpt for reference in experience.evidence)
        match = next((entry for entry in resume_experiences if any(
            value and _norm(value) in _norm(sentence_text) for value in (entry["company"], entry["title"])
        )), None)
        if match:
            experiences_in_both.append(VideoConsistencyFinding(
                label="Consistent evidence", item_type="experience", information=" · ".join(value for value in (match["title"], match["company"]) if value),
                transcript_evidence=experience.evidence, resume_evidence=match["evidence"],
                explanation="A role or employer phrase is present in both sources.",
            ))
        else:
            video_only.append(VideoConsistencyFinding(
                label="Video-only claim", item_type=experience.kind or "experience", information=experience.information,
                transcript_evidence=experience.evidence,
                explanation="This experience statement was not matched to a role or employer in the resume analysis.",
            ))
    for experience in resume_experiences:
        key_text = " ".join(value for value in (experience["title"], experience["company"]) if value)
        if key_text and _norm(key_text) not in transcript_all:
            resume_experience_only.append(VideoConsistencyFinding(
                label="Resume-only information", item_type="experience", information=key_text,
                resume_evidence=experience["evidence"],
                explanation="This role or employer was not identified in the introduction; the candidate may have chosen not to discuss it.",
            ))

    resume_education_only = []
    education_records = [*(resume.get("education") or []), *(resume.get("certifications") or [])]
    for raw in education_records:
        entry = _data(raw)
        parts = [str(entry[key]) for key in ("degree", "specialization", "institution", "graduation_year", "name", "text") if entry.get(key)]
        information = " · ".join(dict.fromkeys(parts))
        record_evidence = _resume_record_evidence(entry)
        if information and _norm(information) not in transcript_all:
            resume_education_only.append(VideoConsistencyFinding(
                label="Resume-only information", item_type="education_or_certification", information=information,
                resume_evidence=record_evidence,
                explanation="This education or certification information was not identified in the introduction; the candidate may have chosen not to discuss it.",
            ))

    requirements = _job_skill_requirements(job)
    skill_map = skills_by_name
    required_items = [_requirement_analysis(item, skill_map, "required") for item in requirements["required"]]
    preferred_items = [_requirement_analysis(item, skill_map, "preferred") for item in requirements["preferred"]]
    mentioned_items = [_requirement_analysis(item, skill_map, "mentioned") for item in requirements["mentioned"]]
    unaddressed = [item for item in required_items + preferred_items if not item.supporting_evidence_found]
    jd_relevant_skill_names = {
        canonical(item["name"]).casefold()
        for entries in requirements.values()
        for item in entries
    }
    jd_context_text = " ".join(
        str(_data(item).get("text") or "")
        for bucket in ("responsibilities", "domain_knowledge")
        for item in job.get(bucket) or []
    )
    for skill in find_skills(jd_context_text, source_section="responsibilities"):
        jd_relevant_skill_names.add(canonical(skill.name).casefold())
    additional = [
        item for key, item in skills_by_name.items()
        if key in jd_relevant_skill_names and key not in {canonical(value["name"]).casefold() for value in requirements["required"] + requirements["preferred"]}
    ]
    relevant_requirements = jd_relevant_skill_names

    def relevant_claims(values: list[VideoEvidenceItem]) -> list[VideoEvidenceItem]:
        selected = []
        for item in values:
            transcript_skill_names = {
                canonical(skill.name).casefold()
                for reference in item.evidence
                for skill in find_skills(reference.excerpt, source_section="video_transcript")
            }
            if transcript_skill_names.intersection(relevant_requirements):
                selected.append(item)
        return selected

    job_warnings = []
    if not requirements["required"]:
        job_warnings.append("No mandatory skills were explicitly classified in the structured job analysis; mandatory transcript coverage is unavailable.")
    if not requirements["preferred"]:
        job_warnings.append("No preferred skills were explicitly classified in the structured job analysis; preferred transcript coverage is unavailable.")
    if unaddressed:
        job_warnings.append("Unaddressed requirements mean no supporting mention was found in this introduction; they do not establish that the candidate lacks those skills.")

    verification = []
    if video_only:
        verification.append("Review video-only claims with the candidate and, where appropriate, request supporting examples.")
    if discrepancies:
        verification.append("Review potential discrepancies neutrally with the candidate; differences are not evidence of dishonesty.")
    if not segments or any(item.get("start_seconds") is None for item in segments):
        verification.append("Some transcript evidence could not be linked to a timestamp.")

    all_warnings = warnings + [
        "This deterministic extraction identifies transcript statements only; it does not verify whether a claim is true or establish proficiency.",
        "Information not discussed in a short introduction is not evidence that the candidate lacks that experience or skill.",
    ]
    return VideoIntelligenceAnalysis(
        skills_explicitly_mentioned=[item for item in skills_by_name.values() if item.category in {"Programming Languages", "Machine Learning and AI"}],
        technologies_and_tools=[item for item in skills_by_name.values() if item.category not in {"Programming Languages", "Machine Learning and AI"}],
        relevant_work_experience=work_items,
        internship_experience=internship_items,
        projects_discussed=projects,
        responsibilities=responsibilities,
        achievements_and_outcomes=achievements,
        education_and_certifications=education,
        domain_knowledge=domain_items,
        problem_solving_examples=problem_solving,
        technical_project_details_communicated=technical_details,
        job_relevance=VideoJobRelevance(
            mandatory_requirements=VideoRequirementCoverage(
                requirements_identified=len(required_items),
                requirements_with_transcript_evidence=sum(item.supporting_evidence_found for item in required_items),
                coverage_available=bool(required_items), items=required_items,
            ),
            preferred_requirements=VideoRequirementCoverage(
                requirements_identified=len(preferred_items),
                requirements_with_transcript_evidence=sum(item.supporting_evidence_found for item in preferred_items),
                coverage_available=bool(preferred_items), items=preferred_items,
            ),
            mentioned_requirements=mentioned_items,
            additional_relevant_skills=additional,
            relevant_experience=relevant_claims(work_items + internship_items),
            relevant_projects=relevant_claims(projects),
            unaddressed_requirements=unaddressed,
            warnings=job_warnings,
        ),
        resume_video_consistency=VideoResumeConsistency(
            skills_in_both=consistent_skills,
            projects_in_both=projects_in_both,
            experience_in_both=experiences_in_both,
            video_only_claims=video_only,
            resume_only_information=resume_project_only + resume_experience_only + resume_education_only + [
                VideoConsistencyFinding(
                    label="Resume-only information", item_type="skill", information=_canonical_display(key),
                    resume_evidence=evidence,
                    explanation="This resume skill was not mentioned in the introduction; this does not establish that the candidate lacks it.",
                )
                for key, evidence in resume_skill_evidence.items() if key not in transcript_skills
            ],
            potential_discrepancies=discrepancies,
        ),
        verification_items=verification,
        warnings=list(dict.fromkeys(all_warnings + job_warnings)),
    )
