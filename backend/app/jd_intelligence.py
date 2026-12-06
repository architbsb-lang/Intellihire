"""Rule-based structured JD analysis with evidence and requirement context."""

from __future__ import annotations

import re

from .jd_analyzer import analyze_jd_sections
from .analysis_versions import JD_ANALYZER_VERSION, SKILL_CATALOG_VERSION, jd_analysis_source_fingerprint
from .schemas import EvidenceItem, ExperienceRequirement, JobDescriptionIntelligence, JobSkillRequirement
from .skill_extraction import skills_for_jd


_EXPERIENCE = re.compile(
    r"\b(?:(?:at least|minimum of?|more than|over)\s*)?(\d+(?:\.\d+)?)\s*(?:\+|to|[-–])?\s*(\d+(?:\.\d+)?)?\s*(?:years?|yrs?)\b",
    re.I,
)
_DOMAIN_TERMS = (
    "healthcare", "finance", "fintech", "banking", "cybersecurity", "retail", "logistics",
    "recruitment", "education", "manufacturing", "insurance", "telecommunications", "gaming",
)
MAX_STRUCTURED_ITEMS = 200


def _evidence(line: str, section: str) -> EvidenceItem:
    return EvidenceItem(text=line.strip()[:500], source_section=section)


def _lines(value: str) -> list[str]:
    return [re.sub(r"^\s*(?:[•●▪◦*-]|\d+[.)])\s*", "", line).strip() for line in value.splitlines() if line.strip()]


def _title_from_description(description: str, override: str | None) -> str | None:
    if override and override.strip():
        return override.strip()
    for line in _lines(description)[:4]:
        labeled = re.match(r"(?:job\s*)?title\s*[:=-]\s*(.+)", line, re.I)
        if labeled:
            return labeled.group(1).strip()[:200]
        if len(line.split()) <= 9 and re.search(
            r"\b(engineer|developer|scientist|analyst|manager|architect|designer|consultant|specialist|administrator|intern|lead|director|recruiter|technician)\b",
            line,
            re.I,
        ):
            return line[:200]
    return None


def _summary(sections: dict[str, str], description: str, title: str | None) -> str | None:
    overview = _lines(sections.get("overview", ""))
    if title and overview and overview[0].lower() == title.lower():
        overview = overview[1:]
    candidate = " ".join(overview)
    if not candidate:
        candidate = " ".join(_lines(description)[:2])
        if title and candidate.lower().startswith(title.lower()):
            candidate = candidate[len(title):].strip(" :-–—")
    return candidate[:1200] or None


def _experience_requirement(description: str, *, preferred: bool) -> ExperienceRequirement | None:
    for line in _lines(description):
        for match in _EXPERIENCE.finditer(line):
            lower_bound = max(0, match.start() - 55)
            upper_bound = min(len(line), match.end() + 55)
            context = line[lower_bound:upper_bound].lower()
            cues = [
                (cue.start(), "preferred")
                for cue in re.finditer(r"\b(preferred|ideally|desired|nice[- ]to[- ]have|bonus|a plus)\b", context)
            ] + [
                (cue.start(), "required")
                for cue in re.finditer(r"\b(required|must|minimum|at least|essential)\b", context)
            ]
            if not cues:
                continue
            match_position = match.start() - lower_bound
            classification = min(cues, key=lambda cue: abs(cue[0] - match_position))[1]
            if preferred != (classification == "preferred"):
                continue
            low = float(match.group(1))
            high = float(match.group(2)) if match.group(2) else None
            return ExperienceRequirement(
                minimum_years=low,
                maximum_years=high,
                evidence=_evidence(line, "experience"),
            )
    return None


def _dedupe_skills(skills: list[JobSkillRequirement]) -> list[JobSkillRequirement]:
    priority = {"required": 0, "preferred": 1, "mentioned": 2}
    unique: dict[str, JobSkillRequirement] = {}
    for skill in skills:
        existing = unique.get(skill.name)
        if existing is None:
            unique[skill.name] = skill
        else:
            refs = existing.references + [ref for ref in skill.references if ref not in existing.references]
            if priority[skill.requirement_type] < priority[existing.requirement_type]:
                skill.references = refs
                unique[skill.name] = skill
            else:
                existing.references = refs
    return list(unique.values())


def analyze_job_description(description: str, title: str | None = None) -> JobDescriptionIntelligence:
    sections = analyze_jd_sections(description or "")
    warnings: list[str] = []
    if not (description or "").strip():
        warnings.append("No job description text was provided.")
    if len((description or "").splitlines()) > 2_000:
        warnings.append("JD analysis was limited to the first 2,000 lines for safe processing.")
    if not any(sections.get(key) for key in ("required_skills", "preferred_skills", "skills", "experience", "education")):
        warnings.append("No recognized requirements headings were found; requirement classification may be incomplete.")

    all_mentions: list[JobSkillRequirement] = []
    for key, value in sections.items():
        if not value or key == "requirements":
            continue
        classified_section = "requirements" if key == "required_skills" else key
        all_mentions.extend(skills_for_jd(value, source_section=classified_section))
    # Also inspect the raw JD. Section splitting can miss heading-free
    # sentences such as "Candidates must have Python" or mixed paragraphs.
    all_mentions.extend(skills_for_jd(description or ""))
    all_mentions = _dedupe_skills(all_mentions)
    required = [skill for skill in all_mentions if skill.requirement_type == "required"]
    preferred = [skill for skill in all_mentions if skill.requirement_type == "preferred"]
    mentioned = [skill for skill in all_mentions if skill.requirement_type == "mentioned"]

    education_text = "\n".join(sections.get(key, "") for key in ("education", "required_skills", "preferred_skills", "overview"))
    education = [
        _evidence(line, "education") for line in _lines(education_text)
        if re.search(r"\b(bachelor|master|degree|diploma|ph\.?d|B\.?Tech|M\.?Tech|B\.?Sc|M\.?Sc|computer science|equivalent)\b", line, re.I)
    ][:MAX_STRUCTURED_ITEMS]
    cert_lines = _lines(sections.get("certifications", ""))
    cert_text = "\n".join((sections.get("required_skills", ""), sections.get("preferred_skills", ""), sections.get("overview", "")))
    certifications = [_evidence(line, "certifications") for line in cert_lines[:MAX_STRUCTURED_ITEMS]]
    certifications.extend(
        _evidence(line, "certifications") for line in _lines(cert_text)
        if re.search(r"\b(certif(?:ied|ication|ications)|license|licensed)\b", line, re.I)
    )
    if len(certifications) > MAX_STRUCTURED_ITEMS:
        warnings.append("Certification requirements were limited to the first 200 items.")
    certifications = certifications[:MAX_STRUCTURED_ITEMS]
    responsibility_text = sections.get("responsibilities", "")
    responsibility_lines = _lines(responsibility_text)
    responsibilities = [_evidence(line, "responsibilities") for line in responsibility_lines[:MAX_STRUCTURED_ITEMS]]
    if len(responsibility_lines) > MAX_STRUCTURED_ITEMS:
        warnings.append("Responsibilities were limited to the first 200 items.")
    domain_text = sections.get("domain_knowledge", "")
    domains = [_evidence(line, "domain_knowledge") for line in _lines(domain_text)[:MAX_STRUCTURED_ITEMS]]
    if not domains:
        for line in _lines(description or ""):
            if re.search(r"\b(domain knowledge|industry knowledge|experience in|background in)\b", line, re.I) and any(term in line.lower() for term in _DOMAIN_TERMS):
                domains.append(_evidence(line, "domain_knowledge"))

    job_title = _title_from_description(description or "", title)
    title_line = next((line for line in _lines(description or "") if job_title and job_title.lower() in line.lower()), job_title)
    if job_title is None:
        warnings.append("Job title could not be identified from the supplied text.")
    if not required:
        warnings.append("No requirements were confidently identified as mandatory; skill mentions remain unclassified or preferred.")
    if mentioned:
        warnings.append("Some technical skills were mentioned without clear required or preferred language and remain unclassified.")

    def categorized(category: str) -> list[JobSkillRequirement]:
        return [item for item in required if item.category == category]

    return JobDescriptionIntelligence(
        job_title=job_title,
        job_title_evidence=_evidence(title_line, "job_title") if title_line else None,
        summary=_summary(sections, description or "", job_title),
        required_skills=required,
        preferred_skills=preferred,
        mentioned_skills=mentioned,
        required_programming_languages=categorized("Programming Languages"),
        required_frameworks_libraries=categorized("Frameworks and Libraries"),
        database_requirements=categorized("Databases"),
        cloud_devops_requirements=categorized("Cloud and DevOps"),
        minimum_experience=_experience_requirement(description or "", preferred=False),
        preferred_experience=_experience_requirement(description or "", preferred=True),
        education_requirements=education,
        certifications=certifications,
        responsibilities=responsibilities,
        domain_knowledge=domains,
        extraction_warnings=list(dict.fromkeys(warnings)),
        analysis_versions={"jd_analyzer": JD_ANALYZER_VERSION, "skill_catalog": SKILL_CATALOG_VERSION},
        analysis_source_fingerprint=jd_analysis_source_fingerprint(title or "", description or ""),
    )
