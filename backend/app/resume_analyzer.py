"""Resume section detection and structured, evidence-backed extraction."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

from .schemas import (
    EducationRecord,
    EvidenceItem,
    ProjectRecord,
    ResumeContact,
    ResumeIntelligence,
    WorkExperienceRecord,
)
from .analysis_versions import RESUME_ANALYZER_VERSION, SKILL_CATALOG_VERSION, resume_analysis_source_fingerprint
from .skill_extraction import find_skills, group_skills


SECTION_ALIASES = {
    "professional_summary": {
        "summary", "professional summary", "professional profile", "profile",
        "career summary", "career profile", "about me", "objective", "career objective",
    },
    "education": {
        "education", "educational background", "academic background", "academic qualifications",
        "academic qualification", "academic history", "degrees",
    },
    "work_experience": {
        "experience", "work experience", "professional experience", "work history",
        "employment history", "professional background", "internship experience", "internships",
    },
    "technical_skills": {
        "skills", "technical skills", "core skills", "key skills", "technologies",
        "technical competencies", "technical expertise", "technical skills and soft skills",
        "tools and technologies",
    },
    "soft_skills": {"soft skills", "interpersonal skills", "personal skills"},
    "projects": {"projects", "academic projects", "personal projects", "technical projects", "project experience"},
    "certifications": {"certifications", "certificates", "licenses", "courses and certifications", "training and certifications"},
    "achievements": {"achievements", "awards", "honors", "accomplishments", "extracurricular achievements"},
    "publications": {"publications", "research publications", "papers", "selected publications"},
}

_ALIAS_TO_SECTION = {
    re.sub(r"[^a-z0-9 ]", "", alias.lower()).strip(): section
    for section, aliases in SECTION_ALIASES.items()
    for alias in aliases
}
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d ().-]{7,}\d)(?!\w)")
_YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")
_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_DATE = re.compile(rf"\b(?P<start>(?:{_MONTH}\s+)?(?:19|20)\d{{2}})\s*(?:-|–|—|to)\s*(?P<end>Present|Current|Now|(?:{_MONTH}\s+)?(?:19|20)\d{{2}})\b", re.I)
_DEGREE = re.compile(r"\b(Ph\.?D\.?|Doctorate|M\.?S\.?|M\.?Sc\.?|M\.?Tech\.?|M\.?E\.?|MBA|B\.?S\.?|B\.?Sc\.?|B\.?Tech\.?|B\.?E\.?|BCA|MCA|Associate(?:['’]s)? degree|Bachelor(?:['’]s)? degree|Master(?:['’]s)? degree)\b", re.I)
_GRADE = re.compile(r"\b(?:CGPA|GPA)\s*[:=-]?\s*(\d(?:\.\d{1,2})?)(?:\s*/\s*(\d+(?:\.\d+)?))?|\b(\d{1,3}(?:\.\d{1,2})?)\s*%")
_BULLET = re.compile(r"^\s*(?:[•●▪◦*-]|\d+[.)])\s*")
MAX_STRUCTURED_RECORDS = 100


def _normalize_heading(value: str) -> str:
    # Treat decorative Unicode symbols and punctuation as separators, fold
    # compatibility characters/diacritics, and collapse layout whitespace.
    decomposed = unicodedata.normalize("NFKD", value).casefold()
    ascii_text = "".join(
        character for character in decomposed
        if not unicodedata.category(character).startswith("M")
    )
    ascii_text = ascii_text.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", " ", ascii_text).strip()


def _compact_heading(value: str) -> str:
    return re.sub(r"\s+", "", value)


_COMPACT_ALIAS_TO_SECTION: dict[str, str | None] = {}
for _section, _aliases in SECTION_ALIASES.items():
    for _alias in _aliases:
        _key = _compact_heading(_normalize_heading(_alias))
        if _key in _COMPACT_ALIAS_TO_SECTION and _COMPACT_ALIAS_TO_SECTION[_key] != _section:
            _COMPACT_ALIAS_TO_SECTION[_key] = None
        else:
            _COMPACT_ALIAS_TO_SECTION[_key] = _section


def _heading_from_line(line: str) -> tuple[str | None, str]:
    cleaned = _BULLET.sub("", line).strip()
    candidates = [cleaned]
    if ":" in cleaned:
        candidates.insert(0, cleaned.split(":", 1)[0].strip())
    for candidate in candidates:
        normalized = _normalize_heading(candidate)
        section = _ALIAS_TO_SECTION.get(normalized)
        if section is None:
            section = _COMPACT_ALIAS_TO_SECTION.get(_compact_heading(normalized))
        if section:
            inline = cleaned[len(candidate):].lstrip(" :—–-").strip() if candidate != cleaned else ""
            return section, inline
    return None, ""


def split_resume_sections(resume_text: str) -> tuple[dict[str, str], list[dict[str, object]]]:
    """Split at recognized standalone headings, retaining line and offset evidence."""
    sections: dict[str, list[str]] = defaultdict(list)
    segments: list[dict[str, object]] = []
    if not resume_text:
        return {}, []
    text = resume_text.replace("\r\n", "\n").replace("\r", "\n")
    current = "contact"
    offset = 0
    current_start = 0
    current_lines: list[str] = []

    def flush(end_offset: int) -> None:
        nonlocal current_lines, current_start
        content = "\n".join(current_lines).strip()
        if content:
            sections[current].append(content)
            segments.append({"section": current, "text": content, "start": current_start, "end": end_offset})
        current_lines = []

    for line in text.splitlines(keepends=True):
        raw = line.rstrip("\n")
        section, inline = _heading_from_line(raw)
        if section:
            flush(offset)
            current = section
            current_start = offset
            current_lines = [inline] if inline else []
        else:
            if not current_lines:
                current_start = offset
            current_lines.append(raw)
        offset += len(line)
    flush(len(text))
    return {key: "\n\n".join(value for value in values if value) for key, values in sections.items()}, segments


def analyze_resume_sections(resume_text: str) -> dict[str, str]:
    """Compatibility interface used by the original resume section analyzer."""
    sections, _ = split_resume_sections(resume_text)
    return {
        "skills": sections.get("technical_skills", ""),
        "experience": sections.get("work_experience", ""),
        "projects": sections.get("projects", ""),
        "education": sections.get("education", ""),
        "certifications": sections.get("certifications", ""),
        "professional_summary": sections.get("professional_summary", ""),
        "soft_skills": sections.get("soft_skills", ""),
        "achievements": sections.get("achievements", ""),
        "publications": sections.get("publications", ""),
        "contact": sections.get("contact", ""),
    }


def _evidence(text: str, section: str | None = None, offset: int | None = None) -> EvidenceItem:
    return EvidenceItem(text=text.strip()[:500], source_section=section, start_offset=offset)


def _nonempty_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _name_from_header(header: str) -> str | None:
    for line in _nonempty_lines(header)[:5]:
        if _EMAIL.search(line) or _PHONE.search(line) or len(line) > 80:
            continue
        if re.fullmatch(r"[A-Za-z][A-Za-z .'-]{1,70}", line) and 1 <= len(line.split()) <= 5:
            if line.lower() not in {"resume", "curriculum vitae"} and not re.search(
                r"\b(engineer|developer|scientist|analyst|manager|architect|designer|consultant|specialist|administrator|intern|lead|director)\b",
                line,
                re.I,
            ):
                return line
    return None


def _extract_education(text: str) -> list[EducationRecord]:
    lines = _nonempty_lines(text)
    if not lines:
        return []
    # Keep each degree-bearing line with adjacent institution/date lines, without
    # inventing a record when the section contains no education cues.
    records: list[EducationRecord] = []
    groups: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if _DEGREE.search(line) and current:
            groups.append(current)
            current = []
        current.append(line)
    if current:
        groups.append(current)
    for group in groups[:MAX_STRUCTURED_RECORDS]:
        evidence_text = "\n".join(group)
        degree_match = _DEGREE.search(evidence_text)
        year_matches = [int(value) for value in _YEAR.findall(evidence_text)]
        grade_match = _GRADE.search(evidence_text)
        institution = None
        for line in group:
            institution_match = re.search(
                r"((?:[A-Z][A-Za-z.'-]*\s+){0,6}(?:University|College|Institute|School|Polytechnic)(?:\s+of\s+[A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,3})?)",
                line,
            )
            if institution_match:
                institution = institution_match.group(1).strip()
                break
        specialization = None
        if degree_match:
            tail = evidence_text[degree_match.end():].splitlines()[0]
            specialization_match = re.search(r"\b(?:in|of|major(?:ing)? in|speciali[sz]ation in)\s+([^,;|]+)", tail, re.I)
            if specialization_match:
                specialization = specialization_match.group(1).strip(" .-")[:120] or None
            else:
                direct_major = re.match(r"[\s,:|–—-]+([A-Za-z][A-Za-z &/.-]{2,80})", tail)
                if direct_major:
                    specialization = direct_major.group(1).strip(" .-") or None
        grade = None
        if grade_match:
            grade = grade_match.group(0).strip()
        records.append(EducationRecord(
            degree=degree_match.group(0) if degree_match else None,
            specialization=specialization,
            institution=institution,
            start_year=min(year_matches) if len(year_matches) > 1 else None,
            graduation_year=max(year_matches) if year_matches else None,
            grade=grade,
            evidence=[_evidence(line, "education") for line in group],
        ))
    return records


def _entry_blocks(text: str) -> list[list[str]]:
    lines = [line.strip() for line in text.splitlines()]
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if not line:
            if current:
                blocks.append(current)
                current = []
            continue
        date_line = bool(_DATE.search(line))
        if date_line and current and any(_DATE.search(item) for item in current):
            blocks.append(current)
            current = []
        current.append(line)
    if current:
        blocks.append(current)
    return blocks


def _date_parts(entry: str) -> tuple[str | None, str | None, int | None]:
    match = _DATE.search(entry)
    if not match:
        return None, None, None
    start_text, end_text = match.group("start").strip(), match.group("end").strip()
    month_numbers = {name.lower()[:3]: index for index, name in enumerate(
        ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"), 1
    )}

    def parse(value: str) -> tuple[int, int] | None:
        parts = value.lower().split()
        year = int(parts[-1])
        month = month_numbers.get(parts[0][:3], 1) if len(parts) > 1 else 1
        return year, month

    start = parse(start_text)
    current_role = end_text.lower() in {"present", "current", "now"}
    end = None if current_role else parse(end_text)
    duration = None
    if start and current_role:
        from datetime import date

        today = date.today()
        duration = max(0, (today.year - start[0]) * 12 + today.month - start[1])
    elif start and end:
        duration = max(0, (end[0] - start[0]) * 12 + end[1] - start[1])
    return start_text, end_text, duration


def _extract_experience(text: str) -> list[WorkExperienceRecord]:
    records: list[WorkExperienceRecord] = []
    for block in _entry_blocks(text)[:MAX_STRUCTURED_RECORDS]:
        joined = "\n".join(block)
        date_start, date_end, duration = _date_parts(joined)
        heading = block[0]
        heading_without_date = _DATE.sub("", heading).strip(" |,–—-")
        parts = [part.strip() for part in re.split(r"\s+\|\s+|\s+at\s+|\s+[-–—]\s+", heading_without_date, maxsplit=1, flags=re.I)]
        job_title = parts[0] if parts and len(parts[0]) <= 100 else None
        company = parts[1].strip(" |,–—-") if len(parts) > 1 and len(parts[1]) <= 120 else None
        if not company:
            company_match = re.search(r"\b(?:at|@)\s+([^,|]+)", heading_without_date, re.I)
            company = company_match.group(1).strip() if company_match else None
        internship = bool(re.search(r"\b(intern(?:ship)?|co-op|trainee)\b", joined, re.I))
        skill_evidence = find_skills(joined, source_section="work_experience")
        responsibilities = [
            _evidence(_BULLET.sub("", line), "work_experience")
            for line in block[1:]
            if line.strip() and not _DATE.fullmatch(line.strip())
        ]
        records.append(WorkExperienceRecord(
            company=company,
            job_title=job_title,
            start_date=date_start,
            end_date=date_end,
            duration_months=duration,
            duration_evidence=f"Explicit date range: {date_start} – {date_end}" if duration is not None else None,
            experience_type="internship" if internship else "employment" if date_start or company else "unknown",
            responsibilities=responsibilities,
            technologies=skill_evidence,
            evidence=[_evidence(line, "work_experience") for line in block],
        ))
    return records


def _extract_projects(text: str) -> list[ProjectRecord]:
    projects: list[ProjectRecord] = []
    for block in _entry_blocks(text)[:MAX_STRUCTURED_RECORDS]:
        if not block:
            continue
        joined = "\n".join(block)
        first = block[0]
        title = re.split(r"\s+[|:—–]\s+", first, maxsplit=1)[0].strip(" :-")[:160] or None
        role_match = re.search(r"\brole\s*[:=-]\s*([^\n|;]+)", joined, re.I)
        skills = find_skills(joined, source_section="projects")
        outcomes = [
            _evidence(line, "projects") for line in block
            if re.search(r"\b\d+(?:\.\d+)?\s*(?:%|\b(?:x|users?|requests?|ms|seconds?|hours?|days?)\b)", line, re.I)
        ]
        description = " ".join(block[1:]).strip() or None
        projects.append(ProjectRecord(
            title=title,
            description=description,
            technologies=skills,
            role=role_match.group(1).strip() if role_match else None,
            relevant_skills=skills,
            outcomes=outcomes,
            evidence=[_evidence(line, "projects") for line in block],
        ))
    return projects


def analyze_resume_intelligence(resume_text: str, extraction_warnings: list[str] | None = None) -> ResumeIntelligence:
    sections, segments = split_resume_sections(resume_text or "")
    warnings = list(extraction_warnings or [])
    if not (resume_text or "").strip():
        warnings.append("No text was extracted from the resume.")
    if len(segments) <= 1:
        warnings.append("No recognized section headings were found; some structured fields may be unavailable.")
    header = sections.get("contact", "")
    first_heading = min((int(segment["start"]) for segment in segments if segment["section"] != "contact"), default=len(resume_text or ""))
    header = (resume_text or "")[:first_heading]
    email_match = _EMAIL.search(resume_text or "")
    phone_match = _PHONE.search(header)
    skills: list = []
    for section_name, content in sections.items():
        skills.extend(find_skills(content, source_section=section_name))
    deduped = {}
    rank = {"explicit": 0, "inferred": 1, "mentioned": 2}
    for skill in skills:
        existing = deduped.get(skill.name)
        if existing is None:
            deduped[skill.name] = skill
        else:
            references = existing.references + [ref for ref in skill.references if ref not in existing.references]
            if rank[skill.classification] < rank[existing.classification]:
                skill.references = references
                deduped[skill.name] = skill
            else:
                existing.references = references
    summary = sections.get("professional_summary", "").strip()
    if not summary:
        warnings.append("No professional summary heading or summary text was identified.")
    for wanted in ("education", "work_experience", "technical_skills", "projects"):
        if not sections.get(wanted):
            warnings.append(f"No {wanted.replace('_', ' ')} section was identified.")
    if any(len(_entry_blocks(sections.get(key, ""))) > MAX_STRUCTURED_RECORDS for key in ("work_experience", "projects")):
        warnings.append("Work and project records were limited to the first 100 entries per section.")
    if any(len(_nonempty_lines(sections.get(key, ""))) > MAX_STRUCTURED_RECORDS for key in ("education", "soft_skills", "certifications", "achievements", "publications")):
        warnings.append("Some resume section entries were limited to the first 100 items.")
    soft = [
        _evidence(line, "soft_skills")
        for line in _nonempty_lines(sections.get("soft_skills", ""))[:MAX_STRUCTURED_RECORDS]
    ]
    candidate_name = _name_from_header(header)
    candidate_name_offset = header.find(candidate_name) if candidate_name else -1
    email_value = email_match.group(0) if email_match else None
    phone_value = phone_match.group(0).strip() if phone_match else None
    return ResumeIntelligence(
        candidate_name=candidate_name,
        candidate_name_evidence=_evidence(candidate_name, "contact", candidate_name_offset) if candidate_name else None,
        contact=ResumeContact(
            email=email_value,
            phone=phone_value,
            email_evidence=_evidence(email_value, "contact", (resume_text or "").find(email_value)) if email_value else None,
            phone_evidence=_evidence(phone_value, "contact", header.find(phone_value)) if phone_value else None,
        ),
        professional_summary=_evidence(summary, "professional_summary") if summary else None,
        education=_extract_education(sections.get("education", "")),
        work_experience=_extract_experience(sections.get("work_experience", "")),
        technical_skills=group_skills(list(deduped.values())),
        soft_skills=soft,
        projects=_extract_projects(sections.get("projects", "")),
        certifications=[_evidence(line, "certifications") for line in _nonempty_lines(sections.get("certifications", ""))[:MAX_STRUCTURED_RECORDS]],
        achievements=[_evidence(line, "achievements") for line in _nonempty_lines(sections.get("achievements", ""))[:MAX_STRUCTURED_RECORDS]],
        publications=[_evidence(line, "publications") for line in _nonempty_lines(sections.get("publications", ""))[:MAX_STRUCTURED_RECORDS]],
        extraction_warnings=list(dict.fromkeys(warnings)),
        analysis_versions={"resume_analyzer": RESUME_ANALYZER_VERSION, "skill_catalog": SKILL_CATALOG_VERSION},
        analysis_source_fingerprint=resume_analysis_source_fingerprint(resume_text or ""),
    )
