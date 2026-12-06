"""Job description section detection with mandatory/preferred distinctions."""

from __future__ import annotations

import re


JD_SECTION_ALIASES = {
    "required_skills": {
        "requirements", "required qualifications", "qualifications", "candidate requirements",
        "job requirements", "required skills", "required technical skills", "must have",
        "what we are looking for", "who we are looking for",
    },
    "preferred_skills": {
        "preferred qualifications", "preferred skills", "nice to have", "nice to haves",
        "bonus qualifications", "desired skills", "additional skills",
    },
    "responsibilities": {
        "responsibilities", "job responsibilities", "role responsibilities", "duties",
        "what you will do", "what you will be doing", "key responsibilities",
    },
    "experience": {"experience", "professional experience", "work experience", "experience required", "years of experience"},
    "education": {"education", "educational qualifications", "academic qualifications", "degree requirements"},
    "certifications": {"certifications", "certificates", "licenses"},
    "domain_knowledge": {"domain knowledge", "industry knowledge", "domain experience"},
    "skills": {"skills", "technical skills", "technologies", "technical requirements", "technical competencies"},
}
_ALIAS_TO_SECTION = {
    re.sub(r"[^a-z0-9 ]", "", alias.lower()).strip(): section
    for section, aliases in JD_SECTION_ALIASES.items()
    for alias in aliases
}


def _heading(line: str) -> tuple[str | None, str]:
    clean = re.sub(r"^\s*(?:[•●▪◦*-]|\d+[.)])\s*", "", line).strip()
    possibilities = [clean]
    if ":" in clean:
        possibilities.insert(0, clean.split(":", 1)[0].strip())
    for candidate in possibilities:
        key = re.sub(r"[^a-z0-9 ]", "", candidate.lower()).strip()
        if key in _ALIAS_TO_SECTION:
            inline = clean[len(candidate):].lstrip(" :—–-").strip() if candidate != clean else ""
            return _ALIAS_TO_SECTION[key], inline
    return None, ""


def analyze_jd_sections(job_description: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {key: [] for key in JD_SECTION_ALIASES}
    sections["overview"] = []
    current = "overview"
    for line in (job_description or "").replace("\r", "\n").splitlines():
        section, inline = _heading(line)
        if section:
            current = section
            if inline:
                sections[current].append(inline)
        elif line.strip():
            sections[current].append(line.strip())
    result = {key: "\n".join(value).strip() for key, value in sections.items()}
    # Preserve the original key consumed by the existing semantic matcher.
    result["requirements"] = result["required_skills"]
    return result
