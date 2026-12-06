"""Evidence-based skill coverage; unknown and ambiguous JD mentions stay unclassified."""
from __future__ import annotations

import re
from typing import Any

from .schemas import EvidenceItem, SkillMatchDetail, UnclassifiedSkill
from .skill_extraction import SKILL_CATALOG


def _data(value: Any) -> dict:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if hasattr(value, "dict"):
        return value.dict(exclude_none=True)
    return value if isinstance(value, dict) else {}


def canonical(name: str) -> str:
    key = re.sub(r"[^a-z0-9+#.]", "", name.casefold())
    for skill, (_, aliases) in SKILL_CATALOG.items():
        if key in {re.sub(r"[^a-z0-9+#.]", "", x.casefold()) for x in (skill, *aliases)}:
            return skill
    return re.sub(r"\s+", " ", name.strip())


def _evidence(skill: dict) -> list[EvidenceItem]:
    refs = skill.get("references") or []
    if not refs and skill.get("text"):
        refs = [{"text": skill["text"], "source_section": skill.get("source_section"), "start_offset": skill.get("start_offset"), "end_offset": skill.get("end_offset")}]
    result = []
    for ref in refs:
        try:
            result.append(EvidenceItem.model_validate(ref))
        except AttributeError:
            result.append(EvidenceItem.parse_obj(ref))
    return result


def match_skills(resume: Any, job: Any) -> dict:
    resume_data, job_data = _data(resume), _data(job)
    candidate: dict[str, dict] = {}
    unclassified: list[UnclassifiedSkill] = []
    for category, skills in (resume_data.get("technical_skills") or {}).items():
        for item in skills or []:
            skill = _data(item)
            name = skill.get("name") or ""
            if not name:
                continue
            key = canonical(name).casefold()
            classification = skill.get("classification", "mentioned")
            ev = _evidence(skill)
            if classification == "mentioned" or not ev:
                unclassified.append(UnclassifiedSkill(skill_name=canonical(name), source="resume", evidence=ev, reason="Resume mention is ambiguous or lacks supporting evidence."))
                continue
            if key not in candidate:
                candidate[key] = {"name": canonical(name), "category": skill.get("category") or category, "classification": classification, "evidence": ev}
            else:
                candidate[key]["evidence"] = list({e.model_dump_json(): e for e in candidate[key]["evidence"] + ev}.values())

    warnings = list(job_data.get("extraction_warnings") or [])
    requirements: dict[str, dict] = {}
    for bucket, default_type in (("required_skills", "required"), ("preferred_skills", "preferred"), ("mentioned_skills", "mentioned")):
        for item in job_data.get(bucket) or []:
            skill = _data(item)
            name = skill.get("name") or ""
            if not name:
                continue
            kind = skill.get("requirement_type", default_type)
            key = canonical(name).casefold()
            ev = _evidence(skill)
            if kind == "mentioned":
                if key not in requirements:
                    unclassified.append(UnclassifiedSkill(skill_name=canonical(name), source="job_description", evidence=ev, reason="JD evidence does not clearly establish a required or preferred classification."))
                continue
            if key in requirements:
                if kind == "required":
                    requirements[key].update({"name": canonical(name), "kind": kind, "category": skill.get("category"), "evidence": ev})
                continue
            requirements[key] = {"name": canonical(name), "kind": kind, "category": skill.get("category"), "evidence": ev}

    unique_unclassified = {}
    for item in unclassified:
        key = (item.source, canonical(item.skill_name).casefold())
        unique_unclassified.setdefault(key, item)
    unclassified = list(unique_unclassified.values())

    matched_required, missing_required, matched_preferred, missing_preferred, other = [], [], [], [], []
    details = []
    for key, req in requirements.items():
        cand = candidate.get(key)
        detail = SkillMatchDetail(skill_name=req["name"], category=req.get("category"), requirement_type=req["kind"], matched=bool(cand), candidate_has_evidence=bool(cand), resume_classification=cand["classification"] if cand else None, resume_evidence=cand["evidence"] if cand else [], job_evidence=req["evidence"], note="Evidence indicates a mention; proficiency is not inferred." if cand else None)
        details.append(detail)
        if req["kind"] == "required":
            (matched_required if cand else missing_required).append(detail)
        else:
            (matched_preferred if cand else missing_preferred).append(detail)
    mentioned_job = {_canonical_key(_data(x).get("name", "")) for x in job_data.get("mentioned_skills") or []}
    for key, cand in candidate.items():
        if key in mentioned_job and key not in requirements:
            other.append(SkillMatchDetail(skill_name=cand["name"], category=cand["category"], requirement_type="mentioned", matched=True, candidate_has_evidence=True, resume_classification=cand["classification"], resume_evidence=cand["evidence"], note="Mentioned in JD without a confident requirement classification."))
    req_count = len(matched_required) + len(missing_required)
    pref_count = len(matched_preferred) + len(missing_preferred)
    if req_count == 0:
        warnings.append("No confidently classified mandatory skills were available; mandatory coverage is 0%.")
    if pref_count == 0:
        warnings.append("No confidently classified preferred skills were available; preferred coverage is 0%.")
    if not requirements:
        warnings.append("JD parser did not identify confidently classified skill requirements.")
    return {
        "mandatory_skill_coverage": round(100 * len(matched_required) / req_count, 2) if req_count else 0.0,
        "preferred_skill_coverage": round(100 * len(matched_preferred) / pref_count, 2) if pref_count else 0.0,
        "matched_mandatory_skills": matched_required, "missing_mandatory_skills": missing_required,
        "matched_preferred_skills": matched_preferred, "missing_preferred_skills": missing_preferred,
        "other_matching_skills": other, "unclassified_skills": unclassified,
        "matching_evidence": details, "warnings": list(dict.fromkeys(warnings)),
    }


def _canonical_key(name: str) -> str:
    return canonical(name).casefold()
