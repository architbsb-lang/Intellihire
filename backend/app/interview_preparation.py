"""Evidence-grounded, on-demand candidate interview preparation."""

from __future__ import annotations

import json
import logging
import re
import unicodedata

from .recruiter_assistant import (
    AssistantProviderError,
    OpenAICompatibleProvider,
    _SENSITIVE_EVIDENCE_RE,
    _clean_text,
    _flatten_professional,
    _provider_configuration,
    _relevant_raw_resume_lines,
    _tokens,
)

QUESTION_CATEGORIES = (
    "technical",
    "conceptual",
    "practical_problem_solving",
    "project_based",
    "resume_specific",
    "behavioral_professional",
)
DIFFICULTIES = {"foundational", "intermediate", "advanced"}
_GROQ_STRICT_JSON_MODELS = {
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "meta-models/muse-spark-open",
}
_GROQ_JSON_OBJECT_MODEL = "openai/gpt-oss-20b"
MAX_PREPARATION_EVIDENCE = 60
_JSON_FENCE_RE = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.IGNORECASE | re.DOTALL)
logger = logging.getLogger(__name__)
MAX_PREPARATION_CONTEXT_CHARS = 18_000
MAX_RESUME_EVIDENCE_ITEMS = 24
MAX_JOB_EVIDENCE_ITEMS = 35
MAX_RESUME_EVIDENCE_CHARS = 8_000
MAX_JOB_EVIDENCE_CHARS = 9_500
MAX_OTHER_EVIDENCE_CHARS = 500
MAX_RAW_JOB_DESCRIPTION_ITEMS = 12
MAX_STRUCTURED_JOB_ITEMS = 23
MAX_RAW_JOB_DESCRIPTION_CHARS = 5_000
MAX_STRUCTURED_JOB_CHARS = 4_500
INTERVIEW_PREPARATION_SYSTEM_MESSAGE = (
    "Generate useful interview practice questions using only the supplied resume and job evidence. "
    "Return one valid JSON object and no other text: "
    '{"questions":[{"question":"...","category":"technical|conceptual|practical_problem_solving|'
    'project_based|resume_specific|behavioral_professional","difficulty":"foundational|intermediate|advanced",'
    '"why_relevant":"...","answer_guidance":"...","source_ids":["P0001"]}]}. '
    "Each question must contain exactly these six properties, with non-empty strings for question, why_relevant, "
    "answer_guidance, supported category and difficulty, and a non-empty source_ids array containing only exact "
    "supplied IDs. Return 1 to 4 distinct job-relevant questions; use only categories supported by evidence. Cite "
    "evidence for each question. Do not claim undocumented qualifications, project, production, or professional "
    "experience. Do not encourage fabrication. If relevant experience is absent, ask about conceptual understanding "
    "or a proposed approach, and explicitly frame scenarios as hypothetical. Keep behavioral questions job-relevant. "
    "Do not infer personal or protected traits. Do not introduce specific named entities such as employers, projects, "
    "datasets, tables, or systems unless they appear in supplied evidence; explicitly label any unsupported scenario "
    "as hypothetical."
)


class InterviewPreparationInputError(ValueError):
    """Required professional source material is unavailable."""


def _normalize_job_description(value: str | None) -> str:
    """Normalize spacing and invisible formatting without changing the source meaning."""
    if not isinstance(value, str):
        return ""
    normalized = unicodedata.normalize("NFKC", value).replace("\u200b", " ").replace("\ufeff", " ")
    lines = [" ".join(line.split()) for line in normalized.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def build_interview_evidence(
    *,
    resume_analysis: dict | None,
    resume_text: str | None,
    job_analysis: dict | None,
    job_title: str | None,
    job_description: str | None,
    resume_analysis_current: bool,
    job_analysis_current: bool,
    matching_skill_gaps: list[str] | None = None,
) -> tuple[list[dict], list[str]]:
    """Build a small, PII-minimized evidence set from professional source fields."""
    normalized_job_description = _normalize_job_description(job_description)
    structured_job_keys = (
        "summary", "required_skills", "preferred_skills", "responsibilities",
        "minimum_experience", "preferred_experience", "education_requirements",
        "certifications", "domain_knowledge", "mentioned_skills",
    )
    jd_sections = (
        {key: job_analysis.get(key) for key in structured_job_keys if job_analysis.get(key)}
        if job_analysis_current and isinstance(job_analysis, dict)
        else {}
    )
    structured_job_evidence = []
    # The shared professional-field flattener intentionally omits dictionary
    # keys named "name" to protect candidate names. In JD skill records, that
    # key is the canonical requirement and must be mapped explicitly.
    for requirement_key, label in (
        ("required_skills", "Required skill"),
        ("preferred_skills", "Preferred skill"),
        ("mentioned_skills", "Other mentioned skill"),
    ):
        requirements = jd_sections.get(requirement_key)
        if not isinstance(requirements, list):
            continue
        for requirement in requirements:
            if not isinstance(requirement, dict):
                continue
            skill_name = next((
                requirement.get(field)
                for field in ("name", "skill_name", "canonical_name")
                if isinstance(requirement.get(field), str) and requirement[field].strip()
            ), None)
            if isinstance(skill_name, str) and not _SENSITIVE_EVIDENCE_RE.search(skill_name):
                structured_job_evidence.append((f"Job requirements · {label}", skill_name.strip()))

    structured_job_evidence.extend([
        (section, value)
        for section, value in _flatten_professional(jd_sections, "Job requirements")
        if value and not _SENSITIVE_EVIDENCE_RE.search(value)
    ])
    has_current_job_analysis = bool(structured_job_evidence)
    has_usable_description = bool(normalized_job_description and any(char.isalnum() for char in normalized_job_description))
    if not has_usable_description and not has_current_job_analysis:
        # A title alone is too little context to generate job-specific questions.
        raise InterviewPreparationInputError(
            "Usable job requirements are missing. Ask the recruiter to update the job description "
            "and reanalyze it before generating interview questions."
        )

    evidence: list[dict] = []
    warnings: list[str] = []
    seen: set[tuple[str, str]] = set()
    source_counts: dict[str, int] = {}
    source_char_counts: dict[str, int] = {}

    def add(source_type: str, section: str, value: object) -> None:
        if len(evidence) >= MAX_PREPARATION_EVIDENCE:
            return
        item_limit = {
            "resume": MAX_RESUME_EVIDENCE_ITEMS,
            "job_description": MAX_JOB_EVIDENCE_ITEMS,
        }.get(source_type, MAX_PREPARATION_EVIDENCE)
        char_limit = {
            "resume": MAX_RESUME_EVIDENCE_CHARS,
            "job_description": MAX_JOB_EVIDENCE_CHARS,
        }.get(source_type, MAX_OTHER_EVIDENCE_CHARS)
        section_limit = item_limit
        section_char_limit = char_limit
        if source_type == "job_description" and section == "Current job description":
            section_limit = MAX_RAW_JOB_DESCRIPTION_ITEMS
            section_char_limit = MAX_RAW_JOB_DESCRIPTION_CHARS
        elif source_type == "job_description":
            section_limit = MAX_STRUCTURED_JOB_ITEMS
            section_char_limit = MAX_STRUCTURED_JOB_CHARS
        if source_counts.get(source_type, 0) >= item_limit:
            return
        if source_counts.get(f"{source_type}:{section}", 0) >= section_limit:
            return
        excerpt = _clean_text(value, limit=900)
        if not excerpt or _SENSITIVE_EVIDENCE_RE.search(excerpt):
            return
        if source_char_counts.get(source_type, 0) + len(excerpt) > char_limit:
            return
        if source_char_counts.get(f"{source_type}:{section}", 0) + len(excerpt) > section_char_limit:
            return
        key = (source_type, excerpt.casefold())
        if key in seen:
            return
        seen.add(key)
        source_counts[source_type] = source_counts.get(source_type, 0) + 1
        source_char_counts[source_type] = source_char_counts.get(source_type, 0) + len(excerpt)
        source_counts[f"{source_type}:{section}"] = source_counts.get(f"{source_type}:{section}", 0) + 1
        source_char_counts[f"{source_type}:{section}"] = source_char_counts.get(f"{source_type}:{section}", 0) + len(excerpt)
        evidence.append({
            "source_id": f"P{len(evidence) + 1:04d}",
            "source_type": source_type,
            "section": section,
            "excerpt": excerpt,
        })

    if resume_analysis_current and isinstance(resume_analysis, dict):
        resume_sections = {
            key: resume_analysis.get(key)
            for key in (
                "professional_summary", "education", "work_experience", "technical_skills",
                "projects", "certifications", "achievements", "publications",
            )
            if resume_analysis.get(key)
        }
        for section, value in _flatten_professional(resume_sections, "Resume"):
            add("resume", section, value)
        skills_by_category = resume_analysis.get("technical_skills") or {}
        if isinstance(skills_by_category, dict):
            for category, skills in skills_by_category.items():
                if not isinstance(skills, list):
                    continue
                for skill in skills:
                    if not isinstance(skill, dict):
                        continue
                    skill_name = skill.get("name") or skill.get("skill_name")
                    if isinstance(skill_name, str) and skill_name.strip():
                        add("resume", f"Technical skills · {category}", skill_name)
                    evidence_items = skill.get("evidence") or []
                    if isinstance(evidence_items, list):
                        for evidence_item in evidence_items:
                            if isinstance(evidence_item, dict) and isinstance(evidence_item.get("text"), str):
                                add("resume", f"Skill evidence · {category}", evidence_item["text"])
    elif resume_analysis:
        warnings.append("Saved resume analysis is outdated and was excluded; current extracted resume text was used where relevant.")
    else:
        warnings.append("Structured resume analysis is unavailable; questions use extracted resume text where available.")

    job_terms = _tokens(f"{job_title or ''} {normalized_job_description}")
    for line in _relevant_raw_resume_lines(resume_text or "", job_terms, job_terms):
        add("resume", "Extracted resume text", line)

    if job_title:
        add("job_description", "Job title", job_title)
    for paragraph in normalized_job_description.splitlines():
        if paragraph:
            add("job_description", "Current job description", paragraph)
    if has_current_job_analysis:
        for section, value in structured_job_evidence:
            add("job_description", section, value)
    elif job_analysis:
        warnings.append("Saved job analysis is outdated and was excluded; the current job description was used.")
    else:
        warnings.append("Structured job analysis is unavailable; questions use the current job description.")
    if matching_skill_gaps:
        add("saved_skill_gaps", "Current matching skill gaps", matching_skill_gaps)

    if not any(item["source_type"] == "resume" for item in evidence):
        raise InterviewPreparationInputError("Usable resume information is not available. Upload or update your resume before generating questions.")
    if not any(item["source_type"] == "job_description" for item in evidence):
        raise InterviewPreparationInputError(
            "The job description contains no usable job-related text. Ask the recruiter to review and update it."
        )

    bounded: list[dict] = []
    total_chars = 0
    for item in evidence:
        if total_chars + len(item["excerpt"]) > MAX_PREPARATION_CONTEXT_CHARS:
            break
        bounded.append(item)
        total_chars += len(item["excerpt"])
    return bounded, warnings


_CATEGORY_ALIASES = {
    "practical": "practical_problem_solving",
    "problem_solving": "practical_problem_solving",
    "practical_problem": "practical_problem_solving",
    "project": "project_based",
    "projects": "project_based",
    "resume": "resume_specific",
    "resume_based": "resume_specific",
    "behavioral": "behavioral_professional",
    "behavioural": "behavioral_professional",
    "behavioural_professional": "behavioral_professional",
    "professional_behavioral": "behavioral_professional",
    "concept": "conceptual",
}
_DIFFICULTY_ALIASES = {
    "easy": "foundational",
    "basic": "foundational",
    "beginner": "foundational",
    "medium": "intermediate",
    "moderate": "intermediate",
    "mid": "intermediate",
    "hard": "advanced",
    "difficult": "advanced",
    "expert": "advanced",
}


def _reject_question_response(category: str, message: str) -> None:
    # The category is a fixed internal label; never include provider text here.
    logger.warning("Interview preparation response rejected: category=%s", category)
    raise AssistantProviderError(message, failure_category=category)


def _decode_question_json(content: str):
    text = content.strip().lstrip("\ufeff").strip()
    fenced = _JSON_FENCE_RE.fullmatch(text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        pass

    # Some models add a short preamble or closing sentence. Find a complete
    # JSON object without treating braces inside quoted strings as delimiters.
    incomplete_candidate = False
    for start, char in enumerate(text):
        if char != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for end in range(start, len(text)):
            current = text[end]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    in_string = False
                continue
            if current == '"':
                in_string = True
            elif current == "{":
                depth += 1
            elif current == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:end + 1])
                    except (ValueError, TypeError):
                        break
        if depth > 0 or in_string:
            incomplete_candidate = True
    if incomplete_candidate:
        _reject_question_response(
            "truncated_response",
            "The interview preparation provider returned an incomplete response.",
        )
    _reject_question_response(
        "invalid_json",
        "The interview preparation provider returned an invalid response.",
    )


def _normalized_label(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def _first_string(item: dict, keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _normalize_source_ids(value) -> list[str] | None:
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = value
    else:
        return None
    normalized = []
    for source in values:
        if isinstance(source, dict):
            source = source.get("source_id") or source.get("id")
        if not isinstance(source, str) or not source.strip():
            return None
        normalized.append(source.strip())
    return normalized


_QUESTION_RESPONSE_PROPERTIES = frozenset({
    "question", "category", "difficulty", "why_relevant", "answer_guidance", "source_ids",
})


def _validate_json_object_question_payload(payload: object) -> None:
    """Apply the exact local contract used when the provider only guarantees JSON syntax."""
    if not isinstance(payload, dict) or set(payload) != {"questions"}:
        _reject_question_response(
            "unexpected_response_structure",
            "The interview preparation provider returned an invalid response.",
        )
    questions = payload.get("questions")
    if not isinstance(questions, list):
        _reject_question_response(
            "unexpected_response_structure",
            "The interview preparation provider returned an invalid response.",
        )
    if not questions:
        _reject_question_response(
            "insufficient_question_count",
            "The interview preparation provider returned no usable questions.",
        )
    if len(questions) > 18:
        _reject_question_response(
            "question_count_out_of_range",
            "The interview preparation provider returned too many questions.",
        )

    for question in questions:
        if not isinstance(question, dict):
            _reject_question_response(
                "unexpected_response_structure",
                "The interview preparation provider returned a malformed question.",
            )
        if set(question) - _QUESTION_RESPONSE_PROPERTIES:
            _reject_question_response(
                "unexpected_response_structure",
                "The interview preparation provider returned a question with unexpected fields.",
            )
        if set(question) != _QUESTION_RESPONSE_PROPERTIES:
            _reject_question_response(
                "missing_required_field",
                "The interview preparation provider returned a question with missing required fields.",
            )
        if any(
            not isinstance(question[field], str) or not question[field].strip()
            for field in ("question", "category", "difficulty", "why_relevant", "answer_guidance")
        ):
            _reject_question_response(
                "invalid_field_type",
                "The interview preparation provider returned a question with invalid fields.",
            )
        if (
            len(question["question"]) > 1000
            or len(question["why_relevant"]) > 1000
            or len(question["answer_guidance"]) > 2000
        ):
            _reject_question_response(
                "field_length_out_of_range",
                "The interview preparation provider returned a question that exceeded size limits.",
            )
        if question["category"] not in QUESTION_CATEGORIES:
            _reject_question_response(
                "unsupported_category",
                "The interview preparation provider returned an unsupported question category.",
            )
        if question["difficulty"] not in DIFFICULTIES:
            _reject_question_response(
                "unsupported_difficulty",
                "The interview preparation provider returned an unsupported difficulty level.",
            )
        source_ids = question["source_ids"]
        if (
            not isinstance(source_ids, list)
            or not source_ids
            or any(not isinstance(source_id, str) or not source_id.strip() for source_id in source_ids)
        ):
            _reject_question_response(
                "invalid_field_type",
                "The interview preparation provider returned invalid evidence citations.",
            )


def _parse_question_response(
    content: str, evidence: list[dict], *, exact_json_object: bool = False
) -> list[dict]:
    if not isinstance(content, str) or not content.strip():
        _reject_question_response(
            "empty_response",
            "The interview preparation provider returned an empty response.",
        )
    payload = _decode_question_json(content)
    if exact_json_object:
        _validate_json_object_question_payload(payload)
    if not isinstance(payload, dict):
        _reject_question_response(
            "unexpected_response_structure",
            "The interview preparation provider returned an invalid response.",
        )
    question_items = payload.get("questions", payload.get("interview_questions"))
    if not isinstance(question_items, list):
        _reject_question_response(
            "unexpected_response_structure",
            "The interview preparation provider returned an invalid response.",
        )
    if not question_items:
        _reject_question_response(
            "insufficient_question_count",
            "The interview preparation provider returned no usable questions.",
        )
    if len(question_items) > 18:
        _reject_question_response(
            "question_count_out_of_range",
            "The interview preparation provider returned too many questions.",
        )

    by_id = {
        item["source_id"]: item
        for item in evidence
        if isinstance(item, dict) and isinstance(item.get("source_id"), str) and item["source_id"]
    }
    if not by_id:
        _reject_question_response(
            "invalid_evidence_citation",
            "The interview preparation provider returned no usable evidence citations.",
        )
    questions: list[dict] = []
    seen_questions: set[str] = set()
    for item in question_items:
        if not isinstance(item, dict):
            _reject_question_response(
                "unexpected_response_structure",
                "The interview preparation provider returned a malformed question.",
            )
        category_value = _first_string(item, ("category", "type"))
        difficulty_value = _first_string(item, ("difficulty", "level"))
        question = _first_string(item, ("question", "question_text", "prompt"))
        relevance = _first_string(item, ("why_relevant", "relevance", "relevance_reason"))
        guidance = _first_string(item, ("answer_guidance", "suggested_answer", "answer_tips", "guidance"))
        source_value = item.get("source_ids", item.get("evidence_ids", item.get("sources")))
        source_ids = _normalize_source_ids(source_value)

        if not all((question, relevance, guidance)):
            _reject_question_response(
                "missing_required_field",
                "The interview preparation provider returned a question with missing required fields.",
            )
        if not category_value:
            _reject_question_response(
                "missing_required_field",
                "The interview preparation provider returned a question with missing required fields.",
            )
        category_key = _normalized_label(category_value)
        category = category_key if category_key in QUESTION_CATEGORIES else _CATEGORY_ALIASES.get(category_key)
        if category is None:
            _reject_question_response(
                "unsupported_category",
                "The interview preparation provider returned an unsupported question category.",
            )
        if not difficulty_value:
            _reject_question_response(
                "missing_required_field",
                "The interview preparation provider returned a question with missing required fields.",
            )
        difficulty_key = _normalized_label(difficulty_value)
        difficulty = difficulty_key if difficulty_key in DIFFICULTIES else _DIFFICULTY_ALIASES.get(difficulty_key)
        if difficulty is None:
            _reject_question_response(
                "unsupported_difficulty",
                "The interview preparation provider returned an unsupported difficulty level.",
            )
        if source_ids is None or not source_ids:
            _reject_question_response(
                "missing_required_field",
                "The interview preparation provider returned a question without evidence citations.",
            )
        if any(source_id not in by_id for source_id in source_ids):
            _reject_question_response(
                "invalid_evidence_citation",
                "The interview preparation provider returned an invalid evidence citation.",
            )

        normalized_question = question.casefold()
        if normalized_question in seen_questions:
            continue
        seen_questions.add(normalized_question)
        questions.append({
            "question": question[:1000],
            "category": category,
            "difficulty": difficulty,
            "why_relevant": relevance[:1000],
            "answer_guidance": guidance[:2000],
            "evidence": [by_id[source_id] for source_id in dict.fromkeys(source_ids)],
        })

    if not questions:
        _reject_question_response(
            "insufficient_question_count",
            "The interview preparation provider returned no usable questions.",
        )
    if exact_json_object:
        # Exercise the same Pydantic contract used by the endpoint before
        # returning provider output to the caller. Never repair invalid fields.
        from .schemas import InterviewPreparationQuestion
        from pydantic import ValidationError

        try:
            for question in questions:
                InterviewPreparationQuestion.model_validate(question)
        except ValidationError:
            _reject_question_response(
                "schema_validation_failed",
                "The interview preparation provider returned an invalid response.",
            )
    return questions


def _structured_response_format(base_url: str, model: str) -> dict | None:
    """Select response mode only for provider/model combinations with known behavior."""
    from urllib.parse import urlsplit

    try:
        hostname = (urlsplit(base_url).hostname or "").casefold()
    except ValueError:
        return None
    if hostname != "api.groq.com":
        return None
    normalized_model = model.casefold()
    # This exact pair was verified with the production prompt and evidence
    # shape. Groq accepted JSON Object Mode; strict JSON Schema was rejected.
    if normalized_model == _GROQ_JSON_OBJECT_MODEL:
        return {"type": "json_object"}
    if normalized_model not in _GROQ_STRICT_JSON_MODELS:
        return None

    string = {"type": "string"}
    question_schema = {
        "type": "object",
        "properties": {
            "question": string,
            "category": {"type": "string", "enum": list(QUESTION_CATEGORIES)},
            "difficulty": {"type": "string", "enum": ["foundational", "intermediate", "advanced"]},
            "why_relevant": string,
            "answer_guidance": string,
            "source_ids": {"type": "array", "items": string},
        },
        "required": [
            "question", "category", "difficulty", "why_relevant", "answer_guidance", "source_ids",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "interview_preparation_questions",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"questions": {"type": "array", "items": question_schema}},
                "required": ["questions"],
                "additionalProperties": False,
            },
        },
    }


def _interview_reasoning_effort(base_url: str, model: str) -> str | None:
    """Use the live-verified low reasoning setting only for this Groq model."""
    from urllib.parse import urlsplit

    try:
        host = (urlsplit(base_url).hostname or "").casefold()
    except ValueError:
        return None
    if host == "api.groq.com" and model.casefold() == _GROQ_JSON_OBJECT_MODEL:
        return "low"
    return None


def generate_interview_questions(evidence: list[dict], *, provider=None) -> list[dict]:
    """Generate categorized practice questions grounded in supplied evidence."""
    response_format = None
    reasoning_effort = None
    if provider is None:
        base_url, api_key, model = _provider_configuration()
        provider = OpenAICompatibleProvider(base_url, api_key, model)
        response_format = _structured_response_format(base_url, model)
        reasoning_effort = _interview_reasoning_effort(base_url, model)
    exact_json_object = response_format == {"type": "json_object"}
    system_message = INTERVIEW_PREPARATION_SYSTEM_MESSAGE
    user_message = json.dumps({"evidence": evidence}, ensure_ascii=False)
    if response_format is None:
        content = provider.complete(system_message=system_message, user_message=user_message)
    else:
        content = provider.complete(
            system_message=system_message,
            user_message=user_message,
            response_format=response_format,
            **({"reasoning_effort": reasoning_effort} if reasoning_effort else {}),
        )
    return _parse_question_response(content, evidence, exact_json_object=exact_json_object)
