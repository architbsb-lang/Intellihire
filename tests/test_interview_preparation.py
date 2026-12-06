"""Candidate-owned interview preparation API and provider validation tests."""

import json
import os
from pathlib import Path

import pytest
import requests

from backend.app.interview_preparation import (
    InterviewPreparationInputError,
    QUESTION_CATEGORIES,
    build_interview_evidence,
    generate_interview_questions,
)
from backend.app.jd_intelligence import analyze_job_description
from backend.app.models import Application, Job, Resume, User
from backend.app.recruiter_assistant import AssistantProviderError
from conftest import login_user, register_user


def _candidate_application(
    db_session, *, candidate_id: int, recruiter_id: int, with_resume: bool = True, with_job: bool = True
):
    job = None
    if with_job:
        job = Job(
            recruiter_id=recruiter_id,
            title="Data Engineer",
            description="Required: Python and SQL. Build reliable data pipelines and explain project decisions.",
            structured_analysis=None,
        )
        db_session.add(job)
        db_session.flush()
    application = Application(job_id=job.id, candidate_id=candidate_id)
    db_session.add(application)
    db_session.flush()
    if with_resume:
        db_session.add(Resume(
            candidate_id=candidate_id,
            filename="synthetic.pdf",
            file_path="private-test-storage-key",
            extracted_text=(
                "Alex Example\nEmail: alex@example.test\nPhone: 555-555-5555\n"
                "Location: Example City\nPortfolio: https://example.test\n"
                "Project: Built a Python and SQL data pipeline with validation checks."
            ),
            structured_analysis=None,
        ))
        db_session.flush()
    return application, job


def _install_fake_provider(monkeypatch, content: str):
    from backend.app import interview_preparation

    captured_payloads = []

    class FakeProvider:
        def __init__(self, *_args):
            pass

        def complete(self, *, system_message, user_message):
            captured_payloads.append(json.loads(user_message))
            return content

    monkeypatch.setattr(interview_preparation, "_provider_configuration", lambda: ("https://unit.test/v1", "test-key", "test-model"))
    monkeypatch.setattr(interview_preparation, "OpenAICompatibleProvider", FakeProvider)
    return captured_payloads


def _valid_provider_output(evidence_id: str) -> str:
    return json.dumps({
        "questions": [
            {
                "question": f"Practice question for {category.replace('_', ' ')}?",
                "category": category,
                "difficulty": "intermediate",
                "why_relevant": "This topic is present in the supplied job or resume evidence.",
                "answer_guidance": "Use a real example from your own experience and explain your reasoning.",
                "source_ids": [evidence_id],
            }
            for category in QUESTION_CATEGORIES
        ]
    })


def test_candidate_can_generate_evidence_grounded_preparation(client, db_session, monkeypatch):
    candidate = register_user(client, role="candidate")
    recruiter = register_user(client, role="recruiter")
    candidate_user = db_session.query(User).filter(User.id == candidate["id"]).first()
    recruiter_user = db_session.query(User).filter(User.id == recruiter["id"]).first()
    application, job = _candidate_application(db_session, candidate_id=candidate_user.id, recruiter_id=recruiter_user.id)
    job.title = "ML Intern"
    job.description = (
        "ML Intern\nOverview: Build machine-learning prototypes for product workflows.\n"
        "Required Skills:\n- Python\n- SQL\nPreferred Skills:\n- PyTorch\n"
        "Responsibilities:\n- Prepare datasets and evaluate baseline models.\n"
        "Education: Pursuing a degree in computer science, statistics, or a related field.\n"
        "Domain knowledge: Operational and product data."
    )
    job.structured_analysis = analyze_job_description(job.description, job.title).model_dump(mode="json")
    db_session.commit()
    token = login_user(client, candidate["email"])

    # Evidence IDs are deterministic for this bounded source context: resume text is first.
    captured = _install_fake_provider(monkeypatch, _valid_provider_output("P0001"))
    response = client.post(
        f"/applications/{application.id}/interview-preparation",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["application_id"] == application.id
    assert body["job_id"] == job.id
    assert body["job_title"] == "ML Intern"
    assert {item["category"] for item in body["questions"]} == set(QUESTION_CATEGORIES)
    assert all(item["evidence"] for item in body["questions"])
    assert all("Python" in item["evidence"][0]["excerpt"] or "SQL" in item["evidence"][0]["excerpt"] for item in body["questions"])
    provider_job_evidence = [
        item
        for item in captured[0]["evidence"]
        if item["source_type"] == "job_description"
    ]
    assert any("Required Skills:" in item["excerpt"] for item in provider_job_evidence)
    assert any("Python" in item["excerpt"] for item in provider_job_evidence)
    assert any(
        item["section"].startswith("Job requirements") and "PyTorch" in item["excerpt"]
        for item in provider_job_evidence
    )


def test_missing_resume_returns_clear_conflict(client, db_session):
    candidate = register_user(client, role="candidate")
    recruiter = register_user(client, role="recruiter")
    candidate_user = db_session.query(User).filter(User.id == candidate["id"]).first()
    recruiter_user = db_session.query(User).filter(User.id == recruiter["id"]).first()
    application, _job = _candidate_application(
        db_session, candidate_id=candidate_user.id, recruiter_id=recruiter_user.id, with_resume=False
    )
    token = login_user(client, candidate["email"])

    response = client.post(
        f"/applications/{application.id}/interview-preparation",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 409
    assert "Upload a resume" in response.json()["detail"]


def test_candidate_cannot_access_another_candidates_preparation(client, db_session):
    recruiter = register_user(client, role="recruiter")
    owner = register_user(client, role="candidate")
    other = register_user(client, role="candidate")
    other_user = db_session.query(User).filter(User.id == other["id"]).first()
    recruiter_user = db_session.query(User).filter(User.id == recruiter["id"]).first()
    application, _job = _candidate_application(
        db_session, candidate_id=other_user.id, recruiter_id=recruiter_user.id
    )
    token = login_user(client, owner["email"])

    response = client.post(
        f"/applications/{application.id}/interview-preparation",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "Application not found."


def test_recruiter_cannot_access_candidate_preparation(client, db_session):
    recruiter = register_user(client, role="recruiter")
    candidate = register_user(client, role="candidate")
    candidate_user = db_session.query(User).filter(User.id == candidate["id"]).first()
    recruiter_user = db_session.query(User).filter(User.id == recruiter["id"]).first()
    application, _job = _candidate_application(
        db_session, candidate_id=candidate_user.id, recruiter_id=recruiter_user.id
    )
    token = login_user(client, recruiter["email"])

    response = client.post(
        f"/applications/{application.id}/interview-preparation",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 403


def test_malformed_provider_output_returns_safe_gateway_error(client, db_session, monkeypatch):
    candidate = register_user(client, role="candidate")
    recruiter = register_user(client, role="recruiter")
    candidate_user = db_session.query(User).filter(User.id == candidate["id"]).first()
    recruiter_user = db_session.query(User).filter(User.id == recruiter["id"]).first()
    application, _job = _candidate_application(
        db_session, candidate_id=candidate_user.id, recruiter_id=recruiter_user.id
    )
    token = login_user(client, candidate["email"])
    _install_fake_provider(monkeypatch, '{"questions":[{"category":"made_up"}]}')

    response = client.post(
        f"/applications/{application.id}/interview-preparation",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 502
    assert "unusable response" in response.json()["detail"]
    assert "traceback" not in response.text.casefold()


def test_http400_provider_rejection_returns_safe_interview_error(client, db_session, monkeypatch, caplog):
    from backend.app import recruiter_assistant

    candidate = register_user(client, role="candidate")
    recruiter = register_user(client, role="recruiter")
    candidate_user = db_session.query(User).filter(User.id == candidate["id"]).first()
    recruiter_user = db_session.query(User).filter(User.id == recruiter["id"]).first()
    application, job = _candidate_application(
        db_session, candidate_id=candidate_user.id, recruiter_id=recruiter_user.id
    )
    job.description = "Synthetic job: build Python APIs and evaluate machine-learning models."
    db_session.commit()
    token = login_user(client, candidate["email"])
    monkeypatch.setenv("INTELLIHIRE_RAG_API_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("INTELLIHIRE_RAG_API_KEY", "test-only-provider-key")
    monkeypatch.setenv("INTELLIHIRE_RAG_MODEL", "openai/gpt-oss-20b")
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        response = requests.Response()
        response.status_code = 400
        response._content = json.dumps({
            "error": {
                "type": "invalid_request_error",
                "param": "response_format",
                "message": "PRIVATE_PROVIDER_BODY PRIVATE_RESUME PRIVATE_PROMPT",
            }
        }).encode("utf-8")
        response.headers["Content-Type"] = "application/json"
        return response

    monkeypatch.setattr(recruiter_assistant.requests, "post", fake_post)
    caplog.set_level("ERROR")

    response = client.post(
        f"/applications/{application.id}/interview-preparation",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "The interview service could not complete this request. Please try again later."
    assert len(calls) == 1
    assert calls[0][1]["json"]["response_format"] == {"type": "json_object"}
    assert "structured_output_schema_rejected" in caplog.text
    assert str(application.id) not in caplog.text
    for private_value in ("PRIVATE_PROVIDER_BODY", "PRIVATE_RESUME", "PRIVATE_PROMPT", "test-only-provider-key", token):
        assert private_value not in response.text
        assert private_value not in caplog.text


def test_empty_provider_key_stays_disabled_after_dotenv_load_and_returns_503(
    client, db_session, monkeypatch, tmp_path
):
    from backend.app import database, recruiter_assistant

    candidate = register_user(client, role="candidate")
    recruiter = register_user(client, role="recruiter")
    candidate_user = db_session.query(User).filter(User.id == candidate["id"]).first()
    recruiter_user = db_session.query(User).filter(User.id == recruiter["id"]).first()
    application, job = _candidate_application(
        db_session, candidate_id=candidate_user.id, recruiter_id=recruiter_user.id
    )
    job.description = "Required: Python and SQL. Build reliable data pipelines."
    token = login_user(client, candidate["email"])

    # An explicit empty key must win over a value in any dotenv file.
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("INTELLIHIRE_RAG_API_KEY=dotenv-test-key\n", encoding="utf-8")
    monkeypatch.setenv("INTELLIHIRE_RAG_API_KEY", "")
    database.load_project_environment(dotenv_file)
    monkeypatch.setenv("INTELLIHIRE_RAG_API_BASE_URL", "https://provider.invalid/v1")
    monkeypatch.setenv("INTELLIHIRE_RAG_MODEL", "test-model")
    called = []
    monkeypatch.setattr(
        recruiter_assistant.requests,
        "post",
        lambda *_args, **_kwargs: called.append(True),
    )

    response = client.post(
        f"/applications/{application.id}/interview-preparation",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert os.getenv("INTELLIHIRE_RAG_API_KEY") == ""
    assert response.status_code == 503
    assert "not configured" in response.json()["detail"].casefold()
    assert called == []


@pytest.mark.parametrize(
    ("failure_category", "expected_message"),
    [
        ("provider_timeout", "temporarily unavailable"),
        ("invalid_json", "unusable response"),
    ],
)
def test_upstream_provider_failure_uses_interview_specific_error(
    client, db_session, monkeypatch, failure_category, expected_message
):
    from backend.app import main

    candidate = register_user(client, role="candidate")
    recruiter = register_user(client, role="recruiter")
    candidate_user = db_session.query(User).filter(User.id == candidate["id"]).first()
    recruiter_user = db_session.query(User).filter(User.id == recruiter["id"]).first()
    application, _job = _candidate_application(
        db_session, candidate_id=candidate_user.id, recruiter_id=recruiter_user.id
    )
    token = login_user(client, candidate["email"])

    def fail_generation(_evidence):
        raise AssistantProviderError(
            "Safe internal diagnostic.", failure_category=failure_category
        )

    monkeypatch.setattr(main, "generate_interview_questions", fail_generation)
    response = client.post(
        f"/applications/{application.id}/interview-preparation",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 502
    detail = response.json()["detail"]
    assert expected_message in detail
    assert "recruiter" not in detail.casefold()
    assert "Safe internal diagnostic" not in detail


def test_missing_job_description_and_analysis_rejected_even_when_title_exists():
    with pytest.raises(InterviewPreparationInputError, match="Usable job requirements are missing"):
        build_interview_evidence(
            resume_analysis=None,
            resume_text="Python project experience",
            job_analysis=None,
            job_title="ML Intern",
            job_description="  \n",
            resume_analysis_current=False,
            job_analysis_current=False,
        )


def test_valid_job_description_is_retained_as_interview_evidence():
    description = "Build\u00a0Python machine learning prototypes.\n\u200bEvaluate model performance."
    evidence, _warnings = build_interview_evidence(
        resume_analysis={"technical_skills": {"Programming Languages": [{"name": "Python"}]}},
        resume_text=None,
        job_analysis=None,
        job_title="ML Intern",
        job_description=description,
        resume_analysis_current=True,
        job_analysis_current=False,
    )

    job_evidence = [item["excerpt"] for item in evidence if item["source_type"] == "job_description"]
    assert "ML Intern" in job_evidence
    assert "Build Python machine learning prototypes." in job_evidence
    assert "Evaluate model performance." in job_evidence


def test_current_structured_jd_evidence_is_usable_without_raw_description():
    evidence, _warnings = build_interview_evidence(
        resume_analysis={"technical_skills": {"Programming Languages": [{"name": "Python"}]}},
        resume_text=None,
        job_analysis={"required_skills": [{"name": "Python", "evidence": {"text": "Python is required"}}]},
        job_title="ML Intern",
        job_description="  \u00a0\u200b ",
        resume_analysis_current=True,
        job_analysis_current=True,
    )

    assert any(
        item["source_type"] == "job_description" and "Python is required" in item["excerpt"]
        for item in evidence
    )


def test_application_15_style_large_resume_preserves_ml_intern_jd_and_generates_questions():
    from backend.app.interview_preparation import generate_interview_questions

    description = """ML Intern
Overview: Build and evaluate machine-learning prototypes for product workflows.
Required: Python, SQL, and experience with model evaluation.
Preferred: PyTorch or scikit-learn.
Responsibilities: Prepare datasets, train baseline models, and document results.
Education: Currently pursuing a degree in computer science, statistics, or a related field.
Domain: Apply machine-learning methods to operational and product data.
"""
    resume_analysis = {
        "professional_summary": {"text": "Computer science student building Python and machine-learning projects."},
        "technical_skills": {
            "Programming Languages": [{"name": "Python", "classification": "explicit"}],
            "Frameworks and Libraries": [{"name": "scikit-learn", "classification": "explicit"}],
        },
        "work_experience": [
            {
                "job_title": f"Data Intern {index}",
                "company": f"Synthetic Lab {index}",
                "responsibilities": [{"text": f"Prepared datasets and evaluated Python models for task {index}."}],
                "technologies": [{"name": "Python"}],
            }
            for index in range(18)
        ],
        "projects": [
            {"title": f"Synthetic ML Project {index}", "description": f"Compared model performance using Python for dataset {index}."}
            for index in range(30)
        ],
        "education": [{"degree": "BSc Computer Science", "institution": "Synthetic University"}],
    }
    job_analysis = {
        "summary": "Build and evaluate machine-learning prototypes for product workflows.",
        "required_skills": [
            {"name": "Python", "evidence": {"text": "Required: Python."}},
            {"name": "SQL", "evidence": {"text": "Required: SQL."}},
        ],
        "preferred_skills": [{"name": "PyTorch", "evidence": {"text": "Preferred: PyTorch or scikit-learn."}}],
        "minimum_experience": {"evidence": {"text": "Experience with model evaluation."}},
        "education_requirements": [{"text": "Pursuing a relevant degree."}],
        "responsibilities": [{"text": "Prepare datasets, train baseline models, and document results."}],
        "domain_knowledge": [{"text": "Operational and product data."}],
        "mentioned_skills": [{"name": "pandas", "evidence": {"text": "Pandas is mentioned as an additional tool."}}],
    }
    evidence, warnings = build_interview_evidence(
        resume_analysis=resume_analysis,
        resume_text=None,
        job_analysis=job_analysis,
        job_title="ML Intern",
        job_description=description,
        resume_analysis_current=True,
        job_analysis_current=True,
    )

    resume_evidence = [item for item in evidence if item["source_type"] == "resume"]
    job_evidence = [item for item in evidence if item["source_type"] == "job_description"]
    assert len(evidence) <= 60
    assert len(resume_evidence) <= 24
    assert len(job_evidence) <= 36
    assert any(item["section"] == "Current job description" and "Required: Python" in item["excerpt"] for item in job_evidence)
    assert any(item["section"].startswith("Job requirements") and "PyTorch" in item["excerpt"] for item in job_evidence)
    assert any("Python" in item["excerpt"] for item in resume_evidence)

    resume_source = resume_evidence[0]["source_id"]
    job_source = next(item["source_id"] for item in job_evidence if item["section"] == "Current job description")

    class FakeProvider:
        def complete(self, *, system_message, user_message):
            return json.dumps({
                "questions": [
                    {
                        "question": f"How would you approach {category.replace('_', ' ')} for this role?",
                        "category": category,
                        "difficulty": "intermediate",
                        "why_relevant": "The supplied job and resume evidence describe this topic.",
                        "answer_guidance": "Use a real example and explain your reasoning.",
                        "source_ids": [resume_source, job_source],
                    }
                    for category in QUESTION_CATEGORIES
                ]
            })

    questions = generate_interview_questions(evidence, provider=FakeProvider())
    assert {question["category"] for question in questions} == set(QUESTION_CATEGORIES)
    assert all(question["difficulty"] and question["why_relevant"] and question["answer_guidance"] for question in questions)
    assert all({item["source_type"] for item in question["evidence"]} == {"resume", "job_description"} for question in questions)


def test_parser_rejects_questions_with_unknown_evidence_ids(caplog):
    from backend.app.interview_preparation import _parse_question_response

    evidence = [{"source_id": "P0001", "source_type": "resume", "section": "skills", "excerpt": "Python"}]
    malformed = _valid_provider_output("UNKNOWN")
    with pytest.raises(AssistantProviderError, match="invalid evidence citation"):
        _parse_question_response(malformed, evidence)
    assert "category=invalid_evidence_citation" in caplog.text


def test_parser_accepts_valid_json_and_surrounding_whitespace():
    from backend.app.interview_preparation import _parse_question_response

    evidence = [{"source_id": "P0001", "source_type": "resume", "section": "skills", "excerpt": "Python"}]
    parsed = _parse_question_response(f" \n\t{_valid_provider_output('P0001')}\n ", evidence)

    assert {item["category"] for item in parsed} == set(QUESTION_CATEGORIES)
    assert all(item["question"] and item["why_relevant"] and item["answer_guidance"] for item in parsed)


def test_parser_accepts_markdown_json_fence():
    from backend.app.interview_preparation import _parse_question_response

    evidence = [{"source_id": "P0001", "source_type": "resume", "section": "skills", "excerpt": "Python"}]
    content = f"```json\n{_valid_provider_output('P0001')}\n```"

    parsed = _parse_question_response(content, evidence)

    assert {item["category"] for item in parsed} == set(QUESTION_CATEGORIES)


@pytest.mark.parametrize(
    ("content", "category"),
    [
        ("PRIVATE_PROVIDER_TEXT", "invalid_json"),
        ("", "empty_response"),
        ("   \n\t", "empty_response"),
        ('{"unexpected":[]}', "unexpected_response_structure"),
        ('{"questions":[]}', "insufficient_question_count"),
        ('{"questions":[null]}', "unexpected_response_structure"),
    ],
)
def test_parser_rejects_empty_malformed_and_unexpected_responses(content, category, caplog):
    from backend.app.interview_preparation import _parse_question_response

    evidence = [{"source_id": "P0001", "source_type": "resume", "section": "skills", "excerpt": "Python"}]
    with pytest.raises(AssistantProviderError):
        _parse_question_response(content, evidence)
    assert f"category={category}" in caplog.text
    assert "PRIVATE_PROVIDER_TEXT" not in caplog.text


def test_parser_rejects_missing_required_question_fields():
    from backend.app.interview_preparation import _parse_question_response

    evidence = [{"source_id": "P0001", "source_type": "resume", "section": "skills", "excerpt": "Python"}]
    payload = json.loads(_valid_provider_output("P0001"))
    del payload["questions"][0]["answer_guidance"]

    with pytest.raises(AssistantProviderError, match="missing required fields"):
        _parse_question_response(json.dumps(payload), evidence)


@pytest.mark.parametrize(
    ("field", "value", "category"),
    [
        ("category", "unsupported", "unsupported_category"),
        ("difficulty", "impossible", "unsupported_difficulty"),
        ("source_ids", ["UNKNOWN_PRIVATE_ID"], "invalid_evidence_citation"),
        ("source_ids", None, "missing_required_field"),
    ],
)
def test_parser_logs_fixed_validation_category_without_response_content(field, value, category, caplog):
    from backend.app.interview_preparation import _parse_question_response

    evidence = [{"source_id": "P0001", "source_type": "resume", "section": "skills", "excerpt": "Python"}]
    payload = json.loads(_valid_provider_output("P0001"))
    payload["questions"][0][field] = value

    with pytest.raises(AssistantProviderError):
        _parse_question_response(json.dumps(payload), evidence)

    assert f"category={category}" in caplog.text
    assert "UNKNOWN_PRIVATE_ID" not in caplog.text
    assert "Python" not in caplog.text


def test_parser_accepts_explanatory_text_and_category_difficulty_aliases():
    from backend.app.interview_preparation import _parse_question_response

    evidence = [{"source_id": "P0001", "source_type": "resume", "section": "skills", "excerpt": "Python"}]
    response = {
        "interview_questions": [{
            "question_text": "How did you approach the Python project?",
            "type": "problem solving",
            "level": "medium",
            "relevance_reason": "The resume evidence describes this project.",
            "guidance": "Explain your own decisions and results.",
            "evidence_ids": "P0001",
        }],
    }

    parsed = _parse_question_response(
        "Here are practice questions:\n```json\n" + json.dumps(response) + "\n```\nUse your own experience.",
        evidence,
    )

    assert len(parsed) == 1
    assert parsed[0]["category"] == "practical_problem_solving"
    assert parsed[0]["difficulty"] == "intermediate"
    assert parsed[0]["evidence"] == evidence


def test_parser_accepts_partial_category_coverage_without_inventing_questions():
    from backend.app.interview_preparation import _parse_question_response

    evidence = [{"source_id": "P0001", "source_type": "job_description", "section": "requirements", "excerpt": "Python"}]
    response = {
        "questions": [{
            "question": "How would you apply Python to this requirement?",
            "category": "technical",
            "difficulty": "basic",
            "why_relevant": "Python appears in the supplied job requirement.",
            "answer_guidance": "Describe your own approach.",
            "source_ids": [{"source_id": "P0001"}],
        }],
    }

    parsed = _parse_question_response(json.dumps(response), evidence)

    assert len(parsed) == 1
    assert parsed[0]["difficulty"] == "foundational"
    assert parsed[0]["evidence"] == evidence


def test_parser_rejects_excessive_question_count_with_safe_category(caplog):
    from backend.app.interview_preparation import _parse_question_response

    evidence = [{"source_id": "P0001", "source_type": "job_description", "section": "requirements", "excerpt": "Python"}]
    question = json.loads(_valid_provider_output("P0001"))["questions"][0]
    content = json.dumps({"questions": [question] * 19})

    with pytest.raises(AssistantProviderError, match="too many questions"):
        _parse_question_response(content, evidence)

    assert "category=question_count_out_of_range" in caplog.text


def test_interview_preparation_uses_shared_provider_configuration_and_client():
    from backend.app import interview_preparation, recruiter_assistant

    assert interview_preparation._provider_configuration is recruiter_assistant._provider_configuration
    assert interview_preparation.OpenAICompatibleProvider is recruiter_assistant.OpenAICompatibleProvider


def test_synthetic_interview_prompt_uses_shared_groq_provider_path(monkeypatch):
    from backend.app import interview_preparation, recruiter_assistant

    evidence = [{
        "source_id": "P0001",
        "source_type": "job_description",
        "section": "Required skills",
        "excerpt": "Python and SQL are required for building data pipelines.",
    }]
    questions_json = _valid_provider_output("P0001")
    response_body = json.dumps({
        "choices": [{"message": {"content": questions_json}}],
    }).encode("utf-8")

    response = requests.Response()
    response.status_code = 200
    response._content = response_body
    response.headers["Content-Type"] = "application/json"
    call = {}

    def fake_post(url, **kwargs):
        call["url"] = url
        call.update(kwargs)
        return response

    monkeypatch.setattr(recruiter_assistant.requests, "post", fake_post)
    monkeypatch.setattr(
        interview_preparation,
        "_provider_configuration",
        lambda: ("https://api.groq.com/openai/v1", "mock-key", "openai/gpt-oss-20b"),
    )

    questions = generate_interview_questions(evidence)

    request_payload = call["json"]
    assert len(questions) == len(QUESTION_CATEGORIES)
    assert call["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert call["allow_redirects"] is False
    assert request_payload["model"] == "openai/gpt-oss-20b"
    assert request_payload["response_format"] == {"type": "json_object"}
    assert request_payload["messages"][0]["role"] == "system"
    assert request_payload["messages"][1]["role"] == "user"
    assert "one valid JSON object and no other text" in request_payload["messages"][0]["content"]
    assert '"answer_guidance"' in request_payload["messages"][0]["content"]
    assert "Python and SQL" in request_payload["messages"][1]["content"]
    prompt = request_payload["messages"][0]["content"]
    assert '"questions"' in prompt and '"source_ids"' in prompt
    assert "exactly these six properties" in prompt
    assert "Do not claim undocumented qualifications" in prompt
    assert "explicitly frame scenarios as hypothetical" in prompt
    assert "Do not encourage fabrication" in prompt
    assert "Do not introduce specific named entities" in prompt
    assert request_payload["reasoning_effort"] == "low"
    assert request_payload["max_completion_tokens"] == 1024
    assert request_payload["temperature"] == 0


def test_json_object_mode_is_limited_to_verified_groq_gpt_oss_20b():
    from backend.app.interview_preparation import _structured_response_format

    assert _structured_response_format(
        "https://api.groq.com/openai/v1", "openai/gpt-oss-20b"
    ) == {"type": "json_object"}
    other_groq_model = _structured_response_format(
        "https://api.groq.com/openai/v1", "openai/gpt-oss-120b"
    )
    assert other_groq_model["type"] == "json_schema"
    assert other_groq_model["json_schema"]["strict"] is True
    assert _structured_response_format(
        "https://provider.example/v1", "openai/gpt-oss-20b"
    ) is None
    assert _structured_response_format(
        "https://api.groq.com/openai/v1", "unverified/model"
    ) is None


def test_verified_groq_json_object_mode_keeps_local_exact_schema_validation():
    from backend.app.interview_preparation import (
        DIFFICULTIES,
        QUESTION_CATEGORIES,
        _QUESTION_RESPONSE_PROPERTIES,
        _parse_question_response,
        _structured_response_format,
    )
    from backend.app.recruiter_assistant import _request_payload

    response_format = _structured_response_format(
        "https://api.groq.com/openai/v1", "openai/gpt-oss-20b"
    )
    payload = _request_payload(
        "openai/gpt-oss-20b", "system", "user", 1024, response_format
    )
    assert payload["temperature"] == 0
    assert payload["max_completion_tokens"] == 1024
    assert "reasoning_effort" not in payload  # provider-supported model default is used
    assert payload["response_format"] == {"type": "json_object"}
    assert set(_QUESTION_RESPONSE_PROPERTIES) == {
        "question", "category", "difficulty", "why_relevant", "answer_guidance", "source_ids",
    }
    evidence = [{"source_id": "P0001", "source_type": "resume", "section": "Skills", "excerpt": "Python"}]
    valid = json.loads(_valid_provider_output("P0001"))["questions"][0]
    valid["category"] = QUESTION_CATEGORIES[0]
    valid["difficulty"] = next(iter(DIFFICULTIES))
    parsed = _parse_question_response(json.dumps({"questions": [valid]}), evidence, exact_json_object=True)
    assert len(parsed) == 1
    assert parsed[0]["evidence"] == evidence


@pytest.mark.parametrize(
    ("mutator", "failure_category"),
    [
        (lambda q: q.pop("answer_guidance"), "missing_required_field"),
        (lambda q: q.update(extra="unexpected"), "unexpected_response_structure"),
        (lambda q: q.update(question=42), "invalid_field_type"),
        (lambda q: q.update(category="not_supported"), "unsupported_category"),
        (lambda q: q.update(difficulty="impossible"), "unsupported_difficulty"),
        (lambda q: q.update(source_ids=["P9999"]), "invalid_evidence_citation"),
    ],
)
def test_json_object_mode_rejects_invalid_exact_question_contract(mutator, failure_category, caplog):
    from backend.app.interview_preparation import _parse_question_response

    evidence = [{"source_id": "P0001", "source_type": "resume", "section": "Skills", "excerpt": "Python"}]
    question = json.loads(_valid_provider_output("P0001"))["questions"][0]
    mutator(question)
    with pytest.raises(AssistantProviderError):
        _parse_question_response(json.dumps({"questions": [question]}), evidence, exact_json_object=True)
    assert f"category={failure_category}" in caplog.text


def test_json_object_mode_rejects_empty_list_duplicate_only_and_truncation():
    from backend.app.interview_preparation import _parse_question_response

    evidence = [{"source_id": "P0001", "source_type": "resume", "section": "Skills", "excerpt": "Python"}]
    with pytest.raises(AssistantProviderError, match="no usable questions"):
        _parse_question_response('{"questions":[]}', evidence, exact_json_object=True)
    question = json.loads(_valid_provider_output("P0001"))["questions"][0]
    deduplicated = _parse_question_response(
        json.dumps({"questions": [question, question]}), evidence, exact_json_object=True
    )
    assert len(deduplicated) == 1
    with pytest.raises(AssistantProviderError, match="incomplete response"):
        _parse_question_response('{"questions":[', evidence, exact_json_object=True)


def test_json_object_mode_rejects_malformed_json_without_logging_provider_content(caplog):
    from backend.app.interview_preparation import _parse_question_response

    evidence = [{"source_id": "P0001", "source_type": "resume", "section": "Skills", "excerpt": "Python"}]
    private_provider_content = "PRIVATE_SYNTHETIC_RESPONSE_MARKER"
    with pytest.raises(AssistantProviderError):
        _parse_question_response(private_provider_content, evidence, exact_json_object=True)
    assert private_provider_content not in caplog.text


def test_json_object_mode_rejects_unexpected_top_level_properties():
    from backend.app.interview_preparation import _parse_question_response

    evidence = [{"source_id": "P0001", "source_type": "resume", "section": "Skills", "excerpt": "Python"}]
    question = json.loads(_valid_provider_output("P0001"))["questions"][0]
    with pytest.raises(AssistantProviderError):
        _parse_question_response(
            json.dumps({"questions": [question], "extra": "unexpected"}),
            evidence,
            exact_json_object=True,
        )


def test_json_object_mode_generation_uses_verified_payload_and_does_not_retry(monkeypatch):
    from backend.app import interview_preparation

    evidence = [{"source_id": "P0001", "source_type": "job_description", "section": "Skills", "excerpt": "Python"}]
    response = json.loads(_valid_provider_output("P0001"))
    response["questions"] = response["questions"][:2]
    calls = []

    class FakeProvider:
        def __init__(self, *_args):
            pass

        def complete(self, *, system_message, user_message, response_format=None, reasoning_effort=None):
            calls.append({
                "system": system_message,
                "user": user_message,
                "format": response_format,
                "reasoning_effort": reasoning_effort,
            })
            return json.dumps(response)

    monkeypatch.setattr(interview_preparation, "_provider_configuration", lambda: (
        "https://api.groq.com/openai/v1", "test-only-key", "openai/gpt-oss-20b"
    ))
    monkeypatch.setattr(interview_preparation, "OpenAICompatibleProvider", FakeProvider)

    result = generate_interview_questions(evidence)
    assert len(result) == 2
    assert len(calls) == 1
    assert calls[0]["format"] == {"type": "json_object"}
    assert calls[0]["reasoning_effort"] == "low"
    assert '"questions"' in calls[0]["system"]
    assert "hypothetical" in calls[0]["system"]
    assert "Do not encourage fabrication" in calls[0]["system"]
    assert "Do not introduce specific named entities" in calls[0]["system"]


def test_low_reasoning_effort_is_selected_only_for_verified_groq_gpt_oss_20b():
    from backend.app.interview_preparation import _interview_reasoning_effort

    assert _interview_reasoning_effort(
        "https://api.groq.com/openai/v1", "openai/gpt-oss-20b"
    ) == "low"
    assert _interview_reasoning_effort(
        "https://api.groq.com/openai/v1", "openai/gpt-oss-120b"
    ) is None
    assert _interview_reasoning_effort(
        "https://provider.example/v1", "openai/gpt-oss-20b"
    ) is None


def test_successful_live_synthetic_fixture_is_reproducible_and_credential_free():
    fixture_path = Path(__file__).parent / "fixtures" / "interview_preparation_groq_live_request.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    payload = fixture["payload"]

    assert payload["model"] == "openai/gpt-oss-20b"
    assert payload["temperature"] == 0
    assert payload["max_completion_tokens"] == 1024
    assert payload["reasoning_effort"] == "low"
    assert payload["response_format"] == {"type": "json_object"}
    assert [message["role"] for message in payload["messages"]] == ["system", "user"]
    assert "one valid JSON object and no other text" in payload["messages"][0]["content"]
    assert "exactly these six properties" in payload["messages"][0]["content"]
    assert "explicitly frame scenarios as hypothetical" in payload["messages"][0]["content"]
    evidence = json.loads(payload["messages"][1]["content"])["evidence"]
    assert [item["source_id"] for item in evidence] == [
        "P0001", "P0002", "P0003", "P0008", "P0009", "P0004",
    ]
    serialized_fixture = json.dumps(fixture, ensure_ascii=False)
    for forbidden in ("Authorization", "api_key", "password", "jwt", "4346", "1688", "1846"):
        assert forbidden.casefold() not in serialized_fixture.casefold()


def test_other_provider_interview_requests_keep_existing_parameters(monkeypatch):
    from backend.app import interview_preparation, recruiter_assistant

    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps({
        "choices": [{"message": {"content": _valid_provider_output("P0001")}}],
    }).encode("utf-8")
    response.headers["Content-Type"] = "application/json"
    calls = []
    monkeypatch.setattr(
        recruiter_assistant.requests,
        "post",
        lambda url, **kwargs: (calls.append((url, kwargs)) or response),
    )
    monkeypatch.setattr(interview_preparation, "_provider_configuration", lambda: (
        "https://provider.example/v1", "test-key", "other-model"
    ))
    evidence = [{"source_id": "P0001", "source_type": "job_description", "section": "Skills", "excerpt": "Python"}]

    result = generate_interview_questions(evidence)

    assert result
    payload = calls[0][1]["json"]
    assert "reasoning_effort" not in payload
    assert "response_format" not in payload


def test_parser_classifies_unclosed_json_as_truncated_response(caplog):
    from backend.app.interview_preparation import _parse_question_response

    evidence = [{"source_id": "P0001", "source_type": "resume", "excerpt": "Python"}]
    with pytest.raises(AssistantProviderError, match="incomplete response") as caught:
        _parse_question_response('{"questions":[{"question":"How did you use Python?', evidence)

    assert caught.value.failure_category == "truncated_response"
    assert "category=truncated_response" in caplog.text
    assert "How did you use Python" not in caplog.text


def test_evidence_builder_keeps_skills_and_excludes_personal_fields():
    evidence, _warnings = build_interview_evidence(
        resume_analysis={
            "candidate_name": "Alex Example",
            "contact": {"email": "alex@example.test"},
            "technical_skills": {"Programming Languages": [{"name": "Python", "classification": "explicit"}]},
        },
        resume_text="Alex Example\nEmail: alex@example.test\nPhone: 555-555-5555\nLocation: Example\nPortfolio: example.test\nPython and SQL project experience.",
        job_analysis={"required_skills": [{"skill_name": "Python"}]},
        job_title="Data Engineer",
        job_description="Required Python skills.",
        resume_analysis_current=True,
        job_analysis_current=True,
    )
    payload = json.dumps(evidence)
    assert "Python" in payload
    assert "alex@example.test" not in payload
    assert "555-555-5555" not in payload
    assert "Alex Example" not in payload
    assert all("candidate_id" not in item and "application_id" not in item for item in evidence)
