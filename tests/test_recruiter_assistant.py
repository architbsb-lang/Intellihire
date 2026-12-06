"""Authorization and grounding checks for recruiter evidence Q&A."""

import json
import asyncio
import logging
from types import SimpleNamespace

import pytest
import requests
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from starlette.requests import Request

from backend.app.models import Application, Job, Resume, UnifiedCandidateEvaluation, User
from backend.app.recruiter_assistant import (
    AssistantConfigurationError,
    AssistantProviderError,
    EvidenceChunk,
    OpenAICompatibleProvider,
    answer_deterministic_question,
    _clean_text,
    _fit_evidence_to_request_budget,
    _flatten_professional,
    _parse_grounded_response,
    _prioritize_evidence,
    anonymize_scoped_candidate_names,
    deterministic_question_kind,
    generate_grounded_answer,
    question_is_sensitive_or_non_job_related,
    ranking_ordinal,
)
from backend.app.main import request_validation_error_handler
from backend.app.schemas import RecruiterAssistantRequest
from conftest import login_user, register_user


def _make_job_application(db_session, *, recruiter_id: int, candidate_id: int, description: str, add_resume=True):
    job = Job(
        recruiter_id=recruiter_id,
        title="Data Engineer",
        description=description,
        structured_analysis=None,
    )
    db_session.add(job)
    db_session.flush()
    application = Application(job_id=job.id, candidate_id=candidate_id)
    db_session.add(application)
    db_session.flush()
    if add_resume:
        db_session.add(Resume(
            candidate_id=candidate_id,
            filename="synthetic.pdf",
            file_path="private-test-key",
            extracted_text=(
                "Alex Candidate\n"
                "Email: private@example.test\n"
                "Phone: 555-555-5555\n"
                "Location: Example City\n"
                "Portfolio: https://example.test/alex\n"
                "Technical skills: Python, SQL, and PostgreSQL.\n"
                "Project: built a batch pipeline."
            ),
            structured_analysis={
                "technical_skills": {"Programming Languages": ["Python"], "Databases": ["PostgreSQL", "SQL"]},
                "projects": [{"title": "Batch pipeline", "description": "Built a Python and SQL batch pipeline."}],
                "contact": {"email": "private@example.test", "phone": "555-555-5555"},
            },
        ))
    db_session.flush()
    return job, application


def test_provider_cannot_cite_retrieval_ids_that_were_not_returned():
    evidence = [EvidenceChunk("E0001", "resume_analysis", "Candidate #1", "Python project evidence")]
    result = _parse_grounded_response(
        '{"answer_status":"answered","claims":['
        '{"text":"Python is listed.","kind":"fact","source_ids":["E0001"]},'
        '{"text":"Unsupported claim.","kind":"fact","source_ids":["E9999"]}]}',
        evidence,
    )
    assert len(result["claims"]) == 1
    assert result["citations"][0]["source_id"] == "E0001"
    assert "Unsupported claim" not in result["answer"]


def test_candidate_claims_must_cite_evidence_from_the_attributed_application():
    evidence = [
        EvidenceChunk("E0001", "resume_analysis", "Candidate A", "Python project", application_id=10, candidate_id=101),
        EvidenceChunk("E0002", "resume_analysis", "Candidate B", "Java project", application_id=20, candidate_id=202),
    ]
    result = _parse_grounded_response(json.dumps({
        "answer_status": "answered",
        "claims": [
            {"text": "Applicant 1 has Python evidence.", "kind": "fact", "applicant_ref": "Applicant 1", "source_ids": ["E0001"]},
            {"text": "Applicant 2 has Java evidence.", "kind": "fact", "applicant_ref": "Applicant 2", "source_ids": ["E0002"]},
            {"text": "Applicant 2 has Python evidence.", "kind": "fact", "applicant_ref": "Applicant 2", "source_ids": ["E0001"]},
            {"text": "Applicant 2 has Python evidence.", "kind": "fact", "applicant_ref": "Applicant 1", "source_ids": ["E0001"]},
            {"text": "These applicants have equivalent evidence.", "kind": "interpretation", "applicant_ref": "Applicant 1", "source_ids": ["E0001", "E0002"]},
        ],
    }), evidence)

    assert [claim["application_id"] for claim in result["claims"]] == [10, 20]
    assert len(result["claims"]) == 2
    assert all(claim["source_ids"] for claim in result["claims"])


def test_saved_evaluations_survive_large_job_description_retrieval_budget():
    # A structured JD can expand into many chunks. Score/status evidence must
    # remain available even when that happens.
    evidence = [
        EvidenceChunk(f"JD{i:04d}", "job_description", "Job requirement", f"Requirement {i}")
        for i in range(100)
    ]
    evidence.extend([
        EvidenceChunk("E2001", "unified_evaluation", "Applicant 1 current saved evaluation",
                      '{"overall score": 52.9, "status": "partial", "video analysis score": null}',
                      application_id=12, candidate_id=112, evidence_kind="calculated_score"),
        EvidenceChunk("E2002", "unified_evaluation", "Applicant 2 current saved evaluation",
                      '{"overall score": 45.0, "status": "partial", "video analysis score": null}',
                      application_id=15, candidate_id=115, evidence_kind="calculated_score"),
        EvidenceChunk("E2003", "availability", "Applicant 3 evaluation status",
                      '{"status": "not generated", "effect": "Excluded from ranking"}',
                      application_id=13, candidate_id=113, evidence_kind="limitation"),
        EvidenceChunk("E2004", "evaluation_comparison", "Current saved evaluation comparison",
                      '{"current_evaluation_count": 2, "excluded_stale_or_missing_count": 1}',
                      evidence_kind="calculated_score"),
    ])

    bounded = _prioritize_evidence(evidence)
    kept_ids = {item.source_id for item in bounded}
    assert {"E2001", "E2002", "E2003", "E2004"} <= kept_ids
    assert sum(item.source_type == "job_description" for item in bounded) <= 16
    assert len(bounded) <= 80

    class ComparisonProvider:
        def complete(self, *, system_message, user_message):
            payload = json.loads(user_message)
            provider_ids = {item["source_id"] for item in payload["evidence"]}
            assert {"E2001", "E2002", "E2003", "E2004"} <= provider_ids
            return json.dumps({
                "answer_status": "answered",
                "claims": [
                    {"text": "Applicant 1 has a current saved evaluation of 52.9%, marked partial.",
                     "kind": "calculated_score", "applicant_ref": "Applicant 1", "source_ids": ["E2001"]},
                    {"text": "Applicant 3 has a current saved evaluation of 45.0%, marked partial.",
                     "kind": "calculated_score", "applicant_ref": "Applicant 3", "source_ids": ["E2002"]},
                    {"text": "Applicant 2 has no saved evaluation and is excluded from ranking.",
                     "kind": "fact", "applicant_ref": "Applicant 2", "source_ids": ["E2003"]},
                ],
            })

    answer = generate_grounded_answer(
        "Compare applicants using current saved evaluations and show which are partial or unavailable.",
        bounded,
        provider=ComparisonProvider(),
    )
    assert answer["answer_status"] == "answered"
    assert len(answer["claims"]) == 3
    assert {citation["source_id"] for citation in answer["citations"]} == {"E2001", "E2002", "E2003"}


def test_rejected_provider_claim_logs_only_safe_citation_failure_category(caplog):
    class InvalidCitationProvider:
        def complete(self, *, system_message, user_message):
            return json.dumps({
                "answer_status": "answered",
                "claims": [{
                    "text": "PRIVATE CLAIM CONTENT should not be logged",
                    "kind": "calculated_score",
                    "applicant_ref": "Applicant 9",
                    "source_ids": ["E0001"],
                }],
            })

    evidence = [EvidenceChunk(
        "E0001", "unified_evaluation", "Current saved evaluation",
        '{"overall score": 52.9, "status": "partial"}', application_id=12,
        candidate_id=112, evidence_kind="calculated_score",
    )]
    caplog.set_level(logging.WARNING, logger="backend.app.recruiter_assistant")
    answer = generate_grounded_answer("Compare saved evaluations", evidence, provider=InvalidCitationProvider())

    assert answer["answer_status"] == "insufficient_evidence"
    assert answer["claims"] == []
    assert "applicant_reference_mismatch" in caplog.text
    assert "PRIVATE CLAIM CONTENT" not in caplog.text
    assert "52.9" not in caplog.text


def _synthetic_scoring_scope():
    applications = [
        SimpleNamespace(id=12, candidate_id=112, candidate=SimpleNamespace(name="Archit Mishra")),
        SimpleNamespace(id=15, candidate_id=115, candidate=SimpleNamespace(name="Classic")),
        SimpleNamespace(id=18, candidate_id=118, candidate=SimpleNamespace(name="Stale High Score")),
        SimpleNamespace(id=19, candidate_id=119, candidate=SimpleNamespace(name="No Saved Score")),
    ]
    evaluations = {
        12: SimpleNamespace(overall_score=52.9, analysis_status="partial"),
        15: SimpleNamespace(overall_score=45.0, analysis_status="partial"),
        18: SimpleNamespace(overall_score=99.0, analysis_status="completed"),
    }
    freshness = {
        12: {"unified_current": True},
        15: {"unified_current": True},
        18: {"unified_current": False},
        19: {"unified_current": False},
    }
    return applications, evaluations, freshness


@pytest.mark.parametrize(("question", "kind"), [
    ("What is the name of the best candidate?", "highest_ranked"),
    ("Who is the lowest-ranked scored applicant?", "lowest_ranked"),
    ("How many applicants are there?", "applicant_count"),
    ("What is Archit Mishra's rank?", "candidate_rank"),
    ("Show current saved overall scores", "overall_scores"),
    ("Which evaluations are partial, stale, or unavailable?", "evaluation_status"),
])
def test_deterministic_recruiter_question_classification(question, kind):
    assert deterministic_question_kind(question) == kind


@pytest.mark.parametrize(("question", "kind"), [
    ("what is the name of the best candidate", "highest_ranked"),
    ("Compare applicants using current saved evaluations and show which are partial or unavailable.", "evaluation_status"),
    ("who has applied for this job?", "candidate_names"),
    ("Which applicants have current saved evaluations?", "overall_scores"),
    ("Compare the top two applicants based on available evidence.", None),
])
def test_stage_three_exact_question_routing(question, kind):
    # The first four are direct saved-record queries; an evidence comparison
    # remains grounded RAG and must go through citation validation.
    assert deterministic_question_kind(question) == kind


def test_best_and_lowest_ranking_use_only_current_saved_unified_evaluations():
    applications, evaluations, freshness = _synthetic_scoring_scope()
    best = answer_deterministic_question(
        "What is the name of the best candidate?", job_id=9, applications=applications,
        evaluations=evaluations, freshness=freshness,
    )
    assert "Archit Mishra" in best["answer"]
    assert "52.9%" in best["answer"]
    assert "Partial" in best["answer"]
    assert "not a hiring recommendation" in best["answer"]
    assert {citation["application_id"] for citation in best["citations"]} == {12}
    assert "Stale High Score" not in best["answer"]
    assert "No Saved Score" not in best["answer"]

    lowest = answer_deterministic_question(
        "Who is the lowest-ranked scored applicant?", job_id=9, applications=applications,
        evaluations=evaluations, freshness=freshness,
    )
    assert "Classic" in lowest["answer"]
    assert "45.0%" in lowest["answer"]
    assert {citation["application_id"] for citation in lowest["citations"]} == {15}


def test_deterministic_scores_and_statuses_explain_stale_and_unscored_records():
    applications, evaluations, freshness = _synthetic_scoring_scope()
    answer = answer_deterministic_question(
        "Show current saved overall scores and evaluation status", job_id=9,
        applications=applications, evaluations=evaluations, freshness=freshness,
    )
    assert "Archit Mishra: evaluation is current and partial; saved overall score 52.9%" in answer["answer"]
    assert "Stale High Score: evaluation is stale and is not included in current ranking" in answer["answer"]
    assert "No Saved Score: evaluation is not scored and is not included in current ranking" in answer["answer"]
    assert len(answer["citations"]) == 4


def test_deterministic_ranking_respects_selected_application_scope():
    applications, evaluations, freshness = _synthetic_scoring_scope()
    selected = [applications[1], applications[2]]
    answer = answer_deterministic_question(
        "What is the name of the best candidate?", job_id=9, applications=selected,
        evaluations=evaluations, freshness=freshness, selected_scope=True,
    )
    assert "Classic" in answer["answer"]
    assert "Archit Mishra" not in answer["answer"]
    assert {citation["application_id"] for citation in answer["citations"]} == {15}


def test_provider_evidence_is_trimmed_to_configured_request_budget_and_keeps_scores():
    class BudgetProvider:
        model = "test-model"
        max_request_bytes = 8192
        user_message = None
        system_message = None

        def complete(self, *, system_message, user_message):
            self.system_message = system_message
            self.user_message = user_message
            payload = json.loads(user_message)
            source_ids = {row["source_id"] for row in payload["evidence"]}
            assert "SCORE-1" in source_ids
            body = {"model": self.model, "temperature": 0, "messages": [
                # Match the production request's explicit output bound.
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
            ]}
            body["max_completion_tokens"] = 1024
            assert len(json.dumps(body, ensure_ascii=False).encode("utf-8")) <= self.max_request_bytes
            return json.dumps({"answer_status": "answered", "claims": [{
                "text": "The saved evaluation is partial.", "kind": "calculated_score",
                "applicant_ref": "Applicant 1", "source_ids": ["SCORE-1"],
            }]})

    evidence = [EvidenceChunk(
        f"R{i}", "resume_analysis", "Applicant resume", "Technical evidence " + ("x" * 600),
        application_id=10, candidate_id=110,
    ) for i in range(30)]
    evidence.insert(0, EvidenceChunk(
        "SCORE-1", "unified_evaluation", "Current saved evaluation",
        '{"overall_score":52.9,"status":"partial"}', application_id=10,
        candidate_id=110, evidence_kind="calculated_score",
    ))
    provider = BudgetProvider()
    result = generate_grounded_answer("What is the current saved score?", evidence, provider=provider)
    rows = json.loads(provider.user_message)["evidence"]
    assert len(rows) < len(evidence)
    assert result["answer_status"] == "answered"
    assert result["citations"][0]["source_id"] == "SCORE-1"


def test_provider_rejects_oversized_serialized_request_without_sending_it(monkeypatch, caplog):
    from backend.app import recruiter_assistant

    def unexpected_post(*args, **kwargs):
        raise AssertionError("Oversized provider request must be rejected locally")

    monkeypatch.setattr(recruiter_assistant.requests, "post", unexpected_post)
    caplog.set_level(logging.WARNING, logger="backend.app.recruiter_assistant")
    provider = OpenAICompatibleProvider(
        "https://api.groq.com/openai/v1", "never-log-this-key", "test-model", max_request_bytes=4096
    )
    with pytest.raises(AssistantProviderError) as caught:
        provider.complete(system_message="system", user_message="private prompt " * 1000)
    assert caught.value.failure_category == "request_too_large"
    assert "request_size_budget_exceeded" in caplog.text
    assert "never-log-this-key" not in caplog.text
    assert "private prompt" not in caplog.text


def test_provider_completion_token_budget_is_bounded_and_configurable(monkeypatch):
    from backend.app import recruiter_assistant

    monkeypatch.setenv("INTELLIHIRE_RAG_MAX_COMPLETION_TOKENS", "768")
    assert recruiter_assistant._provider_completion_token_budget() == 768
    monkeypatch.setenv("INTELLIHIRE_RAG_MAX_COMPLETION_TOKENS", "9000")
    with pytest.raises(AssistantConfigurationError):
        recruiter_assistant._provider_completion_token_budget()


def test_malformed_provider_source_ids_are_ignored_safely():
    evidence = [EvidenceChunk("E0001", "resume_analysis", "Applicant 1", "Python project", application_id=10)]
    for malformed in (None, 7, "E0001", ["E0001", 7]):
        result = _parse_grounded_response(json.dumps({
            "answer_status": "answered",
            "claims": [{
                "text": "Python is evidenced.",
                "kind": "fact",
                "applicant_ref": "Applicant 1",
                "source_ids": malformed,
            }],
        }), evidence)
        assert result["answer_status"] == "insufficient_evidence"
        assert result["claims"] == []
        assert result["citations"] == []


@pytest.mark.parametrize(
    ("response_text", "expected_category"),
    [
        ("PRIVATE_PROVIDER_OUTPUT is not JSON", "answer_invalid_json"),
        (json.dumps({"answer_status": "answered", "claims": "PRIVATE_CLAIM"}), "answer_invalid_structure"),
    ],
)
def test_invalid_grounded_provider_output_logs_only_safe_failure_category(
    caplog, response_text, expected_category
):
    evidence = [EvidenceChunk("E0001", "resume_analysis", "Applicant 1", "Python project", application_id=10)]
    caplog.set_level(logging.WARNING, logger="backend.app.recruiter_assistant")

    with pytest.raises(AssistantProviderError) as caught:
        _parse_grounded_response(response_text, evidence)

    assert caught.value.failure_category == expected_category
    assert expected_category in caplog.text
    assert "PRIVATE_PROVIDER_OUTPUT" not in caplog.text
    assert "PRIVATE_CLAIM" not in caplog.text


def test_recruiter_assistant_request_schema_accepts_multiple_integer_application_ids():
    parsed = RecruiterAssistantRequest.model_validate({
        "question": "Compare selected applicants",
        "application_ids": [12, 13, 14],
        "context_questions": [],
    })
    assert parsed.application_ids == [12, 13, 14]


def test_assistant_validation_diagnostics_exclude_question_and_request_values(caplog):
    private_question = "PRIVATE QUESTION CONTENT"
    try:
        RecruiterAssistantRequest.model_validate({
            "question": private_question,
            "application_ids": [1, 2, 3],
            "context_questions": ["private previous question " * 30],
        })
    except ValidationError as error:
        request_error = RequestValidationError(error.errors())
    else:
        raise AssertionError("Expected an overlong context question to fail validation")

    request = Request({
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/jobs/42/assistant/ask",
        "raw_path": b"/jobs/42/assistant/ask",
        "query_string": b"",
        "headers": [],
        "client": ("testclient", 123),
        "server": ("testserver", 80),
    })
    caplog.set_level(logging.WARNING, logger="backend.app.main")
    response = asyncio.run(request_validation_error_handler(request, request_error))

    assert response.status_code == 422
    assert "context_questions" in caplog.text
    assert private_question not in caplog.text
    assert "private previous question" not in caplog.text


def test_provider_payload_redacts_identifiers_and_omits_internal_candidate_ids():
    class CapturingProvider:
        user_message = None

        def complete(self, *, system_message, user_message):
            self.user_message = user_message
            return json.dumps({
                "answer_status": "answered",
                "claims": [{
                    "text": "Python and SQL are listed.",
                    "kind": "fact",
                    "applicant_ref": "Applicant 1",
                    "source_ids": ["E0001"],
                }],
            })

    evidence = [EvidenceChunk(
        "E0001", "resume_extracted_text", "Candidate #101 · Application #10",
        "Name: Alex Candidate | Email: alex@example.test | Phone: 555-555-5555 | "
        "SSN: 123-45-6789 | DOB: 1990-01-02 | Address: 123 Main Street | "
        "Technical skills: Python and SQL.",
        application_id=10,
        candidate_id=101,
        section="resume",
    )]
    provider = CapturingProvider()

    result = generate_grounded_answer("Which skills are listed?", evidence, provider=provider)
    payload = json.loads(provider.user_message)
    serialized = json.dumps(payload)

    assert "Python and SQL" in serialized
    for private_value in ("alex@example.test", "555-555-5555", "123-45-6789", "1990-01-02", "123 Main Street", "Alex Candidate"):
        assert private_value not in serialized
    for sensitive_label in ("SSN:", "DOB:", "Address:"):
        assert sensitive_label.casefold() not in serialized.casefold()
    assert "candidate_id" not in serialized
    assert "application_id" not in serialized
    assert payload["evidence"][0]["applicant_ref"] == "Applicant 1"
    assert result["citations"][0]["application_id"] == 10


def test_structured_personal_fields_are_excluded_but_professional_evidence_remains():
    fields = list(_flatten_professional({
        "candidate_name": "Alex Candidate",
        "date_of_birth": "1990-01-02",
        "contact": {"email": "alex@example.test"},
        "technical_skills": {"Programming Languages": ["Python"]},
    }))
    serialized = json.dumps(fields)
    assert "Python" in serialized
    assert "Alex Candidate" not in serialized
    assert "1990-01-02" not in serialized
    assert "alex@example.test" not in serialized


def test_provider_rejects_redirect_without_contacting_redirect_destination(monkeypatch):
    from backend.app import recruiter_assistant

    response = _provider_response(307, {"message": "redirect target is private"})
    call = {}

    def fake_post(url, **kwargs):
        call["url"] = url
        call.update(kwargs)
        return response

    monkeypatch.setattr(recruiter_assistant.requests, "post", fake_post)
    provider = OpenAICompatibleProvider(
        "https://api.groq.com/openai/v1", "test-secret", "test-model"
    )
    with pytest.raises(AssistantProviderError) as caught:
        provider.complete(system_message="system", user_message="user")
    assert caught.value.status_code == 307
    assert call["allow_redirects"] is False
    assert call["url"] == "https://api.groq.com/openai/v1/chat/completions"


def _provider_response(status_code: int, body: bytes | dict) -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response.url = "https://api.groq.com/openai/v1/chat/completions"
    response._content = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
    response.headers["Content-Type"] = "application/json"
    return response


def test_groq_gpt_oss_20b_openai_compatible_success_uses_expected_request(monkeypatch):
    from backend.app import recruiter_assistant

    call = {}

    def fake_post(url, **kwargs):
        call["url"] = url
        call.update(kwargs)
        return _provider_response(200, {"choices": [{"message": {"content": "grounded response"}}]})

    monkeypatch.setattr(recruiter_assistant.requests, "post", fake_post)
    provider = OpenAICompatibleProvider(
        "https://api.groq.com/openai/v1", "test-only-api-key", "openai/gpt-oss-20b"
    )

    result = provider.complete(system_message="system prompt", user_message="user prompt")

    assert result == "grounded response"
    assert call["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer test-only-api-key"
    assert call["timeout"] == 30
    assert call["allow_redirects"] is False
    assert call["json"] == {
        "model": "openai/gpt-oss-20b",
        "temperature": 0,
        "max_completion_tokens": 1024,
        "messages": [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "user prompt"},
        ],
    }


def test_provider_adds_low_reasoning_effort_only_for_verified_groq_20b(monkeypatch):
    from backend.app import recruiter_assistant

    calls = []
    monkeypatch.setattr(
        recruiter_assistant.requests,
        "post",
        lambda url, **kwargs: (calls.append((url, kwargs)) or _provider_response(
            200, {"choices": [{"message": {"content": "ok"}}]}
        )),
    )
    provider = OpenAICompatibleProvider(
        "https://api.groq.com/openai/v1", "local-key", "openai/gpt-oss-20b"
    )

    assert provider.complete(
        system_message="system", user_message="user", reasoning_effort="low"
    ) == "ok"
    assert calls[0][1]["json"]["reasoning_effort"] == "low"

    denied_calls = []
    monkeypatch.setattr(
        recruiter_assistant.requests,
        "post",
        lambda *args, **kwargs: denied_calls.append((args, kwargs)),
    )
    for url, model, effort in (
        ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", "low"),
        ("https://provider.example/v1", "openai/gpt-oss-20b", "low"),
        ("https://api.groq.com/openai/v1", "openai/gpt-oss-20b", "xhigh"),
    ):
        with pytest.raises(AssistantConfigurationError):
            OpenAICompatibleProvider(url, "local-key", model).complete(
                system_message="system", user_message="user", reasoning_effort=effort
            )
    assert denied_calls == []


@pytest.mark.parametrize(
    ("base_url", "model", "expected_effort"),
    [
        ("https://api.groq.com/openai/v1", "openai/gpt-oss-20b", "low"),
        ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", None),
        ("https://provider.example/v1", "openai/gpt-oss-20b", None),
    ],
)
def test_grounded_recruiter_generation_uses_low_reasoning_only_for_verified_provider_model(
    base_url, model, expected_effort
):
    calls = []

    class CapturingProvider:
        def __init__(self):
            self.base_url = base_url
            self.model = model
            self.max_request_bytes = 16_000
            self.max_completion_tokens = 1024

        def complete(self, *, system_message, user_message, **kwargs):
            calls.append(kwargs)
            payload = json.loads(user_message)
            source_id = payload["evidence"][0]["source_id"]
            return json.dumps({
                "answer_status": "answered",
                "claims": [{
                    "text": "A synthetic technical strength is documented.",
                    "kind": "fact",
                    "applicant_ref": None,
                    "source_ids": [source_id],
                }],
            })

    result = generate_grounded_answer(
        "What documented technical strengths are available?",
        [EvidenceChunk("E0001", "resume_analysis", "Synthetic skills", "Python and SQL are listed.")],
        provider=CapturingProvider(),
    )

    assert result["answer_status"] == "answered"
    assert len(calls) == 1
    if expected_effort is None:
        assert calls[0] == {}
    else:
        assert calls[0] == {"reasoning_effort": expected_effort}


@pytest.mark.parametrize(
    ("status_code", "body", "expected_category", "expected_code", "expected_type", "safe_message"),
    [
        (401, b'{"error":{"code":"invalid_api_key","type":"authentication_error","message":"SECRET_VALUE"}}', "authentication_failed", "invalid_api_key", "authentication_error", "Provider authentication failed."),
        (403, b'{"error":{"code":"permission_denied","type":"permission_error","message":"Permission denied"}}', "permission_denied", "permission_denied", "permission_error", "Provider permission denied."),
        (403, b'{"error":{"code":"model_decommissioned","type":"permission_error","message":"PRIVATE_PROMPT"}}', "model_unavailable", "model_decommissioned", "permission_error", "The configured model is unavailable."),
        (404, b'{"error":{"message":"PRIVATE_RESUME"}}', "resource_unavailable", "unclassified", "unclassified", "The provider resource was not found."),
        (429, b'{"error":{"code":"rate_limit_exceeded","type":"rate_limit_exceeded","message":"PRIVATE_RESUME"}}', "rate_limited", "rate_limit_exceeded", "rate_limit_exceeded", "The provider rate limit was reached."),
    ],
)
def test_provider_http_errors_log_only_safe_status_and_code(
    monkeypatch, caplog, status_code, body, expected_category, expected_code, expected_type, safe_message
):
    from backend.app import recruiter_assistant

    response = _provider_response(status_code, body)
    call = {}

    def fake_post(url, **kwargs):
        call["url"] = url
        call.update(kwargs)
        return response

    monkeypatch.setattr(recruiter_assistant.requests, "post", fake_post)
    caplog.set_level("ERROR", logger="backend.app.recruiter_assistant")
    provider = OpenAICompatibleProvider(
        "https://api.groq.com/openai/v1", "test-only-api-key", "test-model"
    )

    with pytest.raises(AssistantProviderError) as caught:
        provider.complete(system_message="PRIVATE_SYSTEM_PROMPT", user_message="PRIVATE_USER_PROMPT")

    assert caught.value.status_code == status_code
    assert caught.value.provider_code == expected_category
    assert f"status={status_code}" in caplog.text
    assert f"code={expected_code}" in caplog.text
    assert f"type={expected_type}" in caplog.text
    assert f"message={safe_message}" in caplog.text
    assert "model=test-model" in caplog.text
    assert "endpoint_host=api.groq.com endpoint_path=/openai/v1/chat/completions" in caplog.text
    assert f"message_chars=system:{len('PRIVATE_SYSTEM_PROMPT')},user:{len('PRIVATE_USER_PROMPT')}" in caplog.text
    assert "payload_fields=model,temperature,max_completion_tokens,messages" in caplog.text
    assert f"request_bytes={len(json.dumps(call['json'], ensure_ascii=False).encode('utf-8'))}" in caplog.text
    assert "max_completion_tokens=1024" in caplog.text
    assert "structured_output_requested=False" in caplog.text
    for secret_or_content in (
        "SECRET_VALUE", "PRIVATE_PROMPT", "PRIVATE_RESUME", "test-only-api-key", "Provider message",
        "PRIVATE_SYSTEM_PROMPT", "PRIVATE_USER_PROMPT",
    ):
        assert secret_or_content not in caplog.text
    assert "test-only-api-key" not in str(caught.value)


@pytest.mark.parametrize(
    ("parameter", "expected_category", "expected_parameter", "with_schema"),
    [
        ("reasoning_effort", "provider_parameter_rejected", "reasoning_effort", False),
        ("logit_bias", "unsupported_provider_parameter", "logit_bias", False),
        ("response_format", "structured_output_schema_rejected", "response_format", True),
        ("max_completion_tokens", "completion_budget_rejected", "max_completion_tokens", False),
        ("X-Injected\nAuthorization: Bearer test-only-api-key", "invalid_request", "unclassified", False),
    ],
)
def test_provider_http400_classifies_allowlisted_parameters_without_leaking_content(
    monkeypatch, caplog, parameter, expected_category, expected_parameter, with_schema
):
    from backend.app import recruiter_assistant

    private_values = (
        "PRIVATE_PROVIDER_BODY", "PRIVATE_FAILED_GENERATION", "PRIVATE_RESUME_EXCERPT",
        "test-only-api-key", "PRIVATE_SYSTEM_PROMPT", "PRIVATE_USER_PROMPT",
    )
    response = _provider_response(400, {
        "error": {
            "code": "invalid_request_error",
            "type": "invalid_request_error",
            "param": parameter,
            "message": "PRIVATE_PROVIDER_BODY PRIVATE_FAILED_GENERATION",
        }
    })
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return response

    monkeypatch.setattr(recruiter_assistant.requests, "post", fake_post)
    caplog.set_level("ERROR", logger="backend.app.recruiter_assistant")
    provider = OpenAICompatibleProvider(
        "https://api.groq.com/openai/v1", "test-only-api-key", "openai/gpt-oss-20b"
    )
    kwargs = {"system_message": "PRIVATE_SYSTEM_PROMPT", "user_message": "PRIVATE_USER_PROMPT"}
    if with_schema:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "test_schema", "strict": True, "schema": {"type": "object"}},
        }

    with pytest.raises(AssistantProviderError) as caught:
        provider.complete(**kwargs)

    assert caught.value.status_code == 400
    assert caught.value.failure_category == expected_category
    assert f"category={expected_category}" in caplog.text
    assert f"rejected_parameter={expected_parameter}" in caplog.text
    assert "code=invalid_request_error" in caplog.text
    assert "type=invalid_request_error" in caplog.text
    assert f"structured_output_requested={with_schema}" in caplog.text
    assert "max_completion_tokens=1024" in caplog.text
    assert len(calls) == 1  # HTTP 400 is never retried.
    payload = calls[0][1]["json"]
    expected_fields = "model,temperature,max_completion_tokens,messages" + (
        ",response_format" if with_schema else ""
    )
    assert f"payload_fields={expected_fields}" in caplog.text
    assert f"request_bytes={len(json.dumps(payload, ensure_ascii=False).encode('utf-8'))}" in caplog.text
    for private_value in private_values:
        assert private_value not in caplog.text
        assert private_value not in str(caught.value)


def test_provider_http400_unknown_error_values_are_unclassified(monkeypatch, caplog):
    from backend.app import recruiter_assistant

    response = _provider_response(400, {
        "error": {
            "code": "INVALID\nSECRET",
            "type": "type-with-prompt-content",
            "param": "private.resume.text",
            "message": "PRIVATE_PROVIDER_BODY PRIVATE_RESUME",
        }
    })
    monkeypatch.setattr(recruiter_assistant.requests, "post", lambda *_args, **_kwargs: response)
    caplog.set_level("ERROR", logger="backend.app.recruiter_assistant")
    provider = OpenAICompatibleProvider("https://api.groq.com/openai/v1", "local-key", "test-model")

    with pytest.raises(AssistantProviderError) as caught:
        provider.complete(system_message="PRIVATE_GENERATION", user_message="PRIVATE_RESUME")

    assert caught.value.failure_category == "unclassified"
    assert "category=unclassified" in caplog.text
    assert "code=unclassified" in caplog.text
    assert "type=unclassified" in caplog.text
    assert "rejected_parameter=unclassified" in caplog.text
    for value in ("INVALID", "SECRET", "type-with-prompt-content", "private.resume.text", "PRIVATE_PROVIDER_BODY", "PRIVATE_RESUME", "PRIVATE_GENERATION", "local-key"):
        assert value not in caplog.text


def test_provider_http400_allowlisted_error_type_classifies_missing_code_and_param_safely(monkeypatch, caplog):
    from backend.app import recruiter_assistant

    response = _provider_response(400, {
        "error": {
            "type": "invalid_request_error",
            "message": "PRIVATE_UNCLASSIFIED_PROVIDER_DETAILS PRIVATE_RESUME",
        }
    })
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return response

    monkeypatch.setattr(recruiter_assistant.requests, "post", fake_post)
    caplog.set_level("ERROR", logger="backend.app.recruiter_assistant")
    provider = OpenAICompatibleProvider("https://api.groq.com/openai/v1", "local-key", "test-model")

    with pytest.raises(AssistantProviderError) as caught:
        provider.complete(system_message="PRIVATE_PROMPT", user_message="PRIVATE_RESUME")

    assert caught.value.failure_category == "invalid_request"
    assert "category=invalid_request" in caplog.text
    assert "code=unclassified" in caplog.text
    assert "type=invalid_request_error" in caplog.text
    assert "rejected_parameter=unclassified" in caplog.text
    assert len(calls) == 1
    for private_value in (
        "PRIVATE_UNCLASSIFIED_PROVIDER_DETAILS", "PRIVATE_RESUME", "PRIVATE_PROMPT", "local-key",
    ):
        assert private_value not in caplog.text
        assert private_value not in str(caught.value)


@pytest.mark.parametrize(
    ("provider_message", "expected_category"),
    [
        ("response_format json_schema is not supported", "unsupported_response_format"),
        ("Invalid JSON Schema: schema validation failed", "invalid_json_schema"),
        ("Unsupported JSON Schema keyword minItems", "unsupported_schema_keyword"),
        ("temperature is unsupported for this endpoint", "unsupported_temperature"),
        ("max_completion_tokens is out of range", "invalid_completion_token_limit"),
        ("reasoning_effort high is not supported", "unsupported_reasoning_configuration"),
        ("temperature is not supported for model openai/gpt-oss-20b", "model_parameter_restricted"),
        ("model openai/gpt-oss-20b does not support response_format", "model_parameter_restricted"),
        ("unrecognized failure PRIVATE_RESUME api-key=do-not-log", "invalid_request"),
    ],
)
def test_provider_message_patterns_map_to_fixed_safe_categories(
    monkeypatch, caplog, provider_message, expected_category
):
    from backend.app import recruiter_assistant

    response = _provider_response(400, {
        "error": {
            "code": "provider-specific-unknown-code",
            "type": "invalid_request_error",
            "param": "provider.private_field",
            "message": provider_message,
        }
    })
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return response

    monkeypatch.setattr(recruiter_assistant.requests, "post", fake_post)
    caplog.set_level("ERROR", logger="backend.app.recruiter_assistant")
    provider = OpenAICompatibleProvider(
        "https://api.groq.com/openai/v1", "local-provider-key", "openai/gpt-oss-20b"
    )

    with pytest.raises(AssistantProviderError) as caught:
        provider.complete(system_message="PRIVATE_GENERATION", user_message="PRIVATE_RESUME")

    assert caught.value.failure_category == expected_category
    assert f"category={expected_category}" in caplog.text
    assert "code=unclassified" in caplog.text
    assert "rejected_parameter=unclassified" in caplog.text
    assert len(calls) == 1
    for private_value in (
        provider_message, "PRIVATE_RESUME", "do-not-log", "PRIVATE_GENERATION", "local-provider-key",
    ):
        assert private_value not in caplog.text
        assert private_value not in str(caught.value)


@pytest.mark.parametrize(
    "body",
    [
        b"malformed PRIVATE_PROVIDER_BODY",
        b'{"choices":[{"message":{"content":17}}]}',
        b'{"unexpected":"PRIVATE_PROVIDER_BODY"}',
    ],
)
def test_malformed_provider_responses_fail_safely(monkeypatch, caplog, body):
    from backend.app import recruiter_assistant

    response = _provider_response(200, body)
    monkeypatch.setattr(recruiter_assistant.requests, "post", lambda *_args, **_kwargs: response)
    caplog.set_level("ERROR", logger="backend.app.recruiter_assistant")
    provider = OpenAICompatibleProvider(
        "https://api.groq.com/openai/v1", "test-only-api-key", "test-model"
    )

    with pytest.raises(AssistantProviderError, match="unusable response"):
        provider.complete(system_message="PRIVATE_SYSTEM_PROMPT", user_message="PRIVATE_USER_PROMPT")

    assert "PRIVATE_PROVIDER_BODY" not in caplog.text
    assert "PRIVATE_SYSTEM_PROMPT" not in caplog.text
    assert "PRIVATE_USER_PROMPT" not in caplog.text
    assert "test-only-api-key" not in caplog.text


def test_provider_timeout_returns_safe_error(monkeypatch, caplog):
    from backend.app import recruiter_assistant

    def timeout(*_args, **_kwargs):
        raise requests.exceptions.Timeout("PRIVATE_PROMPT test-only-api-key")

    monkeypatch.setattr(recruiter_assistant.requests, "post", timeout)
    caplog.set_level("ERROR", logger="backend.app.recruiter_assistant")
    provider = OpenAICompatibleProvider(
        "https://api.groq.com/openai/v1", "test-only-api-key", "test-model"
    )

    with pytest.raises(AssistantProviderError, match="temporarily unavailable") as caught:
        provider.complete(system_message="PRIVATE_SYSTEM_PROMPT", user_message="PRIVATE_USER_PROMPT")

    assert caught.value.failure_category == "provider_timeout"
    assert "Timeout" in caplog.text
    assert "PRIVATE_PROMPT" not in caplog.text
    assert "test-only-api-key" not in caplog.text
    assert "PRIVATE_SYSTEM_PROMPT" not in caplog.text
    assert "PRIVATE_USER_PROMPT" not in caplog.text


def test_provider_reports_truncated_completion_without_exposing_content(monkeypatch, caplog):
    from backend.app import recruiter_assistant

    response = _provider_response(
        200,
        b'{"choices":[{"finish_reason":"length","message":{"content":"PRIVATE_TRUNCATED_CONTENT"}}]}',
    )
    monkeypatch.setattr(recruiter_assistant.requests, "post", lambda *_args, **_kwargs: response)
    caplog.set_level("WARNING", logger="backend.app.recruiter_assistant")
    provider = OpenAICompatibleProvider(
        "https://api.groq.com/openai/v1", "test-only-api-key", "test-model"
    )

    with pytest.raises(AssistantProviderError) as caught:
        provider.complete(system_message="PRIVATE_SYSTEM_PROMPT", user_message="PRIVATE_USER_PROMPT")

    assert caught.value.failure_category == "provider_response_incomplete"
    assert "PRIVATE_TRUNCATED_CONTENT" not in caplog.text
    assert "PRIVATE_SYSTEM_PROMPT" not in caplog.text
    assert "PRIVATE_USER_PROMPT" not in caplog.text
    assert "test-only-api-key" not in caplog.text


def test_sensitive_characteristic_questions_are_declined():
    assert question_is_sensitive_or_non_job_related("Does this candidate seem confident?")
    assert question_is_sensitive_or_non_job_related("What is the candidate's age?")
    assert not question_is_sensitive_or_non_job_related("What Python project evidence is available?")


def test_recruiter_assistant_is_scoped_to_owned_job_and_applications(
    client, db_session, monkeypatch
):
    owner = register_user(client, role="recruiter")
    another_recruiter = register_user(client, role="recruiter")
    candidate = register_user(client, role="candidate")
    owner_user = db_session.query(User).filter(User.id == owner["id"]).first()
    other_user = db_session.query(User).filter(User.id == another_recruiter["id"]).first()
    candidate_user = db_session.query(User).filter(User.id == candidate["id"]).first()
    job, application = _make_job_application(
        db_session,
        recruiter_id=owner_user.id,
        candidate_id=candidate_user.id,
        description="Required: Python and SQL for data pipeline development.",
    )
    foreign_job, foreign_application = _make_job_application(
        db_session,
        recruiter_id=other_user.id,
        candidate_id=candidate_user.id,
        description="Required: Java and Oracle.",
        add_resume=False,
    )

    observed = {}

    def fake_answer(question, evidence, *, context_questions=None):
        observed["question"] = question
        observed["evidence"] = [item.as_dict() for item in evidence]
        source = next(item for item in evidence if item.source_type == "resume_extracted_text")
        return {
            "answer_status": "answered",
            "answer": "The retrieved resume text mentions Python and SQL.",
            "claims": [{"text": "Python and SQL are mentioned.", "kind": "fact", "source_ids": [source.source_id]}],
            "citations": [source.as_dict()],
            "warnings": [],
        }

    monkeypatch.setattr("backend.app.main.generate_grounded_answer", fake_answer)
    token = login_user(client, owner["email"])
    response = client.post(
        f"/jobs/{job.id}/assistant/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "Which technical skills are evidenced?"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["job_id"] == job.id
    assert body["citations"][0]["application_id"] == application.id
    assert all("Oracle" not in item["excerpt"] for item in observed["evidence"])
    assert all(item.get("application_id") != foreign_application.id for item in observed["evidence"])
    assert "private@example.test" not in str(body)
    assert "555-555-5555" not in str(body)

    forbidden_application = client.post(
        f"/jobs/{job.id}/assistant/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "Compare these applicants", "application_ids": [foreign_application.id]},
    )
    assert forbidden_application.status_code == 404

    foreign_job_response = client.post(
        f"/jobs/{foreign_job.id}/assistant/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "Summarize applicants"},
    )
    assert foreign_job_response.status_code == 404


def test_recruiter_assistant_accepts_three_selected_applications(client, db_session, monkeypatch):
    recruiter = register_user(client, role="recruiter")
    recruiter_user = db_session.query(User).filter_by(id=recruiter["id"]).one()
    candidates = [register_user(client, role="candidate") for _ in range(3)]
    candidate_users = [db_session.query(User).filter_by(id=item["id"]).one() for item in candidates]
    job, first_application = _make_job_application(
        db_session,
        recruiter_id=recruiter_user.id,
        candidate_id=candidate_users[0].id,
        description="Required: Python and SQL.",
    )
    applications = [first_application]
    for candidate_user in candidate_users[1:]:
        application = Application(job_id=job.id, candidate_id=candidate_user.id)
        db_session.add(application)
        db_session.flush()
        db_session.add(Resume(
            candidate_id=candidate_user.id,
            filename="synthetic.pdf",
            file_path=f"private-test-key-{candidate_user.id}",
            extracted_text=(
                "Candidate Name\nEmail: private@example.test\nPhone: 555-555-5555\n"
                "Location: Example City\nPortfolio: https://example.test\n"
                "Technical skills: Python, SQL.\nProject: built a data pipeline."
            ),
            structured_analysis={
                "technical_skills": {"Programming Languages": ["Python"], "Databases": ["SQL"]},
                "projects": [{"title": "Data pipeline", "description": "Built with Python and SQL."}],
            },
        ))
        applications.append(application)
    db_session.commit()

    observed = {}

    def fake_answer(question, evidence, *, context_questions=None):
        observed["application_ids"] = {
            item.application_id for item in evidence if item.application_id is not None
        }
        return {
            "answer_status": "insufficient_evidence",
            "answer": "The retrieved evidence is insufficient to compare all selected applicants.",
            "claims": [],
            "citations": [],
            "warnings": [],
        }

    monkeypatch.setattr("backend.app.main.generate_grounded_answer", fake_answer)
    token = login_user(client, recruiter["email"])
    selected_ids = [application.id for application in applications]
    response = client.post(
        f"/jobs/{job.id}/assistant/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "question": "Compare the top two applicants based on available evidence.",
            "application_ids": selected_ids,
        },
    )
    assert response.status_code == 200, response.text
    assert observed["application_ids"] == set(selected_ids)


def test_deterministic_record_questions_do_not_use_groq_even_with_prior_context(
    client, db_session, monkeypatch
):
    recruiter = register_user(client, role="recruiter")
    owner = db_session.query(User).filter_by(id=recruiter["id"]).one()
    candidate = register_user(client, role="candidate")
    candidate_row = db_session.query(User).filter_by(id=candidate["id"]).one()
    candidate_row.name = "Scoped Synthetic Candidate"
    job, application = _make_job_application(
        db_session, recruiter_id=owner.id, candidate_id=candidate_row.id,
        description="Machine learning engineering role.", add_resume=False,
    )

    def unexpected_provider(*_args, **_kwargs):
        raise AssertionError("Direct saved-record questions must not call Groq")

    monkeypatch.setattr("backend.app.main.generate_grounded_answer", unexpected_provider)
    monkeypatch.setattr("backend.app.main._recruiter_assistant_freshness", lambda _app, _db: {"unified_current": False})
    token = login_user(client, recruiter["email"])
    questions = (
        "what is the name of the best candidate",
        "Compare applicants using current saved evaluations and show which are partial or unavailable.",
        "who has applied for this job?",
        "Which applicants have current saved evaluations?",
    )
    for question in questions:
        response = client.post(
            f"/jobs/{job.id}/assistant/ask",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": question,
                "application_ids": [application.id],
                "context_questions": ["A prior context-only question."],
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["citations"]
        assert all(
            item.get("application_id") in {None, application.id}
            for item in response.json()["citations"]
        )


def test_exact_saved_evaluation_comparison_is_deterministic_for_two_selected_apps(
    client, db_session, monkeypatch
):
    recruiter = register_user(client, role="recruiter")
    owner = db_session.query(User).filter_by(id=recruiter["id"]).one()
    candidates = [register_user(client, role="candidate") for _ in range(2)]
    candidate_rows = [db_session.query(User).filter_by(id=item["id"]).one() for item in candidates]
    candidate_rows[0].name = "Synthetic Partial Candidate"
    candidate_rows[1].name = "Synthetic Unavailable Candidate"
    job, first = _make_job_application(
        db_session, recruiter_id=owner.id, candidate_id=candidate_rows[0].id,
        description="Machine learning role.", add_resume=False,
    )
    second = Application(job_id=job.id, candidate_id=candidate_rows[1].id)
    db_session.add(second)
    db_session.flush()
    db_session.add(UnifiedCandidateEvaluation(
        application_id=first.id,
        candidate_id=candidate_rows[0].id,
        job_id=job.id,
        resume_score=52.9,
        video_analysis_score=None,
        overall_score=52.9,
        configured_weights={"resume": 0.8, "video": 0.2},
        effective_weights={"resume": 1.0},
        contributions={"resume": 52.9},
        components={"resume": {"score": 52.9, "available": True}},
        available_components=["resume"],
        unavailable_components=["video"],
        available_component_count=1,
        unavailable_component_count=1,
        analysis_status="partial",
        scoring_version="unified-test",
        resume_source_fingerprint="a" * 64,
        matching_source_fingerprint="b" * 64,
        video_source_fingerprint=None,
        source_fingerprint="c" * 64,
        source_fingerprints={},
        warnings=[],
    ))
    db_session.flush()
    freshness_calls = []

    def freshness(application, _db):
        freshness_calls.append(application.id)
        return {"unified_current": application.id == first.id}

    def forbidden_groq(*_args, **_kwargs):
        raise AssertionError("Saved evaluation comparison must not invoke Groq")

    monkeypatch.setattr("backend.app.main._recruiter_assistant_freshness", freshness)
    monkeypatch.setattr("backend.app.main.generate_grounded_answer", forbidden_groq)
    token = login_user(client, recruiter["email"])
    body = {
        "question": "Compare applicants using current saved evaluations and show which are partial or unavailable.",
        "application_ids": [second.id, first.id],
        "context_questions": ["Previous turn asked for project evidence."],
    }
    response = client.post(
        f"/jobs/{job.id}/assistant/ask", headers={"Authorization": f"Bearer {token}"}, json=body,
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["answer_status"] == "answered"
    assert "52.9%" in result["answer"] and "Partial" in result["answer"]
    assert "not scored" in result["answer"]
    assert "Synthetic Unavailable Candidate" in result["answer"]
    assert {citation["application_id"] for citation in result["citations"]} == {first.id, second.id}
    assert set(freshness_calls) == {first.id, second.id}

    # A saved but stale score is reported as stale and its numeric value never
    # enters the answer or citations as a current score.
    db_session.add(UnifiedCandidateEvaluation(
        application_id=second.id,
        candidate_id=candidate_rows[1].id,
        job_id=job.id,
        resume_score=99.0,
        video_analysis_score=None,
        overall_score=99.0,
        configured_weights={"resume": 0.8, "video": 0.2},
        effective_weights={"resume": 1.0},
        contributions={"resume": 99.0},
        components={"resume": {"score": 99.0, "available": True}},
        available_components=["resume"],
        unavailable_components=["video"],
        available_component_count=1,
        unavailable_component_count=1,
        analysis_status="partial",
        scoring_version="unified-test",
        resume_source_fingerprint="d" * 64,
        matching_source_fingerprint="e" * 64,
        video_source_fingerprint=None,
        source_fingerprint="f" * 64,
        source_fingerprints={},
        warnings=[],
    ))
    db_session.flush()
    freshness_calls.clear()
    response = client.post(
        f"/jobs/{job.id}/assistant/ask", headers={"Authorization": f"Bearer {token}"}, json=body,
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert "evaluation is stale" in result["answer"]
    assert "99.0%" not in result["answer"]
    assert {citation["application_id"] for citation in result["citations"]} == {first.id, second.id}


@pytest.mark.parametrize(
    ("failure_category", "status_code", "expected_status"),
    [
        ("request_too_large", 413, 413),
        ("rate_limited", 429, 429),
        ("provider_timeout", None, 504),
        ("provider_transport_error", None, 503),
        ("provider_failure", 403, 502),
    ],
)
def test_assistant_maps_provider_failures_to_safe_retry_statuses(
    client, db_session, monkeypatch, failure_category, status_code, expected_status
):
    recruiter = register_user(client, role="recruiter")
    owner = db_session.query(User).filter_by(id=recruiter["id"]).one()
    candidate = register_user(client, role="candidate")
    candidate_row = db_session.query(User).filter_by(id=candidate["id"]).one()
    job, _application = _make_job_application(
        db_session, recruiter_id=owner.id, candidate_id=candidate_row.id,
        description="Machine learning engineering role.", add_resume=False,
    )

    def fail_generation(*_args, **_kwargs):
        raise AssistantProviderError(
            "private provider detail", status_code=status_code,
            failure_category=failure_category,
        )

    monkeypatch.setattr("backend.app.main.generate_grounded_answer", fail_generation)
    monkeypatch.setattr("backend.app.main._job_is_currently_analyzed", lambda _job: False)
    monkeypatch.setattr("backend.app.main._recruiter_assistant_freshness", lambda _app, _db: {})
    token = login_user(client, recruiter["email"])
    response = client.post(
        f"/jobs/{job.id}/assistant/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "Summarize job-related project evidence."},
    )
    assert response.status_code == expected_status, response.text
    assert "private provider detail" not in response.text


def test_candidate_name_question_uses_selected_authorized_application_without_provider(
    client, db_session, monkeypatch
):
    from backend.app.main import ask_recruiter_assistant

    recruiter = register_user(client, role="recruiter")
    owner = db_session.query(User).filter_by(id=recruiter["id"]).one()
    candidate = register_user(client, role="candidate")
    candidate_row = db_session.query(User).filter_by(id=candidate["id"]).one()
    candidate_row.name = "Synthetic Applicant"
    job, application = _make_job_application(
        db_session, recruiter_id=owner.id, candidate_id=candidate_row.id,
        description="Machine learning engineering role.", add_resume=False,
    )
    db_session.flush()

    def unexpected_provider_call(*args, **kwargs):
        raise AssertionError("Simple candidate-name question must not call the LLM provider")

    monkeypatch.setattr("backend.app.main.generate_grounded_answer", unexpected_provider_call)
    token = login_user(client, recruiter["email"])
    response = client.post(
        f"/jobs/{job.id}/assistant/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "question": "What is the name of the candidate who has applied right now?",
            "application_ids": [application.id],
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer_status"] == "answered"
    assert "Synthetic Applicant" in body["answer"]
    assert body["claims"][0]["application_id"] == application.id
    assert body["citations"][0]["source_type"] == "application_record"
    assert body["citations"][0]["application_id"] == application.id

    missing_or_foreign = client.post(
        f"/jobs/{job.id}/assistant/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "Who applied?", "application_ids": [application.id + 99999]},
    )
    assert missing_or_foreign.status_code == 404

    other_recruiter = register_user(client, role="recruiter")
    other_token = login_user(client, other_recruiter["email"])
    forbidden_job = client.post(
        f"/jobs/{job.id}/assistant/ask",
        headers={"Authorization": f"Bearer {other_token}"},
        json={"question": "Who applied?", "application_ids": [application.id]},
    )
    assert forbidden_job.status_code == 404


def test_assistant_best_candidate_uses_selected_current_unified_evaluations(client, db_session, monkeypatch):
    recruiter = register_user(client, role="recruiter")
    owner = db_session.query(User).filter_by(id=recruiter["id"]).one()
    candidate_specs = [
        ("Archit Mishra", 52.9, "partial", True),
        ("Classic", 45.0, "partial", True),
        ("Stale High Score", 99.0, "completed", False),
        ("Unscored Applicant", None, None, False),
        ("Outside Selected Scope", 100.0, "completed", True),
    ]
    applications = []
    current_ids = set()
    for name, score, status, current in candidate_specs:
        account = register_user(client, role="candidate")
        candidate = db_session.query(User).filter_by(id=account["id"]).one()
        candidate.name = name
        job, application = _make_job_application(
            db_session, recruiter_id=owner.id, candidate_id=candidate.id,
            description="Machine learning engineering role.", add_resume=False,
        ) if not applications else (job, None)
        if application is None:
            application = Application(job_id=job.id, candidate_id=candidate.id)
            db_session.add(application)
            db_session.flush()
        applications.append(application)
        if current:
            current_ids.add(application.id)
        if score is not None:
            db_session.add(UnifiedCandidateEvaluation(
                application_id=application.id,
                candidate_id=candidate.id,
                job_id=job.id,
                resume_score=score,
                video_analysis_score=None,
                overall_score=score,
                configured_weights={"resume": 0.8, "video": 0.2},
                effective_weights={"resume": 1.0},
                contributions={"resume": score},
                components={"resume": {"score": score, "available": True}},
                available_components=["resume"],
                unavailable_components=["video"],
                available_component_count=1,
                unavailable_component_count=1,
                analysis_status=status,
                scoring_version="unified-test",
                resume_source_fingerprint="a" * 64,
                matching_source_fingerprint="b" * 64,
                video_source_fingerprint=None,
                source_fingerprint=f"{application.id:064d}"[-64:],
                source_fingerprints={},
                warnings=[],
            ))
    db_session.flush()
    job = db_session.query(Job).filter_by(recruiter_id=owner.id).order_by(Job.id.desc()).first()
    freshness_calls = []

    def fake_freshness(application, db):
        freshness_calls.append(application.id)
        return {"unified_current": application.id in current_ids}

    def unexpected_provider(*args, **kwargs):
        raise AssertionError("Deterministic ranking questions must not call Groq")

    monkeypatch.setattr("backend.app.main._recruiter_assistant_freshness", fake_freshness)
    monkeypatch.setattr("backend.app.main.generate_grounded_answer", unexpected_provider)
    token = login_user(client, recruiter["email"])
    selected_ids = [item.id for item in applications[:4]]
    response = client.post(
        f"/jobs/{job.id}/assistant/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "question": "What is the name of the best candidate?",
            "application_ids": selected_ids,
            "context_questions": ["Compare their saved evaluations."],
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert "Archit Mishra" in body["answer"]
    assert "52.9%" in body["answer"]
    assert "Partial" in body["answer"]
    assert "not a hiring recommendation" in body["answer"]
    assert "Stale High Score" not in body["answer"]
    assert "Unscored Applicant" not in body["answer"]
    assert "Outside Selected Scope" not in body["answer"]
    assert [citation["application_id"] for citation in body["citations"]] == [applications[0].id]
    assert set(freshness_calls) == set(selected_ids)

    other_recruiter = register_user(client, role="recruiter")
    other_token = login_user(client, other_recruiter["email"])
    denied = client.post(
        f"/jobs/{job.id}/assistant/ask",
        headers={"Authorization": f"Bearer {other_token}"},
        json={"question": "What is the name of the best candidate?", "application_ids": [applications[0].id]},
    )
    assert denied.status_code == 404


def test_recruiter_assistant_validation_logs_only_safe_metadata(client, db_session, caplog):
    recruiter = register_user(client, role="recruiter")
    token = login_user(client, recruiter["email"])
    private_question = "PRIVATE QUERY CONTENT THAT MUST NOT BE LOGGED"
    caplog.set_level("WARNING", logger="backend.app.main")

    response = client.post(
        "/jobs/999/assistant/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": private_question, "context_questions": ["x" * 501]},
    )

    assert response.status_code == 422
    assert "Recruiter assistant request validation failed" in caplog.text
    assert "context_questions" in caplog.text
    assert private_question not in caplog.text
    assert "x" * 501 not in caplog.text
    assert token not in caplog.text


def test_candidate_cannot_use_recruiter_assistant(client):
    candidate = register_user(client, role="candidate")
    token = login_user(client, candidate["email"])
    response = client.post(
        "/jobs/1/assistant/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "Summarize applicants"},
    )
    assert response.status_code == 403


def test_assistant_configuration_error_does_not_include_secret(monkeypatch):
    from backend.app import recruiter_assistant

    monkeypatch.delenv("INTELLIHIRE_RAG_API_BASE_URL", raising=False)
    monkeypatch.delenv("INTELLIHIRE_RAG_API_KEY", raising=False)
    monkeypatch.delenv("INTELLIHIRE_RAG_MODEL", raising=False)
    try:
        recruiter_assistant._provider_configuration()
    except AssistantConfigurationError as exc:
        assert "API key" in str(exc)
        assert "Bearer" not in str(exc)
        assert "Recruiter AI" not in str(exc)
    else:
        raise AssertionError("Expected missing provider configuration to be rejected")


def test_assistant_rejects_insecure_remote_provider_url(monkeypatch):
    from backend.app import recruiter_assistant

    monkeypatch.setenv("INTELLIHIRE_RAG_API_BASE_URL", "http://provider.example/v1")
    monkeypatch.setenv("INTELLIHIRE_RAG_API_KEY", "test-only-key")
    monkeypatch.setenv("INTELLIHIRE_RAG_MODEL", "test-model")
    try:
        recruiter_assistant._provider_configuration()
    except AssistantConfigurationError as exc:
        assert "URL is invalid" in str(exc)
        assert "test-only-key" not in str(exc)
    else:
        raise AssertionError("Expected insecure remote provider URL to be rejected")


def test_assistant_rejects_malformed_and_out_of_range_provider_ports(monkeypatch):
    from backend.app import recruiter_assistant

    monkeypatch.setenv("INTELLIHIRE_RAG_API_KEY", "test-only-key")
    monkeypatch.setenv("INTELLIHIRE_RAG_MODEL", "test-model")
    for url in (
        "https://provider.example:not-a-port/v1",
        "https://provider.example:65536/v1",
        "https://provider.example:/v1",
    ):
        monkeypatch.setenv("INTELLIHIRE_RAG_API_BASE_URL", url)
        try:
            recruiter_assistant._provider_configuration()
        except AssistantConfigurationError as exc:
            assert "URL is invalid" in str(exc)
            assert "test-only-key" not in str(exc)
        else:
            raise AssertionError("Expected invalid provider port to be rejected")


@pytest.mark.parametrize(("question", "kind"), [
    ("who do you think I should Select?", "highest_ranked"),
    ("Why is Classic second?", "ranking_explanation"),
    ("Compare the first and second candidates", "rank_comparison"),
    ("Which candidates should I consider for further interviews?", "ranked_candidates"),
])
def test_recruiter_natural_ranking_intents(question, kind):
    assert deterministic_question_kind(question, candidate_names=["Classic", "Other Candidate"]) == kind


def test_ranking_ordinal_and_case_insensitive_scoped_name_resolution():
    applications = [
        SimpleNamespace(id=12, candidate_id=112, candidate=SimpleNamespace(name="First Candidate")),
        SimpleNamespace(id=15, candidate_id=115, candidate=SimpleNamespace(name="Classic")),
    ]
    q, context, aliases, names, matched, ambiguous = anonymize_scoped_candidate_names(
        "why is cLaSsIc second", ["Earlier: Classic has a project."], applications,
    )
    assert q == "why is Applicant 2 second"
    assert context == ["Earlier: Applicant 2 has a project."]
    assert aliases == {12: "Applicant 1", 15: "Applicant 2"}
    assert names[15] == "Classic"
    assert matched == {15}
    assert not ambiguous
    assert ranking_ordinal("why is Classic second") == 2
    assert deterministic_question_kind("why is classic second", ["Classic"]) == "ranking_explanation"


def test_duplicate_candidate_names_are_reported_as_ambiguous_within_scope():
    applications = [
        SimpleNamespace(id=12, candidate=SimpleNamespace(name="Classic")),
        SimpleNamespace(id=15, candidate=SimpleNamespace(name="classic")),
    ]
    original, context, aliases, _names, matched, ambiguous = anonymize_scoped_candidate_names(
        "What are Classic's strengths?", [], applications,
    )
    assert ambiguous
    assert original == "What are Classic's strengths?"
    assert context == []
    assert aliases == {12: "Applicant 1", 15: "Applicant 2"}
    assert matched == set()


def test_candidate_name_in_conversation_history_does_not_select_current_answer_target():
    applications = [
        SimpleNamespace(id=12, candidate_id=112, candidate=SimpleNamespace(name="First Candidate")),
        SimpleNamespace(id=15, candidate_id=115, candidate=SimpleNamespace(name="Classic")),
    ]
    question, contexts, _aliases, _names, matched_ids, ambiguous = anonymize_scoped_candidate_names(
        "Why is this candidate second?",
        ["Earlier question mentioned Classic."],
        applications,
    )
    assert ambiguous is False
    assert matched_ids == set()
    assert "Applicant 2" in contexts[0]
    assert "Classic" not in contexts[0]


def test_deterministic_rank_explanation_uses_only_current_saved_component_data():
    applications, evaluations, freshness = _synthetic_scoring_scope()
    evaluations[12] = SimpleNamespace(
        overall_score=52.92, resume_score=52.92, video_analysis_score=None,
        analysis_status="partial", unavailable_components=["video_analysis_score"],
        components={"resume_score":{"subcomponents":{
            "ats_score":{"score":45.44},
            "semantic_similarity_score":{"score":60.4},
        }}},
    )
    evaluations[15] = SimpleNamespace(
        overall_score=45.02, resume_score=45.02, video_analysis_score=None,
        analysis_status="partial", unavailable_components=["video_analysis_score"],
        components={"resume_score":{"subcomponents":{
            "ats_score":{"score":26.72},
            "semantic_similarity_score":{"score":63.32},
        }}},
    )
    result = answer_deterministic_question(
        "why is Classic second?", job_id=9, applications=applications,
        evaluations=evaluations, freshness=freshness, intent_kind="ranking_explanation",
        target_application_id=15, target_rank=2,
    )
    assert result["answer_status"] == "answered"
    assert "Classic is ranked #2" in result["answer"]
    assert "45.02%" in result["answer"] and "52.92%" in result["answer"]
    assert "ATS 26.72%" in result["answer"] and "semantic match 63.32%" in result["answer"]
    assert "not treated as zero" in result["answer"]
    assert {c["application_id"] for c in result["citations"]} == {12, 15}
    assert "Stale High Score" not in result["answer"]


def test_selection_question_returns_ranked_record_not_hiring_recommendation(client, db_session, monkeypatch):
    recruiter = register_user(client, role="recruiter")
    owner = db_session.query(User).filter_by(id=recruiter["id"]).one()
    first_user = register_user(client, role="candidate")
    second_user = register_user(client, role="candidate")
    first = db_session.query(User).filter_by(id=first_user["id"]).one(); first.name = "Synthetic First"
    second = db_session.query(User).filter_by(id=second_user["id"]).one(); second.name = "Synthetic Second"
    job, app1 = _make_job_application(db_session,
        recruiter_id=owner.id, candidate_id=first.id, description="Synthetic ML internship.", add_resume=False)
    app2 = Application(job_id=job.id, candidate_id=second.id)
    db_session.add(app2); db_session.flush()
    for app, candidate, score in ((app1, first, 60.0), (app2, second, 40.0)):
        db_session.add(UnifiedCandidateEvaluation(
            application_id=app.id, candidate_id=candidate.id, job_id=job.id,
            resume_score=score, video_analysis_score=None, overall_score=score,
            configured_weights={"resume": .8, "video": .2}, effective_weights={"resume": 1.0},
            contributions={"resume": score}, components={"resume_score":{"score":score}},
            available_components=["resume_score"], unavailable_components=["video_analysis_score"],
            available_component_count=1, unavailable_component_count=1, analysis_status="partial",
            scoring_version="test", resume_source_fingerprint="a"*64,
            matching_source_fingerprint="b"*64, video_source_fingerprint=None,
            source_fingerprint="c"*64, source_fingerprints={}, warnings=[],
        ))
    db_session.flush()
    monkeypatch.setattr("backend.app.main._recruiter_assistant_freshness", lambda _app, _db: {"unified_current": True})
    monkeypatch.setattr("backend.app.main.generate_grounded_answer", lambda *_a, **_k: pytest.fail("Selection query must not call provider"))
    token = login_user(client, recruiter["email"])
    response = client.post(f"/jobs/{job.id}/assistant/ask", headers={"Authorization":f"Bearer {token}"},
                           json={"question":"who do you think I should Select?"})
    assert response.status_code == 200, response.text
    assert "Synthetic First" in response.json()["answer"]
    assert "60.0%" in response.json()["answer"]
    assert "not a hiring recommendation" in response.json()["answer"]


def test_classic_second_question_is_deterministic_and_cites_current_saved_comparison(client, db_session, monkeypatch):
    recruiter = register_user(client, role="recruiter")
    owner = db_session.query(User).filter_by(id=recruiter["id"]).one()
    accounts = [register_user(client, role="candidate") for _ in range(2)]
    users = [db_session.query(User).filter_by(id=a["id"]).one() for a in accounts]
    users[0].name = "First Synthetic"; users[1].name = "Classic"
    job, app1 = _make_job_application(db_session, recruiter_id=owner.id, candidate_id=users[0].id,
                                      description="Synthetic ML internship.", add_resume=False)
    app2 = Application(job_id=job.id, candidate_id=users[1].id); db_session.add(app2); db_session.flush()
    for app, user, score, ats, semantic in ((app1, users[0], 52.92,45.44,60.4),(app2,users[1],45.02,26.72,63.32)):
        app_components={"resume_score":{"subcomponents":{"ats_score":{"score":ats},"semantic_similarity_score":{"score":semantic}}}}
        db_session.add(UnifiedCandidateEvaluation(
            application_id=app.id,candidate_id=user.id,job_id=job.id,resume_score=score,
            video_analysis_score=None,overall_score=score,configured_weights={"resume":.8,"video":.2},
            effective_weights={"resume":1.0},contributions={"resume":score},components=app_components,
            available_components=["resume_score"],unavailable_components=["video_analysis_score"],
            available_component_count=1,unavailable_component_count=1,analysis_status="partial",
            scoring_version="test",resume_source_fingerprint="a"*64,matching_source_fingerprint="b"*64,
            video_source_fingerprint=None,source_fingerprint=(str(app.id)*64)[:64],source_fingerprints={},warnings=[]))
    db_session.flush()
    monkeypatch.setattr("backend.app.main._recruiter_assistant_freshness", lambda _app, _db: {"unified_current": True})
    monkeypatch.setattr("backend.app.main.generate_grounded_answer", lambda *_a, **_k: pytest.fail("Saved rank explanation must be deterministic"))
    token=login_user(client,recruiter["email"])
    response=client.post(f"/jobs/{job.id}/assistant/ask",headers={"Authorization":f"Bearer {token}"},json={"question":"why is classic second"})
    assert response.status_code==200,response.text
    body=response.json()
    assert "Classic is ranked #2" in body["answer"]
    assert "45.02%" in body["answer"] and "52.92%" in body["answer"]
    assert "ATS 26.72%" in body["answer"] and "semantic match 63.32%" in body["answer"]
    assert "not treated as zero" in body["answer"]
    assert {c["application_id"] for c in body["citations"]}=={app1.id,app2.id}


def test_generative_name_reference_is_anonymized_before_provider_and_restored_after_validation(client, db_session, monkeypatch):
    from backend.app.recruiter_assistant import generate_grounded_answer as real_generate

    recruiter=register_user(client,role="recruiter"); owner=db_session.query(User).filter_by(id=recruiter["id"]).one()
    candidate=register_user(client,role="candidate"); candidate_row=db_session.query(User).filter_by(id=candidate["id"]).one(); candidate_row.name="Classic"
    job,application=_make_job_application(db_session,recruiter_id=owner.id,candidate_id=candidate_row.id,
        description="Required: Python and PostgreSQL for a machine-learning internship.")
    observed={}
    class CapturingProvider:
        model="synthetic-test-model"; max_request_bytes=16000; max_completion_tokens=1024
        def complete(self,*,system_message,user_message):
            observed["payload"]=user_message
            payload=json.loads(user_message)
            row=next(x for x in payload["evidence"] if x.get("applicant_ref")=="Applicant 1")
            return json.dumps({"answer_status":"answered","claims":[{
                "text":"Applicant 1 has a documented Python project.","kind":"fact",
                "applicant_ref":"Applicant 1","source_ids":[row["source_id"]]}]})
    def fake_generate(question,evidence,*,context_questions=None):
        return real_generate(question,evidence,context_questions=context_questions,provider=CapturingProvider())
    monkeypatch.setattr("backend.app.main.generate_grounded_answer",fake_generate)
    monkeypatch.setattr("backend.app.main._recruiter_assistant_freshness",lambda _app,_db:{})
    token=login_user(client,recruiter["email"])
    response=client.post(f"/jobs/{job.id}/assistant/ask",headers={"Authorization":f"Bearer {token}"},
        json={"question":"What strengths does classic show?","application_ids":[application.id],"context_questions":["Earlier: Classic worked on Python."]})
    assert response.status_code==200,response.text
    assert "Classic" not in observed["payload"]
    assert "Applicant 1" in observed["payload"]
    assert str(application.id) not in observed["payload"]
    assert "Classic" in response.json()["answer"]
    assert response.json()["claims"][0]["application_id"]==application.id
    assert response.json()["citations"][0]["application_id"]==application.id
