from dataclasses import dataclass
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from streamlit_app import api_client
from streamlit_app.api_client import build_recruiter_assistant_payload
from backend.app.video_intelligence import analyze_video_transcript

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app" / "app.py"


@dataclass
class FakeResponse:
    status_code: int
    body: object

    def json(self):
        return self.body


def _fake_api_for(role):
    def request(method, path, *, token=None, **kwargs):
        if path == "/users/me":
            return FakeResponse(
                200,
                {"id": 42, "name": "Demo User", "email": "demo@example.test", "role": role},
            )
        if path == "/resumes/42":
            return FakeResponse(404, {"detail": "Resume not found."})
        if path.startswith("/jobs/") and path.endswith("/analysis"):
            return FakeResponse(200, {"is_stale": False})
        if path.startswith("/resumes/") and path.endswith("/analysis"):
            return FakeResponse(200, {"is_stale": False})
        if method == "GET" and path.endswith("/candidate-ranking"):
            return FakeResponse(200, [])
        if path.endswith("/unified-score"):
            return FakeResponse(404, {"detail": "Combined candidate evaluation has not been generated."})
        if path.endswith("/match") or path.endswith("/score"):
            return FakeResponse(404, {"detail": "Analysis has not been generated."})
        if path.endswith("/video"):
            return FakeResponse(404, {"detail": "No active video introduction was uploaded for this application."})
        if path.endswith("/video-score"):
            return FakeResponse(404, {"detail": "Video Evidence Score has not been generated."})
        if path in {"/jobs", "/applications"}:
            return FakeResponse(200, [])
        if path == "/auth/logout":
            return FakeResponse(204, {})
        raise AssertionError(f"Unexpected frontend API request: {method} {path}")

    return request


def _load_first_recruiter_application_details(app):
    button = next(button for button in app.button if button.label == "Load applicant details")
    button.click().run(timeout=30)
    assert not app.exception
    return app


def test_streamlit_login_registration_and_password_setup_render(monkeypatch):
    monkeypatch.setattr(api_client, "api_request", _fake_api_for("candidate"))
    app = AppTest.from_file(APP_PATH).run(timeout=30)

    assert not app.exception
    assert any("IntelliHire" in str(item.value) for item in app.markdown)
    assert any(item.label == "Log in" for item in app.button)
    assert any(item.label == "Get started" for item in app.button)
    next(item for item in app.button if item.label == "Get started").click().run(timeout=30)
    app.radio[0].set_value("Register").run(timeout=30)
    assert any(item.label == "Create account" for item in app.button)
    app.radio[0].set_value("Set up existing account").run(timeout=30)
    assert any(item.label == "Set password" for item in app.button)


def test_streamlit_role_dashboards_and_logout(monkeypatch):
    for role, expected_section in (
        ("recruiter", "Your jobs"),
        ("candidate", "Explore roles"),
    ):
        monkeypatch.setattr(api_client, "api_request", _fake_api_for(role))
        app = AppTest.from_file(APP_PATH)
        app.session_state["access_token"] = "test-token"
        app.run(timeout=30)

        assert not app.exception
        assert any("Welcome back, Demo User" in str(item.value) for item in app.title)
        assert any(expected_section in str(item.value) for item in app.subheader)
        next(button for button in app.button if button.label == "Log out").click().run(timeout=30)
        assert "access_token" not in app.session_state
        assert any("IntelliHire" in str(item.value) for item in app.markdown)


def test_recruiter_can_generate_and_view_two_component_combined_score(monkeypatch):
    saved = {"overall_score": 82.5, "resume_score": 80, "video_analysis_score": 92.5,
        "configured_weights": {"resume_score": .8, "video_analysis_score": .2},
        "effective_weights": {"resume_score": .8, "video_analysis_score": .2},
        "contributions": {"resume_score": 64, "video_analysis_score": 18.5},
        "components": {
            "resume_score": {"label": "ATS + Semantic Resume Score", "score": 80, "configured_weight": .8, "effective_weight": .8, "contribution": 64, "available": True, "status": "available", "subcomponents": {"ats_score": {"score": 70, "configured_weight": .5, "effective_weight": .5, "available": True}, "semantic_similarity_score": {"score": 90, "configured_weight": .5, "effective_weight": .5, "available": True}}, "technical_breakdown": {"ats": {}, "semantic": []}},
            "video_analysis_score": {"label": "Video Analysis Score", "score": 92.5, "configured_weight": .2, "effective_weight": .2, "contribution": 18.5, "available": True, "status": "available", "technical_breakdown": {}},
        }, "available_components": ["resume_score", "video_analysis_score"], "unavailable_components": [], "analysis_status": "completed", "scoring_version": "1.0", "source_fingerprint": "a"*64, "source_fingerprints": {}, "warnings": [], "calculated_at": "2026-11-16T00:00:00Z", "is_stale": False}
    unified_state = {"saved": False}
    calls = []

    def request(method, path, *, token=None, **kwargs):
        calls.append((method, path))
        if path == "/users/me":
            return FakeResponse(200, {"id": 4, "name": "Recruiter", "email": "recruiter@example.test", "role": "recruiter"})
        if path == "/jobs":
            return FakeResponse(200, [{"id": 3, "title": "Engineer", "description": "Build systems", "location": None}])
        if path == "/applications":
            return FakeResponse(200, [{"id": 9, "candidate_id": 7, "job_id": 3, "status": "applied", "candidate": {"name": "Candidate", "email": "candidate@example.test"}}])
        if method == "GET" and path == "/jobs/3/candidate-ranking":
            rows = [{"rank": 1, "application_id": 9, "candidate_id": 7, "candidate_name": "Candidate", "job_id": 3, "overall_score": 82.5, "resume_score": 80, "video_analysis_score": 92.5, "analysis_status": "partial", "is_stale": False}] if unified_state["saved"] else []
            return FakeResponse(200, rows)
        if method == "GET" and path == "/jobs/3/analysis":
            return FakeResponse(200, {"is_stale": False})
        if method == "GET" and path == "/resumes/7/analysis":
            return FakeResponse(200, {"is_stale": False})
        if method == "GET" and path == "/applications/9/match":
            return FakeResponse(404, {"detail": "Analysis has not been generated."})
        if method == "GET" and path == "/applications/9/unified-score":
            return FakeResponse(200, saved) if unified_state["saved"] else FakeResponse(404, {"detail": "Combined evaluation not found."})
        if method == "GET" and path == "/applications/9/video-score":
            return FakeResponse(404, {"detail": "Video Evidence Score has not been generated."})
        if path.endswith("/video"):
            return FakeResponse(404, {"detail": "No active video introduction was uploaded for this application."})
        if method == "POST" and path == "/applications/9/unified-score":
            unified_state["saved"] = True
            return FakeResponse(200, saved)
        if method == "POST" and path == "/auth/logout":
            return FakeResponse(204, {})
        raise AssertionError(f"Unexpected frontend API request: {method} {path}")

    monkeypatch.setattr(api_client, "api_request", request)
    app = AppTest.from_file(APP_PATH)
    app.session_state["access_token"] = "test-token"
    app.run(timeout=30)
    assert not app.exception
    _load_first_recruiter_application_details(app)
    next(button for button in app.button if button.label == "Generate / refresh combined score").click().run(timeout=30)
    assert not app.exception
    post_index = calls.index(("POST", "/applications/9/unified-score"))
    assert ("GET", "/jobs/3/candidate-ranking") in calls[post_index + 1:]
    assert any("Overall Unified Score" in str(metric.label) for metric in app.metric)
    assert any("Resume Score" == str(metric.label) for metric in app.metric)
    assert any("Video Evidence Score" == str(metric.label) for metric in app.metric)
    assert not any("ATS resume" == str(metric.label) for metric in app.metric)
    assert not any("Semantic match" == str(metric.label) for metric in app.metric)
    assert any("Partial" in str(table.value) for table in app.dataframe)
    assert not any("Mandatory skill coverage" in str(metric.label) for metric in app.metric)
    assert not any("Relevant experience" in str(metric.label) for metric in app.metric)


def test_recruiter_assistant_payload_keeps_selected_ids_and_bounds_history():
    payload = build_recruiter_assistant_payload(
        "Compare these applicants",
        [11, 12, 13],
        [{"question": "Recent short question"}, {"question": "x" * 501}],
    )

    assert payload == {
        "question": "Compare these applicants",
        "application_ids": [11, 12, 13],
        "context_questions": ["Recent short question"],
    }


def _assistant_dashboard_app(monkeypatch, request_log, assistant_status=200, job_analysis_status=200):
    applicants = [
        {"id": application_id, "candidate_id": application_id + 100, "job_id": 9,
         "status": "applied", "candidate": {"name": f"Candidate {application_id}"}}
        for application_id in (12, 13, 14)
    ]

    def request(method, path, *, token=None, **kwargs):
        if path == "/users/me":
            return FakeResponse(200, {"id": 4, "name": "Recruiter", "email": "r@example.test", "role": "recruiter"})
        if path == "/jobs":
            return FakeResponse(200, [{"id": 9, "title": "Engineer", "description": "Build systems"}])
        if path == "/applications":
            return FakeResponse(200, applicants)
        if path == "/jobs/9/analysis":
            if job_analysis_status == 404:
                return FakeResponse(404, {"detail": "Job description analysis is not available. Use Reanalyse Job Description to generate it."})
            return FakeResponse(job_analysis_status, {"is_stale": False})
        if path == "/jobs/9/candidate-ranking":
            return FakeResponse(200, [
                {"rank": None, "application_id": item["id"], "candidate_id": item["candidate_id"],
                 "candidate_name": item["candidate"]["name"], "job_id": 9, "overall_score": None,
                 "resume_score": None, "video_analysis_score": None, "analysis_status": "not_scored",
                 "is_stale": False}
                for item in applicants
            ])
        if path.endswith("/assistant/ask"):
            request_log.append((method, path, kwargs.get("json")))
            if assistant_status != 200:
                return FakeResponse(assistant_status, {"detail": "safe provider error"})
            return FakeResponse(200, {"job_id": 9, "answer_status": "insufficient_evidence",
                                      "answer": "Insufficient evidence.", "claims": [], "citations": [], "warnings": []})
        if method == "POST" and path.endswith("/unified-score"):
            request_log.append((method, path, kwargs.get("json")))
            return FakeResponse(409, {"detail": "Source analyses must be current."})
        if path.startswith("/resumes/") and path.endswith("/analysis"):
            return FakeResponse(200, {"is_stale": False})
        if path.endswith(("/match", "/unified-score", "/video", "/video-score")):
            return FakeResponse(404, {"detail": "No saved analysis."})
        if path == "/auth/logout":
            return FakeResponse(204, {})
        raise AssertionError(f"Unexpected frontend API request: {method} {path}")

    monkeypatch.setattr(api_client, "api_request", request)
    app = AppTest.from_file(APP_PATH)
    app.session_state["access_token"] = "test-token"
    app.session_state["recruiter_ai_history_9"] = [{
        "question": "Prior question",
        "result": {"answer_status": "insufficient_evidence", "answer": "No prior evidence.",
                   "claims": [], "citations": [], "warnings": []},
    }]
    return app.run(timeout=30)


def test_suggested_recruiter_question_populates_input_and_submits_selected_applications(monkeypatch):
    requests = []
    app = _assistant_dashboard_app(monkeypatch, requests)
    suggestion = "Which applicants have resume evidence for the mandatory requirements?"
    app.selectbox(key="recruiter_ai_suggestion_9").select(suggestion).run(timeout=30)  # gitleaks:allow - synthetic widget key/UI input, not a credential
    assert app.text_area(key="recruiter_ai_question_9").value == suggestion  # gitleaks:allow - synthetic widget key/UI input, not a credential
    app.multiselect(key="recruiter_ai_apps_9").set_value([12, 13, 14]).run(timeout=30)
    next(button for button in app.button if button.label == "Ask IntelliHire").click().run(timeout=30)
    assert not app.exception
    assert requests[-1][2] == {
        "question": suggestion,
        "application_ids": [12, 13, 14],
        "context_questions": ["Prior question"],
    }


def test_manual_recruiter_question_is_submitted_and_empty_question_is_rejected(monkeypatch):
    requests = []
    app = _assistant_dashboard_app(monkeypatch, requests)
    app.multiselect(key="recruiter_ai_apps_9").set_value([12, 13, 14]).run(timeout=30)
    app.text_area(key="recruiter_ai_question_9").set_value("  Compare project evidence  ").run(timeout=30)  # gitleaks:allow - synthetic widget key/UI input, not a credential
    next(button for button in app.button if button.label == "Ask IntelliHire").click().run(timeout=30)
    assert requests[-1][2]["question"] == "Compare project evidence"
    assert requests[-1][2]["application_ids"] == [12, 13, 14]

    requests.clear()
    app = _assistant_dashboard_app(monkeypatch, requests)
    next(button for button in app.button if button.label == "Ask IntelliHire").click().run(timeout=30)
    assert not app.exception
    assert requests == []
    assert any("Enter a question or select a suggested question" in str(item.value) for item in app.error)


def test_recruiter_dashboard_explains_missing_job_analysis_without_auto_reanalysis(monkeypatch):
    requests = []
    app = _assistant_dashboard_app(monkeypatch, requests, job_analysis_status=404)
    assert not app.exception
    assert any("Use Reanalyse Job Description to generate it" in str(item.value) for item in app.info)
    assert not any(method == "POST" and path.endswith("/analysis/reanalyze") for method, path, _ in requests)


@pytest.mark.parametrize(
    ("status_code", "message_type", "expected_text"),
    [
        (413, "warning", "too large"),
        (429, "warning", "rate limited"),
        (504, "warning", "timed out"),
        (502, "error", "provider configuration"),
    ],
)
def test_recruiter_assistant_distinguishes_retryable_provider_errors(
    monkeypatch, status_code, message_type, expected_text
):
    requests = []
    app = _assistant_dashboard_app(monkeypatch, requests, assistant_status=status_code)
    app.text_area(key="recruiter_ai_question_9").set_value("Compare project evidence").run(timeout=30)  # gitleaks:allow - synthetic widget key/UI input, not a credential
    next(button for button in app.button if button.label == "Ask IntelliHire").click().run(timeout=30)
    assert not app.exception
    messages = getattr(app, message_type)
    assert any(expected_text in str(item.value).casefold() for item in messages)
    assert requests[-1][0:2] == ("POST", "/jobs/9/assistant/ask")
    assert requests[-1][2]["question"] == "Compare project evidence"


def test_unscored_ranking_row_posts_to_its_application_evaluation_endpoint(monkeypatch):
    requests = []
    app = _assistant_dashboard_app(monkeypatch, requests)
    next(button for button in app.button if button.label == "Generate evaluation · Application #12").click().run(timeout=30)
    assert not app.exception
    assert ("POST", "/applications/12/unified-score", None) in requests


def test_candidate_dashboard_renders_video_upload_controls(monkeypatch):
    def request(method, path, *, token=None, **kwargs):
        if path == "/users/me":
            return FakeResponse(200, {"id": 42, "name": "Candidate", "email": "candidate@example.test", "role": "candidate"})
        if path == "/resumes/42":
            return FakeResponse(404, {"detail": "Resume not found."})
        if path == "/jobs":
            return FakeResponse(200, [])
        if path == "/applications":
            return FakeResponse(200, [{"id": 12, "candidate_id": 42, "job_id": 8, "status": "applied", "applied_at": "2026-11-16T00:00:00Z"}])
        if path == "/applications/12/video":
            return FakeResponse(404, {"detail": "No active video introduction was uploaded for this application."})
        if path == "/auth/logout":
            return FakeResponse(204, {})
        raise AssertionError(f"Unexpected frontend API request: {method} {path}")

    monkeypatch.setattr(api_client, "api_request", request)
    app = AppTest.from_file(APP_PATH)
    app.session_state["access_token"] = "test-token"
    app.run(timeout=30)
    assert not app.exception
    assert any("Video introduction" in str(getattr(item, "label", "")) for item in app.expander)
    assert any("MP4 or MOV" in str(item.label) for item in app.file_uploader)


def test_candidate_dashboard_counts_interview_status_and_labels_supporting_score(monkeypatch):
    score = {
        "ats_score": 76,
        "semantic_similarity_score": 81,
        "overall_score": 78,
        "is_stale": False,
    }

    def request(method, path, *, token=None, **kwargs):
        if path == "/users/me":
            return FakeResponse(200, {"id": 42, "name": "Candidate", "email": "candidate@example.test", "role": "candidate"})
        if path == "/resumes/42":
            return FakeResponse(404, {"detail": "Resume not found."})
        if path == "/jobs":
            return FakeResponse(200, [])
        if path == "/applications":
            return FakeResponse(200, [{"id": 12, "candidate_id": 42, "job_id": 8, "status": "interview_scheduled", "applied_at": "2026-11-16T00:00:00Z"}])
        if path == "/applications/12/video":
            return FakeResponse(404, {"detail": "No active video introduction was uploaded for this application."})
        if method == "GET" and path == "/applications/12/score":
            return FakeResponse(200, score)
        if path == "/auth/logout":
            return FakeResponse(204, {})
        raise AssertionError(f"Unexpected frontend API request: {method} {path}")

    monkeypatch.setattr(api_client, "api_request", request)
    app = AppTest.from_file(APP_PATH)
    app.session_state["access_token"] = "test-token"
    app.run(timeout=30)

    interviews = next(metric for metric in app.metric if metric.label == "Interviews")
    assert int(interviews.value) == 1
    next(button for button in app.button if button.label == "Load / refresh saved score").click().run(timeout=30)
    assert any(metric.label == "Detailed resume–job score" for metric in app.metric)
    rendered_copy = " ".join(str(item.value) for item in app.caption)
    assert "separate unified evaluation" in rendered_copy
    assert "available video evidence" in rendered_copy


def _candidate_apply_dashboard(monkeypatch, *, resume_available, applications=None):
    calls = []
    state = {"applications": list(applications or [])}

    def request(method, path, *, token=None, **kwargs):
        calls.append((method, path, kwargs.get("json")))
        if path == "/users/me":
            return FakeResponse(200, {"id": 42, "name": "Candidate", "email": "candidate@example.test", "role": "candidate"})
        if path == "/resumes/42":
            if not resume_available:
                return FakeResponse(404, {"detail": "Resume not found."})
            return FakeResponse(200, {"id": 5, "candidate_id": 42, "filename": "resume.pdf", "uploaded_at": "2026-11-16T00:00:00Z"})
        if path == "/resumes/42/analysis":
            return FakeResponse(200, {"is_stale": False, "technical_skills": {}})
        if path == "/jobs":
            return FakeResponse(200, [{"id": 7, "title": "Data Engineer", "description": "Use Python and SQL."}])
        if method == "POST" and path == "/applications":
            application = {"id": 91, "candidate_id": 42, "job_id": 7, "status": "applied", "applied_at": "2026-11-23T00:00:00Z"}
            state["applications"].append(application)
            return FakeResponse(200, application)
        if path == "/applications":
            return FakeResponse(200, state["applications"])
        if path == "/applications/91/video":
            return FakeResponse(404, {"detail": "No active video introduction."})
        if path == "/auth/logout":
            return FakeResponse(204, {})
        raise AssertionError(f"Unexpected candidate apply API request: {method} {path}")

    monkeypatch.setattr(api_client, "api_request", request)
    app = AppTest.from_file(APP_PATH)
    app.session_state["access_token"] = "test-token"
    return app.run(timeout=30), state, calls


def test_candidate_apply_is_disabled_until_a_usable_resume_exists(monkeypatch):
    app, _, calls = _candidate_apply_dashboard(monkeypatch, resume_available=False)
    assert not app.exception
    apply_button = next(button for button in app.button if button.key == "apply_7")
    assert apply_button.label == "Apply"
    assert apply_button.disabled
    assert any("Upload a readable resume before applying" in str(item.value) for item in app.caption)
    assert not any(method == "POST" and path == "/applications" for method, path, _ in calls)


def test_candidate_sees_already_applied_and_cannot_submit_duplicate(monkeypatch):
    existing = [{"id": 91, "candidate_id": 42, "job_id": 7, "status": "applied", "applied_at": "2026-11-23T00:00:00Z"}]
    app, _, calls = _candidate_apply_dashboard(monkeypatch, resume_available=True, applications=existing)
    button = next(button for button in app.button if button.key == "apply_7")
    assert button.label == "Already Applied"
    assert button.disabled
    assert not any(method == "POST" and path == "/applications" for method, path, _ in calls)


def test_candidate_apply_refresh_shows_already_applied_after_success(monkeypatch):
    app, state, calls = _candidate_apply_dashboard(monkeypatch, resume_available=True)
    assert not next(button for button in app.button if button.key == "apply_7").disabled
    next(button for button in app.button if button.key == "apply_7").click().run(timeout=30)
    assert not app.exception
    assert len([call for call in calls if call[0] == "POST" and call[1] == "/applications"]) == 1
    assert state["applications"][0]["job_id"] == 7
    refreshed = next(button for button in app.button if button.key == "apply_7")
    assert refreshed.label == "Already Applied"
    assert refreshed.disabled


def _recruiter_status_dashboard(monkeypatch):
    calls = []
    state = {"status": "applied"}

    def request(method, path, *, token=None, **kwargs):
        calls.append((method, path, kwargs.get("json")))
        if path == "/users/me":
            return FakeResponse(200, {"id": 4, "name": "Recruiter", "email": "recruiter@example.test", "role": "recruiter"})
        if path == "/jobs":
            return FakeResponse(200, [{"id": 3, "title": "Engineer", "description": "Build systems."}])
        if path == "/applications":
            return FakeResponse(200, [{"id": 9, "candidate_id": 7, "job_id": 3, "status": state["status"], "candidate": {"name": "Candidate", "email": "candidate@example.test"}}])
        if path == "/jobs/3/analysis":
            return FakeResponse(200, {"is_stale": False})
        if path == "/jobs/3/candidate-ranking":
            return FakeResponse(200, [])
        if path == "/resumes/7/analysis":
            return FakeResponse(200, {"is_stale": False})
        if path in {"/applications/9/match", "/applications/9/unified-score", "/applications/9/video", "/applications/9/video-score"}:
            return FakeResponse(404, {"detail": "No saved analysis."})
        if method == "PATCH" and path == "/applications/9/status":
            state["status"] = kwargs["json"]["status"]
            return FakeResponse(200, {"id": 9, "status": state["status"]})
        if path == "/auth/logout":
            return FakeResponse(204, {})
        raise AssertionError(f"Unexpected recruiter status API request: {method} {path}")

    monkeypatch.setattr(api_client, "api_request", request)
    app = AppTest.from_file(APP_PATH)
    app.session_state["access_token"] = "test-token"
    return app.run(timeout=30), state, calls


def test_recruiter_status_selector_defaults_to_applied_and_unchanged_save_is_noop(monkeypatch):
    app, state, calls = _recruiter_status_dashboard(monkeypatch)
    assert not app.exception
    _load_first_recruiter_application_details(app)
    selector = next(item for item in app.selectbox if item.key == "status_9")
    assert selector.value == "applied"
    next(button for button in app.button if button.key == "save_status_9").click().run(timeout=30)
    assert state["status"] == "applied"
    assert not any(method == "PATCH" and path == "/applications/9/status" for method, path, _ in calls)
    assert any("Status unchanged" in str(item.value) for item in app.info)


def test_recruiter_status_selector_saves_only_an_explicit_change(monkeypatch):
    app, state, calls = _recruiter_status_dashboard(monkeypatch)
    _load_first_recruiter_application_details(app)
    next(item for item in app.selectbox if item.key == "status_9").set_value("shortlisted").run(timeout=30)
    next(button for button in app.button if button.key == "save_status_9").click().run(timeout=30)
    assert not app.exception
    patches = [call for call in calls if call[0] == "PATCH" and call[1] == "/applications/9/status"]
    assert patches == [("PATCH", "/applications/9/status", {"status": "shortlisted"})]
    assert state["status"] == "shortlisted"
    assert any("status updated to shortlisted" in str(item.value).casefold() for item in app.success)


def test_unopened_applicant_details_do_not_fetch_per_application_analysis(monkeypatch):
    calls = []

    def request(method, path, *, token=None, **kwargs):
        calls.append((method, path))
        if path == "/users/me":
            return FakeResponse(200, {"id": 4, "name": "Recruiter", "email": "r@example.test", "role": "recruiter"})
        if path == "/jobs":
            return FakeResponse(200, [{"id": 3, "title": "Engineer", "description": "Build systems"}])
        if path == "/applications":
            return FakeResponse(200, [{"id": 9, "candidate_id": 7, "job_id": 3, "status": "applied", "candidate": {"name": "Candidate"}}])
        if path == "/jobs/3/analysis":
            return FakeResponse(200, {"is_stale": False})
        if path == "/jobs/3/candidate-ranking":
            return FakeResponse(200, [])
        if path == "/resumes/7/analysis":
            return FakeResponse(200, {"is_stale": False})
        if path.startswith("/applications/9/"):
            return FakeResponse(404, {"detail": "No saved analysis."})
        if path == "/auth/logout":
            return FakeResponse(204, {})
        raise AssertionError(f"Applicant detail was fetched before opening: {method} {path}")

    monkeypatch.setattr(api_client, "api_request", request)
    app = AppTest.from_file(APP_PATH)
    app.session_state["access_token"] = "test-token"
    app.run(timeout=30)

    assert not app.exception
    assert any(button.label == "Load applicant details" for button in app.button)
    detail_prefixes = ("/resumes/7/analysis", "/applications/9/")
    before_open_count = sum(path.startswith(detail_prefixes) for _, path in calls)
    assert before_open_count == 0

    next(button for button in app.button if button.label == "Load applicant details").click().run(timeout=30)
    assert not app.exception
    after_open_detail_calls = [path for _, path in calls if path.startswith(detail_prefixes)]
    assert len(after_open_detail_calls) == 5
    assert "/applications/9/match" in after_open_detail_calls


def test_recruiter_dashboard_renders_saved_video_intelligence(monkeypatch):
    transcript = "I used Python to build a reporting project."
    analysis = analyze_video_transcript(
        transcript,
        [{"start_seconds": 0.5, "end_seconds": 2.5, "text": transcript}],
        {"technical_skills": {"Programming Languages": [{"name": "Python", "text": "Python"}]}},
        {"required_skills": [{"name": "Python", "requirement_type": "required", "text": "Python required"}], "preferred_skills": [], "mentioned_skills": []},
    ).model_dump(mode="json")
    metadata = {
        "id": 101, "application_id": 9, "candidate_id": 7, "original_filename": "intro.mp4",
        "file_size_bytes": 2048, "duration_seconds": 10, "mime_type": "video/mp4", "container_format": "mp4",
        "status": "completed", "audio_extraction_status": "completed", "transcription_status": "completed",
    }
    result = {
        "id": 202, "video_id": 101, "application_id": 9, "candidate_id": 7,
        "analyzer_version": "1.0", "skill_catalog_version": "1.2", "source_fingerprint": "a" * 64,
        "version_metadata": {}, "analysis": analysis, "created_at": "2026-11-16T00:00:00Z", "is_stale": False,
    }

    def request(method, path, *, token=None, **kwargs):
        if path == "/users/me":
            return FakeResponse(200, {"id": 4, "name": "Recruiter", "email": "recruiter@example.test", "role": "recruiter"})
        if path == "/jobs":
            return FakeResponse(200, [{"id": 3, "title": "Engineer", "description": "Build systems", "location": None}])
        if path == "/applications":
            return FakeResponse(200, [{"id": 9, "candidate_id": 7, "job_id": 3, "status": "applied", "applied_at": "2026-11-16T00:00:00Z", "candidate": {"name": "Candidate", "email": "candidate@example.test"}}])
        if path == "/jobs/3/candidate-ranking":
            return FakeResponse(200, [])
        if path == "/applications/9/unified-score":
            return FakeResponse(404, {"detail": "Combined evaluation has not been generated."})
        if method == "GET" and path == "/jobs/3/analysis":
            return FakeResponse(200, {"is_stale": False})
        if method == "GET" and path == "/resumes/7/analysis":
            return FakeResponse(200, {"is_stale": False})
        if method == "GET" and path in {"/applications/9/match", "/applications/9/score"}:
            return FakeResponse(404, {"detail": "Analysis has not been generated."})
        if method == "GET" and path == "/applications/9/video":
            return FakeResponse(200, metadata)
        if method == "GET" and path == "/applications/9/video-analysis":
            return FakeResponse(200, result)
        if method == "GET" and path == "/applications/9/video-score":
            return FakeResponse(404, {"detail": "Video Evidence Score has not been generated."})
        if method == "POST" and path == "/applications/9/video-analysis":
            return FakeResponse(200, result)
        if method == "POST" and path == "/auth/logout":
            return FakeResponse(204, {})
        raise AssertionError(f"Unexpected frontend API request: {method} {path}")

    monkeypatch.setattr(api_client, "api_request", request)
    app = AppTest.from_file(APP_PATH)
    app.session_state["access_token"] = "test-token"
    app.run(timeout=30)
    assert not app.exception
    _load_first_recruiter_application_details(app)
    next(button for button in app.button if button.label == "Generate / refresh video analysis").click().run(timeout=30)
    assert not app.exception
    assert any("Video transcript analysis identifies job-relevant information" in str(item.value) for item in app.info)
    assert any("Skills explicitly mentioned" in str(getattr(item, "label", "")) for item in app.expander)


def test_recruiter_dashboard_renders_saved_video_evidence_score_without_generating(monkeypatch):
    calls = []
    saved_score = {
        "final_score": 74.5,
        "assessment_coverage": 80.0,
        "analysis_status": "partial",
        "scoring_version": "1.0",
        "available_component_count": 4,
        "unavailable_component_count": 1,
        "is_stale": False,
        "disclaimer": "Transcript claims require independent verification.",
        "components": {
            "required_skill_evidence": {
                "available": True, "score": 80, "configured_weight": .35,
                "effective_weight": .4375, "contribution": 35,
                "explanation": "Evidence found.", "evidence": [{
                    "information": "Python", "related_requirement": "Python",
                    "evidence_status": "explicitly_claimed_by_candidate",
                    "excerpt": "I used Python on a data pipeline.", "start_seconds": 2.0,
                    "end_seconds": 4.0, "confidence": .8,
                    "explanation": "Candidate claim.",
                }],
            },
            "project_work_experience": {"available": False, "score": None, "configured_weight": .25, "effective_weight": 0, "contribution": None, "unavailable_reason": "No relevant example."},
        },
        "unaddressed_requirements": [], "verification_questions": [],
        "consistency_findings": {}, "warnings": [],
    }

    def request(method, path, *, token=None, **kwargs):
        calls.append((method, path))
        if path == "/users/me":
            return FakeResponse(200, {"id": 4, "name": "Recruiter", "email": "recruiter@example.test", "role": "recruiter"})
        if path == "/jobs":
            return FakeResponse(200, [{"id": 3, "title": "Engineer", "description": "Build systems", "location": None}])
        if path == "/applications":
            return FakeResponse(200, [{"id": 9, "candidate_id": 7, "job_id": 3, "status": "applied", "candidate": {"name": "Candidate", "email": "candidate@example.test"}}])
        if path == "/jobs/3/candidate-ranking":
            return FakeResponse(200, [])
        if path == "/applications/9/unified-score":
            return FakeResponse(404, {"detail": "Combined evaluation has not been generated."})
        if path in {"/jobs/3/analysis", "/resumes/7/analysis"}:
            return FakeResponse(200, {"is_stale": False})
        if path in {"/applications/9/match", "/applications/9/score"}:
            return FakeResponse(404, {"detail": "Analysis has not been generated."})
        if path == "/applications/9/video":
            return FakeResponse(200, {"id": 101, "status": "completed", "transcription_status": "completed", "duration_seconds": 20, "container_format": "mp4"})
        if path == "/applications/9/video-analysis":
            return FakeResponse(404, {"detail": "Video transcript analysis has not been generated."})
        if path == "/applications/9/video-score":
            assert method == "GET"
            return FakeResponse(200, saved_score)
        if path == "/auth/logout":
            return FakeResponse(204, {})
        raise AssertionError(f"Unexpected frontend API request: {method} {path}")

    monkeypatch.setattr(api_client, "api_request", request)
    app = AppTest.from_file(APP_PATH)
    app.session_state["access_token"] = "test-token"
    app.run(timeout=30)
    assert not app.exception
    _load_first_recruiter_application_details(app)
    next(button for button in app.button if button.label == "View saved Video Evidence Score").click().run(timeout=30)
    assert not app.exception
    assert any("Video Evidence Score" in str(metric.label) for metric in app.metric)
    assert any("74.50%" in str(metric.value) for metric in app.metric)
    assert any("Transcript claims require independent verification." in str(item.value) for item in app.caption)
    assert ("GET", "/applications/9/video-score") in calls
    assert not any(method == "POST" and path.endswith("/video-score") for method, path in calls)


def _rendered_text(app):
    elements = []
    for name in ("markdown", "caption", "write", "success", "warning", "info", "error"):
        elements.extend(getattr(app, name, []))
    return "\n".join(str(getattr(item, "value", "")) for item in elements)


def test_candidate_can_reanalyse_resume_and_status_refreshes(monkeypatch):
    calls = []
    state = {"current": False}
    analysis = {"is_stale": False, "technical_skills": {}}

    def request(method, path, *, token=None, **kwargs):
        calls.append((method, path, token))
        if path == "/users/me":
            return FakeResponse(200, {"id": 42, "name": "Candidate", "email": "candidate@example.test", "role": "candidate"})
        if path == "/resumes/42":
            return FakeResponse(200, {"id": 6, "candidate_id": 42, "filename": "resume.pdf", "uploaded_at": "2026-11-16T00:00:00Z"})
        if path == "/resumes/42/analysis" and method == "GET":
            return FakeResponse(200, {**analysis, "is_stale": not state["current"]})
        if path == "/resumes/42/analysis/reanalyze" and method == "POST":
            state["current"] = True
            return FakeResponse(200, analysis)
        if path in {"/jobs", "/applications"}:
            return FakeResponse(200, [])
        if path == "/auth/logout":
            return FakeResponse(204, {})
        raise AssertionError(f"Unexpected frontend API request: {method} {path}")

    monkeypatch.setattr(api_client, "api_request", request)
    app = AppTest.from_file(APP_PATH)
    app.session_state["access_token"] = "test-token"
    app.run(timeout=30)
    assert not app.exception
    assert "Analysis outdated" in _rendered_text(app)
    next(button for button in app.button if button.label == "Reanalyse Resume").click().run(timeout=30)
    assert not app.exception
    assert state["current"] is True
    assert ("POST", "/resumes/42/analysis/reanalyze", "test-token") in calls
    assert "Resume reanalysis completed" in _rendered_text(app)
    assert "Analysis current" in _rendered_text(app)


def test_candidate_reanalysis_failure_displays_backend_detail(monkeypatch):
    def request(method, path, *, token=None, **kwargs):
        if path == "/users/me":
            return FakeResponse(200, {"id": 42, "name": "Candidate", "email": "candidate@example.test", "role": "candidate"})
        if path == "/resumes/42":
            return FakeResponse(200, {"id": 6, "candidate_id": 42, "filename": "resume.pdf", "uploaded_at": "2026-11-16T00:00:00Z"})
        if path == "/resumes/42/analysis" and method == "GET":
            return FakeResponse(200, {"is_stale": True})
        if path == "/resumes/42/analysis/reanalyze":
            return FakeResponse(422, {"detail": "Resume has no readable extracted text."})
        if path in {"/jobs", "/applications"}:
            return FakeResponse(200, [])
        if path == "/auth/logout":
            return FakeResponse(204, {})
        raise AssertionError(f"Unexpected frontend API request: {method} {path}")

    monkeypatch.setattr(api_client, "api_request", request)
    app = AppTest.from_file(APP_PATH)
    app.session_state["access_token"] = "test-token"
    app.run(timeout=30)
    next(button for button in app.button if button.label == "Reanalyse Resume").click().run(timeout=30)
    assert not app.exception
    assert any("Resume has no readable extracted text." in str(item.value) for item in app.error)


def test_recruiter_reanalysis_refreshes_source_status_without_generating_dependent_results(monkeypatch):
    calls = []
    state = {"job_current": False}
    current_job_analysis = {"is_stale": False, "required_skills": [], "preferred_skills": [], "mentioned_skills": []}

    def request(method, path, *, token=None, **kwargs):
        calls.append((method, path))
        if path == "/users/me":
            return FakeResponse(200, {"id": 4, "name": "Recruiter", "email": "recruiter@example.test", "role": "recruiter"})
        if path == "/jobs":
            return FakeResponse(200, [{"id": 3, "title": "Engineer", "description": "Build systems", "location": None}])
        if path == "/applications":
            return FakeResponse(200, [{"id": 9, "candidate_id": 17, "job_id": 3, "status": "applied", "candidate": {"name": "Candidate", "email": "candidate@example.test"}}])
        if path == "/jobs/3/candidate-ranking":
            return FakeResponse(200, [])
        if path == "/jobs/3/analysis" and method == "GET":
            return FakeResponse(200, {**current_job_analysis, "is_stale": not state["job_current"]})
        if path == "/jobs/3/analysis/reanalyze" and method == "POST":
            state["job_current"] = True
            return FakeResponse(200, current_job_analysis)
        if path == "/resumes/17/analysis":
            return FakeResponse(200, {"is_stale": True})
        if path == "/applications/9/match":
            return FakeResponse(200, {"is_stale": True})
        if path == "/applications/9/unified-score":
            return FakeResponse(200, {"is_stale": True})
        if path == "/applications/9/video":
            return FakeResponse(404, {"detail": "No video uploaded."})
        if path == "/applications/9/video-score":
            return FakeResponse(404, {"detail": "Video Evidence Score has not been generated."})
        if path == "/auth/logout":
            return FakeResponse(204, {})
        raise AssertionError(f"Unexpected frontend API request: {method} {path}")

    monkeypatch.setattr(api_client, "api_request", request)
    app = AppTest.from_file(APP_PATH)
    app.session_state["access_token"] = "test-token"
    app.run(timeout=30)
    assert not app.exception
    _load_first_recruiter_application_details(app)
    assert any("Reanalyse Job Description" == button.label for button in app.button)
    assert "Resume analysis:** Analysis outdated" in _rendered_text(app)
    next(button for button in app.button if button.label == "Reanalyse Job Description").click().run(timeout=30)
    assert not app.exception
    assert state["job_current"] is True
    rendered = _rendered_text(app)
    assert "Job analysis:** Analysis current" in rendered
    assert "Resume analysis:** Analysis outdated" in rendered
    assert "Match status:** Analysis outdated" in rendered
    assert "Combined evaluation:** Analysis outdated" in rendered
    assert "Video transcript:** Not available" in rendered
    assert "Video intelligence:** Analysis not available" in rendered
    assert not any(method == "POST" and path.startswith("/applications/9/") for method, path in calls)
