from datetime import timedelta
from unittest.mock import Mock

from backend.app import main
from backend.app.models import Application, Job, Resume
from conftest import login_user, register_user


def _saved_legacy_application(client, db_session, monkeypatch, *, candidate_email=None):
    recruiter = register_user(client, role="recruiter")
    candidate = register_user(client, email=candidate_email)
    recruiter_token = login_user(client, recruiter["email"])
    candidate_token = login_user(client, candidate["email"])
    job_response = client.post(
        "/jobs",
        headers={"Authorization": f"Bearer {recruiter_token}"},
        json={"title": "Data Engineer", "description": "Python, SQL, and data pipelines"},
    )
    assert job_response.status_code == 200
    job_id = job_response.json()["id"]
    db_session.add(Resume(
        candidate_id=candidate["id"],
        filename="synthetic.pdf",
        file_path="synthetic/test-only-resume.pdf",
        extracted_text="Python and SQL project experience.",
    ))
    db_session.commit()

    monkeypatch.setattr(main, "analyze_resume_with_ai", lambda _text: {"skills": ["Python"]})
    monkeypatch.setattr(main, "analyze_jd_with_ai", lambda _text: {"skills": ["Python"]})
    monkeypatch.setattr(main, "calculate_ats_score", lambda *_args: {"overall_ats_score": 72.0})
    monkeypatch.setattr(main, "analyze_resume_against_jd", lambda *_args: {"overall_semantic_score": 84.0})
    application_response = client.post(
        "/applications",
        headers={"Authorization": f"Bearer {candidate_token}"},
        json={"job_id": job_id},
    )
    assert application_response.status_code == 200, application_response.text
    return recruiter, candidate, recruiter_token, candidate_token, application_response.json()["id"]


def test_legacy_analysis_get_returns_saved_scores_without_commit_or_recalculation(
    client, db_session, monkeypatch
):
    recruiter, _candidate, recruiter_token, _candidate_token, application_id = _saved_legacy_application(
        client, db_session, monkeypatch
    )
    application = db_session.get(Application, application_id)
    saved = (application.ats_score, application.semantic_score, application.combined_score)
    other_application = Application(
        job_id=application.job_id,
        candidate_id=register_user(client)["id"],
        ats_score=11.0,
        semantic_score=22.0,
        combined_score=16.5,
    )
    db_session.add(other_application)
    db_session.commit()
    other_id = other_application.id

    monkeypatch.setattr(main, "analyze_resume_with_ai", Mock(side_effect=AssertionError("GET recalculated")))
    monkeypatch.setattr(main, "analyze_jd_with_ai", Mock(side_effect=AssertionError("GET recalculated")))
    monkeypatch.setattr(main, "calculate_ats_score", Mock(side_effect=AssertionError("GET recalculated")))
    monkeypatch.setattr(main, "analyze_resume_against_jd", Mock(side_effect=AssertionError("GET recalculated")))
    original_commit = db_session.commit
    db_session.commit = Mock(wraps=original_commit)

    url = f"/applications/{application_id}/analysis"
    first = client.get(url, headers={"Authorization": f"Bearer {recruiter_token}"})
    second = client.get(url, headers={"Authorization": f"Bearer {recruiter_token}"})

    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert first.json()["scores"] == {
        "ats_score": saved[0],
        "semantic_score": saved[1],
        "combined_score": saved[2],
    }
    assert first.json()["freshness_status"] == "unverified"
    assert first.json()["is_stale"] is False
    assert first.json()["ats_analysis"] is None
    assert first.json()["semantic_analysis"] is None
    db_session.commit.assert_not_called()
    assert (application.ats_score, application.semantic_score, application.combined_score) == saved
    db_session.expire_all()
    unrelated = db_session.get(Application, other_id)
    assert (unrelated.ats_score, unrelated.semantic_score, unrelated.combined_score) == (11.0, 22.0, 16.5)


def test_legacy_analysis_get_keeps_recruiter_ownership_check(client, db_session, monkeypatch):
    _owner, _candidate, _recruiter_token, candidate_token, application_id = _saved_legacy_application(client, db_session, monkeypatch)
    outsider = register_user(client, role="recruiter")
    outsider_token = login_user(client, outsider["email"])

    candidate_response = client.get(
        f"/applications/{application_id}/analysis",
        headers={"Authorization": f"Bearer {candidate_token}"},
    )
    response = client.get(
        f"/applications/{application_id}/analysis",
        headers={"Authorization": f"Bearer {outsider_token}"},
    )
    assert candidate_response.status_code == 403
    assert response.status_code == 404


def test_legacy_analysis_get_marks_scores_stale_after_resume_replacement(client, db_session, monkeypatch):
    _recruiter, _candidate, recruiter_token, _candidate_token, application_id = _saved_legacy_application(
        client, db_session, monkeypatch
    )
    application = db_session.get(Application, application_id)
    resume = db_session.query(Resume).filter_by(candidate_id=application.candidate_id).one()
    resume.uploaded_at = application.applied_at + timedelta(days=1)
    db_session.commit()
    saved_scores = (application.ats_score, application.semantic_score, application.combined_score)

    response = client.get(
        f"/applications/{application_id}/analysis",
        headers={"Authorization": f"Bearer {recruiter_token}"},
    )
    assert response.status_code == 200
    assert response.json()["freshness_status"] == "stale"
    assert response.json()["is_stale"] is True
    assert "uploaded after" in response.json()["freshness_message"]
    assert (application.ats_score, application.semantic_score, application.combined_score) == saved_scores


def test_legacy_analysis_get_reports_when_no_scores_are_saved(client, db_session, monkeypatch):
    _recruiter, _candidate, recruiter_token, _candidate_token, application_id = _saved_legacy_application(
        client, db_session, monkeypatch
    )
    application = db_session.get(Application, application_id)
    application.ats_score = None
    application.semantic_score = None
    application.combined_score = None
    db_session.commit()

    response = client.get(
        f"/applications/{application_id}/analysis",
        headers={"Authorization": f"Bearer {recruiter_token}"},
    )
    assert response.status_code == 404
    assert "No saved legacy analysis scores" in response.json()["detail"]
