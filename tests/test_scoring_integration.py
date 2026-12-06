from backend.app import main
from backend.app.models import Job, Resume

from conftest import login_user, register_user


def test_application_runs_and_stores_existing_score_pipeline(client, db_session, monkeypatch, tmp_path):
    recruiter = register_user(client, role="recruiter")
    candidate = register_user(client)
    recruiter_token = login_user(client, recruiter["email"])
    candidate_token = login_user(client, candidate["email"])

    job_response = client.post(
        "/jobs",
        headers={"Authorization": f"Bearer {recruiter_token}"},
        json={"title": "NLP Engineer", "description": "Python, NLP, model deployment"},
    )
    assert job_response.status_code == 200
    job_id = job_response.json()["id"]

    resume_path = tmp_path / "candidate.pdf"
    resume_path.write_bytes(b"synthetic-test-resume")
    db_session.add(
        Resume(
            candidate_id=candidate["id"],
            filename="candidate.pdf",
            file_path=str(resume_path),
            extracted_text="Python NLP experience and model deployment.",
        )
    )
    db_session.commit()

    monkeypatch.setattr(main, "analyze_resume_with_ai", lambda text: {"skills": text})
    monkeypatch.setattr(main, "analyze_jd_with_ai", lambda text: {"skills": text})
    monkeypatch.setattr(
        main,
        "calculate_ats_score",
        lambda resume, jd: {"overall_ats_score": 72.0, "skills_match": 72.0},
    )
    monkeypatch.setattr(
        main,
        "analyze_resume_against_jd",
        lambda resume, jd: {
            "overall_semantic_score": 88.0,
            "section_scores": {"skills": {"score": 88.0, "status": "matched"}},
        },
    )

    application = client.post(
        "/applications",
        headers={"Authorization": f"Bearer {candidate_token}"},
        json={"job_id": job_id},
    )
    assert application.status_code == 200, application.text
    assert application.json()["ats_score"] == 72.0
    assert application.json()["semantic_score"] == 88.0
    assert application.json()["combined_score"] == 80.0

    duplicate = client.post(
        "/applications",
        headers={"Authorization": f"Bearer {candidate_token}"},
        json={"job_id": job_id},
    )
    assert duplicate.status_code == 409

    invalid_job = client.post(
        "/applications",
        headers={"Authorization": f"Bearer {candidate_token}"},
        json={"job_id": 999999999},
    )
    assert invalid_job.status_code == 404

    candidate_apps = client.get(
        "/applications", headers={"Authorization": f"Bearer {candidate_token}"}
    )
    assert len(candidate_apps.json()) == 1
    assert candidate_apps.json()[0]["candidate"]["email"] == candidate["email"]
