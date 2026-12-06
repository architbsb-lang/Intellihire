from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from backend.app import analysis_versions, main as api_main, video_intelligence
from backend.app.analysis_versions import jd_analysis_source_fingerprint, resume_analysis_source_fingerprint
from backend.app.jd_intelligence import analyze_job_description
from backend.app.models import Application, Job, Resume, VideoIntroduction, VideoTranscriptAnalysis
from backend.app.resume_analyzer import analyze_resume_intelligence
from backend.app.video_intelligence import (
    VideoIntelligenceInputError,
    analyze_video_transcript,
    video_analysis_is_stale,
    video_intelligence_source_fingerprint,
)
from conftest import login_user, register_user


def _resume():
    text = "Professional Summary\nPython developer building NLP tools\nTechnical Skills\nPython, FastAPI, scikit-learn\nWork Experience\nML Intern at Acme Corp\nBuilt a Python service\nProjects\nIntelliHire Match\nCreated a machine learning matching project"
    return text, analyze_resume_intelligence(text).model_dump(mode="json")


def _job():
    text = "Required Skills:\nPython\nPreferred Skills:\nScikit-learn\nAdditional skills:\nAWS\nResponsibilities:\nBuild NLP services for healthcare recruitment."
    return text, analyze_job_description(text, "NLP Engineer").model_dump(mode="json")


def _video(text: str, segments: list[dict] | None = None):
    return SimpleNamespace(
        id=5,
        transcript_text=text,
        transcript_segments=segments or [{"start_seconds": 0.4, "end_seconds": 3.2, "text": text}],
        transcription_model="faster-whisper:base",
    )


def test_transcript_extraction_canonicalization_timestamped_claim_types_and_job_mapping():
    transcript = (
        "At my internship at Acme Corp, I built an NLP service using Python and FastAPI. "
        "I discussed my IntelliHire Match project, which used sklearn and AWS. "
        "The project reduced processing time by 30%. I solved a routing problem by training a model. "
        "I graduated with a computer science degree and discussed healthcare recruitment."
    )
    segments = [
        {"start_seconds": 1.25, "end_seconds": 7.5, "text": "At my internship at Acme Corp, I built an NLP service using Python and FastAPI."},
        {"start_seconds": 7.6, "end_seconds": 12.5, "text": "I discussed my IntelliHire Match project, which used sklearn and AWS."},
        {"start_seconds": 12.6, "end_seconds": 18.0, "text": "The project reduced processing time by 30%. I solved a routing problem by training a model."},
        {"start_seconds": 18.1, "end_seconds": 23.4, "text": "I graduated with a computer science degree and discussed healthcare recruitment."},
    ]
    _, resume = _resume()
    _, job = _job()
    result = analyze_video_transcript(transcript, segments, resume, job).model_dump(mode="json")
    skills = {item["canonical_skill_name"] for item in result["skills_explicitly_mentioned"] + result["technologies_and_tools"]}
    assert {"Natural Language Processing", "Python", "FastAPI", "scikit-learn", "AWS"} <= skills
    assert result["internship_experience"]
    assert result["projects_discussed"]
    assert result["achievements_and_outcomes"]
    assert result["problem_solving_examples"]
    assert result["education_and_certifications"]
    python = next(item for item in result["skills_explicitly_mentioned"] if item["canonical_skill_name"] == "Python")
    assert python["evidence"][0]["excerpt"] == segments[0]["text"]
    assert python["evidence"][0]["start_seconds"] == 1.25
    relevance = result["job_relevance"]
    assert relevance["mandatory_requirements"]["coverage_available"] is True
    assert relevance["mandatory_requirements"]["requirements_with_transcript_evidence"] == 1
    assert relevance["preferred_requirements"]["requirements_with_transcript_evidence"] == 2
    assert any(item["requirement_name"] == "Natural Language Processing" for item in relevance["mentioned_requirements"])
    assert relevance["additional_relevant_skills"]
    assert result["technical_project_details_communicated"]


def test_mentioned_jd_skills_are_not_upgraded_to_requirements_and_empty_requirement_coverage_is_unavailable():
    transcript = "I used Python in a small project."
    job = {"required_skills": [], "preferred_skills": [], "mentioned_skills": [{"name": "Python", "requirement_type": "mentioned", "text": "Python is mentioned in the description."}]}
    result = analyze_video_transcript(transcript, [{"start_seconds": 2, "end_seconds": 4, "text": transcript}], {}, job).model_dump(mode="json")
    relevance = result["job_relevance"]
    assert relevance["mandatory_requirements"]["coverage_available"] is False
    assert relevance["preferred_requirements"]["coverage_available"] is False
    assert relevance["mandatory_requirements"]["requirements_identified"] == 0
    assert relevance["preferred_requirements"]["requirements_identified"] == 0
    assert relevance["mentioned_requirements"][0]["supporting_evidence_found"] is True


def test_unaddressed_requirements_are_not_treated_as_candidate_skill_absence():
    transcript = "I built a reporting tool with Python."
    job = {
        "required_skills": [{"name": "SQL", "requirement_type": "required", "text": "SQL is required."}],
        "preferred_skills": [{"name": "Docker", "requirement_type": "preferred", "text": "Docker is preferred."}],
        "mentioned_skills": [],
    }
    result = analyze_video_transcript(transcript, [{"start_seconds": 0, "end_seconds": 4, "text": transcript}], {}, job).model_dump(mode="json")
    relevance = result["job_relevance"]
    assert relevance["mandatory_requirements"]["requirements_with_transcript_evidence"] == 0
    assert relevance["preferred_requirements"]["requirements_with_transcript_evidence"] == 0
    assert {item["requirement_name"] for item in relevance["unaddressed_requirements"]} == {"SQL", "Docker"}
    assert all("does not establish" in item["explanation"] for item in relevance["unaddressed_requirements"])
    assert any("do not establish" in warning for warning in relevance["warnings"])


def test_resume_video_consistency_and_neutral_potential_discrepancy():
    transcript = "I never used Python. I discussed my Fleet Analytics project."
    resume = {
        "technical_skills": {"Programming Languages": [{"name": "Python", "text": "Python used in resume"}]},
        "projects": [{"title": "Fleet Analytics", "description": "Python analytics project", "evidence": [{"text": "Fleet Analytics"}]}],
        "work_experience": [],
    }
    result = analyze_video_transcript(transcript, [{"start_seconds": 5, "end_seconds": 9, "text": transcript}], resume, {}).model_dump(mode="json")
    consistency = result["resume_video_consistency"]
    assert consistency["skills_in_both"][0]["information"] == "Python"
    assert consistency["projects_in_both"][0]["information"] == "Fleet Analytics"
    assert consistency["potential_discrepancies"][0]["label"] == "Potential discrepancy requiring verification"
    assert "dishonesty" in consistency["potential_discrepancies"][0]["explanation"]


def test_experience_is_distinguished_from_project_and_relevant_claims_keep_evidence():
    transcript = "I worked as a data engineer at Northwind where I built Python pipelines. I was responsible for improving ETL reliability. My capstone project implemented a Python forecasting tool."
    resume = {
        "work_experience": [{"job_title": "Data Engineer", "company": "Northwind", "experience_type": "employment", "responsibilities": [{"text": "Built Python pipelines at Northwind"}]}],
        "projects": [{"title": "Forecasting Tool", "description": "Python forecasting capstone"}],
        "technical_skills": {"Programming Languages": [{"name": "Python", "text": "Python"}]},
    }
    job = {"required_skills": [{"name": "Python", "requirement_type": "required", "text": "Python required"}], "preferred_skills": [], "mentioned_skills": []}
    result = analyze_video_transcript(transcript, [{"start_seconds": 0, "end_seconds": 10, "text": transcript}], resume, job).model_dump(mode="json")
    assert len(result["relevant_work_experience"]) == 1
    assert len(result["projects_discussed"]) == 1
    assert result["job_relevance"]["relevant_experience"]
    assert result["resume_video_consistency"]["experience_in_both"]
    assert all(item["evidence"] for item in result["relevant_work_experience"] + result["projects_discussed"])


def test_transcript_only_claims_and_resume_only_information_are_labeled_neutrally():
    transcript = "I built a new Go service and discussed the Aurora Forecast project."
    resume = {
        "technical_skills": {"Programming Languages": [{"name": "Python", "text": "Python"}]},
        "projects": [{"title": "Hiring Trends", "description": "Recruitment project"}],
        "work_experience": [{"job_title": "Data Analyst", "company": "Northwind", "evidence": [{"text": "Data Analyst at Northwind"}]}],
    }
    result = analyze_video_transcript(transcript, None, resume, {}).model_dump(mode="json")
    consistency = result["resume_video_consistency"]
    assert any(item["label"] == "Video-only claim" for item in consistency["video_only_claims"])
    assert any(item["item_type"] == "skill" and item["information"] == "Python" for item in consistency["resume_only_information"])
    assert any(item["item_type"] == "project" and item["information"] == "Hiring Trends" for item in consistency["resume_only_information"])
    assert any("Timestamped transcript segments were unavailable" in warning for warning in result["warnings"])


def test_missing_transcript_fails_and_source_fingerprint_tracks_actual_inputs_and_versions(monkeypatch):
    with pytest.raises(VideoIntelligenceInputError, match="empty"):
        analyze_video_transcript("  ", [], {}, {})
    transcript = "Python developer"
    _, resume = _resume()
    _, job = _job()
    video = _video(transcript)
    fingerprint = video_intelligence_source_fingerprint(video, resume, job)
    record = SimpleNamespace(
        source_fingerprint=fingerprint,
        version_metadata=video_intelligence.video_intelligence_version_metadata(video, resume, job),
        analyzer_version=analysis_versions.VIDEO_INTELLIGENCE_VERSION,
        skill_catalog_version=analysis_versions.SKILL_CATALOG_VERSION,
    )
    assert video_analysis_is_stale(record, video, resume, job) is False
    video.transcript_text = "Python and SQL developer"
    assert video_analysis_is_stale(record, video, resume, job) is True
    video.transcript_text = transcript
    monkeypatch.setattr(video_intelligence, "VIDEO_INTELLIGENCE_VERSION", "2.0")
    assert video_analysis_is_stale(record, video, resume, job) is True


def test_saved_analysis_goes_stale_for_resume_jd_and_skill_catalog_changes(monkeypatch):
    video = _video("Python developer")
    _, resume = _resume()
    _, job = _job()
    record = SimpleNamespace(
        source_fingerprint=video_intelligence_source_fingerprint(video, resume, job),
        version_metadata=video_intelligence.video_intelligence_version_metadata(video, resume, job),
        analyzer_version=analysis_versions.VIDEO_INTELLIGENCE_VERSION,
        skill_catalog_version=analysis_versions.SKILL_CATALOG_VERSION,
    )
    changed_resume = {**resume, "technical_skills": {"Programming Languages": [{"name": "Rust", "text": "Rust"}]}}
    assert video_analysis_is_stale(record, video, changed_resume, job) is True
    changed_job = {**job, "required_skills": [{"name": "SQL", "requirement_type": "required", "text": "SQL"}]}
    assert video_analysis_is_stale(record, video, resume, changed_job) is True
    monkeypatch.setattr(video_intelligence, "SKILL_CATALOG_VERSION", "next-catalog")
    assert video_analysis_is_stale(record, video, resume, job) is True


def _create_application_data(client, db_session, *, transcript="I used Python to build an NLP project.", with_resume_analysis=True, with_job_analysis=True, status="completed"):
    candidate = register_user(client, role="candidate")
    recruiter = register_user(client, role="recruiter")
    job_text = "Required Skills:\nPython\nPreferred Skills:\nNLP\nResponsibilities:\nBuild data services."
    job = Job(
        recruiter_id=recruiter["id"],
        title="NLP Engineer",
        description=job_text,
        structured_analysis=analyze_job_description(job_text, "NLP Engineer").model_dump(mode="json") if with_job_analysis else None,
    )
    db_session.add(job)
    db_session.flush()
    application = Application(job_id=job.id, candidate_id=candidate["id"])
    db_session.add(application)
    resume_text = "Professional Summary\nPython engineer\nTechnical Skills\nPython, NLP\nProjects\nNLP Builder\nBuilt a Python NLP service"
    db_session.add(Resume(
        candidate_id=candidate["id"],
        filename="synthetic.pdf",
        file_path="synthetic/resume.pdf",
        extracted_text=resume_text,
        structured_analysis=analyze_resume_intelligence(resume_text).model_dump(mode="json") if with_resume_analysis else None,
    ))
    db_session.flush()
    video = VideoIntroduction(
        candidate_id=candidate["id"],
        application_id=application.id,
        original_filename="intro.mp4",
        storage_key="d" * 32 + ".mp4",
        file_size_bytes=1024,
        duration_seconds=15,
        mime_type="video/mp4",
        container_format="mp4",
        status=status,
        audio_extraction_status="completed",
        transcription_status="completed" if status == "completed" else status,
        transcript_text=transcript,
        transcript_segments=[{"start_seconds": 1.0, "end_seconds": 3.0, "text": transcript}],
        transcription_model="mock-whisper",
        is_active=True,
    )
    db_session.add(video)
    db_session.commit()
    return candidate, recruiter, application, video


def test_video_analysis_api_auth_history_dedup_and_stale_detection(client, db_session, monkeypatch):
    candidate, recruiter, application, video = _create_application_data(client, db_session)
    other_candidate = register_user(client, role="candidate")
    other_recruiter = register_user(client, role="recruiter")
    other_job = Job(recruiter_id=other_recruiter["id"], title="Other", description="Other")
    db_session.add(other_job)
    db_session.flush()
    other_app = Application(job_id=other_job.id, candidate_id=other_candidate["id"])
    db_session.add(other_app)
    db_session.commit()

    candidate_headers = {"Authorization": f"Bearer {login_user(client, candidate['email'])}"}
    recruiter_headers = {"Authorization": f"Bearer {login_user(client, recruiter['email'])}"}
    other_candidate_headers = {"Authorization": f"Bearer {login_user(client, other_candidate['email'])}"}
    other_recruiter_headers = {"Authorization": f"Bearer {login_user(client, other_recruiter['email'])}"}
    path = f"/applications/{application.id}/video-analysis"

    assert client.get(path, headers=other_candidate_headers).status_code == 404
    assert client.get(path, headers=other_recruiter_headers).status_code == 404
    assert client.post(path, headers=other_candidate_headers).status_code == 404
    assert client.post(path + "/reanalyze", headers=other_candidate_headers).status_code == 404
    assert client.post(path + "/reanalyze", headers=other_recruiter_headers).status_code == 404
    generated = client.post(path, headers=recruiter_headers)
    assert generated.status_code == 200, generated.text
    assert generated.json()["is_stale"] is False
    assert generated.json()["analysis"]["skills_explicitly_mentioned"]
    assert generated.json()["analysis"]["job_relevance"]["mandatory_requirements"]["coverage_available"] is True
    assert client.get(path, headers=candidate_headers).status_code == 200
    repeated = client.post(path, headers=recruiter_headers)
    assert repeated.status_code == 200 and repeated.json()["id"] == generated.json()["id"]
    refreshed = client.post(path + "/reanalyze", headers=candidate_headers)
    assert refreshed.status_code == 200 and refreshed.json()["id"] == generated.json()["id"]
    assert db_session.query(VideoTranscriptAnalysis).filter_by(video_id=video.id).count() == 1

    db_session.expire_all()
    saved_video = db_session.query(VideoIntroduction).filter_by(id=video.id).one()
    saved_video.transcript_text = "I used Python and SQL to build an NLP project."
    db_session.commit()
    stale = client.get(path, headers=recruiter_headers)
    assert stale.status_code == 200 and stale.json()["is_stale"] is True
    updated = client.post(path, headers=recruiter_headers)
    assert updated.status_code == 200 and updated.json()["id"] != generated.json()["id"]
    assert db_session.query(VideoTranscriptAnalysis).filter_by(video_id=video.id).count() == 2


@pytest.mark.parametrize(
    "transcript,with_resume,with_job,status,expected_code,expected_detail",
    [
        ("I used Python.", True, True, "failed", 409, "transcription failed"),
        ("", True, True, "completed", 422, "transcript is empty"),
        ("I used Python.", False, True, "completed", 409, "Resume analysis is unavailable"),
        ("I used Python.", True, False, "completed", 409, "Job analysis is unavailable"),
    ],
)
def test_video_analysis_api_reports_missing_failed_and_empty_inputs(client, db_session, transcript, with_resume, with_job, status, expected_code, expected_detail):
    candidate, _, application, _ = _create_application_data(
        client, db_session, transcript=transcript,
        with_resume_analysis=with_resume, with_job_analysis=with_job, status=status,
    )
    headers = {"Authorization": f"Bearer {login_user(client, candidate['email'])}"}
    response = client.post(f"/applications/{application.id}/video-analysis", headers=headers)
    assert response.status_code == expected_code
    assert expected_detail.casefold() in response.json()["detail"].casefold()


def test_video_analysis_api_missing_video_and_legacy_source_analysis(client, db_session):
    candidate, recruiter, application, video = _create_application_data(client, db_session)
    headers = {"Authorization": f"Bearer {login_user(client, candidate['email'])}"}
    video.is_active = False
    db_session.commit()
    assert client.post(f"/applications/{application.id}/video-analysis", headers=headers).status_code == 404

    video.is_active = True
    resume = db_session.query(Resume).filter_by(candidate_id=candidate["id"]).one()
    resume.structured_analysis = {"technical_skills": {}}
    db_session.commit()
    response = client.post(f"/applications/{application.id}/video-analysis", headers=headers)
    assert response.status_code == 409
    assert "Resume analysis is stale" in response.json()["detail"]
