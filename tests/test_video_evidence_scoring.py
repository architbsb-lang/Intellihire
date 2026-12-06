import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from backend.app import analysis_versions, main as api_main, video_evidence_scoring
from backend.app.analysis_versions import jd_analysis_source_fingerprint, jd_source_versions, resume_analysis_source_fingerprint, resume_source_versions
from backend.app.jd_intelligence import analyze_job_description
from backend.app.models import Application, Job, Resume, VideoEvidenceScore, VideoIntroduction, VideoTranscriptAnalysis
from backend.app.resume_analyzer import analyze_resume_intelligence
from backend.app.video_evidence_scoring import score_video_evidence, video_evidence_fingerprints, video_evidence_score_is_stale
from backend.app.video_intelligence import analyze_video_transcript, video_intelligence_source_fingerprint, video_intelligence_version_metadata
from backend.app.video_scoring_config import DEFAULT_VIDEO_EVIDENCE_WEIGHTS, get_video_evidence_weights
from conftest import login_user, register_user


def _ref(text, start=1.0, end=3.0):
    return {"excerpt": text, "start_seconds": start, "end_seconds": end}


def _score_fixture():
    example = "I built a Python ETL pipeline that reduced processing time by 20%."
    responsibility = "I was responsible for designing ETL pipelines and loading SQL records."
    claim = "I used FastAPI for a service."
    analysis = {
        "skills_explicitly_mentioned": [{"information": "Python", "canonical_skill_name": "Python", "evidence_classification": "explicit_transcript_mention", "extraction_certainty": .98, "evidence": [_ref(example)]}],
        "technologies_and_tools": [{"information": "FastAPI", "canonical_skill_name": "FastAPI", "evidence_classification": "explicit_transcript_mention", "extraction_certainty": .98, "evidence": [_ref(claim, 4, 6)]}],
        "projects_discussed": [{"information": "ETL project", "kind": "project_claim", "extraction_certainty": .8, "evidence": [_ref(example)]}],
        "relevant_work_experience": [],
        "internship_experience": [],
        "responsibilities": [{"information": responsibility, "kind": "responsibility_claim", "extraction_certainty": .8, "evidence": [_ref(responsibility, 7, 10)]}],
        "problem_solving_examples": [{"information": example, "kind": "problem_solving_example_claim", "extraction_certainty": .8, "evidence": [_ref(example)]}],
        "achievements_and_outcomes": [{"information": example, "kind": "achievement_or_outcome_claim", "extraction_certainty": .8, "evidence": [_ref(example)]}],
        "technical_project_details_communicated": [{"information": example, "kind": "technical_project_or_work_detail", "extraction_certainty": .8, "evidence": [_ref(example)]}],
        "domain_knowledge": [{"information": "Healthcare data systems", "kind": "domain_knowledge_mention", "extraction_certainty": .8, "evidence": [_ref("I worked on healthcare data systems.", 11, 13)]}],
        "job_relevance": {
            "mandatory_requirements": {"requirements_identified": 2, "requirements_with_transcript_evidence": 1, "coverage_available": True, "items": [
                {"requirement_name": "Python", "requirement_type": "required", "supporting_evidence_found": True, "evidence": [_ref(example)], "explanation": "Python was mentioned."},
                {"requirement_name": "SQL", "requirement_type": "required", "supporting_evidence_found": False, "evidence": [], "explanation": "Not addressed."},
            ]},
            "preferred_requirements": {"requirements_identified": 1, "requirements_with_transcript_evidence": 1, "coverage_available": True, "items": [
                {"requirement_name": "FastAPI", "requirement_type": "preferred", "supporting_evidence_found": True, "evidence": [_ref(claim, 4, 6)], "explanation": "Mentioned."},
            ]},
            "mentioned_requirements": [{"requirement_name": "Docker", "requirement_type": "mentioned", "supporting_evidence_found": True, "evidence": [_ref("I built a Docker service.", 14, 16)], "explanation": "Other mention."}],
            "additional_relevant_skills": [{"information": "Docker", "canonical_skill_name": "Docker", "kind": "skill_mention", "extraction_certainty": .9, "evidence": [_ref("I built a Docker service.", 14, 16)]}],
            "relevant_experience": [],
            "relevant_projects": [{"information": "ETL project", "kind": "project_claim", "extraction_certainty": .8, "evidence": [_ref(example)]}],
            "unaddressed_requirements": [],
            "warnings": [],
        },
        "resume_video_consistency": {"skills_in_both": [], "projects_in_both": [], "experience_in_both": [], "video_only_claims": [], "resume_only_information": [], "potential_discrepancies": []},
        "warnings": [],
    }
    job = {
        "required_skills": [{"name": "Python"}, {"name": "SQL"}],
        "preferred_skills": [{"name": "FastAPI"}],
        "mentioned_skills": [{"name": "Docker"}],
        "responsibilities": [{"text": "Design ETL pipelines"}],
        "domain_knowledge": [{"text": "Healthcare data systems"}],
    }
    resume = {"analysis_source_fingerprint": "r" * 64, "analysis_versions": {"resume_analyzer": "1.0", "skill_catalog": "1.2"}, "technical_skills": {}}
    video = SimpleNamespace(id=5, is_active=True, transcript_text=example + " " + responsibility + " " + claim, transcript_segments=[], transcription_model="faster-whisper:base")
    intelligence = SimpleNamespace(id=13, source_fingerprint="i" * 64, analyzer_version="1.0", skill_catalog_version="1.2", version_metadata={}, analysis=analysis)
    return video, intelligence, resume, job


def test_default_video_score_weights_and_weighted_renormalization():
    video, intelligence, resume, job = _score_fixture()
    result = score_video_evidence(video, intelligence, resume, job)
    assert sum(get_video_evidence_weights().values()) == pytest.approx(1.0)
    assert get_video_evidence_weights() == pytest.approx(DEFAULT_VIDEO_EVIDENCE_WEIGHTS)
    assert result["analysis_status"] == "completed"
    assert result["available_component_count"] == 5
    assert result["unavailable_component_count"] == 0
    assert result["final_score"] == pytest.approx(sum(component["contribution"] for component in result["components"].values()))
    assert result["assessment_coverage"] == 100
    assert result["components"]["required_skill_evidence"]["score"] == pytest.approx(52.0)


def test_weight_config_is_central_validated_and_fingerprinted(monkeypatch):
    configured = {**DEFAULT_VIDEO_EVIDENCE_WEIGHTS, "specific_examples": .1}
    monkeypatch.setenv("INTELLIHIRE_VIDEO_EVIDENCE_WEIGHTS", json.dumps(configured))
    weights = get_video_evidence_weights()
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["specific_examples"] > DEFAULT_VIDEO_EVIDENCE_WEIGHTS["specific_examples"]
    monkeypatch.setenv("INTELLIHIRE_VIDEO_EVIDENCE_WEIGHTS", "{bad json")
    with pytest.raises(ValueError, match="JSON object"):
        get_video_evidence_weights()
    monkeypatch.setenv("INTELLIHIRE_VIDEO_EVIDENCE_WEIGHTS", json.dumps({key: 0 for key in DEFAULT_VIDEO_EVIDENCE_WEIGHTS}))
    with pytest.raises(ValueError, match="At least one"):
        get_video_evidence_weights()


def test_no_explicit_requirements_marks_skill_component_unavailable_and_emits_partial_result():
    video, intelligence, resume, job = _score_fixture()
    intelligence.analysis["job_relevance"]["mandatory_requirements"]["items"] = []
    intelligence.analysis["job_relevance"]["preferred_requirements"]["items"] = []
    intelligence.analysis["job_relevance"]["mandatory_requirements"]["requirements_identified"] = 0
    intelligence.analysis["job_relevance"]["preferred_requirements"]["requirements_identified"] = 0
    job["required_skills"], job["preferred_skills"] = [], []
    job["mentioned_skills"] = []
    result = score_video_evidence(video, intelligence, resume, job)
    component = result["components"]["required_skill_evidence"]
    assert component["available"] is False
    assert component["score"] is None
    assert "explicit mandatory or preferred" in component["unavailable_reason"].lower()
    assert result["analysis_status"] == "partial"
    assert result["assessment_coverage"] < 100


def test_no_assessable_components_returns_unavailable_not_a_misleading_zero():
    video, intelligence, resume, job = _score_fixture()
    intelligence.analysis = {"job_relevance": {"mandatory_requirements": {"items": []}, "preferred_requirements": {"items": []}}, "resume_video_consistency": {}}
    job.clear()
    result = score_video_evidence(video, intelligence, resume, job)
    assert result["final_score"] is None
    assert result["analysis_status"] == "unavailable"
    assert result["assessment_coverage"] == 0


def test_zero_weight_only_available_component_does_not_claim_score_is_available():
    video, intelligence, resume, job = _score_fixture()
    # Leave only project/work evidence available and assign that component no weight.
    intelligence.analysis["job_relevance"]["mandatory_requirements"]["items"] = []
    intelligence.analysis["job_relevance"]["preferred_requirements"]["items"] = []
    intelligence.analysis["job_relevance"]["relevant_projects"] = [
        {"information": "ETL project", "kind": "project_claim", "evidence": [_ref("I built a Python ETL project.")]}
    ]
    intelligence.analysis["job_relevance"]["relevant_experience"] = []
    intelligence.analysis["responsibilities"] = []
    intelligence.analysis["domain_knowledge"] = []
    intelligence.analysis["problem_solving_examples"] = []
    intelligence.analysis["achievements_and_outcomes"] = []
    intelligence.analysis["technical_project_details_communicated"] = []
    job["required_skills"], job["preferred_skills"], job["mentioned_skills"] = [], [], []
    job["responsibilities"], job["domain_knowledge"] = [], []
    weights = {key: 0 for key in DEFAULT_VIDEO_EVIDENCE_WEIGHTS}
    weights["required_skill_evidence"] = 1
    result = score_video_evidence(video, intelligence, resume, job, weights)
    assert result["final_score"] is None
    assert result["analysis_status"] == "unavailable"
    assert result["assessment_coverage"] == 0


def test_skill_claim_is_not_demonstrated_and_unaddressed_skill_is_not_claimed_missing():
    video, intelligence, resume, job = _score_fixture()
    skill_score = score_video_evidence(video, intelligence, resume, job)
    fastapi_row = next(item for item in skill_score["components"]["required_skill_evidence"]["evidence"] if item["information"] == "FastAPI")
    assert fastapi_row["evidence_status"] == "explicitly_claimed_by_candidate"
    assert fastapi_row["evidence_status"] != "explicitly_demonstrated_through_example"
    assert any(item["requirement_name"] == "SQL" and item["status"] == "not_addressed" for item in skill_score["unaddressed_requirements"])
    assert any("does not establish" in item["explanation"] for item in skill_score["unaddressed_requirements"])


def test_duplicate_example_evidence_is_deduplicated_and_timestamps_are_preserved():
    video, intelligence, resume, job = _score_fixture()
    result = score_video_evidence(video, intelligence, resume, job)
    examples = result["components"]["specific_examples"]["evidence"]
    matching = [item for item in examples if item["excerpt"].startswith("I built a Python ETL")]
    assert len(matching) == 1
    assert matching[0]["start_seconds"] == 1.0
    assert matching[0]["end_seconds"] == 3.0
    skill = next(item for item in result["components"]["required_skill_evidence"]["evidence"] if item["information"] == "Python")
    assert skill["evidence_status"] == "explicitly_demonstrated_through_example"


def test_resume_consistency_findings_are_neutral_and_do_not_change_score():
    video, intelligence, resume, job = _score_fixture()
    before = score_video_evidence(video, intelligence, resume, job)
    intelligence.analysis["resume_video_consistency"]["potential_discrepancies"] = [
        {"label": "Potential discrepancy requiring verification", "item_type": "skill", "information": "Python", "explanation": "Review neutrally."}
    ]
    after = score_video_evidence(video, intelligence, resume, job)
    assert after["final_score"] == before["final_score"]
    assert after["consistency_findings"]["potential_discrepancies"][0]["label"] == "Potential discrepancy requiring verification"
    assert any("do not affect the score" in item for item in after["warnings"])


def test_fingerprint_tracks_transcript_resume_jd_intelligence_weights_and_algorithm(monkeypatch):
    video, intelligence, resume, job = _score_fixture()
    weights = get_video_evidence_weights()
    fingerprints = video_evidence_fingerprints(video, intelligence, resume, job, weights)
    record = SimpleNamespace(
        video_id=video.id,
        video_intelligence_analysis_id=intelligence.id,
        source_fingerprint=fingerprints["source_fingerprint"],
        transcript_fingerprint=fingerprints["transcript_fingerprint"],
        resume_analysis_fingerprint=fingerprints["resume_analysis_fingerprint"],
        jd_analysis_fingerprint=fingerprints["jd_analysis_fingerprint"],
        scoring_version=analysis_versions.VIDEO_EVIDENCE_SCORING_VERSION,
    )
    assert video_evidence_score_is_stale(record, video, intelligence, resume, job, weights) is False
    video.transcript_text += " Changed transcript."
    assert video_evidence_score_is_stale(record, video, intelligence, resume, job, weights) is True
    video.transcript_text = "I built a Python ETL pipeline that reduced processing time by 20%. I was responsible for designing ETL pipelines and loading SQL records. I used FastAPI for a service."
    changed_resume = {**resume, "technical_skills": {"Programming Languages": [{"name": "Rust"}]}}
    assert video_evidence_score_is_stale(record, video, intelligence, changed_resume, job, weights) is True
    changed_job = {**job, "responsibilities": [{"text": "Build cloud services"}]}
    assert video_evidence_score_is_stale(record, video, intelligence, resume, changed_job, weights) is True
    changed_intelligence = SimpleNamespace(**{**intelligence.__dict__, "id": 14})
    assert video_evidence_score_is_stale(record, video, changed_intelligence, resume, job, weights) is True
    changed_weights = {**weights, "specific_examples": weights["specific_examples"] + .01}
    assert video_evidence_score_is_stale(record, video, intelligence, resume, job, changed_weights) is True
    monkeypatch.setattr(video_evidence_scoring, "VIDEO_EVIDENCE_SCORING_VERSION", "2.0")
    assert video_evidence_score_is_stale(record, video, intelligence, resume, job, weights) is True


def _create_scoring_application(client, db_session, *, with_intelligence=True):
    candidate = register_user(client, role="candidate")
    recruiter = register_user(client, role="recruiter")
    other_recruiter = register_user(client, role="recruiter")
    jd_text = "Required Skills:\nPython\nPreferred Skills:\nFastAPI\nResponsibilities:\nDesign ETL pipelines.\nDomain knowledge:\nHealthcare data systems."
    job_analysis = analyze_job_description(jd_text, "Data Engineer").model_dump(mode="json")
    job = Job(recruiter_id=recruiter["id"], title="Data Engineer", description=jd_text, structured_analysis=job_analysis)
    db_session.add(job)
    db_session.flush()
    application = Application(job_id=job.id, candidate_id=candidate["id"])
    db_session.add(application)
    resume_text = "Professional Summary\nPython engineer\nTechnical Skills\nPython, FastAPI\nProjects\nETL pipeline"
    resume_analysis = analyze_resume_intelligence(resume_text).model_dump(mode="json")
    resume = Resume(candidate_id=candidate["id"], filename="synthetic.pdf", file_path="synthetic/resume.pdf", extracted_text=resume_text, structured_analysis=resume_analysis)
    db_session.add(resume)
    db_session.flush()
    transcript = "I built a Python ETL pipeline that reduced processing time by 20%. I was responsible for designing ETL pipelines and loading SQL records. I used FastAPI for a service. I worked on healthcare data systems."
    video = VideoIntroduction(
        candidate_id=candidate["id"], application_id=application.id, original_filename="intro.mp4",
        storage_key=("e" * 32) + ".mp4", file_size_bytes=2048, duration_seconds=16,
        mime_type="video/mp4", container_format="mp4", status="completed",
        audio_extraction_status="completed", transcription_status="completed", transcript_text=transcript,
        transcript_segments=[{"start_seconds": 1.0, "end_seconds": 8.0, "text": transcript}],
        transcription_model="mock-whisper", is_active=True,
    )
    db_session.add(video)
    db_session.flush()
    if with_intelligence:
        intelligence_data = analyze_video_transcript(transcript, video.transcript_segments, resume_analysis, job_analysis).model_dump(mode="json")
        versions = video_intelligence_version_metadata(video, resume_analysis, job_analysis)
        db_session.add(VideoTranscriptAnalysis(
            video_id=video.id,
            source_fingerprint=video_intelligence_source_fingerprint(video, resume_analysis, job_analysis),
            analyzer_version=versions["video_intelligence"],
            skill_catalog_version=versions["skill_catalog"],
            version_metadata=versions,
            analysis=intelligence_data,
        ))
    other_job = Job(recruiter_id=other_recruiter["id"], title="Other", description="Other job")
    db_session.add(other_job)
    db_session.flush()
    other_application = Application(job_id=other_job.id, candidate_id=candidate["id"])
    db_session.add(other_application)
    db_session.commit()
    return candidate, recruiter, other_recruiter, application, video


def test_video_score_api_authorization_persistence_deduplication_staleness_and_history(client, db_session):
    candidate, recruiter, other_recruiter, application, video = _create_scoring_application(client, db_session)
    candidate_headers = {"Authorization": f"Bearer {login_user(client, candidate['email'])}"}
    recruiter_headers = {"Authorization": f"Bearer {login_user(client, recruiter['email'])}"}
    other_headers = {"Authorization": f"Bearer {login_user(client, other_recruiter['email'])}"}
    path = f"/applications/{application.id}/video-score"

    assert client.post(path, headers=candidate_headers).status_code == 403
    assert client.get(path, headers=candidate_headers).status_code == 403
    assert client.post(path, headers=other_headers).status_code == 404
    assert client.get(path, headers=other_headers).status_code == 404
    created = client.post(path, headers=recruiter_headers)
    assert created.status_code == 200, created.text
    body = created.json()
    assert body["analysis_status"] in {"completed", "partial", "unavailable"}
    assert body["disclaimer"] and body["assessment_coverage"] >= 0
    assert body["video_id"] == video.id
    saved = client.get(path, headers=recruiter_headers)
    assert saved.status_code == 200 and saved.json()["is_stale"] is False
    duplicate = client.post(path, headers=recruiter_headers)
    assert duplicate.status_code == 200 and duplicate.json()["id"] == body["id"]
    assert db_session.query(VideoEvidenceScore).filter_by(application_id=application.id).count() == 1

    db_session.expire_all()
    video_row = db_session.query(VideoIntroduction).filter_by(id=video.id).one()
    video_row.transcript_text += " Additional transcript claim."
    db_session.commit()
    stale = client.get(path, headers=recruiter_headers)
    assert stale.status_code == 200 and stale.json()["is_stale"] is True
    refreshed_intelligence = client.post(f"/applications/{application.id}/video-analysis/reanalyze", headers=recruiter_headers)
    assert refreshed_intelligence.status_code == 200, refreshed_intelligence.text
    recalculated = client.post(path + "/reanalyze", headers=recruiter_headers)
    assert recalculated.status_code == 200, recalculated.text
    assert recalculated.json()["id"] != body["id"]
    assert db_session.query(VideoEvidenceScore).filter_by(application_id=application.id).count() == 2
    old = db_session.query(VideoEvidenceScore).filter_by(id=body["id"]).one()
    assert old.source_fingerprint == body["source_fingerprint"]
    assert client.get(path, headers=recruiter_headers).json()["is_stale"] is False


def test_video_score_api_requires_processed_video_intelligence(client, db_session):
    candidate, recruiter, _, application, _ = _create_scoring_application(client, db_session, with_intelligence=False)
    headers = {"Authorization": f"Bearer {login_user(client, recruiter["email"])}"}
    response = client.post(f"/applications/{application.id}/video-score", headers=headers)
    assert response.status_code == 409
    assert "Video transcript intelligence is unavailable" in response.json()["detail"]


def test_video_score_api_marks_saved_result_stale_after_video_removal(client, db_session):
    _, recruiter, _, application, video = _create_scoring_application(client, db_session)
    headers = {"Authorization": f"Bearer {login_user(client, recruiter["email"])}"}
    generated = client.post(f"/applications/{application.id}/video-score", headers=headers)
    assert generated.status_code == 200, generated.text
    video.is_active = False
    video.status = "deleted"
    db_session.commit()
    response = client.get(f"/applications/{application.id}/video-score", headers=headers)
    assert response.status_code == 200
    assert response.json()["is_stale"] is True
