from datetime import datetime, timezone

import pytest

from backend.app.analysis_versions import jd_analysis_source_fingerprint, jd_source_versions, resume_analysis_source_fingerprint, resume_source_versions
from backend.app.jd_intelligence import analyze_job_description
from backend.app.main import app
from backend.app.matching_service import matching_artifact_versions, source_fingerprint
from backend.app.models import Application, Job, MatchingResult, Resume, UnifiedCandidateEvaluation
from backend.app.resume_analyzer import analyze_resume_intelligence
from backend.app.unified_scoring import (
    RESUME_SUBCOMPONENT_WEIGHTS,
    TOP_LEVEL_WEIGHTS,
    calculate_unified_score,
    unified_source_fingerprints,
)
from conftest import login_user, register_user


def test_unified_score_uses_exactly_two_primary_components_and_requested_formula():
    result = calculate_unified_score(ats_score=80, semantic_similarity_score=60, video_analysis_score=90)
    assert result["resume_score"] == 70
    assert result["overall_score"] == 74
    assert result["configured_weights"] == TOP_LEVEL_WEIGHTS == {"resume_score": .8, "video_analysis_score": .2}
    assert result["components"].keys() == {"resume_score", "video_analysis_score"}
    assert result["components"]["resume_score"]["contribution"] == 56
    assert result["components"]["video_analysis_score"]["contribution"] == 18
    assert result["analysis_status"] == "completed"


@pytest.mark.parametrize("ats,semantic,expected", [
    (None, 70, 70),
    (80, None, 80),
])
def test_resume_score_renormalizes_when_one_resume_subscore_is_unavailable(ats, semantic, expected):
    result = calculate_unified_score(ats_score=ats, semantic_similarity_score=semantic, video_analysis_score=None)
    assert result["resume_score"] == expected
    assert result["effective_weights"]["resume_score"] == 1
    assert result["effective_weights"]["video_analysis_score"] == 0
    assert result["analysis_status"] == "partial"
    available_key = "ats_score" if ats is not None else "semantic_similarity_score"
    assert result["components"]["resume_score"]["subcomponents"][available_key]["effective_weight"] == 1


def test_video_only_and_unavailable_overall_scores_are_explicit():
    video_only = calculate_unified_score(ats_score=None, semantic_similarity_score=None, video_analysis_score=77)
    assert video_only["resume_score"] is None
    assert video_only["overall_score"] == 77
    assert video_only["effective_weights"] == {"resume_score": 0, "video_analysis_score": 1}
    assert video_only["analysis_status"] == "partial"
    unavailable = calculate_unified_score(ats_score=None, semantic_similarity_score=None, video_analysis_score=None)
    assert unavailable["overall_score"] is None
    assert unavailable["analysis_status"] == "unavailable"


def test_video_component_contributes_twenty_percent_without_other_final_components():
    result = calculate_unified_score(ats_score=100, semantic_similarity_score=100, video_analysis_score=0)
    assert result["resume_score"] == 100
    assert result["video_analysis_score"] == 0
    assert result["overall_score"] == 80
    assert result["components"]["video_analysis_score"]["contribution"] == 0
    assert result["components"]["resume_score"]["configured_weight"] == .8
    assert result["components"]["video_analysis_score"]["configured_weight"] == .2


def test_unified_score_rejects_invalid_component_values():
    with pytest.raises(ValueError, match="between 0 and 100"):
        calculate_unified_score(ats_score=101, semantic_similarity_score=50, video_analysis_score=None)


def test_unified_scoring_and_ranking_routes_are_registered_in_openapi():
    paths = app.openapi()["paths"]
    assert {"get", "post"} <= set(paths["/applications/{application_id}/unified-score"])
    assert "post" in paths["/applications/{application_id}/unified-score/recalculate"]
    assert "get" in paths["/jobs/{job_id}/candidate-ranking"]


def test_unified_fingerprint_changes_when_matching_video_or_resume_sources_change():
    base = unified_source_fingerprints(resume={"text": "resume"}, job={"description": "job"}, matching={"source_hash": "m1", "semantic_similarity_score": 60}, video_score={"id": 1, "source_fingerprint": "v1", "final_score": 70})
    assert unified_source_fingerprints(resume={"text": "resume 2"}, job={"description": "job"}, matching={"source_hash": "m1", "semantic_similarity_score": 60}, video_score={"id": 1, "source_fingerprint": "v1", "final_score": 70})["source_fingerprint"] != base["source_fingerprint"]
    assert unified_source_fingerprints(resume={"text": "resume"}, job={"description": "job"}, matching={"source_hash": "m2", "semantic_similarity_score": 60}, video_score={"id": 1, "source_fingerprint": "v1", "final_score": 70})["source_fingerprint"] != base["source_fingerprint"]
    assert unified_source_fingerprints(resume={"text": "resume"}, job={"description": "job"}, matching={"source_hash": "m1", "semantic_similarity_score": 60}, video_score={"id": 2, "source_fingerprint": "v2", "final_score": 70})["source_fingerprint"] != base["source_fingerprint"]
    assert unified_source_fingerprints(resume={"text": "resume"}, job={"description": "job"}, matching={"source_hash": "m1", "semantic_similarity_score": 60, "is_stale": True}, video_score={"id": 1, "source_fingerprint": "v1", "final_score": 70})["source_fingerprint"] != base["source_fingerprint"]


def _make_current_application(client, db_session, *, job_description=None):
    candidate = register_user(client, role="candidate")
    recruiter = register_user(client, role="recruiter")
    other_recruiter = register_user(client, role="recruiter")
    jd_text = job_description or "Required skills: Python and SQL. Preferred: FastAPI. Responsibilities: Build data pipelines and deploy services."
    job_analysis = analyze_job_description(jd_text, "Data Engineer").model_dump(mode="json")
    job = Job(recruiter_id=recruiter["id"], title="Data Engineer", description=jd_text, structured_analysis=job_analysis)
    db_session.add(job)
    db_session.flush()
    resume_text = "Professional Summary\nPython data engineer\nTechnical Skills\nPython, SQL, FastAPI\nProjects\nETL data pipeline"
    resume_analysis = analyze_resume_intelligence(resume_text).model_dump(mode="json")
    resume = Resume(candidate_id=candidate["id"], filename="synthetic.pdf", file_path="synthetic/resume.pdf", extracted_text=resume_text, structured_analysis=resume_analysis)
    db_session.add(resume)
    db_session.flush()
    application = Application(job_id=job.id, candidate_id=candidate["id"])
    db_session.add(application)
    db_session.flush()
    matching = MatchingResult(
        application_id=application.id, candidate_id=candidate["id"], job_id=job.id,
        semantic_similarity_score=75, mandatory_skill_coverage=100, preferred_skill_coverage=100,
        matched_mandatory_skills=[], missing_mandatory_skills=[], matched_preferred_skills=[],
        missing_preferred_skills=[], other_matching_skills=[], unclassified_skills=[],
        matching_evidence=[{"skill_name": "Python", "resume_evidence": [{"text": "Python data engineer"}]}],
        warnings=[], analysis_status="completed", model_identifier="all-MiniLM-L6-v2",
        source_hash=source_fingerprint(resume_analysis, job_analysis, resume_text, job.title, jd_text),
        version_metadata=matching_artifact_versions(resume_analysis, job_analysis, resume_text, job.title, jd_text),
        analyzed_at=datetime.now(timezone.utc),
    )
    db_session.add(matching)
    db_session.commit()
    return candidate, recruiter, other_recruiter, application, job, resume, matching


def test_unified_score_api_auth_history_staleness_and_recruiter_ranking(client, db_session):
    candidate, recruiter, other_recruiter, application, job, resume, matching = _make_current_application(client, db_session)
    candidate_headers = {"Authorization": f"Bearer {login_user(client, candidate['email'])}"}
    recruiter_headers = {"Authorization": f"Bearer {login_user(client, recruiter['email'])}"}
    other_headers = {"Authorization": f"Bearer {login_user(client, other_recruiter['email'])}"}
    path = f"/applications/{application.id}/unified-score"

    assert client.post(path, headers=candidate_headers).status_code == 403
    assert client.get(path, headers=candidate_headers).status_code == 403
    assert client.post(path, headers=other_headers).status_code == 404
    assert client.get(f"/jobs/{job.id}/candidate-ranking", headers=other_headers).status_code == 404

    created = client.post(path, headers=recruiter_headers)
    assert created.status_code == 200, created.text
    body = created.json()
    assert body["analysis_status"] == "partial"  # Video score not generated.
    assert body["video_analysis_score"] is None
    assert body["overall_score"] == pytest.approx(body["resume_score"])
    assert set(body["components"]) == {"resume_score", "video_analysis_score"}
    assert body["components"]["resume_score"]["subcomponents"]["semantic_similarity_score"]["score"] == 75
    saved = client.get(path, headers=recruiter_headers)
    assert saved.status_code == 200 and saved.json()["is_stale"] is False
    repeated = client.post(path, headers=recruiter_headers)
    assert repeated.status_code == 200 and repeated.json()["id"] == body["id"]
    assert db_session.query(UnifiedCandidateEvaluation).filter_by(application_id=application.id).count() == 1

    ranking = client.get(f"/jobs/{job.id}/candidate-ranking", headers=recruiter_headers)
    assert ranking.status_code == 200, ranking.text
    assert ranking.json()[0]["application_id"] == application.id
    assert ranking.json()[0]["rank"] == 1
    assert ranking.json()[0]["analysis_status"] == "partial"

    evaluation_record = db_session.query(UnifiedCandidateEvaluation).filter_by(
        application_id=application.id
    ).one()
    evaluation_record.analysis_status = "unavailable"
    db_session.commit()
    unavailable_ranking = client.get(f"/jobs/{job.id}/candidate-ranking", headers=recruiter_headers)
    unavailable_row = next(row for row in unavailable_ranking.json() if row["application_id"] == application.id)
    assert unavailable_row["overall_score"] == body["overall_score"]
    assert unavailable_row["rank"] is None
    evaluation_record.analysis_status = "partial"
    db_session.commit()

    unscored_candidate = register_user(client, role="candidate")
    db_session.add(Application(job_id=job.id, candidate_id=unscored_candidate["id"]))
    db_session.commit()
    ranking = client.get(f"/jobs/{job.id}/candidate-ranking", headers=recruiter_headers)
    unscored_row = next(row for row in ranking.json() if row["analysis_status"] == "not_scored")
    assert unscored_row["rank"] is None
    assert unscored_row["overall_score"] is None

    # A changed matching result makes the prior unified result stale. Recalculation appends history.
    matching.semantic_similarity_score = 85
    db_session.commit()
    assert client.get(path, headers=recruiter_headers).json()["is_stale"] is True
    stale_ranking = client.get(f"/jobs/{job.id}/candidate-ranking", headers=recruiter_headers)
    stale_row = next(row for row in stale_ranking.json() if row["application_id"] == application.id)
    assert stale_row["is_stale"] is True
    assert stale_row["rank"] is None
    recalculated = client.post(path + "/recalculate", headers=recruiter_headers)
    assert recalculated.status_code == 200, recalculated.text
    assert recalculated.json()["id"] != body["id"]
    assert db_session.query(UnifiedCandidateEvaluation).filter_by(application_id=application.id).count() == 2
    assert db_session.query(UnifiedCandidateEvaluation).filter_by(id=body["id"]).one().source_fingerprint == body["source_fingerprint"]
    refreshed_ranking = client.get(f"/jobs/{job.id}/candidate-ranking", headers=recruiter_headers)
    refreshed_row = next(row for row in refreshed_ranking.json() if row["application_id"] == application.id)
    assert refreshed_row["is_stale"] is False
    assert refreshed_row["rank"] == 1


def test_unified_score_api_returns_stale_for_changed_resume_analysis(client, db_session):
    _, recruiter, _, application, _, resume, _ = _make_current_application(client, db_session)
    headers = {"Authorization": f"Bearer {login_user(client, recruiter['email'])}"}
    path = f"/applications/{application.id}/unified-score"
    generated = client.post(path, headers=headers)
    assert generated.status_code == 200, generated.text
    resume.structured_analysis["professional_summary"] = {"text": "Changed summary"}
    db_session.commit()
    assert client.get(path, headers=headers).json()["is_stale"] is True
