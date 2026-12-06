from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from backend.app import analysis_versions, main as api_main
from backend.app.analysis_versions import matching_version_metadata, scoring_version_metadata
from backend.app.candidate_scoring import score_fingerprint
from backend.app.jd_intelligence import analyze_job_description
from backend.app.matching_service import matching_artifact_versions, source_fingerprint
from backend.app.models import Application, CandidateScore, Job, MatchingResult, Resume
from backend.app.resume_analyzer import analyze_resume_intelligence
from backend.app.scoring_config import DEFAULT_ATS_WEIGHTS, DEFAULT_OVERALL_WEIGHTS, ScoringConfiguration
from conftest import login_user, register_user


def _current_sources():
    resume_text = "Professional Summary\nPython engineer\nTechnical Skills\nPython, SQL\nProjects\nBuilt a Python data service"
    resume = analyze_resume_intelligence(resume_text).model_dump(mode="json")
    job_text = "Required Skills:\nPython and SQL\nPreferred Skills:\nDocker"
    job = analyze_job_description(job_text, "Data Engineer").model_dump(mode="json")
    return resume_text, resume, job_text, job


def _matching_record(*, matched_required=None, missing_required=None, matched_preferred=None, missing_preferred=None):
    return MatchingResult(
        application_id=1,
        candidate_id=2,
        job_id=3,
        semantic_similarity_score=80,
        mandatory_skill_coverage=0 if not matched_required else 100 * len(matched_required) / (len(matched_required) + len(missing_required or [])),
        preferred_skill_coverage=0 if not matched_preferred else 100 * len(matched_preferred) / (len(matched_preferred) + len(missing_preferred or [])),
        matched_mandatory_skills=matched_required or [],
        missing_mandatory_skills=missing_required or [],
        matched_preferred_skills=matched_preferred or [],
        missing_preferred_skills=missing_preferred or [],
        other_matching_skills=[],
        unclassified_skills=[],
        matching_evidence=[],
        warnings=[],
        analysis_status="completed",
        model_identifier="all-MiniLM-L6-v2",
        source_hash="f" * 64,
        version_metadata={},
        analyzed_at=datetime.now(timezone.utc),
    )


def test_analyzers_persist_versions_and_source_fingerprints():
    resume_text, resume, job_text, job = _current_sources()
    assert resume["analysis_versions"]["resume_analyzer"] == analysis_versions.RESUME_ANALYZER_VERSION
    assert resume["analysis_source_fingerprint"]
    assert job["analysis_versions"]["jd_analyzer"] == analysis_versions.JD_ANALYZER_VERSION
    assert job["analysis_source_fingerprint"]
    assert job["required_skills"] and job["preferred_skills"]
    assert resume["analysis_source_fingerprint"] != analyze_resume_intelligence(resume_text + "\nAdditional text").analysis_source_fingerprint
    assert job["analysis_source_fingerprint"] != analyze_job_description(job_text + " Updated", "Data Engineer").analysis_source_fingerprint


@pytest.mark.parametrize("version_name", ["JD_ANALYZER_VERSION", "SKILL_CATALOG_VERSION", "SKILL_MATCHING_VERSION", "SEMANTIC_MATCHING_VERSION", "MATCHING_ALGORITHM_VERSION"])
def test_matching_fingerprint_changes_when_a_relevant_algorithm_version_changes(monkeypatch, version_name):
    resume_text, resume, job_text, job = _current_sources()
    before = source_fingerprint(resume, job, resume_text, "Data Engineer", job_text)
    monkeypatch.setattr(analysis_versions, version_name, "next-version")
    after = source_fingerprint(resume, job, resume_text, "Data Engineer", job_text)
    assert before != after


def test_scoring_fingerprint_changes_when_matching_fingerprint_changes():
    resume_text, resume, job_text, job = _current_sources()
    config = ScoringConfiguration("1.2", dict(DEFAULT_OVERALL_WEIGHTS), dict(DEFAULT_ATS_WEIGHTS))
    matching = {"source_hash": "a" * 64, "version_metadata": matching_artifact_versions(resume, job, resume_text, "Data Engineer", job_text)}
    before = score_fingerprint(resume, job, resume_text, matching, config, "Data Engineer", job_text)
    changed = {**matching, "source_hash": "b" * 64}
    assert before != score_fingerprint(resume, job, resume_text, changed, config, "Data Engineer", job_text)
    assert scoring_version_metadata(resume, job)["algorithms"]["candidate_scoring"] == "1.2"


@pytest.mark.parametrize(
    "matched_required,missing_required,matched_preferred,missing_preferred,expected_required,expected_preferred",
    [
        ([], [], [], [], None, None),
        ([], ["Python"], [], [], 0.0, None),
        (["Python"], ["SQL"], [], [], 50.0, None),
        (["Python", "SQL"], [], ["Docker"], [], 100.0, 100.0),
    ],
)
def test_matching_response_distinguishes_requirement_availability_and_coverage(
    matched_required, missing_required, matched_preferred, missing_preferred, expected_required, expected_preferred
):
    def details(names, kind, matched):
        return [{"skill_name": name, "requirement_type": kind, "matched": matched, "candidate_has_evidence": matched} for name in names]

    response = api_main._matching_response(
        _matching_record(
            matched_required=details(matched_required, "required", True),
            missing_required=details(missing_required, "required", False),
            matched_preferred=details(matched_preferred, "preferred", True),
            missing_preferred=details(missing_preferred, "preferred", False),
        ),
        is_stale=False,
    )
    assert response.mandatory_coverage_available is (expected_required is not None)
    assert response.preferred_coverage_available is (expected_preferred is not None)
    assert response.mandatory_coverage == expected_required
    assert response.preferred_coverage == expected_preferred


def test_explicit_job_reanalysis_is_authorized_and_preserves_saved_results(client, db_session):
    owner = register_user(client, role="recruiter")
    other_recruiter = register_user(client, role="recruiter")
    candidate = register_user(client)
    job_description = "Required Skills:\nPython and SQL\nPreferred Skills:\nDocker"
    old_job_analysis = analyze_job_description(job_description, "Data Engineer").model_dump(mode="json")
    old_job_analysis.pop("analysis_versions")
    old_job_analysis.pop("analysis_source_fingerprint")
    job = Job(recruiter_id=owner["id"], title="Data Engineer", description=job_description, structured_analysis=old_job_analysis)
    db_session.add(job)
    db_session.flush()
    application = Application(job_id=job.id, candidate_id=candidate["id"])
    db_session.add(application)
    resume_text, resume_analysis, _, _ = _current_sources()
    resume = Resume(candidate_id=candidate["id"], filename="synthetic.pdf", file_path="/synthetic/resume.pdf", extracted_text=resume_text, structured_analysis=resume_analysis)
    db_session.add(resume)
    db_session.flush()
    old_hash = "e" * 64
    match = _matching_record()
    match.application_id, match.candidate_id, match.job_id = application.id, candidate["id"], job.id
    match.source_hash = old_hash
    db_session.add(match)
    score = CandidateScore(
        application_id=application.id,
        candidate_id=candidate["id"],
        job_id=job.id,
        analysis_status="partial",
        scoring_version="1.1",
        source_fingerprint="d" * 64,
    )
    db_session.add(score)
    db_session.commit()
    saved_score_id = score.id

    owner_headers = {"Authorization": f"Bearer {login_user(client, owner['email'])}"}
    other_headers = {"Authorization": f"Bearer {login_user(client, other_recruiter['email'])}"}
    candidate_headers = {"Authorization": f"Bearer {login_user(client, candidate['email'])}"}
    path = f"/jobs/{job.id}/analysis"
    before = client.get(path, headers=owner_headers)
    assert before.status_code == 200 and before.json()["is_stale"] is True
    repeated_before = client.get(path, headers=owner_headers)
    assert repeated_before.status_code == 200
    assert repeated_before.json() == before.json()
    db_session.refresh(job)
    assert job.structured_analysis == old_job_analysis
    assert client.post(path + "/reanalyze", headers=other_headers).status_code == 404
    assert client.post(path + "/reanalyze", headers=candidate_headers).status_code == 403

    reanalyzed = client.post(path + "/reanalyze", headers=owner_headers)
    assert reanalyzed.status_code == 200, reanalyzed.text
    body = reanalyzed.json()
    assert body["is_stale"] is False
    assert body["analysis_versions"]["jd_analyzer"] == analysis_versions.JD_ANALYZER_VERSION
    assert {item["name"] for item in body["required_skills"]} >= {"Python", "SQL"}
    assert {item["name"] for item in body["preferred_skills"]} >= {"Docker"}

    db_session.refresh(match)
    db_session.refresh(score)
    assert match.source_hash == old_hash
    assert score.id == saved_score_id
    assert client.get(f"/applications/{application.id}/match", headers=owner_headers).json()["is_stale"] is True
    assert client.get(f"/applications/{application.id}/score", headers=owner_headers).json()["is_stale"] is True


def test_missing_job_analysis_get_is_read_only_idempotent_and_job_scoped(client, db_session):
    owner = register_user(client, role="recruiter")
    other_recruiter = register_user(client, role="recruiter")
    job = Job(
        recruiter_id=owner["id"],
        title="Synthetic role",
        description="Required skills: Python and SQL.",
        structured_analysis=None,
    )
    db_session.add(job)
    db_session.commit()
    path = f"/jobs/{job.id}/analysis"
    owner_headers = {"Authorization": f"Bearer {login_user(client, owner['email'])}"}
    other_headers = {"Authorization": f"Bearer {login_user(client, other_recruiter['email'])}"}

    first = client.get(path, headers=owner_headers)
    second = client.get(path, headers=owner_headers)
    assert first.status_code == second.status_code == 404
    assert first.json()["detail"] == second.json()["detail"]
    assert "Reanalyse Job Description" in first.json()["detail"]
    assert client.get(path, headers=other_headers).status_code == 404
    assert client.get(path).status_code == 401

    db_session.expire(job)
    db_session.refresh(job)
    assert job.structured_analysis is None


def test_resume_reanalysis_is_candidate_owned(client, db_session):
    candidate = register_user(client)
    other_candidate = register_user(client)
    resume_text = "Technical Skills\nPython\nProjects\nBuilt a Python service"
    old_analysis = {"technical_skills": {}}
    resume = Resume(candidate_id=candidate["id"], filename="synthetic.pdf", file_path="/synthetic/r.pdf", extracted_text=resume_text, structured_analysis=old_analysis)
    db_session.add(resume)
    db_session.commit()
    owner_headers = {"Authorization": f"Bearer {login_user(client, candidate['email'])}"}
    other_headers = {"Authorization": f"Bearer {login_user(client, other_candidate['email'])}"}
    response = client.post(f"/resumes/{candidate['id']}/analysis/reanalyze", headers=owner_headers)
    assert response.status_code == 200, response.text
    assert response.json()["analysis_versions"]["resume_analyzer"] == analysis_versions.RESUME_ANALYZER_VERSION
    assert client.post(f"/resumes/{candidate['id']}/analysis/reanalyze", headers=other_headers).status_code == 404
