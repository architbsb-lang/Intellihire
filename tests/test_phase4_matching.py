from types import SimpleNamespace

import numpy as np
import pytest

from backend.app import embedding_engine
from backend.app import main as api_main
from backend.app import matching_service
from backend.app.embedding_engine import EmbeddingError, build_job_embedding_segments, build_resume_embedding_segments, cosine_similarity_score, generate_embedding
from backend.app.models import Application, Job, MatchingResult, Resume, User
from backend.app.analysis_versions import (
    RESUME_ANALYZER_VERSION,
    jd_analysis_source_fingerprint,
    resume_analysis_source_fingerprint,
)
from backend.app.schemas import EvidenceItem, JobDescriptionIntelligence, JobSkillRequirement, ResumeIntelligence, SkillEvidence
from backend.app.skill_matcher import match_skills
from conftest import login_user, register_user


def test_resume_embedding_segments_use_relevant_content_and_omit_contact():
    resume = ResumeIntelligence(
        contact={"email": "candidate@example.test", "phone": "+1 555 111 2222"},
        professional_summary=EvidenceItem(text="Python engineer building NLP systems"),
        technical_skills={"Programming Languages": [SkillEvidence(name="Python", category="Programming Languages", text="Python", classification="explicit")]},
        education=[{"degree": "BTech", "institution": "Private University"}],
    )
    segments = build_resume_embedding_segments(resume)
    text = " ".join(segments)
    assert "Python" in text and "NLP" in text and "BTech" in text
    assert "candidate@example.test" not in text and "Private University" not in text


def test_job_embedding_segments_avoid_repeating_structured_text():
    jd = JobDescriptionIntelligence(summary="Build reliable Python systems", required_skills=[{"name": "Python", "category": "Programming Languages", "text": "Python required", "requirement_type": "required"}])
    segments = build_job_embedding_segments("Engineer", "Build reliable Python systems. Python required.", jd)
    assert len(segments) == 2


def test_empty_embedding_does_not_load_model():
    vector, warnings = generate_embedding([])
    assert vector is None and warnings


def test_embedding_generation_uses_model_registry(monkeypatch):
    class FakeModel:
        def encode(self, texts, **kwargs):
            return np.tile(np.eye(1, 384, 0), (len(texts), 1))
    monkeypatch.setattr(embedding_engine, "get_sentence_transformer", lambda: FakeModel())
    vector, warnings = generate_embedding(["Relevant resume text", "Skills: Python"])
    assert len(vector) == 384 and not warnings
    assert vector[0] == pytest.approx(1.0)


def test_cosine_similarity_validates_and_bounds_scores():
    a = np.zeros(384); a[0] = 1
    b = np.zeros(384); b[0] = 1
    assert cosine_similarity_score(a, b)[0] == 100
    assert cosine_similarity_score(a, -a)[0] == 0
    assert cosine_similarity_score(np.zeros(384), b)[0] == 0
    with pytest.raises(EmbeddingError):
        cosine_similarity_score([1, 2], [1, 2])
    with pytest.raises(EmbeddingError):
        cosine_similarity_score([float("nan")] * 384, [1] * 384)


def _skill(name, classification="explicit", category="Programming Languages"):
    return SkillEvidence(name=name, category=category, text=f"Used {name} in project", source_section="technical_skills", classification=classification)


def _req(name, kind):
    return JobSkillRequirement(name=name, category="Programming Languages", text=f"{name} is {kind}", requirement_type=kind, classification="explicit")


def test_skill_matching_aliases_dedupes_and_calculates_coverage():
    resume = ResumeIntelligence(technical_skills={"Programming Languages": [_skill("sklearn", category="Frameworks and Libraries"), _skill("scikit-learn", category="Frameworks and Libraries")]})
    job = JobDescriptionIntelligence(required_skills=[_req("scikit-learn", "required"), _req("Python", "required")], preferred_skills=[_req("sklearn", "preferred")])
    result = match_skills(resume, job)
    assert result["mandatory_skill_coverage"] == 50
    # A canonical skill listed as mandatory takes precedence over a duplicate preferred listing.
    assert result["preferred_skill_coverage"] == 0
    assert any("No confidently classified preferred" in warning for warning in result["warnings"])
    assert len(result["matched_mandatory_skills"]) == 1
    assert result["missing_mandatory_skills"][0].skill_name == "Python"
    assert result["matched_mandatory_skills"][0].resume_evidence


def test_skill_matching_ambiguous_and_no_requirements_warns():
    resume = ResumeIntelligence(technical_skills={"Programming Languages": [_skill("Python", "mentioned")]})
    job = JobDescriptionIntelligence(mentioned_skills=[_req("Python", "mentioned")])
    result = match_skills(resume, job)
    assert result["mandatory_skill_coverage"] == 0
    assert result["preferred_skill_coverage"] == 0
    assert len(result["unclassified_skills"]) == 2
    assert result["warnings"]


def test_matching_result_database_unique_and_updateable(db_session):
    recruiter = User(name="Recruiter", email="phase4-r@example.test", role="recruiter", password_hash="x")
    candidate = User(name="Candidate", email="phase4-c@example.test", role="candidate", password_hash="x")
    db_session.add_all([recruiter, candidate]); db_session.flush()
    job = Job(recruiter_id=recruiter.id, title="Engineer", description="Python")
    db_session.add(job); db_session.flush()
    application = Application(job_id=job.id, candidate_id=candidate.id)
    db_session.add(application); db_session.flush()
    row = MatchingResult(application_id=application.id, candidate_id=candidate.id, job_id=job.id, semantic_similarity_score=50, mandatory_skill_coverage=0, preferred_skill_coverage=0, matched_mandatory_skills=[], missing_mandatory_skills=[], matched_preferred_skills=[], missing_preferred_skills=[], other_matching_skills=[], unclassified_skills=[], matching_evidence=[], warnings=[], analysis_status="completed", model_identifier="all-MiniLM-L6-v2", source_hash="a" * 64)
    db_session.add(row); db_session.commit()
    assert db_session.query(MatchingResult).filter_by(application_id=application.id).one().source_hash == "a" * 64
    row.source_hash = "b" * 64; db_session.commit()
    assert db_session.query(MatchingResult).filter_by(application_id=application.id).one().source_hash == "b" * 64


def test_matching_api_scopes_users_and_reuses_saved_result(client, db_session, monkeypatch):
    recruiter_a = register_user(client, role="recruiter")
    recruiter_b = register_user(client, role="recruiter")
    candidate_a = register_user(client)
    candidate_b = register_user(client)
    job = Job(recruiter_id=recruiter_a["id"], title="Data engineer", description="Python required")
    db_session.add(job); db_session.flush()
    application = Application(job_id=job.id, candidate_id=candidate_a["id"])
    db_session.add(application); db_session.flush()
    resume_text = "Python engineer"
    resume_analysis = {"technical_skills": {}, "analysis_versions": {"resume_analyzer": RESUME_ANALYZER_VERSION, "skill_catalog": "1.2"}, "analysis_source_fingerprint": resume_analysis_source_fingerprint(resume_text)}
    job_analysis = {"required_skills": [], "preferred_skills": [], "mentioned_skills": [], "analysis_versions": {"jd_analyzer": "1.2", "skill_catalog": "1.2"}, "analysis_source_fingerprint": jd_analysis_source_fingerprint(job.title, job.description)}
    db_session.add(Resume(candidate_id=candidate_a["id"], filename="resume.pdf", file_path="synthetic/resume.pdf", extracted_text=resume_text, structured_analysis=resume_analysis))
    job.structured_analysis = job_analysis
    db_session.commit()
    calls = []

    def fake_analyze(**kwargs):
        calls.append(kwargs)
        return {
            "application_id": kwargs["application_id"], "candidate_id": kwargs["candidate_id"], "job_id": kwargs["job_id"],
            "semantic_similarity_score": 75.0, "mandatory_skill_coverage": 0.0, "preferred_skill_coverage": 0.0,
            "matched_mandatory_skills": [], "missing_mandatory_skills": [], "matched_preferred_skills": [], "missing_preferred_skills": [],
            "other_matching_skills": [], "unclassified_skills": [], "matching_evidence": [], "warnings": [],
            "analysis_status": "completed", "model_identifier": "all-MiniLM-L6-v2",
            "source_hash": api_main.source_fingerprint(kwargs["resume"], kwargs["job"], kwargs["raw_resume_text"], kwargs["title"], kwargs["description"]),
            "analyzed_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc),
        }

    monkeypatch.setattr(api_main, "analyze_match", fake_analyze)
    candidate_token = login_user(client, candidate_a["email"])
    recruiter_token = login_user(client, recruiter_a["email"])
    other_candidate_token = login_user(client, candidate_b["email"])
    other_recruiter_token = login_user(client, recruiter_b["email"])
    path = f"/applications/{application.id}/match"
    assert client.get(path, headers={"Authorization": f"Bearer {other_candidate_token}"}).status_code == 404
    assert client.post(path, headers={"Authorization": f"Bearer {other_recruiter_token}"}).status_code == 404
    assert client.get("/applications/999999/match", headers={"Authorization": f"Bearer {candidate_token}"}).status_code == 404
    generated = client.post(path, headers={"Authorization": f"Bearer {recruiter_token}"})
    assert generated.status_code == 200, generated.text
    assert generated.json()["semantic_similarity_score"] == 75
    fetched = client.get(path, headers={"Authorization": f"Bearer {candidate_token}"})
    assert fetched.status_code == 200 and fetched.json()["is_stale"] is False
    assert len(calls) == 1


def test_matching_generation_reports_missing_resume(client, db_session):
    recruiter = register_user(client, role="recruiter")
    candidate = register_user(client)
    job = Job(recruiter_id=recruiter["id"], title="Engineer", description="Python and data engineering responsibilities")
    db_session.add(job); db_session.flush()
    application = Application(job_id=job.id, candidate_id=candidate["id"])
    db_session.add(application); db_session.commit()
    token = login_user(client, recruiter["email"])
    response = client.post(f"/applications/{application.id}/match", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 404
    assert response.json()["detail"] == "No resume uploaded for this candidate."


def test_matching_generation_lazily_persists_phase3_analysis(client, db_session, monkeypatch):
    recruiter = register_user(client, role="recruiter")
    candidate = register_user(client)
    job = Job(recruiter_id=recruiter["id"], title="Engineer", description="Required skills: Python, SQL. Responsibilities: build data services and APIs.")
    db_session.add(job); db_session.flush()
    application = Application(job_id=job.id, candidate_id=candidate["id"])
    db_session.add(application); db_session.flush()
    resume = Resume(candidate_id=candidate["id"], filename="synthetic.pdf", file_path="/missing/is-irrelevant-to-extracted-text.pdf", extracted_text="Professional Summary\nPython engineer\nTechnical Skills\nPython, SQL\nProjects\nBuilt a data service", structured_analysis=None)
    db_session.add(resume); db_session.commit()

    def fake_analyze(**kwargs):
        return {
            "application_id": kwargs["application_id"], "candidate_id": kwargs["candidate_id"], "job_id": kwargs["job_id"],
            "semantic_similarity_score": 70.0, "mandatory_skill_coverage": 100.0, "preferred_skill_coverage": 0.0,
            "matched_mandatory_skills": [], "missing_mandatory_skills": [], "matched_preferred_skills": [], "missing_preferred_skills": [],
            "other_matching_skills": [], "unclassified_skills": [], "matching_evidence": [], "warnings": [], "analysis_status": "completed",
            "model_identifier": "all-MiniLM-L6-v2", "source_hash": api_main.source_fingerprint(kwargs["resume"], kwargs["job"], kwargs["raw_resume_text"], kwargs["title"], kwargs["description"]),
            "analyzed_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc),
        }

    monkeypatch.setattr(api_main, "analyze_match", fake_analyze)
    token = login_user(client, recruiter["email"])
    response = client.post(f"/applications/{application.id}/match", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200, response.text
    db_session.refresh(resume); db_session.refresh(job)
    assert resume.structured_analysis and job.structured_analysis
    assert db_session.query(MatchingResult).filter_by(application_id=application.id).one()


def test_matching_and_scoring_endpoints_serialize_numeric_skill_coverages(client, db_session, monkeypatch):
    recruiter = register_user(client, role="recruiter")
    candidate = register_user(client)
    job = Job(recruiter_id=recruiter["id"], title="Python Engineer", description="Build Python services and data APIs for production systems")
    job.structured_analysis = {
        "job_title": "Python Engineer", "summary": "Build Python services and data APIs for production systems",
        "required_skills": [{"name": "Python", "category": "Programming Languages", "classification": "explicit", "requirement_type": "required", "text": "Python required"}],
        "preferred_skills": [], "mentioned_skills": [], "responsibilities": [{"text": "Build data APIs and production services"}],
        "domain_knowledge": [], "education_requirements": [], "certifications": [], "extraction_warnings": [],
        "analysis_versions": {"jd_analyzer": "1.2", "skill_catalog": "1.2"},
        "analysis_source_fingerprint": jd_analysis_source_fingerprint(job.title, job.description),
    }
    db_session.add(job); db_session.flush()
    application = Application(job_id=job.id, candidate_id=candidate["id"])
    db_session.add(application); db_session.flush()
    resume_text = "Python engineer building APIs and services"
    resume_analysis = {
            "professional_summary": {"text": "Python engineer building data APIs and services"},
            "technical_skills": {"Programming Languages": [{"name": "Python", "category": "Programming Languages", "classification": "explicit", "text": "Python used in production"}]},
            "work_experience": [{"job_title": "Python Engineer", "experience_type": "employment", "responsibilities": [{"text": "Built Python data APIs and production services"}], "technologies": []}],
            "projects": [], "education": [], "certifications": [], "extraction_warnings": [],
            "analysis_versions": {"resume_analyzer": RESUME_ANALYZER_VERSION, "skill_catalog": "1.2"},
            "analysis_source_fingerprint": resume_analysis_source_fingerprint(resume_text),
        }
    db_session.add(Resume(
        candidate_id=candidate["id"], filename="synthetic.pdf", file_path="/synthetic/resume.pdf",
        extracted_text=resume_text, structured_analysis=resume_analysis,
    ))
    db_session.commit()
    monkeypatch.setattr(matching_service, "generate_embedding", lambda segments: ([1.0] + [0.0] * 383, []))
    monkeypatch.setattr(matching_service, "cosine_similarity_score", lambda left, right: (81.25, []))
    token = login_user(client, recruiter["email"])
    headers = {"Authorization": f"Bearer {token}"}
    match_path = f"/applications/{application.id}/match"
    score_path = f"/applications/{application.id}/score"

    generated_match = client.post(match_path, headers=headers)
    assert generated_match.status_code == 200, generated_match.text
    assert generated_match.json()["mandatory_skill_coverage"] == 100
    assert generated_match.json()["preferred_skill_coverage"] == 0
    assert client.get(match_path, headers=headers).status_code == 200

    generated_score = client.post(score_path, headers=headers)
    assert generated_score.status_code == 200, generated_score.text
    assert generated_score.json()["overall_score"] is not None
    assert generated_score.json()["components"]["mandatory_skill_coverage"] == 100
    assert client.get(score_path, headers=headers).status_code == 200
