from datetime import datetime, timezone

import pytest

from backend.app import main as api_main
from backend.app.candidate_scoring import (
    InvalidScore,
    analyze_candidate_score,
    calculate_evidence_ats_score,
    calculate_overall_score,
    evaluate_experience_relevance,
    score_fingerprint,
)
from backend.app.models import Application, CandidateScore, Job, MatchingResult, Resume
from backend.app.analysis_versions import (
    RESUME_ANALYZER_VERSION,
    jd_analysis_source_fingerprint,
    resume_analysis_source_fingerprint,
)
from backend.app.matching_service import matching_artifact_versions, source_fingerprint
from backend.app.scoring_config import DEFAULT_OVERALL_WEIGHTS, ScoringConfiguration, get_scoring_configuration
from conftest import login_user, register_user


def _resume():
    return {
        "professional_summary": {"text": "Python engineer building data systems and machine learning applications"},
        "technical_skills": {"Programming Languages": [{"name": "Python", "category": "Programming Languages", "classification": "explicit", "text": "Python"}, {"name": "SQL", "category": "Programming Languages", "classification": "explicit", "text": "SQL"}]},
        "work_experience": [{"job_title": "Data Engineer", "company": "Example", "experience_type": "employment", "start_date": "Jan 2021", "end_date": "Dec 2022", "duration_months": 23, "duration_evidence": "Explicit date range: Jan 2021 – Dec 2022", "responsibilities": [{"text": "Built Python data pipelines and SQL models"}], "technologies": [{"name": "Python", "text": "Python", "classification": "inferred"}]}],
        "projects": [{"title": "ML Forecasting Project", "description": "Built machine learning forecasts in Python", "technologies": [{"name": "Python", "text": "Python"}], "evidence": [{"text": "Built a forecast project"}]}],
        "education": [{"degree": "BTech Computer Science", "specialization": "Data Science"}],
        "certifications": [], "extraction_warnings": [],
    }


def _job():
    return {
        "job_title": "Python Data Engineer", "summary": "Build data pipelines using Python and SQL for machine learning products.",
        "required_skills": [
            {"name": "Python", "category": "Programming Languages", "text": "Python required", "requirement_type": "required", "classification": "explicit"},
            {"name": "SQL", "category": "Programming Languages", "text": "SQL required", "requirement_type": "required", "classification": "explicit"},
        ],
        "preferred_skills": [{"name": "Docker", "category": "Cloud and DevOps", "text": "Docker preferred", "requirement_type": "preferred", "classification": "explicit"}],
        "mentioned_skills": [], "responsibilities": [{"text": "Develop data pipelines and machine learning solutions"}],
        "domain_knowledge": [], "education_requirements": [{"text": "Bachelor degree in computer science"}],
        "certifications": [], "minimum_experience": {"minimum_years": 2, "evidence": {"text": "At least 2 years of experience"}}, "extraction_warnings": [],
    }


def _matching():
    return {
        "source_hash": "m" * 64, "analysis_status": "completed", "semantic_similarity_score": 90.0,
        "mandatory_skill_coverage": 100.0, "preferred_skill_coverage": 0.0,
        "matched_mandatory_skills": [{"skill_name": "Python", "resume_evidence": [{"text": "Python pipelines"}]}, {"skill_name": "SQL", "resume_evidence": [{"text": "SQL models"}]}],
        "missing_mandatory_skills": [], "matched_preferred_skills": [], "missing_preferred_skills": [{"skill_name": "Docker", "job_evidence": [{"text": "Docker preferred"}]}],
        "matching_evidence": [], "warnings": [],
    }


def test_ats_score_uses_unique_keywords_evidence_and_bounds_components():
    resume, job = _resume(), _job()
    result = calculate_evidence_ats_score(resume, job)
    assert result["score"] is not None and 0 <= result["score"] <= 100
    assert result["components"]["mandatory_skill_evidence"] == 100
    assert result["components"]["education_certification"] is not None
    assert result["breakdown"]["mandatory_skill_evidence"]["evidence"]
    # Repeating an already present keyword cannot increase a unique-token coverage score.
    repeated = _resume()
    repeated["professional_summary"]["text"] += " Python Python Python Python"
    assert calculate_evidence_ats_score(repeated, job)["components"]["relevant_keywords"] == result["components"]["relevant_keywords"]


def test_ats_empty_resume_and_unrequired_education_are_unavailable():
    empty = calculate_evidence_ats_score({}, {"job_title": "Engineer", "summary": "Build APIs and maintain services."})
    assert empty["score"] is None
    assert empty["components"]["education_certification"] is None
    assert empty["warnings"]


def test_ats_no_education_requirement_is_omitted_and_keywords_do_not_use_contact():
    resume = _resume()
    resume["contact"] = {"email": "python.sql@example.test", "phone": "555 123 4567"}
    job = {"job_title": "Python Data Engineer", "summary": "Build data pipelines using Python and SQL.", "required_skills": [], "preferred_skills": [], "responsibilities": [], "domain_knowledge": [], "education_requirements": [], "certifications": []}
    result = calculate_evidence_ats_score(resume, job)
    assert result["components"]["education_certification"] is None
    assert "education_certification" not in result["evidence"] or result["evidence"]["education_certification"] == []


def test_ats_skill_aliases_are_canonicalized_and_extraction_warnings_retained():
    resume = {"technical_skills": {"Frameworks and Libraries": [{"name": "sklearn", "category": "Frameworks and Libraries", "classification": "explicit", "text": "sklearn used in project"}]}, "projects": [{"title": "Model", "description": "Machine learning model with sklearn"}], "extraction_warnings": ["Some resume text could not be extracted."]}
    job = {"job_title": "ML Engineer", "summary": "Use scikit-learn to build models", "required_skills": [{"name": "scikit-learn", "category": "Frameworks and Libraries", "classification": "explicit", "requirement_type": "required", "text": "scikit-learn required"}], "preferred_skills": [], "mentioned_skills": [], "responsibilities": [], "domain_knowledge": [], "education_requirements": [], "certifications": []}
    result = calculate_evidence_ats_score(resume, job)
    assert result["components"]["mandatory_skill_evidence"] == 100
    assert any("could not be extracted" in warning for warning in result["warnings"])


def test_ats_keywords_are_catalog_backed_unique_and_traceable():
    resume = _resume()
    resume["technical_skills"]["Frameworks and Libraries"] = [
        {"name": "Pandas", "classification": "explicit", "text": "Pandas"},
        {"name": "sklearn", "classification": "explicit", "text": "Used sklearn for model training"},
    ]
    resume["projects"].append({"title": "Forecasting", "description": "Machine learning project built with Python, Pandas and scikit-learn"})
    job = dict(_job(), description="Python, SQL and machine learning are central to the role.")
    result = calculate_evidence_ats_score(resume, job)
    terms = result["breakdown"]["relevant_keywords"]["evidence"]
    assert {item["canonical_keyword"] for item in terms} >= {"Python", "SQL", "Machine Learning"}
    assert all(item["resume_evidence"] and item["job_description_evidence"] for item in terms if item["matched"])
    assert len({item["canonical_keyword"] for item in terms}) == len(terms)
    assert result["breakdown"]["relevant_keywords"]["availability_status"] == "available"
    assert result["breakdown"]["relevant_keywords"]["contribution"] > 0


def test_generic_jd_and_resume_words_do_not_create_job_relevance_score():
    generic_resume = {
        "professional_summary": {"text": "Analysis application work development experience responsibilities project skills"},
        "technical_skills": {},
    }
    generic_job = {"job_title": "Project Analyst", "description": "Analysis application work development experience responsibilities project skills"}
    result = calculate_evidence_ats_score(generic_resume, generic_job)
    assert result["components"]["relevant_keywords"] is None
    assert result["score"] is None
    assert result["breakdown"]["relevant_keywords"]["availability_status"] == "unavailable"


def test_ats_breakdown_has_normalized_contribution_and_unavailability_reason():
    result = calculate_evidence_ats_score(_resume(), _job())
    available = [item for item in result["breakdown"].values() if item["availability_status"] == "available"]
    assert sum(item["contribution"] for item in available) == pytest.approx(result["score"], abs=0.00001)
    unavailable = [item for item in result["breakdown"].values() if item["availability_status"] == "unavailable"]
    assert all(item["unavailable_reason"] for item in unavailable)


def test_scoring_stopwords_are_configurable_and_part_of_fingerprint(monkeypatch):
    monkeypatch.setenv("INTELLIHIRE_SCORING_STOPWORDS", '["python"]')
    config = get_scoring_configuration()
    assert "python" in config.generic_keyword_stopwords
    assert config.scoring_version == "1.2"
    resume, job = _resume(), _job()
    before = score_fingerprint(resume, job, "text", _matching(), config)
    monkeypatch.setenv("INTELLIHIRE_SCORING_STOPWORDS", '["python", "sql"]')
    changed = get_scoring_configuration()
    after = score_fingerprint(resume, job, "text", _matching(), changed)
    assert before != after


def test_experience_distinguishes_employment_internships_and_projects():
    resume, job = _resume(), _job()
    resume["work_experience"].append({"job_title": "ML Intern", "experience_type": "internship", "responsibilities": [{"text": "Built Python machine learning model"}]})
    analysis = evaluate_experience_relevance(resume, job)
    assert 0 <= analysis["score"] <= 100
    assert analysis["professional_experience_count"] == 1
    assert analysis["internship_count"] == 1
    assert analysis["project_count"] == 1
    assert analysis["reliable_weighted_months"] is not None
    assert all(item["source_type"] != "employment" or item.get("title") for item in analysis["evidence"])


def test_experience_missing_dates_and_no_records_are_not_assumed_zero_duration():
    resume, job = _resume(), _job()
    resume["work_experience"] = [{"job_title": "Engineer", "experience_type": "employment", "responsibilities": [{"text": "Built Python data systems"}]}]
    result = evaluate_experience_relevance(resume, job)
    assert result["score"] is not None
    assert result["reliable_weighted_months"] is None
    assert any("duration" in warning.lower() for warning in result["warnings"])
    assert evaluate_experience_relevance({}, job)["score"] is None


def test_weighted_score_renormalizes_unavailable_and_validates_inputs():
    result = calculate_overall_score({"ats_score": 80, "semantic_similarity": None, "mandatory_skill_coverage": 100, "preferred_skill_coverage": None, "experience_relevance": 50}, DEFAULT_OVERALL_WEIGHTS)
    assert result["overall_score"] == pytest.approx(85.83)
    assert "semantic_similarity" in result["unavailable_components"]
    assert round(sum(result["contributions"].values()), 2) == pytest.approx(result["overall_score"])
    assert calculate_overall_score({"ats_score": 0}, {"ats_score": 0})["overall_score"] is None
    with pytest.raises(InvalidScore):
        calculate_overall_score({"ats_score": 101}, {"ats_score": 1})
    with pytest.raises(InvalidScore):
        calculate_overall_score({}, {"ats_score": float("nan")})


def test_overall_score_boundaries_and_incomplete_jd_status():
    assert calculate_overall_score({"score": 0}, {"score": 1})["overall_score"] == 0
    assert calculate_overall_score({"score": 100}, {"score": 1})["overall_score"] == 100
    result = analyze_candidate_score(application_id=1, candidate_id=1, job_id=1, resume=_resume(), job={"job_title": "Engineer"}, raw_resume_text="candidate resume", matching=_matching())
    assert result["analysis_status"] in {"partial", "incomplete"}
    assert any("incomplete" in warning.lower() for warning in result["warnings"])
    details = result["evidence"]["component_explanations"]
    assert set(details) == set(result["components"])
    assert round(sum(result["contributions"].values()), 2) == result["overall_score"]
    assert all("explanation" in item and "evidence" in item for item in details.values())


def test_absent_mandatory_and_preferred_requirements_are_unavailable():
    job = _job()
    job["required_skills"] = []
    job["preferred_skills"] = []
    matching = dict(_matching(), matched_mandatory_skills=[], missing_mandatory_skills=[], matched_preferred_skills=[], missing_preferred_skills=[])
    result = analyze_candidate_score(application_id=1, candidate_id=1, job_id=1, resume=_resume(), job=job, raw_resume_text="synthetic", matching=matching)
    assert result["components"]["mandatory_skill_coverage"] is None
    assert result["components"]["preferred_skill_coverage"] is None
    assert "mandatory_skill_coverage" in result["unavailable_components"]
    assert "preferred_skill_coverage" in result["unavailable_components"]


def test_score_fingerprint_changes_with_configuration():
    base = ScoringConfiguration("1.0", dict(DEFAULT_OVERALL_WEIGHTS), {"mandatory_skill_evidence": .4, "relevant_keywords": .2, "experience_project_relevance": .2, "resume_structure": .1, "education_certification": .1})
    revised = ScoringConfiguration("1.1", dict(DEFAULT_OVERALL_WEIGHTS), dict(base.ats_weights))
    assert score_fingerprint(_resume(), _job(), "r", _matching(), base) != score_fingerprint(_resume(), _job(), "r", _matching(), revised)
    changed_match = dict(_matching(), semantic_similarity_score=75)
    assert score_fingerprint(_resume(), _job(), "r", _matching(), base) != score_fingerprint(_resume(), _job(), "r", changed_match, base)
    assert score_fingerprint(_resume(), _job(), "r", _matching(), base, "Engineer", "Python data engineering") != score_fingerprint(_resume(), _job(), "r", _matching(), base, "Engineer", "Python data engineering with changed duties")


def test_scoring_weights_are_centrally_configurable(monkeypatch):
    monkeypatch.setenv("INTELLIHIRE_SCORE_WEIGHTS", '{"ats_score":1,"semantic_similarity":0,"mandatory_skill_coverage":0,"preferred_skill_coverage":0,"experience_relevance":0}')
    config = get_scoring_configuration()
    assert config.overall_weights["ats_score"] == 1
    assert config.overall_weights["semantic_similarity"] == 0
    monkeypatch.setenv("INTELLIHIRE_SCORE_WEIGHTS", '{"ats_score":-1}')
    with pytest.raises(ValueError):
        get_scoring_configuration()


def test_score_api_persistence_auth_scope_staleness_and_version_history(client, db_session, monkeypatch):
    recruiter_a = register_user(client, role="recruiter")
    recruiter_b = register_user(client, role="recruiter")
    candidate_a = register_user(client)
    candidate_b = register_user(client)
    job = Job(recruiter_id=recruiter_a["id"], title="Engineer", description="Python SQL data engineering responsibilities and service development")
    db_session.add(job); db_session.flush()
    app_record = Application(job_id=job.id, candidate_id=candidate_a["id"])
    db_session.add(app_record); db_session.flush()
    resume_data, job_data = _resume(), _job()
    resume_text = "Synthetic Python resume"
    job_title = job.title
    job_description = job.description
    resume_data["analysis_versions"] = {"resume_analyzer": RESUME_ANALYZER_VERSION, "skill_catalog": "1.2"}
    resume_data["analysis_source_fingerprint"] = resume_analysis_source_fingerprint(resume_text)
    job_data["analysis_versions"] = {"jd_analyzer": "1.2", "skill_catalog": "1.2"}
    job_data["analysis_source_fingerprint"] = jd_analysis_source_fingerprint(job_title, job_description)
    resume = Resume(candidate_id=candidate_a["id"], filename="resume.pdf", file_path="synthetic/test.pdf", extracted_text=resume_text, structured_analysis=resume_data)
    job.structured_analysis = job_data
    db_session.add(resume)
    matching_metadata = matching_artifact_versions(resume_data, job_data, resume_text, job_title, job_description)
    db_session.add(MatchingResult(application_id=app_record.id, candidate_id=candidate_a["id"], job_id=job.id, semantic_similarity_score=90, mandatory_skill_coverage=100, preferred_skill_coverage=0, matched_mandatory_skills=_matching()["matched_mandatory_skills"], missing_mandatory_skills=[], matched_preferred_skills=[], missing_preferred_skills=_matching()["missing_preferred_skills"], other_matching_skills=[], unclassified_skills=[], matching_evidence=[], warnings=[], analysis_status="completed", model_identifier="all-MiniLM-L6-v2", source_hash=source_fingerprint(resume_data, job_data, resume_text, job_title, job_description), version_metadata=matching_metadata))
    db_session.commit()
    refresh_calls = []
    monkeypatch.setattr(api_main, "generate_application_match", lambda application_id, force, user, db: refresh_calls.append(force))
    auth_a = {"Authorization": f"Bearer {login_user(client, recruiter_a['email'])}"}
    auth_b = {"Authorization": f"Bearer {login_user(client, recruiter_b['email'])}"}
    candidate_auth = {"Authorization": f"Bearer {login_user(client, candidate_a['email'])}"}
    other_candidate_auth = {"Authorization": f"Bearer {login_user(client, candidate_b['email'])}"}
    path = f"/applications/{app_record.id}/score"
    assert client.get(path, headers=auth_b).status_code == 404
    assert client.get(path, headers=other_candidate_auth).status_code == 404
    assert client.get("/applications/999999/score", headers=auth_a).status_code == 404
    assert client.get(path, headers=auth_a).status_code == 404
    assert client.post(path, headers=other_candidate_auth).status_code == 404
    assert client.post(path, headers=auth_b).status_code == 404
    candidate_generated = client.post(path, headers=candidate_auth)
    assert candidate_generated.status_code == 200, candidate_generated.text
    assert candidate_generated.json()["application_id"] == app_record.id
    assert candidate_generated.json()["candidate_id"] == candidate_a["id"]
    assert candidate_generated.json()["job_id"] == job.id
    assert db_session.query(CandidateScore).filter_by(application_id=app_record.id).count() == 1
    generated = client.post(path, headers=auth_a)
    assert generated.status_code == 200, generated.text
    assert generated.json()["overall_score"] is not None
    assert client.get(path, headers=candidate_auth).status_code == 200
    assert refresh_calls == [False, False]
    stale_before = client.get(path, headers=auth_a).json()["is_stale"]
    assert stale_before is False
    db_session.expire(resume)
    resume.extracted_text = "Changed source document evidence"
    db_session.commit()
    assert client.get(path, headers=auth_a).json()["is_stale"] is True
    refreshed = client.post(path + "?force=true", headers=auth_a)
    assert refreshed.status_code == 200 and refreshed.json()["is_stale"] is False
    assert refresh_calls[-1] is True
    changed_config = ScoringConfiguration("1.3", dict(DEFAULT_OVERALL_WEIGHTS), {"mandatory_skill_evidence": .4, "relevant_keywords": .2, "experience_project_relevance": .2, "resume_structure": .1, "education_certification": .1})
    monkeypatch.setattr(api_main, "get_scoring_configuration", lambda: changed_config)
    assert client.get(path, headers=auth_a).json()["is_stale"] is True
    newer = client.post(path, headers=auth_a)
    assert newer.status_code == 200 and newer.json()["scoring_version"] == "1.3"
    assert db_session.query(CandidateScore).filter_by(application_id=app_record.id).count() == 2


def test_score_generation_without_resume_returns_specific_error(client, db_session):
    recruiter = register_user(client, role="recruiter")
    candidate = register_user(client)
    job = Job(recruiter_id=recruiter["id"], title="Engineer", description="Build software systems with Python")
    db_session.add(job); db_session.flush()
    application = Application(job_id=job.id, candidate_id=candidate["id"])
    db_session.add(application); db_session.commit()
    token = login_user(client, recruiter["email"])
    response = client.post(f"/applications/{application.id}/score", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 404
    assert response.json()["detail"] == "No resume uploaded for this candidate."


def test_score_generation_reports_unavailable_phase4_matching(client, db_session, monkeypatch):
    recruiter = register_user(client, role="recruiter")
    candidate = register_user(client)
    job = Job(recruiter_id=recruiter["id"], title="Engineer", description="Build APIs with Python and SQL data services")
    db_session.add(job); db_session.flush()
    application = Application(job_id=job.id, candidate_id=candidate["id"])
    db_session.add(application); db_session.flush()
    db_session.add(Resume(candidate_id=candidate["id"], filename="resume.pdf", file_path="/synthetic/resume.pdf", extracted_text="Python engineer", structured_analysis={"technical_skills": {}}))
    job.structured_analysis = {"required_skills": [], "preferred_skills": [], "mentioned_skills": []}
    db_session.commit()
    monkeypatch.setattr(api_main, "generate_application_match", lambda application_id, force, user, db: None)
    token = login_user(client, recruiter["email"])
    response = client.post(f"/applications/{application.id}/score", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 422
    assert response.json()["detail"] == "Semantic matching did not produce a result."
