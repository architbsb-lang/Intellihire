import io

from docx import Document
import pytest

from backend.app import main
from backend.app.document_extraction import DocumentParsingError, extract_resume_document
from backend.app.jd_intelligence import analyze_job_description
from backend.app.models import Job, Resume
from backend.app import model_registry
from backend.app.resume_analyzer import analyze_resume_intelligence, analyze_resume_sections
from backend.app.skill_extraction import find_skills

from conftest import login_user, register_user


def test_sentence_transformer_is_lazily_loaded_once(monkeypatch):
    model_registry.get_sentence_transformer.cache_clear()
    created = []

    class FakeModel:
        pass

    def create(name):
        created.append(name)
        return FakeModel()

    monkeypatch.setattr(model_registry, "SentenceTransformer", create)
    first = model_registry.get_sentence_transformer()
    second = model_registry.get_sentence_transformer()
    assert first is second
    assert created == ["all-MiniLM-L6-v2"]
    model_registry.get_sentence_transformer.cache_clear()


def _pdf(pages: list[str]) -> bytes:
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    page_ids = [3 + 3 * index for index in range(len(pages))]
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids).encode()
    objects.append(b"<< /Type /Pages /Kids [" + kids + f"] /Count {len(pages)} >>".encode())
    for index, value in enumerate(pages):
        page_id, content_id, font_id = 3 + 3 * index, 4 + 3 * index, 5 + 3 * index
        stream = f"BT /F1 12 Tf 72 720 Td ({value}) Tj ET".encode()
        objects.extend([
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode(),
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        ])
    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(output)


def _docx(paragraphs: list[str]) -> bytes:
    document = Document()
    for text in paragraphs:
        document.add_paragraph(text)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_pdf_extraction_multiple_pages_and_ocr_warning():
    parsed = extract_resume_document(_pdf(["Python experience", "PostgreSQL projects"]), "resume.pdf")
    assert parsed.page_count == 2
    assert "Python experience" in parsed.text
    assert "PostgreSQL projects" in parsed.text
    # An empty content stream is represented by a valid blank page.
    with pytest.raises(DocumentParsingError, match="OCR is required"):
        extract_resume_document(_pdf([""]), "scanned.pdf")
    with pytest.raises(DocumentParsingError) as too_many:
        extract_resume_document(_pdf([""] * 101), "too-many-pages.pdf")
    assert too_many.value.status_code == 413


def test_docx_extraction_preserves_paragraph_boundaries_and_empty_docx():
    parsed = extract_resume_document(_docx(["Technical Skills", "Python", "FastAPI"]), "resume.docx")
    assert parsed.text.index("Technical Skills") < parsed.text.index("Python") < parsed.text.index("FastAPI")
    table_doc = Document()
    table_doc.add_paragraph("Education")
    table = table_doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Synthetic University"
    table.cell(0, 1).text = "BSc Computer Science"
    table_buffer = io.BytesIO()
    table_doc.save(table_buffer)
    tabular = extract_resume_document(table_buffer.getvalue(), "table.docx")
    assert "Synthetic University | BSc Computer Science" in tabular.text
    with pytest.raises(DocumentParsingError, match="no readable text"):
        extract_resume_document(_docx([]), "empty.docx")


def test_corrupted_and_empty_documents_return_clear_errors():
    with pytest.raises(DocumentParsingError, match="corrupted"):
        extract_resume_document(b"%PDF-not-a-valid-document", "broken.pdf")
    with pytest.raises(DocumentParsingError, match="empty"):
        extract_resume_document(b"", "empty.pdf")


def test_skills_normalize_deduplicate_keep_evidence_and_avoid_ordinary_go():
    skills = find_skills(
        "Python, python; sklearn and scikit-learn; PostgreSQL. I go home later.",
        source_section="technical_skills",
    )
    names = [skill.name for skill in skills]
    assert names.count("Python") == 1
    assert names.count("scikit-learn") == 1
    assert "PostgreSQL" in names
    assert next(skill for skill in skills if skill.name == "Python").category == "Programming Languages"
    assert next(skill for skill in skills if skill.name == "PostgreSQL").category == "Databases"
    assert "Go" not in names
    assert all(skill.classification == "explicit" for skill in skills)
    assert len(next(skill for skill in skills if skill.name == "Python").references) == 2
    assert find_skills("I go to work and use pythonically named functions.") == []
    assert find_skills("Ruby slippers and a swift response") == []


def test_resume_structure_alt_headings_education_experience_projects_and_missing_fields():
    text = """Jamie Sample
jamie@example.test | +1 415 555 0100
Professional Summary
Data engineer focused on machine learning systems.
Academic Background
B.Tech in Computer Science, Example Institute 2022, CGPA: 8.4/10
Work History
ML Engineer at Example Labs | Jan 2021 - Dec 2023
- Built Python NLP services with FastAPI.
Internships
Data Intern at Example Research | Jun 2020 - Aug 2020
- Used SQL and Pandas for analysis.
Personal Projects
Hiring Assistant | Role: Developer
- Built a Streamlit app with PostgreSQL; cut review time by 30%.
Technical Competencies
Python, PyTorch, Docker
Certifications
Cloud Practitioner Certificate
Achievements
Won a university hackathon
Publications
Resume parsing study, 2023
"""
    result = analyze_resume_intelligence(text)
    assert result.candidate_name == "Jamie Sample"
    assert result.contact.email == "jamie@example.test"
    assert result.education[0].degree
    assert result.education[0].institution == "Example Institute"
    assert result.education[0].graduation_year == 2022
    assert result.education[0].specialization == "Computer Science"
    assert result.work_experience[0].company == "Example Labs"
    assert result.work_experience[0].start_date == "Jan 2021"
    assert result.work_experience[0].duration_months == 35
    assert result.work_experience[1].experience_type == "internship"
    assert result.projects[0].title == "Hiring Assistant"
    assert result.projects[0].role == "Developer"
    assert result.projects[0].outcomes[0].text.endswith("30%.")
    assert "Python" in [skill.name for values in result.technical_skills.values() for skill in values]
    assert result.candidate_name_evidence.text == "Jamie Sample"
    assert result.contact.email_evidence.text == "jamie@example.test"
    assert any(skill.classification == "inferred" for skill in result.projects[0].technologies)
    assert result.certifications and result.achievements and result.publications

    missing = analyze_resume_intelligence("A. Candidate\ncontact@sample.test")
    assert missing.education == []
    assert missing.work_experience == []
    assert missing.extraction_warnings
    legacy_sections = analyze_resume_sections("Skills\nPython\nWork Experience\nBuilt APIs")
    assert legacy_sections["skills"] == "Python"
    assert legacy_sections["experience"] == "Built APIs"


def test_jd_analysis_separates_required_preferred_and_mentioned_skills():
    text = """Senior ML Engineer
Build reliable model services for healthcare.
Required Skills
Python, SQL and Machine Learning required.
Preferred Skills
TensorFlow preferred, AWS nice to have.
Responsibilities
- Develop NLP models and APIs.
- Work with product teams.
Experience
Minimum 3 years required; 5 years preferred.
Education
Bachelor's degree in Computer Science required.
Certifications
Cloud certification preferred.
Domain Knowledge
Healthcare experience is required.
"""
    result = analyze_job_description(text)
    assert result.job_title == "Senior ML Engineer"
    required = {skill.name for skill in result.required_skills}
    preferred = {skill.name for skill in result.preferred_skills}
    assert {"Python", "SQL", "Machine Learning"} <= required
    assert {"TensorFlow", "AWS"} <= preferred
    assert not required.intersection(preferred)
    assert result.minimum_experience.minimum_years == 3
    assert result.preferred_experience.minimum_years == 5
    assert result.education_requirements
    assert len(result.responsibilities) == 2
    assert result.domain_knowledge
    assert all(skill.references for skill in result.required_skills)


def test_heading_free_jd_classifies_local_required_and_preferred_evidence():
    result = analyze_job_description(
        "Candidates must have Python and SQL, with knowledge of machine learning preferred. AWS, Docker and RAG are also mentioned."
    )
    assert {skill.name for skill in result.required_skills} >= {"Python", "SQL"}
    assert {skill.name for skill in result.preferred_skills} >= {"Machine Learning"}
    assert {skill.name for skill in result.mentioned_skills} >= {"AWS", "Docker", "Retrieval-Augmented Generation"}
    assert all(skill.classification_confidence >= 0.75 and skill.classification_evidence for skill in result.required_skills)
    assert any("remain unclassified" in warning for warning in result.extraction_warnings)


def test_jd_contextual_alias_and_conflicting_language_stays_unclassified():
    result = analyze_job_description("Proficiency in sklearn is essential. TensorFlow or PyTorch may be preferred. AWS, Docker and Java are listed without a requirement level.")
    assert any(skill.name == "scikit-learn" for skill in result.required_skills)
    assert any(skill.name == "TensorFlow" for skill in result.preferred_skills)
    assert any(skill.name == "PyTorch" for skill in result.preferred_skills)
    assert {skill.name for skill in result.mentioned_skills} >= {"AWS", "Docker", "Java"}


def test_api_persists_structured_resume_and_jd_analysis_with_authorized_retrieval(
    client, db_session, monkeypatch, tmp_path
):
    monkeypatch.setattr(main, "RESUME_DIR", tmp_path)
    recruiter = register_user(client, role="recruiter")
    candidate = register_user(client)
    outsider = register_user(client)
    recruiter_token = login_user(client, recruiter["email"])
    candidate_token = login_user(client, candidate["email"])
    outsider_token = login_user(client, outsider["email"])
    recruiter_headers = {"Authorization": f"Bearer {recruiter_token}"}
    candidate_headers = {"Authorization": f"Bearer {candidate_token}"}
    outsider_headers = {"Authorization": f"Bearer {outsider_token}"}

    job_response = client.post(
        "/jobs",
        headers=recruiter_headers,
        json={
            "title": "Data Engineer",
            "description": "Required Skills\nPython and SQL required\nPreferred Skills\nAWS preferred\nResponsibilities\nBuild pipelines",
        },
    )
    assert job_response.status_code == 200, job_response.text
    job_id = job_response.json()["id"]
    job_row = db_session.query(Job).filter(Job.id == job_id).one()
    assert job_row.structured_analysis["required_skills"]
    assert client.get(f"/jobs/{job_id}/analysis", headers=candidate_headers).status_code == 200
    assert client.get(f"/jobs/{job_id}/analysis", headers=outsider_headers).status_code == 200
    assert client.get(f"/jobs/{job_id}/analysis", headers=recruiter_headers).status_code == 200

    upload = client.post(
        "/resumes/upload",
        headers=candidate_headers,
        files={"file": ("synthetic.docx", _docx([
            "Synthetic Candidate", "Professional Summary", "Data engineering profile",
            "Education", "BSc in Information Systems, Synthetic University 2021",
            "Work Experience", "Data Engineer at Synthetic Co | Jan 2022 - Dec 2023",
            "- Built Python ETL services with PostgreSQL",
            "Technical Skills", "Python, PostgreSQL, Pandas",
            "Projects", "Synthetic Pipeline", "- Developed a data pipeline",
        ]), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert upload.status_code == 200, upload.text
    resume_row = db_session.query(Resume).filter(Resume.candidate_id == candidate["id"]).one()
    assert resume_row.structured_analysis["technical_skills"]
    own_analysis = client.get(f"/resumes/{candidate['id']}/analysis", headers=candidate_headers)
    assert own_analysis.status_code == 200
    assert own_analysis.json()["education"]
    assert client.get(f"/resumes/{candidate['id']}/analysis", headers=outsider_headers).status_code == 404
    assert client.get(f"/resumes/{candidate['id']}/analysis", headers=recruiter_headers).status_code == 404

    monkeypatch.setattr(main, "analyze_resume_with_ai", lambda text: {"skills": text})
    monkeypatch.setattr(main, "analyze_jd_with_ai", lambda text: {"skills": text})
    monkeypatch.setattr(main, "calculate_ats_score", lambda resume, jd: {"overall_ats_score": 70.0})
    monkeypatch.setattr(main, "analyze_resume_against_jd", lambda resume, jd: {"overall_semantic_score": 80.0})
    application = client.post("/applications", headers=candidate_headers, json={"job_id": job_id})
    assert application.status_code == 200, application.text
    assert application.json()["combined_score"] == 75.0
    assert client.get(f"/resumes/{candidate['id']}/analysis", headers=recruiter_headers).status_code == 200
