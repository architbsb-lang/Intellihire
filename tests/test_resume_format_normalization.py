import logging
from datetime import date

from backend.app.document_extraction import repair_pdf_line_breaks
from backend.app.embedding_engine import build_resume_embedding_segments
from backend.app.main import _log_resume_extraction_failure, _safe_resume_exception_message
from backend.app.resume_analyzer import analyze_resume_intelligence, split_resume_sections


def test_spaced_unicode_headings_and_pdf_line_wrap_preserve_resume_evidence():
    extracted_pdf_text = """✦ Candidate Example · ✉ candidate@example.test · ☎ +1 415 555 0100
E DUCATION
B.Tech in Computer Science, Example University 2022
S KILLS
Python                 SQL                 Machine Learning
E XPERIENCE
Data Analyst at Example Corp | Jan 2021 - Dec 2023
Built data workflows with Python and SQL.
P ROJECTS
Metrics Dashboard
Built a central-
ized reporting workflow using Python and PostgreSQL.
A CHIEVEMENTS
Recognized for improving reporting reliability.
C ERTIFICATIONS
Cloud Practitioner Certificate
"""

    repaired_text = repair_pdf_line_breaks(extracted_pdf_text)
    sections, _ = split_resume_sections(repaired_text)
    analysis = analyze_resume_intelligence(repaired_text)

    assert "centralized reporting workflow" in repaired_text
    assert sections["education"].startswith("B.Tech in Computer Science")
    assert "Python" in sections["technical_skills"]
    assert "SQL" in sections["technical_skills"]
    assert "Built data workflows" in sections["work_experience"]
    assert "Metrics Dashboard" in sections["projects"]
    assert "reporting reliability" in sections["achievements"]
    assert "Cloud Practitioner Certificate" in sections["certifications"]

    assert analysis.contact.email == "candidate@example.test"
    assert analysis.contact.phone == "+1 415 555 0100"
    assert analysis.education and analysis.work_experience and analysis.projects
    assert analysis.achievements and analysis.certifications
    assert analysis.analysis_versions["resume_analyzer"] == "1.1"
    extracted_skills = {
        skill.name
        for category_skills in analysis.technical_skills.values()
        for skill in category_skills
    }
    assert {"Python", "SQL", "Machine Learning", "PostgreSQL"} <= extracted_skills
    assert "centralized" in analysis.projects[0].description.casefold()
    semantic_segments = " ".join(build_resume_embedding_segments(analysis))
    assert "centralized" in semantic_segments.casefold()
    assert "python" in semantic_segments.casefold()


def test_spaced_heading_normalization_does_not_merge_unrelated_words():
    sections, _ = split_resume_sections(
        "E DUCATION\nDegree text\nWORK EXPERIENCE PROJECTS\nThis remains content"
    )

    assert sections["education"] == "Degree text\nWORK EXPERIENCE PROJECTS\nThis remains content"
    assert "work_experience" not in sections
    assert "projects" not in sections


def test_line_break_hyphen_repair_preserves_compound_term_words():
    repaired = repair_pdf_line_breaks("central-\nized service and machine-\nlearning models")

    assert repaired == "centralized service and machine learning models"


def test_current_employment_date_does_not_raise_value_error():
    analysis = analyze_resume_intelligence(
        "E XPERIENCE\nSoftware Engineer at Example Corp | Jan 2024 - Present\nBuilt Python services."
    )

    record = analysis.work_experience[0]
    today = date.today()
    expected_months = max(0, (today.year - 2024) * 12 + today.month - 1)
    assert record.end_date == "Present"
    assert record.duration_months == expected_months


def test_resume_exception_diagnostic_redacts_untrusted_values():
    private_value = "Aditya Example candidate@example.test 555-010-9988"
    message = _safe_resume_exception_message(
        ValueError(f"invalid literal for int() with base 10: '{private_value}'")
    )

    assert "Invalid integer literal" in message
    assert private_value not in message
    assert "candidate@example.test" not in message
    assert "555-010-9988" not in message


def test_resume_failure_logs_safe_traceback_frame_records(caplog):
    private_value = "candidate@example.test 555-010-9988 confidential resume text"
    with caplog.at_level(logging.WARNING, logger="backend.app.main"):
        try:
            raise ValueError(private_value)
        except ValueError as exc:
            _log_resume_extraction_failure(exc)

    frame_records = [
        record for record in caplog.records
        if record.getMessage().startswith("Resume extraction traceback frame:")
    ]
    assert frame_records
    assert any(
        "file=test_resume_format_normalization.py" in record.getMessage()
        and "function=test_resume_failure_logs_safe_traceback_frame_records" in record.getMessage()
        and "line=" in record.getMessage()
        for record in frame_records
    )
    assert private_value not in caplog.text
    assert "candidate@example.test" not in caplog.text
    assert "555-010-9988" not in caplog.text
    assert "confidential resume text" not in caplog.text
