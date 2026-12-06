import io
import logging

from docx import Document
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.models import Application, Job, Resume

from conftest import login_user, register_user


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


def _small_pdf():
    stream = b"BT /F1 12 Tf 72 720 Td (Python FastAPI PostgreSQL experience) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(pdf)


def _docx():
    document = Document()
    document.add_paragraph("Python, FastAPI, PostgreSQL")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_resume_upload_download_and_private_metadata(client, db_session, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "RESUME_DIR", tmp_path)
    candidate_a = register_user(client)
    candidate_b = register_user(client)
    recruiter_a = register_user(client, role="recruiter")
    recruiter_b = register_user(client, role="recruiter")
    token_a = login_user(client, candidate_a["email"])
    token_b = login_user(client, candidate_b["email"])
    recruiter_a_token = login_user(client, recruiter_a["email"])
    recruiter_b_token = login_user(client, recruiter_b["email"])

    upload = client.post(
        "/resumes/upload",
        headers=_auth(token_a),
        files={"file": ("../../private.pdf", _small_pdf(), "application/pdf")},
    )
    assert upload.status_code == 200, upload.text
    metadata = upload.json()
    assert set(metadata) == {"id", "candidate_id", "filename", "uploaded_at"}
    assert "file_path" not in metadata and "extracted_text" not in metadata
    assert len(list(tmp_path.iterdir())) == 1

    resume_info = client.get(f"/resumes/{candidate_a['id']}", headers=_auth(token_a))
    assert resume_info.status_code == 200
    resume_file = client.get(f"/resumes/{candidate_a['id']}/file", headers=_auth(token_a))
    assert resume_file.status_code == 200
    assert resume_file.content.startswith(b"%PDF-")

    second_upload = client.post(
        "/resumes/upload",
        headers=_auth(token_a),
        files={"file": ("../../private.docx", _docx(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert second_upload.status_code == 200
    assert len(list(tmp_path.iterdir())) == 2  # Replacing a resume does not remove old files.

    assert client.get(f"/resumes/{candidate_a['id']}", headers=_auth(token_b)).status_code == 404
    assert client.get(f"/resumes/{candidate_a['id']}/file", headers=_auth(recruiter_a_token)).status_code == 404
    assert client.get(f"/resumes/{candidate_a['id']}/file", headers=_auth(recruiter_b_token)).status_code == 404

    job = Job(recruiter_id=recruiter_a["id"], title="Role", description="Python APIs")
    db_session.add(job)
    db_session.flush()
    db_session.add(Application(job_id=job.id, candidate_id=candidate_a["id"]))
    db_session.commit()
    authorized_download = client.get(
        f"/resumes/{candidate_a['id']}/file", headers=_auth(recruiter_a_token)
    )
    assert authorized_download.status_code == 200
    assert authorized_download.content.startswith(b"PK\x03\x04")


def test_resume_file_type_size_and_identity_validation(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "RESUME_DIR", tmp_path)
    candidate = register_user(client)
    token = login_user(client, candidate["email"])

    unsupported = client.post(
        "/resumes/upload",
        headers=_auth(token),
        files={"file": ("resume.txt", b"text", "text/plain")},
    )
    assert unsupported.status_code == 415

    invalid_pdf = client.post(
        "/resumes/upload",
        headers=_auth(token),
        files={"file": ("resume.pdf", b"not-pdf", "application/pdf")},
    )
    assert invalid_pdf.status_code == 415

    oversized = client.post(
        "/resumes/upload",
        headers=_auth(token),
        files={"file": ("large.pdf", b"%PDF-" + b"x" * main.MAX_RESUME_BYTES, "application/pdf")},
    )
    assert oversized.status_code == 413

    spoofed = client.post(
        f"/resumes/upload?candidate_id={candidate['id'] + 1}",
        headers=_auth(token),
        files={"file": ("resume.pdf", _small_pdf(), "application/pdf")},
    )
    assert spoofed.status_code == 403
    assert list(tmp_path.iterdir()) == []


def test_resume_extraction_logs_safe_traceback_frames(client, monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(main, "RESUME_DIR", tmp_path)
    candidate = register_user(client)
    token = login_user(client, candidate["email"])
    private_value = "candidate@example.test 555-010-9988 confidential resume text"

    def fail_extract(*_args, **_kwargs):
        raise ValueError(private_value)

    monkeypatch.setattr(main, "extract_resume_document", fail_extract)
    with caplog.at_level(logging.WARNING, logger="backend.app.main"):
        response = client.post(
            "/resumes/upload",
            headers=_auth(token),
            files={"file": ("resume.pdf", _small_pdf(), "application/pdf")},
        )

    assert response.status_code == 422
    assert response.json()["detail"] == "Could not extract text from this resume. Check that the file is valid."
    frame_records = [
        record for record in caplog.records
        if record.getMessage().startswith("Resume extraction traceback frame:")
    ]
    assert frame_records
    assert any(
        "file=test_resume_security.py" in record.getMessage()
        and "function=fail_extract" in record.getMessage()
        and "line=" in record.getMessage()
        for record in frame_records
    )
    assert private_value not in caplog.text
    assert "candidate@example.test" not in caplog.text
    assert "555-010-9988" not in caplog.text
    assert "confidential resume text" not in caplog.text
