from datetime import datetime
import uuid

import pytest
from sqlalchemy.exc import IntegrityError

from backend.app.models import Application, Job, Resume, User

from conftest import login_user, register_user


def test_job_creation_uses_authenticated_recruiter_id(client):
    recruiter_a = register_user(client, role="recruiter")
    recruiter_b = register_user(client, role="recruiter")
    token = login_user(client, recruiter_a["email"])
    response = client.post(
        "/jobs",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "recruiter_id": recruiter_b["id"],
            "title": "Data Engineer",
            "description": "Build data pipelines.",
            "location": "Remote",
        },
    )
    assert response.status_code == 200
    assert response.json()["recruiter_id"] == recruiter_a["id"]


def test_database_rejects_duplicate_application_pair(db_session):
    recruiter = User(name="Recruiter", email=f"r-{uuid.uuid4().hex}@example.test", role="recruiter")
    candidate = User(name="Candidate", email=f"c-{uuid.uuid4().hex}@example.test", role="candidate")
    db_session.add_all([recruiter, candidate])
    db_session.flush()
    job = Job(recruiter_id=recruiter.id, title="Engineer", description="API work")
    db_session.add(job)
    db_session.flush()
    db_session.add(Application(job_id=job.id, candidate_id=candidate.id))
    db_session.flush()

    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.add(Application(job_id=job.id, candidate_id=candidate.id))
            db_session.flush()


def test_database_rejects_second_resume_for_candidate(db_session):
    candidate = User(name="Candidate", email=f"c-{uuid.uuid4().hex}@example.test", role="candidate")
    db_session.add(candidate)
    db_session.flush()
    db_session.add_all(
        [
            Resume(candidate_id=candidate.id, filename="one.pdf", file_path="synthetic/one.pdf"),
            Resume(candidate_id=candidate.id, filename="two.pdf", file_path="synthetic/two.pdf"),
        ]
    )
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_database_rejects_orphan_job_and_user_deletion(db_session):
    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.add(Job(recruiter_id=999999999, title="Orphan", description="Invalid owner"))
            db_session.flush()

    recruiter = User(name="Recruiter", email=f"r-{uuid.uuid4().hex}@example.test", role="recruiter")
    db_session.add(recruiter)
    db_session.flush()
    db_session.add(Job(recruiter_id=recruiter.id, title="Owned", description="Has owner"))
    db_session.flush()
    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.delete(recruiter)
            db_session.flush()
