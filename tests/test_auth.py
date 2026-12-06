from datetime import datetime, timedelta, timezone
import uuid

from backend.app import auth
from backend.app.auth import hash_setup_token
from backend.app.models import AccountSetupToken, User

from conftest import login_user, register_user


def test_registration_login_duplicate_email_and_password_hash(client, db_session):
    email = f"recruiter-{uuid.uuid4().hex}@example.test"
    user = register_user(client, role="recruiter", email=email)
    stored = db_session.query(User).filter(User.id == user["id"]).one()
    assert stored.password_hash is not None
    assert "Correct-Horse-!2026" not in stored.password_hash
    assert "password_hash" not in user

    token = login_user(client, email)
    assert client.get("/users/me", headers={"Authorization": f"Bearer {token}"}).status_code == 200

    duplicate = client.post(
        "/auth/register",
        json={
            "name": "Duplicate",
            "email": email.upper(),
            "role": "candidate",
            "password": "Correct-Horse-!2026",
        },
    )
    assert duplicate.status_code == 409


def test_login_rejects_wrong_password(client):
    user = register_user(client)
    response = client.post(
        "/auth/login",
        json={"email": user["email"], "password": "Wrong-password-123"},
    )
    assert response.status_code == 401
    assert "access_token" not in response.json()


def test_invalid_token_is_rejected(client):
    response = client.get("/users/me", headers={"Authorization": "Bearer not-a-jwt"})
    assert response.status_code == 401


def test_expired_token_is_rejected(client, monkeypatch):
    user = register_user(client)
    token = login_user(client, user["email"])
    now = auth.time.time()
    monkeypatch.setattr(auth.time, "time", lambda: now + 3600)
    response = client.get("/users/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


def test_logout_revokes_access_token(client):
    user = register_user(client)
    token = login_user(client, user["email"])
    headers = {"Authorization": f"Bearer {token}"}
    assert client.post("/auth/logout", headers=headers).status_code == 204
    assert client.get("/users/me", headers=headers).status_code == 401


def test_legacy_user_can_set_password_with_one_time_token(client, db_session):
    email = f"legacy-{uuid.uuid4().hex}@example.test"
    user = User(name="Legacy Account", email=email, role="candidate", password_hash=None)
    db_session.add(user)
    db_session.flush()
    raw_token = "one-time-" + uuid.uuid4().hex + uuid.uuid4().hex
    db_session.add(
        AccountSetupToken(
            user_id=user.id,
            token_hash=hash_setup_token(raw_token),
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        )
    )
    db_session.commit()

    response = client.post(
        "/auth/setup-password",
        json={
            "email": email,
            "setup_token": raw_token,
            "new_password": "New-Legacy-Password-2026",
        },
    )
    assert response.status_code == 204
    assert db_session.query(User).filter(User.id == user.id).one().password_hash is not None

    reused = client.post(
        "/auth/setup-password",
        json={
            "email": email,
            "setup_token": raw_token,
            "new_password": "Another-Legacy-Password-2026",
        },
    )
    assert reused.status_code == 400
    assert client.post(
        "/auth/login",
        json={"email": email, "password": "New-Legacy-Password-2026"},
    ).status_code == 200
