import os
import ipaddress
import socket
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from backend.app import models  # noqa: F401
from backend.app.database import Base, DATABASE_URL
from backend.app.main import app, get_db


_FUNCTIONAL_TEST_DATABASE = "intellihire_functional_test"
_LEGACY_TEST_DATABASE = "intellihire_phase2_test"


def _validated_test_url(test_url_value, development_url_value):
    """Validate the configured test target without connecting to any database."""
    if not test_url_value:
        raise pytest.UsageError("Set TEST_DATABASE_URL to the dedicated functional test database.")
    try:
        test_url = make_url(test_url_value)
        development_url = make_url(development_url_value)
        host = test_url.host
        port = test_url.port
    except Exception:
        # Do not include URL parser details: they can contain credentials.
        raise pytest.UsageError("TEST_DATABASE_URL is malformed or has an invalid port.") from None

    if not test_url.drivername.startswith("postgresql"):
        raise pytest.UsageError("TEST_DATABASE_URL must use PostgreSQL.")
    if not host or not test_url.database:
        raise pytest.UsageError("TEST_DATABASE_URL must identify a PostgreSQL host and database.")
    if test_url.database == _LEGACY_TEST_DATABASE:
        raise pytest.UsageError("The legacy intellihire_phase2_test database is not permitted.")
    if test_url.database != _FUNCTIONAL_TEST_DATABASE:
        raise pytest.UsageError("TEST_DATABASE_URL must target intellihire_functional_test.")
    if test_url.database == development_url.database:
        raise pytest.UsageError("Refusing to run tests against the development database.")
    if port is not None and not 1 <= port <= 65535:
        raise pytest.UsageError("TEST_DATABASE_URL has an invalid PostgreSQL port.")
    return test_url


def _resolved_host_addresses(host, port, resolver=socket.getaddrinfo):
    try:
        records = resolver(host, port or 5432, type=socket.SOCK_STREAM)
        return {ipaddress.ip_address(record[4][0].split("%", 1)[0]) for record in records}
    except Exception:
        # An unresolvable/ambiguous endpoint is not safe to use for test setup.
        return set()


def _verify_test_database_identity(connection, test_url, resolver=socket.getaddrinfo):
    """Verify the active PostgreSQL connection's database and server endpoint."""
    try:
        database_name, server_address, server_port = connection.execute(
            text("SELECT current_database(), inet_server_addr()::text, inet_server_port()")
        ).one()
        # PostgreSQL may render inet_server_addr() with a host-length suffix
        # (for example, ::1/128); compare the address portion only.
        actual_address = ipaddress.ip_address(
            str(server_address).split("/", 1)[0].split("%", 1)[0]
        )
        allowed_addresses = _resolved_host_addresses(test_url.host, test_url.port, resolver)
        expected_port = test_url.port or 5432
        valid = (
            database_name == _FUNCTIONAL_TEST_DATABASE
            and server_port is not None
            and int(server_port) == expected_port
            and actual_address in allowed_addresses
        )
    except Exception:
        valid = False
    if not valid:
        raise pytest.UsageError(
            "Connected PostgreSQL database/server identity could not be verified; no test schema was created."
        )


def _verify_then_create_schema(engine, test_url, metadata=Base.metadata, resolver=socket.getaddrinfo):
    """Create the test schema only on the exact connection whose identity passed."""
    with engine.connect() as connection:
        _verify_test_database_identity(connection, test_url, resolver)
        # End the read transaction before DDL, retaining this verified connection.
        connection.rollback()
        metadata.create_all(bind=connection)
        connection.commit()


@pytest.fixture(scope="session")
def test_engine():
    test_url_value = os.getenv("TEST_DATABASE_URL")
    test_url = _validated_test_url(test_url_value, DATABASE_URL)
    engine = create_engine(test_url, pool_pre_ping=True)
    try:
        _verify_then_create_schema(engine, test_url)
    except pytest.UsageError:
        engine.dispose()
        raise
    except Exception:
        engine.dispose()
        # Driver exceptions may embed connection metadata; keep setup failures
        # useful without risking disclosure of credentials or the URL.
        raise pytest.UsageError(
            "Could not safely verify or initialize the dedicated functional test database."
        ) from None
    yield engine
    engine.dispose()


@pytest.fixture(autouse=True)
def test_jwt_secret(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-only-secret-never-use-in-production-0123456789")
    monkeypatch.setenv("JWT_ACCESS_TOKEN_MINUTES", "15")


@pytest.fixture
def db_session(test_engine):
    connection = test_engine.connect()
    transaction = connection.begin()
    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


@pytest.fixture
def client(db_session):
    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def register_user(client, *, role="candidate", email=None, password="Correct-Horse-!2026"):
    email = email or f"{role}-{os.urandom(8).hex()}@example.test"
    response = client.post(
        "/auth/register",
        json={"name": "Test User", "email": email, "role": role, "password": password},
    )
    assert response.status_code == 201, response.text
    return response.json()


def login_user(client, email, password="Correct-Horse-!2026"):
    response = client.post("/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200, response.text
    return response.json()["access_token"]
