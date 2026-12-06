"""Opt-in PostgreSQL migration-chain tests.

Run with RUN_MIGRATION_TESTS=1 and explicitly set MIGRATION_TEST_DATABASE_URL
to an administrative PostgreSQL database whose name contains
``migration_test``. The tests create a unique temporary database, verify its
actual name, and pass its owned SQLAlchemy connection directly to Alembic.

The September 27 archived ORM model is used only as a provisional application
schema for the root migration. It is not an authoritative PostgreSQL backup.
The root migration body has been edited without changing its revision ID:
previously migrated databases will not rerun it, while fresh installations
use the explicit baseline. Existing installations require physical-schema
inspection and a separate adoption decision; this suite performs neither.
The data-preservation scenario creates the provisional schema and does not
prove that a historical physical database had that exact schema.
"""

from __future__ import annotations

import ipaddress
import os
import re
import runpy
import sys
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import alembic as alembic_package
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from dotenv import dotenv_values
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Connection, Engine, URL, make_url


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
ALEMBIC_CONFIG = BACKEND / "alembic.ini"
EARLIEST_REVISION = "20261116_phase2_security"
PRE_UNIFIED_REVISION = "20261120_phase62_vidintel"
EXPECTED_TABLES = {
    "users",
    "jobs",
    "applications",
    "resumes",
    "matching_results",
    "candidate_scores",
    "video_introductions",
    "video_transcript_analyses",
    "video_evidence_scores",
    "unified_candidate_evaluations",
}
EXPECTED_PHASE2_TABLES = {
    "users",
    "jobs",
    "applications",
    "resumes",
    "account_setup_tokens",
    "revoked_tokens",
}


@dataclass
class MigrationDatabase:
    admin_url: URL
    admin_engine: Engine
    name: str
    target_url: URL
    target_engine: Engine
    connection: Connection
    created_by_this_run: bool


def _configured_url(name: str, *, default: str | None = None) -> URL | None:
    """Read a URL without ever echoing it; reject malformed configured URLs."""
    if name in os.environ:
        raw_value = os.environ[name]
    else:
        values = dotenv_values(ROOT / ".env")
        if name in values:
            raw_value = values[name]
        else:
            raw_value = default

    if raw_value is None:
        return None
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise pytest.UsageError(f"Configured {name} is empty or malformed; refusing migration tests.")
    try:
        url = make_url(raw_value)
    except Exception:
        raise pytest.UsageError(f"Configured {name} is malformed; refusing migration tests.") from None
    if url.get_backend_name() != "postgresql" or not url.database:
        raise pytest.UsageError(f"Configured {name} must be a PostgreSQL URL with a database name.")
    return url


def _admin_url() -> URL:
    raw_value = os.environ.get("MIGRATION_TEST_DATABASE_URL")
    if not raw_value:
        raise pytest.UsageError(
            "RUN_MIGRATION_TESTS=1 requires MIGRATION_TEST_DATABASE_URL in the process environment."
        )
    try:
        url = make_url(raw_value)
    except Exception:
        raise pytest.UsageError("MIGRATION_TEST_DATABASE_URL is malformed; refusing migration tests.") from None
    if url.get_backend_name() != "postgresql" or not url.database:
        raise pytest.UsageError(
            "MIGRATION_TEST_DATABASE_URL must be a PostgreSQL URL with a database name."
        )
    if "migration_test" not in url.database.lower():
        raise pytest.UsageError(
            "The administrative migration-test database name must contain 'migration_test'."
        )
    return url


def _server_identity(host: str, port_text: str) -> tuple[str, int]:
    if not host or any(character.isspace() for character in host):
        raise pytest.UsageError("Migration-test server policy contains an invalid host.")
    if not re.fullmatch(r"[1-9][0-9]{0,4}", port_text):
        raise pytest.UsageError("Migration-test server policy must include a strict numeric port.")
    port = int(port_text)
    if not 1 <= port <= 65535:
        raise pytest.UsageError("Migration-test server policy port is out of range.")
    try:
        address = ipaddress.ip_address(host)
        if isinstance(address, ipaddress.IPv6Address) and address.scope_id is not None:
            raise pytest.UsageError("Scoped IPv6 addresses are not accepted in migration-test server policy.")
        normalized_host = address.compressed
    except ValueError:
        try:
            normalized_host = host.encode("idna").decode("ascii").lower()
        except UnicodeError:
            raise pytest.UsageError("Migration-test server policy contains an invalid host.") from None
        if len(normalized_host) > 253:
            raise pytest.UsageError("Migration-test server hostname exceeds the DNS length limit.")
        labels = normalized_host.split(".")
        if any(
            not label
            or len(label) > 63
            or re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label) is None
            for label in labels
        ):
            raise pytest.UsageError("Migration-test server hostname contains an invalid DNS label.")
        # Do not reinterpret malformed dotted-quad IPv4 as a DNS name.
        if len(labels) == 4 and all(label.isdigit() for label in labels):
            raise pytest.UsageError("Migration-test server IPv4 address is invalid.")
    return normalized_host, port


def _allowed_server_identities() -> set[tuple[str, int]]:
    """Require an explicit host:port allowlist; never default to a server."""
    if "MIGRATION_TEST_ALLOWED_SERVERS" in os.environ:
        raw_value = os.environ["MIGRATION_TEST_ALLOWED_SERVERS"]
    else:
        raw_value = dotenv_values(ROOT / ".env").get("MIGRATION_TEST_ALLOWED_SERVERS")
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise pytest.UsageError(
            "Set MIGRATION_TEST_ALLOWED_SERVERS to an explicit comma-separated host:port allowlist."
        )

    identities = set()
    entries = raw_value.split(",")
    for entry in entries:
        entry = entry.strip()
        if entry.startswith("["):
            closing_bracket = entry.find("]")
            if closing_bracket < 0 or entry[closing_bracket + 1 : closing_bracket + 2] != ":":
                raise pytest.UsageError("MIGRATION_TEST_ALLOWED_SERVERS contains an invalid server entry.")
            host = entry[1:closing_bracket]
            port_text = entry[closing_bracket + 2 :]
        else:
            host, separator, port_text = entry.rpartition(":")
            if not separator or ":" in host:
                raise pytest.UsageError(
                    "IPv6 entries in MIGRATION_TEST_ALLOWED_SERVERS must use [address]:port form."
                )
        identities.add(_server_identity(host, port_text))
    if not identities:
        raise pytest.UsageError("MIGRATION_TEST_ALLOWED_SERVERS contains no usable server entries.")
    return identities


def _assert_admin_server_is_allowed(admin_url: URL) -> None:
    if not admin_url.host:
        raise pytest.UsageError(
            "Migration-test administrative URL must name a host; Unix-socket or service-only targets are ambiguous."
        )
    try:
        actual_port = admin_url.port if admin_url.port is not None else 5432
        actual_identity = _server_identity(admin_url.host, str(actual_port))
    except pytest.UsageError:
        raise pytest.UsageError("Migration-test administrative URL has an invalid server identity.") from None
    if actual_identity not in _allowed_server_identities():
        raise pytest.UsageError(
            "Migration-test administrative server is not in MIGRATION_TEST_ALLOWED_SERVERS; refusing."
        )


def _assert_database_names_are_protected(admin_url: URL) -> None:
    application_url = _configured_url(
        "DATABASE_URL", default="postgresql+psycopg://localhost:5432/intellihire"
    )
    normal_test_url = _configured_url("TEST_DATABASE_URL")
    for label, protected_url in (
        ("application", application_url),
        ("normal test", normal_test_url),
    ):
        if protected_url is not None and admin_url.database == protected_url.database:
            raise pytest.UsageError(
                f"Migration-test administrative database matches the configured {label} database; refusing."
            )


def _verify_current_database(connection: Connection, expected_name: str) -> None:
    actual_name = connection.execute(text("SELECT current_database()")).scalar_one()
    connection.rollback()
    if actual_name != expected_name:
        raise pytest.UsageError(
            "Connected PostgreSQL database name did not match the explicitly expected migration-test name."
        )


def _drop_owned_database(database: MigrationDatabase) -> None:
    if not database.created_by_this_run:
        return
    if not re.fullmatch(r"intellihire_migration_test_[a-f0-9]{32}", database.name):
        raise RuntimeError("Refusing cleanup because the database name is not the generated test name.")

    if not database.connection.closed:
        database.connection.close()
    database.target_engine.dispose()

    # Verify the administrative connection target again before terminating or
    # dropping anything. This only targets the UUID database owned by this run.
    with database.admin_engine.connect() as admin_connection:
        _verify_current_database(admin_connection, database.admin_url.database)
        admin_connection.execute(
            text(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = :database_name AND pid <> pg_backend_pid()"
            ),
            {"database_name": database.name},
        )
        admin_connection.execute(text(f'DROP DATABASE "{database.name}"'))


def _create_isolated_database() -> MigrationDatabase:
    # All configuration and collision validation occurs before create_engine
    # or any connection attempt.
    admin_url = _admin_url()
    _assert_admin_server_is_allowed(admin_url)
    _assert_database_names_are_protected(admin_url)

    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    database_name = f"intellihire_migration_test_{uuid.uuid4().hex}"
    assert re.fullmatch(r"intellihire_migration_test_[a-f0-9]{32}", database_name)
    created = False
    target_engine: Engine | None = None
    target_connection: Connection | None = None
    try:
        with admin_engine.connect() as admin_connection:
            _verify_current_database(admin_connection, admin_url.database)
            admin_connection.execute(
                text(f'CREATE DATABASE "{database_name}" TEMPLATE template0')
            )
            # Set ownership immediately after PostgreSQL confirms creation.
            created = True

        target_url = admin_url.set(database=database_name)
        target_engine = create_engine(target_url, pool_pre_ping=True)
        target_connection = target_engine.connect()
        _verify_current_database(target_connection, database_name)

        return MigrationDatabase(
            admin_url=admin_url,
            admin_engine=admin_engine,
            name=database_name,
            target_url=target_url,
            target_engine=target_engine,
            connection=target_connection,
            created_by_this_run=created,
        )
    except Exception:
        # If creation was confirmed but setup/target verification fails, clean
        # up this run's database. Never enumerate or remove older orphan DBs.
        if target_connection is not None and not target_connection.closed:
            target_connection.close()
        if target_engine is not None:
            target_engine.dispose()
        if created:
            partial = MigrationDatabase(
                admin_url=admin_url,
                admin_engine=admin_engine,
                name=database_name,
                target_url=admin_url.set(database=database_name),
                target_engine=target_engine or create_engine(admin_url),
                connection=target_connection or admin_engine.connect(),
                created_by_this_run=True,
            )
            try:
                _drop_owned_database(partial)
            finally:
                partial.admin_engine.dispose()
        else:
            admin_engine.dispose()
        raise


def _cleanup_database(database: MigrationDatabase) -> None:
    try:
        _drop_owned_database(database)
    finally:
        database.admin_engine.dispose()


@pytest.fixture
def migration_database():
    if os.getenv("RUN_MIGRATION_TESTS") != "1":
        pytest.skip("Set RUN_MIGRATION_TESTS=1 to opt in to isolated PostgreSQL migration tests.")
    database = _create_isolated_database()
    try:
        yield database
    finally:
        _cleanup_database(database)


def _run_alembic(database: MigrationDatabase, action: str, revision: str) -> None:
    _verify_current_database(database.connection, database.name)
    config = Config(str(ALEMBIC_CONFIG))
    config.attributes["connection"] = database.connection
    try:
        if action == "upgrade":
            command.upgrade(config, revision)
        elif action == "downgrade":
            command.downgrade(config, revision)
        else:
            raise ValueError(f"Unsupported migration test action: {action}")
    except Exception as exc:
        # The error includes no supplied URL; do not append connection details.
        raise AssertionError(f"Alembic {action} to {revision} failed ({type(exc).__name__}).") from None


def _expected_head() -> str:
    config = Config(str(ALEMBIC_CONFIG))
    return ScriptDirectory.from_config(config).get_current_head()


def _normalize_email_lower_expression(expression: str) -> str:
    """Normalize harmless PostgreSQL casts around the indexed email column.

    PostgreSQL may render ``lower(email)`` as ``lower(email::text)`` or
    ``lower((email)::character varying)`` in index metadata. Only those
    exact casts on the ``email`` identifier are removed; other expressions
    remain distinguishable and fail the schema assertion.
    """
    normalized = re.sub(r'[\s"]+', "", str(expression)).lower()
    normalized = re.sub(r"\(email\)::(?:text|charactervarying)", "email", normalized)
    return re.sub(
        r"(?<=\()email::(?:text|charactervarying)(?=\))",
        "email",
        normalized,
    )


def _assert_schema(database: MigrationDatabase) -> None:
    inspector = inspect(database.connection)
    tables = set(inspector.get_table_names())
    assert EXPECTED_TABLES <= tables

    expected_columns = {
        "users": {"id", "name", "email", "role", "password_hash"},
        "jobs": {"id", "recruiter_id", "title", "description", "structured_analysis"},
        "applications": {"id", "job_id", "candidate_id", "status"},
        "resumes": {"id", "candidate_id", "filename", "file_path", "structured_analysis"},
        "matching_results": {"application_id", "candidate_id", "job_id", "version_metadata"},
        "candidate_scores": {"id", "application_id", "scoring_version", "version_metadata"},
        "video_introductions": {"id", "candidate_id", "application_id", "storage_key", "is_active"},
        "video_transcript_analyses": {"id", "video_id", "analysis", "source_fingerprint"},
        "video_evidence_scores": {"id", "application_id", "video_id", "final_score"},
        "unified_candidate_evaluations": {"id", "application_id", "resume_score", "video_analysis_score", "overall_score"},
    }
    for table_name, required in expected_columns.items():
        actual = {column["name"] for column in inspector.get_columns(table_name)}
        assert required <= actual, f"{table_name} missing columns: {sorted(required - actual)}"

    unique_names = {
        table: {item.get("name") for item in inspector.get_unique_constraints(table)}
        for table in EXPECTED_TABLES
    }
    assert "uq_applications_job_candidate" in unique_names["applications"]
    assert "uq_resumes_candidate_id" in unique_names["resumes"]
    assert "uq_candidate_scores_application_version" in unique_names["candidate_scores"]
    assert "uq_video_transcript_analysis_inputs_version" in unique_names["video_transcript_analyses"]
    assert "uq_video_evidence_scores_application_version_source" in unique_names["video_evidence_scores"]
    assert "uq_unified_evaluation_application_version_source" in unique_names["unified_candidate_evaluations"]

    index_names = {
        table: {item.get("name") for item in inspector.get_indexes(table)}
        for table in EXPECTED_TABLES
    }
    assert "uq_users_email_lower" in index_names["users"]
    assert "uq_video_introductions_active_application" in index_names["video_introductions"]
    assert "ix_unified_evaluations_job_score" in index_names["unified_candidate_evaluations"]

    foreign_keys = {table: inspector.get_foreign_keys(table) for table in EXPECTED_TABLES}
    assert any(
        fk["referred_table"] == "jobs" and fk["constrained_columns"] == ["job_id"]
        for fk in foreign_keys["applications"]
    )
    assert any(
        fk["referred_table"] == "users" and fk["constrained_columns"] == ["candidate_id"]
        for fk in foreign_keys["applications"]
    )
    assert any(
        fk["referred_table"] == "applications" and fk.get("options", {}).get("ondelete") == "CASCADE"
        for fk in foreign_keys["unified_candidate_evaluations"]
    )
    assert any(
        fk["referred_table"] == "applications" and fk.get("options", {}).get("ondelete") == "CASCADE"
        for fk in foreign_keys["matching_results"]
    )
    assert any(
        fk["referred_table"] == "applications" and fk.get("options", {}).get("ondelete") == "CASCADE"
        for fk in foreign_keys["video_evidence_scores"]
    )
    assert any(
        fk["referred_table"] == "users"
        and fk["constrained_columns"] == ["recruiter_id"]
        and not fk.get("options", {}).get("ondelete")
        for fk in foreign_keys["jobs"]
    )
    assert any(
        fk["referred_table"] == "users"
        and fk["constrained_columns"] == ["candidate_id"]
        and not fk.get("options", {}).get("ondelete")
        for fk in foreign_keys["resumes"]
    )

    revision = database.connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
    database.connection.rollback()
    assert revision == _expected_head()


def _assert_phase2_schema(database: MigrationDatabase) -> None:
    inspector = inspect(database.connection)
    tables = set(inspector.get_table_names()) - {"alembic_version"}
    assert tables == EXPECTED_PHASE2_TABLES

    expected_columns = {
        "users": {
            "id": (sa.Integer, False, None, None),
            "name": (sa.String, False, None, None),
            "email": (sa.String, False, None, None),
            "role": (sa.String, False, None, None),
            "password_hash": (sa.String, True, 512, None),
        },
        "jobs": {
            "id": (sa.Integer, False, None, None),
            "recruiter_id": (sa.Integer, False, None, None),
            "title": (sa.String, False, None, None),
            "description": (sa.Text, False, None, None),
            "location": (sa.String, True, None, None),
            "created_at": (sa.DateTime, False, None, False),
        },
        "applications": {
            "id": (sa.Integer, False, None, None),
            "job_id": (sa.Integer, False, None, None),
            "candidate_id": (sa.Integer, False, None, None),
            "status": (sa.String, False, None, None),
            "applied_at": (sa.DateTime, False, None, False),
            "ats_score": (sa.Float, True, None, None),
            "semantic_score": (sa.Float, True, None, None),
            "combined_score": (sa.Float, True, None, None),
        },
        "resumes": {
            "id": (sa.Integer, False, None, None),
            "candidate_id": (sa.Integer, False, None, None),
            "filename": (sa.String, False, None, None),
            "file_path": (sa.String, False, None, None),
            "extracted_text": (sa.Text, True, None, None),
            "uploaded_at": (sa.DateTime, False, None, False),
        },
        "account_setup_tokens": {
            "id": (sa.Integer, False, None, None),
            "user_id": (sa.Integer, False, None, None),
            "token_hash": (sa.String, False, 64, None),
            "expires_at": (sa.DateTime, False, None, True),
            "used_at": (sa.DateTime, True, None, True),
        },
        "revoked_tokens": {
            "jti": (sa.String, False, 64, None),
            "expires_at": (sa.DateTime, False, None, True),
        },
    }
    for table_name, expected in expected_columns.items():
        actual = {column["name"]: column for column in inspector.get_columns(table_name)}
        assert set(actual) == set(expected), f"Unexpected columns in {table_name}"
        for column_name, (type_class, nullable, length, timezone) in expected.items():
            column = actual[column_name]
            if type_class is sa.String:
                assert isinstance(column["type"], sa.String) and not isinstance(column["type"], sa.Text)
                assert column["type"].length == length
            elif type_class is sa.Text:
                assert isinstance(column["type"], sa.Text)
            else:
                assert isinstance(column["type"], type_class)
            assert column["nullable"] is nullable
            if timezone is not None:
                assert column["type"].timezone is timezone
            if column_name in {"created_at", "status", "applied_at", "uploaded_at"}:
                assert column["default"] is None

    expected_primary_keys = {
        "users": ["id"], "jobs": ["id"], "applications": ["id"],
        "resumes": ["id"], "account_setup_tokens": ["id"],
        "revoked_tokens": ["jti"],
    }
    for table_name, columns in expected_primary_keys.items():
        assert inspector.get_pk_constraint(table_name).get("constrained_columns") == columns

    def fk_signature(item):
        options = item.get("options") or {}
        referred_schema = item.get("referred_schema")
        if referred_schema == inspector.default_schema_name:
            referred_schema = None
        return (
            tuple(item.get("constrained_columns") or ()),
            referred_schema,
            item.get("referred_table"),
            tuple(item.get("referred_columns") or ()),
            (options.get("ondelete") or "").upper() or None,
            (options.get("onupdate") or "").upper() or None,
        )

    expected_foreign_keys = {
        "users": set(),
        "jobs": {(('recruiter_id',), None, 'users', ('id',), None, None)},
        "applications": {
            (('job_id',), None, 'jobs', ('id',), None, None),
            (('candidate_id',), None, 'users', ('id',), None, None),
        },
        "resumes": {(('candidate_id',), None, 'users', ('id',), None, None)},
        "account_setup_tokens": {(('user_id',), None, 'users', ('id',), 'CASCADE', None)},
        "revoked_tokens": set(),
    }
    for table_name, expected in expected_foreign_keys.items():
        actual = {fk_signature(item) for item in inspector.get_foreign_keys(table_name)}
        assert actual == expected, f"Unexpected foreign keys for {table_name}: {actual}"

    expected_unique_columns = {
        "applications": {("job_id", "candidate_id")},
        "resumes": {("candidate_id",)},
        "account_setup_tokens": {("user_id",), ("token_hash",)},
    }
    for table_name, expected in expected_unique_columns.items():
        actual = {
            tuple(item.get("column_names") or ())
            for item in inspector.get_unique_constraints(table_name)
        }
        assert actual == expected, f"Unexpected unique constraints for {table_name}: {actual}"

    expected_indexes = {
        "users": {"ix_users_id", "ix_users_email", "uq_users_email_lower"},
        "jobs": {"ix_jobs_id"},
        "applications": {"ix_applications_id", "uq_applications_job_candidate"},
        "resumes": {"ix_resumes_id", "uq_resumes_candidate_id"},
        "account_setup_tokens": {
            "account_setup_tokens_user_id_key",
            "account_setup_tokens_token_hash_key",
        },
        "revoked_tokens": {"ix_revoked_tokens_expires_at"},
    }
    for table_name, names in expected_indexes.items():
        indexes = {item.get("name"): item for item in inspector.get_indexes(table_name)}
        assert set(indexes) == names, f"Unexpected indexes on {table_name}: {set(indexes)}"
        for name, index in indexes.items():
            options = index.get("dialect_options") or {}
            assert not options.get("postgresql_where")
            assert not index.get("where") and not index.get("predicate")
            if name == "uq_users_email_lower":
                assert index.get("unique") is True
                assert index.get("column_names") in (None, [None])
                expressions = index.get("expressions") or ()
                assert len(expressions) == 1
                assert _normalize_email_lower_expression(expressions[0]) == "lower(email)"
            elif name == "ix_users_email":
                assert index.get("unique") is True
                assert index.get("column_names") == ["email"]
            elif name == "ix_revoked_tokens_expires_at":
                assert index.get("unique") is False
                assert index.get("column_names") == ["expires_at"]
                expressions = index.get("expressions")
                assert expressions in (None, ["expires_at"])
            elif name == "uq_applications_job_candidate":
                assert index.get("duplicates_constraint") == name
                assert index.get("unique") is True
                assert index.get("column_names") == ["job_id", "candidate_id"]
            elif name == "uq_resumes_candidate_id":
                assert index.get("duplicates_constraint") == name
                assert index.get("unique") is True
                assert index.get("column_names") == ["candidate_id"]
            elif name in {
                "account_setup_tokens_user_id_key",
                "account_setup_tokens_token_hash_key",
            }:
                assert index.get("duplicates_constraint") == name
                assert index.get("unique") is True
                expected_column = "user_id" if name.endswith("user_id_key") else "token_hash"
                assert index.get("column_names") == [expected_column]
            else:
                assert index.get("unique") is False
                assert index.get("column_names") == ["id"]

    for table_name in EXPECTED_PHASE2_TABLES:
        assert inspector.get_check_constraints(table_name) == []

    revision = database.connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
    database.connection.rollback()
    assert revision == EARLIEST_REVISION


def _create_provisional_schema_and_rows(database: MigrationDatabase) -> dict[str, int]:
    """Create synthetic records against the archived ORM's provisional schema."""
    connection = database.connection
    statements = (
        "CREATE TABLE users (id SERIAL PRIMARY KEY, name VARCHAR NOT NULL, email VARCHAR NOT NULL, role VARCHAR NOT NULL)",
        "CREATE TABLE jobs (id SERIAL PRIMARY KEY, recruiter_id INTEGER NOT NULL REFERENCES users(id), title VARCHAR NOT NULL, description TEXT NOT NULL, location VARCHAR NULL, created_at TIMESTAMP WITHOUT TIME ZONE NOT NULL)",
        "CREATE TABLE applications (id SERIAL PRIMARY KEY, job_id INTEGER NOT NULL REFERENCES jobs(id), candidate_id INTEGER NOT NULL REFERENCES users(id), status VARCHAR NOT NULL, applied_at TIMESTAMP WITHOUT TIME ZONE NOT NULL, ats_score FLOAT NULL, semantic_score FLOAT NULL, combined_score FLOAT NULL)",
        "CREATE TABLE resumes (id SERIAL PRIMARY KEY, candidate_id INTEGER NOT NULL REFERENCES users(id), filename VARCHAR NOT NULL, file_path VARCHAR NOT NULL, extracted_text TEXT NULL, uploaded_at TIMESTAMP WITHOUT TIME ZONE NOT NULL)",
        "CREATE INDEX ix_users_id ON users (id)",
        "CREATE UNIQUE INDEX ix_users_email ON users (email)",
        "CREATE INDEX ix_jobs_id ON jobs (id)",
        "CREATE INDEX ix_applications_id ON applications (id)",
        "CREATE INDEX ix_resumes_id ON resumes (id)",
    )
    for statement in statements:
        connection.execute(text(statement))

    recruiter_id = connection.execute(
        text("INSERT INTO users (name, email, role) VALUES ('Migration Recruiter', 'migration-recruiter@example.test', 'recruiter') RETURNING id")
    ).scalar_one()
    candidate_id = connection.execute(
        text("INSERT INTO users (name, email, role) VALUES ('Migration Candidate', 'migration-candidate@example.test', 'candidate') RETURNING id")
    ).scalar_one()
    job_id = connection.execute(
        text("INSERT INTO jobs (recruiter_id, title, description, location, created_at) VALUES (:recruiter_id, 'Synthetic role', 'Synthetic description', NULL, CURRENT_TIMESTAMP) RETURNING id"),
        {"recruiter_id": recruiter_id},
    ).scalar_one()
    application_id = connection.execute(
        text("INSERT INTO applications (job_id, candidate_id, status, applied_at) VALUES (:job_id, :candidate_id, 'applied', CURRENT_TIMESTAMP) RETURNING id"),
        {"job_id": job_id, "candidate_id": candidate_id},
    ).scalar_one()
    resume_id = connection.execute(
        text("INSERT INTO resumes (candidate_id, filename, file_path, extracted_text, uploaded_at) VALUES (:candidate_id, 'synthetic.pdf', 'test-only-key', 'synthetic test content', CURRENT_TIMESTAMP) RETURNING id"),
        {"candidate_id": candidate_id},
    ).scalar_one()
    connection.commit()
    return {
        "recruiter_id": recruiter_id,
        "candidate_id": candidate_id,
        "user_id": candidate_id,
        "job_id": job_id,
        "application_id": application_id,
        "resume_id": resume_id,
    }


def _insert_synthetic_candidate_score(database: MigrationDatabase, ids: dict[str, int]) -> int:
    return database.connection.execute(
        text(
            "INSERT INTO candidate_scores ("
            "application_id, candidate_id, job_id, overall_score, components, weights, "
            "contributions, available_components, unavailable_components, ats_breakdown, "
            "experience_analysis, strengths, skill_gaps, verification_items, evidence, warnings, "
            "analysis_status, scoring_version, source_fingerprint, created_at, calculated_at"
            ") VALUES ("
            ":application_id, :candidate_id, :job_id, 72.5, '{}'::jsonb, '{}'::jsonb, "
            "'{}'::jsonb, '[]'::jsonb, '[]'::jsonb, '{}'::jsonb, '{}'::jsonb, '[]'::jsonb, "
            "'[]'::jsonb, '[]'::jsonb, '{}'::jsonb, '[]'::jsonb, 'completed', "
            "'migration-test-v1', :fingerprint, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP"
            ") RETURNING id"
        ),
        {
            "application_id": ids["application_id"],
            "candidate_id": ids["candidate_id"],
            "job_id": ids["job_id"],
            "fingerprint": "a" * 64,
        },
    ).scalar_one()


def test_fresh_postgresql_upgrade_reaches_head_and_has_expected_schema(migration_database):
    _run_alembic(migration_database, "upgrade", "head")
    _assert_schema(migration_database)


def test_fresh_root_revision_creates_only_provisional_and_phase2_schema(migration_database):
    _run_alembic(migration_database, "upgrade", EARLIEST_REVISION)
    _assert_phase2_schema(migration_database)


def test_incomplete_existing_schema_is_rejected(migration_database):
    migration_database.connection.execute(text("CREATE TABLE users (id INTEGER PRIMARY KEY)"))
    migration_database.connection.commit()
    config = Config(str(ALEMBIC_CONFIG))
    config.attributes["connection"] = migration_database.connection
    with pytest.raises(RuntimeError, match="incomplete existing schema"):
        command.upgrade(config, EARLIEST_REVISION)


@pytest.mark.parametrize("duplicate_kind", ["email", "application", "resume"])
def test_phase2_duplicate_preflight_preserves_existing_rows(migration_database, duplicate_kind):
    ids = _create_provisional_schema_and_rows(migration_database)
    connection = migration_database.connection
    if duplicate_kind == "email":
        connection.execute(
            text("INSERT INTO users (name, email, role) VALUES ('Duplicate', 'MIGRATION-CANDIDATE@example.test', 'candidate')")
        )
        duplicate_count = 3
    elif duplicate_kind == "application":
        connection.execute(
            text("INSERT INTO applications (job_id, candidate_id, status, applied_at) VALUES (:job_id, :candidate_id, 'applied', CURRENT_TIMESTAMP)"),
            {"job_id": ids["job_id"], "candidate_id": ids["candidate_id"]},
        )
        duplicate_count = 2
    else:
        connection.execute(
            text("INSERT INTO resumes (candidate_id, filename, file_path, uploaded_at) VALUES (:candidate_id, 'duplicate.pdf', 'second-test-key', CURRENT_TIMESTAMP)"),
            {"candidate_id": ids["candidate_id"]},
        )
        duplicate_count = 2
    connection.commit()

    config = Config(str(ALEMBIC_CONFIG))
    config.attributes["connection"] = connection
    with pytest.raises(RuntimeError, match="found 1"):
        command.upgrade(config, EARLIEST_REVISION)
    connection.rollback()

    if duplicate_kind == "email":
        assert connection.execute(text("SELECT count(*) FROM users")).scalar_one() == duplicate_count
        assert set(connection.execute(text("SELECT email FROM users")).scalars()) == {
            "migration-recruiter@example.test",
            "migration-candidate@example.test",
            "MIGRATION-CANDIDATE@example.test",
        }
    elif duplicate_kind == "application":
        assert connection.execute(
            text("SELECT count(*) FROM applications WHERE job_id=:job_id AND candidate_id=:candidate_id"),
            {"job_id": ids["job_id"], "candidate_id": ids["candidate_id"]},
        ).scalar_one() == duplicate_count
        assert connection.execute(
            text("SELECT count(*) FROM applications WHERE status='applied'"),
        ).scalar_one() == duplicate_count
    else:
        assert connection.execute(
            text("SELECT count(*) FROM resumes WHERE candidate_id=:candidate_id"),
            {"candidate_id": ids["candidate_id"]},
        ).scalar_one() == duplicate_count
        assert set(connection.execute(
            text("SELECT filename FROM resumes WHERE candidate_id=:candidate_id"),
            {"candidate_id": ids["candidate_id"]},
        ).scalars()) == {"synthetic.pdf", "duplicate.pdf"}

    assert "password_hash" not in {
        item["name"] for item in inspect(connection).get_columns("users")
    }
    assert not {"account_setup_tokens", "revoked_tokens"} & set(
        inspect(connection).get_table_names()
    )
    assert "uq_users_email_lower" not in {
        item.get("name") for item in inspect(connection).get_indexes("users")
    }
    assert "uq_applications_job_candidate" not in {
        item.get("name") for item in inspect(connection).get_unique_constraints("applications")
    }
    assert "uq_resumes_candidate_id" not in {
        item.get("name") for item in inspect(connection).get_unique_constraints("resumes")
    }
    connection.rollback()


def test_provisional_historical_records_survive_upgrade_from_earliest_revision(migration_database):
    # This validates the provisional archived-model schema path only; it does
    # not prove that a historical PostgreSQL database had this physical schema.
    original_ids = _create_provisional_schema_and_rows(migration_database)
    _run_alembic(migration_database, "upgrade", "20261116_phase5_verify")
    original_ids["score_id"] = _insert_synthetic_candidate_score(migration_database, original_ids)
    migration_database.connection.commit()
    _run_alembic(migration_database, "upgrade", "head")

    connection = migration_database.connection
    assert connection.execute(
        text("SELECT count(*) FROM users WHERE id=:id AND email=:email"),
        {"id": original_ids["user_id"], "email": "migration-candidate@example.test"},
    ).scalar_one() == 1
    assert connection.execute(
        text("SELECT count(*) FROM jobs WHERE id=:id"), {"id": original_ids["job_id"]}
    ).scalar_one() == 1
    assert connection.execute(
        text("SELECT count(*) FROM applications WHERE id=:id"), {"id": original_ids["application_id"]}
    ).scalar_one() == 1
    assert connection.execute(
        text("SELECT count(*) FROM resumes WHERE id=:id"), {"id": original_ids["resume_id"]}
    ).scalar_one() == 1
    assert connection.execute(
        text("SELECT overall_score FROM candidate_scores WHERE id=:id"),
        {"id": original_ids["score_id"]},
    ).scalar_one() == 72.5
    connection.rollback()


def test_supported_empty_video_score_downgrade_and_reupgrade(migration_database):
    _run_alembic(migration_database, "upgrade", "head")
    _run_alembic(migration_database, "downgrade", PRE_UNIFIED_REVISION)
    assert "video_evidence_scores" not in inspect(migration_database.connection).get_table_names()
    assert "video_introductions" in inspect(migration_database.connection).get_table_names()
    migration_database.connection.rollback()
    _run_alembic(migration_database, "upgrade", "head")
    _assert_schema(migration_database)


@pytest.mark.parametrize(
    "expression",
    [
        "lower(email)",
        "lower(email::text)",
        "lower((email)::text)",
        ' LOWER ( ( "email" ) :: CHARACTER VARYING ) ',
    ],
)
def test_email_lower_index_expression_normalizes_postgres_casts(expression):
    assert _normalize_email_lower_expression(expression) == "lower(email)"


@pytest.mark.parametrize(
    "expression",
    [
        "lower(username::text)",
        "lower(email::integer)",
        "upper(email::text)",
        "lower(email::text || '')",
    ],
)
def test_email_lower_index_expression_rejects_other_expressions(expression):
    assert _normalize_email_lower_expression(expression) != "lower(email)"


def test_normal_application_engine_and_session_factory_initialize_lazily(monkeypatch):
    import importlib

    previous_app_modules = _snapshot_app_modules()
    monkeypatch.syspath_prepend(str(BACKEND))
    try:
        database = importlib.import_module("app.database")
        fake_engine = object()
        create_calls = []
        monkeypatch.setattr(database, "_engine", None)
        monkeypatch.setattr(database.SessionLocal, "_factory", None)
        monkeypatch.setattr(database.SessionLocal, "_options", dict(database.SessionLocal._options))
        monkeypatch.setattr(
            database,
            "create_engine",
            lambda url: create_calls.append(url) or fake_engine,
        )

        session = database.SessionLocal()
        try:
            assert session.bind is fake_engine
            assert create_calls == [database.DATABASE_URL]
            assert database.get_engine() is fake_engine
            assert len(create_calls) == 1
            from app.database import engine as legacy_engine

            assert legacy_engine is fake_engine
            assert database.SessionLocal.kw["bind"] is fake_engine
            assert database.SessionLocal.class_ is type(session)
            database.SessionLocal.configure(autoflush=True)
            assert database.SessionLocal.kw["autoflush"] is True
            with pytest.raises(ValueError):
                database.SessionLocal.configure(bind=None)
        finally:
            session.close()
    finally:
        _restore_app_modules(previous_app_modules)


def test_concurrent_engine_requests_create_one_shared_engine(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import importlib
    from threading import Lock
    import time

    previous_app_modules = _snapshot_app_modules()
    monkeypatch.syspath_prepend(str(BACKEND))
    try:
        database = importlib.import_module("app.database")
        fake_engine = object()
        calls = []
        calls_lock = Lock()
        monkeypatch.setattr(database, "_engine", None)

        def build_engine(url):
            with calls_lock:
                calls.append(url)
            time.sleep(0.01)
            return fake_engine

        monkeypatch.setattr(database, "create_engine", build_engine)
        with ThreadPoolExecutor(max_workers=8) as executor:
            engines = list(executor.map(lambda _index: database.get_engine(), range(16)))

        assert len(calls) == 1
        assert all(engine is fake_engine for engine in engines)
    finally:
        _restore_app_modules(previous_app_modules)


_MISSING_MODULE_ATTRIBUTE = object()


def _snapshot_app_modules():
    modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "app" or name.startswith("app.")
    }
    package_attributes = {}
    for name in modules:
        if "." not in name:
            continue
        parent_name, attribute_name = name.rsplit(".", 1)
        parent = modules.get(parent_name)
        if parent is not None:
            package_attributes[(parent_name, attribute_name)] = getattr(
                parent, attribute_name, _MISSING_MODULE_ATTRIBUTE
            )
    return modules, package_attributes


def _restore_app_modules(previous_modules):
    previous_sys_modules, previous_package_attributes = previous_modules
    for name in tuple(sys.modules):
        if (name == "app" or name.startswith("app.")) and name not in previous_sys_modules:
            sys.modules.pop(name, None)
    for name, module in previous_sys_modules.items():
        sys.modules[name] = module
    for (parent_name, attribute_name), previous_value in previous_package_attributes.items():
        parent = previous_sys_modules[parent_name]
        if previous_value is _MISSING_MODULE_ATTRIBUTE:
            vars(parent).pop(attribute_name, None)
        else:
            setattr(parent, attribute_name, previous_value)
    current_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "app" or name.startswith("app.")
    }
    current_package_attributes = {}
    for name in current_modules:
        if "." not in name:
            continue
        parent_name, attribute_name = name.rsplit(".", 1)
        parent = current_modules.get(parent_name)
        if parent is not None:
            current_package_attributes[(parent_name, attribute_name)] = getattr(
                parent, attribute_name, _MISSING_MODULE_ATTRIBUTE
            )
    return (
        current_modules == previous_sys_modules
        and current_package_attributes == previous_package_attributes
    )


def _run_env_with_fake_context(
    monkeypatch,
    connection,
    *,
    migration_error=None,
    import_error=False,
    database_hook=None,
):
    class FakeConfig:
        config_file_name = None

        def __init__(self):
            self.attributes = {"connection": connection}

    configured = {}
    state = {"migration_calls": 0}

    @contextmanager
    def transaction():
        yield

    def run_migrations():
        state["migration_calls"] += 1
        if migration_error is not None:
            raise migration_error

    fake_context = SimpleNamespace(
        config=FakeConfig(),
        is_offline_mode=lambda: False,
        configure=lambda **kwargs: configured.update(kwargs),
        begin_transaction=transaction,
        run_migrations=run_migrations,
    )
    monkeypatch.setattr(alembic_package, "context", fake_context, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.syspath_prepend(str(BACKEND))

    import importlib
    import builtins

    previous_app_modules = _snapshot_app_modules()
    database_module = None
    initial_engine = None
    original_import = builtins.__import__
    result = None
    error = None
    try:
        database_module = importlib.import_module("app.database")
        initial_engine = database_module._engine
        if database_hook is not None:
            database_hook(database_module)
        if import_error:
            def failing_import(name, globals=None, locals=None, fromlist=(), level=0):
                if name == "app" and "models" in (fromlist or ()):
                    raise ImportError("synthetic model import failure")
                return original_import(name, globals, locals, fromlist, level)

            monkeypatch.setattr(builtins, "__import__", failing_import)
        result = runpy.run_path(str(BACKEND / "migrations" / "env.py"))
    except Exception as exc:  # captured so state can be checked after failure
        error = exc
    finally:
        modules_restored = _restore_app_modules(previous_app_modules)
    return result, error, configured, state, database_module, initial_engine, modules_restored


def test_external_connection_is_used_without_creating_an_application_engine(monkeypatch):
    def prohibit_engine_creation(database_module):
        assert database_module._engine is None

        def fail_if_engine_is_created(*_args):
            raise AssertionError("engine creation attempted")

        monkeypatch.setattr(database_module, "create_engine", fail_if_engine_is_created)

    connection = SimpleNamespace(engine=SimpleNamespace(url="postgresql://isolated"))
    result = _run_env_with_fake_context(monkeypatch, connection, database_hook=prohibit_engine_creation)
    _, error, configured, state, database_module, initial_engine, modules_restored = result

    assert error is None
    assert configured["connection"] is connection
    assert state["migration_calls"] == 1
    assert database_module._engine is initial_engine
    assert modules_restored


def test_import_failure_preserves_database_state_and_original_exception(monkeypatch):
    connection = SimpleNamespace(engine=SimpleNamespace(url="postgresql://isolated"))
    _, error, _, _, database_module, initial_engine, modules_restored = _run_env_with_fake_context(
        monkeypatch, connection, import_error=True
    )

    assert isinstance(error, ImportError)
    assert str(error) == "synthetic model import failure"
    assert database_module._engine is initial_engine
    assert callable(database_module.SessionLocal)
    assert modules_restored


def test_migration_failure_does_not_change_application_engine_state(monkeypatch):
    connection = SimpleNamespace(engine=SimpleNamespace(url="postgresql://isolated"))
    _, error, configured, state, database_module, initial_engine, modules_restored = _run_env_with_fake_context(
        monkeypatch, connection, migration_error=RuntimeError("synthetic migration failure")
    )

    assert isinstance(error, RuntimeError)
    assert str(error) == "synthetic migration failure"
    assert configured["connection"] is connection
    assert state["migration_calls"] == 1
    assert database_module._engine is initial_engine
    assert modules_restored


def test_test_helper_restores_modules_after_success_and_exception(monkeypatch):
    connection = SimpleNamespace(engine=SimpleNamespace(url="postgresql://isolated"))
    previous_modules = _snapshot_app_modules()
    _run_env_with_fake_context(monkeypatch, connection)
    assert _snapshot_app_modules() == previous_modules

    _, error, _, _, _, _, modules_restored = _run_env_with_fake_context(
        monkeypatch,
        connection,
        migration_error=RuntimeError("synthetic failure"),
    )
    assert isinstance(error, RuntimeError)
    assert modules_restored
    assert _snapshot_app_modules() == previous_modules


def test_migration_test_configuration_fails_closed_without_connecting(monkeypatch):
    monkeypatch.delenv("MIGRATION_TEST_DATABASE_URL", raising=False)
    monkeypatch.setattr(sys.modules[__name__], "create_engine", lambda *_: pytest.fail("engine created"))
    with pytest.raises(pytest.UsageError):
        _create_isolated_database()

    monkeypatch.setenv("DATABASE_URL", "malformed-url")
    monkeypatch.setenv(
        "MIGRATION_TEST_DATABASE_URL",
        "postgresql://localhost/intellihire_migration_test_admin",
    )
    admin_url = make_url("postgresql://localhost/intellihire_migration_test_admin")
    with pytest.raises(pytest.UsageError):
        _assert_database_names_are_protected(admin_url)


def test_migration_test_admin_server_requires_explicit_allowlist(monkeypatch):
    admin_url = make_url("postgresql://localhost:5432/intellihire_migration_test_admin")
    monkeypatch.delenv("MIGRATION_TEST_ALLOWED_SERVERS", raising=False)
    monkeypatch.setattr(sys.modules[__name__], "dotenv_values", lambda _path: {})
    with pytest.raises(pytest.UsageError):
        _assert_admin_server_is_allowed(admin_url)

    monkeypatch.setenv("MIGRATION_TEST_ALLOWED_SERVERS", "127.0.0.1:5432")
    with pytest.raises(pytest.UsageError):
        _assert_admin_server_is_allowed(admin_url)

    monkeypatch.setenv("MIGRATION_TEST_ALLOWED_SERVERS", "localhost:5432")
    _assert_admin_server_is_allowed(admin_url)


@pytest.mark.parametrize(
    ("host", "port_text", "expected"),
    [
        ("localhost", "5432", ("localhost", 5432)),
        ("EXAMPLE.COM", "5432", ("example.com", 5432)),
        ("127.0.0.1", "5432", ("127.0.0.1", 5432)),
        ("::1", "5432", ("::1", 5432)),
        ("a" * 63 + ".example", "5432", ("a" * 63 + ".example", 5432)),
    ],
)
def test_server_identity_accepts_valid_dns_and_ip(host, port_text, expected):
    assert _server_identity(host, port_text) == expected


@pytest.mark.parametrize(
    ("host", "port_text"),
    [
        ("bad_host", "5432"),
        ("a..b", "5432"),
        (".example", "5432"),
        ("example.", "5432"),
        ("-bad.example", "5432"),
        ("bad-.example", "5432"),
        ("bad/name", "5432"),
        ("a" * 64 + ".example", "5432"),
        ("a." * 127 + "a", "5432"),
        ("999.1.1.1", "5432"),
        ("localhost", "0"),
        ("localhost", "+5432"),
        ("localhost", "05432"),
        ("localhost", "65536"),
        ("localhost", " 5432"),
    ],
)
def test_server_identity_rejects_invalid_dns_ip_and_port(host, port_text):
    with pytest.raises(pytest.UsageError):
        _server_identity(host, port_text)


def test_server_allowlist_handles_default_port_and_bracketed_ipv6(monkeypatch):
    monkeypatch.setenv("MIGRATION_TEST_ALLOWED_SERVERS", "localhost:5432,[::1]:5432")
    _assert_admin_server_is_allowed(make_url("postgresql://localhost/migration_test_admin"))
    _assert_admin_server_is_allowed(make_url("postgresql://[0:0:0:0:0:0:0:1]/migration_test_admin"))

    monkeypatch.setenv("MIGRATION_TEST_ALLOWED_SERVERS", "localhost:5432")
    with pytest.raises(pytest.UsageError):
        _assert_admin_server_is_allowed(make_url("postgresql://localhost:0/migration_test_admin"))


@pytest.mark.parametrize(
    "allowlist",
    ["", "localhost", "localhost:0", "localhost:65536", "localhost:+5432", "[::1:5432", "localhost:5432,"],
)
def test_malformed_server_allowlist_entries_fail_closed(monkeypatch, allowlist):
    monkeypatch.setenv("MIGRATION_TEST_ALLOWED_SERVERS", allowlist)
    with pytest.raises(pytest.UsageError):
        _allowed_server_identities()


def test_unsafe_admin_server_is_rejected_before_engine_creation(monkeypatch):
    monkeypatch.setenv(
        "MIGRATION_TEST_DATABASE_URL",
        "postgresql://localhost/intellihire_migration_test_admin",
    )
    monkeypatch.setenv("MIGRATION_TEST_ALLOWED_SERVERS", "test-db.internal:5432")
    monkeypatch.setattr(sys.modules[__name__], "create_engine", lambda *_: pytest.fail("engine created"))
    with pytest.raises(pytest.UsageError):
        _create_isolated_database()


def test_migration_test_admin_url_rejects_configured_database_collisions(monkeypatch):
    admin_url = make_url("postgresql://localhost/intellihire_migration_test_admin")
    monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/intellihire_migration_test_admin")
    with pytest.raises(pytest.UsageError):
        _assert_database_names_are_protected(admin_url)

    monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/intellihire")
    monkeypatch.setenv("TEST_DATABASE_URL", "postgresql://localhost/intellihire_migration_test_admin")
    with pytest.raises(pytest.UsageError):
        _assert_database_names_are_protected(admin_url)
