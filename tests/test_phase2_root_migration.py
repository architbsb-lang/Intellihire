"""Offline tests for the explicit Phase 2 root migration DDL and validation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa


ROOT = Path(__file__).resolve().parents[1]
MIGRATION_PATH = ROOT / "backend" / "migrations" / "versions" / "20261116_phase2_security.py"
SPEC = importlib.util.spec_from_file_location("phase2_root_migration_under_test", MIGRATION_PATH)
assert SPEC is not None and SPEC.loader is not None
MIGRATION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MIGRATION)


class _Result:
    def __init__(self, value=0):
        self.value = value

    def scalar_one(self):
        return self.value


class _Bind:
    def __init__(self, duplicate_case=None):
        self.duplicate_case = duplicate_case

    def execute(self, statement):
        query = str(statement)
        if self.duplicate_case == "email" and "lower(email)" in query:
            return _Result(1)
        if self.duplicate_case == "application" and "job_id, candidate_id" in query:
            return _Result(1)
        if self.duplicate_case == "resume" and "GROUP BY candidate_id" in query:
            return _Result(1)
        return _Result()


class _SchemaState:
    def __init__(self):
        self.tables = {}
        self.rows = []


class _Inspector:
    def __init__(self, state):
        self.state = state

    def get_table_names(self):
        return list(self.state.tables)

    def get_columns(self, table_name):
        return [
            {
                "name": column.name,
                "type": column.type,
                "nullable": column.nullable,
            }
            for column in self.state.tables[table_name]["columns"].values()
        ]

    def get_pk_constraint(self, table_name):
        columns = [
            name
            for name, column in self.state.tables[table_name]["columns"].items()
            if column.primary_key
        ]
        return {"constrained_columns": columns}

    def get_foreign_keys(self, table_name):
        result = list(self.state.tables[table_name]["foreign_keys"])
        for column in self.state.tables[table_name]["columns"].values():
            for foreign_key in column.foreign_keys:
                referred_table, referred_column = foreign_key.target_fullname.split(".", 1)
                result.append(
                    {
                        "constrained_columns": [column.name],
                        "referred_table": referred_table,
                        "referred_columns": [referred_column],
                        "options": {"ondelete": foreign_key.ondelete} if foreign_key.ondelete else {},
                    }
                )
        return result

    def get_indexes(self, table_name):
        return list(self.state.tables[table_name]["indexes"].values())

    def get_unique_constraints(self, table_name):
        table = self.state.tables[table_name]
        constraints = list(table["unique_constraints"].values())
        for name, column in table["columns"].items():
            if column.unique:
                constraints.append({"name": None, "column_names": [name]})
        return constraints


class _Operations:
    def __init__(self, state, duplicate_case=None):
        self.state = state
        self.bind = _Bind(duplicate_case)

    def get_bind(self):
        return self.bind

    def create_table(self, table_name, *items):
        if table_name in self.state.tables:
            raise AssertionError(f"duplicate table creation: {table_name}")
        columns = {item.name: item for item in items if isinstance(item, sa.Column)}
        unique_constraints = {}
        foreign_keys = []
        for item in items:
            if isinstance(item, sa.UniqueConstraint):
                unique_constraints[item.name] = {
                    "name": item.name,
                    "column_names": [column.name for column in item.columns],
                }
            if isinstance(item, sa.ForeignKeyConstraint):
                local_columns = list(item.column_keys)
                for local_column, foreign_key in zip(local_columns, item.elements):
                    referred_table, referred_column = foreign_key.target_fullname.split(".", 1)
                    foreign_keys.append(
                        {
                            "constrained_columns": [local_column],
                            "referred_table": referred_table,
                            "referred_columns": [referred_column],
                            "options": {"ondelete": foreign_key.ondelete} if foreign_key.ondelete else {},
                        }
                    )
        self.state.tables[table_name] = {
            "columns": columns,
            "indexes": {},
            "unique_constraints": unique_constraints,
            "foreign_keys": foreign_keys,
        }

    def create_index(self, name, table_name, columns, unique=False, **_kwargs):
        column_names = [None if not isinstance(column, str) else column for column in columns]
        self.state.tables[table_name]["indexes"][name] = {
            "name": name,
            "column_names": column_names,
            "expressions": [str(column) for column in columns],
            "unique": unique,
            "dialect_options": {"postgresql_where": None},
        }

    def add_column(self, table_name, column):
        self.state.tables[table_name]["columns"][column.name] = column

    def create_unique_constraint(self, name, table_name, columns):
        self.state.tables[table_name]["unique_constraints"][name] = {
            "name": name,
            "column_names": list(columns),
        }

    def create_foreign_key(self, *_args, **_kwargs):
        raise AssertionError("Phase 2 root must not add or rewrite legacy foreign keys")

    def create_table_names(self):
        return set(self.state.tables)


def _run_upgrade(monkeypatch, state, duplicate_case=None):
    operations = _Operations(state, duplicate_case)
    monkeypatch.setattr(MIGRATION, "op", operations)
    monkeypatch.setattr(MIGRATION, "inspect", lambda _bind: _Inspector(state))
    MIGRATION.upgrade()
    return operations


def _create_baseline_state(monkeypatch):
    state = _SchemaState()
    operations = _Operations(state)
    monkeypatch.setattr(MIGRATION, "op", operations)
    MIGRATION._create_provisional_legacy_tables()
    return state


def test_fresh_root_creates_only_provisional_and_phase2_objects(monkeypatch):
    state = _SchemaState()
    _run_upgrade(monkeypatch, state)
    # Re-applying against the resulting shape exercises validation of existing
    # Phase 2 objects without connecting to a database.
    _run_upgrade(monkeypatch, state)

    assert set(state.tables) == {
        "users",
        "jobs",
        "applications",
        "resumes",
        "account_setup_tokens",
        "revoked_tokens",
    }
    assert "password_hash" in state.tables["users"]["columns"]
    assert "structured_analysis" not in state.tables["jobs"]["columns"]
    assert "structured_analysis" not in state.tables["resumes"]["columns"]
    assert {
        "matching_results",
        "candidate_scores",
        "video_introductions",
        "video_transcript_analyses",
        "video_evidence_scores",
        "unified_candidate_evaluations",
    }.isdisjoint(state.tables)

    assert state.tables["users"]["indexes"]["ix_users_email"]["unique"] is True
    assert state.tables["users"]["indexes"]["uq_users_email_lower"]["unique"] is True
    assert state.tables["applications"]["unique_constraints"][
        "uq_applications_job_candidate"
    ]["column_names"] == ["job_id", "candidate_id"]
    assert state.tables["resumes"]["unique_constraints"][
        "uq_resumes_candidate_id"
    ]["column_names"] == ["candidate_id"]


def test_incomplete_existing_schema_fails_before_any_schema_change(monkeypatch):
    state = _SchemaState()
    state.tables["users"] = {"columns": {}, "indexes": {}, "unique_constraints": {}}
    operations = _Operations(state)
    monkeypatch.setattr(MIGRATION, "op", operations)
    monkeypatch.setattr(MIGRATION, "inspect", lambda _bind: _Inspector(state))

    with pytest.raises(RuntimeError, match="incomplete existing schema"):
        MIGRATION.upgrade()

    assert set(state.tables) == {"users"}


def test_incompatible_existing_legacy_columns_fail_before_phase2_changes(monkeypatch):
    state = _create_baseline_state(monkeypatch)
    del state.tables["jobs"]["columns"]["description"]
    operations = _Operations(state)
    monkeypatch.setattr(MIGRATION, "op", operations)
    monkeypatch.setattr(MIGRATION, "inspect", lambda _bind: _Inspector(state))

    with pytest.raises(RuntimeError, match="incompatible column set"):
        MIGRATION.upgrade()

    assert "password_hash" not in state.tables["users"]["columns"]
    assert "account_setup_tokens" not in state.tables


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("wrong_type", "incompatible type"),
        ("wrong_nullability", "incompatible nullability"),
        ("wrong_primary_key", "primary key"),
        ("wrong_foreign_key", "foreign-key relationships"),
        ("unexpected_table", "unexpected tables"),
        ("unexpected_column", "incompatible column set"),
    ],
)
def test_existing_schema_structural_mismatches_fail_before_phase2_changes(
    monkeypatch, mutation, message
):
    state = _create_baseline_state(monkeypatch)
    if mutation == "wrong_type":
        state.tables["jobs"]["columns"]["title"].type = sa.Integer()
    elif mutation == "wrong_nullability":
        state.tables["jobs"]["columns"]["description"].nullable = True
    elif mutation == "wrong_primary_key":
        state.tables["jobs"]["columns"]["id"].primary_key = False
    elif mutation == "wrong_foreign_key":
        state.tables["jobs"]["columns"]["recruiter_id"].foreign_keys.clear()
    elif mutation == "unexpected_table":
        state.tables["unrelated"] = {
            "columns": {}, "indexes": {}, "unique_constraints": {}, "foreign_keys": []
        }
    elif mutation == "unexpected_column":
        state.tables["jobs"]["columns"]["unreviewed"] = sa.Column(
            "unreviewed", sa.String(), nullable=True
        )

    with pytest.raises(RuntimeError, match=message):
        _run_upgrade(monkeypatch, state)

    assert "password_hash" not in state.tables["users"]["columns"]
    assert "account_setup_tokens" not in state.tables


@pytest.mark.parametrize("duplicate_case", ["email", "application", "resume"])
def test_duplicate_legacy_values_fail_before_phase2_constraints_and_preserve_rows(
    monkeypatch, duplicate_case
):
    state = _create_baseline_state(monkeypatch)
    state.rows = [
        ("synthetic-existing-row", duplicate_case, 1),
        ("synthetic-duplicate-row", duplicate_case, 2),
    ]
    original_rows = list(state.rows)

    with pytest.raises(RuntimeError, match="found 1"):
        _run_upgrade(monkeypatch, state, duplicate_case=duplicate_case)

    assert state.rows == original_rows
    assert "password_hash" not in state.tables["users"]["columns"]
    assert "account_setup_tokens" not in state.tables
    assert "uq_applications_job_candidate" not in state.tables["applications"]["unique_constraints"]
    assert "uq_resumes_candidate_id" not in state.tables["resumes"]["unique_constraints"]


def test_email_lower_index_validation_requires_exact_non_partial_unique_expression():
    valid = {
        "unique": True,
        "column_names": [None],
        "expressions": ["lower(email)"],
        "dialect_options": {"postgresql_where": None},
    }
    MIGRATION._validate_email_lower_index(valid)
    MIGRATION._validate_email_lower_index(
        {**valid, "expressions": ["lower((email)::text)"]}
    )

    malformed = [
        {**valid, "unique": False},
        {**valid, "expressions": ["lower(email), role"]},
        {**valid, "expressions": ["lower(email)", "role"]},
        {**valid, "column_names": ["email"]},
        {**valid, "dialect_options": {"postgresql_where": "role = 'candidate'"}},
        {**valid, "where": "role = 'candidate'"},
    ]
    for index in malformed:
        with pytest.raises(RuntimeError, match="incompatible definition"):
            MIGRATION._validate_email_lower_index(index)


def test_revoked_expiry_index_validation_requires_exact_non_unique_unfiltered_index():
    valid = {
        "unique": False,
        "column_names": ["expires_at"],
        "expressions": ["expires_at"],
        "dialect_options": {"postgresql_where": None},
    }
    MIGRATION._validate_revoked_expiry_index(valid)

    malformed = [
        {**valid, "unique": True},
        {**valid, "column_names": ["expires_at", "jti"]},
        {**valid, "expressions": ["date_trunc('day', expires_at)"]},
        {**valid, "dialect_options": {"postgresql_where": "expires_at > now()"}},
    ]
    for index in malformed:
        with pytest.raises(RuntimeError, match="incompatible definition"):
            MIGRATION._validate_revoked_expiry_index(index)


def test_account_setup_foreign_key_validation_rejects_missing_and_extra_relationships(monkeypatch):
    expected = {
        (("user_id",), None, "users", ("id",), "CASCADE", None, False, None, "SIMPLE"),
    }
    correct = {
        "constrained_columns": ["user_id"],
        "referred_table": "users",
        "referred_columns": ["id"],
        "options": {"ondelete": "CASCADE", "deferrable": False},
    }
    bind = object()
    monkeypatch.setattr(
        MIGRATION,
        "inspect",
        lambda _bind: type("I", (), {"get_foreign_keys": lambda self, _table: [correct]})(),
    )
    MIGRATION._validate_foreign_keys(bind, "account_setup_tokens", expected)
    extra = {
        "constrained_columns": ["token_hash"],
        "referred_table": "users",
        "referred_columns": ["id"],
        "options": {},
    }
    monkeypatch.setattr(
        MIGRATION,
        "inspect",
        lambda _bind: type("I", (), {"get_foreign_keys": lambda self, _table: [correct, extra]})(),
    )
    with pytest.raises(RuntimeError, match="foreign-key relationships"):
        MIGRATION._validate_foreign_keys(bind, "account_setup_tokens", expected)
    monkeypatch.setattr(
        MIGRATION,
        "inspect",
        lambda _bind: type("I", (), {"get_foreign_keys": lambda self, _table: [correct, correct]})(),
    )
    with pytest.raises(RuntimeError, match="foreign-key relationships"):
        MIGRATION._validate_foreign_keys(bind, "account_setup_tokens", expected)


def test_malformed_named_unique_constraint_fails_before_phase2_changes(monkeypatch):
    state = _create_baseline_state(monkeypatch)
    state.tables["applications"]["unique_constraints"]["uq_applications_job_candidate"] = {
        "name": "uq_applications_job_candidate",
        "column_names": ["candidate_id"],
    }

    with pytest.raises(RuntimeError, match="incompatible definition"):
        _run_upgrade(monkeypatch, state)

    assert "password_hash" not in state.tables["users"]["columns"]
    assert "account_setup_tokens" not in state.tables


def test_malformed_same_named_email_index_fails_before_phase2_changes(monkeypatch):
    state = _create_baseline_state(monkeypatch)
    state.tables["users"]["indexes"]["uq_users_email_lower"] = {
        "name": "uq_users_email_lower",
        "unique": True,
        "column_names": [None],
        "expressions": ["lower(email)"],
        "dialect_options": {"postgresql_where": "role = 'candidate'"},
    }

    with pytest.raises(RuntimeError, match="incompatible definition"):
        _run_upgrade(monkeypatch, state)

    assert "password_hash" not in state.tables["users"]["columns"]
    assert "account_setup_tokens" not in state.tables


def test_malformed_same_named_revoked_index_fails_before_phase2_changes(monkeypatch):
    state = _create_baseline_state(monkeypatch)
    operations = _Operations(state)
    operations.create_table(
        "revoked_tokens",
        sa.Column("jti", sa.String(64), primary_key=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    operations.create_index(
        "ix_revoked_tokens_expires_at",
        "revoked_tokens",
        ["expires_at"],
        unique=True,
    )

    with pytest.raises(RuntimeError, match="expiry index has an incompatible definition"):
        _run_upgrade(monkeypatch, state)

    assert "password_hash" not in state.tables["users"]["columns"]
    assert "account_setup_tokens" not in state.tables


@pytest.mark.parametrize("malformation", ["wrong_fk", "missing_unique"])
def test_malformed_existing_account_setup_table_fails_before_phase2_changes(
    monkeypatch, malformation
):
    state = _create_baseline_state(monkeypatch)
    operations = _Operations(state)
    token_columns = [
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), nullable=False, unique=True),
        sa.Column("token_hash", sa.String(64), nullable=False,
                  unique=malformation != "missing_unique"),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
    ]
    referred_table = "jobs" if malformation == "wrong_fk" else "users"
    operations.create_table(
        "account_setup_tokens",
        *token_columns,
        sa.ForeignKeyConstraint(["user_id"], [f"{referred_table}.id"], ondelete="CASCADE"),
    )

    expected_error = "foreign-key relationships" if malformation == "wrong_fk" else "missing expected unique constraints"
    with pytest.raises(RuntimeError, match=expected_error):
        _run_upgrade(monkeypatch, state)

    assert "password_hash" not in state.tables["users"]["columns"]
    assert "revoked_tokens" not in state.tables
