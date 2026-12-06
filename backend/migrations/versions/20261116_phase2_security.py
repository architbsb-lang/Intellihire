"""Establish the provisional legacy schema and add Phase 2 security objects.

The fresh-install baseline is based on the September 27, 2026 archived
``backend/app/models.py``. That source declares the four original application
tables, but is not a PostgreSQL schema dump; physical indexes/defaults from an
old database therefore cannot be independently confirmed. This migration
records the model's declared columns and relationships explicitly and never
uses current ORM metadata to create tables from later phases.

Existing data is retained. Password hashes remain NULL until an existing user
completes the one-time password setup flow. Existing schemas are validated
before any changes are applied.

Compatibility note: this revision body was corrected after the revision may
already have been applied elsewhere. Previously migrated databases will not
rerun this body; fresh installations use this explicit provisional baseline.
Existing installations require physical-schema inspection and a separate
adoption decision. The same Alembic revision identifier does not guarantee
identical physical schemas in this situation. This migration does not inspect,
stamp, upgrade, or repair any other database.
"""

from collections import Counter
import re

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect, text


revision = "20261116_phase2_security"
down_revision = None
branch_labels = None
depends_on = None


# Provisional archived-model schema. Python-side datetime/status defaults from
# that ORM are intentionally not converted into server defaults here.
_LEGACY_COLUMNS = {
    "users": {
        "id": (sa.Integer, False),
        "name": (sa.String, False),
        "email": (sa.String, False),
        "role": (sa.String, False),
    },
    "jobs": {
        "id": (sa.Integer, False),
        "recruiter_id": (sa.Integer, False),
        "title": (sa.String, False),
        "description": (sa.Text, False),
        "location": (sa.String, True),
        "created_at": ((sa.DateTime, False), False),
    },
    "applications": {
        "id": (sa.Integer, False),
        "job_id": (sa.Integer, False),
        "candidate_id": (sa.Integer, False),
        "status": (sa.String, False),
        "applied_at": ((sa.DateTime, False), False),
        "ats_score": (sa.Float, True),
        "semantic_score": (sa.Float, True),
        "combined_score": (sa.Float, True),
    },
    "resumes": {
        "id": (sa.Integer, False),
        "candidate_id": (sa.Integer, False),
        "filename": (sa.String, False),
        "file_path": (sa.String, False),
        "extracted_text": (sa.Text, True),
        "uploaded_at": ((sa.DateTime, False), False),
    },
}
_LEGACY_TABLES = set(_LEGACY_COLUMNS)
_LEGACY_TABLE_ORDER = ("users", "jobs", "applications", "resumes")
_PHASE2_TABLES = {"account_setup_tokens", "revoked_tokens"}


def _table_names(bind):
    return set(inspect(bind).get_table_names())


def _is_expected_type(actual_type, expected_type):
    if isinstance(expected_type, tuple):
        expected_class, expected_timezone = expected_type
        return (
            isinstance(actual_type, expected_class)
            and actual_type.timezone is expected_timezone
        )
    # Text inherits String's type affinity, so distinguish it explicitly.
    if expected_type is sa.Text:
        return isinstance(actual_type, sa.Text)
    if expected_type is sa.String:
        return isinstance(actual_type, sa.String) and not isinstance(actual_type, sa.Text)
    if expected_type is sa.DateTime:
        return isinstance(actual_type, sa.DateTime) and not actual_type.timezone
    return isinstance(actual_type, expected_type)


def _normalize_index_expression(expression):
    if expression is None:
        return None
    normalized = re.sub(r'[\s"]+', "", str(expression)).lower()
    # PostgreSQL may render the implicit VARCHAR-to-TEXT cast added when it
    # deparses lower(varchar). Treat that spelling as the same expression.
    normalized = re.sub(r"\((email|expires_at)\)::(?:text|character varying)", r"\1", normalized)
    return normalized


def _index_has_predicate(index):
    dialect_options = index.get("dialect_options") or {}
    return any(
        value is not None and str(value).strip()
        for value in (
            index.get("where"),
            index.get("predicate"),
            dialect_options.get("postgresql_where"),
        )
    )


def _validate_email_lower_index(index):
    expressions = index.get("expressions") or ()
    column_names = index.get("column_names")
    compatible = (
        index.get("unique") is True
        and len(expressions) == 1
        and _normalize_index_expression(expressions[0]) == "lower(email)"
        and column_names in (None, [None])
        and not _index_has_predicate(index)
    )
    if not compatible:
        raise RuntimeError(
            "Cannot apply Phase 2 migration: uq_users_email_lower has an incompatible definition."
        )


def _validate_revoked_expiry_index(index):
    expressions = index.get("expressions")
    if not expressions:
        expressions = index.get("column_names") or ()
    compatible = (
        index.get("unique") is False
        and index.get("column_names") == ["expires_at"]
        and len(expressions) == 1
        and _normalize_index_expression(expressions[0]) == "expires_at"
        and not _index_has_predicate(index)
    )
    if not compatible:
        raise RuntimeError(
            "Cannot apply Phase 2 migration: revoked_tokens expiry index has an incompatible definition."
        )


def _foreign_key_signature(foreign_key, default_schema=None):
    options = foreign_key.get("options") or {}
    match = options.get("match")
    referred_schema = foreign_key.get("referred_schema")
    if referred_schema == default_schema:
        referred_schema = None
    return (
        tuple(foreign_key.get("constrained_columns") or ()),
        referred_schema,
        foreign_key.get("referred_table"),
        tuple(foreign_key.get("referred_columns") or ()),
        (options.get("ondelete") or "").upper() or None,
        (options.get("onupdate") or "").upper() or None,
        bool(options.get("deferrable")),
        options.get("initially"),
        (match or "SIMPLE").upper(),
    )


def _validate_foreign_keys(bind, table_name, expected_signatures):
    inspector = inspect(bind)
    default_schema = getattr(inspector, "default_schema_name", None)
    actual_signatures = Counter(
        _foreign_key_signature(item, default_schema)
        for item in inspector.get_foreign_keys(table_name)
    )
    if actual_signatures != Counter(expected_signatures):
        raise RuntimeError(
            f"Cannot apply Phase 2 migration: table {table_name!r} has "
            "incompatible foreign-key relationships."
        )


def _validate_columns(
    bind,
    table_name,
    expected_columns,
    *,
    allowed_extra=(),
    expected_primary_key=("id",),
    expected_string_lengths=None,
):
    inspector = inspect(bind)
    actual_columns = {
        column["name"]: column for column in inspector.get_columns(table_name)
    }
    missing = set(expected_columns) - set(actual_columns)
    unexpected = set(actual_columns) - set(expected_columns) - set(allowed_extra)
    if missing or unexpected:
        raise RuntimeError(
            f"Cannot apply Phase 2 migration: table {table_name!r} has an "
            f"incompatible column set (missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)})."
        )

    for column_name, (expected_type, expected_nullable) in expected_columns.items():
        column = actual_columns[column_name]
        if not _is_expected_type(column["type"], expected_type):
            raise RuntimeError(
                f"Cannot apply Phase 2 migration: {table_name}.{column_name} "
                "has an incompatible type."
            )
        if expected_type is sa.String:
            expected_length = (expected_string_lengths or {}).get(column_name)
            if column["type"].length != expected_length:
                raise RuntimeError(
                    f"Cannot apply Phase 2 migration: {table_name}.{column_name} "
                    "has an incompatible string length."
                )
        if bool(column["nullable"]) != expected_nullable:
            raise RuntimeError(
                f"Cannot apply Phase 2 migration: {table_name}.{column_name} "
                "has incompatible nullability."
            )

    if "password_hash" in actual_columns:
        password_hash = actual_columns["password_hash"]
        if not isinstance(password_hash["type"], sa.String) or password_hash["type"].length != 512 or not password_hash["nullable"]:
            raise RuntimeError(
                "Cannot apply Phase 2 migration: users.password_hash has an incompatible definition."
            )

    actual_primary_key = inspector.get_pk_constraint(table_name).get("constrained_columns") or []
    if actual_primary_key != list(expected_primary_key):
        raise RuntimeError(
            f"Cannot apply Phase 2 migration: table {table_name!r} must have "
            f"{list(expected_primary_key)} as its primary key."
        )


def _validate_legacy_schema(bind):
    tables = _table_names(bind)
    missing_tables = _LEGACY_TABLES - tables
    unexpected_tables = tables - _LEGACY_TABLES - _PHASE2_TABLES - {"alembic_version"}
    if missing_tables:
        raise RuntimeError(
            "Cannot apply Phase 2 migration: existing schema is incomplete; "
            f"missing provisional legacy tables {sorted(missing_tables)}."
        )
    if unexpected_tables:
        raise RuntimeError(
            "Cannot apply Phase 2 migration: existing schema contains "
            f"unexpected tables {sorted(unexpected_tables)}; inspect it before migration."
        )

    expected_foreign_keys = {
        "jobs": {
            (("recruiter_id",), None, "users", ("id",), None, None, False, None, "SIMPLE"),
        },
        "applications": {
            (("job_id",), None, "jobs", ("id",), None, None, False, None, "SIMPLE"),
            (("candidate_id",), None, "users", ("id",), None, None, False, None, "SIMPLE"),
        },
        "resumes": {
            (("candidate_id",), None, "users", ("id",), None, None, False, None, "SIMPLE"),
        },
    }
    inspector = inspect(bind)
    for table_name, expected_columns in _LEGACY_COLUMNS.items():
        allowed_extra = ("password_hash",) if table_name == "users" else ()
        _validate_columns(
            bind,
            table_name,
            expected_columns,
            allowed_extra=allowed_extra,
        )
        _validate_foreign_keys(
            bind,
            table_name,
            expected_foreign_keys.get(table_name, set()),
        )


def _create_provisional_legacy_tables():
    """Create only the four tables declared by the archived model snapshot."""
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("email", sa.String(), nullable=False),
        sa.Column("role", sa.String(), nullable=False),
    )
    op.create_table(
        "jobs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("recruiter_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("title", sa.String(), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("location", sa.String(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    op.create_table(
        "applications",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("job_id", sa.Integer(), sa.ForeignKey("jobs.id"), nullable=False),
        sa.Column("candidate_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("applied_at", sa.DateTime(), nullable=False),
        sa.Column("ats_score", sa.Float(), nullable=True),
        sa.Column("semantic_score", sa.Float(), nullable=True),
        sa.Column("combined_score", sa.Float(), nullable=True),
    )
    op.create_table(
        "resumes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("candidate_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("filename", sa.String(), nullable=False),
        sa.Column("file_path", sa.String(), nullable=False),
        sa.Column("extracted_text", sa.Text(), nullable=True),
        sa.Column("uploaded_at", sa.DateTime(), nullable=False),
    )

    # Match the archived model's index=True declarations. email's historical
    # unique=True + index=True combination is represented as a unique index.
    for table_name in _LEGACY_TABLE_ORDER:
        op.create_index(f"ix_{table_name}_id", table_name, ["id"])
    op.create_index("ix_users_email", "users", ["email"], unique=True)


def _constraint_names(bind, table_name):
    inspector = inspect(bind)
    return {
        item.get("name"): tuple(item.get("column_names") or ())
        for item in inspector.get_unique_constraints(table_name)
    }


def _ensure_unique_constraint(bind, name, table_name, columns):
    existing = _constraint_names(bind, table_name)
    if name in existing:
        if existing[name] != tuple(columns):
            raise RuntimeError(
                f"Cannot apply Phase 2 migration: constraint {name!r} has an incompatible definition."
            )
        return
    op.create_unique_constraint(name, table_name, columns)


def _validate_existing_phase2_uniqueness(bind):
    indexes = {
        item.get("name"): item for item in inspect(bind).get_indexes("users")
    }
    email_index = indexes.get("uq_users_email_lower")
    if email_index is not None:
        _validate_email_lower_index(email_index)

    for name, table_name, expected_columns in (
        ("uq_applications_job_candidate", "applications", ("job_id", "candidate_id")),
        ("uq_resumes_candidate_id", "resumes", ("candidate_id",)),
    ):
        existing = _constraint_names(bind, table_name)
        if name in existing and existing[name] != expected_columns:
            raise RuntimeError(
                f"Cannot apply Phase 2 migration: constraint {name!r} has an incompatible definition."
            )


def _preflight_unique_values(bind):
    checks = (
        (
            "case-insensitive duplicate user emails",
            "SELECT COUNT(*) FROM (SELECT lower(email) FROM users "
            "GROUP BY lower(email) HAVING COUNT(*) > 1) AS duplicates",
        ),
        (
            "duplicate candidate/job applications",
            "SELECT COUNT(*) FROM (SELECT job_id, candidate_id FROM applications "
            "GROUP BY job_id, candidate_id HAVING COUNT(*) > 1) AS duplicates",
        ),
        (
            "multiple resumes for one candidate",
            "SELECT COUNT(*) FROM (SELECT candidate_id FROM resumes "
            "GROUP BY candidate_id HAVING COUNT(*) > 1) AS duplicates",
        ),
    )
    for label, query in checks:
        count = bind.execute(text(query)).scalar_one()
        if count:
            raise RuntimeError(
                f"Cannot apply Phase 2 migration: found {count} {label}. "
                "Resolve these records explicitly, then rerun the migration."
            )


def _validate_existing_phase2_tables(bind):
    inspector = inspect(bind)
    tables = _table_names(bind)
    if "account_setup_tokens" in tables:
        _validate_columns(
            bind,
            "account_setup_tokens",
            {
                "id": (sa.Integer, False),
                "user_id": (sa.Integer, False),
                "token_hash": (sa.String, False),
                "expires_at": ((sa.DateTime, True), False),
                "used_at": ((sa.DateTime, True), True),
            },
            expected_string_lengths={"token_hash": 64},
        )
        _validate_foreign_keys(
            bind,
            "account_setup_tokens",
            {
                (("user_id",), None, "users", ("id",), "CASCADE", None, False, None, "SIMPLE"),
            },
        )
        unique_columns = {
            tuple(item.get("column_names") or ())
            for item in inspector.get_unique_constraints("account_setup_tokens")
        }
        if not {("user_id",), ("token_hash",)} <= unique_columns:
            raise RuntimeError(
                "Cannot apply Phase 2 migration: account_setup_tokens is missing expected unique constraints."
            )
    if "revoked_tokens" in tables:
        _validate_columns(
            bind,
            "revoked_tokens",
            {
                "jti": (sa.String, False),
                "expires_at": ((sa.DateTime, True), False),
            },
            expected_primary_key=("jti",),
            expected_string_lengths={"jti": 64},
        )
        expiry_index = {
            item.get("name"): item for item in inspector.get_indexes("revoked_tokens")
        }.get("ix_revoked_tokens_expires_at")
        if expiry_index is None:
            raise RuntimeError(
                "Cannot apply Phase 2 migration: revoked_tokens is missing its expiry index."
            )
        _validate_revoked_expiry_index(expiry_index)


def upgrade():
    bind = op.get_bind()
    tables = _table_names(bind)
    application_tables = tables - {"alembic_version"}

    if not application_tables:
        _create_provisional_legacy_tables()
    elif not _LEGACY_TABLES <= application_tables:
        missing = sorted(_LEGACY_TABLES - application_tables)
        raise RuntimeError(
            "Cannot apply Phase 2 migration: refusing an incomplete existing schema; "
            f"missing provisional legacy tables {missing}."
        )

    _validate_legacy_schema(bind)
    _validate_existing_phase2_tables(bind)
    _validate_existing_phase2_uniqueness(bind)
    _preflight_unique_values(bind)

    user_columns = {column["name"] for column in inspect(bind).get_columns("users")}
    if "password_hash" not in user_columns:
        op.add_column("users", sa.Column("password_hash", sa.String(length=512), nullable=True))

    if not any(
        item.get("name") == "uq_users_email_lower"
        for item in inspect(bind).get_indexes("users")
    ):
        op.create_index(
            "uq_users_email_lower",
            "users",
            [sa.text("lower(email)")],
            unique=True,
        )

    _ensure_unique_constraint(
        bind,
        "uq_applications_job_candidate",
        "applications",
        ["job_id", "candidate_id"],
    )
    _ensure_unique_constraint(
        bind,
        "uq_resumes_candidate_id",
        "resumes",
        ["candidate_id"],
    )

    tables = _table_names(bind)
    if "account_setup_tokens" not in tables:
        op.create_table(
            "account_setup_tokens",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("user_id", sa.Integer(), nullable=False, unique=True),
            sa.Column("token_hash", sa.String(length=64), nullable=False, unique=True),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        )

    tables = _table_names(bind)
    if "revoked_tokens" not in tables:
        op.create_table(
            "revoked_tokens",
            sa.Column("jti", sa.String(length=64), primary_key=True),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index(
            "ix_revoked_tokens_expires_at",
            "revoked_tokens",
            ["expires_at"],
        )


def downgrade():
    raise RuntimeError(
        "This migration is intentionally forward-only to avoid deleting "
        "password, setup-token, revocation, or relationship data."
    )
