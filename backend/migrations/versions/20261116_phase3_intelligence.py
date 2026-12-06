"""Add nullable JSONB fields for structured resume and JD analysis.

Existing records and files remain untouched. Legacy rows have NULL analysis
and are analyzed lazily when an authorized endpoint is requested.
"""

from alembic import op
from sqlalchemy.dialects import postgresql
from sqlalchemy import Column, Text, inspect


revision = "20261116_phase3_intelligence"
down_revision = "20261116_phase2_security"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "jobs" in tables:
        columns = {column["name"] for column in inspect(bind).get_columns("jobs")}
        if "structured_analysis" not in columns:
            op.add_column(
                "jobs",
                Column("structured_analysis", postgresql.JSONB(astext_type=Text()), nullable=True),
            )
    if "resumes" in tables:
        columns = {column["name"] for column in inspect(bind).get_columns("resumes")}
        if "structured_analysis" not in columns:
            op.add_column(
                "resumes",
                Column("structured_analysis", postgresql.JSONB(astext_type=Text()), nullable=True),
            )


def downgrade():
    raise RuntimeError("This migration is intentionally forward-only to preserve structured analysis data.")
