"""Add explicit verification follow-ups to persisted scores."""
from alembic import op
from sqlalchemy import Column, inspect, text
from sqlalchemy.dialects import postgresql

revision = "20261116_phase5_verify"
down_revision = "20261116_phase5_candidate_scores"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    if "candidate_scores" not in inspect(bind).get_table_names():
        return
    columns = {item["name"] for item in inspect(bind).get_columns("candidate_scores")}
    if "verification_items" not in columns:
        op.add_column("candidate_scores", Column("verification_items", postgresql.JSONB(astext_type=postgresql.TEXT()), nullable=True))
        op.execute("UPDATE candidate_scores SET verification_items = '[]'::jsonb WHERE verification_items IS NULL")
        op.alter_column("candidate_scores", "verification_items", nullable=False)


def downgrade():
    raise RuntimeError("This migration is intentionally forward-only to preserve scoring data.")
