"""Persist matching and scoring algorithm/source version metadata."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "20261118_phase52_versions"
down_revision = "20261116_phase5_verify"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "matching_results",
        sa.Column("version_metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
    )
    op.add_column(
        "candidate_scores",
        sa.Column("version_metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
    )


def downgrade() -> None:
    op.drop_column("candidate_scores", "version_metadata")
    op.drop_column("matching_results", "version_metadata")
