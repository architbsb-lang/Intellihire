"""Persist versioned evidence analysis for video transcripts."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "20261120_phase62_vidintel"
down_revision = "20261119_phase61_video"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "video_transcript_analyses",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("video_id", sa.Integer(), sa.ForeignKey("video_introductions.id"), nullable=False),
        sa.Column("source_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("analyzer_version", sa.String(length=32), nullable=False),
        sa.Column("skill_catalog_version", sa.String(length=32), nullable=False),
        sa.Column("version_metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("analysis", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint(
            "video_id",
            "source_fingerprint",
            "analyzer_version",
            "skill_catalog_version",
            name="uq_video_transcript_analysis_inputs_version",
        ),
    )


def downgrade() -> None:
    op.drop_table("video_transcript_analyses")
