"""Add private candidate video introduction storage and transcript records."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "20261119_phase61_video"
down_revision = "20261118_phase52_versions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "video_introductions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("candidate_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("application_id", sa.Integer(), sa.ForeignKey("applications.id"), nullable=False),
        sa.Column("original_filename", sa.String(length=180), nullable=False),
        sa.Column("storage_key", sa.String(length=80), nullable=False, unique=True),
        sa.Column("file_size_bytes", sa.Integer(), nullable=False),
        sa.Column("duration_seconds", sa.Float(), nullable=False),
        sa.Column("mime_type", sa.String(length=80), nullable=False),
        sa.Column("container_format", sa.String(length=32), nullable=False),
        sa.Column("audio_codec", sa.String(length=80), nullable=True),
        sa.Column("status", sa.String(length=24), nullable=False, server_default="uploaded"),
        sa.Column("audio_extraction_status", sa.String(length=24), nullable=False, server_default="pending"),
        sa.Column("transcription_status", sa.String(length=24), nullable=False, server_default="pending"),
        sa.Column("transcript_text", sa.Text(), nullable=True),
        sa.Column("transcript_segments", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("language", sa.String(length=16), nullable=True),
        sa.Column("transcription_model", sa.String(length=120), nullable=True),
        sa.Column("processing_error", sa.String(length=500), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("file_size_bytes > 0", name="ck_video_introductions_positive_file_size"),
        sa.CheckConstraint("duration_seconds > 0 AND duration_seconds <= 300", name="ck_video_introductions_duration_limit"),
    )
    op.create_index("ix_video_introductions_candidate_id", "video_introductions", ["candidate_id"])
    op.create_index(
        "uq_video_introductions_active_application",
        "video_introductions",
        ["application_id"],
        unique=True,
        postgresql_where=sa.text("is_active"),
    )


def downgrade() -> None:
    op.drop_index("uq_video_introductions_active_application", table_name="video_introductions")
    op.drop_index("ix_video_introductions_candidate_id", table_name="video_introductions")
    op.drop_table("video_introductions")
