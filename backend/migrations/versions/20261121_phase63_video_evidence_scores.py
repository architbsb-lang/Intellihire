"""Persist versioned video evidence scores."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "20261121_phase63_video_score"
down_revision = "20261120_phase62_vidintel"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "video_evidence_scores",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("application_id", sa.Integer(), sa.ForeignKey("applications.id", ondelete="CASCADE"), nullable=False),
        sa.Column("candidate_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("job_id", sa.Integer(), sa.ForeignKey("jobs.id"), nullable=False),
        sa.Column("video_id", sa.Integer(), sa.ForeignKey("video_introductions.id"), nullable=False),
        sa.Column("video_intelligence_analysis_id", sa.Integer(), sa.ForeignKey("video_transcript_analyses.id"), nullable=False),
        sa.Column("video_intelligence_version", sa.String(length=32), nullable=False),
        sa.Column("transcript_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("resume_analysis_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("jd_analysis_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("source_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("scoring_version", sa.String(length=32), nullable=False),
        sa.Column("weights", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("components", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("final_score", sa.Float(), nullable=True),
        sa.Column("assessment_coverage", sa.Float(), nullable=False),
        sa.Column("available_component_count", sa.Integer(), nullable=False),
        sa.Column("unavailable_component_count", sa.Integer(), nullable=False),
        sa.Column("available_components", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("unavailable_components", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("unaddressed_requirements", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("verification_questions", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("consistency_findings", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("warnings", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("disclaimer", sa.Text(), nullable=False),
        sa.Column("analysis_status", sa.String(length=20), nullable=False),
        sa.Column("staleness_metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("calculated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint(
            "application_id", "scoring_version", "source_fingerprint",
            name="uq_video_evidence_scores_application_version_source",
        ),
    )
    op.create_index("ix_video_evidence_scores_candidate_id", "video_evidence_scores", ["candidate_id"])
    op.create_index("ix_video_evidence_scores_job_id", "video_evidence_scores", ["job_id"])
    op.create_index("ix_video_evidence_scores_application_calculated", "video_evidence_scores", ["application_id", "calculated_at"])
    op.create_index("ix_video_evidence_scores_video_id", "video_evidence_scores", ["video_id"])


def downgrade() -> None:
    op.drop_table("video_evidence_scores")
