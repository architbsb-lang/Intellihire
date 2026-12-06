"""Persist versioned two-component candidate evaluations."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "20261122_unified_evaluation"
down_revision = "20261121_phase63_video_score"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "unified_candidate_evaluations",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("application_id", sa.Integer(), sa.ForeignKey("applications.id", ondelete="CASCADE"), nullable=False),
        sa.Column("candidate_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("job_id", sa.Integer(), sa.ForeignKey("jobs.id"), nullable=False),
        sa.Column("resume_score", sa.Float(), nullable=True),
        sa.Column("video_analysis_score", sa.Float(), nullable=True),
        sa.Column("overall_score", sa.Float(), nullable=True),
        sa.Column("configured_weights", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("effective_weights", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("contributions", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("components", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("available_components", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("unavailable_components", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("available_component_count", sa.Integer(), nullable=False),
        sa.Column("unavailable_component_count", sa.Integer(), nullable=False),
        sa.Column("analysis_status", sa.String(length=20), nullable=False),
        sa.Column("scoring_version", sa.String(length=32), nullable=False),
        sa.Column("resume_source_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("matching_source_fingerprint", sa.String(length=64), nullable=True),
        sa.Column("video_source_fingerprint", sa.String(length=64), nullable=True),
        sa.Column("source_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("source_fingerprints", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("warnings", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("calculated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("application_id", "scoring_version", "source_fingerprint", name="uq_unified_evaluation_application_version_source"),
    )
    op.create_index("ix_unified_candidate_evaluations_candidate_id", "unified_candidate_evaluations", ["candidate_id"])
    op.create_index("ix_unified_candidate_evaluations_job_id", "unified_candidate_evaluations", ["job_id"])
    op.create_index("ix_unified_evaluations_application_calculated", "unified_candidate_evaluations", ["application_id", "calculated_at"])
    op.create_index("ix_unified_evaluations_job_score", "unified_candidate_evaluations", ["job_id", "overall_score"])


def downgrade() -> None:
    bind = op.get_bind()
    count = bind.execute(sa.text("SELECT count(*) FROM unified_candidate_evaluations")).scalar_one()
    if count:
        raise RuntimeError(
            "Refusing to drop unified_candidate_evaluations because it contains historical scores. "
            "Archive those records explicitly before downgrading."
        )
    op.drop_table("unified_candidate_evaluations")
