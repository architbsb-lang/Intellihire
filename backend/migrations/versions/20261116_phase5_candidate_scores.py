"""Persist versioned, explainable candidate scores (additive only)."""
from alembic import op
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, UniqueConstraint, inspect
from sqlalchemy.dialects import postgresql

revision = "20261116_phase5_candidate_scores"
down_revision = "20261116_phase4_matching_results"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    if "candidate_scores" in inspect(bind).get_table_names():
        return
    json_type = postgresql.JSONB(astext_type=postgresql.TEXT())
    op.create_table(
        "candidate_scores",
        Column("id", Integer, primary_key=True),
        Column("application_id", Integer, ForeignKey("applications.id", ondelete="CASCADE"), nullable=False),
        Column("candidate_id", Integer, ForeignKey("users.id"), nullable=False),
        Column("job_id", Integer, ForeignKey("jobs.id"), nullable=False),
        Column("overall_score", Float, nullable=True),
        Column("ats_score", Float, nullable=True),
        Column("semantic_similarity_score", Float, nullable=True),
        Column("mandatory_skill_coverage", Float, nullable=True),
        Column("preferred_skill_coverage", Float, nullable=True),
        Column("experience_relevance", Float, nullable=True),
        Column("components", json_type, nullable=False),
        Column("weights", json_type, nullable=False),
        Column("contributions", json_type, nullable=False),
        Column("available_components", json_type, nullable=False),
        Column("unavailable_components", json_type, nullable=False),
        Column("ats_breakdown", json_type, nullable=False),
        Column("experience_analysis", json_type, nullable=False),
        Column("strengths", json_type, nullable=False),
        Column("skill_gaps", json_type, nullable=False),
        Column("evidence", json_type, nullable=False),
        Column("warnings", json_type, nullable=False),
        Column("analysis_status", String(20), nullable=False),
        Column("scoring_version", String(32), nullable=False),
        Column("source_fingerprint", String(64), nullable=False),
        Column("created_at", DateTime(timezone=True), nullable=False),
        Column("calculated_at", DateTime(timezone=True), nullable=False),
        UniqueConstraint("application_id", "scoring_version", name="uq_candidate_scores_application_version"),
    )
    op.create_index("ix_candidate_scores_application_id", "candidate_scores", ["application_id"])
    op.create_index("ix_candidate_scores_candidate_id", "candidate_scores", ["candidate_id"])
    op.create_index("ix_candidate_scores_job_id", "candidate_scores", ["job_id"])


def downgrade():
    raise RuntimeError("This migration is intentionally forward-only to preserve candidate score history.")
