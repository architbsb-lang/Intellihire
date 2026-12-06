"""Add persisted semantic and skill match results (additive only)."""
from alembic import op
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, inspect
from sqlalchemy.dialects import postgresql

revision = "20261116_phase4_matching_results"
down_revision = "20261116_phase3_intelligence"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    if "matching_results" in inspect(bind).get_table_names():
        return
    json_type = postgresql.JSONB(astext_type=postgresql.TEXT())
    op.create_table(
        "matching_results",
        Column("application_id", Integer, ForeignKey("applications.id", ondelete="CASCADE"), primary_key=True),
        Column("candidate_id", Integer, ForeignKey("users.id"), nullable=False),
        Column("job_id", Integer, ForeignKey("jobs.id"), nullable=False),
        Column("semantic_similarity_score", Float, nullable=False),
        Column("mandatory_skill_coverage", Float, nullable=False),
        Column("preferred_skill_coverage", Float, nullable=False),
        Column("matched_mandatory_skills", json_type, nullable=False),
        Column("missing_mandatory_skills", json_type, nullable=False),
        Column("matched_preferred_skills", json_type, nullable=False),
        Column("missing_preferred_skills", json_type, nullable=False),
        Column("other_matching_skills", json_type, nullable=False),
        Column("unclassified_skills", json_type, nullable=False),
        Column("matching_evidence", json_type, nullable=False),
        Column("warnings", json_type, nullable=False),
        Column("analysis_status", String(20), nullable=False),
        Column("model_identifier", String(120), nullable=False),
        Column("source_hash", String(64), nullable=False),
        Column("analyzed_at", DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_matching_results_candidate_id", "matching_results", ["candidate_id"])
    op.create_index("ix_matching_results_job_id", "matching_results", ["job_id"])


def downgrade():
    raise RuntimeError("This migration is intentionally forward-only to preserve matching history.")
