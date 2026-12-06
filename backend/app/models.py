from sqlalchemy import (
    Column,
    Boolean,
    Integer,
    String,
    Text,
    DateTime,
    ForeignKey,
    Float,
    JSON,
    UniqueConstraint,
    Index,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship
from datetime import datetime, timezone

from .database import Base

STRUCTURED_JSON = JSON().with_variant(JSONB, "postgresql")


# =========================
# USER MODEL
# =========================

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    email = Column(String, unique=True, nullable=False, index=True)
    role = Column(String, nullable=False)
    # Existing accounts migrate with NULL and require a one-time setup token.
    password_hash = Column(String(512), nullable=True)

    __table_args__ = (
        Index("uq_users_email_lower", func.lower(email), unique=True),
    )

    # Recruiter → Jobs
    jobs = relationship(
        "Job",
        back_populates="recruiter",
        foreign_keys="Job.recruiter_id",
        passive_deletes="all",
    )

    # Candidate → Applications
    applications = relationship(
        "Application",
        back_populates="candidate",
        foreign_keys="Application.candidate_id",
        passive_deletes="all",
    )
    # Candidate → Resume
    resume = relationship(
        "Resume",
        back_populates="candidate",
        uselist=False,
        passive_deletes="all",
    )
    video_introductions = relationship("VideoIntroduction", back_populates="candidate", passive_deletes="all")

    account_setup_token = relationship(
        "AccountSetupToken",
        back_populates="user",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

# =========================
# JOB MODEL
# =========================

class Job(Base):
    __tablename__ = "jobs"

    id = Column(Integer, primary_key=True, index=True)

    recruiter_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False
    )

    title = Column(String, nullable=False)

    description = Column(Text, nullable=False)

    location = Column(String, nullable=True)

    # Nullable additive field: legacy jobs remain readable until analyzed.
    structured_analysis = Column(STRUCTURED_JSON, nullable=True)

    created_at = Column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )

    # Job → Recruiter
    recruiter = relationship(
        "User",
        back_populates="jobs",
        foreign_keys=[recruiter_id]
    )

    # Job → Applications
    applications = relationship(
        "Application",
        back_populates="job",
        passive_deletes="all",
    )
# =========================
# APPLICATION MODEL
# =========================

class Application(Base):
    __tablename__ = "applications"

    __table_args__ = (
        UniqueConstraint(
            "job_id",
            "candidate_id",
            name="uq_applications_job_candidate",
        ),
    )

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    job_id = Column(
        Integer,
        ForeignKey("jobs.id"),
        nullable=False
    )

    candidate_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False
    )

    status = Column(
        String,
        default="applied",
        nullable=False
    )

    applied_at = Column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )

    # ========================================================
    # AI SCORING
    # ========================================================

    ats_score = Column(
        Float,
        nullable=True
    )

    semantic_score = Column(
        Float,
        nullable=True
    )

    combined_score = Column(
        Float,
        nullable=True
    )

    # ========================================================
    # RELATIONSHIPS
    # ========================================================

    # Application → Job
    job = relationship(
        "Job",
        back_populates="applications"
    )

    # Application → Candidate
    candidate = relationship(
        "User",
        back_populates="applications",
        foreign_keys=[candidate_id]
    )
    video_introductions = relationship("VideoIntroduction", back_populates="application", passive_deletes="all")
    matching_result = relationship("MatchingResult", back_populates="application", uselist=False, cascade="all, delete-orphan", passive_deletes=True)
    scoring_results = relationship("CandidateScore", back_populates="application", cascade="all, delete-orphan", passive_deletes=True)
    video_evidence_scores = relationship("VideoEvidenceScore", back_populates="application", cascade="all, delete-orphan", passive_deletes=True)
    unified_evaluations = relationship("UnifiedCandidateEvaluation", back_populates="application", cascade="all, delete-orphan", passive_deletes=True)


class MatchingResult(Base):
    __tablename__ = "matching_results"

    application_id = Column(Integer, ForeignKey("applications.id", ondelete="CASCADE"), primary_key=True)
    candidate_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    job_id = Column(Integer, ForeignKey("jobs.id"), nullable=False, index=True)
    semantic_similarity_score = Column(Float, nullable=False)
    mandatory_skill_coverage = Column(Float, nullable=False)
    preferred_skill_coverage = Column(Float, nullable=False)
    matched_mandatory_skills = Column(STRUCTURED_JSON, nullable=False, default=list)
    missing_mandatory_skills = Column(STRUCTURED_JSON, nullable=False, default=list)
    matched_preferred_skills = Column(STRUCTURED_JSON, nullable=False, default=list)
    missing_preferred_skills = Column(STRUCTURED_JSON, nullable=False, default=list)
    other_matching_skills = Column(STRUCTURED_JSON, nullable=False, default=list)
    unclassified_skills = Column(STRUCTURED_JSON, nullable=False, default=list)
    matching_evidence = Column(STRUCTURED_JSON, nullable=False, default=list)
    warnings = Column(STRUCTURED_JSON, nullable=False, default=list)
    analysis_status = Column(String(20), nullable=False)
    model_identifier = Column(String(120), nullable=False)
    source_hash = Column(String(64), nullable=False)
    version_metadata = Column(STRUCTURED_JSON, nullable=False, default=dict)
    analyzed_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    application = relationship("Application", back_populates="matching_result")


class CandidateScore(Base):
    __tablename__ = "candidate_scores"
    __table_args__ = (UniqueConstraint("application_id", "scoring_version", name="uq_candidate_scores_application_version"),)

    id = Column(Integer, primary_key=True)
    application_id = Column(Integer, ForeignKey("applications.id", ondelete="CASCADE"), nullable=False, index=True)
    candidate_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    job_id = Column(Integer, ForeignKey("jobs.id"), nullable=False, index=True)
    overall_score = Column(Float, nullable=True)
    ats_score = Column(Float, nullable=True)
    semantic_similarity_score = Column(Float, nullable=True)
    mandatory_skill_coverage = Column(Float, nullable=True)
    preferred_skill_coverage = Column(Float, nullable=True)
    experience_relevance = Column(Float, nullable=True)
    components = Column(STRUCTURED_JSON, nullable=False, default=dict)
    weights = Column(STRUCTURED_JSON, nullable=False, default=dict)
    contributions = Column(STRUCTURED_JSON, nullable=False, default=dict)
    available_components = Column(STRUCTURED_JSON, nullable=False, default=list)
    unavailable_components = Column(STRUCTURED_JSON, nullable=False, default=list)
    ats_breakdown = Column(STRUCTURED_JSON, nullable=False, default=dict)
    experience_analysis = Column(STRUCTURED_JSON, nullable=False, default=dict)
    strengths = Column(STRUCTURED_JSON, nullable=False, default=list)
    skill_gaps = Column(STRUCTURED_JSON, nullable=False, default=list)
    verification_items = Column(STRUCTURED_JSON, nullable=False, default=list)
    evidence = Column(STRUCTURED_JSON, nullable=False, default=dict)
    warnings = Column(STRUCTURED_JSON, nullable=False, default=list)
    analysis_status = Column(String(20), nullable=False)
    scoring_version = Column(String(32), nullable=False)
    source_fingerprint = Column(String(64), nullable=False)
    version_metadata = Column(STRUCTURED_JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    calculated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    application = relationship("Application", back_populates="scoring_results")

# =========================
# RESUME MODEL
# =========================

class Resume(Base):
    __tablename__ = "resumes"

    __table_args__ = (
        UniqueConstraint("candidate_id", name="uq_resumes_candidate_id"),
    )

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    candidate_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False
    )

    filename = Column(
        String,
        nullable=False
    )

    file_path = Column(
        String,
        nullable=False
    )

    extracted_text = Column(
        Text,
        nullable=True
    )

    # Keeps structured extraction separate from legacy plain-text storage.
    structured_analysis = Column(STRUCTURED_JSON, nullable=True)

    uploaded_at = Column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )

    # Resume → Candidate
    candidate = relationship(
        "User",
        back_populates="resume",
        passive_deletes="all",
    )


class VideoIntroduction(Base):
    __tablename__ = "video_introductions"
    __table_args__ = (
        Index(
            "uq_video_introductions_active_application",
            "application_id",
            unique=True,
            postgresql_where=text("is_active"),
        ),
        Index("ix_video_introductions_candidate_id", "candidate_id"),
    )

    id = Column(Integer, primary_key=True)
    candidate_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    application_id = Column(Integer, ForeignKey("applications.id"), nullable=False)
    original_filename = Column(String(180), nullable=False)
    storage_key = Column(String(80), nullable=False, unique=True)
    file_size_bytes = Column(Integer, nullable=False)
    duration_seconds = Column(Float, nullable=False)
    mime_type = Column(String(80), nullable=False)
    container_format = Column(String(32), nullable=False)
    audio_codec = Column(String(80), nullable=True)
    status = Column(String(24), nullable=False, default="uploaded")
    audio_extraction_status = Column(String(24), nullable=False, default="pending")
    transcription_status = Column(String(24), nullable=False, default="pending")
    transcript_text = Column(Text, nullable=True)
    transcript_segments = Column(STRUCTURED_JSON, nullable=False, default=list)
    language = Column(String(16), nullable=True)
    transcription_model = Column(String(120), nullable=True)
    processing_error = Column(String(500), nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    candidate = relationship("User", back_populates="video_introductions")
    application = relationship("Application", back_populates="video_introductions")
    analyses = relationship("VideoTranscriptAnalysis", back_populates="video", passive_deletes="all")


class VideoTranscriptAnalysis(Base):
    __tablename__ = "video_transcript_analyses"
    __table_args__ = (
        UniqueConstraint(
            "video_id",
            "source_fingerprint",
            "analyzer_version",
            "skill_catalog_version",
            name="uq_video_transcript_analysis_inputs_version",
        ),
    )

    id = Column(Integer, primary_key=True)
    video_id = Column(Integer, ForeignKey("video_introductions.id"), nullable=False)
    source_fingerprint = Column(String(64), nullable=False)
    analyzer_version = Column(String(32), nullable=False)
    skill_catalog_version = Column(String(32), nullable=False)
    version_metadata = Column(STRUCTURED_JSON, nullable=False, default=dict)
    analysis = Column(STRUCTURED_JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    video = relationship("VideoIntroduction", back_populates="analyses")


class VideoEvidenceScore(Base):
    __tablename__ = "video_evidence_scores"
    __table_args__ = (
        UniqueConstraint(
            "application_id", "scoring_version", "source_fingerprint",
            name="uq_video_evidence_scores_application_version_source",
        ),
        Index("ix_video_evidence_scores_application_calculated", "application_id", "calculated_at"),
        Index("ix_video_evidence_scores_video_id", "video_id"),
    )

    id = Column(Integer, primary_key=True)
    application_id = Column(Integer, ForeignKey("applications.id", ondelete="CASCADE"), nullable=False)
    candidate_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    job_id = Column(Integer, ForeignKey("jobs.id"), nullable=False, index=True)
    video_id = Column(Integer, ForeignKey("video_introductions.id"), nullable=False)
    video_intelligence_analysis_id = Column(Integer, ForeignKey("video_transcript_analyses.id"), nullable=False)
    video_intelligence_version = Column(String(32), nullable=False)
    transcript_fingerprint = Column(String(64), nullable=False)
    resume_analysis_fingerprint = Column(String(64), nullable=False)
    jd_analysis_fingerprint = Column(String(64), nullable=False)
    source_fingerprint = Column(String(64), nullable=False)
    scoring_version = Column(String(32), nullable=False)
    weights = Column(STRUCTURED_JSON, nullable=False, default=dict)
    components = Column(STRUCTURED_JSON, nullable=False, default=dict)
    final_score = Column(Float, nullable=True)
    assessment_coverage = Column(Float, nullable=False)
    available_component_count = Column(Integer, nullable=False)
    unavailable_component_count = Column(Integer, nullable=False)
    available_components = Column(STRUCTURED_JSON, nullable=False, default=list)
    unavailable_components = Column(STRUCTURED_JSON, nullable=False, default=list)
    unaddressed_requirements = Column(STRUCTURED_JSON, nullable=False, default=list)
    verification_questions = Column(STRUCTURED_JSON, nullable=False, default=list)
    consistency_findings = Column(STRUCTURED_JSON, nullable=False, default=dict)
    warnings = Column(STRUCTURED_JSON, nullable=False, default=list)
    disclaimer = Column(Text, nullable=False)
    analysis_status = Column(String(20), nullable=False)
    staleness_metadata = Column(STRUCTURED_JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    calculated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    application = relationship("Application", back_populates="video_evidence_scores")


class UnifiedCandidateEvaluation(Base):
    __tablename__ = "unified_candidate_evaluations"
    __table_args__ = (
        UniqueConstraint(
            "application_id", "scoring_version", "source_fingerprint",
            name="uq_unified_evaluation_application_version_source",
        ),
        Index("ix_unified_evaluations_application_calculated", "application_id", "calculated_at"),
        Index("ix_unified_evaluations_job_score", "job_id", "overall_score"),
    )

    id = Column(Integer, primary_key=True)
    application_id = Column(Integer, ForeignKey("applications.id", ondelete="CASCADE"), nullable=False)
    candidate_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    job_id = Column(Integer, ForeignKey("jobs.id"), nullable=False, index=True)
    resume_score = Column(Float, nullable=True)
    video_analysis_score = Column(Float, nullable=True)
    overall_score = Column(Float, nullable=True)
    configured_weights = Column(STRUCTURED_JSON, nullable=False, default=dict)
    effective_weights = Column(STRUCTURED_JSON, nullable=False, default=dict)
    contributions = Column(STRUCTURED_JSON, nullable=False, default=dict)
    components = Column(STRUCTURED_JSON, nullable=False, default=dict)
    available_components = Column(STRUCTURED_JSON, nullable=False, default=list)
    unavailable_components = Column(STRUCTURED_JSON, nullable=False, default=list)
    available_component_count = Column(Integer, nullable=False)
    unavailable_component_count = Column(Integer, nullable=False)
    analysis_status = Column(String(20), nullable=False)
    scoring_version = Column(String(32), nullable=False)
    resume_source_fingerprint = Column(String(64), nullable=False)
    matching_source_fingerprint = Column(String(64), nullable=True)
    video_source_fingerprint = Column(String(64), nullable=True)
    source_fingerprint = Column(String(64), nullable=False)
    source_fingerprints = Column(STRUCTURED_JSON, nullable=False, default=dict)
    warnings = Column(STRUCTURED_JSON, nullable=False, default=list)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    calculated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    application = relationship("Application", back_populates="unified_evaluations")


class AccountSetupToken(Base):
    __tablename__ = "account_setup_tokens"

    id = Column(Integer, primary_key=True)
    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    token_hash = Column(String(64), nullable=False, unique=True)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    used_at = Column(DateTime(timezone=True), nullable=True)

    user = relationship("User", back_populates="account_setup_token")


class RevokedToken(Base):
    __tablename__ = "revoked_tokens"

    jti = Column(String(64), primary_key=True)
    expires_at = Column(DateTime(timezone=True), nullable=False, index=True)
