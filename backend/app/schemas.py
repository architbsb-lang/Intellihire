import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class UserRegister(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(min_length=6, max_length=320)
    role: Literal["recruiter", "candidate"]
    password: str = Field(min_length=12, max_length=128)

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Name cannot be blank")
        return value

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        value = value.strip().lower()
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
            raise ValueError("Enter a valid email address")
        return value


class UserCreate(UserRegister):
    """Compatibility name for clients that used POST /users."""


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: str
    role: str


class LoginRequest(BaseModel):
    email: str = Field(min_length=6, max_length=320)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.strip().lower()


class PasswordSetupRequest(BaseModel):
    email: str = Field(min_length=6, max_length=320)
    setup_token: str = Field(min_length=32, max_length=256)
    new_password: str = Field(min_length=12, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.strip().lower()


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    user: UserResponse


class JobCreate(BaseModel):
    # Optional legacy field: accepted for API compatibility but never trusted.
    recruiter_id: int | None = None
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=100_000)
    location: str | None = Field(default=None, max_length=200)

    @field_validator("title", "description")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("This field cannot be blank")
        return value


class JobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    recruiter_id: int
    title: str
    description: str
    location: str | None
    created_at: datetime


class ApplicationCreate(BaseModel):
    job_id: int = Field(gt=0)
    # Optional legacy field: the authenticated candidate identity takes precedence.
    candidate_id: int | None = None


class ApplicationStatusUpdate(BaseModel):
    status: Literal["reviewing", "shortlisted", "interview_scheduled", "rejected", "hired"]


class CandidateSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: str


class ApplicationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    job_id: int
    candidate_id: int
    status: str
    applied_at: datetime
    ats_score: float | None = None
    semantic_score: float | None = None
    combined_score: float | None = None
    candidate: CandidateSummary | None = None


class ResumeResponse(BaseModel):
    """Safe resume metadata. Storage paths and extracted text stay private."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    candidate_id: int
    filename: str
    uploaded_at: datetime


class TranscriptSegment(BaseModel):
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(ge=0)
    text: str = Field(min_length=1)


class VideoIntroductionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    application_id: int
    candidate_id: int
    original_filename: str
    file_size_bytes: int
    duration_seconds: float
    mime_type: str
    container_format: str
    audio_codec: str | None = None
    status: str
    audio_extraction_status: str
    transcription_status: str
    language: str | None = None
    transcription_model: str | None = None
    processing_error: str | None = None
    created_at: datetime
    updated_at: datetime


class VideoTranscriptResponse(VideoIntroductionResponse):
    transcript_text: str | None = None
    transcript_segments: list[TranscriptSegment] = Field(default_factory=list)


class VideoEvidenceReference(BaseModel):
    excerpt: str
    start_seconds: float | None = Field(default=None, ge=0)
    end_seconds: float | None = Field(default=None, ge=0)


class VideoEvidenceItem(BaseModel):
    information: str
    kind: str | None = None
    canonical_skill_name: str | None = None
    category: str | None = None
    evidence_classification: str
    extraction_certainty: float = Field(ge=0, le=1)
    evidence: list[VideoEvidenceReference] = Field(default_factory=list)
    warning: str | None = None


class VideoRequirementAnalysis(BaseModel):
    requirement_name: str
    requirement_type: Literal["required", "preferred", "mentioned"]
    supporting_evidence_found: bool
    evidence: list[VideoEvidenceReference] = Field(default_factory=list)
    explanation: str


class VideoRequirementCoverage(BaseModel):
    requirements_identified: int = Field(ge=0)
    requirements_with_transcript_evidence: int = Field(ge=0)
    coverage_available: bool
    items: list[VideoRequirementAnalysis] = Field(default_factory=list)


class VideoJobRelevance(BaseModel):
    mandatory_requirements: VideoRequirementCoverage
    preferred_requirements: VideoRequirementCoverage
    mentioned_requirements: list[VideoRequirementAnalysis] = Field(default_factory=list)
    additional_relevant_skills: list[VideoEvidenceItem] = Field(default_factory=list)
    relevant_experience: list[VideoEvidenceItem] = Field(default_factory=list)
    relevant_projects: list[VideoEvidenceItem] = Field(default_factory=list)
    unaddressed_requirements: list[VideoRequirementAnalysis] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class VideoConsistencyFinding(BaseModel):
    label: Literal["Consistent evidence", "Video-only claim", "Resume-only information", "Potential discrepancy requiring verification"]
    item_type: str
    information: str
    transcript_evidence: list[VideoEvidenceReference] = Field(default_factory=list)
    resume_evidence: list[str] = Field(default_factory=list)
    explanation: str | None = None


class VideoResumeConsistency(BaseModel):
    skills_in_both: list[VideoConsistencyFinding] = Field(default_factory=list)
    projects_in_both: list[VideoConsistencyFinding] = Field(default_factory=list)
    experience_in_both: list[VideoConsistencyFinding] = Field(default_factory=list)
    video_only_claims: list[VideoConsistencyFinding] = Field(default_factory=list)
    resume_only_information: list[VideoConsistencyFinding] = Field(default_factory=list)
    potential_discrepancies: list[VideoConsistencyFinding] = Field(default_factory=list)


class VideoIntelligenceAnalysis(BaseModel):
    skills_explicitly_mentioned: list[VideoEvidenceItem] = Field(default_factory=list)
    technologies_and_tools: list[VideoEvidenceItem] = Field(default_factory=list)
    relevant_work_experience: list[VideoEvidenceItem] = Field(default_factory=list)
    internship_experience: list[VideoEvidenceItem] = Field(default_factory=list)
    projects_discussed: list[VideoEvidenceItem] = Field(default_factory=list)
    responsibilities: list[VideoEvidenceItem] = Field(default_factory=list)
    achievements_and_outcomes: list[VideoEvidenceItem] = Field(default_factory=list)
    education_and_certifications: list[VideoEvidenceItem] = Field(default_factory=list)
    domain_knowledge: list[VideoEvidenceItem] = Field(default_factory=list)
    problem_solving_examples: list[VideoEvidenceItem] = Field(default_factory=list)
    technical_project_details_communicated: list[VideoEvidenceItem] = Field(default_factory=list)
    job_relevance: VideoJobRelevance
    resume_video_consistency: VideoResumeConsistency
    verification_items: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class VideoIntelligenceResponse(BaseModel):
    id: int
    video_id: int
    application_id: int
    candidate_id: int
    analyzer_version: str
    skill_catalog_version: str
    source_fingerprint: str
    version_metadata: dict = Field(default_factory=dict)
    analysis: VideoIntelligenceAnalysis
    created_at: datetime
    is_stale: bool = False


class VideoScoreEvidenceItem(BaseModel):
    information: str
    category: str
    related_requirement: str | None = None
    evidence_status: str
    excerpt: str | None = None
    start_seconds: float | None = Field(default=None, ge=0)
    end_seconds: float | None = Field(default=None, ge=0)
    explanation: str
    evidence_classification: str
    confidence: float = Field(ge=0, le=1)


class VideoEvidenceScoreComponent(BaseModel):
    score: float | None = Field(default=None, ge=0, le=100)
    configured_weight: float = Field(ge=0, le=1)
    effective_weight: float = Field(ge=0, le=1)
    contribution: float | None = Field(default=None, ge=0, le=100)
    available: bool
    evidence: list[VideoScoreEvidenceItem] = Field(default_factory=list)
    explanation: str
    unavailable_reason: str | None = None


class VideoEvidenceScoreResponse(BaseModel):
    id: int
    application_id: int
    candidate_id: int
    job_id: int
    video_id: int
    video_intelligence_analysis_id: int
    video_intelligence_version: str
    transcript_fingerprint: str
    resume_analysis_fingerprint: str
    jd_analysis_fingerprint: str
    source_fingerprint: str
    scoring_version: str
    weights: dict[str, float]
    components: dict[str, VideoEvidenceScoreComponent]
    final_score: float | None = Field(default=None, ge=0, le=100)
    assessment_coverage: float = Field(ge=0, le=100)
    available_component_count: int = Field(ge=0)
    unavailable_component_count: int = Field(ge=0)
    available_components: list[str] = Field(default_factory=list)
    unavailable_components: list[str] = Field(default_factory=list)
    unaddressed_requirements: list[dict] = Field(default_factory=list)
    verification_questions: list[str] = Field(default_factory=list)
    consistency_findings: dict = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    disclaimer: str
    analysis_status: Literal["completed", "partial", "unavailable"]
    staleness_metadata: dict = Field(default_factory=dict)
    created_at: datetime
    calculated_at: datetime
    is_stale: bool = False


class EvidenceItem(BaseModel):
    text: str
    source_section: str | None = None
    start_offset: int | None = None
    end_offset: int | None = None


class SkillEvidence(EvidenceItem):
    name: str
    category: str
    classification: Literal["explicit", "inferred", "mentioned"] = "mentioned"
    proficiency: str | None = None
    references: list[EvidenceItem] = Field(default_factory=list)


class ResumeContact(BaseModel):
    email: str | None = None
    phone: str | None = None
    email_evidence: EvidenceItem | None = None
    phone_evidence: EvidenceItem | None = None


class EducationRecord(BaseModel):
    degree: str | None = None
    specialization: str | None = None
    institution: str | None = None
    start_year: int | None = None
    graduation_year: int | None = None
    grade: str | None = None
    evidence: list[EvidenceItem] = Field(default_factory=list)


class WorkExperienceRecord(BaseModel):
    company: str | None = None
    job_title: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    duration_months: int | None = None
    duration_evidence: str | None = None
    experience_type: Literal["employment", "internship", "unknown"] = "unknown"
    responsibilities: list[EvidenceItem] = Field(default_factory=list)
    technologies: list[SkillEvidence] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)


class ProjectRecord(BaseModel):
    title: str | None = None
    description: str | None = None
    technologies: list[SkillEvidence] = Field(default_factory=list)
    role: str | None = None
    relevant_skills: list[SkillEvidence] = Field(default_factory=list)
    outcomes: list[EvidenceItem] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)


class ResumeIntelligence(BaseModel):
    candidate_name: str | None = None
    candidate_name_evidence: EvidenceItem | None = None
    contact: ResumeContact = Field(default_factory=ResumeContact)
    professional_summary: EvidenceItem | None = None
    education: list[EducationRecord] = Field(default_factory=list)
    work_experience: list[WorkExperienceRecord] = Field(default_factory=list)
    technical_skills: dict[str, list[SkillEvidence]] = Field(default_factory=dict)
    soft_skills: list[EvidenceItem] = Field(default_factory=list)
    projects: list[ProjectRecord] = Field(default_factory=list)
    certifications: list[EvidenceItem] = Field(default_factory=list)
    achievements: list[EvidenceItem] = Field(default_factory=list)
    publications: list[EvidenceItem] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)
    analysis_versions: dict[str, str] = Field(default_factory=dict)
    analysis_source_fingerprint: str | None = None
    is_stale: bool = False


class JobSkillRequirement(SkillEvidence):
    requirement_type: Literal["required", "preferred", "mentioned"] = "mentioned"
    classification_confidence: float = Field(default=0.35, ge=0, le=1)
    classification_evidence: str | None = None


class ExperienceRequirement(BaseModel):
    minimum_years: float | None = None
    maximum_years: float | None = None
    evidence: EvidenceItem


class JobDescriptionIntelligence(BaseModel):
    job_title: str | None = None
    job_title_evidence: EvidenceItem | None = None
    summary: str | None = None
    required_skills: list[JobSkillRequirement] = Field(default_factory=list)
    preferred_skills: list[JobSkillRequirement] = Field(default_factory=list)
    mentioned_skills: list[JobSkillRequirement] = Field(default_factory=list)
    required_programming_languages: list[JobSkillRequirement] = Field(default_factory=list)
    required_frameworks_libraries: list[JobSkillRequirement] = Field(default_factory=list)
    database_requirements: list[JobSkillRequirement] = Field(default_factory=list)
    cloud_devops_requirements: list[JobSkillRequirement] = Field(default_factory=list)
    minimum_experience: ExperienceRequirement | None = None
    preferred_experience: ExperienceRequirement | None = None
    education_requirements: list[EvidenceItem] = Field(default_factory=list)
    certifications: list[EvidenceItem] = Field(default_factory=list)
    responsibilities: list[EvidenceItem] = Field(default_factory=list)
    domain_knowledge: list[EvidenceItem] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)
    analysis_versions: dict[str, str] = Field(default_factory=dict)
    analysis_source_fingerprint: str | None = None
    is_stale: bool = False


class SkillMatchDetail(BaseModel):
    skill_name: str
    category: str | None = None
    requirement_type: Literal["required", "preferred", "mentioned"]
    matched: bool
    candidate_has_evidence: bool
    resume_classification: Literal["explicit", "inferred", "mentioned"] | None = None
    resume_evidence: list[EvidenceItem] = Field(default_factory=list)
    job_evidence: list[EvidenceItem] = Field(default_factory=list)
    note: str | None = None


class UnclassifiedSkill(BaseModel):
    skill_name: str
    source: Literal["resume", "job_description"]
    evidence: list[EvidenceItem] = Field(default_factory=list)
    reason: str


class MatchingResultResponse(BaseModel):
    application_id: int
    candidate_id: int
    job_id: int
    semantic_similarity_score: float = Field(ge=0, le=100, description="Cosine similarity scaled to 0–100; not a selection probability or ATS score.")
    mandatory_skill_coverage: float = Field(ge=0, le=100)
    preferred_skill_coverage: float = Field(ge=0, le=100)
    mandatory_requirement_count: int = Field(default=0, ge=0)
    mandatory_matched_count: int = Field(default=0, ge=0)
    mandatory_coverage_available: bool = False
    mandatory_coverage: float | None = Field(default=None, ge=0, le=100)
    preferred_requirement_count: int = Field(default=0, ge=0)
    preferred_matched_count: int = Field(default=0, ge=0)
    preferred_coverage_available: bool = False
    preferred_coverage: float | None = Field(default=None, ge=0, le=100)
    matched_mandatory_skills: list[SkillMatchDetail] = Field(default_factory=list)
    missing_mandatory_skills: list[SkillMatchDetail] = Field(default_factory=list)
    matched_preferred_skills: list[SkillMatchDetail] = Field(default_factory=list)
    missing_preferred_skills: list[SkillMatchDetail] = Field(default_factory=list)
    other_matching_skills: list[SkillMatchDetail] = Field(default_factory=list)
    unclassified_skills: list[UnclassifiedSkill] = Field(default_factory=list)
    matching_evidence: list[SkillMatchDetail] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    analysis_status: Literal["completed", "partial"] = "completed"
    model_identifier: str
    version_metadata: dict = Field(default_factory=dict)
    source_hash: str
    analyzed_at: datetime
    is_stale: bool = False


class CandidateScoreResponse(BaseModel):
    application_id: int
    candidate_id: int
    job_id: int
    overall_score: float | None = Field(default=None, ge=0, le=100)
    score_label: Literal["Candidate Match Score"] = "Candidate Match Score"
    ats_score: float | None = Field(default=None, ge=0, le=100)
    semantic_similarity_score: float | None = Field(default=None, ge=0, le=100)
    mandatory_skill_coverage: float | None = Field(default=None, ge=0, le=100)
    preferred_skill_coverage: float | None = Field(default=None, ge=0, le=100)
    experience_relevance: float | None = Field(default=None, ge=0, le=100)
    components: dict[str, float | None] = Field(default_factory=dict)
    weights: dict[str, float] = Field(default_factory=dict)
    contributions: dict[str, float] = Field(default_factory=dict)
    available_components: list[str] = Field(default_factory=list)
    unavailable_components: list[str] = Field(default_factory=list)
    ats_breakdown: dict = Field(default_factory=dict)
    experience_analysis: dict = Field(default_factory=dict)
    strengths: list[dict] = Field(default_factory=list)
    skill_gaps: list[dict] = Field(default_factory=list)
    verification_items: list[dict] = Field(default_factory=list)
    evidence: dict = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    analysis_status: Literal["completed", "partial", "incomplete"]
    scoring_version: str
    version_metadata: dict = Field(default_factory=dict)
    source_fingerprint: str
    created_at: datetime
    calculated_at: datetime
    is_stale: bool = False


class UnifiedCandidateEvaluationResponse(BaseModel):
    id: int
    application_id: int
    candidate_id: int
    job_id: int
    resume_score: float | None = Field(default=None, ge=0, le=100)
    video_analysis_score: float | None = Field(default=None, ge=0, le=100)
    overall_score: float | None = Field(default=None, ge=0, le=100)
    configured_weights: dict[str, float]
    effective_weights: dict[str, float]
    contributions: dict[str, float | None]
    components: dict[str, dict]
    available_components: list[str]
    unavailable_components: list[str]
    available_component_count: int = Field(ge=0)
    unavailable_component_count: int = Field(ge=0)
    analysis_status: Literal["completed", "partial", "unavailable"]
    scoring_version: str
    resume_source_fingerprint: str
    matching_source_fingerprint: str | None = None
    video_source_fingerprint: str | None = None
    source_fingerprint: str
    source_fingerprints: dict[str, str | None]
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime
    calculated_at: datetime
    is_stale: bool = False


class CandidateRankingItem(BaseModel):
    rank: int | None = None
    application_id: int
    candidate_id: int
    candidate_name: str
    job_id: int
    overall_score: float | None = Field(default=None, ge=0, le=100)
    resume_score: float | None = Field(default=None, ge=0, le=100)
    video_analysis_score: float | None = Field(default=None, ge=0, le=100)
    analysis_status: Literal["completed", "partial", "unavailable", "not_scored"]
    is_stale: bool = False
    calculated_at: datetime | None = None


class RecruiterAssistantRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    application_ids: list[int] | None = Field(default=None, max_length=25)
    context_questions: list[str] = Field(default_factory=list, max_length=5)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be blank.")
        return value

    @field_validator("application_ids")
    @classmethod
    def unique_application_ids(cls, value: list[int] | None) -> list[int] | None:
        if value is not None and len(value) != len(set(value)):
            raise ValueError("Application IDs must be unique.")
        return value

    @field_validator("context_questions")
    @classmethod
    def validate_context_questions(cls, value: list[str]) -> list[str]:
        cleaned = [question.strip() for question in value]
        if any(not question or len(question) > 500 for question in cleaned):
            raise ValueError("Conversation context questions must contain 1–500 characters.")
        return cleaned


class RecruiterAssistantClaim(BaseModel):
    text: str
    kind: Literal["fact", "calculated_score", "interpretation"]
    source_ids: list[str] = Field(default_factory=list)
    application_id: int | None = None


class RecruiterAssistantCitation(BaseModel):
    source_id: str
    source_type: str
    label: str
    excerpt: str
    application_id: int | None = None
    candidate_id: int | None = None
    section: str | None = None
    timestamp_start: float | None = None
    timestamp_end: float | None = None
    evidence_kind: str


class RecruiterAssistantResponse(BaseModel):
    job_id: int
    answer_status: Literal["answered", "insufficient_evidence", "declined"]
    answer: str
    claims: list[RecruiterAssistantClaim] = Field(default_factory=list)
    citations: list[RecruiterAssistantCitation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class InterviewPreparationEvidence(BaseModel):
    source_id: str
    source_type: Literal["resume", "job_description", "saved_skill_gaps"]
    section: str
    excerpt: str


class InterviewPreparationQuestion(BaseModel):
    question: str
    category: Literal[
        "technical", "conceptual", "practical_problem_solving", "project_based",
        "resume_specific", "behavioral_professional",
    ]
    difficulty: Literal["foundational", "intermediate", "advanced"]
    why_relevant: str
    answer_guidance: str
    evidence: list[InterviewPreparationEvidence] = Field(default_factory=list)


class InterviewPreparationResponse(BaseModel):
    application_id: int
    job_id: int
    job_title: str
    questions: list[InterviewPreparationQuestion]
    warnings: list[str] = Field(default_factory=list)
