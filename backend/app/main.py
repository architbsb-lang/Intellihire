import logging
import hmac
import re
import tempfile
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import ValidationError
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from .ai_section_analyzer import analyze_jd_with_ai, analyze_resume_with_ai
from .ats_scoring import calculate_ats_score
from .auth import (
    AuthConfigurationError,
    InvalidTokenError,
    TokenClaims,
    access_token_lifetime,
    create_access_token,
    decode_access_token,
    hash_password,
    hash_setup_token,
    verify_password,
)
from .database import PROJECT_ROOT, SessionLocal
from .document_extraction import DocumentParsingError, extract_resume_document
from .jd_intelligence import analyze_job_description
from .analysis_versions import JD_ANALYZER_VERSION, RESUME_ANALYZER_VERSION, SKILL_CATALOG_VERSION, VIDEO_EVIDENCE_SCORING_VERSION, UNIFIED_SCORING_VERSION, jd_analysis_source_fingerprint, jd_source_versions, resume_analysis_source_fingerprint, resume_source_versions, scoring_version_metadata, source_analyses_are_current
from .models import AccountSetupToken, Application, CandidateScore, Job, MatchingResult, Resume, RevokedToken, User, VideoIntroduction, VideoTranscriptAnalysis, VideoEvidenceScore, UnifiedCandidateEvaluation
from .resume_analyzer import analyze_resume_intelligence
from .schemas import (
    ApplicationCreate,
    ApplicationResponse,
    ApplicationStatusUpdate,
    CandidateSummary,
    CandidateScoreResponse,
    UnifiedCandidateEvaluationResponse,
    CandidateRankingItem,
    JobCreate,
    JobDescriptionIntelligence,
    JobResponse,
    LoginRequest,
    MatchingResultResponse,
    PasswordSetupRequest,
    ResumeResponse,
    ResumeIntelligence,
    TokenResponse,
    UserRegister,
    UserResponse,
    VideoIntroductionResponse,
    VideoTranscriptResponse,
    VideoIntelligenceResponse,
    VideoEvidenceScoreResponse,
    RecruiterAssistantRequest,
    RecruiterAssistantResponse,
    InterviewPreparationResponse,
)
from .semantic_matching import analyze_resume_against_jd
from .matching_service import analyze_match, matching_artifact_versions, matching_result_is_stale, source_fingerprint
from .candidate_scoring import analyze_candidate_score, score_fingerprint
from .candidate_scoring import calculate_evidence_ats_score, evaluate_experience_relevance
from .scoring_config import get_scoring_configuration
from .unified_scoring import calculate_unified_score, unified_source_fingerprints, UnifiedScoreInputError
from .video_service import VideoServiceError, extract_audio_wav, inspect_video, resolve_storage_key, save_video_upload
from .transcription_service import transcribe_wav
from .video_intelligence import (
    VideoIntelligenceInputError,
    analyze_video_transcript,
    video_analysis_is_stale,
    video_intelligence_source_fingerprint,
    video_intelligence_version_metadata,
)
from .video_evidence_scoring import (
    VideoEvidenceScoringInputError,
    score_video_evidence,
    video_evidence_fingerprints,
    video_evidence_score_is_stale,
)
from .video_scoring_config import get_video_evidence_weights
from .recruiter_assistant import (
    MAX_APPLICATIONS as ASSISTANT_MAX_APPLICATIONS,
    AssistantConfigurationError,
    AssistantProviderError,
    answer_deterministic_question,
    anonymize_scoped_candidate_names,
    deterministic_question_kind,
    generate_grounded_answer,
    question_is_sensitive_or_non_job_related,
    retrieve_job_evidence,
    restore_scoped_candidate_names,
    ranking_ordinal,
    safe_candidate_display_name,
)
from .interview_preparation import (
    InterviewPreparationInputError,
    build_interview_evidence,
    generate_interview_questions,
)


logger = logging.getLogger(__name__)


def _safe_resume_exception_message(exc: Exception) -> str:
    """Return useful extraction diagnostics without copying document data to logs."""
    message = str(exc).strip()
    if isinstance(exc, ValidationError):
        return "Structured resume validation failed; field values redacted."
    if isinstance(exc, ValueError) and message.startswith("invalid literal for int() with base 10:"):
        return "Invalid integer literal while parsing resume dates; value redacted."
    return f"{type(exc).__name__} details redacted to protect resume data."


def _log_resume_extraction_failure(exc: Exception) -> None:
    """Log sanitized exception context and one safe record per traceback frame."""
    logger.warning(
        "Resume extraction failed (%s): %s",
        type(exc).__name__,
        _safe_resume_exception_message(exc),
    )
    # Single-line records remain visible in terminal and log collectors that
    # truncate multiline messages. Do not use logger.exception(), which would
    # include the untrusted exception message.
    for frame in traceback.extract_tb(exc.__traceback__):
        logger.warning(
            "Resume extraction traceback frame: file=%s function=%s line=%d",
            Path(frame.filename).name,
            frame.name,
            frame.lineno,
        )


app = FastAPI(
    title="IntelliHire API",
    description="AI-powered recruitment decision-support platform",
    version="2.0.0",
)

RESUME_DIR = PROJECT_ROOT / "uploads" / "resumes"
LEGACY_RESUME_DIRS = (PROJECT_ROOT / "backend" / "uploads" / "resumes",)
MAX_RESUME_BYTES = 10 * 1024 * 1024
RESUME_DIR.mkdir(parents=True, exist_ok=True)

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    user: User
    claims: TokenClaims


def get_db():
    db = SessionLocal()
    try:
        yield db
    except SQLAlchemyError:
        db.rollback()
        raise
    finally:
        db.close()


@app.exception_handler(OperationalError)
async def database_unavailable_handler(request, exc):
    logger.error("Database connection unavailable (%s)", type(exc).__name__)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "The database is temporarily unavailable."},
    )


@app.exception_handler(IntegrityError)
async def database_integrity_handler(request, exc):
    logger.warning("Database constraint rejected a request")
    return JSONResponse(
        status_code=status.HTTP_409_CONFLICT,
        content={"detail": "The request conflicts with existing database data."},
    )


@app.exception_handler(SQLAlchemyError)
async def database_error_handler(request, exc):
    logger.error("Database operation failed (%s)", type(exc).__name__)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "A database operation failed."},
    )


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(request, exc):
    """Log safe validation metadata for recruiter Q&A without logging request values."""
    if request.url.path.endswith("/assistant/ask"):
        known_fields = {"question", "application_ids", "context_questions"}
        fields = sorted({
            str(part)
            for error in exc.errors()
            for part in error.get("loc", ())
            if isinstance(part, str) and part in known_fields
        }) or ["request"]
        categories = sorted({
            "missing" if error.get("type") == "missing" else
            "invalid_type" if str(error.get("type", "")).endswith("type") else
            "constraint"
            for error in exc.errors()
        })
        logger.warning(
            "Recruiter assistant request validation failed: fields=%s categories=%s",
            ",".join(fields),
            ",".join(categories),
        )
    # Preserve FastAPI's normal 422 response contract. The validation errors
    # are never logged with their input values or request body.
    return await request_validation_exception_handler(request, exc)


@app.exception_handler(Exception)
async def unexpected_error_handler(request, exc):
    logger.exception("Unhandled API error (%s)", type(exc).__name__)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error."},
    )


def require_roles(*allowed_roles: str):
    def dependency(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> User:
        if principal.user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to perform this action.",
            )
        return principal.user

    return dependency


def get_current_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> AuthenticatedPrincipal:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        claims = decode_access_token(credentials.credentials)
    except AuthConfigurationError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is not configured on this server.",
        ) from None
    except InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from None

    revoked = db.query(RevokedToken.jti).filter(RevokedToken.jti == claims.jti).first()
    if revoked:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = db.query(User).filter(User.id == claims.user_id).first()
    if user is None or user.role != claims.role or user.role not in {"recruiter", "candidate"}:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return AuthenticatedPrincipal(user=user, claims=claims)


def _auth_token_response(user: User) -> TokenResponse:
    token, _ = create_access_token(user.id, user.role)
    return TokenResponse(
        access_token=token,
        expires_in=access_token_lifetime(),
        user=user,
    )


def _assert_auth_configured() -> None:
    try:
        access_token_lifetime()
        # Token signing checks secret length.
        create_access_token(1, "candidate")
    except AuthConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is not configured on this server.",
        ) from exc


@app.get("/")
def root():
    return {"message": "Welcome to IntelliHire API", "status": "running"}


@app.post("/auth/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
@app.post("/users", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def register_user(user: UserRegister, db: Session = Depends(get_db)):
    _assert_auth_configured()
    email = user.email.lower()
    if db.query(User.id).filter(func.lower(User.email) == email).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )
    new_user = User(
        name=user.name,
        email=email,
        role=user.role,
        password_hash=hash_password(user.password),
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return new_user


@app.post("/auth/setup-password", status_code=status.HTTP_204_NO_CONTENT)
def setup_legacy_password(request: PasswordSetupRequest, db: Session = Depends(get_db)):
    _assert_auth_configured()
    token_hash = hash_setup_token(request.setup_token)
    setup = (
        db.query(AccountSetupToken)
        .join(User, AccountSetupToken.user_id == User.id)
        .filter(func.lower(User.email) == request.email.lower())
        .with_for_update()
        .first()
    )
    now = datetime.now(timezone.utc)
    if (
        setup is None
        or setup.used_at is not None
        or setup.expires_at <= now
        or not hmac.compare_digest(setup.token_hash, token_hash)
        or setup.user.password_hash is not None
        or setup.user.role not in {"recruiter", "candidate"}
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired account setup credentials.",
        )
    setup.user.password_hash = hash_password(request.new_password)
    setup.used_at = now
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post("/auth/login", response_model=TokenResponse)
def login(credentials: LoginRequest, db: Session = Depends(get_db)):
    _assert_auth_configured()
    user = db.query(User).filter(func.lower(User.email) == credentials.email.lower()).first()
    if (
        user is None
        or user.role not in {"recruiter", "candidate"}
        or not verify_password(credentials.password, user.password_hash)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password, or password setup is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _auth_token_response(user)


@app.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    response: Response,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    db: Session = Depends(get_db),
):
    expires_at = datetime.fromtimestamp(principal.claims.expires_at, timezone.utc)
    db.add(RevokedToken(jti=principal.claims.jti, expires_at=expires_at))
    db.commit()
    response.status_code = status.HTTP_204_NO_CONTENT
    return response


@app.get("/users/me", response_model=UserResponse)
def get_me(user: User = Depends(require_roles("recruiter", "candidate"))):
    return user


@app.get("/users", response_model=list[UserResponse])
def get_relevant_candidates(
    recruiter: User = Depends(require_roles("recruiter")),
    db: Session = Depends(get_db),
):
    return (
        db.query(User)
        .join(Application, Application.candidate_id == User.id)
        .join(Job, Job.id == Application.job_id)
        .filter(Job.recruiter_id == recruiter.id, User.role == "candidate")
        .distinct()
        .order_by(User.id.asc())
        .all()
    )


@app.post("/jobs", response_model=JobResponse)
def create_job(
    job: JobCreate,
    recruiter: User = Depends(require_roles("recruiter")),
    db: Session = Depends(get_db),
):
    new_job = Job(
        recruiter_id=recruiter.id,
        title=job.title,
        description=job.description,
        location=job.location,
        structured_analysis=analyze_job_description(job.description, job.title).model_dump(mode="json"),
    )
    db.add(new_job)
    db.commit()
    db.refresh(new_job)
    return new_job


def _job_is_currently_analyzed(job: Job) -> bool:
    versions = jd_source_versions(job.structured_analysis or {})
    analysis = job.structured_analysis or {}
    return (
        versions == {"jd_analyzer": JD_ANALYZER_VERSION, "skill_catalog": SKILL_CATALOG_VERSION}
        and analysis.get("analysis_source_fingerprint") == jd_analysis_source_fingerprint(job.title, job.description)
    )


def _resume_is_currently_analyzed(resume: Resume) -> bool:
    versions = resume_source_versions(resume.structured_analysis or {})
    analysis = resume.structured_analysis or {}
    return (
        versions == {"resume_analyzer": RESUME_ANALYZER_VERSION, "skill_catalog": SKILL_CATALOG_VERSION}
        and analysis.get("analysis_source_fingerprint") == resume_analysis_source_fingerprint(resume.extracted_text or "")
    )


@app.get("/jobs/{job_id}/analysis", response_model=JobDescriptionIntelligence)
def get_job_analysis(
    job_id: int,
    user: User = Depends(require_roles("recruiter", "candidate")),
    db: Session = Depends(get_db),
):
    query = db.query(Job).filter(Job.id == job_id)
    if user.role == "recruiter":
        query = query.filter(Job.recruiter_id == user.id)
    job = query.first()
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.structured_analysis is None:
        raise HTTPException(
            status_code=404,
            detail="Job description analysis is not available. Use Reanalyse Job Description to generate it.",
        )
    return {**job.structured_analysis, "is_stale": not _job_is_currently_analyzed(job)}


@app.post("/jobs/{job_id}/analysis/reanalyze", response_model=JobDescriptionIntelligence)
def reanalyze_job_analysis(
    job_id: int,
    recruiter: User = Depends(require_roles("recruiter")),
    db: Session = Depends(get_db),
):
    job = db.query(Job).filter(Job.id == job_id, Job.recruiter_id == recruiter.id).first()
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    try:
        analysis = analyze_job_description(job.description, job.title).model_dump(mode="json")
        job.structured_analysis = analysis
        db.commit()
        return {**analysis, "is_stale": False}
    except Exception:
        db.rollback()
        logger.exception("Job description reanalysis failed: job_id=%s recruiter_id=%s", job.id, recruiter.id)
        raise HTTPException(status_code=422, detail="Job description could not be reanalyzed.")


@app.get("/jobs", response_model=list[JobResponse])
def get_jobs(
    user: User = Depends(require_roles("recruiter", "candidate")),
    db: Session = Depends(get_db),
):
    query = db.query(Job)
    if user.role == "recruiter":
        query = query.filter(Job.recruiter_id == user.id)
    return query.order_by(Job.created_at.desc()).all()


@app.get("/jobs/{job_id}", response_model=JobResponse)
def get_job(
    job_id: int,
    user: User = Depends(require_roles("recruiter", "candidate")),
    db: Session = Depends(get_db),
):
    query = db.query(Job).filter(Job.id == job_id)
    if user.role == "recruiter":
        query = query.filter(Job.recruiter_id == user.id)
    job = query.first()
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return job


def _resume_access_query(db: Session, candidate_id: int, requester: User):
    query = db.query(Resume).filter(Resume.candidate_id == candidate_id)
    if requester.role == "candidate":
        if requester.id != candidate_id:
            raise HTTPException(status_code=404, detail="Resume not found.")
        return query
    if requester.role != "recruiter":
        raise HTTPException(status_code=403, detail="You do not have permission to view this resume.")

    authorized = (
        db.query(Application.id)
        .join(Job, Job.id == Application.job_id)
        .filter(
            Application.candidate_id == candidate_id,
            Job.recruiter_id == requester.id,
        )
        .first()
    )
    if authorized is None:
        raise HTTPException(status_code=404, detail="Resume not found.")
    return query


def _resolve_resume_file(resume: Resume) -> Path:
    stored = Path(resume.file_path)
    if stored.is_absolute():
        candidate_paths = (stored,)
    else:
        candidate_paths = (
            PROJECT_ROOT / stored,
            PROJECT_ROOT / "backend" / stored,
        )
    allowed_roots = (RESUME_DIR.resolve(), *(path.resolve() for path in LEGACY_RESUME_DIRS))
    for path in candidate_paths:
        resolved = path.resolve()
        if resolved.is_file() and any(
            resolved == root or root in resolved.parents for root in allowed_roots
        ):
            return resolved
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="The resume file is missing from storage.",
    )


@app.get("/resumes/{candidate_id}", response_model=ResumeResponse)
def get_candidate_resume(
    candidate_id: int,
    user: User = Depends(require_roles("recruiter", "candidate")),
    db: Session = Depends(get_db),
):
    resume = _resume_access_query(db, candidate_id, user).first()
    if resume is None:
        raise HTTPException(status_code=404, detail="Resume not found.")
    _resolve_resume_file(resume)
    return resume


@app.get("/resumes/{candidate_id}/analysis", response_model=ResumeIntelligence)
def get_candidate_resume_analysis(
    candidate_id: int,
    user: User = Depends(require_roles("recruiter", "candidate")),
    db: Session = Depends(get_db),
):
    resume = _resume_access_query(db, candidate_id, user).first()
    if resume is None:
        raise HTTPException(status_code=404, detail="Resume not found.")
    if resume.structured_analysis is None:
        result = analyze_resume_intelligence(resume.extracted_text or "")
        resume.structured_analysis = result.model_dump(mode="json")
        db.commit()
    return {**resume.structured_analysis, "is_stale": not _resume_is_currently_analyzed(resume)}


@app.post("/resumes/{candidate_id}/analysis/reanalyze", response_model=ResumeIntelligence)
def reanalyze_candidate_resume(
    candidate_id: int,
    candidate: User = Depends(require_roles("candidate")),
    db: Session = Depends(get_db),
):
    if candidate_id != candidate.id:
        raise HTTPException(status_code=404, detail="Resume not found.")
    resume = db.query(Resume).filter(Resume.candidate_id == candidate.id).first()
    if resume is None:
        raise HTTPException(status_code=404, detail="Resume not found.")
    if not (resume.extracted_text or "").strip():
        raise HTTPException(status_code=422, detail="Resume has no readable extracted text.")
    try:
        analysis = analyze_resume_intelligence(resume.extracted_text).model_dump(mode="json")
        resume.structured_analysis = analysis
        db.commit()
        return {**analysis, "is_stale": False}
    except Exception:
        db.rollback()
        logger.exception("Resume reanalysis failed: candidate_id=%s resume_id=%s", candidate.id, resume.id)
        raise HTTPException(status_code=422, detail="Resume could not be reanalyzed.")


@app.get("/resumes/{candidate_id}/file")
def download_candidate_resume(
    candidate_id: int,
    user: User = Depends(require_roles("recruiter", "candidate")),
    db: Session = Depends(get_db),
):
    resume = _resume_access_query(db, candidate_id, user).first()
    if resume is None:
        raise HTTPException(status_code=404, detail="Resume not found.")
    file_path = _resolve_resume_file(resume)
    extension = Path(resume.filename).suffix.lower()
    media_type = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }.get(extension)
    if media_type is None:
        raise HTTPException(status_code=415, detail="This resume file type cannot be downloaded.")
    return FileResponse(
        path=file_path,
        media_type=media_type,
        filename=Path(resume.filename).name,
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
    )


@app.post("/resumes/upload", response_model=ResumeResponse)
async def upload_resume(
    file: UploadFile = File(...),
    candidate_id: int | None = Query(default=None, gt=0),
    candidate: User = Depends(require_roles("candidate")),
    db: Session = Depends(get_db),
):
    if candidate_id is not None and candidate_id != candidate.id:
        raise HTTPException(status_code=403, detail="You cannot upload a resume for another user.")
    original_name = Path((file.filename or "").replace("\\", "/")).name
    if not original_name:
        raise HTTPException(status_code=400, detail="A filename is required.")
    extension = Path(original_name).suffix.lower()
    if extension not in {".pdf", ".docx"}:
        raise HTTPException(status_code=415, detail="Only PDF and DOCX resumes are supported.")

    contents = await file.read(MAX_RESUME_BYTES + 1)
    await file.close()
    if len(contents) > MAX_RESUME_BYTES:
        raise HTTPException(status_code=413, detail="Resume exceeds the 10 MiB upload limit.")
    if extension == ".pdf" and not contents.startswith(b"%PDF-"):
        raise HTTPException(status_code=415, detail="The uploaded file is not a valid PDF.")
    if extension == ".docx" and not contents.startswith(b"PK\x03\x04"):
        raise HTTPException(status_code=415, detail="The uploaded file is not a valid DOCX document.")

    display_name = re.sub(r"[\x00-\x1f\x7f]", "", original_name).strip()[:160]
    stored_name = f"{candidate.id}_{uuid.uuid4().hex}{extension}"
    file_path = (RESUME_DIR / stored_name).resolve()
    if RESUME_DIR.resolve() not in file_path.parents:
        raise HTTPException(status_code=400, detail="Invalid resume filename.")
    RESUME_DIR.mkdir(parents=True, exist_ok=True)

    try:
        with file_path.open("xb") as output:
            output.write(contents)
        parsed = extract_resume_document(contents, original_name)
        extracted_text = parsed.text
        structured_analysis = analyze_resume_intelligence(
            extracted_text,
            extraction_warnings=parsed.warnings,
        ).model_dump(mode="json")
    except DocumentParsingError as exc:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
    except HTTPException:
        file_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        file_path.unlink(missing_ok=True)
        _log_resume_extraction_failure(exc)
        raise HTTPException(
            status_code=422,
            detail="Could not extract text from this resume. Check that the file is valid.",
        ) from None

    resume = db.query(Resume).filter(Resume.candidate_id == candidate.id).first()
    if resume is None:
        resume = Resume(
            candidate_id=candidate.id,
            filename=display_name,
            file_path=str(file_path),
            extracted_text=extracted_text,
            structured_analysis=structured_analysis,
        )
        db.add(resume)
    else:
        # Keep previously uploaded files on disk; only update the active pointer.
        resume.filename = display_name
        resume.file_path = str(file_path)
        resume.extracted_text = extracted_text
        resume.structured_analysis = structured_analysis
    try:
        db.commit()
        db.refresh(resume)
    except SQLAlchemyError:
        file_path.unlink(missing_ok=True)
        raise
    return resume


@app.post("/applications", response_model=ApplicationResponse)
def create_application(
    application: ApplicationCreate,
    candidate: User = Depends(require_roles("candidate")),
    db: Session = Depends(get_db),
):
    if application.candidate_id is not None and application.candidate_id != candidate.id:
        raise HTTPException(status_code=403, detail="You cannot apply on behalf of another candidate.")
    job = db.query(Job).filter(Job.id == application.job_id).first()
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    existing = db.query(Application.id).filter(
        Application.job_id == job.id,
        Application.candidate_id == candidate.id,
    ).first()
    if existing:
        raise HTTPException(status_code=409, detail="You have already applied to this job.")
    resume = db.query(Resume).filter(Resume.candidate_id == candidate.id).first()
    if resume is None:
        raise HTTPException(status_code=400, detail="Upload a resume before applying.")
    if not resume.extracted_text or not resume.extracted_text.strip():
        raise HTTPException(status_code=422, detail="Your resume has no readable extracted text.")

    resume_sections = analyze_resume_with_ai(resume.extracted_text)
    jd_sections = analyze_jd_with_ai(job.description)
    ats_result = calculate_ats_score(resume_sections, jd_sections)
    semantic_result = analyze_resume_against_jd(resume_sections, jd_sections)
    ats_score = ats_result["overall_ats_score"]
    semantic_score = semantic_result["overall_semantic_score"]
    combined_score = round(ats_score * 0.5 + semantic_score * 0.5, 2)

    new_application = Application(
        job_id=job.id,
        candidate_id=candidate.id,
        ats_score=ats_score,
        semantic_score=semantic_score,
        combined_score=combined_score,
    )
    db.add(new_application)
    try:
        db.commit()
        db.refresh(new_application)
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="You have already applied to this job.") from None
    return new_application


@app.get("/applications", response_model=list[ApplicationResponse])
def get_applications(
    user: User = Depends(require_roles("recruiter", "candidate")),
    db: Session = Depends(get_db),
):
    query = db.query(Application).options(selectinload(Application.candidate))
    if user.role == "candidate":
        query = query.filter(Application.candidate_id == user.id)
    else:
        query = query.join(Job, Job.id == Application.job_id).filter(Job.recruiter_id == user.id)
    return query.order_by(Application.applied_at.desc()).all()


@app.get("/applications/{application_id}", response_model=ApplicationResponse)
def get_application(
    application_id: int,
    user: User = Depends(require_roles("recruiter", "candidate")),
    db: Session = Depends(get_db),
):
    query = db.query(Application).options(selectinload(Application.candidate)).filter(
        Application.id == application_id
    )
    if user.role == "candidate":
        query = query.filter(Application.candidate_id == user.id)
    else:
        query = query.join(Job, Job.id == Application.job_id).filter(Job.recruiter_id == user.id)
    application = query.first()
    if application is None:
        raise HTTPException(status_code=404, detail="Application not found.")
    return application


def _video_accessible_application(application_id: int, user: User, db: Session) -> Application:
    query = db.query(Application).filter(Application.id == application_id)
    if user.role == "candidate":
        query = query.filter(Application.candidate_id == user.id)
    else:
        query = query.join(Job, Job.id == Application.job_id).filter(Job.recruiter_id == user.id)
    application = query.first()
    if application is None:
        raise HTTPException(status_code=404, detail="Application not found.")
    return application


def _active_application_video(application_id: int, candidate_id: int, db: Session, *, lock: bool = False):
    query = db.query(VideoIntroduction).filter(
        VideoIntroduction.application_id == application_id,
        VideoIntroduction.candidate_id == candidate_id,
        VideoIntroduction.is_active.is_(True),
    )
    if lock:
        query = query.with_for_update()
    video = query.first()
    if video is None:
        raise HTTPException(status_code=404, detail="No active video introduction was uploaded for this application.")
    return video


@app.post("/applications/{application_id}/video", response_model=VideoIntroductionResponse, status_code=status.HTTP_201_CREATED)
async def upload_application_video(
    application_id: int,
    file: UploadFile = File(...),
    candidate: User = Depends(require_roles("candidate")),
    db: Session = Depends(get_db),
):
    application = _video_accessible_application(application_id, candidate, db)
    if application.candidate_id != candidate.id:
        raise HTTPException(status_code=403, detail="Only the candidate on this application can upload a video introduction.")
    try:
        filename, storage_key, file_size, media = await save_video_upload(file)
    except VideoServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None

    active = db.query(VideoIntroduction).filter(
        VideoIntroduction.application_id == application.id,
        VideoIntroduction.is_active.is_(True),
    ).with_for_update().first()
    if active is not None:
        active.is_active = False
    record = VideoIntroduction(
        candidate_id=candidate.id,
        application_id=application.id,
        original_filename=filename,
        storage_key=storage_key,
        file_size_bytes=file_size,
        duration_seconds=media["duration_seconds"],
        mime_type=media["mime_type"],
        container_format=media["container_format"],
        audio_codec=media.get("audio_codec"),
        status="uploaded",
        audio_extraction_status="pending",
        transcription_status="pending",
        transcript_segments=[],
        is_active=True,
    )
    db.add(record)
    try:
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        try:
            resolve_storage_key(storage_key).unlink(missing_ok=True)
        except VideoServiceError:
            pass
        raise
    db.refresh(record)
    return record


@app.get("/applications/{application_id}/video", response_model=VideoIntroductionResponse)
def get_application_video(
    application_id: int,
    user: User = Depends(require_roles("recruiter", "candidate")),
    db: Session = Depends(get_db),
):
    application = _video_accessible_application(application_id, user, db)
    return _active_application_video(application.id, application.candidate_id, db)


@app.post("/applications/{application_id}/video/process", response_model=VideoTranscriptResponse)
def process_application_video(
    application_id: int,
    candidate: User = Depends(require_roles("candidate")),
    db: Session = Depends(get_db),
):
    application = _video_accessible_application(application_id, candidate, db)
    if application.candidate_id != candidate.id:
        raise HTTPException(status_code=403, detail="Only the candidate on this application can process a video introduction.")
    video = _active_application_video(application.id, candidate.id, db, lock=True)
    if video.status == "completed" and video.transcript_text and video.transcript_segments:
        return video
    if video.status in {"validating", "extracting_audio", "transcribing"}:
        updated = video.updated_at
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=timezone.utc)
        if (datetime.now(timezone.utc) - updated).total_seconds() < 900:
            raise HTTPException(status_code=409, detail="Video processing is already in progress.")

    stage = "validating"
    video.status = stage
    video.processing_error = None
    db.commit()
    try:
        video_path = resolve_storage_key(video.storage_key)
        media = inspect_video(video_path)
        if media["duration_seconds"] > 300:
            raise VideoServiceError("Video duration exceeds the 5-minute limit.", 413)
        stage = "extracting_audio"
        video.status = stage
        video.audio_extraction_status = "processing"
        db.commit()
        with tempfile.TemporaryDirectory(prefix="intellihire-audio-") as temporary_directory:
            wav_path = Path(temporary_directory) / "audio.wav"
            extract_audio_wav(video_path, wav_path)
            video.audio_extraction_status = "completed"
            stage = "transcribing"
            video.status = stage
            video.transcription_status = "processing"
            db.commit()
            transcription = transcribe_wav(wav_path)

        video.transcript_text = transcription["transcript_text"]
        video.transcript_segments = transcription["transcript_segments"]
        video.language = transcription.get("language")
        video.transcription_model = transcription["model_identifier"]
        video.audio_extraction_status = "completed"
        video.transcription_status = "completed"
        video.status = "completed"
        video.processing_error = None
        db.commit()
        db.refresh(video)
        return video
    except VideoServiceError as exc:
        db.rollback()
        failed = db.query(VideoIntroduction).filter(VideoIntroduction.id == video.id).first()
        if failed is not None:
            failed.status = "failed"
            failed.processing_error = str(exc)[:500]
            if stage == "extracting_audio":
                failed.audio_extraction_status = "failed"
            elif stage == "transcribing":
                failed.transcription_status = "failed"
            db.commit()
        logger.warning("Video processing rejected: video_id=%s stage=%s error_type=%s", video.id, stage, type(exc).__name__)
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
    except Exception as exc:
        db.rollback()
        failed = db.query(VideoIntroduction).filter(VideoIntroduction.id == video.id).first()
        if failed is not None:
            failed.status = "failed"
            failed.processing_error = "Video processing failed. Try again or contact support."
            if stage == "extracting_audio":
                failed.audio_extraction_status = "failed"
            elif stage == "transcribing":
                failed.transcription_status = "failed"
            db.commit()
        logger.error("Video processing failed: video_id=%s stage=%s error_type=%s", video.id, stage, type(exc).__name__)
        raise HTTPException(status_code=500, detail="Video processing failed. Try again or contact support.") from None


@app.get("/applications/{application_id}/video/transcript", response_model=VideoTranscriptResponse)
def get_application_video_transcript(
    application_id: int,
    user: User = Depends(require_roles("recruiter", "candidate")),
    db: Session = Depends(get_db),
):
    application = _video_accessible_application(application_id, user, db)
    video = _active_application_video(application.id, application.candidate_id, db)
    if video.status != "completed" or not video.transcript_text:
        raise HTTPException(status_code=409, detail="Video transcription has not completed.")
    return video


def _video_intelligence_context(application_id: int, user: User, db: Session, *, require_current_sources: bool):
    application = _video_accessible_application(application_id, user, db)
    video = _active_application_video(application.id, application.candidate_id, db)
    if require_current_sources:
        if video.status == "failed" or video.transcription_status == "failed":
            detail = video.processing_error or "Video transcription failed. Process the video again before analysis."
            raise HTTPException(status_code=409, detail=detail)
        if video.status != "completed" or video.transcription_status != "completed":
            raise HTTPException(status_code=409, detail="Video transcription has not completed. Process the video before analysis.")
        if not (video.transcript_text or "").strip():
            raise HTTPException(status_code=422, detail="The video transcript is empty; analysis cannot be generated.")

    resume = db.query(Resume).filter(Resume.candidate_id == application.candidate_id).first()
    if resume is None:
        if require_current_sources:
            raise HTTPException(status_code=404, detail="Candidate resume was not found for this application.")
        return application, video, None, None, None, None
    job = db.query(Job).filter(Job.id == application.job_id).first()
    if job is None:
        if require_current_sources:
            raise HTTPException(status_code=404, detail="Job was not found for this application.")
        return application, video, resume, None, None, None
    resume_data = resume.structured_analysis
    job_data = job.structured_analysis
    if require_current_sources:
        if not resume_data:
            raise HTTPException(status_code=409, detail="Resume analysis is unavailable. Generate or reanalyze the candidate's resume analysis first.")
        if not job_data:
            raise HTTPException(status_code=409, detail="Job analysis is unavailable. Generate or reanalyze this job's structured analysis first.")
        if not _resume_is_currently_analyzed(resume):
            raise HTTPException(status_code=409, detail="Resume analysis is stale. Reanalyze the resume before generating video intelligence.")
        if not _job_is_currently_analyzed(job):
            raise HTTPException(status_code=409, detail="Job analysis is stale. Reanalyze the job before generating video intelligence.")
        try:
            resume_data = ResumeIntelligence.model_validate(resume_data).model_dump(mode="json")
            job_data = JobDescriptionIntelligence.model_validate(job_data).model_dump(mode="json")
        except ValidationError:
            logger.warning("Video intelligence source analysis failed validation: application_id=%s", application.id)
            raise HTTPException(status_code=422, detail="Structured resume or job analysis is malformed. Reanalyze the source before continuing.") from None
    return application, video, resume, job, resume_data, job_data


def _video_intelligence_response(record: VideoTranscriptAnalysis, application: Application, video: VideoIntroduction, *, is_stale: bool):
    return VideoIntelligenceResponse.model_validate({
        "id": record.id,
        "video_id": video.id,
        "application_id": application.id,
        "candidate_id": application.candidate_id,
        "analyzer_version": record.analyzer_version,
        "skill_catalog_version": record.skill_catalog_version,
        "source_fingerprint": record.source_fingerprint,
        "version_metadata": record.version_metadata or {},
        "analysis": record.analysis,
        "created_at": record.created_at,
        "is_stale": is_stale,
    })


def _generate_video_intelligence(application_id: int, user: User, db: Session):
    application, video, resume, job, resume_data, job_data = _video_intelligence_context(
        application_id, user, db, require_current_sources=True
    )
    try:
        fingerprint = video_intelligence_source_fingerprint(video, resume_data, job_data)
        versions = video_intelligence_version_metadata(video, resume_data, job_data)
        existing = db.query(VideoTranscriptAnalysis).filter(
            VideoTranscriptAnalysis.video_id == video.id,
            VideoTranscriptAnalysis.source_fingerprint == fingerprint,
            VideoTranscriptAnalysis.analyzer_version == versions["video_intelligence"],
            VideoTranscriptAnalysis.skill_catalog_version == versions["skill_catalog"],
        ).first()
        if existing is not None:
            return _video_intelligence_response(existing, application, video, is_stale=False)
        analyzed = analyze_video_transcript(
            video.transcript_text,
            video.transcript_segments,
            resume_data,
            job_data,
        ).model_dump(mode="json")
        record = VideoTranscriptAnalysis(
            video_id=video.id,
            source_fingerprint=fingerprint,
            analyzer_version=versions["video_intelligence"],
            skill_catalog_version=versions["skill_catalog"],
            version_metadata=versions,
            analysis=analyzed,
        )
        db.add(record)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            existing = db.query(VideoTranscriptAnalysis).filter(
                VideoTranscriptAnalysis.video_id == video.id,
                VideoTranscriptAnalysis.source_fingerprint == fingerprint,
                VideoTranscriptAnalysis.analyzer_version == versions["video_intelligence"],
                VideoTranscriptAnalysis.skill_catalog_version == versions["skill_catalog"],
            ).first()
            if existing is None:
                raise
            return _video_intelligence_response(existing, application, video, is_stale=False)
        db.refresh(record)
        return _video_intelligence_response(record, application, video, is_stale=False)
    except VideoIntelligenceInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        logger.error("Video intelligence generation failed: application_id=%s video_id=%s error_type=%s", application.id, video.id, type(exc).__name__)
        raise HTTPException(status_code=500, detail="Video transcript analysis could not be generated. Try again later.") from None


@app.post("/applications/{application_id}/video-analysis", response_model=VideoIntelligenceResponse)
def generate_application_video_analysis(
    application_id: int,
    user: User = Depends(require_roles("candidate", "recruiter")),
    db: Session = Depends(get_db),
):
    return _generate_video_intelligence(application_id, user, db)


@app.get("/applications/{application_id}/video-analysis", response_model=VideoIntelligenceResponse)
def get_application_video_analysis(
    application_id: int,
    user: User = Depends(require_roles("candidate", "recruiter")),
    db: Session = Depends(get_db),
):
    application, video, resume, job, resume_data, job_data = _video_intelligence_context(
        application_id, user, db, require_current_sources=False
    )
    record = db.query(VideoTranscriptAnalysis).filter(
        VideoTranscriptAnalysis.video_id == video.id
    ).order_by(VideoTranscriptAnalysis.created_at.desc(), VideoTranscriptAnalysis.id.desc()).first()
    if record is None:
        raise HTTPException(status_code=404, detail="Video transcript analysis has not been generated.")
    current_sources = bool(
        resume is not None and job is not None and resume_data is not None and job_data is not None
        and _resume_is_currently_analyzed(resume) and _job_is_currently_analyzed(job)
    )
    is_stale = not current_sources
    if current_sources:
        try:
            resume_data = ResumeIntelligence.model_validate(resume_data).model_dump(mode="json")
            job_data = JobDescriptionIntelligence.model_validate(job_data).model_dump(mode="json")
            is_stale = video_analysis_is_stale(record, video, resume_data, job_data)
        except ValidationError:
            is_stale = True
    return _video_intelligence_response(record, application, video, is_stale=is_stale)


@app.post("/applications/{application_id}/video-analysis/reanalyze", response_model=VideoIntelligenceResponse)
def reanalyze_application_video_analysis(
    application_id: int,
    user: User = Depends(require_roles("candidate", "recruiter")),
    db: Session = Depends(get_db),
):
    return _generate_video_intelligence(application_id, user, db)


def _video_evidence_score_response(record: VideoEvidenceScore, *, is_stale: bool):
    return VideoEvidenceScoreResponse.model_validate({
        "id": record.id,
        "application_id": record.application_id,
        "candidate_id": record.candidate_id,
        "job_id": record.job_id,
        "video_id": record.video_id,
        "video_intelligence_analysis_id": record.video_intelligence_analysis_id,
        "video_intelligence_version": record.video_intelligence_version,
        "transcript_fingerprint": record.transcript_fingerprint,
        "resume_analysis_fingerprint": record.resume_analysis_fingerprint,
        "jd_analysis_fingerprint": record.jd_analysis_fingerprint,
        "source_fingerprint": record.source_fingerprint,
        "scoring_version": record.scoring_version,
        "weights": record.weights or {},
        "components": record.components or {},
        "final_score": record.final_score,
        "assessment_coverage": record.assessment_coverage,
        "available_component_count": record.available_component_count,
        "unavailable_component_count": record.unavailable_component_count,
        "available_components": record.available_components or [],
        "unavailable_components": record.unavailable_components or [],
        "unaddressed_requirements": record.unaddressed_requirements or [],
        "verification_questions": record.verification_questions or [],
        "consistency_findings": record.consistency_findings or {},
        "warnings": record.warnings or [],
        "disclaimer": record.disclaimer,
        "analysis_status": record.analysis_status,
        "staleness_metadata": record.staleness_metadata or {},
        "created_at": record.created_at,
        "calculated_at": record.calculated_at,
        "is_stale": is_stale,
    })


def _generate_video_evidence_score(application_id: int, recruiter: User, db: Session):
    application, video, resume, job, resume_data, job_data = _video_intelligence_context(
        application_id, recruiter, db, require_current_sources=True
    )
    intelligence_record = db.query(VideoTranscriptAnalysis).filter(
        VideoTranscriptAnalysis.video_id == video.id
    ).order_by(VideoTranscriptAnalysis.created_at.desc(), VideoTranscriptAnalysis.id.desc()).first()
    if intelligence_record is None:
        raise HTTPException(status_code=409, detail="Video transcript intelligence is unavailable. Generate video analysis before scoring.")
    try:
        resume_data = ResumeIntelligence.model_validate(resume_data).model_dump(mode="json")
        job_data = JobDescriptionIntelligence.model_validate(job_data).model_dump(mode="json")
    except ValidationError:
        raise HTTPException(status_code=422, detail="Structured resume or job analysis is malformed. Reanalyze the source before scoring.") from None
    if video_analysis_is_stale(intelligence_record, video, resume_data, job_data):
        raise HTTPException(status_code=409, detail="Video transcript intelligence is stale. Reanalyze video intelligence before scoring.")
    try:
        weights = get_video_evidence_weights()
    except ValueError:
        logger.exception("Video evidence score configuration is invalid")
        raise HTTPException(status_code=503, detail="Video evidence scoring is temporarily unavailable because its configuration is invalid.") from None
    fingerprints = video_evidence_fingerprints(video, intelligence_record, resume_data, job_data, weights)
    existing = db.query(VideoEvidenceScore).filter(
        VideoEvidenceScore.application_id == application.id,
        VideoEvidenceScore.scoring_version == VIDEO_EVIDENCE_SCORING_VERSION,
        VideoEvidenceScore.source_fingerprint == fingerprints["source_fingerprint"],
    ).first()
    if existing is not None:
        return _video_evidence_score_response(existing, is_stale=False)
    try:
        result = score_video_evidence(video, intelligence_record, resume_data, job_data, weights)
        version_info = {
            "video_intelligence_id": intelligence_record.id,
            "video_intelligence_version": intelligence_record.analyzer_version,
            "skill_catalog_version": intelligence_record.skill_catalog_version,
            "scoring_version": result["scoring_version"],
            "weights": weights,
        }
        record = VideoEvidenceScore(
            application_id=application.id,
            candidate_id=application.candidate_id,
            job_id=application.job_id,
            video_id=video.id,
            video_intelligence_analysis_id=intelligence_record.id,
            video_intelligence_version=intelligence_record.analyzer_version,
            transcript_fingerprint=fingerprints["transcript_fingerprint"],
            resume_analysis_fingerprint=fingerprints["resume_analysis_fingerprint"],
            jd_analysis_fingerprint=fingerprints["jd_analysis_fingerprint"],
            source_fingerprint=fingerprints["source_fingerprint"],
            scoring_version=result["scoring_version"],
            weights=weights,
            components=result["components"],
            final_score=result["final_score"],
            assessment_coverage=result["assessment_coverage"],
            available_component_count=result["available_component_count"],
            unavailable_component_count=result["unavailable_component_count"],
            available_components=result["available_components"],
            unavailable_components=result["unavailable_components"],
            unaddressed_requirements=result["unaddressed_requirements"],
            verification_questions=result["verification_questions"],
            consistency_findings=result["consistency_findings"],
            warnings=result["warnings"],
            disclaimer=result["disclaimer"],
            analysis_status=result["analysis_status"],
            staleness_metadata=version_info,
        )
        db.add(record)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            existing = db.query(VideoEvidenceScore).filter(
                VideoEvidenceScore.application_id == application.id,
                VideoEvidenceScore.scoring_version == result["scoring_version"],
                VideoEvidenceScore.source_fingerprint == fingerprints["source_fingerprint"],
            ).first()
            if existing is None:
                raise
            return _video_evidence_score_response(existing, is_stale=False)
        db.refresh(record)
        return _video_evidence_score_response(record, is_stale=False)
    except VideoEvidenceScoringInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except HTTPException:
        raise
    except Exception:
        db.rollback()
        logger.exception("Video evidence score generation failed: application_id=%s video_id=%s", application.id, video.id)
        raise HTTPException(status_code=500, detail="Video evidence score could not be generated. Try again later.") from None


@app.post("/applications/{application_id}/video-score", response_model=VideoEvidenceScoreResponse)
def generate_application_video_score(
    application_id: int,
    recruiter: User = Depends(require_roles("recruiter")),
    db: Session = Depends(get_db),
):
    return _generate_video_evidence_score(application_id, recruiter, db)


@app.post("/applications/{application_id}/video-score/reanalyze", response_model=VideoEvidenceScoreResponse)
def reanalyze_application_video_score(
    application_id: int,
    recruiter: User = Depends(require_roles("recruiter")),
    db: Session = Depends(get_db),
):
    return _generate_video_evidence_score(application_id, recruiter, db)


@app.get("/applications/{application_id}/video-score", response_model=VideoEvidenceScoreResponse)
def get_application_video_score(
    application_id: int,
    recruiter: User = Depends(require_roles("recruiter")),
    db: Session = Depends(get_db),
):
    application = _video_accessible_application(application_id, recruiter, db)
    record = db.query(VideoEvidenceScore).filter(
        VideoEvidenceScore.application_id == application.id
    ).order_by(VideoEvidenceScore.calculated_at.desc(), VideoEvidenceScore.id.desc()).first()
    if record is None:
        raise HTTPException(status_code=404, detail="Video Evidence Score has not been generated.")

    video = db.query(VideoIntroduction).filter(VideoIntroduction.id == record.video_id).first()
    active_video = db.query(VideoIntroduction).filter(
        VideoIntroduction.application_id == application.id,
        VideoIntroduction.is_active.is_(True),
    ).first()
    resume = db.query(Resume).filter(Resume.candidate_id == application.candidate_id).first()
    job = db.query(Job).filter(Job.id == application.job_id).first()
    is_stale = video is None or active_video is None or resume is None or job is None or active_video.id != record.video_id
    intelligence_record = None
    resume_data = resume.structured_analysis if resume else None
    job_data = job.structured_analysis if job else None
    if not is_stale:
        intelligence_record = db.query(VideoTranscriptAnalysis).filter(
            VideoTranscriptAnalysis.video_id == active_video.id
        ).order_by(VideoTranscriptAnalysis.created_at.desc(), VideoTranscriptAnalysis.id.desc()).first()
        is_stale = (
            intelligence_record is None or not resume_data or not job_data
            or not _resume_is_currently_analyzed(resume)
            or not _job_is_currently_analyzed(job)
        )
    if not is_stale:
        try:
            resume_data = ResumeIntelligence.model_validate(resume_data).model_dump(mode="json")
            job_data = JobDescriptionIntelligence.model_validate(job_data).model_dump(mode="json")
            is_stale = video_analysis_is_stale(intelligence_record, active_video, resume_data, job_data)
            weights = get_video_evidence_weights()
            is_stale = is_stale or video_evidence_score_is_stale(
                record, active_video, intelligence_record, resume_data, job_data, weights
            )
        except (ValidationError, ValueError):
            is_stale = True
    return _video_evidence_score_response(record, is_stale=is_stale)


def _unified_source_state(application: Application, db: Session) -> dict:
    """Load the latest source artifacts without generating or changing any of them."""
    job = db.query(Job).filter(Job.id == application.job_id).first()
    resume = db.query(Resume).filter(Resume.candidate_id == application.candidate_id).first()
    resume_data = resume.structured_analysis if resume else None
    job_data = job.structured_analysis if job else None
    sources_current = bool(
        resume and job and resume_data and job_data
        and _resume_is_currently_analyzed(resume)
        and _job_is_currently_analyzed(job)
    )
    matching = db.query(MatchingResult).filter(
        MatchingResult.application_id == application.id
    ).first()
    matching_stale = True
    if sources_current and matching is not None:
        try:
            resume_json = ResumeIntelligence.model_validate(resume_data).model_dump(mode="json")
            job_json = JobDescriptionIntelligence.model_validate(job_data).model_dump(mode="json")
            matching_stale = matching_result_is_stale(
                matching, resume_json, job_json, resume.extracted_text or "", job.title, job.description
            )
        except ValidationError:
            matching_stale = True

    video_record = db.query(VideoEvidenceScore).filter(
        VideoEvidenceScore.application_id == application.id
    ).order_by(VideoEvidenceScore.calculated_at.desc(), VideoEvidenceScore.id.desc()).first()
    video_stale = True
    video_payload = None
    if video_record is not None:
        video = db.query(VideoIntroduction).filter(VideoIntroduction.id == video_record.video_id).first()
        active_video = db.query(VideoIntroduction).filter(
            VideoIntroduction.application_id == application.id,
            VideoIntroduction.is_active.is_(True),
        ).first()
        intelligence = None
        if active_video is not None:
            intelligence = db.query(VideoTranscriptAnalysis).filter(
                VideoTranscriptAnalysis.video_id == active_video.id
            ).order_by(VideoTranscriptAnalysis.created_at.desc(), VideoTranscriptAnalysis.id.desc()).first()
        if sources_current and video is not None and active_video is not None and intelligence is not None:
            try:
                resume_json = ResumeIntelligence.model_validate(resume_data).model_dump(mode="json")
                job_json = JobDescriptionIntelligence.model_validate(job_data).model_dump(mode="json")
                video_stale = (
                    active_video.id != video_record.video_id
                    or video_analysis_is_stale(intelligence, active_video, resume_json, job_json)
                    or video_evidence_score_is_stale(
                        video_record, active_video, intelligence, resume_json, job_json,
                        get_video_evidence_weights(),
                    )
                )
            except (ValidationError, ValueError):
                video_stale = True
        video_payload = {
            "id": video_record.id,
            "video_id": video_record.video_id,
            "source_fingerprint": video_record.source_fingerprint,
            "scoring_version": video_record.scoring_version,
            "final_score": video_record.final_score,
            "is_stale": video_stale,
            "components": video_record.components or {},
            "analysis_status": video_record.analysis_status,
        }

    config = get_scoring_configuration()
    resume_payload = None
    job_payload = None
    if resume is not None:
        resume_payload = {
            "id": resume.id,
            "text": resume.extracted_text or "",
            "structured_analysis": resume_data or {},
            "is_current": bool(sources_current),
        }
    if job is not None:
        job_payload = {
            "id": job.id,
            "title": job.title,
            "description": job.description,
            "structured_analysis": job_data or {},
            "is_current": bool(sources_current),
        }
    matching_payload = None
    if matching is not None:
        matching_payload = {
            "application_id": matching.application_id,
            "source_hash": matching.source_hash,
            "version_metadata": matching.version_metadata or {},
            "semantic_similarity_score": matching.semantic_similarity_score,
            "analysis_status": matching.analysis_status,
            "model_identifier": matching.model_identifier,
            "is_stale": matching_stale,
        }
    fingerprints = unified_source_fingerprints(
        resume=resume_payload,
        job=job_payload,
        matching=matching_payload,
        video_score=video_payload,
        ats_configuration={
            "weights": config.ats_weights,
            "generic_keyword_stopwords": sorted(config.generic_keyword_stopwords),
        },
    )
    return {
        "job": job,
        "resume": resume,
        "resume_data": resume_data,
        "job_data": job_data,
        "sources_current": sources_current,
        "matching": matching,
        "matching_stale": matching_stale,
        "matching_payload": matching_payload,
        "video_record": video_record,
        "video_payload": video_payload,
        "video_stale": video_stale,
        "fingerprints": fingerprints,
        "config": config,
    }


def _unified_score_response(record: UnifiedCandidateEvaluation, *, is_stale: bool):
    return UnifiedCandidateEvaluationResponse.model_validate({
        "id": record.id,
        "application_id": record.application_id,
        "candidate_id": record.candidate_id,
        "job_id": record.job_id,
        "resume_score": record.resume_score,
        "video_analysis_score": record.video_analysis_score,
        "overall_score": record.overall_score,
        "configured_weights": record.configured_weights or {},
        "effective_weights": record.effective_weights or {},
        "contributions": record.contributions or {},
        "components": record.components or {},
        "available_components": record.available_components or [],
        "unavailable_components": record.unavailable_components or [],
        "available_component_count": record.available_component_count,
        "unavailable_component_count": record.unavailable_component_count,
        "analysis_status": record.analysis_status,
        "scoring_version": record.scoring_version,
        "resume_source_fingerprint": record.resume_source_fingerprint,
        "matching_source_fingerprint": record.matching_source_fingerprint,
        "video_source_fingerprint": record.video_source_fingerprint,
        "source_fingerprint": record.source_fingerprint,
        "source_fingerprints": record.source_fingerprints or {},
        "warnings": record.warnings or [],
        "created_at": record.created_at,
        "calculated_at": record.calculated_at,
        "is_stale": is_stale,
    })


def _unified_score_is_stale(record: UnifiedCandidateEvaluation, state: dict) -> bool:
    fingerprints = state["fingerprints"]
    return (
        not state["sources_current"]
        or record.scoring_version != UNIFIED_SCORING_VERSION
        or record.source_fingerprint != fingerprints["source_fingerprint"]
        or record.resume_source_fingerprint != fingerprints["resume_source_fingerprint"]
        or record.matching_source_fingerprint != fingerprints["matching_source_fingerprint"]
        or record.video_source_fingerprint != fingerprints["video_source_fingerprint"]
    )


def _generate_unified_evaluation(application_id: int, recruiter: User, db: Session):
    application = _matching_accessible_application(application_id, recruiter, db)
    state = _unified_source_state(application, db)
    if not state["sources_current"]:
        raise HTTPException(status_code=409, detail="Resume and job analyses must be current before generating the combined score.")
    try:
        resume_data = ResumeIntelligence.model_validate(state["resume_data"]).model_dump(mode="json")
        job_data = JobDescriptionIntelligence.model_validate(state["job_data"]).model_dump(mode="json")
        scoring_job = dict(job_data)
        scoring_job.update({"job_title": state["job"].title, "description": state["job"].description})
        experience = evaluate_experience_relevance(resume_data, scoring_job, state["config"])
        ats_result = calculate_evidence_ats_score(
            resume_data, scoring_job, experience, state["config"].ats_weights
        )
    except (ValidationError, ValueError):
        logger.exception("Unified evaluation source validation failed: application_id=%s", application.id)
        raise HTTPException(status_code=422, detail="Resume or job analysis could not be evaluated. Reanalyze the source and try again.") from None
    except Exception:
        logger.exception("Unified ATS calculation failed: application_id=%s", application.id)
        raise HTTPException(status_code=500, detail="The resume component could not be calculated. Try again later.") from None

    matching_payload = state["matching_payload"]
    semantic_score = None
    semantic_details = []
    reasons = {}
    if matching_payload and not state["matching_stale"] and matching_payload.get("analysis_status") == "completed":
        matching_record = state["matching"]
        candidate_semantic = matching_record.semantic_similarity_score
        if isinstance(candidate_semantic, (int, float)) and not isinstance(candidate_semantic, bool) and 0 <= candidate_semantic <= 100:
            semantic_score = float(candidate_semantic)
            semantic_details = matching_record.matching_evidence or []
    if semantic_score is None:
        reasons["semantic_similarity_score"] = (
            "A current, completed Phase 4 semantic matching result is unavailable. Generate or refresh matching first."
        )
    video_payload = state["video_payload"]
    video_score = None
    video_details = {}
    if video_payload and not state["video_stale"]:
        candidate_video_score = video_payload.get("final_score")
        if isinstance(candidate_video_score, (int, float)) and not isinstance(candidate_video_score, bool) and 0 <= candidate_video_score <= 100:
            video_score = float(candidate_video_score)
            video_details = video_payload.get("components") or {}
    if video_score is None:
        reasons["video_analysis_score"] = "A current Phase 6.3 Video Evidence Score is unavailable. Generate or refresh video analysis scoring first."
    if ats_result.get("score") is None:
        reasons["ats_score"] = next(iter(ats_result.get("warnings") or []), "Job-relevant ATS evidence is unavailable.")
    if ats_result.get("score") is None and semantic_score is None:
        reasons["resume_score"] = "Both the ATS score and semantic similarity are unavailable."

    result = calculate_unified_score(
        ats_score=ats_result.get("score"),
        semantic_similarity_score=semantic_score,
        video_analysis_score=video_score,
        ats_details=ats_result.get("breakdown"),
        semantic_details=semantic_details,
        video_details=video_details,
        unavailable_reasons=reasons,
    )
    fingerprints = state["fingerprints"]
    existing = db.query(UnifiedCandidateEvaluation).filter(
        UnifiedCandidateEvaluation.application_id == application.id,
        UnifiedCandidateEvaluation.scoring_version == UNIFIED_SCORING_VERSION,
        UnifiedCandidateEvaluation.source_fingerprint == fingerprints["source_fingerprint"],
    ).first()
    if existing:
        return _unified_score_response(existing, is_stale=False)
    warnings = list(ats_result.get("warnings") or [])
    warnings.extend(reasons.values())
    if result["analysis_status"] == "partial":
        warnings.append("This is a partial combined score. Unavailable evidence was omitted and remaining component weights were renormalized.")
    elif result["analysis_status"] == "unavailable":
        warnings.append("No scoring component had usable evidence; no overall score is reported.")
    record = UnifiedCandidateEvaluation(
        application_id=application.id,
        candidate_id=application.candidate_id,
        job_id=application.job_id,
        resume_score=result["resume_score"],
        video_analysis_score=result["video_analysis_score"],
        overall_score=result["overall_score"],
        configured_weights=result["configured_weights"],
        effective_weights=result["effective_weights"],
        contributions=result["contributions"],
        components=result["components"],
        available_components=result["available_components"],
        unavailable_components=result["unavailable_components"],
        available_component_count=result["available_component_count"],
        unavailable_component_count=result["unavailable_component_count"],
        analysis_status=result["analysis_status"],
        scoring_version=result["scoring_version"],
        resume_source_fingerprint=fingerprints["resume_source_fingerprint"],
        matching_source_fingerprint=fingerprints["matching_source_fingerprint"],
        video_source_fingerprint=fingerprints["video_source_fingerprint"],
        source_fingerprint=fingerprints["source_fingerprint"],
        source_fingerprints=fingerprints,
        warnings=list(dict.fromkeys(warnings)),
        calculated_at=datetime.now(timezone.utc),
    )
    db.add(record)
    try:
        db.commit()
        db.refresh(record)
    except IntegrityError:
        db.rollback()
        existing = db.query(UnifiedCandidateEvaluation).filter(
            UnifiedCandidateEvaluation.application_id == application.id,
            UnifiedCandidateEvaluation.scoring_version == UNIFIED_SCORING_VERSION,
            UnifiedCandidateEvaluation.source_fingerprint == fingerprints["source_fingerprint"],
        ).first()
        if existing is None:
            raise
        return _unified_score_response(existing, is_stale=False)
    except Exception:
        db.rollback()
        logger.exception("Unified evaluation persistence failed: application_id=%s", application.id)
        raise HTTPException(status_code=500, detail="The combined score could not be saved. Try again later.") from None
    return _unified_score_response(record, is_stale=False)


@app.post("/applications/{application_id}/unified-score", response_model=UnifiedCandidateEvaluationResponse)
def generate_unified_evaluation(
    application_id: int,
    recruiter: User = Depends(require_roles("recruiter")),
    db: Session = Depends(get_db),
):
    return _generate_unified_evaluation(application_id, recruiter, db)


@app.post("/applications/{application_id}/unified-score/recalculate", response_model=UnifiedCandidateEvaluationResponse)
def recalculate_unified_evaluation(
    application_id: int,
    recruiter: User = Depends(require_roles("recruiter")),
    db: Session = Depends(get_db),
):
    return _generate_unified_evaluation(application_id, recruiter, db)


@app.get("/applications/{application_id}/unified-score", response_model=UnifiedCandidateEvaluationResponse)
def get_unified_evaluation(
    application_id: int,
    recruiter: User = Depends(require_roles("recruiter")),
    db: Session = Depends(get_db),
):
    application = _matching_accessible_application(application_id, recruiter, db)
    record = db.query(UnifiedCandidateEvaluation).filter(
        UnifiedCandidateEvaluation.application_id == application.id
    ).order_by(UnifiedCandidateEvaluation.calculated_at.desc(), UnifiedCandidateEvaluation.id.desc()).first()
    if record is None:
        raise HTTPException(status_code=404, detail="Combined candidate evaluation has not been generated.")
    try:
        state = _unified_source_state(application, db)
        stale = _unified_score_is_stale(record, state)
    except Exception:
        logger.exception("Unified evaluation freshness check failed: application_id=%s", application.id)
        stale = True
    return _unified_score_response(record, is_stale=stale)


@app.get("/jobs/{job_id}/candidate-ranking", response_model=list[CandidateRankingItem])
def get_job_candidate_ranking(
    job_id: int,
    recruiter: User = Depends(require_roles("recruiter")),
    db: Session = Depends(get_db),
):
    job = db.query(Job).filter(Job.id == job_id, Job.recruiter_id == recruiter.id).first()
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    applications = db.query(Application).options(selectinload(Application.candidate)).filter(
        Application.job_id == job.id
    ).all()
    ranking_data = []
    for application in applications:
        record = db.query(UnifiedCandidateEvaluation).filter(
            UnifiedCandidateEvaluation.application_id == application.id
        ).order_by(UnifiedCandidateEvaluation.calculated_at.desc(), UnifiedCandidateEvaluation.id.desc()).first()
        stale = False
        if record is not None:
            stale = True
            try:
                stale = _unified_score_is_stale(record, _unified_source_state(application, db))
            except Exception:
                logger.exception("Candidate ranking freshness check failed: application_id=%s", application.id)
        ranking_data.append({
            "rank": None,
            "application_id": application.id,
            "candidate_id": application.candidate_id,
            "candidate_name": application.candidate.name if application.candidate else "Candidate",
            "job_id": job.id,
            "overall_score": record.overall_score if record else None,
            "resume_score": record.resume_score if record else None,
            "video_analysis_score": record.video_analysis_score if record else None,
            "analysis_status": record.analysis_status if record else "not_scored",
            "is_stale": stale,
            "calculated_at": record.calculated_at if record else None,
        })
    current = [
        item for item in ranking_data
        if not item["is_stale"]
        and item["analysis_status"] in {"completed", "partial"}
        and item["overall_score"] is not None
    ]
    current.sort(key=lambda item: (-item["overall_score"], item["application_id"]))
    for index, item in enumerate(current, start=1):
        item["rank"] = index
    current_ids = {item["application_id"] for item in current}
    ranking_data.sort(key=lambda item: (
        item["application_id"] not in current_ids,
        next((row["rank"] for row in current if row["application_id"] == item["application_id"]), 10**9),
        item["application_id"],
    ))
    return ranking_data


def _recruiter_assistant_freshness(application: Application, db: Session) -> dict:
    """Use existing version/fingerprint checks to exclude stale saved artifacts."""
    state = _unified_source_state(application, db)
    latest_score = db.query(CandidateScore).filter(
        CandidateScore.application_id == application.id
    ).order_by(CandidateScore.calculated_at.desc(), CandidateScore.id.desc()).first()
    candidate_score_current = False
    if (
        latest_score is not None
        and state["sources_current"]
        and state["matching"] is not None
        and not state["matching_stale"]
    ):
        try:
            candidate_score_current = latest_score.source_fingerprint == score_fingerprint(
                state["resume_data"],
                state["job_data"],
                state["resume"].extracted_text or "",
                _score_matching_data(state["matching"]) if state["matching"] else {},
                state["config"],
                state["job"].title,
                state["job"].description,
            )
        except (TypeError, ValueError, ValidationError):
            candidate_score_current = False

    active_video = db.query(VideoIntroduction).filter(
        VideoIntroduction.application_id == application.id,
        VideoIntroduction.is_active.is_(True),
    ).first()
    intelligence = None
    video_intelligence_current = False
    video_transcript_current = bool(
        active_video is not None
        and active_video.status == "completed"
        and active_video.transcription_status == "completed"
    )
    if active_video is not None:
        intelligence = db.query(VideoTranscriptAnalysis).filter(
            VideoTranscriptAnalysis.video_id == active_video.id
        ).order_by(VideoTranscriptAnalysis.created_at.desc(), VideoTranscriptAnalysis.id.desc()).first()
    if intelligence is not None and state["sources_current"]:
        try:
            resume_json = ResumeIntelligence.model_validate(state["resume_data"]).model_dump(mode="json")
            job_json = JobDescriptionIntelligence.model_validate(state["job_data"]).model_dump(mode="json")
            video_intelligence_current = not video_analysis_is_stale(
                intelligence, active_video, resume_json, job_json
            )
        except (ValidationError, ValueError, TypeError):
            video_intelligence_current = False

    evaluation = db.query(UnifiedCandidateEvaluation).filter(
        UnifiedCandidateEvaluation.application_id == application.id
    ).order_by(UnifiedCandidateEvaluation.calculated_at.desc(), UnifiedCandidateEvaluation.id.desc()).first()
    unified_current = False
    if evaluation is not None:
        try:
            unified_current = not _unified_score_is_stale(evaluation, state)
        except (KeyError, TypeError, ValueError):
            unified_current = False

    return {
        "job_analysis_current": _job_is_currently_analyzed(state["job"]),
        "resume_analysis_current": bool(state["resume"] and _resume_is_currently_analyzed(state["resume"])),
        "matching_current": bool(state["matching"] is not None and state["sources_current"] and not state["matching_stale"]),
        "candidate_score_current": candidate_score_current,
        "video_transcript_current": video_transcript_current,
        "video_intelligence_current": video_intelligence_current,
        "video_score_current": bool(state["video_record"] is not None and not state["video_stale"]),
        "unified_current": unified_current,
    }


@app.post("/jobs/{job_id}/assistant/ask", response_model=RecruiterAssistantResponse)
def ask_recruiter_assistant(
    job_id: int,
    request: RecruiterAssistantRequest,
    recruiter: User = Depends(require_roles("recruiter")),
    db: Session = Depends(get_db),
):
    """Answer using evidence limited to this authenticated recruiter's job."""
    job = db.query(Job).filter(Job.id == job_id, Job.recruiter_id == recruiter.id).first()
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    application_query = db.query(Application).filter(Application.job_id == job.id)
    if request.application_ids is not None:
        application_query = application_query.filter(Application.id.in_(request.application_ids))
    applications = application_query.order_by(Application.applied_at.desc(), Application.id.desc()).all()
    if request.application_ids is not None and len(applications) != len(request.application_ids):
        # Avoid disclosing whether an out-of-scope application exists.
        raise HTTPException(status_code=404, detail="One or more applications were not found for this job.")
    if len(applications) > ASSISTANT_MAX_APPLICATIONS:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="This job has too many applications for one assistant request. Select a smaller group of applications.",
        )

    if question_is_sensitive_or_non_job_related(request.question) or any(
        question_is_sensitive_or_non_job_related(item) for item in request.context_questions
    ):
        return {
            "job_id": job.id,
            "answer_status": "declined",
            "answer": "I can help assess job-related qualifications and evidence, but I cannot evaluate protected or personal characteristics. Ask about documented skills, experience, projects, requirements, or saved evaluation evidence instead.",
            "claims": [],
            "citations": [],
            "warnings": ["IntelliHire is decision-support software; recruiters make and document all hiring decisions."],
        }

    # Resolve candidate names only in this recruiter's authorized, selected scope.
    # Names are restored for the recruiter after validation; the provider sees only
    # the same Applicant N aliases used by the evidence serializer.
    candidate_names = [safe_candidate_display_name(application) for application in applications]
    (
        provider_question,
        provider_context,
        alias_by_application,
        application_names,
        matched_name_application_ids,
        ambiguous_name,
    ) = anonymize_scoped_candidate_names(
        request.question, request.context_questions, applications
    )
    if ambiguous_name:
        logger.info(
            "Recruiter assistant candidate reference ambiguous: job_id=%s selected_application_count=%s",
            job.id, len(applications),
        )
        return {
            "job_id": job.id,
            "answer_status": "insufficient_evidence",
            "answer": "That display name matches more than one applicant in this job. Select one application or use a more specific name.",
            "claims": [],
            "citations": [],
            "warnings": ["No candidate was selected or ranked based on an ambiguous name."],
        }

    # Prior questions are context-only. A ranking explanation remains deterministic
    # when it can be answered from saved current evaluations.
    deterministic_kind = deterministic_question_kind(request.question, candidate_names)
    target_application_id = (
        next(iter(matched_name_application_ids))
        if deterministic_kind == "ranking_explanation" and len(matched_name_application_ids) == 1
        else None
    )
    if deterministic_kind == "ranking_explanation" and target_application_id is None:
        if request.application_ids is not None and len(applications) == 1:
            target_application_id = applications[0].id
    target_rank = (
        ranking_ordinal(request.question)
        if deterministic_kind == "ranking_explanation" and target_application_id is None
        else None
    )
    if deterministic_kind in {"candidate_names", "applicant_count"}:
        # Application ownership and job scoping have already been verified.
        answer = answer_deterministic_question(
            request.question,
            job_id=job.id,
            applications=applications,
            selected_scope=request.application_ids is not None,
        )
        logger.info(
            "Recruiter assistant answered deterministic application query: job_id=%s kind=%s application_count=%s",
            job.id, deterministic_kind, len(applications),
        )
        return {"job_id": job.id, **answer}

    deterministic_freshness = None
    if deterministic_kind is not None:
        deterministic_freshness = {}
        evaluations = {}
        for application in applications:
            try:
                deterministic_freshness[application.id] = _recruiter_assistant_freshness(application, db)
            except Exception:
                logger.exception("Recruiter assistant freshness check failed: application_id=%s", application.id)
                deterministic_freshness[application.id] = {}
            evaluations[application.id] = db.query(UnifiedCandidateEvaluation).filter(
                UnifiedCandidateEvaluation.application_id == application.id
            ).order_by(
                UnifiedCandidateEvaluation.calculated_at.desc(), UnifiedCandidateEvaluation.id.desc()
            ).first()
        answer = answer_deterministic_question(
            request.question,
            job_id=job.id,
            applications=applications,
            evaluations=evaluations,
            freshness=deterministic_freshness,
            selected_scope=request.application_ids is not None,
            intent_kind=deterministic_kind,
            target_application_id=target_application_id,
            target_rank=target_rank,
        )
        logger.info(
            "Recruiter assistant answered deterministic evaluation query: job_id=%s kind=%s application_count=%s",
            job.id, deterministic_kind, len(applications),
        )
        return {"job_id": job.id, **answer}

    freshness = {"job_analysis_current": False}
    try:
        freshness["job_analysis_current"] = _job_is_currently_analyzed(job)
    except Exception:
        logger.exception("Recruiter assistant job analysis freshness check failed: job_id=%s", job.id)
    for application in applications:
        if deterministic_freshness is not None:
            freshness[application.id] = deterministic_freshness.get(application.id, {})
        else:
            try:
                freshness[application.id] = _recruiter_assistant_freshness(application, db)
            except Exception:
                logger.exception("Recruiter assistant freshness check failed: application_id=%s", application.id)
                freshness[application.id] = {}
    evidence = retrieve_job_evidence(
        db,
        job=job,
        applications=applications,
        question=" ".join([*provider_context, provider_question]),
        freshness=freshness,
    )
    evidence_counts = {}
    for item in evidence:
        evidence_counts[item.source_type] = evidence_counts.get(item.source_type, 0) + 1
    logger.info(
        "Recruiter assistant retrieval completed: job_id=%s application_count=%s evidence_count=%s source_counts=%s",
        job.id,
        len(applications),
        len(evidence),
        evidence_counts,
    )
    try:
        answer = generate_grounded_answer(
            provider_question,
            evidence,
            context_questions=provider_context,
        )
        answer = restore_scoped_candidate_names(answer, application_names, alias_by_application)
    except AssistantConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    except AssistantProviderError as exc:
        logger.error(
            "Recruiter assistant provider failed: job_id=%s recruiter_id=%s status=%s category=%s",
            job.id,
            recruiter.id,
            exc.status_code if isinstance(exc.status_code, int) else "unavailable",
            exc.failure_category,
        )
        category = exc.failure_category
        if category == "request_too_large":
            raise HTTPException(
                status_code=413,
                detail="The assistant request is too large. Select fewer applicants or ask a narrower question.",
            ) from None
        if category in {"rate_limited", "quota_exceeded"}:
            raise HTTPException(
                status_code=429,
                detail="The AI provider is temporarily rate limited. Please retry shortly.",
                headers={"Retry-After": "30"} if category == "rate_limited" else None,
            ) from None
        if category == "provider_timeout":
            raise HTTPException(
                status_code=504,
                detail="The AI provider timed out. Please retry shortly.",
            ) from None
        if category == "provider_transport_error" or (
            isinstance(exc.status_code, int) and exc.status_code >= 500
        ):
            raise HTTPException(
                status_code=503,
                detail="The AI provider is temporarily unavailable. Please retry shortly.",
            ) from None
        raise HTTPException(
            status_code=502,
            detail="The recruiter assistant could not generate an answer. Check the provider configuration or try again later.",
        ) from None
    except Exception:
        logger.exception("Recruiter assistant request failed: job_id=%s recruiter_id=%s", job.id, recruiter.id)
        raise HTTPException(status_code=500, detail="The recruiter assistant could not complete this request.") from None
    return {"job_id": job.id, **answer}


@app.post(
    "/applications/{application_id}/interview-preparation",
    response_model=InterviewPreparationResponse,
)
def prepare_candidate_for_interview(
    application_id: int,
    candidate: User = Depends(require_roles("candidate")),
    db: Session = Depends(get_db),
):
    """Generate private, evidence-grounded practice questions for the applicant."""
    application = db.query(Application).filter(
        Application.id == application_id,
        Application.candidate_id == candidate.id,
    ).first()
    if application is None:
        raise HTTPException(status_code=404, detail="Application not found.")

    resume = db.query(Resume).filter(Resume.candidate_id == candidate.id).first()
    if resume is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Upload a resume before generating interview preparation questions.",
        )
    job = db.query(Job).filter(Job.id == application.job_id).first()
    if job is None:
        raise HTTPException(status_code=404, detail="The job for this application is not available.")

    resume_analysis = resume.structured_analysis if isinstance(resume.structured_analysis, dict) else None
    job_analysis = job.structured_analysis if isinstance(job.structured_analysis, dict) else None
    resume_current = bool(resume_analysis and _resume_is_currently_analyzed(resume))
    job_current = bool(job_analysis and _job_is_currently_analyzed(job))

    matching_skill_gaps = []
    matching = db.query(MatchingResult).filter(
        MatchingResult.application_id == application.id
    ).first()
    if matching is not None and resume_current and job_current:
        try:
            resume_json = ResumeIntelligence.model_validate(resume_analysis).model_dump(mode="json")
            job_json = JobDescriptionIntelligence.model_validate(job_analysis).model_dump(mode="json")
            if not matching_result_is_stale(
                matching, resume_json, job_json, resume.extracted_text or "", job.title, job.description
            ):
                for requirement_type, values in (
                    ("mandatory", matching.missing_mandatory_skills or []),
                    ("preferred", matching.missing_preferred_skills or []),
                ):
                    for skill in values:
                        if isinstance(skill, str) and skill.strip():
                            skill_name = skill.strip()
                        elif isinstance(skill, dict):
                            skill_name = next((
                                skill.get(key).strip()
                                for key in ("skill_name", "canonical_name", "name")
                                if isinstance(skill.get(key), str) and skill.get(key).strip()
                            ), "")
                        else:
                            skill_name = ""
                        if skill_name:
                            matching_skill_gaps.append(f"Missing {requirement_type} skill: {skill_name}")
        except (ValidationError, TypeError, ValueError):
            matching_skill_gaps = []

    try:
        evidence, warnings = build_interview_evidence(
            resume_analysis=resume_analysis,
            resume_text=resume.extracted_text,
            job_analysis=job_analysis,
            job_title=job.title,
            job_description=job.description,
            resume_analysis_current=resume_current,
            job_analysis_current=job_current,
            matching_skill_gaps=matching_skill_gaps,
        )
        questions = generate_interview_questions(evidence)
    except InterviewPreparationInputError as exc:
        job_analysis_fields = sorted(
            key for key, value in (job_analysis or {}).items()
            if key in {
                "summary", "required_skills", "preferred_skills", "mentioned_skills",
                "minimum_experience", "preferred_experience", "education_requirements",
                "certifications", "responsibilities", "domain_knowledge",
            } and value
        ) if isinstance(job_analysis, dict) else []
        logger.warning(
            "Interview preparation source unavailable: application_id=%s job_id=%s "
            "job_title_present=%s job_description_chars=%s job_analysis_current=%s "
            "structured_job_fields=%s",
            application.id,
            job.id,
            bool((job.title or "").strip()),
            len((job.description or "").strip()),
            job_current,
            ",".join(job_analysis_fields) or "none",
        )
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except AssistantConfigurationError:
        raise HTTPException(
            status_code=503,
            detail="Interview preparation is unavailable because its AI service is not configured.",
        ) from None
    except AssistantProviderError as exc:
        safe_status = exc.status_code if isinstance(exc.status_code, int) else "unavailable"
        logger.error(
            "Candidate interview preparation provider failed: status=%s category=%s",
            safe_status,
            exc.failure_category if exc.failure_category in {
                "authentication_failed", "permission_denied", "model_unavailable",
                "resource_unavailable", "request_too_large", "rate_limited",
                "quota_exceeded", "provider_rejected_request",
                "provider_timeout", "provider_transport_error", "rate_limit_exceeded",
                "rate_limit_error", "server_error", "api_error", "invalid_request",
                "structured_output_schema_rejected", "unsupported_provider_parameter",
                "completion_budget_rejected", "provider_parameter_rejected", "unclassified",
                "unsupported_response_format", "invalid_json_schema", "unsupported_schema_keyword",
                "unsupported_temperature", "invalid_completion_token_limit",
                "unsupported_reasoning_configuration", "model_parameter_restricted",
                "provider_response_incomplete", "provider_response_invalid_json",
                "provider_response_invalid_structure", "invalid_json", "truncated_response",
                "empty_response", "unexpected_response_structure", "insufficient_question_count",
                "question_count_out_of_range", "missing_required_field", "unsupported_category",
                "unsupported_difficulty", "invalid_evidence_citation",
            } else "unclassified",
        )
        transient_categories = {
            "provider_timeout", "provider_transport_error", "rate_limit_exceeded",
            "rate_limit_error", "server_error", "api_error",
        }
        unusable_categories = {
            "invalid_json", "truncated_response", "empty_response",
            "unexpected_response_structure", "insufficient_question_count",
            "question_count_out_of_range", "missing_required_field",
            "unsupported_category", "unsupported_difficulty", "invalid_evidence_citation",
            "provider_response_incomplete", "provider_response_invalid_json",
            "provider_response_invalid_structure",
        }
        if exc.failure_category in transient_categories or exc.status_code == 429 or (
            isinstance(exc.status_code, int) and exc.status_code >= 500
        ):
            detail = "Interview question generation is temporarily unavailable. Please try again shortly."
        elif exc.failure_category in unusable_categories:
            detail = "The interview service returned an unusable response. Please try generating questions again."
        else:
            detail = "The interview service could not complete this request. Please try again later."
        raise HTTPException(
            status_code=502,
            detail=detail,
        ) from None
    except Exception:
        logger.exception("Candidate interview preparation failed: application_id=%s", application.id)
        raise HTTPException(
            status_code=500,
            detail="Interview preparation could not be completed.",
        ) from None

    return {
        "application_id": application.id,
        "job_id": job.id,
        "job_title": job.title,
        "questions": questions,
        "warnings": warnings,
    }


@app.delete("/applications/{application_id}/video", status_code=status.HTTP_204_NO_CONTENT)
def delete_application_video(
    application_id: int,
    candidate: User = Depends(require_roles("candidate")),
    db: Session = Depends(get_db),
):
    application = _video_accessible_application(application_id, candidate, db)
    if application.candidate_id != candidate.id:
        raise HTTPException(status_code=403, detail="Only the candidate on this application can remove a video introduction.")
    video = _active_application_video(application.id, candidate.id, db, lock=True)
    video.is_active = False
    video.status = "deleted"
    video.processing_error = None
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.patch("/applications/{application_id}/status", response_model=ApplicationResponse)
def update_application_status(
    application_id: int,
    update: ApplicationStatusUpdate,
    recruiter: User = Depends(require_roles("recruiter")),
    db: Session = Depends(get_db),
):
    application = (
        db.query(Application)
        .join(Job, Job.id == Application.job_id)
        .options(selectinload(Application.candidate))
        .filter(Application.id == application_id, Job.recruiter_id == recruiter.id)
        .first()
    )
    if application is None:
        raise HTTPException(status_code=404, detail="Application not found.")
    application.status = update.status
    db.commit()
    db.refresh(application)
    return application


@app.get("/applications/{application_id}/analysis")
def analyze_application(
    application_id: int,
    recruiter: User = Depends(require_roles("recruiter")),
    db: Session = Depends(get_db),
):
    application = (
        db.query(Application)
        .join(Job, Job.id == Application.job_id)
        .filter(Application.id == application_id, Job.recruiter_id == recruiter.id)
        .first()
    )
    if application is None:
        raise HTTPException(status_code=404, detail="Application not found.")
    job = db.query(Job).filter(Job.id == application.job_id).first()
    resume = db.query(Resume).filter(Resume.candidate_id == application.candidate_id).first()
    if resume is None:
        raise HTTPException(status_code=404, detail="Candidate resume not found.")
    if job is None:
        raise HTTPException(status_code=404, detail="Application job not found.")

    saved_scores = {
        "ats_score": application.ats_score,
        "semantic_score": application.semantic_score,
        "combined_score": application.combined_score,
    }
    if all(value is None for value in saved_scores.values()):
        raise HTTPException(
            status_code=404,
            detail="No saved legacy analysis scores are available for this application.",
        )

    # Legacy application scores do not have source fingerprints. We can detect
    # a later resume upload, but otherwise cannot prove that their original
    # inputs still match the current resume/JD. Never label them current.
    def _utc(value):
        if value is None:
            return None
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)

    application_time = _utc(application.applied_at)
    known_stale = bool(
        application_time
        and resume.uploaded_at
        and _utc(resume.uploaded_at) > application_time
    )
    missing_scores = [key for key, value in saved_scores.items() if value is None]
    if known_stale:
        freshness_status = "stale"
        freshness_message = "The resume was uploaded after this saved legacy score was calculated."
    elif missing_scores:
        freshness_status = "partial"
        freshness_message = "One or more legacy score components were not saved for this application."
    else:
        freshness_status = "unverified"
        freshness_message = "Legacy scores have no source fingerprint, so currentness cannot be confirmed."
    return {
        "application_id": application.id,
        "candidate_id": application.candidate_id,
        "job_id": job.id,
        "job_title": job.title,
        "resume_filename": resume.filename,
        "scores": saved_scores,
        "ats_analysis": None,
        "semantic_analysis": None,
        "analysis_details_status": "not_persisted",
        "freshness_status": freshness_status,
        "is_stale": known_stale,
        "freshness_message": freshness_message,
    }


def _matching_accessible_application(application_id: int, user: User, db: Session) -> Application:
    query = db.query(Application).filter(Application.id == application_id)
    if user.role == "candidate":
        query = query.filter(Application.candidate_id == user.id)
    else:
        query = query.join(Job, Job.id == Application.job_id).filter(Job.recruiter_id == user.id)
    application = query.first()
    if application is None:
        logger.warning(
            "Application unavailable for matching/scoring: application_id=%s user_id=%s role=%s",
            application_id,
            user.id,
            user.role,
        )
        raise HTTPException(status_code=404, detail="Application not found.")
    return application


def _matching_sources(application: Application, db: Session):
    job = db.query(Job).filter(Job.id == application.job_id).first()
    candidate = db.query(User).filter(User.id == application.candidate_id).first()
    resume = db.query(Resume).filter(Resume.candidate_id == application.candidate_id).first()
    if job is None:
        logger.error("Application has no matching job: application_id=%s job_id=%s", application.id, application.job_id)
        raise HTTPException(status_code=404, detail="Job not found.")
    if candidate is None:
        logger.error("Application candidate record is missing: application_id=%s candidate_id=%s", application.id, application.candidate_id)
        raise HTTPException(status_code=404, detail="Candidate associated with this application was not found.")
    if resume is None:
        logger.info("No resume record for matching: application_id=%s candidate_id=%s", application.id, application.candidate_id)
        raise HTTPException(status_code=404, detail="No resume uploaded for this candidate.")
    if not (resume.extracted_text or "").strip():
        logger.info("Resume has no extracted text: application_id=%s resume_id=%s", application.id, resume.id)
        raise HTTPException(status_code=422, detail="Resume has no readable extracted text.")
    if not (job.description or "").strip():
        logger.info("Job description is blank during matching: application_id=%s job_id=%s", application.id, job.id)
        raise HTTPException(status_code=422, detail="Job description has no analyzable text.")
    resume_data = resume.structured_analysis or analyze_resume_intelligence(resume.extracted_text).model_dump(mode="json")
    job_data = job.structured_analysis or analyze_job_description(job.description, job.title).model_dump(mode="json")
    return resume, job, resume_data, job_data


@app.post("/applications/{application_id}/match", response_model=MatchingResultResponse)
def generate_application_match(
    application_id: int,
    force: bool = Query(False, description="Recompute even when source content and model are unchanged."),
    user: User = Depends(require_roles("recruiter", "candidate")),
    db: Session = Depends(get_db),
):
    application = _matching_accessible_application(application_id, user, db)
    resume, job, resume_data, job_data = _matching_sources(application, db)
    if not source_analyses_are_current(resume_data, job_data):
        if not _job_is_currently_analyzed(job):
            raise HTTPException(status_code=409, detail="Job analysis is outdated. Its recruiter must explicitly reanalyze the job before matching.")
        if not _resume_is_currently_analyzed(resume):
            raise HTTPException(status_code=409, detail="Resume analysis is outdated. The candidate must explicitly reanalyze their resume before matching.")
    fingerprint = source_fingerprint(resume_data, job_data, resume.extracted_text or "", job.title, job.description)
    versions = matching_artifact_versions(resume_data, job_data, resume.extracted_text or "", job.title, job.description)
    existing = db.query(MatchingResult).filter(MatchingResult.application_id == application.id).first()
    if existing and existing.source_hash == fingerprint and existing.version_metadata == versions and existing.model_identifier == "all-MiniLM-L6-v2" and not force:
        return _matching_response(existing, is_stale=False)
    try:
        result = analyze_match(application_id=application.id, candidate_id=application.candidate_id, job_id=job.id, resume=resume_data, job=job_data, raw_resume_text=resume.extracted_text or "", title=job.title, description=job.description)
        result.setdefault("version_metadata", matching_artifact_versions(resume_data, job_data, resume.extracted_text or "", job.title, job.description))
        if not resume.structured_analysis:
            resume.structured_analysis = resume_data
        if not job.structured_analysis:
            job.structured_analysis = job_data
        if existing is None:
            existing = MatchingResult(application_id=application.id)
            db.add(existing)
        for key, value in result.items():
            setattr(existing, key, value)
        db.commit()
        db.refresh(existing)
    except Exception:
        db.rollback()
        raise
    return _matching_response(existing, is_stale=False)


def _matching_response(record: MatchingResult, *, is_stale: bool):
    data = {column.name: getattr(record, column.name) for column in MatchingResult.__table__.columns}
    mandatory = (data.get("matched_mandatory_skills") or []) + (data.get("missing_mandatory_skills") or [])
    preferred = (data.get("matched_preferred_skills") or []) + (data.get("missing_preferred_skills") or [])
    data.update({
        "mandatory_requirement_count": len(mandatory),
        "mandatory_matched_count": len(data.get("matched_mandatory_skills") or []),
        "mandatory_coverage_available": bool(mandatory),
        "mandatory_coverage": data.get("mandatory_skill_coverage") if mandatory else None,
        "preferred_requirement_count": len(preferred),
        "preferred_matched_count": len(data.get("matched_preferred_skills") or []),
        "preferred_coverage_available": bool(preferred),
        "preferred_coverage": data.get("preferred_skill_coverage") if preferred else None,
    })
    data["is_stale"] = is_stale
    return MatchingResultResponse.model_validate(data)


@app.get("/applications/{application_id}/match", response_model=MatchingResultResponse)
def get_application_match(
    application_id: int,
    user: User = Depends(require_roles("recruiter", "candidate")),
    db: Session = Depends(get_db),
):
    application = _matching_accessible_application(application_id, user, db)
    record = db.query(MatchingResult).filter(MatchingResult.application_id == application.id).first()
    if record is None:
        raise HTTPException(status_code=404, detail="Matching analysis has not been generated.")
    resume, job, resume_data, job_data = _matching_sources(application, db)
    resume = db.query(Resume).filter(Resume.candidate_id == application.candidate_id).first()
    stale = matching_result_is_stale(record, resume_data, job_data, resume.extracted_text or "", job.title, job.description)
    return _matching_response(record, is_stale=stale)


def _score_matching_data(record: MatchingResult) -> dict:
    return {column.name: getattr(record, column.name) for column in MatchingResult.__table__.columns}


def _candidate_score_response(record: CandidateScore, *, is_stale: bool):
    data = {column.name: getattr(record, column.name) for column in CandidateScore.__table__.columns}
    data["is_stale"] = is_stale
    return CandidateScoreResponse.model_validate(data)


@app.post("/applications/{application_id}/score", response_model=CandidateScoreResponse)
def generate_candidate_score(
    application_id: int,
    force: bool = Query(False, description="Recompute matching and candidate scoring even when inputs are unchanged."),
    user: User = Depends(require_roles("recruiter", "candidate")),
    db: Session = Depends(get_db),
):
    application = _matching_accessible_application(application_id, user, db)
    # Reuse Phase 4's protected, fingerprint-aware path; Phase 4 score formulas remain unchanged.
    generate_application_match(application_id, force=force, user=user, db=db)
    matching = db.query(MatchingResult).filter(MatchingResult.application_id == application.id).first()
    if matching is None:
        logger.error("Scoring has no matching result after match generation: application_id=%s", application.id)
        raise HTTPException(status_code=422, detail="Semantic matching did not produce a result.")
    resume, job, resume_data, job_data = _matching_sources(application, db)
    config = get_scoring_configuration()
    matching_data = _score_matching_data(matching)
    fingerprint = score_fingerprint(resume_data, job_data, resume.extracted_text or "", matching_data, config, job.title, job.description)
    existing = db.query(CandidateScore).filter(
        CandidateScore.application_id == application.id,
        CandidateScore.scoring_version == config.scoring_version,
    ).first()
    if existing and existing.source_fingerprint == fingerprint and not force:
        return _candidate_score_response(existing, is_stale=False)
    try:
        result = analyze_candidate_score(
            application_id=application.id, candidate_id=application.candidate_id, job_id=job.id,
            resume=resume_data, job=job_data, raw_resume_text=resume.extracted_text or "",
            matching=matching_data, config=config, job_title=job.title, job_description=job.description,
        )
        if existing is None:
            existing = CandidateScore(application_id=application.id, scoring_version=config.scoring_version)
            db.add(existing)
        for key, value in result.items():
            if key == "created_at" and existing.id is not None:
                continue
            setattr(existing, key, value)
        db.commit()
        db.refresh(existing)
    except Exception:
        db.rollback()
        raise
    return _candidate_score_response(existing, is_stale=False)


@app.get("/applications/{application_id}/score", response_model=CandidateScoreResponse)
def get_candidate_score(
    application_id: int,
    user: User = Depends(require_roles("recruiter", "candidate")),
    db: Session = Depends(get_db),
):
    application = _matching_accessible_application(application_id, user, db)
    record = db.query(CandidateScore).filter(CandidateScore.application_id == application.id).order_by(CandidateScore.calculated_at.desc(), CandidateScore.id.desc()).first()
    if record is None:
        raise HTTPException(status_code=404, detail="Candidate scoring has not been generated.")
    matching = db.query(MatchingResult).filter(MatchingResult.application_id == application.id).first()
    resume, job, resume_data, job_data = _matching_sources(application, db)
    config = get_scoring_configuration()
    matching_data = _score_matching_data(matching) if matching else {}
    current_hash = score_fingerprint(resume_data, job_data, resume.extracted_text or "", matching_data, config, job.title, job.description)
    stale = (
        record.source_fingerprint != current_hash
        or record.scoring_version != config.scoring_version
        or record.version_metadata != scoring_version_metadata(resume_data, job_data)
        or not source_analyses_are_current(resume_data, job_data)
        or matching is None
        or matching_result_is_stale(matching, resume_data, job_data, resume.extracted_text or "", job.title, job.description)
    )
    return _candidate_score_response(record, is_stale=stale)
