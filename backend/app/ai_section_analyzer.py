from sklearn.metrics.pairwise import cosine_similarity
import re

from .model_registry import get_sentence_transformer


# ============================================================
# AI MODEL
# ============================================================

# ============================================================
# RESUME SECTION DESCRIPTIONS
# ============================================================

RESUME_SECTION_DESCRIPTIONS = {

    "professional_summary": """
    Professional summary, career objective, profile,
    candidate introduction, background, career focus,
    specialization, strengths and high-level qualifications.
    """,

    "skills": """
    Technical skills, programming languages, frameworks,
    libraries, databases, tools, platforms, technologies
    and technical competencies.
    """,

    "experience": """
    Professional employment, internships, previous jobs,
    companies, positions, workplace responsibilities,
    professional roles and industry experience.
    """,

    "projects": """
    Personal, academic or professional projects,
    applications, software systems, machine learning
    projects, APIs and technical work built by the candidate.
    """,

    "education": """
    Formal academic education, university, college,
    bachelor's degree, master's degree, B.Tech, B.E.,
    academic qualifications and educational background.
    """,

    "certifications": """
    Professional certifications, certificates, courses,
    training programs, licenses and professional credentials.
    """,

    "achievements": """
    Awards, achievements, competitions, recognitions,
    leadership activities, extracurricular accomplishments
    and notable accomplishments.
    """
}


# ============================================================
# JD SEMANTIC PROTOTYPES
# ============================================================
#
# Instead of comparing a JD sentence with ONE generic
# description, we compare it with multiple examples of what
# each type of JD information looks like.
#
# This is semantic classification, not keyword scoring.
# ============================================================

JD_SECTION_PROTOTYPES = {

    "requirements": [

        """
        General qualifications and capabilities expected
        from the candidate.
        """,

        """
        The candidate should demonstrate strong analytical
        ability, problem solving ability and communication.
        """,

        """
        The employer is looking for a candidate with strong
        reasoning, teamwork and professional abilities.
        """,

        """
        General candidate qualifications and expectations
        for the position.
        """,

        """
        What the employer expects from the ideal candidate.
        """,

        """
        Candidate should be capable of working independently
        and collaborating effectively with a team.
        """
    ],

    "responsibilities": [

        """
        Duties and tasks that the employee will perform
        as part of the job.
        """,

        """
        Develop, build, design and deploy solutions for
        the organization.
        """,

        """
        Work on assigned projects and deliver technical
        solutions for business requirements.
        """,

        """
        Collaborate with engineering teams to develop and
        maintain software systems.
        """,

        """
        The employee will analyze data, develop models
        and implement solutions.
        """,

        """
        Day-to-day activities and responsibilities of
        the person hired for the role.
        """
    ],

    "experience": [

        """
        Required number of years of professional experience
        in the relevant field.
        """,

        """
        Previous industry experience in software engineering
        or machine learning is required.
        """,

        """
        The candidate should have prior professional
        experience working in a similar role.
        """,

        """
        Two or more years of experience are required
        for this position.
        """,

        """
        Relevant work experience or industry background
        is expected.
        """,

        """
        Previous experience developing and deploying
        machine learning systems.
        """
    ],

    "education": [

        """
        Bachelor's degree in Computer Science or a related
        academic field is required.
        """,

        """
        Master's degree or equivalent university education
        is preferred.
        """,

        """
        The candidate must possess a relevant academic degree.
        """,

        """
        Required educational qualification from a university
        or recognized institution.
        """,

        """
        Bachelor's or master's degree in engineering,
        computer science, artificial intelligence or related
        discipline.
        """
    ],

    "skills": [

        """
        Required technical skills and technologies for
        the position.
        """,

        """
        Strong programming skills in Python and experience
        with software development technologies.
        """,

        """
        Knowledge of machine learning, deep learning,
        databases and programming frameworks.
        """,

        """
        Technical knowledge of programming languages,
        libraries, frameworks, databases and tools.
        """,

        """
        Required technologies include programming languages,
        APIs, databases and machine learning frameworks.
        """,

        """
        Technical competencies needed to perform the role.
        """
    ]
}


# ============================================================
# RESUME HEADING ALIASES
# ============================================================

RESUME_HEADING_ALIASES = {

    "professional_summary": [
        "professional summary",
        "professional profile",
        "profile",
        "career summary",
        "career profile",
        "summary",
        "about me",
        "objective",
        "career objective"
    ],

    "skills": [
        "skills",
        "technical skills",
        "technical skill",
        "core skills",
        "key skills",
        "skills and technologies",
        "technical competencies",
        "technical expertise",
        "technologies",
        "soft skills",
        "technical skills and soft skills"
    ],

    "experience": [
        "experience",
        "work experience",
        "professional experience",
        "employment history",
        "work history",
        "professional background",
        "internship experience",
        "internships"
    ],

    "projects": [
        "projects",
        "project",
        "academic projects",
        "personal projects",
        "technical projects",
        "key projects",
        "project experience"
    ],

    "education": [
        "education",
        "educational background",
        "academic background",
        "academic qualifications",
        "academic qualification"
    ],

    "certifications": [
        "certifications",
        "certificates",
        "certification",
        "professional certifications",
        "courses and certifications",
        "training and certifications"
    ],

    "achievements": [
        "achievements",
        "achievement",
        "awards",
        "honors",
        "accomplishments",
        "leadership and achievements",
        "extra curricular achievements",
        "extracurricular achievements"
    ]
}


# ============================================================
# JD HEADING ALIASES
# ============================================================

JD_HEADING_ALIASES = {

    "requirements": [
        "requirements",
        "requirement",
        "qualifications",
        "qualification",
        "candidate requirements",
        "candidate qualifications",
        "job requirements",
        "eligibility",
        "what we are looking for",
        "who we are looking for",
        "what we're looking for"
    ],

    "responsibilities": [
        "responsibilities",
        "responsibility",
        "job responsibilities",
        "job duties",
        "duties",
        "roles and responsibilities",
        "key responsibilities",
        "what you will do",
        "what youll do",
        "what you will be doing",
        "job description",
        "role responsibilities"
    ],

    "experience": [
        "experience",
        "work experience",
        "professional experience",
        "required experience",
        "experience required",
        "years of experience",
        "professional background"
    ],

    "education": [
        "education",
        "educational requirements",
        "educational qualification",
        "educational qualifications",
        "academic requirements",
        "academic qualifications",
        "degree"
    ],

    "skills": [
        "skills",
        "technical skills",
        "required skills",
        "technical requirements",
        "technical competencies",
        "technologies",
        "technical expertise",
        "skills and technologies",
        "required technical skills"
    ]
}


# ============================================================
# NORMALIZE HEADING
# ============================================================

def normalize_heading(text: str):

    text = text.strip().lower()

    text = re.sub(
        r"[^a-z0-9\s&]",
        "",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# DETECT SECTION HEADING
# ============================================================

def detect_section_heading(
    line: str,
    heading_aliases: dict
):

    normalized = normalize_heading(
        line
    )

    if not normalized:
        return None

    for section, aliases in heading_aliases.items():

        normalized_aliases = [
            normalize_heading(alias)
            for alias in aliases
        ]

        if normalized in normalized_aliases:

            return section

    return None


# ============================================================
# DETECT LIKELY JD TITLE
# ============================================================

def is_likely_jd_title(
    block: str
):
    """
    Identify a likely job title so that the title is not
    incorrectly classified as a technical skill.

    This is structural metadata detection, not score-based
    candidate matching.
    """

    words = block.strip().split()

    if not words:
        return False

    if len(words) > 8:
        return False

    title_terms = [
        "engineer",
        "developer",
        "scientist",
        "analyst",
        "manager",
        "architect",
        "designer",
        "consultant",
        "specialist",
        "administrator",
        "intern",
        "lead",
        "director"
    ]

    normalized = block.lower()

    return any(
        term in normalized
        for term in title_terms
    )

# ============================================================
# SPLIT DOCUMENT INTO SEMANTIC BLOCKS
# ============================================================

# ============================================================
# SPLIT DOCUMENT INTO SEMANTIC BLOCKS
# ============================================================

# ============================================================
# SPLIT DOCUMENT INTO SEMANTIC BLOCKS
# ============================================================

def split_into_blocks(text: str):
    """
    Split a resume or job description into semantic blocks.

    Strategy:

    1. Blank lines create strong boundaries.
    2. Known section headings are kept as separate blocks.
    3. Consecutive lines without a blank line are grouped.
    4. This preserves context for semantic classification.

    Example:

        Python
        Machine Learning
        FastAPI
        PostgreSQL

    becomes ONE semantic block instead of four isolated
    one-word blocks.
    """

    blocks = []

    if not text or not text.strip():
        return blocks

    # --------------------------------------------------------
    # Normalize line endings
    # --------------------------------------------------------

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    lines = text.split("\n")

    current_block_lines = []

    # --------------------------------------------------------
    # All known headings
    # --------------------------------------------------------

    all_heading_aliases = {}

    for section, aliases in RESUME_HEADING_ALIASES.items():

        all_heading_aliases[
            section
        ] = aliases

    for section, aliases in JD_HEADING_ALIASES.items():

        if section not in all_heading_aliases:

            all_heading_aliases[
                section
            ] = aliases

        else:

            all_heading_aliases[
                section
            ].extend(aliases)

    # --------------------------------------------------------
    # Helper: flush current block
    # --------------------------------------------------------

    def flush_current_block():

        nonlocal current_block_lines

        if current_block_lines:

            block = " ".join(
                current_block_lines
            ).strip()

            if block:

                blocks.append(
                    block
                )

            current_block_lines = []

    # --------------------------------------------------------
    # Process lines
    # --------------------------------------------------------

    for raw_line in lines:

        line = raw_line.strip()

        # ----------------------------------------------------
        # Blank line = semantic boundary
        # ----------------------------------------------------

        if not line:

            flush_current_block()

            continue

        # ----------------------------------------------------
        # Remove bullet markers
        # ----------------------------------------------------

        clean_line = re.sub(
            r"^[•●▪◦\-*]\s*",
            "",
            line
        ).strip()

        if not clean_line:
            continue

        # ----------------------------------------------------
        # Detect known heading
        # ----------------------------------------------------

        detected_heading = detect_section_heading(
            clean_line,
            all_heading_aliases
        )

        if detected_heading:

            flush_current_block()

            blocks.append(
                clean_line
            )

            continue

        # ----------------------------------------------------
        # Strong uppercase heading signal
        # ----------------------------------------------------

        if (
            clean_line.isupper()
            and
            len(clean_line.split()) <= 8
        ):

            flush_current_block()

            blocks.append(
                clean_line
            )

            continue

        # ----------------------------------------------------
        # Add line to current semantic block
        # ----------------------------------------------------

        current_block_lines.append(
            clean_line
        )

    # --------------------------------------------------------
    # Add final block
    # --------------------------------------------------------

    flush_current_block()

    return blocks
# ============================================================
# CREATE RESUME SECTION EMBEDDINGS
# ============================================================

def create_section_embeddings(
    section_descriptions: dict
):

    section_names = list(
        section_descriptions.keys()
    )

    descriptions = list(
        section_descriptions.values()
    )

    embeddings = get_sentence_transformer().encode(
        descriptions,
        normalize_embeddings=True
    )

    return (
        section_names,
        embeddings
    )


# ============================================================
# CREATE JD PROTOTYPE EMBEDDINGS
# ============================================================

def create_jd_prototype_embeddings():

    section_names = list(
        JD_SECTION_PROTOTYPES.keys()
    )

    prototype_embeddings = {}

    for section in section_names:

        prototype_embeddings[section] = (
            get_sentence_transformer().encode(
                JD_SECTION_PROTOTYPES[section],
                normalize_embeddings=True
            )
        )

    return prototype_embeddings


# ============================================================
# CLASSIFY JD BLOCK SEMANTICALLY
# ============================================================

# ============================================================
# JD SEMANTIC CLASSIFICATION
# ============================================================

def classify_jd_block(
    block: str,
    prototype_embeddings: dict
):
    """
    Classify a job-description block using semantic similarity.

    The block is compared against semantic prototypes for
    requirements, responsibilities, experience, education
    and skills.
    """

    # --------------------------------------------------------
    # Generate embedding for the JD block
    # --------------------------------------------------------

    block_embedding = get_sentence_transformer().encode(
        [block],
        normalize_embeddings=True
    )

    # --------------------------------------------------------
    # Calculate similarity against every JD section
    # --------------------------------------------------------

    section_scores = {}

    for section, embedding in prototype_embeddings.items():

        similarity = cosine_similarity(
            block_embedding,
            embedding
        )[0][0]

        section_scores[section] = float(
            similarity
        )

    # --------------------------------------------------------
    # Rank sections from highest to lowest similarity
    # --------------------------------------------------------

    ranked_sections = sorted(
        section_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    # --------------------------------------------------------
    # Best section
    # --------------------------------------------------------

    best_section = ranked_sections[0][0]

    best_score = ranked_sections[0][1]

    # --------------------------------------------------------
    # Second-best section
    # --------------------------------------------------------

    second_section = ranked_sections[1][0]

    second_score = ranked_sections[1][1]

    # --------------------------------------------------------
    # TEMPORARY DEBUG OUTPUT
    # --------------------------------------------------------

    print("\n----------------------------------------")
    print("JD SEMANTIC CLASSIFICATION")
    print("----------------------------------------")

    print("BLOCK:")
    print(block)

    print("\nSECTION SCORES:")

    for section, score in ranked_sections:

        print(
            f"{section:20} : {score:.4f}"
        )

    print("----------------------------------------")

    # --------------------------------------------------------
    # Return classification result
    # --------------------------------------------------------

    return {
        "best_section": best_section,
        "best_score": best_score,
        "second_section": second_section,
        "second_score": second_score,
        "all_scores": section_scores
    }

# ============================================================
# CLASSIFY SHORT RESUME BLOCK
# ============================================================

def classify_short_resume_block(
    block: str,
    section_names: list,
    section_embeddings
):
    """
    Classify very short resume blocks.

    Short items such as:

        Python
        FastAPI
        PostgreSQL
        Machine Learning
        B.Tech

    do not always produce a strong enough similarity score
    when compared with long section descriptions.

    This function gives short blocks a semantic comparison
    against the resume section descriptions.
    """

    block_embedding = get_sentence_transformer().encode(
        [block],
        normalize_embeddings=True
    )

    similarities = cosine_similarity(
        block_embedding,
        section_embeddings
    )[0]

    ranked = sorted(
        zip(section_names, similarities),
        key=lambda item: item[1],
        reverse=True
    )

    best_section = ranked[0][0]
    best_score = float(ranked[0][1])

    second_section = ranked[1][0]
    second_score = float(ranked[1][1])

    return {
        "best_section": best_section,
        "best_score": best_score,
        "second_section": second_section,
        "second_score": second_score,
        "all_scores": {
            section: float(score)
            for section, score in ranked
        }
    }
# ============================================================
# STRONG JD STRUCTURAL SIGNAL
# ============================================================

def detect_strong_jd_type(
    block: str
):
    """
    Detect highly distinctive JD information patterns.

    These are structural/document signals, not keyword-based
    candidate scoring.

    They are used only when a sentence contains information
    that has a very clear document meaning.
    """

    normalized = block.lower()

    # --------------------------------------------------------
    # EXPERIENCE
    # --------------------------------------------------------

    experience_patterns = [
        r"\b\d+\+?\s*(?:years?|yrs?)\b",
        r"\b(?:minimum|required)\s+\d+\s*(?:years?|yrs?)",
        r"\bprevious\s+(?:professional|industry|work)\s+experience\b",
        r"\bprior\s+(?:professional|industry|work)\s+experience\b"
    ]

    for pattern in experience_patterns:

        if re.search(
            pattern,
            normalized
        ):

            return "experience"

    # --------------------------------------------------------
    # EDUCATION
    # --------------------------------------------------------

    education_patterns = [
        r"\bbachelor'?s\s+degree\b",
        r"\bmaster'?s\s+degree\b",
        r"\bb\.?tech\b",
        r"\bb\.?e\.?\b",
        r"\bm\.?tech\b",
        r"\bm\.?e\.?\b",
        r"\bph\.?d\b",
        r"\bdegree\s+in\b"
    ]

    for pattern in education_patterns:

        if re.search(
            pattern,
            normalized
        ):

            return "education"

    return None


# ============================================================
# CLASSIFY UNSTRUCTURED JD BLOCK
# ============================================================

def classify_unstructured_jd_block(
    block: str,
    prototype_embeddings: dict
):
    """
    Combine strong document signals with semantic
    classification.

    Semantic classification remains the primary AI mechanism.
    Strong structural signals are used for information types
    that are unambiguous, such as explicit years of experience
    or academic degree requirements.
    """

    strong_type = detect_strong_jd_type(
        block
    )

    semantic_result = classify_jd_block(
        block,
        prototype_embeddings
    )

    best_section = semantic_result[
        "best_section"
    ]

    best_score = semantic_result[
        "best_score"
    ]

    second_section = semantic_result[
        "second_section"
    ]

    second_score = semantic_result[
        "second_score"
    ]

    selected_sections = []

    # --------------------------------------------------------
    # Strong structural information
    # --------------------------------------------------------

    if strong_type:

        selected_sections.append(
            strong_type
        )

    # --------------------------------------------------------
    # Semantic primary classification
    # --------------------------------------------------------

    if best_score >= 0.40:

        if best_section not in selected_sections:

            selected_sections.append(
                best_section
            )

    # --------------------------------------------------------
    # Multi-label semantic classification
    #
    # Example:
    # "Experience with Python and TensorFlow"
    #
    # can reasonably belong to both experience and skills.
    # --------------------------------------------------------

    if (
        second_score >= 0.50
        and
        best_score - second_score <= 0.10
        and
        second_section not in selected_sections
    ):

        selected_sections.append(
            second_section
        )

    return selected_sections


# ============================================================
# ANALYZE RESUME DOCUMENT
# ============================================================

# ============================================================
# ANALYZE RESUME DOCUMENT
# ============================================================

def analyze_resume_document(
    resume_text: str
):
    """
    Analyze a resume and organize its content into semantic
    sections.

    The analyzer supports:

    1. Explicit resume headings.
    2. Structured resumes.
    3. Unstructured resumes.
    4. Semantic classification of unstructured content.
    5. Short technical skill items.
    """

    sections = {
        section: []
        for section in RESUME_SECTION_DESCRIPTIONS
    }

    # --------------------------------------------------------
    # Empty resume
    # --------------------------------------------------------

    if not resume_text or not resume_text.strip():

        return {
            section: ""
            for section in sections
        }

    # --------------------------------------------------------
    # Split resume into semantic blocks
    # --------------------------------------------------------

    blocks = split_into_blocks(
        resume_text
    )

    # --------------------------------------------------------
    # Create semantic embeddings for resume sections
    # --------------------------------------------------------

    section_names, section_embeddings = (
        create_section_embeddings(
            RESUME_SECTION_DESCRIPTIONS
        )
    )

    current_section = None

    # ========================================================
    # PROCESS EVERY BLOCK
    # ========================================================

    for block in blocks:

        # ----------------------------------------------------
        # Check whether block is an explicit section heading
        # ----------------------------------------------------

        detected_section = detect_section_heading(
            block,
            RESUME_HEADING_ALIASES
        )

        # ----------------------------------------------------
        # If heading detected, switch current section
        # ----------------------------------------------------

        if detected_section:

            current_section = detected_section

            continue

        # ----------------------------------------------------
        # STRUCTURED RESUME
        #
        # If we already know which section we're inside,
        # assign the content directly to that section.
        # ----------------------------------------------------

        if current_section:

            sections[current_section].append(
                block
            )

            continue

        # ----------------------------------------------------
        # UNSTRUCTURED RESUME
        #
        # No explicit heading has been detected.
        # Use semantic classification.
        # ----------------------------------------------------

        classification = classify_short_resume_block(
            block,
            section_names,
            section_embeddings
        )

        best_section = classification[
            "best_section"
        ]

        best_score = classification[
            "best_score"
        ]

        # ----------------------------------------------------
        # Count words in the block
        # ----------------------------------------------------

        # ----------------------------------------------------
        # SHORT TECHNICAL ITEMS
        #
        # Examples:
        #
        # Python
        # FastAPI
        # PostgreSQL
        # Machine Learning
        # Deep Learning
        #
        # Short blocks can have lower semantic similarity
        # than complete sentences.
        # ----------------------------------------------------


        # ----------------------------------------------------
        # NORMAL SEMANTIC CLASSIFICATION
        # ----------------------------------------------------

        if best_score >= 0.30:

            sections[best_section].append(
                block
            )

    # ========================================================
    # CONVERT LISTS INTO TEXT
    # ========================================================

    return {
        section: "\n".join(
            section_blocks
        )
        for section, section_blocks in sections.items()
    }

# ============================================================
# ANALYZE JD DOCUMENT
# ============================================================

def analyze_jd_document(
    job_description: str
):

    sections = {
        section: []
        for section in JD_SECTION_PROTOTYPES
    }

    if not job_description or not job_description.strip():

        return {
            section: ""
            for section in sections
        }

    blocks = split_into_blocks(
        job_description
    )

    prototype_embeddings = (
        create_jd_prototype_embeddings()
    )

    current_section = None

    first_content_block = True

    for block in blocks:

        # ====================================================
        # EXPLICIT HEADING
        # ====================================================

        detected_section = detect_section_heading(
            block,
            JD_HEADING_ALIASES
        )

        if detected_section:

            current_section = detected_section

            continue

        # ====================================================
        # SKIP LIKELY JOB TITLE
        # ====================================================

        if (
            first_content_block
            and
            is_likely_jd_title(block)
        ):

            first_content_block = False

            continue

        first_content_block = False

        # ====================================================
        # STRUCTURED JD
        # ====================================================

        if current_section:

            sections[current_section].append(
                block
            )

            continue

        # ====================================================
        # UNSTRUCTURED JD
        # ====================================================

        detected_sections = (
            classify_unstructured_jd_block(
                block,
                prototype_embeddings
            )
        )

        for section in detected_sections:

            sections[section].append(
                block
            )

    return {
        section: "\n".join(
            blocks
        )
        for section, blocks in sections.items()
    }


# ============================================================
# PUBLIC RESUME ANALYZER
# ============================================================

def analyze_resume_with_ai(
    resume_text: str
):

    return analyze_resume_document(
        resume_text
    )


# ============================================================
# PUBLIC JD ANALYZER
# ============================================================

def analyze_jd_with_ai(
    job_description: str
    ):

    return analyze_jd_document(
        job_description
    )
