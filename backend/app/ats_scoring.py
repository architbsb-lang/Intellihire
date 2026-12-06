# ============================================================
# TEXT NORMALIZATION
# ============================================================
import re
def normalize_text(text: str):
    """
    Normalize text before performing ATS matching.
    """

    if not text:
        return ""

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9+#.\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()

# ============================================================
# EXTRACT ATS KEYWORDS
# ============================================================

def extract_keywords(text: str):
    """
    Extract meaningful keywords from text.
    """

    normalized_text = normalize_text(text)

    if not normalized_text:
        return set()

    words = normalized_text.split()

    stop_words = {
        "the",
        "and",
        "or",
        "to",
        "of",
        "in",
        "for",
        "with",
        "a",
        "an",
        "is",
        "are",
        "on",
        "be",
        "this",
        "that",
        "from",
        "as",
        "by",
        "will",
        "have",
        "has",
        "should",
        "candidate"
    }

    keywords = {
        word
        for word in words
        if word not in stop_words
        and len(word) > 2
    }

    return keywords
# ============================================================
# KEYWORD MATCH
# ============================================================

def calculate_keyword_match(
    resume_text: str,
    jd_text: str
):
    """
    Calculate how many important JD keywords
    appear in the resume.
    """

    resume_keywords = extract_keywords(
        resume_text
    )

    jd_keywords = extract_keywords(
        jd_text
    )

    if not jd_keywords:
        return 0.0

    matched_keywords = (
        resume_keywords.intersection(
            jd_keywords
        )
    )

    score = (
        len(matched_keywords)
        /
        len(jd_keywords)
    ) * 100

    return round(
        score,
        2
    )
# ============================================================
# SKILLS MATCH
# ============================================================

def calculate_skills_match(
    resume_skills: str,
    jd_skills: str
):
    """
    Calculate the percentage of JD skills
    found in the candidate's skills section.
    """

    resume_skills_set = extract_keywords(
        resume_skills
    )

    jd_skills_set = extract_keywords(
        jd_skills
    )

    if not jd_skills_set:
        return 0.0

    matched_skills = (
        resume_skills_set.intersection(
            jd_skills_set
        )
    )

    score = (
        len(matched_skills)
        /
        len(jd_skills_set)
    ) * 100

    return round(
        score,
        2
    )
# ============================================================
# SECTION COMPLETENESS
# ============================================================

def calculate_section_completeness(
    resume_sections: dict
):
    """
    Calculate how complete the resume structure is.
    """

    important_sections = [
        "professional_summary",
        "skills",
        "experience",
        "projects",
        "education",
        "certifications"
    ]

    available_sections = 0

    for section in important_sections:

        content = resume_sections.get(
            section,
            ""
        )

        if content and content.strip():

            available_sections += 1

    score = (
        available_sections
        /
        len(important_sections)
    ) * 100

    return round(
        score,
        2
    )
# ============================================================
# EXPERIENCE MATCH
# ============================================================

def calculate_experience_match(
    resume_experience: str,
    jd_experience: str
):
    """
    Compare experience information between
    the resume and job description.
    """

    if not jd_experience or not jd_experience.strip():

        return 100.0

    if not resume_experience or not resume_experience.strip():

        return 0.0

    resume_years = re.findall(
        r"\b(\d+)\+?\s*(?:years?|yrs?)\b",
        resume_experience.lower()
    )

    jd_years = re.findall(
        r"\b(\d+)\+?\s*(?:years?|yrs?)\b",
        jd_experience.lower()
    )

    # --------------------------------------------------------
    # If both contain explicit years
    # --------------------------------------------------------

    if resume_years and jd_years:

        resume_required_years = max(
            int(year)
            for year in resume_years
        )

        jd_required_years = max(
            int(year)
            for year in jd_years
        )

        if resume_required_years >= jd_required_years:

            return 100.0

        return round(
            (
                resume_required_years
                /
                jd_required_years
            ) * 100,
            2
        )

    # --------------------------------------------------------
    # Experience exists but years aren't explicit
    # --------------------------------------------------------

    return 70.0
# ============================================================
# EDUCATION MATCH
# ============================================================

def calculate_education_match(
    resume_education: str,
    jd_education: str
):
    """
    Calculate education similarity using
    normalized text keywords.
    """

    if not jd_education or not jd_education.strip():

        return 100.0

    if not resume_education or not resume_education.strip():

        return 0.0

    resume_words = extract_keywords(
        resume_education
    )

    jd_words = extract_keywords(
        jd_education
    )

    if not jd_words:

        return 0.0

    matched_words = (
        resume_words.intersection(
            jd_words
        )
    )

    score = (
        len(matched_words)
        /
        len(jd_words)
    ) * 100

    return round(
        score,
        2
    )
# ============================================================
# COMPLETE ATS SCORE
# ============================================================

def calculate_ats_score(
    resume_sections: dict,
    jd_sections: dict
):
    """
    Calculate the complete ATS score.

    Weights:

    Skills Match          40%
    Keyword Match         25%
    Section Completeness  15%
    Experience Match      10%
    Education Match       10%
    """

    resume_text = "\n".join(
        content
        for content in resume_sections.values()
        if content
    )

    jd_text = "\n".join(
        content
        for content in jd_sections.values()
        if content
    )

    skills_score = calculate_skills_match(
        resume_sections.get(
            "skills",
            ""
        ),
        jd_sections.get(
            "skills",
            ""
        )
    )

    keyword_score = calculate_keyword_match(
        resume_text,
        jd_text
    )

    completeness_score = (
        calculate_section_completeness(
            resume_sections
        )
    )

    experience_score = calculate_experience_match(
        resume_sections.get(
            "experience",
            ""
        ),
        jd_sections.get(
            "experience",
            ""
        )
    )

    education_score = calculate_education_match(
        resume_sections.get(
            "education",
            ""
        ),
        jd_sections.get(
            "education",
            ""
        )
    )

    overall_score = (
        skills_score * 0.40
        +
        keyword_score * 0.25
        +
        completeness_score * 0.15
        +
        experience_score * 0.10
        +
        education_score * 0.10
    )

    return {
        "skills_match": skills_score,
        "keyword_match": keyword_score,
        "section_completeness": completeness_score,
        "experience_match": experience_score,
        "education_match": education_score,
        "overall_ats_score": round(
            overall_score,
            2
        )
    }
