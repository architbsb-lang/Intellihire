from sklearn.metrics.pairwise import cosine_similarity

from .model_registry import get_sentence_transformer


# ============================================================
# AI MODEL
# ============================================================

# ============================================================
# GENERATE EMBEDDING
# ============================================================

def generate_embedding(text: str):

    if not text or not text.strip():
        return None

    return get_sentence_transformer().encode(
        [text],
        normalize_embeddings=True
    )


# ============================================================
# CALCULATE SEMANTIC SIMILARITY
# ============================================================

def calculate_similarity(
    text1: str,
    text2: str
):

    if not text1 or not text1.strip():
        return 0.0

    if not text2 or not text2.strip():
        return 0.0

    embedding1 = generate_embedding(text1)
    embedding2 = generate_embedding(text2)

    similarity = cosine_similarity(
        embedding1,
        embedding2
    )[0][0]

    # Cosine similarity can theoretically be negative.
    # For candidate matching we keep the score between 0-100.
    similarity = max(
        0.0,
        min(1.0, float(similarity))
    )

    return round(
        similarity * 100,
        2
    )


# ============================================================
# CALCULATE MULTI-TARGET MATCH
# ============================================================

def calculate_multi_section_match(
    resume_text: str,
    jd_sections: list
):
    """
    Compare one resume section against multiple relevant
    JD sections.

    Example:

    Projects
        ↓
    Responsibilities
    Skills

    We calculate similarity against both and use the
    strongest meaningful match.
    """

    if not resume_text or not resume_text.strip():

        return {
            "score": 0.0,
            "matched_section": None,
            "status": "resume_section_missing"
        }

    available_sections = []

    for section_name, section_text in jd_sections:

        if section_text and section_text.strip():

            score = calculate_similarity(
                resume_text,
                section_text
            )

            available_sections.append(
                (
                    section_name,
                    score
                )
            )

    if not available_sections:

        return {
            "score": 0.0,
            "matched_section": None,
            "status": "jd_section_missing"
        }

    # Highest semantic relationship
    best_section, best_score = max(
        available_sections,
        key=lambda item: item[1]
    )

    return {
        "score": best_score,
        "matched_section": best_section,
        "status": "matched"
    }


# ============================================================
# SECTION-LEVEL SEMANTIC MATCHING
# ============================================================

def calculate_section_match(
    resume_sections: dict,
    jd_sections: dict
):

    results = {}


    # ========================================================
    # PROFESSIONAL SUMMARY
    # ========================================================

    resume_summary = resume_sections.get(
        "professional_summary",
        ""
    )

    summary_result = calculate_multi_section_match(
        resume_summary,
        [
            (
                "requirements",
                jd_sections.get(
                    "requirements",
                    ""
                )
            ),
            (
                "responsibilities",
                jd_sections.get(
                    "responsibilities",
                    ""
                )
            )
        ]
    )

    results["professional_summary"] = {
        "jd_section": summary_result["matched_section"],
        "score": summary_result["score"],
        "status": summary_result["status"]
    }


    # ========================================================
    # SKILLS
    # ========================================================

    resume_skills = resume_sections.get(
        "skills",
        ""
    )

    skills_result = calculate_multi_section_match(
        resume_skills,
        [
            (
                "skills",
                jd_sections.get(
                    "skills",
                    ""
                )
            ),
            (
                "requirements",
                jd_sections.get(
                    "requirements",
                    ""
                )
            )
        ]
    )

    results["skills"] = {
        "jd_section": skills_result["matched_section"],
        "score": skills_result["score"],
        "status": skills_result["status"]
    }


    # ========================================================
    # EXPERIENCE
    # ========================================================

    resume_experience = resume_sections.get(
        "experience",
        ""
    )

    experience_result = calculate_multi_section_match(
        resume_experience,
        [
            (
                "experience",
                jd_sections.get(
                    "experience",
                    ""
                )
            ),
            (
                "responsibilities",
                jd_sections.get(
                    "responsibilities",
                    ""
                )
            ),
            (
                "requirements",
                jd_sections.get(
                    "requirements",
                    ""
                )
            )
        ]
    )

    results["experience"] = {
        "jd_section": experience_result["matched_section"],
        "score": experience_result["score"],
        "status": experience_result["status"]
    }


    # ========================================================
    # PROJECTS
    # ========================================================

    resume_projects = resume_sections.get(
        "projects",
        ""
    )

    projects_result = calculate_multi_section_match(
        resume_projects,
        [
            (
                "responsibilities",
                jd_sections.get(
                    "responsibilities",
                    ""
                )
            ),
            (
                "skills",
                jd_sections.get(
                    "skills",
                    ""
                )
            ),
            (
                "requirements",
                jd_sections.get(
                    "requirements",
                    ""
                )
            )
        ]
    )

    results["projects"] = {
        "jd_section": projects_result["matched_section"],
        "score": projects_result["score"],
        "status": projects_result["status"]
    }


    # ========================================================
    # EDUCATION
    # ========================================================

    resume_education = resume_sections.get(
        "education",
        ""
    )

    education_result = calculate_multi_section_match(
        resume_education,
        [
            (
                "education",
                jd_sections.get(
                    "education",
                    ""
                )
            ),
            (
                "requirements",
                jd_sections.get(
                    "requirements",
                    ""
                )
            )
        ]
    )

    results["education"] = {
        "jd_section": education_result["matched_section"],
        "score": education_result["score"],
        "status": education_result["status"]
    }


    return results


# ============================================================
# OVERALL SEMANTIC SCORE
# ============================================================

def calculate_overall_score(
    section_results: dict
):

    weights = {

        "skills": 0.35,

        "experience": 0.25,

        "projects": 0.20,

        "education": 0.15,

        "professional_summary": 0.05
    }

    weighted_score = 0.0

    total_weight = 0.0

    for section, weight in weights.items():

        result = section_results.get(
            section
        )

        if not result:
            continue

        if result["status"] != "matched":
            continue

        weighted_score += (
            result["score"] * weight
        )

        total_weight += weight

    if total_weight == 0:

        return 0.0

    overall_score = (
        weighted_score /
        total_weight
    )

    return round(
        overall_score,
        2
    )


# ============================================================
# COMPLETE SEMANTIC ANALYSIS
# ============================================================

def analyze_resume_against_jd(
    resume_sections: dict,
    jd_sections: dict
):

    section_results = calculate_section_match(
        resume_sections,
        jd_sections
    )

    overall_score = calculate_overall_score(
        section_results
    )

    return {
        "section_scores": section_results,
        "overall_semantic_score": overall_score
    }
