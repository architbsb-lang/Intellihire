"""Deterministic, evidence-preserving technical skill extraction."""

from __future__ import annotations

import re
from collections import OrderedDict

from .schemas import EvidenceItem, JobSkillRequirement, SkillEvidence


# Canonical names and common resume/JD aliases. This catalog is intentionally
# extensible; unknown skills are not fabricated from arbitrary capitalized text.
SKILL_CATALOG: dict[str, tuple[str, tuple[str, ...]]] = {
    "Python": ("Programming Languages", ("python",)),
    "Java": ("Programming Languages", ("java",)),
    "C++": ("Programming Languages", ("c++", "cpp")),
    "C#": ("Programming Languages", ("c#", "c sharp")),
    "JavaScript": ("Programming Languages", ("javascript", "js")),
    "TypeScript": ("Programming Languages", ("typescript", "ts")),
    "SQL": ("Programming Languages", ("sql", "structured query language")),
    "Go": ("Programming Languages", ("golang", "go")),
    "R": ("Programming Languages", ("r language", "r programming", "r")),
    "Ruby": ("Programming Languages", ("ruby",)),
    "PHP": ("Programming Languages", ("php",)),
    "Scala": ("Programming Languages", ("scala",)),
    "Kotlin": ("Programming Languages", ("kotlin",)),
    "Swift": ("Programming Languages", ("swift",)),
    "Rust": ("Programming Languages", ("rust",)),
    "Bash": ("Programming Languages", ("bash", "shell scripting")),
    "Perl": ("Programming Languages", ("perl",)),
    "Objective-C": ("Programming Languages", ("objective-c", "objective c")),
    "Elixir": ("Programming Languages", ("elixir",)),
    "Haskell": ("Programming Languages", ("haskell",)),
    "Julia": ("Programming Languages", ("julia",)),
    "MATLAB": ("Programming Languages", ("matlab",)),
    "Dart": ("Programming Languages", ("dart",)),
    "Lua": ("Programming Languages", ("lua",)),
    "Groovy": ("Programming Languages", ("groovy",)),
    "PL/SQL": ("Programming Languages", ("pl/sql", "plsql")),
    "Machine Learning": ("Machine Learning and AI", ("machine learning", "ml")),
    "Data Science": ("Machine Learning and AI", ("data science",)),
    "Data Analytics": ("Machine Learning and AI", ("data analytics",)),
    "Deep Learning": ("Machine Learning and AI", ("deep learning",)),
    "Natural Language Processing": ("Machine Learning and AI", ("natural language processing", "nlp")),
    "Computer Vision": ("Machine Learning and AI", ("computer vision", "cv")),
    "Generative AI": ("Machine Learning and AI", ("generative ai", "genai", "gen ai")),
    "Large Language Models": ("Machine Learning and AI", ("large language models", "llms", "llm")),
    "Retrieval-Augmented Generation": ("Machine Learning and AI", ("retrieval-augmented generation", "retrieval augmented generation", "rag")),
    "Transformers": ("Machine Learning and AI", ("transformers", "transformer models")),
    "Reinforcement Learning": ("Machine Learning and AI", ("reinforcement learning",)),
    "MLOps": ("Machine Learning and AI", ("mlops", "machine learning operations")),
    "Feature Engineering": ("Machine Learning and AI", ("feature engineering",)),
    "Recommender Systems": ("Machine Learning and AI", ("recommender systems", "recommendation systems")),
    "Predictive Analytics": ("Machine Learning and AI", ("predictive analytics",)),
    "TensorFlow": ("Frameworks and Libraries", ("tensorflow", "tf")),
    "PyTorch": ("Frameworks and Libraries", ("pytorch", "torch")),
    "scikit-learn": ("Frameworks and Libraries", ("scikit-learn", "scikit learn", "sklearn")),
    "Pandas": ("Frameworks and Libraries", ("pandas",)),
    "NumPy": ("Frameworks and Libraries", ("numpy",)),
    "Keras": ("Frameworks and Libraries", ("keras",)),
    "Hugging Face": ("Frameworks and Libraries", ("hugging face", "huggingface")),
    "XGBoost": ("Frameworks and Libraries", ("xgboost",)),
    "LightGBM": ("Frameworks and Libraries", ("lightgbm",)),
    "CatBoost": ("Frameworks and Libraries", ("catboost",)),
    "OpenCV": ("Frameworks and Libraries", ("opencv",)),
    "spaCy": ("Frameworks and Libraries", ("spacy",)),
    "NLTK": ("Frameworks and Libraries", ("nltk",)),
    "FastAPI": ("Frameworks and Libraries", ("fastapi",)),
    "Flask": ("Frameworks and Libraries", ("flask",)),
    "Django": ("Frameworks and Libraries", ("django",)),
    "Spring": ("Frameworks and Libraries", ("spring framework", "spring boot")),
    ".NET": ("Frameworks and Libraries", (".net", "dotnet")),
    "Node.js": ("Frameworks and Libraries", ("node.js", "nodejs")),
    "Express": ("Frameworks and Libraries", ("express.js", "express")),
    "PostgreSQL": ("Databases", ("postgresql", "postgres")),
    "MySQL": ("Databases", ("mysql",)),
    "SQLite": ("Databases", ("sqlite",)),
    "MongoDB": ("Databases", ("mongodb", "mongo db")),
    "Redis": ("Databases", ("redis",)),
    "Oracle Database": ("Databases", ("oracle database", "oracle db")),
    "Microsoft SQL Server": ("Databases", ("microsoft sql server", "ms sql server", "sql server")),
    "Cassandra": ("Databases", ("cassandra",)),
    "DynamoDB": ("Databases", ("dynamodb", "dynamo db")),
    "Elasticsearch": ("Databases", ("elasticsearch", "elastic search")),
    "Snowflake": ("Databases", ("snowflake",)),
    "Google BigQuery": ("Databases", ("bigquery", "big query")),
    "Amazon Redshift": ("Databases", ("redshift",)),
    "Databricks": ("Databases", ("databricks",)),
    "Neo4j": ("Databases", ("neo4j",)),
    "MariaDB": ("Databases", ("mariadb",)),
    "AWS": ("Cloud and DevOps", ("aws", "amazon web services")),
    "Microsoft Azure": ("Cloud and DevOps", ("microsoft azure", "azure")),
    "Google Cloud": ("Cloud and DevOps", ("google cloud platform", "google cloud", "gcp")),
    "Docker": ("Cloud and DevOps", ("docker",)),
    "Kubernetes": ("Cloud and DevOps", ("kubernetes", "k8s")),
    "Git": ("Cloud and DevOps", ("git",)),
    "GitHub Actions": ("Cloud and DevOps", ("github actions",)),
    "Jenkins": ("Cloud and DevOps", ("jenkins",)),
    "Terraform": ("Cloud and DevOps", ("terraform",)),
    "CI/CD": ("Cloud and DevOps", ("ci/cd", "continuous integration", "continuous delivery")),
    "Linux": ("Cloud and DevOps", ("linux",)),
    "OpenShift": ("Cloud and DevOps", ("openshift",)),
    "Helm": ("Cloud and DevOps", ("helm charts", "helm")),
    "Ansible": ("Cloud and DevOps", ("ansible",)),
    "Prometheus": ("Cloud and DevOps", ("prometheus",)),
    "Grafana": ("Cloud and DevOps", ("grafana",)),
    "GitLab CI": ("Cloud and DevOps", ("gitlab ci",)),
    "HTML": ("Web Technologies", ("html", "html5")),
    "CSS": ("Web Technologies", ("css", "css3")),
    "React": ("Web Technologies", ("react.js", "reactjs", "react")),
    "Angular": ("Web Technologies", ("angular",)),
    "Vue.js": ("Web Technologies", ("vue.js", "vuejs")),
    "Svelte": ("Web Technologies", ("svelte",)),
    "Next.js": ("Web Technologies", ("next.js", "nextjs")),
    "Tailwind CSS": ("Web Technologies", ("tailwind css", "tailwind")),
    "Streamlit": ("Web Technologies", ("streamlit",)),
    "REST APIs": ("Other Technical Skills", ("rest api", "rest apis", "restful api", "restful apis")),
    "GraphQL": ("Other Technical Skills", ("graphql",)),
    "Apache Kafka": ("Other Technical Skills", ("apache kafka", "kafka")),
    "Apache Spark": ("Other Technical Skills", ("apache spark", "pyspark", "spark")),
    "Airflow": ("Other Technical Skills", ("apache airflow", "airflow")),
    "Power BI": ("Other Technical Skills", ("power bi",)),
    "Tableau": ("Other Technical Skills", ("tableau",)),
    "Microsoft Excel": ("Other Technical Skills", ("microsoft excel", "excel")),
    "Agile": ("Other Technical Skills", ("agile", "scrum")),
    "Hadoop": ("Other Technical Skills", ("hadoop",)),
    "dbt": ("Other Technical Skills", ("dbt",)),
    "Airbyte": ("Other Technical Skills", ("airbyte",)),
    "Jira": ("Other Technical Skills", ("jira",)),
}

_SKILL_CATEGORY_ORDER = (
    "Programming Languages",
    "Machine Learning and AI",
    "Frameworks and Libraries",
    "Databases",
    "Cloud and DevOps",
    "Web Technologies",
    "Other Technical Skills",
)


def _pattern(alias: str) -> re.Pattern[str]:
    escaped = re.escape(alias)
    return re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", re.IGNORECASE)


_PATTERNS = {
    name: [(alias, _pattern(alias)) for alias in aliases]
    for name, (_, aliases) in SKILL_CATALOG.items()
}
_CONTEXT_SENSITIVE = {"Go", "R", "Ruby", "Swift", "Rust", "Scala", "Julia", "Dart"}
_TECHNICAL_CUES = (
    "language", "programming", "developed", "built", "implemented", "using", "written in",
    "worked with", "experience with", "tech stack", "technology stack", "powered by",
    "must have", "required", "proficiency", "proficient", "knowledge of", "strong knowledge",
)
MAX_SKILL_EVIDENCE_PER_NAME = 20
MAX_JD_LINES_TO_ANALYZE = 2_000


def find_skills(text: str, *, source_section: str | None = None) -> list[SkillEvidence]:
    """Return one canonical skill per name, retaining every evidence location."""
    found: OrderedDict[str, SkillEvidence] = OrderedDict()
    if not text:
        return []

    for canonical, (category, aliases) in SKILL_CATALOG.items():
        refs: list[EvidenceItem] = []
        for alias, regex in _PATTERNS[canonical]:
            for match in regex.finditer(text):
                if canonical in _CONTEXT_SENSITIVE:
                    context = text[max(0, match.start() - 50): min(len(text), match.end() + 50)].lower()
                    if canonical == "Go" and re.match(r"\s+(?:to|home|out|back|on|for|ahead|there|through|over)\b", text[match.end():], re.I):
                        continue
                    technical_context = source_section in {"technical_skills", "required_skills", "preferred_skills", "requirements", "skills"} or any(cue in context for cue in _TECHNICAL_CUES)
                    if not technical_context:
                        continue
                line_start = text.rfind("\n", 0, match.start()) + 1
                line_end = text.find("\n", match.end())
                if line_end < 0:
                    line_end = len(text)
                evidence = text[line_start:line_end].strip()[:400]
                refs.append(EvidenceItem(
                    text=evidence,
                    source_section=source_section,
                    start_offset=match.start(),
                    end_offset=match.end(),
                ))
                if len(refs) >= MAX_SKILL_EVIDENCE_PER_NAME:
                    break
            if len(refs) >= MAX_SKILL_EVIDENCE_PER_NAME:
                break
        if not refs:
            continue
        if source_section == "technical_skills":
            classification = "explicit"
        elif source_section in {"work_experience", "projects"}:
            classification = "inferred"
        else:
            classification = "mentioned"
        found[canonical] = SkillEvidence(
            name=canonical,
            category=category,
            classification=classification,
            text=refs[0].text,
            source_section=source_section,
            start_offset=refs[0].start_offset,
            end_offset=refs[0].end_offset,
            references=refs,
        )
    return list(found.values())


def group_skills(skills: list[SkillEvidence]) -> dict[str, list[SkillEvidence]]:
    grouped = {category: [] for category in _SKILL_CATEGORY_ORDER}
    for skill in skills:
        grouped.setdefault(skill.category, []).append(skill)
    return {category: values for category, values in grouped.items() if values}


def skills_for_jd(text: str, source_section: str | None = None) -> list[JobSkillRequirement]:
    """Classify skills only when local language or a clear section heading supports it."""
    output: list[JobSkillRequirement] = []
    if not text:
        return output
    lines = text.splitlines() or [text]
    lines = lines[:MAX_JD_LINES_TO_ANALYZE]
    full_offset = 0
    heading_context: str | None = None
    heading_patterns = (
        (re.compile(r"^(?:required|must[- ]have|required skills|requirements|essential qualifications|minimum qualifications)\s*:?$", re.I), "required"),
        (re.compile(r"^(?:preferred qualifications|preferred skills|nice[- ]to[- ]have|good[- ]to[- ]have|bonus skills|additional skills)\s*:?$", re.I), "preferred"),
    )
    for line in lines:
        heading = next((kind for pattern, kind in heading_patterns if pattern.match(line.strip(" :*-"))), None)
        if heading:
            heading_context = heading
            full_offset += len(line) + 1
            continue
        if re.match(r"^(?:responsibilities|what you(?:'|’)ll do|about the role|benefits|company overview|job description)\s*:?$", line.strip(" :*-"), re.I):
            heading_context = None
        line_skills = find_skills(line, source_section=source_section)
        for skill in line_skills:
            ref = skill.references[0]
            position = ref.start_offset or 0
            clauses = list(re.finditer(r"[^.;!?|]+", line))
            clause_match = next((value for value in clauses if value.start() <= position < value.end()), None)
            clause = clause_match.group(0) if clause_match else line
            preferred_pattern = re.compile(r"\b(preferred|preferably|ideally|desired|desirable|nice[- ]to[- ]have|good[- ]to[- ]have|bonus(?: skills)?|a plus|advantageous)\b", re.I)
            required_pattern = re.compile(r"\b(required|must(?: have)?|mandatory|minimum(?: qualifications?)?|essential(?: qualifications?)?|need(?:ed)?|proficien(?:t|cy)(?: in)?|strong knowledge of|candidates? should have)\b", re.I)
            preferred_hits = list(preferred_pattern.finditer(clause))
            required_hits = list(required_pattern.finditer(clause))
            confidence = 0.35
            classification_evidence = None
            if source_section in {"required_skills", "requirements"}:
                requirement = "required"
                confidence, classification_evidence = 0.9, f"JD section: {source_section}"
            elif source_section == "preferred_skills":
                requirement = "preferred"
                confidence, classification_evidence = 0.9, f"JD section: {source_section}"
            elif preferred_hits and not required_hits:
                requirement = "preferred"
                confidence, classification_evidence = 0.95, clause.strip()[:300]
            elif required_hits and not preferred_hits:
                requirement = "required"
                confidence, classification_evidence = 0.95, clause.strip()[:300]
            elif preferred_hits and required_hits:
                skill_position = position - (clause_match.start() if clause_match else 0)
                def nearest(hits):
                    return min((min(abs(skill_position-hit.start()), abs(skill_position-hit.end())) for hit in hits), default=10_000)
                preferred_distance, required_distance = nearest(preferred_hits), nearest(required_hits)
                if min(preferred_distance, required_distance) <= 55 and abs(preferred_distance-required_distance) >= 3:
                    requirement = "preferred" if preferred_distance < required_distance else "required"
                    confidence, classification_evidence = 0.8, clause.strip()[:300]
                else:
                    requirement = "mentioned"
                    confidence, classification_evidence = 0.45, clause.strip()[:300]
            elif heading_context:
                requirement = heading_context
                confidence, classification_evidence = 0.75, f"JD heading context: {heading_context}"
            else:
                requirement = "mentioned"
            output.append(JobSkillRequirement(
                **skill.model_dump(exclude={"references"}),
                requirement_type=requirement,
                classification_confidence=confidence,
                classification_evidence=classification_evidence,
                references=[EvidenceItem(
                    **reference.model_dump(exclude={"start_offset", "end_offset"}),
                    start_offset=(reference.start_offset or 0) + full_offset,
                    end_offset=(reference.end_offset or 0) + full_offset,
                ) for reference in skill.references],
            ))
        full_offset += len(line) + 1
    return output
