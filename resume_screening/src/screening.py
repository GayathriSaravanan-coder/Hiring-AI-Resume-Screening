import math
import re
import unicodedata
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.extract import extract_experience_years

ROOT = Path(__file__).resolve().parent.parent
tfidf = joblib.load(ROOT / "models" / "tfidf.pkl")
LEVELS = ["Not found", "Diploma", "Bachelor's", "Master's", "PhD"]

SKILLS = list(dict.fromkeys("""python,java,javascript,typescript,c++,c#,sql,mysql,postgresql,
mongodb,sqlite,oracle,pandas,numpy,scipy,matplotlib,seaborn,plotly,scikit learn,tensorflow,
keras,pytorch,spacy,nltk,nlp,machine learning,deep learning,data analysis,data cleaning,
data visualization,statistics,feature engineering,eda,power bi,tableau,excel,looker,sas,spark,
hadoop,kafka,airflow,etl,data warehouse,big data,aws,azure,gcp,docker,kubernetes,git,github,
linux,ci cd,flask,fastapi,django,streamlit,react,angular,node js,html,css,rest api,
computer vision,time series,regression,classification,clustering,a b testing"""
                                 .replace("\n", "").split(",")))

SKILL_ALIASES = {
    "javascript": ("js",),
    "typescript": ("ts",),
    "postgresql": ("postgres", "postgres sql"),
    "scikit learn": ("scikit-learn", "scikit learn", "sklearn"),
    "machine learning": ("ml",),
    "nlp": ("natural language processing",),
    "power bi": ("powerbi", "power-bi"),
    "node js": ("node.js", "nodejs"),
    "ci cd": ("ci/cd", "cicd"),
    "rest api": ("restful api", "restful apis"),
    "a b testing": ("a/b testing", "ab testing", "a-b testing"),
    "aws": ("amazon web services",),
    "azure": ("microsoft azure",),
    "gcp": ("google cloud platform", "google cloud"),
}

PREFERRED_CUES = re.compile(
    r"\b(?:preferred|preferably|nice to have|bonus|desirable|optional|"
    r"a plus|an advantage)\b",
    re.IGNORECASE,
)
REQUIRED_CUES = re.compile(
    r"\b(?:required|required skills|must have|must possess|mandatory|essential)\b",
    re.IGNORECASE,
)
EXCLUDED_CUES = re.compile(
    r"\b(?:not required|not necessary|not a requirement)\b", re.IGNORECASE
)
_NEGATED_SKILL_PREFIX = re.compile(
    r"(?:\bno\b|\bnever\b|\bwithout\b|\black(?:s|ing)?\b|"
    r"\bnot\s+(?!only\b)(?:familiar|proficient|skilled|experienced|"
    r"knowledgeable|comfortable)\b|\b(?:unfamiliar|inexperienced)\b|"
    r"\b(?:do not|don't|does not|doesn't|cannot|can't)\b)"
    r"(?:[\w\s]{0,36})$",
    re.IGNORECASE,
)
_NEGATED_SKILL_SUFFIX = re.compile(
    r"^\s+(?:is|am|are|was|were)?\s*(?:not|never)\s+(?:a\s+)?"
    r"(?:skill|strength|proficient|skilled|experienced|familiar|"
    r"knowledgeable|comfortable|able)\b",
    re.IGNORECASE,
)
EXPERIENCE_PATTERNS = (
    re.compile(
        r"\b(?:at least|minimum(?: of)?|min\.?)\s*(\d{1,2})\+?\s*"
        r"(?:years?|yrs?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(\d{1,2})\+?\s*(?:years?|yrs?)\s+(?:of\s+)?"
        r"(?:relevant\s+)?experience\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bexperience\s*(?:of|:)?\s*(?:at least|minimum(?: of)?|min\.?)?\s*"
        r"(\d{1,2})\+?\s*(?:years?|yrs?)\b",
        re.IGNORECASE,
    ),
)

DEFAULT_WEIGHTS = {"sk": 25, "pr": 10, "se": 30, "ex": 25, "ed": 20}
WEIGHT_COLUMNS = {
    "sk": "Skills",
    "pr": "Preferred skills",
    "se": "Semantic",
    "ex": "Experience",
    "ed": "Education",
}
SCORE_COLUMNS = (
    "Skills", "Preferred skills", "Semantic", "Experience", "Education",
)


def _normalize_phrase(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = re.sub(r"[^a-z0-9+#]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    return _normalize_phrase(text)


def _skill_patterns():
    patterns = {}
    for skill in SKILLS:
        terms = (skill, *SKILL_ALIASES.get(skill, ()))
        normalized = {_normalize_phrase(term) for term in terms}
        patterns[skill] = tuple(
            re.compile(r"(?<![a-z0-9+#])" + re.escape(term) + r"(?![a-z0-9+#])")
            for term in sorted(normalized, key=len, reverse=True)
            if term
        )
    return patterns


_SKILL_PATTERNS = _skill_patterns()


def skills_in(text):
    """Return canonical skill names found in raw or normalized text."""
    normalized = _normalize_phrase(text)
    return [
        skill for skill in SKILLS
        if any(pattern.search(normalized) for pattern in _SKILL_PATTERNS[skill])
    ]


def _classify_skill(segment, skill):
    normalized = _normalize_phrase(segment)
    matches = [
        match
        for pattern in _SKILL_PATTERNS[skill]
        for match in pattern.finditer(normalized)
    ]
    if not matches:
        return "required"
    match = min(matches, key=lambda item: item.start())
    prefix_start = max(0, match.start() - 100)
    prefix = normalized[prefix_start:match.start()]
    suffix = normalized[match.end():match.end() + 60]
    preferred_distances = [
        match.start() - (prefix_start + cue.end())
        for cue in PREFERRED_CUES.finditer(prefix)
    ]
    preferred_distances.extend(
        cue.start() for cue in PREFERRED_CUES.finditer(suffix)
    )
    required_distances = [
        match.start() - (prefix_start + cue.end())
        for cue in REQUIRED_CUES.finditer(prefix)
    ]
    required_distances.extend(
        cue.start() for cue in REQUIRED_CUES.finditer(suffix)
    )
    excluded_distances = [
        match.start() - (prefix_start + cue.end())
        for cue in EXCLUDED_CUES.finditer(prefix)
    ]
    excluded_distances.extend(
        cue.start() for cue in EXCLUDED_CUES.finditer(suffix)
    )
    nearest_preferred = min(preferred_distances, default=None)
    nearest_required = min(required_distances, default=None)
    nearest_excluded = min(excluded_distances, default=None)
    if nearest_excluded is not None:
        return "preferred" if nearest_preferred is not None else "excluded"
    if nearest_preferred is not None and (
        nearest_required is None or nearest_preferred < nearest_required
    ):
        return "preferred"
    return "required"


def job_requirements(job):
    """Extract canonical required/preferred skills and explicit criteria."""
    required = []
    preferred = []
    for segment in re.split(r"[\n\r;.!?]+", str(job)):
        normalized = _normalize_phrase(segment)
        for skill in skills_in(normalized):
            category = _classify_skill(segment, skill)
            if category == "excluded":
                continue
            target = preferred if category == "preferred" else required
            if skill not in target:
                target.append(skill)

    # A skill described as both preferred and required is treated as required.
    preferred = [skill for skill in preferred if skill not in required]
    years = experience_requirement(job)
    education = edu_level(job)
    return {
        "required_skills": required,
        "preferred_skills": preferred,
        "experience_years": years,
        "education_level": education,
    }


def jd_skills(job):
    requirements = job_requirements(job)
    return requirements["required_skills"] + requirements["preferred_skills"]


def _candidate_skills(text):
    found = set()
    clauses = re.split(
        r"[\n\r.!?;]+|\b(?:but|however|although|yet)\b",
        str(text),
        flags=re.IGNORECASE,
    )
    for clause in clauses:
        normalized = _normalize_phrase(clause)
        for skill in SKILLS:
            for pattern in _SKILL_PATTERNS[skill]:
                for match in pattern.finditer(normalized):
                    prefix = normalized[max(0, match.start() - 48):match.start()]
                    suffix = normalized[match.end():match.end() + 42]
                    if (
                        _NEGATED_SKILL_PREFIX.search(prefix)
                        or _NEGATED_SKILL_SUFFIX.search(suffix)
                    ):
                        break
                    found.add(skill)
                    break
                else:
                    continue
                break
    return found


def years_of(text):
    return extract_experience_years(text)


def experience_requirement(job):
    matches = [
        int(match.group(1))
        for pattern in EXPERIENCE_PATTERNS
        for match in pattern.finditer(str(job))
    ]
    return min(matches) if matches else 0


def edu_level(text):
    t = str(text).lower()
    if re.search(r"\b(ph\.?d|doctorate)\b", t):
        return 4
    if re.search(r"\b(master'?s?|m\.tech|mtech|m\.sc|msc|m\.e|mba|mca)\b", t):
        return 3
    if re.search(r"\b(bachelor'?s?|b\.tech|btech|b\.e|b\.sc|bsc|b\.com|bca)\b", t):
        return 2
    if re.search(r"\bdiploma\b", t):
        return 1
    return 0


def anonymize(text, name=""):
    """Remove common identity clues; this is de-identification, not a guarantee."""
    t = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", " ", str(text))
    t = re.sub(r"\+?\d[\d\s\-]{8,}\d", " ", t)
    t = re.sub(r"http\S+|www\S+|linkedin\S*|github\S*", " ", t, flags=re.I)
    t = re.sub(
        r"\b(?:date of birth|dob|gender|marital status|nationality|religion)\b"
        r"\s*[:\-]?\s*[\w/\-]+", " ", t, flags=re.I,
    )
    t = re.sub(r"\bage\s*[:\-]\s*\d+", " ", t, flags=re.I)
    t = re.sub(
        r"\b(?:he|she|his|her|him|mr|mrs|ms|miss|male|female)\b\.?",
        " ", t, flags=re.I,
    )
    for part in re.split(r"[\W_]+", str(name)):
        if len(part) > 2:
            t = re.sub(r"\b" + re.escape(part) + r"\b", " ", t, flags=re.I)
    return t


def _experience_score(candidate_years, required_years):
    if not required_years:
        return 0.0
    return round(min(candidate_years / required_years, 1) * 100, 1)


def _education_score(candidate_level, required_level):
    if not required_level:
        return 0.0
    return round(min(candidate_level / required_level, 1) * 100, 1)


def _match_score(matched, required):
    if not required:
        return 0.0
    return round(100 * len(matched) / len(required), 1)


def _empty_result():
    columns = [
        "id", "Name", "Resume", "Skills", "Preferred skills", "Semantic",
        "Experience", "Education", "matched_skills", "missing_skills",
        "matched_preferred_skills", "missing_preferred_skills", "required_skills",
        "preferred_skills", "years", "edu_level", "required_years",
        "required_education", "experience_applicable", "education_applicable",
    ]
    return pd.DataFrame(columns=columns)


def score_all(job, items, blind=False):
    """Score resumes against explicit job requirements and text similarity."""
    requirements = job_requirements(job)
    required = requirements["required_skills"]
    preferred = requirements["preferred_skills"]
    required_years = requirements["experience_years"]
    required_education = requirements["education_level"]
    jd_text = clean(job)

    if not items:
        return _empty_result()

    scoring_texts = [
        anonymize(item["text"], item.get("name", "")) if blind else item["text"]
        for item in items
    ]
    cleaned_resumes = [clean(text) for text in scoring_texts]
    if jd_text:
        similarities = cosine_similarity(
            tfidf.transform([jd_text]), tfidf.transform(cleaned_resumes)
        )[0]
    else:
        similarities = [0.0] * len(items)

    rows = []
    for index, (item, scoring_text, cleaned_resume, similarity) in enumerate(
        zip(items, scoring_texts, cleaned_resumes, similarities)
    ):
        found = _candidate_skills(scoring_text)
        matched_required = [skill for skill in required if skill in found]
        missing_required = [skill for skill in required if skill not in found]
        matched_preferred = [skill for skill in preferred if skill in found]
        missing_preferred = [skill for skill in preferred if skill not in found]
        candidate_years = years_of(scoring_text)
        candidate_education = edu_level(scoring_text)
        rows.append({
            "id": index,
            "Name": f"Candidate {index + 1}" if blind else item.get("name", f"Candidate {index + 1}"),
            "Resume": scoring_text if blind else item["text"],
            "Skills": _match_score(matched_required, required),
            "Preferred skills": _match_score(matched_preferred, preferred),
            "Semantic": round(max(0.0, min(float(similarity), 1.0)) * 100, 1),
            "Experience": _experience_score(candidate_years, required_years),
            "Education": _education_score(candidate_education, required_education),
            "matched_skills": ", ".join(matched_required),
            "missing_skills": ", ".join(missing_required),
            "matched_preferred_skills": ", ".join(matched_preferred),
            "missing_preferred_skills": ", ".join(missing_preferred),
            "required_skills": ", ".join(required),
            "preferred_skills": ", ".join(preferred),
            "years": candidate_years,
            "edu_level": candidate_education,
            "required_years": required_years,
            "required_education": required_education,
            "experience_applicable": bool(required_years),
            "education_applicable": bool(required_education),
        })
    return pd.DataFrame(rows)


def _active_components(df):
    if df.empty:
        return []
    active = []
    if any(str(value).strip() for value in df.get("required_skills", [])):
        active.append("sk")
    if any(str(value).strip() for value in df.get("preferred_skills", [])):
        active.append("pr")
    active.append("se")
    if bool(df["experience_applicable"].iloc[0]):
        active.append("ex")
    if bool(df["education_applicable"].iloc[0]):
        active.append("ed")
    return active


def normalize_weights(weights, active_components=None):
    """Normalize user-configured weight values across applicable components."""
    configured = {}
    for key in DEFAULT_WEIGHTS:
        try:
            value = float(weights.get(key, DEFAULT_WEIGHTS[key]))
        except (TypeError, ValueError, AttributeError):
            value = 0.0
        configured[key] = max(0.0, value) if math.isfinite(value) else 0.0

    active = list(DEFAULT_WEIGHTS if active_components is None else active_components)
    if not active:
        return {key: 0.0 for key in DEFAULT_WEIGHTS}
    total = sum(configured[key] for key in active)
    if total <= 0:
        equal_weight = 1.0 / len(active)
        return {key: equal_weight if key in active else 0.0 for key in DEFAULT_WEIGHTS}
    return {
        key: configured[key] / total if key in active else 0.0
        for key in DEFAULT_WEIGHTS
    }


def status_of(score):
    """Scores are decision-support signals; every candidate requires human review."""
    return "Review manually"


def weighted(df, weights):
    """Apply normalized configured weights and retain each component's contribution."""
    result = df.copy()
    active = _active_components(result)
    normalized = normalize_weights(weights, active)

    for key, column in WEIGHT_COLUMNS.items():
        weight_column = f"{column} weight"
        contribution_column = f"{column} contribution"
        if column not in result.columns:
            result[column] = 0.0
        result[weight_column] = normalized[key]
        result[contribution_column] = (
            pd.to_numeric(result[column], errors="coerce").fillna(0) * normalized[key]
        ).round(4)

    contributions = [f"{column} contribution" for column in SCORE_COLUMNS]
    result["Score"] = result[contributions].sum(axis=1).round(1)
    result["similarity"] = result["Semantic"]
    result["skill_match"] = result["Skills"]
    result["Status"] = result["Score"].apply(status_of)
    result.attrs["normalized_weights"] = normalized
    return result


def export_results(df, blind=False):
    """Prepare a clear ranked-list export with no raw resume or internal ID."""
    result = df.copy()
    if blind:
        ids = result.get("id", pd.Series(range(len(result)), index=result.index))
        labels = pd.Series(
            [f"Candidate {int(index) + 1}" for index in ids],
            index=result.index,
        )
        result = result.drop(
            columns=[
                "Name", "Resume", "id", "Email", "Phone", "Candidate name",
                "email", "phone", "candidate_name",
            ],
            errors="ignore",
        )
    else:
        labels = result.get("Label", result.get("Name"))

    result = result.drop(
        columns=["Resume", "Name", "id", "Label", "similarity", "skill_match"],
        errors="ignore",
    )
    if labels is not None:
        result.insert(0, "Candidate", labels.to_numpy())
    exported = result.rename(columns={
        "Score": "Alignment score (0-100)",
        "Skills": "Required skills",
        "Semantic": "TF-IDF text similarity",
        "Semantic weight": "TF-IDF text similarity weight",
        "Semantic contribution": "TF-IDF text similarity contribution",
    })

    for column in exported.columns:
        if pd.api.types.is_object_dtype(exported[column]) or pd.api.types.is_string_dtype(exported[column]):
            exported[column] = exported[column].map(_neutralize_csv_text)
    return exported


def _neutralize_csv_text(value):
    """Neutralize spreadsheet formula prefixes in untrusted text cells."""
    if not isinstance(value, str):
        return value
    text = value.lstrip("\ufeff \t\r\n")
    if text.startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
        return "'" + value
    return value
