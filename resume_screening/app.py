import os
import re

import pandas as pd
import plotly.express as px
import streamlit as st

from src.db import history, persistence_enabled, save_run, update_run
from src.extract import ResumeExtractionError, process_uploads, read_resume
from src.screening import (
    DEFAULT_WEIGHTS,
    export_results,
    score_all,
    weighted,
)


PAGES = (
    "Dashboard",
    "Job Description",
    "Upload Resumes",
    "Ranked Candidates",
    "Analytics",
)
REVIEW_STATUSES = ("Needs review", "Reviewed", "Follow-up")
WEIGHT_KEYS = {
    "Required-skill coverage": "w_sk",
    "Preferred-skill coverage": "w_pr",
    "TF-IDF similarity": "w_se",
    "Experience match": "w_ex",
    "Education match": "w_ed",
}

st.set_page_config(
    page_title="Hiring AI | Candidate Screening",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

try:
    secret_value = st.secrets.get("HIRING_AI_DISABLE_PERSISTENCE", "")
except Exception:
    secret_value = ""
if str(secret_value).strip().casefold() in {"1", "true", "yes", "on"}:
    os.environ["HIRING_AI_DISABLE_PERSISTENCE"] = "true"

S = st.session_state
S.setdefault("nav", "Dashboard")
S.setdefault("jd", "")
S.setdefault("job_title", "Untitled role")
S.setdefault("jdfile", "")
S.setdefault("resumes", [])
S.setdefault("open", None)
S.setdefault("blindres", None)
S.setdefault("blind", False)
S.setdefault("saved_job_id", None)
S.setdefault("upload_reports", [])
S.setdefault("review_statuses", {})
S.setdefault("run_version", 0)
S.setdefault("msg", "")
S.setdefault("persistence_error", "")
S.setdefault("filter_score", (0, 100))
S.setdefault("filter_skills", [])
S.setdefault("filter_min_exp", 0)
S.setdefault("filter_unknown_exp", True)
S.setdefault("filter_review_status", list(REVIEW_STATUSES))
for key, value in DEFAULT_WEIGHTS.items():
    S.setdefault(WEIGHT_KEYS.get(key, f"w_{key}"), value)


# Static styles and hero markup only. User-controlled values stay in Streamlit
# widgets and are never interpolated into unsafe HTML.
st.markdown(
    """
    <style>
    :root {
        --ink: #233a45;
        --muted: #687b83;
        --surface: #ffffff;
        --canvas: #f7fafa;
        --accent: #178a82;
        --accent-dark: #116e68;
        --teal-soft: #e7f5f2;
        --lavender-soft: #f0edfb;
        --border: #e3eceb;
    }
    html, body, [class*="css"] {
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        color: var(--ink);
    }
    .stApp { background: var(--canvas); }
    [data-testid="stMainBlockContainer"] {
        max-width: 100%;
        box-sizing: border-box;
        padding: 0.4rem clamp(1rem, 3vw, 3rem) 3rem !important;
    }
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {
        display: none !important;
    }
    .st-key-topbar {
        padding: 0.25rem 0 0.35rem;
        margin-bottom: -0.5rem;
        border-bottom: 1px solid var(--border);
    }
    .st-key-topbar [data-testid="stHorizontalBlock"] { align-items: center; gap: 1.1rem; }
    .brand-mark {
        color: var(--ink);
        font-size: 1.18rem;
        font-weight: 750;
        letter-spacing: -0.045em;
        white-space: nowrap;
    }
    .brand-mark span { color: var(--accent); }
    [data-testid="stRadio"] > label { display: none; }
    [data-testid="stRadio"] [role="radiogroup"] {
        display: flex;
        flex-wrap: nowrap;
        justify-content: center;
        gap: 0.3rem;
    }
    [data-testid="stRadio"] [role="radiogroup"] label {
        position: relative;
        min-height: 2.55rem;
        padding: 0.55rem 0.8rem;
        border: 1px solid transparent;
        border-radius: 10px;
        color: #586d72;
        font-size: 0.89rem;
        font-weight: 570;
        white-space: nowrap;
        transition: color 120ms ease, background 120ms ease, border-color 120ms ease;
    }
    [data-testid="stRadio"] [data-testid="stRadioOption"] > div > div:first-child {
        display: none !important;
    }
    [data-testid="stRadio"] [role="radiogroup"] [data-testid="stRadioOption"][data-selected="true"] {
        background: var(--teal-soft);
        border-color: #cde8e3;
        color: var(--accent-dark);
        font-weight: 680;
    }
    [data-testid="stRadio"] [role="radiogroup"] label:hover {
        background: #f0f7f6;
        color: var(--accent-dark);
    }
    [data-testid="stRadio"] [role="radiogroup"] label:focus-within {
        outline: 3px solid #796bc3;
        outline-offset: 2px;
    }
    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 16px;
        min-height: 112px;
        padding: 1rem 1.2rem;
        box-shadow: 0 5px 18px rgba(35, 58, 69, 0.045);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--ink); font-weight: 680; }
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 10px;
        font-weight: 600;
        min-height: 2.8rem;
        border-color: #d8e6e4;
        transition: transform 120ms ease, box-shadow 120ms ease;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 5px 14px rgba(23, 138, 130, 0.12);
        border-color: #acd5d0;
    }
    div.stButton > button[kind="primary"] {
        background: var(--accent);
        border-color: var(--accent);
        color: #ffffff;
    }
    h1, h2, h3 { letter-spacing: -0.035em; color: var(--ink); }
    h1 { font-weight: 720; }
    h2, h3 { font-weight: 650; }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 14px;
        overflow: hidden;
    }
    [data-testid="stFileUploader"] {
        background: #ffffff;
        border: 1px dashed #b9d8d4;
        border-radius: 14px;
        padding: 0.4rem;
    }
    [data-testid="stExpander"] {
        background: rgba(255,255,255,0.82);
        border: 1px solid var(--border);
        border-radius: 12px;
    }
    .hero {
        position: relative;
        overflow: hidden;
        background: linear-gradient(115deg, #e8f6f3 0%, #f1effb 100%);
        border: 1px solid #e1ecea;
        border-radius: 24px;
        padding: clamp(1.25rem, 3vw, 2.1rem) clamp(1.4rem, 3.5vw, 2.6rem);
        margin: 0 0 1.2rem;
    }
    .hero::after {
        content: "";
        position: absolute;
        width: 240px;
        height: 240px;
        right: -80px;
        top: -110px;
        border-radius: 50%;
        background: rgba(255,255,255,0.42);
    }
    .hero-eyebrow {
        display: inline-block;
        color: #27796f;
        background: rgba(255,255,255,0.72);
        border: 1px solid rgba(39,121,111,0.12);
        border-radius: 999px;
        padding: 0.35rem 0.7rem;
        font-size: 0.78rem;
        font-weight: 650;
        letter-spacing: 0.02em;
        margin-bottom: 0.9rem;
    }
    .hero-title {
        max-width: 760px;
        color: #203b43;
        font-size: clamp(2rem, 4.1vw, 3rem);
        line-height: 1.08;
        letter-spacing: -0.055em;
        font-weight: 740;
        margin: 0;
    }
    .hero-copy {
        max-width: 610px;
        color: #526b70;
        font-size: 1.05rem;
        line-height: 1.65;
        margin: 0.7rem 0 0;
    }
    .section-kicker {
        color: #71858a;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }
    :focus-visible {
        outline: 3px solid #796bc3 !important;
        outline-offset: 2px !important;
    }
    @media (max-width: 900px) {
        [data-testid="stMainBlockContainer"] {
            padding: 0.35rem 1.2rem 2.5rem !important;
        }
        .st-key-topbar [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap;
            gap: 0.35rem;
        }
        .st-key-topbar {
            padding-top: 0.2rem;
            margin-bottom: 0.35rem;
        }
        .brand-mark { text-align: center; }
        [data-testid="stRadio"] [role="radiogroup"] {
            flex-wrap: wrap;
            justify-content: flex-start;
            gap: 0.2rem;
        }
        [data-testid="stRadio"] [role="radiogroup"] label {
            min-height: 2.35rem;
            padding: 0.45rem 0.6rem;
            font-size: 0.82rem;
        }
    }
    @media (max-width: 600px) {
        [data-testid="stMainBlockContainer"] {
            padding: 0.35rem 0.85rem 2rem !important;
        }
        [data-testid="stMetric"] { padding: 0.85rem; border-radius: 12px; }
        .hero { border-radius: 18px; }
        .hero-copy { font-size: 0.95rem; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { scroll-behavior: auto !important; transition: none !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def current_weights():
    return {
        "sk": float(S.w_sk),
        "pr": float(S.w_pr),
        "se": float(S.w_se),
        "ex": float(S.w_ex),
        "ed": float(S.w_ed),
    }


def rank_results(frame, weights):
    scored = weighted(frame, weights)
    ranked = scored.sort_values(
        ["Score", "id"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    ranked["Rank"] = range(1, len(ranked) + 1)
    ranked["Label"] = ranked["Name"]
    ranked["matched_required"] = ranked["matched_skills"]
    ranked["missing_required"] = ranked["missing_skills"]
    ranked["matched_preferred"] = ranked["matched_preferred_skills"]
    ranked["missing_preferred"] = ranked["missing_preferred_skills"]
    ranked["tfidf_contribution"] = ranked["Semantic contribution"]
    ranked["required_contribution"] = ranked["Skills contribution"]
    ranked["preferred_contribution"] = ranked["Preferred skills contribution"]
    ranked["experience_contribution"] = ranked["Experience contribution"]
    ranked["education_contribution"] = ranked["Education contribution"]
    ranked["experience_stated"] = ranked["Resume"].str.contains(
        r"\b\d{1,2}\+?\s*(?:years?|yrs?)\b",
        case=False,
        regex=True,
        na=False,
    )
    return scored, ranked


def persist_current_run():
    if S.open is None or S.saved_job_id is None:
        return
    if not persistence_enabled():
        return
    source = S.blindres if S.blind and S.blindres is not None else S.open
    scored, _ = rank_results(source, current_weights())
    update_run(S.saved_job_id, scored)
    S.persistence_error = ""


def sync():
    if S.open is None:
        return
    try:
        persist_current_run()
    except Exception as exc:
        S.persistence_error = str(exc)


def _update_review_status(candidate_id, widget_key):
    S.review_statuses[str(candidate_id)] = S[widget_key]


def navigate(page):
    S.nav = page


def run_screening():
    if not S.jd.strip():
        S.msg = "Add a job description before screening resumes."
        return
    if not S.resumes:
        S.msg = "Select at least one PDF or DOCX resume."
        return

    extracted, reports = process_uploads(S.resumes)
    S.upload_reports = reports
    S.msg = ""
    if not extracted:
        S.msg = "No resumes with sufficient readable text were available to rank."
        return

    S.open = score_all(S.jd, extracted)
    S.blindres = score_all(S.jd, extracted, blind=True)
    S.review_statuses = {}
    S.run_version += 1
    S.saved_job_id = None
    S.filter_skills = []
    S.filter_score = (0, 100)
    S.filter_min_exp = 0
    S.filter_unknown_exp = True
    S.filter_review_status = list(REVIEW_STATUSES)

    source = S.blindres if S.blind else S.open
    scored, _ = rank_results(source, current_weights())
    if not persistence_enabled():
        S.saved_job_id = None
        S.persistence_error = ""
    else:
        try:
            S.saved_job_id = save_run(S.job_title, S.jd, scored)
            S.persistence_error = ""
        except Exception as exc:
            S.saved_job_id = None
            S.persistence_error = (
                "The ranking was created, but its local history could not be saved: "
                f"{exc}"
            )
def results():
    if S.open is None:
        return pd.DataFrame(), pd.DataFrame()
    base = S.blindres if S.blind and S.blindres is not None else S.open
    weighted_results, ranked = rank_results(base, current_weights())
    ranked = ranked.copy()
    ranked["Review status"] = ranked["id"].map(
        lambda candidate_id: S.review_statuses.get(str(candidate_id), "Needs review")
    )
    return weighted_results, ranked


def split_skills(value):
    if not isinstance(value, str) or not value.strip():
        return set()
    return {skill.strip() for skill in value.split(",") if skill.strip()}


def filter_candidates(
    candidates,
    score_range=(0, 100),
    skills=(),
    min_experience=0,
    include_unknown_experience=True,
    review_statuses=REVIEW_STATUSES,
):
    """Return candidates matching all selected filters without changing rank order."""
    if candidates.empty:
        return candidates.copy()

    score_min, score_max = score_range
    mask = candidates["Score"].between(score_min, score_max, inclusive="both")
    required_skills = set(skills)
    if required_skills:
        matched = candidates.apply(
            lambda row: split_skills(row.get("matched_required", ""))
            | split_skills(row.get("matched_preferred", "")),
            axis=1,
        )
        mask &= matched.map(lambda candidate_skills: required_skills.issubset(candidate_skills))

    years = pd.to_numeric(candidates["years"], errors="coerce").fillna(0)
    stated = candidates.get("experience_stated", years > 0).astype(bool)
    experience_matches = (years >= min_experience) & stated
    if include_unknown_experience:
        experience_matches |= ~stated
    mask &= experience_matches

    if review_statuses is not None:
        mask &= candidates["Review status"].isin(review_statuses)
    return candidates.loc[mask].copy()


def skill_filter_options(candidates):
    if candidates.empty:
        return []
    skills = set()
    for column in ("required_skills", "preferred_skills"):
        if column in candidates:
            for value in candidates[column].dropna():
                skills.update(split_skills(value))
    return sorted(skills, key=str.casefold)


def skill_coverage_data(candidates):
    """Summarize observed skill coverage in the currently filtered candidates."""
    rows = []
    if candidates.empty:
        return pd.DataFrame(columns=["Skill", "Type", "Coverage", "Candidates"])
    total = len(candidates)
    for source, skill_type, match_column in (
        ("required_skills", "Required", "matched_required"),
        ("preferred_skills", "Preferred", "matched_preferred"),
    ):
        if source not in candidates:
            continue
        skills = set()
        for value in candidates[source].dropna():
            skills.update(split_skills(value))
        for skill in sorted(skills, key=str.casefold):
            matched = sum(
                skill in split_skills(value)
                for value in candidates[match_column].fillna("")
            )
            rows.append(
                {
                    "Skill": skill,
                    "Type": skill_type,
                    "Coverage": matched / total * 100,
                    "Candidates": matched,
                }
            )
    return pd.DataFrame(rows, columns=["Skill", "Type", "Coverage", "Candidates"])


def render_filters(candidates):
    with st.expander("⌕  Refine candidate list", expanded=False):
        score_range = st.slider(
            "Score range",
            min_value=0,
            max_value=100,
            key="filter_score",
        )
        skills = st.multiselect(
            "Matched skills · all selected",
            options=skill_filter_options(candidates),
            key="filter_skills",
        )
        experience_col, status_col = st.columns(2)
        with experience_col:
            min_experience = st.slider(
                "Minimum stated experience (years)",
                min_value=0,
                max_value=40,
                key="filter_min_exp",
            )
            include_unknown = st.checkbox(
                "Include not stated",
                key="filter_unknown_exp",
            )
        with status_col:
            review_statuses = st.multiselect(
                "Review status",
                options=list(REVIEW_STATUSES),
                key="filter_review_status",
            )
    return filter_candidates(
        candidates,
        score_range=score_range,
        skills=skills,
        min_experience=min_experience,
        include_unknown_experience=include_unknown,
        review_statuses=review_statuses,
    )


def reset_filters():
    S.filter_score = (0, 100)
    S.filter_skills = []
    S.filter_min_exp = 0
    S.filter_unknown_exp = True
    S.filter_review_status = list(REVIEW_STATUSES)


def pool_counts(candidates):
    counts = {}
    for column in ("matched_required", "missing_required", "matched_preferred", "missing_preferred"):
        if column not in candidates:
            continue
        for value in candidates[column].fillna(""):
            for skill in split_skills(value):
                counts[skill] = counts.get(skill, 0) + 1
    return counts


def explanation_text(row):
    return (
        f"Overall score: {row.get('Score', 0):.1f}/100\n"
        f"TF-IDF similarity contribution: {row.get('tfidf_contribution', 0):.1f} points\n"
        f"Required skills contribution: {row.get('required_contribution', 0):.1f} points\n"
        f"Preferred skills contribution: {row.get('preferred_contribution', 0):.1f} points\n"
        f"Experience contribution: {row.get('experience_contribution', 0):.1f} points\n"
        f"Education contribution: {row.get('education_contribution', 0):.1f} points\n\n"
        f"Matched required skills: {row.get('matched_required', '') or 'None detected'}\n"
        f"Missing required skills: {row.get('missing_required', '') or 'None'}\n"
        f"Matched preferred skills: {row.get('matched_preferred', '') or 'None detected'}\n"
        f"Missing preferred skills: {row.get('missing_preferred', '') or 'None'}\n\n"
        "This ranking is a decision-support signal. Review the source resume and assess "
        "candidates consistently; it is not a hiring recommendation."
    )


def candidate_name(row):
    if "Label" in row:
        return str(row["Label"])
    return str(row.get("Name", "Candidate"))


def render_candidate_table(candidates):
    display_columns = [
        ("Rank", "Rank"),
        ("Label", "Candidate"),
        ("Score", "Score"),
        ("Review status", "Review status"),
        ("years", "Stated experience (years)"),
        ("matched_skills", "Matched required skills"),
        ("missing_skills", "Missing required skills"),
        ("matched_preferred_skills", "Matched preferred skills"),
    ]
    available = [(source, label) for source, label in display_columns if source in candidates]
    table = candidates[[source for source, _ in available]].copy()
    table.columns = [label for _, label in available]
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Score": st.column_config.ProgressColumn(
                "Score",
                min_value=0,
                max_value=100,
                format="%.1f",
            ),
            "Stated experience (years)": st.column_config.NumberColumn(
                "Stated experience (years)",
                format="%d",
            ),
        },
    )


def render_comparison(candidates):
    if len(candidates) < 2:
        st.info("At least two candidates must match the current filters to compare them.")
        return
    labels = {row["id"]: candidate_name(row) for _, row in candidates.iterrows()}
    candidate_ids = list(labels)
    selected = st.multiselect(
        "Choose up to four candidates",
        options=candidate_ids,
        default=[],
        max_selections=4,
        format_func=lambda candidate_id: (
            f"{labels[candidate_id]} (rank {int(candidates.loc[candidates['id'] == candidate_id, 'Rank'].iloc[0])})"
        ),
        key=f"compare_candidates_{S.run_version}",
    )
    if not selected:
        st.caption("Select two or more candidates to see a side-by-side comparison.")
        return
    compared = candidates[candidates["id"].isin(selected)].copy()
    columns = [
        ("Label", "Candidate"),
        ("Score", "Score"),
        ("Review status", "Review status"),
        ("Semantic contribution", "TF-IDF points"),
        ("Skills contribution", "Required-skill points"),
        ("Preferred skills contribution", "Preferred-skill points"),
        ("Experience contribution", "Experience points"),
        ("Education contribution", "Education points"),
        ("matched_skills", "Matched required skills"),
        ("missing_skills", "Missing required skills"),
        ("matched_preferred_skills", "Matched preferred skills"),
        ("missing_preferred_skills", "Missing preferred skills"),
        ("years", "Stated experience (years)"),
    ]
    available = [(source, label) for source, label in columns if source in compared]
    table = compared[[source for source, _ in available]].copy()
    table.columns = [label for _, label in available]
    st.dataframe(table, hide_index=True, width="stretch")


def render_review_control(row):
    candidate_id = row["id"]
    widget_key = f"review_status_{S.run_version}_{candidate_id}"
    default_status = S.review_statuses.get(str(candidate_id), "Needs review")
    S.setdefault(widget_key, default_status)
    st.selectbox(
        "Manual review status",
        options=REVIEW_STATUSES,
        key=widget_key,
        on_change=_update_review_status,
        args=(candidate_id, widget_key),
        help="A recruiter-managed note stored only in this Streamlit session.",
    )


def render_candidate_detail(candidates):
    if candidates.empty:
        return
    labels = {row["id"]: candidate_name(row) for _, row in candidates.iterrows()}
    selected_id = st.selectbox(
        "Candidate explanation",
        options=list(labels),
        format_func=lambda candidate_id: (
            f"{labels[candidate_id]} (rank "
            f"{int(candidates.loc[candidates['id'] == candidate_id, 'Rank'].iloc[0])})"
        ),
        key=f"candidate_detail_{S.run_version}",
    )
    row = candidates.loc[candidates["id"] == selected_id].iloc[0]
    st.text(candidate_name(row))
    render_review_control(row)
    st.text(explanation_text(row))


def render_ranked_candidates(candidates, total_count):
    st.markdown('<div class="section-kicker">Step 3 · Review the evidence</div>', unsafe_allow_html=True)
    st.title("Ranked candidates")
    st.caption("Compare transparent match signals. Scores support review; they do not make hiring decisions.")
    with st.expander("Adjust scoring weights", expanded=False):
        render_scoring_controls()
    if candidates.empty:
        st.warning("No candidates match the current filters.")
        st.button("Reset candidate filters", on_click=reset_filters)
        return

    top_score = float(candidates["Score"].max())
    mean_score = float(candidates["Score"].mean())
    reviewed = int(candidates["Review status"].eq("Reviewed").sum())
    first, second, third, fourth = st.columns(4)
    first.metric("Candidates shown", f"{len(candidates)} / {total_count}")
    second.metric("Top score", f"{top_score:.1f}")
    third.metric("Mean score", f"{mean_score:.1f}")
    fourth.metric("Marked reviewed", reviewed)

    st.subheader("Candidate ranking")
    render_candidate_table(candidates)
    export = export_results(candidates, blind=bool(S.blind))
    st.download_button(
        "Download filtered rankings (CSV)",
        data=export.to_csv(index=False).encode("utf-8"),
        file_name="candidate_rankings.csv",
        mime="text/csv",
        help="Blind mode removes names and contact details from the export.",
    )

    compare_tab, explanation_tab = st.tabs(["Compare candidates", "Score explanation"])
    with compare_tab:
        render_comparison(candidates)
    with explanation_tab:
        render_candidate_detail(candidates)


def render_analytics(candidates, total_count):
    st.markdown('<div class="section-kicker">Explore the screening</div>', unsafe_allow_html=True)
    st.title("Candidate analytics")
    st.caption("Explore the filtered candidate pool and the score components behind the ranking.")
    with st.expander("Adjust scoring weights", expanded=False):
        render_scoring_controls()
    if candidates.empty:
        st.info("No candidates match the current filters, so there is nothing to visualize.")
        return
    st.caption(f"Showing {len(candidates)} of {total_count} ranked candidates.")
    score_chart, review_chart = st.columns(2)
    with score_chart:
        histogram = px.histogram(
            candidates,
            x="Score",
            nbins=10,
            title="Score distribution",
            labels={"Score": "Decision-support score"},
            color_discrete_sequence=["#178a82"],
        )
        histogram.update_layout(
            yaxis_title="Candidates",
            plot_bgcolor="rgba(255,255,255,0)",
            paper_bgcolor="rgba(255,255,255,0)",
            font_color="#52666c",
            margin=dict(l=12, r=12, t=55, b=12),
        )
        st.plotly_chart(histogram, width="stretch")
    with review_chart:
        review_counts = (
            candidates["Review status"]
            .value_counts()
            .rename_axis("Review status")
            .reset_index(name="Candidates")
        )
        review_chart_fig = px.bar(
            review_counts,
            x="Review status",
            y="Candidates",
            title="Manual review status",
            color="Review status",
            color_discrete_sequence=["#178a82", "#8175c5", "#d9a64a"],
        )
        review_chart_fig.update_layout(
            plot_bgcolor="rgba(255,255,255,0)",
            paper_bgcolor="rgba(255,255,255,0)",
            font_color="#52666c",
            margin=dict(l=12, r=12, t=55, b=12),
        )
        st.plotly_chart(review_chart_fig, width="stretch")

    skill_data = skill_coverage_data(candidates)
    if not skill_data.empty:
        st.subheader("Required and preferred skill coverage")
        skill_chart = px.bar(
            skill_data,
            x="Skill",
            y="Coverage",
            color="Type",
            barmode="group",
            title="Share of filtered candidates matching each job skill",
            labels={"Coverage": "Candidates matched (%)"},
            color_discrete_sequence=["#178a82", "#9388ce"],
        )
        skill_chart.update_yaxes(range=[0, 100], ticksuffix="%")
        skill_chart.update_layout(
            plot_bgcolor="rgba(255,255,255,0)",
            paper_bgcolor="rgba(255,255,255,0)",
            font_color="#52666c",
            margin=dict(l=12, r=12, t=55, b=12),
        )
        st.plotly_chart(skill_chart, width="stretch")
        with st.expander("View skill coverage data"):
            st.dataframe(skill_data, hide_index=True, width="stretch")
    else:
        st.info("No required or preferred skills were identified for this job description.")

    component_columns = [
        ("Semantic contribution", "TF-IDF similarity"),
        ("Skills contribution", "Required skills"),
        ("Preferred skills contribution", "Preferred skills"),
        ("Experience contribution", "Experience"),
        ("Education contribution", "Education"),
    ]
    available = [(key, label) for key, label in component_columns if key in candidates]
    component_data = pd.DataFrame(
        [
            {"Component": label, "Mean contribution (points)": candidates[key].mean()}
            for key, label in available
        ]
    )
    if not component_data.empty:
        st.subheader("Average score contributions")
        component_chart = px.bar(
            component_data,
            x="Component",
            y="Mean contribution (points)",
            title="Mean contribution by scoring component",
            labels={"Mean contribution (points)": "Points"},
            color="Component",
            color_discrete_sequence=["#178a82", "#8175c5", "#67b4a9", "#b2a7e4", "#d9a64a"],
        )
        component_chart.update_layout(
            plot_bgcolor="rgba(255,255,255,0)",
            paper_bgcolor="rgba(255,255,255,0)",
            font_color="#52666c",
            margin=dict(l=12, r=12, t=55, b=12),
        )
        st.plotly_chart(component_chart, width="stretch")
        with st.expander("View component averages"):
            st.dataframe(component_data, hide_index=True, width="stretch")

    st.caption(
        "Skill coverage counts detected text matches, not demonstrated proficiency. "
        "Experience and education contribute only when the job description specifies "
        "those requirements."
    )


def render_dashboard():
    st.markdown(
        """
        <section class="hero" aria-label="Hiring AI introduction">
          <div class="hero-eyebrow">CANDIDATE INTELLIGENCE · HUMAN-LED</div>
          <h1 class="hero-title">A clearer way to find the right fit.</h1>
          <p class="hero-copy">Bring job requirements and resumes together. Explore transparent matching signals, compare candidates, and keep every decision in human hands.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    current_count = len(S.open) if S.open is not None else 0
    history_rows = pd.DataFrame()
    history_error = None
    try:
        history_rows = (
            history(blind=bool(S.blind)) if persistence_enabled() else pd.DataFrame()
        )
        if S.blind and not history_rows.empty:
            history_rows["job"] = "Hidden in blind mode"
    except Exception as exc:
        history_error = str(exc)

    first, second, third = st.columns(3)
    first.metric("Candidates in current screening", current_count)
    second.metric("Saved candidate records", len(history_rows))
    third.metric("Blind screening", "On" if S.blind else "Off")

    st.markdown('<div class="section-kicker">Your workspace</div>', unsafe_allow_html=True)
    st.subheader("Start with a role")
    st.write("Add the role, bring in resumes, and review the evidence.")
    start_col, upload_col, explore_col = st.columns(3)
    with start_col:
        st.button(
            "✦  Create job description",
            key="start_job_description",
            width="stretch",
            on_click=navigate,
            args=("Job Description",),
        )
    with upload_col:
        st.button(
            "↑  Upload resumes",
            key="start_upload_resumes",
            width="stretch",
            on_click=navigate,
            args=("Upload Resumes",),
        )
    with explore_col:
        st.button(
            "◎  View candidate rankings",
            key="start_rankings",
            width="stretch",
            on_click=navigate,
            args=("Ranked Candidates",),
        )
    with st.expander("Privacy and data handling", expanded=False):
        if persistence_enabled():
            st.caption(
                "Resume files are processed locally. Screening history, which may "
                "contain candidate details and job descriptions, is saved to the "
                "local SQLite database. Uploaded resume text remains in the current "
                "session. Blind mode reduces direct identifiers but does not "
                "guarantee anonymization."
            )
        else:
            st.caption(
                "Persistence is disabled. Uploaded resumes and screening results "
                "remain in the current app session only and are not saved to SQLite. "
                "They are lost when the session ends. Blind mode reduces direct "
                "identifiers but does not guarantee anonymization."
            )
    with st.expander("Previous screenings", expanded=False):
        if history_error:
            st.error(f"Could not load local screening history: {history_error}")
        elif not persistence_enabled():
            st.info(
                "History is disabled for this deployment. Results last only for "
                "the current app session."
            )
        elif history_rows.empty:
            st.info("No saved screening history is available.")
        else:
            visible_columns = [
                column
                for column in ("job", "screened_on", "candidate", "score", "status")
                if column in history_rows
            ]
            st.dataframe(
                history_rows[visible_columns],
                hide_index=True,
                width="stretch",
            )


def render_job_description():
    st.markdown('<div class="section-kicker">Step 1 · Define the role</div>', unsafe_allow_html=True)
    st.title("Job description")
    st.caption("Add the role requirements used to compare resumes.")
    S.job_title = st.text_input("Job title", value=S.job_title, max_chars=160)
    uploaded_job = st.file_uploader(
        "Optional job description file",
        type=["txt", "pdf", "docx"],
        help="Load a UTF-8 text, PDF, or DOCX job description.",
        key="job_description_file",
    )
    if uploaded_job is not None:
        try:
            if uploaded_job.name.casefold().endswith(".txt"):
                content = uploaded_job.getvalue().decode("utf-8-sig")
            else:
                content = read_resume(uploaded_job)
            if not content.strip():
                st.error("The selected job description file is empty.")
            elif S.jdfile != uploaded_job.name:
                S.jd = content
                S.jdfile = uploaded_job.name
                st.success("Job description loaded from the selected file.")
        except UnicodeDecodeError:
            st.error("The selected file is not valid UTF-8 text.")
        except ResumeExtractionError as error:
            st.error(f"Could not read the job description file: {error}")
    S.jd = st.text_area(
        "Job description",
        value=S.jd,
        height=300,
        placeholder="Paste the role summary, required skills, preferred skills, and stated experience or education requirements.",
        help="Only requirements stated here contribute to skill, experience, or education matching.",
    )
    if S.jd.strip():
        st.caption(f"Description length: {len(S.jd.split())} words.")
    else:
        st.info("Add a job description to continue.")


def render_upload_resumes():
    st.markdown('<div class="section-kicker">CANDIDATE INTAKE</div>', unsafe_allow_html=True)
    st.title("Upload resumes")
    st.caption("Drop resumes below to validate and extract their text locally.")
    st.caption("Only upload resumes you’re authorized to process.")
    if not S.jd.strip():
        st.info("Add a job description before screening candidates.")
        st.button(
            "Add job description",
            key="upload_add_job",
            icon=":material/work_outline:",
            on_click=navigate,
            args=("Job Description",),
        )

    files = st.file_uploader(
        "Drop PDF or DOCX resumes here",
        type=["pdf", "docx", "zip"],
        accept_multiple_files=True,
        help="PDF and DOCX are supported individually or inside one ZIP archive.",
        key="resume_files",
    )
    if files:
        S.resumes = files
        total_bytes = sum(file.size for file in files)
        summary_col, size_col = st.columns(2)
        summary_col.metric("Files ready", len(files))
        size_col.metric("Selected size", f"{total_bytes / (1024 * 1024):.1f} MB")
        st.caption(
            "We check file type, archive safety, readable text, and duplicate content "
            "when you start processing."
        )
    else:
        S.resumes = []
        st.caption("PDF and DOCX · 20 MB per file · ZIP archives are checked for safety.")

    if st.button(
        "Validate and process resumes",
        key="process_resumes",
        type="primary",
        icon=":material/auto_awesome:",
        width="stretch",
        disabled=not files or not S.jd.strip(),
    ):
        S.msg = ""
        with st.status(
            "Checking files and extracting resume text…",
            expanded=True,
        ) as progress:
            run_screening()
            accepted = sum(
                report.get("status") == "success"
                for report in S.upload_reports
            )
            skipped = sum(
                report.get("status") == "skipped"
                for report in S.upload_reports
            )
            failed = sum(
                report.get("status") == "failure"
                for report in S.upload_reports
            )
            if S.open is not None:
                progress.update(
                    label=f"Ready to review · {len(S.open)} resume(s) processed",
                    state="complete",
                    expanded=False,
                )
            else:
                progress.update(
                    label="No resumes were ready to rank",
                    state="error",
                    expanded=True,
                )

        report_statuses = [
            str(report.get("status", "")).casefold()
            for report in S.upload_reports
        ]
        failed_count = report_statuses.count("failure")
        skipped_count = report_statuses.count("skipped")
        if S.open is not None:
            st.success(
                f"{len(S.open)} resume(s) are ready. "
                f"{skipped_count} duplicate or unsupported item(s) skipped; "
                f"{failed_count} item(s) need attention."
            )
            st.button(
                "Continue to ranked candidates",
                key="continue_rankings",
                icon=":material/arrow_forward:",
                type="primary",
                on_click=navigate,
                args=("Ranked Candidates",),
            )
            if S.persistence_error:
                st.error(S.persistence_error)
        elif S.msg:
            st.warning(S.msg)
            st.caption(
                "Check the file results below. Common causes include a password-protected "
                "PDF, an invalid document, an empty file, or text that could not be extracted."
            )

    if S.upload_reports:
        st.subheader("File assistant")
        reports = pd.DataFrame(S.upload_reports)
        if not reports.empty:
            if S.blind and "name" in reports:
                reports = reports.copy()
                reports["name"] = [
                    f"File {index + 1}" for index in range(len(reports))
                ]
            reports = reports.rename(
                columns={
                    "name": "File",
                    "status": "Status",
                    "message": "What happened",
                }
            )
            st.dataframe(reports, hide_index=True, width="stretch")
            successful = int(
                reports.get("Status", pd.Series(dtype=str))
                .astype(str)
                .str.casefold()
                .eq("success")
                .sum()
            )
            st.caption(
                f"{successful} file-processing entries succeeded · "
                f"{failed_count} failed · {skipped_count} skipped."
            )


def render_scoring_controls():
    st.subheader("Scoring weights")
    st.caption("Adjust component weights. The app normalizes them to sum to 1.")
    columns = st.columns(5)
    for (label, key), column in zip(WEIGHT_KEYS.items(), columns):
        with column:
            st.slider(
                label,
                min_value=0,
                max_value=100,
                step=5,
                key=key,
                on_change=sync,
            )
    st.caption("Weights are applied to this session's current screening and saved score.")


def render_rankings_page(candidates, total_count):
    if S.persistence_error:
        st.error(f"Could not update saved screening history: {S.persistence_error}")
    render_ranked_candidates(candidates, total_count)


def render_analytics_page(candidates, total_count):
    if S.persistence_error:
        st.error(f"Could not update saved screening history: {S.persistence_error}")
    render_analytics(candidates, total_count)


with st.container(key="topbar"):
    brand_col, nav_col, settings_col = st.columns(
        [1.1, 5.5, 1.35], vertical_alignment="center"
    )
    with brand_col:
        st.markdown(
            '<div class="brand-mark">Hiring<span>AI</span></div>',
            unsafe_allow_html=True,
        )
    with nav_col:
        page = st.radio(
            "Main navigation",
            PAGES,
            key="nav",
            horizontal=True,
            label_visibility="collapsed",
        )
    with settings_col:
        st.toggle(
            "Blind screening",
            key="blind",
            help="Hide candidate identity in rankings, history, and exports.",
            on_change=sync,
        )

with st.container():
    current_results = results()[1] if S.open is not None else pd.DataFrame()
    filtered_results = current_results

if page in ("Ranked Candidates", "Analytics") and not current_results.empty:
    filtered_results = render_filters(current_results)

if page == "Dashboard":
    render_dashboard()
elif page == "Job Description":
    render_job_description()
elif page == "Upload Resumes":
    render_upload_resumes()
elif page == "Ranked Candidates":
    if S.open is None:
        st.title("Ranked candidates")
        st.info("Complete a screening to view candidate rankings.")
    else:
        render_rankings_page(filtered_results, len(current_results))
elif page == "Analytics":
    if S.open is None:
        st.title("Candidate analytics")
        st.info("Complete a screening to view analytics.")
    else:
        render_analytics_page(filtered_results, len(current_results))
