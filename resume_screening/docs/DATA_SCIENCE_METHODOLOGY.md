# Data Science Methodology and Limitations

## EDA

Run `notebooks/Resume_EDA.ipynb` from the project root (or its `notebooks/`
directory) with the pinned Python dependencies and a properly licensed local
`data/Resume.csv`. The supplied corpus is intentionally not in the clean
distribution because resume content may identify people. The notebook only
displays aggregate dataset metadata and TF-IDF diagnostics by default; it does
not modify the CSV or model artifact. See `reports/EDA_Report.md` for the
observations measured on the supplied local copy.

The corpus has broad resume-category labels, not paired job descriptions,
hiring outcomes, or human relevance labels. Category distribution or
resume-to-category similarity must not be presented as candidate-ranking
performance.

## Feature engineering

`src/screening.py` normalizes supported skill aliases to a fixed canonical
taxonomy, separates required and preferred skills using nearby wording cues,
and computes coverage within each group. Its text feature is TF-IDF cosine
similarity against the bundled vectorizer. Experience and education components
are active only when the job description explicitly yields a corresponding
requirement. Active weights are normalized, and each component's score,
effective weight, and contribution are visible in candidate details and
ranked-list exports.

These are deterministic heuristics. The skill vocabulary is finite;
requirement cues, years-of-experience phrases, education phrases, and
de-identification rules can miss context or misinterpret text. Text similarity
is lexical rather than semantic. A missing extracted qualification is not
proof that the candidate lacks it.

## Ranking evaluation

Use `reports/relevance_annotations_template.csv` and the protocol in
`reports/Model_Evaluation_Report.md` to create complete human judgments for
each evaluated job and candidate. Evaluation code in `src/evaluation.py`
requires one valid label per ranked candidate/job pair and reports
Precision@K, Recall@K, and NDCG@K only from those labels. It does not accept
the corpus `Category` field as a substitute.

Keep evaluation data private and IDs pseudonymous. Prefer independent review,
blind annotation, and adjudication; freeze ranking configurations before
evaluating. Human labels are rubric-dependent, and ranking metrics do not
establish fairness, legal compliance, or hiring quality.

No human candidate-to-job relevance annotations were supplied with this
project, so no ranking-quality or fairness metrics are currently available.
