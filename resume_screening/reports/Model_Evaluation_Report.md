# Ranking Model Evaluation Report

## Evaluation status

**No candidate-ranking performance metrics are reported.** The supplied
`data/Resume.csv` contains resume text and a `Category` field, but no job
descriptions, candidate-to-job pairs, or independent relevance labels. These
category labels are not relevance judgments and were not used to calculate
Precision@K, Recall@K, NDCG@K, accuracy, fairness, or other ranking metrics.

The supplied SQLite screening history contains system-generated screening
scores/statuses, not independent human judgments. Comparing the system to its
own scores would be circular and is not evaluation ground truth.

## Implemented evaluation procedure

`src/evaluation.py` implements:

- **Precision@K:** relevant candidates among the top `min(K, pool size)`,
  divided by that effective K.
- **Recall@K:** relevant candidates retrieved in that top set, divided by all
  judged-relevant candidates for the job.
- **NDCG@K:** discounted ranking gain using graded gain `2^relevance - 1`,
  normalized against the ideal ordering.

Metrics are calculated per job, then the notebook reports macro-averages over
the same evaluated jobs. Score ties are broken deterministically by
pseudonymous candidate ID. Evaluation rejects missing or duplicate judgments,
incomplete candidate coverage, invalid labels, and jobs with no relevant
candidates. It does not silently treat an unreviewed candidate as irrelevant.

## Human annotation format

The blank template is
[`relevance_annotations_template.csv`](relevance_annotations_template.csv).
Required columns:

| Column | Meaning |
|---|---|
| `job_id` | Stable ID for a specific job-description version |
| `candidate_id` | Stable pseudonymous ID for one resume |
| `relevance` | Human relevance label: `0`, `1`, or `2` |
| `reviewer_id` | Optional reviewer code |
| `notes` | Optional short, job-related rationale; do not enter sensitive data |

Suggested rubric: `0` = no clear evidence of meeting core requirements; `1` =
some relevant evidence requiring review; `2` = strong documented evidence
against the core requirements. Label every candidate in the evaluated pool,
including non-relevant candidates. Use job-related evidence only. Independent
review and adjudication are recommended; retain the final label and document
reviewer agreement and adjudication rules. The labels remain human judgments,
not objective truth.

Use the evaluation notebook after preparing:

1. A completed annotation CSV with complete coverage for each job.
2. The corresponding real job descriptions and candidate resume texts, held
   locally, with stable IDs matching the CSV.
3. Fixed ranking configurations selected before examining the evaluation
   labels.

`notebooks/Ranking_Evaluation.ipynb` compares the default weights with fixed
required-skill-emphasis and text-emphasis configurations on the same judged
candidate pools. These are comparison settings, not recommended weights.
Changing them after seeing the results is exploratory tuning, not an
independent test.

## Limitations and safeguards

- The existing resume categories are not candidate-job relevance labels.
- Automatically produced scores and status values are not ground truth.
- There are no valid relevance annotations in the supplied project; metric
  functions and notebook execution do not generate or assume any.
- Ranking results depend on the human rubric, annotation consistency, job
  wording, candidate pool, skill taxonomy, TF-IDF vocabulary, and configured
  weights.
- Precision/Recall/NDCG do not establish fairness, legal compliance, causal
  impact, or hiring quality. A small or biased annotation sample cannot support
  broad conclusions.
- Freeze configurations and keep a held-out evaluation set if weights are
  tuned. Report per-job results, evaluated pool sizes, annotation procedure,
  selected K values, and uncertainty.
- Keep candidate identities and resume text out of public notebooks,
  annotations, reports, and source control.

Until a complete, independently reviewed relevance set is available, this
project has **no measured ranking-quality results**.
