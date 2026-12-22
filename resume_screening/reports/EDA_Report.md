# Resume Dataset EDA Report

## Scope and reproducibility

The supplied local `data/Resume.csv` was inspected using Pandas and NumPy.
The analysis reports aggregate statistics only; no resume text, identifiers,
or contact information is reproduced here. The dataset was not modified. The
interactive charts and rerunnable analysis are in
[`notebooks/Resume_EDA.ipynb`](../notebooks/Resume_EDA.ipynb).

The dataset is excluded from the clean distribution because resume text can
contain personal information. Re-run the notebook only with a properly
licensed local copy at `data/Resume.csv`.

## Dataset structure and quality

- **Dimensions:** 2,484 rows and 4 columns: `ID`, `Resume_str`,
  `Resume_html`, and `Category`.
- **Data types:** all four columns were read as strings/integers (`ID` is
  `int64`; the other three are strings).
- **Nulls:** no Pandas null values were present in these columns.
- **Empty text:** one `Resume_str` value was empty or whitespace-only. A
  non-null value therefore does not guarantee usable resume text.
- **Duplicates:** no duplicate full rows and no duplicate IDs were found.
  There were two repeated non-empty `Resume_str` rows across two duplicate
  text groups (each text appeared twice). This is based on stripped raw text,
  not semantic or near-duplicate detection.
- **Categories:** 24 non-null category labels; no missing category values.
- **HTML/text:** `Resume_html` was populated for all rows, but no claim is made
  that HTML and plain-text fields are equivalent or correctly structured.

## Category distribution

Category counts range from **22** (`BPO`) to **120** (`INFORMATION-TECHNOLOGY`
and `BUSINESS-DEVELOPMENT`), approximately a 5.5:1 largest-to-smallest ratio.
The dataset is not uniformly distributed. The category labels describe resume
classes; they do not represent a job description, a candidate-job pair, a
relevance judgment, or a hiring outcome.

## Resume text length

Length is the number of characters in stripped `Resume_str`, including the
single empty record:

| Statistic | Characters |
|---|---:|
| Minimum | 0 |
| 25th percentile | 5,147 |
| Median | 5,874 |
| Mean | 6,282 |
| 75th percentile | 7,215 |
| 90th percentile | 9,019 |
| 95th percentile | 10,780 |
| Maximum | 38,813 |

The distribution is right-skewed, with some substantially longer records.
Length is not a measure of resume quality, experience, or job fit.

## Feature inspection

The notebook loads the bundled TF-IDF vectorizer without fitting or replacing
it, then reports matrix dimensions, sparsity, non-zero terms per resume, and
aggregate frequent terms. Cosine similarity is meaningful only relative to a
specific query/job description; category names are deliberately not used as
queries. Required/preferred skill coverage and individual component summaries
are available when a real job description and candidate resumes are supplied
locally. No candidate-to-job examples were included in the supplied dataset,
so no such component analysis is claimed in this report.

On the supplied corpus, the TF-IDF matrix has **2,484 × 50,000** dimensions
and approximately **0.965%** non-zero entries. Resume documents have a mean of
**482** non-zero terms (median **473**, range **0–1,562**). The vectorizer's IDF
values have a mean of **6.38** (range **1.27–7.43**). These are corpus-level
feature diagnostics, not job-to-resume similarity or ranking-performance
results.

## Limitations

- Resume content can contain personal or sensitive information. Do not publish
  raw rows, IDs, resume excerpts, or notebook outputs that expose them.
- `Resume_str` and `Resume_html` may contain extraction artifacts, inconsistent
  formatting, or duplicate content. The duplicate check is exact after
  trimming whitespace only.
- Category imbalance and category names cannot validate the screener's
  candidate rankings.
- The bundled vectorizer is a serialized artifact whose exact training-data
  provenance is unconfirmed; its vocabulary did not exactly reproduce from the
  supplied corpus and training script.
- This is descriptive EDA, not a population-representative labor-market
  analysis or model-performance evaluation.
