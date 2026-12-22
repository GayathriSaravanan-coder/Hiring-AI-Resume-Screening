# Hiring AI — Resume Screening and Candidate Ranking

Hiring AI is a local-first Streamlit application that compares a job description
with uploaded PDF or DOCX resumes. It provides a transparent, rule-based
candidate ranking to support recruiter review; it is not an automated hiring
decision system.

## Features

- Upload a job description as PDF/DOCX/TXT or paste its text.
- Upload individual PDF/DOCX resumes or a ZIP archive of resumes.
- Receive per-file extraction results; empty, unreadable, short, and duplicate
  resumes are excluded from ranking.
- View ranked candidates, extracted skills, missing skills, score components,
  score distribution, skill analytics, and CSV export.
- Filter candidates by score range, matched skills, stated experience, and
  recruiter review status; compare up to four candidates side by side.
- Mark candidates as Needs review, Reviewed, or Follow-up during the current
  session. These review notes are not persisted to screening history.
- Separate required from preferred job skills, with common skill aliases
  normalized to canonical names.
- Adjust the relative weights of required skills, preferred skills, TF-IDF text
  similarity, explicitly requested experience, and explicitly requested
  education.
- Compare rankings with the optional blind-mode text cleaning.
- View previous screenings in the local SQLite database.
- Use responsive sidebar navigation, keyboard-accessible native controls, and
  interactive Plotly charts.

## Scoring methodology

The app produces a **0–100 alignment score**, not a probability, validated
measure of candidate quality, or hiring recommendation. Every candidate is
labelled for manual review; the app no longer treats fixed score cutoffs as a
shortlist decision.

Each score component is independently visible with its applied weight and
weighted contribution:

- **Required skills:** matched canonical skills divided by detected required
  skills.
- **Preferred skills:** matched canonical preferred skills divided by detected
  preferred skills. Preferred skills have their own configurable weight and do
  not count as required skills.
- **TF-IDF text similarity:** cosine similarity between the job description
  and resume, multiplied by 100. This is lexical similarity, not semantic
  understanding.
- **Experience:** candidate years divided by explicitly requested minimum
  years, capped at 100. This component is inactive if no explicit experience
  requirement is detected.
- **Education:** candidate education level divided by an explicitly mentioned
  minimum level, capped at 100. This component is inactive if the job
  description does not mention an education level.

The default user-configured weight values are 25/10/30/25/20 for required
skills, preferred skills, text similarity, experience, and education. Values
are normalized to sum to 100% over only the components that apply to the job;
unspecified experience/education and absent skill categories receive no weight.
If all configured weights for applicable components are zero, those active
components receive equal weights. The displayed score is the sum of the
displayed weighted contributions, rounded to one decimal place. Saving a
screening and changing its weights or blind-mode setting updates the saved
score to match the currently displayed results.

Skill extraction uses a small explicit taxonomy and aliases (for example,
`sklearn`/`scikit-learn` → `scikit learn`, `postgres` → `postgresql`). Job
skills are classified as preferred when nearby wording includes cues such as
“preferred,” “nice to have,” or “bonus”; skills without those cues are treated
as required. This is a deterministic text heuristic, not a full language
understanding system. Edit job wording carefully and review detected skills.

Experience and education scores use simple phrase extraction and degree-level
rules. Missing evidence in a resume receives zero for an explicitly requested
component; this means “not found in extracted text,” not proof that the
candidate lacks the qualification. TF-IDF vocabulary, the skill taxonomy,
alias list, extraction rules, and user-selected weights can all affect results.
The project has no labeled candidate-to-job relevance dataset, so no ranking
quality metrics or fairness claims are asserted. Scores should support human
review and must not be used as the sole basis for a hiring decision.

Blind mode removes common identity clues from scoring text and uses anonymous
candidate labels in candidate tables, comparisons, file-processing feedback,
and CSV exports. Analytics charts do not display candidate names. It also
stores pseudonymous candidate names and extracted summary fields (experience
and education; contact fields are not found after de-identification) in
screening history while enabled. The dashboard hides job titles in blind mode.
This is not guaranteed anonymization:
indirect identifiers, names that are not in the filename, and other identifying
details may remain. Review the source resume separately and do not treat blind
mode as proof that a process is bias-free.

## Data science notebooks and ranking evaluation

Open either notebook in Jupyter or a compatible editor after installing the
project requirements. To start Jupyter if it is installed in your environment:

```bash
jupyter notebook notebooks/Resume_EDA.ipynb
```

- `notebooks/Resume_EDA.ipynb` inspects the supplied resume corpus, distributions,
  missing content, duplicates, and the bundled TF-IDF feature matrix. The
  resume corpus is not included in the clean package; provide a properly
  licensed local `data/Resume.csv` to run it.
- `reports/EDA_Report.md` contains aggregate observations from the supplied
  local dataset. No resume text or candidate IDs are reproduced.
- `notebooks/Ranking_Evaluation.ipynb` defines a human-annotation workflow and
  compares fixed scoring configurations only when complete candidate-to-job
  relevance labels are available.
- `src/evaluation.py` implements Precision@K, Recall@K, and NDCG@K with
  validation for complete human relevance judgments. Resume category labels
  and the app's own scores are not valid ground truth.
- `reports/Model_Evaluation_Report.md` documents the current absence of valid
  relevance labels; no ranking performance metrics are claimed.
- `reports/relevance_annotations_template.csv` and
  `docs/DATA_SCIENCE_METHODOLOGY.md` provide the annotation format and
  methodology limitations.

Uploads are limited to 20 MB per file and 200 resumes per screening. ZIP
archives are checked for corruption, encryption, unsafe paths, symlinks, nested
archives, excessive entry counts, and decompression limits (100 MB total and
20 MB per member). At least 50 extracted characters are required for a resume
to be ranked. Scanned/image-only PDFs are not OCR-processed and are reported
when no usable text can be extracted.

## Tech stack

- Python 3.12
- Streamlit for the dashboard
- Pandas for screening results and SQLite history
- Scikit-learn TF-IDF vectorization and cosine similarity
- Plotly for interactive charts
- pdfplumber and pypdfium2 for PDF text extraction
- python-docx for DOCX text extraction
- SQLite for local screening history

Direct Python dependencies are pinned in `requirements.txt`. The saved
`models/tfidf.pkl` was serialized with scikit-learn 1.10.0; keep that version
when loading this artifact. Pickle/joblib files are Python-version and
library-version sensitive and should only be loaded from a trusted source.

## Installation

Use Python 3.12. From the project root:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run locally

From the project root:

```bash
streamlit run app.py
```

Streamlit prints the local URL (usually `http://localhost:8501`). Run the
automated tests with:

```bash
python -m unittest discover -s tests -v
```

The SQLite database is created in the project directory when screening history
is first accessed or saved. It can contain candidate names, contact details,
and job descriptions. Keep it private: `screening.db` is excluded by
`.gitignore` and should not be committed or uploaded to a public repository.
The supplied resume corpus can also contain identifying text; `data/Resume.csv`
is excluded by `.gitignore` and is not required to run the app with the supplied
vectorizer.
Streamlit Community Cloud's local filesystem is ephemeral; this app does not
provide durable cloud history.

## Regenerate the TF-IDF artifact

The vectorizer is fitted on `data/Resume.csv` (the `Resume_str` column), after
duplicate resume text is removed. Training fits a TF-IDF vocabulary; it does
not train or evaluate a ranking model.

The training CSV is intentionally excluded from the downloadable package
because it contains resume text. To retrain, use a properly licensed dataset,
place it at `data/Resume.csv` locally, and keep it out of public source control.

With the pinned environment installed, run this command from any working
directory:

```bash
python train_model.py
```

The script writes the generated vectorizer to `models/tfidf.pkl`, replacing
that artifact. Keep the source dataset, preprocessing code, vectorizer
settings, and scikit-learn version together for reproducible training. The
current vectorizer settings are in `train_model.py`. The supplied artifact is
already included, so regeneration is optional. To write to another location
without replacing the supplied artifact, pass `--output /path/to/tfidf.pkl`.

The supplied model loads with the pinned scikit-learn version and has a
50,000-term vocabulary. A regeneration check using the supplied CSV and script
produced the same vocabulary size and vectorizer settings, but not the same
vocabulary terms as the bundled artifact. Its exact training-data provenance
therefore cannot be confirmed from the files provided. Preserve the bundled
model if you need to retain the current scoring behavior; use `--output` when
testing regeneration.

## Deploy to Streamlit Community Cloud

1. Push the project source to a GitHub repository. Do not include
   `screening.db`, `data/Resume.csv`, `.venv/`, or Python cache files;
   `.gitignore` excludes them.
2. In Streamlit Community Cloud, create an app from that repository and select
   the branch and `app.py` as the entry point.
3. Select Python 3.12 in the app's advanced settings.
4. Deploy. Community Cloud installs the pinned packages from `requirements.txt`.

For a public or multi-user deployment, add this Streamlit secret to disable
SQLite persistence and history completely:

```toml
HIRING_AI_DISABLE_PERSISTENCE = "true"
```

With persistence disabled, rankings still work in session memory, but they are
not written to or read from SQLite. This setting is the safest baseline for
Streamlit Community Cloud, because the project has no authentication or
per-user database authorization. CSV exports should be reviewed for formula
prefixes and downloaded sensitive data should be stored securely.

The app and its local SQLite history are not designed for durable multi-user
storage or authenticated access control. Do not upload real candidate data to a
public repository or use this prototype as the sole basis for hiring decisions.
