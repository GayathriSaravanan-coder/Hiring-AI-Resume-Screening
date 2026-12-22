"""Ranking metrics for complete, human-annotated candidate-to-job judgments."""

import math

import pandas as pd

RANKING_COLUMNS = {"job_id", "candidate_id", "score"}
ANNOTATION_COLUMNS = {"job_id", "candidate_id", "relevance"}
ALLOWED_RELEVANCE_LEVELS = {0, 1, 2}


def _validate_identifiers(frame, columns, label):
    missing_columns = columns - set(frame.columns)
    if missing_columns:
        raise ValueError(f"{label} is missing columns: {', '.join(sorted(missing_columns))}.")
    if frame[list(columns)].isna().any().any():
        raise ValueError(f"{label} contains missing identifiers or scores.")

    for column in ("job_id", "candidate_id"):
        normalized = frame[column].astype(str).str.strip()
        if normalized.eq("").any():
            raise ValueError(f"{label} contains blank {column} values.")
        frame[column] = normalized


def validate_annotations(annotations):
    """Validate one human relevance judgment per candidate/job pair."""
    if not isinstance(annotations, pd.DataFrame):
        raise TypeError("Annotations must be supplied as a pandas DataFrame.")
    result = annotations.copy()
    _validate_identifiers(result, ANNOTATION_COLUMNS, "Annotations")
    if result.duplicated(["job_id", "candidate_id"]).any():
        raise ValueError("Annotations must have one row per job_id/candidate_id pair.")

    try:
        relevance = pd.to_numeric(result["relevance"], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError("Relevance labels must be integers 0, 1, or 2.") from error
    if not relevance.map(math.isfinite).all():
        raise ValueError("Relevance labels must be finite integers 0, 1, or 2.")
    if not relevance.map(lambda value: float(value).is_integer()).all():
        raise ValueError("Relevance labels must be integers 0, 1, or 2.")
    if not set(relevance.astype(int)).issubset(ALLOWED_RELEVANCE_LEVELS):
        raise ValueError("Relevance labels must be integers 0, 1, or 2.")
    result["relevance"] = relevance.astype(int)
    return result


def _validate_ranking(ranking):
    if not isinstance(ranking, pd.DataFrame):
        raise TypeError("Ranking must be supplied as a pandas DataFrame.")
    result = ranking.copy()
    _validate_identifiers(result, RANKING_COLUMNS, "Ranking")
    if result.duplicated(["job_id", "candidate_id"]).any():
        raise ValueError("Ranking must have one row per job_id/candidate_id pair.")
    try:
        scores = pd.to_numeric(result["score"], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError("Ranking scores must be finite numbers.") from error
    if not scores.map(math.isfinite).all():
        raise ValueError("Ranking scores must be finite numbers.")
    result["score"] = scores
    return result


def _validate_k_values(k_values):
    values = tuple(k_values)
    if not values:
        raise ValueError("Provide at least one positive K value.")
    if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0
           for value in values):
        raise ValueError("K values must be positive integers.")
    if len(set(values)) != len(values):
        raise ValueError("K values must not contain duplicates.")
    return values


def evaluate_ranking(ranking, annotations, k_values=(5, 10)):
    """Calculate per-job Precision@K, Recall@K, and graded NDCG@K.

    Every ranked candidate must have one human relevance label, and the set of
    ranked and annotated job IDs must match. Ties are broken by candidate_id.
    """
    ranked = _validate_ranking(ranking)
    judged = validate_annotations(annotations)
    ks = _validate_k_values(k_values)
    if ranked.empty or judged.empty:
        raise ValueError("Ranking and human relevance annotations must not be empty.")
    ranking_jobs = set(ranked["job_id"])
    annotation_jobs = set(judged["job_id"])
    if ranking_jobs != annotation_jobs:
        raise ValueError("Ranking and annotations must cover the same job IDs.")

    output = []
    for job_id in sorted(ranking_jobs):
        job_ranking = ranked[ranked["job_id"] == job_id].sort_values(
            ["score", "candidate_id"], ascending=[False, True], kind="stable"
        )
        job_judgments = judged[judged["job_id"] == job_id]
        ranking_candidates = set(job_ranking["candidate_id"])
        judged_candidates = set(job_judgments["candidate_id"])
        if ranking_candidates != judged_candidates:
            missing = ranking_candidates - judged_candidates
            extra = judged_candidates - ranking_candidates
            raise ValueError(
                f"Job {job_id!r} annotations do not exactly cover ranked candidates "
                f"(unjudged={len(missing)}, unranked={len(extra)})."
            )

        relevance_by_candidate = job_judgments.set_index("candidate_id")["relevance"]
        total_relevant = int((relevance_by_candidate > 0).sum())
        if total_relevant == 0:
            raise ValueError(
                f"Job {job_id!r} has no relevant candidates; Recall and NDCG are undefined."
            )
        ranked_ids = job_ranking["candidate_id"].tolist()

        metrics = {"job_id": job_id, "candidate_count": len(ranked_ids)}
        for k in ks:
            effective_k = min(k, len(ranked_ids))
            top_ids = ranked_ids[:effective_k]
            top_relevance = [int(relevance_by_candidate[candidate_id]) for candidate_id in top_ids]
            relevant_retrieved = sum(value > 0 for value in top_relevance)
            precision = relevant_retrieved / effective_k if effective_k else 0.0
            recall = relevant_retrieved / total_relevant

            dcg = sum(
                (2 ** value - 1) / math.log2(rank + 1)
                for rank, value in enumerate(top_relevance, start=1)
            )
            ideal = sorted(
                (int(value) for value in relevance_by_candidate),
                reverse=True,
            )[:effective_k]
            idcg = sum(
                (2 ** value - 1) / math.log2(rank + 1)
                for rank, value in enumerate(ideal, start=1)
            )
            metrics[f"Precision@{k}"] = precision
            metrics[f"Recall@{k}"] = recall
            metrics[f"NDCG@{k}"] = dcg / idcg if idcg else 0.0
        output.append(metrics)

    return pd.DataFrame(output)


def compare_rankings(rankings, annotations, k_values=(5, 10)):
    """Compare named scoring configurations over the same judged job set."""
    if not rankings:
        raise ValueError("Provide at least one named ranking configuration.")
    judged = validate_annotations(annotations)
    summary = []
    expected_jobs = set(judged["job_id"])
    for configuration, ranking in rankings.items():
        per_job = evaluate_ranking(ranking, judged, k_values)
        if set(per_job["job_id"]) != expected_jobs:
            raise ValueError(
                f"Configuration {configuration!r} does not cover every annotated job."
            )
        row = {
            "configuration": configuration,
            "evaluated_jobs": len(per_job),
        }
        for column in per_job.columns:
            if column != "job_id":
                row[f"mean_{column}"] = per_job[column].mean()
        summary.append(row)
    return pd.DataFrame(summary)
