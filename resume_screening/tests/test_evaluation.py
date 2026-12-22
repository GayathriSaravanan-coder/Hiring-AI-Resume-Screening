import math
import unittest

import pandas as pd

from src.evaluation import compare_rankings, evaluate_ranking, validate_annotations


class RankingEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.ranking = pd.DataFrame({
            "job_id": ["job-1"] * 4,
            "candidate_id": ["a", "b", "c", "d"],
            "score": [4.0, 3.0, 2.0, 1.0],
        })
        self.annotations = pd.DataFrame({
            "job_id": ["job-1"] * 4,
            "candidate_id": ["a", "b", "c", "d"],
            "relevance": [2, 0, 1, 0],
        })

    def test_precision_recall_and_ndcg_at_k(self):
        metrics = evaluate_ranking(
            self.ranking, self.annotations, k_values=(2, 3)
        ).iloc[0]

        self.assertAlmostEqual(metrics["Precision@2"], 0.5)
        self.assertAlmostEqual(metrics["Recall@2"], 0.5)
        ideal_dcg = 3 + 1 / math.log2(3)
        self.assertAlmostEqual(metrics["NDCG@2"], 3 / ideal_dcg)
        self.assertAlmostEqual(metrics["Precision@3"], 2 / 3)
        self.assertEqual(metrics["Recall@3"], 1.0)
        self.assertAlmostEqual(metrics["NDCG@3"], 3.5 / ideal_dcg)

    def test_tied_scores_use_candidate_id_as_stable_tiebreaker(self):
        ranking = pd.DataFrame({
            "job_id": ["job-1", "job-1", "job-1", "job-1"],
            "candidate_id": ["c", "b", "a", "d"],
            "score": [1.0, 1.0, 1.0, 0.0],
        })

        first = evaluate_ranking(ranking, self.annotations, k_values=(2,))
        second = evaluate_ranking(ranking.sample(frac=1, random_state=4),
                                  self.annotations, k_values=(2,))

        self.assertEqual(
            first.loc[0, "Precision@2"],
            second.loc[0, "Precision@2"],
        )

    def test_metrics_use_effective_k_when_fewer_candidates_are_ranked(self):
        ranking = self.ranking.iloc[:2]
        annotations = self.annotations.iloc[:2]

        result = evaluate_ranking(ranking, annotations, k_values=(5,)).iloc[0]

        self.assertEqual(result["Precision@5"], 0.5)
        self.assertEqual(result["Recall@5"], 1.0)

    def test_incomplete_annotations_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "exactly cover"):
            evaluate_ranking(
                self.ranking,
                self.annotations.iloc[:-1],
                k_values=(2,),
            )

    def test_duplicate_or_invalid_relevance_labels_are_rejected(self):
        duplicate = pd.concat([self.annotations, self.annotations.iloc[[0]]])
        with self.assertRaisesRegex(ValueError, "one row per"):
            validate_annotations(duplicate)

        invalid = self.annotations.copy()
        invalid.loc[0, "relevance"] = 3
        with self.assertRaisesRegex(ValueError, "0, 1, or 2"):
            validate_annotations(invalid)

    def test_metrics_reject_missing_positive_judgments_and_invalid_k(self):
        no_positives = self.annotations.assign(relevance=0)
        with self.assertRaisesRegex(ValueError, "no relevant candidates"):
            evaluate_ranking(self.ranking, no_positives, k_values=(2,))

        with self.assertRaisesRegex(ValueError, "positive integers"):
            evaluate_ranking(self.ranking, self.annotations, k_values=(0,))

    def test_comparison_uses_same_annotated_jobs_for_each_configuration(self):
        reverse = self.ranking.assign(score=-self.ranking["score"])

        result = compare_rankings(
            {"baseline": self.ranking, "reverse": reverse},
            self.annotations,
            k_values=(2,),
        )

        self.assertEqual(result["configuration"].tolist(), ["baseline", "reverse"])
        self.assertEqual(result["evaluated_jobs"].tolist(), [1, 1])
        self.assertGreater(
            result.loc[0, "mean_NDCG@2"],
            result.loc[1, "mean_NDCG@2"],
        )

    def test_resume_category_labels_are_not_a_relevance_input(self):
        with self.assertRaisesRegex(ValueError, "missing columns"):
            validate_annotations(
                pd.DataFrame({
                    "candidate_id": ["a"],
                    "Category": ["INFORMATION-TECHNOLOGY"],
                })
            )


if __name__ == "__main__":
    unittest.main()
