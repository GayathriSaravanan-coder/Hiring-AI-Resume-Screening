import unittest

from src.screening import (
    DEFAULT_WEIGHTS,
    clean,
    export_results,
    experience_requirement,
    jd_skills,
    job_requirements,
    normalize_weights,
    score_all,
    skills_in,
    status_of,
    weighted,
)


class ScreeningTests(unittest.TestCase):
    def candidate(self, text, name="candidate"):
        return {"name": name, "text": text}

    def test_clean_normalizes_text_and_removes_contact_details(self):
        self.assertEqual(
            clean("PYTHON https://example.com user@example.com SQL"),
            "python sql",
        )

    def test_aliases_map_to_canonical_skill_names(self):
        found = skills_in(
            "Sklearn, scikit-learn, Postgres, NodeJS, PowerBI, "
            "Amazon Web Services, Natural Language Processing, and A/B testing"
        )

        self.assertEqual(
            found,
            [
                "postgresql", "scikit learn", "nlp", "power bi", "aws",
                "node js", "a b testing",
            ],
        )
        self.assertEqual(skills_in("C++ and C#"), ["c++", "c#"])

    def test_required_and_preferred_skills_are_separated(self):
        requirements = job_requirements(
            "Required skills: Python, SQL, and pandas. "
            "Nice to have: Tableau and AWS."
        )

        self.assertEqual(
            requirements["required_skills"], ["python", "sql", "pandas"]
        )
        self.assertEqual(
            requirements["preferred_skills"], ["tableau", "aws"]
        )
        self.assertEqual(
            jd_skills("Required: Python. Preferred: Tableau."),
            ["python", "tableau"],
        )

    def test_skill_is_classified_by_nearest_requirement_cue(self):
        requirements = job_requirements(
            "Python is required and Tableau is preferred."
        )

        self.assertEqual(requirements["required_skills"], ["python"])
        self.assertEqual(requirements["preferred_skills"], ["tableau"])

    def test_explicitly_not_required_skill_is_not_scored(self):
        requirements = job_requirements(
            "Python is required. Tableau is not required."
        )

        self.assertEqual(requirements["required_skills"], ["python"])
        self.assertEqual(requirements["preferred_skills"], [])

    def test_not_required_but_preferred_skill_is_preferred(self):
        requirements = job_requirements(
            "Tableau is not required, but preferred."
        )

        self.assertEqual(requirements["required_skills"], [])
        self.assertEqual(requirements["preferred_skills"], ["tableau"])

    def test_skill_detected_as_required_and_preferred_is_required(self):
        requirements = job_requirements(
            "Python is preferred. Python is also required."
        )

        self.assertEqual(requirements["required_skills"], ["python"])
        self.assertEqual(requirements["preferred_skills"], [])

    def test_matched_and_missing_required_and_preferred_skills(self):
        results = score_all(
            "Required: Python, SQL. Preferred: Tableau, AWS.",
            [self.candidate("Python and Tableau experience")],
        )
        row = results.iloc[0]

        self.assertEqual(row["matched_skills"], "python")
        self.assertEqual(row["missing_skills"], "sql")
        self.assertEqual(row["matched_preferred_skills"], "tableau")
        self.assertEqual(row["missing_preferred_skills"], "aws")
        self.assertEqual(row["Skills"], 50.0)
        self.assertEqual(row["Preferred skills"], 50.0)

    def test_experience_only_scored_when_explicitly_requested(self):
        not_requested = score_all(
            "Python developer",
            [self.candidate("Python developer with 10 years experience")],
        ).iloc[0]
        requested = score_all(
            "Python developer with at least 5 years of experience",
            [self.candidate("Python developer with 3 years experience")],
        ).iloc[0]

        self.assertEqual(experience_requirement("Python developer"), 0)
        self.assertFalse(not_requested["experience_applicable"])
        self.assertEqual(not_requested["Experience"], 0.0)
        self.assertEqual(requested["required_years"], 5)
        self.assertEqual(requested["Experience"], 60.0)

    def test_experience_requirement_parses_common_phrasing(self):
        self.assertEqual(experience_requirement("5+ years of relevant experience"), 5)
        self.assertEqual(experience_requirement("Experience: minimum 3 years"), 3)
        self.assertEqual(experience_requirement("At least 4 years in the role"), 4)
        self.assertEqual(experience_requirement("Experience is preferred"), 0)

    def test_age_and_course_duration_do_not_inflate_candidate_experience_score(self):
        row = score_all(
            "Python with at least 4 years of experience",
            [self.candidate(
                "Age: 25 years old. Course duration: 2 years. "
                "Completed a 1 year course. "
                "Worked for 3 years in data science."
            )],
        ).iloc[0]

        self.assertEqual(row["years"], 3)
        self.assertEqual(row["Experience"], 75.0)

    def test_age_and_course_duration_alone_do_not_count_as_experience(self):
        row = score_all(
            "Python with at least 4 years of experience",
            [self.candidate(
                "Age: 25 years old. Course duration: 2 years. "
                "Completed a 1 year course."
            )],
        ).iloc[0]

        self.assertEqual(row["years"], 0)
        self.assertEqual(row["Experience"], 0.0)

    def test_negated_resume_skill_is_not_matched_but_positive_clause_is(self):
        row = score_all(
            "Required: Python. Preferred: SQL.",
            [self.candidate(
                "No experience with Python, but proficient in SQL."
            )],
        ).iloc[0]

        self.assertEqual(row["matched_skills"], "")
        self.assertEqual(row["missing_skills"], "python")
        self.assertEqual(row["matched_preferred_skills"], "sql")

    def test_education_only_scored_when_explicitly_requested(self):
        not_requested = score_all(
            "Python developer",
            [self.candidate("Python developer. PhD in statistics.")],
        ).iloc[0]
        requested = score_all(
            "Python developer with a master's degree",
            [self.candidate("Python developer with a bachelor's degree")],
        ).iloc[0]

        self.assertFalse(not_requested["education_applicable"])
        self.assertEqual(not_requested["Education"], 0.0)
        self.assertTrue(requested["education_applicable"])
        self.assertEqual(requested["Education"], 66.7)

    def test_no_candidate_education_or_experience_is_not_inferred(self):
        result = score_all(
            "Python, 4+ years of experience, master's degree",
            [self.candidate("Python developer")],
        ).iloc[0]

        self.assertEqual(result["Experience"], 0.0)
        self.assertEqual(result["Education"], 0.0)

    def test_weights_redistribute_when_job_has_no_experience_or_education(self):
        result = weighted(
            score_all("Python developer", [self.candidate("Python")]),
            {"sk": 25, "pr": 10, "se": 30, "ex": 25, "ed": 20},
        ).iloc[0]

        self.assertEqual(result["Experience weight"], 0)
        self.assertEqual(result["Education weight"], 0)
        self.assertAlmostEqual(
            result["Skills weight"] + result["Semantic weight"], 1.0
        )

    def test_weights_normalize_and_zero_weights_fall_back_equally(self):
        normalized = normalize_weights(
            {"sk": 1, "pr": 2, "se": 1, "ex": 99, "ed": 99},
            active_components=["sk", "pr", "se"],
        )
        equal = normalize_weights(
            {"sk": 0, "pr": 0}, active_components=["sk", "pr"]
        )

        self.assertAlmostEqual(normalized["sk"], 0.25)
        self.assertAlmostEqual(normalized["pr"], 0.5)
        self.assertAlmostEqual(normalized["se"], 0.25)
        self.assertEqual(normalized["ex"], 0)
        self.assertEqual(normalized["ed"], 0)
        self.assertAlmostEqual(equal["sk"], 0.5)
        self.assertAlmostEqual(equal["pr"], 0.5)

    def test_non_finite_weights_and_no_active_components_are_safe(self):
        normalized = normalize_weights(
            {"sk": float("inf"), "se": float("nan")},
            active_components=["sk", "se"],
        )
        inactive = normalize_weights(
            DEFAULT_WEIGHTS, active_components=[]
        )

        self.assertEqual(normalized["sk"], 0.5)
        self.assertEqual(normalized["se"], 0.5)
        self.assertTrue(all(weight == 0 for weight in inactive.values()))

    def test_score_is_sum_of_transparent_weighted_contributions(self):
        candidate = self.candidate(
            "Python SQL Tableau AWS. 5 years experience. Master's degree."
        )
        results = weighted(
            score_all(
                "Required: Python, SQL. Preferred: Tableau, AWS. "
                "5 years experience. Master's degree.",
                [candidate],
            ),
            {"sk": 40, "pr": 10, "se": 20, "ex": 20, "ed": 10},
        )
        row = results.iloc[0]
        contributions = [
            row["Skills contribution"],
            row["Preferred skills contribution"],
            row["Semantic contribution"],
            row["Experience contribution"],
            row["Education contribution"],
        ]

        self.assertAlmostEqual(sum(contributions), row["Score"], places=1)
        self.assertAlmostEqual(
            sum(row[f"{column} weight"] for column in (
                "Skills", "Preferred skills", "Semantic", "Experience", "Education"
            )),
            1.0,
        )
        self.assertIn("Review manually", row["Status"])

    def test_text_similarity_is_cosine_percentage_without_unreported_cap(self):
        results = score_all(
            "Python machine learning data scientist",
            [self.candidate("Python machine learning data scientist")],
        )

        self.assertGreater(results.loc[0, "Semantic"], 0)
        self.assertLessEqual(results.loc[0, "Semantic"], 100)

    def test_status_does_not_claim_hire_suitability_from_arbitrary_threshold(self):
        self.assertEqual(status_of(100), "Review manually")
        self.assertEqual(status_of(0), "Review manually")

    def test_blind_scoring_replaces_name_and_removes_contact_from_resume(self):
        results = score_all(
            "Python and SQL",
            [self.candidate(
                "Jane Example\njane@example.com\n+1 555 123 4567\n"
                "Female, age: 30. Python and SQL developer.",
                name="Jane Example",
            )],
            blind=True,
        )

        self.assertEqual(results.loc[0, "Name"], "Candidate 1")
        self.assertNotIn("Jane", results.loc[0, "Resume"])
        self.assertNotIn("jane@example.com", results.loc[0, "Resume"])
        self.assertNotIn("555 123 4567", results.loc[0, "Resume"])

    def test_blind_export_excludes_direct_identifiers_and_raw_resume(self):
        results = score_all(
            "Python",
            [self.candidate("Jane Example python. jane@example.com", "Jane Example")],
            blind=True,
        )
        results["Label"] = "Jane Example"
        results["Email"] = "jane@example.com"

        exported = export_results(results, blind=True)

        self.assertEqual(exported.loc[0, "Candidate"], "Candidate 1")
        self.assertFalse(
            {"Name", "Resume", "id", "Email", "Label"}.intersection(exported.columns)
        )
        self.assertNotIn("Jane", exported.to_csv(index=False))
        self.assertNotIn("jane@example.com", exported.to_csv(index=False))

    def test_export_neutralizes_spreadsheet_formula_prefixes(self):
        results = score_all(
            "Python",
            [self.candidate("Python developer", "=HYPERLINK(\"http://example.test\")")],
        )
        results["Label"] = "=2+2"
        results["Email"] = "@malicious"

        exported = export_results(results, blind=False)
        csv_text = exported.to_csv(index=False)

        self.assertIn("Candidate", csv_text)
        self.assertIn("'=2+2", csv_text)
        self.assertIn("'@malicious", csv_text)

    def test_empty_candidate_list_can_be_weighted(self):
        results = weighted(
            score_all("Python", [], blind=False),
            DEFAULT_WEIGHTS,
        )

        self.assertTrue(results.empty)
        self.assertIn("Score", results.columns)

    def test_empty_job_has_no_requirements_and_zero_alignment(self):
        results = weighted(
            score_all("", [self.candidate("Python and SQL developer")]),
            DEFAULT_WEIGHTS,
        )

        self.assertEqual(results.loc[0, "Score"], 0.0)
        self.assertEqual(results.loc[0, "Semantic"], 0.0)
        self.assertEqual(results.loc[0, "Skills weight"], 0.0)
        self.assertEqual(results.loc[0, "Semantic weight"], 1.0)

    def test_invalid_weight_values_are_handled(self):
        normalized = normalize_weights(
            {"sk": "invalid", "se": -3},
            active_components=["sk", "se"],
        )

        self.assertEqual(normalized["sk"], 0.5)
        self.assertEqual(normalized["se"], 0.5)


if __name__ == "__main__":
    unittest.main()
