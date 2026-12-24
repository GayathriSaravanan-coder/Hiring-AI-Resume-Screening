
import sqlite3
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import db
from src.screening import score_all, weighted


class ScreeningPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "screening.db"

        self.db_path = patch.object(db, "DB", self.database)
        self.db_path.start()

        self.addCleanup(self.db_path.stop)
        self.addCleanup(self.temp_dir.cleanup)

    def read_saved_row(self):
        connection = sqlite3.connect(self.database)
        try:
            return connection.execute(
                "SELECT s.score, s.skill_match, s.similarity, s.status, "
                "c.name, c.email, c.phone "
                "FROM scores s JOIN candidates c ON c.id = s.candidate_id"
            ).fetchone()
        finally:
            connection.close()

    def test_saved_score_updates_to_match_current_weights(self):
        source = score_all(
            "Required: Python, SQL. Nice to have: Tableau.",
            [{
                "name": "Jane Example",
                "text": (
                    "Jane Example\njane@example.com\n"
                    "Python and SQL, Tableau, 4 years experience."
                ),
            }],
        )

        first = weighted(
            source,
            {"sk": 80, "pr": 0, "se": 20, "ex": 0, "ed": 0},
        )

        job_id = db.save_run(
            "Analyst",
            "Required: Python, SQL.",
            first,
        )

        self.assertEqual(
            self.read_saved_row()[0],
            first.loc[0, "Score"],
        )

        changed = weighted(
            source,
            {"sk": 0, "pr": 100, "se": 0, "ex": 0, "ed": 0},
        )

        db.update_run(job_id, changed)
        saved = self.read_saved_row()

        self.assertEqual(saved[0], changed.loc[0, "Score"])
        self.assertEqual(saved[1], changed.loc[0, "Skills"])
        self.assertEqual(saved[2], changed.loc[0, "Semantic"])
        self.assertEqual(saved[3], "Review manually")

    def test_blind_score_update_persists_pseudonym_and_scrubbed_contacts(self):
        source = score_all(
            "Python",
            [{
                "name": "Jane Example",
                "text": (
                    "Jane Example\njane@example.com\n"
                    "+1 555 123 4567\nPython developer."
                ),
            }],
        )

        job_id = db.save_run(
            "Developer",
            "Python",
            weighted(source, {"sk": 50, "se": 50}),
        )

        blinded = score_all(
            "Python",
            [{
                "name": "Jane Example",
                "text": (
                    "Jane Example\njane@example.com\n"
                    "+1 555 123 4567\nPython developer."
                ),
            }],
            blind=True,
        )

        blind_weighted = weighted(
            blinded,
            {"sk": 50, "se": 50},
        )

        db.update_run(job_id, blind_weighted)
        saved = self.read_saved_row()

        self.assertEqual(saved[4], "Candidate 1")
        self.assertEqual(saved[5], "Not found")
        self.assertEqual(saved[6], "Not found")
        self.assertEqual(saved[0], blind_weighted.loc[0, "Score"])

    def test_update_rejects_mismatched_candidate_count(self):
        source = score_all(
            "Python",
            [{"name": "candidate", "text": "Python developer"}],
        )

        job_id = db.save_run(
            "Developer",
            "Python",
            weighted(source, {"sk": 50, "se": 50}),
        )

        with self.assertRaisesRegex(ValueError, "candidate count"):
            db.update_run(job_id, source.iloc[0:0])

    def test_blind_history_hides_candidate_names_and_emails(self):
        source = score_all(
            "Python",
            [{
                "name": "Jane Example",
                "text": "Jane Example\njane@example.com\nPython developer",
            }],
        )

        db.save_run(
            "Developer",
            "Python",
            weighted(source, {"sk": 50, "se": 50}),
        )

        history = db.history(blind=True)

        self.assertEqual(history.loc[0, "candidate"], "Candidate 1")
        self.assertEqual(history.loc[0, "email"], "Hidden in blind mode")

    def test_deployment_persistence_disable_returns_no_history_or_saved_run(self):
        source = score_all(
            "Python",
            [{
                "name": "Private Candidate",
                "text": "private@example.test Python developer",
            }],
        )

        weighted_source = weighted(
            source,
            {"sk": 50, "se": 50},
        )

        with patch.dict(
            os.environ,
            {"HIRING_AI_DISABLE_PERSISTENCE": "true"},
            clear=False,
        ):
            self.assertIsNone(
                db.save_run("Developer", "Python", weighted_source)
            )
            self.assertTrue(db.history(blind=False).empty)

        self.assertFalse(self.database.exists())


if __name__ == "__main__":
    unittest.main()
