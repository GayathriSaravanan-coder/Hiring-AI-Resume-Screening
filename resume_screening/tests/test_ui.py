import ast
import io
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from docx import Document
from streamlit.testing.v1 import AppTest

from src import db
from src.screening import score_all


ROOT = Path(__file__).resolve().parents[1]
APP_FILE = ROOT / "app.py"
JOB_DESCRIPTION = "Required: Python and SQL. Preferred: Tableau."

CANDIDATES = [
    {
        "name": "<script>alert('candidate')</script>",
        "text": "Python SQL Tableau; 5 years experience",
    },
    {
        "name": "Private Candidate",
        "text": "Python developer with 2 years experience",
    },
    {
        "name": "Candidate Without Stated Experience",
        "text": "Python and SQL developer",
    },
]


def make_docx(text):
    document = Document()
    document.add_paragraph(text)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def read_db(query):
    """Read one row and always close the SQLite connection."""
    connection = sqlite3.connect(db.DB, timeout=5)
    try:
        return connection.execute(query).fetchone()
    finally:
        connection.close()


class DashboardUITests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = patch.object(
            db, "DB", Path(self.temp_dir.name) / "screening.db"
        )
        self.db_path.start()

        self.addCleanup(self.db_path.stop)
        self.addCleanup(self.temp_dir.cleanup)

        self.app = AppTest.from_file(str(APP_FILE)).run()

    def select_page(self, page):
        self.app.radio(key="nav").set_value(page).run()

    def seed_screening(self):
        self.app.session_state["open"] = score_all(
            JOB_DESCRIPTION, CANDIDATES
        )
        self.app.session_state["blindres"] = score_all(
            JOB_DESCRIPTION, CANDIDATES, blind=True
        )
        self.app.session_state["nav"] = "Ranked Candidates"
        self.app.run()

    def test_dashboard_and_existing_pages_render_without_errors(self):
        self.assertFalse(self.app.exception)

        navigation = self.app.radio(key="nav")
        self.assertTrue(navigation.proto.horizontal)

        self.assertEqual(
            list(navigation.options),
            [
                "Dashboard",
                "Job Description",
                "Upload Resumes",
                "Ranked Candidates",
                "Analytics",
            ],
        )

        self.app.button(key="start_job_description").click().run()
        self.assertFalse(self.app.exception)

        self.assertEqual(
            self.app.session_state["nav"], "Job Description"
        )

        self.assertEqual(len(self.app.text_area), 1)

        self.select_page("Upload Resumes")
        self.assertFalse(self.app.exception)

        self.assertTrue(
            any(
                "Drop PDF or DOCX resumes here" in item.label
                for item in self.app.file_uploader
            )
        )

    def test_sidebar_is_removed_and_main_navigation_is_horizontal(self):
        source = APP_FILE.read_text(encoding="utf-8")
        tree = ast.parse(source)

        sidebar_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and node.attr == "sidebar"
            and isinstance(node.value, ast.Name)
            and node.value.id == "st"
        ]

        radio_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "st"
            and node.func.attr == "radio"
        ]

        self.assertFalse(sidebar_calls)

        self.assertTrue(
            any(
                any(
                    keyword.arg == "horizontal"
                    and keyword.value.value is True
                    for keyword in call.keywords
                )
                for call in radio_calls
            )
        )

        self.assertIn('[data-testid="stSidebar"]', source)
        self.assertIn("display: none !important", source)
        self.assertIn("max-width: 100%", source)
        self.assertIn("@media (max-width: 600px)", source)

    def test_filters_comparison_review_status_and_analytics(self):
        self.seed_screening()

        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.dataframe[0].value), 3)

        self.app.multiselect(key="filter_skills").set_value(
            ["tableau"]
        ).run()

        self.assertEqual(len(self.app.dataframe[0].value), 1)

        self.assertEqual(
            self.app.dataframe[0].value["Candidate"].iloc[0],
            "<script>alert('candidate')</script>",
        )

        self.app.multiselect(key="filter_skills").set_value([]).run()

        self.app.slider(key="filter_min_exp").set_value(4).run()
        self.assertEqual(len(self.app.dataframe[0].value), 2)

        self.app.checkbox(key="filter_unknown_exp").set_value(
            False
        ).run()

        self.assertEqual(len(self.app.dataframe[0].value), 1)

        self.app.slider(key="filter_min_exp").set_value(0).run()
        self.app.checkbox(key="filter_unknown_exp").set_value(
            True
        ).run()

        self.app.slider(key="filter_score").set_value(
            (100, 100)
        ).run()

        self.assertTrue(
            any(
                "No candidates match" in item.value
                for item in self.app.warning
            )
        )

        self.app.slider(key="filter_score").set_value(
            (0, 100)
        ).run()

        self.app.multiselect(
            key="compare_candidates_0"
        ).set_value([0, 1, 2]).run()

        self.assertGreaterEqual(len(self.app.dataframe), 2)

        self.app.selectbox(
            key="review_status_0_0"
        ).set_value("Reviewed").run()

        self.app.multiselect(
            key="filter_review_status"
        ).set_value(["Reviewed"]).run()

        self.assertEqual(len(self.app.dataframe[0].value), 1)

        self.assertEqual(
            self.app.dataframe[0].value["Review status"].iloc[0],
            "Reviewed",
        )

        self.select_page("Analytics")

        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.get("plotly_chart")), 4)

    def test_blind_mode_hides_identifiers_across_rankings_and_analytics(self):
        self.seed_screening()

        self.app.toggle(key="blind").set_value(True).run()

        self.assertFalse(self.app.exception)

        for element in self.app.dataframe:
            self.assertNotIn(
                "Private Candidate", element.value.to_string()
            )
            self.assertNotIn(
                "<script>", element.value.to_string()
            )

        self.select_page("Analytics")

        self.assertFalse(self.app.exception)

        for element in self.app.get("plotly_chart"):
            self.assertNotIn(
                "Private Candidate", str(element.value)
            )
            self.assertNotIn(
                "<script>", str(element.value)
            )

    def test_user_content_is_never_interpolated_into_unsafe_html(self):
        tree = ast.parse(
            APP_FILE.read_text(encoding="utf-8")
        )

        unsafe_calls = []

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue

            if any(
                keyword.arg == "unsafe_allow_html"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is True
                for keyword in node.keywords
            ):
                unsafe_calls.append(node)

        self.assertGreaterEqual(len(unsafe_calls), 2)

        for call in unsafe_calls:
            self.assertIsInstance(
                call.args[0], ast.Constant
            )

        self.assertTrue(
            any(
                "<style>" in call.args[0].value
                for call in unsafe_calls
            )
        )

        self.assertTrue(
            any(
                'class="hero"' in call.args[0].value
                for call in unsafe_calls
            )
        )

    def test_upload_to_saved_ranking_workflow_and_blind_persistence(self):
        self.app.session_state["jd"] = JOB_DESCRIPTION

        self.select_page("Upload Resumes")

        duplicate_docx = make_docx(
            "Python SQL analytics data scientist with five years of "
            "experience building data products and dashboards."
        )

        mime_type = (
            "application/vnd.openxmlformats-officedocument."
            "wordprocessingml.document"
        )

        self.app.file_uploader(
            key="resume_files"
        ).set_value(
            [
                ("candidate.docx", duplicate_docx, mime_type),
                ("candidate-copy.docx", duplicate_docx, mime_type),
            ]
        ).run()

        self.assertFalse(self.app.exception)

        self.app.button(key="process_resumes").click().run()

        self.assertFalse(self.app.exception)
        self.assertEqual(
            len(self.app.session_state["open"]), 1
        )
        self.assertEqual(
            self.app.session_state["nav"], "Upload Resumes"
        )

        self.assertTrue(
            any(
                "ready" in item.value
                for item in self.app.success
            )
        )

        self.assertTrue(
            self.app.dataframe[0].value["What happened"]
            .astype(str)
            .str.contains("Duplicate resume text")
            .any()
        )

        self.app.button(key="continue_rankings").click().run()

        self.assertFalse(self.app.exception)
        self.assertEqual(
            self.app.session_state["nav"], "Ranked Candidates"
        )

        self.assertTrue(
            any(
                "Ranked candidates" in item.value
                for item in self.app.title
            )
        )

        displayed_score = float(
            self.app.dataframe[0].value["Score"].iloc[0]
        )

        stored_score = read_db(
            "SELECT score FROM scores"
        )[0]

        self.assertEqual(displayed_score, stored_score)

        self.app.slider(key="w_sk").set_value(100).run()

        displayed_score = float(
            self.app.dataframe[0].value["Score"].iloc[0]
        )

        stored_score = read_db(
            "SELECT score FROM scores"
        )[0]

        self.assertEqual(displayed_score, stored_score)

        self.app.toggle(key="blind").set_value(True).run()

        saved_identity = read_db(
            "SELECT c.name, c.email, c.phone FROM candidates c"
        )

        self.assertEqual(
            saved_identity,
            ("Candidate 1", "Not found", "Not found"),
        )

        self.assertEqual(
            self.app.dataframe[0].value["Candidate"].iloc[0],
            "Candidate 1",
        )

    def test_persistence_disabled_is_disclosed_without_success_banner(self):
        with patch.dict(
            "os.environ",
            {"HIRING_AI_DISABLE_PERSISTENCE": "true"},
            clear=False,
        ):
            app = AppTest.from_file(
                str(APP_FILE)
            ).run()

        self.assertFalse(app.exception)
        self.assertFalse(app.success)

        self.assertTrue(
            any(
                "not saved to SQLite" in str(item.value)
                for item in app.caption
            )
        )

        self.assertTrue(
            any(
                "lost when the session ends" in str(item.value)
                for item in app.caption
            )
        )

    def test_upload_assistant_reports_invalid_files_and_requires_job_description(self):
        self.select_page("Upload Resumes")

        self.app.file_uploader(
            key="resume_files"
        ).set_value(
            (
                "broken.docx",
                b"not a DOCX package",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        ).run()

        self.assertFalse(self.app.exception)

        self.assertTrue(
            self.app.button(key="process_resumes").disabled
        )

        self.app.session_state["jd"] = JOB_DESCRIPTION
        self.app.run()

        self.app.button(key="process_resumes").click().run()

        self.assertFalse(self.app.exception)
        self.assertIsNone(
            self.app.session_state["open"]
        )

        self.assertTrue(
            any(
                "No resumes were ready to rank" in item.label
                for item in self.app.status
            )
        )

        reports = self.app.dataframe[0].value

        self.assertEqual(
            reports["Status"].iloc[0], "failure"
        )

        self.assertIn(
            "invalid or corrupted",
            reports["What happened"].iloc[0],
        )


if __name__ == "__main__":
    unittest.main()
