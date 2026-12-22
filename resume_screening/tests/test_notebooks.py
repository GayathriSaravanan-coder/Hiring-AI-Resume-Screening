import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


class NotebookIntegrityTests(unittest.TestCase):
    def test_data_science_notebooks_are_valid_and_code_cells_parse(self):
        for notebook_name in ("Resume_EDA.ipynb", "Ranking_Evaluation.ipynb"):
            with self.subTest(notebook=notebook_name):
                path = ROOT / "notebooks" / notebook_name
                notebook = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(notebook["nbformat"], 4)
                self.assertTrue(notebook["cells"])
                for cell_index, cell in enumerate(notebook["cells"]):
                    if cell["cell_type"] != "code":
                        continue
                    source = "".join(cell["source"])
                    compile(source, f"{notebook_name}:cell-{cell_index}", "exec")
                    self.assertEqual(cell["outputs"], [])


if __name__ == "__main__":
    unittest.main()
