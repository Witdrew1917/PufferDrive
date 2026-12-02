import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.analyze import wosac_to_tex


class TestWosacToTex(unittest.TestCase):
    def test_summary_means_missing_metrics_and_latex_escaping(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerows([
                    ["run_path", "checkpoint", "scenario_id", "dynamics", "realism_meta_score",
                     "kinematic_metrics", "likelihood_linear_speed"],
                    ["entity/a_b", "path/model_1.pt", "s1", "delta_local", "0.2", "nan", "0.1"],
                    ["entity/a_b", "path/model_1.pt", "s2", "delta_local", "0.8", "", "0.3"],
                    ["entity/a&b", "path/model_2.pt", "s1", "classic", "0.7", "0.4", "0.5"],
                ])
            identities, metrics, groups = wosac_to_tex.read_summary(path, all_metrics=True)
            table = wosac_to_tex.render_table(identities, metrics, groups, 3)
            self.assertIn(r"entity/a\_b & path/model\_1.pt & delta\_local & 2 & 0.500 & -- & 0.200 \\", table)
            self.assertIn(r"entity/a\&b & path/model\_2.pt & classic & 1 & 0.700 & 0.400 & 0.500 \\", table)
            self.assertIn(r"\begin{tabular}{lllrrrr}", table)

    def test_cli_writes_table_and_includes_repeated_scenarios(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            path.write_text("checkpoint,scenario_id,realism_meta_score\nmodel.pt,s1,0.2\n", encoding="utf-8")
            script = Path(wosac_to_tex.__file__)
            result = subprocess.run([sys.executable, str(script), str(path)], check=False, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("0.200", path.with_suffix(".tex").read_text(encoding="utf-8"))
            path.write_text(
                "checkpoint,scenario_id,realism_meta_score\nmodel.pt,s1,0.2\nmodel.pt,s1,0.8\n",
                encoding="utf-8",
            )
            result = subprocess.run([sys.executable, str(script), str(path)], check=False, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(r"model.pt & 2 & 0.500 \\", path.with_suffix(".tex").read_text(encoding="utf-8"))

    def test_rejects_non_wosac_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            path.write_text("checkpoint,score\nmodel.pt,0.2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                wosac_to_tex.read_summary(path)


if __name__ == "__main__":
    unittest.main()
