import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.analyze import eval_to_tex, wosac_to_tex


class TestEvalToTex(unittest.TestCase):
    def test_groups_by_dataset_mode_and_metadata_with_scene_means(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            path.write_text(
                "checkpoint,dataset,mode,scene_idx,n,score,collision_rate,offroad_rate,sp_maps\n"
                "model_1.pt,womd,sp_train,0,1,0.2,0.0,,100\n"
                "model_1.pt,womd,sp_train,1,9,0.8,0.4,nan,100\n"
                "model_1.pt,womd,hr,0,2,0.9,0.1,0.2,100\n"
                "model_1.pt,other,sp_train,0,2,0.6,0.1,0.2,100\n"
                "model_1.pt,womd,sp_train,0,2,0.4,0.1,0.2,200\n",
                encoding="utf-8",
            )
            identities, metrics, groups = eval_to_tex.read_summary(path, all_metrics=True)
            table = wosac_to_tex.render_table(identities, metrics, groups, 3)
            self.assertEqual(len(groups), 4)
            self.assertIn(r"model\_1.pt & womd & sp\_train & 100 & 2 & 0.500 & 0.200 & -- & 5.000 \\", table)
            self.assertIn(r"model\_1.pt & womd & hr & 100 & 1 & 0.900 & 0.100 & 0.200 & 2.000 \\", table)

    def test_cli_writes_output_and_rejects_wosac_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            out = Path(directory) / "out.tex"
            path.write_text("checkpoint,dataset,mode,scene_idx,score\nmodel.pt,womd,train,0,0.21\n")
            script = Path(eval_to_tex.__file__)
            command = [sys.executable, str(script), str(path), "-o", str(out), "--precision", "2"]
            result = subprocess.run(command, check=False, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("0.21", out.read_text(encoding="utf-8"))
            path.write_text("checkpoint,scenario_id,realism_meta_score\nmodel.pt,s1,0.2\n")
            result = subprocess.run(command, check=False, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing required columns", result.stderr)


if __name__ == "__main__":
    unittest.main()
