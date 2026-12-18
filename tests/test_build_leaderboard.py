"""Leaderboard builder deduplicates a run that is in two input folders."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "build_leaderboard", ROOT / "scripts" / "build_leaderboard.py"
)
build_leaderboard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build_leaderboard)


def _run(run_uuid, model_id="gpt2"):
    results = {
        condition: {"nll_mean": 2.0, "top1_mean": 0.4}
        for condition in build_leaderboard.REQUIRED
    }
    return {
        "experiment": "EXP-18 ComaBench core",
        "run_uuid": run_uuid,
        "config": {
            "model_id": model_id,
            "load": {"n_params": 124000000, "device": "cpu", "dtype": "float32"},
        },
        "environment": {"git": {"head": "abc"}},
        "results": results,
    }


class TestBuildLeaderboardDedupe(unittest.TestCase):
    def test_run_in_both_folders_is_listed_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results_dir = root / "experiments" / "results"
            submissions = root / "leaderboard" / "submissions"
            results_dir.mkdir(parents=True)
            submissions.mkdir(parents=True)

            duplicated = _run("11111111-1111-1111-1111-111111111111")
            unique = _run("22222222-2222-2222-2222-222222222222", model_id="other")
            (results_dir / "run_exp18_core_gpt2_11111111.json").write_text(
                json.dumps(duplicated)
            )
            (submissions / "run_exp18_core_gpt2_11111111.json").write_text(
                json.dumps(duplicated)
            )
            (submissions / "run_exp18_core_other_22222222.json").write_text(
                json.dumps(unique)
            )

            old_root, old_out = build_leaderboard.ROOT, build_leaderboard.OUT_DIR
            build_leaderboard.ROOT = str(root)
            build_leaderboard.OUT_DIR = str(root / "leaderboard")
            try:
                build_leaderboard.main()
            finally:
                build_leaderboard.ROOT, build_leaderboard.OUT_DIR = old_root, old_out

            data = json.loads(
                (root / "leaderboard" / "leaderboard.json").read_text()
            )
            uuids = [row["run_uuid"] for row in data["rows"]]
            self.assertEqual(
                sorted(uuids),
                [
                    "11111111-1111-1111-1111-111111111111",
                    "22222222-2222-2222-2222-222222222222",
                ],
            )
            md = (root / "leaderboard" / "LEADERBOARD.md").read_text()
            self.assertEqual(md.count("`11111111`"), 1)
            self.assertEqual(md.count("`22222222`"), 1)


if __name__ == "__main__":
    unittest.main()
