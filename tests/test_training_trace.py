import json
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STATE_BINARY = ROOT / "gpt_train_state"
CONFIG_C = "p=12/16,g=2/8,m=24/32,v=30/32"


class TrainingTraceTests(unittest.TestCase):
    def run_one(self, directory: Path, name: str) -> tuple[subprocess.CompletedProcess[str], bytes]:
        trace = directory / name
        result = subprocess.run(
            [
                str(STATE_BINARY),
                "--train-state",
                CONFIG_C,
                "--stop-after",
                "1",
                "--state-hashes",
                str(trace),
            ],
            cwd=directory,
            check=False,
            capture_output=True,
            text=True,
        )
        return result, trace.read_bytes()

    def test_stop_after_keeps_schedule_and_trace_is_deterministic(self):
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            (directory / "input.txt").write_text(
                "anna\nbob\ncara\ndora\nelio", encoding="ascii"
            )
            first, first_trace = self.run_one(directory, "first.jsonl")
            second, second_trace = self.run_one(directory, "second.jsonl")

        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertIn("step    1 / 5000", first.stdout)
        self.assertEqual(first_trace, second_trace)

        records = [json.loads(line) for line in first_trace.splitlines()]
        self.assertEqual(records[0]["schedule_steps"], 5000)
        self.assertEqual(records[0]["stop_after"], 1)
        self.assertEqual(
            [record["stage"] for record in records[1:]],
            [
                "dataset-parsed",
                "dataset-shuffled",
                "initialized",
                "forward-loss",
                "backward-gradient",
                "adam-update",
                "run-complete",
            ],
        )
        self.assertEqual(records[-1]["state_hash"], records[-2]["state_hash"])
        # Ten unique characters plus BOS gives 64*11 + 12,544 parameters.
        self.assertEqual(records[-2]["stores"], [13248] * 4)

    def test_bad_stop_after_is_rejected(self):
        result = subprocess.run(
            [str(STATE_BINARY), "--stop-after", "0"],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--stop-after must be in [1,5000]", result.stderr)


if __name__ == "__main__":
    unittest.main()
