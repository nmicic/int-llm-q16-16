"""The oracle capture derives its configuration block from the spec.

tools/capture_state_oracle.py pins one named training state. Its 'configuration'
block (fraction bits, container bits and representation of each array) is
derived from the --train-state spec. For config C it must equal the block of the
committed capture results/state-oracle.json, so that the default capture stays
byte for byte what it was before the tool took a spec.

The block must also be what the trainer ran: specs the C parser reads
differently (non-ASCII digits, more than 255 bytes) are refused, and every
traced run is checked against the trainer's own --report-json.
"""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE_BINARY = ROOT / "gpt_train_state"
CONFIG_D = "p=12/16,g=6/8,m=24/32,v=30/32"
# Fullwidth digits one and two: Python's \d matches them, the C strtol does not.
FULLWIDTH_12 = "\uff11\uff12"


def load_tool():
    spec = importlib.util.spec_from_file_location(
        "capture_state_oracle", ROOT / "tools" / "capture_state_oracle.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


capture = load_tool()


class ConfigurationTests(unittest.TestCase):
    def test_config_c_equals_the_committed_capture(self):
        committed = json.loads((ROOT / "results" / "state-oracle.json").read_text())
        self.assertEqual(capture.CONFIG_C, "p=12/16,g=2/8,m=24/32,v=30/32")
        self.assertEqual(
            capture.configuration(capture.CONFIG_C, capture.CONFIG_C_NAME),
            committed["configuration"],
        )

    def test_config_d_stores_the_gradient_at_six_fraction_bits_in_eight(self):
        block = capture.configuration(CONFIG_D, "config-D")
        config_c = capture.configuration(capture.CONFIG_C, "config-C")
        self.assertEqual(block["name"], "config-D")
        self.assertEqual(block["spec"], CONFIG_D)
        self.assertEqual(
            block["representation"]["g"],
            {"fraction_bits": 6, "container_bits": 8, "repr": "linear"},
        )
        for array in ("p", "m", "v"):
            self.assertEqual(block["representation"][array], config_c["representation"][array])

    def test_config_d_equals_its_committed_capture(self):
        committed = json.loads((ROOT / "results" / "state-oracle-config-D.json").read_text())
        self.assertEqual(capture.configuration(CONFIG_D, "config-D"), committed["configuration"])

    def test_dither_is_refused(self):
        # The reason must be the dither seed, not the generic linear-only
        # refusal, whose message also echoes the ':dither' field.
        for spec in (
            "p=12/16,g=6/8:dither,m=24/32,v=30/32",
            "p=12/16:dither,g=2/8,m=24/32,v=30/32",
        ):
            with self.subTest(spec=spec), self.assertRaises(ValueError) as caught:
                capture.configuration(spec, "dithered")
            self.assertIn(
                "the dither seed is in neither the state hash nor the trace metadata",
                str(caught.exception),
            )
            self.assertNotIn("linear arrays only", str(caught.exception))

    def test_non_ascii_digits_are_refused(self):
        spec = f"p={FULLWIDTH_12}/16,g=6/8,m=24/32,v=30/32"
        self.assertTrue(FULLWIDTH_12.isdigit())
        with self.assertRaisesRegex(ValueError, "bad field"):
            capture.configuration(spec, "fullwidth")

    def test_a_spec_the_trainer_would_truncate_is_refused(self):
        prefix, suffix = "p=12/16,g=6/8,m=24/32,v=", "30/32"
        # Leading zeros keep the value: at 255 bytes the C buffer holds it all.
        fits = prefix + "0" * (255 - len(prefix) - len(suffix)) + suffix
        self.assertEqual(len(fits), 255)
        block = capture.configuration(fits, "fits")
        self.assertEqual(
            block["representation"]["v"],
            {"fraction_bits": 30, "container_bits": 32, "repr": "linear"},
        )
        for length in (256, 269):
            spec = prefix + "0" * (length - len(prefix) - len(suffix)) + suffix
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, "256-byte buffer"):
                capture.configuration(spec, "long")

    def test_all_four_arrays_are_required(self):
        with self.assertRaisesRegex(ValueError, "all four arrays"):
            capture.configuration("p=12/16,g=6/8,m=24/32", "three")

    def test_other_bad_specs_are_refused(self):
        for spec in (
            "p=12/16,g=6/8,m=24/32,v=20/16:sqrt",  # v1 records linear arrays only
            "p=12/16,g=6/8,m=24/32,v=30/32,g=2/8",  # an array twice
            "p=12/16,g=6/1,m=24/32,v=30/32",  # container out of range
            "p=49/64,g=6/8,m=24/32,v=30/32",  # fraction out of range
            "p=12/16,g=6/8,m=24/32, v=30/32",  # not ARRAY=F/W
            "p=12/16,g=6/8,m=24/32,x=30/32",  # unknown array
        ):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                capture.configuration(spec, "bad")
        with self.assertRaises(ValueError):
            capture.configuration(CONFIG_D, "")


def trainer_report(representation):
    """A report shaped as trs_report_json() in src/train_state.h writes it."""
    return {
        "active": 1,
        "denom_zero": 0,
        "arrays": {
            array: {
                "active": 1,
                **fields,
                "stores": 1,
                "saturations": 0,
                "underflows": 0,
                "max_abs_code": 1,
            }
            for array, fields in representation.items()
        },
    }


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.block = capture.configuration(CONFIG_D, "config-D")["representation"]

    def test_a_matching_report_passes(self):
        capture.check_report(self.block, trainer_report(self.block))

    def test_a_different_array_is_refused(self):
        for array, key, value in (
            ("p", "fraction_bits", 0),
            ("p", "container_bits", 64),
            ("g", "repr", "dither"),
            ("v", "active", 0),
        ):
            report = trainer_report(self.block)
            report["arrays"][array][key] = value
            with self.subTest(array=array, key=key), self.assertRaisesRegex(
                RuntimeError, f"differs from what the trainer ran: {array}:"
            ):
                capture.check_report(self.block, report)

    def test_a_missing_array_is_refused(self):
        report = trainer_report(self.block)
        del report["arrays"]["m"]
        with self.assertRaisesRegex(RuntimeError, "m: not in the report"):
            capture.check_report(self.block, report)
        with self.assertRaisesRegex(RuntimeError, "has no arrays"):
            capture.check_report(self.block, {"active": 1})


class TrainerReportTests(unittest.TestCase):
    """run_trace against the real binary, on a five-name dataset."""

    def run_one(self, config):
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            (directory / "input.txt").write_text("anna\nbob\ncara\ndora\nelio", encoding="ascii")
            return capture.run_trace(
                STATE_BINARY,
                directory,
                config,
                1,
                directory / "trace.jsonl",
                directory / "report.json",
            )

    def test_the_trainer_runs_the_block_of_config_d(self):
        traced = self.run_one(capture.configuration(CONFIG_D, "config-D"))
        self.assertEqual(traced["argv"][-2:], ["--state-hashes", "<TRACE_JSONL>"])
        self.assertNotIn("--report-json", traced["argv"])

    def test_a_block_the_trainer_did_not_run_is_refused(self):
        # The checker's case: a block recording p=12/16 for a spec the C parser
        # reads as p=0/64. configuration() now refuses that spec, so the block
        # is built by hand here to reach the check against the trainer.
        config = copy.deepcopy(capture.configuration(CONFIG_D, "config-D"))
        config["spec"] = f"p={FULLWIDTH_12}/16,g=6/8,m=24/32,v=30/32"
        with self.assertRaisesRegex(
            RuntimeError, "differs from what the trainer ran: p: .*'fraction_bits': 0, 'container_bits': 64"
        ):
            self.run_one(config)


if __name__ == "__main__":
    unittest.main()
