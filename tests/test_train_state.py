"""Unit tests for the training-state quantizer.

The C rounding rule must match round_q1648() in int-llm-precision-ladder
so that weight-ladder and state-ladder numbers are directly comparable.
These tests compile a small harness against src/train_state.h and check
it against an independent Python implementation of the same rule.
"""

import ctypes
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FP_PRECISION = 48
INT64_MIN, INT64_MAX = -(2**63), 2**63 - 1

HARNESS = r"""
#include "train_state.h"
int64_t probe_round(int64_t v, int dropped) { return trs_round_grid(v, dropped); }
int64_t probe_isqrt(int64_t v)              { return trs_isqrt_fixed(v); }
int      probe_config(const char *spec)     { return trs_configure(spec); }
int64_t probe_store(int which, int64_t v)   { return trs_store(which, v); }
uint64_t probe_underflows(int which)        { return trs_state.a[which].underflows; }
uint64_t probe_saturations(int which)       { return trs_state.a[which].saturations; }
void     probe_seed(uint64_t seed)          { trs_state.dither_seed = seed; }
"""


def reference_round(value: int, fraction_bits: int) -> int:
    """Independent implementation of the ladder's rounding rule."""
    dropped = FP_PRECISION - fraction_bits
    if dropped == 0:
        return value
    quantum = 1 << dropped
    half = quantum >> 1
    magnitude = -value if value < 0 else value
    rounded = ((magnitude + half) // quantum) * quantum
    return -rounded if value < 0 else rounded


class QuantizerTest(unittest.TestCase):
    lib = None

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        src = Path(cls.tmp.name) / "harness.c"
        lib = Path(cls.tmp.name) / "harness.so"
        src.write_text(HARNESS)
        subprocess.run(
            [os_cc(), "-shared", "-fPIC", "-O1", "-std=c11", "-fwrapv",
             f"-I{ROOT / 'src'}", "-DMGPT_TRAIN_STATE", "-o", str(lib), str(src)],
            check=True,
        )
        cls.lib = ctypes.CDLL(str(lib))
        for name, argtypes in (
            ("probe_round", [ctypes.c_int64, ctypes.c_int]),
            ("probe_isqrt", [ctypes.c_int64]),
            ("probe_store", [ctypes.c_int, ctypes.c_int64]),
        ):
            getattr(cls.lib, name).argtypes = argtypes
            getattr(cls.lib, name).restype = ctypes.c_int64
        cls.lib.probe_config.argtypes = [ctypes.c_char_p]
        cls.lib.probe_config.restype = ctypes.c_int
        for name in ("probe_underflows", "probe_saturations"):
            getattr(cls.lib, name).argtypes = [ctypes.c_int]
            getattr(cls.lib, name).restype = ctypes.c_uint64
        cls.lib.probe_seed.argtypes = [ctypes.c_uint64]
        cls.lib.probe_seed.restype = None

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_rounding_matches_ladder_rule(self):
        rng = random.Random(20260826)
        values = [0, 1, -1, 2**47, -(2**47), INT64_MAX // 2, INT64_MIN // 2]
        values += [rng.randrange(-(2**60), 2**60) for _ in range(4000)]
        for value in values:
            for fraction_bits in (48, 44, 40, 32, 24, 16, 12, 8, 0):
                dropped = FP_PRECISION - fraction_bits
                self.assertEqual(
                    self.lib.probe_round(value, dropped),
                    reference_round(value, fraction_bits),
                    f"value={value} fraction_bits={fraction_bits}",
                )

    def test_halfway_rounds_away_from_zero(self):
        quantum = 1 << 36           # F12
        self.assertEqual(self.lib.probe_round(quantum // 2, 36), quantum)
        self.assertEqual(self.lib.probe_round(-(quantum // 2), 36), -quantum)

    def test_isqrt_is_exact_floor(self):
        for real in (0, 1, 2, 3, 4, 9, 16):
            value = real << FP_PRECISION
            got = self.lib.probe_isqrt(value)
            want = isqrt_shifted(value)
            self.assertEqual(got, want, f"value={value}")
        rng = random.Random(7)
        for _ in range(500):
            value = rng.randrange(0, 2**52)
            self.assertEqual(self.lib.probe_isqrt(value), isqrt_shifted(value))

    def test_inactive_arrays_pass_through(self):
        self.assertEqual(self.lib.probe_config(b""), 0)
        for which in range(4):
            self.assertEqual(self.lib.probe_store(which, 123456789), 123456789)

    def test_container_saturation_is_counted(self):
        self.assertEqual(self.lib.probe_config(b"p=0/8"), 0)
        # F0 with an 8-bit container: codes clamp at +/-127 whole units.
        self.lib.probe_store(0, 1000 << FP_PRECISION)
        self.assertEqual(self.lib.probe_saturations(0), 1)

    def test_underflow_is_counted(self):
        self.assertEqual(self.lib.probe_config(b"v=12"), 0)
        self.assertEqual(self.lib.probe_store(3, 1), 0)   # far below the F12 quantum
        self.assertEqual(self.lib.probe_underflows(3), 1)

    def dithered(self, value, count, seed=7):
        self.assertEqual(self.lib.probe_config(b"p=8:dither"), 0)
        self.lib.probe_seed(seed)
        return [self.lib.probe_store(0, value) for _ in range(count)]

    def test_dither_keeps_the_mean_and_stays_on_the_grid(self):
        quantum = 1 << (FP_PRECISION - 8)
        for value in (quantum // 10, -quantum // 10, 5 * quantum + quantum // 3, -(3 * quantum + 1)):
            floor = (value // quantum) * quantum
            stored = self.dithered(value, 20000)
            self.assertLessEqual(set(stored), {floor, floor + quantum})
            # Three standard errors of the mean are at most 0.011 quanta here.
            self.assertLess(abs(sum(stored) / len(stored) - value), 0.02 * quantum)

    def test_dither_leaves_grid_values_alone(self):
        quantum = 1 << (FP_PRECISION - 8)
        for value in (0, quantum, -quantum, 123 * quantum):
            self.assertEqual(set(self.dithered(value, 100)), {value})

    def test_dither_repeats_for_a_seed_and_differs_between_seeds(self):
        value = (1 << (FP_PRECISION - 8)) // 2
        self.assertEqual(self.dithered(value, 500), self.dithered(value, 500))
        self.assertNotEqual(self.dithered(value, 500), self.dithered(value, 500, seed=8))

    def test_bad_spec_is_rejected(self):
        for spec in (b"z=12", b"p", b"p=99", b"p=12/1", b"p=12:cube"):
            self.assertEqual(self.lib.probe_config(spec), -1, spec)


def isqrt_shifted(value: int) -> int:
    import math
    return math.isqrt(value << FP_PRECISION)


def os_cc() -> str:
    import os
    return os.environ.get("CC", "cc")


if __name__ == "__main__":
    unittest.main()
