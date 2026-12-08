"""PROVENANCE.md against the files it pins.

A hash in PROVENANCE.md that no longer matches its file fails here, so a source change
that forgets PROVENANCE.md fails 'make test'. Checked:

  - every 'Full identities' line naming a file of this repository against that file's
    SHA-256, and that every file in src/ has such a line;
  - the short hashes in the source table against those lines, and the precision-ladder
    fp_math.h identity against src/fp_math.h, which PROVENANCE.md calls byte-identical;
  - the reference checkpoint against reference-model-wide.mgw and the Makefile's
    REFERENCE_SHA;
  - the dataset's commit, SHA-256, size and document count against tools/fetch_input.py
    and results/state-oracle.json;
  - the final state hashes quoted for config C and config D against the two captures.

The upstream identities (int-llm, the precision-ladder sources) need those repositories
and are not checked here.
"""

import hashlib
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROVENANCE = ROOT / "PROVENANCE.md"
SHA = re.compile(r"[0-9a-f]{64}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def section(text: str, start: str, end: str) -> str:
    """The text from the line `start` up to the line `end` (exclusive)."""
    first = text.index("\n" + start + "\n")
    last = text.index("\n" + end + "\n", first)
    return text[first:last]


def text_blocks(text: str) -> list[str]:
    return re.findall(r"```text\n(.*?)```", text, re.DOTALL)


def final_hashes(capture: Path) -> list[str]:
    data = json.loads(capture.read_text())
    return [data["stop_after_1"]["events"][-1]["state_hash"],
            data["short_run"]["events"][-1]["state_hash"]]


class ProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = PROVENANCE.read_text(encoding="utf-8")
        identities = text_blocks(section(cls.text, "## Source base", "### What the precision-ladder hop changed"))
        cls.identities = {}
        for line in identities[0].splitlines():
            digest, label = line.split("  ", 1)
            cls.identities[label] = digest

    def test_identities_are_sha256(self):
        self.assertGreaterEqual(len(self.identities), 8)
        for label, digest in self.identities.items():
            self.assertRegex(digest, SHA, label)

    def test_every_local_identity_matches_its_file(self):
        local = {label: digest for label, digest in self.identities.items() if " " not in label}
        self.assertTrue(local)
        for label, digest in local.items():
            with self.subTest(path=label):
                self.assertTrue((ROOT / label).is_file(), f"{label} is quoted but missing")
                self.assertEqual(sha256(ROOT / label), digest,
                                 f"PROVENANCE.md quotes a stale SHA-256 for {label}")

    def test_every_source_file_is_listed(self):
        sources = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "src").iterdir() if p.is_file())
        listed = sorted(label for label in self.identities if label.startswith("src/"))
        self.assertEqual(listed, sources)

    def test_source_table_matches_the_identities(self):
        rows = (
            (r"\| \[`int-llm`\]", "int-llm "),
            (r"\| \[`int-llm-precision-ladder`\]", "precision-ladder src/"),
            (r"\| this repository `src/` \|", "src/"),
        )
        for start, prefix in rows:
            with self.subTest(row=prefix):
                row = re.search("^" + start + r"[^\n]*$", self.text, re.MULTILINE)
                self.assertIsNotNone(row)
                short = re.findall(r"`([0-9a-f]{8})…`", row.group(0))
                self.assertEqual(short, [self.identities[prefix + "fp_math.h"][:8],
                                         self.identities[prefix + "microgpt_int.c"][:8]])

    def test_fp_math_is_the_precision_ladder_copy(self):
        self.assertIn("`src/fp_math.h` is byte-identical to the precision-ladder copy.", self.text)
        self.assertEqual(self.identities["precision-ladder src/fp_math.h"], sha256(ROOT / "src" / "fp_math.h"))

    def test_reference_checkpoint(self):
        block = text_blocks(section(self.text, "## Reference checkpoint", "## Dataset"))
        quoted = block[0].strip()
        self.assertEqual(quoted, sha256(ROOT / "reference-model-wide.mgw"))
        makefile = (ROOT / "Makefile").read_text()
        self.assertIn(f"REFERENCE_SHA := {quoted}\n", makefile)
        self.assertIn(f"`{quoted[:8]}…`", self.text)

    def test_dataset(self):
        part = section(self.text, "## Dataset", "## Rounding-rule compatibility")
        fetch = (ROOT / "tools" / "fetch_input.py").read_text()
        constant = lambda name: re.search(rf"^{name} = (.+)$", fetch, re.MULTILINE).group(1)
        commit = constant("SOURCE_COMMIT").strip('"')
        self.assertIn(f"`{commit}`", part)
        digest, size_line = text_blocks(part)[0].strip().splitlines()
        self.assertEqual(digest, constant("EXPECTED_SHA256").strip('"') + "  input.txt")
        size, documents = re.fullmatch(r"([\d,]+) bytes, ([\d,]+) documents", size_line).groups()
        self.assertEqual(int(size.replace(",", "")), int(constant("EXPECTED_SIZE").replace("_", "")))
        self.assertEqual(int(documents.replace(",", "")), int(constant("EXPECTED_DOCUMENTS").replace("_", "")))
        recorded = json.loads((ROOT / "results" / "state-oracle.json").read_text())["dataset"]
        self.assertEqual((recorded["sha256"], recorded["bytes"], recorded["documents"]),
                         (digest.split()[0], int(size.replace(",", "")), int(documents.replace(",", ""))))

    def test_oracle_hashes(self):
        cases = (
            ("config C", section(self.text, "## Ordered-state oracle contract", "### Config D"),
             ROOT / "results" / "state-oracle.json"),
            ("config D", section(self.text, "### Config D", "### Why the oracle exists"),
             ROOT / "results" / "state-oracle-config-D.json"),
        )
        for name, part, capture in cases:
            with self.subTest(config=name):
                blocks = [b for b in text_blocks(part) if "final state" in b]
                self.assertEqual(len(blocks), 1)
                quoted = [line.split()[0] for line in blocks[0].strip().splitlines()]
                self.assertEqual(quoted, final_hashes(capture),
                                 f"PROVENANCE.md quotes stale final state hashes for {name}")
        why = section(self.text, "### Why the oracle exists", "## Reference checkpoint")
        self.assertEqual(re.findall(r"`([0-9a-f]{16})`", why), final_hashes(cases[0][2]))


if __name__ == "__main__":
    unittest.main()
