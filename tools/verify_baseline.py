#!/usr/bin/env python3
"""Control gate: prove the instrumentation changed nothing.

Every binary given here runs the unmodified 5,000-step schedule and must
emit a checkpoint byte-identical to the pinned upstream training output.
Two binaries are checked for two different claims:

  gpt_train_baseline  built without -DMGPT_TRAIN_STATE, so the hook
                      macros are the identity. Proves the source edits
                      to microgpt_int.c are inert.

  gpt_train_state     built with the hooks live but given no rung spec.
                      Proves the quantizer machinery is inert when every
                      array is left in Q16.48.

If either fails, no ladder result from this repository is meaningful.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

LOSS_RE = re.compile(r"step\s+(\d+)\s*/\s*\d+\s*\|\s*loss\s+(-?[\d.]+)")
SAMPLE_RE = re.compile(r"sample\s+\d+:\s*(\S*)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binaries", type=Path, nargs="+", required=True)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    results, failures = [], 0
    for binary in (b.resolve() for b in args.binaries):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "control.mgw"
            proc = subprocess.run(
                [str(binary), "--save", str(model)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=args.timeout, check=False,
            )
            text = proc.stdout.decode("utf-8", "replace")
            if proc.returncode != 0:
                print(f"FAIL {binary}: exited {proc.returncode}")
                failures += 1
                continue
            digest = hashlib.sha256(model.read_bytes()).hexdigest()

        loss = {int(s): float(v) for s, v in LOSS_RE.findall(text)}
        names = SAMPLE_RE.findall(text)
        ok = digest == args.expected_sha
        failures += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'} {binary.name:<22} sha={digest[:32]} "
              f"final_loss={loss.get(5000)}")
        if not ok:
            print(f"     expected {args.expected_sha}")
        results.append({"binary": binary.name, "sha256": digest, "ok": ok,
                        "final_loss": loss.get(5000),
                        "loss_trajectory": {str(k): loss[k] for k in
                                            (1, 100, 1000, 2500, 5000) if k in loss},
                        "samples": names})

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(
            {"expected_sha256": args.expected_sha, "binaries": results,
             "verdict": "PASS" if failures == 0 else "FAIL"}, indent=2) + "\n")

    print("baseline=" + ("PASS" if failures == 0 else "FAIL"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
