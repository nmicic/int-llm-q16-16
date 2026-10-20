#!/usr/bin/env python3
"""Replicate ladder rungs across independent seeds.

A single training run is one chaotic trajectory. Near a precision cliff
the final loss of one run says very little, so every conclusion this
repository publishes has to survive several independent initializations.
This tool reruns a set of rungs over a list of seeds and reports the
spread alongside the seed-42 value the main ladder used.
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

LOSS_RE = re.compile(r"step\s+(\d+)\s*/\s*\d+\s*\|\s*loss\s+(-?[\d.]+)")
SAMPLE_RE = re.compile(r"sample\s+\d+:\s*(\S*)")


def one_run(binary: Path, spec: str, seed: int, timeout: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "m.mgw"
        cmd = [str(binary), "--save", str(model), "--seed", str(seed)]
        if spec:
            cmd += ["--train-state", spec]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=timeout, check=False)
    text = proc.stdout.decode("utf-8", "replace")
    loss = {int(s): float(v) for s, v in LOSS_RE.findall(text)}
    names = SAMPLE_RE.findall(text)
    shaped = sum(1 for n in names
                 if n and n.isalpha() and len(n) >= 2 and len(set(n)) >= 2)
    return {"seed": seed, "ok": proc.returncode == 0,
            "final_loss": loss.get(5000), "name_shaped": shaped}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 1337, 20260826, 99991])
    parser.add_argument("--specs", nargs="+", required=True)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    binary = args.binary.resolve()

    print(f"{'spec':<42} {'median':>8} {'min':>8} {'max':>8} {'spread':>8}  diverged")
    print("-" * 92)
    out = []
    for spec in args.specs:
        runs = [one_run(binary, "" if spec == "none" else spec, s, args.timeout)
                for s in args.seeds]
        values = [r["final_loss"] for r in runs if r["final_loss"] is not None]
        # A run whose final loss exceeds 5.0 has left the basin entirely;
        # the reference converges to 2.5497.
        diverged = sum(1 for v in values if v > 5.0)
        row = {"spec": spec, "runs": runs,
               "median": round(statistics.median(values), 4) if values else None,
               "min": round(min(values), 4) if values else None,
               "max": round(max(values), 4) if values else None,
               "diverged": diverged, "n": len(values)}
        out.append(row)
        print(f"{spec:<42} {row['median']:>8} {row['min']:>8} {row['max']:>8} "
              f"{round(row['max'] - row['min'], 4):>8}  {diverged}/{row['n']}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"seeds": args.seeds, "results": out}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
