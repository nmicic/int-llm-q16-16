#!/usr/bin/env python3
"""Training-state precision ladder for MicroGPT.

Runs the full 5,000-step schedule once per rung, each time with a
different stored-width configuration for the four training arrays, and
records what the run produced. A rung is a `--train-state` spec string;
see src/train_state.h for the grammar.

Unlike the weight ladder in int-llm-precision-ladder, this sweep cannot
compare against the reference by hash. Rounding training state changes
the optimizer trajectory, so by step 5,000 the model is genuinely
different rather than approximately equal. The gate is therefore
behavioural: does the run converge to a comparable loss and still emit
name-shaped samples.
"""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

LOSS_RE = re.compile(r"step\s+(\d+)\s*/\s*(\d+)\s*\|\s*loss\s+(-?[\d.]+)")
SAMPLE_RE = re.compile(r"sample\s+\d+:\s*(\S*)")
CHECKPOINTS = (1, 100, 1000, 2500, 5000)
ARRAYS = ("p", "g", "m", "v")


class LadderError(RuntimeError):
    pass


def run_rung(binary: Path, spec: str, timeout: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "candidate.mgw"
        report = Path(tmp) / "report.json"
        cmd = [str(binary), "--save", str(model), "--report-json", str(report)]
        if spec:
            cmd += ["--train-state", spec]
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=timeout, check=False,
        )
        text = proc.stdout.decode("utf-8", "replace")
        if proc.returncode != 0:
            raise LadderError(f"rung {spec!r} exited {proc.returncode}\n{text[-2000:]}")
        blob = model.read_bytes()
        instrumentation = json.loads(report.read_text())
    return {"stdout": text, "sha256": hashlib.sha256(blob).hexdigest(),
            "bytes": len(blob), "instrumentation": instrumentation}


def losses(text: str) -> dict[int, float]:
    seen = {}
    for step, _total, value in LOSS_RE.findall(text):
        seen[int(step)] = float(value)
    return seen


def samples(text: str) -> list[str]:
    return SAMPLE_RE.findall(text)


def name_shaped(names: list[str]) -> int:
    """Count samples that look like names: nonempty, alphabetic, and not a
    run of repeated characters. Deliberately crude — it separates
    converged runs from divergent noise, and nothing finer."""
    good = 0
    for name in names:
        if not name or not name.isalpha() or len(name) < 2:
            continue
        if len(set(name)) < 2:
            continue
        good += 1
    return good


def stored_bytes(spec_arrays: dict, num_params: int = 14272) -> int:
    total = 0
    for key in ARRAYS:
        width = spec_arrays[key]["container_bits"] if spec_arrays[key]["active"] else 64
        total += num_params * width // 8
    return total


def evaluate(result: dict, reference: dict, tolerance: float) -> dict:
    text = result["stdout"]
    loss = losses(text)
    names = samples(text)
    final = loss.get(5000)
    shaped = name_shaped(names)
    instr = result["instrumentation"]
    arrays = instr["arrays"]

    diverged = final is None or final != final or final > reference["final_loss"] + tolerance
    row = {
        "spec": result["spec"],
        "final_loss": final,
        "loss_delta": None if final is None else round(final - reference["final_loss"], 4),
        "denom_zero": instr["denom_zero"],
        "name_shaped": shaped,
        "matches_reference_sha": result["sha256"] == reference["sha256"],
        "stored_bytes": stored_bytes(arrays),
        "verdict": "FAIL" if diverged or shaped < 18 else "PASS",
        "sha256": result["sha256"],
        "samples": " ".join(names),
    }
    for step in CHECKPOINTS:
        row[f"loss_{step}"] = loss.get(step)
    for key in ARRAYS:
        entry = arrays[key]
        row[f"{key}_bits"] = entry["fraction_bits"] if entry["active"] else 48
        row[f"{key}_container"] = entry["container_bits"] if entry["active"] else 64
        row[f"{key}_repr"] = entry["repr"]
        row[f"{key}_saturations"] = entry["saturations"]
        row[f"{key}_underflows"] = entry["underflows"]
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True,
                        help="pinned Q16.48 training output, for identity check")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=0.60,
                        help="permitted final-loss excess over the reference")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    # Path() strips a leading "./", which leaves a bare name that exec
    # will look for on PATH rather than in the working directory.
    binary = args.binary.resolve()
    plan = json.loads(args.plan.read_text())
    rungs = plan["rungs"]

    # The unrounded run is both the comparison point and the control: it
    # must reproduce the pinned checkpoint exactly.
    control = run_rung(binary, "", args.timeout)
    control["spec"] = "(none)"
    expected_sha = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    if control["sha256"] != expected_sha:
        raise LadderError(
            "control run did not reproduce the pinned checkpoint\n"
            f"  expected {expected_sha}\n  got      {control['sha256']}"
        )
    reference = {"final_loss": losses(control["stdout"])[5000], "sha256": expected_sha}
    print(f"control: PASS sha={expected_sha[:16]} final_loss={reference['final_loss']}")

    rows = []
    for rung in rungs:
        spec = rung["spec"]
        result = run_rung(binary, spec, args.timeout)
        result["spec"] = spec
        row = evaluate(result, reference, args.tolerance)
        row["label"] = rung.get("label", "")
        row["note"] = rung.get("note", "")
        rows.append(row)
        print(f"{row['verdict']:<4} {spec:<34} loss={row['final_loss']:<9} "
              f"names={row['name_shaped']}/20 bytes={row['stored_bytes']:,}")

    fields = ["label", "spec", "verdict", "final_loss", "loss_delta", "stored_bytes",
              "name_shaped", "denom_zero", "matches_reference_sha"]
    fields += [f"loss_{s}" for s in CHECKPOINTS]
    for key in ARRAYS:
        fields += [f"{key}_bits", f"{key}_container", f"{key}_repr",
                   f"{key}_saturations", f"{key}_underflows"]
    fields += ["sha256", "samples", "note"]

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    args.json.write_text(json.dumps(
        {"reference": reference, "tolerance": args.tolerance, "rungs": rows}, indent=2) + "\n")

    passed = sum(1 for r in rows if r["verdict"] == "PASS")
    print(f"\n{passed}/{len(rows)} rungs passed -> {args.csv}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except LadderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
