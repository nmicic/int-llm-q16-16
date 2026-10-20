#!/usr/bin/env python3
"""Capture the pinned one-step and short-run ordered-state oracle traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path


CONFIG_C = "p=12/16,g=2/8,m=24/32,v=30/32"
DATASET_SHA256 = "0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d"
DATASET_BYTES = 228_145
DATASET_DOCUMENTS = 32_033
DATASET_LF_BYTES = 32_032
SCHEDULE_STEPS = 5_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise RuntimeError(f"{path}:{line_number}: record is not an object")
            records.append(value)
    return records


def expected_stages(stop_after: int) -> list[tuple[str, int]]:
    stages = [
        ("dataset-parsed", 0),
        ("dataset-shuffled", 0),
        ("initialized", 0),
    ]
    for step in range(1, stop_after + 1):
        stages.extend(
            (
                ("forward-loss", step),
                ("backward-gradient", step),
                ("adam-update", step),
            )
        )
    stages.append(("run-complete", stop_after))
    return stages


def run_trace(binary: Path, root: Path, stop_after: int, output: Path) -> dict[str, object]:
    argv = [
        str(binary),
        "--train-state",
        CONFIG_C,
        "--stop-after",
        str(stop_after),
        "--state-hashes",
        str(output),
    ]
    result = subprocess.run(
        argv,
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"oracle failed ({result.returncode})\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    if f"/ {SCHEDULE_STEPS:4d} |" not in result.stdout:
        raise RuntimeError("short run did not retain the 5,000-step schedule denominator")

    records = read_jsonl(output)
    if not records or records[0].get("type") != "metadata":
        raise RuntimeError("trace is missing its metadata record")
    metadata = records[0]
    if metadata.get("schedule_steps") != SCHEDULE_STEPS:
        raise RuntimeError("trace changed the schedule denominator")
    if metadata.get("stop_after") != stop_after:
        raise RuntimeError("trace metadata has the wrong stop_after")
    if metadata.get("train_state") != CONFIG_C:
        raise RuntimeError("trace metadata has the wrong training-state configuration")

    events = records[1:]
    observed = [(event.get("stage"), event.get("step")) for event in events]
    expected = expected_stages(stop_after)
    if observed != expected:
        raise RuntimeError(f"event order mismatch\nexpected={expected}\nobserved={observed}")
    for ordinal, event in enumerate(events):
        if event.get("type") != "event" or event.get("ordinal") != ordinal:
            raise RuntimeError(f"bad event ordinal/type at index {ordinal}")

    return {
        "stop_after": stop_after,
        "argv": [
            "gpt_train_state",
            "--train-state",
            CONFIG_C,
            "--stop-after",
            str(stop_after),
            "--state-hashes",
            "<TRACE_JSONL>",
        ],
        "stdout_sha256": hashlib.sha256(result.stdout.encode()).hexdigest(),
        "events": events,
    }


def atomic_write(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=Path("gpt_train_state"))
    parser.add_argument("--input", type=Path, default=Path("input.txt"))
    parser.add_argument("--short-steps", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = Path.cwd()
    binary = args.binary if args.binary.is_absolute() else (root / args.binary)
    dataset = args.input if args.input.is_absolute() else (root / args.input)
    if not 20 <= args.short_steps <= 100:
        parser.error("--short-steps must be in [20,100]")
    data = dataset.read_bytes()
    if len(data) != DATASET_BYTES or sha256(dataset) != DATASET_SHA256:
        raise RuntimeError("input.txt does not match the pinned dataset")
    if data.count(b"\n") != DATASET_LF_BYTES or data.endswith(b"\n"):
        raise RuntimeError("input.txt line-ending contract mismatch")
    if DATASET_LF_BYTES + 1 != DATASET_DOCUMENTS:
        raise RuntimeError("internal dataset document-count contract mismatch")

    with tempfile.TemporaryDirectory(prefix="state-oracle-") as temp:
        temporary = Path(temp)
        one = run_trace(binary.resolve(), root, 1, temporary / "one.jsonl")
        short = run_trace(
            binary.resolve(), root, args.short_steps, temporary / "short.jsonl"
        )

    one_events = one["events"]
    short_events = short["events"]
    assert isinstance(one_events, list) and isinstance(short_events, list)
    # Dataset, initialization, and the first step must be identical regardless
    # of where execution later stops. The one-step run-complete state must equal
    # the first Adam-update state in the longer run.
    if one_events[:6] != short_events[:6]:
        raise RuntimeError("stop_after changed state before the first update")
    if one_events[6]["state_hash"] != short_events[5]["state_hash"]:
        raise RuntimeError("stop_after=1 completion does not match step-1 state")

    payload: dict[str, object] = {
        "schema": "int-llm-q16-16/state-oracle-contract/v1",
        "oracle_hash_schema": "int-llm-q16-16/training-state-hash/v1",
        "configuration": {
            "name": "config-C",
            "spec": CONFIG_C,
            "representation": {
                "p": {"fraction_bits": 12, "container_bits": 16, "repr": "linear"},
                "g": {"fraction_bits": 2, "container_bits": 8, "repr": "linear"},
                "m": {"fraction_bits": 24, "container_bits": 32, "repr": "linear"},
                "v": {"fraction_bits": 30, "container_bits": 32, "repr": "linear"},
            },
        },
        "schedule_steps": SCHEDULE_STEPS,
        "short_run_steps": args.short_steps,
        "dataset": {
            "path": "input.txt",
            "sha256": DATASET_SHA256,
            "bytes": DATASET_BYTES,
            "documents": DATASET_DOCUMENTS,
            "lf_bytes": DATASET_LF_BYTES,
            "final_lf": False,
        },
        "stop_after_1": one,
        "short_run": short,
    }
    atomic_write(args.output, payload)
    print(f"STATE_ORACLE_CAPTURE=PASS path={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
