#!/usr/bin/env python3
"""Capture the pinned one-step and short-run ordered-state oracle traces.

A capture pins one named training state. --spec gives the state as a
--train-state string and --name its label; without them the tool captures
config C into the file committed as results/state-oracle.json. The
'configuration' block of the capture is derived from the spec: fraction bits,
container bits and the representation of each of the four arrays.

The spec must name all four arrays (p, g, m, v), each rounded to nearest
(linear). A ':dither' array is refused: its draws depend on the dither seed,
which neither the state hash nor the trace metadata records, so such a capture
could not be checked. Any other representation is refused because the v1
contract describes linear arrays only. Numbers must be ASCII digits, and the
spec must be shorter than 256 bytes: the trainer copies it into a 256-byte
buffer and would silently drop the rest.

The block is also checked against what the trainer actually ran. Each traced
run is given --report-json, a temporary file in which the trainer reports the
fraction bits, container bits and representation of every array it set up;
the capture is refused if any array differs from the block. --report-json
only writes that file at the end of the run and changes neither stdout nor the
trace, so it is left out of the recorded argv.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path


CONFIG_C = "p=12/16,g=2/8,m=24/32,v=30/32"
CONFIG_C_NAME = "config-C"
ARRAYS = ("p", "g", "m", "v")
# One field of a --train-state spec as src/train_state.h reads it:
# ARRAY=F, ARRAY=F/W or either with :REPR. Without /W the container is 64 bits.
# ASCII only: Python's \d also matches other digits, which the C strtol reads
# as no number at all.
FIELD_RE = re.compile(r"([a-z])=([0-9]+)(?:/([0-9]+))?(?::([A-Za-z0-9_]+))?")
# src/train_state.h copies the spec into char buf[256] with snprintf.
SPEC_BUFFER_BYTES = 256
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


def configuration(spec: str, name: str) -> dict[str, object]:
    """The 'configuration' block of a capture, derived from a --train-state spec."""
    if not name:
        raise ValueError("the state needs a name")
    if len(spec.encode("utf-8")) >= SPEC_BUFFER_BYTES:
        raise ValueError(
            f"the spec is {len(spec.encode('utf-8'))} bytes long: the trainer copies it into a "
            f"{SPEC_BUFFER_BYTES}-byte buffer and would silently drop the rest"
        )
    representation: dict[str, dict[str, object]] = {}
    for field in spec.split(","):
        match = FIELD_RE.fullmatch(field)
        if not match:
            raise ValueError(f"bad field {field!r} in {spec!r}: expected ARRAY=F/W")
        array, fraction, container, repr_ = match.groups()
        if array not in ARRAYS:
            raise ValueError(f"unknown array {array!r} in {spec!r}: expected one of p, g, m, v")
        if array in representation:
            raise ValueError(f"array {array!r} appears twice in {spec!r}")
        if repr_ == "dither":
            raise ValueError(
                f"{field!r} is dithered: the dither seed is in neither the state hash "
                "nor the trace metadata, so the capture could not be checked"
            )
        if repr_ is not None:
            raise ValueError(f"{field!r}: the v1 contract records linear arrays only")
        fraction_bits = int(fraction)
        container_bits = 64 if container is None else int(container)
        if not 0 <= fraction_bits <= 48 or not 2 <= container_bits <= 64:
            raise ValueError(f"{field!r} is out of range (F in [0,48], W in [2,64])")
        representation[array] = {
            "fraction_bits": fraction_bits,
            "container_bits": container_bits,
            "repr": "linear",
        }
    missing = [array for array in ARRAYS if array not in representation]
    if missing:
        raise ValueError(f"{spec!r} does not set {', '.join(missing)}: a capture needs all four arrays")
    return {
        "name": name,
        "spec": spec,
        "representation": {array: representation[array] for array in ARRAYS},
    }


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


def check_report(representation: dict[str, dict[str, object]], report: object) -> None:
    """Refuse unless the trainer's --report-json shows the arrays of the block.

    Every array must be active (set by the spec) with the block's fraction
    bits, container bits and representation.
    """
    arrays = report.get("arrays") if isinstance(report, dict) else None
    if not isinstance(arrays, dict):
        raise RuntimeError("the trainer's report has no arrays")
    differences = []
    for array in ARRAYS:
        ran = arrays.get(array)
        if not isinstance(ran, dict):
            differences.append(f"{array}: not in the report")
            continue
        observed = {key: ran.get(key) for key in ("active", "fraction_bits", "container_bits", "repr")}
        derived = {"active": 1, **representation[array]}
        if observed != derived:
            differences.append(f"{array}: the block says {derived}, the trainer ran {observed}")
    if differences:
        raise RuntimeError(
            "the configuration block differs from what the trainer ran: " + "; ".join(differences)
        )


def run_trace(
    binary: Path,
    root: Path,
    config: dict[str, object],
    stop_after: int,
    output: Path,
    report: Path,
) -> dict[str, object]:
    spec = config["spec"]
    representation = config["representation"]
    assert isinstance(spec, str) and isinstance(representation, dict)
    argv = [
        str(binary),
        "--train-state",
        spec,
        "--stop-after",
        str(stop_after),
        "--state-hashes",
        str(output),
        "--report-json",
        str(report),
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
    if metadata.get("train_state") != spec:
        raise RuntimeError("trace metadata has the wrong training-state configuration")
    try:
        ran = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read the trainer's report {report}: {exc}") from exc
    check_report(representation, ran)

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
            spec,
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
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--binary", type=Path, default=Path("gpt_train_state"))
    parser.add_argument("--spec", default=CONFIG_C, help="the --train-state to pin (default: config C)")
    parser.add_argument("--name", default=CONFIG_C_NAME, help="its label in the capture (default: config-C)")
    parser.add_argument("--input", type=Path, default=Path("input.txt"))
    parser.add_argument("--short-steps", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = Path.cwd()
    binary = args.binary if args.binary.is_absolute() else (root / args.binary)
    dataset = args.input if args.input.is_absolute() else (root / args.input)
    if not 20 <= args.short_steps <= 100:
        parser.error("--short-steps must be in [20,100]")
    try:
        config = configuration(args.spec, args.name)
    except ValueError as exc:
        parser.error(str(exc))
    data = dataset.read_bytes()
    if len(data) != DATASET_BYTES or sha256(dataset) != DATASET_SHA256:
        raise RuntimeError("input.txt does not match the pinned dataset")
    if data.count(b"\n") != DATASET_LF_BYTES or data.endswith(b"\n"):
        raise RuntimeError("input.txt line-ending contract mismatch")
    if DATASET_LF_BYTES + 1 != DATASET_DOCUMENTS:
        raise RuntimeError("internal dataset document-count contract mismatch")

    with tempfile.TemporaryDirectory(prefix="state-oracle-") as temp:
        temporary = Path(temp)
        one = run_trace(
            binary.resolve(), root, config, 1, temporary / "one.jsonl", temporary / "one.report.json"
        )
        short = run_trace(
            binary.resolve(),
            root,
            config,
            args.short_steps,
            temporary / "short.jsonl",
            temporary / "short.report.json",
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
        "configuration": config,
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
