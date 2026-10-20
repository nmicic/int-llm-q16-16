#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Fetch and verify the pinned training dataset without overwriting files."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "988aa59e4d8fefa526d06f3b453ad116258398d4"
SOURCE_URL = (
    "https://raw.githubusercontent.com/karpathy/makemore/"
    f"{SOURCE_COMMIT}/names.txt"
)
EXPECTED_SIZE = 228_145
EXPECTED_SHA256 = "0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d"
EXPECTED_LF = 32_032
EXPECTED_DOCUMENTS = 32_033


def verify(data: bytes) -> None:
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != EXPECTED_SIZE:
        raise ValueError(f"size {len(data)}, expected {EXPECTED_SIZE}")
    if digest != EXPECTED_SHA256:
        raise ValueError(f"SHA-256 {digest}, expected {EXPECTED_SHA256}")
    if data.count(b"\n") != EXPECTED_LF:
        raise ValueError("line-feed count mismatch")
    if data.endswith(b"\n"):
        raise ValueError("final document must not be LF-terminated")
    if data.count(b"\n") + 1 != EXPECTED_DOCUMENTS:
        raise ValueError("document count mismatch")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "input.txt")
    args = parser.parse_args()
    output = args.output.resolve()

    if output.exists():
        verify(output.read_bytes())
        print(f"dataset=PASS existing={output}")
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        SOURCE_URL,
        headers={"User-Agent": "int-llm-q16-16-dataset-fetch/1"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        data = response.read(EXPECTED_SIZE + 1)
    verify(data)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", dir=output.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, output)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise

    print(f"dataset=PASS sha256={EXPECTED_SHA256} path={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
