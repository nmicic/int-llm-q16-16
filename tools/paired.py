#!/usr/bin/env python3
"""Paired held-out loss differences per seed between training states.

Reads one or more JSON files written by tools/run_weight_view.py and pairs the
runs by seed. For each state A it reports A's held-out loss minus the loss of a
state B on the same seed, over every seed that has both:

  mean, median, minimum and maximum of the differences;
  on how many seeds A is better (lower loss), worse (higher) or equal;
  the paired t value, mean / (sd / sqrt(n)), with sd the sample standard
  deviation of the differences (none when n < 2 or sd = 0).

By default every whole training state in the files (route 'spec') is compared
with --baseline, which is the full-width run of the same seed unless given.
--state replaces that list; --pair A B adds one comparison, A minus B.

It also reports the held-out loss itself (n, mean, median, minimum, maximum
over the seeds) of every state that takes part in a comparison: over all
files, and in the JSON also over the seeds of each file on its own.

A state is named as in the files:

  full           the full-width run of the seed (route 'full')
  SPEC           a whole --train-state, e.g. p=12/16,g=6/8,m=24/32,v=30/32
  ROUTE:VIEW     any other route, e.g. dither:6/8, view@0:12/16,
                 factors:--backward-signal 8

The files may share seeds. A state that appears twice for one seed must have
the same loss both times, or the tool stops.

usage: paired.py FILE [FILE ...] [--baseline B] [--state A ...] [--pair A B ...] [--json OUT]
"""

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path


def state_name(row: dict) -> str:
    if row["route"] == "full":
        return "full"
    if row["route"] == "spec":
        return row["view"]
    return f"{row['route']}:{row['view']}"


def load(paths: list) -> tuple:
    """Loss per state and seed over all files and per file, the seed order, and the spec order."""
    losses, per_file, seeds, specs = {}, {}, [], []
    for path in paths:
        mine = per_file.setdefault(str(path), {})
        for row in json.loads(Path(path).read_text())["rows"]:
            if "loss" not in row:
                continue
            name, seed = state_name(row), row["seed"]
            known = losses.setdefault(name, {})
            if seed in known and known[seed] != row["loss"]:
                raise SystemExit(f"{path}: {name} at seed {seed} has loss {row['loss']}, "
                                 f"another file has {known[seed]}")
            known[seed] = row["loss"]
            mine.setdefault(name, {})[seed] = row["loss"]
            if seed not in seeds:
                seeds.append(seed)
            if row["route"] == "spec" and name not in specs:
                specs.append(name)
    return losses, per_file, seeds, specs


def compare(losses: dict, seeds: list, a: str, b: str) -> dict:
    for name in (a, b):
        if name not in losses:
            raise SystemExit(f"no state {name!r} in the files")
    common = [s for s in seeds if s in losses[a] and s in losses[b]]
    if not common:
        raise SystemExit(f"{a!r} and {b!r} share no seed")
    diff = [round(losses[a][s] - losses[b][s], 6) for s in common]
    n = len(diff)
    mean = statistics.mean(diff)
    sd = statistics.stdev(diff) if n > 1 else None
    t = mean / (sd / math.sqrt(n)) if sd else None
    return {"state": a, "minus": b, "n": n, "seeds": common, "differences": diff,
            "mean": round(mean, 6), "median": round(statistics.median(diff), 6),
            "sd": None if sd is None else round(sd, 6), "min": min(diff), "max": max(diff),
            "better": sum(d < 0 for d in diff), "worse": sum(d > 0 for d in diff),
            "equal": sum(d == 0 for d in diff), "t": None if t is None else round(t, 3)}


def summary(values: list) -> dict:
    return {"n": len(values), "mean": round(statistics.mean(values), 6),
            "median": round(statistics.median(values), 6), "min": min(values), "max": max(values)}


def level(losses: dict, per_file: dict, seeds: list, name: str) -> dict:
    row = {"state": name, **summary([losses[name][s] for s in seeds if s in losses[name]])}
    row["by_file"] = [{"path": path, **summary([states[name][s] for s in seeds if s in states[name]])}
                      for path, states in per_file.items() if name in states]
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path, help="JSON files of tools/run_weight_view.py")
    parser.add_argument("--baseline", default="full", help="state B of the default comparisons (default: full)")
    parser.add_argument("--state", action="append", help="a state A to compare with --baseline; repeat")
    parser.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"),
                        help="one more comparison, A minus B; repeat")
    parser.add_argument("--json", type=Path, help="write the table and the per-seed differences here")
    args = parser.parse_args()

    losses, per_file, seeds, specs = load(args.files)
    states = args.state or [s for s in specs if s != args.baseline]
    pairs = [(a, args.baseline) for a in states] + [tuple(p) for p in args.pair]
    rows = [compare(losses, seeds, a, b) for a, b in pairs]
    named = list(dict.fromkeys([args.baseline] + [name for pair in pairs for name in pair]))
    levels = [level(losses, per_file, seeds, name) for name in named]

    def number(value, digits):
        return "-" if value is None else f"{value:+.{digits}f}"

    print("held-out loss")
    print(f"{'state':<46} {'n':>3} {'mean':>8} {'median':>8} {'min':>8} {'max':>8}")
    for r in levels:
        print(f"{r['state']:<46} {r['n']:>3} {r['mean']:>8.4f} {r['median']:>8.4f} {r['min']:>8.4f} {r['max']:>8.4f}")
    print()
    print("held-out loss of A minus that of B on the same seed")
    print(f"{'A':<46} {'B':<46} {'n':>3} {'mean':>8} {'median':>8} {'min':>8} {'max':>8} "
          f"{'better':>6} {'worse':>6} {'t':>7}")
    for r in rows:
        print(f"{r['state']:<46} {r['minus']:<46} {r['n']:>3} {number(r['mean'], 4):>8} "
              f"{number(r['median'], 4):>8} {number(r['min'], 4):>8} {number(r['max'], 4):>8} "
              f"{r['better']:>6} {r['worse']:>6} {number(r['t'], 2):>7}")
    if args.json:
        files = [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in args.files]
        args.json.write_text(json.dumps({"files": files, "baseline": args.baseline, "levels": levels, "rows": rows},
                                              indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
