#!/usr/bin/env python3
"""Compare ways of putting MicroGPT's weights on a narrow grid.

For every grid F/W and seed, this reports the mean loss of a model whose
weights lie on that grid, over documents the training pass never visited:

  rounded   train at full width, round the finished weights once
  view@N    keep full-width parameters, but from step N on run forward and
            backward on their rounding (--weight-view, --weight-view-from);
            deploy the rounded weights. N = 0 trains through the grid from the
            first step, a later N fine-tunes a model trained at full width
  stored    keep the parameters themselves on the grid, rounded to the nearest
            code after every update (--train-state p=F/W)
  dither    the same, rounded up or down at random so that the stored value is
            right on average (--train-state p=F/W:dither)

`stored` and `dither` are native: the trainer never holds a wider parameter, so
its output already is the deployed model. The second table counts how many
parameters a final rounding to the grid would change, which is zero for them.

--spec adds whole training states, scored the same way. The default list is
config C, its gradient array alone, and both with the gradient dithered; then
config C with dithered parameters, in two bytes and in one.

--factors adds runs with narrow factors in the matrix products: the vector a
linear layer reads in the forward pass (--forward-activation BITS) and the
vector its backward step receives (--backward-signal BITS), each cut to BITS
bits on one power-of-two scale per vector. The default list tries each alone
and then both together with the dithered config C.

The full-width model of the same seed is the reference, and every cell is a
loss difference from it. `rounded` and the reference come from the same run,
so their difference is the cost of rounding alone.

The ladder in RESULTS.md scores the loss of training step 5,000, one document.
This tool averages over --eval documents instead, because the differences
between the routes are smaller than the step-to-step noise.
"""

import argparse
import concurrent.futures
import hashlib
import json
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

EVAL_RE = re.compile(r"^eval view=(\S+) docs=\d+:\d+ loss=(-?[\d.]+) clamped=(\d+)(?: changed=(\d+))?", re.M)
CONFIG_C = "p=12/16,g=2/8,m=24/32,v=30/32"
DITHERED_C = "p=12/16:dither,g=2/8:dither,m=24/32,v=30/32"
FACTORS = ["--backward-signal 8", "--backward-signal 6", "--backward-signal 4", "--backward-signal 8:nearest",
           "--forward-activation 16", "--forward-activation 8", "--forward-activation 6", "--forward-activation 4",
           f"--train-state {DITHERED_C} --backward-signal 8 --forward-activation 16",
           f"--train-state {DITHERED_C} --backward-signal 8 --forward-activation 8"]


def run(binary: Path, seed: int, options: list, timeout: int) -> dict:
    cmd = [str(binary), "--seed", str(seed)] + options
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=timeout, check=False)
    if proc.returncode != 0:
        return {}
    return {view: {"loss": float(loss), "clamped": int(clamped), "changed": int(changed or 0)}
            for view, loss, clamped, changed in EVAL_RE.findall(proc.stdout.decode("utf-8", "replace"))}


def control(binary: Path, expected: str, timeout: int) -> bool:
    """A view that drops no bits must leave the pinned checkpoint unchanged."""
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "m.mgw"
        subprocess.run([str(binary), "--weight-view", "48", "--save", str(model)],
                       stdout=subprocess.DEVNULL, timeout=timeout, check=True)
        return hashlib.sha256(model.read_bytes()).hexdigest() == expected


def parameter_grid(spec: str):
    """The F/W of the parameter array in a --train-state spec, or None if it stays wide."""
    match = re.search(r"(?:^|,)\s*p=(\d+(?:/\d+)?)", spec)
    return match[1] if match else None


def stored(done: dict, view) -> dict:
    """Loss of the parameters as stored, and how many a rounding to their own grid would change."""
    if "none" not in done or (view and view not in done):
        return {}
    if not view:
        return {"loss": done["none"]["loss"], "clamped": 0, "changed": None}
    return {"loss": done["none"]["loss"], "clamped": done[view]["clamped"], "changed": done[view]["changed"]}


def spread(values: list, expected: int) -> str:
    if len(values) < expected:
        return f"{len(values)}/{expected} runs finished"
    return f"{statistics.median(values):+.4f} ({min(values):+.4f} to {max(values):+.4f})"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 1337, 20260826, 99991])
    parser.add_argument("--views", nargs="+", default=["12/16", "6/8", "5/8", "4/8", "3/6", "2/4"])
    parser.add_argument("--view-from", type=int, nargs="+", default=[0, 2500],
                        help="steps at which a weight view starts, one route each")
    parser.add_argument("--spec", action="append",
                        help="a whole --train-state to score; repeat to replace the default list")
    parser.add_argument("--factors", action="append",
                        help="trainer options for one narrow-factor run, as one string; repeat to replace the default list")
    parser.add_argument("--eval", default="5000:5000",
                        help="START:COUNT documents of the shuffled corpus; start at the step count")
    parser.add_argument("--expected-sha", help="pinned checkpoint that a lossless view must reproduce")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    binary = args.binary.resolve()
    dithered = CONFIG_C.replace("g=2/8", "g=2/8:dither")
    specs = args.spec or [CONFIG_C, "g=2/8", "g=2/8:dither", dithered, DITHERED_C,
                          DITHERED_C.replace("p=12/16", "p=5/8")]
    factors = args.factors or FACTORS

    if args.expected_sha:
        if not control(binary, args.expected_sha, args.timeout):
            print("CONTROL FAIL: a lossless view changed the checkpoint", file=sys.stderr)
            return 1
        print("control: a lossless view reproduces the pinned checkpoint")

    jobs = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        def submit(key, options):
            jobs[key] = pool.submit(run, binary, key[0], ["--eval", args.eval] + options, args.timeout)

        for seed in args.seeds:
            submit((seed, "full", None), ["--eval-views", ",".join(args.views)])
            for view in args.views:
                for start in args.view_from:
                    submit((seed, f"view@{start}", view),
                           ["--weight-view", view, "--weight-view-from", str(start), "--eval-views", view])
                submit((seed, "stored", view), ["--train-state", f"p={view}", "--eval-views", view])
                submit((seed, "dither", view), ["--train-state", f"p={view}:dither", "--eval-views", view])
            for spec in specs:
                grid = parameter_grid(spec)
                submit((seed, "spec", spec), ["--train-state", spec] + (["--eval-views", grid] if grid else []))
            for options in factors:
                submit((seed, "factors", options), options.split())
    done = {key: job.result() for key, job in jobs.items()}

    rows = []
    for seed in args.seeds:
        full = done[(seed, "full", None)]
        rows.append({"seed": seed, "route": "full", "view": None, **full.get("none", {})})
        for view in args.views:
            rows.append({"seed": seed, "route": "rounded", "view": view, **full.get(view, {})})
            for start in args.view_from:
                rows.append({"seed": seed, "route": f"view@{start}", "view": view,
                             **done[(seed, f"view@{start}", view)].get(view, {})})
            for route in ("stored", "dither"):
                rows.append({"seed": seed, "route": route, "view": view, **stored(done[(seed, route, view)], view)})
        for spec in specs:
            rows.append({"seed": seed, "route": "spec", "view": spec,
                         **stored(done[(seed, "spec", spec)], parameter_grid(spec))})
        for options in factors:
            rows.append({"seed": seed, "route": "factors", "view": options,
                         **stored(done[(seed, "factors", options)], None)})

    full = {r["seed"]: r["loss"] for r in rows if r["route"] == "full" and "loss" in r}
    if len(full) < len(args.seeds):
        print("a full-width run failed", file=sys.stderr)
        return 1

    def column(route, view, key):
        found = [r for r in rows if r["route"] == route and r["view"] == view and "loss" in r]
        return [r["loss"] - full[r["seed"]] for r in found] if key == "loss" else [r[key] for r in found]

    count = len(args.seeds)
    routes = ["rounded"] + [f"view@{start}" for start in args.view_from] + ["stored", "dither"]
    print(f"documents {args.eval}, {count} seeds")
    print(f"full width, mean loss: median {statistics.median(full.values()):.4f} "
          f"({min(full.values()):.4f} to {max(full.values()):.4f})")
    print("\nloss minus the full-width loss of the same seed: median (min to max)")
    print(f"{'grid':<7} " + " ".join(f"{route:<30}" for route in routes))
    for view in args.views:
        print(f"{view:<7} " + " ".join(f"{spread(column(route, view, 'loss'), count):<30}" for route in routes))
    print("\nparameters that a final rounding to the grid changes: largest count over the seeds")
    print(f"{'grid':<7} " + " ".join(f"{route:<12}" for route in routes))
    for view in args.views:
        print(f"{view:<7} " + " ".join(f"{max(column(route, view, 'changed'), default='failed')!s:<12}" for route in routes))
    print("\nwhole training states: loss difference, and parameters that a rounding to their own grid changes")
    for spec in specs:
        changed = [c for c in column("spec", spec, "changed") if c is not None]
        print(f"{spec:<46} {spread(column('spec', spec, 'loss'), count):<30} "
              f"{max(changed) if changed else 'parameters stay wide'}")
    print("\nnarrow factors in the matrix products: loss difference")
    for options in factors:
        print(f"{options:<92} {spread(column('factors', options, 'loss'), count)}")
    if args.json:
        args.json.write_text(json.dumps({"eval": args.eval, "seeds": args.seeds, "views": args.views,
                                         "view_from": args.view_from, "specs": specs, "factors": factors,
                                         "rows": rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
