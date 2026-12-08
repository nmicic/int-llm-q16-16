#!/usr/bin/env python3
"""Check whether a trained checkpoint already is the packed two-byte model.

int-llm-precision-ladder turns a wide checkpoint into two-byte F12 weights in
two steps: mgw_round rounds every weight to 12 fractional bits, which changes
the model, and mgwi_pack.py stores the rounded words as int16 codes. The packer
is strict and refuses a word that is not on the grid.

A trainer that keeps its parameters as such codes needs no first step. For each
training state this tool

  1. trains and saves the checkpoint;
  2. packs it with the ladder's packer exactly as trained, and unpacks it again;
  3. runs the ladder's host reference on the saved and the packed file. That
     program generates 20 samples from each and hashes every logit vector, and
     it must tell a packed file with one changed code apart.

When the packer refuses a checkpoint, the tool rounds it with mgw_round and
repeats steps 2 and 3. The comparison is then between the trained model and the
rounded one, and shows what the conversion changed.

Needs a checkout of int-llm-precision-ladder and numpy (for its packer).
"""

import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HEADER = struct.Struct("<4sIIIQQ32s")
INDEX = struct.Struct("<64sQQIIII")
LANE = re.compile(r"^LANE (wide|packed|corrupt) sample_hash=([0-9a-f]{16}) logits_hash=([0-9a-f]{16}) steps=(\d+)$", re.M)
RAW = ("tokenizer.uchars", "rng.state")     # not weights: kept as 64-bit words
DEFAULT_SPECS = ["", "p=12/16,g=2/8,m=24/32,v=30/32", "p=12/16:dither,g=2/8:dither,m=24/32,v=30/32",
                 "p=5/8:dither,g=2/8:dither,m=24/32,v=30/32", "p=12/16,g=6/8,m=24/32,v=30/32"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def call(command: list, timeout: int, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=timeout, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"{' '.join(str(c) for c in command)}\n{proc.stdout}")
    return proc


def corrupt(packed: Path, destination: Path) -> None:
    """Copy a packed file with the first code of the last embedding row moved by one, as the ladder's fixture does."""
    data = bytearray(packed.read_bytes())
    _, _, _, count, index_offset, _, _ = HEADER.unpack_from(data, 0)
    vocab, hidden = struct.unpack_from("<i", data, HEADER.size + 24)[0], struct.unpack_from("<i", data, HEADER.size)[0]
    for i in range(count):
        name, _, offset, *_ = INDEX.unpack_from(data, index_offset + i * INDEX.size)
        if name.rstrip(b"\0") == b"wte":
            at = offset + 2 * (vocab - 1) * hidden
            code = struct.unpack_from("<h", data, at)[0]
            struct.pack_into("<h", data, at, code + 1 if code < 32767 else code - 1)
            destination.write_bytes(data)
            return
    raise RuntimeError("no wte tensor in the packed file")


def compare(host: Path, wide: Path, packed: Path, work: Path, timeout: int) -> dict:
    bad = work / "corrupt.mgwi"
    corrupt(packed, bad)
    out = call([host, wide, packed, bad], timeout, check=False).stdout
    lanes = {m[1]: dict(sample_hash=m[2], logits_hash=m[3], logit_vectors=int(m[4])) for m in LANE.finditer(out)}
    if set(lanes) != {"wide", "packed", "corrupt"}:
        raise RuntimeError(f"host reference failed:\n{out}")
    return dict(saved=lanes["wide"], packed=lanes["packed"],
                equal=lanes["wide"] == lanes["packed"],
                control_differs=lanes["corrupt"]["logits_hash"] != lanes["packed"]["logits_hash"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path, required=True, help="the trainer built with -DMGPT_TRAIN_STATE")
    parser.add_argument("--precision-ladder", type=Path, required=True, help="checkout of int-llm-precision-ladder")
    parser.add_argument("--spec", action="append", help="a --train-state; '' is full width; repeat to replace the default list")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bits", type=int, default=12, help="fractional bits of the packed codes")
    parser.add_argument("--cc", default="cc")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    ladder = args.precision_ladder.resolve()
    packer = ladder / "tools" / "mgwi_pack.py"
    specs = args.spec if args.spec is not None else DEFAULT_SPECS
    raw = [x for name in RAW for x in ("--raw", name)]
    keep = [x for name in RAW for x in ("--set", f"{name}=48")]

    rows, failed = [], False
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        host, rounder = tmp / "host", tmp / "mgw_round"
        call([args.cc, "-std=c11", "-O2", "-fwrapv", "-Wno-unused-function", "-Wno-unused-variable",
              "-DMGPT_NO_TRAIN", "-DMGPT_NO_MAIN", "-DMGPT_PACKED_F12", "-DMGPT_OBSERVE_LOGITS",
              ladder / "spikes/mcu-f12-microgpt/hostref/host_main.c", ladder / "src/microgpt_int.c",
              "-o", host], args.timeout)
        call([args.cc, "-std=c11", "-O2", "-fwrapv", ladder / "tools/mgw_round.c", "-o", rounder], args.timeout)
        for index, spec in enumerate(specs):
            work = tmp / str(index)
            work.mkdir()
            saved, packed = work / "trained.mgw", work / "trained.mgwi"
            call([args.binary.resolve(), "--seed", args.seed, "--save", saved] + (["--train-state", spec] if spec else []),
                 args.timeout)
            row = dict(spec=spec or "full width", seed=args.seed, checkpoint_sha256=sha256(saved),
                       checkpoint_bytes=saved.stat().st_size)
            refusal = call([sys.executable, packer, "pack", "--default-bits", args.bits] + raw + [saved, packed],
                           args.timeout, check=False)
            row["packs_as_trained"] = refusal.returncode == 0
            source = saved
            if not row["packs_as_trained"]:
                row["packer_message"] = refusal.stdout.strip().splitlines()[-1]
                source = work / "rounded.mgw"
                call([rounder, "--default-bits", args.bits] + keep + [saved, source], args.timeout)
                call([sys.executable, packer, "pack", "--default-bits", args.bits] + raw + [source, packed], args.timeout)
            back = work / "unpacked.mgw"
            call([sys.executable, packer, "unpack", packed, back], args.timeout)
            row.update(packed_bytes=packed.stat().st_size, unpacks_to_the_same_bytes=back.read_bytes() == source.read_bytes())
            row["packed_against_trained"] = compare(host, saved, packed, work, args.timeout)
            rows.append(row)
            result = row["packed_against_trained"]
            native = row["packs_as_trained"] and row["unpacks_to_the_same_bytes"] and result["equal"]
            failed |= not (row["unpacks_to_the_same_bytes"] and result["control_differs"])
            print(f"{row['spec']:<46} "
                  + ("packs as trained" if row["packs_as_trained"] else "refused, rounded first") + "; "
                  + f"{result['saved']['logit_vectors']} logit vectors "
                  + ("equal" if result["equal"] else "DIFFER") + " to the trained model's; "
                  + ("native" if native else "needs a conversion"))
    if args.json:
        args.json.write_text(json.dumps(dict(bits=args.bits, rows=rows), indent=2) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
