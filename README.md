# int-llm-q16-16

An exploration spike. It asks one question: **can MicroGPT be trained
end to end with training state narrower than Q16.48, and if so, what has
to change to keep it converging?**

No new reduced-precision technique is claimed here. Related experiments
were already carried out in
[`int-llm/gpu`](https://github.com/nmicic/int-llm/blob/main/gpu/README.md)
and
[`int-llm-precision-ladder`](https://github.com/nmicic/int-llm-precision-ladder).
They covered inference accuracy, compact weight storage, and GPU
performance, including Q16.16 matrix multiplication. This repository
exists because an internal, unpublished project needed a smaller
training-state footprint. It records the configuration search,
convergence checks, and reproducible state hashes needed by that project.

It is the training-state counterpart to the precision ladder,
which narrowed *stored weights for inference* and deliberately left
everything else in Q16.48. Parameters, gradients, and the two Adam moment
arrays were never part of that sweep. They are the entire subject of this
one. Both repositories start from the Q16.48 integer-only oracle in
[`int-llm`](https://github.com/nmicic/int-llm).

> **Status and scope.** This is a reduced-precision *training* experiment,
> and its output is **not bit-exact against the `int-llm` Q16.48 oracle**.
> Rounding parameters, gradients, and Adam moments on every store changes
> the optimizer trajectory, so the result is a different model with its own
> convergence evidence, not an approximation of the reference checkpoint.
> Flat Q16.16 across all four arrays diverges on every seed tried. The
> accepted configuration is mixed, `p=12/16,g=2/8,m=24/32,v=30/32`
> (config C). On five seeds it reaches median final loss 2.3931 against the
> reference 2.5497, with a wider seed-to-seed spread (0.5380 against
> 0.3756), and produces name-shaped samples in every run. It stores training
> state in 156,992 bytes instead of 456,704, 34.4% of the Q16.48 footprint.
> That reduction is what the memory budget of an internal, unpublished
> project built on this trainer required, and the loss of exactness and the
> wider spread are its price. The unquantized control path reproduces the
> `int-llm` checkpoint byte for byte; that is the proof that the
> instrumentation is inert. The quantized trainer's state is also pinned as
> an ordered, hashed trace (`results/state-oracle.json`) so that an
> independent reimplementation can be checked against it step by step.

## Why it matters

The Q16.48 oracle keeps four int64 arrays over 14,272 parameters:

| Array | Q16.48 bytes | config C | config C bytes |
| --- | ---: | --- | ---: |
| parameters | 114,176 | int16, 12 fractional bits | 28,544 |
| gradients | 114,176 | int8, 2 fractional bits | 14,272 |
| Adam first moment | 114,176 | int32, 24 fractional bits | 57,088 |
| Adam second moment | 114,176 | int32, 30 fractional bits | 57,088 |
| **total** | **456,704** | | **156,992** |

Those 456,704 bytes are the training state alone, before activations, the
228,145-byte corpus, or shuffle state. That footprint is what put
end-to-end training out of reach for the memory budget of an internal,
unpublished project built on this trainer. Config C holds the same four
arrays in 156,992 bytes, 34.4% of the reference. Narrowing every array to
Q16.16 would take 114,176 bytes, but as the next section shows it does not
train.

## What this result is, and is not

Two comparisons are in play and only one of them is exact:

| Comparison | Exact? | What it establishes |
| --- | --- | --- |
| this trainer with no rung spec, or with the hooks compiled out, against `int-llm` | yes, checkpoint `466cfe9d…` | the instrumentation is inert and the lineage is clean |
| this trainer with config C against `int-llm` | no, and it cannot be | a different model is trained |

The claim this repository supports is therefore: the quantized trainer is a
faithful derivative of the `int-llm` oracle, and the quantized model is a
new model, judged on convergence. A third comparison is made possible but
not performed here. `results/state-oracle.json` pins the quantized
trainer's ordered state hashes after one step (`4f248e34782a6160`) and
after 32 steps (`da975cbecc95c003`), so a reimplementation of the
quantized trainer can be checked for exactness word by word. One such
reimplementation exists in an internal, unpublished project; it is not
part of this repository and nothing here depends on it.

| Five seeds (42, 7, 1337, 20260826, 99991) | median | min | max | spread | diverged | bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| unrounded Q16.48 reference | 2.5497 | 2.3528 | 2.7284 | 0.3756 | 0/5 | 456,704 |
| flat Q16.16, all four arrays | 25.49 | 14.10 | 31.83 | | 5/5 | 114,176 |
| **config C** `p=12/16,g=2/8,m=24/32,v=30/32` | **2.3931** | **2.3315** | **2.8695** | **0.5380** | **0/5** | **156,992** |

A run counts as diverged when its final loss exceeds 5.0. Config C's median
sits inside the reference's own seed-to-seed range; the measurable cost is
the wider spread, retained as a caveat rather than rounded away.

## Method

Arithmetic stays in Q16.48 throughout. Only the *stored width* of each
array becomes an experiment variable, applied as a quantization on every
store inside `adam_update`. Each array is described by
`(fraction_bits F, container_bits W, representation)`:

```
p=12/16      parameters: 12 fractional bits, stored as int16
g=2/8        gradients: 2 fractional bits, stored as int8
m=24/32      first moment: 24 fractional bits, stored as int32
v=30/32      second moment: 30 fractional bits, stored linearly as int32
```

Representable magnitude is `2^(W-1-F)` with a quantum of `2^-F`, so F and
W trade range against resolution. That trade is the experiment.

### The control gate

`make baseline` runs the full 5,000-step schedule twice and requires both
runs to emit a checkpoint byte-identical to the pinned upstream training
output `466cfe9d…`:

- `gpt_train_baseline`, built without `-DMGPT_TRAIN_STATE`, proves the
  edits to `microgpt_int.c` changed no arithmetic;
- `gpt_train_state`, built with the hooks live but given no rung spec,
  proves the quantizer is inert when every array stays in Q16.48.

If either fails, no result in this repository means anything. The same
checkpoint is produced by the unmodified `int-llm` trainer and by the
`int-llm-precision-ladder` copy this repository started from, on macOS
arm64 with Apple clang and on Ubuntu x86-64 with gcc 13; see
[PROVENANCE.md](PROVENANCE.md).

### Ordered-state oracle

`--stop-after N` stops execution without changing the cosine schedule's
5,000-step denominator. `--state-hashes FILE` emits an argument-gated JSONL
observer trace using canonical little-endian FNV-1a. It records parsed and
shuffled dataset state, initialization, forward/loss, backward gradients,
each Adam update, and the final state. Component hashes cover all parameter,
gradient, and moment words plus live activation/backward state and scalar RNG
and optimizer state.

The pinned short run is 32 steps: a power-of-two checkpoint that exercises 32
independently shuffled documents while staying short enough for a slow
reimplementation to replay in full. `make state-oracle` captures both
`stop_after=1` and 32-step traces and proves their shared prefix agrees.
The committed capture is `results/state-oracle.json`;
`make state-oracle-verify` recaptures and requires a byte-identical match.

### The gate is behavioural, not exact

The weight ladder could compare by hash because it rounded a frozen model.
This one cannot. Rounding training state changes the trajectory, so by
step 5,000 the result is a genuinely different model, and
`sample_sha256` comparison is meaningless. Rungs are judged on final
loss against the reference and on whether the 20 samples are still
name-shaped.

### Single runs do not count

Training is chaotic and the reference itself moves by 0.376 in final loss
across seeds. Near a precision cliff one trajectory proves nothing — in
the first sweep `m=22` passed on seed 42 and then diverged on four of five
seeds. Every published conclusion has to survive `make replicate`.

## Usage

    make input                # fetch the pinned makemore corpus (228,145 bytes)
    make baseline             # control gate: reproduce the pinned checkpoint
    make sweep-state          # 38-rung ladder, about 100 seconds
    make replicate            # key rungs across five seeds
    make replicate-int8       # the two config-C selection specs across five seeds
    make state-oracle         # ordered config-C hashes at 1 and 32 steps
    make state-oracle-verify  # recapture and compare against the committed capture
    make test                 # unit tests for the quantizer and trace

A single 5,000-step training run takes about 2.4 seconds, so the entire
sweep is cheap enough to rerun on every change. Every file under `results/`
is regenerated by exactly one of the targets above.

Direct use:

    ./gpt_train_state --train-state "p=12/16,g=2/8,m=24/32,v=30/32" \
                      --stop-after 32 --state-hashes trace.jsonl

## Results

See [RESULTS.md](RESULTS.md). In short: flat Q16.16 across all four arrays
diverges on every seed tried; the four arrays are not equally sensitive,
with the Adam second moment by far the most fragile; and config C
`p=12/16,g=2/8,m=24/32,v=30/32` converged on all five seeds at 34.4% of the
wide Q16.48 state. All committed evidence was reproduced byte for byte on a
second platform (Ubuntu 24.04, x86-64, gcc 13.3) on 2026-10-20.

## Related int-llm repositories

- [`int-llm`](https://github.com/nmicic/int-llm) — the Q16.48 integer-only
  stack in pure C. Source of the MicroGPT trainer, the arithmetic header, and
  the reference checkpoint used here.
- [`int-llm-precision-ladder`](https://github.com/nmicic/int-llm-precision-ladder)
  — the sibling experiment. Narrows *stored inference weights* to mixed
  F11/F12 int16 while keeping the oracle's greedy decisions; also the
  immediate source of the two C files in `src/`. This repository narrows the
  *training state* instead, and cannot keep exactness.
- [`int-llm-coordinate-permutation`](https://github.com/nmicic/int-llm-coordinate-permutation)
  — reversible vocabulary, neuron, attention-head, and hidden-coordinate
  permutations with exact Q16.48 validation.
- [`int-llm-viz`](https://github.com/nmicic/int-llm-viz) — visual anatomy of
  the Q16.48 GPT: offline HTML pages whose every number is exact.
- [`int-llm-sql`](https://github.com/nmicic/int-llm-sql) — bit-exact MicroGPT
  inference in pure SQLite SQL.
- [`int-llm-postscript`](https://github.com/nmicic/int-llm-postscript) —
  bit-exact MicroGPT inference and training in pure PostScript.

## Layout

```
src/train_state.h          quantizer, instrumentation, spec grammar
src/training_trace.h       argument-gated ordered state observers
src/microgpt_int.c         upstream oracle plus gated training hooks
src/fp_math.h              upstream, untouched
tools/run_state_ladder.py  ladder driver, CSV/JSON evidence
tools/replicate.py         multi-seed replication
tools/verify_baseline.py   control gate
tools/capture_state_oracle.py  one-step and 32-step trace capture
tools/fetch_input.py       pinned corpus fetch
rungs/state-ladder.json    the rung plan
results/                   committed evidence, one make target per file
```

Provenance and hashes are in [PROVENANCE.md](PROVENANCE.md).
Licensed under Apache-2.0.
