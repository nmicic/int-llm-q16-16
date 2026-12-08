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
> Everything here is one model, MicroGPT with 14,272 parameters, trained on
> one names corpus and scored on 5,000 held-out documents of that corpus.
> Flat Q16.16 across all four arrays diverges on every seed tried. Two mixed
> configurations store the training state in 156,992 bytes instead of
> 456,704, 34.4% of the Q16.48 footprint:
>
> - **config C**, `p=12/16,g=2/8,m=24/32,v=30/32`, is the accepted state,
>   the one an internal reimplementation is held to. Its held-out loss is
>   0.1713 above that of full-width training (mean over 25 seeds, worse on
>   all 25). Moving only its gradient from two fractional bits to six
>   removes that cost.
> - **config D**, `p=12/16,g=6/8,m=24/32,v=30/32`, is config C with the
>   gradient at six fractional bits in the same int8. Its held-out loss is
>   0.0218 below that of full width (mean over 25 seeds, lower on all 25),
>   and on five of five seeds it converges with name-shaped samples.
>
> That reduction is what the memory budget of an internal, unpublished
> project built on this trainer required. The loss of exactness is its
> price, and for config C also the held-out loss above. The unquantized
> control path reproduces the `int-llm` checkpoint byte for byte; that is
> the proof that the instrumentation is inert. The
> state of each quantized trainer is also pinned as an ordered, hashed trace
> (`results/state-oracle.json` for config C,
> `results/state-oracle-config-D.json` for config D) so that an independent
> reimplementation can be checked against it step by step.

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
arrays in 156,992 bytes, 34.4% of the reference. Config D keeps the same
four containers and moves only the gradient's grid, from two fractional
bits to six, so it takes the same 156,992 bytes. Narrowing every array to
Q16.16 would take 114,176 bytes, but as the next section shows it does not
train.

## What this result is, and is not

Two comparisons are in play and only one of them is exact:

| Comparison | Exact? | What it establishes |
| --- | --- | --- |
| this trainer with no rung spec, or with the hooks compiled out, against `int-llm` | yes, checkpoint `466cfe9d…` | the instrumentation is inert and the lineage is clean |
| this trainer with config C or config D against `int-llm` | no, and it cannot be | a different model is trained |

The claim this repository supports is therefore: the quantized trainer is a
faithful derivative of the `int-llm` oracle, and the quantized model is a
new model, judged on convergence and on held-out loss. A third comparison
is made possible but not performed here. `results/state-oracle.json` pins
config C's ordered state hashes after one step (`4f248e34782a6160`) and
after 32 steps (`da975cbecc95c003`), so a reimplementation of the
quantized trainer can be checked for exactness word by word. A second
capture, `results/state-oracle-config-D.json`, pins config D the same way
(`e5869508efeaa0c4` after one step, `b5c07afe9aad85f2` after 32 steps).
One such reimplementation exists in an internal, unpublished project, and
it is held to config C's two hashes only; it is not part of this
repository and nothing here depends on it. Both captures also come back
byte for byte on Ubuntu x86-64 with gcc 13.3
(`results/verify-remote.txt`, `make verify-remote`).

| Five seeds (42, 7, 1337, 20260826, 99991) | held-out loss, median | final-step loss, median | final-step min | final-step max | final-step spread | diverged | bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| config D `p=12/16,g=6/8,m=24/32,v=30/32` | 2.3344 | 2.4701 | 2.3851 | 2.5579 | 0.1728 | 0/5 | 156,992 |
| unrounded Q16.48 reference (full width) | 2.3571 | 2.5497 | 2.3528 | 2.7284 | 0.3756 | 0/5 | 456,704 |
| config C `p=12/16,g=2/8,m=24/32,v=30/32` | 2.5329 | 2.3931 | 2.3315 | 2.8695 | 0.5380 | 0/5 | 156,992 |
| flat Q16.16, all four arrays | not scored | 25.49 | 14.10 | 31.83 | | 5/5 | 114,176 |

The held-out loss is the mean loss over the 5,000 documents that follow the
training documents in the shuffled corpus, which the single training pass
never visits (`results/gradient-paired.json`, `levels`, over the seeds of
`results/gradient-grid-5seeds.json`). The
final-step loss is the loss of training step 5,000, one document, with its
minimum, maximum and spread over the five seeds (`results/replication.json`,
`results/replication-int8.json`, `results/replication-config-D.json`). A run
counts as diverged when its final-step loss exceeds 5.0.

The final-step loss moves by 0.38 between seeds of the reference and cannot
rank these models: by it config C looked better than the reference. On
held-out documents config C is worse than full width on every one of 25
seeds, by 0.1713 on average.

Config D is config C with the gradient stored at six fractional bits
instead of two. On held-out documents it is lower than full width on all
25 seeds: config D minus full width is -0.0218 on average (median -0.0213,
range -0.0436 to -0.0025, paired t -10.14). On the five seeds above every
run converges and gives 20 of 20 name-shaped samples. It needs no dither.
Two things are open:

- Why six fractional bits work best is not explained. Six beat five
  (t -9.11) and seven (t -7.61) on held-out loss over 25 seeds, yet at seven
  fewer gradient stores round to zero than at six (17,526,803 against
  20,966,778 of 71,360,000 at seed 42) and 569 of them saturate, against one.
  Neither count explains it.
- Whether dithering the parameters helps is not established. On top of
  config D it changes the held-out loss by -0.0025 (t -1.08), on top of
  config C with a dithered gradient by -0.0030 (t -1.47), both over 25
  seeds.

The paired differences and t values are in `results/gradient-paired.json`,
the counters in `results/gradient-counters/`. Both states have pinned
traces; config C stays the accepted state, the one the internal
reimplementation is held to.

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

The oracle's short run is 32 steps: a power-of-two checkpoint that exercises 32
independently shuffled documents while staying short enough for a slow
reimplementation to replay in full. `make state-oracle` captures both
`stop_after=1` and 32-step traces and proves their shared prefix agrees.
The committed capture is `results/state-oracle.json`;
`make state-oracle-verify` recaptures and requires a byte-identical match.

### The gate is behavioural, not exact

The weight ladder could compare by hash because it rounded a frozen model.
This one cannot. Rounding training state changes the trajectory, so by
step 5,000 the result is a genuinely different model, and
`sample_sha256` comparison is meaningless. Ladder rungs were judged on
final-step loss and on whether the 20 samples are still name-shaped. That
catches divergence but cannot rank converged states, since final-step loss
moves by 0.38 between seeds; converged states are compared on held-out
loss (Results).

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
    make state-oracle-config-d          # ordered config-D hashes at 1 and 32 steps, a file of its own
    make state-oracle-config-d-verify   # recapture config D and compare against its committed capture
    make replicate-config-d   # config D across the five seeds: final loss and sample shape
    make weight-view          # routes to a narrow weight grid and dithered states over five seeds, about two minutes
    make gradient-grid        # gradient grids inside config C, held-out loss, five seeds (JOBS=4 parallel runs)
    make gradient-grid-20     # the main gradient states on seeds 101 to 120
    make gradient-shape       # the gradient's container and finer grids, ten seeds
    make gradient-paired      # paired per-seed differences from the three gradient files
    make gradient-counters    # quantizer counters at seed 42 for each gradient grid
    make native PRECISION_LADDER=../int-llm-precision-ladder   # trained checkpoints into the ladder's strict packer
    make test                 # unit tests: quantizer, trace, oracle capture, remote tools, PROVENANCE.md hashes
    make verify-remote        # both oracle verifies and the tests on a second machine, recorded
    make verify-remote-interrupt  # opt-in: interrupt verify-remote during its build, require a clean stop
    make check-host           # read-only: is anything of verify-remote left on that machine
    make check-private        # count that machine's details in the files a commit could publish

`make verify-remote` runs `tools/verify_remote.sh`, which reruns make
targets on a second machine: it copies the working tree there, runs the
targets under that host's shared lock, which must already exist, and
removes its copy again, also when interrupted. The host goes into an
untracked `remote.local.sh`; `remote.example.sh` lists the settings. The
verdicts, the host's platform and its compiler go to
`results/verify-remote.txt`, with no host name, path or date.
`make check-host` lists, read-only, how many of the tool's work
directories and processes are on that machine. `make verify-remote-interrupt`
(`tools/verify_remote_interrupt.py`, opt-in, same machine and same shared
lock) starts the tool, sends it SIGINT during the remote build and requires
exit status 130, `REMOTE_CLEANUP=PASS` and a clean `make check-host`
afterwards; it writes nothing under `results/`. `make check-private`
(`tools/check_private.sh`) counts the files and lines, tracked or
untracked and not ignored, that contain the host, user, address or paths
of `remote.local.sh`; it prints counts only and fails on any match.

A single 5,000-step training run takes about 2.4 seconds, so the entire
sweep is cheap enough to rerun on every change. Every file under `results/`
but three is regenerated by exactly one of the targets above;
`results/verify-remote.txt` needs the second machine. The three are
`results/finetune_frozen.json`, `results/freeze_matrix.json` and
`results/frozen_state.json`. They came with the repository's first commit,
`d2a894b` (2026-10-20), and have not changed since. Each holds five
configurations with five final losses each, most of them with parts of the
model frozen (`--freeze`); those of `finetune_frozen.json` start from a
checkpoint (`--init-from`). No
target, tool or other tracked file writes or names them, and they record
neither their seeds nor the starting checkpoint, so their origin cannot be
established from the repository. Nothing in this text relies on them.

Direct use:

    ./gpt_train_state --train-state "p=12/16,g=2/8,m=24/32,v=30/32" \
                      --stop-after 32 --state-hashes trace.jsonl

The experiment of `make weight-view` adds `:dither` to any array of a
training state, a held-out loss, and narrow factors for the matrix products:

    ./gpt_train_state --train-state "p=12/16:dither,g=2/8:dither,m=24/32,v=30/32" \
                      --backward-signal 8 --forward-activation 8 --eval 5000:5000

## Results

See [RESULTS.md](RESULTS.md). In short, scored on 5,000 held-out documents:
config D `p=12/16,g=6/8,m=24/32,v=30/32` is 0.0218 below full width and
config C `p=12/16,g=2/8,m=24/32,v=30/32` 0.1713 above it (means over 25
seeds), both at 156,992 bytes, 34.4% of the wide Q16.48 state. Moving only
config C's gradient from two fractional bits to six, in the same byte and
without dither, removes its whole held-out cost. By final-step loss, the
measure of the first sweep, config C converged on all five seeds (median
2.3931), flat Q16.16 across all four arrays diverges on every seed tried,
and the four arrays are not equally sensitive, with the Adam second moment
by far the most fragile. The evidence committed by 2026-10-20 was reproduced byte for
byte on a second platform (Ubuntu 24.04, x86-64, gcc 13.3) on that date, and
both ordered-state captures and the unit tests pass there through
`make verify-remote` (`results/verify-remote.txt`).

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
tools/run_weight_view.py   routes to a narrow weight grid, held-out loss
tools/paired.py            paired per-seed held-out differences between states
tools/check_native.py      trained checkpoint into the ladder's packer, logits compared
tools/verify_baseline.py   control gate
tools/capture_state_oracle.py  one-step and 32-step trace capture of a named state
tools/verify_remote.sh     make targets rerun on a second machine (remote.example.sh)
tools/verify_remote_interrupt.py  that tool interrupted during the remote build, cleanup required
tools/check_private.sh     counts of that machine's details in the files a commit could publish
tools/fetch_input.py       pinned corpus fetch
tests/                     unit tests (make test)
rungs/state-ladder.json    the rung plan
results/                   committed evidence, one make target per file but three (see Usage)
```

Provenance and hashes are in [PROVENANCE.md](PROVENANCE.md).
Licensed under Apache-2.0.
