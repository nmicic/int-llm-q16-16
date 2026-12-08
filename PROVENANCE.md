# Provenance

## Source base

The two C sources reached this repository in two hops. Each hop is pinned
and each file identity is listed so the chain can be checked rather than
trusted.

| Hop | Commit | `fp_math.h` | `microgpt_int.c` |
| --- | --- | --- | --- |
| [`int-llm`](https://github.com/nmicic/int-llm) | `0b4b6d04eb3e9e969d125804a154309eed3be9de` | `38520b39…` | `4374894c…` |
| [`int-llm-precision-ladder`](https://github.com/nmicic/int-llm-precision-ladder) `src/` | `7cc4b9400185b9774a59c3228ab4c8af60ee770b` | `21d69522…` | `b25fc25e…` |
| this repository `src/` | | `21d69522…` | `4657330d…` |

Full identities:

```text
38520b39b86f5fe90f7d92cd3a3026877e16370f15a85c9b5f22079e291abf6c  int-llm fp_math.h
4374894cdf41569768101307fb609e123984da5034a88d19fa8c7ca26cfcaf73  int-llm microgpt_int.c
21d6952213c1afcd1ad22e9b7a630cfdc619d10f7497978d00a2a9a0d9d95735  precision-ladder src/fp_math.h
b25fc25ec2c7f0f6fd9511412f53d46473cc6a89e26d14af4d32b9ba8a0021d4  precision-ladder src/microgpt_int.c
21d6952213c1afcd1ad22e9b7a630cfdc619d10f7497978d00a2a9a0d9d95735  src/fp_math.h
4657330d4feb65103167610b31c5d6a97d0dd0e4bd4fffd1296db115669885bf  src/microgpt_int.c
7b519ec76017035b16adcacfefe85977f23cbd7f7d5f5109c79d2013b93896c1  src/train_state.h
6498249785c5dedc1c5baea48c37702904d5b34d522f4fd4c0089ee09b4e6864  src/training_trace.h
```

### What the precision-ladder hop changed

A reader who diffs `src/` directly against `int-llm` will find differences
that this repository did not introduce. They come from the
precision-ladder copy and are all inert for training:

- `fp_math.h`: 5 lines replaced by 5, all inside comments (the lineage header
  and references to the upstream `make determinism` gate). No code changed.
- `microgpt_int.c`: 176 lines added and 9 removed. Inference-side hooks behind
  `MGPT_PACKED_F12`, `MGPT_MATVEC_PROBE`, `MGPT_PRECISION_TRACE`, and
  `MGPT_OBSERVE_LOGITS`; an identity `mgpt_weight_at()` accessor in the
  embedding lookup; `MGWI` packed-file constants; and a stricter bounds and
  overflow check in the MGW loader. None of it touches the training path.

### What this repository changed

`src/fp_math.h` is byte-identical to the precision-ladder copy.
`src/microgpt_int.c` carries additions that are compile-time or argument
gated:

- `#include "train_state.h"`;
- `TRS_STORE(...)` wrappers on the four stores in `adam_update`, plus a
  `denom == 0` guard that is unreachable in Q16.48;
- `--train-state`, `--report-json`, `--seed`, `--freeze`, and `--init-from`
  arguments;
- `--stop-after`, whose loop bound is deliberately separate from the fixed
  5,000-step cosine-schedule denominator;
- `--state-hashes`, available only in `MGPT_TRAIN_STATE` builds and inert when
  absent, backed by `src/training_trace.h`;
- the precision-ladder FNV-1a helper refactored into a shared
  `precision_trace_hash_update()` so both observers consume bytes in the
  same order;
- an instrumentation dump after the training checkpoint is written.

Without `-DMGPT_TRAIN_STATE` every wrapper is the identity macro. The
`make baseline` gate enforces that claim rather than asserting it.

Commits `cc2bc80`, `76d2b6b` and `21f521e` (branch `experiments/config-d`)
added the following options. All of them exist only in `MGPT_TRAIN_STATE`
builds (the baseline binary refuses them), all refuse `--load` because they
need a training run, and `--state-hashes` refuses the three that change the
training computation (`--weight-view`, `--backward-signal`,
`--forward-activation`):

- `--eval START:COUNT`: after training, print the mean loss per document
  over documents START to START+COUNT−1 (COUNT 1 to 32,768). A range that
  starts at the step count holds documents the run never trained on; the
  held-out loss of the 5,000-step runs is `--eval 5000:5000`.
- `--eval-views F[/W],...`: with `--eval`, also print the loss of the
  trained parameters rounded to each grid, and how many the container
  clamped; the parameters are restored afterwards.
- `--weight-view F[/W]`: forward and backward run on a copy of the
  parameters rounded to that grid; the gradient is applied to the
  full-width parameters, which the optimizer keeps.
- `--weight-view-from STEP`: start that view at step STEP (below 5,000)
  instead of the first step; it needs `--weight-view`.
- `:dither` on any array of `--train-state` (`TRS_REPR_DITHER` in
  `src/train_state.h`): round up with probability equal to the value's
  position between the two neighbouring codes, so the stored value is right
  on average. The draws come from a counter-based SplitMix64 generator
  seeded by `--seed` (42 when absent), so a dithered run is reproducible.
- `--backward-signal BITS[:nearest]`: the vector each linear layer's
  backward step receives is cut to BITS signed bits (2 to 32) with one
  power-of-two scale per vector, dithered unless `:nearest`; the residual
  path keeps the wide vector.
- `--forward-activation BITS`: the vector each linear layer reads in the
  forward pass is cut the same way (2 to 32 bits), rounded to nearest, in
  place.

`--report-json` names a dithered array's representation `dither`. Without
these options the trainer computes what it computed before them: `make
baseline` reproduces the pinned checkpoint `466cfe9d…` with both binaries,
and `make state-oracle-verify` recaptures config C's ordered states
(`results/state-oracle.json`) byte for byte (both checked 2026-12-07).
`tests/test_provenance.py` (`make test`) fails when a hash above no longer
matches its file.

### Verified lineage

Fresh 5,000-step trainings from every point in the chain produce the same
checkpoint. Measured 2026-09-14 on Ubuntu 24.04, x86-64, gcc 13.3.0, with
`-fwrapv -std=c11`:

| Source | Build | Final loss | Checkpoint |
| --- | --- | ---: | --- |
| `int-llm` at `0b4b6d0`, unmodified | its own Makefile, `-O3 -march=native` | 2.5497 | `466cfe9d…` |
| precision-ladder `src/` at `7cc4b94` | this repository's flags, `-O2` | 2.5497 | `466cfe9d…` |
| `gpt_train_baseline` (hooks compiled out) | `make baseline` | 2.5497 | `466cfe9d…` |
| `gpt_train_state` (hooks live, no spec) | `make baseline` | 2.5497 | `466cfe9d…` |

The committed evidence in `results/` was produced on macOS arm64 with Apple
clang, except two cases. `results/verify-remote.txt` records
`make verify-remote` on Ubuntu x86-64 with gcc 13.3, where both
ordered-state captures came back byte-identical and the unit tests pass.
The origin of `results/finetune_frozen.json`, `results/freeze_matrix.json`
and `results/frozen_state.json` cannot be established (README, Usage).
`int-llm` records the same checkpoint from a 2014 Raspberry Pi
1 B+ under `validation/cpu/`. The trainer is integer-only with defined
wrapping, so this is expected; it is recorded because it was checked.

## Ordered-state oracle contract

The accepted configuration, the one an internal reimplementation is held
to, is linear config C:

```text
p=12/16,g=2/8,m=24/32,v=30/32
```

In particular, `v` does not use the experimental `:sqrt` representation.
`results/replication-int8.json` contains the five independent seed runs behind
the selection and is regenerated by `make replicate-int8`. All five
converged; median final loss is 2.3931, range 2.3315–2.8695, and every run
produced 20/20 name-shaped samples. The 0.5380 spread is wider than the
unrounded reference's measured 0.3756 and is retained as a caveat rather
than rounded away. On held-out documents config C is 0.1713 above full
width (mean over 25 seeds, `results/gradient-paired.json`).

`src/training_trace.h` reuses the repository's established FNV-1a convention:
raw fixed-point words are consumed least-significant byte first. The dataset
stream is the little-endian document count followed by each little-endian byte
length and its unpadded bytes. The tensor stream uses MGW tensor order and emits
separate parameter, gradient, first-moment, and second-moment hashes, so a
mismatch in a reimplementation is localizable to one array.

The short oracle run is 32 steps. It is long enough to cover 32 shuffled
documents and a nontrivial prefix of the cosine schedule, while remaining
short enough for a slow reimplementation to replay in full; the capture tool
accepts 20 to 100 steps. The schedule itself continues to divide by 5,000.
`tools/capture_state_oracle.py` captures both the one-step gate and the
ordered 32-step trace. The committed capture is `results/state-oracle.json`;
its final state hashes are:

```text
4f248e34782a6160  stop_after=1, after the first Adam update
da975cbecc95c003  32 steps, final state
```

`make state-oracle-verify` recaptures and requires a byte-identical file.

### Config D

```text
p=12/16,g=6/8,m=24/32,v=30/32
```

Config D is config C with the gradient stored at six fractional bits instead
of two, in the same int8 and linear; the other three arrays are config C's.
`tools/capture_state_oracle.py` takes the state as `--spec` and its name as
`--name` and derives the `configuration` block from the spec. With neither
option it captures config C and writes `results/state-oracle.json` byte for
byte as before; the v1 schema is unchanged. It refuses a spec that does not
give all four arrays, and any `:dither` array, because the dither seed is in
neither the state hash nor the trace metadata, so such a capture could not
be checked. It takes ASCII digits only and refuses a spec of 256 bytes or
more, which the trainer would cut short without a word. Each capture also
reads the trainer's own `--report-json` and refuses to write the file unless
the arrays the trainer ran match the `configuration` block; that option
changes neither stdout nor the trace, so it is left out of the recorded
`argv`.

`make state-oracle-config-d` captures config D with the same 32-step run into
a file of its own, `results/state-oracle-config-D.json`. Its final state
hashes are:

```text
e5869508efeaa0c4  stop_after=1, after the first Adam update
b5c07afe9aad85f2  32 steps, final state
```

The internal reimplementation named below is held to config C's two hashes
only. `make state-oracle-config-d-verify` recaptures and requires a
byte-identical file. `results/replication-config-D.json`, regenerated by
`make replicate-config-d`, holds the five seed runs: all five converged,
median final loss 2.4701, range 2.3851–2.5579, and every run produced 20/20
name-shaped samples. The held-out comparison behind config D is in
`results/gradient-paired.json` (`make gradient-paired`, from the files of
`make gradient-grid`, `make gradient-grid-20` and `make gradient-shape`).

### Why the oracle exists

The config C capture was made for an internal, unpublished project that
reimplements the quantized trainer and is held to config C's two hashes
above (`4f248e34782a6160`, `da975cbecc95c003`), and to those only. The
config D capture is published for any reimplementation. Nothing in this
repository depends on that project; the captures are committed so that the
contract is public, reproducible, and available to any other
reimplementation.

## Reference checkpoint

`reference-model-wide.mgw` is the pinned 5,000-step Q16.48 training
output, byte-identical to `model.mgw` in `int-llm` and
`int-llm-precision-ladder`:

```text
466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb
```

## Dataset

Karpathy's makemore names corpus at pinned commit
`988aa59e4d8fefa526d06f3b453ad116258398d4`, verified on fetch:

```text
0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d  input.txt
228,145 bytes, 32,033 documents
```

`input.txt` is fetched by `make input` and is not committed.

## Rounding-rule compatibility

`trs_round_grid()` implements the same rule as `round_q1648()` in
`int-llm-precision-ladder/tools/mgw_precision.py`: round to a coarser
binary grid with halfway cases away from zero. `tests/test_train_state.py`
checks the C implementation against an independent Python one over 4,000
random values at nine fraction widths, so weight-ladder and state-ladder
numbers are directly comparable.

## What this repository does not claim

No result here is bit-exact against the Q16.48 oracle, and none could be.
Rounding training state changes the optimizer trajectory, so a rounded
run is a different model rather than an approximation of the same one.
Claims are limited to convergence behaviour and held-out loss over the
seeds actually run, which are listed in `results/replication.json`,
`results/replication-int8.json`, `results/replication-config-D.json` and,
for held-out loss, `results/weight-view.json`,
`results/gradient-grid-5seeds.json`, `results/gradient-grid-20seeds.json`
and `results/gradient-shape-10seeds.json`. The ordered-state oracle is a
contract for checking a reimplementation of the quantized trainer; no
reimplementation is part of this repository, and no claim is made about
any.
