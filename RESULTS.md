# Results

Date: 2026-08-26. Host: Apple arm64, Apple clang, `-O2 -fwrapv -std=c11`.
All numbers are from `results/state_ladder.csv`, `results/replication.json`,
and `results/replication-int8.json` in this commit. Each file is regenerated
by one make target: `sweep-state`, `replicate`, and `replicate-int8`.

**What this result is not.** Nothing below is bit-exact against the
`int-llm` Q16.48 oracle, and nothing could be: rounding training state
changes the optimizer trajectory, so every converged rung is a different
model judged on final loss and sample shape. The only exact comparison is
the control gate: this trainer with quantization off reproduces the
`int-llm` checkpoint. See [README.md](README.md) for the distinction, and
`results/state-oracle.json` for the hashed trace that a reimplementation of
the quantized trainer is checked against.

## Control

Both binaries reproduce the pinned 5,000-step Q16.48 checkpoint
`466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb`
byte for byte, so the instrumentation is inert:

| Binary | Built with | Checkpoint |
| --- | --- | --- |
| `gpt_train_baseline` | hooks compiled out | matches |
| `gpt_train_state` | hooks live, no rung spec | matches |

Reference final loss 2.5497. A full run takes about 2.4 seconds.

The same checkpoint is produced by the unmodified `int-llm` trainer at its
pinned commit and by the `int-llm-precision-ladder` copy this repository
started from, so the two-hop source lineage introduces no arithmetic change.
The four fresh trainings behind that statement are tabulated in
[PROVENANCE.md](PROVENANCE.md).

## The seed-to-seed floor

Before reading any rung, the reference's own variability across five
seeds (42, 7, 1337, 20260826, 99991):

| | median | min | max | spread |
| --- | ---: | ---: | ---: | ---: |
| unrounded reference | 2.5497 | 2.3528 | 2.7284 | 0.3756 |

A rung whose spread resembles 0.38 and never leaves the basin is
indistinguishable from the reference at this sample size. **A rung is
counted as diverged when final loss exceeds 5.0.**

## Headline

**Flat Q16.16 across all four arrays diverges on 5 of 5 seeds**
(median final loss 25.49, range 14.10–31.83). The naive reading of the
question is settled: one flat grid for parameters, gradients, and both
Adam moments does not train.

**The four arrays are not equally sensitive.** Parameters and gradients
tolerate very aggressive narrowing; the Adam moments do not. That
asymmetry is the whole result.

## Single-array sensitivity

Seed 42, container unlimited, so this isolates rounding from saturation.

| Array | Converges down to | First failure | Note |
| --- | --- | --- | --- |
| parameters `p` | F8 (loss 2.7496) | not reached by F8 | most tolerant |
| gradients `g` | F8 (loss 2.5170) | not reached by F8 | most tolerant |
| first moment `m` | F24 (loss 2.5877) | F20 (loss 35.50) | cliff between F22 and F20 |
| second moment `v` | F40 (loss 2.4577) | F36 (loss 3.9692) | most sensitive by far |

Observed maximum magnitudes over a full run, which set the integer bits
each container needs: `p` 4.05, `g` 8.49, `m` 0.51, `v` 0.73.

The moments are small and never grow, so they have no integer part to
spend — every bit they get has to go to the fraction. `v` holds a sum of
squares of gradients that the optimizer has already clipped to ±1, so its
typical magnitude sits near 1e-8 while its maximum is 0.73. Spanning that
with a flat fixed-point grid is what costs the bits.

## Replication changes several verdicts

Rungs near a cliff were rerun across the five seeds. Single-seed results
there are not trustworthy:

| Rung | seed-42 verdict | diverged | median | Corrected |
| --- | --- | ---: | ---: | --- |
| `m=22` | PASS (2.5425) | 4/5 | 7.681 | **FAIL** — seed 42 was lucky |
| `m=24` | PASS (2.5877) | 1/5 | 2.5877 | **marginal** |
| `v=30/32` | FAIL (35.56) | 5/5 | 31.425 | FAIL confirmed |
| `v=40` | PASS (2.4577) | 0/5 | 2.5006 | PASS confirmed |

`results/state_ladder.csv` records single-seed verdicts. Where the two
disagree, `results/replication.json` supersedes it.

## Configurations that converge

All configurations below converged on all five seeds (`make replicate` for
the first three, `make replicate-int8` for config C). Config C has a wider
five-seed spread than the reference; it remains far below the 5.0 divergence
threshold, but the extra variability is part of the result:

| Configuration | median | min | max | spread | bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| unrounded reference | 2.5497 | 2.3528 | 2.7284 | 0.3756 | 456,704 |
| `p=12/16,g=11/16` | 2.5129 | 2.2968 | 2.6945 | 0.3977 | 285,440 |
| `p=12/16,g=11/16,m=24/32,v=30/32` | 2.4705 | 2.3737 | 2.7047 | 0.3310 | 171,264 |
| `p=12/16,g=11/16,m=24/32,v=20/16:sqrt` | 2.6034 | 2.3361 | 2.6653 | 0.3292 | 142,720 |
| **config C:** `p=12/16,g=2/8,m=24/32,v=30/32` | **2.3931** | **2.3315** | **2.8695** | **0.5380** | **156,992** |

Config C is the accepted configuration and the one pinned in the
ordered-state oracle. Its second moment is the linear `v=30/32`
representation; it does not use `:sqrt`.

## What that does to the memory budget

| Configuration | Bytes | of Q16.48 |
| --- | ---: | ---: |
| Q16.48 reference | 456,704 | 100.0% |
| `p`,`g` in int16 | 285,440 | 62.5% |
| candidate-A | 171,264 | 37.5% |
| candidate-B | 142,720 | 31.3% |
| config C | 156,992 | 34.4% |

Q16.48 training state is 456,704 bytes before activations, the
228,145-byte corpus, or shuffle state. That footprint is what put
end-to-end training out of reach for the memory budget of an internal,
unpublished project built on this trainer; config C holds the same four
arrays in about a third of it. Candidate-B is smaller still, but it relies
on the experimental `:sqrt` second-moment representation, which config C
avoids.

## The most interesting open question

`v=30/32` diverges on 5 of 5 seeds on its own, yet candidate-A — which
contains `v=30/32` unchanged — converges on 5 of 5. Ten runs say the
interaction is real, and it is not the direction one would guess:
narrowing `p`, `g`, and `m` alongside `v` *stabilizes* a `v` setting that
is fatal in isolation.

Until that is explained, per-array sensitivity cannot be treated as
additive, and candidate-A should be regarded as an empirical finding
rather than a derived one.

## Reproduction on a second platform

On 2026-10-20 the committed tree was rebuilt and rerun on Ubuntu 24.04,
x86-64, gcc 13.3.0, `-O2 -fwrapv -std=c11`. Every committed evidence file
came back byte-identical, including the oracle capture:

| Target | Outcome on x86-64 gcc |
| --- | --- |
| `make baseline` | both binaries emit checkpoint `466cfe9d…` |
| `make test` | 9 tests pass |
| `make sweep-state` | `state_ladder.csv` and `state_ladder.json` identical, 25/38 rungs |
| `make replicate` | `replication.json` identical |
| `make replicate-int8` | `replication-int8.json` identical |
| `make state-oracle` | state hashes `4f248e34782a6160` and `da975cbecc95c003` |

The trainer is integer-only with defined wrapping, so cross-platform
identity is expected. It is recorded because a ladder whose evidence depends
on the host that produced it would not be worth publishing.

## Caveats

- One model, 14,272 parameters, one dataset, one 5,000-step schedule.
  Nothing here extrapolates to larger models by itself.
- Five seeds is enough to catch a lucky trajectory. It is not enough to
  put a confidence interval on a 0.05 difference in final loss.
- Gradients are quantized at the optimizer boundary, which simulates a
  narrow gradient buffer written by a full-width backward pass. Rounding
  inside backward accumulation is strictly harsher and has not been run.
- Loss is compared, not sample identity. Samples are only checked for
  being name-shaped, which separates converged runs from noise and
  nothing finer.
- `eps`, `lr`, the beta constants, and every activation remain Q16.48.
  Narrowing those is a separate experiment.

## Next rungs

1. Explain the candidate-A interaction, or find it to be an artifact.
2. Widen replication on candidate-A and candidate-B to twenty seeds.
3. Round gradients inside backward accumulation rather than at the
   optimizer boundary.
4. Sweep `m` and `v` per tensor rather than globally, reusing the
   approach of `run_tensor_sensitivity.py` in `int-llm-precision-ladder`.
5. Extend the pinned config-C oracle beyond 32 steps only when a specific
   verification question needs the longer trace.
