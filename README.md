# int-llm-q16-16

**Config D trained a 14,272-parameter MicroGPT end to end with state that fits in 156,992 bytes, 34.4% of the full-width Q16.48 budget.** It gave lower loss on 5,000 held-out names for every one of 25 paired seeds. Configs C and D differ only in the number of fractional bits used for each gradient. [Results](RESULTS.md) · [Paired loss measurements](results/gradient-paired.json)

| Training configuration | Gradient storage | State at the specified widths (bytes) | Mean held-out loss difference from full width |
| --- | --- | ---: | ---: |
| Full-width Q16.48 | 64 bits, 48 fractional | 456,704 | 0 (reference) |
| Config C | 8 bits, 2 fractional | 156,992 | +0.1713 |
| Config D | 8 bits, 6 fractional | 156,992 | −0.0218 |

The byte counts cover parameters, gradients and both Adam moments at their specified widths. The C trainer simulates those widths in 64-bit arrays. Rounding on each store changes the training trajectory. Config C supplies the reference trace for reimplementations. Config D also converged with name-shaped samples on all five seeds in the separate convergence check. With rounding disabled, the trainer reproduces the original checkpoint byte for byte. [Config C trace](results/state-oracle.json) · [Config D trace](results/state-oracle-config-D.json)

The C trainer and arithmetic header come through the precision ladder from the original integer MicroGPT implementation. The ladder studies stored inference weights. This project measures memory use and convergence during training. Run `make gradient-paired` with Python 3 to reproduce the loss comparisons from the recorded per-seed runs. [Original C implementation](https://github.com/nmicic/int-llm) · [Precision ladder](https://github.com/nmicic/int-llm-precision-ladder) · [Source provenance](PROVENANCE.md)

**Nenad Micic, Belgium** · [LinkedIn](https://be.linkedin.com/in/nenadmicic) · [ORCID](https://orcid.org/0009-0005-6816-8621) · [Citation and BibTeX](citation.md) · [All versions on Zenodo](https://doi.org/10.5281/zenodo.25017383)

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

<a name="related-int-llm-repositories"></a>

## All/Related int-llm repositories

| Repository | Contribution |
| --- | --- |
| [int-llm](https://github.com/nmicic/int-llm) | Provides the Q16.48 C reference for end-to-end MicroGPT training and TinyLlama-1.1B inference. |
| [int-llm-exact-inference](https://github.com/nmicic/int-llm-exact-inference) | CPU and CUDA matched the integer reference’s next-token scores on all 11 tested checkpoints, including Qwen2.5-7B-Instruct. [Benchmarks against PyTorch BF16](https://github.com/nmicic/int-llm-exact-inference/blob/6447d77fa4614942f51670f527c9884ab964458d/docs/MODEL_SUPPORT.md) |
| [int-llm-finetune](https://github.com/nmicic/int-llm-finetune) | Compares fixed-point and floating-point fine-tuning on ten pretrained checkpoints. The Phi-3-mini run trained one feed-forward layer with 75.5 million weights in a 3.82B-parameter model. [Phi-3 measurements](https://github.com/nmicic/int-llm-finetune/blob/b3fd3bd31f48e1ba0ab5e4b195fa41cbf2f9ac85/results/large-model/summary.md) |
| [int-llm-verilog](https://github.com/nmicic/int-llm-verilog) | A physical ULX3S FPGA reproduced all 417 bytes of MicroGPT inference output. In RTL simulation, training matched the quantized C reference after 32 optimizer steps. [Board captures](https://github.com/nmicic/int-llm-verilog/blob/55cfc6f24e0b4fbafa9a50e58d9c864861294169/docs/hardware/ulx3s-12f/README.md) |
| [int-llm-precision-ladder](https://github.com/nmicic/int-llm-precision-ladder) | Converts TinyLlama to mixed F11/F12 two-byte weights and checks its greedy choices against the Q16.48 reference. |
| [int-llm-q16-16](https://github.com/nmicic/int-llm-q16-16) | Measures how narrowing parameters, gradients and Adam moments changes MicroGPT training memory and held-out loss. |
| [int-llm-coordinate-permutation](https://github.com/nmicic/int-llm-coordinate-permutation) | Tests reversible changes to token, neuron, attention-head and residual-coordinate order in Llama checkpoints. |
| [int-llm-sql](https://github.com/nmicic/int-llm-sql) | Runs integer MicroGPT inference inside SQLite and compares the generated output with the C reference. |
| [int-llm-postscript](https://github.com/nmicic/int-llm-postscript) | Trains and samples MicroGPT in PostScript, reproducing the integer C checkpoint and training output byte for byte. |
| [int-llm-brainfuck](https://github.com/nmicic/int-llm-brainfuck) | Generates Brainfuck programs for integer MicroGPT inference and training and records their results against C. |
| [int-llm-viz](https://github.com/nmicic/int-llm-viz) | Shows the weights in a browser and replays all 122 recorded MicroGPT inference steps using BigInt. |

## License

Apache-2.0. See [LICENSE](LICENSE).
