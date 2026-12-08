CC     ?= cc
PYTHON ?= python3

# Optimization is a caller choice; the flags below define semantics and
# stay in force regardless. -fwrapv is mandatory: the oracle relies on
# defined wrapping for signed overflow.
CFLAGS          ?= -O2 -Wall -Wextra -Werror -Wno-unused-function
REQUIRED_CFLAGS := -fwrapv -std=c11
CPPFLAGS_COMMON := -Isrc -DFP_MATH_WITH_STDIO -DFP_MATH_INT128_ALIASES

BASELINE_BIN := gpt_train_baseline
STATE_BIN    := gpt_train_state
REFERENCE    := reference-model-wide.mgw
REFERENCE_SHA := 466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb

# Config D: config C with the gradient stored at 6 fractional bits instead of
# 2, in the same int8 container, rounded to nearest. Same 156,992 bytes.
CONFIG_D := p=12/16,g=6/8,m=24/32,v=30/32
# The moment arrays of config C and config D, shared by the gradient-grid runs.
MV       := m=24/32,v=30/32
# Parallel training runs of the gradient-grid targets. It changes no result.
JOBS     ?= 4

.PHONY: all input baseline sweep-state replicate replicate-int8 state-oracle state-oracle-verify \
	state-oracle-config-d state-oracle-config-d-verify verify-remote verify-remote-interrupt \
	check-host check-private \
	replicate-config-d \
	gradient-grid gradient-grid-20 gradient-shape gradient-paired gradient-counters \
	weight-view native test clean help

all: $(BASELINE_BIN) $(STATE_BIN)

# Built WITHOUT -DMGPT_TRAIN_STATE. Every hook macro is the identity, so
# this binary proves the source edits themselves changed no arithmetic.
$(BASELINE_BIN): src/microgpt_int.c src/fp_math.h src/train_state.h src/training_trace.h
	$(CC) $(CPPFLAGS) $(CPPFLAGS_COMMON) $(CFLAGS) $(REQUIRED_CFLAGS) \
		-o $@ src/microgpt_int.c

# Built WITH the hooks live. With no --train-state spec every array stays
# in Q16.48, so this binary must also reproduce the reference checkpoint.
$(STATE_BIN): src/microgpt_int.c src/fp_math.h src/train_state.h src/training_trace.h
	$(CC) $(CPPFLAGS) $(CPPFLAGS_COMMON) -DMGPT_TRAIN_STATE \
		$(CFLAGS) $(REQUIRED_CFLAGS) -o $@ src/microgpt_int.c

input.txt:
	$(PYTHON) tools/fetch_input.py

input: input.txt

# Control gate. Both binaries run the full 5,000-step schedule and must
# emit a checkpoint byte-identical to the pinned upstream training
# output. If this fails, no ladder result from this repo means anything.
baseline: $(BASELINE_BIN) $(STATE_BIN) input.txt
	$(PYTHON) tools/verify_baseline.py \
		--binaries ./$(BASELINE_BIN) ./$(STATE_BIN) \
		--expected-sha $(REFERENCE_SHA) \
		--json results/baseline.json

sweep-state: $(STATE_BIN) input.txt
	$(PYTHON) tools/run_state_ladder.py \
		--binary ./$(STATE_BIN) \
		--reference $(REFERENCE) \
		--plan rungs/state-ladder.json \
		--csv results/state_ladder.csv \
		--json results/state_ladder.json

# Near a precision cliff a single trajectory proves nothing. Every
# conclusion in RESULTS.md is required to survive these five seeds.
replicate: $(STATE_BIN) input.txt
	$(PYTHON) tools/replicate.py \
		--binary ./$(STATE_BIN) \
		--json results/replication.json \
		--specs none \
			"p=12/16,g=11/16" \
			"p=12/16,g=11/16,m=24/32,v=30/32" \
			"p=12/16,g=11/16,m=24/32,v=20/16:sqrt" \
			"m=22" "m=24" "v=30/32" "v=40" "p=16,g=16,m=16,v=16"

# The config-C selection evidence. These two specs were run separately from
# the ladder replication above; results/replication-int8.json is their output
# and RESULTS.md's headline numbers come from it.
replicate-int8: $(STATE_BIN) input.txt
	$(PYTHON) tools/replicate.py \
		--binary ./$(STATE_BIN) \
		--json results/replication-int8.json \
		--specs "p=12/16,g=3/8,m=24/32,v=20/16:sqrt" \
			"p=12/16,g=2/8,m=24/32,v=30/32"

# Ordered config-C state hashes at stop_after=1 and 32 steps. This is the
# contract a reimplementation of the quantized trainer is checked against;
# the committed capture is results/state-oracle.json.
state-oracle: $(STATE_BIN) input.txt
	$(PYTHON) tools/capture_state_oracle.py \
		--binary ./$(STATE_BIN) --short-steps 32 \
		--output results/state-oracle.json

# Recapture into build/ and require it to match the committed capture byte
# for byte. Fails if the quantized trainer's trajectory has moved.
state-oracle-verify: $(STATE_BIN) input.txt
	mkdir -p build
	$(PYTHON) tools/capture_state_oracle.py \
		--binary ./$(STATE_BIN) --short-steps 32 \
		--output build/state-oracle.json
	cmp build/state-oracle.json results/state-oracle.json \
		&& echo "STATE_ORACLE_VERIFY=PASS"

# The same contract for config D. Config C's capture above stays as it is;
# config D has its own file, results/state-oracle-config-D.json.
state-oracle-config-d: $(STATE_BIN) input.txt
	$(PYTHON) tools/capture_state_oracle.py \
		--binary ./$(STATE_BIN) --short-steps 32 \
		--spec "$(CONFIG_D)" --name config-D \
		--output results/state-oracle-config-D.json

state-oracle-config-d-verify: $(STATE_BIN) input.txt
	mkdir -p build
	$(PYTHON) tools/capture_state_oracle.py \
		--binary ./$(STATE_BIN) --short-steps 32 \
		--spec "$(CONFIG_D)" --name config-D \
		--output build/state-oracle-config-D.json
	cmp build/state-oracle-config-D.json results/state-oracle-config-D.json \
		&& echo "STATE_ORACLE_CONFIG_D_VERIFY=PASS"

# The two verifies above and the unit tests, rerun on a second machine set in the untracked
# remote.local.sh (see remote.example.sh and the header of tools/verify_remote.sh). The
# host's platform and compiler lines and the verdict lines go to results/verify-remote.txt,
# with no host name, path or date; a rerun on the same machine writes the same bytes.
REMOTE_VERIFY_TARGETS := state-oracle-verify state-oracle-config-d-verify test
verify-remote: input.txt
	sh tools/verify_remote.sh --record results/verify-remote.txt $(REMOTE_VERIFY_TARGETS)

# Opt-in, on the same machine and under the same shared lock as verify-remote: start
# verify_remote.sh, send it SIGINT during the remote build, and require exit status 130,
# REMOTE_CLEANUP=PASS and a clean check-host (the header of tools/verify_remote_interrupt.py
# says what a failure can leave). It writes nothing under results/.
verify-remote-interrupt: input.txt
	$(PYTHON) tools/verify_remote_interrupt.py

# Read-only: is a work directory or process of verify-remote left on the second machine?
check-host:
	sh tools/verify_remote.sh --check-host

# Counts, without printing them, the second machine's host, user, address and paths in the
# files a commit could publish (tracked, or untracked and not ignored).
check-private:
	sh tools/check_private.sh

# The name-shaped gate for config D: final loss and sample shape on the five
# seeds of replicate and replicate-int8.
replicate-config-d: $(STATE_BIN) input.txt
	$(PYTHON) tools/replicate.py \
		--binary ./$(STATE_BIN) \
		--json results/replication-config-D.json \
		--specs "$(CONFIG_D)"

# The gradient grid inside config C, scored on held-out documents. Every
# state keeps p=12/16,m=24/32,v=30/32 and 156,992 bytes; only the gradient
# array changes, rounded to nearest or dithered, with the parameters rounded to
# nearest or dithered. --views, --view-from and --factors only shorten the
# tool's other tables. Five seeds of the study:
gradient-grid: $(STATE_BIN) input.txt
	$(PYTHON) tools/run_weight_view.py --binary ./$(STATE_BIN) --jobs $(JOBS) \
		--views 12/16 --view-from 0 --factors "--backward-signal 8" \
		--spec "p=12/16,g=2/8,$(MV)" --spec "p=12/16,g=3/8,$(MV)" \
		--spec "p=12/16,g=4/8,$(MV)" --spec "p=12/16,g=5/8,$(MV)" \
		--spec "p=12/16,g=6/8,$(MV)" --spec "p=12/16,g=7/8,$(MV)" \
		--spec "p=12/16,g=2/8:dither,$(MV)" --spec "p=12/16,g=6/8:dither,$(MV)" \
		--spec "p=12/16,g=7/8:dither,$(MV)" --spec "p=12/16:dither,g=2/8:dither,$(MV)" \
		--spec "p=12/16:dither,g=6/8,$(MV)" --spec "p=12/16:dither,g=7/8,$(MV)" \
		--spec "p=12/16:dither,g=6/8:dither,$(MV)" --spec "p=12/16:dither,g=7/8:dither,$(MV)" \
		--json results/gradient-grid-5seeds.json

# Twenty more seeds for the states that matter, and g=6/8 with the other
# three arrays at full width.
gradient-grid-20: $(STATE_BIN) input.txt
	$(PYTHON) tools/run_weight_view.py --binary ./$(STATE_BIN) --jobs $(JOBS) \
		--views 12/16 --view-from 0 --factors "--backward-signal 8" \
		--seeds 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 \
		--spec "p=12/16,g=2/8,$(MV)" --spec "p=12/16,g=5/8,$(MV)" \
		--spec "p=12/16,g=6/8,$(MV)" --spec "p=12/16,g=7/8,$(MV)" \
		--spec "p=12/16,g=2/8:dither,$(MV)" --spec "p=12/16:dither,g=2/8:dither,$(MV)" \
		--spec "p=12/16:dither,g=6/8,$(MV)" --spec "g=6/8" \
		--json results/gradient-grid-20seeds.json

# Container and finer grids for the gradient: six fractional bits in two
# bytes, and 7 to 14 fractional bits, on ten seeds.
gradient-shape: $(STATE_BIN) input.txt
	$(PYTHON) tools/run_weight_view.py --binary ./$(STATE_BIN) --jobs $(JOBS) \
		--views 12/16 --view-from 0 --factors "--backward-signal 8" \
		--seeds 42 7 1337 20260826 99991 101 102 103 104 105 \
		--spec "p=12/16,g=6/8,$(MV)" --spec "p=12/16,g=6/16,$(MV)" \
		--spec "p=12/16,g=7/16,$(MV)" --spec "p=12/16,g=8/16,$(MV)" \
		--spec "p=12/16,g=10/16,$(MV)" --spec "p=12/16,g=14/16,$(MV)" \
		--json results/gradient-shape-10seeds.json

# Paired held-out differences per seed from the three files above: every
# state against full width, then the comparisons RESULTS.md quotes (A minus B).
gradient-paired:
	$(PYTHON) tools/paired.py \
		results/gradient-grid-5seeds.json results/gradient-grid-20seeds.json \
		results/gradient-shape-10seeds.json --baseline full \
		--pair "$(CONFIG_D)" "p=12/16:dither,g=2/8:dither,$(MV)" \
		--pair "$(CONFIG_D)" "p=12/16,g=5/8,$(MV)" \
		--pair "$(CONFIG_D)" "p=12/16,g=7/8,$(MV)" \
		--pair "$(CONFIG_D)" "g=6/8" \
		--pair "p=12/16:dither,g=6/8,$(MV)" "$(CONFIG_D)" \
		--pair "p=12/16:dither,g=2/8:dither,$(MV)" "p=12/16,g=2/8:dither,$(MV)" \
		--pair "p=12/16,g=6/16,$(MV)" "$(CONFIG_D)" \
		--json results/gradient-paired.json

# The quantizer's counters (stores, saturations, nonzero values stored as
# zero) after a full run at seed 42, for config C with each gradient grid.
COUNTER_SEED  ?= 42
COUNTER_GRIDS ?= 2/8 5/8 6/8 7/8 10/16 11/16 12/16 14/16
gradient-counters: $(STATE_BIN) input.txt
	mkdir -p results/gradient-counters
	for grid in $(COUNTER_GRIDS); do \
		./$(STATE_BIN) --seed $(COUNTER_SEED) --train-state "p=12/16,g=$$grid,$(MV)" \
			--report-json "results/gradient-counters/g$$(echo $$grid | tr / -).json" \
			> /dev/null || exit 1; \
	done

# Experiment: routes to a narrow weight grid and whole training states,
# scored on documents the training pass never visited. A view that drops no
# bits must first reproduce the pinned checkpoint.
weight-view: $(STATE_BIN) input.txt
	$(PYTHON) tools/run_weight_view.py \
		--binary ./$(STATE_BIN) \
		--expected-sha $(REFERENCE_SHA) \
		--json results/weight-view.json

# Does a trained checkpoint go into the precision ladder's strict two-byte
# packer as it is, and does the packed model reproduce every logit?
# Needs PRECISION_LADDER=<checkout of int-llm-precision-ladder> and numpy.
native: $(STATE_BIN) input.txt
	@test -n "$(PRECISION_LADDER)" || { echo "set PRECISION_LADDER to a checkout of int-llm-precision-ladder"; exit 2; }
	$(PYTHON) tools/check_native.py \
		--binary ./$(STATE_BIN) \
		--precision-ladder $(PRECISION_LADDER) \
		--json results/native.json

test: $(STATE_BIN)
	$(PYTHON) -I -B -m unittest discover -s tests -v

clean:
	rm -f $(BASELINE_BIN) $(STATE_BIN)

help:
	@echo "make input        fetch the pinned makemore corpus"
	@echo "make baseline     control gate: reproduce the pinned checkpoint"
	@echo "make sweep-state  run the training-state precision ladder"
	@echo "make replicate    re-run key rungs across five seeds"
	@echo "make replicate-int8  re-run the two config-C selection specs across five seeds"
	@echo "make state-oracle    capture ordered config-C state hashes"
	@echo "make state-oracle-verify  recapture and compare against the committed capture"
	@echo "make state-oracle-config-d         capture ordered config-D state hashes"
	@echo "make state-oracle-config-d-verify  recapture config D and compare against its committed capture"
	@echo "make verify-remote  both verifies and the tests on a second machine (remote.local.sh)"
	@echo "make verify-remote-interrupt  opt-in: interrupt verify-remote during its build, require a clean stop"
	@echo "make check-host     read-only: is anything of verify-remote left on that machine"
	@echo "make check-private  count that machine's details in the files a commit could publish"
	@echo "make replicate-config-d  final loss and sample shape of config D across five seeds"
	@echo "make gradient-grid    gradient grids inside config C, held-out loss, five seeds (JOBS=4)"
	@echo "make gradient-grid-20 the main gradient states on seeds 101 to 120"
	@echo "make gradient-shape   gradient container and finer grids, ten seeds"
	@echo "make gradient-paired  paired per-seed table from the three gradient files"
	@echo "make gradient-counters  quantizer counters at seed 42 for each gradient grid"
	@echo "make weight-view  compare rounding after training, a weight view and stored grids"
	@echo "make native       pack trained checkpoints as two-byte codes without rounding (PRECISION_LADDER=dir)"
	@echo "make test         unit tests: quantizer, trace, oracle capture, remote tools, PROVENANCE.md hashes"
