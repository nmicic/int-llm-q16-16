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

.PHONY: all input baseline sweep-state replicate replicate-int8 state-oracle state-oracle-verify test clean help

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
	@echo "make test         unit tests for the quantizer"
