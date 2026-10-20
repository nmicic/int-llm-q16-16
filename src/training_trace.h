/* training_trace.h — argument-gated ordered training-state observers.
 *
 * This header is included from microgpt_int.c only in MGPT_TRAIN_STATE
 * builds, after all model tensors and activation buffers are declared.
 * Observers use canonical little-endian FNV-1a and never consume RNG state
 * or write model state. With no --state-hashes argument every entry point is
 * a no-op.
 */

#ifndef MGPT_TRAINING_TRACE_H
#define MGPT_TRAINING_TRACE_H

#define MGPT_TRACE_FNV_OFFSET UINT64_C(14695981039346656037)
#define MGPT_TRACE_FNV_PRIME  UINT64_C(1099511628211)

typedef struct {
    const fixed_t *p;
    const fixed_t *g;
    const fixed_t *m;
    const fixed_t *v;
    size_t count;
} mgpt_trace_tensor_t;

static FILE *mgpt_trace_file;
static uint64_t mgpt_trace_ordinal;
static uint64_t mgpt_trace_dataset_hash;
static uint64_t mgpt_trace_tokenizer_hash;

static uint64_t mgpt_trace_byte(uint64_t hash, uint8_t byte) {
    hash ^= byte;
    return hash * MGPT_TRACE_FNV_PRIME;
}

static uint64_t mgpt_trace_u32(uint64_t hash, uint32_t value) {
    for (int byte = 0; byte < 4; byte++) {
        hash = mgpt_trace_byte(hash, (uint8_t)(value & UINT32_C(0xff)));
        value >>= 8;
    }
    return hash;
}

static uint64_t mgpt_trace_u64(uint64_t hash, uint64_t value) {
    for (int byte = 0; byte < 8; byte++) {
        hash = mgpt_trace_byte(hash, (uint8_t)(value & UINT64_C(0xff)));
        value >>= 8;
    }
    return hash;
}

static uint64_t mgpt_trace_bytes(uint64_t hash, const void *data,
                                 size_t count) {
    const uint8_t *bytes = (const uint8_t *)data;
    for (size_t i = 0; i < count; i++)
        hash = mgpt_trace_byte(hash, bytes[i]);
    return hash;
}

static uint64_t mgpt_trace_words(uint64_t hash, const fixed_t *values,
                                 size_t count) {
    return precision_trace_hash_update(hash, values, count);
}

static int mgpt_trace_tensor_table(mgpt_trace_tensor_t *tab) {
    int n = 0;
#define MGPT_TRACE_TENSOR(P, G, M, V, N) \
    tab[n++] = (mgpt_trace_tensor_t){ (P), (G), (M), (V), (size_t)(N) }
    int es = vocab_size * N_EMBD;
    int ps = BLOCK_SIZE * N_EMBD;
    int as = N_EMBD * N_EMBD;
    int ms = MLP_DIM * N_EMBD;

    MGPT_TRACE_TENSOR(wte, d_wte, adam_m_wte, adam_v_wte, es);
    MGPT_TRACE_TENSOR(wpe, d_wpe, adam_m_wpe, adam_v_wpe, ps);
    MGPT_TRACE_TENSOR(lm_head, d_lm_head, adam_m_lm, adam_v_lm, es);
    for (int i = 0; i < N_LAYER; i++) {
        MGPT_TRACE_TENSOR(attn_wq[i], d_attn_wq[i], adam_m_wq[i],
                          adam_v_wq[i], as);
        MGPT_TRACE_TENSOR(attn_wk[i], d_attn_wk[i], adam_m_wk[i],
                          adam_v_wk[i], as);
        MGPT_TRACE_TENSOR(attn_wv[i], d_attn_wv[i], adam_m_wv[i],
                          adam_v_wv[i], as);
        MGPT_TRACE_TENSOR(attn_wo[i], d_attn_wo[i], adam_m_wo[i],
                          adam_v_wo[i], as);
        MGPT_TRACE_TENSOR(mlp_fc1[i], d_mlp_fc1[i], adam_m_fc1[i],
                          adam_v_fc1[i], ms);
        MGPT_TRACE_TENSOR(mlp_fc2[i], d_mlp_fc2[i], adam_m_fc2[i],
                          adam_v_fc2[i], ms);
    }
#undef MGPT_TRACE_TENSOR
    return n;
}

static uint64_t mgpt_trace_array_component(int which) {
    mgpt_trace_tensor_t tab[MGPT_NUM_WEIGHTS];
    int count = mgpt_trace_tensor_table(tab);
    uint64_t hash = MGPT_TRACE_FNV_OFFSET;
    for (int i = 0; i < count; i++) {
        const fixed_t *values = NULL;
        if (which == TRS_ARRAY_P) values = tab[i].p;
        if (which == TRS_ARRAY_G) values = tab[i].g;
        if (which == TRS_ARRAY_M) values = tab[i].m;
        if (which == TRS_ARRAY_V) values = tab[i].v;
        hash = mgpt_trace_words(hash, values, tab[i].count);
    }
    return hash;
}

/* Canonical parsed-dataset stream: LE document count followed by, for every
 * document in current order, LE byte length and the unpadded bytes. */
static uint64_t mgpt_trace_docs(void) {
    uint64_t hash = MGPT_TRACE_FNV_OFFSET;
    hash = mgpt_trace_u32(hash, (uint32_t)num_docs);
    for (int i = 0; i < num_docs; i++) {
        size_t length = strlen(docs[i]);
        hash = mgpt_trace_u32(hash, (uint32_t)length);
        hash = mgpt_trace_bytes(hash, docs[i], length);
    }
    return hash;
}

static uint64_t mgpt_trace_tokenizer(void) {
    uint64_t hash = MGPT_TRACE_FNV_OFFSET;
    hash = mgpt_trace_u32(hash, (uint32_t)num_uchars);
    hash = mgpt_trace_bytes(hash, uchars_arr, (size_t)num_uchars);
    hash = mgpt_trace_u32(hash, (uint32_t)vocab_size);
    hash = mgpt_trace_u32(hash, (uint32_t)BOS);
    return hash;
}

static uint64_t mgpt_trace_tokens(int n, const int *tokens) {
    uint64_t hash = MGPT_TRACE_FNV_OFFSET;
    hash = mgpt_trace_u32(hash, (uint32_t)n);
    for (int i = 0; i <= n; i++)
        hash = mgpt_trace_u32(hash, (uint32_t)tokens[i]);
    return hash;
}

static uint64_t mgpt_trace_activations(int n) {
    uint64_t hash = MGPT_TRACE_FNV_OFFSET;
#define MGPT_TRACE_WORDS(P, N) \
    hash = mgpt_trace_words(hash, (const fixed_t *)(P), (size_t)(N))
    MGPT_TRACE_WORDS(fwd_emb, n * N_EMBD);
    MGPT_TRACE_WORDS(fwd_rms_init, n);
    MGPT_TRACE_WORDS(fwd_rms_ms_init, n);
    MGPT_TRACE_WORDS(fwd_x_in, n * N_EMBD);
    MGPT_TRACE_WORDS(fwd_rms_attn, n);
    MGPT_TRACE_WORDS(fwd_rms_ms_attn, n);
    MGPT_TRACE_WORDS(fwd_xn_attn, n * N_EMBD);
    MGPT_TRACE_WORDS(fwd_q, n * N_EMBD);
    MGPT_TRACE_WORDS(fwd_k, n * N_EMBD);
    MGPT_TRACE_WORDS(fwd_v, n * N_EMBD);
    for (int t = 0; t < n; t++)
        for (int h = 0; h < N_HEAD; h++)
            MGPT_TRACE_WORDS(fwd_attn_w[t][h], t + 1);
    MGPT_TRACE_WORDS(fwd_attn_out, n * N_EMBD);
    MGPT_TRACE_WORDS(fwd_x_mid, n * N_EMBD);
    MGPT_TRACE_WORDS(fwd_rms_mlp, n);
    MGPT_TRACE_WORDS(fwd_rms_ms_mlp, n);
    MGPT_TRACE_WORDS(fwd_xn_mlp, n * N_EMBD);
    MGPT_TRACE_WORDS(fwd_mlp_pre, n * MLP_DIM);
    MGPT_TRACE_WORDS(fwd_mlp_post, n * MLP_DIM);
    MGPT_TRACE_WORDS(fwd_x_out, n * N_EMBD);
    for (int t = 0; t < n; t++)
        MGPT_TRACE_WORDS(fwd_probs[t], vocab_size);
#undef MGPT_TRACE_WORDS
    return hash;
}

static uint64_t mgpt_trace_backward(int n) {
    uint64_t hash = MGPT_TRACE_FNV_OFFSET;
    hash = mgpt_trace_words(hash, (const fixed_t *)bwd_dk,
                            (size_t)n * N_EMBD);
    hash = mgpt_trace_words(hash, (const fixed_t *)bwd_dv,
                            (size_t)n * N_EMBD);
    hash = mgpt_trace_words(hash, (const fixed_t *)bwd_dq,
                            (size_t)n * N_EMBD);
    hash = mgpt_trace_words(hash, (const fixed_t *)bwd_d_res,
                            (size_t)n * N_EMBD);
    return hash;
}

static uint64_t mgpt_trace_state_hash(uint64_t params, uint64_t gradients,
                                      uint64_t adam_m, uint64_t adam_v,
                                      fixed_t beta1_pow, fixed_t beta2_pow,
                                      fixed_t loss, fixed_t learning_rate) {
    uint64_t hash = MGPT_TRACE_FNV_OFFSET;
    hash = mgpt_trace_u64(hash, params);
    hash = mgpt_trace_u64(hash, gradients);
    hash = mgpt_trace_u64(hash, adam_m);
    hash = mgpt_trace_u64(hash, adam_v);
    hash = mgpt_trace_u64(hash, (uint64_t)fp_rng_state);
    hash = mgpt_trace_u64(hash, (uint64_t)beta1_pow);
    hash = mgpt_trace_u64(hash, (uint64_t)beta2_pow);
    hash = mgpt_trace_u64(hash, (uint64_t)loss);
    hash = mgpt_trace_u64(hash, (uint64_t)learning_rate);
    return hash;
}

static uint64_t mgpt_trace_event_hash(uint64_t state, uint64_t dataset,
                                      uint64_t tokenizer, uint64_t tokens,
                                      uint64_t activations,
                                      uint64_t backward) {
    uint64_t hash = MGPT_TRACE_FNV_OFFSET;
    hash = mgpt_trace_u64(hash, state);
    hash = mgpt_trace_u64(hash, dataset);
    hash = mgpt_trace_u64(hash, tokenizer);
    hash = mgpt_trace_u64(hash, tokens);
    hash = mgpt_trace_u64(hash, activations);
    hash = mgpt_trace_u64(hash, backward);
    return hash;
}

static void mgpt_training_trace_emit(const char *stage, int step,
                                     int arrays_ready, uint64_t tokens,
                                     uint64_t activations, uint64_t backward,
                                     fixed_t loss, fixed_t beta1_pow,
                                     fixed_t beta2_pow,
                                     fixed_t learning_rate) {
    if (!mgpt_trace_file) return;

    uint64_t params = arrays_ready
        ? mgpt_trace_array_component(TRS_ARRAY_P) : 0;
    uint64_t gradients = arrays_ready
        ? mgpt_trace_array_component(TRS_ARRAY_G) : 0;
    uint64_t adam_m = arrays_ready
        ? mgpt_trace_array_component(TRS_ARRAY_M) : 0;
    uint64_t adam_v = arrays_ready
        ? mgpt_trace_array_component(TRS_ARRAY_V) : 0;
    uint64_t state = mgpt_trace_state_hash(params, gradients, adam_m, adam_v,
                                           beta1_pow, beta2_pow, loss,
                                           learning_rate);
    uint64_t event = mgpt_trace_event_hash(state, mgpt_trace_dataset_hash,
                                           mgpt_trace_tokenizer_hash, tokens,
                                           activations, backward);

    fprintf(mgpt_trace_file,
            "{\"type\":\"event\",\"ordinal\":%llu,\"stage\":\"%s\","
            "\"step\":%d,\"event_hash\":\"%016llx\","
            "\"state_hash\":\"%016llx\",\"dataset_hash\":\"%016llx\","
            "\"tokenizer_hash\":\"%016llx\",\"tokens_hash\":\"%016llx\","
            "\"params_hash\":\"%016llx\",\"gradients_hash\":\"%016llx\","
            "\"adam_m_hash\":\"%016llx\",\"adam_v_hash\":\"%016llx\","
            "\"activations_hash\":\"%016llx\",\"backward_hash\":\"%016llx\","
            "\"rng_state\":\"%016llx\",\"beta1_pow_raw\":\"%016llx\","
            "\"beta2_pow_raw\":\"%016llx\",\"loss_raw\":\"%016llx\","
            "\"learning_rate_raw\":\"%016llx\","
            "\"stores\":[%llu,%llu,%llu,%llu],"
            "\"saturations\":[%llu,%llu,%llu,%llu],"
            "\"underflows\":[%llu,%llu,%llu,%llu],"
            "\"denom_zero\":%llu}\n",
            (unsigned long long)mgpt_trace_ordinal++, stage, step,
            (unsigned long long)event, (unsigned long long)state,
            (unsigned long long)mgpt_trace_dataset_hash,
            (unsigned long long)mgpt_trace_tokenizer_hash,
            (unsigned long long)tokens, (unsigned long long)params,
            (unsigned long long)gradients, (unsigned long long)adam_m,
            (unsigned long long)adam_v, (unsigned long long)activations,
            (unsigned long long)backward,
            (unsigned long long)fp_rng_state,
            (unsigned long long)(uint64_t)beta1_pow,
            (unsigned long long)(uint64_t)beta2_pow,
            (unsigned long long)(uint64_t)loss,
            (unsigned long long)(uint64_t)learning_rate,
            (unsigned long long)trs_state.a[0].stores,
            (unsigned long long)trs_state.a[1].stores,
            (unsigned long long)trs_state.a[2].stores,
            (unsigned long long)trs_state.a[3].stores,
            (unsigned long long)trs_state.a[0].saturations,
            (unsigned long long)trs_state.a[1].saturations,
            (unsigned long long)trs_state.a[2].saturations,
            (unsigned long long)trs_state.a[3].saturations,
            (unsigned long long)trs_state.a[0].underflows,
            (unsigned long long)trs_state.a[1].underflows,
            (unsigned long long)trs_state.a[2].underflows,
            (unsigned long long)trs_state.a[3].underflows,
            (unsigned long long)trs_state.denom_zero);
    fflush(mgpt_trace_file);
}

static int mgpt_training_trace_open(const char *path, const char *spec,
                                    int stop_after) {
    if (!path) return 0;
    mgpt_trace_file = fopen(path, "w");
    if (!mgpt_trace_file) {
        fprintf(stderr, "cannot write %s\n", path);
        return -1;
    }
    mgpt_trace_ordinal = 0;
    mgpt_trace_dataset_hash = 0;
    mgpt_trace_tokenizer_hash = 0;
    fprintf(mgpt_trace_file,
            "{\"type\":\"metadata\","
            "\"schema\":\"int-llm-q16-16/training-state-hash/v1\","
            "\"hash_contract\":\"fnv1a64-little-endian\","
            "\"schedule_steps\":%d,\"stop_after\":%d,"
            "\"train_state\":\"%s\"}\n",
            MGPT_TRAIN_SCHEDULE_STEPS, stop_after, spec ? spec : "");
    return 0;
}

static void mgpt_training_trace_dataset(const char *stage, int step,
                                        int tokenizer_ready) {
    if (!mgpt_trace_file) return;
    mgpt_trace_dataset_hash = mgpt_trace_docs();
    mgpt_trace_tokenizer_hash = tokenizer_ready ? mgpt_trace_tokenizer() : 0;
    mgpt_training_trace_emit(stage, step, 0, 0, 0, 0, 0, 0, 0, 0);
}

static void mgpt_training_trace_initialized(void) {
    mgpt_training_trace_emit("initialized", 0, 1, 0, 0, 0, 0,
                             FP_ONE, FP_ONE, 0);
}

static void mgpt_training_trace_step(const char *stage, int step, int n,
                                    const int *tokens, fixed_t loss,
                                    fixed_t beta1_pow, fixed_t beta2_pow,
                                    fixed_t learning_rate,
                                    int include_activations,
                                    int include_backward) {
    if (!mgpt_trace_file) return;
    uint64_t token_hash = mgpt_trace_tokens(n, tokens);
    uint64_t activation_hash = include_activations
        ? mgpt_trace_activations(n) : 0;
    uint64_t backward_hash = include_backward
        ? mgpt_trace_backward(n) : 0;
    mgpt_training_trace_emit(stage, step, 1, token_hash, activation_hash,
                             backward_hash, loss, beta1_pow, beta2_pow,
                             learning_rate);
}

static void mgpt_training_trace_complete(int step, fixed_t loss,
                                         fixed_t beta1_pow,
                                         fixed_t beta2_pow,
                                         fixed_t learning_rate) {
    mgpt_training_trace_emit("run-complete", step, 1, 0, 0, 0, loss,
                             beta1_pow, beta2_pow, learning_rate);
}

static void mgpt_training_trace_close(void) {
    if (!mgpt_trace_file) return;
    if (fclose(mgpt_trace_file) != 0)
        fprintf(stderr, "state-hash trace close failed\n");
    mgpt_trace_file = NULL;
}

#endif /* MGPT_TRAINING_TRACE_H */
