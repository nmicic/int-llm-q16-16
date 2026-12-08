/* train_state.h — reduced-precision training state for MicroGPT.
 *
 * PURPOSE
 *   The Q16.48 oracle keeps parameters, gradients, and both Adam moment
 *   arrays as int64. For 14,272 parameters that is 4 x 14272 x 8 =
 *   456,704 bytes, more than a memory-constrained target can give the
 *   trainer. This header makes the *stored width* of each training array
 *   an experiment variable while leaving every arithmetic operation in
 *   Q16.48, so the question "how narrow can training state be?" can be
 *   answered by measurement instead of assertion.
 *
 * OFF BY DEFAULT
 *   Without -DMGPT_TRAIN_STATE every macro below is the identity and the
 *   translation unit is bit-identical to the unmodified oracle. The
 *   `make baseline` gate enforces that by reproducing the pinned
 *   5,000-step checkpoint byte for byte.
 *
 * REPRESENTATION
 *   Each array is described by (fraction_bits F, container_bits W, repr).
 *
 *     linear:  code   = round_half_away(x / 2^(48-F)), clamped to int W
 *              stored = code << (48-F)
 *
 *     sqrt:    only meaningful for the second Adam moment, which is a sum
 *              of squares and therefore never negative. The container
 *              holds sqrt(x) rather than x, which halves the dynamic
 *              range the container must span. Reconstruction squares it.
 *
 *     dither:  linear, but x is rounded up with a probability equal to
 *              its position between the two neighbouring codes, so the
 *              stored value equals x on average. An update smaller than
 *              half a quantum then moves the code sometimes instead of
 *              never. The draws come from a counter-based generator, so
 *              a dithered run is as reproducible as a rounded one.
 *
 *   Representable magnitude is 2^(W-1-F) in real units with a quantum of
 *   2^-F, so F and W trade range against resolution. That trade is the
 *   whole experiment: the second Adam moment holds g^2 with |g| <= 1 by
 *   the optimizer's own clip, so it must span roughly 1e-9 to 1 --- about
 *   30 bits of dynamic range --- in whatever container it is given.
 *
 * INSTRUMENTATION
 *   Every store records whether it saturated the container and whether it
 *   flushed a nonzero value to zero. Underflow on the second moment is
 *   the specific failure this spike exists to locate: when both v_hat and
 *   eps quantize to zero, Adam's denominator is zero.
 */

#ifndef MGPT_TRAIN_STATE_H
#define MGPT_TRAIN_STATE_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TRS_ARRAY_P 0   /* parameters      */
#define TRS_ARRAY_G 1   /* gradients       */
#define TRS_ARRAY_M 2   /* Adam 1st moment */
#define TRS_ARRAY_V 3   /* Adam 2nd moment */
#define TRS_ARRAY_N 4

#define TRS_REPR_LINEAR 0
#define TRS_REPR_SQRT   1
#define TRS_REPR_DITHER 2

typedef struct {
    int      fraction_bits;    /* retained fractional bits, 0..48        */
    int      container_bits;   /* stored code width, 2..64               */
    int      repr;             /* TRS_REPR_*                             */
    int      active;           /* 0 = pass through untouched             */
    uint64_t stores;
    uint64_t saturations;      /* code clamped to container range        */
    uint64_t underflows;       /* nonzero input quantized to zero        */
    int64_t  max_abs_code;     /* widest code actually produced          */
} trs_array_t;

typedef struct {
    trs_array_t a[TRS_ARRAY_N];
    uint64_t    denom_zero;    /* Adam denominator quantized to zero     */
    uint64_t    dither_seed;   /* set after trs_configure(); see dither  */
    int         any_active;
} trs_state_t;

static trs_state_t trs_state;

static const char *const trs_array_name[TRS_ARRAY_N] = { "p", "g", "m", "v" };

/* ------------------------------------------------------------------ */
/*  Quantization                                                       */
/* ------------------------------------------------------------------ */

/* Round to a coarser binary grid, halfway cases away from zero. This is
 * the same rule as round_q1648() in int-llm-precision-ladder, kept
 * bit-compatible on purpose so weight-ladder and state-ladder results
 * are directly comparable. */
static inline int64_t trs_round_grid(int64_t value, int dropped) {
    if (dropped <= 0) return value;
    if (dropped >= 63) return 0;
    uint64_t quantum   = (uint64_t)1 << dropped;
    uint64_t half      = quantum >> 1;
    int      negative  = value < 0;
    uint64_t magnitude = negative ? (uint64_t)(-(value + 1)) + 1u
                                  : (uint64_t)value;
    uint64_t rounded   = ((magnitude + half) / quantum) * quantum;
    if (rounded > (uint64_t)INT64_MAX)
        rounded = (uint64_t)INT64_MAX - ((uint64_t)INT64_MAX % quantum);
    return negative ? -(int64_t)rounded : (int64_t)rounded;
}

/* The n-th draw for one array: the SplitMix64 finalizer over the seed, the
 * array and n. It depends on nothing else, so the same seed and the same
 * order of stores give the same codes on every machine. */
static inline uint64_t trs_dither_bits(uint64_t seed, int which, uint64_t n) {
    uint64_t z = seed + ((uint64_t)(which + 1) << 56)
               + (n + 1) * UINT64_C(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

/* Round to a coarser binary grid at random: up with probability
 * (value - floor) / quantum, taken from the top bits of `bits`. A value
 * already on the grid is returned unchanged. */
static inline int64_t trs_dither_grid(int64_t value, int dropped, uint64_t bits) {
    if (dropped <= 0) return value;
    if (dropped >= 63) return 0;
    uint64_t quantum = (uint64_t)1 << dropped;
    uint64_t rest    = (uint64_t)value & (quantum - 1);
    int64_t  base    = (int64_t)((uint64_t)value & ~(quantum - 1));
    if ((bits >> (64 - dropped)) < rest && base <= INT64_MAX - (int64_t)quantum)
        base += (int64_t)quantum;
    return base;
}

/* Integer sqrt of a non-negative Q16.48 value, returned in Q16.48.
 * Exact floor(sqrt(x * 2^48)) by bit-by-bit restoring square root, so it
 * introduces no error of its own beyond the final truncation. */
static inline int64_t trs_isqrt_fixed(int64_t x) {
    if (x <= 0) return 0;
    unsigned __int128 n   = (unsigned __int128)(uint64_t)x << 48;
    unsigned __int128 rem = 0, root = 0;
    for (int i = 62; i >= 0; i--) {
        rem = (rem << 2) | ((n >> (2 * i)) & 3u);
        unsigned __int128 trial = (root << 2) | 1u;
        root <<= 1;
        if (rem >= trial) { rem -= trial; root |= 1u; }
    }
    return (int64_t)(uint64_t)root;
}

static inline int64_t trs_quantize_one(trs_array_t *arr, int64_t value) {
    int dropped = 48 - arr->fraction_bits;
    int64_t rounded = arr->repr == TRS_REPR_DITHER
        ? trs_dither_grid(value, dropped,
                          trs_dither_bits(trs_state.dither_seed,
                                          (int)(arr - trs_state.a), arr->stores))
        : trs_round_grid(value, dropped);
    int64_t code    = dropped >= 63 ? 0 : (rounded >> dropped);

    if (arr->container_bits < 64) {
        int64_t limit = ((int64_t)1 << (arr->container_bits - 1)) - 1;
        if (code >  limit) { code =  limit;      arr->saturations++; }
        if (code < -limit - 1) { code = -limit - 1; arr->saturations++; }
    }

    int64_t magnitude = code < 0 ? -code : code;
    if (magnitude > arr->max_abs_code) arr->max_abs_code = magnitude;

    arr->stores++;
    if (code == 0 && value != 0) arr->underflows++;

    return dropped >= 63 ? 0 : (code << dropped);
}

static inline int64_t trs_store(int which, int64_t value) {
    trs_array_t *arr = &trs_state.a[which];
    if (!arr->active) return value;

    if (arr->repr == TRS_REPR_SQRT) {
        /* Container holds sqrt(x); reconstruction squares it back. */
        if (value <= 0) { arr->stores++; return 0; }
        int64_t root  = trs_quantize_one(arr, trs_isqrt_fixed(value));
        __int128 back = ((__int128)root * (__int128)root) >> 48;
        if (back > (__int128)INT64_MAX) return INT64_MAX;
        if (root != 0 && back == 0) return 1;   /* keep strictly positive */
        return (int64_t)back;
    }
    return trs_quantize_one(arr, value);
}

/* ------------------------------------------------------------------ */
/*  Configuration                                                      */
/* ------------------------------------------------------------------ */

/* Spec grammar, one array per comma-separated field:
 *     p=F[/W][:dither],g=F[/W],m=F[/W],v=F[/W][:sqrt]
 * Omitted arrays stay in full Q16.48. W defaults to 64 (no container
 * limit), which isolates rounding error from container saturation.
 * trs_configure() clears the dither seed; set it afterwards. */
static inline int trs_configure(const char *spec) {
    memset(&trs_state, 0, sizeof(trs_state));
    for (int i = 0; i < TRS_ARRAY_N; i++) {
        trs_state.a[i].fraction_bits  = 48;
        trs_state.a[i].container_bits = 64;
        trs_state.a[i].repr           = TRS_REPR_LINEAR;
    }
    if (!spec || !*spec) return 0;

    char buf[256];
    snprintf(buf, sizeof(buf), "%s", spec);
    for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
        while (*tok == ' ') tok++;
        int which = -1;
        for (int i = 0; i < TRS_ARRAY_N; i++)
            if (tok[0] == trs_array_name[i][0]) which = i;
        if (which < 0 || tok[1] != '=') {
            fprintf(stderr, "train-state: bad field '%s'\n", tok);
            return -1;
        }
        trs_array_t *arr = &trs_state.a[which];
        char *cursor = tok + 2;
        arr->fraction_bits = (int)strtol(cursor, &cursor, 10);
        if (*cursor == '/') arr->container_bits = (int)strtol(cursor + 1, &cursor, 10);
        if (*cursor == ':') {
            if (strcmp(cursor + 1, "sqrt") == 0) arr->repr = TRS_REPR_SQRT;
            else if (strcmp(cursor + 1, "dither") == 0) arr->repr = TRS_REPR_DITHER;
            else { fprintf(stderr, "train-state: bad repr '%s'\n", cursor + 1); return -1; }
        }
        if (arr->fraction_bits < 0 || arr->fraction_bits > 48 ||
            arr->container_bits < 2 || arr->container_bits > 64) {
            fprintf(stderr, "train-state: out of range '%s'\n", tok);
            return -1;
        }
        arr->active = 1;
        trs_state.any_active = 1;
    }
    return 0;
}

static inline void trs_report_json(FILE *out) {
    fprintf(out, "{\"active\":%d,\"denom_zero\":%llu,\"arrays\":{",
            trs_state.any_active, (unsigned long long)trs_state.denom_zero);
    for (int i = 0; i < TRS_ARRAY_N; i++) {
        const trs_array_t *arr = &trs_state.a[i];
        fprintf(out,
                "%s\"%s\":{\"active\":%d,\"fraction_bits\":%d,"
                "\"container_bits\":%d,\"repr\":\"%s\",\"stores\":%llu,"
                "\"saturations\":%llu,\"underflows\":%llu,"
                "\"max_abs_code\":%lld}",
                i ? "," : "", trs_array_name[i], arr->active,
                arr->fraction_bits, arr->container_bits,
                arr->repr == TRS_REPR_SQRT ? "sqrt" :
                arr->repr == TRS_REPR_DITHER ? "dither" : "linear",
                (unsigned long long)arr->stores,
                (unsigned long long)arr->saturations,
                (unsigned long long)arr->underflows,
                (long long)arr->max_abs_code);
    }
    fprintf(out, "}}\n");
}

#ifdef MGPT_TRAIN_STATE
#define TRS_STORE(which, x)  trs_store((which), (x))
#define TRS_DENOM_ZERO()     (trs_state.denom_zero++)
#else
#define TRS_STORE(which, x)  (x)
#define TRS_DENOM_ZERO()     ((void)0)
#endif

#endif /* MGPT_TRAIN_STATE_H */
