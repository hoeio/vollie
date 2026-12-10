// memo-20 T14 (ET3), Tom: G2's grouped kernel (Ebony's E2: one weight scale per 64 weights, the integer sum taken across the
// block pair, an activation scale per 64) at k = 1 and k = 2, in T1's bench. Scratch bench, not runtime code.
// Layout: per 64 weights one fp16 scale D and 32 bytes of nibbles (two Q4_0 halves, ggml's nibble order); escaped pairs (pairs
// whose two Q4_0 scales do not share well; ~1 % by Ebony's rule) carry D = 0 in the main array and keep their two scales in an
// escape list that a fix-up loop adds after the main loop. Activation: int8 per weight, one float scale per 64, and 0017's
// bias trick per 64 (c64 = -8 * the lane sums of y; per 32 for the escape path), so nibbles are used unsigned.
// Per pair the main loop is: 2 AND, 2 USHR, 4 SDOT (one int32x4 chain), 1 SCVTF, 1 FMLA, plus the scalar D * dy.
// Identity: every output is bit-equal to a scalar reference of the same arithmetic (exact integer lane sums, fmaf per lane,
// vaddvq as (l0 + l1) + (l2 + l3)); asserted on every row, position and trial. Also checked against the float dot of the
// dequantised values (a sanity bound, not identity).
// host:  cc -O3 -march=armv8.2-a+dotprod+fp16 -I../memo-19-work tom_t14_g2.c -o t14 && ./t14 [rows=448] [reps=200] [trials=15] [esc_per_mille=10]
// asm:   <ndk>/aarch64-linux-android28-clang -O3 -march=armv8.2-a+dotprod+fp16 -DASM_ONLY -I../memo-19-work -S tom_t14_g2.c
#define T1_INCLUDED
#define ASM_ONLY
#include "tom_t1_kpos.c"      // 0017's prep / dot_k1 / dot_k2 and stock (memo-19 T1), unchanged
#undef ASM_ONLY
#include <math.h>

typedef struct { int32_t pair; float d0, d1; } g2_esc;

// activation prep per 64: c64 (bias, int32x4 per pair), c32 (per block, for escapes), dy64
__attribute__((noinline)) void g2_prep(int np, const int8_t *restrict y, int32_t *restrict c64, int32_t *restrict c32) {
    const int8x16_t m8 = vdupq_n_s8(-8);
    for (int p = 0; p < np; p++) {
        const int8_t *q = y + 64 * p;
        const int32x4_t a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q), m8), vld1q_s8(q + 16), m8);
        const int32x4_t b = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q + 32), m8), vld1q_s8(q + 48), m8);
        vst1q_s32(c32 + 8 * p, a); vst1q_s32(c32 + 8 * p + 4, b); vst1q_s32(c64 + 4 * p, vaddq_s32(a, b));
    }
}

static inline float hsum(float32x4_t v) { return vaddvq_f32(v); }

#define G2_ESCAPES(S, Y, C32, DY)                                                                                              \
    for (int e = 0; e < ne; e++) {                                                                                             \
        const int p = esc[e].pair; const uint8x16_t v0 = vld1q_u8(qs + 32 * p), v1 = vld1q_u8(qs + 32 * p + 16);             \
        const int8_t *q = (Y) + 64 * p;                                                                                        \
        const int32x4_t a = vdotq_s32(vdotq_s32(vld1q_s32((C32) + 8 * p), vreinterpretq_s8_u8(vandq_u8(v0, m4b)), vld1q_s8(q)), \
                                      vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), vld1q_s8(q + 16));                              \
        const int32x4_t b = vdotq_s32(vdotq_s32(vld1q_s32((C32) + 8 * p + 4), vreinterpretq_s8_u8(vandq_u8(v1, m4b)), vld1q_s8(q + 32)), \
                                      vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)), vld1q_s8(q + 48));                              \
        S = vfmaq_n_f32(S, vcvtq_f32_s32(a), esc[e].d0 * (DY)[p]);                                                             \
        S = vfmaq_n_f32(S, vcvtq_f32_s32(b), esc[e].d1 * (DY)[p]);                                                             \
    }

// one position. np even.
__attribute__((noinline)) float g2_k1(int np, const uint8_t *restrict qs, const __fp16 *restrict D, const g2_esc *restrict esc, int ne,
                                      const int8_t *restrict y, const int32_t *restrict c64, const int32_t *restrict c32, const float *restrict dy) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f), se = vdupq_n_f32(0.0f);
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    for (int p = 0; p + 1 < np; p += 2) {
        const uint8x16_t a0 = vld1q_u8(qs + 32 * p), a1 = vld1q_u8(qs + 32 * p + 16), b0 = vld1q_u8(qs + 32 * p + 32), b1 = vld1q_u8(qs + 32 * p + 48);
        const int8_t *q = y + 64 * p;
        int32x4_t A = vld1q_s32(c64 + 4 * p), B = vld1q_s32(c64 + 4 * p + 4);
        A = vdotq_s32(A, vreinterpretq_s8_u8(vandq_u8(a0, m4b)), vld1q_s8(q));
        A = vdotq_s32(A, vreinterpretq_s8_u8(vshrq_n_u8(a0, 4)), vld1q_s8(q + 16));
        A = vdotq_s32(A, vreinterpretq_s8_u8(vandq_u8(a1, m4b)), vld1q_s8(q + 32));
        A = vdotq_s32(A, vreinterpretq_s8_u8(vshrq_n_u8(a1, 4)), vld1q_s8(q + 48));
        B = vdotq_s32(B, vreinterpretq_s8_u8(vandq_u8(b0, m4b)), vld1q_s8(q + 64));
        B = vdotq_s32(B, vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), vld1q_s8(q + 80));
        B = vdotq_s32(B, vreinterpretq_s8_u8(vandq_u8(b1, m4b)), vld1q_s8(q + 96));
        B = vdotq_s32(B, vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), vld1q_s8(q + 112));
        s0 = vfmaq_n_f32(s0, vcvtq_f32_s32(A), (float)D[p] * dy[p]);
        s1 = vfmaq_n_f32(s1, vcvtq_f32_s32(B), (float)D[p + 1] * dy[p + 1]);
    }
    G2_ESCAPES(se, y, c32, dy)
    return (hsum(s0) + hsum(s1)) + hsum(se);
}

// two positions: the row is unpacked once
__attribute__((noinline)) void g2_k2(int np, float *restrict out, const uint8_t *restrict qs, const __fp16 *restrict D, const g2_esc *restrict esc, int ne,
                                     const int8_t *const *restrict y, const int32_t *const *restrict c64, const int32_t *const *restrict c32, const float *const *restrict dy) {
    float32x4_t s0[2], s1[2], se[2];
    for (int j = 0; j < 2; j++) s0[j] = s1[j] = se[j] = vdupq_n_f32(0.0f);
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    for (int p = 0; p + 1 < np; p += 2) {
        const uint8x16_t a0 = vld1q_u8(qs + 32 * p), a1 = vld1q_u8(qs + 32 * p + 16), b0 = vld1q_u8(qs + 32 * p + 32), b1 = vld1q_u8(qs + 32 * p + 48);
        const int8x16_t al0 = vreinterpretq_s8_u8(vandq_u8(a0, m4b)), ah0 = vreinterpretq_s8_u8(vshrq_n_u8(a0, 4));
        const int8x16_t al1 = vreinterpretq_s8_u8(vandq_u8(a1, m4b)), ah1 = vreinterpretq_s8_u8(vshrq_n_u8(a1, 4));
        const int8x16_t bl0 = vreinterpretq_s8_u8(vandq_u8(b0, m4b)), bh0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
        const int8x16_t bl1 = vreinterpretq_s8_u8(vandq_u8(b1, m4b)), bh1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
        const float Da = (float)D[p], Db = (float)D[p + 1];
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 2; j++) {
            const int8_t *q = y[j] + 64 * p;
            int32x4_t A = vld1q_s32(c64[j] + 4 * p), B = vld1q_s32(c64[j] + 4 * p + 4);
            A = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(A, al0, vld1q_s8(q)), ah0, vld1q_s8(q + 16)), al1, vld1q_s8(q + 32)), ah1, vld1q_s8(q + 48));
            B = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(B, bl0, vld1q_s8(q + 64)), bh0, vld1q_s8(q + 80)), bl1, vld1q_s8(q + 96)), bh1, vld1q_s8(q + 112));
            s0[j] = vfmaq_n_f32(s0[j], vcvtq_f32_s32(A), Da * dy[j][p]);
            s1[j] = vfmaq_n_f32(s1[j], vcvtq_f32_s32(B), Db * dy[j][p + 1]);
        }
    }
    for (int j = 0; j < 2; j++) { float32x4_t S = se[j]; G2_ESCAPES(S, y[j], c32[j], dy[j]) se[j] = S; }
    for (int j = 0; j < 2; j++) out[j] = (hsum(s0[j]) + hsum(s1[j])) + hsum(se[j]);
}

#ifndef ASM_ONLY
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rs = 88172645463325252ull; static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
// scalar reference of the same arithmetic
static float g2_ref(int np, const uint8_t *qs, const __fp16 *D, const g2_esc *esc, int ne, const int8_t *y, const float *dy) {
    float s[3][4] = { { 0 } };
    for (int p = 0; p < np; p++) {
        int32_t lane[4] = { 0 };
        for (int h = 0; h < 2; h++) for (int i = 0; i < 16; i++) {
            const uint8_t b = qs[32 * p + 16 * h + i];
            lane[i / 4] += ((b & 15) - 8) * y[64 * p + 32 * h + i] + ((b >> 4) - 8) * y[64 * p + 32 * h + 16 + i];
        }
        for (int l = 0; l < 4; l++) s[p & 1][l] = fmaf((float)lane[l], (float)D[p] * dy[p], s[p & 1][l]);
    }
    for (int e = 0; e < ne; e++) {
        const int p = esc[e].pair;
        for (int h = 0; h < 2; h++) {
            int32_t lane[4] = { 0 };
            for (int i = 0; i < 16; i++) {
                const uint8_t b = qs[32 * p + 16 * h + i];
                lane[i / 4] += ((b & 15) - 8) * y[64 * p + 32 * h + i] + ((b >> 4) - 8) * y[64 * p + 32 * h + 16 + i];
            }
            for (int l = 0; l < 4; l++) s[2][l] = fmaf((float)lane[l], (h ? esc[e].d1 : esc[e].d0) * dy[p], s[2][l]);
        }
    }
    float r[3]; for (int k = 0; k < 3; k++) r[k] = (s[k][0] + s[k][1]) + (s[k][2] + s[k][3]);
    return (r[0] + r[1]) + r[2];
}

int main(int argc, char **argv) {
    const int cols = 4096, rows = argc > 1 ? atoi(argv[1]) : 448, reps = argc > 2 ? atoi(argv[2]) : 200, trials = argc > 3 ? atoi(argv[3]) : 15;
    const int pm = argc > 4 ? atoi(argv[4]) : 10;
    const int nb = cols / 32, np = cols / 64; const size_t rb = (size_t)nb * sizeof(block_q4_0);
    // Q4_0 rows (0017's arms) and G2 rows with the same nibbles
    block_q4_0 *W = malloc(rows * rb); uint8_t *Q = malloc((size_t)rows * np * 32); __fp16 *Dg = malloc(sizeof(__fp16) * rows * np);
    g2_esc *E = malloc(sizeof(g2_esc) * rows * np); int *ne = calloc(rows, sizeof(int)), *eo = calloc(rows, sizeof(int));
    int tot = 0;
    for (int r = 0; r < rows; r++) {
        eo[r] = tot;
        for (int b = 0; b < nb; b++) { block_q4_0 *x = &W[(size_t)r * nb + b]; x->d = (__fp16)(0.001f + (rnd() % 1000) * 1e-5f);
            for (int j = 0; j < 16; j++) x->qs[j] = rnd(); memcpy(Q + ((size_t)r * np + b / 2) * 32 + 16 * (b & 1), x->qs, 16); }
        for (int p = 0; p < np; p++) {
            const int escp = (int)(rnd() % 1000) < pm;
            Dg[(size_t)r * np + p] = escp ? (__fp16)0.0f : (__fp16)(0.5f * ((float)W[(size_t)r * nb + 2 * p].d + (float)W[(size_t)r * nb + 2 * p + 1].d));
            if (escp) { E[tot++] = (g2_esc){ p, (float)W[(size_t)r * nb + 2 * p].d, (float)W[(size_t)r * nb + 2 * p + 1].d }; ne[r]++; }
        }
    }
    // activations: Q8_0 for 0017 (per 32) and G2's int8 per 64 with one scale (the same codes; the scale is the pair's first)
    block_q8_0 *Y[2]; int32_t *C[2]; float *DY[2]; int8_t *Yg[2]; int32_t *C64[2], *C32[2]; float *DYg[2];
    for (int k = 0; k < 2; k++) {
        Y[k] = malloc(nb * sizeof(block_q8_0)); C[k] = malloc(nb * 16); DY[k] = malloc(nb * 4);
        Yg[k] = malloc(cols); C64[k] = malloc(np * 16); C32[k] = malloc(np * 32); DYg[k] = malloc(np * 4);
        for (int b = 0; b < nb; b++) { Y[k][b].d = (__fp16)(0.01f + (rnd() % 100) * 1e-3f); for (int j = 0; j < 32; j++) Y[k][b].qs[j] = (int8_t)(rnd() % 255 - 127); }
        Y[k][k].qs[0] = -128; for (int j = 0; j < 32; j++) Y[k][k + 1].qs[j] = 127;
        for (int b = 0; b < nb; b++) memcpy(Yg[k] + 32 * b, Y[k][b].qs, 32);
        for (int p = 0; p < np; p++) DYg[k][p] = (float)Y[k][2 * p].d;
        g2_prep(np, Yg[k], C64[k], C32[k]); prep(nb, Y[k], C[k], DY[k]);
    }
    // identity against the scalar reference, and a sanity bound against the float dot of the dequantised G2 values
    float *o = malloc(sizeof(float) * rows * 2), *ref = malloc(sizeof(float) * rows * 2);
    double worst = 0;
    for (int r = 0; r < rows; r++) for (int k = 0; k < 2; k++) {
        const uint8_t *q = Q + (size_t)r * np * 32; const __fp16 *d = Dg + (size_t)r * np;
        ref[2 * r + k] = g2_ref(np, q, d, E + eo[r], ne[r], Yg[k], DYg[k]);
        const float a = g2_k1(np, q, d, E + eo[r], ne[r], Yg[k], C64[k], C32[k], DYg[k]);
        assert(memcmp(&a, &ref[2 * r + k], 4) == 0);
        double fl = 0, mag = 0;
        for (int p = 0; p < np; p++) {
            float dw0 = (float)d[p], dw1 = dw0;
            for (int e = 0; e < ne[r]; e++) if (E[eo[r] + e].pair == p) { dw0 = E[eo[r] + e].d0; dw1 = E[eo[r] + e].d1; }
            for (int i = 0; i < 64; i++) { const uint8_t b = q[32 * p + 16 * (i / 32) + (i % 16)]; const int w = ((i % 32) < 16 ? (b & 15) : (b >> 4)) - 8;
                const double t = (double)w * (i < 32 ? dw0 : dw1) * Yg[k][64 * p + i] * DYg[k][p]; fl += t; mag += fabs(t); } }
        const double rel = fabs(fl - a) / mag; if (rel > worst) worst = rel;
    }
    assert(worst < 1e-5);
    { const int8_t *yy[2] = { Yg[0], Yg[1] }; const int32_t *cc[2] = { C64[0], C64[1] }, *ce[2] = { C32[0], C32[1] }; const float *dd[2] = { DYg[0], DYg[1] };
      for (int r = 0; r < rows; r++) { g2_k2(np, o + 2 * r, Q + (size_t)r * np * 32, Dg + (size_t)r * np, E + eo[r], ne[r], yy, cc, ce, dd);
          assert(memcmp(o + 2 * r, ref + 2 * r, 8) == 0); } }
    printf("identity: g2_k1 and g2_k2 bit-equal to the scalar reference on %d rows x 2 positions; escapes %d of %d pairs (%.2f %%); "
           "worst |G2 - float dot| / sum|terms| %.2e\n", rows, tot, rows * np, 100.0 * tot / (rows * np), worst);
    // timing: arms 0017 k1, 0017 k2, G2 k1, G2 k2; short slices, order rotated per trial, ratios per trial to 0017 k1
    enum { NA = 4 }; const char *nm[NA] = { "0017 k1", "0017 k2", "G2 k1", "G2 k2" };
    double *tt = malloc(sizeof(double) * NA * trials), best[NA]; for (int a = 0; a < NA; a++) best[a] = 1e9;
    volatile float sink = 0;
    const block_q8_0 *yq[2] = { Y[0], Y[1] }; const int32_t *cq[2] = { C[0], C[1] }; const float *dq[2] = { DY[0], DY[1] };
    const int8_t *yy[2] = { Yg[0], Yg[1] }; const int32_t *cc[2] = { C64[0], C64[1] }, *ce[2] = { C32[0], C32[1] }; const float *dd[2] = { DYg[0], DYg[1] };
    for (int t = 0; t < trials; t++) for (int a0 = 0; a0 < NA; a0++) {
        const int a = (a0 + t) % NA; double s = now();
        for (int rep = 0; rep < reps; rep++) {
            if (a == 0) { prep(nb, Y[0], C[0], DY[0]); for (int r = 0; r < rows; r++) o[2 * r] = dot_k1(nb, (const block_q4_0 *)((const uint8_t *)W + r * rb), Y[0], C[0], DY[0]); }
            if (a == 1) { prep(nb, Y[0], C[0], DY[0]); prep(nb, Y[1], C[1], DY[1]); for (int r = 0; r < rows; r++) dot_k2(nb, o + 2 * r, (const block_q4_0 *)((const uint8_t *)W + r * rb), yq, cq, dq); }
            if (a == 2) { g2_prep(np, Yg[0], C64[0], C32[0]); for (int r = 0; r < rows; r++) o[2 * r] = g2_k1(np, Q + (size_t)r * np * 32, Dg + (size_t)r * np, E + eo[r], ne[r], Yg[0], C64[0], C32[0], DYg[0]); }
            if (a == 3) { g2_prep(np, Yg[0], C64[0], C32[0]); g2_prep(np, Yg[1], C64[1], C32[1]); for (int r = 0; r < rows; r++) g2_k2(np, o + 2 * r, Q + (size_t)r * np * 32, Dg + (size_t)r * np, E + eo[r], ne[r], yy, cc, ce, dd); }
        }
        const double e = now(); tt[t * NA + a] = e - s; if (e - s < best[a]) best[a] = e - s; sink += o[0];
        if (a >= 2) for (int r = 0; r < rows; r++) assert(memcmp(o + 2 * r, ref + 2 * r, 4 * (a - 1)) == 0);
    }
    printf("rows %d x %d hot, reps %d, %d trials, one thread (*host*: Apple M4 Pro, relative only)\n", rows, cols, reps, trials);
    double *rr = malloc(sizeof(double) * trials);
    for (int a = 0; a < NA; a++) {
        for (int t = 0; t < trials; t++) rr[t] = tt[t * NA + a] / tt[t * NA + (a == 3 ? 1 : 0)];
        qsort(rr, trials, sizeof(double), cmpd);
        printf("%-8s best ns/w/pos %.5f | time / %s: median %.3f (IQR %.3f to %.3f), best/best %.3f\n", nm[a], best[a] / ((double)rows * cols * reps * (a % 2 + 1)) * 1e9,
               a == 3 ? "0017 k2" : "0017 k1", rr[trials / 2], rr[trials / 4], rr[3 * trials / 4], best[a] / best[a == 3 ? 1 : 0]);
    }
    return sink == 12345.f;
}
#endif
