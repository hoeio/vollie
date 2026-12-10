// memo-20 T12 (ET1), Tom: E6's CPU kernel in T1's bench. Scratch bench, not runtime code (the runtime hook is patch c3 0025).
// E6 layout: per row, the 16 nibble bytes of each Q4_0 block back to back (16 B per block, no scale), and per tensor an 11-bit
// index per block (packed little-endian bit stream) into a table of the tensor's distinct scales, held here as f32 (the fp16
// value converted once at load: exact). Kernel = patch 0017's one-position kernel (dot_k1 of memo-19 T1, unchanged lanes,
// float steps and order) with `(float) x->d` replaced by `table[index]`. Bytes per 32 weights 17.375 instead of 18 (x 0.9653).
// Identity: every row's output bit-equal to dot_k1 and to stock's dot (asserted on every row and trial).
// host:  cc -O3 -march=armv8.2-a+dotprod+fp16 -I../memo-19-work tom_t12_e6.c -o t12 && ./t12 [rows=448] [reps=200] [trials=31]
// asm:   <ndk>/aarch64-linux-android28-clang -O3 -march=armv8.2-a+dotprod+fp16 -DASM_ONLY -I../memo-19-work -S tom_t12_e6.c
#ifndef ASM_ONLY
#define ASM_ONLY
#include "tom_t1_kpos.c"
#undef ASM_ONLY
#else
#include "tom_t1_kpos.c"
#endif
#include <math.h>

static inline uint32_t e6_idx(const uint8_t *bits, size_t b) { uint32_t w; memcpy(&w, bits + (b >> 3), 4); return (w >> (b & 7)) & 0x7FF; }

// one position; q = the row's nibbles (16 B per block), b0 = the row's first bit (11 * first block)
__attribute__((noinline)) float e6_k1(int nb, const uint8_t *restrict q, const uint8_t *restrict bits, size_t b0, const float *restrict table,
                                      const block_q8_0 *restrict y, const int32_t *restrict c, const float *restrict dy) {
    float32x4_t sumv0 = vdupq_n_f32(0.0f), sumv1 = vdupq_n_f32(0.0f);
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    for (int ib = 0; ib + 1 < nb; ib += 2) {
        const block_q8_0 *y0 = &y[ib], *y1 = &y[ib + 1];
        const uint8x16_t v0_0 = vld1q_u8(q + 16 * ib), v0_1 = vld1q_u8(q + 16 * ib + 16);
        const float d0 = table[e6_idx(bits, b0 + 11 * (size_t)ib)], d1 = table[e6_idx(bits, b0 + 11 * (size_t)ib + 11)];
        const int32x4_t p_0 = vdotq_s32(vdotq_s32(vld1q_s32(c + 4*ib), vreinterpretq_s8_u8(vandq_u8(v0_0, m4b)), vld1q_s8(y0->qs)),
                                        vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4)), vld1q_s8(y0->qs + 16));
        const int32x4_t p_1 = vdotq_s32(vdotq_s32(vld1q_s32(c + 4*ib + 4), vreinterpretq_s8_u8(vandq_u8(v0_1, m4b)), vld1q_s8(y1->qs)),
                                        vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4)), vld1q_s8(y1->qs + 16));
        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p_0), d0 * dy[ib]);
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p_1), d1 * dy[ib + 1]);
    }
    return vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
}

// e6b: the same arithmetic, indices read 8 blocks (88 bits = 11 bytes) at a time with constant shifts (row start on a byte
// boundary: 11 * 8 bits per group). nb a multiple of 8.
#define E6B_PAIR(J, IA, IB)                                                                                                    \
    {   const int ib = g + 2 * (J); const block_q8_0 *y0 = &y[ib], *y1 = &y[ib + 1];                                          \
        const uint8x16_t v0_0 = vld1q_u8(q + 16 * ib), v0_1 = vld1q_u8(q + 16 * ib + 16);                                     \
        const int32x4_t p_0 = vdotq_s32(vdotq_s32(vld1q_s32(c + 4*ib), vreinterpretq_s8_u8(vandq_u8(v0_0, m4b)), vld1q_s8(y0->qs)), \
                                        vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4)), vld1q_s8(y0->qs + 16));                     \
        const int32x4_t p_1 = vdotq_s32(vdotq_s32(vld1q_s32(c + 4*ib + 4), vreinterpretq_s8_u8(vandq_u8(v0_1, m4b)), vld1q_s8(y1->qs)), \
                                        vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4)), vld1q_s8(y1->qs + 16));                     \
        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p_0), table[IA] * dy[ib]);                                                    \
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p_1), table[IB] * dy[ib + 1]); }
__attribute__((noinline)) float e6b_k1(int nb, const uint8_t *restrict q, const uint8_t *restrict bits, const float *restrict table,
                                       const block_q8_0 *restrict y, const int32_t *restrict c, const float *restrict dy) {
    float32x4_t sumv0 = vdupq_n_f32(0.0f), sumv1 = vdupq_n_f32(0.0f);
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    for (int g = 0; g < nb; g += 8) {
        uint64_t lo; uint32_t hi; memcpy(&lo, bits + 11 * (g / 8), 8); memcpy(&hi, bits + 11 * (g / 8) + 6, 4);
        const uint32_t i0 = lo & 0x7FF, i1 = (lo >> 11) & 0x7FF, i2 = (lo >> 22) & 0x7FF, i3 = (lo >> 33) & 0x7FF, i4 = (lo >> 44) & 0x7FF;
        const uint32_t i5 = (hi >> 7) & 0x7FF, i6 = (hi >> 18) & 0x7FF;                  /* bits 55..65 and 66..76 from byte 6 */
        uint16_t t; memcpy(&t, bits + 11 * (g / 8) + 9, 2); const uint32_t i7 = (t >> 5) & 0x7FF;   /* bits 77..87 */
        E6B_PAIR(0, i0, i1) E6B_PAIR(1, i2, i3) E6B_PAIR(2, i4, i5) E6B_PAIR(3, i6, i7)
    }
    return vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
}

#ifndef ASM_ONLY
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rs = 88172645463325252ull; static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static int cmph(const void *a, const void *b) { uint16_t x = *(const uint16_t *)a, y = *(const uint16_t *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
    const int cols = 4096, rows = argc > 1 ? atoi(argv[1]) : 448, reps = argc > 2 ? atoi(argv[2]) : 200, trials = argc > 3 ? atoi(argv[3]) : 31;
    const int nb = cols / 32; const size_t rb = (size_t)nb * sizeof(block_q4_0), nblk = (size_t)rows * nb;
    block_q4_0 *W = malloc(rows * rb);
    // scales drawn from 2,000 distinct fp16 values (the served tensors have at most 2,017: memo-20 §3)
    __fp16 pool[2000]; for (int i = 0; i < 2000; i++) pool[i] = (__fp16)(0.0005f + i * 2.5e-5f) * ((i & 1) ? -1 : 1);
    for (size_t i = 0; i < nblk; i++) { W[i].d = pool[rnd() % 2000]; for (int j = 0; j < 16; j++) W[i].qs[j] = rnd(); }
    // E6 re-lay: nibbles, sorted table of distinct bit patterns, 11-bit indices
    uint8_t *Q = malloc(nblk * 16), *bits = calloc(nblk * 11 / 8 + 8, 1);
    uint16_t *u = malloc(nblk * 2); for (size_t i = 0; i < nblk; i++) { memcpy(&u[i], &W[i].d, 2); memcpy(Q + 16 * i, W[i].qs, 16); }
    qsort(u, nblk, 2, cmph); size_t nu = 0; for (size_t i = 0; i < nblk; i++) if (!nu || u[i] != u[nu - 1]) u[nu++] = u[i];
    assert(nu <= 2048);
    float table[2048]; for (size_t i = 0; i < nu; i++) { __fp16 h; memcpy(&h, &u[i], 2); table[i] = (float)h; }
    for (size_t i = 0; i < nblk; i++) {
        uint16_t v; memcpy(&v, &W[i].d, 2); size_t lo = 0, hi = nu - 1; while (lo < hi) { size_t m = (lo + hi) / 2; if (u[m] < v) lo = m + 1; else hi = m; }
        for (int k = 0; k < 11; k++) if ((lo >> k) & 1) bits[(11 * i + k) >> 3] |= (uint8_t)(1u << ((11 * i + k) & 7));
        assert(e6_idx(bits, 11 * i) == lo);
    }
    block_q8_0 *Y = malloc(nb * sizeof(block_q8_0)); int32_t *C = malloc(nb * 16); float *DY = malloc(nb * 4);
    for (int b = 0; b < nb; b++) { Y[b].d = (__fp16)(0.01f + (rnd() % 100) * 1e-3f); for (int j = 0; j < 32; j++) Y[b].qs[j] = (int8_t)(rnd() % 255 - 127); }
    Y[0].qs[0] = -128; for (int j = 0; j < 32; j++) Y[1].qs[j] = 127;
    prep(nb, Y, C, DY);
    float *ref = malloc(4 * rows), *o = malloc(4 * rows);
    for (int r = 0; r < rows; r++) {
        const block_q4_0 *x = (const block_q4_0 *)((const uint8_t *)W + r * rb);
        ref[r] = dot_stock(nb, x, Y); const float a = dot_k1(nb, x, Y, C, DY), e = e6_k1(nb, Q + (size_t)r * nb * 16, bits, 11 * (size_t)r * nb, table, Y, C, DY);
        const float e2 = e6b_k1(nb, Q + (size_t)r * nb * 16, bits + (size_t)r * nb * 11 / 8, table, Y, C, DY);
        assert(memcmp(&a, &ref[r], 4) == 0 && memcmp(&e, &ref[r], 4) == 0 && memcmp(&e2, &ref[r], 4) == 0);
    }
    printf("identity: e6_k1 bit-equal to 0017's dot_k1 and to stock's dot on %d rows; %zu distinct scales; bytes per 32 w %.3f (Q4_0 18)\n",
           rows, nu, 16.0 + 11.0 / 8);
    enum { NA = 3 }; const char *nm[NA] = { "0017 k1", "E6 k1", "E6b k1" };
    double *tt = malloc(sizeof(double) * NA * trials), best[NA] = { 1e9, 1e9, 1e9 }; volatile float sink = 0;
    for (int t = 0; t < trials; t++) for (int a0 = 0; a0 < NA; a0++) {
        const int a = (a0 + t) % NA; double s = now();
        for (int rep = 0; rep < reps; rep++) {
            prep(nb, Y, C, DY);
            if (a == 0) for (int r = 0; r < rows; r++) o[r] = dot_k1(nb, (const block_q4_0 *)((const uint8_t *)W + r * rb), Y, C, DY);
            else if (a == 1) for (int r = 0; r < rows; r++) o[r] = e6_k1(nb, Q + (size_t)r * nb * 16, bits, 11 * (size_t)r * nb, table, Y, C, DY);
            else for (int r = 0; r < rows; r++) o[r] = e6b_k1(nb, Q + (size_t)r * nb * 16, bits + (size_t)r * nb * 11 / 8, table, Y, C, DY);
        }
        const double e = now(); tt[t * NA + a] = e - s; if (e - s < best[a]) best[a] = e - s; sink += o[0];
        assert(memcmp(o, ref, 4 * rows) == 0);
    }
    printf("rows %d x %d hot, reps %d, %d trials, one thread (*host*: Apple M4 Pro, relative only)\n", rows, cols, reps, trials);
    double *rr = malloc(sizeof(double) * trials);
    for (int a = 1; a < NA; a++) {
        for (int t = 0; t < trials; t++) rr[t] = tt[t * NA + a] / tt[t * NA + 0];
        qsort(rr, trials, sizeof(double), cmpd);
        printf("%s / 0017 k1: median %.3f (IQR %.3f to %.3f), best/best %.3f; best ns/w %.5f vs %.5f\n", nm[a], rr[trials / 2], rr[trials / 4], rr[3 * trials / 4],
               best[a] / best[0], best[a] / ((double)rows * cols * reps) * 1e9, best[0] / ((double)rows * cols * reps) * 1e9);
    }
    (void)nm; return sink == 12345.f;
}
#endif
