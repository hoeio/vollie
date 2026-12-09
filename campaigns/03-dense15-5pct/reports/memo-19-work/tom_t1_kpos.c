// memo-19 T1 (memo-18 T1 with Ebony's E-T46 k = 16), Tom: a k-position no-sub Q4_0 x Q8_0 row dot on plain rows.
// Scratch bench, not runtime code (no ggml change; nothing is switched on anywhere).
// One row of Q4_0 weights is unpacked once per block pair (AND, USHR, the fp16 scale to f32) and dotted against k
// activation columns. Each position keeps patch 0017's lanes, float steps and order exactly (two accumulators, even and
// odd blocks, the same FMLA, the same final vaddvq sum), so every position must be bit-equal to the one-position 0017
// kernel and to stock's dot for that column; main() asserts this on every row and position.
// Variants for k = 16: "flat" (all 16 positions in one sweep; the compiler spills accumulators) and "tile G" (16 / G sweeps
// of G positions, each sweep re-reads the row from cache and unpacks it again).
// host:  cc -O3 -march=armv8.2-a+dotprod+fp16 tom_t1_kpos.c -o t1     ./t1 [rows=448] [reps=200] [trials=15]
// asm:   <ndk>/aarch64-linux-android28-clang -O3 -march=armv8.2-a+dotprod+fp16 -DASM_ONLY -S tom_t1_kpos.c  (the flags the
//        kit's android_armv8.2_2 module is compiled with; android/build_cpu.sh, ggml's variant table)
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <assert.h>
typedef struct { __fp16 d; uint8_t qs[16]; } block_q4_0;   // 18 bytes
typedef struct { __fp16 d; int8_t  qs[32]; } block_q8_0;   // 34 bytes

// stock ggml NEON loop (base 620d2225c, arch/arm/quants.c, nrc == 1), even nb
__attribute__((noinline)) float dot_stock(int nb, const block_q4_0 *restrict x, const block_q8_0 *restrict y) {
    float32x4_t sumv0 = vdupq_n_f32(0.0f), sumv1 = vdupq_n_f32(0.0f);
    const uint8x16_t m4b = vdupq_n_u8(0x0F); const int8x16_t s8b = vdupq_n_s8(0x8);
    for (int ib = 0; ib + 1 < nb; ib += 2) {
        const block_q4_0 *x0 = &x[ib], *x1 = &x[ib + 1]; const block_q8_0 *y0 = &y[ib], *y1 = &y[ib + 1];
        const uint8x16_t v0_0 = vld1q_u8(x0->qs), v0_1 = vld1q_u8(x1->qs);
        const int8x16_t v0_0ls = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v0_0, m4b)), s8b);
        const int8x16_t v0_0hs = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4)), s8b);
        const int8x16_t v0_1ls = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v0_1, m4b)), s8b);
        const int8x16_t v0_1hs = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4)), s8b);
        const int32x4_t p_0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), v0_0ls, vld1q_s8(y0->qs)), v0_0hs, vld1q_s8(y0->qs + 16));
        const int32x4_t p_1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), v0_1ls, vld1q_s8(y1->qs)), v0_1hs, vld1q_s8(y1->qs + 16));
        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p_0), (float)x0->d * (float)y0->d);
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p_1), (float)x1->d * (float)y1->d);
    }
    return vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
}

// patch 0017's prep and one-position kernel (ggml_vollie_q4_nosub_prep, ggml_vec_dot_q4_0_q8_0_nosub), even nb
__attribute__((noinline)) void prep(int nb, const block_q8_0 *restrict y, int32_t *restrict c, float *restrict dy) {
    const int8x16_t m8 = vdupq_n_s8(-8);
    for (int ib = 0; ib < nb; ib++) {
        vst1q_s32(c + 4*ib, vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(y[ib].qs), m8), vld1q_s8(y[ib].qs + 16), m8));
        dy[ib] = (float)y[ib].d;
    }
}
__attribute__((noinline)) float dot_k1(int nb, const block_q4_0 *restrict x, const block_q8_0 *restrict y,
                                       const int32_t *restrict c, const float *restrict dy) {
    float32x4_t sumv0 = vdupq_n_f32(0.0f), sumv1 = vdupq_n_f32(0.0f);
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    for (int ib = 0; ib + 1 < nb; ib += 2) {
        const block_q4_0 *x0 = &x[ib], *x1 = &x[ib + 1]; const block_q8_0 *y0 = &y[ib], *y1 = &y[ib + 1];
        const uint8x16_t v0_0 = vld1q_u8(x0->qs), v0_1 = vld1q_u8(x1->qs);
        const int32x4_t p_0 = vdotq_s32(vdotq_s32(vld1q_s32(c + 4*ib), vreinterpretq_s8_u8(vandq_u8(v0_0, m4b)), vld1q_s8(y0->qs)),
                                        vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4)), vld1q_s8(y0->qs + 16));
        const int32x4_t p_1 = vdotq_s32(vdotq_s32(vld1q_s32(c + 4*ib + 4), vreinterpretq_s8_u8(vandq_u8(v0_1, m4b)), vld1q_s8(y1->qs)),
                                        vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4)), vld1q_s8(y1->qs + 16));
        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p_0), (float)x0->d * dy[ib]);
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p_1), (float)x1->d * dy[ib + 1]);
    }
    return vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
}

// k positions in one sweep over the row: unpack once, then per position 2 SDOT (x2 blocks), SCVTF, FMUL, FMLA.
// y, c, dy are arrays of k column pointers (each column is prepped once, as 0017 does per column).
#define DEF_KPOS(K)                                                                                                       \
__attribute__((noinline)) void dot_k##K(int nb, float *restrict out, const block_q4_0 *restrict x,                       \
        const block_q8_0 *const *restrict y, const int32_t *const *restrict c, const float *const *restrict dy) {        \
    float32x4_t s0[K], s1[K];                                                                                             \
    for (int j = 0; j < K; j++) s0[j] = s1[j] = vdupq_n_f32(0.0f);                                                        \
    const uint8x16_t m4b = vdupq_n_u8(0x0F);                                                                              \
    for (int ib = 0; ib + 1 < nb; ib += 2) {                                                                              \
        const block_q4_0 *x0 = &x[ib], *x1 = &x[ib + 1];                                                                  \
        const uint8x16_t v0_0 = vld1q_u8(x0->qs), v0_1 = vld1q_u8(x1->qs);                                                \
        const int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(v0_0, m4b)), h0 = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));     \
        const int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(v0_1, m4b)), h1 = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));     \
        const float d0 = (float)x0->d, d1 = (float)x1->d;                                                                 \
        _Pragma("clang loop unroll(full)")                                                                                \
        for (int j = 0; j < K; j++) {                                                                                     \
            const block_q8_0 *y0 = &y[j][ib], *y1 = &y[j][ib + 1];                                                        \
            const int32x4_t p_0 = vdotq_s32(vdotq_s32(vld1q_s32(c[j] + 4*ib), l0, vld1q_s8(y0->qs)), h0, vld1q_s8(y0->qs + 16));     \
            const int32x4_t p_1 = vdotq_s32(vdotq_s32(vld1q_s32(c[j] + 4*ib + 4), l1, vld1q_s8(y1->qs)), h1, vld1q_s8(y1->qs + 16)); \
            s0[j] = vmlaq_n_f32(s0[j], vcvtq_f32_s32(p_0), d0 * dy[j][ib]);                                               \
            s1[j] = vmlaq_n_f32(s1[j], vcvtq_f32_s32(p_1), d1 * dy[j][ib + 1]);                                           \
        }                                                                                                                 \
    }                                                                                                                     \
    for (int j = 0; j < K; j++) out[j] = vaddvq_f32(s0[j]) + vaddvq_f32(s1[j]);                                           \
}
DEF_KPOS(2)
DEF_KPOS(4)
DEF_KPOS(8)
DEF_KPOS(16)

// two rows x K positions in registers: each position's activation loads serve both rows (Ebony's nosub4 idea, memo-16, with
// positions added). Rows are rb bytes apart; out[j] is row 0, out[KMAX + j] row 1 (the harness's layout). Same per-position order.
#define DEF_R2(K)                                                                                                         \
__attribute__((noinline)) void dot_r2k##K(int nb, float *restrict out, const block_q4_0 *restrict x, size_t rb,          \
        const block_q8_0 *const *restrict y, const int32_t *const *restrict c, const float *const *restrict dy) {        \
    float32x4_t s0[2][K], s1[2][K];                                                                                       \
    for (int j = 0; j < K; j++) s0[0][j] = s1[0][j] = s0[1][j] = s1[1][j] = vdupq_n_f32(0.0f);                            \
    const uint8x16_t m4b = vdupq_n_u8(0x0F);                                                                              \
    const block_q4_0 *xr[2] = { x, (const block_q4_0 *)((const uint8_t *)x + rb) };                                     \
    for (int ib = 0; ib + 1 < nb; ib += 2) {                                                                              \
        int8x16_t l0[2], h0[2], l1[2], h1[2]; float d0[2], d1[2];                                                         \
        for (int r = 0; r < 2; r++) {                                                                                     \
            const uint8x16_t v0 = vld1q_u8(xr[r][ib].qs), v1 = vld1q_u8(xr[r][ib + 1].qs);                                \
            l0[r] = vreinterpretq_s8_u8(vandq_u8(v0, m4b)); h0[r] = vreinterpretq_s8_u8(vshrq_n_u8(v0, 4));               \
            l1[r] = vreinterpretq_s8_u8(vandq_u8(v1, m4b)); h1[r] = vreinterpretq_s8_u8(vshrq_n_u8(v1, 4));               \
            d0[r] = (float)xr[r][ib].d; d1[r] = (float)xr[r][ib + 1].d;                                                   \
        }                                                                                                                 \
        _Pragma("clang loop unroll(full)")                                                                                \
        for (int j = 0; j < K; j++) {                                                                                     \
            const int8x16_t y0l = vld1q_s8(y[j][ib].qs), y0h = vld1q_s8(y[j][ib].qs + 16);                                \
            const int8x16_t y1l = vld1q_s8(y[j][ib + 1].qs), y1h = vld1q_s8(y[j][ib + 1].qs + 16);                        \
            const int32x4_t c0 = vld1q_s32(c[j] + 4*ib), c1 = vld1q_s32(c[j] + 4*ib + 4);                                 \
            const float e0 = dy[j][ib], e1 = dy[j][ib + 1];                                                               \
            for (int r = 0; r < 2; r++) {                                                                                 \
                const int32x4_t p_0 = vdotq_s32(vdotq_s32(c0, l0[r], y0l), h0[r], y0h);                                   \
                const int32x4_t p_1 = vdotq_s32(vdotq_s32(c1, l1[r], y1l), h1[r], y1h);                                   \
                s0[r][j] = vmlaq_n_f32(s0[r][j], vcvtq_f32_s32(p_0), d0[r] * e0);                                         \
                s1[r][j] = vmlaq_n_f32(s1[r][j], vcvtq_f32_s32(p_1), d1[r] * e1);                                         \
            }                                                                                                             \
        }                                                                                                                 \
    }                                                                                                                     \
    for (int r = 0; r < 2; r++) for (int j = 0; j < K; j++) out[r * 16 + j] = vaddvq_f32(s0[r][j]) + vaddvq_f32(s1[r][j]); \
}
DEF_R2(1)
DEF_R2(2)
DEF_R2(4)

// two-row kernels behind the harness signature (the harness calls them on even rows only, rb fixed per run)
static size_t g_rb;
#define DEF_R2W(K) static void dot_r2k##K##w(int nb, float *restrict out, const block_q4_0 *restrict x, const block_q8_0 *const *restrict y, \
    const int32_t *const *restrict c, const float *const *restrict dy) { dot_r2k##K(nb, out, x, g_rb, y, c, dy); }
DEF_R2W(1)
DEF_R2W(2)
DEF_R2W(4)
// one-position kernels behind the k-position signature, for the timing loop
static void dot_k1w(int nb, float *restrict out, const block_q4_0 *restrict x, const block_q8_0 *const *restrict y,
                    const int32_t *const *restrict c, const float *const *restrict dy) { out[0] = dot_k1(nb, x, y[0], c[0], dy[0]); }
static void dot_stockw(int nb, float *restrict out, const block_q4_0 *restrict x, const block_q8_0 *const *restrict y,
                       const int32_t *const *restrict c, const float *const *restrict dy) { (void)c; (void)dy; out[0] = dot_stock(nb, x, y[0]); }

#ifndef ASM_ONLY
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rs = 88172645463325252ull; static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
enum { KMAX = 16 };
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
typedef void (*kfn)(int, float *, const block_q4_0 *, const block_q8_0 *const *, const int32_t *const *, const float *const *);
int main(int argc, char **argv) {
    const int cols = 4096, rows = argc > 1 ? atoi(argv[1]) : 448, reps = argc > 2 ? atoi(argv[2]) : 200, trials = argc > 3 ? atoi(argv[3]) : 15;
    const int nb = cols / 32; const size_t rb = (size_t)nb * sizeof(block_q4_0);
    assert(sizeof(block_q4_0) == 18 && sizeof(block_q8_0) == 34 && nb % 2 == 0);
    block_q4_0 *W = malloc(rows * rb);
    for (size_t i = 0; i < (size_t)rows * nb; i++) { W[i].d = (__fp16)(0.001f + (rnd() % 1000) * 1e-5f); for (int j = 0; j < 16; j++) W[i].qs[j] = rnd(); }
    block_q8_0 *Y[KMAX]; int32_t *C[KMAX]; float *DY[KMAX];
    for (int p = 0; p < KMAX; p++) {
        Y[p] = malloc(nb * sizeof(block_q8_0)); C[p] = malloc(nb * 16); DY[p] = malloc(nb * 4);
        for (int b = 0; b < nb; b++) { Y[p][b].d = (__fp16)(0.01f + (rnd() % 100) * 1e-3f); for (int j = 0; j < 32; j++) Y[p][b].qs[j] = (int8_t)(rnd() % 255 - 127); }
        Y[p][p % nb].qs[0] = -128; for (int j = 0; j < 32; j++) Y[p][(p + 1) % nb].qs[j] = 127;   // extremes
    }
    // reference: stock and 0017 per position
    float *ref = malloc(sizeof(float) * rows * KMAX), *o = malloc(sizeof(float) * rows * KMAX);
    for (int p = 0; p < KMAX; p++) { prep(nb, Y[p], C[p], DY[p]);
        for (int r = 0; r < rows; r++) {
            const block_q4_0 *x = (const block_q4_0 *)((const uint8_t *)W + r * rb);
            ref[r * KMAX + p] = dot_stock(nb, x, Y[p]); float a = dot_k1(nb, x, Y[p], C[p], DY[p]);
            assert(memcmp(&a, &ref[r * KMAX + p], 4) == 0);
        } }
    // arms: name, k, tile G (kernel of G positions run k / G times over the row), fn. Arm 0 is 0017's one-position kernel
    // (through a wrapper of the same signature), arm 1 stock. All arms are timed in short slices, the order rotated per trial;
    // the ratio of an arm to k1 is taken per trial (adjacent in time, so it survives a loaded host) and the median reported,
    // next to the ratio of the best-of times.
    // rc > 0: rows in chunks of rc; inside a chunk, position tile by position tile (the chunk's rows and the tile's columns
    // both stay in L1, as ggml's 16 x 16 tiles do); rc = 0: row by row, all tiles of a row before the next row.
    g_rb = rb; assert(rows % 2 == 0);
    // rs = 2: a two-row kernel (rows r and r + 1 per call)
    struct { const char *name; int k, g, rc, rs; kfn f; } A[] = {
        {"0017 k1", 1, 1, 0, 1, dot_k1w}, {"stock k1", 1, 1, 0, 1, dot_stockw},
        {"k2", 2, 2, 0, 1, dot_k2}, {"k16 flat", 16, 16, 0, 1, dot_k16}, {"k16 tile8", 16, 8, 0, 1, dot_k8}, {"k16 tile4", 16, 4, 0, 1, dot_k4},
        {"k16 tile2", 16, 2, 0, 1, dot_k2}, {"k4", 4, 4, 0, 1, dot_k4}, {"k8", 8, 8, 0, 1, dot_k8},
        {"k16 t4r16", 16, 4, 16, 1, dot_k4}, {"k16 t4r64", 16, 4, 64, 1, dot_k4}, {"k16 t8r16", 16, 8, 16, 1, dot_k8}, {"k16 t2r16", 16, 2, 16, 1, dot_k2},
        {"k1 2row", 1, 1, 0, 2, dot_r2k1w}, {"k2 2row", 2, 2, 0, 2, dot_r2k2w}, {"k16 2row t4r16", 16, 4, 16, 2, dot_r2k4w}, {"k16 2row t2r16", 16, 2, 16, 2, dot_r2k2w},
        {"k16 2row t4r64", 16, 4, 64, 2, dot_r2k4w} };
    enum { NA = sizeof A / sizeof A[0] };
    double best[NA], *tt = malloc(sizeof(double) * NA * trials);
    for (int a = 0; a < NA; a++) best[a] = 1e9;
    volatile float sink = 0;
    for (int t = 0; t < trials; t++) {
        for (int a0 = 0; a0 < NA; a0++) {
            const int a = (a0 + t) % NA, k = A[a].k, g = A[a].g, rc = A[a].rc, st = A[a].rs;
            double s = now();
            for (int q = 0; q < reps; q++) { for (int p = 0; p < k; p++) prep(nb, Y[p], C[p], DY[p]);
                if (rc == 0) {
                    for (int r = 0; r < rows; r += st) { const block_q4_0 *x = (const block_q4_0 *)((const uint8_t *)W + r * rb);
                        for (int p = 0; p < k; p += g) A[a].f(nb, o + r * KMAX + p, x, (const block_q8_0 *const *)Y + p, (const int32_t *const *)C + p, (const float *const *)DY + p); }
                } else {
                    for (int r0 = 0; r0 < rows; r0 += rc) for (int p = 0; p < k; p += g) for (int r = r0; r < r0 + rc && r < rows; r += st)
                        A[a].f(nb, o + r * KMAX + p, (const block_q4_0 *)((const uint8_t *)W + r * rb), (const block_q8_0 *const *)Y + p, (const int32_t *const *)C + p, (const float *const *)DY + p);
                } }
            double e = now(); tt[t * NA + a] = e - s; if (e - s < best[a]) best[a] = e - s; sink += o[0];
            for (int r = 0; r < rows; r++) assert(memcmp(o + r * KMAX, ref + r * KMAX, 4 * k) == 0);   // every position bit-equal
        }
    }
    const double w = (double)rows * cols * reps;
    printf("rows %d x %d (%.2f MB, hot), reps %d per slice, %d trials, one thread; every position of every arm bit-equal to 0017 and stock\n",
           rows, cols, rows * rb / 1e6, reps, trials);
    double *rr = malloc(sizeof(double) * trials);
    for (int a = 0; a < NA; a++) {
        for (int t = 0; t < trials; t++) rr[t] = tt[t * NA + a] / tt[t * NA + 0];
        qsort(rr, trials, sizeof(double), cmpd);
        const double med = rr[trials / 2], q1 = rr[trials / 4], q3 = rr[3 * trials / 4], k = A[a].k;
        printf("%-10s best ns/w/pos %.5f | time / k1: median %.3f (IQR %.3f to %.3f), best/best %.3f | per position / k1 %.3f | extra position / k1 %.3f\n",
               A[a].name, best[a] / w / k * 1e9, med, q1, q3, best[a] / best[0], med / k, k > 1 ? (med - 1) / (k - 1) : 0.0);
    }
    return sink == 12345.f;
}
#endif
