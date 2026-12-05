// memo-16 E-T35 (Tom): why did 70 % of `gate` rows cost 94 % of the time in R79? Host timing (relative only) of ggml's
// plain Q4_0 row loop on a `gate`-shaped matrix (11008 x 4096, 25.4 MB) over: all rows, the first 70 % (contiguous),
// and R77's real 70 % row lists (the 12 masks of r38_mkmask.py, |up| top 70 %), each as 0015 runs it: 64-row chunks of
// the full row range claimed from a shared counter, the kept rows of a chunk dotted in order. Cold: every mat-vec reads
// the next copy of a ring (default 12 copies, 305 MB). Kernels: ggml's NEON dot (stock) and c3 0017's no-sub dot
// (copied from arch/arm/quants.c). Every output row of every set is checked bit-equal between the two kernels and
// against the all-rows result.
// build: cc -O3 -march=armv8.2-a+dotprod+fp16 tom_rows.c -o tom_rows -lpthread
// run:   tom_rows <dir with udmask-<subj>.bin> <threads> [reps=40] [copies=12]
#include <arm_neon.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <assert.h>
typedef struct { __fp16 d; uint8_t qs[16]; } block_q4_0;
typedef struct { __fp16 d; int8_t  qs[32]; } block_q8_0;
enum { F = 11008, K = 4096, NB = K / 32, CH = 64 };
static const size_t RB = NB * sizeof(block_q4_0);

static void dot_stock(const block_q4_0 *restrict x, const block_q8_0 *restrict y, float *s) { // ggml NEON, nrc 1
    float32x4_t sumv0 = vdupq_n_f32(0.0f), sumv1 = vdupq_n_f32(0.0f);
    for (int ib = 0; ib + 1 < NB; ib += 2) {
        const block_q4_0 *x0 = &x[ib], *x1 = &x[ib + 1]; const block_q8_0 *y0 = &y[ib], *y1 = &y[ib + 1];
        const uint8x16_t m4b = vdupq_n_u8(0x0F); const int8x16_t s8b = vdupq_n_s8(0x8);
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
    *s = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
}
static void prep(const block_q8_0 *restrict y, int32_t *restrict c, float *restrict dy) {
    const int8x16_t m8 = vdupq_n_s8(-8);
    for (int ib = 0; ib < NB; ib++) {
        vst1q_s32(c + 4*ib, vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(y[ib].qs), m8), vld1q_s8(y[ib].qs + 16), m8));
        dy[ib] = (float)y[ib].d;
    }
}
static void dot_nosub(const block_q4_0 *restrict x, const block_q8_0 *restrict y, const int32_t *restrict c, const float *restrict dy, float *s) {
    float32x4_t sumv0 = vdupq_n_f32(0.0f), sumv1 = vdupq_n_f32(0.0f); const uint8x16_t m4b = vdupq_n_u8(0x0F);
    for (int ib = 0; ib + 1 < NB; ib += 2) {
        const block_q4_0 *x0 = &x[ib], *x1 = &x[ib + 1]; const block_q8_0 *y0 = &y[ib], *y1 = &y[ib + 1];
        const uint8x16_t v0_0 = vld1q_u8(x0->qs), v0_1 = vld1q_u8(x1->qs);
        const int32x4_t p_0 = vdotq_s32(vdotq_s32(vld1q_s32(c + 4*ib), vreinterpretq_s8_u8(vandq_u8(v0_0, m4b)), vld1q_s8(y0->qs)),
                                        vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4)), vld1q_s8(y0->qs + 16));
        const int32x4_t p_1 = vdotq_s32(vdotq_s32(vld1q_s32(c + 4*ib + 4), vreinterpretq_s8_u8(vandq_u8(v0_1, m4b)), vld1q_s8(y1->qs)),
                                        vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4)), vld1q_s8(y1->qs + 16));
        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p_0), (float)x0->d * dy[ib]);
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p_1), (float)x1->d * dy[ib + 1]);
    }
    *s = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
}

// one job = (row set, kernel, copy); workers spin on a generation counter (no thread creation per mat-vec)
static int nth, ncopy; static uint8_t *W; static block_q8_0 *Y; static float *OUT;
static const uint8_t *keep; static int nrows, kern; static size_t copy;
static atomic_int gen, done, next_chunk;
static void work(void) {
    static __thread int32_t c[4 * NB]; static __thread float dy[NB];
    if (kern) prep(Y, c, dy);
    const uint8_t *base = W + copy * F * RB; const int nchunk = (nrows + CH - 1) / CH;
    for (int ch; (ch = atomic_fetch_add_explicit(&next_chunk, 1, memory_order_relaxed)) < nchunk; ) {
        const int r1 = ch * CH + CH < nrows ? ch * CH + CH : nrows;
        for (int r = ch * CH; r < r1; r++) {
            if (keep && !keep[r]) { OUT[r] = 0.0f; continue; }
            const block_q4_0 *x = (const block_q4_0 *)(base + r * RB);
            if (kern) dot_nosub(x, Y, c, dy, &OUT[r]); else dot_stock(x, Y, &OUT[r]);
        }
    }
}
static void *worker(void *a) {
    (void)a; int g = 0;
    for (;;) {
        while (atomic_load_explicit(&gen, memory_order_acquire) == g) ;
        g++; if (g < 0) return NULL;
        work(); atomic_fetch_add_explicit(&done, 1, memory_order_release);
    }
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static double run(const uint8_t *k, int n, int kn, size_t cp) {
    keep = k; nrows = n; kern = kn; copy = cp;
    atomic_store(&next_chunk, 0); atomic_store(&done, 0);
    double t0 = now(); atomic_fetch_add_explicit(&gen, 1, memory_order_release);
    work(); while (atomic_load_explicit(&done, memory_order_acquire) < nth - 1) ;
    return now() - t0;
}
static uint64_t rs = 88172645463325252ull; static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double med(double *v, int n) { qsort(v, n, sizeof *v, cmpd); return n % 2 ? v[n/2] : 0.5 * (v[n/2-1] + v[n/2]); }

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <udmask dir> <threads> [reps] [copies]\n", argv[0]); return 1; }
    nth = atoi(argv[2]); const int reps = argc > 3 ? atoi(argv[3]) : 40; ncopy = argc > 4 ? atoi(argv[4]) : 12;
    // sets: 0 all, 1 contiguous 70 %, 2.. the 12 real masks (r38_mkmask.py's picks)
    const char *subj[3] = {"yi15-6b", "llama2-7b", "deepseek7b"}; const int pick[4][2] = {{2, 4}, {3, 12}, {5, 20}, {6, 28}};
    enum { NS = 14 }; uint8_t *keepv[NS] = {0}; int nkept[NS]; char name[NS][32];
    const int c70 = (int)(0.7 * F + 0.5);
    nkept[0] = F; strcpy(name[0], "all"); nkept[1] = c70; strcpy(name[1], "contig70");
    for (int s = 0; s < 3; s++) {
        char p[4096]; snprintf(p, sizeof p, "%s/udmask-%s.bin", argv[1], subj[s]);
        FILE *f = fopen(p, "rb"); if (!f) { perror(p); return 1; }
        int32_t h[3]; if (fread(h, 4, 3, f) != 3) return 1; assert(h[0] == F && h[2] == 8);
        for (int j = 0; j < 4; j++) {
            const int i = 2 + 4 * s + j; keepv[i] = malloc(F);
            fseek(f, 12 + (long)(pick[j][0] * h[1] + pick[j][1]) * 2 * F, SEEK_SET);
            if (fread(keepv[i], 1, F, f) != F) return 1;
            nkept[i] = 0; for (int r = 0; r < F; r++) nkept[i] += keepv[i][r];
            snprintf(name[i], sizeof name[i], "%s t%d l%d", subj[s], pick[j][0], pick[j][1]);
        }
        fclose(f);
    }
    W = malloc((size_t)ncopy * F * RB); Y = malloc(NB * sizeof *Y); OUT = malloc(F * 4); float *ref[2] = {malloc(F * 4), malloc(F * 4)};
    block_q4_0 *w0 = (block_q4_0 *)W;
    for (size_t i = 0; i < (size_t)F * NB; i++) { w0[i].d = (__fp16)(0.001f + (rnd() % 1000) * 1e-5f); for (int j = 0; j < 16; j++) w0[i].qs[j] = rnd(); }
    for (int c = 1; c < ncopy; c++) memcpy(W + (size_t)c * F * RB, W, F * RB);
    for (int b = 0; b < NB; b++) { Y[b].d = (__fp16)(0.01f + (rnd() % 100) * 1e-3f); for (int j = 0; j < 32; j++) Y[b].qs[j] = (int8_t)(rnd() % 255 - 127); }
    pthread_t t; for (int i = 1; i < nth; i++) pthread_create(&t, NULL, worker, NULL);
    // identity: both kernels, every set, every kept row equal to the all-rows stock result
    for (int kn = 0; kn < 2; kn++) { run(NULL, F, kn, 0); memcpy(ref[kn], OUT, F * 4); }
    assert(memcmp(ref[0], ref[1], F * 4) == 0);
    for (int i = 1; i < NS; i++) for (int kn = 0; kn < 2; kn++) {
        run(keepv[i], i == 1 ? c70 : F, kn, 0);
        for (int r = 0; r < (i == 1 ? c70 : F); r++) {
            const float want = keepv[i] && !keepv[i][r] ? 0.0f : ref[0][r];
            assert(memcmp(&OUT[r], &want, 4) == 0);
        }
    }
    static double tm[NS][2][1000]; assert(reps <= 1000);
    size_t cp = 0;
    for (int k = 0; k < 2 * ncopy; k++) run(NULL, F, 0, (cp++) % ncopy);   // warm the pages, not the caches
    for (int rep = 0; rep < reps; rep++)    // interleaved, order rotated per rep, every mat-vec on the next copy
        for (int jj = 0; jj < 2 * NS; jj++) {
            const int j = (jj + rep) % (2 * NS), i = j / 2, kn = j % 2;
            tm[i][kn][rep] = run(keepv[i], i == 1 ? c70 : F, kn, (cp++) % ncopy);
        }
    printf("threads %d reps %d copies %d (%.0f MB ring); median ms per mat-vec; per-row = (ms / kept rows) / (all ms / %d)\n",
           nth, reps, ncopy, ncopy * F * RB / 1e6, F);
    double all[2] = {med(tm[0][0], reps), med(tm[0][1], reps)};
    printf("%-22s %6s %8s %8s %9s %9s %9s %9s\n", "set", "kept", "stock", "nosub", "st/all", "st/row", "ns/all", "ns/stock");
    for (int i = 0; i < NS; i++) {
        double s = i ? med(tm[i][0], reps) : all[0], n = i ? med(tm[i][1], reps) : all[1];
        printf("%-22s %6.4f %8.3f %8.3f %9.3f %9.3f %9.3f %9.3f\n", name[i], (double)nkept[i] / F, s * 1e3, n * 1e3,
               s / all[0], (s / nkept[i]) / (all[0] / F), n / all[1], n / s);
    }
    return 0;
}
