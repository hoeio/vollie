// memo-16 (Ebony): scratch host bench, not runtime code.
// Plain (in-place, row-major) Q4_0 x Q8_0 dot: ggml's NEON loop (base 620d2225c, arch/arm/quants.c, nrc == 1)
// against a "no-sub" form: the "- 8" on every nibble is replaced by a per-activation-block int32x4 start value
// c_b = -8 * (lane sums of y), computed once per input vector and reused by every row. Integer lanes are equal,
// so the float result must be bit-identical; main() asserts that on every row.
// build (host): clang -O3 -march=armv8.2-a+dotprod+fp16 ebony_nosub.c -o ebony_nosub
// asm (A78):    <ndk>/aarch64-linux-android28-clang -O3 -mcpu=cortex-a78 -DASM_ONLY -S ebony_nosub.c
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <assert.h>
typedef struct { __fp16 d; uint8_t qs[16]; } block_q4_0;   // 18 bytes
typedef struct { __fp16 d; int8_t  qs[32]; } block_q8_0;   // 34 bytes

__attribute__((noinline)) float dot_stock(int nb, const block_q4_0 *restrict x, const block_q8_0 *restrict y) {
    float32x4_t sumv0 = vdupq_n_f32(0.0f), sumv1 = vdupq_n_f32(0.0f);
    for (int ib = 0; ib + 1 < nb; ib += 2) {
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
    return vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
}

// per input vector, once: c[b] = -8 * lane sums, dy[b] = (float) y[b].d
void prep(int nb, const block_q8_0 *y, int32_t *c, float *dy) {
    for (int b = 0; b < nb; b++) {
        for (int j = 0; j < 4; j++) { int s = 0; for (int k = 0; k < 4; k++) s += y[b].qs[4*j+k] + y[b].qs[16+4*j+k]; c[4*b+j] = -8 * s; }
        dy[b] = (float)y[b].d;
    }
}
__attribute__((noinline)) float dot_nosub(int nb, const block_q4_0 *restrict x, const block_q8_0 *restrict y,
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
// four rows at once, in place (rows are rb bytes apart): y, c and dy are loaded once per block pair
__attribute__((noinline)) void dot_nosub4(int nb, float *restrict out, const block_q4_0 *restrict x, size_t rb,
                                          const block_q8_0 *restrict y, const int32_t *restrict c, const float *restrict dy) {
    float32x4_t s0[4], s1[4]; for (int r = 0; r < 4; r++) s0[r] = s1[r] = vdupq_n_f32(0.0f);
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    for (int ib = 0; ib + 1 < nb; ib += 2) {
        const int8x16_t y0l = vld1q_s8(y[ib].qs), y0h = vld1q_s8(y[ib].qs + 16), y1l = vld1q_s8(y[ib+1].qs), y1h = vld1q_s8(y[ib+1].qs + 16);
        const int32x4_t c0 = vld1q_s32(c + 4*ib), c1 = vld1q_s32(c + 4*ib + 4); const float d0 = dy[ib], d1 = dy[ib + 1];
        for (int r = 0; r < 4; r++) {
            const block_q4_0 *x0 = (const block_q4_0 *)((const uint8_t *)x + r*rb) + ib, *x1 = x0 + 1;
            const uint8x16_t v0 = vld1q_u8(x0->qs), v1 = vld1q_u8(x1->qs);
            const int32x4_t p_0 = vdotq_s32(vdotq_s32(c0, vreinterpretq_s8_u8(vandq_u8(v0, m4b)), y0l), vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), y0h);
            const int32x4_t p_1 = vdotq_s32(vdotq_s32(c1, vreinterpretq_s8_u8(vandq_u8(v1, m4b)), y1l), vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)), y1h);
            s0[r] = vmlaq_n_f32(s0[r], vcvtq_f32_s32(p_0), (float)x0->d * d0);
            s1[r] = vmlaq_n_f32(s1[r], vcvtq_f32_s32(p_1), (float)x1->d * d1);
        }
    }
    for (int r = 0; r < 4; r++) out[r] = vaddvq_f32(s0[r]) + vaddvq_f32(s1[r]);
}
#ifndef ASM_ONLY
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rs = 88172645463325252ull; static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
int main(int argc, char **argv) {
    int cols = 4096, rows = argc > 1 ? atoi(argv[1]) : 448, reps = argc > 2 ? atoi(argv[2]) : 200; int nb = cols / 32;
    size_t rb = (size_t)nb * sizeof(block_q4_0); assert(sizeof(block_q4_0) == 18 && sizeof(block_q8_0) == 34);
    block_q4_0 *W = malloc(rows * rb); block_q8_0 *y = malloc(nb * sizeof *y); int32_t *c = malloc(nb * 16); float *dy = malloc(nb * 4);
    for (size_t i = 0; i < (size_t)rows * nb; i++) { W[i].d = (__fp16)(0.001f + (rnd() % 1000) * 1e-5f); for (int j = 0; j < 16; j++) W[i].qs[j] = rnd(); }
    for (int b = 0; b < nb; b++) { y[b].d = (__fp16)(0.01f + (rnd() % 100) * 1e-3f); for (int j = 0; j < 32; j++) y[b].qs[j] = (int8_t)(rnd() % 255 - 127); }
    y[0].qs[0] = -128; for (int j = 0; j < 32; j++) y[1].qs[j] = 127;   // extremes
    float *o1 = malloc(rows * 4), *o2 = malloc(rows * 4), *o3 = malloc(rows * 4);
    double t[3] = {1e9, 1e9, 1e9};
    for (int trial = 0; trial < 9; trial++) {
        double a = now(); for (int k = 0; k < reps; k++) for (int r = 0; r < rows; r++) o1[r] = dot_stock(nb, (block_q4_0 *)((uint8_t *)W + r*rb), y);
        double b = now(); for (int k = 0; k < reps; k++) { prep(nb, y, c, dy); for (int r = 0; r < rows; r++) o2[r] = dot_nosub(nb, (block_q4_0 *)((uint8_t *)W + r*rb), y, c, dy); }
        double d = now(); for (int k = 0; k < reps; k++) { prep(nb, y, c, dy); for (int r = 0; r < rows; r += 4) dot_nosub4(nb, o3 + r, (block_q4_0 *)((uint8_t *)W + r*rb), rb, y, c, dy); }
        double e = now(); if (b - a < t[0]) t[0] = b - a; if (d - b < t[1]) t[1] = d - b; if (e - d < t[2]) t[2] = e - d;
    }
    assert(memcmp(o1, o2, rows * 4) == 0 && memcmp(o1, o3, rows * 4) == 0);   // bit-identical on every row
    double w = (double)rows * cols * reps;
    printf("rows %d (%.1f MB) identical=1  ns/w stock %.5f nosub %.5f nosub4 %.5f  ratio nosub %.3f nosub4 %.3f\n",
           rows, rows * rb / 1e6, t[0] / w * 1e9, t[1] / w * 1e9, t[2] / w * 1e9, t[1] / t[0], t[2] / t[0]);
    return 0;
}
#endif
