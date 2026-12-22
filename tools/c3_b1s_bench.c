// host bench + bit-identity check (campaign 3 memo-27, Tom): the plain one-row Q4_0 x Q8_0 dot in three forms.
// Bench only: nothing here is in a runtime, no knob, no patch edited.
//   stock  ggml_vec_dot_q4_0_q8_0, NEON + dotprod path (no i8mm, no SVE: the phone's path), copied verbatim
//   nosub  patches/llama.cpp-c3/0017-q4-nosub.patch: nibbles unsigned, int32 lanes start at c = -8 * sum(y) per lane
//          (table from ggml_vollie_q4_nosub_prep), dy[] = y's scales as f32 from the same table
//   b1s    memo-27 section 3: nosub with (1) the lane start M + c, M = 0x4B400000 (the bits of 1.5 * 2^23), so after the
//          two SDOTs the lane is the IEEE pattern of 12582912 + p and one FSUB 12582912.0f gives (float) p, replacing
//          SCVTF; (2) four fp16 weight scales gathered with LDRH into one GPR, one FMOV, one FCVTL, one FMUL by four dy.
//          Stock's float order is kept: block 4i and 4i+2 into sumv0, 4i+1 and 4i+3 into sumv1, FMLA by element.
//   b2     memo-27 section 3 (a NUMERICS CHANGE, not bit-identical; reported as max relative difference only): the
//          four lanes of each block are added in integers (ADDP, exact), so one FSUB and one FMLA serve four blocks.
//          Table: lane 0 of each block carries M + sum of the block's c, lanes 1..3 carry 0.
//   bad_m  b1s with M + 1 (negative control: must fail identity)
//   bad_o  b1s with blocks 4i+1 and 4i+2 swapped between sumv0 and sumv1 (negative control: float order)
// Why the magic convert is exact here: a lane of stock's dot is p = sum over 8 products (q - 8) * y with q - 8 in
// [-8, 7] and y in [-128, 127], so |p| <= 8 * 8 * 128 = 8192 < 2^22. For every integer i in [-2^22, 2^22] the float
// with bits M + i is exactly 12582912 + i (exponent 2^23, ulp 1; i = 2^22 lands on 2^24, still exact), and
// (12582912 + i) - 12582912 is exact, so it equals SCVTF(i) bit for bit (i = 0 gives +0 under round-to-nearest, as
// SCVTF). The int32 lane arithmetic (M + c + sum q*y) is exact in int32 (no wrap: |M| < 2^31 - 2^14). fp16 -> f32 is
// exact for every finite fp16 (subnormals and -0 included) in both scalar FCVT and vector FCVTL, so d4 * dy4 lane k is
// the same single rounding as stock's d * dy. The check below also runs the convert exhaustively over [-2^22, 2^22].
// build (host, M4): clang -O3 -march=armv8.2-a+dotprod+fp16 -o lab/c3/bench/b1s tools/c3_b1s_bench.c
// build (phone):    <NDK r28>/aarch64-linux-android28-clang -O3 -mcpu=cortex-a78 -static -o lab/c3/bench/b1s-android tools/c3_b1s_bench.c
// usage: b1s check [rows=120000]         bit-identity check (exit 1 on any failure)
//        b1s bench <rows> <width> [reps=20] [cold_mb=1024]   single thread, warm and cold GB/s per kernel
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif
#define QK 32
typedef struct { uint16_t d; uint8_t qs[16]; } block_q4_0;   // ggml layout: 18 B
typedef struct { uint16_t d; int8_t qs[32]; } block_q8_0;    // 34 B
_Static_assert(sizeof(block_q4_0) == 18 && sizeof(block_q8_0) == 34, "ggml block layout");
static inline float h2f(uint16_t h) { __fp16 t; memcpy(&t, &h, 2); return (float) t; }   // GGML_CPU_FP16_TO_FP32 on NEON
#define MAXNB 512                                                                         // VOLLIE_NOSUB_MAX_NB
#define MAGIC 0x4B400000

// ---- stock: ggml_vec_dot_q4_0_q8_0, the #elif defined(__ARM_NEON) branch and the scalar tail (nrc == 1)
__attribute__((noinline)) void dot_stock(int n, float * restrict s, const void * restrict vx, const void * restrict vy) {
    const int qk = QK, nb = n / qk; const block_q4_0 * restrict x = vx; const block_q8_0 * restrict y = vy;
    int ib = 0; float sumf = 0;
    float32x4_t sumv0 = vdupq_n_f32(0.0f), sumv1 = vdupq_n_f32(0.0f);
    for (; ib + 1 < nb; ib += 2) {
        const block_q4_0 * restrict x0 = &x[ib + 0]; const block_q4_0 * restrict x1 = &x[ib + 1];
        const block_q8_0 * restrict y0 = &y[ib + 0]; const block_q8_0 * restrict y1 = &y[ib + 1];
        const uint8x16_t m4b = vdupq_n_u8(0x0F); const int8x16_t s8b = vdupq_n_s8(0x8);
        const uint8x16_t v0_0 = vld1q_u8(x0->qs), v0_1 = vld1q_u8(x1->qs);
        const int8x16_t v0_0l = vreinterpretq_s8_u8(vandq_u8(v0_0, m4b)), v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        const int8x16_t v0_1l = vreinterpretq_s8_u8(vandq_u8(v0_1, m4b)), v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));
        const int8x16_t v0_0ls = vsubq_s8(v0_0l, s8b), v0_0hs = vsubq_s8(v0_0h, s8b);
        const int8x16_t v0_1ls = vsubq_s8(v0_1l, s8b), v0_1hs = vsubq_s8(v0_1h, s8b);
        const int8x16_t v1_0l = vld1q_s8(y0->qs), v1_0h = vld1q_s8(y0->qs + 16);
        const int8x16_t v1_1l = vld1q_s8(y1->qs), v1_1h = vld1q_s8(y1->qs + 16);
        const int32x4_t p_0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), v0_0ls, v1_0l), v0_0hs, v1_0h);
        const int32x4_t p_1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), v0_1ls, v1_1l), v0_1hs, v1_1h);
        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p_0), h2f(x0->d) * h2f(y0->d));
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p_1), h2f(x1->d) * h2f(y1->d));
    }
    sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
    for (; ib < nb; ++ib) {
        int sumi0 = 0, sumi1 = 0;
        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F) - 8, v1 = (x[ib].qs[j] >> 4) - 8;
            sumi0 += (v0 * y[ib].qs[j]); sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }
        int sumi = sumi0 + sumi1;
        sumf += sumi*h2f(x[ib].d)*h2f(y[ib].d);
    }
    *s = sumf;
}

// ---- stock's tail, shared by nosub / b1s / b2 (0017 keeps it unchanged)
static inline float tail(float sumf, int ib, int nb, const block_q4_0 * x, const block_q8_0 * y) {
    for (; ib < nb; ++ib) {
        int sumi0 = 0, sumi1 = 0;
        for (int j = 0; j < QK/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F) - 8, v1 = (x[ib].qs[j] >> 4) - 8;
            sumi0 += (v0 * y[ib].qs[j]); sumi1 += (v1 * y[ib].qs[j + QK/2]);
        }
        int sumi = sumi0 + sumi1;
        sumf += sumi*h2f(x[ib].d)*h2f(y[ib].d);
    }
    return sumf;
}

// ---- 0017 prep (ggml_vollie_q4_nosub_prep) with an added lane offset: off = 0 for nosub, MAGIC for b1s
static void prep(int n, const void * restrict vy, int32_t * restrict c, float * restrict dy, int32_t off) {
    const block_q8_0 * restrict y = vy; const int8x16_t m8 = vdupq_n_s8(-8); const int32x4_t o = vdupq_n_s32(off);
    for (int ib = 0; ib < n / QK; ib++) {
        vst1q_s32(c + 4*ib, vdotq_s32(vdotq_s32(o, vld1q_s8(y[ib].qs), m8), vld1q_s8(y[ib].qs + 16), m8));
        dy[ib] = h2f(y[ib].d);
    }
}
// b2's table: per block one int32 (M + sum of the 4 lanes' c)
static void prep_b2(int n, const void * restrict vy, int32_t * restrict c, float * restrict dy) {
    const block_q8_0 * restrict y = vy; const int8x16_t m8 = vdupq_n_s8(-8);
    for (int ib = 0; ib < n / QK; ib++) {
        int32x4_t l = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(y[ib].qs), m8), vld1q_s8(y[ib].qs + 16), m8);
        vst1q_s32(c + 4*ib, vsetq_lane_s32(MAGIC + vaddvq_s32(l), vdupq_n_s32(0), 0));
        dy[ib] = h2f(y[ib].d);
    }
}

// ---- nosub: 0017's ggml_vec_dot_q4_0_q8_0_nosub verbatim
__attribute__((noinline)) void dot_nosub(int n, float * restrict s, const void * restrict vx, const void * restrict vy,
                                         const int32_t * restrict c, const float * restrict dy) {
    const int nb = n / QK; const block_q4_0 * restrict x = vx; const block_q8_0 * restrict y = vy;
    int ib = 0; float32x4_t sumv0 = vdupq_n_f32(0.0f), sumv1 = vdupq_n_f32(0.0f); const uint8x16_t m4b = vdupq_n_u8(0x0F);
    for (; ib + 1 < nb; ib += 2) {
        const block_q4_0 * restrict x0 = &x[ib + 0]; const block_q4_0 * restrict x1 = &x[ib + 1];
        const block_q8_0 * restrict y0 = &y[ib + 0]; const block_q8_0 * restrict y1 = &y[ib + 1];
        const uint8x16_t v0_0 = vld1q_u8(x0->qs), v0_1 = vld1q_u8(x1->qs);
        const int32x4_t p_0 = vdotq_s32(vdotq_s32(vld1q_s32(c + 4*ib), vreinterpretq_s8_u8(vandq_u8(v0_0, m4b)), vld1q_s8(y0->qs)),
                                        vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4)), vld1q_s8(y0->qs + 16));
        const int32x4_t p_1 = vdotq_s32(vdotq_s32(vld1q_s32(c + 4*ib + 4), vreinterpretq_s8_u8(vandq_u8(v0_1, m4b)), vld1q_s8(y1->qs)),
                                        vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4)), vld1q_s8(y1->qs + 16));
        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p_0), h2f(x0->d)*dy[ib + 0]);
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p_1), h2f(x1->d)*dy[ib + 1]);
    }
    *s = tail(vaddvq_f32(sumv0) + vaddvq_f32(sumv1), ib, nb, x, y);
}

// ---- b1s (and its two negative controls; BAD is a compile-time constant, so each copy is a clean kernel)
static inline int32x4_t pdot(const block_q4_0 * x, const block_q8_0 * y, const int32_t * c, uint8x16_t m4b) {
    const uint8x16_t v = vld1q_u8(x->qs);
    return vdotq_s32(vdotq_s32(vld1q_s32(c), vreinterpretq_s8_u8(vandq_u8(v, m4b)), vld1q_s8(y->qs)),
                     vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), vld1q_s8(y->qs + 16));
}
static inline __attribute__((always_inline)) void b1s_body(int n, float * restrict s, const void * restrict vx,
        const void * restrict vy, const int32_t * restrict c, const float * restrict dy, const int BAD) {
    const int nb = n / QK; const block_q4_0 * restrict x = vx; const block_q8_0 * restrict y = vy;
    int ib = 0; float32x4_t sumv0 = vdupq_n_f32(0.0f), sumv1 = vdupq_n_f32(0.0f); const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const float32x4_t mf = vdupq_n_f32(BAD == 1 ? 12582913.0f : 12582912.0f);   // bad_m: same as table M + 1
    for (; ib + 3 < nb; ib += 4) {
        // four fp16 scales: LDRH x4, ORR (shifted) x3 -> one GPR; FMOV to a D register; FCVTL; FMUL by four dy
        uint64_t h = (uint64_t) x[ib].d | (uint64_t) x[ib + 1].d << 16 | (uint64_t) x[ib + 2].d << 32 | (uint64_t) x[ib + 3].d << 48;
        __asm__("" : "+r"(h));   // keep the gather in a GPR: without it clang 19 emits FMOV + 3 LD1 {v.h}[k] (3 vector uops)
        const float32x4_t sc = vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u64(vcreate_u64(h))), vld1q_f32(dy + ib));
        const float32x4_t f0 = vsubq_f32(vreinterpretq_f32_s32(pdot(&x[ib + 0], &y[ib + 0], c + 4*ib +  0, m4b)), mf);
        const float32x4_t f1 = vsubq_f32(vreinterpretq_f32_s32(pdot(&x[ib + 1], &y[ib + 1], c + 4*ib +  4, m4b)), mf);
        const float32x4_t f2 = vsubq_f32(vreinterpretq_f32_s32(pdot(&x[ib + 2], &y[ib + 2], c + 4*ib +  8, m4b)), mf);
        const float32x4_t f3 = vsubq_f32(vreinterpretq_f32_s32(pdot(&x[ib + 3], &y[ib + 3], c + 4*ib + 12, m4b)), mf);
        if (BAD == 2) {   // bad_o: blocks 0,1 into sumv0 and 2,3 into sumv1 (stock: 0,2 and 1,3)
            sumv0 = vmlaq_laneq_f32(sumv0, f0, sc, 0); sumv0 = vmlaq_laneq_f32(sumv0, f1, sc, 1);
            sumv1 = vmlaq_laneq_f32(sumv1, f2, sc, 2); sumv1 = vmlaq_laneq_f32(sumv1, f3, sc, 3);
        } else {
            sumv0 = vmlaq_laneq_f32(sumv0, f0, sc, 0); sumv1 = vmlaq_laneq_f32(sumv1, f1, sc, 1);
            sumv0 = vmlaq_laneq_f32(sumv0, f2, sc, 2); sumv1 = vmlaq_laneq_f32(sumv1, f3, sc, 3);
        }
    }
    if (ib + 1 < nb) {   // one pair left (nb % 4 in {2, 3}): 0017's pair step with the magic convert
        const float32x4_t f0 = vsubq_f32(vreinterpretq_f32_s32(pdot(&x[ib + 0], &y[ib + 0], c + 4*ib + 0, m4b)), mf);
        const float32x4_t f1 = vsubq_f32(vreinterpretq_f32_s32(pdot(&x[ib + 1], &y[ib + 1], c + 4*ib + 4, m4b)), mf);
        sumv0 = vmlaq_n_f32(sumv0, f0, h2f(x[ib + 0].d)*dy[ib + 0]);
        sumv1 = vmlaq_n_f32(sumv1, f1, h2f(x[ib + 1].d)*dy[ib + 1]);
        ib += 2;
    }
    *s = tail(vaddvq_f32(sumv0) + vaddvq_f32(sumv1), ib, nb, x, y);
}
__attribute__((noinline)) void dot_b1s(int n, float * restrict s, const void * restrict vx, const void * restrict vy,
                                       const int32_t * restrict c, const float * restrict dy) { b1s_body(n, s, vx, vy, c, dy, 0); }
__attribute__((noinline)) void dot_bad_m(int n, float * restrict s, const void * restrict vx, const void * restrict vy,
                                         const int32_t * restrict c, const float * restrict dy) { b1s_body(n, s, vx, vy, c, dy, 1); }
__attribute__((noinline)) void dot_bad_o(int n, float * restrict s, const void * restrict vx, const void * restrict vy,
                                         const int32_t * restrict c, const float * restrict dy) { b1s_body(n, s, vx, vy, c, dy, 2); }

// ---- b2 (numerics change): block sums in integers, one FSUB + one FMLA per four blocks, one accumulator
__attribute__((noinline)) void dot_b2(int n, float * restrict s, const void * restrict vx, const void * restrict vy,
                                      const int32_t * restrict c, const float * restrict dy) {
    const int nb = n / QK; const block_q4_0 * restrict x = vx; const block_q8_0 * restrict y = vy;
    int ib = 0; float32x4_t sumv = vdupq_n_f32(0.0f); const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const float32x4_t mf = vdupq_n_f32(12582912.0f);
    for (; ib + 3 < nb; ib += 4) {
        uint64_t h = (uint64_t) x[ib].d | (uint64_t) x[ib + 1].d << 16 | (uint64_t) x[ib + 2].d << 32 | (uint64_t) x[ib + 3].d << 48;
        __asm__("" : "+r"(h));   // keep the gather in a GPR: without it clang 19 emits FMOV + 3 LD1 {v.h}[k] (3 vector uops)
        const float32x4_t sc = vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u64(vcreate_u64(h))), vld1q_f32(dy + ib));
        const int32x4_t p0 = pdot(&x[ib + 0], &y[ib + 0], c + 4*ib +  0, m4b), p1 = pdot(&x[ib + 1], &y[ib + 1], c + 4*ib +  4, m4b);
        const int32x4_t p2 = pdot(&x[ib + 2], &y[ib + 2], c + 4*ib +  8, m4b), p3 = pdot(&x[ib + 3], &y[ib + 3], c + 4*ib + 12, m4b);
        const int32x4_t t = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));   // lane k = M + block k's exact sum
        sumv = vfmaq_f32(sumv, vsubq_f32(vreinterpretq_f32_s32(t), mf), sc);
    }
    float sumf = vaddvq_f32(sumv);
    for (; ib < nb; ++ib) {   // rest: one block at a time, same integer form
        int32x4_t p = pdot(&x[ib], &y[ib], c + 4*ib, m4b);
        float pf; int32_t pi = vaddvq_s32(p); memcpy(&pf, &pi, 4);
        sumf += (pf - 12582912.0f) * (h2f(x[ib].d) * dy[ib]);
    }
    *s = sumf;
}

// ---- data
static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t) rs; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint16_t rand_h(void) { uint16_t h; do h = (uint16_t) rnd(); while ((h & 0x7c00) == 0x7c00); return h; }   // any finite fp16
static uint16_t scale(int mode) {   // 0 random finite, 1 +-65504, 2 +-0, 3 subnormal, 4 -0, 5 mix of all
    if (mode == 5) mode = rnd() % 5;
    const uint16_t sg = (rnd() & 1) << 15;
    switch (mode) {
    case 0: return rand_h();
    case 1: return sg | 0x7bff;
    case 2: return sg;
    case 3: return sg | (1 + rnd() % 0x3ff);
    default: return 0x8000;
    }
}
static void fill_x(block_q4_0 * x, int nb, int smode, int nmode) {   // nmode 0 random, 1 all 0x00, 2 all 0xFF, 3 mix per block
    for (int b = 0; b < nb; b++) {
        x[b].d = scale(smode); int m = nmode == 3 ? rnd() % 3 : nmode;
        for (int j = 0; j < 16; j++) x[b].qs[j] = m == 0 ? (uint8_t) rnd() : m == 1 ? 0x00 : 0xFF;
    }
}
static void fill_y(block_q8_0 * y, int nb, int smode, int amode) {   // amode 0 random [-128,127], 1 all +127, 2 all -127,
    for (int b = 0; b < nb; b++) {                                     // 3 all -128, 4 zero blocks mixed in, 5 mix per block
        y[b].d = smode == 5 ? scale(5) : scale(smode); int m = amode == 5 ? rnd() % 5 : amode;
        if (m == 4) m = rnd() % 3 ? 0 : 9;
        for (int j = 0; j < 32; j++) y[b].qs[j] = m == 0 ? (int8_t) rnd() : m == 1 ? 127 : m == 2 ? -127 : m == 3 ? -128 : 0;
    }
}
static int max_lane(const block_q4_0 * x, const block_q8_0 * y, int nb) {   // the largest |p| of stock's int32 lanes
    int mx = 0;
    for (int b = 0; b < nb; b++) for (int l = 0; l < 4; l++) {
        int p = 0;
        for (int k = 4*l; k < 4*l + 4; k++) p += ((x[b].qs[k] & 15) - 8) * y[b].qs[k] + ((x[b].qs[k] >> 4) - 8) * y[b].qs[k + 16];
        if (abs(p) > mx) mx = abs(p);
    }
    return mx;
}

static int check(long rows) {
    int fail = 0;
    // 1. the magic convert, every integer in [-2^22, 2^22] against SCVTF; and the first integers outside, which must differ
    long bad = 0;
    for (int32_t i = -(1 << 22); i <= (1 << 22); i++) {
        float f, g = (float) i; int32_t b = MAGIC + i; memcpy(&f, &b, 4); f -= 12582912.0f;
        bad += memcmp(&f, &g, 4) != 0;
    }
    int32_t o1 = MAGIC + (1 << 22) + 1, o2 = MAGIC - (1 << 22) - 1; float f1, f2; memcpy(&f1, &o1, 4); memcpy(&f2, &o2, 4);
    f1 -= 12582912.0f; f2 -= 12582912.0f;
    const int edge_ok = f1 != (float) ((1 << 22) + 1) && f2 != (float) (-(1 << 22) - 1);
    printf("magic convert: %ld mismatches over [-2^22, 2^22] (8388609 ints); outside the range at 2^22+1 and -2^22-1 it %s\n",
           bad, edge_ok ? "fails, as it must" : "does NOT fail (check broken)");
    fail |= bad != 0 || !edge_ok;
    // 2. rows
    static const int fixed[] = { 32, 64, 96, 128, 160, 192, 224, 4096, 11008, 14336, 14304, 14272, 4128 };
    const int NW = sizeof fixed / sizeof fixed[0];
    block_q4_0 * x = malloc(MAXNB * sizeof *x); block_q8_0 * y = malloc(MAXNB * sizeof *y);
    static int32_t c0[4*MAXNB], cm[4*MAXNB], c2[4*MAXNB]; static float dy[MAXNB];
    long mis_ns = 0, mis_b1s = 0, mis_bm = 0, mis_bo = 0, rows_b = 0; int mx = 0; double b2rel = 0;
    long by_w[NW]; memset(by_w, 0, sizeof by_w);
    for (long r = 0; r < rows; r++) {
        const int n = r < NW * 2000 ? fixed[r % NW] : QK * (1 + rnd() % (14336 / QK));
        const int nb = n / QK;
        // modes: mostly random, every case of the adversarial grid visited many times
        const int xs = r % 6, nm = (r / 6) % 4, ys = (r / 24) % 6, am = (r / 144) % 6;
        fill_x(x, nb, xs, nm); fill_y(y, nb, ys, am);
        float s_st, s_ns, s_b1, s_bm, s_bo, s_b2;
        dot_stock(n, &s_st, x, y);
        prep(n, y, c0, dy, 0); dot_nosub(n, &s_ns, x, y, c0, dy);
        prep(n, y, cm, dy, MAGIC); dot_b1s(n, &s_b1, x, y, cm, dy); dot_bad_m(n, &s_bm, x, y, cm, dy); dot_bad_o(n, &s_bo, x, y, cm, dy);
        mis_ns += memcmp(&s_st, &s_ns, 4) != 0; mis_b1s += memcmp(&s_st, &s_b1, 4) != 0;
        mis_bm += memcmp(&s_st, &s_bm, 4) != 0; mis_bo += memcmp(&s_st, &s_bo, 4) != 0;
        if (memcmp(&s_st, &s_b1, 4) && mis_b1s <= 5)
            printf("  b1s mismatch row %ld n %d modes %d%d%d%d: stock %a b1s %a\n", r, n, xs, nm, ys, am, s_st, s_b1);
        int m = max_lane(x, y, nb); if (m > mx) mx = m;
        if (r < NW * 2000) by_w[r % NW]++;
        // b2 against stock, relative to the sum of |terms| (terms in double, as a scale for the rounding)
        if (xs == 0 && ys == 0) {
            prep_b2(n, y, c2, dy); dot_b2(n, &s_b2, x, y, c2, dy);
            double absum = 0;
            for (int b = 0; b < nb; b++) for (int j = 0; j < 16; j++)
                absum += fabs((double) h2f(x[b].d) * h2f(y[b].d)) * (abs(((x[b].qs[j] & 15) - 8) * y[b].qs[j]) + abs(((x[b].qs[j] >> 4) - 8) * y[b].qs[j + 16]));
            if (absum > 0 && isfinite(s_st) && isfinite(s_b2)) { double rel = fabs((double) s_b2 - s_st) / absum; if (rel > b2rel) b2rel = rel; rows_b++; }
        }
    }
    printf("rows %ld (fixed widths x 2000 each:", rows);
    for (int i = 0; i < NW; i++) printf(" %d", fixed[i]);
    printf("; then random widths 32..14336)\n");
    printf("bit mismatches vs stock: nosub %ld, b1s %ld | negative controls: bad_m %ld, bad_o %ld (must be > 0)\n",
           mis_ns, mis_b1s, mis_bm, mis_bo);
    printf("largest |p| of any int32 lane seen: %d (bound 8192 = 8*8*128; magic range 2^22 = 4194304)\n", mx);
    printf("b2 (numerics change) max |b2 - stock| / sum|terms| over %ld random-scale rows: %.3g\n", rows_b, b2rel);
    fail |= mis_ns || mis_b1s || !mis_bm || !mis_bo || mx > 8192;
    printf("%s\n", fail ? "CHECK FAILED" : "CHECK PASSED");
    free(x); free(y);
    return fail;
}

typedef void (*dotc)(int, float *, const void *, const void *, const int32_t *, const float *);
static double run(int which, const uint8_t * w, size_t rowb, long rows, int n, const block_q8_0 * y, float * out) {
    static int32_t c[4*MAXNB]; static float dy[MAXNB];
    const double t0 = now();
    if (which == 1) prep(n, y, c, dy, 0); else if (which == 2) prep(n, y, c, dy, MAGIC); else if (which == 3) prep_b2(n, y, c, dy);
    const dotc f = which == 1 ? dot_nosub : which == 2 ? dot_b1s : dot_b2;
    for (long r = 0; r < rows; r++) {
        if (which == 0) dot_stock(n, out + r, w + r * rowb, y); else f(n, out + r, w + r * rowb, y, c, dy);
    }
    return now() - t0;
}
static int bench(long rows, int n, int reps, long cold_mb) {
    const int nb = n / QK; const size_t rowb = nb * sizeof(block_q4_0), mat = rows * rowb;
    const long ncopy = cold_mb * 1024 * 1024 / mat > 1 ? cold_mb * 1024 * 1024 / mat : 1;
    uint8_t * w = malloc(mat * ncopy); block_q8_0 * y = malloc(nb * sizeof *y); float * o = malloc(rows * 4 * sizeof(float));
    for (long k = 0; k < ncopy; k++) for (long r = 0; r < rows; r++) fill_x((block_q4_0 *) (w + k * mat + r * rowb), nb, 0, 0);
    fill_y(y, nb, 0, 0);
    for (int i = 0; i < 4; i++) run(i, w, rowb, rows, n, y, o + i * rows);
    if (memcmp(o, o + rows, rows * 4) || memcmp(o, o + 2 * rows, rows * 4)) { printf("identity FAILED in bench\n"); return 1; }
    static const char * nm[] = { "stock", "nosub", "b1s", "b2" };
    printf("host (M4 is a weak proxy; relative only): %ld x %d, 1 thread, best of %d, identity nosub/b1s ok\n", rows, n, reps);
    for (int i = 0; i < 4; i++) {
        double bw = 1e9, bc = 1e9;
        for (int t = 0; t < reps; t++) { double d = run(i, w, rowb, rows, n, y, o); if (d < bw) bw = d; }
        for (int t = 0; t < reps; t++) { double d = run(i, w + (t % ncopy) * mat, rowb, rows, n, y, o); if (d < bc) bc = d; }
        printf("  %-6s warm %7.2f GB/s  %6.3f ns/block | cold (%ld copies) %7.2f GB/s  %6.3f ns/block\n", nm[i],
               mat / bw * 1e-9, bw * 1e9 / (rows * nb), ncopy, mat / bc * 1e-9, bc * 1e9 / (rows * nb));
    }
    free(w); free(y); free(o);
    return 0;
}

int main(int argc, char ** argv) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    if (argc >= 2 && !strcmp(argv[1], "check")) return check(argc > 2 ? atol(argv[2]) : 120000);
    if (argc >= 4 && !strcmp(argv[1], "bench")) {
        const int n = atoi(argv[3]);
        if (n % QK || n / QK > MAXNB) { fprintf(stderr, "width must be a multiple of 32, at most %d\n", QK * MAXNB); return 2; }
        return bench(atol(argv[2]), n, argc > 4 ? atoi(argv[4]) : 20, argc > 5 ? atol(argv[5]) : 1024);
    }
    fprintf(stderr, "usage: %s check [rows] | bench <rows> <width> [reps] [cold_mb]\n", argv[0]);
    return 2;
}
