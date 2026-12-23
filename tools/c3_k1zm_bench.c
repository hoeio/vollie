// host bit-identity check (campaign 3 memo-28 T43, Tom): k1zm, the strip kernel K1 in SDOT form (k1z of
// tools/c3_k1v_bench.c) joined to k1m4's float step (magic convert, two-op signed fp16 scale), against P1's K1 kernel
// (patches/llama.cpp-c3/0032-p1-column-rule.patch, vollie_c3col_strip, non-E6 form) and against ggml's NEON
// ggml_gemv_q4_0_4x4_q8_0 on the same masked Q8_0 input. Check only: no runtime, no knob, no patch, no timing.
//   p1     0032's strip kernel, verbatim apart from taking the quantised column q[] as input (0032 quantises the masked
//          f32 column itself with ggml's from_float, which never emits -128) and the E6 branch dropped.
//          Kept list: columns with q != 0, as 0032. int16 lanes, SCVTF + FCVTL float step.
//   k1zm   same layout, same kept list. Four kept columns are zipped into row quads (2 ZIP levels), SDOT into int32 lanes
//          that START at M - 8 * sum(kept x) (M = 0x4B400000), so after the SDOTs a lane holds the IEEE bits of
//          12582912 + p and one FSUB 12582912 gives (float) p (b1s's convert; no SUB of the correction, no SCVTF).
//          Scale: SSHLL #13 of the signed fp16 bits, BIC 0x70000000 -> dw * 2^-112 with its sign, times dx * 2^112
//          (k1m4). Float step per row and block: acc = fma(acc, (float) p, round(dx * dw)), as P1. A ragged last quad
//          repeats the first kept column with x = 0 (adds exactly 0 to an int32 lane).
//   stock  ggml_gemv_q4_0_4x4_q8_0 (NEON + dotprod), copied from tools/c3_k1v_bench.c: the op P1 claims to equal.
//   bad1   k1zm with the pad slots carrying the first kept x instead of 0 (negative control: ragged quads)
//   bad2   k1zm with BIC 0x30000000 (negative control: negative weight scales)
// Exactness ranges (checked at their edges by `check`):
//   p = sum over kept j of (q_j - 8) x_j, q in [0,15], x in [-127,127]: |p| <= 32 * 8 * 127 = 32512.
//   K1 (P1): int16 lanes sum q x mod 2^16, then minus 8 sum x mod 2^16: exact iff p in [-32768, 32767]. ggml's Q8_0
//            quantiser gives |x| <= 127, so it holds; with x = -128 (never emitted) p can reach 32768 and K1 wraps.
//   k1zm:    int32 lane = M - 8 sum x + partial sums of q x; |8 sum x| <= 32512, |partial| <= 32 * 15 * 128 = 61440, so
//            no int32 wrap (M < 2^31 - 2^17). Final lane M + p; the magic convert is exact for p in [-2^22, 2^22].
//   scale:   for every finite fp16 h, bits(sign | (h & 0x7fff) << 13) = dw * 2^-112 exactly (subnormal fp16 -> subnormal
//            f32, exact); dx * 2^112 is exact for finite fp16 dx (< 2^128); round(dx2 * y) = round(dx * dw) since both
//            products are the same real number and |dx * dw| is 0 or >= 2^-48 (a normal f32). Checked exhaustively.
// build (host, M4):  clang -O3 -Wall -march=armv8.2-a+dotprod+fp16 -o lab/c3/bench/k1zm tools/c3_k1zm_bench.c
// build (kit flags): <NDK r28>/clang --target=aarch64-linux-android28 -O3 -march=armv8.2-a+dotprod+fp16 [-S]
// usage: k1zm check [calls_per_weight_config=10] [selfcheck=1]   exit 1 on any failure
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define QK 32
#define TR 128
#define KB (TR * 18)
#define MAXNB 512
#define MAGIC 0x4B400000
typedef struct { uint16_t d; uint8_t qs[16]; } bq4;
typedef struct { uint16_t d; int8_t qs[32]; } bq8;
typedef struct { __fp16 d[4]; uint8_t qs[64]; } bq4x4;
static inline float h2f(uint16_t h) { __fp16 t; memcpy(&t, &h, 2); return (float) t; }

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t) rs; }

// ---- P1 (0032 vollie_c3col_strip, non-E6), threads as 0032: tiles [ith * nt / nth, (ith + 1) * nt / nth)
__attribute__((noinline)) void p1_k1(const uint8_t * w, int M, int K, const bq8 * q, float * dst, int ith, int nth) {
    const int nb = K / QK;
    uint8_t kc[MAXNB][32]; int16_t nk[MAXNB]; int sx[MAXNB];
    for (int b = 0; b < nb; b++) {
        int n = 0, s = 0;
        for (int j = 0; j < 32; j++) if (q[b].qs[j]) { kc[b][n++] = (uint8_t) j; s += q[b].qs[j]; }
        nk[b] = (int16_t) n; sx[b] = s;
    }
    const int nt = M / TR;
    const int t0 = ith * nt / nth, t1 = (ith + 1) * nt / nth;
    const uint8x16_t m4 = vdupq_n_u8(15);
    for (int t = t0; t < t1; t++) {
        float * af = dst + (size_t) t * TR;
        for (int i = 0; i < TR; i += 4) vst1q_f32(af + i, vdupq_n_f32(0));
        for (int b = 0; b < nb; b++) {
            const int n = nk[b]; if (!n) continue;
            const uint8_t * p = w + ((size_t) t * nb + b) * KB; const __fp16 * d = (const __fp16 *) p; const uint8_t * col = p + TR * 2;
            const int16x8_t corr = vdupq_n_s16((int16_t)(8 * sx[b]));
            const float32x4_t vdx = vdupq_n_f32(h2f(q[b].d));
            int16x8_t a[16];
            for (int i = 0; i < 16; i++) a[i] = vdupq_n_s16(0);
            for (int k = 0; k < n; k++) {
                const int j = kc[b][k]; const int8x16_t xv = vdupq_n_s8(q[b].qs[j]); const int8x8_t xh = vget_low_s8(xv);
                const uint8_t * c = col + j * 64;
                for (int L = 0; L < 4; L++) {
                    const uint8x16_t v = vld1q_u8(c + 16 * L);
                    const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(v, m4)), hi = vreinterpretq_s8_u8(vshrq_n_u8(v, 4));
                    a[4*L + 0] = vmlal_s8(a[4*L + 0], vget_low_s8(lo), xh); a[4*L + 1] = vmlal_high_s8(a[4*L + 1], lo, xv);
                    a[4*L + 2] = vmlal_s8(a[4*L + 2], vget_low_s8(hi), xh); a[4*L + 3] = vmlal_high_s8(a[4*L + 3], hi, xv);
                }
            }
            for (int i = 0; i < 16; i++) {
                const int16x8_t v = vsubq_s16(a[i], corr); const float16x8_t dw = vld1q_f16(d + 8 * i);
                vst1q_f32(af + 8*i,     vfmaq_f32(vld1q_f32(af + 8*i),     vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), vmulq_f32(vdx, vcvt_f32_f16(vget_low_f16(dw)))));
                vst1q_f32(af + 8*i + 4, vfmaq_f32(vld1q_f32(af + 8*i + 4), vcvtq_f32_s32(vmovl_high_s16(v)),           vmulq_f32(vdx, vcvt_high_f32_f16(dw))));
            }
        }
    }
}

// ---- k1zm (BAD 0) and its negative controls (BAD 1, 2; compile-time constants, so each copy is a clean kernel)
static inline __attribute__((always_inline)) void k1zm_body(const uint8_t * w, int M, int K, const bq8 * q, float * dst, int ith, int nth, const int BAD) {
    const int nb = K / QK;
    int32_t xq[MAXNB][8]; int jq[MAXNB][32]; int nq[MAXNB]; int32_t ini[MAXNB];
    for (int b = 0; b < nb; b++) {   // kept list as 0032 (q != 0), packed into quads of byte offsets and x
        int n = 0, s = 0; int8_t * xb = (int8_t *) xq[b];
        for (int j = 0; j < 32; j++) if (q[b].qs[j]) { jq[b][n] = j * 64; xb[n] = q[b].qs[j]; s += q[b].qs[j]; n++; }
        const int nqb = (n + 3) / 4;
        for (int i = n; i < 4 * nqb; i++) { xb[i] = BAD == 1 ? xb[0] : 0; jq[b][i] = jq[b][0]; }
        nq[b] = nqb; ini[b] = MAGIC - 8 * s;
    }
    const int nt = M / TR;
    const int t0 = ith * nt / nth, t1 = (ith + 1) * nt / nth;
    const uint8x16_t m4 = vdupq_n_u8(15);
    for (int t = t0; t < t1; t++) {
        float * af = dst + (size_t) t * TR;
        for (int i = 0; i < TR; i += 4) vst1q_f32(af + i, vdupq_n_f32(0));
        for (int b = 0; b < nb; b++) {
            const int nqb = nq[b]; if (!nqb) continue;
            const uint8_t * p = w + ((size_t) t * nb + b) * KB; const int16_t * d = (const int16_t *) p; const uint8_t * col = p + TR * 2;
            const int * jb = jq[b]; const int32_t * xb = xq[b];
            const int32x4_t init = vdupq_n_s32(ini[b]);
            const float32x4_t vdx = vdupq_n_f32(h2f(q[b].d) * 0x1p112f);
            float32x4_t vmagf = vdupq_n_f32(12582912.0f); int32x4_t vbic = vdupq_n_s32(BAD == 2 ? 0x30000000 : 0x70000000);
            __asm__ volatile("" : "+w"(vmagf), "+w"(vbic));   // keep the constants in registers (no per-group DUP)
            for (int L = 0; L < 4; L++) {   // 32 rows: low nibbles rows 32L + 0..15, high nibbles rows 32L + 16..31
                int32x4_t a0 = init, a1 = init, a2 = init, a3 = init, h0 = init, h1 = init, h2 = init, h3 = init;
                const uint8_t * cl = col + 16 * L;
                int k = 0;
                do {   // nqb >= 1 here; a do-while keeps clang from emitting the accumulator copies twice
                    const uint8x16_t c0 = vld1q_u8(cl + jb[4 * k]), c1 = vld1q_u8(cl + jb[4 * k + 1]), c2 = vld1q_u8(cl + jb[4 * k + 2]), c3 = vld1q_u8(cl + jb[4 * k + 3]);
                    const int8x16_t xv = vreinterpretq_s8_s32(vld1q_dup_s32(xb + k));
                    const uint16x8_t p0 = vreinterpretq_u16_u8(vzip1q_u8(c0, c1)), p1 = vreinterpretq_u16_u8(vzip2q_u8(c0, c1));
                    const uint16x8_t r0 = vreinterpretq_u16_u8(vzip1q_u8(c2, c3)), r1 = vreinterpretq_u16_u8(vzip2q_u8(c2, c3));
                    uint8x16_t u;
                    u = vreinterpretq_u8_u16(vzip1q_u16(p0, r0)); a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vandq_u8(u, m4)), xv); h0 = vdotq_s32(h0, vreinterpretq_s8_u8(vshrq_n_u8(u, 4)), xv);
                    u = vreinterpretq_u8_u16(vzip2q_u16(p0, r0)); a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vandq_u8(u, m4)), xv); h1 = vdotq_s32(h1, vreinterpretq_s8_u8(vshrq_n_u8(u, 4)), xv);
                    u = vreinterpretq_u8_u16(vzip1q_u16(p1, r1)); a2 = vdotq_s32(a2, vreinterpretq_s8_u8(vandq_u8(u, m4)), xv); h2 = vdotq_s32(h2, vreinterpretq_s8_u8(vshrq_n_u8(u, 4)), xv);
                    u = vreinterpretq_u8_u16(vzip2q_u16(p1, r1)); a3 = vdotq_s32(a3, vreinterpretq_s8_u8(vandq_u8(u, m4)), xv); h3 = vdotq_s32(h3, vreinterpretq_s8_u8(vshrq_n_u8(u, 4)), xv);
                } while (++k < nqb);
                const int32x4_t s[8] = { a0, a1, a2, a3, h0, h1, h2, h3 };   // group g = rows 32L + 4g .. 32L + 4g + 3
                for (int g = 0; g < 8; g += 2) {
                    const int r = 32 * L + 4 * g; const int16x8_t h = vld1q_s16(d + r);
                    const float32x4_t pl = vmulq_f32(vdx, vreinterpretq_f32_s32(vbicq_s32(vshll_n_s16(vget_low_s16(h), 13), vbic)));
                    const float32x4_t ph = vmulq_f32(vdx, vreinterpretq_f32_s32(vbicq_s32(vshll_high_n_s16(h, 13), vbic)));
                    vst1q_f32(af + r,     vfmaq_f32(vld1q_f32(af + r),     vsubq_f32(vreinterpretq_f32_s32(s[g]), vmagf),     pl));
                    vst1q_f32(af + r + 4, vfmaq_f32(vld1q_f32(af + r + 4), vsubq_f32(vreinterpretq_f32_s32(s[g + 1]), vmagf), ph));
                }
            }
        }
    }
}
__attribute__((noinline)) void k1zm(const uint8_t * w, int M, int K, const bq8 * q, float * dst, int ith, int nth) { k1zm_body(w, M, K, q, dst, ith, nth, 0); }
__attribute__((noinline)) void k1zm_bad1(const uint8_t * w, int M, int K, const bq8 * q, float * dst, int ith, int nth) { k1zm_body(w, M, K, q, dst, ith, nth, 1); }
__attribute__((noinline)) void k1zm_bad2(const uint8_t * w, int M, int K, const bq8 * q, float * dst, int ith, int nth) { k1zm_body(w, M, K, q, dst, ith, nth, 2); }

// ---- stock ggml_gemv_q4_0_4x4_q8_0 (NEON), rows [r0, r1), from tools/c3_k1v_bench.c
__attribute__((noinline)) void stock(const uint8_t * w, int nb, const bq8 * x, float * y, int r0, int r1) {
    for (int c = r0; c < r1; c += 4) {
        const bq4x4 * b = (const bq4x4 *) w + (size_t)(c / 4) * nb; float32x4_t acc = vdupq_n_f32(0);
        for (int k = 0; k < nb; k++, b++) {
            int8x16_t b0 = vld1q_s8((const int8_t *) b->qs), b1 = vld1q_s8((const int8_t *) b->qs + 16);
            int8x16_t b2 = vld1q_s8((const int8_t *) b->qs + 32), b3 = vld1q_s8((const int8_t *) b->qs + 48);
            float16x4_t bd = vld1_f16((const __fp16 *) b->d);
            int8x16_t a0 = vld1q_s8(x[k].qs), a1 = vld1q_s8(x[k].qs + 16);
            float16x4_t ad = vld1_dup_f16((const __fp16 *) &x[k].d);
            int32x4_t r = vdupq_n_s32(0);
            r = vdotq_laneq_s32(r, b0 << 4, a0, 0); r = vdotq_laneq_s32(r, b1 << 4, a0, 1);
            r = vdotq_laneq_s32(r, b2 << 4, a0, 2); r = vdotq_laneq_s32(r, b3 << 4, a0, 3);
            r = vdotq_laneq_s32(r, b0 & 0xf0U, a1, 0); r = vdotq_laneq_s32(r, b1 & 0xf0U, a1, 1);
            r = vdotq_laneq_s32(r, b2 & 0xf0U, a1, 2); r = vdotq_laneq_s32(r, b3 & 0xf0U, a1, 3);
            acc = vfmaq_f32(acc, vcvtq_n_f32_s32(r, 4), vmulq_f32(vcvt_f32_f16(ad), vcvt_f32_f16(bd)));
        }
        vst1q_f32(y + c, acc);
    }
}

// ---- layouts from the file's row blocks: 4x4 repack (stock) and 0032's to_strip (K1)
static void to_4x4(const bq4 * w, int N, int nb, uint8_t * out) {
    for (int r = 0; r < N; r += 4) for (int b = 0; b < nb; b++) {
        bq4x4 * o = (bq4x4 *) out + (size_t)(r / 4) * nb + b;
        for (int k = 0; k < 4; k++) memcpy(&o->d[k], &w[(size_t)(r + k) * nb + b].d, 2);
        for (int i = 0; i < 16; ++i) { uint32_t e; memcpy(&e, &w[(size_t)(r + i % 4) * nb + b].qs[(i / 4) * 4], 4); e ^= 0x88888888u; memcpy(&o->qs[i * 4], &e, 4); }
    }
}
static void to_strip(const bq4 * w, int M, int nb, uint8_t * out) {   // 0032 to_strip, on the row blocks
    for (int t = 0; t < M / TR; t++) for (int b = 0; b < nb; b++) {
        uint8_t * p = out + ((size_t) t * nb + b) * KB; uint8_t * col = p + TR * 2;
        for (int r = 0; r < TR; r++) memcpy(p + 2 * r, &w[(size_t)(t * TR + r) * nb + b].d, 2);
        for (int j = 0; j < 32; j++) for (int k = 0; k < 64; k++) {
            const int r0 = t * TR + (k / 16) * 32 + k % 16; const bq4 * lo = &w[(size_t) r0 * nb + b], * hi = &w[(size_t)(r0 + 16) * nb + b];
            const uint8_t ql = j < 16 ? lo->qs[j] & 15 : lo->qs[j - 16] >> 4, qh = j < 16 ? hi->qs[j] & 15 : hi->qs[j - 16] >> 4;
            col[j * 64 + k] = (uint8_t)(ql | (qh << 4));
        }
    }
}

// ---- data (modes as tools/c3_b1s_bench.c)
static uint16_t rand_h(void) { uint16_t h; do h = (uint16_t) rnd(); while ((h & 0x7c00) == 0x7c00); return h; }   // any finite fp16
static uint16_t scale(int mode) {   // 0 random finite, 1 +-65504, 2 +-0, 3 subnormal, 4 -0, 5 mix of all
    if (mode == 5) mode = rnd() % 5;
    const uint16_t sg = (rnd() & 1) << 15;
    switch (mode) { case 0: return rand_h(); case 1: return sg | 0x7bff; case 2: return sg; case 3: return sg | (1 + rnd() % 0x3ff); default: return 0x8000; }
}
static void fill_w(bq4 * w, size_t n, int smode, int nmode) {   // nmode 0 random, 1 all 0x00, 2 all 0xFF, 3 mix per block
    for (size_t i = 0; i < n; i++) {
        w[i].d = scale(smode); const int m = nmode == 3 ? rnd() % 3 : nmode;
        for (int j = 0; j < 16; j++) w[i].qs[j] = m == 0 ? (uint8_t) rnd() : m == 1 ? 0x00 : 0xFF;
    }
}
// x: amode 0 random [-127,127], 1 all +127, 2 all -127, 3 mix per block, 4 all -128 (outside ggml's quantiser: edge probe)
// kmode: keep 1.0, 0.6, 0.4, per-block keep uniform in {0/32 .. 32/32}, 0.6 with every 5th block empty
static void fill_x(bq8 * x, int nb, int asmode, int amode, int kmode) {
    static const double kp[] = { 1.0, 0.6, 0.4, -1, 0.6 };
    for (int b = 0; b < nb; b++) {
        x[b].d = scale(asmode); const int m = amode == 3 ? rnd() % 3 : amode;
        const double p = kp[kmode] < 0 ? (rnd() % 33) / 32.0 : (kmode == 4 && b % 5 == 2) ? 0.0 : kp[kmode];
        for (int j = 0; j < 32; j++) {
            int v = m == 0 ? (int)(rnd() % 255) - 127 : m == 1 ? 127 : m == 2 ? -127 : -128;
            if ((rnd() & 0xffff) >= p * 65536) v = 0;
            x[b].qs[j] = (int8_t) v;
        }
    }
}
static int max_p(const bq4 * w, int nb, const bq8 * x, int rows) {   // largest |p| over the first rows (scalar)
    int mx = 0;
    for (int r = 0; r < rows; r++) for (int b = 0; b < nb; b++) {
        int p = 0; const bq4 * q = &w[(size_t) r * nb + b];
        for (int j = 0; j < 16; j++) p += ((q->qs[j] & 15) - 8) * x[b].qs[j] + ((q->qs[j] >> 4) - 8) * x[b].qs[j + 16];
        if (abs(p) > mx) mx = abs(p);
    }
    return mx;
}

static long selfcheck(void) {
    long bad = 0;
    for (int32_t i = -(1 << 22); i <= (1 << 22); i++) { float f, g = (float) i; int32_t b = MAGIC + i; memcpy(&f, &b, 4); f -= 12582912.0f; bad += memcmp(&f, &g, 4) != 0; }
    int32_t o1 = MAGIC + (1 << 22) + 1, o2 = MAGIC - (1 << 22) - 1; float f1, f2; memcpy(&f1, &o1, 4); memcpy(&f2, &o2, 4); f1 -= 12582912.0f; f2 -= 12582912.0f;
    const int edge = f1 != (float)((1 << 22) + 1) && f2 != (float)(-(1 << 22) - 1);
    printf("magic convert: %ld mismatches over [-2^22, 2^22]; at 2^22+1 and -2^22-1 it %s\n", bad, edge ? "fails, as it must" : "does NOT fail (check broken)");
    long sbad = 0, nn = 0;
    for (uint32_t dxb = 0; dxb < 65536; dxb++) {   // every finite fp16 dx x every finite fp16 dw, vector path of k1zm
        if ((dxb & 0x7c00) == 0x7c00) continue;
        const float dx = h2f((uint16_t) dxb); const float32x4_t vdx = vdupq_n_f32(dx), vdx2 = vdupq_n_f32(dx * 0x1p112f);
        for (uint32_t h = 0; h < 65536; h += 8) {
            if ((h & 0x7c00) == 0x7c00) continue;   // inf / nan scales do not occur in a valid file (8-aligned: whole groups)
            int16_t hb[8]; for (int k = 0; k < 8; k++) hb[k] = (int16_t)(uint16_t)(h + k);
            const int16x8_t hv = vld1q_s16(hb); float16x8_t fv; memcpy(&fv, hb, 16);
            const float32x4_t rl = vmulq_f32(vdx, vcvt_f32_f16(vget_low_f16(fv))), rh = vmulq_f32(vdx, vcvt_high_f32_f16(fv));
            const float32x4_t gl = vmulq_f32(vdx2, vreinterpretq_f32_s32(vbicq_s32(vshll_n_s16(vget_low_s16(hv), 13), vdupq_n_s32(0x70000000))));
            const float32x4_t gh = vmulq_f32(vdx2, vreinterpretq_f32_s32(vbicq_s32(vshll_high_n_s16(hv, 13), vdupq_n_s32(0x70000000))));
            sbad += memcmp(&rl, &gl, 16) != 0; sbad += memcmp(&rh, &gh, 16) != 0; nn += 8;
        }
    }
    printf("signed scale: %ld mismatching 4-lane groups over %ld (dx, dw) pairs of finite fp16 (every pair)\n", sbad, nn);
    return bad + sbad + !edge;
}

int main(int argc, char ** argv) {
    if (argc < 2 || strcmp(argv[1], "check")) { fprintf(stderr, "usage: %s check [calls_per_weight_config=10] [selfcheck=1]\n", argv[0]); return 2; }
    const int CALLS = argc > 2 ? atoi(argv[2]) : 10, SELF = argc > 3 ? atoi(argv[3]) : 1;
    int fail = 0;
    if (SELF) fail |= selfcheck() != 0;
    static const int shapes[][2] = { { 4096, 4096 }, { 11008, 4096 }, { 4096, 11008 }, { 128, 32 }, { 128, 4096 }, { 256, 96 }, { 384, 160 }, { 640, 16384 } };
    const int NS = sizeof shapes / sizeof shapes[0];
    long rows = 0, mis_zm = 0, mis_p1s = 0, mis_zms = 0, bad1 = 0, bad2 = 0, calls = 0, rows_by_shape[8] = { 0 };
    long e128_rows = 0, e128_p1 = 0, e128_zm = 0; int mxp = 0;
    for (int wc = 0; wc < NS * 24; wc++) {
        const int M = shapes[wc % NS][0], K = shapes[wc % NS][1], nb = K / QK, smode = (wc / NS) % 6, nmode = (wc / NS / 6) % 4;
        bq4 * w = malloc((size_t) M * nb * sizeof *w); uint8_t * ws = malloc((size_t) M * nb * 18), * w4 = malloc((size_t) M * nb * 18);
        fill_w(w, (size_t) M * nb, smode, nmode); to_strip(w, M, nb, ws); to_4x4(w, M, nb, w4);
        float * yp = malloc(4 * M), * yz = malloc(4 * M), * ys = malloc(4 * M), * yb = malloc(4 * M);
        bq8 * x = malloc(nb * sizeof *x);
        const int ncalls = M * K >= 4096 * 4096 ? CALLS : 4 * CALLS;
        for (int c = 0; c < ncalls; c++) {
            const int amode = c % 4, kmode = (c / 4 + wc) % 5, asmode = (c + wc) % 6;
            fill_x(x, nb, asmode, amode, kmode);
            p1_k1(ws, M, K, x, yp, 0, 1);
            const int nth = 1 + (c + wc) % 3;   // k1zm in 1 to 3 parts: the tile split edges of 0032's thread rule
            for (int i = 0; i < nth; i++) k1zm(ws, M, K, x, yz, i, nth);
            stock(w4, nb, x, ys, 0, M);
            for (int r = 0; r < M; r++) { mis_zm += memcmp(yp + r, yz + r, 4) != 0; mis_p1s += memcmp(yp + r, ys + r, 4) != 0; mis_zms += memcmp(yz + r, ys + r, 4) != 0; }
            k1zm_bad1(ws, M, K, x, yb, 0, 1); for (int r = 0; r < M; r++) bad1 += memcmp(yp + r, yb + r, 4) != 0;
            k1zm_bad2(ws, M, K, x, yb, 0, 1); for (int r = 0; r < M; r++) bad2 += memcmp(yp + r, yb + r, 4) != 0;
            const int m = max_p(w, nb, x, M < 128 ? M : 128); if (m > mxp) mxp = m;
            rows += M; rows_by_shape[wc % NS] += M; calls++;
            if (mis_zm && mis_zm < 4 && memcmp(yp, yz, 4 * M)) printf("  k1zm mismatch: wc %d call %d shape %dx%d\n", wc, c, M, K);
        }
        // edge probe: x = -128 on every input (never produced by ggml's quantiser), nibbles 0x00 rows reach p = 32768
        if (nmode == 1 && wc % NS == 4) {
            fill_x(x, nb, 0, 4, 0); p1_k1(ws, M, K, x, yp, 0, 1); k1zm(ws, M, K, x, yz, 0, 1); stock(w4, nb, x, ys, 0, M);
            for (int r = 0; r < M; r++) { e128_p1 += memcmp(yp + r, ys + r, 4) != 0; e128_zm += memcmp(yz + r, ys + r, 4) != 0; }
            e128_rows += M;
        }
        free(w); free(ws); free(w4); free(yp); free(yz); free(ys); free(yb); free(x);
    }
    printf("calls %ld, output rows %ld; rows by shape:", calls, rows);
    for (int i = 0; i < NS; i++) printf(" %dx%d=%ld", shapes[i][0], shapes[i][1], rows_by_shape[i]);
    printf("\nmismatches (memcmp of each output float): k1zm vs P1 %ld | P1 vs stock 4x4 gemv %ld | k1zm vs stock %ld\n", mis_zm, mis_p1s, mis_zms);
    printf("negative controls vs P1 (must be > 0): bad1 (pad x != 0) %ld, bad2 (BIC 0x30000000) %ld\n", bad1, bad2);
    printf("largest |p| seen (first 128 rows of each call): %d (bound 32512 = 32*8*127; K1 int16 limit 32767; magic 2^22)\n", mxp);
    printf("edge x = -128 (outside ggml's Q8_0 range), %ld rows: P1 vs stock %ld mismatches (K1 int16 wrap expected), k1zm vs stock %ld\n", e128_rows, e128_p1, e128_zm);
    fail |= mis_zm || mis_p1s || mis_zms || !bad1 || !bad2 || mxp != 32512 || !e128_p1 || e128_zm;
    printf("%s\n", fail ? "CHECK FAILED" : "CHECK PASSED");
    return fail;
}
