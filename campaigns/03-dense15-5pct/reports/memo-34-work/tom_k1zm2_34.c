// memo-34 (Tom): k1zm for two positions. One walk over the UNION of the two kept lists; a column the other position dropped enters this
// position with x = 0, so each position's int32 sums, and its floats, equal its one-position output bit for bit. host check + A78 count.
#define main tool_main
#include "../../../../tools/c3_k1zm_bench.c"
#undef main
#include <time.h>
__attribute__((noinline)) void k1zm2(const uint8_t * w, int M, int K, const bq8 * const q[2], float * const dst[2]) {
    const int nb = K / QK; static int32_t xq[2][MAXNB][8]; static int jq[MAXNB][32]; int nq[MAXNB]; int32_t ini[2][MAXNB];
    for (int b = 0; b < nb; b++) { int n = 0, s[2] = {0, 0}; int8_t * x0 = (int8_t *) xq[0][b], * x1 = (int8_t *) xq[1][b];
        for (int j = 0; j < 32; j++) { const int a = q[0][b].qs[j], c = q[1][b].qs[j]; if (a | c) { jq[b][n] = j * 64; x0[n] = a; x1[n] = c; s[0] += a; s[1] += c; n++; } }
        const int nqb = (n + 3) / 4; for (int i = n; i < 4 * nqb; i++) { x0[i] = x1[i] = 0; jq[b][i] = jq[b][0]; }
        nq[b] = nqb; ini[0][b] = MAGIC - 8 * s[0]; ini[1][b] = MAGIC - 8 * s[1]; }
    const uint8x16_t m4 = vdupq_n_u8(15);
    for (int t = 0; t < M / TR; t++) { float * af0 = dst[0] + (size_t) t * TR, * af1 = dst[1] + (size_t) t * TR; memset(af0, 0, TR * 4); memset(af1, 0, TR * 4);
        for (int b = 0; b < nb; b++) { const int nqb = nq[b]; if (!nqb) continue;
            const uint8_t * p = w + ((size_t) t * nb + b) * KB; const int16_t * d = (const int16_t *) p; const uint8_t * col = p + TR * 2; const int * jb = jq[b];
            const float32x4_t v0 = vdupq_n_f32(h2f(q[0][b].d) * 0x1p112f), v1 = vdupq_n_f32(h2f(q[1][b].d) * 0x1p112f);
            float32x4_t mf = vdupq_n_f32(12582912.0f); int32x4_t bc = vdupq_n_s32(0x70000000); __asm__ volatile("" : "+w"(mf), "+w"(bc));
            for (int L = 0; L < 4; L++) { int32x4_t a[8], c[8]; for (int i = 0; i < 8; i++) { a[i] = vdupq_n_s32(ini[0][b]); c[i] = vdupq_n_s32(ini[1][b]); }
                const uint8_t * cl = col + 16 * L; int k = 0;
                do { const uint8x16_t c0 = vld1q_u8(cl + jb[4*k]), c1 = vld1q_u8(cl + jb[4*k+1]), c2 = vld1q_u8(cl + jb[4*k+2]), c3 = vld1q_u8(cl + jb[4*k+3]);
                    const int8x16_t xv = vreinterpretq_s8_s32(vld1q_dup_s32(xq[0][b] + k)), yv = vreinterpretq_s8_s32(vld1q_dup_s32(xq[1][b] + k));
                    const uint16x8_t p0 = vreinterpretq_u16_u8(vzip1q_u8(c0, c1)), p1 = vreinterpretq_u16_u8(vzip2q_u8(c0, c1)), r0 = vreinterpretq_u16_u8(vzip1q_u8(c2, c3)), r1 = vreinterpretq_u16_u8(vzip2q_u8(c2, c3));
                    #define G(i, z) { const uint8x16_t u = vreinterpretq_u8_u16(z); const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(u, m4)), hi = vreinterpretq_s8_u8(vshrq_n_u8(u, 4)); \
                        a[i] = vdotq_s32(a[i], lo, xv); a[i+4] = vdotq_s32(a[i+4], hi, xv); c[i] = vdotq_s32(c[i], lo, yv); c[i+4] = vdotq_s32(c[i+4], hi, yv); }
                    G(0, vzip1q_u16(p0, r0)) G(1, vzip2q_u16(p0, r0)) G(2, vzip1q_u16(p1, r1)) G(3, vzip2q_u16(p1, r1))
                } while (++k < nqb);
                for (int g = 0; g < 8; g += 2) { const int r = 32 * L + 4 * g; const int16x8_t h = vld1q_s16(d + r);
                    const float32x4_t l = vreinterpretq_f32_s32(vbicq_s32(vshll_n_s16(vget_low_s16(h), 13), bc)), u = vreinterpretq_f32_s32(vbicq_s32(vshll_high_n_s16(h, 13), bc));
                    #define S(af, s, v) vst1q_f32(af + r, vfmaq_f32(vld1q_f32(af + r), vsubq_f32(vreinterpretq_f32_s32(s[g]), mf), vmulq_f32(v, l))); vst1q_f32(af + r + 4, vfmaq_f32(vld1q_f32(af + r + 4), vsubq_f32(vreinterpretq_f32_s32(s[g+1]), mf), vmulq_f32(v, u)));
                    S(af0, a, v0) S(af1, c, v1) } } } }
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
#ifndef COUNT
int main(void) { srand(7); int bad = 0, n = 0, neg = 0;
    for (int sh = 0; sh < 2; sh++) { const int K = sh ? 11008 : 4096, nb = K / 32, M = 256; uint8_t * w = malloc((size_t) M / TR * nb * KB); bq8 * x[2] = { malloc(nb * sizeof(bq8)), malloc(nb * sizeof(bq8)) }; float * y[2] = { malloc(4*M), malloc(4*M) }, * z = malloc(4*M);
        for (int it = 0; it < 40; it++) { for (int i = 0; i < M / TR * nb; i++) { uint8_t * p = w + (size_t) i * KB; for (int j = 0; j < TR; j++) ((__fp16 *) p)[j] = (__fp16)((rand() % 2001 - 1000) * 1e-5f); for (int j = 2 * TR; j < KB; j++) p[j] = rand() >> 7; }
            const int keep = (int[]){ 60, 30, 100, 5 }[it % 4]; for (int j = 0; j < 2; j++) for (int b = 0; b < nb; b++) { __fp16 dd = (__fp16)(0.01f + 0.01f * (rand() % 100) / 100); memcpy(&x[j][b].d, &dd, 2); for (int i = 0; i < 32; i++) x[j][b].qs[i] = rand() % 100 < keep ? rand() % 255 - 127 : 0; }
            k1zm2(w, M, K, (const bq8 * const[2]){ x[0], x[1] }, y); for (int j = 0; j < 2; j++) { p1_k1(w, M, K, x[j], z, 0, 1); bad += memcmp(z, y[j], 4*M) != 0; neg += memcmp(z, y[1-j], 4*M) != 0; n++; } }
        // hot time per pass against K1 run once per position, keep 0.6
        for (int j = 0; j < 2; j++) for (int b = 0; b < nb; b++) for (int i = 0; i < 32; i++) x[j][b].qs[i] = rand() % 100 < 60 ? rand() % 255 - 127 : 0;
        double t1 = 1e9, t2 = 1e9, t3 = 1e9; for (int r = 0; r < 400; r++) { double s = now(); p1_k1(w, M, K, x[0], y[0], 0, 1); p1_k1(w, M, K, x[1], y[1], 0, 1); double e = now(); if (e - s < t1) t1 = e - s; s = now(); k1zm2(w, M, K, (const bq8 * const[2]){ x[0], x[1] }, y); e = now(); if (e - s < t2) t2 = e - s; s = now(); k1zm(w, M, K, x[0], y[0], 0, 1); k1zm(w, M, K, x[1], y[1], 0, 1); e = now(); if (e - s < t3) t3 = e - s; }
        printf("K=%d hot, host M4: K1 twice 1.000 | k1zm twice %.3f | k1zm2 union walk %.3f\n", K, t3 / t1, t2 / t1); }
    printf("identity against 0032's K1 per position: %d bad of %d (swapped-position control differs in %d)\n", bad, n, neg); return bad != 0 || neg != n; }
#endif
