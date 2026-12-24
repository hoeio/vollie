// E31-1 (memo-31, Ebony 4.1): K1g "hole-proof strips" against K1, host identity only (no speed is read on the M4).
// K1g groups G tiles of 128 rows. Per group and block of 32 columns: the Gl x 4 scale lines (tile by tile), then per column j
// its Gl lines one after the other (Gl = G, or the tiles left in the last group). Line (column j, tile t') of a group-block
// sits at base + (4 Gl + j Gl + t') x 64. The kernel is K1's (tools/c3_k1v_bench.c `k1`), tile by tile, same registers and
// order; only the addresses differ. PF=1 issues PRFM for line (j, t' + 1) while reading (j, t'), which is the next 64 B.
// BAD=1 is the broken control (column line at 4 Gl + t' 32 + j: a wrong address) and must fail.
// build: clang -O3 -march=armv8.2-a+dotprod+fp16 -o lab/c3/bench/k1g campaigns/03-dense15-5pct/reports/memo-31-work/tom_k1g_check.c -lpthread
#define main k1v_main
#include "../../../../tools/c3_k1v_bench.c"
#undef main

static size_t k1g_line(int nb, int ntiles, int G, int t, int b, int j, int bad) {   // byte offset of column j (j < 0: scale line -j-1)
    const int g0 = t / G * G, Gl = ntiles - g0 < G ? ntiles - g0 : G, tl = t - g0;
    const size_t base = ((size_t) g0 * nb + (size_t) b * Gl) * KB;
    if (j < 0) return base + (size_t)(4 * tl + (-j - 1)) * 64;
    return base + (size_t)(bad ? 4 * Gl + tl * 32 + j : 4 * Gl + j * Gl + tl) * 64;
}
static void to_k1g(const uint8_t * wk, int N, int nb, int G, uint8_t * out) {   // from K1's layout
    const int nt = N / KT;
    for (int t = 0; t < nt; t++) for (int b = 0; b < nb; b++) {
        const uint8_t * p = wk + ((size_t) t * nb + b) * KB;
        for (int s = 0; s < 4; s++) memcpy(out + k1g_line(nb, nt, G, t, b, -s - 1, 0), p + s * 64, 64);
        for (int j = 0; j < 32; j++) memcpy(out + k1g_line(nb, nt, G, t, b, j, 0), p + KT * 2 + j * 64, 64);
    }
}
static void k1g(const uint8_t * w, int nb, const bq8 * x, const Lists * Ls, float * y, int t0, int t1, int ntiles, int G, int pf, int bad) {
    const uint8x16_t m4 = vdupq_n_u8(15);
    for (int t = t0; t < t1; t++) {
        float * af = y + (size_t) t * KT;
        for (int i = 0; i < KT; i += 4) vst1q_f32(af + i, vdupq_n_f32(0));
        const int last = (t - t / G * G) == (ntiles - t / G * G < G ? ntiles - t / G * G : G) - 1;
        for (int b = 0; b < nb; b++) {
            const int nk = Ls->nk[b]; if (!nk) continue;
            const __fp16 * d = (const __fp16 *)(w + k1g_line(nb, ntiles, G, t, b, -1, 0));
            const uint8_t * kc = Ls->kc + b * 32;
            const int16x8_t corr = vdupq_n_s16((int16_t)(8 * Ls->sx[b])); const float32x4_t vdx = vdupq_n_f32((float) x[b].d);
            int16x8_t a[16];
            for (int i = 0; i < 16; i++) a[i] = vdupq_n_s16(0);
            for (int q = 0; q < nk; q++) {
                const int j = kc[q]; const int8x16_t xv = vdupq_n_s8(x[b].qs[j]); const int8x8_t xh = vget_low_s8(xv);
                const uint8_t * c = w + k1g_line(nb, ntiles, G, t, b, j, bad);
                if (pf && !last) __builtin_prefetch(c + 64);
                K1_COL(c, xv, xh, a)
            }
            K1_FLOAT16(a, af, d, corr, vdx)
        }
    }
}
static int cmpz(const void * a, const void * b) { const size_t x = *(const size_t *) a, y = *(const size_t *) b; return x < y ? -1 : x > y; }
// lines touched per call, and the mean / max of distinct 4 KB pages per tile pass (one tile over all blocks)
static void touch(int k1form, int N, int nb, int G, const Lists * L, long * lines, double * pg_mean, int * pg_max) {
    const int nt = N / KT; long ln = 0, pgs = 0; int mx = 0; size_t * pv = malloc(sizeof(size_t) * (size_t) nb * 36);
    for (int t = 0; t < nt; t++) {
        int np = 0;
        for (int b = 0; b < nb; b++) { if (!L->nk[b]) continue;
            for (int s = -4; s < L->nk[b]; s++) {
                const int j = s < 0 ? s : L->kc[b * 32 + s];
                const size_t off = k1form ? (s < 0 ? ((size_t) t * nb + b) * KB + (size_t)(-s - 1) * 64 : ((size_t) t * nb + b) * KB + KT * 2 + (size_t) j * 64)
                                         : k1g_line(nb, nt, G, t, b, j, 0);
                pv[np++] = off >> 12; ln++;
            } }
        qsort(pv, np, sizeof *pv, cmpz); int u = 0; for (int i = 0; i < np; i++) if (!u || pv[u - 1] != pv[i]) pv[u++] = pv[i];
        pgs += u; if (u > mx) mx = u;
    }
    free(pv); *lines = ln; *pg_mean = (double) pgs / nt; *pg_max = mx;
}
int main(void) {
    const int shapes[3][2] = { { 11008, 4096 }, { 4096, 11008 }, { 4096, 4096 } }; const double keeps[3] = { 0.58, 0.60, 1.0 }; const int Gs[3] = { 4, 8, 16 };
    long fails = 0, cells = 0, bad_caught = 0, bad_cells = 0;
    for (int si = 0; si < 3; si++) for (int ki = 0; ki < 3; ki++) {
        const int N = shapes[si][0], K = shapes[si][1], nb = K / QK, nt = N / KT; const size_t mb = (size_t) N * nb * 18; const double keep = keeps[ki];
        bq4 * w = malloc(mb);   // the bench's weight generator (scales incl. +-0, subnormal, large)
        for (size_t i = 0; i < (size_t) N * nb; i++) { const uint32_t u = rnd() & 1023; float dv = 0.001f + 0.01f * (rnd() & 1023) / 1023.f; if (rnd() & 1) dv = -dv;
            w[i].d = (__fp16) dv; if (u < 10) w[i].d = (__fp16) -0.0f; else if (u < 15) w[i].d = (__fp16) 0.0f; else if (u < 25) { uint16_t h = (uint16_t)((rnd() & 0x3ff) | (rnd() & 0x8000)); memcpy(&w[i].d, &h, 2); } else if (u < 30) w[i].d = (__fp16)(dv * 4000.f);
            for (int k = 0; k < 16; k++) w[i].qs[k] = (uint8_t) rnd(); }
        bq8 * x = malloc(sizeof(bq8) * nb);
        for (int b = 0; b < nb; b++) { x[b].d = (__fp16)(0.01f + 0.02f * (rnd() & 1023) / 1023.f); if (b % 97 == 5) x[b].d = (__fp16) 0.0f; if (b % 89 == 7) x[b].d = (__fp16) 60000.f; for (int k = 0; k < 32; k++) x[b].qs[k] = (int8_t)((int)(rnd() % 255) - 127); }
        Lists L = { nb, calloc(nb, 4), calloc(nb, 32), calloc(nb, sizeof(int)), calloc(nb, sizeof(int)), calloc(nb, 32), calloc(nb, 32 * sizeof(int)), calloc(nb, sizeof(int)) };
        for (int b = 0; b < nb; b++) for (int j = 0; j < 32; j++) if ((rnd() & 0xffff) < keep * 65536) L.mask[b] |= 1u << j;
        build_lists(&L, x);
        uint8_t * wk = malloc(mb), * wg = malloc(mb); to_k1(w, N, nb, wk);
        float * yk = calloc(N, 4), * yg = malloc(4 * (size_t) N);
        k1(wk, nb, x, &L, yk, 0, nt);
        long l1; double p1; int m1; touch(1, N, nb, 0, &L, &l1, &p1, &m1);
        for (int gi = 0; gi < 3; gi++) {
            const int G = Gs[gi]; to_k1g(wk, N, nb, G, wg);
            long lg; double pgm; int pgx; touch(0, N, nb, G, &L, &lg, &pgm, &pgx);
            for (int pf = 0; pf < 2; pf++) {
                memset(yg, 0xA5, 4 * (size_t) N); k1g(wg, nb, x, &L, yg, 0, nt, nt, G, pf, 0);
                long mis = 0; for (int i = 0; i < N; i++) mis += memcmp(&yk[i], &yg[i], 4) != 0;
                cells++; fails += mis != 0 || lg != l1;
                printf("k1g shape=%dx%d keep=%.2f G=%d prfm=%d rows_mismatch=%ld lines_k1=%ld lines_k1g=%ld pages_per_tile_k1=%.1f/%d pages_per_tile_k1g=%.1f/%d\n",
                       N, K, keep, G, pf, mis, l1, lg, p1, m1, pgm, pgx);
            }
            memset(yg, 0xA5, 4 * (size_t) N); k1g(wg, nb, x, &L, yg, 0, nt, nt, G, 0, 1);
            long mb_ = 0; for (int i = 0; i < N; i++) mb_ += memcmp(&yk[i], &yg[i], 4) != 0;
            bad_cells++; bad_caught += mb_ > 0;
            printf("k1g shape=%dx%d keep=%.2f G=%d control=bad_address rows_mismatch=%ld caught=%d\n", N, K, keep, G, mb_, mb_ > 0);
        }
        free(w); free(x); free(wk); free(wg); free(yk); free(yg); free(L.mask); free(L.kc); free(L.nk); free(L.sx); free(L.xq); free(L.jq); free(L.nq);
    }
    printf("k1g summary cells=%ld failed=%ld bad_controls=%ld caught=%ld verdict=%s\n", cells, fails, bad_cells, bad_caught, !fails && bad_caught == bad_cells ? "PASS" : "FAIL");
    return fails || bad_caught != bad_cells;
}
