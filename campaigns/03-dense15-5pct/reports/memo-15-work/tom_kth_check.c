// self-check: radix-select k-th largest |x| equals the sorted reference (ties, zeros, -0, denormals, inf)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
static float kth_radix(const float * x, int64_t n, int64_t k, uint32_t * a) {
    static const int sh[3] = { 21, 10, 0 };
    static const uint32_t mk[3] = { 0x7ff, 0x7ff, 0x3ff };
    int64_t m = n;
    for (int64_t i = 0; i < n; i++) { uint32_t u; memcpy(&u, &x[i], 4); a[i] = u & 0x7fffffffu; }
    for (int p = 0; p < 3; p++) {
        uint32_t h[2048] = { 0 };
        for (int64_t i = 0; i < m; i++) h[(a[i] >> sh[p]) & mk[p]]++;
        int64_t b = mk[p];
        for (; b > 0 && h[b] < k; b--) k -= h[b];
        int64_t j = 0;
        for (int64_t i = 0; i < m; i++) if (((a[i] >> sh[p]) & mk[p]) == (uint32_t) b) a[j++] = a[i];
        m = j;
    }
    float r; memcpy(&r, &a[0], 4); return r;
}
static int cmpd(const void * p, const void * q) { float a = *(const float *) p, b = *(const float *) q; return (a < b) - (a > b); }
int main(void) {
    srand(1); int bad = 0;
    for (int t = 0; t < 20000; t++) {
        int n = 1 + rand() % (t < 19000 ? 300 : 11008);
        float * x = malloc(n * 4), * s = malloc(n * 4); uint32_t * a = malloc(n * 4);
        for (int i = 0; i < n; i++) {
            int c = rand() % 10;
            x[i] = c == 0 ? 0.0f : c == 1 ? -0.0f : c == 2 ? (float) (rand() % 5) : c == 3 ? 1e-40f * (rand() % 7) : c == 4 && t % 50 == 0 ? INFINITY
                 : ((float) rand() / RAND_MAX - 0.5f) * powf(2.0f, (float) (rand() % 40 - 20));
            s[i] = fabsf(x[i]);
        }
        qsort(s, n, 4, cmpd);
        int k = 1 + rand() % n;
        float r = kth_radix(x, n, k, a);
        if (memcmp(&r, &s[k - 1], 4)) { bad++; if (bad < 5) printf("bad n=%d k=%d %g %g\n", n, k, r, s[k - 1]); }
        free(x); free(s); free(a);
    }
    printf("kth self-check: %d mismatches in 20000\n", bad); return bad != 0;
}
