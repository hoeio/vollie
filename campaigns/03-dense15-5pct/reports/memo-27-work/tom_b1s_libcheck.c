// c3 0035 gate 1 (Tom): bit identity of the kernels AS COMPILED IN THE RUNTIME (libggml-cpu), against the runtime's own
// stock ggml_vec_dot_q4_0_q8_0, on the rows and modes of tools/c3_b1s_bench.c's check (included, its main renamed).
// Negative controls: the library's b1s with a table off by one (M + 1), and the bench's bad_o (float order).
// build: clang -O2 -march=armv8.2-a+dotprod+fp16 -I tools -o <bin> tom_b1s_libcheck.c -L <build>/bin -lggml-cpu -lggml-base -Wl,-rpath,<build>/bin
// usage: <bin> [rows=1000000]   exit 1 on any failure
#define main bench_main
#include "c3_b1s_bench.c"
#undef main

void ggml_vec_dot_q4_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vollie_q4_nosub_prep(int n, const void * vy, int32_t * c, float * dy);
void ggml_vec_dot_q4_0_q8_0_nosub(int n, float * s, const void * vx, const void * vy, const int32_t * c, const float * dy);
void ggml_vec_dot_q4_0_q8_0_b1s(int n, float * s, const void * vx, const void * vy, const int32_t * c, const float * dy);

int main(int argc, char ** argv) {
    const long rows = argc > 1 ? atol(argv[1]) : 1000000;
    static const int fixed[] = { 32, 64, 96, 128, 160, 192, 224, 4096, 11008, 14336, 14304, 14272, 4128 };
    const int NW = sizeof fixed / sizeof fixed[0];
    block_q4_0 * x = malloc(MAXNB * sizeof *x); block_q8_0 * y = malloc(MAXNB * sizeof *y);
    static int32_t c0[4*MAXNB], cm[4*MAXNB], c1[4*MAXNB]; static float dy[MAXNB];
    long mis_ns = 0, mis_b1 = 0, mis_bench = 0, ctl_m = 0, ctl_o = 0;
    for (long r = 0; r < rows; r++) {
        const int n = r < NW * 2000 ? fixed[r % NW] : QK * (1 + rnd() % (14336 / QK));
        const int nb = n / QK;
        const int xs = r % 6, nm = (r / 6) % 4, ys = (r / 24) % 6, am = (r / 144) % 6;
        fill_x(x, nb, xs, nm); fill_y(y, nb, ys, am);
        float st, ns, b1, bb, bm, bo;
        ggml_vec_dot_q4_0_q8_0(n, &st, 0, x, 0, y, 0, 1);
        dot_stock(n, &bb, x, y);                         // the bench's copy of stock agrees with the runtime's
        ggml_vollie_q4_nosub_prep(n, y, c0, dy);         // the runtime's prep, then 0035's per-lane + MAGIC
        ggml_vec_dot_q4_0_q8_0_nosub(n, &ns, x, y, c0, dy);
        for (int k = 0; k < 4 * nb; k++) { cm[k] = c0[k] + MAGIC; c1[k] = cm[k] + 1; }
        ggml_vec_dot_q4_0_q8_0_b1s(n, &b1, x, y, cm, dy);
        ggml_vec_dot_q4_0_q8_0_b1s(n, &bm, x, y, c1, dy);
        dot_bad_o(n, &bo, x, y, cm, dy);
        mis_ns += memcmp(&st, &ns, 4) != 0; mis_b1 += memcmp(&st, &b1, 4) != 0; mis_bench += memcmp(&st, &bb, 4) != 0;
        ctl_m += memcmp(&st, &bm, 4) != 0; ctl_o += memcmp(&st, &bo, 4) != 0;
        if (memcmp(&st, &b1, 4) && mis_b1 <= 5) printf("  b1s mismatch row %ld n %d: stock %a b1s %a\n", r, n, st, b1);
    }
    const int fail = mis_ns || mis_b1 || mis_bench || !ctl_m || !ctl_o;
    printf("rows %ld | runtime stock vs: runtime nosub %ld, runtime b1s %ld, bench stock %ld mismatches | "
           "controls (must be > 0): runtime b1s with table M+1 %ld, bench bad_o %ld\n%s\n",
           rows, mis_ns, mis_b1, mis_bench, ctl_m, ctl_o, fail ? "CHECK FAILED" : "CHECK PASSED");
    return fail;
}
