// memo-17 (Tom): bit-level check of c3 0019 (VOLLIE_Q6_H1) and 0021 (VOLLIE_KV1) through the public ggml graph API.
// Random data, many shapes; each graph is computed with the switch off and on (the CPU module re-reads both at every
// graph start) and the outputs are compared with memcmp.
//   FLASH_ATTN_EXT: one query row, q8_0 K and V, head size 64/128/256, GQA 1/4/8, n_kv 1..512, mask with random
//   -INF holes (also all -INF but one), 1 to 4 threads (0021 takes the group walk only when groups >= threads).
//   MUL_MAT: Q6_K weight (rows x 4096 / 5120 / 11008) times one f32 column and times 7 columns (the Q8_K path, all rows).
// Build: cc -O2 -I<tree>/ggml/include tom_m17_bits.c -L<bin> -lggml -lggml-base -lggml-cpu -Wl,-rpath,<bin> -o bits
#include "ggml.h"
#include "ggml-cpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned long long rs = 88172645463325252ull;
static float frand(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (float) ((rs >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; }

static int run(struct ggml_context * ctx, struct ggml_tensor * out, const char * env, int nt, void * res_off) {
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    setenv(env, "0", 1);
    ggml_graph_compute_with_ctx(ctx, gf, nt);
    memcpy(res_off, out->data, ggml_nbytes(out));
    setenv(env, "1", 1);
    ggml_graph_compute_with_ctx(ctx, gf, nt);
    setenv(env, "0", 1);
    return memcmp(res_off, out->data, ggml_nbytes(out)) != 0;
}

static void fill_q(struct ggml_tensor * t, float amp) { // quantize random floats into t (any type)
    const int64_t n = ggml_nelements(t);
    float * f = malloc(n * sizeof(float));
    for (int64_t i = 0; i < n; i++) f[i] = amp * frand();
    if (t->type == GGML_TYPE_F32) memcpy(t->data, f, n * sizeof(float));
    else ggml_quantize_chunk(t->type, f, t->data, 0, n / t->ne[0], t->ne[0], NULL);
    free(f);
}

int main(void) {
    int bad = 0, cases = 0;
    static char res[1 << 22];
    // flash attention
    const int dks[] = { 64, 128, 256 }, gqas[] = { 1, 4, 8 }, nkvs[] = { 1, 31, 160, 256, 464, 512 };
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) for (int c = 0; c < 6; c++) for (int nt = 1; nt <= 4; nt++) for (int mk = 0; mk < 3; mk++) {
        const int D = dks[a], G = gqas[b], nkv = nkvs[c], nkvh = 4, nh = nkvh * G;
        struct ggml_init_params ip = { 64u << 20, NULL, false };
        struct ggml_context * ctx = ggml_init(ip);
        struct ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, nh);
        struct ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, nkv, nkvh);
        struct ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, nkv, nkvh);
        struct ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nkv, 1);
        fill_q(q, 3.0f); fill_q(k, 2.0f); fill_q(v, 1.0f);
        ggml_fp16_t * mp = m->data;
        for (int i = 0; i < nkv; i++) {
            const int hole = mk == 1 ? frand() < -0.4f : mk == 2 ? i != nkv / 2 : 0;
            mp[i] = ggml_fp32_to_fp16(hole ? -INFINITY : 0.0f);
        }
        struct ggml_tensor * o = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / sqrtf((float) D), 0.0f, 0.0f);
        const int d = run(ctx, o, "VOLLIE_KV1", nt, res);
        bad += d; cases++;
        if (d) printf("FA DIFF D=%d G=%d nkv=%d nt=%d mask=%d\n", D, G, nkv, nt, mk);
        ggml_free(ctx);
    }
    printf("flash attention: %d cases, %d differ\n", cases, bad);
    // Q6_K mat-vec and mat-mat
    int bad2 = 0, cases2 = 0;
    const int ks[] = { 4096, 5120, 11008 }, ncols[] = { 1, 7 };
    for (int a = 0; a < 3; a++) for (int b = 0; b < 2; b++) for (int nt = 1; nt <= 4; nt += 3) {
        struct ggml_init_params ip = { 256u << 20, NULL, false };
        struct ggml_context * ctx = ggml_init(ip);
        struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, ks[a], 1000);
        struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ks[a], ncols[b]);
        fill_q(w, 0.05f); fill_q(x, 4.0f);
        struct ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        const int d = run(ctx, y, "VOLLIE_Q6_H1", nt, res);
        bad2 += d; cases2++;
        if (d) printf("Q6K DIFF k=%d cols=%d nt=%d\n", ks[a], ncols[b], nt);
        ggml_free(ctx);
    }
    printf("q6_K mul_mat: %d cases, %d differ\n", cases2, bad2);
    return bad + bad2 != 0;
}
