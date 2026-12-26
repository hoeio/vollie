// memo-34 (Bonnie): overlap of the column rule's masks on consecutive positions. Host only; reads the served file and the E31-3 tables.
// usage: overlap34 model.gguf table.c3col tokens.txt      tokens.txt: one sequence per line: n_prompt id id id ...
// A column of a tensor is kept at a position if |x| >= t and its Q8_0 value is not 0 (as patch 0032's strip kernel). Set VOLLIE_C3_COL (and _ROWS) to run under the rule.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
struct Acc { double keep = 0, uni = 0, ind = 0, n = 0, bytes = 0; };
static std::map<std::string, float> thr; static std::map<std::string, Acc> acc; static int n_prompt = 0;
static double ctl_uni = 0, ctl_n = 0;                                   // control: a position paired with itself must give union = keep
static bool cb(ggml_tensor * t, bool ask, void *) {
    if (t->op != GGML_OP_MUL_MAT) return false;
    auto it = thr.find(t->src[0]->name); if (it == thr.end()) return false;
    if (ask) return true;
    const ggml_tensor * x = t->src[1]; const int K = x->ne[0], N = ggml_nrows(x); GGML_ASSERT(x->type == GGML_TYPE_F32);
    Acc & a = acc[it->first]; a.bytes = ggml_nbytes(t->src[0]);
    std::vector<uint8_t> prev, cur(K); double kp = 0;
    for (int r = 0; r < N; r++) {
        const float * v = (const float *) ((const char *) x->data + r * x->nb[1]); int k = 0, u = 0;
        for (int b = 0; b < K; b += 32) {
            float m = 0; for (int j = 0; j < 32; j++) if (fabsf(v[b+j]) >= it->second) m = fmaxf(m, fabsf(v[b+j]));
            for (int j = 0; j < 32; j++) { cur[b+j] = fabsf(v[b+j]) >= it->second && m > 0 && roundf(v[b+j] * 127.0f / m) != 0; k += cur[b+j]; }
        }
        if (r > n_prompt && !prev.empty()) {                            // both positions are reply tokens
            for (int j = 0; j < K; j++) u += cur[j] | prev[j];
            double q = (double) k / K; a.keep += (q + kp) / 2; a.uni += (double) u / K; a.ind += q + kp - q * kp; a.n++;
        }
        kp = (double) k / K; prev = cur;
        int s = 0; for (int j = 0; j < K; j++) s += cur[j] | prev[j]; ctl_uni += s - k; ctl_n++;
    }
    return true;
}
int main(int c, char ** v) {
    if (c < 4) return 1;
    { std::ifstream f(v[2]); std::string l; while (std::getline(f, l)) { char n[256]; unsigned h; if (sscanf(l.c_str(), "w %255s %x", n, &h) == 2) { float x; memcpy(&x, &h, 4); thr[n] = x; } } }
    llama_log_set([](ggml_log_level l, const char * s, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(s, stderr); }, nullptr);
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.use_extra_bufts = false;
    llama_model * m = llama_model_load_from_file(v[1], mp); if (!m) return 2;
    auto cp = llama_context_default_params(); cp.n_ctx = cp.n_batch = cp.n_ubatch = 1024; cp.n_threads = cp.n_threads_batch = 4; cp.cb_eval = cb;
    llama_context * x = llama_init_from_model(m, cp); if (!x) return 3;
    std::ifstream f(v[3]); std::string l; int seqs = 0;
    while (std::getline(f, l)) {
        std::istringstream s(l); s >> n_prompt; std::vector<llama_token> t; int id; while (s >> id && t.size() < 1000) t.push_back(id);
        llama_memory_clear(llama_get_memory(x), true); if (llama_decode(x, llama_batch_get_one(t.data(), t.size()))) return 4; seqs++;
    }
    if (acc.size() != thr.size() || ctl_uni != 0) { printf("BAD: tensors %zu of %zu, control %g\n", acc.size(), thr.size(), ctl_uni); return 5; }
    std::map<std::string, Acc> g;
    for (auto & [n, a] : acc) for (std::string k : { n.substr(n.find('.', 4) + 1), std::string("ALL ruled") }) {
        if (!a.n) continue;                                             // the last layer FFN runs on the output row only
        Acc & q = g[k]; q.keep += a.bytes * a.keep / a.n; q.uni += a.bytes * a.uni / a.n; q.ind += a.bytes * a.ind / a.n; q.bytes += a.bytes; q.n = a.n; }
    printf("sequences %d, pairs %d, tensors %zu\n", seqs, (int) acc.begin()->second.n, acc.size());
    for (auto & [k, q] : g) printf("  %-20s GB %.3f  keep %.4f  union %.4f  if independent %.4f  union/keep %.3f\n", k.c_str(), q.bytes / 1e9, q.keep / q.bytes, q.uni / q.bytes, q.ind / q.bytes, q.uni / q.keep);
}
