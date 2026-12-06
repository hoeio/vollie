// memo-17 T1 (Tom): print every node of one one-token decode graph (op, node name, src0 name and type), the app's
// state: choice A (no extra buffer types = --no-repack), flash attention on, q8_0 K and V, n_ctx 512.
// A prompt of <n_pos> tokens from <text> is decoded first (one batch), then one token; only that graph is printed.
// Build: tools/c3_head_build.sh <tree> <tree>/build-h/bin <out> tom_graph_names (copy this file next to it), or by hand.
//   tom_graph_names <model.gguf> <text> <n_pos>
#include "llama.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static bool g_on = false;

static bool cb(struct ggml_tensor * t, bool ask, void *) {
    if (ask && g_on) {
        const ggml_tensor * s0 = t->src[0];
        printf("%-16s %-28s %-28s %s\n", ggml_op_desc(t), t->name, s0 ? s0->name : "-", s0 ? ggml_type_name(s0->type) : "-");
    }
    return false; // names only, no data
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model text n_pos\n", argv[0]); return 1; }
    const int n_pos = atoi(argv[3]);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.use_extra_bufts = false; // choice A
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_threads = 4; cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_Q8_0;
    cp.cb_eval = cb;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    std::ifstream f(argv[2]); std::stringstream ss; ss << f.rdbuf(); std::string txt = ss.str().substr(0, 8 * n_pos + 64);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tok(txt.size() + 8);
    int n = llama_tokenize(vocab, txt.c_str(), (int) txt.size(), tok.data(), (int) tok.size(), true, false);
    if (n < n_pos + 1) { fprintf(stderr, "text too short\n"); return 1; }
    if (llama_decode(ctx, llama_batch_get_one(tok.data(), n_pos))) return 1;
    g_on = true;
    if (llama_decode(ctx, llama_batch_get_one(tok.data() + n_pos, 1))) return 1;
    llama_free(ctx); llama_model_free(model);
    return 0;
}
