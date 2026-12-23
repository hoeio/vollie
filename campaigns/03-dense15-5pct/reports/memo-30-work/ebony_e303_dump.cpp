// memo-30 E30-3 (Ebony): final hidden states of llama-perplexity's chunks, with libllama. NOT RUN on a model by me (compiled only).
// The text is tokenised and cut exactly as tools/perplexity does (whole file with the vocabulary's specials, chunks of 512,
// the first token of a chunk replaced by BOS when the file's add_bos flag is set). Each chunk is one decode of 512 tokens.
// Written for positions 255 .. 510 of every chunk (256 rows; 256 .. 510 are llama-perplexity's scored positions, 255 is kept
// so that the first scored position has a previous step):
//   <out>.h16   fp16[n_embd] per row: the state the output head reads (post output-norm)
//   <out>.tok   int32[512] per chunk: the tokens as decoded
//   <out>.nll   float32[255] per chunk: -log p(next token) from the runtime's own logits at positions 256 .. 510
//   <out>.meta  text: n_chunk n_ctx n_embd n_vocab add_bos first
// E303_REPACK=1 keeps weight repacking on (llama-perplexity without -nr).
// usage: ebony_e303_dump <model.gguf> <text> <out> <n_chunks> [n_ubatch=512] [n_threads=8] [max_chars=0 (all)]
#include "llama.h"
#include "ggml.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s <model.gguf> <text> <out> <n_chunks> [n_ubatch=512] [n_threads=8] [max_chars=0]\n", argv[0]); return 2; }
    const int n_chunk = atoi(argv[4]), n_ub = argc > 5 ? atoi(argv[5]) : 512, n_thr = argc > 6 ? atoi(argv[6]) : 8;
    const long max_chars = argc > 7 ? atol(argv[7]) : 0;
    const int n_ctx = 512, first = n_ctx / 2, keep = first - 1;
    std::ifstream f(argv[2], std::ios::binary); if (!f) { fprintf(stderr, "no text\n"); return 1; }
    std::stringstream ss; ss << f.rdbuf(); std::string text = ss.str();
    if (max_chars > 0 && (long) text.size() > max_chars) text.resize(max_chars);

    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    mp.use_extra_bufts = getenv("E303_REPACK") != nullptr;   // default: plain rows, as llama-perplexity -nr (the phone's path)
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd = llama_model_n_embd(model), n_vocab = llama_vocab_n_tokens(vocab);
    const bool add_bos = llama_vocab_get_add_bos(vocab);

    std::vector<llama_token> tok(text.size() + 16);
    int nt = llama_tokenize(vocab, text.c_str(), (int) text.size(), tok.data(), (int) tok.size(), true, false);
    if (nt < 0) { tok.resize(-nt); nt = llama_tokenize(vocab, text.c_str(), (int) text.size(), tok.data(), (int) tok.size(), true, false); }
    if (nt < n_chunk * n_ctx) { fprintf(stderr, "text has %d tokens, %d chunks need %d\n", nt, n_chunk, n_chunk * n_ctx); return 1; }

    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_ctx; cp.n_ubatch = n_ub; cp.n_threads = cp.n_threads_batch = n_thr;
    cp.no_perf = true; cp.pooling_type = LLAMA_POOLING_TYPE_NONE; cp.embeddings = true;   // logits and states, as tools/c3_head_dump.cpp
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }

    const std::string out = argv[3];
    FILE * fh = fopen((out + ".h16").c_str(), "wb"), * ft = fopen((out + ".tok").c_str(), "wb"), * fn = fopen((out + ".nll").c_str(), "wb");
    if (!fh || !ft || !fn) { fprintf(stderr, "cannot write %s.*\n", out.c_str()); return 1; }
    llama_batch b = llama_batch_init(n_ctx, 0, 1);
    std::vector<ggml_fp16_t> h16(n_embd);
    double total = 0; long count = 0;
    for (int c = 0; c < n_chunk; c++) {
        std::vector<llama_token> t(tok.begin() + (size_t) c * n_ctx, tok.begin() + (size_t) (c + 1) * n_ctx);
        if (add_bos) t[0] = llama_vocab_bos(vocab);
        llama_memory_clear(llama_get_memory(ctx), true);
        b.n_tokens = n_ctx;
        for (int i = 0; i < n_ctx; i++) { b.token[i] = t[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i >= keep; }
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed at chunk %d\n", c); return 1; }
        fwrite(t.data(), sizeof(llama_token), n_ctx, ft);
        for (int i = keep; i < n_ctx - 1; i++) {
            ggml_fp32_to_fp16_row(llama_get_embeddings_ith(ctx, i), h16.data(), n_embd);
            fwrite(h16.data(), sizeof(ggml_fp16_t), n_embd, fh);
            if (i < first) continue;
            const float * lg = llama_get_logits_ith(ctx, i);
            float mx = lg[0]; for (int k = 1; k < n_vocab; k++) mx = lg[k] > mx ? lg[k] : mx;
            double s = 0; for (int k = 0; k < n_vocab; k++) s += exp((double) lg[k] - mx);
            // the target is the ORIGINAL next token (tools/perplexity restores the token it replaced by BOS)
            const float v = (float) (mx + log(s) - lg[tok[(size_t) c * n_ctx + i + 1]]);
            fwrite(&v, sizeof(float), 1, fn); total += v; count++;
        }
        fprintf(stderr, "[%d]%.4f\n", c + 1, exp(total / count));
    }
    fclose(fh); fclose(ft); fclose(fn);
    FILE * fm = fopen((out + ".meta").c_str(), "w");
    fprintf(fm, "%d %d %d %d %d %d\n", n_chunk, n_ctx, n_embd, n_vocab, add_bos ? 1 : 0, first);
    fclose(fm);
    printf("%s: %d chunks, running PPL %.4f\n", out.c_str(), n_chunk, exp(total / count));
    llama_batch_free(b); llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
