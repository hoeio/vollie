// memo-19 T3 (N8, Ebony E-T49), Tom: the hindsight draft. For each width-2 pass whose guess g was wrong, the rejected second
// position still produced the model's own next token d for the context [..., t_s, g]. This tool computes d on the host.
// It replays a c3_head_dump greedy dump exactly as the dump decoded it (prompt minus its last token in one batch, then one
// token per decode, seq 0), checks that every replayed row's argmax equals the dump's token, and for each requested
// (prompt, step s, guess g) copies seq 0 up to t_s into seq 1 and decodes g at the next position: d = argmax there
// (lowest id on ties, as the dump tool).
// Input:  <dump>.ptok, <dump>.rows (from tools/c3_head_dump.cpp, n_par 1), <guesses> = int32 triples {prompt, step, g},
//         rows of one prompt in step order. Output: <out> = int32 d per triple, same order.
// Build:  c++ -std=c++17 -O2 -I<tree>/include -I<tree>/ggml/include tom_t3_hind.cpp -L<lib> -lllama -lggml-base -Wl,-rpath,<lib>
// Forced text (the phone's official-run tokens): T3_FORCED=<int32 file> replaces prompt 0's dump tokens by these; with
//         T3_WRITE=<prefix> the replay writes <prefix>.rows / .h16 / .ptok in the dump's format (token = the forced token,
//         h = the host's hidden state on that text), so the head can be scored on the text the claim run produced.
//         guesses "-" = none (replay every forced token).
// Usage:  [C3_HEAD_NGL=99] tom_t3_hind <model.gguf> <dump prefix> <guesses> <out> [n_threads=8]   (run on the dump's backend)
#include "llama.h"
#include "ggml.h"
#include <string>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

static std::vector<int32_t> slurp(const char * p) {
    std::vector<int32_t> v; FILE * f = fopen(p, "rb"); if (!f) { fprintf(stderr, "open %s\n", p); exit(1); }
    int32_t x; while (fread(&x, 4, 1, f) == 1) v.push_back(x); fclose(f); return v;
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s model dump guesses out [n_threads]\n", argv[0]); return 1; }
    const int n_thr = argc > 5 ? atoi(argv[5]) : 8;
    const std::string pre = argv[2];
    std::map<int, std::vector<int32_t>> ptok;                      // prompt -> prompt tokens
    { auto v = slurp((pre + ".ptok").c_str()); for (size_t i = 0; i < v.size();) { int p = v[i], n = v[i + 1]; ptok[p].assign(v.begin() + i + 2, v.begin() + i + 2 + n); i += 2 + n; } }
    std::map<int, std::map<int, int32_t>> tokat;                   // prompt -> step -> greedy token
    { auto v = slurp((pre + ".rows").c_str()); for (size_t i = 0; i + 3 < v.size(); i += 4) tokat[v[i]][v[i + 1]] = v[i + 2]; }
    if (getenv("T3_FORCED")) { auto v = slurp(getenv("T3_FORCED")); tokat.clear(); for (size_t i = 0; i < v.size(); i++) tokat[0][(int) i] = v[i]; }
    std::vector<int32_t> g; if (std::string(argv[3]) != "-") g = slurp(argv[3]);
    if (g.empty()) for (auto & [p, tk] : tokat) { g.push_back(p); g.push_back((int) tk.size() - 2); g.push_back(0); }   // dummy: replay to the end
    const bool dummy = std::string(argv[3]) == "-";
    FILE * wr = nullptr, * wh = nullptr;
    if (getenv("T3_WRITE")) {
        const std::string w = getenv("T3_WRITE");
        wr = fopen((w + ".rows").c_str(), "wb"); wh = fopen((w + ".h16").c_str(), "wb");
        FILE * f = fopen((w + ".ptok").c_str(), "wb");
        for (auto & [p, pt] : ptok) if (tokat.count(p)) { int32_t hdr[2] = {p, (int32_t) pt.size()}; fwrite(hdr, 4, 2, f); fwrite(pt.data(), 4, pt.size(), f); }
        fclose(f);
    }
    std::map<int, std::vector<std::pair<int, int>>> want;          // prompt -> (step, guess) in step order; index into g
    std::map<std::pair<int, int>, size_t> idx;
    for (size_t i = 0; i + 2 < g.size(); i += 3) { want[g[i]].push_back({g[i + 1], g[i + 2]}); idx[{g[i], g[i + 1]}] = i / 3; }
    std::vector<int32_t> out(g.size() / 3, -1);

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = getenv("C3_HEAD_NGL") ? atoi(getenv("C3_HEAD_NGL")) : 0;   // 0: CPU; 99: Metal (match the dump's backend)
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = cp.n_ubatch = 1024; cp.n_seq_max = 2; cp.kv_unified = true;
    cp.n_threads = cp.n_threads_batch = n_thr; cp.no_perf = true;
    cp.embeddings = true; cp.pooling_type = LLAMA_POOLING_TYPE_NONE;   // as the dump tool's context
    llama_context * ctx = llama_init_from_model(model, cp);
    llama_memory_t mem = llama_get_memory(ctx);
    llama_batch b = llama_batch_init(1024, 0, 1);
    auto argmax = [&](int i) { const float * lg = llama_get_logits_ith(ctx, i); int best = 0; for (int v = 1; v < n_vocab; v++) if (lg[v] > lg[best]) best = v; return best; };
    auto one = [&](llama_token t, int pos, int seq) {
        b.n_tokens = 1; b.token[0] = t; b.pos[0] = pos; b.n_seq_id[0] = 1; b.seq_id[0][0] = seq; b.logits[0] = 1;
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); exit(1); }
        return argmax(0);
    };
    long n_rows = 0, n_ok = 0, n_d = 0;
    for (auto & [p, ws] : want) {
        const auto & pt = ptok.at(p); const int nt = (int) pt.size(); const auto & tk = tokat.at(p);
        llama_memory_clear(mem, true);
        b.n_tokens = nt - 1;
        for (int i = 0; i < nt - 1; i++) { b.token[i] = pt[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 0; }
        if (nt > 1 && llama_decode(ctx, b)) { fprintf(stderr, "prompt decode failed\n"); return 1; }
        size_t wi = 0; const int last = ws.back().first;
        for (int s = 0; s <= last + 1 && tk.count(s); s++) {        // row s: input at pos nt-1+s, output t_s
            const llama_token in = s == 0 ? pt[nt - 1] : tk.at(s - 1);
            const int t = one(in, nt - 1 + s, 0);
            n_rows++; n_ok += t == tk.at(s);
            if (wr) {
                int32_t rec[4] = {p, s, tk.at(s), nt - 1 + s}; fwrite(rec, 4, 4, wr);
                const int n_embd = llama_model_n_embd(model); std::vector<ggml_fp16_t> h(n_embd);
                ggml_fp32_to_fp16_row(llama_get_embeddings_ith(ctx, 0), h.data(), n_embd); fwrite(h.data(), 2, n_embd, wh);
            }
            // guess made at row s - 1 (for t_s): the pass fed t_{s-1} at nt-1+s and g at nt+s
            while (wi < ws.size() && ws[wi].first == s - 1) {
                if (dummy) { wi++; continue; }
                llama_memory_seq_cp(mem, 0, 1, 0, nt + s);           // positions [0, nt+s): prompt and t_0..t_{s-1}
                out[idx.at({p, ws[wi].first})] = one(ws[wi].second, nt + s, 1);
                llama_memory_seq_rm(mem, 1, -1, -1);
                n_d++; wi++;
            }
        }
        if (wi != ws.size()) { fprintf(stderr, "prompt %d: %zu of %zu guesses not reached\n", p, ws.size() - wi, ws.size()); return 1; }
    }
    if (wr) { fclose(wr); fclose(wh); }
    if (!dummy) { FILE * f = fopen(argv[4], "wb"); fwrite(out.data(), 4, out.size(), f); fclose(f); }
    fprintf(stderr, "replayed rows %ld, argmax equal to the dump %ld (%.4f); hindsight tokens %ld\n", n_rows, n_ok, (double) n_ok / n_rows, n_d);
    llama_batch_free(b); llama_free(ctx); llama_model_free(model);
    return 0;
}
