// host only: K1 (tile first), K1g (grouped lines, tile first = R87's cell), K1s (grouped lines, BLOCK first), K1r (grouped, column-run order, int16 accumulators in L1)
#include <arm_neon.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <algorithm>
#include <functional>
using clk = std::chrono::steady_clock;
enum { TR = 128, KB = 36 * 64 };
struct bq8 { __fp16 d; int8_t qs[32]; };
static inline float h2f(__fp16 h) { return h; }
struct L { std::vector<uint8_t> kc; std::vector<int> nk, sx; };
static L lists(const bq8 * q, int nb) { L l; l.kc.resize(nb * 32); l.nk.resize(nb); l.sx.resize(nb); for (int b = 0; b < nb; b++) { int n = 0, s = 0; for (int j = 0; j < 32; j++) if (q[b].qs[j]) { l.kc[b*32 + n++] = j; s += q[b].qs[j]; } l.nk[b] = n; l.sx[b] = s; } return l; }
#define COL(c, xv, xh, a) for (int l_ = 0; l_ < 4; l_++) { const uint8x16_t v = vld1q_u8((c) + 16*l_); const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(v, m4)), hi = vreinterpretq_s8_u8(vshrq_n_u8(v, 4)); \
    a[4*l_] = vmlal_s8(a[4*l_], vget_low_s8(lo), xh); a[4*l_+1] = vmlal_high_s8(a[4*l_+1], lo, xv); a[4*l_+2] = vmlal_s8(a[4*l_+2], vget_low_s8(hi), xh); a[4*l_+3] = vmlal_high_s8(a[4*l_+3], hi, xv); }
#define FLT(a, af, d) for (int i = 0; i < 16; i++) { const int16x8_t v = vsubq_s16(a[i], corr); const float16x8_t dw = vld1q_f16((d) + 8*i); \
    vst1q_f32(af + 8*i, vfmaq_f32(vld1q_f32(af + 8*i), vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), vmulq_f32(vdx, vcvt_f32_f16(vget_low_f16(dw))))); \
    vst1q_f32(af + 8*i + 4, vfmaq_f32(vld1q_f32(af + 8*i + 4), vcvtq_f32_s32(vmovl_high_s16(v)), vmulq_f32(vdx, vcvt_high_f32_f16(dw)))); }
// G = 1 is K1's own layout. order 0: tile first; 1: block first; 2: block first, four column runs at a time; pf: runs of the next block prefetched to L2
template<int ORDER, int PF> static void kern(const uint8_t * w, int nb, const bq8 * q, const L & l, float * y, int g0, int g1, int G) {
    const uint8x16_t m4 = vdupq_n_u8(15);
    for (int g = g0; g < g1; g++) {
        const uint8_t * gb = w + (size_t) g * G * nb * KB; float * ag = y + (size_t) g * G * TR; memset(ag, 0, (size_t) G * TR * 4);
        if (ORDER == 0) { for (int t = 0; t < G; t++) for (int b = 0; b < nb; b++) {
            const int n = l.nk[b]; if (!n) continue; const uint8_t * base = gb + (size_t) b * G * KB; const int16x8_t corr = vdupq_n_s16((int16_t)(8 * l.sx[b])); const float32x4_t vdx = vdupq_n_f32(h2f(q[b].d));
            int16x8_t a[16]; for (auto & v : a) v = vdupq_n_s16(0);
            for (int k = 0; k < n; k++) { const int j = l.kc[b*32 + k]; const int8x16_t xv = vdupq_n_s8(q[b].qs[j]); const int8x8_t xh = vget_low_s8(xv); const uint8_t * c = base + (size_t)(4*G + j*G + t) * 64; if (PF && t < G - 1) __builtin_prefetch(c + 64); COL(c, xv, xh, a) }
            float * af = ag + t * TR; FLT(a, af, (const __fp16 *)(base + t * 256)) } continue; }
        for (int b = 0; b < nb; b++) {
            const int n = l.nk[b]; if (!n) continue; const uint8_t * base = gb + (size_t) b * G * KB; const int16x8_t corr = vdupq_n_s16((int16_t)(8 * l.sx[b])); const float32x4_t vdx = vdupq_n_f32(h2f(q[b].d));
            if (PF && b + PF < nb) { const uint8_t * nx = base + (size_t) PF * G * KB; for (int i = 0; i < 4*G; i++) __builtin_prefetch(nx + 64*i, 0, 2); const int m = l.nk[b+PF]; for (int k = 0; k < m; k++) { const uint8_t * c = nx + (size_t)(4*G + l.kc[(b+PF)*32 + k]*G) * 64; for (int i = 0; i < G; i++) __builtin_prefetch(c + 64*i, 0, 2); } }
            if (ORDER == 1) for (int t = 0; t < G; t++) {
                int16x8_t a[16]; for (auto & v : a) v = vdupq_n_s16(0);
                for (int k = 0; k < n; k++) { const int j = l.kc[b*32 + k]; const int8x16_t xv = vdupq_n_s8(q[b].qs[j]); const int8x8_t xh = vget_low_s8(xv); const uint8_t * c = base + (size_t)(4*G + j*G + t) * 64; COL(c, xv, xh, a) }
                float * af = ag + t * TR; FLT(a, af, (const __fp16 *)(base + t * 256)) }
            else {
                int16_t acc[64 * TR] __attribute__((aligned(64))); memset(acc, 0, (size_t) G * TR * 2);
                for (int k = 0; k < n; k += 4) { const int m = std::min(4, n - k); const uint8_t * c[4]; int8x16_t xv[4]; for (int i = 0; i < m; i++) { const int j = l.kc[b*32 + k + i]; c[i] = base + (size_t)(4*G + j*G) * 64; xv[i] = vdupq_n_s8(q[b].qs[j]); }
                    for (int t = 0; t < G; t++) { int16_t * p = acc + t * TR; int16x8_t a[16]; for (int i = 0; i < 16; i++) a[i] = vld1q_s16(p + 8*i);
                        for (int i = 0; i < m; i++) { const int8x8_t xh = vget_low_s8(xv[i]); COL(c[i] + 64*t, xv[i], xh, a) }
                        for (int i = 0; i < 16; i++) vst1q_s16(p + 8*i, a[i]); } }
                for (int t = 0; t < G; t++) { int16x8_t a[16]; for (int i = 0; i < 16; i++) a[i] = vld1q_s16(acc + t * TR + 8*i); float * af = ag + t * TR; FLT(a, af, (const __fp16 *)(base + t * 256)) }
            }
        }
    }
}
static void relay(const uint8_t * a, int nt, int nb, int G, uint8_t * o) { for (int t = 0; t < nt; t++) for (int b = 0; b < nb; b++) { const uint8_t * p = a + ((size_t) t * nb + b) * KB; uint8_t * base = o + (size_t)(t / G * G) * nb * KB + (size_t) b * G * KB; const int tl = t % G; memcpy(base + tl * 256, p, 256); for (int j = 0; j < 32; j++) memcpy(base + (size_t)(4*G + j*G + tl) * 64, p + 256 + j * 64, 64); } }
static std::atomic<bool> hstop{false}; static std::atomic<long> hbytes{0};
int main(int ac, char ** av) {
    const int nhog = ac > 2 ? atoi(av[2]) : 0; std::vector<std::thread> hogs; std::vector<uint64_t> hbuf((size_t) 1 << 27, 3);   // 1 GiB read by the hogs
    for (int h = 0; h < nhog; h++) hogs.emplace_back([&, h] { size_t p = hbuf.size() / nhog * h; while (!hstop) { uint64x2_t a = vdupq_n_u64(0); for (int i = 0; i < 1 << 14; i++) { const uint64_t * q = hbuf.data() + p; a = veorq_u64(a, veorq_u64(veorq_u64(vld1q_u64(q), vld1q_u64(q+2)), veorq_u64(vld1q_u64(q+4), vld1q_u64(q+6)))); p += 8; if (p >= hbuf.size()) p = 0; } static volatile uint64_t snk; snk = vgetq_lane_u64(a, 0); hbytes += 64L << 14; } });
    const int nth = ac > 1 ? atoi(av[1]) : 4; uint64_t s = 88172645463325252ull; auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    for (int K : { 4096, 11008 }) {
        const int nb = K / 32; for (double keep : { 0.6 }) {
        std::vector<bq8> x(nb); for (auto & b : x) { b.d = 0.01f + 0.01f * (rnd() % 100) / 100; for (auto & v : b.qs) { v = (int8_t)((int)(rnd() % 254) - 127); if (!v) v = 1; if ((rnd() & 0xffff) >= keep * 65536) v = 0; } }
        const L l = lists(x.data(), nb);
        // identity on 64 tiles
        { const int nt = 64; std::vector<uint8_t> a((size_t) nt * nb * KB), o(a.size()); for (int t = 0; t < nt * nb; t++) { uint8_t * p = a.data() + (size_t) t * KB; for (int i = 0; i < 128; i++) ((__fp16 *) p)[i] = (__fp16)(((int)(rnd() % 2001) - 1000) * 1e-5f); for (int i = 256; i < KB; i += 8) { uint64_t r = rnd(); memcpy(p + i, &r, 8); } }
          std::vector<float> r(nt * TR), z(nt * TR); kern<0,0>(a.data(), nb, x.data(), l, r.data(), 0, nt, 1); int bad = 0;
          for (int G : { 8, 16, 32, 64 }) { relay(a.data(), nt, nb, G, o.data()); kern<0,0>(o.data(), nb, x.data(), l, z.data(), 0, nt/G, G); bad += memcmp(r.data(), z.data(), r.size()*4) != 0; kern<1,0>(o.data(), nb, x.data(), l, z.data(), 0, nt/G, G); bad += memcmp(r.data(), z.data(), r.size()*4) != 0; kern<1,1>(o.data(), nb, x.data(), l, z.data(), 0, nt/G, G); bad += memcmp(r.data(), z.data(), r.size()*4) != 0; kern<2,0>(o.data(), nb, x.data(), l, z.data(), 0, nt/G, G); bad += memcmp(r.data(), z.data(), r.size()*4) != 0; }
          printf("K=%d keep=%.1f identity_bad=%d of 16\n", K, keep, bad); }
        const size_t gt = (size_t) 64 * nb * KB; const int ng64 = (int)(1200000000ull / gt); std::vector<uint8_t> img((size_t) ng64 * gt); { uint64_t * p = (uint64_t *) img.data(); for (size_t i = 0; i < img.size() / 8; i++) p[i] = (s = s * 6364136223846793005ull + 1442695040888963407ull) & 0xffff1fffffff1fffull; }   // scales stay normal half floats
        long kept = 0; for (int n : l.nk) kept += n; const double tb = (double) ng64 * 64 * (kept + 4.0 * nb) * 64; std::vector<float> y((size_t) ng64 * 64 * TR);
        struct V { const char * n; int G; std::function<void(int,int)> f; }; std::vector<V> vs;
        #define ADD(name, O, P, GG) vs.push_back({ name, GG, [&](int a, int b) { kern<O,P>(img.data(), nb, x.data(), l, y.data(), a, b, GG); } });
        ADD("K1", 0, 0, 1) ADD("K1g tile-first (R87)", 0, 0, 8) ADD("K1g+pf (R87)", 0, 1, 8) ADD("K1s block-first", 1, 0, 8) ADD("K1s block-first", 1, 0, 16) ADD("K1s block-first", 1, 0, 32) ADD("K1s+pf1blk", 1, 1, 8) ADD("K1s+pf1blk", 1, 1, 16) ADD("K1s+pf1blk", 1, 1, 32) ADD("K1s+pf2blk", 1, 2, 8) ADD("K1s+pf2blk", 1, 2, 16) ADD("K1 own layout+pf4", 1, 4, 1) ADD("K1 own layout+pf8", 1, 8, 1) ADD("K1 own layout+pf16", 1, 16, 1) ADD("K1s+pf1blk", 1, 1, 4)
        std::vector<double> best(vs.size(), 1e9); std::vector<std::vector<double>> all(vs.size()), hg(vs.size());
        for (int rep = 0; rep < 9; rep++) for (size_t vi = 0; vi < vs.size(); vi++) { const auto & v = vs[vi]; const int ng = ng64 * 64 / v.G, ch = 64 / v.G; std::atomic<int> nx{0}; const long hb0 = hbytes; const auto t0 = clk::now(); std::vector<std::thread> th;
            for (int i = 0; i < nth; i++) th.emplace_back([&] { for (int a; (a = nx.fetch_add(ch)) < ng;) v.f(a, std::min(ng, a + ch)); }); for (auto & t : th) t.join(); { const double dt = std::chrono::duration<double>(clk::now() - t0).count(); all[vi].push_back(dt); hg[vi].push_back((hbytes - hb0) / dt / 1e9); } }
        for (size_t vi = 0; vi < vs.size(); vi++) { std::sort(all[vi].begin(), all[vi].end()); std::sort(hg[vi].begin(), hg[vi].end()); best[vi] = all[vi][all[vi].size() / 2]; }
        for (size_t vi = 0; vi < vs.size(); vi++) printf("host K=%d keep=%.1f th=%d hogs=%d(%.0f GB/s) %-22s G=%-2d touched GB/s %.1f  dense-eq %.1f  / K1 %.3f\n", K, keep, nth, nhog, hg[vi][hg[vi].size()/2], vs[vi].n, vs[vi].G, tb / best[vi] / 1e9, img.size() / best[vi] / 1e9, best[0] / best[vi]);
    } }
 hstop = true; for (auto & h : hogs) h.join(); }
