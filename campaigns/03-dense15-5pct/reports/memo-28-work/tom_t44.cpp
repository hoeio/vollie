// T44 (memo-28 lane B) host identity check of forms S2 and M on a served Q4_0 tensor. Derived from memo-23 tom_t32.cpp
// (same tensor dump, same x = N(0,1) from mt19937(seed), same TEAL keep rule). Host only; no timing is taken or meant.
//   S2 (tom_t44_s2.cl, weights in an image1d_buffer) against strip v2 (0029, extracted source, buffer weights): bit for bit.
//   M  (tom_t44_m.cl -DVOLLIE_M, x in full + keep mask) against the row kernel (tom_t44_m.cl, = upstream's tokens) on x with
//      the dropped columns set to 0: bit for bit.
//   Negative controls: S2 and M built with -DT44_BROKEN must differ.
//   Sanity (not gates): strip v2 and row(x0) against a float64 dot over the kept columns (layout check, 1e-4 of output RMS);
//   r83m against strip v2; row(x) against strip v2 at keep 1.0.
// build: clang++ -O2 -std=c++17 -ffp-contract=off tom_t44.cpp -framework OpenCL -o t44
// usage: t44 <strip2.cl> <s2.cl> <m.cl> <r83m.cl> <tensor.bin> <K> <M> <keep> <seed>
#define CL_SILENCE_DEPRECATION
#include <OpenCL/opencl.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <random>
#include <fstream>
#include <sstream>
#define CK(x) do { cl_int e_ = (x); if (e_) { fprintf(stderr, "%s:%d err %d\n", __FILE__, __LINE__, e_); exit(1); } } while (0)

static float h2f(uint16_t h) { _Float16 v; memcpy(&v, &h, 2); return (float) v; }
static std::string slurp(const char * p) { std::ifstream f(p); std::stringstream ss; ss << f.rdbuf(); return ss.str(); }

static cl_context ctx; static cl_device_id dev; static cl_command_queue cq;
static cl_kernel build(const char * file, const char * name, const std::string & opt) {
    std::string src = slurp(file); const char * sp = src.c_str(); cl_int e;
    cl_program prg = clCreateProgramWithSource(ctx, 1, &sp, nullptr, &e); CK(e);
    if (clBuildProgram(prg, 1, &dev, opt.c_str(), nullptr, nullptr)) {
        size_t ln; clGetProgramBuildInfo(prg, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &ln); std::string lg(ln, 0);
        clGetProgramBuildInfo(prg, dev, CL_PROGRAM_BUILD_LOG, ln, &lg[0], nullptr); fprintf(stderr, "build %s %s failed:\n%s\n", file, opt.c_str(), lg.c_str()); exit(1); }
    cl_kernel k = clCreateKernel(prg, name, &e); CK(e); return k;
}
static cl_mem buf(size_t bytes, const void * p) { cl_int e; cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, std::max<size_t>(bytes, 4), (void *) p, &e); CK(e); return m; }
static cl_mem img(cl_mem b, size_t texels, cl_channel_order o, cl_channel_type t) {
    cl_image_format f = { o, t }; cl_image_desc d = {}; d.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER; d.image_width = texels; d.buffer = b;
    cl_int e; cl_mem m = clCreateImage(ctx, CL_MEM_READ_ONLY, &f, &d, nullptr, &e); CK(e); return m;
}
static std::vector<float> run(cl_kernel k, const std::vector<std::pair<size_t, const void *>> & args, size_t g0, int M) {
    cl_int e; cl_mem dst = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, (size_t) M * 4, nullptr, &e); CK(e);
    std::vector<float> y(M, NAN); CK(clEnqueueWriteBuffer(cq, dst, CL_TRUE, 0, (size_t) M * 4, y.data(), 0, nullptr, nullptr));
    for (size_t i = 0; i < args.size(); i++) {
        if (args[i].second == nullptr) CK(clSetKernelArg(k, i, sizeof(cl_mem), &dst));
        else CK(clSetKernelArg(k, i, args[i].first, args[i].second));
    }
    const size_t gsz[2] = { (g0 + 63) / 64 * 64, 4 }, lsz[2] = { 64, 4 };
    CK(clEnqueueNDRangeKernel(cq, k, 2, nullptr, gsz, lsz, 0, nullptr, nullptr)); CK(clFinish(cq));
    CK(clEnqueueReadBuffer(cq, dst, CL_TRUE, 0, (size_t) M * 4, y.data(), 0, nullptr, nullptr)); clReleaseMemObject(dst);
    return y;
}
static long ndiff(const std::vector<float> & a, const std::vector<float> & b) { long n = 0; for (size_t i = 0; i < a.size(); i++) n += memcmp(&a[i], &b[i], 4) != 0; return n; }
static double relerr(const std::vector<float> & y, const std::vector<double> & r) {
    double rms = 0, mx = 0; for (double v : r) rms += v * v; rms = std::sqrt(rms / r.size());
    for (size_t i = 0; i < r.size(); i++) { const double e = std::fabs(y[i] - r[i]); if (!(e <= mx)) mx = std::isfinite(e) ? e : INFINITY; }
    return mx / rms;
}

int main(int argc, char ** argv) {
    if (argc < 10) { fprintf(stderr, "usage: t44 strip2.cl s2.cl m.cl r83m.cl tensor.bin K M keep seed\n"); return 2; }
    const int K = atoi(argv[6]), M = atoi(argv[7]); const double keep = atof(argv[8]); const int seed = atoi(argv[9]);
    const int NB = K / 32, NP = M / 8;
    std::ifstream fb(argv[5], std::ios::binary); std::vector<uint8_t> raw((size_t) M * NB * 18);
    fb.read((char *) raw.data(), raw.size()); if ((size_t) fb.gcount() != raw.size()) { fprintf(stderr, "short tensor file\n"); return 1; }
    auto blk = [&](int r, int s) { return raw.data() + ((size_t) r * NB + s) * 18; };
    auto nib = [&](int r, int c) { const uint8_t * b = blk(r, c / 32) + 2; int e = c % 32; return e < 16 ? (b[e] & 15) : (b[e - 16] >> 4); };
    auto scl = [&](int r, int s) { uint16_t h; memcpy(&h, blk(r, s), 2); return h; };
    // T32's strip layout
    std::vector<uint32_t> q((size_t) K * NP); std::vector<uint16_t> d((size_t) NB * M);
    for (int c = 0; c < K; c++) for (int p = 0; p < NP; p++) { uint32_t u = 0; for (int r = 0; r < 8; r++) u |= (uint32_t) nib(8 * p + r, c) << (4 * r); q[(size_t) c * NP + p] = u; }
    for (int s = 0; s < NB; s++) for (int r = 0; r < M; r++) d[(size_t) s * M + r] = scl(r, s);
    // upstream's noshuffle layout (kernel_convert_block_q4_0_noshuffle + 16-bit transpose; the probe's make_qm row branch)
    std::vector<uint16_t> hq((size_t) K / 4 * M), hd((size_t) NB * M);
    for (int i = 0; i < M; i++) for (int b = 0; b < NB; b++) {
        const uint8_t * qs = blk(i, b) + 2; uint8_t q8[16];
        for (int j = 0; j < 8; j++) { const uint8_t x0 = qs[2 * j], x1 = qs[2 * j + 1]; q8[j] = (uint8_t)((x0 & 0x0F) | ((x1 & 0x0F) << 4)); q8[j + 8] = (uint8_t)(((x0 & 0xF0) >> 4) | (x1 & 0xF0)); }
        hd[(size_t) b * M + i] = scl(i, b);
        for (int j = 0; j < 8; j++) hq[(size_t)(b * 8 + j) * M + i] = (uint16_t)(q8[2 * j] | q8[2 * j + 1] << 8);
    }
    // input, kept list (T32's rule), mask, x with dropped columns zeroed
    std::mt19937 rng(seed); std::normal_distribution<float> nd; std::vector<float> x(K); for (auto & v : x) v = nd(rng);
    std::vector<float> ax(K); for (int i = 0; i < K; i++) ax[i] = std::fabs(x[i]);
    float thr = 0; if (keep < 1.0) { std::vector<float> t = ax; size_t k = (size_t) std::floor((1.0 - keep) * K); std::nth_element(t.begin(), t.begin() + k, t.end()); thr = t[k]; }
    std::vector<int> col, soff(NB + 1, 0); std::vector<float> xk, x0(K, 0.0f); std::vector<uint32_t> km(NB, 0);
    for (int c = 0; c < K; c++) if (ax[c] >= thr) { col.push_back(c); xk.push_back(x[c]); soff[c / 32 + 1]++; x0[c] = x[c]; km[c / 32] |= 1u << (c % 32); }
    for (int s = 0; s < NB; s++) soff[s + 1] += soff[s];
    int nonempty = 0, maxn = 0, tex = 0; for (int s = 0; s < NB; s++) { nonempty += soff[s + 1] > soff[s]; maxn = std::max(maxn, soff[s + 1] - soff[s]); for (int t = 0; t < 8; t++) tex += (km[s] >> (4 * t) & 15u) != 0; }
    const int n = (int) col.size();
    std::vector<double> r64(M, 0.0);
    for (int r = 0; r < M; r++) for (int s = 0; s < NB; s++) { const double sc = h2f(scl(r, s)); for (int i = soff[s]; i < soff[s + 1]; i++) r64[r] += (double)(nib(r, col[i]) - 8) * sc * xk[i]; }
    // OpenCL
    cl_platform_id pl; CK(clGetPlatformIDs(1, &pl, nullptr)); CK(clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr));
    char dn[256] = {}, dv[256] = {}; clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof dn, dn, nullptr); clGetDeviceInfo(dev, CL_DEVICE_VERSION, sizeof dv, dv, nullptr);
    cl_int e; ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e); CK(e); cq = clCreateCommandQueue(ctx, dev, 0, &e); CK(e);
    const std::string opt = "-cl-std=CL1.2 -DHOST_SHIM -cl-mad-enable -DSIMDGROUP_WIDTH=64";
    cl_kernel kst = build(argv[1], "kernel_gemv_strip2_q4_0_f32", opt), k83 = build(argv[4], "kernel_gemv_strip_q4_0_f32", opt);
    cl_kernel ks2 = build(argv[2], "kernel_gemv_strip_s2_q4_0_f32", opt), ks2b = build(argv[2], "kernel_gemv_strip_s2_q4_0_f32", opt + " -DT44_BROKEN");
    cl_kernel krow = build(argv[3], "kernel_gemv_noshuffle_q4_0_f32", opt), km_ = build(argv[3], "kernel_gemv_colmask_q4_0_f32", opt + " -DVOLLIE_M");
    cl_kernel kmb = build(argv[3], "kernel_gemv_colmask_q4_0_f32", opt + " -DVOLLIE_M -DT44_BROKEN");
    cl_mem bq = buf(q.size() * 4, q.data()), bd = buf(d.size() * 2, d.data()), bx = buf(n * 4, xk.data()), bc = buf(n * 4, col.data()), bs = buf(soff.size() * 4, soff.data());
    cl_mem iq = img(bq, q.size(), CL_R, CL_UNSIGNED_INT32);
    cl_mem bhq = buf(hq.size() * 2, hq.data()), bhd = buf(hd.size() * 2, hd.data()), bxf = buf(K * 4, x.data()), bx0 = buf(K * 4, x0.data()), bkm = buf(NB * 4, km.data());
    cl_mem ihq = img(bhq, hq.size() / 2, CL_R, CL_UNSIGNED_INT32), ixf = img(bxf, K / 4, CL_RGBA, CL_FLOAT), ix0 = img(bx0, K / 4, CL_RGBA, CL_FLOAT);
    auto A = [](const cl_mem & m) { return std::make_pair(sizeof(cl_mem), (const void *) &m); };
    auto I = [](const int & v) { return std::make_pair(sizeof(int), (const void *) &v); };
    const std::pair<size_t, const void *> DST = { 0, nullptr };
    const cl_ulong z = 0; const int one = 1; const auto Z = std::make_pair(sizeof(cl_ulong), (const void *) &z);
    auto strip_args = [&](const cl_mem & qq) { return std::vector<std::pair<size_t, const void *>>{ A(qq), A(bd), A(bx), A(bc), A(bs), DST, I(K), I(M) }; };
    auto row_args = [&](const cl_mem & xi, bool mask) {
        std::vector<std::pair<size_t, const void *>> a = { A(ihq), A(bhd), A(xi), Z, DST, Z, I(K), I(M), I(one), I(K), I(one), I(M), I(one), I(one), I(one) };
        if (mask) a.push_back(A(bkm)); return a; };
    const auto yst = run(kst, strip_args(bq), NP, M), y83 = run(k83, strip_args(bq), NP, M);
    const auto ys2 = run(ks2, strip_args(iq), NP, M), ys2b = run(ks2b, strip_args(iq), NP, M);
    const auto yrow0 = run(krow, row_args(ix0, false), M / 2, M), yrowf = run(krow, row_args(ixf, false), M / 2, M);
    const auto ym = run(km_, row_args(ixf, true), M / 2, M), ymb = run(kmb, row_args(ixf, true), M / 2, M);
    const long d_s2 = ndiff(ys2, yst), d_s2b = ndiff(ys2b, yst), d_m = ndiff(ym, yrow0), d_mb = ndiff(ymb, yrow0);
    const double e_st = relerr(yst, r64), e_row = relerr(yrow0, r64);
    printf("t44 dev=\"%s\" (%s) K=%d M=%d keep=%.1f seed=%d kept=%d (%.4f) nonempty=%d/%d max_per_strip=%d texels_kept=%.4f | "
           "S2_vs_strip2=%ld S2broken=%ld M_vs_row_x0=%ld Mbroken=%ld | sanity: strip2_relerr=%.2e row_x0_relerr=%.2e r83m_vs_strip2=%ld row_x_vs_strip2=%ld\n",
           dn, dv, K, M, keep, seed, n, (double) n / K, nonempty, NB, maxn, (double) tex / (8.0 * NB), d_s2, d_s2b, d_m, d_mb, e_st, e_row, ndiff(y83, yst), ndiff(yrowf, yst));
    const bool ok = d_s2 == 0 && d_m == 0 && d_s2b > 0 && (keep >= 1.0 || d_mb > 0) && e_st < 1e-4 && e_row < 1e-4;   // at keep 1.0 bit 31 is kept anyway
    return ok ? 0 : 3;
}
