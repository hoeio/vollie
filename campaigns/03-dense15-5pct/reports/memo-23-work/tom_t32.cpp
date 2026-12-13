// T32 (memo-23 B16) host identity check of tom_t32_strip.cl on a served Q4_0 tensor.
// Reads raw ggml block_q4_0 rows (dumped from the served GGUF), re-lays them into column strips, picks the kept columns
// with the TEAL rule (|x| >= the (1 - keep) quantile of |x|), runs the strip kernel, and compares every output element
// bit for bit with a scalar reference in the kernel's summation order. Host only; no timing is taken or meant.
// build: clang++ -O2 -std=c++17 -ffp-contract=off tom_t32.cpp -framework OpenCL -o t32
// usage: t32 <strip.cl> <tensor.bin> <K> <M> <keep> [seed]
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
static float hround(float p) { return (float)(_Float16) p; }   // arm64 fcvt: round to nearest even

int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage: t32 strip.cl tensor.bin K M keep [seed]\n"); return 2; }
    const int K = atoi(argv[3]), M = atoi(argv[4]); const double keep = atof(argv[5]); const int seed = argc > 6 ? atoi(argv[6]) : 1;
    const int NB = K / 32, NP = M / 8;
    std::ifstream fb(argv[2], std::ios::binary); std::vector<uint8_t> raw((size_t) M * NB * 18);
    fb.read((char *) raw.data(), raw.size()); if ((size_t) fb.gcount() != raw.size()) { fprintf(stderr, "short tensor file\n"); return 1; }
    auto blk = [&](int r, int s) { return raw.data() + ((size_t) r * NB + s) * 18; };
    auto nib = [&](int r, int c) { const uint8_t * b = blk(r, c / 32) + 2; int e = c % 32; return e < 16 ? (b[e] & 15) : (b[e - 16] >> 4); };
    auto scl = [&](int r, int s) { uint16_t h; memcpy(&h, blk(r, s), 2); return h; };
    // re-lay: column-major nibbles (8 rows per uint), scales per strip
    std::vector<uint32_t> q((size_t) K * NP); std::vector<uint16_t> d((size_t) NB * M);
    for (int c = 0; c < K; c++) for (int p = 0; p < NP; p++) { uint32_t u = 0; for (int r = 0; r < 8; r++) u |= (uint32_t) nib(8 * p + r, c) << (4 * r); q[(size_t) c * NP + p] = u; }
    for (int s = 0; s < NB; s++) for (int r = 0; r < M; r++) d[(size_t) s * M + r] = scl(r, s);
    // input and kept list (TEAL rule on |x|)
    std::mt19937 rng(seed); std::normal_distribution<float> nd; std::vector<float> x(K); for (auto & v : x) v = nd(rng);
    std::vector<float> ax(K); for (int i = 0; i < K; i++) ax[i] = std::fabs(x[i]);
    float thr = 0; if (keep < 1.0) { std::vector<float> t = ax; size_t k = (size_t) std::floor((1.0 - keep) * K); std::nth_element(t.begin(), t.begin() + k, t.end()); thr = t[k]; }
    std::vector<int> col, soff(NB + 1, 0); std::vector<float> xk;
    for (int c = 0; c < K; c++) if (ax[c] >= thr) { col.push_back(c); xk.push_back(x[c]); soff[c / 32 + 1]++; }
    for (int s = 0; s < NB; s++) soff[s + 1] += soff[s];
    int nonempty = 0; for (int s = 0; s < NB; s++) nonempty += soff[s + 1] > soff[s];
    const int n = (int) col.size();
    // scalar reference in the kernel's order, from the served row blocks (not from the re-laid copy)
    std::vector<float> ref(M); double maxrel = 0, rms = 0; std::vector<double> r64(M, 0.0);
    for (int r = 0; r < M; r++) {
        float part[4] = { 0, 0, 0, 0 };
        for (int s = 0; s < NB; s++) { const float sc = h2f(scl(r, s));
            for (int i = soff[s]; i < soff[s + 1]; i++) { const float w = hround((float)(nib(r, col[i]) - 8) * sc); part[s % 4] = std::fma(w, xk[i], part[s % 4]);
                r64[r] += (double)(nib(r, col[i]) - 8) * sc * xk[i]; } }
        float t = part[0]; t = t + part[1]; t = t + part[2]; t = t + part[3]; ref[r] = t; rms += r64[r] * r64[r];
    }
    rms = std::sqrt(rms / M); for (int r = 0; r < M; r++) maxrel = std::max(maxrel, std::fabs(ref[r] - r64[r]) / rms);
    // OpenCL
    std::ifstream f(argv[1]); std::stringstream ss; ss << f.rdbuf(); std::string src = ss.str(); const char * sp = src.c_str();
    cl_platform_id pl; cl_device_id dev; CK(clGetPlatformIDs(1, &pl, nullptr)); CK(clGetDeviceIDs(pl, CL_DEVICE_TYPE_ALL, 1, &dev, nullptr));
    char dn[256] = {}; clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof dn, dn, nullptr); char dv[256] = {}; clGetDeviceInfo(dev, CL_DEVICE_VERSION, sizeof dv, dv, nullptr);
    cl_int e; cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e); CK(e);
    cl_command_queue cq = clCreateCommandQueue(ctx, dev, 0, &e); CK(e);
    cl_program prg = clCreateProgramWithSource(ctx, 1, &sp, nullptr, &e); CK(e);
    if (clBuildProgram(prg, 1, &dev, "-DHOST_SHIM -cl-std=CL1.2", nullptr, nullptr)) {
        size_t ln; clGetProgramBuildInfo(prg, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &ln); std::string lg(ln, 0);
        clGetProgramBuildInfo(prg, dev, CL_PROGRAM_BUILD_LOG, ln, &lg[0], nullptr); fprintf(stderr, "build failed:\n%s\n", lg.c_str()); return 1; }
    cl_kernel k = clCreateKernel(prg, "kernel_gemv_strip_q4_0_f32", &e); CK(e);
    auto buf = [&](size_t bytes, const void * p) { cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, (void *) p, &e); CK(e); return m; };
    cl_mem bq = buf(q.size() * 4, q.data()), bd = buf(d.size() * 2, d.data()), bx = buf(std::max(n, 1) * 4, xk.data()), bc = buf(std::max(n, 1) * 4, col.data()), bs = buf(soff.size() * 4, soff.data());
    cl_mem by = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, (size_t) M * 4, nullptr, &e); CK(e);
    int a = 0; for (cl_mem m : { bq, bd, bx, bc, bs, by }) CK(clSetKernelArg(k, a++, sizeof(cl_mem), &m));
    CK(clSetKernelArg(k, a++, 4, &K)); CK(clSetKernelArg(k, a++, 4, &M));
    const size_t gsz[2] = { (size_t)((NP + 63) / 64) * 64, 4 }, lsz[2] = { 64, 4 };
    CK(clEnqueueNDRangeKernel(cq, k, 2, nullptr, gsz, lsz, 0, nullptr, nullptr)); CK(clFinish(cq));
    std::vector<float> y(M); CK(clEnqueueReadBuffer(cq, by, CL_TRUE, 0, (size_t) M * 4, y.data(), 0, nullptr, nullptr));
    long ndiff = 0; int first = -1; for (int r = 0; r < M; r++) if (memcmp(&y[r], &ref[r], 4)) { ndiff++; if (first < 0) first = r; }
    const double dense_b = (double) M * NB * 18, touch_b = (double) n * M / 2 + (double) nonempty * M * 2;
    printf("t32 device=\"%s\" (%s) K=%d M=%d keep_req=%.2f kept=%d (%.4f) nonempty_strips=%d/%d elements_differ=%ld%s ref_vs_f64_maxrel=%.2e bytes_touched/dense=%.4f\n",
           dn, dv, K, M, keep, n, (double) n / K, nonempty, NB, ndiff, first >= 0 ? (" first_row=" + std::to_string(first)).c_str() : "", maxrel, touch_b / dense_b);
    return ndiff ? 3 : 0;
}
