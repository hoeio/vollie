// ET22 (memo-24 GR) host identity check of tom_et22_plane.cl on a served Q4_0 tensor (T32's harness, extended).
// Re-lays the served row blocks into two bit planes per column (top 2 bits, low 2 bits), picks the touched columns with the
// TEAL rule on |x| (the largest (1 - share2) of them at 4 bits, the rest at 2 bits), runs the kernel and compares every
// output bit for bit with a scalar reference in the kernel's order, computed from the served row blocks (4-bit columns:
// the served nibble and scale, as T32; 2-bit columns: the tensor's bucket-mean table). Host only; no timing.
// build: clang++ -O2 -std=c++17 -ffp-contract=off tom_et22.cpp -framework OpenCL -o et22
// usage: et22 <plane.cl> <tensor.bin> <K> <M> <touched> <share2> <rows 8|16> [seed] [extra build options]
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
static uint16_t f2h(float f) { _Float16 v = (_Float16) f; uint16_t h; memcpy(&h, &v, 2); return h; }
static float hround(float p) { return (float)(_Float16) p; }

int main(int argc, char ** argv) {
    if (argc < 8) { fprintf(stderr, "usage: et22 plane.cl tensor.bin K M touched share2 rows [seed] [opts]\n"); return 2; }
    const int K = atoi(argv[3]), M = atoi(argv[4]), R = atoi(argv[7]); const double touched = atof(argv[5]), share2 = atof(argv[6]);
    const int seed = argc > 8 ? atoi(argv[8]) : 1; const std::string extra = argc > 9 ? argv[9] : "";
    const int NB = K / 32, NP = M / R, H = R / 2;
    std::ifstream fb(argv[2], std::ios::binary); std::vector<uint8_t> raw((size_t) M * NB * 18);
    fb.read((char *) raw.data(), raw.size()); if ((size_t) fb.gcount() != raw.size()) { fprintf(stderr, "short tensor file\n"); return 1; }
    auto blk = [&](int r, int s) { return raw.data() + ((size_t) r * NB + s) * 18; };
    auto nib = [&](int r, int c) { const uint8_t * b = blk(r, c / 32) + 2; int e = c % 32; return e < 16 ? (b[e] & 15) : (b[e - 16] >> 4); };
    auto scl = [&](int r, int s) { uint16_t h; memcpy(&h, blk(r, s), 2); return h; };
    // the tensor's 2-bit table: bucket mean of the served codes, minus 8, rounded to fp16
    double sum[4] = {}, cnt[4] = {}; for (int r = 0; r < M; r++) for (int c = 0; c < K; c++) { int q = nib(r, c); sum[q >> 2] += q; cnt[q >> 2]++; }
    uint16_t tab[4]; uint64_t tabpk = 0; for (int t = 0; t < 4; t++) { tab[t] = f2h((float)(sum[t] / cnt[t] - 8.0)); tabpk |= (uint64_t) tab[t] << (16 * t); }
    // planes
    std::vector<uint32_t> T((size_t) K * NP), L((size_t) K * NP); std::vector<uint16_t> d((size_t) NB * M);
    for (int c = 0; c < K; c++) for (int p = 0; p < NP; p++) { uint32_t t = 0, l = 0;
        for (int r = 0; r < R; r++) { const uint32_t q = nib(R * p + r, c);
            if (r < H) { t |= (q >> 2) << (4 * r + 2); l |= (q & 3) << (4 * r); } else { t |= (q >> 2) << (4 * (r - H)); l |= (q & 3) << (4 * (r - H) + 2); } }
        T[(size_t) c * NP + p] = t; L[(size_t) c * NP + p] = l; }
    for (int s = 0; s < NB; s++) for (int r = 0; r < M; r++) d[(size_t) s * M + r] = scl(r, s);
    std::vector<uint16_t> T16(T.begin(), T.end()), L16(L.begin(), L.end());
    // input and lists
    std::mt19937 rng(seed); std::normal_distribution<float> nd; std::vector<float> x(K); for (auto & v : x) v = nd(rng);
    std::vector<float> ax(K); for (int i = 0; i < K; i++) ax[i] = std::fabs(x[i]);
    auto qthr = [&](double keep) { if (keep >= 1.0) return 0.0f; std::vector<float> t = ax; size_t k = (size_t) std::floor((1.0 - keep) * K); std::nth_element(t.begin(), t.begin() + k, t.end()); return t[k]; };
    const float t_touch = qthr(touched), t4 = qthr(touched * (1.0 - share2));
    std::vector<int> col4, col2, s4(NB + 1, 0), s2(NB + 1, 0); std::vector<float> x4, x2;
    for (int c = 0; c < K; c++) { if (ax[c] >= t4 && share2 < 1.0) { col4.push_back(c); x4.push_back(x[c]); s4[c / 32 + 1]++; }
                                  else if (ax[c] >= t_touch) { col2.push_back(c); x2.push_back(x[c]); s2[c / 32 + 1]++; } }
    for (int s = 0; s < NB; s++) { s4[s + 1] += s4[s]; s2[s + 1] += s2[s]; }
    const int n4 = (int) col4.size(), n2 = (int) col2.size();
    // scalar reference in the kernel's order (per strip: 4-bit columns, then 2-bit columns; partial sums by strip mod 4)
    std::vector<float> ref(M);
    for (int r = 0; r < M; r++) { float part[4] = { 0, 0, 0, 0 };
        for (int s = 0; s < NB; s++) { const float sc = h2f(scl(r, s));
            for (int i = s4[s]; i < s4[s + 1]; i++) part[s % 4] = std::fma(hround((float)(nib(r, col4[i]) - 8) * sc), x4[i], part[s % 4]);
            for (int i = s2[s]; i < s2[s + 1]; i++) part[s % 4] = std::fma(hround(h2f(tab[nib(r, col2[i]) >> 2]) * sc), x2[i], part[s % 4]); }
        float t = part[0]; t = t + part[1]; t = t + part[2]; t = t + part[3]; ref[r] = t; }
    // OpenCL
    std::ifstream f(argv[1]); std::stringstream ss; ss << f.rdbuf(); std::string src = ss.str(); const char * sp = src.c_str();
    cl_platform_id pl; cl_device_id dev; CK(clGetPlatformIDs(1, &pl, nullptr)); CK(clGetDeviceIDs(pl, CL_DEVICE_TYPE_ALL, 1, &dev, nullptr));
    char dn[256] = {}; clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof dn, dn, nullptr);
    cl_int e; cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e); CK(e);
    cl_command_queue cq = clCreateCommandQueue(ctx, dev, 0, &e); CK(e);
    cl_program prg = clCreateProgramWithSource(ctx, 1, &sp, nullptr, &e); CK(e);
    const std::string opts = "-DHOST_SHIM -cl-std=CL1.2 -DROWS=" + std::to_string(R) + " " + extra;
    if (clBuildProgram(prg, 1, &dev, opts.c_str(), nullptr, nullptr)) {
        size_t ln; clGetProgramBuildInfo(prg, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &ln); std::string lg(ln, 0);
        clGetProgramBuildInfo(prg, dev, CL_PROGRAM_BUILD_LOG, ln, &lg[0], nullptr); fprintf(stderr, "build failed:\n%s\n", lg.c_str()); return 1; }
    cl_kernel k = clCreateKernel(prg, "kernel_gemv_plane_q4_0_f32", &e); CK(e);
    auto buf = [&](size_t bytes, const void * p) { cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, (void *) p, &e); CK(e); return m; };
    const float one = 0;
    cl_mem bt = R == 8 ? buf(T16.size() * 2, T16.data()) : buf(T.size() * 4, T.data()), bl = R == 8 ? buf(L16.size() * 2, L16.data()) : buf(L.size() * 4, L.data());
    cl_mem bd = buf(d.size() * 2, d.data());
    cl_mem bx4 = buf(std::max(n4, 1) * 4, n4 ? (void *) x4.data() : (void *) &one), bc4 = buf(std::max(n4, 1) * 4, n4 ? (void *) col4.data() : (void *) &one), bs4 = buf(s4.size() * 4, s4.data());
    cl_mem bx2 = buf(std::max(n2, 1) * 4, n2 ? (void *) x2.data() : (void *) &one), bc2 = buf(std::max(n2, 1) * 4, n2 ? (void *) col2.data() : (void *) &one), bs2 = buf(s2.size() * 4, s2.data());
    cl_mem by = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, (size_t) M * 4, nullptr, &e); CK(e);
    int a = 0; for (cl_mem m : { bt, bl, bd, bx4, bc4, bs4, bx2, bc2, bs2 }) CK(clSetKernelArg(k, a++, sizeof(cl_mem), &m));
    const cl_ulong pk = tabpk; const float al = 0, be = 0; CK(clSetKernelArg(k, a++, 8, &pk)); CK(clSetKernelArg(k, a++, 4, &al)); CK(clSetKernelArg(k, a++, 4, &be));
    CK(clSetKernelArg(k, a++, sizeof(cl_mem), &by)); CK(clSetKernelArg(k, a++, 4, &K)); CK(clSetKernelArg(k, a++, 4, &M));
    const size_t gsz[2] = { (size_t)((NP + 63) / 64) * 64, 4 }, lsz[2] = { 64, 4 };
    CK(clEnqueueNDRangeKernel(cq, k, 2, nullptr, gsz, lsz, 0, nullptr, nullptr)); CK(clFinish(cq));
    std::vector<float> y(M); CK(clEnqueueReadBuffer(cq, by, CL_TRUE, 0, (size_t) M * 4, y.data(), 0, nullptr, nullptr));
    long nd_ = 0; for (int r = 0; r < M; r++) nd_ += memcmp(&y[r], &ref[r], 4) != 0;
    const double nibB = (double) n4 * M / 2 + (double) n2 * M / 4; int ne = 0; for (int s = 0; s < NB; s++) ne += (s4[s + 1] > s4[s]) || (s2[s + 1] > s2[s]);
    printf("et22 device=\"%s\" rows=%d K=%d M=%d touched=%.2f share2=%.2f n4=%d n2=%d table=[%.4f %.4f %.4f %.4f] opts=\"%s\" elements_differ=%ld bytes/dense=%.4f\n",
           dn, R, K, M, touched, share2, n4, n2, h2f(tab[0]), h2f(tab[1]), h2f(tab[2]), h2f(tab[3]), extra.c_str(), nd_, (nibB + (double) ne * M * 2) / ((double) M * NB * 18));
    return nd_ ? 3 : 0;
}
