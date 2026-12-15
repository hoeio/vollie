// ET22 (memo-24 GR): split-plane strip kernel for served Q4_0 weights, one activation column (decode). Probe only; not
// in any runtime. Compared with memo-23's tom_t32_strip.cl (same strip loop, same K split over 4 subgroups, same reduction).
// Layout (re-laid from the served row blocks; the same nibbles and scales, in two planes):
//   qt[c * NP + p], ql[c * NP + p]: plane words (ROWS 8: ushort, ROWS 16: uint) of input column c, output rows ROWS*p ..
//     qt holds the top 2 bits of each served nibble, ql the low 2 bits. Each plane is contiguous per column, so a
//     2-bit column reads qt only (half the nibble bytes).
//     Bit order inside a word (chosen so the merge is two masks per half): with H = ROWS / 2,
//       row r <  H: top bits at 4r+2..4r+3 of qt, low bits at 4r..4r+1 of ql
//       row r >= H: top bits at 4(r-H)..+1 of qt, low bits at 4(r-H)+2..+3 of ql
//     so (qt & 0xC..C) | (ql & 0x3..3) is T32's nibble word for rows 0..H-1 and ((qt & 0x3..3) << 2) | ((ql & 0xC..C) >> 2)
//     for rows H..ROWS-1.
//   d[s * M + row]: the served fp16 scale of (row, strip s), as T32.
// Two kept lists per strip: 4-bit columns (col4, xk4, soff4) and 2-bit columns (col2, xk2, soff2), each ascending.
// Per strip: the 4-bit columns, then the 2-bit columns. With no 2-bit column the order and every operation on a weight
// are T32's: w = (half)(q - 8) * scale, acc = fma((float) w, x, acc). A 2-bit weight is w = c[t] * scale (half product),
// c[t] = the tensor's bucket mean minus 8 for top bits t, from a 4-entry fp16 table packed in one ulong (tabpk).
// AFF (count only, fp16 path): the 2-bit weight as fma((half) t, scale * beta, scale * alpha), an affine table.
// PLANE 0 (count control, ROWS 16 only): T32's single-plane strip kernel widened to 16 rows (uint2 per column, one list).
// HOST_SHIM: OpenCL without cl_khr_fp16 (host identity check), as T32.
#pragma OPENCL FP_CONTRACT OFF
#ifdef NEGCTL   // negative control of the identity check only: fma replaced by a rounded multiply and add
#define fma(a, b, c) ((a) * (b) + (c))
#endif
#ifndef ROWS
#define ROWS 8
#endif
#ifndef PLANE
#define PLANE 1
#endif
#ifdef HOST_SHIM
#define SCALE_T ushort
#define SC_T float8
static inline float8 load_sc(global const ushort * d, uint i) { return vload_half8(0, (global const half *)(d + i)); }
static inline float hround(float p) { ushort h; vstore_half_rte(p, 0, (half *) &h); return vload_half(0, (half *) &h); }
#define W4(u, r, sc, j) hround((float)((int)(((u) >> (4 * (r))) & 15u) - 8) * (sc).s##j)
static inline float tabv(ulong pk, uint t) { ushort h = (ushort)(pk >> (16 * t)); return vload_half(0, (half *) &h); }
#define W2(T, sh, sc, j) hround(tabv(tabpk, ((T) >> (sh)) & 3u) * (sc).s##j)
#else
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SCALE_T half
#define SC_T half8
static inline half8 load_sc(global const half * d, uint i) { return vload8(0, d + i); }
#define W4(u, r, sc, j) (float)((half)((int)(((u) >> (4 * (r))) & 15u) - 8) * (sc).s##j)
#ifdef AFF
#define W2(T, sh, sc, j) (float) fma((half)(((T) >> (sh)) & 3u), sb##sc.s##j, sa##sc.s##j)
#else
#define W2(T, sh, sc, j) (float)(as_half((ushort)(tabpk >> (16 * ((((T) >> (sh)) & 3u))))) * (sc).s##j)
#endif
#endif

#define FMA8(acc, u, sc, x) \
    acc.s0 = fma(W4(u, 0, sc, 0), x, acc.s0); acc.s1 = fma(W4(u, 1, sc, 1), x, acc.s1); \
    acc.s2 = fma(W4(u, 2, sc, 2), x, acc.s2); acc.s3 = fma(W4(u, 3, sc, 3), x, acc.s3); \
    acc.s4 = fma(W4(u, 4, sc, 4), x, acc.s4); acc.s5 = fma(W4(u, 5, sc, 5), x, acc.s5); \
    acc.s6 = fma(W4(u, 6, sc, 6), x, acc.s6); acc.s7 = fma(W4(u, 7, sc, 7), x, acc.s7);
// 2-bit: rows 0..H-1 of the word at shift 4r+2, rows H.. at 4(r-H); for ROWS 8 (H 4) and ROWS 16 (H 8)
#define FMA2_LO4(acc, T, sc, x) \
    acc.s0 = fma(W2(T, 2, sc, 0), x, acc.s0); acc.s1 = fma(W2(T, 6, sc, 1), x, acc.s1); \
    acc.s2 = fma(W2(T, 10, sc, 2), x, acc.s2); acc.s3 = fma(W2(T, 14, sc, 3), x, acc.s3);
#define FMA2_HI4(acc, T, sc, x) \
    acc.s4 = fma(W2(T, 0, sc, 4), x, acc.s4); acc.s5 = fma(W2(T, 4, sc, 5), x, acc.s5); \
    acc.s6 = fma(W2(T, 8, sc, 6), x, acc.s6); acc.s7 = fma(W2(T, 12, sc, 7), x, acc.s7);
#define FMA2_8(acc, T, base, sc, x) \
    acc.s0 = fma(W2(T, base + 0, sc, 0), x, acc.s0); acc.s1 = fma(W2(T, base + 4, sc, 1), x, acc.s1); \
    acc.s2 = fma(W2(T, base + 8, sc, 2), x, acc.s2); acc.s3 = fma(W2(T, base + 12, sc, 3), x, acc.s3); \
    acc.s4 = fma(W2(T, base + 16, sc, 4), x, acc.s4); acc.s5 = fma(W2(T, base + 20, sc, 5), x, acc.s5); \
    acc.s6 = fma(W2(T, base + 24, sc, 6), x, acc.s6); acc.s7 = fma(W2(T, base + 28, sc, 7), x, acc.s7);

#if ROWS == 8
typedef ushort PW;
#else
typedef uint PW;
#endif

__kernel void kernel_gemv_plane_q4_0_f32(
#if PLANE
        global const PW      * qt,
        global const PW      * ql,
#else
        global const uint2   * q2,
#endif
        global const SCALE_T * d,
        global const float   * xk4, global const int * col4, global const int * soff4,
        global const float   * xk2, global const int * col2, global const int * soff2,
        ulong tabpk, float alpha, float beta,
        global float         * dst,
        int K, int M)
{
    const uint g  = get_local_id(1);
    const uint gid = get_global_id(0);
    const uint lid = get_local_id(0);
    const uint NP = (uint) M / ROWS;
    const uint p  = min(gid, NP - 1);
    float8 acc0 = (float8)(0.0f);
#if ROWS == 16
    float8 acc1 = (float8)(0.0f);
#endif
    for (uint s = g; s < (uint) K / 32; s += 4) {
        const int a4 = soff4[s], b4 = soff4[s + 1];
#if PLANE
        const int a2 = soff2[s], b2 = soff2[s + 1];
        if (a4 == b4 && a2 == b2) continue;
#else
        if (a4 == b4) continue;
#endif
        const SC_T sc0 = load_sc(d, s * (uint) M + ROWS * p);
#if ROWS == 16
        const SC_T sc1 = load_sc(d, s * (uint) M + ROWS * p + 8);
#endif
#if defined(AFF) && !defined(HOST_SHIM)
        const half8 sbsc0 = sc0 * (half) beta, sasc0 = sc0 * (half) alpha;
#if ROWS == 16
        const half8 sbsc1 = sc1 * (half) beta, sasc1 = sc1 * (half) alpha;
#endif
#endif
        for (int i = a4; i < b4; i++) {
            const uint c = (uint) col4[i];
            const float xv = xk4[i];
#if !PLANE
            const uint2 w = q2[c * NP + p];
            const uint u0 = w.x, u1 = w.y;
#elif ROWS == 8
            const uint T = qt[c * NP + p], L = ql[c * NP + p];
            const uint u0 = (T & 0xCCCCu) | (L & 0x3333u) | ((((T & 0x3333u) << 2) | ((L & 0xCCCCu) >> 2)) << 16);
#else
            const uint T = qt[c * NP + p], L = ql[c * NP + p];
            const uint u0 = (T & 0xCCCCCCCCu) | (L & 0x33333333u);
            const uint u1 = ((T & 0x33333333u) << 2) | ((L & 0xCCCCCCCCu) >> 2);
#endif
            FMA8(acc0, u0, sc0, xv)
#if ROWS == 16
            FMA8(acc1, u1, sc1, xv)
#endif
        }
#if PLANE
        for (int i = a2; i < b2; i++) {
            const uint c = (uint) col2[i];
            const float xv = xk2[i];
            const uint T = qt[c * NP + p];
#if ROWS == 8
            FMA2_LO4(acc0, T, sc0, xv)
            FMA2_HI4(acc0, T, sc0, xv)
#else
            FMA2_8(acc0, T, 2, sc0, xv)
            FMA2_8(acc1, T, 0, sc1, xv)
#endif
        }
#endif
    }
    __local float8 red[64 * 3 * (ROWS / 8)];
    if (g > 0) { red[(ROWS / 8) * (64 * (g - 1) + lid)] = acc0;
#if ROWS == 16
                 red[2 * (64 * (g - 1) + lid) + 1] = acc1;
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (g == 0) {
        acc0 += red[(ROWS / 8) * (64 * 0 + lid)];
        acc0 += red[(ROWS / 8) * (64 * 1 + lid)];
        acc0 += red[(ROWS / 8) * (64 * 2 + lid)];
#if ROWS == 16
        acc1 += red[2 * (64 * 0 + lid) + 1];
        acc1 += red[2 * (64 * 1 + lid) + 1];
        acc1 += red[2 * (64 * 2 + lid) + 1];
#endif
        if (gid < NP) {
            vstore8(acc0, (ROWS / 8) * gid, dst);
#if ROWS == 16
            vstore8(acc1, 2 * gid + 1, dst);
#endif
        }
    }
}
