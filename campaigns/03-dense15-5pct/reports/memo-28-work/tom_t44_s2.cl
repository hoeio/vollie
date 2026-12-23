// T44 (memo-28 lane B, form S2): column-strip gemv for served Q4_0 weights, one activation column (decode), probe only.
// S2 = r83m (R83's strip kernel with mad, sha256 061d3661...) with three changes and nothing else:
//  (1) weights read through an image1d_buffer_t (CL_R, CL_UNSIGNED_INT32; texel c * (M/8) + p = T32's q[] word), not a buffer;
//  (2) per strip, lanes 0 .. n-1 of the sub-group load col[a + lane] and xk[a + lane] once (n <= 32 kept columns per strip)
//      and every column's index and input reach the wave by sub_group_broadcast, not by a per-lane load;
//      soff[s], soff[s + 1] come in one vload2;
//  (3) half wave: qcom_reqd_sub_group_size("half") (64 lanes on the Adreno 660), so the sub-group is one get_local_id(1) row.
// Layout, kept list, work split (sub-group g takes strips g, g+4, ...), half product, mad, column order inside a strip and the
// reduction are r83m's, so S2 is bit-identical to strip v2 (0029) and r83m if the broadcast hands each lane the same values.
// Requires: sub-group size exactly 64 with local size {64, 4} (sub-group = one row of the work-group). The probe must check
// get_max_sub_group_size / CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE = 64 before trusting the kernel.
// HOST_SHIM (host identity check: Apple OpenCL 1.2, no fp16, no sub-groups): half product rounded with vstore_half_rte, and
// the broadcast emulated through local memory: lanes 0 .. 31 of each row store their col / xk, barrier, every lane reads entry j.
// The strip loop has the same trip count (K/128) in every row, so the two barriers per strip are reached by the whole group.
// T44_BROKEN (negative control): the columns of each strip are taken in descending order (same values, other summation order).
#pragma OPENCL FP_CONTRACT OFF
#ifdef HOST_SHIM
#define SCALE_T ushort
#define SC8_T float8
static inline float8 load_sc(global const ushort * d, uint i) { return vload_half8(0, (global const half *)(d + i)); }
static inline float hprod(int qm8, float s) { ushort h; float p = (float) qm8 * s; vstore_half_rte(p, 0, (half *) &h); return vload_half(0, (half *) &h); }
#define W(u, r) hprod((int)(((u) >> (4 * r)) & 15u) - 8, sc.s##r)
#define SLID get_local_id(0)
#define BC_I(v, j) shc[32 * g + (j)]
#define BC_F(v, j) shx[32 * g + (j)]
#define REQD
#else
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#define SCALE_T half
#define SC8_T half8
static inline half8 load_sc(global const half * d, uint i) { return vload8(0, d + i); }
#define W(u, r) (float)((half)((int)(((u) >> (4 * r)) & 15u) - 8) * sc.s##r)
#define SLID get_sub_group_local_id()
#define BC_I(v, j) sub_group_broadcast((v), (uint)(j))
#define BC_F(v, j) sub_group_broadcast((v), (uint)(j))
#ifdef cl_qcom_reqd_sub_group_size
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define REQD __attribute__((qcom_reqd_sub_group_size("half")))
#else
#define REQD
#endif
#endif
#define STEP(u, xv) \
    acc.s0 = mad(W(u, 0), xv, acc.s0); acc.s1 = mad(W(u, 1), xv, acc.s1); \
    acc.s2 = mad(W(u, 2), xv, acc.s2); acc.s3 = mad(W(u, 3), xv, acc.s3); \
    acc.s4 = mad(W(u, 4), xv, acc.s4); acc.s5 = mad(W(u, 5), xv, acc.s5); \
    acc.s6 = mad(W(u, 6), xv, acc.s6); acc.s7 = mad(W(u, 7), xv, acc.s7);

REQD
__kernel void kernel_gemv_strip_s2_q4_0_f32(
        __read_only image1d_buffer_t q,
        global const SCALE_T * d,
        global const float   * xk,
        global const int     * col,
        global const int     * soff,
        global float         * dst,
        int K, int M)
{
    const uint g   = get_local_id(1);
    const uint gid = get_global_id(0);
    const uint lid = get_local_id(0);
    const uint sl  = SLID;
    const uint NP  = (uint) M / 8;
    const uint p   = min(gid, NP - 1);
    float8 acc = (float8)(0.0f);
#ifdef HOST_SHIM
    __local int   shc[4 * 32];
    __local float shx[4 * 32];
#endif
    for (uint s = g; s < (uint) K / 32; s += 4) {
        const int2 ab = vload2(0, soff + s);
        const int a = ab.x, n = ab.y - ab.x;          // n <= 32: a strip has 32 columns
        int cl = 0; float xl = 0.0f;
        if (sl < (uint) n) { cl = col[a + (int) sl]; xl = xk[a + (int) sl]; }
#ifdef HOST_SHIM
        if (lid < 32) { shc[32 * g + lid] = cl; shx[32 * g + lid] = xl; }
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
        if (n > 0) {                                  // an empty strip reads neither scales nor weights
            const SC8_T sc = load_sc(d, s * (uint) M + 8 * p);
#ifndef T44_BROKEN
            for (int j = 0; j < n; j++) {
#else
            for (int j = n - 1; j >= 0; j--) {
#endif
                const int   c  = BC_I(cl, j);
                const float xv = BC_F(xl, j);
                const uint  u  = read_imageui(q, (int)((uint) c * NP + p)).x;
                STEP(u, xv)
            }
        }
#ifdef HOST_SHIM
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
    }
    __local float8 red[64 * 3];
    if (g > 0) red[64 * (g - 1) + lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (g == 0) {
        acc += red[64 * 0 + lid];
        acc += red[64 * 1 + lid];
        acc += red[64 * 2 + lid];
        if (gid < NP) vstore8(acc, gid, dst);
    }
}
