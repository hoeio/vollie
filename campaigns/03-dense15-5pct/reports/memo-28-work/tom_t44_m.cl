// T44 (memo-28 lane B, form M): upstream's Adreno Q4_0 decode gemv (gemv_noshuffle_q4_0_f32.cl at 620d2225c, sha256
// 636126fd..., kernel_gemv_noshuffle_q4_0_f32, vsgb = 0 path as on the phone) with a uniform per-column keep mask. Probe only.
// Without VOLLIE_M and HOST_SHIM this file preprocesses to the same token stream as upstream's kernel (checked by the
// harness script with clang -E). With VOLLIE_M:
//  - one more argument, kmask: K/32 uints, bit j of kmask[k] = column 32k + j is kept; the same for every lane (uniform);
//  - a dropped column does neither its broadcast nor its two multiply-adds (a uniform branch per column);
//  - a weight texel (2 rows x 4 columns) is not read when all four of its columns are dropped.
// Every weight byte of a texel with a kept column is still read: M saves arithmetic, not bytes.
// Identity: total + w * 0 == total for every finite w and total != -0 (total starts at +0 and a sum of two values is -0 only
// if both are -0), so M equals the row kernel run on x with the dropped columns set to 0, bit for bit.
// HOST_SHIM (Apple OpenCL 1.2: no fp16, no sub-groups): scales as ushort2, the half product (int - 8) * scale rounded with
// vstore_half_rte; sub_group_broadcast(y.e, L) emulated: lanes 0..3 store regB in local memory, barrier, every lane reads
// lane L's copy; a second barrier ends the K iteration (the K loop has the same trip count, K/128, in every row).
// T44_BROKEN (negative control, VOLLIE_M only): bit 31 of each mask word is ignored (column 32k + 31 always kept).
#ifndef HOST_SHIM
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

#ifdef cl_qcom_reqd_sub_group_size
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_GPU 1
#define REQD_SUBGROUP_SIZE_64 __attribute__((qcom_reqd_sub_group_size("half")))
#endif
#endif

// A6X compiler incorrectly constant-folds get_local_size() results;
// force runtime materialization via a no-op ALU round-trip.
#ifdef GGML_CL_A6X_CONSTFOLD_FIX
#define MATERIALIZE_WG(x) do { (x) *= 2u; if ((x) > 1u) (x) /= 2u; } while(0)
#else
#define MATERIALIZE_WG(x)
#endif

// assume
#define QK4_0 32
#define N_SIMDGROUP 4

#define NIB0(w) (w & 0x000F)
#define NIB1(w) ((w & 0x00F0) >> 4)
#define NIB2(w) ((w & 0x0F00) >> 8)
#define NIB3(w) ((w & 0xF000) >> 12)

#ifdef HOST_SHIM
static inline float hprod(int qm8, float s) { ushort h; float p = (float) qm8 * s; vstore_half_rte(p, 0, (half *) &h); return vload_half(0, (half *) &h); }
#define SCALE2_T ushort2
#define REGS_T float2
#define LOAD_S(i) vload_half2((i), (global const half *) src0_d)
#define BCAST(y, e, L) shy[8 * (4 * groupId + (L)) + (e)]
#define TERM(t, n, sc) t += hprod((n) - 8, sc) * shared_y;
#else
#define SCALE2_T half2
#define REGS_T half2
#define LOAD_S(i) src0_d[i]
#define BCAST(y, e, L) sub_group_broadcast(y.s##e, L)
#define TERM(t, n, sc) t += (n - 8) * sc * shared_y;
#endif

// one activation column c = 8 L + e of the block: its broadcast and the two rows' multiply-adds
#ifdef VOLLIE_M
#ifdef T44_BROKEN
#define KEPT(c) ((km | 0x80000000u) & (1u << (c)))
#else
#define KEPT(c) (km & (1u << (c)))
#endif
#define COL(t, y, e, L, c, n0, n1, q0, q1) \
    if (KEPT(c)) { shared_y = BCAST(y, e, L); TERM(t.s0, n0, q0) TERM(t.s1, n1, q1) }
#define TEX(c4) if (km & (0xFu << (4 * (c4))))
#else
#define COL(t, y, e, L, c, n0, n1, q0, q1) \
    shared_y = BCAST(y, e, L); TERM(t.s0, n0, q0) TERM(t.s1, n1, q1)
#define TEX(c4)
#endif

// four columns that share one ushort pair (wa, wb) of bits4, lane L, register elements e0..e0+3, columns c0..c0+3
#define QUAD(t, b, sc, y, wa, wb, L, e0, e1, e2, e3, c0) \
    COL(t, y, e0, L, (c0) + 0, NIB0(b.wa), NIB0(b.wb), sc.s0, sc.s1) \
    COL(t, y, e1, L, (c0) + 1, NIB1(b.wa), NIB1(b.wb), sc.s0, sc.s1) \
    COL(t, y, e2, L, (c0) + 2, NIB2(b.wa), NIB2(b.wb), sc.s0, sc.s1) \
    COL(t, y, e3, L, (c0) + 3, NIB3(b.wa), NIB3(b.wb), sc.s0, sc.s1)

#define dequantizeBlockAccum_ns_sgbroadcast_1_hi(total_sums, bits4, scale, y) \
    float shared_y; \
    QUAD(total_sums, bits4, scale, y, s0, s1, 0, 0, 1, 2, 3, 0) \
    QUAD(total_sums, bits4, scale, y, s2, s3, 0, 4, 5, 6, 7, 4) \
    QUAD(total_sums, bits4, scale, y, s4, s5, 1, 0, 1, 2, 3, 8) \
    QUAD(total_sums, bits4, scale, y, s6, s7, 1, 4, 5, 6, 7, 12)

#define dequantizeBlockAccum_ns_sgbroadcast_1_lo(total_sums, bits4, scale, y) \
    QUAD(total_sums, bits4, scale, y, s0, s1, 2, 0, 1, 2, 3, 16) \
    QUAD(total_sums, bits4, scale, y, s2, s3, 2, 4, 5, 6, 7, 20) \
    QUAD(total_sums, bits4, scale, y, s4, s5, 3, 0, 1, 2, 3, 24) \
    QUAD(total_sums, bits4, scale, y, s6, s7, 3, 4, 5, 6, 7, 28)

#ifdef VOLLIE_M
#define KNAME kernel_gemv_colmask_q4_0_f32
#else
#define KNAME kernel_gemv_noshuffle_q4_0_f32
#endif

#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
__kernel void KNAME(
        __read_only  image1d_buffer_t src0_q,  // quantized A
        global SCALE2_T  * src0_d,  // A scales
        __read_only  image1d_buffer_t src1,    // B
        ulong offset1,            // offset to B (0)
        global float * dst,     // C
        ulong offsetd,            // offset to C (0)
        int ne00,               // K
        int ne01,               // M
        int ne02,               // 1
        int ne10,               // K
        int ne12,               // 1
        int ne0,                // M
        int ne1,                // N
        int r2,                 // 1
        int r3
#ifdef VOLLIE_M
        , global const uint * kmask   // K/32 words, bit j of word k: column 32k + j kept
#endif
        )
{
    uint groupId = get_local_id(1);
    uint gid     = get_global_id(0);
#ifdef HOST_SHIM
    ushort slid    = get_local_id(0);
    __local float shy[8 * 16];
#else
    ushort slid    = get_sub_group_local_id();
#endif

    uint K = ne00;
    uint M = ne01;

    uint LINE_STRIDE_A = M / 2;
    // Keep tail lanes active for subgroup ops, but read a valid weight row.
    uint gid_s = min(gid, LINE_STRIDE_A - 1);
    uint BLOCK_STRIDE_A = N_SIMDGROUP * M;

    __private uint4     regA;
    __private REGS_T     regS;
    __private float8    regB;

    __private float2 totalSum = (float2)(0.0f);
#ifdef VOLLIE_M
    regA = (uint4)(0u);
#endif

    // loop along K in block granularity, skip 4 blocks every iter
    for (uint k = groupId; k < (K / QK4_0); k += N_SIMDGROUP) {
#ifdef VOLLIE_M
        const uint km = kmask[k];
#endif
        regS = LOAD_S(gid_s + k * LINE_STRIDE_A); // each fiber loads scale of two rows
        // first 4 fibers in each wave load 8 B values to its private scope
        if (slid < 4) {
            regB.s0123 = read_imagef(src1, (slid * 2 + k * 8));
            regB.s4567 = read_imagef(src1, (1 + slid * 2 + k * 8));
        }
#ifdef HOST_SHIM
        if (slid < 4) vstore8(regB, 4 * groupId + slid, shy);
        barrier(CLK_LOCAL_MEM_FENCE);
#endif

        // load half weights for two blocks in consecutive rows
        TEX(0) regA.s0 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 0)).x;
        TEX(1) regA.s1 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 1)).x;
        TEX(2) regA.s2 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 2)).x;
        TEX(3) regA.s3 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 3)).x;
        dequantizeBlockAccum_ns_sgbroadcast_1_hi(totalSum, as_ushort8(regA), regS, regB);

        TEX(4) regA.s0 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 4)).x;
        TEX(5) regA.s1 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 5)).x;
        TEX(6) regA.s2 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 6)).x;
        TEX(7) regA.s3 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 7)).x;
        dequantizeBlockAccum_ns_sgbroadcast_1_lo(totalSum, as_ushort8(regA), regS, regB);
#ifdef HOST_SHIM
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
    }

    // reduction in local memory, assumes #wave=4
    __local float2 reduceLM[SIMDGROUP_WIDTH * 3];
    if (groupId == 1) reduceLM[SIMDGROUP_WIDTH * 0 + slid] = totalSum;
    if (groupId == 2) reduceLM[SIMDGROUP_WIDTH * 1 + slid] = totalSum;
    if (groupId == 3) reduceLM[SIMDGROUP_WIDTH * 2 + slid] = totalSum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (groupId == 0) totalSum += reduceLM[SIMDGROUP_WIDTH * 0 + slid];
    if (groupId == 0) totalSum += reduceLM[SIMDGROUP_WIDTH * 1 + slid];
    if (groupId == 0) totalSum += reduceLM[SIMDGROUP_WIDTH * 2 + slid];

    // 2 outputs per fiber in wave 0
    if (groupId == 0) {
        dst = (global float*)((global char*)dst + offsetd);
        // Guard the two output rows. The x-grid is padded to CEIL_DIV(ne01/2,64)*64,
        // so when ne01 is not a multiple of 128 the tail row-pairs run past row ne01
        // and would overrun dst into the adjacent tensor. No-op / byte-identical when
        // ne01 % 128 == 0 (M/2 already a multiple of 64 -> no padding).
        if (gid * 2 + 0 < M) dst[gid * 2 + 0] = totalSum.s0;
        if (gid * 2 + 1 < M) dst[gid * 2 + 1] = totalSum.s1;
    }

}
