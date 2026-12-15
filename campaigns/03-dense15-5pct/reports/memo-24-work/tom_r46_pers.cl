// Kit r46 (R83 cell B, F): persistent strip kernel. One launch runs ngroups groups (gemvs) in order. A work-group of 64 x 4
// claims 512-row tiles of the current group through an atomic counter and computes each tile exactly as T32's strip kernel
// (memo-23-work/tom_t32_strip.cl) computes the work-group with that index: same layout, kept list, half product, fma order and
// reduction, so every output equals the launched strip kernel's bit for bit. The work-group that completes a group's last tile
// raises the done signal fl[0] = group + 1. Then every work-group waits for the go flag fl[16] >= group + 1 before the next
// group (the CPU's half of the join). fl[32] != 0 is the abort flag (the host's 2 s watchdog); a waiting work-group that sees it,
// or spins more than cap polls, writes fl[48] = -(group + 1) and the kernel ends. A finished kernel writes fl[48] = ngroups.
// Deadlock-free for any grid size: a work-group waits only for the go flag, and every tile is claimed by a running work-group.
// gp[8 G + 0..7] = { shape (0: qa/da, 1: qb/db), q offset (uints), d offset (halves), K, M, list offset, soff offset, dst offset }
//   soff entries are relative to the group's list offset; the dst offset is in floats.
// ctr[G] = tile counter, ctr[64 + G] = tiles done (zeroed by the host before each launch).
// Flags: fine-grain SVM with OpenCL C 2.0 atomics at all-SVM-devices scope (R75's svm_c11 mode, the one that worked on the phone).
// HOST_FLAGS (host identity check only; Apple OpenCL 1.2 has no SVM): 1.x atomics on a plain buffer, and with selfgo the
// work-group that raises the done signal also sets the go flag (there is no CPU joiner on the host).
#pragma OPENCL FP_CONTRACT OFF
#ifdef HOST_SHIM
#define SCALE_T ushort
static inline float8 load_sc(global const ushort * d, uint i) { return vload_half8(0, (global const half *)(d + i)); }
static inline float hprod(int qm8, float s) { ushort h; float p = (float) qm8 * s; vstore_half_rte(p, 0, (half *) &h); return vload_half(0, (half *) &h); }
#define W(r) hprod((int)((u >> (4 * r)) & 15u) - 8, sc.s##r)
#define SC8_T float8
#else
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SCALE_T half
static inline half8 load_sc(global const half * d, uint i) { return vload8(0, d + i); }
#define W(r) (float)((half)((int)((u >> (4 * r)) & 15u) - 8) * sc.s##r)
#define SC8_T half8
#endif
#ifdef HOST_FLAGS
#define FL_T volatile global int
#define CT_T volatile global int
#define LDF(p) atomic_add((p), 0)
#define STF(p, v) atomic_xchg((p), (v))
#define INC(p) atomic_inc(p)
#else
#define FL_T global atomic_int
#define CT_T global atomic_int
#define LDF(p) atomic_load_explicit((p), memory_order_acquire, memory_scope_all_svm_devices)
#define STF(p, v) atomic_store_explicit((p), (v), memory_order_release, memory_scope_all_svm_devices)
#define INC(p) atomic_fetch_add_explicit((p), 1, memory_order_acq_rel, memory_scope_device)
#endif

__kernel void kernel_strip_persistent(
        global const uint    * qa, global const SCALE_T * da,
        global const uint    * qb, global const SCALE_T * db,
        global const float   * xk,
        global const int     * col,
        global const int     * soff,
        global const int     * gp,
        global float         * dst,
        CT_T                 * ctr,
        FL_T                 * fl,
        int ngroups, int selfgo, int cap)
{
    const uint g = get_local_id(1), lid = get_local_id(0);
    __local int tile, stop;
    __local float8 red[64 * 3];
    for (int G = 0; G < ngroups; G++) {
        global const int * P = gp + 8 * G;
        global const uint * q = (P[0] ? qb : qa) + P[1];
        global const SCALE_T * d = (P[0] ? db : da) + P[2];
        const int K = P[3], M = P[4];
        global const float * xg = xk + P[5]; global const int * cg = col + P[5];
        global const int * so = soff + P[6];
        global float * out = dst + P[7];
        const uint NP = (uint) M / 8;
        const int ntiles = (int)((NP + 63) / 64);
        for (;;) {
            if (g == 0 && lid == 0) tile = INC(&ctr[G]);
            barrier(CLK_LOCAL_MEM_FENCE);
            const int t = tile;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (t >= ntiles) break;
            const uint gid = (uint) t * 64 + lid;
            const uint p = min(gid, NP - 1);
            float8 acc = (float8)(0.0f);
            for (uint s = g; s < (uint) K / 32; s += 4) {
                const int a = so[s], b = so[s + 1];
                if (a == b) continue;
                const SC8_T sc = load_sc(d, s * (uint) M + 8 * p);
                for (int i = a; i < b; i++) {
                    const uint u = q[(uint) cg[i] * NP + p];
                    const float xv = xg[i];
                    acc.s0 = fma(W(0), xv, acc.s0); acc.s1 = fma(W(1), xv, acc.s1);
                    acc.s2 = fma(W(2), xv, acc.s2); acc.s3 = fma(W(3), xv, acc.s3);
                    acc.s4 = fma(W(4), xv, acc.s4); acc.s5 = fma(W(5), xv, acc.s5);
                    acc.s6 = fma(W(6), xv, acc.s6); acc.s7 = fma(W(7), xv, acc.s7);
                }
            }
            if (g > 0) red[64 * (g - 1) + lid] = acc;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (g == 0) {
                acc += red[64 * 0 + lid];
                acc += red[64 * 1 + lid];
                acc += red[64 * 2 + lid];
                if (gid < NP) vstore8(acc, gid, out);
            }
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
            if (g == 0 && lid == 0) {
                if (INC(&ctr[64 + G]) + 1 == ntiles) { if (selfgo) STF(&fl[16], G + 1); else STF(&fl[0], G + 1); }
            }
        }
        if (g == 0 && lid == 0) {
            int it = 0; stop = 0;
            while (LDF(&fl[16]) < G + 1) {
                if (LDF(&fl[32]) != 0 || ++it > cap) { stop = 1; STF(&fl[48], -(G + 1)); break; }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        if (stop) return;
    }
    if (g == 0 && lid == 0) STF(&fl[48], ngroups);
}
