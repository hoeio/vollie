	.text
	.file	"tom_t12_e6.c"
	.globl	dot_stock                       // -- Begin function dot_stock
	.p2align	2
	.type	dot_stock,@function
dot_stock:                              // @dot_stock
	.cfi_startproc
// %bb.0:
	movi	v1.2d, #0000000000000000
	movi	v0.2d, #0000000000000000
	cmp	w0, #2
	b.lt	.LBB0_3
// %bb.1:
	movi	v2.16b, #15
	movi	v3.16b, #248
	mov	w8, w0
	add	x9, x2, #34
	add	x10, x1, #20
	mov	w11, #1                         // =0x1
.LBB0_2:                                // =>This Inner Loop Header: Depth=1
	ldur	q4, [x10, #-18]
	ldr	q5, [x10]
	movi	v6.16b, #248
	movi	v7.16b, #248
	movi	v18.2d, #0000000000000000
	movi	v19.2d, #0000000000000000
	and	v16.16b, v4.16b, v2.16b
	and	v17.16b, v5.16b, v2.16b
	ldr	h21, [x9]
	add	x11, x11, #2
	usra	v6.16b, v4.16b, #4
	cmp	x11, x8
	usra	v7.16b, v5.16b, #4
	add	v4.16b, v16.16b, v3.16b
	add	v5.16b, v17.16b, v3.16b
	ldp	q17, q20, [x9, #-32]
	ldur	q16, [x9, #2]
	sdot	v18.4s, v4.16b, v17.16b
	sdot	v19.4s, v5.16b, v16.16b
	ldur	q4, [x9, #18]
	ldur	h5, [x10, #-20]
	ldur	h16, [x9, #-34]
	ldur	h17, [x10, #-2]
	add	x9, x9, #68
	add	x10, x10, #36
	sdot	v18.4s, v6.16b, v20.16b
	sdot	v19.4s, v7.16b, v4.16b
	fcvt	s4, h5
	fcvt	s5, h16
	fcvt	s6, h17
	fcvt	s7, h21
	scvtf	v16.4s, v18.4s
	fmul	s4, s4, s5
	scvtf	v5.4s, v19.4s
	fmul	s6, s6, s7
	fmla	v0.4s, v16.4s, v4.s[0]
	fmla	v1.4s, v5.4s, v6.s[0]
	b.lo	.LBB0_2
.LBB0_3:
	faddp	v0.4s, v0.4s, v0.4s
	faddp	v1.4s, v1.4s, v1.4s
	faddp	s0, v0.2s
	faddp	s1, v1.2s
	fadd	s0, s0, s1
	ret
.Lfunc_end0:
	.size	dot_stock, .Lfunc_end0-dot_stock
	.cfi_endproc
                                        // -- End function
	.globl	prep                            // -- Begin function prep
	.p2align	2
	.type	prep,@function
prep:                                   // @prep
	.cfi_startproc
// %bb.0:
	cmp	w0, #1
	b.lt	.LBB1_3
// %bb.1:
	movi	v0.16b, #248
	mov	w8, w0
.LBB1_2:                                // =>This Inner Loop Header: Depth=1
	movi	v1.2d, #0000000000000000
	ldur	q2, [x1, #2]
	ldr	h3, [x1]
	subs	x8, x8, #1
	sdot	v1.4s, v2.16b, v0.16b
	ldur	q2, [x1, #18]
	add	x1, x1, #34
	sdot	v1.4s, v2.16b, v0.16b
	fcvt	s2, h3
	str	q1, [x2], #16
	str	s2, [x3], #4
	b.ne	.LBB1_2
.LBB1_3:
	ret
.Lfunc_end1:
	.size	prep, .Lfunc_end1-prep
	.cfi_endproc
                                        // -- End function
	.globl	dot_k1                          // -- Begin function dot_k1
	.p2align	2
	.type	dot_k1,@function
dot_k1:                                 // @dot_k1
	.cfi_startproc
// %bb.0:
	movi	v1.2d, #0000000000000000
	movi	v0.2d, #0000000000000000
	cmp	w0, #2
	b.lt	.LBB2_3
// %bb.1:
	movi	v2.16b, #15
	mov	w8, w0
	add	x9, x1, #20
	add	x10, x3, #16
	add	x11, x2, #36
	add	x12, x4, #4
	mov	w13, #1                         // =0x1
.LBB2_2:                                // =>This Inner Loop Header: Depth=1
	ldur	q3, [x9, #-18]
	ldp	q16, q17, [x10, #-16]
	ldr	q4, [x9]
	add	x13, x13, #2
	add	x10, x10, #32
	and	v5.16b, v3.16b, v2.16b
	ldur	q6, [x11, #-34]
	ushr	v3.16b, v3.16b, #4
	and	v7.16b, v4.16b, v2.16b
	ushr	v4.16b, v4.16b, #4
	cmp	x13, x8
	sdot	v16.4s, v5.16b, v6.16b
	ldp	q18, q5, [x11]
	ldur	h6, [x9, #-20]
	sdot	v17.4s, v7.16b, v18.16b
	ldur	q7, [x11, #-18]
	ldur	h18, [x9, #-2]
	fcvt	s6, h6
	add	x9, x9, #36
	add	x11, x11, #68
	sdot	v16.4s, v3.16b, v7.16b
	fcvt	s3, h18
	sdot	v17.4s, v4.16b, v5.16b
	ldp	s4, s5, [x12, #-4]
	add	x12, x12, #8
	fmul	s4, s4, s6
	scvtf	v6.4s, v16.4s
	fmul	s3, s5, s3
	scvtf	v7.4s, v17.4s
	fmla	v0.4s, v6.4s, v4.s[0]
	fmla	v1.4s, v7.4s, v3.s[0]
	b.lo	.LBB2_2
.LBB2_3:
	faddp	v0.4s, v0.4s, v0.4s
	faddp	v1.4s, v1.4s, v1.4s
	faddp	s0, v0.2s
	faddp	s1, v1.2s
	fadd	s0, s0, s1
	ret
.Lfunc_end2:
	.size	dot_k1, .Lfunc_end2-dot_k1
	.cfi_endproc
                                        // -- End function
	.globl	dot_k2                          // -- Begin function dot_k2
	.p2align	2
	.type	dot_k2,@function
dot_k2:                                 // @dot_k2
	.cfi_startproc
// %bb.0:
	movi	v0.2d, #0000000000000000
	movi	v2.2d, #0000000000000000
	cmp	w0, #2
	movi	v1.2d, #0000000000000000
	movi	v3.2d, #0000000000000000
	b.lt	.LBB3_3
// %bb.1:
	ldp	x12, x13, [x3]
	movi	v4.16b, #15
	ldp	x11, x10, [x4]
	mov	w8, w0
	ldp	x15, x14, [x5]
	add	x9, x2, #20
	add	x12, x12, #36
	add	x13, x13, #36
	mov	w16, #1                         // =0x1
	add	x10, x10, #16
	add	x11, x11, #16
	add	x14, x14, #4
	add	x15, x15, #4
.LBB3_2:                                // =>This Inner Loop Header: Depth=1
	ldur	q6, [x9, #-18]
	ldp	q5, q23, [x11, #-16]
	ldur	q18, [x12, #-34]
	add	x16, x16, #2
	add	x11, x11, #32
	and	v17.16b, v6.16b, v4.16b
	ldr	q7, [x9]
	ldur	q21, [x13, #-34]
	ushr	v6.16b, v6.16b, #4
	ldur	h16, [x9, #-20]
	ldur	q19, [x12, #-18]
	and	v22.16b, v7.16b, v4.16b
	ushr	v7.16b, v7.16b, #4
	cmp	x16, x8
	sdot	v5.4s, v17.16b, v18.16b
	ldp	q20, q18, [x10, #-16]
	fcvt	s16, h16
	add	x10, x10, #32
	sdot	v20.4s, v17.16b, v21.16b
	ldp	q24, q21, [x12]
	sdot	v5.4s, v6.16b, v19.16b
	add	x12, x12, #68
	sdot	v23.4s, v22.16b, v24.16b
	ldp	q17, q24, [x13]
	scvtf	v5.4s, v5.4s
	sdot	v18.4s, v22.16b, v17.16b
	ldur	h17, [x9, #-2]
	ldur	q22, [x13, #-18]
	sdot	v23.4s, v7.16b, v21.16b
	add	x9, x9, #36
	add	x13, x13, #68
	fcvt	s17, h17
	sdot	v20.4s, v6.16b, v22.16b
	ldp	s6, s21, [x14, #-4]
	add	x14, x14, #8
	sdot	v18.4s, v7.16b, v24.16b
	ldp	s7, s19, [x15, #-4]
	add	x15, x15, #8
	fmul	s6, s6, s16
	scvtf	v20.4s, v20.4s
	fmul	s7, s7, s16
	fmul	s16, s19, s17
	scvtf	v19.4s, v23.4s
	fmul	s17, s21, s17
	scvtf	v18.4s, v18.4s
	fmla	v0.4s, v20.4s, v6.s[0]
	fmla	v2.4s, v5.4s, v7.s[0]
	fmla	v3.4s, v19.4s, v16.s[0]
	fmla	v1.4s, v18.4s, v17.s[0]
	b.lo	.LBB3_2
.LBB3_3:
	faddp	v2.4s, v2.4s, v2.4s
	faddp	v3.4s, v3.4s, v3.4s
	faddp	v0.4s, v0.4s, v0.4s
	faddp	v1.4s, v1.4s, v1.4s
	faddp	s2, v2.2s
	faddp	s3, v3.2s
	faddp	s0, v0.2s
	faddp	s1, v1.2s
	fadd	s2, s2, s3
	fadd	s0, s0, s1
	stp	s2, s0, [x1]
	ret
.Lfunc_end3:
	.size	dot_k2, .Lfunc_end3-dot_k2
	.cfi_endproc
                                        // -- End function
	.globl	dot_k4                          // -- Begin function dot_k4
	.p2align	2
	.type	dot_k4,@function
dot_k4:                                 // @dot_k4
	.cfi_startproc
// %bb.0:
	movi	v0.2d, #0000000000000000
	movi	v2.2d, #0000000000000000
	cmp	w0, #2
	movi	v4.2d, #0000000000000000
	movi	v6.2d, #0000000000000000
	movi	v1.2d, #0000000000000000
	movi	v3.2d, #0000000000000000
	movi	v5.2d, #0000000000000000
	movi	v7.2d, #0000000000000000
	b.lt	.LBB4_4
// %bb.1:
	str	d10, [sp, #-48]!                // 8-byte Folded Spill
	.cfi_def_cfa_offset 48
	stp	d9, d8, [sp, #16]               // 16-byte Folded Spill
	stp	x20, x19, [sp, #32]             // 16-byte Folded Spill
	.cfi_offset w19, -8
	.cfi_offset w20, -16
	.cfi_offset b8, -24
	.cfi_offset b9, -32
	.cfi_offset b10, -48
	mov	w10, w0
	ldp	x16, x0, [x3]
	ldp	x15, x14, [x4, #16]
	movi	v0.2d, #0000000000000000
	ldp	x6, x17, [x4]
	movi	v16.16b, #15
	ldp	x4, x7, [x3, #16]
	movi	v2.2d, #0000000000000000
	ldp	x19, x20, [x5, #16]
	movi	v4.2d, #0000000000000000
	movi	v6.2d, #0000000000000000
	movi	v1.2d, #0000000000000000
	movi	v3.2d, #0000000000000000
	movi	v5.2d, #0000000000000000
	movi	v7.2d, #0000000000000000
	mov	x8, xzr
	ldp	x12, x11, [x5]
	mov	x9, xzr
	add	x13, x2, #20
	add	x14, x14, #16
	add	x15, x15, #16
	add	x16, x16, #36
	add	x17, x17, #16
	add	x0, x0, #36
	add	x2, x6, #16
	add	x3, x4, #36
	add	x4, x19, #4
	add	x5, x7, #36
	add	x6, x20, #4
	mov	w7, #1                          // =0x1
.LBB4_2:                                // =>This Inner Loop Header: Depth=1
	ldur	q23, [x13, #-18]
	ldr	q24, [x13]
	add	x19, x16, x9
	ldp	q17, q18, [x2, #-16]
	add	x20, x0, x9
	and	v20.16b, v23.16b, v16.16b
	and	v21.16b, v24.16b, v16.16b
	ldur	q19, [x19, #-34]
	ldp	q22, q31, [x19]
	ushr	v26.16b, v23.16b, #4
	ushr	v25.16b, v24.16b, #4
	ldur	h27, [x13, #-20]
	ldur	q30, [x19, #-18]
	sdot	v17.4s, v20.16b, v19.16b
	ldur	h29, [x13, #-2]
	ldur	q8, [x20, #-34]
	sdot	v18.4s, v21.16b, v22.16b
	ldp	q19, q22, [x17, #-16]
	fcvt	s24, h27
	ldp	q9, q27, [x20]
	add	x19, x3, x9
	fcvt	s23, h29
	ldur	q28, [x20, #-18]
	sdot	v17.4s, v26.16b, v30.16b
	ldur	q29, [x19, #-34]
	sdot	v19.4s, v20.16b, v8.16b
	sdot	v18.4s, v25.16b, v31.16b
	ldp	q30, q31, [x15, #-16]
	sdot	v22.4s, v21.16b, v9.16b
	add	x20, x5, x9
	add	x7, x7, #2
	ldur	q8, [x20, #-34]
	add	x13, x13, #36
	add	x15, x15, #32
	sdot	v30.4s, v20.16b, v29.16b
	ldp	q9, q29, [x14, #-16]
	sdot	v19.4s, v26.16b, v28.16b
	scvtf	v17.4s, v17.4s
	scvtf	v18.4s, v18.4s
	sdot	v22.4s, v25.16b, v27.16b
	ldur	q27, [x20, #-18]
	add	x14, x14, #32
	sdot	v9.4s, v20.16b, v8.16b
	ldp	q10, q20, [x19]
	ldp	q8, q28, [x20]
	add	x20, x6, x8
	scvtf	v19.4s, v19.4s
	add	x9, x9, #68
	cmp	x7, x10
	sdot	v31.4s, v21.16b, v10.16b
	ldur	q10, [x19, #-18]
	add	x19, x12, x8
	sdot	v29.4s, v21.16b, v8.16b
	ldp	s21, s8, [x19]
	add	x19, x11, x8
	sdot	v30.4s, v26.16b, v10.16b
	sdot	v9.4s, v26.16b, v27.16b
	scvtf	v22.4s, v22.4s
	add	x17, x17, #32
	add	x2, x2, #32
	sdot	v31.4s, v25.16b, v20.16b
	ldp	s20, s10, [x19]
	add	x19, x4, x8
	sdot	v29.4s, v25.16b, v28.16b
	fmul	s21, s21, s24
	ldp	s25, s28, [x20, #-4]
	scvtf	v30.4s, v30.4s
	ldp	s26, s27, [x19, #-4]
	fmul	s20, s20, s24
	scvtf	v31.4s, v31.4s
	add	x8, x8, #8
	scvtf	v29.4s, v29.4s
	fmla	v6.4s, v17.4s, v21.s[0]
	fmul	s26, s26, s24
	fmul	s24, s25, s24
	fmul	s25, s8, s23
	fmul	s8, s10, s23
	fmul	s27, s27, s23
	fmul	s23, s28, s23
	scvtf	v28.4s, v9.4s
	fmla	v4.4s, v19.4s, v20.s[0]
	fmla	v2.4s, v30.4s, v26.s[0]
	fmla	v7.4s, v18.4s, v25.s[0]
	fmla	v5.4s, v22.4s, v8.s[0]
	fmla	v3.4s, v31.4s, v27.s[0]
	fmla	v0.4s, v28.4s, v24.s[0]
	fmla	v1.4s, v29.4s, v23.s[0]
	b.lo	.LBB4_2
// %bb.3:
	ldp	x20, x19, [sp, #32]             // 16-byte Folded Reload
	ldp	d9, d8, [sp, #16]               // 16-byte Folded Reload
	ldr	d10, [sp], #48                  // 8-byte Folded Reload
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w20
	.cfi_restore b8
	.cfi_restore b9
	.cfi_restore b10
.LBB4_4:
	faddp	v6.4s, v6.4s, v6.4s
	faddp	v7.4s, v7.4s, v7.4s
	faddp	v4.4s, v4.4s, v4.4s
	faddp	v5.4s, v5.4s, v5.4s
	faddp	v2.4s, v2.4s, v2.4s
	faddp	v3.4s, v3.4s, v3.4s
	faddp	v0.4s, v0.4s, v0.4s
	faddp	v1.4s, v1.4s, v1.4s
	faddp	s6, v6.2s
	faddp	s7, v7.2s
	faddp	s4, v4.2s
	faddp	s5, v5.2s
	faddp	s2, v2.2s
	faddp	s3, v3.2s
	faddp	s0, v0.2s
	faddp	s1, v1.2s
	fadd	s6, s6, s7
	fadd	s4, s4, s5
	fadd	s2, s2, s3
	fadd	s0, s0, s1
	stp	s6, s4, [x1]
	stp	s2, s0, [x1, #8]
	ret
.Lfunc_end4:
	.size	dot_k4, .Lfunc_end4-dot_k4
	.cfi_endproc
                                        // -- End function
	.globl	dot_k8                          // -- Begin function dot_k8
	.p2align	2
	.type	dot_k8,@function
dot_k8:                                 // @dot_k8
	.cfi_startproc
// %bb.0:
	sub	sp, sp, #304
	.cfi_def_cfa_offset 304
	stp	d15, d14, [sp, #144]            // 16-byte Folded Spill
	stp	d13, d12, [sp, #160]            // 16-byte Folded Spill
	stp	d11, d10, [sp, #176]            // 16-byte Folded Spill
	stp	d9, d8, [sp, #192]              // 16-byte Folded Spill
	stp	x29, x30, [sp, #208]            // 16-byte Folded Spill
	stp	x28, x27, [sp, #224]            // 16-byte Folded Spill
	stp	x26, x25, [sp, #240]            // 16-byte Folded Spill
	stp	x24, x23, [sp, #256]            // 16-byte Folded Spill
	stp	x22, x21, [sp, #272]            // 16-byte Folded Spill
	stp	x20, x19, [sp, #288]            // 16-byte Folded Spill
	.cfi_offset w19, -8
	.cfi_offset w20, -16
	.cfi_offset w21, -24
	.cfi_offset w22, -32
	.cfi_offset w23, -40
	.cfi_offset w24, -48
	.cfi_offset w25, -56
	.cfi_offset w26, -64
	.cfi_offset w27, -72
	.cfi_offset w28, -80
	.cfi_offset w30, -88
	.cfi_offset w29, -96
	.cfi_offset b8, -104
	.cfi_offset b9, -112
	.cfi_offset b10, -120
	.cfi_offset b11, -128
	.cfi_offset b12, -136
	.cfi_offset b13, -144
	.cfi_offset b14, -152
	.cfi_offset b15, -160
	movi	v0.2d, #0000000000000000
	movi	v4.2d, #0000000000000000
	cmp	w0, #2
	movi	v24.2d, #0000000000000000
	movi	v28.2d, #0000000000000000
	str	x1, [sp, #8]                    // 8-byte Folded Spill
	movi	v16.2d, #0000000000000000
	movi	v18.2d, #0000000000000000
	movi	v19.2d, #0000000000000000
	movi	v21.2d, #0000000000000000
	movi	v2.2d, #0000000000000000
	movi	v25.2d, #0000000000000000
	movi	v6.2d, #0000000000000000
	movi	v7.2d, #0000000000000000
	movi	v17.2d, #0000000000000000
	movi	v20.2d, #0000000000000000
	movi	v22.2d, #0000000000000000
	movi	v23.2d, #0000000000000000
	b.lt	.LBB5_3
// %bb.1:
	mov	w10, w0
	ldr	x11, [x4]
	add	x15, x2, #20
	stp	x11, x10, [sp, #32]             // 16-byte Folded Spill
	ldp	x10, x1, [x3]
	ldp	x11, x16, [x4, #8]
	ldp	x19, x22, [x3, #16]
	mov	x8, xzr
	add	x0, x10, #36
	add	x7, x1, #36
	mov	x9, xzr
	ldp	x10, x1, [x3, #32]
	str	x11, [sp, #24]                  // 8-byte Folded Spill
	ldp	x24, x25, [x5, #32]
	add	x19, x19, #36
	ldp	x27, x29, [x5, #48]
	add	x22, x22, #36
	add	x23, x10, #36
	ldp	x10, x28, [x3, #48]
	ldp	x11, x14, [x5]
	add	x25, x25, #4
	ldp	x17, x20, [x4, #24]
	add	x27, x27, #4
	ldp	x2, x6, [x5, #16]
	add	x5, x24, #4
	ldp	x21, x3, [x4, #40]
	add	x24, x1, #36
	ldr	x4, [x4, #56]
	add	x26, x10, #36
	add	x28, x28, #36
	add	x29, x29, #4
	mov	w30, #1                         // =0x1
	mov	w10, #16                        // =0x10
	str	x11, [sp, #16]                  // 8-byte Folded Spill
.LBB5_2:                                // =>This Inner Loop Header: Depth=1
	ldr	x11, [sp, #32]                  // 8-byte Folded Reload
	stp	q28, q25, [sp, #48]             // 32-byte Folded Spill
	add	x1, x0, x9
	stp	q4, q0, [sp, #112]              // 32-byte Folded Spill
	movi	v0.16b, #15
	ldr	q28, [x15]
	add	x11, x11, x10
	ldur	q27, [x15, #-18]
	ldur	q30, [x1, #-34]
	ldp	q9, q10, [x11, #-16]
	add	x12, x7, x9
	ldp	q31, q11, [x1]
	add	x30, x30, #2
	and	v25.16b, v28.16b, v0.16b
	and	v26.16b, v27.16b, v0.16b
	ushr	v28.16b, v28.16b, #4
	ldp	x13, x11, [sp, #16]             // 16-byte Folded Reload
	ldur	h8, [x15, #-2]
	ldur	h29, [x15, #-20]
	ldur	q12, [x12, #-34]
	ldur	q14, [x1, #-18]
	sdot	v10.4s, v25.16b, v31.16b
	sdot	v9.4s, v26.16b, v30.16b
	ushr	v30.16b, v27.16b, #4
	add	x11, x11, x10
	add	x1, x13, x8
	fcvt	s27, h8
	ldp	q13, q31, [x11, #-16]
	fcvt	s29, h29
	ldur	q8, [x12, #-18]
	add	x11, x16, x10
	stp	q24, q2, [sp, #80]              // 32-byte Folded Spill
	sdot	v10.4s, v28.16b, v11.16b
	ldp	q11, q15, [x12]
	sdot	v13.4s, v26.16b, v12.16b
	sdot	v9.4s, v30.16b, v14.16b
	add	x12, x19, x9
	ldp	s12, s14, [x1]
	add	x1, x14, x8
	sdot	v31.4s, v25.16b, v11.16b
	ldur	q3, [x12, #-18]
	add	x13, x24, x9
	scvtf	v10.4s, v10.4s
	add	x15, x15, #36
	fmul	s11, s14, s27
	ldp	q14, q0, [x11, #-16]
	sdot	v13.4s, v30.16b, v8.16b
	fmul	s8, s12, s29
	scvtf	v9.4s, v9.4s
	ldur	q12, [x12, #-34]
	add	x11, x17, x10
	sdot	v31.4s, v28.16b, v15.16b
	ldp	s15, s24, [x1]
	add	x1, x22, x9
	ldp	q1, q5, [x11, #-16]
	sdot	v14.4s, v26.16b, v12.16b
	ldp	q12, q4, [x12]
	ldur	q2, [x1, #-34]
	fmla	v21.4s, v9.4s, v8.s[0]
	scvtf	v13.4s, v13.4s
	fmul	s15, s15, s29
	sdot	v1.4s, v26.16b, v2.16b
	ldp	q2, q8, [x1]
	sdot	v0.4s, v25.16b, v12.16b
	sdot	v14.4s, v30.16b, v3.16b
	ldur	q3, [x1, #-18]
	add	x11, x2, x8
	fmla	v23.4s, v10.4s, v11.s[0]
	scvtf	v11.4s, v31.4s
	sdot	v5.4s, v25.16b, v2.16b
	fmla	v19.4s, v13.4s, v15.s[0]
	add	x12, x23, x9
	sdot	v1.4s, v30.16b, v3.16b
	ldp	s2, s3, [x11]
	sdot	v0.4s, v28.16b, v4.16b
	add	x11, x6, x8
	scvtf	v13.4s, v14.4s
	fmul	s12, s24, s27
	ldur	q24, [x13, #-34]
	add	x1, x5, x8
	sdot	v5.4s, v28.16b, v8.16b
	fmul	s15, s2, s29
	fmul	s2, s3, s27
	scvtf	v1.4s, v1.4s
	scvtf	v14.4s, v0.4s
	ldp	s0, s3, [x11]
	add	x11, x20, x10
	fmla	v22.4s, v11.4s, v12.s[0]
	ldp	q31, q8, [x11, #-16]
	scvtf	v4.4s, v5.4s
	ldur	q5, [x12, #-34]
	add	x11, x21, x10
	fmul	s0, s0, s29
	fmul	s3, s3, s27
	fmla	v20.4s, v14.4s, v2.s[0]
	sdot	v31.4s, v26.16b, v5.16b
	ldp	q10, q5, [x12]
	fmla	v18.4s, v13.4s, v15.s[0]
	fmla	v16.4s, v1.4s, v0.s[0]
	ldur	q0, [x13, #-18]
	sdot	v8.4s, v25.16b, v10.16b
	ldp	q9, q10, [x11, #-16]
	add	x11, x26, x9
	fmla	v17.4s, v4.4s, v3.s[0]
	ldp	q3, q4, [x11]
	ldur	q2, [x11, #-18]
	sdot	v9.4s, v26.16b, v24.16b
	ldur	q24, [x12, #-18]
	add	x12, x3, x10
	ldp	q11, q12, [x12, #-16]
	sdot	v8.4s, v28.16b, v5.16b
	add	x12, x28, x9
	sdot	v31.4s, v30.16b, v24.16b
	add	x9, x9, #68
	sdot	v9.4s, v30.16b, v0.16b
	ldp	q1, q0, [x13]
	sdot	v12.4s, v25.16b, v3.16b
	sdot	v10.4s, v25.16b, v1.16b
	ldur	q1, [x11, #-34]
	add	x11, x4, x10
	ldp	q5, q3, [x11, #-16]
	add	x11, x25, x8
	sdot	v11.4s, v26.16b, v1.16b
	ldur	q1, [x12, #-34]
	sdot	v12.4s, v28.16b, v4.16b
	add	x10, x10, #32
	sdot	v5.4s, v26.16b, v1.16b
	sdot	v10.4s, v28.16b, v0.16b
	ldp	s0, s24, [x1, #-4]
	sdot	v11.4s, v30.16b, v2.16b
	ldp	q1, q2, [x12]
	fmul	s24, s24, s27
	fmul	s0, s0, s29
	sdot	v3.4s, v25.16b, v1.16b
	ldur	q1, [x12, #-18]
	add	x12, x29, x8
	ldp	s4, s25, [x11, #-4]
	add	x11, x27, x8
	sdot	v5.4s, v30.16b, v1.16b
	scvtf	v30.4s, v8.4s
	scvtf	v8.4s, v10.4s
	scvtf	v10.4s, v12.4s
	add	x8, x8, #8
	sdot	v3.4s, v28.16b, v2.16b
	ldp	s26, s2, [x11, #-4]
	ldp	s1, s28, [x12, #-4]
	fmul	s25, s25, s27
	fmul	s4, s4, s29
	fmla	v7.4s, v30.4s, v24.s[0]
	fmul	s26, s26, s29
	fmul	s2, s2, s27
	scvtf	v5.4s, v5.4s
	fmul	s1, s1, s29
	scvtf	v29.4s, v31.4s
	scvtf	v31.4s, v9.4s
	fmul	s27, s28, s27
	ldr	q28, [sp, #48]                  // 16-byte Folded Reload
	scvtf	v9.4s, v11.4s
	scvtf	v3.4s, v3.4s
	fmla	v6.4s, v8.4s, v25.s[0]
	ldp	q25, q24, [sp, #64]             // 32-byte Folded Reload
	ldr	x11, [sp, #40]                  // 8-byte Folded Reload
	fmla	v28.4s, v29.4s, v0.s[0]
	fmla	v24.4s, v31.4s, v4.s[0]
	ldp	q4, q0, [sp, #112]              // 32-byte Folded Reload
	fmla	v25.4s, v10.4s, v2.s[0]
	ldr	q2, [sp, #96]                   // 16-byte Folded Reload
	cmp	x30, x11
	fmla	v4.4s, v9.4s, v26.s[0]
	fmla	v0.4s, v5.4s, v1.s[0]
	fmla	v2.4s, v3.4s, v27.s[0]
	b.lo	.LBB5_2
.LBB5_3:
	faddp	v21.4s, v21.4s, v21.4s
	faddp	v23.4s, v23.4s, v23.4s
	ldr	x8, [sp, #8]                    // 8-byte Folded Reload
	faddp	v19.4s, v19.4s, v19.4s
	faddp	v22.4s, v22.4s, v22.4s
	faddp	v18.4s, v18.4s, v18.4s
	faddp	v20.4s, v20.4s, v20.4s
	ldp	x20, x19, [sp, #288]            // 16-byte Folded Reload
	faddp	v16.4s, v16.4s, v16.4s
	faddp	v17.4s, v17.4s, v17.4s
	faddp	v5.4s, v28.4s, v28.4s
	faddp	v7.4s, v7.4s, v7.4s
	ldp	x22, x21, [sp, #272]            // 16-byte Folded Reload
	faddp	v3.4s, v24.4s, v24.4s
	faddp	v6.4s, v6.4s, v6.4s
	faddp	v1.4s, v4.4s, v4.4s
	faddp	v4.4s, v25.4s, v25.4s
	ldp	x24, x23, [sp, #256]            // 16-byte Folded Reload
	faddp	v0.4s, v0.4s, v0.4s
	faddp	v2.4s, v2.4s, v2.4s
	faddp	s21, v21.2s
	faddp	s23, v23.2s
	ldp	x26, x25, [sp, #240]            // 16-byte Folded Reload
	faddp	s19, v19.2s
	faddp	s22, v22.2s
	faddp	s18, v18.2s
	faddp	s20, v20.2s
	ldp	x28, x27, [sp, #224]            // 16-byte Folded Reload
	faddp	s16, v16.2s
	faddp	s17, v17.2s
	faddp	s5, v5.2s
	faddp	s7, v7.2s
	ldp	x29, x30, [sp, #208]            // 16-byte Folded Reload
	faddp	s3, v3.2s
	faddp	s6, v6.2s
	faddp	s1, v1.2s
	faddp	s4, v4.2s
	ldp	d9, d8, [sp, #192]              // 16-byte Folded Reload
	faddp	s0, v0.2s
	faddp	s2, v2.2s
	fadd	s21, s21, s23
	fadd	s19, s19, s22
	ldp	d11, d10, [sp, #176]            // 16-byte Folded Reload
	fadd	s18, s18, s20
	fadd	s16, s16, s17
	fadd	s5, s5, s7
	fadd	s3, s3, s6
	ldp	d13, d12, [sp, #160]            // 16-byte Folded Reload
	fadd	s1, s1, s4
	fadd	s0, s0, s2
	ldp	d15, d14, [sp, #144]            // 16-byte Folded Reload
	stp	s21, s19, [x8]
	stp	s18, s16, [x8, #8]
	stp	s5, s3, [x8, #16]
	stp	s1, s0, [x8, #24]
	add	sp, sp, #304
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w20
	.cfi_restore w21
	.cfi_restore w22
	.cfi_restore w23
	.cfi_restore w24
	.cfi_restore w25
	.cfi_restore w26
	.cfi_restore w27
	.cfi_restore w28
	.cfi_restore w30
	.cfi_restore w29
	.cfi_restore b8
	.cfi_restore b9
	.cfi_restore b10
	.cfi_restore b11
	.cfi_restore b12
	.cfi_restore b13
	.cfi_restore b14
	.cfi_restore b15
	ret
.Lfunc_end5:
	.size	dot_k8, .Lfunc_end5-dot_k8
	.cfi_endproc
                                        // -- End function
	.globl	dot_k16                         // -- Begin function dot_k16
	.p2align	2
	.type	dot_k16,@function
dot_k16:                                // @dot_k16
	.cfi_startproc
// %bb.0:
	stp	d15, d14, [sp, #-160]!          // 16-byte Folded Spill
	.cfi_def_cfa_offset 160
	stp	d13, d12, [sp, #16]             // 16-byte Folded Spill
	stp	d11, d10, [sp, #32]             // 16-byte Folded Spill
	stp	d9, d8, [sp, #48]               // 16-byte Folded Spill
	stp	x29, x30, [sp, #64]             // 16-byte Folded Spill
	stp	x28, x27, [sp, #80]             // 16-byte Folded Spill
	stp	x26, x25, [sp, #96]             // 16-byte Folded Spill
	stp	x24, x23, [sp, #112]            // 16-byte Folded Spill
	stp	x22, x21, [sp, #128]            // 16-byte Folded Spill
	stp	x20, x19, [sp, #144]            // 16-byte Folded Spill
	.cfi_offset w19, -8
	.cfi_offset w20, -16
	.cfi_offset w21, -24
	.cfi_offset w22, -32
	.cfi_offset w23, -40
	.cfi_offset w24, -48
	.cfi_offset w25, -56
	.cfi_offset w26, -64
	.cfi_offset w27, -72
	.cfi_offset w28, -80
	.cfi_offset w30, -88
	.cfi_offset w29, -96
	.cfi_offset b8, -104
	.cfi_offset b9, -112
	.cfi_offset b10, -120
	.cfi_offset b11, -128
	.cfi_offset b12, -136
	.cfi_offset b13, -144
	.cfi_offset b14, -152
	.cfi_offset b15, -160
	sub	sp, sp, #608
	.cfi_def_cfa_offset 768
	movi	v22.2d, #0000000000000000
	movi	v21.2d, #0000000000000000
	cmp	w0, #2
	movi	v24.2d, #0000000000000000
	movi	v27.2d, #0000000000000000
	str	x1, [sp, #16]                   // 8-byte Folded Spill
	movi	v0.2d, #0000000000000000
	movi	v8.2d, #0000000000000000
	movi	v10.2d, #0000000000000000
	movi	v12.2d, #0000000000000000
	movi	v15.2d, #0000000000000000
	movi	v26.2d, #0000000000000000
	movi	v28.2d, #0000000000000000
	movi	v29.2d, #0000000000000000
	movi	v31.2d, #0000000000000000
	movi	v9.2d, #0000000000000000
	movi	v11.2d, #0000000000000000
	movi	v13.2d, #0000000000000000
	stp	q0, q0, [sp, #336]              // 32-byte Folded Spill
	movi	v14.2d, #0000000000000000
	str	q0, [sp, #576]                  // 16-byte Folded Spill
	str	q0, [sp, #464]                  // 16-byte Folded Spill
	stp	q0, q0, [sp, #368]              // 32-byte Folded Spill
	stp	q0, q0, [sp, #400]              // 32-byte Folded Spill
	stp	q0, q0, [sp, #432]              // 32-byte Folded Spill
	stp	q0, q0, [sp, #480]              // 32-byte Folded Spill
	stp	q0, q0, [sp, #512]              // 32-byte Folded Spill
	stp	q0, q0, [sp, #544]              // 32-byte Folded Spill
	b.lt	.LBB6_3
// %bb.1:
	mov	w10, w0
	ldp	x13, x12, [x4]
	str	x10, [sp, #232]                 // 8-byte Folded Spill
	ldp	x10, x11, [x3]
	ldp	x15, x14, [x4, #16]
	mov	x8, xzr
	stp	x12, x13, [sp, #216]            // 16-byte Folded Spill
	mov	x9, xzr
	mov	w30, #16                        // =0x10
	ldp	x12, x13, [x3, #16]
	add	x10, x10, #36
	str	x10, [sp, #192]                 // 8-byte Folded Spill
	ldr	x10, [x4, #32]
	stp	x14, x15, [sp, #200]            // 16-byte Folded Spill
	ldp	x14, x16, [x3, #32]
	add	x12, x12, #36
	str	x10, [sp, #184]                 // 8-byte Folded Spill
	add	x15, x2, #20
	str	x12, [sp, #160]                 // 8-byte Folded Spill
	ldp	x10, x12, [x4, #40]
	add	x14, x14, #36
	add	x16, x16, #36
	str	q0, [sp, #336]                  // 16-byte Folded Spill
	str	x10, [sp, #176]                 // 8-byte Folded Spill
	add	x10, x11, #36
	str	x12, [sp, #152]                 // 8-byte Folded Spill
	ldr	x12, [x4, #56]
	str	x10, [sp, #168]                 // 8-byte Folded Spill
	ldp	x10, x11, [x3, #48]
	str	x12, [sp, #144]                 // 8-byte Folded Spill
	add	x12, x13, #36
	stp	x14, x12, [sp, #128]            // 16-byte Folded Spill
	ldp	x12, x13, [x3, #64]
	ldp	x14, x17, [x5, #64]
	add	x10, x10, #36
	stp	x10, x16, [sp, #112]            // 16-byte Folded Spill
	add	x10, x11, #36
	add	x11, x12, #36
	str	x10, [sp, #104]                 // 8-byte Folded Spill
	add	x10, x14, #4
	stp	x10, x11, [sp, #88]             // 16-byte Folded Spill
	add	x11, x13, #36
	add	x10, x17, #4
	stp	x10, x11, [sp, #72]             // 16-byte Folded Spill
	ldp	x11, x10, [x4, #64]
	ldp	x16, x20, [x3, #80]
	stp	q0, q0, [sp, #368]              // 32-byte Folded Spill
	ldp	x22, x24, [x3, #96]
	stp	q0, q0, [sp, #400]              // 32-byte Folded Spill
	stp	x10, x11, [sp, #56]             // 16-byte Folded Spill
	ldp	x11, x10, [x4, #80]
	ldp	x25, x27, [x3, #112]
	add	x13, x16, #36
	ldp	x3, x21, [x5, #80]
	add	x20, x20, #36
	ldp	x23, x26, [x5, #96]
	add	x22, x22, #36
	ldp	x28, x29, [x5, #112]
	add	x24, x24, #36
	stp	x10, x11, [sp, #40]             // 16-byte Folded Spill
	add	x21, x21, #4
	add	x25, x25, #36
	ldp	x11, x10, [x4, #96]
	add	x23, x23, #4
	ldp	x12, x4, [x4, #112]
	add	x27, x27, #36
	ldp	x14, x16, [x5]
	stp	q0, q0, [sp, #432]              // 32-byte Folded Spill
	ldp	x17, x0, [x5, #16]
	stp	x10, x11, [sp, #24]             // 16-byte Folded Spill
	stp	q0, q0, [sp, #480]              // 32-byte Folded Spill
	ldp	x2, x6, [x5, #32]
	stp	q0, q0, [sp, #512]              // 32-byte Folded Spill
	ldp	x7, x19, [x5, #48]
	add	x5, x3, #4
	add	x3, x26, #4
	add	x26, x28, #4
	add	x28, x29, #4
	mov	w29, #1                         // =0x1
	stp	q0, q0, [sp, #544]              // 32-byte Folded Spill
	str	q0, [sp, #576]                  // 16-byte Folded Spill
	str	q0, [sp, #464]                  // 16-byte Folded Spill
	str	q0, [sp, #352]                  // 16-byte Folded Spill
.LBB6_2:                                // =>This Inner Loop Header: Depth=1
	movi	v2.16b, #15
	ldr	x10, [sp, #224]                 // 8-byte Folded Reload
	ldr	x11, [sp, #192]                 // 8-byte Folded Reload
	ldur	q0, [x15, #-18]
	ldr	q1, [x15]
	add	x29, x29, #2
	add	x10, x10, x30
	add	x1, x11, x9
	ldr	x11, [sp, #216]                 // 8-byte Folded Reload
	ldp	q16, q17, [x10, #-16]
	ldr	x10, [sp, #168]                 // 8-byte Folded Reload
	and	v5.16b, v0.16b, v2.16b
	add	x11, x11, x30
	ldur	q3, [x1, #-34]
	and	v2.16b, v1.16b, v2.16b
	str	q22, [sp, #592]                 // 16-byte Folded Spill
	ldur	h6, [x15, #-20]
	stp	q29, q27, [sp, #256]            // 32-byte Folded Spill
	add	x10, x10, x9
	ushr	v4.16b, v0.16b, #4
	stp	q24, q21, [sp, #304]            // 32-byte Folded Spill
	ldp	q20, q21, [x1]
	ldp	q18, q22, [x11, #-16]
	ldur	q19, [x10, #-34]
	sdot	v16.4s, v5.16b, v3.16b
	fcvt	s0, h6
	ldur	h7, [x15, #-2]
	sdot	v17.4s, v2.16b, v20.16b
	ldp	q20, q6, [x10]
	sdot	v18.4s, v5.16b, v19.16b
	ldur	q19, [x1, #-18]
	ushr	v3.16b, v1.16b, #4
	ldur	q23, [x10, #-18]
	add	x10, x14, x8
	fcvt	s29, h7
	sdot	v16.4s, v4.16b, v19.16b
	sdot	v22.4s, v2.16b, v20.16b
	fmov	s1, s0
	ldp	s7, s19, [x10]
	add	x10, x16, x8
	sdot	v17.4s, v3.16b, v21.16b
	sdot	v18.4s, v4.16b, v23.16b
	ldr	x11, [sp, #208]                 // 8-byte Folded Reload
	ldp	s21, s23, [x10]
	ldr	x1, [sp, #160]                  // 8-byte Folded Reload
	fmul	s7, s7, s0
	sdot	v22.4s, v3.16b, v6.16b
	scvtf	v6.4s, v16.4s
	fmul	s19, s19, s29
	add	x11, x11, x30
	add	x1, x1, x9
	fmul	s21, s21, s0
	ldr	q0, [sp, #400]                  // 16-byte Folded Reload
	scvtf	v16.4s, v17.4s
	scvtf	v17.4s, v18.4s
	ldp	q18, q24, [x11, #-16]
	fmla	v0.4s, v6.4s, v7.s[0]
	ldur	q20, [x1, #-34]
	scvtf	v22.4s, v22.4s
	ldr	x11, [sp, #200]                 // 8-byte Folded Reload
	add	x10, x17, x8
	sdot	v18.4s, v5.16b, v20.16b
	fmul	s20, s23, s29
	add	x15, x15, #36
	ldp	q25, q23, [x1]
	add	x11, x11, x30
	str	q0, [sp, #400]                  // 16-byte Folded Spill
	ldp	q30, q0, [sp, #336]             // 32-byte Folded Reload
	fmla	v0.4s, v16.4s, v19.s[0]
	sdot	v24.4s, v2.16b, v25.16b
	ldur	q25, [x1, #-18]
	ldr	x1, [sp, #136]                  // 8-byte Folded Reload
	ldp	s6, s19, [x10]
	sdot	v18.4s, v4.16b, v25.16b
	ldr	x10, [sp, #184]                 // 8-byte Folded Reload
	add	x1, x1, x9
	str	q0, [sp, #352]                  // 16-byte Folded Spill
	ldr	q0, [sp, #432]                  // 16-byte Folded Reload
	sdot	v24.4s, v3.16b, v23.16b
	ldur	q7, [x1, #-34]
	add	x10, x10, x30
	fmla	v0.4s, v17.4s, v21.s[0]
	scvtf	v17.4s, v18.4s
	fmul	s21, s6, s1
	ldp	q18, q23, [x1]
	ldur	q6, [x1, #-18]
	str	q0, [sp, #432]                  // 16-byte Folded Spill
	ldr	q0, [sp, #368]                  // 16-byte Folded Reload
	fmla	v26.4s, v17.4s, v21.s[0]
	fmla	v0.4s, v22.4s, v20.s[0]
	ldp	q16, q20, [x11, #-16]
	scvtf	v22.4s, v24.4s
	ldr	x11, [sp, #128]                 // 8-byte Folded Reload
	str	q26, [sp, #288]                 // 16-byte Folded Spill
	sdot	v16.4s, v5.16b, v7.16b
	sdot	v20.4s, v2.16b, v18.16b
	fmul	s18, s19, s29
	str	q0, [sp, #368]                  // 16-byte Folded Spill
	add	x11, x11, x9
	ldr	q0, [sp, #384]                  // 16-byte Folded Reload
	ldur	q19, [x11, #-34]
	ldur	q21, [x11, #-18]
	sdot	v16.4s, v4.16b, v6.16b
	ldp	q7, q6, [x10, #-16]
	add	x10, x0, x8
	fmla	v0.4s, v22.4s, v18.s[0]
	sdot	v20.4s, v3.16b, v23.16b
	ldp	q24, q23, [x11]
	sdot	v7.4s, v5.16b, v19.16b
	ldp	s19, s17, [x10]
	scvtf	v18.4s, v16.4s
	ldr	q16, [sp, #480]                 // 16-byte Folded Reload
	add	x10, x2, x8
	str	q0, [sp, #384]                  // 16-byte Folded Spill
	sdot	v6.4s, v2.16b, v24.16b
	fmul	s0, s19, s1
	fmov	s19, s1
	scvtf	v1.4s, v20.4s
	fmul	s17, s17, s29
	sdot	v7.4s, v4.16b, v21.16b
	ldp	s20, s21, [x10]
	ldr	x10, [sp, #176]                 // 8-byte Folded Reload
	ldp	x1, x11, [sp, #112]             // 16-byte Folded Reload
	sdot	v6.4s, v3.16b, v23.16b
	fmla	v16.4s, v18.4s, v0.s[0]
	str	q1, [sp, #240]                  // 16-byte Folded Spill
	ldr	q0, [sp, #416]                  // 16-byte Folded Reload
	add	x10, x10, x30
	scvtf	v27.4s, v7.4s
	fmul	s20, s20, s19
	add	x11, x11, x9
	ldp	q23, q24, [x10, #-16]
	ldur	q22, [x11, #-34]
	mov	v1.16b, v14.16b
	mov	v14.16b, v13.16b
	str	q16, [sp, #480]                 // 16-byte Folded Spill
	ldr	q16, [sp, #240]                 // 16-byte Folded Reload
	mov	v13.16b, v11.16b
	mov	v11.16b, v9.16b
	mov	v9.16b, v31.16b
	mov	v31.16b, v28.16b
	fmla	v0.4s, v16.4s, v17.s[0]
	ldp	q25, q28, [x11]
	sdot	v23.4s, v5.16b, v22.16b
	ldr	x10, [sp, #152]                 // 8-byte Folded Reload
	scvtf	v6.4s, v6.4s
	fmul	s21, s21, s29
	add	x1, x1, x9
	sdot	v24.4s, v2.16b, v25.16b
	ldur	q25, [x11, #-18]
	add	x10, x10, x30
	str	q0, [sp, #416]                  // 16-byte Folded Spill
	ldr	q0, [sp, #512]                  // 16-byte Folded Reload
	ldur	q26, [x1, #-34]
	ldp	q22, q7, [x10, #-16]
	sdot	v23.4s, v4.16b, v25.16b
	fmla	v0.4s, v27.4s, v20.s[0]
	add	x10, x6, x8
	ldur	q25, [x1, #-18]
	ldp	s16, s17, [x10]
	sdot	v24.4s, v3.16b, v28.16b
	sdot	v22.4s, v5.16b, v26.16b
	ldp	q26, q18, [x1]
	ldr	x11, [sp, #144]                 // 8-byte Folded Reload
	ldr	x1, [sp, #104]                  // 8-byte Folded Reload
	mov	v28.16b, v31.16b
	str	q0, [sp, #512]                  // 16-byte Folded Spill
	ldr	q0, [sp, #448]                  // 16-byte Folded Reload
	fmul	s16, s16, s19
	sdot	v7.4s, v2.16b, v26.16b
	add	x11, x11, x30
	mov	v31.16b, v9.16b
	fmla	v0.4s, v6.4s, v21.s[0]
	scvtf	v6.4s, v23.4s
	sdot	v22.4s, v4.16b, v25.16b
	mov	v9.16b, v11.16b
	mov	v11.16b, v13.16b
	mov	v13.16b, v14.16b
	mov	v14.16b, v1.16b
	fmov	s1, s19
	scvtf	v19.4s, v24.4s
	fmul	s17, s17, s29
	add	x1, x1, x9
	sdot	v7.4s, v3.16b, v18.16b
	str	q0, [sp, #448]                  // 16-byte Folded Spill
	ldr	q0, [sp, #544]                  // 16-byte Folded Reload
	scvtf	v18.4s, v22.4s
	ldp	q23, q24, [x11, #-16]
	ldur	q22, [x1, #-34]
	fmla	v0.4s, v6.4s, v16.s[0]
	add	x10, x7, x8
	ldr	x11, [sp, #96]                  // 8-byte Folded Reload
	ldp	s20, s21, [x10]
	ldr	x10, [sp, #64]                  // 8-byte Folded Reload
	sdot	v23.4s, v5.16b, v22.16b
	ldp	q25, q6, [x1]
	ldur	q16, [x1, #-18]
	add	x10, x10, x30
	add	x11, x11, x9
	str	q0, [sp, #544]                  // 16-byte Folded Spill
	ldr	q0, [sp, #464]                  // 16-byte Folded Reload
	fmul	s20, s20, s1
	sdot	v24.4s, v2.16b, v25.16b
	ldur	q22, [x11, #-34]
	fmla	v0.4s, v19.4s, v17.s[0]
	sdot	v23.4s, v4.16b, v16.16b
	fmul	s19, s21, s29
	ldp	q25, q16, [x10, #-16]
	add	x10, x19, x8
	sdot	v24.4s, v3.16b, v6.16b
	ldp	q6, q21, [x11]
	str	q0, [sp, #464]                  // 16-byte Folded Spill
	ldr	q0, [sp, #560]                  // 16-byte Folded Reload
	sdot	v25.4s, v5.16b, v22.16b
	scvtf	v22.4s, v23.4s
	fmla	v0.4s, v18.4s, v20.s[0]
	ldp	s17, s20, [x10]
	ldp	x1, x10, [sp, #80]              // 16-byte Folded Reload
	scvtf	v18.4s, v7.4s
	ldur	q7, [x11, #-18]
	sdot	v16.4s, v2.16b, v6.16b
	ldr	x11, [sp, #56]                  // 8-byte Folded Reload
	fmul	s23, s17, s1
	scvtf	v24.4s, v24.4s
	fmul	s20, s20, s29
	add	x10, x10, x8
	sdot	v25.4s, v4.16b, v7.16b
	add	x11, x11, x30
	ldp	s7, s17, [x10, #-4]
	str	q0, [sp, #560]                  // 16-byte Folded Spill
	add	x1, x1, x9
	ldr	q0, [sp, #496]                  // 16-byte Folded Reload
	sdot	v16.4s, v3.16b, v21.16b
	ldur	q21, [x1, #-34]
	ldr	x10, [sp, #48]                  // 8-byte Folded Reload
	fmla	v15.4s, v22.4s, v23.s[0]
	fmul	s26, s7, s1
	ldp	q6, q7, [x11, #-16]
	fmla	v0.4s, v18.4s, v19.s[0]
	ldur	q18, [x1, #-18]
	add	x10, x10, x30
	add	x11, x13, x9
	scvtf	v25.4s, v25.4s
	scvtf	v16.4s, v16.4s
	sdot	v6.4s, v5.16b, v21.16b
	ldp	q21, q19, [x1]
	ldr	x1, [sp, #72]                   // 8-byte Folded Reload
	fmul	s17, s17, s29
	str	q0, [sp, #496]                  // 16-byte Folded Spill
	ldr	q0, [sp, #528]                  // 16-byte Folded Reload
	sdot	v7.4s, v2.16b, v21.16b
	add	x1, x1, x8
	fmla	v12.4s, v25.4s, v26.s[0]
	sdot	v6.4s, v4.16b, v18.16b
	ldp	q18, q22, [x10, #-16]
	fmla	v0.4s, v24.4s, v20.s[0]
	ldur	q20, [x11, #-34]
	ldr	x10, [sp, #40]                  // 8-byte Folded Reload
	ldur	q25, [x11, #-18]
	sdot	v18.4s, v5.16b, v20.16b
	ldp	q20, q23, [x11]
	sdot	v7.4s, v3.16b, v19.16b
	ldp	s19, s21, [x1, #-4]
	add	x10, x10, x30
	add	x1, x20, x9
	scvtf	v6.4s, v6.4s
	sdot	v22.4s, v2.16b, v20.16b
	ldp	q24, q26, [x10, #-16]
	ldur	q20, [x1, #-34]
	fmul	s19, s19, s1
	sdot	v18.4s, v4.16b, v25.16b
	str	q0, [sp, #528]                  // 16-byte Folded Spill
	ldr	q0, [sp, #576]                  // 16-byte Folded Reload
	add	x10, x5, x8
	sdot	v24.4s, v5.16b, v20.16b
	fmul	s20, s21, s29
	scvtf	v7.4s, v7.4s
	sdot	v22.4s, v3.16b, v23.16b
	ldp	q21, q25, [x1]
	fmla	v0.4s, v16.4s, v17.s[0]
	fmla	v10.4s, v6.4s, v19.s[0]
	scvtf	v17.4s, v18.4s
	ldp	s16, s6, [x10, #-4]
	add	x10, x21, x8
	sdot	v26.4s, v2.16b, v21.16b
	ldur	q23, [x1, #-18]
	fmla	v14.4s, v7.4s, v20.s[0]
	scvtf	v18.4s, v22.4s
	ldp	s21, s22, [x10, #-4]
	ldr	x10, [sp, #32]                  // 8-byte Folded Reload
	fmul	s19, s6, s29
	add	x11, x22, x9
	sdot	v24.4s, v4.16b, v23.16b
	fmul	s16, s16, s1
	ldur	q23, [x11, #-34]
	add	x10, x10, x30
	sdot	v26.4s, v3.16b, v25.16b
	fmul	s21, s21, s1
	ldp	q6, q7, [x10, #-16]
	ldr	x10, [sp, #24]                  // 8-byte Folded Reload
	fmul	s22, s22, s29
	fmla	v13.4s, v18.4s, v19.s[0]
	add	x1, x25, x9
	scvtf	v20.4s, v24.4s
	fmla	v8.4s, v17.4s, v16.s[0]
	ldur	q17, [x11, #-18]
	sdot	v6.4s, v5.16b, v23.16b
	scvtf	v25.4s, v26.4s
	add	x10, x10, x30
	ldp	q24, q23, [x11]
	add	x11, x24, x9
	ldur	q18, [x11, #-34]
	str	q0, [sp, #576]                  // 16-byte Folded Spill
	fmov	s0, s1
	fmla	v30.4s, v20.4s, v21.s[0]
	ldur	q20, [x11, #-18]
	ldr	q26, [sp, #288]                 // 16-byte Folded Reload
	sdot	v6.4s, v4.16b, v17.16b
	ldp	q16, q17, [x10, #-16]
	sdot	v7.4s, v2.16b, v24.16b
	fmla	v11.4s, v25.4s, v22.s[0]
	add	x10, x12, x30
	ldp	q21, q22, [x11]
	add	x11, x27, x9
	sdot	v16.4s, v5.16b, v18.16b
	ldp	q18, q19, [x10, #-16]
	add	x10, x4, x30
	add	x30, x30, #32
	add	x9, x9, #68
	ldp	q24, q25, [x10, #-16]
	sdot	v7.4s, v3.16b, v23.16b
	ldur	q23, [x1, #-34]
	sdot	v17.4s, v2.16b, v21.16b
	ldur	q21, [x11, #-34]
	sdot	v16.4s, v4.16b, v20.16b
	add	x10, x23, x8
	str	q30, [sp, #336]                 // 16-byte Folded Spill
	sdot	v18.4s, v5.16b, v23.16b
	sdot	v24.4s, v5.16b, v21.16b
	ldp	q23, q5, [x1]
	ldp	q21, q20, [x11]
	sdot	v17.4s, v3.16b, v22.16b
	ldur	q22, [x11, #-18]
	add	x11, x28, x8
	scvtf	v16.4s, v16.4s
	sdot	v19.4s, v2.16b, v23.16b
	ldur	q23, [x1, #-18]
	sdot	v25.4s, v2.16b, v21.16b
	ldp	s2, s21, [x10, #-4]
	add	x10, x3, x8
	sdot	v18.4s, v4.16b, v23.16b
	sdot	v24.4s, v4.16b, v22.16b
	scvtf	v17.4s, v17.4s
	sdot	v19.4s, v3.16b, v5.16b
	ldp	s5, s23, [x10, #-4]
	add	x10, x26, x8
	sdot	v25.4s, v3.16b, v20.16b
	fmul	s2, s2, s1
	ldp	s3, s22, [x11, #-4]
	scvtf	v18.4s, v18.4s
	ldp	s4, s20, [x10, #-4]
	fmul	s5, s5, s1
	scvtf	v19.4s, v19.4s
	ldr	x10, [sp, #232]                 // 8-byte Folded Reload
	add	x8, x8, #8
	fmul	s0, s22, s29
	scvtf	v22.4s, v24.4s
	ldr	q24, [sp, #304]                 // 16-byte Folded Reload
	fmul	s4, s4, s1
	fmul	s1, s3, s1
	scvtf	v3.4s, v6.4s
	scvtf	v6.4s, v7.4s
	fmul	s7, s21, s29
	fmul	s21, s23, s29
	fmul	s20, s20, s29
	ldp	q29, q27, [sp, #256]            // 32-byte Folded Reload
	scvtf	v23.4s, v25.4s
	fmla	v24.4s, v16.4s, v5.s[0]
	cmp	x29, x10
	fmla	v27.4s, v3.4s, v2.s[0]
	ldr	q2, [sp, #592]                  // 16-byte Folded Reload
	fmla	v31.4s, v17.4s, v21.s[0]
	ldr	q21, [sp, #320]                 // 16-byte Folded Reload
	fmla	v9.4s, v6.4s, v7.s[0]
	fmla	v29.4s, v19.4s, v20.s[0]
	fmla	v2.4s, v22.4s, v1.s[0]
	fmla	v28.4s, v23.4s, v0.s[0]
	fmla	v21.4s, v18.4s, v4.s[0]
	str	q2, [sp, #592]                  // 16-byte Folded Spill
	ldr	q22, [sp, #592]                 // 16-byte Folded Reload
	b.lo	.LBB6_2
.LBB6_3:
	ldp	q5, q0, [sp, #384]              // 32-byte Folded Reload
	faddp	v4.4s, v26.4s, v26.4s
	ldp	q1, q3, [sp, #352]              // 32-byte Folded Reload
	faddp	v22.4s, v22.4s, v22.4s
	ldp	q7, q2, [sp, #416]              // 32-byte Folded Reload
	ldr	q17, [sp, #448]                 // 16-byte Folded Reload
	ldp	q19, q6, [sp, #464]             // 32-byte Folded Reload
	faddp	v0.4s, v0.4s, v0.4s
	faddp	v1.4s, v1.4s, v1.4s
	faddp	v3.4s, v3.4s, v3.4s
	faddp	v5.4s, v5.4s, v5.4s
	faddp	v2.4s, v2.4s, v2.4s
	ldp	q23, q16, [sp, #496]            // 32-byte Folded Reload
	ldp	q18, q20, [sp, #544]            // 32-byte Folded Reload
	faddp	v6.4s, v6.4s, v6.4s
	faddp	v7.4s, v7.4s, v7.4s
	faddp	s0, v0.2s
	faddp	s4, v4.2s
	faddp	s1, v1.2s
	faddp	s3, v3.2s
	faddp	s5, v5.2s
	faddp	s2, v2.2s
	faddp	v18.4s, v18.4s, v18.4s
	faddp	v20.4s, v20.4s, v20.4s
	faddp	v25.4s, v23.4s, v23.4s
	ldr	q26, [sp, #528]                 // 16-byte Folded Reload
	faddp	v16.4s, v16.4s, v16.4s
	faddp	v17.4s, v17.4s, v17.4s
	faddp	v19.4s, v19.4s, v19.4s
	faddp	s6, v6.2s
	faddp	s7, v7.2s
	faddp	v23.4s, v15.4s, v15.4s
	faddp	v26.4s, v26.4s, v26.4s
	fadd	s0, s0, s1
	fadd	s2, s2, s3
	faddp	s3, v18.2s
	fadd	s4, s4, s5
	faddp	s5, v20.2s
	ldr	x8, [sp, #16]                   // 8-byte Folded Reload
	faddp	s18, v25.2s
	faddp	s1, v16.2s
	faddp	s16, v17.2s
	faddp	s17, v19.2s
	fadd	s6, s6, s7
	faddp	s7, v23.2s
	stp	s0, s2, [x8]
	faddp	s19, v26.2s
	faddp	v20.4s, v21.4s, v21.4s
	faddp	v21.4s, v29.4s, v29.4s
	faddp	v23.4s, v28.4s, v28.4s
	fadd	s2, s5, s18
	ldr	q5, [sp, #576]                  // 16-byte Folded Reload
	fadd	s1, s1, s16
	stp	s4, s6, [x8, #8]
	fadd	s0, s3, s17
	faddp	v4.4s, v12.4s, v12.4s
	fadd	s3, s7, s19
	faddp	v5.4s, v5.4s, v5.4s
	faddp	v6.4s, v8.4s, v8.4s
	faddp	v7.4s, v11.4s, v11.4s
	faddp	v16.4s, v27.4s, v27.4s
	faddp	v17.4s, v9.4s, v9.4s
	faddp	v18.4s, v24.4s, v24.4s
	faddp	v19.4s, v31.4s, v31.4s
	stp	s1, s0, [x8, #16]
	faddp	v0.4s, v10.4s, v10.4s
	faddp	v1.4s, v14.4s, v14.4s
	stp	s2, s3, [x8, #24]
	faddp	s3, v4.2s
	faddp	s4, v5.2s
	ldr	q5, [sp, #336]                  // 16-byte Folded Reload
	faddp	v2.4s, v13.4s, v13.4s
	faddp	s6, v6.2s
	faddp	s7, v7.2s
	faddp	v5.4s, v5.4s, v5.4s
	faddp	s0, v0.2s
	faddp	s1, v1.2s
	fadd	s3, s3, s4
	faddp	s4, v16.2s
	faddp	s16, v17.2s
	faddp	s2, v2.2s
	faddp	s17, v19.2s
	faddp	s19, v23.2s
	faddp	s5, v5.2s
	fadd	s0, s0, s1
	faddp	s1, v18.2s
	faddp	s18, v21.2s
	fadd	s4, s4, s16
	fadd	s2, s6, s2
	faddp	s6, v20.2s
	stp	s3, s0, [x8, #32]
	fadd	s5, s5, s7
	faddp	s7, v22.2s
	fadd	s0, s1, s17
	fadd	s1, s6, s18
	stp	s2, s5, [x8, #40]
	fadd	s2, s7, s19
	stp	s4, s0, [x8, #48]
	stp	s1, s2, [x8, #56]
	add	sp, sp, #608
	.cfi_def_cfa_offset 160
	ldp	x20, x19, [sp, #144]            // 16-byte Folded Reload
	ldp	x22, x21, [sp, #128]            // 16-byte Folded Reload
	ldp	x24, x23, [sp, #112]            // 16-byte Folded Reload
	ldp	x26, x25, [sp, #96]             // 16-byte Folded Reload
	ldp	x28, x27, [sp, #80]             // 16-byte Folded Reload
	ldp	x29, x30, [sp, #64]             // 16-byte Folded Reload
	ldp	d9, d8, [sp, #48]               // 16-byte Folded Reload
	ldp	d11, d10, [sp, #32]             // 16-byte Folded Reload
	ldp	d13, d12, [sp, #16]             // 16-byte Folded Reload
	ldp	d15, d14, [sp], #160            // 16-byte Folded Reload
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w20
	.cfi_restore w21
	.cfi_restore w22
	.cfi_restore w23
	.cfi_restore w24
	.cfi_restore w25
	.cfi_restore w26
	.cfi_restore w27
	.cfi_restore w28
	.cfi_restore w30
	.cfi_restore w29
	.cfi_restore b8
	.cfi_restore b9
	.cfi_restore b10
	.cfi_restore b11
	.cfi_restore b12
	.cfi_restore b13
	.cfi_restore b14
	.cfi_restore b15
	ret
.Lfunc_end6:
	.size	dot_k16, .Lfunc_end6-dot_k16
	.cfi_endproc
                                        // -- End function
	.globl	dot_r2k1                        // -- Begin function dot_r2k1
	.p2align	2
	.type	dot_r2k1,@function
dot_r2k1:                               // @dot_r2k1
	.cfi_startproc
// %bb.0:
	movi	v0.2d, #0000000000000000
	movi	v1.2d, #0000000000000000
	cmp	w0, #2
	movi	v3.2d, #0000000000000000
	movi	v2.2d, #0000000000000000
	b.lt	.LBB7_3
// %bb.1:
	movi	v4.16b, #15
	ldr	x12, [x4]
	ldr	x9, [x5]
	ldr	x10, [x6]
	mov	x8, xzr
	mov	w11, w0
	add	x12, x12, #36
	mov	w13, #1                         // =0x1
.LBB7_2:                                // =>This Inner Loop Header: Depth=1
	and	x14, x8, #0xfffffff8
	ldur	q7, [x2, #2]
	ldur	q16, [x2, #20]
	add	x14, x9, x14, lsl #2
	ldur	q25, [x12, #-34]
	ldr	h17, [x2]
	and	v20.16b, v7.16b, v4.16b
	and	v21.16b, v16.16b, v4.16b
	ushr	v7.16b, v7.16b, #4
	ldp	q6, q5, [x14]
	add	x14, x2, x3
	ldur	q19, [x14, #2]
	ldur	q22, [x14, #20]
	ushr	v16.16b, v16.16b, #4
	ldp	q29, q30, [x12]
	ldr	h18, [x2, #18]
	mov	v28.16b, v6.16b
	and	v24.16b, v19.16b, v4.16b
	and	v27.16b, v22.16b, v4.16b
	ushr	v19.16b, v19.16b, #4
	ldr	h23, [x14]
	ldur	q26, [x12, #-18]
	fcvt	s17, h17
	fcvt	s18, h18
	add	x13, x13, #2
	sdot	v28.4s, v20.16b, v25.16b
	mov	v20.16b, v5.16b
	sdot	v6.4s, v24.16b, v25.16b
	sdot	v5.4s, v27.16b, v29.16b
	fcvt	s23, h23
	cmp	x13, x11
	add	x2, x2, #36
	add	x12, x12, #68
	sdot	v20.4s, v21.16b, v29.16b
	ushr	v21.16b, v22.16b, #4
	ldr	h22, [x14, #18]
	sdot	v28.4s, v7.16b, v26.16b
	add	x14, x10, x8
	sdot	v6.4s, v19.16b, v26.16b
	fcvt	s7, h22
	add	x8, x8, #8
	sdot	v5.4s, v21.16b, v30.16b
	sdot	v20.4s, v16.16b, v30.16b
	ldp	s16, s19, [x14]
	scvtf	v21.4s, v28.4s
	scvtf	v6.4s, v6.4s
	fmul	s17, s16, s17
	fmul	s18, s19, s18
	scvtf	v5.4s, v5.4s
	scvtf	v20.4s, v20.4s
	fmul	s16, s16, s23
	fmul	s7, s19, s7
	fmla	v3.4s, v21.4s, v17.s[0]
	fmla	v0.4s, v20.4s, v18.s[0]
	fmla	v2.4s, v6.4s, v16.s[0]
	fmla	v1.4s, v5.4s, v7.s[0]
	b.lo	.LBB7_2
.LBB7_3:
	faddp	v3.4s, v3.4s, v3.4s
	faddp	v0.4s, v0.4s, v0.4s
	faddp	v2.4s, v2.4s, v2.4s
	faddp	v1.4s, v1.4s, v1.4s
	faddp	s3, v3.2s
	faddp	s0, v0.2s
	faddp	s2, v2.2s
	faddp	s1, v1.2s
	fadd	s0, s3, s0
	fadd	s1, s2, s1
	str	s0, [x1]
	str	s1, [x1, #64]
	ret
.Lfunc_end7:
	.size	dot_r2k1, .Lfunc_end7-dot_r2k1
	.cfi_endproc
                                        // -- End function
	.globl	dot_r2k2                        // -- Begin function dot_r2k2
	.p2align	2
	.type	dot_r2k2,@function
dot_r2k2:                               // @dot_r2k2
	.cfi_startproc
// %bb.0:
	movi	v1.2d, #0000000000000000
	movi	v4.2d, #0000000000000000
	cmp	w0, #2
	movi	v2.2d, #0000000000000000
	movi	v0.2d, #0000000000000000
	movi	v7.2d, #0000000000000000
	movi	v6.2d, #0000000000000000
	movi	v5.2d, #0000000000000000
	movi	v3.2d, #0000000000000000
	b.lt	.LBB8_4
// %bb.1:
	stp	d15, d14, [sp, #-64]!           // 16-byte Folded Spill
	.cfi_def_cfa_offset 64
	stp	d13, d12, [sp, #16]             // 16-byte Folded Spill
	stp	d11, d10, [sp, #32]             // 16-byte Folded Spill
	stp	d9, d8, [sp, #48]               // 16-byte Folded Spill
	.cfi_offset b8, -8
	.cfi_offset b9, -16
	.cfi_offset b10, -24
	.cfi_offset b11, -32
	.cfi_offset b12, -40
	.cfi_offset b13, -48
	.cfi_offset b14, -56
	.cfi_offset b15, -64
	ldp	x14, x15, [x4]
	movi	v1.2d, #0000000000000000
	movi	v16.16b, #15
	movi	v4.2d, #0000000000000000
	movi	v2.2d, #0000000000000000
	movi	v0.2d, #0000000000000000
	movi	v7.2d, #0000000000000000
	mov	x8, xzr
	movi	v6.2d, #0000000000000000
	movi	v5.2d, #0000000000000000
	mov	w9, w0
	movi	v3.2d, #0000000000000000
	ldp	x10, x16, [x6]
	ldp	x11, x12, [x5]
	add	x13, x2, #18
	add	x14, x14, #36
	add	x15, x15, #36
	mov	w17, #1                         // =0x1
	add	x16, x16, #4
.LBB8_2:                                // =>This Inner Loop Header: Depth=1
	lsl	x0, x8, #2
	ldur	q18, [x13, #-16]
	ldur	q19, [x13, #2]
	ldur	h23, [x13, #-18]
	ldr	h24, [x13]
	add	x17, x17, #2
	and	x2, x0, #0x3ffffffe0
	and	v31.16b, v18.16b, v16.16b
	ldur	q11, [x14, #-34]
	add	x0, x11, x2
	add	x2, x12, x2
	ushr	v21.16b, v18.16b, #4
	ldp	q20, q17, [x0]
	add	x0, x13, x3
	ldur	q25, [x0, #-16]
	ldp	q10, q9, [x2]
	ldur	q30, [x0, #2]
	and	v29.16b, v19.16b, v16.16b
	ushr	v22.16b, v19.16b, #4
	and	v26.16b, v25.16b, v16.16b
	mov	v28.16b, v20.16b
	fcvt	s19, h23
	fcvt	s18, h24
	ushr	v23.16b, v25.16b, #4
	and	v24.16b, v30.16b, v16.16b
	ldp	q12, q25, [x14]
	mov	v13.16b, v17.16b
	sdot	v28.4s, v31.16b, v11.16b
	sdot	v20.4s, v26.16b, v11.16b
	mov	v11.16b, v10.16b
	ldur	q14, [x15, #-34]
	ldur	q27, [x14, #-18]
	ushr	v30.16b, v30.16b, #4
	sdot	v13.4s, v29.16b, v12.16b
	sdot	v17.4s, v24.16b, v12.16b
	ldur	h8, [x0, #-18]
	sdot	v11.4s, v31.16b, v14.16b
	mov	v31.16b, v9.16b
	sdot	v10.4s, v26.16b, v14.16b
	ldp	q15, q12, [x15]
	sdot	v28.4s, v21.16b, v27.16b
	sdot	v20.4s, v23.16b, v27.16b
	ldur	q27, [x15, #-18]
	fcvt	s8, h8
	sdot	v13.4s, v22.16b, v25.16b
	sdot	v17.4s, v30.16b, v25.16b
	cmp	x17, x9
	sdot	v31.4s, v29.16b, v15.16b
	sdot	v9.4s, v24.16b, v15.16b
	ldr	h29, [x0]
	add	x0, x10, x8
	sdot	v11.4s, v21.16b, v27.16b
	sdot	v10.4s, v23.16b, v27.16b
	fcvt	s29, h29
	ldp	s26, s14, [x0]
	add	x0, x16, x8
	scvtf	v24.4s, v28.4s
	scvtf	v25.4s, v13.4s
	sdot	v31.4s, v22.16b, v12.16b
	sdot	v9.4s, v30.16b, v12.16b
	scvtf	v20.4s, v20.4s
	ldp	s21, s23, [x0, #-4]
	fmul	s28, s26, s19
	fmul	s13, s14, s18
	fmul	s22, s26, s8
	scvtf	v17.4s, v17.4s
	fmul	s26, s14, s29
	scvtf	v27.4s, v11.4s
	add	x8, x8, #8
	fmul	s19, s21, s19
	scvtf	v30.4s, v31.4s
	fmul	s18, s23, s18
	scvtf	v31.4s, v10.4s
	fmul	s21, s21, s8
	scvtf	v8.4s, v9.4s
	fmul	s23, s23, s29
	fmla	v7.4s, v24.4s, v28.s[0]
	add	x13, x13, #36
	fmla	v1.4s, v25.4s, v13.s[0]
	fmla	v5.4s, v20.4s, v22.s[0]
	add	x14, x14, #68
	fmla	v2.4s, v17.4s, v26.s[0]
	fmla	v6.4s, v27.4s, v19.s[0]
	add	x15, x15, #68
	fmla	v4.4s, v30.4s, v18.s[0]
	fmla	v3.4s, v31.4s, v21.s[0]
	fmla	v0.4s, v8.4s, v23.s[0]
	b.lo	.LBB8_2
// %bb.3:
	ldp	d9, d8, [sp, #48]               // 16-byte Folded Reload
	ldp	d11, d10, [sp, #32]             // 16-byte Folded Reload
	ldp	d13, d12, [sp, #16]             // 16-byte Folded Reload
	ldp	d15, d14, [sp], #64             // 16-byte Folded Reload
	.cfi_def_cfa_offset 0
	.cfi_restore b8
	.cfi_restore b9
	.cfi_restore b10
	.cfi_restore b11
	.cfi_restore b12
	.cfi_restore b13
	.cfi_restore b14
	.cfi_restore b15
.LBB8_4:
	faddp	v7.4s, v7.4s, v7.4s
	faddp	v1.4s, v1.4s, v1.4s
	faddp	v6.4s, v6.4s, v6.4s
	faddp	v4.4s, v4.4s, v4.4s
	faddp	v5.4s, v5.4s, v5.4s
	faddp	v2.4s, v2.4s, v2.4s
	faddp	v3.4s, v3.4s, v3.4s
	faddp	v0.4s, v0.4s, v0.4s
	faddp	s7, v7.2s
	faddp	s1, v1.2s
	faddp	s6, v6.2s
	faddp	s4, v4.2s
	faddp	s5, v5.2s
	faddp	s2, v2.2s
	faddp	s3, v3.2s
	faddp	s0, v0.2s
	fadd	s1, s7, s1
	fadd	s4, s6, s4
	fadd	s2, s5, s2
	fadd	s0, s3, s0
	stp	s1, s4, [x1]
	stp	s2, s0, [x1, #64]
	ret
.Lfunc_end8:
	.size	dot_r2k2, .Lfunc_end8-dot_r2k2
	.cfi_endproc
                                        // -- End function
	.globl	dot_r2k4                        // -- Begin function dot_r2k4
	.p2align	2
	.type	dot_r2k4,@function
dot_r2k4:                               // @dot_r2k4
	.cfi_startproc
// %bb.0:
	sub	sp, sp, #288
	.cfi_def_cfa_offset 288
	stp	d15, d14, [sp, #192]            // 16-byte Folded Spill
	stp	d13, d12, [sp, #208]            // 16-byte Folded Spill
	stp	d11, d10, [sp, #224]            // 16-byte Folded Spill
	stp	d9, d8, [sp, #240]              // 16-byte Folded Spill
	str	x29, [sp, #256]                 // 8-byte Folded Spill
	stp	x20, x19, [sp, #272]            // 16-byte Folded Spill
	.cfi_offset w19, -8
	.cfi_offset w20, -16
	.cfi_offset w29, -32
	.cfi_offset b8, -40
	.cfi_offset b9, -48
	.cfi_offset b10, -56
	.cfi_offset b11, -64
	.cfi_offset b12, -72
	.cfi_offset b13, -80
	.cfi_offset b14, -88
	.cfi_offset b15, -96
	movi	v0.2d, #0000000000000000
	movi	v17.2d, #0000000000000000
	cmp	w0, #2
	movi	v5.2d, #0000000000000000
	movi	v26.2d, #0000000000000000
	movi	v24.2d, #0000000000000000
	movi	v23.2d, #0000000000000000
	movi	v22.2d, #0000000000000000
	movi	v21.2d, #0000000000000000
	movi	v20.2d, #0000000000000000
	movi	v28.2d, #0000000000000000
	movi	v25.2d, #0000000000000000
	stp	q0, q0, [sp, #96]               // 32-byte Folded Spill
	stp	q0, q0, [sp, #144]              // 32-byte Folded Spill
	str	q0, [sp, #176]                  // 16-byte Folded Spill
	str	q0, [sp, #128]                  // 16-byte Folded Spill
	b.lt	.LBB9_3
// %bb.1:
	mov	w9, w0
	ldp	x16, x17, [x4]
	ldp	x10, x11, [x5]
	mov	x8, xzr
	ldp	x12, x0, [x6]
	add	x15, x2, #18
	ldp	x7, x19, [x4, #16]
	add	x16, x16, #36
	ldp	x13, x14, [x5, #16]
	add	x17, x17, #36
	ldp	x5, x4, [x6, #16]
	add	x0, x0, #4
	add	x6, x19, #36
	stp	q0, q0, [sp, #96]               // 32-byte Folded Spill
	stp	q0, q0, [sp, #144]              // 32-byte Folded Spill
	add	x2, x4, #4
	add	x4, x7, #36
	add	x5, x5, #4
	mov	w7, #1                          // =0x1
	str	q0, [sp, #176]                  // 16-byte Folded Spill
	str	q0, [sp, #128]                  // 16-byte Folded Spill
.LBB9_2:                                // =>This Inner Loop Header: Depth=1
	lsl	x19, x8, #2
	stp	q17, q5, [sp]                   // 32-byte Folded Spill
	movi	v5.16b, #15
	ldur	q1, [x15, #-16]
	stp	q28, q25, [sp, #32]             // 32-byte Folded Spill
	ldur	q3, [x15, #2]
	and	x19, x19, #0x3ffffffe0
	ldur	q4, [x16, #-34]
	stp	q26, q24, [sp, #64]             // 32-byte Folded Spill
	add	x20, x10, x19
	ushr	v29.16b, v1.16b, #4
	ldur	h24, [x15, #-18]
	ldp	q0, q2, [x20]
	add	x20, x15, x3
	ldur	q28, [x20, #-16]
	and	v11.16b, v1.16b, v5.16b
	ldur	q1, [x20, #2]
	and	v8.16b, v3.16b, v5.16b
	ushr	v27.16b, v3.16b, #4
	ldur	h3, [x20, #-18]
	mov	v14.16b, v0.16b
	and	v10.16b, v28.16b, v5.16b
	and	v9.16b, v1.16b, v5.16b
	ushr	v30.16b, v1.16b, #4
	ldp	q5, q1, [x16]
	mov	v13.16b, v2.16b
	ldr	h12, [x20]
	add	x20, x12, x8
	sdot	v14.4s, v11.16b, v4.16b
	fcvt	s26, h24
	ushr	v31.16b, v28.16b, #4
	ldp	s24, s15, [x20]
	add	x20, x11, x19
	fcvt	s28, h3
	ldur	q3, [x16, #-18]
	sdot	v13.4s, v8.16b, v5.16b
	ldp	q6, q17, [x20]
	ldr	h25, [x15]
	sdot	v14.4s, v29.16b, v3.16b
	sdot	v0.4s, v10.16b, v4.16b
	sdot	v2.4s, v9.16b, v5.16b
	ldp	q16, q18, [x17]
	fcvt	s25, h25
	mov	v5.16b, v6.16b
	mov	v7.16b, v17.16b
	ldur	q4, [x17, #-34]
	sdot	v13.4s, v27.16b, v1.16b
	fcvt	s12, h12
	add	x20, x0, x8
	sdot	v6.4s, v10.16b, v4.16b
	sdot	v0.4s, v31.16b, v3.16b
	sdot	v17.4s, v9.16b, v16.16b
	sdot	v5.4s, v11.16b, v4.16b
	sdot	v7.4s, v8.16b, v16.16b
	scvtf	v4.4s, v14.4s
	fmul	s16, s24, s26
	sdot	v2.4s, v30.16b, v1.16b
	ldur	q3, [x17, #-18]
	scvtf	v1.4s, v13.4s
	fmul	s13, s15, s25
	fmul	s14, s15, s12
	scvtf	v0.4s, v0.4s
	sdot	v17.4s, v30.16b, v18.16b
	sdot	v6.4s, v31.16b, v3.16b
	sdot	v7.4s, v27.16b, v18.16b
	fmul	s18, s24, s28
	sdot	v5.4s, v29.16b, v3.16b
	fmla	v23.4s, v4.4s, v16.s[0]
	ldr	q4, [sp, #96]                   // 16-byte Folded Reload
	scvtf	v2.4s, v2.4s
	ldp	s3, s24, [x20, #-4]
	add	x20, x13, x19
	fmla	v4.4s, v1.4s, v13.s[0]
	ldr	q1, [sp, #112]                  // 16-byte Folded Reload
	scvtf	v6.4s, v6.4s
	scvtf	v7.4s, v7.4s
	scvtf	v17.4s, v17.4s
	scvtf	v5.4s, v5.4s
	fmla	v1.4s, v0.4s, v18.s[0]
	ldr	q0, [sp, #144]                  // 16-byte Folded Reload
	fmul	s19, s24, s25
	fmul	s15, s3, s26
	fmul	s3, s3, s28
	add	x19, x14, x19
	fmla	v0.4s, v2.4s, v14.s[0]
	fmul	s24, s24, s12
	add	x7, x7, #2
	ldp	q13, q14, [x20]
	add	x20, x2, x8
	stp	q4, q1, [sp, #96]               // 32-byte Folded Spill
	ldur	q1, [x4, #-34]
	ldur	q4, [x6, #-34]
	fmla	v22.4s, v5.4s, v15.s[0]
	ldur	q5, [x4, #-18]
	add	x15, x15, #36
	str	q0, [sp, #144]                  // 16-byte Folded Spill
	ldr	q0, [sp, #160]                  // 16-byte Folded Reload
	mov	v15.16b, v13.16b
	sdot	v13.4s, v10.16b, v1.16b
	ldp	s16, s18, [x20, #-4]
	fmla	v0.4s, v7.4s, v19.s[0]
	add	x16, x16, #68
	cmp	x7, x9
	sdot	v15.4s, v11.16b, v1.16b
	add	x17, x17, #68
	fmul	s19, s16, s26
	fmul	s16, s16, s28
	sdot	v13.4s, v31.16b, v5.16b
	str	q0, [sp, #160]                  // 16-byte Folded Spill
	ldr	q0, [sp, #128]                  // 16-byte Folded Reload
	sdot	v15.4s, v29.16b, v5.16b
	fmla	v0.4s, v6.4s, v3.s[0]
	mov	v3.16b, v14.16b
	str	q0, [sp, #128]                  // 16-byte Folded Spill
	ldr	q0, [sp, #176]                  // 16-byte Folded Reload
	fmla	v0.4s, v17.4s, v24.s[0]
	ldp	q2, q24, [x4]
	scvtf	v17.4s, v15.4s
	add	x4, x4, #68
	sdot	v3.4s, v8.16b, v2.16b
	sdot	v14.4s, v9.16b, v2.16b
	str	q0, [sp, #176]                  // 16-byte Folded Spill
	ldp	q0, q1, [x19]
	add	x19, x5, x8
	add	x8, x8, #8
	mov	v2.16b, v0.16b
	sdot	v0.4s, v10.16b, v4.16b
	mov	v7.16b, v1.16b
	sdot	v3.4s, v27.16b, v24.16b
	sdot	v14.4s, v30.16b, v24.16b
	sdot	v2.4s, v11.16b, v4.16b
	ldp	q6, q4, [x6]
	scvtf	v3.4s, v3.4s
	sdot	v7.4s, v8.16b, v6.16b
	sdot	v1.4s, v9.16b, v6.16b
	ldur	q6, [x6, #-18]
	add	x6, x6, #68
	sdot	v2.4s, v29.16b, v6.16b
	sdot	v0.4s, v31.16b, v6.16b
	ldp	s5, s6, [x19, #-4]
	sdot	v7.4s, v27.16b, v4.16b
	sdot	v1.4s, v30.16b, v4.16b
	scvtf	v27.4s, v14.4s
	fmul	s4, s5, s26
	fmul	s5, s5, s28
	scvtf	v26.4s, v13.4s
	fmul	s24, s6, s25
	ldr	q28, [sp, #32]                  // 16-byte Folded Reload
	fmul	s25, s18, s25
	scvtf	v7.4s, v7.4s
	fmul	s6, s6, s12
	scvtf	v2.4s, v2.4s
	fmul	s18, s18, s12
	scvtf	v0.4s, v0.4s
	scvtf	v1.4s, v1.4s
	fmla	v21.4s, v17.4s, v4.s[0]
	fmla	v28.4s, v26.4s, v5.s[0]
	ldp	q17, q5, [sp]                   // 32-byte Folded Reload
	fmla	v17.4s, v3.4s, v24.s[0]
	ldp	q26, q24, [sp, #64]             // 32-byte Folded Reload
	fmla	v5.4s, v7.4s, v25.s[0]
	ldr	q25, [sp, #48]                  // 16-byte Folded Reload
	fmla	v20.4s, v2.4s, v19.s[0]
	fmla	v26.4s, v27.4s, v6.s[0]
	fmla	v25.4s, v0.4s, v16.s[0]
	fmla	v24.4s, v1.4s, v18.s[0]
	b.lo	.LBB9_2
.LBB9_3:
	ldr	q1, [sp, #96]                   // 16-byte Folded Reload
	ldr	q3, [sp, #160]                  // 16-byte Folded Reload
	faddp	v7.4s, v5.4s, v5.4s
	ldp	q5, q6, [sp, #112]              // 32-byte Folded Reload
	faddp	v0.4s, v23.4s, v23.4s
	faddp	v1.4s, v1.4s, v1.4s
	faddp	v2.4s, v22.4s, v22.4s
	faddp	v3.4s, v3.4s, v3.4s
	faddp	v4.4s, v21.4s, v21.4s
	faddp	v17.4s, v17.4s, v17.4s
	faddp	v19.4s, v20.4s, v20.4s
	faddp	v18.4s, v5.4s, v5.4s
	ldr	q5, [sp, #144]                  // 16-byte Folded Reload
	faddp	v16.4s, v6.4s, v6.4s
	ldr	q6, [sp, #176]                  // 16-byte Folded Reload
	faddp	s0, v0.2s
	faddp	v21.4s, v26.4s, v26.4s
	faddp	s1, v1.2s
	faddp	s2, v2.2s
	ldr	x29, [sp, #256]                 // 8-byte Folded Reload
	faddp	s3, v3.2s
	faddp	s4, v4.2s
	faddp	v5.4s, v5.4s, v5.4s
	faddp	s17, v17.2s
	ldp	x20, x19, [sp, #272]            // 16-byte Folded Reload
	faddp	v20.4s, v6.4s, v6.4s
	faddp	s19, v19.2s
	faddp	v6.4s, v28.4s, v28.4s
	faddp	s7, v7.2s
	ldp	d9, d8, [sp, #240]              // 16-byte Folded Reload
	faddp	v22.4s, v25.4s, v25.4s
	faddp	v23.4s, v24.4s, v24.4s
	fadd	s0, s0, s1
	faddp	s1, v18.2s
	ldp	d11, d10, [sp, #224]            // 16-byte Folded Reload
	faddp	s5, v5.2s
	fadd	s2, s2, s3
	faddp	s3, v16.2s
	faddp	s16, v20.2s
	ldp	d13, d12, [sp, #208]            // 16-byte Folded Reload
	fadd	s4, s4, s17
	faddp	s6, v6.2s
	faddp	s17, v21.2s
	fadd	s7, s19, s7
	ldp	d15, d14, [sp, #192]            // 16-byte Folded Reload
	faddp	s18, v22.2s
	faddp	s19, v23.2s
	stp	s0, s2, [x1]
	fadd	s1, s1, s5
	fadd	s0, s3, s16
	fadd	s2, s6, s17
	stp	s4, s7, [x1, #8]
	fadd	s3, s18, s19
	stp	s1, s0, [x1, #64]
	stp	s2, s3, [x1, #72]
	add	sp, sp, #288
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w20
	.cfi_restore w29
	.cfi_restore b8
	.cfi_restore b9
	.cfi_restore b10
	.cfi_restore b11
	.cfi_restore b12
	.cfi_restore b13
	.cfi_restore b14
	.cfi_restore b15
	ret
.Lfunc_end9:
	.size	dot_r2k4, .Lfunc_end9-dot_r2k4
	.cfi_endproc
                                        // -- End function
	.globl	e6_k1                           // -- Begin function e6_k1
	.p2align	2
	.type	e6_k1,@function
e6_k1:                                  // @e6_k1
	.cfi_startproc
// %bb.0:
	movi	v1.2d, #0000000000000000
	movi	v0.2d, #0000000000000000
	cmp	w0, #2
	b.lt	.LBB10_3
// %bb.1:
	movi	v2.16b, #15
	mov	x8, xzr
	mov	w9, w0
	add	x10, x1, #16
	add	x11, x5, #36
	mov	w12, #1                         // =0x1
.LBB10_2:                               // =>This Inner Loop Header: Depth=1
	and	x13, x8, #0xfffffff8
	ldp	q3, q4, [x10, #-16]
	add	x13, x6, x13, lsl #2
	ldur	q6, [x11, #-34]
	add	x14, x3, #11
	lsr	x15, x14, #3
	and	w16, w3, #0x7
	and	w14, w14, #0x7
	and	v5.16b, v3.16b, v2.16b
	ldp	q7, q17, [x13]
	and	v16.16b, v4.16b, v2.16b
	lsr	x13, x3, #3
	ushr	v3.16b, v3.16b, #4
	ushr	v4.16b, v4.16b, #4
	ldr	w15, [x2, x15]
	add	x12, x12, #2
	sdot	v7.4s, v5.16b, v6.16b
	ldp	q5, q6, [x11]
	ldr	w13, [x2, x13]
	lsr	w14, w15, w14
	add	x15, x7, x8
	add	x8, x8, #8
	cmp	x12, x9
	add	x10, x10, #32
	sdot	v17.4s, v16.16b, v5.16b
	ldur	q5, [x11, #-18]
	lsr	w13, w13, w16
	and	w14, w14, #0x7ff
	add	x11, x11, #68
	add	x3, x3, #22
	sdot	v7.4s, v3.16b, v5.16b
	and	w13, w13, #0x7ff
	ldr	s5, [x4, w13, uxtw #2]
	sdot	v17.4s, v4.16b, v6.16b
	ldp	s3, s4, [x15]
	ldr	s6, [x4, w14, uxtw #2]
	scvtf	v7.4s, v7.4s
	fmul	s3, s5, s3
	fmul	s4, s6, s4
	scvtf	v5.4s, v17.4s
	fmla	v0.4s, v7.4s, v3.s[0]
	fmla	v1.4s, v5.4s, v4.s[0]
	b.lo	.LBB10_2
.LBB10_3:
	faddp	v0.4s, v0.4s, v0.4s
	faddp	v1.4s, v1.4s, v1.4s
	faddp	s0, v0.2s
	faddp	s1, v1.2s
	fadd	s0, s0, s1
	ret
.Lfunc_end10:
	.size	e6_k1, .Lfunc_end10-e6_k1
	.cfi_endproc
                                        // -- End function
	.globl	e6b_k1                          // -- Begin function e6b_k1
	.p2align	2
	.type	e6b_k1,@function
e6b_k1:                                 // @e6b_k1
	.cfi_startproc
// %bb.0:
	cmp	w0, #1
	b.lt	.LBB11_4
// %bb.1:
	movi	v0.2d, #0000000000000000
	movi	v2.16b, #15
	mov	x8, xzr
	movi	v1.2d, #0000000000000000
	mov	x9, xzr
	mov	w10, w0
	add	x11, x2, #6
	add	x12, x4, #138
	add	x13, x1, #64
	mov	w14, #-24                       // =0xffffffe8
.LBB11_2:                               // =>This Inner Loop Header: Depth=1
	and	x15, x8, #0xffffffe0
	ldp	q3, q5, [x13, #-64]
	add	x17, x5, x15, lsl #2
	ldur	q16, [x12, #-136]
	ldur	q19, [x12, #-102]
	ldur	x16, [x11, #-6]
	ldur	q17, [x12, #-120]
	add	x15, x6, x8
	and	v18.16b, v3.16b, v2.16b
	ldp	q21, q4, [x17]
	and	v20.16b, v5.16b, v2.16b
	add	w17, w8, #8
	ushr	v3.16b, v3.16b, #4
	ldp	q6, q7, [x13, #-32]
	and	x17, x17, x14
	sdot	v21.4s, v18.16b, v16.16b
	ushr	v5.16b, v5.16b, #4
	ldur	q22, [x12, #-86]
	sdot	v4.4s, v20.16b, v19.16b
	add	x17, x5, x17, lsl #2
	ubfx	x1, x16, #11, #11
	and	x0, x16, #0x7ff
	and	v18.16b, v6.16b, v2.16b
	ldur	q16, [x12, #-68]
	ldr	s19, [x3, x0, lsl #2]
	ushr	v6.16b, v6.16b, #4
	ubfx	x0, x16, #22, #11
	sdot	v21.4s, v3.16b, v17.16b
	ldp	s17, s20, [x15]
	sdot	v4.4s, v5.16b, v22.16b
	ldp	q3, q5, [x17]
	ldr	s22, [x3, x1, lsl #2]
	add	w17, w8, #16
	ubfx	x1, x16, #33, #11
	fmul	s17, s19, s17
	and	x17, x17, #0xfffffff0
	add	w2, w8, #24
	sdot	v3.4s, v18.16b, v16.16b
	and	v16.16b, v7.16b, v2.16b
	fmul	s19, s22, s20
	scvtf	v20.4s, v21.4s
	ldur	q18, [x12, #-34]
	scvtf	v4.4s, v4.4s
	ushr	v7.16b, v7.16b, #4
	ldur	q21, [x12, #-52]
	add	x17, x5, x17, lsl #2
	sdot	v5.4s, v16.16b, v18.16b
	ldur	q16, [x12, #-18]
	and	x2, x2, #0xfffffff8
	sdot	v3.4s, v6.16b, v21.16b
	ldur	q21, [x12, #34]
	add	x2, x5, x2, lsl #2
	fmla	v0.4s, v20.4s, v17.s[0]
	ldp	q17, q18, [x13]
	fmla	v1.4s, v4.4s, v19.s[0]
	ldp	q6, q4, [x17]
	sdot	v5.4s, v7.16b, v16.16b
	ldp	q19, q20, [x12]
	and	v7.16b, v17.16b, v2.16b
	and	v16.16b, v18.16b, v2.16b
	scvtf	v3.4s, v3.4s
	ushr	v17.16b, v17.16b, #4
	ldr	w17, [x11]
	add	x9, x9, #8
	add	x8, x8, #32
	cmp	x9, x10
	sdot	v6.4s, v7.16b, v19.16b
	sdot	v4.4s, v16.16b, v21.16b
	ldr	s7, [x3, x0, lsl #2]
	ldp	s19, s16, [x15, #8]
	scvtf	v5.4s, v5.4s
	ubfx	x0, x16, #44, #11
	ldurh	w16, [x11, #3]
	add	x11, x11, #11
	fmul	s7, s7, s19
	ldr	s19, [x3, x1, lsl #2]
	sdot	v6.4s, v17.16b, v20.16b
	ushr	v17.16b, v18.16b, #4
	ldur	q18, [x12, #50]
	ldur	q20, [x12, #102]
	fmul	s16, s19, s16
	ubfx	x1, x17, #7, #11
	lsr	x16, x16, #3
	ubfx	x17, x17, #18, #11
	fmla	v0.4s, v3.4s, v7.s[0]
	ldp	q19, q3, [x13, #32]
	sdot	v4.4s, v17.16b, v18.16b
	ldp	q17, q18, [x2]
	fmla	v1.4s, v5.4s, v16.s[0]
	ldur	q7, [x12, #68]
	scvtf	v6.4s, v6.4s
	and	v5.16b, v19.16b, v2.16b
	and	v16.16b, v3.16b, v2.16b
	ushr	v3.16b, v3.16b, #4
	and	x16, x16, #0x1ffc
	add	x13, x13, #128
	scvtf	v4.4s, v4.4s
	sdot	v17.4s, v5.16b, v7.16b
	sdot	v18.4s, v16.16b, v20.16b
	ldr	s5, [x3, x0, lsl #2]
	ldp	s7, s20, [x15, #16]
	ldr	s16, [x3, x1, lsl #2]
	fmul	s5, s5, s7
	ushr	v7.16b, v19.16b, #4
	fmul	s16, s16, s20
	ldur	q19, [x12, #84]
	ldur	q20, [x12, #118]
	add	x12, x12, #272
	sdot	v17.4s, v7.16b, v19.16b
	sdot	v18.4s, v3.16b, v20.16b
	ldr	s3, [x3, x17, lsl #2]
	fmla	v0.4s, v6.4s, v5.s[0]
	ldp	s7, s6, [x15, #24]
	ldr	s5, [x3, x16]
	fmla	v1.4s, v4.4s, v16.s[0]
	fmul	s3, s3, s7
	scvtf	v4.4s, v17.4s
	scvtf	v7.4s, v18.4s
	fmul	s5, s5, s6
	fmla	v0.4s, v4.4s, v3.s[0]
	fmla	v1.4s, v7.4s, v5.s[0]
	b.lo	.LBB11_2
// %bb.3:
	faddp	v0.4s, v0.4s, v0.4s
	faddp	v1.4s, v1.4s, v1.4s
	faddp	s0, v0.2s
	faddp	s1, v1.2s
	fadd	s0, s0, s1
	ret
.LBB11_4:
	movi	v1.2d, #0000000000000000
	movi	v0.2d, #0000000000000000
	faddp	v0.4s, v0.4s, v0.4s
	faddp	v1.4s, v1.4s, v1.4s
	faddp	s0, v0.2s
	faddp	s1, v1.2s
	fadd	s0, s0, s1
	ret
.Lfunc_end11:
	.size	e6b_k1, .Lfunc_end11-e6b_k1
	.cfi_endproc
                                        // -- End function
	.ident	"Android (13624864, +pgo, -bolt, +lto, -mlgo, based on r530567e) clang version 19.0.1 (https://android.googlesource.com/toolchain/llvm-project 97a699bf4812a18fb657c2779f5296a4ab2694d2)"
	.section	".note.GNU-stack","",@progbits
