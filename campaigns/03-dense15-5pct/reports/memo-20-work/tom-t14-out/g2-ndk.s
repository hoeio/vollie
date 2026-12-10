	.text
	.file	"tom_t14_g2.c"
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
	.globl	g2_prep                         // -- Begin function g2_prep
	.p2align	2
	.type	g2_prep,@function
g2_prep:                                // @g2_prep
	.cfi_startproc
// %bb.0:
	cmp	w0, #1
	b.lt	.LBB10_3
// %bb.1:
	movi	v0.16b, #248
	mov	w8, w0
	add	x9, x3, #16
	add	x10, x1, #32
.LBB10_2:                               // =>This Inner Loop Header: Depth=1
	movi	v1.2d, #0000000000000000
	movi	v2.2d, #0000000000000000
	ldur	q4, [x10, #-32]
	ldp	q5, q3, [x10, #-16]
	subs	x8, x8, #1
	sdot	v1.4s, v4.16b, v0.16b
	sdot	v2.4s, v3.16b, v0.16b
	ldr	q4, [x10, #16]
	add	x10, x10, #64
	sdot	v1.4s, v5.16b, v0.16b
	sdot	v2.4s, v4.16b, v0.16b
	add	v3.4s, v2.4s, v1.4s
	stp	q1, q2, [x9, #-16]
	add	x9, x9, #32
	str	q3, [x2], #16
	b.ne	.LBB10_2
.LBB10_3:
	ret
.Lfunc_end10:
	.size	g2_prep, .Lfunc_end10-g2_prep
	.cfi_endproc
                                        // -- End function
	.globl	g2_k1                           // -- Begin function g2_k1
	.p2align	2
	.type	g2_k1,@function
g2_k1:                                  // @g2_k1
	.cfi_startproc
// %bb.0:
	movi	v0.2d, #0000000000000000
	movi	v2.2d, #0000000000000000
	ldr	x8, [sp]
	movi	v1.2d, #0000000000000000
	cmp	w0, #1
	b.le	.LBB11_3
// %bb.1:
	movi	v3.16b, #15
	mov	w9, w0
	add	x10, x2, #2
	add	x11, x8, #4
	add	x12, x6, #16
	add	x13, x5, #64
	add	x14, x1, #32
	mov	w15, #1                         // =0x1
.LBB11_2:                               // =>This Inner Loop Header: Depth=1
	ldp	q4, q6, [x14, #-32]
	add	x15, x15, #2
	ldp	q5, q7, [x14], #64
	ldp	q17, q22, [x13, #-64]
	cmp	x15, x9
	and	v16.16b, v4.16b, v3.16b
	ldp	q19, q20, [x12, #-16]
	and	v18.16b, v5.16b, v3.16b
	ushr	v4.16b, v4.16b, #4
	ushr	v5.16b, v5.16b, #4
	add	x12, x12, #32
	sdot	v19.4s, v16.16b, v17.16b
	ldp	q21, q16, [x13]
	sdot	v20.4s, v18.16b, v21.16b
	sdot	v19.4s, v4.16b, v22.16b
	and	v4.16b, v6.16b, v3.16b
	ushr	v6.16b, v6.16b, #4
	sdot	v20.4s, v5.16b, v16.16b
	ldp	q16, q18, [x13, #-32]
	and	v5.16b, v7.16b, v3.16b
	sdot	v19.4s, v4.16b, v16.16b
	ldp	q17, q4, [x13, #32]
	ldr	h16, [x10]
	add	x13, x13, #128
	sdot	v20.4s, v5.16b, v17.16b
	ushr	v5.16b, v7.16b, #4
	ldur	h7, [x10, #-2]
	sdot	v19.4s, v6.16b, v18.16b
	add	x10, x10, #4
	fcvt	s6, h7
	fcvt	s7, h16
	sdot	v20.4s, v5.16b, v4.16b
	ldp	s4, s5, [x11, #-4]
	scvtf	v16.4s, v19.4s
	add	x11, x11, #8
	fmul	s4, s4, s6
	fmul	s5, s5, s7
	scvtf	v6.4s, v20.4s
	fmla	v1.4s, v16.4s, v4.s[0]
	fmla	v2.4s, v6.4s, v5.s[0]
	b.lo	.LBB11_2
.LBB11_3:
	cmp	w4, #1
	b.lt	.LBB11_6
// %bb.4:
	movi	v0.2d, #0000000000000000
	movi	v3.16b, #15
	mov	w9, w4
	add	x10, x3, #8
.LBB11_5:                               // =>This Inner Loop Header: Depth=1
	ldursw	x11, [x10, #-8]
	subs	x9, x9, #1
	lsl	x12, x11, #5
	add	x14, x5, x11, lsl #6
	add	x13, x1, x12
	add	x12, x7, x12
	ldp	q4, q5, [x13]
	ldp	q7, q18, [x12]
	ldp	q16, q17, [x14]
	and	v6.16b, v4.16b, v3.16b
	ushr	v4.16b, v4.16b, #4
	sdot	v7.4s, v6.16b, v16.16b
	and	v6.16b, v5.16b, v3.16b
	ldp	q16, q19, [x14, #32]
	sdot	v18.4s, v6.16b, v16.16b
	sdot	v7.4s, v4.16b, v17.16b
	ushr	v4.16b, v5.16b, #4
	ldr	s5, [x8, x11, lsl #2]
	sdot	v18.4s, v4.16b, v19.16b
	scvtf	v4.4s, v7.4s
	ldp	s6, s7, [x10, #-4]
	add	x10, x10, #12
	fmul	s6, s6, s5
	fmul	s5, s5, s7
	fmla	v0.4s, v4.4s, v6.s[0]
	scvtf	v4.4s, v18.4s
	fmla	v0.4s, v4.4s, v5.s[0]
	b.ne	.LBB11_5
.LBB11_6:
	faddp	v1.4s, v1.4s, v1.4s
	faddp	v2.4s, v2.4s, v2.4s
	faddp	v0.4s, v0.4s, v0.4s
	faddp	s1, v1.2s
	faddp	s2, v2.2s
	faddp	s0, v0.2s
	fadd	s1, s1, s2
	fadd	s0, s1, s0
	ret
.Lfunc_end11:
	.size	g2_k1, .Lfunc_end11-g2_k1
	.cfi_endproc
                                        // -- End function
	.globl	g2_k2                           // -- Begin function g2_k2
	.p2align	2
	.type	g2_k2,@function
g2_k2:                                  // @g2_k2
	.cfi_startproc
// %bb.0:
	movi	v4.2d, #0000000000000000
	movi	v0.2d, #0000000000000000
	ldr	x8, [sp, #8]
	movi	v2.2d, #0000000000000000
	movi	v1.2d, #0000000000000000
	cmp	w0, #1
	movi	v3.2d, #0000000000000000
	b.le	.LBB12_3
// %bb.1:
	ldp	x13, x12, [x6]
	movi	v5.16b, #15
	ldp	x11, x10, [x7]
	mov	w9, w0
	ldp	x16, x14, [x8]
	add	x15, x2, #32
	add	x12, x12, #64
	add	x13, x13, #64
	add	x17, x3, #2
	add	x10, x10, #16
	add	x11, x11, #16
	mov	w0, #1                          // =0x1
	add	x14, x14, #4
	add	x16, x16, #4
.LBB12_2:                               // =>This Inner Loop Header: Depth=1
	ldp	q21, q17, [x15, #-32]
	add	x0, x0, #2
	ldp	q18, q16, [x15], #64
	ldp	q6, q7, [x11, #-16]
	add	x11, x11, #32
	and	v22.16b, v21.16b, v5.16b
	ldp	q23, q24, [x13, #-64]
	ldp	q19, q20, [x10, #-16]
	and	v25.16b, v18.16b, v5.16b
	ldp	q26, q27, [x12, #-64]
	ushr	v21.16b, v21.16b, #4
	sdot	v6.4s, v22.16b, v23.16b
	ushr	v18.16b, v18.16b, #4
	add	x10, x10, #32
	cmp	x0, x9
	sdot	v19.4s, v22.16b, v26.16b
	ldp	q23, q26, [x13]
	sdot	v6.4s, v21.16b, v24.16b
	and	v24.16b, v17.16b, v5.16b
	ushr	v17.16b, v17.16b, #4
	sdot	v7.4s, v25.16b, v23.16b
	ldp	q22, q23, [x12]
	sdot	v19.4s, v21.16b, v27.16b
	sdot	v20.4s, v25.16b, v22.16b
	ldp	q21, q25, [x13, #-32]
	sdot	v7.4s, v18.16b, v26.16b
	and	v26.16b, v16.16b, v5.16b
	ushr	v16.16b, v16.16b, #4
	ldur	h22, [x17, #-2]
	sdot	v6.4s, v24.16b, v21.16b
	sdot	v20.4s, v18.16b, v23.16b
	ldp	q18, q23, [x12, #-32]
	fcvt	s22, h22
	sdot	v19.4s, v24.16b, v18.16b
	ldp	q21, q18, [x13, #32]
	sdot	v6.4s, v17.16b, v25.16b
	add	x13, x13, #128
	sdot	v7.4s, v26.16b, v21.16b
	ldp	q24, q21, [x12, #32]
	sdot	v19.4s, v17.16b, v23.16b
	add	x12, x12, #128
	scvtf	v6.4s, v6.4s
	sdot	v20.4s, v26.16b, v24.16b
	ldr	h24, [x17]
	add	x17, x17, #4
	sdot	v7.4s, v16.16b, v18.16b
	ldp	s18, s25, [x16, #-4]
	fcvt	s24, h24
	scvtf	v19.4s, v19.4s
	add	x16, x16, #8
	sdot	v20.4s, v16.16b, v21.16b
	ldp	s16, s17, [x14, #-4]
	fmul	s18, s18, s22
	scvtf	v7.4s, v7.4s
	add	x14, x14, #8
	fmul	s21, s25, s24
	fmul	s16, s16, s22
	fmul	s17, s17, s24
	scvtf	v20.4s, v20.4s
	fmla	v2.4s, v6.4s, v18.s[0]
	fmla	v3.4s, v7.4s, v21.s[0]
	fmla	v0.4s, v19.4s, v16.s[0]
	fmla	v1.4s, v20.4s, v17.s[0]
	b.lo	.LBB12_2
.LBB12_3:
	movi	v5.2d, #0000000000000000
	cmp	w5, #1
	b.lt	.LBB12_8
// %bb.4:
	ldr	x10, [sp]
	movi	v4.16b, #15
	ldr	x11, [x6]
	ldr	x13, [x8]
	mov	w9, w5
	add	x14, x4, #8
	ldr	x12, [x10]
	mov	x15, x9
.LBB12_5:                               // =>This Inner Loop Header: Depth=1
	ldursw	x16, [x14, #-8]
	subs	x15, x15, #1
	lsl	x17, x16, #5
	add	x3, x11, x16, lsl #6
	add	x0, x2, x17
	add	x17, x12, x17
	ldp	q6, q7, [x0]
	ldp	q17, q20, [x17]
	ldp	q18, q19, [x3]
	and	v16.16b, v6.16b, v4.16b
	ushr	v6.16b, v6.16b, #4
	sdot	v17.4s, v16.16b, v18.16b
	and	v16.16b, v7.16b, v4.16b
	ldp	q18, q21, [x3, #32]
	sdot	v20.4s, v16.16b, v18.16b
	sdot	v17.4s, v6.16b, v19.16b
	ushr	v6.16b, v7.16b, #4
	ldr	s7, [x13, x16, lsl #2]
	sdot	v20.4s, v6.16b, v21.16b
	scvtf	v6.4s, v17.4s
	ldp	s16, s17, [x14, #-4]
	add	x14, x14, #12
	fmul	s16, s16, s7
	fmul	s7, s7, s17
	fmla	v5.4s, v6.4s, v16.s[0]
	scvtf	v6.4s, v20.4s
	fmla	v5.4s, v6.4s, v7.s[0]
	b.ne	.LBB12_5
// %bb.6:
	movi	v4.2d, #0000000000000000
	movi	v6.16b, #15
	ldr	x11, [x6, #8]
	ldr	x10, [x10, #8]
	ldr	x8, [x8, #8]
	add	x12, x4, #8
.LBB12_7:                               // =>This Inner Loop Header: Depth=1
	ldursw	x13, [x12, #-8]
	subs	x9, x9, #1
	lsl	x14, x13, #5
	add	x16, x11, x13, lsl #6
	add	x15, x2, x14
	add	x14, x10, x14
	ldp	q7, q16, [x15]
	ldp	q18, q21, [x14]
	ldp	q19, q20, [x16]
	and	v17.16b, v7.16b, v6.16b
	ushr	v7.16b, v7.16b, #4
	sdot	v18.4s, v17.16b, v19.16b
	and	v17.16b, v16.16b, v6.16b
	ldp	q19, q22, [x16, #32]
	sdot	v21.4s, v17.16b, v19.16b
	sdot	v18.4s, v7.16b, v20.16b
	ushr	v7.16b, v16.16b, #4
	ldr	s16, [x8, x13, lsl #2]
	sdot	v21.4s, v7.16b, v22.16b
	scvtf	v7.4s, v18.4s
	ldp	s17, s18, [x12, #-4]
	add	x12, x12, #12
	fmul	s17, s17, s16
	fmul	s16, s16, s18
	fmla	v4.4s, v7.4s, v17.s[0]
	scvtf	v7.4s, v21.4s
	fmla	v4.4s, v7.4s, v16.s[0]
	b.ne	.LBB12_7
.LBB12_8:
	faddp	v2.4s, v2.4s, v2.4s
	faddp	v3.4s, v3.4s, v3.4s
	faddp	v0.4s, v0.4s, v0.4s
	faddp	v1.4s, v1.4s, v1.4s
	faddp	v5.4s, v5.4s, v5.4s
	faddp	v4.4s, v4.4s, v4.4s
	faddp	s2, v2.2s
	faddp	s3, v3.2s
	faddp	s0, v0.2s
	faddp	s1, v1.2s
	faddp	s5, v5.2s
	fadd	s2, s2, s3
	faddp	s3, v4.2s
	fadd	s0, s0, s1
	fadd	s1, s2, s5
	fadd	s0, s0, s3
	stp	s1, s0, [x1]
	ret
.Lfunc_end12:
	.size	g2_k2, .Lfunc_end12-g2_k2
	.cfi_endproc
                                        // -- End function
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0                          // -- Begin function main
.LCPI13_0:
	.xword	0x3ee4f8b588e368f1              // double 1.0000000000000001E-5
.LCPI13_1:
	.xword	0x3e112e0be826d695              // double 1.0000000000000001E-9
	.text
	.globl	main
	.p2align	2
	.type	main,@function
main:                                   // @main
	.cfi_startproc
// %bb.0:
	stp	d11, d10, [sp, #-128]!          // 16-byte Folded Spill
	.cfi_def_cfa_offset 128
	stp	d9, d8, [sp, #16]               // 16-byte Folded Spill
	stp	x29, x30, [sp, #32]             // 16-byte Folded Spill
	stp	x28, x27, [sp, #48]             // 16-byte Folded Spill
	stp	x26, x25, [sp, #64]             // 16-byte Folded Spill
	stp	x24, x23, [sp, #80]             // 16-byte Folded Spill
	stp	x22, x21, [sp, #96]             // 16-byte Folded Spill
	stp	x20, x19, [sp, #112]            // 16-byte Folded Spill
	add	x29, sp, #32
	.cfi_def_cfa w29, 96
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
	.cfi_remember_state
	sub	sp, sp, #496
	cmp	w0, #1
	b.le	.LBB13_3
// %bb.1:
	mov	w21, w0
	ldr	x0, [x1, #8]
	mov	x19, x1
	bl	atoi
	cmp	w21, #2
	mov	w20, w0
	b.ne	.LBB13_123
// %bb.2:
	mov	w8, #200                        // =0xc8
	mov	w19, #10                        // =0xa
	b	.LBB13_4
.LBB13_3:
	mov	w8, #200                        // =0xc8
	mov	w19, #10                        // =0xa
	mov	w20, #448                       // =0x1c0
.LBB13_4:
	str	w8, [sp, #204]                  // 4-byte Folded Spill
.LBB13_5:
	mov	w8, #15                         // =0xf
	str	x8, [sp, #24]                   // 8-byte Folded Spill
.LBB13_6:
	sxtw	x21, w20
	add	x8, x21, w20, sxtw #3
	lsl	x0, x8, #8
	bl	malloc
	sbfiz	x8, x20, #11, #32
	mov	x22, x0
	mov	x0, x8
	bl	malloc
	sbfiz	x8, x20, #7, #32
	mov	x25, x0
	mov	x0, x8
	bl	malloc
	add	x8, x21, w20, sxtw #1
	mov	x26, x0
	lsl	x8, x8, #8
	mov	x0, x8
	bl	malloc
	mov	x27, x0
	mov	x0, x21
	mov	w1, #4                          // =0x4
	bl	calloc
	str	x0, [sp, #80]                   // 8-byte Folded Spill
	mov	x0, x21
	mov	w1, #4                          // =0x4
	str	x21, [sp, #208]                 // 8-byte Folded Spill
	bl	calloc
	adrp	x8, rs
	cmp	w20, #1
	stp	x26, x0, [sp, #144]             // 16-byte Folded Spill
	ldr	x24, [x8, :lo12:rs]
	str	x27, [sp, #256]                 // 8-byte Folded Spill
	str	x22, [sp, #120]                 // 8-byte Folded Spill
	str	x25, [sp, #136]                 // 8-byte Folded Spill
	b.lt	.LBB13_16
// %bb.7:
	mov	w12, #4719                      // =0x126f
	mov	w13, #50604                     // =0xc5ac
	movi	d0, #0000000000000000
	movk	w12, #14979, lsl #16
	movk	w13, #14119, lsl #16
	fmov	s1, #0.50000000
	fmov	s2, w12
	fmov	s3, w13
	mov	w10, #19923                     // =0x4dd3
	mov	x8, xzr
	mov	w23, wzr
	add	x9, x22, #8
	movk	w10, #4194, lsl #16
	mov	w11, #1000                      // =0x3e8
	mov	w12, #12                        // =0xc
	mov	x13, x26
	mov	x14, x22
	b	.LBB13_9
.LBB13_8:                               //   in Loop: Header=BB13_9 Depth=1
	ldr	x15, [sp, #208]                 // 8-byte Folded Reload
	add	x8, x8, #1
	add	x9, x9, #2304
	add	x14, x14, #2304
	add	x13, x13, #128
	cmp	x8, x15
	b.eq	.LBB13_15
.LBB13_9:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB13_10 Depth 2
                                        //     Child Loop BB13_13 Depth 2
	ldr	x17, [sp, #152]                 // 8-byte Folded Reload
	lsl	x16, x8, #11
	mov	x15, xzr
	mov	w30, w23
	str	w23, [x17, x8, lsl #2]
	mov	x17, x9
.LBB13_10:                              //   Parent Loop BB13_9 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	eor	x0, x24, x24, lsl #13
	mov	x23, x25
	eor	x0, x0, x0, lsr #7
	eor	x0, x0, x0, lsl #17
	eor	x1, x0, x0, lsl #13
	ubfx	x27, x0, #16, #32
	lsr	x0, x0, #16
	eor	x1, x1, x1, lsr #7
	umull	x27, w27, w10
	eor	x1, x1, x1, lsl #17
	lsr	x27, x27, #38
	eor	x2, x1, x1, lsl #13
	lsr	x1, x1, #16
	msub	w0, w27, w11, w0
	eor	x2, x2, x2, lsr #7
	sturb	w1, [x17, #-6]
	eor	x2, x2, x2, lsl #17
	ucvtf	s4, w0
	eor	x3, x2, x2, lsl #13
	lsr	x2, x2, #16
	eor	x3, x3, x3, lsr #7
	sturb	w2, [x17, #-5]
	fmadd	s4, s4, s3, s2
	eor	x3, x3, x3, lsl #17
	eor	x4, x3, x3, lsl #13
	lsr	x1, x3, #16
	fcvt	h4, s4
	eor	x4, x4, x4, lsr #7
	sturb	w1, [x17, #-4]
	eor	x4, x4, x4, lsl #17
	stur	h4, [x17, #-8]
	eor	x5, x4, x4, lsl #13
	lsr	x0, x4, #16
	eor	x5, x5, x5, lsr #7
	sturb	w0, [x17, #-3]
	eor	x5, x5, x5, lsl #17
	eor	x6, x5, x5, lsl #13
	lsr	x1, x5, #16
	eor	x6, x6, x6, lsr #7
	sturb	w1, [x17, #-2]
	eor	x6, x6, x6, lsl #17
	eor	x7, x6, x6, lsl #13
	lsr	x0, x6, #16
	eor	x7, x7, x7, lsr #7
	sturb	w0, [x17, #-1]
	eor	x7, x7, x7, lsl #17
	eor	x20, x7, x7, lsl #13
	lsr	x1, x7, #16
	eor	x20, x20, x20, lsr #7
	strb	w1, [x17]
	eor	x20, x20, x20, lsl #17
	eor	x21, x20, x20, lsl #13
	lsr	x0, x20, #16
	eor	x21, x21, x21, lsr #7
	strb	w0, [x17, #1]
	eor	x21, x21, x21, lsl #17
	eor	x22, x21, x21, lsl #13
	lsr	x1, x21, #16
	eor	x22, x22, x22, lsr #7
	strb	w1, [x17, #2]
	eor	x22, x22, x22, lsl #17
	eor	x24, x22, x22, lsl #13
	lsr	x0, x22, #16
	eor	x24, x24, x24, lsr #7
	strb	w0, [x17, #3]
	eor	x24, x24, x24, lsl #17
	eor	x25, x24, x24, lsl #13
	lsr	x1, x24, #16
	eor	x25, x25, x25, lsr #7
	strb	w1, [x17, #4]
	eor	x25, x25, x25, lsl #17
	eor	x26, x25, x25, lsl #13
	lsr	x0, x25, #16
	mov	x25, x23
	eor	x26, x26, x26, lsr #7
	strb	w0, [x17, #5]
	eor	x26, x26, x26, lsl #17
	eor	x28, x26, x26, lsl #13
	lsr	x1, x26, #16
	eor	x27, x28, x28, lsr #7
	strb	w1, [x17, #6]
	eor	x3, x27, x27, lsl #17
	eor	x2, x3, x3, lsl #13
	lsr	x0, x3, #16
	eor	x2, x2, x2, lsr #7
	strb	w0, [x17, #7]
	eor	x2, x2, x2, lsl #17
	eor	x4, x2, x2, lsl #13
	lsr	x1, x2, #16
	eor	x4, x4, x4, lsr #7
	strb	w1, [x17, #8]
	and	w1, w15, #0x7e0
	eor	x24, x4, x4, lsl #17
	lsr	x0, x24, #16
	strb	w0, [x17, #9]
	orr	x0, x16, x1
	and	w1, w15, #0x10
	add	x15, x15, #16
	add	x0, x23, x0
	ldur	q4, [x17, #-6]
	cmp	x15, #2048
	add	x17, x17, #18
	str	q4, [x0, w1, uxtw]
	b.ne	.LBB13_10
// %bb.11:                              //   in Loop: Header=BB13_9 Depth=1
	ldr	x26, [sp, #144]                 // 8-byte Folded Reload
	ldr	x27, [sp, #256]                 // 8-byte Folded Reload
	mov	x15, xzr
	ldr	x2, [sp, #80]                   // 8-byte Folded Reload
	mov	x16, x14
	mov	w23, w30
	b	.LBB13_13
.LBB13_12:                              //   in Loop: Header=BB13_13 Depth=2
	ldr	h4, [x16]
	ldr	h5, [x16, #18]
	nop
	smaddl	x17, w23, w12, x27
	lsl	x0, x8, #2
	add	w23, w23, #1
	str	h0, [x13, x15, lsl #1]
	fcvt	s4, h4
	fcvt	s5, h5
	str	w15, [x17]
	stp	s4, s5, [x17, #4]
	ldr	w17, [x2, x0]
	add	w17, w17, #1
	str	w17, [x2, x0]
	add	x15, x15, #1
	add	x16, x16, #36
	cmp	x15, #64
	b.eq	.LBB13_8
.LBB13_13:                              //   Parent Loop BB13_9 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	eor	x17, x24, x24, lsl #13
	eor	x17, x17, x17, lsr #7
	eor	x24, x17, x17, lsl #17
	ubfx	x17, x24, #16, #32
	lsr	x0, x24, #16
	umull	x17, w17, w10
	lsr	x17, x17, #38
	msub	w17, w17, w11, w0
	cmp	w17, w19
	b.lt	.LBB13_12
// %bb.14:                              //   in Loop: Header=BB13_13 Depth=2
	ldr	h4, [x16]
	ldr	h5, [x16, #18]
	fcvt	s4, h4
	fcvt	s5, h5
	fadd	s4, s4, s5
	fmul	s4, s4, s1
	fcvt	h4, s4
	str	h4, [x13, x15, lsl #1]
	add	x15, x15, #1
	add	x16, x16, #36
	cmp	x15, #64
	b.ne	.LBB13_13
	b	.LBB13_8
.LBB13_15:
	adrp	x25, rs
	str	x24, [x25, :lo12:rs]
	b	.LBB13_17
.LBB13_16:
	mov	w23, wzr
	adrp	x25, rs
.LBB13_17:
	mov	w0, #4352                       // =0x1100
	bl	malloc
	mov	x28, x0
	mov	w0, #2048                       // =0x800
	bl	malloc
	str	x0, [sp, #248]                  // 8-byte Folded Spill
	mov	w0, #512                        // =0x200
	bl	malloc
	str	x0, [sp, #240]                  // 8-byte Folded Spill
	mov	w0, #4096                       // =0x1000
	bl	malloc
	mov	x22, x0
	mov	w0, #1024                       // =0x400
	bl	malloc
	mov	x20, x0
	stur	x0, [x29, #-120]
	mov	w0, #2048                       // =0x800
	bl	malloc
	mov	x21, x0
	stur	x0, [x29, #-136]
	mov	w0, #256                        // =0x100
	bl	malloc
	mov	w12, #55050                     // =0xd70a
	mov	w10, #34079                     // =0x851f
	mov	w13, #32897                     // =0x8081
	movk	w12, #15395, lsl #16
	mov	x19, x0
	mov	x8, xzr
	fmov	s0, w12
	mov	w12, #4719                      // =0x126f
	add	x9, x28, #2
	movk	w12, #14979, lsl #16
	movk	w10, #20971, lsl #16
	mov	w11, #100                       // =0x64
	fmov	s1, w12
	mov	w12, #34                        // =0x22
	movk	w13, #32896, lsl #16
.LBB13_18:                              // =>This Loop Header: Depth=1
                                        //     Child Loop BB13_19 Depth 2
	eor	x15, x24, x24, lsl #13
	mov	x14, xzr
	eor	x15, x15, x15, lsr #7
	eor	x24, x15, x15, lsl #17
	ubfx	x15, x24, #16, #32
	lsr	x16, x24, #16
	umull	x15, w15, w10
	lsr	x15, x15, #37
	msub	w15, w15, w11, w16
	ucvtf	s2, w15
	mul	x15, x8, x12
	fmadd	s2, s2, s1, s0
	fcvt	h2, s2
	str	h2, [x28, x15]
.LBB13_19:                              //   Parent Loop BB13_18 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	eor	x15, x24, x24, lsl #13
	eor	x15, x15, x15, lsr #7
	eor	x24, x15, x15, lsl #17
	ubfx	x15, x24, #16, #32
	lsr	x16, x24, #16
	umull	x15, w15, w13
	lsr	x15, x15, #39
	add	w15, w16, w15
	sub	w15, w15, #127
	strb	w15, [x9, x14]
	add	x14, x14, #1
	cmp	x14, #32
	b.ne	.LBB13_19
// %bb.20:                              //   in Loop: Header=BB13_18 Depth=1
	add	x8, x8, #1
	add	x9, x9, #34
	cmp	x8, #128
	b.ne	.LBB13_18
// %bb.21:
	movi	v0.16b, #127
	mov	w9, #128                        // =0x80
	mov	x8, xzr
	strb	w9, [x28, #2]
	mov	w9, #2                          // =0x2
	str	x24, [x25, :lo12:rs]
	stur	q0, [x28, #36]
	stur	q0, [x28, #52]
.LBB13_22:                              // =>This Inner Loop Header: Depth=1
	add	x10, x28, x9
	add	x11, x22, x8
	add	x8, x8, #32
	ldp	q0, q1, [x10]
	cmp	x8, #1, lsl #12                 // =4096
	add	x9, x9, #34
	stp	q0, q1, [x11]
	b.ne	.LBB13_22
// %bb.23:
	mov	x8, xzr
	mov	x9, x28
.LBB13_24:                              // =>This Inner Loop Header: Depth=1
	ldr	h0, [x9]
	ldr	h1, [x9, #68]
	add	x10, x19, x8
	add	x8, x8, #8
	add	x9, x9, #136
	fcvt	s0, h0
	fcvt	s1, h1
	cmp	x8, #256
	stp	s0, s1, [x10]
	b.ne	.LBB13_24
// %bb.25:
	mov	w0, #64                         // =0x40
	mov	x1, x22
	mov	x2, x20
	mov	x3, x21
	bl	g2_prep
	ldp	x3, x2, [sp, #240]              // 16-byte Folded Reload
	mov	w0, #128                        // =0x80
	mov	x1, x28
	bl	prep
	mov	w0, #4352                       // =0x1100
	bl	malloc
	mov	x20, x0
	mov	w0, #2048                       // =0x800
	bl	malloc
	str	x0, [sp, #104]                  // 8-byte Folded Spill
	mov	w0, #512                        // =0x200
	bl	malloc
	str	x0, [sp, #96]                   // 8-byte Folded Spill
	mov	w0, #4096                       // =0x1000
	bl	malloc
	str	x0, [sp, #88]                   // 8-byte Folded Spill
	mov	w0, #1024                       // =0x400
	bl	malloc
	mov	x25, x0
	stur	x0, [x29, #-128]
	mov	w0, #2048                       // =0x800
	bl	malloc
	mov	x21, x0
	stur	x0, [x29, #-144]
	mov	w0, #256                        // =0x100
	bl	malloc
	mov	w12, #55050                     // =0xd70a
	mov	w10, #34079                     // =0x851f
	mov	w13, #32897                     // =0x8081
	movk	w12, #15395, lsl #16
	mov	x8, xzr
	add	x9, x20, #2
	fmov	s0, w12
	mov	w12, #4719                      // =0x126f
	movk	w10, #20971, lsl #16
	movk	w12, #14979, lsl #16
	mov	w11, #100                       // =0x64
	movk	w13, #32896, lsl #16
	fmov	s1, w12
	mov	w12, #34                        // =0x22
	str	x20, [sp, #112]                 // 8-byte Folded Spill
.LBB13_26:                              // =>This Loop Header: Depth=1
                                        //     Child Loop BB13_27 Depth 2
	eor	x15, x24, x24, lsl #13
	mov	x14, xzr
	eor	x15, x15, x15, lsr #7
	eor	x24, x15, x15, lsl #17
	ubfx	x15, x24, #16, #32
	lsr	x16, x24, #16
	umull	x15, w15, w10
	lsr	x15, x15, #37
	msub	w15, w15, w11, w16
	ldr	x16, [sp, #112]                 // 8-byte Folded Reload
	ucvtf	s2, w15
	mul	x15, x8, x12
	fmadd	s2, s2, s1, s0
	fcvt	h2, s2
	str	h2, [x16, x15]
.LBB13_27:                              //   Parent Loop BB13_26 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	eor	x15, x24, x24, lsl #13
	eor	x15, x15, x15, lsr #7
	eor	x24, x15, x15, lsl #17
	ubfx	x15, x24, #16, #32
	lsr	x16, x24, #16
	umull	x15, w15, w13
	lsr	x15, x15, #39
	add	w15, w16, w15
	sub	w15, w15, #127
	strb	w15, [x9, x14]
	add	x14, x14, #1
	cmp	x14, #32
	b.ne	.LBB13_27
// %bb.28:                              //   in Loop: Header=BB13_26 Depth=1
	add	x8, x8, #1
	add	x9, x9, #34
	cmp	x8, #128
	b.ne	.LBB13_26
// %bb.29:
	movi	v0.16b, #127
	adrp	x9, rs
	ldr	x12, [sp, #112]                 // 8-byte Folded Reload
	str	x24, [x9, :lo12:rs]
	mov	w9, #128                        // =0x80
	ldr	x13, [sp, #88]                  // 8-byte Folded Reload
	mov	x8, xzr
	strb	w9, [x12, #36]
	mov	w9, #2                          // =0x2
	stur	q0, [x12, #70]
	stur	q0, [x12, #86]
.LBB13_30:                              // =>This Inner Loop Header: Depth=1
	add	x10, x12, x9
	add	x11, x13, x8
	add	x8, x8, #32
	ldp	q0, q1, [x10]
	cmp	x8, #1, lsl #12                 // =4096
	add	x9, x9, #34
	stp	q0, q1, [x11]
	b.ne	.LBB13_30
// %bb.31:
	str	x19, [sp, #72]                  // 8-byte Folded Spill
	mov	x8, xzr
	mov	x9, x12
	mov	x19, x12
.LBB13_32:                              // =>This Inner Loop Header: Depth=1
	ldr	h0, [x9]
	ldr	h1, [x9, #68]
	add	x10, x0, x8
	add	x8, x8, #8
	add	x9, x9, #136
	fcvt	s0, h0
	fcvt	s1, h1
	cmp	x8, #256
	stp	s0, s1, [x10]
	b.ne	.LBB13_32
// %bb.33:
	ldr	x1, [sp, #88]                   // 8-byte Folded Reload
	str	x0, [sp, #160]                  // 8-byte Folded Spill
	mov	w0, #64                         // =0x40
	mov	x2, x25
	mov	x3, x21
	bl	g2_prep
	ldp	x3, x2, [sp, #96]               // 16-byte Folded Reload
	mov	w0, #128                        // =0x80
	mov	x1, x19
	bl	prep
	ldr	x19, [sp, #208]                 // 8-byte Folded Reload
	lsl	x20, x19, #3
	mov	x0, x20
	bl	malloc
	str	x0, [sp, #168]                  // 8-byte Folded Spill
	mov	x0, x20
	bl	malloc
	cmp	w19, #0
	str	x0, [sp, #32]                   // 8-byte Folded Spill
	str	x28, [sp, #232]                 // 8-byte Folded Spill
	str	x22, [sp, #192]                 // 8-byte Folded Spill
	b.le	.LBB13_58
// %bb.34:
	movi	d8, #0000000000000000
	mov	x10, xzr
	add	x8, x27, #8
	sub	x22, x29, #112
	mov	w30, #12                        // =0xc
	mov	w28, #8                         // =0x8
	mov	w19, #4                         // =0x4
	str	w23, [sp, #64]                  // 4-byte Folded Spill
	str	x8, [sp, #128]                  // 8-byte Folded Spill
	b	.LBB13_36
.LBB13_35:                              //   in Loop: Header=BB13_36 Depth=1
	ldr	x10, [sp, #176]                 // 8-byte Folded Reload
	ldr	x8, [sp, #208]                  // 8-byte Folded Reload
	ldr	x27, [sp, #256]                 // 8-byte Folded Reload
	ldr	x26, [sp, #144]                 // 8-byte Folded Reload
	add	x10, x10, #1
	cmp	x10, x8
	b.eq	.LBB13_56
.LBB13_36:                              // =>This Loop Header: Depth=1
                                        //     Child Loop BB13_38 Depth 2
                                        //       Child Loop BB13_39 Depth 3
                                        //         Child Loop BB13_40 Depth 4
                                        //       Child Loop BB13_44 Depth 3
                                        //         Child Loop BB13_45 Depth 4
                                        //       Child Loop BB13_49 Depth 3
                                        //         Child Loop BB13_54 Depth 4
                                        //         Child Loop BB13_51 Depth 4
	lsl	x11, x10, #2
	ldr	x9, [sp, #152]                  // 8-byte Folded Reload
	ldr	x12, [sp, #136]                 // 8-byte Folded Reload
	ldr	x13, [sp, #80]                  // 8-byte Folded Reload
	add	x20, x26, x10, lsl #7
	ldr	x24, [sp, #192]                 // 8-byte Folded Reload
	ldrsw	x9, [x9, x11]
	add	x23, x12, x10, lsl #11
	mov	x8, xzr
	ldr	w21, [x13, x11]
	ldr	x11, [sp, #128]                 // 8-byte Folded Reload
	str	x10, [sp, #176]                 // 8-byte Folded Spill
	add	x9, x9, x9, lsl #1
	lsl	x12, x9, #2
	ldr	x9, [sp, #32]                   // 8-byte Folded Reload
	add	x9, x9, x10, lsl #3
	add	x26, x27, x12
	ldr	x27, [sp, #72]                  // 8-byte Folded Reload
	sub	x10, x29, #136
	add	x14, x11, x12
	mov	w12, #1                         // =0x1
	str	x9, [sp, #216]                  // 8-byte Folded Spill
	sub	x9, x29, #120
	str	x14, [sp, #184]                 // 8-byte Folded Spill
	b	.LBB13_38
.LBB13_37:                              //   in Loop: Header=BB13_38 Depth=2
	fcvt	d0, s0
	ldr	x24, [sp, #88]                  // 8-byte Folded Reload
	ldr	w11, [sp, #228]                 // 4-byte Folded Reload
	mov	w12, wzr
	sub	x9, x29, #128
	sub	x10, x29, #144
	mov	x27, x13
	mov	w8, #1                          // =0x1
	fabd	d0, d2, d0
	fdiv	d0, d0, d1
	fcmp	d0, d8
	fcsel	d8, d0, d8, gt
	tbz	w11, #0, .LBB13_35
.LBB13_38:                              //   Parent Loop BB13_36 Depth=1
                                        // =>  This Loop Header: Depth=2
                                        //       Child Loop BB13_39 Depth 3
                                        //         Child Loop BB13_40 Depth 4
                                        //       Child Loop BB13_44 Depth 3
                                        //         Child Loop BB13_45 Depth 4
                                        //       Child Loop BB13_49 Depth 3
                                        //         Child Loop BB13_54 Depth 4
                                        //         Child Loop BB13_51 Depth 4
	movi	v0.2d, #0000000000000000
	mov	x11, xzr
	sub	x13, x29, #112
	str	w12, [sp, #228]                 // 4-byte Folded Spill
	stp	q0, q0, [x13, #16]
	str	q0, [x13]
.LBB13_39:                              //   Parent Loop BB13_36 Depth=1
                                        //     Parent Loop BB13_38 Depth=2
                                        // =>    This Loop Header: Depth=3
                                        //         Child Loop BB13_40 Depth 4
	lsl	x12, x11, #5
	lsl	x13, x11, #6
	mov	w15, wzr
	mov	w16, wzr
	mov	w17, wzr
	mov	w0, wzr
	mov	x1, xzr
	mov	w14, #1                         // =0x1
.LBB13_40:                              //   Parent Loop BB13_36 Depth=1
                                        //     Parent Loop BB13_38 Depth=2
                                        //       Parent Loop BB13_39 Depth=3
                                        // =>      This Inner Loop Header: Depth=4
	orr	x2, x12, x1, lsl #4
	orr	x1, x13, x1, lsl #5
	add	x2, x23, x2
	add	x1, x24, x1
	ldrb	w3, [x2]
	ldrsb	w5, [x1, #16]
	ldrb	w6, [x2, #1]
	ldrsb	w7, [x1]
	lsr	w4, w3, #4
	and	w3, w3, #0xf
	sub	w3, w3, #8
	sub	w4, w4, #8
	madd	w0, w4, w5, w0
	lsr	w4, w6, #4
	ldrsb	w5, [x1, #17]
	madd	w0, w3, w7, w0
	ldrb	w3, [x2, #2]
	ldrsb	w7, [x1, #1]
	and	w6, w6, #0xf
	sub	w4, w4, #8
	madd	w0, w4, w5, w0
	lsr	w4, w3, #4
	sub	w5, w6, #8
	ldrsb	w6, [x1, #18]
	madd	w0, w5, w7, w0
	ldrb	w5, [x2, #3]
	ldrsb	w7, [x1, #2]
	and	w3, w3, #0xf
	sub	w4, w4, #8
	madd	w0, w4, w6, w0
	lsr	w4, w5, #4
	sub	w3, w3, #8
	ldrsb	w6, [x1, #19]
	madd	w0, w3, w7, w0
	ldrb	w3, [x2, #4]
	ldrsb	w7, [x1, #3]
	and	w5, w5, #0xf
	sub	w4, w4, #8
	madd	w0, w4, w6, w0
	lsr	w4, w3, #4
	sub	w5, w5, #8
	ldrsb	w6, [x1, #20]
	madd	w0, w5, w7, w0
	ldrb	w5, [x2, #5]
	ldrsb	w7, [x1, #4]
	and	w3, w3, #0xf
	sub	w4, w4, #8
	sub	w3, w3, #8
	madd	w17, w4, w6, w17
	lsr	w4, w5, #4
	madd	w17, w3, w7, w17
	ldrsb	w3, [x1, #21]
	ldrb	w6, [x2, #6]
	and	w5, w5, #0xf
	ldrsb	w7, [x1, #5]
	sub	w4, w4, #8
	sub	w5, w5, #8
	madd	w17, w4, w3, w17
	lsr	w3, w6, #4
	madd	w17, w5, w7, w17
	ldrsb	w4, [x1, #22]
	ldrb	w5, [x2, #7]
	and	w6, w6, #0xf
	ldrsb	w7, [x1, #6]
	sub	w3, w3, #8
	sub	w6, w6, #8
	madd	w17, w3, w4, w17
	lsr	w3, w5, #4
	madd	w17, w6, w7, w17
	ldrsb	w4, [x1, #23]
	ldrb	w6, [x2, #8]
	and	w5, w5, #0xf
	ldrsb	w7, [x1, #7]
	sub	w3, w3, #8
	sub	w5, w5, #8
	madd	w17, w3, w4, w17
	lsr	w3, w6, #4
	madd	w17, w5, w7, w17
	ldrsb	w4, [x1, #24]
	ldrb	w5, [x2, #9]
	and	w6, w6, #0xf
	ldrsb	w7, [x1, #8]
	sub	w3, w3, #8
	sub	w6, w6, #8
	madd	w16, w3, w4, w16
	lsr	w3, w5, #4
	madd	w16, w6, w7, w16
	ldrsb	w4, [x1, #25]
	ldrb	w6, [x2, #10]
	and	w5, w5, #0xf
	ldrsb	w7, [x1, #9]
	sub	w3, w3, #8
	sub	w5, w5, #8
	madd	w16, w3, w4, w16
	lsr	w3, w6, #4
	madd	w16, w5, w7, w16
	ldrsb	w4, [x1, #26]
	ldrb	w5, [x2, #11]
	and	w6, w6, #0xf
	ldrsb	w7, [x1, #10]
	sub	w3, w3, #8
	sub	w6, w6, #8
	madd	w16, w3, w4, w16
	lsr	w3, w5, #4
	madd	w16, w6, w7, w16
	ldrsb	w4, [x1, #27]
	ldrb	w6, [x2, #12]
	and	w5, w5, #0xf
	ldrsb	w7, [x1, #11]
	sub	w3, w3, #8
	sub	w5, w5, #8
	madd	w16, w3, w4, w16
	lsr	w3, w6, #4
	madd	w16, w5, w7, w16
	ldrsb	w4, [x1, #28]
	ldrb	w5, [x2, #13]
	and	w6, w6, #0xf
	ldrsb	w7, [x1, #12]
	sub	w3, w3, #8
	sub	w6, w6, #8
	madd	w15, w3, w4, w15
	lsr	w3, w5, #4
	madd	w15, w6, w7, w15
	ldrsb	w4, [x1, #29]
	ldrb	w6, [x2, #14]
	and	w5, w5, #0xf
	ldrsb	w7, [x1, #13]
	sub	w3, w3, #8
	madd	w15, w3, w4, w15
	sub	w3, w5, #8
	lsr	w4, w6, #4
	madd	w15, w3, w7, w15
	ldrsb	w3, [x1, #30]
	ldrb	w2, [x2, #15]
	sub	w4, w4, #8
	and	w5, w6, #0xf
	ldrsb	w6, [x1, #14]
	madd	w15, w4, w3, w15
	lsr	w3, w2, #4
	sub	w5, w5, #8
	ldrsb	w4, [x1, #31]
	madd	w15, w5, w6, w15
	and	w2, w2, #0xf
	ldrsb	w1, [x1, #15]
	sub	w3, w3, #8
	sub	w2, w2, #8
	madd	w15, w3, w4, w15
	madd	w15, w2, w1, w15
	mov	w2, w14
	mov	w1, #1                          // =0x1
	mov	w14, wzr
	tbnz	w2, #0, .LBB13_40
// %bb.41:                              //   in Loop: Header=BB13_39 Depth=3
	ldr	h0, [x20, x11, lsl #1]
	ldr	s1, [x27, x11, lsl #2]
	and	x12, x11, #0x1
	add	x12, x22, x12, lsl #4
	scvtf	s2, w0
	scvtf	s3, w16
	fcvt	s0, h0
	scvtf	s5, w15
	add	x11, x11, #1
	ldp	s4, s6, [x12]
	cmp	x11, #64
	fmul	s0, s1, s0
	scvtf	s1, w17
	fmadd	s2, s2, s0, s4
	fmadd	s1, s1, s0, s6
	ldp	s4, s6, [x12, #8]
	fmadd	s3, s3, s0, s4
	fmadd	s0, s5, s0, s6
	stp	s2, s1, [x12]
	stp	s3, s0, [x12, #8]
	b.ne	.LBB13_39
// %bb.42:                              //   in Loop: Header=BB13_38 Depth=2
	ldp	s0, s1, [x29, #-80]
	cmp	w21, #1
	ldp	s2, s3, [x29, #-72]
	b.lt	.LBB13_47
// %bb.43:                              //   in Loop: Header=BB13_38 Depth=2
	mov	x11, xzr
.LBB13_44:                              //   Parent Loop BB13_36 Depth=1
                                        //     Parent Loop BB13_38 Depth=2
                                        // =>    This Loop Header: Depth=3
                                        //         Child Loop BB13_45 Depth 4
	madd	x12, x11, x30, x26
	mov	x16, xzr
	ldrsw	x15, [x12]
	lsl	x13, x15, #5
	lsl	x14, x15, #6
	ldr	s4, [x27, x15, lsl #2]
	mov	w15, #1                         // =0x1
.LBB13_45:                              //   Parent Loop BB13_36 Depth=1
                                        //     Parent Loop BB13_38 Depth=2
                                        //       Parent Loop BB13_44 Depth=3
                                        // =>      This Inner Loop Header: Depth=4
	orr	x17, x13, x16, lsl #4
	orr	x16, x14, x16, lsl #5
	add	x17, x23, x17
	add	x16, x24, x16
	ldrb	w0, [x17]
	ldrb	w3, [x17, #1]
	ldrsb	w1, [x16]
	ldrsb	w2, [x16, #16]
	ldrsb	w6, [x16, #17]
	ldrb	w7, [x17, #2]
	and	w5, w0, #0xf
	lsr	w0, w0, #4
	lsr	w22, w3, #4
	sub	w5, w5, #8
	ldrsb	w4, [x16, #1]
	and	w3, w3, #0xf
	mul	w1, w5, w1
	sub	w0, w0, #8
	sub	w22, w22, #8
	madd	w0, w0, w2, w1
	ldrb	w2, [x17, #3]
	ldrsb	w1, [x16, #18]
	madd	w0, w22, w6, w0
	and	w6, w7, #0xf
	lsr	w7, w7, #4
	and	w22, w2, #0xf
	sub	w3, w3, #8
	lsr	w2, w2, #4
	ldrsb	w5, [x16, #2]
	sub	w7, w7, #8
	madd	w0, w3, w4, w0
	sub	w6, w6, #8
	ldrb	w4, [x17, #4]
	madd	w0, w7, w1, w0
	sub	w1, w2, #8
	ldrsb	w2, [x16, #19]
	ldrsb	w3, [x16, #3]
	madd	w0, w6, w5, w0
	sub	w22, w22, #8
	and	w5, w4, #0xf
	ldrsb	w6, [x16, #4]
	madd	w0, w1, w2, w0
	lsr	w1, w4, #4
	ldrb	w2, [x17, #5]
	madd	w0, w22, w3, w0
	sub	w3, w5, #8
	ldrsb	w4, [x16, #20]
	mul	w3, w3, w6
	sub	w1, w1, #8
	lsr	w5, w2, #4
	and	w2, w2, #0xf
	ldrsb	w6, [x16, #5]
	madd	w1, w1, w4, w3
	ldrsb	w3, [x16, #21]
	ldrb	w4, [x17, #6]
	sub	w5, w5, #8
	sub	w2, w2, #8
	ldrsb	w7, [x16, #25]
	madd	w1, w5, w3, w1
	lsr	w3, w4, #4
	ldrb	w5, [x17, #7]
	madd	w1, w2, w6, w1
	ldrsb	w2, [x16, #22]
	and	w4, w4, #0xf
	ldrsb	w6, [x16, #6]
	sub	w3, w3, #8
	sub	w4, w4, #8
	madd	w1, w3, w2, w1
	lsr	w2, w5, #4
	and	w3, w5, #0xf
	madd	w1, w4, w6, w1
	ldrsb	w4, [x16, #23]
	ldrsb	w5, [x16, #7]
	sub	w2, w2, #8
	ldrb	w6, [x17, #8]
	sub	w3, w3, #8
	madd	w1, w2, w4, w1
	ldrb	w22, [x17, #10]
	scvtf	s6, w0
	madd	w1, w3, w5, w1
	and	w2, w6, #0xf
	ldrsb	w3, [x16, #8]
	lsr	w4, w6, #4
	ldrb	w5, [x17, #9]
	sub	w2, w2, #8
	mul	w2, w2, w3
	sub	w3, w4, #8
	ldrsb	w4, [x16, #24]
	lsr	w6, w5, #4
	and	w5, w5, #0xf
	scvtf	s7, w1
	madd	w2, w3, w4, w2
	sub	w4, w6, #8
	sub	w3, w5, #8
	ldrsb	w5, [x16, #9]
	madd	w2, w4, w7, w2
	lsr	w4, w22, #4
	and	w6, w22, #0xf
	ldrsb	w7, [x16, #26]
	ldrb	w22, [x17, #11]
	madd	w2, w3, w5, w2
	sub	w4, w4, #8
	ldrsb	w5, [x16, #10]
	madd	w2, w4, w7, w2
	lsr	w4, w22, #4
	sub	w3, w6, #8
	and	w6, w22, #0xf
	ldrsb	w7, [x16, #27]
	ldrb	w22, [x17, #12]
	madd	w2, w3, w5, w2
	sub	w4, w4, #8
	ldrsb	w5, [x16, #11]
	sub	w3, w6, #8
	madd	w2, w4, w7, w2
	and	w4, w22, #0xf
	ldrsb	w6, [x16, #12]
	lsr	w7, w22, #4
	ldrb	w22, [x17, #13]
	madd	w2, w3, w5, w2
	sub	w3, w4, #8
	ldrsb	w4, [x16, #28]
	mul	w3, w3, w6
	sub	w5, w7, #8
	lsr	w6, w22, #4
	madd	w3, w5, w4, w3
	ldrsb	w4, [x16, #29]
	ldrb	w5, [x17, #14]
	and	w7, w22, #0xf
	ldrsb	w22, [x16, #13]
	sub	w6, w6, #8
	madd	w3, w6, w4, w3
	sub	w4, w7, #8
	lsr	w6, w5, #4
	madd	w3, w4, w22, w3
	ldrsb	w4, [x16, #30]
	ldrb	w17, [x17, #15]
	and	w5, w5, #0xf
	ldrsb	w7, [x16, #14]
	sub	w6, w6, #8
	sub	w5, w5, #8
	madd	w3, w6, w4, w3
	lsr	w4, w17, #4
	madd	w3, w5, w7, w3
	ldrsb	w5, [x16, #31]
	and	w17, w17, #0xf
	ldrsb	w16, [x16, #15]
	sub	w4, w4, #8
	ands	w6, w15, #0x1
	sub	w15, w17, #8
	madd	w17, w4, w5, w3
	csel	x3, x19, x28, ne
	madd	w15, w15, w16, w17
	ldr	s5, [x12, x3]
	scvtf	s16, w2
	mov	w16, #1                         // =0x1
	fmul	s5, s4, s5
	scvtf	s17, w15
	mov	w15, wzr
	fmadd	s0, s6, s5, s0
	fmadd	s1, s7, s5, s1
	fmadd	s2, s16, s5, s2
	fmadd	s3, s17, s5, s3
	cbnz	w6, .LBB13_45
// %bb.46:                              //   in Loop: Header=BB13_44 Depth=3
	add	x11, x11, #1
	cmp	x11, x21
	b.ne	.LBB13_44
.LBB13_47:                              //   in Loop: Header=BB13_38 Depth=2
	ldp	s4, s5, [x29, #-112]
	fadd	s0, s1, s0
	ldp	s6, s7, [x29, #-104]
	fadd	s1, s3, s2
	ldp	s16, s17, [x29, #-96]
	lsl	x22, x8, #2
	ldp	s18, s19, [x29, #-88]
	fadd	s4, s4, s5
	fadd	s5, s6, s7
	ldr	x6, [x9]
	ldr	x7, [x10]
	fadd	s6, s16, s17
	fadd	s0, s1, s0
	ldr	x25, [sp, #216]                 // 8-byte Folded Reload
	fadd	s7, s18, s19
	mov	x3, x26
	mov	w0, #64                         // =0x40
	mov	x1, x23
	mov	x2, x20
	mov	w4, w21
	fadd	s4, s4, s5
	mov	x5, x24
	str	x27, [sp]
	fadd	s5, s6, s7
	fadd	s1, s4, s5
	fadd	s0, s0, s1
	str	s0, [x25, x22]
	bl	g2_k1
	stur	s0, [x29, #-112]
	ldr	w8, [x25, x22]
	ldur	w9, [x29, #-112]
	cmp	w9, w8
	b.ne	.LBB13_135
// %bb.48:                              //   in Loop: Header=BB13_38 Depth=2
	movi	d1, #0000000000000000
	movi	d2, #0000000000000000
	ldr	x13, [sp, #160]                 // 8-byte Folded Reload
	ldr	x14, [sp, #184]                 // 8-byte Folded Reload
	mov	x8, xzr
	sub	x22, x29, #112
	mov	w30, #12                        // =0xc
.LBB13_49:                              //   Parent Loop BB13_36 Depth=1
                                        //     Parent Loop BB13_38 Depth=2
                                        // =>    This Loop Header: Depth=3
                                        //         Child Loop BB13_54 Depth 4
                                        //         Child Loop BB13_51 Depth 4
	ldr	h3, [x20, x8, lsl #1]
	cmp	w21, #1
	mov	x9, x21
	mov	x10, x14
	fcvt	s3, h3
	fmov	s4, s3
	b.ge	.LBB13_54
.LBB13_50:                              //   in Loop: Header=BB13_49 Depth=3
	ldr	s5, [x27, x8, lsl #2]
	lsl	w9, w8, #5
	mov	x10, xzr
	fcvt	d5, s5
.LBB13_51:                              //   Parent Loop BB13_36 Depth=1
                                        //     Parent Loop BB13_38 Depth=2
                                        //       Parent Loop BB13_49 Depth=3
                                        // =>      This Inner Loop Header: Depth=4
	lsr	x11, x10, #1
	and	x12, x10, #0xf
	tst	x10, #0x10
	orr	x12, x9, x12
	and	x11, x11, #0x10
	orr	x11, x11, x12
	ldrb	w11, [x23, x11]
	lsr	w12, w11, #4
	and	w11, w11, #0xf
	csel	w11, w11, w12, eq
	cmp	x10, #32
	fcsel	s6, s3, s4, lo
	sub	w11, w11, #8
	scvtf	d7, w11
	ldrsb	w11, [x24, x10]
	add	x10, x10, #1
	cmp	x10, #64
	fcvt	d6, s6
	fmul	d6, d6, d7
	scvtf	d7, w11
	fmul	d6, d6, d7
	fmul	d6, d6, d5
	fabs	d7, d6
	fadd	d2, d2, d6
	fadd	d1, d1, d7
	b.ne	.LBB13_51
// %bb.52:                              //   in Loop: Header=BB13_49 Depth=3
	add	x8, x8, #1
	add	x24, x24, #64
	cmp	x8, #64
	b.ne	.LBB13_49
	b	.LBB13_37
.LBB13_53:                              //   in Loop: Header=BB13_54 Depth=4
	subs	x9, x9, #1
	add	x10, x10, #12
	b.eq	.LBB13_50
.LBB13_54:                              //   Parent Loop BB13_36 Depth=1
                                        //     Parent Loop BB13_38 Depth=2
                                        //       Parent Loop BB13_49 Depth=3
                                        // =>      This Inner Loop Header: Depth=4
	ldur	w11, [x10, #-8]
	cmp	x8, x11
	b.ne	.LBB13_53
// %bb.55:                              //   in Loop: Header=BB13_54 Depth=4
	ldp	s3, s4, [x10, #-4]
	b	.LBB13_53
.LBB13_56:
	adrp	x8, .LCPI13_0
	ldr	x28, [sp, #232]                 // 8-byte Folded Reload
	ldr	x22, [sp, #192]                 // 8-byte Folded Reload
	ldr	d0, [x8, :lo12:.LCPI13_0]
	ldr	w23, [sp, #64]                  // 4-byte Folded Reload
	fcmp	d8, d0
	b.mi	.LBB13_59
// %bb.57:
	adrp	x0, .L.str
	add	x0, x0, :lo12:.L.str
	adrp	x2, .L__PRETTY_FUNCTION__.main
	add	x2, x2, :lo12:.L__PRETTY_FUNCTION__.main
	adrp	x3, .L.str.2
	add	x3, x3, :lo12:.L.str.2
	mov	w1, #172                        // =0xac
	bl	__assert2
.LBB13_58:
	movi	d8, #0000000000000000
	ldr	x13, [sp, #160]                 // 8-byte Folded Reload
.LBB13_59:
	ldp	x20, x8, [sp, #80]              // 16-byte Folded Reload
	stp	x22, x8, [x29, #-112]
	ldp	x8, x9, [x29, #-128]
	stp	x9, x8, [x29, #-64]
	str	x8, [sp, #64]                   // 8-byte Folded Spill
	ldp	x8, x10, [x29, #-144]
	stp	x10, x8, [x29, #-160]
	str	x8, [sp, #128]                  // 8-byte Folded Spill
	ldr	x8, [sp, #208]                  // 8-byte Folded Reload
	stp	x10, x9, [sp, #176]             // 16-byte Folded Spill
	cmp	w8, #1
	ldr	x8, [sp, #72]                   // 8-byte Folded Reload
	stp	x8, x13, [x29, #-176]
	b.lt	.LBB13_63
// %bb.60:
	ldp	x2, x3, [sp, #136]              // 16-byte Folded Reload
	mov	x26, x20
	ldr	x24, [sp, #208]                 // 8-byte Folded Reload
	ldr	x25, [sp, #152]                 // 8-byte Folded Reload
	ldr	x22, [sp, #168]                 // 8-byte Folded Reload
	ldr	x27, [sp, #32]                  // 8-byte Folded Reload
.LBB13_61:                              // =>This Inner Loop Header: Depth=1
	ldrsw	x8, [x25], #4
	mov	w10, #12                        // =0xc
	ldr	x9, [sp, #256]                  // 8-byte Folded Reload
	ldr	w5, [x26], #4
	nop
	smaddl	x4, w8, w10, x9
	sub	x8, x29, #176
	sub	x6, x29, #112
	sub	x7, x29, #64
	str	x8, [sp, #8]
	mov	w0, #64                         // =0x40
	mov	x1, x22
	sub	x8, x29, #160
	mov	x19, x2
	mov	x21, x3
	str	x8, [sp]
	bl	g2_k2
	ldr	x8, [x22]
	ldr	x9, [x27]
	cmp	x8, x9
	b.ne	.LBB13_136
// %bb.62:                              //   in Loop: Header=BB13_61 Depth=1
	mov	x3, x21
	mov	x2, x19
	add	x27, x27, #8
	subs	x24, x24, #1
	add	x22, x22, #8
	add	x3, x21, #128
	add	x2, x19, #2048
	b.ne	.LBB13_61
.LBB13_63:
	scvtf	d0, w23
	ldr	x1, [sp, #208]                  // 8-byte Folded Reload
	mov	x8, #4636737291354636288        // =0x4059000000000000
	fmov	d1, x8
	adrp	x0, .L.str.4
	add	x0, x0, :lo12:.L.str.4
	lsl	w3, w1, #6
	mov	w2, w23
                                        // kill: def $w1 killed $w1 killed $x1
	fmul	d0, d0, d1
	scvtf	d1, w3
	fdiv	d0, d0, d1
	fmov	d1, d8
	bl	printf
	ldr	x19, [sp, #24]                  // 8-byte Folded Reload
	sbfiz	x0, x19, #5, #32
	bl	malloc
	mov	x8, #225833675390976            // =0xcd6500000000
	str	x0, [sp, #40]                   // 8-byte Folded Spill
	mov	x9, x19
	movk	x8, #16845, lsl #48
	cmp	w9, #0
	dup	v0.2d, x8
	sub	x8, x29, #112
	stp	q0, q0, [x8]
	stur	wzr, [x29, #-180]
	ldp	x8, x11, [sp, #104]             // 16-byte Folded Reload
	ldr	x10, [sp, #248]                 // 8-byte Folded Reload
	ldr	x25, [sp, #64]                  // 8-byte Folded Reload
	stp	x28, x11, [x29, #-160]
	stp	x10, x8, [x29, #-176]
	ldp	x23, x8, [sp, #88]              // 16-byte Folded Reload
	ldr	x10, [sp, #240]                 // 8-byte Folded Reload
	stp	x10, x8, [x29, #-200]
	ldp	x8, x10, [sp, #184]             // 16-byte Folded Reload
	stp	x10, x23, [x29, #-216]
	ldr	x10, [sp, #176]                 // 8-byte Folded Reload
	stp	x8, x25, [x29, #-232]
	ldr	x8, [sp, #128]                  // 8-byte Folded Reload
	stp	x10, x8, [x29, #-248]
	ldr	x10, [sp, #72]                  // 8-byte Folded Reload
	ldr	x8, [sp, #160]                  // 8-byte Folded Reload
	stp	x10, x8, [sp, #264]
	b.le	.LBB13_96
// %bb.64:
	adrp	x8, .LCPI13_1
	ldr	x9, [sp, #208]                  // 8-byte Folded Reload
	mov	w10, wzr
	ldr	d8, [x8, :lo12:.LCPI13_1]
	and	x9, x9, #0xffffffff
	str	x9, [sp, #160]                  // 8-byte Folded Spill
	b	.LBB13_66
.LBB13_65:                              //   in Loop: Header=BB13_66 Depth=1
	ldr	x9, [sp, #24]                   // 8-byte Folded Reload
	add	w10, w10, #1
	cmp	w10, w9
	b.eq	.LBB13_96
.LBB13_66:                              // =>This Loop Header: Depth=1
                                        //     Child Loop BB13_68 Depth 2
                                        //       Child Loop BB13_71 Depth 3
                                        //         Child Loop BB13_83 Depth 4
                                        //         Child Loop BB13_79 Depth 4
                                        //         Child Loop BB13_88 Depth 4
                                        //         Child Loop BB13_75 Depth 4
                                        //       Child Loop BB13_94 Depth 3
	lsl	w8, w10, #2
	stp	w10, w8, [sp, #52]              // 8-byte Folded Spill
	mov	w8, wzr
	b	.LBB13_68
.LBB13_67:                              //   in Loop: Header=BB13_68 Depth=2
	ldr	w8, [sp, #60]                   // 4-byte Folded Reload
	ldr	w10, [sp, #52]                  // 4-byte Folded Reload
	add	w8, w8, #1
	cmp	w8, #4
	b.eq	.LBB13_65
.LBB13_68:                              //   Parent Loop BB13_66 Depth=1
                                        // =>  This Loop Header: Depth=2
                                        //       Child Loop BB13_71 Depth 3
                                        //         Child Loop BB13_83 Depth 4
                                        //         Child Loop BB13_79 Depth 4
                                        //         Child Loop BB13_88 Depth 4
                                        //         Child Loop BB13_75 Depth 4
                                        //       Child Loop BB13_94 Depth 3
	str	w8, [sp, #60]                   // 4-byte Folded Spill
	add	w8, w8, w10
	sub	x1, x29, #64
	mov	w0, #1                          // =0x1
	and	w21, w8, #0x3
	bl	clock_gettime
	ldp	d9, d10, [x29, #-64]
	ldr	w8, [sp, #204]                  // 4-byte Folded Reload
	cmp	w8, #1
	b.lt	.LBB13_89
// %bb.69:                              //   in Loop: Header=BB13_68 Depth=2
	mov	w9, wzr
	str	w21, [sp, #216]                 // 4-byte Folded Spill
	b	.LBB13_71
.LBB13_70:                              //   in Loop: Header=BB13_71 Depth=3
	ldr	w9, [sp, #228]                  // 4-byte Folded Reload
	ldr	w8, [sp, #204]                  // 4-byte Folded Reload
	ldr	w21, [sp, #216]                 // 4-byte Folded Reload
	add	w9, w9, #1
	cmp	w9, w8
	b.eq	.LBB13_89
.LBB13_71:                              //   Parent Loop BB13_66 Depth=1
                                        //     Parent Loop BB13_68 Depth=2
                                        // =>    This Loop Header: Depth=3
                                        //         Child Loop BB13_83 Depth 4
                                        //         Child Loop BB13_79 Depth 4
                                        //         Child Loop BB13_88 Depth 4
                                        //         Child Loop BB13_75 Depth 4
	cmp	w21, #1
	mov	w19, #12                        // =0xc
	str	w9, [sp, #228]                  // 4-byte Folded Spill
	b.gt	.LBB13_76
// %bb.72:                              //   in Loop: Header=BB13_71 Depth=3
	ldr	x1, [sp, #232]                  // 8-byte Folded Reload
	mov	w0, #128                        // =0x80
	cbnz	w21, .LBB13_81
// %bb.73:                              //   in Loop: Header=BB13_71 Depth=3
	ldp	x3, x2, [sp, #240]              // 16-byte Folded Reload
	bl	prep
	ldr	x8, [sp, #208]                  // 8-byte Folded Reload
	cmp	w8, #1
	b.lt	.LBB13_70
// %bb.74:                              //   in Loop: Header=BB13_71 Depth=3
	ldp	x22, x24, [sp, #160]            // 16-byte Folded Reload
	ldr	x21, [sp, #120]                 // 8-byte Folded Reload
.LBB13_75:                              //   Parent Loop BB13_66 Depth=1
                                        //     Parent Loop BB13_68 Depth=2
                                        //       Parent Loop BB13_71 Depth=3
                                        // =>      This Inner Loop Header: Depth=4
	ldp	x2, x4, [sp, #232]              // 16-byte Folded Reload
	mov	w0, #128                        // =0x80
	ldr	x3, [sp, #248]                  // 8-byte Folded Reload
	mov	x1, x21
	bl	dot_k1
	subs	x22, x22, #1
	add	x21, x21, #2304
	str	s0, [x24], #8
	b.ne	.LBB13_75
	b	.LBB13_70
.LBB13_76:                              //   in Loop: Header=BB13_71 Depth=3
	cmp	w21, #2
	b.ne	.LBB13_86
.LBB13_77:                              //   in Loop: Header=BB13_71 Depth=3
	ldp	x2, x1, [sp, #184]              // 16-byte Folded Reload
	mov	w0, #64                         // =0x40
	ldr	x3, [sp, #176]                  // 8-byte Folded Reload
	bl	g2_prep
	ldr	x8, [sp, #208]                  // 8-byte Folded Reload
	cmp	w8, #1
	b.lt	.LBB13_70
// %bb.78:                              //   in Loop: Header=BB13_71 Depth=3
	ldp	x26, x22, [sp, #160]            // 16-byte Folded Reload
	mov	x28, x20
	ldp	x21, x24, [sp, #136]            // 16-byte Folded Reload
	ldr	x27, [sp, #152]                 // 8-byte Folded Reload
	ldp	x25, x23, [sp, #184]            // 16-byte Folded Reload
	ldr	x19, [sp, #72]                  // 8-byte Folded Reload
	ldr	x20, [sp, #176]                 // 8-byte Folded Reload
.LBB13_79:                              //   Parent Loop BB13_66 Depth=1
                                        //     Parent Loop BB13_68 Depth=2
                                        //       Parent Loop BB13_71 Depth=3
                                        // =>      This Inner Loop Header: Depth=4
	ldrsw	x8, [x27], #4
	mov	w10, #12                        // =0xc
	ldr	x9, [sp, #256]                  // 8-byte Folded Reload
	ldr	w4, [x28], #4
	nop
	smaddl	x3, w8, w10, x9
	mov	w0, #64                         // =0x40
	mov	x1, x21
	mov	x2, x24
	mov	x5, x23
	mov	x6, x25
	mov	x7, x20
	str	x19, [sp]
	bl	g2_k1
	subs	x26, x26, #1
	add	x24, x24, #128
	add	x21, x21, #2048
	str	s0, [x22], #8
	b.ne	.LBB13_79
// %bb.80:                              //   in Loop: Header=BB13_71 Depth=3
	ldr	w8, [sp, #216]                  // 4-byte Folded Reload
	ldp	x20, x23, [sp, #80]             // 16-byte Folded Reload
	ldr	x25, [sp, #64]                  // 8-byte Folded Reload
	mov	w19, #12                        // =0xc
	cmp	w8, #3
	b.ne	.LBB13_70
	b	.LBB13_86
.LBB13_81:                              //   in Loop: Header=BB13_71 Depth=3
	ldp	x3, x2, [sp, #240]              // 16-byte Folded Reload
	bl	prep
	ldp	x2, x1, [sp, #104]              // 16-byte Folded Reload
	mov	w0, #128                        // =0x80
	ldr	x3, [sp, #96]                   // 8-byte Folded Reload
	bl	prep
	ldr	x8, [sp, #208]                  // 8-byte Folded Reload
	cmp	w8, #1
	b.lt	.LBB13_70
// %bb.82:                              //   in Loop: Header=BB13_71 Depth=3
	ldp	x22, x24, [sp, #160]            // 16-byte Folded Reload
	ldr	x21, [sp, #120]                 // 8-byte Folded Reload
.LBB13_83:                              //   Parent Loop BB13_66 Depth=1
                                        //     Parent Loop BB13_68 Depth=2
                                        //       Parent Loop BB13_71 Depth=3
                                        // =>      This Inner Loop Header: Depth=4
	sub	x3, x29, #160
	sub	x4, x29, #176
	sub	x5, x29, #200
	mov	w0, #128                        // =0x80
	mov	x1, x24
	mov	x2, x21
	bl	dot_k2
	subs	x22, x22, #1
	add	x24, x24, #8
	add	x21, x21, #2304
	b.ne	.LBB13_83
// %bb.84:                              //   in Loop: Header=BB13_71 Depth=3
	ldr	w8, [sp, #216]                  // 4-byte Folded Reload
	cmp	w8, #3
	b.eq	.LBB13_86
// %bb.85:                              //   in Loop: Header=BB13_71 Depth=3
	ldr	w8, [sp, #216]                  // 4-byte Folded Reload
	cmp	w8, #2
	b.eq	.LBB13_77
	b	.LBB13_70
.LBB13_86:                              //   in Loop: Header=BB13_71 Depth=3
	ldp	x2, x1, [sp, #184]              // 16-byte Folded Reload
	mov	w0, #64                         // =0x40
	ldr	x3, [sp, #176]                  // 8-byte Folded Reload
	bl	g2_prep
	ldr	x3, [sp, #128]                  // 8-byte Folded Reload
	mov	w0, #64                         // =0x40
	mov	x1, x23
	mov	x2, x25
	bl	g2_prep
	ldr	x8, [sp, #208]                  // 8-byte Folded Reload
	cmp	w8, #1
	b.lt	.LBB13_70
// %bb.87:                              //   in Loop: Header=BB13_71 Depth=3
	ldp	x27, x26, [sp, #152]            // 16-byte Folded Reload
	mov	x22, x20
	ldp	x21, x24, [sp, #136]            // 16-byte Folded Reload
	ldr	x28, [sp, #168]                 // 8-byte Folded Reload
.LBB13_88:                              //   Parent Loop BB13_66 Depth=1
                                        //     Parent Loop BB13_68 Depth=2
                                        //       Parent Loop BB13_71 Depth=3
                                        // =>      This Inner Loop Header: Depth=4
	ldrsw	x8, [x27], #4
	ldr	x9, [sp, #256]                  // 8-byte Folded Reload
	ldr	w5, [x22], #4
	sub	x6, x29, #216
	smaddl	x4, w8, w19, x9
	add	x8, sp, #264
	sub	x7, x29, #232
	str	x8, [sp, #8]
	mov	w0, #64                         // =0x40
	mov	x1, x28
	mov	x2, x21
	mov	x3, x24
	sub	x8, x29, #248
	str	x8, [sp]
	bl	g2_k2
	subs	x26, x26, #1
	add	x28, x28, #8
	add	x24, x24, #128
	add	x21, x21, #2048
	b.ne	.LBB13_88
	b	.LBB13_70
.LBB13_89:                              //   in Loop: Header=BB13_68 Depth=2
	scvtf	d0, d9
	scvtf	d1, d10
	sub	x1, x29, #64
	mov	w0, #1                          // =0x1
	fmadd	d9, d1, d8, d0
	bl	clock_gettime
	ldp	d0, d1, [x29, #-64]
	sub	x8, x29, #112
	ldr	x9, [sp, #40]                   // 8-byte Folded Reload
	scvtf	d0, d0
	scvtf	d1, d1
	fmadd	d0, d1, d8, d0
	ldr	d1, [x8, w21, uxtw #3]
	ldr	w8, [sp, #56]                   // 4-byte Folded Reload
	orr	w8, w21, w8
	fsub	d0, d0, d9
	str	d0, [x9, w8, uxtw #3]
	fcmp	d0, d1
	b.pl	.LBB13_91
// %bb.90:                              //   in Loop: Header=BB13_68 Depth=2
	sub	x8, x29, #112
	str	d0, [x8, w21, uxtw #3]
.LBB13_91:                              //   in Loop: Header=BB13_68 Depth=2
	ldr	x8, [sp, #168]                  // 8-byte Folded Reload
	cmp	w21, #2
	ldr	s0, [x8]
	ldur	s1, [x29, #-180]
	fadd	s0, s0, s1
	stur	s0, [x29, #-180]
	b.lo	.LBB13_67
// %bb.92:                              //   in Loop: Header=BB13_68 Depth=2
	ldr	x8, [sp, #208]                  // 8-byte Folded Reload
	cmp	w8, #1
	b.lt	.LBB13_67
// %bb.93:                              //   in Loop: Header=BB13_68 Depth=2
	lsl	w8, w21, #2
	ldp	x22, x24, [sp, #160]            // 16-byte Folded Reload
	ldr	x28, [sp, #32]                  // 8-byte Folded Reload
	sub	w21, w8, #4
.LBB13_94:                              //   Parent Loop BB13_66 Depth=1
                                        //     Parent Loop BB13_68 Depth=2
                                        // =>    This Inner Loop Header: Depth=3
	mov	x0, x24
	mov	x1, x28
	mov	x2, x21
	bl	memcmp
	cbnz	w0, .LBB13_134
// %bb.95:                              //   in Loop: Header=BB13_94 Depth=3
	subs	x22, x22, #1
	add	x28, x28, #8
	add	x24, x24, #8
	b.ne	.LBB13_94
	b	.LBB13_67
.LBB13_96:
	ldr	x22, [sp, #208]                 // 8-byte Folded Reload
	ldr	w21, [sp, #204]                 // 4-byte Folded Reload
	adrp	x0, .L.str.10
	add	x0, x0, :lo12:.L.str.10
	mov	w2, #4096                       // =0x1000
	ldr	x4, [sp, #24]                   // 8-byte Folded Reload
	mov	w1, w22
	mov	w3, w21
	sxtw	x20, w9
                                        // kill: def $w4 killed $w4 killed $x4
	bl	printf
	lsl	x0, x20, #3
	bl	malloc
	scvtf	d0, w22
	mov	x8, #4661225614328463360        // =0x40b0000000000000
	ldr	x11, [sp, #24]                  // 8-byte Folded Reload
	fmov	d1, x8
	ldr	x25, [sp, #40]                  // 8-byte Folded Reload
	mov	x19, x0
	add	w8, w11, w11, lsl #1
	mov	w24, w11
	fmul	d0, d0, d1
	scvtf	d1, w21
	add	w9, w8, #3
	cmp	w8, #0
	csel	w8, w9, w8, lt
	cmp	w11, #0
	add	w9, w11, #3
	cinc	w10, w11, lt
	csel	w9, w9, w11, lt
	sbfx	x23, x8, #2, #30
	fmul	d8, d0, d1
	sbfx	x21, x10, #1, #31
	sbfx	x22, x9, #2, #30
	b.le	.LBB13_103
// %bb.97:
	cmp	w11, #5
	mov	x8, xzr
	b.lo	.LBB13_101
// %bb.98:
	mov	x9, #-1073741825                // =0xffffffffbfffffff
	add	x10, x24, x9
	cmp	x10, x9
	b.ls	.LBB13_101
// %bb.99:
	ands	x8, x24, #0x3
	mov	w10, #4                         // =0x4
	mov	x9, xzr
	csel	x8, x10, x8, eq
	add	x10, x19, #16
	sub	x8, x24, x8
	mov	x11, x8
.LBB13_100:                             // =>This Inner Loop Header: Depth=1
	and	x12, x9, #0xfffffff0
	subs	x11, x11, #4
	add	x9, x9, #16
	add	x12, x25, x12, lsl #3
	ld4	{ v0.2d, v1.2d, v2.2d, v3.2d }, [x12], #64
	fdiv	v0.2d, v0.2d, v0.2d
	ld4	{ v1.2d, v2.2d, v3.2d, v4.2d }, [x12]
	fdiv	v1.2d, v1.2d, v1.2d
	stp	q0, q1, [x10, #-16]
	add	x10, x10, #32
	b.ne	.LBB13_100
.LBB13_101:
	lsl	x9, x8, #2
	add	x10, x19, x8, lsl #3
	sub	x8, x24, x8
.LBB13_102:                             // =>This Inner Loop Header: Depth=1
	and	x11, x9, #0xfffffffc
	subs	x8, x8, #1
	add	x9, x9, #4
	ldr	d0, [x25, x11, lsl #3]
	fdiv	d0, d0, d0
	str	d0, [x10], #8
	b.ne	.LBB13_102
.LBB13_103:
	adrp	x3, cmpd
	add	x3, x3, :lo12:cmpd
	mov	x0, x19
	mov	x1, x20
	mov	w2, #8                          // =0x8
	bl	qsort
	ldur	d11, [x29, #-112]
	mov	x8, #225833675390976            // =0xcd6500000000
	ldr	d2, [x19, x22, lsl #3]
	movk	x8, #16845, lsl #48
	ldr	d3, [x19, x23, lsl #3]
	adrp	x1, .L.str.5
	add	x1, x1, :lo12:.L.str.5
	fdiv	d0, d11, d8
	fmov	d1, x8
	adrp	x0, .L.str.11
	add	x0, x0, :lo12:.L.str.11
	mov	x2, x1
	fdiv	d4, d11, d11
	fmul	d0, d0, d1
	ldr	d1, [x19, x21, lsl #3]
	bl	printf
	ldr	x8, [sp, #24]                   // 8-byte Folded Reload
	cmp	w8, #1
	b.lt	.LBB13_111
// %bb.104:
	cmp	w8, #1
	b.ne	.LBB13_106
// %bb.105:
	mov	x8, xzr
	b	.LBB13_109
.LBB13_106:
	and	x8, x24, #0x7ffffffe
	add	x9, x19, #8
	mov	w10, #5                         // =0x5
	mov	x11, x8
.LBB13_107:                             // =>This Inner Loop Header: Depth=1
	sub	w12, w10, #5
	sub	w13, w10, #4
	subs	x11, x11, #2
	ldr	d0, [x25, w13, uxtw #3]
	ldr	d1, [x25, w12, uxtw #3]
	sub	w12, w10, #1
	ldr	d2, [x25, w12, uxtw #3]
	fdiv	d0, d0, d1
	ldr	d1, [x25, w10, uxtw #3]
	add	w10, w10, #8
	fdiv	d1, d1, d2
	stp	d0, d1, [x9, #-8]
	add	x9, x9, #16
	b.ne	.LBB13_107
// %bb.108:
	cmp	x8, x24
	b.eq	.LBB13_111
.LBB13_109:
	lsl	w9, w8, #2
	add	x10, x19, x8, lsl #3
	sub	x8, x24, x8
.LBB13_110:                             // =>This Inner Loop Header: Depth=1
	add	w11, w9, #1
	ldr	d1, [x25, w9, uxtw #3]
	subs	x8, x8, #1
	ldr	d0, [x25, w11, uxtw #3]
	add	w9, w9, #4
	fdiv	d0, d0, d1
	str	d0, [x10], #8
	b.ne	.LBB13_110
.LBB13_111:
	adrp	x3, cmpd
	add	x3, x3, :lo12:cmpd
	mov	x0, x19
	mov	x1, x20
	mov	w2, #8                          // =0x8
	bl	qsort
	fadd	d10, d8, d8
	ldur	d9, [x29, #-104]
	mov	x8, #225833675390976            // =0xcd6500000000
	movk	x8, #16845, lsl #48
	ldr	d2, [x19, x22, lsl #3]
	ldr	d3, [x19, x23, lsl #3]
	fdiv	d4, d9, d11
	fmov	d1, x8
	adrp	x0, .L.str.11
	add	x0, x0, :lo12:.L.str.11
	adrp	x1, .L.str.6
	add	x1, x1, :lo12:.L.str.6
	adrp	x2, .L.str.5
	add	x2, x2, :lo12:.L.str.5
	fdiv	d0, d9, d10
	fmul	d0, d0, d1
	ldr	d1, [x19, x21, lsl #3]
	bl	printf
	ldr	x8, [sp, #24]                   // 8-byte Folded Reload
	cmp	w8, #1
	b.lt	.LBB13_114
// %bb.112:
	cmp	w8, #1
	b.ne	.LBB13_115
// %bb.113:
	mov	x8, xzr
	b	.LBB13_118
.LBB13_114:
	adrp	x3, cmpd
	add	x3, x3, :lo12:cmpd
	mov	x0, x19
	mov	x1, x20
	mov	w2, #8                          // =0x8
	bl	qsort
	ldur	d0, [x29, #-96]
	mov	x8, #225833675390976            // =0xcd6500000000
	ldr	d2, [x19, x22, lsl #3]
	movk	x8, #16845, lsl #48
	ldr	d3, [x19, x23, lsl #3]
	adrp	x0, .L.str.11
	add	x0, x0, :lo12:.L.str.11
	fdiv	d1, d0, d8
	adrp	x1, .L.str.7
	add	x1, x1, :lo12:.L.str.7
	adrp	x2, .L.str.5
	add	x2, x2, :lo12:.L.str.5
	fdiv	d4, d0, d11
	fmov	d0, x8
	fmul	d0, d1, d0
	ldr	d1, [x19, x21, lsl #3]
	bl	printf
	b	.LBB13_131
.LBB13_115:
	and	x8, x24, #0x7ffffffe
	add	x9, x19, #8
	mov	w10, #6                         // =0x6
	mov	x11, x8
.LBB13_116:                             // =>This Inner Loop Header: Depth=1
	sub	w12, w10, #6
	sub	w13, w10, #4
	subs	x11, x11, #2
	ldr	d0, [x25, w13, uxtw #3]
	ldr	d1, [x25, w12, uxtw #3]
	sub	w12, w10, #2
	ldr	d2, [x25, w12, uxtw #3]
	fdiv	d0, d0, d1
	ldr	d1, [x25, w10, uxtw #3]
	add	w10, w10, #8
	fdiv	d1, d1, d2
	stp	d0, d1, [x9, #-8]
	add	x9, x9, #16
	b.ne	.LBB13_116
// %bb.117:
	cmp	x8, x24
	b.eq	.LBB13_120
.LBB13_118:
	lsl	w9, w8, #2
	add	x10, x19, x8, lsl #3
	sub	x8, x24, x8
.LBB13_119:                             // =>This Inner Loop Header: Depth=1
	add	w11, w9, #2
	ldr	d1, [x25, w9, uxtw #3]
	subs	x8, x8, #1
	ldr	d0, [x25, w11, uxtw #3]
	add	w9, w9, #4
	fdiv	d0, d0, d1
	str	d0, [x10], #8
	b.ne	.LBB13_119
.LBB13_120:
	adrp	x3, cmpd
	add	x3, x3, :lo12:cmpd
	mov	x0, x19
	mov	x1, x20
	mov	w2, #8                          // =0x8
	bl	qsort
	ldur	d0, [x29, #-96]
	mov	x8, #225833675390976            // =0xcd6500000000
	ldr	d2, [x19, x22, lsl #3]
	movk	x8, #16845, lsl #48
	ldr	d3, [x19, x23, lsl #3]
	adrp	x0, .L.str.11
	add	x0, x0, :lo12:.L.str.11
	fdiv	d1, d0, d8
	adrp	x1, .L.str.7
	add	x1, x1, :lo12:.L.str.7
	adrp	x2, .L.str.5
	add	x2, x2, :lo12:.L.str.5
	fdiv	d4, d0, d11
	fmov	d0, x8
	fmul	d0, d1, d0
	ldr	d1, [x19, x21, lsl #3]
	bl	printf
	ldr	x8, [sp, #24]                   // 8-byte Folded Reload
	cmp	w8, #1
	b.lt	.LBB13_131
// %bb.121:
	b.ne	.LBB13_126
// %bb.122:
	mov	x8, xzr
	b	.LBB13_129
.LBB13_123:
	ldr	x0, [x19, #16]
	bl	atoi
	cmp	w21, #4
	str	w0, [sp, #204]                  // 4-byte Folded Spill
	b.lo	.LBB13_132
// %bb.124:
	ldr	x0, [x19, #24]
	bl	atoi
	cmp	w21, #4
                                        // kill: def $w0 killed $w0 def $x0
	str	x0, [sp, #24]                   // 8-byte Folded Spill
	b.ne	.LBB13_133
// %bb.125:
	mov	w19, #10                        // =0xa
	b	.LBB13_6
.LBB13_126:
	and	x8, x24, #0x7ffffffe
	add	x9, x19, #8
	mov	w10, #7                         // =0x7
	mov	x11, x8
.LBB13_127:                             // =>This Inner Loop Header: Depth=1
	sub	w12, w10, #4
	sub	w13, w10, #6
	subs	x11, x11, #2
	ldr	d0, [x25, w12, uxtw #3]
	ldr	d1, [x25, w13, uxtw #3]
	sub	w12, w10, #2
	ldr	d2, [x25, w12, uxtw #3]
	fdiv	d0, d0, d1
	ldr	d1, [x25, w10, uxtw #3]
	add	w10, w10, #8
	fdiv	d1, d1, d2
	stp	d0, d1, [x9, #-8]
	add	x9, x9, #16
	b.ne	.LBB13_127
// %bb.128:
	cmp	x8, x24
	b.eq	.LBB13_131
.LBB13_129:
	mov	w9, #3                          // =0x3
	add	x10, x19, x8, lsl #3
	orr	w9, w9, w8, lsl #2
	sub	x8, x24, x8
.LBB13_130:                             // =>This Inner Loop Header: Depth=1
	sub	w11, w9, #2
	ldr	d0, [x25, w9, uxtw #3]
	subs	x8, x8, #1
	ldr	d1, [x25, w11, uxtw #3]
	add	w9, w9, #4
	fdiv	d0, d0, d1
	str	d0, [x10], #8
	b.ne	.LBB13_130
.LBB13_131:
	adrp	x3, cmpd
	add	x3, x3, :lo12:cmpd
	mov	x0, x19
	mov	x1, x20
	mov	w2, #8                          // =0x8
	bl	qsort
	ldur	d0, [x29, #-88]
	mov	x8, #225833675390976            // =0xcd6500000000
	ldr	d2, [x19, x22, lsl #3]
	movk	x8, #16845, lsl #48
	ldr	d3, [x19, x23, lsl #3]
	adrp	x0, .L.str.11
	add	x0, x0, :lo12:.L.str.11
	fdiv	d1, d0, d10
	adrp	x1, .L.str.8
	add	x1, x1, :lo12:.L.str.8
	adrp	x2, .L.str.6
	add	x2, x2, :lo12:.L.str.6
	fdiv	d4, d0, d9
	fmov	d0, x8
	fmul	d0, d1, d0
	ldr	d1, [x19, x21, lsl #3]
	bl	printf
	mov	w8, #58368                      // =0xe400
	ldur	s0, [x29, #-180]
	movk	w8, #17984, lsl #16
	fmov	s1, w8
	fcmp	s0, s1
	cset	w0, eq
	add	sp, sp, #496
	.cfi_def_cfa wsp, 128
	ldp	x20, x19, [sp, #112]            // 16-byte Folded Reload
	ldp	x22, x21, [sp, #96]             // 16-byte Folded Reload
	ldp	x24, x23, [sp, #80]             // 16-byte Folded Reload
	ldp	x26, x25, [sp, #64]             // 16-byte Folded Reload
	ldp	x28, x27, [sp, #48]             // 16-byte Folded Reload
	ldp	x29, x30, [sp, #32]             // 16-byte Folded Reload
	ldp	d9, d8, [sp, #16]               // 16-byte Folded Reload
	ldp	d11, d10, [sp], #128            // 16-byte Folded Reload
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
	ret
.LBB13_132:
	.cfi_restore_state
	mov	w19, #10                        // =0xa
	b	.LBB13_5
.LBB13_133:
	ldr	x0, [x19, #32]
	bl	atoi
	mov	w19, w0
	b	.LBB13_6
.LBB13_134:
	adrp	x0, .L.str
	add	x0, x0, :lo12:.L.str
	adrp	x2, .L__PRETTY_FUNCTION__.main
	add	x2, x2, :lo12:.L__PRETTY_FUNCTION__.main
	adrp	x3, .L.str.9
	add	x3, x3, :lo12:.L.str.9
	mov	w1, #193                        // =0xc1
	bl	__assert2
.LBB13_135:
	adrp	x0, .L.str
	add	x0, x0, :lo12:.L.str
	adrp	x2, .L__PRETTY_FUNCTION__.main
	add	x2, x2, :lo12:.L__PRETTY_FUNCTION__.main
	adrp	x3, .L.str.1
	add	x3, x3, :lo12:.L.str.1
	mov	w1, #163                        // =0xa3
	bl	__assert2
.LBB13_136:
	adrp	x0, .L.str
	add	x0, x0, :lo12:.L.str
	adrp	x2, .L__PRETTY_FUNCTION__.main
	add	x2, x2, :lo12:.L__PRETTY_FUNCTION__.main
	adrp	x3, .L.str.3
	add	x3, x3, :lo12:.L.str.3
	mov	w1, #175                        // =0xaf
	bl	__assert2
.Lfunc_end13:
	.size	main, .Lfunc_end13-main
	.cfi_endproc
                                        // -- End function
	.p2align	2                               // -- Begin function cmpd
	.type	cmpd,@function
cmpd:                                   // @cmpd
	.cfi_startproc
// %bb.0:
	ldr	d0, [x0]
	ldr	d1, [x1]
	fcmp	d0, d1
	cset	w8, gt
	cset	w9, mi
	sub	w0, w8, w9
	ret
.Lfunc_end14:
	.size	cmpd, .Lfunc_end14-cmpd
	.cfi_endproc
                                        // -- End function
	.type	.L.str,@object                  // @.str
	.section	.rodata.str1.1,"aMS",@progbits,1
.L.str:
	.asciz	"tom_t14_g2.c"
	.size	.L.str, 13

	.type	.L__PRETTY_FUNCTION__.main,@object // @__PRETTY_FUNCTION__.main
.L__PRETTY_FUNCTION__.main:
	.asciz	"int main(int, char **)"
	.size	.L__PRETTY_FUNCTION__.main, 23

	.type	.L.str.1,@object                // @.str.1
.L.str.1:
	.asciz	"memcmp(&a, &ref[2 * r + k], 4) == 0"
	.size	.L.str.1, 36

	.type	.L.str.2,@object                // @.str.2
.L.str.2:
	.asciz	"worst < 1e-5"
	.size	.L.str.2, 13

	.type	.L.str.3,@object                // @.str.3
.L.str.3:
	.asciz	"memcmp(o + 2 * r, ref + 2 * r, 8) == 0"
	.size	.L.str.3, 39

	.type	.L.str.4,@object                // @.str.4
.L.str.4:
	.asciz	"identity: g2_k1 and g2_k2 bit-equal to the scalar reference on %d rows x 2 positions; escapes %d of %d pairs (%.2f %%); worst |G2 - float dot| / sum|terms| %.2e\n"
	.size	.L.str.4, 162

	.type	.L.str.5,@object                // @.str.5
.L.str.5:
	.asciz	"0017 k1"
	.size	.L.str.5, 8

	.type	.L.str.6,@object                // @.str.6
.L.str.6:
	.asciz	"0017 k2"
	.size	.L.str.6, 8

	.type	.L.str.7,@object                // @.str.7
.L.str.7:
	.asciz	"G2 k1"
	.size	.L.str.7, 6

	.type	.L.str.8,@object                // @.str.8
.L.str.8:
	.asciz	"G2 k2"
	.size	.L.str.8, 6

	.type	.L.str.9,@object                // @.str.9
.L.str.9:
	.asciz	"memcmp(o + 2 * r, ref + 2 * r, 4 * (a - 1)) == 0"
	.size	.L.str.9, 49

	.type	.L.str.10,@object               // @.str.10
.L.str.10:
	.asciz	"rows %d x %d hot, reps %d, %d trials, one thread (*host*: Apple M4 Pro, relative only)\n"
	.size	.L.str.10, 88

	.type	.L.str.11,@object               // @.str.11
.L.str.11:
	.asciz	"%-8s best ns/w/pos %.5f | time / %s: median %.3f (IQR %.3f to %.3f), best/best %.3f\n"
	.size	.L.str.11, 85

	.type	rs,@object                      // @rs
	.data
	.p2align	3, 0x0
rs:
	.xword	88172645463325252               // 0x139408dcbbf7a44
	.size	rs, 8

	.ident	"Android (13624864, +pgo, -bolt, +lto, -mlgo, based on r530567e) clang version 19.0.1 (https://android.googlesource.com/toolchain/llvm-project 97a699bf4812a18fb657c2779f5296a4ab2694d2)"
	.section	".note.GNU-stack","",@progbits
