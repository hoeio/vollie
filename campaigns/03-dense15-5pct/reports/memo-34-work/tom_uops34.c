// inner loops only, 128 weights (4 blocks or one 4-row group) per iteration; for a static Cortex-A78 pipe count (memo-34, Tom)
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>
typedef struct { uint16_t d; uint8_t q[16]; } b4; typedef struct { __fp16 d[4]; uint8_t q[64]; } b44; typedef struct { uint16_t d; int8_t q[32]; } q8;
#define P(x,y,c) vdotq_s32(vdotq_s32(vld1q_s32(c),vreinterpretq_s8_u8(lo),vld1q_s8((y)->q)),vreinterpretq_s8_u8(hi),vld1q_s8((y)->q+16))
#define NOSUB(K) void nosub##K(int nb,float32x4_t*o,const b4*x,const q8*const*y,const int32_t*const*c,const float*const*dy){float32x4_t s0[K],s1[K];for(int j=0;j<K;j++)s0[j]=s1[j]=vdupq_n_f32(0);const uint8x16_t m=vdupq_n_u8(15); \
 for(int b=0;b+1<nb;b+=2)for(int t=0;t<2;t++){const uint8x16_t v=vld1q_u8(x[b+t].q),lo=vandq_u8(v,m),hi=vshrq_n_u8(v,4);__fp16 h;memcpy(&h,&x[b+t].d,2);const float d=h; \
 for(int j=0;j<K;j++){float32x4_t f=vcvtq_f32_s32(P(lo,&y[j][b+t],c[j]+4*(b+t)));if(t)s1[j]=vmlaq_n_f32(s1[j],f,d*dy[j][b+t]);else s0[j]=vmlaq_n_f32(s0[j],f,d*dy[j][b+t]);}} for(int j=0;j<K;j++){o[2*j]=s0[j];o[2*j+1]=s1[j];}}
NOSUB(1) NOSUB(2)
#define S1(K,t,S) {const uint8x16_t v=vld1q_u8(x[b+t].q),lo=vandq_u8(v,m),hi=vshrq_n_u8(v,4);for(int j=0;j<K;j++)S[j]=vfmaq_laneq_f32(S[j],vsubq_f32(vreinterpretq_f32_s32(P(lo,&y[j][b+t],c[j]+4*(b+t))),mf),sc[j],t);}
#define B1S(K) void b1s##K(int nb,float32x4_t*o,const b4*x,const q8*const*y,const int32_t*const*c,const float*const*dy){float32x4_t s0[K],s1[K];for(int j=0;j<K;j++)s0[j]=s1[j]=vdupq_n_f32(0);const uint8x16_t m=vdupq_n_u8(15);const float32x4_t mf=vdupq_n_f32(12582912.f); \
 for(int b=0;b+3<nb;b+=4){uint64_t h=(uint64_t)x[b].d|(uint64_t)x[b+1].d<<16|(uint64_t)x[b+2].d<<32|(uint64_t)x[b+3].d<<48;__asm__("":"+r"(h));const float32x4_t w=vcvt_f32_f16(vreinterpret_f16_u64(vcreate_u64(h)));float32x4_t sc[K];for(int j=0;j<K;j++)sc[j]=vmulq_f32(w,vld1q_f32(dy[j]+b)); \
 { S1(K,0,s0) S1(K,1,s1) S1(K,2,s0) S1(K,3,s1) } } for(int j=0;j<K;j++){o[2*j]=s0[j];o[2*j+1]=s1[j];}}
B1S(1) B1S(2)
#define Q4(K,i) {const uint8x16_t v=vld1q_u8(x[b].q+16*i);const int8x16_t L=vreinterpretq_s8_u8(vshlq_n_u8(v,4)),H=vreinterpretq_s8_u8(vandq_u8(v,m));for(int j=0;j<K;j++){a[j]=vdotq_laneq_s32(a[j],L,l[j],i);a[j]=vdotq_laneq_s32(a[j],H,h[j],i);}}
#define R4(K) void r4##K(int nb,float32x4_t*o,const b44*x,const q8*const*y,const int32_t*const*c,const float*const*dy){float32x4_t s[K];for(int j=0;j<K;j++)s[j]=vdupq_n_f32(0);const uint8x16_t m=vdupq_n_u8(0xF0); \
 for(int b=0;b<nb;b++){int32x4_t a[K];for(int j=0;j<K;j++)a[j]=vdupq_n_s32(0);int8x16_t l[K],h[K];for(int j=0;j<K;j++){l[j]=vld1q_s8(y[j][b].q);h[j]=vld1q_s8(y[j][b].q+16);} const float32x4_t d=vcvt_f32_f16(vld1_f16(x[b].d)); \
 {Q4(K,0) Q4(K,1) Q4(K,2) Q4(K,3)} for(int j=0;j<K;j++)s[j]=vfmaq_f32(s[j],vcvtq_n_f32_s32(a[j],4),vmulq_n_f32(d,dy[j][b]));} for(int j=0;j<K;j++)o[j]=s[j];}
R4(1) R4(2)
// 3-bit, 128 weights in 48 B: six nibble vectors hold a 3-bit index plus a spare bit; the spare bits of three vectors make the index of the 4th
typedef struct { uint16_t d[4]; uint8_t q[48]; } p8;
#define T1(u) vqtbl1q_s8(T,u)
#define W8 const uint8x16_t v0=vld1q_u8(q),v1=vld1q_u8(q+16),v2=vld1q_u8(q+32); \
 const int8x16_t w0=T1(vandq_u8(v0,m)),w1=T1(vshrq_n_u8(v0,4)),w2=T1(vandq_u8(v1,m)),w3=T1(vshrq_n_u8(v1,4)),w4=T1(vandq_u8(v2,m)),w5=T1(vshrq_n_u8(v2,4)); \
 const uint8x16_t g=vsriq_n_u8(vsriq_n_u8(v0,v1,1),v2,2); /* spare bits of the high nibbles in bits 7..5, of the low ones in 3..1 */ \
 const int8x16_t w7=T1(vshrq_n_u8(g,5)),w6=T1(vandq_u8(g,m));
#define F1(j,S,A,B,t) S[j]=vfmaq_laneq_f32(S[j],vsubq_f32(vreinterpretq_f32_s32(vdotq_s32(vdotq_s32(vld1q_s32(c[j]+4*(b+t)),A,vld1q_s8(y[j][b+t].q)),B,vld1q_s8(y[j][b+t].q+16))),mf),sc,t);
void p81(int nb,float32x4_t*o,const p8*x,const q8*const*y,const int32_t*const*c,const float*const*dy){float32x4_t s0[1]={vdupq_n_f32(0)},s1[1]={s0[0]};const uint8x16_t m=vdupq_n_u8(15);const float32x4_t mf=vdupq_n_f32(12582912.f);const int8x16_t T=vld1q_s8((const int8_t*)o);
 for(int b=0;b<nb;b+=4,x++){uint64_t h;memcpy(&h,x->d,8);const float32x4_t sc=vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u64(vcreate_u64(h))),vld1q_f32(dy[0]+b));const uint8_t*q=x->q;W8 F1(0,s0,w0,w1,0) F1(0,s1,w2,w3,1) F1(0,s0,w4,w5,2) F1(0,s1,w6,w7,3)} o[0]=s0[0];o[1]=s1[0];}
// the same 3-bit decode on four interleaved rows
#define D2(A,B,i) a=vdotq_laneq_s32(a,A,l,i);a=vdotq_laneq_s32(a,B,hh,i);
void p84(int nb,float32x4_t*o,const p8*x,const q8*const*y,const int32_t*const*c,const float*const*dy){float32x4_t s=vdupq_n_f32(0);const uint8x16_t m=vdupq_n_u8(15);const int8x16_t T=vld1q_s8((const int8_t*)o);
 for(int b=0;b<nb;b++,x++){int32x4_t a=vdupq_n_s32(0);const int8x16_t l=vld1q_s8(y[0][b].q),hh=vld1q_s8(y[0][b].q+16);const uint8_t*q=x->q;W8 D2(w0,w1,0) D2(w2,w3,1) D2(w4,w5,2) D2(w6,w7,3) s=vfmaq_f32(s,vcvtq_n_f32_s32(a,4),vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x->d))),dy[0][b]));} o[0]=s;}
