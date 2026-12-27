// Two banks of eight lanes match the accumulation order of Foundry's x86 Reader.
// Both the M1 and M1 Pro expose AArch64 Advanced SIMD in a native Linux process.
#pragma once
#include <cmath>
#if defined(__aarch64__) && !defined(REGGIE_SCALAR)
#include <arm_neon.h>
static inline float dot(const float* x,const float* y,int n){
    float32x4_t a=vdupq_n_f32(0), b=a, c=a, d=a;
    int i=0;
    for(;i+15<n;i+=16){
        a=vfmaq_f32(a,vld1q_f32(x+i),vld1q_f32(y+i));
        b=vfmaq_f32(b,vld1q_f32(x+i+4),vld1q_f32(y+i+4));
        c=vfmaq_f32(c,vld1q_f32(x+i+8),vld1q_f32(y+i+8));
        d=vfmaq_f32(d,vld1q_f32(x+i+12),vld1q_f32(y+i+12));
    }
    a=vaddq_f32(a,c); b=vaddq_f32(b,d);
    if(i+7<n){
        a=vfmaq_f32(a,vld1q_f32(x+i),vld1q_f32(y+i));
        b=vfmaq_f32(b,vld1q_f32(x+i+4),vld1q_f32(y+i+4)); i+=8;
    }
    a=vaddq_f32(a,b);
    float s=vaddv_f32(vadd_f32(vget_low_f32(a),vget_high_f32(a)));
    for(;i<n;i++)s+=x[i]*y[i];
    return s;
}
#else
// Portable reference for the same operation order. Used by the host-side tests.
static inline float dot(const float* x,const float* y,int n){
    float lane[16]={};
    int i=0;
    for(;i+15<n;i+=16)
        for(int j=0;j<16;j++)lane[j]=std::fma(x[i+j],y[i+j],lane[j]);
    for(int j=0;j<8;j++)lane[j]+=lane[j+8];
    if(i+7<n){
        for(int j=0;j<8;j++)lane[j]=std::fma(x[i+j],y[i+j],lane[j]);
        i+=8;
    }
    for(int j=0;j<4;j++)lane[j]+=lane[j+4];
    float s=(lane[0]+lane[2])+(lane[1]+lane[3]);
    for(;i<n;i++)s+=x[i]*y[i];
    return s;
}
#endif
