// Reggie Reader 6/7, batch one. The host validates weight names, shapes, codecs and digests.
// All pointers refer to host-owned, contiguous CPU arrays for this call only.
#include <immintrin.h>
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
#if defined(_WIN32)
#define EXPORTED extern "C" __declspec(dllexport)
#else
#define EXPORTED extern "C" __attribute__((visibility("default")))
#endif
using F=const float*;
static inline float dot(F x,F y,int n){
    __m256 a=_mm256_setzero_ps(),b=a;
    int i=0;
    for(;i+15<n;i+=16){
        a=_mm256_fmadd_ps(_mm256_loadu_ps(x+i),_mm256_loadu_ps(y+i),a);
        b=_mm256_fmadd_ps(_mm256_loadu_ps(x+i+8),_mm256_loadu_ps(y+i+8),b);
    }
    a=_mm256_add_ps(a,b);
    if(i+7<n){a=_mm256_fmadd_ps(_mm256_loadu_ps(x+i),_mm256_loadu_ps(y+i),a);i+=8;}
    __m128 v=_mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
    v=_mm_add_ps(v,_mm_movehl_ps(v,v));
    float sum=_mm_cvtss_f32(_mm_add_ss(v,_mm_shuffle_ps(v,v,1)));
    for(;i<n;i++)sum+=x[i]*y[i];
    return sum;
}
static inline void project(F x,F w,F b,float *out,int n,int m){
    for(int i=0;i<m;i++)out[i]=dot(x,w+i*n,n)+b[i];
}
static void block(F x,F const* w,float *out,int n,int inner,int h){
    float a[128];
    project(x,w[0],w[1],a,n,inner);
    for(int i=0;i<inner;i++)a[i]=.5f*a[i]*(1.f+std::erf(a[i]*.7071067811865475f));
    project(a,w[2],w[3],out,inner,h);
    float sum=0,v=0;
    for(int i=0;i<h;i++)sum+=out[i];
    float mean=sum/h;
    for(int i=0;i<h;i++){out[i]-=mean;v+=out[i]*out[i];}
    float inv=1.f/std::sqrt(v/h+1.e-5f);
    for(int i=0;i<h;i++)out[i]=out[i]*inv*w[4][i]+w[5][i];
}
static inline void plus(float* dest,F src,int n,float scale=1.f){
    for(int j=0;j<n;j++)dest[j]+=src[j]*scale;
}
static inline float sigmoid(float x){return .5f*(std::tanh(.5f*x)+1.f);}
EXPORTED int reggie_reader_v1(int h,int vocab,int n,int steps,int linked,F const* w,
        const int32_t *ids,const int32_t *loc,F features,F links,int32_t *result){
    if((h!=48 && h!=64 && h!=96)||vocab<10||n<1||n>192||steps<1||steps>12)return -1;
    try{
        const int inner=h+h/3;
        int count[10]={};
        float norm[10]={},pool[960]={},summary[960]={},lines[960]={},total[96]={};
        float question[96],state[96],in[384],gate[288],rec[288],q[96],score[192],logits[10];
        std::vector<float> z(n*62),hidden(n*h),key(n*h);
        for(int i=0;i<n;i++){
            if(loc[i]<0||loc[i]>8||ids[i]<1||ids[i]>=vocab)return -2;
            count[loc[i]]++;
            std::copy_n(w[0]+ids[i]*48,48,z.data()+62*i);
            std::copy_n(features+i*14,14,z.data()+62*i+48);
        }
        for(int l=0;l<10;l++)norm[l]=1.f/std::sqrt(float(std::max(1,count[l])));
        for(int i=0;i<n;i++){
            std::fill_n(in,186,0.f);
            for(int j=std::max(0,i-1);j<std::min(n,i+2);j++)
                if(loc[j]==loc[i])std::copy_n(z.data()+j*62,62,in+62*(j-i+1));
            float* row=hidden.data()+i*h;
            block(in,w+5,row,186,h,h);
            plus(pool+loc[i]*h,row,h,norm[loc[i]]);
        }
        project(pool,w[23],w[24],question,h,h);
        for(int i=0;i<n;i++){
            float* row=hidden.data()+i*h;
            std::copy_n(row,h,in);
            std::copy_n(pool+loc[i]*h,h,in+h);
            std::copy_n(question,h,in+2*h);
            std::fill_n(in+3*h,h,0.f);
            if(linked)for(int l=1;l<9;l++)if(links[10*i+l]!=0)plus(in+3*h,pool+l*h,h,links[10*i+l]);
            block(in,w+11,row,4*h,inner,h);
            plus(summary+loc[i]*h,row,h,norm[loc[i]]);
        }
        for(int l=1;l<9;l++)plus(total,summary+l*h,h);
        std::copy_n(summary,h,in+h);
        std::copy_n(total,h,in+2*h);
        for(int l=1;l<9;l++)if(count[l]){
            std::copy_n(summary+l*h,h,in);block(in,w+17,lines+l*h,3*h,inner,h);
        }
        std::fill_n(in,h,0.f);
        for(int l=1;l<9;l++)plus(in,lines+l*h,h);
        project(in,w[27],w[28],state,2*h,h);
        for(int j=0;j<h;j++)state[j]=std::tanh(state[j]);
        for(int i=0;i<n;i++){
            std::copy_n(hidden.data()+i*h,h,in);
            std::copy_n(lines+loc[i]*h,h,in+h);
            project(in,w[29],w[30],key.data()+i*h,2*h,h);
        }
        int token=1;
        for(int step=0;step<steps;step++){
            project(w[0]+token*48,w[1],w[3],gate,48,3*h);
            project(state,w[2],w[4],rec,h,3*h);
            for(int j=0;j<h;j++){
                float r=sigmoid(gate[j]+rec[j]),u=sigmoid(gate[h+j]+rec[h+j]);
                float a=std::tanh(gate[2*h+j]+r*rec[2*h+j]);
                state[j]=a+u*(state[j]-a);
            }
            project(state,w[25],w[26],q,h,h);
            float top=-1.e5f;int best=0;
            for(int i=0;i<n;i++){
                score[i]=(loc[i] && ids[i]!=5)?dot(q,key.data()+i*h,h)/std::sqrt(float(h)):-1.e5f;
                if(score[i]>top){top=score[i];best=i;}
            }
            float denom=0;
            for(int i=0;i<n;i++){score[i]=std::exp(score[i]-top);denom+=score[i];}
            std::copy_n(state,h,in);std::fill_n(in+h,h,0.f);
            for(int i=0;i<n;i++)plus(in+h,key.data()+i*h,h,score[i]/denom);
            project(in,w[31],w[32],logits,2*h,10);
            int id=2;
            for(int j=7;j<10;j++)if(logits[j]>logits[id])id=j;
            if(!std::isfinite(logits[id])||!std::isfinite(top))return -3;
            int k=logits[id]>=top?id:10+best;
            result[step]=k;
            if(k==2)return step+1;
            // Unknown is lowercased by the tokenizer and maps to the ordinary word embedding.
            token=k<10?(k==8?3:k):ids[best];
        }
        return steps;
    }catch(...){return -4;}
}
