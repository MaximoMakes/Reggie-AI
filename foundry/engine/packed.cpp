// Group-32 RT3 CPU inference. Caller checks the manifest, layout and all weights.
#include <cstdint>
#include <cstddef>
#include <immintrin.h>
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

static inline __m256 f32(__m128i v) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
}
static inline float sum8(__m256 x) {
    __m128 v=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    v=_mm_hadd_ps(v,v); v=_mm_hadd_ps(v,v);
    return _mm_cvtss_f32(v);
}
template<int bits> static void kernel(const float *input, const uint8_t *matrix, const float *bias,
        float *out, int batch, int rows, int cols) {
    const int groups=cols/32;
    auto scale=reinterpret_cast<const float *>(matrix);
    auto codes=matrix+size_t(rows)*groups*sizeof(float);
    const auto mask=_mm_set1_epi8(15),sign=_mm_set1_epi8(8);
    #pragma omp parallel for schedule(static) num_threads(4)
    for (int r=0;r<rows;++r) {
        for(int base=0;base<batch;base+=4) {
            const int len=(batch-base<4)?batch-base:4;
            __m256 acc[4]={};
            for(int g=0;g<groups;++g) {
                size_t pos=size_t(r)*groups+g;
                auto p=reinterpret_cast<const __m128i*>(codes+pos*(bits*4));
                __m128i lo=_mm_loadu_si128(p),hi;
                if constexpr(bits==4) {
                    auto a=_mm_sub_epi8(_mm_xor_si128(_mm_and_si128(lo,mask),sign),sign);
                    auto b=_mm_sub_epi8(_mm_xor_si128(_mm_and_si128(_mm_srli_epi16(lo,4),mask),sign),sign);
                    lo=_mm_unpacklo_epi8(a,b); hi=_mm_unpackhi_epi8(a,b);
                } else hi=_mm_loadu_si128(p+1);
                const auto s=_mm256_set1_ps(scale[pos]);
                const auto a=_mm256_mul_ps(f32(lo),s), b=_mm256_mul_ps(f32(_mm_srli_si128(lo,8)),s);
                const auto d=_mm256_mul_ps(f32(hi),s), e=_mm256_mul_ps(f32(_mm_srli_si128(hi,8)),s);
                for(int j=0;j<len;++j) {
                    auto x=input+size_t(j+base)*cols+32*g;
                    auto first=_mm256_fmadd_ps(a,_mm256_loadu_ps(x),_mm256_mul_ps(b,_mm256_loadu_ps(x+8)));
                    auto last=_mm256_fmadd_ps(d,_mm256_loadu_ps(x+16),_mm256_mul_ps(e,_mm256_loadu_ps(x+24)));
                    acc[j]=_mm256_add_ps(acc[j],_mm256_add_ps(first,last));
                }
            }
            for(int j=0;j<len;++j)out[size_t(base+j)*rows+r]=sum8(acc[j])+bias[r];
        }
    }
}
API int rt3_linear(const float* x,const uint8_t* weights,const float* bias,float* y,
                   int batch,int rows,int cols,int bits,size_t bytes) {
    if(!x||!weights||!bias||!y||cols<=0||cols%32||rows<=0||batch<=0||
       (bits!=4&&bits!=8)||bytes!=size_t(rows)*(cols/32)*(4+4*bits))return 1;
    if(bits==4)kernel<4>(x,weights,bias,y,batch,rows,cols);
    else kernel<8>(x,weights,bias,y,batch,rows,cols);
    return 0;
}
