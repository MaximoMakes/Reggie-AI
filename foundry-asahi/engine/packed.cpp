// Group-32 ReggieTensor 3 projections. Only a single 32-weight group is
// expanded per worker. The owning Reader keeps the mapped bytes alive.
#include <cstdint>
#include <cstddef>
#include <cstring>
#include "vector_dot.h"
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

template<int bits> static void project(const float* x,const uint8_t* matrix,const float* bias,
                                        float* y,int batch,int rows,int cols){
    const int groups=cols/32;
    const auto codes=matrix+size_t(rows)*groups*sizeof(float);
    #if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(4) if(rows>=128)
    #endif
    for(int r=0;r<rows;r++){
        for(int first=0;first<batch;first+=8){
            float sums[8]={};
            const int count=(batch-first<8?batch-first:8);
            for(int g=0;g<groups;g++){
                const size_t index=size_t(r)*groups+g;
                const auto src=codes+index*(bits*4);
                float scale;
                std::memcpy(&scale,matrix+index*sizeof(float),sizeof(float));
                alignas(16) float w[32];
                if constexpr(bits==4){
                    for(int i=0;i<16;i++){
                        const int v=src[i];
                        w[2*i]=float(((v&15)^8)-8)*scale;
                        w[2*i+1]=float(((v>>4)^8)-8)*scale;
                    }
                }else{
                    for(int i=0;i<32;i++)w[i]=float(int(src[i]^128)-128)*scale;
                }
                for(int t=0;t<count;t++)sums[t]+=dot(x+size_t(first+t)*cols+32*g,w,32);
            }
            for(int t=0;t<count;t++)y[size_t(first+t)*rows+r]=sums[t]+bias[r];
        }
    }
}
API int rt3_linear(const float* x,const uint8_t* weights,const float* bias,float* y,
                   int batch,int rows,int cols,int bits,size_t bytes){
    if(!x||!weights||!bias||!y||cols<=0||cols%32||rows<=0||batch<=0||
        (bits!=4&&bits!=8)||bytes!=size_t(rows)*(cols/32)*(4+4*bits))return 1;
    if(bits==4)project<4>(x,weights,bias,y,batch,rows,cols);
    else project<8>(x,weights,bias,y,batch,rows,cols);
    return 0;
}
