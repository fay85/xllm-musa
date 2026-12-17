// Native MUSA implementation of the BF16 MegaMHC boundary contract.
// Launchers allocate nothing, honor the supplied stream and return MUSA errors.
// Single-kernel decode uses caller-owned row counters; multi-kernel ABI is retained.
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <sqmma.h>
#include <cmath>
#include <musa/atomic>
#include "megamhc.h"
using bf16=__mt_bfloat16;
constexpr int H=5120, K=20480, N=24, SPLITS=20;
__device__ __forceinline__ float f32(bf16 v){return __bfloat162float(v);}
__device__ __forceinline__ bf16 bf(float v){return __float2bfloat16_rn(v);}
__device__ __forceinline__ float warp_sum(float v){
  for(int d=16;d;d/=2)v+=__shfl_down_sync(0xffffffff,v,d);
  return v;
}
__device__ __forceinline__ float block_sum(float v,float* tmp){
  v=warp_sum(v);int lane=threadIdx.x%32,warp=threadIdx.x/32;
  if(!lane)tmp[warp]=v;__syncthreads();
  v=threadIdx.x<blockDim.x/32?tmp[lane]:0.f;
  if(!warp)v=warp_sum(v);
  return v;
}

template<int TILE>
__global__ void megamhc_post_stats(const bf16* __restrict__ x,const bf16* __restrict__ r,
 const float* __restrict__ prev,const float* __restrict__ post,const float* __restrict__ comb,
 bf16* __restrict__ z,bf16* __restrict__ u,float* __restrict__ stats){
  int row=blockIdx.x,part=blockIdx.y,t=threadIdx.x;
  float zs=0.f,us=0.f;
  float p[4],q[4],cm[16];
  #pragma unroll
  for(int c=0;c<4;c++){p[c]=prev[row*4+c];q[c]=post[row*4+c];}
  #pragma unroll
  for(int c=0;c<16;c++)cm[c]=comb[row*16+c];
  #pragma unroll
  for(int offset=0;offset<TILE;offset+=128){
    int h=part*TILE+t+offset;
    float rv[4];
    #pragma unroll
    for(int c=0;c<4;c++)rv[c]=f32(r[(row*4+c)*H+h]);
    float xv=f32(x[row*H+h]),collapsed=0.f;
    #pragma unroll
    for(int j=0;j<4;j++){
      float v=fmaf(q[j],xv,cm[j]*rv[0]);
      #pragma unroll
      for(int i=1;i<4;i++)v=fmaf(cm[i*4+j],rv[i],v);
      bf16 rounded=bf(v);v=f32(rounded);z[(row*4+j)*H+h]=rounded;
      zs=fmaf(v,v,zs);collapsed=collapsed+p[j]*v;
    }
    bf16 rounded=bf(collapsed);u[row*H+h]=rounded;
    float v=f32(rounded);us=fmaf(v,v,us);
  }
  __shared__ float tmp[8];
  float sz=block_sum(zs,tmp);
  if(t==0)stats[(row*20+part)*2]=sz;
  __syncthreads();
  float su=block_sum(us,tmp);
  if(t==0)stats[(row*20+part)*2+1]=su;
}


template<int TILE>
__global__ void megamhc_post_stats_vec(const bf16* __restrict__ x,const bf16* __restrict__ r,
 const float* __restrict__ prev,const float* __restrict__ post,const float* __restrict__ comb,
 bf16* __restrict__ z,bf16* __restrict__ u,float* __restrict__ stats){
  int row=blockIdx.x,part=blockIdx.y,t=threadIdx.x;
  float zs=0.f,us=0.f;
  float p[4],q[4],cm[16];
  #pragma unroll
  for(int c=0;c<4;c++){p[c]=prev[row*4+c];q[c]=post[row*4+c];}
  #pragma unroll
  for(int c=0;c<16;c++)cm[c]=comb[row*16+c];
  #pragma unroll
  for(int offset=0;offset<TILE;offset+=512){
    int h=part*TILE+t*4+offset;
    float4 rv[4];
    #pragma unroll
    for(int c=0;c<4;c++)rv[c]=__bfloat1642float4(*(__mt_bfloat164*)(r+(row*4+c)*H+h));
    float4 xv=__bfloat1642float4(*(__mt_bfloat164*)(x+row*H+h));
    float4 collapsed=make_float4(0,0,0,0);
    #pragma unroll
    for(int j=0;j<4;j++){
      float4 v;
      // Explicit FMA and BF16 rounding follow the original scalar contract.
      v.x=fmaf(q[j],xv.x,cm[j]*rv[0].x);
v.x=fmaf(cm[1*4+j],rv[1].x,v.x);
v.x=fmaf(cm[2*4+j],rv[2].x,v.x);
v.x=fmaf(cm[3*4+j],rv[3].x,v.x);
v.y=fmaf(q[j],xv.y,cm[j]*rv[0].y);
v.y=fmaf(cm[1*4+j],rv[1].y,v.y);
v.y=fmaf(cm[2*4+j],rv[2].y,v.y);
v.y=fmaf(cm[3*4+j],rv[3].y,v.y);
v.z=fmaf(q[j],xv.z,cm[j]*rv[0].z);
v.z=fmaf(cm[1*4+j],rv[1].z,v.z);
v.z=fmaf(cm[2*4+j],rv[2].z,v.z);
v.z=fmaf(cm[3*4+j],rv[3].z,v.z);
v.w=fmaf(q[j],xv.w,cm[j]*rv[0].w);
v.w=fmaf(cm[1*4+j],rv[1].w,v.w);
v.w=fmaf(cm[2*4+j],rv[2].w,v.w);
v.w=fmaf(cm[3*4+j],rv[3].w,v.w);
      __mt_bfloat164 rounded=__float42bfloat164_rn(v);
      v=__bfloat1642float4(rounded);
      *(__mt_bfloat164*)(z+(row*4+j)*H+h)=rounded;
      zs=fmaf(v.x,v.x,zs);collapsed.x=collapsed.x+p[j]*v.x;
zs=fmaf(v.y,v.y,zs);collapsed.y=collapsed.y+p[j]*v.y;
zs=fmaf(v.z,v.z,zs);collapsed.z=collapsed.z+p[j]*v.z;
zs=fmaf(v.w,v.w,zs);collapsed.w=collapsed.w+p[j]*v.w;
    }
    __mt_bfloat164 rounded=__float42bfloat164_rn(collapsed);
    *(__mt_bfloat164*)(u+row*H+h)=rounded;
    float4 v=__bfloat1642float4(rounded);
    us=fmaf(v.x,v.x,us);
us=fmaf(v.y,v.y,us);
us=fmaf(v.z,v.z,us);
us=fmaf(v.w,v.w,us);
  }
  __shared__ float tmp[8];
  float sz=block_sum(zs,tmp);
  if(t==0)stats[(row*20+part)*2]=sz;
  __syncthreads();
  float su=block_sum(us,tmp);
  if(t==0)stats[(row*20+part)*2+1]=su;
}

// Vectorized GEMV: each lane loads four consecutive k for z and w per step,
// cutting L1/LSU instruction count 4x while keeping the original mapping.
__global__ void megamhc_projection_vector(const bf16* z,const float* w,float* partial,int rows){
  int row=blockIdx.x,split=blockIdx.z,j=blockIdx.y*4+threadIdx.x/32;
  int lane=threadIdx.x%32;
  float sum=0.f;
  #pragma unroll
  for(int q=0;q<8;q++){
    int k=split*1024+q*128+lane*4;
    float4 zv=__bfloat1642float4(*(const __mt_bfloat164*)(z+row*K+k));
    float4 wv=*(const float4*)(w+j*K+k);
    sum=fmaf(zv.x,wv.x,sum);sum=fmaf(zv.y,wv.y,sum);
    sum=fmaf(zv.z,wv.z,sum);sum=fmaf(zv.w,wv.w,sum);
  }
  sum=warp_sum(sum);
  if(!lane)partial[(split*rows+row)*24+j]=sum;
}

__global__ void __launch_bounds__(128,1) megamhc_projection_m64(const bf16* z,const float* w,float* partial,int rows){
  extern __shared__ __align__(4096) unsigned char storage[];
  bf16* wh=(bf16*)(storage+0);
  bf16* wl=(bf16*)(storage+4096);
  bf16* wm=(bf16*)(storage+8192);
  bf16* xs=(bf16*)(storage+12288);
  int tid=threadIdx.x;
  int rb=blockIdx.x*64,split=blockIdx.y;
  // MP31 SQMMA is a 128-thread warp-squad instruction. Its 64x32 result
  // assigns sixteen FP32 accumulator elements to each thread (MUTLASS CLayout).
  __align__(16) float high[16]={},middle[16]={},low[16]={};
  int da=((int)__cvta_generic_to_shared(xs)&0x3ffff)|(5<<18)|(1<<21);
  int dh=((int)__cvta_generic_to_shared(wh)&0x3ffff)|(5<<18)|(1<<21);
  int dm=((int)__cvta_generic_to_shared(wm)&0x3ffff)|(5<<18)|(1<<21);
  int dl=((int)__cvta_generic_to_shared(wl)&0x3ffff)|(5<<18)|(1<<21);
  for(int step=0;step<16;step++){
    int kb=split*1024+step*64;
    #pragma unroll
    for(int tile=0;tile<4;tile++){
      int row=tile*16+tid/8,k=(tid%8)*8,i=row*64+k;
      uint4 v=rb+row<rows?*(const uint4*)(z+(rb+row)*K+kb+k):make_uint4(0,0,0,0);
      *(uint4*)(xs+(i^(((i/128)&15)*8)))=v;
    }
    #pragma unroll
    for(int tile=0;tile<4;tile++){
      int row=tile*8+tid/16,k=(tid%16)*4,i=row*64+k;
      float4 v=row<24?*(const float4*)(w+row*K+kb+k):make_float4(0,0,0,0);
      __mt_bfloat164 hi=__float42bfloat164_rn(v);
      float4 h=__bfloat1642float4(hi);
      float4 rem=make_float4(v.x-h.x,v.y-h.y,v.z-h.z,v.w-h.w);
      __mt_bfloat164 mid=__float42bfloat164_rn(rem);
      float4 m=__bfloat1642float4(mid);
      __mt_bfloat164 lo=__float42bfloat164_rn(make_float4(rem.x-m.x,rem.y-m.y,rem.z-m.z,rem.w-m.w));
      int si=i^(((i/128)&15)*8);
      *(__mt_bfloat164*)(wh+si)=hi;*(__mt_bfloat164*)(wm+si)=mid;*(__mt_bfloat164*)(wl+si)=lo;
    }
    asm volatile("" ::: "memory");
    __syncthreads();
    __musa_sqmma_m64n32_mma((int*)high,&da,&dh,(int*)high,0,1,0,0,1,0,64,3);
    __musa_sqmma_m64n32_mma((int*)middle,&da,&dm,(int*)middle,0,1,0,0,1,0,64,3);
    __musa_sqmma_m64n32_mma((int*)low,&da,&dl,(int*)low,0,1,0,0,1,0,64,3);
    __musa_sqmma_wait();
    __syncthreads();
  }
  #pragma unroll
  for(int i=0;i<16;i++){
    int row=(tid/8)%4+4*(tid/32)+16*(i/4);
    int j=tid%8+8*(i%2)+16*((i/2)%2);
    if(rb+row<rows && j<24)partial[(split*rows+rb+row)*24+j]=high[i]+(middle[i]+low[i]);
  }
}

__global__ void megamhc_pack_weights(const float* __restrict__ w,bf16* __restrict__ packed){
  int i=(blockIdx.x*blockDim.x+threadIdx.x)*4;
  if(i>=24*K)return;
  float4 v=*(const float4*)(w+i);
  __mt_bfloat164 hi=__float42bfloat164_rn(v);
  float4 h=__bfloat1642float4(hi);
  float4 rem=make_float4(v.x-h.x,v.y-h.y,v.z-h.z,v.w-h.w);
  __mt_bfloat164 mid=__float42bfloat164_rn(rem);
  float4 m=__bfloat1642float4(mid);
  __mt_bfloat164 lo=__float42bfloat164_rn(make_float4(rem.x-m.x,rem.y-m.y,rem.z-m.z,rem.w-m.w));
  *(__mt_bfloat164*)(packed+i)=hi;
  *(__mt_bfloat164*)(packed+24*K+i)=mid;
  *(__mt_bfloat164*)(packed+48*K+i)=lo;
}
__global__ void __launch_bounds__(128,1) megamhc_projection_packed_m64(const bf16* z,const bf16* w,float* partial,int rows){
  extern __shared__ __align__(4096) unsigned char storage[];
  bf16* wh=(bf16*)(storage+0);
  bf16* wl=(bf16*)(storage+4096);
  bf16* wm=(bf16*)(storage+8192);
  bf16* xs=(bf16*)(storage+12288);
  int tid=threadIdx.x;
  int rb=blockIdx.x*64,split=blockIdx.y;
  // MP31 SQMMA is a 128-thread warp-squad instruction. Its 64x32 result
  // assigns sixteen FP32 accumulator elements to each thread (MUTLASS CLayout).
  __align__(16) float high[16]={},middle[16]={},low[16]={};
  int da=((int)__cvta_generic_to_shared(xs)&0x3ffff)|(5<<18)|(1<<21);
  int dh=((int)__cvta_generic_to_shared(wh)&0x3ffff)|(5<<18)|(1<<21);
  int dm=((int)__cvta_generic_to_shared(wm)&0x3ffff)|(5<<18)|(1<<21);
  int dl=((int)__cvta_generic_to_shared(wl)&0x3ffff)|(5<<18)|(1<<21);
  for(int step=0;step<16;step++){
    int kb=split*1024+step*64;
    #pragma unroll
    for(int tile=0;tile<4;tile++){
      int row=tile*16+tid/8,k=(tid%8)*8,i=row*64+k;
      uint4 v=rb+row<rows?*(const uint4*)(z+(rb+row)*K+kb+k):make_uint4(0,0,0,0);
      *(uint4*)(xs+(i^(((i/128)&15)*8)))=v;
    }
    #pragma unroll
    for(int tile=0;tile<4;tile++){
      int row=tile*8+tid/16,k=(tid%16)*4,i=row*64+k;
      __mt_bfloat164 hi=__float42bfloat164_rn(make_float4(0,0,0,0));
      __mt_bfloat164 mid=hi,lo=hi;
      if(row<24){
        const bf16* p=w+row*K+kb+k;
        hi=*(const __mt_bfloat164*)p;
        mid=*(const __mt_bfloat164*)(p+24*K);
        lo=*(const __mt_bfloat164*)(p+48*K);
      }
      int si=i^(((i/128)&15)*8);
      *(__mt_bfloat164*)(wh+si)=hi;*(__mt_bfloat164*)(wm+si)=mid;*(__mt_bfloat164*)(wl+si)=lo;
    }
    asm volatile("" ::: "memory");
    __syncthreads();
    __musa_sqmma_m64n32_mma((int*)high,&da,&dh,(int*)high,0,1,0,0,1,0,64,3);
    __musa_sqmma_m64n32_mma((int*)middle,&da,&dm,(int*)middle,0,1,0,0,1,0,64,3);
    __musa_sqmma_m64n32_mma((int*)low,&da,&dl,(int*)low,0,1,0,0,1,0,64,3);
    __musa_sqmma_wait();
    __syncthreads();
  }
  #pragma unroll
  for(int i=0;i<16;i++){
    int row=(tid/8)%4+4*(tid/32)+16*(i/4);
    int j=tid%8+8*(i%2)+16*((i/2)%2);
    if(rb+row<rows && j<24)partial[(split*rows+rb+row)*24+j]=high[i]+(middle[i]+low[i]);
  }
}


__global__ void __launch_bounds__(128,1) megamhc_projection_norm_tasks(const bf16* z,const bf16* w,float* partial,int rows,
 const bf16* __restrict__ u,const float* __restrict__ stats,const bf16* __restrict__ weight,
 bf16* __restrict__ y,float eps){
  int group=blockIdx.x/84,task=blockIdx.x%84;
  if(task>=20){
    int row=group*64+task-20,t=threadIdx.x;
    if(row>=rows)return;
    float sq=0.f;
    #pragma unroll
    for(int part=0;part<5;part++)sq+=stats[(row*20+part)*2+1];
    float mean=sq*(1.f/H)+eps,inv=rsqrtf(mean);
    inv=inv*fmaf(-(0.5f*mean)*inv,inv,1.5f);
    #pragma unroll
    for(int i=0;i<H;i+=512){
      int h=t*4+i;
      float4 v=__bfloat1642float4(*(const __mt_bfloat164*)(u+row*H+h));
      float4 q=__bfloat1642float4(*(const __mt_bfloat164*)(weight+h));
      v.x=(v.x*inv)*q.x;v.y=(v.y*inv)*q.y;
      v.z=(v.z*inv)*q.z;v.w=(v.w*inv)*q.w;
      *(__mt_bfloat164*)(y+row*H+h)=__float42bfloat164_rn(v);
    }
    return;
  }

  extern __shared__ __align__(4096) unsigned char storage[];
  bf16* wh=(bf16*)(storage+0);
  bf16* wl=(bf16*)(storage+4096);
  bf16* wm=(bf16*)(storage+8192);
  bf16* xs=(bf16*)(storage+12288);
  int tid=threadIdx.x;
  int rb=group*64,split=task;
  // MP31 SQMMA is a 128-thread warp-squad instruction. Its 64x32 result
  // assigns sixteen FP32 accumulator elements to each thread (MUTLASS CLayout).
  __align__(16) float high[16]={},middle[16]={},low[16]={};
  int da=((int)__cvta_generic_to_shared(xs)&0x3ffff)|(5<<18)|(1<<21);
  int dh=((int)__cvta_generic_to_shared(wh)&0x3ffff)|(5<<18)|(1<<21);
  int dm=((int)__cvta_generic_to_shared(wm)&0x3ffff)|(5<<18)|(1<<21);
  int dl=((int)__cvta_generic_to_shared(wl)&0x3ffff)|(5<<18)|(1<<21);
  for(int step=0;step<16;step++){
    int kb=split*1024+step*64;
    #pragma unroll
    for(int tile=0;tile<4;tile++){
      int row=tile*16+tid/8,k=(tid%8)*8,i=row*64+k;
      uint4 v=rb+row<rows?*(const uint4*)(z+(rb+row)*K+kb+k):make_uint4(0,0,0,0);
      *(uint4*)(xs+(i^(((i/128)&15)*8)))=v;
    }
    #pragma unroll
    for(int tile=0;tile<4;tile++){
      int row=tile*8+tid/16,k=(tid%16)*4,i=row*64+k;
      __mt_bfloat164 hi=__float42bfloat164_rn(make_float4(0,0,0,0));
      __mt_bfloat164 mid=hi,lo=hi;
      if(row<24){
        const bf16* p=w+row*K+kb+k;
        hi=*(const __mt_bfloat164*)p;
        mid=*(const __mt_bfloat164*)(p+24*K);
        lo=*(const __mt_bfloat164*)(p+48*K);
      }
      int si=i^(((i/128)&15)*8);
      *(__mt_bfloat164*)(wh+si)=hi;*(__mt_bfloat164*)(wm+si)=mid;*(__mt_bfloat164*)(wl+si)=lo;
    }
    asm volatile("" ::: "memory");
    __syncthreads();
    __musa_sqmma_m64n32_mma((int*)high,&da,&dh,(int*)high,0,1,0,0,1,0,64,3);
    __musa_sqmma_m64n32_mma((int*)middle,&da,&dm,(int*)middle,0,1,0,0,1,0,64,3);
    __musa_sqmma_m64n32_mma((int*)low,&da,&dl,(int*)low,0,1,0,0,1,0,64,3);
    __musa_sqmma_wait();
    __syncthreads();
  }
  #pragma unroll
  for(int i=0;i<16;i++){
    int row=(tid/8)%4+4*(tid/32)+16*(i/4);
    int j=tid%8+8*(i%2)+16*((i/2)%2);
    if(rb+row<rows && j<24)partial[(split*rows+rb+row)*24+j]=high[i]+(middle[i]+low[i]);
  }
}


__device__ __forceinline__ float shuffle(float v,int lane){return __shfl_sync(0xffffffff,v,lane);}
__device__ __forceinline__ float ordered_sum4(float v,int base,int stride){
  return ((shuffle(v,base)+shuffle(v,base+stride))+shuffle(v,base+2*stride))+shuffle(v,base+3*stride);
}
__global__ void megamhc_mix_finish(const float* __restrict__ partial,const float* __restrict__ stats,
 const float* __restrict__ s,const float* __restrict__ b,float* __restrict__ p,
 float* __restrict__ q,float* __restrict__ c,int rows,float eps,int stats_parts){
  int lane=threadIdx.x%32,row=blockIdx.x*4+threadIdx.x/32;
  if(row>=rows)return; // Entire warps exit together; shuffle sources remain active.
  float sq=0.f,v=0.f;
  if(lane==0){
    for(int part=0;part<stats_parts;part++)sq+=stats[(row*20+part)*2];
  }
  float inv=rsqrtf(shuffle(sq,0)*(1.f/K)+eps);
  if(lane<24){
    #pragma unroll
    for(int part=0;part<20;part++)v+=partial[(part*rows+row)*24+lane];
  }
  v=v*inv;
  if(lane<4)p[row*4+lane]=1.f/(1.f+__expf(-(v*s[0]+b[lane])))+1e-6f;
  if(lane>=4 && lane<8)q[row*4+lane-4]=2.f*(1.f/(1.f+__expf(-(v*s[1]+b[lane]))));
  int cell=lane%16,rb=(cell/4)*4,col=cell%4;
  float z=shuffle(v,cell+8)*s[2]+b[cell+8];
  float mx=fmaxf(fmaxf(shuffle(z,rb),shuffle(z,rb+1)),fmaxf(shuffle(z,rb+2),shuffle(z,rb+3)));
  z=__expf(z-mx);
  z=z/ordered_sum4(z,rb,1)+1e-6f;
  for(int it=0;it<20;it++){
    if(it)z=z/(ordered_sum4(z,rb,1)+1e-6f);
    z=z/(ordered_sum4(z,col,4)+1e-6f);
  }
  if(lane<16)c[row*16+lane]=z;
}

template<int PARTS,int STATS>
__global__ void megamhc_norm_finish(const bf16* __restrict__ u,const float* __restrict__ stats,
 const bf16* __restrict__ weight,bf16* __restrict__ y,float eps){
  int row=blockIdx.x,h=blockIdx.y*(H/PARTS)+threadIdx.x;
  float sq=0.f;
  #pragma unroll
  for(int part=0;part<STATS;part++)sq+=stats[(row*20+part)*2+1];
  float mean=sq*(1.f/H)+eps,inv=rsqrtf(mean);
  inv=inv*fmaf(-(0.5f*mean)*inv,inv,1.5f);
  #pragma unroll
  for(int i=0;i<H/PARTS;i+=128){int h1=h+i;y[row*H+h1]=bf((f32(u[row*H+h1])*inv)*f32(weight[h1]));}
}


template<int STATS>
__global__ void megamhc_norm_vec(const bf16* __restrict__ u,const float* __restrict__ stats,
 const bf16* __restrict__ weight,bf16* __restrict__ y,float eps){
  int row=blockIdx.x,t=threadIdx.x;
  float sq=0.f;
  #pragma unroll
  for(int part=0;part<STATS;part++)sq+=stats[(row*20+part)*2+1];
  float mean=sq*(1.f/H)+eps,inv=rsqrtf(mean);
  inv=inv*fmaf(-(0.5f*mean)*inv,inv,1.5f);
  #pragma unroll
  for(int i=0;i<H;i+=512){
    int h=t*4+i;
    float4 v=__bfloat1642float4(*(const __mt_bfloat164*)(u+row*H+h));
    float4 w=__bfloat1642float4(*(const __mt_bfloat164*)(weight+h));
    v.x=(v.x*inv)*w.x;v.y=(v.y*inv)*w.y;
    v.z=(v.z*inv)*w.z;v.w=(v.w*inv)*w.w;
    *(__mt_bfloat164*)(y+row*H+h)=__float42bfloat164_rn(v);
  }
}
static int megamhc_forward_impl(void* const* a,int rows,float eps,float norm_eps,void* stream,const bf16* packed,bool decode_multi=false){
  if(!a||rows<=0||rows>65535||!std::isfinite(eps)||eps<=0||!std::isfinite(norm_eps)||norm_eps<=0)return (int)musaErrorInvalidValue;
  for(int i=0;i<17;i++)if(!a[i])return (int)musaErrorInvalidValue;
  auto st=(musaStream_t)stream;
  const bool gemv=rows<=32||decode_multi;
  const bool gemv_wide=gemv&&rows>=10&&rows!=16;
  if(rows==16)megamhc_post_stats_vec<512><<<dim3(rows,10),128,0,st>>>((bf16*)a[0],(bf16*)a[1],(float*)a[2],(float*)a[3],(float*)a[4],(bf16*)a[9],(bf16*)a[14],(float*)a[15]);
  else if(gemv_wide)megamhc_post_stats_vec<1024><<<dim3(rows,5),128,0,st>>>((bf16*)a[0],(bf16*)a[1],(float*)a[2],(float*)a[3],(float*)a[4],(bf16*)a[9],(bf16*)a[14],(float*)a[15]);
  else if(gemv)megamhc_post_stats<256><<<dim3(rows,20),128,0,st>>>((bf16*)a[0],(bf16*)a[1],(float*)a[2],(float*)a[3],(float*)a[4],(bf16*)a[9],(bf16*)a[14],(float*)a[15]);
  else megamhc_post_stats_vec<1024><<<dim3(rows,5),128,0,st>>>((bf16*)a[0],(bf16*)a[1],(float*)a[2],(float*)a[3],(float*)a[4],(bf16*)a[9],(bf16*)a[14],(float*)a[15]);
  auto error=musaGetLastError();if(error!=musaSuccess)return (int)error;
  if(gemv)megamhc_projection_vector<<<dim3(rows,6,20),128,0,st>>>((bf16*)a[9],(float*)a[5],(float*)a[16],rows);
  else if(packed)megamhc_projection_norm_tasks<<<((rows+63)/64)*84,128,20480,st>>>((bf16*)a[9],packed,(float*)a[16],rows,(bf16*)a[14],(float*)a[15],(bf16*)a[8],(bf16*)a[10],norm_eps);
  else megamhc_projection_m64<<<dim3((rows+63)/64,20),128,20480,st>>>((bf16*)a[9],(float*)a[5],(float*)a[16],rows);
  error=musaGetLastError();if(error!=musaSuccess)return (int)error;
  megamhc_mix_finish<<<(rows+3)/4,128,0,st>>>((float*)a[16],(float*)a[15],(float*)a[6],(float*)a[7],(float*)a[11],(float*)a[12],(float*)a[13],rows,eps,rows==16?10:(gemv_wide?5:(gemv?20:5)));
  error=musaGetLastError();if(error!=musaSuccess)return (int)error;
  if(rows==16)megamhc_norm_finish<10,10><<<dim3(rows,10),128,0,st>>>((bf16*)a[14],(float*)a[15],(bf16*)a[8],(bf16*)a[10],norm_eps);
  else if(gemv_wide)megamhc_norm_finish<10,5><<<dim3(rows,10),128,0,st>>>((bf16*)a[14],(float*)a[15],(bf16*)a[8],(bf16*)a[10],norm_eps);
  else if(gemv)megamhc_norm_finish<10,20><<<dim3(rows,10),128,0,st>>>((bf16*)a[14],(float*)a[15],(bf16*)a[8],(bf16*)a[10],norm_eps);
  else if(!packed)megamhc_norm_vec<5><<<rows,128,0,st>>>((bf16*)a[14],(float*)a[15],(bf16*)a[8],(bf16*)a[10],norm_eps);
  return (int)musaGetLastError();
}

extern "C" int megamhc_forward(void* const* a,int rows,float eps,float norm_eps,void* stream){
  return megamhc_forward_impl(a,rows,eps,norm_eps,stream,nullptr);
}
// High-concurrency decode uses FP32 split-K GEMV rather than a padded
// 64-row SQMMA tile. Statistics count follows the post tile, not rows<=32.
extern "C" int megamhc_forward_decode_multi(void* const* a,int rows,float eps,float norm_eps,void* stream){
  if(rows>64)return (int)musaErrorInvalidValue;
  return megamhc_forward_impl(a,rows,eps,norm_eps,stream,nullptr,true);
}
extern "C" int megamhc_prepare_weights(const void* weight,void* packed,void* stream){
  if(!weight||!packed)return (int)musaErrorInvalidValue;
  megamhc_pack_weights<<<(24*K+511)/512,128,0,(musaStream_t)stream>>>((const float*)weight,(bf16*)packed);
  return (int)musaGetLastError();
}
extern "C" int megamhc_forward_prepacked(void* const* a,int rows,float eps,float norm_eps,void* stream,const void* packed){
  if(!packed)return (int)musaErrorInvalidValue;
  return megamhc_forward_impl(a,rows,eps,norm_eps,stream,(const bf16*)packed);
}

// Every CTA publishes its own data before its completion announcement. The last
// arrival consumes the row; no CTA polls or relies on whole-grid residency.
template<int PARTS=20>
__global__ void megamhc_decode_single(
 const bf16* __restrict__ x,const bf16* __restrict__ r,
 const float* __restrict__ prev,const float* __restrict__ post,const float* __restrict__ comb,
 const float* __restrict__ w,const float* __restrict__ scales,const float* __restrict__ bases,
 const bf16* __restrict__ nw,bf16* __restrict__ z,bf16* __restrict__ y,
 float* __restrict__ outp,float* __restrict__ outq,float* __restrict__ outc,
 bf16* __restrict__ u,float* __restrict__ stats,float* __restrict__ partial,
 unsigned int* __restrict__ arrivals,int rows,float eps,float norm_eps){
  constexpr int TILE=H/PARTS;
  int row=blockIdx.x,part=blockIdx.y,t=threadIdx.x;
  int lane=t%32,warp=t/32;
  __shared__ float tile[4*TILE];
  __shared__ float tmp[8];
  __shared__ int last;

  __shared__ float warp_stats[8];
  if(t<128){
    float p[4],q[4],cm[16];
    #pragma unroll
    for(int j=0;j<4;j++){p[j]=prev[row*4+j];q[j]=post[row*4+j];}
    #pragma unroll
    for(int j=0;j<16;j++)cm[j]=comb[row*16+j];
    float zs=0.f,us=0.f;
    #pragma unroll
    for(int off=0;off<TILE;off+=128){
      int h=part*TILE+t+off;
      float rv[4];
      #pragma unroll
      for(int i=0;i<4;i++)rv[i]=f32(r[(row*4+i)*H+h]);
      float xv=f32(x[row*H+h]),collapsed=0.f;
      #pragma unroll
      for(int j=0;j<4;j++){
        float v=fmaf(q[j],xv,cm[j]*rv[0]);
        #pragma unroll
        for(int i=1;i<4;i++)v=fmaf(cm[i*4+j],rv[i],v);
        bf16 rounded=bf(v);v=f32(rounded);z[(row*4+j)*H+h]=rounded;
        tile[j*TILE+t+off]=v;
        zs=fmaf(v,v,zs);collapsed=collapsed+p[j]*v;
      }
      bf16 rounded=bf(collapsed);u[row*H+h]=rounded;
      float v=f32(rounded);us=fmaf(v,v,us);
    }
    zs=warp_sum(zs);us=warp_sum(us);
    if(!lane){warp_stats[warp*2]=zs;warp_stats[warp*2+1]=us;}
  }
  __syncthreads();
  if(warp==0){
    float zs=lane<4?warp_stats[lane*2]:0.f;
    float us=lane<4?warp_stats[lane*2+1]:0.f;
    zs=warp_sum(zs);us=warp_sum(us);
    if(!lane){stats[(row*20+part)*2]=zs;stats[(row*20+part)*2+1]=us;}
  }
  float sum=0.f;
  #pragma unroll
  for(int q=0;q<32;q++){
    int local=q*32+lane,route=local/TILE,h=local%TILE;
    sum=fmaf(tile[local],w[warp*K+route*H+part*TILE+h],sum);
  }
  sum=warp_sum(sum);
  if(!lane)partial[(row*24+warp)*20+part]=sum;
  // A block barrier gathers all writers before the leader's release fence.
  __syncthreads();
  if(!t){
    musa::atomic_ref<unsigned int,musa::thread_scope_device> counter(arrivals[row]);
    last=counter.fetch_add(1,musa::memory_order_acq_rel)==PARTS-1;
    if(last)counter.store(0,musa::memory_order_relaxed);
  }
  __syncthreads();
  if(!last)return;
  // Volatile loads prevent a last-arriving CTA from seeing stale cache lines.
  const volatile float* ps=stats;
  const volatile float* pp=partial;



  __shared__ float values[24];
  float dot=lane<PARTS?pp[(row*24+warp)*20+lane]:0.f;
  dot=warp_sum(dot);
  if(!lane)values[warp]=dot;
  __shared__ float factors[2];
  if(warp==0){
    float sqz=lane<PARTS?ps[(row*20+lane)*2]:0.f;
    float squ=lane<PARTS?ps[(row*20+lane)*2+1]:0.f;
    sqz=warp_sum(sqz);squ=warp_sum(squ);
    if(!lane){
      factors[0]=rsqrtf(sqz*(1.f/K)+eps);
      float mean=squ*(1.f/H)+norm_eps,inv=rsqrtf(mean);
      factors[1]=inv*fmaf(-(0.5f*mean)*inv,inv,1.5f);
    }
  }
  __syncthreads();
  float invz=factors[0],invu=factors[1];
  if(warp>0){
    const volatile uint64_t* pu=(const volatile uint64_t*)u;
    #pragma unroll 4
    for(int h=(t-32)*4;h<H;h+=2944){
      uint64_t raw=pu[(row*H+h)/4];
      float4 v=__bfloat1642float4(*(__mt_bfloat164*)&raw);
      float4 wt=__bfloat1642float4(*(const __mt_bfloat164*)(nw+h));
      v.x=(v.x*invu)*wt.x;v.y=(v.y*invu)*wt.y;
      v.z=(v.z*invu)*wt.z;v.w=(v.w*invu)*wt.w;
      *(__mt_bfloat164*)(y+row*H+h)=__float42bfloat164_rn(v);
    }
  }
  if(warp==0){
    float v=lane<24?values[lane]:0.f;
    v=v*invz;
    if(lane<4)outp[row*4+lane]=1.f/(1.f+__expf(-(v*scales[0]+bases[lane])))+1e-6f;
    if(lane>=4 && lane<8)outq[row*4+lane-4]=2.f*(1.f/(1.f+__expf(-(v*scales[1]+bases[lane]))));
    int cell=lane%16,rb=(cell/4)*4,col=cell%4;
    float v1=shuffle(v,cell+8)*scales[2]+bases[cell+8];
    float mx=fmaxf(fmaxf(shuffle(v1,rb),shuffle(v1,rb+1)),fmaxf(shuffle(v1,rb+2),shuffle(v1,rb+3)));
    v1=__expf(v1-mx);
    v1=v1/ordered_sum4(v1,rb,1)+1e-6f;
    for(int it=0;it<20;it++){
      if(it)v1=v1/(ordered_sum4(v1,rb,1)+1e-6f);
      v1=v1/(ordered_sum4(v1,col,4)+1e-6f);
    }
    if(lane<16)outc[row*16+lane]=v1;
  }
}

extern "C" int megamhc_forward_decode(void* const* a,int rows,float eps,float norm_eps,
 void* stream,void* arrivals){
  if(!a||!arrivals||rows<=0||rows>32||!std::isfinite(eps)||eps<=0||!std::isfinite(norm_eps)||norm_eps<=0)
    return (int)musaErrorInvalidValue;
  for(int i=0;i<17;i++)if(!a[i])return (int)musaErrorInvalidValue;
  megamhc_decode_single<<<dim3(rows,20),768,0,(musaStream_t)stream>>>(
    (bf16*)a[0],(bf16*)a[1],(float*)a[2],(float*)a[3],(float*)a[4],
    (float*)a[5],(float*)a[6],(float*)a[7],(bf16*)a[8],
    (bf16*)a[9],(bf16*)a[10],(float*)a[11],(float*)a[12],(float*)a[13],
    (bf16*)a[14],(float*)a[15],(float*)a[16],(unsigned int*)arrivals,rows,eps,norm_eps);
  return (int)musaGetLastError();
}
