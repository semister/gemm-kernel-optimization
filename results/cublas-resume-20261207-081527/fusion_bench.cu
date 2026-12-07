#include "gemm.h"
#include "epilogue.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <random>
#include <vector>
void ck(cudaError_t e) { if (e!=cudaSuccess) {fprintf(stderr,"%s\n",cudaGetErrorString(e));std::exit(1);} }
void cb(cublasStatus_t e) { if(e!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"cuBLAS %d\n",int(e));std::exit(1);} }
constexpr int n=1024, cnt=n*n, threads=256;
__global__ void bias_add(float* c,const float* b) { int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<cnt)c[i]+=b[i%n]; }
__global__ void activate(float* c) { int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<cnt)c[i]=silu(c[i]); }
int main(){
 cudaStream_t s;ck(cudaStreamCreate(&s)); cublasHandle_t h;cb(cublasCreate(&h));cb(cublasSetStream(h,s));cb(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));
 std::mt19937 rng(20261207);std::uniform_real_distribution<float> u(-0.5f,0.5f);
 std::vector<float> a(cnt),b(cnt),bias(n);for(float &v:a)v=u(rng);for(float &v:b)v=u(rng);for(float &v:bias)v=u(rng);
 float *da,*db,*dz,*dc;ck(cudaMalloc(&da,cnt*4));ck(cudaMalloc(&db,cnt*4));ck(cudaMalloc(&dz,n*4));ck(cudaMalloc(&dc,cnt*4));
 ck(cudaMemcpy(da,a.data(),cnt*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(db,b.data(),cnt*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(dz,bias.data(),n*4,cudaMemcpyHostToDevice));
 Shape shape{n,n,n};auto run=[&](bool fused){if(fused)launch_vectorized_fused(shape,da,db,dz,dc,s);else{launch_cublas(shape,da,db,dc,h);bias_add<<<cnt/threads,threads,0,s>>>(dc,dz);activate<<<cnt/threads,threads,0,s>>>(dc);}ck(cudaGetLastError());};
 std::vector<float> base(cnt),out(cnt);run(false);ck(cudaStreamSynchronize(s));ck(cudaMemcpy(base.data(),dc,cnt*4,cudaMemcpyDeviceToHost));run(true);ck(cudaStreamSynchronize(s));ck(cudaMemcpy(out.data(),dc,cnt*4,cudaMemcpyDeviceToHost));
 float ma=0,mr=0;size_t invalid=0;for(int i=0;i<cnt;i++){float d=std::fabs(base[i]-out[i]);ma=std::max(ma,d);mr=std::max(mr,d/std::max(1e-5f,std::fabs(base[i])));invalid+=!std::isfinite(d)||d>1e-4f+1e-4f*std::fabs(base[i]);}
 fprintf(stderr,"checked=%d max_abs=%g max_rel_floor_1e-5=%g fails=%zu\n",cnt,ma,mr,invalid);if(invalid)return 3;
 cudaEvent_t start,end;ck(cudaEventCreate(&start));ck(cudaEventCreate(&end));puts("round,algorithm,iteration,ms");
 for(int r=0;r<3;r++)for(int j=0;j<2;j++){bool fused=(r+j)%2==0;for(int w=0;w<10;w++)run(fused);ck(cudaStreamSynchronize(s));for(int i=0;i<100;i++){ck(cudaEventRecord(start,s));run(fused);ck(cudaEventRecord(end,s));ck(cudaEventSynchronize(end));float ms;ck(cudaEventElapsedTime(&ms,start,end));printf("%d,%s,%d,%.8f\n",r+1,fused?"fused":"cublas_bias_silu_split",i+1,ms);}}
}
