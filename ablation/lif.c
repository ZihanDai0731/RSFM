// Fixed Bernoulli events in CSR format. Blocks of 256 neurons share the event list.
#include <stdint.h>
#include <string.h>
#define Q 256
void forward(int n, int M, int K, int T, int nt, const int *restrict indptr,
 const int16_t *restrict indices,const float *restrict W,const float *restrict p,
 const int *restrict taps,float *restrict H,float *restrict endpoint){
 #pragma omp parallel for schedule(static) num_threads(nt)
 for(int i=0;i<n;i++){
  for(int b=0;b<M;b+=Q){
   const int m=M-b<Q?M-b:Q;
   const float *ww=W+(long)b*784;
   float I[Q]={0},V[Q]={0},Z[Q]={0},prev[Q]={0},D[Q];
   for(int t=0;t<T;t++){
    memset(D,0,m*sizeof(float));
    for(int a=indptr[i*T+t];a<indptr[i*T+t+1];a++){
     const float *row=ww+(int)indices[a]*m;
     #pragma omp simd
     for(int j=0;j<m;j++)D[j]+=row[j];
    }
    #pragma omp simd
    for(int j=0;j<m;j++){
     I[j]=p[b+j]*I[j]+D[j];
     float v=prev[j]?0.f:V[j]+(I[j]-V[j])*p[M+b+j];
     float spike=(v>=p[2*M+b+j])?1.f:0.f;
     V[j]=spike?0.f:v;prev[j]=spike;
     Z[j]=.9f*Z[j]+spike;
    }
    if(taps[t]>=0)memcpy(H+(long)i*M*K+taps[t]*M+b,Z,m*sizeof(float));
    if(endpoint && t==T-1)memcpy(endpoint+(long)i*M+b,Z,m*sizeof(float));
   }
  }
 }
}
