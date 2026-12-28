/* sums over the entries of one step: X[row] += x_e * A[answer]; entries sorted by row (rp = first entry of every distinct row, rid = its number) */
#include <string.h>
#include <stdlib.h>
#define BL 256
static float buf[1024][BL] __attribute__((aligned(64)));
void step_add(int nr,const int *rp,const int *rid,const unsigned short *ans,const float *x,int N,const float *A,int m,float *X){
  for(int c0=0;c0<m;c0+=BL){ int bl=m-c0<BL?m-c0:BL;
    for(int i=0;i<N;i++) memcpy(buf[i],A+(size_t)i*m+c0,bl*sizeof(float));
    for(int u=0;u<nr;u++){ float acc[BL] __attribute__((aligned(64))); memset(acc,0,sizeof(acc)); int any=0;
      for(int e=rp[u];e<rp[u+1];e++){ float v=x[e]; if(v==0.f) continue; any=1; const float *s=buf[ans[e]]; for(int c=0;c<BL;c++) acc[c]+=v*s[c]; }
      if(any){ float *t=X+(size_t)rid[u]*m+c0; for(int c=0;c<bl;c++) t[c]+=acc[c]; } } }
}
void step_add_d(int nr,const int *rp,const int *rid,const unsigned short *ans,const double *x,const double *A,int m,double *X){
  for(int u=0;u<nr;u++){ double *t=X+(size_t)rid[u]*m; for(int e=rp[u];e<rp[u+1];e++){ double v=x[e]; if(v==0.) continue; const double *s=A+(size_t)ans[e]*m; for(int c=0;c<m;c++) t[c]+=v*s[c]; } }
}
/* pay of the answers (rows of P) minus the question's mean (weights w1), nothing for untrained answers, minus kappa x mean with weights w2 */
void center(float *P,int N,int m,const int *g,int G,const float *w1,const float *w2,const float *on,float kappa){
  float *M=calloc((size_t)G*m,sizeof(float)),*W=calloc(G,sizeof(float)); 
  for(int i=0;i<N;i++){ W[g[i]]+=w1[i]; float *t=M+(size_t)g[i]*m,*s=P+(size_t)i*m; float w=w1[i]; if(w!=0.f) for(int c=0;c<m;c++) t[c]+=w*s[c]; }
  for(int q=0;q<G;q++){ float v=W[q]>0?1.f/W[q]:0.f; float *t=M+(size_t)q*m; for(int c=0;c<m;c++) t[c]*=v; }
  for(int i=0;i<N;i++){ float *t=M+(size_t)g[i]*m,*s=P+(size_t)i*m; if(on[i]!=0.f) for(int c=0;c<m;c++) s[c]-=t[c]; else memset(s,0,m*sizeof(float)); }
  if(kappa!=0.f){ memset(M,0,(size_t)G*m*sizeof(float)); memset(W,0,G*sizeof(float));
    for(int i=0;i<N;i++) if(on[i]!=0.f){ W[g[i]]+=w2[i]; float *t=M+(size_t)g[i]*m,*s=P+(size_t)i*m; float w=w2[i]; for(int c=0;c<m;c++) t[c]+=w*s[c]; }
    for(int q=0;q<G;q++){ float v=W[q]>0?kappa/W[q]:0.f; float *t=M+(size_t)q*m; for(int c=0;c<m;c++) t[c]*=v; }
    for(int i=0;i<N;i++) if(on[i]!=0.f){ float *t=M+(size_t)g[i]*m,*s=P+(size_t)i*m; for(int c=0;c<m;c++) s[c]-=t[c]; } }
  free(M);free(W);
}
