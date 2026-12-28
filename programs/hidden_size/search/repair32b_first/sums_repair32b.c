/* own kernel: X[row] += sum over entries x_e * A[answer]; entries sorted by row. A: answers x m (float), X: rows x m */
#include <string.h>
#include <stdlib.h>
#define BL 512
void add(int nr,const int *rp,const int *rid,const unsigned short *ans,const float *x,int N,const float *A,int m,float *X){
  float *buf; if(posix_memalign((void**)&buf,64,(size_t)N*BL*sizeof(float))) return;
  for(int c0=0;c0<m;c0+=BL){ int bl=m-c0<BL?m-c0:BL;
    for(int i=0;i<N;i++) memcpy(buf+(size_t)i*BL,A+(size_t)i*m+c0,bl*sizeof(float));
    for(int u=0;u<nr;u++){ if(rid[u]<0) continue; float *restrict t=X+(size_t)rid[u]*m+c0; int e=rp[u],z=rp[u+1];
      for(;e+4<=z;e+=4){ float a=x[e],b=x[e+1],c=x[e+2],d=x[e+3]; const float *p=buf+(size_t)ans[e]*BL,*q=buf+(size_t)ans[e+1]*BL,*r=buf+(size_t)ans[e+2]*BL,*s=buf+(size_t)ans[e+3]*BL; for(int k=0;k<bl;k++) t[k]+=a*p[k]+b*q[k]+c*r[k]+d*s[k]; }
      for(;e<z;e++){ float a=x[e]; const float *p=buf+(size_t)ans[e]*BL; for(int k=0;k<bl;k++) t[k]+=a*p[k]; } } }
  free(buf);
}
/* P: answers x m. minus the question's mean over all N answers (weights w1), nothing for untrained answers, minus kappa x mean over the trained (weights w2) */
void center(float *P,int N,int m,const int *g,int G,const float *w1,const float *w2,const float *on,float kappa){
  float *M=malloc((size_t)m*sizeof(float)); int i=0;
  while(i<N){ int j=i; while(j<N&&g[j]==g[i]) j++;                         /* questions stand together */
    memset(M,0,(size_t)m*sizeof(float)); float W=0; for(int k=i;k<j;k++){ float w=w1[k]; if(w!=0.f){ W+=w; float *s=P+(size_t)k*m; for(int c=0;c<m;c++) M[c]+=w*s[c]; } }
    if(W>0){ float v=1.f/W; for(int c=0;c<m;c++) M[c]*=v; }
    for(int k=i;k<j;k++){ float *s=P+(size_t)k*m; if(on[k]!=0.f) for(int c=0;c<m;c++) s[c]-=M[c]; else memset(s,0,(size_t)m*sizeof(float)); }
    if(kappa!=0.f){ memset(M,0,(size_t)m*sizeof(float)); W=0; for(int k=i;k<j;k++){ float w=w2[k]; if(on[k]!=0.f&&w!=0.f){ W+=w; float *s=P+(size_t)k*m; for(int c=0;c<m;c++) M[c]+=w*s[c]; } }
      if(W>0){ float v=kappa/W; for(int c=0;c<m;c++) M[c]*=v; for(int k=i;k<j;k++) if(on[k]!=0.f){ float *s=P+(size_t)k*m; for(int c=0;c<m;c++) s[c]-=M[c]; } } }
    i=j; }
  free(M);
}
/* which answers hold which suspects: P[a, col]=1 */
void hold(int nr,const int *rp,const int *col,const unsigned short *ans,int m,float *P){ for(int u=0;u<nr;u++){ int c=col[u]; if(c<0) continue; for(int e=rp[u];e<rp[u+1];e++) P[(size_t)ans[e]*m+c]=1.f; } }
