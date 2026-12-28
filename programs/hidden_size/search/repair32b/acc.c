/* X[row[r]] += sum over the entries e of word r: x[e] * A[a[e]]  (m columns) */
#include <stdint.h>
void acc(int nr,const int32_t*rp,const int32_t*row,const uint16_t*a,const float*x,const float*A,int m,float*X){
  for(int r=0;r<nr;r++){ if(row[r]<0||rp[r+1]==rp[r]) continue; float*restrict y=X+(int64_t)row[r]*m;
    int e=rp[r],E=rp[r+1];
    for(;e+3<E;e+=4){ const float*p=A+(int64_t)a[e]*m,*q=A+(int64_t)a[e+1]*m,*s=A+(int64_t)a[e+2]*m,*t=A+(int64_t)a[e+3]*m; float u=x[e],v=x[e+1],w=x[e+2],z=x[e+3]; for(int j=0;j<m;j++) y[j]+=u*p[j]+v*q[j]+w*s[j]+z*t[j]; }
    for(;e<E;e++){ const float*p=A+(int64_t)a[e]*m; float u=x[e]; for(int j=0;j<m;j++) y[j]+=u*p[j]; } } }
