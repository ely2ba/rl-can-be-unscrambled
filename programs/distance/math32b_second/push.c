/* Math-32B, second program. What every response pushes: the written token minus what the texts of the same step foretell at this place
   (backing off from three tokens before to two, one, none; the place itself left out; k = weight of the shorter context).
   Places are sorted by key = (token before, the one before that, the third before). A: [responses, V].
   cc -O3 -march=native -shared -fPIC -o push.so push.c */
#include <stdint.h>
#include <stdlib.h>
int push(const int32_t *x, const int16_t *a, const uint64_t *key, int64_t N, int V, int b, int nans, float k, float *A, double *own){
    int32_t *cnt=calloc(V,4),*seen=malloc(V*4); int64_t *tot=calloc(V,8); float *mass=malloc(N*4),*q=malloc(N*4); float *R=calloc(nans,4); int32_t *who=malloc(nans*4);
    if(!cnt||!seen||!tot||!mass||!q||!R||!who) return 1;
    for(int64_t t=0;t<N;t++) tot[x[t]]++;
    for(int64_t t=0;t<N;t++){ mass[t]=1.f; q[t]=(float)((tot[x[t]]-1)/(double)(N-1)); A[(int64_t)a[t]*V+x[t]]+=1.f; }
    for(int o=1;o<=3;o++){ int sh=(3-o)*b;                       /* chance of the own word, short context first */
        for(int64_t i=0,j;i<N;i=j){ uint64_t g=key[i]>>sh; for(j=i+1;j<N&&(key[j]>>sh)==g;j++); if(j-i<2) continue; int ns=0;
            for(int64_t t=i;t<j;t++) if(!cnt[x[t]]++) seen[ns++]=x[t];
            float d=(float)(j-i-1)+k; for(int64_t t=i;t<j;t++) q[t]=((float)(cnt[x[t]]-1)+k*q[t])/d;
            for(int s=0;s<ns;s++) cnt[seen[s]]=0; } }
    double s=0; for(int64_t t=0;t<N;t++) s+=1-q[t]; *own=s/N;
    for(int o=3;o>=1;o--){ int sh=(3-o)*b;                       /* what else was foretold, long context first */
        for(int64_t i=0,j;i<N;i=j){ uint64_t g=key[i]>>sh; for(j=i+1;j<N&&(key[j]>>sh)==g;j++); if(j-i<2) continue; int ns=0,nw=0; float d=1.f/((float)(j-i-1)+k);
            for(int64_t t=i;t<j;t++){ if(!cnt[x[t]]++) seen[ns++]=x[t]; float m=mass[t]*d; if(R[a[t]]==0.f) who[nw++]=a[t]; R[a[t]]+=m; A[(int64_t)a[t]*V+x[t]]+=m; mass[t]=m*k; }
            for(int w=0;w<nw;w++){ float r=R[who[w]]; float *y=A+(int64_t)who[w]*V; for(int s=0;s<ns;s++) y[seen[s]]-=r*cnt[seen[s]]; R[who[w]]=0.f; }
            for(int s=0;s<ns;s++) cnt[seen[s]]=0; } }
    for(int64_t t=0;t<N;t++) R[a[t]]+=mass[t];
    for(int i=0;i<nans;i++){ float r=R[i]/N; float *y=A+(int64_t)i*V; for(int v=0;v<V;v++) y[v]-=r*tot[v]; }
    free(cnt);free(seen);free(tot);free(mass);free(q);free(R);free(who); return 0; }
