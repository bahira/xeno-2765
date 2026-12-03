// xeno_ar_bounds.c - checks the two "AR beats the i.i.d. bound" claims on the same data as the demos.
//   A) RoPE-KV: i.i.d. Weight-Plane bound (H(E)+H(S+M))/16 vs the AR(2) result of xeno_rope_kv.
//   B) Firewall: median |residual| of AR(2) vs AR(4) on the same two-tone signal.
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

static int cmp_d(const void *a, const void *b) { double x=*(const double*)a, y=*(const double*)b; return (x>y)-(x<y); }
static double median(double *v, size_t n) { if(!n) return 0; qsort(v,n,sizeof(double),cmp_d); return (n&1)? v[n/2] : 0.5*(v[n/2-1]+v[n/2]); }
static double entropy256(const uint8_t *b, size_t n) {
    uint64_t c[256]={0}; for(size_t i=0;i<n;i++) c[b[i]]++;
    double H=0; for(int s=0;s<256;s++) if(c[s]){ double p=(double)c[s]/(double)n; H-=p*log2(p); }
    return H;
}

int main(void) {
    // ---------------- A) RoPE KV: i.i.d. Weight-Plane bound ----------------
    const size_t H=8, T=1024, D=128, TOT=H*T*D;
    uint16_t *K16 = aligned_alloc(64, TOT*2);
    uint64_t rng = 2026;
    for(size_t h=0;h<H;h++){
        float hk[128];
        for(size_t d=0;d<D;d++){ rng=rng*6364136223846793005ULL+1; hk[d]=0.5f*(((int64_t)(rng>>52)-2048)/2048.0f); }
        for(size_t t=0;t<T;t++){
            for(size_t d=0;d<D;d++){ rng=rng*6364136223846793005ULL+1; hk[d]=0.985f*hk[d]+0.03f*(((int64_t)(rng>>52)-2048)/2048.0f); }
            for(size_t j=0;j<D/2;j++){
                double ang = (double)t / pow(10000.0, 2.0*j/D);
                float ca=(float)cos(ang), sa=(float)sin(ang), ke=hk[2*j], ko=hk[2*j+1];
                size_t id=(h*T+t)*D+2*j;
                K16[id]=xeno_f32_bf16(ke*ca-ko*sa); K16[id+1]=xeno_f32_bf16(ke*sa+ko*ca);
            }
        }
    }
    uint8_t *E=malloc(TOT), *SM=malloc(TOT);
    for(size_t i=0;i<TOT;i++){ E[i]=(uint8_t)((K16[i]>>7)&0xFF); SM[i]=(uint8_t)(((K16[i]>>8)&0x80)|(K16[i]&0x7F)); }
    double HE=entropy256(E,TOT), HS=entropy256(SM,TOT), bound=100.0*(HE+HS)/16.0;
    printf("[AR-bounds] RoPE-KV i.i.d. Weight-Plane bound = %.2f%% (H(E)=%.2f b, H(S+M)=%.2f b)\n", bound, HE, HS);
    printf("[AR-bounds]   claimed i.i.d. bound 64.12%% | AR(2) achieved 56.28%% (xeno_rope_kv)\n");

    // ---------------- B) Firewall: median residual AR(2) vs AR(4) ----------------
    const size_t N=1000000; float *sig=malloc(N*4);
    rng=777;
    for(size_t i=0;i<N;i++){ rng=rng*6364136223846793005ULL+1; sig[i]=(float)(10.0*sin(0.08*(double)i)+3.0*cos(0.02*(double)i))+1e-4f*(((int64_t)(rng>>52)-2048)/2048.0f); }
    const size_t inj[5]={104123,250000,511850,777402,912345}; for(int k=0;k<5;k++) sig[inj[k]]+=0.08f;

    double A2[6][7]={{0}}; float w2[3];
    for(size_t i=2;i<1000;i++){ double v[3]={sig[i-1],sig[i-2],1.0}, y=sig[i]; for(int r=0;r<3;r++){ for(int c=0;c<3;c++) A2[r][c]+=v[r]*v[c]; A2[r][3]+=v[r]*y; } }
    for(int r=0;r<3;r++) A2[r][r]+=1e-9; xeno_solve_linear(3,A2,w2);

    double A4[6][7]={{0}}; float w4[5];
    for(size_t i=4;i<1000;i++){ double v[5]={sig[i-1],sig[i-2],sig[i-3],sig[i-4],1.0}, y=sig[i]; for(int r=0;r<5;r++){ for(int c=0;c<5;c++) A4[r][c]+=v[r]*v[c]; A4[r][5]+=v[r]*y; } }
    for(int r=0;r<5;r++) A4[r][r]+=1e-9; xeno_solve_linear(5,A4,w4);

    double *e2=malloc((N-1000)*sizeof(double)), *e4=malloc((N-1000)*sizeof(double));
    for(size_t i=1000;i<N;i++){
        float p2=fmaf(w2[0],sig[i-1],fmaf(w2[1],sig[i-2],w2[2]));
        float p4=fmaf(w4[0],sig[i-1],fmaf(w4[1],sig[i-2],fmaf(w4[2],sig[i-3],fmaf(w4[3],sig[i-4],w4[4]))));
        e2[i-1000]=fabs((double)sig[i]-p2); e4[i-1000]=fabs((double)sig[i]-p4);
    }
    printf("[AR-bounds] Firewall median |residual|: AR(2)=%.3e  AR(4)=%.3e\n", median(e2,N-1000), median(e4,N-1000));
    printf("[AR-bounds]   claimed 1.09e-02 (AR2) -> 5.12e-04 (AR4)\n");
    free(K16); free(E); free(SM); free(sig); free(e2); free(e4);
    return 0;
}
