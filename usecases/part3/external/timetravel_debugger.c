// timetravel_debugger.c - EXTERNAL reference source, not built in this repo.
// #5 TimeTravel-Debugger: 100 reversible BF16 training steps, forward replay
// with NaN pinpoint, then backward scrub to step 0. Long runtime.
// From the Linux 8-core run; see external/README.md.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>

static inline uint64_t xorshift64(uint64_t *s) { uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; return *s=x; }
static inline float rand_normal(uint64_t *s, float std) {
    double u1=((xorshift64(s)>>11)+0.5)*(1.0/9007199254740992.0), u2=((xorshift64(s)>>11)+0.5)*(1.0/9007199254740992.0);
    return (float)(std*sqrt(-2.0*log(u1))*cos(2.0*M_PI*u2));
}
static inline uint16_t f2b(float f){ uint32_t u; memcpy(&u,&f,4); u+=0x7FFFu+((u>>16)&1u); return (uint16_t)(u>>16); }
static inline float b2f(uint16_t b){ uint32_t u=(uint32_t)b<<16; float f; memcpy(&f,&u,4); return f; }
static inline int16_t phi16(uint16_t u){ uint16_t m=u&0x7FFF; return (u>>15)?(int16_t)(-(int32_t)m-1):(int16_t)m; }
static inline uint16_t phi16_inv(int16_t v){ return (v>=0)?(uint16_t)v:(uint16_t)(0x8000u|(uint16_t)(-(int32_t)v-1)); }

#define TLOG 11
#define T_L (1 << TLOG)
#define T_DELTA 1283

typedef struct {
    uint32_t dec_table[T_L];
    uint16_t enc_table[T_L];
    uint16_t Fs[256], cum[256];
    uint8_t sym_nb[256];
} TANSModel;

static void tans_fit(TANSModel *m, const uint8_t *data, size_t len) {
    uint64_t cnt[256] = {0}; for (size_t i=0; i<len; i++) cnt[data[i]]++;
    uint32_t sum = 0; int max_s = 0;
    for (int s=0; s<256; s++) {
        if (cnt[s]) { uint32_t f=(uint32_t)((cnt[s]*T_L+len/2)/len); if(!f)f=1; m->Fs[s]=f; sum+=f; if(cnt[s]>cnt[max_s])max_s=s; }
        else m->Fs[s]=0;
    }
    while(sum>T_L){ int b=-1; for(int s=0;s<256;s++) if(m->Fs[s]>1&&(b<0||m->Fs[s]>m->Fs[b]))b=s; m->Fs[b]--; sum--; }
    while(sum<T_L){ m->Fs[max_s]++; sum++; }
    uint16_t stbl[T_L]; uint32_t pos=0;
    for(int s=0;s<256;s++) for(int k=0;k<m->Fs[s];k++){ stbl[pos]=(uint16_t)s; pos=(pos+T_DELTA)&(T_L-1); }
    uint16_t cur=0, ns[256];
    for(int s=0;s<256;s++){ m->cum[s]=cur; cur+=m->Fs[s]; ns[s]=m->Fs[s]; m->sym_nb[s]=m->Fs[s]?(uint8_t)(TLOG-(31-__builtin_clz(m->Fs[s]))):0; }
    for(int i=0;i<T_L;i++){
        uint8_t s=(uint8_t)stbl[i]; uint32_t sub=ns[s]++;
        m->enc_table[m->cum[s]+(sub-m->Fs[s])]=(uint16_t)i;
        uint32_t nb=(uint32_t)(TLOG-(31-__builtin_clz(sub)));
        m->dec_table[i]=(((sub<<nb)-T_L)<<20)|(nb<<16)|s;
    }
}
static size_t tans_enc(const TANSModel *m, const uint8_t *src, size_t np, uint8_t *out, uint8_t *rev, uint32_t *ibp) {
    uint32_t st[5]={T_L,T_L,T_L,T_L,T_L}; uint64_t bbuf=0; int bcnt=0; size_t rp=0;
    for(size_t i=np;i>=5;i-=5) for(int w=4;w>=0;w--){
        uint8_t s=src[i-5+w]; uint32_t x=st[w], nb=m->sym_nb[s]; if((x>>nb)<m->Fs[s])nb--;
        bbuf=(bbuf<<nb)|(x&((1u<<nb)-1)); bcnt+=nb;
        while(bcnt>=8){bcnt-=8; rev[rp++]=(uint8_t)((bbuf>>bcnt)&0xFF);}
        st[w]=T_L+m->enc_table[m->cum[s]+((x>>nb)-m->Fs[s])];
    }
    for(int w=4;w>=0;w--){ bbuf=(bbuf<<TLOG)|(st[w]-T_L); bcnt+=TLOG; while(bcnt>=8){bcnt-=8; rev[rp++]=(uint8_t)((bbuf>>bcnt)&0xFF);} }
    size_t sl=0; *ibp=(uint32_t)((8-bcnt)&7);
    if(bcnt>0) out[sl++]=(uint8_t)((bbuf&((1u<<bcnt)-1))<<(8-bcnt));
    for(size_t j=rp;j>0;j--) out[sl++]=rev[j-1];
    memset(out+sl, 0, 16); return sl;
}
static void tans_dec(const TANSModel *m, const uint8_t *stream, uint32_t ibp, uint8_t *dst, size_t np) {
    size_t bp=0; uint32_t bpos=ibp; uint64_t win; memcpy(&win, stream, 8);
    uint32_t st[5]; for(int w=0;w<5;w++){ st[w]=(uint32_t)_bzhi_u64(win>>bpos, TLOG); bpos+=TLOG; bp+=bpos>>3; bpos&=7; memcpy(&win, stream+bp, 8); }
    const uint32_t *dt=m->dec_table;
    for(size_t i=0;i<np;i+=5){
        memcpy(&win, stream+bp, 8); uint64_t sh=win>>bpos; uint32_t tb=0;
        uint32_t e0=dt[st[0]]; dst[i+0]=(uint8_t)e0; uint32_t n0=(e0>>16)&0xF; st[0]=(e0>>20)+(uint32_t)_bzhi_u64(sh,n0); tb+=n0;
        uint32_t e1=dt[st[1]]; dst[i+1]=(uint8_t)e1; uint32_t n1=(e1>>16)&0xF; st[1]=(e1>>20)+(uint32_t)_bzhi_u64(sh>>tb,n1); tb+=n1;
        uint32_t e2=dt[st[2]]; dst[i+2]=(uint8_t)e2; uint32_t n2=(e2>>16)&0xF; st[2]=(e2>>20)+(uint32_t)_bzhi_u64(sh>>tb,n2); tb+=n2;
        uint32_t e3=dt[st[3]]; dst[i+3]=(uint8_t)e3; uint32_t n3=(e3>>16)&0xF; st[3]=(e3>>20)+(uint32_t)_bzhi_u64(sh>>tb,n3); tb+=n3;
        uint32_t e4=dt[st[4]]; dst[i+4]=(uint8_t)e4; uint32_t n4=(e4>>16)&0xF; st[4]=(e4>>20)+(uint32_t)_bzhi_u64(sh>>tb,n4); tb+=n4;
        bpos+=tb; bp+=bpos>>3; bpos&=7;
    }
}

static void test_timetravel_debugger(void) {
    const int STEPS = 100;
    const size_t N = 262140; // divisible by 5
    uint16_t **states = malloc(STEPS * sizeof(uint16_t *));
    uint8_t **d_lo = malloc(STEPS * sizeof(uint8_t *)), **d_hi = malloc(STEPS * sizeof(uint8_t *));
    uint32_t *bp_lo = malloc(STEPS * 4), *bp_hi = malloc(STEPS * 4);
    TANSModel *m_lo = malloc(STEPS * sizeof(TANSModel)), *m_hi = malloc(STEPS * sizeof(TANSModel));

    uint64_t seed = 0x5544332211009988ULL;
    states[0] = malloc(N * 2);
    for (size_t i = 0; i < N; i++) states[0][i] = f2b(rand_normal(&seed, 0.02f));
    for (int s = 1; s < STEPS; s++) {
        states[s] = malloc(N * 2);
        for (size_t i = 0; i < N; i++) states[s][i] = f2b(b2f(states[s-1][i]) + rand_normal(&seed, 3e-5f));
        if (s == 73) states[s][12345] = 0x7FC0u; // NaN at step 73
    }

    size_t total_comp = N * 2;
    uint8_t *tmp_lo = malloc(N), *tmp_hi = malloc(N), *scr = malloc(N * 2);
    for (int s = 1; s < STEPS; s++) {
        for (size_t i = 0; i < N; i++) {
            int16_t diff = (int16_t)((uint16_t)phi16(states[s][i]) - (uint16_t)phi16(states[s-1][i]));
            uint16_t Z = (uint16_t)(((uint16_t)diff << 1) ^ (uint16_t)(diff >> 15));
            tmp_lo[i] = Z & 0xFF; tmp_hi[i] = Z >> 8;
        }
        tans_fit(&m_lo[s], tmp_lo, N); tans_fit(&m_hi[s], tmp_hi, N);
        d_lo[s] = malloc(N * 2); d_hi[s] = malloc(N * 2);
        total_comp += tans_enc(&m_lo[s], tmp_lo, N, d_lo[s], scr, &bp_lo[s]);
        total_comp += tans_enc(&m_hi[s], tmp_hi, N, d_hi[s], scr, &bp_hi[s]);
    }

    uint16_t *cur = malloc(N * 2);
    memcpy(cur, states[0], N * 2);
    int nan_step = -1, fwd_fail = 0, bwd_fail = 0;
    double t_rep0 = omp_get_wtime();
    for (int s = 1; s < STEPS; s++) {
        tans_dec(&m_lo[s], d_lo[s], bp_lo[s], tmp_lo, N);
        tans_dec(&m_hi[s], d_hi[s], bp_hi[s], tmp_hi, N);
        for (size_t i = 0; i < N; i++) {
            uint16_t Z = (uint16_t)tmp_lo[i] | ((uint16_t)tmp_hi[i] << 8);
            int16_t diff = (int16_t)((Z >> 1) ^ (uint16_t)(-(int16_t)(Z & 1)));
            cur[i] = phi16_inv((int16_t)((uint16_t)phi16(cur[i]) + (uint16_t)diff));
            if (nan_step < 0 && (cur[i] & 0x7FFF) > 0x7F80) nan_step = s;
        }
        if (memcmp(cur, states[s], N * 2) != 0) fwd_fail++;
    }
    for (int s = STEPS - 1; s >= 1; s--) {
        tans_dec(&m_lo[s], d_lo[s], bp_lo[s], tmp_lo, N);
        tans_dec(&m_hi[s], d_hi[s], bp_hi[s], tmp_hi, N);
        for (size_t i = 0; i < N; i++) {
            uint16_t Z = (uint16_t)tmp_lo[i] | ((uint16_t)tmp_hi[i] << 8);
            int16_t diff = (int16_t)((Z >> 1) ^ (uint16_t)(-(int16_t)(Z & 1)));
            cur[i] = phi16_inv((int16_t)((uint16_t)phi16(cur[i]) - (uint16_t)diff));
        }
        if (memcmp(cur, states[s-1], N * 2) != 0) bwd_fail++;
    }
    double t_rep1 = omp_get_wtime();
    double raw_mb = (STEPS * N * 2.0) / 1048576.0;
    printf("[#5 TimeTravel 100 steps (%.1f MiB)] Comp=%.2f%% (%.2fx) | Replay=%.1f MiB/s | NaN=Step#%d | Fwd/Bwd=%s/%s\n",
           raw_mb, 100.0 * total_comp / (STEPS * N * 2.0), (STEPS * N * 2.0) / total_comp,
           (2.0 * raw_mb) / (t_rep1 - t_rep0), nan_step, fwd_fail==0?"OK":"FAIL", bwd_fail==0?"OK":"FAIL");
    for(int s=0;s<STEPS;s++){ free(states[s]); if(s>0){free(d_lo[s]); free(d_hi[s]);} }
    free(states); free(d_lo); free(d_hi); free(bp_lo); free(bp_hi);
    free(m_lo); free(m_hi); free(tmp_lo); free(tmp_hi); free(scr); free(cur);
}

int main(void) { test_timetravel_debugger(); return 0; }
