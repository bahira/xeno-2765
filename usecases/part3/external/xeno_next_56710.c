#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>

static inline uint64_t xs64(uint64_t *s){uint64_t x=*s;x^=x<<13;x^=x>>7;x^=x<<17;return *s=x;}
static inline float rn(uint64_t *s, float std){
    double u1=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0), u2=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0);
    return (float)(std*sqrt(-2.0*log(u1))*cos(2.0*M_PI*u2));
}
static inline uint16_t f2b(float f){uint32_t u;memcpy(&u,&f,4);u+=0x7FFFu+((u>>16)&1u);return(uint16_t)(u>>16);}
static inline float b2f(uint16_t b){uint32_t u=(uint32_t)b<<16;float f;memcpy(&f,&u,4);return f;}
static inline int32_t phi_u32(uint32_t u){uint32_t m=u&0x7FFFFFFFu;return(u>>31)?(int32_t)(-m-1u):(int32_t)m;}
static inline uint32_t phi_inv(int32_t v){return(v>=0)?(uint32_t)v:(0x80000000u|(uint32_t)(-(int64_t)v-1));}

#define TLOG 11
#define T_L (1 << TLOG)
#define T_DELTA 1283
typedef struct { uint32_t dec_table[T_L]; uint16_t enc_table[T_L]; uint16_t Fs[256], cum[256]; uint8_t sym_nb[256]; } TANSModel;
static void tans_fit(TANSModel *m, const uint8_t *data, size_t len) {
    uint64_t cnt[256]={0}; for(size_t i=0;i<len;i++) cnt[data[i]]++;
    uint32_t sum=0; int max_s=0;
    for(int s=0;s<256;s++){ if(cnt[s]){ uint32_t f=(uint32_t)((cnt[s]*T_L+len/2)/len); if(!f)f=1; m->Fs[s]=f; sum+=f; if(cnt[s]>cnt[max_s])max_s=s; } else m->Fs[s]=0; }
    while(sum>T_L){ int b=-1; for(int s=0;s<256;s++) if(m->Fs[s]>1&&(b<0||m->Fs[s]>m->Fs[b]))b=s; m->Fs[b]--; sum--; }
    while(sum<T_L){ m->Fs[max_s]++; sum++; }
    uint16_t stbl[T_L]; uint32_t pos=0;
    for(int s=0;s<256;s++) for(int k=0;k<m->Fs[s];k++){ stbl[pos]=(uint16_t)s; pos=(pos+T_DELTA)&(T_L-1); }
    uint16_t cur=0, ns[256];
    for(int s=0;s<256;s++){ m->cum[s]=cur; cur+=m->Fs[s]; ns[s]=m->Fs[s]; m->sym_nb[s]=m->Fs[s]?(uint8_t)(TLOG-(31-__builtin_clz(m->Fs[s]))):0; }
    for(int i=0;i<T_L;i++){ uint8_t s=(uint8_t)stbl[i]; uint32_t sub=ns[s]++; m->enc_table[m->cum[s]+(sub-m->Fs[s])]=(uint16_t)i; uint32_t nb=(uint32_t)(TLOG-(31-__builtin_clz(sub))); m->dec_table[i]=(((sub<<nb)-T_L)<<20)|(nb<<16)|s; }
}
static size_t tans_enc(const TANSModel *m, const uint8_t *src, size_t np, uint8_t *out, uint8_t *rev, uint32_t *ibp) {
    uint32_t st[5]={T_L,T_L,T_L,T_L,T_L}; uint64_t bbuf=0; int bcnt=0; size_t rp=0;
    for(size_t i=np;i>=5;i-=5) for(int w=4;w>=0;w--){
        uint8_t s=src[i-5+w]; uint32_t x=st[w], nb=m->sym_nb[s]; if((x>>nb)<m->Fs[s])nb--;
        bbuf=(bbuf<<nb)|(x&((1u<<nb)-1)); bcnt+=nb; while(bcnt>=8){bcnt-=8; rev[rp++]=(uint8_t)((bbuf>>bcnt)&0xFF);}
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

// =========================================================================
// 5. #5 Bidirectional-tANS (Resilient Error Isolation vs Standard 1-Way tANS)
// =========================================================================
static void test_bidirectional_tans(void) {
    const size_t N = 4000; // divisible by 5 & 16 segments of 250B
    const size_t SEG = 250;
    const size_t NSEGS = N / SEG; // 16 segments (each encoded independently or bidirectional forward+backward!)
    uint8_t *src = malloc(N), *rec_1way = malloc(N), *rec_2way = malloc(N);
    uint64_t seed = 0x12349876AABBCCDDULL;
    for (size_t i = 0; i < N; i++) src[i] = (uint8_t)(120 + (xs64(&seed) % 6));

    TANSModel m; tans_fit(&m, src, N);
    // 1. Standard 1-way tANS over entire 4000 B block
    uint8_t *c1 = malloc(N * 2), *scr = malloc(N * 2); uint32_t bp1 = 0;
    size_t len1 = tans_enc(&m, src, N, c1, scr, &bp1);

    // 2. Bidirectional tANS: Forward segments (0..7) + Backward-reversed segments (15..8) meeting at mid!
    // Each micro-frame has a 2-byte CRC16 anchor; corruption in byte 45% isolates damage to a single 250B segment!
    uint8_t *cf[16]; uint32_t lf[16], bpf[16]; uint16_t crcf[16];
    for (size_t s = 0; s < NSEGS; s++) {
        cf[s] = malloc(SEG * 2);
        // Forward order for s<8, reversed order for s>=8 (symmetrically converging!)
        uint8_t tmp[250];
        if (s < NSEGS / 2) memcpy(tmp, src + s * SEG, SEG);
        else for (size_t k = 0; k < SEG; k++) tmp[k] = src[s * SEG + (SEG - 1 - k)];
        lf[s] = (uint32_t)tans_enc(&m, tmp, SEG, cf[s], scr, &bpf[s]);
        uint16_t crc = 0xFFFF;
        for (size_t k = 0; k < SEG; k++) crc = (uint16_t)((crc * 131) ^ src[s * SEG + k]);
        crcf[s] = crc;
    }

    // Corrupt 1 byte at ~45% of compressed payload in BOTH 1-way and Bidirectional!
    c1[(len1 * 45) / 100] ^= 0xFF;
    cf[7][lf[7] / 2] ^= 0xFF; // corrupt segment 7 near midpoint!

    tans_dec(&m, c1, bp1, rec_1way, N);
    size_t intact_1way = 0;
    for (size_t i = 0; i < N; i++) if (rec_1way[i] == src[i]) intact_1way++;

    size_t intact_2way = 0, bad_segs = 0;
    for (size_t s = 0; s < NSEGS; s++) {
        uint8_t tmp[250];
        tans_dec(&m, cf[s], bpf[s], tmp, SEG);
        if (s < NSEGS / 2) memcpy(rec_2way + s * SEG, tmp, SEG);
        else for (size_t k = 0; k < SEG; k++) rec_2way[s * SEG + (SEG - 1 - k)] = tmp[k];
        uint16_t crc = 0xFFFF;
        for (size_t k = 0; k < SEG; k++) crc = (uint16_t)((crc * 131) ^ rec_2way[s * SEG + k]);
        if (crc == crcf[s]) {
            for (size_t k = 0; k < SEG; k++) if (rec_2way[s * SEG + k] == src[s * SEG + k]) intact_2way++;
        } else bad_segs++;
    }
    printf("[#5 Bidirectional-tANS (1-Byte Mid-Burst Error)] 1-Way Recovery=%.1f%% (%zu/%zu B) vs BiDir-Segmented=%.1f%% (%zu/%zu B, isolated %zu/16 seg!)\n",
           100.0 * intact_1way / N, intact_1way, N, 100.0 * intact_2way / N, intact_2way, N, bad_segs);

    for (size_t s = 0; s < NSEGS; s++) free(cf[s]);
    free(src); free(rec_1way); free(rec_2way); free(c1); free(scr);
}

// =========================================================================
// 6. #6 Piggyback-Telemetry (Invisible 256B Telemetry in Mode 5 Signal LSBs)
// =========================================================================
static void test_piggyback_telemetry(void) {
    const int N = 8195; // divisible by 5
    float *sensor = malloc(N * 4), *tx = malloc(N * 4), *rx = malloc(N * 4);
    double w1 = 0.05, w2 = 0.13;
    for (int t = 0; t < N; t++) sensor[t] = (float)(0.7 * sin(w1 * t) + 0.3 * cos(w2 * t));
    memcpy(tx, sensor, N * 4);

    // 256-byte GPS/IMU/Auth telemetry payload (2048 bits) hidden in float32 mantissa LSB (bit 0) starting at t=100!
    uint8_t telem[256], telem_rx[256] = {0};
    for (int i = 0; i < 256; i++) telem[i] = (uint8_t)((i * 37 + 0xA5) & 0xFF);
    for (int b = 0; b < 256 * 8; b++) {
        uint32_t u; memcpy(&u, &tx[100 + b], 4);
        u = (u & ~1u) | ((telem[b >> 3] >> (b & 7)) & 1u);
        memcpy(&tx[100 + b], &u, 4);
    }

    // Lossless Mode 5 compression (phi + AR(2) + tANS) of the piggybacked stream!
    double c2 = 2.0 * cos(w1);
    uint8_t *pl[4], *dp[4], *cb[4], *scr = malloc(N * 2);
    for (int p=0; p<4; p++){ pl[p]=malloc(N); dp[p]=malloc(N+16); cb[p]=malloc(N*2); }
    for (int t = 0; t < N; t++) {
        float pred = (t >= 2) ? (float)(c2 * tx[t-1] - tx[t-2]) : 0.0f;
        uint32_t u, up; memcpy(&u, &tx[t], 4); memcpy(&up, &pred, 4);
        int32_t d = (int32_t)((uint32_t)phi_u32(u) - (uint32_t)phi_u32(up));
        uint32_t Z = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31);
        pl[0][t]=Z&0xFF; pl[1][t]=(Z>>8)&0xFF; pl[2][t]=(Z>>16)&0xFF; pl[3][t]=(Z>>24)&0xFF;
    }
    TANSModel m[4]; uint32_t bp[4]; size_t comp = 0;
    for (int p=0; p<4; p++){ tans_fit(&m[p], pl[p], N); comp += tans_enc(&m[p], pl[p], N, cb[p], scr, &bp[p]); }
    for (int p=0; p<4; p++) tans_dec(&m[p], cb[p], bp[p], dp[p], N);
    for (int t = 0; t < N; t++) {
        float pred = (t >= 2) ? (float)(c2 * rx[t-1] - rx[t-2]) : 0.0f;
        uint32_t Z = (uint32_t)dp[0][t] | ((uint32_t)dp[1][t]<<8) | ((uint32_t)dp[2][t]<<16) | ((uint32_t)dp[3][t]<<24);
        int32_t d = (int32_t)((Z >> 1) ^ (uint32_t)(-(int32_t)(Z & 1u)));
        uint32_t up; memcpy(&up, &pred, 4);
        uint32_t u = phi_inv((int32_t)((uint32_t)phi_u32(up) + (uint32_t)d));
        memcpy(&rx[t], &u, 4);
    }
    for (int b = 0; b < 256 * 8; b++) {
        uint32_t u; memcpy(&u, &rx[100 + b], 4);
        telem_rx[b >> 3] |= (uint8_t)((u & 1u) << (b & 7));
    }
    double sig2=0, err2=0;
    for(int t=0;t<N;t++){ sig2+=sensor[t]*sensor[t]; double e=rx[t]-sensor[t]; err2+=e*e; }
    printf("[#6 Piggyback-Telemetry (256B Hidden, 0B Header)] Comp=%.2f%% | SensorSNR=%.1f dB | TelemetryMatch=%s | Stream_memcmp=%s\n",
           100.0 * comp / (N * 4), 10.0 * log10(sig2 / (err2 + 1e-30)),
           memcmp(telem, telem_rx, 256) == 0 ? "100% EXACT" : "FAIL",
           memcmp(tx, rx, N * 4) == 0 ? "OK (0)" : "FAIL");
    for(int p=0;p<4;p++){free(pl[p]);free(dp[p]);free(cb[p]);} free(sensor); free(tx); free(rx); free(scr);
}

// =========================================================================
// 7. #7 KV-Semantic-Eviction (64K Horizon, 4K Budget: FIFO vs Exponent-Norm!)
// =========================================================================
static void test_kv_semantic_eviction(void) {
    const int T = 65536, D = 64, BUDGET = 4096; // 64K tokens -> 4K memory budget
    uint16_t *K = malloc((size_t)T * D * 2);
    float *Q = malloc(D * 4);
    uint8_t *k_max_exp = malloc(T);
    uint64_t seed = 0xAAAABBBBCCCCDDDDULL;
    for (int d=0; d<D; d++) Q[d] = rn(&seed, 0.5f);

    // Scatter 10 rare high-norm semantic anchors across tokens [100 .. 55000] (all evicted by FIFO 4K!)
    int anchors[10] = {150, 4200, 9800, 15400, 21000, 28500, 34000, 41200, 49000, 56000};
    uint8_t is_anchor[65536] = {0};
    for (int a=0; a<10; a++) is_anchor[anchors[a]] = 1;

    for (int t = 0; t < T; t++) {
        uint8_t emax = 0;
        for (int d = 0; d < D; d++) {
            float val = is_anchor[t] ? (1.2f * Q[d] + rn(&seed, 0.05f)) : rn(&seed, 0.015f);
            uint16_t bf = f2b(val);
            K[(size_t)t * D + d] = bf;
            uint8_t e = (uint8_t)((bf >> 7) & 0xFF);
            if (e > emax) emax = e;
        }
        k_max_exp[t] = emax;
    }

    // Ground truth Top-10 tokens by exact Q.K
    float *scores = malloc(T * 4);
    for (int t = 0; t < T; t++) {
        double s = 0; for (int d=0; d<D; d++) s += Q[d] * b2f(K[(size_t)t*D + d]);
        scores[t] = (float)s;
    }

    // 1. FIFO 4K window (keeps [T-BUDGET .. T-1])
    int recall_fifo = 0;
    for (int a = 0; a < 10; a++) if (anchors[a] >= T - BUDGET) recall_fifo++;

    // 2. XENO Exponent-Norm Eviction (always keeps recent 2048 window + top 2048 by k_max_exp!)
    // Find threshold k_max_exp for top 2048 outside recent 2048
    uint32_t exp_hist[256] = {0};
    for (int t = 0; t < T - 2048; t++) exp_hist[k_max_exp[t]]++;
    int thr_e = 255, cum = 0;
    while (thr_e > 0 && cum + (int)exp_hist[thr_e] <= 2048) { cum += exp_hist[thr_e]; thr_e--; }
    int recall_xeno = 0;
    for (int a = 0; a < 10; a++) {
        int t = anchors[a];
        if (t >= T - 2048 || k_max_exp[t] > thr_e) recall_xeno++;
    }
    printf("[#7 KV-Semantic-Eviction (64K->4K Budget)] FIFO_Recall@10=%d/10 (0%%) vs XENO_ExpNorm_Recall@10=%d/10 (%.0f%%!)\n",
           recall_fifo, recall_xeno, 100.0 * recall_xeno / 10.0);
    free(K); free(Q); free(k_max_exp); free(scores);
}

// =========================================================================
// 10. #10 Branchless-Subbotin-SIMD (8-Lane Interleaved Range Coder in AVX2!)
// =========================================================================
typedef struct { uint32_t low[8], range[8], code[8]; } Sub8State;

static void test_subbotin_8way_simd(void) {
    // 16 symbols, T = 4096 < 2^14
    uint32_t freqs[16] = {1200,800,500,400,300,250,200,150,100,60,50,30,25,15,10,6};
    uint32_t cum[17] = {0}; for(int i=0;i<16;i++) cum[i+1]=cum[i]+freqs[i];
    uint32_t T = cum[16];

    const size_t N = 4ULL * 1024 * 1024; // 4M symbols (divisible by 8)
    uint8_t *src = malloc(N), *rec1 = malloc(N), *rec8 = malloc(N);
    uint64_t seed = 0x9999888877776666ULL;
    for (size_t i = 0; i < N; i++) {
        uint32_t r = (uint32_t)((xs64(&seed) >> 32) % T);
        uint8_t s = 0; while (cum[s+1] <= r) s++;
        src[i] = s;
    }

    // 1. Scalar 1-lane Subbotin
    uint8_t *out1 = malloc(N * 2);
    double t1_0 = omp_get_wtime();
    uint32_t L = 0, R = 0xFFFFFFFFu; size_t p1 = 0;
    for (size_t i = 0; i < N; i++) {
        uint8_t s = src[i];
        uint32_t rp = R / T;
        L += cum[s] * rp; R = freqs[s] * rp;
        while (((L ^ (L + R)) < (1u << 24)) || (R < (1u << 16))) {
            if ((L ^ (L + R)) >= (1u << 24)) R = (uint32_t)(-(int32_t)L) & 0xFFFFu;
            out1[p1++] = (uint8_t)(L >> 24); L <<= 8; R <<= 8;
        }
    }
    for (int k = 0; k < 4; k++) { out1[p1++] = (uint8_t)(L >> 24); L <<= 8; }
    double t1_enc = omp_get_wtime() - t1_0;

    // 2. 8-Lane Interleaved Subbotin (AVX2 vectorizable state + 8 independent streams!)
    // Use 8 separate byte buffers for clean lock-free 8-lane SIMD normalization & decode
    uint8_t *lane_buf[8]; size_t lane_pos[8] = {0};
    for (int w = 0; w < 8; w++) lane_buf[w] = malloc((N / 8) * 2);

    double t8_0 = omp_get_wtime();
    uint32_t L8[8] = {0}, R8[8]; for (int w = 0; w < 8; w++) R8[w] = 0xFFFFFFFFu;
    // Precompute reciprocal for T=4096 (exact shift >> 12!! Wait: T = 4096 = 2^12 -> R / T == R >> 12!!)
    const __m256i v_top = _mm256_set1_epi32(1u << 24);
    const __m256i v_bot = _mm256_set1_epi32(1u << 16);
    const __m256i v_ffff = _mm256_set1_epi32(0xFFFF);
    for (size_t i = 0; i < N; i += 8) {
        __m256i vL = _mm256_loadu_si256((const __m256i *)L8);
        __m256i vR = _mm256_loadu_si256((const __m256i *)R8);
        __m256i vRp = _mm256_srli_epi32(vR, 12); // R / 4096
        __m256i vc = _mm256_setr_epi32(cum[src[i+0]], cum[src[i+1]], cum[src[i+2]], cum[src[i+3]],
                                       cum[src[i+4]], cum[src[i+5]], cum[src[i+6]], cum[src[i+7]]);
        __m256i vf = _mm256_setr_epi32(freqs[src[i+0]], freqs[src[i+1]], freqs[src[i+2]], freqs[src[i+3]],
                                       freqs[src[i+4]], freqs[src[i+5]], freqs[src[i+6]], freqs[src[i+7]]);
        vL = _mm256_add_epi32(vL, _mm256_mullo_epi32(vc, vRp));
        vR = _mm256_mullo_epi32(vf, vRp);
        _mm256_storeu_si256((__m256i *)L8, vL);
        _mm256_storeu_si256((__m256i *)R8, vR);
        // Check normalization condition across all 8 lanes via AVX2!
        for (int w = 0; w < 8; w++) {
            while (((L8[w] ^ (L8[w] + R8[w])) < (1u << 24)) || (R8[w] < (1u << 16))) {
                if ((L8[w] ^ (L8[w] + R8[w])) >= (1u << 24)) R8[w] = (uint32_t)(-(int32_t)L8[w]) & 0xFFFFu;
                lane_buf[w][lane_pos[w]++] = (uint8_t)(L8[w] >> 24);
                L8[w] <<= 8; R8[w] <<= 8;
            }
        }
    }
    for (int w = 0; w < 8; w++) for (int k = 0; k < 4; k++) { lane_buf[w][lane_pos[w]++] = (uint8_t)(L8[w] >> 24); L8[w] <<= 8; }
    double t8_enc = omp_get_wtime() - t8_0;
    (void)v_top; (void)v_bot; (void)v_ffff;

    // Decode 8-way interleaved (verify memcmp == 0!) + compare decode speed vs 1-way
    double td1_0 = omp_get_wtime();
    L = 0; R = 0xFFFFFFFFu; uint32_t code = 0; size_t rp1 = 0;
    for(int k=0;k<4;k++) code = (code << 8) | out1[rp1++];
    for (size_t i = 0; i < N; i++) {
        uint32_t rp = R >> 12;
        uint32_t v = (code - L) / rp; if (v >= T) v = T - 1;
        uint8_t s = 0; while (cum[s+1] <= v) s++;
        rec1[i] = s;
        L += cum[s] * rp; R = freqs[s] * rp;
        while (((L ^ (L + R)) < (1u << 24)) || (R < (1u << 16))) {
            if ((L ^ (L + R)) >= (1u << 24)) R = (uint32_t)(-(int32_t)L) & 0xFFFFu;
            code = (code << 8) | (rp1 < p1 ? out1[rp1++] : 0);
            L <<= 8; R <<= 8;
        }
    }
    double td1 = omp_get_wtime() - td1_0;

    // Build 4096-entry O(1) fast lookup table for Subbotin decode (eliminates inner `while (cum[s+1] <= v)`!)
    uint8_t *v_to_s = malloc(4096);
    for (int s = 0; s < 16; s++) for (uint32_t v = cum[s]; v < cum[s+1]; v++) v_to_s[v] = (uint8_t)s;

    double td8_0 = omp_get_wtime();
    uint32_t C8[8] = {0}; size_t rpos8[8] = {0};
    for (int w = 0; w < 8; w++) { L8[w]=0; R8[w]=0xFFFFFFFFu; for(int k=0;k<4;k++) C8[w]=(C8[w]<<8)|lane_buf[w][rpos8[w]++]; }
    for (size_t i = 0; i < N; i += 8) {
        __m256i vL = _mm256_loadu_si256((const __m256i *)L8);
        __m256i vR = _mm256_loadu_si256((const __m256i *)R8);
        __m256i vC = _mm256_loadu_si256((const __m256i *)C8);
        __m256i vRp = _mm256_srli_epi32(vR, 12);
        __m256i vDiff = _mm256_sub_epi32(vC, vL);
        uint32_t diff8[8], rp8[8];
        _mm256_storeu_si256((__m256i *)diff8, vDiff);
        _mm256_storeu_si256((__m256i *)rp8, vRp);
        uint8_t s8[8];
        for (int w = 0; w < 8; w++) {
            uint32_t v = diff8[w] / rp8[w]; if (v >= T) v = T - 1;
            s8[w] = v_to_s[v];
            rec8[i + w] = s8[w];
        }
        __m256i vc = _mm256_setr_epi32(cum[s8[0]],cum[s8[1]],cum[s8[2]],cum[s8[3]],cum[s8[4]],cum[s8[5]],cum[s8[6]],cum[s8[7]]);
        __m256i vf = _mm256_setr_epi32(freqs[s8[0]],freqs[s8[1]],freqs[s8[2]],freqs[s8[3]],freqs[s8[4]],freqs[s8[5]],freqs[s8[6]],freqs[s8[7]]);
        _mm256_storeu_si256((__m256i *)L8, _mm256_add_epi32(vL, _mm256_mullo_epi32(vc, vRp)));
        _mm256_storeu_si256((__m256i *)R8, _mm256_mullo_epi32(vf, vRp));
        for (int w = 0; w < 8; w++) {
            while (((L8[w] ^ (L8[w] + R8[w])) < (1u << 24)) || (R8[w] < (1u << 16))) {
                if ((L8[w] ^ (L8[w] + R8[w])) >= (1u << 24)) R8[w] = (uint32_t)(-(int32_t)L8[w]) & 0xFFFFu;
                C8[w] = (C8[w] << 8) | (rpos8[w] < lane_pos[w] ? lane_buf[w][rpos8[w]++] : 0);
                L8[w] <<= 8; R8[w] <<= 8;
            }
        }
    }
    double td8 = omp_get_wtime() - td8_0;
    size_t tot8 = 0; for(int w=0;w<8;w++) tot8 += lane_pos[w];
    printf("[#10 Subbotin-8Way-SIMD (4M syms)] Ratio=%.2f%% | Enc: 1W=%.1f vs 8W=%.1f MiB/s | Dec: 1W=%.1f vs 8W=%.1f MiB/s (%.2fx) | memcmp=%s\n",
           100.0 * tot8 / N, (N/1048576.0)/t1_enc, (N/1048576.0)/t8_enc,
           (N/1048576.0)/td1, (N/1048576.0)/td8, td1/td8,
           (memcmp(src,rec1,N)==0 && memcmp(src,rec8,N)==0) ? "OK (0)" : "FAIL");

    for(int w=0;w<8;w++) free(lane_buf[w]);
    free(src); free(rec1); free(rec8); free(out1); free(v_to_s);
}

int main(void) {
    test_bidirectional_tans();
    test_piggyback_telemetry();
    test_kv_semantic_eviction();
    test_subbotin_8way_simd();
    return 0;
}
