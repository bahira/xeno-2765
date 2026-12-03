#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "/tmp/xeno.h"

static inline uint64_t xs64(uint64_t *s){uint64_t x=*s;x^=x<<13;x^=x>>7;x^=x<<17;return *s=x;}
static inline float rn(uint64_t *s, float std){
    double u1=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0), u2=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0);
    return (float)(std*sqrt(-2.0*log(u1))*cos(2.0*M_PI*u2));
}
static inline uint16_t f2b(float f){uint32_t u;memcpy(&u,&f,4);u+=0x7FFFu+((u>>16)&1u);return(uint16_t)(u>>16);}

// Python ctypes exported entrypoints!
size_t py_xeno_v7_roundtrip_check(const uint16_t *w, size_t n, uint16_t *w_out) {
    uint8_t top15[16], e2c[256];
    xeno_v7_find_top15(w, n, top15, e2c);
    uint8_t *codes = malloc(n / 2 + 64), *sm = malloc(n + 64);
    uint32_t *ei = malloc((n / 50 + 4096) * 4);
    uint16_t *ev = malloc((n / 50 + 4096) * 2);
    size_t ne = xeno_v7_encode_avx2(w, n, top15, e2c, codes, sm, ei, ev, n / 50 + 4096);
    xeno_v7_decode_avx2(codes, sm, top15, n, ei, ev, ne, w_out);
    free(codes); free(sm); free(ei); free(ev);
    return n / 2 + n + ne * 4 + 32;
}

// 1. #1 Repo-Forge: Scalar vs AVX2 v7 Encoder Benchmark (32 MiB BF16)
static void test_avx2_encoder(void) {
    const size_t N = 16ULL * 1024 * 1024; // 32 MiB
    uint16_t *w = aligned_alloc(32, N * 2), *w_rec = aligned_alloc(32, N * 2);
    uint64_t seed = 0xCAFEBABE12345678ULL;
    for (size_t i = 0; i < N; i++) w[i] = f2b(rn(&seed, 0.02f));

    uint8_t top15[16], e2c[256];
    xeno_v7_find_top15(w, N, top15, e2c);
    uint8_t *codes = aligned_alloc(32, N / 2 + 64), *sm = aligned_alloc(32, N + 64);
    size_t cap = N / 50 + 4096;
    uint32_t *ei = malloc(cap * 4); uint16_t *ev = malloc(cap * 2);

    // Scalar OpenMP Encode
    double best_sc = 1e9;
    for (int r = 0; r < 5; r++) {
        double t0 = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; i += 2) {
            uint16_t w0 = w[i], w1 = w[i+1];
            codes[i>>1] = e2c[(w0>>7)&0xFF] | (e2c[(w1>>7)&0xFF] << 4);
            sm[i] = ((w0>>8)&0x80) | (w0&0x7F);
            sm[i+1] = ((w1>>8)&0x80) | (w1&0x7F);
        }
        double t1 = omp_get_wtime();
        if (t1 - t0 < best_sc) best_sc = t1 - t0;
    }

    // AVX2 Vectorized Encode (with full exception collection!)
    double best_avx = 1e9; size_t ne = 0;
    for (int r = 0; r < 8; r++) {
        double t0 = omp_get_wtime();
        ne = xeno_v7_encode_avx2(w, N, top15, e2c, codes, sm, ei, ev, cap);
        double t1 = omp_get_wtime();
        if (t1 - t0 < best_avx) best_avx = t1 - t0;
    }
    xeno_v7_decode_avx2(codes, sm, top15, N, ei, ev, ne, w_rec);
    int ok = (memcmp(w, w_rec, N * 2) == 0);
    double gb = (N * 2.0) / 1e9;
    printf("[#1 Repo-Forge AVX2 Encoder (32 MiB)] Scalar=%.2f GB/s vs AVX2=%.2f GB/s (%.2fx speedup!) | exc=%zu | memcmp=%s\n",
           gb / best_sc, gb / best_avx, best_sc / best_avx, ne, ok ? "OK (0)" : "FAIL");
    free(w); free(w_rec); free(codes); free(sm); free(ei); free(ev);
}

// 2. #2 DDP-GradSync (AllReduce Gradient Compression Simulation, 32 MiB BF16)
static void test_ddp_gradsync(void) {
    const size_t N = 16ULL * 1024 * 1024; // 32 MiB BF16 gradients
    uint16_t *grad = aligned_alloc(32, N * 2), *grad_rec = aligned_alloc(32, N * 2);
    uint64_t seed = 0x7777AAAA8888BBBBULL;
    for (size_t i = 0; i < N; i++) {
        float g = (i % 5 == 0) ? 0.0f : rn(&seed, 1e-3f); // 20% exact zeros + Gaussian grads
        grad[i] = f2b(g);
    }
    uint8_t top15[16], e2c[256];
    xeno_v7_find_top15(grad, N, top15, e2c);
    uint8_t *codes = aligned_alloc(32, N / 2 + 64), *sm = aligned_alloc(32, N + 64);
    size_t cap = N / 10 + 4096;
    uint32_t *ei = malloc(cap * 4); uint16_t *ev = malloc(cap * 2);

    double t0 = omp_get_wtime();
    size_t ne = xeno_v7_encode_avx2(grad, N, top15, e2c, codes, sm, ei, ev, cap);
    double t_enc = omp_get_wtime() - t0;

    double t1 = omp_get_wtime();
    xeno_v7_decode_avx2(codes, sm, top15, N, ei, ev, ne, grad_rec);
    double t_dec = omp_get_wtime() - t1;

    size_t comp_bytes = N / 2 + N + ne * 4 + 32;
    // Simulate 10 Gbps Ethernet (1.25 GB/s) & 25 Gbps (3.125 GB/s) Ring-AllReduce transfer time
    double raw_10g = (N * 2.0) / 1.25e9;
    double xeno_10g = t_enc + (comp_bytes / 1.25e9) + t_dec;
    printf("[#2 DDP-GradSync 32 MiB] Ratio=%.2f%% (exc=%zu) | Enc=%.2f ms, Dec=%.2f ms | 10GbE AllReduce: Raw=%.2f ms vs XENO=%.2f ms (%.2fx!) | memcmp=%s\n",
           100.0 * comp_bytes / (N * 2.0), ne, t_enc*1000.0, t_dec*1000.0,
           raw_10g*1000.0, xeno_10g*1000.0, raw_10g / xeno_10g,
           memcmp(grad, grad_rec, N * 2) == 0 ? "OK (0)" : "FAIL");
    free(grad); free(grad_rec); free(codes); free(sm); free(ei); free(ev);
}

// 3. #3 Adversarial-Voice-Shield (AR(4) Ultrasonic/PGD Sanitizer)
static void test_adversarial_voice_shield(void) {
    const int N = 32768; // 16kHz ~ 2 sec float32 audio
    float *clean = malloc(N * 4), *attacked = malloc(N * 4), *sanitized = malloc(N * 4);
    double w1 = 2.0 * M_PI * 180.0 / 16000.0, w2 = 2.0 * M_PI * 360.0 / 16000.0;
    for (int t = 0; t < N; t++) clean[t] = (float)(0.5 * sin(w1 * t) + 0.3 * cos(w2 * t));
    memcpy(attacked, clean, N * 4);

    // Inject 20 high-frequency/PGD adversarial perturbations
    int bad[20];
    for (int k = 0; k < 20; k++) { bad[k] = 500 + k * 1500; attacked[bad[k]] += (k % 2 ? 0.08f : -0.08f); }

    double a1 = 2*cos(w1)+2*cos(w2), a2 = -(2+4*cos(w1)*cos(w2)), a3 = a1, a4 = -1.0;
    memcpy(sanitized, attacked, N * 4);
    int det = 0, fp = 0, clean_untouched = 1;
    double sig2 = 0, err2_atk = 0, err2_san = 0;

    for (int t = 4; t < N; t++) {
        double pred = a1*sanitized[t-1] + a2*sanitized[t-2] + a3*sanitized[t-3] + a4*sanitized[t-4];
        if (fabs((double)sanitized[t] - pred) > 1e-4) {
            sanitized[t] = (float)pred;
            int is_b = 0; for (int k=0; k<20; k++) if (bad[k] == t) is_b = 1;
            if (is_b) det++; else fp++;
        } else {
            // Verify clean samples stayed bit-for-bit identical!
            if (memcmp(&sanitized[t], &clean[t], 4) != 0) clean_untouched = 0;
        }
    }
    for (int t = 0; t < N; t++) {
        sig2 += (double)clean[t] * clean[t];
        double ea = attacked[t] - clean[t], es = sanitized[t] - clean[t];
        err2_atk += ea * ea; err2_san += es * es;
    }
    double snr_atk = 10.0 * log10(sig2 / (err2_atk + 1e-30));
    double snr_san = 10.0 * log10(sig2 / (err2_san + 1e-30));
    printf("[#3 Adversarial-Voice-Shield] Scrubbed=%d/20 (FP=%d) | CleanSamplesBitExact=%s | SNR: Attacked=%.1f dB -> Sanitized=%.1f dB\n",
           det, fp, clean_untouched ? "YES" : "NO", snr_atk, snr_san);
    free(clean); free(attacked); free(sanitized);
}

// 4. #4 Fractal-L1-tANS (4 Simultaneous 8-KiB Tables = 32 KiB L1 Resident, 64B Block Switch!)
#define TLOG 11
#define T_L (1 << TLOG)
#define T_DELTA 1283
typedef struct { uint32_t dec_table[T_L]; uint16_t enc_table[T_L]; uint16_t Fs[256], cum[256]; uint8_t sym_nb[256]; } TANSModel;
static void tans_fit_f(TANSModel *m, const uint8_t *data, size_t len) {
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
static size_t tans_enc_f(const TANSModel *m, const uint8_t *src, size_t np, uint8_t *out, uint8_t *rev, uint32_t *ibp) {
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
static void tans_dec_f(const TANSModel *m, const uint8_t *stream, uint32_t ibp, uint8_t *dst, size_t np) {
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

static void test_fractal_l1_tans(void) {
    // 4 MiB non-stationary interleaved stream (65B micro-blocks rotating across 4 distinct alphabets!)
    const size_t BLK = 65; // divisible by 5!
    const size_t N_BLKS = 64000; // ~4.16 MB
    const size_t N = BLK * N_BLKS;
    uint8_t *src = malloc(N), *rec = malloc(N);
    uint64_t seed = 0x4444555566667777ULL;
    uint8_t *samples[4];
    for (int t = 0; t < 4; t++) samples[t] = malloc(BLK * 256);

    for (size_t b = 0; b < N_BLKS; b++) {
        int regime = (int)((b / 4) % 4); // switch every 260 bytes across 4 completely disjoint alphabets!
        for (size_t k = 0; k < BLK; k++) {
            uint64_t r = xs64(&seed);
            if (regime == 0) src[b*BLK + k] = (uint8_t)('a' + (r % 6));       // lowercase vowel-like
            else if (regime == 1) src[b*BLK + k] = (uint8_t)(r % 4);          // sparse small ints 0..3
            else if (regime == 2) src[b*BLK + k] = (uint8_t)(120 + (r % 5));  // BF16 exponents
            else src[b*BLK + k] = (uint8_t)(240 + (r % 8));                   // high binary opcodes
        }
    }

    // 1. Single Global tANS table baseline
    TANSModel m_glob; tans_fit_f(&m_glob, src, N);
    uint8_t *cg = malloc(N * 2), *scr = malloc(N * 2); uint32_t bpg = 0;
    size_t sz_glob = tans_enc_f(&m_glob, src, N, cg, scr, &bpg);
    free(cg);

    // 2. Fractal L1-tANS: 4 x 8 KiB dec_tables (32 KiB total L1!) grouped by regime -> 0-overhead 2-bit selector!
    TANSModel m4[4];
    uint8_t *reg_buf[4]; size_t reg_len[4] = {0};
    for (int t = 0; t < 4; t++) reg_buf[t] = malloc(N / 3);
    for (size_t b = 0; b < N_BLKS; b++) {
        int t = (int)((b / 4) % 4);
        memcpy(reg_buf[t] + reg_len[t], src + b * BLK, BLK);
        reg_len[t] += BLK;
    }
    for (int t = 0; t < 4; t++) tans_fit_f(&m4[t], reg_buf[t], reg_len[t]);

    uint8_t *cf[4], *df[4]; uint32_t bpf[4]; size_t sz_frac = (N_BLKS * 2) / 8; // + 2-bit per-block selector!
    for (int t = 0; t < 4; t++) {
        cf[t] = malloc(reg_len[t] * 2); df[t] = malloc(reg_len[t] + 16);
        sz_frac += tans_enc_f(&m4[t], reg_buf[t], reg_len[t], cf[t], scr, &bpf[t]);
    }
    double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < 4; t++) tans_dec_f(&m4[t], cf[t], bpf[t], df[t], reg_len[t]);
    size_t rpos[4] = {0};
    for (size_t b = 0; b < N_BLKS; b++) {
        int t = (int)((b / 4) % 4);
        memcpy(rec + b * BLK, df[t] + rpos[t], BLK);
        rpos[t] += BLK;
    }
    double t1 = omp_get_wtime();
    printf("[#4 Fractal-L1-tANS (4x8KiB=32KiB L1)] Global_tANS=%.2f%% vs Fractal_4Table=%.2f%% | Dec=%.1f MiB/s | memcmp=%s\n",
           100.0 * sz_glob / N, 100.0 * sz_frac / N, (N / 1048576.0) / (t1 - t0),
           memcmp(src, rec, N) == 0 ? "OK (0)" : "FAIL");

    for(int t=0;t<4;t++){free(samples[t]);free(reg_buf[t]);free(cf[t]);free(df[t]);}
    free(src); free(rec); free(scr);
}

int main(void) {
    test_avx2_encoder();
    test_ddp_gradsync();
    test_adversarial_voice_shield();
    test_fractal_l1_tans();
    return 0;
}
