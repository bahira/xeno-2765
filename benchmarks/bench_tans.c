// v6 GPR-only tANS (TLOG=11, 5-lane interleaved, _bzhi_u64) on real Qwen BF16 weights.
// The tANS engine below (TansModel, tans_build_delta, tans5_enc, tans5_dec) is copied
// verbatim from usecases/xeno_wild/wild4.c so this measures the shipped v6 decoder,
// not a reimplementation. Build: gcc -O3 -mavx2 -mbmi2 bench_tans.c -o bench_tans.exe
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TLOG 11
#define L_TANS (1 << TLOG)
#define DELTA_TANS 1283

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

typedef struct {
    uint32_t dec_table[L_TANS];
    uint16_t enc_sym_start[256], enc_freq[256], next_state[L_TANS], sym_table[L_TANS];
    uint8_t  enc_k[256];
} TansModel;

static void tans_build_delta(TansModel* m, const uint64_t counts[256], uint32_t delta, int zero_aware) {
    uint64_t sum = 0; for (int s = 0; s < 256; s++) sum += counts[s];
    if (!sum) sum = 1;
    uint16_t norm[256]; int ass = 0, mx = 0;
    for (int s = 0; s < 256; s++) {
        if (zero_aware && !counts[s]) { norm[s] = 0; continue; }   // no state for absent symbols
        uint64_t f = (counts[s] * L_TANS) / sum; if (!f) f = 1;
        norm[s] = (uint16_t)f; ass += (int)f; if (norm[s] > norm[mx]) mx = s;
    }
    while (ass > L_TANS) { int b = -1; for (int s = 0; s < 256; s++) if (norm[s] > 1 && (b < 0 || norm[s] > norm[b])) b = s; norm[b]--; ass--; }
    while (ass < L_TANS) { norm[mx]++; ass++; }
    uint32_t pos = 0;
    for (int s = 0; s < 256; s++) { m->enc_freq[s] = norm[s]; for (int k = 0; k < norm[s]; k++) { m->sym_table[pos] = s; pos = (pos + delta) & (L_TANS - 1); } }
    uint16_t cumul[256], sub_cur[256], off = 0;
    for (int s = 0; s < 256; s++) {
        cumul[s] = off; sub_cur[s] = norm[s]; off += norm[s];
        m->enc_k[s] = norm[s] ? (uint8_t)(TLOG - (31 - __builtin_clz((uint32_t)norm[s]))) : 0;
        m->enc_sym_start[s] = cumul[s];
    }
    for (int i = 0; i < L_TANS; i++) {
        uint8_t s = (uint8_t)m->sym_table[i];
        uint16_t sub = sub_cur[s]++;
        uint32_t nb = TLOG - (31 - __builtin_clz((uint32_t)sub));
        uint32_t new_idx = ((uint32_t)sub << nb) - L_TANS;
        m->dec_table[i] = (new_idx << 20) | (nb << 16) | s;
        m->next_state[cumul[s] + (sub - norm[s])] = (uint16_t)(L_TANS + i);
    }
}

static size_t tans5_enc(const TansModel* m, const uint8_t* src, size_t len, uint8_t* dst, size_t cap) {
    uint16_t st[5] = {L_TANS, L_TANS, L_TANS, L_TANS, L_TANS};
    uint8_t* tmp = dst + cap; uint64_t bbuf = 0; int bcnt = 0;
    int lane = (int)((len - 1) % 5);
    for (long long i = (long long)len - 1; i >= 0; i--) {
        uint8_t s = src[i]; uint16_t x = st[lane]; uint16_t Fs = m->enc_freq[s];
        int nb = m->enc_k[s]; uint16_t sub = x >> nb;
        if (sub < Fs) { nb--; sub = x >> nb; }
        bbuf = (bbuf << nb) | (uint32_t)(x & ((1U << nb) - 1U)); bcnt += nb;
        while (bcnt >= 8) { bcnt -= 8; *(--tmp) = (uint8_t)((bbuf >> bcnt) & 0xFFU); bbuf &= (1ULL << bcnt) - 1ULL; }
        st[lane] = m->next_state[m->enc_sym_start[s] + (sub - Fs)];
        lane = (lane == 0) ? 4 : (lane - 1);
    }
    uint8_t kr = (uint8_t)bcnt;
    if (kr > 0) *(--tmp) = (uint8_t)((bbuf << (8 - kr)) & 0xFFU);
    size_t slen = (size_t)((dst + cap) - tmp);
    for (int w = 0; w < 5; w++) { uint16_t idx = st[w] - L_TANS; memcpy(dst + 2 * w, &idx, 2); }
    dst[10] = kr; memmove(dst + 11, tmp, slen);
    memset(dst + 11 + slen, 0, 16);
    return 11 + slen;
}

static void tans5_dec(const TansModel* m, const uint8_t* src, size_t out_len, uint8_t* dst) {
    uint32_t st[5]; for (int w = 0; w < 5; w++) { uint16_t idx; memcpy(&idx, src + 2 * w, 2); st[w] = idx; }
    uint32_t bpos = (8U - src[10]) & 7U;
    const uint8_t* stream = src + 11; size_t bp = 0, i = 0;
    for (; i + 5 <= out_len; i += 5) {
        uint64_t win; memcpy(&win, stream + bp, 8);
        for (int w = 0; w < 5; w++) {
            uint32_t e = m->dec_table[st[w]]; dst[i + w] = (uint8_t)(e & 0xFFU);
            uint32_t nb = (e >> 16) & 0xFU;
            st[w] = (e >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb); bpos += nb;
        }
        bp += bpos >> 3; bpos &= 7U;
    }
    for (; i < out_len; i++) {
        int w = (int)(i % 5); uint64_t win; memcpy(&win, stream + bp, 8);
        uint32_t e = m->dec_table[st[w]]; dst[i] = (uint8_t)(e & 0xFFU);
        uint32_t nb = (e >> 16) & 0xFU;
        st[w] = (e >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb); bpos += nb; bp += bpos >> 3; bpos &= 7U;
    }
}

static void *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long s = ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc((size_t)s);
    if (fread(b, 1, (size_t)s, f) != (size_t)s) { perror(p); exit(1); }
    fclose(f); *n = (size_t)s; return b;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s raw.bin\n", argv[0]); return 1; }
    size_t rn; uint16_t *w = slurp(argv[1], &rn); size_t n = rn / 2;
    uint8_t *pe = malloc(n), *ps = malloc(n);
    for (size_t i = 0; i < n; i++) {
        pe[i] = (uint8_t)(w[i] >> 7);                               // exponent plane
        ps[i] = (uint8_t)(((w[i] >> 8) & 0x80) | (w[i] & 0x7F));     // sign + mantissa plane
    }
    uint8_t *plane[2] = {pe, ps}; const char *name[2] = {"exp", "s+m"};
    size_t tot[2] = {0, 0};
    for (int za = 0; za < 2; za++)
    for (int p = 0; p < 2; p++) {
        uint64_t cnt[256] = {0};
        for (size_t i = 0; i < n; i++) cnt[plane[p][i]]++;
        TansModel *m = malloc(sizeof(TansModel));
        tans_build_delta(m, cnt, DELTA_TANS, za);
        int nc = 4; size_t cn = n / nc;
        uint8_t *cbuf[4]; size_t clen[4] = {0};
        double t0 = now_s();
        #pragma omp parallel for schedule(static)
        for (int ch = 0; ch < nc; ch++) {
            size_t off = (size_t)ch * cn, ln = (ch == nc - 1) ? n - off : cn, cap = ln * 2 + 2048;
            cbuf[ch] = malloc(cap); clen[ch] = tans5_enc(m, plane[p] + off, ln, cbuf[ch], cap);
        }
        double te = now_s() - t0;
        uint8_t *db = malloc(n); double td = 1e9;
        for (int rep = 0; rep < 3; rep++) {
            t0 = now_s();
            #pragma omp parallel for schedule(static)
            for (int ch = 0; ch < nc; ch++) {
                size_t off = (size_t)ch * cn, ln = (ch == nc - 1) ? n - off : cn;
                tans5_dec(m, cbuf[ch], ln, db + off);
            }
            double d = now_s() - t0; if (d < td) td = d;
        }
        int ok = memcmp(db, plane[p], n) == 0;
        size_t cl = 0; for (int ch = 0; ch < nc; ch++) { cl += clen[ch]; free(cbuf[ch]); }
        printf("%s %-4s %zu -> %zu B  %6.2f%%  enc %7.1f MB/s  dec %7.1f MB/s  roundtrip=%s\n",
               za ? "zero" : "wild", name[p], n, cl, 100.0 * cl / n, n / 1e6 / te, n / 1e6 / td, ok ? "OK" : "FAIL");
        tot[za] += cl + 512;   // + 512 B for the normalized model
        free(db); free(m);
    }
    printf("total wild4-style: %zu -> %zu B  %.2f%%\n", rn, tot[0], 100.0 * tot[0] / rn);
    printf("total zero-aware  : %zu -> %zu B  %.2f%%  (v6, 2 planes, model included)\n", rn, tot[1], 100.0 * tot[1] / rn);
    return 0;
}
