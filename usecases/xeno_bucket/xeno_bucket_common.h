// xeno_bucket_common.h - shared code for the bucket-factoring miracle suite:
// platform shims, phi transforms, SHA-256, and the 11-bit 5-way tANS engine.
//
// Same source builds on Linux and Windows.
#ifndef XENO_BUCKET_COMMON_H
#define XENO_BUCKET_COMMON_H
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#include <malloc.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <immintrin.h>
#include <omp.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440
#endif

// --- platform shims -------------------------------------------------------
#ifdef _WIN32
static void* amalloc(size_t n, size_t a) { return _aligned_malloc(n, a); }
static void  afree(void* p) { _aligned_free(p); }
#else
static void* amalloc(size_t n, size_t a) { void* p; if (posix_memalign(&p, a, n)) return NULL; return p; }
static void  afree(void* p) { free(p); }
#endif

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline int32_t  phi32(uint32_t u) { uint32_t m = u & 0x7FFFFFFFu; return ((u >> 31) == 0) ? (int32_t)m : (int32_t)(0u - m - 1u); }
static inline uint32_t phi32_inv(int32_t v) { return (v >= 0) ? (uint32_t)v : (0x80000000u | (~(uint32_t)v)); }
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31);
}

static inline size_t enc_sv(int32_t v, uint8_t* dst) {
    uint32_t z = ((uint32_t)v << 1) ^ (uint32_t)(v >> 31);
    size_t n = 0; while (z >= 0x80U) { dst[n++] = (z & 0x7FU) | 0x80U; z >>= 7; } dst[n++] = (uint8_t)z; return n;
}
static inline int32_t dec_sv(const uint8_t** p) {
    const uint8_t* s = *p; uint32_t z = 0; int sh = 0;
    while (1) { uint8_t b = *s++; z |= (uint32_t)(b & 0x7FU) << sh; if (!(b & 0x80U)) break; sh += 7; }
    *p = s; return (int32_t)((z >> 1) ^ (0U - (z & 1U)));
}

// --- SHA-256 --------------------------------------------------------------
typedef struct { uint32_t state[8]; uint64_t bitlen; uint8_t data[64]; size_t datalen; } SHA256_CTX;
static const uint32_t K256[64] = {
  0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
  0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
  0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
  0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
  0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
  0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
  0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
  0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};
#define ROR32(x,n) (((x)>>(n))|((x)<<(32-(n))))
static void sha256_transform(SHA256_CTX* c, const uint8_t d[]) {
    uint32_t m[64], a, b, cc, dd, e, f, g, h, t1, t2;
    for (int i = 0, j = 0; i < 16; i++, j += 4) m[i] = ((uint32_t)d[j] << 24) | ((uint32_t)d[j + 1] << 16) | ((uint32_t)d[j + 2] << 8) | d[j + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR32(m[i - 15], 7) ^ ROR32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = ROR32(m[i - 2], 17) ^ ROR32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    a = c->state[0]; b = c->state[1]; cc = c->state[2]; dd = c->state[3];
    e = c->state[4]; f = c->state[5]; g = c->state[6]; h = c->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ROR32(e, 6) ^ ROR32(e, 11) ^ ROR32(e, 25), ch = (e & f) ^ ((~e) & g);
        t1 = h + S1 + ch + K256[i] + m[i];
        uint32_t S0 = ROR32(a, 2) ^ ROR32(a, 13) ^ ROR32(a, 22), maj = (a & b) ^ (a & cc) ^ (b & cc);
        t2 = S0 + maj; h = g; g = f; f = e; e = dd + t1; dd = cc; cc = b; b = a; a = t1 + t2;
    }
    c->state[0] += a; c->state[1] += b; c->state[2] += cc; c->state[3] += dd;
    c->state[4] += e; c->state[5] += f; c->state[6] += g; c->state[7] += h;
}
static void sha256_all(const uint8_t* data, size_t len, uint8_t hash[32]) {
    SHA256_CTX c = {.state = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19}, .bitlen = 0, .datalen = 0};
    for (size_t i = 0; i < len; i++) { c.data[c.datalen++] = data[i]; if (c.datalen == 64) { sha256_transform(&c, c.data); c.bitlen += 512; c.datalen = 0; } }
    size_t i = c.datalen;
    if (c.datalen < 56) { c.data[i++] = 0x80; while (i < 56) c.data[i++] = 0; }
    else { c.data[i++] = 0x80; while (i < 64) c.data[i++] = 0; sha256_transform(&c, c.data); memset(c.data, 0, 56); }
    c.bitlen += c.datalen * 8;
    for (int j = 0; j < 8; j++) c.data[63 - j] = (uint8_t)(c.bitlen >> (j * 8));
    sha256_transform(&c, c.data);
    for (int j = 0; j < 8; j++) { hash[j * 4] = (c.state[j] >> 24); hash[j * 4 + 1] = (c.state[j] >> 16); hash[j * 4 + 2] = (c.state[j] >> 8); hash[j * 4 + 3] = c.state[j]; }
}

// --- 11-bit 5-way tANS -----------------------------------------------------
#define TLOG 11
#define L_TANS (1 << TLOG)
#define DELTA_TANS 1283

typedef struct {
    uint32_t dec_table[L_TANS];
    uint16_t enc_sym_start[256], enc_freq[256], next_state[L_TANS], sym_table[L_TANS];
    uint8_t  enc_k[256];
} TansModel;

static void tans_build_delta(TansModel* m, const uint64_t counts[256], uint32_t delta) {
    uint64_t sum = 0; for (int s = 0; s < 256; s++) sum += counts[s];
    if (!sum) sum = 1;
    uint16_t norm[256]; int ass = 0, mx = 0;
    for (int s = 0; s < 256; s++) {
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
        m->enc_k[s] = (uint8_t)(TLOG - (31 - __builtin_clz((uint32_t)norm[s])));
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
static void tans_build(TansModel* m, const uint64_t counts[256]) { tans_build_delta(m, counts, DELTA_TANS); }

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

static size_t compress_4planes(const int32_t* res, size_t n, uint8_t** out_bufs, size_t* out_lens, TansModel tm[4]) {
    uint8_t* b[4]; uint64_t cnt[4][256] = {{0}};
    for (int p = 0; p < 4; p++) b[p] = malloc(n);
    for (size_t i = 0; i < n; i++) {
        uint32_t z = ((uint32_t)res[i] << 1) ^ (uint32_t)(res[i] >> 31);
        for (int p = 0; p < 4; p++) { uint8_t v = (z >> (8 * p)) & 0xFF; b[p][i] = v; cnt[p][v]++; }
    }
    size_t tot = 0;
    for (int p = 0; p < 4; p++) {
        tans_build(&tm[p], cnt[p]);
        out_bufs[p] = malloc(n * 2 + 2048);
        out_lens[p] = tans5_enc(&tm[p], b[p], n, out_bufs[p], n * 2 + 2048);
        tot += out_lens[p];
        free(b[p]);
    }
    return tot;
}

static void decompress_4planes(uint8_t* const bufs[4], TansModel tm[4], size_t n, int32_t* res) {
    uint8_t* db[4];
    for (int p = 0; p < 4; p++) { db[p] = malloc(n); tans5_dec(&tm[p], bufs[p], n, db[p]); }
    for (size_t i = 0; i < n; i++) {
        uint32_t z = (uint32_t)db[0][i] | ((uint32_t)db[1][i] << 8) | ((uint32_t)db[2][i] << 16) | ((uint32_t)db[3][i] << 24);
        res[i] = (int32_t)((z >> 1) ^ (0U - (z & 1U)));
    }
    for (int p = 0; p < 4; p++) free(db[p]);
}

#endif // XENO_BUCKET_COMMON_H
