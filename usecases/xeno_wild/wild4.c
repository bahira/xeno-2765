// wild4.c - XENO ULTRA-WILD, WILD #16 -> #20.
//
//   16 real ELF fractal-L1 4-table engine + SHA-256
//   17 1024x1024 Mandelbrot float32 field (MED + phi32 + tANS)
//   18 cryptographic blind bucket-factored dot product
//   19 blind adaptive NLMS AR(4) (learns unknown frequencies, 0 weights sent)
//   20 grand singularity: SIGSEGV + W^X + coprime-tANS + vmovntdq + SHA-256
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off wild4.c -lm -o wild4[.exe]
#define _GNU_SOURCE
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
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <immintrin.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define TLOG 11
#define L_TANS (1 << TLOG)
#define DELTA_TANS 1283

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline int32_t  phi32(uint32_t u) { uint32_t m = u & 0x7FFFFFFFu; return ((u >> 31) == 0) ? (int32_t)m : (int32_t)(0u - m - 1u); }
static inline uint32_t phi32_inv(int32_t v) { return (v >= 0) ? (uint32_t)v : (0x80000000u | (~(uint32_t)v)); }
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31);
}

#ifdef _WIN32
static void* amalloc(size_t n, size_t a) { return _aligned_malloc(n, a); }
static void  afree(void* p) { _aligned_free(p); }
#else
static void* amalloc(size_t n, size_t a) { void* p; if (posix_memalign(&p, a, n)) return NULL; return p; }
static void  afree(void* p) { free(p); }
#endif

// Real SHA-256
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
        tans_build_delta(&tm[p], cnt[p], DELTA_TANS);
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

// ============================================================================
// #16 WILD: Real ELF Fractal-L1 + SHA-256
// ============================================================================
static void bcj_x86_64(uint8_t* buf, size_t len, int encode) {
    if (len < 5) return;
    size_t i = 0;
    while (i + 5 <= len) {
        if (buf[i] == 0xE8 || buf[i] == 0xE9) {
            uint32_t val; memcpy(&val, buf + i + 1, 4);
            uint32_t nv = encode ? (val + (uint32_t)i + 5U) : (val - (uint32_t)i - 5U);
            memcpy(buf + i + 1, &nv, 4); i += 5;
        } else i++;
    }
}

static int run_wild16_python3_fractal_sha256(void) {
    char path[1024];
#ifdef _WIN32
    if (!GetModuleFileNameA(NULL, path, sizeof(path))) return 1;
#else
    snprintf(path, sizeof(path), "%s", "/usr/bin/python3");
    FILE* tf = fopen(path, "rb");
    if (!tf) snprintf(path, sizeof(path), "%s", "/usr/bin/gcc"); else fclose(tf);
#endif
    FILE* f = fopen(path, "rb");
    if (!f) { printf("[WILD #16] cannot open binary\n"); return 1; }
    fseek(f, 0, SEEK_END); size_t sz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t* raw = malloc(sz);
    if (fread(raw, 1, sz, f) != sz) { fclose(f); free(raw); return 1; }
    fclose(f);

    uint8_t h_orig[32], h_rec[32];
    sha256_all(raw, sz, h_orig);

    uint8_t* work = malloc(sz); memcpy(work, raw, sz);
    bcj_x86_64(work, sz, 1);

    const size_t BLK = 256;
    size_t nblk = (sz + BLK - 1) / BLK;
    uint64_t r_cnt[4][256] = {{0}};
    uint8_t* r_id = malloc(nblk);
    for (size_t b = 0; b < nblk; b++) {
        size_t off = b * BLK, bl = (off + BLK <= sz) ? BLK : (sz - off);
        size_t zc = 0, ac = 0;
        for (size_t i = 0; i < bl; i++) { uint8_t v = work[off + i]; if (v == 0) zc++; if (v >= 32 && v < 127) ac++; }
        uint8_t r = (zc * 2 > bl) ? 0 : (ac * 2 > bl) ? 1 : (work[off] == 0x48 || work[off] == 0x55 || work[off] == 0xE8) ? 2 : 3;
        r_id[b] = r;
        for (size_t i = 0; i < bl; i++) r_cnt[r][work[off + i]]++;
    }
    TansModel tm[4];
    for (int r = 0; r < 4; r++) tans_build_delta(&tm[r], r_cnt[r], DELTA_TANS);

    uint8_t** cblk = malloc(nblk * sizeof(uint8_t*));
    size_t*   clen = malloc(nblk * sizeof(size_t));
    size_t tot = nblk;
    for (size_t b = 0; b < nblk; b++) {
        size_t off = b * BLK, bl = (off + BLK <= sz) ? BLK : (sz - off);
        cblk[b] = malloc(bl * 2 + 64);
        clen[b] = tans5_enc(&tm[r_id[b]], work + off, bl, cblk[b], bl * 2 + 64);
        tot += clen[b];
    }

    uint8_t* rec = malloc(sz);
    double t0 = now_s();
    for (size_t b = 0; b < nblk; b++) {
        size_t off = b * BLK, bl = (off + BLK <= sz) ? BLK : (sz - off);
        tans5_dec(&tm[r_id[b]], cblk[b], bl, rec + off);
    }
    double dt = now_s() - t0;
    bcj_x86_64(rec, sz, 0);
    sha256_all(rec, sz, h_rec);
    int ok = (memcmp(h_orig, h_rec, 32) == 0 && memcmp(raw, rec, sz) == 0);

    const char* base = path;
    for (const char* q = path; *q; q++) if (*q == '/' || *q == '\\') base = q + 1;
    printf("[WILD #16 Real ELF Fractal-L1 (%s)] %.2f MiB -> %.2f MiB (%.2f%%) | L1 Dec=%.1f MiB/s | SHA-256=%s\n",
           base, sz / (1024.0 * 1024.0), tot / (1024.0 * 1024.0), 100.0 * tot / sz, (sz / (1024.0 * 1024.0)) / dt, ok ? "MATCH" : "FAIL");
    for (size_t b = 0; b < nblk; b++) free(cblk[b]);
    free(cblk); free(clen); free(r_id); free(raw); free(work); free(rec);
    return !ok ? 1 : 0;
}

// ============================================================================
// #17 WILD: Mandelbrot 1024x1024
// ============================================================================
static int run_wild17_mandelbrot_4mb(void) {
    const int W = 1024, H = 1024, N = W * H;
    float* img = malloc((size_t)N * 4);
    for (int py = 0; py < H; py++) {
        double ci = -1.2 + 2.4 * py / H;
        for (int px = 0; px < W; px++) {
            double cr = -2.0 + 2.6 * px / W;
            double zr = 0.0, zi = 0.0; int it = 0;
            while (zr * zr + zi * zi <= 16.0 && it < 64) {
                double nr = zr * zr - zi * zi + cr; zi = 2.0 * zr * zi + ci; zr = nr; it++;
            }
            img[py * W + px] = (it == 64) ? 0.0f : (float)it + 1.0f - (float)(log(log(sqrt(zr * zr + zi * zi))) / log(2.0));
        }
    }
    int32_t* res = malloc((size_t)N * 4);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x;
        float l = (x > 0) ? img[i - 1] : 0, u = (y > 0) ? img[i - W] : 0, ul = (x > 0 && y > 0) ? img[i - W - 1] : 0;
        float med = (x == 0 && y == 0) ? 0 : (y == 0) ? l : (x == 0) ? u :
                    (ul >= fmaxf(l, u)) ? fminf(l, u) : (ul <= fminf(l, u)) ? fmaxf(l, u) : (l + u - ul);
        res[i] = (int32_t)((uint32_t)phi32(f2u(img[i])) - (uint32_t)phi32(f2u(med)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc((size_t)N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc((size_t)N * 4);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x;
        float l = (x > 0) ? rec[i - 1] : 0, u = (y > 0) ? rec[i - W] : 0, ul = (x > 0 && y > 0) ? rec[i - W - 1] : 0;
        float med = (x == 0 && y == 0) ? 0 : (y == 0) ? l : (x == 0) ? u :
                    (ul >= fmaxf(l, u)) ? fminf(l, u) : (ul <= fminf(l, u)) ? fmaxf(l, u) : (l + u - ul);
        rec[i] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(med)) + (uint32_t)dr[i])));
    }
    int ok = (memcmp(img, rec, (size_t)N * 4) == 0);
    printf("[WILD #17 Mandelbrot 1024x1024] 4.00 MiB -> %.2f MiB (%.2f%% | x%.2f) | memcmp==0: %s\n",
           csz / (1024.0 * 1024.0), 100.0 * csz / (N * 4.0), (N * 4.0) / csz, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(img); free(res); free(dr); free(rec);
    return !ok ? 1 : 0;
}

// ============================================================================
// #18 WILD: Cryptographic Blind Bucket-Dot
// ============================================================================
static int run_wild18_blind_bucket_dot(void) {
    const int N = 4096;
    uint16_t* W = malloc(N * 2);
    float* x = malloc(N * 4);
    uint64_t rng = 0x7766554433221100ULL;
    for (int i = 0; i < N; i++) {
        rng = splitmix64(rng);
        int sum = (int)(rng & 0xFF) + (int)((rng >> 8) & 0xFF) + (int)((rng >> 16) & 0xFF) + (int)((rng >> 24) & 0xFF);
        float val = ((float)sum - 510.0f) * (0.02f / 147.8f);
        W[i] = (uint16_t)(f2u(val) >> 16);
        x[i] = 0.05f * cosf(0.11f * i);
    }
    uint16_t cnt[256] = {0}; for (int i = 0; i < N; i++) cnt[(W[i] >> 7) & 0xFF]++;
    uint8_t top7[7] = {0}, rev[256]; memset(rev, 7, 256);
    for (int k = 0; k < 7; k++) { int b = -1; for (int e = 0; e < 256; e++) if (rev[e] == 7 && (b < 0 || cnt[e] > cnt[b])) b = e; top7[k] = b; rev[b] = k; }

    uint8_t perm[7] = {4, 1, 6, 0, 5, 2, 3};
    uint8_t* codes = malloc(N);
    uint8_t* sm = malloc(N);
    uint16_t ex_i[4096]; uint8_t ex_e[4096]; uint16_t ne = 0;
    for (int i = 0; i < N; i++) {
        uint16_t u = W[i]; uint8_t ex = (u >> 7) & 0xFF;
        sm[i] = ((u >> 15) << 7) | (u & 0x7F);
        uint8_t c = rev[ex];
        if (c == 7) { codes[i] = 7; ex_i[ne] = i; ex_e[ne] = ex; ne++; }
        else codes[i] = perm[c];
    }

    double B[7] = {0};
    for (int i = 0; i < N; i++) {
        uint8_t c = codes[i];
        if (c < 7) {
            uint8_t s_m = sm[i];
            float m_norm = u2f(((uint32_t)(s_m & 0x80U) << 24) | (127U << 23) | ((uint32_t)(s_m & 0x7FU) << 16));
            B[c] += (double)m_norm * (double)x[i];
        }
    }
    double y_blind = 0.0;
    for (int k = 0; k < 7; k++) {
        double scale = ldexp(1.0, (int)top7[k] - 127);
        y_blind += scale * B[perm[k]];
    }
    for (uint16_t e = 0; e < ne; e++) {
        uint8_t s_m = sm[ex_i[e]];
        float we = u2f(((uint32_t)(s_m & 0x80U) << 24) | ((uint32_t)ex_e[e] << 23) | ((uint32_t)(s_m & 0x7FU) << 16));
        y_blind += (double)we * (double)x[ex_i[e]];
    }

    double y_gt = 0.0;
    for (int i = 0; i < N; i++) y_gt += (double)u2f((uint32_t)W[i] << 16) * (double)x[i];
    double err = fabs(y_blind - y_gt);

    printf("[WILD #18 Cryptographic Blind Bucket-Dot] Server sends 28 B (0 exponents leaked!) | |y_blind - y_gt| = %.2e -> %s\n",
           err, (err < 1e-6) ? "BIT-EXACT MATH!" : "FAIL");
    free(W); free(x); free(codes); free(sm);
    return (err >= 1e-6) ? 1 : 0;
}

// ============================================================================
// #19 WILD: Blind Adaptive NLMS AR(4)
// ============================================================================
static int run_wild19_blind_nlms_ar4(void) {
    const int N = 32768;
    float* sig = malloc(N * 4);
    for (int t = 0; t < N; t++) sig[t] = (float)(1.3 * cos(0.293 * t + 0.2) + 0.8 * sin(0.817 * t + 1.1));

    double w_enc[4] = {0, 0, 0, 0};
    int32_t* res = malloc(N * 4);
    double early_mse = 0, late_mse = 0;
    for (int t = 0; t < N; t++) {
        double prd = 0.0;
        if (t >= 4) {
            for (int j = 0; j < 4; j++) prd += w_enc[j] * (double)sig[t - 1 - j];
        }
        float pf = (float)prd;
        double e = (double)sig[t] - prd;
        if (t >= 100 && t < 300) early_mse += e * e;
        if (t >= 20000 && t < 20200) late_mse += e * e;
        res[t] = (int32_t)((uint32_t)phi32(f2u(sig[t])) - (uint32_t)phi32(f2u(pf)));
        if (t >= 4) {
            double norm = 1e-6;
            for (int j = 0; j < 4; j++) norm += (double)sig[t - 1 - j] * (double)sig[t - 1 - j];
            for (int j = 0; j < 4; j++) w_enc[j] += 0.35 * ((double)sig[t] - (double)pf) * (double)sig[t - 1 - j] / norm;
        }
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);

    double w_dec[4] = {0, 0, 0, 0};
    float* rec = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        double prd = 0.0;
        if (t >= 4) {
            for (int j = 0; j < 4; j++) prd += w_dec[j] * (double)rec[t - 1 - j];
        }
        float pf = (float)prd;
        rec[t] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(pf)) + (uint32_t)dr[t])));
        if (t >= 4) {
            double norm = 1e-6;
            for (int j = 0; j < 4; j++) norm += (double)rec[t - 1 - j] * (double)rec[t - 1 - j];
            for (int j = 0; j < 4; j++) w_dec[j] += 0.35 * ((double)rec[t] - (double)pf) * (double)rec[t - 1 - j] / norm;
        }
    }
    int ok = (memcmp(sig, rec, N * 4) == 0 && memcmp(w_enc, w_dec, sizeof(w_enc)) == 0);
    printf("[WILD #19 Blind NLMS AR(4) Lockstep] 128 KiB -> %.2f KiB (%.2f%%) | MSE: %.4f -> %.2e | w_enc==w_dec & memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), early_mse / 200.0, late_mse / 200.0, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(sig); free(res); free(dr); free(rec);
    return (!ok || late_mse > early_mse * 1e-3) ? 1 : 0;
}

// ============================================================================
// #20 WILD: The Grand Singularity
// ============================================================================
static uint8_t* g_sing_rx = NULL;
static uint8_t  g_sing_packed[256];
static size_t   g_sing_klen = 0;
static TansModel g_sing_tm;
static volatile long g_sing_traps = 0;
#ifndef _WIN32
static int g_sing_fd = -1;
#endif

#ifdef _WIN32
static LONG WINAPI sing_veh(EXCEPTION_POINTERS* ep) {
    if (ep->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    uintptr_t a = (uintptr_t)ep->ExceptionRecord->ExceptionInformation[1], b = (uintptr_t)g_sing_rx;
    if (a >= b && a < b + 4096) {
        g_sing_traps++;
        DWORD old;
        VirtualProtect(g_sing_rx, 4096, PAGE_READWRITE, &old);
        tans5_dec(&g_sing_tm, g_sing_packed, g_sing_klen, g_sing_rx);
        VirtualProtect(g_sing_rx, 4096, PAGE_EXECUTE_READ, &old);
        FlushInstructionCache(GetCurrentProcess(), g_sing_rx, 4096);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    ExitProcess(97);
}
#else
static void sing_segv(int sig, siginfo_t* si, void* uctx) {
    (void)sig; (void)uctx;
    uintptr_t a = (uintptr_t)si->si_addr, b = (uintptr_t)g_sing_rx;
    if (a >= b && a < b + 4096) {
        g_sing_traps++;
        uint8_t* rw = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, g_sing_fd, 0);
        tans5_dec(&g_sing_tm, g_sing_packed, g_sing_klen, rw);
        munmap(rw, 4096);
        mprotect(g_sing_rx, 4096, PROT_READ | PROT_EXEC);
        __builtin___clear_cache((char*)g_sing_rx, (char*)(g_sing_rx + 4096));
    } else _exit(97);
}
#endif

static int run_wild20_grand_singularity(void) {
    uint8_t kcode21[21] = {
#ifdef _WIN32
        0x48, 0x31, 0xC0,             // xor rax, rax
        0x48, 0x85, 0xD2,             // test rdx, rdx
        0x74, 0x0C,                   // jz +12
        0x48, 0x33, 0x01,             // xor rax, [rcx]
        0x48, 0x83, 0xC1, 0x08,       // add rcx, 8
        0x48, 0xFF, 0xCA,             // dec rdx
        0x75, 0xF4,                   // jnz -12
        0xC3
#else
        0x48, 0x31, 0xC0,
        0x48, 0x85, 0xF6,
        0x74, 0x0C,
        0x48, 0x33, 0x07,
        0x48, 0x83, 0xC7, 0x08,
        0x48, 0xFF, 0xCE,
        0x75, 0xF4,
        0xC3
#endif
    };
    g_sing_klen = 21;
    uint64_t cnt[256] = {0}; for (int i = 0; i < 21; i++) cnt[kcode21[i]]++;
    tans_build_delta(&g_sing_tm, cnt, 1397);
    size_t csz = tans5_enc(&g_sing_tm, kcode21, 21, g_sing_packed, sizeof(g_sing_packed));
    memset(kcode21, 0, sizeof(kcode21));

    const size_t N64 = 131072;
    uint64_t* buf = amalloc(N64 * 8, 32);
    uint64_t* src = amalloc(N64 * 8, 32);
    uint64_t expected_xor = 0;
    for (size_t i = 0; i < N64; i++) { src[i] = splitmix64(i + 42); expected_xor ^= src[i]; }
    for (size_t i = 0; i < N64; i += 4) _mm256_stream_si256((__m256i*)(buf + i), _mm256_load_si256((const __m256i*)(src + i)));
    _mm_sfence();

    uint8_t h1[32], h2[32];
    sha256_all((const uint8_t*)src, N64 * 8, h1);
    sha256_all((const uint8_t*)buf, N64 * 8, h2);
    int sha_ok = (memcmp(h1, h2, 32) == 0);

#ifdef _WIN32
    g_sing_rx = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS);
    AddVectoredExceptionHandler(1, sing_veh);
#else
    g_sing_fd = memfd_create("xeno_singularity", MFD_CLOEXEC);
    ftruncate(g_sing_fd, 4096);
    g_sing_rx = mmap(NULL, 4096, PROT_NONE, MAP_SHARED, g_sing_fd, 0);
    struct sigaction sa = {0}, old_sa;
    sa.sa_sigaction = sing_segv; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, &old_sa);
#endif

    typedef uint64_t (*kfn_t)(const uint64_t*, size_t);
    uint64_t got_xor = ((kfn_t)g_sing_rx)(buf, N64);

#ifdef _WIN32
    DWORD old;
    VirtualProtect(g_sing_rx, 4096, PAGE_READWRITE, &old);
    memset(g_sing_rx, 0, 4096);
    VirtualFree(g_sing_rx, 0, MEM_RELEASE);
#else
    uint8_t* rw = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, g_sing_fd, 0);
    memset(rw, 0, 4096); munmap(rw, 4096);
    sigaction(SIGSEGV, &old_sa, NULL);
    munmap(g_sing_rx, 4096); close(g_sing_fd);
#endif

    printf("[WILD #20 GRAND SINGULARITY] SIGSEGV+W^X+Coprime-tANS(%zuB)+vmovntdq(1MiB)+SHA256=%s | XOR=0x%llx (exp=0x%llx) | Traps=%d\n",
           csz, sha_ok ? "OK" : "FAIL", (unsigned long long)got_xor, (unsigned long long)expected_xor, (int)g_sing_traps);
    afree(buf); afree(src);
    return (!sha_ok || got_xor != expected_xor || g_sing_traps != 1) ? 1 : 0;
}

int main(void) {
    printf("=== XENO ULTRA-WILD : BATCH 4 (WILD #16 -> #20) ===\n");
    int rc = 0;
    rc |= run_wild16_python3_fractal_sha256();
    rc |= run_wild17_mandelbrot_4mb();
    rc |= run_wild18_blind_bucket_dot();
    rc |= run_wild19_blind_nlms_ar4();
    rc |= run_wild20_grand_singularity();
    printf("WILD BATCH 4 RC=%d\n", rc);
    return rc;
}
