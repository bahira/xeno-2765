// wild3.c - XENO ULTRA-WILD, WILD #11 -> #15.
//
//   11 drone IMU quaternion S^3 AR(2) + EMP self-healing
//   12 molecular dynamics Verlet trajectory + clash radar
//   13 256-bit signature inside live AVX2 Top7-3Bit GEMV
//   14 deepfake vocoder phase-artifact microscope
//   15 CPU RIP trace compressor + ROP-gadget detector
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off wild3.c -lm -o wild3[.exe]
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _WIN32
#include <malloc.h>
#endif
#include <immintrin.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define TLOG 11
#define L_TANS (1 << TLOG)
#define DELTA_TANS 1283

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

typedef struct {
    uint32_t dec_table[L_TANS];
    uint16_t enc_sym_start[256], enc_freq[256], next_state[L_TANS], sym_table[L_TANS];
    uint8_t  enc_k[256];
} TansModel;

static void tans_build(TansModel* m, const uint64_t counts[256]) {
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
    for (int s = 0; s < 256; s++) { m->enc_freq[s] = norm[s]; for (int k = 0; k < norm[s]; k++) { m->sym_table[pos] = s; pos = (pos + DELTA_TANS) & (L_TANS - 1); } }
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

// ============================================================================
// #11 WILD: Drone IMU Quaternion S^3
// ============================================================================
static int run_wild11_drone_quaternion(void) {
    const int T = 16384;
    double w = 0.015;
    double c1 = 2.0 * cos(w * 0.5);
    float* q = malloc(T * 4 * 4);
    for (int t = 0; t < T; t++) {
        double a = 0.5 * w * t;
        double s = sin(a), c = cos(a);
        double inv = 1.0 / sqrt(14.0);
        q[t * 4 + 0] = (float)c; q[t * 4 + 1] = (float)(s * 1.0 * inv); q[t * 4 + 2] = (float)(s * 2.0 * inv); q[t * 4 + 3] = (float)(s * 3.0 * inv);
    }
    int32_t* res = malloc(T * 4 * 4);
    for (int t = 0; t < T; t++) for (int j = 0; j < 4; j++) {
        float pf = (t >= 2) ? (float)(c1 * q[(t - 1) * 4 + j] - q[(t - 2) * 4 + j]) : 0.0f;
        res[t * 4 + j] = (int32_t)((uint32_t)phi32(f2u(q[t * 4 + j])) - (uint32_t)phi32(f2u(pf)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, T * 4, cb, cl, tm);
    int32_t* dr = malloc(T * 4 * 4); decompress_4planes(cb, tm, T * 4, dr);
    float* rec = malloc(T * 4 * 4);
    for (int t = 0; t < T; t++) for (int j = 0; j < 4; j++) {
        float pf = (t >= 2) ? (float)(c1 * rec[(t - 1) * 4 + j] - rec[(t - 2) * 4 + j]) : 0.0f;
        rec[t * 4 + j] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(pf)) + (uint32_t)dr[t * 4 + j])));
    }
    int ok = (memcmp(q, rec, T * 4 * 4) == 0);

    for (int k = 0; k < 100; k++) {
        int idx = (10 + k * 150) * 4 + (k % 4);
        rec[idx] = u2f(f2u(rec[idx]) ^ (1U << 30) ^ (1U << 31));
    }
    int healed = 0;
    for (int t = 2; t < T; t++) for (int j = 0; j < 4; j++) {
        double prd = c1 * rec[(t - 1) * 4 + j] - rec[(t - 2) * 4 + j];
        if (!(fabs((double)rec[t * 4 + j] - prd) <= 1e-4)) { rec[t * 4 + j] = (float)prd; healed++; }
    }
    double max_norm_err = 0.0;
    for (int t = 0; t < T; t++) {
        double nrm = sqrt(rec[t * 4] * rec[t * 4] + rec[t * 4 + 1] * rec[t * 4 + 1] + rec[t * 4 + 2] * rec[t * 4 + 2] + rec[t * 4 + 3] * rec[t * 4 + 3]);
        double e = fabs(nrm - 1.0); if (e > max_norm_err) max_norm_err = e;
    }
    printf("[WILD #11 Drone IMU S^3] 256 KiB -> %.2f KiB (%.2f%% | x%.2f) | EMP Heal=%d/100 | max||q|-1|=%.2e | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (T * 16), (double)(T * 16) / csz, healed, max_norm_err, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(q); free(res); free(dr); free(rec);
    return (!ok || healed != 100 || max_norm_err > 1e-5) ? 1 : 0;
}

// ============================================================================
// #12 WILD: Molecular Dynamics Verlet
// ============================================================================
static int run_wild12_md_verlet(void) {
    const int ATOMS = 256, STEPS = 256, N = ATOMS * STEPS;
    const float dt2 = 0.0001f;
    float* x = malloc(N * 4);
    for (int a = 0; a < ATOMS; a++) {
        float x0 = 1.0f + 0.05f * a, xm = x0 - 0.002f * cosf(0.1f * a);
        x[a] = xm; x[ATOMS + a] = x0;
    }
    for (int t = 2; t < STEPS; t++) {
        for (int a = 0; a < ATOMS; a++) {
            float xt = x[(t - 1) * ATOMS + a];
            float force = -2.5f * (xt - (1.0f + 0.05f * a));
            if ((t == 90 && a == 42) || (t == 160 && a == 111) || (t == 220 && a == 200)) force += 5000.0f;
            x[t * ATOMS + a] = 2.0f * xt - x[(t - 2) * ATOMS + a] + force * dt2;
        }
    }
    int32_t* res = malloc(N * 4);
    int clashes = 0, fp = 0;
    for (int t = 0; t < STEPS; t++) for (int a = 0; a < ATOMS; a++) {
        float xt = (t >= 2) ? x[(t - 1) * ATOMS + a] : 0.0f;
        float prd = (t >= 2) ? (2.0f * xt - x[(t - 2) * ATOMS + a] + (-2.5f * (xt - (1.0f + 0.05f * a))) * dt2) : 0.0f;
        double err = fabs((double)x[t * ATOMS + a] - prd);
        if (t >= 2 && err > 0.1) {
            if ((t == 90 && a == 42) || (t == 160 && a == 111) || (t == 220 && a == 200)) clashes++; else fp++;
        }
        res[t * ATOMS + a] = (int32_t)((uint32_t)phi32(f2u(x[t * ATOMS + a])) - (uint32_t)phi32(f2u(prd)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int t = 0; t < STEPS; t++) for (int a = 0; a < ATOMS; a++) {
        float xt = (t >= 2) ? rec[(t - 1) * ATOMS + a] : 0.0f;
        float prd = (t >= 2) ? (2.0f * xt - rec[(t - 2) * ATOMS + a] + (-2.5f * (xt - (1.0f + 0.05f * a))) * dt2) : 0.0f;
        rec[t * ATOMS + a] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(prd)) + (uint32_t)dr[t * ATOMS + a])));
    }
    int ok = (memcmp(x, rec, N * 4) == 0);
    printf("[WILD #12 MD Verlet Protein] 256 KiB -> %.2f KiB (%.2f%% | x%.2f) | Clashes=%d/3 (FP=%d) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, clashes, fp, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(x); free(res); free(dr); free(rec);
    return (!ok || clashes != 3 || fp != 0) ? 1 : 0;
}

// ============================================================================
// #13 WILD: Cryptographic Signature Inside Live AVX2 GEMV
// ============================================================================
static int run_wild13_gemv_watermark(void) {
    const int ROWS = 256, COLS = 4096;
    uint16_t* W = amalloc((size_t)ROWS * COLS * 2, 32);
    uint64_t rng = 0x11223344AABBCCDDULL;
    for (size_t i = 0; i < (size_t)ROWS * COLS; i++) {
        rng = splitmix64(rng);
        int sum = (int)(rng & 0xFF) + (int)((rng >> 8) & 0xFF) + (int)((rng >> 16) & 0xFF) + (int)((rng >> 24) & 0xFF);
        float val = ((float)sum - 510.0f) * (0.02f / 147.8f);
        W[i] = (uint16_t)(f2u(val) >> 16);
    }
    uint8_t sig[32]; for (int i = 0; i < 32; i++) sig[i] = (uint8_t)((i * 53 + 0x9D) & 0xFF);
    for (int b = 0; b < 256; b++) {
        W[b] = (W[b] & ~1U) | ((sig[b >> 3] >> (b & 7)) & 1U);
    }

    uint8_t* packed = amalloc((size_t)ROWS * 8192, 32);
    uint64_t* off = malloc((ROWS + 1) * 8); uint64_t cur = 0;
    for (int r = 0; r < ROWS; r++) {
        const uint16_t* w = W + r * COLS;
        uint16_t cnt[256] = {0}; for (int i = 0; i < COLS; i++) cnt[(w[i] >> 7) & 0xFF]++;
        uint8_t top7[8] = {0}, rev[256]; memset(rev, 7, 256);
        for (int k = 0; k < 7; k++) { int b = -1; for (int e = 0; e < 256; e++) if (rev[e] == 7 && (b < 0 || cnt[e] > cnt[b])) b = e; top7[k] = b; rev[b] = k; }
        uint8_t* dst = packed + cur; uint8_t* sm = dst + 12; uint8_t* p3 = sm + COLS; memset(p3, 0, 1544);
        uint16_t ex_i[4096]; uint8_t ex_e[4096]; uint16_t ne = 0;
        for (int i = 0; i < COLS; i += 8) {
            uint32_t p24 = 0;
            for (int j = 0; j < 8; j++) {
                uint16_t u = w[i + j]; uint8_t ex = (u >> 7) & 0xFF;
                sm[i + j] = ((u >> 15) << 7) | (u & 0x7F);
                uint8_t c = rev[ex]; if (c == 7) { ex_i[ne] = i + j; ex_e[ne] = ex; ne++; }
                p24 |= ((uint32_t)c) << (3 * j);
            }
            int bo = (i / 8) * 3; p3[bo] = p24 & 0xFF; p3[bo + 1] = (p24 >> 8) & 0xFF; p3[bo + 2] = (p24 >> 16) & 0xFF;
        }
        memcpy(dst, top7, 8); memcpy(dst + 8, &ne, 2);
        uint8_t* ep = p3 + 1544; if (ne) { memcpy(ep, ex_i, ne * 2); memcpy(ep + ne * 2, ex_e, ne); }
        off[r] = cur; cur += ((size_t)((ep + ne * 3) - dst) + 31ULL) & ~31ULL;
    }

    float* x = amalloc(COLS * 4, 32);
    for (int i = 0; i < COLS; i++) x[i] = 0.05f * sinf(0.03f * i);
    double max_dy = 0.0;
    const __m128i shuf_24 = _mm_setr_epi8(0,1, 0,1, 0,1, 1,2, 1,2, 1,2, 2,-1, 2,-1);
    const __m128i mul_24  = _mm_setr_epi16(1<<7, 1<<4, 1<<1, 1<<6, 1<<3, 1<<0, 1<<5, 1<<2);
    const __m128i mask7 = _mm_set1_epi16(7), seven = _mm_set1_epi16(7);
    const __m256i mask_s = _mm256_set1_epi32(0x80), mask_m = _mm256_set1_epi32(0x7F);

    for (int r = 0; r < ROWS; r++) {
        const uint8_t* src = packed + off[r];
        __m128i lut = _mm_setzero_si128(); memcpy(&lut, src, 8);
        uint16_t ne; memcpy(&ne, src + 8, 2);
        const uint8_t* sm = src + 12; const uint8_t* p3 = sm + COLS;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < COLS; i += 8) {
            uint32_t raw32; memcpy(&raw32, p3 + (i / 8) * 3, 4);
            __m128i v = _mm_srli_epi16(_mm_mullo_epi16(_mm_shuffle_epi8(_mm_cvtsi32_si128((int)raw32), shuf_24), mul_24), 7);
            __m128i codes = _mm_and_si128(v, mask7);
            __m128i exps8 = _mm_shuffle_epi8(lut, _mm_packus_epi16(codes, codes));
            __m256i is_exc = _mm256_cvtepi16_epi32(_mm_cmpeq_epi16(codes, seven));
            uint64_t sm64; memcpy(&sm64, sm + i, 8);
            __m256i sm32 = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)sm64));
            __m256i exp32 = _mm256_cvtepu8_epi32(exps8);
            __m256i wi = _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(sm32, mask_s), 24),
                         _mm256_or_si256(_mm256_slli_epi32(exp32, 23), _mm256_slli_epi32(_mm256_and_si256(sm32, mask_m), 16)));
            wi = _mm256_andnot_si256(is_exc, wi);
            acc = _mm256_fmadd_ps(_mm256_castsi256_ps(wi), _mm256_loadu_ps(x + i), acc);
        }
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        s4 = _mm_hadd_ps(s4, s4); s4 = _mm_hadd_ps(s4, s4);
        float y = _mm_cvtss_f32(s4);
        if (ne) {
            const uint16_t* ei = (const uint16_t*)(p3 + 1544); const uint8_t* ee = (const uint8_t*)(ei + ne);
            for (uint16_t e = 0; e < ne; e++) {
                uint8_t s_m = sm[ei[e]];
                y += u2f(((uint32_t)(s_m & 0x80) << 24) | ((uint32_t)ee[e] << 23) | ((uint32_t)(s_m & 0x7F) << 16)) * x[ei[e]];
            }
        }
        double gt = 0.0; for (int i = 0; i < COLS; i++) gt += (double)u2f((uint32_t)W[r * COLS + i] << 16) * (double)x[i];
        double dy = fabs((double)y - gt); if (dy > max_dy) max_dy = dy;
    }

    uint8_t ext[32] = {0};
    const uint8_t* sm0 = packed + off[0] + 12;
    for (int b = 0; b < 256; b++) ext[b >> 3] |= (uint8_t)((sm0[b] & 1U) << (b & 7));
    int sig_ok = (memcmp(sig, ext, 32) == 0);

    printf("[WILD #13 Watermarked AVX2 GEMV] 2.0 MiB -> %.2f MiB | max|dy|=%.2e | 256b Sig In-Flight=%s\n",
           cur / (1024.0 * 1024.0), max_dy, sig_ok ? "100% EXACT" : "FAIL");
    afree(W); afree(packed); free(off); afree(x);
    return (!sig_ok || max_dy > 1e-5) ? 1 : 0;
}

// ============================================================================
// #14 WILD: Deepfake Vocoder Phase-Artifact Microscope
// ============================================================================
static int run_wild14_deepfake_phase(void) {
    const int N = 16384;
    double w1 = 2.0 * M_PI * 700.0 / 16000.0, w2 = 2.0 * M_PI * 1220.0 / 16000.0;
    double c1 = 2.0 * cos(w1), c2 = 2.0 * cos(w2);
    double a1 = c1 + c2, a2 = -(2.0 + c1 * c2), a3 = c1 + c2, a4 = -1.0;

    float* voice = malloc(N * 4);
    for (int t = 0; t < N; t++) voice[t] = (float)(0.8 * sin(w1 * t) + 0.5 * cos(w2 * t));
    int splices = 0, det = 0, fp = 0;
    for (int k = 1; k <= 20; k++) {
        int sp = k * 512;
        for (int t = sp; t < N; t++) voice[t] = (float)(0.8 * sin(w1 * t + 0.005 * k) + 0.5 * cos(w2 * t));
        splices++;
    }
    for (int t = 4; t < N; t++) {
        double prd = a1 * voice[t - 1] + a2 * voice[t - 2] + a3 * voice[t - 3] + a4 * voice[t - 4];
        double err = fabs((double)voice[t] - prd);
        if (err > 1e-4) {
            int k = t / 512;
            if (k >= 1 && k <= 20 && (t % 512) == 0) det++;
            else if (!(k >= 1 && k <= 20 && (t % 512) <= 3)) fp++;
        }
    }
    printf("[WILD #14 Deepfake Phase Microscope] 20 Vocoder Frame Splices -> Detected=%d/%d (FP=%d)\n", det, splices, fp);
    free(voice);
    return (det != splices || fp != 0) ? 1 : 0;
}

// ============================================================================
// #15 WILD: CPU RIP Trace + ROP Guard
// ============================================================================
static int run_wild15_pc_trace_rop(void) {
    const int N = 262144;
    uint64_t* pcs = malloc((size_t)N * 8);
    uint64_t rip = 0x0000555555556100ULL;
    for (int i = 0; i < N; i++) {
        int step = ((i % 16) == 15) ? -48 : (3 + (i % 3));
        rip = (uint64_t)((int64_t)rip + step);
        pcs[i] = rip;
    }
    int rops[5] = {20000, 75000, 130000, 195000, 240000};
    for (int k = 0; k < 5; k++) pcs[rops[k]] = 0x00007FFF12340000ULL + k * 64;

    int32_t* res = malloc((size_t)N * 4);
    int rop_det = 0, fp = 0;
    for (int i = 0; i < N; i++) {
        int64_t d = (i == 0) ? 0 : (int64_t)(pcs[i] - pcs[i - 1]);
        if (llabs(d) > 1000000LL) {
            int is_r = 0; for (int k = 0; k < 5; k++) if (i == rops[k]) is_r = 1;
            if (is_r) rop_det++;
            else {
                int after_r = 0; for (int k = 0; k < 5; k++) if (i == rops[k] + 1) after_r = 1;
                if (!after_r) fp++;
            }
        }
        res[i] = (llabs(d) < 1000000LL) ? (int32_t)d : INT32_MIN;
    }
    uint64_t esc[32]; int n_esc = 0;
    for (int i = 0; i < N; i++) if (res[i] == INT32_MIN) esc[n_esc++] = pcs[i];

    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm) + (size_t)n_esc * 8 + 8;
    int32_t* dr = malloc((size_t)N * 4); decompress_4planes(cb, tm, N, dr);
    uint64_t* rec = malloc((size_t)N * 8);
    int ep = 0;
    for (int i = 0; i < N; i++) {
        if (i == 0) rec[0] = pcs[0];
        else if (dr[i] == INT32_MIN) rec[i] = esc[ep++];
        else rec[i] = (uint64_t)((int64_t)rec[i - 1] + (int64_t)dr[i]);
    }
    int ok = (memcmp(pcs, rec, (size_t)N * 8) == 0);
    printf("[WILD #15 CPU RIP Trace + ROP Guard] 2.00 MiB -> %.2f KiB (%.2f%% | x%.2f) | ROP Hijacks=%d/5 (FP=%d) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 8), (double)(N * 8) / csz, rop_det, fp, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(pcs); free(res); free(dr); free(rec);
    return (!ok || rop_det != 5 || fp != 0) ? 1 : 0;
}

int main(void) {
    printf("=== XENO ULTRA-WILD : BATCH 3 (WILD #11 -> #15) ===\n");
    int rc = 0;
    rc |= run_wild11_drone_quaternion();
    rc |= run_wild12_md_verlet();
    rc |= run_wild13_gemv_watermark();
    rc |= run_wild14_deepfake_phase();
    rc |= run_wild15_pc_trace_rop();
    printf("WILD BATCH 3 RC=%d\n", rc);
    return rc;
}
