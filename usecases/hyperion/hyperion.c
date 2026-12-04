// hyperion.c - Windows port of the XENO-HYPERION experiments.
//
// Modes:
//   hyperion synth [tiles]        synthetic RoPE tensor: tile codec ratio + bit-exact + Holder scan
//   hyperion virt  [gib]          transparent virtual pointer over the compressed synthetic tensor
//   hyperion weights <f.bf16> <rows> <cols> [gemv]
//                                 real BF16 weights: Top7-3Bit ratio + bit-exact + optional AVX2 GEMV
//                                 and the RoPE-1step tile codec ratio on the same real data
//
// Build (MinGW gcc):
//   gcc -O3 -mavx2 -mfma -mbmi2 -fopenmp hyperion.c -lm -o hyperion.exe
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>
#ifdef _WIN32
#include <windows.h>
#include <malloc.h>
static void* amalloc(size_t n, size_t a) { return _aligned_malloc(n, a); }
static void afree(void* p) { _aligned_free(p); }
// Lazy commit: pages cost RAM only once touched.
static void* arena_alloc(size_t n) { return VirtualAlloc(NULL, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); }
static void arena_free(void* p) { VirtualFree(p, 0, MEM_RELEASE); }
#else
#include <sys/mman.h>
static void* amalloc(size_t n, size_t a) { void* p; posix_memalign(&p, a, n); return p; }
static void afree(void* p) { free(p); }
static void* arena_alloc(size_t n) { return malloc(n); }
static void arena_free(void* p) { free(p); }
#endif

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

// IEEE-754 magnitude-preserving bijection Z/2^32 -> Z/2^32: the residual delta
// between two nearby floats is small even across a sign change.
static inline int32_t phi32(uint32_t u) {
    uint32_t m = u & 0x7FFFFFFFu;
    if ((u >> 31) == 0) return (int32_t)m;
    return (int32_t)(0u - m - 1u);
}
static inline uint32_t phi32_inv(int32_t v) {
    if (v >= 0) return (uint32_t)v;
    return 0x80000000u | (~(uint32_t)v);
}

// =========================================================================
// Tile codec: 1-step complex-rotation RoPE predictor + phi32 + 2-bit codes
// + zero-gap 5-way tANS + ZigZag varint exceptions.
// =========================================================================
#define TLOG 11
#define L_TANS (1 << TLOG)
#define DELTA_TANS ((L_TANS / 2) + (L_TANS / 8) + 3) // 1283, coprime to 2048
#define TILE_T 256
#define TILE_D 64
#define TILE_FLOATS (TILE_T * TILE_D)
#define TILE_BYTES  (TILE_FLOATS * 4ULL)
#define QBYTES_LEN  ((TILE_T - 1) * TILE_D / 4)

static double g_cos_t[TILE_D / 2], g_sin_t[TILE_D / 2];
static double g_cos_ph[TILE_D / 2], g_sin_ph[TILE_D / 2];
// Interleaved cos/sin for the AVX2 complex multiply: prd = v*vc + perm(v)*vs.
static double __attribute__((aligned(32))) g_vc[TILE_D], g_vs[TILE_D];

static void init_rope_tables(void) {
    for (int k = 0; k < TILE_D / 2; k++) {
        double theta = pow(10000.0, -2.0 * (double)k / (double)TILE_D);
        g_cos_t[k] = cos(theta); g_sin_t[k] = sin(theta);
        g_cos_ph[k] = cos(0.3 * k); g_sin_ph[k] = sin(0.3 * k);
        g_vc[2 * k] = g_cos_t[k]; g_vc[2 * k + 1] = g_cos_t[k];
        g_vs[2 * k] = -g_sin_t[k]; g_vs[2 * k + 1] = g_sin_t[k];
    }
}

// One RoPE step for a whole row. Encoder and decoder must use the SAME version:
// build both with -DHYPERION_AVX2 or both without.
static inline void predict_row(const float* prev, float* prd) {
#ifdef HYPERION_AVX2
    for (int i = 0; i < TILE_D; i += 4) {
        __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(prev + i));
        __m256d vs = _mm256_permute_pd(v, 0x5);
        __m256d nxt = _mm256_fmadd_pd(vs, _mm256_load_pd(g_vs + i), _mm256_mul_pd(v, _mm256_load_pd(g_vc + i)));
        _mm_storeu_ps(prd + i, _mm256_cvtpd_ps(nxt));
    }
#else
    for (int k = 0; k < TILE_D / 2; k++) {
        double x0 = prev[2 * k], y0 = prev[2 * k + 1];
        prd[2 * k] = (float)(g_cos_t[k] * x0 - g_sin_t[k] * y0);
        prd[2 * k + 1] = (float)(g_sin_t[k] * x0 + g_cos_t[k] * y0);
    }
#endif
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static int is_needle_tile(uint64_t tid, int* out_tok) {
    uint64_t h = splitmix64(tid ^ 0xA5A55A5A12345678ULL);
    if ((h % 1966ULL) == 777ULL) {
        if (out_tok) *out_tok = (int)((h >> 16) % (TILE_T - 2)) + 2;
        return 1;
    }
    return 0;
}

// Smooth RoPE tensor: each tile is a rotation orbit in double precision, so the
// float32 values carry real rounding noise (not a self-consistent recurrence).
static void generate_tile(uint64_t tid, float* out) {
    uint64_t h = splitmix64(tid + 1);
    float amp = 0.5f + 0.5f * (float)((h & 0xFF) / 255.0);
    double ph0 = (double)((h >> 8) & 0xFFFF) * (6.283185307179586 / 65536.0);
    double c0 = amp * cos(ph0), s0 = amp * sin(ph0);
    double xd[TILE_D / 2], yd[TILE_D / 2];
    for (int k = 0; k < TILE_D / 2; k++) {
        xd[k] = c0 * g_cos_ph[k] - s0 * g_sin_ph[k];
        yd[k] = s0 * g_cos_ph[k] + c0 * g_sin_ph[k];
        out[2 * k] = (float)xd[k];
        out[2 * k + 1] = (float)yd[k];
    }
    for (int t = 1; t < TILE_T; t++) {
        float* cur = out + t * TILE_D;
        for (int k = 0; k < TILE_D / 2; k++) {
            double nx = g_cos_t[k] * xd[k] - g_sin_t[k] * yd[k];
            double ny = g_sin_t[k] * xd[k] + g_cos_t[k] * yd[k];
            xd[k] = nx; yd[k] = ny;
            cur[2 * k] = (float)nx; cur[2 * k + 1] = (float)ny;
        }
    }
    int ntok;
    if (is_needle_tile(tid, &ntok)) {
        float* nt = out + ntok * TILE_D;
        for (int d = 0; d < TILE_D; d++) nt[d] = 12.5f + 0.1f * (float)d;
    }
}

typedef struct {
    uint32_t dec_table[L_TANS];
    uint16_t enc_sym_start[256], enc_freq[256], next_state[L_TANS], sym_table[L_TANS];
    uint8_t  enc_k[256];
} TansModel;
static TansModel g_tans;

static void build_tans_model(const uint64_t raw_counts[256]) {
    uint64_t sum = 0;
    for (int s = 0; s < 256; s++) sum += raw_counts[s];
    uint16_t norm[256] = {0};
    int assigned = 0, max_s = 0;
    for (int s = 0; s < 256; s++) {
        uint64_t f = (raw_counts[s] * (uint64_t)L_TANS) / sum;
        if (f == 0) f = 1;
        norm[s] = (uint16_t)f; assigned += (int)f;
        if (norm[s] > norm[max_s]) max_s = s;
    }
    while (assigned > L_TANS) {
        int best = -1;
        for (int s = 0; s < 256; s++) if (norm[s] > 1 && (best < 0 || norm[s] > norm[best])) best = s;
        norm[best]--; assigned--;
    }
    while (assigned < L_TANS) { norm[max_s]++; assigned++; }
    uint32_t pos = 0;
    for (int s = 0; s < 256; s++) {
        g_tans.enc_freq[s] = norm[s];
        for (int k = 0; k < norm[s]; k++) { g_tans.sym_table[pos] = (uint16_t)s; pos = (pos + DELTA_TANS) & (L_TANS - 1); }
    }
    uint16_t cumul[256], sub_cur[256], off = 0;
    for (int s = 0; s < 256; s++) {
        cumul[s] = off; sub_cur[s] = norm[s]; off += norm[s];
        int fl = 31 - __builtin_clz((uint32_t)norm[s]);
        g_tans.enc_k[s] = (uint8_t)(TLOG - fl);
        g_tans.enc_sym_start[s] = cumul[s];
    }
    for (int i = 0; i < L_TANS; i++) {
        uint8_t s = (uint8_t)g_tans.sym_table[i];
        uint16_t sub = sub_cur[s]++;
        uint32_t nb = TLOG - (31 - __builtin_clz((uint32_t)sub));
        uint32_t new_idx = ((uint32_t)sub << nb) - L_TANS;
        g_tans.dec_table[i] = (new_idx << 20) | (nb << 16) | (uint32_t)s;
        g_tans.next_state[cumul[s] + (sub - norm[s])] = (uint16_t)(L_TANS + i);
    }
}

static size_t tans5_encode(const uint8_t* src, size_t len, uint8_t* dst, size_t dst_cap) {
    uint16_t st[5] = {L_TANS, L_TANS, L_TANS, L_TANS, L_TANS};
    uint8_t* tmp = dst + dst_cap;
    uint64_t bbuf = 0; int bcnt = 0;
    for (ssize_t i = (ssize_t)len - 1; i >= 0; i--) {
        int lane = (int)(i % 5);
        uint8_t s = src[i];
        uint16_t x = st[lane], Fs = g_tans.enc_freq[s];
        int nb = g_tans.enc_k[s];
        uint16_t sub = x >> nb;
        if (sub < Fs) { nb--; sub = x >> nb; }
        uint32_t bits = (uint32_t)(x & ((1U << nb) - 1U));
        bbuf = (bbuf << nb) | bits; bcnt += nb;
        while (bcnt >= 8) { bcnt -= 8; *(--tmp) = (uint8_t)((bbuf >> bcnt) & 0xFFU); bbuf &= (1ULL << bcnt) - 1ULL; }
        st[lane] = g_tans.next_state[g_tans.enc_sym_start[s] + (sub - Fs)];
    }
    uint8_t k_rem = (uint8_t)bcnt;
    if (k_rem > 0) *(--tmp) = (uint8_t)((bbuf << (8 - k_rem)) & 0xFFU);
    size_t stream_len = (size_t)((dst + dst_cap) - tmp);
    for (int w = 0; w < 5; w++) { uint16_t idx = (uint16_t)(st[w] - L_TANS); memcpy(dst + 2 * w, &idx, 2); }
    dst[10] = k_rem;
    memmove(dst + 11, tmp, stream_len);
    return 11 + stream_len;
}

static void tans5_decode(const uint8_t* src, size_t out_len, uint8_t* dst) {
    uint32_t st[5];
    for (int w = 0; w < 5; w++) { uint16_t idx; memcpy(&idx, src + 2 * w, 2); st[w] = idx; }
    uint32_t k_rem = src[10];
    const uint8_t* stream = src + 11;
    uint32_t bpos = (8U - k_rem) & 7U;
    size_t byte_pos = 0, i = 0;
    for (; i + 5 <= out_len; i += 5) {
        uint64_t win; memcpy(&win, stream + byte_pos, 8);
        for (int w = 0; w < 5; w++) {
            uint32_t e = g_tans.dec_table[st[w]];
            dst[i + w] = (uint8_t)(e & 0xFFU);
            uint32_t nb = (e >> 16) & 0xFU;
            st[w] = (e >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb);
            bpos += nb;
        }
        byte_pos += bpos >> 3; bpos &= 7U;
    }
    for (; i < out_len; i++) {
        int w = (int)(i % 5);
        uint64_t win; memcpy(&win, stream + byte_pos, 8);
        uint32_t e = g_tans.dec_table[st[w]];
        dst[i] = (uint8_t)(e & 0xFFU);
        uint32_t nb = (e >> 16) & 0xFU;
        st[w] = (e >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb);
        bpos += nb; byte_pos += bpos >> 3; bpos &= 7U;
    }
}

static inline size_t encode_svarint(int32_t v, uint8_t* dst) {
    uint32_t z = ((uint32_t)v << 1) ^ (uint32_t)(v >> 31);
    size_t n = 0;
    while (z >= 0x80U) { dst[n++] = (uint8_t)((z & 0x7FU) | 0x80U); z >>= 7; }
    dst[n++] = (uint8_t)z;
    return n;
}
static inline int32_t decode_svarint(const uint8_t** p) {
    const uint8_t* s = *p; uint32_t z = 0; int sh = 0;
    while (1) { uint8_t b = *s++; z |= (uint32_t)(b & 0x7FU) << sh; if (!(b & 0x80U)) break; sh += 7; }
    *p = s;
    return (int32_t)((z >> 1) ^ (0U - (z & 1U)));
}

static size_t compress_tile(const float* tile, uint8_t* out_buf, size_t out_cap, uint8_t e_max_out[TILE_D]) {
    uint8_t emax_u[TILE_D] = {0};
    for (int t = 0; t < TILE_T; t++) {
        const uint32_t* row = (const uint32_t*)(tile + t * TILE_D);
        for (int d = 0; d < TILE_D; d++) { uint8_t ex = (uint8_t)((row[d] >> 23) & 0xFFU); if (ex > emax_u[d]) emax_u[d] = ex; }
    }
    memcpy(e_max_out, emax_u, TILE_D);
    memcpy(out_buf, tile, TILE_D * sizeof(float));

    uint8_t qbytes[QBYTES_LEN];
    uint8_t exc_stream[(TILE_T - 1) * TILE_D * 5];
    size_t exc_bytes = 0;
    uint32_t s_idx = 0; uint8_t cur_byte = 0; int shift = 0;

    float prd[TILE_D];
    for (int t = 1; t < TILE_T; t++) {
        const float* cur = tile + t * TILE_D;
        predict_row(tile + (t - 1) * TILE_D, prd);
        for (int d = 0; d < TILE_D; d++) {
            int32_t diff = (int32_t)((uint32_t)phi32(f2u(cur[d])) - (uint32_t)phi32(f2u(prd[d])));
            uint8_t code;
            if (diff == 0) code = 0; else if (diff == -1) code = 1; else if (diff == 1) code = 2;
            else { code = 3; exc_bytes += encode_svarint(diff, exc_stream + exc_bytes); }
            cur_byte |= (uint8_t)(code << shift); shift += 2;
            if (shift == 8) { qbytes[s_idx >> 2] = cur_byte; cur_byte = 0; shift = 0; }
            s_idx++;
        }
    }
    uint8_t* p = out_buf + 256;
    uint32_t eb32 = (uint32_t)exc_bytes;
    memcpy(p, &eb32, 4);
    memcpy(p + 8, exc_stream, exc_bytes);
    uint8_t* tans_dst = p + 8 + exc_bytes;
    size_t tans_len = tans5_encode(qbytes, QBYTES_LEN, tans_dst, out_cap - (size_t)(tans_dst - out_buf) - 16);
    uint32_t tl32 = (uint32_t)tans_len;
    memcpy(p + 4, &tl32, 4);
    memset(tans_dst + tans_len, 0, 16);
    return (size_t)((tans_dst + tans_len + 16) - out_buf);
}

static void decompress_tile(const uint8_t* in_buf, float* out_tile) {
    memcpy(out_tile, in_buf, TILE_D * sizeof(float));
    const uint8_t* p = in_buf + 256;
    uint32_t exc_bytes, tans_len;
    memcpy(&exc_bytes, p, 4); memcpy(&tans_len, p + 4, 4);
    const uint8_t* exc_ptr = p + 8;
    const uint8_t* tans_src = p + 8 + exc_bytes;
    uint8_t qbytes[QBYTES_LEN];
    tans5_decode(tans_src, QBYTES_LEN, qbytes);
    uint32_t s_idx = 0;
    float prd[TILE_D];
    for (int t = 1; t < TILE_T; t++) {
        float* cur = out_tile + t * TILE_D;
        predict_row(out_tile + (t - 1) * TILE_D, prd);
        for (int d = 0; d < TILE_D; d++) {
            uint8_t code = (qbytes[s_idx >> 2] >> ((s_idx & 3U) * 2U)) & 3U;
            int32_t diff = (code == 0) ? 0 : ((code == 1) ? -1 : ((code == 2) ? 1 : decode_svarint(&exc_ptr)));
            uint32_t u_real = phi32_inv((int32_t)((uint32_t)phi32(f2u(prd[d])) + (uint32_t)diff));
            memcpy(&cur[d], &u_real, 4);
            s_idx++;
        }
    }
}

// =========================================================================
// Top7-3Bit: dense BF16 tile -> 7 hot exponents (3 bits each) + sign/mantissa
// bytes + CSR exceptions. Decodes inside AVX2 registers for GEMV.
// =========================================================================
#define TILE_W 4096          // max tile width (arrays are sized for it)
#define ROPE_SLOT 131072  // RoPE tile on real weights: exceptions are the majority
static int g_tile_w = TILE_W; // actual tile width used (a row can be narrower than 4096)

static size_t encode_top7_3bit(const uint16_t* w, uint8_t* dst) {
    const int tw = g_tile_w;
    uint16_t cnt[256] = {0};
    for (int i = 0; i < tw; i++) cnt[(w[i] >> 7) & 0xFF]++;
    uint8_t top7[8] = {0}, rev_map[256];
    memset(rev_map, 7, 256);
    for (int k = 0; k < 7; k++) {
        int best = -1;
        for (int e = 0; e < 256; e++) if (rev_map[e] == 7 && (best < 0 || cnt[e] > cnt[best])) best = e;
        top7[k] = (uint8_t)best; rev_map[best] = (uint8_t)k;
    }
    uint8_t* sm = dst + 12;
    uint8_t* p3 = sm + tw;
    memset(p3, 0, (tw / 8) * 3 + 8);
    uint16_t exc_idx[TILE_W]; uint8_t exc_exp[TILE_W]; uint16_t n_exc = 0;
    for (int i = 0; i < tw; i += 8) {
        uint32_t pack24 = 0;
        for (int j = 0; j < 8; j++) {
            uint16_t u = w[i + j];
            uint8_t exp = (uint8_t)((u >> 7) & 0xFFU);
            sm[i + j] = (uint8_t)(((u >> 15) << 7) | (u & 0x7FU));
            uint8_t code = rev_map[exp];
            if (code == 7) { exc_idx[n_exc] = (uint16_t)(i + j); exc_exp[n_exc] = exp; n_exc++; }
            pack24 |= ((uint32_t)code) << (3 * j);
        }
        int boff = (i / 8) * 3;
        p3[boff] = (uint8_t)(pack24 & 0xFFU); p3[boff + 1] = (uint8_t)((pack24 >> 8) & 0xFFU); p3[boff + 2] = (uint8_t)((pack24 >> 16) & 0xFFU);
    }
    memcpy(dst, top7, 8);
    memcpy(dst + 8, &n_exc, 2);
    uint16_t pad = 0; memcpy(dst + 10, &pad, 2);
    uint8_t* ep = p3 + (tw / 8) * 3 + 8;
    if (n_exc) { memcpy(ep, exc_idx, n_exc * sizeof(uint16_t)); memcpy(ep + n_exc * sizeof(uint16_t), exc_exp, n_exc); }
    size_t raw_sz = (size_t)((ep + n_exc * 3) - dst);
    return (raw_sz + 31ULL) & ~31ULL;
}

// Decode a whole tile back to BF16 (for the bit-exact audit).
static void decode_top7_3bit(const uint8_t* src, uint16_t* w) {
    const int tw = g_tile_w;
    uint16_t n_exc; memcpy(&n_exc, src + 8, 2);
    const uint8_t* sm = src + 12;
    const uint8_t* p3 = sm + tw;
    for (int i = 0; i < tw; i++) {
        int boff = (i / 8) * 3;
        uint32_t pack24 = (uint32_t)p3[boff] | ((uint32_t)p3[boff + 1] << 8) | ((uint32_t)p3[boff + 2] << 16);
        uint8_t code = (uint8_t)((pack24 >> (3 * (i % 8))) & 7U);
        uint8_t exp = src[code];
        uint8_t s_m = sm[i];
        w[i] = (uint16_t)(((s_m >> 7) << 15) | ((uint16_t)exp << 7) | (s_m & 0x7FU));
    }
    const uint16_t* exc_idx = (const uint16_t*)(p3 + (tw / 8) * 3 + 8);
    const uint8_t* exc_exp = (const uint8_t*)(exc_idx + n_exc);
    for (uint16_t e = 0; e < n_exc; e++) {
        uint16_t idx = exc_idx[e];
        uint8_t s_m = sm[idx];
        w[idx] = (uint16_t)(((s_m >> 7) << 15) | ((uint16_t)exc_exp[e] << 7) | (s_m & 0x7FU));
    }
}

static float gemv_tile_top7_avx2(const uint8_t* src, const float* x) {
    const int tw = g_tile_w;
    const uint8_t* top7 = src;
    uint16_t n_exc; memcpy(&n_exc, src + 8, 2);
    const uint8_t* sm = src + 12;
    const uint8_t* p3 = sm + tw;
    __m128i lut = _mm_setzero_si128();
    memcpy(&lut, top7, 8);
    const __m128i shuf_24 = _mm_setr_epi8(0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 2, -1, 2, -1);
    const __m128i mul_24  = _mm_setr_epi16(1 << 7, 1 << 4, 1 << 1, 1 << 6, 1 << 3, 1 << 0, 1 << 5, 1 << 2);
    const __m128i mask7   = _mm_set1_epi16(7);
    const __m128i seven   = _mm_set1_epi16(7);
    const __m256i mask_s  = _mm256_set1_epi32(0x80);
    const __m256i mask_m  = _mm256_set1_epi32(0x7F);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < tw; i += 8) {
        uint32_t raw32; memcpy(&raw32, p3 + (i / 8) * 3, 4);
        __m128i v = _mm_cvtsi32_si128((int)raw32);
        v = _mm_shuffle_epi8(v, shuf_24);
        v = _mm_mullo_epi16(v, mul_24);
        v = _mm_srli_epi16(v, 7);
        __m128i codes = _mm_and_si128(v, mask7);
        __m128i codes8 = _mm_packus_epi16(codes, codes);
        __m128i exps8  = _mm_shuffle_epi8(lut, codes8);
        __m256i is_exc32 = _mm256_cvtepi16_epi32(_mm_cmpeq_epi16(codes, seven));
        uint64_t sm64; memcpy(&sm64, sm + i, 8);
        __m256i sm32  = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)sm64));
        __m256i exp32 = _mm256_cvtepu8_epi32(exps8);
        __m256i w_int = _mm256_or_si256(
            _mm256_slli_epi32(_mm256_and_si256(sm32, mask_s), 24),
            _mm256_or_si256(_mm256_slli_epi32(exp32, 23),
                            _mm256_slli_epi32(_mm256_and_si256(sm32, mask_m), 16)));
        w_int = _mm256_andnot_si256(is_exc32, w_int);
        acc = _mm256_fmadd_ps(_mm256_castsi256_ps(w_int), _mm256_loadu_ps(x + i), acc);
    }
    __m128 hi = _mm256_extractf128_ps(acc, 1), lo = _mm256_castps256_ps128(acc);
    __m128 sum4 = _mm_add_ps(lo, hi);
    sum4 = _mm_hadd_ps(sum4, sum4);
    sum4 = _mm_hadd_ps(sum4, sum4);
    float total = _mm_cvtss_f32(sum4);
    if (n_exc > 0) {
        const uint16_t* exc_idx = (const uint16_t*)(p3 + (tw / 8) * 3 + 8);
        const uint8_t* exc_exp = (const uint8_t*)(exc_idx + n_exc);
        for (uint16_t e = 0; e < n_exc; e++) {
            uint16_t idx = exc_idx[e];
            uint8_t s_m = sm[idx];
            uint32_t w32 = ((uint32_t)(s_m & 0x80U) << 24) | ((uint32_t)exc_exp[e] << 23) | ((uint32_t)(s_m & 0x7FU) << 16);
            total += u2f(w32) * x[idx];
        }
    }
    return total;
}

// =========================================================================
// Transparent virtual pointer over the compressed arena (Windows VEH).
// =========================================================================
typedef struct { uint64_t offset; uint32_t len; } TileMeta;
static uint8_t* g_arena = NULL;
static TileMeta* g_meta = NULL;
static uint8_t* g_emax = NULL;
static uint8_t* g_virt_base = NULL;
static uint64_t g_num_tiles = 0;
#define LRU_CAP 256
static uint64_t g_lru_ring[LRU_CAP];
static int g_lru_head = 0, g_lru_count = 0;
static volatile uint64_t g_fault_count = 0;

#ifdef _WIN32
static void serve_tile(uint64_t tid) {
    uint8_t* page = g_virt_base + tid * TILE_BYTES;
    if (g_lru_count == LRU_CAP) {
        uint64_t old = g_lru_ring[g_lru_head];
        VirtualFree(g_virt_base + old * TILE_BYTES, TILE_BYTES, MEM_DECOMMIT);
    } else g_lru_count++;
    g_lru_ring[g_lru_head] = tid;
    g_lru_head = (g_lru_head + 1) % LRU_CAP;
    if (!VirtualAlloc(page, TILE_BYTES, MEM_COMMIT, PAGE_READWRITE)) ExitProcess(139);
    decompress_tile(g_arena + g_meta[tid].offset, (float*)page);
    DWORD oldp;
    VirtualProtect(page, TILE_BYTES, PAGE_READONLY, &oldp);
    g_fault_count++;
}
static LONG WINAPI veh_handler(EXCEPTION_POINTERS* ep) {
    if (ep->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    uintptr_t addr = (uintptr_t)ep->ExceptionRecord->ExceptionInformation[1];
    if (!g_virt_base || addr < (uintptr_t)g_virt_base || addr >= (uintptr_t)g_virt_base + g_num_tiles * TILE_BYTES)
        return EXCEPTION_CONTINUE_SEARCH;
    serve_tile((uint64_t)(addr - (uintptr_t)g_virt_base) / TILE_BYTES);
    return EXCEPTION_CONTINUE_EXECUTION;
}
#else
#include <signal.h>
static void segv_handler(int sig, siginfo_t* si, void* uctx) {
    (void)sig; (void)uctx;
    uintptr_t addr = (uintptr_t)si->si_addr;
    if (addr < (uintptr_t)g_virt_base || addr >= (uintptr_t)g_virt_base + g_num_tiles * TILE_BYTES) _exit(139);
    uint64_t tid = (addr - (uintptr_t)g_virt_base) / TILE_BYTES;
    uint8_t* page = g_virt_base + tid * TILE_BYTES;
    if (g_lru_count == LRU_CAP) {
        uint8_t* op = g_virt_base + g_lru_ring[g_lru_head] * TILE_BYTES;
        madvise(op, TILE_BYTES, MADV_DONTNEED);
        mprotect(op, TILE_BYTES, PROT_NONE);
    } else g_lru_count++;
    g_lru_ring[g_lru_head] = tid; g_lru_head = (g_lru_head + 1) % LRU_CAP;
    mprotect(page, TILE_BYTES, PROT_READ | PROT_WRITE);
    decompress_tile(g_arena + g_meta[tid].offset, (float*)page);
    mprotect(page, TILE_BYTES, PROT_READ);
    g_fault_count++;
}
#endif

// =========================================================================
static void train_tans(void) {
    uint64_t counts[256] = {0};
    float* tmp = amalloc(TILE_BYTES, 32);
    for (uint64_t tid = 0; tid < 64; tid++) {
        generate_tile(tid, tmp);
        uint8_t cb = 0; int sh = 0;
        for (int t = 1; t < TILE_T; t++) {
            const float* prev = tmp + (t - 1) * TILE_D;
            const float* cur = tmp + t * TILE_D;
            for (int k = 0; k < TILE_D / 2; k++) {
                double x0 = prev[2 * k], y0 = prev[2 * k + 1];
                float prds[2] = { (float)(g_cos_t[k] * x0 - g_sin_t[k] * y0), (float)(g_sin_t[k] * x0 + g_cos_t[k] * y0) };
                for (int c = 0; c < 2; c++) {
                    int32_t d = (int32_t)((uint32_t)phi32(f2u(cur[2 * k + c])) - (uint32_t)phi32(f2u(prds[c])));
                    uint8_t code = (d == 0) ? 0 : (d == -1 ? 1 : (d == 1 ? 2 : 3));
                    cb |= (uint8_t)(code << sh); sh += 2;
                    if (sh == 8) { counts[cb]++; cb = 0; sh = 0; }
                }
            }
        }
    }
    afree(tmp);
    build_tans_model(counts);
}

// Compress `n` synthetic tiles into the arena; returns compressed bytes.
static uint64_t compress_synth(uint64_t n, double* out_sec) {
    size_t arena_cap = (size_t)(n * TILE_BYTES / 10 + (64 << 20)); // generous: ratio is ~4.6%
    g_arena = arena_alloc(arena_cap);
    g_meta  = malloc(n * sizeof(TileMeta));
    g_emax  = malloc(n * TILE_D);
    double t0 = now_s();
    uint64_t off = 0;
    const uint64_t BATCH = 1024;
    float* raw[64]; uint8_t* cmp[64];
    int nt = omp_get_max_threads(); if (nt > 64) nt = 64;
    for (int th = 0; th < nt; th++) { raw[th] = amalloc(TILE_BYTES, 32); cmp[th] = amalloc(16384, 32); }
    uint8_t* batch = amalloc(BATCH * 16384ULL, 32);
    uint32_t len[BATCH];
    for (uint64_t b = 0; b < n; b += BATCH) {
        uint64_t cnt = (b + BATCH <= n) ? BATCH : (n - b);
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (uint64_t i = 0; i < cnt; i++) {
            int th = omp_get_thread_num();
            generate_tile(b + i, raw[th]);
            len[i] = (uint32_t)compress_tile(raw[th], batch + i * 16384, 16384, g_emax + (b + i) * TILE_D);
        }
        for (uint64_t i = 0; i < cnt; i++) {
            memcpy(g_arena + off, batch + i * 16384, len[i]);
            g_meta[b + i].offset = off; g_meta[b + i].len = len[i];
            off += len[i];
        }
    }
    for (int th = 0; th < nt; th++) { afree(raw[th]); afree(cmp[th]); }
    afree(batch);
    *out_sec = now_s() - t0;
    return off;
}

static int check_roundtrip(uint64_t n) {
    float* ref = amalloc(TILE_BYTES, 32), *dec = amalloc(TILE_BYTES, 32);
    int bad = 0;
    for (uint64_t i = 0; i < n && i < 1000; i++) {
        uint64_t tid = splitmix64(i + 999) % n;
        generate_tile(tid, ref);
        decompress_tile(g_arena + g_meta[tid].offset, dec);
        if (memcmp(ref, dec, TILE_BYTES) != 0) bad++;
    }
    afree(ref); afree(dec);
    return bad;
}

static int mode_synth(uint64_t n) {
    init_rope_tables();
    train_tans();
    double sec;
    uint64_t off = compress_synth(n, &sec);
    double gib = (double)n * TILE_BYTES / (1024.0 * 1024 * 1024);
    printf("[1] %.2f GiB synthetic RoPE -> %.2f MiB (%.2f%% | x%.2f) in %.2f s (%.2f GiB/s)\n",
           gib, off / 1048576.0, 100.0 * off / (n * TILE_BYTES), (double)(n * TILE_BYTES) / off, sec, gib / sec);

    double td0 = now_s();
    int bad = check_roundtrip(n);
    double td1 = now_s();
    printf("[2] bit-exact roundtrip (1000 random tiles): mismatches=%d | decode %.2f GiB/s\n",
           bad, (1000.0 * TILE_BYTES / (1024.0 * 1024 * 1024)) / (td1 - td0));

    // Holder attention scan: prune tiles whose envelope cannot beat the threshold.
    float Q[TILE_D]; for (int d = 0; d < TILE_D; d++) Q[d] = 0.05f;
    float pow2_exp[256]; for (int e = 0; e < 256; e++) pow2_exp[e] = (e == 0) ? 0.0f : ldexpf(1.0f, e - 127 + 1);
    double th0 = now_s();
    uint64_t survived = 0, hits = 0;
    #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(dynamic, 1024)
    for (uint64_t tid = 0; tid < n; tid++) {
        const uint8_t* em = g_emax + tid * TILE_D;
        float ub = 0.0f;
        for (int d = 0; d < TILE_D; d++) ub += Q[d] * pow2_exp[em[d]];
        if (ub >= 10.0f) {
            float local[TILE_FLOATS];
            decompress_tile(g_arena + g_meta[tid].offset, local);
            int hit = 0;
            for (int t = 0; t < TILE_T; t++) {
                double dot = 0.0; const float* row = local + t * TILE_D;
                for (int d = 0; d < TILE_D; d++) dot += (double)Q[d] * row[d];
                if (dot >= 10.0) hit = 1;
            }
            #pragma omp critical
            { survived++; if (hit) hits++; }
        }
    }
    double th1 = now_s();
    uint64_t actual = 0;
    for (uint64_t tid = 0; tid < n; tid++) if (is_needle_tile(tid, NULL)) actual++;
    printf("[3] Holder scan over %.2f GiB in %.2f ms: pruned %.4f%% | needles %llu/%llu | %.1f GB/s\n",
           gib, (th1 - th0) * 1e3, 100.0 * (1.0 - (double)survived / n),
           (unsigned long long)hits, (unsigned long long)actual,
           (gib * 1.073741824) / (th1 - th0));
    return (bad || hits != actual) ? 1 : 0;
}

static int mode_virt(uint64_t n) {
    init_rope_tables();
    train_tans();
    double sec;
    uint64_t off = compress_synth(n, &sec);
    printf("[1] %.2f GiB compressed to %.2f MiB (%.2f%%) in %.2f s\n",
           (double)n * TILE_BYTES / (1024.0 * 1024 * 1024), off / 1048576.0,
           100.0 * off / (n * TILE_BYTES), sec);

    g_num_tiles = n;
#ifdef _WIN32
    AddVectoredExceptionHandler(1, veh_handler);
    g_virt_base = VirtualAlloc(NULL, n * TILE_BYTES, MEM_RESERVE, PAGE_NOACCESS);
#else
    struct sigaction sa = {0}; sa.sa_sigaction = segv_handler; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL);
    g_virt_base = mmap(NULL, n * TILE_BYTES, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
#endif
    if (!g_virt_base) { fprintf(stderr, "virtual reserve failed\n"); return 1; }

    volatile float* kv = (volatile float*)g_virt_base;
    float* ref = amalloc(TILE_BYTES, 32);
    int err = 0;
    double ts0 = now_s();
    for (int q = 0; q < 2000; q++) {
        uint64_t tid = splitmix64((uint64_t)q * 31337ULL) % n;
        uint64_t tok = splitmix64((uint64_t)q + 77) % TILE_T;
        uint64_t dim = splitmix64((uint64_t)q + 11) % TILE_D;
        float got = kv[tid * TILE_FLOATS + tok * TILE_D + dim];
        generate_tile(tid, ref);
        if (memcmp(&got, &ref[tok * TILE_D + dim], 4) != 0) err++;
    }
    double ts1 = now_s();
    printf("[2] 2000 random derefs over %.2f GiB: faults=%llu err=%d avg=%.1f us (LRU window %d MiB)\n",
           (double)n * TILE_BYTES / (1024.0 * 1024 * 1024), (unsigned long long)g_fault_count, err,
           ((ts1 - ts0) * 1e6) / (double)g_fault_count, (LRU_CAP * TILE_BYTES) >> 20);
    printf("[3] peak RSS %.1f MiB for %.0f MiB logical (x%.1f)\n",
           (double)off / 1048576.0, (double)n * TILE_BYTES / 1048576.0, (double)n * TILE_BYTES / (double)off);
    afree(ref);
    return err;
}

static int mode_weights(const char* path, uint64_t rows, uint64_t cols, int do_gemv) {
    uint64_t n = rows * cols;
    // Tile = one row when the row fits, else a 4096-wide slice of the flattened matrix.
    if (cols <= TILE_W && cols % 8 == 0) g_tile_w = (int)cols;
    else if (n % TILE_W == 0) g_tile_w = TILE_W;
    else { fprintf(stderr, "cols must be a multiple of 8 (<= %d) or rows*cols a multiple of %d\n", TILE_W, TILE_W); return 2; }
    const int tw = g_tile_w;
    uint16_t* w = malloc(n * sizeof(uint16_t));
    FILE* f = fopen(path, "rb");
    if (!f || fread(w, sizeof(uint16_t), n, f) != n) { fprintf(stderr, "read %s failed\n", path); return 2; }
    fclose(f);

    // Top7-3Bit compression into a packed arena, with a bit-exact audit.
    uint64_t ntiles = n / tw;
    size_t slot = ((size_t)(12 + tw + (tw / 8) * 3 + 8 + tw * 3 + 32) + 63) & ~(size_t)63;
    uint8_t* enc = arena_alloc(ntiles * slot);
    if (!enc) { fprintf(stderr, "arena alloc failed\n"); return 2; }
    uint64_t* off = malloc(ntiles * sizeof(uint64_t));
    uint64_t* tsz = malloc(ntiles * sizeof(uint64_t));
    const uint64_t BATCH = 4096;
    uint8_t* slab = amalloc(BATCH * slot, 32);
    double t0 = now_s();
    uint64_t arena_sz = 0;
    for (uint64_t b = 0; b < ntiles; b += BATCH) {
        uint64_t cnt = (b + BATCH <= ntiles) ? BATCH : (ntiles - b);
        #pragma omp parallel for schedule(static)
        for (uint64_t i = 0; i < cnt; i++) tsz[i] = encode_top7_3bit(w + (b + i) * tw, slab + i * slot);
        for (uint64_t i = 0; i < cnt; i++) {
            memcpy(enc + arena_sz, slab + i * slot, tsz[i]);
            off[b + i] = arena_sz; arena_sz += tsz[i];
        }
    }
    double t1 = now_s();
    afree(slab);
    uint64_t total = arena_sz;
    uint16_t* dec = malloc(TILE_W * sizeof(uint16_t));
    int bad = 0;
    for (uint64_t t = 0; t < ntiles; t++) {
        decode_top7_3bit(enc + off[t], dec);
        if (memcmp(dec, w + t * tw, tw * 2)) bad++;
    }
    printf("[Top7-3Bit] %llu x %llu BF16 = %.2f MiB -> %.2f MiB (%.2f%% | x%.2f) in %.2f s | bit-exact: %s\n",
           (unsigned long long)rows, (unsigned long long)cols, n * 2.0 / 1048576, total / 1048576.0,
           100.0 * total / (n * 2), (double)(n * 2) / total, t1 - t0, bad ? "FAIL" : "OK");

    // The RoPE-1step tile codec on the same real weights (honest comparison).
    train_tans();
    uint64_t nrt = n / TILE_FLOATS;
    if (nrt > 0) {
        float* tf = amalloc(TILE_BYTES, 32);
        uint8_t* cb = amalloc(ROPE_SLOT, 32);
        uint8_t* emax = malloc(TILE_D);
        uint64_t rt_total = 0;
        double r0 = now_s();
        for (uint64_t t = 0; t < nrt; t++) {
            // BF16 -> F32 exactly (shift), tile by tile
            for (int i = 0; i < TILE_FLOATS; i++) tf[i] = u2f((uint32_t)w[t * TILE_FLOATS + i] << 16);
            rt_total += compress_tile(tf, cb, ROPE_SLOT, emax);
        }
        double r1 = now_s();
        printf("[RoPE-1step tile] same data -> %.2f MiB (%.2f%% | x%.2f) in %.2f s\n",
               rt_total / 1048576.0, 100.0 * rt_total / (n * 2), (double)(n * 2) / rt_total, r1 - r0);
        afree(tf); afree(cb); free(emax);
    }

    int rc = bad;
    if (do_gemv) {
        float* x = amalloc(cols * sizeof(float), 32);
        for (uint64_t c = 0; c < cols; c++) x[c] = 0.01f * sinf((float)c * 0.13f);
        double best = 1e9;
        float* y = malloc(rows * sizeof(float));
        for (int rep = 0; rep < 3; rep++) {
            double g0 = now_s();
            #pragma omp parallel for schedule(dynamic, 8)
            for (uint64_t r = 0; r < rows; r++) {
                float sum = 0.0f;
                for (uint64_t c = 0; c < cols; c += tw)
                    sum += gemv_tile_top7_avx2(enc + off[r * (cols / tw) + c / tw], x + c);
                y[r] = sum;
            }
            double dt = now_s() - g0; if (dt < best) best = dt;
        }
        double maxdy = 0.0;
        for (uint64_t r = 0; r < rows; r += (rows > 8 ? rows / 8 : 1)) {
            double ref = 0.0;
            for (uint64_t c = 0; c < cols; c++) ref += (double)u2f((uint32_t)w[r * cols + c] << 16) * (double)x[c];
            double dy = fabs(ref - (double)y[r]); if (dy > maxdy) maxdy = dy;
        }
        printf("[GEMV AVX2] %.2f ms (%.2f GB/s on raw BF16) | max|dy| vs FP64 = %.3e\n",
               best * 1e3, (n * 2.0 / 1e9) / best, maxdy);
        if (maxdy > 1e-2) rc = 1;
        free(y); afree(x);
    }
    free(w); free(dec); free(tsz); free(off); arena_free(enc);
    return rc;
}

int main(int argc, char** argv) {
    if (argc >= 2 && !strcmp(argv[1], "synth")) {
        uint64_t n = argc > 2 ? strtoull(argv[2], NULL, 10) : 32768;
        return mode_synth(n);
    }
    if (argc >= 2 && !strcmp(argv[1], "virt")) {
        uint64_t gib = argc > 2 ? strtoull(argv[2], NULL, 10) : 4;
        return mode_virt(gib * (1ULL << 30) / TILE_BYTES);
    }
    if (argc >= 5 && !strcmp(argv[1], "weights"))
        return mode_weights(argv[2], strtoull(argv[3], NULL, 10), strtoull(argv[4], NULL, 10),
                            argc > 5 && !strcmp(argv[5], "gemv"));
    fprintf(stderr, "usage:\n  %s synth [tiles]\n  %s virt [gib]\n  %s weights <f.bf16> <rows> <cols> [gemv]\n",
            argv[0], argv[0], argv[0]);
    return 2;
}
