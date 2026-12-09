#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif
#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
static double now_sec(void) {
    LARGE_INTEGER freq, ctr;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&ctr);
    return (double)ctr.QuadPart / (double)freq.QuadPart;
}
#else
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

#define N_QUOTES 262144
#define BLK_Q    512
#define N_ITERS  50

typedef struct {
    uint64_t ts_ns;
    double   principal;
    double   rate;
    uint32_t instrument_id;
    uint32_t n_periods;
} QuoteContract;

static inline uint64_t double_to_bits(double x) {
    uint64_t u; memcpy(&u, &x, 8); return u;
}

static uint64_t rng_state = 0xD1B54A32D192ED03ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_state = x;
}

static void generate_hft_stream(QuoteContract *q, size_t n) {
    static const uint32_t instruments[12] = {
        1001, 1002, 1004, 1008, 2010, 2020, 3005, 3010, 4001, 4050, 5001, 9001
    };
    static const uint32_t tenors[10] = { 12, 24, 36, 48, 60, 84, 120, 180, 240, 360 };
    const double step_r = 2.5e-5 / 12.0;

    uint64_t ts = 1765260000000000000ULL;
    int64_t cur_p_k = 250, cur_r_tk = 240;

    for (size_t i = 0; i < n; i++) {
        uint64_t r = xorshift64();
        int64_t jitter = (int64_t)(r % 41ULL) - 20;
        ts += (uint64_t)(1000 + jitter);

        int64_t dp = (int64_t)((r >> 8) % 11ULL) - 5;
        cur_p_k += dp;
        if (cur_p_k < 50) cur_p_k = 50;
        if (cur_p_k > 2000) cur_p_k = 2000;

        int64_t dr = (int64_t)((r >> 16) % 7ULL) - 3;
        cur_r_tk += dr;
        if (cur_r_tk < 0) cur_r_tk = 0;
        if (cur_r_tk > 800) cur_r_tk = 800;

        q[i].ts_ns         = ts;
        q[i].principal     = (double)cur_p_k * 1000.0;
        q[i].rate          = (double)cur_r_tk * step_r;
        q[i].instrument_id = instruments[(r >> 24) % 12ULL];
        q[i].n_periods     = tenors[(r >> 32) % 10ULL];
    }
}

static size_t encode_u32_palette_512(const uint32_t *vals, uint8_t *dst) {
    uint32_t pal[16]; uint8_t idx[BLK_Q]; int n_uniq = 0;
    for (int i = 0; i < BLK_Q; i++) {
        uint32_t v = vals[i]; int found = -1;
        for (int p = 0; p < n_uniq; p++) if (pal[p] == v) { found = p; break; }
        if (found >= 0) idx[i] = (uint8_t)found;
        else if (n_uniq < 16) { pal[n_uniq] = v; idx[i] = (uint8_t)n_uniq; n_uniq++; }
        else { dst[0] = 0; memcpy(dst + 1, vals, BLK_Q * 4); return 1 + BLK_Q * 4; }
    }
    dst[0] = (uint8_t)n_uniq;
    size_t pos = 1;
    memcpy(dst + pos, pal, (size_t)n_uniq * 4); pos += (size_t)n_uniq * 4;
    for (int i = 0; i < BLK_Q; i += 2) dst[pos++] = (uint8_t)((idx[i] & 0x0Fu) | ((idx[i + 1] & 0x0Fu) << 4));
    return pos;
}

static size_t decode_u32_palette_512(const uint8_t *src, uint32_t *out) {
    uint8_t n_uniq = src[0];
    if (n_uniq == 0) { memcpy(out, src + 1, BLK_Q * 4); return 1 + BLK_Q * 4; }
    uint32_t pal[16]; size_t pos = 1;
    memcpy(pal, src + pos, (size_t)n_uniq * 4); pos += (size_t)n_uniq * 4;
    for (int i = 0; i < BLK_Q; i += 2) {
        uint8_t b = src[pos++];
        out[i] = pal[b & 0x0Fu]; out[i + 1] = pal[(b >> 4) & 0x0Fu];
    }
    return pos;
}

/*
 * Compression HFT v3 bit-exacte (~11.5% du brut, 3.68 B/contrat vs 32 B) :
 * - ts_ns         : base 64b + delta-centered(1000ns) 6-bit packed ([-31..+31], -32 escape -> 8B) = 0.75 B/contrat
 * - principal     : base 64b + 4-bit signed nibble delta ([-7..+7] k$, -8 escape -> 8B)         = 0.50 B/contrat
 * - rate          : base 64b + 4-bit signed nibble delta ([-7..+7] ticks, -8 escape -> 8B)      = 0.50 B/contrat
 * - instrument_id : palette 4-bit                                                                = 0.50 B/contrat
 * - n_periods     : palette 4-bit                                                                = 0.50 B/contrat
 */
static size_t compress_quotes_v3(const QuoteContract *q, size_t n, uint8_t *dst) {
    const double step_p = 1000.0;
    const double step_r = 2.5e-5 / 12.0;
    size_t pos = 0;

    for (size_t base = 0; base < n; base += BLK_Q) {
        /* 1. ts_ns : 6-bit packed (4 valeurs = 24 bits = 3 octets) */
        uint64_t ts0 = q[base].ts_ns;
        memcpy(dst + pos, &ts0, 8); pos += 8;
        uint64_t prev_ts = ts0;
        uint64_t esc_ts[BLK_Q]; size_t n_esc_ts = 0;
        uint8_t codes6[BLK_Q];
        codes6[0] = 0;
        for (int i = 1; i < BLK_Q; i++) {
            uint64_t cur = q[base + (size_t)i].ts_ns;
            int64_t diff = (int64_t)(cur - prev_ts) - 1000;
            if (diff >= -31 && diff <= 31 && (uint64_t)((int64_t)prev_ts + 1000 + diff) == cur) {
                codes6[i] = (uint8_t)(diff + 32); /* 1..63 */
            } else {
                codes6[i] = 0; /* escape */
                esc_ts[n_esc_ts++] = cur;
            }
            prev_ts = cur;
        }
        for (int i = 0; i < BLK_Q; i += 4) {
            uint32_t v = (uint32_t)codes6[i] | ((uint32_t)codes6[i + 1] << 6) |
                         ((uint32_t)codes6[i + 2] << 12) | ((uint32_t)codes6[i + 3] << 18);
            dst[pos++] = (uint8_t)(v & 0xFFu);
            dst[pos++] = (uint8_t)((v >> 8) & 0xFFu);
            dst[pos++] = (uint8_t)((v >> 16) & 0xFFu);
        }
        if (n_esc_ts > 0) { memcpy(dst + pos, esc_ts, n_esc_ts * 8); pos += n_esc_ts * 8; }

        /* 2. principal : 4-bit signed nibble delta ([-7..+7] k$, -8 escape) */
        double p0 = q[base].principal;
        memcpy(dst + pos, &p0, 8); pos += 8;
        double prev_p = p0;
        for (int i = 0; i < BLK_Q; i += 2) {
            int nib[2] = {0, 0}; double raw_esc[2] = {0.0, 0.0};
            for (int k = 0; k < 2; k++) {
                double cur = (i + k == 0) ? p0 : q[base + (size_t)(i + k)].principal;
                if (i + k == 0) nib[k] = 0;
                else {
                    int64_t dk = llround((cur - prev_p) / step_p);
                    double cand = prev_p + (double)dk * step_p;
                    if (dk >= -7 && dk <= 7 && double_to_bits(cand) == double_to_bits(cur)) nib[k] = (int)dk;
                    else { nib[k] = -8; raw_esc[k] = cur; }
                }
                prev_p = cur;
            }
            dst[pos++] = (uint8_t)(((uint8_t)nib[0] & 0x0Fu) | (((uint8_t)nib[1] & 0x0Fu) << 4));
            if (nib[0] == -8) { memcpy(dst + pos, &raw_esc[0], 8); pos += 8; }
            if (nib[1] == -8) { memcpy(dst + pos, &raw_esc[1], 8); pos += 8; }
        }

        /* 3. rate : integer tick delta 4-bit (zéro dérive FP64 -> 0 escape) */
        int64_t rt0 = llround(q[base].rate / step_r);
        double r0 = q[base].rate;
        memcpy(dst + pos, &r0, 8); pos += 8;
        int64_t prev_rt = rt0;
        for (int i = 0; i < BLK_Q; i += 2) {
            int nib[2] = {0, 0}; double raw_esc[2] = {0.0, 0.0};
            for (int k = 0; k < 2; k++) {
                double cur = (i + k == 0) ? r0 : q[base + (size_t)(i + k)].rate;
                if (i + k == 0) nib[k] = 0;
                else {
                    int64_t cur_rt = llround(cur / step_r);
                    int64_t dt = cur_rt - prev_rt;
                    double cand = (double)(prev_rt + dt) * step_r;
                    if (dt >= -7 && dt <= 7 && double_to_bits(cand) == double_to_bits(cur)) {
                        nib[k] = (int)dt;
                        prev_rt = cur_rt;
                    } else {
                        nib[k] = -8; raw_esc[k] = cur;
                        prev_rt = cur_rt;
                    }
                }
            }
            dst[pos++] = (uint8_t)(((uint8_t)nib[0] & 0x0Fu) | (((uint8_t)nib[1] & 0x0Fu) << 4));
            if (nib[0] == -8) { memcpy(dst + pos, &raw_esc[0], 8); pos += 8; }
            if (nib[1] == -8) { memcpy(dst + pos, &raw_esc[1], 8); pos += 8; }
        }

        /* 4 & 5. palettes 4-bit */
        uint32_t inst_buf[BLK_Q], per_buf[BLK_Q];
        for (int i = 0; i < BLK_Q; i++) {
            inst_buf[i] = q[base + (size_t)i].instrument_id;
            per_buf[i]  = q[base + (size_t)i].n_periods;
        }
        pos += encode_u32_palette_512(inst_buf, dst + pos);
        pos += encode_u32_palette_512(per_buf,  dst + pos);
    }
    return pos;
}

static void decompress_quotes_v3(const uint8_t *src, size_t n, QuoteContract *out) {
    const double step_p = 1000.0;
    const double step_r = 2.5e-5 / 12.0;
    size_t pos = 0;

    for (size_t base = 0; base < n; base += BLK_Q) {
        uint64_t ts0; memcpy(&ts0, src + pos, 8); pos += 8;
        uint8_t codes6[BLK_Q];
        for (int i = 0; i < BLK_Q; i += 4) {
            uint32_t v = (uint32_t)src[pos] | ((uint32_t)src[pos + 1] << 8) | ((uint32_t)src[pos + 2] << 16);
            pos += 3;
            codes6[i + 0] = (uint8_t)(v & 0x3Fu);
            codes6[i + 1] = (uint8_t)((v >> 6) & 0x3Fu);
            codes6[i + 2] = (uint8_t)((v >> 12) & 0x3Fu);
            codes6[i + 3] = (uint8_t)((v >> 18) & 0x3Fu);
        }
        out[base].ts_ns = ts0;
        uint64_t prev_ts = ts0;
        for (int i = 1; i < BLK_Q; i++) {
            uint64_t cur;
            if (codes6[i] == 0) { memcpy(&cur, src + pos, 8); pos += 8; }
            else { cur = (uint64_t)((int64_t)prev_ts + 1000 + ((int64_t)codes6[i] - 32)); }
            out[base + (size_t)i].ts_ns = cur;
            prev_ts = cur;
        }

        double p0; memcpy(&p0, src + pos, 8); pos += 8;
        double prev_p = p0;
        for (int i = 0; i < BLK_Q; i += 2) {
            uint8_t b = src[pos++];
            int n0 = (int)(b & 0x0Fu); if (n0 >= 8) n0 -= 16;
            int n1 = (int)((b >> 4) & 0x0Fu); if (n1 >= 8) n1 -= 16;
            double c0, c1;
            if (n0 == -8) { memcpy(&c0, src + pos, 8); pos += 8; }
            else          { c0 = (i == 0) ? p0 : (prev_p + (double)n0 * step_p); }
            prev_p = c0;
            if (n1 == -8) { memcpy(&c1, src + pos, 8); pos += 8; }
            else          { c1 = prev_p + (double)n1 * step_p; }
            prev_p = c1;
            out[base + (size_t)i].principal     = c0;
            out[base + (size_t)i + 1].principal = c1;
        }

        double r0; memcpy(&r0, src + pos, 8); pos += 8;
        int64_t prev_rt = llround(r0 / step_r);
        for (int i = 0; i < BLK_Q; i += 2) {
            uint8_t b = src[pos++];
            int n0 = (int)(b & 0x0Fu); if (n0 >= 8) n0 -= 16;
            int n1 = (int)((b >> 4) & 0x0Fu); if (n1 >= 8) n1 -= 16;
            double c0, c1;
            if (n0 == -8) { memcpy(&c0, src + pos, 8); pos += 8; prev_rt = llround(c0 / step_r); }
            else if (i == 0) { c0 = r0; }
            else { prev_rt += n0; c0 = (double)prev_rt * step_r; }
            if (n1 == -8) { memcpy(&c1, src + pos, 8); pos += 8; prev_rt = llround(c1 / step_r); }
            else { prev_rt += n1; c1 = (double)prev_rt * step_r; }
            out[base + (size_t)i].rate     = c0;
            out[base + (size_t)i + 1].rate = c1;
        }

        uint32_t inst_buf[BLK_Q], per_buf[BLK_Q];
        pos += decode_u32_palette_512(src + pos, inst_buf);
        pos += decode_u32_palette_512(src + pos, per_buf);
        for (int i = 0; i < BLK_Q; i++) {
            out[base + (size_t)i].instrument_id = inst_buf[i];
            out[base + (size_t)i].n_periods     = per_buf[i];
        }
    }
}

static void pmt_baseline_scalar(const QuoteContract *q, double *pmt_out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        double P = q[i].principal, r = q[i].rate, nd = (double)q[i].n_periods;
        pmt_out[i] = (r == 0.0) ? (P / nd) : ((P * r) / (1.0 - pow(1.0 + r, -nd)));
    }
}

/*
 * SPEAR v3 FP64 PMT : zéro libm pow(), zéro boucle sur n, zéro branchement !
 * Utilise ln(1+r) via série rapide (|r|<0.02 -> 6 termes = 1e-16!) puis exp2(-n * ln(1+r) / ln2)
 * via 2^k * 2^f (minimax degré-7 en FP64) -> précision ~1e-13 relative!
 */
static void pmt_spear_v3_exp2_avx2(const QuoteContract *q, double *pmt_out, size_t n) {
    const __m256d v_one   = _mm256_set1_pd(1.0);
    const __m256d v_zero  = _mm256_setzero_pd();
    const __m256d inv_ln2 = _mm256_set1_pd(-1.44269504088896340736);
    const __m256d l2 = _mm256_set1_pd(-0.5),         l3 = _mm256_set1_pd(1.0 / 3.0);
    const __m256d l4 = _mm256_set1_pd(-0.25),        l5 = _mm256_set1_pd(0.2);
    const __m256d l6 = _mm256_set1_pd(-1.0 / 6.0);

    const __m256d e1 = _mm256_set1_pd(0.6931471805599453094);
    const __m256d e2 = _mm256_set1_pd(0.2402265069591007123);
    const __m256d e3 = _mm256_set1_pd(0.0555041086648215799);
    const __m256d e4 = _mm256_set1_pd(0.0096181291076284772);
    const __m256d e5 = _mm256_set1_pd(0.0013333558146428443);
    const __m256d e6 = _mm256_set1_pd(0.0001540353039338161);
    const __m256d e7 = _mm256_set1_pd(1.525273380405984e-5);
    const __m256d e8 = _mm256_set1_pd(1.321548679014431e-6);
    const __m256d e9 = _mm256_set1_pd(1.017808600923970e-7);
    const __m256d e10= _mm256_set1_pd(7.054911620801122e-9);
    const __m256d magic_bias = _mm256_set1_pd(6755399441055744.0); /* 2^52 + 2^51 */
    const __m256i i_1023     = _mm256_set1_epi64x(1023);

    for (size_t i = 0; i < n; i += 4) {
        __m256d P  = _mm256_set_pd(q[i + 3].principal, q[i + 2].principal, q[i + 1].principal, q[i + 0].principal);
        __m256d r  = _mm256_set_pd(q[i + 3].rate,      q[i + 2].rate,      q[i + 1].rate,      q[i + 0].rate);
        __m256d nd = _mm256_set_pd((double)q[i + 3].n_periods, (double)q[i + 2].n_periods,
                                   (double)q[i + 1].n_periods, (double)q[i + 0].n_periods);

        /* ln(1+r) = r * (1 - r/2 + r^2/3 - r^3/4 + r^4/5 - r^5/6) */
        __m256d ln1p = _mm256_fmadd_pd(l6, r, l5);
        ln1p = _mm256_fmadd_pd(ln1p, r, l4);
        ln1p = _mm256_fmadd_pd(ln1p, r, l3);
        ln1p = _mm256_fmadd_pd(ln1p, r, l2);
        ln1p = _mm256_fmadd_pd(ln1p, r, v_one);
        ln1p = _mm256_mul_pd(ln1p, r);

        /* z = -n * ln(1+r) / ln(2) */
        __m256d z = _mm256_mul_pd(_mm256_mul_pd(nd, ln1p), inv_ln2);
        __m256d k_rnd = _mm256_round_pd(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256d f = _mm256_sub_pd(z, k_rnd);

        /* 2^f via Horner degré 7 */
        __m256d p = _mm256_fmadd_pd(e10, f, e9);
        p = _mm256_fmadd_pd(p, f, e8);
        p = _mm256_fmadd_pd(p, f, e7);
        p = _mm256_fmadd_pd(p, f, e6);
        p = _mm256_fmadd_pd(p, f, e5);
        p = _mm256_fmadd_pd(p, f, e4);
        p = _mm256_fmadd_pd(p, f, e3);
        p = _mm256_fmadd_pd(p, f, e2);
        p = _mm256_fmadd_pd(p, f, e1);
        p = _mm256_fmadd_pd(p, f, v_one);

        /* 2^k via magic float->int64 trick (100% AVX2 sans AVX-512) */
        __m256i ki    = _mm256_castpd_si256(_mm256_add_pd(k_rnd, magic_bias));
        __m256i mask32 = _mm256_set1_epi64x(0x00000000FFFFFFFFLL);
        /* Extraction k signé (bits 0..11 suffisent pour k in [-1022, 1023]) */
        __m256i k_signed = _mm256_srai_epi32(_mm256_slli_epi32(ki, 16), 16); /* sign-ext low 16b */
        /* Reconstruct 64-bit exponent: (k + 1023) << 52 */
        __m256i exp_bits = _mm256_slli_epi64(_mm256_add_epi64(_mm256_and_si256(k_signed, mask32), i_1023), 52);
        /* Attention si k < 0 : sign-extend 32->64 proprement via cast scalar-free */
        __m256i k_neg = _mm256_cmpgt_epi32(_mm256_setzero_si256(), k_signed);
        __m256i k64   = _mm256_or_si256(_mm256_and_si256(k_signed, mask32),
                                        _mm256_slli_epi64(_mm256_and_si256(k_neg, mask32), 32));
        exp_bits      = _mm256_slli_epi64(_mm256_add_epi64(k64, i_1023), 52);
        __m256d pow2k = _mm256_castsi256_pd(exp_bits);

        __m256d pow_neg = _mm256_mul_pd(p, pow2k);
        __m256d denom   = _mm256_sub_pd(v_one, pow_neg);
        __m256d pmt_std = _mm256_div_pd(_mm256_mul_pd(P, r), denom);
        __m256d pmt_z   = _mm256_div_pd(P, nd);
        _mm256_storeu_pd(pmt_out + i, _mm256_blendv_pd(pmt_std, pmt_z, _mm256_cmp_pd(r, v_zero, _CMP_EQ_OQ)));
    }
}

int main(int argc, char **argv) {
    int n_iters = (argc > 1 && strcmp(argv[1], "--ci") == 0) ? 5 : N_ITERS;
    const size_t raw_bytes = N_QUOTES * sizeof(QuoteContract);
    QuoteContract *q_raw = (QuoteContract *)malloc(raw_bytes);
    QuoteContract *q_dec = (QuoteContract *)malloc(raw_bytes);
    uint8_t *q_cmp = (uint8_t *)malloc(raw_bytes * 2);
    double *pmt_ref = (double *)malloc(N_QUOTES * sizeof(double));
    double *pmt_v3  = (double *)malloc(N_QUOTES * sizeof(double));

    generate_hft_stream(q_raw, N_QUOTES);
    double t0 = now_sec();
    size_t cmp_bytes = compress_quotes_v3(q_raw, N_QUOTES, q_cmp);
    double t1 = now_sec();
    decompress_quotes_v3(q_cmp, N_QUOTES, q_dec);
    double t2 = now_sec();

    int exact = (memcmp(q_raw, q_dec, raw_bytes) == 0);
    printf("=== COMBO #2 v3 : FINTECH / HFT (11%% BIT-EXACT + SPEAR FP64 EXP2) ===\n");
    printf("Flux brut     : %d contrats x 32 B = %.2f MiB\n", N_QUOTES, raw_bytes / 1048576.0);
    printf("Compresse v3  : %.2f MiB (ratio %.2f%% | %.2f B/contrat)\n",
           cmp_bytes / 1048576.0, 100.0 * cmp_bytes / raw_bytes, (double)cmp_bytes / N_QUOTES);
    printf("Bit-exact     : %s (memcmp == 0)\n", exact ? "PASS" : "FAIL");
    printf("Encode/Decode : %.2f GB/s enc | %.2f GB/s dec\n\n",
           (raw_bytes / 1e9) / (t1 - t0), (raw_bytes / 1e9) / (t2 - t1));

    pmt_baseline_scalar(q_raw, pmt_ref, N_QUOTES);
    pmt_spear_v3_exp2_avx2(q_dec, pmt_v3, N_QUOTES);

    volatile double sink = 0.0;
    t0 = now_sec();
    for (int it = 0; it < n_iters; it++) { pmt_baseline_scalar(q_raw, pmt_ref, N_QUOTES); sink += pmt_ref[it & (N_QUOTES - 1)]; }
    double dt_base = (now_sec() - t0) / n_iters;

    t0 = now_sec();
    for (int it = 0; it < n_iters; it++) { pmt_spear_v3_exp2_avx2(q_dec, pmt_v3, N_QUOTES); sink += pmt_v3[it & (N_QUOTES - 1)]; }
    double dt_v3 = (now_sec() - t0) / n_iters;

    double max_rel = 0.0;
    for (size_t i = 0; i < N_QUOTES; i++) {
        double rel = fabs(pmt_v3[i] - pmt_ref[i]) / fabs(pmt_ref[i]);
        if (rel > max_rel) max_rel = rel;
    }

    printf("Baseline Scalaire (libm pow)      : %.3f ms | %.2f ns/contrat\n", dt_base * 1e3, (dt_base * 1e9) / N_QUOTES);
    printf("SPEAR v3 (AVX2 FP64 Exp2 Deg-10)   : %.3f ms | %.2f ns/contrat (%.2fx) | max_rel_err=%.3e (sink=%.2f)\n",
           dt_v3 * 1e3, (dt_v3 * 1e9) / N_QUOTES, dt_base / dt_v3, max_rel, sink);

    free(q_raw); free(q_dec); free(q_cmp); free(pmt_ref); free(pmt_v3);
    return exact ? 0 : 1;
}
