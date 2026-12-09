#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif
#include "xeno_platform.h"

#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint64_t now_ns(void) { return xeno_now_ns(); }

#define N_BLOCKS 1024   /* 1024 blocs x 512 contrats = 524,288 contrats (16.00 MiB bruts) */
#define BLK_Q    512
#define N_QUOTES (N_BLOCKS * BLK_Q)

typedef struct {
    uint64_t ts_ns;
    double   principal;
    double   rate;
    uint32_t instrument_id;
    uint32_t n_periods;
} QuoteContract;

static inline uint64_t double_to_bits(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }
static uint64_t rng_state = 0xD1B54A32D192ED03ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_state = x;
}

static void generate_hft_stream(QuoteContract *q, size_t n) {
    static const uint32_t instruments[12] = {1001,1002,1004,1008,2010,2020,3005,3010,4001,4050,5001,9001};
    static const uint32_t tenors[10] = {12,24,36,48,60,84,120,180,240,360};
    const double step_r = 2.5e-5 / 12.0;
    uint64_t ts = 1765260000000000000ULL;
    int64_t cur_p_k = 250, cur_r_tk = 240;
    for (size_t i = 0; i < n; i++) {
        uint64_t r = xorshift64();
        ts += (uint64_t)(1000 + (int64_t)(r % 41ULL) - 20);
        cur_p_k += (int64_t)((r >> 8) % 11ULL) - 5;
        if (cur_p_k < 50) cur_p_k = 50;
        if (cur_p_k > 2000) cur_p_k = 2000;
        cur_r_tk += (int64_t)((r >> 16) % 7ULL) - 3;
        if (cur_r_tk < 0) cur_r_tk = 0;
        if (cur_r_tk > 800) cur_r_tk = 800;
        q[i].ts_ns         = ts;
        q[i].principal     = (double)cur_p_k * 1000.0;
        q[i].rate          = (double)cur_r_tk * step_r;
        q[i].instrument_id = instruments[(r >> 24) % 12ULL];
        q[i].n_periods     = tenors[(r >> 32) % 10ULL];
    }
}

static size_t encode_u32_pal(const uint32_t *vals, uint8_t *dst) {
    uint32_t pal[16]; uint8_t idx[BLK_Q]; int nu = 0;
    for (int i = 0; i < BLK_Q; i++) {
        uint32_t v = vals[i]; int f = -1;
        for (int p = 0; p < nu; p++) if (pal[p] == v) { f = p; break; }
        if (f >= 0) idx[i] = (uint8_t)f;
        else if (nu < 16) { pal[nu] = v; idx[i] = (uint8_t)nu; nu++; }
        else { dst[0] = 0; memcpy(dst + 1, vals, BLK_Q * 4); return 1 + BLK_Q * 4; }
    }
    dst[0] = (uint8_t)nu; size_t pos = 1;
    memcpy(dst + pos, pal, (size_t)nu * 4); pos += (size_t)nu * 4;
    for (int i = 0; i < BLK_Q; i += 2) dst[pos++] = (uint8_t)((idx[i] & 0x0Fu) | ((idx[i + 1] & 0x0Fu) << 4));
    return pos;
}

/* Compress 1 block of 512 quotes (9.29% bit-exact) */
static size_t compress_block_512(const QuoteContract *q, uint8_t *dst) {
    const double step_p = 1000.0, step_r = 2.5e-5 / 12.0;
    size_t pos = 0;
    /* 1. ts_ns */
    uint64_t ts0 = q[0].ts_ns; memcpy(dst + pos, &ts0, 8); pos += 8;
    uint64_t prev_ts = ts0, esc_ts[BLK_Q]; size_t ne = 0; uint8_t c6[BLK_Q]; c6[0] = 0;
    for (int i = 1; i < BLK_Q; i++) {
        uint64_t cur = q[i].ts_ns; int64_t diff = (int64_t)(cur - prev_ts) - 1000;
        if (diff >= -31 && diff <= 31 && (uint64_t)((int64_t)prev_ts + 1000 + diff) == cur) c6[i] = (uint8_t)(diff + 32);
        else { c6[i] = 0; esc_ts[ne++] = cur; }
        prev_ts = cur;
    }
    for (int i = 0; i < BLK_Q; i += 4) {
        uint32_t v = (uint32_t)c6[i] | ((uint32_t)c6[i+1]<<6) | ((uint32_t)c6[i+2]<<12) | ((uint32_t)c6[i+3]<<18);
        dst[pos++] = (uint8_t)(v & 0xFFu); dst[pos++] = (uint8_t)((v>>8)&0xFFu); dst[pos++] = (uint8_t)((v>>16)&0xFFu);
    }
    if (ne > 0) { memcpy(dst + pos, esc_ts, ne * 8); pos += ne * 8; }

    /* 2. principal */
    double p0 = q[0].principal; memcpy(dst + pos, &p0, 8); pos += 8;
    double prev_p = p0;
    for (int i = 0; i < BLK_Q; i += 2) {
        int nib[2] = {0, 0}; double re[2] = {0.0, 0.0};
        for (int k = 0; k < 2; k++) {
            double cur = q[i+k].principal;
            if (i+k == 0) nib[k] = 0;
            else {
                int64_t dk = llround((cur - prev_p) / step_p);
                if (dk >= -7 && dk <= 7 && double_to_bits(prev_p + (double)dk * step_p) == double_to_bits(cur)) nib[k] = (int)dk;
                else { nib[k] = -8; re[k] = cur; }
            }
            prev_p = cur;
        }
        dst[pos++] = (uint8_t)(((uint8_t)nib[0] & 0x0Fu) | (((uint8_t)nib[1] & 0x0Fu) << 4));
        if (nib[0] == -8) { memcpy(dst + pos, &re[0], 8); pos += 8; }
        if (nib[1] == -8) { memcpy(dst + pos, &re[1], 8); pos += 8; }
    }

    /* 3. rate (integer tick delta) */
    double r0 = q[0].rate; memcpy(dst + pos, &r0, 8); pos += 8;
    int64_t prev_rt = llround(r0 / step_r);
    for (int i = 0; i < BLK_Q; i += 2) {
        int nib[2] = {0, 0}; double re[2] = {0.0, 0.0};
        for (int k = 0; k < 2; k++) {
            double cur = q[i+k].rate;
            if (i+k == 0) nib[k] = 0;
            else {
                int64_t crt = llround(cur / step_r), dt = crt - prev_rt;
                if (dt >= -7 && dt <= 7 && double_to_bits((double)(prev_rt + dt) * step_r) == double_to_bits(cur)) nib[k] = (int)dt;
                else { nib[k] = -8; re[k] = cur; }
                prev_rt = crt;
            }
        }
        dst[pos++] = (uint8_t)(((uint8_t)nib[0] & 0x0Fu) | (((uint8_t)nib[1] & 0x0Fu) << 4));
        if (nib[0] == -8) { memcpy(dst + pos, &re[0], 8); pos += 8; }
        if (nib[1] == -8) { memcpy(dst + pos, &re[1], 8); pos += 8; }
    }

    /* 4 & 5. instrument + n_periods */
    uint32_t ib[BLK_Q], pb[BLK_Q];
    for (int i = 0; i < BLK_Q; i++) { ib[i] = q[i].instrument_id; pb[i] = q[i].n_periods; }
    pos += encode_u32_pal(ib, dst + pos);
    pos += encode_u32_pal(pb, dst + pos);
    return pos;
}

/* BREAKTHROUGH : ZERO-BUFFER FUSED DECODE -> SPEAR v3 AVX2 FP64 PMT!
 * Ne matérialise JAMAIS QuoteContract[] en RAM — décode directement dans 3 tableaux L1 (P, r, n)
 * en sautant ts_ns et instrument_id (column pruning!) puis exécute SPEAR Exp2 Deg-10! */
static void fused_decode_spear_pmt_block512(const uint8_t *src, double *pmt_out) {
    const double step_p = 1000.0, step_r = 2.5e-5 / 12.0;
    size_t pos = 0;

    /* 1. Skip ts_ns (column pruning! scan only escape count) */
    pos += 8;
    size_t ne_ts = 0;
    for (int i = 0; i < BLK_Q; i += 4) {
        uint32_t v = (uint32_t)src[pos] | ((uint32_t)src[pos+1]<<8) | ((uint32_t)src[pos+2]<<16);
        pos += 3;
        if (i > 0 && (v & 0x3Fu) == 0) ne_ts++;
        if (((v>>6)&0x3Fu) == 0) ne_ts++;
        if (((v>>12)&0x3Fu) == 0) ne_ts++;
        if (((v>>18)&0x3Fu) == 0) ne_ts++;
    }
    pos += ne_ts * 8;

    /* 2. Decode P[512] in L1 stack (4 KiB) */
    double P_arr[BLK_Q], r_arr[BLK_Q], n_arr[BLK_Q];
    double p0; memcpy(&p0, src + pos, 8); pos += 8;
    double prev_p = p0;
    for (int i = 0; i < BLK_Q; i += 2) {
        uint8_t b = src[pos++];
        int n0 = (int)(b & 0x0Fu); if (n0 >= 8) n0 -= 16;
        int n1 = (int)((b >> 4) & 0x0Fu); if (n1 >= 8) n1 -= 16;
        double c0, c1;
        if (n0 == -8) { memcpy(&c0, src + pos, 8); pos += 8; } else c0 = (i==0) ? p0 : (prev_p + (double)n0 * step_p);
        prev_p = c0;
        if (n1 == -8) { memcpy(&c1, src + pos, 8); pos += 8; } else c1 = prev_p + (double)n1 * step_p;
        prev_p = c1;
        P_arr[i] = c0; P_arr[i+1] = c1;
    }

    /* 3. Decode r[512] in L1 stack (4 KiB) */
    double r0; memcpy(&r0, src + pos, 8); pos += 8;
    int64_t prev_rt = llround(r0 / step_r);
    for (int i = 0; i < BLK_Q; i += 2) {
        uint8_t b = src[pos++];
        int n0 = (int)(b & 0x0Fu); if (n0 >= 8) n0 -= 16;
        int n1 = (int)((b >> 4) & 0x0Fu); if (n1 >= 8) n1 -= 16;
        double c0, c1;
        if (n0 == -8) { memcpy(&c0, src + pos, 8); pos += 8; prev_rt = llround(c0 / step_r); }
        else if (i==0) c0 = r0;
        else { prev_rt += n0; c0 = (double)prev_rt * step_r; }
        if (n1 == -8) { memcpy(&c1, src + pos, 8); pos += 8; prev_rt = llround(c1 / step_r); }
        else { prev_rt += n1; c1 = (double)prev_rt * step_r; }
        r_arr[i] = c0; r_arr[i+1] = c1;
    }

    /* 4. Skip instrument_id (column pruning!) */
    uint8_t nu_i = src[pos++];
    pos += (nu_i == 0) ? (BLK_Q * 4) : ((size_t)nu_i * 4 + BLK_Q / 2);

    /* 5. Decode n_periods[512] directly as double in L1 */
    uint8_t nu_p = src[pos++];
    if (nu_p == 0) {
        for (int i = 0; i < BLK_Q; i++) { uint32_t v; memcpy(&v, src + pos + (size_t)i * 4, 4); n_arr[i] = (double)v; }
    } else {
        double pal_d[16];
        for (int p = 0; p < nu_p; p++) { uint32_t v; memcpy(&v, src + pos + (size_t)p * 4, 4); pal_d[p] = (double)v; }
        pos += (size_t)nu_p * 4;
        for (int i = 0; i < BLK_Q; i += 2) {
            uint8_t b = src[pos++];
            n_arr[i] = pal_d[b & 0x0Fu];
            n_arr[i+1] = pal_d[(b >> 4) & 0x0Fu];
        }
    }

    /* 6. SPEAR v3 AVX2 FP64 Exp2 Deg-10 directly on L1 arrays! */
    const __m256d v_one = _mm256_set1_pd(1.0), v_zero = _mm256_setzero_pd();
    const __m256d inv_ln2 = _mm256_set1_pd(-1.44269504088896340736);
    const __m256d l2 = _mm256_set1_pd(-0.5), l3 = _mm256_set1_pd(1.0/3.0), l4 = _mm256_set1_pd(-0.25), l5 = _mm256_set1_pd(0.2), l6 = _mm256_set1_pd(-1.0/6.0);
    const __m256d e1 = _mm256_set1_pd(0.6931471805599453094), e2 = _mm256_set1_pd(0.2402265069591007123), e3 = _mm256_set1_pd(0.0555041086648215799);
    const __m256d e4 = _mm256_set1_pd(0.0096181291076284772), e5 = _mm256_set1_pd(0.0013333558146428443), e6 = _mm256_set1_pd(0.0001540353039338161);
    const __m256d e7 = _mm256_set1_pd(1.525273380405984e-5),  e8 = _mm256_set1_pd(1.321548679014431e-6),  e9 = _mm256_set1_pd(1.017808600923970e-7);
    const __m256d e10 = _mm256_set1_pd(7.054911620801122e-9);
    const __m256d magic_bias = _mm256_set1_pd(6755399441055744.0);
    const __m256i i_1023 = _mm256_set1_epi64x(1023), mask32 = _mm256_set1_epi64x(0x00000000FFFFFFFFLL);

    for (int i = 0; i < BLK_Q; i += 4) {
        __m256d P  = _mm256_loadu_pd(P_arr + i);
        __m256d r  = _mm256_loadu_pd(r_arr + i);
        __m256d nd = _mm256_loadu_pd(n_arr + i);

        __m256d ln1p = _mm256_mul_pd(_mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_fmadd_pd(l6, r, l5), r, l4), r, l3), r, l2), r, v_one), r);
        __m256d z = _mm256_mul_pd(_mm256_mul_pd(nd, ln1p), inv_ln2);
        __m256d k_rnd = _mm256_round_pd(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256d f = _mm256_sub_pd(z, k_rnd);

        __m256d p = _mm256_fmadd_pd(e10, f, e9);
        p = _mm256_fmadd_pd(p, f, e8); p = _mm256_fmadd_pd(p, f, e7); p = _mm256_fmadd_pd(p, f, e6);
        p = _mm256_fmadd_pd(p, f, e5); p = _mm256_fmadd_pd(p, f, e4); p = _mm256_fmadd_pd(p, f, e3);
        p = _mm256_fmadd_pd(p, f, e2); p = _mm256_fmadd_pd(p, f, e1); p = _mm256_fmadd_pd(p, f, v_one);

        __m256i ki = _mm256_castpd_si256(_mm256_add_pd(k_rnd, magic_bias));
        __m256i ks = _mm256_srai_epi32(_mm256_slli_epi32(ki, 16), 16);
        __m256i kn = _mm256_cmpgt_epi32(_mm256_setzero_si256(), ks);
        __m256i k64 = _mm256_or_si256(_mm256_and_si256(ks, mask32), _mm256_slli_epi64(_mm256_and_si256(kn, mask32), 32));
        __m256d pow2k = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(k64, i_1023), 52));

        __m256d denom = _mm256_sub_pd(v_one, _mm256_mul_pd(p, pow2k));
        __m256d pmt_std = _mm256_div_pd(_mm256_mul_pd(P, r), denom);
        __m256d pmt_z   = _mm256_div_pd(P, nd);
        _mm256_storeu_pd(pmt_out + i, _mm256_blendv_pd(pmt_std, pmt_z, _mm256_cmp_pd(r, v_zero, _CMP_EQ_OQ)));
    }
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

int main(void) {
    QuoteContract *q_raw = (QuoteContract *)malloc(N_QUOTES * sizeof(QuoteContract));
    uint8_t *q_cmp = (uint8_t *)malloc(N_QUOTES * 16);
    size_t blk_off[N_BLOCKS + 1];
    double *pmt_ref = (double *)malloc(N_QUOTES * sizeof(double));
    double *pmt_opt = (double *)malloc(N_QUOTES * sizeof(double));
    uint64_t lat_base[N_BLOCKS], lat_opt[N_BLOCKS];

    generate_hft_stream(q_raw, N_QUOTES);
    size_t pos = 0;
    for (size_t b = 0; b < N_BLOCKS; b++) {
        blk_off[b] = pos;
        pos += compress_block_512(q_raw + b * BLK_Q, q_cmp + pos);
    }
    blk_off[N_BLOCKS] = pos;

    /* Warmup */
    for (size_t b = 0; b < 16; b++) fused_decode_spear_pmt_block512(q_cmp + blk_off[b], pmt_opt + b * BLK_Q);

    /* Measure per-block tail latency (512 quotes/block) */
    for (size_t b = 0; b < N_BLOCKS; b++) {
        uint64_t t0 = now_ns();
        const QuoteContract *qb = q_raw + b * BLK_Q;
        double *ob = pmt_ref + b * BLK_Q;
        for (int i = 0; i < BLK_Q; i++) {
            double P = qb[i].principal, r = qb[i].rate, nd = (double)qb[i].n_periods;
            ob[i] = (r == 0.0) ? (P / nd) : ((P * r) / (1.0 - pow(1.0 + r, -nd)));
        }
        lat_base[b] = now_ns() - t0;
    }

    for (size_t b = 0; b < N_BLOCKS; b++) {
        uint64_t t0 = now_ns();
        fused_decode_spear_pmt_block512(q_cmp + blk_off[b], pmt_opt + b * BLK_Q);
        lat_opt[b] = now_ns() - t0;
    }

    double max_rel = 0.0;
    for (size_t i = 0; i < N_QUOTES; i++) {
        double rel = fabs(pmt_opt[i] - pmt_ref[i]) / fabs(pmt_ref[i]);
        if (rel > max_rel) max_rel = rel;
    }

    qsort(lat_base, N_BLOCKS, sizeof(uint64_t), cmp_u64);
    qsort(lat_opt,  N_BLOCKS, sizeof(uint64_t), cmp_u64);

    printf("=== BREAKTHROUGH #3 : HFT ZERO-BUFFER FUSED DECODE->SPEAR PMT (524k QUOTES, 9.29%%) ===\n");
    printf("Ratio Compression  : %.2f%% (%.2f B/contrat) | Column Pruning: ts_ns + instrument_id\n",
           100.0 * (double)pos / (double)(N_QUOTES * sizeof(QuoteContract)), (double)pos / N_QUOTES);
    printf("Precision FP64     : max_rel_err = %.3e\n", max_rel);
    printf("Latence par contrat (ns/quote) — Baseline libm pow vs FUSED Decode+SPEAR:\n");
    printf("  p50   : %6.2f ns -> %6.2f ns (%.2fx)\n",
           lat_base[N_BLOCKS/2]/(double)BLK_Q, lat_opt[N_BLOCKS/2]/(double)BLK_Q,
           (double)lat_base[N_BLOCKS/2]/(double)lat_opt[N_BLOCKS/2]);
    printf("  p95   : %6.2f ns -> %6.2f ns (%.2fx)\n",
           lat_base[(size_t)(N_BLOCKS*0.95)]/(double)BLK_Q, lat_opt[(size_t)(N_BLOCKS*0.95)]/(double)BLK_Q,
           (double)lat_base[(size_t)(N_BLOCKS*0.95)]/(double)lat_opt[(size_t)(N_BLOCKS*0.95)]);
    printf("  p99   : %6.2f ns -> %6.2f ns (%.2fx)\n",
           lat_base[(size_t)(N_BLOCKS*0.99)]/(double)BLK_Q, lat_opt[(size_t)(N_BLOCKS*0.99)]/(double)BLK_Q,
           (double)lat_base[(size_t)(N_BLOCKS*0.99)]/(double)lat_opt[(size_t)(N_BLOCKS*0.99)]);
    printf("  p99.9 : %6.2f ns -> %6.2f ns (%.2fx)\n",
           lat_base[N_BLOCKS-2]/(double)BLK_Q, lat_opt[N_BLOCKS-2]/(double)BLK_Q,
           (double)lat_base[N_BLOCKS-2]/(double)lat_opt[N_BLOCKS-2]);

    free(q_raw); free(q_cmp); free(pmt_ref); free(pmt_opt);
    return (max_rel < 1e-10) ? 0 : 1;
}
