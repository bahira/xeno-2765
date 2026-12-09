#define XENO_BUILDING_DLL 1
#include "xeno_bf16_v3.h"

#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * XENO-LoopKV v2 (Wave 2C):
 *   1. SPEAR Causal KV Eviction Score (4.5*S + A + R, SPEAR-FAST-SLOTS.md §10.2)
 *   2. Temporal Isometric L2 Page Index + 1-Spike Peel (XPv4 Thm 4 + Joyau V)
 *   3. 1-Pass Thermodynamics: ln Z, S, N_eff, C_V, d_int & Flat-Attention Guard
 *      (XENO-SCHRÖDINGER-FLOW.md + monographie.html Joyau VI)
 * ========================================================================= */

static inline float l2_dist2_avx2(const float *a, const float *b, size_t dim) {
    __m256 acc = _mm256_setzero_ps();
    size_t d = 0;
    for (; d + 8u <= dim; d += 8u) {
        __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d));
        acc = _mm256_fmadd_ps(diff, diff, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    float sum = _mm_cvtss_f32(_mm_add_ss(lo, sh));
    for (; d < dim; d++) {
        float diff = a[d] - b[d];
        sum += diff * diff;
    }
    return sum;
}

static inline float dot_avx2(const float *a, const float *b, size_t dim) {
    __m256 acc = _mm256_setzero_ps();
    size_t d = 0;
    for (; d + 8u <= dim; d += 8u) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    float sum = _mm_cvtss_f32(_mm_add_ss(lo, sh));
    for (; d < dim; d++) sum += a[d] * b[d];
    return sum;
}

/* 1. SPEAR Causal KV Eviction: score[t] = 4.5*S_t + A_t + R_t */
XENO_V3_EXPORT void xeno_loopkv_evict_scores_f32(
    const float *attn_sum, const float *attn_recent,
    size_t seq_len, size_t sink_tokens, size_t recent_window,
    float *scores_out
) {
    if (!scores_out || seq_len == 0) return;

    float max_a = 1e-12f;
    float max_r = 1e-12f;
    for (size_t t = 0; t < seq_len; t++) {
        if (attn_sum && attn_sum[t] > max_a) max_a = attn_sum[t];
        if (attn_recent && attn_recent[t] > max_r) max_r = attn_recent[t];
    }
    const float inv_a = 1.0f / max_a;
    const float inv_r = 1.0f / max_r;
    const size_t recent_start = (seq_len > recent_window) ? (seq_len - recent_window) : 0u;

    for (size_t t = 0; t < seq_len; t++) {
        float s_term = (t < sink_tokens) ? 4.5f : 0.0f;
        float a_term = attn_sum ? (attn_sum[t] * inv_a) : 0.0f;
        float r_term = 0.0f;
        if (t >= recent_start) {
            r_term = attn_recent ? (1.0f + attn_recent[t] * inv_r) : 1.0f;
        } else if (attn_recent) {
            r_term = attn_recent[t] * inv_r;
        }
        scores_out[t] = s_term + a_term + r_term;
    }
}

typedef struct {
    float  score;
    size_t idx;
} xeno_score_idx_t;

static int cmp_score_desc(const void *pa, const void *pb) {
    const xeno_score_idx_t *a = (const xeno_score_idx_t *)pa;
    const xeno_score_idx_t *b = (const xeno_score_idx_t *)pb;
    if (a->score > b->score) return -1;
    if (a->score < b->score) return 1;
    return (a->idx < b->idx) ? -1 : (a->idx > b->idx ? 1 : 0);
}

static int cmp_size_asc(const void *pa, const void *pb) {
    size_t a = *(const size_t *)pa;
    size_t b = *(const size_t *)pb;
    return (a < b) ? -1 : (a > b ? 1 : 0);
}

XENO_V3_EXPORT size_t xeno_loopkv_select_topk(
    const float *scores, size_t seq_len, size_t k, size_t *out_indices
) {
    if (!scores || !out_indices || seq_len == 0 || k == 0) return 0;
    if (k > seq_len) k = seq_len;

    xeno_score_idx_t *arr = (xeno_score_idx_t *)malloc(seq_len * sizeof(xeno_score_idx_t));
    if (!arr) return 0;
    for (size_t i = 0; i < seq_len; i++) {
        arr[i].score = scores[i];
        arr[i].idx   = i;
    }
    qsort(arr, seq_len, sizeof(xeno_score_idx_t), cmp_score_desc);
    for (size_t i = 0; i < k; i++) out_indices[i] = arr[i].idx;
    free(arr);
    /* Preserve temporal causal order for downstream KV attention */
    qsort(out_indices, k, sizeof(size_t), cmp_size_asc);
    return k;
}

/* 2. Build temporal-order Isometric L2 pages with 1-Spike Peel (Joyau V) */
XENO_V3_EXPORT void xeno_loopkv_build_l2_pages(
    const float *keys, size_t n_keys, size_t dim, size_t page_size,
    float *centroids_out, xeno_kv_page_meta_t *meta_out
) {
    if (!keys || !centroids_out || !meta_out || n_keys == 0 || dim == 0 || page_size == 0) return;

    const float eta = 1.00001f;
    size_t n_pages = (n_keys + page_size - 1u) / page_size;

    for (size_t p = 0; p < n_pages; p++) {
        size_t start = p * page_size;
        size_t cnt   = (start + page_size <= n_keys) ? page_size : (n_keys - start);
        float *mu    = centroids_out + p * dim;
        memset(mu, 0, dim * sizeof(float));

        for (size_t i = 0; i < cnt; i++) {
            const float *k = keys + (start + i) * dim;
            for (size_t d = 0; d < dim; d++) mu[d] += k[d];
        }
        float inv_cnt = 1.0f / (float)cnt;
        for (size_t d = 0; d < dim; d++) mu[d] *= inv_cnt;

        float mu_norm2 = dot_avx2(mu, mu, dim);

        /* Find farthest outlier spike & second-farthest radius (1-Spike Peel) */
        float max1_d2 = -1.0f;
        float max2_d2 = 0.0f;
        size_t spike_idx = 0;

        for (size_t i = 0; i < cnt; i++) {
            float d2 = l2_dist2_avx2(keys + (start + i) * dim, mu, dim);
            if (d2 > max1_d2) {
                max2_d2 = (max1_d2 > 0.0f) ? max1_d2 : 0.0f;
                max1_d2 = d2;
                spike_idx = i;
            } else if (d2 > max2_d2) {
                max2_d2 = d2;
            }
        }

        meta_out[p].centroid_norm2  = mu_norm2;
        meta_out[p].r_full          = eta * sqrtf(max1_d2 > 0.0f ? max1_d2 : 0.0f);
        meta_out[p].r_peeled        = eta * sqrtf(max2_d2 > 0.0f ? max2_d2 : 0.0f);
        meta_out[p].spike_local_idx = spike_idx;
        meta_out[p].count           = cnt;
    }
}

/* 3. Isometric L2 + 1-Spike Peel Pruning + 1-Pass Thermodynamics (N_eff, C_V, d_int) */
XENO_V3_EXPORT size_t xeno_loopkv_prune_l2_pages(
    const float *query, const float *keys,
    size_t n_keys, size_t dim, size_t page_size,
    const float *centroids, const xeno_kv_page_meta_t *meta,
    float sigma, float delta_cut,
    size_t *selected_pages, xeno_thermo_audit_t *thermo_out
) {
    if (!query || !keys || !centroids || !meta || !selected_pages || n_keys == 0 || dim == 0 || page_size == 0) {
        return 0;
    }
    if (sigma <= 1e-7f) sigma = 1e-7f;
    if (delta_cut <= 0.0f) delta_cut = 28.0f;

    const size_t n_pages = (n_keys + page_size - 1u) / page_size;
    const double beta = 1.0 / ((double)sigma * (double)sigma);
    const double q_norm2 = (double)dot_avx2(query, query, dim);

    double *page_ub = (double *)malloc(n_pages * sizeof(double));
    if (!page_ub) return 0;

    /* Phase 1: Compute exact Isometric L2 + 1-Spike Peel upper bound per page */
    size_t best_page = 0;
    double best_ub   = -1e300;
    for (size_t p = 0; p < n_pages; p++) {
        const float *mu = centroids + p * dim;
        double q_mu = (double)dot_avx2(query, mu, dim);
        double dist_mu2 = q_norm2 - 2.0 * q_mu + (double)meta[p].centroid_norm2;
        if (dist_mu2 < 0.0) dist_mu2 = 0.0;
        double dist_mu = sqrt(dist_mu2);

        /* Peeled bulk bound: UB(B \ {k*}) */
        double d_min_bulk = dist_mu - (double)meta[p].r_peeled;
        if (d_min_bulk < 0.0) d_min_bulk = 0.0;
        double ub_bulk = -0.5 * beta * d_min_bulk * d_min_bulk;

        /* Exact peeled spike score: s(Q, k*) */
        size_t spike_global = p * page_size + meta[p].spike_local_idx;
        double d2_spike = (double)l2_dist2_avx2(query, keys + spike_global * dim, dim);
        double s_spike  = -0.5 * beta * d2_spike;

        /* Joyau V: max_{t in B} s(Q, K_t) <= max(s(Q, k*), UB(B \ {k*})) */
        double ub = (s_spike > ub_bulk) ? s_spike : ub_bulk;
        page_ub[p] = ub;
        if (ub > best_ub) {
            best_ub   = ub;
            best_page = p;
        }
    }

    /* Phase 2: Probe best page to establish exact lower bound m_best */
    double m_best = -1e300;
    {
        size_t start = best_page * page_size;
        size_t cnt   = meta[best_page].count;
        for (size_t i = 0; i < cnt; i++) {
            double d2 = (double)l2_dist2_avx2(query, keys + (start + i) * dim, dim);
            double s  = -0.5 * beta * d2;
            if (s > m_best) m_best = s;
        }
    }

    /* Phase 3: Select all pages with UB >= m_best - delta_cut, updating m_best */
    size_t n_sel = 0;
    for (size_t p = 0; p < n_pages; p++) {
        if (page_ub[p] >= m_best - (double)delta_cut) {
            selected_pages[n_sel++] = p;
            if (p != best_page) {
                size_t start = p * page_size;
                size_t cnt   = meta[p].count;
                for (size_t i = 0; i < cnt; i++) {
                    double d2 = (double)l2_dist2_avx2(query, keys + (start + i) * dim, dim);
                    double s  = -0.5 * beta * d2;
                    if (s > m_best) m_best = s;
                }
            }
        }
    }

    /* Tight second pass filter using tightened m_best + 1-pass thermodynamics */
    size_t n_final = 0;
    double W = 0.0, sum_dE = 0.0, sum_dE2 = 0.0;
    for (size_t idx = 0; idx < n_sel; idx++) {
        size_t p = selected_pages[idx];
        if (page_ub[p] < m_best - (double)delta_cut) continue;
        selected_pages[n_final++] = p;

        if (thermo_out) {
            size_t start = p * page_size;
            size_t cnt   = meta[p].count;
            for (size_t i = 0; i < cnt; i++) {
                double d2 = (double)l2_dist2_avx2(query, keys + (start + i) * dim, dim);
                double s  = -0.5 * beta * d2;
                double dE = m_best - s;
                if (dE < 0.0) dE = 0.0;
                double w  = exp(-dE);
                W        += w;
                sum_dE   += w * dE;
                sum_dE2  += w * dE * dE;
            }
        }
    }

    if (thermo_out) {
        if (W > 0.0) {
            double dE_avg = sum_dE / W;
            double dE2_avg = sum_dE2 / W;
            double cv = dE2_avg - dE_avg * dE_avg;
            if (cv < 0.0) cv = 0.0;
            double S = log(W) + dE_avg;
            double neff = exp(S);
            thermo_out->ln_z              = m_best + log(W);
            thermo_out->entropy_s         = S;
            thermo_out->n_eff             = neff;
            thermo_out->c_v               = cv;
            thermo_out->d_int             = 2.0 * cv;
            thermo_out->is_flat_attention = (neff > 0.25 * (double)n_keys) ? 1 : 0;
        } else {
            memset(thermo_out, 0, sizeof(*thermo_out));
        }
    }

    free(page_ub);
    return n_final;
}
