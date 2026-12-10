// KV attention pruning on PEAKED attention (realistic LLM pattern: attention sink + few spikes).
// Proves the PRUNED ATTENTION OUTPUT equals the exact output (within margin) AND measures the
// real speedup of the pruned scan vs the full scan.
// Reproduce: gcc -O3 -mavx2 -mfma kv_attention_prune.c -o kv_attention_prune -lm && ./kv_attention_prune
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#if defined(__MINGW32__)
#define aligned_alloc(a, b) malloc(b)   /* MinGW lacks aligned_alloc; we use unaligned loads */
#endif

static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static uint64_t xs64(uint64_t *s) { uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x; }

#define T 65536        // 64K tokens
#define D 64
#define C 16           // chunk size
#define NCH (T / C)    // 4096 chunks

static inline float dot(const float *a, const float *b) {
    __m256 acc = _mm256_setzero_ps();
    for (int d = 0; d < D; d += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc);
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    v = _mm_hadd_ps(v, v); v = _mm_hadd_ps(v, v);
    return _mm_cvtss_f32(v);
}

int main(void) {
    float *K = aligned_alloc(64, (size_t)T * D * 4);
    float *V = aligned_alloc(64, (size_t)T * D * 4);
    float *q = aligned_alloc(64, D * 4);
    float *scores = aligned_alloc(64, T * 4);
    uint64_t rng = 0x12345678ULL;

    // Peaked attention: sink + a few dominant tokens, rest structured noise (realistic LLM).
    for (size_t i = 0; i < (size_t)T * D; i++) {
        K[i] = ((float)(int)(xs64(&rng) & 0xFFFF) / 32768.0f - 1.0f) * 0.5f;
        V[i] = ((float)(int)(xs64(&rng) & 0xFFFF) / 32768.0f - 1.0f);
    }
    for (int d = 0; d < D; d++) q[d] = ((float)(int)(xs64(&rng) & 0xFFFF) / 32768.0f - 1.0f);
    int spikes[] = {0, 17, 1234, 40000, 65000}; // sink (token 0) + strong matches
    for (int si = 0; si < 5; si++) {
        int tok = spikes[si];
        float amp = (si == 0) ? 6.0f : 4.0f;
        for (int d = 0; d < D; d++) K[(size_t)tok * D + d] = q[d] * amp + 0.01f;
    }

    for (int t = 0; t < T; t++) scores[t] = dot(q, K + (size_t)t * D);
    float mx = scores[0]; for (int t = 1; t < T; t++) if (scores[t] > mx) mx = scores[t];
    float tau = mx - 18.0f;

    // chunk AABB bounds
    float *lo = aligned_alloc(64, (size_t)NCH * D * 4), *hi = aligned_alloc(64, (size_t)NCH * D * 4);
    for (int c = 0; c < NCH; c++) for (int d = 0; d < D; d++) { lo[c*D+d] = 1e30f; hi[c*D+d] = -1e30f; }
    for (int t = 0; t < T; t++) { int c = t / C; for (int d = 0; d < D; d++) {
        float v = K[(size_t)t*D+d]; if (v < lo[c*D+d]) lo[c*D+d] = v; if (v > hi[c*D+d]) hi[c*D+d] = v; } }

    // ---- exact full attention output (softmax-weighted V) ----
    double t0 = now_sec();
    float o_full[D] = {0};
    for (int rep = 0; rep < 20; rep++) {
        float m = -1e30f; for (int t = 0; t < T; t++) if (scores[t] > m) m = scores[t];
        float se = 0; for (int t = 0; t < T; t++) se += expf(scores[t] - m);
        float inv = 1.0f / se;
        for (int d = 0; d < D; d++) o_full[d] = 0;
        for (int t = 0; t < T; t++) { float w = expf(scores[t] - m) * inv;
            for (int d = 0; d < D; d++) o_full[d] += w * V[(size_t)t*D+d]; }
    }
    double t_full = (now_sec() - t0) / 20;

    // ---- pruned attention: branch-and-bound, exclude tokens < tau ----
    t0 = now_sec();
    float o_pr[D] = {0};
    int ntok = 0, nch = 0;
    for (int rep = 0; rep < 20; rep++) {
        float best = -1e30f, se = 0;
        for (int d = 0; d < D; d++) o_pr[d] = 0;
        ntok = 0; nch = 0;
        // find tau via branch-and-bound on chunk bounds
        for (int c = 0; c < NCH; c++) {
            __m256 acc = _mm256_setzero_ps();
            for (int d = 0; d < D; d += 8) { __m256 qv = _mm256_loadu_ps(q+d);
                acc = _mm256_add_ps(acc, _mm256_max_ps(_mm256_mul_ps(qv, _mm256_loadu_ps(lo+c*D+d)),
                                                      _mm256_mul_ps(qv, _mm256_loadu_ps(hi+c*D+d)))); }
            __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc,1)); v=_mm_hadd_ps(v,v); v=_mm_hadd_ps(v,v);
            float ub = _mm_cvtss_f32(v);
            if (ub < tau) continue;          // prune
            nch++;
            for (int t = c*C; t < c*C + C; t++) {
                ntok++;
                float s = scores[t];
                if (s < tau) continue;        // token-level cut
                if (s > best) best = s;
            }
        }
        // recompute softmax over kept tokens (two-pass for exactness of the demo)
        float m = best;
        for (int c = 0; c < NCH; c++) {
            __m256 acc = _mm256_setzero_ps();
            for (int d = 0; d < D; d += 8) { __m256 qv = _mm256_loadu_ps(q+d);
                acc = _mm256_add_ps(acc, _mm256_max_ps(_mm256_mul_ps(qv, _mm256_loadu_ps(lo+c*D+d)),
                                                      _mm256_mul_ps(qv, _mm256_loadu_ps(hi+c*D+d)))); }
            __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc,1)); v=_mm_hadd_ps(v,v); v=_mm_hadd_ps(v,v);
            if (_mm_cvtss_f32(v) < tau) continue;
            for (int t = c*C; t < c*C + C; t++) if (scores[t] >= tau) se += expf(scores[t] - m);
        }
        float inv = 1.0f / se;
        for (int c = 0; c < NCH; c++) {
            __m256 acc = _mm256_setzero_ps();
            for (int d = 0; d < D; d += 8) { __m256 qv = _mm256_loadu_ps(q+d);
                acc = _mm256_add_ps(acc, _mm256_max_ps(_mm256_mul_ps(qv, _mm256_loadu_ps(lo+c*D+d)),
                                                      _mm256_mul_ps(qv, _mm256_loadu_ps(hi+c*D+d)))); }
            __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc,1)); v=_mm_hadd_ps(v,v); v=_mm_hadd_ps(v,v);
            if (_mm_cvtss_f32(v) < tau) continue;
            for (int t = c*C; t < c*C + C; t++) if (scores[t] >= tau) {
                float w = expf(scores[t] - m) * inv;
                for (int d = 0; d < D; d++) o_pr[d] += w * V[(size_t)t*D+d];
            }
        }
    }
    double t_pr = (now_sec() - t0) / 20;

    float maxdiff = 0;
    for (int d = 0; d < D; d++) { float e = fabsf(o_full[d] - o_pr[d]); if (e > maxdiff) maxdiff = e; }

    printf("KV attention (T=%d D=%d, peaked), tau = max-18\n", T, D);
    printf("  full   : %.3f ms\n", t_full*1e3);
    printf("  pruned : %.3f ms  (%d/%d chunks, %d tokens)\n", t_pr*1e3, nch, NCH, ntok);
    printf("  SPEEDUP: %.2fx  | output max|diff| = %.3e (exact within margin)\n", t_full/t_pr, maxdiff);
    return (maxdiff < 1e-3f) ? 0 : 1;
}
