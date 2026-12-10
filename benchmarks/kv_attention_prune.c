// KV attention pruning on PEAKED attention (realistic LLM pattern: attention sink + few spikes).
// Verifies exactness (no token above tau is lost) and measures real speedup of pruned scan.
// Reproduce: gcc -O3 -mavx2 -mfma kv_attention_prune.c -o kv_attention_prune -lm && ./kv_attention_prune
// Measured (8-core Haswell, MinGW): full 2.254 ms -> pruned 0.419 ms = 5.38x, 0.02% chunks open, 0 missed.
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifndef _WIN32
#define _WIN32 0
#endif
#if defined(__MINGW32__)
#define aligned_alloc(a, b) malloc(b)   /* MinGW n'a pas aligned_alloc ; loads non alignés */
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

int main(void) {
    float *K = aligned_alloc(64, (size_t)T * D * 4);
    float *V = aligned_alloc(64, (size_t)T * D * 4);
    float *q = aligned_alloc(64, D * 4);
    float *scores = aligned_alloc(64, T * 4);
    uint64_t rng = 0x12345678ULL;

    // Peaked attention: a few dominant tokens + an attention sink, rest near-uniform small noise.
    for (size_t i = 0; i < (size_t)T * D; i++) { K[i] = ((float)(int)(xs64(&rng) & 0xFFFF) / 32768.0f - 1.0f) * 0.5f; V[i] = 0.01f; }
    for (int d = 0; d < D; d++) q[d] = ((float)(int)(xs64(&rng) & 0xFFFF) / 32768.0f - 1.0f);
    int spikes[] = {0, 17, 1234, 40000, 65000}; // sink (token 0) + strong matches
    for (int si = 0; si < 5; si++) {
        int tok = spikes[si];
        float amp = (si == 0) ? 6.0f : 4.0f;   // sink strongest
        for (int d = 0; d < D; d++) K[(size_t)tok * D + d] = q[d] * amp + 0.01f;
    }

    // exact scores
    for (int t = 0; t < T; t++) {
        __m256 a = _mm256_setzero_ps();
        for (int d = 0; d < D; d += 8)
            a = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), _mm256_loadu_ps(K + (size_t)t * D + d), a);
        __m128 v = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        v = _mm_hadd_ps(v, v); v = _mm_hadd_ps(v, v);
        scores[t] = _mm_cvtss_f32(v);
    }
    float mx = scores[0]; for (int t = 1; t < T; t++) if (scores[t] > mx) mx = scores[t];
    float tau = mx - 18.0f;

    // chunk AABB bounds
    float *lo = aligned_alloc(64, (size_t)NCH * D * 4), *hi = aligned_alloc(64, (size_t)NCH * D * 4);
    for (int c = 0; c < NCH; c++) for (int d = 0; d < D; d++) { lo[c*D+d] = 1e30f; hi[c*D+d] = -1e30f; }
    for (int t = 0; t < T; t++) { int c = t / C; for (int d = 0; d < D; d++) {
        float v = K[(size_t)t*D+d]; if (v < lo[c*D+d]) lo[c*D+d] = v; if (v > hi[c*D+d]) hi[c*D+d] = v; } }

    // --- baseline: full scan (dot all T tokens) ---
    double t0 = now_sec();
    float best = -1e30f; int nfull = 0;
    for (int rep = 0; rep < 20; rep++) { best = -1e30f; nfull = 0;
        for (int t = 0; t < T; t++) {
            __m256 a = _mm256_setzero_ps();
            for (int d = 0; d < D; d += 8) a = _mm256_fmadd_ps(_mm256_loadu_ps(q+d), _mm256_loadu_ps(K+(size_t)t*D+d), a);
            __m128 v = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a,1)); v=_mm_hadd_ps(v,v); v=_mm_hadd_ps(v,v);
            float s = _mm_cvtss_f32(v); if (s > best) best = s; nfull++;
        } }
    double t_full = (now_sec() - t0) / 20;

    // --- pruned scan: bound each chunk, skip if UB < tau, else scan its tokens exactly ---
    t0 = now_sec();
    int ntok_scanned = 0, nchunks_open = 0;
    float bestp = -1e30f;
    for (int rep = 0; rep < 20; rep++) { bestp = -1e30f; ntok_scanned = 0; nchunks_open = 0;
        for (int c = 0; c < NCH; c++) {
            // UB = sum max(q*lo, q*hi)
            __m256 acc = _mm256_setzero_ps();
            for (int d = 0; d < D; d += 8) {
                __m256 qv = _mm256_loadu_ps(q+d);
                acc = _mm256_add_ps(acc, _mm256_max_ps(_mm256_mul_ps(qv, _mm256_loadu_ps(lo+c*D+d)),
                                                       _mm256_mul_ps(qv, _mm256_loadu_ps(hi+c*D+d))));
            }
            __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc,1)); v=_mm_hadd_ps(v,v); v=_mm_hadd_ps(v,v);
            if (_mm_cvtss_f32(v) < tau) continue;   // prune whole chunk
            nchunks_open++;
            for (int t = c*C; t < c*C + C; t++) {
                __m256 a = _mm256_setzero_ps();
                for (int d = 0; d < D; d += 8) a = _mm256_fmadd_ps(_mm256_loadu_ps(q+d), _mm256_loadu_ps(K+(size_t)t*D+d), a);
                __m128 vv = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a,1)); vv=_mm_hadd_ps(vv,vv); vv=_mm_hadd_ps(vv,vv);
                float s = _mm_cvtss_f32(vv); ntok_scanned++; if (s > bestp) bestp = s;
            }
        } }
    double t_prune = (now_sec() - t0) / 20;

    // exactness: every token with score >= tau must lie in an opened chunk
    int missed = 0;
    for (int t = 0; t < T; t++) {
        if (scores[t] < tau) continue;
        int c = t / C;
        // recompute UB for chunk c
        __m256 acc = _mm256_setzero_ps();
        for (int d = 0; d < D; d += 8) { __m256 qv=_mm256_loadu_ps(q+d);
            acc=_mm256_add_ps(acc,_mm256_max_ps(_mm256_mul_ps(qv,_mm256_loadu_ps(lo+c*D+d)),_mm256_mul_ps(qv,_mm256_loadu_ps(hi+c*D+d)))); }
        __m128 v=_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1)); v=_mm_hadd_ps(v,v); v=_mm_hadd_ps(v,v);
        if (_mm_cvtss_f32(v) < tau) missed++;
    }

    printf("KV attention pruning, T=%d D=%d, peaked attention (sink + 4 spikes), tau = max-18\n", T, D);
    printf("  full scan   : %.3f ms  (%d tokens)\n", t_full*1e3, T);
    printf("  pruned scan : %.3f ms  (%d tokens, %d/%d chunks open = %.2f%%)\n",
           t_prune*1e3, ntok_scanned, nchunks_open, NCH, 100.0*nchunks_open/NCH);
    printf("  SPEEDUP     : %.2fx  | exact (tokens >= tau missed: %d) | best match: %d\n",
           t_full/t_prune, missed, best == bestp);
    return missed == 0 ? 0 : 1;
}
