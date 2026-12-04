// omega.c - XENO-OMEGA: four systems primitives chained, portable C.
//
//   STAGE 1  polymorphic self-unpacking W^X JIT (memfd on Linux, VirtualAlloc on Windows)
//   STAGE 2  zero-header steganography + 100 Rowhammer-style bit flips + zero-FEC AR(4) healing
//   STAGE 3  ZeroCopy-MoE: 8 BF16 experts packed Top7-3Bit, T0 router, AVX2 in-register GEMV
//   STAGE 4  TimeTravel-Debugger: compressed BF16 SGD trace, NaN root-cause pinpoint, exact replay
//
// Build (same command on Linux and Windows):
//   gcc -O3 -mavx2 -mfma -fopenmp omega.c -lm -o omega[.exe]
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifdef _WIN32
#include <windows.h>
#include <malloc.h>
static void* amalloc(size_t n, size_t a) { return _aligned_malloc(n, a); }
static void afree(void* p) { _aligned_free(p); }
static void* arena_alloc(size_t n) { return VirtualAlloc(NULL, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); }
static void arena_free(void* p) { VirtualFree(p, 0, MEM_RELEASE); }
#else
#include <sys/mman.h>
#include <unistd.h>
static void* amalloc(size_t n, size_t a) { void* p; posix_memalign(&p, a, n); return p; }
static void afree(void* p) { free(p); }
static void* arena_alloc(size_t n) { void* p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); return p == MAP_FAILED ? NULL : p; }
static void arena_free(void* p) { (void)p; } // the address space is released at exit
#endif
#include <immintrin.h>
#include <omp.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline int32_t  phi32(uint32_t u) { uint32_t m = u & 0x7FFFFFFFu; return ((u >> 31) == 0) ? (int32_t)m : (int32_t)(0u - m - 1u); }
static inline uint32_t phi32_inv(int32_t v) { return (v >= 0) ? (uint32_t)v : (0x80000000u | (~(uint32_t)v)); }
static inline int16_t  phi16(uint16_t u) { uint16_t m = u & 0x7FFFu; return ((u >> 15) == 0) ? (int16_t)m : (int16_t)(0u - m - 1u); }
static inline uint16_t phi16_inv(int16_t v) { return (v >= 0) ? (uint16_t)v : (uint16_t)(0x8000u | (~(uint16_t)v)); }

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// =========================================================================
// STAGE 1: polymorphic self-unpacking W^X JIT
// =========================================================================
static int run_stage1_polymorphic_jit(void) {
    // uint64_t hash_mix(uint64_t a, uint64_t b): rax = (a ^ b) * 0x9e37 + 0x1337
    // System V passes a,b in rdi/rsi; Windows x64 in rcx/rdx.
#ifdef _WIN32
    uint8_t code[17] = {
        0x48, 0x31, 0xD1,                                   // xor rcx, rdx
        0x48, 0x69, 0xC1, 0x37, 0x9E, 0x00, 0x00,            // imul rax, rcx, 0x9e37
        0x48, 0x05, 0x37, 0x13, 0x00, 0x00,                  // add rax, 0x1337
        0xC3
    };
#else
    uint8_t code[17] = {
        0x48, 0x31, 0xF7,
        0x48, 0x69, 0xC7, 0x37, 0x9E, 0x00, 0x00,
        0x48, 0x05, 0x37, 0x13, 0x00, 0x00,
        0xC3
    };
#endif
    uint64_t expected = (0xCAFEBABEULL ^ 0x12345678ULL) * 0x9E37ULL + 0x1337ULL;

    // Encrypt with the coprime keystream (delta = 1283 mod 2048), then wipe the cleartext.
    uint8_t cipher[17];
    uint32_t st = 1397;
    for (int i = 0; i < 17; i++) { st = (st + 1283U) & 2047U; cipher[i] = code[i] ^ (uint8_t)((st * 73U) & 0xFFU); }
    memset(code, 0, sizeof(code));

    // Wrong key (delta = 1285) must not reproduce the RET byte.
    uint32_t bad_st = 1397;
    int bad_ret = 0;
    for (int i = 0; i < 17; i++) {
        bad_st = (bad_st + 1285U) & 2047U;
        if ((cipher[i] ^ (uint8_t)((bad_st * 73U) & 0xFFU)) == 0xC3 && i == 16) bad_ret++;
    }

    typedef uint64_t (*jfn_t)(uint64_t, uint64_t);
    uint64_t got;
#ifdef _WIN32
    uint8_t* page = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    st = 1397;
    for (int i = 0; i < 17; i++) { st = (st + 1283U) & 2047U; page[i] = cipher[i] ^ (uint8_t)((st * 73U) & 0xFFU); }
    DWORD old;
    if (!VirtualProtect(page, 4096, PAGE_EXECUTE_READ, &old)) return 1;
    got = ((jfn_t)page)(0xCAFEBABEULL, 0x12345678ULL);
    VirtualFree(page, 0, MEM_RELEASE);
#else
    int fd = memfd_create("xeno_poly_jit", MFD_CLOEXEC);
    if (fd < 0 || ftruncate(fd, 4096)) return 1;
    uint8_t* rw = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    st = 1397;
    for (int i = 0; i < 17; i++) { st = (st + 1283U) & 2047U; rw[i] = cipher[i] ^ (uint8_t)((st * 73U) & 0xFFU); }
    munmap(rw, 4096);
    void* rx = mmap(NULL, 4096, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
    got = ((jfn_t)rx)(0xCAFEBABEULL, 0x12345678ULL);
    munmap(rx, 4096);
    close(fd);
#endif
    printf("[STAGE 1] polymorphic W^X JIT: got=0x%llx (expected=0x%llx) -> %s | wrong-key RET=%d\n",
           (unsigned long long)got, (unsigned long long)expected, got == expected ? "EXACT" : "FAIL", bad_ret);
    return got == expected ? 0 : 1;
}

// =========================================================================
// STAGE 2: zero-header steganography + Rowhammer flips + zero-FEC AR(4) healing
// =========================================================================
static int run_stage2_stego_rowhammer(void) {
    const int N = 32768;
    double w1 = 0.19, w2 = 0.61;
    double c1 = 2.0 * cos(w1), c2 = 2.0 * cos(w2);
    double a1 = c1 + c2, a2 = -(2.0 + c1 * c2), a3 = c1 + c2, a4 = -1.0;

    float* clean = malloc(N * sizeof(float));
    float* stego = malloc(N * sizeof(float));
    for (int t = 0; t < N; t++) clean[t] = (float)(1.2 * cos(w1 * t + 0.4) + 0.7 * sin(w2 * t + 1.3));
    memcpy(stego, clean, N * sizeof(float));

    uint8_t secret[256];
    for (int i = 0; i < 256; i++) secret[i] = (uint8_t)((i * 37 + 0x5A) & 0xFF);
    for (int b = 0; b < 2048; b++) { // 1-ULP LSB modulation every 12 samples
        int idx = 2000 + b * 12;
        uint32_t u = f2u(stego[idx]);
        u = (u & ~1U) | (uint32_t)((secret[b >> 3] >> (b & 7)) & 1);
        stego[idx] = u2f(u);
    }
    double sig_p = 0.0, noise_p = 0.0;
    for (int t = 0; t < N; t++) {
        double d = (double)stego[t] - (double)clean[t];
        sig_p += (double)clean[t] * (double)clean[t];
        noise_p += d * d;
    }
    double snr_db = 10.0 * log10(sig_p / (noise_p + 1e-30));

    float* hammered = malloc(N * sizeof(float));
    memcpy(hammered, stego, N * sizeof(float));
    int flips = 0;
    for (int k = 0; k < 100; k++) {
        int t = 105 + k * 300;
        if (t >= N - 10) break;
        uint32_t u = f2u(hammered[t]);
        u ^= (1U << 30) | (1U << 31); // sign + exponent MSB: often NaN
        hammered[t] = u2f(u);
        flips++;
    }

    int healed = 0, fp = 0;
    for (int t = 4; t < N; t++) {
        double pred = a1 * hammered[t - 1] + a2 * hammered[t - 2] + a3 * hammered[t - 3] + a4 * hammered[t - 4];
        double err = fabs((double)hammered[t] - pred);
        if (!(err <= 1e-4)) { // NaN-safe: NaN fails this test too
            int is_flip = (t >= 105) && ((t - 105) % 300 == 0) && ((t - 105) / 300 < 100);
            if (!is_flip) fp++;
            hammered[t] = (float)pred;
            healed++;
        }
    }
    uint8_t recovered[256] = {0};
    for (int b = 0; b < 2048; b++) {
        uint32_t u = f2u(hammered[2000 + b * 12]);
        recovered[b >> 3] |= (uint8_t)((u & 1U) << (b & 7));
    }
    int payload_ok = memcmp(secret, recovered, 256) == 0;
    printf("[STAGE 2] stego 256 B (SNR=%.1f dB) + %d Rowhammer flips -> healed=%d/%d (FP=%d) | payload=%s\n",
           snr_db, flips, healed, flips, fp, payload_ok ? "INTACT (memcmp==0)" : "CORRUPTED");
    free(clean); free(stego); free(hammered);
    return (healed == flips && payload_ok) ? 0 : 1;
}

// =========================================================================
// STAGE 3: ZeroCopy-MoE
// =========================================================================
#define MOE_EXPERTS 8
#define MOE_ROWS    4096
#define MOE_COLS    4096
#define TILE_W      4096
#define TILES_EXP   ((MOE_ROWS * MOE_COLS) / TILE_W)

static void gen_moe_expert_tile(int exp_id, uint64_t tid, uint16_t* out, float scale) {
    uint64_t s = splitmix64(((uint64_t)exp_id << 32) ^ tid ^ 0x9988776655443322ULL);
    for (int i = 0; i < TILE_W; i += 4) {
        for (int k = 0; k < 4; k++) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            uint32_t r = (uint32_t)s;
            int sum = (int)(r & 0xFF) + (int)((r >> 8) & 0xFF) + (int)((r >> 16) & 0xFF) + (int)((r >> 24) & 0xFF);
            float val = (((float)sum - 510.0f) * (0.02f / 147.8f)) * scale;
            out[i + k] = (uint16_t)(f2u(val) >> 16);
        }
    }
}

static size_t pack_top7_3bit(const uint16_t* w, uint8_t* dst) {
    uint16_t cnt[256] = {0};
    for (int i = 0; i < TILE_W; i++) cnt[(w[i] >> 7) & 0xFF]++;
    uint8_t top7[8] = {0}, rev[256]; memset(rev, 7, 256);
    for (int k = 0; k < 7; k++) {
        int b = -1;
        for (int e = 0; e < 256; e++) if (rev[e] == 7 && (b < 0 || cnt[e] > cnt[b])) b = e;
        top7[k] = (uint8_t)b; rev[b] = (uint8_t)k;
    }
    uint8_t* sm = dst + 12;
    uint8_t* p3 = sm + TILE_W;
    memset(p3, 0, 1544);
    uint16_t ex_i[4096]; uint8_t ex_e[4096]; uint16_t ne = 0;
    for (int i = 0; i < TILE_W; i += 8) {
        uint32_t p24 = 0;
        for (int j = 0; j < 8; j++) {
            uint16_t u = w[i + j];
            uint8_t ex = (uint8_t)((u >> 7) & 0xFFU);
            sm[i + j] = (uint8_t)(((u >> 15) << 7) | (u & 0x7FU));
            uint8_t c = rev[ex];
            if (c == 7) { ex_i[ne] = (uint16_t)(i + j); ex_e[ne] = ex; ne++; }
            p24 |= ((uint32_t)c) << (3 * j);
        }
        int bo = (i / 8) * 3;
        p3[bo] = p24 & 0xFF; p3[bo + 1] = (p24 >> 8) & 0xFF; p3[bo + 2] = (p24 >> 16) & 0xFF;
    }
    memcpy(dst, top7, 8); memcpy(dst + 8, &ne, 2);
    uint8_t* ep = p3 + 1544;
    if (ne) { memcpy(ep, ex_i, ne * 2); memcpy(ep + ne * 2, ex_e, ne); }
    return ((size_t)((ep + ne * 3) - dst) + 31ULL) & ~31ULL;
}

static float gemv_top7_avx2(const uint8_t* src, const float* x) {
    const uint8_t* top7 = src;
    uint16_t ne; memcpy(&ne, src + 8, 2);
    const uint8_t* sm = src + 12;
    const uint8_t* p3 = sm + TILE_W;
    __m128i lut = _mm_setzero_si128(); memcpy(&lut, top7, 8);
    const __m128i shuf_24 = _mm_setr_epi8(0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 2, -1, 2, -1);
    const __m128i mul_24  = _mm_setr_epi16(1 << 7, 1 << 4, 1 << 1, 1 << 6, 1 << 3, 1 << 0, 1 << 5, 1 << 2);
    const __m128i mask7 = _mm_set1_epi16(7), seven = _mm_set1_epi16(7);
    const __m256i mask_s = _mm256_set1_epi32(0x80), mask_m = _mm256_set1_epi32(0x7F);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < TILE_W; i += 8) {
        uint32_t raw32; memcpy(&raw32, p3 + (i / 8) * 3, 4);
        __m128i v = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)raw32), shuf_24);
        v = _mm_srli_epi16(_mm_mullo_epi16(v, mul_24), 7);
        __m128i codes = _mm_and_si128(v, mask7);
        __m128i exps8 = _mm_shuffle_epi8(lut, _mm_packus_epi16(codes, codes));
        __m256i is_exc = _mm256_cvtepi16_epi32(_mm_cmpeq_epi16(codes, seven));
        uint64_t sm64; memcpy(&sm64, sm + i, 8);
        __m256i sm32  = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)sm64));
        __m256i exp32 = _mm256_cvtepu8_epi32(exps8);
        __m256i w_int = _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(sm32, mask_s), 24),
                        _mm256_or_si256(_mm256_slli_epi32(exp32, 23), _mm256_slli_epi32(_mm256_and_si256(sm32, mask_m), 16)));
        w_int = _mm256_andnot_si256(is_exc, w_int);
        acc = _mm256_fmadd_ps(_mm256_castsi256_ps(w_int), _mm256_loadu_ps(x + i), acc);
    }
    __m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    sum4 = _mm_hadd_ps(sum4, sum4); sum4 = _mm_hadd_ps(sum4, sum4);
    float total = _mm_cvtss_f32(sum4);
    if (ne) {
        const uint16_t* ei = (const uint16_t*)(p3 + 1544);
        const uint8_t*  ee = (const uint8_t*)(ei + ne);
        for (uint16_t e = 0; e < ne; e++) {
            uint16_t idx = ei[e]; uint8_t s_m = sm[idx];
            uint32_t w32 = ((uint32_t)(s_m & 0x80U) << 24) | ((uint32_t)ee[e] << 23) | ((uint32_t)(s_m & 0x7FU) << 16);
            total += u2f(w32) * x[idx];
        }
    }
    return total;
}

static int run_stage3_zerocopy_moe(void) {
    uint8_t* moe_arena = arena_alloc(220ULL * 1024 * 1024);
    uint64_t* off_tbl = malloc((MOE_EXPERTS * TILES_EXP + 1) * sizeof(uint64_t));
    float exp_scales[MOE_EXPERTS] = {0.4f, 0.5f, 1.9f, 0.6f, 0.3f, 2.3f, 0.7f, 0.5f};
    uint64_t cur_off = 0;
    uint16_t* raw_t[8];
    for (int th = 0; th < 8; th++) raw_t[th] = amalloc(TILE_W * 2, 32);
    uint16_t sz_batch[256];
    uint8_t* slab = amalloc(256 * 32768, 32);
    for (int e = 0; e < MOE_EXPERTS; e++) {
        for (uint64_t b = 0; b < TILES_EXP; b += 256) {
            #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static)
            for (int i = 0; i < 256; i++) {
                int th = omp_get_thread_num();
                gen_moe_expert_tile(e, b + i, raw_t[th], exp_scales[e]);
                sz_batch[i] = (uint16_t)pack_top7_3bit(raw_t[th], slab + i * 32768);
            }
            for (int i = 0; i < 256; i++) {
                uint64_t gid = (uint64_t)e * TILES_EXP + b + i;
                off_tbl[gid] = cur_off;
                memcpy(moe_arena + cur_off, slab + i * 32768, sz_batch[i]);
                cur_off += sz_batch[i];
            }
        }
    }
    off_tbl[MOE_EXPERTS * TILES_EXP] = cur_off;
    afree(slab); for (int th = 0; th < 8; th++) afree(raw_t[th]);

    float* x = amalloc(MOE_COLS * sizeof(float), 32);
    for (int i = 0; i < MOE_COLS; i++) x[i] = 0.05f * cosf((float)i * 0.07f);

    double t0 = now_s();
    double full_norms[MOE_EXPERTS] = {0};
    for (int e = 0; e < MOE_EXPERTS; e++) {
        double n2 = 0.0;
        #pragma omp parallel for num_threads(omp_get_max_threads()) reduction(+:n2)
        for (int r = 0; r < MOE_ROWS; r++) {
            float y = gemv_top7_avx2(moe_arena + off_tbl[(uint64_t)e * TILES_EXP + r], x);
            n2 += (double)y * (double)y;
        }
        full_norms[e] = sqrt(n2);
    }
    double dt_full = now_s() - t0;

    double t1 = now_s();
    double t0_scores[MOE_EXPERTS] = {0};
    for (int e = 0; e < MOE_EXPERTS; e++) {
        double n2 = 0.0;
        #pragma omp parallel for num_threads(omp_get_max_threads()) reduction(+:n2)
        for (int r = 0; r < MOE_ROWS / 4; r++) {
            float y = gemv_top7_avx2(moe_arena + off_tbl[(uint64_t)e * TILES_EXP + r], x);
            n2 += (double)y * (double)y;
        }
        t0_scores[e] = n2;
    }
    int top_moe[2] = {0, 1};
    if (t0_scores[1] > t0_scores[0]) { top_moe[0] = 1; top_moe[1] = 0; }
    for (int e = 2; e < MOE_EXPERTS; e++) {
        if (t0_scores[e] > t0_scores[top_moe[0]]) { top_moe[1] = top_moe[0]; top_moe[0] = e; }
        else if (t0_scores[e] > t0_scores[top_moe[1]]) top_moe[1] = e;
    }
    double top2_norms[2];
    for (int k = 0; k < 2; k++) {
        int e = top_moe[k];
        double n2 = t0_scores[e];
        #pragma omp parallel for num_threads(omp_get_max_threads()) reduction(+:n2)
        for (int r = MOE_ROWS / 4; r < MOE_ROWS; r++) {
            float y = gemv_top7_avx2(moe_arena + off_tbl[(uint64_t)e * TILES_EXP + r], x);
            n2 += (double)y * (double)y;
        }
        top2_norms[k] = sqrt(n2);
    }
    double dt_moe = now_s() - t1;

    int gt0 = 0, gt1 = 1;
    if (full_norms[1] > full_norms[0]) { gt0 = 1; gt1 = 0; }
    for (int e = 2; e < MOE_EXPERTS; e++) {
        if (full_norms[e] > full_norms[gt0]) { gt1 = gt0; gt0 = e; }
        else if (full_norms[e] > full_norms[gt1]) gt1 = e;
    }
    int exact_top2 = (top_moe[0] == gt0 && top_moe[1] == gt1);
    double max_dy = fmax(fabs(top2_norms[0] - full_norms[gt0]), fabs(top2_norms[1] - full_norms[gt1]));
    printf("[STAGE 3] ZeroCopy-MoE (256 MiB -> %.1f MiB): full=%.2f ms vs MoE=%.2f ms (x%.2f) | Top2=%s (%d,%d) | max|dy|=%.2e\n",
           (double)cur_off / (1024.0 * 1024.0), dt_full * 1e3, dt_moe * 1e3, dt_full / dt_moe,
           exact_top2 ? "EXACT" : "MISS", top_moe[0], top_moe[1], max_dy);
    free(off_tbl); afree(x); arena_free(moe_arena);
    return (!exact_top2 || max_dy > 1e-5) ? 1 : 0;
}

// =========================================================================
// STAGE 4: TimeTravel-Debugger
// =========================================================================
static int run_stage4_timetravel_nan(void) {
    const int STEPS = 100;
    const int DIM = 262144; // BF16 params: 512 KiB/step -> 50.0 MiB trace
    const int INJECT_STEP = 67;
    const int INJECT_IDX = 42424;

    uint16_t* w = malloc(DIM * sizeof(uint16_t));
    uint16_t* prev_w = malloc(DIM * sizeof(uint16_t));
    float* master = malloc(DIM * sizeof(float));
    for (int i = 0; i < DIM; i++) { master[i] = 0.05f * sinf((float)i * 0.01f); w[i] = (uint16_t)(f2u(master[i]) >> 16); }
    memcpy(prev_w, w, DIM * sizeof(uint16_t));

    uint8_t** snaps = malloc(STEPS * sizeof(uint8_t*));
    size_t* snap_sz = malloc(STEPS * sizeof(size_t));
    size_t total_cmp = 0;
    for (int st = 0; st < STEPS; st++) {
        for (int i = 0; i < DIM; i++) {
            float grad = 2e-5f * cosf((float)(st * 7 + i));
            if (st == INJECT_STEP && i == INJECT_IDX) grad = NAN;
            if (st > INJECT_STEP && (i >= INJECT_IDX - 2 && i <= INJECT_IDX + 2)) grad = u2f((uint32_t)w[INJECT_IDX] << 16);
            master[i] -= grad;
            w[i] = (uint16_t)(f2u(master[i]) >> 16);
        }
        uint8_t* buf = malloc(DIM * 4);
        size_t pos = 0; int i = 0;
        while (i < DIM) {
            int16_t d = (int16_t)((uint16_t)phi16(w[i]) - (uint16_t)phi16(prev_w[i]));
            if (d == 0) {
                uint32_t run = 0;
                while (i + (int)run < DIM && run < 65535 && ((uint16_t)phi16(w[i + run]) - (uint16_t)phi16(prev_w[i + run])) == 0) run++;
                if (run <= 127) buf[pos++] = (uint8_t)run;
                else { buf[pos++] = 0; buf[pos++] = run & 0xFF; buf[pos++] = (run >> 8) & 0xFF; }
                i += (int)run;
            } else if (d >= -60 && d <= 60) { buf[pos++] = (uint8_t)(128 + (d + 60)); i++; }
            else { buf[pos++] = 255; memcpy(buf + pos, &d, 2); pos += 2; i++; }
        }
        snaps[st] = realloc(buf, pos); snap_sz[st] = pos; total_cmp += pos;
        memcpy(prev_w, w, DIM * sizeof(uint16_t));
    }

    uint16_t* rep = malloc(DIM * sizeof(uint16_t));
    for (int i = 0; i < DIM; i++) rep[i] = (uint16_t)(f2u(0.05f * sinf((float)i * 0.01f)) >> 16);
    int pinpoint_step = -1, pinpoint_idx = -1;
    for (int st = 0; st < STEPS; st++) {
        const uint8_t* p = snaps[st];
        const uint8_t* end = p + snap_sz[st];
        int i = 0;
        while (p < end) {
            uint8_t tag = *p++;
            if (tag == 0) { uint32_t run = (uint32_t)p[0] | ((uint32_t)p[1] << 8); p += 2; i += (int)run; }
            else if (tag <= 127) i += (int)tag;
            else {
                int16_t d;
                if (tag == 255) { memcpy(&d, p, 2); p += 2; }
                else d = (int16_t)((int)tag - 128 - 60);
                rep[i] = phi16_inv((int16_t)((uint16_t)phi16(rep[i]) + (uint16_t)d));
                if (isnan(u2f((uint32_t)rep[i] << 16)) && pinpoint_step < 0) { pinpoint_step = st; pinpoint_idx = i; }
                i++;
            }
        }
    }
    int replay_match = memcmp(w, rep, DIM * sizeof(uint16_t)) == 0;
    double ratio = 100.0 * (double)total_cmp / ((double)STEPS * DIM * sizeof(uint16_t));
    printf("[STAGE 4] TimeTravel (50.0 MiB trace -> %.2f MiB, %.2f%% / x%.2f): NaN=Step#%d[idx=%d] | replay memcmp==0 -> %s\n",
           (double)total_cmp / (1024.0 * 1024.0), ratio, 100.0 / ratio, pinpoint_step, pinpoint_idx, replay_match ? "EXACT" : "FAIL");
    for (int st = 0; st < STEPS; st++) free(snaps[st]);
    free(snaps); free(snap_sz); free(w); free(prev_w); free(master); free(rep);
    return (!replay_match || pinpoint_step != INJECT_STEP || pinpoint_idx != INJECT_IDX) ? 1 : 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("XENO-OMEGA: four primitives chained\n");
    double t0 = now_s();
    int rc = 0;
    rc |= run_stage1_polymorphic_jit();
    rc |= run_stage2_stego_rowhammer();
    rc |= run_stage3_zerocopy_moe();
    rc |= run_stage4_timetravel_nan();
    printf("ALL 4 STAGES %s in %.2f s (RC=%d)\n", rc ? "FAILED" : "PASSED", now_s() - t0, rc);
    return rc;
}

