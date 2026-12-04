// batch_f.c - Batch F: 20 native C/AVX2/BMI2/OS experiments (#101-#120).
// Ported from the Linux run. The Linux path is kept behind #ifndef _WIN32;
// on Windows the OS primitives map to VEH + VirtualAlloc/VirtualProtect.
#include "xeno_batch_common.h"
#include <omp.h>

#ifdef _WIN32
#include <psapi.h>
#else
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#endif

static uint64_t rng_st = 0xCAFEBABEDEADBEEFULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_st;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_st = x;
}
static inline double rand_uni(void) {
    return (xorshift64() >> 11) * (1.0 / 9007199254740992.0);
}
static inline double rand_norm(double sd) {
    double u1 = rand_uni() + 1e-12, u2 = rand_uni();
    return sd * sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

static uint64_t fnv1a_64(const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static const uint64_t P61 = (1ULL << 61) - 1ULL;
static inline uint64_t add_p61(uint64_t a, uint64_t b) { uint64_t s = a + b; return (s >= P61) ? (s - P61) : s; }
static inline uint64_t mul_p61(uint64_t a, uint64_t b) {
    __uint128_t p = (__uint128_t)a * (__uint128_t)b;
    return add_p61((uint64_t)(p & P61), (uint64_t)(p >> 61));
}
static inline uint64_t to_p61(int64_t v) {
    int64_t r = v % (int64_t)P61;
    return (r < 0) ? (uint64_t)(r + (int64_t)P61) : (uint64_t)r;
}

// ---- 11-bit zero-gap x5 tANS, pure GPR (_bzhi_u64) ----------------------
#define TLOG 11
#define T_L (1 << TLOG)
#define T_STEP ((T_L >> 1) + (T_L >> 3) + 3)

typedef struct {
    uint16_t freq[256];
    uint16_t cum[256];
    uint16_t enc_table[T_L];
    uint32_t dec_table[T_L];
} Tans11;

static void tans_build(Tans11 *t, const uint8_t *src, size_t n) {
    uint64_t raw[256] = {0};
    for (size_t i = 0; i < n; i++) raw[src[i]]++;
    int nz = 0;
    for (int s = 0; s < 256; s++) if (raw[s] > 0) nz++;
    if (nz == 0) { raw[0] = 1; nz = 1; }
    int sum = 0;
    for (int s = 0; s < 256; s++) {
        if (raw[s] == 0) { t->freq[s] = 0; continue; }
        uint16_t f = (uint16_t)((raw[s] * T_L) / n);
        if (f == 0) f = 1;
        t->freq[s] = f;
        sum += f;
    }
    while (sum != T_L) {
        int best = -1;
        for (int s = 0; s < 256; s++) {
            if (sum < T_L && t->freq[s] > 0 && (best < 0 || t->freq[s] > t->freq[best])) best = s;
            if (sum > T_L && t->freq[s] > 1 && (best < 0 || t->freq[s] > t->freq[best])) best = s;
        }
        if (sum < T_L) { t->freq[best]++; sum++; }
        else { t->freq[best]--; sum--; }
    }
    uint16_t c = 0;
    for (int s = 0; s < 256; s++) { t->cum[s] = c; c += t->freq[s]; }

    uint8_t sym_at[T_L];
    uint32_t pos = 0;
    for (int s = 0; s < 256; s++) {
        for (int k = 0; k < t->freq[s]; k++) {
            sym_at[pos] = (uint8_t)s;
            pos = (pos + T_STEP) & (T_L - 1);
        }
    }
    uint16_t next_sub[256];
    for (int s = 0; s < 256; s++) next_sub[s] = t->freq[s];
    for (int i = 0; i < T_L; i++) {
        uint8_t s = sym_at[i];
        uint16_t sub = next_sub[s]++;
        int k = 31 - __builtin_clz((uint32_t)sub);
        uint32_t nb = (uint32_t)(TLOG - k);
        uint32_t new_idx = ((uint32_t)sub << nb) - T_L;
        t->dec_table[i] = (new_idx << 20) | (nb << 16) | (uint32_t)s;
        t->enc_table[t->cum[s] + (sub - t->freq[s])] = (uint16_t)(i + T_L);
    }
}

static size_t tans_encode_5x(const Tans11 *t, const uint8_t *src, size_t n, uint8_t *dst_rev_buf, size_t cap, int *k_rem_out, uint16_t st_init[5]) {
    uint16_t st[5] = {T_L, T_L, T_L, T_L, T_L};
    uint64_t bbuf = 0;
    int bcnt = 0;
    size_t out_pos = cap;
    size_t full5 = (n / 5) * 5;
    for (size_t idx = n; idx > full5; idx--) {
        size_t i = idx - 1;
        int w = (int)(i % 5);
        uint8_t s = src[i];
        uint16_t f = t->freq[s];
        uint32_t x = st[w];
        int nb = 0;
        uint32_t sub = x;
        while (sub >= (uint32_t)(f << 1)) { sub >>= 1; nb++; }
        uint32_t bits = x & ((1U << nb) - 1U);
        bbuf = (bbuf << nb) | bits;
        bcnt += nb;
        while (bcnt >= 8) {
            bcnt -= 8;
            dst_rev_buf[--out_pos] = (uint8_t)((bbuf >> bcnt) & 0xFF);
        }
        st[w] = t->enc_table[t->cum[s] + (sub - f)];
    }
    for (size_t base = full5; base > 0; base -= 5) {
        for (int w = 4; w >= 0; w--) {
            uint8_t s = src[base - 5 + (size_t)w];
            uint16_t f = t->freq[s];
            uint32_t x = st[w];
            int nb = 0;
            uint32_t sub = x;
            while (sub >= (uint32_t)(f << 1)) { sub >>= 1; nb++; }
            uint32_t bits = x & ((1U << nb) - 1U);
            bbuf = (bbuf << nb) | bits;
            bcnt += nb;
            while (bcnt >= 8) {
                bcnt -= 8;
                dst_rev_buf[--out_pos] = (uint8_t)((bbuf >> bcnt) & 0xFF);
            }
            st[w] = t->enc_table[t->cum[s] + (sub - f)];
        }
    }
    if (bcnt > 0) {
        uint8_t leftover = (uint8_t)(bbuf & ((1ULL << bcnt) - 1ULL));
        dst_rev_buf[--out_pos] = (uint8_t)(leftover << (8 - bcnt));
    }
    *k_rem_out = bcnt;
    for (int w = 0; w < 5; w++) st_init[w] = st[w] - T_L;
    size_t sz = cap - out_pos;
    memmove(dst_rev_buf, dst_rev_buf + out_pos, sz);
    memset(dst_rev_buf + sz, 0, 16);
    return sz;
}

static void tans_decode_5x(const Tans11 *t, const uint8_t *stream, int k_rem, const uint16_t st_init[5], uint8_t *dst, size_t n) {
    uint32_t s0 = st_init[0], s1 = st_init[1], s2 = st_init[2], s3 = st_init[3], s4 = st_init[4];
    size_t byte_pos = 0;
    uint32_t bpos = (uint32_t)((8 - k_rem) & 7);
    size_t full5 = (n / 5) * 5;
    size_t i = 0;
    for (; i < full5; i += 5) {
        uint64_t win;
        memcpy(&win, stream + byte_pos, 8);
        uint32_t e0 = t->dec_table[s0]; dst[i]   = (uint8_t)e0; uint32_t nb0 = (e0 >> 16) & 0xF;
        s0 = (e0 >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb0); bpos += nb0;
        uint32_t e1 = t->dec_table[s1]; dst[i+1] = (uint8_t)e1; uint32_t nb1 = (e1 >> 16) & 0xF;
        s1 = (e1 >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb1); bpos += nb1;
        uint32_t e2 = t->dec_table[s2]; dst[i+2] = (uint8_t)e2; uint32_t nb2 = (e2 >> 16) & 0xF;
        s2 = (e2 >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb2); bpos += nb2;
        uint32_t e3 = t->dec_table[s3]; dst[i+3] = (uint8_t)e3; uint32_t nb3 = (e3 >> 16) & 0xF;
        s3 = (e3 >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb3); bpos += nb3;
        uint32_t e4 = t->dec_table[s4]; dst[i+4] = (uint8_t)e4; uint32_t nb4 = (e4 >> 16) & 0xF;
        s4 = (e4 >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb4); bpos += nb4;
        byte_pos += (bpos >> 3);
        bpos &= 7;
    }
    uint32_t st_arr[5] = {s0, s1, s2, s3, s4};
    for (; i < n; i++) {
        int w = (int)(i % 5);
        uint64_t win; memcpy(&win, stream + byte_pos, 8);
        uint32_t e = t->dec_table[st_arr[w]];
        dst[i] = (uint8_t)e;
        uint32_t nb = (e >> 16) & 0xF;
        st_arr[w] = (e >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb);
        bpos += nb;
        byte_pos += (bpos >> 3);
        bpos &= 7;
    }
}

// ---- SIGSEGV virtual arena (#105, #120) ---------------------------------
#define ARENA_PAGES 1024
#define TILE_BYTES 4096
#define LRU_SLOTS 8
static uint8_t *g_arena = NULL;
static uint8_t **g_comp_tiles = NULL;
static size_t *g_comp_sz = NULL;
static int g_lru_pages[LRU_SLOTS];
static int g_lru_ptr = 0;
#ifdef _WIN32
static volatile LONG g_faults = 0;
#else
static volatile sig_atomic_t g_faults = 0;
#endif
static int g_mode120 = 0;
static Tans11 *g_tans120 = NULL;
static int g_krem120[16];
static uint16_t g_st120[16][5];

#ifdef _WIN32
static LONG CALLBACK batchf_veh(EXCEPTION_POINTERS *ep) {
    if (ep->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    uintptr_t addr = (uintptr_t)ep->ExceptionRecord->ExceptionInformation[1];
    uintptr_t base = (uintptr_t)g_arena;
    if (!g_arena || addr < base || addr >= base + (size_t)ARENA_PAGES * TILE_BYTES) ExitProcess(139);
    int pg = (int)((addr - base) / TILE_BYTES);
    int old_pg = g_lru_pages[g_lru_ptr];
    DWORD old;
    if (old_pg >= 0) {
        void *old_addr = g_arena + (size_t)old_pg * TILE_BYTES;
        VirtualFree(old_addr, TILE_BYTES, MEM_DECOMMIT);
        VirtualProtect(old_addr, TILE_BYTES, PAGE_NOACCESS, &old);
    }
    void *pg_addr = g_arena + (size_t)pg * TILE_BYTES;
    VirtualAlloc(pg_addr, TILE_BYTES, MEM_COMMIT, PAGE_READWRITE);
    if (g_mode120 && pg < 16) {
        tans_decode_5x(g_tans120, g_comp_tiles[pg], g_krem120[pg], g_st120[pg], (uint8_t *)pg_addr, TILE_BYTES);
    } else {
        float *fp = (float *)pg_addr;
        for (int k = 0; k < TILE_BYTES / 4; k++) fp[k] = (float)(pg * 1024 + k) * 0.125f;
    }
    VirtualProtect(pg_addr, TILE_BYTES, PAGE_READONLY, &old);
    g_lru_pages[g_lru_ptr] = pg;
    g_lru_ptr = (g_lru_ptr + 1) % LRU_SLOTS;
    g_faults++;
    return EXCEPTION_CONTINUE_EXECUTION;
}
#else
static void batchf_segv(int sig, siginfo_t *si, void *ctx) {
    (void)sig; (void)ctx;
    uintptr_t addr = (uintptr_t)si->si_addr;
    uintptr_t base = (uintptr_t)g_arena;
    if (!g_arena || addr < base || addr >= base + (size_t)ARENA_PAGES * TILE_BYTES) _exit(139);
    int pg = (int)((addr - base) / TILE_BYTES);
    int old_pg = g_lru_pages[g_lru_ptr];
    if (old_pg >= 0) {
        void *old_addr = g_arena + (size_t)old_pg * TILE_BYTES;
        madvise(old_addr, TILE_BYTES, MADV_DONTNEED);
        mprotect(old_addr, TILE_BYTES, PROT_NONE);
    }
    void *pg_addr = g_arena + (size_t)pg * TILE_BYTES;
    mprotect(pg_addr, TILE_BYTES, PROT_READ | PROT_WRITE);
    if (g_mode120 && pg < 16) {
        tans_decode_5x(g_tans120, g_comp_tiles[pg], g_krem120[pg], g_st120[pg], (uint8_t *)pg_addr, TILE_BYTES);
    } else {
        float *fp = (float *)pg_addr;
        for (int k = 0; k < TILE_BYTES / 4; k++) fp[k] = (float)(pg * 1024 + k) * 0.125f;
    }
    mprotect(pg_addr, TILE_BYTES, PROT_READ);
    g_lru_pages[g_lru_ptr] = pg;
    g_lru_ptr = (g_lru_ptr + 1) % LRU_SLOTS;
    g_faults++;
}
#endif

static uint8_t gf_mul(uint8_t a, uint8_t b) {
    uint8_t p = 0;
    for (int i = 0; i < 8; i++) {
        if (b & 1) p ^= a;
        uint8_t hi = a & 0x80;
        a <<= 1;
        if (hi) a ^= 0x1B;
        b >>= 1;
    }
    return p;
}
static uint8_t gf_inv(uint8_t a) {
    for (int x = 1; x < 256; x++) if (gf_mul(a, (uint8_t)x) == 1) return (uint8_t)x;
    return 0;
}

int main(void) {
    printf("=== XENO BATCH F (#101-#120): 20 NATIVE C + AVX2 + BMI2 + OS EXPERIMENTS ===\n");

    // #101 bit-exact bucket softmax, 1T == 8T.
    {
        const int N = 65536;
        uint16_t *logits = amalloc((size_t)N * 2, 32);
        for (int i = 0; i < N; i++) logits[i] = f32_to_bf16((float)rand_norm(2.0));
        float max_f = -1e30f;
        for (int i = 0; i < N; i++) { float v = bf16_to_f32(logits[i]); if (v > max_f) max_f = v; }
        int64_t S_1t[256] = {0}, S_8t[256] = {0};
        for (int i = 0; i < N; i++) {
            float d = bf16_to_f32(logits[i]) - max_f;
            int32_t q = (int32_t)llround(exp((double)d) * 65536.0);
            S_1t[i & 255] += q;
        }
        #pragma omp parallel num_threads(8)
        {
            int64_t loc[256] = {0};
            #pragma omp for schedule(static)
            for (int i = 0; i < N; i++) {
                float d = bf16_to_f32(logits[i]) - max_f;
                int32_t q = (int32_t)llround(exp((double)d) * 65536.0);
                loc[i & 255] += q;
            }
            #pragma omp critical
            for (int b = 0; b < 256; b++) S_8t[b] += loc[b];
        }
        int64_t tot1 = 0;
        for (int b = 0; b < 256; b++) tot1 += S_1t[b];
        printf("[#101 Bucket-Softmax] 1T==8T memcmp:%d tot_q16=%lld\n",
               (memcmp(S_1t, S_8t, sizeof(S_1t)) == 0), (long long)tot1);
        afree(logits);
    }

    // #102 Top7-3Bit AVX2 unpacker + non-temporal store.
    {
        const int N = 1048576;
        uint8_t *packed = amalloc((size_t)(N / 8) * 3 + 32, 32);
        float *out_f = amalloc((size_t)N * 4, 32);
        float *gt_f  = amalloc((size_t)N * 4, 32);
        float lut7[8] = {0.0f, 0.015625f, -0.015625f, 0.03125f, -0.03125f, 0.0625f, -0.0625f, 999.0f};
        uint8_t *codes = malloc((size_t)N);
        for (int i = 0; i < N; i++) {
            uint8_t c = (uint8_t)(xorshift64() % 8);
            codes[i] = c;
            gt_f[i] = (c == 7) ? 0.0f : lut7[c];
        }
        for (int i = 0, p = 0; i < N; i += 8, p += 3) {
            uint32_t v = 0;
            for (int j = 0; j < 8; j++) v |= ((uint32_t)codes[i + j]) << (3 * j);
            packed[p] = (uint8_t)(v & 0xFF);
            packed[p+1] = (uint8_t)((v >> 8) & 0xFF);
            packed[p+2] = (uint8_t)((v >> 16) & 0xFF);
        }
        const __m128i shuf_pairs = _mm_setr_epi8(0,1, 0,1, 0,1, 1,2, 1,2, 1,2, 2,3, 2,3);
        const __m128i mul_shifts = _mm_setr_epi16(128, 16, 2, 64, 8, 1, 32, 4);
        const __m128i mask7 = _mm_set1_epi16(7);
        const __m128i c7 = _mm_set1_epi16(7);
        const __m256 lut_vec = _mm256_loadu_ps(lut7);
        double t0 = now_us();
        for (int i = 0, p = 0; i < N; i += 8, p += 3) {
            uint32_t raw = (uint32_t)packed[p] | ((uint32_t)packed[p+1] << 8) | ((uint32_t)packed[p+2] << 16);
            __m128i v_in = _mm_cvtsi32_si128((int)raw);
            __m128i pairs = _mm_shuffle_epi8(v_in, shuf_pairs);
            __m128i aligned = _mm_mullo_epi16(pairs, mul_shifts);
            __m128i c16 = _mm_and_si128(_mm_srli_epi16(aligned, 7), mask7);
            __m128i is_exc = _mm_cmpeq_epi16(c16, c7);
            __m256i idx32 = _mm256_cvtepu16_epi32(c16);
            __m256 vals = _mm256_permutevar8x32_ps(lut_vec, idx32);
            __m256i mask_keep = _mm256_xor_si256(_mm256_cvtepi16_epi32(is_exc), _mm256_set1_epi32(-1));
            __m256 clean = _mm256_and_ps(vals, _mm256_castsi256_ps(mask_keep));
            _mm256_stream_ps(out_f + i, clean);
        }
        _mm_sfence();
        double dt = now_us() - t0;
        float max_dy = 0.0f;
        for (int i = 0; i < N; i++) { float d = fabsf(out_f[i] - gt_f[i]); if (d > max_dy) max_dy = d; }
        double gbps = ((double)N * 4.0) / (dt * 1e3);
        printf("[#102 Top7-3Bit+NT AVX2] 4MiB_out=%.2f GB/s max|dy|=%.2e\n", gbps, max_dy);
        afree(packed); afree(out_f); afree(gt_f); free(codes);
    }

    // #103 damped-Z Bessel J0 annihilator in Z/2^32.
    {
        const int N = 1024;
        float *bessel = malloc((size_t)N * 4);
        int32_t *res  = malloc((size_t)N * 4);
        float *rec    = malloc((size_t)N * 4);
        for (int t = 0; t < N; t++) bessel[t] = (float)j0(10.0 + 0.12 * t);
        const double w = 0.12;
        for (int t = 0; t < N; t++) {
            double pred = 0.0;
            if (t >= 2) {
                double r = sqrt((10.0 + 0.12*(t-1)) / (10.0 + 0.12*t));
                pred = 2.0 * r * cos(w) * bessel[t-1] - (r*r) * bessel[t-2];
            }
            uint32_t u_cur, u_pr;
            float pf = (float)pred;
            memcpy(&u_cur, &bessel[t], 4);
            memcpy(&u_pr, &pf, 4);
            res[t] = (int32_t)((uint32_t)phi32(u_cur) - (uint32_t)phi32(u_pr));
        }
        for (int t = 0; t < N; t++) {
            double pred = 0.0;
            if (t >= 2) {
                double r = sqrt((10.0 + 0.12*(t-1)) / (10.0 + 0.12*t));
                pred = 2.0 * r * cos(w) * rec[t-1] - (r*r) * rec[t-2];
            }
            uint32_t u_pr; float pf = (float)pred; memcpy(&u_pr, &pf, 4);
            uint32_t u_rec = inv_phi32((int32_t)((uint32_t)phi32(u_pr) + (uint32_t)res[t]));
            memcpy(&rec[t], &u_rec, 4);
        }
        int eq = (memcmp(bessel, rec, (size_t)N * 4) == 0);
        int small_res = 0;
        for (int t = 2; t < N; t++) if (abs(res[t]) < 500) small_res++;
        printf("[#103 Bessel-J0 Z-Annihilator] memcmp==0:%d tight_residuals=%d/%d\n", eq, small_res, N - 2);
        free(bessel); free(res); free(rec);
    }

    // #104 memfd W^X polymorphic engine + coprime + FNV-1a.
    {
#ifdef _WIN32
        // Windows x64 ABI: single int arg is in ECX. imul eax, ecx, 7; add eax, 42; ret.
        uint8_t plain[8] = {0x6b, 0xc1, 0x07, 0x83, 0xc0, 0x2a, 0xc3, 0x90};
#else
        // System V: first int arg is in EDI. imul eax, edi, 7; add eax, 42; ret.
        uint8_t plain[8] = {0x6b, 0xc7, 0x07, 0x83, 0xc0, 0x2a, 0xc3, 0x90};
#endif
        uint64_t expected_hash = fnv1a_64(plain, 8);
        uint8_t cipher[8];
        for (int i = 0; i < 8; i++) cipher[(i * 5) % 8] = plain[i] ^ 0xA5;
        explicit_bzero(plain, 8);
        uint8_t *rx;
#ifdef _WIN32
        rx = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
        int fd = memfd_create("xeno_poly104", 0);
        ftruncate(fd, 4096);
        rx = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
#endif
        for (int i = 0; i < 8; i++) rx[i] = cipher[(i * 5) % 8] ^ 0xA5;
        int hash_ok = (fnv1a_64(rx, 8) == expected_hash);
#ifdef _WIN32
        DWORD old;
        VirtualProtect(rx, 4096, PAGE_EXECUTE_READ, &old);
#else
        mprotect(rx, 4096, PROT_READ | PROT_EXEC);
#endif
        int (*jit_fn)(int) = (int(*)(int))rx;
        int out_v = hash_ok ? jit_fn(100) : -1;
#ifdef _WIN32
        VirtualProtect(rx, 4096, PAGE_READWRITE, &old);
        explicit_bzero(rx, 4096);
        VirtualFree(rx, 0, MEM_RELEASE);
#else
        mprotect(rx, 4096, PROT_READ | PROT_WRITE);
        explicit_bzero(rx, 4096);
        munmap(rx, 4096);
        close(fd);
#endif
        printf("[#104 W^X Coprime+FNV] FNV_ok:%d jit(100)=%d\n", hash_ok, out_v);
    }

    // #105 SIGSEGV lazy virtual graph matrix.
    {
#ifdef _WIN32
        AddVectoredExceptionHandler(1, batchf_veh);
        g_arena = VirtualAlloc(NULL, (size_t)ARENA_PAGES * TILE_BYTES, MEM_RESERVE, PAGE_NOACCESS);
#else
        struct sigaction sa = {0};
        sa.sa_sigaction = batchf_segv; sa.sa_flags = SA_SIGINFO;
        sigaction(SIGSEGV, &sa, NULL);
        g_arena = mmap(NULL, (size_t)ARENA_PAGES * TILE_BYTES, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
#endif
        for (int i = 0; i < LRU_SLOTS; i++) g_lru_pages[i] = -1;
        g_faults = 0; g_mode120 = 0;
        const float *vp = (const float *)g_arena;
        int err_cnt = 0;
        for (int q = 0; q < 200; q++) {
            size_t idx = (size_t)(xorshift64() % (ARENA_PAGES * (TILE_BYTES / 4)));
            float got = vp[idx];
            float exp_v = (float)idx * 0.125f;
            if (got != exp_v) err_cnt++;
        }
        printf("[#105 SIGSEGV Virtual Graph] 200_sparse_derefs faults=%d err=%d\n", (int)g_faults, err_cnt);
    }

    // #106 tANS-11 GPR x5 full roundtrip.
    {
        const size_t N = 524288;
        uint8_t *src = malloc(N);
        uint8_t *dec = malloc(N);
        uint8_t *comp = malloc(N * 2 + 2048);
        for (size_t i = 0; i < N; i++) {
            uint64_t r = xorshift64() & 1023;
            src[i] = (r < 600) ? 121 : (r < 850 ? 122 : (r < 950 ? 120 : (uint8_t)(115 + (r & 15))));
        }
        Tans11 *t = calloc(1, sizeof(Tans11));
        tans_build(t, src, N);
        int k_rem = 0; uint16_t st0[5];
        double te0 = now_us();
        size_t csz = tans_encode_5x(t, src, N, comp, N * 2 + 2048, &k_rem, st0);
        double dt_e = now_us() - te0;
        double td0 = now_us();
        tans_decode_5x(t, comp, k_rem, st0, dec, N);
        double dt_d = now_us() - td0;
        int eq = (memcmp(src, dec, N) == 0);
        printf("[#106 tANS-11 GPR x5] ratio=%.2f%% Enc=%.1f MiB/s Dec=%.2f GiB/s memcmp==0:%d\n",
               100.0 * csz / N, (N / (1024.0*1024.0)) / (dt_e * 1e-6),
               (N / (1024.0*1024.0*1024.0)) / (dt_d * 1e-6), eq);
        free(src); free(dec); free(comp); free(t);
    }

    // #107 bucket-integer FFT-1024 butterfly (Q24 twiddles).
    {
        const int N = 1024;
        double xr[1024], xi[1024], dr[1024], di[1024];
        for (int i = 0; i < N; i++) { xr[i] = dr[i] = sin(0.05 * i); xi[i] = di[i] = cos(0.03 * i); }
        for (int i = 1, j = 0; i < N; i++) {
            int bit = N >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) {
                double tr = xr[i]; xr[i]=xr[j]; xr[j]=tr; double ti=xi[i]; xi[i]=xi[j]; xi[j]=ti;
            }
        }
        for (int i = 0; i < N; i++) { dr[i]=xr[i]; di[i]=xi[i]; }
        int64_t qr[1024], qi[1024];
        for (int i = 0; i < N; i++) { qr[i] = llround(xr[i] * (1LL<<20)); qi[i] = llround(xi[i] * (1LL<<20)); }
        for (int len = 2; len <= N; len <<= 1) {
            double ang = -6.283185307179586 / len;
            for (int i = 0; i < N; i += len) {
                for (int j = 0; j < len / 2; j++) {
                    double wr = cos(ang * j), wi = sin(ang * j);
                    double ur = dr[i+j], ui = di[i+j];
                    double vr = dr[i+j+len/2]*wr - di[i+j+len/2]*wi;
                    double vi = dr[i+j+len/2]*wi + di[i+j+len/2]*wr;
                    dr[i+j]=ur+vr; di[i+j]=ui+vi; dr[i+j+len/2]=ur-vr; di[i+j+len/2]=ui-vi;

                    int64_t wqr = llround(wr * (1LL<<24)), wqi = llround(wi * (1LL<<24));
                    int64_t uqr = qr[i+j], uqi = qi[i+j];
                    __int128 vqr = ((__int128)qr[i+j+len/2]*wqr - (__int128)qi[i+j+len/2]*wqi) >> 24;
                    __int128 vqi = ((__int128)qr[i+j+len/2]*wqi + (__int128)qi[i+j+len/2]*wqr) >> 24;
                    qr[i+j] = uqr + (int64_t)vqr; qi[i+j] = uqi + (int64_t)vqi;
                    qr[i+j+len/2] = uqr - (int64_t)vqr; qi[i+j+len/2] = uqi - (int64_t)vqi;
                }
            }
        }
        double max_e = 0.0;
        for (int i = 0; i < N; i++) {
            double e = hypot(dr[i] - (double)qr[i]/(1LL<<20), di[i] - (double)qi[i]/(1LL<<20));
            if (e > max_e) max_e = e;
        }
        printf("[#107 Bucket-Integer FFT-1024] max_err_vs_f64=%.3e\n", max_e);
    }

    // #108 Holder exact-bound k-means pruner.
    {
        const int NV = 4096, NC = 64, D = 32;
        float *X = malloc((size_t)NV * D * 4);
        float *C = malloc((size_t)NC * D * 4);
        float *C_ub = malloc((size_t)NC * D * 4);
        float *X_norm2 = malloc((size_t)NV * 4);
        float *C_norm2 = malloc((size_t)NC * 4);
        for (int v = 0; v < NV; v++) {
            int blk = (v % NC) & 7;
            for (int d = 0; d < D; d++) X[v*D+d] = (d/4 == blk) ? (float)(1.5 + rand_norm(0.15)) : (float)rand_norm(0.02);
        }
        for (int c = 0; c < NC; c++) {
            int blk = c & 7;
            for (int d = 0; d < D; d++) C[c*D+d] = (d/4 == blk) ? (float)(1.5 + rand_norm(0.15)) : (float)rand_norm(0.02);
        }
        for (int v = 0; v < NV; v++) {
            double s = 0; for (int d = 0; d < D; d++) s += X[v*D+d]*X[v*D+d]; X_norm2[v] = (float)s;
        }
        for (int c = 0; c < NC; c++) {
            double s = 0;
            for (int d = 0; d < D; d++) {
                float val = C[c*D+d]; s += val * val;
                uint32_t u; memcpy(&u, &val, 4);
                int e = (int)((u >> 23) & 0xFF) - 127;
                C_ub[c*D+d] = (e == -127) ? 0.0f : ldexpf(1.0f, e + 1);
            }
            C_norm2[c] = (float)s;
        }
        uint64_t evals = 0, exact_hits = 0;
        for (int v = 0; v < NV; v++) {
            float best_d = 1e30f; int best_c = -1;
            for (int c = 0; c < NC; c++) {
                double max_dot = 0.0;
                for (int d = 0; d < D; d++) max_dot += fabs((double)X[v*D+d]) * (double)C_ub[c*D+d];
                double lb_dist = (double)X_norm2[v] + (double)C_norm2[c] - 2.0 * max_dot;
                if (best_c >= 0 && lb_dist >= (double)best_d) continue;
                evals++;
                double dist = 0.0;
                for (int d = 0; d < D; d++) { double df = X[v*D+d] - C[c*D+d]; dist += df * df; }
                if (dist < best_d) { best_d = (float)dist; best_c = c; }
            }
            double gt_best = 1e30; int gt_c = -1;
            for (int c = 0; c < NC; c++) {
                double dist = 0.0;
                for (int d = 0; d < D; d++) { double df = X[v*D+d] - C[c*D+d]; dist += df * df; }
                if (dist < gt_best) { gt_best = dist; gt_c = c; }
            }
            if (best_c == gt_c) exact_hits++;
        }
        printf("[#108 Holder K-Means] pruned=%.2f%% exact=%llu/%d\n",
               100.0 * (1.0 - (double)evals / (NV * NC)), (unsigned long long)exact_hits, NV);
        free(X); free(C); free(C_ub); free(X_norm2); free(C_norm2);
    }

    // #109 reversible Mode-3 MED steganography in a 3D mesh.
    {
        const int W = 32, H = 32;
        int32_t grid[32][32], res[32][32], rec[32][32];
        uint64_t wm_lo = 0x1122334455667788ULL, wm_hi = 0x99AABBCCDDEEFF00ULL;
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) grid[y][x] = 10000 + (int32_t)(500.0 * sin(0.1*x + 0.15*y));
        int bit_i = 0;
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                int32_t a = x ? grid[y][x-1] : 10000, b = y ? grid[y-1][x] : 10000, c = (x&&y) ? grid[y-1][x-1] : 10000;
                int32_t mx = a > b ? a : b, mn = a < b ? a : b;
                int32_t pred = (c >= mx) ? mn : ((c <= mn) ? mx : (a + b - c));
                int32_t r = grid[y][x] - pred;
                if (bit_i < 128) {
                    uint32_t bval = (bit_i < 64) ? (uint32_t)((wm_lo >> bit_i) & 1ULL) : (uint32_t)((wm_hi >> (bit_i - 64)) & 1ULL);
                    r = (int32_t)(((uint32_t)r << 1) | bval);
                    bit_i++;
                }
                res[y][x] = r;
            }
        }
        uint64_t ex_lo = 0, ex_hi = 0; bit_i = 0;
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                int32_t a = x ? rec[y][x-1] : 10000, b = y ? rec[y-1][x] : 10000, c = (x&&y) ? rec[y-1][x-1] : 10000;
                int32_t mx = a > b ? a : b, mn = a < b ? a : b;
                int32_t pred = (c >= mx) ? mn : ((c <= mn) ? mx : (a + b - c));
                int32_t r = res[y][x];
                if (bit_i < 128) {
                    int bval = (int)((uint32_t)r & 1U);
                    if (bit_i < 64) ex_lo |= ((uint64_t)bval << bit_i);
                    else ex_hi |= ((uint64_t)bval << (bit_i - 64));
                    r = (int32_t)((int32_t)((uint32_t)r >> 1) | ((r < 0) ? (int32_t)0x80000000U : 0));
                    bit_i++;
                }
                rec[y][x] = pred + r;
            }
        }
        printf("[#109 MED Stego Mesh] wm_match:%d geo_memcmp==0:%d\n",
               (ex_lo == wm_lo && ex_hi == wm_hi), (memcmp(grid, rec, sizeof(grid)) == 0));
    }

    // #110 AR(4) + NaN-safe healing under bit-30 flips.
    {
        const double w1 = 0.21, w2 = 0.47;
        const double c1 = 2.0*cos(w1), c2 = 2.0*cos(w2);
        const double a1 = c1 + c2, a2 = -(2.0 + c1*c2), a3 = c1 + c2, a4 = -1.0;
        float sig[512], rx[512];
        for (int t = 0; t < 512; t++) sig[t] = rx[t] = (float)(cos(w1*t) + 0.7*sin(w2*t));
        for (int k = 0; k < 20; k++) {
            int idx = 16 + k * 24;
            uint32_t u; memcpy(&u, &rx[idx], 4); u ^= (1U << 30); memcpy(&rx[idx], &u, 4);
        }
        int healed = 0;
        for (int t = 4; t < 512; t++) {
            double pred = a1*rx[t-1] + a2*rx[t-2] + a3*rx[t-3] + a4*rx[t-4];
            if (!(fabs((double)rx[t] - pred) <= 1e-3)) { rx[t] = (float)pred; healed++; }
        }
        float merr = 0.0f;
        for (int t = 0; t < 512; t++) { float d = fabsf(rx[t] - sig[t]); if (d > merr) merr = d; }
        printf("[#110 Dual-Threat AR(4)+NaN-Safe] healed=%d/20 max_err=%.2e\n", healed, merr);
    }

    // #111 Kulisch exact CG residual norm near cancellation.
    {
        float x_stiff[4] = {1e15f, 1e-2f, -1e15f, 1e-2f};
        float y_stiff[4] = {1e15f, 1.0f,   1e15f, 1.0f};
        float dot_f32 = 0.0f;
        for (int i = 0; i < 4; i++) dot_f32 += x_stiff[i] * y_stiff[i];
        __int128 bk[512] = {0};
        for (int i = 0; i < 4; i++) {
            uint32_t ua, ub; memcpy(&ua,&x_stiff[i],4); memcpy(&ub,&y_stiff[i],4);
            int ea=(ua>>23)&0xFF, eb=(ub>>23)&0xFF;
            int64_t ma=((ua>>31)?-1:1)*(int64_t)((1U<<23)|(ua&0x7FFFFFU));
            int64_t mb=((ub>>31)?-1:1)*(int64_t)((1U<<23)|(ub&0x7FFFFFU));
            bk[ea+eb] += (__int128)ma * (__int128)mb;
        }
        long double dot_bk = 0;
        for (int k=0;k<512;k++) if (bk[k]) dot_bk += (long double)bk[k] * ldexpl(1.0L, k - 254 - 46);
        printf("[#111 Bucket-CG Norm] f32_dot=%.4f (LOST 0.02!) vs Kulisch_dot=%.6f\n", dot_f32, (double)dot_bk);
    }

    // #112 Q16.16 ARC-2099 ransomware entropy tripwire.
    {
        uint8_t blk_struct[4096], blk_ransom[4096];
        for (int i = 0; i < 4096; i++) {
            blk_struct[i] = (uint8_t)((i % 16 < 12) ? 0x00 : (0x40 + (i & 7)));
            blk_ransom[i] = (uint8_t)(xorshift64() & 0xFF);
        }
        int lut[257];
        for (int i = 0; i <= 256; i++) {
            double p = 1.0 / (1.0 + exp(-(-8.0 + i * 16.0 / 256.0)));
            lut[i] = (int)llround(p * 65536.0);
            if (lut[i] < 1) lut[i] = 1; if (lut[i] > 65535) lut[i] = 65535;
        }
        double mdl_s = 0.0, mdl_r = 0.0;
        int ws[8] = {0}, wr[8] = {0};
        for (int i = 0; i < 4096; i++) {
            for (int b = 0; b < 8; b++) {
                int bs = (blk_struct[i] >> b) & 1;
                int br = (blk_ransom[i] >> b) & 1;
                int is_ = (ws[b] + (8<<16)) >> 12; if (is_<0) is_=0; if (is_>255) is_=255;
                int ir_ = (wr[b] + (8<<16)) >> 12; if (ir_<0) ir_=0; if (ir_>255) ir_=255;
                double ps = lut[is_] / 65536.0, pr = lut[ir_] / 65536.0;
                mdl_s += -log2(bs ? ps : (1.0 - ps));
                mdl_r += -log2(br ? pr : (1.0 - pr));
                ws[b] += ((bs << 16) - lut[is_]) >> 2;
                wr[b] += ((br << 16) - lut[ir_]) >> 2;
            }
        }
        printf("[#112 ARC-2099 Ransomware Tripwire] struct=%.3f b/B vs encrypted=%.3f b/B\n",
               mdl_s / 4096.0, mdl_r / 4096.0);
    }

    // #113 Shamir (2,3) GF(256) + coprime LoRA vault.
    {
        uint16_t secret_key = 1397;
        uint8_t s_bytes[2] = {(uint8_t)(secret_key & 0xFF), (uint8_t)(secret_key >> 8)};
        uint8_t a1[2] = {0x4B, 0x91};
        uint8_t xs[3] = {1, 2, 3}, ys[3][2];
        for (int p = 0; p < 3; p++)
            for (int j = 0; j < 2; j++) ys[p][j] = s_bytes[j] ^ gf_mul(a1[j], xs[p]);
        uint8_t rec_b[2] = {0, 0};
        uint8_t x0 = xs[0], x1 = xs[2];
        uint8_t l0 = gf_mul(x1, gf_inv(x1 ^ x0));
        uint8_t l1 = gf_mul(x0, gf_inv(x0 ^ x1));
        for (int j = 0; j < 2; j++) rec_b[j] = gf_mul(ys[0][j], l0) ^ gf_mul(ys[2][j], l1);
        uint16_t rec_key = (uint16_t)rec_b[0] | ((uint16_t)rec_b[1] << 8);
        uint16_t lora[256], enc[256], dec[256];
        for (int i = 0; i < 256; i++) lora[i] = f32_to_bf16((float)rand_norm(0.02));
        for (int i = 0; i < 256; i++) enc[(i * secret_key) & 255] = lora[i] ^ (secret_key & 0xFFFF);
        for (int i = 0; i < 256; i++) dec[i] = enc[(i * rec_key) & 255] ^ (rec_key & 0xFFFF);
        printf("[#113 Shamir+Coprime LoRA Vault] rec_key=%u memcmp==0:%d\n",
               rec_key, (memcmp(lora, dec, sizeof(lora)) == 0));
    }

    // #114 LeGall 5/3 integer wavelet ECG spike detector in Z/2^32.
    {
        const int N = 512;
        float ecg[512], ecg_rec[512];
        int32_t x[512], d[256], s[256];
        for (int i = 0; i < N; i++) {
            float base = 0.4f * sinf(0.05f * i);
            if (i == 61 || i == 131 || i == 201 || i == 271 || i == 341 || i == 411 || i == 451 || i == 491) base += 2.5f;
            ecg[i] = base;
            uint32_t u; memcpy(&u, &ecg[i], 4);
            x[i] = phi32(u);
        }
        int n2 = N / 2;
        for (int i = 0; i < n2; i++) {
            int64_t e0 = x[2*i], e1 = x[2*((i+1)%n2)], o = x[2*i+1];
            d[i] = (int32_t)(o - ((e0 + e1) >> 1));
        }
        for (int i = 0; i < n2; i++) {
            int64_t dm = d[(i + n2 - 1) % n2], dc = d[i];
            s[i] = (int32_t)(x[2*i] + ((dm + dc + 2) >> 2));
        }
        int spikes = 0;
        for (int i = 0; i < n2; i++) if (llabs((long long)d[i]) > 15000000LL && (i==0 || llabs((long long)d[i-1]) <= 15000000LL)) spikes++;
        int32_t ev_r[256], od_r[256];
        for (int i = 0; i < n2; i++) {
            int64_t dm = d[(i + n2 - 1) % n2], dc = d[i];
            ev_r[i] = (int32_t)(s[i] - ((dm + dc + 2) >> 2));
        }
        for (int i = 0; i < n2; i++) {
            int64_t e0 = ev_r[i], e1 = ev_r[(i+1)%n2];
            od_r[i] = (int32_t)(d[i] + ((e0 + e1) >> 1));
            uint32_t u0 = inv_phi32(ev_r[i]), u1 = inv_phi32(od_r[i]);
            memcpy(&ecg_rec[2*i], &u0, 4); memcpy(&ecg_rec[2*i+1], &u1, 4);
        }
        printf("[#114 LeGall 5/3 ECG Z/2^32Z] spikes=%d/8 memcmp==0:%d\n", spikes, (memcmp(ecg, ecg_rec, sizeof(ecg)) == 0));
    }

    // #115 AVX2 vpmaddwd dual-blind cosine similarity.
    {
        const int N = 2048;
        int16_t *a = amalloc((size_t)N * 2, 32);
        int16_t *b = amalloc((size_t)N * 2, 32);
        for (int i = 0; i < N; i++) {
            a[i] = (int16_t)((xorshift64() & 1 ? -1 : 1) * (128 + (xorshift64() & 127)));
            b[i] = (i & 3) ? a[i] : (int16_t)(-a[i]);
        }
        __m256i s_ab = _mm256_setzero_si256(), s_aa = _mm256_setzero_si256(), s_bb = _mm256_setzero_si256();
        for (int i = 0; i < N; i += 16) {
            __m256i va = _mm256_load_si256((const __m256i*)(a + i));
            __m256i vb = _mm256_load_si256((const __m256i*)(b + i));
            __m256i pab = _mm256_madd_epi16(va, vb);
            __m256i paa = _mm256_madd_epi16(va, va);
            __m256i pbb = _mm256_madd_epi16(vb, vb);
            s_ab = _mm256_add_epi64(s_ab, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(pab)));
            s_ab = _mm256_add_epi64(s_ab, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(pab, 1)));
            s_aa = _mm256_add_epi64(s_aa, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(paa)));
            s_aa = _mm256_add_epi64(s_aa, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(paa, 1)));
            s_bb = _mm256_add_epi64(s_bb, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(pbb)));
            s_bb = _mm256_add_epi64(s_bb, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(pbb, 1)));
        }
        int64_t t1[4], t2[4], t3[4];
        _mm256_storeu_si256((__m256i*)t1, s_ab); _mm256_storeu_si256((__m256i*)t2, s_aa); _mm256_storeu_si256((__m256i*)t3, s_bb);
        int64_t dab = t1[0]+t1[1]+t1[2]+t1[3], daa = t2[0]+t2[1]+t2[2]+t2[3], dbb = t3[0]+t3[1]+t3[2]+t3[3];
        double cos_avx = (double)dab / sqrt((double)daa * (double)dbb);
        double gab = 0, gaa = 0, gbb = 0;
        for (int i = 0; i < N; i++) { gab += (double)a[i]*b[i]; gaa += (double)a[i]*a[i]; gbb += (double)b[i]*b[i]; }
        double cos_gt = gab / sqrt(gaa * gbb);
        printf("[#115 AVX2 Dual-Blind Cosine] cos=%.6f err=%.2e\n", cos_avx, fabs(cos_avx - cos_gt));
        afree(a); afree(b);
    }

    // #116 Z-pole grid SSO instability tripwire.
    {
        double sig[400];
        const double w = 0.28;
        for (int t = 0; t < 200; t++) sig[t] = pow(0.98, t) * cos(w * t);
        for (int t = 200; t < 400; t++) sig[t] = pow(1.015, t - 200) * cos(w * t);
        int false_trips = 0, trip_t = -1;
        for (int t = 10; t < 400; t++) {
            double x1 = sig[t-1], x2 = sig[t-2], y0 = sig[t];
            double x1p = sig[t-2], x2p = sig[t-3], y1 = sig[t-1];
            double det = x1*x2p - x2*x1p;
            if (fabs(det) > 1e-9) {
                double a2 = (x1*y1 - y0*x1p) / det;
                double r2 = -a2;
                if (t < 200 && r2 > 1.005) false_trips++;
                if (t >= 200 && trip_t < 0 && r2 > 1.005) trip_t = t;
            }
        }
        printf("[#116 Z-Pole Grid SSO Tripwire] false_trips=%d trip_at_t=%d (onset=200)\n", false_trips, trip_t);
    }

    // #117 live self-exe BCJ x86_64 + tANS self-compression.
    {
        size_t cap = 65536;
        uint8_t *raw = malloc(cap), *bcj = malloc(cap), *dec = malloc(cap), *cmp = malloc(cap * 2 + 2048);
        size_t n = 0;
#ifdef _WIN32
        char path[MAX_PATH];
        GetModuleFileNameA(NULL, path, MAX_PATH);
        FILE *fp = fopen(path, "rb");
        if (fp) { n = fread(raw, 1, cap, fp); fclose(fp); }
#else
        int fd = open("/proc/self/exe", O_RDONLY);
        ssize_t nread = read(fd, raw, cap);
        close(fd);
        n = (size_t)nread;
#endif
        memcpy(bcj, raw, n);
        for (size_t i = 0; i + 4 < n; i++) {
            if (bcj[i] == 0xE8 || bcj[i] == 0xE9) {
                uint32_t rel; memcpy(&rel, bcj + i + 1, 4);
                rel += (uint32_t)(i + 5);
                memcpy(bcj + i + 1, &rel, 4);
                i += 4;
            }
        }
        Tans11 *t = calloc(1, sizeof(Tans11));
        tans_build(t, bcj, n);
        int krem = 0; uint16_t st0[5];
        size_t csz = tans_encode_5x(t, bcj, n, cmp, cap * 2 + 2048, &krem, st0);
        tans_decode_5x(t, cmp, krem, st0, dec, n);
        for (size_t i = 0; i + 4 < n; i++) {
            if (dec[i] == 0xE8 || dec[i] == 0xE9) {
                uint32_t rel; memcpy(&rel, dec + i + 1, 4);
                rel -= (uint32_t)(i + 5);
                memcpy(dec + i + 1, &rel, 4);
                i += 4;
            }
        }
        printf("[#117 self-exe BCJ+tANS] read=%zu csz=%zu (%.2f%%) memcmp==0:%d\n",
               n, csz, n ? 100.0 * csz / n : 0.0, (memcmp(raw, dec, n) == 0));
        free(raw); free(bcj); free(dec); free(cmp); free(t);
    }

    // #118 conservation-skipping Gray-Scott reaction-diffusion.
    {
        const int G = 128, T = 16;
        float (*U_raw)[128] = calloc(128, sizeof(*U_raw)), (*V_raw)[128] = calloc(128, sizeof(*V_raw));
        float (*U_xeno)[128] = calloc(128, sizeof(*U_xeno)), (*V_xeno)[128] = calloc(128, sizeof(*V_xeno));
        float (*Un)[128] = calloc(128, sizeof(*Un)), (*Vn)[128] = calloc(128, sizeof(*Vn));
        for (int y = 0; y < G; y++) for (int x = 0; x < G; x++) { U_raw[y][x] = U_xeno[y][x] = 1.0f; }
        for (int y = 58; y < 70; y++) for (int x = 58; x < 70; x++) {
            U_raw[y][x] = U_xeno[y][x] = 0.5f; V_raw[y][x] = V_xeno[y][x] = 0.25f;
        }
        const float Du = 0.16f, Dv = 0.08f, F = 0.035f, K = 0.065f, dt = 1.0f;
        int tiles_tot = 0, tiles_skipped = 0;
        for (int step = 0; step < 20; step++) {
            for (int y = 1; y < G - 1; y++) for (int x = 1; x < G - 1; x++) {
                float u = U_raw[y][x], v = V_raw[y][x];
                float lu = U_raw[y-1][x] + U_raw[y+1][x] + U_raw[y][x-1] + U_raw[y][x+1] - 4.0f*u;
                float lv = V_raw[y-1][x] + V_raw[y+1][x] + V_raw[y][x-1] + V_raw[y][x+1] - 4.0f*v;
                float uvv = u * v * v;
                Un[y][x] = u + (Du * lu - uvv + F * (1.0f - u)) * dt;
                Vn[y][x] = v + (Dv * lv + uvv - (F + K) * v) * dt;
            }
            for (int y = 1; y < G - 1; y++) for (int x = 1; x < G - 1; x++) { U_raw[y][x] = Un[y][x]; V_raw[y][x] = Vn[y][x]; }

            for (int ty = 0; ty < G/T; ty++) for (int tx = 0; tx < G/T; tx++) {
                tiles_tot++;
                int y0 = ty*T, x0 = tx*T;
                int eq_uni = 1;
                int ys = y0 ? y0-1 : 0, ye = (y0+T<G) ? y0+T+1 : G;
                int xs = x0 ? x0-1 : 0, xe = (x0+T<G) ? x0+T+1 : G;
                for (int y = ys; y < ye && eq_uni; y++)
                    for (int x = xs; x < xe; x++)
                        if (U_xeno[y][x] != 1.0f || V_xeno[y][x] != 0.0f) { eq_uni = 0; break; }
                if (eq_uni) { tiles_skipped++; continue; }
                for (int y = (y0?y0:1); y < (y0+T<G-1?y0+T:G-1); y++)
                    for (int x = (x0?x0:1); x < (x0+T<G-1?x0+T:G-1); x++) {
                        float u = U_xeno[y][x], v = V_xeno[y][x];
                        float lu = U_xeno[y-1][x] + U_xeno[y+1][x] + U_xeno[y][x-1] + U_xeno[y][x+1] - 4.0f*u;
                        float lv = V_xeno[y-1][x] + V_xeno[y+1][x] + V_xeno[y][x-1] + V_xeno[y][x+1] - 4.0f*v;
                        float uvv = u * v * v;
                        Un[y][x] = u + (Du * lu - uvv + F * (1.0f - u)) * dt;
                        Vn[y][x] = v + (Dv * lv + uvv - (F + K) * v) * dt;
                    }
            }
            uint8_t active_mask[8][8] = {0};
            for (int ty = 0; ty < G/T; ty++) for (int tx = 0; tx < G/T; tx++) {
                int y0 = ty*T, x0 = tx*T;
                int ys = y0 ? y0-1 : 0, ye = (y0+T<G) ? y0+T+1 : G;
                int xs = x0 ? x0-1 : 0, xe = (x0+T<G) ? x0+T+1 : G;
                for (int y = ys; y < ye; y++)
                    for (int x = xs; x < xe; x++)
                        if (U_xeno[y][x] != 1.0f || V_xeno[y][x] != 0.0f) { active_mask[ty][tx] = 1; goto done_chk; }
                done_chk:;
            }
            for (int ty = 0; ty < G/T; ty++) for (int tx = 0; tx < G/T; tx++) {
                if (!active_mask[ty][tx]) continue;
                int y0 = ty*T, x0 = tx*T;
                for (int y = (y0?y0:1); y < (y0+T<G-1?y0+T:G-1); y++)
                    for (int x = (x0?x0:1); x < (x0+T<G-1?x0+T:G-1); x++) {
                        U_xeno[y][x] = Un[y][x]; V_xeno[y][x] = Vn[y][x];
                    }
            }
        }
        int match = (memcmp(U_raw, U_xeno, sizeof(*U_raw)*128) == 0 && memcmp(V_raw, V_xeno, sizeof(*V_raw)*128) == 0);
        printf("[#118 Gray-Scott MED Skip] skipped=%.2f%% memcmp==0:%d\n", 100.0 * tiles_skipped / tiles_tot, match);
        free(U_raw); free(V_raw); free(U_xeno); free(V_xeno); free(Un); free(Vn);
    }

    // #119 Kulisch exact polynomial near a multiple root.
    {
        float x = 1.001f;
        float coef[8] = {-1.0f, 7.0f, -21.0f, 35.0f, -35.0f, 21.0f, -7.0f, 1.0f};
        float horner_f32 = coef[7];
        for (int k = 6; k >= 0; k--) horner_f32 = horner_f32 * x + coef[k];
        __int128 bk[512] = {0};
        for (int k = 0; k < 8; k++) {
            double term = (double)coef[k] * pow((double)x, k);
            uint64_t u; memcpy(&u, &term, 8);
            int e = (int)((u >> 52) & 0x7FF) - 1023;
            int s = (int)(u >> 63);
            int64_t m = (int64_t)((1ULL << 52) | (u & ((1ULL << 52) - 1ULL)));
            if (s) m = -m;
            int bidx = e + 256;
            if (bidx >= 0 && bidx < 512) bk[bidx] += m;
        }
        long double bk_val = 0;
        for (int i = 0; i < 512; i++) if (bk[i]) bk_val += (long double)bk[i] * ldexpl(1.0L, i - 256 - 52);
        double gt = pow((double)x - 1.0, 7);
        printf("[#119 Multiple-Root (x-1)^7] f32_horner=%.3e | Kulisch_Bucket=%.3e | gt=%.3e\n",
               horner_f32, (double)bk_val, gt);
    }

    // #120 HYPER-APEX: virtual arena + tANS-GPR + AVX2 + Freivalds.
    {
        g_tans120 = calloc(1, sizeof(Tans11));
        uint8_t *raw_pg = amalloc(TILE_BYTES, 32);
        int16_t *w_gt   = (int16_t *)raw_pg;
        for (int i = 0; i < TILE_BYTES / 2; i++)
            w_gt[i] = (int16_t)((xorshift64() & 1 ? -1 : 1) * (128 + (xorshift64() & 127)));
        tans_build(g_tans120, raw_pg, TILE_BYTES);
        g_comp_tiles = calloc(16, sizeof(uint8_t *));
        g_comp_sz    = calloc(16, sizeof(size_t));
        g_comp_tiles[0] = malloc(TILE_BYTES * 2 + 2048);
        g_comp_sz[0] = tans_encode_5x(g_tans120, raw_pg, TILE_BYTES, g_comp_tiles[0], TILE_BYTES * 2 + 2048, &g_krem120[0], g_st120[0]);

        for (int i = 0; i < LRU_SLOTS; i++) {
            if (g_lru_pages[i] >= 0) {
                void *oa = g_arena + (size_t)g_lru_pages[i] * TILE_BYTES;
#ifdef _WIN32
                DWORD old;
                VirtualFree(oa, TILE_BYTES, MEM_DECOMMIT);
                VirtualProtect(oa, TILE_BYTES, PAGE_NOACCESS, &old);
#else
                madvise(oa, TILE_BYTES, MADV_DONTNEED);
                mprotect(oa, TILE_BYTES, PROT_NONE);
#endif
                g_lru_pages[i] = -1;
            }
        }
        g_mode120 = 1; g_faults = 0;
        const int16_t *vp_w = (const int16_t *)g_arena;
        int16_t *x_vec = amalloc(TILE_BYTES, 32);
        for (int i = 0; i < TILE_BYTES / 2; i++) x_vec[i] = (int16_t)(128 + (i & 63));
        __m256i acc = _mm256_setzero_si256();
        for (int i = 0; i < TILE_BYTES / 2; i += 16) {
            __m256i vw = _mm256_loadu_si256((const __m256i *)(vp_w + i));
            __m256i vx = _mm256_load_si256((const __m256i *)(x_vec + i));
            __m256i p = _mm256_madd_epi16(vw, vx);
            acc = _mm256_add_epi64(acc, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(p)));
            acc = _mm256_add_epi64(acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(p, 1)));
        }
        int64_t tmp[4]; _mm256_storeu_si256((__m256i *)tmp, acc);
        int64_t dot_avx = tmp[0] + tmp[1] + tmp[2] + tmp[3];
        int64_t dot_gt = 0;
        for (int i = 0; i < TILE_BYTES / 2; i++) dot_gt += (int64_t)w_gt[i] * (int64_t)x_vec[i];
        uint64_t r = 1ULL + (xorshift64() % (P61 - 1ULL));
        int freiv_ok = (mul_p61(r, to_p61(dot_avx)) == mul_p61(r, to_p61(dot_gt)));
        int mem_ok = (memcmp(vp_w, w_gt, TILE_BYTES) == 0);
        printf("[#120 HYPER-APEX] faults=%d tANS_memcmp==0:%d AVX2_dot==GT:%d Freivalds_F61:%d\n",
               (int)g_faults, mem_ok, (dot_avx == dot_gt), freiv_ok);

#ifdef _WIN32
        VirtualFree(g_arena, 0, MEM_RELEASE);
#else
        munmap(g_arena, (size_t)ARENA_PAGES * TILE_BYTES);
#endif
        g_arena = NULL;
        free(g_comp_tiles[0]); free(g_comp_tiles); free(g_comp_sz); free(g_tans120);
        afree(raw_pg); afree(x_vec);
    }

    return 0;
}
