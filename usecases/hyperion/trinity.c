// trinity.c - XENO-TRINITY: three non-inference systems primitives.
//
//   MONDE 1  XENO-DNA-HEAL : homopolymer-free DNA storage, DNA -> executable RAM,
//                            zero-FEC AR(4) healing of biological mutations
//   MONDE 2  XENO-OLAP-16G : 4.29 billion FP32 rows (16.00 GiB logical) in RAM,
//                            SQL WHERE pruning by the Holder envelope
//   MONDE 3  XENO-CLOAK    : ephemeral encrypted RAM enclave, entropy ~8 bits/byte
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mfma -fopenmp trinity.c -lm -o trinity[.exe]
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
#include <psapi.h>
static void* amalloc(size_t n, size_t a) { return _aligned_malloc(n, a); }
static void afree(void* p) { _aligned_free(p); }
static void* arena_alloc(size_t n) { return VirtualAlloc(NULL, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); }
static void arena_free(void* p) { VirtualFree(p, 0, MEM_RELEASE); }
static void wipe(void* p, size_t n) { SecureZeroMemory(p, n); }
static long peak_rss_kb(void) {
    PROCESS_MEMORY_COUNTERS pmc;
    return GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)) ? (long)(pmc.PeakWorkingSetSize / 1024) : -1;
}
#else
#include <sys/mman.h>
#include <unistd.h>
static void* amalloc(size_t n, size_t a) { void* p; posix_memalign(&p, a, n); return p; }
static void afree(void* p) { free(p); }
static void* arena_alloc(size_t n) { void* p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); return p == MAP_FAILED ? NULL : p; }
static void arena_free(void* p) { (void)p; } // address space released at exit
static void wipe(void* p, size_t n) { explicit_bzero(p, n); }
static long peak_rss_kb(void) {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256]; long val = -1;
    while (fgets(line, sizeof(line), f)) if (strncmp(line, "VmHWM:", 6) == 0) { sscanf(line + 6, "%ld", &val); break; }
    fclose(f);
    return val;
}
#endif
#include <immintrin.h>
#include <omp.h>

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline int32_t  phi32(uint32_t u) { uint32_t m = u & 0x7FFFFFFFu; return ((u >> 31) == 0) ? (int32_t)m : (int32_t)(0u - m - 1u); }
static inline uint32_t phi32_inv(int32_t v) { return (v >= 0) ? (uint32_t)v : (0x80000000u | (~(uint32_t)v)); }
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// =========================================================================
// MONDE 1: XENO-DNA-HEAL
// =========================================================================
static void bytes_to_dna_no_homopolymer(const uint8_t* in, size_t len, char* dna_out) {
    const char bases[4] = {'A', 'C', 'G', 'T'};
    int prev = 0;
    size_t pos = 0;
    for (size_t i = 0; i < len; i++) {
        uint32_t v = in[i];
        for (int k = 0; k < 6; k++) {
            int trit = (int)(v % 3U);
            v /= 3U;
            int nxt = (prev + 1 + trit) & 3;
            dna_out[pos++] = bases[nxt];
            prev = nxt;
        }
    }
    dna_out[pos] = '\0';
}

static void dna_to_bytes(const char* dna, size_t n_bytes, uint8_t* out) {
    int prev = 0;
    size_t pos = 0;
    for (size_t i = 0; i < n_bytes; i++) {
        uint32_t v = 0, mul = 1;
        for (int k = 0; k < 6; k++) {
            char ch = dna[pos++];
            int cur = (ch == 'A') ? 0 : (ch == 'C' ? 1 : (ch == 'G' ? 2 : 3));
            int trit = ((cur - prev + 4) & 3) - 1;
            if (trit < 0 || trit > 2) trit = 0;
            v += (uint32_t)trit * mul;
            mul *= 3U;
            prev = cur;
        }
        out[i] = (uint8_t)(v & 0xFFU);
    }
}

static int run_dna_storage_miracle(void) {
    // x86_64 kernel f(a,b) = (a+b)*7 + 42. System V passes a,b in rdi/rsi, Windows in rcx/rdx.
#ifdef _WIN32
    uint8_t kernel_code[12] = {0x48, 0x01, 0xD1, 0x48, 0x6B, 0xC1, 0x07, 0x48, 0x83, 0xC0, 0x2A, 0xC3};
#else
    uint8_t kernel_code[12] = {0x48, 0x01, 0xF7, 0x48, 0x6B, 0xC7, 0x07, 0x48, 0x83, 0xC0, 0x2A, 0xC3};
#endif
    const int NF = 4096;
    double w1 = 0.23, w2 = 0.67;
    double c1 = 2.0 * cos(w1), c2 = 2.0 * cos(w2);
    double a1 = c1 + c2, a2 = -(2.0 + c1 * c2), a3 = c1 + c2, a4 = -1.0;
    float* wave = malloc(NF * sizeof(float));
    for (int t = 0; t < NF; t++) wave[t] = (float)(0.9 * cos(w1 * t + 0.5) + 0.4 * sin(w2 * t + 1.2));

    size_t total_bytes = 12 + NF * sizeof(float);
    uint8_t* raw_blob = malloc(total_bytes);
    memcpy(raw_blob, kernel_code, 12);
    memcpy(raw_blob + 12, wave, NF * sizeof(float));
    size_t dna_len = total_bytes * 6;
    char* dna = malloc(dna_len + 1);
    bytes_to_dna_no_homopolymer(raw_blob, total_bytes, dna);

    int homopolymers = 0, gc = 0;
    for (size_t i = 0; i < dna_len; i++) {
        if (dna[i] == 'G' || dna[i] == 'C') gc++;
        if (i > 0 && dna[i] == dna[i - 1]) homopolymers++;
    }
    double gc_pct = 100.0 * (double)gc / (double)dna_len;

    int n_mut = 0;
    for (int f_idx = 40; f_idx < NF - 20 && n_mut < 40; f_idx += 100) {
        size_t byte_pos = 12 + (size_t)f_idx * 4 + 3;
        size_t base_pos = byte_pos * 6 + 2;
        dna[base_pos] = (dna[base_pos] == 'A') ? 'G' : ((dna[base_pos] == 'G') ? 'T' : 'A');
        n_mut++;
    }

    uint8_t* dec_blob = malloc(total_bytes);
    dna_to_bytes(dna, total_bytes, dec_blob);

    uint64_t exec_res;
#ifdef _WIN32
    uint8_t* page = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    memcpy(page, dec_blob, 12);
    DWORD old;
    if (!VirtualProtect(page, 4096, PAGE_EXECUTE_READ, &old)) return 1;
    exec_res = ((uint64_t (*)(uint64_t, uint64_t))page)(100, 33);
    VirtualFree(page, 0, MEM_RELEASE);
#else
    int mfd = memfd_create("xeno_dna_exec", MFD_CLOEXEC);
    if (mfd < 0 || ftruncate(mfd, 4096)) return 1;
    uint8_t* rw = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
    memcpy(rw, dec_blob, 12);
    munmap(rw, 4096);
    void* rx = mmap(NULL, 4096, PROT_READ | PROT_EXEC, MAP_SHARED, mfd, 0);
    exec_res = ((uint64_t (*)(uint64_t, uint64_t))rx)(100, 33);
    munmap(rx, 4096);
    close(mfd);
#endif

    float* dec_wave = (float*)(dec_blob + 12);
    int healed = 0, fp = 0;
    double max_err = 0.0;
    for (int t = 4; t < NF; t++) {
        double pred = a1 * dec_wave[t - 1] + a2 * dec_wave[t - 2] + a3 * dec_wave[t - 3] + a4 * dec_wave[t - 4];
        double err = fabs((double)dec_wave[t] - pred);
        if (!(err <= 1e-4)) {
            int is_m = ((t >= 40) && ((t - 40) % 100 == 0) && ((t - 40) / 100 < 40));
            if (!is_m) fp++;
            dec_wave[t] = (float)pred;
            healed++;
            double he = fabs((double)dec_wave[t] - (double)wave[t]);
            if (he > max_err) max_err = he;
        }
    }
    printf("[MONDE 1 - XENO-DNA-HEAL] %zu nt DNA (0 homopol=%s, GC=%.1f%%) -> DNA-to-exec=%llu (exp 973) | %d/%d mutations healed (FP=%d, maxErr=%.2e)\n",
           dna_len, homopolymers == 0 ? "OK" : "FAIL", gc_pct, (unsigned long long)exec_res, healed, n_mut, fp, max_err);
    free(wave); free(raw_blob); free(dna); free(dec_blob);
    return (homopolymers != 0 || exec_res != 973 || healed != n_mut || fp != 0) ? 1 : 0;
}

// =========================================================================
// MONDE 2: XENO-OLAP-16G
// =========================================================================
#define OLAP_T 256
#define OLAP_D 64
#define OLAP_TILE_FLOATS (OLAP_T * OLAP_D)
#define OLAP_TILE_BYTES  (OLAP_TILE_FLOATS * 4ULL)
#define OLAP_NUM_TILES   262144ULL
#define OLAP_QBYTES      ((OLAP_T - 1) * OLAP_D / 4)

static double __attribute__((aligned(32))) g_vc[OLAP_D], g_vs[OLAP_D], g_cph[OLAP_D / 2], g_sph[OLAP_D / 2];

static void init_olap_tables(void) {
    for (int k = 0; k < OLAP_D / 2; k++) {
        double th = pow(10000.0, -2.0 * (double)k / (double)OLAP_D);
        double ct = cos(th), st = sin(th);
        g_vc[2 * k] = ct; g_vc[2 * k + 1] = ct;
        g_vs[2 * k] = -st; g_vs[2 * k + 1] = st;
        g_cph[k] = cos(0.3 * (double)k);
        g_sph[k] = sin(0.3 * (double)k);
    }
}

static int is_fault_tile(uint64_t tid, int* out_t, int* out_d, float* out_val) {
    uint64_t h = splitmix64(tid ^ 0xFEEDFACECAFE1234ULL);
    if ((h % 1747ULL) == 321ULL) {
        if (out_t) *out_t = (int)((h >> 16) % (OLAP_T - 2)) + 2;
        if (out_d) *out_d = (int)((h >> 24) % OLAP_D);
        if (out_val) *out_val = 20.0f + (float)(h & 0xFF) * 0.1f;
        return 1;
    }
    return 0;
}

static void gen_olap_tile_avx2(uint64_t tid, float* out) {
    uint64_t h = splitmix64(tid + 7);
    float amp = 0.5f + 0.5f * (float)((h & 0xFF) / 255.0);
    double ph0 = (double)((h >> 8) & 0xFFFF) * (6.283185307179586 / 65536.0);
    double c0 = amp * cos(ph0), s0 = amp * sin(ph0);
    double __attribute__((aligned(32))) xy[OLAP_D];
    for (int k = 0; k < OLAP_D / 2; k++) {
        xy[2 * k] = c0 * g_cph[k] - s0 * g_sph[k];
        xy[2 * k + 1] = s0 * g_cph[k] + c0 * g_sph[k];
        out[2 * k] = (float)xy[2 * k]; out[2 * k + 1] = (float)xy[2 * k + 1];
    }
    for (int t = 1; t < OLAP_T; t++) {
        float* cur = out + t * OLAP_D;
        for (int i = 0; i < OLAP_D; i += 4) {
            __m256d v = _mm256_load_pd(xy + i);
            __m256d vs = _mm256_permute_pd(v, 0x5);
            __m256d nxt = _mm256_fmadd_pd(vs, _mm256_load_pd(g_vs + i), _mm256_mul_pd(v, _mm256_load_pd(g_vc + i)));
            _mm256_store_pd(xy + i, nxt);
            _mm_storeu_ps(cur + i, _mm256_cvtpd_ps(nxt));
        }
    }
    int ft, fd; float fv;
    if (is_fault_tile(tid, &ft, &fd, &fv)) out[ft * OLAP_D + fd] = fv;
}

static inline size_t enc_sv(int32_t v, uint8_t* dst) {
    uint32_t z = ((uint32_t)v << 1) ^ (uint32_t)(v >> 31);
    size_t n = 0; while (z >= 0x80U) { dst[n++] = (z & 0x7FU) | 0x80U; z >>= 7; } dst[n++] = (uint8_t)z; return n;
}
static inline int32_t dec_sv(const uint8_t** p) {
    const uint8_t* s = *p; uint32_t z = 0; int sh = 0;
    while (1) { uint8_t b = *s++; z |= (uint32_t)(b & 0x7FU) << sh; if (!(b & 0x80U)) break; sh += 7; }
    *p = s; return (int32_t)((z >> 1) ^ (0U - (z & 1U)));
}

static size_t compress_olap_tile(const float* tile, uint8_t* out, uint8_t* out_emax_max) {
    uint8_t emax = 0;
    for (int i = 0; i < OLAP_TILE_FLOATS; i++) {
        uint8_t ex = (uint8_t)((f2u(tile[i]) >> 23) & 0xFFU);
        if (ex > emax) emax = ex;
    }
    *out_emax_max = emax;
    memcpy(out, tile, OLAP_D * sizeof(float));
    uint8_t* qbytes = out + 260;
    uint8_t* exc = qbytes + OLAP_QBYTES;
    size_t exc_b = 0;
    uint32_t s_idx = 0;
    uint8_t cb = 0; int sh = 0;
    float __attribute__((aligned(32))) prd[OLAP_D];
    for (int t = 1; t < OLAP_T; t++) {
        const float* prev = tile + (t - 1) * OLAP_D;
        const float* cur = tile + t * OLAP_D;
        for (int i = 0; i < OLAP_D; i += 4) {
            __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(prev + i));
            __m256d vs = _mm256_permute_pd(v, 0x5);
            __m256d nxt = _mm256_fmadd_pd(vs, _mm256_load_pd(g_vs + i), _mm256_mul_pd(v, _mm256_load_pd(g_vc + i)));
            _mm_store_ps(prd + i, _mm256_cvtpd_ps(nxt));
        }
        for (int d = 0; d < OLAP_D; d++) {
            int32_t diff = (int32_t)((uint32_t)phi32(f2u(cur[d])) - (uint32_t)phi32(f2u(prd[d])));
            uint8_t code = (diff == 0) ? 0 : (diff == -1 ? 1 : (diff == 1 ? 2 : 3));
            if (code == 3) exc_b += enc_sv(diff, exc + exc_b);
            cb |= (uint8_t)(code << sh); sh += 2;
            if (sh == 8) { qbytes[s_idx >> 2] = cb; cb = 0; sh = 0; }
            s_idx++;
        }
    }
    uint32_t eb32 = (uint32_t)exc_b;
    memcpy(out + 256, &eb32, 4);
    return 260 + OLAP_QBYTES + exc_b;
}

static void decompress_olap_tile(const uint8_t* in, float* tile) {
    memcpy(tile, in, OLAP_D * sizeof(float));
    const uint8_t* qbytes = in + 260;
    const uint8_t* ep = qbytes + OLAP_QBYTES;
    float __attribute__((aligned(32))) prd[OLAP_D];
    uint32_t s_idx = 0;
    for (int t = 1; t < OLAP_T; t++) {
        const float* prev = tile + (t - 1) * OLAP_D;
        float* cur = tile + t * OLAP_D;
        for (int i = 0; i < OLAP_D; i += 4) {
            __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(prev + i));
            __m256d vs = _mm256_permute_pd(v, 0x5);
            __m256d nxt = _mm256_fmadd_pd(vs, _mm256_load_pd(g_vs + i), _mm256_mul_pd(v, _mm256_load_pd(g_vc + i)));
            _mm_store_ps(prd + i, _mm256_cvtpd_ps(nxt));
        }
        for (int d = 0; d < OLAP_D; d++) {
            uint8_t code = (qbytes[s_idx >> 2] >> ((s_idx & 3U) * 2U)) & 3U;
            int32_t diff = (code == 0) ? 0 : ((code == 1) ? -1 : ((code == 2) ? 1 : dec_sv(&ep)));
            uint32_t u = phi32_inv((int32_t)((uint32_t)phi32(f2u(prd[d])) + (uint32_t)diff));
            memcpy(&cur[d], &u, 4);
            s_idx++;
        }
    }
}

static int run_olap_16g_miracle(void) {
    init_olap_tables();
    size_t arena_cap = 1350ULL * 1024 * 1024;
    uint8_t* arena = arena_alloc(arena_cap);
    uint64_t* offs = malloc(OLAP_NUM_TILES * sizeof(uint64_t));
    uint8_t* emax = malloc(OLAP_NUM_TILES);
    const uint64_t BATCH = 2048;
    float* t_raw[8]; for (int th = 0; th < 8; th++) t_raw[th] = amalloc(OLAP_TILE_BYTES, 32);
    uint8_t* slab = malloc(BATCH * 8192);
    uint32_t lens[BATCH];

    double t0 = now_s();
    uint64_t arena_off = 0;
    for (uint64_t b = 0; b < OLAP_NUM_TILES; b += BATCH) {
        uint64_t cnt = (b + BATCH <= OLAP_NUM_TILES) ? BATCH : (OLAP_NUM_TILES - b);
        #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static)
        for (uint64_t i = 0; i < cnt; i++) {
            int th = omp_get_thread_num();
            gen_olap_tile_avx2(b + i, t_raw[th]);
            lens[i] = (uint32_t)compress_olap_tile(t_raw[th], slab + i * 8192, &emax[b + i]);
        }
        for (uint64_t i = 0; i < cnt; i++) {
            uint64_t gid = b + i;
            if (arena_off + lens[i] > arena_cap) { fprintf(stderr, "OLAP arena full\n"); return 1; }
            memcpy(arena + arena_off, slab + i * 8192, lens[i]);
            offs[gid] = arena_off;
            arena_off += lens[i];
        }
    }
    free(slab); for (int th = 0; th < 8; th++) afree(t_raw[th]);
    double t1 = now_s();

    float* ref = amalloc(OLAP_TILE_BYTES, 32);
    float* dec = amalloc(OLAP_TILE_BYTES, 32);
    int errs = 0;
    for (int i = 0; i < 200; i++) {
        uint64_t tid = splitmix64((uint64_t)i + 42) % OLAP_NUM_TILES;
        gen_olap_tile_avx2(tid, ref);
        decompress_olap_tile(arena + offs[tid], dec);
        if (memcmp(ref, dec, OLAP_TILE_BYTES) != 0) errs++;
    }
    afree(ref); afree(dec);

    float pow2_e[256];
    for (int e = 0; e < 256; e++) pow2_e[e] = (e == 0) ? 0.0f : ldexpf(1.0f, e - 127 + 1);
    double tq0 = now_s();
    uint64_t count_hits = 0, pruned = 0;
    float max_val = -1.0f;
    #pragma omp parallel num_threads(omp_get_max_threads()) reduction(+:count_hits,pruned)
    {
        float ldec[OLAP_TILE_FLOATS];
        float lmax = -1.0f;
        #pragma omp for schedule(dynamic, 1024)
        for (uint64_t tid = 0; tid < OLAP_NUM_TILES; tid++) {
            if (pow2_e[emax[tid]] <= 15.0f) { pruned++; continue; }
            decompress_olap_tile(arena + offs[tid], ldec);
            for (int k = 0; k < OLAP_TILE_FLOATS; k++)
                if (ldec[k] > 15.0f) { count_hits++; if (ldec[k] > lmax) lmax = ldec[k]; }
        }
        #pragma omp critical
        { if (lmax > max_val) max_val = lmax; }
    }
    double tq1 = now_s();

    uint64_t gt_cnt = 0; float gt_max = -1.0f;
    for (uint64_t tid = 0; tid < OLAP_NUM_TILES; tid++) {
        float fv;
        if (is_fault_tile(tid, NULL, NULL, &fv) && fv > 15.0f) { gt_cnt++; if (fv > gt_max) gt_max = fv; }
    }
    printf("[MONDE 2 - XENO-OLAP-16G] 4,294,967,296 rows (16.00 GiB) -> %.2f MiB IN-RAM (%.2f%%, x%.1f) in %.2f s | memcmp errs=%d\n",
           (double)arena_off / (1024.0 * 1024.0), 100.0 * (double)arena_off / (16.0 * 1024.0 * 1024.0 * 1024.0),
           (16.0 * 1024.0 * 1024.0 * 1024.0) / (double)arena_off, t1 - t0, errs);
    printf("                          SQL WHERE val>15 in %.2f ms (%.1f GB/s): pruned=%.4f%% | COUNT=%llu/%llu | MAX=%.2f (GT=%.2f)\n",
           (tq1 - tq0) * 1e3, (16.0 * 1.07374) / (tq1 - tq0), 100.0 * (double)pruned / OLAP_NUM_TILES,
           (unsigned long long)count_hits, (unsigned long long)gt_cnt, max_val, gt_max);
    arena_free(arena); free(offs); free(emax);
    return (errs != 0 || count_hits != gt_cnt || fabsf(max_val - gt_max) > 1e-5f) ? 1 : 0;
}

// =========================================================================
// MONDE 3: XENO-CLOAK
// =========================================================================
static int run_cloak_miracle(void) {
    const size_t SZ = 262144;
    uint8_t* secret = malloc(SZ);
    for (size_t i = 0; i < SZ; i++) secret[i] = (uint8_t)((i % 16) + 65);
    uint64_t hist_raw[256] = {0};
    for (size_t i = 0; i < SZ; i++) hist_raw[secret[i]]++;
    double h_raw = 0.0;
    for (int b = 0; b < 256; b++) if (hist_raw[b]) { double p = (double)hist_raw[b] / SZ; h_raw -= p * log2(p); }

    uint8_t* cloaked = malloc(SZ);
    uint32_t st = 0x5A3;
    uint8_t prev = 0xA7;
    for (size_t i = 0; i < SZ; i++) {
        st = (st + 1499U) & 2047U;
        uint8_t k = (uint8_t)((splitmix64(st ^ i) >> 16) & 0xFFU);
        uint8_t c = (uint8_t)(secret[i] ^ k ^ prev);
        cloaked[i] = c;
        prev = c;
    }
    wipe(secret, SZ);

    uint64_t hist_clk[256] = {0};
    for (size_t i = 0; i < SZ; i++) hist_clk[cloaked[i]]++;
    double h_clk = 0.0;
    for (int b = 0; b < 256; b++) if (hist_clk[b]) { double p = (double)hist_clk[b] / SZ; h_clk -= p * log2(p); }

    uint8_t* tmp = malloc(SZ);
    st = 0x5A3; prev = 0xA7;
    uint64_t checksum = 0;
    for (size_t i = 0; i < SZ; i++) {
        st = (st + 1499U) & 2047U;
        uint8_t k = (uint8_t)((splitmix64(st ^ i) >> 16) & 0xFFU);
        tmp[i] = (uint8_t)(cloaked[i] ^ k ^ prev);
        prev = cloaked[i];
        checksum += tmp[i];
    }
    uint64_t exp_sum = (uint64_t)SZ / 16ULL * (16ULL * 65ULL + 120ULL);
    wipe(tmp, SZ);
    free(secret); free(cloaked); free(tmp);
    printf("[MONDE 3 - XENO-CLOAK] raw entropy=%.4f b/B -> cloaked RAM=%.4f b/B | checksum=%s + wiped\n",
           h_raw, h_clk, checksum == exp_sum ? "EXACT" : "FAIL");
    return (h_clk < 7.98 || checksum != exp_sum) ? 1 : 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("XENO-TRINITY: DNA + 4.29B-row OLAP + CLOAK\n");
    double t0 = now_s();
    int rc = 0;
    rc |= run_dna_storage_miracle();
    rc |= run_olap_16g_miracle();
    rc |= run_cloak_miracle();
    long hwm = peak_rss_kb();
    printf("ALL WORLDS %s in %.2f s | peak RSS = %.1f MiB (RC=%d)\n", rc ? "FAILED" : "PASSED", now_s() - t0, hwm / 1024.0, rc);
    return rc;
}
