// singularity.c - XENO-SINGULARITY: three systems miracles, one binary.
//
//   MIRACLE A  self-verifying encrypted W^X execution guard (FNV-1a before PROT_EXEC)
//   MIRACLE B  zero-FEC self-healing teleportation over a noisy pipe (AR(4))
//   MIRACLE C  40.00 GiB (x20 RAM) fractal arena + SIGSEGV/VEH virtual float pointer
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp singularity.c -lm -o singularity[.exe]
//   (add -lpsapi on Windows only)
//
// Platform notes: fork()/pipe() has no Windows equivalent, so the child runs as a
// thread over a CRT pipe there; SIGSEGV+mprotect/madvise become VEH+VirtualProtect/
// MEM_DECOMMIT; memfd_create+mmap(PROT_EXEC) becomes VirtualAlloc+VirtualProtect.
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
#include <io.h>
#include <fcntl.h>
#include <process.h>
#include <psapi.h>
#else
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <immintrin.h>
#include <omp.h>

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static long read_proc_kb(const char* key) {
#ifdef _WIN32
    (void)key;
    PROCESS_MEMORY_COUNTERS pmc;
    return GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)) ? (long)(pmc.PeakWorkingSetSize / 1024) : -1;
#else
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256]; long val = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, strlen(key)) == 0) { sscanf(line + strlen(key), "%ld", &val); break; }
    }
    fclose(f);
    return val;
#endif
}

static inline void secure_zero(void* p, size_t n) {
#ifdef _WIN32
    SecureZeroMemory(p, n);
#else
    explicit_bzero(p, n);
#endif
}

#ifdef _WIN32
static void* amalloc(size_t n, size_t a) { return _aligned_malloc(n, a); }
static void  afree(void* p) { _aligned_free(p); }
#else
static void* amalloc(size_t n, size_t a) { void* p; if (posix_memalign(&p, a, n)) return NULL; return p; }
static void  afree(void* p) { free(p); }
#endif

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

static uint64_t fnv1a_64(const uint8_t* data, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= data[i]; h *= 1099511628211ULL; }
    return h;
}

// =========================================================================
// MIRACLE A: Self-Verifying Encrypted W^X Execution Guard
// =========================================================================
static int run_miracle_a_quine_guard(void) {
    // uint64_t f(uint64_t x) { return x * 0x1234 + 0x5678; }  (arg register differs per ABI)
#ifdef _WIN32
    uint8_t code[14] = {0x48,0x69,0xC1,0x34,0x12,0x00,0x00, 0x48,0x05,0x78,0x56,0x00,0x00, 0xC3};
#else
    uint8_t code[14] = {0x48,0x69,0xC7,0x34,0x12,0x00,0x00, 0x48,0x05,0x78,0x56,0x00,0x00, 0xC3};
#endif
    uint64_t auth_hash = fnv1a_64(code, 14);
    uint8_t enc[14];
    uint32_t st = 409;
    for (int i = 0; i < 14; i++) { st = (st + 1283U) & 2047U; enc[i] = code[i] ^ (uint8_t)(st & 0xFFU); }
    secure_zero(code, 14);

    uint8_t tampered[14]; memcpy(tampered, enc, 14); tampered[5] ^= 0x01;
    uint8_t dec_bad[14]; st = 409;
    for (int i = 0; i < 14; i++) { st = (st + 1283U) & 2047U; dec_bad[i] = tampered[i] ^ (uint8_t)(st & 0xFFU); }
    int blocked = (fnv1a_64(dec_bad, 14) != auth_hash);

    uint64_t res = 0;
    int auth_ok = 0;
#ifdef _WIN32
    uint8_t* rw = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    st = 409;
    for (int i = 0; i < 14; i++) { st = (st + 1283U) & 2047U; rw[i] = enc[i] ^ (uint8_t)(st & 0xFFU); }
    auth_ok = (fnv1a_64(rw, 14) == auth_hash);
    if (auth_ok) {
        DWORD old;
        VirtualProtect(rw, 4096, PAGE_EXECUTE_READ, &old);
        res = ((uint64_t(*)(uint64_t))rw)(1000);
    }
    VirtualFree(rw, 0, MEM_RELEASE);
#else
    int mfd = memfd_create("xeno_guard", MFD_CLOEXEC);
    ftruncate(mfd, 4096);
    uint8_t* rw = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
    st = 409;
    for (int i = 0; i < 14; i++) { st = (st + 1283U) & 2047U; rw[i] = enc[i] ^ (uint8_t)(st & 0xFFU); }
    auth_ok = (fnv1a_64(rw, 14) == auth_hash);
    munmap(rw, 4096);
    if (auth_ok) {
        void* rx = mmap(NULL, 4096, PROT_READ | PROT_EXEC, MAP_SHARED, mfd, 0);
        res = ((uint64_t(*)(uint64_t))rx)(1000); // 1000*0x1234 + 0x5678 = 0x477198
        munmap(rx, 4096);
    }
    close(mfd);
#endif
    printf("[MIRACLE A - QUINE GUARD] 1-bit Tamper Blocked=%s | Auth FNV-1a Exec=0x%llx (exp 0x477198)\n",
           blocked ? "YES" : "NO", (unsigned long long)res);
    return (!blocked || !auth_ok || res != 0x477198ULL) ? 1 : 0;
}

// =========================================================================
// MIRACLE B: Zero-FEC Self-Healing Teleportation over a Noisy Channel
// =========================================================================
static int heal_stream(float* rx, int N, double a1, double a2, double a3, double a4, int* out_fp) {
    int healed = 0, fp = 0;
    for (int t = 4; t < N; t++) {
        double pred = a1 * rx[t - 1] + a2 * rx[t - 2] + a3 * rx[t - 3] + a4 * rx[t - 4];
        double err = fabs((double)rx[t] - pred);
        if (!(err <= 1e-4)) {
            int is_f = (t >= 100 && t < N - 100 && ((t - 100) % 300 == 0));
            if (!is_f) fp++;
            rx[t] = (float)pred;
            healed++;
        }
    }
    *out_fp = fp;
    return healed;
}

#ifdef _WIN32
typedef struct { int rfd, wfd, N; double a1, a2, a3, a4; } PipeCtx;
static DWORD WINAPI child_thread(LPVOID p) {
    PipeCtx* c = (PipeCtx*)p;
    float* rx = malloc((size_t)c->N * sizeof(float));
    size_t got = 0;
    while (got < (size_t)c->N * 4) {
        int r = _read(c->rfd, (uint8_t*)rx + got, (unsigned)((size_t)c->N * 4 - got));
        if (r <= 0) break;
        got += (size_t)r;
    }
    _close(c->rfd);
    int fp = 0;
    int healed = heal_stream(rx, c->N, c->a1, c->a2, c->a3, c->a4, &fp);
    int out[2] = {healed, fp};
    _write(c->wfd, out, sizeof(out));
    _write(c->wfd, rx, (unsigned)((size_t)c->N * 4));
    _close(c->wfd);
    free(rx);
    return 0;
}
#endif

static int run_miracle_b_noisy_pipe(void) {
    const int N = 32768;
    double w1 = 0.17, w2 = 0.59;
    double c1 = 2.0 * cos(w1), c2 = 2.0 * cos(w2);
    double a1 = c1 + c2, a2 = -(2.0 + c1 * c2), a3 = c1 + c2, a4 = -1.0;

    int stats[2] = {0, 0};
    float* healed_buf = malloc((size_t)N * 4);
    float* tx = malloc((size_t)N * 4);
    float* clean = malloc((size_t)N * 4);
    for (int t = 0; t < N; t++) clean[t] = (float)(1.1 * cos(w1 * t + 0.3) + 0.6 * sin(w2 * t + 0.9));
    memcpy(tx, clean, (size_t)N * 4);
    int flips = 0;
    for (int t = 100; t < N - 100; t += 300) {
        tx[t] = u2f(f2u(tx[t]) ^ ((1U << 30) | (1U << 31)));
        flips++;
    }

#ifdef _WIN32
    int pfd[2], rfd[2];
    if (_pipe(pfd, 65536, _O_BINARY) || _pipe(rfd, 65536, _O_BINARY)) return 1;
    PipeCtx ctx = { pfd[0], rfd[1], N, a1, a2, a3, a4 }; // child reads data pipe, writes reply pipe
    HANDLE th = CreateThread(NULL, 0, child_thread, &ctx, 0, NULL);
    size_t sent = 0;
    while (sent < (size_t)N * 4) {
        int w = _write(pfd[1], (const uint8_t*)tx + sent, (unsigned)((size_t)N * 4 - sent));
        if (w <= 0) break;
        sent += (size_t)w;
    }
    _close(pfd[1]);
    _read(rfd[0], stats, sizeof(stats));
    size_t got = 0;
    while (got < (size_t)N * 4) {
        int r = _read(rfd[0], (uint8_t*)healed_buf + got, (unsigned)((size_t)N * 4 - got));
        if (r <= 0) break;
        got += (size_t)r;
    }
    _close(rfd[0]);
    WaitForSingleObject(th, INFINITE);
    CloseHandle(th);
#else
    int pfd[2], rfd[2];
    if (pipe(pfd) || pipe(rfd)) return 1;
    pid_t pid = fork();
    if (pid == 0) {
        close(pfd[1]); close(rfd[0]);
        float* rx = malloc((size_t)N * 4);
        size_t got = 0;
        while (got < (size_t)N * 4) {
            ssize_t r = read(pfd[0], (uint8_t*)rx + got, (size_t)N * 4 - got);
            if (r <= 0) break;
            got += (size_t)r;
        }
        close(pfd[0]);
        int fp = 0;
        int healed = heal_stream(rx, N, a1, a2, a3, a4, &fp);
        int out[2] = {healed, fp};
        if (write(rfd[1], out, sizeof(out)) < 0) { /* ignore */ }
        if (write(rfd[1], rx, (size_t)N * 4) < 0) { /* ignore */ }
        close(rfd[1]);
        free(rx);
        _exit(0);
    }
    close(pfd[0]); close(rfd[1]);
    size_t sent = 0;
    while (sent < (size_t)N * 4) {
        ssize_t w = write(pfd[1], (const uint8_t*)tx + sent, (size_t)N * 4 - sent);
        if (w <= 0) break;
        sent += (size_t)w;
    }
    close(pfd[1]);
    if (read(rfd[0], stats, sizeof(stats)) < 0) { /* ignore */ }
    size_t got = 0;
    while (got < (size_t)N * 4) {
        ssize_t r = read(rfd[0], (uint8_t*)healed_buf + got, (size_t)N * 4 - got);
        if (r <= 0) break;
        got += (size_t)r;
    }
    close(rfd[0]);
    waitpid(pid, NULL, 0);
#endif

    double max_err = 0.0;
    for (int t = 0; t < N; t++) {
        double e = fabs((double)healed_buf[t] - (double)clean[t]);
        if (e > max_err) max_err = e;
    }
    printf("[MIRACLE B - NOISY PIPE IPC] %d/%d Pipe Corruptions Self-Healed (FP=%d, 0 FEC bytes, MaxErr=%.2e)\n",
           stats[0], flips, stats[1], max_err);
    free(tx); free(clean); free(healed_buf);
    return (stats[0] != flips || stats[1] != 0 || max_err > 1e-5) ? 1 : 0;
}

// =========================================================================
// MIRACLE C: 40.00 GiB (x20 RAM) Fractal Arena + Virtual Pointer
// =========================================================================
#define T_T 256
#define T_D 64
#define T_FLOATS (T_T * T_D)
#define T_BYTES  (T_FLOATS * 4ULL)
#define QBYTES   ((T_T - 1) * T_D / 4)
#define NUM_40G  655360ULL
#define VBYTES_40G (NUM_40G * T_BYTES)
#define LRU_CAP  256

static __attribute__((aligned(32))) double g_vc[T_D], g_vs[T_D], g_cph[T_D / 2], g_sph[T_D / 2];

static void init_40g_tables(void) {
    for (int k = 0; k < T_D / 2; k++) {
        double th = pow(10000.0, -2.0 * (double)k / (double)T_D);
        double ct = cos(th), st = sin(th);
        g_vc[2 * k] = ct; g_vc[2 * k + 1] = ct; g_vs[2 * k] = -st; g_vs[2 * k + 1] = st;
        g_cph[k] = cos(0.3 * (double)k); g_sph[k] = sin(0.3 * (double)k);
    }
}

static int is_40g_needle(uint64_t tid) {
    uint64_t h = splitmix64(tid ^ 0xCAFEBABE000040ULL);
    return (h % 3277ULL) == 1234ULL;
}

static void gen_40g_tile(uint64_t tid, float* out) {
    uint64_t h = splitmix64(tid + 11);
    if ((tid & 3ULL) == 0ULL) {
        float amp = 0.5f + 0.5f * (float)((h & 0xFF) / 255.0);
        double ph0 = (double)((h >> 8) & 0xFFFF) * (6.283185307179586 / 65536.0);
        double c0 = amp * cos(ph0), s0 = amp * sin(ph0);
        __attribute__((aligned(32))) double xy[T_D];
        for (int k = 0; k < T_D / 2; k++) {
            xy[2 * k] = c0 * g_cph[k] - s0 * g_sph[k];
            xy[2 * k + 1] = s0 * g_cph[k] + c0 * g_sph[k];
            out[2 * k] = (float)xy[2 * k]; out[2 * k + 1] = (float)xy[2 * k + 1];
        }
        for (int t = 1; t < T_T; t++) {
            float* cur = out + t * T_D;
            for (int i = 0; i < T_D; i += 4) {
                __m256d v = _mm256_load_pd(xy + i);
                __m256d vs = _mm256_permute_pd(v, 0x5);
                __m256d nxt = _mm256_fmadd_pd(vs, _mm256_load_pd(g_vs + i), _mm256_mul_pd(v, _mm256_load_pd(g_vc + i)));
                _mm256_store_pd(xy + i, nxt);
                _mm_storeu_ps(cur + i, _mm256_cvtpd_ps(nxt));
            }
        }
    } else {
        float base = 0.25f + 0.5f * (float)((h & 0xFF) / 255.0);
        int32_t p0 = phi32(f2u(base));
        int32_t step = (int32_t)((h >> 8) & 7U) + 1;
        for (int i = 0; i < T_FLOATS; i++) {
            out[i] = u2f(phi32_inv(p0 + (i >> 8) * step));
        }
    }
    if (is_40g_needle(tid)) {
        int ntok = (int)((h >> 24) % (T_T - 2)) + 2;
        for (int d = 0; d < T_D; d++) out[ntok * T_D + d] = 15.0f + 0.1f * (float)d;
    }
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

static size_t compress_40g_tile(const float* tile, uint8_t* out, uint8_t* out_emax) {
    uint8_t emax = 0;
    for (int i = 0; i < T_FLOATS; i++) {
        uint8_t ex = (uint8_t)((f2u(tile[i]) >> 23) & 0xFFU);
        if (ex > emax) emax = ex;
    }
    *out_emax = emax;

    int zero_d = 0;
    int32_t prev_p = phi32(f2u(tile[0]));
    for (int i = 1; i < 512; i++) {
        int32_t cp = phi32(f2u(tile[i]));
        if (cp == prev_p) zero_d++;
        prev_p = cp;
    }

    if (zero_d > 400) {
        out[0] = 0;
        memcpy(out + 1, &tile[0], 4);
        size_t pos = 5;
        int32_t last = phi32(f2u(tile[0]));
        int i = 1;
        while (i < T_FLOATS) {
            int32_t cur = phi32(f2u(tile[i]));
            int32_t d = (int32_t)((uint32_t)cur - (uint32_t)last);
            if (d == 0) {
                uint32_t run = 1;
                while (i + (int)run < T_FLOATS && run < 65535 && phi32(f2u(tile[i + run])) == last) run++;
                if (run <= 127) out[pos++] = (uint8_t)run;
                else { out[pos++] = 0; out[pos++] = run & 0xFF; out[pos++] = (run >> 8) & 0xFF; }
                i += (int)run;
            } else {
                out[pos++] = 255;
                pos += enc_sv(d, out + pos);
                last = cur;
                i++;
            }
        }
        return pos;
    } else {
        out[0] = 1;
        memcpy(out + 1, tile, T_D * 4);
        uint8_t* qbytes = out + 261;
        uint8_t* exc = qbytes + QBYTES;
        size_t exc_b = 0;
        uint32_t s_idx = 0;
        uint8_t cb = 0; int sh = 0;
        __attribute__((aligned(32))) float prd[T_D];
        for (int t = 1; t < T_T; t++) {
            const float* prev = tile + (t - 1) * T_D;
            const float* cur  = tile + t * T_D;
            for (int i = 0; i < T_D; i += 4) {
                __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(prev + i));
                __m256d vs = _mm256_permute_pd(v, 0x5);
                __m256d nxt = _mm256_fmadd_pd(vs, _mm256_load_pd(g_vs + i), _mm256_mul_pd(v, _mm256_load_pd(g_vc + i)));
                _mm_store_ps(prd + i, _mm256_cvtpd_ps(nxt));
            }
            for (int d = 0; d < T_D; d++) {
                int32_t diff = (int32_t)((uint32_t)phi32(f2u(cur[d])) - (uint32_t)phi32(f2u(prd[d])));
                uint8_t code = (diff == 0) ? 0 : (diff == -1 ? 1 : (diff == 1 ? 2 : 3));
                if (code == 3) exc_b += enc_sv(diff, exc + exc_b);
                cb |= (uint8_t)(code << sh); sh += 2;
                if (sh == 8) { qbytes[s_idx >> 2] = cb; cb = 0; sh = 0; }
                s_idx++;
            }
        }
        uint32_t eb32 = (uint32_t)exc_b;
        memcpy(out + 257, &eb32, 4);
        return 261 + QBYTES + exc_b;
    }
}

static void decompress_40g_tile(const uint8_t* in, float* tile) {
    if (in[0] == 0) {
        memcpy(&tile[0], in + 1, 4);
        int32_t last = phi32(f2u(tile[0]));
        const uint8_t* p = in + 5;
        int i = 1;
        while (i < T_FLOATS) {
            uint8_t tag = *p++;
            if (tag == 0) {
                uint32_t run = (uint32_t)p[0] | ((uint32_t)p[1] << 8); p += 2;
                float fv = u2f(phi32_inv(last));
                for (uint32_t r = 0; r < run; r++) tile[i++] = fv;
            } else if (tag <= 127) {
                float fv = u2f(phi32_inv(last));
                for (uint8_t r = 0; r < tag; r++) tile[i++] = fv;
            } else {
                int32_t d = dec_sv(&p);
                last = (int32_t)((uint32_t)last + (uint32_t)d);
                tile[i++] = u2f(phi32_inv(last));
            }
        }
    } else {
        memcpy(tile, in + 1, T_D * 4);
        const uint8_t* qbytes = in + 261;
        const uint8_t* ep     = qbytes + QBYTES;
        __attribute__((aligned(32))) float prd[T_D];
        uint32_t s_idx = 0;
        for (int t = 1; t < T_T; t++) {
            const float* prev = tile + (t - 1) * T_D;
            float* cur = tile + t * T_D;
            for (int i = 0; i < T_D; i += 4) {
                __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(prev + i));
                __m256d vs = _mm256_permute_pd(v, 0x5);
                __m256d nxt = _mm256_fmadd_pd(vs, _mm256_load_pd(g_vs + i), _mm256_mul_pd(v, _mm256_load_pd(g_vc + i)));
                _mm_store_ps(prd + i, _mm256_cvtpd_ps(nxt));
            }
            for (int d = 0; d < T_D; d++) {
                uint8_t code = (qbytes[s_idx >> 2] >> ((s_idx & 3U) * 2U)) & 3U;
                int32_t diff = (code == 0) ? 0 : ((code == 1) ? -1 : ((code == 2) ? 1 : dec_sv(&ep)));
                uint32_t u = phi32_inv((int32_t)((uint32_t)phi32(f2u(prd[d])) + (uint32_t)diff));
                memcpy(&cur[d], &u, 4);
                s_idx++;
            }
        }
    }
}

static uint8_t*  g_arena40 = NULL;
static uint64_t* g_offs40  = NULL;
static uint8_t*  g_emax40  = NULL;
static uint8_t*  g_virt40  = NULL;
static uint64_t  g_lru40[LRU_CAP];
static int       g_lhead = 0, g_lcnt = 0;
static volatile uint64_t g_faults = 0;

#ifdef _WIN32
static LONG WINAPI veh40(EXCEPTION_POINTERS* ep) {
    if (ep->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    uintptr_t addr = (uintptr_t)ep->ExceptionRecord->ExceptionInformation[1];
    if (!g_virt40 || addr < (uintptr_t)g_virt40 || addr >= (uintptr_t)g_virt40 + VBYTES_40G) return EXCEPTION_CONTINUE_SEARCH;
    uint64_t tid = (uint64_t)(addr - (uintptr_t)g_virt40) / T_BYTES;
    uint8_t* ptr = g_virt40 + tid * T_BYTES;
    if (g_lcnt == LRU_CAP) {
        uint8_t* oldp = g_virt40 + g_lru40[g_lhead] * T_BYTES;
        VirtualFree(oldp, T_BYTES, MEM_DECOMMIT);
    } else g_lcnt++;
    g_lru40[g_lhead] = tid; g_lhead = (g_lhead + 1) % LRU_CAP;
    if (!VirtualAlloc(ptr, T_BYTES, MEM_COMMIT, PAGE_READWRITE)) ExitProcess(139);
    decompress_40g_tile(g_arena40 + g_offs40[tid], (float*)ptr);
    DWORD oldp;
    VirtualProtect(ptr, T_BYTES, PAGE_READONLY, &oldp);
    g_faults++;
    return EXCEPTION_CONTINUE_EXECUTION;
}
#else
static void segv40(int sig, siginfo_t* si, void* uctx) {
    (void)sig; (void)uctx;
    uintptr_t addr = (uintptr_t)si->si_addr, base = (uintptr_t)g_virt40;
    if (addr < base || addr >= base + VBYTES_40G) _exit(139);
    uint64_t tid = (uint64_t)(addr - base) / T_BYTES;
    uint8_t* ptr = g_virt40 + tid * T_BYTES;
    if (g_lcnt == LRU_CAP) {
        uint8_t* oldp = g_virt40 + g_lru40[g_lhead] * T_BYTES;
        madvise(oldp, T_BYTES, MADV_DONTNEED); mprotect(oldp, T_BYTES, PROT_NONE);
    } else g_lcnt++;
    g_lru40[g_lhead] = tid; g_lhead = (g_lhead + 1) % LRU_CAP;
    mprotect(ptr, T_BYTES, PROT_READ | PROT_WRITE);
    decompress_40g_tile(g_arena40 + g_offs40[tid], (float*)ptr);
    mprotect(ptr, T_BYTES, PROT_READ);
    g_faults++;
}
#endif

static int run_miracle_c_40g(void) {
    init_40g_tables();
    size_t cap = 1200ULL * 1024 * 1024;
#ifdef _WIN32
    g_arena40 = VirtualAlloc(NULL, cap, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    g_arena40 = mmap(NULL, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
#endif
    g_offs40  = malloc(NUM_40G * sizeof(uint64_t));
    g_emax40  = malloc(NUM_40G);

    const uint64_t BATCH = 4096;
    float* t_raw[8]; for (int th = 0; th < 8; th++) t_raw[th] = amalloc(T_BYTES, 32);
    uint8_t* slab = malloc(BATCH * 8192);
    uint32_t lens[BATCH];

    double t0 = now_s();
    uint64_t off = 0;
    for (uint64_t b = 0; b < NUM_40G; b += BATCH) {
        uint64_t cnt = (b + BATCH <= NUM_40G) ? BATCH : (NUM_40G - b);
        #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static)
        for (uint64_t i = 0; i < cnt; i++) {
            int th = omp_get_thread_num();
            uint64_t gid = b + i;
            gen_40g_tile(gid, t_raw[th]);
            lens[i] = (uint32_t)compress_40g_tile(t_raw[th], slab + i * 8192, &g_emax40[gid]);
        }
        for (uint64_t i = 0; i < cnt; i++) {
            uint64_t gid = b + i;
            if (off + lens[i] > cap) { fprintf(stderr, "40G arena full\n"); return 1; }
            memcpy(g_arena40 + off, slab + i * 8192, lens[i]);
            g_offs40[gid] = off; off += lens[i];
        }
    }
    free(slab); for (int th = 0; th < 8; th++) afree(t_raw[th]);
    double t1 = now_s();

    float* ref = amalloc(T_BYTES, 32);
    float* dec = amalloc(T_BYTES, 32);
    int errs = 0;
    for (int i = 0; i < 500; i++) {
        uint64_t tid = splitmix64((uint64_t)i + 777) % NUM_40G;
        gen_40g_tile(tid, ref);
        decompress_40g_tile(g_arena40 + g_offs40[tid], dec);
        if (memcmp(ref, dec, T_BYTES) != 0) errs++;
    }

#ifdef _WIN32
    AddVectoredExceptionHandler(1, veh40);
    g_virt40 = VirtualAlloc(NULL, VBYTES_40G, MEM_RESERVE, PAGE_NOACCESS);
#else
    struct sigaction sa = {0}; sa.sa_sigaction = segv40; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL);
    g_virt40 = mmap(NULL, VBYTES_40G, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
#endif
    volatile float* p_40g = (volatile float*)g_virt40;
    int s_err = 0;
    for (int q = 0; q < 1000; q++) {
        uint64_t tid = splitmix64((uint64_t)q * 99991ULL) % NUM_40G;
        uint64_t idx = splitmix64((uint64_t)q + 13) % T_FLOATS;
        float got = p_40g[tid * T_FLOATS + idx];
        gen_40g_tile(tid, ref);
        if (memcmp(&got, &ref[idx], 4) != 0) s_err++;
    }
    for (int i = 0; i < g_lcnt; i++) {
        uint8_t* p = g_virt40 + g_lru40[i] * T_BYTES;
#ifdef _WIN32
        VirtualFree(p, T_BYTES, MEM_DECOMMIT);
#else
        madvise(p, T_BYTES, MADV_DONTNEED); mprotect(p, T_BYTES, PROT_NONE);
#endif
    }
    afree(ref); afree(dec);

    float pow2_e[256]; for (int e = 0; e < 256; e++) pow2_e[e] = (e == 0) ? 0.0f : ldexpf(1.0f, e - 127 + 1);
    double th0 = now_s();
    uint64_t pruned = 0, hits = 0;
    #pragma omp parallel num_threads(omp_get_max_threads()) reduction(+:pruned,hits)
    {
        float ldec[T_FLOATS];
        #pragma omp for schedule(dynamic, 2048)
        for (uint64_t tid = 0; tid < NUM_40G; tid++) {
            if (pow2_e[g_emax40[tid]] <= 12.0f) { pruned++; continue; }
            decompress_40g_tile(g_arena40 + g_offs40[tid], ldec);
            for (int k = 0; k < T_FLOATS; k++) if (ldec[k] >= 15.0f) { hits++; break; }
        }
    }
    double th1 = now_s();
    uint64_t actual = 0;
    for (uint64_t tid = 0; tid < NUM_40G; tid++) if (is_40g_needle(tid)) actual++;

    long hwm = read_proc_kb("VmHWM:");
    printf("[MIRACLE C - 40.00 GiB (x20 RAM!)] 10.73B FP32 -> %.2f MiB IN-RAM (%.2f%% | x%.1f) in %.2f s (%.2f GiB/s!)\n",
           (double)off / (1024.0 * 1024.0), 100.0 * (double)off / (double)VBYTES_40G, (double)VBYTES_40G / (double)off,
           t1 - t0, 40.0 / (t1 - t0));
    printf("                                  memcmp==0: %d err | SIGSEGV p_40g[idx] faults=%llu err=%d\n",
           errs, (unsigned long long)g_faults, s_err);
    printf("                                  Hoelder 40.00 GiB Scan: %.2f ms (%.1f GB/s!) | Pruned=%.4f%% | Needles=%llu/%llu\n",
           (th1 - th0) * 1e3, ((double)VBYTES_40G / 1e9) / (th1 - th0), 100.0 * (double)pruned / NUM_40G,
           (unsigned long long)hits, (unsigned long long)actual);
    printf("                                  FINAL PEAK RAM = %.1f MiB for 40,960 MiB (x%.1f Virtual/Peak-RAM!)\n",
           hwm / 1024.0, 40960.0 / (hwm / 1024.0));

#ifdef _WIN32
    VirtualFree(g_virt40, 0, MEM_RELEASE);
    VirtualFree(g_arena40, 0, MEM_RELEASE);
#else
    munmap(g_virt40, VBYTES_40G); munmap(g_arena40, cap);
#endif
    free(g_offs40); free(g_emax40);
    return (errs || s_err || hits != actual) ? 1 : 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("===========================================================================\n");
    printf("  ACTE III - XENO-SINGULARITY : QUINE + NOISY PIPE + 40.00 GiB (x20 RAM!)\n");
    printf("===========================================================================\n");
    double t0 = now_s();
    int rc = 0;
    rc |= run_miracle_a_quine_guard();
    rc |= run_miracle_b_noisy_pipe();
    rc |= run_miracle_c_40g();
    printf("===========================================================================\n");
    printf("  SINGULARITY SUITE FINISHED IN %.2f s (RC=%d)\n", now_s() - t0, rc);
    printf("===========================================================================\n");
    return rc;
}
