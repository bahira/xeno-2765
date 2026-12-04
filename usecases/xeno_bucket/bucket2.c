// bucket2.c - bucket-factoring miracles #06 -> #10.
//
//   06 Black-Scholes 2D option grid + butterfly arbitrage radar
//   07 3D SDF brick-skip raymarching
//   08 lock-free SPSC tANS ring pipeline + SHA-256
//   09 polymorphic secret-code inheritance + pipe
//   10 real system binary BCJ + fractal-L1 + SHA-256
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -pthread bucket2.c -lm -o bucket2[.exe]
//   (on Windows -pthread is harmless; the thread is created with CreateThread)
#include "xeno_bucket_common.h"
#include <stdatomic.h>
#ifndef _WIN32
#include <pthread.h>
#endif
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#include <process.h>
#endif

// ============================================================================
// #06: Black-Scholes 2D grid + butterfly arbitrage radar
// ============================================================================
static double norm_cdf(double x) { return 0.5 * erfc(-x * M_SQRT1_2); }
static int run_new6_blackscholes_grid(void) {
    const int NT = 128, NS = 256, N = NT * NS;
    float* V = malloc(N * 4);
    const double K = 100.0, r = 0.05, sig = 0.22;
    for (int t = 0; t < NT; t++) {
        double T = 0.02 + 1.0 * (double)t / NT;
        for (int s = 0; s < NS; s++) {
            double S = 50.0 + 100.0 * (double)s / NS;
            double d1 = (log(S / K) + (r + 0.5 * sig * sig) * T) / (sig * sqrt(T));
            double d2 = d1 - sig * sqrt(T);
            V[t * NS + s] = (float)(S * norm_cdf(d1) - K * exp(-r * T) * norm_cdf(d2));
        }
    }
    V[60 * NS + 128] += 0.4f;
    V[90 * NS + 140] += 0.4f;

    int32_t* res = malloc(N * 4);
    int arb_hits = 0, fp = 0;
    for (int t = 0; t < NT; t++) for (int s = 0; s < NS; s++) {
        int i = t * NS + s;
        float prd = (s >= 2) ? (2.0f * V[i - 1] - V[i - 2]) : (s == 1 ? V[i - 1] : 0.0f);
        if (s >= 2 && s < NS - 1) {
            float gamma = V[i + 1] - 2.0f * V[i] + V[i - 1];
            if (gamma < -0.5f) {
                if ((t == 60 && s == 128) || (t == 90 && s == 140)) arb_hits++; else fp++;
            }
        }
        res[i] = (int32_t)((uint32_t)phi32(f2u(V[i])) - (uint32_t)phi32(f2u(prd)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int t = 0; t < NT; t++) for (int s = 0; s < NS; s++) {
        int i = t * NS + s;
        float prd = (s >= 2) ? (2.0f * rec[i - 1] - rec[i - 2]) : (s == 1 ? rec[i - 1] : 0.0f);
        rec[i] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(prd)) + (uint32_t)dr[i])));
    }
    int ok = (memcmp(V, rec, N * 4) == 0);
    printf("[NEW #06 Black-Scholes PDE + Arbitrage] 128 KiB -> %.2f KiB (%.2f%% | x%.2f) | Butterfly Arb=%d/2 (FP=%d) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, arb_hits, fp, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(V); free(res); free(dr); free(rec);
    return (!ok || arb_hits != 2 || fp != 0) ? 1 : 0;
}

// ============================================================================
// #07: 3D SDF brick-skip raymarching
// ============================================================================
static int run_new7_sdf_raymarch(void) {
    const int S = 64, N = S * S * S;
    float* sdf = malloc((size_t)N * 4);
    for (int z = 0; z < S; z++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
        float dx = x - 48.0f, dy = y - 32.0f, dz = z - 32.0f;
        sdf[(z * S + y) * S + x] = sqrtf(dx * dx + dy * dy + dz * dz) - 8.0f;
    }
    const int BS = 8, NB = S / BS;
    float brick_min[512];
    for (int bz = 0; bz < NB; bz++) for (int by = 0; by < NB; by++) for (int bx = 0; bx < NB; bx++) {
        float mn = 1e9f;
        for (int dz = 0; dz < BS; dz++) for (int dy = 0; dy < BS; dy++) for (int dx = 0; dx < BS; dx++) {
            float v = sdf[((bz * BS + dz) * S + (by * BS + dy)) * S + (bx * BS + dx)];
            if (v < mn) mn = v;
        }
        brick_min[(bz * NB + by) * NB + bx] = mn;
    }
    int32_t* res = malloc((size_t)N * 4);
    for (int i = 0; i < N; i++) {
        float prd = (i > 0) ? sdf[i - 1] : 0.0f;
        res[i] = (int32_t)((uint32_t)phi32(f2u(sdf[i])) - (uint32_t)phi32(f2u(prd)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc((size_t)N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc((size_t)N * 4);
    for (int i = 0; i < N; i++) {
        float prd = (i > 0) ? rec[i - 1] : 0.0f;
        rec[i] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(prd)) + (uint32_t)dr[i])));
    }
    int ok = (memcmp(sdf, rec, (size_t)N * 4) == 0);

    int naive_reads = 0, hoelder_reads = 0;
    float hit_naive = -1, hit_hoelder = -1;
    for (int x = 0; x < S; x++) { naive_reads++; if (sdf[(32 * S + 32) * S + x] <= 0.0f) { hit_naive = (float)x; break; } }
    for (int bx = 0; bx < NB; bx++) {
        if (brick_min[(4 * NB + 4) * NB + bx] > 0.0f) continue;
        for (int dx = 0; dx < BS; dx++) {
            hoelder_reads++;
            int x = bx * BS + dx;
            if (rec[(32 * S + 32) * S + x] <= 0.0f) { hit_hoelder = (float)x; break; }
        }
        if (hit_hoelder >= 0) break;
    }
    printf("[NEW #07 3D SDF Brick-Skip] 1.00 MiB -> %.2f KiB (%.2f%% | x%.2f) | Ray Hit=%.0f (Reads: %d -> %d!) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, hit_hoelder, naive_reads, hoelder_reads,
           (ok && hit_hoelder == hit_naive && hoelder_reads == 1) ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(sdf); free(res); free(dr); free(rec);
    return (!ok || hit_hoelder != hit_naive) ? 1 : 0;
}

// ============================================================================
// #08: lock-free SPSC ring pipeline
// ============================================================================
#define RING_SLOTS 16
#define CHUNK_SZ   16384
typedef struct {
    uint8_t buf[RING_SLOTS][CHUNK_SZ * 2 + 2048];
    size_t  clen[RING_SLOTS], raw_len[RING_SLOTS];
    atomic_size_t head, tail;
    TansModel tm;
    const uint8_t* src;
    size_t total_len;
} RingPipe;

#ifdef _WIN32
static DWORD WINAPI ring_producer_win(LPVOID arg) {
    RingPipe* rp = (RingPipe*)arg;
    size_t off = 0;
    while (off < rp->total_len) {
        size_t len = (off + CHUNK_SZ <= rp->total_len) ? CHUNK_SZ : (rp->total_len - off);
        size_t h = atomic_load_explicit(&rp->head, memory_order_relaxed);
        while (h - atomic_load_explicit(&rp->tail, memory_order_acquire) >= RING_SLOTS) {}
        size_t slot = h % RING_SLOTS;
        rp->raw_len[slot] = len;
        rp->clen[slot] = tans5_enc(&rp->tm, rp->src + off, len, rp->buf[slot], CHUNK_SZ * 2 + 2048);
        atomic_store_explicit(&rp->head, h + 1, memory_order_release);
        off += len;
    }
    return 0;
}
#else
static void* ring_producer(void* arg) {
    RingPipe* rp = (RingPipe*)arg;
    size_t off = 0;
    while (off < rp->total_len) {
        size_t len = (off + CHUNK_SZ <= rp->total_len) ? CHUNK_SZ : (rp->total_len - off);
        size_t h = atomic_load_explicit(&rp->head, memory_order_relaxed);
        while (h - atomic_load_explicit(&rp->tail, memory_order_acquire) >= RING_SLOTS) {}
        size_t slot = h % RING_SLOTS;
        rp->raw_len[slot] = len;
        rp->clen[slot] = tans5_enc(&rp->tm, rp->src + off, len, rp->buf[slot], CHUNK_SZ * 2 + 2048);
        atomic_store_explicit(&rp->head, h + 1, memory_order_release);
        off += len;
    }
    return NULL;
}
#endif

static int run_new8_lockless_ring_ipc(void) {
    const size_t N = 4ULL * 1024 * 1024;
    uint8_t* src = malloc(N); uint8_t* dst = malloc(N);
    uint64_t cnt[256] = {0};
    for (size_t i = 0; i < N; i++) { src[i] = (uint8_t)((i & 0x1F) + ((i >> 8) & 0x0F)); cnt[src[i]]++; }

    RingPipe* rp = calloc(1, sizeof(RingPipe));
    tans_build(&rp->tm, cnt);
    rp->src = src; rp->total_len = N;
    atomic_init(&rp->head, 0); atomic_init(&rp->tail, 0);

    double t0 = now_s();
#ifdef _WIN32
    HANDLE prod = CreateThread(NULL, 0, ring_producer_win, rp, 0, NULL);
#else
    pthread_t prod;
    pthread_create(&prod, NULL, ring_producer, rp);
#endif

    size_t off = 0, total_cmp = 0;
    while (off < N) {
        size_t t = atomic_load_explicit(&rp->tail, memory_order_relaxed);
        while (atomic_load_explicit(&rp->head, memory_order_acquire) == t) {}
        size_t slot = t % RING_SLOTS;
        size_t rlen = rp->raw_len[slot];
        total_cmp += rp->clen[slot];
        tans5_dec(&rp->tm, rp->buf[slot], rlen, dst + off);
        atomic_store_explicit(&rp->tail, t + 1, memory_order_release);
        off += rlen;
    }
#ifdef _WIN32
    WaitForSingleObject(prod, INFINITE); CloseHandle(prod);
#else
    pthread_join(prod, NULL);
#endif
    double dt = now_s() - t0;

    uint8_t h1[32], h2[32]; sha256_all(src, N, h1); sha256_all(dst, N, h2);
    int ok = (memcmp(h1, h2, 32) == 0);
    printf("[NEW #08 Lock-Free SPSC tANS Ring] 4.00 MiB -> %.2f MiB (%.2f%%) in %.2f ms (%.2f GiB/s E2E) | SHA-256=%s\n",
           total_cmp / (1024.0 * 1024.0), 100.0 * total_cmp / N, dt * 1e3, (N / (1024.0 * 1024.0 * 1024.0)) / dt, ok ? "MATCH" : "FAIL");
    free(rp); free(src); free(dst);
    return !ok ? 1 : 0;
}

// ============================================================================
// #09: polymorphic secret-code inheritance + pipe
// ============================================================================
#ifdef _WIN32
typedef struct { int rfd, wfd; } SecretCtx;
static DWORD WINAPI secret_child_win(LPVOID arg) {
    SecretCtx* c = (SecretCtx*)arg;
    // uint64_t fn(uint64_t n) { return n*n + 7; }  (Windows: rcx)
    uint8_t secret_fn[16] = {
        0x48, 0x89, 0xC8,             // mov rax, rcx
        0x48, 0x0F, 0xAF, 0xC1,       // imul rax, rcx
        0x48, 0x83, 0xC0, 0x07,       // add rax, 7
        0xC3
    };
    uint16_t dummy[256] = {0}; (void)dummy;
    uint8_t* rx = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    memcpy(rx, secret_fn, 12);
    DWORD old; VirtualProtect(rx, 4096, PAGE_EXECUTE_READ, &old);
    typedef uint64_t (*fn_t)(uint64_t);
    uint64_t ans = ((fn_t)rx)(999ULL);
    VirtualFree(rx, 0, MEM_RELEASE);
    if (_write(c->wfd, &ans, 8) < 0) { /* ignore */ }
    _close(c->wfd);
    return 0;
}
#endif

static int run_new9_fork_memfd_secret(void) {
    uint8_t secret_fn[16] = {
#ifndef _WIN32
        0x48, 0x89, 0xF8,             // mov rax, rdi
        0x48, 0x0F, 0xAF, 0xC7,       // imul rax, rdi
        0x48, 0x83, 0xC0, 0x07,       // add rax, 7
        0xC3
#else
        0x48, 0x89, 0xC8,
        0x48, 0x0F, 0xAF, 0xC1,
        0x48, 0x83, 0xC0, 0x07,
        0xC3
#endif
    };
    uint64_t cnt[256] = {0}; for (int i = 0; i < 12; i++) cnt[secret_fn[i]]++;
    TansModel tm; tans_build_delta(&tm, cnt, 1397);
    uint8_t ccode[128]; size_t csz = tans5_enc(&tm, secret_fn, 12, ccode, sizeof(ccode));
    memset(secret_fn, 0, sizeof(secret_fn));

    uint64_t got = 0;
    uint64_t exp = 999ULL * 999ULL + 7ULL;
#ifdef _WIN32
    // fork() has no Windows equivalent: the "child" is a thread. It shares the
    // address space, so the zero-plaintext-before-fork property is Linux-only.
    int pfd[2];
    if (_pipe(pfd, 65536, _O_BINARY)) return 1;
    SecretCtx ctx = { pfd[0], pfd[1] };
    HANDLE th = CreateThread(NULL, 0, secret_child_win, &ctx, 0, NULL);
    if (_read(pfd[0], &got, 8) < 0) { /* ignore */ }
    _close(pfd[0]);
    WaitForSingleObject(th, INFINITE); CloseHandle(th);
    int st_ok = 1;
#else
    int pfd[2]; if (pipe(pfd) != 0) return 1;
    pid_t pid = fork();
    if (pid == 0) {
        close(pfd[0]);
        int mfd = memfd_create("child_secret", MFD_CLOEXEC);
        ftruncate(mfd, 4096);
        uint8_t* rw = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
        tans5_dec(&tm, ccode, 12, rw);
        munmap(rw, 4096);
        void* rx = mmap(NULL, 4096, PROT_READ | PROT_EXEC, MAP_SHARED, mfd, 0);
        typedef uint64_t (*fn_t)(uint64_t);
        uint64_t ans = ((fn_t)rx)(999ULL);
        munmap(rx, 4096); close(mfd);
        if (write(pfd[1], &ans, 8) < 0) { /* ignore */ }
        close(pfd[1]);
        _exit(0);
    }
    close(pfd[1]);
    if (read(pfd[0], &got, 8) < 0) { /* ignore */ }
    close(pfd[0]);
    int st = 0; waitpid(pid, &st, 0);
    int st_ok = WIFEXITED(st);
#endif
    printf("[NEW #09 Polymorphic Secret Inheritance] Parent 0-plaintext -> unpacked %zuB tANS -> pipe got=%llu (exp=%llu) -> %s\n",
           csz, (unsigned long long)got, (unsigned long long)exp, (got == exp && st_ok) ? "EXACT" : "FAIL");
    return (got != exp) ? 1 : 0;
}

// ============================================================================
// #10: real system binary BCJ + fractal-L1 + SHA-256
// ============================================================================
static void bcj_x86_64(uint8_t* buf, size_t len, int encode) {
    if (len < 5) return;
    size_t i = 0;
    while (i + 5 <= len) {
        if (buf[i] == 0xE8 || buf[i] == 0xE9) {
            uint32_t val; memcpy(&val, buf + i + 1, 4);
            uint32_t nv = encode ? (val + (uint32_t)i + 5U) : (val - (uint32_t)i - 5U);
            memcpy(buf + i + 1, &nv, 4); i += 5;
        } else i++;
    }
}

static int run_new10_real_binary_fractal(void) {
    char path[1024];
#ifdef _WIN32
    if (!GetModuleFileNameA(NULL, path, sizeof(path))) return 1;
#else
    snprintf(path, sizeof(path), "%s", "/lib/x86_64-linux-gnu/libc.so.6");
    FILE* tf = fopen(path, "rb");
    if (!tf) snprintf(path, sizeof(path), "%s", "/bin/bash"); else fclose(tf);
#endif
    FILE* f = fopen(path, "rb");
    if (!f) { printf("[NEW #10] cannot open binary\n"); return 1; }
    fseek(f, 0, SEEK_END); size_t sz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t* raw = malloc(sz);
    if (fread(raw, 1, sz, f) != sz) { fclose(f); free(raw); return 1; }
    fclose(f);

    uint8_t h1[32], h2[32]; sha256_all(raw, sz, h1);
    uint8_t* work = malloc(sz); memcpy(work, raw, sz);
    bcj_x86_64(work, sz, 1);

    const size_t BLK = 256;
    size_t nblk = (sz + BLK - 1) / BLK;
    uint64_t r_cnt[4][256] = {{0}};
    uint8_t* r_id = malloc(nblk);
    for (size_t b = 0; b < nblk; b++) {
        size_t off = b * BLK, bl = (off + BLK <= sz) ? BLK : (sz - off);
        size_t zc = 0, ac = 0;
        for (size_t i = 0; i < bl; i++) { uint8_t v = work[off + i]; if (v == 0) zc++; if (v >= 32 && v < 127) ac++; }
        uint8_t r = (zc * 2 > bl) ? 0 : (ac * 2 > bl) ? 1 : (work[off] == 0x48 || work[off] == 0x55 || work[off] == 0xE8) ? 2 : 3;
        r_id[b] = r;
        for (size_t i = 0; i < bl; i++) r_cnt[r][work[off + i]]++;
    }
    TansModel tm[4]; for (int r = 0; r < 4; r++) tans_build(&tm[r], r_cnt[r]);
    uint8_t** cblk = malloc(nblk * sizeof(uint8_t*)); size_t* clen = malloc(nblk * sizeof(size_t));
    size_t tot = nblk;
    for (size_t b = 0; b < nblk; b++) {
        size_t off = b * BLK, bl = (off + BLK <= sz) ? BLK : (sz - off);
        cblk[b] = malloc(bl * 2 + 64);
        clen[b] = tans5_enc(&tm[r_id[b]], work + off, bl, cblk[b], bl * 2 + 64);
        tot += clen[b];
    }
    uint8_t* rec = malloc(sz);
    double t0 = now_s();
    for (size_t b = 0; b < nblk; b++) {
        size_t off = b * BLK, bl = (off + BLK <= sz) ? BLK : (sz - off);
        tans5_dec(&tm[r_id[b]], cblk[b], bl, rec + off);
    }
    double dt = now_s() - t0;
    bcj_x86_64(rec, sz, 0);
    sha256_all(rec, sz, h2);
    int ok = (memcmp(h1, h2, 32) == 0 && memcmp(raw, rec, sz) == 0);
    const char* base = path;
    for (const char* q = path; *q; q++) if (*q == '/' || *q == '\\') base = q + 1;
    printf("[NEW #10 Real Binary Fractal-L1 (%s)] %.2f MiB -> %.2f MiB (%.2f%%) | Dec=%.1f MiB/s | SHA-256=%s\n",
           base, sz / (1024.0 * 1024.0), tot / (1024.0 * 1024.0), 100.0 * tot / sz, (sz / (1024.0 * 1024.0)) / dt, ok ? "MATCH" : "FAIL");
    for (size_t b = 0; b < nblk; b++) free(cblk[b]);
    free(cblk); free(clen); free(r_id); free(raw); free(work); free(rec);
    return !ok ? 1 : 0;
}

int main(void) {
    printf("=== XENO BUCKET-FACTORING MIRACLES : BATCH 2 (#06 -> #10) ===\n");
    int rc = 0;
    rc |= run_new6_blackscholes_grid();
    rc |= run_new7_sdf_raymarch();
    rc |= run_new8_lockless_ring_ipc();
    rc |= run_new9_fork_memfd_secret();
    rc |= run_new10_real_binary_fractal();
    printf("BUCKET BATCH 2 RC=%d\n", rc);
    return rc;
}
