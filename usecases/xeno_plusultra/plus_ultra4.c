// plus_ultra4.c - PLUS-ULTRA D4, #16 -> #20.
//
//   16 kernel entropy circuit-breaker: CSPRNG vs the running binary
//   17 FFT-free sliding cross-correlation via integer BF16 buckets
//   18 bare-metal zero-malloc tANS micro-codec
//   19 recursive 2-stage memfd JIT (C -> stage B -> stage C)
//   20 absolute apex: fault-unpacked AVX2 vpmaddwd dual-blind kernel + Freivalds
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off plus_ultra4.c -lm -o plus_ultra4[.exe]
//   (add -lbcrypt on Windows, for BCryptGenRandom)
#include "../xeno_bucket/xeno_bucket_common.h"
#ifdef _WIN32
#include <bcrypt.h>
#else
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

// ============================================================================
// #16: kernel entropy circuit-breaker
// ============================================================================
static int run_pu16_csprng_vs_self_exe(void) {
    const size_t USZ = 65536; uint8_t* rnd = malloc(USZ);
#ifdef _WIN32
    if (BCryptGenRandom(NULL, rnd, (ULONG)USZ, BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) { free(rnd); return 1; }
#else
    FILE* fu = fopen("/dev/urandom", "rb"); if (!fu) return 1;
    if (fread(rnd, 1, USZ, fu) != USZ) { fclose(fu); free(rnd); return 1; }
    fclose(fu);
#endif

    uint64_t cnt_u[256] = {0}; for (size_t i = 0; i < USZ; i++) cnt_u[rnd[i]]++;
    TansModel tm_u; tans_build(&tm_u, cnt_u);
    uint8_t* cu = malloc(USZ * 2 + 1024);
    size_t l_u = tans5_enc(&tm_u, rnd, USZ, cu, USZ * 2 + 1024);
    uint8_t* du = malloc(USZ); tans5_dec(&tm_u, cu, USZ, du);
    int ok_u = (memcmp(rnd, du, USZ) == 0);
    double pct_u = 100.0 * l_u / USZ;

    char path[1024];
#ifdef _WIN32
    if (!GetModuleFileNameA(NULL, path, sizeof(path))) return 1;
#else
    snprintf(path, sizeof(path), "%s", "/proc/self/exe");
#endif
    FILE* fe = fopen(path, "rb"); if (!fe) return 1;
    fseek(fe, 0, SEEK_END); size_t esz = (size_t)ftell(fe); fseek(fe, 0, SEEK_SET);
    uint8_t* exe = malloc(esz);
    if (fread(exe, 1, esz, fe) != esz) { fclose(fe); free(exe); return 1; }
    fclose(fe);

    uint8_t h1[32], h2[32]; sha256_all(exe, esz, h1);
    uint64_t cnt_e[256] = {0}; for (size_t i = 0; i < esz; i++) cnt_e[exe[i]]++;
    TansModel tm_e; tans_build(&tm_e, cnt_e);
    uint8_t* ce = malloc(esz * 2 + 2048);
    size_t l_e = tans5_enc(&tm_e, exe, esz, ce, esz * 2 + 2048);
    uint8_t* de = malloc(esz); tans5_dec(&tm_e, ce, esz, de);
    sha256_all(de, esz, h2);
    int ok_e = (memcmp(h1, h2, 32) == 0);
    double pct_e = 100.0 * l_e / esz;

    printf("[PLUS-ULTRA #16 CSPRNG vs Self-Binary] CSPRNG=%.2f%% (Incompressible!) | Self-Binary=%.1f KiB->%.2f%% (SHA256=%s)\n",
           pct_u, esz / 1024.0, pct_e, (ok_u && ok_e) ? "MATCH" : "FAIL");
    free(rnd); free(cu); free(du); free(exe); free(ce); free(de);
    return (!ok_u || !ok_e || pct_u < 99.5) ? 1 : 0;
}

// ============================================================================
// #17: FFT-free sliding cross-correlation via integer BF16 buckets
// ============================================================================
static int run_pu17_integer_bucket_xcorr(void) {
    const int N = 8192, M = 128;
    uint16_t* sig = malloc(N * 2);
    uint16_t* tpl = malloc(M * 2);
    uint64_t rng = 0x13572468ACE01357ULL;
    for (int i = 0; i < N; i++) {
        rng = splitmix64(rng);
        float v = (((float)(rng & 0xFF)) / 128.0f - 1.0f) * 0.1f;
        sig[i] = (uint16_t)(f2u(v) >> 16);
    }
    const int TRUE_LAG = 5321;
    for (int j = 0; j < M; j++) {
        float v = 1.5f * sinf(0.25f * j);
        tpl[j] = (uint16_t)(f2u(v) >> 16);
        sig[TRUE_LAG + j] = tpl[j];
    }

    uint16_t cntT[256] = {0}; for (int j = 0; j < M; j++) cntT[(tpl[j] >> 7) & 0xFF]++;
    uint8_t topT[7] = {0}, revT[256]; memset(revT, 7, 256);
    for (int k = 0; k < 7; k++) { int b = -1; for (int e = 0; e < 256; e++) if (revT[e] == 7 && (b < 0 || cntT[e] > cntT[b])) b = e; topT[k] = b; revT[b] = k; }
    int16_t mT[128]; uint8_t cT[128];
    for (int j = 0; j < M; j++) { int16_t m = 128 + (tpl[j] & 0x7F); mT[j] = (tpl[j] >> 15) ? -m : m; cT[j] = revT[(tpl[j] >> 7) & 0xFF]; }

    double best_corr = -1e9; int best_lag = -1;
    for (int lag = 0; lag <= N - M; lag++) {
        double sum = 0.0;
        double B[7] = {0};
        for (int j = 0; j < M; j++) {
            uint8_t c = cT[j];
            if (c < 7) B[c] += (double)mT[j] * (double)u2f((uint32_t)sig[lag + j] << 16);
            else sum += (double)u2f((uint32_t)tpl[j] << 16) * (double)u2f((uint32_t)sig[lag + j] << 16);
        }
        for (int k = 0; k < 7; k++) sum += ldexp(B[k], (int)topT[k] - 127 - 7);
        if (sum > best_corr) { best_corr = sum; best_lag = lag; }
    }
    printf("[PLUS-ULTRA #17 Bucket Cross-Correlation] 8K BF16 Signal | Peak Lag=%d (true=%d, peak=%.2f) -> %s\n",
           best_lag, TRUE_LAG, best_corr, (best_lag == TRUE_LAG) ? "EXACT" : "MISS");
    free(sig); free(tpl);
    return (best_lag != TRUE_LAG) ? 1 : 0;
}

// ============================================================================
// #18: bare-metal zero-malloc tANS
// ============================================================================
static TansModel g_bm_tm;
static uint8_t   g_bm_src[32768];
static uint8_t   g_bm_cmp[40960];
static uint8_t   g_bm_dec[32768];

static int run_pu18_baremetal_zeromalloc(void) {
    uint64_t cnt[256] = {0};
    for (int i = 0; i < 32768; i++) { g_bm_src[i] = (uint8_t)((i & 0x0F) + ((i >> 7) & 0x03)); cnt[g_bm_src[i]]++; }
    tans_build(&g_bm_tm, cnt);
    size_t csz = tans5_enc(&g_bm_tm, g_bm_src, 32768, g_bm_cmp, sizeof(g_bm_cmp));
    tans5_dec(&g_bm_tm, g_bm_cmp, 32768, g_bm_dec);
    int ok = (memcmp(g_bm_src, g_bm_dec, 32768) == 0);
    printf("[PLUS-ULTRA #18 Bare-Metal Zero-Malloc tANS] 0 heap allocs | 32 KiB -> %.2f KiB (%.2f%%) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / 32768.0, ok ? "EXACT" : "FAIL");
    return !ok ? 1 : 0;
}

// ============================================================================
// #19: recursive 2-stage JIT
// ============================================================================
static int run_pu19_recursive_2stage_jit(void) {
    // Stage C: uint64_t stageC(uint64_t x) -> (x ^ 0x55AA) + 77
#ifdef _WIN32
    uint8_t stageC[14] = { 0x48,0x89,0xC8, 0x48,0x35,0xAA,0x55,0x00,0x00, 0x48,0x83,0xC0,0x4D, 0xC3 };
#else
    uint8_t stageC[14] = { 0x48,0x89,0xF8, 0x48,0x35,0xAA,0x55,0x00,0x00, 0x48,0x83,0xC0,0x4D, 0xC3 };
#endif
    uint8_t encC[14]; for (int i = 0; i < 14; i++) encC[i] = stageC[i] ^ 0x3C;
    memset(stageC, 0, 14);

    // Stage B: decodes 14 bytes XOR 0x3C into dst, then tail-calls into dst(arg).
#ifdef _WIN32
    // Args: rcx=enc, rdx=dst, r8=arg
    uint8_t stageB[27] = {
        0x45, 0x31, 0xC9,             // xor r9d, r9d
        0x42, 0x8A, 0x04, 0x09,       // mov al, [rcx+r9]
        0x34, 0x3C,                  // xor al, 0x3C
        0x42, 0x88, 0x04, 0x0A,       // mov [rdx+r9], al
        0x49, 0xFF, 0xC1,             // inc r9
        0x49, 0x83, 0xF9, 0x0E,       // cmp r9, 14
        0x72, 0xED,                  // jb loop
        0x4C, 0x89, 0xC1,             // mov rcx, r8
        0xFF, 0xE2                   // jmp rdx
    };
#else
    // Args: rdi=enc, rsi=dst, rdx=arg
    uint8_t stageB[27] = {
        0x31, 0xC9,                  // xor ecx, ecx
        0x8A, 0x04, 0x0F,             // mov al, [rdi+rcx]
        0x34, 0x3C,                  // xor al, 0x3C
        0x88, 0x04, 0x0E,             // mov [rsi+rcx], al
        0x48, 0xFF, 0xC1,             // inc rcx
        0x48, 0x83, 0xF9, 0x0E,       // cmp rcx, 14
        0x72, 0xED,                  // jb loop
        0x48, 0x89, 0xD7,             // mov rdi, rdx
        0xFF, 0xE6                   // jmp rsi
    };
#endif

#ifdef _WIN32
    uint8_t* rxB = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    memcpy(rxB, stageB, sizeof(stageB));
    DWORD old; VirtualProtect(rxB, 4096, PAGE_EXECUTE_READ, &old);
    uint8_t* rwxC = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
#else
    int fdB = memfd_create("stageB", MFD_CLOEXEC); ftruncate(fdB, 4096);
    int fdC = memfd_create("stageC", MFD_CLOEXEC); ftruncate(fdC, 4096);
    uint8_t* rwB = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fdB, 0);
    memcpy(rwB, stageB, sizeof(stageB)); munmap(rwB, 4096);
    void* rxB = mmap(NULL, 4096, PROT_READ | PROT_EXEC, MAP_SHARED, fdB, 0);
    uint8_t* rwxC = mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_SHARED, fdC, 0);
#endif

    typedef uint64_t (*b_fn_t)(const uint8_t*, uint8_t*, uint64_t);
    uint64_t got = ((b_fn_t)rxB)(encC, rwxC, 0xCAFEBABEULL);
    uint64_t exp = (0xCAFEBABEULL ^ 0x55AAULL) + 77ULL;

#ifdef _WIN32
    VirtualFree(rwxC, 0, MEM_RELEASE);
    VirtualFree(rxB, 0, MEM_RELEASE);
#else
    memset(rwxC, 0, 4096); munmap(rwxC, 4096); munmap(rxB, 4096); close(fdB); close(fdC);
#endif
    printf("[PLUS-ULTRA #19 Recursive 2-Stage memfd JIT] StageB unpacked+tail-jumped StageC -> got=0x%llx (exp=0x%llx) -> %s\n",
           (unsigned long long)got, (unsigned long long)exp, (got == exp) ? "EXACT" : "FAIL");
    return (got != exp) ? 1 : 0;
}

// ============================================================================
// #20: absolute apex
// ============================================================================
#define MERSENNE61 ((1ULL << 61) - 1ULL)
static inline uint64_t mod_m61(__int128 v) { v %= (__int128)MERSENNE61; if (v < 0) v += MERSENNE61; return (uint64_t)v; }

static uint8_t* g_apex_rx = NULL;
static uint8_t  g_apex_packed[256];
static size_t   g_apex_klen = 0;
static TansModel g_apex_tm;
static volatile long g_apex_traps = 0;
#ifndef _WIN32
static int g_apex_fd = -1;
#endif

#ifdef _WIN32
static LONG WINAPI apex_veh(EXCEPTION_POINTERS* ep) {
    if (ep->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    uintptr_t a = (uintptr_t)ep->ExceptionRecord->ExceptionInformation[1], b = (uintptr_t)g_apex_rx;
    if (a >= b && a < b + 4096) {
        g_apex_traps++;
        DWORD old;
        VirtualProtect(g_apex_rx, 4096, PAGE_READWRITE, &old);
        tans5_dec(&g_apex_tm, g_apex_packed, g_apex_klen, g_apex_rx);
        VirtualProtect(g_apex_rx, 4096, PAGE_EXECUTE_READ, &old);
        FlushInstructionCache(GetCurrentProcess(), g_apex_rx, 4096);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    ExitProcess(95);
}
#else
static void apex_segv(int sig, siginfo_t* si, void* uctx) {
    (void)sig; (void)uctx;
    uintptr_t a = (uintptr_t)si->si_addr, b = (uintptr_t)g_apex_rx;
    if (a >= b && a < b + 4096) {
        g_apex_traps++;
        uint8_t* rw = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, g_apex_fd, 0);
        tans5_dec(&g_apex_tm, g_apex_packed, g_apex_klen, rw);
        munmap(rw, 4096);
        mprotect(g_apex_rx, 4096, PROT_READ | PROT_EXEC);
        __builtin___clear_cache((char*)g_apex_rx, (char*)(g_apex_rx + 4096));
    } else _exit(95);
}
#endif

static int run_pu20_absolute_apex(void) {
    // int64_t avx2_dot16(const int16_t* w, const int16_t* x, int chunks)
    // pure AVX2 vpmaddwd accumulation, no float instruction.
    uint8_t kcode[128]; int p = 0;
#ifdef _WIN32
    // Windows x64: rcx=w, rdx=x, r8d=chunks
    kcode[p++] = 0xC5; kcode[p++] = 0xFD; kcode[p++] = 0xEF; kcode[p++] = 0xC0;             // vpxor ymm0,ymm0,ymm0
    kcode[p++] = 0x45; kcode[p++] = 0x85; kcode[p++] = 0xC0;                               // test r8d,r8d
    kcode[p++] = 0x7E; kcode[p++] = 0x19;                                                  // jle done (+25)
    int loop_off = p;
    kcode[p++] = 0xC5; kcode[p++] = 0xFE; kcode[p++] = 0x6F; kcode[p++] = 0x09;            // vmovdqu ymm1,[rcx]
    kcode[p++] = 0xC5; kcode[p++] = 0xF5; kcode[p++] = 0xF5; kcode[p++] = 0x0A;            // vpmaddwd ymm1,ymm1,[rdx]
    kcode[p++] = 0xC5; kcode[p++] = 0xFD; kcode[p++] = 0xFE; kcode[p++] = 0xC1;            // vpaddd ymm0,ymm0,ymm1
    kcode[p++] = 0x48; kcode[p++] = 0x83; kcode[p++] = 0xC1; kcode[p++] = 0x20;            // add rcx,32
    kcode[p++] = 0x48; kcode[p++] = 0x83; kcode[p++] = 0xC2; kcode[p++] = 0x20;            // add rdx,32
    kcode[p++] = 0x41; kcode[p++] = 0xFF; kcode[p++] = 0xC8;                               // dec r8d
    kcode[p++] = 0x75; { int8_t r8 = (int8_t)(loop_off - (p + 1)); kcode[p++] = (uint8_t)r8; } // jnz loop
#else
    // System V: rdi=w, rsi=x, rdx=chunks
    kcode[p++] = 0xC5; kcode[p++] = 0xFD; kcode[p++] = 0xEF; kcode[p++] = 0xC0;             // vpxor ymm0,ymm0,ymm0
    kcode[p++] = 0x85; kcode[p++] = 0xD2;                                                  // test edx,edx
    kcode[p++] = 0x7E; kcode[p++] = 0x18;                                                  // jle done (+24)
    int loop_off = p;
    kcode[p++] = 0xC5; kcode[p++] = 0xFE; kcode[p++] = 0x6F; kcode[p++] = 0x0F;            // vmovdqu ymm1,[rdi]
    kcode[p++] = 0xC5; kcode[p++] = 0xF5; kcode[p++] = 0xF5; kcode[p++] = 0x0E;            // vpmaddwd ymm1,ymm1,[rsi]
    kcode[p++] = 0xC5; kcode[p++] = 0xFD; kcode[p++] = 0xFE; kcode[p++] = 0xC1;            // vpaddd ymm0,ymm0,ymm1
    kcode[p++] = 0x48; kcode[p++] = 0x83; kcode[p++] = 0xC7; kcode[p++] = 0x20;            // add rdi,32
    kcode[p++] = 0x48; kcode[p++] = 0x83; kcode[p++] = 0xC6; kcode[p++] = 0x20;            // add rsi,32
    kcode[p++] = 0xFF; kcode[p++] = 0xCA;                                                  // dec edx
    kcode[p++] = 0x75; { int8_t r8 = (int8_t)(loop_off - (p + 1)); kcode[p++] = (uint8_t)r8; } // jnz loop
#endif
    // horizontal int32 sum of the 8 lanes in ymm0
    kcode[p++] = 0xC4; kcode[p++] = 0xE3; kcode[p++] = 0x7D; kcode[p++] = 0x39; kcode[p++] = 0xC1; kcode[p++] = 0x01; // vextracti128 xmm1,ymm0,1
    kcode[p++] = 0xC5; kcode[p++] = 0xF9; kcode[p++] = 0xFE; kcode[p++] = 0xC1;            // vpaddd xmm0,xmm0,xmm1
    kcode[p++] = 0xC5; kcode[p++] = 0xF9; kcode[p++] = 0x70; kcode[p++] = 0xC8; kcode[p++] = 0xEE; // vpshufd xmm1,xmm0,0xEE
    kcode[p++] = 0xC5; kcode[p++] = 0xF9; kcode[p++] = 0xFE; kcode[p++] = 0xC1;            // vpaddd xmm0,xmm0,xmm1
    kcode[p++] = 0xC5; kcode[p++] = 0xF9; kcode[p++] = 0x70; kcode[p++] = 0xC8; kcode[p++] = 0x55; // vpshufd xmm1,xmm0,0x55
    kcode[p++] = 0xC5; kcode[p++] = 0xF9; kcode[p++] = 0xFE; kcode[p++] = 0xC1;            // vpaddd xmm0,xmm0,xmm1
    kcode[p++] = 0xC5; kcode[p++] = 0xF9; kcode[p++] = 0x7E; kcode[p++] = 0xC0;            // vmovd eax,xmm0
    kcode[p++] = 0x48; kcode[p++] = 0x98;                                                  // cdqe
    kcode[p++] = 0xC5; kcode[p++] = 0xF8; kcode[p++] = 0x77;                               // vzeroupper
    kcode[p++] = 0xC3;                                                                    // ret
    g_apex_klen = (size_t)p;
    uint64_t cnt[256] = {0}; for (int i = 0; i < p; i++) cnt[kcode[i]]++;
    tans_build_delta(&g_apex_tm, cnt, 1397);
    size_t csz = tans5_enc(&g_apex_tm, kcode, g_apex_klen, g_apex_packed, sizeof(g_apex_packed));
    memset(kcode, 0, sizeof(kcode));

    const int ROWS = 16, COLS = 512;
    uint16_t* W = amalloc((size_t)ROWS * COLS * 2, 32);
    uint16_t* X = amalloc((size_t)COLS * 2, 32);
    uint64_t rng = 0x99887766AABBCCDDULL;
    for (int i = 0; i < ROWS * COLS; i++) { rng = splitmix64(rng); float fw = (((float)(rng & 0xFF)) - 128.0f) * 0.0002f; W[i] = (uint16_t)(f2u(fw) >> 16); }
    for (int j = 0; j < COLS; j++) { rng = splitmix64(rng); float fx = (((float)(rng & 0xFF)) - 128.0f) * 0.004f; X[j] = (uint16_t)(f2u(fx) >> 16); }

    uint16_t cntW[256] = {0}, cntX[256] = {0};
    for (int i = 0; i < ROWS * COLS; i++) cntW[(W[i] >> 7) & 0xFF]++;
    for (int j = 0; j < COLS; j++) cntX[(X[j] >> 7) & 0xFF]++;
    uint8_t topW[7] = {0}, topX[7] = {0}, revW[256], revX[256]; memset(revW, 7, 256); memset(revX, 7, 256);
    for (int k = 0; k < 7; k++) {
        int bw = -1, bx = -1;
        for (int e = 0; e < 256; e++) { if (revW[e] == 7 && (bw < 0 || cntW[e] > cntW[bw])) bw = e; if (revX[e] == 7 && (bx < 0 || cntX[e] > cntX[bx])) bx = e; }
        topW[k] = bw; revW[bw] = k; topX[k] = bx; revX[bx] = k;
    }

#ifdef _WIN32
    g_apex_rx = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS);
    AddVectoredExceptionHandler(1, apex_veh);
#else
    g_apex_fd = memfd_create("xeno_apex", MFD_CLOEXEC); ftruncate(g_apex_fd, 4096);
    g_apex_rx = mmap(NULL, 4096, PROT_NONE, MAP_SHARED, g_apex_fd, 0);
    struct sigaction sa = {0}, old_sa; sa.sa_sigaction = apex_segv; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, &old_sa);
#endif
    typedef int64_t (*avx_k_t)(const int16_t*, const int16_t*, int);
    avx_k_t jit_vpmaddwd = (avx_k_t)g_apex_rx;

    int64_t y_int_tot[16] = {0};
    int16_t* mW_row = amalloc(COLS * 2, 32);
    int16_t* mX_row = amalloc(COLS * 2, 32);
    for (int j = 0; j < COLS; j++) { int16_t mx = 128 + (X[j] & 0x7F); mX_row[j] = (X[j] >> 15) ? -mx : mx; }

    double max_dy = 0.0;
    for (int r = 0; r < ROWS; r++) {
        int64_t B[7][7] = {{0}};
        for (int a = 0; a < 7; a++) for (int b = 0; b < 7; b++) {
            int16_t bw[512] = {0}, bx[512] = {0}; int cnt_ab = 0;
            for (int j = 0; j < COLS; j++) {
                if (revW[(W[r * COLS + j] >> 7) & 0xFF] == a && revX[(X[j] >> 7) & 0xFF] == b) {
                    int16_t mw = 128 + (W[r * COLS + j] & 0x7F); bw[cnt_ab] = (W[r * COLS + j] >> 15) ? -mw : mw;
                    bx[cnt_ab] = mX_row[j]; cnt_ab++;
                }
            }
            if (cnt_ab) B[a][b] = jit_vpmaddwd(bw, bx, (cnt_ab + 15) / 16);
        }
        double y_rec = 0.0, y_gt = 0.0;
        for (int a = 0; a < 7; a++) for (int b = 0; b < 7; b++) y_rec += ldexp((double)B[a][b], (int)topW[a] + (int)topX[b] - 254 - 14);
        for (int j = 0; j < COLS; j++) {
            if (revW[(W[r * COLS + j] >> 7) & 0xFF] == 7 || revX[(X[j] >> 7) & 0xFF] == 7)
                y_rec += (double)u2f((uint32_t)W[r * COLS + j] << 16) * (double)u2f((uint32_t)X[j] << 16);
            y_gt += (double)u2f((uint32_t)W[r * COLS + j] << 16) * (double)u2f((uint32_t)X[j] << 16);
            int16_t mw = 128 + (W[r * COLS + j] & 0x7F); mW_row[j] = (W[r * COLS + j] >> 15) ? -mw : mw;
        }
        y_int_tot[r] = jit_vpmaddwd(mW_row, mX_row, COLS / 16);
        double dy = fabs(y_rec - y_gt); if (dy > max_dy) max_dy = dy;
    }

    uint64_t r_ch[16], lhs = 0, rhs = 0;
    for (int r = 0; r < ROWS; r++) { rng = splitmix64(rng); r_ch[r] = rng & MERSENNE61; lhs = mod_m61((__int128)lhs + (__int128)r_ch[r] * (__int128)y_int_tot[r]); }
    for (int j = 0; j < COLS; j++) {
        uint64_t rw = 0;
        for (int r = 0; r < ROWS; r++) {
            int16_t mw = 128 + (W[r * COLS + j] & 0x7F); if (W[r * COLS + j] >> 15) mw = -mw;
            rw = mod_m61((__int128)rw + (__int128)r_ch[r] * (__int128)mw);
        }
        rhs = mod_m61((__int128)rhs + (__int128)rw * (__int128)mX_row[j]);
    }
    int zk_ok = (lhs == rhs);

#ifdef _WIN32
    DWORD old;
    VirtualProtect(g_apex_rx, 4096, PAGE_READWRITE, &old);
    memset(g_apex_rx, 0, 4096);
    VirtualFree(g_apex_rx, 0, MEM_RELEASE);
#else
    uint8_t* rw = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, g_apex_fd, 0);
    memset(rw, 0, 4096); munmap(rw, 4096);
    sigaction(SIGSEGV, &old_sa, NULL); munmap(g_apex_rx, 4096); close(g_apex_fd);
#endif

    printf("[PLUS-ULTRA #20 ABSOLUTE APEX] SIGSEGV+W^X+Coprime-tANS(%zuB)+AVX2_vpmaddwd+DualBlind+FreivaldsGF(2^61-1) | Traps=%d | Proof=%s | max|dy|=%.2e\n",
           csz, (int)g_apex_traps, zk_ok ? "VERIFIED" : "FAIL", max_dy);
    afree(W); afree(X); afree(mW_row); afree(mX_row);
    return (!zk_ok || g_apex_traps != 1 || max_dy > 1e-12) ? 1 : 0;
}

int main(void) {
    printf("=== XENO PLUS-ULTRA : BATCH D4 (#16 -> #20) ===\n");
    int rc = 0;
    rc |= run_pu16_csprng_vs_self_exe();
    rc |= run_pu17_integer_bucket_xcorr();
    rc |= run_pu18_baremetal_zeromalloc();
    rc |= run_pu19_recursive_2stage_jit();
    rc |= run_pu20_absolute_apex();
    printf("BATCH D4 RC=%d\n", rc);
    return rc;
}
