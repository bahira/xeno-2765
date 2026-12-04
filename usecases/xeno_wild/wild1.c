// wild1.c - XENO ULTRA-WILD, WILD #01 -> #05.
//
//   01 SIGSEGV self-unpacking x86_64 execution (tANS JIT on fault)
//   02 Schrodinger dual-reality tensor (one blob, two keys)
//   03 CPU cache covert channel (rdtscp + clflush) + logistic decoder
//   04 1.00 GiB virtual float* over a 1 MiB LRU ring
//   05 AVX2 64M-base DNA 2-bit complement + 16-mer search
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off wild1.c -lm -o wild1[.exe]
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
#else
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <x86intrin.h>
#include <immintrin.h>

#define TLOG 11
#define L_TANS (1 << TLOG)
#define DELTA_TANS 1283

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31);
}

#ifdef _WIN32
static void* amalloc(size_t n, size_t a) { return _aligned_malloc(n, a); }
static void  afree(void* p) { _aligned_free(p); }
#else
static void* amalloc(size_t n, size_t a) { void* p; if (posix_memalign(&p, a, n)) return NULL; return p; }
static void  afree(void* p) { free(p); }
#endif

typedef struct {
    uint32_t dec_table[L_TANS];
    uint16_t enc_sym_start[256], enc_freq[256], next_state[L_TANS], sym_table[L_TANS];
    uint8_t  enc_k[256];
} TansModel;

static void tans_build_delta(TansModel* m, const uint64_t counts[256], uint32_t delta) {
    uint64_t sum = 0; for (int s = 0; s < 256; s++) sum += counts[s];
    if (!sum) sum = 1;
    uint16_t norm[256]; int ass = 0, mx = 0;
    for (int s = 0; s < 256; s++) {
        uint64_t f = (counts[s] * L_TANS) / sum; if (!f) f = 1;
        norm[s] = (uint16_t)f; ass += (int)f; if (norm[s] > norm[mx]) mx = s;
    }
    while (ass > L_TANS) { int b = -1; for (int s = 0; s < 256; s++) if (norm[s] > 1 && (b < 0 || norm[s] > norm[b])) b = s; norm[b]--; ass--; }
    while (ass < L_TANS) { norm[mx]++; ass++; }
    uint32_t pos = 0;
    for (int s = 0; s < 256; s++) { m->enc_freq[s] = norm[s]; for (int k = 0; k < norm[s]; k++) { m->sym_table[pos] = s; pos = (pos + delta) & (L_TANS - 1); } }
    uint16_t cumul[256], sub_cur[256], off = 0;
    for (int s = 0; s < 256; s++) {
        cumul[s] = off; sub_cur[s] = norm[s]; off += norm[s];
        m->enc_k[s] = (uint8_t)(TLOG - (31 - __builtin_clz((uint32_t)norm[s])));
        m->enc_sym_start[s] = cumul[s];
    }
    for (int i = 0; i < L_TANS; i++) {
        uint8_t s = (uint8_t)m->sym_table[i];
        uint16_t sub = sub_cur[s]++;
        uint32_t nb = TLOG - (31 - __builtin_clz((uint32_t)sub));
        uint32_t new_idx = ((uint32_t)sub << nb) - L_TANS;
        m->dec_table[i] = (new_idx << 20) | (nb << 16) | s;
        m->next_state[cumul[s] + (sub - norm[s])] = (uint16_t)(L_TANS + i);
    }
}

static size_t tans5_enc(const TansModel* m, const uint8_t* src, size_t len, uint8_t* dst, size_t cap) {
    uint16_t st[5] = {L_TANS, L_TANS, L_TANS, L_TANS, L_TANS};
    uint8_t* tmp = dst + cap; uint64_t bbuf = 0; int bcnt = 0;
    int lane = (int)((len - 1) % 5);
    for (long long i = (long long)len - 1; i >= 0; i--) {
        uint8_t s = src[i]; uint16_t x = st[lane]; uint16_t Fs = m->enc_freq[s];
        int nb = m->enc_k[s]; uint16_t sub = x >> nb;
        if (sub < Fs) { nb--; sub = x >> nb; }
        bbuf = (bbuf << nb) | (uint32_t)(x & ((1U << nb) - 1U)); bcnt += nb;
        while (bcnt >= 8) { bcnt -= 8; *(--tmp) = (uint8_t)((bbuf >> bcnt) & 0xFFU); bbuf &= (1ULL << bcnt) - 1ULL; }
        st[lane] = m->next_state[m->enc_sym_start[s] + (sub - Fs)];
        lane = (lane == 0) ? 4 : (lane - 1);
    }
    uint8_t kr = (uint8_t)bcnt;
    if (kr > 0) *(--tmp) = (uint8_t)((bbuf << (8 - kr)) & 0xFFU);
    size_t slen = (size_t)((dst + cap) - tmp);
    for (int w = 0; w < 5; w++) { uint16_t idx = st[w] - L_TANS; memcpy(dst + 2 * w, &idx, 2); }
    dst[10] = kr; memmove(dst + 11, tmp, slen);
    memset(dst + 11 + slen, 0, 16);
    return 11 + slen;
}

static void tans5_dec(const TansModel* m, const uint8_t* src, size_t out_len, uint8_t* dst) {
    uint32_t st[5]; for (int w = 0; w < 5; w++) { uint16_t idx; memcpy(&idx, src + 2 * w, 2); st[w] = idx; }
    uint32_t bpos = (8U - src[10]) & 7U;
    const uint8_t* stream = src + 11; size_t bp = 0, i = 0;
    for (; i + 5 <= out_len; i += 5) {
        uint64_t win; memcpy(&win, stream + bp, 8);
        for (int w = 0; w < 5; w++) {
            uint32_t e = m->dec_table[st[w]]; dst[i + w] = (uint8_t)(e & 0xFFU);
            uint32_t nb = (e >> 16) & 0xFU;
            st[w] = (e >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb); bpos += nb;
        }
        bp += bpos >> 3; bpos &= 7U;
    }
    for (; i < out_len; i++) {
        int w = (int)(i % 5); uint64_t win; memcpy(&win, stream + bp, 8);
        uint32_t e = m->dec_table[st[w]]; dst[i] = (uint8_t)(e & 0xFFU);
        uint32_t nb = (e >> 16) & 0xFU;
        st[w] = (e >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb); bpos += nb; bp += bpos >> 3; bpos &= 7U;
    }
}

// ============================================================================
// #01 WILD: SIGSEGV Self-Unpacking x86_64 Execution
// ============================================================================
static uint8_t* g_exec_page = NULL;
static uint8_t  g_packed_code[256];
static size_t   g_code_len = 0;
static TansModel g_code_tm;
static volatile long g_exec_faults = 0;

#ifdef _WIN32
static LONG WINAPI exec_veh(EXCEPTION_POINTERS* ep) {
    if (ep->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    uintptr_t addr = (uintptr_t)ep->ExceptionRecord->ExceptionInformation[1];
    uintptr_t base = (uintptr_t)g_exec_page;
    if (addr >= base && addr < base + 4096) {
        g_exec_faults++;
        DWORD old;
        VirtualProtect(g_exec_page, 4096, PAGE_READWRITE, &old);
        tans5_dec(&g_code_tm, g_packed_code, g_code_len, g_exec_page);
        VirtualProtect(g_exec_page, 4096, PAGE_EXECUTE_READ, &old);
        FlushInstructionCache(GetCurrentProcess(), g_exec_page, 4096);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    ExitProcess(99);
}
#else
static void segv_exec_handler(int sig, siginfo_t* si, void* uctx) {
    (void)sig; (void)uctx;
    uintptr_t addr = (uintptr_t)si->si_addr;
    uintptr_t base = (uintptr_t)g_exec_page;
    if (addr >= base && addr < base + 4096) {
        g_exec_faults++;
        mprotect(g_exec_page, 4096, PROT_READ | PROT_WRITE);
        tans5_dec(&g_code_tm, g_packed_code, g_code_len, g_exec_page);
        mprotect(g_exec_page, 4096, PROT_READ | PROT_EXEC);
        __builtin___clear_cache((char*)g_exec_page, (char*)(g_exec_page + 4096));
    } else {
        _exit(99);
    }
}
#endif

static int run_wild1_sigsegv_exec(void) {
    // uint64_t fn(uint64_t n) { return n*n*3 + 42; }  (arg register differs per ABI)
#ifdef _WIN32
    uint8_t kcode[16] = {
        0x48, 0x89, 0xC8,             // mov rax, rcx
        0x48, 0x0F, 0xAF, 0xC1,       // imul rax, rcx
        0x48, 0x6B, 0xC0, 0x03,       // imul rax, rax, 3
        0x48, 0x83, 0xC0, 0x2A,       // add rax, 42
        0xC3
    };
#else
    uint8_t kcode[16] = {
        0x48, 0x89, 0xF8,
        0x48, 0x0F, 0xAF, 0xC7,
        0x48, 0x6B, 0xC0, 0x03,
        0x48, 0x83, 0xC0, 0x2A,
        0xC3
    };
#endif
    g_code_len = 16;
    uint64_t cnt[256] = {0}; for (int i = 0; i < 16; i++) cnt[kcode[i]]++;
    tans_build_delta(&g_code_tm, cnt, 1397);
    size_t csz = tans5_enc(&g_code_tm, kcode, 16, g_packed_code, sizeof(g_packed_code));
    memset(kcode, 0, sizeof(kcode));

#ifdef _WIN32
    g_exec_page = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS);
    AddVectoredExceptionHandler(1, exec_veh);
#else
    g_exec_page = mmap(NULL, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    struct sigaction sa = {0}, old_sa;
    sa.sa_sigaction = segv_exec_handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, &old_sa);
#endif

    typedef uint64_t (*fn_t)(uint64_t);
    fn_t ghost_fn = (fn_t)g_exec_page;
    uint64_t res = ghost_fn(1337ULL);
    uint64_t exp = 1337ULL * 1337ULL * 3ULL + 42ULL;

#ifdef _WIN32
    DWORD old;
    VirtualProtect(g_exec_page, 4096, PAGE_READWRITE, &old);
    memset(g_exec_page, 0, 4096);
    VirtualProtect(g_exec_page, 4096, PAGE_NOACCESS, &old);
    VirtualFree(g_exec_page, 0, MEM_RELEASE);
#else
    mprotect(g_exec_page, 4096, PROT_READ | PROT_WRITE);
    memset(g_exec_page, 0, 4096);
    mprotect(g_exec_page, 4096, PROT_NONE);
    sigaction(SIGSEGV, &old_sa, NULL);
    munmap(g_exec_page, 4096);
#endif

    printf("[WILD #01 SIGSEGV JIT-On-Fault] Jumped into PROT_NONE -> Faults=%d -> tANS(%zu B) -> got=%llu (exp=%llu) -> %s\n",
           (int)g_exec_faults, csz, (unsigned long long)res, (unsigned long long)exp,
           (res == exp && g_exec_faults == 1) ? "EXACT" : "FAIL");
    return (res != exp || g_exec_faults != 1) ? 1 : 0;
}

// ============================================================================
// #02 WILD: Schrodinger Dual-Reality Container
// ============================================================================
static int run_wild2_schrodinger_blob(void) {
    float ecg_A[4096];
    for (int i = 0; i < 4096; i++) ecg_A[i] = (float)(sin(0.08 * i) + 0.3 * cos(0.24 * i));
    uint8_t secret_B[512];
    for (int i = 0; i < 512; i++) secret_B[i] = (uint8_t)((i * 131 + 0x5E) & 0xFF);

    uint32_t st = 777;
    for (int b = 0; b < 4096; b++) {
        st = (st + 1397U) & 2047U;
        uint32_t keybit = (st >> 3) & 1U;
        uint32_t u; memcpy(&u, &ecg_A[b], 4);
        uint32_t sbit = ((secret_B[b >> 3] >> (b & 7)) & 1U) ^ keybit;
        u = (u & ~1U) | sbit;
        memcpy(&ecg_A[b], &u, 4);
    }
    uint64_t cnt[256] = {0}; const uint8_t* raw = (const uint8_t*)ecg_A;
    for (int i = 0; i < 4096 * 4; i++) cnt[raw[i]]++;
    TansModel tmA; tans_build_delta(&tmA, cnt, 1283);
    uint8_t* blob = malloc(4096 * 8 + 2048);
    size_t bsz = tans5_enc(&tmA, raw, 4096 * 4, blob, 4096 * 8 + 2048);

    float rec_A[4096]; tans5_dec(&tmA, blob, 4096 * 4, (uint8_t*)rec_A);
    int okA = (memcmp(ecg_A, rec_A, 4096 * 4) == 0);
    uint8_t rec_B[512] = {0};
    st = 777;
    for (int b = 0; b < 4096; b++) {
        st = (st + 1397U) & 2047U;
        uint32_t keybit = (st >> 3) & 1U;
        uint32_t u; memcpy(&u, &rec_A[b], 4);
        uint32_t bit = (u & 1U) ^ keybit;
        rec_B[b >> 3] |= (uint8_t)(bit << (b & 7));
    }
    int okB = (memcmp(secret_B, rec_B, 512) == 0);
    uint8_t bad_B[512] = {0}; st = 777;
    for (int b = 0; b < 4096; b++) {
        st = (st + 1399U) & 2047U;
        uint32_t u; memcpy(&u, &rec_A[b], 4);
        bad_B[b >> 3] |= (uint8_t)(((u & 1U) ^ ((st >> 3) & 1U)) << (b & 7));
    }
    int bad_eq = 0; for (int i = 0; i < 512; i++) if (bad_B[i] == secret_B[i]) bad_eq++;

    printf("[WILD #02 Schrodinger Tensor] 16 KiB Blob (%.2f KiB) -> KeyA ECG=%s | KeyB 512B=%s | WrongKey match=%d/512 B\n",
           bsz / 1024.0, okA ? "EXACT" : "FAIL", okB ? "EXACT" : "FAIL", bad_eq);
    free(blob);
    return (!okA || !okB || bad_eq > 20) ? 1 : 0;
}

// ============================================================================
// #03 WILD: CPU Cache Covert Channel + Logistic Decoder
// ============================================================================
static int run_wild3_cache_covert_arc(void) {
    uint8_t* probe = amalloc(4096, 64);
    memset(probe, 1, 4096);
    volatile uint8_t* target = probe + 17 * 64;

    const int NBITS = 256;
    uint8_t tx_bits[256];
    uint64_t rng = 0x9988776655443322ULL;
    for (int i = 0; i < NBITS; i++) { rng = splitmix64(rng); tx_bits[i] = (uint8_t)(rng & 1); }

    uint64_t hit_sum = 0, miss_sum = 0;
    int hit_n = 0, miss_n = 0;
    uint64_t cycles[256];

    for (int i = 0; i < NBITS; i++) {
        _mm_clflush((const void*)target);
        _mm_mfence();
        if (tx_bits[i] == 1) {
            volatile uint8_t tmp = *target; (void)tmp;
        }
        _mm_lfence();
        unsigned int aux;
        uint64_t t0 = __rdtscp(&aux);
        volatile uint8_t v = *target; (void)v;
        uint64_t t1 = __rdtscp(&aux);
        uint64_t dt = t1 - t0;
        cycles[i] = dt;
        if (tx_bits[i]) { hit_sum += dt; hit_n++; } else { miss_sum += dt; miss_n++; }
    }
    double avg_hit = (double)hit_sum / hit_n;
    double avg_miss = (double)miss_sum / miss_n;
    double thresh = 0.5 * (avg_hit + avg_miss);

    int correct = 0;
    for (int i = 0; i < NBITS; i++) {
        double z = -0.15 * ((double)cycles[i] - thresh);
        double phat = 1.0 / (1.0 + exp(-z));
        uint8_t rx = (phat >= 0.5) ? 1 : 0;
        if (rx == tx_bits[i]) correct++;
    }
    printf("[WILD #03 CPU rdtscp Cache Covert Channel] L1 Hit=%.1f cyc vs CLFLUSH Miss=%.1f cyc | Decoded=%d/%d bits (%.1f%%)\n",
           avg_hit, avg_miss, correct, NBITS, 100.0 * correct / NBITS);
    afree(probe);
    return (correct < 245) ? 1 : 0;
}

// ============================================================================
// #04 WILD: 1.00 GiB Virtual Float* over a 1 MiB LRU Ring
// ============================================================================
#define V4_PAGES 16384
#define V4_PSIZE 65536
#define V4_SLOTS 16

static uint8_t* g_v4_base = NULL;
static int      g_v4_ring[V4_SLOTS];
static int      g_v4_head = 0;
static volatile long g_v4_faults = 0;

#ifdef _WIN32
static LONG WINAPI v4_veh(EXCEPTION_POINTERS* ep) {
    if (ep->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    uintptr_t addr = (uintptr_t)ep->ExceptionRecord->ExceptionInformation[1];
    uintptr_t base = (uintptr_t)g_v4_base;
    if (addr < base || addr >= base + (size_t)V4_PAGES * V4_PSIZE) return EXCEPTION_CONTINUE_SEARCH;
    int pid = (int)((addr - base) / V4_PSIZE);
    g_v4_faults++;
    int old_pid = g_v4_ring[g_v4_head];
    if (old_pid >= 0) VirtualFree(g_v4_base + (size_t)old_pid * V4_PSIZE, V4_PSIZE, MEM_DECOMMIT);
    g_v4_ring[g_v4_head] = pid;
    g_v4_head = (g_v4_head + 1) % V4_SLOTS;
    float* pg = (float*)(g_v4_base + (size_t)pid * V4_PSIZE);
    if (!VirtualAlloc(pg, V4_PSIZE, MEM_COMMIT, PAGE_READWRITE)) ExitProcess(98);
    for (int i = 0; i < V4_PSIZE / 4; i++) pg[i] = (float)pid + 0.001f * (float)i;
    DWORD oldp;
    VirtualProtect(pg, V4_PSIZE, PAGE_READONLY, &oldp);
    return EXCEPTION_CONTINUE_EXECUTION;
}
#else
static void v4_segv(int sig, siginfo_t* si, void* uctx) {
    (void)sig; (void)uctx;
    uintptr_t addr = (uintptr_t)si->si_addr;
    uintptr_t base = (uintptr_t)g_v4_base;
    if (addr < base || addr >= base + (size_t)V4_PAGES * V4_PSIZE) _exit(98);
    int pid = (int)((addr - base) / V4_PSIZE);
    g_v4_faults++;
    int old_pid = g_v4_ring[g_v4_head];
    if (old_pid >= 0) {
        void* op = g_v4_base + (size_t)old_pid * V4_PSIZE;
        mprotect(op, V4_PSIZE, PROT_NONE);
        madvise(op, V4_PSIZE, MADV_DONTNEED);
    }
    g_v4_ring[g_v4_head] = pid;
    g_v4_head = (g_v4_head + 1) % V4_SLOTS;
    float* pg = (float*)(g_v4_base + (size_t)pid * V4_PSIZE);
    mprotect(pg, V4_PSIZE, PROT_READ | PROT_WRITE);
    for (int i = 0; i < V4_PSIZE / 4; i++) pg[i] = (float)pid + 0.001f * (float)i;
    mprotect(pg, V4_PSIZE, PROT_READ);
}
#endif

static int run_wild4_virtual_1gb_ring(void) {
    for (int i = 0; i < V4_SLOTS; i++) g_v4_ring[i] = -1;
#ifdef _WIN32
    g_v4_base = VirtualAlloc(NULL, (size_t)V4_PAGES * V4_PSIZE, MEM_RESERVE, PAGE_NOACCESS);
    AddVectoredExceptionHandler(1, v4_veh);
#else
    g_v4_base = mmap(NULL, (size_t)V4_PAGES * V4_PSIZE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    struct sigaction sa = {0}, old_sa;
    sa.sa_sigaction = v4_segv; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, &old_sa);
#endif

    volatile float* vptr = (volatile float*)g_v4_base;
    int err = 0;
    double t0 = now_s();
    for (int q = 0; q < 500; q++) {
        uint64_t idx = splitmix64(q + 1) % ((uint64_t)V4_PAGES * (V4_PSIZE / 4));
        float got = vptr[idx];
        int pid = (int)(idx / (V4_PSIZE / 4));
        int off = (int)(idx % (V4_PSIZE / 4));
        float exp = (float)pid + 0.001f * (float)off;
        if (got != exp) err++;
    }
    double dt = now_s() - t0;
#ifdef _WIN32
    VirtualFree(g_v4_base, 0, MEM_RELEASE);
#else
    sigaction(SIGSEGV, &old_sa, NULL);
    munmap(g_v4_base, (size_t)V4_PAGES * V4_PSIZE);
#endif

    printf("[WILD #04 1.00 GiB float* LRU-Ring (1 MiB Cap)] 500 Random Derefs -> Faults=%d | Errors=%d | %.1f us/deref\n",
           (int)g_v4_faults, err, dt * 1e6 / 500.0);
    return err ? 1 : 0;
}

// ============================================================================
// #05 WILD: AVX2 2-Bit Packed DNA Genome
// ============================================================================
static int run_wild5_avx2_dna_2bit(void) {
    const size_t NBASES = 64ULL * 1024 * 1024;
    const size_t NBYTES = NBASES / 4;
    uint8_t* dna = amalloc(NBYTES, 32);
    uint64_t rng = 0x1122334455667788ULL;
    uint64_t* d64 = (uint64_t*)dna;
    for (size_t i = 0; i < NBYTES / 8; i++) { rng = splitmix64(rng); d64[i] = rng; }

    uint32_t motif = 0xCAFEBABEU;
    for (int k = 0; k < 10; k++) {
        size_t pos = (500000 + k * 1234567) & ~3ULL;
        memcpy(dna + pos, &motif, 4);
    }

    uint8_t* comp = amalloc(NBYTES, 32);
    __m256i xor_ff = _mm256_set1_epi8((char)0xFF);
    __m256i target_v = _mm256_set1_epi32((int)motif);
    uint64_t hits = 0;

    double t0 = now_s();
    for (size_t i = 0; i < NBYTES; i += 32) {
        __m256i v = _mm256_load_si256((const __m256i*)(dna + i));
        __m256i c = _mm256_xor_si256(v, xor_ff);
        _mm256_stream_si256((__m256i*)(comp + i), c);
        __m256i eq = _mm256_cmpeq_epi32(v, target_v);
        int m = _mm256_movemask_epi8(eq);
        if (m) hits += (uint64_t)__builtin_popcount((unsigned)m) / 4;
    }
    _mm_sfence();
    double dt = now_s() - t0;

    int ok = 1;
    for (size_t i = 0; i < 1024; i++) if ((uint8_t)(~comp[i]) != dna[i]) ok = 0;

    printf("[WILD #05 AVX2 64M-Base DNA 2-Bit] 64 MiB -> 16 MiB | Complement+Scan=%.2f ms (%.1f Gbases/s!) | 16-mer Hits=%llu/10 | Exact=%s\n",
           dt * 1e3, (NBASES / 1e9) / dt, (unsigned long long)hits, ok ? "EXACT" : "FAIL");
    afree(dna); afree(comp);
    return (!ok || hits != 10) ? 1 : 0;
}

int main(void) {
    printf("=== XENO ULTRA-WILD : BATCH 1 (WILD #01 -> #05) ===\n");
    int rc = 0;
    rc |= run_wild1_sigsegv_exec();
    rc |= run_wild2_schrodinger_blob();
    rc |= run_wild3_cache_covert_arc();
    rc |= run_wild4_virtual_1gb_ring();
    rc |= run_wild5_avx2_dna_2bit();
    printf("WILD BATCH 1 RC=%d\n", rc);
    return rc;
}
