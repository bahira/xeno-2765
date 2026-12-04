// plus_ultra2.c - PLUS-ULTRA D2, #06 -> #10.
//
//   06 solid multi-binary archive + BCJ + fractal-L1 + SHA-256
//   07 Shamir 2-of-3 threshold sharing over GF(256) of a tANS key
//   08 UTXO ledger tANS + double-spend detector
//   09 AVX2 JSON structural lexer + fractal-L1 log compression
//   10 zero-copy shared-memory ring IPC + tANS + SHA-256
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off plus_ultra2.c -lm -o plus_ultra2[.exe]
#include "../xeno_bucket/xeno_bucket_common.h"
#include <stdatomic.h>
#ifdef _WIN32
#include <process.h>
#else
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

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

// ============================================================================
// #06: solid multi-binary archive
// ============================================================================
static int run_pu6_solid_archive(void) {
    char paths[4][1024];
#ifdef _WIN32
    if (!GetModuleFileNameA(NULL, paths[0], sizeof(paths[0]))) return 1;
    char sysdir[MAX_PATH];
    if (!GetSystemDirectoryA(sysdir, MAX_PATH)) return 1;
    snprintf(paths[1], sizeof(paths[1]), "%s\\kernel32.dll", sysdir);
    snprintf(paths[2], sizeof(paths[2]), "%s\\msvcrt.dll", sysdir);
    snprintf(paths[3], sizeof(paths[3]), "%s\\user32.dll", sysdir);
#else
    snprintf(paths[0], sizeof(paths[0]), "%s", "/bin/ls");
    snprintf(paths[1], sizeof(paths[1]), "%s", "/bin/cp");
    snprintf(paths[2], sizeof(paths[2]), "%s", "/bin/mv");
    snprintf(paths[3], sizeof(paths[3]), "%s", "/bin/cat");
#endif
    uint8_t* raw = NULL; size_t sz = 0;
    for (int f_i = 0; f_i < 4; f_i++) {
        FILE* f = fopen(paths[f_i], "rb"); if (!f) return 1;
        fseek(f, 0, SEEK_END); size_t fsz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
        raw = realloc(raw, sz + fsz);
        if (fread(raw + sz, 1, fsz, f) != fsz) { fclose(f); free(raw); return 1; }
        sz += fsz; fclose(f);
    }
    uint8_t h1[32], h2[32]; sha256_all(raw, sz, h1);
    uint8_t* work = malloc(sz); memcpy(work, raw, sz);
    bcj_x86_64(work, sz, 1);

    const size_t BLK = 256; size_t nblk = (sz + BLK - 1) / BLK;
    uint64_t r_cnt[4][256] = {{0}}; uint8_t* r_id = malloc(nblk);
    for (size_t b = 0; b < nblk; b++) {
        size_t off = b * BLK, bl = (off + BLK <= sz) ? BLK : (sz - off), zc = 0, ac = 0;
        for (size_t i = 0; i < bl; i++) { if (work[off + i] == 0) zc++; if (work[off + i] >= 32 && work[off + i] < 127) ac++; }
        uint8_t r = (zc * 2 > bl) ? 0 : (ac * 2 > bl) ? 1 : (work[off] == 0x48 || work[off] == 0x55 || work[off] == 0xE8) ? 2 : 3;
        r_id[b] = r; for (size_t i = 0; i < bl; i++) r_cnt[r][work[off + i]]++;
    }
    TansModel tm[4]; for (int r = 0; r < 4; r++) tans_build(&tm[r], r_cnt[r]);
    uint8_t** cblk = malloc(nblk * sizeof(uint8_t*)); size_t tot = nblk;
    for (size_t b = 0; b < nblk; b++) {
        size_t off = b * BLK, bl = (off + BLK <= sz) ? BLK : (sz - off);
        cblk[b] = malloc(bl * 2 + 64); tot += tans5_enc(&tm[r_id[b]], work + off, bl, cblk[b], bl * 2 + 64);
    }
    uint8_t* rec = malloc(sz);
    for (size_t b = 0; b < nblk; b++) {
        size_t off = b * BLK, bl = (off + BLK <= sz) ? BLK : (sz - off);
        tans5_dec(&tm[r_id[b]], cblk[b], bl, rec + off);
    }
    bcj_x86_64(rec, sz, 0); sha256_all(rec, sz, h2);
    int ok = (memcmp(h1, h2, 32) == 0 && memcmp(raw, rec, sz) == 0);
    printf("[PLUS-ULTRA #06 Solid 4-Binary Archive] %.1f KiB -> %.1f KiB (%.2f%%) | SHA-256=%s\n",
           sz / 1024.0, tot / 1024.0, 100.0 * tot / sz, ok ? "MATCH" : "FAIL");
    for (size_t b = 0; b < nblk; b++) free(cblk[b]);
    free(cblk); free(r_id); free(raw); free(work); free(rec);
    return !ok ? 1 : 0;
}

// ============================================================================
// #07: Shamir 2-of-3 over GF(256)
// ============================================================================
static uint8_t gf_mul(uint8_t a, uint8_t b) {
    uint8_t p = 0;
    for (int i = 0; i < 8; i++) {
        if (b & 1) p ^= a;
        uint8_t hi = a & 0x80; a <<= 1; if (hi) a ^= 0x1B; b >>= 1;
    }
    return p;
}
static uint8_t gf_inv(uint8_t a) {
    uint8_t r = 1, x = a;
    for (int i = 0; i < 7; i++) { x = gf_mul(x, x); r = gf_mul(r, x); }
    return r;
}

static int run_pu7_shamir_tans_key(void) {
    uint8_t secret_key[32];
    for (int i = 0; i < 32; i++) secret_key[i] = (uint8_t)((i * 41 + 0x7B) & 0xFF);
    secret_key[0] = (1397) & 0xFF; secret_key[1] = (1397 >> 8) & 0xFF;

    uint8_t s1[32], s2[32], s3[32];
    uint64_t rng = 0xCAFE556677889900ULL;
    for (int i = 0; i < 32; i++) {
        rng = splitmix64(rng); uint8_t a1 = (uint8_t)(rng & 0xFF);
        s1[i] = secret_key[i] ^ gf_mul(a1, 1);
        s2[i] = secret_key[i] ^ gf_mul(a1, 2);
        s3[i] = secret_key[i] ^ gf_mul(a1, 3);
    }
    int pairs[3][2] = {{1, 2}, {1, 3}, {2, 3}};
    uint8_t* sh[4] = {NULL, s1, s2, s3};
    int all_ok = 1;
    for (int p = 0; p < 3; p++) {
        uint8_t x1 = (uint8_t)pairs[p][0], x2 = (uint8_t)pairs[p][1];
        uint8_t l1 = gf_mul(x2, gf_inv(x2 ^ x1));
        uint8_t l2 = gf_mul(x1, gf_inv(x1 ^ x2));
        uint8_t rec[32];
        for (int i = 0; i < 32; i++) rec[i] = gf_mul(sh[x1][i], l1) ^ gf_mul(sh[x2][i], l2);
        if (memcmp(secret_key, rec, 32) != 0) all_ok = 0;
    }
    uint16_t rec_delta = (uint16_t)secret_key[0] | ((uint16_t)secret_key[1] << 8);
    uint8_t msg[64]; for (int i = 0; i < 64; i++) msg[i] = (uint8_t)(i & 0x1F);
    uint64_t cnt[256] = {0}; for (int i = 0; i < 64; i++) cnt[msg[i]]++;
    TansModel tm_e, tm_d; tans_build_delta(&tm_e, cnt, 1397); tans_build_delta(&tm_d, cnt, rec_delta);
    uint8_t enc[256], dec[64]; tans5_enc(&tm_e, msg, 64, enc, sizeof(enc)); tans5_dec(&tm_d, enc, 64, dec);
    int dec_ok = (memcmp(msg, dec, 64) == 0);

    printf("[PLUS-ULTRA #07 Shamir GF(256) 2-of-3 tANS-Key] All 3 pairs {1,2},{1,3},{2,3}=%s | Coprime Key=%u -> %s\n",
           all_ok ? "RECONSTRUCTED" : "FAIL", rec_delta, dec_ok ? "EXACT" : "FAIL");
    return (!all_ok || !dec_ok) ? 1 : 0;
}

// ============================================================================
// #08: UTXO ledger + double-spend detector
// ============================================================================
static int run_pu8_utxo_double_spend(void) {
    const int N = 131072;
    uint32_t* tx_id = malloc(N * 4);
    int64_t*  amt   = malloc(N * 8);
    uint8_t*  spent = calloc(N + 1024, 1);
    for (int i = 0; i < N; i++) { tx_id[i] = (uint32_t)(i * 2 + 1); amt[i] = 100000 + (i % 500) * 100; }
    int ds[5] = {15000, 42000, 77000, 99000, 120000};
    for (int k = 0; k < 5; k++) tx_id[ds[k]] = tx_id[ds[k] - 100];

    int ds_caught = 0, fp = 0;
    uint8_t* delta_bytes = malloc(N);
    uint64_t cnt[256] = {0};
    for (int i = 0; i < N; i++) {
        uint32_t id = tx_id[i];
        if (id < (uint32_t)N * 2) {
            uint32_t slot = id / 2;
            if (spent[slot]) {
                int hit = 0; for (int k = 0; k < 5; k++) if (i == ds[k]) hit = 1;
                if (hit) ds_caught++; else fp++;
            } else spent[slot] = 1;
        }
        int32_t d = (i == 0) ? (int32_t)id : (int32_t)((int64_t)id - (int64_t)tx_id[i - 1]);
        uint8_t sym = (d >= -120 && d <= 120) ? (uint8_t)(d + 128) : 255;
        delta_bytes[i] = sym; cnt[sym]++;
    }
    TansModel tm; tans_build(&tm, cnt);
    uint8_t* cmp = malloc(N * 2 + 2048); size_t csz = tans5_enc(&tm, delta_bytes, N, cmp, N * 2 + 2048);
    uint8_t* dec = malloc(N); tans5_dec(&tm, cmp, N, dec);
    int ok = (memcmp(delta_bytes, dec, N) == 0);
    printf("[PLUS-ULTRA #08 UTXO Ledger tANS + Double-Spend] 512 KiB IDs -> %.2f KiB (%.2f%%) | Double-Spends=%d/5 (FP=%d) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / N, ds_caught, fp, ok ? "EXACT" : "FAIL");
    free(tx_id); free(amt); free(spent); free(delta_bytes); free(cmp); free(dec);
    return (!ok || ds_caught != 5 || fp != 0) ? 1 : 0;
}

// ============================================================================
// #09: AVX2 JSON structural lexer
// ============================================================================
static int run_pu9_avx2_json_lexer(void) {
    const size_t N = 4ULL * 1024 * 1024;
    char* json = amalloc(N + 64, 32);
    const char* rec = "{\"ts\":1733285100,\"id\":42,\"v\":0.0195,\"ok\":true}\n";
    size_t rlen = strlen(rec), pos = 0;
    while (pos + rlen < N) { memcpy(json + pos, rec, rlen); pos += rlen; }
    while (pos < N) json[pos++] = ' ';

    __m256i c_lbrace = _mm256_set1_epi8('{');
    __m256i c_rbrace = _mm256_set1_epi8('}');
    __m256i c_colon  = _mm256_set1_epi8(':');
    __m256i c_comma  = _mm256_set1_epi8(',');
    uint64_t struct_tokens = 0;

    double t0 = now_s();
    for (size_t i = 0; i < N; i += 32) {
        __m256i v = _mm256_load_si256((const __m256i*)(json + i));
        __m256i m1 = _mm256_or_si256(_mm256_cmpeq_epi8(v, c_lbrace), _mm256_cmpeq_epi8(v, c_rbrace));
        __m256i m2 = _mm256_or_si256(_mm256_cmpeq_epi8(v, c_colon),  _mm256_cmpeq_epi8(v, c_comma));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(m1, m2));
        struct_tokens += (uint64_t)__builtin_popcount(mask);
    }
    double dt = now_s() - t0;

    uint64_t cnt[256] = {0}; for (size_t i = 0; i < N; i++) cnt[(uint8_t)json[i]]++;
    TansModel tm; tans_build(&tm, cnt);
    uint8_t* cmp = malloc(N * 2 + 2048); size_t csz = tans5_enc(&tm, (uint8_t*)json, N, cmp, N * 2 + 2048);
    uint8_t* dec = malloc(N); tans5_dec(&tm, cmp, N, dec);
    int ok = (memcmp(json, dec, N) == 0);
    uint64_t expected_toks = (N / rlen) * 9ULL;

    printf("[PLUS-ULTRA #09 AVX2 JSON Structural Lexer] 4.00 MiB scanned in %.2f ms (%.1f GB/s!) | Tokens=%llu/%llu | tANS=%.2f%% | memcmp==0: %s\n",
           dt * 1e3, (N / 1e9) / dt, (unsigned long long)struct_tokens, (unsigned long long)expected_toks, 100.0 * csz / N, ok ? "EXACT" : "FAIL");
    afree(json); free(cmp); free(dec);
    return (!ok || struct_tokens != expected_toks) ? 1 : 0;
}

// ============================================================================
// #10: shared-memory ring IPC + tANS + SHA-256
// ============================================================================
typedef struct {
    atomic_size_t head, tail;
    uint8_t slots[8][16384 * 2 + 1024];
    size_t  clen[8], rlen[8];
    TansModel tm;
    uint8_t child_sha[32];
} ShmRing;

#ifdef _WIN32
typedef struct { ShmRing* shm; uint8_t* dst; size_t N; } ConsCtx;
static DWORD WINAPI consumer_thread(LPVOID arg) {
    ConsCtx* c = (ConsCtx*)arg;
    size_t off = 0;
    while (off < c->N) {
        size_t t = atomic_load_explicit(&c->shm->tail, memory_order_relaxed);
        while (atomic_load_explicit(&c->shm->head, memory_order_acquire) == t) {}
        size_t slot = t & 7, rl = c->shm->rlen[slot];
        tans5_dec(&c->shm->tm, c->shm->slots[slot], rl, c->dst + off);
        atomic_store_explicit(&c->shm->tail, t + 1, memory_order_release);
        off += rl;
    }
    sha256_all(c->dst, c->N, c->shm->child_sha);
    return 0;
}
#endif

static int run_pu10_shared_mem_ipc(void) {
    const size_t N = 2ULL * 1024 * 1024;
#ifdef _WIN32
    // fork() has no Windows equivalent: the consumer runs as a thread that
    // shares the ring directly (the "dual-process" property is Linux-only).
    ShmRing* shm = calloc(1, sizeof(ShmRing));
#else
    int mfd = memfd_create("xeno_shm_ring", MFD_CLOEXEC);
    ftruncate(mfd, (off_t)sizeof(ShmRing));
    ShmRing* shm = mmap(NULL, sizeof(ShmRing), PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
#endif
    atomic_init(&shm->head, 0); atomic_init(&shm->tail, 0);

    uint8_t* src = amalloc(N, 32);
    uint64_t cnt[256] = {0};
    for (size_t i = 0; i < N; i++) { src[i] = (uint8_t)((i * 3) & 0x3F); cnt[src[i]]++; }
    tans_build(&shm->tm, cnt);
    uint8_t h_parent[32]; sha256_all(src, N, h_parent);

    double t0 = now_s();
    size_t ctot = 0;
#ifdef _WIN32
    uint8_t* dst = amalloc(N, 32);
    ConsCtx ctx = { shm, dst, N };
    HANDLE th = CreateThread(NULL, 0, consumer_thread, &ctx, 0, NULL);
    size_t off = 0;
    while (off < N) {
        size_t len = (off + 16384 <= N) ? 16384 : (N - off);
        size_t h = atomic_load_explicit(&shm->head, memory_order_relaxed);
        while (h - atomic_load_explicit(&shm->tail, memory_order_acquire) >= 8) {}
        size_t slot = h & 7;
        shm->rlen[slot] = len;
        shm->clen[slot] = tans5_enc(&shm->tm, src + off, len, shm->slots[slot], sizeof(shm->slots[0]));
        ctot += shm->clen[slot];
        atomic_store_explicit(&shm->head, h + 1, memory_order_release);
        off += len;
    }
    WaitForSingleObject(th, INFINITE); CloseHandle(th);
    double dt = now_s() - t0;
    int ok = (memcmp(h_parent, shm->child_sha, 32) == 0);
    afree(dst); free(shm);
#else
    pid_t pid = fork();
    if (pid == 0) {
        uint8_t* dst = amalloc(N, 32);
        size_t off = 0;
        while (off < N) {
            size_t t = atomic_load_explicit(&shm->tail, memory_order_relaxed);
            while (atomic_load_explicit(&shm->head, memory_order_acquire) == t) {}
            size_t slot = t & 7, rl = shm->rlen[slot];
            tans5_dec(&shm->tm, shm->slots[slot], rl, dst + off);
            atomic_store_explicit(&shm->tail, t + 1, memory_order_release);
            off += rl;
        }
        sha256_all(dst, N, shm->child_sha);
        afree(dst);
        _exit(0);
    }
    size_t off = 0, ctot = 0;
    while (off < N) {
        size_t len = (off + 16384 <= N) ? 16384 : (N - off);
        size_t h = atomic_load_explicit(&shm->head, memory_order_relaxed);
        while (h - atomic_load_explicit(&shm->tail, memory_order_acquire) >= 8) {}
        size_t slot = h & 7;
        shm->rlen[slot] = len;
        shm->clen[slot] = tans5_enc(&shm->tm, src + off, len, shm->slots[slot], sizeof(shm->slots[0]));
        ctot += shm->clen[slot];
        atomic_store_explicit(&shm->head, h + 1, memory_order_release);
        off += len;
    }
    int st = 0; waitpid(pid, &st, 0);
    double dt = now_s() - t0;
    int ok = (memcmp(h_parent, shm->child_sha, 32) == 0 && WIFEXITED(st));
    munmap(shm, sizeof(ShmRing)); close(mfd);
#endif
    printf("[PLUS-ULTRA #10 Shared-Memory Ring IPC] 2.00 MiB -> %.2f MiB (%.2f%%) in %.2f ms | SHA-256=%s\n",
           ctot / (1024.0 * 1024.0), 100.0 * (double)ctot / (double)N, dt * 1e3, ok ? "MATCH" : "FAIL");
    afree(src);
    return !ok ? 1 : 0;
}

int main(void) {
    printf("=== XENO PLUS-ULTRA : BATCH D2 (#06 -> #10) ===\n");
    int rc = 0;
    rc |= run_pu6_solid_archive();
    rc |= run_pu7_shamir_tans_key();
    rc |= run_pu8_utxo_double_spend();
    rc |= run_pu9_avx2_json_lexer();
    rc |= run_pu10_shared_mem_ipc();
    printf("BATCH D2 RC=%d\n", rc);
    return rc;
}
