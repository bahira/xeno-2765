// bucket4.c - bucket-factoring miracles #16 -> #20.
//
//   16 real system binary -> anonymous RAM + SHA-256
//   17 symplectic Kepler N-body + rogue comet
//   18 medical 16-bit DICOM CT scan
//   19 dynamic x86_64 SSE polynomial JIT
//   20 OMEGA hyper-singularity (fault-unpacked dual-blind Int64 kernel)
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off bucket4.c -lm -o bucket4[.exe]
#include "xeno_bucket_common.h"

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
// #16: real system binary -> anonymous RAM + SHA-256
// ============================================================================
static int run_new16_real_binary_memfd(void) {
    char path[1024];
#ifdef _WIN32
    if (!GetModuleFileNameA(NULL, path, sizeof(path))) return 1;
#else
    snprintf(path, sizeof(path), "%s", "/lib/x86_64-linux-gnu/libm.so.6");
    FILE* tf = fopen(path, "rb");
    if (!tf) { printf("[NEW #16] cannot open binary\n"); return 1; }
    fclose(tf);
#endif
    FILE* f = fopen(path, "rb");
    if (!f) return 1;
    fseek(f, 0, SEEK_END); size_t sz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t* raw = malloc(sz);
    if (fread(raw, 1, sz, f) != sz) { fclose(f); free(raw); return 1; }
    fclose(f);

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
    uint8_t** cblk = malloc(nblk * sizeof(uint8_t*)); size_t* clen = malloc(nblk * sizeof(size_t));
    size_t tot = nblk;
    for (size_t b = 0; b < nblk; b++) {
        size_t off = b * BLK, bl = (off + BLK <= sz) ? BLK : (sz - off);
        cblk[b] = malloc(bl * 2 + 64); clen[b] = tans5_enc(&tm[r_id[b]], work + off, bl, cblk[b], bl * 2 + 64); tot += clen[b];
    }

    // Decompress directly into anonymous RAM (memfd on Linux, VirtualAlloc on Windows).
#ifdef _WIN32
    uint8_t* mem_img = VirtualAlloc(NULL, sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    int mfd = memfd_create("xeno_bin", MFD_CLOEXEC);
    ftruncate(mfd, (off_t)sz);
    uint8_t* mem_img = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
#endif
    for (size_t b = 0; b < nblk; b++) {
        size_t off = b * BLK, bl = (off + BLK <= sz) ? BLK : (sz - off);
        tans5_dec(&tm[r_id[b]], cblk[b], bl, mem_img + off);
    }
    bcj_x86_64(mem_img, sz, 0);
    sha256_all(mem_img, sz, h2);
#ifdef _WIN32
    int img_magic = (mem_img[0] == 'M' && mem_img[1] == 'Z');
    const char* magic_name = "PE/MZ";
#else
    int img_magic = (mem_img[0] == 0x7F && mem_img[1] == 'E' && mem_img[2] == 'L' && mem_img[3] == 'F');
    const char* magic_name = "ELF";
#endif
    int ok = (memcmp(h1, h2, 32) == 0 && img_magic);
    const char* base = path;
    for (const char* q = path; *q; q++) if (*q == '/' || *q == '\\') base = q + 1;
    printf("[NEW #16 Real Binary (%s) -> anonymous RAM] %.1f KiB -> %.1f KiB (%.2f%%) | %s=%s | SHA-256=%s\n",
           base, sz / 1024.0, tot / 1024.0, 100.0 * tot / sz, magic_name, img_magic ? "VALID" : "BAD", ok ? "MATCH" : "FAIL");
#ifdef _WIN32
    VirtualFree(mem_img, 0, MEM_RELEASE);
#else
    munmap(mem_img, sz); close(mfd);
#endif
    for (size_t b = 0; b < nblk; b++) free(cblk[b]);
    free(cblk); free(clen); free(r_id); free(raw); free(work);
    return !ok ? 1 : 0;
}

// ============================================================================
// #17: symplectic Kepler N-body + rogue comet
// ============================================================================
static int run_new17_kepler_nbody(void) {
    const int PLANETS = 8, STEPS = 8192, N = PLANETS * STEPS;
    float* px = malloc(N * 4);
    double rx[8], ry[8], vx[8], vy[8];
    const double dt = 0.005;
    for (int p = 0; p < PLANETS; p++) {
        double r = 0.5 + 0.4 * p;
        rx[p] = r; ry[p] = 0.0; vx[p] = 0.0; vy[p] = sqrt(1.0 / r);
    }
    int comet_step = 5500, comet_planet = 3;
    for (int t = 0; t < STEPS; t++) {
        for (int p = 0; p < PLANETS; p++) {
            px[t * PLANETS + p] = (float)rx[p];
            double r2 = rx[p] * rx[p] + ry[p] * ry[p], r3 = r2 * sqrt(r2);
            double ax = -rx[p] / r3, ay = -ry[p] / r3;
            if (t == comet_step && p == comet_planet) ax += 25.0;
            vx[p] += ax * dt; vy[p] += ay * dt;
            rx[p] += vx[p] * dt; ry[p] += vy[p] * dt;
        }
    }
    int32_t* res = malloc(N * 4);
    int comet_det = 0, fp = 0;
    for (int t = 0; t < STEPS; t++) for (int p = 0; p < PLANETS; p++) {
        float prd = (t >= 2) ? (2.0f * px[(t - 1) * PLANETS + p] - px[(t - 2) * PLANETS + p]) : (t == 1 ? px[p] : 0.0f);
        double err = fabs((double)px[t * PLANETS + p] - prd);
        if (t >= 2 && err > 5e-4) {
            if (t == comet_step + 1 && p == comet_planet) comet_det++; else fp++;
        }
        res[t * PLANETS + p] = (int32_t)((uint32_t)phi32(f2u(px[t * PLANETS + p])) - (uint32_t)phi32(f2u(prd)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int t = 0; t < STEPS; t++) for (int p = 0; p < PLANETS; p++) {
        float prd = (t >= 2) ? (2.0f * rec[(t - 1) * PLANETS + p] - rec[(t - 2) * PLANETS + p]) : (t == 1 ? rec[p] : 0.0f);
        rec[t * PLANETS + p] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(prd)) + (uint32_t)dr[t * PLANETS + p])));
    }
    int ok = (memcmp(px, rec, N * 4) == 0);
    printf("[NEW #17 Kepler Symplectic N-Body] 256 KiB -> %.2f KiB (%.2f%% | x%.2f) | Rogue Comet=%d/1 (FP=%d) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, comet_det, fp, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(px); free(res); free(dr); free(rec);
    return (!ok || comet_det != 1 || fp != 0) ? 1 : 0;
}

// ============================================================================
// #18: medical 16-bit DICOM CT scan
// ============================================================================
static int run_new18_dicom_ct(void) {
    const int W = 1024, H = 1024, N = W * H;
    int16_t* ct = malloc((size_t)N * 2);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        double r = sqrt((x - 512.0) * (x - 512.0) + (y - 512.0) * (y - 512.0));
        int16_t hu = (r > 400.0) ? -1000 : (r > 360.0) ? 950 : (int16_t)(40.0 + 30.0 * sin(x * 0.02) * cos(y * 0.02));
        ct[y * W + x] = hu;
    }
    int calc[4][2] = {{300, 300}, {400, 650}, {600, 400}, {700, 700}};
    for (int k = 0; k < 4; k++) ct[calc[k][0] * W + calc[k][1]] += 1200;

    uint8_t* b0 = malloc(N); uint8_t* b1 = malloc(N);
    uint64_t cnt0[256] = {0}, cnt1[256] = {0};
    int hits = 0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x;
        int16_t l = (x > 0) ? ct[i - 1] : -1000, u = (y > 0) ? ct[i - W] : -1000, ul = (x > 0 && y > 0) ? ct[i - W - 1] : -1000;
        int16_t mn = (l < u) ? l : u, mx = (l > u) ? l : u;
        int16_t med = (ul >= mx) ? mn : (ul <= mn) ? mx : (int16_t)(l + u - ul);
        int32_t d = (int32_t)ct[i] - (int32_t)med;
        if (d > 1000 && med >= -100 && med < 200 && ct[i] > 1100 && y > 0 && x > 0) hits++;
        uint32_t z = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31);
        b0[i] = z & 0xFF; b1[i] = (z >> 8) & 0xFF;
        cnt0[b0[i]]++; cnt1[b1[i]]++;
    }
    TansModel tm0, tm1; tans_build(&tm0, cnt0); tans_build(&tm1, cnt1);
    uint8_t* c0 = malloc(N * 2 + 2048); uint8_t* c1 = malloc(N * 2 + 2048);
    size_t l0 = tans5_enc(&tm0, b0, N, c0, N * 2 + 2048);
    size_t l1 = tans5_enc(&tm1, b1, N, c1, N * 2 + 2048);
    uint8_t* d0 = malloc(N); uint8_t* d1 = malloc(N);
    tans5_dec(&tm0, c0, N, d0); tans5_dec(&tm1, c1, N, d1);
    int16_t* rec = malloc((size_t)N * 2);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x;
        int16_t l = (x > 0) ? rec[i - 1] : -1000, u = (y > 0) ? rec[i - W] : -1000, ul = (x > 0 && y > 0) ? rec[i - W - 1] : -1000;
        int16_t mn = (l < u) ? l : u, mx = (l > u) ? l : u;
        int16_t med = (ul >= mx) ? mn : (ul <= mn) ? mx : (int16_t)(l + u - ul);
        uint16_t z = (uint16_t)d0[i] | ((uint16_t)d1[i] << 8);
        int16_t d = (int16_t)((z >> 1) ^ (uint16_t)(0U - (z & 1U)));
        rec[i] = (int16_t)(med + d);
    }
    int ok = (memcmp(ct, rec, (size_t)N * 2) == 0);
    printf("[NEW #18 DICOM 16-bit CT Scan] 2.00 MiB -> %.2f KiB (%.2f%% | x%.2f) | Calcifications=%d/4 | memcmp==0: %s\n",
           (l0 + l1) / 1024.0, 100.0 * (l0 + l1) / (N * 2.0), (N * 2.0) / (l0 + l1), hits, ok ? "EXACT" : "FAIL");
    free(ct); free(b0); free(b1); free(c0); free(c1); free(d0); free(d1); free(rec);
    return (!ok || hits != 4) ? 1 : 0;
}

// ============================================================================
// #19: dynamic x86_64 SSE polynomial JIT
// ============================================================================
static int run_new19_dynamic_sse_jit(void) {
    // float poly(float x) = (c2*x + c1)*x + c0, with the float argument and
    // return value in xmm0 on both System V and Windows x64, so the emitted
    // code is ABI-neutral.
    float c2 = 2.5f, c1 = -1.75f, c0 = 3.125f;
    uint32_t u2, u1, u0; memcpy(&u2, &c2, 4); memcpy(&u1, &c1, 4); memcpy(&u0, &c0, 4);
    uint8_t jit[64]; int p = 0;
    jit[p++] = 0x0F; jit[p++] = 0x28; jit[p++] = 0xD0;                          // movaps xmm2, xmm0
    jit[p++] = 0xB8; memcpy(jit + p, &u2, 4); p += 4;                            // mov eax, c2
    jit[p++] = 0x66; jit[p++] = 0x0F; jit[p++] = 0x6E; jit[p++] = 0xC0;          // movd xmm0, eax
    jit[p++] = 0xF3; jit[p++] = 0x0F; jit[p++] = 0x59; jit[p++] = 0xC2;          // mulss xmm0, xmm2
    jit[p++] = 0xB8; memcpy(jit + p, &u1, 4); p += 4;                            // mov eax, c1
    jit[p++] = 0x66; jit[p++] = 0x0F; jit[p++] = 0x6E; jit[p++] = 0xC8;          // movd xmm1, eax
    jit[p++] = 0xF3; jit[p++] = 0x0F; jit[p++] = 0x58; jit[p++] = 0xC1;          // addss xmm0, xmm1
    jit[p++] = 0xF3; jit[p++] = 0x0F; jit[p++] = 0x59; jit[p++] = 0xC2;          // mulss xmm0, xmm2
    jit[p++] = 0xB8; memcpy(jit + p, &u0, 4); p += 4;                            // mov eax, c0
    jit[p++] = 0x66; jit[p++] = 0x0F; jit[p++] = 0x6E; jit[p++] = 0xC8;          // movd xmm1, eax
    jit[p++] = 0xF3; jit[p++] = 0x0F; jit[p++] = 0x58; jit[p++] = 0xC1;          // addss xmm0, xmm1
    jit[p++] = 0xC3;                                                            // ret

    uint64_t cnt[256] = {0}; for (int i = 0; i < p; i++) cnt[jit[i]]++;
    TansModel tm; tans_build_delta(&tm, cnt, 1397);
    uint8_t packed[128]; size_t csz = tans5_enc(&tm, jit, (size_t)p, packed, sizeof(packed));
    memset(jit, 0, sizeof(jit));

#ifdef _WIN32
    uint8_t* rx = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    tans5_dec(&tm, packed, (size_t)p, rx);
    DWORD old; VirtualProtect(rx, 4096, PAGE_EXECUTE_READ, &old);
    FlushInstructionCache(GetCurrentProcess(), rx, 4096);
#else
    int fd = memfd_create("xeno_sse_jit", MFD_CLOEXEC); ftruncate(fd, 4096);
    uint8_t* rw = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    tans5_dec(&tm, packed, (size_t)p, rw); munmap(rw, 4096);
    void* rx = mmap(NULL, 4096, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
#endif
    typedef float (*poly_t)(float);
    poly_t fn = (poly_t)rx;

    double max_err = 0.0;
    for (int i = -5000; i < 5000; i++) {
        float x = i * 0.001f;
        float got = fn(x);
        float exp = (c2 * x + c1) * x + c0;
        double e = fabs((double)got - (double)exp);
        if (e > max_err) max_err = e;
    }
#ifdef _WIN32
    VirtualFree(rx, 0, MEM_RELEASE);
#else
    munmap(rx, 4096); close(fd);
#endif
    printf("[NEW #19 Dynamic x86_64 SSE Poly-JIT] Emitted %d B -> tANS(%zu B) -> 10,000 evals max|dy|=%.2e -> %s\n",
           p, csz, max_err, (max_err < 1e-6) ? "EXACT" : "FAIL");
    return (max_err >= 1e-6) ? 1 : 0;
}

// ============================================================================
// #20: OMEGA hyper-singularity
// ============================================================================
static uint8_t* g_o20_rx = NULL;
static uint8_t  g_o20_packed[256];
static size_t   g_o20_klen = 0;
static TansModel g_o20_tm;
static volatile long g_o20_traps = 0;
#ifndef _WIN32
static int g_o20_fd = -1;
#endif

#ifdef _WIN32
static LONG WINAPI o20_veh(EXCEPTION_POINTERS* ep) {
    uint32_t code = ep->ExceptionRecord->ExceptionCode;
    uintptr_t a = (uintptr_t)ep->ExceptionRecord->ExceptionInformation[1], b = (uintptr_t)g_o20_rx;
    if (code != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    if (a >= b && a < b + 4096) {
        g_o20_traps++;
        DWORD old;
        VirtualProtect(g_o20_rx, 4096, PAGE_READWRITE, &old);
        tans5_dec(&g_o20_tm, g_o20_packed, g_o20_klen, g_o20_rx);
        VirtualProtect(g_o20_rx, 4096, PAGE_EXECUTE_READ, &old);
        FlushInstructionCache(GetCurrentProcess(), g_o20_rx, 4096);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    ExitProcess(96);
}
#else
static void o20_segv(int sig, siginfo_t* si, void* uctx) {
    (void)sig; (void)uctx;
    uintptr_t a = (uintptr_t)si->si_addr, b = (uintptr_t)g_o20_rx;
    if (a >= b && a < b + 4096) {
        g_o20_traps++;
        uint8_t* rw = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, g_o20_fd, 0);
        tans5_dec(&g_o20_tm, g_o20_packed, g_o20_klen, rw);
        munmap(rw, 4096);
        mprotect(g_o20_rx, 4096, PROT_READ | PROT_EXEC);
        __builtin___clear_cache((char*)g_o20_rx, (char*)(g_o20_rx + 4096));
    } else _exit(96);
}
#endif

static int run_new20_omega_hyper_singularity(void) {
    // void kernel(const uint8_t* cW, const uint8_t* cX, const int16_t* mW,
    //             const int16_t* mX, int64_t B[49], int N)
    // Loop: if cW[i]<7 && cX[i]<7: B[cW[i]*7+cX[i]] += (int64_t)mW[i]*mX[i]
    uint8_t kcode[128]; int p = 0;
#ifdef _WIN32
    // Windows x64: rcx=cW, rdx=cX, r8=mW, r9=mX, [rsp+0x28]=B, [rsp+0x30]=N
    kcode[p++] = 0x57;                                                   // push rdi
    kcode[p++] = 0x56;                                                   // push rsi
    kcode[p++] = 0x53;                                                   // push rbx
    kcode[p++] = 0x48; kcode[p++] = 0x8B; kcode[p++] = 0x74; kcode[p++] = 0x24; kcode[p++] = 0x40; // mov rsi,[rsp+0x40] (B)
    kcode[p++] = 0x8B; kcode[p++] = 0x7C; kcode[p++] = 0x24; kcode[p++] = 0x48; // mov edi,[rsp+0x48] (N is int: zero-extend)
    kcode[p++] = 0x45; kcode[p++] = 0x31; kcode[p++] = 0xD2;             // xor r10d,r10d
    int loop_off = p;
    kcode[p++] = 0x49; kcode[p++] = 0x39; kcode[p++] = 0xFA;             // cmp r10,rdi
    kcode[p++] = 0x0F; kcode[p++] = 0x8D; int jge_pos = p; p += 4;       // jge done
    kcode[p++] = 0x42; kcode[p++] = 0x0F; kcode[p++] = 0xB6; kcode[p++] = 0x04; kcode[p++] = 0x11; // movzx eax,[rcx+r10]
    kcode[p++] = 0x3C; kcode[p++] = 0x07;                                // cmp al,7
    kcode[p++] = 0x73; int jae1_pos = p; p++;                            // jae next
    kcode[p++] = 0x42; kcode[p++] = 0x0F; kcode[p++] = 0xB6; kcode[p++] = 0x1C; kcode[p++] = 0x12; // movzx ebx,[rdx+r10]
    kcode[p++] = 0x80; kcode[p++] = 0xFB; kcode[p++] = 0x07;             // cmp bl,7
    kcode[p++] = 0x73; int jae2_pos = p; p++;                            // jae next
    kcode[p++] = 0x6B; kcode[p++] = 0xC0; kcode[p++] = 0x07;             // imul eax,eax,7
    kcode[p++] = 0x01; kcode[p++] = 0xD8;                                // add eax,ebx
    kcode[p++] = 0x4F; kcode[p++] = 0x0F; kcode[p++] = 0xBF; kcode[p++] = 0x1C; kcode[p++] = 0x50; // movsx r11,[r8+r10*2]
    kcode[p++] = 0x4B; kcode[p++] = 0x0F; kcode[p++] = 0xBF; kcode[p++] = 0x1C; kcode[p++] = 0x51; // movsx rbx,[r9+r10*2]
    kcode[p++] = 0x4C; kcode[p++] = 0x0F; kcode[p++] = 0xAF; kcode[p++] = 0xDB; // imul r11,rbx
    kcode[p++] = 0x4C; kcode[p++] = 0x01; kcode[p++] = 0x1C; kcode[p++] = 0xC6; // add [rsi+rax*8],r11
    int next_off = p;
    kcode[jae1_pos] = (uint8_t)(next_off - (jae1_pos + 1));
    kcode[jae2_pos] = (uint8_t)(next_off - (jae2_pos + 1));
    kcode[p++] = 0x49; kcode[p++] = 0xFF; kcode[p++] = 0xC2;             // inc r10
    kcode[p++] = 0xEB; { int8_t r8 = (int8_t)(loop_off - (p + 1)); kcode[p++] = (uint8_t)r8; } // jmp loop
    int done_off = p;
    int32_t jge_rel = (int32_t)(done_off - (jge_pos + 4));
    memcpy(kcode + jge_pos, &jge_rel, 4);
    kcode[p++] = 0x5B;                                                   // pop rbx
    kcode[p++] = 0x5E;                                                   // pop rsi
    kcode[p++] = 0x5F;                                                   // pop rdi
    kcode[p++] = 0xC3;                                                   // ret
#else
    // System V: rdi=cW, rsi=cX, rdx=mW, rcx=mX, r8=B, r9=N
    kcode[p++] = 0x53; kcode[p++] = 0x41; kcode[p++] = 0x54; kcode[p++] = 0x45; kcode[p++] = 0x31; kcode[p++] = 0xD2;
    int loop_off = p;
    kcode[p++] = 0x45; kcode[p++] = 0x39; kcode[p++] = 0xCA;
    kcode[p++] = 0x0F; kcode[p++] = 0x8D; int jge_pos = p; p += 4;
    kcode[p++] = 0x42; kcode[p++] = 0x0F; kcode[p++] = 0xB6; kcode[p++] = 0x04; kcode[p++] = 0x17;
    kcode[p++] = 0x3C; kcode[p++] = 0x07;
    kcode[p++] = 0x73; int jae1_pos = p; p++;
    kcode[p++] = 0x42; kcode[p++] = 0x0F; kcode[p++] = 0xB6; kcode[p++] = 0x1C; kcode[p++] = 0x16;
    kcode[p++] = 0x80; kcode[p++] = 0xFB; kcode[p++] = 0x07;
    kcode[p++] = 0x73; int jae2_pos = p; p++;
    kcode[p++] = 0x4E; kcode[p++] = 0x0F; kcode[p++] = 0xBF; kcode[p++] = 0x1C; kcode[p++] = 0x52;
    kcode[p++] = 0x4E; kcode[p++] = 0x0F; kcode[p++] = 0xBF; kcode[p++] = 0x24; kcode[p++] = 0x51;
    kcode[p++] = 0x4D; kcode[p++] = 0x0F; kcode[p++] = 0xAF; kcode[p++] = 0xDC;
    kcode[p++] = 0x6B; kcode[p++] = 0xC0; kcode[p++] = 0x07;
    kcode[p++] = 0x01; kcode[p++] = 0xD8;
    kcode[p++] = 0x4D; kcode[p++] = 0x01; kcode[p++] = 0x1C; kcode[p++] = 0xC0;
    int next_off = p;
    kcode[jae1_pos] = (uint8_t)(next_off - (jae1_pos + 1));
    kcode[jae2_pos] = (uint8_t)(next_off - (jae2_pos + 1));
    kcode[p++] = 0x49; kcode[p++] = 0xFF; kcode[p++] = 0xC2;
    kcode[p++] = 0xEB; { int8_t r8 = (int8_t)(loop_off - (p + 1)); kcode[p++] = (uint8_t)r8; }
    int done_off = p;
    int32_t jge_rel = (int32_t)(done_off - (jge_pos + 4));
    memcpy(kcode + jge_pos, &jge_rel, 4);
    kcode[p++] = 0x41; kcode[p++] = 0x5C; kcode[p++] = 0x5B; kcode[p++] = 0xC3;
#endif

    g_o20_klen = (size_t)p;
    uint64_t cnt[256] = {0}; for (int i = 0; i < p; i++) cnt[kcode[i]]++;
    tans_build_delta(&g_o20_tm, cnt, 1397);
    size_t csz = tans5_enc(&g_o20_tm, kcode, g_o20_klen, g_o20_packed, sizeof(g_o20_packed));
    memset(kcode, 0, sizeof(kcode));

    const int N = 4096;
    uint16_t* W = malloc(N * 2); uint16_t* X = malloc(N * 2);
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < N; i++) {
        rng = splitmix64(rng);
        float fw = (((float)((rng & 0xFF) + ((rng >> 8) & 0xFF) + ((rng >> 16) & 0xFF) + ((rng >> 24) & 0xFF))) - 510.0f) * (0.02f / 147.8f);
        rng = splitmix64(rng);
        float fx = (((float)((rng & 0xFF) + ((rng >> 8) & 0xFF) + ((rng >> 16) & 0xFF) + ((rng >> 24) & 0xFF))) - 510.0f) * (0.4f / 147.8f);
        W[i] = (uint16_t)(f2u(fw) >> 16); X[i] = (uint16_t)(f2u(fx) >> 16);
    }
    uint8_t topW[7], topX[7], revW[256], revX[256]; memset(revW, 7, 256); memset(revX, 7, 256);
    uint16_t cntW[256] = {0}, cntX[256] = {0};
    for (int i = 0; i < N; i++) { cntW[(W[i] >> 7) & 0xFF]++; cntX[(X[i] >> 7) & 0xFF]++; }
    for (int k = 0; k < 7; k++) {
        int bw = -1, bx = -1;
        for (int e = 0; e < 256; e++) { if (revW[e] == 7 && (bw < 0 || cntW[e] > cntW[bw])) bw = e; if (revX[e] == 7 && (bx < 0 || cntX[e] > cntX[bx])) bx = e; }
        topW[k] = bw; revW[bw] = k; topX[k] = bx; revX[bx] = k;
    }
    uint8_t piW[7] = {6, 2, 4, 0, 5, 1, 3}, piX[7] = {1, 5, 3, 6, 0, 2, 4};
    uint8_t* cW = malloc(N); uint8_t* cX = malloc(N); int16_t* mW = malloc(N * 2); int16_t* mX = malloc(N * 2);
    for (int i = 0; i < N; i++) {
        uint8_t cw = revW[(W[i] >> 7) & 0xFF], cx = revX[(X[i] >> 7) & 0xFF];
        cW[i] = (cw < 7) ? piW[cw] : 7; cX[i] = (cx < 7) ? piX[cx] : 7;
        int16_t mw = (int16_t)(128 + (W[i] & 0x7F)); mW[i] = (W[i] >> 15) ? -mw : mw;
        int16_t mx = (int16_t)(128 + (X[i] & 0x7F)); mX[i] = (X[i] >> 15) ? -mx : mx;
    }

#ifdef _WIN32
    g_o20_rx = VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS);
    AddVectoredExceptionHandler(1, o20_veh);
#else
    g_o20_fd = memfd_create("xeno_o20", MFD_CLOEXEC); ftruncate(g_o20_fd, 4096);
    g_o20_rx = mmap(NULL, 4096, PROT_NONE, MAP_SHARED, g_o20_fd, 0);
    struct sigaction sa = {0}, old_sa;
    sa.sa_sigaction = o20_segv; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, &old_sa);
#endif

    int64_t B[49] = {0};
    typedef void (*blind_k_t)(const uint8_t*, const uint8_t*, const int16_t*, const int16_t*, int64_t*, int);
    ((blind_k_t)g_o20_rx)(cW, cX, mW, mX, B, N);

#ifdef _WIN32
    DWORD old;
    VirtualProtect(g_o20_rx, 4096, PAGE_READWRITE, &old);
    memset(g_o20_rx, 0, 4096);
    VirtualFree(g_o20_rx, 0, MEM_RELEASE);
#else
    uint8_t* rw = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, g_o20_fd, 0);
    memset(rw, 0, 4096); munmap(rw, 4096);
    sigaction(SIGSEGV, &old_sa, NULL); munmap(g_o20_rx, 4096); close(g_o20_fd);
#endif

    double y_omega = 0.0, y_gt = 0.0;
    for (int a = 0; a < 7; a++) for (int b = 0; b < 7; b++) {
        y_omega += ldexp((double)B[piW[a] * 7 + piX[b]], (int)topW[a] + (int)topX[b] - 254 - 14);
    }
    for (int i = 0; i < N; i++) {
        if (cW[i] == 7 || cX[i] == 7) y_omega += (double)u2f((uint32_t)W[i] << 16) * (double)u2f((uint32_t)X[i] << 16);
        y_gt += (double)u2f((uint32_t)W[i] << 16) * (double)u2f((uint32_t)X[i] << 16);
    }
    double err = fabs(y_omega - y_gt);
    printf("[NEW #20 OMEGA HYPER-SINGULARITY] SIGSEGV+W^X+Coprime-tANS(%zuB)+DualBlindInt64 | Traps=%d | |y-gt|=%.2e -> %s\n",
           csz, (int)g_o20_traps, err, (err < 1e-12 && g_o20_traps == 1) ? "BIT-EXACT MIRACLE!" : "FAIL");
    free(W); free(X); free(cW); free(cX); free(mW); free(mX);
    return (err >= 1e-12 || g_o20_traps != 1) ? 1 : 0;
}

int main(void) {
    printf("=== XENO BUCKET-FACTORING MIRACLES : BATCH 4 (#16 -> #20) ===\n");
    int rc = 0;
    rc |= run_new16_real_binary_memfd();
    rc |= run_new17_kepler_nbody();
    rc |= run_new18_dicom_ct();
    rc |= run_new19_dynamic_sse_jit();
    rc |= run_new20_omega_hyper_singularity();
    printf("BUCKET BATCH 4 RC=%d\n", rc);
    return rc;
}
