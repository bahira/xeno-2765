// benchmarks/bench_xpv4_mmap.c — GitHub issue #23: mmap the XPv4 index to pass the 8M RAM ceiling.
//
// The XPv4 retrieval index (shipped engine xp_v4_portable.c, int8 Tier-0, verbatim) is
// normally fully resident: ~145 B/key, so 8M keys = ~1.2 GB and 16M = ~2.4 GB of RAM on
// top of the FP32 K/V arrays. This driver serializes the built index to a flat file,
// then mmaps it (CreateFileMappingA / MapViewOfFile) and runs the exact query path
// (xpv4_decode) straight off the mapping — the index is never fully loaded into RAM.
//
// Checks, in order:
//   1. mmap'd index returns the SAME result as the RAM-built index
//      (argmax, out_max, chunks kept, output vector) — serialization+mmap is lossless.
//   2. argmax is exact vs an fp64 brute-force oracle over the original FP32 keys.
//   3. query-time bands (min/median/max over reps) for RAM vs mmap index.
//   4. working-set RAM at each phase (GetProcessMemoryInfo), so the ceiling is honest.
//
// Build (MinGW):
//   gcc -O3 -mavx2 -mfma -mbmi2 -fopenmp benchmarks/bench_xpv4_mmap.c \
//       -I core -I C:/Users/Yuri/Documents/xeno-repos/xeno-photon/code \
//       -o benchmarks/bench_xpv4_mmap.exe -lm -lpsapi -Wl,--stack,16777216
// Run:
//   bench_xpv4_mmap.exe [log2N=23] [--kv-mmap] [--keep]
//     --kv-mmap : generate K/V into files and mmap them too (needed at 16M, where
//                 K+V in RAM alone (~8 GB) exceeds free memory).
//     --keep    : keep the index file instead of deleting it.

#define main xp_v4_portable_main
#include "xp_v4_portable.c"
#undef main

/* ----------------------------- small helpers ----------------------------- */

static size_t align64(size_t x) { return (x + 63u) & ~(size_t)63u; }

static size_t ws_kb(void) { /* current working set */
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return (size_t)(pmc.WorkingSetSize / 1024);
    return 0;
}
static size_t peak_ws_kb(void) {
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return (size_t)(pmc.PeakWorkingSetSize / 1024);
    return 0;
}

typedef struct { HANDLE f, m; void *p; size_t sz; } MapFile;

static void map_close(MapFile *mf) {
    if (mf->p) UnmapViewOfFile(mf->p);
    if (mf->m) CloseHandle(mf->m);
    if (mf->f != INVALID_HANDLE_VALUE) CloseHandle(mf->f);
    mf->p = NULL; mf->m = NULL; mf->f = INVALID_HANDLE_VALUE;
}

static int map_ro(const char *path, MapFile *mf) {
    mf->f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL, NULL);
    if (mf->f == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(mf->f, &sz)) { map_close(mf); return -2; }
    mf->sz = (size_t)sz.QuadPart;
    mf->m = CreateFileMappingA(mf->f, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mf->m) { map_close(mf); return -3; }
    mf->p = MapViewOfFile(mf->m, FILE_MAP_READ, 0, 0, 0);
    if (!mf->p) { map_close(mf); return -4; }
    return 0;
}

/* Create/extend a file to sz bytes and map it read-write. Extending with
   SetEndOfFile gives zero-filled reads for never-written regions (cheap V=0). */
static int map_create_rw(const char *path, size_t sz, MapFile *mf) {
    mf->f = CreateFileA(path, GENERIC_READ | GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
                        FILE_ATTRIBUTE_NORMAL, NULL);
    if (mf->f == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER s; s.QuadPart = (LONGLONG)sz;
    if (!SetFilePointerEx(mf->f, s, NULL, FILE_BEGIN) || !SetEndOfFile(mf->f)) {
        map_close(mf); return -2;
    }
    mf->m = CreateFileMappingA(mf->f, NULL, PAGE_READWRITE, 0, 0, NULL);
    if (!mf->m) { map_close(mf); return -3; }
    mf->p = MapViewOfFile(mf->m, FILE_MAP_WRITE, 0, 0, 0);
    if (!mf->p) { map_close(mf); return -4; }
    mf->sz = sz;
    return 0;
}

/* ------------------------- index file format (v1) ------------------------ */
/*
 * 64-byte header: magic "XPV4MMP1", u32 version=1, T, M2, P, use_int4=0, reserved[3].
 * Then 13 planes, each starting at a 64-byte-aligned file offset (the view base is
 * 64 KB-aligned, so plane pointers stay 64-byte aligned like aligned_alloc64):
 *   pages, C_L_q, C_U_q, C_scale, k_l2_i8, v_l2_i8,
 *   k_l2_sc, v_l2_sc, C_radius, k_sc, v_sc, k_i8, v_i8
 * int8 Tier-0 only (use_int4 must be 0); that is what the 8M/209.5x bench uses.
 */

static void plane_sizes(size_t T, size_t M2, size_t P, size_t out[13]) {
    out[0] = P * sizeof(XPv4SuperPage);
    out[1] = out[2] = out[4] = out[5] = M2 * 64u;                   /* C_L_q C_U_q k_l2_i8 v_l2_i8 */
    out[3] = out[6] = out[7] = out[8] = out[9] = out[10] = M2 * 4u; /* scales + C_radius */
    out[11] = out[12] = T * 64u;                                    /* k_i8 v_i8 */
}

static int serialize_index(const XPv4 *xp, const char *path) {
    size_t sz[13], off[13], cur = 64;
    plane_sizes((size_t)xp->T, (size_t)xp->M2, (size_t)xp->P, sz);
    for (int i = 0; i < 13; i++) { off[i] = cur; cur = align64(cur + sz[i]); }

    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    unsigned char hdr[64];
    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, "XPV4MMP1", 8);
    uint32_t v1 = 1;              memcpy(hdr + 8,  &v1, 4);
    uint32_t T = (uint32_t)xp->T; memcpy(hdr + 12, &T, 4);
    uint32_t M2 = (uint32_t)xp->M2; memcpy(hdr + 16, &M2, 4);
    uint32_t P = (uint32_t)xp->P; memcpy(hdr + 20, &P, 4);
    uint32_t z = 0;               memcpy(hdr + 24, &z, 4); /* use_int4 = 0 */
    if (fwrite(hdr, 1, 64, f) != 64) { fclose(f); return -2; }

    const void *planes[13] = {
        xp->pages, xp->C_L_q, xp->C_U_q, xp->C_scale,
        xp->k_l2_i8, xp->v_l2_i8, xp->k_l2_sc, xp->v_l2_sc, xp->C_radius,
        xp->k_sc, xp->v_sc, xp->k_i8, xp->v_i8
    };
    unsigned char pad[64];
    size_t pos = 64; /* track manually: ftell overflows >2 GB on 32-bit long */
    for (int i = 0; i < 13; i++) {
        size_t want = off[i] - pos;
        if (want) {
            if (want > sizeof(pad)) { fclose(f); return -3; }
            memset(pad, 0, want);
            if (fwrite(pad, 1, want, f) != want) { fclose(f); return -4; }
            pos += want;
        }
        if (fwrite(planes[i], 1, sz[i], f) != sz[i]) { fclose(f); return -5; }
        pos += sz[i];
    }
    fclose(f);
    return 0;
}

/* Map the index file and fill a view XPv4 whose planes point into the mapping.
   NOTE: the view must NEVER be passed to free_xpv4 (it owns no allocations). */
static int open_index_view(const char *path, MapFile *mf, XPv4 *view) {
    if (map_ro(path, mf) != 0) return -1;
    if (mf->sz < 64 || memcmp(mf->p, "XPV4MMP1", 8) != 0) { map_close(mf); return -2; }
    const unsigned char *h = (const unsigned char *)mf->p;
    uint32_t version, T, M2, P, use_int4;
    memcpy(&version, h + 8, 4);  memcpy(&T, h + 12, 4);
    memcpy(&M2, h + 16, 4);      memcpy(&P, h + 20, 4);
    memcpy(&use_int4, h + 24, 4);
    if (version != 1 || use_int4 != 0 || T == 0 || T % PAGE_SZ != 0 ||
        M2 != T / CHUNK_SZ || P != T / PAGE_SZ) { map_close(mf); return -3; }

    size_t sz[13], off[13], cur = 64;
    plane_sizes(T, M2, P, sz);
    for (int i = 0; i < 13; i++) { off[i] = cur; cur = align64(cur + sz[i]); }
    if (mf->sz < cur) { map_close(mf); return -4; }

    const unsigned char *base = (const unsigned char *)mf->p;
    memset(view, 0, sizeof(*view));
    view->T = (int)T; view->M2 = (int)M2; view->P = (int)P; view->use_int4 = 0;
    view->pages    = (XPv4SuperPage *)(const void *)(base + off[0]);
    view->C_L_q    = (int8_t *)(const void *)(base + off[1]);
    view->C_U_q    = (int8_t *)(const void *)(base + off[2]);
    view->C_scale  = (float *)(const void *)(base + off[3]);
    view->k_l2_i8  = (int8_t *)(const void *)(base + off[4]);
    view->v_l2_i8  = (int8_t *)(const void *)(base + off[5]);
    view->k_l2_sc  = (float *)(const void *)(base + off[6]);
    view->v_l2_sc  = (float *)(const void *)(base + off[7]);
    view->C_radius = (float *)(const void *)(base + off[8]);
    view->k_sc     = (float *)(const void *)(base + off[9]);
    view->v_sc     = (float *)(const void *)(base + off[10]);
    view->k_i8     = (int8_t *)(const void *)(base + off[11]);
    view->v_i8     = (int8_t *)(const void *)(base + off[12]);
    return 0;
}

/* ------------------------------ fp64 oracle ------------------------------ */

static int fp64_argmax(const float *K, int T, const float *Q) {
    double best = -1e308; int barg = 0;
    #pragma omp parallel
    {
        double lm = -1e308; int la = 0;
        #pragma omp for schedule(static)
        for (int t = 0; t < T; t++) {
            const float *k = K + (size_t)t * 64;
            double s = 0.0;
            for (int d = 0; d < 64; d++) s += (double)Q[d] * (double)k[d];
            if (s > lm) { lm = s; la = t; }
        }
        #pragma omp critical
        {
            if (lm > best || (lm == best && la < barg)) { best = lm; barg = la; }
        }
    }
    return barg;
}

/* --------------------------- query timing band --------------------------- */

typedef struct { double min, med, max; } Band;

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void query_band(const XPv4 *xp, const float *Q, float delta_cut, int reps,
                       float *out, float *out_max, int *out_arg, int *out_ck, Band *b) {
    double *t = (double *)malloc((size_t)reps * sizeof(double));
    for (int w = 0; w < 10; w++) xpv4_decode(xp, Q, delta_cut, out, out_max, out_arg, out_ck);
    for (int r = 0; r < reps; r++) {
        double t0 = now_ms();
        xpv4_decode(xp, Q, delta_cut, out, out_max, out_arg, out_ck);
        t[r] = now_ms() - t0;
    }
    qsort(t, (size_t)reps, sizeof(double), cmp_dbl);
    b->min = t[0];
    b->med = t[reps / 2];
    b->max = t[reps - 1];
    free(t);
}

/* ------------------------------ dataset gen ------------------------------ */
/* Clustered manifold mirroring test_xpv4_1m.py (the 209.5x headline layout):
   NC=4096 Gaussian centers, K = center + 0.02*noise, one planted salient needle
   (fresh Gaussian * 3.0) with Q = needle + 0.01*noise. V = 0, as in that test. */

static uint64_t lcg(uint64_t *s) { *s = *s * 6364136223846793005ULL + 1442695040888963407ULL; return *s >> 33; }

static void gen_dataset(float *K, float *Q, int N, int needle) {
    const int NC = 4096, D = 64;
    float *centers = (float *)malloc((size_t)NC * D * sizeof(float));
    uint64_t rng = 12345;
    for (int i = 0; i < NC * D; i++) centers[i] = rand_normal(&rng);
    for (int i = 0; i < N; i++) {
        int c = (int)(lcg(&rng) % (uint64_t)NC);
        for (int d = 0; d < D; d++) K[i * D + d] = centers[c * D + d] + 0.02f * rand_normal(&rng);
    }
    free(centers);
    for (int d = 0; d < D; d++) { K[needle * D + d] = 3.0f * rand_normal(&rng); }
    for (int d = 0; d < D; d++) Q[d] = K[needle * D + d] + 0.01f * rand_normal(&rng);
}

/* --------------------------------- main ---------------------------------- */

int main(int argc, char **argv) {
    int log2N = 23, kv_mmap = 0, keep = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--kv-mmap")) kv_mmap = 1;
        else if (!strcmp(argv[i], "--keep")) keep = 1;
        else log2N = atoi(argv[i]);
    }
    int N = 1 << log2N, D = 64;
    size_t kv_bytes = (size_t)N * D * sizeof(float);
    const float delta_cut = 5.0f;
    const int needle = 77, reps = 20;

    char idx_path[512], kvk_path[512], kvv_path[512];
    snprintf(idx_path, sizeof(idx_path), "%s\\xpv4_index_%dM.bin",
             getenv("TEMP") ? getenv("TEMP") : ".", N >> 20);
    snprintf(kvk_path, sizeof(kvk_path), "%s\\xpv4_kvK_%dM.bin",
             getenv("TEMP") ? getenv("TEMP") : ".", N >> 20);
    snprintf(kvv_path, sizeof(kvv_path), "%s\\xpv4_kvV_%dM.bin",
             getenv("TEMP") ? getenv("TEMP") : ".", N >> 20);

    printf("XPv4 mmap index test — issue #23\n");
    printf("  N=%d keys, D=%d, int8 Tier-0, delta_cut=%.1f, needle=#%d, reps=%d\n", N, D, delta_cut, needle, reps);
    printf("  K/V in RAM: %s\n", kv_mmap ? "no (file-backed mmap)" : "yes");
    printf("  index file : %s\n\n", idx_path);

    /* Phase 1: dataset */
    float *K = NULL, *V = NULL, Q[D];
    MapFile mk = {INVALID_HANDLE_VALUE, NULL, NULL, 0}, mv = {INVALID_HANDLE_VALUE, NULL, NULL, 0};
    if (kv_mmap) {
        if (map_create_rw(kvk_path, kv_bytes, &mk) != 0) { printf("FATAL: cannot create K file\n"); return 1; }
        K = (float *)mk.p;
        if (map_create_rw(kvv_path, kv_bytes, &mv) != 0) { printf("FATAL: cannot create V file\n"); return 1; }
        V = (float *)mv.p;
    } else {
        K = (float *)aligned_alloc64(kv_bytes);
        V = (float *)aligned_alloc64(kv_bytes);
        if (!K || !V) { printf("FATAL: OOM allocating K/V (%.1f GB each)\n", kv_bytes / 1e9); return 1; }
    }
    double t0 = now_ms();
    gen_dataset(K, Q, N, needle);
    if (kv_mmap) {
        /* V = 0 like test_xpv4_1m.py; the SetEndOfFile-extended V file already
           reads as zeros, so skip the 4 GB write (keeps V pages clean/evictable). */
        FlushViewOfFile(mk.p, 0);
    } else {
        memset(V, 0, kv_bytes);
    }
    double t_gen = now_ms() - t0;
    printf("[1] dataset generated in %.1f s   RSS=%.0f MiB\n", t_gen / 1e3, ws_kb() / 1024.0);

    /* Phase 2: build index in RAM (engine verbatim) */
    VanillaKV vk; vk.T = N; vk.K = K; vk.V = V;
    t0 = now_ms();
    XPv4 xp = build_xpv4(&vk, 0);
    double t_build = now_ms() - t0;
    size_t idx_bytes = 0;
    { size_t sz[13], cur = 64; plane_sizes((size_t)xp.T, (size_t)xp.M2, (size_t)xp.P, sz);
      for (int i = 0; i < 13; i++) cur = align64(cur + sz[i]); idx_bytes = cur; }
    printf("[2] index built in %.1f s   index=%.2f GB (%.1f B/key)   RSS=%.0f MiB\n",
           t_build / 1e3, idx_bytes / 1e9, (double)idx_bytes / N, ws_kb() / 1024.0);

    /* Phase 3: RAM-index query reference */
    float out_ram[D], out_mm[D];
    float mx_ram = 0, mx_mm = 0;
    int arg_ram = 0, arg_mm = 0, ck_ram = 0, ck_mm = 0;
    Band b_ram;
    query_band(&xp, Q, delta_cut, reps, out_ram, &mx_ram, &arg_ram, &ck_ram, &b_ram);
    printf("[3] RAM index query : argmax=%d max=%.6f chunks=%d/%d | band %.3f/%.3f/%.6f ms | RSS=%.0f MiB\n",
           arg_ram, mx_ram, ck_ram, xp.M2, b_ram.min, b_ram.med, b_ram.max, ws_kb() / 1024.0);

    /* Phase 4: serialize index to file */
    t0 = now_ms();
    if (serialize_index(&xp, idx_path) != 0) { printf("FATAL: serialize failed\n"); return 1; }
    double t_ser = now_ms() - t0;
    printf("[4] index serialized : %.2f GB in %.1f s -> %s\n", idx_bytes / 1e9, t_ser / 1e3, idx_path);

    /* Phase 5: free RAM index */
    free_xpv4(&xp);
    printf("[5] RAM index freed  : RSS=%.0f MiB\n", ws_kb() / 1024.0);

    /* Phase 6: mmap the index file, view over the mapping */
    XPv4 view;
    MapFile mi = {INVALID_HANDLE_VALUE, NULL, NULL, 0};
    if (open_index_view(idx_path, &mi, &view) != 0) { printf("FATAL: mmap open failed\n"); return 1; }
    printf("[6] index mmap'd     : %zu MiB mapped, 0 MiB resident yet | RSS=%.0f MiB\n",
           mi.sz >> 20, ws_kb() / 1024.0);

    /* Phase 7: mmap-index query — must equal the RAM result exactly */
    Band b_mm;
    query_band(&view, Q, delta_cut, reps, out_mm, &mx_mm, &arg_mm, &ck_mm, &b_mm);
    double max_dout = 0;
    for (int d = 0; d < D; d++) { double e = fabs((double)out_mm[d] - (double)out_ram[d]); if (e > max_dout) max_dout = e; }
    int identical = (arg_mm == arg_ram) && (mx_mm == mx_ram) && (ck_mm == ck_ram) && (max_dout == 0.0);
    printf("[7] mmap index query : argmax=%d max=%.6f chunks=%d/%d | band %.3f/%.3f/%.6f ms | RSS=%.0f MiB\n",
           arg_mm, mx_mm, ck_mm, view.M2, b_mm.min, b_mm.med, b_mm.max, ws_kb() / 1024.0);
    printf("    RAM vs mmap identical: %s (argmax %s, max %s, chunks %s, max|dOut|=%.1e)\n",
           identical ? "YES" : "NO",
           arg_mm == arg_ram ? "=" : "!=", mx_mm == mx_ram ? "=" : "!=",
           ck_mm == ck_ram ? "=" : "!=", max_dout);

    /* Phase 8: fp64 oracle over the original FP32 keys */
    t0 = now_ms();
    int arg_or = fp64_argmax(K, N, Q);
    double t_or = now_ms() - t0;
    printf("[8] fp64 oracle argmax=%d (in %.1f s) | match mmap: %s | RSS=%.0f MiB\n",
           arg_or, t_or / 1e3, arg_or == arg_mm ? "EXACT" : "MISMATCH", ws_kb() / 1024.0);

    /* Summary */
    printf("\n=== SUMMARY (N=%d) ===\n", N);
    printf("  index file size        : %.2f GB (%.1f B/key)\n", idx_bytes / 1e9, (double)idx_bytes / N);
    printf("  RAM-index query band   : %.3f / %.3f / %.6f ms (min/med/max)\n", b_ram.min, b_ram.med, b_ram.max);
    printf("  mmap-index query band  : %.3f / %.3f / %.6f ms (min/med/max)\n", b_mm.min, b_mm.med, b_mm.max);
    printf("  mmap overhead vs RAM   : med %.3f ms (%.2fx)\n", b_mm.med - b_ram.med, b_mm.med / b_ram.med);
    printf("  argmax exact vs fp64   : %s (mmap=%d oracle=%d)\n", arg_or == arg_mm ? "YES" : "NO", arg_mm, arg_or);
    printf("  RAM vs mmap identical  : %s\n", identical ? "YES" : "NO");
    printf("  peak working set       : %.0f MiB\n", peak_ws_kb() / 1024.0);
    printf("  final working set      : %.0f MiB (mmap resident pages stay cached)\n", ws_kb() / 1024.0);

    /* Cleanup */
    map_close(&mi);
    if (kv_mmap) { map_close(&mk); map_close(&mv); }
    else { aligned_free64(K); aligned_free64(V); }
    if (!keep) { remove(idx_path); if (kv_mmap) { remove(kvk_path); remove(kvv_path); } }
    return identical && (arg_or == arg_mm) ? 0 : 2;
}
