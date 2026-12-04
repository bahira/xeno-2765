#include "xenofs.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31);
}
static uint16_t to_bf16(float f) { uint32_t u = f2u(f); return (uint16_t)((u + 0x7FFFU + ((u>>16)&1U)) >> 16); }

int main(void) {
    // Realistic 32 MiB (16,777,216 BF16 weights) Multi-Layer Transformer Checkpoint Simulation:
    // 10% RMSNorm (outliers >12), 40% QKV Dense, 20% down_proj (heavy Student-t outliers),
    // 15% sparse ReLU/SwiGLU (55% zeros), 15% AdamW moments (wide positive exponents)!
    const size_t N = 16ULL * 1024 * 1024;
    uint16_t* ckpt = malloc(N * 2);
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < N; i++) {
        rng = splitmix64(rng);
        size_t tile = i / XFS_TILE_ELEMS;
        int reg = (int)(tile % 20);
        float v;
        if (reg < 2) { // RMSNorm
            v = ((rng % 100) == 0) ? (12.0f + (float)(rng & 7)) : (1.0f + ((float)(rng & 0xFF) - 128.0f)*0.001f);
        } else if (reg < 10) { // QKV Dense N(0, 0.02)
            float sum = (float)((rng&0xFF)+((rng>>8)&0xFF)+((rng>>16)&0xFF)+((rng>>24)&0xFF)) - 510.0f;
            v = sum * (0.02f / 147.8f);
        } else if (reg < 14) { // down_proj heavy-tailed outliers
            float sum = (float)((rng&0xFF)+((rng>>8)&0xFF)+((rng>>16)&0xFF)+((rng>>24)&0xFF)) - 510.0f;
            v = ((rng % 20) == 0) ? (sum * 0.05f) : (sum * (0.015f / 147.8f));
        } else if (reg < 17) { // ReLU 55% zeros
            v = ((rng % 100) < 55) ? 0.0f : ((float)((rng & 0xFF) + 1) * 0.0005f);
        } else { // AdamW v >= 0 wide positive range
            int exp_shift = (int)(rng % 10);
            v = ldexpf(1.0f + (float)(rng & 0x7F)/128.0f, -20 + exp_shift * 2);
        }
        ckpt[i] = to_bf16(v);
    }

    const char* path = "llm_mixed_32mb.xfs";
    XenoUnifiedStats st;
    xenofs_pack_unified4k_bf16(path, ckpt, N, &st);

    printf("[Unified-4K Mixed-Pathology Transformer Checkpoint (32.0 MiB BF16 -> %.2f MiB, %.2f%%)]\n",
           st.total_cmp_bytes/(1024.0*1024.0), 100.0*st.total_cmp_bytes/st.total_raw_bytes);
    printf("  Routing: Top7-3Bit=%llu tiles | v7-4Bit=%llu tiles | v6-tANS=%llu tiles\n",
           (unsigned long long)st.counts_by_mode[0], (unsigned long long)st.counts_by_mode[1], (unsigned long long)st.counts_by_mode[2]);

    // Open via Zero-Copy Lazy Virtual Map capped at ONLY 16 resident tiles (256 KiB RAM for 64 MiB FP32 view!)
    int uffd = 0;
    XenoVirtualMap* vm = xenofs_open_virtual_f32(path, 16, &uffd);
    const volatile float* vptr = (const volatile float*)xenofs_get_ptr(vm);

    int err = 0;
    for (int q = 0; q < 1000; q++) {
        size_t idx = splitmix64(q + 77) % N;
        float got = vptr[idx];
        float exp = u2f((uint32_t)ckpt[idx] << 16);
        if (memcmp(&got, &exp, 4) != 0) err++;
    }
    uint64_t faults = xenofs_get_fault_count(vm);
    xenofs_close_virtual(vm);

    printf("[libxenofs.so Lazy Virtual 64 MiB View (256 KiB Cap, uffd=%d)] 1000 Derefs -> Faults=%llu | Errors=%d\n",
           uffd, (unsigned long long)faults, err);
    free(ckpt);
    return err ? 1 : 0;
}
