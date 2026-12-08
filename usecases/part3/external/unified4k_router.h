// unified4k_router.h - library entry point for the Unified-4K adaptive tile
// router (issue #12). Implementation: unified4k_selfspec.c (external reference
// source; the CLI builds it with -DUNIFIED4K_LIB so its main() is dropped).
// Build flags required: -mavx2 -mbmi2 -mfma (optionally -fopenmp).
#ifndef UNIFIED4K_ROUTER_H
#define UNIFIED4K_ROUTER_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    size_t raw_bytes;                     // n_weights * 2
    size_t comp_bytes;                    // sum of per-tile payload bytes
    size_t tiles_top7, tiles_v7, tiles_v6; // tiles routed per mode
    int memcmp_ok;                        // 1 if decode is bit-exact
    double enc_sec;                       // encode wall time
    double dec_sec;                       // best of 5 decode passes
} Unified4kResult;

// Route a BF16 weight buffer through the Unified-4K adaptive tile router:
// per 4096-weight tile, pick Top7-3bit / v7-4bit / v6-tANS by cost, encode,
// decode, and verify bit-exactness. n_weights must be a multiple of 4096.
// Returns 0 on success, -1 on invalid input or allocation failure.
int unified4k_route(const uint16_t *W, size_t n_weights, Unified4kResult *out);

#endif
