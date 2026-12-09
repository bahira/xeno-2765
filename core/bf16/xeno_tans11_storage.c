#define XENO_BUILDING_DLL 1
#include "xeno_bf16_v3.h"
#include "xeno_container.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * XENO-CPU v6 Storage Tier: Zero-Aware 11-Bit Zero-Gap 5-Lane GPR-Only tANS
 *
 * Math (XENOTRUEPAPER.md §4.1 + real-kv-validation/RESULTS.md):
 *   - BF16 plane split: exp[i] = (w >> 7) & 0xFF, sm[i] = ((w >> 8) & 0x80) | (w & 0x7F)
 *   - TLOG = 11, L = 2048 states in [2048, 4095], spread = 1283 (gcd(1283, 2048) = 1)
 *   - Zero-aware frequency table: absent symbols get norm[s] = 0 (+1.14 pt on Qwen BF16)
 *   - Single 64-bit load bound: bpos + sum_{w=0..4} nb_w <= 7 + 5*11 = 62 < 64
 *   - 100% GPR integer instructions (0 FPU/SIMD registers), bit-exact memcmp == 0
 *
 * Wire format ("XNS1"):
 *   [0..3]   magic "XNS1"
 *   [4..11]  uint64_t n_elems (LE)
 *   [12..15] uint32_t crc32 of raw BF16 bytes (LE)
 *   [16]     uint8_t  exp_mode:
 *              0x00 = raw exp plane (n_elems bytes) + raw sm plane (n_elems bytes)
 *              0xFF = constant exp (1 byte) + raw sm plane (n_elems bytes)
 *              0x01 = zero-aware tANS-11 5-lane stream + raw sm plane (n_elems bytes)
 *   For exp_mode == 0x01:
 *     [17]           uint8_t  n_syms_m1 (number of present symbols - 1, in 1..255)
 *     [...]          n_syms * 3 bytes: [sym:1][freq_lo:1][freq_hi:1]
 *     [...]          uint16_t init_state[5] (each in 0..2047)
 *     [...]          uint8_t  init_bpos (0..7)
 *     [...]          uint32_t exp_stream_len (excluding 8B safety trailer)
 *     [...]          exp_stream[exp_stream_len] + 8 zero guard bytes
 *     [...]          sm_plane[n_elems]
 * ========================================================================= */

#define XNS_TLOG    11u
#define XNS_L       2048u
#define XNS_MASK    2047u
#define XNS_SPREAD  1283u

static inline int xns_bitlen32(uint32_t v) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanReverse(&idx, v);
    return (int)idx + 1;
#else
    return 32 - __builtin_clz(v);
#endif
}

static inline uint64_t xns_load_be64(const uint8_t *p) {
    return ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48) |
           ((uint64_t)p[2] << 40) | ((uint64_t)p[3] << 32) |
           ((uint64_t)p[4] << 24) | ((uint64_t)p[5] << 16) |
           ((uint64_t)p[6] << 8)  | ((uint64_t)p[7]);
}

static inline void xns_put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint32_t xns_get_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void xns_put_u64_le(uint8_t *p, uint64_t v) {
    xns_put_u32_le(p, (uint32_t)(v & 0xFFFFFFFFu));
    xns_put_u32_le(p + 4, (uint32_t)(v >> 32));
}

static inline uint64_t xns_get_u64_le(const uint8_t *p) {
    return (uint64_t)xns_get_u32_le(p) | ((uint64_t)xns_get_u32_le(p + 4) << 32);
}

static void xns_norm_freqs_zero_aware(const uint64_t counts[256], uint16_t norm[256]) {
    uint64_t tot = 0;
    for (int s = 0; s < 256; s++) tot += counts[s];
    memset(norm, 0, 256 * sizeof(uint16_t));
    if (tot == 0) {
        norm[0] = (uint16_t)XNS_L;
        return;
    }

    int rem = (int)XNS_L;
    for (int s = 0; s < 256; s++) {
        if (counts[s] == 0) {
            norm[s] = 0;
        } else {
            uint32_t f = (uint32_t)((counts[s] * (uint64_t)XNS_L) / tot);
            if (f == 0) f = 1u;
            norm[s] = (uint16_t)f;
            rem -= (int)f;
        }
    }
    while (rem > 0) {
        int best = -1;
        for (int s = 0; s < 256; s++) {
            if (counts[s] > 0) {
                if (best < 0 || counts[s] * (uint64_t)norm[best] > counts[best] * (uint64_t)norm[s]) {
                    best = s;
                }
            }
        }
        norm[best]++;
        rem--;
    }
    while (rem < 0) {
        int best = -1;
        for (int s = 0; s < 256; s++) {
            if (norm[s] > 1u && (best < 0 || norm[s] > norm[best])) {
                best = s;
            }
        }
        norm[best]--;
        rem++;
    }
}

XENO_V3_EXPORT size_t xeno_v3_storage_bound(size_t n_elems) {
    return 1024u + n_elems * 2u + 64u;
}

XENO_V3_EXPORT size_t xeno_v3_pack_bf16_storage(
    const uint16_t *w, size_t n_elems, uint8_t *dst, size_t dst_cap
) {
    if (!dst || dst_cap < 17u) return 0;
    const uint32_t crc = xeno_crc32_compute((const uint8_t *)w, n_elems * sizeof(uint16_t));

    dst[0] = 'X'; dst[1] = 'N'; dst[2] = 'S'; dst[3] = '1';
    xns_put_u64_le(dst + 4, (uint64_t)n_elems);
    xns_put_u32_le(dst + 12, crc);

    if (n_elems == 0) {
        dst[16] = 0x00u;
        return 17u;
    }
    if (dst_cap < 17u + n_elems * 2u) return 0;

    uint8_t *exp_buf = (uint8_t *)malloc(n_elems + 5u);
    uint8_t *sm_buf  = (uint8_t *)malloc(n_elems);
    if (!exp_buf || !sm_buf) {
        free(exp_buf); free(sm_buf);
        return 0;
    }

    uint64_t counts[256];
    memset(counts, 0, sizeof(counts));
    for (size_t i = 0; i < n_elems; i++) {
        uint16_t v = w[i];
        uint8_t e  = (uint8_t)((v >> 7) & 0xFFu);
        uint8_t sm = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
        exp_buf[i] = e;
        sm_buf[i]  = sm;
        counts[e]++;
    }

    int n_syms = 0;
    uint8_t sole_sym = 0;
    for (int s = 0; s < 256; s++) {
        if (counts[s] > 0) {
            sole_sym = (uint8_t)s;
            n_syms++;
        }
    }

    /* Fast path 1: constant exponent */
    if (n_syms == 1) {
        size_t need = 18u + n_elems;
        if (dst_cap < need) { free(exp_buf); free(sm_buf); return 0; }
        dst[16] = 0xFFu;
        dst[17] = sole_sym;
        memcpy(dst + 18, sm_buf, n_elems);
        free(exp_buf); free(sm_buf);
        return need;
    }

    /* Build zero-aware 11-bit tANS tables */
    uint16_t norm[256];
    xns_norm_freqs_zero_aware(counts, norm);

    uint8_t ts[XNS_L];
    uint32_t pos = 0;
    for (int s = 0; s < 256; s++) {
        for (uint16_t k = 0; k < norm[s]; k++) {
            ts[pos] = (uint8_t)s;
            pos = (pos + XNS_SPREAD) & XNS_MASK;
        }
    }

    uint32_t ss[256], nsub[256], tot = 0;
    for (int s = 0; s < 256; s++) {
        ss[s]   = tot;
        tot    += norm[s];
        nsub[s] = norm[s];
    }

    uint16_t et[XNS_L];
    for (uint32_t i = 0; i < XNS_L; i++) {
        uint8_t s = ts[i];
        et[ss[s] + (nsub[s]++ - norm[s])] = (uint16_t)(XNS_L + i);
    }

    int32_t dNb[256], dFS[256];
    memset(dNb, 0, sizeof(dNb));
    memset(dFS, 0, sizeof(dFS));
    for (int s = 0; s < 256; s++) {
        uint32_t f = norm[s];
        if (f == 0) continue;
        int m  = (int)XNS_TLOG - (xns_bitlen32(f) - 1);
        dNb[s] = (m << 16) - (int32_t)(f << m);
        dFS[s] = (int32_t)ss[s] - (int32_t)f;
    }

    /* Pad exponent buffer to multiple of 5 for 5-lane lockstep */
    size_t n_pad = ((n_elems + 4u) / 5u) * 5u;
    for (size_t i = n_elems; i < n_pad; i++) exp_buf[i] = exp_buf[n_elems - 1u];
    size_t steps = n_pad / 5u;

    /* Worst-case tANS byte expansion is 11/8 = 1.375x -> allocate 2*n_pad + 64 */
    size_t rev_cap = n_pad * 2u + 64u;
    uint8_t *rev = (uint8_t *)malloc(rev_cap);
    if (!rev) { free(exp_buf); free(sm_buf); return 0; }

    uint32_t st[5] = { XNS_L, XNS_L, XNS_L, XNS_L, XNS_L };
    uint64_t bb = 0;
    int bc = 0;
    size_t rp = 0;

    /* Backward 5-lane LSB-first accumulation: lane 4 down to 0 so forward reads lane 0..4 */
    for (size_t s_rev = steps; s_rev > 0; s_rev--) {
        size_t base = (s_rev - 1u) * 5u;
        for (int l = 4; l >= 0; l--) {
            uint8_t sym = exp_buf[base + (size_t)l];
            uint32_t cur = st[l];
            uint32_t nb  = (uint32_t)((int32_t)cur + dNb[sym]) >> 16;
            uint32_t low = cur & ((1u << nb) - 1u);
            bb |= ((uint64_t)low << bc);
            bc += (int)nb;
            while (bc >= 8) {
                rev[rp++] = (uint8_t)(bb & 0xFFu);
                bb >>= 8;
                bc -= 8;
            }
            st[l] = et[dFS[sym] + (int32_t)(cur >> nb)];
        }
    }

    uint8_t init_bpos = 0;
    size_t stream_len = rp + (bc > 0 ? 1u : 0u);
    size_t hdr_len = 17u + 1u + (size_t)n_syms * 3u + 10u + 1u + 4u;
    size_t total_tans = hdr_len + stream_len + 8u + n_elems;
    size_t total_raw  = 17u + n_elems * 2u;

    if (total_tans >= total_raw || total_tans > dst_cap) {
        /* Raw plane fallback (guarantees zero expansion on random data) */
        dst[16] = 0x00u;
        memcpy(dst + 17u, exp_buf, n_elems);
        memcpy(dst + 17u + n_elems, sm_buf, n_elems);
        free(rev); free(exp_buf); free(sm_buf);
        return total_raw;
    }

    size_t p = 16u;
    dst[p++] = 0x01u;
    dst[p++] = (uint8_t)(n_syms - 1);
    for (int s = 0; s < 256; s++) {
        if (norm[s] > 0) {
            dst[p++] = (uint8_t)s;
            dst[p++] = (uint8_t)(norm[s] & 0xFFu);
            dst[p++] = (uint8_t)(norm[s] >> 8);
        }
    }
    for (int l = 0; l < 5; l++) {
        uint16_t s0 = (uint16_t)(st[l] - XNS_L);
        dst[p++] = (uint8_t)(s0 & 0xFFu);
        dst[p++] = (uint8_t)(s0 >> 8);
    }
    if (bc > 0) {
        init_bpos = (uint8_t)(8 - bc);
    }
    dst[p++] = init_bpos;
    xns_put_u32_le(dst + p, (uint32_t)stream_len);
    p += 4u;

    if (bc > 0) {
        dst[p++] = (uint8_t)(bb & 0xFFu);
    }
    for (size_t k = rp; k > 0; k--) {
        dst[p++] = rev[k - 1u];
    }
    /* 8-byte zero guard so single 64-bit loads never over-read */
    memset(dst + p, 0, 8u);
    p += 8u;

    memcpy(dst + p, sm_buf, n_elems);
    p += n_elems;

    free(rev); free(exp_buf); free(sm_buf);
    return p;
}

XENO_V3_EXPORT int xeno_v3_unpack_bf16_storage(
    const uint8_t *src, size_t src_len, uint16_t *out, size_t n_elems
) {
    if (!src || src_len < 17u) return -1;
    if (src[0] != 'X' || src[1] != 'N' || src[2] != 'S' || src[3] != '1') return -2;

    uint64_t stored_n = xns_get_u64_le(src + 4);
    uint32_t stored_crc = xns_get_u32_le(src + 12);
    if (stored_n != (uint64_t)n_elems) return -3;
    if (n_elems == 0) return 0;

    uint8_t exp_mode = src[16];
    if (exp_mode == 0x00u) {
        if (src_len < 17u + n_elems * 2u) return -4;
        const uint8_t *exp_p = src + 17u;
        const uint8_t *sm_p  = src + 17u + n_elems;
        for (size_t i = 0; i < n_elems; i++) {
            uint16_t sm = sm_p[i];
            out[i] = (uint16_t)(((sm & 0x80u) << 8) | ((uint16_t)exp_p[i] << 7) | (sm & 0x7Fu));
        }
    } else if (exp_mode == 0xFFu) {
        if (src_len < 18u + n_elems) return -4;
        uint16_t e_sh = (uint16_t)((uint16_t)src[17] << 7);
        const uint8_t *sm_p = src + 18u;
        for (size_t i = 0; i < n_elems; i++) {
            uint16_t sm = sm_p[i];
            out[i] = (uint16_t)(((sm & 0x80u) << 8) | e_sh | (sm & 0x7Fu));
        }
    } else if (exp_mode == 0x01u) {
        size_t p = 17u;
        if (p >= src_len) return -4;
        int n_syms = (int)src[p++] + 1;
        if (p + (size_t)n_syms * 3u + 15u > src_len) return -4;

        uint16_t norm[256];
        memset(norm, 0, sizeof(norm));
        uint32_t sum_f = 0;
        for (int k = 0; k < n_syms; k++) {
            uint8_t s = src[p++];
            uint16_t f = (uint16_t)src[p] | ((uint16_t)src[p + 1] << 8);
            p += 2u;
            norm[s] = f;
            sum_f += f;
        }
        if (sum_f != XNS_L) return -5;

        uint32_t st[5];
        for (int l = 0; l < 5; l++) {
            st[l] = (uint32_t)src[p] | ((uint32_t)src[p + 1] << 8);
            p += 2u;
            if (st[l] >= XNS_L) return -5;
        }
        uint32_t bit_off = src[p++];
        if (bit_off > 7u) return -5;
        uint32_t stream_len = xns_get_u32_le(src + p);
        p += 4u;
        if (p + (size_t)stream_len + 8u + n_elems > src_len) return -4;

        const uint8_t *stream = src + p;
        const uint8_t *sm_p   = stream + stream_len + 8u;

        /* Build 8 KiB L1-resident decode table dt[2048] */
        uint8_t ts[XNS_L];
        uint32_t pos = 0;
        for (int s = 0; s < 256; s++) {
            for (uint16_t k = 0; k < norm[s]; k++) {
                ts[pos] = (uint8_t)s;
                pos = (pos + XNS_SPREAD) & XNS_MASK;
            }
        }
        uint32_t nsub[256];
        for (int s = 0; s < 256; s++) nsub[s] = norm[s];

        uint32_t dt[XNS_L];
        for (uint32_t i = 0; i < XNS_L; i++) {
            uint8_t s = ts[i];
            uint32_t sub = nsub[s]++;
            uint32_t nb  = XNS_TLOG - (uint32_t)(xns_bitlen32(sub) - 1);
            uint32_t base = (sub << nb) - XNS_L;
            dt[i] = (base << 16) | (nb << 8) | (uint32_t)s;
        }

        /* 100% GPR 5-lane single-64-bit-load decode loop: bpos + sum(nb) <= 62 < 64 */
        size_t byte_pos = 0;
        size_t full_steps = n_elems / 5u;
        uint32_t s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3], s4 = st[4];

        for (size_t step = 0; step < full_steps; step++) {
            byte_pos += (size_t)(bit_off >> 3);
            bit_off  &= 7u;
            uint64_t win = xns_load_be64(stream + byte_pos);
            size_t base = step * 5u;

            #define XNS_DEC_LANE(ST, IDX) do { \
                uint32_t _e   = dt[(ST)]; \
                uint32_t _nb  = (_e >> 8) & 0xFFu; \
                uint32_t _sym = _e & 0xFFu; \
                uint32_t _b   = _nb ? (uint32_t)((win << bit_off) >> (64u - _nb)) : 0u; \
                bit_off += _nb; \
                (ST) = (_e >> 16) + _b; \
                uint16_t _sm = sm_p[(IDX)]; \
                out[(IDX)] = (uint16_t)(((_sm & 0x80u) << 8) | (_sym << 7) | (_sm & 0x7Fu)); \
            } while (0)

            XNS_DEC_LANE(s0, base + 0u);
            XNS_DEC_LANE(s1, base + 1u);
            XNS_DEC_LANE(s2, base + 2u);
            XNS_DEC_LANE(s3, base + 3u);
            XNS_DEC_LANE(s4, base + 4u);
            #undef XNS_DEC_LANE
        }

        size_t rem = n_elems - full_steps * 5u;
        if (rem > 0) {
            byte_pos += (size_t)(bit_off >> 3);
            bit_off  &= 7u;
            uint64_t win = xns_load_be64(stream + byte_pos);
            uint32_t st_rem[5] = { s0, s1, s2, s3, s4 };
            size_t base = full_steps * 5u;
            for (size_t l = 0; l < rem; l++) {
                uint32_t e   = dt[st_rem[l]];
                uint32_t nb  = (e >> 8) & 0xFFu;
                uint32_t sym = e & 0xFFu;
                uint32_t b   = nb ? (uint32_t)((win << bit_off) >> (64u - nb)) : 0u;
                bit_off += nb;
                st_rem[l] = (e >> 16) + b;
                uint16_t sm = sm_p[base + l];
                out[base + l] = (uint16_t)(((sm & 0x80u) << 8) | (sym << 7) | (sm & 0x7Fu));
            }
        }
    } else {
        return -6;
    }

    uint32_t actual_crc = xeno_crc32_compute((const uint8_t *)out, n_elems * sizeof(uint16_t));
    return (actual_crc == stored_crc) ? 0 : -7;
}
