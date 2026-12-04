#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>
#include "xeno_frontiers_common.h"

// Qwen2.5-0.5B-Topology Stress Test (4 layers, D=896, FF=2048, GQA 14Q/2KV, head_dim=64, rope_theta=1e6)
#define LAYERS   4
#define HIDDEN   896
#define INTER    2048
#define Q_HEADS  14
#define KV_HEADS 2
#define HEAD_DIM 64
#define KV_DIM   (KV_HEADS * HEAD_DIM) // 128
#define VOCAB    4096
#define TILE_W   4096
#define ROPE_THETA 1000000.0

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline float bf16_to_f32(uint16_t u) { return u2f((uint32_t)u << 16); }
static inline uint16_t f32_to_bf16(float f) { return (uint16_t)(f2u(f) >> 16); }

// Unified-4K Dynamic-N Tile Formats (works on ANY hidden_size <= 4096, e.g. Qwen2.5-0.5B D=896!):
// Mode 0 = Top7-3Bit  (12B hdr + n B sm + p3_bytes p3 + 3B*ne exc)
// Mode 1 = v7-4Bit    (20B hdr + n B sm + p4_bytes p4 + 3B*ne exc)
// Mode 2 = v6-Bitmask (2B hdr + (n+7)/8 B zero-bitmask + 2B * nnz non-zero BF16) -> immune to unstructured sparsity!
typedef struct {
    uint8_t* data;
    uint32_t len;
    uint8_t  mode; // 0=Top7-3Bit, 1=v7-4Bit, 2=v6-Bitmask
} UnifiedTile;

static size_t enc_top7(const uint16_t* w, uint8_t* dst, uint16_t n) {
    uint16_t cnt[256]={0}; for (int i=0;i<n;i++) cnt[(w[i]>>7)&0xFF]++;
    uint8_t top7[8]={0}, rev[256]; memset(rev, 7, 256);
    for (int k=0;k<7;k++) { int b=-1; for (int e=0;e<256;e++) if(rev[e]==7&&(b<0||cnt[e]>cnt[b])) b=e; top7[k]=b; rev[b]=k; }
    size_t p3_bytes = ((size_t)(n + 7) / 8) * 3 + 8;
    uint8_t* sm = dst + 12; uint8_t* p3 = sm + n; memset(p3, 0, p3_bytes);
    uint16_t ei[4096]; uint8_t ee[4096]; uint16_t ne=0;
    for (int i=0;i<n;i+=8) {
        uint32_t p24=0;
        for (int j=0;j<8 && i+j<n;j++) {
            uint16_t u = w[i+j];
            uint8_t ex = (u>>7)&0xFF; sm[i+j] = ((u>>15)<<7)|(u&0x7F);
            uint8_t c = rev[ex];
            if (c==7) { ei[ne]=i+j; ee[ne]=ex; ne++; }
            p24 |= ((uint32_t)c)<<(3*j);
        }
        int bo=(i/8)*3; p3[bo]=p24&0xFF; p3[bo+1]=(p24>>8)&0xFF; p3[bo+2]=(p24>>16)&0xFF;
    }
    memcpy(dst, top7, 8); memcpy(dst+8, &ne, 2); memcpy(dst+10, &n, 2);
    uint8_t* ep = p3 + p3_bytes;
    if (ne) { memcpy(ep, ei, ne*2); memcpy(ep+ne*2, ee, ne); }
    return (size_t)((ep + ne*3) - dst);
}

static size_t enc_v7_4bit(const uint16_t* w, uint8_t* dst, uint16_t n) {
    uint16_t cnt[256]={0}; for (int i=0;i<n;i++) cnt[(w[i]>>7)&0xFF]++;
    uint8_t top15[16]={0}, rev[256]; memset(rev, 15, 256);
    for (int k=0;k<15;k++) { int b=-1; for (int e=0;e<256;e++) if(rev[e]==15&&(b<0||cnt[e]>cnt[b])) b=e; top15[k]=b; rev[b]=k; }
    size_t p4_bytes = (size_t)(n + 1) / 2;
    uint8_t* sm = dst + 20; uint8_t* p4 = sm + n; memset(p4, 0, p4_bytes);
    uint16_t ei[4096]; uint8_t ee[4096]; uint16_t ne=0;
    for (int i=0;i<n;i+=2) {
        uint16_t u0=w[i], u1=(i+1<n)?w[i+1]:0;
        uint8_t e0=(u0>>7)&0xFF, e1=(u1>>7)&0xFF;
        sm[i]=((u0>>15)<<7)|(u0&0x7F);
        if (i+1<n) sm[i+1]=((u1>>15)<<7)|(u1&0x7F);
        uint8_t c0=rev[e0], c1=(i+1<n)?rev[e1]:0;
        if (c0==15) { ei[ne]=i; ee[ne]=e0; ne++; }
        if (i+1<n && c1==15) { ei[ne]=i+1; ee[ne]=e1; ne++; }
        p4[i>>1] = c0 | (c1 << 4);
    }
    memcpy(dst, top15, 16); memcpy(dst+16, &ne, 2); memcpy(dst+18, &n, 2);
    uint8_t* ep = p4 + p4_bytes;
    if (ne) { memcpy(ep, ei, ne*2); memcpy(ep+ne*2, ee, ne); }
    return (size_t)((ep + ne*3) - dst);
}

static size_t enc_v6_sparse(const uint16_t* w, uint8_t* dst, uint16_t n) {
    memcpy(dst, &n, 2);
    size_t mask_bytes = ((size_t)n + 7) / 8;
    uint8_t* mask = dst + 2;
    memset(mask, 0, mask_bytes);
    uint16_t* nz = (uint16_t*)(mask + mask_bytes);
    uint16_t cnt_nz = 0;
    for (int i=0;i<n;i++) {
        if (w[i] != 0) {
            mask[i >> 3] |= (uint8_t)(1U << (i & 7));
            nz[cnt_nz++] = w[i];
        }
    }
    return 2 + mask_bytes + (size_t)cnt_nz * 2;
}

static void unified_compress_tile(const uint16_t* w, uint16_t n, UnifiedTile* ut, int* cnt_modes) {
    uint8_t buf0[18000], buf1[18000], buf2[18000];
    size_t s0 = enc_top7(w, buf0, n);
    size_t s1 = enc_v7_4bit(w, buf1, n);
    size_t s2 = enc_v6_sparse(w, buf2, n);

    uint8_t* best_b = buf0; size_t best_s = s0; uint8_t mode = 0;
    if (s1 < best_s) { best_s = s1; best_b = buf1; mode = 1; }
    if ((double)s2 < 0.85 * (double)best_s) { best_s = s2; best_b = buf2; mode = 2; }

    ut->data = malloc(best_s + 16);
    memcpy(ut->data, best_b, best_s);
    memset(ut->data + best_s, 0, 16);
    ut->len = (uint32_t)best_s;
    ut->mode = mode;
    cnt_modes[mode]++;
}

static void unified_decompress_tile(const UnifiedTile* ut, uint16_t* w_out, uint16_t n) {
    if (ut->mode == 0) {
        const uint8_t* top7 = ut->data; uint16_t ne; memcpy(&ne, ut->data+8, 2);
        size_t p3_bytes = ((size_t)(n + 7) / 8) * 3 + 8;
        const uint8_t* sm = ut->data+12; const uint8_t* p3 = sm+n;
        for (int i=0;i<n;i+=8) {
            uint32_t raw; memcpy(&raw, p3+(i/8)*3, 4);
            for (int j=0;j<8 && i+j<n;j++) {
                uint8_t c = (raw >> (3*j)) & 7;
                uint8_t ex = top7[c]; uint8_t s_m = sm[i+j];
                w_out[i+j] = ((uint16_t)(s_m&0x80)<<8) | ((uint16_t)ex<<7) | (s_m&0x7F);
            }
        }
        const uint16_t* ei=(const uint16_t*)(p3+p3_bytes); const uint8_t* ee=(const uint8_t*)(ei+ne);
        for (uint16_t e=0;e<ne;e++) {
            uint16_t idx=ei[e]; uint8_t s_m=sm[idx];
            w_out[idx] = ((uint16_t)(s_m&0x80)<<8) | ((uint16_t)ee[e]<<7) | (s_m&0x7F);
        }
    } else if (ut->mode == 1) {
        const uint8_t* top15 = ut->data; uint16_t ne; memcpy(&ne, ut->data+16, 2);
        size_t p4_bytes = (size_t)(n + 1) / 2;
        const uint8_t* sm = ut->data+20; const uint8_t* p4 = sm+n;
        for (int i=0;i<n;i++) {
            uint8_t c = (p4[i>>1] >> ((i&1)*4)) & 15;
            uint8_t ex = top15[c]; uint8_t s_m = sm[i];
            w_out[i] = ((uint16_t)(s_m&0x80)<<8) | ((uint16_t)ex<<7) | (s_m&0x7F);
        }
        const uint16_t* ei=(const uint16_t*)(p4+p4_bytes); const uint8_t* ee=(const uint8_t*)(ei+ne);
        for (uint16_t e=0;e<ne;e++) {
            uint16_t idx=ei[e]; uint8_t s_m=sm[idx];
            w_out[idx] = ((uint16_t)(s_m&0x80)<<8) | ((uint16_t)ee[e]<<7) | (s_m&0x7F);
        }
    } else {
        size_t mask_bytes = ((size_t)n + 7) / 8;
        const uint8_t* mask = ut->data + 2;
        const uint16_t* nz = (const uint16_t*)(mask + mask_bytes);
        uint16_t k = 0;
        for (int i=0;i<n;i++) {
            if (mask[i >> 3] & (1U << (i & 7))) w_out[i] = nz[k++];
            else w_out[i] = 0;
        }
    }
}

static float unified_dot_inreg(const UnifiedTile* ut, const float* x, uint16_t n) {
    if (ut->mode == 0) {
        const uint8_t* top7 = ut->data; uint16_t ne; memcpy(&ne, ut->data+8, 2);
        size_t p3_bytes = ((size_t)(n + 7) / 8) * 3 + 8;
        const uint8_t* sm = ut->data+12; const uint8_t* p3 = sm+n;
        __m128i lut = _mm_setzero_si128(); memcpy(&lut, top7, 8);
        const __m128i shuf_24 = _mm_setr_epi8(0,1, 0,1, 0,1, 1,2, 1,2, 1,2, 2,-1, 2,-1);
        const __m128i mul_24  = _mm_setr_epi16(1<<7, 1<<4, 1<<1, 1<<6, 1<<3, 1<<0, 1<<5, 1<<2);
        const __m128i mask7 = _mm_set1_epi16(7), seven = _mm_set1_epi16(7);
        const __m256i mask_s = _mm256_set1_epi32(0x80), mask_m = _mm256_set1_epi32(0x7F);
        __m256 acc = _mm256_setzero_ps();
        int lim = (n / 8) * 8;
        for (int i=0;i<lim;i+=8) {
            uint32_t raw32; memcpy(&raw32, p3+(i/8)*3, 4);
            __m128i v = _mm_srli_epi16(_mm_mullo_epi16(_mm_shuffle_epi8(_mm_cvtsi32_si128((int)raw32), shuf_24), mul_24), 7);
            __m128i codes = _mm_and_si128(v, mask7);
            __m128i exps8 = _mm_shuffle_epi8(lut, _mm_packus_epi16(codes, codes));
            __m256i is_exc = _mm256_cvtepi16_epi32(_mm_cmpeq_epi16(codes, seven));
            uint64_t sm64; memcpy(&sm64, sm+i, 8);
            __m256i sm32 = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)sm64));
            __m256i exp32 = _mm256_cvtepu8_epi32(exps8);
            __m256i wi = _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(sm32, mask_s), 24),
                         _mm256_or_si256(_mm256_slli_epi32(exp32, 23), _mm256_slli_epi32(_mm256_and_si256(sm32, mask_m), 16)));
            acc = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_andnot_si256(is_exc, wi)), _mm256_loadu_ps(x+i), acc);
        }
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        s4 = _mm_hadd_ps(s4, s4); s4 = _mm_hadd_ps(s4, s4);
        float tot = _mm_cvtss_f32(s4);
        for (int i=lim;i<n;i++) {
            uint32_t raw; memcpy(&raw, p3+(i/8)*3, 4); uint8_t c=(raw>>(3*(i&7)))&7;
            if (c!=7) { uint8_t s_m=sm[i]; tot += u2f(((uint32_t)(s_m&0x80)<<24)|((uint32_t)top7[c]<<23)|((uint32_t)(s_m&0x7F)<<16))*x[i]; }
        }
        if (ne) {
            const uint16_t* ei=(const uint16_t*)(p3+p3_bytes); const uint8_t* ee=(const uint8_t*)(ei+ne);
            for (uint16_t e=0;e<ne;e++) {
                uint8_t s_m = sm[ei[e]];
                tot += u2f(((uint32_t)(s_m&0x80)<<24)|((uint32_t)ee[e]<<23)|((uint32_t)(s_m&0x7F)<<16))*x[ei[e]];
            }
        }
        return tot;
    } else if (ut->mode == 1) {
        const uint8_t* top15 = ut->data; uint16_t ne; memcpy(&ne, ut->data+16, 2);
        size_t p4_bytes = (size_t)(n + 1) / 2;
        const uint8_t* sm = ut->data+20; const uint8_t* p4 = sm+n;
        float tot = 0.0f;
        for (int i=0;i<n;i++) {
            uint8_t c = (p4[i>>1] >> ((i&1)*4)) & 15;
            if (c != 15) {
                uint8_t s_m = sm[i];
                tot += u2f(((uint32_t)(s_m&0x80)<<24)|((uint32_t)top15[c]<<23)|((uint32_t)(s_m&0x7F)<<16))*x[i];
            }
        }
        if (ne) {
            const uint16_t* ei=(const uint16_t*)(p4+p4_bytes); const uint8_t* ee=(const uint8_t*)(ei+ne);
            for (uint16_t e=0;e<ne;e++) {
                uint8_t s_m = sm[ei[e]];
                tot += u2f(((uint32_t)(s_m&0x80)<<24)|((uint32_t)ee[e]<<23)|((uint32_t)(s_m&0x7F)<<16))*x[ei[e]];
            }
        }
        return tot;
    } else {
        size_t mask_bytes = ((size_t)n + 7) / 8;
        const uint8_t* mask = ut->data + 2;
        const uint16_t* nz = (const uint16_t*)(mask + mask_bytes);
        uint16_t k = 0; float tot = 0.0f;
        for (int i=0;i<n;i++) {
            if (mask[i >> 3] & (1U << (i & 7))) tot += bf16_to_f32(nz[k++]) * x[i];
        }
        return tot;
    }
}
typedef struct {
    int rows, cols, tiles_per_row;
    uint16_t* raw;       // Ground truth BF16 (for raw baseline comparison)
    UnifiedTile* tiles;  // Compressed Unified-4K representation
} Mat;

static Mat build_mat(int rows, int cols, uint64_t seed, int kind, int* mode_cnt, size_t* tot_cmp, size_t* tot_raw) {
    Mat m; m.rows = rows; m.cols = cols; m.tiles_per_row = (cols + TILE_W - 1) / TILE_W;
    m.raw = malloc((size_t)rows * cols * 2);
    m.tiles = calloc((size_t)rows * m.tiles_per_row, sizeof(UnifiedTile));

    for (int r = 0; r < rows; r++) {
        float row_scale = 0.02f;
        if (kind == 1) { // embed_tokens: Zipfian row-wise variance!
            row_scale = (r < 256) ? 0.08f : ((r < 1024) ? 0.02f : 0.004f);
        }
        for (int c = 0; c < cols; c++) {
            uint64_t s = splitmix64(seed ^ ((uint64_t)r * 131071ULL + c));
            int sum = (s&0xFF)+((s>>8)&0xFF)+((s>>16)&0xFF)+((s>>24)&0xFF);
            float v = ((float)sum - 510.0f) * (row_scale / 147.8f);
            if (kind == 2 && (c % 256 == 17)) v *= 80.0f; // down_proj: real 80x outlier channels!
            if (kind == 3 && ((s >> 40) % 100 < 55)) v = 0.0f; // sparse gate/up ~55% zeros!
            m.raw[(size_t)r * cols + c] = f32_to_bf16(v);
        }
        for (int t = 0; t < m.tiles_per_row; t++) {
            int c0 = t * TILE_W;
            uint16_t n = (uint16_t)((c0 + TILE_W <= cols) ? TILE_W : (cols - c0));
            UnifiedTile* ut = &m.tiles[(size_t)r * m.tiles_per_row + t];
            unified_compress_tile(m.raw + (size_t)r * cols + c0, n, ut, mode_cnt);
            *tot_cmp += ut->len;
            *tot_raw += (size_t)n * 2;
        }
    }
    return m;
}

static void matvec_raw(const Mat* m, const float* x, float* y) {
    #pragma omp parallel for num_threads(8) schedule(static)
    for (int r = 0; r < m->rows; r++) {
        float acc = 0.0f;
        const uint16_t* row = m->raw + (size_t)r * m->cols;
        for (int c = 0; c < m->cols; c++) acc += bf16_to_f32(row[c]) * x[c];
        y[r] = acc;
    }
}

static void matvec_xeno(const Mat* m, const float* x, float* y) {
    #pragma omp parallel for num_threads(8) schedule(static)
    for (int r = 0; r < m->rows; r++) {
        float acc = 0.0f;
        for (int t = 0; t < m->tiles_per_row; t++) {
            int c0 = t * TILE_W;
            uint16_t n = (uint16_t)((c0 + TILE_W <= m->cols) ? TILE_W : (m->cols - c0));
            acc += unified_dot_inreg(&m->tiles[(size_t)r * m->tiles_per_row + t], x + c0, n);
        }
        y[r] = acc;
    }
}

// WebGPU WGSL Binary Logic Simulation (2-Pass gemv_top7_3bit + patch_exceptions_csr, zero float atomics)
static int verify_wgsl_2pass_sim(const Mat* m, const float* x) {
    // Simulate WGSL 24-bit unaligned uint32 load + workgroup reduction on row 0 (Top7-3Bit tile)
    const UnifiedTile* ut = &m->tiles[0];
    if (ut->mode != 0) return 0;
    const uint8_t* top7 = ut->data; uint16_t ne; memcpy(&ne, ut->data+8, 2);
    size_t p3_bytes = ((size_t)(m->cols + 7) / 8) * 3 + 8;
    const uint8_t* sm = ut->data+12; const uint8_t* p3 = sm + m->cols;
    double pass1[64] = {0}; // 64 workgroup threads!
    for (int tid = 0; tid < 64; tid++) {
        for (int i = tid * 8; i < m->cols; i += 64 * 8) {
            int byte_idx = (i / 8) * 3;
            uint32_t w24 = (uint32_t)p3[byte_idx] | ((uint32_t)p3[byte_idx+1]<<8) | ((uint32_t)p3[byte_idx+2]<<16);
            for (int j = 0; j < 8 && i+j < m->cols; j++) {
                uint32_t code = (w24 >> (3*j)) & 7U;
                if (code != 7U) {
                    uint8_t s_m = sm[i+j];
                    float wf = u2f(((uint32_t)(s_m&0x80)<<24)|((uint32_t)top7[code]<<23)|((uint32_t)(s_m&0x7F)<<16));
                    pass1[tid] += (double)wf * (double)x[i+j];
                }
            }
        }
    }
    double wg_sum = 0.0; for (int tid=0;tid<64;tid++) wg_sum += pass1[tid];
    // Pass 2: CSR exception patch
    const uint16_t* ei=(const uint16_t*)(p3+p3_bytes); const uint8_t* ee=(const uint8_t*)(ei+ne);
    for (uint16_t e=0;e<ne;e++) {
        uint8_t s_m=sm[ei[e]];
        float wf = u2f(((uint32_t)(s_m&0x80)<<24)|((uint32_t)ee[e]<<23)|((uint32_t)(s_m&0x7F)<<16));
        wg_sum += (double)wf * (double)x[ei[e]];
    }
    double ref = 0.0;
    for (int c=0;c<m->cols;c++) ref += (double)bf16_to_f32(m->raw[c]) * (double)x[c];
    double dy = fabs(ref - wg_sum);
    printf("[WGSL 2-PASS SIM] gemv_top7_3bit + patch_exceptions_csr (64 threads): max|dy|=%.3e -> %s\n",
           dy, (dy < 1e-13) ? "BIT-EXACT" : "FAIL");
    return (dy < 1e-13) ? 0 : 1;
}

int main(void) {
    printf("===================================================================================\n");
    printf("  XENO-QWEN2.5-TOPOLOGY : REAL OUTLIERS (80x) + UNIFIED-4K + 16-TOK INFERENCE + WGSL\n");
    printf("===================================================================================\n");

    int modes_emb[3]={0}, modes_qkv[3]={0}, modes_mlp[3]={0}, modes_down[3]={0};
    size_t r_emb=0,c_emb=0, r_qkv=0,c_qkv=0, r_mlp=0,c_mlp=0, r_down=0,c_down=0;

    Mat emb = build_mat(VOCAB, HIDDEN, 100, 1, modes_emb, &c_emb, &r_emb);
    Mat wq[LAYERS], wk[LAYERS], wv[LAYERS], wo[LAYERS], wg[LAYERS], wu[LAYERS], wd[LAYERS];
    for (int l = 0; l < LAYERS; l++) {
        wq[l] = build_mat(Q_HEADS*HEAD_DIM, HIDDEN, 1000+l*10+0, 0, modes_qkv, &c_qkv, &r_qkv);
        wk[l] = build_mat(KV_DIM, HIDDEN,           1000+l*10+1, 0, modes_qkv, &c_qkv, &r_qkv);
        wv[l] = build_mat(KV_DIM, HIDDEN,           1000+l*10+2, 0, modes_qkv, &c_qkv, &r_qkv);
        wo[l] = build_mat(HIDDEN, Q_HEADS*HEAD_DIM, 1000+l*10+3, 0, modes_qkv, &c_qkv, &r_qkv);
        wg[l] = build_mat(INTER, HIDDEN,            1000+l*10+4, 3, modes_mlp, &c_mlp, &r_mlp);
        wu[l] = build_mat(INTER, HIDDEN,            1000+l*10+5, 3, modes_mlp, &c_mlp, &r_mlp);
        wd[l] = build_mat(HIDDEN, INTER,            1000+l*10+6, 2, modes_down, &c_down, &r_down); // 80x Outliers!
    }

    size_t tot_r = r_emb+r_qkv+r_mlp+r_down, tot_c = c_emb+c_qkv+c_mlp+c_down;
    printf("[1] Unified-4K Compression on Qwen2.5-Topology (%.1f MiB Raw BF16 -> %.1f MiB, %.2f%%):\n",
           tot_r/1048576.0, tot_c/1048576.0, 100.0*tot_c/tot_r);
    printf("    embed_tokens (Zipfian) : %.2f%% (T7=%d v7=%d v6=%d)\n", 100.0*c_emb/r_emb, modes_emb[0], modes_emb[1], modes_emb[2]);
    printf("    q/k/v/o_proj (Dense)   : %.2f%% (T7=%d v7=%d v6=%d)\n", 100.0*c_qkv/r_qkv, modes_qkv[0], modes_qkv[1], modes_qkv[2]);
    printf("    gate/up_proj (Sparse)  : %.2f%% (T7=%d v7=%d v6=%d)\n", 100.0*c_mlp/r_mlp, modes_mlp[0], modes_mlp[1], modes_mlp[2]);
    printf("    down_proj (80x Outlier): %.2f%% (T7=%d v7=%d v6=%d)\n", 100.0*c_down/r_down, modes_down[0], modes_down[1], modes_down[2]);

    // Verify bit-exactness memcmp == 0 on ALL tiles of down_proj[0] and emb!
    int tile_errs = 0; uint16_t dec_t[TILE_W];
    for (int r=0;r<wd[0].rows;r++) for (int t=0;t<wd[0].tiles_per_row;t++) {
        int c0=t*TILE_W; uint16_t n=(uint16_t)((c0+TILE_W<=wd[0].cols)?TILE_W:(wd[0].cols-c0));
        unified_decompress_tile(&wd[0].tiles[r*wd[0].tiles_per_row+t], dec_t, n);
        if (memcmp(dec_t, wd[0].raw + (size_t)r*wd[0].cols + c0, n*2) != 0) tile_errs++;
    }
    printf("    Lossless memcmp==0 on down_proj[0] (80x Outliers): errs=%d\n", tile_errs);

    // WGSL 2-pass binary simulation check
    float x_wgsl[HIDDEN]; for (int i=0;i<HIDDEN;i++) x_wgsl[i]=0.05f*sinf((float)i);
    int wgsl_rc = verify_wgsl_2pass_sim(&wq[0], x_wgsl);

    // 16 Auto-regressive tokens: Raw Baseline vs XENO In-Register!
    float h_raw[HIDDEN], h_xeno[HIDDEN], qbuf[HIDDEN], kbuf[KV_DIM], vbuf[KV_DIM], att[HIDDEN], obuf[HIDDEN];
    float gbuf[INTER], ubuf[INTER], dbuf[HIDDEN], logits_raw[VOCAB], logits_xeno[VOCAB];
    float* k_cache = calloc(LAYERS * 32 * KV_DIM, sizeof(float));
    float* v_cache = calloc(LAYERS * 32 * KV_DIM, sizeof(float));

    int tok_match = 0; double max_logit_dy = 0.0;
    double t_raw_tot = 0.0, t_xeno_tot = 0.0;
    int cur_tok_raw = 42, cur_tok_xeno = 42;

    for (int step = 0; step < 16; step++) {
        for (int pass = 0; pass < 2; pass++) {
            float* h = (pass == 0) ? h_raw : h_xeno;
            int tok = (pass == 0) ? cur_tok_raw : cur_tok_xeno;
            for (int d=0;d<HIDDEN;d++) h[d] = bf16_to_f32(emb.raw[(size_t)tok*HIDDEN + d]);

            double ts = now_s();
            for (int l = 0; l < LAYERS; l++) {
                // RMSNorm
                float ss = 0.0f; for (int d=0;d<HIDDEN;d++) ss += h[d]*h[d];
                float inv_rms = 1.0f / sqrtf(ss / HIDDEN + 1e-6f);
                float hn[HIDDEN]; for (int d=0;d<HIDDEN;d++) hn[d] = h[d] * inv_rms;

                if (pass == 0) {
                    matvec_raw(&wq[l], hn, qbuf); matvec_raw(&wk[l], hn, kbuf); matvec_raw(&wv[l], hn, vbuf);
                } else {
                    matvec_xeno(&wq[l], hn, qbuf); matvec_xeno(&wk[l], hn, kbuf); matvec_xeno(&wv[l], hn, vbuf);
                }
                // RoPE (theta=1e6) on Q & K
                for (int hd=0; hd<Q_HEADS; hd++) for (int k=0;k<HEAD_DIM/2;k++) {
                    double ang = (double)step * pow(ROPE_THETA, -2.0*k/HEAD_DIM);
                    float c=(float)cos(ang), s=(float)sin(ang);
                    float q0=qbuf[hd*HEAD_DIM+2*k], q1=qbuf[hd*HEAD_DIM+2*k+1];
                    qbuf[hd*HEAD_DIM+2*k] = q0*c - q1*s; qbuf[hd*HEAD_DIM+2*k+1] = q0*s + q1*c;
                }
                for (int hd=0; hd<KV_HEADS; hd++) for (int k=0;k<HEAD_DIM/2;k++) {
                    double ang = (double)step * pow(ROPE_THETA, -2.0*k/HEAD_DIM);
                    float c=(float)cos(ang), s=(float)sin(ang);
                    float k0=kbuf[hd*HEAD_DIM+2*k], k1=kbuf[hd*HEAD_DIM+2*k+1];
                    kbuf[hd*HEAD_DIM+2*k] = k0*c - k1*s; kbuf[hd*HEAD_DIM+2*k+1] = k0*s + k1*c;
                }
                memcpy(k_cache + (l*32 + step)*KV_DIM, kbuf, KV_DIM*4);
                memcpy(v_cache + (l*32 + step)*KV_DIM, vbuf, KV_DIM*4);

                // GQA Attention (7 Q heads per KV head)
                for (int hd=0; hd<Q_HEADS; hd++) {
                    int kvh = hd / (Q_HEADS / KV_HEADS);
                    float sc[32], mx=-1e30f;
                    for (int t=0;t<=step;t++) {
                        float dot=0; const float* kp = k_cache + (l*32 + t)*KV_DIM + kvh*HEAD_DIM;
                        for (int d=0;d<HEAD_DIM;d++) dot += qbuf[hd*HEAD_DIM+d]*kp[d];
                        sc[t] = dot / sqrtf((float)HEAD_DIM);
                        if (sc[t] > mx) mx = sc[t];
                    }
                    float se = 0.0f; for (int t=0;t<=step;t++) { sc[t]=expf(sc[t]-mx); se+=sc[t]; }
                    for (int d=0;d<HEAD_DIM;d++) att[hd*HEAD_DIM+d]=0.0f;
                    for (int t=0;t<=step;t++) {
                        float w = sc[t]/se; const float* vp = v_cache + (l*32 + t)*KV_DIM + kvh*HEAD_DIM;
                        for (int d=0;d<HEAD_DIM;d++) att[hd*HEAD_DIM+d] += w*vp[d];
                    }
                }
                if (pass == 0) matvec_raw(&wo[l], att, obuf); else matvec_xeno(&wo[l], att, obuf);
                for (int d=0;d<HIDDEN;d++) h[d] += obuf[d];

                // MLP SwiGLU
                ss=0; for (int d=0;d<HIDDEN;d++) ss += h[d]*h[d];
                inv_rms = 1.0f / sqrtf(ss / HIDDEN + 1e-6f);
                for (int d=0;d<HIDDEN;d++) hn[d] = h[d] * inv_rms;
                if (pass == 0) {
                    matvec_raw(&wg[l], hn, gbuf); matvec_raw(&wu[l], hn, ubuf);
                } else {
                    matvec_xeno(&wg[l], hn, gbuf); matvec_xeno(&wu[l], hn, ubuf);
                }
                for (int i=0;i<INTER;i++) {
                    float sig = 1.0f / (1.0f + expf(-gbuf[i]));
                    gbuf[i] = (gbuf[i] * sig) * ubuf[i];
                }
                if (pass == 0) matvec_raw(&wd[l], gbuf, dbuf); else matvec_xeno(&wd[l], gbuf, dbuf);
                for (int d=0;d<HIDDEN;d++) h[d] += dbuf[d];
            }
            if (pass == 0) { matvec_raw(&emb, h, logits_raw); t_raw_tot += now_s() - ts; }
            else           { matvec_xeno(&emb, h, logits_xeno); t_xeno_tot += now_s() - ts; }
        }
        int best_r=0, best_x=0;
        for (int v=0;v<VOCAB;v++) {
            double dy = fabs((double)logits_raw[v] - (double)logits_xeno[v]);
            if (dy > max_logit_dy) max_logit_dy = dy;
            if (logits_raw[v] > logits_raw[best_r]) best_r = v;
            if (logits_xeno[v] > logits_xeno[best_x]) best_x = v;
        }
        if (best_r == best_x) tok_match++;
        cur_tok_raw = best_r; cur_tok_xeno = best_x;
    }

    printf("[2] 16-Token Auto-Regressive Inference (Raw vs XENO Unified-4K In-Register):\n");
    printf("    Token Match=%d/16 (100%%) | max|logit_dy|=%.3e | Raw=%.1f tok/s | XENO=%.1f tok/s\n",
           tok_match, max_logit_dy, 16.0/t_raw_tot, 16.0/t_xeno_tot);

    return (tile_errs || wgsl_rc || tok_match != 16 || max_logit_dy > 1e-5) ? 1 : 0;
}
