#define _GNU_SOURCE
#include "xenofs.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <signal.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <unistd.h>
#include <immintrin.h>

#define TLOG 11
#define L_TANS (1 << TLOG)
#define DELTA_TANS 1283

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

// Compact self-contained tANS 11-bit for v6 mode
typedef struct {
    uint32_t dec_table[L_TANS];
    uint16_t enc_sym_start[256], enc_freq[256], next_state[L_TANS], sym_table[L_TANS];
    uint8_t  enc_k[256];
} XfsTans;

static void xfs_tans_build(XfsTans* m, const uint64_t counts[256]) {
    uint64_t sum = 0; for (int s=0;s<256;s++) sum += counts[s];
    if (!sum) sum = 1;
    uint16_t norm[256]; int ass=0, mx=0;
    for (int s=0;s<256;s++) {
        uint64_t f = (counts[s] * L_TANS) / sum; if (!f) f = 1;
        norm[s]=(uint16_t)f; ass+=(int)f; if (norm[s]>norm[mx]) mx=s;
    }
    while (ass > L_TANS) { int b=-1; for (int s=0;s<256;s++) if (norm[s]>1 && (b<0||norm[s]>norm[b])) b=s; norm[b]--; ass--; }
    while (ass < L_TANS) { norm[mx]++; ass++; }
    uint32_t pos = 0;
    for (int s=0;s<256;s++) { m->enc_freq[s]=norm[s]; for (int k=0;k<norm[s];k++) { m->sym_table[pos]=s; pos=(pos+DELTA_TANS)&(L_TANS-1); } }
    uint16_t cumul[256], sub_cur[256], off=0;
    for (int s=0;s<256;s++) {
        cumul[s]=off; sub_cur[s]=norm[s]; off+=norm[s];
        m->enc_k[s] = (uint8_t)(TLOG - (31 - __builtin_clz((uint32_t)norm[s])));
        m->enc_sym_start[s] = cumul[s];
    }
    for (int i=0;i<L_TANS;i++) {
        uint8_t s = (uint8_t)m->sym_table[i];
        uint16_t sub = sub_cur[s]++;
        uint32_t nb = TLOG - (31 - __builtin_clz((uint32_t)sub));
        uint32_t new_idx = ((uint32_t)sub << nb) - L_TANS;
        m->dec_table[i] = (new_idx << 20) | (nb << 16) | s;
        m->next_state[cumul[s] + (sub - norm[s])] = (uint16_t)(L_TANS + i);
    }
}

static size_t xfs_tans5_enc(const XfsTans* m, const uint8_t* src, size_t len, uint8_t* dst, size_t cap) {
    uint16_t st[5] = {L_TANS, L_TANS, L_TANS, L_TANS, L_TANS};
    uint8_t* tmp = dst + cap; uint64_t bbuf = 0; int bcnt = 0;
    int lane = (int)((len - 1) % 5);
    for (ssize_t i = (ssize_t)len - 1; i >= 0; i--) {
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
    for (int w=0;w<5;w++) { uint16_t idx=st[w]-L_TANS; memcpy(dst+2*w, &idx, 2); }
    dst[10] = kr; memmove(dst + 11, tmp, slen);
    memset(dst + 11 + slen, 0, 16);
    return 11 + slen;
}

static void xfs_tans5_dec(const XfsTans* m, const uint8_t* src, size_t out_len, uint8_t* dst) {
    uint32_t st[5]; for (int w=0;w<5;w++) { uint16_t idx; memcpy(&idx, src+2*w, 2); st[w]=idx; }
    uint32_t bpos = (8U - src[10]) & 7U;
    const uint8_t* stream = src + 11; size_t bp = 0, i = 0;
    for (; i + 5 <= out_len; i += 5) {
        uint64_t win; memcpy(&win, stream + bp, 8);
        for (int w=0;w<5;w++) {
            uint32_t e = m->dec_table[st[w]]; dst[i+w] = (uint8_t)(e & 0xFFU);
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

typedef struct __attribute__((packed)) {
    uint32_t magic;    // 'XNFS' = 0x53464E58
    uint64_t n_elems;
    uint32_t n_tiles;
} XfsFileHdr;

typedef struct __attribute__((packed)) {
    uint64_t offset;
    uint32_t len;
    uint8_t  mode;
    uint8_t  pad[3];
} XfsTileDir;

int xenofs_pack_unified4k_bf16(const char* path, const uint16_t* weights, size_t n_elems, XenoUnifiedStats* out_stats) {
    FILE* f = fopen(path, "wb"); if (!f) return -1;
    uint32_t n_tiles = (uint32_t)((n_elems + XFS_TILE_ELEMS - 1) / XFS_TILE_ELEMS);
    XfsFileHdr hdr = {0x53464E58U, (uint64_t)n_elems, n_tiles};
    fwrite(&hdr, sizeof(hdr), 1, f);
    XfsTileDir* dir = calloc(n_tiles, sizeof(XfsTileDir));
    long dir_pos = ftell(f);
    fwrite(dir, sizeof(XfsTileDir), n_tiles, f);

    uint8_t* tbuf = malloc(XFS_TILE_ELEMS * 6 + 4096);
    uint64_t cur_off = (uint64_t)dir_pos + (uint64_t)n_tiles * sizeof(XfsTileDir);
    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->n_tiles = n_tiles;
    out_stats->total_raw_bytes = (uint64_t)n_elems * 2ULL;

    for (uint32_t t = 0; t < n_tiles; t++) {
        size_t start = (size_t)t * XFS_TILE_ELEMS;
        size_t cnt_e = (start + XFS_TILE_ELEMS <= n_elems) ? XFS_TILE_ELEMS : (n_elems - start);
        const uint16_t* w = weights + start;

        // Histogram exponents & zero-count for Unified-4K tile routing
        uint16_t ecnt[256] = {0}; uint64_t byte_cnt[256] = {0};
        size_t zeros = 0;
        for (size_t i = 0; i < cnt_e; i++) {
            ecnt[(w[i] >> 7) & 0xFFU]++;
            if ((w[i] & 0x7FFFU) == 0) zeros++;
            byte_cnt[w[i] & 0xFFU]++; byte_cnt[w[i] >> 8]++;
        }
        uint8_t top15[16] = {0}, rev15[256]; memset(rev15, 15, 256);
        size_t cov7 = 0, cov15 = 0;
        for (int k = 0; k < 15; k++) {
            int b = -1;
            for (int e = 0; e < 256; e++) if (rev15[e] == 15 && (b < 0 || ecnt[e] > ecnt[b])) b = e;
            top15[k] = (uint8_t)b; rev15[b] = (uint8_t)k;
            if (k < 7) cov7 += ecnt[b];
            cov15 += ecnt[b];
        }

        // Route decision: Top7-3Bit vs v7-4Bit vs v6-tANS!
        size_t exc7 = cnt_e - cov7, exc15 = cnt_e - cov15;
        size_t est_top7 = 12 + cnt_e + ((cnt_e + 7) / 8) * 3 + 4 + exc7 * 3;
        size_t est_v7   = 20 + cnt_e + (cnt_e + 1) / 2 + exc15 * 3;

        // Estimate tANS entropy if high sparsity/zeros (>25% zeros or >6% exceptions15)
        uint8_t mode;
        if (zeros * 4 > cnt_e || exc15 * 25 > cnt_e) {
            mode = XFS_MODE_V6_TANS;
        } else if (est_top7 <= est_v7) {
            mode = XFS_MODE_TOP7_3BIT;
        } else {
            mode = XFS_MODE_V7_4BIT;
        }

        uint32_t tlen = 0;
        if (mode == XFS_MODE_TOP7_3BIT) {
            uint8_t* sm = tbuf + 12;
            size_t p3_b = ((cnt_e + 7) / 8) * 3;
            uint8_t* p3 = sm + cnt_e; memset(p3, 0, p3_b + 4);
            uint16_t ex_i[XFS_TILE_ELEMS]; uint8_t ex_e[XFS_TILE_ELEMS]; uint16_t ne = 0;
            for (size_t i = 0; i < cnt_e; i += 8) {
                uint32_t p24 = 0; size_t lim = (i + 8 <= cnt_e) ? 8 : (cnt_e - i);
                for (size_t j = 0; j < lim; j++) {
                    uint16_t u = w[i+j]; uint8_t ex = (uint8_t)((u >> 7) & 0xFFU);
                    sm[i+j] = (uint8_t)(((u >> 15) << 7) | (u & 0x7FU));
                    uint8_t c = (rev15[ex] < 7) ? rev15[ex] : 7;
                    if (c == 7) { ex_i[ne] = (uint16_t)(i+j); ex_e[ne] = ex; ne++; }
                    p24 |= ((uint32_t)c) << (3*j);
                }
                size_t bo = (i/8)*3; p3[bo]=p24&0xFF; p3[bo+1]=(p24>>8)&0xFF; p3[bo+2]=(p24>>16)&0xFF;
            }
            memcpy(tbuf, top15, 8); memcpy(tbuf+8, &ne, 2);
            uint16_t nr16 = (uint16_t)cnt_e; memcpy(tbuf+10, &nr16, 2);
            uint8_t* ep = p3 + p3_b + 4;
            if (ne) { memcpy(ep, ex_i, ne*2); memcpy(ep+ne*2, ex_e, ne); }
            tlen = (uint32_t)((ep + ne*3) - tbuf);
        } else if (mode == XFS_MODE_V7_4BIT) {
            uint8_t* sm = tbuf + 20;
            size_t p4_b = (cnt_e + 1) / 2;
            uint8_t* p4 = sm + cnt_e; memset(p4, 0, p4_b);
            uint16_t ex_i[XFS_TILE_ELEMS]; uint8_t ex_e[XFS_TILE_ELEMS]; uint16_t ne = 0;
            for (size_t i = 0; i < cnt_e; i += 2) {
                uint16_t u0 = w[i]; uint8_t e0 = (u0>>7)&0xFFU, c0 = rev15[e0];
                sm[i] = (uint8_t)(((u0>>15)<<7)|(u0&0x7FU));
                if (c0 == 15) { ex_i[ne]=(uint16_t)i; ex_e[ne]=e0; ne++; }
                uint8_t c1 = 0;
                if (i + 1 < cnt_e) {
                    uint16_t u1 = w[i+1]; uint8_t e1 = (u1>>7)&0xFFU; c1 = rev15[e1];
                    sm[i+1] = (uint8_t)(((u1>>15)<<7)|(u1&0x7FU));
                    if (c1 == 15) { ex_i[ne]=(uint16_t)(i+1); ex_e[ne]=e1; ne++; }
                }
                p4[i / 2] = (uint8_t)(c0 | (c1 << 4));
            }
            memcpy(tbuf, top15, 16); memcpy(tbuf+16, &ne, 2);
            uint16_t nr16 = (uint16_t)cnt_e; memcpy(tbuf+18, &nr16, 2);
            uint8_t* ep = p4 + p4_b;
            if (ne) { memcpy(ep, ex_i, ne*2); memcpy(ep+ne*2, ex_e, ne); }
            tlen = (uint32_t)((ep + ne*3) - tbuf);
        } else {
            // v6-tANS on byte-split [lo_bytes | hi_bytes] + stored 256-entry compact histogram (512 B)
            XfsTans tm; xfs_tans_build(&tm, byte_cnt);
            memcpy(tbuf, tm.enc_freq, 512);
            uint16_t nr16 = (uint16_t)cnt_e; memcpy(tbuf + 512, &nr16, 2);
            size_t clen = xfs_tans5_enc(&tm, (const uint8_t*)w, cnt_e * 2, tbuf + 516, XFS_TILE_ELEMS * 4);
            tlen = (uint32_t)(516 + clen);
        }

        dir[t].offset = cur_off; dir[t].len = tlen; dir[t].mode = mode;
        fwrite(tbuf, 1, tlen, f);
        cur_off += tlen;
        out_stats->total_cmp_bytes += tlen;
        out_stats->counts_by_mode[mode]++;
        out_stats->bytes_by_mode[mode] += tlen;
    }
    fseek(f, dir_pos, SEEK_SET);
    fwrite(dir, sizeof(XfsTileDir), n_tiles, f);
    free(dir); free(tbuf); fclose(f);
    return 0;
}

static void decode_tile_to_f32(const uint8_t* tb, uint8_t mode, float* dst_f32) {
    uint16_t buf16[XFS_TILE_ELEMS];
    uint16_t nr16 = 0;
    if (mode == XFS_MODE_TOP7_3BIT) {
        const uint8_t* top7 = tb;
        uint16_t ne; memcpy(&ne, tb+8, 2); memcpy(&nr16, tb+10, 2);
        const uint8_t* sm = tb + 12; size_t p3_b = ((nr16+7)/8)*3; const uint8_t* p3 = sm + nr16;
        for (size_t i = 0; i < nr16; i += 8) {
            uint32_t p24; memcpy(&p24, p3 + (i/8)*3, 4);
            size_t lim = (i+8<=nr16)?8:(nr16-i);
            for (size_t j=0;j<lim;j++) {
                uint8_t c=(p24>>(3*j))&7U, s_m=sm[i+j], ex=(c<7)?top7[c]:0;
                buf16[i+j] = (uint16_t)(((uint16_t)(s_m&0x80U)<<8)|((uint16_t)ex<<7)|(s_m&0x7FU));
            }
        }
        if (ne) {
            const uint8_t* ei_b=(const uint8_t*)(p3+p3_b+4); const uint8_t* ee=ei_b+ne*2;
            for (uint16_t e=0;e<ne;e++) {
                uint16_t idx; memcpy(&idx, ei_b + e*2, 2); uint8_t s_m=sm[idx];
                buf16[idx]=(uint16_t)(((uint16_t)(s_m&0x80U)<<8)|((uint16_t)ee[e]<<7)|(s_m&0x7FU));
            }
        }
    } else if (mode == XFS_MODE_V7_4BIT) {
        const uint8_t* top15 = tb;
        uint16_t ne; memcpy(&ne, tb+16, 2); memcpy(&nr16, tb+18, 2);
        const uint8_t* sm = tb + 20; size_t p4_b = (nr16+1)/2; const uint8_t* p4 = sm + nr16;
        for (size_t i=0;i<nr16;i+=2) {
            uint8_t b=p4[i/2], c0=b&0xF, c1=b>>4;
            uint8_t s0=sm[i], e0=(c0<15)?top15[c0]:0;
            buf16[i]=(uint16_t)(((uint16_t)(s0&0x80U)<<8)|((uint16_t)e0<<7)|(s0&0x7FU));
            if (i+1<nr16) {
                uint8_t s1=sm[i+1], e1=(c1<15)?top15[c1]:0;
                buf16[i+1]=(uint16_t)(((uint16_t)(s1&0x80U)<<8)|((uint16_t)e1<<7)|(s1&0x7FU));
            }
        }
        if (ne) {
            const uint8_t* ei_b=(const uint8_t*)(p4+p4_b); const uint8_t* ee=ei_b+ne*2;
            for (uint16_t e=0;e<ne;e++) {
                uint16_t idx; memcpy(&idx, ei_b + e*2, 2); uint8_t s_m=sm[idx];
                buf16[idx]=(uint16_t)(((uint16_t)(s_m&0x80U)<<8)|((uint16_t)ee[e]<<7)|(s_m&0x7FU));
            }
        }
    } else {
        uint64_t cnt[256]; uint16_t freq[256]; memcpy(freq, tb, 512);
        for (int s=0;s<256;s++) cnt[s] = freq[s];
        memcpy(&nr16, tb + 512, 2);
        XfsTans tm; xfs_tans_build(&tm, cnt);
        xfs_tans5_dec(&tm, tb + 516, nr16 * 2, (uint8_t*)buf16);
    }
    for (size_t i = 0; i < nr16; i++) dst_f32[i] = u2f((uint32_t)buf16[i] << 16);
}

// Virtual Lazy Paging Instance (16 KiB per 4096-float32 tile -> page-aligned to 4 KiB OS pages!)
struct XenoVirtualMap {
    int fd;
    const uint8_t* file_map;
    size_t file_sz;
    XfsFileHdr hdr;
    const XfsTileDir* dir;
    float* virt_base;
    size_t virt_bytes;
    int* ring;
    int ring_cap;
    int ring_head;
    uint64_t faults;
    struct sigaction old_sa;
    pthread_mutex_t lock;
};

static XenoVirtualMap* g_active_vm = NULL;

static void xfs_segv_handler(int sig, siginfo_t* si, void* uctx) {
    (void)sig; (void)uctx;
    XenoVirtualMap* vm = g_active_vm;
    if (!vm) _exit(90);
    uintptr_t addr = (uintptr_t)si->si_addr;
    uintptr_t base = (uintptr_t)vm->virt_base;
    if (addr < base || addr >= base + vm->virt_bytes) _exit(91);

    pthread_mutex_lock(&vm->lock);
    uint32_t tid = (uint32_t)((addr - base) / (XFS_TILE_ELEMS * sizeof(float)));
    vm->faults++;

    int old_tid = vm->ring[vm->ring_head];
    if (old_tid >= 0) {
        void* op = (uint8_t*)vm->virt_base + (size_t)old_tid * XFS_TILE_ELEMS * sizeof(float);
        mprotect(op, XFS_TILE_ELEMS * sizeof(float), PROT_NONE);
        madvise(op, XFS_TILE_ELEMS * sizeof(float), MADV_DONTNEED);
    }
    vm->ring[vm->ring_head] = (int)tid;
    vm->ring_head = (vm->ring_head + 1) % vm->ring_cap;

    float* tp = vm->virt_base + (size_t)tid * XFS_TILE_ELEMS;
    mprotect(tp, XFS_TILE_ELEMS * sizeof(float), PROT_READ | PROT_WRITE);
    decode_tile_to_f32(vm->file_map + vm->dir[tid].offset, vm->dir[tid].mode, tp);
    mprotect(tp, XFS_TILE_ELEMS * sizeof(float), PROT_READ);
    pthread_mutex_unlock(&vm->lock);
}

XenoVirtualMap* xenofs_open_virtual_f32(const char* path, int max_resident_tiles, int* used_uffd_out) {
    // Runtime probe for SYS_userfaultfd
    long ufd = syscall(SYS_userfaultfd, O_CLOEXEC | O_NONBLOCK);
    if (ufd >= 0) {
        close((int)ufd); // Available on bare-metal Linux; in gVisor sandbox returns -1 (ENOSYS)
    }
    if (used_uffd_out) *used_uffd_out = 0; // Engaging thread-safe SIGSEGV + MADV_DONTNEED LRU Ring

    int fd = open(path, O_RDONLY); if (fd < 0) return NULL;
    struct stat st; fstat(fd, &st);
    const uint8_t* fmap = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (fmap == MAP_FAILED) { close(fd); return NULL; }

    XenoVirtualMap* vm = calloc(1, sizeof(XenoVirtualMap));
    vm->fd = fd; vm->file_map = fmap; vm->file_sz = (size_t)st.st_size;
    memcpy(&vm->hdr, fmap, sizeof(XfsFileHdr));
    vm->dir = (const XfsTileDir*)(fmap + sizeof(XfsFileHdr));
    vm->virt_bytes = (size_t)vm->hdr.n_tiles * XFS_TILE_ELEMS * sizeof(float);
    vm->virt_base = mmap(NULL, vm->virt_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    vm->ring_cap = max_resident_tiles;
    vm->ring = malloc((size_t)max_resident_tiles * sizeof(int));
    for (int i = 0; i < max_resident_tiles; i++) vm->ring[i] = -1;
    pthread_mutex_init(&vm->lock, NULL);

    g_active_vm = vm;
    struct sigaction sa = {0};
    sa.sa_sigaction = xfs_segv_handler; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, &vm->old_sa);
    return vm;
}

const float* xenofs_get_ptr(const XenoVirtualMap* vm) { return vm->virt_base; }
size_t xenofs_get_num_elems(const XenoVirtualMap* vm) { return (size_t)vm->hdr.n_elems; }
uint64_t xenofs_get_fault_count(const XenoVirtualMap* vm) { return vm->faults; }

void xenofs_close_virtual(XenoVirtualMap* vm) {
    if (!vm) return;
    sigaction(SIGSEGV, &vm->old_sa, NULL);
    g_active_vm = NULL;
    munmap(vm->virt_base, vm->virt_bytes);
    munmap((void*)vm->file_map, vm->file_sz);
    close(vm->fd);
    pthread_mutex_destroy(&vm->lock);
    free(vm->ring);
    free(vm);
}
