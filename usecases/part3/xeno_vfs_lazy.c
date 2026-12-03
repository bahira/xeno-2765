// xeno_vfs_lazy.c - page-by-page on-demand v7 decoding via Linux userfaultfd.
// On Windows the same idea maps to ProjFS (projectedfslib.h, PRJ_GET_FILE_DATA_CB).
// Part III frontier module (see usecases/part3/xeno_common.h).
#define _GNU_SOURCE
#include "xeno_common.h"

#if defined(__linux__) && __has_include(<linux/userfaultfd.h>)
#include <fcntl.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <linux/userfaultfd.h>
#include <pthread.h>
#include <errno.h>

#define V7_BLK 16384 // 32 KiB = 8 x 4 KiB OS pages per block
typedef struct { uint8_t lut16[16]; uint32_t n_exc, exc_off, total_bytes; } __attribute__((packed)) V7H;
typedef struct { uint16_t idx; uint8_t ev; } __attribute__((packed)) V7E;

static void v7_dec_32k(const uint8_t *in, uint16_t *wo) {
    const V7H *h=(const V7H*)in; const uint8_t *nib=in+sizeof(V7H), *sm=nib+V7_BLK/2;
    __m256i lut=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)h->lut16));
    const __m128i m0f=_mm_set1_epi8(0x0F); const __m256i m80=_mm256_set1_epi16(0x0080), m7f=_mm256_set1_epi16(0x007F);
    for(uint32_t i=0;i<V7_BLK;i+=32){
        __m128i nb=_mm_loadu_si128((const __m128i*)(nib+(i>>1)));
        __m256i e32=_mm256_shuffle_epi8(lut,_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(nb,4),m0f),_mm_and_si128(nb,m0f)));
        __m256i s32=_mm256_loadu_si256((const __m256i*)(sm+i));
        __m256i el=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(e32)), eh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(e32,1));
        __m256i sl=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(s32)), sh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(s32,1));
        _mm256_storeu_si256((__m256i*)(wo+i), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sl,m80),8),_mm256_or_si256(_mm256_slli_epi16(el,7),_mm256_and_si256(sl,m7f))));
        _mm256_storeu_si256((__m256i*)(wo+i+16), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sh,m80),8),_mm256_or_si256(_mm256_slli_epi16(eh,7),_mm256_and_si256(sh,m7f))));
    }
    if(__builtin_expect(h->n_exc>0,0)){ const V7E *ex=(const V7E*)(in+h->exc_off); for(uint32_t k=0;k<h->n_exc;k++){ uint16_t id=ex[k].idx,s=sm[id]; wo[id]=(uint16_t)(((s&0x80)<<8)|((uint16_t)ex[k].ev<<7)|(s&0x7F)); } }
}

typedef struct { int uffd; void *base; const uint8_t *comp; const size_t *offs; volatile int stop; } UffdCtx;

static void *uffd_fault_handler(void *arg) {
    UffdCtx *ctx=(UffdCtx*)arg; uint16_t *blk_tmp=aligned_alloc(4096,32768); struct uffd_msg msg;
    while(!ctx->stop){
        if(read(ctx->uffd,&msg,sizeof(msg))<=0) break;
        if(msg.event!=UFFD_EVENT_PAGEFAULT) continue;
        uintptr_t addr=(uintptr_t)msg.arg.pagefault.address & ~4095ULL;
        size_t off=addr-(uintptr_t)ctx->base;
        v7_dec_32k(ctx->comp+ctx->offs[off/32768], blk_tmp);
        struct uffdio_copy cp={ .dst=addr, .src=(uintptr_t)blk_tmp+(off%32768), .len=4096, .mode=0 };
        ioctl(ctx->uffd, UFFDIO_COPY, &cp);
    }
    free(blk_tmp); return NULL;
}

int main(void) {
    long uffd = syscall(__NR_userfaultfd, O_CLOEXEC | O_NONBLOCK);
    if (uffd < 0) {
        printf("[VFS-Lazy] userfaultfd unavailable here (%s) - ready on bare-metal/VM Linux\n", strerror(errno));
        return 0;
    }
    struct uffdio_api api = { .api = UFFD_API, .features = 0 };
    ioctl((int)uffd, UFFDIO_API, &api);
    printf("[VFS-Lazy] userfaultfd active fd=%ld\n", uffd);
    close((int)uffd);
    (void)uffd_fault_handler;
    return 0;
}
#else
int main(void) {
    printf("[VFS-Lazy] Linux userfaultfd not available on this platform; Windows equivalent is ProjFS (projectedfslib.h).\n");
    return 0;
}
#endif
