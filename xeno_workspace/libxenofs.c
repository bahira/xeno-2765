// libxenofs.c — XENO-OS : couche VFS transparente LD_PRELOAD
// Intercepte open/open64/openat/openat64/fopen/fopen64/stat/stat64 :
// si <path> n'existe pas mais <path>.xeno oui, décode XENO-SIMD v7 (AVX2)
// dans un memfd_create et sert un fd noyau réel -> read/mmap/dup natifs.
// Build : gcc -O3 -march=native -mavx2 -fopenmp -shared -fPIC libxenofs.c -o libxenofs.so -ldl
// Usage : LD_PRELOAD=./libxenofs.so sha256sum mon_modele.bf16   (avec seul .xeno sur disque)
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdarg.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <errno.h>
#include <immintrin.h>
#include <omp.h>

#define XENO_MAGIC "XNFS"
#define V7_BLK 16384
typedef struct { uint8_t lut16[16]; uint32_t n_exc, exc_off, total_bytes; } __attribute__((packed)) V7H;
typedef struct { uint16_t idx; uint8_t ev; } __attribute__((packed)) V7E;

static int (*real_open)(const char *, int, ...) = NULL;
static int (*real_open64)(const char *, int, ...) = NULL;
static int (*real_openat)(int, const char *, int, ...) = NULL;
static int (*real_openat64)(int, const char *, int, ...) = NULL;
static FILE *(*real_fopen)(const char *, const char *) = NULL;
static FILE *(*real_fopen64)(const char *, const char *) = NULL;
static int (*real_stat)(const char *, struct stat *) = NULL;
static int (*real_stat64)(const char *, struct stat64 *) = NULL;

__attribute__((constructor))
static void init_hooks(void) {
    real_open     = dlsym(RTLD_NEXT, "open");
    real_open64   = dlsym(RTLD_NEXT, "open64");
    real_openat   = dlsym(RTLD_NEXT, "openat");
    real_openat64 = dlsym(RTLD_NEXT, "openat64");
    real_fopen    = dlsym(RTLD_NEXT, "fopen");
    real_fopen64  = dlsym(RTLD_NEXT, "fopen64");
    real_stat     = dlsym(RTLD_NEXT, "stat");
    real_stat64   = dlsym(RTLD_NEXT, "stat64");
}

static inline void v7_dec_blk(const uint8_t *restrict in, uint16_t *restrict wo) {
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

// Retourne un fd memfd décompressé, ou 0 avec *orig_size_out si seul le format est demandé (stat), ou -1.
static int try_open_xeno(const char *path, uint64_t *orig_size_out) {
    if (!path || strlen(path) > 900) return -1;
    size_t plen = strlen(path);
    if (plen >= 5 && strcmp(path + plen - 5, ".xeno") == 0) return -1; // pas de récursion
    char xpath[1024];
    snprintf(xpath, sizeof(xpath), "%s.xeno", path);
    if (!real_open) init_hooks();
    int xfd = real_open(xpath, O_RDONLY);
    if (xfd < 0) return -1;

    struct stat st;
    if (fstat(xfd, &st) != 0 || st.st_size < 20) { close(xfd); return -1; }
    uint8_t *xbuf = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, xfd, 0);
    close(xfd);
    if (xbuf == MAP_FAILED) return -1;
    if (memcmp(xbuf, XENO_MAGIC, 4) != 0) { munmap(xbuf, (size_t)st.st_size); return -1; }

    uint64_t orig_bytes = 0, n_blks = 0;
    memcpy(&orig_bytes, xbuf + 4, 8);
    memcpy(&n_blks, xbuf + 12, 8);
    if (orig_size_out) { *orig_size_out = orig_bytes; munmap(xbuf, (size_t)st.st_size); return 0; }

    int mfd = memfd_create("xeno_vfs", 0);
    if (mfd < 0 || ftruncate(mfd, (off_t)orig_bytes) != 0) {
        if (mfd >= 0) close(mfd);
        munmap(xbuf, (size_t)st.st_size);
        return -1;
    }
    uint16_t *out_map = mmap(NULL, (size_t)orig_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
    if (out_map == MAP_FAILED) { close(mfd); munmap(xbuf, (size_t)st.st_size); return -1; }

    const uint64_t *offs = (const uint64_t *)(xbuf + 20);
    #pragma omp parallel for schedule(static)
    for (uint64_t b = 0; b < n_blks; b++) v7_dec_blk(xbuf + offs[b], out_map + b * V7_BLK);

    munmap(out_map, (size_t)orig_bytes);
    munmap(xbuf, (size_t)st.st_size);
    lseek(mfd, 0, SEEK_SET);
    return mfd;
}

int open(const char *p, int f, ...) { if(!real_open)init_hooks(); mode_t m=0; if(f&O_CREAT){va_list a;va_start(a,f);m=(mode_t)va_arg(a,int);va_end(a);} int fd=(f&O_CREAT)?real_open(p,f,m):real_open(p,f); if(fd<0&&(f&O_ACCMODE)==O_RDONLY){int mfd=try_open_xeno(p,NULL);if(mfd>=0)return mfd;} return fd; }
int open64(const char *p, int f, ...) { if(!real_open64)init_hooks(); mode_t m=0; if(f&O_CREAT){va_list a;va_start(a,f);m=(mode_t)va_arg(a,int);va_end(a);} int fd=(f&O_CREAT)?real_open64(p,f,m):real_open64(p,f); if(fd<0&&(f&O_ACCMODE)==O_RDONLY){int mfd=try_open_xeno(p,NULL);if(mfd>=0)return mfd;} return fd; }
int openat(int d, const char *p, int f, ...) { if(!real_openat)init_hooks(); mode_t m=0; if(f&O_CREAT){va_list a;va_start(a,f);m=(mode_t)va_arg(a,int);va_end(a);} int fd=(f&O_CREAT)?real_openat(d,p,f,m):real_openat(d,p,f); if(fd<0&&d==AT_FDCWD&&(f&O_ACCMODE)==O_RDONLY){int mfd=try_open_xeno(p,NULL);if(mfd>=0)return mfd;} return fd; }
int openat64(int d, const char *p, int f, ...) { if(!real_openat64)init_hooks(); mode_t m=0; if(f&O_CREAT){va_list a;va_start(a,f);m=(mode_t)va_arg(a,int);va_end(a);} int fd=(f&O_CREAT)?real_openat64(d,p,f,m):real_openat64(d,p,f); if(fd<0&&d==AT_FDCWD&&(f&O_ACCMODE)==O_RDONLY){int mfd=try_open_xeno(p,NULL);if(mfd>=0)return mfd;} return fd; }
FILE *fopen(const char *p, const char *m) { if(!real_fopen)init_hooks(); FILE *fp=real_fopen(p,m); if(!fp&&m&&m[0]=='r'){int mfd=try_open_xeno(p,NULL);if(mfd>=0)return fdopen(mfd,m);} return fp; }
FILE *fopen64(const char *p, const char *m) { if(!real_fopen64)init_hooks(); FILE *fp=real_fopen64(p,m); if(!fp&&m&&m[0]=='r'){int mfd=try_open_xeno(p,NULL);if(mfd>=0)return fdopen(mfd,m);} return fp; }
int stat(const char *p, struct stat *b) { if(!real_stat)init_hooks(); int rc=real_stat(p,b); if(rc!=0){uint64_t o=0;if(try_open_xeno(p,&o)==0){char x[1024];snprintf(x,sizeof(x),"%s.xeno",p);if(real_stat(x,b)==0){b->st_size=(off_t)o;return 0;}}} return rc; }
int stat64(const char *p, struct stat64 *b) { if(!real_stat64)init_hooks(); int rc=real_stat64(p,b); if(rc!=0){uint64_t o=0;if(try_open_xeno(p,&o)==0){char x[1024];snprintf(x,sizeof(x),"%s.xeno",p);if(real_stat64(x,b)==0){b->st_size=(off64_t)o;return 0;}}} return rc; }
