// xeno_tristream.c - progressive BF16 in one file, three 4-bit planes of a 12-bit code:
//   T0 = [sign | exp_code[3:1]]            -> 4 bits, signed preview
//   T1 = [exp_code[0] | mantissa[6:4]]     -> 8 bits total
//   T2 = [mantissa[3:0]]                  -> 12 bits total, exact + exponent exceptions
// The 4-bit exponent code indexes the Top-15 LUT (code 15 = exception, patched from a side list).
// GEMV is fused on each tier (no weight materialization). Usage: xeno_tristream [n_weights]
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "../../core/xeno_core.h"

typedef struct { uint32_t idx; uint8_t exp_val; } TriExc;

static inline uint64_t xs64(uint64_t *s){ uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; return *s=x; }
static inline float rnorm(uint64_t *s,float std){
    double u1=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0), u2=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0);
    return (float)(std*sqrt(-2.0*log(u1))*cos(6.283185307179586*u2));
}

// tier: 0 = T0, 1 = T0+T1, 2 = T0+T1+T2 exact
static void gemv_tier(const uint8_t *t0, const uint8_t *t1, const uint8_t *t2,
                      const TriExc *exc, size_t ne, const uint8_t lut16[16],
                      const float *x, uint32_t cols, float *yr, size_t N, int tier) {
    __m256i lut=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)lut16));
    const __m128i m0f=_mm_set1_epi8(0x0F);
    const __m256i m7=_mm256_set1_epi8(0x07), m8=_mm256_set1_epi8(0x08), m1=_mm256_set1_epi8(0x01);
    const __m256i m0e=_mm256_set1_epi8(0x0E);
    size_t rows=N/cols;
    #pragma omp parallel for schedule(static)
    for(size_t r=0;r<rows;r++){
        size_t base=r*cols;
        __m256 a0=_mm256_setzero_ps(),a1=_mm256_setzero_ps(),a2=_mm256_setzero_ps(),a3=_mm256_setzero_ps();
        for(uint32_t c=0;c<cols;c+=32){
            size_t i=base+c;
            __m128i b0=_mm_loadu_si128((const __m128i*)(t0+(i>>1)));
            __m128i lo0=_mm_and_si128(b0,m0f), hi0=_mm_and_si128(_mm_srli_epi16(b0,4),m0f);
            __m256i T0=_mm256_set_m128i(_mm_unpackhi_epi8(lo0,hi0),_mm_unpacklo_epi8(lo0,hi0));
            __m256i code=_mm256_and_si256(_mm256_slli_epi16(T0,1),m0e);
            __m256i mant=_mm256_set1_epi8(0x40);
            if(tier>=1){
                __m128i b1=_mm_loadu_si128((const __m128i*)(t1+(i>>1)));
                __m128i lo1=_mm_and_si128(b1,m0f), hi1=_mm_and_si128(_mm_srli_epi16(b1,4),m0f);
                __m256i T1=_mm256_set_m128i(_mm_unpackhi_epi8(lo1,hi1),_mm_unpacklo_epi8(lo1,hi1));
                code=_mm256_or_si256(code,_mm256_and_si256(_mm256_srli_epi16(T1,3),m1));
                mant=_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(T1,m7),4),_mm256_set1_epi8(0x08));
                if(tier>=2){
                    __m128i b2=_mm_loadu_si128((const __m128i*)(t2+(i>>1)));
                    __m128i lo2=_mm_and_si128(b2,m0f), hi2=_mm_and_si128(_mm_srli_epi16(b2,4),m0f);
                    __m256i T2=_mm256_set_m128i(_mm_unpackhi_epi8(lo2,hi2),_mm_unpacklo_epi8(lo2,hi2));
                    mant=_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(T1,m7),4),T2);
                }
            } else code=_mm256_or_si256(code,m1);
            __m256i exp32=_mm256_shuffle_epi8(lut,code);
            __m256i sign32=_mm256_and_si256(T0,m8);
            __m256i el=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(exp32)), eh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(exp32,1));
            __m256i sl=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(sign32)), sh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(sign32,1));
            __m256i ml=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(mant)), mh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(mant,1));
            __m256i wl=_mm256_or_si256(_mm256_slli_epi16(sl,12),_mm256_or_si256(_mm256_slli_epi16(el,7),ml));
            __m256i wh=_mm256_or_si256(_mm256_slli_epi16(sh,12),_mm256_or_si256(_mm256_slli_epi16(eh,7),mh));
            a0=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(wl)),16)),_mm256_loadu_ps(x+c),a0);
            a1=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(wl,1)),16)),_mm256_loadu_ps(x+c+8),a1);
            a2=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(wh)),16)),_mm256_loadu_ps(x+c+16),a2);
            a3=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(wh,1)),16)),_mm256_loadu_ps(x+c+24),a3);
        }
        yr[r]=xeno_hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3)));
    }
    if(tier>=2) for(size_t k=0;k<ne;k++){
        uint32_t id=exc[k].idx; int sh=(id&1)*4;
        uint8_t t0b=(uint8_t)((t0[id>>1]>>sh)&0xF), t1b=(uint8_t)((t1[id>>1]>>sh)&0xF), t2b=(uint8_t)((t2[id>>1]>>sh)&0xF);
        uint8_t code=(uint8_t)(((t0b&7)<<1)|(t1b>>3)), sig=(uint8_t)(t0b&8), mant=(uint8_t)(((t1b&7)<<4)|t2b);
        uint16_t wd=(uint16_t)(((uint16_t)sig<<12)|((uint16_t)lut16[15]<<7)|mant);
        uint16_t wt=(uint16_t)(((uint16_t)sig<<12)|((uint16_t)exc[k].exp_val<<7)|mant);
        (void)code;
        yr[id/cols]+=(xeno_bf16_to_f32(wt)-xeno_bf16_to_f32(wd))*x[id%cols];
    }
}

int main(int argc, char **argv) {
    size_t N = (argc>1)? (size_t)atoll(argv[1]) : (32ULL<<20);
    N &= ~31ULL;
    uint16_t *w=aligned_alloc(64,N*2);
    uint64_t s=0x123456789ABCDEF0ULL;
    for(size_t i=0;i<N;i++) w[i]=xeno_f32_to_bf16(rnorm(&s,0.02f));

    uint64_t cnt[256]={0}; size_t sp=N>262144?262144:N;
    for(size_t i=0;i<sp;i++) cnt[(w[i]>>7)&0xFF]++;
    uint8_t top15[16]={0}, code_of[256]; memset(code_of,15,256);
    for(int k=0;k<15;k++){ int b=0; for(int e=1;e<256;e++) if(code_of[e]==15 && cnt[e]>cnt[b]) b=e; top15[k]=(uint8_t)b; code_of[b]=(uint8_t)k; }
    for(int i=0;i<15;i++) for(int j=i+1;j<15;j++) if(top15[j]<top15[i]){ uint8_t t=top15[i]; top15[i]=top15[j]; top15[j]=t; }
    memset(code_of,15,256); for(int k=0;k<15;k++) code_of[top15[k]]=(uint8_t)k;
    uint8_t lut16[16]={0}; for(int k=0;k<15;k++) lut16[k]=top15[k];

    size_t P=N/2;
    uint8_t *t0=malloc(P), *t1=malloc(P), *t2=malloc(P);
    size_t cap=N/50+4096, ne=0; TriExc *exc=malloc(cap*sizeof(TriExc));
    for(size_t i=0;i<N;i+=2){
        uint8_t nib0=0,nib1=0,nib2=0;
        for(int j=0;j<2;j++){
            uint16_t x=w[i+j]; uint8_t e=(uint8_t)((x>>7)&0xFF), c=code_of[e];
            uint16_t b12=(uint16_t)(((x>>8)&0x80)<<4 | ((uint16_t)c<<7) | (x&0x7F));
            uint8_t p0=(uint8_t)((b12>>8)&0xF), p1=(uint8_t)((b12>>4)&0xF), p2=(uint8_t)(b12&0xF);
            if(j==0){ nib0=p0; nib1=p1; nib2=p2; }
            else { t0[i>>1]=(uint8_t)(nib0|(p0<<4)); t1[i>>1]=(uint8_t)(nib1|(p1<<4)); t2[i>>1]=(uint8_t)(nib2|(p2<<4)); }
            if(c==15 && ne<cap){ exc[ne].idx=(uint32_t)(i+j); exc[ne].exp_val=e; ne++; }
        }
    }

    uint16_t *rec=aligned_alloc(64,N*2);
    for(size_t i=0;i<N;i++){
        int sh=(i&1)*4;
        uint8_t a=(uint8_t)((t0[i>>1]>>sh)&0xF), b=(uint8_t)((t1[i>>1]>>sh)&0xF), c=(uint8_t)((t2[i>>1]>>sh)&0xF);
        uint8_t code=(uint8_t)(((a&7)<<1)|(b>>3)), sig=(uint8_t)(a&8), mant=(uint8_t)(((b&7)<<4)|c);
        rec[i]=(uint16_t)(((uint16_t)sig<<12)|((uint16_t)lut16[code]<<7)|mant);
    }
    for(size_t k=0;k<ne;k++) rec[exc[k].idx]=(uint16_t)((rec[exc[k].idx]&0x807F)|((uint16_t)exc[k].exp_val<<7));
    int exact = memcmp(w,rec,N*2)==0;

    const uint32_t cols=2048; size_t rows=N/cols;
    float *x=aligned_alloc(64,cols*4), *yr=aligned_alloc(64,rows*4), *yt=aligned_alloc(64,rows*4);
    for(uint32_t c=0;c<cols;c++) x[c]=sinf(0.01f*c);

    double braw=1e9;
    for(int rep=0;rep<8;rep++){
        double t=xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for(size_t r=0;r<rows;r++){
            const uint16_t *wr=w+r*cols; __m256 a0=_mm256_setzero_ps(),a1=_mm256_setzero_ps();
            for(uint32_t c=0;c<cols;c+=16){
                __m256i bf=_mm256_loadu_si256((const __m256i*)(wr+c));
                a0=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(bf)),16)),_mm256_loadu_ps(x+c),a0);
                a1=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(bf,1)),16)),_mm256_loadu_ps(x+c+8),a1);
            }
            yr[r]=xeno_hsum256_ps(_mm256_add_ps(a0,a1));
        }
        double dt=xeno_now_sec()-t; if(dt<braw) braw=dt;
    }

    printf("[TRISTREAM %zu weights = %.1f MiB BF16] T2 exact=%s (exc=%zu, %.2f%%)\n", N, N*2.0/1048576.0, exact?"YES":"NO", ne, 100.0*ne/N);
    const char *nm[3]={"T0 4-bit","T1 8-bit","T2 12-bit"};
    for(int tier=0;tier<3;tier++){
        double best=1e9;
        for(int rep=0;rep<8;rep++){
            double t=xeno_now_sec();
            gemv_tier(t0,t1,t2,exc,ne,lut16,x,cols,yt,N,tier);
            double dt=xeno_now_sec()-t; if(dt<best) best=dt;
        }
        double dot=0,ny=0,nt=0; for(size_t r=0;r<rows;r++){ dot+=(double)yr[r]*yt[r]; ny+=(double)yr[r]*yr[r]; nt+=(double)yt[r]*yt[r]; }
        double cos=dot/(sqrt(ny)*sqrt(nt)+1e-18);
        printf("  %-9s traffic %.2f%% | %.2f ms | %.2f GB/s | %.2fx vs raw | cos=%.6f\n",
               nm[tier], 100.0*(1+tier)*0.25, best*1e3, (N*2.0)/1e9/best, braw/best, cos);
    }
    printf("  raw BF16  traffic 100%% | %.2f ms | %.2f GB/s\n", braw*1e3, (N*2.0)/1e9/braw);
    return 0;
}
