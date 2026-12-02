// xenofs_pack.c — empaquete un tenseur BF16 brut au format XNFS (header + offsets + blocs v7)
// Format : "XNFS" | orig_bytes u64 | n_blks u64 | offs[n_blks] u64 | blocs v7
// Build : gcc -O3 -march=native -mavx2 xenofs_pack.c -o xenofs_pack
// Usage : ./xenofs_pack modele.bf16 modele.bf16.xeno && rm modele.bf16
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <immintrin.h>

#define V7_BLK 16384
typedef struct { uint8_t lut16[16]; uint32_t n_exc, exc_off, total_bytes; } __attribute__((packed)) V7H;
typedef struct { uint16_t idx; uint8_t ev; } __attribute__((packed)) V7E;

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "Usage: %s <in.bf16> <out.bf16.xeno>\n", argv[0]); return 1; }
    FILE *fi=fopen(argv[1],"rb"); if(!fi){perror("open in");return 1;}
    fseek(fi,0,SEEK_END); long ls=ftell(fi); fseek(fi,0,SEEK_SET);
    uint64_t nb=(uint64_t)ls;
    uint16_t *w=malloc(nb?nb:1); if(fread(w,1,nb,fi)!=nb){fprintf(stderr,"short read\n");return 1;} fclose(fi);
    uint64_t nw=nb/2, nblk=nw/V7_BLK;
    uint32_t cnt[256]={0}; for(uint64_t i=0;i<(nw>262144?262144:nw);i++) cnt[(w[i]>>7)&0xFF]++;
    uint8_t lut[16]={0}; __m256i vl[15];
    for(int k=0;k<15;k++){ int b=0; for(int s=1;s<256;s++) if(cnt[s]>cnt[b]) b=s; lut[k]=(uint8_t)b; vl[k]=_mm256_set1_epi8((char)b); cnt[b]=0; }
    FILE *fo=fopen(argv[2],"wb"); if(!fo){perror("open out");return 1;}
    fwrite("XNFS",1,4,fo); fwrite(&nb,8,1,fo); fwrite(&nblk,8,1,fo);
    uint64_t *offs=calloc(nblk?nblk:1,8); fwrite(offs,8,nblk,fo);
    uint64_t cur=20+nblk*8; uint8_t *out=malloc((size_t)V7_BLK*2+4096);
    const __m256i mff=_mm256_set1_epi16(0x00FF),m80=_mm256_set1_epi16(0x0080),m7f=_mm256_set1_epi16(0x007F),v15=_mm256_set1_epi8(15);
    for(uint64_t b=0;b<nblk;b++){
        offs[b]=cur; const uint16_t *wb=w+b*V7_BLK;
        V7H *h=(V7H*)out; memcpy(h->lut16,lut,16); uint8_t *nib=out+sizeof(V7H), *sm=nib+V7_BLK/2; V7E *ex=(V7E*)(sm+V7_BLK); uint32_t ne=0;
        for(uint32_t i=0;i<V7_BLK;i+=32){
            __m256i w0=_mm256_loadu_si256((const __m256i*)(wb+i)), w1=_mm256_loadu_si256((const __m256i*)(wb+i+16));
            __m256i e32=_mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_and_si256(_mm256_srli_epi16(w0,7),mff),_mm256_and_si256(_mm256_srli_epi16(w1,7),mff)),0xD8);
            __m256i s32=_mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w0,8),m80),_mm256_and_si256(w0,m7f)),_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w1,8),m80),_mm256_and_si256(w1,m7f))),0xD8);
            _mm256_storeu_si256((__m256i*)(sm+i),s32); __m256i mt=_mm256_setzero_si256(), ac=_mm256_setzero_si256();
            for(int k=0;k<15;k++){ __m256i eq=_mm256_cmpeq_epi8(e32,vl[k]); mt=_mm256_or_si256(mt,eq); ac=_mm256_or_si256(ac,_mm256_and_si256(eq,_mm256_set1_epi8((char)k))); }
            __m256i cd=_mm256_or_si256(ac,_mm256_andnot_si256(mt,v15)); uint32_t em=(uint32_t)(~_mm256_movemask_epi8(mt));
            if(em){ uint8_t te[32]; _mm256_storeu_si256((__m256i*)te,e32); while(em){ int bit=__builtin_ctz(em); ex[ne].idx=(uint16_t)(i+bit); ex[ne].ev=te[bit]; ne++; em&=em-1; } }
            _mm_storeu_si128((__m128i*)(nib+(i>>1)), _mm_or_si128(_mm256_castsi256_si128(cd), _mm_slli_epi16(_mm256_extracti128_si256(cd,1),4)));
        }
        h->n_exc=ne; h->exc_off=(uint32_t)(sizeof(V7H)+V7_BLK/2+V7_BLK); h->total_bytes=h->exc_off+ne*(uint32_t)sizeof(V7E);
        fwrite(out,1,h->total_bytes,fo); cur+=h->total_bytes;
    }
    fseek(fo,20,SEEK_SET); fwrite(offs,8,nblk,fo); fclose(fo); free(w); free(out); free(offs); return 0;
}
