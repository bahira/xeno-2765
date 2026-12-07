/* Scalar, bounds-checked XV7 decoder for WebAssembly. The block layout follows
 * core/xeno_cross.h; output is IEEE float32 bits corresponding to BF16. */
#include <stdint.h>
#include <stddef.h>
#define BLK 16384u
static uint32_t u32(const uint8_t *p) { return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24; }
static uint64_t u64(const uint8_t *p) { return (uint64_t)u32(p)|((uint64_t)u32(p+4)<<32); }
/* Returns number of values, or a negative error code. tier: 0 preview, 1/2 exact. */
__attribute__((visibility("default")))
int decode_xv7(const uint8_t *in, uint32_t len, uint32_t *out, uint32_t capacity, int tier) {
 if(len<20 || in[0]!='X'||in[1]!='V'||in[2]!='7'||in[3]!='!') return -1;
 uint64_t n64=u64(in+8); uint32_t blocks=u32(in+16);
 if(n64>capacity || n64>0x7fffffffu || blocks != (n64+BLK-1)/BLK || (uint64_t)20+8ull*blocks>len) return -2;
 uint32_t n=(uint32_t)n64, data=20+8*blocks;
 for(uint32_t b=0;b<blocks;b++) {
  uint64_t offset=u64(in+20+8*b), end=(b+1<blocks)?u64(in+28+8*b):(uint64_t)(len-data);
  if(offset>end || end>len-data || end-offset<28+BLK/2+BLK) return -3;
  const uint8_t *p=in+data+(uint32_t)offset, *nib=p+28, *sm=nib+BLK/2;
  uint32_t count=n-b*BLK; if(count>BLK) count=BLK;
  uint32_t ne=u32(p+16), eo=u32(p+20);
  if(eo<28+BLK/2+BLK || (uint64_t)eo+3ull*ne>end-offset) return -4;
  for(uint32_t i=0;i<count;i++) {
   uint8_t v=nib[(i/32)*16+(i%16)]; uint32_t code=(i%32<16)?v&15:v>>4;
   uint32_t m=sm[i], e=code<15?p[code]:0;
   out[b*BLK+i]=((m&128)<<24)|(e<<23)|((m&127)<<16);
  }
  if(tier) for(uint32_t k=0;k<ne;k++) {
   const uint8_t *e=p+eo+3*k; uint32_t i=e[0]|((uint32_t)e[1]<<8);
   if(i<count) {uint32_t m=sm[i]; out[b*BLK+i]=((m&128)<<24)|((uint32_t)e[2]<<23)|((m&127)<<16);}
  }
 }
 return (int)n;
}

/* Fused dot product: reconstruct one value at a time in registers, without
 * allocating an expanded tensor. The deterministic input vector is
 * ((index % 17) - 8) / 8. Returns NaN on malformed input. */
static double invalid(void) { union { uint64_t u; double d; } x = {0x7ff8000000000000ull}; return x.d; }
static float from_bits(uint32_t v) { union { uint32_t u; float f; } x; x.u=v; return x.f; }
__attribute__((visibility("default")))
double dot_xv7(const uint8_t *in, uint32_t len) {
 if(len<20 || in[0]!='X'||in[1]!='V'||in[2]!='7'||in[3]!='!') return invalid();
 uint64_t n64=u64(in+8); uint32_t blocks=u32(in+16);
 if(n64>0x7fffffffu || blocks != (n64+BLK-1)/BLK || (uint64_t)20+8ull*blocks>len) return invalid();
 uint32_t n=(uint32_t)n64, data=20+8*blocks; double sum=0;
 for(uint32_t b=0;b<blocks;b++) {
  uint64_t offset=u64(in+20+8*b), end=(b+1<blocks)?u64(in+28+8*b):(uint64_t)(len-data);
  if(offset>end || end>len-data || end-offset<28+BLK/2+BLK) return invalid();
  const uint8_t *p=in+data+(uint32_t)offset, *nib=p+28, *sm=nib+BLK/2;
  uint32_t count=n-b*BLK; if(count>BLK) count=BLK;
  uint32_t ne=u32(p+16), eo=u32(p+20);
  if(eo<28+BLK/2+BLK || (uint64_t)eo+3ull*ne>end-offset) return invalid();
  for(uint32_t i=0;i<count;i++) {
   uint8_t v=nib[(i/32)*16+(i%16)]; uint32_t code=(i%32<16)?v&15:v>>4;
   uint32_t m=sm[i], e=code<15?p[code]:0;
   float f=from_bits(((m&128)<<24)|(e<<23)|((m&127)<<16));
   int weight=(int)((b*BLK+i)%17)-8; sum+=(double)f*(double)weight/8.0;
  }
  /* Exception corrections replace the base value reconstructed above. */
  for(uint32_t k=0;k<ne;k++) {
   const uint8_t *e=p+eo+3*k; uint32_t i=e[0]|((uint32_t)e[1]<<8);
   if(i<count) {
    uint32_t m=sm[i]; uint8_t v=nib[(i/32)*16+(i%16)]; uint32_t code=(i%32<16)?v&15:v>>4;
    uint32_t base=code<15?p[code]:0, sign=(m&128)<<24, mant=(m&127)<<16;
    float old=from_bits(sign|(base<<23)|mant), actual=from_bits(sign|((uint32_t)e[2]<<23)|mant);
    int weight=(int)((b*BLK+i)%17)-8; sum+=((double)actual-(double)old)*(double)weight/8.0;
   }
  }
 }
 return sum;
}
