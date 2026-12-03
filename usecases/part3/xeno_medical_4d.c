// xeno_medical_4d.c - tiled 8x16x16 uint16 volume codec with O(1) random-tile access (DICOM/CT/MRI).
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

#define M4D_TILE (8*16*16)

size_t xeno_med4d_enc_tile(const uint16_t *vol, size_t tz, size_t ty, size_t tx, size_t Z, size_t Y, size_t X, uint8_t *out, uint8_t *wk) {
    (void)Z; uint8_t *lo=wk, *hi=wk+M4D_TILE, *sc=wk+2*M4D_TILE; size_t idx=0;
    for(size_t dz=0;dz<8;dz++) for(size_t dy=0;dy<16;dy++) for(size_t dx=0;dx<16;dx++){
        size_t z=tz+dz, y=ty+dy, x=tx+dx; uint16_t v=vol[(z*Y+y)*X+x];
        int32_t a=(dx>0)?vol[(z*Y+y)*X+x-1]:0, b=(dy>0)?vol[(z*Y+y-1)*X+x]:a, c=(dz>0)?vol[((z-1)*Y+y)*X+x]:a;
        uint16_t zz=xeno_zz16((int16_t)((int32_t)v - ((a+b+c+1)/3)));
        lo[idx]=zz&0xFF; hi[idx]=zz>>8; idx++;
    }
    uint32_t s1=(uint32_t)xeno_tans11_comp(lo,M4D_TILE,out+8,sc), s2=(uint32_t)xeno_tans11_comp(hi,M4D_TILE,out+8+s1,sc);
    memcpy(out,&s1,4); memcpy(out+4,&s2,4); return 8+s1+s2;
}

void xeno_med4d_dec_tile(const uint8_t *in, uint16_t *tile_out, uint8_t *wk) {
    uint32_t s1,s2; memcpy(&s1,in,4); memcpy(&s2,in+4,4); uint8_t *lo=wk, *hi=wk+M4D_TILE;
    xeno_tans11_decomp(in+8,M4D_TILE,lo); xeno_tans11_decomp(in+8+s1,M4D_TILE,hi); size_t idx=0;
    for(size_t dz=0;dz<8;dz++) for(size_t dy=0;dy<16;dy++) for(size_t dx=0;dx<16;dx++){
        int32_t a=(dx>0)?tile_out[(dz*16+dy)*16+dx-1]:0, b=(dy>0)?tile_out[(dz*16+dy-1)*16+dx]:a, c=(dz>0)?tile_out[((dz-1)*16+dy)*16+dx]:a;
        uint16_t zz=(uint16_t)lo[idx]|((uint16_t)hi[idx]<<8);
        tile_out[idx++]=(uint16_t)(((a+b+c+1)/3)+xeno_unzz16(zz));
    }
}

int main(void) {
    const size_t Z=32,Y=64,X=64,TOT=Z*Y*X; uint16_t *vol=malloc(TOT*2); uint64_t rng=555;
    for(size_t z=0;z<Z;z++) for(size_t y=0;y<Y;y++) for(size_t x=0;x<X;x++){
        rng=rng*6364136223846793005ULL+1; double d=sqrt((double)(z-16)*(z-16)+(y-32)*(y-32)+(x-32)*(x-32));
        vol[(z*Y+y)*X+x]=(uint16_t)fmax(0, 2000*exp(-d*d/180.0)+500+((int)(rng>>61)-3));
    }
    uint8_t *comp=malloc(M4D_TILE*4), *wk=malloc(M4D_TILE*8); size_t tot_c=0;
    for(size_t tz=0;tz<Z;tz+=8) for(size_t ty=0;ty<Y;ty+=16) for(size_t tx=0;tx<X;tx+=16)
        tot_c+=xeno_med4d_enc_tile(vol,tz,ty,tx,Z,Y,X,comp,wk);
    xeno_med4d_enc_tile(vol,8,16,32,Z,Y,X,comp,wk);
    uint16_t tile_rec[M4D_TILE]; xeno_med4d_dec_tile(comp,tile_rec,wk);
    int ok=1; for(size_t dz=0;dz<8;dz++) for(size_t dy=0;dy<16;dy++) for(size_t dx=0;dx<16;dx++)
        if(vol[((8+dz)*Y+(16+dy))*X+(32+dx)]!=tile_rec[(dz*16+dy)*16+dx]) ok=0;
    printf("[Medical-4D Random-Tile] memcmp=%s | %.2f%% (%zu B)\n", ok?"OK":"FAIL", 100.0*tot_c/(TOT*2), tot_c);
    return 0;
}
