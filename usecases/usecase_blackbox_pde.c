#include "xeno_core.h"

int main(void) {
    // 1. XENO-Blackbox (64 paquets multi-capteurs: IMU f32, encodeurs i32, RGB 64x64, JSON)
    size_t tr=0, tx=0; double te=0, td=0; uint32_t mh[6]={0};
    for(int pkt=0;pkt<64;pkt++){
        int kd=pkt%4; size_t N=0; uint8_t *buf=malloc(16384);
        if(kd==0){ N=12000; float *p=(float*)buf; for(int i=0;i<3000;i++) p[i]=9.81f*sinf(0.05f*i+pkt)+0.5f*cosf(0.11f*i); }
        else if(kd==1){ N=8000; int32_t *p=(int32_t*)buf; for(int i=0;i<2000;i++) p[i]=(int32_t)(5000*sin(0.04*i+pkt))+(i*3); }
        else if(kd==2){ N=12288; for(int y=0;y<64;y++) for(int x=0;x<64;x++){ uint8_t G=(uint8_t)(128+60*sin(0.1*x+pkt)*cos(0.1*y)); buf[3*(y*64+x)]=G+15; buf[3*(y*64+x)+1]=G; buf[3*(y*64+x)+2]=G-10; } }
        else { size_t pos=0; int sq=pkt*100; while(pos<9800){ pos+=(size_t)snprintf((char*)buf+pos,16384-pos,"{\"t\":%d,\"alt\":%.2f,\"bat\":98.4,\"status\":\"NOMINAL\"}\n",sq,120.5+(sq%10)*0.1); sq++; } N=pos; }
        uint8_t *comp=malloc(N*2+4096), *rec=malloc(N), m=0;
        double t0=xeno_now_sec(); size_t csz=xeno_compress_auto(buf,N,comp,&m); double t1=xeno_now_sec();
        xeno_decompress_auto(comp,csz,rec); double t2=xeno_now_sec();
        if(memcmp(buf,rec,N)!=0){ printf("FAIL pkt=%d\n",pkt); return 1; }
        tr+=N; tx+=csz; te+=(t1-t0); td+=(t2-t1); mh[m]++; free(buf); free(comp); free(rec);
    }
    printf("XENO-Blackbox: %zu->%zu B (%.2f%%, %.2f%% saved) | Enc=%.1f MiB/s Dec=%.1f MiB/s\n",
           tr, tx, 100.0*tx/tr, 100.0*(1.0-(double)tx/tr), (tr/1048576.0)/te, (tr/1048576.0)/td);

    // 2. XENO-PDE (256x256x32 Float32 Wave Simulation = 8 MiB)
    const size_t T=32, H=256, W=256, N=T*H*W, NB=N*4;
    float *orig=aligned_alloc(64,NB), *rec=aligned_alloc(64,NB);
    float *u0=calloc(H*W,4), *u1=calloc(H*W,4), *un=calloc(H*W,4);
    for(size_t y=0;y<H;y++) for(size_t x=0;x<W;x++){
        float d2=(float)((x-90)*(x-90)+(y-110)*(y-110));
        u1[y*W+x]=expf(-d2/180.0f); u0[y*W+x]=u1[y*W+x];
    }
    uint64_t rng=77;
    for(size_t t=0;t<T;t++){
        memcpy(orig+t*H*W, u1, H*W*4);
        for(size_t y=0;y<H;y++) for(size_t x=0;x<W;x++){
            float l = u1[((y+1)%H)*W+x] + u1[((y+H-1)%H)*W+x] + u1[y*W+(x+1)%W] + u1[y*W+(x+W-1)%W] - 4.0f*u1[y*W+x];
            rng=rng*6364136223846793005ULL+1; float nz=((int64_t)(rng>>54)-512)*1e-8f;
            un[y*W+x] = 2.0f*u1[y*W+x] - u0[y*W+x] + 0.22f*l + nz;
        }
        memcpy(u0,u1,H*W*4); memcpy(u1,un,H*W*4);
    }
    uint8_t *ln[4]; for(int p=0;p<4;p++) ln[p]=malloc(N); uint8_t *comp=malloc(NB*2), *sc=malloc(N*2);
    double t0=xeno_now_sec();
    for(size_t t=0;t<T;t++) for(size_t y=0;y<H;y++) for(size_t x=0;x<W;x++){
        size_t i=t*H*W+y*W+x; float pd=(t>=2)?(2.0f*orig[(t-1)*H*W+y*W+x]-orig[(t-2)*H*W+y*W+x]):(t==1?orig[y*W+x]:(x>0?orig[i-1]:0.0f));
        uint32_t zz=xeno_zigzag32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_to_u32(orig[i]))-(uint32_t)xeno_phi_f32(xeno_f32_to_u32(pd))));
        ln[0][i]=zz&0xFF; ln[1][i]=(zz>>8)&0xFF; ln[2][i]=(zz>>16)&0xFF; ln[3][i]=(zz>>24)&0xFF;
    }
    uint32_t psz[4]; size_t pos=16; for(int p=0;p<4;p++){ psz[p]=(uint32_t)xeno_tans10_comp(ln[p],N,comp+pos,sc); pos+=psz[p]; }
    memcpy(comp,psz,16); memset(comp+pos,0,16); double t1=xeno_now_sec();

    uint32_t dpsz[4]; memcpy(dpsz,comp,16); size_t dp=16;
    for(int p=0;p<4;p++){ xeno_tans10_decomp(comp+dp,N,ln[p]); dp+=dpsz[p]; }
    for(size_t t=0;t<T;t++) for(size_t y=0;y<H;y++) for(size_t x=0;x<W;x++){
        size_t i=t*H*W+y*W+x; float pd=(t>=2)?(2.0f*rec[(t-1)*H*W+y*W+x]-rec[(t-2)*H*W+y*W+x]):(t==1?rec[y*W+x]:(x>0?rec[i-1]:0.0f));
        uint32_t zz=(uint32_t)ln[0][i]|((uint32_t)ln[1][i]<<8)|((uint32_t)ln[2][i]<<16)|((uint32_t)ln[3][i]<<24);
        rec[i]=xeno_u32_to_f32(xeno_inv_phi_f32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_to_u32(pd))+(uint32_t)xeno_unzigzag32(zz))));
    }
    double t2=xeno_now_sec();
    printf("XENO-PDE (8 MiB): %zu B (%.2f%%) | memcmp=%s | Enc=%.1f MiB/s Dec=%.1f MiB/s\n",
           pos, 100.0*pos/NB, memcmp(orig,rec,NB)==0?"OK":"FAIL", (NB/1048576.0)/(t1-t0), (NB/1048576.0)/(t2-t1));
    return 0;
}
