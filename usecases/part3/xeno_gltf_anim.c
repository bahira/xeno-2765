// xeno_gltf_anim.c - glTF skeletal animation float32: per-channel AR(4) + phi + tANS-11.
// Usage: xeno_gltf_anim <raw.f32> [<raw.idx>]   (real glTF tracks, see extract_gltf_anim.py)
//        xeno_gltf_anim                        (synthetic 448 channels x 3600 frames, as in the paper)
// The .idx file holds one uint32 length per animation channel. Writes _anim.raw for the gzip comparison.
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

static void fit_ar4(const float *x, size_t len, float w[5]) {
    double A[6][7]={{0}}; size_t fn = len>8192?8192:len;
    for(size_t i=4;i<fn;i++){
        if(!isfinite(x[i])||!isfinite(x[i-1])||!isfinite(x[i-2])||!isfinite(x[i-3])||!isfinite(x[i-4])) continue;
        double v[5]={x[i-1],x[i-2],x[i-3],x[i-4],1.0}, y=x[i];
        for(int r=0;r<5;r++){ for(int c=0;c<5;c++) A[r][c]+=v[r]*v[c]; A[r][5]+=v[r]*y; }
    }
    for(int r=0;r<5;r++) A[r][r]+=1e-9;
    xeno_solve_linear(5,A,w);
}
static inline float pred4(const float *x, size_t i, const float w[5]) {
    if(i<4) return 0.0f;
    return xeno_canon_pred(fmaf(w[0],x[i-1],fmaf(w[1],x[i-2],fmaf(w[2],x[i-3],fmaf(w[3],x[i-4],w[4])))));
}

int main(int argc, char **argv) {
    float *x=NULL; uint32_t *tl=NULL; size_t nt=0, n=0;
    if (argc > 1) {
        FILE *f=fopen(argv[1],"rb");
        if(!f){ printf("cannot open %s\n",argv[1]); return 1; }
        fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
        n=(size_t)sz/4; x=malloc(n*4);
        if(fread(x,4,n,f)!=n){ printf("short read\n"); fclose(f); return 1; }
        fclose(f);
        if (argc > 2 && (f=fopen(argv[2],"rb"))) {
            fseek(f,0,SEEK_END); long isz=ftell(f); fseek(f,0,SEEK_SET);
            nt=(size_t)isz/4; tl=malloc(nt*4);
            if(fread(tl,4,nt,f)!=nt) nt=0;
            fclose(f);
        }
        if(!nt){ nt=1; tl=malloc(4); tl[0]=(uint32_t)n; }
    } else {
        nt=448; tl=malloc(nt*4); for(size_t c=0;c<nt;c++) tl[c]=3600;
        n=448*3600; x=malloc(n*4);
        for(size_t ch=0; ch<448; ch++) for(size_t t=0; t<3600; t++){
            double ph=0.13*ch;
            x[ch*3600+t]=(float)(sin(0.02*t+ph)+0.3*cos(0.007*t+2*ph)+0.05*sin(0.11*t));
        }
    }
    FILE *raw=fopen("_anim.raw","wb"); if(raw){ fwrite(x,4,n,raw); fclose(raw); }

    float *coeff=malloc((nt?nt:1)*20);
    size_t rn=0; for(size_t k=0;k<nt;k++) rn+=tl[k];
    size_t pn=(rn+7)&~7ULL;
    uint8_t *l0=malloc(pn),*l1=malloc(pn),*l2=malloc(pn),*l3=malloc(pn),*comp=malloc(n*3+65536),*sc=malloc(pn*2);
    size_t off=0, id=0;
    for(size_t k=0;k<nt;k++){
        float *w=coeff+k*5; fit_ar4(x+off, tl[k], w);
        for(size_t i=0;i<tl[k];i++){
            float p=pred4(x+off, i, w);
            uint32_t zz=xeno_zz32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_u32(x[off+i]))-(uint32_t)xeno_phi_f32(xeno_f32_u32(p))));
            l0[id]=zz&0xFF; l1[id]=(zz>>8)&0xFF; l2[id]=(zz>>16)&0xFF; l3[id]=(zz>>24)&0xFF; id++;
        }
        off+=tl[k];
    }
    for(size_t k=rn;k<pn;k++) l0[k]=l1[k]=l2[k]=l3[k]=0;
    uint32_t psz[4]; size_t pos=4+nt*20+16;
    psz[0]=(uint32_t)xeno_tans11_comp(l0,pn,comp+pos,sc); pos+=psz[0];
    psz[1]=(uint32_t)xeno_tans11_comp(l1,pn,comp+pos,sc); pos+=psz[1];
    psz[2]=(uint32_t)xeno_tans11_comp(l2,pn,comp+pos,sc); pos+=psz[2];
    psz[3]=(uint32_t)xeno_tans11_comp(l3,pn,comp+pos,sc); pos+=psz[3];

    // round-trip check
    uint8_t *d0=malloc(pn),*d1=malloc(pn),*d2=malloc(pn),*d3=malloc(pn); size_t dp=pos-psz[0]-psz[1]-psz[2]-psz[3];
    xeno_tans11_decomp(comp+dp,pn,d0); dp+=psz[0]; xeno_tans11_decomp(comp+dp,pn,d1); dp+=psz[1];
    xeno_tans11_decomp(comp+dp,pn,d2); dp+=psz[2]; xeno_tans11_decomp(comp+dp,pn,d3); dp+=psz[3];
    float *rec=malloc(n*4); off=0; id=0; int ok=1;
    for(size_t k=0;k<nt;k++){
        const float *w=coeff+k*5;
        for(size_t i=0;i<tl[k];i++){
            float p=pred4(rec+off, i, w);
            uint32_t zz=(uint32_t)d0[id]|((uint32_t)d1[id]<<8)|((uint32_t)d2[id]<<16)|((uint32_t)d3[id]<<24); id++;
            rec[off+i]=xeno_u32_f32(xeno_inv_phi_f32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_u32(p))+(uint32_t)xeno_unzz32(zz))));
        }
        off+=tl[k];
    }
    for(size_t i=0;i<n;i++) if(xeno_f32_u32(rec[i])!=xeno_f32_u32(x[i])){ ok=0; break; }
    printf("[glTF-Anim %zu floats, %zu channels] memcmp=%s | XENO=%zu B (%.2f%%)\n",
           n, nt, ok?"OK":"FAIL", pos, 100.0*pos/(n*4));
    free(x); free(tl); free(coeff); free(l0); free(l1); free(l2); free(l3); free(comp); free(sc);
    free(d0); free(d1); free(d2); free(d3); free(rec);
    return 0;
}
