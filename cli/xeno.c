// xeno.c — CLI XENO-2765 : compression sans perte multi-format auto-routée ("XN27")
// Build : gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp cli/xeno.c -o bin/xeno -lm
// Usage :
//   xeno c <in> [out]   compresse (auto-detection du meilleur mode 0-5)
//   xeno d <in> [out]   decompresse un fichier .xn27
//   xeno t <file>       test aller-retour bit-exact + ratio + debits
//   xeno i <file.xn27>  info : mode utilise, tailles
#include "../core/xeno_core.h"

static uint8_t *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb"); if(!f){ fprintf(stderr,"xeno: impossible d'ouvrir %s\n",p); exit(1); }
    fseek(f,0,SEEK_END); long s=ftell(f); fseek(f,0,SEEK_SET);
    uint8_t *b=malloc(s?(size_t)s:1); if(fread(b,1,(size_t)s,f)!=(size_t)s){fprintf(stderr,"xeno: lecture courte\n");exit(1);}
    fclose(f); *n=(size_t)s; return b;
}
static void spit(const char *p, const uint8_t *b, size_t n) {
    FILE *f=fopen(p,"wb"); if(!f){ fprintf(stderr,"xeno: impossible d'ecrire %s\n",p); exit(1); }
    fwrite(b,1,n,f); fclose(f);
}
static const char *mode_name(uint8_t m){
    static const char *n[]={"store","smallalpha","int32-AR","image-RGB","bwt-lzp","float32-AR"};
    return m<6?n[m]:"?";
}

int main(int argc,char **argv){
    if(argc<3){ fprintf(stderr,
        "xeno — compression sans perte XENO-2765 (auto-routeur entropique)\n"
        "  xeno c <in> [out]    compresser\n"
        "  xeno d <in> [out]    decompresser (.xn27)\n"
        "  xeno t <file>        test bit-exact + stats\n"
        "  xeno i <file.xn27>   infos du flux\n"); return 1; }
    char cmd=argv[1][0]; size_t n; uint8_t *in=slurp(argv[2],&n);

    if(cmd=='c'||cmd=='t'){
        uint8_t *comp=malloc(n*2+4096+64); uint8_t mode=0;
        double t0=xeno_now_sec(); size_t cs=xeno_compress_auto(in,n,comp,&mode); double t1=xeno_now_sec();
        char def[512]; snprintf(def,sizeof def,"%s.xn27",argv[2]); const char *outp=argc>3?argv[3]:def;
        if(cmd=='c'){ spit(outp,comp,cs);
            printf("%s : %zu -> %zu o (%.2f%%) mode %u (%s) enc %.1f MiB/s -> %s\n",
                   argv[2],n,cs,100.0*cs/n,mode,mode_name(mode),(n/1048576.0)/(t1-t0),outp); }
        uint8_t *rec=malloc(n+64); double t2=xeno_now_sec(); xeno_decompress_auto(comp,cs,rec); double t3=xeno_now_sec();
        int ok=memcmp(in,rec,n)==0;
        printf("aller-retour : %s | dec %.1f MiB/s | ratio %.2fx\n", ok?"OK bit-exact":"FAIL",
               (n/1048576.0)/(t3-t2),(double)n/cs);
        if(!ok) return 2;
    } else if(cmd=='d'){
        if(n<9||memcmp(in,"XN27",4)!=0){ fprintf(stderr,"xeno: %s n'est pas un flux XN27\n",argv[2]); return 1; }
        uint32_t on; memcpy(&on,in+5,4);
        uint8_t *out=malloc(on+64); xeno_decompress_auto(in,n,out);
        char def[512]; snprintf(def,sizeof def,argc>3?"%s":"%.*s",argc>3?999:((int)strlen(argv[2])-5),argc>3?argv[3]:argv[2]);
        const char *outp=argc>3?argv[3]:def; spit(outp,out,on);
        printf("%s : %zu -> %u o (mode %u, %s) -> %s\n",argv[2],n,on,in[4],mode_name(in[4]),outp);
    } else if(cmd=='i'){
        if(n<9||memcmp(in,"XN27",4)!=0){ fprintf(stderr,"xeno: pas un flux XN27\n"); return 1; }
        uint32_t on; memcpy(&on,in+5,4);
        printf("flux XN27 : %zu o compresse, %u o original (%.2f%%), mode %u (%s)\n",
               n,on,100.0*n/on,in[4],mode_name(in[4]));
    } else { fprintf(stderr,"commande inconnue '%s'\n",argv[1]); return 1; }
    return 0;
}
