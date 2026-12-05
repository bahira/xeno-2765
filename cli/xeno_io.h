// xeno_io.h - helpers fichier partages par la CLI et le routeur BF16.
#ifndef XENO_CLI_IO_H
#define XENO_CLI_IO_H
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline uint8_t *slurp(const char *p, uint64_t *n) {
    FILE *f = fopen(p, "rb"); if(!f){ fprintf(stderr,"xeno: impossible d'ouvrir %s\n",p); exit(1); }
#ifdef _WIN32
    _fseeki64(f,0,SEEK_END); long long s=_ftelli64(f); _fseeki64(f,0,SEEK_SET);
#else
    fseek(f,0,SEEK_END); long long s=ftell(f); rewind(f);
#endif
    if(s<0){ fprintf(stderr,"xeno: taille illisible %s\n",p); exit(1); }
    uint8_t *b=malloc(s?(size_t)s:1); if(fread(b,1,(size_t)s,f)!=(size_t)s){fprintf(stderr,"xeno: lecture courte\n");exit(1);}
    fclose(f); *n=(uint64_t)s; return b;
}
static inline void spit(const char *p, const uint8_t *b, uint64_t n) {
    FILE *f=fopen(p,"wb"); if(!f){ fprintf(stderr,"xeno: impossible d'ecrire %s\n",p); exit(1); }
    fwrite(b,1,(size_t)n,f); fclose(f);
}

#endif
