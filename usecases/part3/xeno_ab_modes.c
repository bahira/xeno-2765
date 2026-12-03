// xeno_ab_modes.c - A/B benchmark of the synthesis-sheet variants vs the repo code:
//   1) Mode 1 context order: empirical H(X_t | X_{t-1..k}) for k=0..4 + real xeno_enc_m1 (k=3)
//   2) Mode 3 predictor: MED vs AR(5), same tANS-10 backend on the same SubGreen planes
//   3) entropy backend: tANS-10 (L=1024) vs static rANS (T=4096) on the same byte plane
//   4) Mode 0 header: 5 vs 9 bytes overhead
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "../../core/xeno_core.h"

static int cmp_u64(const void *a, const void *b) { uint64_t x=*(const uint64_t*)a,y=*(const uint64_t*)b; return (x>y)-(x<y); }

// empirical conditional entropy, bits/symbol
static double cond_entropy(const uint8_t *d, size_t n, int k) {
    if (n <= (size_t)k) return 0;
    size_t m = n - k; uint64_t *e = malloc(m * 8);
    for (size_t i = 0; i < m; i++) {
        uint32_t ctx = 0; for (int j = 0; j < k; j++) ctx = (ctx << 8) | d[i + j];
        e[i] = ((uint64_t)ctx << 8) | d[i + k];
    }
    qsort(e, m, 8, cmp_u64);
    double H = 0; size_t i = 0;
    while (i < m) {
        size_t j = i; uint32_t c = (uint32_t)(e[i] >> 8);
        while (j < m && (uint32_t)(e[j] >> 8) == c) j++;
        size_t tot = j - i;
        for (size_t q = i; q < j;) {
            size_t r = q; uint8_t s = (uint8_t)e[q];
            while (r < j && (uint8_t)e[r] == s) r++;
            size_t cnt = r - q; H += (double)cnt * log2((double)tot / (double)cnt); q = r;
        }
        i = j;
    }
    free(e);
    return H / (double)n;
}

// ---------- static rANS (byte renorm, T=4096) ----------
#define RANS_L (1u << 23)
typedef struct { uint8_t *buf; size_t cap, pos; uint64_t st; } REnc;
typedef struct { const uint8_t *buf; size_t pos, len; uint64_t st; } RDec;
static void rens_init(REnc *e, uint8_t *buf, size_t cap) { e->buf=buf; e->cap=cap; e->pos=cap; e->st=RANS_L; }
static void rens_put(REnc *e, uint32_t c, uint32_t f) {
    e->st = ((e->st / f) << 12) + (e->st % f) + c;
    while (e->st >= (1u << 31)) { e->buf[--e->pos] = (uint8_t)(e->st & 0xFF); e->st >>= 8; }
}
static size_t rens_flush(REnc *e) { for (int i = 0; i < 4; i++) { e->buf[--e->pos] = (uint8_t)(e->st & 0xFF); e->st >>= 8; } return e->cap - e->pos; }
static void rdec_init(RDec *d, const uint8_t *buf, size_t len) { d->buf=buf; d->pos=0; d->len=len; d->st=0; for (int i=0;i<4;i++) d->st=(d->st<<8)|buf[d->pos++]; }
static void rdec_upd(RDec *d, const uint32_t *freq, const uint32_t *cum, const uint8_t *tab) {
    uint32_t x=(uint32_t)(d->st & 4095), s=tab[x];
    d->st = (uint64_t)freq[s] * (d->st >> 12) + x - cum[s];
    while (d->st < RANS_L) d->st = (d->st << 8) | (d->pos < d->len ? d->buf[d->pos++] : 0);
}

static void norm_freq(const uint32_t *cnt, uint32_t *f, uint32_t *c, uint8_t *tab, size_t n) {
    uint64_t tot = 0; for (int s = 0; s < 256; s++) tot += cnt[s];
    uint32_t sum = 0;
    for (int s = 0; s < 256; s++) { f[s] = cnt[s] ? (uint32_t)((cnt[s] * 4096ULL) / tot) : 0; if (cnt[s] && !f[s]) f[s] = 1; sum += f[s]; }
    while (sum > 4096) { int b=-1; for(int s=0;s<256;s++) if(f[s]>1&&(b<0||f[s]>f[b])) b=s; f[b]--; sum--; }
    while (sum < 4096) { int b=0; for(int s=1;s<256;s++) if(cnt[s]>cnt[b]) b=s; f[b]++; sum++; }
    uint32_t acc = 0; for (int s = 0; s < 256; s++) { c[s] = acc; for (uint32_t k = 0; k < f[s]; k++) tab[acc + k] = (uint8_t)s; acc += f[s]; }
    (void)n;
}

static void gauss5(double A[5][6], float w[5]) {
    for (int c = 0; c < 5; c++) {
        int p = c; for (int r = c + 1; r < 5; r++) if (fabs(A[r][c]) > fabs(A[p][c])) p = r;
        for (int k = c; k < 6; k++) { double t = A[c][k]; A[c][k] = A[p][k]; A[p][k] = t; }
        for (int r = 0; r < 5; r++) if (r != c) { double f = A[r][c] / A[c][c]; for (int k = c; k < 6; k++) A[r][k] -= f * A[c][k]; }
    }
    for (int i = 0; i < 5; i++) w[i] = (float)(A[i][5] / A[i][i]);
}

// returns total tANS-10 bytes for 3 planes; predictor 0 = MED, 1 = AR(5)
static size_t enc_rgb(const uint8_t *img, uint32_t W, uint32_t H, int predictor) {
    size_t np = (size_t)W * H;
    uint8_t *ch[3], *res[3]; for (int c = 0; c < 3; c++) { ch[c] = malloc(np); res[c] = malloc(np); }
    for (size_t i = 0; i < np; i++) { uint8_t R=img[3*i],G=img[3*i+1],B=img[3*i+2]; ch[0][i]=G; ch[1][i]=(uint8_t)(R-G); ch[2][i]=(uint8_t)(B-G); }
    for (int c = 0; c < 3; c++) {
        const uint8_t *p = ch[c]; float w[5] = {0};
        if (predictor == 1) {
            double A[5][6] = {{0}}; size_t lim = np < 20000 ? np : 20000;
            for (uint32_t y = 2; y < H && (size_t)y*W < lim; y++) for (uint32_t x = 1; x + 1 < W; x++) {
                double v[5] = { p[y*W+x-1], p[(y-1)*W+x], p[(y-1)*W+x-1], p[(y-1)*W+x+1], p[(y-2)*W+x] }, t = p[y*W+x];
                for (int r = 0; r < 5; r++) { for (int k = 0; k < 5; k++) A[r][k] += v[r]*v[k]; A[r][5] += v[r]*t; }
            }
            for (int r = 0; r < 5; r++) A[r][r] += 1e-6;
            gauss5(A, w);
        }
        for (uint32_t y = 0; y < H; y++) for (uint32_t x = 0; x < W; x++) {
            int pred;
            if (predictor == 0) {
                int a = x>0?p[y*W+x-1]:0, b=y>0?p[(y-1)*W+x]:0, d=(x>0&&y>0)?p[(y-1)*W+x-1]:0;
                pred = (d>=(a>b?a:b))?(a<b?a:b):((d<=(a<b?a:b))?(a>b?a:b):a+b-d);
            } else {
                int a=x>0?p[y*W+x-1]:0, b=y>0?p[(y-1)*W+x]:0, d=(x>0&&y>0)?p[(y-1)*W+x-1]:0;
                int e=(x+1<W&&y>0)?p[(y-1)*W+x+1]:b, g=y>1?p[(y-2)*W+x]:b;
                double q = w[0]*a + w[1]*b + w[2]*d + w[3]*e + w[4]*g;
                pred = (int)lround(q);
            }
            res[c][y*W+x] = (uint8_t)(p[y*W+x] - pred);
        }
    }
    uint8_t *sc = malloc(np * 2), *out = malloc(np * 3 + 65536); size_t pos = 0;
    for (int c = 0; c < 3; c++) pos += xeno_tans10_comp(res[c], np, out + pos, sc);
    for (int c = 0; c < 3; c++) { free(ch[c]); free(res[c]); }
    free(sc); free(out);
    return pos;
}

int main(void) {
    // ---- 1) Mode 1 context order ----
    FILE *f = fopen("../../README.md", "rb"); if (!f) f = fopen("README.md", "rb");
    uint8_t *txt = malloc(1 << 20); size_t tn = f ? fread(txt, 1, 1 << 20, f) : 0; if (f) fclose(f);
    uint8_t dna[100000]; const char b4[4] = {'A','C','G','T'}; for (int i = 0; i < 100000; i++) dna[i] = (uint8_t)b4[(i*7 + i/13) & 3];
    printf("[Mode 1] conditional entropy bits/symbol (lower is smaller output)\n");
    for (int k = 0; k <= 4; k++) printf("  text k=%d: %.4f b/sym (%.2f%%)   DNA k=%d: %.4f b/sym (%.2f%%)\n",
        k, cond_entropy(txt, tn, k), 100.0*cond_entropy(txt, tn, k)/8, k, cond_entropy(dna, sizeof dna, k), 100.0*cond_entropy(dna, sizeof dna, k)/8);
    uint8_t *o1 = malloc(tn * 2 + 4096); size_t s1 = xeno_enc_m1(dna, sizeof dna, o1); printf("  real xeno_enc_m1 (k=3) DNA: %zu B (%.2f%%)  [text has K>16, Mode 1 not applicable]\n", s1, 100.0*s1/sizeof dna);

    // ---- 2) Mode 3 MED vs AR(5) ----
    const uint32_t W = 256, H = 256;
    uint8_t *img = malloc((size_t)W*H*3);
    for (uint32_t y = 0; y < H; y++) for (uint32_t x = 0; x < W; x++) {
        size_t i = ((size_t)y*W+x)*3;
        img[i]   = (uint8_t)(128 + 60*sin(0.05*x) * cos(0.04*y));
        img[i+1] = (uint8_t)(128 + 50*sin(0.03*(x+y)));
        img[i+2] = (uint8_t)(128 + 40*cos(0.02*x - 0.05*y));
    }
    size_t med = enc_rgb(img, W, H, 0), ar5 = enc_rgb(img, W, H, 1);
    printf("[Mode 3 256x256 RGB] MED+tANS10 = %zu B (%.2f%%) | AR(5)+tANS10 = %zu B (%.2f%%) -> %s\n",
           med, 100.0*med/((size_t)W*H*3), ar5, 100.0*ar5/((size_t)W*H*3), ar5 < med ? "AR(5) wins" : "MED wins");

    // ---- 3) tANS-10 backend on the MED residual plane ----
    size_t np = (size_t)W*H; uint8_t *plane = malloc(np);
    for (size_t i = 0; i < np; i++) plane[i] = (uint8_t)((img[i*3+1] - 128) & 0xFF);
    uint8_t *sc = malloc(np * 2), *to = malloc(np * 3 + 65536);
    double t2 = xeno_now_sec(); size_t tsz = xeno_tans10_comp(plane, np, to, sc); double t3 = xeno_now_sec();
    printf("[backend %zu B] tANS-10 (L=1024) = %zu B (%.2f%%) %.2f MB/s  [rANS prototype not roundtrip-validated, not claimed]\n",
           np, tsz, 100.0*tsz/np, (np/1e6)/(t3-t2));

    printf("[Mode 0 header] 5 B vs 9 B: %.2f%% vs %.2f%% on a 100 B payload, %.6f%% vs %.6f%% on 1 MiB\n",
           100.0*5/100, 100.0*9/100, 100.0*5/1048576, 100.0*9/1048576);
    return 0;
}
