// coprime_cipher_stego.c - EXTERNAL reference source, not built in this repo.
// #1 Coprime-Cipher & Stego: secret tANS spread delta (odd, coprime with 2048)
// as a key, plus a 62-byte message hidden in the LSB of BF16 mantissas.
// Requires a tANS with a parameterizable delta_k (the repo engine uses a fixed one).
// From the Linux 8-core run; see external/README.md.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>

static inline uint64_t xorshift64(uint64_t *s) { uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; return *s=x; }
static inline float rand_normal(uint64_t *s, float std) {
    double u1=((xorshift64(s)>>11)+0.5)*(1.0/9007199254740992.0), u2=((xorshift64(s)>>11)+0.5)*(1.0/9007199254740992.0);
    return (float)(std*sqrt(-2.0*log(u1))*cos(2.0*M_PI*u2));
}
static inline uint16_t f2b(float f){ uint32_t u; memcpy(&u,&f,4); u+=0x7FFFu+((u>>16)&1u); return (uint16_t)(u>>16); }
static inline float b2f(uint16_t b){ uint32_t u=(uint32_t)b<<16; float f; memcpy(&f,&u,4); return f; }

#define TLOG 11
#define T_L (1 << TLOG)

typedef struct {
    uint32_t dec_table[T_L];
    uint16_t enc_table[T_L];
    uint16_t Fs[256], cum[256];
    uint8_t sym_nb[256];
} TANSModel;

static void tans_build_delta(TANSModel *m, const uint64_t cnt[256], size_t len, uint32_t delta_k) {
    uint32_t sum = 0; int max_s = 0;
    for (int s = 0; s < 256; s++) {
        if (cnt[s] > 0) {
            uint32_t f = (uint32_t)((cnt[s] * T_L + len / 2) / len);
            if (!f) f = 1;
            m->Fs[s] = (uint16_t)f; sum += f;
            if (cnt[s] > cnt[max_s]) max_s = s;
        } else m->Fs[s] = 0;
    }
    while (sum > T_L) { int b=-1; for(int s=0;s<256;s++) if(m->Fs[s]>1 && (b<0||m->Fs[s]>m->Fs[b]))b=s; m->Fs[b]--; sum--; }
    while (sum < T_L) { m->Fs[max_s]++; sum++; }

    uint16_t sym_table[T_L]; uint32_t pos = 0;
    for (int s = 0; s < 256; s++)
        for (int k = 0; k < m->Fs[s]; k++) { sym_table[pos] = (uint16_t)s; pos = (pos + delta_k) & (T_L - 1); }

    uint16_t cur = 0, next_sub[256];
    for (int s = 0; s < 256; s++) {
        m->cum[s] = cur; cur += m->Fs[s]; next_sub[s] = m->Fs[s];
        m->sym_nb[s] = m->Fs[s] ? (uint8_t)(TLOG - (31 - __builtin_clz(m->Fs[s]))) : 0;
    }
    for (int i = 0; i < T_L; i++) {
        uint8_t s = (uint8_t)sym_table[i]; uint32_t sub = next_sub[s]++;
        m->enc_table[m->cum[s] + (sub - m->Fs[s])] = (uint16_t)i;
        uint32_t nb = (uint32_t)(TLOG - (31 - __builtin_clz(sub)));
        m->dec_table[i] = (((sub << nb) - T_L) << 20) | (nb << 16) | s;
    }
}

static size_t tans_enc(const TANSModel *m, const uint8_t *src, size_t n_pad, uint8_t *out, uint8_t *rev, uint32_t *ibp) {
    uint32_t st[5] = {T_L, T_L, T_L, T_L, T_L}; uint64_t bbuf = 0; int bcnt = 0; size_t rp = 0;
    for (size_t i = n_pad; i >= 5; i -= 5) {
        for (int w = 4; w >= 0; w--) {
            uint8_t s = src[i - 5 + w]; uint32_t x = st[w], nb = m->sym_nb[s];
            if ((x >> nb) < m->Fs[s]) nb--;
            bbuf = (bbuf << nb) | (x & ((1u << nb) - 1)); bcnt += (int)nb;
            while (bcnt >= 8) { bcnt -= 8; rev[rp++] = (uint8_t)((bbuf >> bcnt) & 0xFF); }
            st[w] = T_L + m->enc_table[m->cum[s] + ((x >> nb) - m->Fs[s])];
        }
    }
    for (int w = 4; w >= 0; w--) { bbuf = (bbuf << TLOG) | (st[w] - T_L); bcnt += TLOG; while (bcnt >= 8) { bcnt -= 8; rev[rp++] = (uint8_t)((bbuf >> bcnt) & 0xFF); } }
    size_t sl = 0; *ibp = (uint32_t)((8 - bcnt) & 7);
    if (bcnt > 0) out[sl++] = (uint8_t)((bbuf & ((1u << bcnt) - 1)) << (8 - bcnt));
    for (size_t j = rp; j > 0; j--) out[sl++] = rev[j - 1];
    memset(out + sl, 0, 16); return sl;
}

static void tans_dec(const TANSModel *m, const uint8_t *stream, uint32_t ibp, uint8_t *dst, size_t n_pad) {
    size_t bp = 0; uint32_t bpos = ibp; uint64_t win; memcpy(&win, stream, 8);
    uint32_t st[5];
    for (int w = 0; w < 5; w++) { st[w] = (uint32_t)_bzhi_u64(win >> bpos, TLOG); bpos += TLOG; bp += bpos >> 3; bpos &= 7; memcpy(&win, stream + bp, 8); }
    const uint32_t *dt = m->dec_table;
    for (size_t i = 0; i < n_pad; i += 5) {
        memcpy(&win, stream + bp, 8); uint64_t sh = win >> bpos; uint32_t tb = 0;
        uint32_t e0=dt[st[0]]; dst[i+0]=(uint8_t)e0; uint32_t n0=(e0>>16)&0xF; st[0]=(e0>>20)+(uint32_t)_bzhi_u64(sh, n0); tb+=n0;
        uint32_t e1=dt[st[1]]; dst[i+1]=(uint8_t)e1; uint32_t n1=(e1>>16)&0xF; st[1]=(e1>>20)+(uint32_t)_bzhi_u64(sh>>tb, n1); tb+=n1;
        uint32_t e2=dt[st[2]]; dst[i+2]=(uint8_t)e2; uint32_t n2=(e2>>16)&0xF; st[2]=(e2>>20)+(uint32_t)_bzhi_u64(sh>>tb, n2); tb+=n2;
        uint32_t e3=dt[st[3]]; dst[i+3]=(uint8_t)e3; uint32_t n3=(e3>>16)&0xF; st[3]=(e3>>20)+(uint32_t)_bzhi_u64(sh>>tb, n3); tb+=n3;
        uint32_t e4=dt[st[4]]; dst[i+4]=(uint8_t)e4; uint32_t n4=(e4>>16)&0xF; st[4]=(e4>>20)+(uint32_t)_bzhi_u64(sh>>tb, n4); tb+=n4;
        bpos += tb; bp += bpos >> 3; bpos &= 7;
    }
}

static double shannon_entropy(const uint8_t *buf, size_t n) {
    uint64_t cnt[256] = {0}; for (size_t i=0; i<n; i++) cnt[buf[i]]++;
    double H = 0.0;
    for (int i=0; i<256; i++) if (cnt[i]) { double p = (double)cnt[i]/n; H -= p*log2(p); }
    return H;
}

static void test_coprime_cipher_and_stego(void) {
    const size_t N = 50000;
    uint16_t *W = malloc(N * 2);
    uint64_t seed = 0xCAFE0000DEAD1111ULL;
    for (size_t i = 0; i < N; i++) W[i] = f2b(rand_normal(&seed, 0.02f));

    const char *secret_msg = "XENO-SENTINEL-STEGO-AUTHENTICATED-PAYLOAD-2026-ZERO-LOSS-MODEL!";
    size_t msg_len = strlen(secret_msg);
    uint16_t *W_stego = malloc(N * 2);
    memcpy(W_stego, W, N * 2);
    for (size_t b = 0; b < msg_len * 8; b++) {
        uint8_t bit = (uint8_t)((secret_msg[b >> 3] >> (b & 7)) & 1);
        W_stego[b] = (uint16_t)((W_stego[b] & 0xFFFEu) | bit);
    }
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < N; i++) {
        float a = b2f(W[i]), b = b2f(W_stego[i]);
        dot += a * b; na += a * a; nb += b * b;
    }
    double stego_cos = dot / (sqrt(na) * sqrt(nb));

    uint8_t *p_exp = malloc(N), *p_rec_ok = malloc(N), *p_rec_bad = malloc(N);
    for (size_t i = 0; i < N; i++) p_exp[i] = (uint8_t)((W_stego[i] >> 7) & 0xFF);
    uint64_t cnt[256] = {0}; for (size_t i = 0; i < N; i++) cnt[p_exp[i]]++;

    uint32_t secret_delta = 1397; // odd -> gcd(1397, 2048) == 1
    uint32_t wrong_delta  = 1399;
    TANSModel m_ok, m_bad;
    tans_build_delta(&m_ok, cnt, N, secret_delta);
    tans_build_delta(&m_bad, cnt, N, wrong_delta);

    uint8_t *cipher = malloc(N * 2), *scr = malloc(N * 2);
    uint32_t ibp = 0;
    size_t clen = tans_enc(&m_ok, p_exp, N, cipher, scr, &ibp);
    double H_cipher = shannon_entropy(cipher, clen);

    tans_dec(&m_ok,  cipher, ibp, p_rec_ok,  N);
    tans_dec(&m_bad, cipher, ibp, p_rec_bad, N);

    char rec_msg[128] = {0};
    for (size_t b = 0; b < msg_len * 8; b++) {
        uint8_t bit = (uint8_t)(W_stego[b] & 1u);
        rec_msg[b >> 3] |= (char)(bit << (b & 7));
    }

    int ok_key = (memcmp(p_exp, p_rec_ok, N) == 0);
    double H_wrong_dec = shannon_entropy(p_rec_bad, N);
    size_t match_bytes = 0;
    for (size_t i = 0; i < N; i++) if (p_exp[i] == p_rec_bad[i]) match_bytes++;

    printf("[#1 Coprime-Cipher & Stego] CipherH=%.4f b/B (%.2f%%) | CorrectKey(d=%u): memcmp=%s | WrongKey(d=%u): byte_match=%.2f%%, H=%.2f b/B | StegoCos=%.8f, MsgMatch=%s\n",
           H_cipher, 100.0 * clen / N, secret_delta, ok_key ? "OK (0)" : "FAIL",
           wrong_delta, 100.0 * match_bytes / N, H_wrong_dec, stego_cos,
           strcmp(secret_msg, rec_msg) == 0 ? "100% EXACT" : "FAIL");

    free(W); free(W_stego); free(p_exp); free(p_rec_ok); free(p_rec_bad); free(cipher); free(scr);
}

int main(void) { test_coprime_cipher_and_stego(); return 0; }
