// xeno_av_check.c - reproduces the audio/video claims of the synthesis sheet:
//   float32 audio chord -> Mode 5, PCM16 -> Mode 2, 720p RGB24 frames -> Mode 3.
// Writes the raw payloads (_audio.f32, _audio.s16, _video.rgb) so the shell can
// compare against zlib/bz2/lzma on the exact same bytes.
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "../../core/xeno_core.h"

int main(void) {
    const int SR = 44100, NS = SR * 3;  // 3 s mono
    float *a = malloc((size_t)NS * 4);
    for (int i = 0; i < NS; i++) {
        double t = (double)i / SR, env = 0.5 + 0.5 * sin(2 * M_PI * 0.5 * t);
        a[i] = (float)(0.3 * env * (sin(2 * M_PI * 440 * t) + 0.7 * sin(2 * M_PI * 523.25 * t) + 0.5 * sin(2 * M_PI * 659.25 * t)));
    }
    FILE *f = fopen("_audio.f32", "wb"); fwrite(a, 4, NS, f); fclose(f);
    uint8_t *out = malloc((size_t)NS * 6 + 65536), *wk = malloc((size_t)NS * 6 + 65536);
    size_t c = xeno_enc_m5(a, NS, out, wk);
    printf("[Audio f32 %d B] XENO Mode5 = %zu B (%.2f%%)\n", NS * 4, c, 100.0 * c / (NS * 4));

    int16_t *p16 = malloc((size_t)NS * 2);
    for (int i = 0; i < NS; i++) { float v = a[i] * 32767.0f; p16[i] = (int16_t)(v > 32767 ? 32767 : (v < -32768 ? -32768 : v)); }
    f = fopen("_audio.s16", "wb"); fwrite(p16, 2, NS, f); fclose(f);
    int32_t *p32 = malloc((size_t)NS * 4); for (int i = 0; i < NS; i++) p32[i] = p16[i];
    c = xeno_enc_m2(p32, NS, out, wk);
    printf("[Audio s16 %d B] XENO Mode2 = %zu B (%.2f%%)\n", NS * 2, c, 100.0 * c / (NS * 2));

    const int W = 1280, H = 720, NF = 5; size_t FS = (size_t)W * H * 3;
    uint8_t *fr = malloc(FS), *out3 = malloc(FS * 2 + 65536), *wk3 = malloc(FS * 6 + 65536);
    FILE *g = fopen("_video.rgb", "wb"); size_t tot = 0;
    for (int k = 0; k < NF; k++) {
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            size_t i = ((size_t)y * W + x) * 3;
            fr[i] = (uint8_t)(128 + 100 * sin(0.05 * x + 0.1 * k));
            fr[i + 1] = (uint8_t)(128 + 80 * cos(0.03 * y + 0.2 * k));
            fr[i + 2] = (uint8_t)(128 + 60 * sin(0.02 * (x + y) + 0.1 * k));
        }
        fwrite(fr, 1, FS, g);
        tot += xeno_enc_m3(fr, W, H, out3, wk3);
    }
    fclose(g);
    printf("[Video 720p RGB24 %d frames = %zu B] XENO Mode3 = %zu B (%.2f%%)\n", NF, FS * NF, tot, 100.0 * tot / (FS * NF));
    return 0;
}
