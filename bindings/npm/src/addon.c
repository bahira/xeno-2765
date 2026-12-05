// N-API binding for the XENO BF16 codec (xeno_cross.h).
// compress(Uint16Array|Buffer) -> { payload: Buffer, offsets: Buffer, n: number }
// decompress(payload: Buffer, offsets: Buffer, n: number) -> Buffer (n * 2 bytes)
#include <node_api.h>
#include <stdlib.h>
#include <string.h>
#include "xeno_cross.h"

static uint16_t *get_u16(napi_env env, napi_value v, size_t *n) {
    napi_typedarray_type type; size_t len; void *data; napi_value ab; size_t off;
    if (napi_get_typedarray_info(env, v, &type, &len, &data, &ab, &off) == napi_ok && type == napi_uint16_array) {
        *n = len; return (uint16_t *)data;
    }
    bool isbuf = false; napi_is_buffer(env, v, &isbuf);
    if (isbuf) {
        void *d; size_t l;
        napi_get_buffer_info(env, v, &d, &l);
        if (l % 2) return NULL;
        *n = l / 2; return (uint16_t *)d;
    }
    return NULL;
}

static napi_value Compress(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    size_t n = 0;
    uint16_t *w0 = (argc > 0) ? get_u16(env, argv[0], &n) : NULL;
    if (!w0) { napi_throw_type_error(env, NULL, "compress expects a Uint16Array or Buffer of BF16 values"); return NULL; }
    size_t pad = (XENO_V7_BLK - n % XENO_V7_BLK) % XENO_V7_BLK, np = n + pad, nblk = np / XENO_V7_BLK;
    uint16_t *w = malloc(np * 2);
    memcpy(w, w0, n * 2); memset(w + n, 0, pad * 2);
    size_t cap = nblk * (8 + sizeof(XenoV7Hdr) + XENO_V7_BLK / 2 + XENO_V7_BLK * 4) + 64;
    uint8_t *out = malloc(cap); size_t *offs = malloc(nblk * sizeof(size_t));
    size_t csz = xeno_compress_bf16_best(w, np, out, offs);
    napi_value res, payload, offsets, count;
    napi_create_object(env, &res);
    napi_create_buffer_copy(env, csz, out, NULL, &payload);
    napi_create_buffer_copy(env, nblk * sizeof(size_t), offs, NULL, &offsets);
    napi_create_uint32(env, (uint32_t)n, &count);
    napi_set_named_property(env, res, "payload", payload);
    napi_set_named_property(env, res, "offsets", offsets);
    napi_set_named_property(env, res, "n", count);
    free(w); free(out); free(offs);
    return res;
}

static napi_value Decompress(napi_env env, napi_callback_info info) {
    size_t argc = 3; napi_value argv[3];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    if (argc < 3) { napi_throw_type_error(env, NULL, "decompress expects (payload, offsets, n)"); return NULL; }
    void *pd, *od; size_t pl, ol; uint32_t n;
    napi_get_buffer_info(env, argv[0], &pd, &pl);
    napi_get_buffer_info(env, argv[1], &od, &ol);
    napi_get_value_uint32(env, argv[2], &n);
    size_t nblk = ol / sizeof(size_t), np = nblk * XENO_V7_BLK;
    if (n > np) { napi_throw_range_error(env, NULL, "n larger than the padded offset table"); return NULL; }
    uint16_t *out = malloc(np * 2);
    xeno_decompress_bf16_best(pd, (size_t *)od, np, out);
    napi_value res;
    napi_create_buffer_copy(env, (size_t)n * 2, out, NULL, &res);
    free(out);
    return res;
}

NAPI_MODULE_INIT() {
    napi_value fn;
    napi_create_function(env, "compress", NAPI_AUTO_LENGTH, Compress, NULL, &fn);
    napi_set_named_property(env, exports, "compress", fn);
    napi_create_function(env, "decompress", NAPI_AUTO_LENGTH, Decompress, NULL, &fn);
    napi_set_named_property(env, exports, "decompress", fn);
    return exports;
}
