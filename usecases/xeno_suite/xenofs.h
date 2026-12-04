#ifndef XENO_FS_H
#define XENO_FS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XFS_TILE_ELEMS 4096
#define XFS_MODE_TOP7_3BIT 0
#define XFS_MODE_V7_4BIT   1
#define XFS_MODE_V6_TANS   2

typedef struct {
    uint64_t n_tiles;
    uint64_t total_raw_bytes;
    uint64_t total_cmp_bytes;
    uint64_t counts_by_mode[3];
    uint64_t bytes_by_mode[3];
} XenoUnifiedStats;

// Encode a BF16 tensor into Unified-4K (.xfs) file on disk (auto-routes each 4K tile!)
int xenofs_pack_unified4k_bf16(const char* path, const uint16_t* weights, size_t n_elems, XenoUnifiedStats* out_stats);

// Open a .xfs file as a Zero-Copy Lazy Virtual `const float*` array capped to `max_resident_tiles` physical RAM!
typedef struct XenoVirtualMap XenoVirtualMap;
XenoVirtualMap* xenofs_open_virtual_f32(const char* path, int max_resident_tiles, int* used_uffd_out);
const float*    xenofs_get_ptr(const XenoVirtualMap* vm);
size_t          xenofs_get_num_elems(const XenoVirtualMap* vm);
uint64_t        xenofs_get_fault_count(const XenoVirtualMap* vm);
void            xenofs_close_virtual(XenoVirtualMap* vm);

#ifdef __cplusplus
}
#endif
#endif
