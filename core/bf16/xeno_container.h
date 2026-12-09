#ifndef XENO_CONTAINER_H
#define XENO_CONTAINER_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

/* =========================================================================
 * .xeno v3 Binary Container Format (64-byte aligned header for AVX2/AVX-512)
 * Layout on disk (little-endian):
 *   [0 .. 63]                      XenoFileHeader (64 bytes exact)
 *   [64 .. 64 + (rows+1)*8 - 1]    uint64_t row_offsets[rows + 1]
 *   [offset_end .. end]            XENO-BF16 v3 compressed payload bytes
 * ========================================================================= */

#define XENO_CONTAINER_MAGIC   "XENO"
#define XENO_CONTAINER_VERSION 3u

typedef struct {
    char     magic[4];      /* "XENO" */
    uint32_t version;       /* 3 */
    uint64_t rows;
    uint64_t cols;
    uint64_t payload_bytes;
    uint32_t payload_crc32; /* IEEE 802.3 CRC32 over payload bytes */
    uint32_t reserved;
    uint8_t  pad[24];       /* Total header = 64 bytes exact */
} XenoFileHeader;

typedef char xeno_file_header_size_check[(sizeof(XenoFileHeader) == 64) ? 1 : -1];

/* IEEE 802.3 CRC32 (matches Python zlib.crc32) */
static inline uint32_t xeno_crc32_compute(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(crc & 1u)));
        }
    }
    return ~crc;
}

typedef struct {
    const uint8_t *data;
    size_t         size;
#ifdef _WIN32
    HANDLE         file_handle;
    HANDLE         map_handle;
#else
    int            fd;
#endif
} XenoMappedFile;

static inline int xeno_mmap_open_ro(const char *path, XenoMappedFile *out) {
    memset(out, 0, sizeof(*out));
#ifdef _WIN32
    HANDLE fh = CreateFileA(
        path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL
    );
    if (fh == INVALID_HANDLE_VALUE) return 0;
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(fh, &fsz) || fsz.QuadPart <= 0) {
        CloseHandle(fh);
        return 0;
    }
    HANDLE mh = CreateFileMappingA(fh, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mh) {
        CloseHandle(fh);
        return 0;
    }
    const void *view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(mh);
        CloseHandle(fh);
        return 0;
    }
    out->data        = (const uint8_t *)view;
    out->size        = (size_t)fsz.QuadPart;
    out->file_handle = fh;
    out->map_handle  = mh;
    return 1;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return 0;
    }
    void *mapped = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        close(fd);
        return 0;
    }
    out->data = (const uint8_t *)mapped;
    out->size = (size_t)st.st_size;
    out->fd   = fd;
    return 1;
#endif
}

static inline void xeno_mmap_close(XenoMappedFile *mf) {
    if (!mf || !mf->data) return;
#ifdef _WIN32
    UnmapViewOfFile((LPCVOID)mf->data);
    if (mf->map_handle) CloseHandle(mf->map_handle);
    if (mf->file_handle) CloseHandle(mf->file_handle);
#else
    munmap((void *)mf->data, mf->size);
    if (mf->fd >= 0) close(mf->fd);
#endif
    memset(mf, 0, sizeof(*mf));
}

#endif /* XENO_CONTAINER_H */
