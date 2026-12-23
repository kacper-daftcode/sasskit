#define _GNU_SOURCE

#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

/* =========================================================================
 * Symbol Visibility & ELF Symbol Versioning Helpers
 * ========================================================================= */

#define SASSKIT_EXPORT __attribute__((visibility("default")))

#if defined(__has_attribute)
#  if __has_attribute(symver)
#    define SASSKIT_HAVE_SYMVER_ATTR 1
#  endif
#endif

#ifdef SASSKIT_HAVE_SYMVER_ATTR
#  define SASSKIT_EXPORT_CUDART_VERSIONS(sym, impl, ret, params)               \
    SASSKIT_EXPORT __attribute__((alias(#impl), symver(#sym "@@libcudart.so.13"))) \
    ret sasskit_##sym##_v13 params;                                            \
    SASSKIT_EXPORT __attribute__((alias(#impl), symver(#sym "@libcudart.so.12")))  \
    ret sasskit_##sym##_v12 params;                                            \
    SASSKIT_EXPORT __attribute__((alias(#impl), symver(#sym "@libcudart.so.11.0"))) \
    ret sasskit_##sym##_v11 params
#else
#  define SASSKIT_EXPORT_CUDART_VERSIONS(sym, impl, ret, params)               \
    SASSKIT_EXPORT __attribute__((alias(#impl))) ret sasskit_##sym##_v13 params; \
    SASSKIT_EXPORT __attribute__((alias(#impl))) ret sasskit_##sym##_v12 params; \
    SASSKIT_EXPORT __attribute__((alias(#impl))) ret sasskit_##sym##_v11 params; \
    __asm__(".symver sasskit_" #sym "_v13," #sym "@@libcudart.so.13");         \
    __asm__(".symver sasskit_" #sym "_v12," #sym "@libcudart.so.12");          \
    __asm__(".symver sasskit_" #sym "_v11," #sym "@libcudart.so.11.0")
#endif

/* =========================================================================
 * CUDA Driver & Runtime API Minimal ABI Types (zero external header deps)
 * ========================================================================= */

typedef int CUresult;
typedef int cudaError_t;
typedef void *CUmodule;
typedef void *CUlinkState;
typedef void *cudaLibrary_t;

#define CUDA_SUCCESS 0
#define CUDA_ERROR_UNKNOWN 999

#define FATBIN_MAGIC_U32 0xBA55ED50U
#define FATBIN_WRAPPER_MAGIC_U32 0x466243B1U
#define FATBIN_KIND_ELF_U16 2U
#define FATBIN_COMPRESSED_MASK_U64 0x7000ULL /* zlib(0x1000) | lz4(0x2000) | zstd(0x4000) */
#define SHT_NOBITS_U32 8U
#define MAX_IMAGE_SIZE_U64 ((uint64_t)1U << 31) /* 2 GiB safety cap */
#define MAX_FILE_LOAD_SIZE_U64 ((uint64_t)256U * 1024U * 1024U) /* 256 MiB file-load cap */

typedef struct {
    uint32_t magic;
    uint32_t version;
    const void *data;
    void *filename_or_fatbins;
} sasskit_fatbin_wrapper_t;

/* Driver API function pointer types */
typedef CUresult (*fn_cuModuleLoad_t)(CUmodule *module, const char *fname);
typedef CUresult (*fn_cuModuleLoadData_t)(CUmodule *module, const void *image);
typedef CUresult (*fn_cuModuleLoadDataEx_t)(
    CUmodule *module,
    const void *image,
    unsigned int numOptions,
    void *options,
    void **optionValues
);
typedef CUresult (*fn_cuModuleLoadFatBinary_t)(CUmodule *module, const void *fatCubin);
typedef CUresult (*fn_cuLibraryLoadData_t)(
    void *library,
    const void *code,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
);
typedef CUresult (*fn_cuLibraryLoadFromFile_t)(
    void **library,
    const char *fileName,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
);
typedef CUresult (*fn_cuLinkComplete_t)(
    CUlinkState state,
    void **cubinOut,
    size_t *sizeOut
);
typedef CUresult (*fn_cuGetProcAddress_t)(
    const char *symbol,
    void **pfn,
    int cudaVersion,
    uint64_t flags
);
typedef CUresult (*fn_cuGetProcAddress_v2_t)(
    const char *symbol,
    void **pfn,
    int cudaVersion,
    uint64_t flags,
    int *symbolStatus
);

/* CUDART API function pointer types */
typedef int (*fn_cudaGetDriverEntryPoint_t)(
    const char *symbol,
    void **funcPtr,
    unsigned long long flags,
    int *driverStatus
);
typedef int (*fn_cudaGetDriverEntryPointByVersion_t)(
    const char *symbol,
    void **funcPtr,
    unsigned int cudaVersion,
    unsigned long long flags,
    int *driverStatus
);
typedef cudaError_t (*fn_cudaLibraryLoadData_t)(
    cudaLibrary_t *library,
    const void *code,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
);
typedef cudaError_t (*fn_cudaLibraryLoadFromFile_t)(
    cudaLibrary_t *library,
    const char *fileName,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
);
typedef void **(*fn_cudaRegisterFatBinary_t)(void *fatCubin);
typedef void (*fn_cudaRegisterFatBinaryEnd_t)(void **fatCubinHandle);
typedef void (*fn_cudaRegisterFunction_t)(
    void **fatCubinHandle,
    const char *hostFun,
    char *deviceFun,
    const char *deviceName,
    int thread_limit,
    void *tid,
    void *bid,
    void *bDim,
    void *gDim,
    int *wSize
);

/* Forward declarations of exported CUDA Driver API hook functions */
SASSKIT_EXPORT CUresult cuModuleLoad(CUmodule *module, const char *fname);
SASSKIT_EXPORT CUresult cuModuleLoadData(CUmodule *module, const void *image);
SASSKIT_EXPORT CUresult cuModuleLoadDataEx(
    CUmodule *module,
    const void *image,
    unsigned int numOptions,
    void *options,
    void **optionValues
);
SASSKIT_EXPORT CUresult cuModuleLoadFatBinary(CUmodule *module, const void *fatCubin);
SASSKIT_EXPORT CUresult cuLibraryLoadData(
    void *library,
    const void *code,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
);
SASSKIT_EXPORT CUresult cuLibraryLoadFromFile(
    void **library,
    const char *fileName,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
);
SASSKIT_EXPORT CUresult cuLinkComplete(
    CUlinkState state,
    void **cubinOut,
    size_t *sizeOut
);
SASSKIT_EXPORT CUresult cuGetProcAddress(
    const char *symbol,
    void **pfn,
    int cudaVersion,
    uint64_t flags
);
SASSKIT_EXPORT CUresult cuGetProcAddress_v2(
    const char *symbol,
    void **pfn,
    int cudaVersion,
    uint64_t flags,
    int *symbolStatus
);

/* Forward declarations of internal CUDART hook implementations (version-aliased below) */
static int sasskit_cudaGetDriverEntryPoint_impl(
    const char *symbol,
    void **funcPtr,
    unsigned long long flags,
    int *driverStatus
);
static int sasskit_cudaGetDriverEntryPoint_ptsz_impl(
    const char *symbol,
    void **funcPtr,
    unsigned long long flags,
    int *driverStatus
);
static int sasskit_cudaGetDriverEntryPointByVersion_impl(
    const char *symbol,
    void **funcPtr,
    unsigned int cudaVersion,
    unsigned long long flags,
    int *driverStatus
);
static int sasskit_cudaGetDriverEntryPointByVersion_ptsz_impl(
    const char *symbol,
    void **funcPtr,
    unsigned int cudaVersion,
    unsigned long long flags,
    int *driverStatus
);
static cudaError_t sasskit_cudaLibraryLoadData_impl(
    cudaLibrary_t *library,
    const void *code,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
);
static cudaError_t sasskit_cudaLibraryLoadFromFile_impl(
    cudaLibrary_t *library,
    const char *fileName,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
);
static void **sasskit_cudaRegisterFatBinary_impl(void *fatCubin);
static void sasskit_cudaRegisterFatBinaryEnd_impl(void **fatCubinHandle);
static void sasskit_cudaRegisterFunction_impl(
    void **fatCubinHandle,
    const char *hostFun,
    char *deviceFun,
    const char *deviceName,
    int thread_limit,
    void *tid,
    void *bid,
    void *bDim,
    void *gDim,
    int *wSize
);

/* =========================================================================
 * Built-in FIPS-180-4 SHA-256 Implementation (pure C11, zero external deps)
 * ========================================================================= */

typedef struct {
    uint32_t state[8];
    uint64_t total_bytes;
    uint8_t buffer[64];
    size_t buffer_len;
} sha256_ctx_t;

static const uint32_t SHA256_K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

static inline uint32_t sha256_rotr(uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32U - n));
}

static void sha256_transform(sha256_ctx_t *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4 + 0] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8)  |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = sha256_rotr(w[i - 15], 7) ^ sha256_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = sha256_rotr(w[i - 2], 17) ^ sha256_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = ctx->state[0];
    uint32_t b = ctx->state[1];
    uint32_t c = ctx->state[2];
    uint32_t d = ctx->state[3];
    uint32_t e = ctx->state[4];
    uint32_t f = ctx->state[5];
    uint32_t g = ctx->state[6];
    uint32_t h = ctx->state[7];

    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = sha256_rotr(e, 6) ^ sha256_rotr(e, 11) ^ sha256_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = sha256_rotr(a, 2) ^ sha256_rotr(a, 13) ^ sha256_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

static void sha256_init(sha256_ctx_t *ctx) {
    ctx->state[0] = 0x6a09e667U;
    ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U;
    ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU;
    ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU;
    ctx->state[7] = 0x5be0cd19U;
    ctx->total_bytes = 0;
    ctx->buffer_len = 0;
}

static void sha256_update(sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    ctx->total_bytes += (uint64_t)len;
    size_t offset = 0;

    if (ctx->buffer_len > 0) {
        size_t need = 64U - ctx->buffer_len;
        size_t take = (len < need) ? len : need;
        memcpy(ctx->buffer + ctx->buffer_len, data, take);
        ctx->buffer_len += take;
        offset += take;
        if (ctx->buffer_len == 64U) {
            sha256_transform(ctx, ctx->buffer);
            ctx->buffer_len = 0;
        }
    }

    while (offset + 64U <= len) {
        sha256_transform(ctx, data + offset);
        offset += 64U;
    }

    if (offset < len) {
        size_t rem = len - offset;
        memcpy(ctx->buffer, data + offset, rem);
        ctx->buffer_len = rem;
    }
}

static void sha256_final(sha256_ctx_t *ctx, uint8_t digest[32]) {
    uint64_t bit_len = ctx->total_bytes * 8ULL;

    ctx->buffer[ctx->buffer_len++] = 0x80U;
    if (ctx->buffer_len > 56U) {
        memset(ctx->buffer + ctx->buffer_len, 0, 64U - ctx->buffer_len);
        sha256_transform(ctx, ctx->buffer);
        ctx->buffer_len = 0;
    }
    memset(ctx->buffer + ctx->buffer_len, 0, 56U - ctx->buffer_len);

    for (int i = 0; i < 8; ++i) {
        ctx->buffer[56 + i] = (uint8_t)((bit_len >> (56 - i * 8)) & 0xffU);
    }
    sha256_transform(ctx, ctx->buffer);

    for (int i = 0; i < 8; ++i) {
        digest[i * 4 + 0] = (uint8_t)((ctx->state[i] >> 24) & 0xffU);
        digest[i * 4 + 1] = (uint8_t)((ctx->state[i] >> 16) & 0xffU);
        digest[i * 4 + 2] = (uint8_t)((ctx->state[i] >> 8) & 0xffU);
        digest[i * 4 + 3] = (uint8_t)(ctx->state[i] & 0xffU);
    }
}

static void sha256_hex(const uint8_t *data, size_t len, char out_hex[65]) {
    static const char HEX[] = "0123456789abcdef";
    uint8_t digest[32];
    sha256_ctx_t ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    sha256_final(&ctx, digest);
    for (int i = 0; i < 32; ++i) {
        out_hex[i * 2 + 0] = HEX[(digest[i] >> 4) & 0x0fU];
        out_hex[i * 2 + 1] = HEX[digest[i] & 0x0fU];
    }
    out_hex[64] = '\0';
}

/* =========================================================================
 * Safe Little-Endian Readers/Writers & Image Sizing (ELF64 / Fatbin / Wrapper)
 * ========================================================================= */

typedef enum {
    IMG_UNKNOWN = 0,
    IMG_ELF64 = 1,
    IMG_FATBIN = 2,
    IMG_FATBIN_WRAPPER = 3
} image_kind_t;

typedef struct {
    image_kind_t kind;
    const uint8_t *bytes;
    size_t size;
} image_info_t;

static inline uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline uint64_t read_u64_le(const uint8_t *p) {
    return (uint64_t)read_u32_le(p) | ((uint64_t)read_u32_le(p + 4) << 32);
}

static inline void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffU);
    p[1] = (uint8_t)((v >> 8) & 0xffU);
    p[2] = (uint8_t)((v >> 16) & 0xffU);
    p[3] = (uint8_t)((v >> 24) & 0xffU);
}

static inline void write_u64_le(uint8_t *p, uint64_t v) {
    write_u32_le(p, (uint32_t)(v & 0xffffffffULL));
    write_u32_le(p + 4, (uint32_t)((v >> 32) & 0xffffffffULL));
}

static bool add_u64_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) {
        return false;
    }
    *out = a + b;
    return true;
}

static bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) {
        return false;
    }
    *out = a * b;
    return true;
}

static bool compute_elf64_extent(const uint8_t *p, size_t max_len, size_t *out_size) {
    bool bounded = (max_len > 0);
    uint64_t cap = bounded ? (uint64_t)max_len : MAX_IMAGE_SIZE_U64;

    if (bounded && max_len < 64U) {
        return false;
    }
    if (p[0] != 0x7fU || p[1] != 'E' || p[2] != 'L' || p[3] != 'F') {
        return false;
    }
    /* Require ELFCLASS64 (2) and ELFDATA2LSB (1) */
    if (p[4] != 2U || p[5] != 1U) {
        return false;
    }

    uint64_t e_phoff = read_u64_le(p + 32);
    uint64_t e_shoff = read_u64_le(p + 40);
    uint16_t e_ehsize = read_u16_le(p + 52);
    uint16_t e_phentsize = read_u16_le(p + 54);
    uint16_t e_phnum = read_u16_le(p + 56);
    uint16_t e_shentsize = read_u16_le(p + 58);
    uint16_t e_shnum = read_u16_le(p + 60);

    if (e_ehsize < 64U || (uint64_t)e_ehsize > cap) {
        return false;
    }

    uint64_t extent = (uint64_t)e_ehsize;

    if (e_phoff != 0 && e_phnum != 0) {
        uint64_t ph_bytes = 0;
        uint64_t ph_end = 0;
        if (e_phentsize < 56U) {
            return false;
        }
        if (!mul_u64_checked((uint64_t)e_phnum, (uint64_t)e_phentsize, &ph_bytes) ||
            !add_u64_checked(e_phoff, ph_bytes, &ph_end) ||
            ph_end > cap) {
            return false;
        }
        if (ph_end > extent) {
            extent = ph_end;
        }
        for (uint16_t i = 0; i < e_phnum; ++i) {
            const uint8_t *ph = p + e_phoff + (uint64_t)i * (uint64_t)e_phentsize;
            uint64_t p_offset = read_u64_le(ph + 8);
            uint64_t p_filesz = read_u64_le(ph + 32);
            if (p_filesz > 0) {
                uint64_t seg_end = 0;
                if (!add_u64_checked(p_offset, p_filesz, &seg_end) || seg_end > cap) {
                    return false;
                }
                if (seg_end > extent) {
                    extent = seg_end;
                }
            }
        }
    }

    if (e_shoff != 0 && e_shnum != 0) {
        uint64_t sh_bytes = 0;
        uint64_t sh_end = 0;
        if (e_shentsize < 64U) {
            return false;
        }
        if (!mul_u64_checked((uint64_t)e_shnum, (uint64_t)e_shentsize, &sh_bytes) ||
            !add_u64_checked(e_shoff, sh_bytes, &sh_end) ||
            sh_end > cap) {
            return false;
        }
        if (sh_end > extent) {
            extent = sh_end;
        }
        for (uint16_t i = 0; i < e_shnum; ++i) {
            const uint8_t *sh = p + e_shoff + (uint64_t)i * (uint64_t)e_shentsize;
            uint32_t sh_type = read_u32_le(sh + 4);
            uint64_t sh_offset = read_u64_le(sh + 24);
            uint64_t sh_size = read_u64_le(sh + 32);
            if (sh_type != SHT_NOBITS_U32 && sh_size > 0) {
                uint64_t sec_end = 0;
                if (!add_u64_checked(sh_offset, sh_size, &sec_end) || sec_end > cap) {
                    return false;
                }
                if (sec_end > extent) {
                    extent = sec_end;
                }
            }
        }
    }

    if (extent == 0 || extent > (uint64_t)SIZE_MAX) {
        return false;
    }
    *out_size = (size_t)extent;
    return true;
}

static bool compute_fatbin_extent(const uint8_t *p, size_t max_len, size_t *out_size) {
    bool bounded = (max_len > 0);
    uint64_t cap = bounded ? (uint64_t)max_len : MAX_IMAGE_SIZE_U64;

    if (bounded && max_len < 16U) {
        return false;
    }
    if (read_u32_le(p) != FATBIN_MAGIC_U32) {
        return false;
    }
    uint16_t header_size = read_u16_le(p + 6);
    uint64_t fat_size = read_u64_le(p + 8);
    uint64_t total = 0;
    if (header_size < 16U) {
        return false;
    }
    if (!add_u64_checked((uint64_t)header_size, fat_size, &total) || total > cap) {
        return false;
    }
    if (total > (uint64_t)SIZE_MAX) {
        return false;
    }
    *out_size = (size_t)total;
    return true;
}

static bool inspect_runtime_image_sized(const void *image, size_t known_size, image_info_t *out) {
    out->kind = IMG_UNKNOWN;
    out->bytes = NULL;
    out->size = 0;

    if (image == NULL) {
        return false;
    }
    if (known_size > 0 && known_size < 4U) {
        return false;
    }

    const uint8_t *p = (const uint8_t *)image;
    uint32_t magic = read_u32_le(p);

    /* Case 1: ELF64 cubin ("\x7fELF") */
    if (p[0] == 0x7fU && p[1] == 'E' && p[2] == 'L' && p[3] == 'F') {
        size_t sz = 0;
        if (compute_elf64_extent(p, known_size, &sz)) {
            out->kind = IMG_ELF64;
            out->bytes = p;
            out->size = (known_size > 0) ? known_size : sz;
            return true;
        }
        return false;
    }

    /* Case 2: Direct NVIDIA fatbin (0xBA55ED50) */
    if (magic == FATBIN_MAGIC_U32) {
        size_t sz = 0;
        if (compute_fatbin_extent(p, known_size, &sz)) {
            out->kind = IMG_FATBIN;
            out->bytes = p;
            out->size = (known_size > 0) ? known_size : sz;
            return true;
        }
        return false;
    }

    /* Case 3: __fatBinC_Wrapper_t (0x466243B1) pointing to 0xBA55ED50 fatbin */
    if (magic == FATBIN_WRAPPER_MAGIC_U32 &&
        (known_size == 0 || known_size >= sizeof(sasskit_fatbin_wrapper_t))) {
        const void *embedded = NULL;
        memcpy(&embedded, p + offsetof(sasskit_fatbin_wrapper_t, data), sizeof(embedded));
        if (embedded != NULL) {
            const uint8_t *ep = (const uint8_t *)embedded;
            size_t sz = 0;
            if (compute_fatbin_extent(ep, 0, &sz)) {
                out->kind = IMG_FATBIN_WRAPPER;
                out->bytes = ep;
                out->size = sz;
                return true;
            }
        }
        return false;
    }

    /* Anything else (e.g. PTX ASCII text) is ignored and passed through untouched */
    return false;
}

static bool inspect_runtime_image(const void *image, image_info_t *out) {
    return inspect_runtime_image_sized(image, 0, out);
}

static bool is_elf64_magic(const uint8_t *buf, size_t size) {
    return buf != NULL && size >= 64U &&
           buf[0] == 0x7fU && buf[1] == 'E' && buf[2] == 'L' && buf[3] == 'F';
}

static bool is_fatbin_magic(const uint8_t *buf, size_t size) {
    return buf != NULL && size >= 16U && read_u32_le(buf) == FATBIN_MAGIC_U32;
}

static bool validate_loaded_replacement(const uint8_t *buf, size_t file_size) {
    if (buf == NULL || file_size < 16U) {
        return false;
    }
    size_t extent = 0;
    if (buf[0] == 0x7fU && buf[1] == 'E' && buf[2] == 'L' && buf[3] == 'F') {
        return compute_elf64_extent(buf, file_size, &extent);
    }
    if (read_u32_le(buf) == FATBIN_MAGIC_U32) {
        return compute_fatbin_extent(buf, file_size, &extent);
    }
    return false;
}

/* =========================================================================
 * Thread-Safe Global State, Re-entrancy Guard, Index Table & Retained Memory
 * ========================================================================= */

typedef enum {
    HOOK_MODE_OFF = 0,
    HOOK_MODE_RECORD = 1,
    HOOK_MODE_APPLY = 2
} hook_mode_t;

typedef struct {
    char orig_sha256[65];
    char arch[32];
    int sm_slice;
    char *rel_path;
    uint8_t *cached_data;
    size_t cached_size;
    bool loaded_ok;
    bool load_failed;
} index_entry_t;

typedef struct retained_wrapper_node {
    sasskit_fatbin_wrapper_t wrapper;
    struct retained_wrapper_node *next;
} retained_wrapper_node_t;

typedef struct retained_buf_node {
    uint8_t *data;
    size_t size;
    struct retained_buf_node *next;
} retained_buf_node_t;

static _Thread_local int g_in_hook = 0;

static pthread_mutex_t g_mutex = PTHREAD_MUTEX_INITIALIZER;
static bool g_initialized = false;
static hook_mode_t g_mode = HOOK_MODE_OFF;
static bool g_verbose = false;
static char g_store_dir[PATH_MAX];
static int g_target_sm_slice = -1;
static uint64_t g_tmp_seq = 0;

static index_entry_t *g_entries = NULL;
static size_t g_entry_count = 0;
static size_t g_entry_cap = 0;

static retained_wrapper_node_t *g_retained_wrappers = NULL;
static retained_buf_node_t *g_retained_bufs = NULL;

/* Cached real library handles & function pointers (lock-free atomic access) */
typedef void *(*fn_dlsym_t)(void *handle, const char *symbol);
static fn_dlsym_t g_real_dlsym = NULL;
static void *g_libcuda_handle = NULL;
static void *g_libcudart_handle = NULL;

static fn_cuModuleLoad_t g_real_cuModuleLoad = NULL;
static fn_cuModuleLoadData_t g_real_cuModuleLoadData = NULL;
static fn_cuModuleLoadDataEx_t g_real_cuModuleLoadDataEx = NULL;
static fn_cuModuleLoadFatBinary_t g_real_cuModuleLoadFatBinary = NULL;
static fn_cuLibraryLoadData_t g_real_cuLibraryLoadData = NULL;
static fn_cuLibraryLoadFromFile_t g_real_cuLibraryLoadFromFile = NULL;
static fn_cuLinkComplete_t g_real_cuLinkComplete = NULL;
static fn_cuGetProcAddress_t g_real_cuGetProcAddress = NULL;
static fn_cuGetProcAddress_v2_t g_real_cuGetProcAddress_v2 = NULL;

static fn_cudaGetDriverEntryPoint_t g_real_cudaGetDriverEntryPoint = NULL;
static fn_cudaGetDriverEntryPoint_t g_real_cudaGetDriverEntryPoint_ptsz = NULL;
static fn_cudaGetDriverEntryPointByVersion_t g_real_cudaGetDriverEntryPointByVersion = NULL;
static fn_cudaGetDriverEntryPointByVersion_t g_real_cudaGetDriverEntryPointByVersion_ptsz = NULL;
static fn_cudaLibraryLoadData_t g_real_cudaLibraryLoadData = NULL;
static fn_cudaLibraryLoadFromFile_t g_real_cudaLibraryLoadFromFile = NULL;
static fn_cudaRegisterFatBinary_t g_real_cudaRegisterFatBinary = NULL;
static fn_cudaRegisterFatBinaryEnd_t g_real_cudaRegisterFatBinaryEnd = NULL;
static fn_cudaRegisterFunction_t g_real_cudaRegisterFunction = NULL;

static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static bool write_all_fd(int fd, const uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        off += (size_t)n;
    }
    return true;
}

static bool mkdir_p(const char *path) {
    char tmp[PATH_MAX];
    size_t len = strlen(path);
    if (len == 0 || len >= sizeof(tmp)) {
        return false;
    }
    memcpy(tmp, path, len + 1);

    for (char *p = tmp + 1; *p != '\0'; ++p) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
                return false;
            }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
        return false;
    }
    return true;
}

static bool is_safe_rel_path(const char *rel) {
    if (rel == NULL || rel[0] == '\0' || rel[0] == '/') {
        return false;
    }
    for (const char *c = rel; *c != '\0'; ++c) {
        unsigned char uc = (unsigned char)*c;
        if (uc < 0x20U || uc == '"' || uc == '\\') {
            return false;
        }
    }
    const char *p = rel;
    while (*p != '\0') {
        if (p[0] == '.' && p[1] == '.' && (p[2] == '/' || p[2] == '\0')) {
            return false;
        }
        const char *slash = strchr(p, '/');
        if (slash == NULL) {
            break;
        }
        p = slash + 1;
    }
    return true;
}

static bool parse_hex64(const char *src, char dst[65]) {
    if (strlen(src) != 64U) {
        return false;
    }
    for (int i = 0; i < 64; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (!isxdigit(c)) {
            return false;
        }
        dst[i] = (char)tolower(c);
    }
    dst[64] = '\0';
    return true;
}

static void append_index_entry(
    const char orig_sha[65],
    const char *arch,
    int sm_slice,
    const char *rel_path
) {
    if (g_entry_count == g_entry_cap) {
        size_t new_cap = (g_entry_cap == 0) ? 64U : g_entry_cap * 2U;
        index_entry_t *grown = (index_entry_t *)realloc(
            g_entries, new_cap * sizeof(index_entry_t)
        );
        if (grown == NULL) {
            return;
        }
        g_entries = grown;
        g_entry_cap = new_cap;
    }

    char *rel_dup = strdup(rel_path);
    if (rel_dup == NULL) {
        return;
    }

    index_entry_t *e = &g_entries[g_entry_count++];
    memset(e, 0, sizeof(*e));
    memcpy(e->orig_sha256, orig_sha, 65U);
    snprintf(e->arch, sizeof(e->arch), "%s", arch);
    e->sm_slice = sm_slice;
    e->rel_path = rel_dup;
}

static void load_index_tsv_locked(void) {
    char idx_path[PATH_MAX];
    int n = snprintf(idx_path, sizeof(idx_path), "%s/index.tsv", g_store_dir);
    if (n <= 0 || (size_t)n >= sizeof(idx_path)) {
        return;
    }

    FILE *fp = fopen(idx_path, "r");
    if (fp == NULL) {
        if (g_verbose) {
            fprintf(stderr, "[sasskit_hook] apply: could not open %s (%s)\n",
                    idx_path, strerror(errno));
        }
        return;
    }

    char line[4096];
    size_t line_no = 0;
    while (fgets(line, sizeof(line), fp) != NULL) {
        line_no++;
        size_t len = strlen(line);
        bool had_newline = (len > 0 && line[len - 1] == '\n');
        if (!had_newline && !feof(fp)) {
            int ch;
            while ((ch = fgetc(fp)) != EOF && ch != '\n') {
                /* drain overlong line so line_no remains exact */
            }
            fprintf(stderr,
                    "[sasskit_hook] WARNING: index.tsv:%zu skipped malformed row (line too long)\n",
                    line_no);
            continue;
        }

        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
            line[--len] = '\0';
        }
        char *p = line;
        while (*p == ' ' || *p == '\t') {
            ++p;
        }
        if (*p == '\0' || *p == '#') {
            continue;
        }

        char *t1 = strchr(p, '\t');
        if (t1 == NULL) {
            fprintf(stderr,
                    "[sasskit_hook] WARNING: index.tsv:%zu skipped malformed row (bad sha256/path)\n",
                    line_no);
            continue;
        }
        *t1 = '\0';
        char *col_sha = p;

        char *col_arch = t1 + 1;
        char *t2 = strchr(col_arch, '\t');
        if (t2 == NULL) {
            fprintf(stderr,
                    "[sasskit_hook] WARNING: index.tsv:%zu skipped malformed row (bad sha256/path)\n",
                    line_no);
            continue;
        }
        *t2 = '\0';

        char *col_slice = t2 + 1;
        char *t3 = strchr(col_slice, '\t');
        if (t3 == NULL) {
            fprintf(stderr,
                    "[sasskit_hook] WARNING: index.tsv:%zu skipped malformed row (bad sha256/path)\n",
                    line_no);
            continue;
        }
        *t3 = '\0';

        char *col_rel = t3 + 1;
        char norm_sha[65];
        if (!parse_hex64(col_sha, norm_sha) || !is_safe_rel_path(col_rel)) {
            fprintf(stderr,
                    "[sasskit_hook] WARNING: index.tsv:%zu skipped malformed row (bad sha256/path)\n",
                    line_no);
            continue;
        }

        char *endptr = NULL;
        long slice_val = strtol(col_slice, &endptr, 10);
        if (endptr == col_slice || *endptr != '\0' || slice_val < 0 || slice_val > INT_MAX) {
            slice_val = 0;
        }

        append_index_entry(norm_sha, col_arch, (int)slice_val, col_rel);
    }

    fclose(fp);
    if (g_verbose) {
        fprintf(stderr, "[sasskit_hook] apply: loaded %zu entries from %s\n",
                g_entry_count, idx_path);
    }
}

static const char *getenv_fallback(const char *primary, const char *fallback) {
    const char *v = getenv(primary);
    if (v != NULL && v[0] != '\0') {
        return v;
    }
    v = getenv(fallback);
    if (v != NULL && v[0] != '\0') {
        return v;
    }
    return NULL;
}

static void init_hook_locked(void) {
    const char *verbose_env = getenv("SASSKIT_VERBOSE");
    if (verbose_env != NULL &&
        (strcmp(verbose_env, "1") == 0 ||
         strcmp(verbose_env, "true") == 0 ||
         strcmp(verbose_env, "yes") == 0)) {
        g_verbose = true;
    }

    const char *mode_env = getenv_fallback("SASSKIT_MODE", "NVL_SASSKIT_MODE");
    if (mode_env == NULL || strcmp(mode_env, "off") == 0) {
        g_mode = HOOK_MODE_OFF;
        return;
    }

    if (strcmp(mode_env, "record") == 0) {
        g_mode = HOOK_MODE_RECORD;
    } else if (strcmp(mode_env, "apply") == 0) {
        g_mode = HOOK_MODE_APPLY;
    } else {
        g_mode = HOOK_MODE_OFF;
        return;
    }

    const char *store_env = getenv_fallback("SASSKIT_STORE", "NVL_SASSKIT_STORE");
    if (store_env == NULL || strlen(store_env) >= sizeof(g_store_dir) - 256U) {
        if (g_verbose) {
            fprintf(stderr, "[sasskit_hook] SASSKIT_STORE unset or too long; disabling hook\n");
        }
        g_mode = HOOK_MODE_OFF;
        return;
    }
    snprintf(g_store_dir, sizeof(g_store_dir), "%s", store_env);

    const char *slice_env = getenv("SASSKIT_SM_SLICE");
    if (slice_env != NULL && slice_env[0] != '\0') {
        char *endp = NULL;
        long v = strtol(slice_env, &endp, 10);
        if (endp != slice_env && v >= 0 && v <= INT_MAX) {
            g_target_sm_slice = (int)v;
        }
    }

    if (g_mode == HOOK_MODE_APPLY) {
        load_index_tsv_locked();
    }
}

/* Lazy one-time initialization safe to call even BEFORE our __attribute__((constructor)) */
static void ensure_initialized(void) {
    if (__builtin_expect(__atomic_load_n(&g_initialized, __ATOMIC_ACQUIRE), 1)) {
        return;
    }
    pthread_mutex_lock(&g_mutex);
    if (!g_initialized) {
        init_hook_locked();
        __atomic_store_n(&g_initialized, true, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_mutex);
}

static inline hook_mode_t get_hook_mode(void) {
    ensure_initialized();
    return g_mode;
}

static const sasskit_fatbin_wrapper_t *retain_wrapper(
    const void *orig_wrapper_ptr,
    const uint8_t *repl_fatbin
) {
    sasskit_fatbin_wrapper_t want;
    memcpy(&want, orig_wrapper_ptr, sizeof(want));
    want.data = repl_fatbin;

    pthread_mutex_lock(&g_mutex);
    for (retained_wrapper_node_t *cur = g_retained_wrappers; cur != NULL; cur = cur->next) {
        if (cur->wrapper.magic == want.magic &&
            cur->wrapper.version == want.version &&
            cur->wrapper.data == want.data &&
            cur->wrapper.filename_or_fatbins == want.filename_or_fatbins) {
            pthread_mutex_unlock(&g_mutex);
            return &cur->wrapper;
        }
    }

    retained_wrapper_node_t *node = (retained_wrapper_node_t *)malloc(sizeof(*node));
    if (node != NULL) {
        node->wrapper = want;
        node->next = g_retained_wrappers;
        g_retained_wrappers = node;
    }
    pthread_mutex_unlock(&g_mutex);
    return (node != NULL) ? &node->wrapper : NULL;
}

static void retain_buffer(uint8_t *buf, size_t size) {
    retained_buf_node_t *node = (retained_buf_node_t *)malloc(sizeof(*node));
    if (node == NULL) {
        /* Keep buffer alive even if metadata node allocation fails */
        return;
    }
    node->data = buf;
    node->size = size;
    pthread_mutex_lock(&g_mutex);
    node->next = g_retained_bufs;
    g_retained_bufs = node;
    pthread_mutex_unlock(&g_mutex);
}

/* =========================================================================
 * Lock-Free, Re-entrancy-Guarded Real Symbol Resolution
 * (NEVER holds g_mutex during dlopen/dlsym/dlvsym -> zero ABBA deadlock!)
 * ========================================================================= */

static fn_dlsym_t get_real_dlsym(void) {
    fn_dlsym_t fn = __atomic_load_n(&g_real_dlsym, __ATOMIC_ACQUIRE);
    if (__builtin_expect(fn != NULL, 1)) {
        return fn;
    }
    g_in_hook++;
    void *sym = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
    if (sym == NULL) {
        sym = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    }
    if (sym == NULL) {
        sym = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.17");
    }
    g_in_hook--;
    if (sym != NULL) {
        memcpy(&fn, &sym, sizeof(fn));
        __atomic_store_n(&g_real_dlsym, fn, __ATOMIC_RELEASE);
    }
    return fn;
}

static void *resolve_real_cuda_sym(const char *name, const void *self_fn) {
    fn_dlsym_t real_dlsym = get_real_dlsym();
    if (real_dlsym == NULL) {
        return NULL;
    }

    g_in_hook++;
    void *sym = real_dlsym(RTLD_NEXT, name);
    if (sym == self_fn) {
        sym = NULL;
    }
    if (sym == NULL) {
        void *h = __atomic_load_n(&g_libcuda_handle, __ATOMIC_ACQUIRE);
        if (h == NULL) {
            h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
            if (h == NULL) {
                h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
            }
            if (h != NULL) {
                __atomic_store_n(&g_libcuda_handle, h, __ATOMIC_RELEASE);
            }
        }
        if (h != NULL) {
            sym = real_dlsym(h, name);
            if (sym == self_fn) {
                sym = NULL;
            }
        }
    }
    g_in_hook--;
    if (sym == NULL) {
        (void)dlerror();
    }
    return sym;
}

static void *resolve_real_cudart_sym(const char *name, const void *self_fn) {
    static const char *const k_cudart_versions[] = {
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
    };
    static const char *const k_cudart_libs[] = {
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
        "libcudart.so",
    };

    fn_dlsym_t real_dlsym = get_real_dlsym();
    if (real_dlsym == NULL) {
        return NULL;
    }

    g_in_hook++;
    void *sym = NULL;

    /* 1. Try versioned RTLD_NEXT (real libcudart.so.13 / .12 / .11.0) */
    for (size_t i = 0; i < sizeof(k_cudart_versions) / sizeof(k_cudart_versions[0]); ++i) {
        sym = dlvsym(RTLD_NEXT, name, k_cudart_versions[i]);
        if (sym != NULL && sym != self_fn) {
            (void)dlerror();
            g_in_hook--;
            return sym;
        }
        sym = NULL;
    }

    /* 2. Try unversioned RTLD_NEXT (synthetic mock libs or unversioned libcudart) */
    sym = real_dlsym(RTLD_NEXT, name);
    if (sym != NULL && sym != self_fn) {
        (void)dlerror();
        g_in_hook--;
        return sym;
    }
    sym = NULL;

    /* 3. Fallback if libcudart was dlopen()'d RTLD_LOCAL */
    void *h = __atomic_load_n(&g_libcudart_handle, __ATOMIC_ACQUIRE);
    if (h == NULL) {
        for (size_t i = 0; i < sizeof(k_cudart_libs) / sizeof(k_cudart_libs[0]); ++i) {
            h = dlopen(k_cudart_libs[i], RTLD_LAZY | RTLD_NOLOAD);
            if (h != NULL) {
                break;
            }
        }
        if (h == NULL) {
            for (size_t i = 0; i < sizeof(k_cudart_libs) / sizeof(k_cudart_libs[0]); ++i) {
                h = dlopen(k_cudart_libs[i], RTLD_LAZY | RTLD_LOCAL);
                if (h != NULL) {
                    break;
                }
            }
        }
        if (h != NULL) {
            __atomic_store_n(&g_libcudart_handle, h, __ATOMIC_RELEASE);
        }
    }

    if (h != NULL) {
        for (size_t i = 0; i < sizeof(k_cudart_versions) / sizeof(k_cudart_versions[0]); ++i) {
            sym = dlvsym(h, name, k_cudart_versions[i]);
            if (sym != NULL && sym != self_fn) {
                (void)dlerror();
                g_in_hook--;
                return sym;
            }
            sym = NULL;
        }
        sym = real_dlsym(h, name);
        if (sym == self_fn) {
            sym = NULL;
        }
    }

    (void)dlerror();
    g_in_hook--;
    return sym;
}

static void atfork_prepare(void) {
    if (g_in_hook == 0) {
        pthread_mutex_lock(&g_mutex);
    }
}

static void atfork_parent(void) {
    if (g_in_hook == 0) {
        pthread_mutex_unlock(&g_mutex);
    }
}

static void atfork_child(void) {
    if (g_in_hook == 0) {
        pthread_mutex_unlock(&g_mutex);
    } else {
        pthread_mutex_init(&g_mutex, NULL);
    }
    g_in_hook = 0;
}

__attribute__((constructor))
static void sasskit_hook_ctor(void) {
    g_in_hook++;
    (void)get_real_dlsym();
    (void)pthread_atfork(atfork_prepare, atfork_parent, atfork_child);
    g_in_hook--;
}

/* =========================================================================
 * Record & Apply Core Logic (Cubin, Whole-Fatbin, Uncompressed Slice, File)
 * ========================================================================= */

static void append_jsonl_line(const char *path, const char *line, size_t len) {
    /* Silent / non-fatal if SASSKIT_STORE is read-only (EACCES / EROFS) */
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) {
        return;
    }
    (void)write_all_fd(fd, (const uint8_t *)line, len);
    close(fd);
}

static void handle_record(const char *api_name, const image_info_t *info) {
    char sha[65];
    sha256_hex(info->bytes, info->size, sha);

    char cap_dir[PATH_MAX];
    char dest_path[PATH_MAX];
    char tmp_path[PATH_MAX];
    char events_path[PATH_MAX];

    uint64_t seq = __atomic_add_fetch(&g_tmp_seq, 1ULL, __ATOMIC_RELAXED);
    int n_dir = snprintf(cap_dir, sizeof(cap_dir), "%s/captured", g_store_dir);
    bool verbose = g_verbose;

    if (n_dir <= 0 || (size_t)n_dir >= sizeof(cap_dir)) {
        return;
    }

    if (!mkdir_p(cap_dir)) {
        if (verbose) {
            fprintf(stderr, "[sasskit_hook] record: mkdir_p(%s) failed: %s\n",
                    cap_dir, strerror(errno));
        }
        return;
    }

    int n_dest = snprintf(dest_path, sizeof(dest_path), "%s/%s.cubin", cap_dir, sha);
    int n_tmp = snprintf(tmp_path, sizeof(tmp_path), "%s/.tmp.%s.%d.%" PRIu64,
                         cap_dir, sha, (int)getpid(), seq);
    int n_ev = snprintf(events_path, sizeof(events_path), "%s/events.jsonl", cap_dir);

    if (n_dest > 0 && (size_t)n_dest < sizeof(dest_path) &&
        n_tmp > 0 && (size_t)n_tmp < sizeof(tmp_path)) {
        struct stat st;
        if (stat(dest_path, &st) != 0) {
            int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL, 0644);
            if (fd >= 0) {
                bool ok = write_all_fd(fd, info->bytes, info->size);
                int close_rc = close(fd);
                if (ok && close_rc == 0) {
                    if (rename(tmp_path, dest_path) != 0) {
                        unlink(tmp_path);
                    }
                } else {
                    unlink(tmp_path);
                }
            }
        }
    }

    if (n_ev > 0 && (size_t)n_ev < sizeof(events_path)) {
        char line[512];
        int ln = snprintf(
            line,
            sizeof(line),
            "{\"ts_ns\":%" PRIu64 ",\"pid\":%d,\"api\":\"%s\",\"sha256\":\"%s\",\"size\":%zu}\n",
            now_ns(),
            (int)getpid(),
            api_name,
            sha,
            info->size
        );
        if (ln > 0 && (size_t)ln < sizeof(line)) {
            append_jsonl_line(events_path, line, (size_t)ln);
        }
    }

    if (verbose) {
        fprintf(stderr, "[sasskit_hook] record: api=%s sha256=%s size=%zu\n",
                api_name, sha, info->size);
    }
}

static bool read_file_capped(
    const char *path,
    uint64_t max_bytes,
    uint8_t **out_buf,
    size_t *out_size
) {
    *out_buf = NULL;
    *out_size = 0;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return false;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        (uint64_t)st.st_size > max_bytes || (uint64_t)st.st_size > (uint64_t)SIZE_MAX) {
        close(fd);
        return false;
    }

    size_t sz = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (buf == NULL) {
        close(fd);
        return false;
    }

    size_t off = 0;
    while (off < sz) {
        ssize_t r = read(fd, buf + off, sz - off);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(buf);
            close(fd);
            return false;
        }
        if (r == 0) {
            break;
        }
        off += (size_t)r;
    }
    close(fd);

    if (off != sz) {
        free(buf);
        return false;
    }

    *out_buf = buf;
    *out_size = sz;
    return true;
}

static bool read_file_exact(const char *path, uint8_t **out_buf, size_t *out_size) {
    return read_file_capped(path, MAX_IMAGE_SIZE_U64, out_buf, out_size);
}

static index_entry_t *find_index_entry_locked(const char orig_sha[65]) {
    index_entry_t *best = NULL;
    for (size_t i = 0; i < g_entry_count; ++i) {
        index_entry_t *e = &g_entries[i];
        if (strcmp(e->orig_sha256, orig_sha) != 0) {
            continue;
        }
        if (g_target_sm_slice >= 0 && e->sm_slice == g_target_sm_slice) {
            return e;
        }
        if (best == NULL) {
            best = e;
        } else if (e->sm_slice == 0 && best->sm_slice != 0) {
            best = e;
        }
    }
    return best;
}

static bool lookup_and_load_replacement(
    const char orig_sha[65],
    const uint8_t **out_repl_data,
    size_t *out_repl_size,
    char rel_copy[PATH_MAX],
    char applied_path[PATH_MAX]
) {
    *out_repl_data = NULL;
    *out_repl_size = 0;
    rel_copy[0] = '\0';
    applied_path[0] = '\0';

    if (g_entry_count == 0) {
        return false;
    }

    const uint8_t *repl_data = NULL;
    size_t repl_size = 0;

    pthread_mutex_lock(&g_mutex);
    bool verbose = g_verbose;
    index_entry_t *e = find_index_entry_locked(orig_sha);
    if (e != NULL && !e->load_failed) {
        if (!e->loaded_ok) {
            char full_path[PATH_MAX];
            int n = snprintf(full_path, sizeof(full_path), "%s/%s", g_store_dir, e->rel_path);
            if (n <= 0 || (size_t)n >= sizeof(full_path)) {
                e->load_failed = true;
            } else {
                uint8_t *buf = NULL;
                size_t sz = 0;
                if (read_file_exact(full_path, &buf, &sz) && validate_loaded_replacement(buf, sz)) {
                    e->cached_data = buf;
                    e->cached_size = sz;
                    e->loaded_ok = true;
                } else {
                    free(buf);
                    e->load_failed = true;
                    if (verbose) {
                        fprintf(stderr,
                                "[sasskit_hook] apply: invalid/unreadable replacement %s; passing original\n",
                                full_path);
                    }
                }
            }
        }
        if (e->loaded_ok) {
            repl_data = e->cached_data;
            repl_size = e->cached_size;
            int nr = snprintf(rel_copy, PATH_MAX, "%s", e->rel_path);
            if (nr < 0 || (size_t)nr >= PATH_MAX) {
                rel_copy[0] = '\0';
            }
            int na = snprintf(applied_path, PATH_MAX, "%s/applied_events.jsonl", g_store_dir);
            if (na <= 0 || (size_t)na >= PATH_MAX) {
                applied_path[0] = '\0';
            }
        }
    }
    pthread_mutex_unlock(&g_mutex);

    if (repl_data == NULL) {
        return false;
    }

    *out_repl_data = repl_data;
    *out_repl_size = repl_size;
    return true;
}

static void log_applied_event(
    const char *applied_path,
    const char *api_name,
    const char orig_sha[65],
    const char *rel_copy,
    size_t orig_size,
    size_t repl_size
) {
    if (applied_path[0] != '\0') {
        char line[768];
        int ln = snprintf(
            line,
            sizeof(line),
            "{\"ts_ns\":%" PRIu64 ",\"pid\":%d,\"api\":\"%s\",\"orig_sha256\":\"%s\","
            "\"opt_path\":\"%s\",\"orig_size\":%zu,\"opt_size\":%zu}\n",
            now_ns(),
            (int)getpid(),
            api_name,
            orig_sha,
            rel_copy,
            orig_size,
            repl_size
        );
        if (ln > 0 && (size_t)ln < sizeof(line)) {
            append_jsonl_line(applied_path, line, (size_t)ln);
        }
    }

    if (g_verbose) {
        fprintf(stderr,
                "[sasskit_hook] apply: api=%s orig_sha256=%s -> %s (%zu -> %zu bytes)\n",
                api_name, orig_sha, rel_copy, orig_size, repl_size);
    }
}

static bool handle_apply(
    const char *api_name,
    const image_info_t *info,
    const uint8_t **out_repl_data,
    size_t *out_repl_size
) {
    char orig_sha[65];
    sha256_hex(info->bytes, info->size, orig_sha);

    char rel_copy[PATH_MAX];
    char applied_path[PATH_MAX];
    if (!lookup_and_load_replacement(orig_sha, out_repl_data, out_repl_size, rel_copy, applied_path)) {
        return false;
    }

    log_applied_event(applied_path, api_name, orig_sha, rel_copy, info->size, *out_repl_size);
    return true;
}

/* Scan uncompressed ELF64 cubin slices inside a 0xBA55ED50 fatbin container.
 * If any slice SHA-256 matches an entry in index.tsv:
 *  - If replacement is itself a fatbin -> return it directly.
 *  - If replacement is an ELF64 cubin -> splice into a repacked fatbin retained for process lifetime.
 */
static bool try_apply_fatbin_slices(
    const char *api_name,
    const uint8_t *fb,
    size_t fb_size,
    const uint8_t **out_fb,
    size_t *out_fb_size
) {
    *out_fb = NULL;
    *out_fb_size = 0;

    if (g_entry_count == 0 || !is_fatbin_magic(fb, fb_size)) {
        return false;
    }

    uint16_t hdr_size = read_u16_le(fb + 6);
    uint64_t fat_size = read_u64_le(fb + 8);
    uint64_t container_end_u64 = 0;
    if (hdr_size < 16U ||
        !add_u64_checked((uint64_t)hdr_size, fat_size, &container_end_u64) ||
        container_end_u64 > (uint64_t)fb_size) {
        return false;
    }
    size_t container_end = (size_t)container_end_u64;

    /* Pass 1: detect matching uncompressed ELF64 slices and compute repacked size */
    size_t match_count = 0;
    uint64_t new_fat_size = 0;
    size_t mpos = (size_t)hdr_size;

    while (mpos + 64U <= container_end) {
        uint16_t kind = read_u16_le(fb + mpos + 0);
        uint32_t mhdr_size = read_u32_le(fb + mpos + 4);
        uint64_t padded_size = read_u64_le(fb + mpos + 8);
        uint64_t flags = read_u64_le(fb + mpos + 40);

        uint64_t payload_off_u64 = 0;
        uint64_t next_mpos_u64 = 0;
        if (mhdr_size < 64U ||
            !add_u64_checked((uint64_t)mpos, (uint64_t)mhdr_size, &payload_off_u64) ||
            !add_u64_checked(payload_off_u64, padded_size, &next_mpos_u64) ||
            next_mpos_u64 > (uint64_t)container_end) {
            return false;
        }

        size_t payload_off = (size_t)payload_off_u64;
        uint64_t out_padded = padded_size;

        if (kind == FATBIN_KIND_ELF_U16 &&
            (flags & FATBIN_COMPRESSED_MASK_U64) == 0ULL &&
            padded_size >= 64U &&
            fb[payload_off + 0] == 0x7fU && fb[payload_off + 1] == 'E' &&
            fb[payload_off + 2] == 'L' && fb[payload_off + 3] == 'F') {
            size_t exact_sz = 0;
            if (compute_elf64_extent(fb + payload_off, (size_t)padded_size, &exact_sz)) {
                char slice_sha[65];
                sha256_hex(fb + payload_off, exact_sz, slice_sha);
                const uint8_t *repl_data = NULL;
                size_t repl_size = 0;
                char rel_copy[PATH_MAX];
                char applied_path[PATH_MAX];
                if (lookup_and_load_replacement(slice_sha, &repl_data, &repl_size, rel_copy, applied_path)) {
                    if (is_fatbin_magic(repl_data, repl_size)) {
                        log_applied_event(applied_path, api_name, slice_sha, rel_copy, exact_sz, repl_size);
                        *out_fb = repl_data;
                        *out_fb_size = repl_size;
                        return true;
                    }
                    if (is_elf64_magic(repl_data, repl_size)) {
                        uint64_t aligned = ((uint64_t)repl_size + 7ULL) & ~7ULL;
                        out_padded = aligned;
                        match_count++;
                    }
                }
            }
        }

        uint64_t member_total = 0;
        if (!add_u64_checked((uint64_t)mhdr_size, out_padded, &member_total) ||
            !add_u64_checked(new_fat_size, member_total, &new_fat_size)) {
            return false;
        }
        mpos = (size_t)next_mpos_u64;
    }

    if (match_count == 0) {
        return false;
    }

    /* Include any trailing bytes after the last member inside container_end verbatim */
    size_t trailing = container_end - mpos;
    uint64_t total_out_u64 = 0;
    if (!add_u64_checked(new_fat_size, (uint64_t)trailing, &new_fat_size) ||
        !add_u64_checked((uint64_t)hdr_size, new_fat_size, &total_out_u64) ||
        total_out_u64 > MAX_IMAGE_SIZE_U64 ||
        total_out_u64 > (uint64_t)SIZE_MAX) {
        return false;
    }

    size_t total_out = (size_t)total_out_u64;
    uint8_t *repacked = (uint8_t *)malloc(total_out);
    if (repacked == NULL) {
        return false;
    }

    /* Pass 2: assemble repacked fatbin container */
    memcpy(repacked, fb, hdr_size);
    write_u64_le(repacked + 8, new_fat_size);

    size_t dst = (size_t)hdr_size;
    mpos = (size_t)hdr_size;

    while (mpos + 64U <= container_end) {
        uint16_t kind = read_u16_le(fb + mpos + 0);
        uint32_t mhdr_size = read_u32_le(fb + mpos + 4);
        uint64_t padded_size = read_u64_le(fb + mpos + 8);
        uint64_t flags = read_u64_le(fb + mpos + 40);
        size_t payload_off = mpos + (size_t)mhdr_size;
        size_t next_mpos = payload_off + (size_t)padded_size;

        bool replaced_slice = false;
        if (kind == FATBIN_KIND_ELF_U16 &&
            (flags & FATBIN_COMPRESSED_MASK_U64) == 0ULL &&
            padded_size >= 64U &&
            fb[payload_off + 0] == 0x7fU && fb[payload_off + 1] == 'E' &&
            fb[payload_off + 2] == 'L' && fb[payload_off + 3] == 'F') {
            size_t exact_sz = 0;
            if (compute_elf64_extent(fb + payload_off, (size_t)padded_size, &exact_sz)) {
                char slice_sha[65];
                sha256_hex(fb + payload_off, exact_sz, slice_sha);
                const uint8_t *repl_data = NULL;
                size_t repl_size = 0;
                char rel_copy[PATH_MAX];
                char applied_path[PATH_MAX];
                if (lookup_and_load_replacement(slice_sha, &repl_data, &repl_size, rel_copy, applied_path) &&
                    is_elf64_magic(repl_data, repl_size)) {
                    size_t aligned = (repl_size + 7U) & ~(size_t)7U;
                    if ((size_t)mhdr_size > total_out - dst || aligned > total_out - dst - (size_t)mhdr_size) {
                        free(repacked);
                        return false;
                    }
                    memcpy(repacked + dst, fb + mpos, mhdr_size);
                    write_u64_le(repacked + dst + 8, (uint64_t)aligned);
                    write_u32_le(repacked + dst + 16, 0U);
                    write_u64_le(repacked + dst + 40, flags & ~FATBIN_COMPRESSED_MASK_U64);
                    write_u64_le(repacked + dst + 56, 0ULL);
                    dst += (size_t)mhdr_size;
                    memcpy(repacked + dst, repl_data, repl_size);
                    if (aligned > repl_size) {
                        memset(repacked + dst + repl_size, 0, aligned - repl_size);
                    }
                    dst += aligned;
                    log_applied_event(applied_path, api_name, slice_sha, rel_copy, exact_sz, repl_size);
                    replaced_slice = true;
                }
            }
        }

        if (!replaced_slice) {
            size_t chunk = (size_t)mhdr_size + (size_t)padded_size;
            if (chunk > total_out - dst) {
                free(repacked);
                return false;
            }
            memcpy(repacked + dst, fb + mpos, chunk);
            dst += chunk;
        }
        mpos = next_mpos;
    }

    if (trailing > 0) {
        if (trailing > total_out - dst) {
            free(repacked);
            return false;
        }
        memcpy(repacked + dst, fb + mpos, trailing);
        dst += trailing;
    }

    retain_buffer(repacked, dst);
    *out_fb = repacked;
    *out_fb_size = dst;
    return true;
}

static const void *intercept_image(
    const char *api_name,
    const void *orig_image,
    bool allow_elf_unwrap_from_wrapper,
    bool *out_replaced_with_elf_from_wrapper
) {
    if (out_replaced_with_elf_from_wrapper != NULL) {
        *out_replaced_with_elf_from_wrapper = false;
    }

    hook_mode_t mode = get_hook_mode();
    if (mode == HOOK_MODE_OFF || orig_image == NULL) {
        return orig_image;
    }

    image_info_t info;
    if (!inspect_runtime_image(orig_image, &info)) {
        return orig_image;
    }

    if (mode == HOOK_MODE_RECORD) {
        handle_record(api_name, &info);
        return orig_image;
    }

    if (mode == HOOK_MODE_APPLY) {
        const uint8_t *repl_data = NULL;
        size_t repl_size = 0;
        bool matched = handle_apply(api_name, &info, &repl_data, &repl_size);
        if (!matched && (info.kind == IMG_FATBIN || info.kind == IMG_FATBIN_WRAPPER)) {
            matched = try_apply_fatbin_slices(
                api_name, info.bytes, info.size, &repl_data, &repl_size
            );
        }
        if (matched && repl_data != NULL) {
            if (info.kind == IMG_FATBIN_WRAPPER) {
                if (is_fatbin_magic(repl_data, repl_size)) {
                    const sasskit_fatbin_wrapper_t *w = retain_wrapper(orig_image, repl_data);
                    if (w != NULL) {
                        return w;
                    }
                    return orig_image;
                }
                if (allow_elf_unwrap_from_wrapper && is_elf64_magic(repl_data, repl_size)) {
                    if (out_replaced_with_elf_from_wrapper != NULL) {
                        *out_replaced_with_elf_from_wrapper = true;
                    }
                    return repl_data;
                }
                if (g_verbose) {
                    fprintf(stderr,
                            "[sasskit_hook] apply: api=%s wrapper requires fatbin replacement; passing original\n",
                            api_name);
                }
                return orig_image;
            }
            return repl_data;
        }
    }

    return orig_image;
}

static const char *sasskit_handle_file_load(
    const char *api,
    const char *fname,
    char *out_path,
    size_t out_path_sz
) {
    if (fname == NULL || fname[0] == '\0' || out_path == NULL || out_path_sz == 0U) {
        return fname;
    }

    hook_mode_t mode = get_hook_mode();
    if (mode == HOOK_MODE_OFF) {
        return fname;
    }

    uint8_t *buf = NULL;
    size_t file_size = 0;
    if (!read_file_capped(fname, MAX_FILE_LOAD_SIZE_U64, &buf, &file_size)) {
        return fname;
    }

    if (file_size < 4U) {
        free(buf);
        return fname;
    }

    bool is_elf = (buf[0] == 0x7fU && buf[1] == 'E' && buf[2] == 'L' && buf[3] == 'F');
    bool is_fatbin = (read_u32_le(buf) == FATBIN_MAGIC_U32);
    if (!is_elf && !is_fatbin) {
        free(buf);
        return fname;
    }

    if (mode == HOOK_MODE_RECORD) {
        image_info_t info;
        info.kind = is_elf ? IMG_ELF64 : IMG_FATBIN;
        info.bytes = buf;
        info.size = file_size;
        handle_record(api, &info);
        free(buf);
        return fname;
    }

    if (mode == HOOK_MODE_APPLY) {
        char orig_sha[65];
        sha256_hex(buf, file_size, orig_sha);
        free(buf);
        buf = NULL;

        char full_path[PATH_MAX];
        char rel_copy[PATH_MAX];
        char applied_path[PATH_MAX];
        full_path[0] = '\0';
        rel_copy[0] = '\0';
        applied_path[0] = '\0';
        bool verbose = g_verbose;
        bool matched = false;

        pthread_mutex_lock(&g_mutex);
        index_entry_t *e = find_index_entry_locked(orig_sha);
        if (e != NULL && !e->load_failed) {
            int n = snprintf(full_path, sizeof(full_path), "%s/%s", g_store_dir, e->rel_path);
            if (n > 0 && (size_t)n < sizeof(full_path) && (size_t)n < out_path_sz) {
                int nr = snprintf(rel_copy, sizeof(rel_copy), "%s", e->rel_path);
                if (nr < 0 || (size_t)nr >= sizeof(rel_copy)) {
                    rel_copy[0] = '\0';
                }
                int na = snprintf(applied_path, sizeof(applied_path), "%s/applied_events.jsonl", g_store_dir);
                if (na <= 0 || (size_t)na >= sizeof(applied_path)) {
                    applied_path[0] = '\0';
                }
                matched = true;
            }
        }
        pthread_mutex_unlock(&g_mutex);

        if (!matched) {
            return fname;
        }

        struct stat st;
        uint8_t *repl_buf = NULL;
        size_t repl_size = 0;
        bool valid = (access(full_path, R_OK) == 0 &&
                      stat(full_path, &st) == 0 &&
                      S_ISREG(st.st_mode) &&
                      st.st_size > 0 &&
                      read_file_capped(full_path, MAX_FILE_LOAD_SIZE_U64, &repl_buf, &repl_size) &&
                      validate_loaded_replacement(repl_buf, repl_size));
        free(repl_buf);

        if (!valid) {
            if (verbose) {
                fprintf(stderr,
                        "[sasskit_hook] apply: invalid/unreadable replacement %s; passing original %s\n",
                        full_path, fname);
            }
            return fname;
        }

        size_t path_len = strlen(full_path);
        if (path_len + 1U > out_path_sz) {
            return fname;
        }
        memcpy(out_path, full_path, path_len + 1U);

        log_applied_event(applied_path, api, orig_sha, rel_copy, file_size, repl_size);
        return out_path;
    }

    free(buf);
    return fname;
}

/* =========================================================================
 * Helper Macros for Atomic Self-Guarded Real Function Resolution
 * ========================================================================= */

#define RESOLVE_CUDA_FN_INTO(out_var, slot, fn_type, name, self_fn)            \
    do {                                                                       \
        fn_type _f = __atomic_load_n(&(slot), __ATOMIC_ACQUIRE);               \
        if (__builtin_expect(_f == NULL, 0)) {                                 \
            void *_self_ptr = NULL;                                            \
            fn_type _self_typed = (self_fn);                                   \
            memcpy(&_self_ptr, &_self_typed, sizeof(_self_ptr));               \
            void *_sym = resolve_real_cuda_sym((name), _self_ptr);             \
            if (_sym != NULL) {                                                \
                memcpy(&_f, &_sym, sizeof(_f));                                \
                if (_f != _self_typed) {                                       \
                    __atomic_store_n(&(slot), _f, __ATOMIC_RELEASE);           \
                } else {                                                       \
                    _f = NULL;                                                 \
                }                                                              \
            }                                                                  \
        }                                                                      \
        (out_var) = _f;                                                        \
    } while (0)

#define RESOLVE_CUDA_FN(slot, fn_type, name, self_fn)                          \
    RESOLVE_CUDA_FN_INTO(real_fn, slot, fn_type, name, self_fn)

#define RESOLVE_CUDART_FN(slot, fn_type, name, self_fn)                        \
    do {                                                                       \
        fn_type _f = __atomic_load_n(&(slot), __ATOMIC_ACQUIRE);               \
        if (__builtin_expect(_f == NULL, 0)) {                                 \
            void *_self_ptr = NULL;                                            \
            fn_type _self_typed = (self_fn);                                   \
            memcpy(&_self_ptr, &_self_typed, sizeof(_self_ptr));               \
            void *_sym = resolve_real_cudart_sym((name), _self_ptr);           \
            if (_sym != NULL) {                                                \
                memcpy(&_f, &_sym, sizeof(_f));                                \
                if (_f != _self_typed) {                                       \
                    __atomic_store_n(&(slot), _f, __ATOMIC_RELEASE);           \
                } else {                                                       \
                    _f = NULL;                                                 \
                }                                                              \
            }                                                                  \
        }                                                                      \
        real_fn = _f;                                                          \
    } while (0)

/* =========================================================================
 * Exported CUDA Driver API Hook Entrypoints (Unversioned)
 * ========================================================================= */

SASSKIT_EXPORT CUresult cuModuleLoad(CUmodule *module, const char *fname) {
    fn_cuModuleLoad_t real_fn = NULL;
    RESOLVE_CUDA_FN(g_real_cuModuleLoad, fn_cuModuleLoad_t, "cuModuleLoad", cuModuleLoad);
    if (real_fn == NULL || real_fn == cuModuleLoad) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_in_hook > 0) {
        return real_fn(module, fname);
    }

    g_in_hook++;
    char repl_path[PATH_MAX];
    const char *effective = sasskit_handle_file_load(
        "cuModuleLoad", fname, repl_path, sizeof(repl_path)
    );
    CUresult rc = real_fn(module, effective);
    g_in_hook--;
    return rc;
}

SASSKIT_EXPORT CUresult cuModuleLoadData(CUmodule *module, const void *image) {
    fn_cuModuleLoadData_t real_fn = NULL;
    RESOLVE_CUDA_FN(g_real_cuModuleLoadData, fn_cuModuleLoadData_t, "cuModuleLoadData", cuModuleLoadData);
    if (real_fn == NULL || real_fn == cuModuleLoadData) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_in_hook > 0) {
        return real_fn(module, image);
    }

    g_in_hook++;
    const void *effective = intercept_image("cuModuleLoadData", image, true, NULL);
    CUresult rc = real_fn(module, effective);
    g_in_hook--;
    return rc;
}

SASSKIT_EXPORT CUresult cuModuleLoadDataEx(
    CUmodule *module,
    const void *image,
    unsigned int numOptions,
    void *options,
    void **optionValues
) {
    fn_cuModuleLoadDataEx_t real_fn = NULL;
    RESOLVE_CUDA_FN(g_real_cuModuleLoadDataEx, fn_cuModuleLoadDataEx_t, "cuModuleLoadDataEx", cuModuleLoadDataEx);
    if (real_fn == NULL || real_fn == cuModuleLoadDataEx) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_in_hook > 0) {
        return real_fn(module, image, numOptions, options, optionValues);
    }

    g_in_hook++;
    const void *effective = intercept_image("cuModuleLoadDataEx", image, true, NULL);
    CUresult rc = real_fn(module, effective, numOptions, options, optionValues);
    g_in_hook--;
    return rc;
}

SASSKIT_EXPORT CUresult cuModuleLoadFatBinary(CUmodule *module, const void *fatCubin) {
    fn_cuModuleLoadFatBinary_t real_fn = NULL;
    RESOLVE_CUDA_FN(
        g_real_cuModuleLoadFatBinary,
        fn_cuModuleLoadFatBinary_t,
        "cuModuleLoadFatBinary",
        cuModuleLoadFatBinary
    );
    if (real_fn == NULL || real_fn == cuModuleLoadFatBinary) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_in_hook > 0) {
        return real_fn(module, fatCubin);
    }

    fn_cuModuleLoadData_t real_data_fn = NULL;
    RESOLVE_CUDA_FN_INTO(
        real_data_fn,
        g_real_cuModuleLoadData,
        fn_cuModuleLoadData_t,
        "cuModuleLoadData",
        cuModuleLoadData
    );

    g_in_hook++;
    bool use_load_data = false;
    const void *effective = intercept_image(
        "cuModuleLoadFatBinary", fatCubin, true, &use_load_data
    );
    CUresult rc;
    if (use_load_data && real_data_fn != NULL && real_data_fn != cuModuleLoadData) {
        rc = real_data_fn(module, effective);
    } else {
        rc = real_fn(module, effective);
    }
    g_in_hook--;
    return rc;
}

SASSKIT_EXPORT CUresult cuLibraryLoadData(
    void *library,
    const void *code,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
) {
    fn_cuLibraryLoadData_t real_fn = NULL;
    RESOLVE_CUDA_FN(g_real_cuLibraryLoadData, fn_cuLibraryLoadData_t, "cuLibraryLoadData", cuLibraryLoadData);
    if (real_fn == NULL || real_fn == cuLibraryLoadData) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_in_hook > 0) {
        return real_fn(
            library, code, jitOptions, jitOptionsValues, numJitOptions,
            libraryOptions, libraryOptionValues, numLibraryOptions
        );
    }

    g_in_hook++;
    const void *effective = intercept_image("cuLibraryLoadData", code, true, NULL);
    CUresult rc = real_fn(
        library,
        effective,
        jitOptions,
        jitOptionsValues,
        numJitOptions,
        libraryOptions,
        libraryOptionValues,
        numLibraryOptions
    );
    g_in_hook--;
    return rc;
}

SASSKIT_EXPORT CUresult cuLibraryLoadFromFile(
    void **library,
    const char *fileName,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
) {
    fn_cuLibraryLoadFromFile_t real_fn = NULL;
    RESOLVE_CUDA_FN(
        g_real_cuLibraryLoadFromFile,
        fn_cuLibraryLoadFromFile_t,
        "cuLibraryLoadFromFile",
        cuLibraryLoadFromFile
    );
    if (real_fn == NULL || real_fn == cuLibraryLoadFromFile) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_in_hook > 0) {
        return real_fn(
            library, fileName, jitOptions, jitOptionsValues, numJitOptions,
            libraryOptions, libraryOptionValues, numLibraryOptions
        );
    }

    g_in_hook++;
    char repl_path[PATH_MAX];
    const char *effective = sasskit_handle_file_load(
        "cuLibraryLoadFromFile", fileName, repl_path, sizeof(repl_path)
    );
    CUresult rc = real_fn(
        library,
        effective,
        jitOptions,
        jitOptionsValues,
        numJitOptions,
        libraryOptions,
        libraryOptionValues,
        numLibraryOptions
    );
    g_in_hook--;
    return rc;
}

SASSKIT_EXPORT CUresult cuLinkComplete(
    CUlinkState state,
    void **cubinOut,
    size_t *sizeOut
) {
    fn_cuLinkComplete_t real_fn = NULL;
    RESOLVE_CUDA_FN(g_real_cuLinkComplete, fn_cuLinkComplete_t, "cuLinkComplete", cuLinkComplete);
    if (real_fn == NULL || real_fn == cuLinkComplete) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_in_hook > 0) {
        return real_fn(state, cubinOut, sizeOut);
    }

    g_in_hook++;
    CUresult rc = real_fn(state, cubinOut, sizeOut);
    if (rc == CUDA_SUCCESS && cubinOut != NULL && *cubinOut != NULL) {
        hook_mode_t mode = get_hook_mode();
        if (mode != HOOK_MODE_OFF) {
            size_t known_sz = (sizeOut != NULL) ? *sizeOut : 0U;
            image_info_t info;
            if (inspect_runtime_image_sized(*cubinOut, known_sz, &info)) {
                if (mode == HOOK_MODE_RECORD) {
                    handle_record("cuLinkComplete", &info);
                } else if (mode == HOOK_MODE_APPLY) {
                    const uint8_t *repl_data = NULL;
                    size_t repl_size = 0;
                    if (handle_apply("cuLinkComplete", &info, &repl_data, &repl_size) &&
                        repl_data != NULL) {
                        /* repl_data lives in g_entries[i].cached_data for process lifetime */
                        *cubinOut = (void *)(uintptr_t)repl_data;
                        if (sizeOut != NULL) {
                            *sizeOut = repl_size;
                        }
                    }
                }
            }
        }
    }
    g_in_hook--;
    return rc;
}

/* =========================================================================
 * Symbol Override Dispatch for cuGetProcAddress* / cudaGetDriverEntryPoint* / dlsym
 * ========================================================================= */

static void maybe_override_proc_address(const char *symbol, void **pfn) {
    if (symbol == NULL || pfn == NULL || *pfn == NULL) {
        return;
    }
    if (strcmp(symbol, "cuModuleLoad") == 0) {
        fn_cuModuleLoad_t fn = cuModuleLoad;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "cuModuleLoadData") == 0) {
        fn_cuModuleLoadData_t fn = cuModuleLoadData;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "cuModuleLoadDataEx") == 0) {
        fn_cuModuleLoadDataEx_t fn = cuModuleLoadDataEx;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "cuModuleLoadFatBinary") == 0) {
        fn_cuModuleLoadFatBinary_t fn = cuModuleLoadFatBinary;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "cuLibraryLoadData") == 0) {
        fn_cuLibraryLoadData_t fn = cuLibraryLoadData;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "cuLibraryLoadFromFile") == 0) {
        fn_cuLibraryLoadFromFile_t fn = cuLibraryLoadFromFile;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "cuLinkComplete") == 0) {
        fn_cuLinkComplete_t fn = cuLinkComplete;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "cuGetProcAddress") == 0) {
        fn_cuGetProcAddress_t fn = cuGetProcAddress;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "cuGetProcAddress_v2") == 0) {
        fn_cuGetProcAddress_v2_t fn = cuGetProcAddress_v2;
        memcpy(pfn, &fn, sizeof(*pfn));
    }
}

SASSKIT_EXPORT CUresult cuGetProcAddress(
    const char *symbol,
    void **pfn,
    int cudaVersion,
    uint64_t flags
) {
    fn_cuGetProcAddress_t real_fn = NULL;
    RESOLVE_CUDA_FN(g_real_cuGetProcAddress, fn_cuGetProcAddress_t, "cuGetProcAddress", cuGetProcAddress);
    if (real_fn == NULL || real_fn == cuGetProcAddress) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_in_hook > 0) {
        return real_fn(symbol, pfn, cudaVersion, flags);
    }

    g_in_hook++;
    CUresult rc = real_fn(symbol, pfn, cudaVersion, flags);
    g_in_hook--;
    if (rc == CUDA_SUCCESS) {
        maybe_override_proc_address(symbol, pfn);
    }
    return rc;
}

SASSKIT_EXPORT CUresult cuGetProcAddress_v2(
    const char *symbol,
    void **pfn,
    int cudaVersion,
    uint64_t flags,
    int *symbolStatus
) {
    fn_cuGetProcAddress_v2_t real_fn = NULL;
    RESOLVE_CUDA_FN(
        g_real_cuGetProcAddress_v2,
        fn_cuGetProcAddress_v2_t,
        "cuGetProcAddress_v2",
        cuGetProcAddress_v2
    );
    if (real_fn == NULL || real_fn == cuGetProcAddress_v2) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_in_hook > 0) {
        return real_fn(symbol, pfn, cudaVersion, flags, symbolStatus);
    }

    g_in_hook++;
    CUresult rc = real_fn(symbol, pfn, cudaVersion, flags, symbolStatus);
    g_in_hook--;
    if (rc == CUDA_SUCCESS) {
        maybe_override_proc_address(symbol, pfn);
    }
    return rc;
}

/* =========================================================================
 * CUDART API Hook Implementations + Multi-Versioned Exports
 * (@@libcudart.so.13 default, @libcudart.so.12, @libcudart.so.11.0)
 * ========================================================================= */

static int sasskit_cudaGetDriverEntryPoint_impl(
    const char *symbol,
    void **funcPtr,
    unsigned long long flags,
    int *driverStatus
) {
    fn_cudaGetDriverEntryPoint_t real_fn = NULL;
    RESOLVE_CUDART_FN(
        g_real_cudaGetDriverEntryPoint,
        fn_cudaGetDriverEntryPoint_t,
        "cudaGetDriverEntryPoint",
        sasskit_cudaGetDriverEntryPoint_impl
    );
    if (real_fn == NULL || real_fn == sasskit_cudaGetDriverEntryPoint_impl) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_in_hook > 0) {
        return real_fn(symbol, funcPtr, flags, driverStatus);
    }

    g_in_hook++;
    int rc = real_fn(symbol, funcPtr, flags, driverStatus);
    g_in_hook--;
    if (rc == 0) {
        maybe_override_proc_address(symbol, funcPtr);
    }
    return rc;
}
SASSKIT_EXPORT_CUDART_VERSIONS(
    cudaGetDriverEntryPoint,
    sasskit_cudaGetDriverEntryPoint_impl,
    int,
    (const char *symbol, void **funcPtr, unsigned long long flags, int *driverStatus)
);

static int sasskit_cudaGetDriverEntryPoint_ptsz_impl(
    const char *symbol,
    void **funcPtr,
    unsigned long long flags,
    int *driverStatus
) {
    fn_cudaGetDriverEntryPoint_t real_fn = NULL;
    RESOLVE_CUDART_FN(
        g_real_cudaGetDriverEntryPoint_ptsz,
        fn_cudaGetDriverEntryPoint_t,
        "cudaGetDriverEntryPoint_ptsz",
        sasskit_cudaGetDriverEntryPoint_ptsz_impl
    );
    if (real_fn == NULL || real_fn == sasskit_cudaGetDriverEntryPoint_ptsz_impl) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_in_hook > 0) {
        return real_fn(symbol, funcPtr, flags, driverStatus);
    }

    g_in_hook++;
    int rc = real_fn(symbol, funcPtr, flags, driverStatus);
    g_in_hook--;
    if (rc == 0) {
        maybe_override_proc_address(symbol, funcPtr);
    }
    return rc;
}
SASSKIT_EXPORT_CUDART_VERSIONS(
    cudaGetDriverEntryPoint_ptsz,
    sasskit_cudaGetDriverEntryPoint_ptsz_impl,
    int,
    (const char *symbol, void **funcPtr, unsigned long long flags, int *driverStatus)
);

static int sasskit_cudaGetDriverEntryPointByVersion_impl(
    const char *symbol,
    void **funcPtr,
    unsigned int cudaVersion,
    unsigned long long flags,
    int *driverStatus
) {
    fn_cudaGetDriverEntryPointByVersion_t real_fn = NULL;
    RESOLVE_CUDART_FN(
        g_real_cudaGetDriverEntryPointByVersion,
        fn_cudaGetDriverEntryPointByVersion_t,
        "cudaGetDriverEntryPointByVersion",
        sasskit_cudaGetDriverEntryPointByVersion_impl
    );
    if (real_fn == NULL || real_fn == sasskit_cudaGetDriverEntryPointByVersion_impl) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_in_hook > 0) {
        return real_fn(symbol, funcPtr, cudaVersion, flags, driverStatus);
    }

    g_in_hook++;
    int rc = real_fn(symbol, funcPtr, cudaVersion, flags, driverStatus);
    g_in_hook--;
    if (rc == 0) {
        maybe_override_proc_address(symbol, funcPtr);
    }
    return rc;
}
SASSKIT_EXPORT_CUDART_VERSIONS(
    cudaGetDriverEntryPointByVersion,
    sasskit_cudaGetDriverEntryPointByVersion_impl,
    int,
    (const char *symbol, void **funcPtr, unsigned int cudaVersion, unsigned long long flags, int *driverStatus)
);

static int sasskit_cudaGetDriverEntryPointByVersion_ptsz_impl(
    const char *symbol,
    void **funcPtr,
    unsigned int cudaVersion,
    unsigned long long flags,
    int *driverStatus
) {
    fn_cudaGetDriverEntryPointByVersion_t real_fn = NULL;
    RESOLVE_CUDART_FN(
        g_real_cudaGetDriverEntryPointByVersion_ptsz,
        fn_cudaGetDriverEntryPointByVersion_t,
        "cudaGetDriverEntryPointByVersion_ptsz",
        sasskit_cudaGetDriverEntryPointByVersion_ptsz_impl
    );
    if (real_fn == NULL || real_fn == sasskit_cudaGetDriverEntryPointByVersion_ptsz_impl) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_in_hook > 0) {
        return real_fn(symbol, funcPtr, cudaVersion, flags, driverStatus);
    }

    g_in_hook++;
    int rc = real_fn(symbol, funcPtr, cudaVersion, flags, driverStatus);
    g_in_hook--;
    if (rc == 0) {
        maybe_override_proc_address(symbol, funcPtr);
    }
    return rc;
}
SASSKIT_EXPORT_CUDART_VERSIONS(
    cudaGetDriverEntryPointByVersion_ptsz,
    sasskit_cudaGetDriverEntryPointByVersion_ptsz_impl,
    int,
    (const char *symbol, void **funcPtr, unsigned int cudaVersion, unsigned long long flags, int *driverStatus)
);

static cudaError_t sasskit_cudaLibraryLoadData_impl(
    cudaLibrary_t *library,
    const void *code,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
) {
    fn_cudaLibraryLoadData_t real_fn = NULL;
    RESOLVE_CUDART_FN(
        g_real_cudaLibraryLoadData,
        fn_cudaLibraryLoadData_t,
        "cudaLibraryLoadData",
        sasskit_cudaLibraryLoadData_impl
    );
    if (real_fn == NULL || real_fn == sasskit_cudaLibraryLoadData_impl) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_in_hook > 0) {
        return real_fn(
            library, code, jitOptions, jitOptionsValues, numJitOptions,
            libraryOptions, libraryOptionValues, numLibraryOptions
        );
    }

    g_in_hook++;
    const void *effective = intercept_image("cudaLibraryLoadData", code, true, NULL);
    cudaError_t rc = real_fn(
        library,
        effective,
        jitOptions,
        jitOptionsValues,
        numJitOptions,
        libraryOptions,
        libraryOptionValues,
        numLibraryOptions
    );
    g_in_hook--;
    return rc;
}
SASSKIT_EXPORT_CUDART_VERSIONS(
    cudaLibraryLoadData,
    sasskit_cudaLibraryLoadData_impl,
    cudaError_t,
    (
        cudaLibrary_t *library,
        const void *code,
        void *jitOptions,
        void **jitOptionsValues,
        unsigned int numJitOptions,
        void *libraryOptions,
        void **libraryOptionValues,
        unsigned int numLibraryOptions
    )
);

static cudaError_t sasskit_cudaLibraryLoadFromFile_impl(
    cudaLibrary_t *library,
    const char *fileName,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
) {
    fn_cudaLibraryLoadFromFile_t real_fn = NULL;
    RESOLVE_CUDART_FN(
        g_real_cudaLibraryLoadFromFile,
        fn_cudaLibraryLoadFromFile_t,
        "cudaLibraryLoadFromFile",
        sasskit_cudaLibraryLoadFromFile_impl
    );
    if (real_fn == NULL || real_fn == sasskit_cudaLibraryLoadFromFile_impl) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_in_hook > 0) {
        return real_fn(
            library, fileName, jitOptions, jitOptionsValues, numJitOptions,
            libraryOptions, libraryOptionValues, numLibraryOptions
        );
    }

    g_in_hook++;
    char repl_path[PATH_MAX];
    const char *effective = sasskit_handle_file_load(
        "cudaLibraryLoadFromFile", fileName, repl_path, sizeof(repl_path)
    );
    cudaError_t rc = real_fn(
        library,
        effective,
        jitOptions,
        jitOptionsValues,
        numJitOptions,
        libraryOptions,
        libraryOptionValues,
        numLibraryOptions
    );
    g_in_hook--;
    return rc;
}
SASSKIT_EXPORT_CUDART_VERSIONS(
    cudaLibraryLoadFromFile,
    sasskit_cudaLibraryLoadFromFile_impl,
    cudaError_t,
    (
        cudaLibrary_t *library,
        const char *fileName,
        void *jitOptions,
        void **jitOptionsValues,
        unsigned int numJitOptions,
        void *libraryOptions,
        void **libraryOptionValues,
        unsigned int numLibraryOptions
    )
);

static void **sasskit_cudaRegisterFatBinary_impl(void *fatCubin) {
    fn_cudaRegisterFatBinary_t real_fn = NULL;
    RESOLVE_CUDART_FN(
        g_real_cudaRegisterFatBinary,
        fn_cudaRegisterFatBinary_t,
        "__cudaRegisterFatBinary",
        sasskit_cudaRegisterFatBinary_impl
    );
    if (real_fn == NULL || real_fn == sasskit_cudaRegisterFatBinary_impl) {
        return NULL;
    }
    if (g_in_hook > 0) {
        return real_fn(fatCubin);
    }

    g_in_hook++;
    /* Never unwrap a __fatBinC_Wrapper_t into raw ELF64 for __cudaRegisterFatBinary */
    const void *effective = intercept_image("cudaRegisterFatBinary", fatCubin, false, NULL);
    void **handle = real_fn((void *)(uintptr_t)effective);
    g_in_hook--;
    return handle;
}
SASSKIT_EXPORT_CUDART_VERSIONS(
    __cudaRegisterFatBinary,
    sasskit_cudaRegisterFatBinary_impl,
    void **,
    (void *fatCubin)
);

static void sasskit_cudaRegisterFatBinaryEnd_impl(void **fatCubinHandle) {
    fn_cudaRegisterFatBinaryEnd_t real_fn = NULL;
    RESOLVE_CUDART_FN(
        g_real_cudaRegisterFatBinaryEnd,
        fn_cudaRegisterFatBinaryEnd_t,
        "__cudaRegisterFatBinaryEnd",
        sasskit_cudaRegisterFatBinaryEnd_impl
    );
    if (real_fn == NULL || real_fn == sasskit_cudaRegisterFatBinaryEnd_impl) {
        return;
    }
    if (g_in_hook > 0) {
        real_fn(fatCubinHandle);
        return;
    }

    g_in_hook++;
    ensure_initialized();
    real_fn(fatCubinHandle);
    g_in_hook--;
}
SASSKIT_EXPORT_CUDART_VERSIONS(
    __cudaRegisterFatBinaryEnd,
    sasskit_cudaRegisterFatBinaryEnd_impl,
    void,
    (void **fatCubinHandle)
);

static void sasskit_cudaRegisterFunction_impl(
    void **fatCubinHandle,
    const char *hostFun,
    char *deviceFun,
    const char *deviceName,
    int thread_limit,
    void *tid,
    void *bid,
    void *bDim,
    void *gDim,
    int *wSize
) {
    fn_cudaRegisterFunction_t real_fn = NULL;
    RESOLVE_CUDART_FN(
        g_real_cudaRegisterFunction,
        fn_cudaRegisterFunction_t,
        "__cudaRegisterFunction",
        sasskit_cudaRegisterFunction_impl
    );
    if (real_fn == NULL || real_fn == sasskit_cudaRegisterFunction_impl) {
        return;
    }
    if (g_in_hook > 0) {
        real_fn(fatCubinHandle, hostFun, deviceFun, deviceName, thread_limit, tid, bid, bDim, gDim, wSize);
        return;
    }

    g_in_hook++;
    ensure_initialized();
    real_fn(fatCubinHandle, hostFun, deviceFun, deviceName, thread_limit, tid, bid, bDim, gDim, wSize);
    g_in_hook--;
}
SASSKIT_EXPORT_CUDART_VERSIONS(
    __cudaRegisterFunction,
    sasskit_cudaRegisterFunction_impl,
    void,
    (
        void **fatCubinHandle,
        const char *hostFun,
        char *deviceFun,
        const char *deviceName,
        int thread_limit,
        void *tid,
        void *bid,
        void *bDim,
        void *gDim,
        int *wSize
    )
);

/* =========================================================================
 * Exported dlsym Interposition (Fast-Path Filtered, Re-entrancy Guarded)
 * ========================================================================= */

static void maybe_override_dlsym_symbol(const char *symbol, void **pfn) {
    void *before = *pfn;
    maybe_override_proc_address(symbol, pfn);
    if (*pfn != before) {
        return;
    }
    if (strcmp(symbol, "cudaGetDriverEntryPoint") == 0) {
        fn_cudaGetDriverEntryPoint_t fn = sasskit_cudaGetDriverEntryPoint_impl;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "cudaGetDriverEntryPoint_ptsz") == 0) {
        fn_cudaGetDriverEntryPoint_t fn = sasskit_cudaGetDriverEntryPoint_ptsz_impl;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "cudaGetDriverEntryPointByVersion") == 0) {
        fn_cudaGetDriverEntryPointByVersion_t fn = sasskit_cudaGetDriverEntryPointByVersion_impl;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "cudaGetDriverEntryPointByVersion_ptsz") == 0) {
        fn_cudaGetDriverEntryPointByVersion_t fn = sasskit_cudaGetDriverEntryPointByVersion_ptsz_impl;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "cudaLibraryLoadData") == 0) {
        fn_cudaLibraryLoadData_t fn = sasskit_cudaLibraryLoadData_impl;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "cudaLibraryLoadFromFile") == 0) {
        fn_cudaLibraryLoadFromFile_t fn = sasskit_cudaLibraryLoadFromFile_impl;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "__cudaRegisterFatBinary") == 0) {
        fn_cudaRegisterFatBinary_t fn = sasskit_cudaRegisterFatBinary_impl;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "__cudaRegisterFatBinaryEnd") == 0) {
        fn_cudaRegisterFatBinaryEnd_t fn = sasskit_cudaRegisterFatBinaryEnd_impl;
        memcpy(pfn, &fn, sizeof(*pfn));
    } else if (strcmp(symbol, "__cudaRegisterFunction") == 0) {
        fn_cudaRegisterFunction_t fn = sasskit_cudaRegisterFunction_impl;
        memcpy(pfn, &fn, sizeof(*pfn));
    }
}

/* Intercept dlsym(dlopen("libcuda.so.1" / "libcudart.so.*"), ...) used by
 * PyTorch 2.x StaticCudaLauncher (torch.compile / Inductor), quack / CuTe-DSL,
 * libcaffe2_nvrtc, cuBLASLt, cuDNN, ctypes, and Triton. */
SASSKIT_EXPORT void *dlsym(void *handle, const char *symbol) {
    fn_dlsym_t real_dlsym = get_real_dlsym();
    if (__builtin_expect(real_dlsym == NULL, 0)) {
        return NULL;
    }
    /* Immediate bypass for recursive calls inside hook/dlopen and RTLD_NEXT lookups. */
    if (__builtin_expect(g_in_hook > 0 || handle == RTLD_NEXT, 0)) {
        return real_dlsym(handle, symbol);
    }
    /* Ultra-fast prefix filter (~1 ns, zero mutex): reject non-CUDA symbols immediately. */
    unsigned char c0 = (unsigned char)symbol[0];
    if (__builtin_expect(
            !((c0 == 'c' && symbol[1] == 'u') ||
              (c0 == '_' && symbol[1] == '_' && symbol[2] == 'c')),
            1)) {
        return real_dlsym(handle, symbol);
    }

    g_in_hook++;
    void *sym = real_dlsym(handle, symbol);
    g_in_hook--;
    if (sym == NULL) {
        return NULL;
    }

    void *out = sym;
    maybe_override_dlsym_symbol(symbol, &out);
    return out;
}
