#ifndef AETHER256_H
#define AETHER256_H

/*
 * Aether-256 v1.0.0 C99 FFI header (`aether256_ffi.dll` / `libaether256_ffi.so` / `aether256_ffi.lib`).
 *
 * General contracts:
 * - Block, key, tweak, and authentication tag sizes are fixed at 32 bytes.
 * - SIV nonce length must satisfy nonce_len <= 32.
 * - Variable-length buffer pointers (nonce, ad, pt, ct, ct_out, pt_out) may be
 *   NULL only when their corresponding length argument is 0.
 * - Input and output buffers must NOT overlap (no pointer aliasing).
 * - On AETHER256_ERR_AUTH_FAILED (-2), decryption functions zeroize pt_out[0..ct_len].
 * - Opaque contexts allocated via *_new() must be released with *_free();
 *   all key schedules inside contexts are securely zeroized on free.
 *   Passing NULL to *_free() is a safe no-op.
 * - Streaming AEAD: individual chunks are authenticated incrementally, but the full
 *   stream is NOT authenticated against truncation until *_finish() returns AETHER256_OK.
 * - Dynamic DLL unload: call aether256_thread_pool_shutdown() before FreeLibrary() / dlclose()
 *   to join all persistent CPU worker threads cleanly.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AETHER256_OK 0
#define AETHER256_ERR_INVALID_ARGS -1
#define AETHER256_ERR_AUTH_FAILED -2
#define AETHER256_ERR_INPUT_TOO_SHORT -3
#define AETHER256_ERR_STREAM_FINISHED -4
#define AETHER256_ERR_STREAM_NOT_FINISHED -5

typedef struct Aether256KeyCtx Aether256KeyCtx;
typedef struct Aether256SivCtx Aether256SivCtx;
typedef struct Aether256StreamEncCtx Aether256StreamEncCtx;
typedef struct Aether256StreamDecCtx Aether256StreamDecCtx;
typedef struct Aether256WideCtx Aether256WideCtx;

/* Return a static NUL-terminated ASCII name of the active SIMD backend ("scalar", "avx2", "avx512", "avx512_gfni"). */
const char *aether256_backend_name(void);

/* Query or cap CPU worker threads (0 = auto hardware parallelism, 1 = single-threaded). */
size_t aether256_get_threads(void);
void aether256_set_threads(size_t threads);
/* Gracefully stop and join persistent CPU worker threads (recommended before FreeLibrary/dlclose). */
void aether256_thread_pool_shutdown(void);

/* Reusable block-cipher key context API (avoids per-call key expansion). */
Aether256KeyCtx *aether256_key_ctx_new(const uint8_t key[32]);
void aether256_key_ctx_free(Aether256KeyCtx *ctx);

int32_t aether256_key_ctx_encrypt_block(
    const Aether256KeyCtx *ctx,
    const uint8_t tweak[32],
    const uint8_t pt[32],
    uint8_t ct_out[32]);

int32_t aether256_key_ctx_decrypt_block(
    const Aether256KeyCtx *ctx,
    const uint8_t tweak[32],
    const uint8_t ct[32],
    uint8_t pt_out[32]);

/* Reusable Aether-SIV-256 context API (avoids per-call key derivation and schedule expansion). */
Aether256SivCtx *aether256_siv_ctx_new(const uint8_t key[32]);
void aether256_siv_ctx_free(Aether256SivCtx *ctx);

int32_t aether256_siv_ctx_encrypt(
    const Aether256SivCtx *ctx,
    const uint8_t *nonce,
    size_t nonce_len,
    const uint8_t *ad,
    size_t ad_len,
    const uint8_t *pt,
    size_t pt_len,
    uint8_t *ct_out,
    uint8_t tag_out[32]);

int32_t aether256_siv_ctx_decrypt(
    const Aether256SivCtx *ctx,
    const uint8_t *nonce,
    size_t nonce_len,
    const uint8_t *ad,
    size_t ad_len,
    const uint8_t *ct,
    size_t ct_len,
    const uint8_t tag[32],
    uint8_t *pt_out);

/* One-shot block-cipher and Aether-SIV-256 functions. */
int32_t aether256_encrypt_block(
    const uint8_t key[32],
    const uint8_t tweak[32],
    const uint8_t pt[32],
    uint8_t ct_out[32]);

int32_t aether256_decrypt_block(
    const uint8_t key[32],
    const uint8_t tweak[32],
    const uint8_t ct[32],
    uint8_t pt_out[32]);

int32_t aether256_siv_encrypt(
    const uint8_t key[32],
    const uint8_t *nonce,
    size_t nonce_len,
    const uint8_t *ad,
    size_t ad_len,
    const uint8_t *pt,
    size_t pt_len,
    uint8_t *ct_out,
    uint8_t tag_out[32]);

int32_t aether256_siv_decrypt(
    const uint8_t key[32],
    const uint8_t *nonce,
    size_t nonce_len,
    const uint8_t *ad,
    size_t ad_len,
    const uint8_t *ct,
    size_t ct_len,
    const uint8_t tag[32],
    uint8_t *pt_out);

/* Chunked, tag-chained Aether-SIV-256 streaming AEAD API (base_nonce_len <= 16). */
Aether256StreamEncCtx *aether256_siv_stream_enc_new(
    const uint8_t key[32],
    const uint8_t *base_nonce,
    size_t base_nonce_len,
    const uint8_t *stream_ad,
    size_t stream_ad_len);
void aether256_siv_stream_enc_free(Aether256StreamEncCtx *ctx);
int32_t aether256_siv_stream_enc_chunk(
    Aether256StreamEncCtx *ctx,
    const uint8_t *pt,
    size_t pt_len,
    int32_t is_final,
    uint8_t *ct_out,
    uint8_t tag_out[32]);
/* Returns AETHER256_OK only if a final chunk (is_final != 0) was emitted; else AETHER256_ERR_STREAM_NOT_FINISHED. */
int32_t aether256_siv_stream_enc_finish(const Aether256StreamEncCtx *ctx);

Aether256StreamDecCtx *aether256_siv_stream_dec_new(
    const uint8_t key[32],
    const uint8_t *base_nonce,
    size_t base_nonce_len,
    const uint8_t *stream_ad,
    size_t stream_ad_len);
void aether256_siv_stream_dec_free(Aether256StreamDecCtx *ctx);
int32_t aether256_siv_stream_dec_chunk(
    Aether256StreamDecCtx *ctx,
    const uint8_t *ct,
    size_t ct_len,
    const uint8_t tag[32],
    int32_t is_final,
    uint8_t *pt_out);
/* Returns AETHER256_OK only if a valid final chunk (is_final != 0) was authenticated (prevents silent truncation). */
int32_t aether256_siv_stream_dec_finish(const Aether256StreamDecCtx *ctx);

/* Length-preserving unauthenticated HCTR2-inspired Aether-Wide-256 API (STPRP design goal; data_len >= 32, tweak_len <= 32). */
Aether256WideCtx *aether256_wide_ctx_new(const uint8_t key[32]);
void aether256_wide_ctx_free(Aether256WideCtx *ctx);
int32_t aether256_wide_ctx_encrypt(
    const Aether256WideCtx *ctx,
    const uint8_t *tweak,
    size_t tweak_len,
    const uint8_t *pt,
    size_t data_len,
    uint8_t *ct_out);
int32_t aether256_wide_ctx_decrypt(
    const Aether256WideCtx *ctx,
    const uint8_t *tweak,
    size_t tweak_len,
    const uint8_t *ct,
    size_t data_len,
    uint8_t *pt_out);

/* Multi-threaded in-place batch sector encryption/decryption (sector_size >= 32, tweaks_32xN = sector_count * 32 B). */
int32_t aether256_wide_ctx_encrypt_sectors(
    const Aether256WideCtx *ctx,
    const uint8_t *tweaks_32xN,
    size_t sector_count,
    size_t sector_size,
    uint8_t *sectors_inout);
int32_t aether256_wide_ctx_decrypt_sectors(
    const Aether256WideCtx *ctx,
    const uint8_t *tweaks_32xN,
    size_t sector_count,
    size_t sector_size,
    uint8_t *sectors_inout);

#ifdef __cplusplus
}
#endif

#endif /* AETHER256_H */
