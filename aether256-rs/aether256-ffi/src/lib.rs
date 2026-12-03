//! C-ABI FFI surface for Aether-256 v0.5 and Aether-SIV-256.

use core::ffi::c_char;
use core::slice;

use aether256::parallel::{active_threads, set_max_threads, shutdown_pool};
use aether256::scalar;
use aether256::siv::{
    resolve_backend, AetherSiv256, AetherSivStreamDecryptor, AetherSivStreamEncryptor, Backend,
    Error,
};
use aether256::state::{zeroize_bytes, zeroize_states, State, DEFAULT_ROUNDS};
use aether256::wide::AetherWide256;

pub const AETHER256_OK: i32 = 0;
pub const AETHER256_ERR_INVALID_ARGS: i32 = -1;
pub const AETHER256_ERR_AUTH_FAILED: i32 = -2;
pub const AETHER256_ERR_INPUT_TOO_SHORT: i32 = -3;
pub const AETHER256_ERR_STREAM_FINISHED: i32 = -4;
pub const AETHER256_ERR_STREAM_NOT_FINISHED: i32 = -5;

static BACKEND_SCALAR: &[u8] = b"scalar\0";
static BACKEND_AVX2: &[u8] = b"avx2\0";
static BACKEND_AVX512: &[u8] = b"avx512\0";
static BACKEND_AVX512_GFNI: &[u8] = b"avx512_gfni\0";

/// Opaque reusable key schedule handle for repeated block operations.
pub struct Aether256KeyCtx {
    rks: [State; DEFAULT_ROUNDS + 1],
}

impl Drop for Aether256KeyCtx {
    fn drop(&mut self) {
        zeroize_states(&mut self.rks);
    }
}

/// Opaque reusable Aether-SIV-256 context handle.
pub struct Aether256SivCtx {
    inner: AetherSiv256,
}

/// Return a NUL-terminated ASCII string naming the active runtime SIMD backend.
#[no_mangle]
pub extern "C" fn aether256_backend_name() -> *const c_char {
    match resolve_backend(Backend::Auto).name() {
        "avx512_gfni" => BACKEND_AVX512_GFNI.as_ptr() as *const c_char,
        "avx512" => BACKEND_AVX512.as_ptr() as *const c_char,
        "avx2" => BACKEND_AVX2.as_ptr() as *const c_char,
        _ => BACKEND_SCALAR.as_ptr() as *const c_char,
    }
}

/// Return the effective active CPU thread count (`>= 1`).
#[no_mangle]
pub extern "C" fn aether256_get_threads() -> usize {
    active_threads()
}

/// Configure maximum CPU worker threads (`0` = auto, `1` = single-threaded, `N >= 2` = cap to `N`).
#[no_mangle]
pub extern "C" fn aether256_set_threads(threads: usize) {
    set_max_threads(threads);
}

/// Gracefully stop and join all persistent CPU worker threads (recommended before DLL unload).
#[no_mangle]
pub extern "C" fn aether256_thread_pool_shutdown() {
    shutdown_pool();
}

/// Allocate a reusable key context for a 32-byte `key`. Returns NULL if `key` is NULL.
///
/// # Safety
/// `key` must be NULL or point to 32 valid readable bytes.
#[no_mangle]
pub unsafe extern "C" fn aether256_key_ctx_new(key: *const u8) -> *mut Aether256KeyCtx {
    if key.is_null() {
        return core::ptr::null_mut();
    }
    let k: &[u8; 32] = slice::from_raw_parts(key, 32).try_into().unwrap();
    let rks = scalar::expand_key(k);
    Box::into_raw(Box::new(Aether256KeyCtx { rks }))
}

/// Free a key context allocated by `aether256_key_ctx_new`. Passing NULL is a safe no-op.
///
/// # Safety
/// `ctx` must be NULL or a live pointer previously returned by `aether256_key_ctx_new`.
#[no_mangle]
pub unsafe extern "C" fn aether256_key_ctx_free(ctx: *mut Aether256KeyCtx) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

/// Encrypt one 32-byte block using a reusable key context.
///
/// # Safety
/// `ctx` must be a valid pointer from `aether256_key_ctx_new`; `tweak`, `pt`, and `ct_out`
/// must point to 32 valid non-overlapping bytes.
#[no_mangle]
pub unsafe extern "C" fn aether256_key_ctx_encrypt_block(
    ctx: *const Aether256KeyCtx,
    tweak: *const u8,
    pt: *const u8,
    ct_out: *mut u8,
) -> i32 {
    if ctx.is_null() || tweak.is_null() || pt.is_null() || ct_out.is_null() {
        return AETHER256_ERR_INVALID_ARGS;
    }
    let ctx_ref = &*ctx;
    let t: &[u8; 32] = slice::from_raw_parts(tweak, 32).try_into().unwrap();
    let p: &[u8; 32] = slice::from_raw_parts(pt, 32).try_into().unwrap();
    let mut out = scalar::encrypt_block_with_rks(&ctx_ref.rks, t, p);
    slice::from_raw_parts_mut(ct_out, 32).copy_from_slice(&out);
    zeroize_bytes(&mut out);
    AETHER256_OK
}

/// Decrypt one 32-byte block using a reusable key context.
///
/// # Safety
/// `ctx` must be a valid pointer from `aether256_key_ctx_new`; `tweak`, `ct`, and `pt_out`
/// must point to 32 valid non-overlapping bytes.
#[no_mangle]
pub unsafe extern "C" fn aether256_key_ctx_decrypt_block(
    ctx: *const Aether256KeyCtx,
    tweak: *const u8,
    ct: *const u8,
    pt_out: *mut u8,
) -> i32 {
    if ctx.is_null() || tweak.is_null() || ct.is_null() || pt_out.is_null() {
        return AETHER256_ERR_INVALID_ARGS;
    }
    let ctx_ref = &*ctx;
    let t: &[u8; 32] = slice::from_raw_parts(tweak, 32).try_into().unwrap();
    let c: &[u8; 32] = slice::from_raw_parts(ct, 32).try_into().unwrap();
    let mut out = scalar::decrypt_block_with_rks(&ctx_ref.rks, t, c);
    slice::from_raw_parts_mut(pt_out, 32).copy_from_slice(&out);
    zeroize_bytes(&mut out);
    AETHER256_OK
}

/// Allocate a reusable Aether-SIV-256 context for a 32-byte `key`. Returns NULL if `key` is NULL.
///
/// # Safety
/// `key` must be NULL or point to 32 valid readable bytes.
#[no_mangle]
pub unsafe extern "C" fn aether256_siv_ctx_new(key: *const u8) -> *mut Aether256SivCtx {
    if key.is_null() {
        return core::ptr::null_mut();
    }
    let k: &[u8; 32] = slice::from_raw_parts(key, 32).try_into().unwrap();
    Box::into_raw(Box::new(Aether256SivCtx {
        inner: AetherSiv256::new(k),
    }))
}

/// Free a SIV context allocated by `aether256_siv_ctx_new`. Passing NULL is a safe no-op.
///
/// # Safety
/// `ctx` must be NULL or a live pointer previously returned by `aether256_siv_ctx_new`.
#[no_mangle]
pub unsafe extern "C" fn aether256_siv_ctx_free(ctx: *mut Aether256SivCtx) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

/// Authenticate and encrypt `pt_len` bytes using a reusable Aether-SIV-256 context.
///
/// # Safety
/// `ctx` must be a valid pointer from `aether256_siv_ctx_new`. Pointers with nonzero lengths
/// must reference valid non-overlapping memory; `tag_out` must point to 32 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn aether256_siv_ctx_encrypt(
    ctx: *const Aether256SivCtx,
    nonce: *const u8,
    nonce_len: usize,
    ad: *const u8,
    ad_len: usize,
    pt: *const u8,
    pt_len: usize,
    ct_out: *mut u8,
    tag_out: *mut u8,
) -> i32 {
    if ctx.is_null() || tag_out.is_null() || nonce_len > 32 {
        return AETHER256_ERR_INVALID_ARGS;
    }
    if (nonce_len > 0 && nonce.is_null())
        || (ad_len > 0 && ad.is_null())
        || (pt_len > 0 && (pt.is_null() || ct_out.is_null()))
    {
        return AETHER256_ERR_INVALID_ARGS;
    }
    let ctx_ref = &*ctx;
    let n = if nonce_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(nonce, nonce_len)
    };
    let a = if ad_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ad, ad_len)
    };
    let p = if pt_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(pt, pt_len)
    };

    match ctx_ref.inner.encrypt(n, a, p) {
        Ok((mut ct, mut tag)) => {
            if pt_len > 0 {
                slice::from_raw_parts_mut(ct_out, pt_len).copy_from_slice(&ct);
                zeroize_bytes(&mut ct);
            }
            slice::from_raw_parts_mut(tag_out, 32).copy_from_slice(&tag);
            zeroize_bytes(&mut tag);
            AETHER256_OK
        }
        Err(_) => AETHER256_ERR_INVALID_ARGS,
    }
}

/// Decrypt and verify `ct_len` bytes using a reusable Aether-SIV-256 context.
///
/// # Safety
/// `ctx` must be a valid pointer from `aether256_siv_ctx_new`. Pointers with nonzero lengths
/// must reference valid non-overlapping memory; `tag` must point to 32 readable bytes.
#[no_mangle]
pub unsafe extern "C" fn aether256_siv_ctx_decrypt(
    ctx: *const Aether256SivCtx,
    nonce: *const u8,
    nonce_len: usize,
    ad: *const u8,
    ad_len: usize,
    ct: *const u8,
    ct_len: usize,
    tag: *const u8,
    pt_out: *mut u8,
) -> i32 {
    if ctx.is_null() || tag.is_null() || nonce_len > 32 {
        return AETHER256_ERR_INVALID_ARGS;
    }
    if (nonce_len > 0 && nonce.is_null())
        || (ad_len > 0 && ad.is_null())
        || (ct_len > 0 && (ct.is_null() || pt_out.is_null()))
    {
        return AETHER256_ERR_INVALID_ARGS;
    }
    let ctx_ref = &*ctx;
    let t: &[u8; 32] = slice::from_raw_parts(tag, 32).try_into().unwrap();
    let n = if nonce_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(nonce, nonce_len)
    };
    let a = if ad_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ad, ad_len)
    };
    let c = if ct_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ct, ct_len)
    };

    match ctx_ref.inner.decrypt(n, a, c, t) {
        Ok(mut pt) => {
            if ct_len > 0 {
                slice::from_raw_parts_mut(pt_out, ct_len).copy_from_slice(&pt);
                zeroize_bytes(&mut pt);
            }
            AETHER256_OK
        }
        Err(Error::AuthFailed) => {
            if ct_len > 0 {
                zeroize_bytes(slice::from_raw_parts_mut(pt_out, ct_len));
            }
            AETHER256_ERR_AUTH_FAILED
        }
        Err(_) => AETHER256_ERR_INVALID_ARGS,
    }
}

/// Encrypt one 32-byte block under 32-byte `key` and 32-byte `tweak` (one-shot).
///
/// # Safety
/// `key`, `tweak`, `pt`, and `ct_out` must point to 32 valid non-overlapping bytes.
#[no_mangle]
pub unsafe extern "C" fn aether256_encrypt_block(
    key: *const u8,
    tweak: *const u8,
    pt: *const u8,
    ct_out: *mut u8,
) -> i32 {
    if key.is_null() || tweak.is_null() || pt.is_null() || ct_out.is_null() {
        return AETHER256_ERR_INVALID_ARGS;
    }
    let k: &[u8; 32] = slice::from_raw_parts(key, 32).try_into().unwrap();
    let t: &[u8; 32] = slice::from_raw_parts(tweak, 32).try_into().unwrap();
    let p: &[u8; 32] = slice::from_raw_parts(pt, 32).try_into().unwrap();
    let mut out = scalar::encrypt_block(k, t, p);
    slice::from_raw_parts_mut(ct_out, 32).copy_from_slice(&out);
    zeroize_bytes(&mut out);
    AETHER256_OK
}

/// Decrypt one 32-byte block under 32-byte `key` and 32-byte `tweak` (one-shot).
///
/// # Safety
/// `key`, `tweak`, `ct`, and `pt_out` must point to 32 valid non-overlapping bytes.
#[no_mangle]
pub unsafe extern "C" fn aether256_decrypt_block(
    key: *const u8,
    tweak: *const u8,
    ct: *const u8,
    pt_out: *mut u8,
) -> i32 {
    if key.is_null() || tweak.is_null() || ct.is_null() || pt_out.is_null() {
        return AETHER256_ERR_INVALID_ARGS;
    }
    let k: &[u8; 32] = slice::from_raw_parts(key, 32).try_into().unwrap();
    let t: &[u8; 32] = slice::from_raw_parts(tweak, 32).try_into().unwrap();
    let c: &[u8; 32] = slice::from_raw_parts(ct, 32).try_into().unwrap();
    let mut out = scalar::decrypt_block(k, t, c);
    slice::from_raw_parts_mut(pt_out, 32).copy_from_slice(&out);
    zeroize_bytes(&mut out);
    AETHER256_OK
}

/// Authenticate and encrypt `pt_len` bytes with Aether-SIV-256 (one-shot).
///
/// # Safety
/// Pointers with nonzero lengths must reference readable/writable non-overlapping memory;
/// `key` is 32 bytes, `tag_out` is 32 bytes.
#[no_mangle]
pub unsafe extern "C" fn aether256_siv_encrypt(
    key: *const u8,
    nonce: *const u8,
    nonce_len: usize,
    ad: *const u8,
    ad_len: usize,
    pt: *const u8,
    pt_len: usize,
    ct_out: *mut u8,
    tag_out: *mut u8,
) -> i32 {
    if key.is_null() || tag_out.is_null() || nonce_len > 32 {
        return AETHER256_ERR_INVALID_ARGS;
    }
    if (nonce_len > 0 && nonce.is_null())
        || (ad_len > 0 && ad.is_null())
        || (pt_len > 0 && (pt.is_null() || ct_out.is_null()))
    {
        return AETHER256_ERR_INVALID_ARGS;
    }
    let k: &[u8; 32] = slice::from_raw_parts(key, 32).try_into().unwrap();
    let n = if nonce_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(nonce, nonce_len)
    };
    let a = if ad_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ad, ad_len)
    };
    let p = if pt_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(pt, pt_len)
    };

    let ctx = AetherSiv256::new(k);
    match ctx.encrypt(n, a, p) {
        Ok((mut ct, mut tag)) => {
            if pt_len > 0 {
                slice::from_raw_parts_mut(ct_out, pt_len).copy_from_slice(&ct);
                zeroize_bytes(&mut ct);
            }
            slice::from_raw_parts_mut(tag_out, 32).copy_from_slice(&tag);
            zeroize_bytes(&mut tag);
            AETHER256_OK
        }
        Err(_) => AETHER256_ERR_INVALID_ARGS,
    }
}

/// Decrypt and verify `ct_len` bytes with Aether-SIV-256 (one-shot).
///
/// # Safety
/// Pointers with nonzero lengths must reference readable/writable non-overlapping memory;
/// `key` and `tag` are 32 bytes.
#[no_mangle]
pub unsafe extern "C" fn aether256_siv_decrypt(
    key: *const u8,
    nonce: *const u8,
    nonce_len: usize,
    ad: *const u8,
    ad_len: usize,
    ct: *const u8,
    ct_len: usize,
    tag: *const u8,
    pt_out: *mut u8,
) -> i32 {
    if key.is_null() || tag.is_null() || nonce_len > 32 {
        return AETHER256_ERR_INVALID_ARGS;
    }
    if (nonce_len > 0 && nonce.is_null())
        || (ad_len > 0 && ad.is_null())
        || (ct_len > 0 && (ct.is_null() || pt_out.is_null()))
    {
        return AETHER256_ERR_INVALID_ARGS;
    }
    let k: &[u8; 32] = slice::from_raw_parts(key, 32).try_into().unwrap();
    let t: &[u8; 32] = slice::from_raw_parts(tag, 32).try_into().unwrap();
    let n = if nonce_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(nonce, nonce_len)
    };
    let a = if ad_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ad, ad_len)
    };
    let c = if ct_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ct, ct_len)
    };

    let ctx = AetherSiv256::new(k);
    match ctx.decrypt(n, a, c, t) {
        Ok(mut pt) => {
            if ct_len > 0 {
                slice::from_raw_parts_mut(pt_out, ct_len).copy_from_slice(&pt);
                zeroize_bytes(&mut pt);
            }
            AETHER256_OK
        }
        Err(Error::AuthFailed) => {
            if ct_len > 0 {
                zeroize_bytes(slice::from_raw_parts_mut(pt_out, ct_len));
            }
            AETHER256_ERR_AUTH_FAILED
        }
        Err(_) => AETHER256_ERR_INVALID_ARGS,
    }
}

/// Opaque reusable Aether-SIV-256 streaming encryptor context.
pub struct Aether256StreamEncCtx {
    inner: AetherSivStreamEncryptor,
}

/// Opaque reusable Aether-SIV-256 streaming decryptor context.
pub struct Aether256StreamDecCtx {
    inner: AetherSivStreamDecryptor,
}

/// Opaque reusable Aether-Wide-256 wide-block cipher context.
pub struct Aether256WideCtx {
    inner: AetherWide256,
}

/// Create a chunked, tag-chained Aether-SIV-256 streaming encryptor (`base_nonce_len <= 16`).
///
/// # Safety
/// `key` must point to 32 valid bytes. `base_nonce` and `stream_ad` must be valid for their lengths
/// when non-zero. Returns null on invalid arguments.
#[no_mangle]
pub unsafe extern "C" fn aether256_siv_stream_enc_new(
    key: *const u8,
    base_nonce: *const u8,
    base_nonce_len: usize,
    stream_ad: *const u8,
    stream_ad_len: usize,
) -> *mut Aether256StreamEncCtx {
    if key.is_null()
        || base_nonce_len > 16
        || (base_nonce_len > 0 && base_nonce.is_null())
        || (stream_ad_len > 0 && stream_ad.is_null())
    {
        return core::ptr::null_mut();
    }
    let k: &[u8; 32] = &*(key as *const [u8; 32]);
    let bn = if base_nonce_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(base_nonce, base_nonce_len)
    };
    let ad = if stream_ad_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(stream_ad, stream_ad_len)
    };
    match AetherSivStreamEncryptor::new(k, bn, ad) {
        Ok(inner) => Box::into_raw(Box::new(Aether256StreamEncCtx { inner })),
        Err(_) => core::ptr::null_mut(),
    }
}

/// Free and zeroize an Aether-SIV-256 streaming encryptor context. Null-safe.
///
/// # Safety
/// `ctx` must be null or a pointer returned by `aether256_siv_stream_enc_new`.
#[no_mangle]
pub unsafe extern "C" fn aether256_siv_stream_enc_free(ctx: *mut Aether256StreamEncCtx) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

/// Encrypt one streaming chunk and write its ciphertext and 32-byte tag.
///
/// # Safety
/// `ctx` must be a valid non-null pointer from `aether256_siv_stream_enc_new`.
/// `tag_out` must point to 32 writable bytes; `pt` and `ct_out` must be valid for `pt_len` bytes
/// when `pt_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn aether256_siv_stream_enc_chunk(
    ctx: *mut Aether256StreamEncCtx,
    pt: *const u8,
    pt_len: usize,
    is_final: i32,
    ct_out: *mut u8,
    tag_out: *mut u8,
) -> i32 {
    if ctx.is_null()
        || tag_out.is_null()
        || (pt_len > 0 && (pt.is_null() || ct_out.is_null()))
    {
        return AETHER256_ERR_INVALID_ARGS;
    }
    let ctx_ref = &mut *ctx;
    let p = if pt_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(pt, pt_len)
    };
    match ctx_ref.inner.encrypt_chunk(p, is_final != 0) {
        Ok((mut ct, mut tag)) => {
            if pt_len > 0 {
                slice::from_raw_parts_mut(ct_out, pt_len).copy_from_slice(&ct);
                zeroize_bytes(&mut ct);
            }
            slice::from_raw_parts_mut(tag_out, 32).copy_from_slice(&tag);
            zeroize_bytes(&mut tag);
            AETHER256_OK
        }
        Err(Error::StreamFinished) => AETHER256_ERR_STREAM_FINISHED,
        Err(_) => AETHER256_ERR_INVALID_ARGS,
    }
}

/// Verify that a final chunk (`is_final != 0`) was emitted by the streaming encryptor.
///
/// # Safety
/// `ctx` must be a valid non-null pointer from `aether256_siv_stream_enc_new`.
#[no_mangle]
pub unsafe extern "C" fn aether256_siv_stream_enc_finish(ctx: *const Aether256StreamEncCtx) -> i32 {
    if ctx.is_null() {
        return AETHER256_ERR_INVALID_ARGS;
    }
    match (*ctx).inner.finish() {
        Ok(()) => AETHER256_OK,
        Err(Error::StreamNotFinished) => AETHER256_ERR_STREAM_NOT_FINISHED,
        Err(_) => AETHER256_ERR_INVALID_ARGS,
    }
}

/// Create a chunked, tag-chained Aether-SIV-256 streaming decryptor (`base_nonce_len <= 16`).
///
/// # Safety
/// `key` must point to 32 valid bytes. `base_nonce` and `stream_ad` must be valid for their lengths
/// when non-zero. Returns null on invalid arguments.
#[no_mangle]
pub unsafe extern "C" fn aether256_siv_stream_dec_new(
    key: *const u8,
    base_nonce: *const u8,
    base_nonce_len: usize,
    stream_ad: *const u8,
    stream_ad_len: usize,
) -> *mut Aether256StreamDecCtx {
    if key.is_null()
        || base_nonce_len > 16
        || (base_nonce_len > 0 && base_nonce.is_null())
        || (stream_ad_len > 0 && stream_ad.is_null())
    {
        return core::ptr::null_mut();
    }
    let k: &[u8; 32] = &*(key as *const [u8; 32]);
    let bn = if base_nonce_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(base_nonce, base_nonce_len)
    };
    let ad = if stream_ad_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(stream_ad, stream_ad_len)
    };
    match AetherSivStreamDecryptor::new(k, bn, ad) {
        Ok(inner) => Box::into_raw(Box::new(Aether256StreamDecCtx { inner })),
        Err(_) => core::ptr::null_mut(),
    }
}

/// Free and zeroize an Aether-SIV-256 streaming decryptor context. Null-safe.
///
/// # Safety
/// `ctx` must be null or a pointer returned by `aether256_siv_stream_dec_new`.
#[no_mangle]
pub unsafe extern "C" fn aether256_siv_stream_dec_free(ctx: *mut Aether256StreamDecCtx) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

/// Decrypt and authenticate one streaming chunk. Zeroizes `pt_out` on authentication failure.
///
/// # Safety
/// `ctx` must be a valid non-null pointer from `aether256_siv_stream_dec_new`.
/// `tag` must point to 32 readable bytes; `ct` and `pt_out` must be valid for `ct_len` bytes
/// when `ct_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn aether256_siv_stream_dec_chunk(
    ctx: *mut Aether256StreamDecCtx,
    ct: *const u8,
    ct_len: usize,
    tag: *const u8,
    is_final: i32,
    pt_out: *mut u8,
) -> i32 {
    if ctx.is_null()
        || tag.is_null()
        || (ct_len > 0 && (ct.is_null() || pt_out.is_null()))
    {
        return AETHER256_ERR_INVALID_ARGS;
    }
    let ctx_ref = &mut *ctx;
    let c = if ct_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ct, ct_len)
    };
    let t: &[u8; 32] = &*(tag as *const [u8; 32]);
    match ctx_ref.inner.decrypt_chunk(c, t, is_final != 0) {
        Ok(mut pt) => {
            if ct_len > 0 {
                slice::from_raw_parts_mut(pt_out, ct_len).copy_from_slice(&pt);
                zeroize_bytes(&mut pt);
            }
            AETHER256_OK
        }
        Err(Error::AuthFailed) => {
            if ct_len > 0 {
                zeroize_bytes(slice::from_raw_parts_mut(pt_out, ct_len));
            }
            AETHER256_ERR_AUTH_FAILED
        }
        Err(Error::StreamFinished) => AETHER256_ERR_STREAM_FINISHED,
        Err(_) => AETHER256_ERR_INVALID_ARGS,
    }
}

/// Verify that a valid final chunk (`is_final != 0`) was authenticated (prevents silent truncation).
///
/// # Safety
/// `ctx` must be a valid non-null pointer from `aether256_siv_stream_dec_new`.
#[no_mangle]
pub unsafe extern "C" fn aether256_siv_stream_dec_finish(ctx: *const Aether256StreamDecCtx) -> i32 {
    if ctx.is_null() {
        return AETHER256_ERR_INVALID_ARGS;
    }
    match (*ctx).inner.finish() {
        Ok(()) => AETHER256_OK,
        Err(Error::StreamNotFinished) => AETHER256_ERR_STREAM_NOT_FINISHED,
        Err(_) => AETHER256_ERR_INVALID_ARGS,
    }
}

/// Create a reusable Aether-Wide-256 wide-block tweakable cipher context.
///
/// # Safety
/// `key` must point to 32 valid bytes. Returns null if `key` is null.
#[no_mangle]
pub unsafe extern "C" fn aether256_wide_ctx_new(key: *const u8) -> *mut Aether256WideCtx {
    if key.is_null() {
        return core::ptr::null_mut();
    }
    let k: &[u8; 32] = &*(key as *const [u8; 32]);
    Box::into_raw(Box::new(Aether256WideCtx {
        inner: AetherWide256::new(k),
    }))
}

/// Free and zeroize an Aether-Wide-256 context. Null-safe.
///
/// # Safety
/// `ctx` must be null or a pointer returned by `aether256_wide_ctx_new`.
#[no_mangle]
pub unsafe extern "C" fn aether256_wide_ctx_free(ctx: *mut Aether256WideCtx) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

/// Encrypt a wide message (`data_len >= 32`, `tweak_len <= 32`) with Aether-Wide-256.
///
/// # Safety
/// `ctx` must be a valid non-null pointer from `aether256_wide_ctx_new`.
/// `pt` and `ct_out` must be valid for `data_len` bytes; `tweak` must be valid for `tweak_len`
/// bytes when `tweak_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn aether256_wide_ctx_encrypt(
    ctx: *const Aether256WideCtx,
    tweak: *const u8,
    tweak_len: usize,
    pt: *const u8,
    data_len: usize,
    ct_out: *mut u8,
) -> i32 {
    if ctx.is_null()
        || pt.is_null()
        || ct_out.is_null()
        || tweak_len > 32
        || (tweak_len > 0 && tweak.is_null())
    {
        return AETHER256_ERR_INVALID_ARGS;
    }
    if data_len < 32 {
        return AETHER256_ERR_INPUT_TOO_SHORT;
    }
    let ctx_ref = &*ctx;
    let tw = if tweak_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(tweak, tweak_len)
    };
    let p = slice::from_raw_parts(pt, data_len);
    match ctx_ref.inner.encrypt(tw, p) {
        Ok(mut ct) => {
            slice::from_raw_parts_mut(ct_out, data_len).copy_from_slice(&ct);
            zeroize_bytes(&mut ct);
            AETHER256_OK
        }
        Err(Error::InputTooShort) => AETHER256_ERR_INPUT_TOO_SHORT,
        Err(_) => AETHER256_ERR_INVALID_ARGS,
    }
}

/// Decrypt a wide message (`data_len >= 32`, `tweak_len <= 32`) with Aether-Wide-256.
///
/// # Safety
/// `ctx` must be a valid non-null pointer from `aether256_wide_ctx_new`.
/// `ct` and `pt_out` must be valid for `data_len` bytes; `tweak` must be valid for `tweak_len`
/// bytes when `tweak_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn aether256_wide_ctx_decrypt(
    ctx: *const Aether256WideCtx,
    tweak: *const u8,
    tweak_len: usize,
    ct: *const u8,
    data_len: usize,
    pt_out: *mut u8,
) -> i32 {
    if ctx.is_null()
        || ct.is_null()
        || pt_out.is_null()
        || tweak_len > 32
        || (tweak_len > 0 && tweak.is_null())
    {
        return AETHER256_ERR_INVALID_ARGS;
    }
    if data_len < 32 {
        return AETHER256_ERR_INPUT_TOO_SHORT;
    }
    let ctx_ref = &*ctx;
    let tw = if tweak_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(tweak, tweak_len)
    };
    let c = slice::from_raw_parts(ct, data_len);
    match ctx_ref.inner.decrypt(tw, c) {
        Ok(mut pt) => {
            slice::from_raw_parts_mut(pt_out, data_len).copy_from_slice(&pt);
            zeroize_bytes(&mut pt);
            AETHER256_OK
        }
        Err(Error::InputTooShort) => AETHER256_ERR_INPUT_TOO_SHORT,
        Err(_) => AETHER256_ERR_INVALID_ARGS,
    }
}

/// Encrypt a contiguous batch of equal-sized sectors in place (`sector_size >= 32`).
///
/// # Safety
/// `ctx` must be a valid non-null pointer from `aether256_wide_ctx_new`.
/// When `sector_count > 0`, `tweaks_32x_n` must point to `sector_count * 32` readable bytes and
/// `sectors_inout` must point to `sector_count * sector_size` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn aether256_wide_ctx_encrypt_sectors(
    ctx: *const Aether256WideCtx,
    tweaks_32x_n: *const u8,
    sector_count: usize,
    sector_size: usize,
    sectors_inout: *mut u8,
) -> i32 {
    if ctx.is_null() {
        return AETHER256_ERR_INVALID_ARGS;
    }
    if sector_size < 32 {
        return AETHER256_ERR_INPUT_TOO_SHORT;
    }
    if sector_count == 0 {
        return AETHER256_OK;
    }
    if tweaks_32x_n.is_null() || sectors_inout.is_null() {
        return AETHER256_ERR_INVALID_ARGS;
    }
    let total_bytes = match sector_count.checked_mul(sector_size) {
        Some(n) => n,
        None => return AETHER256_ERR_INVALID_ARGS,
    };
    let ctx_ref = &*ctx;
    let tweaks = slice::from_raw_parts(tweaks_32x_n as *const [u8; 32], sector_count);
    let sectors = slice::from_raw_parts_mut(sectors_inout, total_bytes);
    match ctx_ref.inner.encrypt_sectors(tweaks, sectors, sector_size) {
        Ok(()) => AETHER256_OK,
        Err(Error::InputTooShort) => AETHER256_ERR_INPUT_TOO_SHORT,
        Err(_) => AETHER256_ERR_INVALID_ARGS,
    }
}

/// Decrypt a contiguous batch of equal-sized sectors in place (`sector_size >= 32`).
///
/// # Safety
/// `ctx` must be a valid non-null pointer from `aether256_wide_ctx_new`.
/// When `sector_count > 0`, `tweaks_32x_n` must point to `sector_count * 32` readable bytes and
/// `sectors_inout` must point to `sector_count * sector_size` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn aether256_wide_ctx_decrypt_sectors(
    ctx: *const Aether256WideCtx,
    tweaks_32x_n: *const u8,
    sector_count: usize,
    sector_size: usize,
    sectors_inout: *mut u8,
) -> i32 {
    if ctx.is_null() {
        return AETHER256_ERR_INVALID_ARGS;
    }
    if sector_size < 32 {
        return AETHER256_ERR_INPUT_TOO_SHORT;
    }
    if sector_count == 0 {
        return AETHER256_OK;
    }
    if tweaks_32x_n.is_null() || sectors_inout.is_null() {
        return AETHER256_ERR_INVALID_ARGS;
    }
    let total_bytes = match sector_count.checked_mul(sector_size) {
        Some(n) => n,
        None => return AETHER256_ERR_INVALID_ARGS,
    };
    let ctx_ref = &*ctx;
    let tweaks = slice::from_raw_parts(tweaks_32x_n as *const [u8; 32], sector_count);
    let sectors = slice::from_raw_parts_mut(sectors_inout, total_bytes);
    match ctx_ref.inner.decrypt_sectors(tweaks, sectors, sector_size) {
        Ok(()) => AETHER256_OK,
        Err(Error::InputTooShort) => AETHER256_ERR_INPUT_TOO_SHORT,
        Err(_) => AETHER256_ERR_INVALID_ARGS,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aether256::scalar;

    #[test]
    fn test_ffi_reusable_contexts_and_null_guards() {
        let key = [0x42u8; 32];
        let tweak = [0x17u8; 32];
        let pt = [0x99u8; 32];

        unsafe {
            assert!(aether256_key_ctx_new(core::ptr::null()).is_null());
            assert!(aether256_siv_ctx_new(core::ptr::null()).is_null());
            aether256_key_ctx_free(core::ptr::null_mut());
            aether256_siv_ctx_free(core::ptr::null_mut());

            let kctx = aether256_key_ctx_new(key.as_ptr());
            assert!(!kctx.is_null());
            let mut ct = [0u8; 32];
            let mut dec = [0u8; 32];
            assert_eq!(
                aether256_key_ctx_encrypt_block(
                    core::ptr::null(),
                    tweak.as_ptr(),
                    pt.as_ptr(),
                    ct.as_mut_ptr(),
                ),
                AETHER256_ERR_INVALID_ARGS
            );
            assert_eq!(
                aether256_key_ctx_encrypt_block(
                    kctx,
                    tweak.as_ptr(),
                    pt.as_ptr(),
                    ct.as_mut_ptr(),
                ),
                AETHER256_OK
            );
            assert_eq!(ct, scalar::encrypt_block(&key, &tweak, &pt));
            assert_eq!(
                aether256_key_ctx_decrypt_block(
                    kctx,
                    tweak.as_ptr(),
                    ct.as_ptr(),
                    dec.as_mut_ptr(),
                ),
                AETHER256_OK
            );
            assert_eq!(dec, pt);
            aether256_key_ctx_free(kctx);

            let sctx = aether256_siv_ctx_new(key.as_ptr());
            assert!(!sctx.is_null());
            let nonce = [0xA5u8; 16];
            let ad = b"header";
            let msg = b"Reusable SIV context verification payload";
            let mut siv_ct = vec![0u8; msg.len()];
            let mut tag = [0u8; 32];
            assert_eq!(
                aether256_siv_ctx_encrypt(
                    core::ptr::null(),
                    nonce.as_ptr(),
                    nonce.len(),
                    ad.as_ptr(),
                    ad.len(),
                    msg.as_ptr(),
                    msg.len(),
                    siv_ct.as_mut_ptr(),
                    tag.as_mut_ptr(),
                ),
                AETHER256_ERR_INVALID_ARGS
            );
            assert_eq!(
                aether256_siv_ctx_encrypt(
                    sctx,
                    nonce.as_ptr(),
                    nonce.len(),
                    ad.as_ptr(),
                    ad.len(),
                    msg.as_ptr(),
                    msg.len(),
                    siv_ct.as_mut_ptr(),
                    tag.as_mut_ptr(),
                ),
                AETHER256_OK
            );
            let mut siv_pt = vec![0xFFu8; msg.len()];
            assert_eq!(
                aether256_siv_ctx_decrypt(
                    sctx,
                    nonce.as_ptr(),
                    nonce.len(),
                    ad.as_ptr(),
                    ad.len(),
                    siv_ct.as_ptr(),
                    siv_ct.len(),
                    tag.as_ptr(),
                    siv_pt.as_mut_ptr(),
                ),
                AETHER256_OK
            );
            assert_eq!(&siv_pt[..], msg);

            let mut bad_tag = tag;
            bad_tag[0] ^= 0x01;
            assert_eq!(
                aether256_siv_ctx_decrypt(
                    sctx,
                    nonce.as_ptr(),
                    nonce.len(),
                    ad.as_ptr(),
                    ad.len(),
                    siv_ct.as_ptr(),
                    siv_ct.len(),
                    bad_tag.as_ptr(),
                    siv_pt.as_mut_ptr(),
                ),
                AETHER256_ERR_AUTH_FAILED
            );
            assert!(
                siv_pt.iter().all(|&b| b == 0),
                "FFI SIV ctx failed to zeroize pt_out on auth failure"
            );
            aether256_siv_ctx_free(sctx);

            // Streaming SIV context + finish/truncation guard + finished guard
            let senc = aether256_siv_stream_enc_new(key.as_ptr(), nonce.as_ptr(), 16, ad.as_ptr(), ad.len());
            let sdec = aether256_siv_stream_dec_new(key.as_ptr(), nonce.as_ptr(), 16, ad.as_ptr(), ad.len());
            assert!(!senc.is_null() && !sdec.is_null());
            assert_eq!(aether256_siv_stream_enc_finish(senc), AETHER256_ERR_STREAM_NOT_FINISHED);
            assert_eq!(aether256_siv_stream_dec_finish(sdec), AETHER256_ERR_STREAM_NOT_FINISHED);
            let mut c0 = [0u8; 5];
            let mut t0 = [0u8; 32];
            assert_eq!(aether256_siv_stream_enc_chunk(senc, b"hello".as_ptr(), 5, 0, c0.as_mut_ptr(), t0.as_mut_ptr()), AETHER256_OK);
            assert_eq!(aether256_siv_stream_enc_finish(senc), AETHER256_ERR_STREAM_NOT_FINISHED);
            let mut p0 = [0u8; 5];
            assert_eq!(aether256_siv_stream_dec_chunk(sdec, c0.as_ptr(), 5, t0.as_ptr(), 0, p0.as_mut_ptr()), AETHER256_OK);
            assert_eq!(&p0, b"hello");
            assert_eq!(aether256_siv_stream_dec_finish(sdec), AETHER256_ERR_STREAM_NOT_FINISHED);
            assert_eq!(aether256_siv_stream_enc_chunk(senc, core::ptr::null(), 0, 1, core::ptr::null_mut(), t0.as_mut_ptr()), AETHER256_OK);
            assert_eq!(aether256_siv_stream_enc_finish(senc), AETHER256_OK);
            assert_eq!(aether256_siv_stream_enc_chunk(senc, b"x".as_ptr(), 1, 1, c0.as_mut_ptr(), t0.as_mut_ptr()), AETHER256_ERR_STREAM_FINISHED);
            assert_eq!(aether256_siv_stream_dec_chunk(sdec, core::ptr::null(), 0, t0.as_ptr(), 1, core::ptr::null_mut()), AETHER256_OK);
            assert_eq!(aether256_siv_stream_dec_finish(sdec), AETHER256_OK);
            aether256_siv_stream_enc_free(senc);
            aether256_siv_stream_dec_free(sdec);

            // Wide-block context + short-input guard
            let wctx = aether256_wide_ctx_new(key.as_ptr());
            assert!(!wctx.is_null());
            let mut wct = [0u8; 64];
            let mut wpt = [0u8; 64];
            let src = [0xABu8; 64];
            assert_eq!(aether256_wide_ctx_encrypt(wctx, tweak.as_ptr(), 32, src.as_ptr(), 31, wct.as_mut_ptr()), AETHER256_ERR_INPUT_TOO_SHORT);
            assert_eq!(aether256_wide_ctx_encrypt(wctx, tweak.as_ptr(), 32, src.as_ptr(), 64, wct.as_mut_ptr()), AETHER256_OK);
            assert_eq!(aether256_wide_ctx_decrypt(wctx, tweak.as_ptr(), 32, wct.as_ptr(), 64, wpt.as_mut_ptr()), AETHER256_OK);
            assert_eq!(wpt, src);

            // Thread controls + batch sector encryption/decryption
            aether256_set_threads(1);
            assert_eq!(aether256_get_threads(), 1);
            aether256_set_threads(0);
            assert!(aether256_get_threads() >= 1);
            let tweaks = [[0x33u8; 32]; 8];
            let orig = vec![0x5Au8; 8 * 512];
            let mut buf = orig.clone();
            assert_eq!(
                aether256_wide_ctx_encrypt_sectors(
                    wctx,
                    tweaks.as_ptr() as *const u8,
                    8,
                    512,
                    buf.as_mut_ptr(),
                ),
                AETHER256_OK
            );
            assert_ne!(buf, orig);
            assert_eq!(
                aether256_wide_ctx_decrypt_sectors(
                    wctx,
                    tweaks.as_ptr() as *const u8,
                    8,
                    512,
                    buf.as_mut_ptr(),
                ),
                AETHER256_OK
            );
            assert_eq!(buf, orig);
            aether256_thread_pool_shutdown();
            aether256_wide_ctx_free(wctx);
        }
    }
}
