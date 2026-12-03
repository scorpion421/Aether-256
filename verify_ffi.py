"""Cross-verify compiled Rust cdylib (`aether256_ffi.dll`) C-ABI FFI against Python `aether256.py` v1.0.0."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import random

import aether256 as ae


def resolve_dll_path() -> Path:
    env_override = os.environ.get("AETHER256_DLL")
    if env_override:
        p = Path(env_override)
        assert p.exists(), f"AETHER256_DLL does not exist: {p}"
        return p

    here = Path(__file__).resolve().parent
    candidates = [
        here / "aether256-rs" / "target" / "release" / "aether256_ffi.dll",
        here / "bin" / "aether256_ffi.dll",
        here / "aether256-rs" / "target" / "release" / "aether256.dll",
        here / "bin" / "aether256.dll",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "Missing Rust DLL. Checked: " + ", ".join(str(c) for c in candidates)
    )


def main() -> None:
    dll_path = resolve_dll_path()
    lib = ctypes.CDLL(str(dll_path))

    # Backend info
    lib.aether256_backend_name.restype = ctypes.c_char_p

    # One-shot block API
    lib.aether256_encrypt_block.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
    ]
    lib.aether256_encrypt_block.restype = ctypes.c_int32
    lib.aether256_decrypt_block.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
    ]
    lib.aether256_decrypt_block.restype = ctypes.c_int32

    # One-shot SIV API
    lib.aether256_siv_encrypt.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.aether256_siv_encrypt.restype = ctypes.c_int32
    lib.aether256_siv_decrypt.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_void_p,
    ]
    lib.aether256_siv_decrypt.restype = ctypes.c_int32

    # Reusable key context API
    lib.aether256_key_ctx_new.argtypes = [ctypes.c_char_p]
    lib.aether256_key_ctx_new.restype = ctypes.c_void_p
    lib.aether256_key_ctx_free.argtypes = [ctypes.c_void_p]
    lib.aether256_key_ctx_free.restype = None
    lib.aether256_key_ctx_encrypt_block.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
    ]
    lib.aether256_key_ctx_encrypt_block.restype = ctypes.c_int32
    lib.aether256_key_ctx_decrypt_block.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
    ]
    lib.aether256_key_ctx_decrypt_block.restype = ctypes.c_int32

    # Reusable SIV context API
    lib.aether256_siv_ctx_new.argtypes = [ctypes.c_char_p]
    lib.aether256_siv_ctx_new.restype = ctypes.c_void_p
    lib.aether256_siv_ctx_free.argtypes = [ctypes.c_void_p]
    lib.aether256_siv_ctx_free.restype = None
    lib.aether256_siv_ctx_encrypt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.aether256_siv_ctx_encrypt.restype = ctypes.c_int32
    lib.aether256_siv_ctx_decrypt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_void_p,
    ]
    lib.aether256_siv_ctx_decrypt.restype = ctypes.c_int32

    backend = lib.aether256_backend_name().decode("ascii")
    print(f"[OK] Loaded {dll_path}, active SIMD backend = {backend}")

    # NULL guards and safe NULL free
    assert lib.aether256_key_ctx_new(None) is None
    assert lib.aether256_siv_ctx_new(None) is None
    lib.aether256_key_ctx_free(None)
    lib.aether256_siv_ctx_free(None)

    rng = random.Random(20260505)
    for i in range(50):
        k = rng.randbytes(32)
        t = rng.randbytes(32)
        p = rng.randbytes(32)

        py_ct = ae.encrypt_block(k, t, p)
        ct_buf = ctypes.create_string_buffer(32)
        pt_buf = ctypes.create_string_buffer(32)
        assert lib.aether256_encrypt_block(k, t, p, ct_buf) == 0
        assert ct_buf.raw == py_ct, f"FFI block encrypt mismatch at {i}"
        assert lib.aether256_decrypt_block(k, t, ct_buf.raw, pt_buf) == 0
        assert pt_buf.raw == p, f"FFI block decrypt mismatch at {i}"

    # Reusable key context parity (1 key, 25 blocks)
    k_shared = rng.randbytes(32)
    kctx = lib.aether256_key_ctx_new(k_shared)
    assert kctx is not None
    assert lib.aether256_key_ctx_encrypt_block(None, b"\x00" * 32, b"\x00" * 32, ctypes.create_string_buffer(32)) == -1
    for i in range(25):
        t = rng.randbytes(32)
        p = rng.randbytes(32)
        py_ct = ae.encrypt_block(k_shared, t, p)
        ct_buf = ctypes.create_string_buffer(32)
        pt_buf = ctypes.create_string_buffer(32)
        assert lib.aether256_key_ctx_encrypt_block(kctx, t, p, ct_buf) == 0
        assert ct_buf.raw == py_ct, f"FFI key_ctx encrypt mismatch at {i}"
        assert lib.aether256_key_ctx_decrypt_block(kctx, t, ct_buf.raw, pt_buf) == 0
        assert pt_buf.raw == p, f"FFI key_ctx decrypt mismatch at {i}"
    lib.aether256_key_ctx_free(kctx)

    print("[OK] Python <-> Rust FFI block encrypt/decrypt parity: 50 one-shot + 25 key_ctx exact")

    siv_lens = [0, 1, 15, 31, 32, 33, 63, 64, 65, 127, 128, 192, 255, 256, 384, 512, 640, 769, 1024, 1537]
    siv_key = rng.randbytes(32)
    sctx = lib.aether256_siv_ctx_new(siv_key)
    assert sctx is not None
    assert lib.aether256_siv_ctx_encrypt(None, None, 0, None, 0, None, 0, None, ctypes.create_string_buffer(32)) == -1

    for idx, pt_len in enumerate(siv_lens):
        k = rng.randbytes(32)
        n = rng.randbytes((idx * 7) % 33)
        ad = rng.randbytes((idx * 13) % 97)
        pt = rng.randbytes(pt_len)

        # One-shot SIV parity
        py_ct, py_tag = ae.aether_siv_encrypt(k, n, ad, pt)
        ct_buf = ctypes.create_string_buffer(max(1, pt_len))
        tag_buf = ctypes.create_string_buffer(32)
        rc = lib.aether256_siv_encrypt(
            k,
            n if n else None,
            len(n),
            ad if ad else None,
            len(ad),
            pt if pt else None,
            pt_len,
            ct_buf if pt_len else None,
            tag_buf,
        )
        assert rc == 0
        assert ct_buf.raw[:pt_len] == py_ct, f"FFI SIV CT mismatch at len={pt_len}"
        assert tag_buf.raw == py_tag, f"FFI SIV TAG mismatch at len={pt_len}"

        pt_out = ctypes.create_string_buffer(max(1, pt_len))
        rc_dec = lib.aether256_siv_decrypt(
            k,
            n if n else None,
            len(n),
            ad if ad else None,
            len(ad),
            py_ct if py_ct else None,
            pt_len,
            py_tag,
            pt_out if pt_len else None,
        )
        assert rc_dec == 0
        assert pt_out.raw[:pt_len] == pt, f"FFI SIV decrypt mismatch at len={pt_len}"

        bad_tag = bytes([py_tag[0] ^ 1]) + py_tag[1:]
        rc_bad = lib.aether256_siv_decrypt(
            k,
            n if n else None,
            len(n),
            ad if ad else None,
            len(ad),
            py_ct if py_ct else None,
            pt_len,
            bad_tag,
            pt_out if pt_len else None,
        )
        assert rc_bad == -2
        if pt_len > 0:
            assert pt_out.raw[:pt_len] == b"\x00" * pt_len, "FFI failed to zeroize on auth failure"

        # Reusable SIV context parity + tamper zeroization
        py_ct2, py_tag2 = ae.aether_siv_encrypt(siv_key, n, ad, pt)
        rc2 = lib.aether256_siv_ctx_encrypt(
            sctx,
            n if n else None,
            len(n),
            ad if ad else None,
            len(ad),
            pt if pt else None,
            pt_len,
            ct_buf if pt_len else None,
            tag_buf,
        )
        assert rc2 == 0
        assert ct_buf.raw[:pt_len] == py_ct2, f"FFI siv_ctx CT mismatch at len={pt_len}"
        assert tag_buf.raw == py_tag2, f"FFI siv_ctx TAG mismatch at len={pt_len}"

        rc2_dec = lib.aether256_siv_ctx_decrypt(
            sctx,
            n if n else None,
            len(n),
            ad if ad else None,
            len(ad),
            py_ct2 if py_ct2 else None,
            pt_len,
            py_tag2,
            pt_out if pt_len else None,
        )
        assert rc2_dec == 0
        assert pt_out.raw[:pt_len] == pt, f"FFI siv_ctx decrypt mismatch at len={pt_len}"

        bad_tag2 = bytes([py_tag2[0] ^ 1]) + py_tag2[1:]
        rc2_bad = lib.aether256_siv_ctx_decrypt(
            sctx,
            n if n else None,
            len(n),
            ad if ad else None,
            len(ad),
            py_ct2 if py_ct2 else None,
            pt_len,
            bad_tag2,
            pt_out if pt_len else None,
        )
        assert rc2_bad == -2
        if pt_len > 0:
            assert pt_out.raw[:pt_len] == b"\x00" * pt_len, "FFI siv_ctx failed to zeroize on auth failure"

    lib.aether256_siv_ctx_free(sctx)
    print(f"[OK] Python <-> Rust FFI Aether-SIV-256 parity: {len(siv_lens)}/{len(siv_lens)} lengths (one-shot + siv_ctx) + zeroize-on-reject exact")

    # Streaming SIV FFI bindings & cross-verification
    lib.aether256_siv_stream_enc_new.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    lib.aether256_siv_stream_enc_new.restype = ctypes.c_void_p
    lib.aether256_siv_stream_enc_free.argtypes = [ctypes.c_void_p]
    lib.aether256_siv_stream_enc_free.restype = None
    lib.aether256_siv_stream_enc_chunk.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p]
    lib.aether256_siv_stream_enc_chunk.restype = ctypes.c_int32

    lib.aether256_siv_stream_dec_new.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    lib.aether256_siv_stream_dec_new.restype = ctypes.c_void_p
    lib.aether256_siv_stream_dec_free.argtypes = [ctypes.c_void_p]
    lib.aether256_siv_stream_dec_free.restype = None
    lib.aether256_siv_stream_dec_chunk.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_int32, ctypes.c_void_p]
    lib.aether256_siv_stream_dec_chunk.restype = ctypes.c_int32
    lib.aether256_siv_stream_enc_finish.argtypes = [ctypes.c_void_p]
    lib.aether256_siv_stream_enc_finish.restype = ctypes.c_int32
    lib.aether256_siv_stream_dec_finish.argtypes = [ctypes.c_void_p]
    lib.aether256_siv_stream_dec_finish.restype = ctypes.c_int32

    st_k = rng.randbytes(32)
    st_n = rng.randbytes(16)
    st_ad = b"ffi-stream-header-v0.7"
    st_chunks = [b"chunk-zero", b"chunk-one-longer-payload" * 4, b""]
    py_enc = ae.AetherSivStreamEncryptor(st_k, st_n, st_ad)
    f_enc = lib.aether256_siv_stream_enc_new(st_k, st_n, len(st_n), st_ad, len(st_ad))
    f_dec = lib.aether256_siv_stream_dec_new(st_k, st_n, len(st_n), st_ad, len(st_ad))
    assert f_enc and f_dec
    assert lib.aether256_siv_stream_enc_finish(f_enc) == -5
    assert lib.aether256_siv_stream_dec_finish(f_dec) == -5
    for idx, ch in enumerate(st_chunks):
        is_fin = 1 if idx == len(st_chunks) - 1 else 0
        py_ct, py_tag = py_enc.encrypt_chunk(ch, is_final=bool(is_fin))
        c_buf = ctypes.create_string_buffer(max(len(ch), 1))
        t_buf = ctypes.create_string_buffer(32)
        p_buf = ctypes.create_string_buffer(max(len(ch), 1))
        assert lib.aether256_siv_stream_enc_chunk(f_enc, ch if ch else None, len(ch), is_fin, c_buf if ch else None, t_buf) == 0
        assert c_buf.raw[:len(ch)] == py_ct and t_buf.raw == py_tag
        assert lib.aether256_siv_stream_dec_chunk(f_dec, py_ct if py_ct else None, len(py_ct), py_tag, is_fin, p_buf if ch else None) == 0
        assert p_buf.raw[:len(ch)] == ch
        if not is_fin:
            assert lib.aether256_siv_stream_enc_finish(f_enc) == -5
            assert lib.aether256_siv_stream_dec_finish(f_dec) == -5
    assert lib.aether256_siv_stream_enc_finish(f_enc) == 0
    assert lib.aether256_siv_stream_dec_finish(f_dec) == 0
    assert lib.aether256_siv_stream_enc_chunk(f_enc, b"x", 1, 1, ctypes.create_string_buffer(1), ctypes.create_string_buffer(32)) == -4
    lib.aether256_siv_stream_enc_free(f_enc)
    lib.aether256_siv_stream_dec_free(f_dec)
    print("[OK] Python <-> Rust FFI Aether-SIV-256 streaming parity: 3 chunks + finish/truncation & finished guards exact")

    # Wide-block FFI bindings & cross-verification
    lib.aether256_wide_ctx_new.argtypes = [ctypes.c_char_p]
    lib.aether256_wide_ctx_new.restype = ctypes.c_void_p
    lib.aether256_wide_ctx_free.argtypes = [ctypes.c_void_p]
    lib.aether256_wide_ctx_free.restype = None
    lib.aether256_wide_ctx_encrypt.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.aether256_wide_ctx_encrypt.restype = ctypes.c_int32
    lib.aether256_wide_ctx_decrypt.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.aether256_wide_ctx_decrypt.restype = ctypes.c_int32

    wk = rng.randbytes(32)
    wctx = lib.aether256_wide_ctx_new(wk)
    assert wctx
    assert lib.aether256_wide_ctx_encrypt(wctx, b"\x00" * 16, 16, b"\x00" * 31, 31, ctypes.create_string_buffer(31)) == -3
    wide_lens = [32, 65, 512, 4096]
    for wlen in wide_lens:
        tw = rng.randbytes(32)
        pt = rng.randbytes(wlen)
        py_wct = ae.aether_wide_encrypt(wk, tw, pt)
        wct_buf = ctypes.create_string_buffer(wlen)
        wpt_buf = ctypes.create_string_buffer(wlen)
        assert lib.aether256_wide_ctx_encrypt(wctx, tw, len(tw), pt, wlen, wct_buf) == 0
        assert wct_buf.raw == py_wct, f"FFI wide encrypt mismatch at len={wlen}"
        assert lib.aether256_wide_ctx_decrypt(wctx, tw, len(tw), py_wct, wlen, wpt_buf) == 0
        assert wpt_buf.raw == pt, f"FFI wide decrypt mismatch at len={wlen}"
    lib.aether256_wide_ctx_free(wctx)
    print(f"[OK] Python <-> Rust FFI Aether-Wide-256 parity: {len(wide_lens)}/{len(wide_lens)} sector sizes (32..4096 B) + short-input guard exact")

    # Thread-control + multi-threaded batch sector FFI verification (v0.8.0)
    lib.aether256_get_threads.argtypes = []
    lib.aether256_get_threads.restype = ctypes.c_size_t
    lib.aether256_set_threads.argtypes = [ctypes.c_size_t]
    lib.aether256_set_threads.restype = None
    lib.aether256_wide_ctx_encrypt_sectors.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.aether256_wide_ctx_encrypt_sectors.restype = ctypes.c_int32
    lib.aether256_wide_ctx_decrypt_sectors.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.aether256_wide_ctx_decrypt_sectors.restype = ctypes.c_int32

    lib.aether256_set_threads(1)
    assert lib.aether256_get_threads() == 1
    lib.aether256_set_threads(0)
    mt_threads = lib.aether256_get_threads()
    assert mt_threads >= 1

    # Large 128 KiB SIV parity (exercises multi-threaded TDM tree + CTR path)
    big_k = rng.randbytes(32)
    big_n = rng.randbytes(16)
    big_ad = b"ffi-mt-siv-128k"
    big_pt = rng.randbytes(128 * 1024 + 13)
    py_big_ct, py_big_tag = ae.aether_siv_encrypt(big_k, big_n, big_ad, big_pt)
    big_ct_buf = ctypes.create_string_buffer(len(big_pt))
    big_tag_buf = ctypes.create_string_buffer(32)
    big_pt_buf = ctypes.create_string_buffer(len(big_pt))
    assert lib.aether256_siv_encrypt(
        big_k, big_n, len(big_n), big_ad, len(big_ad), big_pt, len(big_pt), big_ct_buf, big_tag_buf
    ) == 0
    assert big_ct_buf.raw == py_big_ct and big_tag_buf.raw == py_big_tag
    assert lib.aether256_siv_decrypt(
        big_k, big_n, len(big_n), big_ad, len(big_ad), py_big_ct, len(py_big_ct), py_big_tag, big_pt_buf
    ) == 0
    assert big_pt_buf.raw == big_pt

    # Batch sector Wide-256 parity across threads=1 and threads=auto
    wctx2 = lib.aether256_wide_ctx_new(wk)
    assert wctx2
    for n_sec, sec_sz in [(32, 4096), (16, 512)]:
        tweaks_list = [rng.randbytes(32) for _ in range(n_sec)]
        tweaks_flat = b"".join(tweaks_list)
        orig_sectors = [rng.randbytes(sec_sz) for _ in range(n_sec)]
        orig_flat = b"".join(orig_sectors)
        py_ct_flat = b"".join(
            ae.aether_wide_encrypt(wk, tweaks_list[i], orig_sectors[i]) for i in range(n_sec)
        )
        for tcap in (1, 0):
            lib.aether256_set_threads(tcap)
            io_buf = ctypes.create_string_buffer(orig_flat, len(orig_flat))
            assert lib.aether256_wide_ctx_encrypt_sectors(wctx2, tweaks_flat, n_sec, sec_sz, io_buf) == 0
            assert io_buf.raw == py_ct_flat, f"FFI wide batch encrypt mismatch ({n_sec}x{sec_sz}, tcap={tcap})"
            assert lib.aether256_wide_ctx_decrypt_sectors(wctx2, tweaks_flat, n_sec, sec_sz, io_buf) == 0
            assert io_buf.raw == orig_flat, f"FFI wide batch decrypt mismatch ({n_sec}x{sec_sz}, tcap={tcap})"
    lib.aether256_wide_ctx_free(wctx2)
    lib.aether256_thread_pool_shutdown.argtypes = []
    lib.aether256_thread_pool_shutdown.restype = None
    lib.aether256_thread_pool_shutdown()
    # Verify lazy pool re-initialization after controlled shutdown
    assert lib.aether256_siv_encrypt(
        big_k, big_n, len(big_n), big_ad, len(big_ad), big_pt, len(big_pt), big_ct_buf, big_tag_buf
    ) == 0
    assert big_ct_buf.raw == py_big_ct and big_tag_buf.raw == py_big_tag
    lib.aether256_thread_pool_shutdown()
    lib.aether256_set_threads(0)
    print(f"[OK] Python <-> Rust FFI MT parity (threads={mt_threads}): 128 KiB+13 SIV, Wide-256 batches, and pool shutdown/re-init exact")


if __name__ == "__main__":
    main()
