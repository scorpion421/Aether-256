//! Parallel Aether-SIV-256 (Tweakable Davies-Meyer binary-tree SIV AEAD) and sound backend dispatch.

#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};

use crate::parallel::parallel_for_mut_chunks;
use crate::scalar;
#[cfg(feature = "alloc")]
use crate::state::{ct_eq, zeroize_block_slice, zeroize_states};
use crate::state::{zeroize_bytes, State, DEFAULT_ROUNDS};

#[cfg(target_arch = "x86_64")]
use crate::{simd_avx2, simd_avx512, simd_avx512_gfni};

/// Execution backend selector requested by the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Auto,
    Scalar,
    Avx2,
    Avx512,
    Avx512Gfni,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackendKind {
    Scalar,
    Avx2,
    Avx512,
    Avx512Gfni,
}

/// Sealed proof token certifying CPU support for the resolved backend.
///
/// External callers cannot forge an unsupported SIMD variant; tokens are constructed
/// exclusively via [`resolve_backend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedBackend(BackendKind);

impl ResolvedBackend {
    pub const fn name(self) -> &'static str {
        match self.0 {
            BackendKind::Scalar => "scalar",
            BackendKind::Avx2 => "avx2",
            BackendKind::Avx512 => "avx512",
            BackendKind::Avx512Gfni => "avx512_gfni",
        }
    }

    pub const fn is_scalar(self) -> bool {
        matches!(self.0, BackendKind::Scalar)
    }

    pub const fn is_avx2(self) -> bool {
        matches!(self.0, BackendKind::Avx2)
    }

    pub const fn is_avx512(self) -> bool {
        matches!(self.0, BackendKind::Avx512)
    }

    pub const fn is_avx512_gfni(self) -> bool {
        matches!(self.0, BackendKind::Avx512Gfni)
    }
}

/// Resolve the active backend safely at runtime (`std`) or compile time (`no_std`).
pub fn resolve_backend(requested: Backend) -> ResolvedBackend {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        let has_avx512 = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl");
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        let has_avx512_gfni = has_avx512
            && has_avx2
            && std::arch::is_x86_feature_detected!("gfni")
            && std::arch::is_x86_feature_detected!("avx512vbmi2");
        let kind = match requested {
            Backend::Auto => {
                if has_avx512_gfni {
                    BackendKind::Avx512Gfni
                } else if has_avx512 {
                    BackendKind::Avx512
                } else if has_avx2 {
                    BackendKind::Avx2
                } else {
                    BackendKind::Scalar
                }
            }
            Backend::Avx512Gfni if has_avx512_gfni => BackendKind::Avx512Gfni,
            Backend::Avx512 if has_avx512 => BackendKind::Avx512,
            Backend::Avx2 if has_avx2 => BackendKind::Avx2,
            _ => BackendKind::Scalar,
        };
        ResolvedBackend(kind)
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "std")))]
    {
        let has_avx512 = cfg!(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl"
        ));
        let has_avx2 = cfg!(target_feature = "avx2");
        let has_avx512_gfni = has_avx512
            && has_avx2
            && cfg!(all(target_feature = "gfni", target_feature = "avx512vbmi2"));
        let kind = match requested {
            Backend::Auto => {
                if has_avx512_gfni {
                    BackendKind::Avx512Gfni
                } else if has_avx512 {
                    BackendKind::Avx512
                } else if has_avx2 {
                    BackendKind::Avx2
                } else {
                    BackendKind::Scalar
                }
            }
            Backend::Avx512Gfni if has_avx512_gfni => BackendKind::Avx512Gfni,
            Backend::Avx512 if has_avx512 => BackendKind::Avx512,
            Backend::Avx2 if has_avx2 => BackendKind::Avx2,
            _ => BackendKind::Scalar,
        };
        ResolvedBackend(kind)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = requested;
        ResolvedBackend(BackendKind::Scalar)
    }
}

/// Errors returned by `AetherSiv256`, `AetherSivStream*`, `AetherWide256`, and FFI entry points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NonceTooLong,
    AuthFailed,
    TweakTooLong,
    InputTooShort,
    StreamFinished,
    StreamNotFinished,
    InvalidLayout,
}

pub(crate) type RoundKeys = [State; DEFAULT_ROUNDS + 1];

/// Pre-expanded domain-separated subkey context for Aether-SIV-256.
#[cfg(feature = "alloc")]
pub struct AetherSiv256 {
    leaf: RoundKeys,
    node: RoundKeys,
    root: RoundKeys,
    enc: RoundKeys,
    final_rk: RoundKeys,
}

#[cfg(feature = "alloc")]
impl Drop for AetherSiv256 {
    fn drop(&mut self) {
        zeroize_states(&mut self.leaf);
        zeroize_states(&mut self.node);
        zeroize_states(&mut self.root);
        zeroize_states(&mut self.enc);
        zeroize_states(&mut self.final_rk);
    }
}

#[cfg(feature = "alloc")]
impl AetherSiv256 {
    /// Expand a 256-bit master key into the five domain-separated SIV subkey schedules.
    pub fn new(key: &[u8; 32]) -> Self {
        let mut master = scalar::expand_key(key);
        let leaf = derive_subkey(&master, 1);
        let node = derive_subkey(&master, 2);
        let root = derive_subkey(&master, 3);
        let enc = derive_subkey(&master, 4);
        let final_rk = derive_subkey(&master, 5);
        zeroize_states(&mut master);
        Self {
            leaf,
            node,
            root,
            enc,
            final_rk,
        }
    }

    /// Authenticate `(nonce, ad, plaintext)` and encrypt `plaintext` using the fastest available SIMD backend.
    pub fn encrypt(&self, nonce: &[u8], ad: &[u8], pt: &[u8]) -> Result<(Vec<u8>, [u8; 32]), Error> {
        self.encrypt_with_backend(nonce, ad, pt, Backend::Auto)
    }

    /// Authenticate and encrypt using a specific backend selector.
    pub fn encrypt_with_backend(
        &self,
        nonce: &[u8],
        ad: &[u8],
        pt: &[u8],
        backend: Backend,
    ) -> Result<(Vec<u8>, [u8; 32]), Error> {
        if nonce.len() > 32 {
            return Err(Error::NonceTooLong);
        }
        let resolved = resolve_backend(backend);
        let tag = self.compute_tag(nonce, ad, pt, resolved);
        let ct = ctr_crypt_internal(&self.enc, &tag, pt, resolved);
        Ok((ct, tag))
    }

    /// Decrypt `ciphertext` and verify `tag` in constant time using the fastest available SIMD backend.
    pub fn decrypt(
        &self,
        nonce: &[u8],
        ad: &[u8],
        ct: &[u8],
        tag: &[u8; 32],
    ) -> Result<Vec<u8>, Error> {
        self.decrypt_with_backend(nonce, ad, ct, tag, Backend::Auto)
    }

    /// Decrypt and verify using a specific backend selector; zeroizes plaintext on authentication failure.
    pub fn decrypt_with_backend(
        &self,
        nonce: &[u8],
        ad: &[u8],
        ct: &[u8],
        tag: &[u8; 32],
        backend: Backend,
    ) -> Result<Vec<u8>, Error> {
        if nonce.len() > 32 {
            return Err(Error::NonceTooLong);
        }
        let resolved = resolve_backend(backend);
        let mut pt = ctr_crypt_internal(&self.enc, tag, ct, resolved);
        let mut expected = self.compute_tag(nonce, ad, &pt, resolved);
        let ok = ct_eq(tag, &expected);
        zeroize_bytes(&mut expected);
        if !ok {
            zeroize_bytes(&mut pt);
            return Err(Error::AuthFailed);
        }
        Ok(pt)
    }

    fn compute_tag(
        &self,
        nonce: &[u8],
        ad: &[u8],
        pt: &[u8],
        backend: ResolvedBackend,
    ) -> [u8; 32] {
        // Logical 10* padding (ad || pt || 0x80 || 0x00*) hashed zero-copy directly from (ad, pt).
        let n_leaves = ((ad.len() + pt.len()) / 64) + 1;
        let mut nodes = vec![[0u8; 32]; n_leaves];
        compress_leaves_zero_copy(&self.leaf, ad, pt, &mut nodes, backend);
        let mut root_node = reduce_tdm_tree(&self.node, nodes, backend);

        let mut len_block = [0u8; 32];
        len_block[0..8].copy_from_slice(&(ad.len() as u64).to_le_bytes());
        len_block[8..16].copy_from_slice(&(pt.len() as u64).to_le_bytes());
        len_block[16..24].copy_from_slice(&(nonce.len() as u64).to_le_bytes());

        let mut h_final = scalar::tdm_compress_1x(&self.final_rk, &root_node, &len_block);
        zeroize_bytes(&mut root_node);
        zeroize_bytes(&mut len_block);

        let mut nonce_blk = [0u8; 32];
        nonce_blk[..nonce.len()].copy_from_slice(nonce);
        let tag = scalar::tdm_compress_1x(&self.root, &nonce_blk, &h_final);
        zeroize_bytes(&mut h_final);
        zeroize_bytes(&mut nonce_blk);
        tag
    }
}

#[cfg(feature = "alloc")]
pub(crate) fn derive_subkey_raw(master_rks: &RoundKeys, dom_id: u16) -> [u8; 32] {
    let mut dom_tweak = [0u8; 32];
    dom_tweak[0..2].copy_from_slice(&dom_id.to_le_bytes());
    let mut dom_const = [0u8; 32];
    dom_const[0..2].copy_from_slice(&(0xA500u16 | dom_id).to_le_bytes());

    scalar::tdm_compress_1x(master_rks, &dom_tweak, &dom_const)
}

#[cfg(feature = "alloc")]
pub(crate) fn derive_subkey(master_rks: &RoundKeys, dom_id: u16) -> RoundKeys {
    let mut raw = derive_subkey_raw(master_rks, dom_id);
    let rks = scalar::expand_key(&raw);
    zeroize_bytes(&mut raw);
    rks
}

#[cfg(feature = "alloc")]
pub(crate) fn zeroize_blocks<const N: usize>(blocks: &mut [[u8; 32]; N]) {
    for blk in blocks.iter_mut() {
        zeroize_bytes(blk);
    }
}

#[cfg(feature = "alloc")]
#[inline]
fn load_leaf_64(ad: &[u8], pt: &[u8], byte_pos: usize) -> ([u8; 32], [u8; 32]) {
    let mut left = [0u8; 32];
    let mut right = [0u8; 32];
    if byte_pos >= ad.len() && pt.len().saturating_sub(byte_pos - ad.len()) >= 64 {
        let p = byte_pos - ad.len();
        left.copy_from_slice(&pt[p..p + 32]);
        right.copy_from_slice(&pt[p + 32..p + 64]);
        return (left, right);
    }
    if ad.len().saturating_sub(byte_pos) >= 64 {
        left.copy_from_slice(&ad[byte_pos..byte_pos + 32]);
        right.copy_from_slice(&ad[byte_pos + 32..byte_pos + 64]);
        return (left, right);
    }
    let mut buf = [0u8; 64];
    let total = ad.len() + pt.len();
    let mut k = 0usize;
    while k < 64 {
        let pos = byte_pos + k;
        if pos < ad.len() {
            buf[k] = ad[pos];
        } else if pos < total {
            buf[k] = pt[pos - ad.len()];
        } else if pos == total {
            buf[k] = 0x80;
        }
        k += 1;
    }
    left.copy_from_slice(&buf[0..32]);
    right.copy_from_slice(&buf[32..64]);
    zeroize_bytes(&mut buf);
    (left, right)
}

#[cfg(feature = "alloc")]
pub(crate) fn compress_leaves_zero_copy(
    leaf_rks: &RoundKeys,
    ad: &[u8],
    pt: &[u8],
    out: &mut [[u8; 32]],
    backend: ResolvedBackend,
) {
    parallel_for_mut_chunks(out, 8, 512, 128, |start_leaf, out_chunk| {
        compress_leaves_zero_copy_seq(leaf_rks, ad, pt, start_leaf, out_chunk, backend);
    });
}

#[cfg(feature = "alloc")]
fn compress_leaves_zero_copy_seq(
    leaf_rks: &RoundKeys,
    ad: &[u8],
    pt: &[u8],
    start_leaf: usize,
    out: &mut [[u8; 32]],
    backend: ResolvedBackend,
) {
    let n = out.len();
    let mut i = 0usize;

    #[cfg(target_arch = "x86_64")]
    {
        if backend.is_avx512_gfni() && i + 8 <= n {
            // Fast path: when all remaining contiguous 8-leaf groups lie strictly inside `pt`,
            // compress straight from `pt` into `out` in ZMMs with zero stack copies.
            while i + 8 <= n {
                let byte_base = (start_leaf + i) * 64;
                if byte_base >= ad.len() && pt.len().saturating_sub(byte_base - ad.len()) >= 8 * 64
                {
                    let p_base = byte_base - ad.len();
                    let avail_groups = ((pt.len() - p_base) / 512).min((n - i) / 8);
                    let pt_slice = &pt[p_base..p_base + avail_groups * 512];
                    // SAFETY: Sealed `ResolvedBackend` token guarantees AVX-512 + GFNI + VBMI2.
                    let done = unsafe {
                        simd_avx512_gfni::tdm_compress_interleaved_bulk_avx512_gfni(
                            leaf_rks,
                            pt_slice,
                            &mut out[i..i + avail_groups * 8],
                        )
                    };
                    i += done;
                } else {
                    let mut lefts = [[0u8; 32]; 8];
                    let mut rights = [[0u8; 32]; 8];
                    let mut k = 0usize;
                    while k < 8 {
                        let (l, r) = load_leaf_64(ad, pt, byte_base + k * 64);
                        lefts[k] = l;
                        rights[k] = r;
                        k += 1;
                    }
                    // SAFETY: Sealed `ResolvedBackend` token guarantees AVX-512 + GFNI + VBMI2.
                    let mut res = unsafe {
                        simd_avx512_gfni::tdm_compress_8x_avx512_gfni(leaf_rks, &lefts, &rights)
                    };
                    out[i..i + 8].copy_from_slice(&res);
                    zeroize_blocks(&mut lefts);
                    zeroize_blocks(&mut rights);
                    zeroize_blocks(&mut res);
                    i += 8;
                }
            }
        } else if backend.is_avx512() && i + 8 <= n {
            while i + 8 <= n {
                let mut lefts = [[0u8; 32]; 8];
                let mut rights = [[0u8; 32]; 8];
                let byte_base = (start_leaf + i) * 64;
                if byte_base >= ad.len() && pt.len().saturating_sub(byte_base - ad.len()) >= 8 * 64
                {
                    let p_base = byte_base - ad.len();
                    let mut k = 0usize;
                    while k < 8 {
                        let off = p_base + k * 64;
                        lefts[k].copy_from_slice(&pt[off..off + 32]);
                        rights[k].copy_from_slice(&pt[off + 32..off + 64]);
                        k += 1;
                    }
                } else {
                    let mut k = 0usize;
                    while k < 8 {
                        let (l, r) = load_leaf_64(ad, pt, byte_base + k * 64);
                        lefts[k] = l;
                        rights[k] = r;
                        k += 1;
                    }
                }
                // SAFETY: Sealed `ResolvedBackend` token guarantees AVX-512 support.
                let mut res =
                    unsafe { simd_avx512::tdm_compress_8x_avx512(leaf_rks, &lefts, &rights) };
                out[i..i + 8].copy_from_slice(&res);
                zeroize_blocks(&mut lefts);
                zeroize_blocks(&mut rights);
                zeroize_blocks(&mut res);
                i += 8;
            }
        }
        if (backend.is_avx512_gfni() || backend.is_avx512() || backend.is_avx2()) && i + 4 <= n {
            while i + 4 <= n {
                let mut lefts = [[0u8; 32]; 4];
                let mut rights = [[0u8; 32]; 4];
                let byte_base = (start_leaf + i) * 64;
                if byte_base >= ad.len() && pt.len().saturating_sub(byte_base - ad.len()) >= 4 * 64
                {
                    let p_base = byte_base - ad.len();
                    let mut k = 0usize;
                    while k < 4 {
                        let off = p_base + k * 64;
                        lefts[k].copy_from_slice(&pt[off..off + 32]);
                        rights[k].copy_from_slice(&pt[off + 32..off + 64]);
                        k += 1;
                    }
                } else {
                    let mut k = 0usize;
                    while k < 4 {
                        let (l, r) = load_leaf_64(ad, pt, byte_base + k * 64);
                        lefts[k] = l;
                        rights[k] = r;
                        k += 1;
                    }
                }
                // SAFETY: Sealed `ResolvedBackend` token guarantees AVX2 support.
                let mut res = unsafe { simd_avx2::tdm_compress_4x_avx2(leaf_rks, &lefts, &rights) };
                out[i..i + 4].copy_from_slice(&res);
                zeroize_blocks(&mut lefts);
                zeroize_blocks(&mut rights);
                zeroize_blocks(&mut res);
                i += 4;
            }
        }
    }

    while i < n {
        let (mut left, mut right) = load_leaf_64(ad, pt, (start_leaf + i) * 64);
        out[i] = scalar::tdm_compress_1x(leaf_rks, &left, &right);
        zeroize_bytes(&mut left);
        zeroize_bytes(&mut right);
        i += 1;
    }
}

#[cfg(feature = "alloc")]
pub(crate) fn reduce_tdm_tree(
    node_rks: &RoundKeys,
    mut cur: Vec<[u8; 32]>,
    backend: ResolvedBackend,
) -> [u8; 32] {
    let mut cur_len = cur.len();
    if cur_len == 1 {
        let root = cur[0];
        zeroize_block_slice(&mut cur);
        return root;
    }

    let mut nxt = vec![[0u8; 32]; cur_len.div_ceil(2)];
    while cur_len > 1 {
        let pairs = cur_len / 2;
        let odd = (cur_len & 1) == 1;
        compress_pairs(node_rks, &cur[..pairs * 2], &mut nxt[..pairs], backend);
        if odd {
            nxt[pairs] = cur[cur_len - 1];
        }
        cur_len = pairs + usize::from(odd);
        core::mem::swap(&mut cur, &mut nxt);
    }

    let root = cur[0];
    zeroize_block_slice(&mut cur);
    zeroize_block_slice(&mut nxt);
    root
}

#[cfg(feature = "alloc")]
pub(crate) fn compress_pairs(
    node_rks: &RoundKeys,
    nodes: &[[u8; 32]],
    out: &mut [[u8; 32]],
    backend: ResolvedBackend,
) {
    parallel_for_mut_chunks(out, 8, 512, 128, |start, out_chunk| {
        let node_start = start * 2;
        let node_end = (start + out_chunk.len()) * 2;
        compress_pairs_seq(node_rks, &nodes[node_start..node_end], out_chunk, backend);
    });
}

#[cfg(feature = "alloc")]
fn compress_pairs_seq(
    node_rks: &RoundKeys,
    nodes: &[[u8; 32]],
    out: &mut [[u8; 32]],
    backend: ResolvedBackend,
) {
    let pairs = out.len();
    let mut i = 0usize;

    #[cfg(target_arch = "x86_64")]
    {
        if backend.is_avx512_gfni() && i + 8 <= pairs {
            let n_groups = (pairs - i) / 8;
            let byte_len = n_groups * 512;
            // SAFETY: `nodes` is `&[[u8; 32]]` with length `>= 2 * (i + n_groups * 8)`,
            // which has contiguous byte representation of `byte_len` bytes, and
            // `ResolvedBackend` guarantees AVX-512 + GFNI + VBMI2 support.
            let done = unsafe {
                let nodes_bytes =
                    core::slice::from_raw_parts(nodes[2 * i..].as_ptr() as *const u8, byte_len);
                simd_avx512_gfni::tdm_compress_interleaved_bulk_avx512_gfni(
                    node_rks,
                    nodes_bytes,
                    &mut out[i..i + n_groups * 8],
                )
            };
            i += done;
        } else if backend.is_avx512() && i + 8 <= pairs {
            while i + 8 <= pairs {
                let mut lefts = [[0u8; 32]; 8];
                let mut rights = [[0u8; 32]; 8];
                let mut k = 0usize;
                while k < 8 {
                    let idx = 2 * (i + k);
                    lefts[k] = nodes[idx];
                    rights[k] = nodes[idx + 1];
                    k += 1;
                }
                // SAFETY: Sealed `ResolvedBackend` token guarantees AVX-512 support.
                let mut res =
                    unsafe { simd_avx512::tdm_compress_8x_avx512(node_rks, &lefts, &rights) };
                out[i..i + 8].copy_from_slice(&res);
                zeroize_blocks(&mut lefts);
                zeroize_blocks(&mut rights);
                zeroize_blocks(&mut res);
                i += 8;
            }
        }
        if (backend.is_avx512_gfni() || backend.is_avx512() || backend.is_avx2()) && i + 4 <= pairs {
            while i + 4 <= pairs {
                let mut lefts = [[0u8; 32]; 4];
                let mut rights = [[0u8; 32]; 4];
                let mut k = 0usize;
                while k < 4 {
                    let idx = 2 * (i + k);
                    lefts[k] = nodes[idx];
                    rights[k] = nodes[idx + 1];
                    k += 1;
                }
                // SAFETY: Sealed `ResolvedBackend` token guarantees AVX2 support.
                let mut res = unsafe { simd_avx2::tdm_compress_4x_avx2(node_rks, &lefts, &rights) };
                out[i..i + 4].copy_from_slice(&res);
                zeroize_blocks(&mut lefts);
                zeroize_blocks(&mut rights);
                zeroize_blocks(&mut res);
                i += 4;
            }
        }
    }

    while i < pairs {
        let idx = 2 * i;
        out[i] = scalar::tdm_compress_1x(node_rks, &nodes[idx], &nodes[idx + 1]);
        i += 1;
    }
}

/// Apply tweakable CTR keystream across `data` using pre-expanded round keys and `tag_v`.
#[cfg(feature = "alloc")]
pub fn ctr_crypt_with_backend(
    rks: &RoundKeys,
    tag_v: &[u8; 32],
    data: &[u8],
    backend: Backend,
) -> Vec<u8> {
    ctr_crypt_internal(rks, tag_v, data, resolve_backend(backend))
}

#[cfg(feature = "alloc")]
fn ctr_crypt_internal(
    rks: &RoundKeys,
    tag_v: &[u8; 32],
    data: &[u8],
    backend: ResolvedBackend,
) -> Vec<u8> {
    let mut out = vec![0u8; data.len()];
    ctr_crypt_xor_copy(rks, tag_v, data, &mut out, backend);
    out
}

#[cfg(feature = "alloc")]
fn ctr_crypt_xor_copy(
    rks: &RoundKeys,
    tag_v: &[u8; 32],
    src: &[u8],
    dst: &mut [u8],
    backend: ResolvedBackend,
) {
    let n_full = src.len() / 32;
    let rem = src.len() % 32;
    let (dst_full, dst_tail) = dst.split_at_mut(n_full * 32);

    parallel_for_mut_chunks(dst_full, 256, 1024 * 32, 256 * 32, |byte_off, dst_chunk| {
        let src_chunk = &src[byte_off..byte_off + dst_chunk.len()];
        ctr_crypt_full_blocks_copy_seq(rks, tag_v, (byte_off / 32) as u64, src_chunk, dst_chunk, backend);
    });

    if rem > 0 {
        let src_tail = &src[n_full * 32..];
        let mut tweak_i = *tag_v;
        let cnt = (n_full as u64).to_le_bytes();
        let mut j = 0usize;
        while j < 8 {
            tweak_i[j] ^= cnt[j];
            j += 1;
        }
        let mut ks = scalar::encrypt_block_with_rks(rks, &tweak_i, tag_v);
        let mut m = 0usize;
        while m < rem {
            dst_tail[m] = src_tail[m] ^ ks[m];
            m += 1;
        }
        zeroize_bytes(&mut ks);
    }
}

#[cfg(feature = "alloc")]
fn ctr_crypt_full_blocks_copy_seq(
    rks: &RoundKeys,
    tag_v: &[u8; 32],
    base_blk_idx: u64,
    src: &[u8],
    dst: &mut [u8],
    backend: ResolvedBackend,
) {
    let n_full = dst.len() / 32;
    let mut blk_idx = 0usize;

    #[cfg(target_arch = "x86_64")]
    {
        if backend.is_avx512_gfni() && blk_idx + 8 <= n_full {
            // SAFETY: Sealed `ResolvedBackend` token guarantees AVX-512 + GFNI + VBMI2.
            let done = unsafe {
                simd_avx512_gfni::ctr_crypt_bulk_copy_avx512_gfni(
                    rks,
                    tag_v,
                    base_blk_idx.wrapping_add(blk_idx as u64),
                    &src[blk_idx * 32..],
                    &mut dst[blk_idx * 32..],
                )
            };
            blk_idx += done;
        } else if backend.is_avx512() && blk_idx + 8 <= n_full {
            while blk_idx + 8 <= n_full {
                let ctr = base_blk_idx + blk_idx as u64;
                // SAFETY: Sealed `ResolvedBackend` token guarantees AVX-512 support.
                let mut kss = unsafe { simd_avx512::ctr_keystream_8x_avx512(rks, tag_v, ctr) };
                let mut k = 0usize;
                while k < 8 {
                    let off = (blk_idx + k) * 32;
                    let mut j = 0usize;
                    while j < 32 {
                        dst[off + j] = src[off + j] ^ kss[k][j];
                        j += 1;
                    }
                    k += 1;
                }
                for blk in kss.iter_mut() {
                    zeroize_bytes(blk);
                }
                blk_idx += 8;
            }
        }
        if (backend.is_avx512_gfni() || backend.is_avx512() || backend.is_avx2())
            && blk_idx + 4 <= n_full
        {
            while blk_idx + 4 <= n_full {
                let ctr = base_blk_idx + blk_idx as u64;
                // SAFETY: Sealed `ResolvedBackend` token guarantees AVX2 support.
                let mut kss = unsafe { simd_avx2::ctr_keystream_4x_avx2(rks, tag_v, ctr) };
                let mut k = 0usize;
                while k < 4 {
                    let off = (blk_idx + k) * 32;
                    let mut j = 0usize;
                    while j < 32 {
                        dst[off + j] = src[off + j] ^ kss[k][j];
                        j += 1;
                    }
                    k += 1;
                }
                for blk in kss.iter_mut() {
                    zeroize_bytes(blk);
                }
                blk_idx += 4;
            }
        }
    }

    while blk_idx < n_full {
        let mut tweak_i = *tag_v;
        let cnt = (base_blk_idx + blk_idx as u64).to_le_bytes();
        let mut j = 0usize;
        while j < 8 {
            tweak_i[j] ^= cnt[j];
            j += 1;
        }
        let mut ks = scalar::encrypt_block_with_rks(rks, &tweak_i, tag_v);
        let off = blk_idx * 32;
        let mut m = 0usize;
        while m < 32 {
            dst[off + m] = src[off + m] ^ ks[m];
            m += 1;
        }
        zeroize_bytes(&mut ks);
        blk_idx += 1;
    }
}

/// In-place tweakable CTR XOR resolving `backend` safely before dispatching.
pub fn ctr_crypt_in_place_with_backend(
    rks: &RoundKeys,
    tag_v: &[u8; 32],
    buf: &mut [u8],
    backend: Backend,
) {
    ctr_crypt_in_place_from_block(rks, tag_v, 0, buf, resolve_backend(backend));
}

/// In-place tweakable CTR XOR starting at 32-byte block counter `start_blk_idx` (resolving `backend`).
pub fn ctr_crypt_in_place_from_block_with_backend(
    rks: &RoundKeys,
    tag_v: &[u8; 32],
    start_blk_idx: u64,
    buf: &mut [u8],
    backend: Backend,
) {
    ctr_crypt_in_place_from_block(rks, tag_v, start_blk_idx, buf, resolve_backend(backend));
}

/// In-place tweakable CTR XOR across `buf` using a verified [`ResolvedBackend`] proof token.
pub fn ctr_crypt_in_place(
    rks: &RoundKeys,
    tag_v: &[u8; 32],
    buf: &mut [u8],
    backend: ResolvedBackend,
) {
    ctr_crypt_in_place_from_block(rks, tag_v, 0, buf, backend);
}

/// In-place tweakable CTR XOR starting at 32-byte block counter `start_blk_idx`.
pub fn ctr_crypt_in_place_from_block(
    rks: &RoundKeys,
    tag_v: &[u8; 32],
    start_blk_idx: u64,
    buf: &mut [u8],
    backend: ResolvedBackend,
) {
    let n_full = buf.len() / 32;
    let rem = buf.len() % 32;
    let (full_bytes, tail_bytes) = buf.split_at_mut(n_full * 32);

    parallel_for_mut_chunks(full_bytes, 256, 1024 * 32, 256 * 32, |byte_off, chunk| {
        let base_blk = start_blk_idx.wrapping_add((byte_off / 32) as u64);
        ctr_crypt_full_blocks_seq(rks, tag_v, base_blk, chunk, backend);
    });

    if rem > 0 {
        let mut tweak_i = *tag_v;
        let cnt = start_blk_idx.wrapping_add(n_full as u64).to_le_bytes();
        let mut j = 0usize;
        while j < 8 {
            tweak_i[j] ^= cnt[j];
            j += 1;
        }
        let mut ks = scalar::encrypt_block_with_rks(rks, &tweak_i, tag_v);
        let mut m = 0usize;
        while m < rem {
            tail_bytes[m] ^= ks[m];
            m += 1;
        }
        zeroize_bytes(&mut ks);
    }
}

fn ctr_crypt_full_blocks_seq(
    rks: &RoundKeys,
    tag_v: &[u8; 32],
    base_blk_idx: u64,
    buf: &mut [u8],
    backend: ResolvedBackend,
) {
    let n_full = buf.len() / 32;
    let mut blk_idx = 0usize;

    #[cfg(target_arch = "x86_64")]
    {
        if backend.is_avx512_gfni() && blk_idx + 8 <= n_full {
            // SAFETY: Sealed `ResolvedBackend` token guarantees AVX-512 + GFNI + VBMI2.
            let done = unsafe {
                simd_avx512_gfni::ctr_crypt_bulk_in_place_avx512_gfni(
                    rks,
                    tag_v,
                    base_blk_idx.wrapping_add(blk_idx as u64),
                    &mut buf[blk_idx * 32..],
                )
            };
            blk_idx += done;
        } else if backend.is_avx512() && blk_idx + 8 <= n_full {
            while blk_idx + 8 <= n_full {
                let ctr = base_blk_idx + blk_idx as u64;
                // SAFETY: Sealed `ResolvedBackend` token guarantees AVX-512 support.
                let mut kss = unsafe { simd_avx512::ctr_keystream_8x_avx512(rks, tag_v, ctr) };
                let mut k = 0usize;
                while k < 8 {
                    let off = (blk_idx + k) * 32;
                    let mut j = 0usize;
                    while j < 32 {
                        buf[off + j] ^= kss[k][j];
                        j += 1;
                    }
                    k += 1;
                }
                for blk in kss.iter_mut() {
                    zeroize_bytes(blk);
                }
                blk_idx += 8;
            }
        }
        if (backend.is_avx512_gfni() || backend.is_avx512() || backend.is_avx2())
            && blk_idx + 4 <= n_full
        {
            while blk_idx + 4 <= n_full {
                let ctr = base_blk_idx + blk_idx as u64;
                // SAFETY: Sealed `ResolvedBackend` token guarantees AVX2 support.
                let mut kss = unsafe { simd_avx2::ctr_keystream_4x_avx2(rks, tag_v, ctr) };
                let mut k = 0usize;
                while k < 4 {
                    let off = (blk_idx + k) * 32;
                    let mut j = 0usize;
                    while j < 32 {
                        buf[off + j] ^= kss[k][j];
                        j += 1;
                    }
                    k += 1;
                }
                for blk in kss.iter_mut() {
                    zeroize_bytes(blk);
                }
                blk_idx += 4;
            }
        }
    }

    while blk_idx < n_full {
        let mut tweak_i = *tag_v;
        let cnt = (base_blk_idx + blk_idx as u64).to_le_bytes();
        let mut j = 0usize;
        while j < 8 {
            tweak_i[j] ^= cnt[j];
            j += 1;
        }
        let mut ks = scalar::encrypt_block_with_rks(rks, &tweak_i, tag_v);
        let off = blk_idx * 32;
        let mut m = 0usize;
        while m < 32 {
            buf[off + m] ^= ks[m];
            m += 1;
        }
        zeroize_bytes(&mut ks);
        blk_idx += 1;
    }
}

#[cfg(feature = "alloc")]
fn build_stream_chunk_nonce(
    base_nonce: &[u8; 16],
    base_nonce_len: usize,
    chunk_index: u64,
    is_final: bool,
) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..16].copy_from_slice(base_nonce);
    out[16..24].copy_from_slice(&chunk_index.to_le_bytes());
    out[24..28].copy_from_slice(&(base_nonce_len as u32).to_le_bytes());
    out[28..32].copy_from_slice(&(if is_final { 1u32 } else { 0u32 }).to_le_bytes());
    out
}

/// Chunked, tag-chained Aether-SIV-256 streaming encryptor (`O(chunk_size)` constant RAM).
///
/// Callers must pass `is_final = true` on the final chunk and verify completion via [`Self::finish`].
#[cfg(feature = "alloc")]
pub struct AetherSivStreamEncryptor {
    inner: AetherSiv256,
    base_nonce: [u8; 16],
    base_nonce_len: usize,
    stream_ad: Vec<u8>,
    prev_tag: [u8; 32],
    chunk_index: u64,
    finished: bool,
}

#[cfg(feature = "alloc")]
impl Drop for AetherSivStreamEncryptor {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.base_nonce);
        zeroize_bytes(&mut self.stream_ad);
        zeroize_bytes(&mut self.prev_tag);
    }
}

#[cfg(feature = "alloc")]
impl AetherSivStreamEncryptor {
    /// Initialize a streaming encryptor with `base_nonce.len() <= 16` and domain-separated subkey (`dom_id = 6`).
    pub fn new(key: &[u8; 32], base_nonce: &[u8], stream_ad: &[u8]) -> Result<Self, Error> {
        if base_nonce.len() > 16 {
            return Err(Error::NonceTooLong);
        }
        let mut master = scalar::expand_key(key);
        let mut stream_key = derive_subkey_raw(&master, 6);
        zeroize_states(&mut master);
        let inner = AetherSiv256::new(&stream_key);
        zeroize_bytes(&mut stream_key);

        let mut bn = [0u8; 16];
        bn[..base_nonce.len()].copy_from_slice(base_nonce);
        Ok(Self {
            inner,
            base_nonce: bn,
            base_nonce_len: base_nonce.len(),
            stream_ad: stream_ad.to_vec(),
            prev_tag: [0u8; 32],
            chunk_index: 0,
            finished: false,
        })
    }

    pub const fn is_finished(&self) -> bool {
        self.finished
    }

    pub const fn chunk_index(&self) -> u64 {
        self.chunk_index
    }

    /// Verify that a final chunk (`is_final = true`) was emitted and the stream is closed.
    pub fn finish(&self) -> Result<(), Error> {
        if self.finished {
            Ok(())
        } else {
            Err(Error::StreamNotFinished)
        }
    }

    /// Authenticate and encrypt one chunk using the fastest available SIMD backend.
    pub fn encrypt_chunk(&mut self, pt: &[u8], is_final: bool) -> Result<(Vec<u8>, [u8; 32]), Error> {
        self.encrypt_chunk_with_backend(pt, is_final, Backend::Auto)
    }

    /// Authenticate and encrypt one chunk using an explicit backend selector.
    pub fn encrypt_chunk_with_backend(
        &mut self,
        pt: &[u8],
        is_final: bool,
        backend: Backend,
    ) -> Result<(Vec<u8>, [u8; 32]), Error> {
        if self.finished || (self.chunk_index == u64::MAX && !is_final) {
            return Err(Error::StreamFinished);
        }
        let mut chunk_nonce = build_stream_chunk_nonce(
            &self.base_nonce,
            self.base_nonce_len,
            self.chunk_index,
            is_final,
        );
        let ad: &[u8] = if self.chunk_index == 0 {
            &self.stream_ad
        } else {
            &self.prev_tag
        };
        let res = self
            .inner
            .encrypt_with_backend(&chunk_nonce, ad, pt, backend);
        zeroize_bytes(&mut chunk_nonce);
        let (ct, tag) = res?;
        self.prev_tag = tag;
        if self.chunk_index == 0 {
            zeroize_bytes(&mut self.stream_ad);
            self.stream_ad.clear();
        }
        if is_final {
            self.finished = true;
        } else {
            self.chunk_index += 1;
        }
        Ok((ct, tag))
    }
}

/// Chunked, tag-chained Aether-SIV-256 streaming decryptor (`O(chunk_size)` constant RAM).
///
/// Individual chunks are authenticated incrementally as they arrive, but the full stream MUST NOT
/// be considered complete or protected against truncation until [`Self::finish`] returns `Ok(())`.
#[cfg(feature = "alloc")]
pub struct AetherSivStreamDecryptor {
    inner: AetherSiv256,
    base_nonce: [u8; 16],
    base_nonce_len: usize,
    stream_ad: Vec<u8>,
    prev_tag: [u8; 32],
    chunk_index: u64,
    finished: bool,
}

#[cfg(feature = "alloc")]
impl Drop for AetherSivStreamDecryptor {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.base_nonce);
        zeroize_bytes(&mut self.stream_ad);
        zeroize_bytes(&mut self.prev_tag);
    }
}

#[cfg(feature = "alloc")]
impl AetherSivStreamDecryptor {
    /// Initialize a streaming decryptor with `base_nonce.len() <= 16` and domain-separated subkey (`dom_id = 6`).
    pub fn new(key: &[u8; 32], base_nonce: &[u8], stream_ad: &[u8]) -> Result<Self, Error> {
        if base_nonce.len() > 16 {
            return Err(Error::NonceTooLong);
        }
        let mut master = scalar::expand_key(key);
        let mut stream_key = derive_subkey_raw(&master, 6);
        zeroize_states(&mut master);
        let inner = AetherSiv256::new(&stream_key);
        zeroize_bytes(&mut stream_key);

        let mut bn = [0u8; 16];
        bn[..base_nonce.len()].copy_from_slice(base_nonce);
        Ok(Self {
            inner,
            base_nonce: bn,
            base_nonce_len: base_nonce.len(),
            stream_ad: stream_ad.to_vec(),
            prev_tag: [0u8; 32],
            chunk_index: 0,
            finished: false,
        })
    }

    pub const fn is_finished(&self) -> bool {
        self.finished
    }

    pub const fn chunk_index(&self) -> u64 {
        self.chunk_index
    }

    /// Verify that a valid final chunk (`is_final = true`) was authenticated, preventing silent truncation.
    pub fn finish(&self) -> Result<(), Error> {
        if self.finished {
            Ok(())
        } else {
            Err(Error::StreamNotFinished)
        }
    }

    /// Decrypt and verify one chunk using the fastest available SIMD backend.
    pub fn decrypt_chunk(
        &mut self,
        ct: &[u8],
        tag: &[u8; 32],
        is_final: bool,
    ) -> Result<Vec<u8>, Error> {
        self.decrypt_chunk_with_backend(ct, tag, is_final, Backend::Auto)
    }

    /// Decrypt and verify one chunk; leaves stream state unchanged and zeroizes plaintext on auth failure.
    pub fn decrypt_chunk_with_backend(
        &mut self,
        ct: &[u8],
        tag: &[u8; 32],
        is_final: bool,
        backend: Backend,
    ) -> Result<Vec<u8>, Error> {
        if self.finished || (self.chunk_index == u64::MAX && !is_final) {
            return Err(Error::StreamFinished);
        }
        let mut chunk_nonce = build_stream_chunk_nonce(
            &self.base_nonce,
            self.base_nonce_len,
            self.chunk_index,
            is_final,
        );
        let ad: &[u8] = if self.chunk_index == 0 {
            &self.stream_ad
        } else {
            &self.prev_tag
        };
        let res = self
            .inner
            .decrypt_with_backend(&chunk_nonce, ad, ct, tag, backend);
        zeroize_bytes(&mut chunk_nonce);
        let pt = res?;
        self.prev_tag = *tag;
        if self.chunk_index == 0 {
            zeroize_bytes(&mut self.stream_ad);
            self.stream_ad.clear();
        }
        if is_final {
            self.finished = true;
        } else {
            self.chunk_index += 1;
        }
        Ok(pt)
    }
}
