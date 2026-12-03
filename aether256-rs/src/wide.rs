//! Aether-Wide-256: length-preserving HCTR2-inspired custom wide-block cipher (STPRP design goal).
//!
//! Built purely on the frozen Aether-256 v0.5 tweakable block cipher (zero separate
//! polynomial multiplier) using domain-separated subkeys (`dom_id = 7..12`):
//! - `WIDE_LEAF = 7`, `WIDE_NODE = 8`, `WIDE_FINAL = 9`, `WIDE_ROOT = 10` (TDM tree hash)
//! - `WIDE_MID = 11` (middle TBC), `WIDE_CTR = 12` (parallel XCTR tail encryption)
//!
//! Guarantees exact length preservation for any buffer `len >= 32` bytes (zero tag overhead)
//! and empirical full-sector diffusion (~50% bit flips across the entire sector on any 1-bit flip).
//! Security note: Aether-Wide-256 is an HCTR2-inspired custom construction whose STPRP security is
//! a design goal (formal proofs of HCTR2 do not transfer automatically), and it is NOT authenticated:
//! modified ciphertexts decrypt to altered plaintexts without raising an integrity error.

#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};

#[cfg(feature = "alloc")]
use crate::parallel::parallel_for_mut_chunks;
#[cfg(feature = "alloc")]
use crate::scalar;
#[cfg(feature = "alloc")]
use crate::siv::{
    compress_leaves_zero_copy, ctr_crypt_in_place, derive_subkey, reduce_tdm_tree, resolve_backend,
    Backend, Error, ResolvedBackend, RoundKeys,
};
#[cfg(feature = "alloc")]
use crate::state::{xor_bytes_32, zeroize_bytes, zeroize_states};

/// Pre-expanded domain-separated subkey context for Aether-Wide-256.
#[cfg(feature = "alloc")]
pub struct AetherWide256 {
    leaf: RoundKeys,
    node: RoundKeys,
    final_rk: RoundKeys,
    root: RoundKeys,
    mid: RoundKeys,
    ctr: RoundKeys,
}

#[cfg(feature = "alloc")]
impl Drop for AetherWide256 {
    fn drop(&mut self) {
        zeroize_states(&mut self.leaf);
        zeroize_states(&mut self.node);
        zeroize_states(&mut self.final_rk);
        zeroize_states(&mut self.root);
        zeroize_states(&mut self.mid);
        zeroize_states(&mut self.ctr);
    }
}

#[cfg(feature = "alloc")]
impl AetherWide256 {
    /// Expand a 256-bit master key into the six domain-separated Aether-Wide-256 subkeys (`dom_id = 7..12`).
    pub fn new(key: &[u8; 32]) -> Self {
        let mut master = scalar::expand_key(key);
        let leaf = derive_subkey(&master, 7);
        let node = derive_subkey(&master, 8);
        let final_rk = derive_subkey(&master, 9);
        let root = derive_subkey(&master, 10);
        let mid = derive_subkey(&master, 11);
        let ctr = derive_subkey(&master, 12);
        zeroize_states(&mut master);
        Self {
            leaf,
            node,
            final_rk,
            root,
            mid,
            ctr,
        }
    }

    /// Encrypt a sector/buffer (`pt.len() >= 32`, `tweak.len() <= 32`) using the fastest SIMD backend.
    pub fn encrypt(&self, tweak: &[u8], pt: &[u8]) -> Result<Vec<u8>, Error> {
        self.encrypt_with_backend(tweak, pt, Backend::Auto)
    }

    /// Decrypt a sector/buffer (`ct.len() >= 32`, `tweak.len() <= 32`) using the fastest SIMD backend.
    pub fn decrypt(&self, tweak: &[u8], ct: &[u8]) -> Result<Vec<u8>, Error> {
        self.decrypt_with_backend(tweak, ct, Backend::Auto)
    }

    /// Encrypt a sector/buffer using an explicit backend selector.
    pub fn encrypt_with_backend(
        &self,
        tweak: &[u8],
        pt: &[u8],
        backend: Backend,
    ) -> Result<Vec<u8>, Error> {
        let mut out = pt.to_vec();
        self.encrypt_in_place_with_backend(tweak, &mut out, backend)?;
        Ok(out)
    }

    /// Decrypt a sector/buffer using an explicit backend selector.
    pub fn decrypt_with_backend(
        &self,
        tweak: &[u8],
        ct: &[u8],
        backend: Backend,
    ) -> Result<Vec<u8>, Error> {
        let mut out = ct.to_vec();
        self.decrypt_in_place_with_backend(tweak, &mut out, backend)?;
        Ok(out)
    }

    /// Encrypt a sector/buffer in place (`buf.len() >= 32`, `tweak.len() <= 32`).
    pub fn encrypt_in_place(&self, tweak: &[u8], buf: &mut [u8]) -> Result<(), Error> {
        self.encrypt_in_place_with_backend(tweak, buf, Backend::Auto)
    }

    /// Decrypt a sector/buffer in place (`buf.len() >= 32`, `tweak.len() <= 32`).
    pub fn decrypt_in_place(&self, tweak: &[u8], buf: &mut [u8]) -> Result<(), Error> {
        self.decrypt_in_place_with_backend(tweak, buf, Backend::Auto)
    }

    /// Encrypt a sector/buffer in place using an explicit backend selector.
    pub fn encrypt_in_place_with_backend(
        &self,
        tweak: &[u8],
        buf: &mut [u8],
        backend: Backend,
    ) -> Result<(), Error> {
        if tweak.len() > 32 {
            return Err(Error::TweakTooLong);
        }
        if buf.len() < 32 {
            return Err(Error::InputTooShort);
        }
        let resolved = resolve_backend(backend);
        self.encrypt_in_place_resolved(tweak, buf, resolved);
        Ok(())
    }

    /// Decrypt a sector/buffer in place using an explicit backend selector.
    pub fn decrypt_in_place_with_backend(
        &self,
        tweak: &[u8],
        buf: &mut [u8],
        backend: Backend,
    ) -> Result<(), Error> {
        if tweak.len() > 32 {
            return Err(Error::TweakTooLong);
        }
        if buf.len() < 32 {
            return Err(Error::InputTooShort);
        }
        let resolved = resolve_backend(backend);
        self.decrypt_in_place_resolved(tweak, buf, resolved);
        Ok(())
    }

    /// Encrypt a contiguous batch of equal-sized sectors in place across CPU threads.
    pub fn encrypt_sectors(
        &self,
        tweaks: &[[u8; 32]],
        sectors: &mut [u8],
        sector_size: usize,
    ) -> Result<(), Error> {
        self.encrypt_sectors_with_backend(tweaks, sectors, sector_size, Backend::Auto)
    }

    /// Decrypt a contiguous batch of equal-sized sectors in place across CPU threads.
    pub fn decrypt_sectors(
        &self,
        tweaks: &[[u8; 32]],
        sectors: &mut [u8],
        sector_size: usize,
    ) -> Result<(), Error> {
        self.decrypt_sectors_with_backend(tweaks, sectors, sector_size, Backend::Auto)
    }

    /// Encrypt a contiguous batch of equal-sized sectors in place with an explicit backend.
    pub fn encrypt_sectors_with_backend(
        &self,
        tweaks: &[[u8; 32]],
        sectors: &mut [u8],
        sector_size: usize,
        backend: Backend,
    ) -> Result<(), Error> {
        if sector_size < 32 {
            return Err(Error::InputTooShort);
        }
        if tweaks.len().checked_mul(sector_size) != Some(sectors.len()) {
            return Err(Error::InvalidLayout);
        }
        if tweaks.is_empty() {
            return Ok(());
        }
        let resolved = resolve_backend(backend);
        let min_total = sector_size.saturating_mul(4);
        let min_per_thread = sector_size.saturating_mul(2);
        parallel_for_mut_chunks(sectors, sector_size, min_total, min_per_thread, |byte_off, batch| {
            let start_sec = byte_off / sector_size;
            for (idx, sec) in batch.chunks_exact_mut(sector_size).enumerate() {
                self.encrypt_in_place_resolved(&tweaks[start_sec + idx], sec, resolved);
            }
        });
        Ok(())
    }

    /// Decrypt a contiguous batch of equal-sized sectors in place with an explicit backend.
    pub fn decrypt_sectors_with_backend(
        &self,
        tweaks: &[[u8; 32]],
        sectors: &mut [u8],
        sector_size: usize,
        backend: Backend,
    ) -> Result<(), Error> {
        if sector_size < 32 {
            return Err(Error::InputTooShort);
        }
        if tweaks.len().checked_mul(sector_size) != Some(sectors.len()) {
            return Err(Error::InvalidLayout);
        }
        if tweaks.is_empty() {
            return Ok(());
        }
        let resolved = resolve_backend(backend);
        let min_total = sector_size.saturating_mul(4);
        let min_per_thread = sector_size.saturating_mul(2);
        parallel_for_mut_chunks(sectors, sector_size, min_total, min_per_thread, |byte_off, batch| {
            let start_sec = byte_off / sector_size;
            for (idx, sec) in batch.chunks_exact_mut(sector_size).enumerate() {
                self.decrypt_in_place_resolved(&tweaks[start_sec + idx], sec, resolved);
            }
        });
        Ok(())
    }

    fn encrypt_in_place_resolved(&self, tweak: &[u8], buf: &mut [u8], resolved: ResolvedBackend) {
        let mut tweak_blk = [0u8; 32];
        tweak_blk[..tweak.len()].copy_from_slice(tweak);

        let (head, tail) = buf.split_at_mut(32);
        let mut mm = [0u8; 32];
        mm.copy_from_slice(head);

        let mut h_in = self.wide_hash(tweak, &tweak_blk, tail, resolved);
        xor_bytes_32(&mut mm, &h_in);

        let mut uu = scalar::encrypt_block_with_rks(&self.mid, &tweak_blk, &mm);
        let mut s = mm;
        xor_bytes_32(&mut s, &uu);
        xor_bytes_32(&mut s, &tweak_blk);

        if !tail.is_empty() {
            ctr_crypt_in_place(&self.ctr, &s, tail, resolved);
        }

        let mut h_out = self.wide_hash(tweak, &tweak_blk, tail, resolved);
        let mut u = uu;
        xor_bytes_32(&mut u, &h_out);
        head.copy_from_slice(&u);

        zeroize_bytes(&mut tweak_blk);
        zeroize_bytes(&mut h_in);
        zeroize_bytes(&mut mm);
        zeroize_bytes(&mut uu);
        zeroize_bytes(&mut s);
        zeroize_bytes(&mut h_out);
        zeroize_bytes(&mut u);
    }

    fn decrypt_in_place_resolved(&self, tweak: &[u8], buf: &mut [u8], resolved: ResolvedBackend) {
        let mut tweak_blk = [0u8; 32];
        tweak_blk[..tweak.len()].copy_from_slice(tweak);

        let (head, tail) = buf.split_at_mut(32);
        let mut uu = [0u8; 32];
        uu.copy_from_slice(head);

        let mut h_out = self.wide_hash(tweak, &tweak_blk, tail, resolved);
        xor_bytes_32(&mut uu, &h_out);

        let mut mm = scalar::decrypt_block_with_rks(&self.mid, &tweak_blk, &uu);
        let mut s = mm;
        xor_bytes_32(&mut s, &uu);
        xor_bytes_32(&mut s, &tweak_blk);

        if !tail.is_empty() {
            ctr_crypt_in_place(&self.ctr, &s, tail, resolved);
        }

        let mut h_in = self.wide_hash(tweak, &tweak_blk, tail, resolved);
        let mut m = mm;
        xor_bytes_32(&mut m, &h_in);
        head.copy_from_slice(&m);

        zeroize_bytes(&mut tweak_blk);
        zeroize_bytes(&mut h_out);
        zeroize_bytes(&mut uu);
        zeroize_bytes(&mut mm);
        zeroize_bytes(&mut s);
        zeroize_bytes(&mut h_in);
        zeroize_bytes(&mut m);
    }

    fn wide_hash(
        &self,
        tweak: &[u8],
        tweak_blk: &[u8; 32],
        data: &[u8],
        backend: ResolvedBackend,
    ) -> [u8; 32] {
        let n_leaves = (data.len() / 64) + 1;
        let mut nodes = vec![[0u8; 32]; n_leaves];
        compress_leaves_zero_copy(&self.leaf, &[], data, &mut nodes, backend);
        let mut root_node = reduce_tdm_tree(&self.node, nodes, backend);

        let mut meta = [0u8; 32];
        meta[0..8].copy_from_slice(&(data.len() as u64).to_le_bytes());
        meta[8..16].copy_from_slice(&(tweak.len() as u64).to_le_bytes());

        let mut h_final = scalar::tdm_compress_1x(&self.final_rk, &root_node, &meta);
        zeroize_bytes(&mut root_node);
        zeroize_bytes(&mut meta);

        let out = scalar::tdm_compress_1x(&self.root, tweak_blk, &h_final);
        zeroize_bytes(&mut h_final);
        out
    }
}
