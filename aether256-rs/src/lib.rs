//! Zero-dependency constant-time Aether-256 v1.0.0, Aether-SIV-256, and Aether-Wide-256 library.

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod parallel;
pub mod scalar;
#[cfg(target_arch = "x86_64")]
pub mod simd_avx2;
#[cfg(target_arch = "x86_64")]
pub mod simd_avx512;
#[cfg(target_arch = "x86_64")]
pub mod simd_avx512_gfni;
pub mod siv;
pub mod state;
pub mod wide;

pub use parallel::{active_threads, max_threads, set_max_threads, shutdown_pool};
pub use scalar::{decrypt_block, encrypt_block, expand_key, inv_key_step};
#[cfg(feature = "alloc")]
pub use siv::{AetherSiv256, AetherSivStreamDecryptor, AetherSivStreamEncryptor};
pub use siv::{resolve_backend, Backend, Error, ResolvedBackend};
pub use state::{RoundKeys, State, DEFAULT_ROUNDS, KEY_SCHEDULE_WORDS};
#[cfg(feature = "alloc")]
pub use wide::AetherWide256;
