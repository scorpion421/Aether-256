//! Zen 4 throughput benchmarks and canonical pre-allocated dudect Welch's t-test audit for Aether-256 v1.0.0.

use std::hint::black_box;
use std::time::Instant;

use aether256::parallel::{active_threads, set_max_threads};
use aether256::scalar;
use aether256::siv::{ctr_crypt_in_place, resolve_backend, AetherSiv256, Backend};
use aether256::state::RoundKeys;
use aether256::wide::AetherWide256;

#[cfg(target_arch = "x86_64")]
use aether256::{simd_avx2, simd_avx512, simd_avx512_gfni};

struct XorShift64(u64);

impl XorShift64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn rdtsc_begin() -> u64 {
    core::arch::x86_64::_mm_lfence();
    let t = core::arch::x86_64::_rdtsc();
    core::arch::x86_64::_mm_lfence();
    t
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn rdtsc_end() -> u64 {
    core::arch::x86_64::_mm_lfence();
    let t = core::arch::x86_64::_rdtsc();
    core::arch::x86_64::_mm_lfence();
    t
}

#[derive(Clone, Default)]
struct OnlineStats {
    n: f64,
    mean: f64,
    m2: f64,
}

impl OnlineStats {
    #[inline]
    fn push(&mut self, x: f64) {
        self.n += 1.0;
        let delta = x - self.mean;
        self.mean += delta / self.n;
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    fn welch_t(&self, other: &Self) -> f64 {
        if self.n < 2.0 || other.n < 2.0 {
            return 0.0;
        }
        let v1 = self.m2 / (self.n - 1.0);
        let v2 = other.m2 / (other.n - 1.0);
        let denom = (v1 / self.n + v2 / other.n).sqrt();
        if denom == 0.0 {
            0.0
        } else {
            (self.mean - other.mean) / denom
        }
    }
}

fn cropped_welch_t(c0: &[u64], c1: &[u64], keep_frac: f64) -> (f64, f64, f64) {
    let mut pooled = Vec::with_capacity(c0.len() + c1.len());
    pooled.extend_from_slice(c0);
    pooled.extend_from_slice(c1);
    pooled.sort_unstable();
    let idx = ((pooled.len() as f64) * keep_frac).floor() as usize;
    let cutoff = pooled[idx.min(pooled.len().saturating_sub(1))];

    let mut s0 = OnlineStats::default();
    let mut s1 = OnlineStats::default();
    for &x in c0 {
        if x <= cutoff {
            s0.push(x as f64);
        }
    }
    for &x in c1 {
        if x <= cutoff {
            s1.push(x as f64);
        }
    }
    (s0.welch_t(&s1), s0.mean, s1.mean)
}

fn shuffle_paired<T>(rng: &mut XorShift64, items: &mut [T], classes: &mut [u8]) {
    let n = items.len();
    for i in (1..n).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        items.swap(i, j);
        classes.swap(i, j);
    }
}

fn calibrate_tsc_ghz() -> f64 {
    let t0 = Instant::now();
    let c0 = unsafe { rdtsc_begin() };
    while t0.elapsed().as_millis() < 250 {}
    let c1 = unsafe { rdtsc_end() };
    let dt_ns = t0.elapsed().as_secs_f64() * 1e9;
    (c1.wrapping_sub(c0) as f64) / dt_ns
}

fn print_dudect_row(name: &str, c0: &[u64], c1: &[u64]) {
    let (t_all, m0_all, m1_all) = cropped_welch_t(c0, c1, 1.0);
    let (t_99, _, _) = cropped_welch_t(c0, c1, 0.99);
    let (t_95, m0_95, m1_95) = cropped_welch_t(c0, c1, 0.95);
    let (t_90, _, _) = cropped_welch_t(c0, c1, 0.90);
    let delta_95 = m0_95 - m1_95;
    let max_t = t_all
        .abs()
        .max(t_99.abs())
        .max(t_95.abs())
        .max(t_90.abs());
    let verdict = if max_t < 4.5 {
        "PASS (|t| < 4.5)"
    } else {
        "WARN (|t| >= 4.5)"
    };
    println!(
        "  {name:<22} | m0={m0_all:6.1} m1={m1_all:6.1} d95={delta_95:+6.2} | t_all={t_all:+6.2} t_99={t_99:+6.2} t_95={t_95:+6.2} t_90={t_90:+6.2} | {verdict}"
    );
}

#[derive(Clone)]
struct Enc1xCase {
    rks: RoundKeys,
    twk: [u8; 32],
    pt: [u8; 32],
}

#[derive(Clone)]
struct Enc4xCase {
    rks: RoundKeys,
    twk: [[u8; 32]; 4],
    pt: [[u8; 32]; 4],
}

#[derive(Clone)]
struct Enc8xCase {
    rks: RoundKeys,
    twk: [[u8; 32]; 8],
    pt: [[u8; 32]; 8],
}

#[derive(Clone)]
struct Enc16xCase {
    rks: RoundKeys,
    twk: [[u8; 32]; 16],
    pt: [[u8; 32]; 16],
}

fn run_dudect_profile(label: &str, all_zero_class0: bool, rng: &mut XorShift64) {
    // 512 entries per batch fit cleanly inside Zen 4's 1 MiB L2 cache (< 880 KiB max).
    const BATCH_SIZE: usize = 512;
    const ROUNDS: usize = 391; // 512 * 391 = 200,192 samples (>= 100,096 per class)
    const HALF: usize = BATCH_SIZE / 2;

    println!("  --- {label} (N=100096 per class, batch={BATCH_SIZE}, L2-resident) ---");

    let mut fixed_key = [0u8; 32];
    let mut fixed_twk = [0u8; 32];
    let mut fixed_pt = [0u8; 32];
    if !all_zero_class0 {
        rng.fill_bytes(&mut fixed_key);
        rng.fill_bytes(&mut fixed_twk);
        rng.fill_bytes(&mut fixed_pt);
    }
    let fixed_rks = scalar::expand_key(&fixed_key);

    let mut times = vec![0u64; BATCH_SIZE];
    let mut classes = vec![0u8; BATCH_SIZE];
    let mut c0 = Vec::with_capacity(HALF * ROUNDS);
    let mut c1 = Vec::with_capacity(HALF * ROUNDS);

    // 1. expand_key (Scalar)
    let mut ks_inputs = vec![[0u8; 32]; BATCH_SIZE];
    for _ in 0..10_000 {
        black_box(scalar::expand_key(black_box(&fixed_key)));
    }
    c0.clear();
    c1.clear();
    for _ in 0..ROUNDS {
        for i in 0..HALF {
            ks_inputs[i] = fixed_key;
            classes[i] = 0;
        }
        for i in HALF..BATCH_SIZE {
            rng.fill_bytes(&mut ks_inputs[i]);
            classes[i] = 1;
        }
        shuffle_paired(rng, &mut ks_inputs, &mut classes);
        for i in 0..BATCH_SIZE {
            let k_ptr = black_box(&ks_inputs[i]);
            let t0 = unsafe { rdtsc_begin() };
            let rks = scalar::expand_key(k_ptr);
            let t1 = unsafe { rdtsc_end() };
            black_box(rks);
            times[i] = t1.wrapping_sub(t0);
        }
        for i in 0..BATCH_SIZE {
            if classes[i] == 0 {
                c0.push(times[i]);
            } else {
                c1.push(times[i]);
            }
        }
    }
    print_dudect_row("expand_key (Scalar)", &c0, &c1);

    // 2. encrypt_1x (Scalar)
    let fixed_1x = Enc1xCase {
        rks: fixed_rks,
        twk: fixed_twk,
        pt: fixed_pt,
    };
    let mut e1_inputs = vec![fixed_1x.clone(); BATCH_SIZE];
    for _ in 0..10_000 {
        black_box(scalar::encrypt_block_with_rks(
            black_box(&fixed_1x.rks),
            black_box(&fixed_1x.twk),
            black_box(&fixed_1x.pt),
        ));
    }
    c0.clear();
    c1.clear();
    for _ in 0..ROUNDS {
        for i in 0..HALF {
            e1_inputs[i] = fixed_1x.clone();
            classes[i] = 0;
        }
        for i in HALF..BATCH_SIZE {
            let mut k = [0u8; 32];
            rng.fill_bytes(&mut k);
            e1_inputs[i].rks = scalar::expand_key(&k);
            rng.fill_bytes(&mut e1_inputs[i].twk);
            rng.fill_bytes(&mut e1_inputs[i].pt);
            classes[i] = 1;
        }
        shuffle_paired(rng, &mut e1_inputs, &mut classes);
        for i in 0..BATCH_SIZE {
            let item = black_box(&e1_inputs[i]);
            let t0 = unsafe { rdtsc_begin() };
            let ct = scalar::encrypt_block_with_rks(&item.rks, &item.twk, &item.pt);
            let t1 = unsafe { rdtsc_end() };
            black_box(ct);
            times[i] = t1.wrapping_sub(t0);
        }
        for i in 0..BATCH_SIZE {
            if classes[i] == 0 {
                c0.push(times[i]);
            } else {
                c1.push(times[i]);
            }
        }
    }
    print_dudect_row("encrypt_1x (Scalar)", &c0, &c1);

    // 3. encrypt_4x (AVX2)
    if resolve_backend(Backend::Avx2).is_avx2() {
        let mut fixed_tw4 = [fixed_twk; 4];
        let mut fixed_pt4 = [fixed_pt; 4];
        if !all_zero_class0 {
            for j in 0..4 {
                rng.fill_bytes(&mut fixed_tw4[j]);
                rng.fill_bytes(&mut fixed_pt4[j]);
            }
        }
        let fixed_4x = Enc4xCase {
            rks: fixed_rks,
            twk: fixed_tw4,
            pt: fixed_pt4,
        };
        let mut e4_inputs = vec![fixed_4x.clone(); BATCH_SIZE];
        for _ in 0..10_000 {
            black_box(unsafe {
                simd_avx2::encrypt_4x_avx2(
                    black_box(&fixed_4x.rks),
                    black_box(&fixed_4x.twk),
                    black_box(&fixed_4x.pt),
                )
            });
        }
        c0.clear();
        c1.clear();
        for _ in 0..ROUNDS {
            for i in 0..HALF {
                e4_inputs[i] = fixed_4x.clone();
                classes[i] = 0;
            }
            for i in HALF..BATCH_SIZE {
                let mut k = [0u8; 32];
                rng.fill_bytes(&mut k);
                e4_inputs[i].rks = scalar::expand_key(&k);
                for j in 0..4 {
                    rng.fill_bytes(&mut e4_inputs[i].twk[j]);
                    rng.fill_bytes(&mut e4_inputs[i].pt[j]);
                }
                classes[i] = 1;
            }
            shuffle_paired(rng, &mut e4_inputs, &mut classes);
            for i in 0..BATCH_SIZE {
                let item = black_box(&e4_inputs[i]);
                let t0 = unsafe { rdtsc_begin() };
                let ct = unsafe { simd_avx2::encrypt_4x_avx2(&item.rks, &item.twk, &item.pt) };
                let t1 = unsafe { rdtsc_end() };
                black_box(ct);
                times[i] = t1.wrapping_sub(t0);
            }
            for i in 0..BATCH_SIZE {
                if classes[i] == 0 {
                    c0.push(times[i]);
                } else {
                    c1.push(times[i]);
                }
            }
        }
        print_dudect_row("encrypt_4x (AVX2)", &c0, &c1);
    }

    // 4. encrypt_8x (AVX-512)
    if resolve_backend(Backend::Avx512).is_avx512() {
        let mut fixed_tw8 = [fixed_twk; 8];
        let mut fixed_pt8 = [fixed_pt; 8];
        if !all_zero_class0 {
            for j in 0..8 {
                rng.fill_bytes(&mut fixed_tw8[j]);
                rng.fill_bytes(&mut fixed_pt8[j]);
            }
        }
        let fixed_8x = Enc8xCase {
            rks: fixed_rks,
            twk: fixed_tw8,
            pt: fixed_pt8,
        };
        let mut e8_inputs = vec![fixed_8x.clone(); BATCH_SIZE];
        for _ in 0..10_000 {
            black_box(unsafe {
                simd_avx512::encrypt_8x_avx512(
                    black_box(&fixed_8x.rks),
                    black_box(&fixed_8x.twk),
                    black_box(&fixed_8x.pt),
                )
            });
        }
        c0.clear();
        c1.clear();
        for _ in 0..ROUNDS {
            for i in 0..HALF {
                e8_inputs[i] = fixed_8x.clone();
                classes[i] = 0;
            }
            for i in HALF..BATCH_SIZE {
                let mut k = [0u8; 32];
                rng.fill_bytes(&mut k);
                e8_inputs[i].rks = scalar::expand_key(&k);
                for j in 0..8 {
                    rng.fill_bytes(&mut e8_inputs[i].twk[j]);
                    rng.fill_bytes(&mut e8_inputs[i].pt[j]);
                }
                classes[i] = 1;
            }
            shuffle_paired(rng, &mut e8_inputs, &mut classes);
            for i in 0..BATCH_SIZE {
                let item = black_box(&e8_inputs[i]);
                let t0 = unsafe { rdtsc_begin() };
                let ct =
                    unsafe { simd_avx512::encrypt_8x_avx512(&item.rks, &item.twk, &item.pt) };
                let t1 = unsafe { rdtsc_end() };
                black_box(ct);
                times[i] = t1.wrapping_sub(t0);
            }
            for i in 0..BATCH_SIZE {
                if classes[i] == 0 {
                    c0.push(times[i]);
                } else {
                    c1.push(times[i]);
                }
            }
        }
        print_dudect_row("encrypt_8x (AVX-512)", &c0, &c1);
    }

    // 5. encrypt_8x (AVX512+GFNI)
    if resolve_backend(Backend::Avx512Gfni).is_avx512_gfni() {
        let mut fixed_tw8 = [fixed_twk; 8];
        let mut fixed_pt8 = [fixed_pt; 8];
        if !all_zero_class0 {
            for j in 0..8 {
                rng.fill_bytes(&mut fixed_tw8[j]);
                rng.fill_bytes(&mut fixed_pt8[j]);
            }
        }
        let fixed_8x = Enc8xCase {
            rks: fixed_rks,
            twk: fixed_tw8,
            pt: fixed_pt8,
        };
        let mut e8_inputs = vec![fixed_8x.clone(); BATCH_SIZE];
        for _ in 0..10_000 {
            black_box(unsafe {
                simd_avx512_gfni::encrypt_8x_avx512_gfni(
                    black_box(&fixed_8x.rks),
                    black_box(&fixed_8x.twk),
                    black_box(&fixed_8x.pt),
                )
            });
        }
        c0.clear();
        c1.clear();
        for _ in 0..ROUNDS {
            for i in 0..HALF {
                e8_inputs[i] = fixed_8x.clone();
                classes[i] = 0;
            }
            for i in HALF..BATCH_SIZE {
                let mut k = [0u8; 32];
                rng.fill_bytes(&mut k);
                e8_inputs[i].rks = scalar::expand_key(&k);
                for j in 0..8 {
                    rng.fill_bytes(&mut e8_inputs[i].twk[j]);
                    rng.fill_bytes(&mut e8_inputs[i].pt[j]);
                }
                classes[i] = 1;
            }
            shuffle_paired(rng, &mut e8_inputs, &mut classes);
            for i in 0..BATCH_SIZE {
                let item = black_box(&e8_inputs[i]);
                let t0 = unsafe { rdtsc_begin() };
                let ct = unsafe {
                    simd_avx512_gfni::encrypt_8x_avx512_gfni(&item.rks, &item.twk, &item.pt)
                };
                let t1 = unsafe { rdtsc_end() };
                black_box(ct);
                times[i] = t1.wrapping_sub(t0);
            }
            for i in 0..BATCH_SIZE {
                if classes[i] == 0 {
                    c0.push(times[i]);
                } else {
                    c1.push(times[i]);
                }
            }
        }
        print_dudect_row("encrypt_8x (GFNI)", &c0, &c1);

        // 6. encrypt_16x (AVX-512 + GFNI + VBMI2 interleaved)
        let mut fixed_tw16 = [fixed_twk; 16];
        let mut fixed_pt16 = [fixed_pt; 16];
        if !all_zero_class0 {
            for j in 0..16 {
                rng.fill_bytes(&mut fixed_tw16[j]);
                rng.fill_bytes(&mut fixed_pt16[j]);
            }
        }
        let fixed_16x = Enc16xCase {
            rks: fixed_rks,
            twk: fixed_tw16,
            pt: fixed_pt16,
        };
        let mut e16_inputs = vec![fixed_16x.clone(); BATCH_SIZE];
        for _ in 0..5_000 {
            black_box(unsafe {
                simd_avx512_gfni::encrypt_16x_avx512_gfni(
                    black_box(&fixed_16x.rks),
                    black_box(&fixed_16x.twk),
                    black_box(&fixed_16x.pt),
                )
            });
        }
        c0.clear();
        c1.clear();
        for _ in 0..ROUNDS {
            for i in 0..HALF {
                e16_inputs[i] = fixed_16x.clone();
                classes[i] = 0;
            }
            for i in HALF..BATCH_SIZE {
                let mut k = [0u8; 32];
                rng.fill_bytes(&mut k);
                e16_inputs[i].rks = scalar::expand_key(&k);
                for j in 0..16 {
                    rng.fill_bytes(&mut e16_inputs[i].twk[j]);
                    rng.fill_bytes(&mut e16_inputs[i].pt[j]);
                }
                classes[i] = 1;
            }
            shuffle_paired(rng, &mut e16_inputs, &mut classes);
            for i in 0..BATCH_SIZE {
                let item = black_box(&e16_inputs[i]);
                let t0 = unsafe { rdtsc_begin() };
                let ct = unsafe {
                    simd_avx512_gfni::encrypt_16x_avx512_gfni(&item.rks, &item.twk, &item.pt)
                };
                let t1 = unsafe { rdtsc_end() };
                black_box(ct);
                times[i] = t1.wrapping_sub(t0);
            }
            for i in 0..BATCH_SIZE {
                if classes[i] == 0 {
                    c0.push(times[i]);
                } else {
                    c1.push(times[i]);
                }
            }
        }
        print_dudect_row("encrypt_16x (GFNI 16x)", &c0, &c1);
    }
}

fn bench_throughput(tsc_ghz: f64) {
    let key = [0x11u8; 32];
    let tweak = [0x22u8; 32];
    let pt = [0x33u8; 32];
    let rks: RoundKeys = scalar::expand_key(&key);

    // 1. expand_key latency
    let iters_ks = 200_000usize;
    let t0 = Instant::now();
    let c0 = unsafe { rdtsc_begin() };
    for i in 0..iters_ks {
        let mut k = key;
        k[0] ^= i as u8;
        black_box(scalar::expand_key(black_box(&k)));
    }
    let c1 = unsafe { rdtsc_end() };
    let ns_ks = (t0.elapsed().as_secs_f64() * 1e9) / (iters_ks as f64);
    let cyc_ks = (c1.wrapping_sub(c0) as f64) / (iters_ks as f64);
    println!("  expand_key (Scalar)     : {ns_ks:7.1} ns/op ({cyc_ks:7.1} ref cycles)");

    // 2. Single-block encrypt_block_with_rks
    let iters_blk = 400_000usize;
    let t0 = Instant::now();
    let c0 = unsafe { rdtsc_begin() };
    let mut acc = pt;
    for _ in 0..iters_blk {
        acc = scalar::encrypt_block_with_rks(&rks, &tweak, black_box(&acc));
    }
    let c1 = unsafe { rdtsc_end() };
    black_box(acc);
    let sec_blk = t0.elapsed().as_secs_f64();
    let mb_blk = (iters_blk * 32) as f64 / (1024.0 * 1024.0) / sec_blk;
    let cpb_blk = (c1.wrapping_sub(c0) as f64) / ((iters_blk * 32) as f64);
    println!("  encrypt_block (Scalar)  : {mb_blk:7.2} MiB/s ({cpb_blk:6.2} ref cyc/B)");

    // 2b. SIMD constant-time batch decryption (8x / 16x AVX-512+GFNI)
    #[cfg(target_arch = "x86_64")]
    if resolve_backend(Backend::Avx512Gfni).is_avx512_gfni() {
        let iters_dec = 100_000usize;
        let tw8 = [tweak; 8];
        let mut ct8 = [pt; 8];
        let t0 = Instant::now();
        let c0 = unsafe { rdtsc_begin() };
        for _ in 0..iters_dec {
            ct8 = unsafe {
                simd_avx512_gfni::decrypt_8x_avx512_gfni(&rks, &tw8, black_box(&ct8))
            };
        }
        let c1 = unsafe { rdtsc_end() };
        black_box(ct8);
        let mb8 = (iters_dec * 8 * 32) as f64 / (1024.0 * 1024.0) / t0.elapsed().as_secs_f64();
        let cpb8 = (c1.wrapping_sub(c0) as f64) / ((iters_dec * 8 * 32) as f64);
        println!("  decrypt_8x (GFNI)       : {mb8:7.2} MiB/s ({cpb8:6.2} ref cyc/B)");

        let tw16 = [tweak; 16];
        let mut ct16 = [pt; 16];
        let t0 = Instant::now();
        let c0 = unsafe { rdtsc_begin() };
        for _ in 0..(iters_dec / 2) {
            ct16 = unsafe {
                simd_avx512_gfni::decrypt_16x_avx512_gfni(&rks, &tw16, black_box(&ct16))
            };
        }
        let c1 = unsafe { rdtsc_end() };
        black_box(ct16);
        let mb16 = ((iters_dec / 2) * 16 * 32) as f64 / (1024.0 * 1024.0) / t0.elapsed().as_secs_f64();
        let cpb16 = (c1.wrapping_sub(c0) as f64) / (((iters_dec / 2) * 16 * 32) as f64);
        println!("  decrypt_16x (GFNI 16x)  : {mb16:7.2} MiB/s ({cpb16:6.2} ref cyc/B)");
    }

    // 3. 64 KiB Parallel CTR throughput (Scalar vs AVX2 vs AVX-512)
    let mut buf = vec![0x5Au8; 64 * 1024];
    let iters_ctr = 2_000usize;
    let total_mib = (iters_ctr * buf.len()) as f64 / (1024.0 * 1024.0);
    let total_bytes = (iters_ctr * buf.len()) as f64;
    let tag_v = [0x77u8; 32];

    let mut scalar_ctr_mb = 0.0;
    for backend in [
        Backend::Scalar,
        Backend::Avx2,
        Backend::Avx512,
        Backend::Avx512Gfni,
    ] {
        let resolved = resolve_backend(backend);
        if (backend == Backend::Avx2 && !resolved.is_avx2())
            || (backend == Backend::Avx512 && !resolved.is_avx512())
            || (backend == Backend::Avx512Gfni && !resolved.is_avx512_gfni())
        {
            continue;
        }
        for _ in 0..50 {
            ctr_crypt_in_place(&rks, &tag_v, &mut buf, resolved);
        }
        let t0 = Instant::now();
        let c0 = unsafe { rdtsc_begin() };
        for _ in 0..iters_ctr {
            ctr_crypt_in_place(&rks, &tag_v, black_box(&mut buf), resolved);
        }
        let c1 = unsafe { rdtsc_end() };
        let sec = t0.elapsed().as_secs_f64();
        let mb_s = total_mib / sec;
        let cpb = (c1.wrapping_sub(c0) as f64) / total_bytes;
        if backend == Backend::Scalar {
            scalar_ctr_mb = mb_s;
        }
        let speedup = mb_s / scalar_ctr_mb;
        println!(
            "  CTR 64 KiB ({:<11}) : {mb_s:7.2} MiB/s ({cpb:6.2} ref cyc/B, {speedup:4.2}x)",
            resolved.name()
        );
    }

    // 4. Full Aether-SIV-256 (encrypt + decrypt) on 64 KiB message
    let ctx = AetherSiv256::new(&key);
    let nonce = [0x88u8; 32];
    let ad = b"benchmark-associated-data";
    let pt_msg = vec![0x42u8; 64 * 1024];
    let iters_siv = 1_000usize;
    let siv_mib = (iters_siv * pt_msg.len()) as f64 / (1024.0 * 1024.0);
    let siv_bytes = (iters_siv * pt_msg.len()) as f64;
    let mut scalar_siv_mb = 0.0;

    for backend in [
        Backend::Scalar,
        Backend::Avx2,
        Backend::Avx512,
        Backend::Avx512Gfni,
    ] {
        let resolved = resolve_backend(backend);
        if (backend == Backend::Avx2 && !resolved.is_avx2())
            || (backend == Backend::Avx512 && !resolved.is_avx512())
            || (backend == Backend::Avx512Gfni && !resolved.is_avx512_gfni())
        {
            continue;
        }
        for _ in 0..20 {
            let (ct, tag) = ctx.encrypt_with_backend(&nonce, ad, &pt_msg, backend).unwrap();
            let _ = ctx.decrypt_with_backend(&nonce, ad, &ct, &tag, backend).unwrap();
        }
        let t0 = Instant::now();
        let c0 = unsafe { rdtsc_begin() };
        let mut last_ct = Vec::new();
        let mut last_tag = [0u8; 32];
        for _ in 0..iters_siv {
            let (ct, tag) = ctx
                .encrypt_with_backend(&nonce, ad, black_box(&pt_msg), backend)
                .unwrap();
            last_ct = ct;
            last_tag = tag;
        }
        let c1 = unsafe { rdtsc_end() };
        let enc_sec = t0.elapsed().as_secs_f64();
        let enc_mb = siv_mib / enc_sec;
        let enc_cpb = (c1.wrapping_sub(c0) as f64) / siv_bytes;
        if backend == Backend::Scalar {
            scalar_siv_mb = enc_mb;
        }

        let t0d = Instant::now();
        let c0d = unsafe { rdtsc_begin() };
        for _ in 0..iters_siv {
            let dec = ctx
                .decrypt_with_backend(&nonce, ad, black_box(&last_ct), &last_tag, backend)
                .unwrap();
            black_box(dec);
        }
        let c1d = unsafe { rdtsc_end() };
        let dec_sec = t0d.elapsed().as_secs_f64();
        let dec_mb = siv_mib / dec_sec;
        let dec_cpb = (c1d.wrapping_sub(c0d) as f64) / siv_bytes;
        let speedup = enc_mb / scalar_siv_mb;

        println!(
            "  SIV-256 64 KiB ({:<11}): enc {enc_mb:7.2} MiB/s ({enc_cpb:5.2} cyc/B) | dec {dec_mb:7.2} MiB/s ({dec_cpb:5.2} cyc/B) | {speedup:4.2}x",
            resolved.name()
        );
    }

    // 5. Aether-Wide-256 4 KiB sector throughput (encrypt + decrypt)
    let wide = AetherWide256::new(&key);
    let sector_pt = vec![0x63u8; 4096];
    let iters_wide = 4_000usize;
    let wide_mib = (iters_wide * sector_pt.len()) as f64 / (1024.0 * 1024.0);
    let wide_bytes = (iters_wide * sector_pt.len()) as f64;
    let mut scalar_wide_mb = 0.0;

    for backend in [
        Backend::Scalar,
        Backend::Avx2,
        Backend::Avx512,
        Backend::Avx512Gfni,
    ] {
        let resolved = resolve_backend(backend);
        if (backend == Backend::Avx2 && !resolved.is_avx2())
            || (backend == Backend::Avx512 && !resolved.is_avx512())
            || (backend == Backend::Avx512Gfni && !resolved.is_avx512_gfni())
        {
            continue;
        }
        for _ in 0..20 {
            let ct = wide.encrypt_with_backend(&tweak, &sector_pt, backend).unwrap();
            let _ = wide.decrypt_with_backend(&tweak, &ct, backend).unwrap();
        }
        let t0 = Instant::now();
        let c0 = unsafe { rdtsc_begin() };
        let mut last_ct = Vec::new();
        for _ in 0..iters_wide {
            last_ct = wide
                .encrypt_with_backend(&tweak, black_box(&sector_pt), backend)
                .unwrap();
        }
        let c1 = unsafe { rdtsc_end() };
        let enc_mb = wide_mib / t0.elapsed().as_secs_f64();
        let enc_cpb = (c1.wrapping_sub(c0) as f64) / wide_bytes;
        if backend == Backend::Scalar {
            scalar_wide_mb = enc_mb;
        }

        let t0d = Instant::now();
        let c0d = unsafe { rdtsc_begin() };
        for _ in 0..iters_wide {
            let dec = wide
                .decrypt_with_backend(&tweak, black_box(&last_ct), backend)
                .unwrap();
            black_box(dec);
        }
        let c1d = unsafe { rdtsc_end() };
        let dec_mb = wide_mib / t0d.elapsed().as_secs_f64();
        let dec_cpb = (c1d.wrapping_sub(c0d) as f64) / wide_bytes;
        let speedup = enc_mb / scalar_wide_mb;

        println!(
            "  Wide-256 4 KiB ({:<11}): enc {enc_mb:7.2} MiB/s ({enc_cpb:5.2} cyc/B) | dec {dec_mb:7.2} MiB/s ({dec_cpb:5.2} cyc/B) | {speedup:4.2}x",
            resolved.name()
        );
    }

    println!("  (Calibrated invariant RDTSC reference clock: {tsc_ghz:.3} GHz)");
}

fn bench_multithreaded(tsc_ghz: f64) {
    let key = [0x11u8; 32];
    let rks = scalar::expand_key(&key);
    let tag_v = [0x77u8; 32];
    let ctx = AetherSiv256::new(&key);
    let wide = AetherWide256::new(&key);
    let nonce = [0x88u8; 32];
    let ad = b"benchmark-associated-data";

    set_max_threads(0);
    let auto_threads = active_threads();
    println!("  Active hardware thread pool: {auto_threads} threads");

    // A. CTR 4 MiB across all 4 SIMD backends (auto threads)
    let mut buf_4m = vec![0x5Au8; 4 * 1024 * 1024];
    let iters_4m = 64usize;
    let mib_4m = (iters_4m * buf_4m.len()) as f64 / (1024.0 * 1024.0);
    let bytes_4m = (iters_4m * buf_4m.len()) as f64;
    let mut scalar_mt_ctr = 0.0;
    for backend in [
        Backend::Scalar,
        Backend::Avx2,
        Backend::Avx512,
        Backend::Avx512Gfni,
    ] {
        let resolved = resolve_backend(backend);
        if (backend == Backend::Avx2 && !resolved.is_avx2())
            || (backend == Backend::Avx512 && !resolved.is_avx512())
            || (backend == Backend::Avx512Gfni && !resolved.is_avx512_gfni())
        {
            continue;
        }
        for _ in 0..4 {
            ctr_crypt_in_place(&rks, &tag_v, &mut buf_4m, resolved);
        }
        let t0 = Instant::now();
        let c0 = unsafe { rdtsc_begin() };
        for _ in 0..iters_4m {
            ctr_crypt_in_place(&rks, &tag_v, black_box(&mut buf_4m), resolved);
        }
        let c1 = unsafe { rdtsc_end() };
        let mb_s = mib_4m / t0.elapsed().as_secs_f64();
        let cpb = (c1.wrapping_sub(c0) as f64) / bytes_4m;
        if backend == Backend::Scalar {
            scalar_mt_ctr = mb_s;
        }
        let speedup = mb_s / scalar_mt_ctr;
        println!(
            "  CTR 4 MiB MT ({:<11})   : {mb_s:7.2} MiB/s ({cpb:5.2} wall cyc/B, {speedup:4.2}x)",
            resolved.name()
        );
    }

    // B. Thread scaling sweep on best Auto backend (1 vs 8 vs auto) for CTR 4 MiB & SIV-256 4 MiB
    let best = resolve_backend(Backend::Auto);
    let pt_4m = vec![0x42u8; 4 * 1024 * 1024];
    let iters_siv_4m = 32usize;
    let siv_4m_mib = (iters_siv_4m * pt_4m.len()) as f64 / (1024.0 * 1024.0);
    let mut base_ctr_1t = 0.0;
    let mut base_siv_1t = 0.0;
    for &tcap in &[1usize, 8usize, 0usize] {
        set_max_threads(tcap);
        let eff = active_threads();
        for _ in 0..2 {
            ctr_crypt_in_place(&rks, &tag_v, &mut buf_4m, best);
        }
        let t0 = Instant::now();
        for _ in 0..iters_4m {
            ctr_crypt_in_place(&rks, &tag_v, black_box(&mut buf_4m), best);
        }
        let ctr_mb = mib_4m / t0.elapsed().as_secs_f64();
        if tcap == 1 {
            base_ctr_1t = ctr_mb;
        }

        for _ in 0..2 {
            let (ct, tag) = ctx.encrypt(&nonce, ad, &pt_4m).unwrap();
            let _ = ctx.decrypt(&nonce, ad, &ct, &tag).unwrap();
        }
        let t0e = Instant::now();
        let mut last_ct = Vec::new();
        let mut last_tag = [0u8; 32];
        for _ in 0..iters_siv_4m {
            let (ct, tag) = ctx.encrypt(&nonce, ad, black_box(&pt_4m)).unwrap();
            last_ct = ct;
            last_tag = tag;
        }
        let siv_enc_mb = siv_4m_mib / t0e.elapsed().as_secs_f64();
        if tcap == 1 {
            base_siv_1t = siv_enc_mb;
        }
        let t0d = Instant::now();
        for _ in 0..iters_siv_4m {
            let dec = ctx.decrypt(&nonce, ad, black_box(&last_ct), &last_tag).unwrap();
            black_box(dec);
        }
        let siv_dec_mb = siv_4m_mib / t0d.elapsed().as_secs_f64();
        println!(
            "  Scaling {:>2}T ({:<11})  : CTR {ctr_mb:7.2} MiB/s ({:4.2}x) | SIV-256 enc {siv_enc_mb:7.2} / dec {siv_dec_mb:7.2} MiB/s ({:4.2}x)",
            eff,
            best.name(),
            ctr_mb / base_ctr_1t,
            siv_enc_mb / base_siv_1t,
        );
    }

    // C. Wide-256 batch sectors (256 x 4 KiB = 1 MiB) across all 4 backends (auto threads)
    set_max_threads(0);
    let n_sec = 256usize;
    let sec_sz = 4096usize;
    let mut tweaks = vec![[0u8; 32]; n_sec];
    for (i, tw) in tweaks.iter_mut().enumerate() {
        tw[0..8].copy_from_slice(&(i as u64).to_le_bytes());
    }
    let mut sectors = vec![0x63u8; n_sec * sec_sz];
    let iters_wbatch = 64usize;
    let wbatch_mib = (iters_wbatch * sectors.len()) as f64 / (1024.0 * 1024.0);
    let mut scalar_wb = 0.0;
    for backend in [
        Backend::Scalar,
        Backend::Avx2,
        Backend::Avx512,
        Backend::Avx512Gfni,
    ] {
        let resolved = resolve_backend(backend);
        if (backend == Backend::Avx2 && !resolved.is_avx2())
            || (backend == Backend::Avx512 && !resolved.is_avx512())
            || (backend == Backend::Avx512Gfni && !resolved.is_avx512_gfni())
        {
            continue;
        }
        for _ in 0..2 {
            wide.encrypt_sectors_with_backend(&tweaks, &mut sectors, sec_sz, backend).unwrap();
            wide.decrypt_sectors_with_backend(&tweaks, &mut sectors, sec_sz, backend).unwrap();
        }
        let t0e = Instant::now();
        for _ in 0..iters_wbatch {
            wide.encrypt_sectors_with_backend(&tweaks, black_box(&mut sectors), sec_sz, backend)
                .unwrap();
        }
        let enc_mb = wbatch_mib / t0e.elapsed().as_secs_f64();
        if backend == Backend::Scalar {
            scalar_wb = enc_mb;
        }
        let t0d = Instant::now();
        for _ in 0..iters_wbatch {
            wide.decrypt_sectors_with_backend(&tweaks, black_box(&mut sectors), sec_sz, backend)
                .unwrap();
        }
        let dec_mb = wbatch_mib / t0d.elapsed().as_secs_f64();
        println!(
            "  Wide-256 256x4KiB MT ({:<11}): enc {enc_mb:7.2} MiB/s | dec {dec_mb:7.2} MiB/s | {:4.2}x",
            resolved.name(),
            enc_mb / scalar_wb
        );
    }
    let _ = tsc_ghz;
}

fn main() {
    let active = resolve_backend(Backend::Auto);
    set_max_threads(0);
    let hw_threads = active_threads();
    println!("=== Aether-256 v1.0.0 Rust/SIMD Benchmarks & Canonical Pre-Allocated dudect Audit ===");
    println!(
        "Target arch: {} | Active Auto backend: {} | Auto CPU threads: {}",
        std::env::consts::ARCH,
        active.name(),
        hw_threads
    );
    let tsc_ghz = calibrate_tsc_ghz();
    println!();
    println!("[1] Single-Threaded Throughput & Latency Benchmarks (1T)");
    set_max_threads(1);
    bench_throughput(tsc_ghz);
    println!();
    println!("[1b] Multi-Threaded Throughput Benchmarks (Zero-Dependency Worker Pool)");
    bench_multithreaded(tsc_ghz);
    println!();
    println!("[2] Canonical Pre-Allocated Branchless dudect Timing Audit");
    set_max_threads(1);
    let mut rng = XorShift64(0xD0DE_C720_2605_0002);
    run_dudect_profile("Profile A: fixed-random vs random", false, &mut rng);
    run_dudect_profile("Profile B: all-zero vs random", true, &mut rng);
}
