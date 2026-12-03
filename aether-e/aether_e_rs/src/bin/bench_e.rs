//! Zen 4 throughput & latency benchmark for Aether-E v0.2 (Scalar, 4x AVX2, 8x AVX-512).
//! Precomputes BaseKeySchedule once per key, then executes FULL on-the-fly depth-1 K*T entanglement per block!

use std::hint::black_box;
use std::time::Instant;

use aether_e::{encrypt_block_with_base_keys, expand_base_key, expand_round_keys};

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn rdtsc_now() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn rdtsc_now() -> u64 {
    0
}

fn calibrate_tsc_ghz() -> f64 {
    let t0 = Instant::now();
    let c0 = rdtsc_now();
    while t0.elapsed().as_millis() < 100 {}
    let c1 = rdtsc_now();
    let dt = t0.elapsed().as_secs_f64();
    ((c1.wrapping_sub(c0)) as f64) / (dt * 1e9)
}

fn make_ctr_tweak(base: &[u8; 32], ctr: u64) -> [u8; 32] {
    let mut t = *base;
    let le = ctr.to_le_bytes();
    for i in 0..8 {
        t[i] ^= le[i];
    }
    t
}

fn main() {
    let ghz = calibrate_tsc_ghz();
    println!("=== Aether-E v0.2 Rust/SIMD Throughput Benchmark (precomputed BK + full per-block light K*T) ===");
    println!("Target arch: {} | Calibrated invariant RDTSC: {:.3} GHz", std::env::consts::ARCH, ghz);

    let key = [0x42u8; 32];
    let tweak = [0x17u8; 32];
    let pt = [0x99u8; 32];

    // 1. One-time per-key expand_base_key (Scalar)
    let n_bk = 50_000usize;
    let t0 = Instant::now();
    let mut bk_acc = 0u64;
    for i in 0..n_bk {
        let mut k = key;
        k[0] = (i & 0xFF) as u8;
        let bks = expand_base_key(black_box(&k));
        bk_acc ^= bks.bk[24][0];
    }
    let dt_bk = t0.elapsed().as_secs_f64();
    black_box(bk_acc);
    let ns_bk = (dt_bk * 1e9) / (n_bk as f64);
    println!("  expand_base_key (1x/key)    : {:7.1} ns/op ({:7.1} ref cycles)", ns_bk, ns_bk * ghz);

    let bks = expand_base_key(&key);

    // 2. Per-block expand_round_keys (Scalar, precomputed BK + light K*T)
    let n_rk = 50_000usize;
    let t0 = Instant::now();
    let mut rk_acc = 0u64;
    for i in 0..n_rk {
        let tw = make_ctr_tweak(&tweak, i as u64);
        let rks = expand_round_keys(&bks, black_box(&tw));
        rk_acc ^= rks[24][0];
    }
    let dt_rk = t0.elapsed().as_secs_f64();
    black_box(rk_acc);
    let ns_rk = (dt_rk * 1e9) / (n_rk as f64);
    println!("  expand_round_keys (light KT): {:7.1} ns/op ({:7.1} ref cycles)", ns_rk, ns_rk * ghz);

    // 3. Scalar encrypt_block_with_base_keys (full on-the-fly light KT + data)
    let n_blk = 50_000usize;
    let t0 = Instant::now();
    let mut blk_acc = 0u8;
    for i in 0..n_blk {
        let tw = make_ctr_tweak(&tweak, i as u64);
        let ct = encrypt_block_with_base_keys(&bks, black_box(&tw), black_box(&pt));
        blk_acc ^= ct[0];
    }
    let dt_blk = t0.elapsed().as_secs_f64();
    black_box(blk_acc);
    let mib_blk = ((n_blk * 32) as f64) / (1024.0 * 1024.0 * dt_blk);
    let cpb_blk = (dt_blk * ghz * 1e9) / ((n_blk * 32) as f64);
    println!("  encrypt_block (Scalar)      : {:7.2} MiB/s ({:6.2} ref cyc/B)", mib_blk, cpb_blk);

    // 4. CTR 64 KiB (2048 blocks) across Scalar, 4x AVX2, 8x AVX-512
    const BLOCKS: usize = 2048; // 64 KiB
    const ITERS_SCALAR: usize = 20;
    const ITERS_SIMD: usize = 60;
    let mut buf = vec![[0xA5u8; 32]; BLOCKS];

    // Scalar CTR 64 KiB
    let t0 = Instant::now();
    for it in 0..ITERS_SCALAR {
        let base_ctr = (it * BLOCKS) as u64;
        for i in 0..BLOCKS {
            let tw = make_ctr_tweak(&tweak, base_ctr + i as u64);
            let ks = encrypt_block_with_base_keys(&bks, &tw, &pt);
            for j in 0..32 {
                buf[i][j] ^= ks[j];
            }
        }
    }
    let dt_s = t0.elapsed().as_secs_f64();
    black_box(&buf);
    let mib_s = ((ITERS_SCALAR * BLOCKS * 32) as f64) / (1024.0 * 1024.0 * dt_s);
    let cpb_s = (dt_s * ghz * 1e9) / ((ITERS_SCALAR * BLOCKS * 32) as f64);
    println!("  CTR 64 KiB (scalar)         : {:7.2} MiB/s ({:6.2} ref cyc/B, 1.00x)", mib_s, cpb_s);

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            let t0 = Instant::now();
            for it in 0..ITERS_SIMD {
                let base_ctr = (it * BLOCKS) as u64;
                for i in (0..BLOCKS).step_by(4) {
                    let tws = [
                        make_ctr_tweak(&tweak, base_ctr + i as u64),
                        make_ctr_tweak(&tweak, base_ctr + i as u64 + 1),
                        make_ctr_tweak(&tweak, base_ctr + i as u64 + 2),
                        make_ctr_tweak(&tweak, base_ctr + i as u64 + 3),
                    ];
                    let pts = [pt; 4];
                    let ks = unsafe { aether_e::avx2::encrypt_4x_avx2(&bks, &tws, &pts) };
                    for lane in 0..4 {
                        for j in 0..32 {
                            buf[i + lane][j] ^= ks[lane][j];
                        }
                    }
                }
            }
            let dt_2 = t0.elapsed().as_secs_f64();
            black_box(&buf);
            let mib_2 = ((ITERS_SIMD * BLOCKS * 32) as f64) / (1024.0 * 1024.0 * dt_2);
            let cpb_2 = (dt_2 * ghz * 1e9) / ((ITERS_SIMD * BLOCKS * 32) as f64);
            println!(
                "  CTR 64 KiB (avx2  )         : {:7.2} MiB/s ({:6.2} ref cyc/B, {:.2}x)",
                mib_2,
                cpb_2,
                mib_2 / mib_s
            );
        }

        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
        {
            let t0 = Instant::now();
            for it in 0..ITERS_SIMD {
                let base_ctr = (it * BLOCKS) as u64;
                for i in (0..BLOCKS).step_by(8) {
                    let tws = [
                        make_ctr_tweak(&tweak, base_ctr + i as u64),
                        make_ctr_tweak(&tweak, base_ctr + i as u64 + 1),
                        make_ctr_tweak(&tweak, base_ctr + i as u64 + 2),
                        make_ctr_tweak(&tweak, base_ctr + i as u64 + 3),
                        make_ctr_tweak(&tweak, base_ctr + i as u64 + 4),
                        make_ctr_tweak(&tweak, base_ctr + i as u64 + 5),
                        make_ctr_tweak(&tweak, base_ctr + i as u64 + 6),
                        make_ctr_tweak(&tweak, base_ctr + i as u64 + 7),
                    ];
                    let pts = [pt; 8];
                    let ks = unsafe { aether_e::avx512::encrypt_8x_avx512(&bks, &tws, &pts) };
                    for lane in 0..8 {
                        for j in 0..32 {
                            buf[i + lane][j] ^= ks[lane][j];
                        }
                    }
                }
            }
            let dt_5 = t0.elapsed().as_secs_f64();
            black_box(&buf);
            let mib_5 = ((ITERS_SIMD * BLOCKS * 32) as f64) / (1024.0 * 1024.0 * dt_5);
            let cpb_5 = (dt_5 * ghz * 1e9) / ((ITERS_SIMD * BLOCKS * 32) as f64);
            println!(
                "  CTR 64 KiB (avx512)         : {:7.2} MiB/s ({:6.2} ref cyc/B, {:.2}x)",
                mib_5,
                cpb_5,
                mib_5 / mib_s
            );
        }
    }
}
