//! Forensic cryptographic & expanded multi-mode dudect audit harness for Aether-256 v1.0.0.
//!
//! Executes:
//! 1. Full 256 x 256 Strict Avalanche Criterion (SAC) matrix for Plaintext, Key, and Tweak flips
//!    plus Bit Independence Criterion (BIC) pairwise correlation audit.
//! 2. Weak-key / weak-tweak / fixed-point / 2-cycle / complementarity structural probes.
//! 3. Optional 16 MiB worst-case (all-zero key) output stream dump (`--dump-streams <dir>`)
//!    for external NIST SP 800-22 + DIEHARDER statistical testing.
//! 4. Expanded multi-mode canonical dudect timing audit covering `ct_eq`, `decrypt_1x`,
//!    `AetherSiv256::decrypt` tag-reject oracle, `AetherWide256`, and extreme Hamming-weight classes.

use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use aether256::parallel::set_max_threads;
use aether256::scalar;
use aether256::siv::{ctr_crypt_in_place_with_backend, AetherSiv256, Backend};
use aether256::state::{ct_eq, RoundKeys};
use aether256::wide::AetherWide256;

#[cfg(target_arch = "x86_64")]
use aether256::simd_avx512_gfni;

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
            chunk.copy_from_slice(&v[..chunk.len()]);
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

fn report_dudect_row(name: &str, c0: &[u64], c1: &[u64], failures: &mut usize) {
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
        *failures += 1;
        "FAIL (|t| >= 4.5)"
    };
    println!(
        "  {name:<28} | m0={m0_all:7.1} m1={m1_all:7.1} d95={delta_95:+6.2} | t_all={t_all:+6.2} t_99={t_99:+6.2} t_95={t_95:+6.2} t_90={t_90:+6.2} | {verdict}"
    );
}

#[derive(Clone, Copy)]
enum FlipTarget {
    Plaintext,
    Key,
    Tweak,
}

fn run_sac_matrix(target: FlipTarget, label: &str, trials: usize) -> bool {
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);
    let next_bit = AtomicUsize::new(0);
    let mut all_counts = vec![[0u32; 256]; 256];

    let results: Vec<Vec<(usize, [u32; 256])>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let next_ref = &next_bit;
            handles.push(s.spawn(move || {
                let mut local = Vec::new();
                let seed_base = match target {
                    FlipTarget::Plaintext => 0x5AC0_0001_0000_0000u64,
                    FlipTarget::Key => 0x5AC0_0002_0000_0000u64,
                    FlipTarget::Tweak => 0x5AC0_0003_0000_0000u64,
                };
                loop {
                    let in_bit = next_ref.fetch_add(1, Ordering::Relaxed);
                    if in_bit >= 256 {
                        break;
                    }
                    // Deterministic per-(target, in_bit) PRNG seed (independent of thread scheduling).
                    let mut rng = XorShift64(
                        seed_base ^ ((in_bit as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    );
                    let mut counts = [0u32; 256];
                    let byte_idx = in_bit / 8;
                    let bit_mask = 1u8 << (in_bit % 8);
                    for _ in 0..trials {
                        let mut k = [0u8; 32];
                        let mut tw = [0u8; 32];
                        let mut pt = [0u8; 32];
                        rng.fill_bytes(&mut k);
                        rng.fill_bytes(&mut tw);
                        rng.fill_bytes(&mut pt);

                        let rks = scalar::expand_key(&k);
                        let ct0 = scalar::encrypt_block_with_rks(&rks, &tw, &pt);
                        let ct1 = match target {
                            FlipTarget::Plaintext => {
                                let mut pt2 = pt;
                                pt2[byte_idx] ^= bit_mask;
                                scalar::encrypt_block_with_rks(&rks, &tw, &pt2)
                            }
                            FlipTarget::Tweak => {
                                let mut tw2 = tw;
                                tw2[byte_idx] ^= bit_mask;
                                scalar::encrypt_block_with_rks(&rks, &tw2, &pt)
                            }
                            FlipTarget::Key => {
                                let mut k2 = k;
                                k2[byte_idx] ^= bit_mask;
                                let rks2 = scalar::expand_key(&k2);
                                scalar::encrypt_block_with_rks(&rks2, &tw, &pt)
                            }
                        };

                        for b in 0..32 {
                            let mut diff = ct0[b] ^ ct1[b];
                            let base = b * 8;
                            while diff != 0 {
                                let tz = diff.trailing_zeros() as usize;
                                counts[base + tz] += 1;
                                diff &= diff - 1;
                            }
                        }
                    }
                    local.push((in_bit, counts));
                }
                local
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for chunk in results {
        for (bit, row) in chunk {
            all_counts[bit] = row;
        }
    }

    let n = trials as f64;
    let std_dev = (n * 0.25).sqrt();
    let mut sum_p = 0.0f64;
    let mut min_p = 1.0f64;
    let mut max_p = 0.0f64;
    let mut max_z = 0.0f64;
    let mut max_cell = (0usize, 0usize);

    for (i, row) in all_counts.iter().enumerate() {
        for (j, &c) in row.iter().enumerate() {
            let p = (c as f64) / n;
            let z = ((c as f64) - 0.5 * n).abs() / std_dev;
            sum_p += p;
            if p < min_p {
                min_p = p;
            }
            if p > max_p {
                max_p = p;
            }
            if z > max_z {
                max_z = z;
                max_cell = (i, j);
            }
        }
    }
    let mean_p = sum_p / 65_536.0;
    // Bonferroni threshold across 65,536 cells: |z| < 5.5 corresponds to family-wise p > 0.0025
    let ok = max_z < 5.5 && (0.498..=0.502).contains(&mean_p);
    let status = if ok { "PASS" } else { "FAIL" };
    println!(
        "  SAC 256x256 ({label:<9}, N={trials}): mean={mean_p:.5}, range=[{min_p:.4}, {max_p:.4}], max|z|={max_z:.2} at ({},{}) | {status}",
        max_cell.0, max_cell.1
    );
    ok
}

fn run_bic_audit() -> bool {
    let trials = 8_192usize;
    let mut rng = XorShift64(0xB1C0_2560_CAFE_0001);
    // Sample 4,096 random distinct output bit pairs (j, k) under 1-bit PT flip
    let mut pairs = Vec::with_capacity(4096);
    while pairs.len() < 4096 {
        let j = (rng.next_u64() as usize) & 255;
        let k = (rng.next_u64() as usize) & 255;
        if j != k {
            pairs.push((j, k));
        }
    }

    let mut cnt_j = [0u32; 256];
    let mut cnt_jk = vec![0u32; pairs.len()];

    for t in 0..trials {
        let mut k = [0u8; 32];
        let mut tw = [0u8; 32];
        let mut pt = [0u8; 32];
        rng.fill_bytes(&mut k);
        rng.fill_bytes(&mut tw);
        rng.fill_bytes(&mut pt);
        let in_bit = t & 255;
        let mut pt2 = pt;
        pt2[in_bit / 8] ^= 1u8 << (in_bit % 8);
        let rks = scalar::expand_key(&k);
        let c0 = scalar::encrypt_block_with_rks(&rks, &tw, &pt);
        let c1 = scalar::encrypt_block_with_rks(&rks, &tw, &pt2);
        let mut diff = [0u8; 32];
        for b in 0..32 {
            diff[b] = c0[b] ^ c1[b];
        }
        for bit in 0..256 {
            if ((diff[bit / 8] >> (bit % 8)) & 1) != 0 {
                cnt_j[bit] += 1;
            }
        }
        for (idx, &(j, l)) in pairs.iter().enumerate() {
            let bj = (diff[j / 8] >> (j % 8)) & 1;
            let bl = (diff[l / 8] >> (l % 8)) & 1;
            if (bj & bl) != 0 {
                cnt_jk[idx] += 1;
            }
        }
    }

    let n = trials as f64;
    let mut max_r = 0.0f64;
    for (idx, &(j, l)) in pairs.iter().enumerate() {
        let pj = (cnt_j[j] as f64) / n;
        let pl = (cnt_j[l] as f64) / n;
        let pjl = (cnt_jk[idx] as f64) / n;
        let denom = (pj * (1.0 - pj) * pl * (1.0 - pl)).sqrt();
        let r = if denom > 0.0 {
            ((pjl - pj * pl) / denom).abs()
        } else {
            0.0
        };
        if r > max_r {
            max_r = r;
        }
    }
    let max_z = max_r * n.sqrt();
    let ok = max_z < 5.5;
    let status = if ok { "PASS" } else { "FAIL" };
    println!(
        "  BIC sampled 4,096 output pairs pooled across input bits (N={trials}): max|r|={max_r:.5}, max|z|={max_z:.2} (< 5.5) | {status}"
    );
    ok
}

fn run_weak_key_and_structural_probes() -> bool {
    let mut patterns: Vec<([u8; 32], [u8; 32])> = vec![
        ([0x00; 32], [0x00; 32]),
        ([0xFF; 32], [0xFF; 32]),
        ([0x55; 32], [0xAA; 32]),
        ([0xAA; 32], [0x55; 32]),
        ([0x00; 32], [0xFF; 32]),
        ([0xFF; 32], [0x00; 32]),
        (core::array::from_fn(|i| i as u8), core::array::from_fn(|i| i as u8)),
        (
            core::array::from_fn(|i| i as u8),
            core::array::from_fn(|i| !(i as u8)),
        ),
    ];
    for bit in 0..8usize {
        let mut k = [0u8; 32];
        k[bit * 4] = 1u8 << bit;
        patterns.push((k, [0u8; 32]));
        patterns.push(([0u8; 32], k));
    }

    let mut fixed_pts = 0usize;
    let mut two_cycles = 0usize;
    let mut comp_hits = 0usize;
    let mut total = 0usize;

    let mut rng = XorShift64(0xFEEB_1E00_0000_0001);
    for &(k, tw) in &patterns {
        let rks = scalar::expand_key(&k);
        let k_inv: [u8; 32] = core::array::from_fn(|i| !k[i]);
        let tw_inv: [u8; 32] = core::array::from_fn(|i| !tw[i]);
        let rks_inv = scalar::expand_key(&k_inv);

        for i in 0..5_000usize {
            let mut pt = [0u8; 32];
            if i == 0 {
                pt = [0u8; 32];
            } else if i == 1 {
                pt = [0xFF; 32];
            } else {
                rng.fill_bytes(&mut pt);
            }
            let c1 = scalar::encrypt_block_with_rks(&rks, &tw, &pt);
            if c1 == pt {
                fixed_pts += 1;
            }
            let c2 = scalar::encrypt_block_with_rks(&rks, &tw, &c1);
            if c2 == pt {
                two_cycles += 1;
            }
            let pt_inv: [u8; 32] = core::array::from_fn(|j| !pt[j]);
            let c_inv = scalar::encrypt_block_with_rks(&rks_inv, &tw_inv, &pt_inv);
            let c1_inv: [u8; 32] = core::array::from_fn(|j| !c1[j]);
            if c_inv == c1_inv {
                comp_hits += 1;
            }
            total += 1;
        }
    }

    let ok = fixed_pts == 0 && two_cycles == 0 && comp_hits == 0;
    let status = if ok { "PASS" } else { "FAIL" };
    println!(
        "  Weak-key/tweak structural probe ({total} blocks, {} pairs): fixed_pts={fixed_pts}, 2-cycles={two_cycles}, complementarity={comp_hits} | {status}",
        patterns.len()
    );
    ok
}

fn dump_nist_streams(dir: &Path) {
    fs::create_dir_all(dir).expect("failed to create stream dump dir");
    set_max_threads(0);

    let zero_key = [0u8; 32];
    let zero_tv = [0u8; 32];
    let rks = scalar::expand_key(&zero_key);

    // 1. 4 MiB CTR keystream under all-zero key & all-zero tag_v
    let mut ctr_buf = vec![0u8; 4 * 1024 * 1024];
    ctr_crypt_in_place_with_backend(&rks, &zero_tv, &mut ctr_buf, Backend::Auto);
    fs::write(dir.join("ctr_zero.bin"), &ctr_buf).unwrap();

    // 2. 4 MiB ECB sequential counter (PT = 0, 1, 2, ..., 131071) under all-zero key & tweak
    let mut ecb_buf = vec![0u8; 4 * 1024 * 1024];
    for i in 0..131_072usize {
        let mut pt = [0u8; 32];
        pt[0..8].copy_from_slice(&(i as u64).to_le_bytes());
        let ct = scalar::encrypt_block_with_rks(&rks, &zero_tv, &pt);
        ecb_buf[i * 32..(i + 1) * 32].copy_from_slice(&ct);
    }
    fs::write(dir.join("ecb_counter.bin"), &ecb_buf).unwrap();

    // 3. 4 MiB Aether-SIV-256 tags over 131,072 sequential 1-bit-incremented 8-byte messages
    let siv = AetherSiv256::new(&zero_key);
    let mut siv_tags = vec![0u8; 4 * 1024 * 1024];
    for i in 0..131_072usize {
        let msg = (i as u64).to_le_bytes();
        let (_, tag) = siv.encrypt(&[], &[], &msg).unwrap();
        siv_tags[i * 32..(i + 1) * 32].copy_from_slice(&tag);
    }
    fs::write(dir.join("siv_tags.bin"), &siv_tags).unwrap();

    // 4. 4 MiB Aether-Wide-256 sectors (1,024 x 4 KiB sectors with sequential tweaks, all-zero PT)
    let wide = AetherWide256::new(&zero_key);
    let mut tweaks = vec![[0u8; 32]; 1024];
    for (i, t) in tweaks.iter_mut().enumerate() {
        t[0..8].copy_from_slice(&(i as u64).to_le_bytes());
    }
    let mut sectors = vec![0u8; 1024 * 4096];
    wide.encrypt_sectors(&tweaks, &mut sectors, 4096).unwrap();
    fs::write(dir.join("wide_sectors.bin"), &sectors).unwrap();

    println!(
        "  Dumped 16 MiB (4 x 4 MiB) worst-case all-zero-key streams to {}",
        dir.display()
    );
}

#[derive(Clone)]
struct Dec1xCase {
    rks: RoundKeys,
    twk: [u8; 32],
    ct: [u8; 32],
}

fn run_expanded_dudect() -> bool {
    set_max_threads(1);
    let mut rng = XorShift64(0xD0DE_C7F0_2E05_1C01);
    let mut failures = 0usize;

    // 1. ct_eq: equal vs diff at byte 0, and diff at byte 0 vs diff at byte 31
    {
        let n_per = 100_096usize;
        let batch = 512usize;
        for &(label, mode) in &[
            ("ct_eq (equal vs diff[0])", 0u8),
            ("ct_eq (diff[0] vs diff[31])", 1u8),
        ] {
            let mut c0 = Vec::with_capacity(n_per);
            let mut c1 = Vec::with_capacity(n_per);
            let mut base = [0u8; 32];
            rng.fill_bytes(&mut base);
            let mut cases = Vec::with_capacity(batch);
            let mut classes = Vec::with_capacity(batch);
            for _ in 0..(n_per * 2 / batch) {
                cases.clear();
                classes.clear();
                for i in 0..batch {
                    let cls = (i & 1) as u8;
                    let mut a = [0u8; 32];
                    rng.fill_bytes(&mut a);
                    let mut b = a;
                    if mode == 0 {
                        if cls == 1 {
                            b[0] ^= 0x01;
                        }
                    } else if cls == 0 {
                        b[0] ^= 0x01;
                    } else {
                        b[31] ^= 0x80;
                    }
                    cases.push((a, b));
                    classes.push(cls);
                }
                shuffle_paired(&mut rng, &mut cases, &mut classes);
                for i in 0..batch {
                    let (ref a, ref b) = cases[i];
                    let t0 = unsafe { rdtsc_begin() };
                    black_box(ct_eq(black_box(a), black_box(b)));
                    let t1 = unsafe { rdtsc_end() };
                    let dt = t1.wrapping_sub(t0);
                    if classes[i] == 0 {
                        c0.push(dt);
                    } else {
                        c1.push(dt);
                    }
                }
            }
            report_dudect_row(label, &c0, &c1, &mut failures);
        }
    }

    // 2. decrypt_block_with_rks (Scalar): fixed-random vs random, all-zero vs random, 0x00 vs 0xFF
    {
        let n_per = 100_096usize;
        let batch = 512usize;
        let mut fix_k = [0u8; 32];
        let mut fix_tw = [0u8; 32];
        let mut fix_ct = [0u8; 32];
        rng.fill_bytes(&mut fix_k);
        rng.fill_bytes(&mut fix_tw);
        rng.fill_bytes(&mut fix_ct);
        let fix_rks = scalar::expand_key(&fix_k);
        let zero_rks = scalar::expand_key(&[0u8; 32]);
        let ones_rks = scalar::expand_key(&[0xFFu8; 32]);

        for &(label, mode) in &[
            ("decrypt_1x (fix vs rand)", 0u8),
            ("decrypt_1x (zero vs rand)", 1u8),
            ("decrypt_1x (0x00 vs 0xFF)", 2u8),
        ] {
            let mut c0 = Vec::with_capacity(n_per);
            let mut c1 = Vec::with_capacity(n_per);
            let mut cases = Vec::with_capacity(batch);
            let mut classes = Vec::with_capacity(batch);
            for _ in 0..(n_per * 2 / batch) {
                cases.clear();
                classes.clear();
                for i in 0..batch {
                    let cls = (i & 1) as u8;
                    let case = if cls == 0 {
                        match mode {
                            0 => Dec1xCase {
                                rks: fix_rks,
                                twk: fix_tw,
                                ct: fix_ct,
                            },
                            _ => Dec1xCase {
                                rks: zero_rks,
                                twk: [0u8; 32],
                                ct: [0u8; 32],
                            },
                        }
                    } else if mode == 2 {
                        Dec1xCase {
                            rks: ones_rks,
                            twk: [0xFF; 32],
                            ct: [0xFF; 32],
                        }
                    } else {
                        let mut k = [0u8; 32];
                        let mut tw = [0u8; 32];
                        let mut ct = [0u8; 32];
                        rng.fill_bytes(&mut k);
                        rng.fill_bytes(&mut tw);
                        rng.fill_bytes(&mut ct);
                        Dec1xCase {
                            rks: scalar::expand_key(&k),
                            twk: tw,
                            ct,
                        }
                    };
                    cases.push(case);
                    classes.push(cls);
                }
                shuffle_paired(&mut rng, &mut cases, &mut classes);
                for i in 0..batch {
                    let c = &cases[i];
                    let t0 = unsafe { rdtsc_begin() };
                    black_box(scalar::decrypt_block_with_rks(
                        black_box(&c.rks),
                        black_box(&c.twk),
                        black_box(&c.ct),
                    ));
                    let t1 = unsafe { rdtsc_end() };
                    let dt = t1.wrapping_sub(t0);
                    if classes[i] == 0 {
                        c0.push(dt);
                    } else {
                        c1.push(dt);
                    }
                }
            }
            report_dudect_row(label, &c0, &c1, &mut failures);
        }
    }

    // 3. AetherSiv256::decrypt reject timing (tag diff at byte 0 vs byte 31 on 256 B payload)
    {
        let n_per = 16_384usize;
        let batch = 256usize;
        let key = [0x42u8; 32];
        let siv = AetherSiv256::new(&key);
        let nonce = [0x11u8; 16];
        let ad = b"siv-dudect-ad";
        let pt = vec![0x55u8; 256];
        let (ct, valid_tag) = siv.encrypt(&nonce, ad, &pt).unwrap();
        let mut tag_b0 = valid_tag;
        tag_b0[0] ^= 0x01;
        let mut tag_b31 = valid_tag;
        tag_b31[31] ^= 0x80;

        let mut c0 = Vec::with_capacity(n_per);
        let mut c1 = Vec::with_capacity(n_per);
        let mut cases = Vec::with_capacity(batch);
        let mut classes = Vec::with_capacity(batch);
        for _ in 0..(n_per * 2 / batch) {
            cases.clear();
            classes.clear();
            for i in 0..batch {
                let cls = (i & 1) as u8;
                cases.push(if cls == 0 { tag_b0 } else { tag_b31 });
                classes.push(cls);
            }
            shuffle_paired(&mut rng, &mut cases, &mut classes);
            for i in 0..batch {
                let t0 = unsafe { rdtsc_begin() };
                let res = siv.decrypt(
                    black_box(&nonce),
                    black_box(ad),
                    black_box(&ct),
                    black_box(&cases[i]),
                );
                let t1 = unsafe { rdtsc_end() };
                let _ = black_box(res);
                let dt = t1.wrapping_sub(t0);
                if classes[i] == 0 {
                    c0.push(dt);
                } else {
                    c1.push(dt);
                }
            }
        }
        report_dudect_row("SIV decrypt reject b0 vs b31", &c0, &c1, &mut failures);
    }

    // 4. AetherWide256::encrypt & decrypt timing (all-zero vs random 512 B sector)
    {
        let n_per = 8_192usize;
        let batch = 128usize;
        let key = [0x24u8; 32];
        let wide = AetherWide256::new(&key);
        let zero_tw = [0u8; 32];
        let zero_sec = [0u8; 512];

        for &(label, is_dec) in &[
            ("Wide-256 enc 512B 0 vs rand", false),
            ("Wide-256 dec 512B 0 vs rand", true),
        ] {
            let mut c0 = Vec::with_capacity(n_per);
            let mut c1 = Vec::with_capacity(n_per);
            let mut cases = Vec::with_capacity(batch);
            let mut classes = Vec::with_capacity(batch);
            for _ in 0..(n_per * 2 / batch) {
                cases.clear();
                classes.clear();
                for i in 0..batch {
                    let cls = (i & 1) as u8;
                    if cls == 0 {
                        cases.push((zero_tw, zero_sec));
                    } else {
                        let mut tw = [0u8; 32];
                        let mut sec = [0u8; 512];
                        rng.fill_bytes(&mut tw);
                        rng.fill_bytes(&mut sec);
                        cases.push((tw, sec));
                    }
                    classes.push(cls);
                }
                shuffle_paired(&mut rng, &mut cases, &mut classes);
                for i in 0..batch {
                    let (tw, mut buf) = cases[i];
                    let t0 = unsafe { rdtsc_begin() };
                    let res = if is_dec {
                        wide.decrypt_in_place(black_box(&tw), black_box(&mut buf))
                    } else {
                        wide.encrypt_in_place(black_box(&tw), black_box(&mut buf))
                    };
                    let t1 = unsafe { rdtsc_end() };
                    let _ = black_box(res);
                    let dt = t1.wrapping_sub(t0);
                    if classes[i] == 0 {
                        c0.push(dt);
                    } else {
                        c1.push(dt);
                    }
                }
            }
            report_dudect_row(label, &c0, &c1, &mut failures);
        }
    }

    // 5. AVX-512+GFNI+VBMI2 extreme Hamming-weight class (0x00 vs 0xFF): 8x and 16x
    #[cfg(target_arch = "x86_64")]
    if aether256::siv::resolve_backend(Backend::Avx512Gfni).is_avx512_gfni() {
        let n_per = 100_096usize;
        let batch = 512usize;
        let zero_rks = scalar::expand_key(&[0u8; 32]);
        let ones_rks = scalar::expand_key(&[0xFFu8; 32]);
        let mut c0 = Vec::with_capacity(n_per);
        let mut c1 = Vec::with_capacity(n_per);
        let mut classes = Vec::with_capacity(batch);
        let mut cases = Vec::with_capacity(batch);
        for _ in 0..(n_per * 2 / batch) {
            classes.clear();
            cases.clear();
            for i in 0..batch {
                let cls = (i & 1) as u8;
                if cls == 0 {
                    cases.push((zero_rks, [[0u8; 32]; 8], [[0u8; 32]; 8]));
                } else {
                    cases.push((ones_rks, [[0xFFu8; 32]; 8], [[0xFFu8; 32]; 8]));
                }
                classes.push(cls);
            }
            shuffle_paired(&mut rng, &mut cases, &mut classes);
            for i in 0..batch {
                let (ref rks, ref tw, ref pt) = cases[i];
                let t0 = unsafe { rdtsc_begin() };
                let out = unsafe {
                    simd_avx512_gfni::encrypt_8x_avx512_gfni(
                        black_box(rks),
                        black_box(tw),
                        black_box(pt),
                    )
                };
                let t1 = unsafe { rdtsc_end() };
                black_box(out);
                let dt = t1.wrapping_sub(t0);
                if classes[i] == 0 {
                    c0.push(dt);
                } else {
                    c1.push(dt);
                }
            }
        }
        report_dudect_row("encrypt_8x GFNI (0x00 vs 0xFF)", &c0, &c1, &mut failures);

        // 6. AVX-512+GFNI+VBMI2 16-way interleaved extreme Hamming-weight class (0x00 vs 0xFF)
        c0.clear();
        c1.clear();
        let mut cases16 = Vec::with_capacity(batch);
        for _ in 0..(n_per * 2 / batch) {
            classes.clear();
            cases16.clear();
            for i in 0..batch {
                let cls = (i & 1) as u8;
                if cls == 0 {
                    cases16.push((zero_rks, [[0u8; 32]; 16], [[0u8; 32]; 16]));
                } else {
                    cases16.push((ones_rks, [[0xFFu8; 32]; 16], [[0xFFu8; 32]; 16]));
                }
                classes.push(cls);
            }
            shuffle_paired(&mut rng, &mut cases16, &mut classes);
            for i in 0..batch {
                let (ref rks, ref tw, ref pt) = cases16[i];
                let t0 = unsafe { rdtsc_begin() };
                let out = unsafe {
                    simd_avx512_gfni::encrypt_16x_avx512_gfni(
                        black_box(rks),
                        black_box(tw),
                        black_box(pt),
                    )
                };
                let t1 = unsafe { rdtsc_end() };
                black_box(out);
                let dt = t1.wrapping_sub(t0);
                if classes[i] == 0 {
                    c0.push(dt);
                } else {
                    c1.push(dt);
                }
            }
        }
        report_dudect_row("encrypt_16x GFNI (0x00 vs 0xFF)", &c0, &c1, &mut failures);

        // 7. AVX-512+GFNI+VBMI2 8x and 16x constant-time SIMD decryption (0x00 vs 0xFF)
        c0.clear();
        c1.clear();
        for _ in 0..(n_per * 2 / batch) {
            classes.clear();
            cases.clear();
            for i in 0..batch {
                let cls = (i & 1) as u8;
                if cls == 0 {
                    cases.push((zero_rks, [[0u8; 32]; 8], [[0u8; 32]; 8]));
                } else {
                    cases.push((ones_rks, [[0xFFu8; 32]; 8], [[0xFFu8; 32]; 8]));
                }
                classes.push(cls);
            }
            shuffle_paired(&mut rng, &mut cases, &mut classes);
            for i in 0..batch {
                let (ref rks, ref tw, ref ct) = cases[i];
                let t0 = unsafe { rdtsc_begin() };
                let out = unsafe {
                    simd_avx512_gfni::decrypt_8x_avx512_gfni(
                        black_box(rks),
                        black_box(tw),
                        black_box(ct),
                    )
                };
                let t1 = unsafe { rdtsc_end() };
                black_box(out);
                let dt = t1.wrapping_sub(t0);
                if classes[i] == 0 {
                    c0.push(dt);
                } else {
                    c1.push(dt);
                }
            }
        }
        report_dudect_row("decrypt_8x GFNI (0x00 vs 0xFF)", &c0, &c1, &mut failures);

        c0.clear();
        c1.clear();
        for _ in 0..(n_per * 2 / batch) {
            classes.clear();
            cases16.clear();
            for i in 0..batch {
                let cls = (i & 1) as u8;
                if cls == 0 {
                    cases16.push((zero_rks, [[0u8; 32]; 16], [[0u8; 32]; 16]));
                } else {
                    cases16.push((ones_rks, [[0xFFu8; 32]; 16], [[0xFFu8; 32]; 16]));
                }
                classes.push(cls);
            }
            shuffle_paired(&mut rng, &mut cases16, &mut classes);
            for i in 0..batch {
                let (ref rks, ref tw, ref ct) = cases16[i];
                let t0 = unsafe { rdtsc_begin() };
                let out = unsafe {
                    simd_avx512_gfni::decrypt_16x_avx512_gfni(
                        black_box(rks),
                        black_box(tw),
                        black_box(ct),
                    )
                };
                let t1 = unsafe { rdtsc_end() };
                black_box(out);
                let dt = t1.wrapping_sub(t0);
                if classes[i] == 0 {
                    c0.push(dt);
                } else {
                    c1.push(dt);
                }
            }
        }
        report_dudect_row("decrypt_16x GFNI (0x00 vs 0xFF)", &c0, &c1, &mut failures);
    }

    failures == 0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut dump_dir: Option<String> = None;
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "--dump-streams" && i + 1 < args.len() {
            dump_dir = Some(args[i + 1].clone());
            i += 2;
        } else {
            i += 1;
        }
    }

    println!("=== Aether-256 v1.0.0 Forensic Cryptographic & Multi-Mode dudect Audit ===");
    let mut all_ok = true;

    println!();
    println!("[Pillar 1a] Full 256 x 256 SAC Matrix & Sampled BIC Pairwise Independence");
    all_ok &= run_sac_matrix(FlipTarget::Plaintext, "Plaintext", 4096);
    all_ok &= run_sac_matrix(FlipTarget::Key, "Key", 4096);
    all_ok &= run_sac_matrix(FlipTarget::Tweak, "Tweak", 4096);
    all_ok &= run_bic_audit();

    println!();
    println!("[Pillar 1b] Sampled Weak-Key / Weak-Tweak / Fixed-Point / 2-Cycle / Complementarity");
    all_ok &= run_weak_key_and_structural_probes();

    if let Some(dir) = dump_dir {
        println!();
        println!(
            "[Pillar 1c] Generating 16 MiB (4 x 4 MiB) Streams for NIST SP 800-22-Based Statistical Subset"
        );
        dump_nist_streams(Path::new(&dir));
    }

    println!();
    println!("[Pillar 3] Expanded Multi-Mode Canonical dudect Timing Audit");
    all_ok &= run_expanded_dudect();

    println!();
    if all_ok {
        println!("FORENSIC_AUDIT_RUST: ALL CHECKS PASSED.");
    } else {
        println!("FORENSIC_AUDIT_RUST: ONE OR MORE CHECKS FAILED.");
        std::process::exit(1);
    }
}
