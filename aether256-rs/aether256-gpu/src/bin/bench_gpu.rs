//! Vendor-neutral GPU vs multi-threaded CPU benchmark for Aether-256 v0.9.0.

use std::hint::black_box;
use std::time::Instant;

use aether256::parallel::{active_threads, set_max_threads};
use aether256::scalar;
use aether256::siv::{ctr_crypt_in_place_with_backend, resolve_backend, AetherSiv256, Backend};
use aether256_gpu::AetherGpuContext;

fn main() {
    set_max_threads(0);
    let cpu_backend = resolve_backend(Backend::Auto);
    let cpu_threads = active_threads();

    println!("=== Aether-256 v0.9.4 CPU (16T SIMD) vs Vendor-Neutral GPU (wgpu/WGSL) Benchmark ===");
    println!(
        "CPU: {} ({} threads)",
        cpu_backend.name(),
        cpu_threads
    );

    let gpu = match AetherGpuContext::try_new() {
        Ok(g) => g,
        Err(e) => {
            println!("GPU: unavailable ({e}) - hybrid engine falls back to CPU cleanly.");
            return;
        }
    };
    let info = gpu.adapter_info();
    println!(
        "GPU: {} | Backend: {} | Type: {} | Vendor: 0x{:04x}",
        info.name, info.backend, info.device_type, info.vendor
    );
    println!();

    let key = [0x11u8; 32];
    let rks = scalar::expand_key(&key);
    let tag_v = [0x77u8; 32];
    let nonce = [0x88u8; 32];
    let ad = b"gpu-benchmark-ad";
    let siv_cpu = AetherSiv256::new(&key);

    println!("[1] CTR Throughput (CPU MT vs GPU End-to-End PCIe vs GPU VRAM-Only)");
    for &(size_mib, iters) in &[(4usize, 16usize), (16usize, 8usize), (64usize, 4usize)] {
        let len = size_mib * 1024 * 1024;
        let total_mib = (size_mib * iters) as f64;
        let mut buf_cpu = vec![0x5Au8; len];
        let mut buf_gpu = vec![0x5Au8; len];

        // Warmup
        ctr_crypt_in_place_with_backend(&rks, &tag_v, &mut buf_cpu, Backend::Auto);
        gpu.ctr_crypt_in_place(&key, &tag_v, &mut buf_gpu).unwrap();

        let t0 = Instant::now();
        for _ in 0..iters {
            ctr_crypt_in_place_with_backend(&rks, &tag_v, black_box(&mut buf_cpu), Backend::Auto);
        }
        let cpu_mb = total_mib / t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        for _ in 0..iters {
            gpu.ctr_crypt_in_place(&key, &tag_v, black_box(&mut buf_gpu))
                .unwrap();
        }
        let gpu_e2e_mb = total_mib / t1.elapsed().as_secs_f64();

        let vram_iters = (iters * 4).max(16);
        let vram_sec = gpu.bench_vram_ctr_only(&key, &tag_v, len, vram_iters).unwrap();
        let gpu_vram_mb = ((size_mib * vram_iters) as f64) / vram_sec;

        println!(
            "  CTR {:>2} MiB | CPU {:>2}T: {:8.2} MiB/s | GPU E2E (PCIe): {:8.2} MiB/s ({:4.2}x) | GPU VRAM-only: {:9.2} MiB/s ({:5.2}x)",
            size_mib,
            cpu_threads,
            cpu_mb,
            gpu_e2e_mb,
            gpu_e2e_mb / cpu_mb,
            gpu_vram_mb,
            gpu_vram_mb / cpu_mb,
        );
    }

    println!();
    println!("[2] Full Aether-SIV-256 Authenticated Encryption (CPU MT vs GPU End-to-End PCIe)");
    for &(size_mib, iters) in &[(4usize, 10usize), (16usize, 6usize), (64usize, 3usize)] {
        let len = size_mib * 1024 * 1024;
        let total_mib = (size_mib * iters) as f64;
        let pt = vec![0x42u8; len];

        // Warmup
        let (ct_w, tag_w) = siv_cpu.encrypt(&nonce, ad, &pt).unwrap();
        let _ = siv_cpu.decrypt(&nonce, ad, &ct_w, &tag_w).unwrap();
        let (ct_g, tag_g) = gpu.siv_encrypt(&key, &nonce, ad, &pt).unwrap();
        assert_eq!(tag_g, tag_w);
        let _ = gpu.siv_decrypt(&key, &nonce, ad, &ct_g, &tag_g).unwrap();

        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(siv_cpu.encrypt(&nonce, ad, black_box(&pt)).unwrap());
        }
        let cpu_enc = total_mib / t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(siv_cpu.decrypt(&nonce, ad, black_box(&ct_w), &tag_w).unwrap());
        }
        let cpu_dec = total_mib / t1.elapsed().as_secs_f64();

        let t2 = Instant::now();
        for _ in 0..iters {
            black_box(gpu.siv_encrypt(&key, &nonce, ad, black_box(&pt)).unwrap());
        }
        let gpu_enc = total_mib / t2.elapsed().as_secs_f64();

        let t3 = Instant::now();
        for _ in 0..iters {
            black_box(gpu.siv_decrypt(&key, &nonce, ad, black_box(&ct_g), &tag_g).unwrap());
        }
        let gpu_dec = total_mib / t3.elapsed().as_secs_f64();

        println!(
            "  SIV {:>2} MiB | CPU {:>2}T: enc {:7.2} / dec {:7.2} MiB/s | GPU E2E: enc {:7.2} / dec {:7.2} MiB/s ({:4.2}x / {:4.2}x)",
            size_mib,
            cpu_threads,
            cpu_enc,
            cpu_dec,
            gpu_enc,
            gpu_dec,
            gpu_enc / cpu_enc,
            gpu_dec / cpu_dec,
        );
    }
}
