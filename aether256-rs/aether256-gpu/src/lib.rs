//! Optional, vendor-neutral GPU compute acceleration for Aether-256 v0.5 via `wgpu` + WGSL.
//!
//! Runs identically on Vulkan, DirectX 12, and Metal across AMD, NVIDIA, Intel, and Apple Silicon
//! GPUs with zero vendor-specific extensions. GPU acceleration is strictly optional: callers using
//! [`AetherHybridEngine`] automatically fall back to the zero-dependency multi-threaded CPU engine
//! (`aether256`) whenever no GPU adapter is present or when payloads are below the PCIe crossover
//! threshold.
//!
//! # Security note (GPU / VRAM threat model)
//!
//! Unlike the CPU crate (`aether256`), which performs deterministic volatile memory zeroization and
//! is audited with `dudect`, GPU compute buffers pass through OS graphics drivers, command queues,
//! and VRAM whose memory lifecycle is controlled by the graphics stack. This crate zeroizes all
//! temporary CPU staging/uniform buffers and synchronously submits `clear_buffer` commands on VRAM
//! buffers on both success and error paths as best-effort defense-in-depth, but applications
//! requiring strict side-channel isolation or guaranteed zeroization should use the CPU crate.

use std::fmt;
use std::sync::mpsc;

use aether256::scalar;
use aether256::siv::{ctr_crypt_in_place_from_block_with_backend, AetherSiv256, Backend, Error};
use aether256::state::{
    ct_eq, zeroize_block_slice, zeroize_bytes, zeroize_states, State, DEFAULT_ROUNDS,
};
use wgpu::util::DeviceExt;

const WGSL_SOURCE: &str = include_str!("aether256.wgsl");
const WORKGROUP_SIZE: u32 = 256;
const MAX_WG_PER_DIM: u32 = 65_535;
const CPU_TREE_FINISH_THRESHOLD: usize = 1024;
const DEFAULT_GPU_THRESHOLD_BYTES: usize = 16 * 1024 * 1024;

/// Metadata describing the selected vendor-neutral GPU adapter.
#[derive(Clone, Debug)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub vendor: u32,
    pub backend: String,
    pub device_type: String,
}

/// Errors returned by [`AetherGpuContext`].
#[derive(Debug)]
pub enum GpuError {
    NoAdapter,
    DeviceInit(String),
    BufferMapFailed,
    /// GPU CTR failed after mutating `processed_bytes` (always a multiple of 32 bytes) in place.
    /// Callers MUST resume ONLY from `&mut buf[processed_bytes..]` at block counter
    /// `(processed_bytes / 32) as u64` to avoid double-XORing already processed data.
    PartialCtr {
        processed_bytes: usize,
        reason: String,
    },
    Crypto(Error),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter => write!(f, "no compatible GPU compute adapter found"),
            Self::DeviceInit(msg) => write!(f, "GPU device initialization failed: {msg}"),
            Self::BufferMapFailed => write!(f, "GPU staging buffer readback mapping failed"),
            Self::PartialCtr {
                processed_bytes,
                reason,
            } => write!(
                f,
                "GPU CTR failed after {processed_bytes} bytes ({reason}); resume from offset {processed_bytes}"
            ),
            Self::Crypto(e) => write!(f, "Aether-256 cryptographic error: {e:?}"),
        }
    }
}

impl std::error::Error for GpuError {}

impl From<Error> for GpuError {
    fn from(e: Error) -> Self {
        Self::Crypto(e)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KernelUniforms {
    rks: [[u32; 4]; 74],
    tag_v: [[u32; 4]; 2],
    params: [u32; 4],
    extra: [u32; 4],
}

fn uniforms_as_bytes(u: &KernelUniforms) -> &[u8] {
    // SAFETY: `KernelUniforms` is `#[repr(C)]` and consists solely of `u32` arrays with no padding.
    unsafe {
        std::slice::from_raw_parts(
            (u as *const KernelUniforms) as *const u8,
            std::mem::size_of::<KernelUniforms>(),
        )
    }
}

fn zeroize_uniforms(u: &mut KernelUniforms) {
    // SAFETY: `KernelUniforms` is `#[repr(C)]` POD of `u32` arrays with no padding bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(
            (u as *mut KernelUniforms) as *mut u8,
            std::mem::size_of::<KernelUniforms>(),
        )
    };
    zeroize_bytes(bytes);
}

fn zeroize_rks_uniform(rks: &mut [[u32; 4]; 74]) {
    // SAFETY: `[[u32; 4]; 74]` is contiguous POD with no padding bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(
            (rks as *mut [[u32; 4]; 74]) as *mut u8,
            std::mem::size_of::<[[u32; 4]; 74]>(),
        )
    };
    zeroize_bytes(bytes);
}

fn pack_rks_uniform(rks: &[State; DEFAULT_ROUNDS + 1]) -> [[u32; 4]; 74] {
    let mut out = [[0u32; 4]; 74];
    for r in 0..=DEFAULT_ROUNDS {
        let s = rks[r];
        out[2 * r] = [s[0] as u32, s[1] as u32, s[2] as u32, s[3] as u32];
        out[2 * r + 1] = [
            (s[0] >> 32) as u32,
            (s[1] >> 32) as u32,
            (s[2] >> 32) as u32,
            (s[3] >> 32) as u32,
        ];
    }
    out
}

fn pack_tag_v(tag_v: &[u8; 32]) -> [[u32; 4]; 2] {
    let w: [u32; 8] = core::array::from_fn(|i| {
        let off = i * 4;
        u32::from_le_bytes([tag_v[off], tag_v[off + 1], tag_v[off + 2], tag_v[off + 3]])
    });
    [[w[0], w[1], w[2], w[3]], [w[4], w[5], w[6], w[7]]]
}

struct SivTagKeys<'a> {
    leaf: &'a [State; DEFAULT_ROUNDS + 1],
    node: &'a [State; DEFAULT_ROUNDS + 1],
    final_rk: &'a [State; DEFAULT_ROUNDS + 1],
    root: &'a [State; DEFAULT_ROUNDS + 1],
}

fn pad_to_u32_bytes(src: &[u8]) -> Vec<u8> {
    let padded_len = (src.len().max(4) + 3) & !3;
    let mut out = vec![0u8; padded_len];
    out[..src.len()].copy_from_slice(src);
    out
}

fn dispatch_dims(n_items: u32) -> (u32, u32) {
    let total_wg = n_items.div_ceil(WORKGROUP_SIZE).max(1);
    if total_wg <= MAX_WG_PER_DIM {
        (total_wg, 1)
    } else {
        let wg_x = MAX_WG_PER_DIM;
        let wg_y = total_wg.div_ceil(wg_x);
        (wg_x, wg_y)
    }
}

fn derive_subkey(master: &[State; DEFAULT_ROUNDS + 1], dom_id: u16) -> [State; DEFAULT_ROUNDS + 1] {
    let mut dom_tweak = [0u8; 32];
    dom_tweak[0..2].copy_from_slice(&dom_id.to_le_bytes());
    let mut dom_const = [0u8; 32];
    dom_const[0..2].copy_from_slice(&(0xA500u16 | dom_id).to_le_bytes());
    let mut raw = scalar::tdm_compress_1x(master, &dom_tweak, &dom_const);
    let rks = scalar::expand_key(&raw);
    zeroize_bytes(&mut raw);
    rks
}

fn ctr_tail_xor_cpu(
    rks: &[State; DEFAULT_ROUNDS + 1],
    tag_v: &[u8; 32],
    blk_idx: u64,
    tail: &mut [u8],
) {
    if tail.is_empty() {
        return;
    }
    let mut tweak_i = *tag_v;
    let cnt = blk_idx.to_le_bytes();
    for j in 0..8 {
        tweak_i[j] ^= cnt[j];
    }
    let mut ks = scalar::encrypt_block_with_rks(rks, &tweak_i, tag_v);
    for m in 0..tail.len() {
        tail[m] ^= ks[m];
    }
    zeroize_bytes(&mut ks);
}

fn reduce_nodes_cpu(node_rks: &[State; DEFAULT_ROUNDS + 1], mut nodes: Vec<[u8; 32]>) -> [u8; 32] {
    while nodes.len() > 1 {
        let pairs = nodes.len() / 2;
        let odd = (nodes.len() & 1) == 1;
        let mut next = vec![[0u8; 32]; pairs + usize::from(odd)];
        for i in 0..pairs {
            next[i] = scalar::tdm_compress_1x(node_rks, &nodes[2 * i], &nodes[2 * i + 1]);
        }
        if odd {
            next[pairs] = nodes[nodes.len() - 1];
        }
        zeroize_block_slice(&mut nodes);
        nodes = next;
    }
    let root = nodes[0];
    zeroize_block_slice(&mut nodes);
    root
}

/// Execute chunked CTR using a fallible chunk runner, reporting the exact processed byte offset
/// on failure so callers can resume without double-XORing earlier chunks.
fn ctr_crypt_chunked_fallible<F>(
    rks: &[State; DEFAULT_ROUNDS + 1],
    tag_v: &[u8; 32],
    buf: &mut [u8],
    max_chunk_bytes: usize,
    mut run_gpu_chunk: F,
) -> Result<(), GpuError>
where
    F: FnMut(u64, &mut [u8]) -> Result<(), GpuError>,
{
    let n_full = buf.len() / 32;
    if n_full == 0 {
        ctr_tail_xor_cpu(rks, tag_v, 0, buf);
        return Ok(());
    }

    let full_len = n_full * 32;
    let chunk_cap = (max_chunk_bytes / 32).max(1) * 32;
    let (full_bytes, tail_bytes) = buf.split_at_mut(full_len);

    let mut byte_off = 0usize;
    while byte_off < full_len {
        let chunk_len = (full_len - byte_off).min(chunk_cap);
        let base_blk = (byte_off / 32) as u64;
        if let Err(e) = run_gpu_chunk(base_blk, &mut full_bytes[byte_off..byte_off + chunk_len]) {
            return Err(GpuError::PartialCtr {
                processed_bytes: byte_off,
                reason: e.to_string(),
            });
        }
        byte_off += chunk_len;
    }

    ctr_tail_xor_cpu(rks, tag_v, n_full as u64, tail_bytes);
    Ok(())
}

/// Single production CPU-fallback handler for partial or total GPU CTR failures.
fn ctr_crypt_apply_fallback(
    rks: &[State; DEFAULT_ROUNDS + 1],
    tag_v: &[u8; 32],
    buf: &mut [u8],
    gpu_res: Result<(), GpuError>,
) {
    match gpu_res {
        Ok(()) => {}
        Err(GpuError::PartialCtr {
            processed_bytes, ..
        }) => {
            debug_assert_eq!(processed_bytes % 32, 0);
            let base_blk = (processed_bytes / 32) as u64;
            ctr_crypt_in_place_from_block_with_backend(
                rks,
                tag_v,
                base_blk,
                &mut buf[processed_bytes..],
                Backend::Auto,
            );
        }
        Err(_) => {
            ctr_crypt_in_place_from_block_with_backend(rks, tag_v, 0, buf, Backend::Auto);
        }
    }
}

/// Execute chunked CTR using a fallible chunk runner and resume seamlessly on CPU if any chunk fails.
///
/// Delegates directly to the same `ctr_crypt_chunked_fallible` + `ctr_crypt_apply_fallback`
/// production codepath used by `AetherGpuContext` and `AetherHybridEngine`.
pub fn ctr_crypt_with_resumable_fallback<F>(
    rks: &[State; DEFAULT_ROUNDS + 1],
    tag_v: &[u8; 32],
    buf: &mut [u8],
    max_chunk_bytes: usize,
    run_gpu_chunk: F,
) where
    F: FnMut(u64, &mut [u8]) -> Result<(), GpuError>,
{
    let res = ctr_crypt_chunked_fallible(rks, tag_v, buf, max_chunk_bytes, run_gpu_chunk);
    ctr_crypt_apply_fallback(rks, tag_v, buf, res);
}

/// Vendor-neutral GPU compute context (`wgpu`: Vulkan, DX12, Metal).
pub struct AetherGpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: GpuAdapterInfo,
    max_binding_bytes: usize,
    ctr_layout: wgpu::BindGroupLayout,
    ctr_pipeline: wgpu::ComputePipeline,
    leaves_layout: wgpu::BindGroupLayout,
    leaves_pipeline: wgpu::ComputePipeline,
    pairs_layout: wgpu::BindGroupLayout,
    pairs_pipeline: wgpu::ComputePipeline,
}

impl AetherGpuContext {
    /// Initialize a vendor-neutral GPU compute context (`Backends::PRIMARY`, `HighPerformance`).
    ///
    /// Returns `Err(GpuError::NoAdapter)` cleanly on headless systems without a GPU and
    /// `Err(GpuError::DeviceInit(_))` without panicking if shader/pipeline creation fails.
    pub fn try_new() -> Result<Self, GpuError> {
        pollster::block_on(Self::try_new_with_backends_async(wgpu::Backends::PRIMARY))
    }

    #[doc(hidden)]
    pub fn try_new_for_backend(backend: &str) -> Result<Self, GpuError> {
        let backends = match backend {
            "vulkan" => wgpu::Backends::VULKAN,
            "dx12" => wgpu::Backends::DX12,
            "metal" => wgpu::Backends::METAL,
            _ => return Err(GpuError::NoAdapter),
        };
        pollster::block_on(Self::try_new_with_backends_async(backends))
    }

    async fn try_new_with_backends_async(backends: wgpu::Backends) -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(GpuError::NoAdapter)?;

        let raw_info = adapter.get_info();
        let info = GpuAdapterInfo {
            name: raw_info.name,
            vendor: raw_info.vendor,
            backend: format!("{:?}", raw_info.backend),
            device_type: format!("{:?}", raw_info.device_type),
        };

        let adapter_limits = adapter.limits();
        let mut req_limits = wgpu::Limits::default();
        let cap_binding = (512u32 * 1024 * 1024).min(adapter_limits.max_storage_buffer_binding_size);
        let cap_buffer = (512u64 * 1024 * 1024).min(adapter_limits.max_buffer_size);
        req_limits.max_storage_buffer_binding_size = cap_binding;
        req_limits.max_buffer_size = cap_buffer;

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("aether256-gpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: req_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| GpuError::DeviceInit(e.to_string()))?;

        device.push_error_scope(wgpu::ErrorFilter::Internal);
        device.push_error_scope(wgpu::ErrorFilter::Validation);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("aether256.wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SOURCE.into()),
        });

        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let ctr_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether256-ctr-layout"),
            entries: &[uniform_entry, storage_entry(1, false)],
        });
        let ctr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether256-ctr-pl"),
            bind_group_layouts: &[&ctr_layout],
            push_constant_ranges: &[],
        });
        let ctr_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("aether256-ctr-pipeline"),
            layout: Some(&ctr_pl),
            module: &shader,
            entry_point: Some("ctr_xor_kernel"),
            compilation_options: Default::default(),
            cache: None,
        });

        let leaves_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether256-leaves-layout"),
            entries: &[
                uniform_entry,
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        });
        let leaves_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether256-leaves-pl"),
            bind_group_layouts: &[&leaves_layout],
            push_constant_ranges: &[],
        });
        let leaves_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("aether256-leaves-pipeline"),
            layout: Some(&leaves_pl),
            module: &shader,
            entry_point: Some("tdm_leaves_kernel"),
            compilation_options: Default::default(),
            cache: None,
        });

        let pairs_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether256-pairs-layout"),
            entries: &[
                uniform_entry,
                storage_entry(5, true),
                storage_entry(6, false),
            ],
        });
        let pairs_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether256-pairs-pl"),
            bind_group_layouts: &[&pairs_layout],
            push_constant_ranges: &[],
        });
        let pairs_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("aether256-pairs-pipeline"),
            layout: Some(&pairs_pl),
            module: &shader,
            entry_point: Some("tdm_pairs_kernel"),
            compilation_options: Default::default(),
            cache: None,
        });

        let val_err = device.pop_error_scope().await;
        let int_err = device.pop_error_scope().await;
        if let Some(err) = val_err.or(int_err) {
            return Err(GpuError::DeviceInit(err.to_string()));
        }

        Ok(Self {
            device,
            queue,
            info,
            max_binding_bytes: cap_binding as usize,
            ctr_layout,
            ctr_pipeline,
            leaves_layout,
            leaves_pipeline,
            pairs_layout,
            pairs_pipeline,
        })
    }

    /// Return metadata about the active GPU adapter.
    pub fn adapter_info(&self) -> &GpuAdapterInfo {
        &self.info
    }

    fn readback_buffer(&self, src: &wgpu::Buffer, size: u64) -> Result<Vec<u8>, GpuError> {
        let aligned = (size.max(4) + 3) & !3;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether256-readback"),
            size: aligned,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("aether256-readback-enc"),
            });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, aligned);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..aligned);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| GpuError::BufferMapFailed)?
            .map_err(|_| GpuError::BufferMapFailed)?;

        let mapped = slice.get_mapped_range();
        let out = mapped[..size as usize].to_vec();
        drop(mapped);
        staging.unmap();
        Ok(out)
    }

    /// Best-effort synchronous VRAM buffer clearing (blocks until GPU queue finishes the clears).
    fn clear_vram_buffers(&self, buffers: &[&wgpu::Buffer]) {
        if buffers.is_empty() {
            return;
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("aether256-clear-vram"),
            });
        for buf in buffers {
            encoder.clear_buffer(buf, 0, None);
        }
        self.queue.submit(Some(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);
    }

    fn ctr_crypt_gpu_chunk_with_packed(
        &self,
        rk_u: &[[u32; 4]; 74],
        tv_u: &[[u32; 4]; 2],
        base_blk: u64,
        chunk: &mut [u8],
    ) -> Result<(), GpuError> {
        let n_blocks = (chunk.len() / 32) as u32;
        let (wg_x, wg_y) = dispatch_dims(n_blocks);

        let mut uniforms = KernelUniforms {
            rks: *rk_u,
            tag_v: *tv_u,
            params: [n_blocks, base_blk as u32, (base_blk >> 32) as u32, wg_x],
            extra: [0; 4],
        };
        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ctr-uniforms"),
                contents: uniforms_as_bytes(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        zeroize_uniforms(&mut uniforms);

        let data_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ctr-data"),
                contents: chunk,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ctr-bg"),
            layout: &self.ctr_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: data_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ctr-enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ctr-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.ctr_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        self.queue.submit(Some(encoder.finish()));

        let readback_res = self.readback_buffer(&data_buf, chunk.len() as u64);
        self.clear_vram_buffers(&[&data_buf, &u_buf]);

        let mut res = readback_res?;
        chunk.copy_from_slice(&res);
        zeroize_bytes(&mut res);
        Ok(())
    }

    fn ctr_crypt_in_place_with_rks_inner(
        &self,
        rks: &[State; DEFAULT_ROUNDS + 1],
        tag_v: &[u8; 32],
        buf: &mut [u8],
        max_chunk_bytes: usize,
        inject_fail_chunk: Option<usize>,
    ) -> Result<(), GpuError> {
        let mut rk_u = pack_rks_uniform(rks);
        let tv_u = pack_tag_v(tag_v);
        let mut chunk_idx = 0usize;
        let res = ctr_crypt_chunked_fallible(rks, tag_v, buf, max_chunk_bytes, |base_blk, chunk| {
            let cur = chunk_idx;
            chunk_idx += 1;
            if inject_fail_chunk == Some(cur) {
                return Err(GpuError::BufferMapFailed);
            }
            self.ctr_crypt_gpu_chunk_with_packed(&rk_u, &tv_u, base_blk, chunk)
        });
        zeroize_rks_uniform(&mut rk_u);
        res
    }

    /// In-place tweakable CTR XOR on the GPU using pre-expanded round keys.
    ///
    /// If a chunk fails after earlier chunks were already written back into `buf`, returns
    /// `Err(GpuError::PartialCtr { processed_bytes, .. })` so callers can resume strictly from
    /// `&mut buf[processed_bytes..]` without double-XORing earlier chunks.
    pub fn ctr_crypt_in_place_with_rks(
        &self,
        rks: &[State; DEFAULT_ROUNDS + 1],
        tag_v: &[u8; 32],
        buf: &mut [u8],
    ) -> Result<(), GpuError> {
        self.ctr_crypt_in_place_with_rks_inner(rks, tag_v, buf, self.max_binding_bytes, None)
    }

    /// In-place tweakable CTR XOR on the GPU using a 256-bit key.
    pub fn ctr_crypt_in_place(
        &self,
        key: &[u8; 32],
        tag_v: &[u8; 32],
        buf: &mut [u8],
    ) -> Result<(), GpuError> {
        let mut rks = scalar::expand_key(key);
        let res = self.ctr_crypt_in_place_with_rks(&rks, tag_v, buf);
        zeroize_states(&mut rks);
        res
    }

    fn gpu_compute_tag_from_vram(
        &self,
        keys: &SivTagKeys<'_>,
        nonce: &[u8],
        ad: &[u8],
        pt_len: usize,
        pt_buf: &wgpu::Buffer,
    ) -> Result<[u8; 32], GpuError> {
        let n_leaves = ((ad.len() + pt_len) / 64) + 1;
        let mut ad_padded = pad_to_u32_bytes(ad);
        let ad_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("siv-ad"),
                contents: &ad_padded,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        zeroize_bytes(&mut ad_padded);

        let nodes_a_bytes = (n_leaves * 32).max(32) as u64;
        let nodes_a = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("siv-nodes-a"),
            size: nodes_a_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let nodes_b_bytes = (n_leaves.div_ceil(2) * 32).max(32) as u64;
        let nodes_b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("siv-nodes-b"),
            size: nodes_b_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (wg_x, wg_y) = dispatch_dims(n_leaves as u32);
        let mut leaf_u = KernelUniforms {
            rks: pack_rks_uniform(keys.leaf),
            tag_v: [[0; 4]; 2],
            params: [n_leaves as u32, ad.len() as u32, pt_len as u32, wg_x],
            extra: [0; 4],
        };
        let leaf_u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("siv-leaf-u"),
                contents: uniforms_as_bytes(&leaf_u),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        zeroize_uniforms(&mut leaf_u);

        let leaf_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("siv-leaf-bg"),
            layout: &self.leaves_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: leaf_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ad_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pt_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: nodes_a.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("siv-tree-enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("siv-leaves-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.leaves_pipeline);
            pass.set_bind_group(0, &leaf_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        let mut node_rks_u = pack_rks_uniform(keys.node);
        let mut cur_len = n_leaves;
        let mut src_is_a = true;
        let mut temp_uniform_bufs: Vec<wgpu::Buffer> = Vec::new();

        while cur_len > CPU_TREE_FINISH_THRESHOLD {
            let pairs = cur_len / 2;
            let odd = (cur_len & 1) as u32;
            let (pwg_x, pwg_y) = dispatch_dims(pairs as u32);
            let mut pair_u = KernelUniforms {
                rks: node_rks_u,
                tag_v: [[0; 4]; 2],
                params: [pairs as u32, odd, cur_len as u32, pwg_x],
                extra: [0; 4],
            };
            let pair_u_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("siv-pair-u"),
                    contents: uniforms_as_bytes(&pair_u),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            zeroize_uniforms(&mut pair_u);

            let (in_buf, out_buf) = if src_is_a {
                (&nodes_a, &nodes_b)
            } else {
                (&nodes_b, &nodes_a)
            };
            let pair_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("siv-pair-bg"),
                layout: &self.pairs_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: pair_u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: in_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("siv-pairs-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pairs_pipeline);
                pass.set_bind_group(0, &pair_bg, &[]);
                pass.dispatch_workgroups(pwg_x, pwg_y, 1);
            }
            temp_uniform_bufs.push(pair_u_buf);
            cur_len = pairs + odd as usize;
            src_is_a = !src_is_a;
        }
        zeroize_rks_uniform(&mut node_rks_u);

        self.queue.submit(Some(encoder.finish()));

        let final_nodes_buf = if src_is_a { &nodes_a } else { &nodes_b };
        let readback_res = self.readback_buffer(final_nodes_buf, (cur_len * 32) as u64);

        let mut clear_list: Vec<&wgpu::Buffer> = vec![&ad_buf, &nodes_a, &nodes_b, &leaf_u_buf];
        for b in &temp_uniform_bufs {
            clear_list.push(b);
        }
        self.clear_vram_buffers(&clear_list);

        let mut top_bytes = readback_res?;
        let mut top_nodes = vec![[0u8; 32]; cur_len];
        for i in 0..cur_len {
            top_nodes[i].copy_from_slice(&top_bytes[i * 32..(i + 1) * 32]);
        }
        zeroize_bytes(&mut top_bytes);

        let mut root_node = reduce_nodes_cpu(keys.node, top_nodes);

        let mut len_block = [0u8; 32];
        len_block[0..8].copy_from_slice(&(ad.len() as u64).to_le_bytes());
        len_block[8..16].copy_from_slice(&(pt_len as u64).to_le_bytes());
        len_block[16..24].copy_from_slice(&(nonce.len() as u64).to_le_bytes());

        let mut h_final = scalar::tdm_compress_1x(keys.final_rk, &root_node, &len_block);
        zeroize_bytes(&mut root_node);
        zeroize_bytes(&mut len_block);

        let mut nonce_blk = [0u8; 32];
        nonce_blk[..nonce.len()].copy_from_slice(nonce);
        let tag = scalar::tdm_compress_1x(keys.root, &nonce_blk, &h_final);
        zeroize_bytes(&mut h_final);
        zeroize_bytes(&mut nonce_blk);
        Ok(tag)
    }

    /// Full GPU-accelerated `Aether-SIV-256` authenticated encryption (single PCIe upload + download).
    pub fn siv_encrypt(
        &self,
        key: &[u8; 32],
        nonce: &[u8],
        ad: &[u8],
        pt: &[u8],
    ) -> Result<(Vec<u8>, [u8; 32]), GpuError> {
        if nonce.len() > 32 {
            return Err(GpuError::Crypto(Error::NonceTooLong));
        }
        if pt.len() > self.max_binding_bytes
            || ad.len() > self.max_binding_bytes
            || ad.len().saturating_add(pt.len()) > (u32::MAX as usize - 128)
        {
            let cpu = AetherSiv256::new(key);
            return cpu.encrypt(nonce, ad, pt).map_err(GpuError::from);
        }

        let mut master = scalar::expand_key(key);
        let mut leaf_rk = derive_subkey(&master, 1);
        let mut node_rk = derive_subkey(&master, 2);
        let mut root_rk = derive_subkey(&master, 3);
        let mut enc_rk = derive_subkey(&master, 4);
        let mut final_rk = derive_subkey(&master, 5);
        zeroize_states(&mut master);

        let mut pt_padded = pad_to_u32_bytes(pt);
        let pt_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("siv-pt-ct"),
                contents: &pt_padded,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        zeroize_bytes(&mut pt_padded);

        let tag_keys = SivTagKeys {
            leaf: &leaf_rk,
            node: &node_rk,
            final_rk: &final_rk,
            root: &root_rk,
        };
        let tag_res = self.gpu_compute_tag_from_vram(&tag_keys, nonce, ad, pt.len(), &pt_buf);
        let tag = match tag_res {
            Ok(t) => t,
            Err(e) => {
                self.clear_vram_buffers(&[&pt_buf]);
                zeroize_states(&mut leaf_rk);
                zeroize_states(&mut node_rk);
                zeroize_states(&mut root_rk);
                zeroize_states(&mut enc_rk);
                zeroize_states(&mut final_rk);
                return Err(e);
            }
        };

        let n_full = pt.len() / 32;
        let mut ct = if n_full > 0 {
            let (wg_x, wg_y) = dispatch_dims(n_full as u32);
            let mut ctr_u = KernelUniforms {
                rks: pack_rks_uniform(&enc_rk),
                tag_v: pack_tag_v(&tag),
                params: [n_full as u32, 0, 0, wg_x],
                extra: [0; 4],
            };
            let ctr_u_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("siv-ctr-u"),
                    contents: uniforms_as_bytes(&ctr_u),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            zeroize_uniforms(&mut ctr_u);

            let ctr_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("siv-ctr-bg"),
                layout: &self.ctr_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ctr_u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: pt_buf.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("siv-ctr-enc"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("siv-ctr-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.ctr_pipeline);
                pass.set_bind_group(0, &ctr_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            self.queue.submit(Some(encoder.finish()));

            let res = self.readback_buffer(&pt_buf, pt.len() as u64);
            self.clear_vram_buffers(&[&pt_buf, &ctr_u_buf]);
            match res {
                Ok(v) => v,
                Err(e) => {
                    zeroize_states(&mut leaf_rk);
                    zeroize_states(&mut node_rk);
                    zeroize_states(&mut root_rk);
                    zeroize_states(&mut enc_rk);
                    zeroize_states(&mut final_rk);
                    return Err(e);
                }
            }
        } else {
            self.clear_vram_buffers(&[&pt_buf]);
            pt.to_vec()
        };

        let tail_start = n_full * 32;
        if tail_start < pt.len() {
            ctr_tail_xor_cpu(&enc_rk, &tag, n_full as u64, &mut ct[tail_start..]);
        }

        zeroize_states(&mut leaf_rk);
        zeroize_states(&mut node_rk);
        zeroize_states(&mut root_rk);
        zeroize_states(&mut enc_rk);
        zeroize_states(&mut final_rk);
        Ok((ct, tag))
    }

    /// Full GPU-accelerated `Aether-SIV-256` authenticated decryption (verifies tag before readback).
    pub fn siv_decrypt(
        &self,
        key: &[u8; 32],
        nonce: &[u8],
        ad: &[u8],
        ct: &[u8],
        tag: &[u8; 32],
    ) -> Result<Vec<u8>, GpuError> {
        if nonce.len() > 32 {
            return Err(GpuError::Crypto(Error::NonceTooLong));
        }
        if ct.len() > self.max_binding_bytes
            || ad.len() > self.max_binding_bytes
            || ad.len().saturating_add(ct.len()) > (u32::MAX as usize - 128)
        {
            let cpu = AetherSiv256::new(key);
            return cpu.decrypt(nonce, ad, ct, tag).map_err(GpuError::from);
        }

        let mut master = scalar::expand_key(key);
        let mut leaf_rk = derive_subkey(&master, 1);
        let mut node_rk = derive_subkey(&master, 2);
        let mut root_rk = derive_subkey(&master, 3);
        let mut enc_rk = derive_subkey(&master, 4);
        let mut final_rk = derive_subkey(&master, 5);
        zeroize_states(&mut master);

        let n_full = ct.len() / 32;
        let tail_start = n_full * 32;
        let mut ct_padded = pad_to_u32_bytes(ct);
        if tail_start < ct.len() {
            ctr_tail_xor_cpu(
                &enc_rk,
                tag,
                n_full as u64,
                &mut ct_padded[tail_start..ct.len()],
            );
        }

        let work_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("siv-dec-work"),
                contents: &ct_padded,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        zeroize_bytes(&mut ct_padded);

        if n_full > 0 {
            let (wg_x, wg_y) = dispatch_dims(n_full as u32);
            let mut ctr_u = KernelUniforms {
                rks: pack_rks_uniform(&enc_rk),
                tag_v: pack_tag_v(tag),
                params: [n_full as u32, 0, 0, wg_x],
                extra: [0; 4],
            };
            let ctr_u_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("siv-dec-ctr-u"),
                    contents: uniforms_as_bytes(&ctr_u),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            zeroize_uniforms(&mut ctr_u);

            let ctr_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("siv-dec-ctr-bg"),
                layout: &self.ctr_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ctr_u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: work_buf.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("siv-dec-ctr-enc"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("siv-dec-ctr-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.ctr_pipeline);
                pass.set_bind_group(0, &ctr_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            self.queue.submit(Some(encoder.finish()));
            self.clear_vram_buffers(&[&ctr_u_buf]);
        }

        let tag_keys = SivTagKeys {
            leaf: &leaf_rk,
            node: &node_rk,
            final_rk: &final_rk,
            root: &root_rk,
        };
        let exp_res = self.gpu_compute_tag_from_vram(&tag_keys, nonce, ad, ct.len(), &work_buf);
        let mut expected = match exp_res {
            Ok(t) => t,
            Err(e) => {
                self.clear_vram_buffers(&[&work_buf]);
                zeroize_states(&mut leaf_rk);
                zeroize_states(&mut node_rk);
                zeroize_states(&mut root_rk);
                zeroize_states(&mut enc_rk);
                zeroize_states(&mut final_rk);
                return Err(e);
            }
        };

        let ok = ct_eq(tag, &expected);
        zeroize_bytes(&mut expected);

        let result = if ok {
            if ct.is_empty() {
                Ok(Vec::new())
            } else {
                self.readback_buffer(&work_buf, ct.len() as u64)
            }
        } else {
            Err(GpuError::Crypto(Error::AuthFailed))
        };

        self.clear_vram_buffers(&[&work_buf]);
        zeroize_states(&mut leaf_rk);
        zeroize_states(&mut node_rk);
        zeroize_states(&mut root_rk);
        zeroize_states(&mut enc_rk);
        zeroize_states(&mut final_rk);
        result
    }

    /// Benchmark helper: run `iters` VRAM-resident CTR dispatches without PCIe upload/download.
    pub fn bench_vram_ctr_only(
        &self,
        key: &[u8; 32],
        tag_v: &[u8; 32],
        buf_bytes: usize,
        iters: usize,
    ) -> Result<f64, GpuError> {
        let n_blocks = (buf_bytes / 32) as u32;
        let (wg_x, wg_y) = dispatch_dims(n_blocks);
        let mut rks = scalar::expand_key(key);
        let mut uniforms = KernelUniforms {
            rks: pack_rks_uniform(&rks),
            tag_v: pack_tag_v(tag_v),
            params: [n_blocks, 0, 0, wg_x],
            extra: [0; 4],
        };
        zeroize_states(&mut rks);
        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bench-ctr-u"),
                contents: uniforms_as_bytes(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        zeroize_uniforms(&mut uniforms);

        let data_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench-ctr-vram"),
            size: (n_blocks as u64) * 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bench-ctr-bg"),
            layout: &self.ctr_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: data_buf.as_entire_binding(),
                },
            ],
        });

        let submit_once = || {
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.ctr_pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.device.poll(wgpu::Maintain::Wait);
        };

        submit_once();
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            submit_once();
        }
        let sec = t0.elapsed().as_secs_f64();
        self.clear_vram_buffers(&[&data_buf, &u_buf]);
        Ok(sec)
    }
}

/// Optional GPU + multi-threaded CPU hybrid engine ("GPU is a Nice2Have, never a requirement").
///
/// Automatically routes large bulk payloads (`>= gpu_threshold_bytes`) to any available vendor-neutral
/// GPU and transparently uses the zero-dependency multi-threaded CPU engine (`aether256`) for smaller
/// inputs or on systems without a GPU. On partial GPU CTR failure, CPU fallback resumes strictly from
/// the exact unprocessed byte offset with the matching block counter (zero double-XOR corruption).
pub struct AetherHybridEngine {
    gpu: Option<AetherGpuContext>,
    gpu_threshold_bytes: usize,
}

impl Default for AetherHybridEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl AetherHybridEngine {
    /// Create a hybrid engine; never fails even on headless servers without a GPU.
    pub fn new() -> Self {
        Self {
            gpu: AetherGpuContext::try_new().ok(),
            gpu_threshold_bytes: DEFAULT_GPU_THRESHOLD_BYTES,
        }
    }

    pub fn has_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    pub fn adapter_info(&self) -> Option<&GpuAdapterInfo> {
        self.gpu.as_ref().map(|g| g.adapter_info())
    }

    pub fn gpu_threshold_bytes(&self) -> usize {
        self.gpu_threshold_bytes
    }

    pub fn set_gpu_threshold_bytes(&mut self, bytes: usize) {
        self.gpu_threshold_bytes = bytes;
    }

    fn ctr_crypt_in_place_inner<F>(
        &self,
        key: &[u8; 32],
        tag_v: &[u8; 32],
        buf: &mut [u8],
        run_gpu: F,
    ) where
        F: FnOnce(&AetherGpuContext, &[State; DEFAULT_ROUNDS + 1], &[u8; 32], &mut [u8])
            -> Result<(), GpuError>,
    {
        let mut rks = scalar::expand_key(key);
        if let Some(gpu) = &self.gpu {
            if buf.len() >= self.gpu_threshold_bytes {
                let res = run_gpu(gpu, &rks, tag_v, buf);
                ctr_crypt_apply_fallback(&rks, tag_v, buf, res);
                zeroize_states(&mut rks);
                return;
            }
        }
        ctr_crypt_in_place_from_block_with_backend(&rks, tag_v, 0, buf, Backend::Auto);
        zeroize_states(&mut rks);
    }

    /// In-place CTR XOR with exact offset-preserving CPU fallback on partial GPU failure.
    pub fn ctr_crypt_in_place(&self, key: &[u8; 32], tag_v: &[u8; 32], buf: &mut [u8]) {
        self.ctr_crypt_in_place_inner(key, tag_v, buf, |gpu, rks, tv, b| {
            gpu.ctr_crypt_in_place_with_rks(rks, tv, b)
        });
    }

    #[doc(hidden)]
    pub fn ctr_crypt_in_place_with_injected_chunk_fault(
        &self,
        key: &[u8; 32],
        tag_v: &[u8; 32],
        buf: &mut [u8],
        max_chunk_bytes: usize,
        fail_at_chunk: usize,
    ) {
        self.ctr_crypt_in_place_inner(key, tag_v, buf, |gpu, rks, tv, b| {
            gpu.ctr_crypt_in_place_with_rks_inner(rks, tv, b, max_chunk_bytes, Some(fail_at_chunk))
        });
    }

    pub fn siv_encrypt(
        &self,
        key: &[u8; 32],
        nonce: &[u8],
        ad: &[u8],
        pt: &[u8],
    ) -> Result<(Vec<u8>, [u8; 32]), Error> {
        if let Some(gpu) = &self.gpu {
            if pt.len() >= self.gpu_threshold_bytes {
                match gpu.siv_encrypt(key, nonce, ad, pt) {
                    Ok(res) => return Ok(res),
                    Err(GpuError::Crypto(e)) => return Err(e),
                    Err(_) => {}
                }
            }
        }
        let cpu = AetherSiv256::new(key);
        cpu.encrypt(nonce, ad, pt)
    }

    pub fn siv_decrypt(
        &self,
        key: &[u8; 32],
        nonce: &[u8],
        ad: &[u8],
        ct: &[u8],
        tag: &[u8; 32],
    ) -> Result<Vec<u8>, Error> {
        if let Some(gpu) = &self.gpu {
            if ct.len() >= self.gpu_threshold_bytes {
                match gpu.siv_decrypt(key, nonce, ad, ct, tag) {
                    Ok(res) => return Ok(res),
                    Err(GpuError::Crypto(e)) => return Err(e),
                    Err(_) => {}
                }
            }
        }
        let cpu = AetherSiv256::new(key);
        cpu.decrypt(nonce, ad, ct, tag)
    }
}
