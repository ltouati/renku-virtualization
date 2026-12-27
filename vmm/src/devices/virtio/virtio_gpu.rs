// SPDX-License-Identifier: MIT
//! Modern VirtIO 1.0 GPU 2D Device (`DeviceType::Gpu = 16`, VirtIO 1.2 §5.7).
//!
//! Phase 7a foundation: implements the full 2D controlq command set
//! (`GET_DISPLAY_INFO`, `RESOURCE_CREATE_2D`, `RESOURCE_UNREF`,
//! `RESOURCE_ATTACH_BACKING`, `RESOURCE_DETACH_BACKING`, `SET_SCANOUT`,
//! `TRANSFER_TO_HOST_2D`, `RESOURCE_FLUSH`) with strict dimension, resource-count,
//! and scatter-gather bounds checks, plus a pluggable scanout flush sink.

use std::borrow::{Borrow, BorrowMut};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use virtio_bindings::virtio_config::VIRTIO_F_VERSION_1;
use virtio_bindings::virtio_ring::{VIRTIO_RING_F_EVENT_IDX, VRING_DESC_F_WRITE};
use virtio_device::{VirtioConfig, VirtioDeviceActions, VirtioDeviceType, VirtioMmioDevice};
use virtio_queue::{DescriptorChain, Queue, QueueT};
use vm_memory::{Bytes, GuestAddress, GuestMemoryBackend, GuestMemoryMmap};

use crate::devices::pic::Pic;
use crate::devices::virtio::msix::MsixConfig;
use crate::devices::virtio::venus::{
    DynVenusBackend, HostBlobMapper, VENUS_BLOB_FLAG_HOST_SHADOW, VIRTIO_GPU_CAPSET_VENUS,
    VIRTIO_GPU_SHM_BAR2_GPA, VIRTIO_GPU_SHM_BAR2_SIZE, VenusBackend, venus_blob_create_flags,
};
use crate::devices::virtio::virgl::{
    DynVirglBackend, PIPE_TEXTURE_2D, VIRGL_CAPSET_VIRGL, VIRGL_CAPSET_VIRGL2,
    VIRGL_RES_BIND_SAMPLER_VIEW, VirglBackend, VirglBox, VirglResourceCreateArgs,
};
use crate::devices::virtio::virtio_pci::VirtioConfigAccess;
use crate::devices::virtio::{DeviceType, signal_virtio_queue_interrupt};
use crate::system::backend::HypervisorBackend;
use crate::system::vmachine::vcpu::VcpuInjector;

pub const GPU_CONTROL_Q: usize = 0;
pub const GPU_CURSOR_Q: usize = 1;
const GPU_QUEUE_SIZE: u16 = 256;

// VirtIO GPU feature bits
pub const VIRTIO_GPU_F_VIRGL: u32 = 0;
pub const VIRTIO_GPU_F_RESOURCE_BLOB: u32 = 3;
pub const VIRTIO_GPU_F_CONTEXT_INIT: u32 = 4;
pub const VIRTIO_GPU_FLAG_FENCE: u32 = 1 << 0;

// VirtIO GPU 2D & 3D control commands (include/uapi/linux/virtio_gpu.h)
pub const VIRTIO_GPU_CMD_GET_DISPLAY_INFO: u32 = 0x0100;
pub const VIRTIO_GPU_CMD_RESOURCE_CREATE_2D: u32 = 0x0101;
pub const VIRTIO_GPU_CMD_RESOURCE_UNREF: u32 = 0x0102;
pub const VIRTIO_GPU_CMD_SET_SCANOUT: u32 = 0x0103;
pub const VIRTIO_GPU_CMD_RESOURCE_FLUSH: u32 = 0x0104;
pub const VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D: u32 = 0x0105;
pub const VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING: u32 = 0x0106;
pub const VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING: u32 = 0x0107;
pub const VIRTIO_GPU_CMD_GET_CAPSET_INFO: u32 = 0x0108;
pub const VIRTIO_GPU_CMD_GET_CAPSET: u32 = 0x0109;
pub const VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB: u32 = 0x010C;
pub const VIRTIO_GPU_CMD_SET_SCANOUT_BLOB: u32 = 0x010D;

// 3D (VirGL / Venus) commands
pub const VIRTIO_GPU_CMD_CTX_CREATE: u32 = 0x0200;
pub const VIRTIO_GPU_CMD_CTX_DESTROY: u32 = 0x0201;
pub const VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE: u32 = 0x0202;
pub const VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE: u32 = 0x0203;
pub const VIRTIO_GPU_CMD_RESOURCE_CREATE_3D: u32 = 0x0204;
pub const VIRTIO_GPU_CMD_TRANSFER_TO_HOST_3D: u32 = 0x0205;
pub const VIRTIO_GPU_CMD_TRANSFER_FROM_HOST_3D: u32 = 0x0206;
pub const VIRTIO_GPU_CMD_SUBMIT_3D: u32 = 0x0207;
pub const VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB: u32 = 0x0208;
pub const VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB: u32 = 0x0209;

// VirtIO GPU response codes
pub const VIRTIO_GPU_RESP_OK_NODATA: u32 = 0x1100;
pub const VIRTIO_GPU_RESP_OK_DISPLAY_INFO: u32 = 0x1101;
pub const VIRTIO_GPU_RESP_OK_CAPSET_INFO: u32 = 0x1102;
pub const VIRTIO_GPU_RESP_OK_CAPSET: u32 = 0x1103;
pub const VIRTIO_GPU_RESP_OK_MAP_INFO: u32 = 0x1106;
pub const VIRTIO_GPU_RESP_ERR_UNSPEC: u32 = 0x1200;
pub const VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY: u32 = 0x1201;
pub const VIRTIO_GPU_RESP_ERR_INVALID_SCANOUT_ID: u32 = 0x1202;
pub const VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID: u32 = 0x1203;
pub const VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID: u32 = 0x1204;
pub const VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER: u32 = 0x1205;

// Supported 32-bit pixel formats
pub const VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM: u32 = 1;
pub const VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM: u32 = 2;
pub const VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM: u32 = 67;
pub const VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM: u32 = 68;

const CTRL_HDR_SIZE: usize = 24;
const MAX_SCANOUTS: usize = 16;
const MAX_RESOURCE_DIM: u32 = 8192;
const MAX_RESOURCE_DEPTH: u32 = 2048;
const MAX_RESOURCE_ARRAY: u32 = 2048;
const MAX_RESOURCE_LEVELS: u32 = 16;
const MAX_RESOURCE_SAMPLES: u32 = 16;
const MAX_RESOURCES: usize = 4096;
const MAX_TOTAL_RESOURCE_BYTES: usize = 1024 * 1024 * 1024;
/// Cap host-RAM / BAR4 GPU resource allocation (`2D`, `MEM_GUEST`, and `MAPPABLE` `HOST3D`
/// blobs) when backed by `gpu_microvm` Venus. Non-mappable `HOST3D` (`HOST_SHADOW`) blobs
/// live in GPU VRAM and are accounted separately against `VenusBackend::vram_budget_bytes()`.
const MAX_VENUS_RESOURCE_BYTES: usize = 512 * 1024 * 1024;
const MAX_BLOB_SIZE: u64 = 64 * 1024 * 1024;
const BLOB_PAGE_SIZE: u64 = 4096;
const MAX_CAPSET_BYTES: usize = 64 * 1024;
const MAX_CONTEXTS: usize = 256;
const MAX_BACKING_ENTRIES: usize = 16_384;
const MAX_CTL_REQ_BYTES: usize = 4 * 1024 * 1024;
const MAX_DESCS_PER_CHAIN: usize = 512;
const MAX_WRITABLE_DESCS: usize = 64;

/// Dirty rectangle flushed to a scanout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Callback invoked whenever the guest executes `VIRTIO_GPU_CMD_RESOURCE_FLUSH`
/// on the currently bound scanout resource.
pub type ScanoutFlushCallback = Arc<dyn Fn(u32, u32, GpuRect, &[u8]) + Send + Sync>;

#[derive(Clone, Copy, Debug)]
struct BackingEntry {
    addr: u64,
    length: u32,
}

struct GpuResource2d {
    width: u32,
    height: u32,
    format: u32,
    byte_size: usize,
    pixels: Vec<u8>,
    backing: Vec<BackingEntry>,
}

struct GpuBlobResource {
    ctx_id: u32,
    size: u64,
    host_ptr: usize,
    map_info: u32,
    /// Offset inside the host-visible PCI BAR2 while mapped into guest EPT/NPT.
    mapped_offset: Option<u64>,
    /// True for non-mappable `HOST3D` (`HOST_SHADOW`) blobs backed by GPU VRAM rather than
    /// host/BAR4 RAM, accounted against `total_vram_bytes` instead of `total_resource_bytes`.
    is_vram_shadow: bool,
}

struct SharedState<B: HypervisorBackend> {
    config: VirtioConfig<Queue>,
    pic: Option<Arc<Mutex<Pic<B>>>>,
    msix: Option<Arc<MsixConfig>>,
    injector: Option<VcpuInjector<B>>,
    irq_line: u8,
    level_trigger: bool,
    guest_mem: Option<GuestMemoryMmap>,
    display_width: u32,
    display_height: u32,
    resources: HashMap<u32, GpuResource2d>,
    blobs: HashMap<u32, GpuBlobResource>,
    total_resource_bytes: usize,
    resource_budget_bytes: usize,
    total_vram_bytes: usize,
    contexts: HashSet<u32>,
    venus_contexts: HashSet<u32>,
    scanout_resource_id: Option<u32>,
    flush_cb: Option<ScanoutFlushCallback>,
    virgl_enabled: bool,
    venus_enabled: bool,
    blob_mapper: Option<Arc<dyn HostBlobMapper>>,
    shm_bar2_base: u64,
    shm_bar2_size: u64,
}

#[derive(Default)]
struct GpuWakeState {
    pending_ctrl: bool,
    pending_cursor: bool,
    pending_reset: bool,
}

/// Modern VirtIO 1.0 GPU 2D/3D (VirGL + Venus) device.
pub struct VirtioGpuDevice<B: HypervisorBackend + 'static> {
    state: Arc<Mutex<SharedState<B>>>,
    wake: Arc<(Mutex<GpuWakeState>, Condvar)>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    /// Used only in synchronous test mode (`new_with_backend`).
    inline_virgl: Mutex<Option<Box<dyn VirglBackend>>>,
    /// Used only in synchronous test mode (`new_with_venus_backend`).
    inline_venus: Mutex<Option<Box<dyn VenusBackend>>>,
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

fn encode_ctrl_hdr(resp_type: u32, flags: u32, fence_id: u64, ctx_id: u32) -> [u8; CTRL_HDR_SIZE] {
    let mut hdr = [0u8; CTRL_HDR_SIZE];
    hdr[0..4].copy_from_slice(&resp_type.to_le_bytes());
    hdr[4..8].copy_from_slice(&flags.to_le_bytes());
    hdr[8..16].copy_from_slice(&fence_id.to_le_bytes());
    hdr[16..20].copy_from_slice(&ctx_id.to_le_bytes());
    hdr
}

fn is_supported_format(fmt: u32) -> bool {
    matches!(
        fmt,
        VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM
            | VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM
            | VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM
            | VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM
    )
}

/// Return bytes-per-pixel for common Gallium/VirGL `pipe_format` IDs so 1-byte YUV video planes
/// (`R8_UNORM`) and 2-byte UV/16-bit textures (`R8G8_UNORM`, `B5G6R5`, `R16`) are not overestimated.
fn virgl_format_bpp(format: u32) -> usize {
    match format {
        // 8-bit single-channel formats: L8/A8/I8_UNORM (9..=11), R8_UNORM (64), R8_SNORM (74),
        // L8_SRGB (95), S8_UINT (166), R8_UINT (188), R8_SINT (213).
        9..=11 | 64 | 74 | 95 | 166 | 188 | 213 => 1,
        // 16-bit formats: B5G5R5A1/B4G4R4A4/B5G6R5 (5..=7), L8A8/L16/UYVY/YUYV/Z16 (12..=16),
        // R16_UNORM (48), R16_SNORM (56), R8G8_UNORM (65), R8G8_SNORM (75), R16_FLOAT (91),
        // L8A8_SRGB (96), R8G8_UINT (189), R16_UINT (192), R8G8_SINT (214), R16_SINT (217).
        5..=7 | 12..=16 | 48 | 56 | 65 | 75 | 91 | 96 | 189 | 192 | 214 | 217 => 2,
        _ => 4,
    }
}

fn estimate_3d_resource_bytes(args: &VirglResourceCreateArgs) -> Option<usize> {
    let bpp: usize = if args.target == 0 {
        1
    } else {
        virgl_format_bpp(args.format)
    };
    let width = usize::try_from(args.width).ok()?;
    let height = usize::try_from(args.height.max(1)).ok()?;
    let depth = usize::try_from(args.depth.max(1)).ok()?;
    let array_size = usize::try_from(args.array_size.max(1)).ok()?;
    let samples = usize::try_from(args.nr_samples.max(1)).ok()?;
    width
        .checked_mul(height)?
        .checked_mul(depth)?
        .checked_mul(array_size)?
        .checked_mul(samples)?
        .checked_mul(bpp)
}

fn read_chain(
    chain: &mut DescriptorChain<&GuestMemoryMmap>,
    mem: &GuestMemoryMmap,
) -> (Vec<u8>, Vec<(GuestAddress, u32)>, bool) {
    let mut req = Vec::new();
    let mut writable = Vec::new();
    let mut count = 0usize;
    let mut truncated = false;
    for desc in chain {
        count += 1;
        if count > MAX_DESCS_PER_CHAIN {
            truncated = true;
            break;
        }
        if (desc.flags() & VRING_DESC_F_WRITE as u16) != 0 {
            if writable.len() >= MAX_WRITABLE_DESCS {
                truncated = true;
                break;
            }
            writable.push((desc.addr(), desc.len()));
        } else if req.len() < MAX_CTL_REQ_BYTES {
            let take = (desc.len() as usize).min(MAX_CTL_REQ_BYTES - req.len());
            if take > 0 {
                let start = req.len();
                req.resize(start + take, 0);
                if mem.read_slice(&mut req[start..], desc.addr()).is_err() {
                    req.truncate(start);
                }
            }
        }
    }
    (req, writable, truncated)
}

fn write_writable(
    mem: &GuestMemoryMmap,
    writable: &[(GuestAddress, u32)],
    data: &[u8],
) -> u32 {
    let mut written = 0usize;
    for &(addr, len) in writable {
        if written >= data.len() {
            break;
        }
        let n = (len as usize).min(data.len() - written);
        if n > 0 && mem.write_slice(&data[written..written + n], addr).is_ok() {
            written += n;
        } else {
            break;
        }
    }
    written as u32
}

/// Copy `len` bytes starting at `src_offset` within a scatter-gather backing list into `dst`.
fn read_from_backing(
    mem: &GuestMemoryMmap,
    backing: &[BackingEntry],
    mut src_offset: u64,
    dst: &mut [u8],
) -> bool {
    let mut dst_off = 0usize;
    for entry in backing {
        let elen = u64::from(entry.length);
        if src_offset >= elen {
            src_offset -= elen;
            continue;
        }
        let avail = (elen - src_offset) as usize;
        let to_read = avail.min(dst.len() - dst_off);
        let Some(gpa) = entry.addr.checked_add(src_offset) else {
            return false;
        };
        if mem
            .read_slice(&mut dst[dst_off..dst_off + to_read], GuestAddress(gpa))
            .is_err()
        {
            return false;
        }
        dst_off += to_read;
        src_offset = 0;
        if dst_off == dst.len() {
            return true;
        }
    }
    dst_off == dst.len()
}

/// Translate scatter-gather guest backing entries into host `libc::iovec` pointers for virglrenderer.
fn backing_to_iovecs(mem: &GuestMemoryMmap, entries: &[BackingEntry]) -> Option<Vec<libc::iovec>> {
    let mut iovs = Vec::with_capacity(entries.len());
    for entry in entries {
        if entry.length == 0 {
            continue;
        }
        let slice = mem
            .get_slice(GuestAddress(entry.addr), entry.length as usize)
            .ok()?;
        iovs.push(libc::iovec {
            iov_base: slice.ptr_guard_mut().as_ptr() as *mut libc::c_void,
            iov_len: entry.length as usize,
        });
    }
    Some(iovs)
}

/// Prefer single-hop native `CAPSET_VENUS` over double-virtualized VirGL->Zink->Venus
/// unless the user explicitly opts in with `RENKU_VIRGL_ZINK=1`. When `renku-venus` is
/// running on the host but `CAPSET_VENUS` cannot attach BAR2 blobs yet (missing
/// `nvmm_hva_attach`), skip VirGL->Zink as well to avoid Haswell Zink glyph corruption
/// and `gpu_microvm` OOMs.
fn should_init_virgl(venus_ok: bool, venus_host_present: bool, force_virgl_zink: bool) -> bool {
    if force_virgl_zink {
        return true;
    }
    !venus_ok && !venus_host_present
}

/// Cap total GPU resource allocation to `MAX_VENUS_RESOURCE_BYTES` (512 MiB) when backed by
/// `gpu_microvm` Venus so heavy guest compositors (Chrome/Skia) cannot OOM-kill `gpu_microvm`.
fn resource_budget_for_mode(venus_enabled: bool) -> usize {
    if venus_enabled {
        MAX_VENUS_RESOURCE_BYTES
    } else {
        MAX_TOTAL_RESOURCE_BYTES
    }
}

impl<B: HypervisorBackend + 'static> VirtioGpuDevice<B> {
    /// Create a 2D-only VirtIO GPU device (synchronous, no background worker).
    pub fn new(display_width: u32, display_height: u32) -> anyhow::Result<Self> {
        Self::new_internal(display_width, display_height, false, false, None, None)
    }

    /// Create a VirtIO GPU device that attempts to initialize native Venus (`libvenus_transport.so`,
    /// `CAPSET_VENUS`) first, and only initializes VirGL (`libvirglrenderer.so`) when Venus is
    /// unavailable or `RENKU_VIRGL_ZINK=1` is explicitly set (avoiding double-virtualized
    /// VirGL->Zink->Venus glyph corruption and microVM OOM).
    pub fn new_with_virgl(display_width: u32, display_height: u32) -> anyhow::Result<Self> {
        let mut dev = Self::new_internal(display_width, display_height, false, false, None, None)?;
        let (tx, rx) = mpsc::channel::<(bool, bool)>();
        let state = Arc::clone(&dev.state);
        let wake = Arc::clone(&dev.wake);
        let stop = Arc::clone(&dev.stop);
        let force_virgl_zink = std::env::var("RENKU_VIRGL_ZINK").is_ok_and(|v| v == "1");
        let handle = thread::Builder::new()
            .name("vmm-virtio-gpu".into())
            .spawn(move || {
                let mut venus: Option<Box<dyn VenusBackend>> = match DynVenusBackend::try_connect() {
                    Ok(b) => Some(b),
                    Err(e) => {
                        log::info!("VirtIO-GPU: CAPSET_VENUS disabled ({e})");
                        None
                    }
                };
                let venus_host_present = std::env::var("RENKU_VENUS_SOCKET")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .is_some_and(|s| std::path::Path::new(&s).exists())
                    || ["/var/run/venus/renku-venus.sock", "/tmp/renku-venus.sock"]
                        .iter()
                        .any(|p| std::path::Path::new(p).exists());
                let mut virgl: Option<Box<dyn VirglBackend>> =
                    if should_init_virgl(venus.is_some(), venus_host_present, force_virgl_zink) {
                        match DynVirglBackend::try_load_and_init() {
                            Ok(b) => Some(Box::new(b)),
                            Err(e) => {
                                log::info!("VirtIO-GPU: 3D VirGL disabled ({e})");
                                None
                            }
                        }
                    } else {
                        log::info!(
                            "VirtIO-GPU: native CAPSET_VENUS active; skipping double-virtualized VirGL->Zink (set RENKU_VIRGL_ZINK=1 to override)"
                        );
                        None
                    };
                let _ = tx.send((virgl.is_some(), venus.is_some()));
                Self::worker_loop(state, wake, stop, &mut virgl, &mut venus);
            })
            .map_err(|e| anyhow::anyhow!("Failed to spawn VirtIO-GPU worker thread: {e}"))?;

        let (virgl_ok, venus_ok) = rx.recv().unwrap_or((false, false));
        {
            let mut guard = dev.state.lock().expect("Poisoned gpu lock");
            guard.virgl_enabled = virgl_ok;
            guard.venus_enabled = venus_ok;
            guard.resource_budget_bytes = resource_budget_for_mode(venus_ok);
            if virgl_ok || venus_ok {
                guard.config.device_features |= 1u64 << VIRTIO_GPU_F_VIRGL;
            }
            if venus_ok {
                guard.config.device_features |=
                    (1u64 << VIRTIO_GPU_F_RESOURCE_BLOB) | (1u64 << VIRTIO_GPU_F_CONTEXT_INIT);
            }
            let num_capsets: u32 = (if virgl_ok { 2 } else { 0 }) + (if venus_ok { 1 } else { 0 });
            guard.config.config_space[12..16].copy_from_slice(&num_capsets.to_le_bytes());
        }
        dev.worker = Some(handle);
        Ok(dev)
    }

    /// Create a VirtIO GPU device backed by an injected `VirglBackend` (used in unit tests).
    pub fn new_with_backend(
        display_width: u32,
        display_height: u32,
        backend: Box<dyn VirglBackend>,
    ) -> anyhow::Result<Self> {
        Self::new_internal(display_width, display_height, true, false, Some(backend), None)
    }

    /// Create a VirtIO GPU device backed by an injected `VenusBackend` and optional
    /// `VirglBackend` (used in unit tests).
    pub fn new_with_venus_backend(
        display_width: u32,
        display_height: u32,
        virgl: Option<Box<dyn VirglBackend>>,
        venus: Box<dyn VenusBackend>,
    ) -> anyhow::Result<Self> {
        let virgl_en = virgl.is_some();
        Self::new_internal(display_width, display_height, virgl_en, true, virgl, Some(venus))
    }

    fn new_internal(
        display_width: u32,
        display_height: u32,
        virgl_enabled: bool,
        venus_enabled: bool,
        inline_virgl: Option<Box<dyn VirglBackend>>,
        inline_venus: Option<Box<dyn VenusBackend>>,
    ) -> anyhow::Result<Self> {
        let w = display_width.clamp(320, MAX_RESOURCE_DIM);
        let h = display_height.clamp(240, MAX_RESOURCE_DIM);
        let queues = vec![
            Queue::new(GPU_QUEUE_SIZE)
                .map_err(|e| anyhow::anyhow!("Failed to create gpu controlq: {e:?}"))?,
            Queue::new(GPU_QUEUE_SIZE)
                .map_err(|e| anyhow::anyhow!("Failed to create gpu cursorq: {e:?}"))?,
        ];

        let mut device_features = (1u64 << VIRTIO_F_VERSION_1) | (1u64 << VIRTIO_RING_F_EVENT_IDX);
        if virgl_enabled || venus_enabled {
            device_features |= 1u64 << VIRTIO_GPU_F_VIRGL;
        }
        if venus_enabled {
            device_features |=
                (1u64 << VIRTIO_GPU_F_RESOURCE_BLOB) | (1u64 << VIRTIO_GPU_F_CONTEXT_INIT);
        }

        // struct virtio_gpu_config { __le32 events_read; __le32 events_clear; __le32 num_scanouts; __le32 num_capsets; }
        let mut config_space = vec![0u8; 16];
        config_space[8..12].copy_from_slice(&1u32.to_le_bytes()); // num_scanouts = 1
        let num_capsets: u32 =
            (if virgl_enabled { 2 } else { 0 }) + (if venus_enabled { 1 } else { 0 });
        config_space[12..16].copy_from_slice(&num_capsets.to_le_bytes());

        let state = SharedState {
            config: VirtioConfig::new(device_features, queues, config_space),
            pic: None,
            msix: None,
            injector: None,
            irq_line: 0,
            level_trigger: false,
            guest_mem: None,
            display_width: w,
            display_height: h,
            resources: HashMap::new(),
            blobs: HashMap::new(),
            total_resource_bytes: 0,
            resource_budget_bytes: resource_budget_for_mode(venus_enabled),
            total_vram_bytes: 0,
            contexts: HashSet::new(),
            venus_contexts: HashSet::new(),
            scanout_resource_id: None,
            flush_cb: None,
            virgl_enabled,
            venus_enabled,
            blob_mapper: None,
            shm_bar2_base: VIRTIO_GPU_SHM_BAR2_GPA,
            shm_bar2_size: VIRTIO_GPU_SHM_BAR2_SIZE,
        };

        Ok(Self {
            state: Arc::new(Mutex::new(state)),
            wake: Arc::new((Mutex::new(GpuWakeState::default()), Condvar::new())),
            stop: Arc::new(AtomicBool::new(false)),
            worker: None,
            inline_virgl: Mutex::new(inline_virgl),
            inline_venus: Mutex::new(inline_venus),
        })
    }

    pub fn is_virgl_enabled(&self) -> bool {
        self.state.lock().expect("Poisoned gpu lock").virgl_enabled
    }

    pub fn is_venus_enabled(&self) -> bool {
        self.state.lock().expect("Poisoned gpu lock").venus_enabled
    }

    /// Attach a host-visible blob mapper and PCI BAR2 GPA window for `RESOURCE_MAP_BLOB`.
    pub fn set_blob_mapper(&mut self, mapper: Arc<dyn HostBlobMapper>, bar2_base: u64, bar2_size: u64) {
        let mut guard = self.state.lock().expect("Poisoned gpu lock");
        guard.blob_mapper = Some(mapper);
        guard.shm_bar2_base = bar2_base;
        guard.shm_bar2_size = bar2_size;
    }

    fn unmap_and_clear_all(
        guard: &mut SharedState<B>,
        virgl: &mut Option<Box<dyn VirglBackend>>,
        venus: &mut Option<Box<dyn VenusBackend>>,
    ) {
        // Always unmap guest EPT/NPT blob mappings BEFORE destroying host Venus blobs.
        let bar2_base = guard.shm_bar2_base;
        let mapper = guard.blob_mapper.clone();
        for (res_id, blob) in guard.blobs.drain() {
            if let (Some(off), Some(m)) = (blob.mapped_offset, mapper.as_ref())
                && let Some(gpa) = bar2_base.checked_add(off)
            {
                let _ = unsafe { m.unmap_blob(blob.host_ptr, gpa, blob.size as usize) };
            }
            if let Some(vn) = venus.as_deref_mut() {
                vn.blob_destroy(res_id);
            }
        }
        if let Some(vn) = venus.as_deref_mut() {
            for ctx_id in guard.venus_contexts.drain() {
                vn.ctx_destroy(ctx_id);
            }
        } else {
            guard.venus_contexts.clear();
        }
        if let Some(v) = virgl.as_deref_mut() {
            for &res_id in guard.resources.keys() {
                v.resource_unref(res_id);
            }
            for &ctx_id in &guard.contexts {
                v.context_destroy(ctx_id);
            }
        }
        guard.resources.clear();
        guard.total_resource_bytes = 0;
        guard.total_vram_bytes = 0;
        guard.contexts.clear();
        guard.scanout_resource_id = None;
    }

    fn worker_loop(
        state: Arc<Mutex<SharedState<B>>>,
        wake: Arc<(Mutex<GpuWakeState>, Condvar)>,
        stop: Arc<AtomicBool>,
        virgl: &mut Option<Box<dyn VirglBackend>>,
        venus: &mut Option<Box<dyn VenusBackend>>,
    ) {
        let (wake_lock, cvar) = &*wake;
        while !stop.load(Ordering::Acquire) {
            let (do_ctrl, do_cursor, do_reset) = {
                let mut guard = match wake_lock.lock() {
                    Ok(g) => g,
                    Err(_) => break,
                };
                while !stop.load(Ordering::Acquire)
                    && !guard.pending_ctrl
                    && !guard.pending_cursor
                    && !guard.pending_reset
                {
                    guard = match cvar.wait(guard) {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                }
                if stop.load(Ordering::Acquire) {
                    break;
                }
                let dr = guard.pending_reset;
                if dr {
                    guard.pending_ctrl = false;
                    guard.pending_cursor = false;
                    (false, false, true)
                } else {
                    let dc = guard.pending_ctrl;
                    let dcur = guard.pending_cursor;
                    guard.pending_ctrl = false;
                    guard.pending_cursor = false;
                    (dc, dcur, false)
                }
            };

            if do_reset {
                if let Ok(mut guard) = state.lock() {
                    Self::unmap_and_clear_all(&mut guard, virgl, venus);
                }
                if let Ok(mut w) = wake_lock.lock() {
                    w.pending_reset = false;
                    cvar.notify_all();
                }
            }
            if do_ctrl {
                Self::process_controlq_with(&state, virgl, venus);
            }
            if do_cursor {
                Self::process_cursorq_with(&state);
            }
        }
        // Unmap any remaining guest EPT/NPT blob mappings before `venus` is dropped.
        if let Ok(mut guard) = state.lock() {
            Self::unmap_and_clear_all(&mut guard, virgl, venus);
        }
        if let Ok(mut w) = wake_lock.lock() {
            w.pending_reset = false;
            cvar.notify_all();
        }
    }

    pub fn set_flush_callback(&mut self, cb: ScanoutFlushCallback) {
        self.state.lock().expect("Poisoned gpu lock").flush_cb = Some(cb);
    }

    pub fn set_memory(&mut self, mem: GuestMemoryMmap) {
        self.state.lock().expect("Poisoned gpu lock").guest_mem = Some(mem);
    }

    pub fn set_injector(&mut self, injector: VcpuInjector<B>, pic: Arc<Mutex<Pic<B>>>, line: u8) {
        let mut state = self.state.lock().expect("Poisoned gpu lock");
        state.injector = Some(injector);
        state.pic = Some(pic);
        state.irq_line = line;
    }

    pub fn set_level_trigger(&mut self, enabled: bool) {
        self.state.lock().expect("Poisoned gpu lock").level_trigger = enabled;
    }

    pub fn set_msix(&mut self, msix: Arc<MsixConfig>) {
        self.state.lock().expect("Poisoned gpu lock").msix = Some(msix);
    }

    #[cfg(test)]
    fn handle_ctrl_cmd(
        state: &mut SharedState<B>,
        mem: &GuestMemoryMmap,
        req: &[u8],
        virgl: Option<&mut (dyn VirglBackend + 'static)>,
    ) -> Vec<u8> {
        Self::handle_ctrl_cmd_with_venus(state, mem, req, virgl, None)
    }

    fn handle_ctrl_cmd_with_venus(
        state: &mut SharedState<B>,
        mem: &GuestMemoryMmap,
        req: &[u8],
        mut virgl: Option<&mut (dyn VirglBackend + 'static)>,
        mut venus: Option<&mut (dyn VenusBackend + 'static)>,
    ) -> Vec<u8> {
        if req.len() < CTRL_HDR_SIZE {
            return encode_ctrl_hdr(VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, 0, 0, 0).to_vec();
        }
        let cmd_type = read_u32_le(req, 0);
        let flags = read_u32_le(req, 4);
        let fence_id = read_u64_le(req, 8);
        let ctx_id = read_u32_le(req, 16);

        let resp = match cmd_type {
            VIRTIO_GPU_CMD_GET_DISPLAY_INFO => {
                // Header (24B) + 16 * virtio_gpu_display_one (24B each) = 408B
                let mut resp = vec![0u8; CTRL_HDR_SIZE + MAX_SCANOUTS * 24];
                resp[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
                    VIRTIO_GPU_RESP_OK_DISPLAY_INFO,
                    flags,
                    fence_id,
                    ctx_id,
                ));
                // Scanout 0: { r: { x=0, y=0, width, height }, enabled=1, flags=0 }
                let s0 = CTRL_HDR_SIZE;
                resp[s0 + 8..s0 + 12].copy_from_slice(&state.display_width.to_le_bytes());
                resp[s0 + 12..s0 + 16].copy_from_slice(&state.display_height.to_le_bytes());
                resp[s0 + 16..s0 + 20].copy_from_slice(&1u32.to_le_bytes()); // enabled
                resp
            }
            VIRTIO_GPU_CMD_RESOURCE_CREATE_2D => {
                if req.len() < CTRL_HDR_SIZE + 16 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let res_id = read_u32_le(req, CTRL_HDR_SIZE);
                let format = read_u32_le(req, CTRL_HDR_SIZE + 4);
                let width = read_u32_le(req, CTRL_HDR_SIZE + 8);
                let height = read_u32_le(req, CTRL_HDR_SIZE + 12);
                if res_id == 0
                    || state.resources.contains_key(&res_id)
                    || state.blobs.contains_key(&res_id)
                    || !is_supported_format(format)
                    || width == 0
                    || height == 0
                    || width > MAX_RESOURCE_DIM
                    || height > MAX_RESOURCE_DIM
                {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if state.resources.len() + state.blobs.len() >= MAX_RESOURCES {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let Some(byte_len) = (width as usize)
                    .checked_mul(height as usize)
                    .and_then(|px| px.checked_mul(4))
                else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                let Some(new_total_bytes) = state.total_resource_bytes.checked_add(byte_len) else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                if new_total_bytes > state.resource_budget_bytes {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if let Some(v) = virgl.as_deref_mut() {
                    let args = VirglResourceCreateArgs {
                        handle: res_id,
                        target: PIPE_TEXTURE_2D,
                        format,
                        bind: VIRGL_RES_BIND_SAMPLER_VIEW,
                        width,
                        height,
                        depth: 1,
                        array_size: 1,
                        last_level: 0,
                        nr_samples: 0,
                        flags: 0,
                    };
                    if v.resource_create(args).is_err() {
                        return encode_ctrl_hdr(
                            VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                            flags,
                            fence_id,
                            ctx_id,
                        )
                        .to_vec();
                    }
                }
                state.resources.insert(
                    res_id,
                    GpuResource2d {
                        width,
                        height,
                        format,
                        byte_size: byte_len,
                        pixels: if virgl.is_some() {
                            Vec::new()
                        } else {
                            vec![0u8; byte_len]
                        },
                        backing: Vec::new(),
                    },
                );
                state.total_resource_bytes = new_total_bytes;
                encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
            }
            VIRTIO_GPU_CMD_RESOURCE_UNREF => {
                if req.len() < CTRL_HDR_SIZE + 8 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let res_id = read_u32_le(req, CTRL_HDR_SIZE);
                if let Some(blob) = state.blobs.remove(&res_id) {
                    if let (Some(off), Some(m)) = (blob.mapped_offset, state.blob_mapper.as_ref())
                        && let Some(gpa) = state.shm_bar2_base.checked_add(off)
                    {
                        let _ = unsafe { m.unmap_blob(blob.host_ptr, gpa, blob.size as usize) };
                    }
                    if let Some(vn) = venus.as_deref_mut() {
                        vn.blob_destroy(res_id);
                    }
                    if blob.is_vram_shadow {
                        state.total_vram_bytes = state
                            .total_vram_bytes
                            .saturating_sub(blob.size as usize);
                    } else {
                        state.total_resource_bytes = state
                            .total_resource_bytes
                            .saturating_sub(blob.size as usize);
                    }
                } else if let Some(removed) = state.resources.remove(&res_id) {
                    if let Some(v) = virgl.as_deref_mut() {
                        v.resource_unref(res_id);
                    }
                    state.total_resource_bytes = state
                        .total_resource_bytes
                        .saturating_sub(removed.byte_size);
                } else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if state.scanout_resource_id == Some(res_id) {
                    state.scanout_resource_id = None;
                }
                encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
            }
            VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING => {
                if req.len() < CTRL_HDR_SIZE + 8 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let res_id = read_u32_le(req, CTRL_HDR_SIZE);
                let nr_entries = read_u32_le(req, CTRL_HDR_SIZE + 4) as usize;
                let needed = CTRL_HDR_SIZE + 8 + nr_entries.saturating_mul(16);
                if nr_entries > MAX_BACKING_ENTRIES || req.len() < needed {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let Some(res) = state.resources.get_mut(&res_id) else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                let mut entries = Vec::with_capacity(nr_entries);
                for i in 0..nr_entries {
                    let base = CTRL_HDR_SIZE + 8 + i * 16;
                    let addr = read_u64_le(req, base);
                    let length = read_u32_le(req, base + 8);
                    entries.push(BackingEntry { addr, length });
                }
                if let Some(v) = virgl.as_deref_mut() {
                    if !res.backing.is_empty() {
                        v.resource_detach_iov(res_id);
                    }
                    let Some(iovs) = backing_to_iovecs(mem, &entries) else {
                        return encode_ctrl_hdr(
                            VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                            flags,
                            fence_id,
                            ctx_id,
                        )
                        .to_vec();
                    };
                    if v.resource_attach_iov(res_id, &iovs).is_err() {
                        return encode_ctrl_hdr(
                            VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                            flags,
                            fence_id,
                            ctx_id,
                        )
                        .to_vec();
                    }
                }
                res.backing = entries;
                encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
            }
            VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING => {
                if req.len() < CTRL_HDR_SIZE + 8 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let res_id = read_u32_le(req, CTRL_HDR_SIZE);
                let Some(res) = state.resources.get_mut(&res_id) else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                if let Some(v) = virgl.as_deref_mut() {
                    v.resource_detach_iov(res_id);
                }
                res.backing.clear();
                encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
            }
            VIRTIO_GPU_CMD_SET_SCANOUT => {
                if req.len() < CTRL_HDR_SIZE + 24 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let scanout_id = read_u32_le(req, CTRL_HDR_SIZE + 16);
                let res_id = read_u32_le(req, CTRL_HDR_SIZE + 20);
                if scanout_id != 0 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_SCANOUT_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if res_id == 0 {
                    state.scanout_resource_id = None;
                    return encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id)
                        .to_vec();
                }
                if !state.resources.contains_key(&res_id) {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                state.scanout_resource_id = Some(res_id);
                encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
            }
            VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D => {
                if req.len() < CTRL_HDR_SIZE + 32 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let rx = read_u32_le(req, CTRL_HDR_SIZE);
                let ry = read_u32_le(req, CTRL_HDR_SIZE + 4);
                let rw = read_u32_le(req, CTRL_HDR_SIZE + 8);
                let rh = read_u32_le(req, CTRL_HDR_SIZE + 12);
                let offset = read_u64_le(req, CTRL_HDR_SIZE + 16);
                let res_id = read_u32_le(req, CTRL_HDR_SIZE + 24);
                let Some(res) = state.resources.get_mut(&res_id) else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                let _ = res.format;
                if rx.saturating_add(rw) > res.width || ry.saturating_add(rh) > res.height {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if let Some(v) = virgl.as_deref_mut() {
                    let bx = VirglBox {
                        x: rx,
                        y: ry,
                        z: 0,
                        w: rw,
                        h: rh,
                        d: 1,
                    };
                    if v.transfer_write_iov(res_id, 0, 0, 0, 0, bx, offset).is_err() {
                        return encode_ctrl_hdr(
                            VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                            flags,
                            fence_id,
                            ctx_id,
                        )
                        .to_vec();
                    }
                    encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
                } else {
                    let stride = (res.width as usize) * 4;
                    let row_bytes = (rw as usize) * 4;
                    for row in 0..(rh as usize) {
                        let dst_off = ((ry as usize) + row) * stride + (rx as usize) * 4;
                        let src_off = offset.saturating_add((row as u64) * (stride as u64));
                        if !read_from_backing(
                            mem,
                            &res.backing,
                            src_off,
                            &mut res.pixels[dst_off..dst_off + row_bytes],
                        ) {
                            return encode_ctrl_hdr(
                                VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                                flags,
                                fence_id,
                                ctx_id,
                            )
                            .to_vec();
                        }
                    }
                    encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
                }
            }
            VIRTIO_GPU_CMD_RESOURCE_FLUSH => {
                if req.len() < CTRL_HDR_SIZE + 24 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let rect = GpuRect {
                    x: read_u32_le(req, CTRL_HDR_SIZE),
                    y: read_u32_le(req, CTRL_HDR_SIZE + 4),
                    width: read_u32_le(req, CTRL_HDR_SIZE + 8),
                    height: read_u32_le(req, CTRL_HDR_SIZE + 12),
                };
                let res_id = read_u32_le(req, CTRL_HDR_SIZE + 16);
                let Some(res) = state.resources.get(&res_id) else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                if state.scanout_resource_id == Some(res_id)
                    && !res.pixels.is_empty()
                    && let Some(cb) = state.flush_cb.as_ref()
                {
                    cb(res.width, res.height, rect, &res.pixels);
                }
                encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
            }
            VIRTIO_GPU_CMD_GET_CAPSET_INFO => {
                if req.len() < CTRL_HDR_SIZE + 8 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let mut capsets: Vec<u32> = Vec::with_capacity(3);
                if virgl.is_some() {
                    capsets.push(VIRGL_CAPSET_VIRGL);
                    capsets.push(VIRGL_CAPSET_VIRGL2);
                }
                if venus.is_some() {
                    capsets.push(VIRTIO_GPU_CAPSET_VENUS);
                }
                if capsets.is_empty() {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_UNSPEC,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let idx = read_u32_le(req, CTRL_HDR_SIZE) as usize;
                let Some(&capset_id) = capsets.get(idx) else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                let (max_ver, max_size) = if capset_id == VIRTIO_GPU_CAPSET_VENUS {
                    venus
                        .as_deref_mut()
                        .map_or((0, 0), |vn| vn.get_capset_info())
                } else {
                    virgl
                        .as_deref_mut()
                        .map_or((0, 0), |v| v.get_capset_info(capset_id))
                };
                let mut resp = vec![0u8; CTRL_HDR_SIZE + 16];
                resp[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
                    VIRTIO_GPU_RESP_OK_CAPSET_INFO,
                    flags,
                    fence_id,
                    ctx_id,
                ));
                resp[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&capset_id.to_le_bytes());
                resp[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8].copy_from_slice(&max_ver.to_le_bytes());
                resp[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 12]
                    .copy_from_slice(&max_size.to_le_bytes());
                resp
            }
            VIRTIO_GPU_CMD_GET_CAPSET => {
                if req.len() < CTRL_HDR_SIZE + 8 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let capset_id = read_u32_le(req, CTRL_HDR_SIZE);
                let capset_ver = read_u32_le(req, CTRL_HDR_SIZE + 4);
                let max_size = match capset_id {
                    VIRGL_CAPSET_VIRGL | VIRGL_CAPSET_VIRGL2 => {
                        let Some(v) = virgl.as_deref_mut() else {
                            return encode_ctrl_hdr(
                                VIRTIO_GPU_RESP_ERR_UNSPEC,
                                flags,
                                fence_id,
                                ctx_id,
                            )
                            .to_vec();
                        };
                        v.get_capset_info(capset_id).1
                    }
                    VIRTIO_GPU_CAPSET_VENUS => {
                        let Some(vn) = venus.as_deref_mut() else {
                            return encode_ctrl_hdr(
                                VIRTIO_GPU_RESP_ERR_UNSPEC,
                                flags,
                                fence_id,
                                ctx_id,
                            )
                            .to_vec();
                        };
                        vn.get_capset_info().1
                    }
                    _ => {
                        return encode_ctrl_hdr(
                            VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                            flags,
                            fence_id,
                            ctx_id,
                        )
                        .to_vec();
                    }
                };
                let cap_len = max_size as usize;
                if cap_len > MAX_CAPSET_BYTES {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let mut resp = vec![0u8; CTRL_HDR_SIZE + cap_len];
                resp[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
                    VIRTIO_GPU_RESP_OK_CAPSET,
                    flags,
                    fence_id,
                    ctx_id,
                ));
                if cap_len > 0 {
                    if capset_id == VIRTIO_GPU_CAPSET_VENUS {
                        if let Some(vn) = venus.as_deref_mut() {
                            vn.fill_caps(capset_ver, &mut resp[CTRL_HDR_SIZE..]);
                        }
                    } else if let Some(v) = virgl.as_deref_mut() {
                        v.fill_caps(capset_id, capset_ver, &mut resp[CTRL_HDR_SIZE..]);
                    }
                }
                resp
            }
            VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB => {
                // hdr(24) + res_id(4) + blob_mem(4) + blob_flags(4) + nr_entries(4) + blob_id(8) + size(8) = 56
                if req.len() < CTRL_HDR_SIZE + 32 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let Some(vn) = venus.as_deref_mut() else {
                    return encode_ctrl_hdr(VIRTIO_GPU_RESP_ERR_UNSPEC, flags, fence_id, ctx_id)
                        .to_vec();
                };
                let res_id = read_u32_le(req, CTRL_HDR_SIZE);
                let blob_mem = read_u32_le(req, CTRL_HDR_SIZE + 4);
                let blob_flags = read_u32_le(req, CTRL_HDR_SIZE + 8);
                let blob_id = read_u64_le(req, CTRL_HDR_SIZE + 16);
                let size = read_u64_le(req, CTRL_HDR_SIZE + 24);
                if res_id == 0
                    || state.resources.contains_key(&res_id)
                    || state.blobs.contains_key(&res_id)
                {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let is_ctx0_guest_blob = ctx_id == 0 && blob_mem == 1 && blob_id == 0;
                if !is_ctx0_guest_blob && !state.venus_contexts.contains(&ctx_id) {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if size == 0 || size > MAX_BLOB_SIZE || !size.is_multiple_of(BLOB_PAGE_SIZE) {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if state.resources.len() + state.blobs.len() >= MAX_RESOURCES {
                    log::warn!(
                        "VirtIO-GPU CREATE_BLOB OOM (count): res_id={res_id} ctx={ctx_id} mem={blob_mem} size={size} count={}",
                        state.resources.len() + state.blobs.len()
                    );
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let Ok(size_usize) = usize::try_from(size) else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                let is_vram_shadow = (venus_blob_create_flags(blob_mem, blob_flags, blob_id)
                    & VENUS_BLOB_FLAG_HOST_SHADOW)
                    != 0;
                let (cur_bytes, budget_bytes) = if is_vram_shadow {
                    (state.total_vram_bytes, vn.vram_budget_bytes())
                } else {
                    (state.total_resource_bytes, state.resource_budget_bytes)
                };
                let Some(new_total) = cur_bytes.checked_add(size_usize) else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                if new_total > budget_bytes {
                    log::warn!(
                        "VirtIO-GPU CREATE_BLOB OOM ({} budget): res_id={res_id} ctx={ctx_id} mem={blob_mem} size={size} total={new_total} budget={budget_bytes}",
                        if is_vram_shadow { "vram" } else { "host" }
                    );
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let mapping = match vn.blob_create(
                    ctx_id, res_id, blob_mem, blob_flags, blob_id, size,
                ) {
                    Ok(m) => m,
                    Err(rc) => {
                        log::warn!(
                            "VirtIO-GPU CREATE_BLOB OOM (venus rc={rc}): res_id={res_id} ctx={ctx_id} mem={blob_mem} flags={blob_flags:#x} bid={blob_id} size={size} host_total={} vram_total={}",
                            state.total_resource_bytes,
                            state.total_vram_bytes
                        );
                        return encode_ctrl_hdr(
                            VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                            flags,
                            fence_id,
                            ctx_id,
                        )
                        .to_vec();
                    }
                };
                state.blobs.insert(
                    res_id,
                    GpuBlobResource {
                        ctx_id,
                        size,
                        host_ptr: mapping.host_ptr,
                        map_info: mapping.map_info,
                        mapped_offset: None,
                        is_vram_shadow,
                    },
                );
                if is_vram_shadow {
                    state.total_vram_bytes = new_total;
                } else {
                    state.total_resource_bytes = new_total;
                }
                encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
            }
            VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB => {
                // hdr(24) + res_id(4) + padding(4) + offset(8) = 40
                if req.len() < CTRL_HDR_SIZE + 16 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let res_id = read_u32_le(req, CTRL_HDR_SIZE);
                let offset = read_u64_le(req, CTRL_HDR_SIZE + 8);
                let Some(mapper) = state.blob_mapper.clone() else {
                    return encode_ctrl_hdr(VIRTIO_GPU_RESP_ERR_UNSPEC, flags, fence_id, ctx_id)
                        .to_vec();
                };
                let Some((blob_size, host_ptr, map_info, already_mapped)) = state
                    .blobs
                    .get(&res_id)
                    .map(|b| (b.size, b.host_ptr, b.map_info, b.mapped_offset.is_some()))
                else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                if already_mapped
                    || host_ptr == 0
                    || !(host_ptr as u64).is_multiple_of(BLOB_PAGE_SIZE)
                    || !offset.is_multiple_of(BLOB_PAGE_SIZE)
                    || !blob_size.is_multiple_of(BLOB_PAGE_SIZE)
                {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let Some(end_off) = offset.checked_add(blob_size) else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                if end_off > state.shm_bar2_size {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let overlaps = state.blobs.values().any(|other| {
                    if let Some(o_start) = other.mapped_offset {
                        let o_end = o_start.saturating_add(other.size);
                        offset < o_end && o_start < end_off
                    } else {
                        false
                    }
                });
                if overlaps {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let Some(gpa) = state.shm_bar2_base.checked_add(offset) else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                if unsafe { mapper.map_blob(host_ptr, gpa, blob_size as usize) }.is_err() {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if let Some(b) = state.blobs.get_mut(&res_id) {
                    b.mapped_offset = Some(offset);
                }
                let mut resp = vec![0u8; CTRL_HDR_SIZE + 8];
                resp[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
                    VIRTIO_GPU_RESP_OK_MAP_INFO,
                    flags,
                    fence_id,
                    ctx_id,
                ));
                resp[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&map_info.to_le_bytes());
                resp
            }
            VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB => {
                if req.len() < CTRL_HDR_SIZE + 8 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let res_id = read_u32_le(req, CTRL_HDR_SIZE);
                let Some(blob) = state.blobs.get_mut(&res_id) else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                let Some(off) = blob.mapped_offset.take() else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                if let (Some(m), Some(gpa)) = (
                    state.blob_mapper.as_ref(),
                    state.shm_bar2_base.checked_add(off),
                ) {
                    let _ = unsafe { m.unmap_blob(blob.host_ptr, gpa, blob.size as usize) };
                }
                encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
            }
            VIRTIO_GPU_CMD_SET_SCANOUT_BLOB => {
                // hdr(24) + rect(16) + scanout_id(4) + res_id(4) + width(4) + height(4) + format(4) + pad(4) + strides(16) + offsets(16) = 96
                if req.len() < CTRL_HDR_SIZE + 72 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let scanout_id = read_u32_le(req, CTRL_HDR_SIZE + 16);
                let res_id = read_u32_le(req, CTRL_HDR_SIZE + 20);
                if scanout_id != 0 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_SCANOUT_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if res_id == 0 {
                    state.scanout_resource_id = None;
                } else if state.blobs.contains_key(&res_id) || state.resources.contains_key(&res_id) {
                    state.scanout_resource_id = Some(res_id);
                } else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
            }
            VIRTIO_GPU_CMD_CTX_CREATE => {
                if req.len() < CTRL_HDR_SIZE + 72 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if ctx_id == 0
                    || state.contexts.contains(&ctx_id)
                    || state.venus_contexts.contains(&ctx_id)
                {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if state.contexts.len() + state.venus_contexts.len() >= MAX_CONTEXTS {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let nlen = (read_u32_le(req, CTRL_HDR_SIZE) as usize).min(64);
                let context_init = read_u32_le(req, CTRL_HDR_SIZE + 4);
                let capset_id = context_init & 0xFF;
                let name = &req[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 8 + nlen];
                if capset_id == VIRTIO_GPU_CAPSET_VENUS {
                    let Some(vn) = venus.as_deref_mut() else {
                        return encode_ctrl_hdr(
                            VIRTIO_GPU_RESP_ERR_UNSPEC,
                            flags,
                            fence_id,
                            ctx_id,
                        )
                        .to_vec();
                    };
                    if vn.ctx_create(ctx_id, name).is_err() {
                        encode_ctrl_hdr(
                            VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID,
                            flags,
                            fence_id,
                            ctx_id,
                        )
                        .to_vec()
                    } else {
                        state.venus_contexts.insert(ctx_id);
                        encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
                    }
                } else {
                    let Some(v) = virgl.as_deref_mut() else {
                        return encode_ctrl_hdr(
                            VIRTIO_GPU_RESP_ERR_UNSPEC,
                            flags,
                            fence_id,
                            ctx_id,
                        )
                        .to_vec();
                    };
                    if v.context_create(ctx_id, name).is_err() {
                        encode_ctrl_hdr(
                            VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID,
                            flags,
                            fence_id,
                            ctx_id,
                        )
                        .to_vec()
                    } else {
                        state.contexts.insert(ctx_id);
                        encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
                    }
                }
            }
            VIRTIO_GPU_CMD_CTX_DESTROY => {
                if state.venus_contexts.remove(&ctx_id) {
                    // Unmap and destroy any blobs still owned by this Venus context BEFORE
                    // destroying the host context so no dangling EPT/NPT mappings remain.
                    let owned_res_ids: Vec<u32> = state
                        .blobs
                        .iter()
                        .filter_map(|(&rid, b)| (b.ctx_id == ctx_id).then_some(rid))
                        .collect();
                    for rid in owned_res_ids {
                        if let Some(blob) = state.blobs.remove(&rid) {
                            if let (Some(off), Some(m)) =
                                (blob.mapped_offset, state.blob_mapper.as_ref())
                                && let Some(gpa) = state.shm_bar2_base.checked_add(off)
                            {
                                let _ =
                                    unsafe { m.unmap_blob(blob.host_ptr, gpa, blob.size as usize) };
                            }
                            if let Some(vn) = venus.as_deref_mut() {
                                vn.blob_destroy(rid);
                            }
                            if blob.is_vram_shadow {
                                state.total_vram_bytes = state
                                    .total_vram_bytes
                                    .saturating_sub(blob.size as usize);
                            } else {
                                state.total_resource_bytes = state
                                    .total_resource_bytes
                                    .saturating_sub(blob.size as usize);
                            }
                            if state.scanout_resource_id == Some(rid) {
                                state.scanout_resource_id = None;
                            }
                        }
                    }
                    if let Some(vn) = venus.as_deref_mut() {
                        vn.ctx_destroy(ctx_id);
                    }
                    encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
                } else if let Some(v) = virgl.as_deref_mut() {
                    if !state.contexts.remove(&ctx_id) {
                        return encode_ctrl_hdr(
                            VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID,
                            flags,
                            fence_id,
                            ctx_id,
                        )
                        .to_vec();
                    }
                    v.context_destroy(ctx_id);
                    encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
                } else {
                    encode_ctrl_hdr(VIRTIO_GPU_RESP_ERR_UNSPEC, flags, fence_id, ctx_id).to_vec()
                }
            }
            VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE => {
                if req.len() < CTRL_HDR_SIZE + 8 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let res_id = read_u32_le(req, CTRL_HDR_SIZE);
                if state.venus_contexts.contains(&ctx_id) {
                    if state.blobs.contains_key(&res_id) {
                        if let Some(vn) = venus.as_deref_mut()
                            && vn.blob_attach(ctx_id, res_id).is_err()
                        {
                            return encode_ctrl_hdr(
                                VIRTIO_GPU_RESP_ERR_UNSPEC,
                                flags,
                                fence_id,
                                ctx_id,
                            )
                            .to_vec();
                        }
                        return encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id)
                            .to_vec();
                    }
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let Some(v) = virgl.as_deref_mut() else {
                    return encode_ctrl_hdr(VIRTIO_GPU_RESP_ERR_UNSPEC, flags, fence_id, ctx_id)
                        .to_vec();
                };
                if !state.contexts.contains(&ctx_id) {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if !state.resources.contains_key(&res_id) {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                v.ctx_attach_resource(ctx_id, res_id);
                encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
            }
            VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE => {
                if req.len() < CTRL_HDR_SIZE + 8 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let res_id = read_u32_le(req, CTRL_HDR_SIZE);
                if state.venus_contexts.contains(&ctx_id) {
                    if state.blobs.contains_key(&res_id) {
                        if let Some(vn) = venus.as_deref_mut() {
                            vn.blob_detach(ctx_id, res_id);
                        }
                        return encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id)
                            .to_vec();
                    }
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let Some(v) = virgl.as_deref_mut() else {
                    return encode_ctrl_hdr(VIRTIO_GPU_RESP_ERR_UNSPEC, flags, fence_id, ctx_id)
                        .to_vec();
                };
                if !state.contexts.contains(&ctx_id) {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if !state.resources.contains_key(&res_id) {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                v.ctx_detach_resource(ctx_id, res_id);
                encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
            }
            VIRTIO_GPU_CMD_RESOURCE_CREATE_3D => {
                if req.len() < CTRL_HDR_SIZE + 48 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let Some(v) = virgl.as_deref_mut() else {
                    return encode_ctrl_hdr(VIRTIO_GPU_RESP_ERR_UNSPEC, flags, fence_id, ctx_id)
                        .to_vec();
                };
                let res_id = read_u32_le(req, CTRL_HDR_SIZE);
                if res_id == 0
                    || state.resources.contains_key(&res_id)
                    || state.blobs.contains_key(&res_id)
                {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if state.resources.len() + state.blobs.len() >= MAX_RESOURCES {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let args = VirglResourceCreateArgs {
                    handle: res_id,
                    target: read_u32_le(req, CTRL_HDR_SIZE + 4),
                    format: read_u32_le(req, CTRL_HDR_SIZE + 8),
                    bind: read_u32_le(req, CTRL_HDR_SIZE + 12),
                    width: read_u32_le(req, CTRL_HDR_SIZE + 16),
                    height: read_u32_le(req, CTRL_HDR_SIZE + 20),
                    depth: read_u32_le(req, CTRL_HDR_SIZE + 24),
                    array_size: read_u32_le(req, CTRL_HDR_SIZE + 28),
                    last_level: read_u32_le(req, CTRL_HDR_SIZE + 32),
                    nr_samples: read_u32_le(req, CTRL_HDR_SIZE + 36),
                    flags: read_u32_le(req, CTRL_HDR_SIZE + 40),
                };
                // Target 0 (PIPE_BUFFER) uses width as byte length (up to 256 MiB); textures are capped at MAX_RESOURCE_DIM.
                let valid_dims = if args.target == 0 {
                    args.width > 0
                        && args.width <= 256 * 1024 * 1024
                        && args.height <= 1
                        && args.depth <= 1
                } else {
                    args.width > 0
                        && args.height > 0
                        && args.width <= MAX_RESOURCE_DIM
                        && args.height <= MAX_RESOURCE_DIM
                        && args.depth <= MAX_RESOURCE_DEPTH
                };
                if !valid_dims
                    || args.array_size > MAX_RESOURCE_ARRAY
                    || args.last_level > MAX_RESOURCE_LEVELS
                    || args.nr_samples > MAX_RESOURCE_SAMPLES
                {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let Some(byte_len) = estimate_3d_resource_bytes(&args) else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                let Some(new_total_bytes) = state.total_resource_bytes.checked_add(byte_len) else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                if new_total_bytes > state.resource_budget_bytes {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if v.resource_create(args).is_err() {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                state.resources.insert(
                    res_id,
                    GpuResource2d {
                        width: args.width,
                        height: args.height,
                        format: args.format,
                        byte_size: byte_len,
                        pixels: Vec::new(),
                        backing: Vec::new(),
                    },
                );
                state.total_resource_bytes = new_total_bytes;
                encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
            }
            VIRTIO_GPU_CMD_TRANSFER_TO_HOST_3D | VIRTIO_GPU_CMD_TRANSFER_FROM_HOST_3D => {
                if req.len() < CTRL_HDR_SIZE + 48 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let Some(v) = virgl.as_deref_mut() else {
                    return encode_ctrl_hdr(VIRTIO_GPU_RESP_ERR_UNSPEC, flags, fence_id, ctx_id)
                        .to_vec();
                };
                let bx = VirglBox {
                    x: read_u32_le(req, CTRL_HDR_SIZE),
                    y: read_u32_le(req, CTRL_HDR_SIZE + 4),
                    z: read_u32_le(req, CTRL_HDR_SIZE + 8),
                    w: read_u32_le(req, CTRL_HDR_SIZE + 12),
                    h: read_u32_le(req, CTRL_HDR_SIZE + 16),
                    d: read_u32_le(req, CTRL_HDR_SIZE + 20),
                };
                let offset = read_u64_le(req, CTRL_HDR_SIZE + 24);
                let res_id = read_u32_le(req, CTRL_HDR_SIZE + 32);
                if !state.resources.contains_key(&res_id) {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let level = read_u32_le(req, CTRL_HDR_SIZE + 36);
                let stride = read_u32_le(req, CTRL_HDR_SIZE + 40);
                let layer_stride = read_u32_le(req, CTRL_HDR_SIZE + 44);
                let rc = if cmd_type == VIRTIO_GPU_CMD_TRANSFER_TO_HOST_3D {
                    v.transfer_write_iov(res_id, ctx_id, level, stride, layer_stride, bx, offset)
                } else {
                    v.transfer_read_iov(res_id, ctx_id, level, stride, layer_stride, bx, offset)
                };
                if rc.is_err() {
                    encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec()
                } else {
                    encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
                }
            }
            VIRTIO_GPU_CMD_SUBMIT_3D => {
                if req.len() < CTRL_HDR_SIZE + 8 {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let size = read_u32_le(req, CTRL_HDR_SIZE) as usize;
                let payload_off = CTRL_HDR_SIZE + 8;
                let Some(payload_end) = payload_off.checked_add(size) else {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                };
                if !size.is_multiple_of(4) || req.len() < payload_end {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                if state.venus_contexts.contains(&ctx_id) {
                    let Some(vn) = venus else {
                        return encode_ctrl_hdr(
                            VIRTIO_GPU_RESP_ERR_UNSPEC,
                            flags,
                            fence_id,
                            ctx_id,
                        )
                        .to_vec();
                    };
                    let wait_reply = (flags & VIRTIO_GPU_FLAG_FENCE) != 0;
                    if vn
                        .submit_cs(ctx_id, &req[payload_off..payload_end], wait_reply)
                        .is_err()
                    {
                        return encode_ctrl_hdr(
                            VIRTIO_GPU_RESP_ERR_UNSPEC,
                            flags,
                            fence_id,
                            ctx_id,
                        )
                        .to_vec();
                    }
                    return encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id)
                        .to_vec();
                }
                let Some(v) = virgl.as_deref_mut() else {
                    return encode_ctrl_hdr(VIRTIO_GPU_RESP_ERR_UNSPEC, flags, fence_id, ctx_id)
                        .to_vec();
                };
                if !state.contexts.contains(&ctx_id) {
                    return encode_ctrl_hdr(
                        VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID,
                        flags,
                        fence_id,
                        ctx_id,
                    )
                    .to_vec();
                }
                let mut words = Vec::with_capacity(size / 4);
                for chunk in req[payload_off..payload_end].as_chunks::<4>().0 {
                    words.push(u32::from_le_bytes(*chunk));
                }
                if v.submit_cmd(ctx_id, &mut words).is_err() {
                    encode_ctrl_hdr(VIRTIO_GPU_RESP_ERR_UNSPEC, flags, fence_id, ctx_id).to_vec()
                } else {
                    encode_ctrl_hdr(VIRTIO_GPU_RESP_OK_NODATA, flags, fence_id, ctx_id).to_vec()
                }
            }
            _ => encode_ctrl_hdr(VIRTIO_GPU_RESP_ERR_UNSPEC, flags, fence_id, ctx_id).to_vec(),
        };

        if (flags & VIRTIO_GPU_FLAG_FENCE) != 0
            && !state.venus_contexts.contains(&ctx_id)
            && let Some(v) = virgl
        {
            let _ = v.create_fence(fence_id as u32, ctx_id);
            v.poll();
        }
        resp
    }

    fn process_controlq_with(
        state: &Arc<Mutex<SharedState<B>>>,
        virgl: &mut Option<Box<dyn VirglBackend>>,
        venus: &mut Option<Box<dyn VenusBackend>>,
    ) {
        let mut guard = state.lock().expect("Poisoned gpu lock");
        let Some(mem) = guard.guest_mem.clone() else {
            return;
        };
        let budget = guard
            .config
            .queues
            .get(GPU_CONTROL_Q)
            .map(|q| usize::from(q.size()).max(1))
            .unwrap_or(0);
        let mut completed = false;
        let mut processed = 0usize;
        if let Some(q) = guard.config.queues.get_mut(GPU_CONTROL_Q) {
            let _ = q.disable_notification(&mem);
        }
        loop {
            while processed < budget {
                let Some((head, req, writable, truncated)) =
                    guard.config.queues.get_mut(GPU_CONTROL_Q).and_then(|q| {
                        let mut chain = q.pop_descriptor_chain(&mem)?;
                        let head = chain.head_index();
                        let (req, writable, truncated) = read_chain(&mut chain, &mem);
                        Some((head, req, writable, truncated))
                    })
                else {
                    break;
                };
                let resp = if truncated {
                    encode_ctrl_hdr(VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, 0, 0, 0).to_vec()
                } else {
                    Self::handle_ctrl_cmd_with_venus(
                        &mut guard,
                        &mem,
                        &req,
                        virgl.as_deref_mut(),
                        venus.as_deref_mut(),
                    )
                };
                let written = write_writable(&mem, &writable, &resp);
                if let Some(q) = guard.config.queues.get_mut(GPU_CONTROL_Q) {
                    let _ = q.add_used(&mem, head, written);
                }
                completed = true;
                processed += 1;
            }
            let more = guard
                .config
                .queues
                .get_mut(GPU_CONTROL_Q)
                .is_some_and(|q| q.enable_notification(&mem).unwrap_or(false));
            if !more || processed >= budget {
                break;
            }
            if let Some(q) = guard.config.queues.get_mut(GPU_CONTROL_Q) {
                let _ = q.disable_notification(&mem);
            }
        }
        if completed {
            let need_irq = guard
                .config
                .queues
                .get_mut(GPU_CONTROL_Q)
                .is_none_or(|q| q.needs_notification(&mem).unwrap_or(true));
            if need_irq {
                let pic = guard.pic.clone();
                let msix = guard.msix.clone();
                let irq_line = guard.irq_line;
                let use_level = guard.level_trigger;
                signal_virtio_queue_interrupt(
                    &mut guard.config,
                    msix.as_ref(),
                    GPU_CONTROL_Q,
                    pic.as_ref(),
                    irq_line,
                    use_level,
                );
                if let Some(inj) = guard.injector.as_ref() {
                    let _ = inj.kick();
                }
            }
        }
    }

    fn process_cursorq_with(state: &Arc<Mutex<SharedState<B>>>) {
        let mut guard = state.lock().expect("Poisoned gpu lock");
        let Some(mem) = guard.guest_mem.clone() else {
            return;
        };
        let budget = guard
            .config
            .queues
            .get(GPU_CURSOR_Q)
            .map(|q| usize::from(q.size()).max(1))
            .unwrap_or(0);
        let mut completed = false;
        let mut processed = 0usize;
        if let Some(q) = guard.config.queues.get_mut(GPU_CURSOR_Q) {
            let _ = q.disable_notification(&mem);
        }
        loop {
            while processed < budget {
                let Some(head) = guard.config.queues.get_mut(GPU_CURSOR_Q).and_then(|q| {
                    let chain = q.pop_descriptor_chain(&mem)?;
                    Some(chain.head_index())
                }) else {
                    break;
                };
                if let Some(q) = guard.config.queues.get_mut(GPU_CURSOR_Q) {
                    let _ = q.add_used(&mem, head, 0);
                }
                completed = true;
                processed += 1;
            }
            let more = guard
                .config
                .queues
                .get_mut(GPU_CURSOR_Q)
                .is_some_and(|q| q.enable_notification(&mem).unwrap_or(false));
            if !more || processed >= budget {
                break;
            }
            if let Some(q) = guard.config.queues.get_mut(GPU_CURSOR_Q) {
                let _ = q.disable_notification(&mem);
            }
        }
        if completed {
            let need_irq = guard
                .config
                .queues
                .get_mut(GPU_CURSOR_Q)
                .is_none_or(|q| q.needs_notification(&mem).unwrap_or(true));
            if need_irq {
                let pic = guard.pic.clone();
                let msix = guard.msix.clone();
                let irq_line = guard.irq_line;
                let use_level = guard.level_trigger;
                signal_virtio_queue_interrupt(
                    &mut guard.config,
                    msix.as_ref(),
                    GPU_CURSOR_Q,
                    pic.as_ref(),
                    irq_line,
                    use_level,
                );
                if let Some(inj) = guard.injector.as_ref() {
                    let _ = inj.kick();
                }
            }
        }
    }
}

impl<B: HypervisorBackend + 'static> Drop for VirtioGpuDevice<B> {
    fn drop(&mut self) {
        let (wake_lock, cvar) = &*self.wake;
        if let Ok(_guard) = wake_lock.lock() {
            self.stop.store(true, Ordering::Release);
            cvar.notify_all();
        } else {
            self.stop.store(true, Ordering::Release);
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        } else if let (Ok(mut guard), Ok(mut iv), Ok(mut ivn)) = (
            self.state.lock(),
            self.inline_virgl.lock(),
            self.inline_venus.lock(),
        ) {
            Self::unmap_and_clear_all(&mut guard, &mut iv, &mut ivn);
        }
    }
}

impl<B: HypervisorBackend + 'static> VirtioDeviceType for VirtioGpuDevice<B> {
    fn device_type(&self) -> u32 {
        DeviceType::Gpu as u32
    }
}

impl<B: HypervisorBackend + 'static> VirtioConfigAccess for VirtioGpuDevice<B> {
    fn with_config<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&mut VirtioConfig<Queue>) -> R,
    {
        let mut guard = self.state.lock().expect("Poisoned gpu lock");
        f(&mut guard.config)
    }
}

impl<B: HypervisorBackend + 'static> VirtioDeviceActions for VirtioGpuDevice<B> {
    type E = anyhow::Error;

    fn activate(&mut self) -> anyhow::Result<()> {
        log::debug!("VirtIO-GPU 2D activated (Modern PCI 1.0)");
        Ok(())
    }

    fn reset(&mut self) -> anyhow::Result<()> {
        if self.worker.is_some() {
            let (wake_lock, cvar) = &*self.wake;
            let mut wake = wake_lock.lock().expect("Poisoned gpu wake lock");
            wake.pending_ctrl = false;
            wake.pending_cursor = false;
            wake.pending_reset = true;
            cvar.notify_all();
            while wake.pending_reset && !self.stop.load(Ordering::Acquire) {
                wake = cvar.wait(wake).expect("Poisoned gpu wake lock");
            }
        } else {
            let mut guard = self.state.lock().expect("Poisoned gpu lock");
            let mut iv = self.inline_virgl.lock().expect("Poisoned inline virgl lock");
            let mut ivn = self.inline_venus.lock().expect("Poisoned inline venus lock");
            Self::unmap_and_clear_all(&mut guard, &mut iv, &mut ivn);
        }
        Ok(())
    }
}

impl<B: HypervisorBackend + 'static> Borrow<VirtioConfig<Queue>> for VirtioGpuDevice<B> {
    fn borrow(&self) -> &VirtioConfig<Queue> {
        unreachable!("VirtioPciModernDevice uses VirtioConfigAccess")
    }
}

impl<B: HypervisorBackend + 'static> BorrowMut<VirtioConfig<Queue>> for VirtioGpuDevice<B> {
    fn borrow_mut(&mut self) -> &mut VirtioConfig<Queue> {
        unreachable!("VirtioPciModernDevice uses VirtioConfigAccess")
    }
}

impl<B: HypervisorBackend + 'static> VirtioMmioDevice for VirtioGpuDevice<B> {
    fn queue_notify(&mut self, val: u32) {
        if self.worker.is_some() {
            let (wake_lock, cvar) = &*self.wake;
            let mut wake = wake_lock.lock().expect("Poisoned gpu wake lock");
            if val as usize == GPU_CONTROL_Q {
                wake.pending_ctrl = true;
            } else if val as usize == GPU_CURSOR_Q {
                wake.pending_cursor = true;
            }
            cvar.notify_one();
        } else if val as usize == GPU_CONTROL_Q {
            let mut iv = self.inline_virgl.lock().expect("Poisoned inline virgl lock");
            let mut ivn = self.inline_venus.lock().expect("Poisoned inline venus lock");
            Self::process_controlq_with(&self.state, &mut iv, &mut ivn);
        } else if val as usize == GPU_CURSOR_Q {
            Self::process_cursorq_with(&self.state);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::backend::MockBackend;

    #[test]
    fn test_virtio_gpu_2d_display_info_create_transfer_and_flush() {
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 256 * 1024)]).unwrap();
        let mut dev = VirtioGpuDevice::<MockBackend>::new(1280, 720).unwrap();
        dev.set_memory(mem.clone());

        let flushed = Arc::new(Mutex::new(Vec::<(u32, u32, GpuRect, Vec<u8>)>::new()));
        let flushed_c = Arc::clone(&flushed);
        dev.set_flush_callback(Arc::new(move |w, h, rect, pixels| {
            flushed_c.lock().unwrap().push((w, h, rect, pixels.to_vec()));
        }));

        let mut guard = dev.state.lock().unwrap();

        // 1. GET_DISPLAY_INFO
        let req_info = encode_ctrl_hdr(VIRTIO_GPU_CMD_GET_DISPLAY_INFO, 0, 1, 0);
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &req_info, None);
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_DISPLAY_INFO);
        assert_eq!(read_u32_le(&resp, CTRL_HDR_SIZE + 8), 1280);
        assert_eq!(read_u32_le(&resp, CTRL_HDR_SIZE + 12), 720);
        assert_eq!(read_u32_le(&resp, CTRL_HDR_SIZE + 16), 1);

        // 2. RESOURCE_CREATE_2D (4x4 BGRA) + reject oversized (9000x9000)
        let mut create = vec![0u8; CTRL_HDR_SIZE + 16];
        create[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_RESOURCE_CREATE_2D,
            0,
            2,
            0,
        ));
        create[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&1u32.to_le_bytes());
        create[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8]
            .copy_from_slice(&VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM.to_le_bytes());
        create[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 12].copy_from_slice(&4u32.to_le_bytes());
        create[CTRL_HDR_SIZE + 12..CTRL_HDR_SIZE + 16].copy_from_slice(&4u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &create, None);
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);

        let mut bad_create = create.clone();
        bad_create[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&2u32.to_le_bytes());
        bad_create[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 12].copy_from_slice(&9000u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &bad_create, None);
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);

        // 3. ATTACH_BACKING (64 bytes at guest GPA 0x10000 filled with 0xAB)
        let fb_gpa = 0x10000u64;
        mem.write_slice(&[0xABu8; 64], GuestAddress(fb_gpa))
            .unwrap();
        let mut attach = vec![0u8; CTRL_HDR_SIZE + 8 + 16];
        attach[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING,
            0,
            3,
            0,
        ));
        attach[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&1u32.to_le_bytes());
        attach[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8].copy_from_slice(&1u32.to_le_bytes());
        attach[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 16].copy_from_slice(&fb_gpa.to_le_bytes());
        attach[CTRL_HDR_SIZE + 16..CTRL_HDR_SIZE + 20].copy_from_slice(&64u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &attach, None);
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);

        // 4. SET_SCANOUT (scanout 0 -> resource 1)
        let mut scanout = vec![0u8; CTRL_HDR_SIZE + 24];
        scanout[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_SET_SCANOUT,
            0,
            4,
            0,
        ));
        scanout[CTRL_HDR_SIZE + 16..CTRL_HDR_SIZE + 20].copy_from_slice(&0u32.to_le_bytes());
        scanout[CTRL_HDR_SIZE + 20..CTRL_HDR_SIZE + 24].copy_from_slice(&1u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &scanout, None);
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);

        // 5. TRANSFER_TO_HOST_2D (full 4x4 rect)
        let mut xfer = vec![0u8; CTRL_HDR_SIZE + 32];
        xfer[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D,
            0,
            5,
            0,
        ));
        xfer[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 12].copy_from_slice(&4u32.to_le_bytes());
        xfer[CTRL_HDR_SIZE + 12..CTRL_HDR_SIZE + 16].copy_from_slice(&4u32.to_le_bytes());
        xfer[CTRL_HDR_SIZE + 24..CTRL_HDR_SIZE + 28].copy_from_slice(&1u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &xfer, None);
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);

        // 6. RESOURCE_FLUSH -> triggers flush callback with exact transferred pixels
        let mut flush = vec![0u8; CTRL_HDR_SIZE + 24];
        flush[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_RESOURCE_FLUSH,
            0,
            6,
            0,
        ));
        flush[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 12].copy_from_slice(&4u32.to_le_bytes());
        flush[CTRL_HDR_SIZE + 12..CTRL_HDR_SIZE + 16].copy_from_slice(&4u32.to_le_bytes());
        flush[CTRL_HDR_SIZE + 16..CTRL_HDR_SIZE + 20].copy_from_slice(&1u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &flush, None);
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);

        let f = flushed.lock().unwrap();
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].0, 4);
        assert_eq!(f[0].1, 4);
        assert_eq!(
            f[0].2,
            GpuRect {
                x: 0,
                y: 0,
                width: 4,
                height: 4
            }
        );
        assert!(f[0].3.iter().all(|&b| b == 0xAB));
    }

    #[derive(Default)]
    struct MockVirgl {
        ops: Vec<String>,
        capset_max_size: Option<u32>,
    }

    impl VirglBackend for MockVirgl {
        fn get_capset_info(&mut self, capset_id: u32) -> (u32, u32) {
            self.ops.push(format!("capinfo:{capset_id}"));
            (2, self.capset_max_size.unwrap_or(16))
        }
        fn fill_caps(&mut self, capset_id: u32, version: u32, out: &mut [u8]) {
            self.ops.push(format!("fillcaps:{capset_id}:{version}"));
            out.fill(0x42);
        }
        fn resource_create(&mut self, args: VirglResourceCreateArgs) -> Result<(), i32> {
            self.ops
                .push(format!("res_create:{}:{}x{}", args.handle, args.width, args.height));
            Ok(())
        }
        fn resource_unref(&mut self, res_id: u32) {
            self.ops.push(format!("res_unref:{res_id}"));
        }
        fn resource_attach_iov(&mut self, res_id: u32, iovs: &[libc::iovec]) -> Result<(), i32> {
            self.ops.push(format!("attach_iov:{res_id}:{}", iovs.len()));
            Ok(())
        }
        fn resource_detach_iov(&mut self, res_id: u32) {
            self.ops.push(format!("detach_iov:{res_id}"));
        }
        fn context_create(&mut self, ctx_id: u32, name: &[u8]) -> Result<(), i32> {
            self.ops.push(format!(
                "ctx_create:{ctx_id}:{}",
                String::from_utf8_lossy(name)
            ));
            Ok(())
        }
        fn context_destroy(&mut self, ctx_id: u32) {
            self.ops.push(format!("ctx_destroy:{ctx_id}"));
        }
        fn ctx_attach_resource(&mut self, ctx_id: u32, res_id: u32) {
            self.ops.push(format!("ctx_attach:{ctx_id}:{res_id}"));
        }
        fn ctx_detach_resource(&mut self, ctx_id: u32, res_id: u32) {
            self.ops.push(format!("ctx_detach:{ctx_id}:{res_id}"));
        }
        fn transfer_write_iov(
            &mut self,
            res_id: u32,
            ctx_id: u32,
            _level: u32,
            _stride: u32,
            _layer_stride: u32,
            _bx: VirglBox,
            _offset: u64,
        ) -> Result<(), i32> {
            self.ops.push(format!("xfer_write:{ctx_id}:{res_id}"));
            Ok(())
        }
        fn transfer_read_iov(
            &mut self,
            res_id: u32,
            ctx_id: u32,
            _level: u32,
            _stride: u32,
            _layer_stride: u32,
            _bx: VirglBox,
            _offset: u64,
        ) -> Result<(), i32> {
            self.ops.push(format!("xfer_read:{ctx_id}:{res_id}"));
            Ok(())
        }
        fn submit_cmd(&mut self, ctx_id: u32, cmd: &mut [u32]) -> Result<(), i32> {
            self.ops.push(format!("submit:{ctx_id}:{}", cmd.len()));
            Ok(())
        }
        fn create_fence(&mut self, fence_id: u32, ctx_id: u32) -> Result<(), i32> {
            self.ops.push(format!("fence:{ctx_id}:{fence_id}"));
            Ok(())
        }
        fn poll(&mut self) {
            self.ops.push("poll".into());
        }
    }

    #[test]
    fn test_virtio_gpu_3d_virgl_commands_and_fencing() {
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 256 * 1024)]).unwrap();
        let mut dev =
            VirtioGpuDevice::<MockBackend>::new_with_backend(1280, 720, Box::new(MockVirgl::default()))
                .unwrap();
        assert!(dev.is_virgl_enabled());
        dev.set_memory(mem.clone());

        let mut virgl = MockVirgl::default();
        let mut guard = dev.state.lock().unwrap();

        // 1. GET_CAPSET_INFO (index 1 -> VIRGL2)
        let mut req = vec![0u8; CTRL_HDR_SIZE + 8];
        req[..CTRL_HDR_SIZE]
            .copy_from_slice(&encode_ctrl_hdr(VIRTIO_GPU_CMD_GET_CAPSET_INFO, 0, 0, 0));
        req[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&1u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &req, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_CAPSET_INFO);
        assert_eq!(read_u32_le(&resp, CTRL_HDR_SIZE), VIRGL_CAPSET_VIRGL2);
        assert_eq!(read_u32_le(&resp, CTRL_HDR_SIZE + 4), 2);
        assert_eq!(read_u32_le(&resp, CTRL_HDR_SIZE + 8), 16);

        // 2. GET_CAPSET
        let mut req = vec![0u8; CTRL_HDR_SIZE + 8];
        req[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(VIRTIO_GPU_CMD_GET_CAPSET, 0, 0, 0));
        req[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&VIRGL_CAPSET_VIRGL2.to_le_bytes());
        req[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8].copy_from_slice(&2u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &req, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_CAPSET);
        assert_eq!(&resp[CTRL_HDR_SIZE..], &[0x42u8; 16]);

        // 3. CTX_CREATE (ctx 7, "glxgears")
        let mut req = vec![0u8; CTRL_HDR_SIZE + 72];
        req[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(VIRTIO_GPU_CMD_CTX_CREATE, 0, 0, 7));
        req[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&8u32.to_le_bytes());
        req[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 16].copy_from_slice(b"glxgears");
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &req, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);

        // 4. RESOURCE_CREATE_3D (res 10, PIPE_TEXTURE_2D 64x64)
        let mut req = vec![0u8; CTRL_HDR_SIZE + 48];
        req[..CTRL_HDR_SIZE]
            .copy_from_slice(&encode_ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_CREATE_3D, 0, 0, 7));
        req[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&10u32.to_le_bytes());
        req[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8].copy_from_slice(&2u32.to_le_bytes());
        req[CTRL_HDR_SIZE + 16..CTRL_HDR_SIZE + 20].copy_from_slice(&64u32.to_le_bytes());
        req[CTRL_HDR_SIZE + 20..CTRL_HDR_SIZE + 24].copy_from_slice(&64u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &req, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);

        // 5. ATTACH_BACKING + CTX_ATTACH_RESOURCE
        let mut attach = vec![0u8; CTRL_HDR_SIZE + 8 + 16];
        attach[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING,
            0,
            0,
            7,
        ));
        attach[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&10u32.to_le_bytes());
        attach[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8].copy_from_slice(&1u32.to_le_bytes());
        attach[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 16].copy_from_slice(&0x1000u64.to_le_bytes());
        attach[CTRL_HDR_SIZE + 16..CTRL_HDR_SIZE + 20].copy_from_slice(&4096u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &attach, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);

        let mut ctx_att = vec![0u8; CTRL_HDR_SIZE + 8];
        ctx_att[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE,
            0,
            0,
            7,
        ));
        ctx_att[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&10u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &ctx_att, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);

        // 6. SUBMIT_3D (2 dwords) with VIRTIO_GPU_FLAG_FENCE (fence_id = 99)
        let mut submit = vec![0u8; CTRL_HDR_SIZE + 8 + 8];
        submit[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_SUBMIT_3D,
            VIRTIO_GPU_FLAG_FENCE,
            99,
            7,
        ));
        submit[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&8u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &submit, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);
        assert_eq!(read_u64_le(&resp, 8), 99);

        assert!(virgl.ops.contains(&"ctx_create:7:glxgears".to_string()));
        assert!(virgl.ops.contains(&"res_create:10:64x64".to_string()));
        assert!(virgl.ops.contains(&"attach_iov:10:1".to_string()));
        assert!(virgl.ops.contains(&"ctx_attach:7:10".to_string()));
        assert!(virgl.ops.contains(&"submit:7:2".to_string()));
        assert!(virgl.ops.contains(&"fence:7:99".to_string()));
        assert!(virgl.ops.contains(&"poll".to_string()));
    }

    #[test]
    fn test_virtio_gpu_3d_security_validation() {
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 256 * 1024)]).unwrap();
        let mut dev = VirtioGpuDevice::<MockBackend>::new_with_backend(
            1280,
            720,
            Box::new(MockVirgl::default()),
        )
        .unwrap();
        dev.set_memory(mem.clone());

        let mut virgl = MockVirgl::default();
        let mut guard = dev.state.lock().unwrap();

        // 1. CTX_CREATE rejects ctx_id == 0
        let mut req = vec![0u8; CTRL_HDR_SIZE + 72];
        req[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(VIRTIO_GPU_CMD_CTX_CREATE, 0, 0, 0));
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &req, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID);

        // 2. CTX_CREATE succeeds once for ctx_id == 5, then rejects duplicate
        req[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(VIRTIO_GPU_CMD_CTX_CREATE, 0, 0, 5));
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &req, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &req, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID);

        // 3. RESOURCE_CREATE_3D rejects oversized texture width (target == 2 = PIPE_TEXTURE_2D)
        let mut bad_res = vec![0u8; CTRL_HDR_SIZE + 48];
        bad_res[..CTRL_HDR_SIZE]
            .copy_from_slice(&encode_ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_CREATE_3D, 0, 0, 5));
        bad_res[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&20u32.to_le_bytes()); // res_id
        bad_res[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8].copy_from_slice(&2u32.to_le_bytes()); // target = 2D
        bad_res[CTRL_HDR_SIZE + 16..CTRL_HDR_SIZE + 20]
            .copy_from_slice(&(MAX_RESOURCE_DIM + 1).to_le_bytes());
        bad_res[CTRL_HDR_SIZE + 20..CTRL_HDR_SIZE + 24].copy_from_slice(&64u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &bad_res, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);

        // 4. RESOURCE_CREATE_3D rejects excessive depth
        bad_res[CTRL_HDR_SIZE + 16..CTRL_HDR_SIZE + 20].copy_from_slice(&64u32.to_le_bytes());
        bad_res[CTRL_HDR_SIZE + 24..CTRL_HDR_SIZE + 28]
            .copy_from_slice(&(MAX_RESOURCE_DEPTH + 1).to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &bad_res, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);

        // 5. CTX_ATTACH_RESOURCE and TRANSFER_TO_HOST_3D reject unknown res_id
        let mut ctx_att = vec![0u8; CTRL_HDR_SIZE + 8];
        ctx_att[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE,
            0,
            0,
            5,
        ));
        ctx_att[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&999u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &ctx_att, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID);

        let mut xfer = vec![0u8; CTRL_HDR_SIZE + 48];
        xfer[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_TRANSFER_TO_HOST_3D,
            0,
            0,
            5,
        ));
        xfer[CTRL_HDR_SIZE + 32..CTRL_HDR_SIZE + 36].copy_from_slice(&999u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &xfer, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID);

        // 6. SUBMIT_3D and CTX_ATTACH_RESOURCE reject unknown ctx_id
        let mut bad_submit = vec![0u8; CTRL_HDR_SIZE + 8];
        bad_submit[..CTRL_HDR_SIZE]
            .copy_from_slice(&encode_ctrl_hdr(VIRTIO_GPU_CMD_SUBMIT_3D, 0, 0, 99));
        let resp =
            VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &bad_submit, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID);

        // 7. RESOURCE_CREATE_3D rejects zero width
        bad_res[CTRL_HDR_SIZE + 16..CTRL_HDR_SIZE + 20].copy_from_slice(&0u32.to_le_bytes());
        bad_res[CTRL_HDR_SIZE + 24..CTRL_HDR_SIZE + 28].copy_from_slice(&1u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &bad_res, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
    }

    #[test]
    fn test_virtio_gpu_2d_aggregate_memory_budget_and_unref_reclaim() {
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 64 * 1024)]).unwrap();
        let mut dev = VirtioGpuDevice::<MockBackend>::new(1280, 720).unwrap();
        dev.set_memory(mem.clone());

        let make_create_2d = |res_id: u32, w: u32, h: u32| {
            let mut req = vec![0u8; CTRL_HDR_SIZE + 16];
            req[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
                VIRTIO_GPU_CMD_RESOURCE_CREATE_2D,
                0,
                0,
                0,
            ));
            req[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&res_id.to_le_bytes());
            req[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8]
                .copy_from_slice(&VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM.to_le_bytes());
            req[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 12].copy_from_slice(&w.to_le_bytes());
            req[CTRL_HDR_SIZE + 12..CTRL_HDR_SIZE + 16].copy_from_slice(&h.to_le_bytes());
            req
        };

        let make_unref = |res_id: u32| {
            let mut req = vec![0u8; CTRL_HDR_SIZE + 8];
            req[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
                VIRTIO_GPU_CMD_RESOURCE_UNREF,
                0,
                0,
                0,
            ));
            req[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&res_id.to_le_bytes());
            req
        };

        {
            let mut guard = dev.state.lock().unwrap();
            // Four 8192x8192 BGRA resources = 4 * 256 MiB = 1 GiB (exact budget)
            for id in 1..=4 {
                let resp = VirtioGpuDevice::handle_ctrl_cmd(
                    &mut guard,
                    &mem,
                    &make_create_2d(id, 8192, 8192),
                    None,
                );
                assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);
            }

            // Any additional resource exceeds MAX_TOTAL_RESOURCE_BYTES -> OUT_OF_MEMORY
            let resp_over = VirtioGpuDevice::handle_ctrl_cmd(
                &mut guard,
                &mem,
                &make_create_2d(5, 4, 4),
                None,
            );
            assert_eq!(read_u32_le(&resp_over, 0), VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY);
            assert_eq!(guard.resources.len(), 4);

            // Unref resource 1 reclaims 256 MiB
            let resp_unref =
                VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &make_unref(1), None);
            assert_eq!(read_u32_le(&resp_unref, 0), VIRTIO_GPU_RESP_OK_NODATA);

            // Creating another 8192x8192 resource now succeeds
            let resp_reclaimed = VirtioGpuDevice::handle_ctrl_cmd(
                &mut guard,
                &mem,
                &make_create_2d(5, 8192, 8192),
                None,
            );
            assert_eq!(read_u32_le(&resp_reclaimed, 0), VIRTIO_GPU_RESP_OK_NODATA);
        }

        // Device reset must reclaim the full budget
        dev.reset().unwrap();
        let mut guard = dev.state.lock().unwrap();
        let resp5 = VirtioGpuDevice::handle_ctrl_cmd(
            &mut guard,
            &mem,
            &make_create_2d(10, 8192, 8192),
            None,
        );
        assert_eq!(read_u32_le(&resp5, 0), VIRTIO_GPU_RESP_OK_NODATA);
    }

    #[test]
    fn test_virtio_gpu_3d_memory_budget_and_overflow_rejected() {
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 64 * 1024)]).unwrap();
        let mut dev = VirtioGpuDevice::<MockBackend>::new_with_backend(
            1280,
            720,
            Box::new(MockVirgl::default()),
        )
        .unwrap();
        dev.set_memory(mem.clone());

        let mut virgl = MockVirgl::default();
        let mut guard = dev.state.lock().unwrap();

        let make_create_3d =
            |res_id: u32, target: u32, w: u32, h: u32, d: u32, arr: u32, samples: u32| {
                let mut req = vec![0u8; CTRL_HDR_SIZE + 48];
                req[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
                    VIRTIO_GPU_CMD_RESOURCE_CREATE_3D,
                    0,
                    0,
                    0,
                ));
                req[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&res_id.to_le_bytes());
                req[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8].copy_from_slice(&target.to_le_bytes());
                req[CTRL_HDR_SIZE + 16..CTRL_HDR_SIZE + 20].copy_from_slice(&w.to_le_bytes());
                req[CTRL_HDR_SIZE + 20..CTRL_HDR_SIZE + 24].copy_from_slice(&h.to_le_bytes());
                req[CTRL_HDR_SIZE + 24..CTRL_HDR_SIZE + 28].copy_from_slice(&d.to_le_bytes());
                req[CTRL_HDR_SIZE + 28..CTRL_HDR_SIZE + 32].copy_from_slice(&arr.to_le_bytes());
                req[CTRL_HDR_SIZE + 36..CTRL_HDR_SIZE + 40].copy_from_slice(&samples.to_le_bytes());
                req
            };

        // Single 3D texture exceeding 512 MiB (8192*8192*8*4 = 2 GiB) -> OUT_OF_MEMORY, virgl never called
        let huge = make_create_3d(1, PIPE_TEXTURE_2D, 8192, 8192, 8, 1, 1);
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &huge, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY);
        assert!(virgl.ops.is_empty());

        // Overflowing 3D dimensions (8192 * 8192 * 2048 * 2048 * 16 * 4) -> OUT_OF_MEMORY, virgl never called
        let overflow = make_create_3d(2, PIPE_TEXTURE_2D, 8192, 8192, 2048, 2048, 16);
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &overflow, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY);
        assert!(virgl.ops.is_empty());

        // Four 256 MiB 3D textures (1 GiB total) succeed; fifth fails before calling virgl
        for id in 3..=6 {
            let ok = make_create_3d(id, PIPE_TEXTURE_2D, 8192, 8192, 1, 1, 1);
            assert_eq!(
                read_u32_le(
                    &VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &ok, Some(&mut virgl)),
                    0
                ),
                VIRTIO_GPU_RESP_OK_NODATA
            );
        }
        assert_eq!(virgl.ops.len(), 4);

        let over = make_create_3d(7, PIPE_TEXTURE_2D, 64, 64, 1, 1, 1);
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &over, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY);
        assert_eq!(virgl.ops.len(), 4);
    }

    #[test]
    fn test_virtio_gpu_3d_format_aware_bpp_and_1gib_headroom() {
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 64 * 1024)]).unwrap();
        let mut dev = VirtioGpuDevice::<MockBackend>::new_with_backend(
            1280,
            720,
            Box::new(MockVirgl::default()),
        )
        .unwrap();
        dev.set_memory(mem.clone());

        // 1. R8_UNORM (64) YUV video plane billed at 1 bpp, R8G8_UNORM (65) UV plane at 2 bpp.
        let y_args = VirglResourceCreateArgs {
            handle: 1,
            target: PIPE_TEXTURE_2D,
            format: 64, // VIRGL_FORMAT_R8_UNORM
            bind: VIRGL_RES_BIND_SAMPLER_VIEW,
            width: 1920,
            height: 1080,
            depth: 1,
            array_size: 1,
            last_level: 0,
            nr_samples: 0,
            flags: 0,
        };
        assert_eq!(estimate_3d_resource_bytes(&y_args), Some(1920 * 1080));

        let uv_args = VirglResourceCreateArgs {
            format: 65, // VIRGL_FORMAT_R8G8_UNORM
            width: 960,
            height: 540,
            ..y_args
        };
        assert_eq!(estimate_3d_resource_bytes(&uv_args), Some(960 * 540 * 2));

        // 2. Multi-texture >512 MiB workload (3 * 256 MiB = 768 MiB) succeeds under 1 GiB cap.
        let mut virgl = MockVirgl::default();
        let mut guard = dev.state.lock().unwrap();
        for id in 1..=3u32 {
            let mut req = vec![0u8; CTRL_HDR_SIZE + 48];
            req[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
                VIRTIO_GPU_CMD_RESOURCE_CREATE_3D,
                0,
                0,
                0,
            ));
            req[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&id.to_le_bytes());
            req[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8]
                .copy_from_slice(&PIPE_TEXTURE_2D.to_le_bytes());
            req[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 12]
                .copy_from_slice(&VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM.to_le_bytes());
            req[CTRL_HDR_SIZE + 16..CTRL_HDR_SIZE + 20].copy_from_slice(&8192u32.to_le_bytes());
            req[CTRL_HDR_SIZE + 20..CTRL_HDR_SIZE + 24].copy_from_slice(&8192u32.to_le_bytes());
            req[CTRL_HDR_SIZE + 24..CTRL_HDR_SIZE + 28].copy_from_slice(&1u32.to_le_bytes());
            req[CTRL_HDR_SIZE + 28..CTRL_HDR_SIZE + 32].copy_from_slice(&1u32.to_le_bytes());
            let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &req, Some(&mut virgl));
            assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);
        }
        assert_eq!(guard.total_resource_bytes, 3 * 256 * 1024 * 1024);
    }

    #[test]
    fn test_virtio_gpu_get_capset_whitelist_and_max_size_guard() {
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 64 * 1024)]).unwrap();
        let mut dev = VirtioGpuDevice::<MockBackend>::new_with_backend(
            1280,
            720,
            Box::new(MockVirgl::default()),
        )
        .unwrap();
        dev.set_memory(mem.clone());

        let mut guard = dev.state.lock().unwrap();

        // 1. Unknown capset_id (999) rejected without calling fill_caps
        let mut virgl = MockVirgl::default();
        let mut req = vec![0u8; CTRL_HDR_SIZE + 8];
        req[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_GET_CAPSET,
            0,
            0,
            0,
        ));
        req[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&999u32.to_le_bytes());
        req[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8].copy_from_slice(&1u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &req, Some(&mut virgl));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
        assert!(virgl.ops.is_empty());

        // 2. Oversized max_size (128 KiB > 64 KiB) rejected without calling fill_caps
        let mut virgl_big = MockVirgl {
            ops: Vec::new(),
            capset_max_size: Some(128 * 1024),
        };
        req[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&VIRGL_CAPSET_VIRGL2.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd(&mut guard, &mem, &req, Some(&mut virgl_big));
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
        assert!(!virgl_big.ops.iter().any(|op| op.starts_with("fillcaps:")));
    }

    #[test]
    fn test_virtio_gpu_venus_context_init_blob_map_and_cleanup() {
        use crate::devices::virtio::venus::{HostBlobMapper, VenusBlobMapping};

        #[derive(Default)]
        struct MockMapper {
            mapped: Mutex<Vec<(usize, u64, usize)>>,
            unmapped: Mutex<Vec<(usize, u64, usize)>>,
        }
        impl HostBlobMapper for MockMapper {
            unsafe fn map_blob(&self, hva: usize, gpa: u64, size: usize) -> Result<(), i32> {
                self.mapped.lock().unwrap().push((hva, gpa, size));
                Ok(())
            }
            unsafe fn unmap_blob(&self, hva: usize, gpa: u64, size: usize) -> Result<(), i32> {
                self.unmapped.lock().unwrap().push((hva, gpa, size));
                Ok(())
            }
        }

        struct MockVenus {
            ctxs: HashSet<u32>,
            blobs: HashSet<u32>,
            submitted: Vec<(u32, Vec<u8>, bool)>,
            destroyed_blobs: Vec<u32>,
        }
        impl MockVenus {
            fn new() -> Self {
                Self {
                    ctxs: HashSet::new(),
                    blobs: HashSet::new(),
                    submitted: Vec::new(),
                    destroyed_blobs: Vec::new(),
                }
            }
        }
        impl VenusBackend for MockVenus {
            fn get_capset_info(&mut self) -> (u32, u32) {
                (0, 16)
            }
            fn fill_caps(&mut self, _version: u32, out: &mut [u8]) {
                for (i, b) in out.iter_mut().enumerate() {
                    *b = (i as u8).wrapping_add(0xA0);
                }
            }
            fn ctx_create(&mut self, guest_ctx_id: u32, _name: &[u8]) -> Result<(), i32> {
                self.ctxs.insert(guest_ctx_id);
                Ok(())
            }
            fn ctx_destroy(&mut self, guest_ctx_id: u32) {
                self.ctxs.remove(&guest_ctx_id);
            }
            fn blob_create(
                &mut self,
                guest_ctx_id: u32,
                guest_res_id: u32,
                _blob_mem: u32,
                _blob_flags: u32,
                _blob_id: u64,
                size: u64,
            ) -> Result<VenusBlobMapping, i32> {
                if guest_ctx_id != 0 && !self.ctxs.contains(&guest_ctx_id) {
                    return Err(-2);
                }
                self.blobs.insert(guest_res_id);
                Ok(VenusBlobMapping {
                    host_ptr: 0x7000_0000 + (guest_res_id as usize) * 0x10000,
                    size: size as usize,
                    map_info: 1,
                })
            }
            fn blob_destroy(&mut self, guest_res_id: u32) {
                self.blobs.remove(&guest_res_id);
                self.destroyed_blobs.push(guest_res_id);
            }
            fn submit_cs(
                &mut self,
                guest_ctx_id: u32,
                cmd: &[u8],
                wait_reply: bool,
            ) -> Result<(), i32> {
                if !self.ctxs.contains(&guest_ctx_id) {
                    return Err(-2);
                }
                self.submitted.push((guest_ctx_id, cmd.to_vec(), wait_reply));
                Ok(())
            }
        }

        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 64 * 1024)]).unwrap();
        let mapper = Arc::new(MockMapper::default());
        let mut dev = VirtioGpuDevice::<MockBackend>::new_with_venus_backend(
            1280,
            720,
            None,
            Box::new(MockVenus::new()),
        )
        .unwrap();
        dev.set_memory(mem.clone());
        dev.set_blob_mapper(mapper.clone(), VIRTIO_GPU_SHM_BAR2_GPA, VIRTIO_GPU_SHM_BAR2_SIZE);

        // Verify feature bits & num_capsets = 1 (Venus-only)
        dev.with_config(|cfg| {
            assert_ne!(cfg.device_features & (1u64 << VIRTIO_GPU_F_VIRGL), 0);
            assert_ne!(cfg.device_features & (1u64 << VIRTIO_GPU_F_RESOURCE_BLOB), 0);
            assert_ne!(cfg.device_features & (1u64 << VIRTIO_GPU_F_CONTEXT_INIT), 0);
            assert_eq!(read_u32_le(&cfg.config_space, 12), 1);
        });

        let mut guard = dev.state.lock().unwrap();
        let mut venus = MockVenus::new();

        // 1. GET_CAPSET_INFO(0) -> CAPSET_VENUS (4), version 0, size 16
        let mut req = vec![0u8; CTRL_HDR_SIZE + 8];
        req[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_GET_CAPSET_INFO,
            0,
            1,
            0,
        ));
        let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
            &mut guard,
            &mem,
            &req,
            None,
            Some(&mut venus),
        );
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_CAPSET_INFO);
        assert_eq!(read_u32_le(&resp, CTRL_HDR_SIZE), VIRTIO_GPU_CAPSET_VENUS);
        assert_eq!(read_u32_le(&resp, CTRL_HDR_SIZE + 8), 16);

        // 2. GET_CAPSET(CAPSET_VENUS) -> 16 bytes
        req[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_GET_CAPSET,
            0,
            2,
            0,
        ));
        req[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4]
            .copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
            &mut guard,
            &mem,
            &req,
            None,
            Some(&mut venus),
        );
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_CAPSET);
        assert_eq!(resp.len(), CTRL_HDR_SIZE + 16);
        assert_eq!(resp[CTRL_HDR_SIZE], 0xA0);

        // 3. CTX_CREATE with context_init = CAPSET_VENUS (4)
        let mut ctx_req = vec![0u8; CTRL_HDR_SIZE + 72];
        ctx_req[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_CTX_CREATE,
            0,
            3,
            7,
        ));
        ctx_req[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&5u32.to_le_bytes());
        ctx_req[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8]
            .copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
        ctx_req[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 13].copy_from_slice(b"venus");
        let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
            &mut guard,
            &mem,
            &ctx_req,
            None,
            Some(&mut venus),
        );
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);

        // 4. RESOURCE_CREATE_BLOB (res=10, 64 KiB) + reject unaligned/oversized blobs
        let make_blob_create = |res_id: u32, size: u64| {
            let mut b = vec![0u8; CTRL_HDR_SIZE + 32];
            b[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
                VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB,
                0,
                4,
                7,
            ));
            b[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&res_id.to_le_bytes());
            b[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8].copy_from_slice(&2u32.to_le_bytes());
            b[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 12].copy_from_slice(&1u32.to_le_bytes());
            b[CTRL_HDR_SIZE + 16..CTRL_HDR_SIZE + 24].copy_from_slice(&1u64.to_le_bytes());
            b[CTRL_HDR_SIZE + 24..CTRL_HDR_SIZE + 32].copy_from_slice(&size.to_le_bytes());
            b
        };
        assert_eq!(
            read_u32_le(
                &VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                    &mut guard,
                    &mem,
                    &make_blob_create(10, 1234),
                    None,
                    Some(&mut venus),
                ),
                0
            ),
            VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER
        );
        assert_eq!(
            read_u32_le(
                &VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                    &mut guard,
                    &mem,
                    &make_blob_create(10, 65536),
                    None,
                    Some(&mut venus),
                ),
                0
            ),
            VIRTIO_GPU_RESP_OK_NODATA
        );
        assert_eq!(
            read_u32_le(
                &VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                    &mut guard,
                    &mem,
                    &make_blob_create(11, 65536),
                    None,
                    Some(&mut venus),
                ),
                0
            ),
            VIRTIO_GPU_RESP_OK_NODATA
        );

        // 5. RESOURCE_MAP_BLOB at offset 0x10000 -> OK_MAP_INFO; overlap/OOB rejected
        let make_map = |res_id: u32, off: u64| {
            let mut m = vec![0u8; CTRL_HDR_SIZE + 16];
            m[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
                VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB,
                0,
                5,
                7,
            ));
            m[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&res_id.to_le_bytes());
            m[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 16].copy_from_slice(&off.to_le_bytes());
            m
        };
        let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
            &mut guard,
            &mem,
            &make_map(10, 0x10000),
            None,
            Some(&mut venus),
        );
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_MAP_INFO);
        assert_eq!(read_u32_le(&resp, CTRL_HDR_SIZE), 1);
        assert_eq!(
            *mapper.mapped.lock().unwrap(),
            vec![(0x7000_0000 + 10 * 0x10000, VIRTIO_GPU_SHM_BAR2_GPA + 0x10000, 65536)]
        );
        // Overlapping map on res 11 must fail
        assert_eq!(
            read_u32_le(
                &VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                    &mut guard,
                    &mem,
                    &make_map(11, 0x18000),
                    None,
                    Some(&mut venus),
                ),
                0
            ),
            VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER
        );
        // Out-of-bounds offset must fail
        assert_eq!(
            read_u32_le(
                &VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                    &mut guard,
                    &mem,
                    &make_map(11, VIRTIO_GPU_SHM_BAR2_SIZE),
                    None,
                    Some(&mut venus),
                ),
                0
            ),
            VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER
        );

        // 6. SUBMIT_3D on Venus context routes to VenusBackend::submit_cs
        let mut sub = vec![0u8; CTRL_HDR_SIZE + 8 + 8];
        sub[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_SUBMIT_3D,
            VIRTIO_GPU_FLAG_FENCE,
            6,
            7,
        ));
        sub[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&8u32.to_le_bytes());
        sub[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 16].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(
            read_u32_le(
                &VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                    &mut guard,
                    &mem,
                    &sub,
                    None,
                    Some(&mut venus),
                ),
                0
            ),
            VIRTIO_GPU_RESP_OK_NODATA
        );
        assert_eq!(venus.submitted.len(), 1);
        assert_eq!(venus.submitted[0].0, 7);
        assert!(venus.submitted[0].2);

        // 7. RESOURCE_UNREF on mapped blob 10 automatically unmaps EPT/NPT and destroys blob
        let mut unref = vec![0u8; CTRL_HDR_SIZE + 8];
        unref[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_RESOURCE_UNREF,
            0,
            7,
            7,
        ));
        unref[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&10u32.to_le_bytes());
        assert_eq!(
            read_u32_le(
                &VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                    &mut guard,
                    &mem,
                    &unref,
                    None,
                    Some(&mut venus),
                ),
                0
            ),
            VIRTIO_GPU_RESP_OK_NODATA
        );
        assert_eq!(
            *mapper.unmapped.lock().unwrap(),
            vec![(0x7000_0000 + 10 * 0x10000, VIRTIO_GPU_SHM_BAR2_GPA + 0x10000, 65536)]
        );
        assert_eq!(venus.destroyed_blobs, vec![10]);

        // 7b. Context-less (ctx_id=0) VIRTGPU_BLOB_MEM_GUEST (blob_mem=1, blob_id=0)
        // creation + CTX_ATTACH_RESOURCE / CTX_DETACH_RESOURCE on Venus ctx 7
        let mut guest_blob = vec![0u8; CTRL_HDR_SIZE + 32];
        guest_blob[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB,
            0,
            70,
            0,
        ));
        guest_blob[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&20u32.to_le_bytes());
        guest_blob[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8].copy_from_slice(&1u32.to_le_bytes()); // MEM_GUEST
        guest_blob[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 12].copy_from_slice(&3u32.to_le_bytes()); // MAPPABLE|SHAREABLE
        guest_blob[CTRL_HDR_SIZE + 16..CTRL_HDR_SIZE + 24].copy_from_slice(&0u64.to_le_bytes()); // blob_id=0
        guest_blob[CTRL_HDR_SIZE + 24..CTRL_HDR_SIZE + 32].copy_from_slice(&4096u64.to_le_bytes());
        assert_eq!(
            read_u32_le(
                &VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                    &mut guard,
                    &mem,
                    &guest_blob,
                    None,
                    Some(&mut venus),
                ),
                0
            ),
            VIRTIO_GPU_RESP_OK_NODATA
        );
        let mut ctx_att = vec![0u8; CTRL_HDR_SIZE + 8];
        ctx_att[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE,
            0,
            71,
            7,
        ));
        ctx_att[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&20u32.to_le_bytes());
        assert_eq!(
            read_u32_le(
                &VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                    &mut guard,
                    &mem,
                    &ctx_att,
                    None,
                    Some(&mut venus),
                ),
                0
            ),
            VIRTIO_GPU_RESP_OK_NODATA
        );
        let mut ctx_det = vec![0u8; CTRL_HDR_SIZE + 8];
        ctx_det[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE,
            0,
            72,
            7,
        ));
        ctx_det[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&20u32.to_le_bytes());
        assert_eq!(
            read_u32_le(
                &VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                    &mut guard,
                    &mem,
                    &ctx_det,
                    None,
                    Some(&mut venus),
                ),
                0
            ),
            VIRTIO_GPU_RESP_OK_NODATA
        );
        let mut unref20 = vec![0u8; CTRL_HDR_SIZE + 8];
        unref20[..CTRL_HDR_SIZE].copy_from_slice(&encode_ctrl_hdr(
            VIRTIO_GPU_CMD_RESOURCE_UNREF,
            0,
            73,
            0,
        ));
        unref20[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&20u32.to_le_bytes());
        assert_eq!(
            read_u32_le(
                &VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                    &mut guard,
                    &mem,
                    &unref20,
                    None,
                    Some(&mut venus),
                ),
                0
            ),
            VIRTIO_GPU_RESP_OK_NODATA
        );

        // 8. Map blob 11 then destroy Venus context 7 without unref -> auto-unmaps & destroys blob 11
        assert_eq!(
            read_u32_le(
                &VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                    &mut guard,
                    &mem,
                    &make_map(11, 0x20000),
                    None,
                    Some(&mut venus),
                ),
                0
            ),
            VIRTIO_GPU_RESP_OK_MAP_INFO
        );
        let ctx_destroy = encode_ctrl_hdr(VIRTIO_GPU_CMD_CTX_DESTROY, 0, 8, 7);
        assert_eq!(
            read_u32_le(
                &VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                    &mut guard,
                    &mem,
                    &ctx_destroy,
                    None,
                    Some(&mut venus),
                ),
                0
            ),
            VIRTIO_GPU_RESP_OK_NODATA
        );
        assert_eq!(mapper.unmapped.lock().unwrap().len(), 2);
        assert_eq!(venus.destroyed_blobs, vec![10, 20, 11]);
    }

    #[test]
    fn test_venus_mode_skips_double_virgl_by_default_and_caps_budget() {
        assert!(!should_init_virgl(true, true, false));
        assert!(!should_init_virgl(false, true, false));
        assert!(should_init_virgl(true, true, true));
        assert!(should_init_virgl(false, true, true));
        assert!(should_init_virgl(false, false, false));
        assert_eq!(resource_budget_for_mode(true), MAX_VENUS_RESOURCE_BYTES);
        assert_eq!(resource_budget_for_mode(false), MAX_TOTAL_RESOURCE_BYTES);
    }

    #[test]
    fn test_virtio_gpu_venus_budget_allows_2560x1440_youtube_maximize() {
        #[derive(Default)]
        struct CountingVenus {
            ctxs: std::collections::HashSet<u32>,
        }
        impl VenusBackend for CountingVenus {
            fn get_capset_info(&mut self) -> (u32, u32) {
                (0, 16)
            }
            fn fill_caps(&mut self, _version: u32, out: &mut [u8]) {
                out.fill(0);
            }
            fn ctx_create(&mut self, guest_ctx_id: u32, _name: &[u8]) -> Result<(), i32> {
                self.ctxs.insert(guest_ctx_id);
                Ok(())
            }
            fn ctx_destroy(&mut self, guest_ctx_id: u32) {
                self.ctxs.remove(&guest_ctx_id);
            }
            fn blob_create(
                &mut self,
                guest_ctx_id: u32,
                guest_res_id: u32,
                _blob_mem: u32,
                _blob_flags: u32,
                _blob_id: u64,
                size: u64,
            ) -> Result<crate::devices::virtio::venus::VenusBlobMapping, i32> {
                if guest_ctx_id != 0 && !self.ctxs.contains(&guest_ctx_id) {
                    return Err(-2);
                }
                Ok(crate::devices::virtio::venus::VenusBlobMapping {
                    host_ptr: 0x7000_0000 + (guest_res_id as usize) * 0x1000,
                    size: size as usize,
                    map_info: 1,
                })
            }
            fn blob_destroy(&mut self, _guest_res_id: u32) {}
            fn submit_cs(&mut self, _guest_ctx_id: u32, _cmd: &[u8], _w: bool) -> Result<(), i32> {
                Ok(())
            }
        }

        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 64 * 1024)]).unwrap();
        let dev = VirtioGpuDevice::<MockBackend>::new(2560, 1440).unwrap();
        let mut guard = dev.state.lock().unwrap();
        guard.resource_budget_bytes = resource_budget_for_mode(true);
        let mut venus = CountingVenus::default();

        // Create Venus context 1 (Chrome GPU process): hdr(24) + nlen(4) + context_init(4) + debug_name(64).
        let mut ctx_create = vec![0u8; CTRL_HDR_SIZE + 72];
        ctx_create[0..4].copy_from_slice(&VIRTIO_GPU_CMD_CTX_CREATE.to_le_bytes());
        ctx_create[16..20].copy_from_slice(&1u32.to_le_bytes());
        ctx_create[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8]
            .copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
            &mut guard,
            &mem,
            &ctx_create,
            None,
            Some(&mut venus),
        );
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);

        let make_create_blob = |ctx_id: u32, res_id: u32, blob_mem: u32, blob_id: u64, size: u64| {
            let mut req = vec![0u8; CTRL_HDR_SIZE + 32];
            req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB.to_le_bytes());
            req[16..20].copy_from_slice(&ctx_id.to_le_bytes());
            req[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&res_id.to_le_bytes());
            req[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8].copy_from_slice(&blob_mem.to_le_bytes());
            req[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 12].copy_from_slice(&1u32.to_le_bytes());
            req[CTRL_HDR_SIZE + 16..CTRL_HDR_SIZE + 24].copy_from_slice(&blob_id.to_le_bytes());
            req[CTRL_HDR_SIZE + 24..CTRL_HDR_SIZE + 32].copy_from_slice(&size.to_le_bytes());
            req
        };

        // 224 MiB of active YouTube video/Skia HOST3D blobs before maximizing.
        let chunk_32m = 32u64 * 1024 * 1024;
        for res_id in 1..=7 {
            let req = make_create_blob(1, res_id, 2, res_id as u64, chunk_32m);
            let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                &mut guard,
                &mem,
                &req,
                None,
                Some(&mut venus),
            );
            assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);
        }

        // Maximize to 2560x1440: 4 x 15 MiB swapchain blobs (total 284 MiB > old 256 MiB cap).
        let swapchain_15m = 15u64 * 1024 * 1024;
        for res_id in 90..=93 {
            let req = make_create_blob(0, res_id, 1, 0, swapchain_15m);
            let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                &mut guard,
                &mem,
                &req,
                None,
                Some(&mut venus),
            );
            assert_eq!(
                read_u32_le(&resp, 0),
                VIRTIO_GPU_RESP_OK_NODATA,
                "2560x1440 swapchain blob res_id={res_id} must not OOM during maximize"
            );
        }

        // Still fails closed once total exceeds the 512 MiB Venus resource cap.
        let mut next_id = 100u32;
        while guard.total_resource_bytes + (chunk_32m as usize) <= 512 * 1024 * 1024 {
            let req = make_create_blob(1, next_id, 2, next_id as u64, chunk_32m);
            let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                &mut guard,
                &mem,
                &req,
                None,
                Some(&mut venus),
            );
            assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);
            next_id += 1;
        }
        let over = make_create_blob(1, next_id, 2, next_id as u64, chunk_32m);
        let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
            &mut guard,
            &mem,
            &over,
            None,
            Some(&mut venus),
        );
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY);
    }

    #[test]
    fn test_virtio_gpu_splits_host_ram_and_vram_budgets_dynamically() {
        use crate::devices::virtio::venus::{VenusBackend, VenusBlobMapping};

        struct DgpuVenus {
            vram_budget: usize,
        }
        impl VenusBackend for DgpuVenus {
            fn get_capset_info(&mut self) -> (u32, u32) {
                (0, 16)
            }
            fn fill_caps(&mut self, _v: u32, _out: &mut [u8]) {}
            fn ctx_create(&mut self, _ctx_id: u32, _name: &[u8]) -> Result<(), i32> {
                Ok(())
            }
            fn ctx_destroy(&mut self, _ctx_id: u32) {}
            fn blob_create(
                &mut self,
                _ctx_id: u32,
                _res_id: u32,
                _blob_mem: u32,
                _blob_flags: u32,
                _blob_id: u64,
                size: u64,
            ) -> Result<VenusBlobMapping, i32> {
                Ok(VenusBlobMapping {
                    host_ptr: 0,
                    size: size as usize,
                    map_info: 0,
                })
            }
            fn blob_destroy(&mut self, _res_id: u32) {}
            fn submit_cs(&mut self, _ctx_id: u32, _cmd: &[u8], _wait: bool) -> Result<(), i32> {
                Ok(())
            }
            fn vram_budget_bytes(&self) -> usize {
                self.vram_budget
            }
        }

        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 64 * 1024)]).unwrap();
        let dev = VirtioGpuDevice::<MockBackend>::new(2560, 1440).unwrap();
        let mut guard = dev.state.lock().unwrap();
        guard.resource_budget_bytes = resource_budget_for_mode(true); // 512 MiB host RAM cap
        let mut venus = DgpuVenus {
            vram_budget: 2 * 1024 * 1024 * 1024, // 2 GiB dGPU VRAM budget
        };

        let mut ctx_create = vec![0u8; CTRL_HDR_SIZE + 72];
        ctx_create[0..4].copy_from_slice(&VIRTIO_GPU_CMD_CTX_CREATE.to_le_bytes());
        ctx_create[16..20].copy_from_slice(&1u32.to_le_bytes());
        ctx_create[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8]
            .copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
            &mut guard,
            &mem,
            &ctx_create,
            None,
            Some(&mut venus),
        );
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);

        let make_blob = |ctx_id: u32, res_id: u32, blob_mem: u32, blob_flags: u32, blob_id: u64, size: u64| {
            let mut req = vec![0u8; CTRL_HDR_SIZE + 32];
            req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB.to_le_bytes());
            req[16..20].copy_from_slice(&ctx_id.to_le_bytes());
            req[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&res_id.to_le_bytes());
            req[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8].copy_from_slice(&blob_mem.to_le_bytes());
            req[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 12].copy_from_slice(&blob_flags.to_le_bytes());
            req[CTRL_HDR_SIZE + 16..CTRL_HDR_SIZE + 24].copy_from_slice(&blob_id.to_le_bytes());
            req[CTRL_HDR_SIZE + 24..CTRL_HDR_SIZE + 32].copy_from_slice(&size.to_le_bytes());
            req
        };

        // 1) Allocate 1 GiB of non-mappable HOST3D (HOST_SHADOW) VRAM blobs:
        //    succeeds even though host-RAM cap is 512 MiB, and does NOT touch total_resource_bytes.
        let chunk_64m = 64u64 * 1024 * 1024;
        for res_id in 1..=16 {
            let req = make_blob(1, res_id, 2, 0, res_id as u64, chunk_64m);
            let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                &mut guard,
                &mem,
                &req,
                None,
                Some(&mut venus),
            );
            assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);
        }
        assert_eq!(guard.total_resource_bytes, 0);
        assert_eq!(guard.total_vram_bytes, 1024 * 1024 * 1024);

        // 2) Allocate 512 MiB of host-RAM MEM_GUEST blobs: succeeds up to 512 MiB, fails on overflow.
        for res_id in 100..=107 {
            let req = make_blob(0, res_id, 1, 1, 0, chunk_64m);
            let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
                &mut guard,
                &mem,
                &req,
                None,
                Some(&mut venus),
            );
            assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);
        }
        assert_eq!(guard.total_resource_bytes, 512 * 1024 * 1024);
        let over_host = make_blob(0, 108, 1, 1, 0, chunk_64m);
        let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
            &mut guard,
            &mem,
            &over_host,
            None,
            Some(&mut venus),
        );
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY);

        // 3) Unref one VRAM blob -> decrements total_vram_bytes, leaves total_resource_bytes intact.
        let mut unref = vec![0u8; CTRL_HDR_SIZE + 8];
        unref[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_UNREF.to_le_bytes());
        unref[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&1u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
            &mut guard,
            &mem,
            &unref,
            None,
            Some(&mut venus),
        );
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_OK_NODATA);
        assert_eq!(guard.total_vram_bytes, 1024 * 1024 * 1024 - chunk_64m as usize);
        assert_eq!(guard.total_resource_bytes, 512 * 1024 * 1024);
    }

    #[test]
    fn test_virtio_gpu_uapi_opcodes_match_linux_header() {
        // Values from Linux include/uapi/linux/virtio_gpu.h
        assert_eq!(VIRTIO_GPU_CMD_GET_CAPSET_INFO, 0x0108);
        assert_eq!(VIRTIO_GPU_CMD_GET_CAPSET, 0x0109);
        assert_eq!(VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, 0x010C);
        assert_eq!(VIRTIO_GPU_CMD_SET_SCANOUT_BLOB, 0x010D);
        assert_eq!(VIRTIO_GPU_CMD_CTX_CREATE, 0x0200);
        assert_eq!(VIRTIO_GPU_CMD_SUBMIT_3D, 0x0207);
        assert_eq!(VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB, 0x0208);
        assert_eq!(VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB, 0x0209);
        assert_eq!(VIRTIO_GPU_RESP_OK_MAP_INFO, 0x1106);

        // Verify VIRTIO_RING_F_EVENT_IDX is advertised so Linux coalesces doorbell kicks.
        let dev = VirtioGpuDevice::<MockBackend>::new(1280, 720).unwrap();
        let guard = dev.state.lock().unwrap();
        assert_ne!(guard.config.device_features & (1u64 << VIRTIO_RING_F_EVENT_IDX), 0);
    }

    #[test]
    fn test_virtio_gpu_2d_3d_reject_blob_collision_and_unknown_unref_detach() {
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 64 * 1024)]).unwrap();
        let dev = VirtioGpuDevice::<MockBackend>::new(640, 480).unwrap();
        let mut guard = dev.state.lock().unwrap();

        // Pre-populate a blob with res_id = 42.
        guard.blobs.insert(
            42,
            GpuBlobResource {
                ctx_id: 0,
                size: 4096,
                host_ptr: 0x1000,
                map_info: 1,
                mapped_offset: None,
                is_vram_shadow: false,
            },
        );

        // 1) RESOURCE_CREATE_2D with colliding blob ID 42 must fail.
        let mut create_2d = vec![0u8; CTRL_HDR_SIZE + 16];
        create_2d[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_2D.to_le_bytes());
        create_2d[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&42u32.to_le_bytes());
        create_2d[CTRL_HDR_SIZE + 4..CTRL_HDR_SIZE + 8]
            .copy_from_slice(&VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM.to_le_bytes());
        create_2d[CTRL_HDR_SIZE + 8..CTRL_HDR_SIZE + 12].copy_from_slice(&16u32.to_le_bytes());
        create_2d[CTRL_HDR_SIZE + 12..CTRL_HDR_SIZE + 16].copy_from_slice(&16u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(&mut guard, &mem, &create_2d, None, None);
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);

        // 2) RESOURCE_CREATE_3D with colliding blob ID 42 must fail.
        let mut virgl = MockVirgl::default();
        let mut create_3d = vec![0u8; CTRL_HDR_SIZE + 48];
        create_3d[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_3D.to_le_bytes());
        create_3d[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&42u32.to_le_bytes());
        create_3d[CTRL_HDR_SIZE + 16..CTRL_HDR_SIZE + 20].copy_from_slice(&16u32.to_le_bytes());
        create_3d[CTRL_HDR_SIZE + 20..CTRL_HDR_SIZE + 24].copy_from_slice(&16u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
            &mut guard,
            &mem,
            &create_3d,
            Some(&mut virgl),
            None,
        );
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID);

        // 3) RESOURCE_UNREF and RESOURCE_DETACH_BACKING for unknown res_id 999 must return
        //    INVALID_RESOURCE_ID without invoking virgl.
        let mut unref = vec![0u8; CTRL_HDR_SIZE + 8];
        unref[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_UNREF.to_le_bytes());
        unref[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&999u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
            &mut guard,
            &mem,
            &unref,
            Some(&mut virgl),
            None,
        );
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID);
        assert!(virgl.ops.is_empty());

        let mut detach = vec![0u8; CTRL_HDR_SIZE + 8];
        detach[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING.to_le_bytes());
        detach[CTRL_HDR_SIZE..CTRL_HDR_SIZE + 4].copy_from_slice(&999u32.to_le_bytes());
        let resp = VirtioGpuDevice::handle_ctrl_cmd_with_venus(
            &mut guard,
            &mem,
            &detach,
            Some(&mut virgl),
            None,
        );
        assert_eq!(read_u32_le(&resp, 0), VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID);
        assert!(virgl.ops.is_empty());
    }

    #[test]
    fn test_virtio_gpu_worker_reset_is_synchronous_and_queue_notify_nonblocking() {
        let mut dev = VirtioGpuDevice::<MockBackend>::new(640, 480).unwrap();
        let state = Arc::clone(&dev.state);
        let wake = Arc::clone(&dev.wake);
        let stop = Arc::clone(&dev.stop);
        let handle = thread::spawn(move || {
            let mut virgl: Option<Box<dyn VirglBackend>> = None;
            let mut venus: Option<Box<dyn VenusBackend>> = None;
            VirtioGpuDevice::<MockBackend>::worker_loop(state, wake, stop, &mut virgl, &mut venus);
        });
        dev.worker = Some(handle);

        // Insert a resource and hold `state` lock while calling `queue_notify` -> must not deadlock.
        {
            let state_arc = Arc::clone(&dev.state);
            let mut guard = state_arc.lock().unwrap();
            guard.resources.insert(
                7,
                GpuResource2d {
                    width: 16,
                    height: 16,
                    format: VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM,
                    byte_size: 1024,
                    pixels: vec![0; 1024],
                    backing: Vec::new(),
                },
            );
            guard.total_resource_bytes = 1024;
            // Calling queue_notify while state is locked must return immediately (M-9).
            dev.queue_notify(GPU_CONTROL_Q as u32);
        }

        // Calling reset() must block until worker finishes clearing resources (H-3).
        dev.reset().unwrap();
        let guard = dev.state.lock().unwrap();
        assert!(guard.resources.is_empty());
        assert_eq!(guard.total_resource_bytes, 0);
    }
}
