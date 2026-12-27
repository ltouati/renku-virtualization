// SPDX-License-Identifier: MIT
//! Runtime `dlopen` wrapper around `libvenus_transport.so` for VirtIO-GPU
//! `CAPSET_VENUS` (`CONTEXT_INIT` + `RESOURCE_BLOB`) passthrough to RenkuOS `gpu_microvm`.
//!
//! Keeps `vmm` free of a link-time dependency on `renku-venus` while enabling native
//! Vulkan 1.3/1.4 (`VIRTIO_GPU_CAPSET_VENUS = 4`) and zero-copy host-visible BAR2
//! blob mappings whenever `gpu_microvm` advertises `VENUS_FEAT_VIRGL_VENUS`.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::system::backend::HypervisorBackend;
use crate::system::machine::MachineHandleGuard;

/// VirtIO-GPU capset ID for Venus (`VIRGL_RENDERER_CAPSET_VENUS = 4`).
pub const VIRTIO_GPU_CAPSET_VENUS: u32 = 4;

/// `VENUS_FEAT_VIRGL_VENUS` from `renku-venus/include/graphics/venus/venus_protocol.h`.
pub const VENUS_FEAT_VIRGL_VENUS: u32 = 1 << 0;
/// VirtIO-GPU UAPI guest blob flag allowlist (`MAPPABLE | SHAREABLE | CROSS_DEVICE`).
const VIRTIO_GPU_BLOB_FLAG_MASK: u32 = 0x7;
/// `VENUS_BLOB_FLAG_EXACT_RES_ID` from `renku-venus/include/graphics/venus/venus_protocol.h`.
pub const VENUS_BLOB_FLAG_EXACT_RES_ID: u32 = 1 << 3;
/// `VENUS_BLOB_FLAG_HOST_SHADOW` from `renku-venus/include/graphics/venus/venus_protocol.h`.
pub const VENUS_BLOB_FLAG_HOST_SHADOW: u32 = 1 << 16;
/// `VENUS_BLOB_MEM_HOST3D` from `renku-venus/include/graphics/venus/venus_protocol.h`.
pub const VENUS_BLOB_MEM_HOST3D: u32 = 2;
/// `VENUS_BLOB_FLAG_MAPPABLE` from `renku-venus/include/graphics/venus/venus_protocol.h`.
pub const VENUS_BLOB_FLAG_MAPPABLE: u32 = 1 << 0;
/// `VENUS_CTX_FLAG_VIRGL_VENUS` from `renku-venus/include/graphics/venus/venus_protocol.h`.
pub const VENUS_CTX_FLAG_VIRGL_VENUS: u32 = 1 << 0;
/// `VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU` / `DISCRETE_GPU` from Vulkan spec.
pub const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
pub const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
/// Default VRAM budget for non-mappable `HOST3D` (`HOST_SHADOW`) blobs on integrated GPUs
/// (shared with `gpu_microvm` 1.5 GiB RAM).
pub const DEFAULT_IGPU_VRAM_BUDGET_BYTES: usize = 512 * 1024 * 1024;
/// Upper bound on iGPU VRAM budget so shared-RAM GPUs never OOM `gpu_microvm`.
pub const MAX_IGPU_VRAM_BUDGET_BYTES: usize = 768 * 1024 * 1024;
/// Default VRAM budget for discrete GPUs when `libvenus_transport.so` does not yet export
/// `venus_client_get_vram_bytes` (e.g. RTX 3050 8 GiB).
pub const DEFAULT_DGPU_VRAM_BUDGET_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Hard ceiling on discrete GPU VRAM budget to bound guest-to-host DoS.
pub const MAX_DGPU_VRAM_BUDGET_BYTES: usize = 16 * 1024 * 1024 * 1024;

/// Compute the VirtIO-GPU VRAM budget for non-mappable `HOST3D` (`HOST_SHADOW`) blobs
/// from `VenusRspHello::vk_device_type` and an optional `DEVICE_LOCAL` heap size query.
///
/// - Discrete GPUs (`VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU`): 75% of queried `DEVICE_LOCAL`
///   VRAM clamped to `[512 MiB, 16 GiB]`, or `2 GiB` when the heap size is not reported.
/// - Integrated / virtual / CPU GPUs: 75% of queried heap clamped to `[256 MiB, 768 MiB]`
///   (safe fraction of `gpu_microvm` 1.5 GiB RAM), or `512 MiB` when not reported.
pub fn compute_venus_vram_budget(
    vk_device_type: u32,
    device_local_heap_bytes: Option<u64>,
) -> usize {
    if vk_device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU {
        match device_local_heap_bytes {
            Some(vram) if vram > 0 => {
                let target = (vram / 4).saturating_mul(3);
                let target_usize = usize::try_from(target).unwrap_or(MAX_DGPU_VRAM_BUDGET_BYTES);
                target_usize.clamp(DEFAULT_IGPU_VRAM_BUDGET_BYTES, MAX_DGPU_VRAM_BUDGET_BYTES)
            }
            _ => DEFAULT_DGPU_VRAM_BUDGET_BYTES,
        }
    } else {
        match device_local_heap_bytes {
            Some(vram) if vram > 0 => {
                let target = (vram / 4).saturating_mul(3);
                let target_usize = usize::try_from(target).unwrap_or(MAX_IGPU_VRAM_BUDGET_BYTES);
                target_usize.clamp(256 * 1024 * 1024, MAX_IGPU_VRAM_BUDGET_BYTES)
            }
            _ => DEFAULT_IGPU_VRAM_BUDGET_BYTES,
        }
    }
}
/// `VENUS_BLOB_SYNC_TO_DEVICE` / `FROM_DEVICE` directions for spilled HOST3D blobs.
const VENUS_BLOB_SYNC_TO_DEVICE: u32 = 1;
const VENUS_BLOB_SYNC_FROM_DEVICE: u32 = 2;
const VENUS_BLOB_EXPORT_FLAG_DELEGATE_PID: u32 = 1 << 31;
const VENUS_BLOB_EXPORT_DELEGATE_PID_MASK: u32 = 0x7FFF_FFFF;
pub const DEFAULT_VENUS_SCANOUT_SOCK: &str = "/tmp/rsl-venus-scanout.sock";

/// VirtIO-GPU PCI host-visible shared memory BAR2 default GPA & size (512 MiB, 64-bit aligned).
/// Placed in 64-bit high-MMIO at `0x4_0000_0000..0x4_2000_0000` (16 GiB) well above
/// guest RAM, Modern PCI BAR0s (`0xE000_0000`), IVSHMEM (`0xE400_0000`),
/// IOAPIC (`0xFEC0_0000`), and LAPIC (`0xFEE0_0000`).
pub const VIRTIO_GPU_SHM_BAR2_GPA: u64 = 0x4_0000_0000;
pub const VIRTIO_GPU_SHM_BAR2_SIZE: u64 = 512 * 1024 * 1024;
/// Matches `VIRTIO_GPU_SHM_ID_HOST_VISIBLE = 1` in `include/uapi/linux/virtio_gpu.h`
/// (`0` is `VIRTIO_GPU_SHM_ID_UNDEFINED`).
pub const VIRTIO_GPU_SHM_ID_HOST_VISIBLE: u8 = 1;

/// `NVMM_PROT_READ | NVMM_PROT_WRITE` (never `NVMM_PROT_EXEC` for GPU blob memory).
const NVMM_PROT_RW: i32 = 0x1 | 0x2;

const VENUS_CAPSET_MAX_DATA: usize = 1024;
const VENUS_MAX_INLINE_CS: usize = 60 * 1024;

// ---------------------------------------------------------------------------
// Exact `renku-venus` C ABI structs (`venus_protocol.h` / `venus_client.h`)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct VenusRspHello {
    protocol_version: u32,
    server_features: u32,
    max_contexts: u32,
    vk_api_version: u32,
    vk_driver_version: u32,
    vk_vendor_id: u32,
    vk_device_id: u32,
    vk_device_type: u32,
    device_name: [u8; 128],
    backend_name: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VenusRspGetCapset {
    capset_id: u32,
    capset_version: u32,
    data_size: u32,
    reserved: u32,
    data: [u8; VENUS_CAPSET_MAX_DATA],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct VenusBlob {
    resource_id: u32,
    shm_offset: u64,
    size: u64,
    host_ptr: *mut c_void,
}

const _: () = {
    assert!(std::mem::size_of::<VenusRspHello>() == 192);
    assert!(std::mem::size_of::<VenusRspGetCapset>() == 16 + VENUS_CAPSET_MAX_DATA);
    assert!(std::mem::size_of::<VenusBlob>() == 32);
};

// ---------------------------------------------------------------------------
// Host-visible blob EPT/NPT mapper abstraction (ISP + DIP)
// ---------------------------------------------------------------------------

/// Narrow capability for mapping/unmapping page-aligned host virtual memory into
/// the guest's VirtIO-GPU host-visible PCI BAR2 GPA window (read/write, non-exec).
pub trait HostBlobMapper: Send + Sync {
    /// Map `[hva, hva + size)` at `gpa` (read/write, non-executable).
    ///
    /// # Safety
    /// Caller must ensure `[hva, hva + size)` is a valid, page-aligned host mapping
    /// that stays alive until `unmap_blob` is called.
    unsafe fn map_blob(&self, hva: usize, gpa: u64, size: usize) -> Result<(), i32>;

    /// Unmap `[hva, hva + size)` from `gpa`.
    ///
    /// # Safety
    /// Must match a prior successful `map_blob(hva, gpa, size)`.
    unsafe fn unmap_blob(&self, hva: usize, gpa: u64, size: usize) -> Result<(), i32>;
}

/// Returns `true` when the host NVMM runtime supports attaching an existing shared
/// memory area (`nvmm_hva_attach`) without overwriting it with a fresh anonymous
/// `os_vmobj`. On current RenkuOS kernels where only `nvmm_hva_map` exists, calling
/// `nvmm_hva_map` on `venus_shm_xfer` replaces the shared mapping with private RAM
/// and `nvmm_hva_unmap` unmaps it from `vmm-cli`, causing `SIGSEGV` in `memset`.
pub fn host_supports_shared_blob_mapping() -> bool {
    std::env::var_os("RENKU_VENUS_FORCE_BAR2").is_some()
        || crate::system::backend::NvmmBackend::has_hva_attach()
}

#[cfg(target_os = "haiku")]
#[repr(C)]
struct HaikuAreaInfo {
    area: i32,
    name: [c_char; 32],
    size: usize,
    lock: u32,
    protection: u32,
    team: i32,
    ram_size: u32,
    copy_count: u32,
    in_count: u32,
    out_count: u32,
    address: *mut c_void,
}

#[cfg(target_os = "haiku")]
unsafe extern "C" {
    fn area_for(addr: *const c_void) -> i32;
    fn _get_area_info(id: i32, info: *mut HaikuAreaInfo, size: usize) -> i32;
}

/// Resolve the enclosing Haiku OS area `(base_hva, area_size)` for `hva..hva+size`
/// so multiple blobs inside the same area (`venus_shm_xfer` or
/// `venus_host_shadow_pool`) share a single NVMM `hmapping` slot.
fn resolve_attach_range(hva: usize, size: usize) -> (usize, usize) {
    #[cfg(target_os = "haiku")]
    {
        let id = unsafe { area_for(hva as *const c_void) };
        if id >= 0 {
            let mut info: HaikuAreaInfo = unsafe { std::mem::zeroed() };
            let rc = unsafe { _get_area_info(id, &mut info, std::mem::size_of::<HaikuAreaInfo>()) };
            let base = info.address as usize;
            if rc == 0
                && base != 0
                && hva >= base
                && info.size >= size
                && (hva - base) <= info.size - size
            {
                return (base, info.size);
            }
        }
    }
    (hva, size)
}

struct AttachedArea {
    base_hva: usize,
    size: usize,
    refcount: usize,
}

/// Production `HostBlobMapper` backed by NVMM `hva_attach`/`gpa_map` and `gpa_unmap`/`hva_unmap`.
/// Refcounts enclosing Haiku areas so all blobs inside `venus_shm_xfer` and
/// `venus_host_shadow_pool` share 2 NVMM `hmapping` slots total instead of
/// exhausting the kernel's `NVMM_MAX_HMAPPINGS` limit.
pub struct NvmmBlobMapper<B: HypervisorBackend> {
    backend: Arc<B>,
    mach: Arc<MachineHandleGuard<B>>,
    attached: Mutex<Vec<AttachedArea>>,
}

impl<B: HypervisorBackend> NvmmBlobMapper<B> {
    pub fn new(backend: Arc<B>, mach: Arc<MachineHandleGuard<B>>) -> Self {
        Self {
            backend,
            mach,
            attached: Mutex::new(Vec::new()),
        }
    }
}

impl<B: HypervisorBackend> HostBlobMapper for NvmmBlobMapper<B> {
    unsafe fn map_blob(&self, hva: usize, gpa: u64, size: usize) -> Result<(), i32> {
        let (attach_base, attach_size) = resolve_attach_range(hva, size);
        {
            let mut attached = self.attached.lock().expect("Poisoned attached lock");
            if let Some(entry) = attached
                .iter_mut()
                .find(|e| e.base_hva == attach_base && e.size == attach_size)
            {
                entry.refcount += 1;
            } else {
                let rc = unsafe { self.backend.hva_attach(&self.mach, attach_base, attach_size) };
                if rc != 0 {
                    log::debug!(
                        "VirtIO-GPU Venus: hva_attach(base={attach_base:#x}, size={attach_size:#x}, hva={hva:#x}, gpa={gpa:#x}) failed rc={rc}"
                    );
                    return Err(rc);
                }
                attached.push(AttachedArea {
                    base_hva: attach_base,
                    size: attach_size,
                    refcount: 1,
                });
            }
        }
        let rc = unsafe { self.backend.gpa_map(&self.mach, hva, gpa, size, NVMM_PROT_RW) };
        if rc != 0 {
            log::debug!(
                "VirtIO-GPU Venus: gpa_map(hva={hva:#x}, gpa={gpa:#x}, size={size:#x}) failed rc={rc}"
            );
            let mut attached = self.attached.lock().expect("Poisoned attached lock");
            if let Some(idx) = attached
                .iter()
                .position(|e| e.base_hva == attach_base && e.size == attach_size)
            {
                attached[idx].refcount -= 1;
                if attached[idx].refcount == 0 {
                    attached.remove(idx);
                    let _ = unsafe { self.backend.hva_unmap(&self.mach, attach_base, attach_size) };
                }
            }
            return Err(rc);
        }
        Ok(())
    }

    unsafe fn unmap_blob(&self, hva: usize, gpa: u64, size: usize) -> Result<(), i32> {
        let rc1 = unsafe { self.backend.gpa_unmap(&self.mach, hva, gpa, size) };
        let mut rc2 = 0i32;
        let mut attached = self.attached.lock().expect("Poisoned attached lock");
        if let Some(idx) = attached.iter().position(|e| {
            hva >= e.base_hva && size <= e.size && (hva - e.base_hva) <= e.size - size
        }) {
            attached[idx].refcount -= 1;
            if attached[idx].refcount == 0 {
                let entry = attached.remove(idx);
                rc2 = unsafe { self.backend.hva_unmap(&self.mach, entry.base_hva, entry.size) };
            }
        } else {
            rc2 = unsafe { self.backend.hva_unmap(&self.mach, hva, size) };
        }
        if rc1 != 0 {
            Err(rc1)
        } else if rc2 != 0 {
            Err(rc2)
        } else {
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Venus GPU backend trait (DIP — mockable in unit tests)
// ---------------------------------------------------------------------------

/// Descriptor for a host-visible Venus blob returned by `VenusBackend::blob_create`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VenusBlobMapping {
    pub host_ptr: usize,
    pub size: usize,
    /// VirtIO-GPU map cache type (`1 = VIRTIO_GPU_MAP_CACHE_CACHED`).
    pub map_info: u32,
}

/// Abstract Venus 3D/Vulkan backend for VirtIO-GPU `CAPSET_VENUS` contexts & blobs.
pub trait VenusBackend: Send {
    fn get_capset_info(&mut self) -> (u32, u32);
    fn fill_caps(&mut self, version: u32, out: &mut [u8]);
    fn ctx_create(&mut self, guest_ctx_id: u32, name: &[u8]) -> Result<(), i32>;
    fn ctx_destroy(&mut self, guest_ctx_id: u32);
    fn blob_create(
        &mut self,
        guest_ctx_id: u32,
        guest_res_id: u32,
        blob_mem: u32,
        blob_flags: u32,
        blob_id: u64,
        size: u64,
    ) -> Result<VenusBlobMapping, i32>;
    fn blob_destroy(&mut self, guest_res_id: u32);
    fn blob_attach(&mut self, _guest_ctx_id: u32, _guest_res_id: u32) -> Result<(), i32> {
        Ok(())
    }
    fn blob_detach(&mut self, _guest_ctx_id: u32, _guest_res_id: u32) {}
    fn submit_cs(&mut self, guest_ctx_id: u32, cmd: &[u8], wait_reply: bool) -> Result<(), i32>;
    /// Maximum aggregate byte budget for non-mappable `HOST3D` (`HOST_SHADOW`) blobs
    /// that live in GPU VRAM rather than host/BAR4 RAM.
    fn vram_budget_bytes(&self) -> usize {
        DEFAULT_IGPU_VRAM_BUDGET_BYTES
    }
}

// ---------------------------------------------------------------------------
// Dynamic `libvenus_transport.so` backend
// ---------------------------------------------------------------------------

type FnConnect = unsafe extern "C" fn(*const c_char, *const c_char, *mut *mut c_void) -> c_int;
type FnDisconnect = unsafe extern "C" fn(*mut c_void);
type FnInfo = unsafe extern "C" fn(*mut c_void) -> *const VenusRspHello;
type FnGetVramBytes = unsafe extern "C" fn(*mut c_void, *mut u64) -> c_int;
type FnGetCapset =
    unsafe extern "C" fn(*mut c_void, u32, u32, *mut VenusRspGetCapset) -> c_int;
type FnCtxCreateEx =
    unsafe extern "C" fn(*mut c_void, u32, u32, *const c_char, *mut u32) -> c_int;
type FnCtxDestroy = unsafe extern "C" fn(*mut c_void, u32) -> c_int;
type FnBlobCreate =
    unsafe extern "C" fn(*mut c_void, u32, u32, u32, u64, u64, *mut VenusBlob) -> c_int;
type FnBlobCreateWithId =
    unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u64, u64, *mut VenusBlob) -> c_int;
type FnBlobDestroy = unsafe extern "C" fn(*mut c_void, u32, *mut VenusBlob) -> c_int;
type FnBlobAttachDetach = unsafe extern "C" fn(*mut c_void, u32, u32) -> c_int;
#[repr(C)]
#[derive(Clone, Copy)]
struct VenusCmdBlobExportScanout {
    resource_id: u32,
    width: u32,
    height: u32,
    stride: u32,
    drm_format: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VenusRspBlobExportScanout {
    resource_id: u32,
    scanout_token: u32,
    fd_type: u32,
    reserved: u32,
}

type FnBlobSync =
    unsafe extern "C" fn(*mut c_void, u32, *const VenusBlob, u32, u64, u64) -> c_int;
type FnBlobExportScanout = unsafe extern "C" fn(
    *mut c_void,
    u32,
    *const VenusCmdBlobExportScanout,
    *mut VenusRspBlobExportScanout,
) -> c_int;
type FnSubmitCs = unsafe extern "C" fn(
    *mut c_void,
    u32,
    *const VenusBlob,
    u64,
    *const c_void,
    u32,
    u32,
    bool,
    *mut u64,
) -> c_int;
type FnWaitFence = unsafe extern "C" fn(*mut c_void, u64, u32) -> c_int;

struct VenusFns {
    dl: *mut c_void,
    disconnect: FnDisconnect,
    get_capset: FnGetCapset,
    ctx_create_ex: FnCtxCreateEx,
    ctx_destroy: FnCtxDestroy,
    blob_create: FnBlobCreate,
    blob_create_with_id: Option<FnBlobCreateWithId>,
    blob_destroy: FnBlobDestroy,
    blob_attach: Option<FnBlobAttachDetach>,
    blob_detach: Option<FnBlobAttachDetach>,
    blob_sync: Option<FnBlobSync>,
    blob_export_scanout: Option<FnBlobExportScanout>,
    submit_cs: FnSubmitCs,
    wait_fence: Option<FnWaitFence>,
}

impl Drop for VenusFns {
    fn drop(&mut self) {
        if !self.dl.is_null() {
            unsafe { libc::dlclose(self.dl) };
            self.dl = ptr::null_mut();
        }
    }
}

struct OwnedVenusBlob {
    host_ctx_id: u32,
    blob: VenusBlob,
    /// True only when a mappable HOST3D device blob spilled out of BAR4 SHM
    /// into a host-RAM shadow area (`shm_offset == 0`) and therefore needs
    /// explicit `venus_client_blob_sync` around `submit_cs`. Direct BAR4 blobs
    /// (`shm_offset != 0`) are synced locally inside `venus_guestd` with zero IPC.
    needs_spilled_sync: bool,
    /// Last-synced host-RAM snapshot for dirty-range detection on spilled BOs,
    /// avoiding redundant multi-MiB bounce IPCs for unchanged buffers.
    sync_shadow: Vec<u8>,
}

struct ScanoutBlobEntry {
    host_ctx_id: u32,
    host_res_id: u32,
    cached_key: Option<(u32, u32, u32, u32, u32)>,
    cached_token: u32,
}

struct ScanoutBridgeState {
    client: *mut c_void,
    export_fn: Option<FnBlobExportScanout>,
    blobs: HashMap<u32, ScanoutBlobEntry>,
}

// SAFETY: `client` is guarded by `ScanoutBridgeState`'s Mutex and cleared before `disconnect`.
unsafe impl Send for ScanoutBridgeState {}

struct ScanoutBridge {
    stop: AtomicBool,
    sock_path: PathBuf,
    client_lock: Arc<Mutex<()>>,
    state: Mutex<ScanoutBridgeState>,
}

impl ScanoutBridge {
    fn start(
        client: *mut c_void,
        export_fn: Option<FnBlobExportScanout>,
        client_lock: Arc<Mutex<()>>,
    ) -> (Arc<Self>, Option<JoinHandle<()>>) {
        let sock_path = std::env::var("RENKU_RSL_SCANOUT_SOCK")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(DEFAULT_VENUS_SCANOUT_SOCK));
        let bridge = Arc::new(Self {
            stop: AtomicBool::new(false),
            sock_path,
            client_lock,
            state: Mutex::new(ScanoutBridgeState {
                client,
                export_fn,
                blobs: HashMap::new(),
            }),
        });
        let handle = if export_fn.is_some() {
            let b = Arc::clone(&bridge);
            std::thread::Builder::new()
                .name("vmm-venus-scanout".into())
                .spawn(move || b.serve_loop())
                .ok()
        } else {
            None
        };
        (bridge, handle)
    }

    fn serve_loop(&self) {
        let listener = match crate::devices::virtio::bind_private_unix_listener(&self.sock_path) {
            Ok(l) => l,
            Err(e) => {
                log::warn!(
                    "VirtIO-GPU Venus: failed to bind scanout bridge at {}: {e}",
                    self.sock_path.display()
                );
                return;
            }
        };
        let _ = listener.set_nonblocking(true);
        let listen_fd = listener.as_raw_fd();
        while !self.stop.load(Ordering::Acquire) {
            let mut pfd = libc::pollfd {
                fd: listen_fd,
                events: libc::POLLIN,
                revents: 0,
            };
            let prc = unsafe { libc::poll(&mut pfd, 1, 50) };
            if prc < 0 {
                if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                break;
            }
            if prc == 0 {
                continue;
            }
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                    let mut req = [0u8; 24];
                    while !self.stop.load(Ordering::Acquire) && stream.read_exact(&mut req).is_ok() {
                        let guest_res_id = u32::from_le_bytes([req[0], req[1], req[2], req[3]]);
                        let width = u32::from_le_bytes([req[4], req[5], req[6], req[7]]);
                        let height = u32::from_le_bytes([req[8], req[9], req[10], req[11]]);
                        let stride = u32::from_le_bytes([req[12], req[13], req[14], req[15]]);
                        let drm_format = u32::from_le_bytes([req[16], req[17], req[18], req[19]]);
                        let delegate_pid = u32::from_le_bytes([req[20], req[21], req[22], req[23]]);
                        let (rc, tok) = self.export_scanout(
                            guest_res_id,
                            width,
                            height,
                            stride,
                            drm_format,
                            delegate_pid,
                        );
                        let mut rsp = [0u8; 8];
                        rsp[0..4].copy_from_slice(&rc.to_le_bytes());
                        rsp[4..8].copy_from_slice(&tok.to_le_bytes());
                        if stream.write_all(&rsp).is_err() {
                            break;
                        }
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => continue,
                Err(_) => break,
            }
        }
        let _ = std::fs::remove_file(&self.sock_path);
    }

    fn export_scanout(
        &self,
        guest_res_id: u32,
        width: u32,
        height: u32,
        stride: u32,
        drm_format: u32,
        delegate_pid: u32,
    ) -> (i32, u32) {
        // Lock order: `client_lock` -> `state` (DynVenusBackend never nests them).
        let _client_guard = match self.client_lock.lock() {
            Ok(g) => g,
            Err(_) => return (-5, 0),
        };
        let mut st = match self.state.lock() {
            Ok(g) => g,
            Err(_) => return (-5, 0),
        };
        let (client, Some(export_fn)) = (st.client, st.export_fn) else {
            return (-19, 0);
        };
        if client.is_null() {
            return (-19, 0);
        }
        let Some(entry) = st.blobs.get_mut(&guest_res_id) else {
            return (-2, 0);
        };
        let key = (width, height, stride, drm_format, delegate_pid);
        if entry.cached_token != 0 && entry.cached_key == Some(key) {
            return (0, entry.cached_token);
        }
        let flags = if delegate_pid != 0 {
            VENUS_BLOB_EXPORT_FLAG_DELEGATE_PID | (delegate_pid & VENUS_BLOB_EXPORT_DELEGATE_PID_MASK)
        } else {
            0
        };
        let cmd = VenusCmdBlobExportScanout {
            resource_id: entry.host_res_id,
            width,
            height,
            stride,
            drm_format,
            flags,
        };
        let mut rsp = VenusRspBlobExportScanout::default();
        let rc = unsafe { export_fn(client, entry.host_ctx_id, &cmd, &mut rsp) };
        if rc == 0 && rsp.scanout_token != 0 {
            entry.cached_key = Some(key);
            entry.cached_token = rsp.scanout_token;
            (0, rsp.scanout_token)
        } else {
            (if rc != 0 { rc } else { -5 }, 0)
        }
    }
}

/// Copy `dst.len()` bytes from guest-shared memory `src` using relaxed atomic byte loads
/// instead of constructing a Rust `&[u8]` slice (which is UB under concurrent guest vCPU writes).
///
/// # Safety
/// `src` must be valid for reads of `dst.len()` bytes for the duration of the call.
unsafe fn copy_guest_shared_bytes(src: *const u8, dst: &mut [u8]) {
    for (i, slot) in dst.iter_mut().enumerate() {
        // SAFETY: Caller guarantees `src..src + dst.len()` is mapped and readable.
        *slot = unsafe { AtomicU8::from_ptr(src.add(i) as *mut u8).load(Ordering::Relaxed) };
    }
}

/// Live `libvenus_transport.so` client driving `CAPSET_VENUS` for VirtIO-GPU.
pub struct DynVenusBackend {
    fns: VenusFns,
    client: *mut c_void,
    client_lock: Arc<Mutex<()>>,
    capset_version: u32,
    capset_data: Vec<u8>,
    /// Maps guest VirtIO-GPU `ctx_id` -> host `venus_client` `ctx_id`.
    ctx_map: HashMap<u32, u32>,
    /// Maps guest VirtIO-GPU `resource_id` -> owned host `VenusBlob`.
    blob_map: HashMap<u32, OwnedVenusBlob>,
    scanout_bridge: Arc<ScanoutBridge>,
    scanout_thread: Option<JoinHandle<()>>,
    /// Dynamic VRAM budget for non-mappable `HOST3D` (`HOST_SHADOW`) blobs.
    vram_budget: usize,
}

// SAFETY: `DynVenusBackend` is owned exclusively by the VirtIO-GPU worker thread.
unsafe impl Send for DynVenusBackend {}

impl DynVenusBackend {
    /// Attempt to load `libvenus_transport.so`, connect to `gpu_microvm`, verify
    /// `VENUS_FEAT_VIRGL_VENUS`, and fetch the `CAPSET_VENUS` capability payload.
    pub fn try_connect() -> Result<Box<dyn VenusBackend>, String> {
        if !host_supports_shared_blob_mapping() {
            return Err(
                "host NVMM lacks nvmm_hva_attach for shared BAR2 Venus blobs (set RENKU_VENUS_FORCE_BAR2=1 to override)"
                    .into(),
            );
        }
        let lib_candidates = [
            "libvenus_transport.so",
            "/boot/system/lib/libvenus_transport.so",
        ];
        let mut dl: *mut c_void = ptr::null_mut();
        for lib in lib_candidates {
            if let Ok(c) = CString::new(lib) {
                let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                if !h.is_null() {
                    dl = h;
                    break;
                }
            }
        }
        if dl.is_null() {
            return Err("libvenus_transport.so not found".into());
        }

        unsafe fn load<T>(dl: *mut c_void, name: &CStr) -> Result<T, String> {
            let p = unsafe { libc::dlsym(dl, name.as_ptr()) };
            if p.is_null() {
                return Err(format!("missing symbol '{}'", name.to_string_lossy()));
            }
            Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
        }

        let loaded = unsafe {
            (|| -> Result<(FnConnect, FnInfo, Option<FnGetVramBytes>, VenusFns), String> {
                let connect: FnConnect = load(dl, c"venus_client_connect")?;
                let info: FnInfo = load(dl, c"venus_client_info")?;
                let get_vram_bytes: Option<FnGetVramBytes> =
                    load(dl, c"venus_client_get_vram_bytes").ok();
                let fns = VenusFns {
                    dl,
                    disconnect: load(dl, c"venus_client_disconnect")?,
                    get_capset: load(dl, c"venus_client_get_capset")?,
                    ctx_create_ex: load(dl, c"venus_client_ctx_create_ex")?,
                    ctx_destroy: load(dl, c"venus_client_ctx_destroy")?,
                    blob_create: load(dl, c"venus_client_blob_create")?,
                    blob_create_with_id: load(dl, c"venus_client_blob_create_with_id").ok(),
                    blob_destroy: load(dl, c"venus_client_blob_destroy")?,
                    blob_attach: load(dl, c"venus_client_blob_attach").ok(),
                    blob_detach: load(dl, c"venus_client_blob_detach").ok(),
                    blob_sync: load(dl, c"venus_client_blob_sync").ok(),
                    blob_export_scanout: load(dl, c"venus_client_blob_export_scanout").ok(),
                    submit_cs: load(dl, c"venus_client_submit_cs")?,
                    wait_fence: load(dl, c"venus_client_wait_fence").ok(),
                };
                Ok((connect, info, get_vram_bytes, fns))
            })()
        };
        let (connect, info, get_vram_bytes, fns) = match loaded {
            Ok(v) => v,
            Err(e) => {
                unsafe { libc::dlclose(dl) };
                return Err(e);
            }
        };

        let mut sock_candidates: Vec<String> = Vec::new();
        if let Ok(env_sock) = std::env::var("RENKU_VENUS_SOCKET")
            && !env_sock.is_empty()
        {
            sock_candidates.push(env_sock);
        }
        for s in ["/var/run/venus/renku-venus.sock", "/tmp/renku-venus.sock"] {
            if !sock_candidates.iter().any(|c| c == s) {
                sock_candidates.push(s.to_string());
            }
        }

        let mut client: *mut c_void = ptr::null_mut();
        for sock in &sock_candidates {
            if !std::path::Path::new(sock).exists() {
                continue;
            }
            let Ok(csock) = CString::new(sock.as_str()) else {
                continue;
            };
            let mut c: *mut c_void = ptr::null_mut();
            let rc = unsafe { connect(csock.as_ptr(), c"vmm-virtio-gpu".as_ptr(), &mut c) };
            if rc == 0 && !c.is_null() {
                client = c;
                break;
            }
        }
        if client.is_null() {
            return Err("venus_client_connect failed (gpu_microvm unreachable)".into());
        }

        let hello = unsafe { info(client) };
        let (features, vk_device_type) = if !hello.is_null() {
            unsafe { ((*hello).server_features, (*hello).vk_device_type) }
        } else {
            (0, 0)
        };
        if (features & VENUS_FEAT_VIRGL_VENUS) == 0 {
            unsafe { (fns.disconnect)(client) };
            return Err("gpu_microvm does not advertise VENUS_FEAT_VIRGL_VENUS".into());
        }
        let queried_vram = get_vram_bytes.and_then(|f| {
            let mut bytes = 0u64;
            if unsafe { f(client, &mut bytes) } == 0 && bytes > 0 {
                Some(bytes)
            } else {
                None
            }
        });
        let vram_budget = compute_venus_vram_budget(vk_device_type, queried_vram);

        let mut capset: VenusRspGetCapset = unsafe { std::mem::zeroed() };
        let rc = unsafe { (fns.get_capset)(client, VIRTIO_GPU_CAPSET_VENUS, 0, &mut capset) };
        if rc != 0 || capset.data_size == 0 || (capset.data_size as usize) > VENUS_CAPSET_MAX_DATA {
            unsafe { (fns.disconnect)(client) };
            return Err(format!(
                "venus_client_get_capset(VENUS) failed (rc={rc}, size={})",
                capset.data_size
            ));
        }

        let capset_data = capset.data[..capset.data_size as usize].to_vec();
        log::info!(
            "VirtIO-GPU Venus: connected to gpu_microvm (CAPSET_VENUS v{}, {} bytes, device_type={}, vram_budget={} MiB)",
            capset.capset_version,
            capset_data.len(),
            vk_device_type,
            vram_budget / (1024 * 1024)
        );
        let client_lock = Arc::new(Mutex::new(()));
        let (scanout_bridge, scanout_thread) =
            ScanoutBridge::start(client, fns.blob_export_scanout, Arc::clone(&client_lock));
        Ok(Box::new(Self {
            fns,
            client,
            client_lock,
            capset_version: capset.capset_version,
            capset_data,
            ctx_map: HashMap::new(),
            blob_map: HashMap::new(),
            scanout_bridge,
            scanout_thread,
            vram_budget,
        }))
    }
}

impl Drop for DynVenusBackend {
    fn drop(&mut self) {
        // Stop and join the scanout bridge thread BEFORE disconnecting the Venus client or
        // unloading `libvenus_transport.so` via `VenusFns::drop` (`dlclose`).
        self.scanout_bridge.stop.store(true, Ordering::Release);
        if let Some(handle) = self.scanout_thread.take() {
            let _ = handle.join();
        }
        if let Ok(mut st) = self.scanout_bridge.state.lock() {
            st.client = ptr::null_mut();
            st.blobs.clear();
        }
        let _client_guard = self.client_lock.lock();
        let blobs: Vec<OwnedVenusBlob> = self.blob_map.drain().map(|(_, b)| b).collect();
        for mut b in blobs {
            unsafe { (self.fns.blob_destroy)(self.client, b.host_ctx_id, &mut b.blob) };
        }
        let ctxs: Vec<u32> = self.ctx_map.drain().map(|(_, h)| h).collect();
        for host_ctx in ctxs {
            unsafe { (self.fns.ctx_destroy)(self.client, host_ctx) };
        }
        if !self.client.is_null() {
            unsafe { (self.fns.disconnect)(self.client) };
            self.client = ptr::null_mut();
        }
    }
}

/// Compute `venus_client_blob_create_with_id` flags for a guest VirtIO-GPU blob.
/// Masks untrusted guest `blob_flags` to the VirtIO-GPU UAPI allowlist (`0x7`),
/// always sets `VENUS_BLOB_FLAG_EXACT_RES_ID` so the guest's `res_id` matches
/// `virglrenderer`'s handle, and sets `VENUS_BLOB_FLAG_HOST_SHADOW` ONLY for
/// non-mappable `HOST3D` device allocations (`blob_id != 0`, `MAPPABLE == 0`)
/// so textures/render-targets consume zero BAR4 SHM. Mappable `HOST3D` BOs
/// stay in coherent BAR4 (synced synchronously by `venus_guestd`) rather than
/// silently spilling into an unsynced host-RAM shadow that renders garbage.
pub fn venus_blob_create_flags(blob_mem: u32, blob_flags: u32, blob_id: u64) -> u32 {
    let guest_flags = blob_flags & VIRTIO_GPU_BLOB_FLAG_MASK;
    if blob_mem == VENUS_BLOB_MEM_HOST3D
        && blob_id != 0
        && (guest_flags & VENUS_BLOB_FLAG_MAPPABLE) == 0
    {
        guest_flags | VENUS_BLOB_FLAG_EXACT_RES_ID | VENUS_BLOB_FLAG_HOST_SHADOW
    } else {
        guest_flags | VENUS_BLOB_FLAG_EXACT_RES_ID
    }
}

/// Returns `true` when a newly created Venus blob needs a control-socket fence
/// barrier before returning `VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB` to the guest.
///
/// Guest shmem blobs (`blob_id == 0`: ring, reply, and command streams) are
/// imported into `virglrenderer` and attached via `virgl_renderer_ctx_attach_resource`,
/// which sends `RENDER_CONTEXT_OP_IMPORT_RESOURCE` asynchronously over the Unix
/// socket to `virgl_render_server`'s main thread. Without a fence barrier on the
/// same control socket, the guest can write `vkSetReplyCommandStreamMESA(res_id)`
/// directly into the already-spinning ring shmem before `virgl_render_server`
/// inserts `res_id` into its resource table, causing
/// `vkr: failed to set reply stream: invalid res_id N` and aborting the client.
pub fn venus_blob_needs_attach_barrier(blob_id: u64) -> bool {
    blob_id == 0
}

impl VenusBackend for DynVenusBackend {
    fn get_capset_info(&mut self) -> (u32, u32) {
        (self.capset_version, self.capset_data.len() as u32)
    }

    fn vram_budget_bytes(&self) -> usize {
        self.vram_budget
    }

    fn fill_caps(&mut self, _version: u32, out: &mut [u8]) {
        let n = out.len().min(self.capset_data.len());
        out[..n].copy_from_slice(&self.capset_data[..n]);
    }

    fn ctx_create(&mut self, guest_ctx_id: u32, name: &[u8]) -> Result<(), i32> {
        let clean: Vec<u8> = name
            .iter()
            .copied()
            .take_while(|&b| b != 0)
            .take(63)
            .collect();
        let cname = CString::new(clean).unwrap_or_else(|_| CString::new("rsl-venus").unwrap());
        let mut host_ctx_id = 0u32;
        let rc = {
            let _guard = self.client_lock.lock().map_err(|_| -5)?;
            unsafe {
                (self.fns.ctx_create_ex)(
                    self.client,
                    VIRTIO_GPU_CAPSET_VENUS,
                    VENUS_CTX_FLAG_VIRGL_VENUS,
                    cname.as_ptr(),
                    &mut host_ctx_id,
                )
            }
        };
        if rc != 0 {
            return Err(rc);
        }
        self.ctx_map.insert(guest_ctx_id, host_ctx_id);
        Ok(())
    }

    fn ctx_destroy(&mut self, guest_ctx_id: u32) {
        if let Some(host_ctx_id) = self.ctx_map.remove(&guest_ctx_id)
            && let Ok(_guard) = self.client_lock.lock()
        {
            unsafe { (self.fns.ctx_destroy)(self.client, host_ctx_id) };
        }
    }

    fn blob_create(
        &mut self,
        guest_ctx_id: u32,
        guest_res_id: u32,
        blob_mem: u32,
        blob_flags: u32,
        blob_id: u64,
        size: u64,
    ) -> Result<VenusBlobMapping, i32> {
        let host_ctx_id = if guest_ctx_id == 0 {
            0
        } else {
            let Some(&id) = self.ctx_map.get(&guest_ctx_id) else {
                return Err(-2);
            };
            id
        };
        let mut blob = VenusBlob {
            resource_id: 0,
            shm_offset: 0,
            size: 0,
            host_ptr: ptr::null_mut(),
        };
        let effective_flags = venus_blob_create_flags(blob_mem, blob_flags, blob_id);
        let rc = {
            let _guard = self.client_lock.lock().map_err(|_| -5)?;
            if let Some(create_with_id) = self.fns.blob_create_with_id {
                unsafe {
                    create_with_id(
                        self.client,
                        host_ctx_id,
                        guest_res_id,
                        blob_mem,
                        effective_flags,
                        blob_id,
                        size,
                        &mut blob,
                    )
                }
            } else {
                unsafe {
                    (self.fns.blob_create)(
                        self.client,
                        host_ctx_id,
                        blob_mem,
                        effective_flags & !VENUS_BLOB_FLAG_EXACT_RES_ID,
                        blob_id,
                        size,
                        &mut blob,
                    )
                }
            }
        };
        if rc != 0 || blob.host_ptr.is_null() || blob.size < size {
            log::debug!(
                "VirtIO-GPU Venus: blob_create(ctx={guest_ctx_id}, res={guest_res_id}, mem={blob_mem}, flags={effective_flags:#x}, bid={blob_id}, sz={size}) failed rc={rc}"
            );
            if blob.resource_id != 0
                && let Ok(_guard) = self.client_lock.lock()
            {
                unsafe { (self.fns.blob_destroy)(self.client, host_ctx_id, &mut blob) };
            }
            return Err(if rc != 0 { rc } else { -12 });
        }
        let needs_spilled_sync = blob.shm_offset == 0
            && blob_mem == VENUS_BLOB_MEM_HOST3D
            && blob_id != 0
            && (blob_flags & VENUS_BLOB_FLAG_MAPPABLE) != 0;
        let sync_shadow = if needs_spilled_sync && (blob.size as usize) <= (64 << 20) {
            vec![0u8; blob.size as usize]
        } else {
            Vec::new()
        };
        let mapping = VenusBlobMapping {
            host_ptr: blob.host_ptr as usize,
            size: blob.size as usize,
            map_info: 1, // VIRTIO_GPU_MAP_CACHE_CACHED
        };
        let host_res_id = blob.resource_id;
        self.blob_map.insert(
            guest_res_id,
            OwnedVenusBlob {
                host_ctx_id,
                blob,
                needs_spilled_sync,
                sync_shadow,
            },
        );
        if let Ok(mut st) = self.scanout_bridge.state.lock() {
            st.blobs.insert(
                guest_res_id,
                ScanoutBlobEntry {
                    host_ctx_id,
                    host_res_id,
                    cached_key: None,
                    cached_token: 0,
                },
            );
        }
        if host_ctx_id != 0
            && venus_blob_needs_attach_barrier(blob_id)
            && let Some(wait_fence) = self.fns.wait_fence
            && let Ok(_guard) = self.client_lock.lock()
        {
            let mut barrier_fence = 0u64;
            let submit_rc = unsafe {
                (self.fns.submit_cs)(
                    self.client,
                    host_ctx_id,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    0,
                    true,
                    &mut barrier_fence,
                )
            };
            if submit_rc == 0 && barrier_fence != 0 {
                let wait_rc = unsafe { wait_fence(self.client, barrier_fence, 2000) };
                if wait_rc != 0 {
                    log::debug!(
                        "VirtIO-GPU Venus: shmem attach barrier wait_fence({barrier_fence}) returned {wait_rc} for ctx={guest_ctx_id} res={guest_res_id}"
                    );
                }
            }
        }
        Ok(mapping)
    }

    fn blob_destroy(&mut self, guest_res_id: u32) {
        if let Ok(mut st) = self.scanout_bridge.state.lock() {
            st.blobs.remove(&guest_res_id);
        }
        if let Some(mut owned) = self.blob_map.remove(&guest_res_id)
            && let Ok(_guard) = self.client_lock.lock()
        {
            unsafe { (self.fns.blob_destroy)(self.client, owned.host_ctx_id, &mut owned.blob) };
        }
    }

    fn blob_attach(&mut self, guest_ctx_id: u32, guest_res_id: u32) -> Result<(), i32> {
        let Some(&host_ctx_id) = self.ctx_map.get(&guest_ctx_id) else {
            return Err(-2);
        };
        let Some(owned) = self.blob_map.get(&guest_res_id) else {
            return Err(-2);
        };
        if let Some(attach_fn) = self.fns.blob_attach {
            let _guard = self.client_lock.lock().map_err(|_| -5)?;
            let rc = unsafe { attach_fn(self.client, host_ctx_id, owned.blob.resource_id) };
            if rc != 0 {
                return Err(rc);
            }
        }
        Ok(())
    }

    fn blob_detach(&mut self, guest_ctx_id: u32, guest_res_id: u32) {
        let (Some(&host_ctx_id), Some(owned), Some(detach_fn)) = (
            self.ctx_map.get(&guest_ctx_id),
            self.blob_map.get(&guest_res_id),
            self.fns.blob_detach,
        ) else {
            return;
        };
        if let Ok(_guard) = self.client_lock.lock() {
            unsafe {
                let _ = detach_fn(self.client, host_ctx_id, owned.blob.resource_id);
            }
        }
    }

    fn submit_cs(&mut self, guest_ctx_id: u32, cmd: &[u8], wait_reply: bool) -> Result<(), i32> {
        let host_ctx_id = if guest_ctx_id == 0 {
            0
        } else {
            let Some(&id) = self.ctx_map.get(&guest_ctx_id) else {
                return Err(-2);
            };
            id
        };
        if cmd.len() > VENUS_MAX_INLINE_CS {
            return Err(-22);
        }
        let _guard = self.client_lock.lock().map_err(|_| -5)?;
        if let Some(blob_sync) = self.fns.blob_sync {
            let mut page_buf = [0u8; 4096];
            let mut run_buf = Vec::new();
            for owned in self.blob_map.values_mut() {
                if owned.host_ctx_id == host_ctx_id && owned.needs_spilled_sync {
                    let len = owned.blob.size as usize;
                    if owned.sync_shadow.len() == len && !owned.blob.host_ptr.is_null() {
                        let base_ptr = owned.blob.host_ptr as *const u8;
                        let mut off = 0usize;
                        while off < len {
                            let end = (off + 4096).min(len);
                            let chunk_len = end - off;
                            unsafe {
                                copy_guest_shared_bytes(
                                    base_ptr.add(off),
                                    &mut page_buf[..chunk_len],
                                );
                            }
                            if page_buf[..chunk_len] != owned.sync_shadow[off..end] {
                                let start = off;
                                run_buf.clear();
                                run_buf.extend_from_slice(&page_buf[..chunk_len]);
                                let mut run_end = end;
                                while run_end < len {
                                    let next_end = (run_end + 4096).min(len);
                                    let next_len = next_end - run_end;
                                    unsafe {
                                        copy_guest_shared_bytes(
                                            base_ptr.add(run_end),
                                            &mut page_buf[..next_len],
                                        );
                                    }
                                    if page_buf[..next_len] == owned.sync_shadow[run_end..next_end]
                                    {
                                        break;
                                    }
                                    run_buf.extend_from_slice(&page_buf[..next_len]);
                                    run_end = next_end;
                                }
                                let rc = unsafe {
                                    blob_sync(
                                        self.client,
                                        host_ctx_id,
                                        &owned.blob,
                                        VENUS_BLOB_SYNC_TO_DEVICE,
                                        start as u64,
                                        (run_end - start) as u64,
                                    )
                                };
                                if rc == 0 {
                                    owned.sync_shadow[start..run_end].copy_from_slice(&run_buf);
                                }
                                off = run_end;
                            } else {
                                off = end;
                            }
                        }
                    } else {
                        let _ = unsafe {
                            blob_sync(
                                self.client,
                                host_ctx_id,
                                &owned.blob,
                                VENUS_BLOB_SYNC_TO_DEVICE,
                                0,
                                owned.blob.size,
                            )
                        };
                    }
                }
            }
        }
        let mut fence_id = 0u64;
        let rc = unsafe {
            (self.fns.submit_cs)(
                self.client,
                host_ctx_id,
                ptr::null(),
                0,
                cmd.as_ptr() as *const c_void,
                cmd.len() as u32,
                0,
                wait_reply,
                &mut fence_id,
            )
        };
        if rc == 0 && wait_reply && let Some(blob_sync) = self.fns.blob_sync {
            for owned in self.blob_map.values_mut() {
                if owned.host_ctx_id == host_ctx_id && owned.needs_spilled_sync {
                    let sync_rc = unsafe {
                        blob_sync(
                            self.client,
                            host_ctx_id,
                            &owned.blob,
                            VENUS_BLOB_SYNC_FROM_DEVICE,
                            0,
                            owned.blob.size,
                        )
                    };
                    let len = owned.blob.size as usize;
                    if sync_rc == 0
                        && owned.sync_shadow.len() == len
                        && !owned.blob.host_ptr.is_null()
                    {
                        unsafe {
                            copy_guest_shared_bytes(
                                owned.blob.host_ptr as *const u8,
                                &mut owned.sync_shadow,
                            );
                        }
                    }
                }
            }
        }
        if rc == 0 { Ok(()) } else { Err(rc) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_venus_shm_bar2_layout_is_aligned_and_non_overlapping() {
        const {
            assert!(VIRTIO_GPU_SHM_BAR2_SIZE.is_power_of_two());
            assert!(VIRTIO_GPU_SHM_BAR2_GPA.is_multiple_of(VIRTIO_GPU_SHM_BAR2_SIZE));
            // Must live in 64-bit high MMIO above 4 GiB (clear of low MMIO, IVSHMEM, IOAPIC, LAPIC).
            assert!(VIRTIO_GPU_SHM_BAR2_GPA >= 0x1_0000_0000);
        }
    }

    #[test]
    fn test_venus_blob_needs_attach_barrier_only_for_guest_shmem() {
        // Guest shmem blobs (blob_id == 0: ring, reply, CS) are imported via
        // virgl_renderer_ctx_attach_resource asynchronously and need a fence
        // barrier before returning RESOURCE_CREATE_BLOB to the guest.
        assert!(venus_blob_needs_attach_barrier(0));
        // Device-allocated HOST3D blobs (blob_id != 0) use synchronous export_blob.
        assert!(!venus_blob_needs_attach_barrier(1));
        assert!(!venus_blob_needs_attach_barrier(57));
    }

    #[test]
    fn test_venus_blob_create_flags_routes_non_mappable_host3d_to_host_shadow() {
        // Ring / reply shmem (blob_id == 0, mappable): exact ID only, stays in BAR4 SHM
        assert_eq!(
            venus_blob_create_flags(VENUS_BLOB_MEM_HOST3D, VENUS_BLOB_FLAG_MAPPABLE, 0),
            VENUS_BLOB_FLAG_MAPPABLE | VENUS_BLOB_FLAG_EXACT_RES_ID
        );
        // Mappable HOST3D device allocation (blob_id != 0, MAPPABLE): stays in coherent BAR4
        // (never silently spills into an unsynced HOST_SHADOW that renders garbage)
        assert_eq!(
            venus_blob_create_flags(VENUS_BLOB_MEM_HOST3D, VENUS_BLOB_FLAG_MAPPABLE, 57),
            VENUS_BLOB_FLAG_MAPPABLE | VENUS_BLOB_FLAG_EXACT_RES_ID
        );
        // Non-mappable SHAREABLE HOST3D texture (blob_id != 0, flags=0x2): HOST_SHADOW
        assert_eq!(
            venus_blob_create_flags(VENUS_BLOB_MEM_HOST3D, 0x2, 221),
            0x2 | VENUS_BLOB_FLAG_EXACT_RES_ID | VENUS_BLOB_FLAG_HOST_SHADOW
        );
        // Untrusted guest cannot spoof host-private HOST_SHADOW on mappable/ring blobs
        assert_eq!(
            venus_blob_create_flags(
                VENUS_BLOB_MEM_HOST3D,
                VENUS_BLOB_FLAG_MAPPABLE | VENUS_BLOB_FLAG_HOST_SHADOW | 0xFFFF_0000,
                0
            ),
            VENUS_BLOB_FLAG_MAPPABLE | VENUS_BLOB_FLAG_EXACT_RES_ID
        );
    }

    #[test]
    fn test_scanout_bridge_export_cache_and_invalidation() {
        use std::os::unix::net::UnixStream;
        use std::sync::atomic::AtomicUsize;

        static EXPORT_CALLS: AtomicUsize = AtomicUsize::new(0);
        static LAST_FLAGS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

        unsafe extern "C" fn fake_export(
            _client: *mut c_void,
            _ctx_id: u32,
            cmd: *const VenusCmdBlobExportScanout,
            out_rsp: *mut VenusRspBlobExportScanout,
        ) -> c_int {
            EXPORT_CALLS.fetch_add(1, Ordering::SeqCst);
            let cmd = unsafe { &*cmd };
            LAST_FLAGS.store(cmd.flags, Ordering::SeqCst);
            unsafe {
                (*out_rsp).scanout_token = 0x5000 + cmd.resource_id;
            }
            0
        }

        let sock = std::env::temp_dir().join(format!(
            "rsl-venus-scanout-test-{}-{}.sock",
            std::process::id(),
            std::time::Instant::now().elapsed().as_nanos()
        ));
        let bridge = Arc::new(ScanoutBridge {
            sock_path: sock.clone(),
            stop: AtomicBool::new(false),
            client_lock: Arc::new(Mutex::new(())),
            state: Mutex::new(ScanoutBridgeState {
                client: 0x1234usize as *mut c_void,
                export_fn: Some(fake_export),
                blobs: HashMap::new(),
            }),
        });
        let bg = Arc::clone(&bridge);
        let handle = std::thread::spawn(move || bg.serve_loop());

        let mut stream = loop {
            match UnixStream::connect(&sock) {
                Ok(s) => break s,
                Err(_) => std::thread::sleep(Duration::from_millis(5)),
            }
        };

        let mut rpc = |res_id: u32, pid: u32| -> (i32, u32) {
            let mut req = [0u8; 24];
            req[0..4].copy_from_slice(&res_id.to_le_bytes());
            req[4..8].copy_from_slice(&1024u32.to_le_bytes());
            req[8..12].copy_from_slice(&768u32.to_le_bytes());
            req[12..16].copy_from_slice(&4096u32.to_le_bytes());
            req[16..20].copy_from_slice(&0x34325258u32.to_le_bytes());
            req[20..24].copy_from_slice(&pid.to_le_bytes());
            stream.write_all(&req).unwrap();
            let mut rsp = [0u8; 8];
            stream.read_exact(&mut rsp).unwrap();
            (
                i32::from_le_bytes([rsp[0], rsp[1], rsp[2], rsp[3]]),
                u32::from_le_bytes([rsp[4], rsp[5], rsp[6], rsp[7]]),
            )
        };

        // 1) Unknown guest_res_id returns -2
        assert_eq!(rpc(77, 4321), (-2, 0));

        // 2) Register blob -> exports with DELEGATE_PID flag
        bridge.state.lock().unwrap().blobs.insert(
            77,
            ScanoutBlobEntry {
                host_ctx_id: 3,
                host_res_id: 77,
                cached_key: None,
                cached_token: 0,
            },
        );
        assert_eq!(rpc(77, 4321), (0, 0x5000 + 77));
        assert_eq!(EXPORT_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(
            LAST_FLAGS.load(Ordering::SeqCst),
            VENUS_BLOB_EXPORT_FLAG_DELEGATE_PID | 4321
        );

        // 3) Repeat call hits cache without calling export_fn again
        assert_eq!(rpc(77, 4321), (0, 0x5000 + 77));
        assert_eq!(EXPORT_CALLS.load(Ordering::SeqCst), 1);

        // 4) Removing blob (blob_destroy) invalidates scanout
        bridge.state.lock().unwrap().blobs.remove(&77);
        assert_eq!(rpc(77, 4321), (-2, 0));

        drop(stream);
        bridge.stop.store(true, Ordering::Release);
        let _ = handle.join();
        let _ = std::fs::remove_file(&sock);
    }

    #[test]
    fn test_copy_guest_shared_bytes_copies_accurately() {
        let src: Vec<u8> = (0..4100).map(|i| (i % 251) as u8).collect();
        let mut dst = vec![0u8; src.len()];
        unsafe { copy_guest_shared_bytes(src.as_ptr(), &mut dst) };
        assert_eq!(dst, src);

        let mut empty = [];
        unsafe { copy_guest_shared_bytes(src.as_ptr(), &mut empty) };
    }

    #[test]
    fn test_compute_venus_vram_budget_dgpu_and_igpu() {
        const MIB: usize = 1024 * 1024;
        const GIB: u64 = 1024 * 1024 * 1024;
        // dGPU with 8 GiB VRAM -> 75% = 6 GiB
        assert_eq!(
            compute_venus_vram_budget(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, Some(8 * GIB)),
            6 * 1024 * MIB
        );
        // dGPU without queried heap size -> 2 GiB default
        assert_eq!(
            compute_venus_vram_budget(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, None),
            DEFAULT_DGPU_VRAM_BUDGET_BYTES
        );
        // dGPU with huge 64 GiB VRAM -> clamped to 16 GiB ceiling
        assert_eq!(
            compute_venus_vram_budget(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, Some(64 * GIB)),
            MAX_DGPU_VRAM_BUDGET_BYTES
        );
        // iGPU with 4 GiB shared heap -> clamped to 768 MiB ceiling (safe for 1.5 GiB microVM)
        assert_eq!(
            compute_venus_vram_budget(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, Some(4 * GIB)),
            MAX_IGPU_VRAM_BUDGET_BYTES
        );
        // iGPU without queried heap size -> 512 MiB default
        assert_eq!(
            compute_venus_vram_budget(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, None),
            DEFAULT_IGPU_VRAM_BUDGET_BYTES
        );
    }
}
