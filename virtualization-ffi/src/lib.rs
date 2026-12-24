// SPDX-License-Identifier: MIT

//! C FFI shared library (`libvirtualization.so`) exposing the Renku Virtualization Kit
//! (`vmm`) to native C and RenkuOS/Haiku C++ (`BVirtualMachine`) applications.
//!
//! # Safety
//! All `extern "C"` entrypoints validate `NULL` pointers and catch Rust panics.
//! Callers must ensure non-null handle pointers (`RvVmConfig*`, `RvVm*`) were
//! allocated by this library, have not been freed, and that C string arguments
//! are valid NUL-terminated strings for the duration of each call.

#![allow(clippy::missing_safety_doc)]

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use vm_memory::{Address, GuestMemoryBackend, GuestMemoryRegion, MemoryRegionAddress};
use vmm::devices::ivshmem::{IVSHMEM_BAR2_GPA, IVSHMEM_PCI_SLOT, IvshmemPciDevice};
use vmm::devices::pci_passthrough::{PciMmioAllocator, PciPassthroughConfig, PciPassthroughDevice};
use vmm::host_pci::PciBdf;
use vmm::os::linux::{ExtraPciDevice, Linux64Guest};
use vmm::system::VmmSystem;
use vmm::system::backend::{HypervisorBackend, NvmmBackend};
use vmm::system::lifecycle::VcpuPauseController;
use vmm::system::nvmm::sys::NVMM_IOMMU_NONE;
use vmm::system::nvmm::system::NVMMSystem;
use vmm::system::vmachine::vcpu::VcpuInjector;

/// Current C ABI version returned by `rv_abi_version()`.
pub const RV_ABI_VERSION: u32 = 1;

// Status codes (0 = OK, negative = error)
pub const RV_OK: i32 = 0;
pub const RV_ERR_INVALID_ARG: i32 = -1;
pub const RV_ERR_NO_MEMORY: i32 = -2;
pub const RV_ERR_UNSUPPORTED: i32 = -3;
pub const RV_ERR_IO: i32 = -4;
pub const RV_ERR_BUSY: i32 = -5;
pub const RV_ERR_STATE: i32 = -6;
pub const RV_ERR_DMA_QUARANTINE: i32 = -7;
pub const RV_ERR_INTERNAL: i32 = -8;

// VM lifecycle states
pub const RV_STATE_CREATED: i32 = 0;
pub const RV_STATE_RUNNING: i32 = 1;
pub const RV_STATE_PAUSED: i32 = 2;
pub const RV_STATE_STOPPED: i32 = 3;
pub const RV_STATE_FAILED: i32 = 4;

// VM lifecycle events
pub const RV_EVENT_STARTED: i32 = 1;
pub const RV_EVENT_PAUSED: i32 = 2;
pub const RV_EVENT_RESUMED: i32 = 3;
pub const RV_EVENT_STOPPED: i32 = 4;
pub const RV_EVENT_ERROR: i32 = 5;
pub const RV_EVENT_DMA_QUARANTINE: i32 = 6;

const MAX_RAM_MIB: u64 = 65536;
const MIN_RAM_MIB: u64 = 64;
const MAX_VCPUS: u8 = 16;
const MAX_PASSTHROUGH_DEVS: usize = 4;
const MAX_ACPI_TABLES: usize = 4;

/// C callback signature for asynchronous VM lifecycle events.
pub type RvEventCallback =
    Option<unsafe extern "C" fn(event: i32, code: i32, user_data: *mut c_void)>;

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_last_error(msg: impl Into<String>) {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = msg.into();
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| slot.borrow_mut().clear());
}

fn ffi_guard<F: FnOnce() -> i32>(f: F) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(rc) => rc,
        Err(_) => {
            set_last_error("internal Rust panic across FFI boundary");
            RV_ERR_INTERNAL
        }
    }
}

fn cstr_arg<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, i32> {
    if ptr.is_null() {
        set_last_error(format!("{name} must not be NULL"));
        return Err(RV_ERR_INVALID_ARG);
    }
    match unsafe { CStr::from_ptr(ptr) }.to_str() {
        Ok(s) => Ok(s),
        Err(_) => {
            set_last_error(format!("{name} is not valid UTF-8"));
            Err(RV_ERR_INVALID_ARG)
        }
    }
}

#[derive(Debug, Clone)]
struct DiskEntry {
    path: PathBuf,
    _read_only: bool,
}

/// Opaque VM configuration builder (`RvVmConfig`).
#[derive(Debug, Clone)]
pub struct RvVmConfig {
    kernel_path: Option<PathBuf>,
    initrd_path: Option<PathBuf>,
    cmdline: String,
    ram_mib: u64,
    cpus: u8,
    disks: Vec<DiskEntry>,
    passthrough_devs: Vec<PciBdf>,
    acpi_tables: Vec<PathBuf>,
    vsock_socket: Option<PathBuf>,
    ivshmem_mib: u64,
}

impl Default for RvVmConfig {
    fn default() -> Self {
        Self {
            kernel_path: None,
            initrd_path: None,
            cmdline: "console=ttyS0,115200 reboot=k panic=1 pci=conf1".to_string(),
            ram_mib: 512,
            cpus: 1,
            disks: Vec::new(),
            passthrough_devs: Vec::new(),
            acpi_tables: Vec::new(),
            vsock_socket: None,
            ivshmem_mib: 0,
        }
    }
}

impl RvVmConfig {
    fn validate(&self) -> Result<(), (i32, String)> {
        if self.kernel_path.is_none() {
            return Err((RV_ERR_INVALID_ARG, "kernel path is required".to_string()));
        }
        if !(MIN_RAM_MIB..=MAX_RAM_MIB).contains(&self.ram_mib) {
            return Err((
                RV_ERR_INVALID_ARG,
                format!("ram_mib must be in {MIN_RAM_MIB}..={MAX_RAM_MIB}"),
            ));
        }
        if !(1..=MAX_VCPUS).contains(&self.cpus) {
            return Err((
                RV_ERR_INVALID_ARG,
                format!("cpus must be in 1..={MAX_VCPUS}"),
            ));
        }
        if self.ivshmem_mib != 0 && (!self.ivshmem_mib.is_power_of_two() || self.ivshmem_mib > 256)
        {
            return Err((
                RV_ERR_INVALID_ARG,
                "ivshmem_mib must be 0 or a power of two <= 256".to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct EventSink {
    cb: RvEventCallback,
    user_data: usize,
}

impl EventSink {
    fn emit(&self, event: i32, code: i32) {
        if let Some(cb) = self.cb {
            unsafe { cb(event, code, self.user_data as *mut c_void) };
        }
    }
}

/// Opaque Virtual Machine handle (`RvVm`).
pub struct RvVm {
    config: RvVmConfig,
    state: Arc<AtomicI32>,
    pause_ctrl: Arc<VcpuPauseController>,
    stop_requested: Arc<AtomicBool>,
    injectors: Arc<Mutex<Vec<VcpuInjector<NvmmBackend>>>>,
    event_sink: Arc<Mutex<EventSink>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl RvVm {
    fn emit_event(&self, event: i32, code: i32) {
        if let Ok(sink) = self.event_sink.lock() {
            sink.emit(event, code);
        }
    }

    fn run_guest_blocking(
        config: RvVmConfig,
        state: Arc<AtomicI32>,
        pause_ctrl: Arc<VcpuPauseController>,
        stop_requested: Arc<AtomicBool>,
        injectors: Arc<Mutex<Vec<VcpuInjector<NvmmBackend>>>>,
        event_sink: Arc<Mutex<EventSink>>,
    ) {
        let emit = |ev: i32, code: i32| {
            if let Ok(sink) = event_sink.lock() {
                sink.emit(ev, code);
            }
        };

        let result = (|| -> Result<(), (i32, String)> {
            let kernel_path = config
                .kernel_path
                .clone()
                .ok_or_else(|| (RV_ERR_INVALID_ARG, "missing kernel path".to_string()))?;

            let sys = NVMMSystem::new()
                .map_err(|e| (RV_ERR_UNSUPPORTED, format!("NVMM init failed: {e:#}")))?;
            let mut machine = sys
                .create_machine()
                .map_err(|e| (RV_ERR_INTERNAL, format!("NVMM machine create failed: {e:#}")))?;
            let backend = Arc::new(NvmmBackend);
            let has_iommu = backend
                .iommu_capability()
                .map(|k| k != NVMM_IOMMU_NONE)
                .unwrap_or(false);
            if !config.passthrough_devs.is_empty() && !has_iommu {
                return Err((
                    RV_ERR_UNSUPPORTED,
                    "PCIe passthrough requested but host IOMMU is unavailable".to_string(),
                ));
            }

            let root_disk = config.disks.first().map(|d| d.path.clone());
            let mut guest = Linux64Guest::new(
                kernel_path,
                config.cmdline.clone(),
                config.ram_mib,
                root_disk,
                config.initrd_path.clone(),
            )
            .with_cpus(config.cpus)
            .with_pause_controller(pause_ctrl.clone())
            .with_shutdown_flag(stop_requested.clone());

            if config.ivshmem_mib > 0 {
                let ivshmem_bytes = (config.ivshmem_mib as usize) * 1024 * 1024;
                machine
                    .map_ivshmem(IVSHMEM_BAR2_GPA, ivshmem_bytes)
                    .map_err(|e| (RV_ERR_IO, format!("IVSHMEM map failed: {e:#}")))?;
                let ivs = Arc::new(Mutex::new(IvshmemPciDevice::new(
                    IVSHMEM_BAR2_GPA as u32,
                    ivshmem_bytes as u32,
                )));
                guest = guest.with_extra_pci_device(ExtraPciDevice {
                    slot: IVSHMEM_PCI_SLOT,
                    func: 0,
                    device: ivs,
                    mmio: None,
                });
            }

            if let Some(ref sock) = config.vsock_socket {
                guest = guest.with_vsock(sock.clone());
            }
            for table_path in &config.acpi_tables {
                let bytes = std::fs::read(table_path).map_err(|e| {
                    (
                        RV_ERR_IO,
                        format!("failed to read ACPI table '{}': {e}", table_path.display()),
                    )
                })?;
                guest = guest.with_extra_acpi_table(bytes);
            }

            let mach_handle = machine.raw_handle();
            let mut pt_alloc =
                PciMmioAllocator::new(0xE800_0000, 0xFE00_0000, 0x2_0000_0000, 0x10_0000_0000);
            let mut pt_devices = Vec::new();
            for (idx, bdf) in config.passthrough_devs.iter().enumerate() {
                let cfg = PciPassthroughConfig::new(bdf.segment, bdf.bus, bdf.dev, bdf.func);
                let pt = unsafe {
                    PciPassthroughDevice::attach(
                        backend.clone(),
                        mach_handle.clone(),
                        cfg,
                        &mut pt_alloc,
                    )
                }
                .map_err(|e| (RV_ERR_IO, format!("failed to attach {bdf}: {e:#}")))?;
                let pt_arc = Arc::new(Mutex::new(pt));
                pt_devices.push(pt_arc.clone());
                guest = guest.with_extra_pci_device(ExtraPciDevice {
                    slot: 2 + idx as u8,
                    func: 0,
                    device: pt_arc,
                    mmio: None,
                });
            }

            let (guest_mem, mut vcpus) = guest
                .load(&mut machine)
                .map_err(|e| (RV_ERR_IO, format!("guest load failed: {e:#}")))?;

            if let Ok(mut injs) = injectors.lock() {
                *injs = vcpus.iter().map(|v| v.injector()).collect();
            }

            if has_iommu && !pt_devices.is_empty() {
                for region in guest_mem.iter() {
                    let base = region.start_addr().raw_value();
                    let size = region.len() as usize;
                    let host_ptr = region
                        .get_host_address(MemoryRegionAddress(0))
                        .map_err(|e| (RV_ERR_IO, format!("guest memory HVA error: {e:?}")))?;
                    unsafe {
                        backend
                            .iommu_map(&mach_handle, host_ptr as usize, base, size, 0x01 | 0x02)
                            .map_err(|e| (RV_ERR_IO, format!("IOMMU RAM map failed: {e:#}")))?;
                    }
                }
            }

            state.store(RV_STATE_RUNNING, Ordering::Release);
            emit(RV_EVENT_STARTED, RV_OK);

            let run_res = guest.run(&mut vcpus, &guest_mem, None, None, None, None, false);
            if let Ok(mut injs) = injectors.lock() {
                injs.clear();
            }
            drop(vcpus);

            let mut quarantined = false;
            for pt in &pt_devices {
                if let Ok(mut guard) = pt.lock()
                    && let Err(err) = guard.detach()
                {
                    log::error!("virtualization-ffi: {err}");
                    quarantined = true;
                }
            }
            if !quarantined
                && has_iommu
                && !pt_devices.is_empty()
                && let Err(err) = machine.unmap_guest_memory_iommu(&guest_mem)
            {
                log::error!("virtualization-ffi: IOMMU unmap failed: {err}");
                quarantined = true;
            }
            if quarantined {
                return Err((
                    RV_ERR_DMA_QUARANTINE,
                    "DMA revocation failed; host memory quarantined".to_string(),
                ));
            }
            if let Err(err) = run_res {
                return Err((RV_ERR_INTERNAL, format!("guest execution error: {err:#}")));
            }
            Ok(())
        })();

        match result {
            Ok(()) => {
                state.store(RV_STATE_STOPPED, Ordering::Release);
                emit(RV_EVENT_STOPPED, RV_OK);
            }
            Err((RV_ERR_DMA_QUARANTINE, _msg)) => {
                state.store(RV_STATE_FAILED, Ordering::Release);
                emit(RV_EVENT_DMA_QUARANTINE, RV_ERR_DMA_QUARANTINE);
            }
            Err((code, _msg)) => {
                state.store(RV_STATE_FAILED, Ordering::Release);
                emit(RV_EVENT_ERROR, code);
            }
        }
    }
}

/// Return the C ABI version implemented by `libvirtualization.so`.
#[unsafe(no_mangle)]
pub extern "C" fn rv_abi_version() -> u32 {
    RV_ABI_VERSION
}

/// Copy the thread-local last error string into `buf` (NUL-terminated when `buf_len > 0`).
/// Returns the byte length of the error message (excluding NUL).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_last_error(buf: *mut c_char, buf_len: usize) -> usize {
    LAST_ERROR.with(|slot| {
        let msg = slot.borrow();
        let bytes = msg.as_bytes();
        if !buf.is_null() && buf_len > 0 {
            let n = bytes.len().min(buf_len - 1);
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), n);
                *buf.add(n) = 0;
            }
        }
        bytes.len()
    })
}

/// Returns `true` if the host NVMM hypervisor reports an active IOMMU (VT-d / AMD-Vi).
#[unsafe(no_mangle)]
pub extern "C" fn rv_has_iommu() -> bool {
    catch_unwind(|| {
        NvmmBackend
            .iommu_capability()
            .map(|k| k != NVMM_IOMMU_NONE)
            .unwrap_or(false)
    })
    .unwrap_or(false)
}

/// Allocate a new `RvVmConfig` with safe defaults. Free with `rv_config_free()`.
#[unsafe(no_mangle)]
pub extern "C" fn rv_config_new() -> *mut RvVmConfig {
    catch_unwind(|| Box::into_raw(Box::new(RvVmConfig::default()))).unwrap_or(std::ptr::null_mut())
}

/// Free an `RvVmConfig` created by `rv_config_new()`. Null-safe.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_config_free(cfg: *mut RvVmConfig) {
    if !cfg.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(cfg));
        }));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_config_set_kernel(
    cfg: *mut RvVmConfig,
    path: *const c_char,
) -> i32 {
    ffi_guard(|| {
        let Some(c) = (unsafe { cfg.as_mut() }) else {
            set_last_error("cfg must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        let Ok(s) = cstr_arg(path, "kernel path") else {
            return RV_ERR_INVALID_ARG;
        };
        if s.is_empty() {
            set_last_error("kernel path must not be empty");
            return RV_ERR_INVALID_ARG;
        }
        c.kernel_path = Some(PathBuf::from(s));
        clear_last_error();
        RV_OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_config_set_initrd(
    cfg: *mut RvVmConfig,
    path: *const c_char,
) -> i32 {
    ffi_guard(|| {
        let Some(c) = (unsafe { cfg.as_mut() }) else {
            set_last_error("cfg must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        if path.is_null() {
            c.initrd_path = None;
            clear_last_error();
            return RV_OK;
        }
        let Ok(s) = cstr_arg(path, "initrd path") else {
            return RV_ERR_INVALID_ARG;
        };
        c.initrd_path = if s.is_empty() {
            None
        } else {
            Some(PathBuf::from(s))
        };
        clear_last_error();
        RV_OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_config_set_cmdline(
    cfg: *mut RvVmConfig,
    cmdline: *const c_char,
) -> i32 {
    ffi_guard(|| {
        let Some(c) = (unsafe { cfg.as_mut() }) else {
            set_last_error("cfg must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        let Ok(s) = cstr_arg(cmdline, "cmdline") else {
            return RV_ERR_INVALID_ARG;
        };
        c.cmdline = s.to_string();
        clear_last_error();
        RV_OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_config_set_memory_mib(cfg: *mut RvVmConfig, mib: u64) -> i32 {
    ffi_guard(|| {
        let Some(c) = (unsafe { cfg.as_mut() }) else {
            set_last_error("cfg must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        if !(MIN_RAM_MIB..=MAX_RAM_MIB).contains(&mib) {
            set_last_error(format!("memory must be in {MIN_RAM_MIB}..={MAX_RAM_MIB} MiB"));
            return RV_ERR_INVALID_ARG;
        }
        c.ram_mib = mib;
        clear_last_error();
        RV_OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_config_set_cpus(cfg: *mut RvVmConfig, cpus: u8) -> i32 {
    ffi_guard(|| {
        let Some(c) = (unsafe { cfg.as_mut() }) else {
            set_last_error("cfg must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        if !(1..=MAX_VCPUS).contains(&cpus) {
            set_last_error(format!("cpus must be in 1..={MAX_VCPUS}"));
            return RV_ERR_INVALID_ARG;
        }
        c.cpus = cpus;
        clear_last_error();
        RV_OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_config_add_disk(
    cfg: *mut RvVmConfig,
    path: *const c_char,
    read_only: bool,
) -> i32 {
    ffi_guard(|| {
        let Some(c) = (unsafe { cfg.as_mut() }) else {
            set_last_error("cfg must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        let Ok(s) = cstr_arg(path, "disk path") else {
            return RV_ERR_INVALID_ARG;
        };
        if s.is_empty() {
            set_last_error("disk path must not be empty");
            return RV_ERR_INVALID_ARG;
        }
        c.disks.push(DiskEntry {
            path: PathBuf::from(s),
            _read_only: read_only,
        });
        clear_last_error();
        RV_OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_config_add_passthrough(
    cfg: *mut RvVmConfig,
    segment: u16,
    bus: u8,
    dev: u8,
    func: u8,
) -> i32 {
    ffi_guard(|| {
        let Some(c) = (unsafe { cfg.as_mut() }) else {
            set_last_error("cfg must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        if c.passthrough_devs.len() >= MAX_PASSTHROUGH_DEVS {
            set_last_error(format!(
                "at most {MAX_PASSTHROUGH_DEVS} passthrough devices are supported"
            ));
            return RV_ERR_INVALID_ARG;
        }
        match PciBdf::new(segment, bus, dev, func) {
            Ok(bdf) => {
                c.passthrough_devs.push(bdf);
                clear_last_error();
                RV_OK
            }
            Err(e) => {
                set_last_error(e.to_string());
                RV_ERR_INVALID_ARG
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_config_add_acpi_table(
    cfg: *mut RvVmConfig,
    path: *const c_char,
) -> i32 {
    ffi_guard(|| {
        let Some(c) = (unsafe { cfg.as_mut() }) else {
            set_last_error("cfg must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        if c.acpi_tables.len() >= MAX_ACPI_TABLES {
            set_last_error(format!(
                "at most {MAX_ACPI_TABLES} extra ACPI tables are supported"
            ));
            return RV_ERR_INVALID_ARG;
        }
        let Ok(s) = cstr_arg(path, "acpi table path") else {
            return RV_ERR_INVALID_ARG;
        };
        if s.is_empty() {
            set_last_error("acpi table path must not be empty");
            return RV_ERR_INVALID_ARG;
        }
        c.acpi_tables.push(PathBuf::from(s));
        clear_last_error();
        RV_OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_config_set_vsock_socket(
    cfg: *mut RvVmConfig,
    path: *const c_char,
) -> i32 {
    ffi_guard(|| {
        let Some(c) = (unsafe { cfg.as_mut() }) else {
            set_last_error("cfg must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        if path.is_null() {
            c.vsock_socket = None;
            clear_last_error();
            return RV_OK;
        }
        let Ok(s) = cstr_arg(path, "vsock socket path") else {
            return RV_ERR_INVALID_ARG;
        };
        c.vsock_socket = if s.is_empty() {
            None
        } else {
            Some(PathBuf::from(s))
        };
        clear_last_error();
        RV_OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_config_set_ivshmem_mib(cfg: *mut RvVmConfig, mib: u64) -> i32 {
    ffi_guard(|| {
        let Some(c) = (unsafe { cfg.as_mut() }) else {
            set_last_error("cfg must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        if mib != 0 && (!mib.is_power_of_two() || mib > 256) {
            set_last_error("ivshmem_mib must be 0 or a power of two <= 256");
            return RV_ERR_INVALID_ARG;
        }
        c.ivshmem_mib = mib;
        clear_last_error();
        RV_OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_config_validate(cfg: *const RvVmConfig) -> i32 {
    ffi_guard(|| {
        let Some(c) = (unsafe { cfg.as_ref() }) else {
            set_last_error("cfg must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        match c.validate() {
            Ok(()) => {
                clear_last_error();
                RV_OK
            }
            Err((code, msg)) => {
                set_last_error(msg);
                code
            }
        }
    })
}

/// Create a VM instance from a validated `RvVmConfig`. The config may be freed immediately
/// after this call returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_vm_create(
    cfg: *const RvVmConfig,
    out_vm: *mut *mut RvVm,
) -> i32 {
    ffi_guard(|| {
        let Some(c) = (unsafe { cfg.as_ref() }) else {
            set_last_error("cfg must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        if out_vm.is_null() {
            set_last_error("out_vm must not be NULL");
            return RV_ERR_INVALID_ARG;
        }
        if let Err((code, msg)) = c.validate() {
            set_last_error(msg);
            return code;
        }
        let vm = Box::new(RvVm {
            config: c.clone(),
            state: Arc::new(AtomicI32::new(RV_STATE_CREATED)),
            pause_ctrl: Arc::new(VcpuPauseController::new()),
            stop_requested: Arc::new(AtomicBool::new(false)),
            injectors: Arc::new(Mutex::new(Vec::new())),
            event_sink: Arc::new(Mutex::new(EventSink {
                cb: None,
                user_data: 0,
            })),
            worker: Mutex::new(None),
        });
        unsafe {
            *out_vm = Box::into_raw(vm);
        }
        clear_last_error();
        RV_OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_vm_set_event_callback(
    vm: *mut RvVm,
    cb: RvEventCallback,
    user_data: *mut c_void,
) -> i32 {
    ffi_guard(|| {
        let Some(v) = (unsafe { vm.as_ref() }) else {
            set_last_error("vm must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        let Ok(mut sink) = v.event_sink.lock() else {
            set_last_error("event sink lock poisoned");
            return RV_ERR_INTERNAL;
        };
        sink.cb = cb;
        sink.user_data = user_data as usize;
        clear_last_error();
        RV_OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_vm_start(vm: *mut RvVm) -> i32 {
    ffi_guard(|| {
        let Some(v) = (unsafe { vm.as_ref() }) else {
            set_last_error("vm must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        let Ok(mut worker) = v.worker.lock() else {
            set_last_error("worker lock poisoned");
            return RV_ERR_INTERNAL;
        };
        if worker.is_some() {
            set_last_error("VM is already started");
            return RV_ERR_BUSY;
        }
        let cur = v.state.load(Ordering::Acquire);
        if cur != RV_STATE_CREATED && cur != RV_STATE_STOPPED {
            set_last_error("VM cannot be started in its current state");
            return RV_ERR_STATE;
        }
        v.stop_requested.store(false, Ordering::Release);
        let cfg = v.config.clone();
        let state = v.state.clone();
        let pause_ctrl = v.pause_ctrl.clone();
        let stop_requested = v.stop_requested.clone();
        let injectors = v.injectors.clone();
        let event_sink = v.event_sink.clone();
        match std::thread::Builder::new()
            .name("renku-vm-main".to_string())
            .spawn(move || {
                RvVm::run_guest_blocking(
                    cfg,
                    state,
                    pause_ctrl,
                    stop_requested,
                    injectors,
                    event_sink,
                )
            })
        {
            Ok(handle) => {
                *worker = Some(handle);
                clear_last_error();
                RV_OK
            }
            Err(e) => {
                set_last_error(format!("failed to spawn VM thread: {e}"));
                RV_ERR_INTERNAL
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_vm_pause(vm: *mut RvVm) -> i32 {
    ffi_guard(|| {
        let Some(v) = (unsafe { vm.as_ref() }) else {
            set_last_error("vm must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        let cur = v.state.load(Ordering::Acquire);
        if cur != RV_STATE_RUNNING {
            set_last_error("VM is not running");
            return RV_ERR_STATE;
        }
        v.pause_ctrl.pause();
        v.state.store(RV_STATE_PAUSED, Ordering::Release);
        v.emit_event(RV_EVENT_PAUSED, RV_OK);
        clear_last_error();
        RV_OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_vm_resume(vm: *mut RvVm) -> i32 {
    ffi_guard(|| {
        let Some(v) = (unsafe { vm.as_ref() }) else {
            set_last_error("vm must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        let cur = v.state.load(Ordering::Acquire);
        if cur != RV_STATE_PAUSED {
            set_last_error("VM is not paused");
            return RV_ERR_STATE;
        }
        v.pause_ctrl.resume();
        v.state.store(RV_STATE_RUNNING, Ordering::Release);
        v.emit_event(RV_EVENT_RESUMED, RV_OK);
        clear_last_error();
        RV_OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_vm_stop(vm: *mut RvVm) -> i32 {
    ffi_guard(|| {
        let Some(v) = (unsafe { vm.as_ref() }) else {
            set_last_error("vm must not be NULL");
            return RV_ERR_INVALID_ARG;
        };
        v.stop_requested.store(true, Ordering::Release);
        v.pause_ctrl.wake_all();
        if let Ok(injs) = v.injectors.lock() {
            for inj in injs.iter() {
                let _ = inj.kick();
            }
        }
        if let Ok(mut worker) = v.worker.lock()
            && let Some(handle) = worker.take()
        {
            let _ = handle.join();
        }
        clear_last_error();
        RV_OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_vm_state(vm: *const RvVm) -> i32 {
    ffi_guard(|| {
        let Some(v) = (unsafe { vm.as_ref() }) else {
            return RV_ERR_INVALID_ARG;
        };
        v.state.load(Ordering::Acquire)
    })
}

/// Stop (if running) and free an `RvVm` created by `rv_vm_create()`. Null-safe.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rv_vm_destroy(vm: *mut RvVm) {
    if vm.is_null() {
        return;
    }
    let _ = unsafe { rv_vm_stop(vm) };
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(vm));
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn test_config_validation_and_error_reporting() {
        assert_eq!(rv_abi_version(), RV_ABI_VERSION);

        let cfg = rv_config_new();
        assert!(!cfg.is_null());

        // Missing kernel fails validation
        assert_eq!(unsafe { rv_config_validate(cfg) }, RV_ERR_INVALID_ARG);
        let mut buf = [0u8; 128];
        let len = unsafe { rv_last_error(buf.as_mut_ptr().cast::<c_char>(), buf.len()) };
        assert!(len > 0);

        let k = CString::new("/boot/bzImage").unwrap();
        assert_eq!(unsafe { rv_config_set_kernel(cfg, k.as_ptr()) }, RV_OK);
        assert_eq!(unsafe { rv_config_set_memory_mib(cfg, 32) }, RV_ERR_INVALID_ARG);
        assert_eq!(unsafe { rv_config_set_memory_mib(cfg, 1024) }, RV_OK);
        assert_eq!(unsafe { rv_config_set_cpus(cfg, 0) }, RV_ERR_INVALID_ARG);
        assert_eq!(unsafe { rv_config_set_cpus(cfg, 2) }, RV_OK);
        assert_eq!(
            unsafe { rv_config_add_passthrough(cfg, 0, 1, 0, 0) },
            RV_OK
        );
        // Invalid function >= 8 rejected
        assert_eq!(
            unsafe { rv_config_add_passthrough(cfg, 0, 1, 0, 8) },
            RV_ERR_INVALID_ARG
        );
        assert_eq!(unsafe { rv_config_set_ivshmem_mib(cfg, 32) }, RV_OK);
        assert_eq!(
            unsafe { rv_config_set_ivshmem_mib(cfg, 24) },
            RV_ERR_INVALID_ARG
        );
        assert_eq!(unsafe { rv_config_validate(cfg) }, RV_OK);

        // Create VM from config
        let mut vm: *mut RvVm = std::ptr::null_mut();
        assert_eq!(unsafe { rv_vm_create(cfg, &raw mut vm) }, RV_OK);
        assert!(!vm.is_null());
        assert_eq!(unsafe { rv_vm_state(vm) }, RV_STATE_CREATED);
        // Cannot pause before running
        assert_eq!(unsafe { rv_vm_pause(vm) }, RV_ERR_STATE);

        unsafe {
            rv_vm_destroy(vm);
            rv_config_free(cfg);
        }
    }

    #[test]
    fn test_null_safety_across_ffi() {
        assert_eq!(
            unsafe { rv_config_validate(std::ptr::null()) },
            RV_ERR_INVALID_ARG
        );
        assert_eq!(unsafe { rv_vm_state(std::ptr::null()) }, RV_ERR_INVALID_ARG);
        assert_eq!(unsafe { rv_vm_start(std::ptr::null_mut()) }, RV_ERR_INVALID_ARG);
        unsafe {
            rv_config_free(std::ptr::null_mut());
            rv_vm_destroy(std::ptr::null_mut());
        }
    }
}
