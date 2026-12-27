use crate::system::nvmm::sys::{
    NVMM_EXIT_HALTED, NVMM_EXIT_INT_READY, NVMM_EXIT_IO, NVMM_EXIT_MEMORY, NVMM_EXIT_MONITOR,
    NVMM_EXIT_MWAIT, NVMM_EXIT_RDMSR, NVMM_EXIT_SHUTDOWN, NVMM_EXIT_WRMSR, NVMM_VCPU_CONF_CPUID,
    NVMM_VCPU_EVENT_INTR, NVMM_X64_STATE_ALL, NVMM_X64_STATE_CRS, NVMM_X64_STATE_DRS,
    NVMM_X64_STATE_FPU, NVMM_X64_STATE_GPRS, NVMM_X64_STATE_INTR, NVMM_X64_STATE_MSRS,
    NVMM_X64_STATE_SEGS, NvmmCpuid, NvmmCpuidSet, NvmmIocIommuInfo, NvmmIocPciAttach, NvmmMachine,
    NvmmVcpu, NvmmVcpuConfCpuid, NvmmVcpuConfCpuidMask, NvmmVcpuConfCpuidUnion, NvmmX64Event,
    NvmmX64EventUnion, NvmmX64State, nvmm_gpa_map, nvmm_gpa_map_mmio, nvmm_gpa_unmap,
    nvmm_gpa_unmap_mmio, nvmm_hva_map, nvmm_hva_unmap, nvmm_iommu_capability, nvmm_iommu_info,
    nvmm_iommu_map, nvmm_iommu_unmap, nvmm_machine_destroy, nvmm_pci_attach, nvmm_pci_check,
    nvmm_pci_config_read, nvmm_pci_config_write, nvmm_pci_detach, nvmm_pci_msi_map,
    nvmm_pci_msi_unmap, nvmm_pci_reset, nvmm_pci_set_kdl_fb, nvmm_vcpu_configure,
    nvmm_vcpu_create, nvmm_vcpu_destroy, nvmm_vcpu_dump, nvmm_vcpu_getstate, nvmm_vcpu_inject,
    nvmm_vcpu_run, nvmm_vcpu_setstate,
};
use crate::system::vmachine::regs;
use crate::types::VmExit;
use anyhow::{Result, anyhow};
use iced_x86::{Decoder, DecoderOptions, OpKind};

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::io;
use std::pin::Pin;

// Helper struct for host CPUID
#[derive(Debug, Clone)]
pub struct NvmmCpuidEntry {
    pub leaf: u32,
    pub sub_leaf: Option<u32>,
    pub eax: u32,
    pub ebx: u32,
    pub ecx: u32,
    pub edx: u32,
}

/// Trait to abstract NVMM hypervisor calls.
pub trait HypervisorBackend: Send + Sync {
    type MachineHandle: Send + Sync;
    type VcpuHandle: Send;

    /// Allocate a new VCPU handle.
    fn create_vcpu_handle(&self) -> Self::VcpuHandle;

    /// Destroy a machine.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn machine_destroy(&self, mach: &Self::MachineHandle) -> i32;

    /// Map a host virtual address.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn hva_map(&self, mach: &Self::MachineHandle, hva: usize, size: usize) -> i32;

    /// Attach an existing shared host virtual address range without replacing its
    /// backing mapping (requires `nvmm_hva_attach` in host `libnvmm.so`).
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn hva_attach(&self, mach: &Self::MachineHandle, hva: usize, size: usize) -> i32 {
        unsafe { self.hva_map(mach, hva, size) }
    }

    /// Unmap a previously mapped host virtual address.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn hva_unmap(&self, _mach: &Self::MachineHandle, _hva: usize, _size: usize) -> i32 {
        0
    }

    /// Map a guest physical address.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn gpa_map(
        &self,
        mach: &Self::MachineHandle,
        hva: usize,
        gpa: u64,
        size: usize,
        flags: i32,
    ) -> i32;

    /// Unmap a previously mapped guest physical address range.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn gpa_unmap(
        &self,
        _mach: &Self::MachineHandle,
        _hva: usize,
        _gpa: u64,
        _size: usize,
    ) -> i32 {
        0
    }

    /// Create a VCPU.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn vcpu_create(
        &self,
        mach: &Self::MachineHandle,
        cpuid: NvmmCpuid,
        vcpu: &mut Self::VcpuHandle,
    ) -> i32;

    /// Destroy a VCPU.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn vcpu_destroy(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
    ) -> i32;

    /// Run a VCPU.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn vcpu_run(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
    ) -> Result<VmExit>;

    /// Get VCPU state.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn get_vcpu_state(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
        flags: u64,
    ) -> Result<NvmmX64State>;

    /// Set VCPU state.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn set_vcpu_state(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
        state: &NvmmX64State,
        flags: u64,
    ) -> Result<()>;

    /// Configure CPUID.
    /// # Safety
    /// Dereferences raw pointers.
    #[allow(clippy::too_many_arguments)]
    unsafe fn configure_cpuid(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
        leaf: u32,
        set_eax: u32,
        set_ebx: u32,
        set_ecx: u32,
        set_edx: u32,
        del_eax: u32,
        del_ebx: u32,
        del_ecx: u32,
        del_edx: u32,
    ) -> Result<()>;

    /// Inject an event into a VCPU.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn vcpu_inject(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
        vector: u8,
    ) -> i32;

    /// Dump VCPU state.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn vcpu_dump(&self, mach: &Self::MachineHandle, vcpu: &mut Self::VcpuHandle);

    /// Get Host CPUID entries supported/available.
    fn get_host_cpuids(&self) -> Result<Vec<NvmmCpuidEntry>>;

    /// Return the hypervisor's supported guest XCR0 bitmask (e.g., `0x7` for x87+SSE+AVX,
    /// `0x3` for x87+SSE only, or `0` if XSAVE is unavailable).
    fn xcr0_mask(&self) -> u64;

    /// Request an exit when the VCPU is ready for interrupts (IF=1).
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn request_interrupt_window(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
    ) -> Result<()>;

    /// Read vLAPIC register.
    ///
    /// # Safety
    ///
    /// Dereferences raw pointers.
    unsafe fn vlapic_read(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
        reg: u64,
    ) -> Result<u64>;

    /// Write vLAPIC register.
    ///
    /// # Safety
    ///
    /// Dereferences raw pointers.
    unsafe fn vlapic_write(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
        reg: u64,
        val: u64,
    ) -> Result<()>;

    /// Read vIOAPIC register.
    ///
    /// # Safety
    ///
    /// Dereferences raw pointers.
    unsafe fn vioapic_read(&self, mach: &Self::MachineHandle, reg: u32) -> Result<u64>;

    /// Write vIOAPIC register.
    ///
    /// # Safety
    ///
    /// Dereferences raw pointers.
    unsafe fn vioapic_write(
        &self,
        mach: &Self::MachineHandle,
        reg: u32,
        val: u64,
    ) -> Result<()>;

    /// Read vPIC register.
    ///
    /// # Safety
    ///
    /// Dereferences raw pointers.
    unsafe fn vpic_read(&self, mach: &Self::MachineHandle, port: u32) -> Result<u8>;

    /// Write vPIC register.
    ///
    /// # Safety
    ///
    /// Dereferences raw pointers.
    unsafe fn vpic_write(&self, mach: &Self::MachineHandle, port: u32, val: u8) -> Result<()>;

    /// Set IOAPIC IRQ line level.
    ///
    /// # Safety
    ///
    /// Dereferences raw pointers.
    unsafe fn vioapic_set_irq(
        &self,
        mach: &Self::MachineHandle,
        irq: i32,
        level: bool,
    ) -> Result<()>;

    /// Set PIC IRQ line level.
    ///
    /// # Safety
    ///
    /// Dereferences raw pointers.
    unsafe fn vpic_set_irq(
        &self,
        mach: &Self::MachineHandle,
        irq: i32,
        level: bool,
    ) -> Result<()>;

    /// Inject a PCI MSI/MSI-X message into the kernel vLAPIC subsystem.
    ///
    /// # Safety
    ///
    /// Dereferences raw pointers.
    unsafe fn vlapic_msi(
        &self,
        mach: &Self::MachineHandle,
        addr: u64,
        data: u32,
    ) -> Result<()>;

    // --- IOMMU & VFIO-lite PCIe Passthrough ---

    /// Query host IOMMU status (Intel VT-d or AMD-Vi).
    fn iommu_info(&self) -> Result<NvmmIocIommuInfo> {
        Err(anyhow!("iommu_info unsupported on this backend"))
    }

    /// Query host IOMMU kind without reading or acknowledging fault records.
    fn iommu_capability(&self) -> Result<u32> {
        Err(anyhow!("iommu_capability unsupported on this backend"))
    }

    /// Advisory eligibility check for PCIe passthrough; does not reserve the endpoint.
    fn pci_check(&self, _segment: u16, _bus: u8, _dev: u8, _func: u8) -> Result<()> {
        Err(anyhow!("pci_check unsupported on this backend"))
    }

    /// Attach a host PCIe function to the machine's IOMMU domain and return its metadata.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn pci_attach(
        &self,
        _mach: &Self::MachineHandle,
        _segment: u16,
        _bus: u8,
        _dev: u8,
        _func: u8,
    ) -> Result<NvmmIocPciAttach> {
        Err(anyhow!("pci_attach unsupported on this backend"))
    }

    /// Detach a previously attached host PCIe function.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn pci_detach(&self, _mach: &Self::MachineHandle, _pt_handle: u32) -> Result<()> {
        Err(anyhow!("pci_detach unsupported on this backend"))
    }

    /// Read 1, 2, or 4 bytes from a passthrough PCIe function's hardware config space.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn pci_config_read(
        &self,
        _mach: &Self::MachineHandle,
        _pt_handle: u32,
        _offset: u16,
        _size: u8,
    ) -> Result<u32> {
        Err(anyhow!("pci_config_read unsupported on this backend"))
    }

    /// Write 1, 2, or 4 bytes to a passthrough PCIe function's hardware config space.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn pci_config_write(
        &self,
        _mach: &Self::MachineHandle,
        _pt_handle: u32,
        _offset: u16,
        _size: u8,
        _val: u32,
    ) -> Result<()> {
        Err(anyhow!("pci_config_write unsupported on this backend"))
    }

    /// Perform a PCIe Function Level Reset (FLR) on a passthrough function.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn pci_reset(&self, _mach: &Self::MachineHandle, _pt_handle: u32) -> Result<()> {
        Err(anyhow!("pci_reset unsupported on this backend"))
    }

    /// Map a passthrough PCIe function's MSI/MSI-X vector to a guest LAPIC address/data pair.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn pci_msi_map(
        &self,
        _mach: &Self::MachineHandle,
        _pt_handle: u32,
        _vector_index: u32,
        _use_msix: bool,
        _guest_msi_addr: u64,
        _guest_msi_data: u32,
    ) -> Result<()> {
        Err(anyhow!("pci_msi_map unsupported on this backend"))
    }

    /// Unmap all MSI/MSI-X vectors for a passthrough PCIe function.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn pci_msi_unmap(&self, _mach: &Self::MachineHandle, _pt_handle: u32) -> Result<()> {
        Err(anyhow!("pci_msi_unmap unsupported on this backend"))
    }

    /// Register or clear a live linear framebuffer for KDL emergency console takeover.
    /// # Safety
    /// Dereferences raw pointers.
    #[allow(clippy::too_many_arguments)]
    unsafe fn pci_set_kdl_fb(
        &self,
        _mach: &Self::MachineHandle,
        _pt_handle: u32,
        _enable: bool,
        _bar_index: u32,
        _bar_offset: u64,
        _width: u32,
        _height: u32,
        _stride: u32,
        _depth: u32,
    ) -> Result<()> {
        Err(anyhow!("pci_set_kdl_fb unsupported on this backend"))
    }

    /// Map a host physical MMIO range (PCIe BAR) into guest physical memory.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn gpa_map_mmio(
        &self,
        _mach: &Self::MachineHandle,
        _pt_handle: u32,
        _gpa: u64,
        _hpa: u64,
        _size: u64,
        _memtype: u32,
    ) -> Result<()> {
        Err(anyhow!("gpa_map_mmio unsupported on this backend"))
    }

    /// Unmap a previously mapped MMIO range from guest physical memory.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn gpa_unmap_mmio(
        &self,
        _mach: &Self::MachineHandle,
        _gpa: u64,
        _size: u64,
    ) -> Result<()> {
        Err(anyhow!("gpa_unmap_mmio unsupported on this backend"))
    }

    /// Map a host virtual memory range into the machine's IOMMU DMA translation table.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn iommu_map(
        &self,
        _mach: &Self::MachineHandle,
        _hva: usize,
        _gpa: u64,
        _size: usize,
        _flags: u32,
    ) -> Result<()> {
        Err(anyhow!("iommu_map unsupported on this backend"))
    }

    /// Unmap a guest physical memory range from the machine's IOMMU DMA translation table.
    /// # Safety
    /// Dereferences raw pointers.
    unsafe fn iommu_unmap(
        &self,
        _mach: &Self::MachineHandle,
        _gpa: u64,
        _size: usize,
    ) -> Result<()> {
        Err(anyhow!("iommu_unmap unsupported on this backend"))
    }
}

/// Real NVMM backend implementation.
pub struct NvmmBackend;

/// Wrapper for `NvmmMachine` backed by a pinned `UnsafeCell` so concurrent FFI calls
/// pass `UnsafeCell::get()` directly to C without materializing aliasing `&mut` references.
pub struct NvmmMachineHandle(pub Pin<Box<UnsafeCell<NvmmMachine>>>);
unsafe impl Send for NvmmMachineHandle {}
unsafe impl Sync for NvmmMachineHandle {}

impl NvmmMachineHandle {
    #[must_use]
    pub fn new(raw: NvmmMachine) -> Self {
        Self(Box::pin(UnsafeCell::new(raw)))
    }

    /// Allocate a zero-initialized `NvmmMachineHandle` for FFI creation or mock tests.
    ///
    /// # Safety
    /// Caller must initialize the underlying `NvmmMachine` via `nvmm_machine_create` before
    /// passing it to real NVMM FFI calls (or only use it with `MockBackend`).
    #[must_use]
    pub unsafe fn zeroed() -> Self {
        Self::new(unsafe { std::mem::zeroed() })
    }

    #[must_use]
    pub fn as_ptr(&self) -> *mut NvmmMachine {
        self.0.get()
    }
}

/// Wrapper for `NvmmVcpu` to implement Send
pub struct NvmmVcpuHandle(pub Box<NvmmVcpu>);
unsafe impl Send for NvmmVcpuHandle {}

fn parse_nvmm_exit(
    exit: &crate::system::nvmm::sys::NvmmX64Exit,
    state: Option<&NvmmX64State>,
) -> VmExit {
    match exit.reason {
        NVMM_EXIT_IO => {
            let io_exit = unsafe { exit.u.io };

            let mut data = [0u8; 8];
            if !io_exit.in_
                && let Some(s) = state
            {
                let rax = s.gprs[regs::GPR_RAX];
                let len = usize::from(io_exit.operand_size).min(data.len());
                data[..len].copy_from_slice(&rax.to_le_bytes()[..len]);
            }

            VmExit::Io {
                port: io_exit.port,
                is_in: io_exit.in_,
                data,
                op_size: io_exit.operand_size,
                npc: io_exit.npc,
            }
        }
        NVMM_EXIT_MEMORY => {
            let mut value = 0;
            let mem = unsafe { exit.u.mem };
            let is_write = (mem.prot & 2) != 0;
            if is_write {
                let inst_len = std::cmp::min(usize::from(mem.inst_len), mem.inst_bytes.len());
                let inst_slice = &mem.inst_bytes[..inst_len];
                let mut decoder = Decoder::with_ip(64, inst_slice, 0, DecoderOptions::NONE);
                if let Some(instruction) = decoder.iter().next() {
                    let op1 = instruction.op1_kind();
                    if op1 == OpKind::Register {
                        let reg = instruction.op1_register();
                        if let Some(s) = state {
                            value = regs::read_gpr_reg(&s.gprs, reg);
                        }
                    } else {
                        match op1 {
                            OpKind::Immediate8
                            | OpKind::Immediate16
                            | OpKind::Immediate32
                            | OpKind::Immediate64
                            | OpKind::Immediate8to16
                            | OpKind::Immediate8to32
                            | OpKind::Immediate8to64
                            | OpKind::Immediate32to64 => {
                                value = instruction.immediate(1);
                            }
                            _ => {}
                        }
                    }
                }
            }
            VmExit::Memory {
                gpa: mem.gpa,
                is_write,
                inst_len: mem.inst_len,
                inst_bytes: mem.inst_bytes,
                value,
            }
        }
        NVMM_EXIT_RDMSR => {
            let msr_exit = unsafe { exit.u.rdmsr };
            VmExit::RdMsr {
                msr: msr_exit.msr,
                npc: msr_exit.npc,
            }
        }
        NVMM_EXIT_WRMSR => {
            let msr_exit = unsafe { exit.u.wrmsr };
            VmExit::WrMsr {
                msr: msr_exit.msr,
                val: msr_exit.val,
                npc: msr_exit.npc,
            }
        }
        NVMM_EXIT_SHUTDOWN => VmExit::Shutdown,
        NVMM_EXIT_INT_READY => VmExit::InterruptWindow,
        NVMM_EXIT_HALTED => {
            // On real x86-64, RFLAGS bit 1 is always 1; rflags == 0 only occurs in
            // zero-initialized mock exits, which we treat as resumable idle.
            let rflags = exit.exitstate.rflags;
            let interrupts_disabled = rflags != 0 && (rflags & 0x200) == 0;
            VmExit::Halted {
                interrupts_disabled,
            }
        }
        NVMM_EXIT_MONITOR => {
            let npc = unsafe { exit.u.insn.npc };
            if npc != 0 {
                VmExit::Monitor { npc }
            } else if let Some(s) = state {
                VmExit::Monitor {
                    npc: s.gprs[regs::GPR_RIP],
                }
            } else {
                VmExit::Unknown(NVMM_EXIT_MONITOR)
            }
        }
        NVMM_EXIT_MWAIT => {
            let npc = unsafe { exit.u.insn.npc };
            if npc != 0 {
                VmExit::Mwait { npc }
            } else if let Some(s) = state {
                VmExit::Mwait {
                    npc: s.gprs[regs::GPR_RIP],
                }
            } else {
                VmExit::Unknown(NVMM_EXIT_MWAIT)
            }
        }
        0xffff_ffff_ffff_ffff => {
            let hw = unsafe { exit.u.inv.hwcode };
            log::error!("NVMM: Hardware error or unhandled exit (hwcode={hw:#x})");
            VmExit::Unknown(0xffff_ffff_ffff_ffff)
        }
        r => VmExit::Unknown(r),
    }
}

type FnNvmmHvaAttach = unsafe extern "C" fn(*mut NvmmMachine, usize, usize) -> libc::c_int;

impl NvmmBackend {
    /// Resolve `nvmm_hva_attach` once from the host `libnvmm.so` symbol table.
    pub fn resolve_hva_attach() -> Option<FnNvmmHvaAttach> {
        static CACHE: std::sync::OnceLock<Option<FnNvmmHvaAttach>> = std::sync::OnceLock::new();
        *CACHE.get_or_init(|| {
            #[cfg(target_os = "haiku")]
            {
                let sym = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"nvmm_hva_attach".as_ptr()) };
                if sym.is_null() {
                    None
                } else {
                    Some(unsafe { std::mem::transmute::<*mut c_void, FnNvmmHvaAttach>(sym) })
                }
            }
            #[cfg(not(target_os = "haiku"))]
            {
                None
            }
        })
    }

    /// Returns `true` when the host `libnvmm.so` exports `nvmm_hva_attach`.
    pub fn has_hva_attach() -> bool {
        Self::resolve_hva_attach().is_some()
    }
}

impl HypervisorBackend for NvmmBackend {
    type MachineHandle = NvmmMachineHandle;
    type VcpuHandle = NvmmVcpuHandle;

    fn create_vcpu_handle(&self) -> Self::VcpuHandle {
        NvmmVcpuHandle(Box::new(unsafe { std::mem::zeroed() }))
    }

    unsafe fn machine_destroy(&self, mach: &Self::MachineHandle) -> i32 {
        unsafe { nvmm_machine_destroy(mach.as_ptr()) }
    }

    unsafe fn hva_map(&self, mach: &Self::MachineHandle, hva: usize, size: usize) -> i32 {
        unsafe { nvmm_hva_map(mach.as_ptr(), hva, size) }
    }

    unsafe fn hva_attach(&self, mach: &Self::MachineHandle, hva: usize, size: usize) -> i32 {
        let Some(func) = Self::resolve_hva_attach() else {
            return -1;
        };
        unsafe { func(mach.as_ptr(), hva, size) }
    }

    unsafe fn hva_unmap(&self, mach: &Self::MachineHandle, hva: usize, size: usize) -> i32 {
        unsafe { nvmm_hva_unmap(mach.as_ptr(), hva, size) }
    }

    unsafe fn gpa_map(
        &self,
        mach: &Self::MachineHandle,
        hva: usize,
        gpa: u64,
        size: usize,
        flags: i32,
    ) -> i32 {
        unsafe { nvmm_gpa_map(mach.as_ptr(), hva, gpa, size, flags) }
    }

    unsafe fn gpa_unmap(
        &self,
        mach: &Self::MachineHandle,
        hva: usize,
        gpa: u64,
        size: usize,
    ) -> i32 {
        unsafe { nvmm_gpa_unmap(mach.as_ptr(), hva, gpa, size) }
    }

    unsafe fn vcpu_create(
        &self,
        mach: &Self::MachineHandle,
        cpuid: NvmmCpuid,
        vcpu: &mut Self::VcpuHandle,
    ) -> i32 {
        unsafe { nvmm_vcpu_create(mach.as_ptr(), cpuid, &raw mut *vcpu.0) }
    }

    unsafe fn vcpu_destroy(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
    ) -> i32 {
        unsafe { nvmm_vcpu_destroy(mach.as_ptr(), &raw mut *vcpu.0) }
    }

    unsafe fn vcpu_run(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
    ) -> Result<VmExit> {
        let ret = unsafe { nvmm_vcpu_run(mach.as_ptr(), &raw mut *vcpu.0) };
        if ret != 0 {
            let err = io::Error::last_os_error();
            let raw_err = err.raw_os_error().unwrap_or(0);
            if raw_err == 4 || raw_err == -2147483638 {
                // EINTR (4) or B_INTERRUPTED (-2147483638)
                log::debug!("VMM: nvmm_vcpu_run interrupted (raw error {raw_err})");
                return Ok(VmExit::Interrupted);
            }
            log::error!("VMM: nvmm_vcpu_run failed: {err} (raw error {raw_err})");
            return Err(err.into());
        }

        let vcpu_ptr = &mut *vcpu.0;
        let exit_ptr = vcpu_ptr.exit;
        if exit_ptr.is_null() {
            return Err(anyhow!("Exit struct is null"));
        }
        let exit = unsafe { *exit_ptr };

        let state_ptr = vcpu_ptr.state;
        let state = if state_ptr.is_null() {
            None
        } else {
            Some(unsafe { &*state_ptr })
        };

        Ok(parse_nvmm_exit(&exit, state))
    }

    unsafe fn get_vcpu_state(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
        flags: u64,
    ) -> Result<NvmmX64State> {
        let ret = unsafe { nvmm_vcpu_getstate(mach.as_ptr(), &raw mut *vcpu.0, flags) };
        if ret != 0 {
            return Err(io::Error::last_os_error().into());
        }
        let vcpu_ptr = &mut *vcpu.0;
        let state_ptr = vcpu_ptr.state;
        if state_ptr.is_null() {
            return Err(anyhow!("State ptr is null"));
        }
        Ok(unsafe { *state_ptr })
    }

    unsafe fn set_vcpu_state(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
        state: &NvmmX64State,
        flags: u64,
    ) -> Result<()> {
        let vcpu_ptr = &mut *vcpu.0;
        let state_ptr = vcpu_ptr.state;
        if state_ptr.is_null() {
            return Err(anyhow!("State ptr is null"));
        }
        unsafe {
            let dst = &mut *state_ptr;
            if flags == NVMM_X64_STATE_ALL {
                *dst = *state;
            } else {
                if (flags & NVMM_X64_STATE_SEGS) != 0 {
                    dst.segs = state.segs;
                }
                if (flags & NVMM_X64_STATE_GPRS) != 0 {
                    dst.gprs = state.gprs;
                }
                if (flags & NVMM_X64_STATE_CRS) != 0 {
                    dst.crs = state.crs;
                }
                if (flags & NVMM_X64_STATE_DRS) != 0 {
                    dst.drs = state.drs;
                }
                if (flags & NVMM_X64_STATE_MSRS) != 0 {
                    dst.msrs = state.msrs;
                }
                if (flags & NVMM_X64_STATE_INTR) != 0 {
                    dst.intr = state.intr;
                }
                if (flags & NVMM_X64_STATE_FPU) != 0 {
                    dst.fpu = state.fpu;
                }
            }
        }
        let ret = unsafe { nvmm_vcpu_setstate(mach.as_ptr(), &raw mut *vcpu.0, flags) };
        if ret != 0 {
            return Err(io::Error::last_os_error().into());
        }
        Ok(())
    }

    unsafe fn configure_cpuid(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
        leaf: u32,
        set_eax: u32,
        set_ebx: u32,
        set_ecx: u32,
        set_edx: u32,
        del_eax: u32,
        del_ebx: u32,
        del_ecx: u32,
        del_edx: u32,
    ) -> Result<()> {
        let conf = NvmmVcpuConfCpuid {
            mask: 1,
            leaf,
            u: NvmmVcpuConfCpuidUnion {
                mask: NvmmVcpuConfCpuidMask {
                    set: NvmmCpuidSet {
                        eax: set_eax,
                        ebx: set_ebx,
                        ecx: set_ecx,
                        edx: set_edx,
                    },
                    del: NvmmCpuidSet {
                        eax: del_eax,
                        ebx: del_ebx,
                        ecx: del_ecx,
                        edx: del_edx,
                    },
                },
            },
        };
        let ret = unsafe {
            nvmm_vcpu_configure(
                mach.as_ptr(),
                &raw mut *vcpu.0,
                NVMM_VCPU_CONF_CPUID,
                &raw const conf as *mut c_void,
            )
        };
        if ret != 0 {
            return Err(io::Error::last_os_error().into());
        }
        Ok(())
    }

    unsafe fn vcpu_inject(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
        vector: u8,
    ) -> i32 {
        let vcpu_ptr = &mut *vcpu.0;
        let event_ptr = vcpu_ptr.event;
        if event_ptr.is_null() {
            return -1;
        }
        let event = NvmmX64Event {
            type_: NVMM_VCPU_EVENT_INTR,
            vector,
            u: NvmmX64EventUnion { pad: [0; 8] },
        };
        unsafe { *event_ptr = event };
        let ret = unsafe { nvmm_vcpu_inject(mach.as_ptr(), &raw mut *vcpu.0) };
        if ret != 0 {
            log::debug!("VMM: nvmm_vcpu_inject failed: {ret}");
        } else {
            log::debug!("VMM: Backend Injected Vector {vector} (type=INTR)");
        }
        ret
    }

    unsafe fn vcpu_dump(&self, mach: &Self::MachineHandle, vcpu: &mut Self::VcpuHandle) {
        unsafe { nvmm_vcpu_dump(mach.as_ptr(), &raw mut *vcpu.0) }
    }

    fn get_host_cpuids(&self) -> Result<Vec<NvmmCpuidEntry>> {
        let mut entries = Vec::new();

        // Standard Leaves
        // Get max basic leaf
        let max_basic = raw_cpuid::native_cpuid::cpuid_count(0, 0).eax;

        for i in 0..=max_basic {
            let res = raw_cpuid::native_cpuid::cpuid_count(i, 0);

            // Skip all-zero entries (unless it's leaf 0, which shouldn't be zero anyway)
            if i != 0 && res.eax == 0 && res.ebx == 0 && res.ecx == 0 && res.edx == 0 {
                continue;
            }

            entries.push(NvmmCpuidEntry {
                leaf: i,
                sub_leaf: None, // We treat index 0 as main, potentially add sub-leaves if significant
                eax: res.eax,
                ebx: res.ebx,
                ecx: res.ecx,
                edx: res.edx,
            });

            // Handle specific leaves with sub-leaves
            if i == 4
                || i == 7
                || i == 0xb
                || i == 0xd
                || i == 0xf
                || i == 0x10
                || i == 0x14
                || i == 0x18
                || i == 0x1f
            {
                // 4: Cache Params (deterministic)
                // 7: Extended Features
                // b: Topology
                // d: XSAVE
                // f: L3 Cache QoS
                // 10: RDT
                // 14: Processor Trace
                // 18: Address Translation
                // 1f: V2 Topology

                // We should iterate subleaves until invalid?
                // Loop 1..N
                for sub in 1..64 {
                    // Arbitrary limit
                    let sub_res = raw_cpuid::native_cpuid::cpuid_count(i, sub);
                    // Check validity condition (differ per leaf)
                    // For leaf 4, type=0 means invalid
                    if i == 4 && sub_res.eax.trailing_zeros() >= 5 {
                        break;
                    }
                    if i == 7
                        && sub > 0
                        && sub_res.eax == 0
                        && sub_res.ebx == 0
                        && sub_res.ecx == 0
                        && sub_res.edx == 0
                    {
                        break;
                    }
                    // For others, all-zero is usually a good stop indicator or matching leaf 0

                    entries.push(NvmmCpuidEntry {
                        leaf: i,
                        sub_leaf: Some(sub),
                        eax: sub_res.eax,
                        ebx: sub_res.ebx,
                        ecx: sub_res.ecx,
                        edx: sub_res.edx,
                    });
                }
            }
        }

        // Extended Leaves
        let max_ext = raw_cpuid::native_cpuid::cpuid_count(0x80000000, 0).eax;
        if max_ext >= 0x80000000 {
            for i in 0x80000000..=max_ext {
                let res = raw_cpuid::native_cpuid::cpuid_count(i, 0);

                // Skip all-zero entries
                if res.eax == 0 && res.ebx == 0 && res.ecx == 0 && res.edx == 0 {
                    continue;
                }

                entries.push(NvmmCpuidEntry {
                    leaf: i,
                    sub_leaf: None,
                    eax: res.eax,
                    ebx: res.ebx,
                    ecx: res.ecx,
                    edx: res.edx,
                });
            }
        }

        Ok(entries)
    }

    fn xcr0_mask(&self) -> u64 {
        let mut cap = crate::system::nvmm::sys::NvmmCapability::default();
        let rc = unsafe { crate::system::nvmm::sys::nvmm_capability(&raw mut cap) };
        if rc == 0 {
            cap.arch.xcr0_mask
        } else {
            log::warn!("nvmm_capability() failed (rc={rc}); assuming xcr0_mask=0");
            0
        }
    }

    unsafe fn request_interrupt_window(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
    ) -> Result<()> {
        use crate::system::nvmm::sys::{NVMM_INTWIN_INT, nvmm_vcpu_intwin};
        let ret = unsafe { nvmm_vcpu_intwin(mach.as_ptr(), &raw mut *vcpu.0, NVMM_INTWIN_INT) };
        if ret == 0 {
            log::debug!("VMM: Backend requested interrupt window (type=INT)");
            Ok(())
        } else {
            log::debug!("VMM: nvmm_vcpu_intwin failed: {ret}");
            Err(anyhow::anyhow!("Failed to request interrupt window"))
        }
    }

    unsafe fn vlapic_read(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
        reg: u64,
    ) -> Result<u64> {
        use crate::system::nvmm::sys::nvmm_vlapic_read;
        let mut val = 0;
        let ret = unsafe { nvmm_vlapic_read(mach.as_ptr(), &raw mut *vcpu.0, reg, &raw mut val) };
        if ret == 0 {
            Ok(val)
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn vlapic_write(
        &self,
        mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
        reg: u64,
        val: u64,
    ) -> Result<()> {
        use crate::system::nvmm::sys::nvmm_vlapic_write;
        let ret = unsafe { nvmm_vlapic_write(mach.as_ptr(), &raw mut *vcpu.0, reg, val) };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn vioapic_read(&self, mach: &Self::MachineHandle, reg: u32) -> Result<u64> {
        use crate::system::nvmm::sys::nvmm_vioapic_read;
        let mut val = 0;
        let ret = unsafe { nvmm_vioapic_read(mach.as_ptr(), reg, &raw mut val) };
        if ret == 0 {
            Ok(val)
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn vioapic_write(
        &self,
        mach: &Self::MachineHandle,
        reg: u32,
        val: u64,
    ) -> Result<()> {
        use crate::system::nvmm::sys::nvmm_vioapic_write;
        let ret = unsafe { nvmm_vioapic_write(mach.as_ptr(), reg, val) };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn vpic_read(&self, mach: &Self::MachineHandle, port: u32) -> Result<u8> {
        use crate::system::nvmm::sys::nvmm_vpic_read;
        let mut val = 0;
        let ret = unsafe { nvmm_vpic_read(mach.as_ptr(), port, &raw mut val) };
        if ret == 0 {
            Ok(val)
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn vpic_write(&self, mach: &Self::MachineHandle, port: u32, val: u8) -> Result<()> {
        use crate::system::nvmm::sys::nvmm_vpic_write;
        let ret = unsafe { nvmm_vpic_write(mach.as_ptr(), port, val) };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn vioapic_set_irq(
        &self,
        mach: &Self::MachineHandle,
        irq: i32,
        level: bool,
    ) -> Result<()> {
        use crate::system::nvmm::sys::nvmm_vioapic_set_irq;
        let ret = unsafe { nvmm_vioapic_set_irq(mach.as_ptr(), irq, level) };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn vpic_set_irq(
        &self,
        mach: &Self::MachineHandle,
        irq: i32,
        level: bool,
    ) -> Result<()> {
        use crate::system::nvmm::sys::nvmm_vpic_set_irq;
        let ret = unsafe { nvmm_vpic_set_irq(mach.as_ptr(), irq, level) };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn vlapic_msi(
        &self,
        mach: &Self::MachineHandle,
        addr: u64,
        data: u32,
    ) -> Result<()> {
        use crate::system::nvmm::sys::nvmm_vlapic_msi;
        let ret = unsafe { nvmm_vlapic_msi(mach.as_ptr(), addr, data) };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    fn iommu_info(&self) -> Result<NvmmIocIommuInfo> {
        let mut info = NvmmIocIommuInfo::default();
        let ret = unsafe { nvmm_iommu_info(&raw mut info) };
        if ret == 0 {
            Ok(info)
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    fn iommu_capability(&self) -> Result<u32> {
        let mut kind = 0u32;
        let ret = unsafe { nvmm_iommu_capability(&raw mut kind) };
        if ret == 0 {
            Ok(kind)
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    fn pci_check(&self, segment: u16, bus: u8, dev: u8, func: u8) -> Result<()> {
        let ret = unsafe { nvmm_pci_check(segment, bus, dev, func) };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn pci_attach(
        &self,
        mach: &Self::MachineHandle,
        segment: u16,
        bus: u8,
        dev: u8,
        func: u8,
    ) -> Result<NvmmIocPciAttach> {
        let mut info = NvmmIocPciAttach::default();
        let ret = unsafe { nvmm_pci_attach(mach.as_ptr(), segment, bus, dev, func, &raw mut info) };
        if ret == 0 {
            Ok(info)
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn pci_detach(&self, mach: &Self::MachineHandle, pt_handle: u32) -> Result<()> {
        let ret = unsafe { nvmm_pci_detach(mach.as_ptr(), pt_handle) };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn pci_config_read(
        &self,
        mach: &Self::MachineHandle,
        pt_handle: u32,
        offset: u16,
        size: u8,
    ) -> Result<u32> {
        let mut val = 0u32;
        let ret =
            unsafe { nvmm_pci_config_read(mach.as_ptr(), pt_handle, offset, size, &raw mut val) };
        if ret == 0 {
            Ok(val)
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn pci_config_write(
        &self,
        mach: &Self::MachineHandle,
        pt_handle: u32,
        offset: u16,
        size: u8,
        val: u32,
    ) -> Result<()> {
        let ret = unsafe { nvmm_pci_config_write(mach.as_ptr(), pt_handle, offset, size, val) };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn pci_reset(&self, mach: &Self::MachineHandle, pt_handle: u32) -> Result<()> {
        let ret = unsafe { nvmm_pci_reset(mach.as_ptr(), pt_handle) };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn pci_msi_map(
        &self,
        mach: &Self::MachineHandle,
        pt_handle: u32,
        vector_index: u32,
        use_msix: bool,
        guest_msi_addr: u64,
        guest_msi_data: u32,
    ) -> Result<()> {
        let ret = unsafe {
            nvmm_pci_msi_map(
                mach.as_ptr(),
                pt_handle,
                vector_index,
                use_msix,
                guest_msi_addr,
                guest_msi_data,
            )
        };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn pci_msi_unmap(&self, mach: &Self::MachineHandle, pt_handle: u32) -> Result<()> {
        let ret = unsafe { nvmm_pci_msi_unmap(mach.as_ptr(), pt_handle) };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn pci_set_kdl_fb(
        &self,
        mach: &Self::MachineHandle,
        pt_handle: u32,
        enable: bool,
        bar_index: u32,
        bar_offset: u64,
        width: u32,
        height: u32,
        stride: u32,
        depth: u32,
    ) -> Result<()> {
        let ret = unsafe {
            nvmm_pci_set_kdl_fb(
                mach.as_ptr(),
                pt_handle,
                enable,
                bar_index,
                bar_offset,
                width,
                height,
                stride,
                depth,
            )
        };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn gpa_map_mmio(
        &self,
        mach: &Self::MachineHandle,
        pt_handle: u32,
        gpa: u64,
        hpa: u64,
        size: u64,
        memtype: u32,
    ) -> Result<()> {
        let ret = unsafe { nvmm_gpa_map_mmio(mach.as_ptr(), pt_handle, gpa, hpa, size, memtype) };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn gpa_unmap_mmio(
        &self,
        mach: &Self::MachineHandle,
        gpa: u64,
        size: u64,
    ) -> Result<()> {
        let ret = unsafe { nvmm_gpa_unmap_mmio(mach.as_ptr(), gpa, size) };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn iommu_map(
        &self,
        mach: &Self::MachineHandle,
        hva: usize,
        gpa: u64,
        size: usize,
        flags: u32,
    ) -> Result<()> {
        let ret = unsafe { nvmm_iommu_map(mach.as_ptr(), hva, gpa, size, flags) };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }

    unsafe fn iommu_unmap(
        &self,
        mach: &Self::MachineHandle,
        gpa: u64,
        size: usize,
    ) -> Result<()> {
        let ret = unsafe { nvmm_iommu_unmap(mach.as_ptr(), gpa, size) };
        if ret == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error().into())
        }
    }
}

#[cfg(test)]
pub type CpuidConfigEntry = (u32, u32, u32, u32, u32);
#[cfg(test)]
pub type PciMsiMapEntry = (u32, u32, bool, u64, u32);
#[cfg(test)]
pub type GpaMmioMapEntry = (u32, u64, u64, u64, u32);

#[cfg(test)]
pub struct MockBackend {
    #[allow(clippy::type_complexity)]
    pub run_behaviors: std::sync::Mutex<
        std::collections::VecDeque<
            Box<dyn Fn(&mut crate::system::nvmm::sys::NvmmX64Exit) -> i32 + Send + Sync>,
        >,
    >,
    pub msi_log: std::sync::Mutex<Vec<(u64, u32)>>,
    pub gpa_map_log: std::sync::Mutex<Vec<(u64, usize, i32)>>,
    pub host_cpuids: std::sync::Mutex<Vec<NvmmCpuidEntry>>,
    /// Recorded `(leaf, set_eax, set_ebx, set_ecx, set_edx)` tuples from `configure_cpuid`.
    pub cpuid_config_log: std::sync::Mutex<Vec<CpuidConfigEntry>>,
    /// Recorded `(leaf, del_eax, del_ebx, del_ecx, del_edx)` tuples from `configure_cpuid`.
    pub cpuid_del_log: std::sync::Mutex<Vec<CpuidConfigEntry>>,
    pub xcr0_mask: std::sync::atomic::AtomicU64,
    pub vlapic_writes: std::sync::Mutex<Vec<(u64, u64)>>,
    // PCI passthrough / IOMMU mock state & fault injection
    pub mock_iommu_info: std::sync::Mutex<NvmmIocIommuInfo>,
    pub mock_pci_config: std::sync::Mutex<std::collections::HashMap<(u32, u16), u8>>,
    pub pci_config_writes: std::sync::Mutex<Vec<(u32, u16, u8, u32)>>,
    pub pci_msi_maps: std::sync::Mutex<Vec<PciMsiMapEntry>>,
    pub pci_msi_unmaps: std::sync::Mutex<Vec<u32>>,
    pub pci_detaches: std::sync::Mutex<Vec<u32>>,
    pub gpa_mmio_maps: std::sync::Mutex<Vec<GpaMmioMapEntry>>,
    pub gpa_mmio_unmaps: std::sync::Mutex<Vec<(u64, u64)>>,
    pub iommu_maps: std::sync::Mutex<Vec<(usize, u64, usize, u32)>>,
    pub iommu_unmaps: std::sync::Mutex<Vec<(u64, usize)>>,
    pub fail_pci_detach: std::sync::atomic::AtomicBool,
    pub fail_iommu_unmap: std::sync::atomic::AtomicBool,
    pub machine_destroys: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
impl Default for MockBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
impl MockBackend {
    pub fn new() -> Self {
        Self {
            run_behaviors: std::sync::Mutex::new(std::collections::VecDeque::new()),
            msi_log: std::sync::Mutex::new(Vec::new()),
            gpa_map_log: std::sync::Mutex::new(Vec::new()),
            host_cpuids: std::sync::Mutex::new(Vec::new()),
            cpuid_config_log: std::sync::Mutex::new(Vec::new()),
            cpuid_del_log: std::sync::Mutex::new(Vec::new()),
            xcr0_mask: std::sync::atomic::AtomicU64::new(0x7),
            vlapic_writes: std::sync::Mutex::new(Vec::new()),
            mock_iommu_info: std::sync::Mutex::new(NvmmIocIommuInfo::default()),
            mock_pci_config: std::sync::Mutex::new(std::collections::HashMap::new()),
            pci_config_writes: std::sync::Mutex::new(Vec::new()),
            pci_msi_maps: std::sync::Mutex::new(Vec::new()),
            pci_msi_unmaps: std::sync::Mutex::new(Vec::new()),
            pci_detaches: std::sync::Mutex::new(Vec::new()),
            gpa_mmio_maps: std::sync::Mutex::new(Vec::new()),
            gpa_mmio_unmaps: std::sync::Mutex::new(Vec::new()),
            iommu_maps: std::sync::Mutex::new(Vec::new()),
            iommu_unmaps: std::sync::Mutex::new(Vec::new()),
            fail_pci_detach: std::sync::atomic::AtomicBool::new(false),
            fail_iommu_unmap: std::sync::atomic::AtomicBool::new(false),
            machine_destroys: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub fn queue_run_behavior<F>(&self, behavior: F)
    where
        F: Fn(&mut crate::system::nvmm::sys::NvmmX64Exit) -> i32 + Send + Sync + 'static,
    {
        self.run_behaviors
            .lock()
            .expect("Poisoned lock")
            .push_back(Box::new(behavior));
    }
}

#[cfg(test)]
impl HypervisorBackend for MockBackend {
    type MachineHandle = NvmmMachineHandle;
    type VcpuHandle = NvmmVcpuHandle;

    fn create_vcpu_handle(&self) -> Self::VcpuHandle {
        NvmmVcpuHandle(Box::new(unsafe { std::mem::zeroed() }))
    }

    unsafe fn machine_destroy(&self, _mach: &Self::MachineHandle) -> i32 {
        self.machine_destroys
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        0
    }
    unsafe fn hva_map(&self, _mach: &Self::MachineHandle, _hva: usize, _size: usize) -> i32 {
        0
    }
    unsafe fn gpa_map(
        &self,
        _mach: &Self::MachineHandle,
        _hva: usize,
        gpa: u64,
        size: usize,
        flags: i32,
    ) -> i32 {
        self.gpa_map_log
            .lock()
            .expect("Poisoned gpa_map_log lock")
            .push((gpa, size, flags));
        0
    }
    unsafe fn vcpu_create(
        &self,
        _mach: &Self::MachineHandle,
        _cpuid: NvmmCpuid,
        _vcpu: &mut Self::VcpuHandle,
    ) -> i32 {
        0
    }
    unsafe fn vcpu_destroy(
        &self,
        _mach: &Self::MachineHandle,
        _vcpu: &mut Self::VcpuHandle,
    ) -> i32 {
        0
    }
    unsafe fn vcpu_run(
        &self,
        _mach: &Self::MachineHandle,
        vcpu: &mut Self::VcpuHandle,
    ) -> Result<VmExit> {
        let mut behaviors = self.run_behaviors.lock().expect("Poisoned lock");
        if let Some(behavior) = behaviors.pop_front() {
            unsafe {
                let vcpu_ptr = &mut *vcpu.0;
                let exit_ptr = vcpu_ptr.exit;
                if !exit_ptr.is_null() {
                    let ret = behavior(&mut *exit_ptr);
                    if ret != 0 {
                        // For mock, returning error or interrupted
                        return Ok(VmExit::Interrupted); // Simplified
                    }
                    // Parse the exit struct
                    Ok(parse_nvmm_exit(&*exit_ptr, None))
                } else {
                    Err(anyhow!("Exit ptr null in mock"))
                }
            }
        } else {
            Ok(VmExit::Unknown(0))
        }
    }
    unsafe fn get_vcpu_state(
        &self,
        _mach: &Self::MachineHandle,
        _vcpu: &mut Self::VcpuHandle,
        _flags: u64,
    ) -> Result<NvmmX64State> {
        Ok(NvmmX64State::default())
    }

    unsafe fn set_vcpu_state(
        &self,
        _mach: &Self::MachineHandle,
        _vcpu: &mut Self::VcpuHandle,
        _state: &NvmmX64State,
        _flags: u64,
    ) -> Result<()> {
        Ok(())
    }

    unsafe fn configure_cpuid(
        &self,
        _mach: &Self::MachineHandle,
        _vcpu: &mut Self::VcpuHandle,
        leaf: u32,
        set_eax: u32,
        set_ebx: u32,
        set_ecx: u32,
        set_edx: u32,
        del_eax: u32,
        del_ebx: u32,
        del_ecx: u32,
        del_edx: u32,
    ) -> Result<()> {
        self.cpuid_config_log
            .lock()
            .expect("Poisoned cpuid_config_log lock")
            .push((leaf, set_eax, set_ebx, set_ecx, set_edx));
        self.cpuid_del_log
            .lock()
            .expect("Poisoned cpuid_del_log lock")
            .push((leaf, del_eax, del_ebx, del_ecx, del_edx));
        Ok(())
    }
    unsafe fn vcpu_inject(
        &self,
        _mach: &Self::MachineHandle,
        _vcpu: &mut Self::VcpuHandle,
        _vector: u8,
    ) -> i32 {
        0
    }
    unsafe fn vcpu_dump(&self, _mach: &Self::MachineHandle, _vcpu: &mut Self::VcpuHandle) {}
    fn get_host_cpuids(&self) -> Result<Vec<NvmmCpuidEntry>> {
        Ok(self
            .host_cpuids
            .lock()
            .expect("Poisoned host_cpuids lock")
            .clone())
    }

    fn xcr0_mask(&self) -> u64 {
        self.xcr0_mask.load(std::sync::atomic::Ordering::Relaxed)
    }

    unsafe fn request_interrupt_window(
        &self,
        _mach: &Self::MachineHandle,
        _vcpu: &mut Self::VcpuHandle,
    ) -> Result<()> {
        Ok(())
    }

    unsafe fn vlapic_read(
        &self,
        _mach: &Self::MachineHandle,
        _vcpu: &mut Self::VcpuHandle,
        _reg: u64,
    ) -> Result<u64> {
        Ok(0)
    }

    unsafe fn vlapic_write(
        &self,
        _mach: &Self::MachineHandle,
        _vcpu: &mut Self::VcpuHandle,
        reg: u64,
        val: u64,
    ) -> Result<()> {
        self.vlapic_writes
            .lock()
            .expect("Poisoned vlapic_writes lock")
            .push((reg, val));
        Ok(())
    }

    unsafe fn vioapic_read(&self, _mach: &Self::MachineHandle, _reg: u32) -> Result<u64> {
        Ok(0)
    }

    unsafe fn vioapic_write(
        &self,
        _mach: &Self::MachineHandle,
        _reg: u32,
        _val: u64,
    ) -> Result<()> {
        Ok(())
    }

    unsafe fn vpic_read(&self, _mach: &Self::MachineHandle, _port: u32) -> Result<u8> {
        Ok(0)
    }

    unsafe fn vpic_write(
        &self,
        _mach: &Self::MachineHandle,
        _port: u32,
        _val: u8,
    ) -> Result<()> {
        Ok(())
    }

    unsafe fn vioapic_set_irq(
        &self,
        _mach: &Self::MachineHandle,
        _irq: i32,
        _level: bool,
    ) -> Result<()> {
        Ok(())
    }

    unsafe fn vpic_set_irq(
        &self,
        _mach: &Self::MachineHandle,
        _irq: i32,
        _level: bool,
    ) -> Result<()> {
        Ok(())
    }

    unsafe fn vlapic_msi(
        &self,
        _mach: &Self::MachineHandle,
        addr: u64,
        data: u32,
    ) -> Result<()> {
        self.msi_log
            .lock()
            .expect("Poisoned msi_log lock")
            .push((addr, data));
        Ok(())
    }

    fn iommu_info(&self) -> Result<NvmmIocIommuInfo> {
        Ok(*self.mock_iommu_info.lock().expect("Poisoned lock"))
    }

    fn iommu_capability(&self) -> Result<u32> {
        Ok(self.mock_iommu_info.lock().expect("Poisoned lock").available)
    }

    fn pci_check(&self, _segment: u16, _bus: u8, _dev: u8, _func: u8) -> Result<()> {
        Ok(())
    }

    unsafe fn pci_attach(
        &self,
        _mach: &Self::MachineHandle,
        segment: u16,
        bus: u8,
        dev: u8,
        func: u8,
    ) -> Result<NvmmIocPciAttach> {
        Ok(NvmmIocPciAttach {
            segment,
            bus,
            dev,
            func,
            pt_handle: 1,
            ..Default::default()
        })
    }

    unsafe fn pci_detach(&self, _mach: &Self::MachineHandle, pt_handle: u32) -> Result<()> {
        self.pci_detaches
            .lock()
            .expect("Poisoned lock")
            .push(pt_handle);
        if self
            .fail_pci_detach
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return Err(anyhow!("mock pci_detach failure"));
        }
        Ok(())
    }

    unsafe fn pci_config_read(
        &self,
        _mach: &Self::MachineHandle,
        pt_handle: u32,
        offset: u16,
        size: u8,
    ) -> Result<u32> {
        let cfg = self.mock_pci_config.lock().expect("Poisoned lock");
        let mut val = 0u32;
        for i in 0..u16::from(size).min(4) {
            let byte = *cfg.get(&(pt_handle, offset.wrapping_add(i))).unwrap_or(&0);
            val |= u32::from(byte) << (u32::from(i) * 8);
        }
        Ok(val)
    }

    unsafe fn pci_config_write(
        &self,
        _mach: &Self::MachineHandle,
        pt_handle: u32,
        offset: u16,
        size: u8,
        val: u32,
    ) -> Result<()> {
        self.pci_config_writes
            .lock()
            .expect("Poisoned lock")
            .push((pt_handle, offset, size, val));
        let mut cfg = self.mock_pci_config.lock().expect("Poisoned lock");
        for i in 0..u16::from(size).min(4) {
            let byte = ((val >> (u32::from(i) * 8)) & 0xFF) as u8;
            cfg.insert((pt_handle, offset.wrapping_add(i)), byte);
        }
        Ok(())
    }

    unsafe fn pci_reset(&self, _mach: &Self::MachineHandle, _pt_handle: u32) -> Result<()> {
        Ok(())
    }

    unsafe fn pci_msi_map(
        &self,
        _mach: &Self::MachineHandle,
        pt_handle: u32,
        vector_index: u32,
        use_msix: bool,
        guest_msi_addr: u64,
        guest_msi_data: u32,
    ) -> Result<()> {
        self.pci_msi_maps.lock().expect("Poisoned lock").push((
            pt_handle,
            vector_index,
            use_msix,
            guest_msi_addr,
            guest_msi_data,
        ));
        Ok(())
    }

    unsafe fn pci_msi_unmap(&self, _mach: &Self::MachineHandle, pt_handle: u32) -> Result<()> {
        self.pci_msi_unmaps
            .lock()
            .expect("Poisoned lock")
            .push(pt_handle);
        Ok(())
    }

    unsafe fn pci_set_kdl_fb(
        &self,
        _mach: &Self::MachineHandle,
        _pt_handle: u32,
        _enable: bool,
        _bar_index: u32,
        _bar_offset: u64,
        _width: u32,
        _height: u32,
        _stride: u32,
        _depth: u32,
    ) -> Result<()> {
        Ok(())
    }

    unsafe fn gpa_map_mmio(
        &self,
        _mach: &Self::MachineHandle,
        pt_handle: u32,
        gpa: u64,
        hpa: u64,
        size: u64,
        memtype: u32,
    ) -> Result<()> {
        self.gpa_mmio_maps
            .lock()
            .expect("Poisoned lock")
            .push((pt_handle, gpa, hpa, size, memtype));
        Ok(())
    }

    unsafe fn gpa_unmap_mmio(
        &self,
        _mach: &Self::MachineHandle,
        gpa: u64,
        size: u64,
    ) -> Result<()> {
        self.gpa_mmio_unmaps
            .lock()
            .expect("Poisoned lock")
            .push((gpa, size));
        Ok(())
    }

    unsafe fn iommu_map(
        &self,
        _mach: &Self::MachineHandle,
        hva: usize,
        gpa: u64,
        size: usize,
        flags: u32,
    ) -> Result<()> {
        self.iommu_maps
            .lock()
            .expect("Poisoned lock")
            .push((hva, gpa, size, flags));
        Ok(())
    }

    unsafe fn iommu_unmap(
        &self,
        _mach: &Self::MachineHandle,
        gpa: u64,
        size: usize,
    ) -> Result<()> {
        self.iommu_unmaps
            .lock()
            .expect("Poisoned lock")
            .push((gpa, size));
        if self
            .fail_iommu_unmap
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return Err(anyhow!("mock iommu_unmap failure"));
        }
        Ok(())
    }
}
