// SPDX-License-Identifier: MIT

use crate::devices::pci::{HostBridge, PciDevice};
use crate::system::backend::HypervisorBackend;
use crate::system::machine::MachineHandleGuard;
use crate::system::nvmm::sys::{
    NVMM_MMIO_UC, NVMM_MMIO_WC, NVMM_PCI_BAR_64BIT, NVMM_PCI_BAR_IO, NVMM_PCI_BAR_PREFETCH,
    NvmmIocPciAttach,
};
use anyhow::{Context, Result, anyhow};
use std::fmt;
use std::sync::{Arc, RwLock};
use vm_device::device_manager::IoManager;

/// Standard process exit code indicating DMA revocation failed and host memory
/// must remain quarantined until reboot.
pub const DMA_QUARANTINE_EXIT_CODE: i32 = 5;

const PCI_CAP_ID_MSI: u8 = 0x05;
const PCI_MSI_CAP_OFFSET: u8 = 0x40;
const PCI_MSI_CTRL_ENABLE: u16 = 0x0001;
const PCI_MSI_CTRL_64BIT: u16 = 0x0080;
const PCI_CMD_MEM_SPACE: u16 = 0x0002;
const PCI_CMD_BUS_MASTER: u16 = 0x0004;
const PCI_STATUS_CAP_LIST: u16 = 0x0010;

/// Returned when DMA isolation cannot be guaranteed during passthrough teardown
/// (e.g. `nvmm_pci_detach` or `nvmm_iommu_unmap` failed). Callers MUST NOT free
/// or reuse DMA-reachable host memory and should exit with `DMA_QUARANTINE_EXIT_CODE`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DmaQuarantineError {
    pub pt_handle: u32,
    pub reason: String,
}

impl fmt::Display for DmaQuarantineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DMA quarantine triggered for pt_handle={}: {}",
            self.pt_handle, self.reason
        )
    }
}

impl std::error::Error for DmaQuarantineError {}

/// Describes a single PCIe BAR mapped into guest physical memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PciBarMapping {
    pub bar_idx: u8,
    pub guest_gpa: u64,
    pub host_hpa: u64,
    pub size: u64,
    pub is_64bit: bool,
    pub prefetchable: bool,
    pub memtype: u32,
    pub immutable: bool,
    pub mapped: bool,
}

/// Configuration options for attaching a passthrough PCIe device.
#[derive(Debug, Clone, Copy)]
pub struct PciPassthroughConfig {
    pub segment: u16,
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    /// If true, guest writes to BAR registers cannot relocate mapped GPAs.
    pub immutable_bars: bool,
    /// Expose a 64-bit MSI capability at offset `0x40` when hardware supports MSI/MSI-X.
    pub enable_msi: bool,
}

impl PciPassthroughConfig {
    #[must_use]
    pub const fn new(segment: u16, bus: u8, dev: u8, func: u8) -> Self {
        Self {
            segment,
            bus,
            dev,
            func,
            immutable_bars: true,
            enable_msi: true,
        }
    }
}

/// Dual 32-bit / 64-bit MMIO GPA allocator for passthrough PCIe BARs.
/// 32-bit BARs are placed strictly below 4 GiB; 64-bit BARs are placed above 4 GiB.
#[derive(Debug, Clone, Copy)]
pub struct PciMmioAllocator {
    pub cursor32: u64,
    pub limit32: u64,
    pub cursor64: u64,
    pub limit64: u64,
}

impl PciMmioAllocator {
    #[must_use]
    pub const fn new(cursor32: u64, limit32: u64, cursor64: u64, limit64: u64) -> Self {
        Self {
            cursor32,
            limit32,
            cursor64,
            limit64,
        }
    }

    pub fn allocate(&mut self, size: u64, is_64bit: bool) -> Result<u64> {
        let (cursor, limit) = if is_64bit {
            (&mut self.cursor64, self.limit64)
        } else {
            (&mut self.cursor32, self.limit32.min(0x1_0000_0000))
        };
        let gpa = align_up_pow2(*cursor, size).ok_or_else(|| anyhow!("BAR GPA alignment overflow"))?;
        let end = gpa
            .checked_add(size)
            .ok_or_else(|| anyhow!("BAR GPA end overflow"))?;
        if end > limit {
            return Err(anyhow!(
                "{}-bit BAR ({gpa:#x}..{end:#x}) exceeds MMIO limit {limit:#x}",
                if is_64bit { 64 } else { 32 }
            ));
        }
        *cursor = end;
        Ok(gpa)
    }
}

/// Generic VFIO-lite PCIe passthrough device backed by `HypervisorBackend`.
pub struct PciPassthroughDevice<B: HypervisorBackend> {
    backend: Arc<B>,
    mach: Arc<MachineHandleGuard<B>>,
    pt_handle: u32,
    attach_info: NvmmIocPciAttach,
    config: [u8; 256],
    bars: [Option<PciBarMapping>; 6],
    sizing_lo: [bool; 6],
    sizing_hi: [bool; 6],
    msi_cap_offset: Option<u8>,
    msi_mapped: bool,
    msi_addr: u64,
    msi_data: u32,
    detached: bool,
    quarantined: bool,
}

fn align_up_pow2(val: u64, align: u64) -> Option<u64> {
    let eff = align.max(4096);
    if !eff.is_power_of_two() {
        return None;
    }
    let mask = eff - 1;
    val.checked_add(mask).map(|v| v & !mask)
}

fn bar_flags_bits(is_64bit: bool, prefetchable: bool) -> u32 {
    let mut flags = 0u32;
    if is_64bit {
        flags |= 2 << 1;
    }
    if prefetchable {
        flags |= 1 << 3;
    }
    flags
}

fn write_le16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_le32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn read_le16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_le32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn config_byte_is_ro(pos: usize) -> bool {
    // Vendor/Device (0x00..0x03), Status (0x06..0x07), Rev/Class (0x08..0x0B),
    // Header Type (0x0E), BARs (0x10..0x27), CardBus/Subsys/ROM/CapPtr/Resv (0x28..0x3B),
    // Interrupt Pin/Min_Gnt/Max_Lat (0x3D..0x3F).
    pos < 0x04
        || (0x06..0x0C).contains(&pos)
        || pos == 0x0E
        || (0x10..0x28).contains(&pos)
        || (0x28..0x3C).contains(&pos)
        || (0x3D..0x40).contains(&pos)
}

impl<B: HypervisorBackend> PciPassthroughDevice<B> {
    /// Attach a host PCIe function via NVMM, allocate guest MMIO BAR GPAs using `alloc`
    /// (32-bit BARs below 4 GiB, 64-bit BARs above 4 GiB), and map each non-I/O BAR.
    ///
    /// # Safety
    /// `mach` must be a valid initialized machine handle for `backend`.
    pub unsafe fn attach(
        backend: Arc<B>,
        mach: Arc<MachineHandleGuard<B>>,
        cfg: PciPassthroughConfig,
        alloc: &mut PciMmioAllocator,
    ) -> Result<Self> {
        let info = unsafe {
            backend
                .pci_attach(&mach, cfg.segment, cfg.bus, cfg.dev, cfg.func)
                .with_context(|| {
                    format!(
                        "nvmm_pci_attach failed for {:04x}:{:02x}:{:02x}.{}",
                        cfg.segment, cfg.bus, cfg.dev, cfg.func
                    )
                })?
        };
        unsafe { Self::from_attached(backend, mach, info, cfg, alloc) }
    }

    /// Build a `PciPassthroughDevice` from an already-attached `NvmmIocPciAttach` descriptor.
    ///
    /// # Safety
    /// `mach` must be a valid initialized machine handle and `info.pt_handle` must be attached.
    pub unsafe fn from_attached(
        backend: Arc<B>,
        mach: Arc<MachineHandleGuard<B>>,
        info: NvmmIocPciAttach,
        cfg: PciPassthroughConfig,
        alloc: &mut PciMmioAllocator,
    ) -> Result<Self> {
        let mut config = [0u8; 256];
        write_le16(&mut config, 0x00, info.vendor_id);
        write_le16(&mut config, 0x02, info.device_id);
        write_le16(&mut config, 0x04, PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER);
        write_le16(&mut config, 0x06, 0x0000);
        config[0x08] = info.revision;
        config[0x09] = (info.class_code & 0xFF) as u8;
        config[0x0A] = ((info.class_code >> 8) & 0xFF) as u8;
        config[0x0B] = ((info.class_code >> 16) & 0xFF) as u8;
        config[0x0E] = 0x00; // Type 0 header
        write_le16(&mut config, 0x2C, info.subsys_vendor_id);
        write_le16(&mut config, 0x2E, info.subsys_id);
        config[0x3C] = info.irq_line;
        config[0x3D] = info.irq_pin;

        let mut dev = Self {
            backend,
            mach,
            pt_handle: info.pt_handle,
            attach_info: info,
            config,
            bars: [None; 6],
            sizing_lo: [false; 6],
            sizing_hi: [false; 6],
            msi_cap_offset: None,
            msi_mapped: false,
            msi_addr: 0,
            msi_data: 0,
            detached: false,
            quarantined: false,
        };

        if cfg.enable_msi && (info.msi_count > 0 || info.msix_count > 0) {
            dev.enable_msi_cap_at(PCI_MSI_CAP_OFFSET);
        }

        // Map all non-IO MMIO BARs
        let mut i = 0usize;
        while i < 6 {
            let bar = info.bars[i];
            if bar.size == 0 || (bar.flags & NVMM_PCI_BAR_IO) != 0 {
                i += 1;
                continue;
            }
            if bar.size < 16 || !bar.size.is_power_of_two() {
                let _ = dev.detach();
                return Err(anyhow!(
                    "BAR{i} has invalid non-power-of-two size {:#x}",
                    bar.size
                ));
            }
            let is_64bit = (bar.flags & NVMM_PCI_BAR_64BIT) != 0;
            if is_64bit && i >= 5 {
                let _ = dev.detach();
                return Err(anyhow!("64-bit BAR{i} cannot start at index 5"));
            }
            let prefetchable = (bar.flags & NVMM_PCI_BAR_PREFETCH) != 0;
            let memtype = if prefetchable {
                NVMM_MMIO_WC
            } else {
                NVMM_MMIO_UC
            };
            let gpa = match alloc.allocate(bar.size, is_64bit) {
                Ok(g) => g,
                Err(err) => {
                    let _ = dev.detach();
                    return Err(err).with_context(|| format!("BAR{i} allocation failed"));
                }
            };

            if let Err(err) = unsafe {
                dev.backend
                    .gpa_map_mmio(&dev.mach, dev.pt_handle, gpa, bar.hpa, bar.size, memtype)
            } {
                let _ = dev.detach();
                return Err(err).with_context(|| {
                    format!(
                        "gpa_map_mmio failed for BAR{i} (gpa={gpa:#x}, hpa={:#x}, size={:#x})",
                        bar.hpa, bar.size
                    )
                });
            }

            dev.bars[i] = Some(PciBarMapping {
                bar_idx: i as u8,
                guest_gpa: gpa,
                host_hpa: bar.hpa,
                size: bar.size,
                is_64bit,
                prefetchable,
                memtype,
                immutable: cfg.immutable_bars,
                mapped: true,
            });
            dev.sync_bar_config(i);
            i += if is_64bit { 2 } else { 1 };
        }

        Ok(dev)
    }

    #[must_use]
    pub const fn pt_handle(&self) -> u32 {
        self.pt_handle
    }

    #[must_use]
    pub const fn attach_info(&self) -> &NvmmIocPciAttach {
        &self.attach_info
    }

    #[must_use]
    pub const fn bars(&self) -> &[Option<PciBarMapping>; 6] {
        &self.bars
    }

    #[must_use]
    pub const fn is_quarantined(&self) -> bool {
        self.quarantined
    }

    #[must_use]
    pub fn command_register(&self) -> u16 {
        read_le16(&self.config, 0x04)
    }

    /// Expose a 64-bit MSI capability at a 4-byte aligned config offset (`>= 0x40`).
    pub fn enable_msi_cap_at(&mut self, offset: u8) {
        if offset < 0x40 || u32::from(offset) + 16 > 256 || (offset & 3) != 0 {
            return;
        }
        let off = usize::from(offset);
        self.msi_cap_offset = Some(offset);
        let status = read_le16(&self.config, 0x06);
        write_le16(&mut self.config, 0x06, status | PCI_STATUS_CAP_LIST);
        self.config[0x34] = offset;
        self.config[off] = PCI_CAP_ID_MSI;
        self.config[off + 1] = 0x00;
        write_le16(&mut self.config, off + 2, PCI_MSI_CTRL_64BIT);
        write_le32(&mut self.config, off + 4, 0);
        write_le32(&mut self.config, off + 8, 0);
        write_le16(&mut self.config, off + 12, 0);
    }

    /// Read the active guest MSI target `(address, data)` if MSI is enabled.
    #[must_use]
    pub fn msi_config(&self) -> Option<(u64, u32)> {
        let off = usize::from(self.msi_cap_offset?);
        let ctrl = read_le16(&self.config, off + 2);
        if (ctrl & PCI_MSI_CTRL_ENABLE) == 0 {
            return None;
        }
        let lo = u64::from(read_le32(&self.config, off + 4));
        let hi = u64::from(read_le32(&self.config, off + 8));
        let data = u32::from(read_le16(&self.config, off + 12));
        Some(((hi << 32) | lo, data))
    }

    /// Forward Intel IGD GGC (`0x50`) with stolen-memory GMS bits (`7:3`) cleared so guest
    /// `i915` does not touch host-owned stolen RAM while preserving GGMS (`9:8`), and zero
    /// BDSM (`0x5C`). Mirrors the masked GGC into `host_bridge` when provided.
    pub fn configure_intel_igd_ggc(&mut self, host_bridge: Option<&mut HostBridge>) -> Result<u16> {
        let raw_ggc = unsafe {
            self.backend
                .pci_config_read(&self.mach, self.pt_handle, 0x50, 2)?
        };
        let ggc = (raw_ggc as u16) & !0x00F8;
        write_le16(&mut self.config, 0x50, ggc);
        write_le32(&mut self.config, 0x5C, 0);
        if let Some(hb) = host_bridge {
            hb.set_config16(0x50, ggc);
        }
        Ok(ggc)
    }

    /// Set a 16-bit value in the shadow config space (e.g. Intel ASLS / OpRegion).
    pub fn set_config16(&mut self, offset: u8, val: u16) {
        if usize::from(offset) + 2 <= self.config.len() {
            write_le16(&mut self.config, usize::from(offset), val);
        }
    }

    /// Set a 32-bit value in the shadow config space (e.g. Intel ASLS `0xFC`).
    pub fn set_config32(&mut self, offset: u8, val: u32) {
        if usize::from(offset) + 4 <= self.config.len() {
            write_le32(&mut self.config, usize::from(offset), val);
        }
    }

    /// Trigger a PCIe Function Level Reset (FLR).
    pub fn reset(&self) -> Result<()> {
        unsafe { self.backend.pci_reset(&self.mach, self.pt_handle) }
    }

    /// Register or clear a live linear framebuffer for KDL emergency console takeover.
    #[allow(clippy::too_many_arguments)]
    pub fn set_kdl_fb(
        &self,
        enable: bool,
        bar_index: u32,
        bar_offset: u64,
        width: u32,
        height: u32,
        stride: u32,
        depth: u32,
    ) -> Result<()> {
        unsafe {
            self.backend.pci_set_kdl_fb(
                &self.mach,
                self.pt_handle,
                enable,
                bar_index,
                bar_offset,
                width,
                height,
                stride,
                depth,
            )
        }
    }

    /// Unmap MSI, unmap all MMIO BARs, and detach the PCIe function from NVMM.
    ///
    /// If `pci_detach` fails, marks this device as quarantined and returns
    /// `Err(DmaQuarantineError)` so the caller never frees DMA-reachable memory.
    pub fn detach(&mut self) -> std::result::Result<(), DmaQuarantineError> {
        if self.detached {
            return Ok(());
        }
        if self.msi_mapped {
            let _ = unsafe { self.backend.pci_msi_unmap(&self.mach, self.pt_handle) };
            self.msi_mapped = false;
            self.msi_addr = 0;
            self.msi_data = 0;
        }
        for bar_slot in &mut self.bars {
            if let Some(bar) = bar_slot
                && bar.mapped
            {
                let _ = unsafe {
                    self.backend
                        .gpa_unmap_mmio(&self.mach, bar.guest_gpa, bar.size)
                };
                bar.mapped = false;
            }
        }
        match unsafe { self.backend.pci_detach(&self.mach, self.pt_handle) } {
            Ok(()) => {
                self.detached = true;
                Ok(())
            }
            Err(err) => {
                self.quarantined = true;
                Err(DmaQuarantineError {
                    pt_handle: self.pt_handle,
                    reason: format!("nvmm_pci_detach failed: {err}"),
                })
            }
        }
    }

    fn sync_bar_config(&mut self, bar_idx: usize) {
        let off = 0x10 + bar_idx * 4;
        let Some(bar) = self.bars[bar_idx] else {
            write_le32(&mut self.config, off, 0);
            return;
        };
        let lo = ((bar.guest_gpa as u32) & 0xFFFF_FFF0)
            | bar_flags_bits(bar.is_64bit, bar.prefetchable);
        write_le32(&mut self.config, off, lo);
        if bar.is_64bit && bar_idx + 1 < 6 {
            write_le32(&mut self.config, off + 4, (bar.guest_gpa >> 32) as u32);
        }
    }

    fn relocate_bar(&mut self, bar_idx: usize, new_gpa: u64) {
        let Some(mut bar) = self.bars[bar_idx] else {
            return;
        };
        if bar.immutable || new_gpa == bar.guest_gpa || self.detached || self.quarantined {
            return;
        }
        if new_gpa == 0 || new_gpa.checked_add(bar.size).is_none() {
            log::warn!(
                "PciPassthroughDevice: ignoring invalid BAR{bar_idx} relocation GPA {new_gpa:#x}"
            );
            return;
        }
        if bar.mapped {
            if let Err(err) = unsafe {
                self.backend
                    .gpa_unmap_mmio(&self.mach, bar.guest_gpa, bar.size)
            } {
                log::warn!(
                    "PciPassthroughDevice: BAR{bar_idx} unmap failed during relocation: {err}"
                );
                return;
            }
            bar.mapped = false;
        }
        match unsafe {
            self.backend.gpa_map_mmio(
                &self.mach,
                self.pt_handle,
                new_gpa,
                bar.host_hpa,
                bar.size,
                bar.memtype,
            )
        } {
            Ok(()) => {
                bar.guest_gpa = new_gpa;
                bar.mapped = true;
                self.bars[bar_idx] = Some(bar);
            }
            Err(err) => {
                log::error!(
                    "PciPassthroughDevice: BAR{bar_idx} remap to {new_gpa:#x} failed ({err}); restoring {:#x}",
                    bar.guest_gpa
                );
                if unsafe {
                    self.backend.gpa_map_mmio(
                        &self.mach,
                        self.pt_handle,
                        bar.guest_gpa,
                        bar.host_hpa,
                        bar.size,
                        bar.memtype,
                    )
                }
                .is_ok()
                {
                    bar.mapped = true;
                }
                self.bars[bar_idx] = Some(bar);
            }
        }
    }

    fn sync_msi_to_hardware(&mut self) {
        if let Some((addr, data)) = self.msi_config() {
            // x86 LAPIC MSI doorbell range is strictly 0xFEE0_0000..=0xFEEF_FFFF, 4-byte aligned.
            if !(0xFEE0_0000..=0xFEEF_FFFF).contains(&addr) || (addr & 0x3) != 0 {
                log::warn!(
                    "PciPassthroughDevice: rejecting invalid guest MSI address {addr:#x} for pt_handle={}",
                    self.pt_handle
                );
                if self.msi_mapped {
                    let _ = unsafe { self.backend.pci_msi_unmap(&self.mach, self.pt_handle) };
                    self.msi_mapped = false;
                    self.msi_addr = 0;
                    self.msi_data = 0;
                }
                return;
            }
            if (!self.msi_mapped || self.msi_addr != addr || self.msi_data != data)
                && unsafe {
                    self.backend
                        .pci_msi_map(&self.mach, self.pt_handle, 0, false, addr, data)
                }
                .is_ok()
            {
                self.msi_mapped = true;
                self.msi_addr = addr;
                self.msi_data = data;
            }
        } else if self.msi_mapped {
            let _ = unsafe { self.backend.pci_msi_unmap(&self.mach, self.pt_handle) };
            self.msi_mapped = false;
            self.msi_addr = 0;
            self.msi_data = 0;
        }
    }
}

impl<B: HypervisorBackend> Drop for PciPassthroughDevice<B> {
    fn drop(&mut self) {
        if !self.detached
            && !self.quarantined
            && let Err(err) = self.detach()
        {
            log::error!("PciPassthroughDevice::drop: {err}");
        }
    }
}

impl<B: HypervisorBackend + 'static> PciDevice for PciPassthroughDevice<B> {
    fn read_config(&mut self, offset: u32, len: usize) -> u32 {
        let off = offset as usize;
        if len == 4 && (off & 3) == 0 && (0x10..0x28).contains(&off) {
            let idx = (off - 0x10) / 4;
            if let Some(bar) = self.bars[idx]
                && self.sizing_lo[idx]
            {
                let mask = !(bar.size - 1);
                return ((mask as u32) & 0xFFFF_FFF0)
                    | bar_flags_bits(bar.is_64bit, bar.prefetchable);
            }
            if idx > 0
                && let Some(prev) = self.bars[idx - 1]
                && prev.is_64bit
                && self.sizing_hi[idx - 1]
            {
                let mask = !(prev.size - 1);
                return (mask >> 32) as u32;
            }
        }
        let mut val = 0u32;
        for i in 0..len.min(4) {
            if off + i < 256 {
                val |= u32::from(self.config[off + i]) << (i * 8);
            }
        }
        val
    }

    fn write_config(&mut self, offset: u32, val: u32, len: usize, _io_mgr: &RwLock<IoManager>) {
        if len == 0 || len > 4 {
            return;
        }
        let off = offset as usize;

        // Handle BAR0..BAR5 writes (32-bit aligned)
        if (0x10..0x28).contains(&off) {
            if len != 4 || (off & 3) != 0 {
                return;
            }
            let idx = (off - 0x10) / 4;
            if let Some(bar) = self.bars[idx] {
                if val == 0xFFFF_FFFF {
                    self.sizing_lo[idx] = true;
                } else {
                    self.sizing_lo[idx] = false;
                    if !bar.immutable {
                        let mask = !(bar.size - 1);
                        let new_gpa = (bar.guest_gpa & 0xFFFF_FFFF_0000_0000)
                            | (u64::from(val) & mask & 0xFFFF_FFF0);
                        self.relocate_bar(idx, new_gpa);
                    }
                    self.sync_bar_config(idx);
                }
                return;
            }
            if idx > 0
                && let Some(prev) = self.bars[idx - 1]
                && prev.is_64bit
            {
                if val == 0xFFFF_FFFF {
                    self.sizing_hi[idx - 1] = true;
                } else {
                    self.sizing_hi[idx - 1] = false;
                    if !prev.immutable {
                        let mask = !(prev.size - 1);
                        let new_hi = (u64::from(val) << 32) & mask;
                        let new_gpa = new_hi | (prev.guest_gpa & 0xFFFF_FFFF);
                        self.relocate_bar(idx - 1, new_gpa);
                    }
                    self.sync_bar_config(idx - 1);
                }
            }
            return;
        }

        // Write writable bytes to shadow config
        for i in 0..len {
            let pos = off + i;
            if pos >= 256 || config_byte_is_ro(pos) {
                continue;
            }
            let byte = ((val >> (i * 8)) & 0xFF) as u8;
            if let Some(msi_off) = self.msi_cap_offset {
                let msi_start = usize::from(msi_off);
                // Capability ID (off+0), Next Pointer (off+1), and upper MSI Control byte (off+3)
                // are read-only; only the Enable bit (bit 0) of MSI Control (off+2) is writable.
                if pos == msi_start || pos == msi_start + 1 || pos == msi_start + 3 {
                    continue;
                }
                if pos == msi_start + 2 {
                    self.config[pos] =
                        (self.config[pos] & !(PCI_MSI_CTRL_ENABLE as u8))
                            | (byte & (PCI_MSI_CTRL_ENABLE as u8));
                    continue;
                }
            }
            self.config[pos] = byte;
        }

        // Forward canonical 16-bit Command register whenever 0x04..0x05 is touched
        if !self.detached && !self.quarantined && off < 0x06 && off + len > 0x04 {
            let cmd = u32::from(self.command_register());
            let _ = unsafe {
                self.backend
                    .pci_config_write(&self.mach, self.pt_handle, 0x04, 2, cmd)
            };
        }

        // Synchronize guest MSI programming with hardware MSI forwarding
        if !self.detached
            && !self.quarantined
            && let Some(msi_off) = self.msi_cap_offset
        {
            let msi_start = usize::from(msi_off);
            if off < msi_start + 16 && off + len > msi_start {
                self.sync_msi_to_hardware();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::backend::{MockBackend, NvmmMachineHandle};
    use crate::system::nvmm::sys::NvmmPciBar;
    use std::sync::atomic::Ordering;

    fn sample_attach_info() -> NvmmIocPciAttach {
        let mut info = NvmmIocPciAttach {
            pt_handle: 42,
            vendor_id: 0x10DE,
            device_id: 0x2582,
            subsys_vendor_id: 0x10DE,
            subsys_id: 0x1500,
            class_code: 0x03_0000,
            revision: 0xA1,
            irq_line: 10,
            irq_pin: 1,
            msi_count: 1,
            ..Default::default()
        };
        // BAR0: 16 MiB non-prefetchable register BAR
        info.bars[0] = NvmmPciBar {
            hpa: 0xFB00_0000,
            size: 0x0100_0000,
            flags: 0,
            reserved: 0,
        };
        // BAR1: 256 MiB 64-bit prefetchable VRAM BAR
        info.bars[1] = NvmmPciBar {
            hpa: 0xC000_0000,
            size: 0x1000_0000,
            flags: NVMM_PCI_BAR_64BIT | NVMM_PCI_BAR_PREFETCH,
            reserved: 0,
        };
        info
    }

    fn test_alloc() -> PciMmioAllocator {
        PciMmioAllocator::new(0xE800_0000, 0xFE00_0000, 0x2_0000_0000, 0x8_0000_0000)
    }

    #[test]
    fn test_passthrough_bar_mapping_and_sizing() {
        let backend = Arc::new(MockBackend::new());
        let mach = Arc::new(MachineHandleGuard::new(
            unsafe { NvmmMachineHandle::zeroed() },
            backend.clone(),
        ));
        let mut alloc = test_alloc();
        let mut dev = unsafe {
            PciPassthroughDevice::from_attached(
                backend.clone(),
                mach,
                sample_attach_info(),
                PciPassthroughConfig::new(0, 1, 0, 0),
                &mut alloc,
            )
            .expect("attach failed")
        };

        let maps = backend.gpa_mmio_maps.lock().unwrap();
        assert_eq!(maps.len(), 2);
        // 32-bit BAR0 placed below 4 GiB (0xE800_0000), 64-bit BAR1 placed above 4 GiB (0x2_0000_0000)
        assert_eq!(maps[0], (42, 0xE800_0000, 0xFB00_0000, 0x0100_0000, NVMM_MMIO_UC));
        assert_eq!(maps[1], (42, 0x2_0000_0000, 0xC000_0000, 0x1000_0000, NVMM_MMIO_WC));
        drop(maps);

        // BAR0 sizing probe
        let io_mgr = RwLock::new(IoManager::new());
        dev.write_config(0x10, 0xFFFF_FFFF, 4, &io_mgr);
        assert_eq!(dev.read_config(0x10, 4), 0xFF00_0000);
        dev.write_config(0x10, 0x2000_0000, 4, &io_mgr);
        // Immutable BAR keeps original 32-bit GPA
        assert_eq!(dev.read_config(0x10, 4), 0xE800_0000);
    }

    #[test]
    fn test_passthrough_command_and_msi_forwarding() {
        let backend = Arc::new(MockBackend::new());
        let mach = Arc::new(MachineHandleGuard::new(
            unsafe { NvmmMachineHandle::zeroed() },
            backend.clone(),
        ));
        let mut alloc = test_alloc();
        let mut dev = unsafe {
            PciPassthroughDevice::from_attached(
                backend.clone(),
                mach,
                sample_attach_info(),
                PciPassthroughConfig::new(0, 1, 0, 0),
                &mut alloc,
            )
            .expect("attach failed")
        };
        let io_mgr = RwLock::new(IoManager::new());

        // Write Command register (0x04)
        dev.write_config(0x04, 0x0000_0007, 4, &io_mgr);
        let writes = backend.pci_config_writes.lock().unwrap();
        assert_eq!(writes.len(), 1);
        assert_eq!(writes[0], (42, 0x04, 2, 0x0007));
        drop(writes);

        // Program 64-bit MSI address + data + enable bit
        dev.write_config(0x44, 0xFEE0_0000, 4, &io_mgr);
        dev.write_config(0x48, 0x0000_0000, 4, &io_mgr);
        dev.write_config(0x4C, 0x0000_0045, 4, &io_mgr);
        dev.write_config(0x40, u32::from(PCI_MSI_CTRL_64BIT | PCI_MSI_CTRL_ENABLE) << 16, 4, &io_mgr);

        let msi_maps = backend.pci_msi_maps.lock().unwrap();
        assert_eq!(msi_maps.len(), 1);
        assert_eq!(msi_maps[0], (42, 0, false, 0xFEE0_0000, 0x45));
        drop(msi_maps);

        // Disable MSI -> triggers pci_msi_unmap
        dev.write_config(0x40, u32::from(PCI_MSI_CTRL_64BIT) << 16, 4, &io_mgr);
        assert_eq!(backend.pci_msi_unmaps.lock().unwrap().as_slice(), &[42]);
    }

    #[test]
    fn test_passthrough_intel_igd_ggc_masks_gms_bits() {
        let backend = Arc::new(MockBackend::new());
        {
            let mut cfg = backend.mock_pci_config.lock().unwrap();
            // Raw GGC = 0x02F8 (GGMS=0x2 at bits 9:8, GMS=0x1F at bits 7:3)
            cfg.insert((42, 0x50), 0xF8);
            cfg.insert((42, 0x51), 0x02);
        }
        let mach = Arc::new(MachineHandleGuard::new(
            unsafe { NvmmMachineHandle::zeroed() },
            backend.clone(),
        ));
        let mut alloc = test_alloc();
        let mut dev = unsafe {
            PciPassthroughDevice::from_attached(
                backend,
                mach,
                sample_attach_info(),
                PciPassthroughConfig::new(0, 0, 2, 0),
                &mut alloc,
            )
            .expect("attach failed")
        };
        let mut hb = HostBridge::new();
        let masked = dev.configure_intel_igd_ggc(Some(&mut hb)).unwrap();
        assert_eq!(masked, 0x0200);
        assert_eq!(dev.read_config(0x50, 2), 0x0200);
        assert_eq!(hb.read_config(0x50, 2), 0x0200);
        assert_eq!(dev.read_config(0x5C, 4), 0);
    }

    #[test]
    fn test_passthrough_detach_failure_triggers_dma_quarantine() {
        let backend = Arc::new(MockBackend::new());
        backend.fail_pci_detach.store(true, Ordering::Relaxed);
        let mach = Arc::new(MachineHandleGuard::new(
            unsafe { NvmmMachineHandle::zeroed() },
            backend.clone(),
        ));
        let mut alloc = test_alloc();
        let mut dev = unsafe {
            PciPassthroughDevice::from_attached(
                backend,
                mach,
                sample_attach_info(),
                PciPassthroughConfig::new(0, 1, 0, 0),
                &mut alloc,
            )
            .expect("attach failed")
        };
        let err = dev.detach().expect_err("expected DmaQuarantineError");
        assert_eq!(err.pt_handle, 42);
        assert!(dev.is_quarantined());
    }

    #[test]
    fn test_passthrough_rejects_invalid_msi_address_and_preserves_msi_ro_fields() {
        let backend = Arc::new(MockBackend::new());
        let mach = Arc::new(MachineHandleGuard::new(
            unsafe { NvmmMachineHandle::zeroed() },
            backend.clone(),
        ));
        let mut alloc = test_alloc();
        let mut dev = unsafe {
            PciPassthroughDevice::from_attached(
                backend.clone(),
                mach,
                sample_attach_info(),
                PciPassthroughConfig::new(0, 1, 0, 0),
                &mut alloc,
            )
            .expect("attach failed")
        };
        let io_mgr = RwLock::new(IoManager::new());

        // Attempt to overwrite MSI Cap ID (0x40), Next Ptr (0x41), and clear 64-bit bit (0x42).
        dev.write_config(0x40, 0xFF01_9999, 4, &io_mgr);
        assert_eq!(dev.read_config(0x40, 1), u32::from(PCI_CAP_ID_MSI));
        assert_eq!(dev.read_config(0x41, 1), 0);
        // 64-bit bit (0x80) preserved, Enable bit (0x01) set, upper byte remains 0.
        assert_eq!(
            dev.read_config(0x42, 2),
            u32::from(PCI_MSI_CTRL_64BIT | PCI_MSI_CTRL_ENABLE)
        );

        // Program an out-of-range MSI address (not in 0xFEE0_0000..=0xFEEF_FFFF): must NOT map.
        dev.write_config(0x44, 0x1000_0000, 4, &io_mgr);
        dev.write_config(0x48, 0x0000_0000, 4, &io_mgr);
        dev.write_config(0x4C, 0x0000_0045, 4, &io_mgr);
        dev.write_config(0x42, u32::from(PCI_MSI_CTRL_ENABLE), 2, &io_mgr);
        assert!(backend.pci_msi_maps.lock().unwrap().is_empty());
    }

    #[test]
    fn test_passthrough_mutable_bar_relocation_unmaps_and_remaps_mmio() {
        let backend = Arc::new(MockBackend::new());
        let mach = Arc::new(MachineHandleGuard::new(
            unsafe { NvmmMachineHandle::zeroed() },
            backend.clone(),
        ));
        let mut alloc = test_alloc();
        let mut cfg = PciPassthroughConfig::new(0, 1, 0, 0);
        cfg.immutable_bars = false;
        let mut dev = unsafe {
            PciPassthroughDevice::from_attached(
                backend.clone(),
                mach,
                sample_attach_info(),
                cfg,
                &mut alloc,
            )
            .expect("attach failed")
        };
        let io_mgr = RwLock::new(IoManager::new());

        // Relocate 32-bit BAR0 from 0xE800_0000 to 0xEC00_0000.
        dev.write_config(0x10, 0xEC00_0000, 4, &io_mgr);
        assert_eq!(dev.read_config(0x10, 4), 0xEC00_0000);
        let unmaps = backend.gpa_mmio_unmaps.lock().unwrap();
        assert_eq!(unmaps.as_slice(), &[(0xE800_0000, 0x0100_0000)]);
        let maps = backend.gpa_mmio_maps.lock().unwrap();
        assert_eq!(
            maps.last().copied(),
            Some((42, 0xEC00_0000, 0xFB00_0000, 0x0100_0000, NVMM_MMIO_UC))
        );
    }
}
