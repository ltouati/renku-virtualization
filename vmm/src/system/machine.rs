#![allow(clippy::cast_possible_truncation)]
use crate::devices::ivshmem::IvshmemHostBacking;
use crate::devices::virtio::venus::{HostBlobMapper, NvmmBlobMapper};
use crate::system::backend::HypervisorBackend;
use crate::system::vmachine::vcpu::Vcpu;
use anyhow::{Result, anyhow};
use log::debug;
use std::io;
use std::ops::Deref;
use std::sync::{Arc, Mutex, RwLock};
use vm_device::device_manager::IoManager;
use vm_memory::{
    Address, GuestMemoryBackend, GuestMemoryMmap, GuestMemoryRegion, MemoryRegionAddress,
};

/// Reference-counted hypervisor machine handle that calls `HypervisorBackend::machine_destroy`
/// only when the final clone (across `Machine`, `PciPassthroughDevice`, `NvmmBlobMapper`, etc.)
/// drops, and retains mapped guest/IVSHMEM backings so `nvmm_machine_destroy` always runs
/// before their underlying host mappings are unmapped.
pub struct MachineHandleGuard<B: HypervisorBackend> {
    raw: B::MachineHandle,
    backend: Arc<B>,
    mapped_guest_mem: Mutex<Vec<GuestMemoryMmap>>,
    ivshmem_backings: Mutex<Vec<IvshmemHostBacking>>,
}

impl<B: HypervisorBackend> MachineHandleGuard<B> {
    #[must_use]
    pub fn new(raw: B::MachineHandle, backend: Arc<B>) -> Self {
        Self {
            raw,
            backend,
            mapped_guest_mem: Mutex::new(Vec::new()),
            ivshmem_backings: Mutex::new(Vec::new()),
        }
    }
}

impl<B: HypervisorBackend> Deref for MachineHandleGuard<B> {
    type Target = B::MachineHandle;

    fn deref(&self) -> &Self::Target {
        &self.raw
    }
}

impl<B: HypervisorBackend> Drop for MachineHandleGuard<B> {
    fn drop(&mut self) {
        // Runs BEFORE `mapped_guest_mem` and `ivshmem_backings` fields are dropped.
        unsafe { self.backend.machine_destroy(&self.raw) };
    }
}

/// A Virtual Machine instance.
pub struct Machine<B: HypervisorBackend> {
    pub(crate) raw: Arc<MachineHandleGuard<B>>,
    pub device_mgr: Arc<RwLock<IoManager>>,
    pub(crate) backend: Arc<B>,
}

impl<B: HypervisorBackend> Drop for Machine<B> {
    fn drop(&mut self) {
        // Break the IoManager <-> PciHost Arc cycle and drop/join all VirtIO worker
        // threads BEFORE `self.raw` (`MachineHandleGuard`) can drop and destroy the
        // NVMM machine or unmap guest memory.
        if let Ok(mut mgr) = self.device_mgr.write() {
            *mgr = IoManager::new();
        }
    }
}

unsafe impl<B: HypervisorBackend> Send for Machine<B> {}
unsafe impl<B: HypervisorBackend> Sync for Machine<B> {}

impl<B: HypervisorBackend> Machine<B> {
    #[must_use]
    pub fn new(raw: B::MachineHandle, backend: Arc<B>) -> Self {
        let guard = Arc::new(MachineHandleGuard::new(raw, Arc::clone(&backend)));
        Self {
            raw: guard,
            device_mgr: Arc::new(RwLock::new(IoManager::new())),
            backend,
        }
    }

    pub(crate) fn raw_ptr(&self) -> *const B::MachineHandle {
        &**self.raw as *const B::MachineHandle
    }

    /// Return a cloned refcounted handle to the underlying hypervisor machine for external
    /// PCI passthrough / shared-memory devices. The NVMM machine stays alive until all
    /// cloned handles drop.
    #[must_use]
    pub fn raw_handle(&self) -> Arc<MachineHandleGuard<B>> {
        self.raw.clone()
    }

    /// Return a cloned reference to the hypervisor backend.
    #[must_use]
    pub fn backend(&self) -> Arc<B> {
        self.backend.clone()
    }

    /// Map all regions in `guest_memory` into the machine's IOMMU DMA translation table
    /// (required when physical PCIe devices are passed through to the guest).
    pub fn map_guest_memory_iommu(&self, guest_memory: &GuestMemoryMmap) -> Result<()> {
        const NVMM_PROT_RW: u32 = 0x01 | 0x02;
        for region in guest_memory.iter() {
            let base = region.start_addr().raw_value();
            let size = region.len() as usize;
            let host_ptr = region
                .get_host_address(MemoryRegionAddress(0))
                .map_err(|e| anyhow!("{e:?}"))?;
            unsafe {
                self.backend
                    .iommu_map(&self.raw, host_ptr as usize, base, size, NVMM_PROT_RW)?;
            }
        }
        Ok(())
    }

    /// Unmap all regions in `guest_memory` from the machine's IOMMU DMA translation table.
    /// Returns an error if any unmap is refused (caller must quarantine host memory).
    pub fn unmap_guest_memory_iommu(&self, guest_memory: &GuestMemoryMmap) -> Result<()> {
        for region in guest_memory.iter() {
            let base = region.start_addr().raw_value();
            let size = region.len() as usize;
            unsafe {
                self.backend.iommu_unmap(&self.raw, base, size)?;
            }
        }
        Ok(())
    }

    pub fn create_vcpu(&self, id: u32) -> Result<Vcpu<'_, B>> {
        let mut vcpu_handle = self.backend.create_vcpu_handle();

        debug!("Calling nvmm_vcpu_create(id={id})...");
        if unsafe { self.backend.vcpu_create(&self.raw, id, &mut vcpu_handle) } != 0 {
            return Err(io::Error::last_os_error().into());
        }
        Ok(Vcpu {
            _id: id,
            machine: self,
            raw: vcpu_handle,
            tid: std::sync::Arc::new(std::sync::Mutex::new(0)),
            local_tid: 0,
            halted: std::sync::Arc::new(std::sync::Mutex::new(false)),
            condvar: std::sync::Arc::new(std::sync::Condvar::new()),
            interrupt_request_count: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            dump_requested: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        })
    }

    /// Maps memory regions defined in `GuestMemoryMmap` into the VM.
    pub fn map_guest_memory(&mut self, guest_memory: &GuestMemoryMmap) -> Result<()> {
        // Retain backing inside `MachineHandleGuard` before mapping so even a partial failure
        // keeps mapped HVAs alive until the last handle drops and calls `nvmm_machine_destroy`.
        if let Ok(mut mems) = self.raw.mapped_guest_mem.lock() {
            mems.push(guest_memory.clone());
        }
        for region in guest_memory.iter() {
            let base = region.start_addr().raw_value();
            let size = region.len() as usize;

            // Get pointer to host memory
            let host_ptr = region
                .get_host_address(MemoryRegionAddress(0))
                .map_err(|e| anyhow!("{e:?}"))?;

            // Register HVA
            debug!("Calling nvmm_hva_map...");
            if unsafe { self.backend.hva_map(&self.raw, host_ptr as usize, size) } != 0 {
                return Err(io::Error::last_os_error().into());
            }
            // Map to GPA
            debug!("Calling nvmm_gpa_map...");
            if unsafe {
                self.backend
                    .gpa_map(&self.raw, host_ptr as usize, base, size, 7)
            } != 0
            {
                return Err(io::Error::last_os_error().into());
            }
        }
        Ok(())
    }

    /// Maps an arbitrary host virtual address range into guest GPA space (`nvmm_hva_map` +
    /// `nvmm_gpa_map`), e.g. for IVSHMEM PCI BARs.
    ///
    /// # Safety
    /// Caller must ensure `[hva, hva + size)` is a valid, page-aligned host mapping that
    /// remains mapped for the entire lifetime of `self`.
    pub unsafe fn map_raw_memory(
        &mut self,
        hva: usize,
        gpa: u64,
        size: usize,
        prot: i32,
    ) -> Result<()> {
        if unsafe { self.backend.hva_map(&self.raw, hva, size) } != 0 {
            return Err(io::Error::last_os_error().into());
        }
        if unsafe { self.backend.gpa_map(&self.raw, hva, gpa, size, prot) } != 0 {
            return Err(io::Error::last_os_error().into());
        }
        Ok(())
    }

    /// Allocate and map an IVSHMEM host backing region at `gpa`, keeping ownership for the
    /// lifetime of `Machine` even if post-map RenkuOS area protection setup fails (preventing
    /// `munmap` of an active NVMM mapping).
    pub fn map_ivshmem(&mut self, gpa: u64, size: usize) -> Result<Option<i32>> {
        let mut backing = IvshmemHostBacking::new(size)?;
        let res = backing.map_into_machine(self, gpa);
        // Retain backing inside `MachineHandleGuard` once mapped so `nvmm_machine_destroy`
        // always precedes `munmap`.
        if let Ok(mut backings) = self.raw.ivshmem_backings.lock() {
            backings.push(backing);
        }
        res
    }

    /// Create a narrow `HostBlobMapper` handle for mapping/unmapping VirtIO-GPU
    /// host-visible blobs into guest EPT/NPT.
    #[must_use]
    pub fn blob_mapper(&self) -> Arc<dyn HostBlobMapper>
    where
        B: 'static,
    {
        Arc::new(NvmmBlobMapper::new(
            Arc::clone(&self.backend),
            Arc::clone(&self.raw),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::backend::{MockBackend, NvmmMachineHandle};

    #[test]
    fn test_machine_handle_guard_defers_destroy_until_last_clone_drops() {
        let backend = Arc::new(MockBackend::new());
        let machine = Machine::new(unsafe { NvmmMachineHandle::zeroed() }, Arc::clone(&backend));
        let cloned = machine.raw_handle();

        // Dropping `Machine` while an external device still holds `raw_handle()` must NOT
        // call `machine_destroy` yet.
        drop(machine);
        assert_eq!(backend.machine_destroys.load(std::sync::atomic::Ordering::SeqCst), 0);

        // Once the final handle drops, `machine_destroy` runs exactly once.
        drop(cloned);
        assert_eq!(backend.machine_destroys.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}
