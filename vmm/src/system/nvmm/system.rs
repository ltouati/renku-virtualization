use crate::system::backend::{NvmmBackend, NvmmMachineHandle};
use crate::system::nvmm::sys::{nvmm_init, nvmm_machine_create};
use crate::system::{Machine, VmmSystem};
use anyhow::Result;
use log::debug;
use std::io;
use std::sync::Arc;

/// Represents the Global NVMM System.
pub struct NVMMSystem;

impl NVMMSystem {
    pub fn new() -> Result<Self> {
        if cfg!(not(any(target_os = "netbsd", target_os = "haiku"))) {
            return Err(anyhow::anyhow!(
                "NVMM is only supported on RenkuOS (and NetBSD). KVM support is not yet implemented."
            ));
        }
        unsafe {
            debug!("Calling nvmm_init...");
            let ret = nvmm_init();
            debug!("nvmm_init returned: {ret}");
            if ret != 0 {
                return Err(io::Error::last_os_error().into());
            }
        }
        Ok(NVMMSystem)
    }
}
impl VmmSystem for NVMMSystem {
    type Backend = NvmmBackend;

    fn create_machine(&self) -> Result<Machine<NvmmBackend>> {
        // Allocate pinned UnsafeCell<NvmmMachine> on the heap so its address never moves
        // and concurrent FFI calls can pass `handle.as_ptr()` without `&mut` aliasing.
        let handle = unsafe { NvmmMachineHandle::zeroed() };

        unsafe {
            debug!("Calling nvmm_machine_create...");
            let ret = nvmm_machine_create(handle.as_ptr());
            debug!("nvmm_machine_create returned: {ret}");
            if ret != 0 {
                return Err(io::Error::last_os_error().into());
            }
        }

        Ok(Machine::new(handle, Arc::new(NvmmBackend)))
    }
}
