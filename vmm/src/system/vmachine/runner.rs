use crate::system::backend::HypervisorBackend;
use crate::system::nvmm::sys::NVMM_X64_STATE_ALL;
use crate::system::vmachine::regs;
use crate::system::vmachine::vcpu::Vcpu;
use crate::types::{VmAction, VmExit};
use anyhow::{Result, anyhow};
use iced_x86::{Decoder, DecoderOptions};
use log::{error, info};
use std::sync::{Arc, RwLock};
use vm_device::device_manager::{MmioManager, PioManager};

pub type IoHandler<'b> = dyn FnMut(u16, bool, &[u8], u8, u64) -> Result<VmAction> + 'b;
pub type MemoryHandler<'a, 'b, B> =
    dyn FnMut(&mut Vcpu<'a, B>, u64, bool, u8, [u8; 15], u64) -> Result<VmAction> + 'b;
pub type ShutdownHandler<'b> = dyn FnMut() -> Result<VmAction> + 'b;
pub type MsrHandler<'a, 'b, B> =
    dyn FnMut(&mut Vcpu<'a, B>, u32, bool, u64, u64) -> Result<VmAction> + 'b;
pub type UnknownHandler<'b> = dyn FnMut(u64) -> Result<VmAction> + 'b;
pub type MonitorHandler<'b> = dyn FnMut(u64) -> Result<VmAction> + 'b;
pub type MwaitHandler<'b> = dyn FnMut(u64) -> Result<VmAction> + 'b;
pub type InterruptWindowHandler<'b> = dyn FnMut() -> Result<VmAction> + 'b;
pub type PreRunHandler<'a, 'b, B> = dyn FnMut(&mut Vcpu<'a, B>) -> Result<()> + 'b;
pub type StatsHandler<'b> = dyn FnMut(VmStatsEvent) + 'b;

#[derive(Debug, Clone, Copy)]
pub enum VmStatsEvent {
    Exit(&'static str),
    Halted(bool),
}

pub struct VcpuRunner<'a, 'b, B: HypervisorBackend> {
    pub vcpu: &'b mut Vcpu<'a, B>,
    io_handler: Box<IoHandler<'b>>,
    memory_handler: Box<MemoryHandler<'a, 'b, B>>,
    shutdown_handler: Box<ShutdownHandler<'b>>,
    msr_handler: Box<MsrHandler<'a, 'b, B>>,
    unknown_handler: Box<UnknownHandler<'b>>,
    monitor_handler: Box<MonitorHandler<'b>>,
    mwait_handler: Box<MwaitHandler<'b>>,
    interrupt_window_handler: Box<InterruptWindowHandler<'b>>,
    pre_run_handler: Box<PreRunHandler<'a, 'b, B>>,
    stats_handler: Option<Box<StatsHandler<'b>>>,
    stop_flag: Option<Arc<std::sync::atomic::AtomicBool>>,
    pause_controller: Option<Arc<crate::system::lifecycle::VcpuPauseController>>,
    vmware_tsc_hz: u64,
    consecutive_hlt_timeouts: u32,
    last_unknown_rip: u64,
    unknown_exit_count: u64,
}

/// Adaptive fallback timeout (in microseconds) for `HLT`ed vCPUs waiting on
/// in-kernel vLAPIC timers. External VirtIO IRQs and SMP IPIs wake the condvar
/// immediately (0 us); this fallback only governs timer re-entry cadence:
/// 25 us -> 50 us -> 100 us -> 250 us -> 500 us -> 1 ms -> 2 ms -> 4 ms ->
/// 8 ms -> 16 ms -> 32 ms when deeply idle.
///
/// Starting at 25 us prevents sub-millisecond `clock_nanosleep` / Mesa Venus
/// `vn_relax()` sleeps from overshooting by ~1 ms, while deeply idle vCPUs
/// ramp to 32 ms (~31 Hz instead of 250 Hz) to allow deep host Package C-states.
fn hlt_timeout_us(consecutive_timeouts: u32) -> u64 {
    match consecutive_timeouts {
        0 => 25,
        1 => 50,
        2 => 100,
        3 => 250,
        4 => 500,
        5 => 1_000,
        6..=7 => 2_000,
        8..=11 => 4_000,
        12..=15 => 8_000,
        16..=19 => 16_000,
        _ => 32_000,
    }
}

/// Minimum `vcpu.run()` wall duration between consecutive `HLT` exits that
/// indicates the guest actually executed work (e.g., an in-kernel vLAPIC timer
/// IRQ woke a thread that ran and re-armed a short sleep without triggering a
/// non-`HLT` VMEXIT). A truly idle vCPU re-entering `HLT` with no pending IRQ
/// exits in ~2-5 us.
const HLT_ACTIVE_WORK_THRESHOLD: std::time::Duration = std::time::Duration::from_micros(20);

/// Decide whether `consecutive_hlt_timeouts` should reset to 0 after a VMEXIT.
/// Resets on any non-`Halted` exit or when `vcpu.run()` spent at least
/// [`HLT_ACTIVE_WORK_THRESHOLD`] executing guest code between `HLT`s.
fn should_reset_hlt_backoff(exit: &VmExit, run_elapsed: Option<std::time::Duration>) -> bool {
    !matches!(exit, VmExit::Halted { .. })
        || run_elapsed.is_some_and(|elapsed| elapsed >= HLT_ACTIVE_WORK_THRESHOLD)
}

/// VMware hypervisor backdoor I/O port (`IN EAX, DX`) used by Linux's `vmware`
/// platform to read TSC and LAPIC bus frequencies (`VMWARE_CMD_GETHZ = 45`).
const VMWARE_BACKDOOR_PORT: u16 = 0x5658;
const VMWARE_BACKDOOR_MAGIC: u32 = 0x564D_5868; // "VMXh"
const VMWARE_CMD_GETHZ: u32 = 45;
const VMWARE_LAPIC_BUS_HZ: u64 = 1_000_000_000; // 1 GHz vLAPIC bus clock

/// Decode a VMware backdoor `GETHZ` (`port 0x5658`, `cmd 45`) query and return
/// `(out_rax, out_rbx, out_rcx)` = `(tsc_hz_lo, tsc_hz_hi, lapic_bus_hz)`.
fn encode_vmware_gethz_response(tsc_hz: u64, in_eax: u32, in_ecx: u32) -> Option<(u64, u64, u64)> {
    if tsc_hz == 0 || in_eax != VMWARE_BACKDOOR_MAGIC || (in_ecx & 0xFFFF) != VMWARE_CMD_GETHZ {
        return None;
    }
    Some((tsc_hz & 0xFFFF_FFFF, tsc_hz >> 32, VMWARE_LAPIC_BUS_HZ))
}

impl<'a, 'b, B: HypervisorBackend> VcpuRunner<'a, 'b, B> {
    #[allow(clippy::new_ret_no_self)]
    pub fn new(vcpu: &'b mut Vcpu<'a, B>) -> Self {
        let device_mgr_io = vcpu.machine.device_mgr.clone();
        let device_mgr_mem = vcpu.machine.device_mgr.clone();
        Self {
            vcpu,
            io_handler: Self::create_io_handler(device_mgr_io),
            shutdown_handler: Self::create_shutdown_handler(),
            msr_handler: Self::create_msr_handler(),
            memory_handler: Self::create_memory_handler(device_mgr_mem),
            unknown_handler: Self::create_unknown_handler(),
            monitor_handler: Box::new(|_| Ok(VmAction::Continue)),
            mwait_handler: Box::new(|_| Ok(VmAction::Continue)),
            interrupt_window_handler: Box::new(|| Ok(VmAction::Continue)),
            pre_run_handler: Box::new(|_| Ok(())),
            stats_handler: None,
            stop_flag: None,
            pause_controller: None,
            vmware_tsc_hz: 0,
            consecutive_hlt_timeouts: 0,
            last_unknown_rip: 0,
            unknown_exit_count: 0,
        }
    }

    /// Enable the minimal VMware `GETHZ` (`port 0x5658`, `cmd 45`) responder so
    /// Linux calibrates `clocksource=tsc` cleanly alongside CPUID `0x4000_0010`.
    #[must_use]
    pub fn with_vmware_tsc_hz(mut self, tsc_hz: u64) -> Self {
        self.vmware_tsc_hz = tsc_hz;
        self
    }

    fn create_io_handler(
        device_mgr: Arc<RwLock<vm_device::device_manager::IoManager>>,
    ) -> Box<IoHandler<'b>> {
        Box::new(move |port, is_in, data, op_size, npc| {
            let device_mgr = device_mgr.clone();

            if is_in {
                // Read (default to 0xFF for unmapped ports)
                let len = usize::from(op_size).min(8);
                let mut read_data = [0xffu8; 8];

                // Attempt read, ignore errors
                let _ = device_mgr
                    .read()
                    .map_err(|_| anyhow!("Failed to lock device manager"))?
                    .pio_read(vm_device::bus::PioAddress(port), &mut read_data[..len]);

                let mut val = 0u64;
                for (i, byte) in read_data[..len].iter().enumerate() {
                    val |= u64::from(*byte) << (i * 8);
                }

                let mask = regs::pio_in_rax_mask(op_size);

                Ok(VmAction::WriteRegMasked {
                    reg: regs::GPR_RAX,
                    val,
                    mask,
                    next_rip: npc,
                })
            } else {
                // Write (ignore errors e.g. unmapped ports)
                let _ = device_mgr
                    .read()
                    .map_err(|_| anyhow!("Failed to lock device manager"))?
                    .pio_write(vm_device::bus::PioAddress(port), data);

                Ok(VmAction::SetRip(npc))
            }
        })
    }

    fn create_shutdown_handler() -> Box<ShutdownHandler<'b>> {
        Box::new(|| {
            info!("VM Shutdown");
            Ok(VmAction::Shutdown)
        })
    }

    fn create_msr_handler() -> Box<MsrHandler<'a, 'b, B>> {
        Box::new(|_vcpu, msr, is_write, _, npc| {
            static DEFAULT_MSR_WARNS: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(0);
            if DEFAULT_MSR_WARNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32 {
                info!("Unhandled MSR Exit: msr={msr:#x}, is_write={is_write}");
            }
            if is_write {
                Ok(VmAction::SetRip(npc))
            } else {
                Ok(VmAction::WriteRdmsr {
                    val: 0,
                    next_rip: npc,
                })
            }
        })
    }

    fn create_memory_handler(
        device_mgr: Arc<RwLock<vm_device::device_manager::IoManager>>,
    ) -> Box<MemoryHandler<'a, 'b, B>> {
        Box::new(move |_vcpu, gpa, is_write, inst_len, inst_bytes, value| {
            let device_mgr = device_mgr.clone();

            let inst_len_clamped = std::cmp::min(inst_len as usize, inst_bytes.len());
            let inst_slice = &inst_bytes[..inst_len_clamped];
            let mut decoder = Decoder::with_ip(64, inst_slice, 0, DecoderOptions::NONE);
            let instruction = decoder.iter().next();
            let size = instruction.map_or(4, |i| i.memory_size().size());
            // CRITICAL FIX: Use actual decoded length, not the 'fetched length' (buffer size) from NVMM.
            // NVMM often returns 15 (max size). If we advance 15 for a 3-byte valid instruction, we skip code.
            let advance = instruction.map_or(u64::from(inst_len), |i| i.len() as u64);
            if !matches!(size, 1 | 2 | 4 | 8) {
                static UNSUPPORTED_WIDTH_WARNS: std::sync::atomic::AtomicU32 =
                    std::sync::atomic::AtomicU32::new(0);
                if UNSUPPORTED_WIDTH_WARNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                    log::warn!(
                        "MMIO: ignoring unsupported access width {size} at GPA {gpa:#x}; advancing RIP by {advance}"
                    );
                }
                return Ok(VmAction::AdvanceRip(advance.max(1)));
            }
            let (reg, mask, shift) = instruction
                .and_then(|i| {
                    if is_write {
                        None
                    } else {
                        Some(regs::reg_write_mask_and_shift(i.op0_register()))
                    }
                })
                .unwrap_or((regs::GPR_RAX, u64::MAX, 0));

            log::debug!(
                "MMIO: gpa={gpa:#x}, is_write={is_write}, size={size}, reg={reg}, advance={advance} (NVMM said {inst_len})"
            );

            if is_write {
                // Write
                let val_bytes = value.to_le_bytes();
                device_mgr
                    .read()
                    .map_err(|_| anyhow!("Failed to lock device manager"))?
                    .mmio_write(vm_device::bus::MmioAddress(gpa), &val_bytes[..size])
                    .map_err(|e| {
                        anyhow!("MMIO Write Error: gpa={gpa:#x}, val={value:#x}, error={e:?}")
                    })?;
                Ok(VmAction::AdvanceRip(advance))
            } else {
                // Read
                let mut data = [0u8; 8];
                device_mgr
                    .read()
                    .map_err(|_| anyhow!("Failed to lock device manager"))?
                    .mmio_read(vm_device::bus::MmioAddress(gpa), &mut data[..size])
                    .map_err(|e| anyhow!("MMIO Read Error: gpa={gpa:#x}, error={e:?}"))?;
                let raw = u64::from_le_bytes(data);
                let val = regs::extend_mmio_read(instruction, raw, size) << shift;

                Ok(VmAction::WriteRegAndContinue {
                    reg,
                    val,
                    mask,
                    advance_rip: advance,
                })
            }
        })
    }

    fn create_unknown_handler() -> Box<UnknownHandler<'b>> {
        Box::new(|reason| {
            error!("Unknown VM Exit Reason: {reason:#x}");
            Ok(VmAction::Shutdown)
        })
    }

    #[must_use]
    pub fn on_io<F>(mut self, handler: F) -> Self
    where
        F: FnMut(u16, bool, &[u8], u8, u64) -> Result<VmAction> + 'b,
    {
        self.io_handler = Box::new(handler);
        self
    }

    #[must_use]
    pub fn on_memory<F>(mut self, handler: F) -> Self
    where
        F: FnMut(&mut Vcpu<'a, B>, u64, bool, u8, [u8; 15], u64) -> Result<VmAction> + 'b,
    {
        self.memory_handler = Box::new(handler);
        self
    }

    #[must_use]
    pub fn on_shutdown<F>(mut self, handler: F) -> Self
    where
        F: FnMut() -> Result<VmAction> + 'b,
    {
        self.shutdown_handler = Box::new(handler);
        self
    }

    #[must_use]
    pub fn on_msr<F>(mut self, handler: F) -> Self
    where
        F: FnMut(&mut Vcpu<'a, B>, u32, bool, u64, u64) -> Result<VmAction> + 'b,
    {
        self.msr_handler = Box::new(handler);
        self
    }

    #[must_use]
    pub fn on_unknown<F>(mut self, handler: F) -> Self
    where
        F: FnMut(u64) -> Result<VmAction> + 'b,
    {
        self.unknown_handler = Box::new(handler);
        self
    }

    #[must_use]
    pub fn on_pre_run<F>(mut self, handler: F) -> Self
    where
        F: FnMut(&mut Vcpu<'a, B>) -> Result<()> + 'b,
    {
        self.pre_run_handler = Box::new(handler);
        self
    }

    #[must_use]
    pub fn on_stats<F>(mut self, handler: F) -> Self
    where
        F: FnMut(VmStatsEvent) + 'b,
    {
        self.stats_handler = Some(Box::new(handler));
        self
    }

    #[must_use]
    pub fn with_stop_flag(mut self, flag: Arc<std::sync::atomic::AtomicBool>) -> Self {
        self.stop_flag = Some(flag);
        self
    }

    #[must_use]
    pub fn with_pause_controller(
        mut self,
        ctrl: Arc<crate::system::lifecycle::VcpuPauseController>,
    ) -> Self {
        self.pause_controller = Some(ctrl);
        self
    }

    #[must_use]
    pub fn on_monitor<F>(mut self, handler: F) -> Self
    where
        F: FnMut(u64) -> Result<VmAction> + 'b,
    {
        self.monitor_handler = Box::new(handler);
        self
    }

    #[must_use]
    pub fn on_mwait<F>(mut self, handler: F) -> Self
    where
        F: FnMut(u64) -> Result<VmAction> + 'b,
    {
        self.mwait_handler = Box::new(handler);
        self
    }

    #[must_use]
    pub fn on_interrupt_window<F>(mut self, handler: F) -> Self
    where
        F: FnMut() -> Result<VmAction> + 'b,
    {
        self.interrupt_window_handler = Box::new(handler);
        self
    }

    pub fn run(&mut self) -> Result<VmExit> {
        loop {
            if let Some(exit) = self.step()? {
                return Ok(exit);
            }
        }
    }

    fn is_stopped(&self) -> bool {
        self.stop_flag
            .as_ref()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Acquire))
    }

    fn wait_for_interrupt(&mut self, last_interrupt_count: usize) -> Result<()> {
        let mut halted = self
            .vcpu
            .halted
            .lock()
            .map_err(|_| anyhow!("Poisoned VCPU halted mutex"))?;

        let current_interrupt_count = self
            .vcpu
            .interrupt_request_count
            .load(std::sync::atomic::Ordering::Acquire);

        if current_interrupt_count != last_interrupt_count || self.is_stopped() {
            self.consecutive_hlt_timeouts = 0;
            *halted = false;
            return Ok(());
        }

        *halted = true;
        if let Some(stats_handler) = self.stats_handler.as_mut() {
            stats_handler(VmStatsEvent::Halted(true));
        }
        while *halted && !self.is_stopped() {
            let timeout_us = hlt_timeout_us(self.consecutive_hlt_timeouts);
            let res = self
                .vcpu
                .condvar
                .wait_timeout(halted, std::time::Duration::from_micros(timeout_us))
                .map_err(|_| anyhow!("Poisoned VCPU condvar mutex"))?;
            halted = res.0;
            if res.1.timed_out() {
                self.consecutive_hlt_timeouts = self.consecutive_hlt_timeouts.saturating_add(1);
                *halted = false;
                break;
            }
            if !*halted {
                self.consecutive_hlt_timeouts = 0;
            }
        }
        if let Some(stats_handler) = self.stats_handler.as_mut() {
            stats_handler(VmStatsEvent::Halted(false));
        }
        Ok(())
    }

    pub fn step(&mut self) -> Result<Option<VmExit>> {
        use log::error;

        if let Some(ref pause) = self.pause_controller {
            let fallback_stop = std::sync::atomic::AtomicBool::new(false);
            let stop_ref = self.stop_flag.as_deref().unwrap_or(&fallback_stop);
            pause.wait_while_paused(stop_ref, std::time::Duration::from_millis(250));
        }

        if self.is_stopped() {
            return Ok(Some(VmExit::Shutdown));
        }

        // Execute Pre-Run Hook (e.g., Interrupt Injection)
        (self.pre_run_handler)(self.vcpu)?;

        let last_interrupt_count = self
            .vcpu
            .interrupt_request_count
            .load(std::sync::atomic::Ordering::Acquire);

        let hlt_run_start = (self.consecutive_hlt_timeouts > 0).then(std::time::Instant::now);
        let exit = self.vcpu.run()?;
        if log::log_enabled!(log::Level::Debug) {
            if let VmExit::Io { .. } = exit {
                let rflags = self
                    .vcpu
                    .get_state(crate::system::vmachine::regs::STATE_GPRS)
                    .map(|s| s.gprs[crate::system::vmachine::regs::GPR_RFLAGS])
                    .unwrap_or(0);
                log::debug!(
                    "VCPU Exit: {exit:?} (RFLAGS={rflags:#x}, IF={})",
                    (rflags & 0x200) != 0
                );
            } else {
                log::debug!("VCPU Exit: {exit:?}");
            }
        }
        if let Some(stats_handler) = self.stats_handler.as_mut() {
            stats_handler(VmStatsEvent::Exit(exit.kind()));
        }
        if !matches!(exit, VmExit::Unknown(_)) {
            self.unknown_exit_count = 0;
        }
        if should_reset_hlt_backoff(&exit, hlt_run_start.map(|t| t.elapsed())) {
            self.consecutive_hlt_timeouts = 0;
        }

        let action = match exit {
            VmExit::Io {
                port,
                is_in,
                data,
                op_size,
                npc,
            } => {
                if self.vmware_tsc_hz > 0
                    && port == VMWARE_BACKDOOR_PORT
                    && is_in
                    && op_size == 4
                    && let Ok(mut state) = self.vcpu.get_state(regs::STATE_GPRS)
                    && let Some((out_rax, out_rbx, out_rcx)) = encode_vmware_gethz_response(
                        self.vmware_tsc_hz,
                        state.gprs[regs::GPR_RAX] as u32,
                        state.gprs[regs::GPR_RCX] as u32,
                    )
                {
                    state.gprs[regs::GPR_RAX] = out_rax;
                    state.gprs[regs::GPR_RBX] = out_rbx;
                    state.gprs[regs::GPR_RCX] = out_rcx;
                    state.gprs[regs::GPR_RIP] = npc;
                    self.vcpu.set_state(&state, regs::STATE_GPRS)?;
                    VmAction::Continue
                } else {
                    let len = usize::from(op_size).min(data.len());
                    (self.io_handler)(port, is_in, &data[..len], op_size, npc)?
                }
            }
            VmExit::Memory {
                gpa,
                is_write,
                inst_len,
                inst_bytes,
                value,
            } => (self.memory_handler)(self.vcpu, gpa, is_write, inst_len, inst_bytes, value)?,
            VmExit::Shutdown => {
                let rip = self.vcpu.get_rip().unwrap_or(0);
                error!("VM Shutdown detected at RIP={rip:#x}");
                if let Ok(state) = self.vcpu.get_state(NVMM_X64_STATE_ALL) {
                    error!(
                        "Shutdown State: RIP={:#x} RSP={:#x} RFLAGS={:#x}",
                        state.gprs[regs::GPR_RIP],
                        state.gprs[regs::GPR_RSP],
                        state.gprs[regs::GPR_RFLAGS]
                    );
                    error!(
                        "Segs: CS={:?} DS={:?} ES={:?} SS={:?}",
                        state.segs[regs::SEG_CS],
                        state.segs[regs::SEG_DS],
                        state.segs[regs::SEG_ES],
                        state.segs[regs::SEG_SS]
                    );
                    error!(
                        "CRs: CR0={:#x} CR3={:#x} CR4={:#x} EFER={:#x}",
                        state.crs[regs::CR0],
                        state.crs[regs::CR3],
                        state.crs[regs::CR4],
                        state.msrs[regs::MSR_EFER]
                    );
                }
                (self.shutdown_handler)()?
            }
            VmExit::RdMsr { msr, npc } => (self.msr_handler)(self.vcpu, msr, false, 0, npc)?,
            VmExit::WrMsr { msr, val, npc } => (self.msr_handler)(self.vcpu, msr, true, val, npc)?,
            VmExit::Monitor { npc } => (self.monitor_handler)(npc)?,
            VmExit::Mwait { npc } => (self.mwait_handler)(npc)?,
            VmExit::InterruptWindow => (self.interrupt_window_handler)()?,
            VmExit::Halted {
                interrupts_disabled,
            } => {
                if interrupts_disabled {
                    info!("VCPU halted with interrupts disabled (IF=0); stopping VM");
                    return Ok(Some(VmExit::Shutdown));
                }
                self.wait_for_interrupt(last_interrupt_count)?;
                VmAction::Continue
            }
            VmExit::Interrupted => VmAction::Return(VmExit::Interrupted),
            VmExit::Unknown(0) => {
                // NVMM_VCPU_EXIT_NONE (0): benign host reschedule / signal preemption.
                // Never treat it as a fatal unknown exit (otherwise healthy CPU-bound
                // guests running without PIO/MMIO exits abort after 64 preemptions).
                self.unknown_exit_count = 0;
                VmAction::Continue
            }
            VmExit::Unknown(reason) => self.handle_unknown_exit(reason)?,
        };

        match action {
            VmAction::Continue => Ok(None),
            VmAction::Shutdown => Ok(Some(VmExit::Shutdown)),
            VmAction::Return(exit) => Ok(Some(exit)),
            VmAction::AdvanceRip(len) => {
                self.vcpu.advance_rip(len)?;
                Ok(None)
            }
            VmAction::SetRip(rip) => {
                let mut state = self.vcpu.get_state(regs::STATE_GPRS)?;
                state.gprs[regs::GPR_RIP] = rip;
                self.vcpu.set_state(&state, regs::STATE_GPRS)?;
                Ok(None)
            }
            VmAction::WriteRdmsr { val, next_rip } => {
                let mut state = self.vcpu.get_state(regs::STATE_GPRS)?;
                state.gprs[regs::GPR_RAX] = val & 0xFFFF_FFFF;
                state.gprs[regs::GPR_RDX] = val >> 32;
                state.gprs[regs::GPR_RIP] = next_rip;
                self.vcpu.set_state(&state, regs::STATE_GPRS)?;
                Ok(None)
            }
            VmAction::WriteRegAndContinue {
                reg,
                val,
                mask,
                advance_rip,
            } => {
                let mut state = self.vcpu.get_state(regs::STATE_GPRS)?;
                let old_val = state.gprs[reg];
                state.gprs[reg] = (old_val & !mask) | (val & mask);
                let old_rip = state.gprs[regs::GPR_RIP];
                state.gprs[regs::GPR_RIP] = old_rip.wrapping_add(advance_rip);
                log::debug!(
                    "WriteRegAndContinue: Reg[{reg}] {old_val:#x}->{:#x}, RIP {old_rip:#x}->{:#x}",
                    state.gprs[reg],
                    state.gprs[regs::GPR_RIP]
                );
                self.vcpu.set_state(&state, regs::STATE_GPRS)?;
                Ok(None)
            }
            VmAction::WriteRegMasked {
                reg,
                val,
                mask,
                next_rip,
            } => {
                let mut state = self.vcpu.get_state(regs::STATE_GPRS)?;
                let old_val = state.gprs[reg];
                state.gprs[reg] = (old_val & !mask) | (val & mask);
                state.gprs[regs::GPR_RIP] = next_rip;
                self.vcpu.set_state(&state, regs::STATE_GPRS)?;
                Ok(None)
            }
            VmAction::WaitForInterrupt { inst_len } => {
                self.wait_for_interrupt(last_interrupt_count)?;
                // Always advance RIP after MWAIT (instruction retires)
                self.vcpu.advance_rip(inst_len)?;
                Ok(None)
            }
            VmAction::InjectInterrupt(vectors) => {
                for vector in vectors {
                    if let Err(e) = self.vcpu.inject_interrupt(vector) {
                        error!("InjectInterrupt: Failed to inject vector {vector}: {e}");
                    } else {
                        log::debug!("VMM: InjectInterrupt - injected vector {vector}");
                    }
                }
                Ok(None)
            }
        }
    }

    fn handle_unknown_exit(&mut self, reason: u64) -> Result<VmAction> {
        const MAX_CONSECUTIVE_UNKNOWN_EXITS: u64 = 64;
        let rip = self.vcpu.get_rip().unwrap_or(0);

        // Consecutive unknown-exit tracking (reset on every non-Unknown exit).
        self.unknown_exit_count = self.unknown_exit_count.saturating_add(1);
        self.last_unknown_rip = rip;

        if reason == u64::MAX {
            error!(
                "VMM: Critical hardware error or unhandled exit (0xFFFFFFFF_FFFFFFFF) at RIP={rip:#x}, stopping loop"
            );
            return Ok(VmAction::Return(VmExit::Unknown(reason)));
        }
        if self.unknown_exit_count >= MAX_CONSECUTIVE_UNKNOWN_EXITS {
            error!(
                "VMM: Too many consecutive unknown exits ({}) at RIP={rip:#x} reason={reason:#x}, stopping loop",
                self.unknown_exit_count
            );
            return Ok(VmAction::Return(VmExit::Unknown(reason)));
        }

        if self.unknown_exit_count <= 1
            && log::log_enabled!(log::Level::Debug)
            && let Ok(state) = self.vcpu.get_state(regs::STATE_GPRS)
        {
            log::debug!(
                "Unknown({reason:#x}) State: RIP={:#x} RSP={:#x} RFLAGS={:#x}",
                state.gprs[regs::GPR_RIP],
                state.gprs[regs::GPR_RSP],
                state.gprs[regs::GPR_RFLAGS]
            );
        }
        (self.unknown_handler)(reason)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::Machine;
    use crate::system::backend::MockBackend;
    use crate::system::nvmm::sys::{
        NVMM_EXIT_IO, NVMM_EXIT_MEMORY, NVMM_EXIT_SHUTDOWN, NvmmX64Event, NvmmX64Exit,
        NvmmX64ExitIo, NvmmX64ExitMemory, NvmmX64State,
    };
    use std::sync::Arc;

    #[test]
    fn test_runner_io() {
        // Setup Backend
        let backend = Arc::new(MockBackend::new());

        // Queue Run Behaviors
        // 1. IO Exit (OUT 0x80)
        backend.queue_run_behavior(|exit| {
            exit.reason = NVMM_EXIT_IO;
            exit.u.io = NvmmX64ExitIo {
                in_: false,
                port: 0x80,
                seg: 0,
                address_size: 0,
                operand_size: 1,
                rep: false,
                str_: false,
                npc: 0x1005,
            };
            0
        });
        // 2. Shutdown Exit to break loop
        backend.queue_run_behavior(|exit| {
            exit.reason = NVMM_EXIT_SHUTDOWN;
            0
        });

        // Setup Machine & VCPU
        let test_machine = Machine::new(
            unsafe { crate::system::backend::NvmmMachineHandle::zeroed() },
            backend.clone(),
        );

        let mut vcpu = Vcpu {
            _id: 0,
            machine: &test_machine,
            raw: crate::system::backend::NvmmVcpuHandle(Box::new(unsafe { std::mem::zeroed() })),
            tid: Arc::new(std::sync::Mutex::new(0)),
            local_tid: 0,
            halted: Arc::new(std::sync::Mutex::new(false)),
            condvar: Arc::new(std::sync::Condvar::new()),
            interrupt_request_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            dump_requested: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        // Point exit struct to a local variable (since run() checks it)
        let mut exit_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64Exit>() });
        let mut event_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64Event>() });
        let mut state_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64State>() });

        vcpu.raw.0.exit = &mut *exit_struct;
        vcpu.raw.0.event = &mut *event_struct;
        vcpu.raw.0.state = &mut *state_struct;

        // Setup IO Handler Checker
        let io_called = Arc::new(std::sync::Mutex::new(false));
        let io_called_clone = io_called.clone();

        let mut runner = VcpuRunner::new(&mut vcpu)
            .on_io(move |port, is_in, _, _, _| {
                let io_called = io_called_clone.clone();
                assert_eq!(port, 0x80);
                assert!(!is_in);
                *io_called.lock().unwrap() = true;
                Ok(VmAction::Continue)
            })
            .on_shutdown(|| Ok(VmAction::Shutdown));

        // Run
        runner.run().unwrap();

        assert!(*io_called.lock().unwrap());
    }

    #[test]
    fn test_runner_mmio() {
        let backend = Arc::new(MockBackend::new());

        // Queue Run Behaviors
        // 1. MMIO Exit (Write 0x1000)
        backend.queue_run_behavior(|exit| {
            exit.reason = NVMM_EXIT_MEMORY;
            exit.u.mem = NvmmX64ExitMemory {
                prot: 2, // Write
                gpa: 0x1000,
                inst_len: 2,
                inst_bytes: [0x88, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // Minimal fake instruction
            };
            0
        });
        // 2. Shutdown
        backend.queue_run_behavior(|exit| {
            exit.reason = NVMM_EXIT_SHUTDOWN;
            0
        });

        let test_machine = Machine::new(
            unsafe { crate::system::backend::NvmmMachineHandle::zeroed() },
            backend.clone(),
        );

        let mut vcpu = Vcpu {
            _id: 0,
            machine: &test_machine,
            raw: crate::system::backend::NvmmVcpuHandle(Box::new(unsafe { std::mem::zeroed() })),
            tid: Arc::new(std::sync::Mutex::new(0)),
            local_tid: 0,
            halted: Arc::new(std::sync::Mutex::new(false)),
            condvar: Arc::new(std::sync::Condvar::new()),
            interrupt_request_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            dump_requested: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        let mut exit_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64Exit>() });
        let mut event_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64Event>() });
        let mut state_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64State>() });

        vcpu.raw.0.exit = &mut *exit_struct;
        vcpu.raw.0.event = &mut *event_struct;
        vcpu.raw.0.state = &mut *state_struct;

        let mmio_called = Arc::new(std::sync::Mutex::new(false));
        let mmio_called_clone = mmio_called.clone();

        let mut runner = VcpuRunner::new(&mut vcpu)
            .on_memory(move |_vcpu, gpa, is_write, _, _, _| {
                let mmio_called = mmio_called_clone.clone();
                assert_eq!(gpa, 0x1000);
                assert!(is_write);
                *mmio_called.lock().unwrap() = true;
                Ok(VmAction::Continue)
            })
            .on_shutdown(|| Ok(VmAction::Shutdown));

        runner.run().unwrap();

        assert!(*mmio_called.lock().unwrap());
    }

    #[test]
    fn test_runner_shutdown() {
        let backend = Arc::new(MockBackend::new());

        // Queue Shutdown immediately
        backend.queue_run_behavior(|exit| {
            exit.reason = NVMM_EXIT_SHUTDOWN;
            0
        });

        let test_machine = Machine::new(
            unsafe { crate::system::backend::NvmmMachineHandle::zeroed() },
            backend.clone(),
        );

        let mut vcpu = Vcpu {
            _id: 0,
            machine: &test_machine,
            raw: crate::system::backend::NvmmVcpuHandle(Box::new(unsafe { std::mem::zeroed() })),
            tid: Arc::new(std::sync::Mutex::new(0)),
            local_tid: 0,
            halted: Arc::new(std::sync::Mutex::new(false)),
            condvar: Arc::new(std::sync::Condvar::new()),
            interrupt_request_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            dump_requested: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        let mut exit_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64Exit>() });
        let mut event_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64Event>() });
        let mut state_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64State>() });

        vcpu.raw.0.exit = &mut *exit_struct;
        vcpu.raw.0.event = &mut *event_struct;
        vcpu.raw.0.state = &mut *state_struct;

        let shutdown_called = Arc::new(std::sync::Mutex::new(false));
        let shutdown_called_clone = shutdown_called.clone();

        let mut runner = VcpuRunner::new(&mut vcpu).on_shutdown(move || {
            let shutdown_called = shutdown_called_clone.clone();
            *shutdown_called.lock().unwrap() = true;
            Ok(VmAction::Shutdown)
        });

        runner.run().unwrap();
        assert!(*shutdown_called.lock().unwrap());
    }

    #[test]
    fn test_runner_mmio_unsupported_width_advances_rip_without_aborting() {
        let backend = Arc::new(MockBackend::new());
        let test_machine = Machine::new(
            unsafe { crate::system::backend::NvmmMachineHandle::zeroed() },
            backend,
        );
        let mut vcpu = test_machine.create_vcpu(0).expect("create vcpu");
        let device_mgr = Arc::new(RwLock::new(vm_device::device_manager::IoManager::new()));
        let mut handler = VcpuRunner::<MockBackend>::create_memory_handler(device_mgr);

        // `movaps xmm0, [rbx]` -> 0F 28 03 (16-byte access; must advance RIP safely, not abort VM)
        let mut inst_bytes = [0u8; 15];
        inst_bytes[..3].copy_from_slice(&[0x0F, 0x28, 0x03]);
        let res = handler(&mut vcpu, 0xFEE0_0000, false, 3, inst_bytes, 0).expect("must not abort");
        assert!(matches!(res, VmAction::AdvanceRip(3)));

        // `nop` -> 90 (0-byte memory size; must advance RIP safely, not abort VM)
        inst_bytes[0] = 0x90;
        let res0 = handler(&mut vcpu, 0xFEE0_0000, false, 1, inst_bytes, 0).expect("must not abort");
        assert!(matches!(res0, VmAction::AdvanceRip(1)));
    }

    #[test]
    fn test_runner_permanent_halt_stops_vm() {
        let backend = Arc::new(MockBackend::new());
        backend.queue_run_behavior(|exit| {
            exit.reason = crate::system::nvmm::sys::NVMM_EXIT_HALTED;
            exit.exitstate.rflags = 0x0002; // Reserved bit 1 set, IF (0x200) cleared -> cli; hlt
            0
        });

        let test_machine = Machine::new(
            unsafe { crate::system::backend::NvmmMachineHandle::zeroed() },
            backend.clone(),
        );
        let mut vcpu = Vcpu {
            _id: 0,
            machine: &test_machine,
            raw: crate::system::backend::NvmmVcpuHandle(Box::new(unsafe { std::mem::zeroed() })),
            tid: Arc::new(std::sync::Mutex::new(0)),
            local_tid: 0,
            halted: Arc::new(std::sync::Mutex::new(false)),
            condvar: Arc::new(std::sync::Condvar::new()),
            interrupt_request_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            dump_requested: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        let mut exit_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64Exit>() });
        let mut event_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64Event>() });
        let mut state_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64State>() });

        vcpu.raw.0.exit = &mut *exit_struct;
        vcpu.raw.0.event = &mut *event_struct;
        vcpu.raw.0.state = &mut *state_struct;

        let mut runner = VcpuRunner::new(&mut vcpu);
        let exit = runner.run().expect("runner should exit cleanly");
        assert!(matches!(exit, VmExit::Shutdown));
    }

    #[test]
    fn test_runner_lapic_mmio_and_msr_no_vcpu_aliasing() {
        let backend = Arc::new(MockBackend::new());
        backend.queue_run_behavior(|exit| {
            exit.reason = NVMM_EXIT_MEMORY;
            exit.u.mem = NvmmX64ExitMemory {
                prot: 2,
                gpa: 0xFEE0_00B0, // LAPIC EOI
                inst_len: 2,
                inst_bytes: [0x89, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            };
            0
        });
        backend.queue_run_behavior(|exit| {
            exit.reason = crate::system::nvmm::sys::NVMM_EXIT_WRMSR;
            exit.u.wrmsr.msr = 0x80B; // x2APIC EOI
            exit.u.wrmsr.val = 0;
            exit.u.wrmsr.npc = 0x2000;
            0
        });
        backend.queue_run_behavior(|exit| {
            exit.reason = NVMM_EXIT_SHUTDOWN;
            0
        });

        let test_machine = Machine::new(
            unsafe { crate::system::backend::NvmmMachineHandle::zeroed() },
            backend.clone(),
        );
        let mut vcpu = test_machine.create_vcpu(0).expect("create vcpu");
        let mut exit_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64Exit>() });
        let mut event_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64Event>() });
        let mut state_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64State>() });
        vcpu.raw.0.exit = &mut *exit_struct;
        vcpu.raw.0.event = &mut *event_struct;
        vcpu.raw.0.state = &mut *state_struct;

        let mut runner = VcpuRunner::new(&mut vcpu)
            .on_memory(|vcpu, gpa, is_write, _, _, value| {
                assert!(is_write);
                let _ = vcpu.get_state(regs::STATE_GPRS)?;
                vcpu.vlapic_write(gpa - 0xFEE0_0000, value as u32)?;
                Ok(VmAction::Continue)
            })
            .on_msr(|vcpu, msr, is_write, val, npc| {
                assert!(is_write);
                assert_eq!(msr, 0x80B);
                let state = vcpu.get_state(regs::STATE_GPRS)?;
                vcpu.set_state(&state, regs::STATE_GPRS)?;
                vcpu.vlapic_write(0xB0, val as u32)?;
                Ok(VmAction::SetRip(npc))
            });

        let exit = runner.run().expect("runner should exit cleanly");
        assert!(matches!(exit, VmExit::Shutdown));
        assert_eq!(backend.vlapic_writes.lock().unwrap().len(), 2);
    }

    #[test]
    fn test_runner_vmware_gethz_io() {
        let tsc_hz: u64 = 4_291_432_000;
        assert_eq!(
            encode_vmware_gethz_response(tsc_hz, VMWARE_BACKDOOR_MAGIC, VMWARE_CMD_GETHZ),
            Some((tsc_hz & 0xFFFF_FFFF, tsc_hz >> 32, VMWARE_LAPIC_BUS_HZ))
        );
        // Upper 16 bits of ECX may carry command flags; lower 16 bits select cmd 45.
        assert!(
            encode_vmware_gethz_response(
                tsc_hz,
                VMWARE_BACKDOOR_MAGIC,
                0x0001_0000 | VMWARE_CMD_GETHZ
            )
            .is_some()
        );
        // Wrong magic, wrong command, or disabled tsc_hz must return None.
        assert_eq!(encode_vmware_gethz_response(0, VMWARE_BACKDOOR_MAGIC, VMWARE_CMD_GETHZ), None);
        assert_eq!(encode_vmware_gethz_response(tsc_hz, 0x1234_5678, VMWARE_CMD_GETHZ), None);
        assert_eq!(encode_vmware_gethz_response(tsc_hz, VMWARE_BACKDOOR_MAGIC, 10), None);
    }

    #[test]
    fn test_runner_nvmm_exit_none_does_not_abort_vm() {
        let backend = Arc::new(MockBackend::new());
        // 100 consecutive NVMM_VCPU_EXIT_NONE (reason = 0) host preemptions must NOT
        // trigger the 64-exit unknown-exit abort guard.
        for _ in 0..100 {
            backend.queue_run_behavior(|exit| {
                exit.reason = 0; // NVMM_VCPU_EXIT_NONE
                0
            });
        }
        backend.queue_run_behavior(|exit| {
            exit.reason = NVMM_EXIT_SHUTDOWN;
            0
        });

        let test_machine = Machine::new(
            unsafe { crate::system::backend::NvmmMachineHandle::zeroed() },
            backend.clone(),
        );
        let mut vcpu = test_machine.create_vcpu(0).expect("create vcpu");
        let mut exit_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64Exit>() });
        let mut event_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64Event>() });
        let mut state_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64State>() });
        vcpu.raw.0.exit = &mut *exit_struct;
        vcpu.raw.0.event = &mut *event_struct;
        vcpu.raw.0.state = &mut *state_struct;

        let mut runner = VcpuRunner::new(&mut vcpu);
        let exit = runner.run().expect("runner should exit cleanly");
        assert!(matches!(exit, VmExit::Shutdown));
    }

    #[test]
    fn test_hlt_timeout_us_adaptive_backoff() {
        assert_eq!(hlt_timeout_us(0), 25);
        assert_eq!(hlt_timeout_us(1), 50);
        assert_eq!(hlt_timeout_us(2), 100);
        assert_eq!(hlt_timeout_us(3), 250);
        assert_eq!(hlt_timeout_us(4), 500);
        assert_eq!(hlt_timeout_us(5), 1_000);
        assert_eq!(hlt_timeout_us(6), 2_000);
        assert_eq!(hlt_timeout_us(7), 2_000);
        assert_eq!(hlt_timeout_us(8), 4_000);
        assert_eq!(hlt_timeout_us(11), 4_000);
        assert_eq!(hlt_timeout_us(12), 8_000);
        assert_eq!(hlt_timeout_us(16), 16_000);
        assert_eq!(hlt_timeout_us(20), 32_000);
        assert_eq!(hlt_timeout_us(100), 32_000);
    }

    #[test]
    fn test_hlt_backoff_resets_after_active_guest_work() {
        let backend = Arc::new(MockBackend::new());
        // 1st HLT: exits immediately -> times out -> consecutive_hlt_timeouts = 1.
        backend.queue_run_behavior(|exit| {
            exit.reason = crate::system::nvmm::sys::NVMM_EXIT_HALTED;
            exit.exitstate.rflags = 0x0202; // IF=1
            0
        });
        // 2nd HLT: simulates real in-guest work (timer IRQ + userspace poll) before re-halting.
        backend.queue_run_behavior(|exit| {
            std::thread::sleep(std::time::Duration::from_micros(200));
            exit.reason = crate::system::nvmm::sys::NVMM_EXIT_HALTED;
            exit.exitstate.rflags = 0x0202; // IF=1
            0
        });

        let test_machine = Machine::new(
            unsafe { crate::system::backend::NvmmMachineHandle::zeroed() },
            backend,
        );
        let mut vcpu = test_machine.create_vcpu(0).expect("create vcpu");
        let mut exit_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64Exit>() });
        let mut event_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64Event>() });
        let mut state_struct = Box::new(unsafe { std::mem::zeroed::<NvmmX64State>() });
        vcpu.raw.0.exit = &mut *exit_struct;
        vcpu.raw.0.event = &mut *event_struct;
        vcpu.raw.0.state = &mut *state_struct;

        let mut runner = VcpuRunner::new(&mut vcpu);
        assert!(runner.step().unwrap().is_none());
        assert_eq!(runner.consecutive_hlt_timeouts, 1);

        // Because the 2nd vcpu.run() performed real work (>= HLT_ACTIVE_WORK_THRESHOLD),
        // consecutive_hlt_timeouts must reset to 0 before waiting and finish at 1 (not 2).
        assert!(runner.step().unwrap().is_none());
        assert_eq!(runner.consecutive_hlt_timeouts, 1);
    }

    #[test]
    fn test_should_reset_hlt_backoff_thresholds() {
        let halted = VmExit::Halted {
            interrupts_disabled: false,
        };
        assert!(!should_reset_hlt_backoff(&halted, None));
        assert!(!should_reset_hlt_backoff(
            &halted,
            Some(std::time::Duration::from_micros(0))
        ));
        assert!(!should_reset_hlt_backoff(
            &halted,
            Some(std::time::Duration::from_micros(19))
        ));
        assert!(should_reset_hlt_backoff(
            &halted,
            Some(HLT_ACTIVE_WORK_THRESHOLD)
        ));
        assert!(should_reset_hlt_backoff(
            &halted,
            Some(std::time::Duration::from_micros(200))
        ));
        assert!(should_reset_hlt_backoff(&VmExit::Unknown(0), None));
    }

    #[test]
    fn test_hlt_backoff_resets_on_interrupt_kick() {
        let backend = Arc::new(MockBackend::new());
        let test_machine = Machine::new(
            unsafe { crate::system::backend::NvmmMachineHandle::zeroed() },
            backend,
        );
        let mut vcpu = test_machine.create_vcpu(0).expect("create vcpu");
        let waker = vcpu.waker();

        let mut runner = VcpuRunner::new(&mut vcpu);
        runner.consecutive_hlt_timeouts = 5;

        let before = runner
            .vcpu
            .interrupt_request_count
            .load(std::sync::atomic::Ordering::Acquire);
        waker.kick().unwrap();
        runner.wait_for_interrupt(before).unwrap();
        assert_eq!(runner.consecutive_hlt_timeouts, 0);
    }
}
