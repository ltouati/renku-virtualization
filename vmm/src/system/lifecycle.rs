// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

/// Coordinates host suspend/resume (`SIGUSR1`/`SIGUSR2`) vCPU parking across
/// one or more vCPU threads without busy-spinning.
#[derive(Debug)]
pub struct VcpuPauseController {
    paused_fast: AtomicBool,
    state: Mutex<bool>,
    cv: Condvar,
}

impl Default for VcpuPauseController {
    fn default() -> Self {
        Self::new()
    }
}

impl VcpuPauseController {
    #[must_use]
    pub fn new() -> Self {
        Self {
            paused_fast: AtomicBool::new(false),
            state: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.paused_fast.load(Ordering::Acquire)
    }

    /// Request all vCPUs to park at their next VMEXIT boundary.
    pub fn pause(&self) {
        let mut paused = self.state.lock().expect("VcpuPauseController lock poisoned");
        *paused = true;
        self.paused_fast.store(true, Ordering::Release);
    }

    /// Resume all parked vCPUs and wake them immediately.
    pub fn resume(&self) {
        let mut paused = self.state.lock().expect("VcpuPauseController lock poisoned");
        *paused = false;
        self.paused_fast.store(false, Ordering::Release);
        self.cv.notify_all();
    }

    /// Wake any parked vCPUs (e.g. when `shutdown` is set).
    pub fn wake_all(&self) {
        let _guard = self.state.lock().expect("VcpuPauseController lock poisoned");
        self.cv.notify_all();
    }

    /// Park the calling vCPU thread while paused, waking on `resume()`, `shutdown`,
    /// or `poll_interval` fallback. Returns `true` if the vCPU parked at least once.
    pub fn wait_while_paused(&self, shutdown: &AtomicBool, poll_interval: Duration) -> bool {
        if !self.is_paused() {
            return false;
        }
        let mut parked = false;
        let mut paused = self.state.lock().expect("VcpuPauseController lock poisoned");
        while *paused && !shutdown.load(Ordering::Acquire) {
            parked = true;
            let (guard, _) = self
                .cv
                .wait_timeout(paused, poll_interval)
                .expect("VcpuPauseController condvar poisoned");
            paused = guard;
        }
        parked
    }
}

/// Result of a `GuestHeartbeatWatchdog::check` evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchdogStatus {
    Healthy,
    Suspended,
    TimedOut { elapsed_ms: u64 },
}

/// Monotonic guest heartbeat watchdog with suspend-safe pause/resume so host
/// sleep does not cause false-positive guest-hang kills.
#[derive(Debug, Clone)]
pub struct GuestHeartbeatWatchdog {
    timeout_ms: u64,
    last_heartbeat_ms: u64,
    last_seq: u64,
    suspended: bool,
}

impl GuestHeartbeatWatchdog {
    #[must_use]
    pub const fn new(timeout_ms: u64, start_ms: u64) -> Self {
        Self {
            timeout_ms,
            last_heartbeat_ms: start_ms,
            last_seq: 0,
            suspended: false,
        }
    }

    /// Record a guest heartbeat if `seq` advanced (or always if `seq == 0`).
    pub fn record_heartbeat(&mut self, seq: u64, now_ms: u64) {
        if seq == 0 || seq != self.last_seq {
            self.last_seq = seq;
            self.last_heartbeat_ms = now_ms;
        }
    }

    /// Pause watchdog expiration during host suspend.
    pub fn suspend(&mut self) {
        self.suspended = true;
    }

    /// Resume watchdog after host wake, resetting the grace deadline to `now_ms`.
    pub fn resume(&mut self, now_ms: u64) {
        self.suspended = false;
        self.last_heartbeat_ms = now_ms;
    }

    #[must_use]
    pub fn check(&self, now_ms: u64) -> WatchdogStatus {
        if self.suspended || self.timeout_ms == 0 {
            return WatchdogStatus::Suspended;
        }
        let elapsed_ms = now_ms.saturating_sub(self.last_heartbeat_ms);
        if elapsed_ms >= self.timeout_ms {
            WatchdogStatus::TimedOut { elapsed_ms }
        } else {
            WatchdogStatus::Healthy
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn test_vcpu_pause_controller_parks_and_resumes() {
        let ctrl = Arc::new(VcpuPauseController::new());
        let shutdown = Arc::new(AtomicBool::new(false));
        ctrl.pause();
        assert!(ctrl.is_paused());

        let c2 = ctrl.clone();
        let s2 = shutdown.clone();
        let t = thread::spawn(move || c2.wait_while_paused(&s2, Duration::from_millis(50)));

        thread::sleep(Duration::from_millis(15));
        ctrl.resume();
        assert!(!ctrl.is_paused());
        assert!(t.join().unwrap());
    }

    #[test]
    fn test_guest_heartbeat_watchdog_timeout_and_suspend_grace() {
        let mut wd = GuestHeartbeatWatchdog::new(5_000, 1_000);
        assert_eq!(wd.check(5_999), WatchdogStatus::Healthy);
        assert_eq!(
            wd.check(6_000),
            WatchdogStatus::TimedOut { elapsed_ms: 5_000 }
        );

        wd.record_heartbeat(1, 6_000);
        assert_eq!(wd.check(10_000), WatchdogStatus::Healthy);
        // Same sequence does not refresh deadline
        wd.record_heartbeat(1, 10_000);
        assert_eq!(
            wd.check(11_000),
            WatchdogStatus::TimedOut { elapsed_ms: 5_000 }
        );

        // Suspend pauses expiration; resume grants a fresh window
        wd.suspend();
        assert_eq!(wd.check(999_999), WatchdogStatus::Suspended);
        wd.resume(1_000_000);
        assert_eq!(wd.check(1_004_999), WatchdogStatus::Healthy);
        assert_eq!(
            wd.check(1_005_000),
            WatchdogStatus::TimedOut { elapsed_ms: 5_000 }
        );
    }
}
