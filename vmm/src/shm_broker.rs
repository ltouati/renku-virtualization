// SPDX-License-Identifier: MIT

use crate::devices::pci_passthrough::DmaQuarantineError;
use anyhow::{Result, anyhow};
use std::os::fd::RawFd;

/// Verified Unix domain socket peer identity obtained via `SO_PEERCRED`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PeerCred {
    pub pid: u32,
    pub uid: u32,
}

/// Query peer credentials (`pid`, `uid`) from a connected Unix domain socket.
pub fn get_peer_cred(fd: RawFd) -> Result<PeerCred> {
    #[cfg(any(target_os = "linux", target_os = "haiku"))]
    {
        let mut cred: libc::ucred = unsafe { std::mem::zeroed() };
        let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        let rc = unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                (&raw mut cred).cast(),
                &raw mut len,
            )
        };
        if rc != 0 || (len as usize) != std::mem::size_of::<libc::ucred>() {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(PeerCred {
            pid: cred.pid as u32,
            uid: cred.uid,
        })
    }
    #[cfg(not(any(target_os = "linux", target_os = "haiku")))]
    {
        let _ = fd;
        Err(anyhow!("SO_PEERCRED unsupported on this platform"))
    }
}

/// Lifecycle state of a brokered shared-memory channel slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShmSlotState {
    Free,
    Active,
    Closing { since_ms: u64 },
    /// Permanently quarantined because DMA revocation (`iommu_unmap`) failed.
    Quarantined,
}

/// Metadata for a single brokered shared-memory channel slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShmSlot {
    pub channel_id: u32,
    pub generation: u32,
    pub state: ShmSlotState,
    pub bar_offset: u64,
    pub gpa: u64,
    pub size: u64,
    pub peer: Option<PeerCred>,
    pub iommu_mapped: bool,
}

/// Outcome of a `ShmBroker::reap_closing` sweep.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ReapReport {
    pub freed: Vec<u32>,
    pub quarantined: Vec<u32>,
    pub timed_out: Vec<u32>,
}

/// Multi-client shared-memory slot allocator with `SO_PEERCRED` peer tracking,
/// monotonic generation counters, BAR aperture bounds checking, closing-timeout
/// detection, and fail-closed DMA quarantine.
#[derive(Debug)]
pub struct ShmBroker {
    slots: Vec<ShmSlot>,
    first_dynamic_channel: u32,
    bar_aperture_size: u64,
    closing_timeout_ms: u64,
    closing_timeout_tripped: bool,
    dma_uncertain: bool,
}

impl ShmBroker {
    /// Create a new broker with `max_channels` total slots. Channels `< first_dynamic_channel`
    /// (typically channel `0`) are reserved and never allocated dynamically.
    pub fn new(
        max_channels: u32,
        first_dynamic_channel: u32,
        bar_aperture_size: u64,
        closing_timeout_ms: u64,
    ) -> Result<Self> {
        if max_channels == 0 || first_dynamic_channel >= max_channels {
            return Err(anyhow!(
                "invalid ShmBroker channel range (first={first_dynamic_channel}, max={max_channels})"
            ));
        }
        if bar_aperture_size == 0 {
            return Err(anyhow!("ShmBroker bar_aperture_size must be > 0"));
        }
        let slots = (0..max_channels)
            .map(|ch| ShmSlot {
                channel_id: ch,
                generation: 0,
                state: ShmSlotState::Free,
                bar_offset: 0,
                gpa: 0,
                size: 0,
                peer: None,
                iommu_mapped: false,
            })
            .collect();
        Ok(Self {
            slots,
            first_dynamic_channel,
            bar_aperture_size,
            closing_timeout_ms,
            closing_timeout_tripped: false,
            dma_uncertain: false,
        })
    }

    #[must_use]
    pub const fn is_dma_uncertain(&self) -> bool {
        self.dma_uncertain
    }

    #[must_use]
    pub const fn closing_timeout_tripped(&self) -> bool {
        self.closing_timeout_tripped
    }

    #[must_use]
    pub fn slot(&self, channel_id: u32) -> Option<&ShmSlot> {
        self.slots.get(channel_id as usize)
    }

    /// Allocate the first free dynamic slot, validating that `[bar_offset, bar_offset + size)`
    /// stays strictly within `bar_aperture_size` and does not overlap any active/closing/quarantined slot.
    pub fn allocate_slot(
        &mut self,
        peer: PeerCred,
        bar_offset: u64,
        gpa: u64,
        size: u64,
        iommu_mapped: bool,
    ) -> Result<(u32, u32)> {
        if size == 0 {
            return Err(anyhow!("shared-memory slot size must be > 0"));
        }
        let bar_end = bar_offset
            .checked_add(size)
            .ok_or_else(|| anyhow!("shared-memory BAR offset overflow"))?;
        if bar_end > self.bar_aperture_size {
            return Err(anyhow!(
                "slot [{bar_offset:#x}..{bar_end:#x}) exceeds BAR aperture {:#x}",
                self.bar_aperture_size
            ));
        }
        let _gpa_end = gpa
            .checked_add(size)
            .ok_or_else(|| anyhow!("shared-memory GPA overflow"))?;

        // Reject any overlap with active, closing, or quarantined slots
        for existing in &self.slots[self.first_dynamic_channel as usize..] {
            if existing.state == ShmSlotState::Free || existing.size == 0 {
                continue;
            }
            let ex_end = existing.bar_offset.saturating_add(existing.size);
            if bar_offset < ex_end && bar_end > existing.bar_offset {
                return Err(anyhow!(
                    "BAR range [{bar_offset:#x}..{bar_end:#x}) overlaps channel {} ([{:#x}..{ex_end:#x}), state={:?})",
                    existing.channel_id,
                    existing.bar_offset,
                    existing.state
                ));
            }
        }

        let slot = self.slots[self.first_dynamic_channel as usize..]
            .iter_mut()
            .find(|s| s.state == ShmSlotState::Free)
            .ok_or_else(|| anyhow!("no free shared-memory channel slots available"))?;

        slot.generation = slot.generation.wrapping_add(1).max(1);
        slot.state = ShmSlotState::Active;
        slot.bar_offset = bar_offset;
        slot.gpa = gpa;
        slot.size = size;
        slot.peer = Some(peer);
        slot.iommu_mapped = iommu_mapped;
        Ok((slot.channel_id, slot.generation))
    }

    /// Verify that `peer` owns `channel_id` and that the slot is currently `Active`.
    pub fn verify_peer_access(&self, channel_id: u32, peer: PeerCred) -> Result<&ShmSlot> {
        let slot = self
            .slot(channel_id)
            .ok_or_else(|| anyhow!("invalid channel_id {channel_id}"))?;
        if slot.state != ShmSlotState::Active {
            return Err(anyhow!(
                "channel {channel_id} is not active (state={:?})",
                slot.state
            ));
        }
        if slot.peer != Some(peer) {
            return Err(anyhow!(
                "peer {:?} denied access to channel {channel_id} owned by {:?}",
                peer,
                slot.peer
            ));
        }
        Ok(slot)
    }

    /// Transition an `Active` slot into `Closing { since_ms }` so the guest can detach
    /// before host DMA mappings are torn down.
    pub fn begin_close(&mut self, channel_id: u32, now_ms: u64) -> Result<()> {
        let slot = self
            .slots
            .get_mut(channel_id as usize)
            .ok_or_else(|| anyhow!("invalid channel_id {channel_id}"))?;
        if slot.state != ShmSlotState::Active {
            return Err(anyhow!(
                "cannot close channel {channel_id} in state {:?}",
                slot.state
            ));
        }
        slot.state = ShmSlotState::Closing { since_ms: now_ms };
        Ok(())
    }

    /// Sweep all `Closing` slots:
    /// - If `is_guest_detached(channel_id, generation)` is true, invoke `revoke_dma(slot)`.
    ///   On `Ok(())`, reset the slot to `Free`; on `Err(_)`, permanently mark it `Quarantined`
    ///   and set `dma_uncertain = true`.
    /// - Otherwise, if `closing_timeout_ms > 0` and elapsed time >= `closing_timeout_ms`,
    ///   record the channel in `ReapReport::timed_out` and set `closing_timeout_tripped = true`.
    pub fn reap_closing<D, R>(
        &mut self,
        now_ms: u64,
        mut is_guest_detached: D,
        mut revoke_dma: R,
    ) -> ReapReport
    where
        D: FnMut(u32, u32) -> bool,
        R: FnMut(&ShmSlot) -> std::result::Result<(), DmaQuarantineError>,
    {
        let mut report = ReapReport::default();
        for slot in &mut self.slots[self.first_dynamic_channel as usize..] {
            let ShmSlotState::Closing { since_ms } = slot.state else {
                continue;
            };
            if is_guest_detached(slot.channel_id, slot.generation) {
                let snapshot = *slot;
                match revoke_dma(&snapshot) {
                    Ok(()) => {
                        slot.state = ShmSlotState::Free;
                        slot.bar_offset = 0;
                        slot.gpa = 0;
                        slot.size = 0;
                        slot.peer = None;
                        slot.iommu_mapped = false;
                        report.freed.push(slot.channel_id);
                    }
                    Err(_) => {
                        slot.state = ShmSlotState::Quarantined;
                        self.dma_uncertain = true;
                        report.quarantined.push(slot.channel_id);
                    }
                }
            } else if self.closing_timeout_ms > 0
                && now_ms.saturating_sub(since_ms) >= self.closing_timeout_ms
            {
                self.closing_timeout_tripped = true;
                report.timed_out.push(slot.channel_id);
            }
        }
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shm_broker_allocate_peer_isolation_and_reap() {
        let mut broker = ShmBroker::new(4, 1, 64 * 1024 * 1024, 5000).unwrap();
        let p1 = PeerCred { pid: 100, uid: 1000 };
        let p2 = PeerCred { pid: 200, uid: 1000 };

        let (ch1, gen1) = broker
            .allocate_slot(p1, 0, 0x2_0000_0000, 4 * 1024 * 1024, true)
            .unwrap();
        assert_eq!(ch1, 1);
        assert_eq!(gen1, 1);

        // Peer isolation
        assert!(broker.verify_peer_access(ch1, p1).is_ok());
        assert!(broker.verify_peer_access(ch1, p2).is_err());

        // Overlapping BAR range rejected
        assert!(
            broker
                .allocate_slot(p2, 2 * 1024 * 1024, 0x2_0400_0000, 4 * 1024 * 1024, true)
                .is_err()
        );
        // Out-of-bounds BAR range rejected
        assert!(
            broker
                .allocate_slot(p2, 62 * 1024 * 1024, 0x2_0400_0000, 4 * 1024 * 1024, true)
                .is_err()
        );

        // Close and reap once guest detaches
        broker.begin_close(ch1, 1000).unwrap();
        let report = broker.reap_closing(2000, |_, _| false, |_| Ok(()));
        assert!(report.freed.is_empty());
        assert!(report.timed_out.is_empty());

        let report = broker.reap_closing(2500, |ch, g| ch == ch1 && g == gen1, |_| Ok(()));
        assert_eq!(report.freed, vec![ch1]);
        assert!(!broker.is_dma_uncertain());

        // Re-allocation increments generation
        let (ch1_again, gen2) = broker
            .allocate_slot(p2, 0, 0x2_0000_0000, 4 * 1024 * 1024, true)
            .unwrap();
        assert_eq!(ch1_again, 1);
        assert_eq!(gen2, 2);
    }

    #[test]
    fn test_shm_broker_closing_timeout_and_dma_quarantine() {
        let mut broker = ShmBroker::new(3, 1, 32 * 1024 * 1024, 1000).unwrap();
        let peer = PeerCred { pid: 42, uid: 0 };
        let (ch, _) = broker
            .allocate_slot(peer, 0, 0x2_0000_0000, 4 * 1024 * 1024, true)
            .unwrap();
        broker.begin_close(ch, 500).unwrap();

        // Timeout fires at t=1500
        let report = broker.reap_closing(1500, |_, _| false, |_| Ok(()));
        assert_eq!(report.timed_out, vec![ch]);
        assert!(broker.closing_timeout_tripped());

        // Guest detaches, but DMA revocation fails -> slot permanently quarantined
        let report = broker.reap_closing(
            1600,
            |_, _| true,
            |slot| {
                Err(DmaQuarantineError {
                    pt_handle: slot.channel_id,
                    reason: "iommu_unmap refused".into(),
                })
            },
        );
        assert_eq!(report.quarantined, vec![ch]);
        assert!(broker.is_dma_uncertain());
        assert_eq!(broker.slot(ch).unwrap().state, ShmSlotState::Quarantined);

        // Quarantined BAR range cannot be re-exposed to a new client
        assert!(
            broker
                .allocate_slot(peer, 0, 0x2_0000_0000, 4 * 1024 * 1024, true)
                .is_err()
        );
        // Non-overlapping BAR range still allocates channel 2
        let (ch2, _) = broker
            .allocate_slot(peer, 4 * 1024 * 1024, 0x2_0400_0000, 4 * 1024 * 1024, true)
            .unwrap();
        assert_eq!(ch2, 2);
    }
}
