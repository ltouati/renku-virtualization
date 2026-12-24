// SPDX-License-Identifier: MIT

use crate::system::backend::HypervisorBackend;
use crate::system::nvmm::sys::NVMM_IOMMU_NONE;
use anyhow::{Result, anyhow};
use std::fmt;

/// Host or guest PCI Bus/Device/Function address.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PciBdf {
    pub segment: u16,
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
}

impl PciBdf {
    /// Create a validated PCI BDF (`dev < 32`, `func < 8`).
    pub fn new(segment: u16, bus: u8, dev: u8, func: u8) -> Result<Self> {
        if dev >= 32 || func >= 8 {
            return Err(anyhow!(
                "invalid PCI BDF {:04x}:{:02x}:{:02x}.{} (dev must be < 32, func < 8)",
                segment,
                bus,
                dev,
                func
            ));
        }
        Ok(Self {
            segment,
            bus,
            dev,
            func,
        })
    }

    /// Parse `"BB:DD.F"` or `"SSSS:BB:DD.F"` hexadecimal PCI BDF strings.
    pub fn parse(input: &str) -> Result<Self> {
        let s = input.trim();
        let (seg_str, rest) = match s.matches(':').count() {
            1 => ("0", s),
            2 => s
                .split_once(':')
                .ok_or_else(|| anyhow!("invalid PCI BDF '{input}'"))?,
            _ => return Err(anyhow!("invalid PCI BDF '{input}' (expected [SSSS:]BB:DD.F)")),
        };
        let (bus_str, dev_func) = rest
            .split_once(':')
            .ok_or_else(|| anyhow!("invalid PCI BDF '{input}'"))?;
        let (dev_str, func_str) = dev_func
            .split_once('.')
            .ok_or_else(|| anyhow!("invalid PCI BDF '{input}'"))?;

        let segment = u16::from_str_radix(seg_str, 16)
            .map_err(|_| anyhow!("invalid PCI segment in '{input}'"))?;
        let bus = u8::from_str_radix(bus_str, 16)
            .map_err(|_| anyhow!("invalid PCI bus in '{input}'"))?;
        let dev = u8::from_str_radix(dev_str, 16)
            .map_err(|_| anyhow!("invalid PCI device in '{input}'"))?;
        let func = u8::from_str_radix(func_str, 16)
            .map_err(|_| anyhow!("invalid PCI function in '{input}'"))?;
        Self::new(segment, bus, dev, func)
    }
}

impl fmt::Display for PciBdf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04x}:{:02x}:{:02x}.{}",
            self.segment, self.bus, self.dev, self.func
        )
    }
}

/// Summary of a discovered host PCIe function.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostPciFunction {
    pub bdf: PciBdf,
    pub vendor_id: u16,
    pub device_id: u16,
    pub base_class: u8,
    pub sub_class: u8,
}

/// Supported GPU vendor profiles for passthrough discovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuVendorProfile {
    None,
    Intel,
    Amd,
    Nvidia,
}

impl GpuVendorProfile {
    #[must_use]
    pub const fn as_str(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Intel => Some("intel"),
            Self::Amd => Some("amd"),
            Self::Nvidia => Some("nvidia"),
        }
    }
}

/// Result of single-GPU or hybrid iGPU + dGPU selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridGpuSelection {
    pub primary_profile: GpuVendorProfile,
    pub primary: HostPciFunction,
    pub dgpu_profile: GpuVendorProfile,
    pub dgpu: Option<HostPciFunction>,
}

fn id_valid(id: u16) -> bool {
    id != 0 && id != u16::MAX
}

/// Accumulates observed host PCI functions and selects passthrough candidates
/// plus companion HDMI/DP audio functions.
#[derive(Debug, Default, Clone)]
pub struct HostPciProbeState {
    pub displays: Vec<HostPciFunction>,
    pub hda: Vec<HostPciFunction>,
    pub intel_host_id: u16,
    pub intel_lpc_id: u16,
}

impl HostPciProbeState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe(&mut self, func: HostPciFunction) {
        if func.base_class == 0x03 {
            self.displays.push(func);
            return;
        }
        if func.base_class == 0x04
            && func.sub_class == 0x03
            && func.bdf.segment == 0
            && id_valid(func.device_id)
        {
            let is_intel_hdmi = func.vendor_id == 0x8086
                && func.bdf.bus == 0
                && func.bdf.dev == 3
                && func.bdf.func == 0;
            let is_discrete_hdmi =
                (func.vendor_id == 0x1002 || func.vendor_id == 0x10DE) && func.bdf.func == 1;
            if is_intel_hdmi || is_discrete_hdmi {
                self.hda.push(func);
            }
            return;
        }
        if func.vendor_id == 0x8086
            && func.base_class == 0x06
            && func.bdf.segment == 0
            && func.bdf.bus == 0
            && func.bdf.func == 0
            && id_valid(func.device_id)
        {
            if func.bdf.dev == 0 && func.sub_class == 0 {
                self.intel_host_id = func.device_id;
            } else if func.bdf.dev == 0x1F && func.sub_class == 1 {
                self.intel_lpc_id = func.device_id;
            }
        }
    }

    #[must_use]
    pub fn classify_gpu(&self, gpu: &HostPciFunction) -> GpuVendorProfile {
        if gpu.bdf.segment != 0
            || gpu.bdf.dev >= 32
            || gpu.bdf.func >= 8
            || !id_valid(gpu.device_id)
            || (gpu.sub_class != 0 && gpu.sub_class != 2 && gpu.sub_class != 0x80)
        {
            return GpuVendorProfile::None;
        }
        match gpu.vendor_id {
            0x8086 => {
                if gpu.bdf.bus == 0
                    && gpu.bdf.dev == 2
                    && gpu.bdf.func == 0
                    && self.intel_host_id != 0
                    && self.intel_lpc_id != 0
                {
                    GpuVendorProfile::Intel
                } else {
                    GpuVendorProfile::None
                }
            }
            0x1002 => GpuVendorProfile::Amd,
            0x10DE => GpuVendorProfile::Nvidia,
            _ => GpuVendorProfile::None,
        }
    }

    /// Select a single unambiguous GPU or a hybrid iGPU + dGPU pair.
    #[must_use]
    pub fn select_hybrid(&self) -> Option<HybridGpuSelection> {
        if self.displays.len() == 1 {
            let primary = self.displays[0];
            let profile = self.classify_gpu(&primary);
            if profile == GpuVendorProfile::None {
                return None;
            }
            return Some(HybridGpuSelection {
                primary_profile: profile,
                primary,
                dgpu_profile: GpuVendorProfile::None,
                dgpu: None,
            });
        }
        if self.displays.len() != 2 {
            return None;
        }
        let g0 = self.displays[0];
        let g1 = self.displays[1];
        let p0 = self.classify_gpu(&g0);
        let p1 = self.classify_gpu(&g1);
        if p0 == GpuVendorProfile::None || p1 == GpuVendorProfile::None {
            return None;
        }

        // Case 1: Intel IGD + discrete AMD/NVIDIA dGPU
        if p0 == GpuVendorProfile::Intel
            && matches!(p1, GpuVendorProfile::Amd | GpuVendorProfile::Nvidia)
        {
            return Some(HybridGpuSelection {
                primary_profile: p0,
                primary: g0,
                dgpu_profile: p1,
                dgpu: Some(g1),
            });
        }
        if p1 == GpuVendorProfile::Intel
            && matches!(p0, GpuVendorProfile::Amd | GpuVendorProfile::Nvidia)
        {
            return Some(HybridGpuSelection {
                primary_profile: p1,
                primary: g1,
                dgpu_profile: p0,
                dgpu: Some(g0),
            });
        }

        // Case 2: AMD APU iGPU + discrete AMD/NVIDIA dGPU
        let g0_igpu =
            p0 == GpuVendorProfile::Amd && g0.sub_class != 2 && (g0.bdf.bus == 0 || g1.sub_class == 2);
        let g1_igpu =
            p1 == GpuVendorProfile::Amd && g1.sub_class != 2 && (g1.bdf.bus == 0 || g0.sub_class == 2);
        if g0_igpu
            && (p1 == GpuVendorProfile::Nvidia
                || (p1 == GpuVendorProfile::Amd && g1.bdf.bus != g0.bdf.bus))
        {
            return Some(HybridGpuSelection {
                primary_profile: p0,
                primary: g0,
                dgpu_profile: p1,
                dgpu: Some(g1),
            });
        }
        if g1_igpu
            && (p0 == GpuVendorProfile::Nvidia
                || (p0 == GpuVendorProfile::Amd && g0.bdf.bus != g1.bdf.bus))
        {
            return Some(HybridGpuSelection {
                primary_profile: p1,
                primary: g1,
                dgpu_profile: p0,
                dgpu: Some(g0),
            });
        }
        None
    }

    /// Find the companion HDMI/DP HDA function for a given GPU.
    #[must_use]
    pub fn find_companion_audio(
        &self,
        gpu: &HostPciFunction,
        profile: GpuVendorProfile,
    ) -> Option<HostPciFunction> {
        if profile == GpuVendorProfile::None {
            return None;
        }
        self.hda.iter().copied().find(|hda| {
            if hda.bdf.segment != gpu.bdf.segment || hda.vendor_id != gpu.vendor_id {
                return false;
            }
            if profile == GpuVendorProfile::Intel {
                hda.bdf.bus == 0 && hda.bdf.dev == 3 && hda.bdf.func == 0
            } else {
                hda.bdf.bus == gpu.bdf.bus && hda.bdf.dev == gpu.bdf.dev && hda.bdf.func == 1
            }
        })
    }
}

/// Fail-closed passthrough eligibility check: requires an active host IOMMU
/// (Intel VT-d or AMD-Vi) and kernel `nvmm_pci_check` approval.
pub fn check_passthrough_eligibility<B: HypervisorBackend>(
    backend: &B,
    bdf: PciBdf,
) -> Result<()> {
    let kind = backend.iommu_capability()?;
    if kind == NVMM_IOMMU_NONE {
        return Err(anyhow!(
            "host IOMMU unavailable (NVMM_IOMMU_NONE); refusing PCIe passthrough"
        ));
    }
    backend.pci_check(bdf.segment, bdf.bus, bdf.dev, bdf.func)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::backend::MockBackend;
    use crate::system::nvmm::sys::{NVMM_IOMMU_AMD_VI, NVMM_IOMMU_NONE};

    #[test]
    fn test_pci_bdf_parse_valid_and_invalid() {
        assert_eq!(
            PciBdf::parse("01:00.0").unwrap(),
            PciBdf {
                segment: 0,
                bus: 1,
                dev: 0,
                func: 0
            }
        );
        assert_eq!(
            PciBdf::parse("0000:00:1f.3").unwrap(),
            PciBdf {
                segment: 0,
                bus: 0,
                dev: 0x1F,
                func: 3
            }
        );
        assert!(PciBdf::parse("00:20.0").is_err()); // dev >= 32
        assert!(PciBdf::parse("00:02.8").is_err()); // func >= 8
        assert!(PciBdf::parse("bad").is_err());
    }

    #[test]
    fn test_hybrid_intel_plus_nvidia_and_companion_audio() {
        let mut probe = HostPciProbeState::new();
        probe.observe(HostPciFunction {
            bdf: PciBdf::new(0, 0, 0, 0).unwrap(),
            vendor_id: 0x8086,
            device_id: 0x0C04,
            base_class: 0x06,
            sub_class: 0x00,
        });
        probe.observe(HostPciFunction {
            bdf: PciBdf::new(0, 0, 0x1F, 0).unwrap(),
            vendor_id: 0x8086,
            device_id: 0x8C49,
            base_class: 0x06,
            sub_class: 0x01,
        });
        probe.observe(HostPciFunction {
            bdf: PciBdf::new(0, 0, 2, 0).unwrap(),
            vendor_id: 0x8086,
            device_id: 0x0416,
            base_class: 0x03,
            sub_class: 0x00,
        });
        probe.observe(HostPciFunction {
            bdf: PciBdf::new(0, 0, 3, 0).unwrap(),
            vendor_id: 0x8086,
            device_id: 0x0C0C,
            base_class: 0x04,
            sub_class: 0x03,
        });
        probe.observe(HostPciFunction {
            bdf: PciBdf::new(0, 1, 0, 0).unwrap(),
            vendor_id: 0x10DE,
            device_id: 0x2582,
            base_class: 0x03,
            sub_class: 0x00,
        });
        probe.observe(HostPciFunction {
            bdf: PciBdf::new(0, 1, 0, 1).unwrap(),
            vendor_id: 0x10DE,
            device_id: 0x2291,
            base_class: 0x04,
            sub_class: 0x03,
        });

        let sel = probe.select_hybrid().expect("expected hybrid selection");
        assert_eq!(sel.primary_profile, GpuVendorProfile::Intel);
        assert_eq!(sel.dgpu_profile, GpuVendorProfile::Nvidia);
        let dgpu = sel.dgpu.expect("expected dGPU");
        let intel_hda = probe
            .find_companion_audio(&sel.primary, sel.primary_profile)
            .expect("expected Intel HDA");
        assert_eq!(intel_hda.bdf.dev, 3);
        let nv_hda = probe
            .find_companion_audio(&dgpu, sel.dgpu_profile)
            .expect("expected NVIDIA HDA");
        assert_eq!(nv_hda.bdf, PciBdf::new(0, 1, 0, 1).unwrap());
    }

    #[test]
    fn test_passthrough_eligibility_fails_closed_without_iommu() {
        let backend = MockBackend::new();
        backend.mock_iommu_info.lock().unwrap().available = NVMM_IOMMU_NONE;
        let bdf = PciBdf::new(0, 1, 0, 0).unwrap();
        assert!(check_passthrough_eligibility(&backend, bdf).is_err());

        backend.mock_iommu_info.lock().unwrap().available = NVMM_IOMMU_AMD_VI;
        assert!(check_passthrough_eligibility(&backend, bdf).is_ok());
    }
}
