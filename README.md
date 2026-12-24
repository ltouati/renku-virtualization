# Renku Virtualization Kit (`renku-virtualization`)

The core Rust & C/C++ **Virtualization Kit** for **RenkuOS** (`x86_64`), built on the RenkuOS NVMM kernel hypervisor (AMD SVM & Intel VMX).

## Crates & Artifacts

| Component | Responsibility |
|---|---|
| `vmm` | NVMM hypervisor wrapper (including PCIe passthrough, IOMMU, FLR, KDL-FB), multi-vCPU SMP (`INIT`/`SIPI`, `IA32_TSC_DEADLINE`, `IA32_PAT` WC, `XSAVE`/`AVX`/`AVX2`), Modern VirtIO 1.0 PCI MMIO + MSI-X (`blk`, `9p`, `net`, `balloon`, `vsock`, `fs`, `gpu`/Venus, `snd`, `cidata`), `PciPassthroughDevice`, `host_pci`, `shm_broker`, `IvshmemPciDevice`, `VcpuPauseController`, `GuestHeartbeatWatchdog` |
| `virtualization-ffi` | Panic-safe C ABI shared library (`libvirtualization.so`) + `<virtualization/virtualization_c.h>` & native RenkuOS/Haiku C++17 Kit header `<virtualization/VirtualMachine.h>` (`BVMConfig`, `BVirtualMachine`, `BVMPciPassthrough`, `BMessenger` events) |
| `linux-loader` | ELF / bzImage Linux kernel loader & zero-page boot parameters |
| `qcow2` | Pure-Rust QCOW2 v2/v3 thin-provisioned virtual disk engine (64 KiB clusters, online `DISCARD`/`fstrim` tail compaction) |
| `renku-shm` | Race-safe SIMD (AVX2/SSE2) shared-memory copy, Write-Combining non-temporal streaming (`movntdq` + `sfence`), and L1-tiled snapshot copy primitives |
| `vmm-cli` | Standalone CLI runner for booting Linux kernels/disks on RenkuOS NVMM |
| `vmm-bench` | 3-tier VMM performance & stress benchmark suite |

## Consumers

- [`renku-subsystem-for-linux`](https://github.com/ltouati/renku-subsystem-for-linux) — WSL2/WSLg-style Linux subsystem for RenkuOS (`requires { renku_virtualization }`).
- [`renku-venus`](https://github.com/ltouati/renku-venus) — Reverse-Venus GPU microVM (`gpu_microvm_rs`).

## Native RenkuOS C++17 Kit Example

Installed by `renku_virtualization.hpkg` into `/boot/system/lib/libvirtualization.so` and `/boot/system/develop/headers/os/virtualization/`:

```cpp
#include <virtualization/VirtualMachine.h>

BVirtualization::BVMConfig cfg;
cfg.SetKernel("/boot/system/data/linux/bzImage");
cfg.SetInitrd("/boot/system/data/linux/initramfs.cpio.gz");
cfg.SetMemoryMiB(1024);
cfg.SetCpus(2);

BVirtualization::BVirtualMachine vm(cfg);
if (vm.InitCheck() == B_OK) {
    vm.Start();
}
```

Link with `-lvirtualization -lbe` (never pass `-fno-rtti` when linking `libbe.so`).

## Building & Testing

```bash
cargo test --workspace
cargo clippy -p renku-shm -p qcow2 -p vmm -p vmm-cli -p virtualization-ffi --no-deps --all-targets -- -D warnings
```

## License

MIT — see individual source headers (`SPDX-License-Identifier: MIT`).
