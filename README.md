# Renku Virtualization Kit (`renku-virtualization`)

The core Rust **Virtualization Kit** for **RenkuOS** (`x86_64`), built on the RenkuOS NVMM kernel hypervisor (AMD SVM & Intel VMX).

## Crates

| Crate | Responsibility |
|---|---|
| `vmm` | NVMM hypervisor wrapper, multi-vCPU SMP (`INIT`/`SIPI`, `IA32_TSC_DEADLINE`, `IA32_PAT` WC, `XSAVE`/`AVX`/`AVX2`), Modern VirtIO 1.0 PCI MMIO + MSI-X (`blk`, `9p`, `net`, `balloon`, `vsock`, `fs`, `gpu`/Venus, `snd`, `cidata`), IVSHMEM PCI BAR, lock-free telemetry |
| `linux-loader` | ELF / bzImage Linux kernel loader & zero-page boot parameters |
| `qcow2` | Pure-Rust QCOW2 v2/v3 thin-provisioned virtual disk engine (64 KiB clusters, online `DISCARD`/`fstrim` tail compaction) |
| `renku-shm` | Race-safe SIMD (AVX2/SSE2) shared-memory copy, Write-Combining non-temporal streaming (`movntdq` + `sfence`), and L1-tiled snapshot copy primitives |
| `vmm-cli` | Standalone CLI runner for booting Linux kernels/disks on RenkuOS NVMM (packaged in `renku_virtualization.hpkg`) |
| `vmm-bench` | 3-tier VMM performance & stress benchmark suite |

## Consumers

- [`renku-subsystem-for-linux`](https://github.com/ltouati/renku-subsystem-for-linux) — WSL2/WSLg-style Linux subsystem for RenkuOS (`requires { renku_virtualization }`).
- [`renku-venus`](https://github.com/ltouati/renku-venus) — Reverse-Venus GPU microVM.

## Building & Testing

```bash
cargo test --workspace
cargo clippy --workspace --no-deps --all-targets -- -D warnings
```

## License

MIT — see individual source headers (`SPDX-License-Identifier: MIT`).
