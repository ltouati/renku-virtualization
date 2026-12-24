#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build an installable RenkuOS `.hpkg` for the Renku Virtualization Kit
(`renku_virtualization-<version>-1-x86_64.hpkg`).

Stages cross-compiled `vmm-cli` (and future `libvirtualization.so`) and invokes
the Haiku/RenkuOS `package create` tool.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RENKU_SYSROOT = Path(
    os.environ.get("RENKU_SYSROOT")
    or os.environ.get("HAIKU_NVMM")
    or str(KIT_ROOT.parent / "haiku-nvmm")
)

PACKAGE_INFO_TEMPLATE = """\
name\t\t\trenku_virtualization
version\t\t\t{version}-1
architecture\t\tx86_64
summary\t\t\t"Renku Virtualization Kit — Rust NVMM Virtual Machine Monitor"
description\t\t"Core NVMM hypervisor VMM, multi-vCPU SMP, Modern VirtIO 1.0 + MSI-X devices, QCOW2 thin-provisioned storage, IVSHMEM, and vmm-cli runner for RenkuOS."
packager\t\t"RenkuOS Contributors <dev@renkuos.org>"
vendor\t\t\t"RenkuOS"
licenses {{
\t"MIT"
}}
copyrights {{
\t"2026 RenkuOS Contributors"
}}
urls {{
\t"https://github.com/ltouati/renku-virtualization"
}}
provides {{
\trenku_virtualization = {version}
\tcmd:vmm_cli = {version}
\tlib:libvirtualization = {version}
}}
requires {{
\thaiku >= r1~beta5
}}
"""


def find_package_tool(renku_sysroot: Path) -> Path:
    native = shutil.which("package")
    if native:
        return Path(native)
    cross = (
        renku_sysroot
        / "generated.x86_64/objects/linux/x86_64/release/tools/package/package"
    )
    if cross.is_file():
        return cross
    sys.exit(
        f"ERROR: `package` tool not found in PATH or '{cross}'. "
        "Set RENKU_SYSROOT (or HAIKU_NVMM) or run on RenkuOS."
    )


def default_version() -> str:
    try:
        tag = subprocess.check_output(
            ["git", "describe", "--tags", "--abbrev=0", "--match", "v*.*.*"],
            cwd=KIT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if tag.startswith("v"):
            return tag[1:]
    except Exception:
        pass
    return "0.1.0"


def main() -> None:
    ap = argparse.ArgumentParser(description="Build renku_virtualization-*.hpkg for RenkuOS")
    ap.add_argument("--version", default=default_version())
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    out_hpkg = args.output or (
        KIT_ROOT / "target" / f"renku_virtualization-{args.version}-1-x86_64.hpkg"
    )
    out_hpkg.parent.mkdir(parents=True, exist_ok=True)
    pkg_tool = find_package_tool(DEFAULT_RENKU_SYSROOT)

    vmm_cli = KIT_ROOT / "target/x86_64-unknown-haiku/release/vmm-cli"
    if not vmm_cli.is_file():
        sys.exit(f"ERROR: missing required binary '{vmm_cli}'")
    libvirt = KIT_ROOT / "target/x86_64-unknown-haiku/release/libvirtualization.so"
    if not libvirt.is_file():
        sys.exit(f"ERROR: missing required shared library '{libvirt}'")

    with tempfile.TemporaryDirectory(prefix="renku-virt-hpkg-") as tmp:
        stage = Path(tmp)
        dst = stage / "bin/vmm-cli"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(vmm_cli, dst)
        dst.chmod(0o755)

        lib_dst = stage / "lib/libvirtualization.so"
        lib_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(libvirt, lib_dst)
        lib_dst.chmod(0o755)

        hdr_src = KIT_ROOT / "include/virtualization"
        hdr_dst = stage / "develop/headers/os/virtualization"
        hdr_dst.mkdir(parents=True, exist_ok=True)
        for hdr in ("virtualization_c.h", "VirtualMachine.h"):
            src = hdr_src / hdr
            if not src.is_file():
                sys.exit(f"ERROR: missing required header '{src}'")
            shutil.copy2(src, hdr_dst / hdr)
            (hdr_dst / hdr).chmod(0o644)

        (stage / ".PackageInfo").write_text(
            PACKAGE_INFO_TEMPLATE.format(version=args.version)
        )
        subprocess.run(
            [str(pkg_tool), "create", "-C", str(stage), str(out_hpkg)],
            check=True,
        )
    print(f"Built {out_hpkg}")


if __name__ == "__main__":
    main()
