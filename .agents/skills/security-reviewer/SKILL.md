---
name: security-reviewer
description: >-
  Defensive security auditor persona for RenkuOS Rust subsystems and their
  native C/C++ Haiku FFI shims (GPUI, desktop shell, Deskbar, Mission Control,
  Spotlight, QuickLook, virtualization, IPC, plugins, and packaging). Use when
  performing a pre-commit security review, vulnerability audit, or threat-model
  check, or when invoking /security-reviewer.
---

# Security Reviewer (RenkuOS Rust Subsystems)

This skill guides a thorough, source-verified **defensive security audit** of **RenkuOS Rust subsystems** (`renku-gpui`, `RenkuShell`, `RenkuDeskbar`, `RenkuMissionControl`, `RenkuSpotLight`, `RenkuQuickLook`, `renku-virtualization`, and their native C/C++ `libbe.so`, Vulkan/Venus, or NVMM shims). Every finding must be verified directly in source code and include root cause, conceptual security impact, and concrete defensive remediation (never exploit payloads).

## Trust Boundaries to Evaluate

1. **Rust ↔ C/C++ FFI & Shared Memory (`cpp/`, `ffi`, `unsafe`, `#[repr(C)]`)**: Pointer validity, lifetime/drop order, alignment, integer overflows in buffer sizes/strides/dimensions, uninitialized reads, UAF/double-free, and `libbe.so` thread-safety invariants.
2. **Local Peers, IPC & Sockets (`BMessage`, `BMessenger`, Unix sockets, SDK plugins)**: Unvalidated message fields/sizes, unbounded queues/channels (OOM DoS), socket permissions (`0600`), **never trusting `BMessage::ReturnAddress().Team()` for sender authentication** (caller-controlled `replyTo`), and synchronous IPC reply stalls.
3. **Filesystem, Settings, Launch Overrides & Symlinks**: Path traversal (`..`), locale/filename injection, symlink/TOCTOU races on read/write/unlink (`O_NOFOLLOW | O_NONBLOCK`, `O_CREAT | O_EXCL | O_NOFOLLOW`, `0600`/`0700` permissions), unbounded file reads, and `/tmp` races.
4. **Untrusted Content, Media, Archives & Subprocesses**: Malformed images, SVGs, PDFs, fonts, JSON/catkeys, plugin output, BiDi/control-character UI spoofing, shell/argument injection (no `sh -c` interpolation, pass `--` terminators, verify binary paths without following untrusted symlinks), and credential/PII leakage in logs.
5. **Guest / Device / GPU Boundaries (Virtualization & Venus/Vulkan)**: Guest-controlled descriptors, GPA/HVA bounds and overflow checks, VirtIO/NVMM/Venus ring framing, FD ownership (`OwnedFd`, `O_CLOEXEC`), and resource caps against guest-triggered host OOM or hangs.

## Audit Workflow

### 1. Gather Scope
- Inspect `git status` and `git diff` (or the target module/crate) and sweep touched `.rs`, `.c`, `.cpp`, `.h`, and `.sh` files for: `unsafe`, `extern "C"`, `transmute`, `from_raw_parts`, `Command::new`, `OpenOptions`, `remove_file`, `rename`, `symlink`, `BMessage`, `BMessenger`, `ReturnAddress`, `BEntry`, `memcpy`, `strcpy`, `sprintf`, `unwrap()`, `as u32`/`as usize`, and unbounded `Vec`/`read_to_end`.

### 2. Defensive Security Checklist
- **Memory & FFI Safety**: Every `unsafe` block minimized and justified with `// SAFETY:`; pure modules/UI binaries keep `#![forbid(unsafe_code)]`; `#[repr(C)]` layouts locked with compile-time `size_of`/`offset_of` assertions; all external dimensions/lengths use `checked_*`/`saturating_*` arithmetic and hard caps before allocation.
- **Filesystem & Symlink Hygiene**: Bounded `O_NOFOLLOW | O_NONBLOCK` reads; atomic `O_CREAT | O_EXCL | O_NOFOLLOW` (`0600`) writes; fail-closed parent directory checks (`symlink_metadata` + `O_NOFOLLOW`); reject `..`, NUL bytes, relative paths, and missing filenames; never store lock/PID files or sockets in world-writable `/tmp`.
- **IPC, Concurrency & DoS Resistance**: Bounded channels (`mpsc::sync_channel`) and coalesced/capped IPC queues; bounded IPC timeouts (`send_reply_bounded`) on every `B_SKIP_MESSAGE` handler; `OwnedFd` instead of raw `AtomicI32` FDs on teardown; no `Mutex` held across blocking I/O or `BWindow::LockLooper()`.
- **Subprocess, Plugin & Content Safety**: Never interpolate untrusted inputs into shells; validate executable paths (`IsFile()`, non-traversing `BEntry`); cap plugin stdout/stderr/timeouts; sanitize BiDi overrides (`U+202A..U+202E`, `U+2066..U+2069`) and control chars in displayed names/titles; redact secrets/clipboard/tokens from logs.
- **Packaging & CI Hygiene**: Validate `VERSION` inputs, embed `SPDX-License-Identifier`, check `R_X86_64_TPOFF == 0`, and never weaken security checks to silence tests or lints.

### 3. Verify & Report
1. **Direct Source Verification**: Confirm every finding directly in source with exact file paths and line ranges.
2. **Output Structure**:
   - **Executive Summary**: Scope, trust boundaries reviewed, and severity counts (**Critical / High / Medium / Low-Info**).
   - **Findings Ordered by Severity**: Each with clickable `file://` links to exact lines, root cause, conceptual security impact, and minimal defensive fix.
   - **Strong Existing Defenses**: Verified controls already upholding security invariants.
   - **Prioritized Remediation Plan**: **P0** (must fix before commit) and **P1** (follow-up hardening).
