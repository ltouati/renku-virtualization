# RenkuOS Rust Crate Agent Instructions

## Mandatory Pre-Commit Review Gate

Before creating **any** commit or opening a pull request in this repository, you **MUST** run both review skills on your diff:

1. **`/strict-code-reviewer`** (`.agents/skills/strict-code-reviewer/SKILL.md`) — audit correctness, C/C++ FFI & ABI safety, concurrency/ownership/channel discipline, hot-path efficiency, DRY/KISS/SOLID architecture, and idiomatic Rust patterns.
2. **`/security-reviewer`** (`.agents/skills/security-reviewer/SKILL.md`) — audit trust boundaries, IPC/socket framing, symlink/TOCTOU path confinement, command/argument injection, integer overflows, memory/FFI soundness, and DoS resistance.

Do **not** commit with unresolved **Critical**, **High**, or **Medium** findings. Fix every verified issue (adding focused regression tests whenever feasible) and re-verify before committing.

## Engineering & Safety Standards

- **TDD & Hypothesis-Driven Debugging:** Follow strict Red-Green-Refactor for new features and behavior changes. For bugs or regressions, formulate a concrete hypothesis, demonstrate it with a failing test first, and then apply the minimal fix.
- **Clean Architecture (DRY, KISS & SOLID):** Keep changes small, cohesive, and well-scoped. Avoid unrelated refactors or formatting churn.
- **Ownership & Channels Over Shared Cells:** Prefer exclusive ownership (`&mut self`, single-owner loops) and bounded channels (`mpsc::sync_channel`) over shared mutable cells (`Arc<Mutex<T>>`, `Arc<RwLock<T>>`, `Rc<RefCell<T>>`).
- **Unsafe & FFI Discipline:**
  - Preserve `#![forbid(unsafe_code)]` on all pure Rust modules and UI binaries.
  - Every `unsafe` block must be minimal and carry a `// SAFETY:` comment; every `unsafe fn` must include a `# Safety` doc section.
  - Lock every `#[repr(C)]` FFI struct with compile-time `size_of` and `offset_of` assertions matching the C/C++ side.
  - Respect RenkuOS/Haiku `libbe.so` invariants (never pass `-fno-rtti`, use `BMessenger` across threads rather than raw `BWindow*`/`BView*`, and keep `R_X86_64_TPOFF` relocations at zero for `x86_64-unknown-haiku` binaries).
- **Verification Before Commit:**
  - Run host unit tests (`cargo test --target x86_64-unknown-linux-gnu`) and Clippy (`cargo clippy --all-targets -- -D warnings`).
  - Verify cross-compilation for `x86_64-unknown-haiku` (and `.hpkg` packaging if applicable) whenever platform, FFI, or packaging files change.
  - Never claim a change works merely because it compiles; clearly separate verified runtime tests from compile-only checks.

## Licensing & Commits

- New source and script files must include an `SPDX-License-Identifier: MIT` header.
- Every commit must include a `Signed-off-by:` trailer (`git commit -s`), an imperative `subsystem: summary` subject under 72 characters, and `Assisted-by: <tool-or-model>` when machine assistance substantially contributed.
