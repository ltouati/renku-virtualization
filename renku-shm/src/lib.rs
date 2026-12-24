// SPDX-License-Identifier: MIT
//! Shared-memory copy primitives for the Renku Virtualization Kit.
//!
//! Provides race-safe, alignment-aware copies from peer-writable shared memory
//! (avoiding Rust `&[u8]` references over concurrently mutated mappings),
//! Write-Combining (`WC`) non-temporal streaming stores (`movntdq` + `sfence`),
//! and L1-cache-tiled single-snapshot copies for dirty-range synchronization.

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_shared_avx2(src: *const u8, dst: &mut [u8], non_temporal: bool) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_store_si256, _mm256_storeu_si256, _mm256_stream_si256,
        _mm_sfence,
    };
    use std::sync::atomic::{AtomicU8, Ordering};

    let len = dst.len();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    if non_temporal {
        // `_mm256_stream_si256` requires 32-byte aligned destination pointers.
        while i < len && !(unsafe { dst_ptr.add(i) } as usize).is_multiple_of(32) {
            unsafe {
                *dst_ptr.add(i) = (*src.add(i).cast::<AtomicU8>()).load(Ordering::Relaxed);
            }
            i += 1;
        }
        while i + 128 <= len {
            unsafe {
                let v0 = _mm256_loadu_si256(src.add(i).cast::<__m256i>());
                let v1 = _mm256_loadu_si256(src.add(i + 32).cast::<__m256i>());
                let v2 = _mm256_loadu_si256(src.add(i + 64).cast::<__m256i>());
                let v3 = _mm256_loadu_si256(src.add(i + 96).cast::<__m256i>());
                _mm256_stream_si256(dst_ptr.add(i).cast::<__m256i>(), v0);
                _mm256_stream_si256(dst_ptr.add(i + 32).cast::<__m256i>(), v1);
                _mm256_stream_si256(dst_ptr.add(i + 64).cast::<__m256i>(), v2);
                _mm256_stream_si256(dst_ptr.add(i + 96).cast::<__m256i>(), v3);
            }
            i += 128;
        }
        while i + 32 <= len {
            unsafe {
                let v = _mm256_loadu_si256(src.add(i).cast::<__m256i>());
                _mm256_stream_si256(dst_ptr.add(i).cast::<__m256i>(), v);
            }
            i += 32;
        }
        _mm_sfence();
    } else {
        while i + 128 <= len {
            unsafe {
                let v0 = _mm256_loadu_si256(src.add(i).cast::<__m256i>());
                let v1 = _mm256_loadu_si256(src.add(i + 32).cast::<__m256i>());
                let v2 = _mm256_loadu_si256(src.add(i + 64).cast::<__m256i>());
                let v3 = _mm256_loadu_si256(src.add(i + 96).cast::<__m256i>());
                _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), v0);
                _mm256_storeu_si256(dst_ptr.add(i + 32).cast::<__m256i>(), v1);
                _mm256_storeu_si256(dst_ptr.add(i + 64).cast::<__m256i>(), v2);
                _mm256_storeu_si256(dst_ptr.add(i + 96).cast::<__m256i>(), v3);
            }
            i += 128;
        }
        while i + 32 <= len {
            unsafe {
                let v = _mm256_loadu_si256(src.add(i).cast::<__m256i>());
                if (dst_ptr.add(i) as usize).is_multiple_of(32) {
                    _mm256_store_si256(dst_ptr.add(i).cast::<__m256i>(), v);
                } else {
                    _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), v);
                }
            }
            i += 32;
        }
    }

    while i < len {
        unsafe {
            *dst_ptr.add(i) = (*src.add(i).cast::<AtomicU8>()).load(Ordering::Relaxed);
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn copy_shared_sse2(src: *const u8, dst: &mut [u8], non_temporal: bool) {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_sfence, _mm_storeu_si128, _mm_stream_si128,
    };
    use std::sync::atomic::{AtomicU8, Ordering};

    let len = dst.len();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    if non_temporal {
        // `_mm_stream_si128` requires 16-byte aligned destination pointers.
        while i < len && !(unsafe { dst_ptr.add(i) } as usize).is_multiple_of(16) {
            unsafe {
                *dst_ptr.add(i) = (*src.add(i).cast::<AtomicU8>()).load(Ordering::Relaxed);
            }
            i += 1;
        }
        while i + 64 <= len {
            unsafe {
                let v0 = _mm_loadu_si128(src.add(i).cast::<__m128i>());
                let v1 = _mm_loadu_si128(src.add(i + 16).cast::<__m128i>());
                let v2 = _mm_loadu_si128(src.add(i + 32).cast::<__m128i>());
                let v3 = _mm_loadu_si128(src.add(i + 48).cast::<__m128i>());
                _mm_stream_si128(dst_ptr.add(i).cast::<__m128i>(), v0);
                _mm_stream_si128(dst_ptr.add(i + 16).cast::<__m128i>(), v1);
                _mm_stream_si128(dst_ptr.add(i + 32).cast::<__m128i>(), v2);
                _mm_stream_si128(dst_ptr.add(i + 48).cast::<__m128i>(), v3);
            }
            i += 64;
        }
        while i + 16 <= len {
            unsafe {
                let v = _mm_loadu_si128(src.add(i).cast::<__m128i>());
                _mm_stream_si128(dst_ptr.add(i).cast::<__m128i>(), v);
            }
            i += 16;
        }
        _mm_sfence();
    } else {
        while i + 64 <= len {
            unsafe {
                let v0 = _mm_loadu_si128(src.add(i).cast::<__m128i>());
                let v1 = _mm_loadu_si128(src.add(i + 16).cast::<__m128i>());
                let v2 = _mm_loadu_si128(src.add(i + 32).cast::<__m128i>());
                let v3 = _mm_loadu_si128(src.add(i + 48).cast::<__m128i>());
                _mm_storeu_si128(dst_ptr.add(i).cast::<__m128i>(), v0);
                _mm_storeu_si128(dst_ptr.add(i + 16).cast::<__m128i>(), v1);
                _mm_storeu_si128(dst_ptr.add(i + 32).cast::<__m128i>(), v2);
                _mm_storeu_si128(dst_ptr.add(i + 48).cast::<__m128i>(), v3);
            }
            i += 64;
        }
        while i + 16 <= len {
            unsafe {
                let v = _mm_loadu_si128(src.add(i).cast::<__m128i>());
                _mm_storeu_si128(dst_ptr.add(i).cast::<__m128i>(), v);
            }
            i += 16;
        }
    }

    while i < len {
        unsafe {
            *dst_ptr.add(i) = (*src.add(i).cast::<AtomicU8>()).load(Ordering::Relaxed);
        }
        i += 1;
    }
}

/// Copy `dst.len()` bytes from peer-writable shared memory `src` into `dst` without creating
/// a Rust `&[u8]` reference over `src`.
///
/// # Safety
/// `src` must be valid for reads of `dst.len()` bytes for the duration of the call.
pub unsafe fn copy_shared_relaxed(src: *const u8, dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if dst.len() >= 32 {
            if std::is_x86_feature_detected!("avx2") {
                unsafe { copy_shared_avx2(src, dst, false) };
                return;
            }
            unsafe { copy_shared_sse2(src, dst, false) };
            return;
        }
    }

    use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

    let len = dst.len();
    let mut i = 0usize;
    while i < len && !(unsafe { src.add(i) } as usize).is_multiple_of(8) {
        dst[i] = unsafe { (*src.add(i).cast::<AtomicU8>()).load(Ordering::Relaxed) };
        i += 1;
    }
    while i + 32 <= len {
        let w0 = unsafe { (*src.add(i).cast::<AtomicU64>()).load(Ordering::Relaxed) };
        let w1 = unsafe { (*src.add(i + 8).cast::<AtomicU64>()).load(Ordering::Relaxed) };
        let w2 = unsafe { (*src.add(i + 16).cast::<AtomicU64>()).load(Ordering::Relaxed) };
        let w3 = unsafe { (*src.add(i + 24).cast::<AtomicU64>()).load(Ordering::Relaxed) };
        dst[i..i + 8].copy_from_slice(&w0.to_ne_bytes());
        dst[i + 8..i + 16].copy_from_slice(&w1.to_ne_bytes());
        dst[i + 16..i + 24].copy_from_slice(&w2.to_ne_bytes());
        dst[i + 24..i + 32].copy_from_slice(&w3.to_ne_bytes());
        i += 32;
    }
    while i + 8 <= len {
        let word = unsafe { (*src.add(i).cast::<AtomicU64>()).load(Ordering::Relaxed) };
        dst[i..i + 8].copy_from_slice(&word.to_ne_bytes());
        i += 8;
    }
    while i < len {
        dst[i] = unsafe { (*src.add(i).cast::<AtomicU8>()).load(Ordering::Relaxed) };
        i += 1;
    }
}

/// Copy `dst.len()` bytes from peer-writable shared memory `src` into a Write-Combining (WC)
/// destination such as an IVSHMEM PCI BAR using non-temporal streaming stores (`movntdq`)
/// followed by `sfence`, avoiding L1/L2/L3 cache pollution.
///
/// # Safety
/// `src` must be valid for reads of `dst.len()` bytes for the duration of the call.
pub unsafe fn copy_shared_to_wc(src: *const u8, dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if dst.len() >= 256 {
            if std::is_x86_feature_detected!("avx2") {
                unsafe { copy_shared_avx2(src, dst, true) };
                return;
            }
            unsafe { copy_shared_sse2(src, dst, true) };
            return;
        }
    }
    unsafe { copy_shared_relaxed(src, dst) };
}

/// Single-snapshot L1-cache-tiled copy (`src -> ref_shadow`, then `ref_shadow -> dst`) in
/// 32 KiB strips so `ref_shadow` stays L1d-resident while preserving race-free snapshot ordering.
///
/// # Safety
/// `src` must be valid for reads of `len` bytes, and `ref_shadow` / `dst` must have equal length.
pub unsafe fn snapshot_copy_tiled(src: *const u8, ref_shadow: &mut [u8], dst: &mut [u8]) {
    assert_eq!(ref_shadow.len(), dst.len());
    const TILE: usize = 32 * 1024;
    let len = dst.len();
    let mut off = 0usize;
    while off < len {
        let n = (len - off).min(TILE);
        unsafe { copy_shared_relaxed(src.add(off), &mut ref_shadow[off..off + n]) };
        dst[off..off + n].copy_from_slice(&ref_shadow[off..off + n]);
        off += n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_copy_shared_relaxed_and_wc_unaligned_and_large() {
        let src: Vec<u8> = (0..4300u32).map(|i| (i * 31 + 7) as u8).collect();
        for start in 0..33usize {
            for len in [
                0, 1, 7, 8, 15, 31, 32, 33, 64, 129, 255, 256, 257, 1025, 4097,
            ] {
                if start + len > src.len() {
                    continue;
                }
                let mut dst = vec![0u8; len];
                unsafe { copy_shared_relaxed(src.as_ptr().add(start), &mut dst) };
                assert_eq!(&dst[..], &src[start..start + len]);

                let mut wc_buf = vec![0u8; len + 33];
                let dst_off = start % 32;
                let wc_dst = &mut wc_buf[dst_off..dst_off + len];
                unsafe { copy_shared_to_wc(src.as_ptr().add(start), wc_dst) };
                assert_eq!(wc_dst, &src[start..start + len]);
            }
        }
    }

    #[test]
    fn test_snapshot_copy_tiled_multi_tile() {
        let src: Vec<u8> = (0..80_000u32).map(|i| (i.wrapping_mul(17) ^ 0xA5) as u8).collect();
        let mut ref_shadow = vec![0u8; src.len()];
        let mut dst = vec![0u8; src.len()];
        unsafe { snapshot_copy_tiled(src.as_ptr(), &mut ref_shadow, &mut dst) };
        assert_eq!(ref_shadow, src);
        assert_eq!(dst, src);
    }
}
