//! W^X executable memory allocation and safe native entry-point invocation.
//!
//! Allocations always follow strict Write-XOR-Execute (W^X):
//! 1. Reserve page-aligned anonymous memory with `PROT_READ | PROT_WRITE`.
//! 2. Copy the compiled machine code into the mapping.
//! 3. Flip permissions to `PROT_READ | PROT_EXEC` via `mprotect`.
//! 4. Invalidate instruction cache on `aarch64`.
//! 5. Release the mapping via `munmap` on [`Drop`].

#![allow(unsafe_code)]

use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Hard upper bound (16 MiB) for a single compiled native function buffer.
pub const MAX_JIT_CODE_BYTES: usize = 16 * 1024 * 1024;

/// Hard upper bound (64 MiB) for cumulative executable JIT memory across all live mappings.
pub const MAX_TOTAL_JIT_CODE_BYTES: usize = 64 * 1024 * 1024;

static TOTAL_JIT_CODE_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Probes once per process whether strict W^X executable memory (`mmap` RW -> `mprotect` RX)
/// is permitted by the OS and any active seccomp sandbox.
pub fn probe_wx_support() -> bool {
    static WX_SUPPORTED: OnceLock<bool> = OnceLock::new();
    *WX_SUPPORTED.get_or_init(probe_wx_support_uncached)
}

#[cfg(unix)]
fn probe_wx_support_uncached() -> bool {
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions and returns the OS page size.
    let raw_page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if raw_page <= 0 {
        return false;
    }
    let page_size = raw_page as usize;

    // SAFETY: `page_size` is non-zero and page-aligned. `PROT_READ | PROT_WRITE` enforces W^X.
    let mapped = unsafe {
        libc::mmap(
            ptr::null_mut(),
            page_size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if mapped == libc::MAP_FAILED || mapped.is_null() {
        return false;
    }

    // SAFETY: `mapped` is a live anonymous mapping of length `page_size`.
    let rc = unsafe { libc::mprotect(mapped, page_size, libc::PROT_READ | libc::PROT_EXEC) };
    let ok = rc == 0;

    // SAFETY: `mapped` was returned by `mmap` with length `page_size` and is released once.
    unsafe {
        let _ = libc::munmap(mapped, page_size);
    }
    ok
}

#[cfg(not(unix))]
fn probe_wx_support_uncached() -> bool {
    false
}

fn reserve_total_jit_bytes(bytes: usize) -> Result<(), String> {
    let mut current = TOTAL_JIT_CODE_BYTES.load(Ordering::Relaxed);
    loop {
        let next = current
            .checked_add(bytes)
            .filter(|&n| n <= MAX_TOTAL_JIT_CODE_BYTES)
            .ok_or_else(|| {
                format!(
                    "total JIT code size {current} + {bytes} exceeds MAX_TOTAL_JIT_CODE_BYTES ({MAX_TOTAL_JIT_CODE_BYTES})"
                )
            })?;
        match TOTAL_JIT_CODE_BYTES.compare_exchange_weak(
            current,
            next,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => return Ok(()),
            Err(actual) => current = actual,
        }
    }
}

fn release_total_jit_bytes(bytes: usize) {
    TOTAL_JIT_CODE_BYTES.fetch_sub(bytes, Ordering::AcqRel);
}

/// Raw native JIT entry-point signature produced by Cranelift.
///
/// Arguments:
/// - `regs`: pointer to `i64` parameter buffer of length `param_count`.
/// - `fuel`: pointer to remaining cooperative fuel counter.
/// - `out`: pointer receiving the return value payload (`i64`) on success.
///
/// Returns a `JIT_STATUS_*` status code.
pub type JitEntryFn = unsafe extern "C" fn(regs: *const i64, fuel: *mut u64, out: *mut i64) -> i32;

/// Page-aligned executable memory mapping owning compiled machine code.
#[derive(Debug)]
pub struct ExecMem {
    ptr: *mut u8,
    len: usize,
    param_count: usize,
}

// SAFETY: After `ExecMem::from_code` finishes, the mapping is immutable
// (`PROT_READ | PROT_EXEC`) and uniquely owned by this `ExecMem` instance.
unsafe impl Send for ExecMem {}
// SAFETY: Concurrent reads/calls into immutable executable machine code are safe
// as long as the caller supplies disjoint per-invocation `params`/`fuel`/`out` pointers.
unsafe impl Sync for ExecMem {}

impl ExecMem {
    /// Copies Cranelift-compiled machine code bytes into a fresh strict W^X executable mapping.
    ///
    /// This constructor is crate-internal so only the trusted Cranelift compiler
    /// can materialize executable [`JitEntryFn`] buffers.
    pub(crate) fn from_code(bytes: &[u8], param_count: usize) -> Result<Self, String> {
        if bytes.is_empty() {
            return Err("cannot map empty JIT code buffer".into());
        }
        if bytes.len() > MAX_JIT_CODE_BYTES {
            return Err(format!(
                "JIT code size {} exceeds MAX_JIT_CODE_BYTES ({MAX_JIT_CODE_BYTES})",
                bytes.len()
            ));
        }

        Self::from_code_platform(bytes, param_count)
    }

    #[cfg(unix)]
    fn from_code_platform(bytes: &[u8], param_count: usize) -> Result<Self, String> {
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions and returns the OS page size.
        let raw_page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if raw_page <= 0 {
            return Err("failed to query OS page size via sysconf".into());
        }
        let page_size = raw_page as usize;
        let rem = bytes.len() % page_size;
        let alloc_len = if rem == 0 {
            bytes.len()
        } else {
            bytes
                .len()
                .checked_add(page_size - rem)
                .ok_or_else(|| "JIT allocation size overflow".to_owned())?
        };
        if alloc_len > MAX_JIT_CODE_BYTES {
            return Err(format!(
                "page-aligned JIT code size {alloc_len} exceeds MAX_JIT_CODE_BYTES ({MAX_JIT_CODE_BYTES})"
            ));
        }

        reserve_total_jit_bytes(alloc_len)?;

        // SAFETY: `alloc_len` is non-zero and page-aligned. `PROT_READ | PROT_WRITE`
        // satisfies strict W^X (never combined with `PROT_EXEC`).
        let mapped = unsafe {
            libc::mmap(
                ptr::null_mut(),
                alloc_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if mapped == libc::MAP_FAILED || mapped.is_null() {
            release_total_jit_bytes(alloc_len);
            return Err("mmap failed to allocate writable JIT memory".into());
        }
        let ptr = mapped.cast::<u8>();

        // SAFETY: `ptr` points to a valid writable mapping of size `alloc_len >= bytes.len()`,
        // and does not overlap with `bytes`.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        }

        // SAFETY: Transitioning the mapping from RW to RX enforces strict W^X before execution.
        let rc = unsafe { libc::mprotect(mapped, alloc_len, libc::PROT_READ | libc::PROT_EXEC) };
        if rc != 0 {
            // SAFETY: `mapped` was returned by `mmap` with length `alloc_len` and is not yet dropped.
            unsafe {
                let _ = libc::munmap(mapped, alloc_len);
            }
            release_total_jit_bytes(alloc_len);
            return Err("mprotect failed to mark JIT memory executable".into());
        }

        flush_icache(ptr, bytes.len());
        Ok(Self {
            ptr,
            len: alloc_len,
            param_count,
        })
    }

    #[cfg(not(unix))]
    fn from_code_platform(_bytes: &[u8], _param_count: usize) -> Result<Self, String> {
        Err("executable memory mapping is only supported on Unix platforms".into())
    }

    /// Returns the base address of the executable mapping.
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    /// Returns the page-aligned length of the executable mapping in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns the number of `i64` parameters expected by the compiled function.
    #[inline]
    pub fn param_count(&self) -> usize {
        self.param_count
    }

    /// Returns `true` when the mapping has zero length.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Invokes the compiled entry point after checking `params.len() >= param_count`.
    ///
    /// Returns `None` if fewer parameters than expected were provided.
    pub fn call(&self, params: &[i64], fuel: &mut u64, out: &mut i64) -> Option<i32> {
        if params.len() < self.param_count {
            return None;
        }
        // SAFETY: `self` can only be constructed by the trusted Cranelift compiler with a
        // valid native `JitEntryFn` at offset 0.
        let entry: JitEntryFn = unsafe { std::mem::transmute::<*const u8, JitEntryFn>(self.ptr) };
        // SAFETY: `params` has at least `self.param_count` initialized `i64` values, and
        // `fuel`/`out` are valid, aligned, and non-aliasing pointers.
        Some(unsafe { entry(params.as_ptr(), ptr::from_mut(fuel), ptr::from_mut(out)) })
    }
}

impl Drop for ExecMem {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.ptr.is_null() && self.len > 0 {
            // SAFETY: `self.ptr` and `self.len` came directly from `mmap` and are released once.
            unsafe {
                let _ = libc::munmap(self.ptr.cast::<libc::c_void>(), self.len);
            }
            release_total_jit_bytes(self.len);
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn flush_icache(ptr: *mut u8, len: usize) {
    unsafe extern "C" {
        fn sys_icache_invalidate(start: *mut libc::c_void, len: usize);
    }
    // SAFETY: `ptr..ptr+len` is a valid mapped region inside the process address space.
    unsafe {
        sys_icache_invalidate(ptr.cast::<libc::c_void>(), len);
    }
}

#[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
fn flush_icache(ptr: *mut u8, len: usize) {
    unsafe extern "C" {
        fn __clear_cache(beg: *mut libc::c_void, end: *mut libc::c_void);
    }
    // SAFETY: `ptr..ptr+len` is a valid mapped region inside the process address space.
    unsafe {
        __clear_cache(
            ptr.cast::<libc::c_void>(),
            ptr.add(len).cast::<libc::c_void>(),
        );
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn flush_icache(_ptr: *mut u8, _len: usize) {}
