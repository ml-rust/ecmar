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
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

/// Hard upper bound (16 MiB) for a single compiled native function buffer.
pub const MAX_JIT_CODE_BYTES: usize = 16 * 1024 * 1024;

/// Hard upper bound (256 MiB) for cumulative executable JIT memory across all live mappings.
pub const MAX_TOTAL_JIT_CODE_BYTES: usize = 256 * 1024 * 1024;

/// Minimum slab allocation size (64 KiB) for [`CodeArena`].
pub const MIN_SLAB_BYTES: usize = 64 * 1024;

/// Maximum slab allocation size (256 KiB) for [`CodeArena`].
pub const MAX_SLAB_BYTES: usize = 256 * 1024;

/// Functions larger than this threshold (128 KiB) bypass slabs and use dedicated mappings.
pub const OVERSIZED_FN_THRESHOLD: usize = 128 * 1024;

/// Alignment for compiled function entry points inside a [`CodeSlab`].
const CODE_ALIGN: usize = 16;

static TOTAL_JIT_CODE_BYTES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn align_up(value: usize, align: usize) -> Result<usize, String> {
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(align - rem)
            .ok_or_else(|| "JIT allocation size overflow".to_owned())
    }
}

#[cfg(unix)]
fn os_page_size() -> Result<usize, String> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions and returns the OS page size.
    let raw_page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if raw_page <= 0 {
        return Err("failed to query OS page size via sysconf".into());
    }
    Ok(raw_page as usize)
}

#[cfg(not(unix))]
fn os_page_size() -> Result<usize, String> {
    Err("executable memory mapping is only supported on Unix platforms".into())
}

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
/// Argument:
/// - `ctx`: pointer to a valid, exclusively borrowed [`JitContext`](crate::jit::JitContext).
///
/// Returns a `JIT_STATUS_*` status code.
pub type JitEntryFn = unsafe extern "C" fn(ctx: *mut crate::jit::JitContext) -> i32;

/// Shared page-aligned slab backing multiple functions inside a [`CodeArena`].
#[derive(Debug)]
struct CodeSlab {
    base: *mut u8,
    cap: usize,
    arena_bytes: Option<Arc<AtomicUsize>>,
}

// SAFETY: Every slice handed out via `ExecMem` is sealed `PROT_READ | PROT_EXEC` before
// returning, and unsealed pages are only touched by the owning `CodeArena` (`&mut self`).
unsafe impl Send for CodeSlab {}
// SAFETY: Concurrent reads/calls into sealed executable pages are safe.
unsafe impl Sync for CodeSlab {}

impl CodeSlab {
    #[cfg(unix)]
    fn new(cap: usize, arena_bytes: Option<Arc<AtomicUsize>>) -> Result<(Self, usize), String> {
        let page_size = os_page_size()?;
        let alloc_cap = align_up(cap, page_size)?;
        if alloc_cap == 0 {
            return Err("cannot allocate empty code slab".into());
        }
        reserve_total_jit_bytes(alloc_cap)?;

        // SAFETY: `alloc_cap` is non-zero and page-aligned. `PROT_READ | PROT_WRITE`
        // satisfies strict W^X (never combined with `PROT_EXEC`).
        let mapped = unsafe {
            libc::mmap(
                ptr::null_mut(),
                alloc_cap,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if mapped == libc::MAP_FAILED || mapped.is_null() {
            release_total_jit_bytes(alloc_cap);
            return Err("mmap failed to allocate writable JIT code slab".into());
        }
        Ok((
            Self {
                base: mapped.cast::<u8>(),
                cap: alloc_cap,
                arena_bytes,
            },
            page_size,
        ))
    }

    #[cfg(not(unix))]
    fn new(_cap: usize, _arena_bytes: Option<Arc<AtomicUsize>>) -> Result<(Self, usize), String> {
        Err("executable memory mapping is only supported on Unix platforms".into())
    }
}

impl Drop for CodeSlab {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.base.is_null() && self.cap > 0 {
            // SAFETY: `self.base` and `self.cap` came directly from `mmap` and are released once.
            unsafe {
                let _ = libc::munmap(self.base.cast::<libc::c_void>(), self.cap);
            }
            release_total_jit_bytes(self.cap);
            if let Some(ab) = &self.arena_bytes {
                ab.fetch_sub(self.cap, Ordering::AcqRel);
            }
        }
    }
}

#[derive(Debug)]
enum ExecMemBacking {
    Dedicated {
        ptr: *mut u8,
        len: usize,
        arena_bytes: Option<Arc<AtomicUsize>>,
    },
    Slab {
        slab: Arc<CodeSlab>,
        offset: usize,
        len: usize,
    },
}

/// Page-aligned executable memory mapping owning compiled machine code.
#[derive(Debug)]
pub struct ExecMem {
    backing: ExecMemBacking,
    param_count: usize,
}

// SAFETY: After construction finishes, the executable region referenced by `backing` is
// immutable (`PROT_READ | PROT_EXEC`).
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
        let page_size = os_page_size()?;
        let alloc_len = align_up(bytes.len(), page_size)?;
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
            backing: ExecMemBacking::Dedicated {
                ptr,
                len: alloc_len,
                arena_bytes: None,
            },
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
        match &self.backing {
            ExecMemBacking::Dedicated { ptr, .. } => *ptr,
            ExecMemBacking::Slab { slab, offset, .. } => {
                // SAFETY: `offset < slab.cap` is enforced by `CodeArena::alloc` / `alloc_batch`.
                unsafe { slab.base.add(*offset) }
            }
        }
    }

    /// Returns the length of the executable mapping in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        match &self.backing {
            ExecMemBacking::Dedicated { len, .. } | ExecMemBacking::Slab { len, .. } => *len,
        }
    }

    /// Returns the number of `i64` parameters expected by the compiled function.
    #[inline]
    pub fn param_count(&self) -> usize {
        self.param_count
    }

    /// Returns `true` when the mapping has zero length.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Invokes the compiled entry point with the supplied [`JitContext`](crate::jit::JitContext).
    pub fn call(&self, ctx: &mut crate::jit::JitContext) -> i32 {
        // SAFETY: `self` can only be constructed by the trusted Cranelift compiler with a
        // valid native `JitEntryFn` at offset 0.
        let entry: JitEntryFn =
            unsafe { std::mem::transmute::<*const u8, JitEntryFn>(self.as_ptr()) };
        // SAFETY: `ctx` is valid, aligned, and exclusively borrowed for the call duration;
        // `ctx.vm`, `ctx.regs_ptr`, and `ctx.helpers` remain valid throughout execution.
        unsafe { entry(ptr::from_mut(ctx)) }
    }

    /// Invokes the compiled entry point with the supplied raw [`JitContext`](crate::jit::JitContext) pointer.
    ///
    /// # Safety
    ///
    /// `ctx` must point to a valid, aligned `JitContext` whose `vm`, `regs_ptr`, and
    /// `helpers` remain valid throughout execution. No conflicting Rust `&JitContext`
    /// or `&mut JitContext` reference may be held across this call.
    /// Invokes the compiled entry point with a raw [`JitContext`](crate::jit::JitContext)
    /// pointer and reads `(status, out_bits, resume_pc)` on return.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn call_raw_with_out(&self, ctx: *mut crate::jit::JitContext) -> (i32, u64, u32) {
        if ctx.is_null() {
            return (crate::jit::JIT_STATUS_ERROR, 0, 0);
        }
        // SAFETY: `self` can only be constructed by the trusted Cranelift compiler with a
        // valid native `JitEntryFn` at offset 0.
        let entry: JitEntryFn =
            unsafe { std::mem::transmute::<*const u8, JitEntryFn>(self.as_ptr()) };
        // SAFETY: Caller guarantees `ctx` is valid, aligned, and has no conflicting Rust
        // borrow held across the call.
        let status = unsafe { entry(ctx) };
        // SAFETY: Execution has returned; no helper holds a borrow into `ctx`.
        let (out_bits, resume_pc) = unsafe { ((*ctx).out_bits, (*ctx).resume_pc) };
        (status, out_bits, resume_pc)
    }
}

impl Drop for ExecMem {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let ExecMemBacking::Dedicated {
            ptr,
            len,
            ref arena_bytes,
        } = self.backing
            && !ptr.is_null()
            && len > 0
        {
            // SAFETY: `ptr` and `len` came directly from `mmap` and are released once.
            unsafe {
                let _ = libc::munmap(ptr.cast::<libc::c_void>(), len);
            }
            release_total_jit_bytes(len);
            if let Some(ab) = arena_bytes {
                ab.fetch_sub(len, Ordering::AcqRel);
            }
        }
    }
}

/// One-way sealed W^X executable code arena packing compiled functions into shared slabs.
///
/// Each slab page transitions `PROT_READ | PROT_WRITE` -> `PROT_READ | PROT_EXEC` at most once
/// and is never flipped back to writable. On every seal, both `sealed_end` and `cursor`
/// advance to `new_sealed_end`.
#[derive(Debug)]
pub struct CodeArena {
    current_slab: Option<Arc<CodeSlab>>,
    cursor: usize,
    sealed_end: usize,
    page_size: usize,
    next_slab_cap: usize,
    allocated_bytes: Arc<AtomicUsize>,
    max_bytes: usize,
}

impl CodeArena {
    /// Creates a new empty [`CodeArena`] capped at `max_bytes` of backed executable memory.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            current_slab: None,
            cursor: 0,
            sealed_end: 0,
            page_size: 0,
            next_slab_cap: MIN_SLAB_BYTES,
            allocated_bytes: Arc::new(AtomicUsize::new(0)),
            max_bytes,
        }
    }

    /// Returns total live bytes currently backed by this arena (slabs plus dedicated mappings).
    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes.load(Ordering::Acquire)
    }

    /// Returns the configured maximum byte capacity for this arena.
    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Releases the active slab if no compiled [`ExecMem`] still references it,
    /// reclaiming its backing pages and arena byte budget immediately.
    pub fn release_unused_slab(&mut self) {
        if let Some(slab) = &self.current_slab
            && Arc::strong_count(slab) == 1
        {
            self.current_slab = None;
            self.cursor = 0;
            self.sealed_end = 0;
        }
        if self.allocated_bytes() == 0 {
            self.next_slab_cap = MIN_SLAB_BYTES;
        }
    }

    fn ensure_slab_for(&mut self, len: usize) -> Result<usize, String> {
        if let Some(slab) = &self.current_slab {
            let aligned = align_up(self.cursor, CODE_ALIGN)?;
            if aligned.checked_add(len).is_some_and(|end| end <= slab.cap) {
                return Ok(aligned);
            }
            // Drop the arena's handle on a full slab before checking budget so
            // any slab whose functions were already GC'd is reclaimed first.
            self.current_slab = None;
            self.cursor = 0;
            self.sealed_end = 0;
        }

        let current_bytes = self.allocated_bytes();
        if current_bytes == 0 {
            self.next_slab_cap = MIN_SLAB_BYTES;
        }
        let next_cap = self.next_slab_cap.max(len);
        if current_bytes
            .checked_add(next_cap)
            .is_none_or(|n| n > self.max_bytes)
        {
            return Err(format!(
                "arena JIT code size {current_bytes} + {next_cap} exceeds max_jit_code_bytes ({})",
                self.max_bytes
            ));
        }
        let (mut slab, page_size) = CodeSlab::new(next_cap, None)?;
        let actual_cap = slab.cap;
        if actual_cap < len {
            drop(slab);
            return Err(format!(
                "allocated JIT code slab capacity {actual_cap} is smaller than requested {len}"
            ));
        }
        if actual_cap > next_cap
            && current_bytes
                .checked_add(actual_cap)
                .is_none_or(|n| n > self.max_bytes)
        {
            drop(slab);
            return Err(format!(
                "arena JIT code size {current_bytes} + {actual_cap} exceeds max_jit_code_bytes ({})",
                self.max_bytes
            ));
        }
        self.allocated_bytes.fetch_add(actual_cap, Ordering::AcqRel);
        slab.arena_bytes = Some(Arc::clone(&self.allocated_bytes));
        self.page_size = page_size;
        self.next_slab_cap = (self.next_slab_cap.saturating_mul(2))
            .max(actual_cap)
            .min(MAX_SLAB_BYTES);
        self.current_slab = Some(Arc::new(slab));
        self.cursor = 0;
        self.sealed_end = 0;
        Ok(0)
    }

    #[cfg(unix)]
    fn seal_pending(&mut self) -> Result<(), String> {
        let Some(slab) = &self.current_slab else {
            return Ok(());
        };
        if self.cursor <= self.sealed_end {
            return Ok(());
        }
        let new_sealed_end = align_up(self.cursor, self.page_size)?;
        let seal_len = new_sealed_end - self.sealed_end;
        // SAFETY: `self.sealed_end` is within `0..=slab.cap` and page-aligned.
        let seal_ptr = unsafe { slab.base.add(self.sealed_end) };
        // SAFETY: `seal_ptr..seal_ptr+seal_len` is a live page-aligned subrange of `slab`
        // (`0..=slab.cap`). Each page transitions `PROT_READ | PROT_WRITE` ->
        // `PROT_READ | PROT_EXEC` at most once.
        let rc = unsafe {
            libc::mprotect(
                seal_ptr.cast::<libc::c_void>(),
                seal_len,
                libc::PROT_READ | libc::PROT_EXEC,
            )
        };
        if rc != 0 {
            self.current_slab = None;
            self.cursor = 0;
            self.sealed_end = 0;
            return Err("mprotect failed to seal JIT code slab pages".into());
        }
        flush_icache(seal_ptr, seal_len);
        self.sealed_end = new_sealed_end;
        self.cursor = new_sealed_end;
        if self.sealed_end >= slab.cap {
            self.current_slab = None;
            self.cursor = 0;
            self.sealed_end = 0;
        }
        Ok(())
    }

    #[cfg(not(unix))]
    fn seal_pending(&mut self) -> Result<(), String> {
        Err("executable memory mapping is only supported on Unix platforms".into())
    }

    fn alloc_dedicated(&mut self, bytes: &[u8], param_count: usize) -> Result<ExecMem, String> {
        let page_size = if self.page_size > 0 {
            self.page_size
        } else {
            let ps = os_page_size()?;
            self.page_size = ps;
            ps
        };
        let aligned_len = align_up(bytes.len(), page_size)?;
        let current_bytes = self.allocated_bytes();
        if current_bytes
            .checked_add(aligned_len)
            .is_none_or(|n| n > self.max_bytes)
        {
            return Err(format!(
                "arena JIT code size {current_bytes} + {aligned_len} exceeds max_jit_code_bytes ({})",
                self.max_bytes
            ));
        }
        let mut mem = ExecMem::from_code(bytes, param_count)?;
        self.allocated_bytes
            .fetch_add(aligned_len, Ordering::AcqRel);
        if let ExecMemBacking::Dedicated { arena_bytes, .. } = &mut mem.backing {
            *arena_bytes = Some(Arc::clone(&self.allocated_bytes));
        }
        Ok(mem)
    }

    /// Allocates a single compiled function inside the arena (or a dedicated mapping if oversized).
    pub(crate) fn alloc(&mut self, bytes: &[u8], param_count: usize) -> Result<ExecMem, String> {
        if bytes.is_empty() {
            return Err("cannot map empty JIT code buffer".into());
        }
        if bytes.len() > MAX_JIT_CODE_BYTES {
            return Err(format!(
                "JIT code size {} exceeds MAX_JIT_CODE_BYTES ({MAX_JIT_CODE_BYTES})",
                bytes.len()
            ));
        }
        if bytes.len() > OVERSIZED_FN_THRESHOLD {
            return self.alloc_dedicated(bytes, param_count);
        }

        let aligned = self.ensure_slab_for(bytes.len())?;
        let slab = self
            .current_slab
            .as_ref()
            .ok_or_else(|| "missing current JIT code slab".to_owned())?;
        // SAFETY: `aligned + bytes.len() <= slab.cap` is guaranteed by `ensure_slab_for`,
        // and `aligned >= self.sealed_end` so the target range is still RW.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), slab.base.add(aligned), bytes.len());
        }
        self.cursor = aligned + bytes.len();
        let slab_clone = Arc::clone(slab);
        self.seal_pending()?;
        Ok(ExecMem {
            backing: ExecMemBacking::Slab {
                slab: slab_clone,
                offset: aligned,
                len: bytes.len(),
            },
            param_count,
        })
    }

    /// Packs multiple compiled functions into shared slab pages and seals each slab span once.
    pub fn alloc_batch(&mut self, items: &[(&[u8], usize)]) -> Result<Vec<ExecMem>, String> {
        for (bytes, _) in items {
            if bytes.is_empty() {
                return Err("cannot map empty JIT code buffer".into());
            }
            if bytes.len() > MAX_JIT_CODE_BYTES {
                return Err(format!(
                    "JIT code size {} exceeds MAX_JIT_CODE_BYTES ({MAX_JIT_CODE_BYTES})",
                    bytes.len()
                ));
            }
        }

        let mut out: Vec<ExecMem> = Vec::with_capacity(items.len());
        let result = (|| -> Result<(), String> {
            for &(bytes, param_count) in items {
                if bytes.len() > OVERSIZED_FN_THRESHOLD {
                    let mem = self.alloc_dedicated(bytes, param_count)?;
                    out.push(mem);
                    continue;
                }
                let needs_new_slab = match &self.current_slab {
                    None => true,
                    Some(slab) => {
                        let aligned = align_up(self.cursor, CODE_ALIGN)?;
                        aligned
                            .checked_add(bytes.len())
                            .is_none_or(|end| end > slab.cap)
                    }
                };
                if needs_new_slab && self.cursor > self.sealed_end {
                    self.seal_pending()?;
                }
                let aligned = self.ensure_slab_for(bytes.len())?;
                let slab = self
                    .current_slab
                    .as_ref()
                    .ok_or_else(|| "missing current JIT code slab".to_owned())?;
                // SAFETY: `aligned + bytes.len() <= slab.cap` is guaranteed by `ensure_slab_for`,
                // and `aligned >= self.sealed_end` so the target range is still RW.
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), slab.base.add(aligned), bytes.len());
                }
                self.cursor = aligned + bytes.len();
                out.push(ExecMem {
                    backing: ExecMemBacking::Slab {
                        slab: Arc::clone(slab),
                        offset: aligned,
                        len: bytes.len(),
                    },
                    param_count,
                });
            }

            if self.cursor > self.sealed_end {
                self.seal_pending()?;
            }
            Ok(())
        })();
        if let Err(err) = result {
            drop(out);
            self.release_unused_slab();
            return Err(err);
        }
        Ok(out)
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

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// Returns a tiny native `extern "C" fn() -> i32` stub returning `val`.
    #[cfg(target_arch = "x86_64")]
    fn const_ret_stub(val: i32) -> Vec<u8> {
        let mut code = Vec::with_capacity(6);
        code.push(0xB8); // mov eax, imm32
        code.extend_from_slice(&val.to_le_bytes());
        code.push(0xC3); // ret
        code
    }

    #[cfg(target_arch = "aarch64")]
    fn const_ret_stub(val: i32) -> Vec<u8> {
        let mut code = Vec::with_capacity(8);
        // movz w0, #(val & 0xffff)
        let imm16 = (val as u32) & 0xffff;
        code.extend_from_slice(&(0x5280_0000u32 | (imm16 << 5)).to_le_bytes());
        code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes()); // ret
        code
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn arena_multi_page_one_way_sealing() -> Result<(), String> {
        if !probe_wx_support() {
            return Ok(());
        }
        let mut arena = CodeArena::new(4 * 1024 * 1024);
        let stub_a = const_ret_stub(11);
        let stub_b = const_ret_stub(22);

        let fn_a = arena.alloc(&stub_a, 0)?;
        let page_size = arena.page_size;
        let first_slab_ptr = match &fn_a.backing {
            ExecMemBacking::Slab { slab, offset, .. } => {
                assert_eq!(*offset, 0);
                slab.base
            }
            ExecMemBacking::Dedicated { .. } => {
                return Err("expected slab backing for fn_a".into());
            }
        };

        let fn_b = arena.alloc(&stub_b, 0)?;
        match &fn_b.backing {
            ExecMemBacking::Slab { slab, offset, .. } => {
                assert_eq!(slab.base, first_slab_ptr);
                assert_eq!(*offset, page_size);
            }
            ExecMemBacking::Dedicated { .. } => {
                return Err("expected slab backing for fn_b".into());
            }
        }

        // SAFETY: `stub_a` and `stub_b` are valid `extern "C" fn() -> i32` machine code stubs.
        let call_a: unsafe extern "C" fn() -> i32 = unsafe { std::mem::transmute(fn_a.as_ptr()) };
        let call_b: unsafe extern "C" fn() -> i32 = unsafe { std::mem::transmute(fn_b.as_ptr()) };
        assert_eq!(unsafe { call_a() }, 11);
        assert_eq!(unsafe { call_b() }, 22);
        Ok(())
    }

    #[test]
    fn arena_drop_reclaims_after_last_exec_mem() -> Result<(), String> {
        if !probe_wx_support() {
            return Ok(());
        }
        let mut arena = CodeArena::new(4 * 1024 * 1024);
        let fn_a = arena.alloc(&[0xC3; 16], 0)?;
        let weak = match &fn_a.backing {
            ExecMemBacking::Slab { slab, .. } => Arc::downgrade(slab),
            ExecMemBacking::Dedicated { .. } => {
                return Err("expected slab backing".into());
            }
        };
        assert_eq!(weak.strong_count(), 2);

        drop(arena);
        assert_eq!(weak.strong_count(), 1);

        drop(fn_a);
        assert!(weak.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn arena_oversized_uses_dedicated_and_preserves_slab() -> Result<(), String> {
        if !probe_wx_support() {
            return Ok(());
        }
        let mut arena = CodeArena::new(4 * 1024 * 1024);
        let small = arena.alloc(&[0xC3; 32], 0)?;
        let slab_base = match &small.backing {
            ExecMemBacking::Slab { slab, .. } => slab.base,
            ExecMemBacking::Dedicated { .. } => {
                return Err("expected slab backing".into());
            }
        };

        let big_buf = vec![0x90u8; OVERSIZED_FN_THRESHOLD + 64];
        let big = arena.alloc(&big_buf, 0)?;
        assert!(matches!(big.backing, ExecMemBacking::Dedicated { .. }));

        let small2 = arena.alloc(&[0xC3; 32], 0)?;
        match &small2.backing {
            ExecMemBacking::Slab { slab, .. } => assert_eq!(slab.base, slab_base),
            ExecMemBacking::Dedicated { .. } => {
                return Err("expected original slab to be preserved".into());
            }
        }
        Ok(())
    }

    #[test]
    fn arena_progressive_slab_sizing() -> Result<(), String> {
        if !probe_wx_support() {
            return Ok(());
        }
        let mut arena = CodeArena::new(4 * 1024 * 1024);
        let buf = vec![0x90u8; 64 * 1024];

        let m1 = arena.alloc(&buf, 0)?;
        let m2 = arena.alloc(&buf, 0)?;
        let buf_fill = vec![0x90u8; 128 * 1024];
        let m3 = arena.alloc(&buf_fill, 0)?;

        let cap = |m: &ExecMem| match &m.backing {
            ExecMemBacking::Slab { slab, .. } => slab.cap,
            ExecMemBacking::Dedicated { .. } => 0,
        };
        assert_eq!(cap(&m1), MIN_SLAB_BYTES);
        assert_eq!(cap(&m2), MIN_SLAB_BYTES * 2);
        assert_eq!(cap(&m3), MAX_SLAB_BYTES);
        Ok(())
    }

    #[test]
    fn arena_first_alloc_between_min_slab_and_oversized() -> Result<(), String> {
        if !probe_wx_support() {
            return Ok(());
        }
        let mut arena = CodeArena::new(4 * 1024 * 1024);
        let buf = vec![0x90u8; 96 * 1024];
        let mem = arena.alloc(&buf, 0)?;
        match &mem.backing {
            ExecMemBacking::Slab { slab, offset, len } => {
                assert_eq!(*offset, 0);
                assert_eq!(*len, buf.len());
                assert!(slab.cap >= buf.len());
            }
            ExecMemBacking::Dedicated { .. } => {
                return Err("expected slab backing for 96 KiB allocation".into());
            }
        }
        Ok(())
    }

    #[test]
    fn arena_budget_exhaustion_does_not_leak() -> Result<(), String> {
        if !probe_wx_support() {
            return Ok(());
        }
        let mut arena = CodeArena::new(MIN_SLAB_BYTES);
        let mem = arena.alloc(&[0xC3; 16], 0)?;
        let weak = match &mem.backing {
            ExecMemBacking::Slab { slab, .. } => Arc::downgrade(slab),
            ExecMemBacking::Dedicated { .. } => {
                return Err("expected slab backing for 16-byte allocation".into());
            }
        };
        let allocated_before_fail = arena.allocated_bytes();
        let err = arena.alloc(&vec![0x90u8; MIN_SLAB_BYTES], 0);
        assert!(err.is_err());
        assert_eq!(arena.allocated_bytes(), allocated_before_fail);
        drop(mem);
        drop(arena);
        assert!(weak.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn arena_alloc_batch_packs_into_single_page() -> Result<(), String> {
        if !probe_wx_support() {
            return Ok(());
        }
        let mut arena = CodeArena::new(4 * 1024 * 1024);
        let a = [0xC3u8; 12];
        let b = [0xC3u8; 20];
        let c = [0xC3u8; 8];
        let items: &[(&[u8], usize)] = &[(&a, 0), (&b, 1), (&c, 2)];
        let mems = arena.alloc_batch(items)?;
        assert_eq!(mems.len(), 3);
        let page_size = arena.page_size;
        let base = match &mems[0].backing {
            ExecMemBacking::Slab { slab, offset, .. } => {
                assert_eq!(*offset, 0);
                slab.base
            }
            ExecMemBacking::Dedicated { .. } => {
                return Err("expected slab backing".into());
            }
        };
        match &mems[1].backing {
            ExecMemBacking::Slab { slab, offset, .. } => {
                assert_eq!(slab.base, base);
                assert_eq!(*offset, 16);
                assert!(*offset < page_size);
            }
            ExecMemBacking::Dedicated { .. } => {
                return Err("expected slab backing".into());
            }
        }
        match &mems[2].backing {
            ExecMemBacking::Slab { slab, offset, .. } => {
                assert_eq!(slab.base, base);
                assert_eq!(*offset, 48);
                assert!(*offset < page_size);
            }
            ExecMemBacking::Dedicated { .. } => {
                return Err("expected slab backing".into());
            }
        }
        Ok(())
    }

    #[test]
    fn arena_reclaims_allocated_bytes_after_exec_mem_drop() -> Result<(), String> {
        if !probe_wx_support() {
            return Ok(());
        }
        let page_size = os_page_size()?;
        let max_bytes = MIN_SLAB_BYTES.max(page_size) * 3;
        let mut arena = CodeArena::new(max_bytes);
        let stub = const_ret_stub(1);
        let oversized = vec![0xC3u8; OVERSIZED_FN_THRESHOLD + 64];

        for _ in 0..8 {
            let slab_mem = arena.alloc(&stub, 0)?;
            assert!(arena.allocated_bytes() > 0);
            drop(slab_mem);
            arena.release_unused_slab();
            assert_eq!(
                arena.allocated_bytes(),
                0,
                "slab bytes must be reclaimed after ExecMem drop + release_unused_slab"
            );

            let ded_mem = arena.alloc(&oversized, 0)?;
            assert!(arena.allocated_bytes() >= oversized.len());
            drop(ded_mem);
            assert_eq!(
                arena.allocated_bytes(),
                0,
                "dedicated bytes must be reclaimed immediately on ExecMem drop"
            );
        }
        Ok(())
    }
}
