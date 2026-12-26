//! OS thread stack bound detection and native stack guard computation.

#![allow(unsafe_code)]

/// Minimum plausible OS thread stack size accepted by sanity checks.
const MIN_VALID_STACK_BYTES: usize = 64 * 1024;

/// Minimum headroom reserved above the OS stack floor on stacks >= 512 KiB.
///
/// Large enough for Rust error unwinding, `RangeError` allocation, and a single
/// frame of heavy builtin/parser/regexp/eval/JIT recursion.
const MIN_STANDARD_HEADROOM_BYTES: usize = 192 * 1024;

/// Default native stack budget available to the recursive-descent parser.
///
/// Kept conservative in release builds so parsing on small embedder threads
/// trips a catchable error instead of overflowing the OS stack; debug builds
/// have much larger Rust stack frames.
#[cfg(not(debug_assertions))]
const PARSER_NATIVE_STACK_BUDGET: usize = 512 * 1024;
#[cfg(debug_assertions)]
const PARSER_NATIVE_STACK_BUDGET: usize = 8 * 1024 * 1024;

/// Samples the current native stack pointer using a non-inlined stack probe.
#[inline(never)]
pub(crate) fn current_stack_ptr() -> usize {
    let probe = 0u8;
    std::hint::black_box(&raw const probe) as usize
}

/// Computes the reserved headroom above a stack floor for unwinding, error
/// allocation, and a single frame of Rust/C/JIT/parser/regexp recursion.
#[inline]
fn stack_headroom(stack_size: usize) -> usize {
    let scaled = (stack_size / 4).clamp(MIN_VALID_STACK_BYTES, MIN_STANDARD_HEADROOM_BYTES);
    if stack_size >= 512 * 1024 {
        scaled.max(MIN_STANDARD_HEADROOM_BYTES)
    } else {
        scaled
    }
}

/// Validates OS-reported stack bounds against the live stack pointer.
#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    windows
))]
#[inline]
fn validate_stack_bounds(low: usize, stack_size: usize) -> Option<(usize, usize)> {
    if low == 0 || stack_size < MIN_VALID_STACK_BYTES {
        return None;
    }
    let high = low.checked_add(stack_size)?;
    let sp = current_stack_ptr();
    if sp > low && sp <= high {
        Some((low, stack_size))
    } else {
        None
    }
}

/// Returns the current OS thread's `(stack_low_addr, stack_size_bytes)` if queryable.
///
/// Uses:
/// - Linux/Android: `pthread_self()` + `pthread_getattr_np()` + `pthread_attr_getstack()` + `pthread_attr_destroy()`
/// - macOS/iOS: `pthread_self()` + `pthread_get_stackaddr_np()` + `pthread_get_stacksize_np()`
/// - Windows: `GetCurrentThreadStackLimits(&low, &high)`
///
/// Uses direct `unsafe extern "C"` / `extern "system"` declarations so it works
/// identically with and without the optional `libc` (`jit`) feature.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn query_os_thread_stack_bounds() -> Option<(usize, usize)> {
    use core::ffi::c_void;

    // Oversized, 16-byte aligned buffer for `pthread_attr_t` (56 bytes on glibc/musl 64-bit).
    #[repr(C, align(16))]
    struct RawPthreadAttr([u8; 128]);

    unsafe extern "C" {
        fn pthread_self() -> usize;
        fn pthread_getattr_np(thread: usize, attr: *mut RawPthreadAttr) -> i32;
        fn pthread_attr_getstack(
            attr: *const RawPthreadAttr,
            stackaddr: *mut *mut c_void,
            stacksize: *mut usize,
        ) -> i32;
        fn pthread_attr_destroy(attr: *mut RawPthreadAttr) -> i32;
    }

    let mut attr = RawPthreadAttr([0u8; 128]);
    let mut stack_addr: *mut c_void = core::ptr::null_mut();
    let mut stack_size: usize = 0;

    // SAFETY: `RawPthreadAttr` is zero-initialized, 16-byte aligned, and strictly larger
    // than `pthread_attr_t` on Linux/Android glibc and musl targets. `pthread_getattr_np`
    // initializes `attr` for the calling thread; on success we read stack bounds and
    // always release `attr` via `pthread_attr_destroy`.
    let rc = unsafe {
        let thread = pthread_self();
        if pthread_getattr_np(thread, &raw mut attr) != 0 {
            return None;
        }
        let get_rc =
            pthread_attr_getstack(&raw const attr, &raw mut stack_addr, &raw mut stack_size);
        let _ = pthread_attr_destroy(&raw mut attr);
        get_rc
    };
    if rc != 0 {
        return None;
    }
    validate_stack_bounds(stack_addr as usize, stack_size)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn current_thread_stack_bounds() -> Option<(usize, usize)> {
    thread_local! {
        static CACHED_BOUNDS: std::cell::Cell<Option<Option<(usize, usize)>>> =
            const { std::cell::Cell::new(None) };
    }
    CACHED_BOUNDS.with(|cell| {
        if let Some(cached) = cell.get() {
            return cached;
        }
        let queried = query_os_thread_stack_bounds();
        cell.set(Some(queried));
        queried
    })
}

/// Returns the current OS thread's `(stack_low_addr, stack_size_bytes)` if queryable.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(crate) fn current_thread_stack_bounds() -> Option<(usize, usize)> {
    use core::ffi::c_void;

    unsafe extern "C" {
        fn pthread_self() -> *mut c_void;
        fn pthread_get_stackaddr_np(thread: *mut c_void) -> *mut c_void;
        fn pthread_get_stacksize_np(thread: *mut c_void) -> usize;
    }

    // SAFETY: `pthread_self()` returns the calling thread handle, which is always valid
    // for `pthread_get_stackaddr_np` and `pthread_get_stacksize_np`. On Darwin,
    // `pthread_get_stackaddr_np` returns the highest (top) address of the stack.
    let (high, stack_size) = unsafe {
        let thread = pthread_self();
        (
            pthread_get_stackaddr_np(thread) as usize,
            pthread_get_stacksize_np(thread),
        )
    };
    let low = high.checked_sub(stack_size)?;
    validate_stack_bounds(low, stack_size)
}

/// Returns the current OS thread's `(stack_low_addr, stack_size_bytes)` if queryable.
#[cfg(windows)]
pub(crate) fn current_thread_stack_bounds() -> Option<(usize, usize)> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadStackLimits(low_limit: *mut usize, high_limit: *mut usize);
    }

    let mut low: usize = 0;
    let mut high: usize = 0;
    // SAFETY: `low` and `high` are valid writable pointers to stack-local `usize` values.
    unsafe {
        GetCurrentThreadStackLimits(&raw mut low, &raw mut high);
    }
    let stack_size = high.checked_sub(low)?;
    validate_stack_bounds(low, stack_size)
}

/// Returns the current OS thread's `(stack_low_addr, stack_size_bytes)` if queryable.
#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    windows
)))]
pub(crate) fn current_thread_stack_bounds() -> Option<(usize, usize)> {
    None
}

/// Computes the safe native stack floor address for the current thread.
///
/// - Queries the real OS thread stack bounds `(os_low, os_size)` once per outermost VM entry.
/// - `max_native_stack_bytes` (if non-zero) acts as an upper cap on usable stack size
///   (i.e. a stricter / higher floor address than the OS bottom).
/// - Leaves safe headroom above `os_low` for Rust unwinding, `RangeError` allocation,
///   and a single frame of C/JIT/builtin/parser/regexp recursion.
/// - Falls back to `sp.saturating_sub(usable)` when OS bounds cannot be queried or fail
///   the live stack-pointer sanity check.
#[cold]
#[inline(never)]
pub(crate) fn compute_thread_stack_limit(max_native_stack_bytes: usize) -> usize {
    let sp = current_stack_ptr();
    if let Some((os_low, os_size)) = current_thread_stack_bounds() {
        let os_floor = os_low.saturating_add(stack_headroom(os_size));
        if max_native_stack_bytes > 0 {
            let cap_headroom = stack_headroom(max_native_stack_bytes);
            let cap_usable = max_native_stack_bytes.saturating_sub(cap_headroom);
            let cap_floor = sp.saturating_sub(cap_usable);
            os_floor.max(cap_floor)
        } else {
            os_floor
        }
    } else {
        let total = if max_native_stack_bytes > 0 {
            max_native_stack_bytes
        } else {
            crate::vm::state::DEFAULT_NATIVE_STACK_BYTES
        };
        let usable = total.saturating_sub(stack_headroom(total));
        sp.saturating_sub(usable)
    }
}

/// Computes the safe native stack floor address for the recursive-descent parser.
///
/// Combines the parser's fixed native stack budget with the real OS thread stack bounds
/// so parsing on constrained threads (e.g. 1 MiB or `ulimit -s 1024`) raises a catchable
/// error before hitting the OS guard page.
#[cold]
#[inline(never)]
pub(crate) fn compute_parser_stack_limit() -> usize {
    let sp = current_stack_ptr();
    let budget_floor = sp.saturating_sub(PARSER_NATIVE_STACK_BUDGET);
    if let Some((os_low, os_size)) = current_thread_stack_bounds() {
        let os_floor = os_low.saturating_add(stack_headroom(os_size));
        os_floor.max(budget_floor)
    } else {
        budget_floor
    }
}
