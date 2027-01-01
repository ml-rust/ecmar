//! Process-global background Cranelift compilation worker pool.
//!
//! Workers compile cloned [`FunctionProto`] snapshots using [`JitCompiler::compile_bytes_with_view`]
//! without ever touching a VM's [`CodeArena`](crate::jit::CodeArena) or dereferencing target
//! `live_proto_ics` pointers.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::fxhash::{FxHashMap, FxHashSet};

use crate::bytecode::FunctionProto;
use crate::jit::cranelift::{DeoptSite, JitCompiler, ProtoView};
use crate::vm::ValidityCellGuard;

/// Maximum number of pending jobs retained in the global background compile queue.
pub const MAX_BG_QUEUE_LEN: usize = 128;

/// Maximum number of in-flight background compile jobs allowed per realm/VM.
pub const MAX_BG_IN_FLIGHT_PER_REALM: usize = 8;

/// Identifies the compilation target for a background JIT job.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum BgJobKind {
    /// Whole-function compilation for `proto_id`.
    WholeFn {
        /// Prototype index in the owning VM's `protos` table.
        proto_id: u32,
    },
    /// On-stack-replacement compilation for a loop header inside `proto_id`.
    Osr {
        /// Prototype index in the owning VM's `protos` table.
        proto_id: u32,
        /// Bytecode PC of the loop header.
        entry_pc: u32,
        /// Optional sorted list of boxed local registers for the active frame.
        boxed_key: Option<Box<[u16]>>,
    },
}

impl BgJobKind {
    /// Returns the owning function prototype index.
    #[inline]
    pub fn proto_id(&self) -> u32 {
        match *self {
            Self::WholeFn { proto_id } | Self::Osr { proto_id, .. } => proto_id,
        }
    }
}

/// Deduplication key for pending background jobs on a VM: `(kind, optimize, proto_gen)`.
pub type BgJobKey = (BgJobKind, bool, u32);

/// Snapshot job submitted by a VM to the background compilation pool.
pub struct BgCompileJob {
    /// Unique owning VM realm identifier used for cancellation on drop.
    pub realm_id: u64,
    /// Cooperative cancellation flag set when the owning VM is dropped.
    pub cancel: Arc<AtomicBool>,
    /// Per-job cancellation flag set when the entry is evicted, reclaimed, or superseded.
    pub job_cancel: Arc<AtomicBool>,
    /// Flag set by the worker after appending a result to `completed_tx`.
    pub has_completed: Arc<AtomicBool>,
    /// Shared completion queue drained by the owning VM on its main thread.
    pub completed_tx: Arc<Mutex<Vec<BgCompileResult>>>,
    /// Target compilation kind (whole-function or OSR).
    pub kind: BgJobKind,
    /// Scheduling priority (`2` = OSR, `1` = Tier-2 loop, `0` = normal).
    pub priority: u8,
    /// `true` for Tier-2 optimized compilation, `false` for Tier-1 fast compilation.
    pub optimize: bool,
    /// `true` to permit the typed SSA optimizer (`src/jit/opt`) for this job.
    pub allow_opt: bool,
    /// Generation counter for `kind.proto_id()` when the snapshot was captured.
    pub proto_gen: u32,
    /// Minimal snapshot of the main function prototype (immutable `Arc`s shared, feedback copied).
    pub main: FunctionProto,
    /// Target VM's `main.live_proto_ics.as_ptr() as usize` (`0` if empty; never dereferenced by worker).
    pub main_live_proto_ics_base: usize,
    /// Target VM's `main.live_proto_ics.len()` for bounds checks without cloning `live_proto_ics`.
    pub main_live_proto_ics_len: usize,
    /// Minimal snapshots of reachable monomorphic callees paired with
    /// `(proto_gen, live_proto_ics_base, live_proto_ics_len, global_ics)`.
    pub callees: FxHashMap<
        u32,
        (
            FunctionProto,
            u32,
            usize,
            usize,
            Vec<crate::jit::cranelift::GlobalIcSnapshot>,
        ),
    >,
    /// Extra boxed local registers (e.g. lazily captured or active frame-boxed locals).
    pub extra_boxed: Box<[u16]>,
    /// Bytecode PCs that have previously deoptimized out of compiled code for this function.
    pub deopted_pcs: FxHashSet<u32>,
    /// Observed shape, element, and key feedback for `GetIndex` / `SetIndex` PCs.
    pub index_feedback: FxHashMap<u32, crate::jit::IndexFeedback>,
    /// Owning VM's `scalar_repl_cell` snapshot for `emit_virtual_alloc` / inline object alloc.
    pub scalar_repl_guard: ValidityCellGuard,
    /// Owning VM's `String.prototype` validity cell snapshot for `charCodeAt` intrinsic.
    pub string_proto_guard: Option<ValidityCellGuard>,
    /// Monotonic job identifier keying pinned IC handles in `Vm::bg_job_roots`.
    pub job_id: u64,
    /// `main.ic_epoch` when the snapshot was captured.
    pub ic_epoch: u32,
    /// Whether `Object.prototype` was clean when the snapshot was captured.
    pub object_proto_clean: bool,
    /// Whether the owning VM enforces a finite fuel limit.
    pub has_fuel_limit: bool,
    /// `true` if this job is the single automatic requeue after a validity-cell change.
    pub requeued: bool,
}

impl BgCompileJob {
    /// Returns `true` if either the owning realm or this individual job has been cancelled.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire) || self.job_cancel.load(Ordering::Acquire)
    }
}

/// Completed compilation result returned to the owning VM's main thread.
pub struct BgCompileResult {
    /// Target compilation kind.
    pub kind: BgJobKind,
    /// `true` if compiled with Tier-2 optimizations.
    pub optimize: bool,
    /// Generation counter for `kind.proto_id()` when the snapshot was captured.
    pub proto_gen: u32,
    /// Monotonic job identifier keying pinned IC handles in `Vm::bg_job_roots`.
    pub job_id: u64,
    /// `main.ic_epoch` at snapshot time.
    pub ic_epoch: u32,
    /// Whether `Object.prototype` was clean at snapshot time.
    pub object_proto_clean: bool,
    /// Target VM's `main.live_proto_ics.as_ptr() as usize` at snapshot time.
    pub main_live_proto_ics_base: usize,
    /// Target VM's `(proto_id, proto_gen, live_proto_ics_base)` for every snapshotted callee.
    pub callee_live_bases: Vec<(u32, u32, usize)>,
    /// Raw compiled machine-code bytes, boxed register list, and deopt table, or `None` if ineligible/failed.
    pub compiled: Option<(Vec<u8>, Vec<u16>, Vec<DeoptSite>)>,
    /// Optional register-passing fast-call entry machine-code bytes.
    pub fast_code_bytes: Option<Vec<u8>>,
    /// Return-address call-site table for `compiled`.
    pub call_sites: Vec<crate::jit::CallSiteEntry>,
    /// Return-address call-site table for `fast_code_bytes`.
    pub fast_call_sites: Vec<crate::jit::CallSiteEntry>,
    /// Deduplicated innermost-to-outermost inline call chains referenced by `call_sites`.
    pub inline_call_chains: Vec<Box<[(u32, u32)]>>,
    /// Function `proto_id` constants embedded in the compiled machine code.
    pub embedded_proto_ids: Vec<u32>,
    /// Exact `(cell, version)` dependencies recorded while compiling this job.
    pub validity_cells: Vec<ValidityCellGuard>,
    /// Wall-clock compile time in nanoseconds.
    pub compile_ns: u64,
    /// `true` when the job was evicted from a full queue before compiling.
    pub evicted: bool,
    /// `true` if this result came from a single automatic requeue after a validity-cell change.
    pub requeued: bool,
    /// Per-compile call-inlining counts and refusal reasons.
    pub inline_stats: crate::jit::cranelift::InlineCompileStats,
    /// `true` when compilation aborted due to a caught Rust panic.
    pub panicked: bool,
}

/// Process-global background Cranelift compilation pool.
pub struct BgCompilePool {
    state: Arc<(Mutex<Vec<BgCompileJob>>, Condvar)>,
    active_workers: AtomicUsize,
}

impl BgCompilePool {
    fn new() -> Self {
        let state = Arc::new((Mutex::new(Vec::<BgCompileJob>::new()), Condvar::new()));
        let workers = thread::available_parallelism()
            .map(|n| (n.get() / 4).clamp(1, 2))
            .unwrap_or(1);
        let mut started = 0usize;
        for idx in 0..workers {
            let Ok(compiler) = JitCompiler::new() else {
                continue;
            };
            let shared = Arc::clone(&state);
            if thread::Builder::new()
                .name(format!("ecmar-jit-{idx}"))
                .spawn(move || worker_loop(shared, compiler))
                .is_ok()
            {
                started += 1;
            }
        }
        Self {
            state,
            active_workers: AtomicUsize::new(started),
        }
    }

    /// Returns the process-global pool, spawning daemon worker threads on first use.
    pub fn global() -> &'static Self {
        static POOL: LazyLock<BgCompilePool> = LazyLock::new(BgCompilePool::new);
        &POOL
    }

    /// Enqueues `job` into the bounded priority queue.
    ///
    /// Returns `false` if the queue is full and no lower-priority non-OSR job can be evicted.
    pub fn enqueue(&self, job: BgCompileJob) -> bool {
        if self.active_workers.load(Ordering::Acquire) == 0 {
            return false;
        }
        if job.is_cancelled() {
            return false;
        }
        let evicted = {
            let (lock, cvar) = &*self.state;
            let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
            if queue.len() >= MAX_BG_QUEUE_LEN {
                // Drop jobs for destroyed/cancelled realms or evicted entries before evicting live work.
                queue.retain(|j| !j.is_cancelled());
            }
            let evicted = if queue.len() >= MAX_BG_QUEUE_LEN {
                // Find the lowest-priority non-OSR job (priority < 2) to evict.
                let evict_idx = queue
                    .iter()
                    .enumerate()
                    .filter(|(_, j)| j.priority < 2 && j.priority < job.priority)
                    .min_by_key(|(_, j)| j.priority)
                    .map(|(i, _)| i);
                match evict_idx {
                    Some(idx) => Some(queue.swap_remove(idx)),
                    None => return false,
                }
            } else {
                None
            };
            queue.push(job);
            cvar.notify_one();
            evicted
        };
        if let Some(evicted_job) = evicted {
            let mut completed = evicted_job
                .completed_tx
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            completed.push(BgCompileResult {
                kind: evicted_job.kind,
                optimize: evicted_job.optimize,
                proto_gen: evicted_job.proto_gen,
                job_id: evicted_job.job_id,
                ic_epoch: evicted_job.ic_epoch,
                object_proto_clean: evicted_job.object_proto_clean,
                main_live_proto_ics_base: evicted_job.main_live_proto_ics_base,
                callee_live_bases: Vec::new(),
                compiled: None,
                fast_code_bytes: None,
                call_sites: Vec::new(),
                fast_call_sites: Vec::new(),
                inline_call_chains: Vec::new(),
                embedded_proto_ids: Vec::new(),
                validity_cells: Vec::new(),
                compile_ns: 0,
                evicted: true,
                requeued: evicted_job.requeued,
                inline_stats: crate::jit::cranelift::InlineCompileStats::default(),
                panicked: false,
            });
            evicted_job.has_completed.store(true, Ordering::Release);
        }
        true
    }

    /// Drops all queued jobs belonging to `realm_id`.
    pub fn cancel_realm(&self, realm_id: u64) {
        let (lock, _) = &*self.state;
        let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
        queue.retain(|j| j.realm_id != realm_id);
    }
}

/// Enqueues `job` onto the global background compilation pool.
#[inline]
pub fn enqueue(job: BgCompileJob) -> bool {
    BgCompilePool::global().enqueue(job)
}

/// Cancels all queued jobs for `realm_id` in the global background compilation pool.
#[inline]
pub fn cancel_realm(realm_id: u64) {
    BgCompilePool::global().cancel_realm(realm_id);
}

pub(crate) fn pop_highest_priority(queue: &mut Vec<BgCompileJob>) -> Option<BgCompileJob> {
    queue.retain(|j| !j.is_cancelled());
    let best_idx = queue
        .iter()
        .enumerate()
        .max_by_key(|(_, j)| j.priority)
        .map(|(i, _)| i)?;
    Some(queue.swap_remove(best_idx))
}

fn worker_loop(state: Arc<(Mutex<Vec<BgCompileJob>>, Condvar)>, mut compiler: JitCompiler) {
    let (lock, cvar) = &*state;
    let mut dirty = false;
    loop {
        let job = {
            let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = pop_highest_priority(&mut queue) {
                    break job;
                }
                if dirty {
                    let (guard, timeout_res) = cvar
                        .wait_timeout(queue, Duration::from_millis(500))
                        .unwrap_or_else(|e| e.into_inner());
                    if timeout_res.timed_out() && guard.is_empty() {
                        drop(guard);
                        compiler.shrink_buffers();
                        #[cfg(all(target_os = "linux", target_env = "gnu"))]
                        #[allow(unsafe_code)]
                        {
                            // SAFETY: `malloc_trim(0)` is thread-safe in glibc and releases freed per-thread
                            // arena pages back to the OS after shrinking Cranelift's idle buffers.
                            unsafe {
                                let _ = libc::malloc_trim(0);
                            }
                        }
                        dirty = false;
                        queue = lock.lock().unwrap_or_else(|e| e.into_inner());
                    } else {
                        queue = guard;
                    }
                } else {
                    queue = cvar.wait(queue).unwrap_or_else(|e| e.into_inner());
                }
            }
        };

        if job.is_cancelled() {
            continue;
        }

        let (caller_proto_id, entry_pc) = match job.kind {
            BgJobKind::WholeFn { proto_id } => (proto_id, None),
            BgJobKind::Osr {
                proto_id, entry_pc, ..
            } => (proto_id, Some(entry_pc)),
        };
        let main_view = ProtoView {
            proto: &job.main,
            live_proto_ics_base: job.main_live_proto_ics_base,
            live_proto_ics_len: job.main_live_proto_ics_len,
            global_ics: &[],
            live_global_ics: &[],
        };
        let lookup = |pid: u32| {
            job.callees
                .get(&pid)
                .filter(|(proto, _, _, _, _)| proto.lazy_body.is_none())
                .map(|(proto, _, base, len, global_ics)| ProtoView {
                    proto,
                    live_proto_ics_base: *base,
                    live_proto_ics_len: *len,
                    global_ics,
                    live_global_ics: &[],
                })
        };

        let t0 = Instant::now();
        let compile_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            compiler.compile_bytes_with_view(
                main_view,
                caller_proto_id,
                entry_pc,
                &job.extra_boxed,
                &job.deopted_pcs,
                &job.index_feedback,
                &lookup,
                &job.scalar_repl_guard,
                job.string_proto_guard.as_ref(),
                job.object_proto_clean,
                job.has_fuel_limit,
                job.optimize,
                job.allow_opt,
            )
        }));
        let (
            compiled,
            embedded_proto_ids,
            validity_cells,
            fast_code_bytes,
            (call_sites, fast_call_sites, inline_call_chains),
            inline_stats,
            panicked,
        ) = match compile_res {
            Ok(Some((code_bytes, boxed_regs, deopt_sites, embedded_proto_ids, validity_cells))) => {
                (
                    Some((code_bytes, boxed_regs, deopt_sites)),
                    embedded_proto_ids,
                    validity_cells,
                    compiler.take_last_fast_code_bytes(),
                    compiler.take_last_call_sites(),
                    compiler.last_inline_stats(),
                    false,
                )
            }
            Ok(None) => {
                let stats = compiler.last_inline_stats();
                let panicked = stats.compile_panicked;
                (
                    None,
                    Vec::new(),
                    Vec::new(),
                    compiler.take_last_fast_code_bytes(),
                    (Vec::new(), Vec::new(), Vec::new()),
                    stats,
                    panicked,
                )
            }
            Err(_) => {
                compiler.reset_after_panic();
                let stats = crate::jit::cranelift::InlineCompileStats {
                    compile_panicked: true,
                    ..crate::jit::cranelift::InlineCompileStats::default()
                };
                (
                    None,
                    Vec::new(),
                    Vec::new(),
                    None,
                    (Vec::new(), Vec::new(), Vec::new()),
                    stats,
                    true,
                )
            }
        };
        let compile_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        dirty = true;

        if job.is_cancelled() {
            continue;
        }

        let callee_live_bases = job
            .callees
            .iter()
            .map(|(&pid, (_, proto_gen, base, _, _))| (pid, *proto_gen, *base))
            .collect();
        let result = BgCompileResult {
            kind: job.kind,
            optimize: job.optimize,
            proto_gen: job.proto_gen,
            job_id: job.job_id,
            ic_epoch: job.ic_epoch,
            object_proto_clean: job.object_proto_clean,
            main_live_proto_ics_base: job.main_live_proto_ics_base,
            callee_live_bases,
            compiled,
            fast_code_bytes,
            call_sites,
            fast_call_sites,
            inline_call_chains,
            embedded_proto_ids,
            validity_cells,
            compile_ns,
            evicted: false,
            requeued: job.requeued,
            inline_stats,
            panicked,
        };

        let mut completed = job.completed_tx.lock().unwrap_or_else(|e| e.into_inner());
        completed.push(result);
        job.has_completed.store(true, Ordering::Release);
    }
}
