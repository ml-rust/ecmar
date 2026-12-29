//! Process-isolated worker loop and parallel child-process pool for crash-safe Test262 runs.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const WORK_CHUNK_SIZE: usize = 32;
const HARD_TIMEOUT_GRACE_MS: u64 = 5000;
const MAX_STDERR_BYTES: usize = 4096;

use serde::{Deserialize, Serialize};

use crate::executor::{ExecOptions, run_case};
use crate::expectations::{CaseKey, CaseResult, CaseStatus};
use crate::frontmatter::StrictMode;
use crate::harness::HarnessCache;

/// JSON-line request sent from the coordinator to a worker subprocess.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerRequest {
    /// Path relative to the Test262 root directory.
    pub rel_path: String,
    /// Strict mode in which to execute the test file.
    pub mode: StrictMode,
}

/// JSON-line response sent from a worker subprocess back to the coordinator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerResponse {
    /// Completed case result.
    pub result: CaseResult,
}

/// Runs the stdin/stdout JSON-line worker loop until EOF.
pub fn run_worker_loop(test262_dir: &Path, opts: &ExecOptions) -> Result<(), String> {
    let test_root = test262_dir.join("test");
    let mut harness = HarnessCache::new(test262_dir.join("harness"));
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();

    for line in stdin.lock().lines() {
        let line = line.map_err(|err| format!("worker stdin read error: {err}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let req: WorkerRequest = serde_json::from_str(&line)
            .map_err(|err| format!("worker request parse error: {err}"))?;
        let result = run_case(&test_root, &req.rel_path, req.mode, &mut harness, opts);
        let resp = WorkerResponse { result };
        let encoded = serde_json::to_string(&resp)
            .map_err(|err| format!("worker response serialize error: {err}"))?;
        writeln!(out, "{encoded}").map_err(|err| format!("worker stdout write error: {err}"))?;
        out.flush()
            .map_err(|err| format!("worker stdout flush error: {err}"))?;
    }
    Ok(())
}

enum ExecError {
    Timeout(String),
    Crash(String),
}

fn spawn_stdout_reader(
    stdout: ChildStdout,
) -> (
    mpsc::Receiver<Result<String, String>>,
    thread::JoinHandle<()>,
) {
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => {
                    let _ = tx.send(Err("worker exited unexpectedly (EOF)".to_string()));
                    break;
                }
                Ok(_) => {
                    if tx.send(Ok(std::mem::take(&mut line))).is_err() {
                        break;
                    }
                }
                Err(err) => {
                    let _ = tx.send(Err(format!("worker read error: {err}")));
                    break;
                }
            }
        }
    });
    (rx, handle)
}

fn spawn_stderr_reader(mut stderr: ChildStderr) -> (Arc<Mutex<Vec<u8>>>, thread::JoinHandle<()>) {
    let buf = Arc::new(Mutex::new(Vec::new()));
    let shared = Arc::clone(&buf);
    let handle = thread::spawn(move || {
        let mut chunk = [0u8; 1024];
        loop {
            match stderr.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if let Ok(mut guard) = shared.lock() {
                        let remaining = MAX_STDERR_BYTES.saturating_sub(guard.len());
                        if remaining == 0 {
                            continue;
                        }
                        let take = n.min(remaining);
                        guard.extend_from_slice(&chunk[..take]);
                    }
                }
            }
        }
    });
    (buf, handle)
}

fn format_detail(base: &str, stderr: &str) -> String {
    if stderr.is_empty() {
        base.to_string()
    } else {
        format!("{base}\nstderr: {stderr}")
    }
}

struct WorkerProc {
    child: Child,
    stdin: ChildStdin,
    stdout_rx: mpsc::Receiver<Result<String, String>>,
    stdout_thread: thread::JoinHandle<()>,
    stderr_buf: Arc<Mutex<Vec<u8>>>,
    stderr_thread: thread::JoinHandle<()>,
}

impl WorkerProc {
    fn spawn(exe: &Path, test262_dir: &Path, opts: &ExecOptions) -> Result<Self, String> {
        let mut cmd = Command::new(exe);
        cmd.arg("worker")
            .arg("--test262-dir")
            .arg(test262_dir)
            .arg("--timeout-ms")
            .arg(opts.timeout_ms.to_string())
            .arg("--fuel")
            .arg(opts.fuel.to_string())
            .arg("--max-heap-bytes")
            .arg(opts.max_heap_bytes.to_string());
        if opts.jit {
            cmd.arg("--jit");
        }
        if opts.gc_stress {
            cmd.arg("--gc-stress");
        }
        if let Some(threshold) = opts.jit_threshold {
            cmd.arg("--jit-threshold").arg(threshold.to_string());
        }
        for feat in &opts.unsupported_features {
            cmd.arg("--unsupported-feature").arg(feat);
        }

        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| format!("failed to spawn worker: {err}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "worker stdin pipe unavailable".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "worker stdout pipe unavailable".to_string())?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| "worker stderr pipe unavailable".to_string())?;

        let (stdout_rx, stdout_thread) = spawn_stdout_reader(stdout);
        let (stderr_buf, stderr_thread) = spawn_stderr_reader(stderr);

        Ok(Self {
            child,
            stdin,
            stdout_rx,
            stdout_thread,
            stderr_buf,
            stderr_thread,
        })
    }

    fn execute(
        &mut self,
        key: &CaseKey,
        hard_timeout: Option<Duration>,
    ) -> Result<CaseResult, ExecError> {
        if let Ok(mut guard) = self.stderr_buf.lock() {
            guard.clear();
        }
        let req = WorkerRequest {
            rel_path: key.path.clone(),
            mode: key.mode,
        };
        let encoded = serde_json::to_string(&req)
            .map_err(|err| ExecError::Crash(format!("request serialize error: {err}")))?;
        writeln!(self.stdin, "{encoded}")
            .map_err(|err| ExecError::Crash(format!("worker write error: {err}")))?;
        self.stdin
            .flush()
            .map_err(|err| ExecError::Crash(format!("worker flush error: {err}")))?;

        let line = match hard_timeout {
            Some(timeout) => match self.stdout_rx.recv_timeout(timeout) {
                Ok(Ok(line)) => line,
                Ok(Err(err)) => return Err(ExecError::Crash(err)),
                Err(RecvTimeoutError::Timeout) => {
                    return Err(ExecError::Timeout("worker hard timeout".to_string()));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(ExecError::Crash(
                        "worker exited unexpectedly (EOF)".to_string(),
                    ));
                }
            },
            None => match self.stdout_rx.recv() {
                Ok(Ok(line)) => line,
                Ok(Err(err)) => return Err(ExecError::Crash(err)),
                Err(_) => {
                    return Err(ExecError::Crash(
                        "worker exited unexpectedly (EOF)".to_string(),
                    ));
                }
            },
        };

        let resp: WorkerResponse = serde_json::from_str(&line)
            .map_err(|err| ExecError::Crash(format!("response parse error: {err}")))?;
        Ok(resp.result)
    }

    fn terminate_and_stderr(mut self) -> String {
        drop(self.stdin);
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = self.stdout_thread.join();
        let _ = self.stderr_thread.join();
        let Ok(guard) = self.stderr_buf.lock() else {
            return String::new();
        };
        String::from_utf8_lossy(&guard).trim().to_string()
    }

    fn shutdown(mut self) {
        drop(self.stdin);
        let _ = self.child.wait();
        let _ = self.stdout_thread.join();
        let _ = self.stderr_thread.join();
    }
}

/// Executes `cases` across `workers` persistent child processes, respawning on crash/EOF.
pub fn run_pool(
    test262_dir: &Path,
    cases: Vec<CaseKey>,
    workers: usize,
    opts: &ExecOptions,
) -> Result<Vec<CaseResult>, String> {
    let worker_count = workers.max(1);
    let exe = std::env::current_exe()
        .map_err(|err| format!("failed to locate current executable: {err}"))?;

    let queue = Arc::new(Mutex::new(VecDeque::from(cases)));
    let results = Arc::new(Mutex::new(Vec::<CaseResult>::new()));
    let mut handles = Vec::with_capacity(worker_count);

    for _ in 0..worker_count {
        let queue = Arc::clone(&queue);
        let results = Arc::clone(&results);
        let exe = exe.clone();
        let test262_dir = test262_dir.to_path_buf();
        let opts = opts.clone();

        handles.push(thread::spawn(move || -> Result<(), String> {
            let mut proc = WorkerProc::spawn(&exe, &test262_dir, &opts)?;
            let mut local_results = Vec::new();
            let mut chunk = VecDeque::with_capacity(WORK_CHUNK_SIZE);

            loop {
                {
                    let mut guard = queue
                        .lock()
                        .map_err(|_| "work queue mutex poisoned".to_string())?;
                    for _ in 0..WORK_CHUNK_SIZE {
                        match guard.pop_front() {
                            Some(key) => chunk.push_back(key),
                            None => break,
                        }
                    }
                }
                if chunk.is_empty() {
                    break;
                }

                while let Some(key) = chunk.pop_front() {
                    let case_timeout_ms =
                        crate::executor::effective_timeout_ms(&key.path, &opts);
                    let hard_timeout = (case_timeout_ms > 0).then(|| {
                        Duration::from_millis(case_timeout_ms.saturating_add(HARD_TIMEOUT_GRACE_MS))
                    });
                    match proc.execute(&key, hard_timeout) {
                        Ok(res) => local_results.push(res),
                        Err(exec_err) => {
                            let (status, base_msg) = match exec_err {
                                ExecError::Timeout(msg) => (CaseStatus::Timeout, msg),
                                ExecError::Crash(msg) => (CaseStatus::Crash, msg),
                            };
                            let stderr = proc.terminate_and_stderr();
                            let detail = format_detail(&base_msg, &stderr);
                            local_results.push(CaseResult {
                                key,
                                status,
                                duration_ms: 0,
                                detail: Some(detail),
                            });

                            match WorkerProc::spawn(&exe, &test262_dir, &opts) {
                                Ok(new_proc) => proc = new_proc,
                                Err(spawn_err) => {
                                    let msg = format!("worker respawn failed: {spawn_err}");
                                    for remaining in chunk.drain(..) {
                                        local_results.push(CaseResult {
                                            key: remaining,
                                            status: CaseStatus::Crash,
                                            duration_ms: 0,
                                            detail: Some(msg.clone()),
                                        });
                                    }
                                    if !local_results.is_empty() {
                                        let mut out = results
                                            .lock()
                                            .map_err(|_| "results mutex poisoned".to_string())?;
                                        out.append(&mut local_results);
                                    }
                                    return Ok(());
                                }
                            }
                        }
                    }
                }
            }

            proc.shutdown();
            if !local_results.is_empty() {
                let mut out = results
                    .lock()
                    .map_err(|_| "results mutex poisoned".to_string())?;
                out.append(&mut local_results);
            }
            Ok(())
        }));
    }

    for handle in handles {
        match handle.join() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => return Err(err),
            Err(_) => return Err("worker coordinator thread panicked".to_string()),
        }
    }

    let mut out = {
        let mut guard = results
            .lock()
            .map_err(|_| "results mutex poisoned".to_string())?;
        std::mem::take(&mut *guard)
    };
    out.sort_by(|a, b| a.key.cmp(&b.key));
    Ok(out)
}
