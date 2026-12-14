//! Background mode: run next to other jobs (e.g. GPU training) without getting in their way.
//!
//! - lowest priority: SCHED_IDLE for every thread, nice 19, idle I/O class
//! - adaptive throttle: a monitor thread reads CPU and memory pressure (PSI: the pod's cgroup cpu.pressure /
//!   memory.pressure, else /proc/pressure/*) every second; above the high mark the compute loops pause (they call
//!   `gate()` per document), and they resume after the pressure stayed below the low mark for `resume_s`
//! - memory fail-safe: when this process's RSS passes `max_rss`, or the memory still available (host MemAvailable and the
//!   cgroup limit minus its usage) falls below `min_avail`, the worker stops: it releases its claims, removes its temp
//!   files and exits (code 75); the tasks are taken again later through the claim queue
//! - SIGTERM / SIGINT (e.g. pod expiry): the same clean stop (exit 143)
//! Throttle and stop events go to the worker's log.
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::queue::Log;

static PAUSED: AtomicBool = AtomicBool::new(false);
static STOP: AtomicBool = AtomicBool::new(false);
static SIGNALLED: AtomicBool = AtomicBool::new(false);
static PAUSED_MS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug)]
pub struct GuardOpts {
    /// pause when CPU pressure (some avg10, %) is above this; 0 = no throttle
    pub cpu_hi: f64,
    /// resume when it stayed below this for resume_s
    pub cpu_lo: f64,
    /// pause when memory pressure (some avg10, %) is above this; 0 = off
    pub mem_hi: f64,
    pub resume_s: f64,
    /// stop when the RSS of this process passes this (bytes, 0 = off)
    pub max_rss: u64,
    /// stop when available memory (host or cgroup) falls below this (bytes, 0 = off)
    pub min_avail: u64,
    /// result of lower_priority() to log, if it was called
    pub prio_msg: Option<String>,
}

/// Called in compute loops: waits while paused (returns at once otherwise)
#[inline]
pub fn gate() {
    if PAUSED.load(Ordering::Relaxed) {
        let t = Instant::now();
        while PAUSED.load(Ordering::Relaxed) && !STOP.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(100));
        }
        PAUSED_MS.fetch_add(t.elapsed().as_millis() as u64, Ordering::Relaxed);
    }
}

/// true once the worker is stopping (no new tasks should be started)
pub fn stopping() -> bool {
    STOP.load(Ordering::Relaxed)
}

/// Total time compute threads spent paused (thread-milliseconds)
pub fn paused_ms() -> u64 {
    PAUSED_MS.load(Ordering::Relaxed)
}

/// Claims held by this process (path, token) and directories that may hold its temp files
fn held() -> &'static Mutex<Vec<(PathBuf, String)>> {
    static H: OnceLock<Mutex<Vec<(PathBuf, String)>>> = OnceLock::new();
    H.get_or_init(|| Mutex::new(Vec::new()))
}
fn tmp_dirs() -> &'static Mutex<Vec<PathBuf>> {
    static H: OnceLock<Mutex<Vec<PathBuf>>> = OnceLock::new();
    H.get_or_init(|| Mutex::new(Vec::new()))
}

pub fn claim_held(path: &std::path::Path, token: &str) {
    held().lock().unwrap().push((path.to_path_buf(), token.to_string()));
}
pub fn claim_released(path: &std::path::Path) {
    held().lock().unwrap().retain(|(p, _)| p != path);
}
/// directories searched (one level deep) for this process's temp files at a stop
pub fn add_tmp_dir(d: PathBuf) {
    let mut v = tmp_dirs().lock().unwrap();
    if !v.contains(&d) {
        v.push(d);
    }
}

fn cleanup(log: &Log) {
    let mut n_claims = 0;
    for (p, tok) in held().lock().unwrap().iter() {
        let mine = fs::read_to_string(p).map(|s| s.lines().any(|l| l == format!("token={tok}"))).unwrap_or(false);
        if mine && fs::remove_file(p).is_ok() {
            n_claims += 1;
        }
    }
    let marker = format!(".tmp-{}-{}-", crate::queue::hostname(), std::process::id());
    let mut n_tmp = 0;
    for d in tmp_dirs().lock().unwrap().iter() {
        let mut stack = vec![d.clone()];
        while let Some(x) = stack.pop() {
            let Ok(rd) = fs::read_dir(&x) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                let name = e.file_name().to_string_lossy().to_string();
                if name.contains(&marker) {
                    if fs::remove_file(&p).is_ok() {
                        n_tmp += 1;
                    }
                } else if e.file_type().map(|t| t.is_dir()).unwrap_or(false) && x == *d {
                    stack.push(p); // one level below each registered directory (e.g. out/<source>/)
                }
            }
        }
    }
    log.say(&format!("stop: released {n_claims} claims, removed {n_tmp} temp files"));
}

extern "C" fn on_signal(_: libc::c_int) {
    SIGNALLED.store(true, Ordering::SeqCst);
    STOP.store(true, Ordering::SeqCst);
}

/// Lowest priority for this process and the threads it starts afterwards (call before creating thread pools)
pub fn lower_priority() -> String {
    let (a, b, c) = unsafe {
        let p = libc::sched_param { sched_priority: 0 };
        let a = libc::sched_setscheduler(0, libc::SCHED_IDLE, &p);
        let b = libc::setpriority(libc::PRIO_PROCESS, 0, 19);
        // ioprio_set(IOPRIO_WHO_PROCESS, 0, IOPRIO_CLASS_IDLE << 13)
        let c = libc::syscall(libc::SYS_ioprio_set, 1, 0, 3 << 13);
        (a, b, c as i32)
    };
    return format!("background: SCHED_IDLE {}, nice 19 {}, idle I/O {}", ok(a), ok(b), ok(c));
    fn ok(r: i32) -> &'static str {
        if r == 0 {
            "ok"
        } else {
            "failed"
        }
    }
}

/// "some avg10" of a pressure file, in percent
fn psi(kind: &str) -> Option<f64> {
    let cg = format!("/sys/fs/cgroup/{kind}.pressure");
    let s = fs::read_to_string(&cg).or_else(|_| fs::read_to_string(format!("/proc/pressure/{kind}"))).ok()?;
    let l = s.lines().find(|l| l.starts_with("some"))?;
    l.split_whitespace().find_map(|w| w.strip_prefix("avg10=")).and_then(|x| x.parse().ok())
}

fn rss_bytes() -> u64 {
    let s = fs::read_to_string("/proc/self/statm").unwrap_or_default();
    let pages: u64 = s.split_whitespace().nth(1).and_then(|x| x.parse().ok()).unwrap_or(0);
    pages * unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64
}

/// memory still available: min(host MemAvailable, cgroup memory.max - memory.current)
pub fn avail_bytes() -> u64 {
    let host = fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|x| x.parse::<u64>().ok()))
        .map(|kb| kb * 1024)
        .unwrap_or(u64::MAX);
    let lim = fs::read_to_string("/sys/fs/cgroup/memory.max").ok().and_then(|s| s.trim().parse::<u64>().ok());
    let cur = fs::read_to_string("/sys/fs/cgroup/memory.current").ok().and_then(|s| s.trim().parse::<u64>().ok());
    // page cache counts in memory.current but can be reclaimed (except dirty pages): subtract file - file_dirty
    let stat = fs::read_to_string("/sys/fs/cgroup/memory.stat").unwrap_or_default();
    let field = |k: &str| -> u64 {
        stat.lines().find(|l| l.split_whitespace().next() == Some(k)).and_then(|l| l.split_whitespace().nth(1)).and_then(|x| x.parse().ok()).unwrap_or(0)
    };
    let inact = field("file").saturating_sub(field("file_dirty") + field("file_writeback"));
    match (lim, cur) {
        (Some(l), Some(c)) => host.min(l.saturating_sub(c.saturating_sub(inact))),
        _ => host,
    }
}

/// memory limit of this process: min(MemTotal, cgroup memory.max)
pub fn mem_limit() -> u64 {
    let total = fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("MemTotal:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|x| x.parse::<u64>().ok()))
        .map(|kb| kb * 1024)
        .unwrap_or(u64::MAX);
    let lim = fs::read_to_string("/sys/fs/cgroup/memory.max").ok().and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(u64::MAX);
    total.min(lim)
}

/// Start the guard (once per process)
pub fn start(o: GuardOpts, log: Arc<Log>) {
    if let Some(m) = &o.prio_msg {
        log.say(m);
    }
    unsafe {
        libc::signal(libc::SIGTERM, on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t);
        libc::signal(libc::SIGINT, on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t);
    }
    log.say(&format!(
        "guard: pause at CPU pressure > {}% (resume < {}% for {}s), memory pressure > {}%; stop at RSS > {:.1} GB or available < {:.1} GB",
        o.cpu_hi,
        o.cpu_lo,
        o.resume_s,
        o.mem_hi,
        o.max_rss as f64 / 1e9,
        o.min_avail as f64 / 1e9
    ));
    std::thread::spawn(move || {
        let mut calm_since: Option<Instant> = None;
        let mut paused_at = Instant::now();
        let mut n_pause = 0u64;
        let mut last_thr = cpu_throttled();
        loop {
            std::thread::sleep(Duration::from_secs(1));
            if SIGNALLED.load(Ordering::SeqCst) {
                log.say("stop: signal received");
                cleanup(&log);
                std::process::exit(143);
            }
            let rss = rss_bytes();
            let av = avail_bytes();
            if (o.max_rss > 0 && rss > o.max_rss) || (o.min_avail > 0 && av < o.min_avail) {
                STOP.store(true, Ordering::SeqCst);
                log.say(&format!("stop: memory limit (RSS {:.1} GB, available {:.1} GB)", rss as f64 / 1e9, av as f64 / 1e9));
                cleanup(&log);
                std::process::exit(75);
            }
            if o.cpu_hi <= 0.0 && o.mem_hi <= 0.0 {
                continue;
            }
            let c = psi("cpu").unwrap_or(0.0);
            let m = psi("memory").unwrap_or(0.0);
            // CPU quota of the pod (cgroup cpu.max) exhausted: every task of the pod is throttled, also the other job's
            let thr = cpu_throttled();
            let quota_hit = thr > last_thr && last_thr > 0;
            last_thr = thr;
            let hot = (o.cpu_hi > 0.0 && (c > o.cpu_hi || quota_hit)) || (o.mem_hi > 0.0 && m > o.mem_hi);
            let calm = (o.cpu_hi <= 0.0 || c < o.cpu_lo) && (o.mem_hi <= 0.0 || m < o.mem_hi / 2.0);
            if !PAUSED.load(Ordering::Relaxed) {
                if hot {
                    PAUSED.store(true, Ordering::SeqCst);
                    paused_at = Instant::now();
                    n_pause += 1;
                    calm_since = None;
                    log.say(&format!(
                        "throttle: pause #{n_pause} (cpu pressure {c:.1}%, memory pressure {m:.1}%, cpu quota throttled {quota_hit}, load {:.1})",
                        load1()
                    ));
                }
            } else if calm {
                let since = *calm_since.get_or_insert_with(Instant::now);
                if since.elapsed().as_secs_f64() >= o.resume_s {
                    PAUSED.store(false, Ordering::SeqCst);
                    log.say(&format!(
                        "throttle: resume after {:.0}s (cpu pressure {c:.1}%, memory pressure {m:.1}%)",
                        paused_at.elapsed().as_secs_f64()
                    ));
                }
            } else {
                calm_since = None;
            }
        }
    });
}

/// periods in which the pod's cgroup hit its CPU quota (cpu.stat nr_throttled; 0 if unknown)
fn cpu_throttled() -> u64 {
    fs::read_to_string("/sys/fs/cgroup/cpu.stat")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("nr_throttled ")).and_then(|l| l.split_whitespace().nth(1)).and_then(|x| x.parse().ok()))
        .unwrap_or(0)
}

fn load1() -> f64 {
    fs::read_to_string("/proc/loadavg").ok().and_then(|s| s.split_whitespace().next().and_then(|x| x.parse().ok())).unwrap_or(0.0)
}
