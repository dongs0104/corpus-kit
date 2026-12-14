//! Claim queue on a shared network FS (independent of the L1 ops; kept separate so that the MinHash map or fastText scoring stages can use the same queue).
//!
//! - One task = one claims/<id>.claim file. Whoever creates it with O_CREAT|O_EXCL owns it (contents: host, pid, token, start time).
//! - The owner refreshes the mtime on every heartbeat and checks that the token in the file is still its own (if not, the claim is lost).
//! - A claim whose mtime has not changed for more than stale_sec is moved away atomically with rename(<id>.claim -> <id>.claim.stale-...)
//!   and claimed again with O_EXCL. Only the atomicity of rename and O_EXCL is assumed (no flock).
//! - Completion is decided by Task::is_done (output exists). Outputs are written as tmp -> rename, and ownership is checked right before the rename.
//! - If two workers clear the same stale claim at almost the same time, the second may clear the first one's new claim. The first one then
//!   notices that it is lost at its next heartbeat or at the check before commit and stops. Outputs are deterministic, so overlapping writes give the same result.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub fn hostname() -> String {
    fs::read_to_string("/proc/sys/kernel/hostname").map(|s| s.trim().to_string()).unwrap_or_else(|_| "unknown".into())
}

pub fn now_str() -> String {
    // human-readable local time via libc localtime_r
    let t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let secs = t.as_secs() as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&secs, &mut tm) };
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec
    )
}

/// Per-host progress log (<dir>/<host>.log, O_APPEND; several workers on the same host are told apart by pid)
pub struct Log {
    f: Mutex<Option<File>>,
    tag: String,
}

impl Log {
    pub fn open(dir: &Path) -> Log {
        let _ = fs::create_dir_all(dir);
        let f = OpenOptions::new().create(true).append(true).open(dir.join(format!("{}.log", hostname()))).ok();
        Log { f: Mutex::new(f), tag: format!("{} pid={}", hostname(), std::process::id()) }
    }
    pub fn say(&self, msg: &str) {
        let line = format!("{} [{}] {}\n", now_str(), self.tag, msg);
        print!("{line}");
        let _ = std::io::stdout().flush();
        if let Some(f) = self.f.lock().unwrap().as_mut() {
            let _ = f.write_all(line.as_bytes());
        }
    }
}

pub trait Task: Send + Sync {
    /// id used in the claim file name (only characters that are valid in file names)
    fn id(&self) -> String;
    fn is_done(&self) -> bool;
    /// The actual work. Call claim.check_owned() right before committing the output (rename)
    fn run(&self, claim: &Claim) -> Result<String, String>;
    /// Called after a stale claim was cleared (e.g. to remove temp files left by a dead worker). old = contents of the cleared claim file
    fn on_reclaim(&self, _old: &str) {}
}

pub struct QueueOpts {
    pub claims_dir: PathBuf,
    pub stale: Duration,
    pub heartbeat: Duration,
    /// number of tasks running at the same time (within one host)
    pub slots: usize,
    /// maximum number of tasks this worker takes (0 = unlimited)
    pub max_tasks: usize,
    /// static split (i, N): only tasks with idx % N == i
    pub shard: Option<(usize, usize)>,
    /// wait until tasks held by others finish or become stale
    pub wait: bool,
    pub poll: Duration,
}

pub struct Claim {
    path: PathBuf,
    token: String,
    lost: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    hb: Option<std::thread::JoinHandle<()>>,
}

fn touch(path: &Path) -> std::io::Result<()> {
    let f = OpenOptions::new().write(true).open(path)?;
    f.set_modified(SystemTime::now())
}

fn read_token(path: &Path) -> Option<String> {
    let mut s = String::new();
    File::open(path).ok()?.read_to_string(&mut s).ok()?;
    s.lines().find_map(|l| l.strip_prefix("token=").map(|t| t.to_string()))
}

impl Claim {
    pub fn check_owned(&self) -> bool {
        if self.lost.load(Ordering::SeqCst) {
            return false;
        }
        let ok = read_token(&self.path).as_deref() == Some(self.token.as_str());
        if !ok {
            self.lost.store(true, Ordering::SeqCst);
        }
        ok
    }
    fn release(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.hb.take() {
            h.thread().unpark();
            let _ = h.join();
        }
        if self.check_owned() {
            let _ = fs::remove_file(&self.path);
        }
        crate::guard::claim_released(&self.path);
    }
}

pub enum ClaimRes {
    Got(Claim),
    /// held by someone else and still alive
    Busy,
}

pub struct Queue {
    pub o: QueueOpts,
    pub log: Arc<Log>,
    seq: AtomicUsize,
}

impl Queue {
    pub fn new(o: QueueOpts, log: Arc<Log>) -> Queue {
        fs::create_dir_all(&o.claims_dir).expect("claims dir");
        Queue { o, log, seq: AtomicUsize::new(0) }
    }

    fn new_token(&self) -> String {
        let t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        format!("{}-{}-{}-{}", hostname(), std::process::id(), t, self.seq.fetch_add(1, Ordering::SeqCst))
    }

    fn create(&self, path: &Path) -> std::io::Result<String> {
        let token = self.new_token();
        let mut f = OpenOptions::new().write(true).create_new(true).mode(0o644).open(path)?;
        let body = format!(
            "host={}\npid={}\ntoken={}\nstarted={}\n",
            hostname(),
            std::process::id(),
            token,
            now_str()
        );
        f.write_all(body.as_bytes())?;
        f.sync_all()?;
        f.set_modified(SystemTime::now())?;
        Ok(token)
    }

    pub fn try_claim(&self, id: &str, on_reclaim: &dyn Fn(&str)) -> ClaimRes {
        let path = self.o.claims_dir.join(format!("{id}.claim"));
        for _ in 0..3 {
            match self.create(&path) {
                Ok(token) => return ClaimRes::Got(self.start_hb(path, token)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let age = match fs::metadata(&path).and_then(|m| m.modified()) {
                        Ok(m) => SystemTime::now().duration_since(m).unwrap_or(Duration::ZERO),
                        Err(_) => continue, // removed in the meantime -> try to create it again
                    };
                    if age <= self.o.stale {
                        return ClaimRes::Busy;
                    }
                    let grave = self.o.claims_dir.join(format!(
                        "{id}.claim.stale-{}-{}-{}",
                        hostname(),
                        std::process::id(),
                        SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis()
                    ));
                    if fs::rename(&path, &grave).is_ok() {
                        let old_raw = fs::read_to_string(&grave).unwrap_or_default();
                        on_reclaim(&old_raw);
                        let old = old_raw.replace('\n', " ");
                        let age2 = fs::metadata(&grave)
                            .and_then(|m| m.modified())
                            .map(|m| SystemTime::now().duration_since(m).unwrap_or(Duration::ZERO))
                            .unwrap_or(Duration::ZERO);
                        let note = if age2 <= self.o.stale { " (the cleared claim turned out to be alive: its owner will stop as lost)" } else { "" };
                        self.log.say(&format!("reclaim {id}: no heartbeat for {}s, previous [{old}]{note}", age.as_secs()));
                    }
                    // O_EXCL again (if another worker got it first, this becomes Busy)
                }
                Err(e) => {
                    self.log.say(&format!("claim {id} failed: {e}"));
                    return ClaimRes::Busy;
                }
            }
        }
        ClaimRes::Busy
    }

    fn start_hb(&self, path: PathBuf, token: String) -> Claim {
        let lost = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let (p, t, l, s, every) = (path.clone(), token.clone(), lost.clone(), stop.clone(), self.o.heartbeat);
        let log = self.log.clone();
        let hb = std::thread::spawn(move || {
            let mut last = std::time::Instant::now();
            loop {
                std::thread::park_timeout(Duration::from_millis(500));
                if s.load(Ordering::SeqCst) {
                    return;
                }
                if last.elapsed() < every {
                    continue;
                }
                last = std::time::Instant::now();
                if read_token(&p).as_deref() != Some(t.as_str()) {
                    l.store(true, Ordering::SeqCst);
                    log.say(&format!("lost claim {}", p.display()));
                    return;
                }
                let _ = touch(&p);
            }
        });
        crate::guard::claim_held(&path, &token);
        Claim { path, token, lost, stop, hb: Some(hb) }
    }

    /// Process tasks while claiming them. Returns (processed, failed)
    pub fn run_all<T: Task>(&self, tasks: &[T]) -> (usize, usize) {
        let mine: Vec<&T> = tasks
            .iter()
            .enumerate()
            .filter(|(i, _)| self.o.shard.map(|(k, n)| i % n == k).unwrap_or(true))
            .map(|(_, t)| t)
            .collect();
        let taken = AtomicUsize::new(0);
        let done_cnt = AtomicUsize::new(0);
        let failed = AtomicUsize::new(0);
        let cursor = Mutex::new(());
        // revisit tasks held by others: make one pass, and if any are left, wait poll and repeat
        loop {
            let mut pending: Vec<&T> = mine.iter().copied().filter(|t| !t.is_done()).collect();
            if pending.is_empty() {
                break;
            }
            // each worker starts at its own offset, so that many workers do not all race for the same first tasks
            let h = hostname().bytes().fold(std::process::id() as u64 ^ 0x9E37_79B9_7F4A_7C15, |a, b| (a ^ b as u64).wrapping_mul(0x100_0000_01B3));
            let off = (h % pending.len() as u64) as usize;
            pending.rotate_left(off);
            if self.o.max_tasks > 0 && taken.load(Ordering::SeqCst) >= self.o.max_tasks {
                break;
            }
            let next = AtomicUsize::new(0);
            let busy = AtomicUsize::new(0);
            std::thread::scope(|sc| {
                for _ in 0..self.o.slots.max(1) {
                    sc.spawn(|| loop {
                        let i = {
                            let _g = cursor.lock().unwrap();
                            next.fetch_add(1, Ordering::SeqCst)
                        };
                        crate::guard::gate();
                        if i >= pending.len() || crate::guard::stopping() {
                            return;
                        }
                        let t = pending[i];
                        if t.is_done() {
                            continue;
                        }
                        if self.o.max_tasks > 0 && taken.load(Ordering::SeqCst) >= self.o.max_tasks {
                            return;
                        }
                        let id = t.id();
                        match self.try_claim(&id, &|old| t.on_reclaim(old)) {
                            ClaimRes::Busy => {
                                busy.fetch_add(1, Ordering::SeqCst);
                            }
                            ClaimRes::Got(c) => {
                                // someone else may have finished it right before we claimed it
                                if t.is_done() {
                                    c.release();
                                    continue;
                                }
                                if self.o.max_tasks > 0 && taken.fetch_add(1, Ordering::SeqCst) >= self.o.max_tasks {
                                    c.release();
                                    return;
                                } else if self.o.max_tasks == 0 {
                                    taken.fetch_add(1, Ordering::SeqCst);
                                }
                                self.log.say(&format!("start {id}"));
                                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| t.run(&c)));
                                match r {
                                    Ok(Ok(msg)) => {
                                        done_cnt.fetch_add(1, Ordering::SeqCst);
                                        self.log.say(&format!("done {id}: {msg}"));
                                    }
                                    Ok(Err(e)) => {
                                        failed.fetch_add(1, Ordering::SeqCst);
                                        self.log.say(&format!("FAIL {id}: {e}"));
                                    }
                                    Err(_) => {
                                        failed.fetch_add(1, Ordering::SeqCst);
                                        self.log.say(&format!("PANIC {id}"));
                                    }
                                }
                                c.release();
                            }
                        }
                    });
                }
            });
            if failed.load(Ordering::SeqCst) > 0 && busy.load(Ordering::SeqCst) == 0 {
                // a failed task would most likely fail again: do not loop forever
                break;
            }
            if !self.o.wait {
                break;
            }
            let left = mine.iter().filter(|t| !t.is_done()).count();
            if left == 0 {
                break;
            }
            if busy.load(Ordering::SeqCst) == 0 && failed.load(Ordering::SeqCst) > 0 {
                break;
            }
            self.log.say(&format!("{left} tasks left (held by others): checking again in {}s", self.o.poll.as_secs()));
            std::thread::sleep(self.o.poll);
        }
        (done_cnt.load(Ordering::SeqCst), failed.load(Ordering::SeqCst))
    }
}
