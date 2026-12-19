//! Offline Marin evaluation overlap. See python/dedup_decontam.py for the reference.
use crate::{
    blake2b::b2b64,
    dedup::{text_array, texts},
    pystr::{is_alpha, is_py_whitespace},
    queue::{Claim, Log, Queue, QueueOpts, Task},
};
use arrow::{
    array::{ArrayRef, Float64Array, StringArray},
    datatypes::DataType,
    record_batch::RecordBatch,
};
use parquet::arrow::{arrow_reader::ParquetRecordBatchReaderBuilder, ArrowWriter, ProjectionMask};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const GLOBAL: u64 = 1_000_000;
const LOCAL: u64 = 5000;
const MULT: u128 = 47026247687942121848144207491837418733;
const N: usize = 13;

#[derive(Debug)]
struct Bloom(Vec<u8>);
impl Bloom {
    fn size(cap: usize) -> usize {
        let bits = -(cap as f64) * 1e-9f64.ln() / 2f64.ln().powi(2);
        (bits as usize).div_ceil(8)
    }
    fn positions(h: u64, bits: u64) -> impl Iterator<Item = usize> {
        let mut x = h as u128;
        (0..29).map(move |_| {
            x = x.wrapping_mul(MULT).wrapping_add(1);
            ((x >> 32) as u64 % bits) as usize
        })
    }
    fn add(&mut self, h: u64) {
        for i in Self::positions(h, self.0.len() as u64 * 8) {
            self.0[i >> 3] |= 1 << (i & 7);
        }
    }
    fn has(&self, h: u64) -> bool {
        Self::positions(h, self.0.len() as u64 * 8).all(|i| self.0[i >> 3] & (1 << (i & 7)) != 0)
    }
}

#[derive(Default)]
pub struct Scratch {
    // Observed exclusions during the decision (the scan can short-circuit).
    pub df_common: bool,
    pub df_local: bool,
    buf: Vec<u8>,
    windows: Vec<(usize, usize)>,
}
impl Scratch {
    // Index slices of one normalized UTF-8 buffer. A window is valid iff its
    // start precedes the end of the last alphabetic token.
    fn prepare(&mut self, s: &str, short: bool) -> bool {
        self.buf.clear();
        let mut starts = [0; N];
        let mut n = 0;
        self.windows.clear();
        let mut alpha = 0;
        for w in s.split(is_py_whitespace).filter(|w| !w.is_empty()) {
            starts[n % N] = self.buf.len();
            n += 1;
            self.buf.extend_from_slice(w.as_bytes());
            self.buf.push(b' ');
            if w.chars().any(is_alpha) {
                alpha = n;
            }
            if n >= N && alpha > n - N {
                self.windows.push((starts[n % N], self.buf.len() - 1));
            }
        }
        if short && (3..N).contains(&n) && alpha > 0 {
            self.windows.push((0, self.buf.len() - 1));
        }
        n >= N
    }
    fn hashes(&self, mut visit: impl FnMut(u64) -> bool) {
        crate::blake2b::windows::<8>(
            crate::dedup::simd_level() == 2,
            &self.buf,
            &self.windows,
            |h| visit(h.swap_bytes()),
        );
    }
    fn features(&mut self, text: &str, mut emit: impl FnMut(u64)) {
        let mut long = false;
        for p in text.split("\n\n") {
            self.prepare(p, false);
            long |= !self.windows.is_empty();
            self.hashes(|h| {
                emit(h);
                true
            });
        }
        if !long {
            self.prepare(text, true);
            self.hashes(|h| {
                emit(h);
                true
            });
        }
    }
}
#[derive(Default, Serialize, Deserialize, Debug, Clone)]
struct Df {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_map: Option<BTreeMap<String, String>>,
    common: BTreeSet<u64>,
    local: BTreeMap<String, BTreeSet<u64>>,
}
#[derive(Debug, Serialize, Deserialize, Clone)]
struct Spec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unmapped_rows: Option<u64>,
    version: u32,
    source_col: Option<String>,
    text_col: String,
    capacity: usize,
    bloom: u64,
    df: u64,
    files: u64,
}
#[derive(Debug)]
pub struct Index {
    spec: Spec,
    bloom: Bloom,
    df: Df,
}
impl Df {
    fn group<'a>(
        &'a self,
        col: Option<&str>,
        value: Option<&'a str>,
        misses: Option<&AtomicU64>,
    ) -> &'a str {
        if let Some(map) = &self.source_map {
            if let Some(key) = value.and_then(|v| map.get(v)) {
                return key;
            }
            if let Some(n) = misses {
                n.fetch_add(1, Ordering::Relaxed);
            }
        }
        source(col, value)
    }
}

fn read_map(path: &str) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for (i, line) in fs::read_to_string(path)?.lines().enumerate() {
        let invalid = || {
            format!(
                "expected unique raw value and group key at {path}:{}",
                i + 1
            )
        };
        let (raw, key) = line.split_once('\t').ok_or_else(invalid)?;
        if raw.is_empty()
            || key.is_empty()
            || key.contains('\t')
            || map.insert(raw.into(), key.into()).is_some()
        {
            return Err(invalid().into());
        }
    }
    Ok(map)
}

type Hit = (&'static str, f64);
impl Index {
    pub fn load(dir: &Path) -> Result<Self> {
        let spec: Spec = serde_json::from_slice(&fs::read(dir.join("index.json"))?)?;
        let b = fs::read(dir.join("bloom"))?;
        let d = fs::read(dir.join("df.json"))?;
        if spec.version != 1
            || b.len() != Bloom::size(spec.capacity)
            || b.is_empty()
            || b2b64(&b) != spec.bloom
            || b2b64(&d) != spec.df
        {
            return Err("corrupt decontam index".into());
        }
        Ok(Self {
            spec,
            bloom: Bloom(b),
            df: serde_json::from_slice(&d)?,
        })
    }
    pub fn for_export(dir: &Path, artifact: Option<&Path>) -> Result<Self> {
        let mut index = Self::load(dir)?;
        if let Some(path) = artifact {
            let df = fs::read(path)?;
            let descriptor = path.with_file_name("index.json");
            if descriptor.exists() {
                let spec: Spec = serde_json::from_slice(&fs::read(descriptor)?)?;
                if spec.bloom != index.spec.bloom || spec.df != b2b64(&df) || spec.version != 1 {
                    return Err("DF artifact does not match evaluation Bloom".into());
                }
                index.spec.source_col = spec.source_col;
            }
            index.spec.df = b2b64(&df);
            index.df = serde_json::from_slice(&df)?;
        }
        Ok(index)
    }

    pub fn fingerprint(&self) -> (u64, u64, Option<&str>) {
        (self.spec.bloom, self.spec.df, self.column())
    }

    pub fn column(&self) -> Option<&str> {
        self.spec.source_col.as_deref()
    }
    pub fn check(&self, sc: &mut Scratch, text: &str, value: Option<&str>) -> Option<Hit> {
        sc.df_common = false;
        sc.df_local = false;
        let src = self.df.group(self.column(), value, None);
        let local = self.df.local.get(src);
        let mut total = 0;
        let mut hits = 0;
        let mut long = false;
        let mut paras = text.split("\n\n").filter(|p| !p.is_empty()).peekable();
        let mut first = true;
        while let Some(p) = paras.next() {
            let single = first && paras.peek().is_none();
            first = false;
            let full = sc.prepare(p, true);
            let (n, m, distinct) = self.overlap(sc, local);
            if full {
                long |= !sc.windows.is_empty();
                total += n;
                hits += m;
            }
            if m > 0 && 2 * m >= n && (distinct || single && n == 1) {
                return Some(("paragraph", m as f64 / n as f64));
            }
            if single {
                return None;
            }
        }
        if long {
            return (total == 1 && hits == 1).then_some(("single_long", 1.));
        }
        sc.prepare(text, true);
        let (n, m, distinct) = self.overlap(sc, local);
        if m > 0 && 2 * m >= n && (distinct || n == 1) {
            Some(("record", m as f64 / n as f64))
        } else {
            None
        }
    }
    fn overlap(&self, sc: &mut Scratch, local: Option<&BTreeSet<u64>>) -> (usize, usize, bool) {
        let (mut n, mut m, mut first, mut distinct) = (0, 0, None, false);
        let mut seen = (false, false);
        let mut batch = [0u64; 16];
        let mut used = 0;
        let mut left = sc.windows.len();
        let bits = self.bloom.0.len() as u64 * 8;
        sc.hashes(|h| {
            batch[used] = h;
            used += 1;
            left -= 1;
            // Overlap independent Bloom misses. A prefetch is only a hint,
            // every bit is tested with the reference LCG below.
            #[cfg(target_arch = "x86_64")]
            if sc.windows.len() >= 8 {
                for bit in Bloom::positions(h, bits).take(2) {
                    unsafe {
                        std::arch::x86_64::_mm_prefetch::<3>(
                            self.bloom.0.as_ptr().add(bit >> 3).cast(),
                        );
                    }
                }
            }
            if used == batch.len() || left == 0 {
                for &h in &batch[..used] {
                    if self.bloom.has(h) {
                        let common = self.df.common.contains(&h);
                        let local_hit = local.is_some_and(|x| x.contains(&h));
                        if common || local_hit {
                            seen.0 |= common;
                            seen.1 |= local_hit;
                            continue;
                        }
                        m += 1;
                        distinct |= *first.get_or_insert(h) != h;
                    }
                    n += 1;
                }
                used = 0;
            }
            // DF only removes hits. A strict majority of misses cannot recover,
            // and any miss rules out the single-long fallback.
            2 * (n - m) <= sc.windows.len()
        });
        sc.df_common |= seen.0;
        sc.df_local |= seen.1;
        (n, m, distinct)
    }
}
pub(crate) fn source<'a>(col: Option<&str>, value: Option<&'a str>) -> &'a str {
    let Some(col) = col else { return "all" };
    let Some(s) = value else { return "None" };
    if col == "bucket" {
        if let Some((i, _)) = s.match_indices('/').nth(1) {
            return &s[..i];
        }
    }
    s
}

#[derive(Serialize, Deserialize)]
struct Input {
    path: PathBuf,
    size: u64,
    modified: std::time::SystemTime,
}
impl Input {
    fn verify(&self) -> Result<()> {
        let meta = self.path.metadata()?;
        if meta.len() != self.size || meta.modified()? != self.modified {
            return Err(format!("changed input {}", self.path.display()).into());
        }
        Ok(())
    }
}
fn files(path: &Path, eval: bool, out: &mut Vec<Input>) -> Result<()> {
    if !path.exists() {
        return Err(format!("missing input {}", path.display()).into());
    }
    if path.is_dir() {
        for item in fs::read_dir(path)? {
            let item = item?;
            if !item.file_name().to_string_lossy().starts_with('.') {
                files(&item.path(), eval, out)?;
            }
        }
    } else if !path.file_name().unwrap().to_string_lossy().starts_with('.')
        && (path.extension().is_some_and(|s| s == "parquet")
            || eval && path.extension().is_some_and(|s| s == "jsonl"))
    {
        let meta = path.metadata()?;
        out.push(Input {
            path: path.to_owned(),
            size: meta.len(),
            modified: meta.modified()?,
        });
    }
    Ok(())
}
fn batches(
    path: &Path,
    cols: &[&str],
    mut visit: impl FnMut(RecordBatch) -> Result<()>,
) -> Result<()> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    let roots = cols
        .iter()
        .map(|c| builder.schema().index_of(c))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mask = ProjectionMask::roots(builder.parquet_schema(), roots);
    for b in builder
        .with_projection(mask)
        .with_batch_size(4096)
        .build()?
    {
        visit(b?)?;
    }
    Ok(())
}
fn string(b: &RecordBatch, name: &str) -> Result<ArrayRef> {
    Ok(arrow::compute::cast(
        b.column_by_name(name).ok_or("missing column")?,
        &DataType::Utf8,
    )?)
}
fn make_bloom(path: &Path, cap: usize) -> Result<Bloom> {
    let mut inputs = vec![];
    files(path, true, &mut inputs)?;
    let mut bloom = Bloom(vec![0; Bloom::size(cap)]);
    let mut count = 0u64;
    let mut add = |h| {
        bloom.add(h);
        count += 1;
    };
    let mut sc = Scratch::default();
    for input in inputs {
        let p = &input.path;
        if p.extension().unwrap() == "jsonl" {
            for line in BufReader::new(File::open(p)?).lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let row: serde_json::Value = serde_json::from_str(&line)?;
                sc.features(row["text"].as_str().ok_or("missing eval text")?, &mut add);
            }
        } else {
            batches(p, &["text"], |b| {
                let a = text_array(b.column(0))?;
                let tx = texts(&a);
                let chunks: Vec<Vec<u64>> = (0..b.num_rows())
                    .into_par_iter()
                    .chunks(128)
                    .map(|rows| {
                        let mut s = Scratch::default();
                        let mut v = vec![];
                        for i in rows {
                            s.features(tx.get(i).unwrap_or(""), |h| v.push(h));
                        }
                        v
                    })
                    .collect();
                for v in chunks {
                    v.into_iter().for_each(&mut add);
                }
                Ok(())
            })?;
        }
    }
    if count == 0 {
        return Err("no evaluation features".into());
    }
    println!("eval features {count}");
    Ok(bloom)
}
#[derive(Default)]
struct Stats {
    n: u64,
    df: HashMap<u64, (u64, u64)>,
}
type Counts = HashMap<String, Stats>;
fn merge(mut a: Counts, b: Counts) -> Counts {
    for (s, v) in b {
        let r = a.entry(s).or_default();
        r.n += v.n;
        for (h, (x, y)) in v.df {
            let e = r.df.entry(h).or_default();
            e.0 += x;
            e.1 += y;
        }
    }
    a
}
fn entry<'a, T: Default>(m: &'a mut HashMap<String, T>, k: &str) -> &'a mut T {
    if !m.contains_key(k) {
        m.insert(k.to_owned(), T::default());
    }
    m.get_mut(k).unwrap()
}
fn sample(
    path: &Path,
    spec: &Spec,
    df: &Df,
    mut pos: HashMap<String, u64>,
    bloom: &Bloom,
) -> Result<Counts> {
    let mut counts = Counts::new();
    let col = spec.source_col.as_deref();
    let mut names = vec![spec.text_col.as_str()];
    names.extend(col);
    batches(path, &names, |b| {
        let values = col.map(|c| string(&b, c)).transpose()?;
        let values = values.as_ref().map(texts);
        let data = text_array(b.column_by_name(&spec.text_col).unwrap())?;
        let tx = texts(&data);
        let mut rows = Vec::new();
        for i in 0..b.num_rows() {
            let s = df.group(col, values.as_ref().and_then(|v| v.get(i)), None);
            if let Some(p) = pos.get_mut(s) {
                *p += 1;
                if *p <= GLOBAL {
                    if let Some(t) = tx.get(i).filter(|t| !t.is_empty()) {
                        rows.push((s, t, *p <= LOCAL));
                    }
                }
            }
        }
        let stats = rows
            .par_chunks(256)
            .map(|chunk| {
                let mut sc = Scratch::default();
                let mut stats = Counts::new();
                let mut matches = Vec::new();
                for &(s, t, local) in chunk {
                    let r = entry(&mut stats, s);
                    r.n += local as u64;
                    matches.clear();
                    sc.features(t, |h| {
                        if bloom.has(h) {
                            matches.push(h)
                        }
                    });
                    matches.sort_unstable();
                    matches.dedup();
                    for &h in &matches {
                        let x = r.df.entry(h).or_default();
                        x.0 += 1;
                        x.1 += local as u64;
                    }
                }
                stats
            })
            .reduce(Counts::new, merge);
        counts = merge(std::mem::take(&mut counts), stats);
        Ok(())
    })?;
    Ok(counts)
}
fn sizes_of(f: &Input, spec: &Spec, df: &Df, misses: &AtomicU64) -> Result<HashMap<String, u64>> {
    f.verify()?;
    let mut sizes = HashMap::new();
    if let Some(c) = spec.source_col.as_deref() {
        batches(&f.path, &[c], |b| {
            let a = string(&b, c)?;
            let v = texts(&a);
            for i in 0..b.num_rows() {
                *entry(&mut sizes, df.group(Some(c), v.get(i), Some(misses))) += 1;
            }
            Ok(())
        })?;
    } else {
        sizes.insert(
            "all".to_owned(),
            ParquetRecordBatchReaderBuilder::try_new(File::open(&f.path)?)?
                .metadata()
                .file_metadata()
                .num_rows() as u64,
        );
    }
    Ok(sizes)
}
// Rows of each source before this file, for sources still below GLOBAL. Files must be visited in sorted order.
fn starts(pos: &mut HashMap<String, u64>, size: HashMap<String, u64>) -> HashMap<String, u64> {
    let mut start = HashMap::new();
    for (s, n) in size {
        let p = entry(pos, &s);
        if *p < GLOBAL {
            start.insert(s, *p);
        }
        *p += n;
    }
    start
}
fn finish(all: Counts, pos: &HashMap<String, u64>, mut df: Df) -> Df {
    let mut total = HashMap::<u64, (u64, u64)>::new();
    for (s, stats) in all {
        let min = 5.max(stats.n / 200);
        let mut local = BTreeSet::new();
        for (h, (n, k)) in stats.df {
            let e = total.entry(h).or_default();
            e.0 += n;
            e.1 += 1;
            if k >= min {
                local.insert(h);
            }
        }
        if stats.n > 0 {
            df.local.insert(s, local);
        }
    }
    df.common = total
        .into_iter()
        .filter_map(|(h, (n, k))| (n >= 50 && k >= 3).then_some(h))
        .collect();
    println!(
        "sources {} DF rows {} common {} local {}",
        pos.len(),
        pos.values().map(|&n| n.min(GLOBAL)).sum::<u64>(),
        df.common.len(),
        df.local.values().map(BTreeSet::len).sum::<usize>()
    );
    df
}
fn prepare(inputs: &[Input], spec: &mut Spec, bloom: &Bloom, df: Df) -> Result<Df> {
    let misses = AtomicU64::new(0);
    let mut pos = HashMap::<String, u64>::new();
    let mut all = Counts::new();
    for group in inputs.chunks(256) {
        // Preserve sorted file order even when workers finish out of order.
        let sizes: Vec<HashMap<String, u64>> = group
            .par_iter()
            .map(|f| sizes_of(f, spec, &df, &misses))
            .collect::<Result<_>>()?;
        let mut jobs = vec![];
        for (f, size) in group.iter().zip(sizes) {
            let start = starts(&mut pos, size);
            if !start.is_empty() {
                jobs.push((&f.path, start));
            }
        }
        for stats in jobs
            .into_par_iter()
            .map(|(path, p)| sample(path, spec, &df, p, bloom))
            .collect::<Result<Vec<_>>>()?
        {
            all = merge(all, stats);
        }
    }
    spec.unmapped_rows = df.source_map.as_ref().map(|_| misses.into_inner());
    Ok(finish(all, &pos, df))
}

// ---- Distributed build (--work DIR): any number of processes on hosts sharing DIR cooperate through claim queues.
// Stages: bloom (one task) -> per-chunk source row counts -> per-chunk DF samples -> merge (one task, writes the index).
// Sums are order independent and file order is fixed by sorting, so the index is byte identical to a single-process build.
const CHUNK: usize = 64;

fn write_atomic(path: &Path, data: &[u8], claim: &Claim) -> std::result::Result<(), String> {
    let tmp = path.with_extension(format!("{}.{}.tmp", crate::queue::hostname(), std::process::id()));
    fs::write(&tmp, data).map_err(|e| e.to_string())?;
    if !claim.check_owned() {
        let _ = fs::remove_file(&tmp);
        return Err("claim lost".into());
    }
    fs::rename(&tmp, path).map_err(|e| e.to_string())
}

fn put(out: &mut Vec<u8>, x: u64) {
    out.extend_from_slice(&x.to_le_bytes());
}
fn encode(counts: &Counts) -> Vec<u8> {
    let mut out = Vec::new();
    let mut keys: Vec<_> = counts.keys().collect();
    keys.sort();
    put(&mut out, keys.len() as u64);
    for k in keys {
        let st = &counts[k];
        put(&mut out, k.len() as u64);
        out.extend_from_slice(k.as_bytes());
        put(&mut out, st.n);
        put(&mut out, st.df.len() as u64);
        let mut hs: Vec<_> = st.df.iter().collect();
        hs.sort_unstable();
        for (&h, &(x, y)) in hs {
            put(&mut out, h);
            put(&mut out, x);
            put(&mut out, y);
        }
    }
    out
}
fn take<'a>(data: &'a [u8], i: &mut usize, n: usize) -> Result<&'a [u8]> {
    let b = data.get(*i..*i + n).ok_or("truncated DF counts")?;
    *i += n;
    Ok(b)
}
fn get(data: &[u8], i: &mut usize) -> Result<u64> {
    Ok(u64::from_le_bytes(take(data, i, 8)?.try_into().unwrap()))
}
fn decode(data: &[u8]) -> Result<Counts> {
    let mut i = 0;
    let mut counts = Counts::new();
    for _ in 0..get(data, &mut i)? {
        let len = get(data, &mut i)? as usize;
        let name = std::str::from_utf8(take(data, &mut i, len)?)?.to_owned();
        let st = entry(&mut counts, &name);
        st.n = get(data, &mut i)?;
        let m = get(data, &mut i)? as usize;
        st.df.reserve(m);
        for _ in 0..m {
            let (h, x, y) = (get(data, &mut i)?, get(data, &mut i)?, get(data, &mut i)?);
            st.df.insert(h, (x, y));
        }
    }
    if i != data.len() {
        return Err("trailing bytes in DF counts".into());
    }
    Ok(counts)
}

#[derive(Serialize, Deserialize)]
struct ChunkSizes {
    files: Vec<Vec<(String, u64)>>,
    misses: u64,
}

struct Work<'a> {
    kind: &'static str,
    chunk: usize,
    out: PathBuf,
    run: Box<dyn Fn() -> Result<Vec<u8>> + Send + Sync + 'a>,
}
impl Task for Work<'_> {
    fn id(&self) -> String {
        format!("{}-{:06}", self.kind, self.chunk)
    }
    fn is_done(&self) -> bool {
        self.out.is_file()
    }
    fn run(&self, claim: &Claim) -> std::result::Result<String, String> {
        let data = (self.run)().map_err(|e| format!("{}: {e}", self.id()))?;
        write_atomic(&self.out, &data, claim)?;
        Ok(format!("{} bytes", data.len()))
    }
}

struct Opts {
    slots: usize,
    stale: Duration,
    heartbeat: Duration,
    poll: Duration,
}
fn queue(work: &Path, stage: &str, o: &Opts, slots: usize) -> Queue {
    Queue::new(
        QueueOpts {
            claims_dir: work.join("claims").join(stage),
            slots,
            max_tasks: 0,
            shard: None,
            wait: true,
            stale: o.stale,
            heartbeat: o.heartbeat,
            poll: o.poll,
        },
        Arc::new(Log::open(&work.join("logs"))),
    )
}
fn all_done(q: &Queue, tasks: &[Work], stage: &str) -> Result<()> {
    let (_, failed) = q.run_all(tasks);
    if failed > 0 || tasks.iter().any(|t| !t.is_done()) {
        return Err(format!("decontam build stage {stage} failed").into());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_work(
    work: &Path,
    dir: &Path,
    inputs: &[Input],
    manifest: &[u8],
    mut spec: Spec,
    df: Df,
    eval: (Option<&String>, Option<&String>),
    o: &Opts,
) -> Result<()> {
    let t = Instant::now();
    for sub in ["sizes", "counts"] {
        fs::create_dir_all(work.join(sub))?;
    }
    // Every cooperating process must agree on the inputs and settings.
    let key = serde_json::to_vec(&(
        &spec.capacity,
        &spec.source_col,
        &spec.text_col,
        spec.files,
        &df.source_map,
        eval,
        CHUNK,
    ))?;
    let tmp = work.join(format!(".{}.{}.tmp", crate::queue::hostname(), std::process::id()));
    fs::write(&tmp, &key)?;
    let stamp = work.join("build.json");
    if let Err(e) = fs::hard_link(&tmp, &stamp) {
        if e.kind() != std::io::ErrorKind::AlreadyExists {
            return Err(e.into());
        }
    }
    fs::remove_file(tmp)?;
    if fs::read(&stamp)? != key {
        return Err("work directory belongs to a different decontam build".into());
    }
    let cap = spec.capacity;
    let bloom_path = work.join("bloom");
    let bloom_task = Work {
        kind: "bloom",
        chunk: 0,
        out: bloom_path.clone(),
        run: Box::new(move || {
            let b = match eval {
                (Some(p), None) => make_bloom(Path::new(p), cap)?,
                (None, Some(p)) => Bloom(fs::read(p)?),
                _ => return Err("provide --eval or --eval-index".into()),
            };
            Ok(b.0)
        }),
    };
    all_done(&queue(work, "bloom", o, 1), std::slice::from_ref(&bloom_task), "bloom")?;
    let bloom = Bloom(fs::read(&bloom_path)?);
    if bloom.0.len() != Bloom::size(cap) {
        return Err("Bloom size mismatch".into());
    }
    spec.bloom = b2b64(&bloom.0);
    println!("Bloom ready {:.3}s", t.elapsed().as_secs_f64());

    let chunks: Vec<&[Input]> = inputs.chunks(CHUNK).collect();
    let (spec_ref, df_ref, bloom_ref) = (&spec, &df, &bloom);
    let sizes: Vec<Work> = chunks
        .iter()
        .enumerate()
        .map(|(k, group)| Work {
            kind: "sizes",
            chunk: k,
            out: work.join("sizes").join(format!("{k:06}.json")),
            run: Box::new(move || {
                let misses = AtomicU64::new(0);
                let files = group
                    .par_iter()
                    .map(|f| {
                        let mut v: Vec<_> = sizes_of(f, spec_ref, df_ref, &misses)?.into_iter().collect();
                        v.sort();
                        Ok(v)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(serde_json::to_vec(&ChunkSizes { files, misses: misses.into_inner() })?)
            }),
        })
        .collect();
    all_done(&queue(work, "sizes", o, o.slots), &sizes, "sizes")?;
    println!("sizes ready {:.3}s", t.elapsed().as_secs_f64());

    let mut pos = HashMap::<String, u64>::new();
    let mut misses = 0;
    let mut jobs: Vec<Vec<(usize, HashMap<String, u64>)>> = vec![];
    for (k, task) in sizes.iter().enumerate() {
        let c: ChunkSizes = serde_json::from_slice(&fs::read(&task.out)?)?;
        if c.files.len() != chunks[k].len() {
            return Err(format!("{}: wrong file count", task.out.display()).into());
        }
        misses += c.misses;
        let mut chunk_jobs = vec![];
        for (j, size) in c.files.into_iter().enumerate() {
            let start = starts(&mut pos, size.into_iter().collect());
            if !start.is_empty() {
                chunk_jobs.push((j, start));
            }
        }
        jobs.push(chunk_jobs);
    }
    let samples: Vec<Work> = jobs
        .into_iter()
        .enumerate()
        .filter(|(_, v)| !v.is_empty())
        .map(|(k, v)| {
            let group = chunks[k];
            Work {
                kind: "counts",
                chunk: k,
                out: work.join("counts").join(format!("{k:06}.bin")),
                run: Box::new(move || {
                    let all = v
                        .par_iter()
                        .map(|(j, p)| sample(&group[*j].path, spec_ref, df_ref, p.clone(), bloom_ref))
                        .try_reduce(Counts::new, |a, b| Ok(merge(a, b)))?;
                    Ok(encode(&all))
                }),
            }
        })
        .collect();
    all_done(&queue(work, "counts", o, o.slots), &samples, "counts")?;
    println!("samples ready {:.3}s", t.elapsed().as_secs_f64());

    let outs: Vec<PathBuf> = samples.iter().map(|w| w.out.clone()).collect();
    let pos_ref = &pos;
    let merge_task = MergeTask {
        dir,
        run: Box::new(move || {
            let mut all = Counts::new();
            for p in &outs {
                all = merge(all, decode(&fs::read(p)?)?);
            }
            let mut spec = Spec { unmapped_rows: None, ..spec_ref.clone() };
            spec.unmapped_rows = df_ref.source_map.as_ref().map(|_| misses);
            let df = finish(all, pos_ref, df_ref.clone());
            let d = serde_json::to_vec(&df)?;
            spec.df = b2b64(&d);
            let tmp = dir.with_file_name(format!(
                ".{}.{}.{}.tmp",
                dir.file_name().unwrap().to_string_lossy(),
                crate::queue::hostname(),
                std::process::id()
            ));
            fs::create_dir(&tmp)?;
            fs::write(tmp.join("bloom"), &bloom_ref.0)?;
            fs::write(tmp.join("files.json"), manifest)?;
            fs::write(tmp.join("df.json"), d)?;
            fs::write(tmp.join("index.json"), serde_json::to_vec(&spec)?)?;
            Ok(tmp)
        }),
    };
    all_done_merge(&queue(work, "merge", o, 1), &merge_task)?;
    println!("build {:.3}s", t.elapsed().as_secs_f64());
    Ok(())
}

struct MergeTask<'a> {
    dir: &'a Path,
    run: Box<dyn Fn() -> Result<PathBuf> + Send + Sync + 'a>,
}
impl Task for MergeTask<'_> {
    fn id(&self) -> String {
        "merge".into()
    }
    fn is_done(&self) -> bool {
        self.dir.join("index.json").is_file()
    }
    fn run(&self, claim: &Claim) -> std::result::Result<String, String> {
        let tmp = (self.run)().map_err(|e| format!("merge: {e}"))?;
        if !claim.check_owned() {
            let _ = fs::remove_dir_all(&tmp);
            return Err("claim lost".into());
        }
        // A directory rename is atomic: the index appears complete or not at all.
        fs::rename(&tmp, self.dir).map_err(|e| format!("merge: {e}"))?;
        Ok("index written".into())
    }
}
fn all_done_merge(q: &Queue, task: &MergeTask) -> Result<()> {
    let (_, failed) = q.run_all(std::slice::from_ref(task));
    if failed > 0 || !task.is_done() {
        return Err("decontam build stage merge failed".into());
    }
    Ok(())
}
struct Scan<'a> {
    input: &'a Input,
    index: &'a Index,
    out: PathBuf,
    id: &'a str,
    row_col: Option<&'a str>,
    rows: &'a AtomicU64,
}
impl Scan<'_> {
    fn scan(&self, claim: &Claim) -> Result<String> {
        let spec = &self.index.spec;
        let col = self.index.column();
        let mut names = vec![self.id, spec.text_col.as_str()];
        names.extend(col);
        let mut hits = vec![];
        let mut n = 0;
        self.input.verify()?;
        batches(&self.input.path, &names, |b| {
            let a = text_array(b.column_by_name(&spec.text_col).unwrap())?;
            let tx = texts(&a);
            let values = col.map(|c| string(&b, c)).transpose()?;
            let v = values.as_ref().map(texts);
            let ids = string(&b, self.id)?;
            let ids = texts(&ids);
            n += b.num_rows();
            let matched: Vec<_> = (0..b.num_rows())
                .into_par_iter()
                .with_min_len(64)
                .map_init(Scratch::default, |sc, i| {
                    let val = v.as_ref().and_then(|x| x.get(i));
                    self.index
                        .check(sc, tx.get(i).unwrap_or(""), val)
                        .map(|(r, f)| (i, self.index.df.group(col, val, None), r, f))
                })
                .flatten()
                .collect();
            for (i, s, r, f) in matched {
                let id = ids
                    .get(i)
                    .filter(|x| !x.is_empty() && !x.contains(['\r', '\n']))
                    .ok_or("invalid drop ID")?;
                hits.push((
                    id.to_owned(),
                    s.to_owned(),
                    r,
                    f,
                    (n - b.num_rows() + i) as u64,
                ));
            }
            Ok(())
        })?;
        self.input.verify()?;
        let mut columns = vec![
            (
                "id",
                Arc::new(StringArray::from_iter_values(hits.iter().map(|x| &x.0))) as ArrayRef,
            ),
            (
                "source",
                Arc::new(StringArray::from_iter_values(hits.iter().map(|x| &x.1))) as ArrayRef,
            ),
            (
                "reason",
                Arc::new(StringArray::from_iter_values(hits.iter().map(|x| x.2))) as ArrayRef,
            ),
            (
                "score",
                Arc::new(Float64Array::from_iter_values(hits.iter().map(|x| x.3))) as ArrayRef,
            ),
        ];
        if let Some(name) = self.row_col {
            columns.push((
                name,
                Arc::new(arrow::array::UInt64Array::from_iter_values(
                    hits.iter().map(|x| x.4),
                )),
            ));
        }
        let arr = RecordBatch::try_from_iter(columns)?;
        let tmp = self.out.with_extension(format!(
            "{}.{}.tmp",
            crate::queue::hostname(),
            std::process::id()
        ));
        let mut w = ArrowWriter::try_new(File::create(&tmp)?, arr.schema(), None)?;
        w.write(&arr)?;
        w.close()?;
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        fs::rename(tmp, &self.out)?;
        self.rows.fetch_add(n as u64, Ordering::Relaxed);
        Ok(format!("{n} rows, {} flags", hits.len()))
    }
}
impl Task for Scan<'_> {
    fn id(&self) -> String {
        self.out.file_stem().unwrap().to_string_lossy().into_owned()
    }
    fn is_done(&self) -> bool {
        self.out.is_file()
    }
    fn run(&self, claim: &Claim) -> std::result::Result<String, String> {
        self.scan(claim)
            .map_err(|e| format!("{}: {e}", self.input.path.display()))
    }
}

pub fn run(args: &[String]) -> Result<()> {
    let t = Instant::now();
    let mode = args.first().ok_or("expected build or scan")?;
    let m = crate::parse(&args[1..]);
    for key in m.keys() {
        let allowed = match mode.as_str() {
            "build" => matches!(
                key.as_str(),
                "input"
                    | "capacity"
                    | "eval"
                    | "eval-index"
                    | "text-col"
                    | "source-col"
                    | "source-map"
                    | "work"
                    | "slots"
                    | "stale-sec"
                    | "heartbeat-sec"
                    | "poll-sec"
            ),
            "scan" => matches!(
                key.as_str(),
                "out"
                    | "slots"
                    | "id-col"
                    | "row-col"
                    | "no-wait"
                    | "max-tasks"
                    | "stale-sec"
                    | "heartbeat-sec"
                    | "poll-sec"
            ),
            _ => false,
        };
        if !allowed && !matches!(key.as_str(), "threads" | "index" | "background") {
            return Err(format!("unexpected option --{key} for decontam {mode}").into());
        }
    }
    let threads = crate::num(&m, "threads", 16);
    let slots = crate::num(&m, "slots", threads.div_ceil(2).clamp(1, 32));
    if threads == 0 || slots == 0 {
        return Err("threads and slots must be positive".into());
    }
    if m.contains_key("background") {
        // before any worker thread exists: rayon threads inherit SCHED_IDLE and only use CPU that others leave idle
        eprintln!("{}", crate::guard::lower_priority());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let dir = Path::new(crate::req(&m, "index"));
    match mode.as_str() {
        "build" => {
            let cap = crate::num(&m, "capacity", 50_000_000);
            if cap == 0 {
                return Err("zero capacity".into());
            }
            let mut inputs = vec![];
            let root = std::env::current_dir()?.join(crate::req(&m, "input"));
            files(&root, false, &mut inputs)?;
            inputs.sort_by(|a, b| a.path.cmp(&b.path));
            let first = inputs.first().ok_or("no completed Parquet files")?;
            let schema = ParquetRecordBatchReaderBuilder::try_new(File::open(&first.path)?)?;
            let col = match m.get("source-col").map(String::as_str) {
                Some("none") => None,
                Some(c) => Some(c.to_owned()),
                None => schema
                    .schema()
                    .index_of("bucket")
                    .ok()
                    .map(|_| "bucket".to_owned()),
            };
            let manifest = serde_json::to_vec(&inputs)?;
            let work = m.get("work").map(Path::new);
            if work.is_some() && dir.join("index.json").is_file() {
                println!("index already built");
                return Ok(());
            }
            if dir.exists() {
                return Err("index directory already exists".into());
            }
            if let Some(work) = work {
                let mut df = Df::default();
                if let Some(path) = m.get("source-map") {
                    if col.is_none() {
                        return Err("--source-map needs a source column".into());
                    }
                    df.source_map = Some(read_map(path)?);
                }
                let spec = Spec {
                    unmapped_rows: None,
                    version: 1,
                    capacity: cap,
                    source_col: col,
                    text_col: m.get("text-col").cloned().unwrap_or("text".into()),
                    bloom: 0,
                    df: 0,
                    files: b2b64(&manifest),
                };
                let seconds = |k, d| Duration::from_secs(crate::num(&m, k, d) as u64);
                let o = Opts {
                    slots: crate::num(&m, "slots", 4).max(1),
                    stale: seconds("stale-sec", 600),
                    heartbeat: seconds("heartbeat-sec", 30),
                    poll: seconds("poll-sec", 5),
                };
                return build_work(work, dir, &inputs, &manifest, spec, df, (m.get("eval"), m.get("eval-index")), &o);
            }
            let b = match (m.get("eval"), m.get("eval-index")) {
                (Some(p), None) => make_bloom(Path::new(p), cap)?,
                (None, Some(p)) => Bloom(fs::read(p)?),
                _ => return Err("provide --eval or --eval-index".into()),
            };
            if b.0.len() != Bloom::size(cap) {
                return Err("Bloom size mismatch".into());
            }
            println!("Bloom ready {:.3}s", t.elapsed().as_secs_f64());
            let mut df = Df::default();
            if let Some(path) = m.get("source-map") {
                if col.is_none() {
                    return Err("--source-map needs a source column".into());
                }
                df.source_map = Some(read_map(path)?);
            }
            let mut spec = Spec {
                unmapped_rows: None,
                version: 1,
                capacity: cap,
                source_col: col,
                text_col: m.get("text-col").cloned().unwrap_or("text".into()),
                bloom: b2b64(&b.0),
                df: 0,
                files: b2b64(&manifest),
            };
            let start = Instant::now();
            let d = serde_json::to_vec(&prepare(&inputs, &mut spec, &b, df)?)?;
            println!("DF {:.3}s", start.elapsed().as_secs_f64());
            spec.df = b2b64(&d);
            fs::create_dir(dir)?;
            fs::write(dir.join("bloom"), b.0)?;
            fs::write(dir.join("files.json"), manifest)?;
            fs::write(dir.join("df.json"), d)?;
            fs::write(dir.join("index.tmp"), serde_json::to_vec(&spec)?)?;
            fs::rename(dir.join("index.tmp"), dir.join("index.json"))?;
            println!("build {:.3}s", t.elapsed().as_secs_f64());
        }
        "scan" => {
            let index = Index::load(dir)?;
            let manifest = fs::read(dir.join("files.json"))?;
            if b2b64(&manifest) != index.spec.files {
                return Err("invalid manifest".into());
            }
            let inputs: Vec<Input> = serde_json::from_slice(&manifest)?;
            let out = Path::new(crate::req(&m, "out"));
            let id = m.get("id-col").map(String::as_str).unwrap_or("id");
            fs::create_dir_all(out)?;
            let row_col = m.get("row-col").map(String::as_str);
            let key = match row_col {
                Some(col) => serde_json::to_vec(&(&index.spec, id, col))?,
                None => serde_json::to_vec(&(&index.spec, id))?,
            };
            let tmp = out.join(format!(
                ".{}.{}.tmp",
                crate::queue::hostname(),
                std::process::id()
            ));
            fs::write(&tmp, &key)?;
            let stamp = out.join("scan.json");
            if let Err(e) = fs::hard_link(&tmp, &stamp) {
                if e.kind() != std::io::ErrorKind::AlreadyExists {
                    return Err(e.into());
                }
            }
            fs::remove_file(tmp)?;
            if fs::read(stamp)? != key {
                return Err("output belongs to a different scan".into());
            }
            let rows = AtomicU64::new(0);
            let tasks: Vec<_> = inputs
                .iter()
                .enumerate()
                .map(|(i, input)| Scan {
                    input,
                    index: &index,
                    out: out.join(format!("part-{i:08}.parquet")),
                    id,
                    row_col,
                    rows: &rows,
                })
                .collect();
            let seconds = |k, d| Duration::from_secs(crate::num(&m, k, d) as u64);
            let queue = Queue::new(
                QueueOpts {
                    claims_dir: out.join("claims"),
                    slots,
                    max_tasks: crate::num(&m, "max-tasks", 0),
                    shard: None,
                    wait: !m.contains_key("no-wait"),
                    stale: seconds("stale-sec", 600),
                    heartbeat: seconds("heartbeat-sec", 30),
                    poll: seconds("poll-sec", 5),
                },
                Arc::new(Log::open(&out.join("logs"))),
            );
            let (done, failed) = queue.run_all(&tasks);
            let n = rows.load(Ordering::Relaxed);
            let secs = t.elapsed().as_secs_f64();
            println!(
                "{done} files {n} rows, {secs:.3}s, {:.1} rows/s",
                n as f64 / secs
            );
            if failed > 0 {
                return Err("failed scan tasks".into());
            }
        }
        _ => return Err("expected build or scan".into()),
    }
    Ok(())
}
