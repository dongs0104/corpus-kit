//! Port of _job / inputs_of from tierdata/l1.py, plus the queue task.
//!
//! Same as the Python _job:
//! - Same batch boundaries as pyarrow iter_batches(batch_size=4096) (4096 rows at a time from the start of the file; if a
//!   dictionary-typed column exists, pyarrow cuts batches at row group boundaries, so we cut the same way) -> one output row group per batch with rows left.
//! - Only the text column is replaced (string, nullable); other columns are kept as is; dropped rows are removed; zstd; tmp -> rename.
//! - Stats JSON has the same keys, order and format. A task is skipped when both its output and its stats exist.
//! Parallelism: several row groups are read concurrently with rayon, their rows are split across rayon too, and results are written in order.

use std::collections::VecDeque;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, RecordBatch, StringArray, StringBuilder};
use arrow::compute::{concat_batches, filter_record_batch};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::arrow::arrow_writer::{compute_leaves, ArrowColumnChunk, ArrowRowGroupWriterFactory};
use parquet::arrow::ArrowWriter;
use parquet::file::writer::SerializedFileWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;

use crate::ops::{Pipeline, RowRes};
use crate::queue::{Claim, Task};
use crate::stats::{py_json, Stats};

pub const BATCH: usize = 4096;

/// l1.inputs_of: for a directory sorted(glob("<src>/**/*.parquet", recursive=True)), otherwise sorted(glob(src))
pub fn inputs_of(src: &str) -> Result<Vec<String>, String> {
    let p = Path::new(src);
    let mut files = Vec::new();
    if p.is_dir() {
        walk(p, &mut files);
    } else {
        files = crate::glob::glob(src);
    }
    files.sort();
    if files.is_empty() {
        return Err(format!("no input parquet: {src}"));
    }
    Ok(files)
}

fn walk(d: &Path, out: &mut Vec<String>) {
    // Python glob's ** / * skip names starting with '.'. Symlinked directories are followed
    let mut ents: Vec<_> = match fs::read_dir(d) {
        Ok(r) => r.filter_map(|e| e.ok()).collect(),
        Err(_) => return,
    };
    ents.sort_by_key(|e| e.file_name());
    for e in ents {
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        let path = e.path();
        if path.is_dir() {
            walk(&path, out);
        } else if name.ends_with(".parquet") {
            out.push(path.to_string_lossy().to_string());
        }
    }
}

pub struct Cfg {
    pub out_dir: PathBuf,
    pub config: String,
    pub text_col: String,
    pub limit_rows: usize,
    pub pipe: Pipeline,
    /// target number of rows read at once (a batch of row groups)
    pub chunk_rows: usize,
    pub max_rg_inflight: usize,
}

impl Cfg {
    pub fn data_dir(&self) -> PathBuf {
        self.out_dir.join("data").join(&self.config)
    }
    pub fn stats_dir(&self) -> PathBuf {
        self.out_dir.join("provenance").join(".tierdata").join(&self.config)
    }
}

/// One input file, or a row group range of it
pub struct L1Task {
    pub cfg: Arc<Cfg>,
    pub idx: usize,
    pub n: usize,
    pub src: String,
    /// None = whole file (same name as Python), Some((k, rg_start, rg_end, parts))
    pub part: Option<(usize, usize, usize, usize)>,
}

impl L1Task {
    pub fn out_path(&self) -> PathBuf {
        let name = match self.part {
            None => format!("train-{:05}-of-{:05}.parquet", self.idx, self.n),
            Some((k, ..)) => format!("train-{:05}-of-{:05}.rg{:04}.parquet", self.idx, self.n, k),
        };
        self.cfg.data_dir().join(name)
    }
    pub fn stats_name(&self) -> String {
        match self.part {
            None => format!("{:05}.json", self.idx),
            Some((k, ..)) => format!("{:05}.rg{:04}.json", self.idx, k),
        }
    }
    pub fn stats_path(&self) -> PathBuf {
        self.cfg.stats_dir().join(self.stats_name())
    }
}

impl Task for L1Task {
    fn id(&self) -> String {
        match self.part {
            None => format!("{:05}", self.idx),
            Some((k, ..)) => format!("{:05}.rg{:04}", self.idx, k),
        }
    }
    fn is_done(&self) -> bool {
        self.out_path().exists()
            && (self.stats_path().exists()
                || (self.part.is_some() && self.cfg.stats_dir().join("parts").join(self.stats_name()).exists()))
    }
    fn on_reclaim(&self, old: &str) {
        // remove tmp outputs left by a dead worker (name: <out>.tmp-<host>-<pid>)
        let get = |k: &str| old.lines().find_map(|l| l.strip_prefix(k).map(|v| v.to_string()));
        if let (Some(h), Some(p)) = (get("host="), get("pid=")) {
            for f in [self.out_path(), self.stats_path()] {
                let _ = fs::remove_file(format!("{}.tmp-{h}-{p}", f.display()));
            }
        }
    }
    fn run(&self, claim: &Claim) -> Result<String, String> {
        let st = run_job(self, Some(claim))?;
        Ok(format!("{}/{} rows ({}s; {})", st.rows_out, st.rows_in, (st.seconds * 10.0).round() / 10.0, st.prof))
    }
}

fn has_dict(dt: &DataType) -> bool {
    match dt {
        DataType::Dictionary(..) => true,
        DataType::List(f) | DataType::LargeList(f) | DataType::FixedSizeList(f, _) | DataType::ListView(f)
        | DataType::LargeListView(f) | DataType::Map(f, _) => has_dict(f.data_type()),
        DataType::Struct(fs) => fs.iter().any(|f| has_dict(f.data_type())),
        DataType::Union(fs, _) => fs.iter().any(|(_, f)| has_dict(f.data_type())),
        DataType::RunEndEncoded(_, v) => has_dict(v.data_type()),
        _ => false,
    }
}

/// A piece that was read and processed (one batch inside a row group)
struct Seg {
    start: usize, // row number within the task
    batch: RecordBatch,
    res: Vec<RowRes>,
}

enum Texts<'a> {
    S(&'a StringArray),
    L(&'a arrow::array::LargeStringArray),
    V(&'a arrow::array::StringViewArray),
}

impl Texts<'_> {
    fn get(&self, i: usize) -> Option<&str> {
        match self {
            Texts::S(a) => (!a.is_null(i)).then(|| a.value(i)),
            Texts::L(a) => (!a.is_null(i)).then(|| a.value(i)),
            Texts::V(a) => (!a.is_null(i)).then(|| a.value(i)),
        }
    }
}

fn text_array(col: &ArrayRef) -> Result<ArrayRef, String> {
    match col.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Ok(col.clone()),
        DataType::Dictionary(..) => arrow::compute::cast(col, &DataType::Utf8).map_err(|e| e.to_string()),
        t => Err(format!("text column is not a string: {t}")),
    }
}

fn texts(a: &ArrayRef) -> Texts<'_> {
    match a.data_type() {
        DataType::Utf8 => Texts::S(a.as_string::<i32>()),
        DataType::LargeUtf8 => Texts::L(a.as_string::<i64>()),
        _ => Texts::V(a.as_string_view()),
    }
}

pub fn run_job(t: &L1Task, claim: Option<&Claim>) -> Result<Stats, String> {
    let cfg = &*t.cfg;
    let (out, sp) = (t.out_path(), t.stats_path());
    let pipe = &cfg.pipe;
    let names = pipe.names();
    let mut st = Stats::new(&t.src, &names);
    let t0 = Instant::now();

    let f = File::open(&t.src).map_err(|e| format!("{}: {e}", t.src))?;
    let meta = ArrowReaderMetadata::load(&f, ArrowReaderOptions::new()).map_err(|e| e.to_string())?;
    let in_schema: SchemaRef = meta.schema().clone();
    let tci = in_schema.index_of(&cfg.text_col).map_err(|e| e.to_string())?;
    let md = meta.metadata().clone();
    let n_rg = md.num_row_groups();
    let (rg_a, rg_b) = match t.part {
        None => (0, n_rg),
        Some((_, a, b, _)) => (a, b.min(n_rg)),
    };
    // start row of each row group within the task
    let mut rg_start = Vec::new();
    let mut acc = 0usize;
    for r in rg_a..rg_b {
        rg_start.push(acc);
        acc += md.row_group(r).num_rows() as usize;
    }
    let mut total = acc;
    if cfg.limit_rows > 0 {
        total = total.min(cfg.limit_rows);
    }
    // batch boundaries (same as pyarrow iter_batches)
    let split_rg = in_schema.fields().iter().any(|f| has_dict(f.data_type()));
    let mut windows: Vec<(usize, usize)> = Vec::new();
    {
        let mut s = 0;
        while s < total {
            let e = (s + BATCH).min(total);
            if split_rg {
                let mut a = s;
                for &b in rg_start.iter().skip(1) {
                    if b > a && b < e {
                        windows.push((a, b));
                        a = b;
                    }
                }
                windows.push((a, e));
            } else {
                windows.push((s, e));
            }
            s = e;
        }
    }

    // output schema: only text becomes pa.string() (nullable, no field metadata); schema metadata is kept
    let mut fields: Vec<Arc<Field>> = in_schema.fields().iter().cloned().collect();
    fields[tci] = Arc::new(Field::new(&cfg.text_col, DataType::Utf8, true));
    let out_schema: SchemaRef = Arc::new(Schema::new_with_metadata(fields, in_schema.metadata().clone()));

    fs::create_dir_all(out.parent().unwrap()).map_err(|e| e.to_string())?;
    let tmp = PathBuf::from(format!("{}.tmp-{}-{}", out.display(), crate::queue::hostname(), std::process::id()));

    // writing: one window = one row group. Several row groups are encoded (zstd) concurrently with rayon and appended in order
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_max_row_group_row_count(Some(BATCH))
        .build();
    let mut pw = ParWriter { tmp: tmp.clone(), props, fw: None, pending: Vec::new(), rg_idx: 0, busy: 0.0 };

    // read and process in batches of row groups
    let rgs_needed: Vec<usize> = (0..rg_start.len()).filter(|&k| rg_start[k] < total).collect();
    let mut segs: VecDeque<Seg> = VecDeque::new();
    let mut next_rg = 0usize; // position in rgs_needed
    let mut read_upto = 0usize;
    let (mut t_compute, mut t_asm, t_send) = (0f64, 0f64, 0f64);
    let mut send_err: Option<String> = None;
    let text_col = cfg.text_col.clone();
    let mut wi = 0usize;
    while wi < windows.len() {
        let we0 = windows[wi].1;
        // read enough (one or more batches of row groups) to cover the end of the next window
        while read_upto < we0 && next_rg < rgs_needed.len() {
            let mut chunk = Vec::new();
            let mut rows = 0usize;
            while next_rg < rgs_needed.len() && (chunk.is_empty() || (rows < cfg.chunk_rows && chunk.len() < cfg.max_rg_inflight)) {
                let k = rgs_needed[next_rg];
                rows += md.row_group(rg_a + k).num_rows() as usize;
                chunk.push(k);
                next_rg += 1;
            }
            let tc = Instant::now();
            let res: Vec<Result<Vec<Seg>, String>> = chunk
                .par_iter()
                .map(|&k| {
                    let f = File::open(&t.src).map_err(|e| e.to_string())?;
                    let rd = ParquetRecordBatchReaderBuilder::new_with_metadata(f, meta.clone())
                        .with_row_groups(vec![rg_a + k])
                        .with_batch_size(8192)
                        .build()
                        .map_err(|e| e.to_string())?;
                    let mut out = Vec::new();
                    let mut start = rg_start[k];
                    for b in rd {
                        let b = b.map_err(|e| e.to_string())?;
                        if start >= total {
                            break;
                        }
                        let b = if start + b.num_rows() > total { b.slice(0, total - start) } else { b };
                        let col = text_array(b.column(tci))?;
                        let tx = texts(&col);
                        let res: Vec<RowRes> = (0..b.num_rows())
                            .into_par_iter()
                            .with_min_len(8)
                            .map(|i| pipe.run_row(tx.get(i)))
                            .collect();
                        let n = b.num_rows();
                        out.push(Seg { start, batch: b, res });
                        start += n;
                    }
                    Ok(out)
                })
                .collect();
            for r in res {
                for s in r? {
                    // stats in row order (dict order of fw_quality_reasons)
                    for x in &s.res {
                        st.rows_in += 1;
                        st.chars_in += x.chars_in as u64;
                        for (i, o) in st.ops.iter_mut().enumerate() {
                            if x.changed >> i & 1 == 1 {
                                o.2 += 1;
                            }
                        }
                        if let Some(d) = x.dropped {
                            st.ops[d as usize].1 += 1;
                            if let Some(rs) = x.reason {
                                st.add_reason(rs, 1);
                            }
                        } else {
                            st.chars_out += x.chars_out as u64;
                        }
                    }
                    read_upto = s.start + s.batch.num_rows();
                    segs.push_back(s);
                }
            }
            t_compute += tc.elapsed().as_secs_f64();
            if let Some(&k) = chunk.last() {
                let end = rg_start[k] + md.row_group(rg_a + k).num_rows() as usize;
                read_upto = read_upto.max(end.min(total));
            }
        }
        // windows that end inside the range read so far are assembled concurrently, encoded concurrently, then appended in order
        let mut wj = wi;
        while wj < windows.len() && windows[wj].1 <= read_upto {
            wj += 1;
        }
        if wj == wi {
            send_err = Some(format!("internal error: read up to row {} but window {:?}", read_upto, windows[wi]));
            break;
        }
        let ta = Instant::now();
        let segv: Vec<&Seg> = segs.iter().collect();
        let built: Vec<Result<Option<RecordBatch>, String>> =
            windows[wi..wj].par_iter().map(|&(ws, we)| assemble(&segv, ws, we, tci, &out_schema)).collect();
        for b in built {
            match b {
                Ok(Some(b)) => {
                    st.rows_out += b.num_rows() as u64;
                    pw.pending.push(b);
                }
                Ok(None) => {}
                Err(e) => send_err = Some(e),
            }
        }
        t_asm += ta.elapsed().as_secs_f64();
        if send_err.is_some() {
            break;
        }
        if let Err(e) = pw.flush() {
            send_err = Some(e);
            break;
        }
        let last = windows[wj - 1].1;
        while segs.front().map(|s| s.start + s.batch.num_rows() <= last).unwrap_or(false) {
            segs.pop_front();
        }
        wi = wj;
    }
    let wr = if let Some(e) = send_err { Err(e) } else { pw.finish(&in_schema) };
    let wbusy = match wr {
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(b) => b,
    };
    let _ = t_send;
    st.prof = format!("read+ops {t_compute:.1}s, assemble {t_asm:.1}s, write (parallel encode) {wbusy:.1}s");
    let _ = text_col;
    if let Some(c) = claim {
        if !c.check_owned() {
            let _ = fs::remove_file(&tmp);
            return Err("lost the claim (taken by another worker): output not written".into());
        }
    }
    fs::rename(&tmp, &out).map_err(|e| e.to_string())?;
    st.seconds = t0.elapsed().as_secs_f64();
    if let Some((k, a, b, parts)) = t.part {
        st.part = Some(serde_json::json!({"k": k, "parts": parts, "rg_start": a, "rg_end": b}));
    }
    fs::create_dir_all(sp.parent().unwrap()).map_err(|e| e.to_string())?;
    let stmp = PathBuf::from(format!("{}.tmp-{}-{}", sp.display(), crate::queue::hostname(), std::process::id()));
    fs::write(&stmp, py_json(&st.to_value())).map_err(|e| e.to_string())?;
    fs::rename(&stmp, &sp).map_err(|e| e.to_string())?;
    Ok(st)
}

/// One output batch from the remaining rows of window [ws, we) (Python: tb.filter(keep), then replace the text column)
fn assemble(segs: &[&Seg], ws: usize, we: usize, tci: usize, out_schema: &SchemaRef) -> Result<Option<RecordBatch>, String> {
    let mut parts: Vec<RecordBatch> = Vec::new();
    for s in segs {
        let (a, b) = (s.start, s.start + s.batch.num_rows());
        let (x, y) = (ws.max(a), we.min(b));
        if x >= y {
            continue;
        }
        let (lo, len) = (x - a, y - x);
        let keep: BooleanArray = s.res[lo..lo + len].iter().map(|r| Some(r.dropped.is_none())).collect();
        if keep.true_count() == 0 {
            continue;
        }
        let sl = s.batch.slice(lo, len);
        let col = text_array(sl.column(tci))?;
        let tx = texts(&col);
        let mut sb = StringBuilder::new();
        for (i, r) in s.res[lo..lo + len].iter().enumerate() {
            if r.dropped.is_some() {
                continue;
            }
            match &r.new {
                Some(v) => sb.append_value(v),
                None => sb.append_value(tx.get(i).unwrap_or("")),
            }
        }
        let fb = filter_record_batch(&sl, &keep).map_err(|e| e.to_string())?;
        let mut cols: Vec<ArrayRef> = fb.columns().to_vec();
        cols[tci] = Arc::new(sb.finish());
        parts.push(RecordBatch::try_new(out_schema.clone(), cols).map_err(|e| e.to_string())?);
    }
    Ok(match parts.len() {
        0 => None,
        1 => parts.pop(),
        _ => Some(concat_batches(out_schema, &parts).map_err(|e| e.to_string())?),
    })
}

struct ParWriter {
    tmp: PathBuf,
    props: WriterProperties,
    fw: Option<(SerializedFileWriter<File>, ArrowRowGroupWriterFactory)>,
    pending: Vec<RecordBatch>,
    rg_idx: usize,
    busy: f64,
}

fn encode_rg(fac: &ArrowRowGroupWriterFactory, idx: usize, b: &RecordBatch) -> parquet::errors::Result<Vec<ArrowColumnChunk>> {
    let mut writers = fac.create_column_writers(idx)?;
    let mut wi = writers.iter_mut();
    for (f, c) in b.schema().fields().iter().zip(b.columns()) {
        for leaf in compute_leaves(f, c)? {
            wi.next().expect("leaf count").write(&leaf)?;
        }
    }
    writers.into_iter().map(|w| w.close()).collect()
}

impl ParWriter {
    fn flush(&mut self) -> Result<(), String> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let t = Instant::now();
        if self.fw.is_none() {
            let f = File::create(&self.tmp).map_err(|e| e.to_string())?;
            // Python opens the writer with the schema of the first batch
            let w = ArrowWriter::try_new(f, self.pending[0].schema(), Some(self.props.clone())).map_err(|e| e.to_string())?;
            self.fw = Some(w.into_serialized_writer().map_err(|e| e.to_string())?);
        }
        let (fw, fac) = self.fw.as_mut().unwrap();
        let base = self.rg_idx;
        let fac_ref: &ArrowRowGroupWriterFactory = fac;
        let enc: Vec<parquet::errors::Result<Vec<ArrowColumnChunk>>> =
            self.pending.par_iter().enumerate().map(|(j, b)| encode_rg(fac_ref, base + j, b)).collect();
        for chunks in enc {
            let mut rg = fw.next_row_group().map_err(|e| e.to_string())?;
            for c in chunks.map_err(|e| e.to_string())? {
                c.append_to_row_group(&mut rg).map_err(|e| e.to_string())?;
            }
            rg.close().map_err(|e| e.to_string())?;
        }
        self.rg_idx += self.pending.len();
        self.pending.clear();
        self.busy += t.elapsed().as_secs_f64();
        Ok(())
    }

    fn finish(mut self, in_schema: &SchemaRef) -> Result<f64, String> {
        self.flush()?;
        let t = Instant::now();
        match self.fw.take() {
            Some((fw, _)) => {
                fw.close().map_err(|e| e.to_string())?;
            }
            None => {
                // a file whose rows were all dropped still gets an empty shard (input schema)
                let f = File::create(&self.tmp).map_err(|e| e.to_string())?;
                ArrowWriter::try_new(f, in_schema.clone(), Some(self.props.clone()))
                    .map_err(|e| e.to_string())?
                    .close()
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(self.busy + t.elapsed().as_secs_f64())
    }
}

/// File list -> task list. Only files with more than rg_per_task row groups are split (when rg_per_task > 0)
pub fn make_tasks(cfg: &Arc<Cfg>, files: &[String], rg_per_task: usize) -> Result<Vec<L1Task>, String> {
    let n = files.len();
    if rg_per_task == 0 {
        return Ok(files
            .iter()
            .enumerate()
            .map(|(i, f)| L1Task { cfg: cfg.clone(), idx: i, n, src: f.clone(), part: None })
            .collect());
    }
    let counts: Vec<Result<usize, String>> = files
        .par_iter()
        .map(|f| {
            let file = File::open(f).map_err(|e| format!("{f}: {e}"))?;
            let m = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new()).map_err(|e| e.to_string())?;
            Ok(m.metadata().num_row_groups())
        })
        .collect();
    let mut out = Vec::new();
    for (i, (f, c)) in files.iter().zip(counts).enumerate() {
        let c = c?;
        if c <= rg_per_task {
            out.push(L1Task { cfg: cfg.clone(), idx: i, n, src: f.clone(), part: None });
        } else {
            let parts = c.div_ceil(rg_per_task);
            for k in 0..parts {
                let a = k * rg_per_task;
                out.push(L1Task {
                    cfg: cfg.clone(),
                    idx: i,
                    n,
                    src: f.clone(),
                    part: Some((k, a, (a + rg_per_task).min(c), parts)),
                });
            }
        }
    }
    Ok(out)
}

/// merge-stats: merge the part stats of a split file into one {i:05d}.json and move the parts to parts/
/// (Python finalize sums every [0-9]*.json, so keeping both would count rows twice)
pub fn merge_stats(stats_dir: &Path) -> Result<usize, String> {
    let mut by_file: std::collections::BTreeMap<String, Vec<PathBuf>> = Default::default();
    for e in fs::read_dir(stats_dir).map_err(|e| e.to_string())? {
        let p = e.map_err(|e| e.to_string())?.path();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        if let Some((i, rest)) = name.split_once(".rg") {
            if rest.ends_with(".json") && i.chars().all(|c| c.is_ascii_digit()) {
                by_file.entry(i.to_string()).or_default().push(p);
            }
        }
    }
    let parts_dir = stats_dir.join("parts");
    fs::create_dir_all(&parts_dir).map_err(|e| e.to_string())?;
    let mut merged = 0;
    for (i, mut ps) in by_file {
        ps.sort();
        let mut sts = Vec::new();
        for p in &ps {
            let v: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(p).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            sts.push(Stats::from_value(&v).ok_or(format!("{}: bad stats format", p.display()))?);
        }
        let want = sts[0].part.as_ref().and_then(|p| p.get("parts")).and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        // also count parts already moved to parts/, to check that all of them exist
        let have: Vec<PathBuf> = {
            let mut v: Vec<PathBuf> = fs::read_dir(&parts_dir)
                .map_err(|e| e.to_string())?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.file_name().unwrap().to_string_lossy().starts_with(&format!("{i}.rg")))
                .collect();
            v.extend(ps.iter().cloned());
            v.sort();
            v.dedup_by_key(|p| p.file_name().unwrap().to_owned());
            v
        };
        if have.len() != want {
            eprintln!("{i}: only {}/{} parts present, skipped", have.len(), want);
            continue;
        }
        let mut all = Vec::new();
        for p in &have {
            let real = if p.exists() { p.clone() } else { parts_dir.join(p.file_name().unwrap()) };
            let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(&real).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            all.push(Stats::from_value(&v).unwrap());
        }
        let mut m = all[0].clone();
        m.part = None;
        for s in &all[1..] {
            m.merge(s);
        }
        let out = stats_dir.join(format!("{i}.json"));
        let tmp = stats_dir.join(format!(".{i}.json.tmp"));
        fs::write(&tmp, py_json(&m.to_value())).map_err(|e| e.to_string())?;
        fs::rename(&tmp, &out).map_err(|e| e.to_string())?;
        for p in &ps {
            fs::rename(p, parts_dir.join(p.file_name().unwrap())).map_err(|e| e.to_string())?;
        }
        merged += 1;
    }
    Ok(merged)
}

/// For verification: read the whole text column
pub fn read_texts(src: &str, col: &str) -> Result<Vec<Option<String>>, String> {
    let f = File::open(src).map_err(|e| e.to_string())?;
    let rd = ParquetRecordBatchReaderBuilder::try_new(f).map_err(|e| e.to_string())?.build().map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for b in rd {
        let b = b.map_err(|e| e.to_string())?;
        let a = text_array(b.column(b.schema().index_of(col).map_err(|e| e.to_string())?))?;
        let t = texts(&a);
        for i in 0..b.num_rows() {
            out.push(t.get(i).map(|s| s.to_string()));
        }
    }
    Ok(out)
}
