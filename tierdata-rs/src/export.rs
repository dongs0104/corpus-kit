//! Ordered, single-read export. A queue task owns a consecutive batch of files.
mod pairs;
use crate::{
    decontam::{self, Index, Scratch},
    dedup::{sequence, text_array, texts},
    guard,
    queue::{self, Claim, Log, Queue, QueueOpts, Task},
};
use arrow::{
    array::{
        Array, ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray, UInt32Array,
        UInt64Array,
    },
    datatypes::DataType,
    record_batch::RecordBatch,
};
use parquet::{
    arrow::{arrow_reader::ParquetRecordBatchReaderBuilder, ArrowWriter, ProjectionMask},
    basic::{Compression, ZstdLevel},
    file::properties::WriterProperties,
};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::json;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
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
const COLS: [&str; 8] = [
    "id",
    "text",
    "lang",
    "source_id",
    "bucket",
    "split",
    "chars",
    "est_tokens",
];

#[derive(Default, Serialize)]
struct Counts {
    rows_in: u64,
    rows_kept: u64,
    chars: u64,
    est_tokens: u64,
    dropped: BTreeMap<&'static str, u64>,
    seq_like: u64,
    df_common: u64,
    df_local: u64,
}
impl Counts {
    fn record(&mut self, d: Decision, chars: u64, tokens: u64) {
        self.rows_in += 1;
        self.seq_like += d.seq as u64;
        self.df_common += d.common as u64;
        self.df_local += d.local as u64;
        if let Some(filter) = d.reason {
            *self.dropped.entry(filter).or_default() += 1;
        } else {
            self.rows_kept += 1;
            self.chars += chars;
            self.est_tokens += tokens;
        }
    }
}
#[derive(Default, Copy, Clone)]
struct Decision {
    reason: Option<&'static str>,
    score: f64,
    seq: bool,
    common: bool,
    local: bool,
}
struct Chain {
    index: Option<Index>,
    seq: String,
    ids: HashSet<String>,
    parallel_rows: bool,
}
impl Chain {
    fn apply(
        &self,
        sc: &mut Scratch,
        keep: bool,
        text: &str,
        src: Option<&str>,
        id: &str,
    ) -> Decision {
        let mut d = Decision {
            score: 1.,
            ..Default::default()
        };
        if !keep {
            d.reason = Some("dedup");
            return d;
        }
        if let Some(index) = &self.index {
            let hit = index.check(sc, text, src);
            d.common = sc.df_common;
            d.local = sc.df_local;
            if let Some((_, score)) = hit {
                d.reason = Some("decontam");
                d.score = score;
                return d;
            }
        }
        d.seq = self.seq != "off" && sequence::sequence(text).is_some();
        if d.seq && self.seq == "drop" {
            d.reason = Some("seq_guard");
        } else if self.ids.contains(id) {
            d.reason = Some("drop_ids");
        }
        d
    }
}
fn strings(a: &ArrayRef) -> Result<ArrayRef> {
    Ok(arrow::compute::cast(a, &DataType::Utf8)?)
}
fn reader(
    p: &Path,
    names: &[&str],
) -> Result<parquet::arrow::arrow_reader::ParquetRecordBatchReader> {
    let b = ParquetRecordBatchReaderBuilder::try_new(File::open(p)?)?;
    let roots = names
        .iter()
        .map(|c| b.schema().index_of(c))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mask = ProjectionMask::roots(b.parquet_schema(), roots);
    Ok(b.with_projection(mask).with_batch_size(4096).build()?)
}
fn ids(path: &Path, out: &mut HashSet<String>) -> Result<()> {
    if path.extension().is_some_and(|s| s == "parquet") {
        for b in reader(path, &["id"])? {
            let a = strings(b?.column(0))?;
            let v = texts(&a);
            for i in 0..a.len() {
                out.insert(v.get(i).ok_or("null drop id")?.to_owned());
            }
        }
    } else {
        for l in BufReader::new(File::open(path)?).lines() {
            let l = l?;
            if !l.is_empty() {
                out.insert(l);
            }
        }
    }
    Ok(())
}
fn decisions(p: &Path) -> Result<Vec<bool>> {
    let mut keep = Vec::new();
    let labels = reader(p, &["row", "keep"])?;
    use arrow::record_batch::RecordBatchReader;
    let schema = labels.schema();
    if !schema.field_with_name("row")?.data_type().is_integer()
        || schema.field_with_name("keep")?.data_type() != &DataType::Boolean
    {
        return Err("expected integer row and boolean keep".into());
    }
    for b in labels {
        let b = b?;
        let row = b.column_by_name("row").unwrap();
        let a = arrow::compute::cast(row, &DataType::UInt64)?;
        let row = a.as_any().downcast_ref::<UInt64Array>().unwrap();
        let k = b
            .column_by_name("keep")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .ok_or("keep must be Boolean")?;
        for i in 0..b.num_rows() {
            if row.is_null(i) || k.is_null(i) || row.value(i) != keep.len() as u64 {
                return Err(format!("row mismatch in {} at {}", p.display(), keep.len()).into());
            }
            keep.push(k.value(i));
        }
    }
    Ok(keep)
}

#[derive(Serialize)]
struct Input {
    path: PathBuf,
    rel: String,
    decision: Option<PathBuf>,
    size: u64,
    mtime: std::time::SystemTime,
    decision_meta: Option<(u64, std::time::SystemTime)>,
}
fn metadata(p: &Path) -> Result<(u64, std::time::SystemTime)> {
    let m = p.metadata()?;
    Ok((m.len(), m.modified()?))
}
impl Input {
    fn verify(&self) -> Result<()> {
        if metadata(&self.path)? != (self.size, self.mtime)
            || self.decision.as_deref().map(metadata).transpose()? != self.decision_meta
        {
            return Err(format!("input changed: {}", self.path.display()).into());
        }
        Ok(())
    }
}
struct Job<'a> {
    files: &'a [Input],
    batch: usize,
    out: &'a Path,
    chain: &'a Chain,
    zstd: ZstdLevel,
    rows: &'a AtomicU64,
    bytes: &'a AtomicU64,
}

struct Sink {
    writer: ArrowWriter<File>,
    tmp: PathBuf,
    path: PathBuf,
}
impl Sink {
    fn new(dir: &Path, job: &Job, b: &RecordBatch) -> Result<Self> {
        Self::open(dir, job.batch, job.zstd, b)
    }
    fn open(dir: &Path, batch: usize, zstd: ZstdLevel, b: &RecordBatch) -> Result<Self> {
        fs::create_dir_all(dir)?;
        let name = format!("part-{batch:05}.parquet");
        let tmp = dir.join(format!(
            ".{name}.{}.{}.tmp",
            queue::hostname(),
            std::process::id()
        ));
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(zstd))
            .set_column_dictionary_enabled("text".into(), false)
            .set_max_row_group_row_count(Some(50_000))
            .build();
        let writer = ArrowWriter::try_new(File::create(&tmp)?, b.schema(), Some(props))?;
        Ok(Self {
            writer,
            tmp,
            path: dir.join(name),
        })
    }
    fn write(&mut self, b: &RecordBatch) -> Result<()> {
        self.writer.write(b)?;
        // Bound memory even when many domain writers are active in each slot.
        if self.writer.in_progress_size() >= 8 << 20 {
            self.writer.flush()?;
        }
        Ok(())
    }
    fn finish(self, claim: &Claim) -> Result<u64> {
        self.writer.close()?;
        let size = self.tmp.metadata()?.len();
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        fs::rename(self.tmp, self.path)?;
        Ok(size)
    }
}
#[derive(Default)]
struct Drops {
    ids: Vec<String>,
    sources: Vec<String>,
    filters: Vec<&'static str>,
    scores: Vec<f64>,
}
impl Drops {
    fn flush(&mut self, sink: &mut Option<Sink>, job: &Job) -> Result<()> {
        let b = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(StringArray::from_iter_values(&self.ids)) as ArrayRef,
            ),
            (
                "source",
                Arc::new(StringArray::from_iter_values(&self.sources)) as ArrayRef,
            ),
            (
                "filter",
                Arc::new(StringArray::from_iter_values(self.filters.iter().copied())) as ArrayRef,
            ),
            (
                "score",
                Arc::new(Float64Array::from(std::mem::take(&mut self.scores))) as ArrayRef,
            ),
        ])?;
        if sink.is_none() {
            *sink = Some(Sink::new(&job.out.join("drops"), job, &b)?);
        }
        if b.num_rows() > 0 {
            sink.as_mut().unwrap().write(&b)?;
        }
        self.ids.clear();
        self.sources.clear();
        self.filters.clear();
        Ok(())
    }
}
fn counts<'a>(map: &'a mut BTreeMap<String, Counts>, name: &str) -> &'a mut Counts {
    if !map.contains_key(name) {
        map.insert(name.to_owned(), Counts::default());
    }
    map.get_mut(name).unwrap()
}
fn number(a: &ArrayRef) -> Result<Int64Array> {
    let v = arrow::compute::cast(a, &DataType::Int64)?;
    Ok(v.as_any().downcast_ref::<Int64Array>().unwrap().clone())
}

impl Job<'_> {
    fn done(&self) -> PathBuf {
        self.out
            .join("_done")
            .join(format!("{:05}.json", self.batch))
    }
    fn process(&self, claim: &Claim) -> Result<String> {
        let start = Instant::now();
        let mut scratch = Scratch::default();
        let mut total = Counts::default();
        let mut domains = BTreeMap::new();
        let mut sources = BTreeMap::new();
        let mut sinks = HashMap::<String, Sink>::new();
        let mut audit = Drops::default();
        let mut drops = None;
        let mut columns = COLS.to_vec();
        let source_col = self.chain.index.as_ref().and_then(Index::column);
        if let Some(c) = source_col {
            if !columns.contains(&c) {
                columns.push(c);
            }
        }
        for file in self.files {
            file.verify()?;
            let keep = file.decision.as_deref().map(decisions).transpose()?;
            let mut off = 0;
            for batch in reader(&file.path, &columns)? {
                guard::gate();
                if guard::stopping() {
                    return Err("stopping".into());
                }
                let batch = batch?;
                let n = batch.num_rows();
                if keep.as_ref().is_some_and(|v| v.len() < off + n) {
                    return Err("fewer decisions than input rows".into());
                }
                let source = source_col
                    .map(|c| strings(batch.column_by_name(c).unwrap()))
                    .transpose()?;
                let src = source.as_ref().map(texts);
                let order = COLS
                    .iter()
                    .map(|c| batch.schema().index_of(c))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let mut data = batch.project(&order)?;
                let ids = strings(data.column(0))?;
                let id = texts(&ids);
                let text = text_array(data.column(1))?;
                let tx = texts(&text);
                let bucket = strings(data.column(4))?;
                let buckets = texts(&bucket);
                let chars = number(data.column(6))?;
                let tokens = number(data.column(7))?;
                let decide = |sc: &mut Scratch, i: usize| {
                    self.chain.apply(
                        sc,
                        keep.as_ref().is_none_or(|v| v[off + i]),
                        tx.get(i).unwrap_or(""),
                        src.as_ref().and_then(|a| a.get(i)),
                        id.get(i).unwrap_or(""),
                    )
                };
                // With enough independent writers each slot can process the
                // entire batch locally, reusing its tokenizer across row groups.
                let outcomes: Vec<_> = if self.chain.parallel_rows {
                    (0..n)
                        .into_par_iter()
                        .with_min_len(128)
                        .map_init(Scratch::default, decide)
                        .collect()
                } else {
                    (0..n).map(|i| decide(&mut scratch, i)).collect()
                };
                off += n;
                let mut groups = HashMap::<&str, Vec<u32>>::new();
                for (i, &d) in outcomes.iter().enumerate() {
                    let key = buckets.get(i).ok_or("null bucket")?;
                    let domain = key.split('/').next().unwrap();
                    if matches!(domain, "" | "." | "..") {
                        return Err("invalid domain".into());
                    }
                    let name = decontam::source(Some("bucket"), Some(key));
                    let value = |a: &Int64Array| if a.is_null(i) { 0 } else { a.value(i) };
                    let c = u64::try_from(value(&chars))?;
                    let t = u64::try_from(value(&tokens))?;
                    total.record(d, c, t);
                    counts(&mut domains, domain).record(d, c, t);
                    counts(&mut sources, name).record(d, c, t);
                    let doc = id.get(i).ok_or("null id")?;
                    if let Some(reason) = d.reason {
                        audit.ids.push(doc.to_owned());
                        audit.sources.push(name.to_owned());
                        audit.filters.push(reason);
                        audit.scores.push(d.score);
                        if audit.ids.len() >= 16384 {
                            audit.flush(&mut drops, self)?;
                        }
                    } else {
                        groups.entry(domain).or_default().push(i as u32);
                    }
                }
                if self.chain.seq == "tag" {
                    let mut fields = data.schema().fields().to_vec();
                    fields.push(Arc::new(arrow::datatypes::Field::new(
                        "seq_like",
                        DataType::Boolean,
                        false,
                    )));
                    let mut cols = data.columns().to_vec();
                    cols.push(Arc::new(BooleanArray::from_iter(
                        outcomes.iter().map(|d| Some(d.seq)),
                    )));
                    data = RecordBatch::try_new(
                        Arc::new(arrow::datatypes::Schema::new(fields)),
                        cols,
                    )?;
                }
                for (domain, rows) in groups {
                    let part = if rows.len() == n {
                        data.clone()
                    } else {
                        arrow::compute::take_record_batch(&data, &UInt32Array::from(rows))?
                    };
                    if !sinks.contains_key(domain) {
                        sinks.insert(
                            domain.to_owned(),
                            Sink::new(&self.out.join("data").join(domain), self, &part)?,
                        );
                    }
                    sinks.get_mut(domain).unwrap().write(&part)?;
                }
            }
            if keep.as_ref().is_some_and(|v| v.len() != off) {
                return Err(format!("row count mismatch in {}", file.rel).into());
            }
            file.verify()?;
        }
        audit.flush(&mut drops, self)?;
        let audit_bytes = drops.unwrap().finish(claim)?;
        let mut output_bytes = 0;
        for sink in sinks.into_values() {
            output_bytes += sink.finish(claim)?;
        }
        let input_bytes = self.files.iter().map(|f| f.size).sum::<u64>();
        let kept: BTreeMap<_, _> = domains
            .iter()
            .filter(|(_, c)| c.rows_kept > 0)
            .map(|(k, c)| {
                (
                    k,
                    json!({"rows":c.rows_kept,"chars":c.chars,"est_tokens":c.est_tokens}),
                )
            })
            .collect();
        let rec = json!({
            "batch": self.batch,
            "files": [self.files.first().unwrap().rel, self.files.last().unwrap().rel],
            "rows_in": total.rows_in, "rows_kept": total.rows_kept,
            "dropped": total.dropped, "seq_like": total.seq_like,
            "df_local": total.df_local, "df_common": total.df_common,
            "seconds": start.elapsed().as_secs_f64(),
            "domains": kept, "by_domain": domains, "sources": sources,
            "input_bytes": input_bytes, "output_bytes": output_bytes, "audit_bytes": audit_bytes
        });
        let tmp = self.out.join("_done").join(format!(
            ".{:05}.{}.{}.tmp",
            self.batch,
            queue::hostname(),
            std::process::id()
        ));
        fs::write(&tmp, serde_json::to_vec(&rec)?)?;
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        fs::rename(tmp, self.done())?;
        self.rows.fetch_add(total.rows_in, Ordering::Relaxed);
        self.bytes.fetch_add(input_bytes, Ordering::Relaxed);
        Ok(format!(
            "{} -> {} rows, {:.2}s",
            total.rows_in,
            total.rows_kept,
            start.elapsed().as_secs_f64()
        ))
    }
}
impl Task for Job<'_> {
    fn id(&self) -> String {
        format!("{:05}", self.batch)
    }
    fn is_done(&self) -> bool {
        self.done().is_file()
    }
    fn run(&self, claim: &Claim) -> std::result::Result<String, String> {
        self.process(claim).map_err(|e| e.to_string())
    }
}

fn inputs(m: &HashMap<String, String>) -> Result<Vec<Input>> {
    let cwd = std::env::current_dir()?;
    let (pattern, pair) = match (m.get("pool"), m.get("decisions"), m.get("input")) {
        (Some(p), Some(d), None) => {
            let pool = cwd.join(p);
            (pool.join("w*/part-*.parquet"), Some((pool, cwd.join(d))))
        }
        (None, None, Some(g)) => (cwd.join(g), None),
        _ => return Err("specify --pool DIR --decisions DIR or --input GLOB".into()),
    };
    let mut paths = crate::glob::glob(pattern.to_str().ok_or("invalid path")?);
    if let Some((pool, _)) = &pair {
        if paths.is_empty() {
            paths = crate::glob::glob(pool.join("part-*.parquet").to_str().ok_or("invalid pool")?);
        }
    }
    paths.retain(|p| {
        p.ends_with(".parquet")
            && !Path::new(p)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with('.')
    });
    paths.sort();
    if paths.is_empty() {
        return Err("no finished Parquet inputs".into());
    }
    paths
        .into_par_iter()
        .map(|name| {
            let path = PathBuf::from(&name);
            let (rel, decision) = if let Some((pool, d)) = &pair {
                let r = path.strip_prefix(pool)?;
                (r.to_string_lossy().into_owned(), Some(d.join(r)))
            } else {
                (name, None)
            };
            let (size, mtime) = metadata(&path)?;
            let decision_meta = decision.as_deref().map(metadata).transpose()?;
            Ok(Input {
                path,
                rel,
                decision,
                size,
                mtime,
                decision_meta,
            })
        })
        .collect()
}

fn bind(out: &Path, key: &[u8]) -> Result<()> {
    let path = out.join("export.json");
    if !path.exists() {
        for sub in ["_done", "data", "drops"] {
            let p = out.join(sub);
            if p.is_dir() && fs::read_dir(p)?.next().is_some() && !path.exists() {
                return Err("output already contains an unrelated export".into());
            }
        }
    }
    fs::create_dir_all(out.join("_done"))?;
    let tmp = out.join(format!(
        ".export.{}.{}.tmp",
        queue::hostname(),
        std::process::id()
    ));
    fs::write(&tmp, key)?;
    if let Err(e) = fs::hard_link(&tmp, &path) {
        if e.kind() != std::io::ErrorKind::AlreadyExists {
            return Err(e.into());
        }
    }
    fs::remove_file(tmp)?;
    if fs::read(path)? != key {
        return Err("export inputs or filters changed, use a fresh output directory".into());
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    if matches!(args, [flag] if flag == "--help" || flag == "-h") {
        println!("tierdata-rs export --pairs PAIRS.jsonl --split-by source|domain --out DIR
  JSONL fields: source, input, decisions (both paths absolute). Keep original columns.
tierdata-rs export (--pool DIR --decisions DIR | --input GLOB) --out DIR
  Normalized pool mode supports --seq-guard tag|drop|off, --drop-ids and --decontam-index.
Common options: --threads 16 --slots N --batch 64 --zstd 3 --max-tasks N
  --stale-sec 600 --heartbeat-sec 30 --poll-sec 5 --no-wait");
        return Ok(());
    }
    let start = Instant::now();
    let mut other = Vec::new();
    let mut lists = vec![];
    let mut args = args.iter().peekable();
    while let Some(arg) = args.next() {
        if arg == "--drop-ids" {
            let before = lists.len();
            while args.peek().is_some_and(|s| !s.starts_with("--")) {
                lists.push(PathBuf::from(args.next().unwrap()));
            }
            if before == lists.len() {
                return Err("missing --drop-ids file".into());
            }
        } else {
            other.push(arg.clone());
        }
    }
    let m = crate::parse(&other);
    for k in m.keys() {
        if !matches!(
            k.as_str(),
            "input"
                | "pairs"
                | "split-by"
                | "pool"
                | "decisions"
                | "batch"
                | "out"
                | "threads"
                | "slots"
                | "zstd"
                | "seq-guard"
                | "decontam-index"
                | "df-artifact"
                | "background"
                | "max-tasks"
                | "stale-sec"
                | "heartbeat-sec"
                | "poll-sec"
                | "no-wait"
                | "cpu-psi-hi"
                | "cpu-psi-lo"
                | "mem-psi-hi"
                | "min-avail-gb"
                | "max-rss-gb"
                | "resume-sec"
        ) {
            return Err(format!("unknown export option --{k}").into());
        }
    }
    let num = |k, d| crate::num(&m, k, d);
    let threads = num("threads", 16);
    let slots = num("slots", threads.min(32));
    let batch = num("batch", 64);
    if threads == 0 || slots == 0 || batch == 0 {
        return Err("threads, slots and batch must be positive".into());
    }
    let level = m.get("zstd").map_or(Ok(3), |v| v.parse::<i32>())?;
    let zstd = ZstdLevel::try_new(level)?;
    let out = Path::new(crate::req(&m, "out"));
    crate::raise_nofile();
    let bg = m.contains_key("background");
    let opts = crate::guard_options(&m, bg, bg.then(guard::lower_priority));
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    if m.contains_key("pairs") {
        if !lists.is_empty()
            || [
                "pool",
                "input",
                "decisions",
                "seq-guard",
                "df-artifact",
                "decontam-index",
            ]
            .iter()
            .any(|k| m.contains_key(*k))
        {
            return Err("--pairs accepts only paired decisions, without content filters".into());
        }
        return pairs::run(&m, out, opts, batch, level, slots.min(threads));
    }
    if m.contains_key("split-by") {
        return Err("--split-by requires --pairs".into());
    }
    let seq = m.get("seq-guard").cloned().unwrap_or("tag".into());
    if !matches!(seq.as_str(), "tag" | "off" | "drop") {
        return Err("expected --seq-guard tag|drop|off".into());
    }
    let artifact = m.get("df-artifact").map(Path::new);
    let dir = m
        .get("decontam-index")
        .map(Path::new)
        .or_else(|| artifact.and_then(Path::parent));
    let index = dir.map(|d| Index::for_export(d, artifact)).transpose()?;
    let mut chain = Chain {
        index,
        seq,
        ids: HashSet::new(),
        parallel_rows: false,
    };
    let mut list_meta = vec![];
    for path in lists {
        let p = fs::canonicalize(path)?;
        let meta = metadata(&p)?;
        ids(&p, &mut chain.ids)?;
        list_meta.push((p, meta));
    }
    let files = inputs(&m)?;
    let slots = slots.min(files.len().div_ceil(batch));
    chain.parallel_rows = slots < threads && (chain.index.is_some() || chain.seq != "off");
    let key = json!({
        "version": 1, "batch": batch, "zstd": level, "seq_guard": chain.seq,
        "drop_ids": list_meta, "index": chain.index.as_ref().map(Index::fingerprint),
        "inputs": files.len(), "manifest": crate::blake2b::b2b64(&serde_json::to_vec(&files)?)
    });
    bind(out, &serde_json::to_vec(&key)?)?;
    let log = Arc::new(Log::open(&out.join("logs")));
    guard::start(opts, log.clone());
    let secs = |k, d| Duration::from_secs(num(k, d) as u64);
    let queue = Queue::new(
        QueueOpts {
            claims_dir: out.join("claims"),
            slots,
            max_tasks: num("max-tasks", 0),
            shard: None,
            wait: !m.contains_key("no-wait"),
            stale: secs("stale-sec", 600),
            heartbeat: secs("heartbeat-sec", 30),
            poll: secs("poll-sec", 5),
        },
        log,
    );
    let rows = AtomicU64::new(0);
    let bytes = AtomicU64::new(0);
    let mut tasks: Vec<_> = files
        .chunks(batch)
        .enumerate()
        .map(|(batch, files)| Job {
            batch,
            files,
            chain: &chain,
            out,
            zstd,
            rows: &rows,
            bytes: &bytes,
        })
        .collect();
    // Spread consecutive large files of a single domain across the queue.
    // Batch numbers and the order of rows within each part stay unchanged.
    if m.contains_key("input") {
        tasks.sort_unstable_by_key(|t| t.batch.reverse_bits());
    }
    let (done, failed) = queue.run_all(&tasks);
    let n = rows.load(Ordering::Relaxed);
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{done} batches {n} rows in {elapsed:.3}s, {:.1} rows/s, {:.3} GB/s compressed input",
        n as f64 / elapsed,
        bytes.load(Ordering::Relaxed) as f64 / 1e9 / elapsed
    );
    if failed > 0 || guard::stopping() {
        return Err("export incomplete".into());
    }
    Ok(())
}
