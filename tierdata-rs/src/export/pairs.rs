//! Explicit input/label pairs. No pool schema or text-specific filtering.
use super::*;
use arrow::array::new_null_array;
use arrow::compute::{cast_with_options, filter_record_batch, CastOptions};
use arrow::datatypes::{Field, Schema, SchemaRef};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    source: String,
    input: PathBuf,
    decisions: PathBuf,
}

fn valid_config(name: &str) -> Result<()> {
    if name == "report"
        || name.starts_with("report_labels_")
        || !name.starts_with(|c: char| c.is_alphanumeric() || c == '_')
        || name.chars().count() > 128
        || !name
            .chars()
            .all(|c| c.is_alphanumeric() || "_.-".contains(c))
    {
        return Err(format!("invalid export config {name:?}").into());
    }
    Ok(())
}

// A source may already contain a column named source or domain. Preserve it.
fn annotated(schema: &Schema, domain: bool) -> Result<Schema> {
    let mut fields = schema
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect::<Vec<_>>();
    let mut names: HashSet<_> = fields.iter().map(|f| f.name().clone()).collect();
    if fields.len() != names.len() {
        return Err("ambiguous duplicate column names".into());
    }
    let bucket = names.contains("bucket");
    if domain && !bucket {
        return Err("domain split requires bucket on every input".into());
    }
    for key in ["source", "domain"]
        .into_iter()
        .take(if bucket { 2 } else { 1 })
    {
        if let Some(field) = fields.iter_mut().find(|f| f.name() == key) {
            let mut new = format!("input_{key}");
            while !names.insert(new.clone()) {
                new = format!("input_{new}");
            }
            *field = field.clone().with_name(new);
        }
        fields.push(Field::new(key, DataType::Utf8, true));
    }
    Ok(Schema::new_with_metadata(fields, schema.metadata().clone()))
}

fn promote(a: &DataType, b: &DataType) -> Result<DataType> {
    use DataType::*;
    if a == b || *b == Null {
        return Ok(a.clone());
    }
    if *a == Null {
        return Ok(b.clone());
    }
    if a.is_integer() && b.is_integer() {
        let signed = a.is_signed_integer() || b.is_signed_integer();
        let bits = |t: &DataType| {
            t.primitive_width().unwrap() * 8 + usize::from(signed && !t.is_signed_integer())
        };
        let width = bits(a).max(bits(b));
        return match (signed, width) {
            (true, 0..=8) => Ok(Int8),
            (true, 9..=16) => Ok(Int16),
            (true, 17..=32) => Ok(Int32),
            (true, 33..=64) => Ok(Int64),
            (false, 0..=8) => Ok(UInt8),
            (false, 9..=16) => Ok(UInt16),
            (false, 17..=32) => Ok(UInt32),
            (false, 33..=64) => Ok(UInt64),
            _ => Err("no lossless integer promotion".into()),
        };
    }
    match (a, b) {
        (Utf8 | LargeUtf8 | Utf8View, Utf8 | LargeUtf8 | Utf8View) => Ok(LargeUtf8),
        (Binary | LargeBinary | BinaryView, Binary | LargeBinary | BinaryView) => Ok(LargeBinary),
        (Float32, Float64) | (Float64, Float32) => Ok(Float64),
        (x, y) if (x.is_integer() && y.is_floating()) || (x.is_floating() && y.is_integer()) => {
            Ok(Float64)
        }
        _ => Err(format!("incompatible columns {a:?} and {b:?}").into()),
    }
}

fn merge(fields: &mut Vec<Field>, schema: &Schema) -> Result<()> {
    for f in schema.fields() {
        if let Some(prev) = fields.iter_mut().find(|p| p.name() == f.name()) {
            let dtype = promote(prev.data_type(), f.data_type())?;
            *prev = prev.clone().with_data_type(dtype);
        } else {
            fields.push(f.as_ref().clone().with_nullable(true));
        }
    }
    Ok(())
}

fn align(data: &RecordBatch, source: &str, schema: &SchemaRef) -> Result<RecordBatch> {
    let local = annotated(data.schema().as_ref(), false)?;
    let mut cols = data.columns().to_vec();
    cols.push(Arc::new(StringArray::from_iter_values(
        std::iter::repeat_n(source, data.num_rows()),
    )));
    if let Some(bucket) = data.column_by_name("bucket") {
        let bucket = strings(bucket)?;
        let bucket = bucket.as_any().downcast_ref::<StringArray>().unwrap();
        cols.push(Arc::new(StringArray::from_iter(
            bucket
                .iter()
                .map(|s| s.map(|v| v.split('/').next().unwrap())),
        )));
    }
    let mut output = vec![];
    for field in schema.fields() {
        let dtype = field.data_type();
        let col = match local.index_of(field.name()) {
            Ok(i) if cols[i].data_type() == dtype => cols[i].clone(),
            Ok(i) => {
                let opts = CastOptions {
                    safe: false,
                    ..Default::default()
                };
                let cast = cast_with_options(&cols[i], dtype, &opts)?;
                if cols[i].data_type().is_integer() && dtype.is_floating() {
                    let original = cast_with_options(&cast, cols[i].data_type(), &opts)?;
                    if original.to_data() != cols[i].to_data() {
                        return Err("lossy numeric promotion".into());
                    }
                }
                cast
            }
            Err(_) => new_null_array(dtype, data.num_rows()),
        };
        output.push(col);
    }
    Ok(RecordBatch::try_new(schema.clone(), output)?)
}

struct Batch<'a> {
    files: &'a [Input],
    batch: usize,
    out: &'a Path,
    schema: SchemaRef,
    domain: bool,
    zstd: ZstdLevel,
}

#[derive(Default)]
struct Temps(Vec<PathBuf>);
impl Drop for Temps {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

impl Batch<'_> {
    fn marker(&self) -> PathBuf {
        self.out
            .join("_done")
            .join(format!("{:05}.json", self.batch))
    }
    fn execute(&self, claim: &Claim) -> Result<String> {
        let source = &self.files[0].rel;
        let mut temps = Temps::default();
        let mut sinks: BTreeMap<String, Sink> = BTreeMap::new();
        let mut configs = BTreeMap::<String, usize>::new();
        let (mut rows, mut kept) = (0usize, 0usize);
        let mut output = |key: &str, b: RecordBatch| -> Result<()> {
            valid_config(key)?;
            if !sinks.contains_key(key) {
                let sink = Sink::open(&self.out.join("data").join(key), self.batch, self.zstd, &b)?;
                temps.0.push(sink.tmp.clone());
                sinks.insert(key.to_owned(), sink);
            }
            *configs.entry(key.to_owned()).or_default() += b.num_rows();
            sinks.get_mut(key).unwrap().write(&b)
        };
        for input in self.files {
            input.verify()?;
            let labels = decisions(input.decision.as_deref().unwrap())?;
            let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&input.path)?)?;
            if reader.metadata().file_metadata().num_rows() != labels.len() as i64 {
                return Err(format!("row count mismatch in {}", input.path.display()).into());
            }
            let mut pos = 0;
            for data in reader.with_batch_size(8192).build()? {
                guard::gate();
                if guard::stopping() || !claim.check_owned() {
                    return Err("worker stopping or claim lost".into());
                }
                let data = data?;
                let end = pos + data.num_rows();
                let mask = BooleanArray::from(labels[pos..end].to_vec());
                pos = end;
                let selected = filter_record_batch(&data, &mask)?;
                let selected = align(&selected, source, &self.schema)?;
                kept += selected.num_rows();
                if self.domain {
                    let domain = selected
                        .column_by_name("domain")
                        .unwrap()
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .unwrap();
                    let mut groups = BTreeMap::<&str, Vec<u32>>::new();
                    for (i, d) in domain.iter().enumerate() {
                        groups
                            .entry(d.ok_or("null domain")?)
                            .or_default()
                            .push(i as u32);
                    }
                    for (key, idx) in groups {
                        output(
                            key,
                            arrow::compute::take_record_batch(&selected, &UInt32Array::from(idx))?,
                        )?;
                    }
                } else {
                    output(source, selected)?;
                }
            }
            if pos != labels.len() {
                return Err("row count changed during export".into());
            }
            rows += pos;
            input.verify()?;
        }
        for sink in sinks.into_values() {
            sink.finish(claim)?;
        }
        let done = self.marker();
        let temp = done.with_file_name(format!(
            ".{:05}.{}.{}.tmp",
            self.batch,
            queue::hostname(),
            std::process::id()
        ));
        temps.0.push(temp.clone());
        fs::write(
            &temp,
            serde_json::to_vec(&json!({"batch":self.batch,"source":source,
            "rows_in":rows,"rows_kept":kept,"configs":configs}))?,
        )?;
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        fs::rename(temp, done)?;
        Ok(format!("{source}: {rows} -> {kept} rows"))
    }
}

impl Task for Batch<'_> {
    fn id(&self) -> String {
        format!("{:05}", self.batch)
    }
    fn is_done(&self) -> bool {
        self.marker().is_file()
    }
    fn run(&self, claim: &Claim) -> std::result::Result<String, String> {
        self.execute(claim).map_err(|e| e.to_string())
    }
}

pub(super) fn run(
    m: &HashMap<String, String>,
    out: &Path,
    opts: guard::GuardOpts,
    batch: usize,
    level: i32,
    slots: usize,
) -> Result<()> {
    let domain = match m.get("split-by").map(String::as_str) {
        None | Some("source") => false,
        Some("domain") => true,
        _ => return Err("expected --split-by source|domain".into()),
    };
    let zstd = ZstdLevel::try_new(level)?;
    let mut files = Vec::new();
    for (i, line) in BufReader::new(File::open(&m["pairs"])?).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let p: Pair =
            serde_json::from_str(&line).map_err(|e| format!("pairs line {}: {e}", i + 1))?;
        valid_config(&p.source)?;
        if !p.input.is_absolute() || !p.decisions.is_absolute() {
            return Err("pair paths must be absolute".into());
        }
        let (size, mtime) = metadata(&p.input)?;
        files.push(Input {
            rel: p.source,
            path: p.input,
            size,
            mtime,
            decision_meta: Some(metadata(&p.decisions)?),
            decision: Some(p.decisions),
        });
    }
    if files.is_empty() {
        return Err("no input pairs".into());
    }
    let group = |file: &Input| {
        if domain {
            String::new()
        } else {
            file.rel.clone()
        }
    };
    let mut schemas = HashMap::<String, Vec<Field>>::new();
    for file in &files {
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&file.path)?)?;
        merge(
            schemas.entry(group(file)).or_default(),
            &annotated(reader.schema(), domain)?,
        )?;
    }
    let schemas = schemas
        .into_iter()
        .map(|(k, v)| (k, Arc::new(Schema::new(v))))
        .collect::<HashMap<_, _>>();
    let mut tasks = Vec::new();
    for source in files.chunk_by(|a, b| a.rel == b.rel) {
        for chunk in source.chunks(batch) {
            tasks.push(Batch {
                files: chunk,
                batch: tasks.len(),
                out,
                domain,
                zstd,
                schema: schemas[&group(&chunk[0])].clone(),
            });
        }
    }
    let key = json!({"version":1,"mode":"pairs","domain":domain,"batch":batch,"zstd":level,
        "inputs":files.len(),"batches":tasks.len(),"manifest":crate::blake2b::b2b64(&serde_json::to_vec(&files)?)});
    bind(out, &serde_json::to_vec(&key)?)?;
    let log = Arc::new(Log::open(&out.join("logs")));
    guard::start(opts, log.clone());
    let secs = |k, d| Duration::from_secs(crate::num(m, k, d) as u64);
    let q = Queue::new(
        QueueOpts {
            claims_dir: out.join("claims"),
            slots: slots.min(tasks.len()),
            max_tasks: crate::num(m, "max-tasks", 0),
            shard: None,
            wait: !m.contains_key("no-wait"),
            stale: secs("stale-sec", 600),
            heartbeat: secs("heartbeat-sec", 30),
            poll: secs("poll-sec", 5),
        },
        log,
    );
    let (done, failed) = q.run_all(&tasks);
    println!(
        "export pairs: {done} batches completed here, {failed} failed, {} total",
        tasks.len()
    );
    if failed > 0 || guard::stopping() {
        return Err("export incomplete".into());
    }
    Ok(())
}
