//! pt-tok: parquet -> Megatron-LM / Megatron-Core indexed dataset (MMIDIDX v1) .bin/.idx.
//!
//! This is the worker behind `python/pt_tokenize.py --engine rust` and `python/pt_tokenize_ray.py`. The Python driver
//! does planning, resume, sharding and manifests; this program only turns parquet text into token files.
//! See README.md in this directory for the full option list and the task protocol.
//!
//!   pt-tok --tokenizer <tokenizer.json or a directory with it> --eod <token> [--key text] [--max-docs N]
//!          [--threads N] [--inflight T] [--window R] [--batch B]
//!   stdin : one JSON task per line {"src", "lo", "hi", "rg": bool, "prefix", "tmp"}
//!           rg = true -> row groups lo..hi (end exclusive) of src, else the whole file
//!   stdout: one JSON line per finished task {"prefix", "docs", "tokens", "text_chars", "seconds"} or {"prefix", "error"}
//!
//! Encode engines (--engine): `hf` is Hugging Face tokenizers; `gigatoken` (Cargo feature `gigatoken`, the vendored
//! crate in ../third_party/gigatoken) encodes byte-level BPE and SentencePiece-style BPE tokenizer.json files with the
//! same token ids, several times faster; `auto` uses gigatoken when it can load the tokenizer and passes the startup
//! self-check, else hf. Default: $PT_TOK_ENGINE, else `auto` in a build with the feature and `hf` without it.
//! Everything else (task protocol, dtype, EOD, skipped texts, output files) is shared.
//!
//! Output is the same as the Python engine of pt_tokenize.py: null/empty texts are skipped, every text is encoded
//! without special tokens (tokenizers 0.23.2, the same version as the Python package), EOD is appended to every
//! document, dtype is uint16 if the vocabulary (with added tokens) has fewer than 65500 entries else int32, and
//! <tmp>.bin/.idx are written first and then renamed to <prefix>.bin/.idx.
//!
//! Streaming: tasks start as their stdin line arrives (a long-lived pt-tok can be fed a work queue) and up to
//! --inflight tasks run at once, each on its own coordinator thread. A task streams its row groups through one rayon
//! pool: up to --window row groups are in flight, each decoded and encoded (documents in parallel), and the coordinator
//! writes finished ones in row-group order while the pool keeps working, so there is no barrier between windows and
//! file writes never hold a pool thread. Parquet metadata is read once per task; encode_fast (no offsets), zero-copy
//! &str from arrow, mimalloc.

use anyhow::{anyhow, bail, Context, Result};
use arrow_array::{Array, LargeStringArray, StringArray, StringViewArray};
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::arrow::ProjectionMask;
use rayon::prelude::*;
use serde::Deserialize;
use std::fs::File;
use std::io::{BufRead, BufWriter, Write};
use std::collections::BTreeMap;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;
use tokenizers::Tokenizer;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Deserialize, Clone)]
struct Task {
    src: String,
    lo: u64,
    hi: u64,
    #[serde(default)]
    rg: bool,
    prefix: String,
    tmp: String,
}

struct Args {
    tokenizer: String,
    eod: String,
    key: String,
    max_docs: usize,
    threads: usize,
    batch: usize,
    inflight: usize,
    window: usize,
    engine: String,
    #[cfg_attr(not(feature = "gigatoken"), allow(dead_code))]
    gt_cache_mb: usize,
}

const USAGE: &str = "\
usage: pt-tok --tokenizer <tokenizer.json | dir with tokenizer.json> --eod <token> [options] < tasks.jsonl

Reads one JSON task per line on stdin and writes one JSON result per line on stdout.
  task  : {\"src\": file.parquet, \"lo\": 0, \"hi\": 0, \"rg\": false, \"prefix\": out/name, \"tmp\": out/.name.tmp}
          rg = true -> only row groups lo..hi (end exclusive)
  result: {\"prefix\", \"docs\", \"tokens\", \"text_chars\", \"seconds\"} or {\"prefix\", \"error\"}

options:
  --tokenizer PATH  tokenizer.json, or a directory that contains it (required)
  --eod TOKEN       token appended to every document, e.g. '<|endoftext|>' (required)
  --key COLUMN      text column (default: text)
  --threads N       rayon pool size (default: all cores)
  --inflight T      tasks processed at once (default: max(2, threads/16))
  --window R        row groups in flight per task (default: max(4, 2*threads/inflight))
  --batch B         arrow record batch size when reading parquet (default: 4096)
  --engine E        hf | gigatoken | auto (default: $PT_TOK_ENGINE, else auto when built with the `gigatoken`
                    feature, else hf). gigatoken needs that feature and a byte-level or SentencePiece-style BPE
                    tokenizer.json; auto uses gigatoken when it can, else hf
  --gt-cache-mb M   gigatoken engine: pretoken-cache budget per thread in MiB (default 0 = gigatoken's 512); the
                    caches are most of the engine's memory on long-tailed text; the output does not depend on it
  --max-docs N      only the first N non-empty documents of every task (testing)
  -h, --help        this text
  -V, --version     print the version and the build's engines, e.g. \
                    `pt-tok 0.1.0 (tokenizers 0.23.2, gigatoken 0.11.0)` (gigatoken only in builds with the feature)
";

fn args() -> Result<Args> {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut m: BTreeMap<&str, String> = BTreeMap::new();
    let known = ["--tokenizer", "--eod", "--key", "--max-docs", "--threads", "--batch", "--inflight", "--window", "--engine",
                 "--gt-cache-mb"];
    let mut i = 0;
    while i < v.len() {
        let k = v[i].as_str();
        match k {
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            "-V" | "--version" => {
                let gt = if cfg!(feature = "gigatoken") { ", gigatoken 0.11.0" } else { "" };
                println!("pt-tok {} (tokenizers 0.23.2{gt})", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            _ => {}
        }
        let name = known.iter().find(|n| **n == k).ok_or_else(|| anyhow!("unknown argument {k:?}\n\n{USAGE}"))?;
        let val = v.get(i + 1).ok_or_else(|| anyhow!("{k} needs a value"))?;
        m.insert(name, val.clone());
        i += 2;
    }
    let num = |k: &str, d: usize| -> Result<usize> {
        m.get(k).map(|s| s.parse::<usize>().with_context(|| format!("{k} {s:?}"))).transpose().map(|x| x.unwrap_or(d))
    };
    Ok(Args {
        tokenizer: m.get("--tokenizer").cloned().ok_or_else(|| anyhow!("--tokenizer is required\n\n{USAGE}"))?,
        eod: m.get("--eod").cloned().ok_or_else(|| anyhow!("--eod is required\n\n{USAGE}"))?,
        key: m.get("--key").cloned().unwrap_or_else(|| "text".into()),
        max_docs: num("--max-docs", 0)?,
        threads: num("--threads", 0)?,
        batch: num("--batch", 4096)?.max(1),
        inflight: num("--inflight", 0)?,
        window: num("--window", 0)?,
        gt_cache_mb: num("--gt-cache-mb", 0)?,
        // $PT_TOK_ENGINE sets the default, so a driver can select the engine without passing --engine; without it a
        // build with the gigatoken feature uses auto (gigatoken when it can, else hf), one without it hf
        engine: m
            .get("--engine")
            .cloned()
            .or_else(|| std::env::var("PT_TOK_ENGINE").ok().filter(|s| !s.is_empty()))
            .unwrap_or_else(|| if cfg!(feature = "gigatoken") { "auto" } else { "hf" }.into()),
    })
}

/// `path` may be tokenizer.json itself or a directory that contains it (same rule as the Python driver)
fn tokenizer_file(path: &str) -> String {
    let p = std::path::Path::new(path);
    if p.is_dir() { p.join("tokenizer.json").to_string_lossy().into_owned() } else { path.to_string() }
}

/// encoded output of one row group: token bytes (already in the file dtype) + per-document lengths
#[derive(Default)]
struct Chunk {
    bytes: Vec<u8>,
    lens: Vec<i32>,
    chars: usize,
}

/// the encoder of a run: Hugging Face tokenizers, or gigatoken (same ids)
#[derive(Clone, Copy)]
enum Enc {
    Hf(&'static Tokenizer),
    #[cfg(feature = "gigatoken")]
    Gt(&'static GtEng),
}

/// gigatoken plus what it must not encode: code points for which it gives different ids than tokenizers (newer
/// Unicode tables, see unsafe_codepoints); documents that contain one are encoded with tokenizers
#[cfg(feature = "gigatoken")]
struct GtEng {
    g: gt::Gt,
    hf: &'static Tokenizer,
    /// one flag per code point 0..=0x10FFFF
    unsafe_cp: Vec<bool>,
    /// smallest unsafe code point (u32::MAX if none): texts below it skip the per-char lookup
    min_unsafe: u32,
    fallback_docs: std::sync::atomic::AtomicUsize,
}

#[cfg(feature = "gigatoken")]
impl GtEng {
    fn has_unsafe(&self, x: &str) -> bool {
        let m = self.min_unsafe;
        m != u32::MAX && x.chars().any(|c| (c as u32) >= m && self.unsafe_cp[c as usize])
    }
}

#[cfg(feature = "gigatoken")]
mod gt {
    use anyhow::{anyhow, Result};
    use gigatoken_rs::load_tokenizer::hf::{load_hf_slice, HfTokenizer};
    use gigatoken_rs::{encode_docs_ragged, sp_encode_docs_ragged, SentencePieceBPE, Tokenizer, WorkerPool};

    pub enum Gt {
        /// byte-level BPE (GPT-2 / tiktoken style: Qwen, Llama 3, ...); the pool keeps one forked tokenizer (and its
        /// pretoken cache) per rayon thread
        Bpe { tok: Tokenizer, pool: WorkerPool },
        /// SentencePiece-style BPE with byte_fallback (Llama 2, Gemma, ...)
        Sp(SentencePieceBPE),
    }

    impl Gt {
        /// `cache_mb` > 0: pretoken-cache budget per worker (else gigatoken's default)
        pub fn load(path: &str, cache_mb: usize) -> Result<Gt> {
            let data = std::fs::read(path).map_err(|e| anyhow!("{path}: {e}"))?;
            let t = load_hf_slice(&data).map_err(|e| {
                anyhow!("{}", e.chain().map(|c| c.to_string()).collect::<Vec<_>>().join(": "))
            })?;
            let budget = (cache_mb > 0).then(|| cache_mb << 20);
            Ok(match t {
                HfTokenizer::Bpe(mut tok) => {
                    if budget.is_some() {
                        tok.set_max_cache_bytes(budget);
                    }
                    Gt::Bpe { tok, pool: WorkerPool::new() }
                }
                HfTokenizer::SentencePiece(mut sp) => {
                    if budget.is_some() {
                        sp.set_max_cache_bytes(budget);
                    }
                    Gt::Sp(sp)
                }
            })
        }

        pub fn kind(&self) -> &'static str {
            match self {
                Gt::Bpe { .. } => "byte-level BPE",
                Gt::Sp(_) => "SentencePiece BPE",
            }
        }

        /// token ids of all documents (flat) + per-document lengths; parallel on the current rayon pool
        pub fn encode(&self, docs: &[&str]) -> (Vec<u32>, Vec<i64>) {
            match self {
                Gt::Bpe { tok, pool } => {
                    let b: Vec<&[u8]> = docs.iter().map(|d| d.as_bytes()).collect();
                    encode_docs_ragged(pool, tok, &b)
                }
                Gt::Sp(sp) => sp_encode_docs_ragged(sp, docs),
            }
        }
    }
}

/// texts that exercise pretokenizer and normalizer corners; gigatoken must give the same ids as tokenizers on all of
/// them before it is used (a cheap guard against tokenizer.json features it would silently ignore)
#[cfg(feature = "gigatoken")]
const SELF_CHECK: &[&str] = &[
    "Hello world! It's 2024-12-09, isn't it? I'm, you're, we'll, they've, she'd.",
    "  leading and trailing spaces  \n\n\ttabs\tand\r\nCRLF\n   \n",
    "Numbers 1234567890 3.14159 1,000,000 0x1F and ½ ² ٣ 一二三",
    "한국어 문장입니다. 띄어쓰기 없는문장도있고,  공백이  두 칸인 곳도 있다.",
    "日本語のテキストと中文文本，还有標點符號。",
    "Emoji 😀👍🏽 👨‍👩‍👧 and symbols ©®™ → ← ∑ ∫ √",
    "Ελληνικά, русский текст, עברית, العربية, हिन्दी, ไทย",
    "code: fn main() { println!(\"{}\", x[0] + y.z); } // comment\n\tif (a && b || !c) return;",
    "URLs https://example.com/path?q=1&r=2#frag and emails a.b@example.org",
    "Mixed CASE wordsAndCamelCase SNAKE_case kebab-case don'T WON'T",
    "<|endoftext|> <|im_start|>user\nhi<|im_end|> <s> </s> <bos> <eos> <pad> [CLS] <unk>",
    "a\u{00A0}b\u{2009}c\u{3000}d\u{200B}e\u{FEFF}f",
    "e\u{0301} vs \u{00E9}, \u{FB01}ne, \u{212B}ngstr\u{00F6}m",
    "\u{1F600}\u{0000}\u{0007}control\u{001B}[0m",
    "                                                                                ",
    "x",
    "!!!???...,,,;;;:::'''\"\"\"",
];

#[cfg(feature = "gigatoken")]
fn self_check(hf: &Tokenizer, g: &gt::Gt) -> Result<()> {
    let (ids, lens) = g.encode(SELF_CHECK);
    let mut off = 0usize;
    for (s, &n) in SELF_CHECK.iter().zip(&lens) {
        let want = hf.encode_fast(*s, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
        let got = &ids[off..off + n as usize];
        if got != want.as_slice() {
            bail!("gigatoken and tokenizers disagree on {s:?}: {got:?} vs {want:?}");
        }
        off += n as usize;
    }
    Ok(())
}

/// Unicode-version differences: gigatoken uses newer Unicode tables than tokenizers 0.23.2 (normalizers, pretokenizer
/// classes). With Qwen3 (NFC normalizer) about 160 code points differ, all combining marks added in Unicode 11-16 or
/// code points unassigned before Unicode 16: e.g. "\u{1AC6}\u{1ACA}" is put in canonical order by gigatoken's NFC and
/// left as is by tokenizers'. Every code point of the planes with assigned characters is encoded in a few short
/// contexts (a combining mark before / after to catch canonical reordering, letters and digits around for pretokenizer
/// classes) by both libraries; the code points where any context differs are returned (sorted). Same planes and
/// contexts as python/pt_tokenize.py.
#[cfg(feature = "gigatoken")]
const SCAN_PLANES: [u32; 5] = [0, 1, 2, 3, 14]; // 4-13 unassigned, 15-16 private use
#[cfg(feature = "gigatoken")]
const SCAN_CONTEXTS: [&str; 7] = ["{}", "a{}a", "{}\u{0334}", "\u{0334}{}", "{}\u{0301}", "\u{0301}{}", " {}{}1"];

#[cfg(feature = "gigatoken")]
fn unsafe_codepoints(hf: &Tokenizer, g: &gt::Gt) -> Result<Vec<u32>> {
    let cps: Vec<char> = SCAN_PLANES.iter().flat_map(|p| (p << 16)..((p + 1) << 16)).filter_map(char::from_u32).collect();
    let mut bad = vec![false; cps.len()];
    for ctx in SCAN_CONTEXTS {
        let xs: Vec<String> = cps.par_iter().map(|c| ctx.replace("{}", c.encode_utf8(&mut [0u8; 4]))).collect();
        let refs: Vec<&str> = xs.iter().map(|x| x.as_str()).collect();
        let (ids, lens) = g.encode(&refs);
        let mut off = Vec::with_capacity(lens.len() + 1);
        off.push(0usize);
        for &n in &lens {
            off.push(off.last().unwrap() + n as usize);
        }
        let diff: Vec<bool> = refs
            .par_iter()
            .enumerate()
            .map(|(i, x)| -> Result<bool> {
                let want = hf.encode_fast(*x, false).map_err(|e| anyhow!("{e}"))?;
                Ok(want.get_ids() != &ids[off[i]..off[i + 1]])
            })
            .collect::<Result<_>>()?;
        for (b, d) in bad.iter_mut().zip(diff) {
            *b |= d;
        }
    }
    Ok(cps.iter().zip(&bad).filter(|(_, b)| **b).map(|(c, _)| *c as u32).collect())
}

/// pick the encoder for `--engine`
fn engine(a: &Args, hf: &'static Tokenizer) -> Result<Enc> {
    match a.engine.as_str() {
        "hf" => {
            eprintln!("pt-tok: engine hf");
            Ok(Enc::Hf(hf))
        }
        #[cfg(feature = "gigatoken")]
        "gigatoken" | "auto" => {
            let path = tokenizer_file(&a.tokenizer);
            let r = gt::Gt::load(&path, a.gt_cache_mb).and_then(|g| self_check(hf, &g).map(|_| g));
            match r {
                Ok(g) => {
                    let t0 = Instant::now();
                    let bad = unsafe_codepoints(hf, &g)?;
                    let mut unsafe_cp = vec![false; 0x110000];
                    for &c in &bad {
                        unsafe_cp[c as usize] = true;
                    }
                    eprintln!(
                        "pt-tok: engine gigatoken ({}); {} code points encode differently from tokenizers (scan {:.1}s), \
                         documents containing them are encoded with tokenizers",
                        g.kind(),
                        bad.len(),
                        t0.elapsed().as_secs_f64()
                    );
                    if let Some(p) = std::env::var_os("PT_TOK_GT_UNSAFE_OUT") {
                        // diagnostics / tests: the list as JSON
                        std::fs::write(&p, serde_json::to_string(&bad)?).with_context(|| format!("{p:?}"))?;
                    }
                    let min_unsafe = bad.first().copied().unwrap_or(u32::MAX);
                    let e = GtEng { g, hf, unsafe_cp, min_unsafe, fallback_docs: Default::default() };
                    Ok(Enc::Gt(Box::leak(Box::new(e))))
                }
                Err(e) if a.engine == "auto" => {
                    eprintln!("pt-tok: engine hf (gigatoken not used: {e:#})");
                    Ok(Enc::Hf(hf))
                }
                Err(e) => Err(e.context(format!("--engine gigatoken cannot use {path} (use --engine hf or auto)"))),
            }
        }
        #[cfg(not(feature = "gigatoken"))]
        "gigatoken" => bail!("--engine gigatoken: this pt-tok was built without the `gigatoken` feature"),
        #[cfg(not(feature = "gigatoken"))]
        "auto" => {
            eprintln!("pt-tok: engine hf (auto: built without the `gigatoken` feature)");
            Ok(Enc::Hf(hf))
        }
        e => bail!("--engine {e:?}: expected hf, gigatoken or auto"),
    }
}

#[derive(Clone, Copy)]
struct Ctx {
    enc: Enc,
    eod: u32,
    wide: bool,
    key: &'static str,
    batch: usize,
}

fn push_ids(c: &mut Chunk, ids: &[u32], eod: u32, wide: bool) {
    if wide {
        c.bytes.reserve((ids.len() + 1) * 4);
        for &t in ids.iter().chain(std::iter::once(&eod)) {
            c.bytes.extend_from_slice(&(t as i32).to_le_bytes());
        }
    } else {
        c.bytes.reserve((ids.len() + 1) * 2);
        for &t in ids.iter().chain(std::iter::once(&eod)) {
            c.bytes.extend_from_slice(&(t as u16).to_le_bytes());
        }
    }
    c.lens.push((ids.len() + 1) as i32);
}

/// push_ids for a ragged batch (flat ids + per-document lengths), written straight into the file dtype
#[cfg(feature = "gigatoken")]
/// `fix`: (document index, ids) to use instead of gigatoken's, ascending
fn push_flat(c: &mut Chunk, ids: &[u32], lens: &[i64], fix: &[(usize, Vec<u32>)], eod: u32, wide: bool) {
    let item = if wide { 4 } else { 2 };
    c.bytes.reserve((ids.len() + lens.len()) * item);
    c.lens.reserve(lens.len());
    let mut off = 0usize;
    let mut fix = fix.iter().peekable();
    for (i, &n) in lens.iter().enumerate() {
        let mut doc = &ids[off..off + n as usize];
        off += n as usize;
        if let Some((_, f)) = fix.next_if(|(j, _)| *j == i) {
            doc = f;
        }
        let n = doc.len() as i64;
        if wide {
            for &t in doc {
                c.bytes.extend_from_slice(&(t as i32).to_le_bytes());
            }
            c.bytes.extend_from_slice(&(eod as i32).to_le_bytes());
        } else {
            for &t in doc {
                c.bytes.extend_from_slice(&(t as u16).to_le_bytes());
            }
            c.bytes.extend_from_slice(&(eod as u16).to_le_bytes());
        }
        c.lens.push((n + 1) as i32);
    }
}

/// non-empty texts of an arrow string column, zero-copy
fn strs(col: &dyn Array) -> Result<Vec<&str>> {
    let mut out = Vec::with_capacity(col.len());
    macro_rules! take {
        ($a:expr) => {
            for i in 0..$a.len() {
                if $a.is_valid(i) {
                    let s = $a.value(i);
                    if !s.is_empty() {
                        out.push(s);
                    }
                }
            }
        };
    }
    if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
        take!(a);
    } else if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
        take!(a);
    } else if let Some(a) = col.as_any().downcast_ref::<StringViewArray>() {
        take!(a);
    } else {
        bail!("column type {:?} is not a string", col.data_type());
    }
    Ok(out)
}

/// decode + encode row groups `rgs` of `src` (in order); stops after `limit` documents if limit > 0
fn encode_rgs(src: &str, meta: &ArrowReaderMetadata, rgs: Vec<usize>, cx: &Ctx, limit: usize) -> Result<Chunk> {
    let f = File::open(src).with_context(|| src.to_string())?;
    let b = ParquetRecordBatchReaderBuilder::new_with_metadata(f, meta.clone());
    let schema = b.parquet_schema();
    let ci = schema
        .columns()
        .iter()
        .position(|c| c.path().parts().len() == 1 && c.name() == cx.key)
        .ok_or_else(|| anyhow!("no column {:?} in {}", cx.key, src))?;
    let mask = ProjectionMask::leaves(schema, [ci]);
    let reader = b.with_projection(mask).with_batch_size(cx.batch).with_row_groups(rgs).build()?;
    let mut c = Chunk::default();
    for rb in reader {
        let rb = rb?;
        let mut xs = strs(rb.column(0).as_ref())?;
        if limit > 0 && c.lens.len() + xs.len() > limit {
            xs.truncate(limit - c.lens.len());
        }
        c.chars += xs.iter().map(|x| x.chars().count()).sum::<usize>();
        match cx.enc {
            Enc::Hf(tok) => {
                let enc: Vec<Vec<u32>> = xs
                    .par_iter()
                    .with_min_len(16)
                    .map(|x| tok.encode_fast(*x, false).map(|e| e.get_ids().to_vec()).map_err(|e| anyhow!("{e}")))
                    .collect::<Result<_>>()?;
                for ids in &enc {
                    push_ids(&mut c, ids, cx.eod, cx.wide);
                }
            }
            #[cfg(feature = "gigatoken")]
            Enc::Gt(e) => {
                let (ids, lens) = e.g.encode(&xs);
                if lens.len() != xs.len() {
                    bail!("gigatoken returned {} documents for {}", lens.len(), xs.len());
                }
                let fix: Vec<(usize, Vec<u32>)> = if e.min_unsafe == u32::MAX {
                    Vec::new()
                } else {
                    xs.par_iter()
                        .enumerate()
                        .filter(|(_, x)| e.has_unsafe(x))
                        .map(|(i, x)| {
                            e.hf.encode_fast(*x, false).map(|r| (i, r.get_ids().to_vec())).map_err(|e| anyhow!("{e}"))
                        })
                        .collect::<Result<_>>()?
                };
                e.fallback_docs.fetch_add(fix.len(), std::sync::atomic::Ordering::Relaxed);
                push_flat(&mut c, &ids, &lens, &fix, cx.eod, cx.wide);
            }
        }
        if limit > 0 && c.lens.len() >= limit {
            break;
        }
    }
    Ok(c)
}

fn inflight(a: &Args) -> usize {
    if a.inflight > 0 { a.inflight } else { (rayon::current_num_threads() / 16).max(2) }
}

fn write_idx(path: &str, lens: &[i32], wide: bool) -> Result<()> {
    let item: i64 = if wide { 4 } else { 2 };
    let n = lens.len() as u64;
    let mut buf: Vec<u8> = Vec::with_capacity(9 + 8 + 1 + 16 + lens.len() * 20 + 8);
    buf.extend_from_slice(b"MMIDIDX\x00\x00");
    buf.extend_from_slice(&1u64.to_le_bytes());
    buf.push(if wide { 4u8 } else { 8u8 });
    buf.extend_from_slice(&n.to_le_bytes());
    buf.extend_from_slice(&(n + 1).to_le_bytes());
    for l in lens {
        buf.extend_from_slice(&l.to_le_bytes());
    }
    let mut p: i64 = 0;
    for l in lens {
        buf.extend_from_slice(&p.to_le_bytes());
        p += *l as i64 * item;
    }
    for d in 0..=n as i64 {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    std::fs::write(path, buf)?;
    Ok(())
}

fn run(t: &Task, a: &Args, cx: Ctx) -> Result<serde_json::Value> {
    let t0 = Instant::now();
    if !t.src.ends_with(".parquet") {
        bail!("rust engine reads parquet only: {}", t.src);
    }
    if let Some(d) = std::path::Path::new(&t.prefix).parent() {
        std::fs::create_dir_all(d)?;
    }
    let meta = ArrowReaderMetadata::load(&File::open(&t.src).with_context(|| t.src.clone())?, ArrowReaderOptions::new())?;
    let nrg = meta.metadata().num_row_groups();
    let rgs: Vec<usize> = if t.rg { (t.lo as usize..t.hi as usize).collect() } else { (0..nrg).collect() };
    let mut bin = BufWriter::with_capacity(32 << 20, File::create(format!("{}.bin", t.tmp))?);
    let (mut lens, mut chars): (Vec<i32>, usize) = (Vec::new(), 0);
    if a.max_docs > 0 {
        // a document limit is a prefix of the file: sequential row groups
        let c = encode_rgs(&t.src, &meta, rgs, &cx, a.max_docs)?;
        bin.write_all(&c.bytes)?;
        lens = c.lens;
        chars = c.chars;
    } else {
        // stream row groups through the pool: keep `win` in flight, write finished ones in order as they arrive
        let win = if a.window > 0 { a.window } else { (2 * rayon::current_num_threads() / inflight(a)).max(4) };
        let (tx, rx) = mpsc::channel::<(usize, Result<Chunk>)>();
        let src = Arc::new(t.src.clone());
        let (mut sent, mut wrote) = (0usize, 0usize);
        let mut done: BTreeMap<usize, Chunk> = BTreeMap::new();
        while wrote < rgs.len() {
            while sent < rgs.len() && sent - wrote < win {
                let (tx, src, meta, g, i) = (tx.clone(), src.clone(), meta.clone(), rgs[sent], sent);
                rayon::spawn(move || {
                    let _ = tx.send((i, encode_rgs(&src, &meta, vec![g], &cx, 0)));
                });
                sent += 1;
            }
            let (i, r) = rx.recv()?;
            done.insert(i, r?);
            while let Some(c) = done.remove(&wrote) {
                bin.write_all(&c.bytes)?;
                lens.extend_from_slice(&c.lens);
                chars += c.chars;
                wrote += 1;
            }
        }
    }
    bin.flush()?;
    drop(bin);
    write_idx(&format!("{}.idx", t.tmp), &lens, cx.wide)?;
    std::fs::rename(format!("{}.bin", t.tmp), format!("{}.bin", t.prefix))?;
    std::fs::rename(format!("{}.idx", t.tmp), format!("{}.idx", t.prefix))?;
    let toks: i64 = lens.iter().map(|&l| l as i64).sum();
    Ok(serde_json::json!({"prefix": t.prefix, "docs": lens.len(), "tokens": toks, "text_chars": chars,
                          "seconds": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0}))
}

fn main() -> Result<()> {
    let a: &'static Args = Box::leak(Box::new(args()?));
    if a.threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(a.threads).build_global()?;
    }
    let tok: &'static Tokenizer =
        Box::leak(Box::new(Tokenizer::from_file(tokenizer_file(&a.tokenizer)).map_err(|e| anyhow!("{}: {e}", a.tokenizer))?));
    let eod = tok.token_to_id(&a.eod).ok_or_else(|| anyhow!("EOD {:?} not in tokenizer", a.eod))?;
    let cx = Ctx { enc: engine(a, tok)?, eod, wide: tok.get_vocab_size(true) >= 65500, key: &a.key, batch: a.batch };
    // stdin -> queue as lines arrive (streaming); `inflight` coordinator threads take tasks from it
    let (qtx, qrx) = mpsc::channel::<Task>();
    let qrx = Arc::new(Mutex::new(qrx));
    let out = Arc::new(Mutex::new(std::io::stdout()));
    let workers: Vec<_> = (0..inflight(a))
        .map(|_| {
            let (qrx, out) = (qrx.clone(), out.clone());
            std::thread::spawn(move || loop {
                let t = match qrx.lock().unwrap().recv() {
                    Ok(t) => t,
                    Err(_) => break,
                };
                let r = run(&t, a, cx).unwrap_or_else(|e| {
                    let _ = std::fs::remove_file(format!("{}.bin", t.tmp));
                    let _ = std::fs::remove_file(format!("{}.idx", t.tmp));
                    serde_json::json!({"prefix": t.prefix, "error": format!("{e:#}")})
                });
                let mut o = out.lock().unwrap();
                let _ = writeln!(o, "{}", r);
                let _ = o.flush();
            })
        })
        .collect();
    for l in std::io::stdin().lock().lines() {
        let l = l?;
        if l.trim().is_empty() {
            continue;
        }
        qtx.send(serde_json::from_str::<Task>(&l).with_context(|| format!("bad task line {l:?}"))?)?;
    }
    drop(qtx);
    for w in workers {
        let _ = w.join();
    }
    #[cfg(feature = "gigatoken")]
    if let Enc::Gt(e) = cx.enc {
        let n = e.fallback_docs.load(std::sync::atomic::Ordering::Relaxed);
        if n > 0 {
            eprintln!("pt-tok: gigatoken: {n} documents were encoded with tokenizers (code points listed at start)");
        }
    }
    Ok(())
}
