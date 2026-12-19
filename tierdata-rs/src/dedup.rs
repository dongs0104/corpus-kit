//! Cross-source dedup: exact (same normalized hash as L1) + MinHash LSH near-dup, on the shared-FS claim queue.
//!
//! Every stage keeps its memory bounded by one task (an input file / row-group range, or one of P partitions), except
//! `cluster` and `simmerge` (one task each) whose memory grows with the number of documents that have a duplicate.
//! Stages (all under `<run>/`; each stage claims its tasks under claims/<stage>/, so several processes and hosts can share it)
//!   plan      input list, row counts, global doc ids (source priority order, then sorted file order, then row order) -> plan.json
//!   map       task = input file (or K row groups). Per document: exact hash, length, word count, MinHash signature.
//!             map/<task>.bin: (band key, band, doc) records split by key into P partitions (one file, per-partition offsets)
//!             map/<task>.sig: per document exact hash, word count and the signature (low --sig-bits bits of each value)
//!             map/<task>.meta: raw character count and word count (bits 30/31: blank/exempt)
//!             map/<task>.decon: optional eval flags, one byte per document in map order
//!             map/<task>.high: high words of 128-bit exact keys, partitioned like the exact records in .bin
//!   bucket    task = band partition q. Sorts the records of q from every map output and forms buckets (same band and key).
//!             Exact buckets -> star edges (no verification) bucket/p<q>.xedges, their docs bucket/p<q>.exact.
//!             MinHash buckets with >= 2 docs are routed to verify partition v = hash(smallest doc) -> bucket/p<q>.bkt
//!   need      task = verify partition v. Collects v's buckets from every bucket output and merges identical buckets (the
//!             same docs found by several bands give the same edges): need/p<v>.bkt (unique buckets with multiplicity) and
//!             need/p<v>.need (sorted docs whose signature v needs, indexed by map task)
//!   gather    task = map task t. Reads t's slice of every need list and its own .sig sequentially (skipping blocks with no
//!             needed doc) -> gather/<t>.sig: the requested signatures, split by verify partition
//!   verify    task = verify partition v. Loads only v's signatures and runs the bucket verification:
//!             the smallest doc of the bucket is the representative; a doc gets an edge to it if equal signature values >=
//!             min_eq. Among the docs that did not pass, the smallest becomes the next representative, and so on -> verify/p<v>.edges
//!   cluster   single task. Marks the docs that have an edge (bitmap + rank = compact ids), lock-free union-find over the
//!             compact ids, keeps one doc per cluster -> cluster/{touched.bits, touched.rank, rep.u64, csize.u32, flags.u8}
//!   simgather task = map task t. Sends each doc of a multi-doc cluster (with its signature) to partition hash(kept doc)
//!   sim       task = partition. Fraction of signature values equal to the kept document's, per removed doc
//!   simmerge  single task. -> cluster/sim.f16 and the similarity histogram
//!   write     task = input file. <out_dir>/<source>/<file>.parquet (row, keep, cluster_id, cluster_size, exact_dup, max_sim_to_kept)
//!   summary   summary.json (per-source counts, overlap matrix, cluster distribution, per-stage time and peak memory)
//!
//! Normalization and hashing (Python reference: scripts/dedup_ref.py)
//!   exact  : blake2b-64(re.sub(r"\s+", " ", text.lower()).strip()) — same as tierdata.l1._norm_hash
//!   words  : re.findall(r"[^\W_]+", re.sub(r"\d+", "0", text.lower()))  (punctuation and symbols separate words, digit runs become "0")
//!   shingle: blake2b-32 (digest_size=4, little endian) of the UTF-8 of 5 consecutive words joined with " "
//!   MinHash: datasketch 2.x default (affine32): h = fmix32(shingle); perm_k = a_k*h + b_k mod 2^32; seed=1, 112 permutations
//!   LSH    : 14 bands × 8 rows (band keys always use the full 32-bit values). Documents with fewer than 5 words get no
//!            MinHash and are matched only exactly.
//!   edge   : number of equal values among the 112 signature values >= min_eq.
//!            --sig-bits 32 (default): min_eq = ceil(min_sim × 112) (min_sim 0.7 -> 79).
//!            --sig-bits b in {16, 8} (b-bit MinHash: only the low b bits of each value are kept and compared): two values
//!            agree with probability J + (1 - J) / 2^b for Jaccard J, so min_eq = ceil(112 × (min_sim + (1 - min_sim) / 2^b))
//!            and max_sim_to_kept is the corrected estimate (f - 2^-b) / (1 - 2^-b) of the matching fraction f, clipped to [0, 1].
//! Kept document: per cluster, the minimum of (source priority, larger character count first, smaller doc id). cluster_id = its global doc id.
//!
//! Options of the plan (defaults keep the v3 behaviour and output):
//!   --shingle char5 : shingles are 5 consecutive characters of the exact-normalized text (lowercase, whitespace runs -> " ")
//!                     instead of 5 words; the word count field then holds the character count (fewer than 5 -> exact only).
//!                     Works for scripts without spaces (Chinese, Japanese, Thai) and for short templated pages.
//!   --shingle auto  : per document by script (letters counted after lowercasing, see script_of): Hangul (ko), Han/Kana
//!                     (cjk) or Thai/Lao/Khmer/Myanmar (sea) dominant -> char5, otherwise (other) word5. The class is also stored
//!                     in the top 2 bits of the word count field of map/*.sig, so thresholds can differ per class.
//!   --min-sim-by ko=0.85,cjk=0.85,sea=0.85,other=0.7 / --min-cont-by ...: per-class thresholds (unset classes use
//!                     --min-sim / --min-cont); a pair uses the stricter of its two classes (containment off if off for either)
//!   --digits keep   : digit runs stay as they are (default "zero": every digit run becomes "0", so pages that differ only in
//!                     numbers, such as phone numbers, filings or prices, look identical)
//!   --min-cont C    : a pair also counts as similar when the estimated containment of the smaller shingle set in the larger
//!                     is >= C: C = J (n_a + n_b) / ((1 + J) min(n_a, n_b)) with J the signature estimate and n the shingle
//!                     counts; only when J >= 0.25 (below that the estimate is noise). Used by verify (edges) and rep-verify.
//!   --rep-verify    : the sim stage re-decides each cluster against representatives instead of keeping one doc per
//!                     union-find component: members in keep order (kept doc first, then source priority, more shingles, doc id)
//!                     are compared with the representatives so far; a member similar to one (signature J >= min_sim, or
//!                     containment in it >= min_cont, or the same exact hash) is removed and joins that representative's
//!                     cluster, otherwise it becomes a representative and is kept. This cuts chains A~B~C where A and C
//!                     differ. Clusters of >= 2^16 docs are re-decided per sim partition (the kept doc is in every partition),
//!                     so duplicates across partitions of a giant cluster can both stay. simmerge then rewrites
//!                     cluster/{rep.u64, csize.u32, flags.u8} (union-find versions kept as *.uf) and cluster/repverify.json.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, RecordBatch, UInt32Array, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::blake2b::{b2b32, b2b64};
use crate::dedup_tables::*;
use crate::pytables::{PY_DIGIT, PY_WHITESPACE};
use crate::queue::{self, Claim, Log, Queue, QueueOpts, Task};

pub mod marin;
mod sketch;
pub(crate) mod sequence;
use marin::ExactKey;

// Temporary cluster flags used before exact copies are assigned their final representatives.
const EXEMPT: u8 = 1 << 4;
const EXACT_COPY: u8 = 1 << 5;
const PREFERRED_COPY: u8 = 1 << 6;
const SKIP_VERIFY: u8 = EXEMPT | EXACT_COPY;

pub const NGRAM: usize = 5;
pub const BANDS: usize = 14;
pub const ROWS: usize = 8;
pub const NPERM: usize = BANDS * ROWS;
const DOC_MASK: u64 = (1u64 << 56) - 1;
/// map records store the doc as an offset within the map task: 28 bits (+ 4 bits band)
/// LSH layout of the band keys (a plan property, set by make_plan / load_plan): 0 = "14x8" (14 bands of 8 consecutive
/// values, band field 4 bits), 1 = "16x7x2" (16 bands of 7 consecutive values + 16 bands of 7 values at stride 16 =
/// 32 bands over the same 112 values, band field 6 bits)
static LSH: AtomicU8 = AtomicU8::new(0);
pub const LSH_NAMES: [&str; 2] = ["14x8", "16x7x2"];
const MARIN_LSH: u8 = 2;
fn layout_name(lsh: u8) -> &'static str {
    if lsh == MARIN_LSH {
        "26x11"
    } else {
        LSH_NAMES[lsh as usize]
    }
}
pub fn set_lsh(l: u8) {
    LSH.store(l, Ordering::Relaxed);
}
fn lsh_groups() -> &'static [Vec<usize>] {
    static G: [OnceLock<Vec<Vec<usize>>>; 2] = [OnceLock::new(), OnceLock::new()];
    let l = LSH.load(Ordering::Relaxed) as usize;
    G[l].get_or_init(|| match l {
        0 => (0..BANDS).map(|b| (b * ROWS..(b + 1) * ROWS).collect()).collect(),
        _ => (0..16).map(|b| (b * 7..(b + 1) * 7).collect()).chain((0..16).map(|b| (b..112).step_by(16).collect())).collect(),
    })
}
/// number of MinHash bands; the exact-hash key uses band id = nbands()
pub fn nbands() -> usize {
    if LSH.load(Ordering::Relaxed) == MARIN_LSH {
        26
    } else {
        lsh_groups().len()
    }
}
fn exact_band() -> u64 {
    nbands() as u64
}
/// bits of the doc offset in a map key record (the rest of the u32 is the band id)
fn local_bits() -> u32 {
    if LSH.load(Ordering::Relaxed) == 0 { 28 } else { 26 }
}
/// band keys of one signature (values) in the current layout
pub fn sig_band_keys(v: &[u32]) -> Vec<u64> {
    band_iter(v).collect()
}

fn band_iter(v: &[u32]) -> impl Iterator<Item = u64> + '_ {
    let mut buf = [0u32; 8];
    lsh_groups()
        .iter()
        .enumerate()
        .map(move |(bd, g)| {
            for (i, &x) in g.iter().enumerate() {
                buf[i] = v[x];
            }
            band_key(bd, &buf[..g.len()])
        })
}
const MAP_MAGIC: &[u8; 8] = b"DDMAP003";
const BKT_MAGIC: &[u8; 8] = b"DDBKT003";
const NEED_MAGIC: &[u8; 8] = b"DDNED003";
const GAT_MAGIC: &[u8; 8] = b"DDGAT003";
const SIMG_MAGIC: &[u8; 8] = b"DDSMG003";
const SIMT_MAGIC: &[u8; 8] = b"DDSMT001";
/// text verify: a doc keeps at most this many n-gram hashes (above it, only hashes divisible by 2^s, s as small as possible)
const TEXT_CAP: usize = 8192;
/// text verify: representatives scanned in full per member before switching to the band index (Marin: exact_scan_maximum 256)
const TEXT_REP_SCAN: usize = 256;
/// clusters of at least this many docs are spread over all sim partitions
const BIG_CLUSTER: usize = 1 << 16;

// ---------------------------------------------------------------- shingle mode (set from the plan before any map work)

const MODE_CHAR5: u8 = 1;
const MODE_KEEP_DIGITS: u8 = 2;
const MODE_AUTO: u8 = 4;
const MODE_CLASS: u8 = 8;
/// char shingles hashed by `cp5_hash` (codepoints packed + fmix64) instead of b2b32 of their UTF-8 bytes
const MODE_FAST_HASH: u8 = 16;
/// word shingles: per-word FNV-1a over codepoints, 5 word hashes combined by multiply + fmix64 (instead of b2b32 of the joined bytes)
const MODE_FAST_WORD: u8 = 32;
static MODE: AtomicU8 = AtomicU8::new(0);

pub const SH_WORD: u8 = 0;
pub const SH_CHAR: u8 = 1;
pub const SH_AUTO: u8 = 2;
pub const SH_NAMES: [&str; 3] = ["word5", "char5", "auto"];
/// script classes
pub const NCLS: usize = 4;
pub const CLS_NAMES: [&str; NCLS] = ["other", "ko", "cjk", "sea"];
/// word count field of map/*.sig: low 30 bits count, top 2 bits script class
const NW_MASK: u32 = (1 << 30) - 1;
#[inline]
fn nw_count(x: u32) -> u32 {
    x & NW_MASK
}
#[inline]
fn nw_cls(x: u32) -> usize {
    (x >> 30) as usize
}

/// shingle mode for process_cap: SH_WORD / SH_CHAR / SH_AUTO, keep_digits = no digit-run normalization,
/// class = compute the script class of every document (auto, or per-class thresholds)
/// turn the fast char-shingle hash on or off (kept apart from set_mode: a plan property, see Plan::fast_hash)
pub fn set_fast_hash(on: bool) {
    if on {
        MODE.fetch_or(MODE_FAST_HASH, Ordering::Relaxed);
    } else {
        MODE.fetch_and(!MODE_FAST_HASH, Ordering::Relaxed);
    }
}

/// 5 codepoints (21 bits each, packed without loss) -> 32-bit hash
#[inline]
pub fn cp5_hash(w: &[u32]) -> u32 {
    let k1 = w[0] as u64 | (w[1] as u64) << 21 | (w[2] as u64) << 42;
    let k2 = w[3] as u64 | (w[4] as u64) << 21;
    (fmix64(k1 ^ fmix64(k2 ^ 0x9E37_79B9_7F4A_7C15)) >> 32) as u32
}

/// bytes -> 32-bit hash (8-byte words through fmix64; for text-verify n-grams, which never leave one run)
#[inline]
pub fn fast_hash(b: &[u8]) -> u32 {
    let mut h = 0x243F_6A88_85A3_08D3u64 ^ (b.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut ch = b.chunks_exact(8);
    for c in &mut ch {
        h = fmix64(h ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    }
    let r = ch.remainder();
    if !r.is_empty() {
        let mut t = [0u8; 8];
        t[..r.len()].copy_from_slice(r);
        h = fmix64(h ^ u64::from_le_bytes(t)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    }
    (fmix64(h) >> 32) as u32
}

/// turn the fast word-shingle hash on or off (a plan property, see Plan::fast_word)
pub fn set_fast_word(on: bool) {
    if on {
        MODE.fetch_or(MODE_FAST_WORD, Ordering::Relaxed);
    } else {
        MODE.fetch_and(!MODE_FAST_WORD, Ordering::Relaxed);
    }
}

/// 5 word hashes (64-bit) -> 32-bit shingle hash
#[inline]
pub fn w5_hash(w: &[u64]) -> u32 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64;
    for &x in &w[..NGRAM] {
        h = (h ^ x).wrapping_mul(0xFF51_AFD7_ED55_8CCD).rotate_left(29);
    }
    (fmix64(h) >> 32) as u32
}

pub fn set_mode(shingle: u8, keep_digits: bool, class: bool) {
    let m = match shingle {
        SH_CHAR => MODE_CHAR5,
        SH_AUTO => MODE_AUTO | MODE_CLASS,
        _ => 0,
    } | if keep_digits { MODE_KEEP_DIGITS } else { 0 }
        | if class { MODE_CLASS } else { 0 };
    MODE.store(m, Ordering::Relaxed);
}

/// script of a (lowercased) character: 1 Hangul, 2 Han/Kana, 3 Thai/Lao/Myanmar/Khmer, 0 other letter, 255 not a letter
#[inline]
fn script_of(c: char, k: u8) -> u8 {
    let u = c as u32;
    match u {
        0xAC00..=0xD7A3 | 0x1100..=0x11FF | 0x3130..=0x318F | 0xA960..=0xA97F | 0xD7B0..=0xD7FF => 1,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF | 0x20000..=0x3134F | 0x3040..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9F => 2,
        0x0E00..=0x0EFF | 0x1000..=0x109F | 0x1780..=0x17FF => 3,
        _ if k & C_WORD != 0 && k & C_DIGIT == 0 => 0,
        _ => 255,
    }
}

/// script class of a text: the largest of Hangul, Han/Kana and Thai-like letter counts against other letters / 3
/// (a Latin word has several letters, a Hangul syllable or Han character is about a word)
fn class_of(s: &str) -> u8 {
    let t = tabs();
    // ASCII: script 0 or none (never 1-3), from a table; other characters decoded
    static A: OnceLock<[u8; 128]> = OnceLock::new();
    let a = A.get_or_init(|| std::array::from_fn(|i| (script_of(i as u8 as char, tabs().cls(i as u8 as char)) == 0) as u8));
    let b = s.as_bytes();
    let mut n = [0u64; NCLS];
    let mut i = 0;
    while i < b.len() {
        let x = b[i];
        if x < 0x80 {
            n[0] += a[x as usize] as u64;
            i += 1;
            continue;
        }
        let c = s[i..].chars().next().unwrap();
        let k = script_of(c, t.cls(c));
        if k != 255 {
            n[k as usize] += 1;
        }
        i += c.len_utf8();
    }
    dominant(n)
}

fn dominant(n: [u64; NCLS]) -> u8 {
    let w = [n[0] / 3, n[1], n[2], n[3]];
    let mut best = 0;
    for i in 1..NCLS {
        if w[i] > w[best] {
            best = i;
        }
    }
    best as u8
}

/// minimum signature Jaccard for the containment test (below it the estimate is dominated by noise)
const CONT_MIN_J: f64 = 0.25;

/// estimated containment of the smaller shingle set in the larger, from the Jaccard estimate j and the shingle counts
#[inline]
pub fn cont_est(j: f64, na: u32, nb: u32) -> f64 {
    if j < CONT_MIN_J {
        return 0.0;
    }
    let (a, b) = (shingles_of(na) as f64, shingles_of(nb) as f64);
    (j * (a + b) / ((1.0 + j) * a.min(b))).min(1.0)
}

/// estimated containment of doc a in doc b
#[inline]
pub fn cont_in(j: f64, na: u32, nb: u32) -> f64 {
    if j < CONT_MIN_J {
        return 0.0;
    }
    let (a, b) = (shingles_of(na) as f64, shingles_of(nb) as f64);
    (j * (a + b) / ((1.0 + j) * a)).min(1.0)
}

/// shingle positions of a doc with n words (or characters in char5 mode)
#[inline]
fn shingles_of(n: u32) -> u32 {
    n.saturating_sub(NGRAM as u32 - 1).max(1)
}

// ---------------------------------------------------------------- character tables

const C_WHITESPACE: u8 = 1;
const C_WORD: u8 = 2;
const C_DIGIT: u8 = 4;
const C_IGN: u8 = 8;
const C_CASED: u8 = 16;
const L_SAME: u32 = u32::MAX;
const L_MULTI: u32 = u32::MAX - 1;

struct Tabs {
    cls: Vec<u8>,   // BMP
    lower: Vec<u32>, // BMP: L_SAME / L_MULTI / target character
}

fn in_ranges(t: &[(u32, u32)], c: u32) -> bool {
    let i = t.partition_point(|&(a, _)| a <= c);
    i > 0 && c <= t[i - 1].1
}

fn tabs() -> &'static Tabs {
    static T: OnceLock<Tabs> = OnceLock::new();
    T.get_or_init(|| {
        let mut cls = vec![0u8; 0x10000];
        let mut lower = vec![L_SAME; 0x10000];
        for (c, v) in cls.iter_mut().enumerate() {
            *v = cls_slow(c as u32);
        }
        for &(a, b) in PY_LOWER1 {
            if a < 0x10000 {
                lower[a as usize] = b;
            }
        }
        for &(a, _) in PY_LOWER_MULTI {
            if a < 0x10000 {
                lower[a as usize] = L_MULTI;
            }
        }
        Tabs { cls, lower }
    })
}

fn cls_slow(c: u32) -> u8 {
    let mut k = 0;
    if in_ranges(PY_WHITESPACE, c) {
        k |= C_WHITESPACE;
    }
    if in_ranges(PY_WORD, c) {
        k |= C_WORD;
    }
    if in_ranges(PY_DIGIT, c) {
        k |= C_DIGIT;
    }
    if in_ranges(SIG_IGN, c) {
        k |= C_IGN;
    }
    if in_ranges(SIG_CASED, c) {
        k |= C_CASED;
    }
    k
}

impl Tabs {
    #[inline]
    fn cls(&self, c: char) -> u8 {
        let u = c as u32;
        if u < 0x10000 {
            self.cls[u as usize]
        } else {
            cls_slow(u)
        }
    }
    #[inline]
    fn push_lower(&self, c: char, out: &mut String) {
        let u = c as u32;
        let m = if u < 0x10000 {
            self.lower[u as usize]
        } else {
            match PY_LOWER1.binary_search_by_key(&u, |x| x.0) {
                Ok(i) => PY_LOWER1[i].1,
                Err(_) => {
                    if PY_LOWER_MULTI.iter().any(|x| x.0 == u) {
                        L_MULTI
                    } else {
                        L_SAME
                    }
                }
            }
        };
        if m == L_SAME {
            out.push(c)
        } else if m == L_MULTI {
            out.push_str(PY_LOWER_MULTI.iter().find(|x| x.0 == u).unwrap().1)
        } else {
            out.push(char::from_u32(m).unwrap())
        }
    }
}

/// Python handle_capital_sigma (i = byte position of the Σ)
fn final_sigma(s: &str, i: usize) -> bool {
    let t = tabs();
    let mut fin = false;
    for c in s[..i].chars().rev() {
        let k = t.cls(c);
        if k & C_IGN != 0 {
            continue;
        }
        fin = k & C_CASED != 0;
        break;
    }
    if !fin {
        return false;
    }
    for c in s[i + 2..].chars() {
        let k = t.cls(c);
        if k & C_IGN != 0 {
            continue;
        }
        return k & C_CASED == 0;
    }
    true
}

/// Python str.lower()
pub fn py_lower(s: &str, out: &mut String) {
    out.clear();
    out.reserve(s.len());
    if s.is_ascii() {
        out.push_str(s);
        out.make_ascii_lowercase();
        return;
    }
    let t = tabs();
    for (i, c) in s.char_indices() {
        if c.is_ascii() {
            out.push(c.to_ascii_lowercase());
        } else if c == '\u{3A3}' {
            out.push(if final_sigma(s, i) { '\u{3C2}' } else { '\u{3C3}' });
        } else {
            t.push_lower(c, out);
        }
    }
}

// ---------------------------------------------------------------- MinHash

pub const PERM_A: [u32; NPERM] = DS_PERM_A;
pub const PERM_B: [u32; NPERM] = DS_PERM_B;

#[inline(always)]
pub fn fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}

#[inline(always)]
fn fmix64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    h ^ (h >> 33)
}

#[inline(always)]
fn mh_body(hs: &[u32], sig: &mut [u32; NPERM]) {
    for &hv in hs {
        let h = fmix32(hv);
        for k in 0..NPERM {
            sig[k] = sig[k].min(PERM_A[k].wrapping_mul(h).wrapping_add(PERM_B[k]));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mh_avx2(hs: &[u32], sig: &mut [u32; NPERM]) {
    mh_body(hs, sig)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx2")]
unsafe fn mh_avx512(hs: &[u32], sig: &mut [u32; NPERM]) {
    use std::arch::x86_64::*;
    // Seven groups cover all 112 permutations. Keep minima in registers
    // across shingles. Low-word multiplication implements wrapping affine32.
    let mut minima = [_mm512_set1_epi32(-1); 7];
    let a: [_; 7] = std::array::from_fn(|i| _mm512_loadu_si512(PERM_A.as_ptr().add(16 * i).cast()));
    let b: [_; 7] = std::array::from_fn(|i| _mm512_loadu_si512(PERM_B.as_ptr().add(16 * i).cast()));
    for &h in hs {
        let x = _mm512_set1_epi32(fmix32(h) as i32);
        for i in 0..7 {
            let v = _mm512_add_epi32(_mm512_mullo_epi32(a[i], x), b[i]);
            minima[i] = _mm512_min_epu32(minima[i], v);
        }
    }
    for (i, v) in minima.into_iter().enumerate() {
        _mm512_storeu_si512(sig.as_mut_ptr().add(16 * i).cast(), v);
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub fn simd_level() -> u8 {
    0
}

/// SIMD level for MinHash: 2 = AVX-512, 1 = AVX2, 0 = scalar (TIERDATA_SIMD=avx2|scalar caps it)
#[cfg(target_arch = "x86_64")]
pub fn simd_level() -> u8 {
    static L: OnceLock<u8> = OnceLock::new();
    *L.get_or_init(|| {
        let cap = match std::env::var("TIERDATA_SIMD").as_deref() {
            Ok("scalar") => 0,
            Ok("avx2") => 1,
            _ => 2,
        };
        let hw = if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512vl") && std::arch::is_x86_feature_detected!("avx512bw") {
            2
        } else if std::arch::is_x86_feature_detected!("avx2") {
            1
        } else {
            0
        };
        hw.min(cap)
    })
}

pub fn minhash(hs: &[u32]) -> [u32; NPERM] {
    let mut sig = [u32::MAX; NPERM];
    #[cfg(target_arch = "x86_64")]
    {
        match simd_level() {
            2 => {
                unsafe { mh_avx512(hs, &mut sig) };
                return sig;
            }
            1 => {
                unsafe { mh_avx2(hs, &mut sig) };
                return sig;
            }
            _ => {}
        }
    }
    mh_body(hs, &mut sig);
    sig
}

/// 8 band values -> 64-bit key (the band number is mixed in too)
#[inline]
pub fn band_key(band: usize, v: &[u32]) -> u64 {
    let mut h = 0x243F_6A88_85A3_08D3u64 ^ (band as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for ch in v.chunks(2) {
        let w = ch[0] as u64 | (*ch.get(1).unwrap_or(&0) as u64) << 32;
        h = fmix64(h ^ w).wrapping_add(0x9E37_79B9_7F4A_7C15);
    }
    fmix64(h)
}

#[derive(Default)]
pub struct Scratch {
    scan: crate::decontam::Scratch,
    low: String,
    norm: String,
    wbuf: String,
    wpos: Vec<(u32, u32)>,
    ranges: Vec<(usize, usize)>,
    hs: Vec<u32>,
    wh: Vec<u64>,
    cpos: Vec<u32>,
    cps: Vec<u32>,
}

pub struct DocOut {
    pub exact: u64,
    pub len: u32,
    pub nwords: u32,
    pub sig: Option<[u32; NPERM]>,
    /// script class (0 when classes are not computed)
    pub cls: u8,
}

/// One document: exact hash, character count, word count, signature (None if fewer than 5 words)
#[allow(dead_code)]
pub fn process(text: &str, sc: &mut Scratch) -> DocOut {
    process_cap(text, sc, 0)
}

fn timed_minima(hs: &[u32], start: Option<Instant>) -> [u32; NPERM] {
    marin::tick(start, 3);
    let t = marin::timer();
    let sig = minhash(hs);
    marin::tick(t, 4);
    sig
}

fn norm_hash(text: &str, sc: &mut Scratch) -> u64 {
    let t = tabs();
    py_lower(text, &mut sc.low);
    // exact: runs of whitespace -> " ", strip both ends
    sc.norm.clear();
    let mut pend = false;
    for c in sc.low.chars() {
        if t.cls(c) & C_WHITESPACE != 0 {
            pend = !sc.norm.is_empty();
        } else {
            if pend {
                sc.norm.push(' ');
                pend = false;
            }
            sc.norm.push(c);
        }
    }
    b2b64(sc.norm.as_bytes())
}

// Fuse whitespace folding, script classification and FNV in one pass.
// Lowercase first to retain Python expansions and contextual final sigma.
fn fast_uncapped(text: &str, sc: &mut Scratch, mode: u8, t0: Option<Instant>) -> DocOut {
    py_lower(text, &mut sc.low);
    let t = tabs();
    sc.wh.clear();
    sc.norm.clear();
    sc.norm.reserve(sc.low.len());
    let mut counts = [0; NCLS];
    const INIT: u64 = 0xCBF2_9CE4_8422_2325;
    let (mut h, mut word, mut space) = (INIT, false, false);
    for c in sc.low.chars() {
        let k = t.cls(c);
        if k & C_WORD != 0 {
            word = true;
            h = (h ^ c as u64).wrapping_mul(0x0000_0100_0000_01B3);
        } else if word {
            sc.wh.push(fmix64(h));
            h = INIT;
            word = false;
        }
        if k & C_WHITESPACE != 0 {
            space = !sc.norm.is_empty();
            continue;
        }
        if space {
            sc.norm.push(' ');
            space = false;
        }
        sc.norm.push(c);
        if c.is_ascii() {
            counts[0] += (k & (C_WORD | C_DIGIT) == C_WORD) as u64;
        } else {
            let j = script_of(c, k);
            if j != 255 {
                counts[j as usize] += 1;
            }
        }
    }
    if word {
        sc.wh.push(fmix64(h));
    }
    let cls = if mode & MODE_CLASS != 0 { dominant(counts) } else { 0 };
    let exact = b2b64(sc.norm.as_bytes());
    let len = text.chars().count() as u32;
    marin::tick(t0, 1);
    let t0 = marin::timer();
    sc.hs.clear();
    let nw = if mode & MODE_AUTO != 0 && cls != 0 {
        char_windows(sc, mode & MODE_FAST_HASH != 0)
    } else {
        sc.hs.extend(sc.wh.windows(NGRAM).map(w5_hash));
        sc.wh.len()
    };
    let sig = (nw >= NGRAM).then(|| timed_minima(&sc.hs, t0));
    DocOut {
        exact,
        len,
        nwords: nw as u32,
        sig,
        cls,
    }
}

fn char_windows(sc: &mut Scratch, fast: bool) -> usize {
    if fast {
        sc.cps.clear();
        sc.cps.extend(sc.norm.chars().map(|c| c as u32));
        sc.hs.extend(sc.cps.windows(NGRAM).map(cp5_hash));
        sc.cps.len()
    } else {
        sc.cpos.clear();
        sc.cpos.extend(sc.norm.char_indices().map(|(i, _)| i as u32));
        sc.cpos.push(sc.norm.len() as u32);
        sc.hs
            .extend(sc.cpos.windows(NGRAM + 1).map(|w| b2b32(&sc.norm.as_bytes()[w[0] as usize..w[NGRAM] as usize])));
        sc.cpos.len() - 1
    }
}

/// As `process`, but words and shingles come from the first `max_chars` characters only (0 = whole text; the exact
/// hash and the character count always use the whole text). Python: words(text[:max_chars]).
pub fn process_cap(text: &str, sc: &mut Scratch, max_chars: usize) -> DocOut {
    let t0 = marin::timer();
    let mode = MODE.load(Ordering::Relaxed);
    if max_chars == 0 && mode & MODE_KEEP_DIGITS != 0 && mode & MODE_FAST_WORD != 0 && mode & MODE_CHAR5 == 0 {
        return fast_uncapped(text, sc, mode, t0);
    }
    let exact = norm_hash(text, sc);
    marin::tick(t0, 1);
    let t0 = marin::timer();
    let t = tabs();
    if max_chars > 0 {
        if let Some((cut, _)) = text.char_indices().nth(max_chars) {
            py_lower(&text[..cut], &mut sc.low);
        }
    }
    let keep_dig = mode & MODE_KEEP_DIGITS != 0;
    let len = text.chars().count() as u32;
    let cls = if mode & MODE_CLASS != 0 { class_of(&sc.low) } else { 0 };
    marin::tick(t0, 2);
    let t0 = marin::timer();
    if mode & MODE_CHAR5 != 0 || mode & MODE_AUTO != 0 && cls != 0 {
        // characters of the exact normalization (of the capped text), digit runs -> "0" unless kept
        sc.wbuf.clear();
        sc.cpos.clear();
        sc.cps.clear();
        let fast = mode & MODE_FAST_HASH != 0;
        let (mut pend, mut pdig) = (false, false);
        for c in sc.low.chars() {
            let k = t.cls(c);
            if k & C_WHITESPACE != 0 {
                pend = if fast { !sc.cps.is_empty() } else { !sc.wbuf.is_empty() };
                pdig = false;
                continue;
            }
            if pend {
                if fast {
                    sc.cps.push(' ' as u32);
                } else {
                    sc.cpos.push(sc.wbuf.len() as u32);
                    sc.wbuf.push(' ');
                }
                pend = false;
            }
            if !keep_dig && k & C_DIGIT != 0 {
                if !pdig {
                    if fast {
                        sc.cps.push('0' as u32);
                    } else {
                        sc.cpos.push(sc.wbuf.len() as u32);
                        sc.wbuf.push('0');
                    }
                    pdig = true;
                }
                continue;
            }
            pdig = false;
            if fast {
                sc.cps.push(c as u32);
            } else {
                sc.cpos.push(sc.wbuf.len() as u32);
                sc.wbuf.push(c);
            }
        }
        let nc = if fast { sc.cps.len() } else { sc.cpos.len() };
        if nc < NGRAM {
            return DocOut { exact, len, nwords: nc as u32, sig: None, cls };
        }
        sc.hs.clear();
        if fast {
            sc.hs.extend(sc.cps.windows(NGRAM).map(cp5_hash));
        } else {
            sc.cpos.push(sc.wbuf.len() as u32);
            let wb = sc.wbuf.as_bytes();
            sc.ranges.clear();
            sc.ranges.extend(sc.cpos.windows(NGRAM + 1).map(|w| (w[0] as usize, w[NGRAM] as usize)));
            crate::blake2b::windows::<4>(simd_level() == 2, wb, &sc.ranges, |h| {
                sc.hs.push(h as u32);
                true
            });
        }
        return DocOut {
            exact,
            len,
            nwords: nc as u32,
            sig: Some(timed_minima(&sc.hs, t0)),
            cls,
        };
    }
    // words
    if mode & MODE_FAST_WORD != 0 {
        // same words as below (digit runs -> "0" unless kept), each hashed on the fly (FNV-1a over codepoints)
        const FNV0: u64 = 0xCBF2_9CE4_8422_2325;
        const FNVP: u64 = 0x0000_0100_0000_01B3;
        sc.wh.clear();
        let (mut inw, mut pdig, mut h) = (false, false, FNV0);
        for c in sc.low.chars() {
            let k = t.cls(c);
            if k & C_WORD != 0 {
                if !inw {
                    h = FNV0;
                    inw = true;
                    pdig = false;
                }
                if k & C_DIGIT != 0 && !keep_dig {
                    if !pdig {
                        h = (h ^ '0' as u64).wrapping_mul(FNVP);
                        pdig = true;
                    }
                } else {
                    h = (h ^ c as u64).wrapping_mul(FNVP);
                    pdig = false;
                }
            } else if inw {
                sc.wh.push(fmix64(h));
                inw = false;
            }
        }
        if inw {
            sc.wh.push(fmix64(h));
        }
        let nw = sc.wh.len();
        if nw < NGRAM {
            return DocOut { exact, len, nwords: nw as u32, sig: None, cls };
        }
        sc.hs.clear();
        sc.hs.extend(sc.wh.windows(NGRAM).map(w5_hash));
        return DocOut {
            exact,
            len,
            nwords: nw as u32,
            sig: Some(timed_minima(&sc.hs, t0)),
            cls,
        };
    }
    sc.wbuf.clear();
    sc.wpos.clear();
    let (mut inw, mut pdig, mut ws) = (false, false, 0usize);
    for c in sc.low.chars() {
        let k = t.cls(c);
        if k & C_WORD != 0 {
            if !inw {
                if !sc.wbuf.is_empty() {
                    sc.wbuf.push(' ');
                }
                ws = sc.wbuf.len();
                inw = true;
                pdig = false;
            }
            if k & C_DIGIT != 0 && !keep_dig {
                if !pdig {
                    sc.wbuf.push('0');
                    pdig = true;
                }
            } else {
                sc.wbuf.push(c);
                pdig = false;
            }
        } else if inw {
            sc.wpos.push((ws as u32, sc.wbuf.len() as u32));
            inw = false;
        }
    }
    if inw {
        sc.wpos.push((ws as u32, sc.wbuf.len() as u32));
    }
    let nw = sc.wpos.len();
    if nw < NGRAM {
        return DocOut { exact, len, nwords: nw as u32, sig: None, cls };
    }
    sc.hs.clear();
    let wb = sc.wbuf.as_bytes();
    sc.ranges.clear();
    sc.ranges.extend(sc.wpos.windows(NGRAM).map(|w| (w[0].0 as usize, w[NGRAM - 1].1 as usize)));
    crate::blake2b::windows::<4>(simd_level() == 2, wb, &sc.ranges, |h| {
        sc.hs.push(h as u32);
        true
    });
    DocOut {
        exact,
        len,
        nwords: nw as u32,
        sig: Some(timed_minima(&sc.hs, t0)),
        cls,
    }
}

// ---------------------------------------------------------------- plan

#[derive(Clone, Debug)]
pub struct FileEnt {
    pub src: usize,
    pub idx: usize, // index within the source
    pub path: String,
    pub stem: String,
    pub rows_total: u64,
    pub rows: u64, // rows used (after the limit)
    pub doc0: u64,
    pub rg_rows: Vec<u64>, // rows used per row group (row groups that drop to 0 after the limit are left out)
    pub bytes: u64,
}

#[derive(Clone, Debug)]
pub struct SrcEnt {
    pub name: String,
    pub glob: String,
    pub doc0: u64,
    pub rows: u64,
    pub text_col: String,
    /// keep priority (index of the name in the source order; entries of later batches share the name's priority)
    pub prio: usize,
    /// batch that added these files (0 = first)
    pub batch: usize,
}

/// One map task: row groups [g0, g1) of file fi, documents [doc0, doc0 + rows); with --files-per-task > 1 it can
/// instead hold the whole files fi..fi_end of one source (g0 = 0, g1 = row groups of the last file)
#[derive(Clone, Copy, Debug)]
pub struct MapT {
    pub fi: usize,
    pub fi_end: usize,
    pub g0: usize,
    pub g1: usize,
    pub doc0: u64,
    pub rows: u64,
}

pub struct Plan {
    pub options: marin::Options,
    decontam: OnceLock<Result<crate::decontam::Index, String>>,
    drop_set: OnceLock<Result<std::collections::HashSet<String>, String>>,
    pub run: PathBuf,
    pub sources: Vec<SrcEnt>,
    pub files: Vec<FileEnt>,
    pub partitions: usize,
    pub rg_per_task: usize,
    pub files_per_task: usize,
    pub min_sim: f64,
    pub min_eq: usize,
    pub total: u64,
    /// Signature width (32, 16 or 8 for signature verification, 64 for Marin).
    pub sig_bits: u32,
    /// Stored signature width (Marin keeps only the header and separate band keys).
    pub map_sig_bits: u32,
    /// keep parquet directory: <out_dir>/<source>/<file stem>.parquet, <source>/_DONE when a source is complete, _DONE when everything is
    pub out_dir: PathBuf,
    pub maps: Vec<MapT>,
    /// shingle only the first max_chars characters of each text (0 = no cap)
    pub max_chars: usize,
    /// input column copied into the write output (e.g. a document id), None = none
    pub id_col: Option<String>,
    /// fuzzy-exempt docs: those whose input column exempt_col is one of exempt_values keep only the exact rule
    /// (map skips fuzzy hashing, write restores roots without a surviving copy)
    pub exempt_col: Option<String>,
    pub exempt_values: Vec<String>,
    /// incremental batch: previous (complete) run, first doc id of this batch, batch number, re-decide everything
    pub prev: Option<PathBuf>,
    pub new0: u64,
    pub batch: usize,
    pub redecide: bool,
    /// source names in priority order
    pub names: Vec<String>,
    /// SH_WORD / SH_CHAR / SH_AUTO
    pub shingle: u8,
    /// digit runs are not normalized to "0"
    pub keep_digits: bool,
    /// largest containment threshold over the classes (0 = containment off everywhere)
    pub min_cont: f64,
    /// per script class: similarity threshold, its min_eq, containment threshold (0 = off)
    pub min_sim_c: [f64; NCLS],
    pub min_eq_c: [usize; NCLS],
    pub min_cont_c: [f64; NCLS],
    /// classes are computed (auto shingles or per-class thresholds)
    pub per_class: bool,
    /// re-decide clusters against representatives in the sim stage
    pub rep_verify: bool,
    /// rep-verify decides by text containment (n-grams of the text itself, see `text_grams`) instead of signatures
    pub text_verify: bool,
    /// per script class: text containment threshold (member in representative)
    pub text_cont_c: [f64; NCLS],
    /// char shingles and text-verify n-grams use the fast hashes (cp5_hash / fast_hash) instead of b2b32
    pub fast_hash: bool,
    /// word shingles use w5_hash over per-word FNV-1a hashes instead of b2b32
    pub fast_word: bool,
    /// LSH layout (index into LSH_NAMES or MARIN_LSH)
    pub lsh: u8,
}

pub struct PlanArgs {
    pub options: marin::Options,
    /// (name, glob, text column)
    pub sources: Vec<(String, String, String)>,
    pub limit_rows: u64,
    pub partitions: usize,
    pub rg_per_task: usize,
    /// group up to this many consecutive whole files of a source into one map task (1 = one file or less per task)
    pub files_per_task: usize,
    pub min_sim: f64,
    pub out_dir: Option<String>,
    pub sig_bits: u32,
    /// reuse the map stage of this run (same sources, partitions and row-group split; stored signature bits >= sig_bits)
    pub map_from: Option<PathBuf>,
    pub max_chars: usize,
    pub id_col: Option<String>,
    /// fuzzy exemption: input column and a file with one exempt value per line
    pub exempt_col: Option<String>,
    pub exempt_values: Option<PathBuf>,
    /// incremental batch on top of this complete run (its files keep their doc ids; files of the globs not in it are new)
    pub append_to: Option<PathBuf>,
    /// with append_to: decide every cluster again with the keep rule and write every file (default: earlier decisions stay)
    pub redecide: bool,
    pub shingle: u8,
    pub keep_digits: bool,
    pub min_cont: f64,
    /// per-class overrides (class index, value)
    pub min_sim_by: Vec<(usize, f64)>,
    pub min_cont_by: Vec<(usize, f64)>,
    pub rep_verify: bool,
    /// text containment threshold (0 = off); turns rep_verify on
    pub text_cont: f64,
    pub text_cont_by: Vec<(usize, f64)>,
    /// fast char/text hashes (None = as the --map-from/--append-to run, else on)
    pub fast_hash: Option<bool>,
    /// fast word-shingle hash (None = as the --map-from/--append-to run, else off: the default reproduces dedup_ref.py)
    pub fast_word: Option<bool>,
    /// LSH layout (None = as the --map-from/--append-to run, else 14x8)
    pub lsh: Option<u8>,
}

fn io<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

fn write_atomic(path: &Path, data: &[u8]) -> Result<(), String> {
    let tmp = tmp_of(path);
    fs::write(&tmp, data).map_err(io)?;
    fs::rename(&tmp, path).map_err(io)
}

/// Temp file name: includes the thread id so that several tasks of one process writing the same file (_DONE etc.) at once do not collide
fn tmp_of(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(format!(".tmp-{}-{}-{:?}", queue::hostname(), std::process::id(), std::thread::current().id()).replace(['(', ')'], ""));
    PathBuf::from(s)
}

/// min_eq for --sig-bits b: ceil(112 × min_sim) for 32 bits; with b < 32 random collisions of the low b bits are corrected
/// for: E[matches / 112] = J + (1 - J) / 2^b, so min_eq = ceil(112 × (min_sim + (1 - min_sim) / 2^b))
pub fn min_eq_of(min_sim: f64, bits: u32) -> usize {
    if bits >= 32 {
        (min_sim * NPERM as f64).ceil() as usize
    } else {
        let r = 0.5f64.powi(bits as i32);
        (NPERM as f64 * (min_sim + (1.0 - min_sim) * r)).ceil() as usize
    }
}

/// Signature similarity as written to max_sim_to_kept: matching fraction for 32 bits, the corrected Jaccard estimate otherwise
pub fn sim_of(eq: usize, bits: u32) -> f32 {
    if bits >= 32 {
        eq as f32 / NPERM as f32
    } else {
        let r = 0.5f64.powi(bits as i32);
        ((eq as f64 / NPERM as f64 - r) / (1.0 - r)).clamp(0.0, 1.0) as f32
    }
}

/// rows of a grouped map task stay below 2^26 (the doc offset field of the smallest LSH layout), whatever the layout
const GROUP_ROWS_MAX: u64 = (1 << 26) - 1;

fn compute_maps(files: &[FileEnt], rg_per_task: usize, files_per_task: usize) -> Vec<MapT> {
    let mut out = Vec::new();
    let mut fi = 0;
    while fi < files.len() {
        let f = &files[fi];
        if f.rows == 0 {
            fi += 1;
            continue;
        }
        if files_per_task > 1 && f.rows <= GROUP_ROWS_MAX {
            // consecutive whole files of the same source (fewer, larger map outputs: every partition reads every map file)
            let (mut fe, mut rows, mut n) = (fi, 0u64, 0usize);
            while fe < files.len() && files[fe].src == f.src && n < files_per_task && rows + files[fe].rows <= GROUP_ROWS_MAX {
                rows += files[fe].rows;
                if files[fe].rows > 0 {
                    n += 1;
                }
                fe += 1;
            }
            out.push(MapT { fi, fi_end: fe, g0: 0, g1: files[fe - 1].rg_rows.len(), doc0: f.doc0, rows });
            fi = fe;
            continue;
        }
        let k = if rg_per_task == 0 { f.rg_rows.len() } else { rg_per_task };
        let mut g = 0;
        let mut doc = f.doc0;
        while g < f.rg_rows.len() {
            let g1 = (g + k).min(f.rg_rows.len());
            let rows: u64 = f.rg_rows[g..g1].iter().sum();
            out.push(MapT { fi, fi_end: fi + 1, g0: g, g1, doc0: doc, rows });
            doc += rows;
            g = g1;
        }
        fi += 1;
    }
    out
}

pub fn make_plan(run: &Path, a: &PlanArgs) -> Result<(), String> {
    fs::create_dir_all(run).map_err(io)?;
    let run = &fs::canonicalize(run).map_err(io)?;
    let p = run.join("plan.json");
    if p.exists() {
        return Err(format!("{} already exists (delete it and rerun, or run the next stage without plan)", p.display()));
    }
    if ![8, 16, 32].contains(&a.sig_bits) {
        return Err(format!("--sig-bits must be 32, 16 or 8 (got {})", a.sig_bits));
    }
    if a.partitions == 0 || a.partitions > 1 << 20 {
        return Err("--partitions must be in 1..=1048576".into());
    }
    if a.options.solver() && a.text_cont <= 0.0 {
        return Err("the text solver requires --text-cont > 0".into());
    }
    let exempt = exempt_json(&a.exempt_col, &a.exempt_values)?;
    let mut sim_c = [a.min_sim; NCLS];
    let mut cont_c = [a.min_cont; NCLS];
    for &(c, v) in &a.min_sim_by {
        sim_c[c] = v;
    }
    for &(c, v) in &a.min_cont_by {
        cont_c[c] = v;
    }
    let mut tcont_c = [a.text_cont; NCLS];
    for &(c, v) in &a.text_cont_by {
        tcont_c[c] = v;
    }
    let text_verify = tcont_c.iter().any(|&v| v > 0.0);
    if text_verify && tcont_c.iter().any(|&v| v <= 0.0) {
        return Err("--text-cont needs a value > 0 for every class".into());
    }
    if cont_c.iter().chain(sim_c.iter()).chain(tcont_c.iter()).any(|v| !(0.0..=1.0).contains(v)) {
        return Err("--min-sim / --min-cont values must be in [0, 1]".into());
    }
    let per_class = a.shingle == SH_AUTO || !a.text_cont_by.is_empty() || !a.min_sim_by.is_empty() || !a.min_cont_by.is_empty();
    if (a.rep_verify || text_verify) && a.append_to.is_some() {
        return Err("--rep-verify cannot be combined with --append-to yet".into());
    }
    if a.options.marin && (a.fast_hash.is_some() || a.fast_word.is_some()) {
        return Err("Marin uses XXH3 for both character and word hashes".into());
    }
    let mut fast_hash = a.fast_hash.unwrap_or(true);
    let mut fast_word = a.fast_word.unwrap_or(false);
    let mut lsh = if a.options.marin { MARIN_LSH } else { a.lsh.unwrap_or(0) };
    if a.options.decontam_index.is_some() && (a.append_to.is_some() || a.map_from.is_some()) {
        return Err("--decontam-index requires a fresh map".into());
    }
    for other in a.append_to.iter().chain(a.map_from.iter()) {
        let o = load_plan(other)?;
        let opts = &a.options;
        if o.options.marin != opts.marin
            || o.options.minhash != opts.minhash
            || o.options.minhash_seed.unwrap_or(42) != opts.minhash_seed.unwrap_or(42)
            || o.options.seq_guard != opts.seq_guard
            || o.options.bucket_sources != opts.bucket_sources
            || o.options.word_bands != opts.word_bands
            || o.options.clean != opts.clean
            || o.options.exact_key != opts.exact_key
            || o.options.max_ws_run != opts.max_ws_run
            || (opts.exact_key == ExactKey::Id && o.id_col != a.id_col)
            || o.exempt_col != a.exempt_col
            || (!exempt.is_null() && exempt["values"] != json!(o.exempt_values))
            || (a.max_chars != 0 && a.max_chars != o.max_chars)
        {
            return Err(format!("map options or exemptions differ from {}", other.display()));
        }
        if a.fast_hash.is_none() {
            fast_hash = o.fast_hash;
        }
        if a.fast_word.is_none() {
            fast_word = o.fast_word;
        }
        if a.lsh.is_none() {
            lsh = o.lsh;
        }
        if o.shingle != a.shingle || o.keep_digits != a.keep_digits || per_class && !o.per_class || o.fast_hash != fast_hash || o.fast_word != fast_word || o.lsh != lsh {
            return Err(format!("--shingle/--digits/--char-hash/--word-hash/--lsh/per-class thresholds differ from those of {} (its map outputs would not match)", other.display()));
        }
    }
    set_mode(a.shingle, a.keep_digits, per_class);
    set_fast_hash(fast_hash);
    set_fast_word(fast_word);
    set_lsh(lsh);
    let t0 = Instant::now();
    let mut max_chars = a.max_chars;
    let mut prev_info: Option<(PathBuf, u64, usize)> = None;
    let (srcs, files, partitions, rg_per_task, files_per_task, limit_rows, map_sig_bits) = if let Some(prev) = &a.append_to {
        if a.map_from.is_some() {
            return Err("--append-to and --map-from cannot be combined".into());
        }
        let prev = fs::canonicalize(prev).map_err(|e| format!("{}: {e}", prev.display()))?;
        let o = load_plan(&prev)?;
        if !prev.join("summary.json").exists() {
            return Err(format!("{}: not complete (no summary.json)", prev.display()));
        }
        if a.max_chars != 0 && a.max_chars != o.max_chars {
            return Err(format!("--max-chars {} differs from {} of {}", a.max_chars, o.max_chars, prev.display()));
        }
        if (a.min_sim - o.min_sim).abs() > 1e-12 {
            return Err(format!("--min-sim {} differs from {} of {}", a.min_sim, o.min_sim, prev.display()));
        }
        if a.sig_bits != o.sig_bits {
            return Err(format!("--sig-bits {} differs from {} of {}", a.sig_bits, o.sig_bits, prev.display()));
        }
        max_chars = o.max_chars;
        let batch = o.batch + 1;
        let new0 = o.total;
        let mut srcs = o.sources.clone();
        let mut files = o.files.clone();
        let mut names = o.names.clone();
        let known: std::collections::HashSet<String> = files.iter().map(|f| f.path.clone()).collect();
        let mut doc = new0;
        for (name, g, col) in &a.sources {
            let prio = match names.iter().position(|x| x == name) {
                Some(i) => i,
                None => {
                    names.push(name.clone());
                    names.len() - 1
                }
            };
            // root for output names: the same as the source's in earlier batches when it had files (stable names)
            let first = srcs.iter().position(|x| x.prio == prio).and_then(|si0| files.iter().find(|f| f.src == si0)).cloned();
            let paths: Vec<String> = dedup_inputs(g)?.into_iter().filter(|f| !known.contains(f)).collect();
            let mut idx = files.iter().filter(|f| srcs[f.src].prio == prio).map(|f| f.idx + 1).max().unwrap_or(0);
            let si = srcs.len();
            let doc0 = doc;
            let root = match first {
                Some(f) => {
                    let st = Path::new(&f.stem);
                    let mut r = Path::new(&f.path).to_path_buf();
                    for _ in st.components() {
                        r = r.parent().unwrap().to_path_buf();
                    }
                    Some(r)
                }
                None => None,
            };
            let ents = scan_files(&paths, col, root, a.limit_rows)?;
            for (path, stem, tot, used, bytes) in ents {
                let rows: u64 = used.iter().sum();
                files.push(FileEnt { src: si, idx, path, stem, rows_total: tot, rows, doc0: doc, rg_rows: used, bytes });
                idx += 1;
                doc += rows;
            }
            srcs.push(SrcEnt { name: name.clone(), glob: g.clone(), doc0, rows: doc - doc0, text_col: col.clone(), prio, batch });
        }
        if doc == new0 {
            return Err("no new files".into());
        }
        prev_info = Some((prev.clone(), new0, batch));
        (srcs, files, o.partitions, o.rg_per_task, o.files_per_task, a.limit_rows, o.map_sig_bits)
    } else if let Some(other) = &a.map_from {
        // reuse the map stage of another run: copy its inputs and split, link its map/ directory
        let o = load_plan(other)?;
        if a.sig_bits > o.map_sig_bits {
            return Err(format!("--sig-bits {} > stored signature bits {} of {}", a.sig_bits, o.map_sig_bits, other.display()));
        }
        let oj: Value = serde_json::from_str(&fs::read_to_string(other.join("plan.json")).map_err(io)?).map_err(io)?;
        let lim = oj["limit_rows_per_source"].as_u64().unwrap_or(0);
        if a.max_chars != 0 && a.max_chars != o.max_chars {
            return Err(format!("--max-chars {} differs from {} used by the map stage of {}", a.max_chars, o.max_chars, other.display()));
        }
        max_chars = o.max_chars; // the signatures were computed with it
        let om = fs::canonicalize(other.join("map")).map_err(|e| format!("{}/map: {e}", other.display()))?;
        let link = run.join("map");
        if !link.exists() {
            std::os::unix::fs::symlink(&om, &link).map_err(io)?;
        }
        (o.sources, o.files, o.partitions, o.rg_per_task, o.files_per_task, lim, o.map_sig_bits)
    } else {
        let mut srcs = Vec::new();
        let mut files = Vec::new();
        let mut doc = 0u64;
        let mut names: Vec<String> = Vec::new();
        for (si, (name, g, col)) in a.sources.iter().enumerate() {
            if names.contains(name) {
                return Err(format!("source {name} given twice"));
            }
            names.push(name.clone());
            let paths = dedup_inputs(g)?;
            let doc0 = doc;
            for (fi, (path, stem, tot, used, bytes)) in scan_files(&paths, col, None, a.limit_rows)?.into_iter().enumerate() {
                let rows: u64 = used.iter().sum();
                files.push(FileEnt { src: si, idx: fi, path, stem, rows_total: tot, rows, doc0: doc, rg_rows: used, bytes });
                doc += rows;
            }
            srcs.push(SrcEnt { name: name.clone(), glob: g.clone(), doc0, rows: doc - doc0, text_col: col.clone(), prio: si, batch: 0 });
        }
        (srcs, files, a.partitions, a.rg_per_task, a.files_per_task.max(1), a.limit_rows, a.sig_bits)
    };
    let nnames = srcs.iter().map(|s| s.prio).max().map(|x| x + 1).unwrap_or(0);
    if nnames > 64 {
        return Err(format!("{nnames} sources: at most 64 are supported"));
    }
    let total: u64 = srcs.iter().map(|s| s.rows).sum();
    if total >= DOC_MASK {
        return Err("more than 2^56 documents".into());
    }
    let maps = compute_maps(&files, rg_per_task, files_per_task);
    if let Some(m) = maps.iter().find(|m| m.rows >= 1 << local_bits()) {
        return Err(format!("map task of {} rows (file {}): at most 2^{} rows per task, use --rg-per-task", m.rows, files[m.fi].path, local_bits()));
    }
    let mut stems = std::collections::HashSet::new();
    for f in &files {
        if !stems.insert((srcs[f.src].prio, f.stem.clone())) {
            return Err(format!("file stem {} appears twice in source {} (stems name the output files)", f.stem, srcs[f.src].name));
        }
    }
    let total_bytes: u64 = files.iter().map(|f| f.bytes).sum();
    let mut j = json!({
        "version": 4,
        "created": queue::now_str(),
        "params": {"ngram": NGRAM, "bands": BANDS, "rows": ROWS, "num_perm": NPERM,
                   "minhash": "datasketch affine32 seed=1 (fmix32 + a*h+b mod 2^32)",
                   "shingle": SH_NAMES[a.shingle as usize],
                   "digits": if a.keep_digits { "keep" } else { "zero" },
                   "shingle_hash": if a.shingle != SH_WORD { "blake2b digest_size=4 little-endian of 5 consecutive characters of the normalized text" } else { "blake2b digest_size=4 little-endian of ' '.join(5 words)" },
                   "words": if a.shingle == SH_AUTO {
                       "per document: char5 for ko/cjk/sea script classes, word5 for other (see the char5 and word5 rules)"
                   } else if a.shingle == SH_CHAR {
                       if a.keep_digits { "characters of re.sub(r'\\s+',' ',text.lower()).strip()" } else { "characters of re.sub(r'\\d+','0', re.sub(r'\\s+',' ',text.lower()).strip())" }
                   } else if a.keep_digits { "re.findall(r'[^\\W_]+', text.lower())" } else { "re.findall(r'[^\\W_]+', re.sub(r'\\d+', '0', text.lower()))" },
                   "containment": if a.min_cont > 0.0 { "edge also if J >= 0.25 and J(n_a+n_b)/((1+J) min(n_a,n_b)) >= min_cont (n = shingle count)" } else { "off" },
                   "rep_verify": if a.rep_verify { "sim stage: members in keep order vs representatives; similar (J >= min_sim, containment in rep >= min_cont, or exact) -> removed, else kept as a new representative" } else { "off (one kept doc per union-find component)" },
                   "exact": "blake2b-64 of re.sub(r'\\s+',' ',text.lower()).strip() (tierdata l1._norm_hash)",
                   "short_docs": "words < ngram: no MinHash, exact only",
                   "edge": "LSH bucket: rep = smallest doc; union if equal signature values >= min_eq; repeat on the rest. exact bucket: union all",
                   "sig_bits": "b-bit MinHash: low b bits of each value; min_eq = ceil(112*(min_sim + (1-min_sim)/2^b)) for b < 32",
                   "max_chars": "0 = shingle the whole text; N = only the first N characters (exact hash and length still use all of it)",
                   "keep": "per cluster: min (source priority, -len(text) in chars, doc id)"},
        "partitions": partitions, "rg_per_task": rg_per_task, "files_per_task": files_per_task, "text_col": srcs.first().map(|s| s.text_col.clone()).unwrap_or_default(),
        "min_sim": a.min_sim, "min_eq": min_eq_of(a.min_sim, a.sig_bits), "sig_bits": a.sig_bits, "map_sig_bits": map_sig_bits,
        "max_chars": max_chars, "id_col": a.id_col, "exempt": exempt,
        "map_from": a.map_from.as_ref().map(|p| p.display().to_string()),
        "out_dir": a.out_dir.clone().unwrap_or_else(|| run.join("out").display().to_string()),
        "limit_rows_per_source": limit_rows, "total_docs": total, "total_bytes": total_bytes,
        "map_tasks": maps.len(), "plan_seconds": t0.elapsed().as_secs_f64(),
        "append_to": prev_info.as_ref().map(|p| p.0.display().to_string()), "new_doc0": prev_info.as_ref().map(|p| p.1).unwrap_or(0),
        "batch": prev_info.as_ref().map(|p| p.2).unwrap_or(0), "redecide": a.redecide && prev_info.is_some(),
        "sources": srcs.iter().enumerate().map(|(si, s)| json!({"name": s.name, "glob": s.glob, "doc0": s.doc0, "rows": s.rows, "text_col": s.text_col,
            "prio": s.prio, "batch": s.batch,
            "files": files.iter().filter(|f| f.src == si).count(),
            "bytes": files.iter().filter(|f| f.src == si).map(|f| f.bytes).sum::<u64>()})).collect::<Vec<_>>(),
        "files": files.iter().map(|f| json!({"src": f.src, "idx": f.idx, "path": f.path, "stem": f.stem,
            "rows_total": f.rows_total, "rows": f.rows, "doc0": f.doc0, "rg_rows": f.rg_rows, "bytes": f.bytes})).collect::<Vec<_>>(),
    });
    // v4 options (outside the json! above: the macro hits its recursion limit)
    j["shingle"] = json!(SH_NAMES[a.shingle as usize]);
    j["digits"] = json!(if a.keep_digits { "keep" } else { "zero" });
    j["min_cont"] = json!(a.min_cont);
    j["rep_verify"] = json!(a.rep_verify || text_verify);
    j["text_verify"] = json!(text_verify);
    j["char_hash"] = json!(if fast_hash { "cp5-fmix" } else { "b2b32" });
    j["word_hash"] = json!(if fast_word { "fnv-w5" } else { "b2b32" });
    j["lsh"] = json!(layout_name(lsh));
    j["params"]["bands"] = json!(nbands());
    j["params"]["rows"] = json!(if lsh == 0 { 8 } else { 7 });
    j["text_cont_by"] = CLS_NAMES.iter().zip(tcont_c).map(|(n, v)| (n.to_string(), json!(v))).collect::<serde_json::Map<_, _>>().into();
    if text_verify {
        j["params"]["text_verify"] = json!("sim stage: members in keep order (source priority, longer first) vs representatives; removed if exact or \
            containment of the member's n-grams in the representative's >= text_cont_by[class] (pair: stricter class); n-grams: \
            other/ko = whitespace-split 3-grams of the lowercased text (as Marin cluster_dedup), cjk/sea = 5-character windows of the \
            whitespace-collapsed lowercased text; hashes b2b32, sorted unique, capped at 8192 by keeping hashes divisible by 2^s");
    }
    let opt = &a.options;
    j["options"] = serde_json::to_value(opt).map_err(io)?;
    j["profile"] = json!(if opt.v6 { "v6" } else if opt.marin { "marin" } else { "default" });
    j["params"]["options"] = j["options"].clone();
    j["params"]["blank"] = json!("no keys, independent rows, drop at write when drop_blank is true");
    if opt.wide() {
        j["params"]["exact"] = json!(if opt.exact_key == ExactKey::Id { "XXH3-128 of input id" } else { "XXH3-128 of raw text" });
    }
    if opt.lsh_only {
        j["params"]["edge"] = json!("any LSH bucket collision, no signature check");
    }
    if opt.marin {
        j["sig_bits"] = json!(64);
        j["map_sig_bits"] = json!(64);
        j["params"]["bands"] = json!(26);
        j["params"]["rows"] = json!(11);
        j["params"]["num_perm"] = json!(286);
        j["params"]["minhash"] = json!(format!("dupekit Pcg64 seed {}, high 64 bits of wrapping u128 product", opt.minhash_seed.unwrap_or(42)));
        if opt.minhash != sketch::MinHash::Perm { j["params"]["minhash"] = json!(opt.minhash); }
        j["params"]["shingle_hash"] = json!("XXH3-64");
        j["params"]["words"] = json!("Unicode character 5-grams after optional CleanText");
        j["params"]["short_docs"] = json!("one shingle for fewer than five characters");
        if a.shingle != SH_CHAR {
            j["params"]["words"] = json!(if a.shingle == SH_AUTO { "word5 for other, char5 for ko/cjk/sea" } else { "word5" });
            j["params"]["short_docs"] = json!("one shingle below five units");
            j["params"]["word_bands"] = json!(opt.word_bands.unwrap_or((26,11)));
        }
        j["params"]["keep"] = json!("first exact occurrence, then descending verified length and ascending raw XXH3-128");
        j["params"]["sig_bits"] = json!("64-bit values, only band hashes persisted");
        j["params"]["rep_verify"] = json!("text containment");
        j["char_hash"] = json!("xxh3-64");
        j["word_hash"] = json!("xxh3-64");
        j["params"]["index"] = json!({"exact_scan_maximum":256,"probe_ngrams":32,"maximum_posting_length":512,"maximum_candidates":32});
    }
    if opt.word3 {
        j["params"]["text_verify"] = json!("containment_ngram3_v2, casefolded word triples, XXH3-64");
    }
    j["per_class"] = json!(per_class);
    j["min_sim_by"] = CLS_NAMES.iter().zip(sim_c).map(|(n, v)| (n.to_string(), json!(v))).collect::<serde_json::Map<_, _>>().into();
    j["min_cont_by"] = CLS_NAMES.iter().zip(cont_c).map(|(n, v)| (n.to_string(), json!(v))).collect::<serde_json::Map<_, _>>().into();
    if let Some((prev, _, _)) = &prev_info {
        // the map outputs of earlier batches: links to the previous run's files (which may be links themselves)
        let md = run.join("map");
        fs::create_dir_all(&md).map_err(io)?;
        let pm = fs::canonicalize(prev.join("map")).map_err(io)?;
        for e in fs::read_dir(&pm).map_err(io)? {
            let e = e.map_err(io)?;
            let name = e.file_name();
            let dst = md.join(&name);
            if !dst.exists() && !name.to_string_lossy().contains(".tmp-") {
                std::os::unix::fs::symlink(pm.join(&name), &dst).map_err(io)?;
            }
        }
    }
    write_atomic(&p, serde_json::to_string(&j).unwrap().as_bytes())
}

/// Row groups, rows and bytes of input files, and their output names: the path relative to `root` (default: the deepest
/// directory that contains every file) without ".parquet" (the file stem for a flat glob; nested names for a directory
/// tree with repeated file names). limit_rows > 0: only the first limit_rows rows of all files together.
#[allow(clippy::type_complexity)]
fn scan_files(paths: &[String], col: &str, root: Option<PathBuf>, limit_rows: u64) -> Result<Vec<(String, String, u64, Vec<u64>, u64)>, String> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let metas: Vec<Result<(u64, Vec<u64>, u64), String>> = paths
        .par_iter()
        .map(|f| {
            let file = File::open(f).map_err(|e| format!("{f}: {e}"))?;
            let bytes = file.metadata().map_err(io)?.len();
            if is_jsonl(f) {
                // one map task per file; the plan counts its documents (non-empty lines) by reading it once
                let n = jsonl_rows(f, col)?;
                return Ok((n, if n > 0 { vec![n] } else { Vec::new() }, bytes));
            }
            let m = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new()).map_err(|e| format!("{f}: {e}"))?;
            m.schema().index_of(col).map_err(|e| format!("{f}: {e}"))?;
            let rgs: Vec<u64> = m.metadata().row_groups().iter().map(|r| r.num_rows() as u64).collect();
            Ok((rgs.iter().sum(), rgs, bytes))
        })
        .collect();
    let root = match root {
        Some(r) => r,
        None => {
            let mut root: PathBuf = Path::new(&paths[0]).parent().unwrap().to_path_buf();
            for f in paths {
                while !Path::new(f).starts_with(&root) {
                    root = root.parent().unwrap_or(Path::new("/")).to_path_buf();
                }
            }
            root
        }
    };
    let mut left = if limit_rows > 0 { limit_rows } else { u64::MAX };
    let mut out = Vec::new();
    for (f, m) in paths.iter().zip(metas) {
        let (tot, rgs, bytes) = m?;
        let mut used = Vec::new();
        for r in rgs {
            if left == 0 {
                break;
            }
            let u = r.min(left);
            used.push(u);
            left -= u;
        }
        let rel = Path::new(f).strip_prefix(&root).map_err(|_| format!("{f} is not under {}", root.display()))?.to_string_lossy().to_string();
        let stem = strip_input_ext(&rel).to_string();
        out.push((f.clone(), stem, tot, used, bytes));
    }
    Ok(out)
}

pub fn load_plan(run: &Path) -> Result<Plan, String> {
    let s = fs::read_to_string(run.join("plan.json")).map_err(|e| format!("plan.json: {e}"))?;
    let j: Value = serde_json::from_str(&s).map_err(io)?;
    drop(s);
    let u = |v: &Value| v.as_u64().unwrap();
    let col0 = j["text_col"].as_str().unwrap_or("text").to_string();
    let sources: Vec<SrcEnt> = j["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| SrcEnt {
            name: s["name"].as_str().unwrap().into(),
            glob: s["glob"].as_str().unwrap().into(),
            doc0: u(&s["doc0"]),
            rows: u(&s["rows"]),
            text_col: s["text_col"].as_str().unwrap_or(&col0).into(),
            prio: 0,
            batch: s["batch"].as_u64().unwrap_or(0) as usize,
        })
        .collect();
    let mut sources = sources;
    for (i, s) in sources.iter_mut().enumerate() {
        s.prio = j["sources"][i]["prio"].as_u64().map(|x| x as usize).unwrap_or(i);
    }
    let mut names: Vec<String> = Vec::new();
    for s in &sources {
        if s.prio == names.len() {
            names.push(s.name.clone());
        }
    }
    let files: Vec<FileEnt> = j["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| FileEnt {
            src: u(&f["src"]) as usize,
            idx: u(&f["idx"]) as usize,
            path: f["path"].as_str().unwrap().into(),
            stem: f["stem"].as_str().unwrap().into(),
            rows_total: u(&f["rows_total"]),
            rows: u(&f["rows"]),
            doc0: u(&f["doc0"]),
            rg_rows: f["rg_rows"].as_array().unwrap().iter().map(u).collect(),
            bytes: f["bytes"].as_u64().unwrap_or(0),
        })
        .collect();
    let rg_per_task = u(&j["rg_per_task"]) as usize;
    let files_per_task = j["files_per_task"].as_u64().unwrap_or(1) as usize;
    let maps = compute_maps(&files, rg_per_task, files_per_task);
    let sig_bits = j["sig_bits"].as_u64().unwrap_or(32) as u32;
    let shingle = SH_NAMES.iter().position(|n| j["shingle"].as_str() == Some(n)).unwrap_or(0) as u8;
    let keep_digits = j["digits"].as_str() == Some("keep");
    let per_class = j["per_class"].as_bool().unwrap_or(false);
    set_mode(shingle, keep_digits, per_class);
    let fast_hash = j["char_hash"].as_str() == Some("cp5-fmix");
    set_fast_hash(fast_hash);
    let fast_word = j["word_hash"].as_str() == Some("fnv-w5");
    set_fast_word(fast_word);
    let lsh = if j["options"]["marin"] == true { MARIN_LSH } else { LSH_NAMES.iter().position(|n| j["lsh"].as_str() == Some(n)).unwrap_or(0) as u8 };
    set_lsh(lsh);
    let min_sim = j["min_sim"].as_f64().unwrap();
    let min_cont = j["min_cont"].as_f64().unwrap_or(0.0);
    let by = |k: &str, d: f64| -> [f64; NCLS] { std::array::from_fn(|c| j[k][CLS_NAMES[c]].as_f64().unwrap_or(d)) };
    let (min_sim_c, min_cont_c) = (by("min_sim_by", min_sim), by("min_cont_by", min_cont));
    Ok(Plan {
        options: if j["options"].is_null() { Default::default() } else { serde_json::from_value(j["options"].clone()).map_err(io)? },
        decontam: OnceLock::new(),
        drop_set: OnceLock::new(),
        run: run.to_path_buf(),
        sources,
        files,
        partitions: u(&j["partitions"]) as usize,
        rg_per_task,
        files_per_task,
        min_sim: j["min_sim"].as_f64().unwrap(),
        min_eq: u(&j["min_eq"]) as usize,
        total: u(&j["total_docs"]),
        sig_bits,
        map_sig_bits: j["map_sig_bits"].as_u64().unwrap_or(sig_bits as u64) as u32,
        out_dir: PathBuf::from(j["out_dir"].as_str().unwrap()),
        maps,
        max_chars: j["max_chars"].as_u64().unwrap_or(0) as usize,
        id_col: j["id_col"].as_str().map(|x| x.to_string()),
        exempt_col: j["exempt"]["col"].as_str().map(|x| x.to_string()),
        exempt_values: j["exempt"]["values"].as_array().map(|v| v.iter().filter_map(|x| x.as_str().map(|x| x.to_string())).collect()).unwrap_or_default(),
        prev: j["append_to"].as_str().map(PathBuf::from),
        new0: j["new_doc0"].as_u64().unwrap_or(0),
        batch: j["batch"].as_u64().unwrap_or(0) as usize,
        redecide: j["redecide"].as_bool().unwrap_or(false),
        names,
        shingle,
        keep_digits,
        min_cont: min_cont_c.iter().copied().fold(0.0, f64::max),
        min_sim_c,
        min_eq_c: std::array::from_fn(|c| min_eq_of(min_sim_c[c], sig_bits)),
        min_cont_c,
        per_class,
        rep_verify: j["rep_verify"].as_bool().unwrap_or(false),
        text_verify: j["text_verify"].as_bool().unwrap_or(false),
        text_cont_c: by("text_cont_by", 0.0),
        fast_hash,
        fast_word,
        lsh,
    })
}

impl Plan {
    fn scanner(&self) -> Result<Option<&crate::decontam::Index>, String> {
        let Some(p) = &self.options.decontam_index else { return Ok(None) };
        self.decontam
            .get_or_init(|| {
                if Some(b2b64(&fs::read(p.join("index.json")).map_err(io)?)) != self.options.decontam_digest {
                    return Err("decontam index changed since planning".into());
                }
                crate::decontam::Index::load(p).map_err(io)
            })
            .as_ref()
            .map(Some)
            .map_err(Clone::clone)
    }
    fn map_exempt_col(&self) -> Option<&str> {
        if self.options.bucket_sources.is_empty() { self.exempt_col.as_deref() } else { Some("bucket") }
    }
    fn map_exempt(&self, v: &str) -> bool {
        if self.options.bucket_sources.is_empty() {
            self.exempt_values.binary_search_by(|x| x.as_str().cmp(v)).is_ok()
        } else {
            self.options.bucket_exempt(v)
        }
    }
    fn isolate_exact(&self) -> bool {
        self.rep_verify && (self.options.solver() || self.options.wide() || self.options.seq_guard || self.exempt_col.is_some())
    }
    pub fn src_of(&self, doc: u64) -> usize {
        self.sources.partition_point(|s| s.doc0 <= doc) - 1
    }
    /// keep priority (= index into names) of a doc
    pub fn prio_of(&self, doc: u64) -> usize {
        self.sources[self.src_of(doc)].prio
    }
    /// incremental batch that keeps the earlier decisions: docs < new0 keep their labels
    pub fn frozen(&self) -> bool {
        self.prev.is_some() && !self.redecide
    }
    fn fname(&self, f: &FileEnt) -> String {
        format!("{}-{:05}", self.sources[f.src].name, f.idx)
    }
    /// input pieces of map task t: (file, first row group, end row group, first doc), in doc order
    pub fn segs(&self, t: usize) -> Vec<(usize, usize, usize, u64)> {
        let m = self.maps[t];
        if m.fi_end == m.fi + 1 {
            return vec![(m.fi, m.g0, m.g1, m.doc0)];
        }
        (m.fi..m.fi_end).filter(|&i| self.files[i].rows > 0).map(|i| (i, 0, self.files[i].rg_rows.len(), self.files[i].doc0)).collect()
    }
    fn map_base(&self, t: usize) -> PathBuf {
        let m = &self.maps[t];
        self.run.join("map").join(format!("{}-{:05}", self.fname(&self.files[m.fi]), m.g0))
    }
    pub fn map_p(&self, t: usize, ext: &str) -> PathBuf {
        let mut s = self.map_base(t).into_os_string();
        s.push(ext);
        PathBuf::from(s)
    }
    fn map_id(&self, t: usize) -> String {
        self.map_base(t).file_name().unwrap().to_string_lossy().to_string()
    }
    fn stage_p(&self, dir: &str, k: usize, ext: &str) -> PathBuf {
        self.run.join(dir).join(format!("p{k:05}{ext}"))
    }
    fn task_p(&self, dir: &str, t: usize, ext: &str) -> PathBuf {
        self.run.join(dir).join(format!("{}{ext}", self.map_id(t)))
    }
    /// bytes per record of map/*.sig: exact u64, word count u32, 112 values of map_sig_bits
    fn sig_rec(&self) -> usize {
        if self.options.marin {
            12
        } else {
            12 + NPERM * self.map_sig_bits as usize / 8
        }
    }
    /// bytes of one signature at sig_bits
    fn sigb(&self) -> usize {
        NPERM * self.sig_bits as usize / 8
    }
    /// gathered records carry the word count field (containment test or per-class thresholds)
    fn need_nw(&self) -> bool {
        self.min_cont > 0.0 || self.per_class
    }
    /// bytes per gathered record: [word count field u32 when need_nw] + signature
    fn gatb(&self) -> usize {
        self.sigb() + if self.need_nw() { 4 } else { 0 }
    }
    /// thresholds of a pair from their word count fields: (min_eq, containment threshold or 0 = off)
    #[inline]
    fn pair_thr(&self, a: u32, b: u32) -> (usize, f64) {
        if !self.per_class {
            return (self.min_eq, self.min_cont);
        }
        let (ca, cb) = (nw_cls(a), nw_cls(b));
        let (xa, xb) = (self.min_cont_c[ca], self.min_cont_c[cb]);
        (self.min_eq_c[ca].max(self.min_eq_c[cb]), if xa > 0.0 && xb > 0.0 { xa.max(xb) } else { 0.0 })
    }
    /// partition of a doc (verify partition of a bucket by its smallest doc; sim partition by the kept doc)
    fn part_of_doc(&self, d: u64) -> usize {
        ((fmix64(d ^ 0x5bd1_e995_9e37_79b9) as u128 * self.partitions as u128) >> 64) as usize
    }
}

// ---------------------------------------------------------------- common: text column, partitioned files, readers

pub(crate) enum Texts<'a> {
    S(&'a arrow::array::StringArray),
    L(&'a arrow::array::LargeStringArray),
    V(&'a arrow::array::StringViewArray),
}

impl<'a> Texts<'a> {
    pub(crate) fn get(&self, i: usize) -> Option<&'a str> {
        match self {
            Texts::S(a) => (!a.is_null(i)).then(|| a.value(i)),
            Texts::L(a) => (!a.is_null(i)).then(|| a.value(i)),
            Texts::V(a) => (!a.is_null(i)).then(|| a.value(i)),
        }
    }
}

pub(crate) fn text_array(col: &ArrayRef) -> Result<ArrayRef, String> {
    match col.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Ok(col.clone()),
        DataType::Dictionary(..) => arrow::compute::cast(col, &DataType::Utf8).map_err(io),
        t => Err(format!("text column is not a string: {t}")),
    }
}

pub(crate) fn texts(a: &ArrayRef) -> Texts<'_> {
    match a.data_type() {
        DataType::Utf8 => Texts::S(a.as_string::<i32>()),
        DataType::LargeUtf8 => Texts::L(a.as_string::<i64>()),
        _ => Texts::V(a.as_string_view()),
    }
}

fn rd_u64s(b: &[u8]) -> Vec<u64> {
    b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn u64s_bytes(v: &[u64]) -> &[u8] {
    assert!(cfg!(target_endian = "little"));
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) }
}

/// Partitioned file: magic (8 bytes), number of parts np (u64), np + 1 byte offsets (u64, relative to the end of the
/// header), then the parts back to back. A reader of one part needs two small reads (its two offsets and the part).
fn pf_hdr_len(np: usize) -> u64 {
    16 + 8 * (np as u64 + 1)
}

fn pf_write_flat(tmp: &Path, magic: &[u8; 8], offs: &[u64], data: &[u8]) -> Result<u64, String> {
    let mut w = BufWriter::with_capacity(8 << 20, File::create(tmp).map_err(|e| format!("{}: {e}", tmp.display()))?);
    w.write_all(magic).map_err(io)?;
    w.write_all(&((offs.len() - 1) as u64).to_le_bytes()).map_err(io)?;
    w.write_all(u64s_bytes(offs)).map_err(io)?;
    w.write_all(data).map_err(io)?;
    w.flush().map_err(io)?;
    Ok(pf_hdr_len(offs.len() - 1) + data.len() as u64)
}

fn pf_write_parts(tmp: &Path, magic: &[u8; 8], parts: &[Vec<u8>]) -> Result<u64, String> {
    let mut offs = Vec::with_capacity(parts.len() + 1);
    let mut o = 0u64;
    offs.push(0);
    for p in parts {
        o += p.len() as u64;
        offs.push(o);
    }
    let mut w = BufWriter::with_capacity(8 << 20, File::create(tmp).map_err(|e| format!("{}: {e}", tmp.display()))?);
    w.write_all(magic).map_err(io)?;
    w.write_all(&(parts.len() as u64).to_le_bytes()).map_err(io)?;
    w.write_all(u64s_bytes(&offs)).map_err(io)?;
    for p in parts {
        w.write_all(p).map_err(io)?;
    }
    w.flush().map_err(io)?;
    Ok(pf_hdr_len(parts.len()) + o)
}

/// Open files kept per process (many tasks read one part of the same files). Bounded; cleared when full.
pub static FD_CACHE_MAX: AtomicUsize = AtomicUsize::new(4000);

fn fd_cache() -> &'static Mutex<HashMap<PathBuf, Arc<File>>> {
    static C: OnceLock<Mutex<HashMap<PathBuf, Arc<File>>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

fn open_pf(path: &Path, magic: &[u8; 8], np: usize) -> Result<Arc<File>, String> {
    if let Some(f) = fd_cache().lock().unwrap().get(path) {
        return Ok(f.clone());
    }
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut h = [0u8; 16];
    f.read_exact_at(&mut h, 0).map_err(|e| format!("{}: {e}", path.display()))?;
    if &h[..8] != magic || u64::from_le_bytes(h[8..].try_into().unwrap()) != np as u64 {
        return Err(format!("{}: different format or part count (expected {} parts)", path.display(), np));
    }
    let f = Arc::new(f);
    let mut c = fd_cache().lock().unwrap();
    if c.len() >= FD_CACHE_MAX.load(Ordering::Relaxed) {
        c.clear();
    }
    c.insert(path.to_path_buf(), f.clone());
    Ok(f)
}

/// part p of a partitioned file
fn pf_part(path: &Path, magic: &[u8; 8], np: usize, p: usize) -> Result<Vec<u8>, String> {
    let (f, off, n) = part_range(path, magic, np, p)?;
    let mut buf = vec![0u8; n];
    if n > 0 {
        f.read_exact_at(&mut buf, off).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(buf)
}

fn part_range(path: &Path, magic: &[u8; 8], np: usize, p: usize) -> Result<(Arc<File>, u64, usize), String> {
    let f = open_pf(path, magic, np)?;
    let mut o = [0u8; 16];
    f.read_exact_at(&mut o, 16 + 8 * p as u64).map_err(|e| format!("{}: {e}", path.display()))?;
    let a = u64::from_le_bytes(o[..8].try_into().unwrap());
    let b = u64::from_le_bytes(o[8..].try_into().unwrap());
    if b < a {
        return Err(format!("{}: bad offsets", path.display()));
    }
    Ok((f, pf_hdr_len(np) + a, (b - a) as usize))
}

/// all np + 1 offsets of a partitioned file
fn pf_offsets(path: &Path, magic: &[u8; 8], np: usize) -> Result<Vec<u64>, String> {
    let f = open_pf(path, magic, np)?;
    let mut b = vec![0u8; 8 * (np + 1)];
    f.read_exact_at(&mut b, 16).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(rd_u64s(&b))
}

fn read_range(p: &Path, off: u64, len: usize) -> Result<Vec<u8>, String> {
    let f = File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut b = vec![0u8; len];
    if len > 0 {
        f.read_exact_at(&mut b, off).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(b)
}

/// Copy one stored signature (map_sig_bits per value) to `out` at `bits` per value (low bits kept)
#[inline]
fn put_sig(src: &[u8], from_bits: u32, bits: u32, out: &mut Vec<u8>) {
    if from_bits == bits {
        out.extend_from_slice(src);
        return;
    }
    let w = from_bits as usize / 8;
    for k in 0..NPERM {
        let v = match w {
            4 => u32::from_le_bytes(src[k * 4..k * 4 + 4].try_into().unwrap()),
            2 => u16::from_le_bytes(src[k * 2..k * 2 + 2].try_into().unwrap()) as u32,
            _ => src[k] as u32,
        };
        match bits {
            16 => out.extend_from_slice(&(v as u16).to_le_bytes()),
            8 => out.push(v as u8),
            _ => out.extend_from_slice(&v.to_le_bytes()),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,popcnt")]
unsafe fn equal32(a: &[u8], b: &[u8]) -> usize {
    use std::arch::x86_64::*;
    let mut n = 0;
    for i in 0..7 {
        let x = _mm512_loadu_si512(a.as_ptr().add(i * 64).cast());
        let y = _mm512_loadu_si512(b.as_ptr().add(i * 64).cast());
        n += _mm512_cmpeq_epi32_mask(x, y).count_ones() as usize;
    }
    n
}

/// Number of equal values of two signatures stored at `bits` per value (len = 112 * bits / 8, a multiple of 8)
#[inline]
pub fn eq_sig(a: &[u8], b: &[u8], bits: u32) -> usize {
    #[cfg(target_arch = "x86_64")]
    if bits == 32 && a.len() == 448 && b.len() == 448 && simd_level() == 2 && std::arch::is_x86_feature_detected!("popcnt") {
        return unsafe { equal32(a, b) };
    }
    let mut c = 0usize;
    for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        let z = u64::from_le_bytes(x.try_into().unwrap()) ^ u64::from_le_bytes(y.try_into().unwrap());
        c += match bits {
            32 => (z as u32 == 0) as usize + ((z >> 32) as u32 == 0) as usize,
            16 => (0..4).filter(|k| (z >> (16 * k)) as u16 == 0).count(),
            _ => (0..8).filter(|k| (z >> (8 * k)) as u8 == 0).count(),
        };
    }
    c
}

/// Read the records of map task t for the given docs (global ids, sorted, unique), reading the .sig file in blocks and
/// skipping blocks without a wanted doc. Each output record: [exact u64, word count u32 if head] + signature at sig_bits.
/// Returns (records, bytes read).
fn read_sig_recs(pl: &Plan, t: usize, docs: &[u64], head: bool) -> Result<(Vec<u8>, u64), String> {
    let m = pl.maps[t];
    let rec = pl.sig_rec();
    let outb = pl.sigb() + if head { 12 } else { 0 };
    let mut out = Vec::with_capacity(docs.len() * outb);
    if docs.is_empty() {
        return Ok((out, 0));
    }
    let path = pl.map_p(t, ".sig");
    let f = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let per = ((4usize << 20) / rec).max(1) as u64;
    let (mut lo, mut hi) = (0u64, 0u64);
    let mut buf: Vec<u8> = Vec::new();
    let mut read = 0u64;
    for &d in docs {
        let l = d - m.doc0;
        if l >= m.rows {
            return Err(format!("doc {d} not in map task {}", pl.map_id(t)));
        }
        if l < lo || l >= hi {
            lo = l;
            hi = (l + per).min(m.rows);
            buf.resize(((hi - lo) as usize) * rec, 0);
            f.read_exact_at(&mut buf, lo * rec as u64).map_err(|e| format!("{}: {e}", path.display()))?;
            read += buf.len() as u64;
        }
        let r = &buf[(l - lo) as usize * rec..(l - lo + 1) as usize * rec];
        if head {
            out.extend_from_slice(&r[..12]);
        }
        put_sig(&r[12..], pl.map_sig_bits, pl.sig_bits, &mut out);
    }
    Ok((out, read))
}

// ---------------------------------------------------------------- map

pub struct MapTask {
    plan: Arc<Plan>,
    t: usize,
}

struct RgOut {
    flags: Vec<u8>,
    exact: Vec<u64>,
    high: Vec<u64>,
    blank: u64,
    meta: Vec<(u32, u32)>,
    sig: Vec<[u32; NPERM]>,
    keys: Vec<(u64, u32)>,
    nulls: u64,
    bytes: u64,
    over_cap: u64,
    over_500k: u64,
    seq_skipped: u64,
    map_exempt: u64,
    cls: Vec<u8>,
    scripts: [u64; NCLS],
}

impl RgOut {
    fn new(want: usize) -> RgOut {
        RgOut { flags: Vec::new(), high: Vec::new(), blank: 0, exact: Vec::with_capacity(want), meta: Vec::with_capacity(want), sig: Vec::with_capacity(want), keys: Vec::new(), nulls: 0, bytes: 0, over_cap: 0, over_500k: 0, seq_skipped: 0, map_exempt: 0,
                cls: Vec::with_capacity(want), scripts: [0; NCLS] }
    }
    /// one document (None = null text) at offset `local` in the map task
    fn push(&mut self, text: Option<&str>, local: u32, sc: &mut Scratch, pl: &Plan, exempt: bool, id: Option<&str>) -> Result<(), String> {
        crate::guard::gate();
        self.nulls += text.is_none() as u64;
        let raw = text.unwrap_or_default();
        self.bytes += raw.len() as u64;
        let opt = &pl.options;
        let blank = raw.chars().all(marin::space);
        self.blank += blank as u64;
        let seq = opt.seq_guard && !exempt && !blank && sequence::sequence(raw).is_some();
        self.seq_skipped += seq as u64;
        self.map_exempt += exempt as u64;
        let exempt = exempt || seq;
        let view = marin::compact(raw, opt.max_ws_run);
        let lb = local_bits();
        let mut d = if exempt || blank || opt.marin {
            let mut count = 0;
            let mut cls = 0;
            if !exempt && !blank {
                let prefix = marin::prefix(&view, pl.max_chars);
                let cleaned;
                let s = if opt.clean {
                    let t = marin::timer();
                    cleaned = marin::clean(prefix);
                    marin::tick(t, 1);
                    &cleaned
                } else {
                    prefix
                };
                count = s.chars().count() as u32;
                // Marin uses a shared namespace for all bands, including cross-band hits.
                if pl.shingle == SH_AUTO { cls = class_of(s); }
                let word = pl.shingle == SH_WORD || (pl.shingle == SH_AUTO && cls == 0);
                let mut keys = marin::bands(s, word, opt);
                keys.sort_unstable();
                for k in keys.chunk_by(|a, b| a == b) {
                    self.keys.push((k[0], local));
                }
            }
            DocOut { exact: 0, len: raw.chars().count() as u32, nwords: count, sig: None, cls }
        } else if opt.clean {
            process_cap(&marin::clean(marin::prefix(&view, pl.max_chars)), sc, 0)
        } else {
            process_cap(&view, sc, pl.max_chars)
        };
        if opt.clean || opt.max_ws_run > 0 {
            d.len = raw.chars().count() as u32;
        }
        let exact = match opt.exact_key {
            _ if blank => 0,
            ExactKey::Id => marin::identity(id.ok_or("missing or null --id-col for --exact-key id")?),
            ExactKey::Raw128 => marin::identity(raw),
            ExactKey::Norm64 if exempt || opt.clean || opt.marin => norm_hash(raw, sc) as u128,
            ExactKey::Norm64 => d.exact as u128,
        };
        self.over_cap += (pl.max_chars > 0 && d.len as usize > pl.max_chars) as u64;
        self.over_500k += (d.len > 500_000) as u64;
        self.exact.push(exact as u64);
        if opt.wide() {
            self.high.push((exact >> 64) as u64);
        }
        self.meta.push((d.len, d.nwords.min(NW_MASK) | (blank as u32) << 30 | (exempt as u32) << 31));
        self.cls.push(d.cls);
        self.scripts[d.cls as usize] += 1;
        if !blank {
            self.keys.push((exact as u64, (exact_band() as u32) << lb | local));
        }
        if let Some(sig) = &d.sig {
            let t = marin::timer();
            for (bd, k) in band_iter(sig).enumerate() {
                self.keys.push((k, (bd as u32) << lb | local));
            }
            marin::tick(t, 5);
        }
        if !opt.marin {
            self.sig.push(d.sig.unwrap_or([0; NPERM]));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- JSON lines input (.jsonl / .json, plain, .gz or .zst)

const JSONL_EXTS: [&str; 6] = [".jsonl.zst", ".json.zst", ".jsonl.gz", ".json.gz", ".jsonl", ".json"];

pub fn is_jsonl(path: &str) -> bool {
    JSONL_EXTS.iter().any(|e| path.ends_with(e))
}

/// output name of an input file: without .parquet / .jsonl(.gz|.zst) / .json(.gz|.zst)
fn strip_input_ext(rel: &str) -> &str {
    for e in [".parquet"].iter().chain(JSONL_EXTS.iter()) {
        if let Some(x) = rel.strip_suffix(e) {
            return x;
        }
    }
    rel
}

fn open_lines(path: &str) -> Result<Box<dyn std::io::BufRead + Send>, String> {
    let f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let r: Box<dyn std::io::Read + Send> = if path.ends_with(".zst") {
        Box::new(zstd::stream::read::Decoder::new(f).map_err(|e| format!("{path}: {e}"))?)
    } else if path.ends_with(".gz") {
        Box::new(flate2::read::MultiGzDecoder::new(std::io::BufReader::with_capacity(1 << 20, f)))
    } else {
        Box::new(f)
    };
    Ok(Box::new(std::io::BufReader::with_capacity(4 << 20, r)))
}

/// next non-empty line (without the newline) into buf; false at the end
fn next_line(rd: &mut dyn std::io::BufRead, buf: &mut Vec<u8>, path: &str) -> Result<bool, String> {
    loop {
        buf.clear();
        if rd.read_until(b'\n', buf).map_err(|e| format!("{path}: {e}"))? == 0 {
            return Ok(false);
        }
        while matches!(buf.last(), Some(b'\n' | b'\r')) {
            buf.pop();
        }
        if buf.iter().any(|c| !c.is_ascii_whitespace()) {
            return Ok(true);
        }
    }
}

/// a JSON object's string field (None = missing or null); error for other types
fn json_field(line: &[u8], col: &str, path: &str) -> Result<Option<String>, String> {
    let v: Value = serde_json::from_slice(line).map_err(|e| format!("{path}: bad JSON line: {e}"))?;
    match v.get(col) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(x) => Ok(Some(x.to_string())),
    }
}

/// documents (non-empty lines) of a JSON lines file; checks that the first one has `col`
fn jsonl_rows(path: &str, col: &str) -> Result<u64, String> {
    let mut rd = open_lines(path)?;
    let mut buf = Vec::new();
    let mut n = 0u64;
    while next_line(&mut *rd, &mut buf, path)? {
        if n == 0 {
            let v: Value = serde_json::from_slice(&buf).map_err(|e| format!("{path}: bad JSON line: {e}"))?;
            if v.get(col).is_none() {
                return Err(format!("{path}: no field {col} in the first line"));
            }
        }
        n += 1;
    }
    Ok(n)
}

/// Input files of a source: a glob, or a directory walked recursively for .parquet and JSON lines files
pub fn dedup_inputs(src: &str) -> Result<Vec<String>, String> {
    let p = Path::new(src);
    if !p.is_dir() {
        return crate::l1::inputs_of(src);
    }
    fn walk(d: &Path, out: &mut Vec<String>) {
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
            } else if name.ends_with(".parquet") || is_jsonl(&name) {
                out.push(path.to_string_lossy().to_string());
            }
        }
    }
    let mut files = Vec::new();
    walk(p, &mut files);
    files.sort();
    if files.is_empty() {
        return Err(format!("no input files: {src}"));
    }
    Ok(files)
}

/// Map of a JSON lines file (one task per file): read in blocks of lines, hash each block on all threads
fn map_jsonl(path: &str, col: &str, rows: u64, pl: &Plan) -> Result<Vec<RgOut>, String> {
    const BLOCK: usize = 32768;
    const CHUNK: usize = 512;
    let mut rd = open_lines(path)?;
    let mut buf = Vec::new();
    let mut parts = Vec::new();
    let mut done = 0u64;
    while done < rows {
        let mut lines: Vec<Vec<u8>> = Vec::with_capacity(BLOCK);
        while lines.len() < BLOCK && done + (lines.len() as u64) < rows {
            if !next_line(&mut *rd, &mut buf, path)? {
                return Err(format!("{path}: {} documents, plan has {rows}", done + lines.len() as u64));
            }
            lines.push(std::mem::take(&mut buf));
        }
        let base = done;
        let sub: Vec<RgOut> = lines
            .par_chunks(CHUNK)
            .enumerate()
            .map(|(ci, ch)| -> Result<RgOut, String> {
                let mut o = RgOut::new(ch.len());
                let mut sc = Scratch::default();
                let scanner = pl.scanner()?;
                for (k, l) in ch.iter().enumerate() {
                    let t = json_field(l, col, path)?;
                    let ex = pl.map_exempt_col().map(|c| json_field(l, c, path)).transpose()?.flatten();
                    let exempt = ex.is_some_and(|v| pl.map_exempt(&v));
                    let id = if pl.options.exact_key == ExactKey::Id { json_field(l, pl.id_col.as_ref().unwrap(), path)? } else { None };
                    if let Some(index) = scanner {
                        let value = index.column().map(|c| json_field(l, c, path)).transpose()?.flatten();
                        o.flags
                            .push(index.check(&mut sc.scan, t.as_deref().unwrap_or(""), value.as_deref()).is_some() as u8);
                    }
                    o.push(t.as_deref(), (base as usize + ci * CHUNK + k) as u32, &mut sc, pl, exempt, id.as_deref())?;
                }
                Ok(o)
            })
            .collect::<Result<_, _>>()?;
        done += lines.len() as u64;
        parts.extend(sub);
    }
    Ok(parts)
}

impl Task for MapTask {
    fn id(&self) -> String {
        self.plan.map_id(self.t)
    }
    fn is_done(&self) -> bool {
        self.plan.map_p(self.t, ".json").exists()
    }
    fn run(&self, claim: &Claim) -> Result<String, String> {
        let t0 = Instant::now();
        let pl = &*self.plan;
        let mt = pl.maps[self.t];
        let col = &pl.sources[pl.files[mt.fi].src].text_col;
        fs::create_dir_all(pl.run.join("map")).map_err(io)?;
        let segs = pl.segs(self.t);
        let f0 = &pl.files[segs[0].0];
        let scanner = pl.scanner()?;
        let source_col = scanner.and_then(|s| s.column());
        let parts: Vec<RgOut> = if is_jsonl(&f0.path) {
            if segs.len() != 1 {
                return Err(format!("{}: JSON lines input cannot be grouped (--files-per-task 1)", f0.path));
            }
            map_jsonl(&f0.path, col, mt.rows, pl)?
        } else {
        // every row group of every file of the task in one parallel loop (a file has few row groups; reading one file
        // after the other left most threads waiting on I/O)
        let metas: Vec<(ArrowReaderMetadata, ProjectionMask)> = segs
            .par_iter()
            .map(|&(sfi, _, _, _)| -> Result<(ArrowReaderMetadata, ProjectionMask), String> {
                let f = &pl.files[sfi];
                let file = File::open(&f.path).map_err(|e| format!("{}: {e}", f.path))?;
                let meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new()).map_err(|e| format!("{}: {e}", f.path))?;
                let ci = meta.schema().index_of(col).map_err(io)?;
                let mut columns = vec![ci];
                if let Some(c) = source_col {
                    columns.push(meta.schema().index_of(c).map_err(io)?);
                }
                if let Some(c) = pl.map_exempt_col() {
                    if let Ok(i) = meta.schema().index_of(c) { columns.push(i); }
                }
                if pl.options.exact_key == ExactKey::Id {
                    columns.push(meta.schema().index_of(pl.id_col.as_ref().unwrap()).map_err(io)?);
                }
                let mask = ProjectionMask::roots(meta.metadata().file_metadata().schema_descr(), columns);
                Ok((meta, mask))
            })
            .collect::<Result<_, _>>()?;
        let units: Vec<(usize, usize)> = segs.iter().enumerate().flat_map(|(si, &(_, g0, g1, _))| (g0..g1).map(move |g| (si, g))).collect();
        let parts: Vec<Result<RgOut, String>> = units
            .into_par_iter()
            .map(|(si, g)| {
                let (sfi, sg0, _, sdoc0) = segs[si];
                let f = &pl.files[sfi];
                let (meta, mask) = &metas[si];
                let want = f.rg_rows[g] as usize;
                let fh = File::open(&f.path).map_err(io)?;
                let rd = ParquetRecordBatchReaderBuilder::new_with_metadata(fh, meta.clone())
                    .with_row_groups(vec![g])
                    .with_projection(mask.clone())
                    .with_batch_size(2048)
                    .build()
                    .map_err(io)?;
                let mut o = RgOut::new(want);
                let mut sc = Scratch::default();
                let mut local = (sdoc0 - mt.doc0) as u32 + (f.rg_rows[sg0..g].iter().sum::<u64>()) as u32;
                let mut rd = rd;
                loop {
                    let t = marin::timer();
                    let Some(b) = rd.next() else { break };
                    marin::tick(t, 0);
                    let b = b.map_err(io)?;
                    let a = text_array(b.column_by_name(col).ok_or("missing text column")?)?;
                    let strings = |name: &str| b.column_by_name(name).map(|arr| arrow::compute::cast(arr,&DataType::Utf8).map_err(io)).transpose();
                    let source = source_col.map(strings).transpose()?.flatten();
                    let source = source.as_ref().map(texts);
                    let ex = pl.map_exempt_col().map(strings).transpose()?.flatten();
                    let id = if pl.options.exact_key == ExactKey::Id { strings(pl.id_col.as_ref().unwrap())? } else { None };
                    let tx = texts(&a);
                    for i in 0..b.num_rows() {
                        if o.exact.len() >= want {
                            break;
                        }
                        let exempt = ex.as_ref().and_then(|a| texts(a).get(i)).is_some_and(|v| pl.map_exempt(v));
                        if let Some(index) = scanner {
                            let value = source.as_ref().and_then(|a| a.get(i));
                            o.flags.push(index.check(&mut sc.scan, tx.get(i).unwrap_or(""), value).is_some() as u8);
                        }
                        o.push(tx.get(i), local, &mut sc, pl, exempt, id.as_ref().and_then(|a| texts(a).get(i)))?;
                        local += 1;
                    }
                }
                if o.exact.len() != want {
                    return Err(format!("{} rg {g}: rows {} != {want}", f.path, o.exact.len()));
                }
                Ok(o)
            })
            .collect();
        parts.into_iter().collect::<Result<_, _>>()?
        };
        // the input is read once: drop it from the page cache (in a pod, cached input counts against the memory limit
        // shared with other jobs)
        for &(sfi, _, _, _) in &segs {
            if let Ok(fh) = File::open(&pl.files[sfi].path) {
                use std::os::unix::io::AsRawFd;
                unsafe {
                    libc::posix_fadvise(fh.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                }
            }
        }
        let t_read = t0.elapsed().as_secs_f64();
        // split into partitions (counting sort); record = key u64 + (band << 28 | doc offset in the task) u32
        let np = pl.partitions;
        let pidx = |k: u64| ((k as u128 * np as u128) >> 64) as usize;
        let mut cnt = vec![0u64; np + 1];
        for p in &parts {
            for &(k, _) in &p.keys {
                cnt[pidx(k) + 1] += 1;
            }
        }
        for i in 0..np {
            cnt[i + 1] += cnt[i];
        }
        let nrec = cnt[np] as usize;
        // Wide exact keys append their upper word in a parallel stream, in exact-record order.
        let mut high = vec![Vec::new(); if pl.options.wide() { np } else { 0 }];
        let mut data = vec![0u8; nrec * 12];
        let mut base = 0;
        let mut pos = cnt.clone();
        for p in &parts {
            for &(k, d) in &p.keys {
                let q = pidx(k);
                let o = pos[q] as usize * 12;
                data[o..o + 8].copy_from_slice(&k.to_le_bytes());
                data[o + 8..o + 12].copy_from_slice(&d.to_le_bytes());
                pos[q] += 1;
                if pl.options.wide() && (d >> local_bits()) as u64 == exact_band() {
                    let index = (d & ((1 << local_bits()) - 1)) as usize - base;
                    high[q].extend_from_slice(&p.high[index].to_le_bytes());
                }
            }
            base += p.exact.len();
        }
        let hp = pl.map_p(self.t, ".high");
        if pl.options.wide() {
            pf_write_parts(&tmp_of(&hp), MAP_MAGIC, &high)?;
        }
        let offs: Vec<u64> = cnt.iter().map(|c| c * 12).collect();
        let n: usize = parts.iter().map(|p| p.exact.len()).sum();
        // write: bin, meta, sig, json in this order. json marks completion
        let bin = pl.map_p(self.t, ".bin");
        let bin_bytes = pf_write_flat(&tmp_of(&bin), MAP_MAGIC, &offs, &data)?;
        drop(data);
        let mut mb = Vec::with_capacity(n * 8);
        for p in &parts {
            for &(l, nw) in &p.meta {
                mb.extend_from_slice(&l.to_le_bytes());
                mb.extend_from_slice(&nw.to_le_bytes());
            }
        }
        let flags = pl.map_p(self.t, ".decon");
        if scanner.is_some() {
            let bytes: Vec<u8> = parts.iter().flat_map(|p| p.flags.iter().copied()).collect();
            if bytes.len() != n {
                return Err("incomplete map decontamination".into());
            }
            fs::write(tmp_of(&flags), bytes).map_err(io)?;
        }
        let mpath = pl.map_p(self.t, ".meta");
        fs::write(tmp_of(&mpath), &mb).map_err(io)?;
        let spath = pl.map_p(self.t, ".sig");
        let mut sb = Vec::with_capacity(n * pl.sig_rec());
        for p in &parts {
            for i in 0..p.exact.len() {
                sb.extend_from_slice(&p.exact[i].to_le_bytes());
                sb.extend_from_slice(&(nw_count(p.meta[i].1) | (p.cls[i] as u32) << 30).to_le_bytes());
                if pl.options.marin {
                    continue;
                }
                if cfg!(target_endian = "little") && pl.map_sig_bits == 32 {
                    // The packed output contains all 112 little-endian words.
                    sb.extend_from_slice(unsafe { std::slice::from_raw_parts(p.sig[i].as_ptr().cast::<u8>(), NPERM * 4) });
                    continue;
                }
                for &v in &p.sig[i] {
                    match pl.map_sig_bits {
                        16 => sb.extend_from_slice(&(v as u16).to_le_bytes()),
                        8 => sb.push(v as u8),
                        _ => sb.extend_from_slice(&v.to_le_bytes()),
                    }
                }
            }
        }
        fs::write(tmp_of(&spath), &sb).map_err(io)?;
        let short = if pl.options.marin { 0 } else { parts.iter().flat_map(|p| p.meta.iter()).filter(|m| (m.1 as usize) < NGRAM).count() };
        let nulls: u64 = parts.iter().map(|p| p.nulls).sum();
        let bytes: u64 = parts.iter().map(|p| p.bytes).sum();
        let words: u64 = parts.iter().flat_map(|p| p.meta.iter()).map(|m| nw_count(m.1) as u64).sum();
        let chars: u64 = parts.iter().flat_map(|p| p.meta.iter()).map(|m| m.0 as u64).sum();
        let secs = t0.elapsed().as_secs_f64();
        let st = json!({"task": self.id(), "file": pl.files[mt.fi].path, "files": mt.fi_end - mt.fi, "rg": [mt.g0, mt.g1], "doc0": mt.doc0, "docs": n,
            "blank_text": parts.iter().map(|p|p.blank).sum::<u64>(), "short_docs": short, "null_text": nulls, "bytes": bytes, "chars": chars, "words": words, "records": nrec,
            "script_docs": (0..NCLS).map(|c| parts.iter().map(|p| p.scripts[c]).sum::<u64>()).collect::<Vec<_>>(),
            "map_exempt": parts.iter().map(|p| p.map_exempt).sum::<u64>(),
            "seq_skipped": parts.iter().map(|p| p.seq_skipped).sum::<u64>(),
            "docs_over_max_chars": parts.iter().map(|p| p.over_cap).sum::<u64>(), "docs_over_500k_chars": parts.iter().map(|p| p.over_500k).sum::<u64>(),
            "out_bytes": {"bin": bin_bytes, "sig": sb.len(), "meta": mb.len()},
            "seconds": secs, "seconds_read_hash": t_read, "host": queue::hostname()});
        if n as u64 != mt.rows {
            return Err(format!("row count {n} != plan {}", mt.rows));
        }
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        if pl.options.wide() {
            fs::rename(tmp_of(&hp), &hp).map_err(io)?;
        }
        fs::rename(tmp_of(&bin), &bin).map_err(io)?;
        if scanner.is_some() {
            fs::rename(tmp_of(&flags), &flags).map_err(io)?;
        }
        fs::rename(tmp_of(&mpath), &mpath).map_err(io)?;
        fs::rename(tmp_of(&spath), &spath).map_err(io)?;
        marin::report_times(pl.options.marin);
        write_atomic(&pl.map_p(self.t, ".json"), serde_json::to_string(&st).unwrap().as_bytes())?;
        Ok(format!("{n} docs, short {short}, {nrec} recs, {secs:.1}s ({:.0} docs/s)", n as f64 / secs))
    }
}

// ---------------------------------------------------------------- bucket (pass 1 per band partition)

pub struct BucketTask {
    plan: Arc<Plan>,
    q: usize,
}

impl Task for BucketTask {
    fn id(&self) -> String {
        format!("p{:05}", self.q)
    }
    fn is_done(&self) -> bool {
        self.plan.stage_p("bucket", self.q, ".json").exists()
    }
    fn run(&self, claim: &Claim) -> Result<String, String> {
        let t0 = Instant::now();
        let pl = &*self.plan;
        let np = pl.partitions;
        fs::create_dir_all(pl.run.join("bucket")).map_err(io)?;
        type BucketChunk = (Vec<(u64, u64)>, Vec<(u64, u64)>);
        let chunks: Vec<Result<BucketChunk, String>> = (0..pl.maps.len())
            .into_par_iter()
            .map(|t| {
                let b = pf_part(&pl.map_p(t, ".bin"), MAP_MAGIC, np, self.q)?;
                let d0 = pl.maps[t].doc0;
                let lb = local_bits();
                let high = if pl.options.wide() { pf_part(&pl.map_p(t, ".high"), MAP_MAGIC, np, self.q)? } else { Vec::new() };
                let mut upper = Vec::with_capacity(high.len() / 8);
                let keys = b
                    .chunks_exact(12)
                    .map(|c| {
                        let k = u64::from_le_bytes(c[..8].try_into().unwrap());
                        let x = u32::from_le_bytes(c[8..].try_into().unwrap());
                        let doc = d0 + (x & ((1 << lb) - 1)) as u64;
                        let band = (x >> lb) as u64;
                        (k, band << 56 | doc)
                    })
                    .collect::<Vec<_>>();
                if pl.options.wide() {
                    let ids = keys.iter().filter(|(_, d)| d >> 56 == exact_band()).map(|(_, d)| d & DOC_MASK);
                    upper.extend(ids.zip(high.chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap()))));
                    if upper.len() * 8 != high.len() || keys.iter().filter(|(_, d)| d >> 56 == exact_band()).count() != upper.len() {
                        return Err(format!("map task {t}: exact key streams out of step"));
                    }
                }
                Ok((keys, upper))
            })
            .collect();
        let mut recs: Vec<(u64, u64)> = Vec::new();
        let mut high = HashMap::new();
        for c in chunks {
            let (keys, upper) = c?;
            recs.extend(keys);
            high.extend(upper);
        }
        let t_read = t0.elapsed().as_secs_f64();
        // sort by (key, band, doc): d = band<<56 | doc
        recs.par_sort_unstable();
        let mut xedges: Vec<u64> = Vec::new();
        let mut exact: Vec<u64> = Vec::new();
        let mut out: Vec<Vec<u8>> = vec![Vec::new(); np];
        let mut groups = vec![0u64; nbands() + 1];
        let mut gdocs = vec![0u64; nbands() + 1];
        let mut gmax = vec![0u64; nbands() + 1];
        let mut big: Vec<(u64, u64, u64)> = Vec::new(); // (size, band, first doc)
        let (mut nb, mut nbd) = (0u64, 0u64);
        let mut i = 0;
        while i < recs.len() {
            let (k, d) = recs[i];
            let band = d >> 56;
            let mut j = i + 1;
            while j < recs.len() && recs[j].0 == k && recs[j].1 >> 56 == band {
                j += 1;
            }
            let sz = (j - i) as u64;
            if sz >= 2 {
                let b = band as usize;
                groups[b] += 1;
                gdocs[b] += sz;
                gmax[b] = gmax[b].max(sz);
                let root = d & DOC_MASK;
                if band == exact_band() {
                    let hi = |r: &(u64, u64)| if pl.options.wide() { high[&(r.1 & DOC_MASK)] } else { 0 };
                    if pl.options.wide() {
                        recs[i..j].sort_unstable_by_key(|r| (hi(r), r.1));
                    }
                    for group in recs[i..j].chunk_by(|a, b| hi(a) == hi(b)).filter(|g| g.len() > 1) {
                        for r in &group[1..] {
                            xedges.push(group[0].1 & DOC_MASK);
                            xedges.push(r.1 & DOC_MASK);
                        }
                        exact.extend(group.iter().map(|r| r.1 & DOC_MASK));
                    }
                } else {
                    // to verify partition hash(smallest doc): [k u32][k docs u64]
                    let o = &mut out[pl.part_of_doc(root)];
                    o.extend_from_slice(&(sz as u32).to_le_bytes());
                    for r in &recs[i..j] {
                        o.extend_from_slice(&(r.1 & DOC_MASK).to_le_bytes());
                    }
                    nb += 1;
                    nbd += sz;
                }
                if sz >= 1000 {
                    big.push((sz, band, root));
                }
            }
            i = j;
        }
        let nrec = recs.len();
        drop(recs);
        big.sort_unstable_by(|a, b| b.cmp(a));
        big.truncate(20);
        let bp = pl.stage_p("bucket", self.q, ".bkt");
        let bkt_bytes = pf_write_parts(&tmp_of(&bp), BKT_MAGIC, &out)?;
        let ep = pl.stage_p("bucket", self.q, ".xedges");
        fs::write(tmp_of(&ep), u64s_bytes(&xedges)).map_err(io)?;
        let xp = pl.stage_p("bucket", self.q, ".exact");
        fs::write(tmp_of(&xp), u64s_bytes(&exact)).map_err(io)?;
        let secs = t0.elapsed().as_secs_f64();
        let st = json!({"partition": self.q, "records": nrec, "exact_edges": xedges.len() / 2, "exact_docs": exact.len(),
            "lsh_buckets": nb, "lsh_bucket_docs": nbd, "bkt_bytes": bkt_bytes,
            "groups": groups.to_vec(), "group_docs": gdocs.to_vec(), "group_max": gmax.to_vec(),
            "big": big.iter().map(|b| json!([b.0, b.1, b.2])).collect::<Vec<_>>(),
            "seconds": secs, "seconds_read": t_read, "host": queue::hostname()});
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        fs::rename(tmp_of(&bp), &bp).map_err(io)?;
        fs::rename(tmp_of(&ep), &ep).map_err(io)?;
        fs::rename(tmp_of(&xp), &xp).map_err(io)?;
        write_atomic(&pl.stage_p("bucket", self.q, ".json"), serde_json::to_string(&st).unwrap().as_bytes())?;
        Ok(format!("{nrec} recs, {nb} buckets to verify, {} exact edges, {secs:.1}s", xedges.len() / 2))
    }
}

// ---------------------------------------------------------------- need (merge identical buckets, list the needed signatures)

pub struct NeedTask {
    plan: Arc<Plan>,
    v: usize,
}

impl Task for NeedTask {
    fn id(&self) -> String {
        format!("p{:05}", self.v)
    }
    fn is_done(&self) -> bool {
        self.plan.stage_p("need", self.v, ".json").exists()
    }
    fn run(&self, claim: &Claim) -> Result<String, String> {
        let t0 = Instant::now();
        let pl = &*self.plan;
        let np = pl.partitions;
        fs::create_dir_all(pl.run.join("need")).map_err(io)?;
        let chunks: Vec<Result<Vec<u8>, String>> =
            (0..np).into_par_iter().map(|q| pf_part(&pl.stage_p("bucket", q, ".bkt"), BKT_MAGIC, np, self.v)).collect();
        // buckets: flat docs + (start, len)
        let mut docs: Vec<u64> = Vec::new();
        let mut bk: Vec<(usize, usize)> = Vec::new();
        for c in chunks {
            let c = c?;
            let mut o = 0;
            while o < c.len() {
                let k = u32::from_le_bytes(c[o..o + 4].try_into().unwrap()) as usize;
                o += 4;
                bk.push((docs.len(), k));
                docs.extend(c[o..o + 8 * k].chunks_exact(8).map(|x| u64::from_le_bytes(x.try_into().unwrap())));
                o += 8 * k;
            }
        }
        let t_read = t0.elapsed().as_secs_f64();
        let n_in = bk.len();
        let docs_in = docs.len();
        bk.par_sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| docs[a.0..a.0 + a.1].cmp(&docs[b.0..b.0 + b.1])));
        // unique buckets with multiplicity
        let mut uniq: Vec<(usize, usize, u32)> = Vec::new();
        for &(s, k) in &bk {
            if let Some(last) = uniq.last_mut() {
                if last.1 == k && docs[last.0..last.0 + k] == docs[s..s + k] {
                    last.2 += 1;
                    continue;
                }
            }
            uniq.push((s, k, 1));
        }
        drop(bk);
        // incremental batch keeping earlier decisions: buckets of earlier docs only gave the edges of the previous run
        // (its clusters are loaded by the cluster stage), so only buckets with a new doc are verified
        let old_only = if pl.frozen() {
            let before = uniq.len();
            uniq.retain(|&(s, k, _)| docs[s + k - 1] >= pl.new0);
            before - uniq.len()
        } else {
            0
        };
        let mut need: Vec<u64> = uniq.iter().flat_map(|&(s, k, _)| docs[s..s + k].iter().copied()).collect();
        need.par_sort_unstable();
        need.dedup();
        if need.len() >= u32::MAX as usize {
            return Err("more than 2^32 docs in one verify partition: use more --partitions".into());
        }
        // bucket file: [k u32][mult u32][k indices into the need list u32]
        let mut bb: Vec<u8> = Vec::new();
        let mut udocs = 0usize;
        for &(s, k, m) in &uniq {
            bb.extend_from_slice(&(k as u32).to_le_bytes());
            bb.extend_from_slice(&m.to_le_bytes());
            for d in &docs[s..s + k] {
                bb.extend_from_slice(&(need.binary_search(d).unwrap() as u32).to_le_bytes());
            }
            udocs += k;
        }
        // need list split by map task
        let mut offs = Vec::with_capacity(pl.maps.len() + 1);
        for m in &pl.maps {
            offs.push(need.partition_point(|&d| d < m.doc0) as u64 * 8);
        }
        offs.push(need.len() as u64 * 8);
        let np_ = pl.stage_p("need", self.v, ".need");
        let need_bytes = pf_write_flat(&tmp_of(&np_), NEED_MAGIC, &offs, u64s_bytes(&need))?;
        let bp = pl.stage_p("need", self.v, ".bkt");
        fs::write(tmp_of(&bp), &bb).map_err(io)?;
        let secs = t0.elapsed().as_secs_f64();
        let st = json!({"partition": self.v, "buckets_in": n_in, "bucket_docs_in": docs_in, "buckets_unique": uniq.len(), "buckets_old_only_skipped": old_only,
            "bucket_docs_unique": udocs, "need_docs": need.len(), "need_bytes": need_bytes, "bkt_bytes": bb.len(),
            "seconds": secs, "seconds_read": t_read, "host": queue::hostname()});
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        fs::rename(tmp_of(&np_), &np_).map_err(io)?;
        fs::rename(tmp_of(&bp), &bp).map_err(io)?;
        write_atomic(&pl.stage_p("need", self.v, ".json"), serde_json::to_string(&st).unwrap().as_bytes())?;
        Ok(format!("{n_in} buckets -> {} unique, {} docs needed, {secs:.1}s", uniq.len(), need.len()))
    }
}

// ---------------------------------------------------------------- gather (per map task: send the needed signatures)

pub struct GatherTask {
    plan: Arc<Plan>,
    t: usize,
}

impl Task for GatherTask {
    fn id(&self) -> String {
        self.plan.map_id(self.t)
    }
    fn is_done(&self) -> bool {
        self.plan.task_p("gather", self.t, ".json").exists()
    }
    fn run(&self, claim: &Claim) -> Result<String, String> {
        let t0 = Instant::now();
        let pl = &*self.plan;
        let np = pl.partitions;
        let nm = pl.maps.len();
        fs::create_dir_all(pl.run.join("gather")).map_err(io)?;
        let reqs: Vec<Vec<u64>> = (0..np)
            .into_par_iter()
            .map(|v| pf_part(&pl.stage_p("need", v, ".need"), NEED_MAGIC, nm, self.t).map(|b| rd_u64s(&b)))
            .collect::<Result<_, _>>()?;
        let t_req = t0.elapsed().as_secs_f64();
        let mut uniq: Vec<u64> = reqs.iter().flatten().copied().collect();
        let nreq = uniq.len();
        uniq.sort_unstable();
        uniq.dedup();
        let cont = pl.need_nw();
        let (recs, read) = if pl.options.lsh_only { (Vec::new(), 0) } else { read_sig_recs(pl, self.t, &uniq, cont)? };
        // record in recs: [exact u64, word count u32 when cont] + signature; out: [word count u32 when cont] + signature
        let rb = pl.sigb() + if cont { 12 } else { 0 };
        let gb = pl.gatb();
        let parts: Vec<Vec<u8>> = reqs
            .par_iter()
            .map(|r| {
                if pl.options.lsh_only {
                    return Vec::new();
                }
                let mut o = Vec::with_capacity(r.len() * gb);
                for d in r {
                    let i = uniq.binary_search(d).unwrap();
                    let x = &recs[i * rb..(i + 1) * rb];
                    o.extend_from_slice(if cont { &x[8..] } else { x });
                }
                o
            })
            .collect();
        let p = pl.task_p("gather", self.t, ".sig");
        let out_bytes = pf_write_parts(&tmp_of(&p), GAT_MAGIC, &parts)?;
        let secs = t0.elapsed().as_secs_f64();
        let st = json!({"task": self.id(), "requests": nreq, "docs": uniq.len(), "sig_bytes_read": read, "out_bytes": out_bytes,
            "seconds": secs, "seconds_requests": t_req, "host": queue::hostname()});
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        fs::rename(tmp_of(&p), &p).map_err(io)?;
        write_atomic(&pl.task_p("gather", self.t, ".json"), serde_json::to_string(&st).unwrap().as_bytes())?;
        Ok(format!("{nreq} requests for {} docs, read {:.1} MB, {secs:.1}s", uniq.len(), read as f64 / 1e6))
    }
}

// ---------------------------------------------------------------- verify (per verify partition: v2 bucket verification)

pub struct VerifyTask {
    plan: Arc<Plan>,
    v: usize,
}

impl Task for VerifyTask {
    fn id(&self) -> String {
        format!("p{:05}", self.v)
    }
    fn is_done(&self) -> bool {
        self.plan.stage_p("verify", self.v, ".json").exists()
    }
    fn run(&self, claim: &Claim) -> Result<String, String> {
        let t0 = Instant::now();
        let pl = &*self.plan;
        let np = pl.partitions;
        let nm = pl.maps.len();
        let sb = pl.gatb();
        let bits = pl.sig_bits;
        let cont = pl.need_nw();
        fs::create_dir_all(pl.run.join("verify")).map_err(io)?;
        let npath = pl.stage_p("need", self.v, ".need");
        let offs = pf_offsets(&npath, NEED_MAGIC, nm)?;
        let need = rd_u64s(&read_range(&npath, pf_hdr_len(nm), offs[nm] as usize)?);
        // signatures in need order: one part of every gather output that has docs for v
        let mut sigs = vec![0u8; if pl.options.lsh_only { 0 } else { need.len() * sb }];
        if !pl.options.lsh_only {
            let mut slices: Vec<(usize, &mut [u8])> = Vec::new();
            let mut rest: &mut [u8] = &mut sigs;
            for t in 0..nm {
                let c = ((offs[t + 1] - offs[t]) / 8) as usize;
                if c == 0 {
                    continue;
                }
                let (a, b) = rest.split_at_mut(c * sb);
                slices.push((t, a));
                rest = b;
            }
            slices.into_par_iter().try_for_each(|(t, dst)| -> Result<(), String> {
                let (file, off, size) = part_range(&pl.task_p("gather", t, ".sig"), GAT_MAGIC, np, self.v)?;
                if size != dst.len() {
                    return Err(format!("gather {}: part {} has {} bytes, expected {}", pl.map_id(t), self.v, size, dst.len()));
                }
                file.read_exact_at(dst, off).map_err(io)
            })?;
        }
        let t_read = t0.elapsed().as_secs_f64();
        let bb = fs::read(pl.stage_p("need", self.v, ".bkt")).map_err(io)?;
        let mut idx: Vec<u32> = Vec::with_capacity(bb.len() / 4);
        let mut bk: Vec<(usize, usize, u64)> = Vec::new();
        let mut o = 0;
        while o < bb.len() {
            let k = u32::from_le_bytes(bb[o..o + 4].try_into().unwrap()) as usize;
            let m = u32::from_le_bytes(bb[o + 4..o + 8].try_into().unwrap()) as u64;
            o += 8;
            bk.push((idx.len(), k, m));
            idx.extend(bb[o..o + 4 * k].chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())));
            o += 4 * k;
        }
        drop(bb);
        let h = if cont { 4 } else { 0 };
        let sig = |i: u32| &sigs[i as usize * sb + h..(i as usize + 1) * sb];
        let nw = |i: u32| if cont { u32::from_le_bytes(sigs[i as usize * sb..i as usize * sb + 4].try_into().unwrap()) } else { 0 };
        let similar = |a: u32, b: u32| -> bool {
            if pl.options.lsh_only {
                return true;
            }
            let (wa, wb) = (nw(a), nw(b));
            let (min_eq, min_cont) = pl.pair_thr(wa, wb);
            let eq = eq_sig(sig(a), sig(b), bits);
            eq >= min_eq || min_cont > 0.0 && cont_est(sim_of(eq, bits) as f64, nw_count(wa), nw_count(wb)) >= min_cont
        };
        // per bucket: (edges, checked, passed, rounds), counts times multiplicity (= as if each band's bucket was verified)
        // buckets above verify_big() docs are done one at a time after the rest, each round's comparisons in parallel:
        // same comparisons in the same order, so the same edges; a sequential bucket of 1e5 mostly distinct docs
        // otherwise holds one thread for an hour and, through rayon work-stealing, the other tasks of this worker
        let vbig = verify_big();
        // buckets above TIERDATA_VERIFY_MAX docs (0 = no limit) are not verified at all: no edges from them (their docs
        // still meet in their other bands); 12-12 full pool: 4-7M-doc buckets of templated DNA records
        let vmax = if pl.options.lsh_only { 0 } else { verify_max() };
        let (bk, bk_skip): (Vec<(usize, usize, u64)>, Vec<(usize, usize, u64)>) = bk.into_iter().partition(|&(_, k, _)| vmax == 0 || k <= vmax);
        let skipped_docs: u64 = bk_skip.iter().map(|&(_, k, _)| k as u64).sum();
        let (bk, bk_big): (Vec<(usize, usize, u64)>, Vec<(usize, usize, u64)>) = bk.into_iter().partition(|&(_, k, _)| k <= vbig);
        let mut res: (Vec<u64>, u64, u64, u64, u64) = bk
            .par_iter()
            .with_min_len(256)
            .fold(
                || (Vec::new(), 0u64, 0u64, 0u64, 0u64, Vec::new()),
                |mut acc, &(s, k, m)| {
                    let rem = &mut acc.5;
                    rem.clear();
                    rem.extend_from_slice(&idx[s..s + k]);
                    let (mut checked, mut passed, mut rounds) = (0u64, 0u64, 0u64);
                    while rem.len() >= 2 {
                        rounds += 1;
                        let r0 = rem[0];
                        let mut left = 0;
                        for j in 1..rem.len() {
                            let x = rem[j];
                            checked += 1;
                            if similar(r0, x) {
                                passed += 1;
                                acc.0.push(need[r0 as usize]);
                                acc.0.push(need[x as usize]);
                            } else {
                                rem[left] = x;
                                left += 1;
                            }
                        }
                        rem.truncate(left);
                    }
                    acc.1 += checked * m;
                    acc.2 += passed * m;
                    acc.3 = acc.3.max(rounds);
                    acc.4 = acc.4.max(k as u64);
                    acc
                },
            )
            .map(|(edges, c, p, r, k, _)| (edges, c, p, r, k))
            .reduce(
                || (Vec::new(), 0, 0, 0, 0),
                |mut a, b| {
                    a.0.extend(b.0);
                    (a.0, a.1 + b.1, a.2 + b.2, a.3.max(b.3), a.4.max(b.4))
                },
            );
        for &(s, k, m) in &bk_big {
            let mut rem: Vec<u32> = idx[s..s + k].to_vec();
            let (mut checked, mut passed, mut rounds) = (0u64, 0u64, 0u64);
            let mut ok = Vec::new();
            while rem.len() >= 2 {
                rounds += 1;
                let r0 = rem[0];
                rem[1..].par_iter().with_min_len(2048).map(|&x| similar(r0, x)).collect_into_vec(&mut ok);
                checked += ok.len() as u64;
                let mut left = 0;
                for j in 0..ok.len() {
                    let x = rem[j + 1];
                    if ok[j] {
                        passed += 1;
                        res.0.push(need[r0 as usize]);
                        res.0.push(need[x as usize]);
                    } else {
                        rem[left] = x;
                        left += 1;
                    }
                }
                rem.truncate(left);
            }
            res.1 += checked * m;
            res.2 += passed * m;
            res.3 = res.3.max(rounds);
            res.4 = res.4.max(k as u64);
        }
        let (edges, checked, passed, max_rounds, max_bucket) = res;
        let ep = pl.stage_p("verify", self.v, ".edges");
        fs::write(tmp_of(&ep), u64s_bytes(&edges)).map_err(io)?;
        let secs = t0.elapsed().as_secs_f64();
        let st = json!({"partition": self.v, "need_docs": need.len(), "buckets_unique": bk.len(),
            "edges_unique": edges.len() / 2, "edges": passed, "pairs_checked": checked, "pairs_passed": passed, "max_rounds": max_rounds, "max_bucket_docs": max_bucket, "big_buckets": bk_big.len(), "verify_big": vbig, "skipped_buckets": bk_skip.len(), "skipped_bucket_docs": skipped_docs, "verify_max": vmax,
            "sig_bytes": sigs.len(), "seconds": secs, "seconds_read": t_read, "host": queue::hostname()});
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        fs::rename(tmp_of(&ep), &ep).map_err(io)?;
        write_atomic(&pl.stage_p("verify", self.v, ".json"), serde_json::to_string(&st).unwrap().as_bytes())?;
        Ok(format!("{} buckets, {} sigs, {} edges, {secs:.1}s", bk.len(), need.len(), edges.len() / 2))
    }
}

// ---------------------------------------------------------------- cluster (single task: lock-free union-find over compact ids)

pub struct ClusterTask {
    plan: Arc<Plan>,
}

fn hist_bucket(sz: u64) -> usize {
    // 0:1 1:2 2:3-4 3:5-8 ... (2^(k-1), 2^k]
    if sz <= 1 {
        0
    } else {
        (64 - (sz - 1).leading_zeros()) as usize
    }
}

fn bucket_label(b: usize) -> String {
    match b {
        0 => "1".into(),
        1 => "2".into(),
        _ => format!("{}-{}", (1u64 << (b - 1)) + 1, 1u64 << b),
    }
}

/// find with path halving (parents always point to smaller ids, so concurrent updates cannot form cycles)
#[inline]
fn find_a(p: &[AtomicU64], mut x: u64) -> u64 {
    loop {
        let px = p[x as usize].load(Ordering::Relaxed);
        if px == x {
            return x;
        }
        let gp = p[px as usize].load(Ordering::Relaxed);
        if gp != px {
            let _ = p[x as usize].compare_exchange_weak(px, gp, Ordering::Relaxed, Ordering::Relaxed);
        }
        x = gp;
    }
}

/// link the larger root under the smaller one with CAS; true if two trees were merged. The root of a tree is its smallest id.
#[inline]
fn union_a(p: &[AtomicU64], a: u64, b: u64) -> bool {
    let (mut a, mut b) = (a, b);
    loop {
        a = find_a(p, a);
        b = find_a(p, b);
        if a == b {
            return false;
        }
        let (hi, lo) = if a > b { (a, b) } else { (b, a) };
        if p[hi as usize].compare_exchange(hi, lo, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            return true;
        }
    }
}

/// edge files split into pieces of at most 64 MiB (whole edges)
fn edge_pieces(files: &[PathBuf]) -> Result<Vec<(PathBuf, u64, u64)>, String> {
    let mut out = Vec::new();
    for f in files {
        let len = fs::metadata(f).map_err(|e| format!("{}: {e}", f.display()))?.len();
        if len % 16 != 0 {
            return Err(format!("{}: size {len} is not a multiple of 16", f.display()));
        }
        let step = 64u64 << 20;
        let mut o = 0;
        while o < len {
            let l = step.min(len - o);
            out.push((f.clone(), o, l));
            o += l;
        }
    }
    Ok(out)
}

fn for_edges<F: Fn(u64, u64) + Sync>(pieces: &[(PathBuf, u64, u64)], f: F) -> Result<(), String> {
    pieces.par_iter().try_for_each(|(p, o, l)| -> Result<(), String> {
        let b = read_range(p, *o, *l as usize)?;
        for c in b.chunks_exact(16) {
            f(u64::from_le_bytes(c[..8].try_into().unwrap()), u64::from_le_bytes(c[8..].try_into().unwrap()));
        }
        Ok(())
    })
}

#[derive(Clone)]
struct GStats {
    rows_in: Vec<u64>,
    chars_in: Vec<u64>,
    kept: Vec<u64>,
    chars_kept: Vec<u64>,
    removed_exact: Vec<u64>,
    exact_any: Vec<u64>,
    in_multi: Vec<u64>,
    removed_by: Vec<Vec<u64>>,
    dup_in: Vec<Vec<u64>>,
    hist_c: Vec<u64>,
    hist_d: Vec<u64>,
    masks: HashMap<u64, u64>,
    top: Vec<(u32, u64, Vec<u64>)>,
}

impl GStats {
    fn new(ns: usize) -> GStats {
        GStats {
            rows_in: vec![0; ns],
            chars_in: vec![0; ns],
            kept: vec![0; ns],
            chars_kept: vec![0; ns],
            removed_exact: vec![0; ns],
            exact_any: vec![0; ns],
            in_multi: vec![0; ns],
            removed_by: vec![vec![0; ns]; ns],
            dup_in: vec![vec![0; ns]; ns],
            hist_c: vec![0; 64],
            hist_d: vec![0; 64],
            masks: HashMap::new(),
            top: Vec::new(),
        }
    }
    fn trim_top(&mut self) {
        self.top.sort_unstable_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)));
        self.top.truncate(50);
    }
    fn merge(mut self, o: GStats) -> GStats {
        let add = |a: &mut Vec<u64>, b: &Vec<u64>| a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
        add(&mut self.rows_in, &o.rows_in);
        add(&mut self.chars_in, &o.chars_in);
        add(&mut self.kept, &o.kept);
        add(&mut self.chars_kept, &o.chars_kept);
        add(&mut self.removed_exact, &o.removed_exact);
        add(&mut self.exact_any, &o.exact_any);
        add(&mut self.in_multi, &o.in_multi);
        add(&mut self.hist_c, &o.hist_c);
        add(&mut self.hist_d, &o.hist_d);
        for (a, b) in self.removed_by.iter_mut().zip(&o.removed_by) {
            add(a, b);
        }
        for (a, b) in self.dup_in.iter_mut().zip(&o.dup_in) {
            add(a, b);
        }
        for (m, c) in o.masks {
            *self.masks.entry(m).or_insert(0) += c;
        }
        self.top.extend(o.top);
        self.trim_top();
        self
    }
}

fn atomics_as_bytes<T>(v: &[T]) -> &[u8] {
    assert!(cfg!(target_endian = "little"));
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn write_file(p: &Path, b: &[u8]) -> Result<(), String> {
    let tmp = tmp_of(p);
    let mut w = BufWriter::with_capacity(16 << 20, File::create(&tmp).map_err(io)?);
    w.write_all(b).map_err(io)?;
    w.flush().map_err(io)?;
    fs::rename(&tmp, p).map_err(io)
}

impl Task for ClusterTask {
    fn id(&self) -> String {
        "cluster".into()
    }
    fn is_done(&self) -> bool {
        self.plan.run.join("cluster").join("stats.json").exists()
    }
    fn run(&self, claim: &Claim) -> Result<String, String> {
        let t0 = Instant::now();
        let pl = &*self.plan;
        let n = pl.total;
        let nw = n.div_ceil(64) as usize;
        let ns = pl.names.len();
        let np = pl.partitions;
        let dir = pl.run.join("cluster");
        fs::create_dir_all(&dir).map_err(io)?;
        let efiles: Vec<PathBuf> =
            (0..np).map(|q| pl.stage_p("bucket", q, ".xedges")).chain((0..np).map(|v| pl.stage_p("verify", v, ".edges"))).collect();
        let pieces = edge_pieces(&efiles)?;
        let edges_read: u64 = pieces.iter().map(|p| p.2 / 16).sum();
        // 1) docs with an edge -> bitmap, rank -> compact ids
        let bits_a: Vec<AtomicU64> = (0..nw).into_par_iter().map(|_| AtomicU64::new(0)).collect();
        for_edges(&pieces, |a, b| {
            bits_a[(a / 64) as usize].fetch_or(1 << (a % 64), Ordering::Relaxed);
            bits_a[(b / 64) as usize].fetch_or(1 << (b % 64), Ordering::Relaxed);
        })?;
        // incremental batch keeping earlier decisions: the clusters of the previous run are loaded (its docs with an
        // edge join this run's union-find, each unioned with its kept doc), instead of verifying old pairs again
        let prev = if pl.frozen() { Some(load_plan(pl.prev.as_ref().unwrap())?) } else { None };
        if let Some(pp) = &prev {
            prev_clusters(pp, |docs, _, _| {
                for &d in docs {
                    bits_a[(d / 64) as usize].fetch_or(1 << (d % 64), Ordering::Relaxed);
                }
            })?;
        }
        let bits: Vec<u64> = bits_a.into_iter().map(|x| x.into_inner()).collect();
        let mut rank = vec![0u64; nw];
        let mut t = 0u64;
        for w in 0..nw {
            rank[w] = t;
            t += bits[w].count_ones() as u64;
        }
        let rnk = |d: u64| -> u64 {
            let w = (d / 64) as usize;
            rank[w] + (bits[w] & ((1u64 << (d % 64)) - 1)).count_ones() as u64
        };
        let t_bits = t0.elapsed().as_secs_f64();
        // 2) union-find over compact ids (lock-free)
        let parent: Vec<AtomicU64> = (0..t).into_par_iter().map(AtomicU64::new).collect();
        let unions = AtomicU64::new(0);
        for_edges(&pieces, |a, b| {
            if union_a(&parent, rnk(a), rnk(b)) {
                unions.fetch_add(1, Ordering::Relaxed);
            }
        })?;
        let flags: Vec<AtomicU8> = (0..t).into_par_iter().map(|_| AtomicU8::new(0)).collect(); // bit0 keep, bit1 exact_dup
        // previous run (frozen batches): kept doc of each earlier doc with an edge; flags bit2 = kept before, bit3 = had an edge
        let prevrep: Vec<AtomicU64> = if prev.is_some() { (0..t).into_par_iter().map(|_| AtomicU64::new(0)).collect() } else { Vec::new() };
        if let Some(pp) = &prev {
            prev_clusters(pp, |docs, reps, fl| {
                for i in 0..docs.len() {
                    let c = rnk(docs[i]);
                    prevrep[c as usize].store(reps[i], Ordering::Relaxed);
                    flags[c as usize].fetch_or(8 | if fl[i] & 1 != 0 { 4 } else { 0 }, Ordering::Relaxed);
                    if reps[i] != docs[i] && union_a(&parent, c, rnk(reps[i])) {
                        unions.fetch_add(1, Ordering::Relaxed);
                    }
                }
            })?;
        }
        (0..np).into_par_iter().try_for_each(|q| -> Result<(), String> {
            for x in rd_u64s(&fs::read(pl.stage_p("bucket", q, ".exact")).map_err(io)?) {
                flags[rnk(x) as usize].fetch_or(2, Ordering::Relaxed);
            }
            Ok(())
        })?;
        (0..t).into_par_iter().for_each(|c| {
            let r = find_a(&parent, c);
            parent[c as usize].store(r, Ordering::Relaxed);
        });
        let t_uf = t0.elapsed().as_secs_f64();
        // 3) lengths (map meta): stats of every doc; lengths of the touched ones
        let lens: Vec<std::sync::atomic::AtomicU32> = (0..t).into_par_iter().map(|_| std::sync::atomic::AtomicU32::new(0)).collect();
        let single = (0..pl.maps.len())
            .into_par_iter()
            .map(|ti| -> Result<GStats, String> {
                let m = pl.maps[ti];
                let s = pl.sources[pl.files[m.fi].src].prio;
                let b = fs::read(pl.map_p(ti, ".meta")).map_err(|e| format!("{}: {e}", pl.map_p(ti, ".meta").display()))?;
                if b.len() as u64 != m.rows * 8 {
                    return Err(format!("{}: size", pl.map_p(ti, ".meta").display()));
                }
                let mut g = GStats::new(ns);
                for (i, c) in b.chunks_exact(8).enumerate() {
                    let d = m.doc0 + i as u64;
                    let l = u32::from_le_bytes(c[..4].try_into().unwrap());
                    g.rows_in[s] += 1;
                    g.chars_in[s] += l as u64;
                    if bits[(d / 64) as usize] >> (d % 64) & 1 == 1 {
                        lens[rnk(d) as usize].store(l, Ordering::Relaxed);
                        if pl.isolate_exact() && c[7] & 128 != 0 {
                            flags[rnk(d) as usize].fetch_or(EXEMPT, Ordering::Relaxed);
                        }
                    } else {
                        g.kept[s] += 1;
                        g.chars_kept[s] += l as u64;
                        g.hist_c[0] += 1;
                        g.hist_d[0] += 1;
                    }
                }
                Ok(g)
            })
            .try_reduce(|| GStats::new(ns), |a, b| Ok(a.merge(b)))?;
        // Select one exact representative before fuzzy verification. Skip exact copies (bit 5)
        // and exempt winners (bit 4) entirely when gathering text. Resolve copies after sim.
        if pl.isolate_exact() {
            (0..np).into_par_iter().try_for_each(|q| -> Result<(), String> {
                let edges = rd_u64s(&fs::read(pl.stage_p("bucket", q, ".xedges")).map_err(io)?);
                let mut copies = Vec::new();
                let mut i = 0;
                while i < edges.len() {
                    let root = edges[i];
                    let mut j = i + 2;
                    while j < edges.len() && edges[j] == root {
                        j += 2;
                    }
                    let group = || std::iter::once(root).chain(edges[i + 1..j].iter().step_by(2).copied());
                    let winner = if pl.options.marin || pl.options.wide() {
                        root
                    } else {
                        group().min_by_key(|&d| (pl.prio_of(d), std::cmp::Reverse(lens[rnk(d) as usize].load(Ordering::Relaxed)), d)).unwrap()
                    };
                    // A longer exempt copy can win the default exact rule. Compare only a
                    // non-exempt copy and transfer its label if it survives (bit 6).
                    let winner = if winner != root && flags[rnk(winner) as usize].load(Ordering::Relaxed) & EXEMPT != 0 {
                        let proxy = group().find(|&d| flags[rnk(d) as usize].load(Ordering::Relaxed) & EXEMPT == 0);
                        if proxy.is_some() {
                            flags[rnk(winner) as usize].fetch_or(PREFERRED_COPY, Ordering::Relaxed);
                        }
                        proxy.unwrap_or(winner)
                    } else {
                        winner
                    };
                    for d in group().filter(|&d| d != winner) {
                        flags[rnk(d) as usize].fetch_or(EXACT_COPY, Ordering::Relaxed);
                        copies.extend([rnk(d), d, rnk(winner)]);
                    }
                    i = j;
                }
                write_file(&pl.stage_p("cluster", q, ".copies"), u64s_bytes(&copies))
            })?;
        }
        let t_meta = t0.elapsed().as_secs_f64();
        // 4) members (root, doc) sorted -> clusters
        let mut members: Vec<(u64, u64)> = (0..nw)
            .into_par_iter()
            .flat_map_iter(|w| {
                let mut x = bits[w];
                let mut c = rank[w];
                let parent = &parent;
                std::iter::from_fn(move || {
                    if x == 0 {
                        return None;
                    }
                    let d = w as u64 * 64 + x.trailing_zeros() as u64;
                    x &= x - 1;
                    let r = parent[c as usize].load(Ordering::Relaxed);
                    c += 1;
                    Some((r, d))
                })
            })
            .collect();
        members.par_sort_unstable();
        let csize: Vec<std::sync::atomic::AtomicU32> = (0..t).into_par_iter().map(|_| std::sync::atomic::AtomicU32::new(0)).collect();
        // chunks at cluster boundaries
        let nch = (rayon::current_num_threads() * 16).max(1);
        let mut bounds = vec![0usize];
        for k in 1..nch {
            let mut i = members.len() * k / nch;
            if i <= *bounds.last().unwrap() {
                continue;
            }
            while i < members.len() && members[i].0 == members[i - 1].0 {
                i += 1;
            }
            if i < members.len() && i > *bounds.last().unwrap() {
                bounds.push(i);
            }
        }
        bounds.push(members.len());
        let src_of = |d: u64| pl.prio_of(d);
        let groups = bounds
            .par_windows(2)
            .map(|w| {
                let mut g = GStats::new(ns);
                let ms = &members[w[0]..w[1]];
                let mut i = 0;
                while i < ms.len() {
                    let mut j = i + 1;
                    while j < ms.len() && ms[j].0 == ms[i].0 {
                        j += 1;
                    }
                    let grp = &ms[i..j];
                    let sz = grp.len() as u32;
                    // frozen batch, cluster with earlier docs: earlier docs keep their labels (kept before = kept), new
                    // docs are removed in favour of the best earlier kept doc. Otherwise: the keep rule.
                    let mut frozen = !prevrep.is_empty() && grp[0].1 < pl.new0;
                    let was_kept = |d: u64| {
                        let fl = flags[rnk(d) as usize].load(Ordering::Relaxed);
                        fl & 8 == 0 || fl & 4 != 0
                    };
                    let excluded = |d: u64| flags[rnk(d) as usize].load(Ordering::Relaxed) & SKIP_VERIFY;
                    let key = |d: u64| {
                        let len = if pl.options.exact_key == ExactKey::Id { 0 } else { lens[rnk(d) as usize].load(Ordering::Relaxed) };
                        (excluded(d), src_of(d), std::cmp::Reverse(len), d)
                    };
                    let active = if pl.isolate_exact() { grp.iter().filter(|x| excluded(x.1) == 0).count() as u32 } else { sz };
                    let mut best = u64::MAX;
                    if frozen {
                        for &(_, d) in grp.iter().take_while(|x| x.1 < pl.new0) {
                            if was_kept(d) && (best == u64::MAX || key(d) < key(best)) {
                                best = d;
                            }
                        }
                        frozen = best != u64::MAX; // (always: every earlier cluster had a kept doc)
                    }
                    let (mut seen, mut twice) = (0u64, 0u64);
                    for &(_, d) in grp {
                        if !frozen && (best == u64::MAX || key(d) < key(best)) {
                            best = d;
                        }
                        let bit = 1u64 << src_of(d);
                        if seen & bit != 0 {
                            twice |= bit;
                        }
                        seen |= bit;
                    }
                    // (kept, kept doc of its cluster) per member
                    let decide = |d: u64| -> (bool, u64) {
                        if !frozen {
                            (d == best, best)
                        } else if d >= pl.new0 {
                            (false, best)
                        } else if was_kept(d) {
                            (true, d)
                        } else {
                            (false, prevrep[rnk(d) as usize].load(Ordering::Relaxed))
                        }
                    };
                    let mut comp = vec![0u64; ns];
                    for &(_, d) in grp {
                        let c = rnk(d) as usize;
                        let s = src_of(d);
                        comp[s] += 1;
                        csize[c].store(active, Ordering::Relaxed);
                        let (kd, r) = decide(d);
                        parent[c].store(r, Ordering::Relaxed); // parent becomes the rep array (doc ids)
                        let fl = flags[c].load(Ordering::Relaxed) & (3 | SKIP_VERIFY | PREFERRED_COPY);
                        flags[c].store(fl | kd as u8, Ordering::Relaxed);
                        if fl & 2 != 0 {
                            g.exact_any[s] += 1;
                        }
                        if kd {
                            g.kept[s] += 1;
                            g.chars_kept[s] += lens[c].load(Ordering::Relaxed) as u64;
                        } else {
                            g.removed_by[src_of(r)][s] += 1;
                            if fl & 2 != 0 {
                                g.removed_exact[s] += 1;
                            }
                        }
                        g.in_multi[s] += 1;
                        let mut o = seen;
                        while o != 0 {
                            let jj = o.trailing_zeros() as usize;
                            o &= o - 1;
                            if jj == s {
                                if twice >> s & 1 == 1 {
                                    g.dup_in[s][s] += 1;
                                }
                            } else {
                                g.dup_in[s][jj] += 1;
                            }
                        }
                    }
                    g.hist_c[hist_bucket(sz as u64)] += 1;
                    g.hist_d[hist_bucket(sz as u64)] += sz as u64;
                    *g.masks.entry(seen).or_insert(0) += 1;
                    g.top.push((sz, best, comp));
                    if g.top.len() > 500 {
                        g.trim_top();
                    }
                    i = j;
                }
                g.trim_top();
                g
            })
            .reduce(|| GStats::new(ns), |a, b| a.merge(b));
        drop(members);
        let g = single.merge(groups);
        let t_keep = t0.elapsed().as_secs_f64();
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        write_file(&dir.join("touched.bits"), u64s_bytes(&bits))?;
        write_file(&dir.join("touched.rank"), u64s_bytes(&rank))?;
        write_file(&dir.join("rep.u64"), atomics_as_bytes(&parent))?;
        write_file(&dir.join("csize.u32"), atomics_as_bytes(&csize))?;
        write_file(&dir.join("flags.u8"), atomics_as_bytes(&flags))?;
        let names: Vec<String> = pl.names.clone();
        let mask_name = |m: u64| -> String { (0..ns).filter(|j| m >> j & 1 == 1).map(|j| names[j].clone()).collect::<Vec<_>>().join("+") };
        let locate = |d: u64| -> Value {
            let fi = pl.files.partition_point(|f| f.doc0 <= d) - 1;
            let mut fi = fi;
            while pl.files[fi].rows == 0 || d >= pl.files[fi].doc0 + pl.files[fi].rows {
                fi -= 1;
            }
            let f = &pl.files[fi];
            json!({"source": names[pl.sources[f.src].prio], "file": f.path, "row": d - f.doc0})
        };
        let kept_all: u64 = g.kept.iter().sum();
        let per_src: Vec<Value> = (0..ns)
            .map(|s| {
                json!({"source": names[s], "input": g.rows_in[s], "kept": g.kept[s], "removed": g.rows_in[s] - g.kept[s],
                    "removed_pct": if g.rows_in[s] > 0 { 100.0 * (g.rows_in[s] - g.kept[s]) as f64 / g.rows_in[s] as f64 } else { 0.0 },
                    "removed_with_exact_copy": g.removed_exact[s], "has_exact_copy": g.exact_any[s], "in_multi_clusters": g.in_multi[s],
                    "chars_in": g.chars_in[s], "chars_kept": g.chars_kept[s]})
            })
            .collect();
        let mut masks: Vec<(u64, u64)> = g.masks.iter().map(|(a, b)| (*a, *b)).collect();
        masks.sort_unstable();
        let nh = g.hist_c.iter().rposition(|&x| x > 0).map(|x| x + 1).unwrap_or(0);
        // v2-equivalent edge count: exact star edges + verified edges counted once per band bucket
        let rd = |p: PathBuf| -> Result<Value, String> { serde_json::from_str(&fs::read_to_string(&p).map_err(io)?).map_err(io) };
        let mut edges = 0u64;
        for q in 0..np {
            edges += rd(pl.stage_p("bucket", q, ".json"))?["exact_edges"].as_u64().unwrap();
            edges += rd(pl.stage_p("verify", q, ".json"))?["edges"].as_u64().unwrap();
        }
        let st = json!({
            "docs": n, "edges": edges, "edges_read": edges_read, "touched": t, "unions": unions.load(Ordering::Relaxed),
            "clusters": g.hist_c.iter().sum::<u64>(),
            "kept": kept_all, "removed": n - kept_all,
            "min_sim": pl.min_sim, "min_eq": pl.min_eq, "sig_bits": pl.sig_bits,
            "sources": per_src,
            "removed_by": {"doc": "[keeper source][removed source] = number of removed docs (the kept doc of their cluster is from keeper source)",
                           "names": names, "matrix": g.removed_by},
            "dup_in": {"doc": "[i][j] = number of source i docs whose cluster contains a source j doc (for i==j: another source i doc)",
                       "names": names, "matrix": g.dup_in},
            "multi_cluster_sources": masks.iter().map(|(m, c)| json!([mask_name(*m), c])).collect::<Vec<_>>(),
            "cluster_size_hist": (0..nh).map(|b| json!({"size": bucket_label(b), "clusters": g.hist_c[b], "docs": g.hist_d[b]})).collect::<Vec<_>>(),
            "top_clusters": g.top.iter().map(|t| json!({"size": t.0, "cluster_id": t.1, "rep": locate(t.1),
                "by_source": names.iter().zip(&t.2).filter(|x| *x.1 > 0).map(|(a, b)| json!([a, b])).collect::<Vec<_>>()})).collect::<Vec<_>>(),
            "memory_bytes": {"bitmap_rank": 16 * nw, "per_touched_doc": 33, "touched_total": 33 * t},
            "seconds": {"bitmap": t_bits, "union_find": t_uf - t_bits, "meta": t_meta - t_uf, "keep_stats": t_keep - t_meta, "total": t0.elapsed().as_secs_f64()},
            "host": queue::hostname(),
        });
        write_atomic(&dir.join("stats.json"), serde_json::to_string_pretty(&st).unwrap().as_bytes())?;
        Ok(format!("{n} docs, {t} with an edge, {edges_read} edges read, {} unions, kept {kept_all}", unions.load(Ordering::Relaxed)))
    }
}

/// Clusters of a previous (complete) run, in doc-range chunks: f(docs with an edge, their kept doc, their flags)
fn prev_clusters<F: Fn(&[u64], &[u64], &[u8]) + Sync>(prev: &Plan, f: F) -> Result<(), String> {
    let n = prev.total;
    let step = 1u64 << 26;
    let cd = prev.run.join("cluster");
    (0..n.div_ceil(step)).into_par_iter().try_for_each(|i| -> Result<(), String> {
        let (a, b) = (i * step, ((i + 1) * step).min(n));
        let (c0, docs) = touched_in(prev, a, b)?;
        let k = docs.len();
        if k > 0 {
            let reps = rd_u64s(&read_range(&cd.join("rep.u64"), c0 * 8, k * 8)?);
            let fl = read_range(&cd.join("flags.u8"), c0, k)?;
            f(&docs, &reps, &fl);
        }
        Ok(())
    })
}

/// Docs in [a, b) that have an edge: (compact id of the first, the docs)
fn touched_in(pl: &Plan, a: u64, b: u64) -> Result<(u64, Vec<u64>), String> {
    if a >= b {
        return Ok((0, Vec::new()));
    }
    let cd = pl.run.join("cluster");
    let (w0, w1) = (a / 64, b.div_ceil(64));
    let words = rd_u64s(&read_range(&cd.join("touched.bits"), w0 * 8, ((w1 - w0) * 8) as usize)?);
    let r0 = rd_u64s(&read_range(&cd.join("touched.rank"), w0 * 8, 8)?)[0];
    let c0 = r0 + (words[0] & ((1u64 << (a % 64)) - 1)).count_ones() as u64;
    let mut docs = Vec::new();
    for (k, &w) in words.iter().enumerate() {
        let mut x = w;
        while x != 0 {
            let d = (w0 + k as u64) * 64 + x.trailing_zeros() as u64;
            x &= x - 1;
            if d >= a && d < b {
                docs.push(d);
            }
        }
    }
    Ok((c0, docs))
}

// ---------------------------------------------------------------- text verify: n-grams of the text itself

/// One doc's n-gram hashes for text verify: (class, sampling level s, sorted unique hashes, all divisible by 2^s).
/// other/ko: whitespace-split words of the lowercased text, 3-grams joined by " " (fewer than 3 words: one gram of all
/// of them; Marin cluster_dedup.ngram_hashes); cjk/sea: 5-character windows of the whitespace-collapsed lowercased text.
pub fn text_grams(text: &str, low: &mut String, buf: &mut String) -> (u8, u8, Vec<u32>) {
    py_lower(text, low);
    let cls = class_of(low);
    let fast = MODE.load(Ordering::Relaxed) & MODE_FAST_HASH != 0;
    let hb = |b: &[u8]| if fast { fast_hash(b) } else { b2b32(b) };
    let mut h: Vec<u32> = Vec::new();
    if cls <= 1 {
        let w: Vec<&str> = low.split_whitespace().collect();
        if w.len() < 3 {
            if !w.is_empty() {
                h.push(hb(w.join(" ").as_bytes()));
            }
        } else {
            for g in w.windows(3) {
                buf.clear();
                buf.push_str(g[0]);
                buf.push(' ');
                buf.push_str(g[1]);
                buf.push(' ');
                buf.push_str(g[2]);
                h.push(hb(buf.as_bytes()));
            }
        }
    } else {
        buf.clear();
        for (i, w) in low.split_whitespace().enumerate() {
            if i > 0 {
                buf.push(' ');
            }
            buf.push_str(w);
        }
        if fast {
            let cps: Vec<u32> = buf.chars().map(|c| c as u32).collect();
            if cps.len() < 5 {
                if !cps.is_empty() {
                    h.push(fast_hash(buf.as_bytes()));
                }
            } else {
                h.extend(cps.windows(5).map(cp5_hash));
            }
        } else {
            let cp: Vec<usize> = buf.char_indices().map(|(i, _)| i).chain(std::iter::once(buf.len())).collect();
            let nc = cp.len() - 1;
            if nc < 5 {
                if nc > 0 {
                    h.push(b2b32(buf.as_bytes()));
                }
            } else {
                for i in 0..=nc - 5 {
                    h.push(b2b32(&buf.as_bytes()[cp[i]..cp[i + 5]]));
                }
            }
        }
    }
    h.sort_unstable();
    h.dedup();
    let mut s = 0u8;
    while h.len() > TEXT_CAP {
        s += 1;
        let m = (1u32 << s) - 1;
        h.retain(|&x| x & m == 0);
    }
    (cls, s, h)
}

/// containment of a in b (both sorted unique, sampled at levels sa / sb): compared at the coarser level
pub fn text_cont(a: &[u32], sa: u8, b: &[u32], sb: u8) -> f32 {
    let m = (1u32 << sa.max(sb)) - 1;
    let (mut i, mut j, mut na, mut hit) = (0usize, 0usize, 0u32, 0u32);
    while i < a.len() {
        let x = a[i];
        i += 1;
        if x & m != 0 {
            continue;
        }
        na += 1;
        while j < b.len() && b[j] < x {
            j += 1;
        }
        if j < b.len() && b[j] == x {
            hit += 1;
        }
    }
    if na == 0 {
        0.0
    } else {
        hit as f32 / na as f32
    }
}

/// text grams of `docs` (sorted, all in map task t) read from the input file: one record each,
/// doc u64, class u8, level u8, 0 u16, count u32, count x hash u32
fn read_text_grams(pl: &Plan, t: usize, docs: &[u64]) -> Result<(Vec<Vec<u8>>, u64), String> {
    // files of a grouped task in parallel (each also reads its row groups in parallel)
    let res: Vec<(Vec<Vec<u8>>, u64)> = pl
        .segs(t)
        .into_par_iter()
        .map(|(fi, g0, g1, doc0)| -> Result<(Vec<Vec<u8>>, u64), String> {
            let end = doc0 + pl.files[fi].rg_rows[g0..g1].iter().sum::<u64>();
            let (a, b) = (docs.partition_point(|&d| d < doc0), docs.partition_point(|&d| d < end));
            if a == b {
                return Ok((Vec::new(), 0));
            }
            read_text_grams_seg(pl, fi, g0, g1, doc0, &docs[a..b])
        })
        .collect::<Result<_, _>>()?;
    let bytes = res.iter().map(|r| r.1).sum();
    Ok((res.into_iter().flat_map(|r| r.0).collect(), bytes))
}

/// text n-grams of the given docs (sorted) of row groups [g0, g1) of file fi, whose first row group starts at doc0
fn read_text_grams_seg(pl: &Plan, fi: usize, g0: usize, g1: usize, doc0: u64, docs: &[u64]) -> Result<(Vec<Vec<u8>>, u64), String> {
    let f = &pl.files[fi];
    let col = &pl.sources[f.src].text_col;
    let enc = |d: u64, tx: Option<&str>, low: &mut String, buf: &mut String| -> Vec<u8> {
        let raw = tx.unwrap_or_default();
        let view = marin::compact(raw, pl.options.max_ws_run);
        if pl.options.solver() {
            return marin::encode(pl, d, raw, &view);
        }
        let (c, s, h) = text_grams(&view, low, buf);
        let mut o = Vec::with_capacity(16 + h.len() * 4);
        o.extend_from_slice(&d.to_le_bytes());
        o.extend_from_slice(&[c, s, 0, 0]);
        o.extend_from_slice(&(h.len() as u32).to_le_bytes());
        for x in h {
            o.extend_from_slice(&x.to_le_bytes());
        }
        o
    };
    if docs.is_empty() {
        return Ok((Vec::new(), 0));
    }
    if is_jsonl(&f.path) {
        let mut rd = open_lines(&f.path)?;
        let (mut line, mut low, mut buf) = (Vec::new(), String::new(), String::new());
        let mut out = Vec::with_capacity(docs.len());
        let (mut l, mut k, mut bytes) = (0u64, 0usize, 0u64);
        while k < docs.len() {
            if !next_line(&mut *rd, &mut line, &f.path)? {
                return Err(format!("{}: ended before doc {}", f.path, docs[k]));
            }
            bytes += line.len() as u64;
            if doc0 + l == docs[k] {
                let tx = json_field(&line, col, &f.path)?;
                out.push(enc(docs[k], tx.as_deref(), &mut low, &mut buf));
                k += 1;
            }
            l += 1;
        }
        return Ok((out, bytes));
    }
    let file = File::open(&f.path).map_err(io)?;
    let meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new()).map_err(io)?;
    let ci = meta.schema().index_of(col).map_err(io)?;
    let mask = ProjectionMask::roots(meta.metadata().file_metadata().schema_descr(), [ci]);
    let res: Vec<(Vec<Vec<u8>>, u64)> = (g0..g1)
        .into_par_iter()
        .map(|g| -> Result<(Vec<Vec<u8>>, u64), String> {
            let s0 = doc0 + f.rg_rows[g0..g].iter().sum::<u64>();
            let s1 = s0 + f.rg_rows[g];
            let (a, b) = (docs.partition_point(|&d| d < s0), docs.partition_point(|&d| d < s1));
            if a == b {
                return Ok((Vec::new(), 0));
            }
            let fh = File::open(&f.path).map_err(io)?;
            let rd = ParquetRecordBatchReaderBuilder::new_with_metadata(fh, meta.clone())
                .with_row_groups(vec![g])
                .with_projection(mask.clone())
                .with_batch_size(2048)
                .build()
                .map_err(io)?;
            let (mut low, mut buf) = (String::new(), String::new());
            let mut out = Vec::with_capacity(b - a);
            let (mut row, mut k, mut bytes) = (s0, a, 0u64);
            for bt in rd {
                let bt = bt.map_err(io)?;
                let arr = text_array(bt.column(0))?;
                let tx = texts(&arr);
                for i in 0..bt.num_rows() {
                    if k < b && docs[k] == row {
                        let x = tx.get(i);
                        bytes += x.map_or(0, |x| x.len() as u64);
                        out.push(enc(row, x, &mut low, &mut buf));
                        k += 1;
                    }
                    row += 1;
                }
                if k == b {
                    break;
                }
            }
            if k != b {
                return Err(format!("{} rg {g}: found {} of {} docs", f.path, k - a, b - a));
            }
            Ok((out, bytes))
        })
        .collect::<Result<_, _>>()?;
    if let Ok(fh) = File::open(&f.path) {
        use std::os::unix::io::AsRawFd;
        unsafe {
            libc::posix_fadvise(fh.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }
    let bytes = res.iter().map(|r| r.1).sum();
    Ok((res.into_iter().flat_map(|r| r.0).collect(), bytes))
}

/// &[u8] -> &[u32] (little-endian host, 4-byte aligned: checked)
fn bytemuck_u32(b: &[u8]) -> &[u32] {
    assert!(cfg!(target_endian = "little"));
    let (pre, mid, post) = unsafe { b.align_to::<u32>() };
    assert!(pre.is_empty() && post.is_empty(), "unaligned text-grams buffer");
    mid
}

/// a parsed text-grams record
struct Tg<'a> {
    cls: u8,
    s: u8,
    h: &'a [u32],
}

fn parse_tg(b: &[u8], out: &mut Vec<(u64, u8, u8, usize, usize)>) -> Result<(), String> {
    let mut o = 0;
    while o < b.len() {
        if o + 16 > b.len() {
            return Err("truncated text-grams record".into());
        }
        let d = u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let n = u32::from_le_bytes(b[o + 12..o + 16].try_into().unwrap()) as usize;
        out.push((d, b[o + 8], b[o + 9], o + 16, n));
        o += 16 + n * 4;
    }
    if o != b.len() {
        return Err("truncated text-grams record".into());
    }
    Ok(())
}

// ---------------------------------------------------------------- simgather / sim / simmerge (similarity to the kept doc)

pub struct SimGatherTask {
    plan: Arc<Plan>,
    t: usize,
}

impl Task for SimGatherTask {
    fn id(&self) -> String {
        self.plan.map_id(self.t)
    }
    fn is_done(&self) -> bool {
        self.plan.task_p("simg", self.t, ".json").exists()
    }
    fn run(&self, claim: &Claim) -> Result<String, String> {
        let t0 = Instant::now();
        let pl = &*self.plan;
        let np = pl.partitions;
        fs::create_dir_all(pl.run.join("simg")).map_err(io)?;
        let m = pl.maps[self.t];
        let (c0, docs) = touched_in(pl, m.doc0, m.doc0 + m.rows)?;
        let k = docs.len();
        let reps = rd_u64s(&read_range(&pl.run.join("cluster").join("rep.u64"), c0 * 8, k * 8)?);
        let csz = read_range(&pl.run.join("cluster").join("csize.u32"), c0 * 4, k * 4)?;
        let flags = if pl.isolate_exact() { read_range(&pl.run.join("cluster/flags.u8"), c0, k)? } else { Vec::new() };
        let active: Vec<usize> = (0..k).filter(|&i| flags.is_empty() || flags[i] & SKIP_VERIFY == 0).collect();
        let selected: Vec<u64> = active.iter().map(|&i| docs[i]).collect();
        let (recs, read) = if pl.options.solver() { (Vec::new(), 0) } else { read_sig_recs(pl, self.t, &selected, true)? };
        let rb = 12 + pl.sigb();
        let (tg, text_read) = if pl.text_verify { read_text_grams(pl, self.t, &selected)? } else { (Vec::new(), 0) };
        let separate_text = pl.text_verify && !pl.options.solver();
        let mut tparts: Vec<Vec<u8>> = vec![Vec::new(); if separate_text { np } else { 0 }];
        let mut parts: Vec<Vec<u8>> = vec![Vec::new(); np];
        // a cluster goes to partition hash(kept doc); a cluster of >= BIG_CLUSTER docs is spread by hash(doc) and its
        // kept doc is sent to every partition, so no partition has to hold a giant cluster
        for (ix, &i) in active.iter().enumerate() {
            if pl.options.solver() {
                let size = u32::from_le_bytes(csz[i * 4..i * 4 + 4].try_into().unwrap());
                marin::route(pl, &mut parts, reps[i], size, c0 + i as u64, &tg[ix]);
                continue;
            }
            let big = u32::from_le_bytes(csz[i * 4..i * 4 + 4].try_into().unwrap()) as usize >= BIG_CLUSTER;
            let targets: Vec<usize> = if !big {
                vec![pl.part_of_doc(reps[i])]
            } else if reps[i] == docs[i] {
                (0..np).collect()
            } else {
                vec![pl.part_of_doc(docs[i])]
            };
            for q in targets {
                let o = &mut parts[q];
                o.extend_from_slice(&docs[i].to_le_bytes());
                o.extend_from_slice(&(c0 + i as u64).to_le_bytes());
                o.extend_from_slice(&reps[i].to_le_bytes());
                o.extend_from_slice(&recs[ix * rb..(ix + 1) * rb]);
                if separate_text {
                    tparts[q].extend_from_slice(&tg[ix]);
                }
            }
        }
        drop(tg);
        let p = pl.task_p("simg", self.t, ".bin");
        let mut out_bytes = pf_write_parts(&tmp_of(&p), SIMG_MAGIC, &parts)?;
        let pt = pl.task_p("simg", self.t, ".txt.bin");
        if separate_text {
            out_bytes += pf_write_parts(&tmp_of(&pt), SIMT_MAGIC, &tparts)?;
        }
        let secs = t0.elapsed().as_secs_f64();
        let st = json!({"task": self.id(), "docs": selected.len(), "touched": k, "sig_bytes_read": read, "text_bytes_read": text_read, "out_bytes": out_bytes, "seconds": secs, "host": queue::hostname()});
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        if separate_text {
            fs::rename(tmp_of(&pt), &pt).map_err(io)?;
        }
        fs::rename(tmp_of(&p), &p).map_err(io)?;
        write_atomic(&pl.task_p("simg", self.t, ".json"), serde_json::to_string(&st).unwrap().as_bytes())?;
        Ok(format!("{k} docs, {secs:.1}s"))
    }
}

pub struct SimTask {
    plan: Arc<Plan>,
    q: usize,
}

impl Task for SimTask {
    fn id(&self) -> String {
        format!("p{:05}", self.q)
    }
    fn is_done(&self) -> bool {
        self.plan.stage_p("sim", self.q, ".json").exists()
    }
    fn run(&self, claim: &Claim) -> Result<String, String> {
        let t0 = Instant::now();
        let pl = &*self.plan;
        let np = pl.partitions;
        fs::create_dir_all(pl.run.join("sim")).map_err(io)?;
        let parts: Vec<Vec<u8>> =
            (0..pl.maps.len()).into_par_iter().map(|t| pf_part(&pl.task_p("simg", t, ".bin"), SIMG_MAGIC, np, self.q)).collect::<Result<_, _>>()?;
        if pl.options.solver() {
            return marin::solve_partition(pl, self.q, &parts, claim, t0);
        }
        let sb = pl.sigb();
        let rb = 24 + 12 + sb;
        let recs: Vec<&[u8]> = parts.iter().flat_map(|p| p.chunks_exact(rb)).collect();
        let u = |r: &[u8], o: usize| u64::from_le_bytes(r[o..o + 8].try_into().unwrap());
        let mut ord: Vec<(u64, u64, u32)> = recs.iter().enumerate().map(|(i, r)| (u(r, 16), u(r, 0), i as u32)).collect();
        ord.par_sort_unstable();
        if pl.rep_verify {
            let tparts: Vec<Vec<u8>> = if pl.text_verify {
                (0..pl.maps.len()).into_par_iter().map(|t| pf_part(&pl.task_p("simg", t, ".txt.bin"), SIMT_MAGIC, np, self.q)).collect::<Result<_, _>>()?
            } else {
                Vec::new()
            };
            let mut tg: Vec<Tg> = Vec::new();
            if pl.text_verify {
                tg.reserve(recs.len());
                for b in &tparts {
                    let mut ix = Vec::new();
                    parse_tg(b, &mut ix)?;
                    for (d, cls, s, o, n) in ix {
                        let r = recs.get(tg.len()).ok_or("more text-grams records than signature records")?;
                        if u64::from_le_bytes(r[0..8].try_into().unwrap()) != d {
                            return Err(format!("sim partition {}: text-grams record for doc {d} out of step", self.q));
                        }
                        let h: &[u32] = bytemuck_u32(&b[o..o + n * 4]);
                        tg.push(Tg { cls, s, h });
                    }
                }
                if tg.len() != recs.len() {
                    return Err(format!("sim partition {}: {} text-grams records for {} docs", self.q, tg.len(), recs.len()));
                }
            }
            return self.rep_verify(claim, t0, &recs, &ord, &tg);
        }
        let mut out: Vec<u8> = Vec::new();
        let mut hist = [0u64; 11];
        let mut i = 0;
        while i < ord.len() {
            let mut j = i + 1;
            while j < ord.len() && ord[j].0 == ord[i].0 {
                j += 1;
            }
            let rep = ord[i].0;
            let Some(kr) = ord[i..j].iter().find(|x| x.1 == rep) else {
                return Err(format!("sim partition {}: kept doc {rep} missing", self.q));
            };
            let kr = recs[kr.2 as usize];
            let (kx, kn) = (u(kr, 24), nw_count(u32::from_le_bytes(kr[32..36].try_into().unwrap())));
            for x in &ord[i..j] {
                if x.1 == rep {
                    continue;
                }
                let r = recs[x.2 as usize];
                let (ex, nwd) = (u(r, 24), nw_count(u32::from_le_bytes(r[32..36].try_into().unwrap())));
                let v = if nwd as usize >= NGRAM && kn as usize >= NGRAM {
                    sim_of(eq_sig(&r[36..36 + sb], &kr[36..36 + sb], pl.sig_bits), pl.sig_bits)
                } else if ex == kx {
                    1.0
                } else {
                    0.0
                };
                let h = half::f16::from_f32(v);
                let sv = h.to_f32();
                hist[if sv >= 1.0 { 10 } else { (sv * 10.0) as usize }] += 1;
                out.extend_from_slice(&u(r, 8).to_le_bytes());
                out.extend_from_slice(&h.to_bits().to_le_bytes());
            }
            i = j;
        }
        let p = pl.stage_p("sim", self.q, ".bin");
        fs::write(tmp_of(&p), &out).map_err(io)?;
        let secs = t0.elapsed().as_secs_f64();
        let st = json!({"partition": self.q, "docs": recs.len(), "removed": out.len() / 10, "hist": hist.to_vec(), "seconds": secs, "host": queue::hostname()});
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        fs::rename(tmp_of(&p), &p).map_err(io)?;
        write_atomic(&pl.stage_p("sim", self.q, ".json"), serde_json::to_string(&st).unwrap().as_bytes())?;
        Ok(format!("{} docs, {} removed, {secs:.1}s", recs.len(), out.len() / 10))
    }
}

/// above this many representatives a member is compared only with those sharing a band key (and the kept doc)
const REP_SCAN: usize = 1024;

/// rep-verify: a cluster with more members than this is re-decided block-parallel (RvCtx::big); smaller ones one by one
/// as before. TIERDATA_BIG_GROUP overrides it (tests).
/// buckets with more docs than this are skipped by verify (env TIERDATA_VERIFY_MAX, default 0 = verify every bucket)
fn verify_max() -> usize {
    std::env::var("TIERDATA_VERIFY_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// buckets with more docs than this are verified with each round in parallel (env TIERDATA_VERIFY_BIG, default 4096)
fn verify_big() -> usize {
    std::env::var("TIERDATA_VERIFY_BIG").ok().and_then(|v| v.parse().ok()).unwrap_or(4096)
}

fn big_group() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| std::env::var("TIERDATA_BIG_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(4096))
}
fn big_block() -> usize {
    (big_group() / 4).max(1)
}

/// rep-verify candidate handling (TIERDATA_RV): 0 = every candidate, best similarity; 1 = candidates in order of
/// signature similarity, first one that passes (same keep/remove decisions); 2 = 1 and no text comparison for a pair of
/// comparable size whose signatures disagree far beyond the threshold (RV_PRE_J)
fn rv_mode() -> u8 {
    static V: OnceLock<u8> = OnceLock::new();
    *V.get_or_init(|| std::env::var("TIERDATA_RV").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}
const RV_PRE_J: f32 = 0.15;

/// order (and with mode 2 thin out) the candidates of member m: exact equal first, then by signature similarity
fn rv_order(pl: &Plan, recs: &[&[u8]], m: u32, cands: &mut Vec<u32>, tmp: &mut Vec<(f32, u32)>) {
    let mode = rv_mode();
    if mode == 0 {
        return;
    }
    let sb = pl.sigb();
    let r = recs[m as usize];
    let u = |r: &[u8], o: usize| u64::from_le_bytes(r[o..o + 8].try_into().unwrap());
    let nwf = |r: &[u8]| nw_count(u32::from_le_bytes(r[32..36].try_into().unwrap())) as f32;
    let (ex, n) = (u(r, 24), nwf(r));
    tmp.clear();
    for &c in cands.iter() {
        let rr = recs[c as usize];
        if !pl.options.wide() && u(rr, 24) == ex {
            tmp.push((2.0, c));
            continue;
        }
        let j = sim_of(eq_sig(&r[36..36 + sb], &rr[36..36 + sb], pl.sig_bits), pl.sig_bits);
        let rn = nwf(rr);
        if mode >= 2 && j < RV_PRE_J && n >= NGRAM as f32 && rn >= NGRAM as f32 && n <= 2.0 * rn && rn <= 2.0 * n {
            continue;
        }
        tmp.push((j, c));
    }
    tmp.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    cands.clear();
    cands.extend(tmp.iter().map(|x| x.1));
}

/// representatives of one cluster, with a band-key index once there are more than `scan`
#[derive(Default)]
struct RepSet {
    list: Vec<u32>,
    map: HashMap<u64, Vec<u32>>,
}

impl RepSet {
    fn build(cx: &RvCtx, list: Vec<u32>) -> RepSet {
        let mut s = RepSet { list, map: HashMap::new() };
        if s.list.len() > cx.scan {
            for &x in &s.list {
                for k in cx.keys(x) {
                    s.map.entry(k).or_default().push(x);
                }
            }
        }
        s
    }
    fn push(&mut self, cx: &RvCtx, m: u32, keys: &[u64]) {
        self.list.push(m);
        if self.list.len() == cx.scan + 1 {
            for &x in &self.list {
                for k in cx.keys(x) {
                    self.map.entry(k).or_default().push(x);
                }
            }
        } else if self.list.len() > cx.scan + 1 {
            for &k in keys {
                self.map.entry(k).or_default().push(m);
            }
        }
    }
    fn cands(&self, cx: &RvCtx, keys: &[u64], out: &mut Vec<u32>) {
        if self.list.len() <= cx.scan {
            out.extend_from_slice(&self.list);
        } else {
            for k in keys {
                if let Some(v) = self.map.get(k) {
                    out.extend_from_slice(v);
                }
            }
        }
    }
}

/// rep-verify of one large cluster (kept doc `kr`)
struct RvCtx<'a, 'b> {
    pl: &'a Plan,
    recs: &'a [&'b [u8]],
    tg: &'a [Tg<'b>],
    scan: usize,
    kr: u32,
    compared: AtomicU64,
    redirected: AtomicU64,
    orphans: AtomicU64,
}

impl RvCtx<'_, '_> {
    fn keys(&self, m: u32) -> Vec<u64> {
        band_keys(&self.recs[m as usize][36..36 + self.pl.sigb()], self.pl.sig_bits)
    }
    /// is member m a duplicate of representative c (same rules as the one-by-one loop); its similarity
    fn cmp(&self, m: u32, c: u32) -> Option<f32> {
        let pl = self.pl;
        let (r, rr) = (self.recs[m as usize], self.recs[c as usize]);
        let u = |r: &[u8], o: usize| u64::from_le_bytes(r[o..o + 8].try_into().unwrap());
        let nwf = |r: &[u8]| u32::from_le_bytes(r[32..36].try_into().unwrap());
        let (ex, n) = (u(r, 24), nw_count(nwf(r)));
        let (rex, rn) = (u(rr, 24), nw_count(nwf(rr)));
        let sb = pl.sigb();
        if !pl.options.wide() && ex == rex {
            Some(1.0f32)
        } else if pl.text_verify {
            let (a, b) = (&self.tg[m as usize], &self.tg[c as usize]);
            let thr = pl.text_cont_c[a.cls as usize].max(pl.text_cont_c[b.cls as usize]) as f32;
            let x = text_cont(a.h, a.s, b.h, b.s);
            (x >= thr).then_some(x)
        } else if n as usize >= NGRAM && rn as usize >= NGRAM {
            let (min_eq, min_cont) = pl.pair_thr(nwf(r), nwf(rr));
            let eq = eq_sig(&r[36..36 + sb], &rr[36..36 + sb], pl.sig_bits);
            let j = sim_of(eq, pl.sig_bits);
            (eq >= min_eq || min_cont > 0.0 && cont_in(j as f64, n, rn) >= min_cont).then_some(j)
        } else {
            None
        }
    }
    /// members in order against the kept doc, `base` and the members that became representatives before them.
    /// None = new representative, Some((sim, representative))
    fn greedy(&self, base: &RepSet, mem: &[u32]) -> Vec<Option<(f32, u32)>> {
        let mut local = RepSet::default();
        let mut out = Vec::with_capacity(mem.len());
        let mut c: Vec<u32> = Vec::new();
        let mut tmp: Vec<(f32, u32)> = Vec::new();
        let mut n = 0u64;
        for &m in mem {
            let ks = self.keys(m);
            c.clear();
            c.push(self.kr);
            base.cands(self, &ks, &mut c);
            local.cands(self, &ks, &mut c);
            c.sort_unstable();
            c.dedup();
            rv_order(self.pl, self.recs, m, &mut c, &mut tmp);
            let mut best: Option<(f32, u32)> = None;
            for &x in &c {
                n += 1;
                if let Some(v) = self.cmp(m, x) {
                    if best.is_none_or(|b| v > b.0) {
                        best = Some((v, x));
                    }
                    if rv_mode() >= 1 {
                        break;
                    }
                }
            }
            if best.is_none() {
                local.push(self, m, &ks);
            }
            out.push(best);
        }
        self.compared.fetch_add(n, Ordering::Relaxed);
        out
    }
    /// the greedy pass over mostly distinct members, with the costly comparisons done up front in parallel: every member
    /// against the kept doc, the candidates of `base` and the earlier members sharing a band key; then one cheap pass in
    /// order decides (a member is removed if one of its passing candidates stayed a representative). Same decisions as
    /// greedy() with band-key candidates throughout.
    fn spec(&self, base: &RepSet, mem: &[u32]) -> Vec<Option<(f32, u32)>> {
        let keys: Vec<Vec<u64>> = mem.par_iter().map(|&m| self.keys(m)).collect();
        let mut idx: HashMap<u64, Vec<u32>> = HashMap::new(); // band key -> positions in mem, ascending
        for (i, ks) in keys.iter().enumerate() {
            for &k in ks {
                idx.entry(k).or_default().push(i as u32);
            }
        }
        // per member: passing candidates (similarity, base doc or position in mem (tagged with the top bit))
        const POS: u64 = 1 << 63;
        let pass: Vec<Vec<(f32, u64)>> = (0..mem.len())
            .into_par_iter()
            .map(|i| {
                let m = mem[i];
                let mut c: Vec<u32> = vec![self.kr];
                base.cands(self, &keys[i], &mut c);
                c.sort_unstable();
                c.dedup();
                let mut e: Vec<u32> = Vec::new();
                for k in &keys[i] {
                    let v = &idx[k];
                    e.extend_from_slice(&v[..v.partition_point(|&p| (p as usize) < i)]);
                }
                e.sort_unstable();
                e.dedup();
                self.compared.fetch_add((c.len() + e.len()) as u64, Ordering::Relaxed);
                let mut out: Vec<(f32, u64)> = Vec::new();
                for x in c {
                    if let Some(v) = self.cmp(m, x) {
                        out.push((v, x as u64));
                    }
                }
                for p in e {
                    if let Some(v) = self.cmp(m, mem[p as usize]) {
                        out.push((v, POS | p as u64));
                    }
                }
                out
            })
            .collect();
        let mut is_rep = vec![false; mem.len()];
        let mut res = Vec::with_capacity(mem.len());
        for i in 0..mem.len() {
            let mut best: Option<(f32, u32)> = None;
            for &(v, x) in &pass[i] {
                let d = if x & POS != 0 {
                    let p = (x & !POS) as usize;
                    if !is_rep[p] {
                        continue;
                    }
                    mem[p]
                } else {
                    x as u32
                };
                if best.is_none_or(|b| v > b.0 || v == b.0 && d < b.1) {
                    best = Some((v, d));
                }
            }
            is_rep[i] = best.is_none();
            res.push(best);
        }
        res
    }
    /// block-parallel greedy: 1) blocks of members on their own (in parallel), 2) the representatives of the blocks
    /// against each other, 3) a member whose block representative was removed in 2) joins that one's representative if
    /// it is a duplicate of it, else it goes through 1)-3) again against all representatives so far.
    /// Every Some((_, r)) returned names a doc that stays a representative.
    fn big(&self, base: &RepSet, mem: &[u32]) -> Vec<Option<(f32, u32)>> {
        if mem.len() <= big_group() {
            return self.greedy(base, mem);
        }
        let p1: Vec<Option<(f32, u32)>> = mem.par_chunks(big_block()).map(|b| self.greedy(base, b)).collect::<Vec<_>>().concat();
        let cand: Vec<u32> = mem.iter().zip(&p1).filter(|(_, a)| a.is_none()).map(|(&m, _)| m).collect();
        let p2 = if cand.len() * 10 >= mem.len() * 9 { self.spec(base, &cand) } else { self.big(base, &cand) };
        let fin: HashMap<u32, Option<(f32, u32)>> = cand.iter().copied().zip(p2).collect();
        let mut out: Vec<Option<(f32, u32)>> = Vec::with_capacity(mem.len());
        let mut orph: Vec<(usize, u32, u32)> = Vec::new();
        for (i, (&m, a)) in mem.iter().zip(&p1).enumerate() {
            match a {
                None => out.push(fin[&m]),
                Some((v, b)) => match fin.get(b) {
                    Some(Some((_, r))) => {
                        orph.push((i, m, *r));
                        out.push(None);
                    }
                    _ => out.push(Some((*v, *b))),
                },
            }
        }
        let chk: Vec<Option<f32>> = orph.par_iter().map(|&(_, m, r)| self.cmp(m, r)).collect();
        self.compared.fetch_add(orph.len() as u64, Ordering::Relaxed);
        let mut failed: Vec<(usize, u32)> = Vec::new();
        for (&(i, m, r), v) in orph.iter().zip(chk) {
            match v {
                Some(v) => {
                    out[i] = Some((v, r));
                    self.redirected.fetch_add(1, Ordering::Relaxed);
                }
                None => failed.push((i, m)),
            }
        }
        if !failed.is_empty() {
            self.orphans.fetch_add(failed.len() as u64, Ordering::Relaxed);
            let mut reps = base.list.clone();
            reps.extend(cand.iter().filter(|m| fin[m].is_none()));
            let base2 = RepSet::build(self, reps);
            let fm: Vec<u32> = failed.iter().map(|x| x.1).collect();
            for (&(i, _), a) in failed.iter().zip(self.big(&base2, &fm)) {
                out[i] = a;
            }
        }
        out
    }
}

/// signature bytes at `bits` per value -> values
fn sig_vals(b: &[u8], bits: u32) -> [u32; NPERM] {
    let mut v = [0u32; NPERM];
    for (k, x) in v.iter_mut().enumerate() {
        *x = match bits {
            32 => u32::from_le_bytes(b[k * 4..k * 4 + 4].try_into().unwrap()),
            16 => u16::from_le_bytes(b[k * 2..k * 2 + 2].try_into().unwrap()) as u32,
            _ => b[k] as u32,
        };
    }
    v
}

fn band_keys(b: &[u8], bits: u32) -> Vec<u64> {
    sig_band_keys(&sig_vals(b, bits))
}

impl SimTask {
    /// --rep-verify: re-decide every cluster (group of records with the same kept doc) against representatives.
    /// sim/p<q>.bin records: compact id u64, doc u64, new cluster id u64 (= doc when it stays as a representative), sim f16
    fn rep_verify(&self, claim: &Claim, t0: Instant, recs: &[&[u8]], ord: &[(u64, u64, u32)], tg: &[Tg]) -> Result<String, String> {
        let pl = &*self.plan;
        let text = pl.text_verify;
        let scan = if text { TEXT_REP_SCAN } else { REP_SCAN };
        let sb = pl.sigb();
        let bits = pl.sig_bits;
        let u = |r: &[u8], o: usize| u64::from_le_bytes(r[o..o + 8].try_into().unwrap());
        let nwf = |r: &[u8]| u32::from_le_bytes(r[32..36].try_into().unwrap());
        let nw = |r: &[u8]| nw_count(nwf(r));
        let mut groups: Vec<(usize, usize)> = Vec::new();
        let mut i = 0;
        while i < ord.len() {
            let mut j = i + 1;
            while j < ord.len() && ord[j].0 == ord[i].0 {
                j += 1;
            }
            groups.push((i, j));
            i = j;
        }
        // per group: (records, removal histogram, removed, new representatives, compared pairs)
        type Acc = (Vec<u8>, [u64; 11], u64, u64, u64);
        // large clusters (block-parallel): clusters, members, members re-pointed, members re-decided again
        let big: [AtomicU64; 4] = std::array::from_fn(|_| AtomicU64::new(0));
        let res: Result<Acc, String> = groups
            .par_iter()
            .map(|&(i, j)| -> Result<Acc, String> {
                let rep = ord[i].0;
                let Some(kx) = ord[i..j].iter().find(|x| x.1 == rep) else {
                    return Err(format!("sim partition {}: kept doc {rep} missing", self.q));
                };
                let kr = kx.2;
                let mut mem: Vec<u32> = ord[i..j].iter().filter(|x| x.1 != rep).map(|x| x.2).collect();
                mem.sort_by_key(|&m| {
                    let r = recs[m as usize];
                    (pl.prio_of(u(r, 0)), std::cmp::Reverse(nw(r)), u(r, 0))
                });
                if mem.len() > big_group() {
                    let cx = RvCtx { pl, recs, tg, scan, kr, compared: AtomicU64::new(0), redirected: AtomicU64::new(0), orphans: AtomicU64::new(0) };
                    let res = cx.big(&RepSet::default(), &mem);
                    let mut acc: Acc = (Vec::with_capacity(mem.len() * 26), [0; 11], 0, 0, 0);
                    for (&m, a) in mem.iter().zip(res) {
                        let r = recs[m as usize];
                        acc.0.extend_from_slice(&r[8..16]);
                        acc.0.extend_from_slice(&r[0..8]);
                        match a {
                            Some((v, c)) => {
                                let h = half::f16::from_f32(v);
                                let sv = h.to_f32();
                                acc.1[if sv >= 1.0 { 10 } else { (sv * 10.0) as usize }] += 1;
                                acc.2 += 1;
                                acc.0.extend_from_slice(&recs[c as usize][0..8]);
                                acc.0.extend_from_slice(&h.to_bits().to_le_bytes());
                            }
                            None => {
                                acc.3 += 1;
                                acc.0.extend_from_slice(&r[0..8]);
                                acc.0.extend_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
                            }
                        }
                    }
                    acc.4 = cx.compared.load(Ordering::Relaxed);
                    big[0].fetch_add(1, Ordering::Relaxed);
                    big[1].fetch_add(mem.len() as u64, Ordering::Relaxed);
                    big[2].fetch_add(cx.redirected.load(Ordering::Relaxed), Ordering::Relaxed);
                    big[3].fetch_add(cx.orphans.load(Ordering::Relaxed), Ordering::Relaxed);
                    return Ok(acc);
                }
                let mut reps: Vec<u32> = vec![kr];
                let mut index: HashMap<u64, Vec<u32>> = HashMap::new();
                let mut tmp: Vec<(f32, u32)> = Vec::new();
                let mut acc: Acc = (Vec::with_capacity(mem.len() * 26), [0; 11], 0, 0, 0);
                for m in mem {
                    let r = recs[m as usize];
                    let (ex, n) = (u(r, 24), nw(r));
                    let keys = if reps.len() > scan { Some(band_keys(&r[36..36 + sb], bits)) } else { None };
                    let mut cands: Vec<u32> = match &keys {
                        None => reps.clone(),
                        Some(ks) => {
                            let mut c: Vec<u32> = vec![kr];
                            for k in ks {
                                if let Some(v) = index.get(k) {
                                    c.extend_from_slice(v);
                                }
                            }
                            c.sort_unstable();
                            c.dedup();
                            c
                        }
                    };
                    rv_order(pl, recs, m, &mut cands, &mut tmp);
                    let mut best: Option<(f32, u32)> = None;
                    for &c in &cands {
                        let rr = recs[c as usize];
                        acc.4 += 1;
                        let (rex, rn) = (u(rr, 24), nw(rr));
                        let v = if !pl.options.wide() && ex == rex {
                            Some(1.0f32)
                        } else if text {
                            let (a, b) = (&tg[m as usize], &tg[c as usize]);
                            let thr = pl.text_cont_c[a.cls as usize].max(pl.text_cont_c[b.cls as usize]) as f32;
                            let x = text_cont(a.h, a.s, b.h, b.s);
                            (x >= thr).then_some(x)
                        } else if n as usize >= NGRAM && rn as usize >= NGRAM {
                            let (min_eq, min_cont) = pl.pair_thr(nwf(r), nwf(rr));
                            let eq = eq_sig(&r[36..36 + sb], &rr[36..36 + sb], bits);
                            let j = sim_of(eq, bits);
                            (eq >= min_eq || min_cont > 0.0 && cont_in(j as f64, n, rn) >= min_cont).then_some(j)
                        } else {
                            None
                        };
                        if let Some(v) = v {
                            if best.is_none_or(|b| v > b.0) {
                                best = Some((v, c));
                            }
                            if rv_mode() >= 1 {
                                break;
                            }
                        }
                    }
                    acc.0.extend_from_slice(&r[8..16]);
                    acc.0.extend_from_slice(&r[0..8]);
                    match best {
                        Some((v, c)) => {
                            let h = half::f16::from_f32(v);
                            let sv = h.to_f32();
                            acc.1[if sv >= 1.0 { 10 } else { (sv * 10.0) as usize }] += 1;
                            acc.2 += 1;
                            acc.0.extend_from_slice(&recs[c as usize][0..8]);
                            acc.0.extend_from_slice(&h.to_bits().to_le_bytes());
                        }
                        None => {
                            acc.3 += 1;
                            acc.0.extend_from_slice(&r[0..8]);
                            acc.0.extend_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
                            reps.push(m);
                            if reps.len() == scan + 1 {
                                // switch to the band index: index every representative except the kept doc (always a candidate)
                                for &x in &reps[1..] {
                                    for k in band_keys(&recs[x as usize][36..36 + sb], bits) {
                                        index.entry(k).or_default().push(x);
                                    }
                                }
                            } else if reps.len() > scan + 1 {
                                for k in keys.unwrap_or_else(|| band_keys(&r[36..36 + sb], bits)) {
                                    index.entry(k).or_default().push(m);
                                }
                            }
                        }
                    }
                }
                Ok(acc)
            })
            .try_reduce(
                || (Vec::new(), [0; 11], 0, 0, 0),
                |mut a, b| {
                    a.0.extend_from_slice(&b.0);
                    a.1.iter_mut().zip(b.1).for_each(|(x, y)| *x += y);
                    Ok((a.0, a.1, a.2 + b.2, a.3 + b.3, a.4 + b.4))
                },
            );
        let (out, hist, removed, new_reps, compared) = res?;
        let p = pl.stage_p("sim", self.q, ".bin");
        fs::write(tmp_of(&p), &out).map_err(io)?;
        let secs = t0.elapsed().as_secs_f64();
        let st = json!({"partition": self.q, "docs": recs.len(), "groups": groups.len(), "removed": removed, "new_representatives": new_reps,
            "pairs_compared": compared, "hist": hist.to_vec(), "seconds": secs, "host": queue::hostname(),
            "big_groups": big.iter().map(|x| x.load(Ordering::Relaxed)).collect::<Vec<_>>(), "big_group_min": big_group() + 1, "rv_mode": rv_mode()});
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        fs::rename(tmp_of(&p), &p).map_err(io)?;
        write_atomic(&pl.stage_p("sim", self.q, ".json"), serde_json::to_string(&st).unwrap().as_bytes())?;
        Ok(format!("{} docs, {removed} removed, {new_reps} new representatives, {secs:.1}s", recs.len()))
    }
}

pub struct SimMergeTask {
    plan: Arc<Plan>,
}

impl Task for SimMergeTask {
    fn id(&self) -> String {
        "simmerge".into()
    }
    fn is_done(&self) -> bool {
        self.plan.run.join("cluster").join("sim_stats.json").exists()
    }
    fn run(&self, claim: &Claim) -> Result<String, String> {
        let t0 = Instant::now();
        let pl = &*self.plan;
        let dir = pl.run.join("cluster");
        let cl: Value = serde_json::from_str(&fs::read_to_string(dir.join("stats.json")).map_err(io)?).map_err(io)?;
        let t = cl["touched"].as_u64().unwrap();
        if pl.rep_verify {
            return self.merge_rep_verify(claim, t0, &cl, t);
        }
        let one = half::f16::from_f32(1.0).to_bits();
        let sim: Vec<std::sync::atomic::AtomicU16> = (0..t).into_par_iter().map(|_| std::sync::atomic::AtomicU16::new(one)).collect();
        let res: Vec<(u64, Vec<u64>)> = (0..pl.partitions)
            .into_par_iter()
            .map(|q| -> Result<(u64, Vec<u64>), String> {
                let b = fs::read(pl.stage_p("sim", q, ".bin")).map_err(io)?;
                for r in b.chunks_exact(10) {
                    let c = u64::from_le_bytes(r[..8].try_into().unwrap());
                    sim[c as usize].store(u16::from_le_bytes(r[8..].try_into().unwrap()), Ordering::Relaxed);
                }
                let j: Value = serde_json::from_str(&fs::read_to_string(pl.stage_p("sim", q, ".json")).map_err(io)?).map_err(io)?;
                Ok(((b.len() / 10) as u64, j["hist"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect()))
            })
            .collect::<Result<_, _>>()?;
        let removed: u64 = res.iter().map(|r| r.0).sum();
        let mut hist = vec![0u64; 11];
        for r in &res {
            hist.iter_mut().zip(&r.1).for_each(|(a, b)| *a += b);
        }
        if removed != cl["removed"].as_u64().unwrap() {
            return Err(format!("similarities for {removed} docs, but {} removed", cl["removed"]));
        }
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        write_file(&dir.join("sim.f16"), atomics_as_bytes(&sim))?;
        let st = json!({"removed_sim_to_kept_hist": {"doc": "distribution of max_sim_to_kept (signature agreement) of removed docs: [0,0.1), ..., [0.9,1.0), 1.0",
            "counts": hist}, "removed": removed, "seconds": t0.elapsed().as_secs_f64(), "host": queue::hostname()});
        write_atomic(&dir.join("sim_stats.json"), serde_json::to_string_pretty(&st).unwrap().as_bytes())?;
        Ok(format!("{removed} similarities"))
    }
}

impl SimMergeTask {
    /// --rep-verify: apply the re-decided clusters to cluster/{rep.u64, csize.u32, flags.u8} (union-find versions kept as
    /// *.uf.*), write cluster/sim.f16 and cluster/repverify.json (counts used by the summary)
    fn merge_rep_verify(&self, claim: &Claim, t0: Instant, cl: &Value, t: u64) -> Result<String, String> {
        let pl = &*self.plan;
        let dir = pl.run.join("cluster");
        let t = t as usize;
        for (a, b) in [("rep.u64", "rep.uf.u64"), ("csize.u32", "csize.uf.u32"), ("flags.u8", "flags.uf.u8")] {
            if !dir.join(b).exists() {
                fs::copy(dir.join(a), dir.join(b)).map_err(io)?;
            }
        }
        let mut rep = rd_u64s(&fs::read(dir.join("rep.uf.u64")).map_err(io)?);
        let mut flags = fs::read(dir.join("flags.uf.u8")).map_err(io)?;
        if rep.len() != t || flags.len() != t {
            return Err(format!("cluster files have {} / {} entries, expected {t}", rep.len(), flags.len()));
        }
        let mut sim = vec![half::f16::from_f32(1.0).to_bits(); t];
        let ns = pl.names.len();
        let mut rm_src = vec![0u64; ns];
        let (mut removed, mut new_reps) = (0u64, 0u64);
        let mut hist = vec![0u64; 11];
        for q in 0..pl.partitions {
            let b = fs::read(pl.stage_p("sim", q, ".bin")).map_err(io)?;
            for r in b.chunks_exact(26) {
                let c = u64::from_le_bytes(r[..8].try_into().unwrap()) as usize;
                let d = u64::from_le_bytes(r[8..16].try_into().unwrap());
                let nr = u64::from_le_bytes(r[16..24].try_into().unwrap());
                rep[c] = nr;
                sim[c] = u16::from_le_bytes(r[24..26].try_into().unwrap());
                if nr == d {
                    flags[c] |= 1;
                    new_reps += 1;
                } else {
                    flags[c] &= !1;
                    removed += 1;
                    rm_src[pl.prio_of(d)] += 1;
                }
            }
            let j: Value = serde_json::from_str(&fs::read_to_string(pl.stage_p("sim", q, ".json")).map_err(io)?).map_err(io)?;
            hist.iter_mut().zip(j["hist"].as_array().unwrap()).for_each(|(a, b)| *a += b.as_u64().unwrap());
        }
        let uf_removed = cl["removed"].as_u64().unwrap();
        if pl.isolate_exact() {
            let bits = rd_u64s(&fs::read(dir.join("touched.bits")).map_err(io)?);
            let mut c = 0;
            for (w, &word) in bits.iter().enumerate() {
                let mut x = word;
                while x != 0 {
                    let d = (w * 64 + x.trailing_zeros() as usize) as u64;
                    if flags[c] & SKIP_VERIFY == EXEMPT {
                        flags[c] |= 1;
                        rep[c] = d;
                    }
                    c += 1;
                    x &= x - 1;
                }
            }
            let mut replacements = HashMap::new();
            for q in 0..pl.partitions {
                let copies = rd_u64s(&fs::read(pl.stage_p("cluster", q, ".copies")).map_err(io)?);
                for r in copies.chunks_exact(3) {
                    let c = r[0] as usize;
                    flags[c] &= !1;
                    rep[c] = rep[r[2] as usize];
                    sim[c] = sim[r[2] as usize];
                    removed += 1;
                    if flags[c] & PREFERRED_COPY != 0 && flags[r[2] as usize] & 1 != 0 {
                        replacements.insert(rep[c], r[1]);
                        flags[c] |= 1;
                        flags[r[2] as usize] &= !1;
                        rm_src[pl.prio_of(rep[c])] += 1;
                    } else {
                        rm_src[pl.prio_of(r[1])] += 1;
                    }
                    let v = half::f16::from_bits(sim[c]).to_f32();
                    hist[(v * 10.0) as usize] += 1;
                }
            }
            if !replacements.is_empty() {
                rep.par_iter_mut().for_each(|d| {
                    if let Some(&x) = replacements.get(d) {
                        *d = x;
                    }
                });
            }
            for flag in &mut flags {
                *flag &= 3;
            }
            new_reps = uf_removed.checked_sub(removed).ok_or("too many removals after exact resolution")?;
        }
        if removed + new_reps != uf_removed {
            return Err(format!("re-decided {} docs, but union-find removed {uf_removed}", removed + new_reps));
        }
        // cluster sizes of the new clusters
        let mut sorted = rep.clone();
        sorted.par_sort_unstable();
        let csize: Vec<u32> = rep
            .par_iter()
            .map(|r| (sorted.partition_point(|x| x <= r) - sorted.partition_point(|x| x < r)) as u32)
            .collect();
        let multi = sorted.chunk_by(|a, b| a == b).filter(|g| g.len() > 1).count() as u64;
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        write_file(&dir.join("rep.u64"), u64s_bytes(&rep))?;
        write_file(&dir.join("csize.u32"), atomics_as_bytes(&csize))?;
        write_file(&dir.join("flags.u8"), &flags)?;
        write_file(&dir.join("sim.f16"), atomics_as_bytes(&sim))?;
        let srcs: Vec<Value> = (0..ns).map(|s| json!({"source": pl.names[s], "removed": rm_src[s]})).collect();
        let rv = json!({"doc": "--rep-verify: counts after re-deciding the union-find clusters against representatives",
            "union_find_removed": uf_removed, "removed": removed, "kept_as_new_representative": new_reps,
            "kept": pl.total - removed, "clusters": pl.total - removed, "multi_doc_clusters": multi, "sources": srcs,
            "seconds": t0.elapsed().as_secs_f64()});
        write_atomic(&dir.join("repverify.json"), serde_json::to_string_pretty(&rv).unwrap().as_bytes())?;
        let st = json!({"removed_sim_to_kept_hist": {"doc": "distribution of max_sim_to_kept (signature agreement with the representative) of removed docs: [0,0.1), ..., [0.9,1.0), 1.0",
            "counts": hist}, "removed": removed, "seconds": t0.elapsed().as_secs_f64(), "host": queue::hostname()});
        write_atomic(&dir.join("sim_stats.json"), serde_json::to_string_pretty(&st).unwrap().as_bytes())?;
        Ok(format!("{removed} removed after rep-verify (union-find {uf_removed}), {new_reps} kept as new representatives"))
    }
}

// ---------------------------------------------------------------- fuzzy exemption

/// plan.json "exempt": {"col", "values", "rule"} or null
fn exempt_json(col: &Option<String>, values: &Option<PathBuf>) -> Result<Value, String> {
    match (col, values) {
        (None, None) => Ok(Value::Null),
        (Some(c), Some(p)) => {
            let s = fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
            let mut v: Vec<String> = s.lines().map(|l| l.trim()).filter(|l| !l.is_empty() && !l.starts_with('#')).map(|l| l.to_string()).collect();
            v.sort();
            v.dedup();
            if v.is_empty() {
                return Err(format!("{}: no exempt values", p.display()));
            }
            Ok(json!({"col": c, "values": v, "values_file": p.display().to_string(),
                "rule": "exact only at map. Keep an exempt survivor or restore an exempt root without a surviving copy before write filters"}))
        }
        _ => Err("--exempt-col and --exempt-values go together".into()),
    }
}

fn xnonroot_path(pl: &Plan) -> PathBuf {
    pl.run.join("exempt").join("xnonroot.u64")
}

/// Build a sorted u64 list once per run at `p` (lock file next to it; other processes wait and then load it).
fn build_once(p: &Path, build: &dyn Fn() -> Result<Vec<u64>, String>) -> Result<Vec<u64>, String> {
    let lock = p.with_extension("lock");
    fs::create_dir_all(p.parent().unwrap()).map_err(io)?;
    while !p.exists() {
        match fs::OpenOptions::new().write(true).create_new(true).open(&lock) {
            Ok(_) => {
                let r = build().and_then(|v| {
                    fs::write(tmp_of(p), u64s_bytes(&v)).map_err(io).and_then(|_| fs::rename(tmp_of(p), p).map_err(io)).map(|_| v)
                });
                let _ = fs::remove_file(&lock);
                return r;
            }
            Err(_) => {
                // someone else builds it; take over a lock older than 30 min (builder died)
                let old = fs::metadata(&lock).and_then(|m| m.modified()).map(|t| t.elapsed().map(|d| d.as_secs() > 1800).unwrap_or(false)).unwrap_or(false);
                if old {
                    let _ = fs::remove_file(&lock);
                } else {
                    std::thread::sleep(std::time::Duration::from_secs(5));
                }
            }
        }
    }
    Ok(rd_u64s(&fs::read(p).map_err(io)?))
}

/// exact star edges of all partitions as (root, non-root) pairs; an exact bucket's root is its smallest doc
fn xedge_parts(pl: &Plan) -> Result<Vec<Vec<u64>>, String> {
    (0..pl.partitions).into_par_iter().map(|q| Ok(rd_u64s(&fs::read(pl.stage_p("bucket", q, ".xedges")).map_err(io)?))).collect()
}

/// sorted doc ids that have an exact duplicate with a smaller doc id (the non-root ends of the exact star edges).
/// Built once per run (lock file), then loaded once per process.
fn xnonroot(pl: &Plan) -> Result<&'static [u64], String> {
    static X: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    if let Some(v) = X.get() {
        return Ok(v);
    }
    let v = build_once(&xnonroot_path(pl), &|| {
        let mut v: Vec<u64> = xedge_parts(pl)?.iter().flat_map(|e| e.chunks_exact(2).map(|c| c[1]).collect::<Vec<_>>()).collect();
        v.par_sort_unstable();
        v.dedup();
        Ok(v)
    })?;
    let _ = X.set(v);
    Ok(X.get().unwrap())
}

/// sorted exact roots that have a non-root exact copy kept by the dedup (final cluster/flags.u8, after simmerge).
/// Such a root is not restored when exempt: its text is already in the output once.
fn xrootkept(pl: &Plan) -> Result<&'static [u64], String> {
    static X: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    if let Some(v) = X.get() {
        return Ok(v);
    }
    let v = build_once(&pl.run.join("exempt").join("xrootkept.u64"), &|| {
        let cd = pl.run.join("cluster");
        let bits = rd_u64s(&fs::read(cd.join("touched.bits")).map_err(io)?);
        let rank = rd_u64s(&fs::read(cd.join("touched.rank")).map_err(io)?);
        let flags = fs::read(cd.join("flags.u8")).map_err(io)?;
        // kept = untouched (a singleton is kept) or flags bit 0
        let kept = |d: u64| -> bool {
            let (w, b) = ((d / 64) as usize, d % 64);
            if bits[w] >> b & 1 == 0 {
                return true;
            }
            flags[(rank[w] + (bits[w] & ((1u64 << b) - 1)).count_ones() as u64) as usize] & 1 != 0
        };
        let mut v: Vec<u64> = xedge_parts(pl)?
            .par_iter()
            .flat_map_iter(|e| e.chunks_exact(2).filter(|c| kept(c[1])).map(|c| c[0]).collect::<Vec<_>>())
            .collect();
        v.par_sort_unstable();
        v.dedup();
        Ok(v)
    })?;
    let _ = X.set(v);
    Ok(X.get().unwrap())
}

/// input column c of file f as one bool per row: value in vals (missing column or null -> false)
fn exempt_rows(f: &FileEnt, c: &str, vals: &std::collections::HashSet<&str>, n: usize) -> Result<Vec<bool>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if is_jsonl(&f.path) {
        let mut rd = open_lines(&f.path)?;
        let mut buf = Vec::new();
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if !next_line(&mut *rd, &mut buf, &f.path)? {
                return Err(format!("{}: fewer than {n} documents", f.path));
            }
            out.push(json_field(&buf, c, &f.path)?.map(|v| vals.contains(v.as_str())).unwrap_or(false));
        }
        return Ok(out);
    }
    let file = File::open(&f.path).map_err(io)?;
    let meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new()).map_err(io)?;
    let ci = match meta.schema().index_of(c) {
        Ok(ci) => ci,
        Err(_) => return Err(format!("{}: no column {c} (exempt column)", f.path)),
    };
    let mask = ProjectionMask::roots(meta.metadata().file_metadata().schema_descr(), [ci]);
    let rd = ParquetRecordBatchReaderBuilder::new_with_metadata(file, meta.clone())
        .with_projection(mask)
        .with_limit(n)
        .with_batch_size(1 << 16)
        .build()
        .map_err(io)?;
    let mut out = Vec::with_capacity(n);
    for b in rd {
        let b = b.map_err(io)?;
        let a = arrow::compute::cast(b.column(0), &DataType::Utf8).map_err(io)?;
        let a = a.as_any().downcast_ref::<arrow::array::StringArray>().ok_or("exempt column is not text")?;
        for i in 0..a.len() {
            out.push(!arrow::array::Array::is_null(a, i) && vals.contains(a.value(i)));
        }
    }
    if out.len() != n {
        return Err(format!("{}: column {c} has {} rows, expected {n}", f.path, out.len()));
    }
    Ok(out)
}

// ---------------------------------------------------------------- write

pub struct WriteTask {
    plan: Arc<Plan>,
    fi: usize,
}

pub fn write_tasks(plan: &Arc<Plan>) -> Vec<WriteTask> {
    // Input files with 0 rows (e.g. empty shards) also get an empty parquet, so every input file has one keep file.
    // In small runs cut by --limit-rows, files that are not used at all (rows_total > 0, rows == 0) are left out.
    (0..plan.files.len())
        .filter(|&i| plan.files[i].rows > 0 || plan.files[i].rows_total == 0)
        .filter(|&i| !plan.frozen() || plan.files[i].doc0 >= plan.new0 && plan.sources[plan.files[i].src].batch == plan.batch)
        .map(|fi| WriteTask { plan: plan.clone(), fi })
        .collect()
}

impl WriteTask {
    // A file can span several map tasks, or occupy part of a grouped task.
    fn meta(&self) -> Result<Vec<u8>, String> {
        self.map_column(".meta", 8)
    }
    fn map_column(&self, ext: &str, width: usize) -> Result<Vec<u8>, String> {
        let pl = &self.plan;
        let f = &pl.files[self.fi];
        let mut out = Vec::with_capacity(f.rows as usize * width);
        let start = pl.maps.partition_point(|m| m.doc0 + m.rows <= f.doc0);
        for (t, m) in pl.maps.iter().enumerate().skip(start) {
            if m.doc0 >= f.doc0 + f.rows {
                break;
            }
            let a = f.doc0.max(m.doc0);
            let b = (f.doc0 + f.rows).min(m.doc0 + m.rows);
            out.extend(read_range(&pl.map_p(t, ext), (a - m.doc0) * width as u64, (b - a) as usize * width)?);
        }
        if out.len() != f.rows as usize * width {
            return Err(format!("{}: missing row metadata", f.path));
        }
        Ok(out)
    }
    fn out(&self) -> PathBuf {
        let f = &self.plan.files[self.fi];
        self.plan.out_dir.join(&self.plan.sources[f.src].name).join(format!("{}.parquet", f.stem))
    }
}

impl Task for WriteTask {
    fn id(&self) -> String {
        self.plan.fname(&self.plan.files[self.fi])
    }
    fn is_done(&self) -> bool {
        self.out().exists()
    }
    fn run(&self, claim: &Claim) -> Result<String, String> {
        let t0 = Instant::now();
        let f = &self.plan.files[self.fi];
        let cd = self.plan.run.join("cluster");
        let n = f.rows as usize;
        let (c0, docs) = touched_in(&self.plan, f.doc0, f.doc0 + f.rows)?;
        let k = docs.len();
        let rep = rd_u64s(&read_range(&cd.join("rep.u64"), c0 * 8, k * 8)?);
        let cs = read_range(&cd.join("csize.u32"), c0 * 4, k * 4)?;
        let fl = read_range(&cd.join("flags.u8"), c0, k)?;
        let sm = read_range(&cd.join("sim.f16"), c0 * 2, k * 2)?;
        let mut keep = vec![true; n];
        let mut cid: Vec<u64> = (f.doc0..f.doc0 + f.rows).collect();
        let mut csz = vec![1u32; n];
        let mut exd = vec![false; n];
        let mut sim = vec![half::f16::from_f32(1.0); n];
        for (j, &d) in docs.iter().enumerate() {
            let i = (d - f.doc0) as usize;
            keep[i] = fl[j] & 1 != 0;
            exd[i] = fl[j] & 2 != 0;
            cid[i] = rep[j];
            csz[i] = u32::from_le_bytes(cs[j * 4..j * 4 + 4].try_into().unwrap());
            sim[i] = half::f16::from_bits(u16::from_le_bytes(sm[j * 2..j * 2 + 2].try_into().unwrap()));
        }
        // fuzzy-exempt docs: exact rule only
        let mut fex = vec![false; n];
        let (mut ex_n, mut ex_restored, mut ex_dropped) = (0usize, 0usize, 0usize);
        if let Some(c) = &self.plan.exempt_col {
            let vals: std::collections::HashSet<&str> = self.plan.exempt_values.iter().map(|s| s.as_str()).collect();
            fex = exempt_rows(f, c, &vals, n)?;
            if fex.iter().any(|&x| x) {
                // Marin keeps the first exact occurrence and ignores fuzzy markers of exempt docs. Here the dedup may keep a
                // later exact copy (longer in characters), so: a kept exempt doc stays; a removed one with an exact copy
                // of smaller doc id stays removed; otherwise it is restored unless an exact copy of it is kept.
                let xn = xnonroot(&self.plan)?;
                let xk = xrootkept(&self.plan)?;
                let span = |v: &'static [u64]| &v[v.partition_point(|&d| d < f.doc0)..v.partition_point(|&d| d < f.doc0 + f.rows)];
                let (nonroot, rootkept) = (span(xn), span(xk));
                for i in 0..n {
                    if fex[i] {
                        ex_n += 1;
                        let d = f.doc0 + i as u64;
                        if keep[i] {
                            continue;
                        }
                        if nonroot.binary_search(&d).is_ok() || rootkept.binary_search(&d).is_ok() {
                            ex_dropped += 1;
                        } else {
                            ex_restored += 1;
                            keep[i] = true;
                        }
                    }
                }
            }
        }
        // optional id column copied from the input (same rows, same order)
        let idc: Option<(Field, ArrayRef)> = match &self.plan.id_col {
            Some(c) if n > 0 && is_jsonl(&f.path) => {
                let mut rd = open_lines(&f.path)?;
                let mut buf = Vec::new();
                let mut b = arrow::array::StringBuilder::new();
                let mut any = false;
                for _ in 0..n {
                    if !next_line(&mut *rd, &mut buf, &f.path)? {
                        return Err(format!("{}: fewer than {n} documents", f.path));
                    }
                    let v = json_field(&buf, c, &f.path)?;
                    any |= v.is_some();
                    b.append_option(v);
                }
                if any {
                    Some((Field::new(c, DataType::Utf8, true), Arc::new(b.finish()) as ArrayRef))
                } else {
                    None
                }
            }
            Some(c) if n > 0 => {
                let file = File::open(&f.path).map_err(io)?;
                let meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new()).map_err(io)?;
                match meta.schema().index_of(c) {
                    Ok(ci) => {
                        let fld = meta.schema().field(ci).clone();
                        let mask = ProjectionMask::roots(meta.metadata().file_metadata().schema_descr(), [ci]);
                        let rd = ParquetRecordBatchReaderBuilder::new_with_metadata(file, meta.clone())
                            .with_projection(mask)
                            .with_limit(n)
                            .with_batch_size(1 << 16)
                            .build()
                            .map_err(io)?;
                        let bs: Vec<ArrayRef> = rd.map(|b| b.map(|b| b.column(0).clone())).collect::<Result<_, _>>().map_err(io)?;
                        let refs: Vec<&dyn arrow::array::Array> = bs.iter().map(|a| a.as_ref()).collect();
                        let a = arrow::compute::concat(&refs).map_err(io)?;
                        if a.len() != n {
                            return Err(format!("{}: column {c} has {} rows, expected {n}", f.path, a.len()));
                        }
                        Some((fld, a))
                    }
                    Err(_) => None,
                }
            }
            _ => None,
        };
        // Count each ID hit (including duplicates), and separately the incremental
        // removals. These filters always win over the exemption restoration.
        let mut id_hits = 0u64;
        let mut id_drops = 0u64;
        let mut blank_drops = 0u64;
        if let Some(path) = self.plan.options.drop_ids.as_ref().filter(|_| n > 0) {
            let set = self
                .plan
                .drop_set
                .get_or_init(|| {
                    use std::io::{BufRead, BufReader};
                    BufReader::new(File::open(path).map_err(io)?)
                        .lines()
                        .filter(|l| !matches!(l,Ok(s) if s.is_empty()))
                        .collect::<Result<_, _>>()
                        .map_err(io)
                })
                .as_ref()
                .map_err(Clone::clone)?;
            let (_, ids) = idc.as_ref().ok_or_else(|| format!("{}: --drop-ids requires the input id column", f.path))?;
            let ids = arrow::compute::cast(ids, &DataType::Utf8).map_err(io)?;
            let ids = texts(&ids);
            for (i, k) in keep.iter_mut().enumerate() {
                if ids.get(i).is_some_and(|s| set.contains(s)) {
                    id_hits += 1;
                    id_drops += *k as u64;
                    *k = false;
                }
            }
        }
        let (mut decontam_matches, mut dropped_decontam) = (0u64, 0u64);
        if self.plan.options.decontam_index.is_some() {
            for (k, flag) in keep.iter_mut().zip(self.map_column(".decon", 1)?) {
                if flag != 0 {
                    decontam_matches += 1;
                    dropped_decontam += *k as u64;
                    *k = false;
                }
            }
        }
        if self.plan.options.drop_blank {
            for (k, m) in keep.iter_mut().zip(self.meta()?.chunks_exact(8)) {
                if *k && m[7] & 64 != 0 {
                    *k = false;
                    blank_drops += 1;
                }
            }
        }
        let mut fields = vec![
            Field::new("row", DataType::UInt64, false),
            Field::new("keep", DataType::Boolean, false),
            Field::new("cluster_id", DataType::UInt64, false),
            Field::new("cluster_size", DataType::UInt32, false),
            Field::new("exact_dup", DataType::Boolean, false),
            Field::new("max_sim_to_kept", DataType::Float16, false),
        ];
        if self.plan.exempt_col.is_some() {
            fields.push(Field::new("fuzzy_exempt", DataType::Boolean, false));
        }
        if let Some((fld, _)) = &idc {
            fields.push(fld.clone());
        }
        let schema = Arc::new(Schema::new(fields));
        let kept = keep.iter().filter(|&&x| x).count();
        let out = self.out();
        fs::create_dir_all(out.parent().unwrap()).map_err(io)?;
        let tmp = tmp_of(&out);
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::try_new(3).unwrap()))
            .set_max_row_group_row_count(Some(1 << 20))
            .set_key_value_metadata(Some(vec![
                KeyValue::new("dedup.drop_id_matches".into(), id_hits.to_string()),
                KeyValue::new("dedup.dropped_ids".into(), id_drops.to_string()),
                KeyValue::new("dedup.dropped_blank".into(), blank_drops.to_string()),
                KeyValue::new("dedup.dropped_decontam".into(), dropped_decontam.to_string()),
                KeyValue::new("dedup.decontam_matches".into(), decontam_matches.to_string()),
                KeyValue::new("dedup.source".into(), self.plan.sources[f.src].name.clone()),
                KeyValue::new("dedup.input".into(), f.path.clone()),
                KeyValue::new("dedup.doc0".into(), f.doc0.to_string()),
                KeyValue::new("dedup.rows_total".into(), f.rows_total.to_string()),
            ]))
            .build();
        {
            let mut w = ArrowWriter::try_new(File::create(&tmp).map_err(io)?, schema.clone(), Some(props)).map_err(io)?;
            let step = 1 << 20;
            let mut a = 0;
            while a < n {
                let b = (a + step).min(n);
                let mut cols: Vec<ArrayRef> = vec![
                    Arc::new(UInt64Array::from_iter_values(a as u64..b as u64)),
                    Arc::new(BooleanArray::from(keep[a..b].to_vec())),
                    Arc::new(UInt64Array::from(cid[a..b].to_vec())),
                    Arc::new(UInt32Array::from(csz[a..b].to_vec())),
                    Arc::new(BooleanArray::from(exd[a..b].to_vec())),
                    Arc::new(arrow::array::Float16Array::from(sim[a..b].to_vec())),
                ];
                if self.plan.exempt_col.is_some() {
                    cols.push(Arc::new(BooleanArray::from(fex[a..b].to_vec())));
                }
                if let Some((_, arr)) = &idc {
                    cols.push(arr.slice(a, b - a));
                }
                w.write(&RecordBatch::try_new(schema.clone(), cols).map_err(io)?).map_err(io)?;
                a = b;
            }
            w.close().map_err(io)?;
        }
        if !claim.check_owned() {
            return Err("claim lost".into());
        }
        fs::rename(&tmp, &out).map_err(io)?;
        if self.plan.exempt_col.is_some() {
            return Ok(format!("{n} rows, kept {kept}, exempt {ex_n} (restored {ex_restored}, removed as exact {ex_dropped}), {:.1}s", t0.elapsed().as_secs_f64()));
        }
        Ok(format!("{n} rows, kept {kept}, {:.1}s", t0.elapsed().as_secs_f64()))
    }
}

// ---------------------------------------------------------------- stage runner, time and memory

fn vm_hwm_mb() -> f64 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|x| x.parse::<f64>().ok()))
        .map(|kb| kb / 1024.0)
        .unwrap_or(0.0)
}

fn reset_hwm() {
    let _ = fs::write("/proc/self/clear_refs", "5");
}

fn epoch() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64()
}

pub struct RunOpts {
    pub threads: usize,
    pub slots: Option<usize>,
    pub stale: u64,
    pub heartbeat: u64,
    pub shard: Option<(usize, usize)>,
    pub max_tasks: usize,
    pub wait: bool,
    pub poll: u64,
    /// do not run single-task stages (cluster, simmerge) here: wait until another host has done them
    pub skip_single: bool,
}

pub const STAGES: [&str; 10] = ["map", "bucket", "need", "gather", "verify", "cluster", "simgather", "sim", "simmerge", "write"];

fn run_stage<T: Task>(run: &Path, stage: &str, tasks: &[T], o: &RunOpts, slots: usize, log: &Arc<Log>) -> Result<(), String> {
    let left0 = tasks.iter().filter(|t| !t.is_done()).count();
    if left0 == 0 {
        log.say(&format!("{stage}: all {} tasks already done", tasks.len()));
        return Ok(());
    }
    reset_hwm();
    let (s0, t0) = (epoch(), Instant::now());
    log.say(&format!("{stage} start: {} tasks ({left0} left), slots {slots}, threads {}", tasks.len(), o.threads));
    let q = Queue::new(
        QueueOpts {
            claims_dir: run.join("claims").join(stage),
            stale: std::time::Duration::from_secs(o.stale),
            heartbeat: std::time::Duration::from_secs(o.heartbeat),
            slots,
            max_tasks: o.max_tasks,
            shard: o.shard,
            wait: o.wait,
            poll: std::time::Duration::from_secs(o.poll),
        },
        log.clone(),
    );
    let (done, failed) = q.run_all(tasks);
    fd_cache().lock().unwrap().clear();
    let left = tasks.iter().filter(|t| !t.is_done()).count();
    let wall = t0.elapsed().as_secs_f64();
    let hwm = vm_hwm_mb();
    let paused = crate::guard::paused_ms() as f64 / 1000.0;
    log.say(&format!("{stage} done: processed by this worker {done}, failed {failed}, left {left}, {wall:.1}s, peak RSS {hwm:.0} MB, paused {paused:.0} thread-s so far"));
    let line = json!({"stage": stage, "host": queue::hostname(), "pid": std::process::id(), "start": s0, "end": epoch(),
        "wall": wall, "tasks_done": done, "failed": failed, "left": left, "peak_rss_mb": hwm, "threads": o.threads, "slots": slots});
    let mut f = fs::OpenOptions::new().create(true).append(true).open(run.join("stages.jsonl")).map_err(io)?;
    writeln!(f, "{line}").map_err(io)?;
    if failed > 0 {
        return Err(format!("{stage}: {failed} failed"));
    }
    if left > 0 {
        return Err(format!("{stage}: {left} tasks left (held by other workers, or --no-wait/--max-tasks/--shard)"));
    }
    Ok(())
}

/// single-task stage on another host: wait for it
fn wait_done<T: Task>(stage: &str, t: &T, o: &RunOpts, log: &Arc<Log>) -> Result<(), String> {
    if t.is_done() {
        return Ok(());
    }
    if !o.wait {
        return Err(format!("{stage}: not done (--skip-single, --no-wait)"));
    }
    log.say(&format!("{stage}: --skip-single, waiting for another worker"));
    while !t.is_done() {
        std::thread::sleep(std::time::Duration::from_secs(o.poll.max(1)));
    }
    Ok(())
}

/// Map slots when --slots is not given. A map task runs its row groups in parallel, so a fixed 4 tasks left most threads
/// idle on wide hosts (Marin-size files have about 11 row groups: 44 busy threads out of 102). Run enough tasks for two
/// row groups per thread (reads and task tails leave gaps otherwise), at least 4, at most one per 2 GiB of the memory
/// limit. Measured on a 106-CPU pod, 500 files of 128k rows, 102 threads: 4 slots 706 s, 10 slots 499 s, 20 slots 442 s
/// (peak RSS 4.9, 7.6, 9.8 GB).
pub fn map_slots(plan: &Plan, threads: usize, mem: u64) -> usize {
    let n = plan.maps.len().max(1);
    let units: usize = (0..plan.maps.len()).map(|t| plan.segs(t).iter().map(|s| s.2 - s.1).sum::<usize>()).sum();
    let per = (units / n).max(1);
    let by_mem = (mem / (2 << 30)).max(1) as usize;
    (2 * threads).div_ceil(per).max(4).min(by_mem)
}

/// Memory this worker offers for single-task stages: TIERDATA_MEM_LIMIT (bytes) if set, else min(MemTotal, cgroup memory.max).
fn offered_mem() -> u64 {
    std::env::var("TIERDATA_MEM_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or_else(crate::guard::mem_limit)
}

fn worker_name() -> String {
    format!("{}-{}", queue::hostname(), std::process::id())
}

/// Presence of one worker in run/workers: a file with its memory limit whose mtime a thread keeps fresh. The alive
/// worker with the most memory runs the single-task stages (cluster, simmerge) and the others wait for it, so those
/// stages land on the largest host whatever order the workers started in. --skip-single workers register as never
/// eligible. Removed on drop; a killed worker drops out after --stale-sec.
pub struct Presence {
    path: PathBuf,
    stop: Arc<AtomicBool>,
    hb: Option<std::thread::JoinHandle<()>>,
}

pub fn register(run: &Path, o: &RunOpts) -> Result<Presence, String> {
    let dir = run.join("workers");
    fs::create_dir_all(&dir).map_err(io)?;
    let path = dir.join(worker_name());
    let body = format!("mem={}\nskip={}\nthreads={}\nstarted={}\n", offered_mem(), o.skip_single as u8, o.threads, queue::now_str());
    write_atomic(&path, body.as_bytes())?;
    let stop = Arc::new(AtomicBool::new(false));
    let (p, s, every) = (path.clone(), stop.clone(), std::time::Duration::from_secs(o.heartbeat.max(1)));
    let hb = std::thread::spawn(move || {
        while !s.load(Ordering::SeqCst) {
            std::thread::park_timeout(every);
            if let Ok(f) = fs::OpenOptions::new().write(true).open(&p) {
                let _ = f.set_modified(std::time::SystemTime::now());
            }
        }
    });
    Ok(Presence { path, stop, hb: Some(hb) })
}

impl Drop for Presence {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.hb.take() {
            h.thread().unpark();
            let _ = h.join();
        }
        let _ = fs::remove_file(&self.path);
    }
}

/// The eligible alive worker with the most memory (ties: smallest name), or None when no worker registered.
pub fn elected(run: &Path, stale: u64) -> Option<String> {
    let mut best: Option<(u64, String)> = None;
    for e in fs::read_dir(run.join("workers")).ok()?.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let fresh = e.metadata().ok().and_then(|m| m.modified().ok()).and_then(|t| t.elapsed().ok()).is_some_and(|a| a.as_secs() < stale);
        let body = fs::read_to_string(e.path()).unwrap_or_default();
        let field = |k: &str| body.lines().find_map(|l| l.strip_prefix(k)).map(str::to_owned);
        let (Some(mem), skip) = (field("mem=").and_then(|v| v.parse::<u64>().ok()), field("skip=")) else { continue };
        if !fresh || skip.as_deref() == Some("1") {
            continue;
        }
        if best.as_ref().is_none_or(|(m, n)| mem > *m || (mem == *m && name < *n)) {
            best = Some((mem, name));
        }
    }
    best.map(|(_, n)| n)
}

/// Single-task stage: run it here when this worker is the elected one (or nobody registered), else wait. The election
/// is repeated while waiting, so the next largest worker takes over when the elected one dies.
fn single<T: Task>(run: &Path, stage: &str, t: T, o: &RunOpts, log: &Arc<Log>) -> Result<(), String> {
    if o.skip_single {
        return wait_done(stage, &t, o, log);
    }
    let me = worker_name();
    let mut waiting = None;
    loop {
        match elected(run, o.stale) {
            Some(w) if w != me && !t.is_done() => {
                if !o.wait {
                    return Err(format!("{stage}: elected worker is {w} (--no-wait)"));
                }
                if waiting.as_ref() != Some(&w) {
                    log.say(&format!("{stage}: {w} offers the most memory, waiting for it"));
                    waiting = Some(w);
                }
                std::thread::sleep(std::time::Duration::from_secs(o.poll.max(1)));
            }
            _ => return run_stage(run, stage, &[t], o, 1, log),
        }
    }
}

fn per_map<T, F: Fn(usize) -> T>(plan: &Arc<Plan>, f: F) -> Vec<T> {
    (0..plan.maps.len()).map(f).collect()
}

fn per_part<T, F: Fn(usize) -> T>(plan: &Arc<Plan>, f: F) -> Vec<T> {
    (0..plan.partitions).map(f).collect()
}

pub fn stage(run: &Path, name: &str, o: &RunOpts, log: &Arc<Log>) -> Result<(), String> {
    let plan = Arc::new(load_plan(run)?);
    let p = &plan;
    let sl = |d: usize| o.slots.unwrap_or(d);
    match name {
        "map" => run_stage(run, name, &per_map(p, |t| MapTask { plan: p.clone(), t }), o, o.slots.unwrap_or_else(|| map_slots(p, o.threads, crate::guard::mem_limit())), log),
        "bucket" => run_stage(run, name, &per_part(p, |q| BucketTask { plan: p.clone(), q }), o, sl(8), log),
        "need" => run_stage(run, name, &per_part(p, |v| NeedTask { plan: p.clone(), v }), o, sl(8), log),
        "gather" => run_stage(run, name, &per_map(p, |t| GatherTask { plan: p.clone(), t }), o, sl(8), log),
        "verify" => run_stage(run, name, &per_part(p, |v| VerifyTask { plan: p.clone(), v }), o, sl(8), log),
        "cluster" => single(run, name, ClusterTask { plan: p.clone() }, o, log),
        "simgather" => run_stage(run, name, &per_map(p, |t| SimGatherTask { plan: p.clone(), t }), o, sl(8), log),
        "sim" => run_stage(run, name, &per_part(p, |q| SimTask { plan: p.clone(), q }), o, sl(8), log),
        "simmerge" => single(run, name, SimMergeTask { plan: p.clone() }, o, log),
        "write" => {
            let wt = write_tasks(p);
            run_stage(run, name, &wt, o, sl(16), log)?;
            // per-source and global _DONE (any worker that finds everything done writes the same content)
            for (si, s) in plan.sources.iter().enumerate() {
                let mine: Vec<&WriteTask> = wt.iter().filter(|t| plan.files[t.fi].src == si).collect();
                let d = plan.out_dir.join(&s.name).join("_DONE");
                if !mine.is_empty() && !d.exists() {
                    let rows: u64 = mine.iter().map(|t| plan.files[t.fi].rows).sum();
                    let j = json!({"source": s.name, "files": mine.len(), "rows": rows, "time": queue::now_str()});
                    write_atomic(&d, serde_json::to_string(&j).unwrap().as_bytes())?;
                }
            }
            let done = plan.out_dir.join("_DONE");
            if !done.exists() {
                let cl: Value = serde_json::from_str(&fs::read_to_string(run.join("cluster").join("stats.json")).map_err(io)?).map_err(io)?;
                let j = json!({"files": wt.len(), "rows": plan.total, "kept": cl["kept"], "removed": cl["removed"],
                    "sources": plan.sources.iter().map(|s| &s.name).collect::<Vec<_>>(), "run": run.display().to_string(), "time": queue::now_str()});
                write_atomic(&done, serde_json::to_string_pretty(&j).unwrap().as_bytes())?;
                log.say(&format!("wrote {}", done.display()));
            }
            Ok(())
        }
        "summary" => summary(p, log),
        _ => Err(format!("unknown stage {name}")),
    }
}

/// tasks done / claimed (alive) / stale per stage
pub fn status(run: &Path, stale_sec: u64) -> Result<(), String> {
    let plan = Arc::new(load_plan(run)?);
    let p = &plan;
    let ids_done = |name: &str| -> (Vec<String>, usize) {
        fn f<T: Task>(v: Vec<T>) -> (Vec<String>, usize) {
            let done = v.iter().filter(|t| t.is_done()).count();
            (v.iter().filter(|t| !t.is_done()).map(|t| t.id()).collect(), done)
        }
        match name {
            "map" => f(per_map(p, |t| MapTask { plan: p.clone(), t })),
            "bucket" => f(per_part(p, |q| BucketTask { plan: p.clone(), q })),
            "need" => f(per_part(p, |v| NeedTask { plan: p.clone(), v })),
            "gather" => f(per_map(p, |t| GatherTask { plan: p.clone(), t })),
            "verify" => f(per_part(p, |v| VerifyTask { plan: p.clone(), v })),
            "cluster" => f(vec![ClusterTask { plan: p.clone() }]),
            "simgather" => f(per_map(p, |t| SimGatherTask { plan: p.clone(), t })),
            "sim" => f(per_part(p, |q| SimTask { plan: p.clone(), q })),
            "simmerge" => f(vec![SimMergeTask { plan: p.clone() }]),
            _ => f(write_tasks(p)),
        }
    };
    println!("{:<10} {:>8} {:>8} {:>8} {:>8} {:>8}  hosts (claims alive)", "stage", "tasks", "done", "claimed", "stale", "todo");
    let now = SystemTime::now();
    for st in STAGES {
        let (todo_ids, done) = ids_done(st);
        let cd = run.join("claims").join(st);
        let (mut alive, mut stale) = (0, 0);
        let mut hosts: std::collections::BTreeMap<String, usize> = Default::default();
        for id in &todo_ids {
            let c = cd.join(format!("{id}.claim"));
            if let Ok(m) = fs::metadata(&c) {
                let age = now.duration_since(m.modified().unwrap_or(now)).unwrap_or_default().as_secs();
                if age > stale_sec {
                    stale += 1;
                } else {
                    alive += 1;
                    let h = fs::read_to_string(&c).ok().and_then(|s| s.lines().find_map(|l| l.strip_prefix("host=").map(|x| x.to_string()))).unwrap_or_default();
                    *hosts.entry(h).or_insert(0) += 1;
                }
            }
        }
        let total = todo_ids.len() + done;
        let hs: Vec<String> = hosts.iter().map(|(h, c)| format!("{h}:{c}")).collect();
        println!("{st:<10} {total:>8} {done:>8} {alive:>8} {stale:>8} {:>8}  {}", todo_ids.len() - alive - stale, hs.join(" "));
    }
    println!("summary    {}", if run.join("summary.json").exists() { "done" } else { "-" });
    Ok(())
}

fn sum_f(v: &[Value], k: &str) -> f64 {
    v.iter().map(|x| x[k].as_f64().unwrap_or(0.0)).sum()
}

fn sum_u(v: &[Value], k: &str) -> u64 {
    v.iter().map(|x| x[k].as_u64().unwrap_or(0)).sum()
}

fn dir_bytes(d: &Path) -> u64 {
    fs::read_dir(d).map(|r| r.filter_map(|e| e.ok()).filter_map(|e| e.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum()).unwrap_or(0)
}

#[derive(Default, Clone, serde::Deserialize)]
#[serde(default)]
struct FinalCounts {
    kept: u64,
    chars_kept: u64,
    drop_id_matches: u64,
    dropped_ids: u64,
    dropped_blank: u64,
    dropped_decontam: u64,
    decontam_matches: u64,
    removed_with_exact_copy: u64,
}

// Sum the actual output keep bits against the original character lengths. Frozen
// incremental runs inherit their earlier totals from the preceding summary.
fn final_totals(plan: &Arc<Plan>) -> Result<Vec<FinalCounts>, String> {
    let mut totals = vec![FinalCounts::default(); plan.names.len()];
    if plan.frozen() {
        let prev: Value = serde_json::from_slice(&fs::read(plan.prev.as_ref().unwrap().join("summary.json")).map_err(io)?).map_err(io)?;
        for (i, v) in prev["sources"].as_array().ok_or("missing previous sources")?.iter().enumerate() {
            totals[i] = serde_json::from_value(v.clone()).map_err(io)?;
        }
    }
    let rows: Vec<_> = write_tasks(plan)
        .par_iter()
        .map(|task| -> Result<_, String> {
            let f = &plan.files[task.fi];
            let file = File::open(task.out()).map_err(|e| format!("{}: {e}", task.out().display()))?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(io)?;
            let stat = |key: &str| {
                builder
                    .metadata()
                    .file_metadata()
                    .key_value_metadata()
                    .and_then(|v| v.iter().find(|x| x.key == key))
                    .and_then(|kv| kv.value.as_deref()?.parse::<u64>().ok())
                    .unwrap_or(0)
            };
            let mut result = FinalCounts {
                drop_id_matches: stat("dedup.drop_id_matches"),
                dropped_ids: stat("dedup.dropped_ids"),
                dropped_blank: stat("dedup.dropped_blank"),
                dropped_decontam: stat("dedup.dropped_decontam"),
                decontam_matches: stat("dedup.decontam_matches"),
                ..Default::default()
            };
            let mask = ProjectionMask::roots(
                builder.parquet_schema(),
                [builder.schema().index_of("keep").map_err(io)?, builder.schema().index_of("exact_dup").map_err(io)?],
            );
            let meta = task.meta()?;
            let mut lengths = meta.chunks_exact(8);
            for b in builder.with_projection(mask).with_batch_size(65536).build().map_err(io)? {
                let b = b.map_err(io)?;
                for (i, k) in b.column(0).as_boolean().iter().enumerate() {
                    let m = lengths.next().ok_or("too many keep rows")?;
                    if k.ok_or("null keep")? {
                        result.kept += 1;
                        result.chars_kept += u32::from_le_bytes(m[..4].try_into().unwrap()) as u64;
                    } else if b.column(1).as_boolean().value(i) {
                        result.removed_with_exact_copy += 1;
                    }
                }
            }
            if lengths.next().is_some() {
                return Err(format!("{}: too few keep rows", f.path));
            }
            Ok((plan.sources[f.src].prio, result))
        })
        .collect::<Result<_, _>>()?;
    for (s, v) in rows {
        let t = &mut totals[s];
        t.kept += v.kept;
        t.chars_kept += v.chars_kept;
        t.drop_id_matches += v.drop_id_matches;
        t.dropped_ids += v.dropped_ids;
        t.dropped_blank += v.dropped_blank;
        t.dropped_decontam += v.dropped_decontam;
        t.decontam_matches += v.decontam_matches;
        t.removed_with_exact_copy += v.removed_with_exact_copy;
    }
    Ok(totals)
}

pub fn summary(plan: &Arc<Plan>, log: &Arc<Log>) -> Result<(), String> {
    let run = &plan.run;
    let rd = |p: PathBuf| -> Result<Value, String> {
        serde_json::from_str(&fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?).map_err(io)
    };
    let ms: Vec<Value> = (0..plan.maps.len()).into_par_iter().map(|t| rd(plan.map_p(t, ".json"))).collect::<Result<_, _>>()?;
    let bs: Vec<Value> = (0..plan.partitions).into_par_iter().map(|q| rd(plan.stage_p("bucket", q, ".json"))).collect::<Result<_, _>>()?;
    let ns_: Vec<Value> = (0..plan.partitions).into_par_iter().map(|q| rd(plan.stage_p("need", q, ".json"))).collect::<Result<_, _>>()?;
    let vs: Vec<Value> = (0..plan.partitions).into_par_iter().map(|q| rd(plan.stage_p("verify", q, ".json"))).collect::<Result<_, _>>()?;
    let gs: Vec<Value> = (0..plan.maps.len()).into_par_iter().map(|t| rd(plan.task_p("gather", t, ".json"))).collect::<Result<_, _>>()?;
    let cl = rd(run.join("cluster").join("stats.json"))?;
    let ss = rd(run.join("cluster").join("sim_stats.json"))?;
    // per-source map statistics
    let ns = plan.names.len();
    let mut short = vec![0u64; ns];
    let mut blanks = vec![0u64; ns];
    let mut seq_skipped = vec![0u64; ns];
    let mut nulls = vec![0u64; ns];
    let mut bytes = vec![0u64; ns];
    let mut words = vec![0u64; ns];
    let mut over = vec![(0u64, 0u64); ns];
    let mut scr = vec![[0u64; NCLS]; ns];
    for m in &ms {
        let s = plan.prio_of(m["doc0"].as_u64().unwrap());
        short[s] += m["short_docs"].as_u64().unwrap();
        seq_skipped[s] += m["seq_skipped"].as_u64().unwrap_or(0);
        blanks[s] += m["blank_text"].as_u64().unwrap_or(0);
        nulls[s] += m["null_text"].as_u64().unwrap();
        bytes[s] += m["bytes"].as_u64().unwrap();
        words[s] += m["words"].as_u64().unwrap();
        over[s].0 += m["docs_over_max_chars"].as_u64().unwrap_or(0);
        over[s].1 += m["docs_over_500k_chars"].as_u64().unwrap_or(0);
        if let Some(a) = m["script_docs"].as_array() {
            for (c, x) in a.iter().enumerate() {
                scr[s][c] += x.as_u64().unwrap_or(0);
            }
        }
    }
    let mut cl = cl;
    let rv = if plan.rep_verify { Some(rd(run.join("cluster").join("repverify.json"))?) } else { None };
    let final_counts = final_totals(plan)?;
    let kept = final_counts.iter().map(|x| x.kept).sum::<u64>();
    cl["kept"] = json!(kept);
    cl["removed"] = json!(plan.total - kept);
    if let Some(rv) = &rv {
        cl["clusters"] = rv["clusters"].clone();
    }
    let mut srcs = cl["sources"].as_array().unwrap().clone();
    for (s, v) in srcs.iter_mut().enumerate() {
        let counts = &final_counts[s];
        let k = counts.kept;
        v["removed_with_exact_copy"] = json!(counts.removed_with_exact_copy);
        let input = v["input"].as_u64().unwrap();
        v["removed_union_find"] = v["removed"].clone();
        v["kept"] = json!(k);
        v["removed"] = json!(input - k);
        v["chars_kept"] = json!(counts.chars_kept);
        v["removed_pct"] = json!(100.0 * (input - k) as f64 / input.max(1) as f64);
        v["blank_text"] = json!(blanks[s]);
        v["seq_skipped"] = json!(seq_skipped[s]);
        v["drop_id_matches"] = json!(counts.drop_id_matches);
        v["dropped_ids"] = json!(counts.dropped_ids);
        v["dropped_blank"] = json!(counts.dropped_blank);
        v["dropped_decontam"] = json!(counts.dropped_decontam);
        v["decontam_matches"] = json!(counts.decontam_matches);
        v["short_docs_exact_only"] = json!(short[s]);
        v["null_text"] = json!(nulls[s]);
        v["text_bytes"] = json!(bytes[s]);
        v["words"] = json!(words[s]);
        v["docs_over_max_chars"] = json!(over[s].0);
        v["docs_over_500k_chars"] = json!(over[s].1);
        if plan.per_class {
            v["script_docs"] = CLS_NAMES.iter().zip(scr[s]).map(|(n, x)| (n.to_string(), json!(x))).collect::<serde_json::Map<_, _>>().into();
        }
    }
    let mut groups = vec![0u64; nbands() + 1];
    let mut gdocs = vec![0u64; nbands() + 1];
    let mut gmax = vec![0u64; nbands() + 1];
    let mut big: Vec<Value> = Vec::new();
    for r in &bs {
        for b in 0..=nbands() {
            groups[b] += r["groups"][b].as_u64().unwrap();
            gdocs[b] += r["group_docs"][b].as_u64().unwrap();
            gmax[b] = gmax[b].max(r["group_max"][b].as_u64().unwrap());
        }
        big.extend(r["big"].as_array().unwrap().iter().cloned());
    }
    big.sort_by_key(|b| std::cmp::Reverse(b[0].as_u64().unwrap()));
    big.truncate(20);
    let max_rounds = vs.iter().map(|r| r["max_rounds"].as_u64().unwrap_or(0)).max().unwrap_or(0);
    // per-stage time and memory (stages.jsonl: one line per worker and stage)
    let mut stages: Vec<Value> = Vec::new();
    if let Ok(s) = fs::read_to_string(run.join("stages.jsonl")) {
        let lines: Vec<Value> = s.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
        for st in STAGES {
            let v: Vec<&Value> = lines.iter().filter(|l| l["stage"] == st).collect();
            if v.is_empty() {
                continue;
            }
            let s0 = v.iter().map(|l| l["start"].as_f64().unwrap()).fold(f64::MAX, f64::min);
            let s1 = v.iter().map(|l| l["end"].as_f64().unwrap()).fold(0.0, f64::max);
            let hw = v.iter().map(|l| l["peak_rss_mb"].as_f64().unwrap()).fold(0.0, f64::max);
            let hosts: std::collections::BTreeSet<String> = v.iter().map(|l| l["host"].as_str().unwrap().to_string()).collect();
            stages.push(json!({"stage": st, "wall_s": s1 - s0, "workers": v.len(), "hosts": hosts,
                "peak_rss_mb_per_worker": hw, "threads": v[0]["threads"], "slots": v[0]["slots"]}));
        }
    }
    let task_cpu = json!({"map_task_seconds_sum": sum_f(&ms, "seconds"), "bucket_task_seconds_sum": sum_f(&bs, "seconds"),
        "need_task_seconds_sum": sum_f(&ns_, "seconds"), "gather_task_seconds_sum": sum_f(&gs, "seconds"), "verify_task_seconds_sum": sum_f(&vs, "seconds")});
    let inter: serde_json::Map<String, Value> =
        ["map", "bucket", "need", "gather", "verify", "cluster", "simg", "sim"].iter().map(|d| (d.to_string(), json!(dir_bytes(&run.join(d))))).collect();
    let st = json!({
        "created": queue::now_str(),
        "run": run.display().to_string(),
        "params": rd(run.join("plan.json"))?["params"],
        "profile": if plan.options.v6 { "v6" } else if plan.options.marin { "marin" } else { "default" },
        "sig_bits": if plan.options.marin { 64 } else { plan.sig_bits }, "max_chars": plan.max_chars,
        "map_exempt": sum_u(&ms, "map_exempt"),
        "seq_skipped": seq_skipped.iter().sum::<u64>(),
        "total_docs": plan.total, "batch": plan.batch, "new_doc0": plan.new0, "append_to": plan.prev.as_ref().map(|p| p.display().to_string()),
        "redecide": plan.redecide,
        "kept": cl["kept"], "removed": cl["removed"], "clusters": cl["clusters"],
        "rep_verify": rv, "text_verify": plan.text_verify,
        "max_sim_to_kept_note": if plan.text_verify { json!("text containment of the removed doc in its representative (1.0 = exact)") } else { Value::Null },
        "union_find_note": if plan.rep_verify { json!("removed_by, dup_in, cluster_size_hist and top_clusters describe the union-find components before rep-verify") } else { Value::Null },
        "sources": srcs,
        "removed_by": cl["removed_by"], "dup_in": cl["dup_in"],
        "multi_cluster_sources": cl["multi_cluster_sources"],
        "cluster_size_hist": cl["cluster_size_hist"],
        "removed_sim_to_kept_hist": ss["removed_sim_to_kept_hist"],
        "top_clusters": cl["top_clusters"],
        "lsh": {"records": sum_u(&bs, "records"),
                "edges": cl["edges"],
                "unions": cl["unions"],
                "pairs_checked": sum_u(&vs, "pairs_checked"), "pairs_passed": sum_u(&vs, "pairs_passed"), "max_rounds_in_bucket": max_rounds,
                "min_sim": plan.min_sim, "min_eq": plan.min_eq,
                "doc": format!("band 0..{} = MinHash band ({}), {} = exact", nbands() - 1, layout_name(plan.lsh), nbands()),
                "groups_per_band": groups, "docs_in_groups_per_band": gdocs, "max_bucket_per_band": gmax, "biggest_buckets": big},
        "verify": {"buckets": sum_u(&ns_, "buckets_in"), "buckets_unique": sum_u(&ns_, "buckets_unique"),
                   "bucket_docs": sum_u(&ns_, "bucket_docs_in"), "bucket_docs_unique": sum_u(&ns_, "bucket_docs_unique"),
                   "signatures_shipped": sum_u(&ns_, "need_docs"), "docs_with_signature_needed": sum_u(&gs, "docs"),
                   "edges_written": sum_u(&vs, "edges_unique"), "edges_read_by_cluster": cl["edges_read"], "docs_with_edge": cl["touched"],
                   "sig_bytes_read_by_gather": sum_u(&gs, "sig_bytes_read")},
        "intermediate_bytes": inter,
        "stages": stages, "task_seconds": task_cpu, "cluster_seconds": cl["seconds"],
    });
    let mut st = st;
    for k in [
        "chars_kept",
        "chars_in",
        "blank_text",
        "null_text",
        "dropped_ids",
        "decontam_matches",
        "dropped_decontam",
        "drop_id_matches",
        "dropped_blank",
    ] {
        st[k] = json!(sum_u(&srcs, k));
    }
    if plan.options.lsh_only {
        st["verify"]["signatures_shipped"] = json!(0);
        st["verify"]["docs_with_signature_needed"] = json!(0);
        st["lsh"]["min_eq"] = Value::Null;
        st["lsh"]["min_sim"] = Value::Null;
    }
    if plan.options.marin {
        st["lsh"]["doc"] = json!("26 shared-namespace bands of 11, grouped in slot 0. Last slot is exact.");
    }
    if plan.per_class {
        st["lsh"]["min_sim_by"] = CLS_NAMES.iter().zip(plan.min_sim_c).map(|(n, v)| (n.to_string(), json!(v))).collect::<serde_json::Map<_, _>>().into();
        st["lsh"]["min_eq_by"] = CLS_NAMES.iter().zip(plan.min_eq_c).map(|(n, v)| (n.to_string(), json!(v))).collect::<serde_json::Map<_, _>>().into();
        st["lsh"]["text_cont_by"] = CLS_NAMES.iter().zip(plan.text_cont_c).map(|(n, v)| (n.to_string(), json!(v))).collect::<serde_json::Map<_, _>>().into();
        st["lsh"]["min_cont_by"] = CLS_NAMES.iter().zip(plan.min_cont_c).map(|(n, v)| (n.to_string(), json!(v))).collect::<serde_json::Map<_, _>>().into();
    }
    write_atomic(&run.join("summary.json"), serde_json::to_string_pretty(&st).unwrap().as_bytes())?;
    batch_manifest(plan, &cl)?;
    log.say(&format!("summary.json: docs {}, kept {}, removed {}", plan.total, cl["kept"], cl["removed"]));
    Ok(())
}

/// batch.json: this batch (doc range, mode, keep files written) and the list of every batch whose keep files together
/// label all docs (the earlier ones from the previous run's batch.json; a re-decided batch replaces them all)
fn batch_manifest(plan: &Plan, cl: &Value) -> Result<(), String> {
    let (a, mode) = if plan.prev.is_none() { (0, "first") } else if plan.redecide { (0, "redecide") } else { (plan.new0, "keep-earlier") };
    let written: Vec<Value> = write_tasks(&Arc::new(load_plan(&plan.run)?))
        .iter()
        .map(|w| {
            let f = &plan.files[w.fi];
            json!({"source": plan.sources[f.src].name, "path": f.path, "doc0": f.doc0, "rows": f.rows, "keep_file": w.out().display().to_string()})
        })
        .collect();
    let me = json!({"batch": plan.batch, "run": fs::canonicalize(&plan.run).map_err(io)?.display().to_string(), "mode": mode, "doc_range": [a, plan.total],
        "out_dir": plan.out_dir.display().to_string(), "keep_files": written.len(), "kept_total": cl["kept"], "docs_total": plan.total,
        "created": queue::now_str()});
    let mut batches: Vec<Value> = Vec::new();
    if let (Some(prev), false) = (&plan.prev, plan.redecide) {
        batches = match fs::read_to_string(prev.join("batch.json")) {
            Ok(x) => serde_json::from_str::<Value>(&x).map_err(io)?["batches"].as_array().cloned().unwrap_or_default(),
            Err(_) => {
                // a run made before batch.json existed: one first batch
                let pp = load_plan(prev)?;
                vec![json!({"batch": pp.batch, "run": prev.display().to_string(), "mode": "first", "doc_range": [0, pp.total],
                    "out_dir": pp.out_dir.display().to_string()})]
            }
        };
    }
    batches.push(me.clone());
    let j = json!({"this": me, "batches": batches, "files": written,
        "doc": "doc ids are stable across batches (append-only ranges); keep files of all batches together label every doc once"});
    write_atomic(&plan.run.join("batch.json"), serde_json::to_string_pretty(&j).unwrap().as_bytes())
}

/// global doc id -> (source, file, row)
pub fn locate(plan: &Plan, d: u64) -> Option<(String, String, u64)> {
    plan.files.iter().find(|f| f.rows > 0 && d >= f.doc0 && d < f.doc0 + f.rows).map(|f| (plan.sources[f.src].name.clone(), f.path.clone(), d - f.doc0))
}

#[cfg(test)]
mod tests {
    use super::*;
    /// tests that use the global shingle mode run one at a time
    static MODE_LOCK: Mutex<()> = Mutex::new(());
    #[test]
    fn lower_sigma() {
        let mut o = String::new();
        py_lower("ΑΣ Σ ΑΣΑ İx", &mut o);
        assert_eq!(o, "ας σ ασα i\u{307}x");
    }
    #[test]
    fn words() {
        let _g = MODE_LOCK.lock().unwrap();
        let mut sc = Scratch::default();
        let d = process("Hello, 세계! 2024년 3.5% a_b ①", &mut sc);
        assert_eq!(sc.wbuf, "hello 세계 0년 0 0 a b ①");
        assert_eq!(d.nwords, 8);
        assert!(d.sig.is_some());
        assert_eq!(fmix32(0), 0);
    }
    #[test]
    fn sig_bits() {
        assert_eq!(min_eq_of(0.7, 32), 79);
        assert_eq!(min_eq_of(0.7, 16), 79);
        assert_eq!(min_eq_of(0.7, 8), 79);
        assert_eq!(min_eq_of(0.5, 8), 57);
        let a: Vec<u8> = (0..448).map(|i| i as u8).collect();
        let mut b = a.clone();
        assert_eq!(eq_sig(&a, &b, 32), 112);
        b[5] ^= 1;
        b[100] ^= 1;
        assert_eq!(eq_sig(&a, &b, 32), 110);
        assert_eq!(eq_sig(&a[..224], &b[..224], 16), 110);
        assert_eq!(eq_sig(&a[..112], &b[..112], 8), 110);
        let mut o = Vec::new();
        put_sig(&a, 32, 16, &mut o);
        assert_eq!(&o[..4], &[0, 1, 4, 5]);
        assert_eq!(sim_of(112, 8), 1.0);
        assert_eq!(sim_of(0, 8), 0.0);
    }
    /// BENCH_FILE=<jsonl of {"text": ...}> cargo test --release bench_shingle -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bench_shingle() {
        let _g = MODE_LOCK.lock().unwrap();
        let path = std::env::var("BENCH_FILE").unwrap();
        let docs: Vec<String> = std::fs::read_to_string(path).unwrap().lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap()["text"].as_str().unwrap_or("").to_string()).collect();
        let chars: usize = docs.iter().map(|d| d.chars().count()).sum();
        for (name, sh, fh) in [("word5-b2b", SH_WORD, false), ("word5-fnv", SH_WORD, true), ("char5-b2b", SH_CHAR, false), ("char5-fast", SH_CHAR, true)] {
            set_mode(sh, true, true);
            set_fast_hash(fh);
            set_fast_word(fh);
            let mut sc = Scratch::default();
            let t = Instant::now();
            let mut nsh = 0usize;
            let mut all: Vec<Vec<u32>> = Vec::new();
            for d in &docs {
                let o = process_cap(d, &mut sc, 0);
                if o.sig.is_some() {
                    nsh += sc.hs.len();
                    all.push(sc.hs.clone());
                }
            }
            let tot = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let mut x = 0u32;
            for h in &all {
                x ^= minhash(h)[0];
            }
            let mh = t.elapsed().as_secs_f64();
            println!("{name}: docs {} chars {chars} shingles {nsh} total {tot:.2}s minhash {mh:.2}s other(normalize+hash) {:.2}s  [{x}]", docs.len(), tot - mh);
        }
        set_mode(SH_WORD, false, false);
    }

    fn class_of_ref(s: &str) -> u8 {
        let t = tabs();
        let mut n = [0u64; NCLS];
        for c in s.chars() {
            let k = script_of(c, t.cls(c));
            if k != 255 {
                n[k as usize] += 1;
            }
        }
        let w = [n[0] / 3, n[1], n[2], n[3]];
        let mut best = 0;
        for i in 1..NCLS {
            if w[i] > w[best] {
                best = i;
            }
        }
        best as u8
    }

    #[test]
    fn class_of_fast_path() {
        let mut all: String = (0u8..128).map(|b| b as char).collect();
        all.push_str("한국어 텍스트 abc 中文 日本語 ไทย ΣΊΣΥΦΟΣ é ü ß _x_ 123 \u{10FFFF} 𠀀 ");
        let mut v: Vec<String> = vec![all.clone(), String::new()];
        for i in 0..128u8 {
            v.push(format!("{}가{}a{}中", i as char, i as char, i as char));
        }
        let mut x = 12345u64;
        for _ in 0..3000 {
            let mut t = String::new();
            for _ in 0..40 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let pick = (x >> 33) as u32;
                let c = match pick % 4 {
                    0 => char::from_u32(pick % 128).unwrap(),
                    1 => char::from_u32(0xAC00 + pick % 11172).unwrap(),
                    2 => char::from_u32(0x4E00 + pick % 20000).unwrap(),
                    _ => char::from_u32(0x80 + pick % 0x2F00).unwrap_or('x'),
                };
                t.push(c);
            }
            v.push(t);
        }
        for t in &v {
            let mut low = String::new();
            py_lower(t, &mut low);
            assert_eq!(class_of(t), class_of_ref(t), "{t:?}");
            assert_eq!(class_of(&low), class_of_ref(&low), "{low:?}");
        }
    }

    #[test]
    #[ignore]
    fn bench_text_grams() {
        let _g = MODE_LOCK.lock().unwrap();
        let path = std::env::var("BENCH_FILE").unwrap();
        let docs: Vec<String> = std::fs::read_to_string(path).unwrap().lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap()["text"].as_str().unwrap_or("").to_string()).collect();
        set_mode(SH_AUTO, true, true);
        set_fast_hash(true);
        let (mut low, mut buf) = (String::new(), String::new());
        let t = Instant::now();
        for d in &docs {
            py_lower(d, &mut low);
        }
        let tl = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut k = 0u64;
        for d in &docs {
            py_lower(d, &mut low);
            k += class_of(&low) as u64;
        }
        let tc = t.elapsed().as_secs_f64() - tl;
        let t = Instant::now();
        let mut x = 0u64;
        for d in &docs {
            let (c, s, h) = text_grams(d, &mut low, &mut buf);
            x = x.wrapping_mul(31).wrapping_add(h.iter().fold(c as u64 * 7 + s as u64, |a, &v| a.wrapping_mul(1_000_003).wrapping_add(v as u64)));
        }
        let tt = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut sc = Scratch::default();
        let mut y = 0u64;
        for d in &docs {
            if let Some(sg) = process_cap(d, &mut sc, 0).sig {
                y = y.wrapping_add(sg[0] as u64);
            }
        }
        let tp = t.elapsed().as_secs_f64();
        println!("text_grams: lower {tl:.2}s class {tc:.2}s total {tt:.2}s [{x} {k}] | map process_cap {tp:.2}s [{y}]");
        set_mode(SH_WORD, false, false);
    }

    #[test]
    fn lsh_layouts() {
        let _g = MODE_LOCK.lock().unwrap();
        set_lsh(1);
        let g = lsh_groups();
        assert_eq!((g.len(), exact_band(), local_bits()), (32, 32, 26));
        let mut cnt = [0; NPERM];
        for b in g {
            assert_eq!(b.len(), 7);
            b.iter().for_each(|&x| cnt[x] += 1);
        }
        assert!(cnt.iter().all(|&c| c == 2));
        let v: Vec<u32> = (0..NPERM as u32).collect();
        assert_eq!(sig_band_keys(&v).len(), 32);
        set_lsh(0);
        assert_eq!((nbands(), exact_band(), local_bits()), (14, 14, 28));
        assert_eq!(sig_band_keys(&v)[3], band_key(3, &v[24..32]));
    }

    #[test]
    fn fused_matches_uncut_prefix() {
        let _g = MODE_LOCK.lock().unwrap();
        set_mode(SH_AUTO, true, true);
        set_fast_word(true);
        for fast in [true, false] {
            set_fast_hash(fast);
            for s in [
                "One 2 ...3	4 56 7 89",
                "İΣΣ ẞ Σ ΣΣ ΣΣΣ",
                "안녕하세요가나다 서울의 하늘",
                "全角１　中文句子！",
                "foo\u{1c}BAR 42",
                "",
            ] {
                let a = process_cap(s, &mut Scratch::default(), 0);
                let b = process_cap(s, &mut Scratch::default(), s.len() + 1);
                assert_eq!((a.exact, a.len, a.nwords, a.cls, a.sig), (b.exact, b.len, b.nwords, b.cls, b.sig));
            }
        }
        set_fast_word(false);
        set_mode(SH_WORD, false, false);
    }

    #[test]
    fn fast_word_same_shingles() {
        let _g = MODE_LOCK.lock().unwrap();
        let mut sc = Scratch::default();
        let texts = [
            "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog again 2026, 12-12!",
            "  Hello   WORLD  ΣΊΣΥΦΟΣ was here in 1999 and 2000 and 1999 and 2000 and 1999 too ",
            "서울시는 오늘 새 정책을 발표했다 2026년 12월 서울시는 오늘 새 정책을 발표했다",
            "a b c d",
            "",
        ];
        for keep in [false, true] {
            for t in texts {
                set_mode(SH_WORD, keep, false);
                set_fast_word(false);
                let o1 = process_cap(t, &mut sc, 0);
                let h1 = sc.hs.clone();
                set_fast_word(true);
                let o2 = process_cap(t, &mut sc, 0);
                let h2 = sc.hs.clone();
                assert_eq!((o1.nwords, o1.sig.is_some(), o1.exact, o1.len), (o2.nwords, o2.sig.is_some(), o2.exact, o2.len), "{t}");
                if o1.sig.is_some() {
                    // same equality pattern between shingles (so the same shingle sets up to renaming)
                    assert_eq!(h1.len(), h2.len(), "{t}");
                    for i in 0..h1.len() {
                        for j in 0..h1.len() {
                            assert_eq!(h1[i] == h1[j], h2[i] == h2[j], "{t} {i} {j}");
                        }
                    }
                }
            }
        }
        // minhash: every SIMD path gives the same signature
        let hs: Vec<u32> = (0..1000u32).map(|i| fmix32(i.wrapping_mul(2654435761))).collect();
        let mut s0 = [u32::MAX; NPERM];
        mh_body(&hs, &mut s0);
        assert_eq!(minhash(&hs), s0);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f") {
            let mut s2 = [u32::MAX; NPERM];
            unsafe { mh_avx512(&hs, &mut s2) };
            assert_eq!(s2, s0);
        }
        set_fast_word(false);
        set_mode(SH_WORD, false, false);
    }

    #[test]
    fn fast_hash_same_shingles() {
        let _g = MODE_LOCK.lock().unwrap();
        let mut sc = Scratch::default();
        for keep in [false, true] {
            for t in ["  서울시는 오늘  새 정책을\n발표 2026년 12월 ", "北京 今天 发布了 新的 政策 123", "a b"] {
                set_mode(SH_CHAR, keep, true);
                set_fast_hash(false);
                let o1 = process_cap(t, &mut sc, 0);
                let n1 = sc.hs.len();
                set_fast_hash(true);
                let o2 = process_cap(t, &mut sc, 0);
                assert_eq!((o1.nwords, o1.sig.is_some(), n1), (o2.nwords, o2.sig.is_some(), sc.hs.len()), "{t}");
                let cps: Vec<u32> = sc.cps.clone();
                let s: String = cps.iter().map(|&c| char::from_u32(c).unwrap()).collect();
                set_fast_hash(false);
                process_cap(t, &mut sc, 0);
                assert_eq!(s, sc.wbuf, "{t}");
            }
        }
        set_mode(SH_WORD, false, false);
    }

    #[test]
    fn text_verify_grams() {
        let _g = MODE_LOCK.lock().unwrap();
        set_mode(SH_WORD, false, false);
        let (mut l, mut b) = (String::new(), String::new());
        // Korean / spaced text: whitespace 3-grams; a contained article reaches 1.0 in its longer copy
        let a = "서울시는 오늘 새로운 교통 정책을 발표했다 시민들의 반응은 엇갈렸다";
        let full = format!("[속보] {a} 관련기사 많이 본 뉴스 1위 2위 3위");
        let (ca, sa, ha) = text_grams(a, &mut l, &mut b);
        let (cb, sb, hb) = text_grams(&full, &mut l, &mut b);
        assert_eq!((ca, cb, sa, sb), (1, 1, 0, 0));
        assert_eq!(ha.len(), 7);
        assert_eq!(text_cont(&ha, sa, &hb, sb), 1.0);
        assert!(text_cont(&hb, sb, &ha, sa) < 0.75);
        // Chinese: 5-character windows
        let (cz, _, hz) = text_grams("北京今天发布了新的交通政策", &mut l, &mut b);
        assert_eq!((cz, hz.len()), (2, 9));
        // short text: one gram
        assert_eq!(text_grams("Hello  World", &mut l, &mut b).2, vec![b2b32(b"hello world")]);
        // cap: sampled hashes, containment at the coarser level
        let big: String = (0..20000).map(|i| format!("w{i} ")).collect();
        let (_, s, h) = text_grams(&big, &mut l, &mut b);
        assert!(s > 0 && h.len() <= TEXT_CAP && h.iter().all(|x| x & ((1 << s) - 1) == 0));
        let half: String = (0..10000).map(|i| format!("w{i} ")).collect();
        let (_, s2, h2) = text_grams(&half, &mut l, &mut b);
        assert!(text_cont(&h2, s2, &h, s) > 0.99);
    }

    #[test]
    fn modes() {
        let _g = MODE_LOCK.lock().unwrap();
        let mut sc = Scratch::default();
        set_mode(SH_CHAR, false, false);
        let d = process("Ab  12 34\nx", &mut sc);
        assert_eq!(sc.wbuf, "ab 0 0 x");
        assert_eq!(d.nwords, 8);
        assert!(d.sig.is_some());
        set_mode(SH_CHAR, true, false);
        let d = process("Ab 12", &mut sc);
        assert_eq!(sc.wbuf, "ab 12");
        assert_eq!(d.nwords, 5);
        let d = process("世界你好", &mut sc);
        assert!(d.sig.is_none());
        set_mode(SH_WORD, true, false);
        process("Call 010-1234 now please ok", &mut sc);
        assert_eq!(sc.wbuf, "call 010 1234 now please ok");
        set_mode(SH_AUTO, true, false);
        let d = process("서울에서 열린 회의에 참석했다", &mut sc);
        assert_eq!((d.cls, d.nwords), (1, 16));
        let d = process("This is an English sentence with 서울", &mut sc);
        assert_eq!((d.cls, d.nwords), (0, 7));
        let d = process("东京は日本の首都です", &mut sc);
        assert_eq!(d.cls, 2);
        assert!(d.sig.is_some());
        set_mode(SH_WORD, false, false);
        // containment: a (10 shingles) inside b (30): J = 10/30
        let j = 10.0 / 30.0;
        assert!((cont_in(j, 14, 34) - 1.0).abs() < 1e-9);
        assert!((cont_in(j, 34, 14) - 1.0 / 3.0).abs() < 1e-9);
        assert!((cont_est(j, 34, 14) - 1.0).abs() < 1e-9);
        assert_eq!(cont_est(0.2, 14, 1000), 0.0);
    }
    #[test]
    fn union_find() {
        let p: Vec<AtomicU64> = (0..10).map(AtomicU64::new).collect();
        assert!(union_a(&p, 5, 3));
        assert!(union_a(&p, 9, 5));
        assert!(!union_a(&p, 3, 9));
        assert!(union_a(&p, 7, 8));
        assert_eq!(find_a(&p, 9), 3);
        assert_eq!(find_a(&p, 8), 7);
    }
}
