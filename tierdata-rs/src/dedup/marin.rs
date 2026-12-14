// Marin datakit compatibility. See scripts/marin_reference.py for the independent oracle.
use super::sketch::{MinHash, K};
use super::*;
use std::borrow::Cow;
use std::cmp::Reverse;

#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExactKey {
    #[default]
    Norm64,
    Raw128,
    Id,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Options {
    pub marin: bool,
    pub v6: bool,
    pub minhash: MinHash,
    pub minhash_seed: Option<u64>,
    #[serde(skip)]
    coeff: OnceLock<Box<[u128; 286]>>,
    #[serde(skip)]
    limbs: OnceLock<Box<[[u64; 288]; 3]>>,
    pub word_bands: Option<(usize, usize)>,
    pub seq_guard: bool,
    pub bucket_sources: Vec<String>,
    pub clean: bool,
    pub lsh_only: bool,
    pub word3: bool,
    pub split: bool,
    pub exact_key: ExactKey,
    pub max_ws_run: usize,
    pub verify_doc_cap: usize,
    pub verify_cluster_cap: usize,
    pub drop_blank: bool,
    pub decontam_index: Option<PathBuf>,
    pub decontam_digest: Option<u64>,
    pub drop_ids: Option<PathBuf>,
}

impl Options {
    pub fn parse(m: &HashMap<String, String>) -> Result<Self, String> {
        let mode = |key: &str, yes: &str, no: &str, default: bool| match m.get(key) {
            None => Ok(default),
            Some(v) if v == yes => Ok(true),
            Some(v) if v == no => Ok(false),
            Some(v) => Err(format!("--{key} {yes}|{no} (got {v})")),
        };
        let size = |key: &str, default| {
            m.get(key).map_or(Ok(default), |v| {
                v.parse().map_err(|_| format!("invalid --{key} {v}"))
            })
        };
        let v6 = m.get("profile").is_some_and(|v| v == "v6");
        let marin = match m.get("profile").map(String::as_str) {
            None | Some("default") => false,
            Some("marin" | "v6") => true,
            _ => return Err("--profile default|marin|v6".into()),
        };
        if m.contains_key("keep-blank") && m.contains_key("drop-blank") {
            return Err("--drop-blank conflicts with --keep-blank".into());
        }
        let minhash = match m.get("minhash").map(String::as_str) {
            None if v6 => MinHash::Oph,
            None | Some("perm") => MinHash::Perm,
            Some("oph") => MinHash::Oph,
            Some("superminhash") => MinHash::SuperMinHash,
            _ => return Err("--minhash perm|oph|superminhash".into()),
        };
        if !marin && (m.contains_key("minhash") || m.contains_key("word-bands")) {
            return Err("--minhash and --word-bands require --profile marin or v6".into());
        }
        let word_bands = if let Some(v) = m.get("word-bands") {
            if !matches!(m.get("shingle").map(String::as_str), Some("auto" | "word5")) {
                return Err("--word-bands requires --shingle auto or word5".into());
            }
            let (b, r) = v.split_once('x').ok_or("--word-bands BxR")?;
            let (b, r) = (
                b.parse::<usize>().map_err(|_| "bad band count")?,
                r.parse::<usize>().map_err(|_| "bad row count")?,
            );
            if b == 0 || r == 0 || b > K / r {
                return Err("word band product must be 1..=286".into());
            }
            Some((b, r))
        } else {
            None
        };
        let exact_key = match m.get("exact-key").map(String::as_str) {
            None if marin => ExactKey::Raw128,
            None | Some("norm64") => ExactKey::Norm64,
            Some("raw128") => ExactKey::Raw128,
            Some("id") => ExactKey::Id,
            _ => return Err("--exact-key norm64|raw128|id".into()),
        };
        let decontam_index = m
            .get("decontam-index")
            .map(fs::canonicalize)
            .transpose()
            .map_err(io)?;
        if decontam_index.is_some() && !v6 {
            return Err("--decontam-index requires --profile v6".into());
        }
        let options = Self {
            decontam_digest: decontam_index
                .as_ref()
                .map(|p| fs::read(p.join("index.json")).map(|v| b2b64(&v)))
                .transpose()
                .map_err(io)?,
            decontam_index,
            marin,
            v6,
            minhash,
            minhash_seed: match m.get("minhash-seed") {
                Some(s) if marin && minhash == MinHash::Perm => {
                    Some(s.parse().map_err(|_| "invalid permutation seed")?)
                }
                Some(_) => return Err("seed requires Marin permutations".into()),
                None => None,
            },
            coeff: OnceLock::new(),
            limbs: OnceLock::new(),
            word_bands,
            seq_guard: mode("seq-guard", "on", "off", false)?,
            exact_key,
            clean: mode("clean", "marin", "default", marin)?,
            lsh_only: mode("edge", "lsh-only", "signature", marin)?,
            word3: mode("text-ngram", "marin", "default", marin)?,
            split: mode("big-split", "marin", "default", marin)?,
            max_ws_run: size("max-ws-run", 0)?,
            verify_doc_cap: size("verify-doc-cap", if marin { 8 << 20 } else { 0 })?,
            verify_cluster_cap: size("verify-cluster-cap", if marin { 256 << 20 } else { 0 })?,
            drop_blank: (marin && !m.contains_key("keep-blank")) || m.contains_key("drop-blank"),
            bucket_sources: if v6 && !m.contains_key("exempt-col") {
                include_str!("v6_exempt.txt")
                    .lines()
                    .map(str::to_owned)
                    .collect()
            } else {
                Vec::new()
            },
            drop_ids: m
                .get("drop-ids")
                .map(|p| fs::canonicalize(p).map_err(|e| format!("{p}: {e}")))
                .transpose()?,
        };
        if marin
            && (!options.lsh_only
                || m.contains_key("sig-bits")
                || m.contains_key("lsh")
                || m.contains_key("digits"))
        {
            return Err(
                "Marin profiles use digits keep, 64-bit signatures and --edge lsh-only".into(),
            );
        }
        Ok(options)
    }
    pub fn bucket_exempt(&self, bucket: &str) -> bool {
        let end = bucket
            .match_indices('/')
            .nth(1)
            .map_or(bucket.len(), |(i, _)| i);
        self.bucket_sources
            .binary_search_by(|s| s.as_str().cmp(&bucket[..end]))
            .is_ok()
    }
    pub fn solver(&self) -> bool {
        self.marin
            || self.word3
            || self.split
            || self.verify_doc_cap != 0
            || self.verify_cluster_cap != 0
    }
    pub fn wide(&self) -> bool {
        self.exact_key != ExactKey::Norm64
    }
}

// XXH3's C API returns a pair in low/high order, not the platform u128 ABI.
#[repr(C)]
struct Hash128 {
    low: u64,
    high: u64,
}
#[link(name = "libxxhash.so.0", kind = "dylib", modifiers = "+verbatim")]
extern "C" {
    fn XXH3_64bits(input: *const u8, len: usize) -> u64;
    fn XXH3_128bits(input: *const u8, len: usize) -> Hash128;
}

fn hash(b: &[u8]) -> u64 {
    unsafe { XXH3_64bits(b.as_ptr(), b.len()) }
}

pub(super) fn identity(s: &str) -> u128 {
    let h = unsafe { XXH3_128bits(s.as_ptr(), s.len()) };
    (h.high as u128) << 64 | h.low as u128
}

pub(super) fn prefix(s: &str, n: usize) -> &str {
    if n == 0 || n >= s.len() {
        return s;
    }
    s.char_indices().nth(n).map_or(s, |(i, _)| &s[..i])
}

pub(super) fn space(c: char) -> bool {
    crate::pystr::is_py_whitespace(c)
}

pub(super) fn compact(s: &str, cap: usize) -> Cow<'_, str> {
    if cap == 0 {
        return Cow::Borrowed(s);
    }
    let mut run = 0;
    Cow::Owned(
        s.chars()
            .filter(|&c| {
                run = if space(c) { run + 1 } else { 0 };
                run <= cap
            })
            .collect(),
    )
}

pub(super) fn clean(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut pending = false;
    if s.is_ascii() && !scalar_only() {
        for b in s.bytes() {
            if b.is_ascii_punctuation() {
                continue;
            }
            // Rust u8::is_ascii_whitespace omits vertical tab, unlike char.
            if b == b' ' || (9..=13).contains(&b) {
                pending = !out.is_empty();
                continue;
            }
            if pending {
                out.push(' ');
                pending = false;
            }
            out.push(b.to_ascii_lowercase() as char);
        }
        return out;
    }
    for c in s.to_lowercase().chars() {
        if c.is_ascii_punctuation() {
            continue;
        }
        if c.is_whitespace() {
            pending = !out.is_empty();
            continue;
        }
        if pending {
            out.push(' ');
            pending = false;
        }
        out.push(c);
    }
    out
}

// rand_core 0.6 SeedableRng::seed_from_u64(42) and rand_pcg 0.3 Pcg64.
// PCG32 expands the seed to 32 bytes. Pcg64 advances before each XSL-RR output.
fn coefficients(opt: &Options) -> &[u128; 286] {
    opt.coeff.get_or_init(|| {
        let mut seed = opt.minhash_seed.unwrap_or(42);
        let mut half = || {
            let mut b = [0; 16];
            for slot in b.chunks_exact_mut(4) {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(11634580027462260723);
                let x = (((seed >> 18) ^ seed) >> 27) as u32;
                slot.copy_from_slice(&x.rotate_right((seed >> 59) as u32).to_le_bytes());
            }
            u128::from_le_bytes(b)
        };
        let mut state = half();
        let inc = half() | 1;
        state = state.wrapping_add(inc);
        let mut next = || {
            state = state
                .wrapping_mul(47026247687942121848144207491837523525)
                .wrapping_add(inc);
            (((state >> 64) ^ state) as u64).rotate_right((state >> 122) as u32) as u128
        };
        next();
        Box::new(std::array::from_fn(|_| next() | (next() << 64) | 1))
    })
}

// Opt-in cumulative worker time. Reading the clock once per phase keeps the
// instrumented and uninstrumented inner loops identical.
static TIMES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
pub(super) fn timer() -> Option<std::time::Instant> {
    static ON: OnceLock<bool> = OnceLock::new();
    ON.get_or_init(|| std::env::var_os("TIERDATA_MARIN_TIMERS").is_some())
        .then(std::time::Instant::now)
}
pub(super) fn tick(start: Option<std::time::Instant>, i: usize) {
    if let Some(t) = start {
        TIMES[i].fetch_add(
            t.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}
pub(super) fn report_times(marin: bool) {
    if timer().is_some() {
        eprintln!(
            "{} cumulative worker seconds {:?}",
            if marin {
                "Marin [decode,clean,xxh3,sort,minima,bands]"
            } else {
                "v5 [decode,norm,class,shingles,minima,bands]"
            },
            TIMES
                .each_ref()
                .map(|x| x.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9)
        );
    }
}

fn scalar(h: &[u64], opt: &Options) -> [u64; 286] {
    let mut sig = [u64::MAX; 286];
    let coeff = coefficients(opt);
    for &x in h {
        for (v, &a) in sig.iter_mut().zip(coeff) {
            *v = (*v).min((a.wrapping_mul(x as u128) >> 64) as u64);
        }
    }
    sig
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ifma(h: &[u64], opt: &Options) -> [u64; 286] {
    use std::arch::x86_64::*;
    // Base 2^52 limbs, padded to 6 blocks of six independent vectors.
    // IFMA ignores the upper 12 bits of each input lane.
    let a = opt.limbs.get_or_init(|| {
        let c = coefficients(opt);
        Box::new(std::array::from_fn(|k| {
            std::array::from_fn(|i| (c[i % 286] >> (k * 52)) as u64)
        }))
    });
    let zero = _mm512_setzero_si512();
    let mut result = [0u64; 288];
    for offset in (0..288).step_by(48) {
        let block = |k: usize| -> [__m512i; 6] {
            std::array::from_fn(|i| _mm512_loadu_si512(a[k].as_ptr().add(offset + 8 * i).cast()))
        };
        let (lo, mid, hi) = (block(0), block(1), block(2));
        let mut best = [_mm512_set1_epi64(-1); 6];
        for &x in h {
            let u = _mm512_set1_epi64(x as i64);
            let v = _mm512_set1_epi64((x >> 52) as i64);
            for i in 0..6 {
                // Only product bits [64,128) survive. The carry from the
                // middle limb must be added, not ORed into the high limb.
                let mut m = _mm512_madd52hi_epu64(zero, lo[i], u);
                m = _mm512_madd52lo_epu64(m, mid[i], u);
                m = _mm512_madd52lo_epu64(m, lo[i], v);
                let mut t = _mm512_madd52hi_epu64(zero, mid[i], u);
                t = _mm512_madd52hi_epu64(t, lo[i], v);
                t = _mm512_madd52lo_epu64(t, hi[i], u);
                t = _mm512_madd52lo_epu64(t, mid[i], v);
                let y = _mm512_add_epi64(_mm512_srli_epi64::<12>(m), _mm512_slli_epi64::<40>(t));
                best[i] = _mm512_min_epu64(best[i], y);
            }
        }
        for (i, b) in best.into_iter().enumerate() {
            _mm512_storeu_si512(result.as_mut_ptr().add(offset + 8 * i).cast(), b);
        }
    }
    result[..286].try_into().unwrap()
}

fn scalar_only() -> bool {
    static SCALAR: OnceLock<bool> = OnceLock::new();
    *SCALAR.get_or_init(|| std::env::var_os("TIERDATA_MARIN_SCALAR").is_some())
}

fn minima(h: &[u64], opt: &Options) -> [u64; 286] {
    #[cfg(target_arch = "x86_64")]
    {
        static SIMD: OnceLock<bool> = OnceLock::new();
        if *SIMD.get_or_init(|| {
            !scalar_only()
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512ifma")
        }) {
            // Both required CPU features were checked above.
            return unsafe { ifma(h, opt) };
        }
    }
    scalar(h, opt)
}

#[test]
fn exact_products() {
    let opt = &Options::default();
    let mut xs = vec![0, 1, (1 << 52) - 1, 1 << 52, 1 << 63, u64::MAX];
    xs.extend(coefficients(opt).iter().map(|a| *a as u64));
    for &x in &xs {
        assert_eq!(minima(&[x], opt), scalar(&[x], opt));
    }
    for chunk in xs[1..].chunks(29) {
        assert_eq!(minima(chunk, opt), scalar(chunk, opt));
    }
}

pub(super) fn bands(s: &str, word: bool, opt: &Options) -> Vec<u64> {
    let t = timer();
    let mut h = Vec::with_capacity(if word { s.len() / 5 } else { s.len() });
    if word {
        // CleanText has already materialized canonical single spaces.
        let normalized;
        let text = if opt.clean {
            s
        } else {
            normalized = s.split_whitespace().collect::<Vec<_>>().join(" ");
            &normalized
        };
        let mut starts = std::iter::once(0).chain(text.match_indices(' ').map(|(i, _)| i + 1));
        for end in text
            .match_indices(' ')
            .map(|(i, _)| i)
            .skip(4)
            .chain(std::iter::once(text.len()))
        {
            h.push(hash(&text.as_bytes()[starts.next().unwrap()..end]));
        }
    } else {
        let mut starts = s.char_indices();
        for (end, _) in s
            .char_indices()
            .skip(5)
            .chain(std::iter::once((s.len(), ' ')))
        {
            let start = starts.next().map_or(0, |x| x.0);
            h.push(hash(&s.as_bytes()[start..end]));
        }
    }
    // Repeated shingles have the same permuted minima.
    tick(t, 2);
    let t = timer();
    if opt.minhash == MinHash::Perm {
        if scalar_only() || h.len() > 65536 {
            h.sort_unstable();
            h.dedup();
        } else {
            // A cache miss (including a collision) only repeats a min operation.
            // A hit must compare all 64 bits. Zero is always passed through.
            let mask = h.len().next_power_of_two() - 1;
            let mut seen = vec![0u64; mask + 1];
            h.retain(|&x| {
                let slot = &mut seen[x as usize & mask];
                let keep = x == 0 || *slot != x;
                *slot = x;
                keep
            });
        }
    }
    tick(t, 3);
    let t = timer();
    let sig = match opt.minhash {
        MinHash::Perm => minima(&h, opt),
        MinHash::Oph => sketch::oph(&h),
        MinHash::SuperMinHash => sketch::superminhash(&h),
    };
    tick(t, 4);
    let t = timer();
    let (bands, rows) = if word {
        opt.word_bands.unwrap_or((26, 11))
    } else {
        (26, 11)
    };
    let keys = sig
        .chunks_exact(rows)
        .take(bands)
        .map(|chunk| hash(u64s_bytes(chunk)))
        .collect();
    tick(t, 5);
    keys
}

fn grams(s: &str, n: usize) -> Vec<u64> {
    static FOLDS: OnceLock<HashMap<char, &str>> = OnceLock::new();
    let folds = FOLDS.get_or_init(|| {
        include_str!("folds.tsv")
            .lines()
            .map(|s| {
                let (k, v) = s.split_once('\t').unwrap();
                (k.chars().next().unwrap(), v)
            })
            .collect()
    });
    let mut folded = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii() {
            folded.push(c.to_ascii_lowercase());
        } else if let Some(f) = folds.get(&c) {
            folded.push_str(f);
        } else {
            folded.extend(c.to_lowercase());
        }
    }
    let words: Vec<_> = folded.split(space).filter(|x| !x.is_empty()).collect();
    if words.is_empty() {
        return vec![];
    }
    let mut g: Vec<_> = words
        .windows(n.min(words.len()))
        .map(|w| hash(w.join(" ").as_bytes()))
        .collect();
    g.sort_unstable();
    g.dedup();
    g
}

// Materialize text and index one bounded batch of gram arrays at a time.
pub(super) fn encode(pl: &Plan, doc: u64, raw: &str, view: &str) -> Vec<u8> {
    let s = if pl.options.marin || pl.options.split {
        prefix(view, 64 << 20)
    } else {
        view
    };
    let mut out = Vec::with_capacity(24 + s.len());
    out.extend(doc.to_le_bytes());
    out.extend(identity(raw).to_le_bytes());
    out.extend(s.as_bytes());
    out
}

fn word(r: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(r[offset..offset + 8].try_into().unwrap())
}

fn split_key(size: u32, id: u128, s: &str) -> u64 {
    if size <= 100_000 {
        return 0;
    }
    let lowest = grams(s, 5).first().copied().unwrap_or_else(|| hash(b""));
    let sub = hash(format!("{id:032x}").as_bytes()) % 16;
    (lowest % size.div_ceil(100_000) as u64) * 16 + sub
}

pub(super) fn route(
    pl: &Plan,
    parts: &mut [Vec<u8>],
    root: u64,
    size: u32,
    compact: u64,
    encoded: &[u8],
) {
    let id = u128::from_le_bytes(encoded[8..24].try_into().unwrap());
    let s = std::str::from_utf8(&encoded[24..]).unwrap();
    let group = if pl.options.split {
        split_key(size, id, s)
    } else {
        0
    };
    let s = prefix(s, pl.options.verify_doc_cap);
    let out = &mut parts[pl.part_of_doc(root ^ fmix64(group))];
    for value in [root, group, compact, s.len() as u64] {
        out.extend(value.to_le_bytes());
    }
    out.extend(&encoded[..24]);
    out.extend(s.as_bytes());
}

struct Doc<'a> {
    key: (u64, u64),
    compact: u64,
    doc: u64,
    id: u128,
    chars: usize,
    text: &'a str,
}

#[derive(Default)]
struct Results {
    data: Vec<u8>,
    hist: [u64; 11],
    compared: u64,
    batches: usize,
}

fn candidates(i: usize, grams: &[u64], index: &HashMap<u64, Vec<usize>>) -> Vec<usize> {
    let mut probes: Vec<_> = grams.iter().map(|g| (index[g].len(), *g)).collect();
    if probes.iter().any(|p| p.0 <= 512) {
        probes.retain(|p| p.0 <= 512);
    }
    // NumPy argpartition leaves ties unspecified. Break them by gram, then survivor processing rank.
    if probes.len() > 32 {
        probes.select_nth_unstable(32);
        probes.truncate(32);
    }
    let mut shared = HashMap::new();
    for (_, g) in probes {
        for &owner in index[&g].iter().take_while(|&&j| j < i) {
            *shared.entry(owner).or_insert(0u32) += 1;
        }
    }
    let mut votes: Vec<_> = shared.into_iter().map(|(j, n)| (Reverse(n), j)).collect();
    if votes.len() > 32 {
        votes.select_nth_unstable(32);
        votes.truncate(32);
    }
    votes.sort_unstable();
    votes.into_iter().map(|(_, j)| j).collect()
}

fn overlap(a: &[u64], b: &[u64]) -> usize {
    let (mut i, mut j, mut count) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    count
}

impl Results {
    fn solve(&mut self, pl: &Plan, batch: &mut [Doc]) {
        if batch.is_empty() {
            return;
        }
        self.batches += 1;
        batch.sort_unstable_by_key(|d| (Reverse(d.chars), d.id, d.doc));
        let mut index: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut triples = Vec::new();
        let mut legacy = Vec::new();
        if batch.len() > 1 {
            for (i, d) in batch.iter().enumerate() {
                if pl.options.word3 {
                    let grams = grams(d.text, 3);
                    if batch.len() > 256 {
                        for &h in &grams {
                            index.entry(h).or_default().push(i);
                        }
                    }
                    triples.push(grams);
                } else {
                    legacy.push(text_grams(d.text, &mut String::new(), &mut String::new()));
                }
            }
        }
        let thresholds: Vec<f64> = batch
            .iter()
            .map(|d| {
                let cls = if pl.per_class {
                    class_of(d.text) as usize
                } else {
                    0
                };
                pl.text_cont_c[cls]
            })
            .collect();
        let mut removed = vec![false; batch.len()];
        for (i, d) in batch.iter().enumerate() {
            let mut winner = d.doc;
            let mut score = 1.;
            let indexed;
            let reps: &mut dyn Iterator<Item = usize> = if index.is_empty() {
                &mut (0..i)
            } else {
                indexed = candidates(i, &triples[i], &index);
                &mut indexed.into_iter()
            };
            for j in reps {
                if removed[j] {
                    continue;
                }
                self.compared += 1;
                let (v, thr) = if pl.options.word3 {
                    let a = &triples[i];
                    if a.is_empty() {
                        break;
                    }
                    (
                        overlap(a, &triples[j]) as f64 / a.len() as f64,
                        thresholds[i].max(thresholds[j]),
                    )
                } else {
                    let ((c, s, a), (k, t, b)) = (&legacy[i], &legacy[j]);
                    (
                        text_cont(a, *s, b, *t) as f64,
                        pl.text_cont_c[*c as usize].max(pl.text_cont_c[*k as usize]),
                    )
                };
                if v >= thr {
                    removed[i] = true;
                    winner = batch[j].doc;
                    score = v as f32;
                    self.hist[(score * 10.) as usize] += 1;
                    break;
                }
            }
            for value in [d.compact, d.doc, winner] {
                self.data.extend(value.to_le_bytes());
            }
            self.data
                .extend(half::f16::from_f32(score).to_bits().to_le_bytes());
        }
    }

    fn group(&mut self, pl: &Plan, docs: &mut [Doc]) {
        // cluster_verify flushes the existing buffer *after* exceeding the limit.
        // Only the final buffer is repacked into longest-first batches.
        let cap = pl.options.verify_cluster_cap;
        if cap == 0 {
            self.solve(pl, docs);
            return;
        }
        let (mut start, mut size) = (0, 0);
        for i in 0..docs.len() {
            if size > cap {
                self.solve(pl, &mut docs[start..i]);
                start = i;
                size = 0;
            }
            size += docs[i].chars;
        }
        if size > cap {
            docs[start..].sort_unstable_by_key(|d| (Reverse(d.chars), d.id, d.doc));
            size = 0;
            for i in start..docs.len() {
                if i > start && size + docs[i].chars > cap {
                    self.solve(pl, &mut docs[start..i]);
                    start = i;
                    size = 0;
                }
                size += docs[i].chars;
            }
        }
        self.solve(pl, &mut docs[start..]);
    }
}

pub(super) fn solve_partition(
    pl: &Plan,
    q: usize,
    parts: &[Vec<u8>],
    claim: &Claim,
    t0: Instant,
) -> Result<String, String> {
    let mut docs = Vec::new();
    for part in parts {
        let mut r = part.as_slice();
        while !r.is_empty() {
            if r.len() < 56 {
                return Err("short Marin record".into());
            }
            let len = word(r, 24) as usize;
            let text =
                std::str::from_utf8(r[56..].get(..len).ok_or("short Marin text")?).map_err(io)?;
            docs.push(Doc {
                key: (word(r, 0), word(r, 8)),
                compact: word(r, 16),
                doc: word(r, 32),
                id: u128::from_le_bytes(r[40..56].try_into().unwrap()),
                chars: text.chars().count(),
                text,
            });
            r = &r[56 + len..];
        }
    }
    docs.par_sort_unstable_by_key(|d| (d.key, d.id, d.doc));
    let mut results = Results::default();
    for group in docs.chunk_by_mut(|a, b| a.key == b.key) {
        results.group(pl, group);
    }
    let p = pl.stage_p("sim", q, ".bin");
    fs::write(tmp_of(&p), &results.data).map_err(io)?;
    let removed = results.hist.iter().sum::<u64>();
    let st = json!({"partition":q,"docs":docs.len(),"batches":results.batches,"removed":removed,
        "pairs_compared":results.compared,"hist":results.hist,"seconds":t0.elapsed().as_secs_f64(),"host":queue::hostname()});
    if !claim.check_owned() {
        return Err("claim lost".into());
    }
    fs::rename(tmp_of(&p), p).map_err(io)?;
    write_atomic(&pl.stage_p("sim", q, ".json"), st.to_string().as_bytes())?;
    Ok(format!("{} documents, {removed} removed", docs.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicode_and_short_input() {
        assert_eq!(clean("  ΣΟΣ,\tAz-1!。 \n"), "σος az1。");
        assert_eq!(compact("한 \t\n x", 2), "한 \tx");
        assert_eq!(prefix("한字!abc", 2), "한字");
        assert_eq!(
            grams("Straße\u{1c}Σς", 3),
            vec![hash("strasse σσ".as_bytes())]
        );
        assert_eq!(grams("中文", 3), vec![hash("中文".as_bytes())]);
        assert!(grams(" \t", 3).is_empty());
        assert_eq!(grams("a a a a a", 3).len(), 1);
        let bands = |s: &str| bands(s, false, &Options::default());
        assert_eq!(bands("가가가가가"), bands("가가가가가가"));
        assert_ne!(bands("!"), bands(""));
    }

    #[test]
    fn split_and_index_limits() {
        let doc = "One two three four five six";
        let id = identity(doc);
        assert_eq!(split_key(100_000, id, doc), 0);
        for (size, splits) in [(100_001, 2), (200_000, 2), (200_001, 3)] {
            let k = split_key(size, id, doc);
            assert_eq!(
                k / 16,
                hash(b"one two three four five").min(hash(b"two three four five six")) % splits
            );
            assert_eq!(k % 16, hash(format!("{id:032x}").as_bytes()) % 16);
        }
        let mut index = HashMap::from([(0, (0..513).collect()), (1, vec![511, 512])]);
        assert_eq!(candidates(512, &[0, 1], &index), [511]);
        assert_eq!(candidates(512, &[0], &index), (0..32).collect::<Vec<_>>());
        index.get_mut(&0).unwrap().pop();
        assert_eq!(candidates(512, &[0, 1], &index)[0], 511);
        for g in 2..=33 {
            index.insert(g, vec![512]);
        }
        // Member-only probes consume all 32 slots.
        assert!(candidates(512, &(0..34).collect::<Vec<_>>(), &index).is_empty());
    }
}
