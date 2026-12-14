"""pt_tokenize.py: tokenize a text corpus into Megatron-LM indexed datasets (.bin/.idx), resumable and shardable.

  python pt_tokenize.py --src <file|dir|glob> ... --out <dir> --tokenizer <tokenizer.json|dir> --eod <token>
                        [--key text] [--procs N] [--engine auto|rust|python|gigatoken] [--shard i/N]
                        [--parquet-chunk-mb 64] [--chunk-gb 4] [--src-root DIR] [--plan-json] [--dry-run]

Inputs: .parquet, .jsonl/.json (one JSON object per line), .jsonl.gz/.json.gz, .jsonl.zst. Directories are walked
(names starting with "." or "_" are skipped). The text is taken from column / field --key.

Outputs: one Megatron indexed dataset per input file, or per part of a big input, at
  <out>/<path of the input relative to --src-root, extension stripped>[.pNNN|.rgNNN]_text_document.{bin,idx}
  .pNNN  = byte range of a big plain .jsonl (--chunk-gb)
  .rgNNN = row-group range of a big parquet (--parquet-chunk-mb)
and next to it <prefix>.manifest.json (source, range, source size/mtime, tokenizer sha256, key, docs, tokens, seconds).
The manifest is written last; an output whose manifest matches the current task is skipped, so a rerun of the same
command only does what is missing or changed.

Every non-empty text is encoded without special tokens and EOD (--eod) is appended, like Megatron's
tools/preprocess_data.py --append-eod. Token dtype is uint16 if the vocabulary has fewer than 65500 entries, else int32.

Engines: --engine rust runs the Rust worker `pt-tok` (parquet only), --engine gigatoken encodes in this process with
gigatoken (https://github.com/marcelroed/gigatoken, MIT; byte-level BPE and SentencePiece-BPE tokenizer.json only),
streaming batches of documents to the output, --engine python is a process pool over `tokenizers`. All engines write
byte-identical files (see tests/). --engine auto (default) takes the first that applies:
  1. pt-tok built with the `gigatoken` feature, every task parquet -> rust; pt-tok encodes with gigatoken when it can
     load the tokenizer, else with tokenizers (pt-tok --engine auto)
  2. the gigatoken package imports, loads the tokenizer and passes the probe texts -> gigatoken
  3. pt-tok (without the feature), every task parquet -> rust
  4. python
and prints the choice and the reason on stderr. The worker is looked up as --pt-tok, then $PT_TOK_BIN, then `pt-tok` on
PATH, then ../pt-tok/target/release/pt-tok next to this file. pt-tok's own encoder is $PT_TOK_ENGINE (hf | gigatoken |
auto) when set, else auto for a build with the feature and hf without it; the driver passes it on as --engine.

Multi-node: run the same command on N hosts with --shard 0/N ... N-1/N (fixed shares), or use pt_tokenize_ray.py
(work queue over a Ray cluster). Outputs, names and manifests are the same either way.
"""
import argparse, functools, glob, gzip, hashlib, io, json, os, queue, resource, shutil, subprocess, sys, threading, time
from concurrent.futures import ProcessPoolExecutor, as_completed

EXTS = (".jsonl", ".json", ".jsonl.gz", ".json.gz", ".jsonl.zst", ".parquet")
HERE = os.path.dirname(os.path.abspath(__file__))


def strip_ext(p):
    for e in sorted(EXTS, key=len, reverse=True):
        if p.endswith(e):
            return p[: -len(e)]
    return p


def list_inputs(srcs):
    out = []
    for s in srcs:
        if os.path.isdir(s):
            for root, dirs, files in os.walk(s, followlinks=True):
                dirs[:] = sorted(d for d in dirs if not d.startswith((".", "_")))
                out += [os.path.join(root, f) for f in sorted(files) if f.endswith(EXTS) and not f.startswith(".")]
        else:
            out += sorted(glob.glob(s))
    return [os.path.abspath(f) for f in out]


def src_root(a, files):
    """the directory output paths are relative to: --src-root, else the single --src directory, else the common
    directory of all inputs. Pass --src-root when the input list may change between runs, so names stay stable."""
    if getattr(a, "src_root", None):
        return os.path.abspath(a.src_root)
    if len(a.src) == 1 and os.path.isdir(a.src[0]):
        return os.path.abspath(a.src[0])
    dirs = [os.path.dirname(f) for f in files]
    return os.path.commonpath(dirs) if dirs else os.getcwd()


def out_rel(f, root):
    """output path below --out for a source file: <path relative to root, extension stripped>"""
    rel = os.path.relpath(os.path.abspath(f), root)
    if rel.startswith(".." + os.sep) or rel == "..":
        rel = os.path.join("_abs", os.path.abspath(f).lstrip(os.sep))
    return strip_ext(rel)


def tokenizer_file(path):
    """--tokenizer may be tokenizer.json itself or a directory that contains it"""
    return os.path.join(path, "tokenizer.json") if os.path.isdir(path) else path


def tok_sha(path):
    """sha256 (16 hex) of tokenizer.json (+ tokenizer_config.json next to it, if any): part of the resume key"""
    tf = tokenizer_file(path)
    h = hashlib.sha256()
    for p in (tf, os.path.join(os.path.dirname(tf), "tokenizer_config.json")):
        if os.path.exists(p):
            h.update(open(p, "rb").read())
    return h.hexdigest()[:16]


def wt(t):
    """bytes of source a task covers (row-group tasks: their share of the file)"""
    return t["w"] if "w" in t else t["hi"] - t["lo"]


def make_tasks(files, a, root=None):
    """files: paths or (path, size, mtime) tuples"""
    root = root or src_root(a, [f[0] if isinstance(f, (list, tuple)) else f for f in files])
    chunk = int(a.chunk_gb * (1 << 30))
    pq_chunk = int(a.parquet_chunk_mb * (1 << 20))
    tasks, seen = [], set()
    for f in files:
        if isinstance(f, (list, tuple)):
            f, size, mtime = f
        else:
            st = os.stat(f); size, mtime = st.st_size, int(st.st_mtime)
        if f in seen:
            continue
        seen.add(f)
        base = os.path.join(a.out, out_rel(f, root))
        plain = f.endswith((".jsonl", ".json"))
        # a file already tokenized whole (manifest present) stays whole: no re-tokenizing it as parts
        whole_done = os.path.exists(base + "_text_document.manifest.json")
        if f.endswith(".parquet") and not a.max_docs and pq_chunk > 0 and size > pq_chunk and not whole_done:
            # big parquet: one task per range of row groups (lo/hi = row-group indices), so many workers share it
            import pyarrow.parquet as pq
            nrg = pq.ParquetFile(f).metadata.num_row_groups
            n = min(nrg, -(-size // pq_chunk))
            if n > 1:
                for k in range(n):
                    lo, hi = k * nrg // n, (k + 1) * nrg // n
                    tasks.append(dict(src=f, lo=lo, hi=hi, size=size, mtime=mtime, rg=True, nparts=n,
                                      w=size * (hi - lo) // nrg, prefix=f"{base}.rg{k:03d}_text_document"))
                continue
        n = max(1, -(-size // chunk)) if plain and chunk > 0 else 1
        for k in range(n):
            lo, hi = (k * size // n, (k + 1) * size // n) if n > 1 else (0, size)
            prefix = (f"{base}.p{k:03d}" if n > 1 else base) + "_text_document"
            tasks.append(dict(src=f, lo=lo, hi=hi, size=size, mtime=mtime, prefix=prefix))
    return tasks


_dir = {}


def manifest_of(t):
    d = os.path.dirname(t["prefix"])
    if d not in _dir:
        try:
            _dir[d] = set(os.listdir(d))
        except OSError:
            _dir[d] = set()
    if os.path.basename(t["prefix"]) + ".manifest.json" not in _dir[d]:
        return None
    try:
        return json.load(open(t["prefix"] + ".manifest.json"))
    except (OSError, ValueError):
        return None


def done(t, sha, key, m=None, *, eod=None, max_docs=0):
    m = m if m is not None else manifest_of(t)
    if not m or (eod is not None and m.get("eod") != eod) or (m.get("max_docs") or 0) != max_docs:
        return False
    names = _dir.get(os.path.dirname(t["prefix"]), set())
    b = os.path.basename(t["prefix"])
    return (m.get("src"), m.get("lo"), m.get("hi"), m.get("src_size"), m.get("src_mtime"), m.get("tokenizer_sha"), m.get("key")) == \
        (t["src"], t["lo"], t["hi"], t["size"], t["mtime"], sha, key) and b + ".bin" in names and b + ".idx" in names


def iter_texts(t, key, max_docs):
    f = t["src"]
    n = 0
    if f.endswith(".parquet"):
        import pyarrow.parquet as pq
        rgs = list(range(t["lo"], t["hi"])) if t.get("rg") else None
        for b in pq.ParquetFile(f).iter_batches(batch_size=1024, columns=[key], row_groups=rgs):
            for x in b.column(0).to_pylist():
                if x:
                    yield x
                    n += 1
                    if max_docs and n >= max_docs:
                        return
        return
    if f.endswith(".gz"):
        fh = io.TextIOWrapper(gzip.open(f, "rb"), encoding="utf-8", errors="replace")
        lo, hi = 0, None
    elif f.endswith(".zst"):
        import zstandard
        fh = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8", errors="replace")
        lo, hi = 0, None
    else:
        fh = open(f, "rb")
        lo, hi = t["lo"], t["hi"]
        fh.seek(lo)
        if lo:
            fh.readline()  # the line that starts before lo belongs to the previous part
    pos = fh.tell() if hi is not None else 0
    for line in fh:
        if hi is not None:
            if pos >= hi:
                break
            pos += len(line)
        line = line.strip()
        if not line:
            continue
        try:
            x = json.loads(line).get(key)
        except (ValueError, AttributeError):
            continue
        if isinstance(x, str) and x:
            yield x
            n += 1
            if max_docs and n >= max_docs:
                break
    fh.close()


class MMapIndexWriter:
    """Megatron-Core IndexedDataset (MMIDIDX v1) writer, one sequence per document; no megatron/torch import needed."""
    CODES = {"uint16": 8, "int32": 4}

    def __init__(self, bin_path, dtype):
        import numpy as np
        self.np, self.dtype = np, np.dtype(dtype)
        self.f = open(bin_path, "wb", buffering=16 << 20)
        self.lens, self.chunks = [], []  # document lengths: ints from add(), int32 arrays from add_batch(), in order

    def add(self, ids):
        self.f.write(self.np.asarray(ids, dtype=self.dtype).tobytes())
        self.lens.append(len(ids))

    def add_batch(self, tokens, sizes):
        """append many documents at once: tokens = their ids back to back (this writer's dtype), sizes = int32 lengths"""
        if self.lens:
            self.chunks.append(self.np.asarray(self.lens, dtype=self.np.int32)); self.lens = []
        self.f.write(memoryview(tokens).cast("B"))
        self.chunks.append(self.np.asarray(sizes, dtype=self.np.int32))

    def finalize(self, idx_path):
        import struct
        np = self.np
        self.f.close()
        lens = np.concatenate(self.chunks + [np.asarray(self.lens, dtype=np.int32)])
        ptr = np.zeros(len(lens), dtype=np.int64)
        if len(lens):
            ptr[1:] = np.cumsum(lens[:-1].astype(np.int64)) * self.dtype.itemsize
        doc = np.arange(len(lens) + 1, dtype=np.int64)
        with open(idx_path, "wb") as g:
            g.write(b"MMIDIDX\x00\x00" + struct.pack("<Q", 1) + struct.pack("<B", self.CODES[self.dtype.name]))
            g.write(struct.pack("<Q", len(lens)) + struct.pack("<Q", len(doc)))
            g.write(lens.tobytes()); g.write(ptr.tobytes()); g.write(doc.tobytes())


def work(t, a, sha):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_file(a.tokenizer))
    eod = tok.token_to_id(a.eod)
    assert eod is not None, f"EOD token {a.eod!r} not in tokenizer"
    t0 = time.time()
    os.makedirs(os.path.dirname(t["prefix"]), exist_ok=True)
    tmp = os.path.join(os.path.dirname(t["prefix"]), "." + os.path.basename(t["prefix"]) + f".tmp{os.getpid()}")
    b = MMapIndexWriter(tmp + ".bin", "uint16" if tok.get_vocab_size() < 65500 else "int32")  # = DType.optimal_dtype
    docs = toks = nchars = 0
    batch = []

    def flush():
        nonlocal docs, toks
        for e in tok.encode_batch(batch, add_special_tokens=False):
            ids = e.ids + [eod]
            b.add(ids)
            docs += 1
            toks += len(ids)
        batch.clear()

    for x in iter_texts(t, a.key, a.max_docs):
        batch.append(x)
        nchars += len(x)
        if len(batch) >= 512:
            flush()
    if batch:
        flush()
    b.finalize(tmp + ".idx")
    os.replace(tmp + ".bin", t["prefix"] + ".bin")
    os.replace(tmp + ".idx", t["prefix"] + ".idx")
    return write_manifest(t, a, sha, docs, toks, nchars, round(time.time() - t0, 1), "python")


def write_manifest(t, a, sha, docs, toks, nchars, seconds, engine):
    m = dict(src=t["src"], lo=t["lo"], hi=t["hi"], row_groups=bool(t.get("rg")), nparts=t.get("nparts", 1),
             src_size=t["size"], src_mtime=t["mtime"], tokenizer=a.tokenizer, tokenizer_sha=sha,
             key=a.key, eod=a.eod, docs=docs, tokens=toks, text_chars=nchars, seconds=seconds,
             max_docs=a.max_docs or None, host=os.uname().nodename, finished=time.strftime("%F %T"), engine=engine)
    json.dump(m, open(t["prefix"] + ".manifest.json.tmp", "w"), ensure_ascii=False)
    os.replace(t["prefix"] + ".manifest.json.tmp", t["prefix"] + ".manifest.json")
    return m


# ---------------------------------------------------------------------------------------------------------------------
# gigatoken engine: encode in this process on gigatoken's thread pool, stream batches of documents to the output


class GigatokenUnsupported(RuntimeError):
    pass


# texts the engine checks against `tokenizers` before it starts (special-token strings in the text, unicode edge cases)
GT_PROBES = ["Hello world", "  leading and trailing  ", "\r\n\r\n\t x", "<|endoftext|> <|im_start|> <s></s> <eos> <bos>",
             "<unk> [CLS] [SEP] <pad> <|pad|> <start_of_turn>", "\uc548\ub155\ud558\uc138\uc694 \uc138\uacc4", "\u6771\u4eac \u4e2d\u6587",
             "e\u0301 n\u0303 \u00e9", "\u200b\u200d\ufeff", "\u0000\u0001\u007f", "\U0001f469\u200d\U0001f467 \U0001f1f0\U0001f1f7 \u2728",
             "def f(x):\n    return x ** 2  # 12345678901234567890", "https://example.com/a?b=1&c=%20d", "x" * 3000]


def add_gigatoken_args(ap):
    """options of the gigatoken engine (pt_tokenize.py and pt_tokenize_ray.py)"""
    ap.add_argument("--gt-batch-mb", type=float, default=16,
                    help="gigatoken engine: MiB of text encoded per batch; each batch is written before the next "
                         "batches are read, so memory stays bounded by a few batches; 0 = a whole task at once")
    ap.add_argument("--gt-cache-mb", type=float, default=0,
                    help="gigatoken engine: encode-cache budget per thread in MiB (gigatoken's default: 512); the "
                         "caches are most of the engine's memory on long-tailed text; output does not depend on it")
    ap.add_argument("--gt-write-queue", type=int, default=2,
                    help="gigatoken engine: encoded batches queued for the writer thread (encode and write overlap); "
                         "0 = write on the encoding thread")


# Unicode-version differences: gigatoken uses newer Unicode tables than `tokenizers` 0.23.2 (its normalizers and
# pre-tokenizer classes). Measured with Qwen3 (NFC normalizer): ~160 code points, all combining marks added in Unicode
# 11-16 or code points unassigned before Unicode 16. For example "\u1ac6\u1aca" is put in canonical order by gigatoken's
# NFC and left as is by tokenizers', so the bytes are encoded in a different order. Documents containing such a code
# point are encoded with `tokenizers` instead (rare in natural text; the output stays byte-identical).
GT_SCAN_PLANES = (0, 1, 2, 3, 14)  # planes with assigned code points (4-13 unassigned, 15-16 private use)
GT_SCAN_CONTEXTS = ("{}", "a{}a", "{}\u0334", "\u0334{}", "{}\u0301", "\u0301{}", " {}{}1")


def gt_unsafe_codepoints(hf, gtok, path, log=print):
    """code points for which gigatoken and `tokenizers` encode differently in a few short contexts (one combining mark
    below / above to catch canonical reordering, letters and digits around for pre-tokenizer classes). Cached per
    tokenizer and library versions in $XDG_CACHE_HOME/pt-tok (default ~/.cache/pt-tok)."""
    from importlib.metadata import version
    h = hashlib.sha256(open(path, "rb").read())
    h.update(f"{version('tokenizers')} {version('gigatoken')} {GT_SCAN_PLANES} {GT_SCAN_CONTEXTS}".encode())
    cache = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "pt-tok",
                         f"gigatoken-unsafe-{h.hexdigest()[:20]}.json")
    try:
        return json.load(open(cache))
    except (OSError, ValueError):
        pass
    t0 = time.time()
    cps = [c for p in GT_SCAN_PLANES for c in range(p << 16, (p + 1) << 16) if not 0xD800 <= c <= 0xDFFF]
    bad = set()
    for ctx in GT_SCAN_CONTEXTS:
        xs = [ctx.format(chr(c), chr(c)) for c in cps]
        ref = hf.encode_batch(xs, add_special_tokens=False)
        got = gtok.encode_batch(xs, parallel=True).to_list()
        bad.update(c for c, r, g in zip(cps, ref, got) if r.ids != g)
    bad = sorted(bad)
    log(f"gigatoken: scanned {len(cps)} code points in {time.time() - t0:.0f}s: {len(bad)} encode differently from "
        f"tokenizers; documents containing them are encoded with tokenizers")
    try:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        json.dump(bad, open(cache + f".tmp{os.getpid()}", "w"))
        os.replace(cache + f".tmp{os.getpid()}", cache)
    except OSError:
        pass
    return bad


def char_class(cps, fmt):
    """regex character class for code points (ranges merged); fmt formats one code point"""
    out, i = [], 0
    while i < len(cps):
        j = i
        while j + 1 < len(cps) and cps[j + 1] == cps[j] + 1:
            j += 1
        out.append(fmt(cps[i]) if i == j else fmt(cps[i]) + "-" + fmt(cps[j]))
        i = j + 1
    return "[" + "".join(out) + "]"


class GigatokenEngine:
    """one gigatoken tokenizer for this process. Thread count: $RAYON_NUM_THREADS when the pool is first used
    (set it before the first encode: pt_tokenize.py sets it from --procs). Output = the Python engine's, byte for byte.
    scan=False: only load and check the probe texts (a check whether gigatoken can be used; such an object cannot run)."""

    def __init__(self, a, scan=True):
        import numpy as np
        from tokenizers import Tokenizer
        try:
            import gigatoken as gt
        except Exception as e:  # not installed (ImportError), or a broken install
            raise GigatokenUnsupported(f"--engine gigatoken needs the gigatoken package (pip install gigatoken): "
                                       f"{type(e).__name__}: {e}")
        self.np = np
        path = tokenizer_file(a.tokenizer)
        hf = Tokenizer.from_file(path)  # EOD id and dtype exactly as the other engines decide them
        self.eod = hf.token_to_id(a.eod)
        if self.eod is None:
            raise ValueError(f"EOD token {a.eod!r} not in tokenizer")
        self.dtype = np.dtype("uint16" if hf.get_vocab_size() < 65500 else "int32")  # = DType.optimal_dtype
        if getattr(a, "gt_cache_mb", 0):
            gt.set_max_cache_bytes(int(a.gt_cache_mb * (1 << 20)))  # applies to tokenizers constructed afterwards
        try:
            self.tok = gt.Tokenizer.from_json(open(path, "rb").read())
        except Exception as e:  # e.g. WordPiece / Unigram models, unsupported normalizers or pre-tokenizers
            raise GigatokenUnsupported(f"gigatoken cannot load {path}: {type(e).__name__}: {e}")
        self.backend = type(self.tok.backend).__name__
        ref = [e.ids for e in hf.encode_batch(GT_PROBES, add_special_tokens=False)]
        got = self.tok.encode_batch(GT_PROBES, parallel=True).to_list()
        bad = [i for i, (x, y) in enumerate(zip(ref, got)) if x != y]
        if bad:
            raise GigatokenUnsupported(f"gigatoken and tokenizers disagree on {path} for probe text "
                                       f"{GT_PROBES[bad[0]][:40]!r}: use --engine rust or python")
        if not scan:
            return
        self.batch_bytes = int(a.gt_batch_mb * (1 << 20))
        self.queue = a.gt_write_queue
        self.key, self.max_docs = a.key, a.max_docs
        self.hf = hf
        self.unsafe = gt_unsafe_codepoints(hf, self.tok, path)
        self.fallback_docs = 0
        if self.unsafe:
            import re
            self.unsafe_re2 = char_class(self.unsafe, lambda c: "\\x{%x}" % c)  # pyarrow (RE2) syntax
            self.unsafe_py = re.compile(char_class(self.unsafe, lambda c: "\\U%08x" % c))

    def batches(self, t):
        """(encode input, the same texts as a list or arrow array, documents, text chars) of about --gt-batch-mb of text
        each, in source order; only non-null, non-empty texts, at most --max-docs of them"""
        if not t["src"].endswith(".parquet"):
            # jsonl & co: the Python engine's reader
            xs, size, nchars = [], 0, 0
            for x in iter_texts(t, self.key, self.max_docs):
                xs.append(x); size += len(x)
                if self.batch_bytes and size >= self.batch_bytes:
                    yield xs, xs, len(xs), size
                    xs, size = [], 0
            if xs:
                yield xs, xs, len(xs), size
            return
        import awkward as ak
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(t["src"])
        rgs = list(range(t["lo"], t["hi"])) if t.get("rg") else None
        pend, size, n = [], 0, 0

        def out():
            col = pend[0] if len(pend) == 1 else pa.concat_arrays(pend)
            return ak.from_arrow(col, highlevel=True), col, len(col), int(pc.sum(pc.utf8_length(col)).as_py() or 0)

        for b in pf.iter_batches(batch_size=8192, columns=[self.key], row_groups=rgs):
            col = b.column(0)
            if not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)
                    or getattr(pa.types, "is_string_view", lambda _: False)(col.type)):
                raise TypeError(f"column {self.key!r} of {t['src']} is {col.type}, not a string column")
            col = col.cast(pa.large_string())  # 64-bit offsets: batches may pass 2 GiB; gigatoken takes large_string
            col = col.filter(pc.greater(pc.binary_length(col), 0))  # drops nulls and empty texts
            if self.max_docs:
                col = col.slice(0, self.max_docs - n)
            if len(col):
                pend.append(col); n += len(col); size += int(pc.sum(pc.binary_length(col)).as_py())
            if pend and self.batch_bytes and size >= self.batch_bytes:
                yield out()
                pend, size = [], 0
            if self.max_docs and n >= self.max_docs:
                break
        if pend:
            yield out()

    def unsafe_rows(self, raw):
        """indices of the texts that contain a code point of self.unsafe"""
        np = self.np
        if not self.unsafe:
            return []
        if isinstance(raw, list):
            return [i for i, x in enumerate(raw) if self.unsafe_py.search(x)]
        import pyarrow.compute as pc
        m = pc.match_substring_regex(raw, self.unsafe_re2)
        if not pc.any(m).as_py():
            return []
        return np.flatnonzero(m.to_numpy(zero_copy_only=False)).tolist()

    def encode(self, xs, raw):
        """one batch -> (token ids with EOD after every document, in the output dtype; int32 document lengths)"""
        np = self.np
        enc = self.tok.encode_batch(xs, parallel=True)  # explicit: gigatoken turns it off in forked/worker processes
        import awkward as ak
        lay = enc.layout
        if isinstance(lay, ak.contents.ListOffsetArray) and isinstance(lay.content, ak.contents.NumpyArray):
            off = np.asarray(lay.offsets.data).astype(np.int64, copy=False)  # zero-copy views of the result
            flat = np.asarray(lay.content.data)[off[0]:off[-1]]
            lens = np.diff(off)
        else:
            flat, lens = ak.flatten(enc).to_numpy(), ak.num(enc).to_numpy()
        fix = self.unsafe_rows(raw)
        if fix:  # these documents: tokenizers' ids instead of gigatoken's
            texts = [raw[i] for i in fix] if isinstance(raw, list) else raw.take(fix).to_pylist()
            ids = [np.asarray(e.ids, dtype=flat.dtype) for e in self.hf.encode_batch(texts, add_special_tokens=False)]
            off = np.concatenate([[0], np.cumsum(lens)])
            parts, prev = [], 0
            for i, x in zip(fix, ids):
                parts += [flat[off[prev]:off[i]], x]
                prev = i + 1
            parts.append(flat[off[prev]:])
            flat = np.concatenate(parts)
            lens = lens.copy()
            lens[fix] = [len(x) for x in ids]
            self.fallback_docs += len(fix)
        # ids are uint32 < 2**31: int32 output is a view, uint16 (vocabulary < 65500) a narrowing copy
        flat = flat.view(np.int32) if self.dtype == np.int32 else flat.astype(self.dtype)
        out = np.insert(flat, np.cumsum(lens), self.dtype.type(self.eod))  # EOD after every document of this batch
        return out, (lens + 1).astype(np.int32)

    def run(self, t, a, sha):
        """tokenize one task; writes .bin/.idx and the manifest like work()"""
        t0 = time.time()
        os.makedirs(os.path.dirname(t["prefix"]), exist_ok=True)
        tmp = os.path.join(os.path.dirname(t["prefix"]), "." + os.path.basename(t["prefix"]) +
                           f".tmp{os.getpid()}.{threading.get_ident()}")
        w = MMapIndexWriter(tmp + ".bin", self.dtype.name)
        docs = toks = nchars = 0
        q, err, th = None, [], None
        try:
            if self.queue > 0:
                q = queue.Queue(self.queue)

                def writer():  # the only consumer: batches are written in the order they were queued
                    while True:
                        item = q.get()
                        if item is None:
                            return
                        if not err:  # after an error keep draining, so the producer never blocks
                            try:
                                w.add_batch(*item)
                            except BaseException as e:
                                err.append(e)

                th = threading.Thread(target=writer, daemon=True)
                th.start()
            try:
                for xs, raw, n, c in self.batches(t):
                    tokens, sizes = self.encode(xs, raw)
                    del xs, raw
                    docs += n; toks += int(len(tokens)); nchars += c
                    if q is None:
                        w.add_batch(tokens, sizes)
                    elif err:
                        break
                    else:
                        q.put((tokens, sizes))
                    del tokens, sizes
            finally:
                if th is not None:
                    q.put(None)
                    th.join()
            if err:
                raise err[0]
            w.finalize(tmp + ".idx")
            os.replace(tmp + ".bin", t["prefix"] + ".bin")
            os.replace(tmp + ".idx", t["prefix"] + ".idx")
        except BaseException:
            w.f.close()
            for x in (".bin", ".idx"):
                try:
                    os.remove(tmp + x)
                except OSError:
                    pass
            raise
        return write_manifest(t, a, sha, docs, toks, nchars, round(time.time() - t0, 1), "gigatoken")


def run_gigatoken(todo, a, sha, report, eng=None):
    """all tasks in this process, one after another; each task streams batches through encode and the writer"""
    os.environ["RAYON_NUM_THREADS"] = str(a.procs)  # read when gigatoken's pool starts (first encode)
    try:
        eng = eng or GigatokenEngine(a)
    except GigatokenUnsupported as e:
        sys.exit(f"--engine gigatoken: {e}")
    print(f"engine gigatoken ({eng.backend}, {a.procs} threads, batch {a.gt_batch_mb:g} MiB, "
          f"write queue {a.gt_write_queue}, {len(eng.unsafe)} code points routed to tokenizers)", flush=True)
    for t in todo:
        try:
            m = eng.run(t, a, sha)
        except Exception as e:
            report(t, None, f"{type(e).__name__}: {e}")
            continue
        report(t, m, None)
    if eng.fallback_docs:
        print(f"gigatoken: {eng.fallback_docs} documents were encoded with tokenizers (unsafe code points)", flush=True)


def find_pt_tok(explicit=None):
    """the Rust worker: --pt-tok, $PT_TOK_BIN, `pt-tok` on PATH, or the cargo build output in this repository"""
    for c in (explicit, os.environ.get("PT_TOK_BIN"), shutil.which("pt-tok"),
              os.path.join(HERE, "..", "pt-tok", "target", "release", "pt-tok")):
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return os.path.abspath(c)
    return None


@functools.lru_cache(maxsize=None)
def pt_tok_has_gigatoken(binary):
    """True if this pt-tok was built with the `gigatoken` feature (`pt-tok --version` names gigatoken)"""
    try:
        r = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and "gigatoken" in r.stdout


def pt_tok_engine(binary):
    """pt-tok's encoder (its --engine): $PT_TOK_ENGINE when set, else auto for a gigatoken build, else "" (pt-tok's
    default, hf). Passed on explicitly so that pt-tok processes on other nodes (Ray) do not depend on their environment."""
    return os.environ.get("PT_TOK_ENGINE") or ("auto" if pt_tok_has_gigatoken(binary) else "")


def pt_tok_cmd(binary, a, threads, engine):
    """pt-tok command line shared by pt_tokenize.py and pt_tokenize_ray.py"""
    cmd = [binary, "--tokenizer", a.tokenizer, "--eod", a.eod, "--key", a.key, "--threads", str(threads)]
    if engine:
        cmd += ["--engine", engine]
        if engine != "hf" and getattr(a, "gt_cache_mb", 0):
            cmd += ["--gt-cache-mb", str(max(1, round(a.gt_cache_mb)))]
    return cmd


def log_engine(msg):
    print(f"pt_tokenize: {msg}", file=sys.stderr, flush=True)


def pick_engine(a, binary, all_parquet, try_gigatoken=None, log=log_engine):
    """--engine auto: (engine, reason, gigatoken engine object or None), the first of
      1. pt-tok built with the gigatoken feature and every task parquet -> rust (pt-tok --engine auto)
      2. gigatoken imports, loads the tokenizer and passes the probe texts -> gigatoken (the engine object is reused)
      3. pt-tok and every task parquet -> rust (tokenizers)
      4. python
    try_gigatoken() builds the gigatoken engine or raises (default: GigatokenEngine(a) with $RAYON_NUM_THREADS set from
    --procs; pt_tokenize_ray.py passes a probe without the code point scan). A gigatoken package that is installed but
    cannot be used (tokenizer it cannot load, probe mismatch) is reported in one warning line.
    Other --engine values are returned as they are."""
    if a.engine != "auto":
        return a.engine, f"--engine {a.engine}", None
    if binary and all_parquet and pt_tok_has_gigatoken(binary):
        return "rust", f"auto: pt-tok {binary} is built with gigatoken", None
    if try_gigatoken is None:
        def try_gigatoken():
            old = os.environ.get("RAYON_NUM_THREADS")
            os.environ["RAYON_NUM_THREADS"] = str(a.procs)  # read when gigatoken's pool starts (in the probe)
            try:
                return GigatokenEngine(a)
            except BaseException:
                if old is None:
                    os.environ.pop("RAYON_NUM_THREADS", None)
                else:
                    os.environ["RAYON_NUM_THREADS"] = old
                raise
    if not binary:
        why = ["pt-tok not found"]
    elif not all_parquet:
        why = ["not every input is parquet (pt-tok reads parquet only)"]
    else:
        why = [f"pt-tok {binary} is built without gigatoken"]
    try:
        eng = try_gigatoken()
        return "gigatoken", "auto: " + "; ".join(why + ["the gigatoken package can encode this tokenizer"]), eng
    except GigatokenUnsupported as e:
        if "needs the gigatoken package" in str(e):
            why.append("gigatoken package not installed")
        else:
            log(f"warning: gigatoken not used: {e}")
            why.append("gigatoken cannot encode this tokenizer")
    except Exception as e:
        log(f"warning: gigatoken not used: {type(e).__name__}: {e}")
        why.append("gigatoken failed")
    if binary and all_parquet:
        return "rust", "auto: " + "; ".join(why), None
    return "python", "auto: " + "; ".join(why), None


def task_line(t, pid):
    d, b = os.path.dirname(t["prefix"]), os.path.basename(t["prefix"])
    os.makedirs(d, exist_ok=True)
    return json.dumps(dict(src=t["src"], lo=t["lo"], hi=t["hi"], rg=bool(t.get("rg")), prefix=t["prefix"],
                           tmp=os.path.join(d, f".{b}.tmp{pid}"))) + "\n"


def run_rust(binary, todo, a, sha, report, engine=""):
    """all tasks in one pt-tok process: one rayon pool over tasks and their row groups; engine = pt-tok's --engine"""
    cmd = pt_tok_cmd(binary, a, a.procs, engine)
    if a.max_docs:
        cmd += ["--max-docs", str(a.max_docs)]
    by_prefix = {t["prefix"]: t for t in todo}
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    for t in todo:
        p.stdin.write(task_line(t, p.pid))
    p.stdin.close()
    for line in p.stdout:
        r = json.loads(line)
        t = by_prefix[r["prefix"]]
        if "error" in r:
            report(t, None, r["error"])
            continue
        report(t, write_manifest(t, a, sha, r["docs"], r["tokens"], r["text_chars"], r["seconds"], "rust"), None)
    rc = p.wait()
    if rc:
        print(f"pt-tok exited {rc}", flush=True)
    return rc


def default_procs():
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 8
    return max(1, n - 4)


def add_common_args(ap):
    """arguments shared with pt_tokenize_ray.py (they define the task list, output names and resume key)"""
    ap.add_argument("--src", nargs="+", required=True, help="input files, directories or globs")
    ap.add_argument("--out", required=True, help="output root directory")
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json, or a directory that contains it")
    ap.add_argument("--eod", required=True, help="token appended to every document, e.g. '<|endoftext|>'")
    ap.add_argument("--key", default="text", help="text column (parquet) or field (jsonl); default: text")
    ap.add_argument("--src-root", default="",
                    help="output names are input paths relative to this directory (default: the single --src "
                         "directory, else the common directory of all inputs)")
    ap.add_argument("--chunk-gb", type=float, default=4.0,
                    help="split plain .jsonl/.json files bigger than this into byte-range parts (.pNNN); 0 = never")
    ap.add_argument("--parquet-chunk-mb", type=float, default=64,
                    help="split parquet files bigger than this into row-group-range parts (.rgNNN); 0 = never. "
                         "It changes the output names: resume an output directory with the value it was started with")
    ap.add_argument("--pt-tok", default="", help="path of the Rust worker binary (see module doc for the lookup order)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_common_args(ap)
    ap.add_argument("--procs", type=int, default=default_procs(),
                    help="python engine: worker processes; rust and gigatoken engines: threads "
                         "(default: usable cores - 4)")
    ap.add_argument("--shard", default="0/1", help="i/N: take every N-th task starting at i (run N copies on N hosts)")
    ap.add_argument("--max-docs", type=int, default=0, help="only the first N documents of every input (testing)")
    ap.add_argument("--engine", choices=["auto", "rust", "python", "gigatoken"], default="auto",
                    help="auto = pt-tok built with gigatoken (parquet inputs), else the gigatoken package if it can "
                         "encode the tokenizer, else pt-tok (parquet inputs), else python (see the module doc); "
                         "gigatoken = gigatoken in this process (byte-level BPE / SentencePiece-BPE tokenizers)")
    add_gigatoken_args(ap)
    ap.add_argument("--parquet-only", action="store_true", help="Ignore other formats in mixed directories")
    ap.add_argument("--dry-run", action="store_true", help="print the plan summary and exit")
    ap.add_argument("--plan-json", action="store_true", help="print the plan as one JSON object and exit")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    si, sn = map(int, a.shard.split("/"))
    sha = tok_sha(a.tokenizer)
    files = list_inputs(a.src)
    if a.parquet_only:
        files = [p for p in files if p.endswith(".parquet")]
    if not files:
        sys.exit(f"no input files in {a.src}")
    tasks = make_tasks(files, a)
    tasks = sorted(tasks, key=lambda t: -wt(t))  # biggest first: fewer stragglers
    if a.plan_json:
        out_t = []
        for t in tasks:
            m = manifest_of(t)
            ok = done(t, sha, a.key, m, eod=a.eod, max_docs=a.max_docs)
            out_t.append(dict(prefix=t["prefix"], src=t["src"], bytes=wt(t), done=ok,
                              docs=m.get("docs") if ok else None, tokens=m.get("tokens") if ok else None))
        res = dict(out=a.out, tokenizer=a.tokenizer, tokenizer_sha=sha, key=a.key, tasks=out_t)
        res["summary"] = dict(tasks=len(out_t), done=sum(x["done"] for x in out_t),
                              gib_total=round(sum(x["bytes"] for x in out_t) / 2**30, 3),
                              gib_todo=round(sum(x["bytes"] for x in out_t if not x["done"]) / 2**30, 3),
                              tokens_done=sum(x["tokens"] or 0 for x in out_t))
        json.dump(res, sys.stdout, ensure_ascii=False)
        print()
        return
    mine = [t for i, t in enumerate(tasks) if i % sn == si]
    todo = [t for t in mine if not done(t, sha, a.key, eod=a.eod, max_docs=a.max_docs)]
    gb = sum(wt(t) for t in todo) / 2**30
    print(f"tasks {len(tasks)} shard {a.shard}: {len(mine)}  todo {len(todo)} ({gb:.2f} GiB)  tokenizer {sha}  "
          f"procs {a.procs}  out {a.out}", flush=True)
    if a.dry_run or not todo:
        return
    t0 = time.time(); tot = dict(docs=0, tokens=0, gib=0.0, n=0); fails = 0

    def report(t, m, err):
        nonlocal fails
        tot["n"] += 1
        if err is not None:
            fails += 1
            print(f"FAIL {t['prefix']}: {err}", flush=True)
            return
        tot["docs"] += m["docs"]; tot["tokens"] += m["tokens"]; tot["gib"] += wt(t) / 2**30
        el = max(time.time() - t0, 1e-6)
        print(f"[{tot['n']}/{len(todo)}] {os.path.relpath(t['prefix'], a.out)} docs {m['docs']} tok {m['tokens']}  "
              f"total {tot['tokens']/1e9:.3f}B tok  {tot['gib']/el*60:.2f} GiB/min  {tot['tokens']/el/1e6:.1f}M tok/s", flush=True)

    binary = find_pt_tok(a.pt_tok)
    all_parquet = all(t["src"].endswith(".parquet") for t in todo)
    if a.engine == "rust":
        if not binary:
            sys.exit("--engine rust: pt-tok not found (build it with scripts/build_pt_tok.sh, or pass --pt-tok)")
        if not all_parquet:
            sys.exit("--engine rust reads parquet only; use --engine auto or python for jsonl inputs")
    engine, why, gt_eng = pick_engine(a, binary, all_parquet)
    rs_engine = pt_tok_engine(binary) if engine == "rust" else ""
    log_engine(f"engine {engine}" + (f" (pt-tok --engine {rs_engine or 'hf'})" if engine == "rust" else "") + f" - {why}")
    if engine == "gigatoken":
        run_gigatoken(todo, a, sha, report, gt_eng)
    elif engine == "rust":
        print(f"engine rust ({binary}, {a.procs} threads, pt-tok engine {rs_engine or 'hf'})", flush=True)
        if run_rust(binary, todo, a, sha, report, rs_engine):
            fails += len(todo) - tot["n"]
    else:
        print(f"engine python ({a.procs} processes)", flush=True)
        with ProcessPoolExecutor(a.procs) as ex:
            fs = {ex.submit(work, t, a, sha): t for t in todo}
            for f in as_completed(fs):
                t = fs[f]
                try:
                    report(t, f.result(), None)
                except Exception as e:
                    report(t, None, f"{type(e).__name__}: {e}")
    rss = [resource.getrusage(w).ru_maxrss / 1024 for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    print(f"done {len(todo)-fails}/{len(todo)} fails {fails}  {tot['tokens']/1e9:.3f}B tokens  {time.time()-t0:.1f}s  "
          f"peak RSS: driver {rss[0]:.0f} MiB, largest child {rss[1]:.0f} MiB", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
