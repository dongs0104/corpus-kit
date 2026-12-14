"""Byte-identical check: the Rust engine (pt-tok), the Python engine and the gigatoken engine of pt_tokenize.py must
write the same files, and all must match a direct `tokenizers` encode of the source texts.

  python tests/test_byte_identical.py [--tokenizer tokenizer.json ...] [--eod '<|endoftext|>'] [--pt-tok PATH] [--keep DIR]
  PT_TOK_TEST_TOKENIZER=a.json:b.json PT_TOK_TEST_EOD='<|endoftext|>' python -m pytest tests -q

A small byte-level BPE (vocabulary < 65500 -> uint16 output) is trained on synthetic text and always tested.
--tokenizer adds real tokenizers (e.g. a Hugging Face tokenizer.json with a large vocabulary -> int32 output).
Needs: pyarrow, numpy, tokenizers (the Python package, same version as the crate: 0.23.2), a built pt-tok.
The gigatoken engine is tested when the gigatoken package is installed, and pt-tok's gigatoken engine (PT_TOK_ENGINE=
gigatoken, also on a corpus of every code point) when pt-tok was built with `--features gigatoken`; --no-gigatoken
leaves both out. A tokenizer gigatoken cannot load is reported as SKIP for that engine.
"""
import argparse, filecmp, glob, json, os, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "python")]
import synth  # noqa: E402
from mmidx import MMIdx  # noqa: E402
import pt_tokenize as P  # noqa: E402

DRIVER = os.path.join(ROOT, "python", "pt_tokenize.py")


class Fail(AssertionError):
    pass


def check(cond, msg):
    if not cond:
        raise Fail(msg)


class Skip(Exception):
    pass


def tokenize(src, out, tok, eod, engine, *extra, pt_tok=None, procs=4, rs_engine="hf", stderr=False):
    """run pt_tokenize.py; rs_engine = $PT_TOK_ENGINE (pt-tok's encoder): hf by default so that `rust` runs test
    tokenizers whatever the build; None = unset (pt-tok's build default). Returns stdout (and stderr if asked)."""
    cmd = [sys.executable, DRIVER, "--src", *src, "--out", out, "--tokenizer", tok, "--eod", eod, "--engine", engine,
           "--procs", str(procs), *extra]
    if pt_tok:
        cmd += ["--pt-tok", pt_tok]
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false")
    env.pop("PT_TOK_ENGINE", None)
    if rs_engine:
        env["PT_TOK_ENGINE"] = rs_engine  # pt-tok's --engine (hf | gigatoken | auto): its encode engine
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if rs_engine == "gigatoken" and r.returncode and "--engine gigatoken cannot use" in r.stderr:
        raise Skip(" ".join(r.stderr.strip().splitlines()[-2:]))
    if engine == "gigatoken" and r.returncode and ("gigatoken cannot load" in r.stderr
                                                   or "needs the gigatoken package" in r.stderr):
        raise Skip(r.stderr.strip().splitlines()[-1])
    check(r.returncode == 0, f"{' '.join(cmd)}\nexit {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return (r.stdout, r.stderr) if stderr else r.stdout


def outputs(d):
    """relative paths of all .bin/.idx below d"""
    return sorted(os.path.relpath(p, d) for p in glob.glob(os.path.join(d, "**", "*_text_document.*"), recursive=True)
                  if p.endswith((".bin", ".idx")))


def manifests(d):
    return {os.path.relpath(p, d): json.load(open(p)) for p in glob.glob(os.path.join(d, "**", "*.manifest.json"), recursive=True)}


def same_tree(a, b, what):
    fa, fb = outputs(a), outputs(b)
    check(fa and fa == fb, f"{what}: different file sets\n{fa}\n{fb}")
    bad = [f for f in fa if not filecmp.cmp(os.path.join(a, f), os.path.join(b, f), shallow=False)]
    check(not bad, f"{what}: {len(bad)}/{len(fa)} files differ: {bad[:5]}")
    ma, mb = manifests(a), manifests(b)
    check(ma.keys() == mb.keys(), f"{what}: different manifests")
    for k in ma:
        for f in ("docs", "tokens", "text_chars", "src", "lo", "hi", "tokenizer_sha", "key"):
            check(ma[k][f] == mb[k][f], f"{what}: manifest {k} field {f}: {ma[k][f]} != {mb[k][f]}")
    return len(fa)


def docs_of(out, src_rel):
    """token arrays of all outputs of one source (whole file or its parts, in part order)"""
    stem = os.path.join(out, P.strip_ext(src_rel))
    prefixes = sorted(p[: -len(".idx")] for p in glob.glob(stem + "*_text_document.idx")
                      if os.path.basename(p)[len(os.path.basename(stem)):].startswith(("_text", ".rg", ".p")))
    return [list(map(int, x)) for p in prefixes for x in MMIdx(p)]


def reference(src_file, tok_path, eod, key="text", limit=0):
    """what both engines must write for one source: tokenizers encode (no special tokens) + EOD per non-empty text"""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(P.tokenizer_file(tok_path))
    e = tok.token_to_id(eod)
    xs = [x for x in pq.read_table(src_file, columns=[key]).column(0).to_pylist() if x]
    xs = xs[:limit] if limit else xs
    return [list(enc.ids) + [e] for enc in tok.encode_batch(xs, add_special_tokens=False)]


def run_suite(work, tok, eod, pt_tok, log=print):
    data = os.path.join(work, "data")
    if not os.path.isdir(data):
        synth.write_corpus(data)
    files = P.list_inputs([data])
    rels = [os.path.relpath(f, data) for f in files]
    name = os.path.basename(os.path.dirname(os.path.abspath(tok))) if os.path.basename(tok) == "tokenizer.json" \
        else os.path.basename(tok)
    w = os.path.join(work, "out-" + name.replace(".json", ""))
    shutil.rmtree(w, ignore_errors=True)
    o = lambda s: os.path.join(w, s)
    res = {}

    # 1) whole files (no row-group split): python vs rust, rust threads 1 vs 8
    tokenize([data], o("py-whole"), tok, eod, "python", "--parquet-chunk-mb", "0")
    tokenize([data], o("rs-whole"), tok, eod, "rust", "--parquet-chunk-mb", "0", pt_tok=pt_tok, procs=8)
    tokenize([data], o("rs-whole-t1"), tok, eod, "rust", "--parquet-chunk-mb", "0", pt_tok=pt_tok, procs=1)
    res["whole"] = same_tree(o("py-whole"), o("rs-whole"), "whole python vs rust")
    same_tree(o("rs-whole"), o("rs-whole-t1"), "whole rust 8 threads vs 1 thread")

    # 2) independent reference: tokenizers.encode of every text, read back through the .idx/.bin reader
    ndocs = 0
    for f, rel in zip(files, rels):
        ref = reference(f, tok, eod)
        got = docs_of(o("rs-whole"), rel)
        if got != ref:
            diff = next((i for i, (x, y) in enumerate(zip(got, ref)) if x != y), min(len(got), len(ref)))
            raise Fail(f"reference: {rel}: {len(got)} docs written, {len(ref)} expected, first difference at doc {diff}")
        ndocs += len(ref)
    res["reference_docs"] = ndocs
    # sources with no documents (0 rows, 0 row groups, only empty/null texts): an empty .bin and a valid 0-document .idx
    for rel in synth.EMPTY_SOURCES:
        pre = os.path.join(o("rs-whole"), P.strip_ext(rel) + "_text_document")
        check(os.path.getsize(pre + ".bin") == 0 and len(MMIdx(pre)) == 0, f"empty source {rel}: output is not empty")
        check(json.load(open(pre + ".manifest.json"))["docs"] == 0, f"empty source {rel}: manifest docs != 0")
    res["empty_sources"] = len(synth.EMPTY_SOURCES)
    dt = {str(MMIdx(p[:-4]).dtype) for p in glob.glob(os.path.join(o("rs-whole"), "**", "*.idx"), recursive=True)}
    res["dtype"] = ",".join(sorted(dt))

    # 3) row-group split into parts (tiny --parquet-chunk-mb): python vs rust, and parts concatenated == whole file
    tokenize([data], o("py-split"), tok, eod, "python", "--parquet-chunk-mb", "0.02")
    tokenize([data], o("rs-split"), tok, eod, "rust", "--parquet-chunk-mb", "0.02", pt_tok=pt_tok, procs=8)
    res["split"] = same_tree(o("py-split"), o("rs-split"), "split python vs rust")
    check(any(".rg" in f for f in outputs(o("rs-split"))), "split: no row-group parts were made")
    for rel in rels:
        check(docs_of(o("rs-split"), rel) == docs_of(o("rs-whole"), rel), f"split: parts of {rel} != whole file")

    # 4) --max-docs
    tokenize([data], o("py-max"), tok, eod, "python", "--max-docs", "37")
    tokenize([data], o("rs-max"), tok, eod, "rust", "--max-docs", "37", pt_tok=pt_tok)
    res["max_docs"] = same_tree(o("py-max"), o("rs-max"), "max-docs python vs rust")
    check(docs_of(o("rs-max"), rels[0]) == reference(files[0], tok, eod, limit=37), "max-docs: != reference")

    # 5) jsonl reader (python engine) writes the same tokens as the parquet twin
    jd = os.path.join(work, "jsonl")
    os.makedirs(jd, exist_ok=True)
    j = synth.write_jsonl_twin(files[0], os.path.join(jd, "a.jsonl"))
    tokenize([j], o("py-jsonl"), tok, eod, "python")
    check(docs_of(o("py-jsonl"), "a.jsonl") == docs_of(o("rs-whole"), rels[0]), "jsonl: != parquet twin")
    p_bin = glob.glob(os.path.join(o("rs-whole"), "a_text_document.bin"))[0]
    check(filecmp.cmp(p_bin, os.path.join(o("py-jsonl"), "a_text_document.bin"), shallow=False), "jsonl: .bin differs")

    # 6) resume: a rerun does nothing; a changed source is redone, and only it
    out = tokenize([data], o("rs-split"), tok, eod, "rust", "--parquet-chunk-mb", "0.02", pt_tok=pt_tok)
    check(" todo 0 " in out, f"resume: rerun was not a no-op: {out.splitlines()[0]}")
    before = {k: v["finished"] for k, v in manifests(o("rs-split")).items()}
    time.sleep(1.1)
    os.utime(files[1])
    out = tokenize([data], o("rs-split"), tok, eod, "rust", "--parquet-chunk-mb", "0.02", pt_tok=pt_tok)
    after = manifests(o("rs-split"))
    redone = {k for k in after if after[k]["finished"] != before[k]}
    want = {k for k in after if after[k]["src"] == files[1]}
    check(redone == want, f"resume: redone {sorted(redone)}, expected {sorted(want)}")
    same_tree(o("py-split"), o("rs-split"), "resume rerun vs python")  # still identical (mtime differs only in manifest)
    res["resume_redone"] = len(redone)
    return res, w


def first_diff(out, files, rels, tok, eod):
    """where an output differs from the reference: source, document, the text around the first differing token"""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    for f, rel in zip(files, rels):
        ref, got = reference(f, tok, eod), docs_of(out, rel)
        for i, (x, y) in enumerate(zip(got, ref)):
            if x != y:
                texts = [t for t in pq.read_table(f, columns=["text"]).column(0).to_pylist() if t]
                k = next(j for j, (u, v) in enumerate(zip(x + [None], y + [None])) if u != v)
                hf = Tokenizer.from_file(P.tokenizer_file(tok))
                return (f"{rel} doc {i}: first different token {k}: got {x[k:k + 6]} ({hf.decode(x[k:k + 6], skip_special_tokens=False)!r}) "
                        f"expected {y[k:k + 6]} ({hf.decode(y[k:k + 6], skip_special_tokens=False)!r}); text {texts[i][:120]!r}")
        if len(got) != len(ref):
            return f"{rel}: {len(got)} docs written, {len(ref)} expected"
    return "documents equal (difference is in the file layout)"


def run_gigatoken_suite(work, tok, eod, w):
    """the gigatoken engine against the outputs run_suite() wrote (python = reference) in w"""
    data = os.path.join(work, "data")
    files = P.list_inputs([data])
    rels = [os.path.relpath(f, data) for f in files]
    o = lambda s: os.path.join(w, s)
    res = {}

    def same(x, y, what):
        try:
            return same_tree(x, y, what)
        except Fail as e:
            raise Fail(f"{e}\n  first difference: {first_diff(y, files, rels, tok, eod)}")

    # whole files: default batching; tiny batches (many batches per file) with and without the writer thread, 1 thread
    tokenize([data], o("gt-whole"), tok, eod, "gigatoken", "--parquet-chunk-mb", "0", procs=8)
    res["whole"] = same(o("py-whole"), o("gt-whole"), "whole python vs gigatoken")
    tokenize([data], o("gt-whole-b"), tok, eod, "gigatoken", "--parquet-chunk-mb", "0", "--gt-batch-mb", "0.01", procs=8)
    same(o("py-whole"), o("gt-whole-b"), "whole python vs gigatoken (0.01 MiB batches, writer thread)")
    tokenize([data], o("gt-whole-b0"), tok, eod, "gigatoken", "--parquet-chunk-mb", "0", "--gt-batch-mb", "0.01",
             "--gt-write-queue", "0", procs=1)
    same(o("py-whole"), o("gt-whole-b0"), "whole python vs gigatoken (0.01 MiB batches, no writer thread, 1 thread)")
    tokenize([data], o("gt-whole-all"), tok, eod, "gigatoken", "--parquet-chunk-mb", "0", "--gt-batch-mb", "0", procs=8)
    same(o("py-whole"), o("gt-whole-all"), "whole python vs gigatoken (one batch per task)")
    # row-group parts, --max-docs, jsonl
    tokenize([data], o("gt-split"), tok, eod, "gigatoken", "--parquet-chunk-mb", "0.02", "--gt-batch-mb", "0.05", procs=8)
    res["split"] = same(o("py-split"), o("gt-split"), "split python vs gigatoken")
    tokenize([data], o("gt-max"), tok, eod, "gigatoken", "--max-docs", "37", "--gt-batch-mb", "0.001")
    res["max_docs"] = same(o("py-max"), o("gt-max"), "max-docs python vs gigatoken")
    j = os.path.join(work, "jsonl", "a.jsonl")
    tokenize([j], o("gt-jsonl"), tok, eod, "gigatoken", "--gt-batch-mb", "0.01")
    res["jsonl"] = same(o("py-jsonl"), o("gt-jsonl"), "jsonl python vs gigatoken")
    # outputs are interchangeable: gigatoken over a finished rust output directory does nothing
    out = tokenize([data], o("rs-split"), tok, eod, "gigatoken", "--parquet-chunk-mb", "0.02")
    check(" todo 0 " in out, f"gigatoken resume over rust output was not a no-op: {out.splitlines()[0]}")
    return res


def write_unicode_corpus(path):
    """every code point of the planes with assigned characters (0-3, 14; no surrogates) in short contexts: combining
    marks around (canonical reordering), letters and digits (pretokenizer classes), plus plain sentences with marks
    added in Unicode 11-17. Many of these code points are encoded differently by gigatoken and tokenizers (newer
    Unicode tables), so pt-tok must send the documents that contain them to tokenizers."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    cps = [c for p in (0, 1, 2, 3, 14) for c in range(p << 16, (p + 1) << 16) if not 0xD800 <= c <= 0xDFFF]
    docs = ["".join(f"a{chr(c)}a {chr(c)}\u0334 \u0301{chr(c)} {chr(c)}{chr(c)}1 " for c in cps[i:i + 96])
            for i in range(0, len(cps), 96)]
    docs += ["Text with new marks \u1ac6\u1aca and \u1acb\u1ace, Hebrew \u05c7\u05c8, more plain text.",
             "Only old marks: e\u0301\u0323 a\u0334\u0301 \u05d0\u05b7 and Hangul \ud55c\uae00.", "", None]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.table({"text": docs}), path, row_group_size=256)


def run_rust_gigatoken_suite(work, tok, eod, w, pt_tok):
    """pt-tok --engine gigatoken (build feature `gigatoken`) against the outputs run_suite() wrote (python =
    reference) in w, and on a corpus of every code point"""
    o = lambda s: os.path.join(w, s)
    gt = dict(pt_tok=pt_tok, rs_engine="gigatoken")
    data = os.path.join(work, "data")
    res = {}
    tokenize([data], o("gtrs-whole"), tok, eod, "rust", "--parquet-chunk-mb", "0", procs=8, **gt)
    res["whole"] = same_tree(o("py-whole"), o("gtrs-whole"), "whole python vs pt-tok gigatoken")
    tokenize([data], o("gtrs-whole-t1"), tok, eod, "rust", "--parquet-chunk-mb", "0", procs=1, **gt)
    same_tree(o("py-whole"), o("gtrs-whole-t1"), "whole python vs pt-tok gigatoken, 1 thread")
    tokenize([data], o("gtrs-split"), tok, eod, "rust", "--parquet-chunk-mb", "0.02", procs=8, **gt)
    res["split"] = same_tree(o("py-split"), o("gtrs-split"), "split python vs pt-tok gigatoken")
    tokenize([data], o("gtrs-max"), tok, eod, "rust", "--max-docs", "37", **gt)
    res["max_docs"] = same_tree(o("py-max"), o("gtrs-max"), "max-docs python vs pt-tok gigatoken")
    # every code point
    u = os.path.join(work, "unicode")
    if not os.path.isdir(u):
        write_unicode_corpus(os.path.join(u, "u.parquet"))
    tokenize([u], o("py-uni"), tok, eod, "python", "--parquet-chunk-mb", "0")
    tokenize([u], o("gtrs-uni"), tok, eod, "rust", "--parquet-chunk-mb", "0", procs=8, **gt)
    tokenize([u], o("gtrs-uni-split"), tok, eod, "rust", "--parquet-chunk-mb", "0.05", procs=8, **gt)
    res["unicode"] = same_tree(o("py-uni"), o("gtrs-uni"), "every code point: python vs pt-tok gigatoken")
    ref = reference(os.path.join(u, "u.parquet"), tok, eod)
    check(docs_of(o("gtrs-uni"), "u.parquet") == ref, "every code point: pt-tok gigatoken != tokenizers reference")
    check(docs_of(o("gtrs-uni-split"), "u.parquet") == ref, "every code point (row-group parts) != reference")
    res["unicode_docs"] = len(ref)
    # --engine auto without $PT_TOK_ENGINE: the driver picks rust (gigatoken build) and pt-tok uses gigatoken
    _, err = tokenize([data], o("gtrs-auto"), tok, eod, "auto", "--parquet-chunk-mb", "0.02", procs=8, pt_tok=pt_tok,
                      rs_engine=None, stderr=True)
    check("pt_tokenize: engine rust (pt-tok --engine auto)" in err, f"auto did not pick pt-tok's auto engine:\n{err}")
    check("pt-tok: engine gigatoken" in err, f"pt-tok auto did not use gigatoken:\n{err}")
    res["auto"] = same_tree(o("py-split"), o("gtrs-auto"), "split python vs --engine auto (pt-tok gigatoken)")
    return res


def pt_tok_has_gigatoken(pt_tok):
    r = subprocess.run([pt_tok, "--version"], capture_output=True, text=True)
    return "gigatoken" in r.stdout


def test_byte_identical(tmp_path):
    """pytest entry: tokenizers from $PT_TOK_TEST_TOKENIZER (':'-separated, optional), EOD from $PT_TOK_TEST_EOD"""
    assert main(["--work", str(tmp_path)] + sum((["--tokenizer", t] for t in
                os.environ.get("PT_TOK_TEST_TOKENIZER", "").split(":") if t), [])
                + (["--eod", os.environ["PT_TOK_TEST_EOD"]] if os.environ.get("PT_TOK_TEST_EOD") else [])) == 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokenizer", action="append", default=[], help="extra tokenizer.json (or dir); repeatable")
    ap.add_argument("--eod", default="<|endoftext|>", help="EOD token of the extra tokenizers")
    ap.add_argument("--pt-tok", default="", help="pt-tok binary (default: lookup of pt_tokenize.py)")
    ap.add_argument("--work", default="", help="work directory (default: a temporary one, removed at the end)")
    ap.add_argument("--no-gigatoken", action="store_true", help="do not test the gigatoken engine")
    a = ap.parse_args(argv)
    pt_tok = P.find_pt_tok(a.pt_tok)
    if not pt_tok:
        print("pt-tok not found: build it (scripts/build_pt_tok.sh) or pass --pt-tok", file=sys.stderr)
        return 2
    work = a.work or tempfile.mkdtemp(prefix="pt-tok-test-")
    os.makedirs(work, exist_ok=True)
    import tokenizers
    try:
        import gigatoken
        gtv = getattr(gigatoken, "__version__", None)
        if gtv is None:
            from importlib.metadata import version
            gtv = version("gigatoken")
    except ImportError:
        gtv = None
    if a.no_gigatoken:
        gtv = None
    rs_gt = not a.no_gigatoken and pt_tok_has_gigatoken(pt_tok)
    print(f"pt-tok {pt_tok} (gigatoken engine: {'tested' if rs_gt else 'not built'}); python tokenizers "
          f"{tokenizers.__version__}; gigatoken {gtv or 'not tested'}; work {work}")
    small = synth.train_small_tokenizer(os.path.join(work, "small-bpe.json"))
    cases = [(small, "<|endoftext|>")] + [(t, a.eod) for t in a.tokenizer]
    fails = 0
    for tok, eod in cases:
        t0 = time.time()
        try:
            r, w = run_suite(work, tok, eod, pt_tok)
            print(f"PASS {tok} python/rust: {json.dumps(r)} ({time.time() - t0:.1f}s)")
        except Fail as e:
            fails += 1
            print(f"FAIL {tok} python/rust: {e}")
            continue
        suites = ([("gigatoken", lambda: run_gigatoken_suite(work, tok, eod, w))] if gtv else []) + \
                 ([("pt-tok gigatoken", lambda: run_rust_gigatoken_suite(work, tok, eod, w, pt_tok))] if rs_gt else [])
        for label, suite in suites:
            t0 = time.time()
            try:
                r = suite()
                print(f"PASS {tok} {label}: {json.dumps(r)} ({time.time() - t0:.1f}s)")
            except Skip as e:
                print(f"SKIP {tok} {label}: {e}")
            except Fail as e:
                fails += 1
                print(f"FAIL {tok} {label}: {e}")
    if not a.work and not fails:
        shutil.rmtree(work, ignore_errors=True)
    print("ALL PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
