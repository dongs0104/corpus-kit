"""--engine auto: which engine pt_tokenize.py / pt_tokenize_ray.py pick, and that the pick writes the same files.

  python tests/test_auto_engine.py [--pt-tok PATH] [--pt-tok-plain PATH] [--work DIR]

Unit part (always): pick_engine() with fake pt-tok binaries (built with / without the gigatoken feature, as
`pt-tok --version` reports it) and a fake gigatoken check (usable / not installed / cannot encode the tokenizer), the
engine passed to pt-tok ($PT_TOK_ENGINE, else auto for a gigatoken build), and the real gigatoken check on a Unigram
tokenizer and with the package hidden.
End-to-end part: pt_tokenize.py --engine auto on the synthetic corpus with the real binaries (--pt-tok = a build with
the feature, --pt-tok-plain = one without; each part runs when that build is given or found), compared with the
python engine: the engine printed on stderr and the output files.
"""
import argparse, os, shutil, stat, subprocess, sys, tempfile, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "python")]
import synth  # noqa: E402
import pt_tokenize as P  # noqa: E402
from test_byte_identical import Fail, check, same_tree, tokenize  # noqa: E402


def fake_pt_tok(path, gigatoken):
    """a script that answers --version like pt-tok with or without the gigatoken feature"""
    v = "pt-tok 0.1.0 (tokenizers 0.23.2" + (", gigatoken 0.11.0)" if gigatoken else ")")
    with open(path, "w") as f:
        f.write(f"#!/bin/sh\n[ \"$1\" = --version ] && echo '{v}' && exit 0\nexit 2\n")
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
    return path


def gt_ok():
    return "ENGINE"


def gt_missing():
    raise P.GigatokenUnsupported("--engine gigatoken needs the gigatoken package (pip install gigatoken): ImportError")


def gt_unsupported():
    raise P.GigatokenUnsupported("gigatoken cannot load x.json: ValueError: Unsupported model type \"Unigram\"")


def unit(work):
    gt_bin = fake_pt_tok(os.path.join(work, "pt-tok-gt"), True)
    hf_bin = fake_pt_tok(os.path.join(work, "pt-tok-hf"), False)
    a = types.SimpleNamespace(engine="auto", gt_cache_mb=0)
    cases = [  # binary, every task parquet, gigatoken check -> engine, warnings
        (gt_bin, True, gt_ok, "rust", 0),
        (gt_bin, True, gt_unsupported, "rust", 0),   # pt-tok decides (its auto falls back to tokenizers)
        (gt_bin, False, gt_ok, "gigatoken", 0),      # jsonl: pt-tok cannot read it
        (gt_bin, False, gt_missing, "python", 0),
        (hf_bin, True, gt_ok, "gigatoken", 0),
        (hf_bin, True, gt_missing, "rust", 0),
        (hf_bin, True, gt_unsupported, "rust", 1),
        (hf_bin, False, gt_unsupported, "python", 1),
        (None, True, gt_ok, "gigatoken", 0),
        (None, True, gt_missing, "python", 0),
        (None, True, gt_unsupported, "python", 1),
    ]
    for binary, parquet, gt, want, nwarn in cases:
        logs = []
        e, why, obj = P.pick_engine(a, binary, parquet, try_gigatoken=gt, log=logs.append)
        what = f"{os.path.basename(binary or 'no pt-tok')} parquet={parquet} {gt.__name__}"
        check(e == want, f"auto ({what}): {e} ({why}), expected {want}")
        check(len(logs) == nwarn, f"auto ({what}): warnings {logs}, expected {nwarn}")
        check(why.startswith("auto: "), f"auto ({what}): reason {why!r}")
        check((obj == "ENGINE") == (e == "gigatoken"), f"auto ({what}): gigatoken engine object not passed on")
        print(f"ok  {what:45s} -> {e:9s} {why}" + (f"  [{logs[0][:60]}...]" if logs else ""))
    for e in ("rust", "python", "gigatoken"):  # explicit engines are not changed
        check(P.pick_engine(types.SimpleNamespace(engine=e), gt_bin, True, try_gigatoken=gt_unsupported)[0] == e,
              f"--engine {e} changed")
    # pt-tok's engine: $PT_TOK_ENGINE, else auto for a gigatoken build, else pt-tok's default (hf)
    old = os.environ.pop("PT_TOK_ENGINE", None)
    try:
        check(P.pt_tok_engine(gt_bin) == "auto", "gigatoken build: pt-tok engine should be auto")
        check(P.pt_tok_engine(hf_bin) == "", "plain build: pt-tok engine should be its default")
        os.environ["PT_TOK_ENGINE"] = "hf"
        check(P.pt_tok_engine(gt_bin) == "hf", "$PT_TOK_ENGINE must win")
    finally:
        os.environ.pop("PT_TOK_ENGINE", None)
        if old is not None:
            os.environ["PT_TOK_ENGINE"] = old
    a = types.SimpleNamespace(tokenizer="t.json", eod="<e>", key="text", gt_cache_mb=64)
    check(P.pt_tok_cmd("b", a, 8, "auto")[-4:] == ["--engine", "auto", "--gt-cache-mb", "64"], "pt_tok_cmd auto")
    check("--engine" not in P.pt_tok_cmd("b", a, 8, ""), "pt_tok_cmd default")
    check("--gt-cache-mb" not in P.pt_tok_cmd("b", a, 8, "hf"), "pt_tok_cmd hf")
    print("PASS unit: pick_engine, pt_tok_engine, pt_tok_cmd")


def real_gigatoken_checks(work):
    """the default gigatoken check (GigatokenEngine) on a Unigram tokenizer, and with the package hidden"""
    uni = synth.train_unigram_tokenizer(os.path.join(work, "unigram.json"))
    a = types.SimpleNamespace(engine="auto", tokenizer=uni, eod="<|endoftext|>", key="text", max_docs=0, procs=2,
                              gt_cache_mb=0, gt_batch_mb=16, gt_write_queue=2)
    saved = sys.modules.get("gigatoken", False)
    try:
        import gigatoken  # noqa: F401
        have = True
    except ImportError:
        have = False
    if have:
        logs = []
        e, why, _ = P.pick_engine(a, None, True, log=logs.append)
        check(e == "python" and len(logs) == 1 and "gigatoken cannot load" in logs[0],
              f"Unigram: {e} ({why}) {logs}")
        print(f"ok  Unigram tokenizer, real gigatoken -> {e}: {why}  [{logs[0][:80]}...]")
    sys.modules["gigatoken"] = None  # import gigatoken -> ImportError, as if not installed
    try:
        logs = []
        small = synth.train_small_tokenizer(os.path.join(work, "small-bpe.json"))
        e, why, _ = P.pick_engine(types.SimpleNamespace(**dict(vars(a), tokenizer=small)), None, True, log=logs.append)
        check(e == "python" and not logs and "not installed" in why, f"no gigatoken: {e} ({why}) {logs}")
        print(f"ok  gigatoken hidden -> {e}: {why}")
    finally:
        if saved is False:
            sys.modules.pop("gigatoken", None)
        else:
            sys.modules["gigatoken"] = saved
    print("PASS gigatoken check: Unigram -> fallback with one warning; no package -> fallback without warning")
    return uni


def end_to_end(work, gt_bin, plain_bin, uni):
    data = os.path.join(work, "data")
    synth.write_corpus(data)
    small = synth.train_small_tokenizer(os.path.join(work, "small-bpe.json"))
    os.makedirs(os.path.join(work, "jsonl"), exist_ok=True)
    j = synth.write_jsonl_twin(P.list_inputs([data])[0], os.path.join(work, "jsonl", "a.jsonl"))
    hide = os.path.join(work, "hide-gigatoken")  # PYTHONPATH entry whose gigatoken cannot be imported
    os.makedirs(os.path.join(hide, "gigatoken"), exist_ok=True)
    with open(os.path.join(hide, "gigatoken", "__init__.py"), "w") as f:
        f.write("raise ImportError('hidden by test_auto_engine')\n")
    try:
        import gigatoken  # noqa: F401
        have_gt = True
    except ImportError:
        have_gt = False
    o = lambda s: os.path.join(work, "out", s)
    eod = "<|endoftext|>"
    for tok, name in ((small, "bpe"), (uni, "unigram")):
        tokenize([data], o(f"py-{name}"), tok, eod, "python", "--parquet-chunk-mb", "0.02")
    tokenize([j], o("py-jsonl"), small, eod, "python")

    def run(what, src, tok, name, ref, binary, want, want_pt=None, hide_gt=False):
        old = os.environ.get("PYTHONPATH")
        if hide_gt:
            os.environ["PYTHONPATH"] = hide + (os.pathsep + old if old else "")
        try:
            out, err = tokenize(src, o(name), tok, eod, "auto", "--parquet-chunk-mb", "0.02", pt_tok=binary,
                                rs_engine=None, stderr=True)
        finally:
            if hide_gt:
                if old is None:
                    os.environ.pop("PYTHONPATH", None)
                else:
                    os.environ["PYTHONPATH"] = old
        line = next((x for x in err.splitlines() if x.startswith("pt_tokenize: engine")), "")
        check(line.startswith(f"pt_tokenize: engine {want}"), f"{what}: expected {want}, stderr:\n{err}")
        if want_pt:
            check(want_pt in err, f"{what}: expected {want_pt!r} from pt-tok, stderr:\n{err}")
        n = same_tree(ref, o(name), f"{what} vs python")
        warn = [x for x in err.splitlines() if "warning: gigatoken not used" in x]
        print(f"PASS e2e {what}: {line[len('pt_tokenize: '):]} ({n} files identical to python"
              + (f"; {warn[0][len('pt_tokenize: '):][:70]}..." if warn else "") + ")")

    if gt_bin:
        run("gigatoken build, BPE", [data], small, "a1", o("py-bpe"), gt_bin, "rust (pt-tok --engine auto)",
            "pt-tok: engine gigatoken")
        run("gigatoken build, Unigram", [data], uni, "a2", o("py-unigram"), gt_bin, "rust (pt-tok --engine auto)",
            "pt-tok: engine hf (gigatoken not used")
    if plain_bin:
        if have_gt:
            run("plain build, BPE, gigatoken package", [data], small, "b1", o("py-bpe"), plain_bin, "gigatoken")
            run("plain build, Unigram, gigatoken package", [data], uni, "b2", o("py-unigram"), plain_bin,
                "rust (pt-tok --engine hf)", "pt-tok: engine hf")
        run("plain build, BPE, no gigatoken package", [data], small, "b3", o("py-bpe"), plain_bin,
            "rust (pt-tok --engine hf)", "pt-tok: engine hf", hide_gt=True)
    if have_gt:
        run("jsonl, gigatoken package", [j], small, "c1", o("py-jsonl"), gt_bin or plain_bin, "gigatoken")
    run("jsonl, no gigatoken package", [j], small, "c2", o("py-jsonl"), gt_bin or plain_bin, "python", hide_gt=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pt-tok", default="", help="pt-tok built with the gigatoken feature (default: the lookup)")
    ap.add_argument("--pt-tok-plain", default="", help="pt-tok built without it (default: none; that part is skipped)")
    ap.add_argument("--work", default="")
    a = ap.parse_args(argv)
    work = a.work or tempfile.mkdtemp(prefix="pt-tok-auto-test-")
    os.makedirs(work, exist_ok=True)
    os.environ.pop("PT_TOK_ENGINE", None)
    found = P.find_pt_tok(a.pt_tok)
    gt_bin = found if found and P.pt_tok_has_gigatoken(found) else None
    plain_bin = a.pt_tok_plain or (found if found and not gt_bin else None)
    if plain_bin:
        check(not P.pt_tok_has_gigatoken(plain_bin), f"--pt-tok-plain {plain_bin} is a gigatoken build")
    print(f"pt-tok with gigatoken: {gt_bin or 'none'}; without: {plain_bin or 'none'}; work {work}")
    try:
        unit(work)
        uni = real_gigatoken_checks(work)
        end_to_end(work, gt_bin, plain_bin, uni)
    except Fail as e:
        print(f"FAIL {e}")
        return 1
    if not a.work:
        shutil.rmtree(work, ignore_errors=True)
    print("ALL PASS")
    return 0


def test_auto_engine():
    assert main([]) == 0


if __name__ == "__main__":
    sys.exit(main())
