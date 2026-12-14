"""End-to-end tests for tierdata-rs and the offline tools. No pytest required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "scripts")]
import dedup_decontam as decon
from dedup_view import build
from marin_reference import identity, xx

BIN = os.getenv("TIERDATA_RS", ROOT / "tierdata-rs/target/release/tierdata-rs")


class Cases(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.w = Path(tmp.name)
        self.count = 0

    def run_rows(self, texts, *flags, jsonl=False, **columns):
        self.count += 1
        d = self.w / str(self.count)
        d.mkdir()
        run = d / "run"
        table = pa.table(dict(text=pa.array(texts, type=pa.string()), **columns))
        if jsonl:
            path = d / "input.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in table.to_pylist()))
        else:
            path = d / "input.parquet"
            pq.write_table(table, path, row_group_size=4096 if len(texts) > 1000 else 3)
        result = subprocess.run([BIN, "dedup", "all", "--run", run, "--sources", f"src={path}",
                                 "--threads", "4", "--partitions", "3", *flags],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        out = pq.read_table(run / "out/src/input.parquet").to_pydict()
        summary = json.loads((run / "summary.json").read_text())
        expected = sum(len(s or "") for s, k in zip(texts, out["keep"]) if k)
        for section in [summary, summary["sources"][0]]:
            self.assertEqual(section["chars_kept"], expected)
            self.assertEqual(section["kept"], sum(out["keep"]))
            self.assertEqual(section["removed"], len(texts) - sum(out["keep"]))
        return out, summary, run

    def test_blank_exact_and_ids(self):
        docs = [None, "", " \t", "Ab", "ab", "Ab"]
        base, s, _ = self.run_rows(docs)
        self.assertEqual(base["keep"], [True]*4 + [False, False])
        self.assertEqual(s["blank_text"], 3)
        self.assertEqual(s["null_text"], 1)
        raw, s, _ = self.run_rows(docs, "--exact-key", "raw128", "--drop-blank")
        self.assertEqual(raw["keep"], [False]*3 + [True, True, False])
        self.assertEqual(s["dropped_blank"], 3)
        for fmt in [True, False]:
            ids, _, _ = self.run_rows(["a", "bb", "b"], "--exact-key", "id", id=[3, 3, 4], jsonl=fmt)
            self.assertEqual(ids["keep"], [True, False, True])

    def test_priority_and_reuse(self):
        # The command lists z first. Equal-length fuzzy ties are independent
        # of source priority, but a byte-identical later copy must lose.
        first, later = self.w / "first", self.w / "later"
        first.mkdir()
        later.mkdir()
        a, b = sorted(["Hello world", "HELLO WORLD"], key=identity, reverse=True)
        pq.write_table(pa.table({"text": ["x", "x", a]}), first / "a.parquet")
        pq.write_table(pa.table({"text": ["x"]}), first / "b.parquet")
        pq.write_table(pa.table({"text": ["x", b, b]}), later / "c.parquet")
        for run, opts in [
            ("base", ["--sources", f"z={first}/,a={later}/", "--files-per-task", "2"]),
            ("again", ["--map-from", self.w / "base"]),
        ]:
            root = self.w / run
            subprocess.run([BIN, "dedup", "all", "--run", root, "--profile", "marin",
                            "--threads", "4", "--partitions", "3", *opts], check=True,
                           stdout=subprocess.DEVNULL)
            out = root / "out"
            self.assertEqual(pq.read_table(out / "z/a.parquet")["keep"].to_pylist(), [True, False, False])
            self.assertEqual(pq.read_table(out / "z/b.parquet")["keep"].to_pylist(), [False])
            self.assertEqual(pq.read_table(out / "a/c.parquet")["keep"].to_pylist(), [False, True, False])
            summary = json.loads((root / "summary.json").read_text())
            self.assertEqual([x["chars_kept"] for x in summary["sources"]], [1, len(b)])

    def test_v6_pre_skips(self):
        seq = "ACGTUN"*100
        text = "once upon a time there was a fox"
        docs = [seq, seq, seq.lower(), text, text.upper(), None, " "]
        dna = "science/marin-hero::dna%2Ffunctional-regions/und/0/unresolved"
        buckets = ["other"]*3 + [dna]*2 + ["other"]*2
        for fmt in (False, True):
            out, s, run = self.run_rows(docs, "--profile", "v6", "--seq-guard", "on", bucket=buckets, jsonl=fmt)
            self.assertEqual(out["keep"], [True, False, True, True, True, False, False])
            self.assertEqual(s["profile"], "v6")
            self.assertEqual(s["lsh"]["records"], 5)
            self.assertEqual(s["seq_skipped"], 3)
            self.assertEqual(s["sources"][0]["seq_skipped"], 3)
            self.assertEqual(s["map_exempt"], 2)
            opts = json.loads((run/"plan.json").read_text())["options"]
            self.assertEqual(opts["minhash"], "oph")
            self.assertEqual(opts["bucket_sources"], sorted(opts["bucket_sources"]))
        out, s, _ = self.run_rows(docs, "--profile", "v6", "--keep-blank")
        self.assertEqual(s["seq_skipped"], 0)
        self.assertEqual(sum(out["keep"]), 4)
        self.assertEqual(out["keep"][-2:], [True, True])

    def test_sketch_modes_and_auto(self):
        words = "one two three four five six seven eight"
        for sketch in ("perm", "oph", "superminhash"):
            docs = [words, words.upper(), "x", "X", "abc", "abc", ""]
            out, _, run = self.run_rows(docs, "--profile", "marin", "--minhash", sketch)
            self.assertEqual(sum(out["keep"]), 3)
            self.assertEqual(json.loads((run/"plan.json").read_text())["options"]["minhash"], sketch)
        docs = [words, "가나다라마바", "中文日文汉字", "ภาษาไทย"]
        _, s, _ = self.run_rows(docs, "--profile", "marin", "--shingle", "auto", "--word-bands", "3x7")
        self.assertEqual(s["sources"][0]["script_docs"], dict(other=1, ko=1, cjk=1, sea=1))
        self.assertEqual(s["lsh"]["records"], 4+3+26*3)
        for extra in (["--word-bands", "30x11"], ["--minhash", "bad"], ["--seq-guard", "maybe"]):
            cmd = [BIN, "dedup", "plan", "--profile", "marin", "--shingle", "auto", *extra,
                   "--run", self.w/"bad", "--sources", f"data={ROOT}/examples/data/sample.parquet"]
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)

    def test_profile(self):
        # CleanText removes punctuation. Verification keeps punctuation, and compares
        # whole tokens in Chinese. Order of equal lengths follows the raw content ID.
        a, b = "a one two three four five", "A ONE TWO THREE FOUR FIVE"
        docs = [a, b, "三四五六七", "三四五六七!", a, None, " ", "X", "x"]
        out, s, run = self.run_rows(docs, "--profile", "marin", "--rg-per-task", "1")
        self.assertEqual(out["keep"][:2], [identity(a) < identity(b), identity(a) > identity(b)])
        self.assertEqual(out["keep"][2:7], [True, True, False, False, False])
        self.assertEqual(out["keep"][7:], [False, True])
        self.assertEqual(out["cluster_id"][4], out["cluster_id"][0])
        self.assertGreater(s["rep_verify"]["union_find_removed"], s["rep_verify"]["removed"])
        self.assertEqual(s["verify"]["sig_bytes_read_by_gather"], 0)
        plan = json.loads((run / "plan.json").read_text())
        self.assertEqual(plan["max_chars"], 500000)
        self.assertEqual([plan["params"][k] for k in ["num_perm", "bands", "rows"]], [286, 26, 11])
        self.assertEqual(plan["options"]["verify_doc_cap"], 8 << 20)
        self.assertEqual(plan["options"]["verify_cluster_cap"], 256 << 20)

    def test_clean_ws_and_caps(self):
        flags = ["--shingle", "char5", "--digits", "keep", "--edge", "lsh-only", "--exact-key", "raw128"]
        x = ["alpha-beta", "alphabeta"]
        self.assertEqual(self.run_rows(x, *flags, "--clean", "marin")[0]["keep"], [True, False])
        docs = ["hello" + " "*200 + t for t in ("red", "blue")]
        _, s, _ = self.run_rows(docs, *flags, "--max-ws-run", "128", "--max-chars", "136")
        self.assertEqual(s["verify"]["docs_with_edge"], 0)
        self.assertEqual(self.run_rows(docs, *flags, "--max-chars", "136")[0]["keep"], [False, True])
        docs = ["one two three four", "one two three five"]
        opt = [*flags, "--max-chars", "13", "--text-ngram", "marin", "--big-split", "marin"]
        self.assertEqual(sum(self.run_rows(docs, *opt)[0]["keep"]), 2)
        self.assertEqual(sum(self.run_rows(docs, *opt, "--verify-doc-cap", "13")[0]["keep"]), 1)
        self.assertEqual(sum(self.run_rows(docs, *opt, "--verify-doc-cap", "13",
                                           "--verify-cluster-cap", "25")[0]["keep"]), 2)

    def test_indexed_cluster(self):
        docs = ["same prefix " + str(i) for i in range(257)] + ["SAME PREFIX 100"]
        out, _, _ = self.run_rows(docs, "--profile", "marin", "--max-chars", "10")
        self.assertEqual(sum(out["keep"]), 257)

    def test_oversized_component(self):
        # One LSH component with 100001 distinct raw IDs, and 128 pairs of
        # casefold matches. Only pairs in the same subdivision can meet.
        docs = [f"index{i}" for i in range(99873)]
        docs.extend(s.upper() for s in docs[:128])
        out, s, _ = self.run_rows(docs, "--profile", "marin", "--max-chars", "5")
        self.assertEqual(s["rep_verify"]["union_find_removed"], 100000)
        pairs = [(i, 99873+i) for i in range(128)]
        expected = [max((i, j), key=lambda k: identity(docs[k])) for i, j in pairs
                    if xx(identity(docs[i])) % 16 == xx(identity(docs[j])) % 16]
        self.assertGreater(len(expected), 0)
        self.assertEqual([i for i, keep in enumerate(out["keep"]) if not keep], sorted(expected))

    def test_exemption_and_write_filters(self):
        ex = self.w / "ex"
        ex.write_text("skip\n")
        ids = self.w / "drop"
        ids.write_text("1\n3\n")
        for fmt in [True, False]:
            out, s, run = self.run_rows(["one two three four five", "one two three four five",
                                          "one TWO three four five", "other", ""],
                                         "--profile", "marin", "--exempt-col", "grp", "--exempt-values", ex,
                                         "--drop-ids", ids, id=[0, 1, 2, 3, 4],
                                         grp=["skip", "skip", "no", "no", "skip"], jsonl=fmt)
            self.assertEqual(out["keep"], [True, False, True, False, False])
            self.assertEqual((s["dropped_ids"], s["drop_id_matches"], s["dropped_blank"]), (1, 2, 1))
            self.assertEqual(s["lsh"]["records"], 4 + 2*26)
            self.assertEqual(sum(json.loads(f.read_text())["text_bytes_read"] for f in
                                 (run / "simg").glob("*.json")), 0)

    def test_view(self):
        texts = ["original"]*6
        messages = [json.dumps([{"role": "system", "content": "instruction"},
                                {"role": "developer", "content": "secret"},
                                {"role": "user", "content": [{"type": "text", "text":
                                 f"header\nheader\n<system-reminder>ignore\nthis</system-reminder>task {i}"}]},
                                {"role": "assistant", "content": None, "tools": ["definition"]},
                                {"role": "tool", "content": f"result {i}"}]) for i in range(6)]
        inputs = []
        for i in range(2):
            p = self.w / f"{i}.parquet"
            inputs.append(p)
            pq.write_table(pa.table(dict(text=texts, messages=messages, source=["a"]*5 + ["b"])).slice(3*i, 3), p)
        build(inputs, self.w / "views", source="source")
        t = pq.read_table(self.w / "views")
        self.assertEqual(t["text"].to_pylist(), texts)
        self.assertEqual(t["messages"].to_pylist(), messages)
        self.assertEqual(t["dedup_view"][0].as_py(), "task 0\nresult 0")
        self.assertIn("header", t["dedup_view"][5].as_py())

    def test_bulk_bloom(self):
        if not os.getenv("MARIN_BLOOM"):
            self.skipTest("set MARIN_BLOOM to the compiled shared library")
        text = " ".join(["123"]*25 + ["한글", "é", "A", "42"]*22 + ["000"]*27)
        expected = list(decon.features(text))
        slow = decon.Bloom(500)
        self.assertEqual(slow.batch(expected, insert=True), len(expected))
        probes = expected + list(range(100))
        matches = slow.batch(probes)
        try:
            decon.native(Path(os.environ["MARIN_BLOOM"]))
            self.assertEqual(list(decon.features(text)), expected)
            fast = decon.Bloom(500)
            self.assertEqual(fast.batch(expected, insert=True), len(expected))
            self.assertEqual(fast.data, slow.data)
            self.assertEqual(list(fast.batch(probes)), matches)
        finally:
            decon.NATIVE = None

    def test_eval_lock(self):
        catalog = decon.CATALOG
        lock = ROOT / "python" / catalog["manifest"]
        items = list(map(json.loads, lock.read_text().splitlines()))
        expected = ({"lmh/"+x for x in catalog["lmh_groups"] + catalog["lmh_best_effort"]}
                    | {"pinned/micro210-"+x for x in catalog["micro"]}
                    | {"pinned/"+x for x in catalog["pinned"] if x != "micro210"}
                    | {"aa/"+x for x in catalog["aa"]}
                    | {"uncheatable/"+x for x in catalog["uncheatable"]})
        self.assertEqual({x["entry"] for x in items}, expected)
        for x in items:
            self.assertEqual(x["status"] == "ok", bool(x["files"]))
            if x["entry"].startswith("aa/"):
                self.assertEqual(x["revision"], catalog["aa"][x["entry"][3:]]["source_revision"])
            if x["entry"].startswith("pinned/") and x["files"]:
                key = x["entry"][7:]
                ref = catalog["pinned"]["micro210" if key.startswith("micro210-") else key]
                self.assertEqual(x["revision"], ref["revision"])
                self.assertEqual(x["files"][0]["sha256"], ref["sha256"])
        self.assertEqual(decon.raw_text({"context": "omit", "premise": "omit", "question": "Q",
                                        "options": ["a", "b"]}), "a\n\nb\n\nQ")

    def rust_decon(self, data, ev, cap, *opts):
        index = self.w / "rust-index"
        out = self.w / "flags"
        subprocess.run([BIN, "decontam", "build", "--input", data, "--index", index,
                        "--eval", ev, "--capacity", str(cap), "--threads", "4", *opts], check=True)
        cmd = [BIN, "decontam", "scan", "--index", index, "--out", out, "--threads", "4"]
        subprocess.run(cmd + ["--max-tasks", "1"], check=True)
        files = list(out.glob("part-*.parquet"))
        self.assertEqual(len(files), 1)
        timestamp = files[0].stat().st_mtime_ns
        subprocess.run(cmd, check=True)
        self.assertEqual(timestamp, files[0].stat().st_mtime_ns)
        flags = pq.read_table(sorted(out.glob("part-*.parquet")))
        self.assertEqual(flags.column_names, ["id", "source", "reason", "score"])
        return index, flags.to_pydict()

    def test_rust_overlap(self):
        q = " ".join(f"word{i}" for i in range(14))
        short = "a short problem"
        repeated = " ".join(["é"]*30)
        long = " ".join("東京" * (i % 4 + 1) for i in range(33))
        rows = [q, short, "123 456 789", q + " two extra\n\nunrelated",
                q + " three extra words", "prefix\n\n" + short,
                q.replace("word5 ", "word5\n\n"), q.replace(" ", "\x1d"),
                repeated, long, long.replace(" ", "\u2003"), None, "",
                "x\n\n" + q.rsplit(" ", 1)[0], "1 2 3\n\n" + short]
        ev = self.w / "eval.parquet"
        pq.write_table(pa.table({"text": [q, short, repeated, long]}), ev)
        data = self.w / "docs.parquet"
        pq.write_table(pa.table({"text": rows, "id": list(range(len(rows))),
                                 "src": list(map(str, range(len(rows))))}), data)
        bloom, _ = decon.build_bloom(None, [ev], 500)
        expected = [str(i) for i, row in enumerate(rows) if decon.contaminated(row or "", bloom, set())]
        index, flags = self.rust_decon(data, ev, 500, "--source-col", "src")
        self.assertEqual((index/"bloom").read_bytes(), bloom.data)
        self.assertEqual(flags["id"], expected)
        self.assertIn(0.5, flags["score"])
        self.assertIn("single_long", flags["reason"])
        self.assertIn("record", flags["reason"])

    def test_rust_df(self):
        q = " ".join(f"word{i}" for i in range(14))
        ev = self.w / "eval.jsonl"
        ev.write_text(json.dumps({"text": q}))
        data = self.w / "df.parquet"
        rows = [(src, q) for src, n in zip("abc", [23, 23, 4]) for _ in range(n)]
        rows += [("d", "filler")] * 4975 + [("d", q)] * 25
        rows += [("e", "filler")] * 5000 + [("e", q)] * 25
        pq.write_table(pa.table({"src": [s for s, _ in rows], "text": [t for _, t in rows],
                                 "id": list(range(len(rows)))}), data, row_group_size=500)
        index, flags = self.rust_decon(data, ev, 500, "--source-col", "src")
        df = json.loads((index/"df.json").read_text())
        self.assertEqual(len(df["common"]), 2)
        self.assertEqual([len(df["local"][k]) for k in "abcde"], [2, 2, 0, 2, 0])
        self.assertEqual(flags["id"], [])

    def test_global_prefix(self):
        # A and B contribute 49 records. C's only match is row 1,000,001.
        # Empty rows count towards the prefix across file boundaries.
        root = self.w / "parts"
        root.mkdir()
        q = "one two three"
        ev = self.w / "eval.jsonl"
        ev.write_text(json.dumps({"text": q}))
        with pq.ParquetWriter(root/"part-0.parquet", pa.schema([
                ("src", pa.string()), ("text", pa.string()), ("id", pa.int64())])) as w:
            block = pa.table({"src": ["c"]*10000, "text": [""]*10000, "id": list(range(10000))})
            for _ in range(100):
                w.write_table(block)
        pq.write_table(pa.table({"src": ["a"]*25 + ["b"]*24 + ["c"],
                                 "text": [q]*50, "id": list(range(50))}), root/"part-1.parquet")
        index, flags = self.rust_decon(root, ev, 500, "--source-col", "src")
        self.assertFalse(json.loads((index/"df.json").read_text())["common"])
        self.assertEqual(flags["id"], ["49"])

    def test_permutation_seed(self):
        words = "one two three four five six seven"
        keys = []
        for extra in ([], ["--minhash-seed", "42"], ["--minhash-seed", "43"]):
            _, _, run = self.run_rows([words], "--profile", "marin", *extra)
            keys.append(next((run/"map").glob("*.bin")).read_bytes())
        self.assertEqual(keys[0], keys[1])
        self.assertNotEqual(keys[0], keys[2])

    def test_distributed_decon(self):
        root = self.w / "export/data"
        a, b = (" ".join(f"{word}{i}" for i in range(20)) for word in ("alpha", "beta"))
        p = root / "domain"
        p.mkdir(parents=True)
        for j in range(6):
            pq.write_table(pa.table({"bucket": ["domain/set/en", "domain/set/ko"],
                                     "id": [str(2*j), str(2*j+1)],
                                     "text": [a, b if j == 2 else "other"]}),
                           p / f"part-{j}.parquet")
        ev = self.w / "eval.jsonl"
        ev.write_text("".join(json.dumps({"text": s})+"\n" for s in (a, b)))
        index = self.w / "bloom"
        subprocess.run([sys.executable, decon.__file__, "--eval", ev, "--save-index", index,
                        "--output", index, "--capacity", "100"], check=True)
        cmd = [sys.executable, ROOT / "scripts/marin_scan.py", root, "--index", index,
               "--df", self.w / "df.json", "--workers", "2"]
        subprocess.run(cmd + ["--prepare"], check=True)
        found = []
        for rank in range(3):
            path = self.w / f"part{rank}"
            subprocess.run(cmd + ["--nodes", "3", "--rank", str(rank), "--output", path], check=True)
            found.extend(path.read_text().splitlines())
        # Only a crosses the per-source cutoff of five across all shards.
        self.assertEqual(found, ["5"])
        (p / ".part-9.tmp").write_bytes(b"unfinished")
        (p / ".part-9.parquet").write_bytes(b"hidden")
        rust, flags = self.rust_decon(root, ev, 100)
        self.assertEqual((rust/"bloom").read_bytes(), index.read_bytes())
        self.assertEqual(flags["id"], found)
        self.assertEqual(flags["source"], ["domain/set"])

    def test_decon(self):
        q = " ".join(f"word{i}" for i in range(14))
        short = "a short problem"
        bloom = decon.Bloom(500)
        for h in decon.features(q + "\n\n" + q):
            bloom.add(h)
        for h in decon.features(short):
            bloom.add(h)
        self.assertFalse(list(decon.features("123 456 789")))
        self.assertTrue(decon.contaminated(short, bloom, set()))
        self.assertTrue(decon.contaminated(q + " two extra\n\nunrelated", bloom, set()))
        self.assertFalse(decon.contaminated(q + " three extra words", bloom, set()))
        self.assertFalse(decon.contaminated("prefix\n\n" + short, bloom, set()))
        self.assertTrue(decon.contaminated(q.replace("word5 ", "word5\n\n"), bloom, set()))
        rows = [(s, i, q) for s, n in zip("abc", [23, 23, 4]) for i in range(n)]
        local, common = decon.drop_sets(rows, bloom)
        self.assertEqual(len(common), 2)
        self.assertEqual(len(local["a"]), 2)
        self.assertFalse(local["c"])
        self.assertFalse(decon.drop_sets(rows[:-1], bloom)[1])
        self.assertFalse(decon.drop_sets([("a", i, q) for i in range(50)], bloom)[1])
        prefix = [("a", i, "filler") for i in range(5000)]
        self.assertFalse(decon.drop_sets(prefix + [("a", i, q) for i in range(25)], bloom)[0]["a"])
        self.assertFalse(decon.drop_sets(prefix[24:] + [("a", i, q) for i in range(24)], bloom)[0]["a"])
        self.assertEqual(len(decon.drop_sets(prefix[25:] + [("a", i, q) for i in range(25)], bloom)[0]["a"]), 2)
        data = self.w / "input.parquet"
        pq.write_table(pa.table({"text": [q, short, "unrelated"], "id": [1, 2, 3]}), data)
        drop = self.w / "drop"
        subprocess.run([sys.executable, decon.__file__, data, "--eval", data, "--output", drop,
                        "--capacity", "500"], check=True)
        self.assertEqual(drop.read_text().splitlines(), ["1", "2"])
        index, flags = self.rust_decon(data, data, 500)
        self.assertEqual(flags["id"], ["1", "2"])
        for fmt in [False, True]:
            out, summary, _ = self.run_rows([q, short, "unrelated", None], "--profile", "v6",
                                             "--decontam-index", index, "--rg-per-task", "1", jsonl=fmt)
            self.assertEqual(out["keep"], [False, False, True, False])
            self.assertEqual(summary["decontam_matches"], 2)
            self.assertEqual(summary["dropped_decontam"], 2)
        self.assertEqual(self.run_rows([q, short, "unrelated"], "--drop-ids", drop, id=[1, 2, 3])[0]["keep"],
                         [False, False, True])


if __name__ == "__main__":
    unittest.main()
