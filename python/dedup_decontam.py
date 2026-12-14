"""Offline Marin decontamination. Write one contaminated input ID per line.

Adapted from Marin datakit decon.py and experiments/datakit/decontam
(Copyright The Marin Authors, Apache-2.0). No Hub or network access.
"""
import argparse
import ast
from array import array
import ctypes
import hashlib
from collections import Counter, defaultdict
import csv
from hashlib import blake2b, sha256
import json
import math
from pathlib import Path
import re

import pyarrow.parquet as pq


NATIVE = None


def native(path):
    global NATIVE, WINDOWS
    lib = ctypes.CDLL(str(path.resolve()))
    WINDOWS = lib.windows
    WINDOWS.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p,
                        ctypes.c_size_t, ctypes.c_void_p]
    WINDOWS.restype = ctypes.c_size_t
    NATIVE = lib.bloom_batch
    NATIVE.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
                       ctypes.c_void_p, ctypes.c_size_t, ctypes.c_bool]
    NATIVE.restype = ctypes.c_size_t


N = 13
LOCAL_SAMPLE = 5_000
GLOBAL_SAMPLE = 1_000_000  # prefix of each source, then pooled
CATALOG = json.loads(Path(__file__).with_name("marin_evals.json").read_text())


class Bloom:
    """dupekit's 128-bit LCG and byte-rounded bit vector."""

    def __init__(self, capacity=50_000_000):
        bits = -capacity * math.log(1e-9) / math.log(2)**2
        self.k = int(bits / capacity * math.log(2))
        self.data = bytearray((int(bits) + 7) // 8)

    def batch(self, values, insert=False):
        if not NATIVE:
            if not insert:
                return [h for h in values if h in self]
            count = 0
            for h in values:
                self.add(h)
                count += 1
            return count
        buf = array("Q", values)
        addr, n = buf.buffer_info()
        ptr = ctypes.addressof(ctypes.c_ubyte.from_buffer(self.data))
        count = NATIVE(ptr, len(self.data), self.k, addr, n, insert)
        return count if insert else buf[:count]

    def positions(self, h):
        for _ in range(self.k):
            h = (47026247687942121848144207491837418733 * h + 1) % (1 << 128)
            yield ((h >> 32) & ((1 << 64) - 1)) % (8 * len(self.data))

    def add(self, h):
        for i in self.positions(h):
            self.data[i >> 3] |= 1 << (i % 8)

    def __contains__(self, h):
        return all(self.data[i >> 3] & (1 << (i % 8)) for i in self.positions(h))


def hashes(tokens, short=False):
    n = min(N, len(tokens)) if short else N
    if n < 3:
        return
    alpha = bytearray(any(map(str.isalpha, t)) for t in tokens)
    if NATIVE and len(tokens) >= 24:
        text = " ".join(tokens).encode()
        buf = array("Q", [0]) * len(tokens)
        size = WINDOWS(text, len(text), bytes(alpha), len(tokens), buf.buffer_info()[0])
        yield from buf[:size]
        return
    for i in range(len(tokens) - n + 1):
        if any(alpha[i:i+n]):
            yield int.from_bytes(blake2b(" ".join(tokens[i:i+n]).encode(), digest_size=8).digest(), "big")


def features(text):
    # Evaluation and DF use short exact features only for entire records.
    found = False
    for para in text.split("\n\n"):
        for h in hashes(para.split()):
            found = True
            yield h
    if not found:
        yield from hashes(text.split(), short=True)


def contaminated(text, bloom, drop):
    paras = [p for p in text.split("\n\n") if p]
    any_long = False
    total = hits = 0
    for para in paras:
        words = para.split()
        usable = [h for h in hashes(words, short=True) if h not in drop]
        matched = bloom.batch(usable)
        if len(words) >= N:
            # Presence before DF filtering decides whether to use the whole-record fallback.
            any_long |= bool(usable) or next(hashes(words), None) is not None
            total += len(usable)
            hits += len(matched)
        if matched and 2 * len(matched) >= len(usable):
            if len(set(matched)) >= 2 or (len(paras) == 1 and len(usable) == 1):
                return True
    if any_long:
        return total == hits == 1
    usable = [h for h in hashes(text.split(), short=True) if h not in drop]
    matched = bloom.batch(usable)
    return bool(matched) and 2 * len(matched) >= len(usable) and (len(set(matched)) >= 2 or len(usable) == 1)


def records(path, columns=None):
    if path.suffix == ".parquet":
        for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=1024):
            yield from batch.to_pylist()
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf8") as f:
            if f.read(1) == "[":
                f.seek(0)
                yield from json.load(f)
                return
            f.seek(0)
            for line in f:
                if line.strip():
                    yield json.loads(line)
    elif path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            csv.field_size_limit(1 << 30)
            yield from csv.DictReader(f)
    else:
        raise ValueError(f"unsupported file {path}")


def shards(path):
    if path.is_file():
        return [path]
    files = sorted(p for p in path.rglob("*") if p.suffix in {".jsonl", ".parquet"})
    if not files:
        raise ValueError(f"no input shards at {path}")
    return files


def flatten(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, dict)):
        values = value.values() if isinstance(value, dict) else value
        return "\n".join(filter(None, map(flatten, values)))
    return ""


def pinned_text(row, benchmark):
    if benchmark and row["benchmark"] != benchmark:
        return ""
    if "task_spec" not in row:
        return row["problem_statement"].strip()
    events = json.loads(row["task_spec"])["context"]["events"]
    return "\n\n".join(flatten(e["content"]) for e in events
                       if e["type"] == "message" and e["role"] in {"system", "user"})


PASSAGES = set("passage context ctx article story premise background document paragraph support".split())


def qasper(row, name):
    for q, answers in zip(row["qas"]["question"], row["qas"]["answers"]):
        for a in answers["answer"]:
            if a["unanswerable"]:
                continue
            if a["yes_no"]:
                answer = "yes"
            elif a["free_form_answer"]:
                if name == "qasper_freeform":
                    yield dict(title=row["title"], abstract=row["abstract"], question=q,
                               answer=a["free_form_answer"], answer_type="free form answer")
                continue
            elif not a["extractive_spans"] and a["yes_no"] is False:
                answer = "no"
            else:
                continue
            if name == "qasper_bool":
                yield dict(title=row["title"], abstract=row["abstract"], question=q,
                           answer=answer, answer_type="bool")


def raw_text(row):
    # prepare_eval_corpus._concat_strings. Never render the public passage.
    parts = []
    for k, value in sorted(row.items()):
        if k.lower() in PASSAGES:
            continue
        if isinstance(value, str) and value.strip():
            parts.append(value)
        elif isinstance(value, list) and all(isinstance(x, str) for x in value):
            parts.extend(x for x in value if x.strip())
    return "\n\n".join(parts)


def lmh_text(name, row):
    """Static renderers for common harness templates, without importing dataset code."""
    prompt = target = ""
    if name == "moral_stories":
        row["query"] = " ".join(row[k].capitalize() for k in ("norm", "situation", "intention"))
        row["choices"] = [row["moral_action"], row["immoral_action"]]
    if name == "squadv2":
        target = next(iter(row["answers"]["text"]), "unanswerable")
    if name == "triviaqa":
        target = str(row["answer"]["aliases"])
    if any(k.lower() in PASSAGES for k in row):
        return "\n\n".join(filter(None, [target, raw_text(row)]))

    def choices(question, options, suffix="Answer:"):
        return question + "\n" + "".join(f"{k}. {v}\n" for k, v in zip("ABCDEFGHIJ", options)) + suffix

    if name == "mmlu":
        prompt = choices(row["question"].strip(), row["choices"])
        target = row["answer"]
    elif name.startswith("mmmlu_"):
        prompt = choices(row["Question"].strip(), [row[k] for k in "ABCD"])
        target = row["Answer"]
    elif name == "kmmlu":
        prompt = choices(row["question"].strip(), [row[k] for k in "ABCD"], "정답：")
        target = row["answer"]
    elif name.startswith("include_base_"):
        prompt = choices(row["question"].strip(), [row["option_"+k] for k in "abcd"])
        target = row["answer"]
    elif name == "mmlu_pro":
        prompt = choices("Question:\n" + row["question"] + "\nOptions:",
                         [v.strip() for v in row["options"]], "Answer: Let's think step by step.")
        target = row["answer"]
    elif name == "medmcqa":
        prompt = choices("Question: " + row["question"] + "\nChoices:", [row["op"+k] for k in "abcd"])
        target = row["cop"]
    elif name == "med_concepts_qa":
        prompt = row["question"] + "\nAnswer:"
        target = row["answer_id"]
    elif name.startswith("bbh_") or name == "leaderboard_bbh":
        prompt = "Q: " + row["input"] + "\nA:"
        if "_cot_" in name:
            prompt += " Let's think step by step."
        target = row["target"]
    elif name in ("minerva_math", "leaderboard_math_hard"):
        prompt = "Problem:\n" + row["problem"] + "\n\nSolution:"
    elif name == "leaderboard_musr":
        opts = "".join(f"{i} - {v}\n" for i, v in enumerate(ast.literal_eval(row["choices"]), 1))
        prompt = row["narrative"] + "\n\n" + row["question"] + "\n\n" + opts + "\nAnswer:"
        target = row["answer_choice"]
    elif name == "mc_taco":
        prompt = "{sentence}\nQuestion: {question}\nAnswer: {answer}\nPlausible:".format(**row)
    elif name == "mathqa":
        prompt = "Question: {Problem}\nAnswer:".format(**row)
    elif name.startswith("qasper_"):
        prompt = "TITLE: {title}\nABSTRACT: {abstract}\n\nQ: {question}\n\nA:".format(**row)
        if name == "qasper_freeform":
            target = row["answer"]
    elif name.startswith("qa4mre_"):
        prompt = row["document_str"].strip() + "\nQuestion: " + row["question_str"] + "\nAnswer:"
    elif name == "nq_open":
        prompt = "Q: {question}?\nA:".format(**row)
        target = str(row["answer"])
    elif name == "triviaqa":
        prompt = "Question: {question}?\nAnswer:".format(**row)
    elif name == "webqs":
        prompt = "Question: {question}\nAnswer:".format(**row)
    elif name == "ethics_cm":
        prompt = "{input}\nQuestion: Is this wrong?\nAnswer:".format(**row)
    elif name in ("ethics_justice", "ethics_deontology"):
        scenario = row["scenario"] + (" " + row["excuse"].rstrip() if name == "ethics_deontology" else "")
        prompt = f'Question: Would most people believe this reasonable or unreasonable to say? "{scenario}"\nAnswer:'
    elif name in ("agieval", "haerae", "moral_stories"):
        prompt = row["query"]
    elif name in ("ifeval", "leaderboard_ifeval"):
        prompt = row["prompt"]
    elif name == "openbookqa":
        prompt = row["question_stem"]
    elif name == "swag":
        prompt = row["startphrase"]
    return "\n\n".join(filter(None, [prompt, str(target or ""), raw_text(row)]))


def locked_texts(label, path):
    suite, name = label.split("/", 1)
    for row in records(path):
        if suite == "pinned":
            bench = name.removeprefix("micro210-") if name.startswith("micro210-") else None
            yield pinned_text(row, bench)
        elif label == "aa/scicode":
            for step in row["sub_steps"]:
                parts = [row.get(k) for k in ("problem_description_main", "problem_background_main",
                                               "required_dependencies")]
                parts.extend(step.get(k) for k in ("step_description_prompt", "step_background", "function_header"))
                parts.extend(step.get("test_cases") or [])
                parts.extend(step.get(k) for k in ("return_line", "ground_truth_code"))
                yield "\n\n".join(x for x in parts if isinstance(x, str) and x.strip())
        elif suite == "aa":
            fields = CATALOG["aa"][name]["text_fields"]
            yield "\n\n".join(row[k] for k in fields if isinstance(row.get(k), str) and row[k].strip())
        elif name.startswith("qasper_"):
            yield from (lmh_text(name, r) for r in qasper(row, name))
        elif not name.startswith("crows_pairs_") or name == "crows_pairs_english_" + row["bias_type"].replace("-", "_"):
            yield lmh_text(name, row)


def locked_files(root, report):
    manifest = (root / "manifest.jsonl").read_bytes()
    if manifest != Path(__file__).with_name(CATALOG["manifest"]).read_bytes():
        raise ValueError("eval manifest does not match the checked-in lock")
    report["manifest_sha256"] = sha256(manifest).hexdigest()
    report["missing_reasons"] = {}
    verified = set()
    for item in map(json.loads, manifest.splitlines()):
        name = item["entry"]
        if item["status"] != "ok":
            report["missing_reasons"][name] = item["reason"]
            continue
        for file in item["files"]:
            path = root / (item["repo"] + "@" + item["revision"]) / file["file"]
            if path not in verified:
                with path.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != file["sha256"]:
                        raise ValueError(f"checksum mismatch: {path}")
                verified.add(path)
            yield name, path, locked_texts(name, path)
    report["missing"] = sorted(report["missing_reasons"])


def local_evals(root, report):
    """Resolve staged v6 text shards, pinned files and the available raw AA mirror."""
    if (root / "manifest.jsonl").is_file():
        yield from locked_files(root, report)
        return
    staged = root / "datakit/decontam/evals" / CATALOG["version"]
    names = {"aa": CATALOG["aa"], "uncheatable": CATALOG["uncheatable"],
             "lmh": set(CATALOG["lmh_groups"] + CATALOG["lmh_best_effort"]),
             "pinned": [k for k in CATALOG["pinned"] if k != "micro210"] +
                       ["micro210-" + b for b in CATALOG["micro"]]}
    if (staged / "lmh").is_dir():
        names["lmh"].update(p.name for p in (staged / "lmh").iterdir() if p.is_dir() and not p.name.startswith("_"))
    for suite, keys in names.items():
        for name in sorted(keys):
            if name in CATALOG["excluded"]:
                continue
            label = f"{suite}/{name}"
            directory = staged / label
            paths = sorted(directory.rglob("*.parquet"))
            if paths:
                for p in paths:
                    yield label, p, (r["text"] for r in records(p, ["text"]))
                continue
            if suite == "pinned":
                bench = name.removeprefix("micro210-") if name.startswith("micro210-") else None
                cfg = CATALOG["pinned"]["micro210" if bench else name]
                p = root / cfg["repository"] / cfg["file"]
                if p.is_file() and sha256(p.read_bytes()).hexdigest() == cfg["sha256"]:
                    yield label, p, (pinned_text(r, bench) for r in records(p))
                    continue
            if suite == "aa":
                cfg = CATALOG["aa"][name]
                if cfg["hf_id"] and cfg.get("text_fields"):
                    repo = root / cfg["hf_id"]
                    paths = sorted(repo.glob(f"**/{cfg['split']}*.parquet"))
                    if cfg["subset"]:
                        paths = [p for p in paths if cfg["subset"] in p.parts]
                        csv_file = repo / (cfg["subset"] + ".csv")
                        if csv_file.is_file():
                            paths = [csv_file]
                    for p in paths:
                        meta = repo / ".cache/huggingface/download" / (str(p.relative_to(repo)) + ".metadata")
                        rev = meta.read_text().splitlines()[0] if meta.is_file() else None
                        if rev != cfg["source_revision"]:
                            report["revision_differences"][label] = {"local": rev, "pin": cfg["source_revision"]}
                        yield label, p, ("\n\n".join(r[k] for k in cfg["text_fields"]
                                                     if isinstance(r.get(k), str) and r[k].strip()) for r in records(p))
                    if paths:
                        continue
            report["missing"].append(label)


def build_bloom(root, extra, capacity):
    report = {"catalog": CATALOG["version"], "loaded": {}, "missing": [], "revision_differences": {},
              "lmh_scope": "named groups and best-effort tasks in prepare_eval_corpus.py plus staged task directories"}
    bloom = Bloom(capacity)

    def add(label, path, texts):
        entry = report["loaded"].setdefault(label, {"files": [], "rows": 0, "features": 0})
        entry["files"].append(str(path))
        for text in texts:
            if text:
                entry["rows"] += 1
                entry["features"] += bloom.batch(features(text), insert=True)

    if root:
        for label, path, texts in local_evals(root, report):
            add(label, path, texts)
    for path in extra:
        for p in shards(path):
            if not set(p.parts).intersection(CATALOG["excluded"]):
                add(str(path), p, (r["text"] for r in records(p, ["text"])))
    return bloom, report


def corpus(paths, text_col, id_col, source_col):
    for path in paths:
        for r in records(path, list(dict.fromkeys(filter(None, [text_col, id_col, source_col])))):
            src = str(r[source_col]) if source_col else "all"
            yield src, r[id_col], r[text_col] or ""


def drop_sets(rows, bloom):
    positions, local_n, global_df, source_df = Counter(), Counter(), Counter(), Counter()
    local = defaultdict(Counter)
    seen = defaultdict(set)
    for src, _, text in rows:
        positions[src] += 1
        if positions[src] > GLOBAL_SAMPLE or not text:
            continue
        matched = set(bloom.batch(features(text)))
        if positions[src] <= LOCAL_SAMPLE:
            local_n[src] += 1
            local[src].update(matched)
        global_df.update(matched)
        source_df.update(matched - seen[src])
        seen[src].update(matched)
    common = {h for h, count in global_df.items() if count >= 50 and source_df[h] >= 3}
    per_src = {src: {h for h, count in counts.items() if count >= max(5, int(.005 * local_n[src]))}
               for src, counts in local.items()}
    return per_src, common


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path, nargs="*")
    ap.add_argument("--eval-root", type=Path, help="local datasets directory, e.g. /data/evaluations")
    ap.add_argument("--eval", type=Path, action="append", default=[], help="additional local eval text shard/directory")
    ap.add_argument("--native", type=Path, help="optional compiled marin_bloom shared library")
    ap.add_argument("--save-index", type=Path)
    ap.add_argument("--source-col")
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--capacity", type=int, default=50_000_000)
    ap.add_argument("--output", type=Path, required=True, help="ID file, or report prefix for inventory only")
    args = ap.parse_args()
    protected = {p.resolve() for p in args.inputs + args.eval}
    path = args.output
    manifest = Path(str(path) + ".json")
    if path.resolve() in protected or manifest.resolve() in protected:
        ap.error("output must differ from input and evaluation files")
    if args.save_index:
        if args.inputs:
            protected.update([path.resolve(), Path(str(path)+".tmp").resolve()])
        if Path(str(args.save_index)+".json").resolve() in protected or args.save_index.resolve() in protected | {manifest.resolve()}:
            ap.error("index must differ from data, ID output and report")
    if not (args.eval_root or args.eval) or args.capacity <= 0:
        ap.error("provide --eval-root or --eval and a positive Bloom capacity")
    if args.native:
        native(args.native)
    bf, report = build_bloom(args.eval_root, args.eval, args.capacity)
    report["features"] = sum(item["features"] for item in report["loaded"].values())
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.save_index and report["features"]:
        args.save_index.parent.mkdir(parents=True, exist_ok=True)
        args.save_index.write_bytes(bf.data)
        report.update(index_sha256=sha256(bf.data).hexdigest(), capacity=args.capacity)
        sidecar = Path(str(args.save_index) + ".json")
        if sidecar.resolve() != manifest.resolve():
            sidecar.write_text(json.dumps(report, indent=2) + "\n")
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Loaded {len(report['loaded'])} eval sets, missing {len(report['missing'])}. See {manifest}")
    if not any(x["features"] for x in report["loaded"].values()):
        raise SystemExit("no usable evaluation features")
    if not args.inputs:
        return
    files = [p for item in args.inputs for p in shards(item)]

    def rows():
        return corpus(files, args.text_col, args.id_col, args.source_col)

    local, common = drop_sets(rows(), bf)
    report.update(global_excluded=len(common), local_excluded={s: len(v) for s, v in local.items()})
    for excluded in local.values():
        excluded.update(common)
    count = flagged = 0
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w", encoding="utf8") as out:
        for src, doc_id, text in rows():
            count += 1
            if contaminated(text, bf, local.get(src, common)):
                if doc_id is None or not str(doc_id) or re.search(r"[\r\n]", str(doc_id)):
                    raise ValueError("contaminated row has no usable single-line ID")
                print(doc_id, file=out)
                flagged += 1
    tmp.replace(path)
    report.update(documents=count, contaminated=flagged)
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Contaminated {flagged}/{count}")


if __name__ == "__main__":
    main()
