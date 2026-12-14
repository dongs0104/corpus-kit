"""Compare the outputs of two tierdata-rs dedup runs over the same inputs (same plan files and doc ids).

  python dedup_compare.py <run A> <run B> [--procs 16] [--json out.json]

- Every column of every output parquet (<out_dir>/<source>/<stem>.parquet): number of rows that differ per column.
- summary.json: the counts that do not depend on timing (kept/removed, per-source counts, removed_by, dup_in, cluster size
  histogram, similarity histogram, top clusters, LSH statistics); lists the keys that differ.
- Removed sets: with A as the reference, precision = |removed B & removed A| / |removed B|,
  recall = |removed B & removed A| / |removed A| (useful for --sig-bits 16/8 against 32).
Exit code 0 when every column and every compared summary key is identical.
"""
import argparse
import json
import sys
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

COLS = ["row", "keep", "cluster_id", "cluster_size", "exact_dup", "max_sim_to_kept"]
SUMMARY_KEYS = ["total_docs", "kept", "removed", "clusters", "removed_by", "dup_in", "multi_cluster_sources",
                "cluster_size_hist", "removed_sim_to_kept_hist", "top_clusters"]
SOURCE_KEYS = ["source", "input", "kept", "removed", "removed_pct", "removed_with_exact_copy", "has_exact_copy",
               "in_multi_clusters", "chars_in", "chars_kept", "short_docs_exact_only", "null_text", "text_bytes", "words"]
LSH_KEYS = ["records", "edges", "unions", "pairs_checked", "pairs_passed", "max_rounds_in_bucket", "min_eq",
            "groups_per_band", "docs_in_groups_per_band", "max_bucket_per_band", "biggest_buckets"]


def nodoc(x):
    """drop the human-readable "doc" strings (they changed language between versions) and input paths (the same data
    may be read from other files or formats)"""
    if isinstance(x, dict):
        return {k: nodoc(v) for k, v in x.items() if k not in ("doc", "file")}
    if isinstance(x, list):
        return [nodoc(v) for v in x]
    return x


def files_of(run):
    plan = json.load(open(f"{run}/plan.json"))
    names = [s["name"] for s in plan["sources"]]
    out = []
    for f in plan["files"]:
        if f["rows"] > 0 or f["rows_total"] == 0:
            out.append((names[f["src"]], f["stem"], f["doc0"], f["rows"]))
    return plan, out


def cmp_one(args):
    pa, pb = args
    a, b = pq.read_table(pa), pq.read_table(pb)
    res = {"rows": a.num_rows, "rows_b": b.num_rows, "cols_a": a.column_names, "cols_b": b.column_names, "diff": {}}
    if a.num_rows != b.num_rows:
        return res
    for c in COLS:
        x, y = a.column(c).to_numpy(zero_copy_only=False), b.column(c).to_numpy(zero_copy_only=False)
        if c == "max_sim_to_kept":
            x, y = x.view(np.uint16), y.view(np.uint16)
        res["diff"][c] = int((x != y).sum())
    ka = a.column("keep").to_numpy(zero_copy_only=False)
    kb = b.column("keep").to_numpy(zero_copy_only=False)
    res["removed_a"] = int((~ka).sum())
    res["removed_b"] = int((~kb).sum())
    res["removed_both"] = int(((~ka) & (~kb)).sum())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--json")
    a = ap.parse_args()
    plan_a, fa = files_of(a.a)
    plan_b, fb = files_of(b := a.b)
    assert plan_a["total_docs"] == plan_b["total_docs"], "different total_docs"
    assert [(x[0], x[1], x[2], x[3]) for x in fa] == [(x[0], x[1], x[2], x[3]) for x in fb], "different input files / doc ids"
    oa, ob = plan_a["out_dir"], plan_b["out_dir"]
    jobs = [(f"{oa}/{s}/{st}.parquet", f"{ob}/{s}/{st}.parquet") for s, st, _, _ in fa]
    with Pool(a.procs) as p:
        res = p.map(cmp_one, jobs, chunksize=4)
    diff = {c: 0 for c in COLS}
    bad_files = []
    ra = rb = both = rows = 0
    for (pa, _), r in zip(jobs, res):
        if r["rows"] != r["rows_b"] or r["cols_a"] != COLS or r["cols_b"] != COLS:
            bad_files.append(pa)
            continue
        rows += r["rows"]
        for c in COLS:
            diff[c] += r["diff"][c]
        ra += r["removed_a"]
        rb += r["removed_b"]
        both += r["removed_both"]
    sa = nodoc(json.load(open(f"{a.a}/summary.json")))
    sb = nodoc(json.load(open(f"{b}/summary.json")))
    sdiff = [k for k in SUMMARY_KEYS if sa.get(k) != sb.get(k)]
    for i, (x, y) in enumerate(zip(sa["sources"], sb["sources"])):
        sdiff += [f"sources[{i}].{k}" for k in SOURCE_KEYS if x.get(k) != y.get(k)]
    sdiff += [f"lsh.{k}" for k in LSH_KEYS if sa["lsh"].get(k) != sb["lsh"].get(k)]
    out = {"a": a.a, "b": b, "files": len(jobs), "rows": rows, "bad_files": bad_files[:10], "n_bad_files": len(bad_files),
           "column_diffs": diff, "summary_keys_differ": sdiff,
           "removed_a": ra, "removed_b": rb, "removed_both": both,
           "precision_b_vs_a": both / rb if rb else 1.0, "recall_b_vs_a": both / ra if ra else 1.0,
           "lsh_a": {k: sa["lsh"].get(k) for k in ["edges", "unions", "pairs_checked", "pairs_passed"]},
           "lsh_b": {k: sb["lsh"].get(k) for k in ["edges", "unions", "pairs_checked", "pairs_passed"]},
           "sim_hist_a": sa.get("removed_sim_to_kept_hist", {}).get("counts"),
           "sim_hist_b": sb.get("removed_sim_to_kept_hist", {}).get("counts")}
    ok = not bad_files and all(v == 0 for v in diff.values()) and not sdiff
    out["identical"] = ok
    print(json.dumps(out, indent=1))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
