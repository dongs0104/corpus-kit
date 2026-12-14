"""Compare an incremental chain of dedup batches (dedup plan --append-to ...) with one run over the same inputs.

  python dedup_compare_batches.py <reference run> <last batch run> [--procs 16] [--json out.json]

Docs are matched by (source, file stem, row), so the doc ids may differ (e.g. batches split by files). cluster_id is
compared as the (source, stem, row) of the kept doc. The keep files of the chain are taken from the last batch's
batch.json (every batch's keep files together label every doc once). Reports per-column differences and, for keep,
which docs flipped: docs of earlier batches never change label in "keep-earlier" mode, so the expected differences are
new docs removed in favour of an earlier doc where the single run kept the new doc (or bridged clusters).
Exit 0 = identical.
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

COLS = ["keep", "cluster_size", "exact_dup", "max_sim_to_kept"]


def plan_of(run):
    p = json.load(open(os.path.join(run, "plan.json")))
    names = [s["name"] for s in p["sources"]]
    files = [f for f in p["files"] if f["rows"] > 0]
    doc0 = np.array([f["doc0"] for f in files], dtype=np.uint64)
    key = [(names[f["src"]], f["stem"]) for f in files]
    return p, files, doc0, key, names


def keep_files(run):
    """(source, stem) -> keep parquet of this run (all files) or of the chain ending at this run"""
    bj = os.path.join(run, "batch.json")
    runs = [b["run"] for b in json.load(open(bj))["batches"]] if os.path.exists(bj) else [run]
    out = {}
    for r in runs:
        p, files, _, key, names = plan_of(r)
        rb = os.path.join(r, "batch.json")
        if os.path.exists(rb):
            stem_of = {f["path"]: f["stem"] for f in p["files"]}
            for f in json.load(open(rb))["files"]:
                if f["rows"] > 0:
                    out[(f["source"], stem_of[f["path"]])] = f["keep_file"]
        else:
            for f, k in zip(files, key):
                out[k] = os.path.join(p["out_dir"], k[0], k[1] + ".parquet")
    return out


A = B = None


def cid_key(P, ids):
    _, _, doc0, key, _ = P
    i = np.searchsorted(doc0, ids, side="right") - 1
    return [(key[j][0], key[j][1], int(d - doc0[j])) for j, d in zip(i, ids)]


def one(k):
    fa, fb = A[2][k], B[2].get(k)
    if fb is None or not os.path.exists(fb):
        return k, None
    ta, tb = pq.read_table(fa), pq.read_table(fb)
    if ta.num_rows != tb.num_rows:
        return k, {"rows": (ta.num_rows, tb.num_rows)}
    d = {c: int((ta.column(c).to_numpy(zero_copy_only=False) != tb.column(c).to_numpy(zero_copy_only=False)).sum()) for c in COLS}
    ca = cid_key(A[0], ta.column("cluster_id").to_numpy())
    cb = cid_key(B[0], tb.column("cluster_id").to_numpy())
    d["cluster_id"] = sum(x != y for x, y in zip(ca, cb))
    ka = ta.column("keep").to_numpy(zero_copy_only=False)
    kb = tb.column("keep").to_numpy(zero_copy_only=False)
    d["kept_ref_removed_chain"] = int((ka & ~kb).sum())
    d["removed_ref_kept_chain"] = int((~ka & kb).sum())
    return k, d


def main():
    global A, B
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("chain")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--json")
    a = ap.parse_args()
    A = (plan_of(a.ref), None, keep_files(a.ref))
    B = (plan_of(a.chain), None, keep_files(a.chain))
    with Pool(a.procs) as p:
        res = p.map(one, sorted(A[2]), chunksize=1)
    tot = {c: 0 for c in COLS + ["cluster_id", "kept_ref_removed_chain", "removed_ref_kept_chain"]}
    missing, bad = [], []
    for k, d in res:
        if d is None:
            missing.append(k)
        elif "rows" in d:
            bad.append((k, d["rows"]))
        else:
            for c in tot:
                tot[c] += d[c]
    sa = json.load(open(os.path.join(a.ref, "summary.json")))
    sb = json.load(open(os.path.join(a.chain, "summary.json")))
    out = {"files": len(res), "missing": len(missing), "row_count_mismatch": len(bad), "column_diffs": tot,
           "rows": sa["total_docs"], "kept_ref": sa["kept"], "kept_chain": sb["kept"],
           "identical": not missing and not bad and all(v == 0 for v in tot.values())}
    s = json.dumps(out, indent=1)
    print(s)
    if a.json:
        open(a.json, "w").write(s)
    raise SystemExit(0 if out["identical"] else 1)


if __name__ == "__main__":
    main()
