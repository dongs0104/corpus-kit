"""Dump the results of a dedup run in human-readable form + estimate precision with the true Jaccard similarity.

  <python with numpy and pyarrow> dedup_inspect.py <run> [--pairs 20] [--stat 1000] [--top 10] [--seed 0]
Output: <run>/inspect/{near_pairs.txt, removed_pairs.txt, top_clusters.txt, inspect.json}
- near-dup pairs: random edges from reduce/*.edges (only those whose exact normalized hashes differ)
- removed pairs: random keep=false rows and their cluster_id (the kept document)
- true Jaccard: over the same word 5-gram shingle sets (same definition as dedup_ref.py)
Needs at least 3 x --stat edges in the run (edges are sampled without replacement) and a summary.json.
"""
import argparse
import bisect
import glob
import hashlib
import json
import os
import random
import re
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

_D = re.compile(r"\d+")
_W = re.compile(r"[^\W_]+")


def shingles(t):
    w = _W.findall(_D.sub("0", t.lower()))
    return {" ".join(w[i:i + 5]) for i in range(len(w) - 4)}


def jac(a, b):
    A, B = shingles(a), shingles(b)
    return len(A & B) / max(1, len(A | B))


def norm_hash(t):
    t = re.sub(r"\s+", " ", t.lower()).strip()
    return hashlib.blake2b(t.encode(), digest_size=8).digest()


PLAN = None


def init(plan):
    global PLAN
    PLAN = plan


def where(doc):
    fs = PLAN["_files"]
    i = bisect.bisect_right(PLAN["_doc0s"], doc) - 1
    f = fs[i]
    assert f["doc0"] <= doc < f["doc0"] + f["rows"]
    row = doc - f["doc0"]
    g = bisect.bisect_right(f["_rg0"], row) - 1
    return f, g, row - f["_rg0"][g]


def fetch_group(args):
    path, g, items = args
    col = pq.ParquetFile(path).read_row_group(g, columns=["text"]).column("text")
    return {doc: col[k].as_py() for doc, k in items}


def fetch(docs, procs=16):
    by = defaultdict(list)
    for d in set(docs):
        f, g, k = where(d)
        by[(f["path"], g)].append((d, k))
    out = {}
    with Pool(procs, initializer=init, initargs=(PLAN,)) as p:
        for r in p.imap_unordered(fetch_group, [(a, b, c) for (a, b), c in by.items()]):
            out.update(r)
    return out


def src_name(doc):
    f, _, _ = where(doc)
    return f"{PLAN['sources'][f['src']]['name']}:{os.path.basename(f['path'])}:{doc - f['doc0']}"


def show(t, n=300):
    return (t or "")[:n].replace("\n", " ⏎ ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--stat", type=int, default=1000)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    has_sim = None
    plan = json.load(open(f"{a.run}/plan.json"))
    files = [f for f in plan["files"] if f["rows"] > 0]
    for f in files:
        f["_rg0"] = list(np.cumsum([0] + f["rg_rows"][:-1]))
    plan["_files"] = files
    plan["_doc0s"] = [f["doc0"] for f in files]
    init(plan)
    names = [s["name"] for s in plan["sources"]]
    od = plan.get("out_dir", f"{a.run}/out")
    has_sim = "max_sim_to_kept" in pq.read_schema(f"{od}/{names[files[0]['src']]}/{files[0]['stem']}.parquet").names
    summ = json.load(open(f"{a.run}/summary.json"))
    os.makedirs(f"{a.run}/inspect", exist_ok=True)

    # --- random edges (LSH candidate pairs)
    ef = sorted(glob.glob(f"{a.run}/reduce/*.edges"))
    sizes = np.array([os.path.getsize(x) // 16 for x in ef])
    nedge = a.stat * 3
    pick = np.random.default_rng(a.seed).choice(sizes.sum(), nedge, replace=False)
    cum = np.cumsum(sizes)
    edges = []
    for x in sorted(pick):
        i = int(np.searchsorted(cum, x, side="right"))
        off = x - (cum[i - 1] if i else 0)
        with open(ef[i], "rb") as fh:
            fh.seek(int(off) * 16)
            u, v = np.frombuffer(fh.read(16), "<u8")
        edges.append((int(u), int(v)))
    # --- random removed rows (proportional to the row count of each file)
    rows = np.array([f["rows"] for f in files])
    fidx = np.random.default_rng(a.seed + 1).choice(len(files), a.stat * 3, p=rows / rows.sum())
    removed = []
    for fi in sorted(set(fidx.tolist())):
        f = files[fi]
        cols = ["keep", "cluster_id"] + (["max_sim_to_kept"] if has_sim else [])
        t = pq.read_table(f"{od}/{names[f['src']]}/{f['stem']}.parquet", columns=cols)
        k = t.column("keep").to_numpy(zero_copy_only=False)
        c = t.column("cluster_id").to_numpy()
        sm = t.column("max_sim_to_kept").to_numpy().astype(float) if has_sim else np.full(len(c), np.nan)
        rm = np.nonzero(~k)[0]
        want = int((fidx == fi).sum())
        for r in rng.sample(list(rm), min(want, len(rm))):
            removed.append((f["doc0"] + int(r), int(c[r]), float(sm[r])))
    rng.shuffle(removed)
    removed = removed[: a.stat]
    est = {(u, v): e for u, v, e in removed}
    removed = [(u, v) for u, v, _ in removed]
    # --- members of the top clusters
    top = summ["top_clusters"][: a.top]
    tops = {t["cluster_id"]: [] for t in top}
    for f in files:
        c = pq.read_table(f"{od}/{names[f['src']]}/{f['stem']}.parquet", columns=["cluster_id"]).column("cluster_id").to_numpy()
        m = np.isin(c, np.array(list(tops), np.uint64))
        for r in np.nonzero(m)[0]:
            tops[int(c[r])].append(f["doc0"] + int(r))
    top_docs = []
    for cid, mem in tops.items():
        others = [d for d in mem if d != cid]
        sel = rng.sample(others, min(a.members, len(others)))
        tops[cid] = (len(mem), sel)
        top_docs += [cid] + sel

    need = [d for e in edges for d in e] + [d for e in removed for d in e] + top_docs
    tx = fetch(need)

    # edges that are not exact duplicates
    near = [(u, v) for u, v in edges if norm_hash(tx[u]) != norm_hash(tx[v])]
    ne_exact = len(edges) - len(near)
    near = near[: a.stat]
    with Pool(16) as p:
        jn = p.starmap(jac, [(tx[u], tx[v]) for u, v in near])
        jr = p.starmap(jac, [(tx[u], tx[v]) for u, v in removed])
    rex = [norm_hash(tx[u]) == norm_hash(tx[v]) for u, v in removed]

    def dist(js):
        js = np.array(js)
        return {"n": len(js), "mean": float(js.mean()) if len(js) else None, "median": float(np.median(js)) if len(js) else None,
                ">=0.9": float((js >= 0.9).mean()), ">=0.75": float((js >= 0.75).mean()), ">=0.5": float((js >= 0.5).mean()),
                "<0.5": float((js < 0.5).mean()), "<0.3": float((js < 0.3).mean())}

    res = {"edges_sampled": len(edges), "edges_exact": ne_exact, "near_edge_jaccard": dist(jn),
           "removed_sampled": len(removed), "removed_exact_same": int(sum(rex)),
           "removed_vs_kept_jaccard_all": dist(jr),
           "removed_est_sim_to_kept": dist([est[p] for p in removed]) if has_sim else None, "removed_vs_kept_jaccard_nonexact": dist([j for j, e in zip(jr, rex) if not e])}

    with open(f"{a.run}/inspect/near_pairs.txt", "w") as o:
        o.write(f"{a.pairs} random LSH candidate pairs (not exact). J = true 5-gram shingle Jaccard\n\n")
        for k, ((u, v), j) in enumerate(list(zip(near, jn))[: a.pairs]):
            o.write(f"[{k}] J={j:.3f}\n  A {src_name(u)} len={len(tx[u])}\n    {show(tx[u])}\n  B {src_name(v)} len={len(tx[v])}\n    {show(tx[v])}\n\n")
    with open(f"{a.run}/inspect/removed_pairs.txt", "w") as o:
        o.write(f"{a.pairs} random removed documents and their kept document (cluster_id)\n\n")
        for k, ((u, v), j, e) in enumerate(list(zip(removed, jr, rex))[: a.pairs]):
            o.write(f"[{k}] J={j:.3f} est={est[(u, v)]:.3f} exact={e}\n  removed {src_name(u)} len={len(tx[u])}\n    {show(tx[u])}\n  kept {src_name(v)} len={len(tx[v])}\n    {show(tx[v])}\n\n")
    tj = {}
    with open(f"{a.run}/inspect/top_clusters.txt", "w") as o:
        for t in top:
            cid = t["cluster_id"]
            n, sel = tops[cid]
            js = [jac(tx[cid], tx[d]) for d in sel]
            tj[cid] = js
            o.write(f"=== cluster {cid} size={t['size']} (found {n}) {t['by_source']}\n  kept {src_name(cid)} len={len(tx[cid])}\n    {show(tx[cid])}\n")
            for d, j in zip(sel, js):
                o.write(f"  - J={j:.3f} {src_name(d)} len={len(tx[d])}\n    {show(tx[d])}\n")
            o.write("\n")
    res["top_member_jaccard"] = {str(k): [round(x, 3) for x in v] for k, v in tj.items()}
    json.dump(res, open(f"{a.run}/inspect/inspect.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
