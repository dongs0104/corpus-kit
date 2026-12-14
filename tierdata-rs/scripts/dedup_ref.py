"""Python reference implementation of tierdata-rs dedup + comparison (for small runs: a run directory planned with --limit-rows).

- exact: tierdata.l1._norm_hash (imported from the Python L1 code if available, otherwise an identical local definition)
- words/shingles: re.findall(r"[^\\W_]+", re.sub(r"\\d+", "0", text.lower())), 5-gram " ".join -> blake2b(digest_size=4) LE
- MinHash: datasketch.MinHash(num_perm=112, seed=1) default scheme, update_batch (hashfunc = identity)
- LSH buckets: per band, grouped by the tuple of 8 signature values (also checks that this gives the same candidates as
  datasketch.MinHashLSH(params=(14, 8)) queries).
  Verification inside a bucket: the smallest doc is the representative; union if equal signature values >= ceil(min_sim*112);
  repeat among the docs that did not pass.
  Documents with the same exact (normalized) hash are unioned directly.
- Kept document: per cluster, the minimum of (source order, -len(text), doc id). max_sim_to_kept = signature agreement with
  the kept document (f16).
- --sig-bits b < 32 (plan "sig_bits"): verification and max_sim_to_kept use the low b bits of each value; min_eq =
  ceil(112 * (min_sim + (1 - min_sim) / 2^b)) and max_sim_to_kept = clip((f - 2^-b) / (1 - 2^-b), 0, 1) for matching fraction f.
Compared against: Rust's map/*.sig (exact, word count, signature) and every column of <out_dir>/<src>/<file>.parquet.
- --max-chars N (plan "max_chars"): words and shingles of text[:N]; exact hash and length use the whole text.
Reads the "text" column of the inputs. Writes <run>/ref_compare.json; exit code 0 = everything matches.

  PYTHONPATH=<tierdata package dir (optional)> <python with datasketch> dedup_ref.py <run> [--procs 16]
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from datasketch import MinHash, MinHashLSH

try:
    from tierdata.l1 import _norm_hash
    NORM_SRC = "tierdata.l1._norm_hash"
except Exception as e:  # noqa
    print("tierdata import failed, using an identical local definition:", e)
    NORM_SRC = "copy"

    def _norm_hash(t):
        t = re.sub(r"\s+", " ", t.lower()).strip()
        return int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little", signed=False)

NG, B, R, NP = 5, 14, 8, 112
_D = re.compile(r"\d+")
_W = re.compile(r"[^\W_]+")


def words(t):
    return _W.findall(_D.sub("0", t.lower()))


def ident(x):
    return x


MAX_CHARS = 0


def doc_one(t):
    t = t if t is not None else ""
    w = words(t[:MAX_CHARS] if MAX_CHARS else t)
    ex = _norm_hash(t) if t.strip() else 0
    if len(w) < NG:
        return ex, len(w), len(t), None
    hs = [int.from_bytes(hashlib.blake2b(" ".join(w[i:i + NG]).encode(), digest_size=4).digest(), "little")
          for i in range(len(w) - NG + 1)]
    m = MinHash(num_perm=NP, seed=1, hashfunc=ident)
    m.update_batch(hs)
    return ex, len(w), len(t), m.hashvalues.astype(np.uint32)


def read_rows(f):
    pf = pq.ParquetFile(f["path"])
    out = []
    for g, n in enumerate(f["rg_rows"]):
        out += pf.read_row_group(g, columns=["text"]).column("text").to_pylist()[:n]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    plan = json.load(open(f"{a.run}/plan.json"))
    files = [f for f in plan["files"] if f["rows"] > 0]
    t0 = time.time()
    texts = []
    src_of = []
    for f in files:
        rs = read_rows(f)
        assert len(rs) == f["rows"] and f["doc0"] == len(texts)
        texts += rs
        src_of += [f["src"]] * len(rs)
    n = len(texts)
    global MAX_CHARS
    MAX_CHARS = plan.get("max_chars", 0)  # --max-chars: words of text[:max_chars] (fork: workers see it)
    with Pool(a.procs) as p:
        res = p.map(doc_one, texts, chunksize=64)
    t_sig = time.time() - t0
    print(f"reference signatures: {n} docs, {t_sig:.0f}s")

    bits = plan.get("sig_bits", 32)
    mbits = plan.get("map_sig_bits", bits)
    # 1) compare signatures (Rust map/*.sig: per doc exact u64, word count u32, signature 112 values of map_sig_bits; zeros for short docs)
    rec = np.dtype([("exact", "<u8"), ("nw", "<u4"), ("sig", {32: "<u4", 16: "<u2", 8: "u1"}[mbits], (NP,))])
    rs_ex = np.zeros(n, np.uint64)
    rs_nw = np.zeros(n, np.uint32)
    rs_sig = np.zeros((n, NP), np.uint32)
    seen = 0
    for js in sorted(glob.glob(f"{a.run}/map/*.json")):
        st = json.load(open(js))
        arr = np.fromfile(js[:-5] + ".sig", dtype=rec)
        d0 = st["doc0"]
        rs_ex[d0:d0 + len(arr)] = arr["exact"]
        rs_nw[d0:d0 + len(arr)] = arr["nw"]
        rs_sig[d0:d0 + len(arr)] = arr["sig"]
        seen += len(arr)
    assert seen == n, (seen, n)
    py_ex = np.array([r[0] for r in res], np.uint64)
    py_nw = np.array([r[1] for r in res], np.uint32)
    short = np.array([r[3] is None for r in res])
    py_sig = np.zeros((n, NP), np.uint32)
    for i, r in enumerate(res):
        if r[3] is not None:
            py_sig[i] = r[3]
    bad_ex = np.nonzero(py_ex != rs_ex)[0]
    bad_nw = np.nonzero(py_nw != rs_nw)[0]
    mmask = np.uint32((1 << mbits) - 1) if mbits < 32 else np.uint32(0xFFFFFFFF)
    bad_sig = np.nonzero(((py_sig & mmask) != rs_sig).any(1))[0]
    # verification uses the low `bits` bits of each value
    vsig = py_sig & (np.uint32((1 << bits) - 1) if bits < 32 else np.uint32(0xFFFFFFFF))
    print(f"exact hash mismatches {len(bad_ex)}, word count mismatches {len(bad_nw)}, signature mismatches {len(bad_sig)} / {n} (short docs {short.sum()})")
    for i in list(bad_ex[:3]) + list(bad_nw[:3]) + list(bad_sig[:3]):
        print("  e.g.:", i, repr(texts[i][:200]))

    # 2) LSH + union-find (Python)
    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    def union(x, y):
        x, y = find(x), find(y)
        if x != y:
            par[max(x, y)] = min(x, y)

    if bits >= 32:
        min_eq = math.ceil(plan["min_sim"] * NP)
    else:
        min_eq = math.ceil(NP * (plan["min_sim"] + (1 - plan["min_sim"]) * 0.5 ** bits))
    assert min_eq == plan["min_eq"], (min_eq, plan["min_eq"])
    # candidates: buckets per band (docs are added in doc order)
    buckets = []
    for b in range(B):
        d = {}
        for i, r in enumerate(res):
            if r[3] is not None:
                d.setdefault(r[3][b * R:(b + 1) * R].tobytes(), []).append(i)
        buckets += [g for g in d.values() if len(g) > 1]
    # check that these are the same candidate pairs as datasketch LSH
    lsh = MinHashLSH(num_perm=NP, params=(B, R))
    mhs = {}
    for i, r in enumerate(res):
        if r[3] is not None:
            m = MinHash(num_perm=NP, hashvalues=r[3], scheme="affine32")
            mhs[i] = m
            lsh.insert(i, m)
    cand_lsh = {(min(i, j), max(i, j)) for i, m in mhs.items() for j in lsh.query(m) if j != i}
    cand_bkt = {(g[a], g[c]) for g in buckets for a in range(len(g)) for c in range(a + 1, len(g))}
    lsh_same = cand_lsh == cand_bkt
    checked = passed = 0
    for g in buckets:
        rem = g
        while len(rem) >= 2:
            r0, nxt = rem[0], []
            for x in rem[1:]:
                checked += 1
                if int((vsig[r0] == vsig[x]).sum()) >= min_eq:
                    passed += 1
                    union(r0, x)
                else:
                    nxt.append(x)
            rem = nxt
    pairs = len(cand_bkt)
    by_hash = {}
    for i, h in enumerate(py_ex):
        if (texts[i] or "").strip():
            by_hash.setdefault(int(h), []).append(i)
    exact_dup = np.zeros(n, bool)
    for g in by_hash.values():
        if len(g) > 1:
            exact_dup[g] = True
            for x in g[1:]:
                union(g[0], x)
    roots = np.array([find(i) for i in range(n)])
    lens = [r[2] for r in res]
    best = {}
    for i in range(n):
        k = (src_of[i], -lens[i], i)
        r = roots[i]
        if r not in best or k < best[r][0]:
            best[r] = (k, i)
    rep = np.array([best[roots[i]][1] for i in range(n)], np.uint64)
    _, inv, cnt = np.unique(roots, return_inverse=True, return_counts=True)
    csize = cnt[inv].astype(np.uint32)
    keep = rep == np.arange(n, dtype=np.uint64)
    sim = np.zeros(n, np.float16)
    for i in range(n):
        k = int(rep[i])
        if k == i:
            sim[i] = 1.0
        elif not short[i] and not short[k]:
            m = int((vsig[i] == vsig[k]).sum())
            if bits >= 32:
                sim[i] = np.float16(np.float32(m) / np.float32(NP))
            else:
                r = 0.5 ** bits
                sim[i] = np.float16(np.float32(min(max((m / NP - r) / (1 - r), 0.0), 1.0)))
        else:
            sim[i] = 1.0 if py_ex[i] == py_ex[k] else 0.0
    t_all = time.time() - t0

    # 3) compare with the Rust output
    names = [s["name"] for s in plan["sources"]]
    rk, rc, rsz, rx, rsm = [], [], [], [], []
    for f in files:
        t = pq.read_table(f"{plan.get('out_dir', a.run + '/out')}/{names[f['src']]}/{f['stem']}.parquet")
        assert t.column("row").to_pylist() == list(range(f["rows"]))
        rk += t.column("keep").to_pylist()
        rc += t.column("cluster_id").to_pylist()
        rsz += t.column("cluster_size").to_pylist()
        rx += t.column("exact_dup").to_pylist()
        rsm.append(t.column("max_sim_to_kept").to_numpy())
    rk, rc, rsz, rx = np.array(rk), np.array(rc, np.uint64), np.array(rsz, np.uint32), np.array(rx)
    rsm = np.concatenate(rsm).astype(np.float16)
    out = {
        "run": a.run, "docs": n, "norm_hash": NORM_SRC, "sig_bits": bits, "short_docs": int(short.sum()),
        "mismatch": {"exact_hash": int(len(bad_ex)), "nwords": int(len(bad_nw)), "signature": int(len(bad_sig)),
                     "keep": int((rk != keep).sum()), "cluster_id": int((rc != rep).sum()),
                     "cluster_size": int((rsz != csize).sum()), "exact_dup": int((rx != exact_dup).sum()),
                     "max_sim_to_kept": int((rsm.view(np.uint16) != sim.view(np.uint16)).sum())},
        "lsh_candidates_equal_datasketch": bool(lsh_same),
        "removed_set_equal": bool(set(np.nonzero(~keep)[0].tolist()) == set(np.nonzero(~rk)[0].tolist())),
        "py": {"kept": int(keep.sum()), "removed": int((~keep).sum()), "lsh_candidate_pairs": pairs,
               "verify_checked": checked, "verify_passed": passed, "min_eq": min_eq,
               "exact_dup_docs": int(exact_dup.sum()), "multi_clusters": int((cnt > 1).sum())},
        "rust": {"kept": int(rk.sum()), "removed": int((~rk).sum())},
        "per_source_removed_py": {names[s]: int(((~keep) & (np.array(src_of) == s)).sum()) for s in range(len(names))},
        "seconds": {"signatures": t_sig, "total": t_all},
    }
    print(json.dumps(out, indent=1, ensure_ascii=False))
    json.dump(out, open(f"{a.run}/ref_compare.json", "w"), indent=1, ensure_ascii=False)
    ok = all(v == 0 for v in out["mismatch"].values()) and out["removed_set_equal"] and lsh_same
    print("OK" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
