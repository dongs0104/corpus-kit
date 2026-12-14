"""Independent Marin reference for one Parquet slice, in file/row order.

Ported from Marin's minhash_ops, materialize_cluster_text, cluster_verify and
cluster_dedup (Copyright The Marin Authors, Apache-2.0). Requires little-endian
Linux, libxxhash.so.0, cc, numpy and pyarrow. No tierdata intermediates.
"""
import argparse
import ctypes as ct
import itertools
import string
import subprocess
import tempfile
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


class Hash(ct.Structure):
    _fields_ = [('lo', ct.c_uint64), ('hi', ct.c_uint64)]


lib = ct.CDLL('libxxhash.so.0')
for fn, typ in [(lib.XXH3_64bits, ct.c_uint64), (lib.XXH3_128bits, Hash)]:
    fn.restype = typ
    fn.argtypes = [ct.c_char_p, ct.c_size_t]


def xx(s):
    b = s.encode()
    return lib.XXH3_64bits(b, len(b))


def identity(s):
    b = s.encode()
    h = lib.XXH3_128bits(b, len(b))
    return f'{h.hi:016x}{h.lo:016x}'


def rotate(x, k, width):
    return ((x >> k) | (x << (width-k))) % (1 << width)


def coefficients():
    # rand_core 0.6 seed_from_u64 expands 42 with PCG32, little endian.
    x = 42
    seed = 0
    for j in range(8):
        x = (6364136223846793005*x + 11634580027462260723) % (1 << 64)
        seed |= rotate(((x ^ (x >> 18)) >> 27) & 0xffffffff, x >> 59, 32) << (32*j)
    inc = (seed >> 128) | 1
    state = seed % (1 << 128) + inc
    for j in range(573):
        state = (state * 47026247687942121848144207491837523525 + inc) % (1 << 128)
        if j:
            part = rotate((state ^ (state >> 64)) % (1 << 64), state >> 122, 64)
            yield part | (j % 2)


PUNCT = str.maketrans('', '', string.punctuation)
COEFF = (ct.c_uint64 * 572)(*coefficients())


def init(path):
    global kernel
    kernel = ct.CDLL(path).buckets
    kernel.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_void_p, ct.c_void_p]
    kernel.restype = None


def bands(i):
    s = texts[i][:args.max_chars or None].lower().translate(PUNCT)
    # Rust is_whitespace excludes the four ASCII information separators.
    b = ' '.join(s.translate(SEP).split()).translate(UNSEP).encode() if any(
        c in s for c in SEP_CHARS) else ' '.join(s.split()).encode()
    out = (ct.c_uint64 * 26)()
    kernel(b, len(b), COEFF, out)
    return i, list(out)


SEP_CHARS = '\x1c\x1d\x1e\x1f'
SEP = str.maketrans(SEP_CHARS, '\udc1c\udc1d\udc1e\udc1f')
UNSEP = {v: k for k, v in SEP.items()}


def grams(s, n):
    w = s.casefold().split()
    if len(w) < n:
        return [xx(' '.join(w))] if w else []
    return sorted({xx(' '.join(w[i:i+n])) for i in range(len(w)-n+1)})


def candidates(gs, order):
    index = defaultdict(list)
    rank = np.argsort(order)
    if len(gs) > 256:
        for j, g in enumerate(gs):
            for h in g:
                index[h].append(j)
    for pos, j in enumerate(order):
        if not gs[j]:
            continue
        if not index:
            yield j, order[:pos]
            continue
        postings = [index[h] for h in gs[j]]
        postings = [p for p in postings if len(p) <= 512] or postings
        if len(postings) > 32:
            postings = [postings[k] for k in np.argpartition(list(map(len, postings)), 32)[:32]]
        docs, counts = np.unique(list(itertools.chain.from_iterable(postings)), return_counts=True)
        ahead = rank[docs] < pos
        docs, counts = docs[ahead], counts[ahead]
        if len(docs) > 32:
            top = np.argpartition(-counts, 31)[:32]
            docs, counts = docs[top], counts[top]
        yield j, docs[np.argsort(-counts)]


def solve(batch, keep):
    if len(batch) < 2:
        return
    gs = [grams(s, 3) for _, s in batch]
    sets = list(map(set, gs))
    order = sorted(range(len(gs)), key=lambda i: -len(batch[i][1]))
    for j, reps in candidates(gs, order):
        for r in reps:
            if keep[batch[r][0]] and len(sets[j] & sets[r]) >= .75 * len(gs[j]):
                keep[batch[j][0]] = False
                break


def verify(group, ids, keep, cap=256 << 20):
    pending, size = [], 0
    for i in sorted(group, key=ids.__getitem__):
        if size > cap:
            solve(pending, keep)
            pending, size = [], 0
        s = texts[i][:8 << 20]
        pending.append((i, s))
        size += len(s)
    if size <= cap:
        solve(pending, keep)
        return
    batch, size = [], 0
    for i, s in sorted(pending, key=lambda x: -len(x[1])):
        if batch and size + len(s) > cap:
            solve(batch, keep)
            batch, size = [], 0
        batch.append((i, s))
        size += len(s)
    solve(batch, keep)


def reference(workers, so):
    keep = np.zeros(len(texts), dtype=bool)
    ids = {}
    seen = set()
    for i, s in enumerate(texts):
        if s.strip() and (h := identity(s)) not in seen:
            seen.add(h)
            ids[i] = h
            keep[i] = True
    parent = list(range(len(texts)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    with get_context('fork').Pool(workers, init, (so,)) as pool:
        for i, keys in pool.imap_unordered(bands, ids, 64):
            for key in keys:
                parent[root(i)] = root(first.setdefault(key, i))
    del first
    components = defaultdict(list)
    for i in ids:
        components[root(i)].append(i)
    print('Exact roots', len(ids), 'largest components', sorted(map(len, components.values()))[-10:])
    for group in components.values():
        if len(group) <= 1:
            continue
        splits = (len(group)+99999)//100000
        if splits == 1:
            verify(group, ids, keep)
        else:
            parts = defaultdict(list)
            for i in group:
                k = min(grams(texts[i][:64 << 20], 5)) % splits
                parts[k, xx(ids[i]) % 16].append(i)
            for part in parts.values():
                verify(part, ids, keep)
    return keep


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input')
    parser.add_argument('output', help='output keep mask (.npy)')
    parser.add_argument("--max-chars", type=int, default=500000)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    texts = [s or '' for s in pq.read_table(args.input, columns=['text'])['text'].to_pylist()]
    with tempfile.TemporaryDirectory() as d:
        so = d + '/kernel.so'
        subprocess.run(['cc', '-O3', '-march=native', '-shared', '-fPIC',
                        Path(__file__).with_name('marin_minhash.c'), '-l:libxxhash.so.0', '-o', so], check=True)
        mask = reference(args.workers, so)
    np.save(args.output, mask)
    print('Rows', len(mask), 'removed', (~mask).sum())
