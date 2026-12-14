"""Compare completed runs on identical ordered inputs and calibrate verified word pairs."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pyarrow.parquet as pq
import marin_reference as ref


def read(run):
    j = json.loads((run/'summary.json').read_text())
    t = {v['stage']: v['wall_s'] for v in j['stages']}
    docs = j['total_docs']
    removed = {}
    offset = 0
    for path in sorted((run/'out/data').glob('*.parquet')):
        table = pq.read_table(path)
        for i in np.flatnonzero(~table['keep'].to_numpy()):
            removed[int(offset+i)] = (int(table['cluster_id'][i].as_py()), float(table['max_sim_to_kept'][i].as_py()))
        offset += len(table)
    assert docs == offset and len(removed) == j['removed']
    print(run.name, docs, *(round(t[s], 3) for s in ('map','verify','sim')), round(sum(t.values()), 3),
          round(docs/t['map']), round(docs/sum(t.values())), j['lsh']['edges'], j['verify']['edges_written'],
          len(removed), j.get('seq_skipped', 0))
    return removed


def rows(run, wanted):
    files = json.loads((run/'plan.json').read_text())['files']
    for file in files:
        start = file['doc0']
        for batch in pq.ParquetFile(file['path']).iter_batches(columns=['text','bucket'], batch_size=4096):
            for i in range(start, start+len(batch)):
                if i in wanted:
                    yield i, batch.slice(i-start, 1).to_pylist()[0]
            start += len(batch)


def calibrate(args, baseline, runs):
    auto = args.auto
    cls = np.concatenate([np.fromfile(f, '<u4')[2::3] >> 30 for f in sorted((auto/'map').glob('*.sig'))])
    # Search decisions over all verified pairs seen in the candidate runs.
    pairs = {(i, rep) for d in runs for i, (rep, _) in d.items() if cls[i] == cls[rep] == 0}
    wanted = {x for pair in pairs for x in pair}
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp)/'words.so'
        subprocess.run(['cc','-O3','-march=native','-shared','-fPIC',Path(__file__).with_name('marin_calibrate.c'),
                        '-l:libxxhash.so.0','-o',so], check=True)
        lib = ct.CDLL(str(so))
        lib.word_sig.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_void_p, ct.c_void_p]
        lib.first_match.argtypes = [ct.c_void_p]*3
        lib.first_match.restype = lib.word_sig.restype = None
        sigs = {}
        for i, row in rows(args.baseline, wanted):
            s = row['text'][:500000].lower().translate(ref.PUNCT)
            raw = ' '.join(s.translate(ref.SEP).split()).translate(ref.UNSEP).encode()
            sigs[i] = (ct.c_uint64*286)()
            lib.word_sig(raw, len(raw), ref.COEFF, sigs[i])
        ids = sorted({i for i, _ in pairs})
        ix = {i:j for j,i in enumerate(ids)}
        first = np.full((len(ids),286),287,dtype=np.uint16)
        for i, rep in pairs:
            f = np.full(286,287,dtype=np.uint16)
            lib.first_match(sigs[i],sigs[rep],f.ctypes.data)
            np.minimum(first[ix[i]], f, out=first[ix[i]])
    actual = np.array([i in baseline for i in ids])
    scores = []
    for r in range(1,287):
        for b in range(1,286//r+1):
            hit = first[:,r-1] <= b
            scores.append((int((hit != actual).sum()), -int((hit & actual).sum()/(hit | actual).sum()*1e8), b*r,b,r))
    print('verified word pairs, rows, positives, settings', len(pairs),len(ids),actual.sum(),len(scores))
    print('errors, -J x 1e8, K, bands, rows', sorted(scores)[:10])
    _, _, _, b, r = min(scores)
    print('direct winner',f'{b}x{r}')
    # Rebuild the collision graph among verified endpoints. Intermediate
    # documents can connect two rows with no common band of their own.
    vertices = sorted(sigs)
    pos = {doc:i for i,doc in enumerate(vertices)}
    a, z = np.array([(pos[i],pos[rep]) for i,rep in pairs]).T
    owner = np.array([ix[i] for i,rep in pairs])
    sig = np.array([np.ctypeslib.as_array(sigs[v]) for v in vertices])
    scores = []
    for r in range(1,287):
        parent = np.arange(len(vertices))
        seen = {}
        for b in range(1,286//r+1):
            blocks = sig[:,(b-1)*r:b*r].copy().view(f'V{8*r}').ravel().tolist()
            for i, key in enumerate(blocks):
                k = seen.setdefault(key,i)
                if k == i:
                    continue
                x,y = i,k
                while parent[x]!=x:
                    x=parent[x]
                while parent[y]!=y:
                    y=parent[y]
                parent[x]=y
            while not np.array_equal(parent,parent[parent]):
                parent=parent[parent]
            hit=np.zeros(len(ids),dtype=bool)
            hit[owner[parent[a]==parent[z]]]=True
            scores.append((int((hit!=actual).sum()),-int((hit&actual).sum()/(hit|actual).sum()*1e8),b*r,b,r))
    print('graph errors, -J x 1e8, K, bands, rows',sorted(scores)[:10])
    print('width winners', [min(t for t in scores if t[4]==r) for r in range(5,15)])
    _,_,_,b,r=min(scores)
    print('graph winner',f'{b}x{r}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('other',type=Path,nargs='+')
    parser.add_argument('--auto',type=Path,help='auto map with class tags for calibration')
    args = parser.parse_args()
    baseline = read(args.baseline)
    runs = [baseline]
    for run in args.other:
        other = read(run)
        runs.append(other)
        a,b = set(baseline),set(other)
        n = json.loads((run/'summary.json').read_text())['total_docs']
        print('exact-only/new-only/agreement/J',len(a-b),len(b-a),1-len(a^b)/n,len(a&b)/max(1,len(a|b)))
        for diff,d in [(a-b,baseline),(b-a,other)]:
            print([(i,*d[i]) for i in sorted(diff)[:3]])
    # Final directed decisions. The same removed row can have different
    # verified representatives in two runs.
    pairs = [{(i, rep) for i, (rep, _) in run.items()} for run in runs]
    union = set.union(*pairs)
    documents = set.union(*(set(run) for run in runs))
    print("union: verified pairs, removed rows", len(union), len(documents))
    for path, group in zip([args.baseline, *args.other], pairs):
        shared = len(group & pairs[0])
        either = len(group | pairs[0])
        print(path.name, "pairs/shared/union-vs-first/recall-vs-two/recall-vs-all",
              len(group), shared, either, len(group)/max(1, either), len(group)/max(1, len(union)))
    if args.auto:
        calibrate(args,baseline,runs)


if __name__ == '__main__':
    main()
