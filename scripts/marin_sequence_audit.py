"""Audit normalized Parquet shards with the production guard. Write only under the supplied directory."""
import argparse
from collections import Counter
import ctypes
import json
from pathlib import Path
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('directory', type=Path)
p.add_argument('out', type=Path)
p.add_argument('exempt', type=Path)
a = p.parse_args()
src = Path('tierdata-rs/src/dedup/sequence.rs').resolve()
wrapper = a.out/'audit.rs'
wrapper.write_text(f'include!("{src}");\n' + """
#[no_mangle]
pub unsafe extern "C" fn check(b:*const u8,n:usize)->u8 {
    let s=std::str::from_utf8_unchecked(std::slice::from_raw_parts(b,n));
    match sequence(s) {None=>0, Some("nucleotide")=>1,Some("protein")=>2,Some("hex")=>3,_=>4}
}
""")
lib = a.out/'audit.so'
subprocess.run(['rustc', '--edition=2021', '-O', '--crate-type', 'cdylib', wrapper, '-o', lib], check=True)
check = ctypes.CDLL(str(lib.resolve())).check
check.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
check.restype = ctypes.c_ubyte
skip = set(a.exempt.read_text().splitlines())
stats = Counter()
dna = []
with (a.out/'hits.jsonl').open('w') as out:
    for path in sorted(a.directory.glob('*.parquet')):
        for batch in pq.ParquetFile(path).iter_batches(columns=['bucket','text','id'],batch_size=1024):
            for row in batch.to_pylist():
                bucket = row['bucket']
                if bucket.startswith('science/marin-hero::dna%2F'):
                    dna.append(row)
                if bucket in skip:
                    stats['exempt'] += 1
                    continue
                raw = (row['text'] or '').encode()
                k = check(raw,len(raw))
                label = ['ordinary','nucleotide','protein','hex','base64'][k]
                stats[label] += 1
                if k:
                    print(json.dumps([bucket, label, row['id'], len(raw),row['text'][:120]],ensure_ascii=False),file=out)
print(stats, len(dna))
pq.write_table(pa.Table.from_pylist(dna),a.out/'dna.parquet',row_group_size=250)
