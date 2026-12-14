"""mmidx.py: minimal reader for Megatron indexed datasets (MMIDIDX v1 .idx + .bin), numpy only.

  from mmidx import MMIdx
  ds = MMIdx("out/foo_text_document")      # prefix without .bin/.idx
  len(ds), ds.dtype, ds[0]                # number of sequences, token dtype, tokens of sequence 0 (numpy memmap view)

Megatron-Core can read the same files with megatron.core.datasets.indexed_dataset.IndexedDataset(prefix).
"""
import os
import struct

import numpy as np

DTYPES = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.int64, 6: np.float64, 7: np.float32, 8: np.uint16}
MAGIC = b"MMIDIDX\x00\x00"


class MMIdx:
    def __init__(self, prefix):
        self.prefix = prefix
        with open(prefix + ".idx", "rb") as f:
            head = f.read(9 + 8 + 1 + 8 + 8)
        if head[:9] != MAGIC:
            raise ValueError(f"{prefix}.idx: not an MMIDIDX file")
        (version,) = struct.unpack("<Q", head[9:17])
        if version != 1:
            raise ValueError(f"{prefix}.idx: version {version}, expected 1")
        self.dtype = np.dtype(DTYPES[head[17]])
        self.n_seq, self.n_doc = struct.unpack("<QQ", head[18:34])
        off = 34
        idx = np.memmap(prefix + ".idx", mode="r", dtype=np.uint8)
        self.lengths = np.frombuffer(idx, dtype=np.int32, count=self.n_seq, offset=off)
        off += 4 * self.n_seq
        self.pointers = np.frombuffer(idx, dtype=np.int64, count=self.n_seq, offset=off)
        off += 8 * self.n_seq
        self.document_indices = np.frombuffer(idx, dtype=np.int64, count=self.n_doc, offset=off)
        off += 8 * self.n_doc
        if off != idx.size:
            raise ValueError(f"{prefix}.idx: {idx.size - off} trailing bytes")
        # an output with no documents has an empty .bin, which np.memmap cannot map
        self.bin = np.memmap(prefix + ".bin", mode="r", dtype=np.uint8) if os.path.getsize(prefix + ".bin") else b""

    def __len__(self):
        return int(self.n_seq)

    def __getitem__(self, i):
        n = int(self.lengths[i])
        return np.frombuffer(self.bin, dtype=self.dtype, count=n, offset=int(self.pointers[i]))

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    @property
    def num_tokens(self):
        return int(self.lengths.astype(np.int64).sum())
