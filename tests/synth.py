"""synth.py: small synthetic corpora for the tests (no external data). Deterministic for a given seed."""
import json
import os
import random

import pyarrow as pa
import pyarrow.parquet as pq

WORDS = ("the of and to in is was for on that with as by at from it an be this are or which data model token "
         "parquet index sequence document stream byte merge vocabulary").split()
SNIPPETS = [
    "def f(x):\n\treturn x ** 2  # square\n",
    "for (int i = 0; i < n; ++i) { s += a[i]; }",
    "SELECT id, text FROM docs WHERE len(text) > 0;",
    "$$\\int_0^1 x^2\\,dx = \\frac{1}{3}$$",
    "https://example.com/a?b=1&c=%20d",
    "<|endoftext|>",          # a special token written as plain text
    "<s> </s> [CLS] [SEP] <unk>",
    "\u0000\u0001\u007f",     # control characters
    "é ñ å",  # combining marks
    "​‍﻿",     # zero-width characters
    "👩‍👩‍👧‍👦 🇰🇷 🏳️‍🌈 ✨",
    "   leading and trailing spaces   ",
    "\r\n\r\n",
]


def hangul(r, n):
    return "".join(chr(0xAC00 + r.randrange(11172)) for _ in range(n))


def cjk(r, n):
    return "".join(chr(0x4E00 + r.randrange(20902)) for _ in range(n))


def doc(r):
    parts = []
    for _ in range(r.randrange(1, 12)):
        k = r.random()
        if k < 0.45:
            parts.append(" ".join(r.choice(WORDS) for _ in range(r.randrange(1, 40))))
        elif k < 0.65:
            parts.append(" ".join(hangul(r, r.randrange(1, 6)) for _ in range(r.randrange(1, 20))))
        elif k < 0.72:
            parts.append(cjk(r, r.randrange(1, 30)))
        elif k < 0.85:
            parts.append(r.choice(SNIPPETS))
        elif k < 0.95:
            parts.append(str(r.randrange(10 ** r.randrange(1, 18))))
        else:
            parts.append("".join(chr(r.randrange(0x20, 0x2FFF)) for _ in range(r.randrange(1, 50))))
    return r.choice([" ", "\n", "\n\n", ""]).join(parts)


def texts(n, seed):
    r = random.Random(seed)
    out = []
    for i in range(n):
        k = r.random()
        if k < 0.03:
            out.append(None)
        elif k < 0.06:
            out.append("")
        elif k < 0.07:
            out.append(" ")
        elif k < 0.075:
            out.append(doc(r) * 200)  # a long document
        else:
            out.append(doc(r))
    return out


def write_corpus(root, seed=0):
    """writes a few parquet files (and a jsonl twin of one of them) under root; returns their paths"""
    os.makedirs(os.path.join(root, "sub"), exist_ok=True)
    paths = []
    # string column, many row groups, snappy
    t = texts(4000, seed)
    p = os.path.join(root, "a.parquet")
    pq.write_table(pa.table({"text": pa.array(t, pa.string()), "id": pa.array(range(len(t)), pa.int64())}), p,
                   row_group_size=400, compression="snappy")
    paths.append(p)
    # large_string column, zstd
    t = texts(1500, seed + 1)
    p = os.path.join(root, "b.parquet")
    pq.write_table(pa.table({"text": pa.array(t, pa.large_string())}), p, row_group_size=256, compression="zstd")
    paths.append(p)
    # text column next to a struct with a nested field also called "text" (only the top-level one is read), gzip
    t = texts(900, seed + 2)
    meta = pa.array([{"text": "nested, must be ignored", "n": i} for i in range(len(t))])
    p = os.path.join(root, "sub", "c.parquet")
    pq.write_table(pa.table({"meta": meta, "text": pa.array(t, pa.string())}), p, row_group_size=100,
                   compression="gzip", use_dictionary=True)
    paths.append(p)
    # no rows; only nulls
    p = os.path.join(root, "sub", "d_empty.parquet")
    pq.write_table(pa.table({"text": pa.array([], pa.string())}), p)
    paths.append(p)
    p = os.path.join(root, "sub", "e_nulls.parquet")
    pq.write_table(pa.table({"text": pa.array([None] * 10, pa.string())}), p)
    paths.append(p)
    # no rows and no row group at all (a writer closed before any write, e.g. a shard whose rows were all filtered out)
    p = os.path.join(root, "sub", "f_no_row_groups.parquet")
    pq.ParquetWriter(p, pa.schema([("text", pa.string()), ("id", pa.int64())])).close()
    paths.append(p)
    # rows, but every text is empty or null
    p = os.path.join(root, "sub", "g_blank.parquet")
    pq.write_table(pa.table({"text": pa.array(["", None, ""], pa.string())}), p)
    paths.append(p)
    return paths


EMPTY_SOURCES = ("sub/d_empty.parquet", "sub/e_nulls.parquet", "sub/f_no_row_groups.parquet", "sub/g_blank.parquet")


def write_jsonl_twin(src_parquet, dst_jsonl):
    """the same documents as a jsonl file (null -> missing field), for the jsonl reader check"""
    t = pq.read_table(src_parquet, columns=["text"]).column(0).to_pylist()
    with open(dst_jsonl, "w", encoding="utf-8") as f:
        for i, x in enumerate(t):
            f.write(json.dumps({"id": i} if x is None else {"id": i, "text": x}, ensure_ascii=False) + "\n")
    return dst_jsonl


def train_small_tokenizer(path, seed=0):
    """a byte-level BPE with a ~2k vocabulary (uint16 output) trained on synthetic text; EOD = <|endoftext|>"""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel()
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=2000, special_tokens=["<|endoftext|>", "<|pad|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator([x for x in texts(3000, seed + 100) if x], trainer=tr)
    tok.save(path)
    return path


def train_unigram_tokenizer(path, seed=0):
    """a small Unigram (SentencePiece-style) tokenizer: gigatoken cannot load it, tokenizers can; EOD = <|endoftext|>"""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.Unigram())
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    xs = [x for x in texts(2000, seed + 200) if x]
    tr = trainers.UnigramTrainer(vocab_size=len(set("".join(xs))) + 1000, special_tokens=["<|endoftext|>", "<unk>"],
                                 unk_token="<unk>", show_progress=False)  # every character of the corpus + pieces
    tok.train_from_iterator(xs, trainer=tr)
    tok.save(path)
    return path
