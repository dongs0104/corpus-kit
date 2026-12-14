"""read_output.py <prefix> [--tokenizer tokenizer.json] [--show N]: summarize a Megatron indexed dataset written by
pt_tokenize.py (prefix = path without .bin/.idx) and print its manifest and the first N documents, decoded."""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from mmidx import MMIdx  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("prefix")
ap.add_argument("--tokenizer", default="")
ap.add_argument("--show", type=int, default=3)
a = ap.parse_args()
ds = MMIdx(a.prefix)
print(f"{a.prefix}: {len(ds)} documents, {ds.num_tokens} tokens, dtype {ds.dtype}")
m = json.load(open(a.prefix + ".manifest.json"))
print("manifest:", json.dumps({k: m[k] for k in ("src", "docs", "tokens", "text_chars", "tokenizer_sha", "eod", "engine")},
                              ensure_ascii=False))
tok = None
if a.tokenizer:
    from tokenizers import Tokenizer
    p = a.tokenizer
    tok = Tokenizer.from_file(os.path.join(p, "tokenizer.json") if os.path.isdir(p) else p)
for i in range(min(a.show, len(ds))):
    ids = ds[i].tolist()
    text = tok.decode(ids, skip_special_tokens=False) if tok else ""
    print(f"[{i}] {len(ids)} tokens {ids[:8]}{'...' if len(ids) > 8 else ''} {text!r}")
