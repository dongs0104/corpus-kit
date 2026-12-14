"""Generate the exceptional full case folds used by Marin's word shingles."""
from pathlib import Path

out = Path(__file__).resolve().parents[1] / "src/dedup/folds.tsv"
with out.open("w", encoding="utf8") as f:
    for c in map(chr, range(0x110000)):
        if c.casefold() != c.lower():
            print(c, c.casefold(), sep="\t", file=f)
