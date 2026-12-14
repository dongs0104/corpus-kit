"""make_sample.py: (re)create examples/data/sample.parquet, a tiny corpus written for this repository.

  python examples/make_sample.py [--out examples/data/sample.parquet]

48 documents (English and Korean prose, code, a null and an empty row) in 3 row groups, column "text".
The texts are original to this repository and fall under its license.
"""
import argparse
import os

import pyarrow as pa
import pyarrow.parquet as pq

DOCS = [
    "Tokenization turns raw text into the integer ids a language model is trained on.",
    "A Megatron indexed dataset is two files: a .bin with the token ids and an .idx with where each document starts.",
    "Every document ends with an end-of-document token, so the training loader can pack documents back to back.",
    "Parquet stores a table column by column and splits it into row groups that can be read independently.",
    "Because row groups are independent, one large parquet file can be tokenized by many workers at once.",
    "A manifest next to each output records the source file, its size and modification time, and the tokenizer hash.",
    "If the manifest matches, the output is complete and a rerun skips it; otherwise the task is done again.",
    "The Rust worker and the Python engine call the same tokenizer library, so their outputs are identical byte for byte.",
    "Lighthouses once used clockwork to turn their lamps; the keeper wound the weights every few hours through the night.",
    "The river froze early that year, and the ferry was pulled onto the bank until spring.",
    "She kept a notebook of every bird she saw from the kitchen window, with the date and the weather.",
    "A good bread starter needs flour, water, a warm kitchen and a little patience.",
    "The library stayed open late on Thursdays, and the reading room was always full of students.",
    "Mountains look closer in the clear air after rain.",
    "He fixed the old radio with a soldering iron and a part taken from a broken toaster.",
    "토큰화는 원문 텍스트를 언어 모델이 학습하는 정수 ID로 바꾸는 과정이다.",
    "문서마다 끝에 문서 종료 토큰을 붙이면 학습 로더가 문서를 이어 붙일 수 있다.",
    "파케이 파일은 열 단위로 저장되고, 서로 독립적으로 읽을 수 있는 row group으로 나뉜다.",
    "큰 파일 하나도 row group 범위로 나누면 여러 작업자가 동시에 처리할 수 있다.",
    "출력 옆의 manifest에는 원본 파일, 크기, 수정 시각, 토크나이저 해시가 기록된다.",
    "아침 일찍 시장에 가면 갓 구운 빵 냄새가 골목까지 퍼져 있다.",
    "비가 그친 뒤 산이 유난히 가깝게 보였다.",
    "할머니는 매년 가을이면 마당에서 감을 말리셨다.",
    "도서관은 목요일마다 늦게까지 문을 열었고, 열람실은 늘 학생들로 가득했다.",
    "def count_tokens(ids, eod):\n    \"\"\"number of documents in a flat id list\"\"\"\n    return sum(1 for t in ids if t == eod)\n",
    "fn main() {\n    let words: Vec<&str> = \"a b c\".split(' ').collect();\n    println!(\"{}\", words.len());\n}\n",
    "SELECT source, SUM(tokens) AS tokens\nFROM manifests\nGROUP BY source\nORDER BY tokens DESC;",
    "#!/bin/sh\nfor f in *.parquet; do echo \"$f\"; done",
    "The sum of the first n odd numbers is n^2: 1 + 3 + 5 + ... + (2n - 1) = n^2.",
    "If f(x) = x^3 - 3x, then f'(x) = 3x^2 - 3, which is zero at x = 1 and x = -1.",
    "Mixed text: 오늘의 날씨는 맑음 (sunny), 기온 21°C, 습도 40%.",
    "Emoji and symbols: ✓ ✗ → ← ★ ☕ 🚲 🌧️",
    None,
    "",
    "The end.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sample.parquet"))
    a = ap.parse_args()
    # 48 rows: the list above, then its first 13 prose lines again joined in pairs (longer documents)
    rows = DOCS + [DOCS[i] + " " + DOCS[i + 1] for i in range(13)]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    t = pa.table({"id": pa.array(range(len(rows)), pa.int32()), "text": pa.array(rows, pa.string())})
    pq.write_table(t, a.out, row_group_size=16, compression="none", use_dictionary=False, store_schema=True)
    print(f"{a.out}: {t.num_rows} rows, {pq.ParquetFile(a.out).metadata.num_row_groups} row groups, "
          f"{os.path.getsize(a.out)} bytes")


if __name__ == "__main__":
    main()
