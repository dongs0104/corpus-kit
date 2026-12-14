"""Synthetic input mixing edge cases (for comparing L1 outputs of two implementations or builds).
Writes <out.parquet> and <out>-dict.parquet (large_string text + a dictionary column).
  python fuzz_input.py <out.parquet> [n] [seed]"""
import random, sys
import pyarrow as pa, pyarrow.parquet as pq

out = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 60000; rnd = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
KO = ["오늘은 날씨가 좋습니다.", "이 글은 시험용 문장이다", "그래서 어떻게 되었나요", "맞죠", "정말 그럴까", "끝남", "확인함", "완료됨", "기록임", "있음",
      "한국어 문서의 한 줄입니다。", "짧음", "가나다라마바사", "ㄱㄴㄷ", "韓國語 漢字 混用", "English words mixed in", "１２３４", "٣٤٥"]
FR = ["Page 1 of 3", "page 12 of 99", "Page: 148", "Pages 7", "pages:123. ", "Pages: 1 2 3 4 5", "Page 1 of 2Next  Prev", "(Page 2 of 5)",
      " • Page 3 of 4", " - Page 3 of 4", " / Page 3 of 4", "hello. 12 Page 1 of 3", "why? 2 Page 1 of 3", "a, 3 Page 1 of 3", "wait… 4 Page 2 of 9",
      "hello.12Page1of3", "Go DownPages12", "(previous entry)", "(next entry)", "« Previous page", " < Previous 10", "Previous Article", "Previous1… rest",
      "prev | next§ x", "page◀12▶", "PagePrevious1234Next", "Pages:1...789101112", "Pages: [12Go Down x", "Page 2Next Page", "Pages: 2NEXT »",
      " « Previous123 ", "Pages: (4) <123> ", "page: 1 2 3 4", "page:page 1, page 2, page 3, page 4, page 5", "page 1 page 2 page 3 page 4",
      "Post Reply12 postsPage 1 of 3Jump to page:", "«Previous123456…20212223Next»", "Page 4 of 10« First«...23456...10...»Last »",
      "Home » Site Map", "Site Map", "Computer Games Homepage|Editor\x27s Picks Articles|Top Ten Articles|Computer Games Site Map  ",
      "Click here", "click Here", "CLICK HERE", "Click HERE", "Print this article", "print this page", "x SWIPE LEFT", "Allow map scroll",
      "SWIPE LEFT OR RIGHTLooking Ahead", "a \"Close (esc)\" b", "Comments are closed.", "Preferences saved", "Save/Compare", "Co to clipboard",
      "Click to Enlarge.", "Click to expand", "Advertisement - Continue Reading Below", "Return to News and Events", "go to Return to top",
      "it returned the following results.", "Return to video Video settings", "Going back", "go back", "Back to Top", " Add to this section",
      "Page 1 of 3", "Page  1 of 3", "Page\x1c1 of 3", "Page\x851 of 3", "Page ١ of ٣", "Page １ of ３", "Page 1 of 3\r",
      "javascript", "JavaScript 를 켜세요", "JAVASCRİPT", "javascrıpt", "javaſcript", "자바스크립트", "쿠키 정책", "쿠키를 사용합니다", "쿠키 사용", "COOKIE POLICY",
      "cookie  policy", "This site uses cookies", "Use of Cookies", "enable cookies", "ENABLE COOKİES", "lorem ipsum", "LOREM IPSUM", "Lorem İpsum", "lorem ipsum",
      "​", "‎", "‏", "﻿", "⁠", "‮", "　", " ", "\x00", "\x07", "\x0b", "\x0c", "\x1c", "\x1f", "\x7f", "\x85", "\x9f",
      "", "", "\U000f0000", " ", " ", " ", "᠎", "\t", "\r", "  ", " \t ", "", "", "", ".", ",", "?", "!", "。", "，", "…", "”", "’", ")", "]", ":", ";",
      "다", "요", "죠", "까", "음", "함", "됨", "임", "ǅ", "ß", "Σ", "ς", "ﬀ", "x" * 130, "javascript " + "y" * 115, "javascript " + "y" * 109]
def line():
    k = rnd.random()
    if k < 0.35: return " ".join(rnd.choice(KO) for _ in range(rnd.randint(1, 6)))
    if k < 0.85: return "".join(rnd.choice(FR + KO[:3]) for _ in range(rnd.randint(1, 3)))
    return rnd.choice(["", " ", "\t", "　", "\x1c", "   ", "\r"])
def doc():
    r = rnd.random()
    if r < 0.01: return None
    if r < 0.02: return ""
    lines = [line() for _ in range(rnd.randint(1, 25))]
    if rnd.random() < 0.2:
        i = rnd.randrange(len(lines)); lines[i:i] = rnd.choice(["\n\n\n", " \n\t\n \n", "\n \n \n \n"]).split("\n")
    if rnd.random() < 0.15: lines += lines[: rnd.randint(1, len(lines))]
    return "\n".join(lines)
texts = [doc() for _ in range(n)]
ids = [f"d{i}" for i in range(n)]
cat = pa.array([rnd.choice(["a", "b", "c"]) for _ in range(n)]).dictionary_encode()
num = pa.array([rnd.random() if rnd.random() > 0.1 else None for _ in range(n)], pa.float64())
lst = pa.array([[rnd.randint(0, 9) for _ in range(rnd.randint(0, 3))] for _ in range(n)], pa.list_(pa.int64()))
t1 = pa.table({"id": ids, "text": texts, "score": num, "tags": lst}).replace_schema_metadata({"note": "fuzz"})
pq.write_table(t1, out, row_group_size=3000)
t2 = pa.table({"id": ids, "text": pa.array(texts, pa.large_string()), "cat": cat})
pq.write_table(t2, out.replace(".parquet", "-dict.parquet"), row_group_size=2500)
print("ok", n)
