//! Port of the L1 pipeline in tierdata/ops.py.
//! Op names, order and decisions match the Python pipeline(lang). The regexes come from gen_tables.py, which parses the
//! Python patterns with Python's sre parser and expands \s, \d and re.I into Python's character sets.

use std::borrow::Cow;
use std::collections::HashSet;

use regex::{Regex, RegexBuilder, RegexSet, RegexSetBuilder};

use crate::pystr::*;
use crate::pytables as T;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lang {
    Ko,
    En,
}

impl Lang {
    pub fn parse(s: &str) -> Option<Lang> {
        match s {
            "ko" => Some(Lang::Ko),
            "en" => Some(Lang::En),
            _ => None,
        }
    }
}

fn re(p: &str) -> Regex {
    RegexBuilder::new(p)
        .size_limit(256 << 20)
        .dfa_size_limit(64 << 20)
        .build()
        .unwrap_or_else(|e| panic!("regex {p}: {e}"))
}

/// RemoveWordsMapper (only words_to_remove_regex is used; the generator checks that line_to_remove/words_to_new_words are empty)
pub struct RemoveWords {
    /// Pre-check on the whole document: \A -> (?m:^), \z -> (?m:$). If any line matches, the whole text is guaranteed to match
    whole: RegexSet,
    set: RegexSet,
    pats: Vec<WordPat>,
}

enum WordPat {
    /// re.sub(p, '', line)
    Plain(Regex),
    /// (?<=X)BODY$ : searched as X(BODY)\z and only group 1 is removed (anchored at the end, so at most once)
    LookBehind(Regex),
}

impl RemoveWords {
    fn new(list: &[(&str, &str)]) -> Self {
        let mut set_pats = Vec::new();
        let mut pats = Vec::new();
        for (lb, body) in list {
            if lb.is_empty() {
                set_pats.push(body.to_string());
                pats.push(WordPat::Plain(re(body)));
            } else {
                let p = format!("{lb}({body})");
                set_pats.push(p.clone());
                pats.push(WordPat::LookBehind(re(&p)));
            }
        }
        let whole_pats: Vec<String> =
            set_pats.iter().map(|p| p.replace(r"\A", "(?m:^)").replace(r"\z", "(?m:$)")).collect();
        let whole = RegexSetBuilder::new(&whole_pats)
            .size_limit(512 << 20)
            .dfa_size_limit(256 << 20)
            .build()
            .expect("regex set");
        let set = RegexSetBuilder::new(&set_pats)
            .size_limit(512 << 20)
            .dfa_size_limit(256 << 20)
            .build()
            .expect("regex set");
        RemoveWords { whole, set, pats }
    }

    /// RemoveWordsMapper.repair_line
    fn repair_line<'a>(&self, line: &'a str) -> Cow<'a, str> {
        if !self.set.is_match(line) {
            return Cow::Borrowed(line);
        }
        let mut cur: String = line.to_string();
        for p in &self.pats {
            match p {
                WordPat::Plain(r) => {
                    if let Cow::Owned(s) = r.replace_all(&cur, regex::NoExpand("")) {
                        cur = s;
                    }
                }
                WordPat::LookBehind(r) => {
                    if let Some(c) = r.captures(&cur) {
                        let g = c.get(1).unwrap();
                        let (a, b) = (g.start(), g.end());
                        let mut s = String::with_capacity(cur.len() - (b - a));
                        s.push_str(&cur[..a]);
                        s.push_str(&cur[b..]);
                        cur = s;
                    }
                }
            }
        }
        Cow::Owned(cur)
    }

    /// The repair_line branch of ops.UD.__call__: lines that were blank to begin with are kept; only lines emptied by a rule are removed
    fn apply(&self, text: &str) -> Option<String> {
        if !self.whole.is_match(text) {
            return None;
        }
        let mut out: Option<Vec<Cow<str>>> = None;
        for (k, ln) in text.split('\n').enumerate() {
            if py_strip(ln).is_empty() {
                if let Some(o) = out.as_mut() {
                    o.push(Cow::Borrowed(ln));
                }
                continue;
            }
            let r = self.repair_line(ln);
            let same = matches!(r, Cow::Borrowed(_)) || r.as_ref() == ln;
            if out.is_none() {
                if same {
                    continue;
                }
                // first changed line: copy the preceding lines as they are
                out = Some(text.split('\n').take(k).map(Cow::Borrowed).collect());
            }
            if !r.is_empty() {
                out.as_mut().unwrap().push(r);
            }
        }
        out.map(|v| v.join("\n"))
    }
}

pub enum OpKind {
    Nbsp,
    InvisPua,
    ShortNoPunctEn,
    ShortNoPunctKo,
    Words(RemoveWords),
    C4 { line: Regex, max_len: usize },
    BreakLine(Regex),
    FwQuality,
    HangulShare { min_share: f64 },
    ContentLength { min: usize, max: usize },
}

pub struct Op {
    pub name: &'static str,
    pub kind: OpKind,
}

pub enum OpRes {
    Same,
    New(String),
    /// Dropped. fw_quality also returns the reason
    Drop(Option<&'static str>),
}

pub struct Pipeline {
    pub lang: Lang,
    pub ops: Vec<Op>,
}

impl Pipeline {
    /// ops.pipeline(lang)
    pub fn new(lang: Lang) -> Self {
        let mut ops = vec![
            Op { name: "ud_nobreakspace", kind: OpKind::Nbsp },
            Op { name: "ud_clean_invisible_chars", kind: OpKind::InvisPua },
            if lang == Lang::En {
                Op { name: "ud_en_short_article_without_punctuation_filter", kind: OpKind::ShortNoPunctEn }
            } else {
                Op { name: "ko_short_without_punctuation", kind: OpKind::ShortNoPunctKo }
            },
            Op {
                name: "ud_remove_en_navigation_bar_mapper",
                kind: OpKind::Words(RemoveWords::new(T::REMOVE_EN_NAVIGATION_BAR_MAPPER)),
            },
            Op {
                name: "ud_remove_en_page_button_mapper",
                kind: OpKind::Words(RemoveWords::new(T::REMOVE_EN_PAGE_BUTTON_MAPPER)),
            },
            Op {
                name: "ud_remove_en_page_small_button_mapper",
                kind: OpKind::Words(RemoveWords::new(T::REMOVE_EN_PAGE_SMALL_BUTTON_MAPPER)),
            },
            Op {
                name: "fw_c4_lines",
                kind: OpKind::C4 { line: re(if lang == Lang::Ko { T::C4_KO } else { T::C4_EN }), max_len: 120 },
            },
            Op { name: "ud_remove_break_line", kind: OpKind::BreakLine(re(T::BREAKLINE)) },
            Op { name: "fw_quality", kind: OpKind::FwQuality },
        ];
        if lang == Lang::Ko {
            ops.push(Op { name: "ko_hangul_share", kind: OpKind::HangulShare { min_share: 0.3 } });
        }
        ops.push(Op {
            name: "ud_content_length_filter",
            kind: OpKind::ContentLength { min: 80, max: 1_000_000 },
        });
        Pipeline { lang, ops }
    }

    pub fn names(&self) -> Vec<&'static str> {
        self.ops.iter().map(|o| o.name).collect()
    }

    pub fn apply(&self, op: &Op, x: &str) -> OpRes {
        match &op.kind {
            OpKind::Nbsp => {
                // the affected characters have a UTF-8 lead byte that is a control character, 0x7F, C2, E2, E3 or EF
                let maybe = x.bytes().any(|b| {
                    (b < 0x20 && b != b'\t' && b != b'\n' && b != b'\r') || b == 0x7F || b == 0xC2 || b == 0xE2 || b == 0xE3 || b == 0xEF
                });
                if !maybe || !x.chars().any(nbsp_hit) {
                    return OpRes::Same;
                }
                let mut s = String::with_capacity(x.len());
                for c in x.chars() {
                    if nbsp_hit(c) {
                        if nbsp_to_blank(c) {
                            s.push(' ');
                        }
                    } else {
                        s.push(c);
                    }
                }
                OpRes::New(s)
            }
            OpKind::InvisPua => {
                // U+E000-U+F8FF start with EE/EF in UTF-8
                if !x.bytes().any(|b| b == 0xEE || b == 0xEF) || !x.chars().any(is_pua) {
                    return OpRes::Same;
                }
                OpRes::New(x.chars().filter(|&c| !is_pua(c)).collect())
            }
            OpKind::ShortNoPunctEn => {
                // passes if len > 200; otherwise some line must contain '.' or ','
                if py_len(x) > 200 || x.bytes().any(|b| b == b'.' || b == b',') {
                    OpRes::Same
                } else {
                    OpRes::Drop(None)
                }
            }
            OpKind::ShortNoPunctKo => {
                if py_len(x) > 200 || x.chars().any(|c| matches!(c, '.' | ',' | '?' | '!' | '。' | '，')) {
                    OpRes::Same
                } else {
                    OpRes::Drop(None)
                }
            }
            OpKind::Words(w) => match w.apply(x) {
                Some(s) if s != x => OpRes::New(s),
                _ => OpRes::Same,
            },
            OpKind::C4 { line, max_len } => {
                // "lorem ipsum" in text.lower(): the only characters that lowercase into this ASCII string are ASCII capitals
                // (U+0130 lowercases to the two characters 'i̇', so no 'p' can follow) -> same as an ASCII case-insensitive search
                if contains_ascii_ci(x.as_bytes(), b"lorem ipsum") {
                    return OpRes::Drop(None);
                }
                // the pattern has no \n, so if the whole text does not match, no line does
                if !line.is_match(x) {
                    return OpRes::Same;
                }
                let kept: Vec<&str> =
                    x.split('\n').filter(|ln| !line.is_match(ln) || py_len(ln) > *max_len).collect();
                let s = kept.join("\n");
                if s == x {
                    OpRes::Same
                } else {
                    OpRes::New(s)
                }
            }
            OpKind::BreakLine(r) if !maybe_breaklines(x) => OpRes::Same,
            OpKind::BreakLine(r) => match r.replace_all(x, regex::NoExpand("\n\n")) {
                Cow::Owned(s) if s != x => OpRes::New(s),
                _ => OpRes::Same,
            },
            OpKind::FwQuality => fw_quality(x, self.lang),
            OpKind::HangulShare { min_share } => {
                let (mut letters, mut hangul) = (0usize, 0usize);
                for c in x.chars() {
                    if is_alpha(c) {
                        letters += 1;
                        if ('가'..='힣').contains(&c) {
                            hangul += 1;
                        }
                    }
                }
                if letters == 0 {
                    return OpRes::Drop(None);
                }
                if hangul as f64 / letters as f64 >= *min_share {
                    OpRes::Same
                } else {
                    OpRes::Drop(None)
                }
            }
            OpKind::ContentLength { min, max } => {
                let n = py_len(x);
                if n > *max || n < *min {
                    OpRes::Drop(None)
                } else {
                    OpRes::Same
                }
            }
        }
    }
}

/// Whether ([ \t]*\n){3,} can match: needs three consecutive \n with only [ \t] between them
fn maybe_breaklines(x: &str) -> bool {
    let b = x.as_bytes();
    let mut prev: Option<usize> = None;
    let mut run = 0;
    for (i, _) in x.match_indices('\n') {
        if let Some(p) = prev {
            if b[p + 1..i].iter().all(|&c| c == b' ' || c == b'\t') {
                run += 1;
                if run >= 2 {
                    return true;
                }
            } else {
                run = 0;
            }
        }
        prev = Some(i);
    }
    false
}

fn contains_ascii_ci(hay: &[u8], needle: &[u8]) -> bool {
    if hay.len() < needle.len() {
        return false;
    }
    let first = needle[0];
    let n = needle.len();
    let mut i = 0;
    while i + n <= hay.len() {
        // first-character candidates by plain comparison (l/L) instead of memchr
        let b = hay[i] | 0x20;
        if b == first && hay[i..i + n].eq_ignore_ascii_case(needle) {
            return true;
        }
        i += 1;
    }
    false
}

/// End-of-sentence check (ops._END): lines are stripped and do not end in whitespace, so `X\s*$` means the last character is X
#[inline]
fn line_end_ok(ln: &str, lang: Lang) -> bool {
    let c = match ln.chars().next_back() {
        Some(c) => c,
        None => return false,
    };
    match lang {
        Lang::En => matches!(c, '.' | '!' | '?' | '"' | '\'' | '”' | '’' | ')' | ']' | '…' | ':' | ';'),
        Lang::Ko => matches!(
            c,
            '.' | '!' | '?' | '"' | '\'' | '”' | '’' | ')' | ']' | '…' | ':' | ';' | '。' | '다' | '요' | '죠'
                | '까' | '음' | '함' | '됨' | '임'
        ),
    }
}

/// ops.FineWebQuality
fn fw_quality(text: &str, lang: Lang) -> OpRes {
    let lines: Vec<&str> = text.split('\n').map(py_strip).filter(|s| !s.is_empty()).collect();
    if lines.is_empty() {
        return OpRes::Drop(Some("empty"));
    }
    let n = lines.len() as f64;
    let punct = lines.iter().filter(|ln| line_end_ok(ln, lang)).count();
    if punct as f64 / n <= 0.12 {
        return OpRes::Drop(Some("line_punct"));
    }
    let lens: Vec<usize> = lines.iter().map(|l| py_len(l)).collect();
    let mut seen: HashSet<&str> = HashSet::with_capacity(lines.len());
    let mut dup = 0usize;
    for (ln, &l) in lines.iter().zip(&lens) {
        if !seen.insert(ln) {
            dup += l;
        }
    }
    let total: usize = lens.iter().sum();
    if dup as f64 / (total.max(1)) as f64 >= 0.1 {
        return OpRes::Drop(Some("dup_line_chars"));
    }
    let short_max = if lang == Lang::Ko { 15 } else { 30 };
    let short = lens.iter().filter(|&&l| l <= short_max).count();
    if short as f64 / n >= 0.67 {
        return OpRes::Drop(Some("short_lines"));
    }
    OpRes::Same
}

/// Result for one row
pub struct RowRes {
    /// None = unchanged (original text), Some = new text
    pub new: Option<String>,
    /// index of the op that dropped the row
    pub dropped: Option<u8>,
    /// bitmask of the ops that changed the text
    pub changed: u32,
    pub reason: Option<&'static str>,
    pub chars_in: usize,
    pub chars_out: usize,
}

impl Pipeline {
    /// Process one row as l1._job does (None is treated as "")
    pub fn run_row(&self, t: Option<&str>) -> RowRes {
        let orig = t.unwrap_or("");
        let chars_in = py_len(orig);
        let mut cur: Option<String> = None;
        let mut changed = 0u32;
        for (i, op) in self.ops.iter().enumerate() {
            let x: &str = cur.as_deref().unwrap_or(orig);
            match self.apply(op, x) {
                OpRes::Same => {}
                OpRes::New(s) => {
                    if s != x {
                        changed |= 1 << i;
                    }
                    cur = Some(s);
                }
                OpRes::Drop(r) => {
                    return RowRes { new: None, dropped: Some(i as u8), changed, reason: r, chars_in, chars_out: 0 };
                }
            }
        }
        let x: &str = cur.as_deref().unwrap_or(orig);
        let chars_out = py_len(x);
        // a null that survives is written as "" (Python: x = t or "")
        let new = match (cur, t) {
            (Some(s), _) => Some(s),
            (None, None) => Some(String::new()),
            (None, Some(_)) => None,
        };
        RowRes { new, dropped: None, changed, reason: None, chars_in, chars_out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn words() {
        let p = Pipeline::new(Lang::En);
        let w = match &p.ops[4].kind {
            OpKind::Words(w) => w,
            _ => panic!(),
        };
        assert_eq!(w.apply("a\nPage 3\n\nb").as_deref(), Some("a\n\nb"));
        assert_eq!(w.apply("hello. 12 Page 1 of 3").as_deref(), Some("hello."));
        assert_eq!(w.apply("hello\n  \nworld"), None);
    }
    #[test]
    fn c4() {
        let p = Pipeline::new(Lang::Ko);
        match p.apply(&p.ops[6], "abc\n자바스크립트를 켜세요\ndef") {
            OpRes::New(s) => assert_eq!(s, "abc\ndef"),
            _ => panic!(),
        }
        assert!(matches!(p.apply(&p.ops[6], "x LoReM IpSuM y"), OpRes::Drop(_)));
    }
}
