//! The parts of Python glob.glob(pattern) (recursive=False) that are needed: * ? [..] [!..]; hidden names (.x) match only
//! when the pattern starts with '.'. Sorting is left to the caller.

use std::fs;
use std::path::Path;

fn has_magic(s: &str) -> bool {
    s.contains(['*', '?', '['])
}

/// fnmatch (case-sensitive, a single name without '/')
pub fn fnmatch(pat: &[char], name: &[char]) -> bool {
    let (mut p, mut n) = (0usize, 0usize);
    let (mut star_p, mut star_n) = (usize::MAX, 0usize);
    while n < name.len() {
        if p < pat.len() {
            match pat[p] {
                '*' => {
                    star_p = p;
                    star_n = n;
                    p += 1;
                    continue;
                }
                '?' => {
                    p += 1;
                    n += 1;
                    continue;
                }
                '[' => {
                    if let Some((ok, len)) = class(&pat[p..], name[n]) {
                        if ok {
                            p += len;
                            n += 1;
                            continue;
                        }
                    } else if name[n] == '[' {
                        p += 1;
                        n += 1;
                        continue;
                    }
                }
                c => {
                    if c == name[n] {
                        p += 1;
                        n += 1;
                        continue;
                    }
                }
            }
        }
        if star_p != usize::MAX {
            p = star_p + 1;
            star_n += 1;
            n = star_n;
            continue;
        }
        return false;
    }
    while p < pat.len() && pat[p] == '*' {
        p += 1;
    }
    p == pat.len()
}

/// One [..] class: (matched, pattern length). None if there is no closing ] (then '[' is a literal character)
fn class(pat: &[char], c: char) -> Option<(bool, usize)> {
    let mut i = 1;
    let neg = i < pat.len() && pat[i] == '!';
    if neg {
        i += 1;
    }
    let start = i;
    let mut ok = false;
    while i < pat.len() {
        if pat[i] == ']' && i > start {
            return Some((ok != neg, i + 1));
        }
        if i + 2 < pat.len() && pat[i + 1] == '-' && pat[i + 2] != ']' {
            if pat[i] <= c && c <= pat[i + 2] {
                ok = true;
            }
            i += 3;
        } else {
            if pat[i] == c {
                ok = true;
            }
            i += 1;
        }
    }
    None
}

pub fn glob(pattern: &str) -> Vec<String> {
    if !has_magic(pattern) {
        return if Path::new(pattern).exists() { vec![pattern.to_string()] } else { vec![] };
    }
    let abs = pattern.starts_with('/');
    let comps: Vec<&str> = pattern.split('/').filter(|c| !c.is_empty()).collect();
    let mut cur: Vec<String> = vec![if abs { "/".into() } else { String::new() }];
    for (k, comp) in comps.iter().enumerate() {
        let last = k + 1 == comps.len();
        let mut next = Vec::new();
        for base in &cur {
            let join = |n: &str| if base.is_empty() { n.to_string() } else if base.ends_with('/') { format!("{base}{n}") } else { format!("{base}/{n}") };
            if !has_magic(comp) {
                let p = join(comp);
                if Path::new(&p).exists() && (last || Path::new(&p).is_dir()) {
                    next.push(p);
                }
                continue;
            }
            let dir = if base.is_empty() { ".".to_string() } else { base.clone() };
            let pc: Vec<char> = comp.chars().collect();
            if let Ok(rd) = fs::read_dir(&dir) {
                for e in rd.flatten() {
                    let name = e.file_name().to_string_lossy().to_string();
                    if name.starts_with('.') && !comp.starts_with('.') {
                        continue;
                    }
                    let nc: Vec<char> = name.chars().collect();
                    if fnmatch(&pc, &nc) {
                        let p = join(&name);
                        if last || Path::new(&p).is_dir() {
                            next.push(p);
                        }
                    }
                }
            }
        }
        cur = next;
    }
    cur
}

#[cfg(test)]
mod tests {
    use super::*;
    fn m(p: &str, n: &str) -> bool {
        fnmatch(&p.chars().collect::<Vec<_>>(), &n.chars().collect::<Vec<_>>())
    }
    #[test]
    fn t() {
        assert!(m("ko_part_0000[01].parquet", "ko_part_00001.parquet"));
        assert!(!m("ko_part_0000[!01].parquet", "ko_part_00001.parquet"));
        assert!(m("*.parquet", "a.parquet"));
        assert!(m("crawl=*", "crawl=CC-MAIN-2024-30"));
        assert!(!m("*.parquet", "a.parquet.tmp"));
    }
}
