//! Python (3.12) str semantics, carried over exactly: len, isspace/strip, isalpha.
//! The tables (PY_WHITESPACE, PY_ALPHA, ...) are extracted directly from Python by scripts/gen_tables.py.

use crate::pytables::*;

#[inline]
fn in_ranges(t: &[(u32, u32)], c: u32) -> bool {
    // binary search over a sorted list of closed ranges
    let mut lo = 0usize;
    let mut hi = t.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        let (a, b) = t[mid];
        if c < a {
            hi = mid;
        } else if c > b {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    false
}

/// Python `len(str)` (number of code points)
#[inline]
pub fn py_len(s: &str) -> usize {
    s.chars().count()
}

/// Python `str.isspace()` (one character). Includes \x1c-\x1f, \x85, \xa0, \u2028, ...
#[inline]
pub fn is_py_whitespace(c: char) -> bool {
    let u = c as u32;
    if u < 0x80 {
        return matches!(u, 0x09..=0x0D | 0x1C..=0x20);
    }
    in_ranges(PY_WHITESPACE, u)
}

/// Python `str.strip()` (no arguments)
#[inline]
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(is_py_whitespace)
}

/// Python `str.isalpha()` (one character): Unicode 15.0 category L*
#[inline]
pub fn is_alpha(c: char) -> bool {
    let u = c as u32;
    if u < 0x80 {
        return c.is_ascii_alphabetic();
    }
    if (0xAC00..=0xD7A3).contains(&u) {
        return true;
    }
    in_ranges(PY_ALPHA, u)
}

#[inline]
pub fn nbsp_hit(c: char) -> bool {
    let u = c as u32;
    if u < 0x80 {
        return (u < 0x20 && !matches!(u, 0x09 | 0x0A | 0x0D)) || u == 0x7F;
    }
    if (0xAC00..=0xD7A3).contains(&u) {
        return false;
    }
    in_ranges(NBSP_HIT, u)
}

#[inline]
pub fn nbsp_to_blank(c: char) -> bool {
    in_ranges(NBSP_TO_BLANK, c as u32)
}

#[inline]
pub fn is_pua(c: char) -> bool {
    in_ranges(INVIS_PUA, c as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spaces() {
        for c in ['\x1c', '\x1f', '\u{85}', '\u{a0}', '\u{2028}', '\u{3000}', ' ', '\t', '\x0b'] {
            assert!(is_py_whitespace(c), "{:?}", c);
        }
        for c in ['\u{200b}', 'a', '\u{180e}', '\u{feff}'] {
            assert!(!is_py_whitespace(c), "{:?}", c);
        }
        assert_eq!(py_strip("\x1c a \u{85}"), "a");
    }
    #[test]
    fn alpha() {
        assert!(is_alpha('가'));
        assert!(is_alpha('ㄱ'));
        assert!(!is_alpha('1'));
        assert!(!is_alpha('\u{0301}'));
        assert!(is_alpha('ª'));
    }
}
