// Require sustained runs. Membership alone would classify English as base64.
// Stop once even the byte length cannot leave room for 90% run coverage.
pub fn sequence(text: &str) -> Option<&'static str> {
    if text.len() < 200 {
        return None;
    }
    let mut total = 0;
    let mut hits = [0usize; 4];
    for token in text.split_whitespace() {
        total += token.chars().count();
        if token.len() >= 40 {
            let mut runs = [0usize; 4];
            let mut kinds = 0u8;
            let mut distinct = 0u128;
            for b in token.bytes().chain([0]) {
                let base =
                    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'_' | b'-');
                if base {
                    kinds |= if b.is_ascii_uppercase() {
                        1
                    } else if b.is_ascii_lowercase() {
                        2
                    } else if b.is_ascii_digit() {
                        4
                    } else {
                        0
                    };
                    distinct |= 1u128 << b;
                }
                for (i, ok) in [
                    b"ACGTUN".contains(&b.to_ascii_uppercase()),
                    b"ACDEFGHIKLMNPQRSTVWY".contains(&b),
                    b.is_ascii_hexdigit(),
                    base,
                ]
                .into_iter()
                .enumerate()
                {
                    if ok {
                        runs[i] += 1;
                    } else {
                        if runs[i] >= 40 && (i != 3 || (kinds == 7 && distinct.count_ones() >= 24))
                        {
                            hits[i] += runs[i];
                        }
                        runs[i] = 0;
                    }
                }
                if !base {
                    kinds = 0;
                    distinct = 0;
                }
            }
        }
        if total - *hits.iter().max().unwrap() > text.len() / 10 {
            return None;
        }
    }
    if total < 200 {
        return None;
    }
    hits.iter()
        .position(|&n| n * 10 >= total * 9)
        .map(|i| ["nucleotide", "protein", "hex", "base64"][i])
}

#[test]
fn guard_thresholds() {
    assert_eq!(sequence(&"A".repeat(199)), None);
    assert_eq!(sequence(&"ACGTUN".repeat(34)), Some("nucleotide"));
    assert_eq!(
        sequence(&("ACGT".repeat(45) + " " + &"z".repeat(20))),
        Some("nucleotide")
    );
    assert_eq!(sequence(&("ACGT".repeat(45) + " " + &"z".repeat(21))), None);
    assert_eq!(sequence(&"MKLIVHPEQW".repeat(20)), Some("protein"));
    assert_eq!(sequence(&"0a9fd8bc".repeat(25)), Some("hex"));
    assert_eq!(
        sequence(&"aAzZ01DhM4f8OG5bv+QxklnD/3".repeat(9)),
        Some("base64")
    );
    for text in [
        "THIS IS A TEST ",
        "the quick brown fox ",
        "安全なテキスト",
        "일반 문장 ",
    ] {
        assert_eq!(sequence(&text.repeat(100)), None);
    }
}
