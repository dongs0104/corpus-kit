// Optional bulk implementation of python/dedup_decontam.py::Bloom.
// Build with rustc --edition=2021 -O --crate-type cdylib scripts/marin_bloom.rs.
// Safety: the caller owns non-overlapping buffers of the stated lengths.
// Insert only in a single process. Queries never mutate the Bloom filter.
#[no_mangle]
pub unsafe extern "C" fn bloom_batch(
    data: *mut u8,
    bytes: usize,
    k: usize,
    hashes: *mut u64,
    n: usize,
    insert: bool,
) -> usize {
    let mut found = 0;
    for i in 0..n {
        let x = *hashes.add(i);
        let mut h = x as u128;
        let mut hit = true;
        for _ in 0..k {
            h = 47026247687942121848144207491837418733u128
                .wrapping_mul(h)
                .wrapping_add(1);
            let bit = ((h >> 32) as u64 % (8 * bytes as u64)) as usize;
            let p = data.add(bit >> 3);
            let mask = 1 << (bit % 8);
            if insert {
                *p |= mask;
            } else if *p & mask == 0 {
                hit = false;
                break;
            }
        }
        if hit {
            if !insert {
                *hashes.add(found) = x;
            }
            found += 1;
        }
    }
    found
}

#[allow(dead_code)]
#[path = "../tierdata-rs/src/blake2b.rs"]
mod blake2b;

// Python has already split and classified the words using its own Unicode
// tables. Single ASCII spaces now delimit tokens unambiguously, even in CJK.
// Safety: text has size bytes, alpha has words bytes, out has words u64s,
// and all three allocations are disjoint and live through the call.
#[no_mangle]
pub unsafe extern "C" fn windows(
    text: *const u8,
    size: usize,
    alpha: *const u8,
    words: usize,
    out: *mut u64,
) -> usize {
    let bytes = std::slice::from_raw_parts(text, size);
    let flags = std::slice::from_raw_parts(alpha, words);
    let mut starts = [0; 13];
    let (mut n, mut i, mut last_alpha) = (0, 0, 0);
    for end in 0..=size {
        if end != size && bytes[end] != b' ' {
            continue;
        }
        if flags[i] != 0 {
            last_alpha = i + 1;
        }
        let next = (i + 1) % 13;
        if i >= 12 && last_alpha > i - 12 {
            *out.add(n) = blake2b::b2b64(&bytes[starts[next]..end]).swap_bytes();
            n += 1;
        }
        starts[next] = end + 1;
        i += 1;
    }
    n
}
