// Shrivastava (ICML 2017) optimal densification and Ertl (2017)
// SuperMinHash algorithm 4. All random streams must be shared across documents.
use std::sync::OnceLock;

pub const K: usize = 286;
#[derive(Clone, Copy, Default, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MinHash {
    #[default]
    Perm,
    Oph,
    SuperMinHash,
}

#[inline]
fn draw(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9e3779b97f4a7c15);
    let mut x = *seed;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
#[inline]
fn index(x: u64, n: usize) -> usize {
    ((x as u128 * n as u128) >> 64) as usize
}

// Independent random probe order per target, cached without replacement.
// This is the order of first appearances in independent uniform rehashes.
// Never use a previously filled bin as a donor.
fn orders() -> &'static Vec<[u16; K]> {
    static ORDERS: OnceLock<Vec<[u16; K]>> = OnceLock::new();
    ORDERS.get_or_init(|| {
        (0..K)
            .map(|i| {
                let mut seed = i as u64;
                let mut p = std::array::from_fn(|j| j as u16);
                for j in 0..K {
                    p.swap(j, j + index(draw(&mut seed), K - j));
                }
                p
            })
            .collect()
    })
}

pub fn oph(h: &[u64]) -> [u64; K] {
    let mut bins = [u64::MAX; K];
    let mut filled = [false; K];
    let mut count = 0;
    for &x in h {
        let i = index(x, K);
        bins[i] = bins[i].min(x);
        count += (!filled[i]) as usize;
        filled[i] = true;
    }
    if count == K || count == 0 {
        return bins;
    }
    if count == 1 {
        return [bins[index(h[0], K)]; K];
    }
    let p = orders();
    for i in 0..K {
        if !filled[i] {
            let j = p[i].iter().copied().find(|&j| filled[j as usize]).unwrap();
            // Full hash includes the donor bin, even for densified positions.
            bins[i] = bins[j as usize];
        }
    }
    bins
}

pub fn superminhash(h: &[u64]) -> [u64; K] {
    const SHIFT: usize = 55;
    let mut sig = [u64::MAX; K];
    let mut perm = [0usize; K];
    let mut stamp = [usize::MAX; K];
    let mut hist = [0usize; K];
    let mut last = K - 1;
    hist[last] = K;
    // Repeated low-cardinality shingles otherwise keep replaying long
    // permutation prefixes. Only skip an exact match in this direct cache.
    let mut recent = [None; 512];
    for (epoch, &x) in h.iter().enumerate() {
        if last > 7 {
            let cached = &mut recent[(x as usize) & 511];
            if *cached == Some(x) {
                continue;
            }
            *cached = Some(x);
        }
        let mut seed = x;
        let mut j = 0;
        while j <= last {
            // Lazy Fisher-Yates. Repeating a shingle replays the same stream.
            let k = j + index(draw(&mut seed), K - j);
            if stamp[j] != epoch {
                stamp[j] = epoch;
                perm[j] = j;
            }
            if stamp[k] != epoch {
                stamp[k] = epoch;
                perm[k] = k;
            }
            perm.swap(j, k);
            let slot = &mut sig[perm[j]];
            let v = ((j as u64) << SHIFT) | (draw(&mut seed) >> 9);
            if v < *slot {
                let old = ((*slot >> SHIFT) as usize).min(K - 1);
                *slot = v;
                if old != j {
                    hist[old] -= 1;
                    hist[j] += 1;
                    while hist[last] == 0 {
                        last -= 1;
                    }
                }
            }
            j += 1;
        }
    }
    sig
}

#[test]
fn estimators() {
    for (name, sketch) in [
        ("oph", oph as fn(&[u64]) -> [u64; K]),
        ("superminhash", superminhash),
    ] {
        let mut seed = 913;
        for n in [2, 4, 10, 20, 100, 1000] {
            for p in [30, 50, 75, 90, 95] {
                if n * p % 100 != 0 {
                    continue;
                }
                let common = n * p / 100;
                let split = common + (n - common) / 2;
                let target = common as f64 / n as f64;
                let trials = 3000;
                let (mut sum, mut sq) = (0.0, 0.0);
                for _ in 0..trials {
                    let x: Vec<_> = (0..n).map(|_| draw(&mut seed)).collect();
                    let a = sketch(&x[..split]);
                    let b = sketch(&x[split - common..]);
                    let v = a.iter().zip(b).filter(|(a, b)| **a == *b).count() as f64 / K as f64;
                    sum += v;
                    sq += v * v;
                }
                let mean = sum / trials as f64;
                let var = sq / trials as f64 - mean * mean;
                eprintln!("{name} n={n} j={target} mean={mean:.6} var={var:.7}");
                assert!((mean - target).abs() < 5.0 * (var / trials as f64).sqrt() + 0.0002);
                assert!(var > 0.0 && var < 2.6 * target * (1.0 - target) / K as f64);
            }
        }
        let x = [0, 1, 2, u64::MAX, 1234567890];
        assert_eq!(sketch(&x), sketch(&[1, 1, 0, u64::MAX, 1234567890, 2]));
    }
}
