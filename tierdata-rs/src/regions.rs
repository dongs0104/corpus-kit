//! External merge for the mixer's region fingerprints. Independent reducers never
//! share a writable index. The exact repeated-key table is sorted for mmap lookup.
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

type Key = [u8; 33];
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn read_key(r: &mut impl BufRead) -> io::Result<Option<Key>> {
    if r.fill_buf()?.is_empty() {
        return Ok(None);
    }
    let mut k = [0; 33];
    r.read_exact(&mut k)?;
    Ok(Some(k))
}

fn emit(w: &mut impl Write, key: Key, count: u64) -> io::Result<()> {
    w.write_all(&key)?;
    w.write_all(&count.to_le_bytes())
}

fn merge(paths: &[PathBuf], dest: &Path, final_pass: bool) -> Result<()> {
    let mut readers: Vec<_> = paths
        .iter()
        .map(|p| File::open(p).map(BufReader::new))
        .collect::<io::Result<_>>()?;
    let mut heap = BinaryHeap::new();
    for (i, r) in readers.iter_mut().enumerate() {
        if let Some(k) = read_key(r)? {
            heap.push(Reverse((k, i)));
        }
    }
    let mut writer = BufWriter::new(File::create_new(dest)?);
    let mut counts = [[0u64; 3]; 2];
    while let Some(Reverse((k, mut i))) = heap.pop() {
        let mut n = 0u64;
        loop {
            let r = &mut readers[i];
            let mut buf = [0; 8];
            r.read_exact(&mut buf)?;
            n = n
                .checked_add(u64::from_le_bytes(buf))
                .ok_or("count overflow")?;
            if let Some(next) = read_key(r)? {
                heap.push(Reverse((next, i)));
            }
            if !matches!(heap.peek(), Some(Reverse((next, _))) if *next == k) {
                break;
            }
            let Reverse((_, next_reader)) = heap.pop().unwrap();
            i = next_reader;
        }
        if !final_pass || n > 1 {
            emit(&mut writer, k, n)?;
        }
        let c = counts.get_mut(k[0] as usize).ok_or("invalid region kind")?;
        c[0] += 1;
        c[1] += n;
        c[2] += u64::from(n > 1);
    }
    writer.flush()?;
    if final_pass {
        println!("{}", serde_json::to_string(&counts)?);
    }
    Ok(())
}

pub fn reduce(args: &[String]) -> Result<()> {
    let [dir, memory] = args else {
        return Err("region-reduce DIR MEMORY_MIB < keys".into());
    };
    let dir = Path::new(dir);
    let mib: usize = memory.parse()?;
    if !(1..=65536).contains(&mib) {
        return Err("expected 1..65536 MiB".into());
    }
    let limit = (mib << 20) / 33;
    let mut keys = Vec::with_capacity(limit);
    let mut paths = Vec::new();
    let mut input = BufReader::new(io::stdin().lock());
    loop {
        keys.clear();
        while keys.len() < limit {
            let Some(k) = read_key(&mut input)? else {
                break;
            };
            keys.push(k);
        }
        if keys.is_empty() {
            break;
        }
        keys.sort_unstable();
        let path = dir.join(format!("chunk-{}", paths.len()));
        let mut w = BufWriter::new(File::create_new(&path)?);
        for group in keys.chunk_by(|a, b| a == b) {
            emit(&mut w, group[0], group.len() as u64)?;
        }
        w.flush()?;
        paths.push(path);
    }
    drop(keys);
    let mut pass = 0;
    while paths.len() > 64 {
        let mut next = vec![];
        for (i, batch) in paths.chunks(64).enumerate() {
            let dest = dir.join(format!("merge-{pass}-{i}"));
            merge(batch, &dest, false)?;
            for path in batch {
                fs::remove_file(path)?;
            }
            next.push(dest);
        }
        pass += 1;
        paths = next;
    }
    merge(&paths, &dir.join("keys"), true)?;
    for path in paths {
        fs::remove_file(path)?;
    }
    Ok(())
}
