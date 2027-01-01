// Offline build: rank by observed demand misses. Never write SSD payloads while decoding.
use crate::layout::*;
use std::{
    fs::{File, OpenOptions},
    hash::{DefaultHasher, Hasher},
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
};
pub const PAGE: usize = 65536;
pub fn checksum(key: usize, b: &[u8]) -> u64 {
    let mut h = DefaultHasher::new();
    h.write_usize(key);
    h.write(b);
    h.finish()
}
pub fn create(first: &Path, trace: &Path, out: &Path, mib: usize) -> io::Result<()> {
    check((8..=16384).contains(&mib), "Choose 8..16384 MiB")?;
    let l = Layout::open(first)?;
    let mut csv = std::fs::read_to_string(trace)?;
    let mut lines = csv.lines();
    check(
        lines.next() == Some(&format!("GF1,{}", l.id)),
        "profile mismatch",
    )?;
    let mut ranked = Vec::new();
    let mut seen = vec![false; N];
    for line in lines {
        let x: Vec<usize> = line
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| io::Error::other("bad profile row"))?;
        check(x.len() == 3 && x[0] < N && !seen[x[0]], "invalid profile")?;
        seen[x[0]] = true;
        if x[2] > 0 && x[1] > 0 {
            ranked.push((x[2], x[1], x[0]));
        }
    }
    csv.clear();
    ranked.sort_unstable_by(|a, b| b.cmp(a));
    ranked.truncate((mib * 1048576 - PAGE) / STRIDE);
    check(!ranked.is_empty(), "empty profile")?;
    ranked.sort_unstable_by_key(|e| e.2);
    let mut f = OpenOptions::new().create_new(true).write(true).open(out)?;
    let mut page = vec![0u8; PAGE];
    f.write_all(&page)?;
    page[..8].copy_from_slice(b"GF-PACK1");
    page[8..16].copy_from_slice(&l.id.to_le_bytes());
    page[16..24].copy_from_slice(&(ranked.len() as u64).to_le_bytes());
    let mut files = l
        .paths
        .iter()
        .map(File::open)
        .collect::<io::Result<Vec<_>>>()?;
    let mut b = vec![0; STRIDE];
    for (i, &(_, _, key)) in ranked.iter().enumerate() {
        let loc = l.loc[key];
        let src = &mut files[loc.file];
        src.seek(SeekFrom::Start(loc.off))?;
        src.read_exact(&mut b)?;
        let j = 32 + 16 * i;
        page[j..j + 8].copy_from_slice(&(key as u64).to_le_bytes());
        page[j + 8..j + 16].copy_from_slice(&checksum(key, &b).to_le_bytes());
        f.write_all(&b)?;
    }
    f.sync_all()?;
    f.rewind()?;
    f.write_all(&page)?;
    f.sync_all()?;
    println!(
        "Packed {} expert records, {} bytes",
        ranked.len(),
        f.metadata()?.len()
    );
    Ok(())
}
pub fn attach(l: &mut Layout, path: &Path) -> io::Result<Vec<Option<u64>>> {
    let mut f = File::open(path)?;
    let mut page = vec![0; PAGE];
    f.read_exact(&mut page)?;
    let num = |i: usize| u64::from_le_bytes(page[i..i + 8].try_into().unwrap());
    let n = num(16) as usize;
    check(
        &page[..8] == b"GF-PACK1"
            && num(8) == l.id
            && n > 0
            && n <= (16384 * 1048576usize - PAGE) / STRIDE
            && f.metadata()?.len() == (PAGE + n * STRIDE) as u64,
        "stale or incomplete pack",
    )?;
    let mut dig = vec![None; N];
    for i in 0..n {
        let k = num(32 + i * 16) as usize;
        check(k < N && dig[k].is_none(), "bad pack key")?;
        dig[k] = Some(num(40 + i * 16));
        l.loc[k] = Loc {
            file: l.paths.len(),
            off: (PAGE + i * STRIDE) as u64,
        };
    }
    l.paths.push(path.to_owned());
    Ok(dig)
}
