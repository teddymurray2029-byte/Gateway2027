// Optional lossy sidecar, always expanded into the original expert layout.
// Keep all scale and min metadata. Map codes to nearest uniformly spaced
// levels, retaining endpoints (3-bit gate/up, 4-bit down).
use crate::{layout::*, pack::checksum};
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
};
const BLOCKS: usize = 16384;
const HEADER: usize = 32;
pub const SIZE: usize = BLOCKS * (112 * 2 + 144);
pub fn encode(src: &[u8], out: &mut [u8]) {
    let (front, down) = src.split_at(2 * 144 * BLOCKS);
    let (f, d) = out.split_at_mut(2 * 112 * BLOCKS);
    for (x, y) in front.chunks_exact(144).zip(f.chunks_exact_mut(112)) {
        y[..16].copy_from_slice(&x[..16]);
        for (a, b) in x[16..].chunks_exact(4).zip(y[16..].chunks_exact_mut(3)) {
            let mut word = 0u32;
            for (i, &v) in a.iter().enumerate() {
                let q = |n: u8| (n as u32 * 7 + 7) / 15;
                word |= (q(v & 15) | (q(v >> 4) << 3)) << (i * 6);
            }
            b.copy_from_slice(&word.to_le_bytes()[..3]);
        }
    }
    for (x, y) in down.chunks_exact(176).zip(d.chunks_exact_mut(144)) {
        y[..16].copy_from_slice(&x[..16]);
        for i in 0..128 {
            let h = x[16 + i % 32] >> (2 * (i / 32));
            let l = x[48 + i];
            let q = |v: u8| ((v as u16 * 15 + 15) / 31) as u8;
            y[16 + i] = q((l & 15) | ((h & 1) << 4)) | (q((l >> 4) | ((h & 2) << 3)) << 4);
        }
    }
}
pub fn decode(src: &[u8], out: &mut [u8]) {
    let (front, down) = src.split_at(2 * 112 * BLOCKS);
    let (f, d) = out.split_at_mut(2 * 144 * BLOCKS);
    for (x, y) in front.chunks_exact(112).zip(f.chunks_exact_mut(144)) {
        y[..16].copy_from_slice(&x[..16]);
        for (a, b) in x[16..].chunks_exact(3).zip(y[16..].chunks_exact_mut(4)) {
            let word = u32::from_le_bytes([a[0], a[1], a[2], 0]);
            for (i, v) in b.iter_mut().enumerate() {
                let z = word >> (6 * i);
                let q = |n: u32| (((n & 7) * 15 + 3) / 7) as u8;
                *v = q(z) | (q(z >> 3) << 4);
            }
        }
    }
    for (x, y) in down.chunks_exact(144).zip(d.chunks_exact_mut(176)) {
        y[..16].copy_from_slice(&x[..16]);
        y[16..48].fill(0);
        for i in 0..128 {
            let q = |n: u8| ((n as u16 * 31 + 7) / 15) as u8;
            let a = q(x[16 + i] & 15);
            let b = q(x[16 + i] >> 4);
            y[48 + i] = (a & 15) | (b << 4);
            y[16 + i % 32] |= ((a >> 4) | ((b >> 4) << 1)) << (2 * (i / 32));
        }
    }
}
pub fn profile(l: &Layout, path: &Path) -> io::Result<Vec<[u64; 2]>> {
    let txt = std::fs::read_to_string(path)?;
    let mut lines = txt.lines();
    check(
        lines.next() == Some(&format!("GF1,{}", l.id)),
        "profile/model mismatch",
    )?;
    let mut a = vec![[0, 0]; N];
    for line in lines {
        let v = line
            .split(',')
            .map(str::parse::<u64>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| io::Error::other("bad profile"))?;
        check(
            v.len() == 3 && v[0] < N as u64 && v[1] >= v[2],
            "bad history",
        )?;
        a[v[0] as usize] = [v[1], v[2]];
    }
    Ok(a)
}
pub fn create(first: &Path, trace: &Path, out: &Path, num: usize) -> io::Result<()> {
    let l = Layout::open(first)?;
    let hist = profile(&l, trace)?;
    check((1..=N).contains(&num), "count 1..30720")?;
    let mut order: Vec<usize> = (0..N).filter(|&k| hist[k][1] > 0).collect();
    order.sort_by_key(|&k| std::cmp::Reverse(hist[k][1]));
    order.truncate(num);
    order.sort_unstable();
    check(!order.is_empty(), "no records with observed misses")?;
    let mut files = l
        .paths
        .iter()
        .map(File::open)
        .collect::<Result<Vec<_>, _>>()?;
    let mut f = File::options().write(true).create_new(true).open(out)?;
    f.write_all(&[0; HEADER])?;
    let mut buf = vec![0; STRIDE];
    let mut data = vec![0; SIZE];
    for &k in &order {
        let loc = l.loc[k];
        let input = &mut files[loc.file];
        input.seek(SeekFrom::Start(loc.off))?;
        input.read_exact(&mut buf)?;
        encode(&buf, &mut data);
        f.write_all(&(k as u64).to_le_bytes())?;
        f.write_all(&checksum(k, &data).to_le_bytes())?;
        f.write_all(&data)?;
    }
    f.seek(SeekFrom::Start(0))?;
    f.write_all(b"GF12MIX1")?;
    for v in [l.id, order.len() as u64, SIZE as u64] {
        f.write_all(&v.to_le_bytes())?;
    }
    f.sync_all()?;
    println!("{} lossy records, {} bytes per record", order.len(), SIZE);
    Ok(())
}
pub fn attach(l: &mut Layout, path: &Path) -> io::Result<Vec<Option<u64>>> {
    let mut f = File::open(path)?;
    let mut h = [0u8; HEADER];
    f.read_exact(&mut h)?;
    let u = |i: usize| u64::from_le_bytes(h[i..i + 8].try_into().unwrap());
    let n = u(16);
    check(
        &h[..8] == b"GF12MIX1" && u(8) == l.id && n > 0 && n <= N as u64 && u(24) == SIZE as u64,
        "invalid mixed sidecar",
    )?;
    check(
        f.metadata()?.len() == (HEADER + n as usize * (SIZE + 16)) as u64,
        "partial mixed sidecar",
    )?;
    let mut hashes = vec![None; N];
    for i in 0..n as usize {
        let offset = (HEADER + i * (SIZE + 16)) as u64;
        f.seek(SeekFrom::Start(offset))?;
        let mut x = [0; 16];
        f.read_exact(&mut x)?;
        let k = u64::from_le_bytes(x[..8].try_into().unwrap()) as usize;
        check(k < N && hashes[k].is_none(), "invalid mixed index")?;
        hashes[k] = Some(u64::from_le_bytes(x[8..].try_into().unwrap()));
        l.loc[k] = Loc {
            off: offset + 16,
            file: l.paths.len(),
        };
    }
    l.paths.push(path.to_owned());
    Ok(hashes)
}
#[test]
fn codec() {
    let x: Vec<u8> = (0..STRIDE).map(|i| (i * 73 + i / 11) as u8).collect();
    let mut y = vec![0; SIZE];
    let mut z = vec![0; STRIDE];
    encode(&x, &mut y);
    decode(&y, &mut z);
    for (a, b) in x[..4718592].chunks_exact(144).zip(z.chunks_exact(144)) {
        assert_eq!(a[..16], b[..16]);
        for i in 16..144 {
            for s in [0, 4] {
                assert!(((a[i] >> s) & 15u8).abs_diff((b[i] >> s) & 15u8) <= 1);
            }
        }
    }
    for (a, b) in x[4718592..]
        .chunks_exact(176)
        .zip(z[4718592..].chunks_exact(176))
    {
        assert_eq!(a[..16], b[..16]);
        for i in 0..256 {
            let q = |v: &[u8]| {
                ((v[48 + i % 32 + (i / 64) * 32] >> (4 * ((i / 32) % 2))) & 15u8)
                    | (((v[16 + i % 32] >> (i / 32)) & 1u8) << 4)
            };
            assert!(q(a).abs_diff(q(b)) <= 1);
        }
    }
}
