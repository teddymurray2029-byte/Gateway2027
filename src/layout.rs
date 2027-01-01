// L2EXPRT1 layout as serialized by MSVC x64 (the first descriptor starts at 56).
use std::{
    fs::File,
    hash::{DefaultHasher, Hash, Hasher},
    io::{self, Read},
    path::{Path, PathBuf},
};
pub const NE: usize = 512;
pub const N: usize = 60 * NE;
pub const STRIDE: usize = 7_602_176;
pub fn check(ok: bool, msg: &str) -> io::Result<()> {
    if ok {
        Ok(())
    } else {
        Err(io::Error::new(io::ErrorKind::InvalidData, msg))
    }
}
fn u32le(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
fn u64le(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}
#[derive(Clone, Copy, Debug)]
pub struct Loc {
    pub file: usize,
    pub off: u64,
}
pub struct Layout {
    pub paths: Vec<PathBuf>,
    pub loc: Vec<Loc>,
    pub id: u64,
    pub source: u64,
}
#[repr(C)]
pub struct Desc {
    offset: u64,
    stride: u64,
    parts: [u64; 3],
    types: [u32; 3],
    rows: [u32; 3],
    cols: [u32; 3],
    row_bytes: [u32; 3],
}
pub fn descriptor(layer: usize) -> Desc {
    Desc {
        offset: 8192 + (layer * NE * STRIDE) as u64,
        stride: STRIDE as u64,
        parts: [0, 2359296, 4718592],
        types: [12, 12, 13],
        rows: [1024, 1024, 4096],
        cols: [4096, 4096, 1024],
        row_bytes: [2304, 2304, 704],
    }
}
impl Layout {
    pub fn open(first: &Path) -> io::Result<Self> {
        let mut h = DefaultHasher::new();
        let mut source = 0;
        let mut end = 0;
        let mut loc = Vec::new();
        let mut paths = vec![];
        for i in 1..=6 {
            let file = first.with_file_name(format!("qwen35-397b-{i:05}-of-00006.l2ex"));
            let mut f = File::open(&file)
                .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", file.display())))?;
            let meta = f.metadata()?;
            let len = meta.len();
            file.canonicalize()?.hash(&mut h);
            len.hash(&mut h);
            meta.modified()?.hash(&mut h);
            let skip = if i == 1 { 8192 } else { 4096 };
            let mut b = vec![0; skip];
            f.read_exact(&mut b)?;
            h.write(&b);
            if i == 1 {
                check(
                    &b[..8] == b"L2EXPRT1"
                        && u32le(&b, 8) == 1
                        && u32le(&b, 12) == 60
                        && u32le(&b, 16) == 512
                        && u32le(&b, 20) == 6
                        && u64le(&b, 32) == 8192,
                    "Expected six-part Qwen 397B v1",
                )?;
                source = u64le(&b, 24);
                end = 8192;
                for l in 0..60 {
                    let d = descriptor(l);
                    let start = 56 + l * 88;
                    let raw = &b[start..start + 88];
                    check(
                        u64le(raw, 0) == d.offset && u64le(raw, 8) == d.stride,
                        "Expert offsets/stride mismatch",
                    )?;
                    for j in 0..3 {
                        check(
                            u64le(raw, 16 + 8 * j) == d.parts[j]
                                && u32le(raw, 40 + j * 4) == d.types[j]
                                && u32le(raw, 52 + j * 4) == d.rows[j]
                                && u32le(raw, 64 + j * 4) == d.cols[j]
                                && u32le(raw, 76 + j * 4) == d.row_bytes[j],
                            "Expected Q4_K / Q4_K / Q5_K",
                        )?
                    }
                }
            } else {
                check(
                    &b[..8] == b"L2EXPART"
                        && u32le(&b, 8) == i
                        && u32le(&b, 12) == 6
                        && u64le(&b, 16) == source
                        && u64le(&b, 24) == end
                        && u64le(&b, 32) == end + len - 4096,
                    "Incomplete or mixed expert shards",
                )?;
            }
            check(
                len > skip as u64
                    && len <= 250_000_000_000
                    && (len - skip as u64) % STRIDE as u64 == 0,
                "Truncated record",
            )?;
            for off in (skip..len as usize).step_by(STRIDE) {
                loc.push(Loc {
                    off: off as u64,
                    file: paths.len(),
                });
                end += STRIDE as u64;
            }
            paths.push(file);
        }
        check(loc.len() == N, "Wrong record count")?;
        Ok(Self {
            paths,
            loc,
            id: h.finish(),
            source,
        })
    }
}
