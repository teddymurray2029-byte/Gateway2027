//! Bounded, immutable-checkpoint range cache. One owner; returned bytes borrowed.
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::Instant,
};
#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
pub struct Range {
    pub offset: u64,
    pub len: usize,
}
#[derive(Default, Debug)]
pub struct Stats {
    pub ram_hits: u64,
    pub ssd_hits: u64,
    pub source_reads: u64,
    pub source_bytes: u64,
    pub ssd_bytes: u64,
    pub evictions: u64,
}
struct Entry {
    bytes: Vec<u8>,
    tick: u64,
}
pub struct Cache {
    source: File,
    root: PathBuf,
    ram: HashMap<Range, Entry>,
    disk: HashMap<Range, u64>,
    ram_cap: usize,
    disk_cap: u64,
    used: usize,
    disk_used: u64,
    tick: u64,
    pub stats: Stats,
}
fn invalid(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, s)
}
impl Cache {
    pub fn open(source: &Path, root: &Path, ram_cap: usize, disk_cap: u64) -> io::Result<Self> {
        let source = File::open(source)?;
        fs::create_dir_all(root)?;
        // Caller must use a dedicated directory for a single immutable source identity.
        let mut c = Self {
            source,
            root: root.into(),
            ram: HashMap::new(),
            disk: HashMap::new(),
            ram_cap,
            disk_cap,
            used: 0,
            disk_used: 0,
            tick: 0,
            stats: Stats::default(),
        };
        for e in fs::read_dir(root)? {
            let e = e?;
            if !e.file_type()?.is_file() {
                continue;
            }
            let n = e.file_name();
            let n = n.to_string_lossy();
            if let Some((a, b)) = n.strip_suffix(".bin").and_then(|x| x.split_once('-')) {
                if let (Ok(offset), Ok(len)) = (a.parse::<u64>(), b.parse::<usize>()) {
                    let r = Range { offset, len };
                    if len > 0 && e.metadata()?.len() == len as u64 {
                        c.disk.insert(r, 0);
                        c.disk_used += len as u64;
                    }
                }
            }
        }
        c.trim_disk(0)?;
        Ok(c)
    }
    fn path(&self, r: Range) -> PathBuf {
        self.root.join(format!("{}-{}.bin", r.offset, r.len))
    }
    fn trim_disk(&mut self, extra: u64) -> io::Result<()> {
        while self.disk_used.saturating_add(extra) > self.disk_cap {
            let r = *self
                .disk
                .iter()
                .min_by_key(|(_, t)| *t)
                .ok_or_else(|| invalid("disk budget"))?
                .0;
            fs::remove_file(self.path(r))?;
            self.disk.remove(&r);
            self.disk_used -= r.len as u64;
        }
        Ok(())
    }
    pub fn get(&mut self, r: Range) -> io::Result<&[u8]> {
        if r.len == 0
            || r.len > self.ram_cap
            || r.offset
                .checked_add(r.len as u64)
                .filter(|n| *n <= self.source.metadata().map(|m| m.len()).unwrap_or(0))
                .is_none()
        {
            return Err(invalid("range outside source or RAM budget"));
        }
        self.tick += 1;
        if self.ram.contains_key(&r) {
            self.stats.ram_hits += 1;
            let e = self.ram.get_mut(&r).unwrap();
            e.tick = self.tick;
            return Ok(&e.bytes);
        }
        while self.used > self.ram_cap - r.len {
            let k = *self.ram.iter().min_by_key(|(_, e)| e.tick).unwrap().0;
            self.used -= self.ram.remove(&k).unwrap().bytes.len();
            self.stats.evictions += 1;
        }
        let mut bytes = vec![0; r.len];
        if self.disk.contains_key(&r) {
            File::open(self.path(r))?.read_exact(&mut bytes)?;
            self.disk.insert(r, self.tick);
            self.stats.ssd_hits += 1;
            self.stats.ssd_bytes += r.len as u64;
        } else {
            self.source.seek(SeekFrom::Start(r.offset))?;
            self.source.read_exact(&mut bytes)?;
            self.stats.source_reads += 1;
            self.stats.source_bytes += r.len as u64;
            if r.len as u64 <= self.disk_cap {
                self.trim_disk(r.len as u64)?;
                let p = self.path(r);
                let tmp = p.with_extension("tmp");
                let mut f = File::create(&tmp)?;
                f.write_all(&bytes)?;
                f.sync_all()?;
                fs::rename(tmp, p)?;
                self.disk.insert(r, self.tick);
                self.disk_used += r.len as u64;
            }
        }
        self.used += r.len;
        self.ram.insert(
            r,
            Entry {
                bytes,
                tick: self.tick,
            },
        );
        Ok(&self.ram.get(&r).unwrap().bytes)
    }
}
/// Replay exact byte ranges, one line `offset length`. No inference is performed.
pub fn replay(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() != 5 {
        return Err(invalid("cache-replay SOURCE CACHE_DIR RAM_MIB SSD_MIB TRACE").into());
    }
    let ram = args[2]
        .parse::<usize>()?
        .checked_mul(1048576)
        .ok_or_else(|| invalid("RAM overflow"))?;
    let disk = args[3]
        .parse::<u64>()?
        .checked_mul(1048576)
        .ok_or_else(|| invalid("SSD overflow"))?;
    let mut c = Cache::open(Path::new(&args[0]), Path::new(&args[1]), ram, disk)?;
    let trace = fs::read_to_string(&args[4])?;
    let start = Instant::now();
    let mut checksum = 0u64;
    for line in trace.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let v: Vec<_> = line.split_whitespace().collect();
        if v.len() != 2 {
            return Err(invalid("expected offset length").into());
        }
        let b = c.get(Range {
            offset: v[0].parse()?,
            len: v[1].parse()?,
        })?;
        checksum = checksum.wrapping_add(b[0] as u64);
    }
    println!(
        "{:?}; elapsed={:?}; RAM bytes={}; SSD bytes={}; sample checksum={}",
        c.stats,
        start.elapsed(),
        c.used,
        c.disk_used,
        checksum
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tiers() {
        let root = std::env::temp_dir().join(format!("gateway-cache-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let src = root.join("source");
        fs::write(&src, b"abcdefgh").unwrap();
        let mut c = Cache::open(&src, &root.join("cache"), 4, 8).unwrap();
        let a = Range { offset: 0, len: 4 };
        let b = Range { offset: 4, len: 4 };
        assert_eq!(c.get(a).unwrap(), b"abcd");
        assert_eq!(c.get(a).unwrap(), b"abcd");
        assert_eq!(c.get(b).unwrap(), b"efgh");
        assert_eq!(c.get(a).unwrap(), b"abcd");
        assert_eq!(c.stats.ram_hits, 1);
        assert_eq!(c.stats.ssd_hits, 1);
        assert_eq!(c.stats.source_reads, 2);
        drop(c);
        fs::remove_dir_all(root).unwrap();
    }
}
