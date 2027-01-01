//! Bounded asynchronous read-ahead for immutable source ranges; replay only.
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
    sync::mpsc,
    thread,
};
pub fn replay(source: &Path, trace: &Path, max_bytes: usize) -> io::Result<()> {
    let text = std::fs::read_to_string(trace)?;
    let mut ranges = Vec::new();
    let mut file = File::open(source)?;
    let size = file.metadata()?.len();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut v = line.split_whitespace();
        let bad = || io::Error::new(io::ErrorKind::InvalidInput, "invalid range");
        let off = v
            .next()
            .ok_or_else(bad)?
            .parse::<u64>()
            .map_err(|_| bad())?;
        let len = v
            .next()
            .ok_or_else(bad)?
            .parse::<usize>()
            .map_err(|_| bad())?;
        if v.next().is_some()
            || len == 0
            || len > max_bytes / 3
            || off.checked_add(len as u64).filter(|x| *x <= size).is_none()
        {
            return Err(bad());
        }
        ranges.push((off, len));
    }
    let (tx, rx) = mpsc::sync_channel::<io::Result<Vec<u8>>>(1);
    let start = std::time::Instant::now();
    let worker = thread::spawn(move || {
        for (off, len) in ranges {
            let result = (|| {
                let mut b = vec![0; len];
                file.seek(SeekFrom::Start(off))?;
                file.read_exact(&mut b)?;
                Ok(b)
            })();
            let failed = result.is_err();
            if tx.send(result).is_err() || failed {
                break;
            }
        }
    });
    let mut bytes = 0u64;
    let mut checksum = 0u64;
    let result = (|| {
        for b in &rx {
            let b = b?;
            bytes += b.len() as u64;
            for x in b {
                checksum = checksum.wrapping_add(x as u64)
            }
        }
        Ok(())
    })();
    drop(rx);
    worker
        .join()
        .map_err(|_| io::Error::new(io::ErrorKind::Other, "worker panicked"))?;
    println!(
        "bytes={bytes} checksum={checksum} elapsed={:?}",
        start.elapsed()
    );
    result
}
