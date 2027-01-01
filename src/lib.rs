//! Single-controller expert store. C reads returned slices until the next demand.
pub mod layout;
pub mod mixed;
pub mod pack;
use layout::*;
use std::{
    collections::HashMap,
    env,
    ffi::{c_char, CStr},
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    sync::mpsc::{sync_channel, Receiver, SyncSender},
    thread,
    time::Instant,
};
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Stats {
    hits: u64,
    misses: u64,
    prefetched: u64,
    used: u64,
    bytes: u64,
    wait: f64,
    issue: f64,
}
type Data = Vec<u8>;
// Once real routing is available, skip speculative reads that have
// not started yet. A read already in flight is always allowed to finish.
type Demand = std::sync::Arc<std::sync::OnceLock<Vec<usize>>>;
struct Job {
    demand: Option<Demand>,
    keys: Vec<usize>,
    buffers: Vec<Data>,
}
struct Batch {
    data: Vec<(usize, Data)>,
    reads: usize,
    ssd: usize,
    compact: usize,
}
fn read_batch(
    l: &Layout,
    files: &mut [File],
    dig: &[Option<u64>],
    mut job: Job,
    compact: bool,
) -> Batch {
    job.keys.sort_unstable_by_key(|&k| {
        let a = l.loc[k];
        (a.file, a.off)
    });
    let mut batch = Batch {
        data: vec![],
        compact: 0,
        reads: 0,
        ssd: 0,
    };
    let mut i = 0;
    while i < job.keys.len() {
        if let Some(required) = job.demand.as_ref().and_then(|d| d.get()) {
            if !required.contains(&job.keys[i]) {
                i += 1;
                continue;
            }
        }
        let p = l.loc[job.keys[i]];
        let k = job.keys[i];
        if compact && dig[k].is_some() {
            let file = &mut files[p.file];
            file.seek(SeekFrom::Start(p.off)).expect("mixed seek");
            let mut tmp = vec![0; mixed::SIZE];
            file.read_exact(&mut tmp).expect("mixed read");
            assert_eq!(
                Some(pack::checksum(k, &tmp)),
                dig[k],
                "damaged mixed record"
            );
            let mut v = job.buffers.pop().unwrap_or_else(|| vec![0; STRIDE]);
            mixed::decode(&tmp, &mut v);
            batch.data.push((k, v));
            batch.compact += 1;
            batch.reads += 1;
            i += 1;
            continue;
        }
        let mut n = 1;
        while n < 4 && i + n < job.keys.len() {
            let q = l.loc[job.keys[i + n]];
            if p.file != q.file || q.off != p.off + (n * STRIDE) as u64 {
                break;
            }
            n += 1;
        }
        let f = &mut files[p.file];
        f.seek(SeekFrom::Start(p.off)).expect("seek");
        let mut b = if n == 1 {
            job.buffers.pop().unwrap_or_else(|| vec![0; STRIDE])
        } else {
            vec![0; n * STRIDE]
        };
        f.read_exact(&mut b).expect("short expert read");
        batch.reads += 1;
        for j in (0..n).rev() {
            let k = job.keys[i + j];
            let data = if n == 1 {
                std::mem::take(&mut b)
            } else {
                let mut d = job.buffers.pop().unwrap_or_else(|| vec![0; STRIDE]);
                d.copy_from_slice(&b[j * STRIDE..(j + 1) * STRIDE]);
                d
            };
            if let Some(sum) = dig[k] {
                assert_eq!(
                    pack::checksum(k, &data),
                    sum,
                    "corrupt SSD pack; remove GF_PACK"
                );
                batch.ssd += 1;
            }
            batch.data.push((k, data));
        }
        i += n;
    }
    batch
}
struct Entry {
    data: Data,
    last: u64,
    heat: u32,
    guess: bool,
}
// Track immediate next-demand usefulness, separately for each layer.
#[derive(Default, Clone)]
struct Feedback {
    samples: usize,
    hits: usize,
    limit: usize,
    last: Vec<usize>,
}
impl Feedback {
    fn observe(&mut self, demand: &[usize]) {
        self.samples += self.last.len();
        self.hits += self.last.drain(..).filter(|k| demand.contains(k)).count();
        if self.samples >= 32 {
            self.limit = if self.hits * 3 < self.samples {
                2
            } else if self.hits * 3 < self.samples * 2 {
                4
            } else {
                8
            };
            self.samples = 0;
            self.hits = 0;
        }
    }
}
// Frequency survives eviction. Prefer repeated demand over one-off prompt
// records, decay old observations, and protect every current demand.
fn utility(age: u64, uses: u16, prior: u16, packed: bool) -> u64 {
    let live = (uses.min(16) as u64) * 4;
    let weight = 2 + live + prior.min(8) as u64;
    weight * if packed { 1 } else { 3 } * 4096 / (60 + age)
}
pub struct Store {
    smart: bool,
    decode: bool,
    start_pack: usize,
    start_bytes: u64,
    access: Vec<[u64; 2]>,
    recent: Vec<u16>,
    demand: Option<Demand>,
    feedback: Option<Vec<Feedback>>,
    desc: Vec<Desc>,
    id: u64,
    cap: usize,
    stats: Stats,
    map: HashMap<usize, Entry>,
    keys: Vec<usize>,
    hand: usize,
    tick: u64,
    tx: Vec<SyncSender<Job>>,
    rx: Receiver<Batch>,
    pending: usize,
    pinned: Vec<u64>,
    counts: Vec<[u64; 2]>,
    reads: usize,
    ssd: usize,
    compact_reads: usize,
    cheap: Vec<bool>,
    lanes: usize,
    prior: Vec<u16>,
}
impl Store {
    #[cfg(test)]
    fn new(l: Layout, cap: usize, dig: Vec<Option<u64>>) -> Self {
        Self::configured(l, cap, dig, false, 1, vec![0; N])
    }
    fn configured(
        l: Layout,
        cap: usize,
        dig: Vec<Option<u64>>,
        compact: bool,
        lanes: usize,
        prior: Vec<u16>,
    ) -> Self {
        let l = std::sync::Arc::new(l);
        let dig = std::sync::Arc::new(dig);
        let (done, rx) = sync_channel(lanes + 1);
        let mut tx = vec![];
        let id = l.id;
        let cheap: Vec<_> = dig.iter().map(Option::is_some).collect();
        for _ in 0..(lanes + usize::from(cheap.contains(&true))) {
            let (send, work) = sync_channel(1);
            tx.push(send);
            let (l, dig, done) = (l.clone(), dig.clone(), done.clone());
            let mut files = l
                .paths
                .iter()
                .map(File::open)
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            thread::spawn(move || {
                for job in work {
                    if done
                        .send(read_batch(&l, &mut files, &dig, job, compact))
                        .is_err()
                    {
                        break;
                    }
                }
            });
        }
        Self {
            smart: env::var("GF13_SMART").as_deref() == Ok("1"),
            decode: false,
            start_pack: 0,
            start_bytes: 0,
            access: vec![[0; 2]; N],
            recent: vec![0; N],
            demand: None,
            feedback: (env::var("GF_ADAPT").as_deref() == Ok("1"))
                .then(|| vec![Feedback::default(); 60]),
            desc: (0..60).map(descriptor).collect(),
            id,
            cap,
            stats: Stats::default(),
            map: HashMap::new(),
            keys: vec![],
            hand: 0,
            tick: 1,
            tx,
            rx,
            pending: 0,
            pinned: vec![0; N],
            counts: vec![[0; 2]; N],
            reads: 0,
            ssd: 0,
            compact_reads: 0,
            cheap,
            lanes,
            prior,
        }
    }
    fn submit(&mut self, keys: Vec<usize>) {
        let mut buffers = vec![];
        while self.map.len() + keys.len() > self.cap {
            // Sample a rotating window, skip every current demand and recent frequent entries.
            let mut best = None;
            for count in 0..self.keys.len() {
                let pos = self.hand % self.keys.len();
                self.hand += 1;
                let k = self.keys[pos];
                if self.pinned[k] == self.tick {
                    continue;
                }
                let e = &self.map[&k];
                let age = self.tick - e.last;
                let heat = e.heat.min(12) as u64 + self.prior[k].min(6) as u64;
                let score = if e.guess {
                    0
                } else if self.smart {
                    utility(age, self.recent[k], self.prior[k], self.cheap[k])
                } else {
                    (1 + heat) * if self.cheap[k] { 1 } else { 3 } * 4096 / (age + 1)
                };
                best = Some(best.map_or((score, pos), |x: (u64, usize)| x.min((score, pos))));
                if count >= (if self.smart { 63 } else { 31 }) {
                    break;
                }
            }
            let k = self.keys.swap_remove(best.expect("no unpinned victim").1);
            buffers.push(self.map.remove(&k).unwrap().data);
        }
        let mut jobs: Vec<Job> = (0..self.tx.len())
            .map(|_| Job {
                demand: self.demand.clone(),
                keys: vec![],
                buffers: vec![],
            })
            .collect();
        let mut keys = keys;
        keys.sort_unstable();
        let mut next = 0;
        let mut prev = None;
        for k in keys {
            // Smart mode keeps consecutive runs together. Control uses aligned quartets.
            let lane = if self.cheap[k] {
                self.lanes
            } else {
                let group = if self.smart { k } else { k / 4 };
                if prev != Some(group) {
                    next = (next + 1) % self.lanes;
                }
                prev = Some(if self.smart { k + 1 } else { group });
                next
            };
            let j = &mut jobs[lane];
            j.keys.push(k);
            if let Some(b) = buffers.pop() {
                j.buffers.push(b)
            }
        }
        for (sender, job) in self.tx.iter().zip(jobs) {
            if !job.keys.is_empty() {
                sender.send(job).unwrap();
                self.pending += 1;
            }
        }
    }
    fn finish(&mut self, guess: bool) {
        while self.pending > 0 {
            let b = self.rx.recv().expect("expert I/O worker failed");
            self.reads += b.reads;
            self.ssd += b.ssd;
            self.compact_reads += b.compact;
            self.stats.bytes +=
                ((b.data.len() - b.ssd - b.compact) * STRIDE + b.compact * mixed::SIZE) as u64;
            for (k, data) in b.data {
                if self.decode {
                    self.access[k][1] += 1;
                }
                self.keys.push(k);
                self.map.insert(
                    k,
                    Entry {
                        data,
                        last: self.tick,
                        heat: 0,
                        guess,
                    },
                );
            }
            self.pending -= 1;
        }
    }
    fn request(&mut self, ids: &[usize], guess: bool) {
        let start = Instant::now();
        if guess && (self.pending > 0 || ids.len() > 8) {
            return;
        }
        if !guess {
            if let Some(d) = self.demand.take() {
                let _ = d.set(ids.to_vec());
            }
            self.finish(true);
            self.tick += 1;
            if self.smart && self.tick % 960 == 0 {
                for x in &mut self.recent {
                    *x /= 2;
                }
            }
        }
        if let (Some(f), Some(&k)) = (&mut self.feedback, ids.first()) {
            if !guess {
                f[k / NE].observe(ids);
            }
        }
        let mut missing = vec![];
        for &k in ids {
            if self.pinned[k] == self.tick {
                continue;
            }
            self.pinned[k] = self.tick;
            if !guess {
                self.counts[k][0] += 1;
                if self.decode {
                    self.access[k][0] += 1;
                }
                self.recent[k] = self.recent[k].saturating_add(1);
            }
            if let Some(e) = self.map.get_mut(&k) {
                if !guess {
                    self.stats.hits += 1;
                    if e.guess {
                        self.stats.used += 1;
                        e.guess = false
                    }
                    e.heat = 1 + (e.heat >> ((self.tick - e.last) / 120).min(8));
                    e.last = self.tick;
                }
            } else {
                missing.push(k);
                if !guess {
                    self.counts[k][1] += 1;
                }
            }
        }
        if !missing.is_empty() {
            if guess {
                // Only reorder the router's speculative candidates, never its actual decisions.
                if missing.len() > 1 {
                    let old = missing.clone();
                    missing.sort_by_key(|k| {
                        3 * old.iter().position(|i| i == k).unwrap() + 12
                            - self.prior[*k].min(12) as usize
                    });
                }
                if self.smart {
                    // Never enqueue more speculative misses than parallel lanes.
                    missing.truncate(self.lanes);
                }
                if let Some(f) = &mut self.feedback {
                    let h = &mut f[missing[0] / NE];
                    if h.limit > 0 {
                        missing.truncate(h.limit);
                    }
                    h.last.clone_from(&missing);
                    self.demand = Some(Demand::default());
                }
                self.stats.prefetched += missing.len() as u64
            } else {
                self.stats.misses += missing.len() as u64
            }
            self.submit(missing);
            if !guess {
                self.finish(false)
            }
        }
        if guess {
            self.stats.issue += start.elapsed().as_secs_f64()
        } else {
            self.stats.wait += start.elapsed().as_secs_f64()
        }
    }
    fn report(&self) {
        eprintln!("[V12] compact_reads={}", self.compact_reads);
        eprintln!(
            "[GF] source_GiB={:.4} pack_GiB={:.4} read_groups={} cap_slots={}",
            self.stats.bytes as f64 / 1073741824.,
            self.ssd as f64 * STRIDE as f64 / 1073741824.,
            self.reads,
            self.cap
        );
        if self.decode {
            let pack = (self.ssd - self.start_pack) * STRIDE;
            let source = self.stats.bytes - self.start_bytes;
            eprintln!(
                "[V13] source_bytes={source} pack_bytes={pack} smart={}",
                self.smart
            );
            if let Some(p) = env::var_os("GF13_READS") {
                let write = || -> std::io::Result<()> {
                    let mut f = std::io::BufWriter::new(
                        File::options().write(true).create_new(true).open(p)?,
                    );
                    writeln!(f, "GF1,{}", self.id)?;
                    for (k, [uses, reads]) in self.access.iter().enumerate() {
                        if *reads > 0 {
                            writeln!(f, "{k},{uses},{reads}")?;
                        }
                    }
                    f.flush()
                };
                if let Err(e) = write() {
                    eprintln!("Missing decode read profile: {e}");
                }
            }
        }
        if let Some(p) = env::var_os("GF_PROFILE") {
            let write = || -> std::io::Result<()> {
                let mut f =
                    std::io::BufWriter::new(File::options().write(true).create_new(true).open(p)?);
                writeln!(f, "GF1,{}", self.id)?;
                for (k, [uses, miss]) in self.counts.iter().enumerate() {
                    if *uses > 0 {
                        writeln!(f, "{k},{uses},{miss}")?
                    }
                }
                f.flush()
            };
            if let Err(e) = write() {
                eprintln!("Profile not saved: {e}")
            }
        }
    }
}

// C ABI. One controller owns the handle. No concurrent calls on one Store.
// Opening errors are recoverable. Fatal I/O after opening stops the backend
// rather than allowing a stale vector to participate in inference.
#[no_mangle]
unsafe extern "C" fn gf_open(path: *const c_char, source: u64, bytes: usize) -> *mut Store {
    let open = || -> std::io::Result<Store> {
        let path = CStr::from_ptr(path)
            .to_str()
            .map_err(|_| std::io::Error::other("Expected UTF-8 model path"))?;
        let mut l = Layout::open(Path::new(path))?;
        check(source == l.source, "GGUF / expert source size mismatch")?;
        let cap = (bytes / STRIDE).min(N);
        check(cap >= 1088, "Use at least 8 GiB cache")?;
        let lanes = env::var("GF_READERS")
            .unwrap_or("1".into())
            .parse::<usize>()
            .unwrap_or(0);
        check((1..=4).contains(&lanes), "GF_READERS must be 1..4")?;
        let prior = if let Some(p) = env::var_os("GF_HISTORY") {
            mixed::profile(&l, Path::new(&p))?
                .iter()
                .map(|v| v[0].saturating_add(1).ilog2().min(12) as u16)
                .collect()
        } else {
            vec![0; N]
        };
        let mix = env::var_os("GF_MIXED");
        let compact = mix.is_some();
        let dig = if let Some(p) = mix {
            check(
                env::var_os("GF_PACK").is_none(),
                "Use GF_PACK or GF_MIXED separately",
            )?;
            mixed::attach(&mut l, Path::new(&p))?
        } else if let Some(p) = env::var_os("GF_PACK") {
            pack::attach(&mut l, Path::new(&p))?
        } else {
            vec![None; N]
        };
        eprintln!(
            "[V12] readers={lanes} mixed={compact} learned={}",
            prior.iter().filter(|&&x| x > 0).count()
        );
        Ok(Store::configured(l, cap, dig, compact, lanes, prior))
    };
    match open() {
        Ok(s) => Box::into_raw(Box::new(s)),
        Err(e) => {
            eprintln!("Gateway: {e}");
            std::ptr::null_mut()
        }
    }
}
#[no_mangle]
unsafe extern "C" fn gf_fetch(
    s: *mut Store,
    layer: i32,
    ids: *const i32,
    n: i32,
    out: *mut *const u8,
) {
    if n == 0 {
        // All routes served from VRAM: retire any previous speculative I/O.
        if !out.is_null() {
            (*s).request(&[], false);
        }
        return;
    }
    assert!((0..60).contains(&layer) && (1..=512).contains(&n));
    let s = &mut *s;
    let keys = std::slice::from_raw_parts(ids, n as usize)
        .iter()
        .map(|&i| {
            assert!((0..512).contains(&i));
            layer as usize * NE + i as usize
        })
        .collect::<Vec<_>>();
    s.request(&keys, out.is_null());
    if !out.is_null() {
        for (i, k) in keys.iter().enumerate() {
            *out.add(i) = s.map[k].data.as_ptr();
        }
    }
}
#[no_mangle]
unsafe extern "C" fn gf_close(s: *mut Store) {
    if !s.is_null() {
        let mut s = Box::from_raw(s);
        s.finish(true);
        s.report();
    }
}
#[no_mangle]
unsafe extern "C" fn gf_layer(s: *const Store, i: i32) -> *const Desc {
    &(&*s).desc[i as usize]
}
#[no_mangle]
unsafe extern "C" fn gf_stats(s: *const Store) -> Stats {
    (*s).stats
}
#[no_mangle]
unsafe extern "C" fn gf_slots(s: *const Store) -> i32 {
    (*s).cap as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grouped_reordered_pinned_and_evicted() {
        let p = env::temp_dir().join(format!("gateway-cache-{}", std::process::id()));
        let mut f = File::create(&p).unwrap();
        for i in 0..6 {
            f.write_all(&vec![i; STRIDE]).unwrap();
        }
        drop(f);
        let l = Layout {
            paths: vec![p.clone()],
            id: 1,
            source: 1,
            loc: (0..6)
                .map(|i| Loc {
                    file: 0,
                    off: (i * STRIDE) as u64,
                })
                .collect(),
        };
        let mut s = Store::new(l, 3, vec![None; N]);
        s.request(&[2, 1, 1], false);
        assert_eq!(s.reads, 1);
        assert_eq!(s.stats.misses, 2);
        let ptr = s.map[&2].data.as_ptr();
        s.request(&[3], true);
        s.finish(true);
        assert_eq!(s.map[&2].data.as_ptr(), ptr);
        s.request(&[3, 4, 5], false);
        assert_eq!(s.stats.used, 1);
        assert_eq!(s.map.len(), 3);
        for k in 3..6 {
            assert_eq!(s.map[&k].data[STRIDE - 1], k as u8);
        }
        unsafe {
            gf_promoted(&mut s, 0, 4);
        }
        assert!(!s.map.contains_key(&4));
        assert_eq!(s.keys.len(), 2);
        s.request(&[4], false);
        assert_eq!(s.map[&4].data[0], 4);
        drop(s);
        std::fs::remove_file(p).unwrap();
    }
}

#[test]
fn feedback_throttles_and_recovers() {
    let mut f = Feedback::default();
    for _ in 0..4 {
        f.last = (0..8).collect();
        f.observe(&[9]);
    }
    assert_eq!(f.limit, 2);
    for _ in 0..16 {
        f.last = vec![1, 2];
        f.observe(&[1, 2]);
    }
    assert_eq!(f.limit, 8);
}

// Give the RAM slot back only after CPU use and a completed GPU upload.
// Losing the VRAM entry later is safe: the immutable shard is authoritative.
#[no_mangle]
unsafe extern "C" fn gf_promoted(s: *mut Store, layer: i32, expert: i32) {
    assert!((0..60).contains(&layer) && (0..512).contains(&expert));
    let store = &mut *s;
    let key = layer as usize * NE + expert as usize;
    if store.map.remove(&key).is_some() {
        let pos = store
            .keys
            .iter()
            .position(|&k| k == key)
            .expect("cache index");
        store.keys.swap_remove(pos);
    }
}

#[no_mangle]
unsafe extern "C" fn gf_decode_begin(s: *mut Store) {
    let s = &mut *s;
    s.decode = true;
    s.start_pack = s.ssd;
    s.start_bytes = s.stats.bytes;
    s.access.fill([0, 0]);
}

#[test]
fn ranking() {
    assert!(utility(100, 5, 1, false) > utility(60, 1, 0, false));
    assert!(utility(60, 2, 0, true) < utility(60, 2, 0, false));
    assert!(utility(960, 5, 1, false) < utility(60, 2, 0, false));
}
