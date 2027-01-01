mod backend;
mod cache;
mod learn;
mod prefetch;
use std::{
    env,
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
fn u32r(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn u64r(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn header(p: &Path) -> io::Result<(u32, u64, u64)> {
    let mut f = File::open(p)?;
    let mut m = [0; 4];
    f.read_exact(&mut m)?;
    if &m != b"GGUF" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not GGUF"));
    }
    let v = u32r(&mut f)?;
    if v != 2 && v != 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported GGUF version",
        ));
    }
    Ok((v, u64r(&mut f)?, u64r(&mut f)?))
}
fn shards(p: &Path) -> Result<Vec<PathBuf>, String> {
    let n = p
        .file_name()
        .and_then(|x| x.to_str())
        .ok_or("invalid filename")?;
    if let Some((left, right)) = n.strip_suffix(".gguf").and_then(|x| x.rsplit_once("-of-")) {
        let (prefix, index) = left.rsplit_once('-').ok_or("invalid split name")?;
        let total: usize = right.parse().map_err(|_| "invalid shard count")?;
        if index != "00001" || total == 0 || total > 10000 {
            return Err("select first shard; invalid count".into());
        }
        let parent = p.parent().unwrap_or(Path::new("."));
        Ok((1..=total)
            .map(|i| parent.join(format!("{prefix}-{i:05}-of-{total:05}.gguf")))
            .collect())
    } else {
        Ok(vec![p.to_owned()])
    }
}
fn inspect(p: &Path) -> Result<u64, String> {
    let mut bytes = 0u64;
    for s in shards(p)? {
        let (v, t, k) = header(&s).map_err(|e| format!("{}: {e}", s.display()))?;
        let len = fs::metadata(&s).map_err(|e| e.to_string())?.len();
        bytes = bytes.checked_add(len).ok_or("size overflow")?;
        println!(
            "{}: GGUF v{v}, {t} tensors, {k} metadata entries, {len} bytes",
            s.display()
        );
    }
    Ok(bytes)
}
fn run() -> Result<(), String> {
    let a: Vec<String> = env::args().collect();
    let mode = a.get(1).map(String::as_str).unwrap_or("help");
    if matches!(
        mode,
        "experts" | "hardware" | "benchmark" | "autotune" | "turbo"
    ) {
        let root = env::current_exe()
            .map_err(|e| e.to_string())?
            .ancestors()
            .nth(4)
            .ok_or("missing installation root")?
            .to_owned();
        let script = root.join(if mode == "experts" {
            "experts.py"
        } else {
            "turbo.py"
        });
        if !script.is_file() {
            return Err("Keep gateway inside Gateway/target/release".into());
        }
        let result = Command::new(if cfg!(windows) { "python" } else { "python3" })
            .arg(script)
            .args(&a[1..])
            .status()
            .map_err(|e| format!("Python 3.9+ required: {e}"))?;
        return if result.success() {
            Ok(())
        } else {
            Err(format!("{mode} failed"))
        };
    }
    if mode == "mixed" {
        if a.len() != 6 {
            return Err("mixed MODEL_DIR PROFILE OUTPUT RECORD_COUNT".into());
        }
        return gf_store::mixed::create(
            &Path::new(&a[2]).join("qwen35-397b-00001-of-00006.l2ex"),
            Path::new(&a[3]),
            Path::new(&a[4]),
            a[5].parse().map_err(|_| "bad count")?,
        )
        .map_err(|e| e.to_string());
    }
    if mode == "pack" {
        if a.len() != 6 {
            return Err("pack MODEL_DIR PROFILE OUTPUT MIB".into());
        }
        return gf_store::pack::create(
            &Path::new(&a[2]).join("qwen35-397b-00001-of-00006.l2ex"),
            Path::new(&a[3]),
            Path::new(&a[4]),
            a[5].parse().map_err(|_| "invalid MiB")?,
        )
        .map_err(|e| e.to_string());
    }
    if mode == "learn" || mode == "lab" {
        return learn::run(mode == "lab", &a[2..]);
    }
    if matches!(mode, "l2e-check" | "l2e-chat" | "l2e-serve") {
        return backend::run(mode, &a[2..]);
    }
    if mode == "prefetch-replay" {
        if a.len() != 5 {
            return Err("prefetch-replay SOURCE TRACE MAX_MIB".into());
        }
        let cap = a[4]
            .parse::<usize>()
            .map_err(|e| e.to_string())?
            .checked_mul(1048576)
            .ok_or("overflow")?;
        return prefetch::replay(Path::new(&a[2]), Path::new(&a[3]), cap)
            .map_err(|e| e.to_string());
    }
    if mode == "cuda-chat" {
        return backend::cuda(&a[2..]);
    }
    if mode == "cache-replay" {
        return cache::replay(&a[2..]).map_err(|e| e.to_string());
    }
    if mode == "help" {
        println!("gateway mixed MODEL_DIR PROFILE OUTPUT RECORD_COUNT\ngateway experts --help\ngateway hardware | benchmark | autotune | turbo [--help]\ngateway pack MODEL_DIR PROFILE OUTPUT MIB\ngateway lab --help\ngateway learn --help\ngateway prefetch-replay SOURCE TRACE MAX_MIB\ngateway l2e-check MODEL_DIR\ngateway l2e-chat MODEL_DIR EXE CACHE_GB THREADS TOKENS PROMPT\ngateway l2e-serve MODEL_DIR EXE CACHE_GB THREADS CONTEXT cpu|gpu\ngateway cuda-chat MODEL LLAMA_CLI GPU_LAYERS PROMPT\ngateway cache-replay SOURCE CACHE_DIR RAM_MIB SSD_MIB TRACE\ngateway inspect MODEL\ngateway plan MODEL\ngateway chat MODEL LLAMA_CLI PROMPT\ngateway serve MODEL LLAMA_SERVER");
        return Ok(());
    }
    let model = Path::new(a.get(2).ok_or("model path required")?);
    let size = inspect(model)?;
    println!("Checkpoint: {:.2} GB", size as f64 / 1e9);
    if mode == "inspect" {
        return Ok(());
    }
    if mode == "plan" {
        println!("Target: 64 GiB RAM, 8 GiB VRAM; optional L2EX pack up to 16 GiB.\nBackend uses mmap and CPU experts; memory limits are not enforced.\nCheckpoint exceeds RAM: {}\nPerformance and architecture compatibility require local validation.",size>64*1024u64.pow(3));
        return Ok(());
    }
    if mode != "chat" && mode != "serve" {
        return Err("unknown command".into());
    }
    let backend = a.get(3).ok_or("backend executable required")?;
    let mut c = Command::new(backend);
    c.args([
        "-m",
        model.to_str().ok_or("invalid path")?,
        "-c",
        "2048",
        "-b",
        "32",
        "-ub",
        "32",
        "-ngl",
        "0",
        "--cpu-moe",
    ]);
    if mode == "chat" {
        c.args(["-p", a.get(4).ok_or("prompt required")?, "-n", "256"]);
    } else {
        c.args(["--host", "127.0.0.1", "--port", "3016", "-np", "1"]);
    }
    let start = std::time::Instant::now();
    let status = c
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .map_err(|e| e.to_string())?;
    eprintln!("Backend elapsed: {:?}", start.elapsed());
    if !status.success() {
        return Err(format!("backend failed: {status}"));
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("Gateway: {e}");
        std::process::exit(1)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split() {
        let s = shards(Path::new("model-00001-of-00007.gguf")).unwrap();
        assert_eq!(s.len(), 7);
        assert_eq!(s[6], PathBuf::from("model-00007-of-00007.gguf"));
    }
    #[test]
    fn rejects_nonfirst() {
        assert!(shards(Path::new("model-00002-of-00007.gguf")).is_err());
    }
}
