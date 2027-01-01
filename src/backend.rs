use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn required(p: &Path) -> Result<(), String> {
    if !p.is_file() || fs::metadata(p).map_err(err)?.len() == 0 {
        return Err(format!("missing or empty: {}", p.display()));
    }
    Ok(())
}
fn model(dir: &Path) -> Result<(PathBuf, PathBuf), String> {
    let base = dir.join("qwen35-397b-base.gguf");
    required(&base)?;
    super::header(&base).map_err(err)?;
    if fs::metadata(&base)
        .map_err(err)?
        .len()
        .abs_diff(10_555_000_000)
        > 2_000_000
    {
        return Err("Unexpected base GGUF size. Check the 397B download.".into());
    }
    for i in 1..=6 {
        required(&dir.join(format!("qwen35-397b-{i:05}-of-00006.l2ex")))?;
    }
    gf_store::layout::Layout::open(&dir.join("qwen35-397b-00001-of-00006.l2ex")).map_err(err)?;
    Ok((base, dir.join("qwen35-397b-00001-of-00006.l2ex")))
}
fn number(s: &str, min: u32, max: u32) -> Result<u32, String> {
    let n = s.parse::<u32>().map_err(err)?;
    if n < min || n > max {
        return Err(format!("value must be {min}..{max}"));
    }
    Ok(n)
}
pub fn run(mode: &str, a: &[String]) -> Result<(), String> {
    if mode == "l2e-check" {
        if a.len() != 1 {
            return Err("l2e-check MODEL_DIR".into());
        }
        model(Path::new(&a[0]))?;
        println!("GGUF header and six expert shard layouts verified. Payload integrity unchecked.");
        return Ok(());
    }
    if a.len() != 6 {
        return Err("l2e-chat MODEL_DIR EXE CACHE_GB THREADS TOKENS PROMPT | l2e-serve MODEL_DIR EXE CACHE_GB THREADS CONTEXT cpu|gpu".into());
    }
    let (base, experts) = model(Path::new(&a[0]))?;
    let cache = number(&a[2], 8, 40)?;
    let threads = number(&a[3], 1, 64)?;
    let mut c = Command::new(&a[1]);
    let pf = number(&std::env::var("GF_PREFETCH").unwrap_or("0".into()), 0, 8)?;
    c.arg(base).arg("--experts").arg(experts).args([
        "--prefetch",
        &pf.to_string(),
        "--cache",
        &cache.to_string(),
        "-t",
        &threads.to_string(),
    ]);
    let gpu = if mode == "l2e-chat" {
        std::env::var("GF_GPU").as_deref() == Ok("1")
    } else {
        a[5] == "gpu"
    };
    if let Ok(value) = std::env::var("GF_EXPERT_MODE") {
        match value.as_str() {
            "off" => (),
            "cache" | "compute" | "audit" if gpu => {
                let cap = std::env::var("GF_EXPERT_MIB").unwrap_or("6144".into());
                number(&cap, 1, 8192)?;
                eprintln!("Gateway V1.2 Vulkan expert mode {value}, maximum {cap} MiB");
            }
            _ => return Err("GF_EXPERT_MODE expects off or GPU-enabled cache/compute/audit".into()),
        }
    }
    let batch = number(
        &std::env::var("GF_BATCH").unwrap_or_else(|_| if gpu { "512".into() } else { "32".into() }),
        1,
        2048,
    )?
    .to_string();
    if mode == "l2e-chat" {
        if gpu {
            c.arg("--gpu");
        }
        let n = number(&a[4], 1, 4096)?;
        c.args([
            "-b",
            &batch,
            "-c",
            &(2048.max(n + 512)).to_string(),
            "--chat",
            "-p",
            &a[5],
            "-n",
            &n.to_string(),
        ]);
    } else {
        let ctx = number(&a[4], 512, 131072)?;
        c.args([
            "--slots",
            "1",
            "-b",
            &batch,
            "-c",
            &ctx.to_string(),
            "--port",
            "8091",
            "--name",
            "qwen3.5-397b",
        ]);
        match a[5].as_str() {
            "gpu" => {
                c.arg("--gpu");
            }
            "cpu" => {}
            _ => return Err("expected cpu or gpu".into()),
        }
    }
    eprintln!("Gateway launching {:?} with prefetch {pf}", c.get_program());
    let status = c
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .map_err(err)?;
    if !status.success() {
        return Err(format!("backend exited {status}"));
    }
    Ok(())
}
pub fn cuda(a: &[String]) -> Result<(), String> {
    if a.len() != 4 {
        return Err("cuda-chat MODEL LLAMA_CLI GPU_LAYERS PROMPT".into());
    }
    super::inspect(Path::new(&a[0]))?;
    let n = number(&a[2], 1, 999)?;
    let status = Command::new(&a[1])
        .args([
            "-m",
            &a[0],
            "-c",
            "512",
            "-b",
            "32",
            "-ub",
            "32",
            "-ngl",
            &n.to_string(),
            "--cpu-moe",
            "-n",
            "64",
            "-p",
            &a[3],
        ])
        .status()
        .map_err(err)?;
    if !status.success() {
        return Err(format!("backend exited {status}"));
    }
    Ok(())
}
