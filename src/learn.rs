//! Launch the local Python worker without using a shell.
use std::{env, path::Path, process::Command};
pub fn run(lab: bool, args: &[String]) -> Result<(), String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let py = env::var_os("GATEWAY_PYTHON").unwrap_or_else(|| {
        if cfg!(windows) {
            "python".into()
        } else {
            "python3".into()
        }
    });
    let status = Command::new(py)
        .arg(root.join(if lab { "learn/lab.py" } else { "learn/run.py" }))
        .args(args)
        .status()
        .map_err(|e| format!("Cannot launch training worker: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("learn exited {status}"))
    }
}
