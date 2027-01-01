#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export GATEWAY_PYTHON="${GATEWAY_PYTHON:-$(command -v python3 || true)}"
export HF_HUB_OFFLINE=1
if [[ ! -x "$GATEWAY_PYTHON" ]]; then
    echo "Set GATEWAY_PYTHON to the Python executable in your training environment." >&2
    exit 1
fi
if [[ -z "${GW_STUDENT:-}" ]]; then
    for hub in "${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}" "$HOME/.cache/huggingface/hub" /mnt/d/Gateway/hf-cache/hub; do
        repo="$hub/models--Qwen--Qwen3.5-2B"
        if [[ -f "$repo/refs/main" ]]; then
            folder="$repo/snapshots/$(cat "$repo/refs/main")"
            if [[ -f "$folder/config.json" && -f "$folder/tokenizer.json" ]] && compgen -G "$folder/*.safetensors" >/dev/null; then
                export GW_STUDENT="$folder"
                break
            fi
        fi
    done
fi
if [[ "${1:-start}" =~ ^(start|autonomous|route)$ && -z "${GW_STUDENT:-}" && " $* " != *" --base "* && " $* " != *" --fixture "* ]]; then
    echo "No cached Qwen3.5-2B found. See README for explicit folder or optional download." >&2
    exit 1
fi
if [[ $# == 0 ]]; then set -- start; fi
if command -v cargo >/dev/null; then
    cargo build --release --offline
    exec ./target/release/gateway learn "$@"
fi
exec "$GATEWAY_PYTHON" learn/run.py "$@"
