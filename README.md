![Gateway](docs/gateway.svg)

# Gateway 1.3

**Local inference for Qwen3.5-397B-A17B** · Experimental · [MIT](LICENSE)

Gateway runs large mixture-of-experts models on a desktop. The original model uses a Rust cache to keep frequently requested experts in RAM and load others from SSD. The abliterated model runs through a separate CUDA launcher. Pick the path that matches your files.

| | [Original Qwen](#original-qwen) | [Abliterated Qwen](#abliterated-qwen) |
|---|---|---|
| Files | One base GGUF and six `.l2ex` shards | Split GGUF, starting at part 00001 |
| Engine | Windows LLM2EXE with Vulkan | Ubuntu in WSL, llama.cpp with CUDA |
| Interaction | Single prompt or local HTTP server | Interactive terminal chat |
| Gateway expert cache | Supported | Managed separately by llama.cpp |

**Already set up?** Open PowerShell in the repository root. Run one model at a time.

```powershell
.\v13.cmd regular --tokens 128 --prompt "Explain the difference between RAM and VRAM."
```

```powershell
.\v13.cmd abliterated
```

[Setup](#before-you-start) · [Local API](#4-call-the-local-api) · [Tuning](#measure-and-tune-the-original-model) · [Troubleshooting](#troubleshooting)

## Before you start

- Use Windows x64 and Python 3.9 or newer as `python`. The examples use PowerShell unless marked Bash. Run one setup path at a time.
- The development machine has 64 GiB RAM, a GeForce RTX 3060 Ti with 8 GiB VRAM and an external SSD. Actual speed depends heavily on storage, memory pressure and prompt length. Leave space for Windows and keep the models outside the repository.
- This repository contains source code. Obtain the weights separately and review the terms for your chosen checkpoint. Download all parts of **one** matching conversion. Keep their original filenames. The original conversion alone is about 244 GB.
- After extracting the ZIP, open the folder containing `v13.cmd`. For example, use `Set-Location E:\Gateway-V13`. A Git clone can live in a differently named directory.

From the folder containing `v13.cmd`, verify your working directory and Python installation.

```powershell
Test-Path .\v13.cmd
python --version
```

If the first command returns `False`, change to the directory containing the launcher before continuing.

## Original Qwen

### 1. Install the Windows build tools

Install [Rust with rustup](https://rustup.rs/), [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/downloads/) with Desktop development with C++ and the Windows SDK, and the [Windows Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows). Use an AVX2, FMA and F16C capable CPU and a Vulkan-capable GPU with its driver. Reopen PowerShell after installation.

```powershell
rustup toolchain install stable-x86_64-pc-windows-msvc
python --version
```

### 2. Point Gateway at the files

Download the [LLM2EXE conversion](https://huggingface.co/andrea-ardenti/Qwen3.5-397B-A17B-LLM2EXE). Put `qwen35-397b-base.gguf` and all six files from `qwen35-397b-00001-of-00006.l2ex` through `qwen35-397b-00006-of-00006.l2ex` in the same directory.

```powershell
$env:GATEWAY_MODEL = 'E:\Gateway\models\Qwen3.5-397B-LLM2EXE'
.\v13.cmd build
```

Change the directory above for a custom install. The value applies to this PowerShell session. The build compiles Rust, C and Vulkan shaders, runs tests and checks the model layout. Run `.\v13.cmd check` to repeat the GPU and layout checks. A passing layout check does not verify every weight.

### 3. Ask a question

```powershell
.\v13.cmd regular --ram 36 --tokens 128 --prompt "How does a mixture-of-experts model choose its experts?"
```

The response streams to the terminal. The process exits after the turn. `--ram` sets an upper limit in GiB for the expert cache. Gateway can reduce it to preserve headroom. For a persistent local service, run the following and keep that window open.

```powershell
.\v13.cmd serve --ram 36
```

The local API listens at `http://127.0.0.1:8091/v1`. Stop it with Ctrl+C before benchmarking or switching models.

### 4. Call the local API

Leave `serve` running. In a **second PowerShell window**, check which model is available, then send a short request.

```powershell
$base = 'http://127.0.0.1:8091/v1'
Invoke-RestMethod -Uri "$base/models"

$body = @{
    model = 'qwen3.5-397b'
    messages = @(
        @{ role = 'user'; content = 'Give me three names for a weather app.' }
    )
    max_tokens = 64
    stream = $false
    chat_template_kwargs = @{ enable_thinking = $false }
} | ConvertTo-Json -Depth 6

$reply = Invoke-RestMethod -Method Post -Uri "$base/chat/completions" -ContentType 'application/json' -Body $body
$reply.choices[0].message.content
```

This example waits for the complete answer. For a follow-up, include the earlier user and assistant messages in the next request. The server binds to the local machine and uses one slot. Keep it on loopback.

## Abliterated Qwen

### 1. Prepare Ubuntu and llama.cpp

Use WSL 2 with Ubuntu-24.04, a working NVIDIA Windows driver and a CUDA build of [llama.cpp](https://github.com/ggml-org/llama.cpp). This path skips the Windows Rust and Vulkan build. Check the distribution name and GPU from PowerShell.

```powershell
wsl.exe --list --verbose
wsl.exe -d Ubuntu-24.04 -- nvidia-smi
```

The launcher selects Ubuntu explicitly even when Docker Desktop is the default. To select another installed Ubuntu distribution set `$env:GATEWAY_DISTRO` to the name shown in the list.

Already have a CUDA `llama-cli`? Skip the build below. Otherwise, with Git, CMake, a C++ compiler and the CUDA toolkit including `nvcc` installed, run these commands **inside Ubuntu**.

```bash
git clone https://github.com/ggml-org/llama.cpp.git "$HOME/llama.cpp"
cmake -S "$HOME/llama.cpp" -B "$HOME/llama.cpp/build-gateway-cuda" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$HOME/llama.cpp/build-gateway-cuda" --target llama-cli --parallel 3
```

### 2. Check the model and GPU

The example uses the [Huihui abliterated GGUF conversion](https://huggingface.co/nicolasmatta1/Huihui-Qwen3.5-397B-A17B-abliterated-GGUF). Place all 21 Q3_K parts together for this example. The bundled script starts with the following file.

```text
/mnt/e/Gateway/models/Qwen3.5-397B-Abliterated/Q3_K-GGUF/Q3_K-GGUF-00001-of-00021.gguf
```

Back in PowerShell, run the check before loading weights.

```powershell
.\v13.cmd abliterated --check
```

This lists the CUDA device and checks that each shard exists and is nonempty. For custom paths, pass Linux paths for both the executable and the first shard. Repeat the options when launching.

```powershell
$cli = '/opt/llama.cpp/build/bin/llama-cli'
$part = '/mnt/e/models/Q3_K-GGUF-00001-of-00021.gguf'
.\v13.cmd abliterated --engine "$cli" --model "$part" --check
.\v13.cmd abliterated --engine "$cli" --model "$part"
```

### 3. Start a conversation

```powershell
.\v13.cmd abliterated
```

Wait for `>`, type your question, then press Enter. You can ask follow-ups in the same session. Use `/clear` to reset the conversation or `/exit` to quit on compatible llama.cpp builds. The bundled script starts without a preset question. It leaves any older launcher on your drive untouched.

To open with a question or change the generation limit, use these options.

```powershell
.\v13.cmd abliterated --tokens 512 --ctx 2048 --layers 8 --prompt "Explain how a compiler works."
```

If your engine supports `--reasoning`, add `--thinking on` or `--thinking off`. The default is automatic. The launcher keeps MoE experts on CPU. Lower `--layers` if GPU memory runs out.

From **Ubuntu Bash** in the repository root, use `bash ./abliterated.sh` instead of a Windows command file.

## Measure and tune the original model

Stop the server first. Run the following in PowerShell from the repository root. Start with a short comparison before committing to a multi-run tuning session.

```powershell
.\v13.cmd doctor --ram 36
.\v13.cmd compare --mode smart --ram 36 --tokens 32
.\v13.cmd history
```

The comparison runs a control and a candidate with the same prompt and resource settings. Check `same` first. A false value means the generated token IDs diverged. If they match, compare `tps` for generation speed, `prompt_s` for startup cost after model loading and `wait_per_step` for time spent waiting on storage per decode step. A 32-token output normally has 31 decode steps because prompt processing produces the first token.

For a stronger check, add `--confirm` to repeat the pair in reverse order. Try a fresh prompt so the result reflects more than one familiar answer.

```powershell
.\v13.cmd compare --mode smart --ram 36 --tokens 64 --confirm --prompt "Explain how a database index speeds up a query."
```

To tune for code generation, run the tuner and then reuse its workload name and budget.

```powershell
.\v13.cmd tune --workload code --ram 36 --tokens 32
.\v13.cmd regular --workload code --ram 36 --tokens 256 --prompt "Write a JavaScript function that groups orders by month."
```

The tuner tests several configurations and repeats the best matching candidate against the control. If no setting qualifies, it retains the control. A change in the available RAM can change the actual cache size and prevent profile reuse.

| Option | Original model behavior |
|---|---|
| `--model` | Override the model directory for this command. For build and check, use `GATEWAY_MODEL`. |
| `--ram 36` | Cap the expert cache at 36 GiB. Allowed range is 8–40 GiB. |
| `--tokens 128` | Limit CLI output. Allowed range is 9–2048 tokens. |
| `--readers 2` | Use 1–4 parallel source readers. |
| `--pf 4` | Set prefetch depth from 0 to 8. Zero disables prefetch. |
| `--workload general` | Choose `general`, `code` or `analysis` for workload history and tuning. |
| `--mode off` | Select the control explicitly. Vulkan can still initialize. |
| `--mode smart` | Enable reuse-aware eviction and adjusted read scheduling. |

See the [performance guide](docs/performance.md) for optional second-SSD packs. Experimental draft verification, GPU expert computation and mixed precision can change output. Keep a matching control run before drawing performance conclusions.

## Troubleshooting

On Windows, use `.\v13.cmd --help` after building the regular backend. For the Ubuntu launcher, run `.\v13.cmd abliterated --help`.

| Symptom | What to check |
|---|---|
| PowerShell cannot find the launcher | Open the directory containing `v13.cmd`. In Bash use the shell script. |
| Ubuntu cannot see E: | Select Ubuntu explicitly and check `ls /mnt/e`. Verify the drive is attached before launching WSL. |
| GPU unavailable | Use the check command for your selected backend. CUDA and Vulkan have separate requirements. |
| The first response takes minutes | Prompt processing and generation have separate timings. Check SSD wait time and close other memory-heavy applications. |
| Token mismatch during comparison | Inspect the divergence JSON. Gateway rejects the speed verdict when token IDs differ. |

[Performance guide](docs/performance.md) · [Development and tests](CONTRIBUTING.md) · [Release notes](CHANGELOG.md)

The original backend writes local benchmark results, prompts and token traces under `state13/`. Keep that directory private. Use the supplied ignore rules and review staged files before sharing.

## Development

Run the model-free test suite on a supported Linux machine with Rust, GCC, OpenMP and Python installed.

```bash
bash check-source.sh
```

These tests exercise CPU kernels, synthetic storage, command routing and a simulated CUDA launcher. Real GPU inference requires a local checkpoint and the hardware checks above.

## Credits and licenses

Gateway is released under the [MIT license](LICENSE). The modified [LLM2EXE](https://github.com/andreaardenti/LLM2EXE) sources retain [Andrea Ardenti’s MIT license](LLM2EXE/LICENSE). The external llama.cpp installation and model weights are distributed separately under their own terms. Older version notes describe earlier launchers. Use this README for v1.3.
