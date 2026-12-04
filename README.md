# Qwen Station q27 (`engine/q27` preview)

Run **Qwen4 35B A3B** or **Qwen3.8 27B** on a single **RTX 5090**. Qwen Station starts the matching native
engine on Windows or Linux. Qwen4 uses llama.cpp and Qwen3.8 uses [q27](https://github.com/mkyt/qwen3-27b-5090).

> **Preview branch (`engine/q27`):** This edition ships as a separate Pre-Release (`v3.0.0-q27.13`) and installs side-by-side with Qwen Station 2.x (vLLM) under separate app, config, and data folders (`Qwen Station q27`, `%LOCALAPPDATA%\QwenStation-q27`, `~/.config/qwen-station-q27`). Existing local Gittensor NVFP4 weights are reused automatically.

## Features

### Qwen4 35B A3B

Open **Models** and select a quantization. All four default to **Coding**, which dedicates the native
**1,048,576-token context** to a single request. A 32,768-token output budget leaves up to 1,015,808
tokens for the formatted conversation, including system instructions, tool definitions and chat markers.
On hosts with spare system RAM, select **Settings → Qwen4 context profile → Coding in system RAM**
to load the n-gram embedding table and CPU expert weights into host memory at startup. The active NVFP4 KV cache
stays on the GPU. Requests from other agents queue while that slot is in use. Cold prefills near the limit take several
minutes on this hardware. Use streaming for interactive clients and allow long first-token timeouts.
The server sends SSE keepalives during prefill. Reusing the same conversation prefix reduces wait time.
OpenCode registration allows queued requests to wait up to six hours for response headers and preserves an explicitly configured header timeout.
[Measured cold and warm performance](docs/engine-notes.md#qwen4-35b-a3b-on-rtx-5090)

For parallel coding agents, keep the desired Qwen4 quantization selected and choose **Settings → Quick setup → Multi-Agent**. Save and restart the model. The **Coding with agent slots** profile offers up to four concurrent requests on one RTX 5090. The main agent and its workers use the same API model ID and each sends its own conversation. They share one 1,048,576-token KV pool. A single conversation can use all available cells. Additional requests queue when all slots are busy. The CLI equivalent is `--qwen4-profile coding-agents --slots 4`.

Station also recognizes an externally started Basalt Qwen4 NVFP4 server on its API port. The dashboard reads Basalt's actual runtime, context, KV dtype and live metrics. On a single RTX 5090 it decoded at 302 tok/s near one million tokens, with a reproducible exact-code retrieval failure on that test. [Windows and Linux Basalt agent setup](docs/engine-notes.md#basalt-agent-runtime-for-windows-and-linux) · [Speed and quality comparison](docs/engine-notes.md#basalt-on-one-rtx-5090)

| Quantization | Model files on SSD¹ | API model ID | CLI `--weights` |
| --- | ---: | --- | --- |
| Q4_K_M | 38.2 GB | `qwen4-35b-a3b` | `qwen4` |
| Q6_K | 53.9 GB | `qwen4-35b-a3b-q6-k` | `qwen4-q6` |
| Q8_0 | 62.3 GB | `qwen4-35b-a3b-q8-0` | `qwen4-q8` |
| NVFP4 | 43.5 GB | `qwen4-35b-a3b-nvfp4` | `qwen4-nvfp4` |

¹ Decimal GB per selection, including its MTP head and vision projector. All four together use 194.1 GB.
Setup downloads the selected GGUFs on demand. Q4/Q6/Q8 share the vision projector. Q6/Q8 also share an MTP head.
The NVFP4 conversion preserves all 120 calibrated NVFP4 expert tensors and their scales from RadixArk.
It includes its own vision projector, an embedded MTP head and a separate FP8 n-gram table.
[Original NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [Pinned NVFP4 GGUF](https://huggingface.co/noctem-alveare/Qwen4-35B-A3B-NVFP4-GGUF/tree/7be71327d21bf4fbcf41d3dd3f917768d56d7565)
Use a local SSD and an NVIDIA driver with CUDA 13.5 support. The default Coding profile memory-maps the n-gram
embedding table from SSD so the OS can cache active pages in RAM. Coding keeps selected expert layers in RAM. When free VRAM falls, it moves more experts to the CPU to preserve the full context. [Pinned GGUF files](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF-old/tree/139730111990ae9f6dee8c4660d15a3b7a127c95) · [Qwen Station CUDA runtime](https://github.com/mfgAkilae/QwenStation/releases/tag/v3.0.0-q27.10)

Chat, tools and images use the configured OpenAI-compatible endpoint. Vision follows the Station setting.
**Settings → Qwen4 context profile** also offers **Throughput** for shorter requests. With one slot it
offers 131,072 tokens on Q4/NVFP4 and 65,536 on Q6/Q8. Two slots each receive half. Throughput supports MTP.
All four profiles store keys and values in NVFP4 on the GPU, including the MTP draft cache when used. At the native context limit the attention cache uses 5,760 MiB and the indexer uses another 1,440 MiB. The available CLI profiles are
`coding`, `coding-ram`, `coding-agents` and `throughput`, selected with `--qwen4-profile`. For a headless installation, run the launcher with
`--weights qwen4-q6 --setup --no-window`, substituting the desired key from the table.

### Qwen3.8 27B on q27

| Feature | What you get |
|---|---|
| **100% Native on Windows & Linux** | Zero WSL, zero Docker, zero JIT kernel compilation. The prebuilt `q27.dll` (Windows) and `libq27.so` + `libcudart.so.13` (Linux) are bundled directly inside the single release file. |
| **Blazing decode & prefill speed** | With Gittensor NVFP4 + DSpine Block 16 on RTX 5090: **481–545 tok/s** greedy decode, **505 tok/s** at T=1.0 sampling (up to 814 tok/s on repetitive code), **12.8K tok/s** 33K prefill, **8.6K tok/s** 129K prefill, **0.22 s** warm 129K TTFT. |
| **Full 262K context with ~7 GiB VRAM spare** | Uses only **24.8 GiB VRAM** with a **448,640-token** NVFP4 KV cache pool — 262K fits comfortably alongside a Windows/Linux desktop. |
| **15–30 second startup** | No TorchInductor or FlashInfer kernel compilation on first boot. |
| **Host-streamed Vision (0 VRAM cost)** | Image & video inputs via `VISION=host` stream the vision tower from ~1 GB pinned host RAM with zero VRAM or context penalty. |
| **Up to 8 batched request slots** | Native batched speculative decoding for up to 8 concurrent requests sharing the KV pool. |
| **Main session first & Subagent model (0 extra VRAM)** | Optional `main_first` mode serves `qwen38-gittensor-dflash-subagent` on the same loaded weights with its own context window (Auto beside main or explicit 32K–262K cap). Subagents yield slots and KV pages to the main session via `q27`'s 4 GiB RAM state cache. |
| **OpenAI & Anthropic APIs** | `http://127.0.0.1:8000/v1` (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/models`). Optional LAN sharing + API key (`Bearer` / `x-api-key`). |
| **Drop-in coding agent support** | Keeps model ID `qwen38-gittensor-dflash` (plus `qwen38-gittensor-dflash-subagent`) for T3 Code, OpenCode, Pi, DeepSeek Harness, and VS Code Copilot. |
| **Selectable & specialized models** | Default: Gittensor NVFP4 + DSpine Block 16. Dedicated 1-click **Specialized models** panel on the dashboard to download & load verified NVFP4 variants (`Whitehat Cybersecurity`, `Huihui Abliterated (Update 3)`, `OrcaRouter Uncensored`, `AEON Ultimate Mixed`) or switch back to `Gittensor NVFP4` / `gdnfp4`. |
| **1-click SHA-256 auto-updater** | Checks GitHub Releases in the background (toggleable in Settings + manual **Check now**), shows an update banner when a newer `q27` release is out, verifies the downloaded `.exe` / `.AppImage` against its `.sha256` sidecar, and restarts cleanly without touching models or settings. |

## Head-to-Head Benchmark (RTX 5090, 262K Context)

Measured on the same RTX 5090 (Windows 11, 262,144 context, NVFP4 KV, same `gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090` weights):

| Metric | Qwen Station 2.2.0 (vLLM 0.32 + DFlash2, WSL2) | Qwen Station 3.0.0-q27.1 (q27 0.8.1 + DSpine-b16, Native) | Delta |
|---|---:|---:|---:|
| Short decode (greedy, mean 3 prompts) | 274–393 tok/s | **481–545 tok/s** | **+55% to +75%** |
| Sampling decode (`T=1.0, top_p=0.95`) | ~290–350 tok/s | **505 tok/s** | **+45% to +74%** |
| Cold prefill @ 33K tokens | ~7,500 tok/s | **12,800 tok/s** | **+70%** |
| Cold prefill @ 129K tokens | ~4,060 tok/s | **8,600 tok/s** | **+112%** |
| Warm TTFT @ 129K tokens (prefix hit) | ~1.2 s | **0.22 s** | **5.4x faster** |
| Peak VRAM with 262K context | ~30.5 GiB | **24.8 GiB** (448K KV pool) | **-5.7 GiB** |
| Cold startup time | 45–150 s | **~15–25 s** | **~4x faster** |
| 8-task real Python coding suite | 8/8 first-try | **8/8 first-try** (up to 814.6 tok/s) | Parity |
| 5-needle retrieval @ 244K context | 5/5 exact | **5/5 exact** (40.36 s) | Parity |

## Requirements

- **GPU:** NVIDIA RTX 5090 (Blackwell `sm_120`, 32 GB) with a current NVIDIA driver.
- **Disk space:** For Qwen4, allow the selected model size above plus 2 GiB for runtime setup on a local SSD. The default Qwen3.8 installation needs 28 GB free.
- **Windows:** Windows 11 or Windows 10 21H2+. **No WSL, no Docker, no Visual Studio required.**
- **Linux:** x86_64 with glibc 2.38+ (Ubuntu 24.04+, Debian 13+, Fedora 39+, Arch, etc.). **No Docker, no compiler, no Python, no root rights required.**

## Install on Windows

1. Download `Qwen-Station-Setup-3.0.0-q27.13.exe` from the [Pre-Release page](https://github.com/mfgAkilae/QwenStation/releases/tag/v3.0.0-q27.13) and run it.
2. Choose the folder (default `<drive>:\QwenStation-q27`) and click **Set up** for the default Qwen3.8 profile. For a Qwen4-only installation, choose the quantization in **Models** or start the installer with `--weights qwen4-q6 --setup`.
   - The default Qwen3.8 setup unpacks the bundled native `q27 0.8.1` engine (`q27.dll` + standalone Python) into `<folder>\engine\q27\`.
   - Automatically copies existing local Gittensor NVFP4 weights if found (e.g. from Qwen Station 2.x), otherwise downloads from Hugging Face with resumable SHA256 verification.
   - Downloads the pinned DSpine Block 16 drafter (4.05 GB).
   - Installs the app into `%LOCALAPPDATA%\Programs\Qwen Station q27` with its own Start Menu / Desktop shortcuts and uninstall entry.

## Install on Linux

1. Download `Qwen-Station-3.0.0-q27.13-x86_64.AppImage` from the [Pre-Release page](https://github.com/mfgAkilae/QwenStation/releases/tag/v3.0.0-q27.13).
2. Make it executable and start it:

   ```sh
   chmod +x Qwen-Station-3.0.0-q27.13-x86_64.AppImage
   ./Qwen-Station-3.0.0-q27.13-x86_64.AppImage
   ```

   On headless servers or containers without FUSE, run once with `--appimage-extract-and-run --setup`. Add `--weights qwen4-q6` for Qwen4 Q6_K.
   - Installs into `~/.local/share/qwen-station-q27/app` with command `~/.local/bin/qwen-station-q27` and desktop entry.
   - Bundles standalone Python 3.12, `libq27.so`, `libcudart.so.13`, and all 5 Python runtime dependencies (`tokenizers`, `jinja2`, `llguidance`, `markupsafe`, `pillow`).
   - Automatically symlinks existing local Gittensor weights from `~/.local/share/qwen-station/models/` or `/opt/qwen-station/models/` if present; otherwise downloads with resumable SHA256 verification.

## Qwen3.8 Main Session First & Subagent Model

Click **Settings → Quick setup → Multi-Agent** or toggle **Settings → Subagents & slots → Main session first** (or run `--slots 2 --main-first`) when your coding agent spawns subagents:

- **Single loaded model, zero extra VRAM:** Both `qwen38-gittensor-dflash` (main session) and `qwen38-gittensor-dflash-subagent` (subagents) share the same 15.05 GiB weights and the same NVFP4 KV pool (~448K tokens on RTX 5090).
- **Separate context window for subagents:** Choose **Auto (beside main)** — which gives subagents the remaining KV pool beside a full 262K main session (~160K on a typical desktop RTX 5090, at least 65K) — or pick an explicit cap (`32K`, `65K`, `98K`, `131K`, `196K`, `262K`) so subagents compact earlier.
- **Main-session priority & preemption:** Main-session requests jump ahead of waiting subagents in the queue, prefill first, and preempt running subagents to `q27`'s 4 GiB RAM prefix state cache if slots or KV pages are full — resuming the subagent right where it stopped once room frees up.
- **Automatic agent registration:** Registered alongside the main model in OpenCode, Pi, T3 Code, DeepSeek Harness, and VS Code Copilot (e.g. `vllm/qwen38-gittensor-dflash-subagent`). Turning `main_first` off keeps the alias active at full context so existing subagent configs never break.

## Configuration & CLI

Settings live in `%LOCALAPPDATA%\QwenStation-q27\qwen-station.json` (Windows) or `~/.config/qwen-station-q27/qwen-station.json` (Linux):

```json
{
  "preset": "262k",
  "weights": "gittensor",
  "spec": "dspine",
  "kv_cache": "nvfp4",
  "slots": 2,
  "main_first": true,
  "subagent_context": 0,
  "vision": true,
  "fit_context": true,
  "api_host": "127.0.0.1",
  "api_port": 8000,
  "station_port": 8010,
  "close_action": "stop",
  "autostart": true,
  "agents": []
}
```

CLI examples:

```sh
Qwen-Station-q27.exe --preset 262k --slots 2 --main-first --subagent-context 131072
qwen-station-q27 --no-window --api-host 0.0.0.0 --slots 2 --main-first
qwen-station-q27 --check
qwen-station-q27 --uninstall
```

## Building from Source

- **Windows:** `.\build-exe.ps1 -Release` (downloads & SHA256-verifies pinned `qwen3-27b-5090-v0.8.1-windows-x64.zip`, runs unit tests, builds `dist\Qwen-Station-Setup-3.0.0-q27.13.exe` + `.sha256`).
- **Linux (or WSL2):** `python3 build-linux.py` (downloads & SHA256-verifies standalone Python 3.12, AppImage runtime, and the 12 pinned OCI layers from `ghcr.io/mkyt/qwen3-27b-5090:0.8.1` via pure Python HTTPS — no Docker required — runs tests, builds `dist/Qwen-Station-3.0.0-q27.13-x86_64.AppImage` + `.sha256`).

## Credits & License

- **Qwen Station** is licensed under the MIT License ([LICENSE](LICENSE)).
- **q27 Engine** (`mkyt/qwen3-27b-5090 v0.8.1`) by [mkyt](https://github.com/mkyt/qwen3-27b-5090), licensed under the MIT License. Bundled third-party license notices are preserved inside the unpacked `q27/` runtime directory.
- **Qwen4:** [Qwen4 35B A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [llama.cpp license](https://github.com/ggml-org/llama.cpp/blob/b12977/LICENSE).
- **Qwen3.8 weights:** `gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090`, `juzbox/Qwen3.8-27B-NVFP4-GDN`, `tencent/Qwen3.8-27B-DSpine-b16`, `incoai/Qwen3.8-27B-DFlash2`.
