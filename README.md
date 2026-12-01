# Qwen Station q27 (`engine/q27` preview)

One file that installs and runs **Qwen3.8 27B** natively on a single **RTX 5090** using the custom CUDA/C++
[**q27** (`mkyt/qwen3-27b-5090 v0.8.1`)](https://github.com/mkyt/qwen3-27b-5090) engine — **no WSL, no Docker, no compiler, and no root rights** on either Windows or Linux.

> **Preview branch (`engine/q27`):** This edition ships as a separate Pre-Release (`v3.0.0-q27.9`) and installs side-by-side with Qwen Station 2.x (vLLM) under separate app, config, and data folders (`Qwen Station q27`, `%LOCALAPPDATA%\QwenStation-q27`, `~/.config/qwen-station-q27`). Existing local Gittensor NVFP4 weights are reused automatically.

## Features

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
- **Disk space:** ~22 GB total (~18 GB model + ~4 GB DSpine drafter + ~120 MB runtime), at least 28 GB free on a local SSD.
- **Windows:** Windows 11 or Windows 10 21H2+. **No WSL, no Docker, no Visual Studio required.**
- **Linux:** x86_64 with glibc 2.38+ (Ubuntu 24.04+, Debian 13+, Fedora 39+, Arch, etc.). **No Docker, no compiler, no Python, no root rights required.**

## Install on Windows

1. Download `Qwen-Station-Setup-3.0.0-q27.9.exe` from the [Pre-Release page](https://github.com/mfgAkilae/QwenStation/releases/tag/v3.0.0-q27.9) and run it.
2. Choose the folder (default `<drive>:\QwenStation-q27`) and click **Set up**.
   - Unpacks the bundled native `q27 0.8.1` engine (`q27.dll` + standalone Python) into `<folder>\engine\q27\`.
   - Automatically copies existing local Gittensor NVFP4 weights if found (e.g. from Qwen Station 2.x), otherwise downloads from Hugging Face with resumable SHA256 verification.
   - Downloads the pinned DSpine Block 16 drafter (4.05 GB).
   - Installs the app into `%LOCALAPPDATA%\Programs\Qwen Station q27` with its own Start Menu / Desktop shortcuts and uninstall entry.

## Install on Linux

1. Download `Qwen-Station-3.0.0-q27.9-x86_64.AppImage` from the [Pre-Release page](https://github.com/mfgAkilae/QwenStation/releases/tag/v3.0.0-q27.9).
2. Make it executable and start it:

   ```sh
   chmod +x Qwen-Station-3.0.0-q27.9-x86_64.AppImage
   ./Qwen-Station-3.0.0-q27.9-x86_64.AppImage
   ```

   On headless servers or containers without FUSE, run once with `--appimage-extract-and-run --setup`.
   - Installs into `~/.local/share/qwen-station-q27/app` with command `~/.local/bin/qwen-station-q27` and desktop entry.
   - Bundles standalone Python 3.12, `libq27.so`, `libcudart.so.13`, and all 5 Python runtime dependencies (`tokenizers`, `jinja2`, `llguidance`, `markupsafe`, `pillow`).
   - Automatically symlinks existing local Gittensor weights from `~/.local/share/qwen-station/models/` or `/opt/qwen-station/models/` if present; otherwise downloads with resumable SHA256 verification.

## Main Session First & Subagent Model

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

- **Windows:** `.\build-exe.ps1 -Release` (downloads & SHA256-verifies pinned `qwen3-27b-5090-v0.8.1-windows-x64.zip`, runs unit tests, builds `dist\Qwen-Station-Setup-3.0.0-q27.9.exe` + `.sha256`).
- **Linux (or WSL2):** `python3 build-linux.py` (downloads & SHA256-verifies standalone Python 3.12, AppImage runtime, and the 12 pinned OCI layers from `ghcr.io/mkyt/qwen3-27b-5090:0.8.1` via pure Python HTTPS — no Docker required — runs tests, builds `dist/Qwen-Station-3.0.0-q27.9-x86_64.AppImage` + `.sha256`).

## Credits & License

- **Qwen Station** is licensed under the MIT License ([LICENSE](LICENSE)).
- **q27 Engine** (`mkyt/qwen3-27b-5090 v0.8.1`) by [mkyt](https://github.com/mkyt/qwen3-27b-5090), licensed under the MIT License. Bundled third-party license notices are preserved inside the unpacked `q27/` runtime directory.
- **Model weights:** `gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090`, `juzbox/Qwen3.8-27B-NVFP4-GDN`, `tencent/Qwen3.8-27B-DSpine-b16`, `incoai/Qwen3.8-27B-DFlash2`.
