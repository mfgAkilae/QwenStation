# Engine Notes (`q27` Native Edition)

Technical architecture and benchmark measurements for the `engine/q27` branch (`Qwen Station 3.0.0-q27.1`).

## The Stack

| Component | Pin | Notes |
|---|---|---|
| Inference engine | `mkyt/qwen3-27b-5090 v0.8.1` (`q27.dll` / `libq27.so`) | Custom C++/CUDA engine built specifically for Qwen3.8 27B on Blackwell (`sm_120`, RTX 5090). MIT license. |
| Default target weights | `gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090` @ `5b7a687fc8211a5d631c8ca6a593dd37eb26ce33` | Same NVFP4 checkpoint as Qwen Station 2.x (15.05 GiB on device); reused locally when present. |
| Optional target weights | `juzbox/Qwen3.8-27B-NVFP4-GDN` @ `3e686408cf61c2b579c67ab21696c9fc94e41e25` | GPTQ NVFP4 GDN projections + FP8 attention (19.2 GB on disk). |
| Default drafter | `tencent/Qwen3.8-27B-DSpine-b16` @ `5f54174d301dbca65d9aa4448dc47e56732d9a12` | Adaptive 4–16 token speculative blocks (4.05 GB). |
| Optional drafter | `incoai/Qwen3.8-27B-DFlash2` @ `015e795645c74b1a0eeef3b570031fb62e769bc5` | Fixed 8-token speculative blocks (4.05 GB). |
| KV cache | NVFP4 (default, ~58K tok/GiB) or FP8 (~33K tok/GiB) | 64-token pages with automatic prefix caching and 4 GiB host state cache. |
| Vision | `VISION=host` (default) or `VISION=off` | Streams the vision tower from pinned host RAM (~1 GB RAM, 0.0 GiB VRAM). |

## Packaging Design (Zero WSL, Zero Docker)

- **Windows:** `build-exe.ps1` bundles the SHA256-verified `qwen3-27b-5090-v0.8.1-windows-x64.zip` (`86da65cd3d88...`) directly inside `Qwen-Station-Setup-3.0.0-q27.1.exe`. Setup unpacks it once into `<location>\engine\q27\`, avoiding PyInstaller multiprocessing freeze edge cases and Windows `MAX_PATH` DLL load failures (`Q27_LIB` and `Q27_DRAFT_VOCAB` are passed explicitly by `q27_runner.py`).
- **Linux:** `build-linux.py` fetches the 12 pinned OCI layers (23.3 MB compressed total) from `ghcr.io/mkyt/qwen3-27b-5090:0.8.1` over standard HTTPS (anonymous OCI Registry v2 token, zero Docker daemon required), extracts `libq27.so`, `libcudart.so.13*`, the Python frontend, and the 5 Python 3.12 runtime packages (`tokenizers`, `jinja2`, `llguidance`, `markupsafe`, `pillow`) into the AppImage alongside `python-build-standalone` 3.12.16. `AppRun` exports `LD_LIBRARY_PATH="$here/q27/lib:..."`.
- **Wrapper (`q27_runner.py`):** Launches upstream `frontend/server.py` unmodified while binding Qwen Station's `models/` directory (patching `qwen27b.paths.snapshot` before `launch.py` imports it) and enforcing optional `QWEN_STATION_API_KEY` authentication (`Authorization: Bearer` / `x-api-key`) via constant-time `hmac.compare_digest`.

## Measured RTX 5090 Performance

Measured on RTX 5090 (32 GB, Windows 11, native `q27 v0.8.1`, `gittensor` NVFP4 + `DSpine-b16`, `KV_DTYPE=nvfp4`, `MAX_TOKENS=262144`):

- **VRAM footprint:** 24.8 GiB total (weights 15.045 GiB, KV pool 7,010 pages = 448,640 tokens, sequence state 0.69 GiB, activations 1.38 GiB).
- **Greedy short decode:** 481–545 tok/s.
- **Sampling decode (`T=1.0, top_p=0.95`):** 505 tok/s.
- **Cold prefill:** 12,800 tok/s at 33K tokens; 8,600 tok/s at 129K tokens.
- **Warm TTFT (prefix cache hit):** 0.22 s at 129K tokens.
- **Correctness:** 8/8 first-try on the Python coding suite (up to 814.6 tok/s) and 5/5 exact retrieval on the 244K-token multi-needle test (40.36 s).
