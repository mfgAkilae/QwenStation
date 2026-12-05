# Engine Notes (`q27` Native Edition)

Technical architecture and benchmark measurements for the `engine/q27` branch (`Qwen Station 3.0.0-q27.1`).

## Qwen3.8 stack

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

## Qwen4 35B A3B on RTX 5090

Measured on 2026-12-04 with Windows 11, a GeForce RTX 5090 32 GB, NVIDIA driver 621.40, a Ryzen 9 9950X3D and Qwen Station’s llama.cpp b12977 CUDA 13.5 build.

### Coding profile

Each quant serves one request with the model's native 1,048,576-token window. Input and generated tokens
share that window. The standard coding-agent configuration sets a 32,768-token output budget.
The GPU holds the KV cache (NVFP4 keys and values, including the indexer keys). The CPU handles the vision projector and the experts
in the layers listed below. MTP is disabled. Each profile uses eight context checkpoints. The microbatch and CPU expert split were compared at the full native window using the same 16K input.

The cold test sent a synthetic Python repository through the chat API. Three independent random revision
IDs were defined near 7%, 51% and 93% of the input. Each response had to reproduce all three in order.
The request reserved 32,768 tokens for output. Both requests used greedy decoding with reasoning disabled. These measurements cover retrieval on this workload.
The warm follow-up asked for a different Python function at 34% of the same snapshot. Its parsed syntax tree had to match the original implementation.

| Quant | CPU expert layers / 40 | Microbatch | Actual input tokens | Correct IDs | Cold time | Cold prefill tok/s | Decode tok/s at depth | Warm follow-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 18 | 2048 | 1,015,436 | 3/3 | 6.5 min | 2656.4 | 26.3 | 3.4 s |
| Q6_K | 24 | 2048 | 1,015,512 | 3/3 | 9.7 min | 1785.6 | 22.7 | 3.5 s (wrong constants) |
| Q8_0 | 31 | 2048 | 1,015,417 | 3/3 | 14.4 min | 1185.0 | 19.7 | 4.1 s |
| NVFP4 | 18 | 2048 | 1,015,516 | 3/3 | 6.1 min | 2773.2 | 24.1 | 3.1 s |

Q6_K retrieved all three revision IDs but copied the wrong constants when asked for the function by name. A separate run used the same snapshot and seed and added the source path to the follow-up prompt. That follow-up also returned incorrect constants in 4.09 s. At 524,234 input tokens it returned both the IDs and the exact function from its name alone. In the name-only run Q6 returned the body of the immediately preceding function, normalize_5145, under the requested name normalize_5146. With the path it copied the body of normalize_5157.

NVFP4 was also tested on the same 1,015,512-token snapshot as Q6 (seed 57). It retrieved 3/3 revision IDs. Its name-only function follow-up did not match the original syntax tree (2.88 s). Both variants returned the same preceding function body.

With at least 28 GiB of free VRAM before launch, CPU expert tensors occupy 8.17 GiB for Q4, 14.77 GiB for Q6, 24.70 GiB for Q8 and 7.17 GiB for NVFP4. These figures come from the tensors in the selected GGUF layers. The embedding table, projector and runtime buffers use additional memory. Under VRAM pressure Station assigns more expert layers to the CPU. When all 40 expert layers move to the host it also reduces the prefill microbatch to 128, keeping the native context. Q4_K_M, Q6_K, Q8_0 and NVFP4 each returned the correct short arithmetic answer with that placement and the 1,048,576-token window configured. The full-depth retrieval results in the table used the larger microbatch. The measured NVFP4 run used 18 CPU expert layers. Its baseline with at least 28 GiB free is 17.

The full attention cache uses 5,760 MiB (2,880 MiB each for keys and values). The indexer stores keys only and uses another 1,440 MiB. The same allocation with Q8_0 keys and Q4_0 values used 11,040 MiB.

The runs used seeds 41 (Q4), 57 (Q6), 73 (Q8) and 89 (NVFP4). To reproduce the Q4 cold request and immediate follow-up, run

```sh
python tools/bench_context.py --model qwen4-35b-a3b --input-tokens 1015500 --seed 41
```

Use the selected quantization’s model ID and seed to reproduce another row. Add `--file-path` to include the path in the follow-up prompt.

### Coding in system RAM

Select **Coding in system RAM** in Settings or pass `--qwen4-profile coding-ram`. This profile keeps the native 1,048,576-token window, one slot, NVFP4 attention keys and values, NVFP4 indexer keys, and the same weights. The initial read still comes from the model files. The server loads the entire n-gram embedding table and CPU expert weights into host memory at startup using `--load-mode none --lazy-mode off`. For NVFP4, the driver reported a 25.48 GiB CUDA host model buffer with 14 CPU expert layers. The active main and indexer KV buffers occupy 7.03 GiB on the 5090. The host prompt cache can grow to 24 GiB when switching between conversations. Allow room for the runtime, the operating system and other applications in addition to the model buffers.

The Windows benchmark used a Ryzen 9 9950X3D, a single 32 GiB RTX 5090 and 248 GiB system RAM. `tools/bench_context.py --input-tokens 1015500 --seed 89` produced 1,015,516 formatted input tokens and reserved 32,768 output tokens. The cold request retrieved exact revision IDs at 7%, 51% and 93% of the input. The follow-up copied a Python function from 34% of the input, verified by comparing syntax trees. These timings start when the client sends the request to a ready server.

| NVFP4 profile | CPU expert layers | Server startup | Cold request | Prefill | Decode near 1M | Same-slot follow-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coding | 17 | 7.6 s | 355.41 s | 2,874 tok/s | 26.1 tok/s | 2.91 s |
| Coding in system RAM | 14 | 12.7 s | 264.47 s | 3,871 tok/s | 26.2 tok/s | 3.27 s |

The RAM profile saved 90.94 seconds (25.6%) on the cold request. Both follow-ups reused 1,015,564 tokens. The weights had already been read during earlier benchmarks, so startup timings include the effect of the OS file cache. The GPU held the active KV cache in both cases.

For Q6_K (seed 57), the RAM profile completed a 1,015,512-token request in 401.31 s versus 579.00 s in the preceding release run. Both retrieved the three IDs and returned the adjacent function on the follow-up. For Q8_0 (seed 73), both checks passed at 1,015,417 input tokens, with 520.42 s in RAM versus 865.62 s in the previous release. These are separate runs of the corresponding seed and quantization. The measured CUDA host model buffers were 35.42 GiB for Q6_K and 45.47 GiB for Q8_0.

In a separate 32,757-token test, moving the active KV buffers to system RAM with the same 14 CPU expert layers reduced decode from 71.4 to 4.6 tok/s. The request took 22.42 seconds with host KV and 6.12 seconds with GPU KV. Both returned the three revision IDs and the exact follow-up function.

With a different 4,836-token conversation in the same slot between the cold request and the follow-up, the host prompt cache preserved 1,015,564 tokens in 7.10 GiB. Switching away spent 1.95 seconds on the cache update. Returning to the original conversation took 4.89 seconds including the restore and the correct Python response. This cache lives in the running server process.

A separate 103,527-token repository edit benchmark changed a file near the start of the input. Appending a unified diff to the conversation and asking for the revised value took 0.67 seconds (103,528 cached tokens). Sending the edited snapshot as a new prefix took 27.52 seconds (13 cached tokens). Both returned the updated value.

### Experimental QSA row lists

A separate Windows build ported [the upstream QSA row-list change](https://github.com/ggml-org/llama.cpp/pull/33007) to the same b12977 CUDA runtime and NVFP4 kernels. At a microbatch of 2,048, the CUDA compute buffer fell from 7,695 to 3,579 MiB. This left room for eight more expert layers on the GPU. With six CPU expert layers, the build passed all 57 TOP_K_ROWS and 68 NVFP4 CUDA operator comparisons.

On the same single RTX 5090 and seed 89, the native 1,048,576-token window held 1,015,516 formatted input tokens. The cold request took 210.59 s, prefill reached 4,845 tok/s, and decode reached 70.7 tok/s. All three identifiers and the follow-up function matched. The follow-up took 1.42 s with 1,015,569 cached tokens. At 32,757 input tokens this configuration reached 8,592 tok/s prefill and 101.1 tok/s decode. The release packages use the regular b12977 runtime from the preceding section.

### Basalt on one RTX 5090

Strata accelerates Qwen3.8-Flash-Next by keeping frequently routed MoE experts in a GPU cache and serving other experts from host memory. Its MTP draft layer proposes several tokens for the target to verify together. Its growing KV pool can borrow space from the expert cache as a conversation gets longer. All three techniques apply to Qwen4 through the Basalt runtime. The MTP on/off comparison below measures the effect on this model and hardware. [Strata engine details](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)

Station installs [Basalt 0.6.2](https://github.com/jesdga95/basalt/tree/4dbca9ceb6e9578f4a7b2d20bc2d9c5a25036694) on demand and manages its lifecycle when you choose the Basalt model. The dashboard reports runtime, KV dtype, context, slot occupancy, token counters, draft acceptance and live rates. If you already run a compatible external Basalt server on the Station API port, Station can also attach to it. Its original launcher owns that external process.

The Windows tests used the [calibrated Basalt pack](https://huggingface.co/kaushikvira/Qwen4-35B-A3B-nvfp4-basalt/tree/82f9c4ad6810cf1fea32dc97f7853e3412e8e187), SHA256 `48b940416767872aa20e604afdbbb42eab41c8ad4381d96a36045d8ebc98410a`. Its routed experts use NVFP4. The Q8_0 n-gram embedding table occupies 20.3 GiB in system RAM. Attention K and V use native NVFP4. The additional sparse-attention indexer stores pooled FP32 keys. Basalt's native NVFP4 append/gather parity and QSA top-k tests passed on GPU 0.

With the Basalt CLI and converted pack installed, the corresponding single-GPU launch is

```sh
basalt serve Qwen4-35B-A3B-NVFP4.basalt --alias qwen4-35b-a3b-nvfp4 --host 127.0.0.1 --port 8000 --gpu 0 --max-running 1 --max-context 1048576 --kv nvfp4 --spec 8 --ple-io ram --resident-experts --vram-reserve-mib 1024 --vision dynamic
```

All rows below used the same 1,015,516 formatted input tokens, seed 89, one request, a 32,768-token output budget, and one RTX 5090. The output lengths differ by runtime and configuration. Decode rates describe the revision-ID answer.

After the full-context GPU-KV/MTP run and its follow-up, `nvidia-smi` reported 31,111 MiB (30.38 GiB) used on the RTX 5090 and 0 MiB on the second card. This is a whole-card sample after the requests. Basalt's logs reported 20.3 GiB for the RAM embedding table and about 17.5 GiB for resident host experts. These figures exclude additional process and OS buffers. With 65,536 GPU-resident KV cells and the rest streamed from RAM, the corresponding post-request GPU sample was 25,234 MiB (24.64 GiB).

| Runtime | Cold request | Prefill | Decode | Three exact IDs | Exact function |
| --- | ---: | ---: | ---: | :---: | :---: |
| Station Coding in system RAM | 264.47 s | 3,871 tok/s | 26.2 tok/s | Yes | Yes |
| Station experimental QSA row lists | 210.59 s | 4,845 tok/s | 70.7 tok/s | Yes | Yes |
| Basalt NVFP4, GPU KV, MTP off | 110.99 s | 9,201 tok/s | 137.4 tok/s | Yes | No |
| Basalt NVFP4, GPU KV, MTP 8 | 111.64 s | 9,182 tok/s | 302.3 tok/s | Yes | No |
| Basalt NVFP4, KV streamed from RAM, 65,536 GPU-resident cells, MTP 8 | 114.53 s | 8,947 tok/s | 254.7 tok/s | Yes | No |

At 32,757 input tokens, GPU KV with MTP 8 reached 606.7 tok/s versus 278.6 tok/s with MTP off. Both returned the exact function. At full depth the GPU-KV/MTP run copied constants from function 5106 into function 5146. With dynamic vision enabled, the same full-depth run reached 304.3 tok/s. Giving the exact file path, delimiting the file with its neighbors, and enabling low reasoning effort each still produced incorrect constants on this seed. A second seed (41) returned all three IDs from 1,015,436 input tokens in 111.88 s. Its plain function lookup and exact-path lookup both failed. The exact-path lookup with low reasoning effort returned the correct function on this second seed. The regular NVFP4 Coding and Coding in system RAM profiles keep using the Station runtime.

In a separate agent workflow with the installed Station monitoring Basalt, a client sent a 1,015,009-token request. The model called `read_file` with the correct path. The client read the file from disk and the follow-up reproduced the function with an exact Python syntax tree. Changing `tool_choice` from `required` to `none` between turns gave zero cached tokens and a second 110.7 s prefill. Keeping the same tool schema and `tool_choice=auto` on both turns produced the correct call and the exact function again. After the initial 110.3 s prefill, the follow-up reused 1,015,027 of 1,015,078 input tokens and returned all 44 output tokens in 0.265 s.

### Basalt agent runtime for Windows and Linux

Starting with q27.16, a new installation selects Qwen4 35B A3B (Basalt NVFP4). A saved model selection takes precedence, and `--weights` overrides it for the current launch.

Starting with q27.17, the Windows installer and Linux AppImage no longer embed the ~450 MB Qwen4 `llama.cpp` + CUDA 13.5 archives. Instead, Station downloads and SHA256-verifies the pinned `llama.cpp` + CUDA 13.5 runtime and the [Basalt runtime for the selected platform](https://github.com/mfgAkilae/QwenStation/releases/tag/runtime-basalt-0.6.2-station1) on first Qwen4 use. The Windows Basalt archive is 86 MB and includes its Python interpreter; the 82 MB Linux archive uses the AppImage interpreter. Both include the Basalt executables, Python dependencies and licenses. Existing installed runtimes are reused without re-downloading.

1. Open the Windows app or Linux AppImage. Click **Qwen4 35B A3B (Basalt NVFP4)**. Station reuses an installed runtime from q27.14 or downloads it and verifies its SHA256 before installation. It looks for the [calibrated model pack](https://huggingface.co/kaushikvira/Qwen4-35B-A3B-nvfp4-basalt/tree/82f9c4ad6810cf1fea32dc97f7853e3412e8e187) in the model directory. If missing, Station downloads the 45.37 GB pack automatically, verifies SHA256 and starts the server. Subsequent starts with the installed runtime and model work offline.
2. Connect clients to `http://127.0.0.1:8000/v1` using `qwen4-35b-a3b-nvfp4`. Start and stop the managed engine from Station.
3. For parallel agents, choose **Settings → Quick setup → Multi-Agent** and save. You can also choose one to four slots explicitly. **Basalt weight placement** defaults to Auto. At 48 GiB or more of available system RAM the launcher selects RAM for the 20.3 GiB embedding table and requests resident experts. With less available RAM it streams the table from SSD. The active attention KV pool stays on the GPU. Manual RAM and SSD settings override the automatic choice. Station also reads physical free VRAM before launch. On a busy GPU it caps the expert cache, leaving 6 GiB for the other model allocations, startup KV pages and working buffers. With partial residency Station uses Basalt's fixed expert execution path. In a Windows test the default hybrid path returned repeated exclamation marks despite a successful load. Basalt can lend expert-cache space to an expanding KV pool.

**Context and scheduling.** In native Coding with agent slots, llama.cpp shares one unified 1,048,576-token NVFP4 KV pool across the configured slots. In Basalt each request has a 1,048,576-token limit and the runtime adjusts the aggregate KV ceiling to available memory. All four slots accept the same model ID with equal scheduling priority. Long prefills can delay active decodes. Four busy slots queue the next request. The main session and its workers share model weights.

The Windows installer and Linux AppImage (Ubuntu 26.04 under WSL2) each attached to the matching Basalt runtime with an empty native model directory on one RTX 5090. Five independent requests returned their own revision IDs with four slots. The long-context Linux run used a prompt of 1,009,722 tokens. Its follow-up reused 1,009,717 cached tokens and decoded alongside three workers. Each worker produced 1,200 output tokens. The dashboard reported four active slots.

The packaged native engine also returned all five request IDs with four slots active. Windows covered Q4_K_M, Q6_K, Q8_0 and NVFP4. Linux under WSL2 covered NVFP4.

From the Station checkout, run `python tools/check_agent_slots.py` against the default local model API. The check sends five independent conversations, measures concurrent activity through `/slots`, and verifies each response contains its own ID. Pass `--slots` if you selected two or three slots.

### Rebuilding the Basalt binaries for packaging

Use the [pinned Basalt source](https://github.com/jesdga95/basalt/tree/4dbca9ceb6e9578f4a7b2d20bc2d9c5a25036694) and its build prerequisites with CUDA 13.5. Configure CMake with `-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a-real -DBASALT_MODELS=qwen4exp`, then build targets `basalt basalt-bench basalt-probe basalt-vision`. Run the following in the Station checkout, replacing the platform with `windows-x64` for the Windows build.

```sh
python packaging/pack-basalt-runtime.py --root /path/to/built/basalt --platform linux-x64 --tag v0.6.2-4dbca9ce --out dist
```

To assemble the downloadable runtime with its Python dependencies, run `python packaging/bundle-runtimes.py linux --basalt` or use `windows --basalt` after preparing the Windows q27 archive. Publish a new runtime build under its own tag and pin its archive digests in Station.

### Throughput profile

The table shows
single-request performance with two slots configured, vision enabled, NVFP4 keys and values and Flash Attention.
Decode is the median of three greedy completions of up to 192 tokens for each short prompt from
`tools/bench.py`. The reasoning workload is a reasoning problem with thinking disabled, the same setting as
the code and prose workloads. Prefill uses a separate 4,904-token code prompt. VRAM is the highest
`nvidia-smi` reading sampled after a request, including the desktop. Rates depend on CPU memory bandwidth,
context length and the output being generated.

| Quant | CPU expert layers / 40 | MTP draft tokens | Context per slot (2 slots) | Code tok/s | Prose tok/s | Reasoning tok/s | Prefill tok/s | Sampled VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 0 | 2 | 65,536 | 257 | 196 | 261 | 7,196 | 27.7 GiB |
| Q6_K | 7 | 1 | 32,768 | 128 | 111 | 137 | 2,128 | 28.6 GiB |
| Q8_0 | 15 | 1 | 32,768 | 79 | 62 | 80 | 859 | 28.7 GiB |
| NVFP4 | 0 | 2 | 65,536 | 222 | 179 | 240 | 7,070 | 25.9 GiB |

A single slot receives the entire context pool. Q4 uses the GPU for every expert and the vision projector.
Q6 and Q8 use eight CPU threads and run the projector on the CPU to leave more VRAM for GPU experts. NVFP4 keeps all experts on the GPU and runs the projector on the CPU. The MTP head uses NVFP4 for its own keys and values.
All four use memory-mapped n-gram embeddings. The backing tensor occupies 13.1 GiB for Q4 and 20.3 GiB
for Q6/Q8. NVFP4 maps a separate 19.1 GiB FP8 table. The OS caches pages in RAM as needed. CPU expert tensors occupy about
4.3 GiB for Q6 and 12.0 GiB for Q8, in addition to the n-gram table and runtime buffers.

The Windows tests sent concurrent chat requests, called a structured tool, described an image and retrieved a
code from 27,550 input tokens. With Q4, two simultaneous Throughput requests retrieved their separate codes from more than 50,000 input tokens each.
To measure a local installation with the same prompt classes and streaming output, run:

```sh
python tools/bench.py --model qwen4-35b-a3b --contexts 0 --repeats 3 --max-tokens 192 --temperature 0 --reasoning-effort none --markdown
```

### Building the Qwen4 CUDA runtime

Gemma Station uses the NVFP4 KV implementation from the [llama.cpp CUDA branch](https://github.com/mfgAkilae/llama.cpp/commit/37a5a71370be05b2a4885865227defa77014d14f). The Station runtime ports those changes to [upstream b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977) for Qwen4. The additional GET_ROWS kernel gathers quantized indexer keys on the GPU. Its two Qwen4-shaped tests exercise full row-index tensors and offset views against the CPU implementation. On the RTX 5090, each native build passed 10 GET_ROWS, 13 SET_ROWS and 45 Flash Attention GPU comparisons.

Use CUDA 13.5, CMake and Ninja. Windows uses a Visual Studio 2022 x64 developer prompt. Linux uses GCC in the NVIDIA CUDA 13.5 Ubuntu 24.04 development image. From the Qwen Station checkout, run the following commands in a shell with the compiler and CUDA toolkit on PATH:

```sh
git clone --branch b12977 --depth 1 https://github.com/ggml-org/llama.cpp.git llama-src
git -C llama-src fetch --depth 3 https://github.com/mfgAkilae/llama.cpp.git 37a5a71370be05b2a4885865227defa77014d14f
git -C llama-src cherry-pick -n 41d0b03e566b5a1d94a087c6313863ba00fae9c3 37a5a71370be05b2a4885865227defa77014d14f
git -C llama-src apply ../packaging/qwen4-nvfp4-getrows.patch
cmake -S llama-src -B llama-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a-real -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF "-DGGML_CUDA_FA_QUANTS=nvfp4-nvfp4;f16-f16;bf16-bf16;q8_0-q8_0;q8_0-q4_0" -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF
cmake --build llama-build --target llama-server test-backend-ops --parallel
llama-build/bin/test-backend-ops test -b CUDA0 -o GET_ROWS,SET_ROWS,FLASH_ATTN_EXT -p nvfp4
```

The single-GPU Linux build disables NCCL so the backend loads on hosts with the NVIDIA driver and the bundled CUDA runtime.

Package the native build with `python packaging/pack-qwen4-runtime.py llama-src llama-build/bin dist/llama-b12977-nvfp4kv-win-x64.zip --msvc-redist "<VS>/VC/Redist/MSVC/<version>/x64"` on Windows. Use `dist/llama-b12977-nvfp4kv-linux-x64.tar.gz` on Linux. Station verifies the SHA256 of the native bundle and its upstream CUDA redistributables before installing them together. On the target Linux host, run the installed server with `--list-devices` and its directory on `LD_LIBRARY_PATH`. The RTX 5090 must appear before starting a model.
