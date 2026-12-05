---
title: Port the Gemma NVFP4 cache together with a CUDA gather for the Qwen4 indexer
author: MfgAkilae
date: 2026-12-04
branch: engine/q27
id: l-6ae2a2e9
scope: repo
status: active
src: agent
touches:
  - qwen_station/qwen4.py
  - packaging/qwen4-nvfp4-getrows.patch
  - packaging/pack-qwen4-runtime.py
  - docs/engine-notes.md
---

## Decided
Reuse Gemma Station's Blackwell NVFP4 KV kernels for Qwen4 and pin the resulting runtime separately. Qwen4 also gathers rows from its sparse attention indexer. Keep that operation on CUDA and confirm the cache layout from the live server log.

## Tried and ruled out
Upstream b12977 loads NVFP4 expert weights but its cache type parser rejects NVFP4. Reusing the older Gemma binary loses Qwen4 model support. Porting the two CUDA commits alone leaves the Qwen4 indexer's GET_ROWS operation without a native NVFP4 implementation.

## Watch out
A successful model load or an NVFP4 filename cannot establish the KV dtype. At the native 1,048,576-token window the attention cache uses 2,880 MiB each for keys and values. The separate key-only indexer uses 1,440 MiB. MTP has its own cache type flags and otherwise silently allocates F16. Check the log for all allocations, then test retrieval and a code follow-up near the window limit.

The NVIDIA development image supplies NCCL and can mask a deployment dependency. The first Linux build passed the CUDA comparisons inside Docker but listed no GPU on a clean WSL host. Disable NCCL when building the single-GPU runtime and check the packaged server with --list-devices outside the development image.

In the code: qwen_station/qwen4.py selects the private b12977-nvfp4kv runtime. packaging/qwen4-nvfp4-getrows.patch adds the CUDA gather and its regression cases. docs/engine-notes.md records the pinned source commits and tested build recipe.
