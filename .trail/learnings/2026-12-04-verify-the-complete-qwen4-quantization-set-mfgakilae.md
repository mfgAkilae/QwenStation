---
title: Verify the complete Qwen4 quantization set when the Hub conversion moves
author: MfgAkilae
date: 2026-12-04
branch: engine/q27
id: l-b22164bb
scope: repo
status: active
src: agent
touches:
  - qwen_station/qwen4.py
  - qwen_station/q27_engine.py
---

## Decided
Keep each GGUF conversion on an immutable Hub revision and check the filenames, sizes and LFS SHA256 values as a set before changing it. Q4_K_M, Q6_K and Q8_0 share the vision projector. Q6_K and Q8_0 also share their Q8_0 MTP head.

## Tried and ruled out
The original ggml-org repository name started serving a different conversion while the first download was in flight. Its new multipart file set omitted Q6_K. Switching just the revision or guessing a matching MTP filename broke the download contract.

## Watch out
A successful HTTP response for the model card does not confirm that all selected GGUFs exist. Check the revision-specific tree and a ranged request on the exact file when upstream moves a repository. The RadixArk-derived NVFP4 GGUF uses a second source. Its FP8 PLE shard needs both the embedding tensor and its scalar scale. Its head is embedded in the backbone.

In the code: qwen_station/qwen4.py pins ggml-org/Qwen4-35B-A3B-GGUF-old at 139730111990ae9f6dee8c4660d15a3b7a127c95. qwen_station/q27_engine.py checks the selected manifest before downloading.
