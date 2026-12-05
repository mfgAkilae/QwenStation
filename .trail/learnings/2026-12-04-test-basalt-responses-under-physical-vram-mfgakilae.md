---
title: Test Basalt responses under physical VRAM pressure
author: MfgAkilae
date: 2026-12-04
branch: engine/q27
id: l-2ebbeb50
scope: repo
status: active
src: agent
touches:
  - qwen_station/basalt.py
  - qwen_station/supervisor.py
  - tests/test_qwen4.py
---

## Decided
Size Basalt's partial expert cache from the physical VRAM reported before launch. Verify both a deterministic response and simultaneous independent prompts after changing placement. A successful load and an advertised context are insufficient under WDDM.

## Tried and ruled out
On a busy RTX 5090, CUDA's cache planner still reported 26.88 GiB available with about 12 GiB physically free. Full residency rejected a 32-token request. Capping the experts got past admission, but the normal hybrid path returned repeated exclamation marks. Disabling prefill CPU sharing and adaptive swaps together reproduced this. Fixed expert execution returned the two expected numbers with the same cap and four configured slots.

## Watch out
The one-slot non-speculative result can pass while the multi-slot speculative path fails. Keep other GPU workloads running during this test so the physical and CUDA memory counters actually diverge.

In the code: qwen_station/basalt.py, qwen_station/supervisor.py, tests/test_qwen4.py. The model is the calibrated Qwen4 35B A3B NVFP4 Basalt pack on Basalt 0.6.2.
