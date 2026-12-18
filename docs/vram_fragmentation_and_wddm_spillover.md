# ROCm/WDDM VRAM Fragmentation and Shared-Memory Spillover Analysis

## Problem Statement

MiniMax-H3 video generation (`73` frames at `736x544`, `8` steps, `ROCm0` on Windows) exhibits severe performance degradation (~89.4 s for step 1: `19:31:17` -> `19:32:47`). Windows Task Manager simultaneously reports **free Dedicated GPU Memory** alongside **active Shared GPU Memory usage**, even though `stable-diffusion.cpp` only accounts for **~17.73 GiB** of VRAM out of **22.84 GiB** detected free (`23.19 GiB` total).

## Log & Memory Accounting Analysis

From the execution log:

1. **Initial VRAM budget (`max_vram.cpp`)**:
   - Auto-detected `22.84 GiB` free VRAM (`23.19 GiB` total), reserving `0.20 GiB` -> `22.64 GiB` (`22,978.70 MiB`).
2. **Phase 1 — `vae_encode` (`minimax_h3_video_vae`)**:
   - Staged `344.04 MiB` (`118` tensors, `1` block) on `ROCm0`.
   - Allocated `224.00 MiB` compute buffer (freed at end of phase).
   - Note: `344.04 MiB` VAE encoder weights remain resident for `vae_decode` reuse.
3. **Phase 2 — `encode_prompt` (`qwen3vl`)**:
   - Params stored on CPU RAM (`17,375.93 MiB`), staged to `ROCm0` in two steps: `1,136.27 MiB` (`2` blocks) + `16,239.66 MiB` (`17` blocks), with compute buffers of `99.91 MiB` -> `160.86 MiB`.
   - At `encode_prompt` completion (`19:31:12`), `weight residency` evicted all `19` staged blocks (`~17.37 GiB`) from `ROCm0`, and `ExecutionEngine::end()` freed the compute buffer and called `sd_backend_clear_buffer_cache()`.
4. **Phase 3 — `sample` (`minimax_h3` DiT + 3 forward-mode LoRAs)**:
   - Staged `13,650.45 MiB` (`2,240` tensors, `17` blocks) on `ROCm0`.
   - Built a **single segment** (`segment 1/1: graph`) with a **`4,160.06 MiB` (`4.06 GiB`) contiguous compute buffer** on `ROCm0`.
   - Total explicitly tracked VRAM during `sample`: `344 MiB (VAE) + 13,650 MiB (DiT) + 4,160 MiB (compute) ≈ 18,154 MiB (17.73 GiB)`, leaving ~5.1 GiB of apparent headroom.

### Benign vs. Problematic Shared GPU Memory

- **Benign Shared Memory**: `SDHostRegistration` (`hipHostRegister` in `ggml_extend_backend.cpp`) registers pinned host memory for `model prefetch` (`2,336.70 MiB` queued in 5 batches for `vae_decode`), which Windows Task Manager counts under Shared GPU Memory.
- **Problematic Spillover**: An ~89 s/step DiT forward pass indicates that **active GPU compute/scratch allocations** are spilling into Shared GPU Memory over PCIe while Dedicated VRAM still appears partially free due to heap fragmentation.

## Root Causes

1. **Unbounded, non-coalescing `ggml_cuda_pool_leg` on ROCm/HIP (`ggml-cuda.cu`)**
   - Because `GGML_USE_VMM` is not available on ROCm/HIP, `ggml_backend_cuda_context::new_pool_for_device()` falls back to `ggml_cuda_pool_leg`.
   - Every `mul_mat`, FP8/type conversion, and conv op allocates temporary scratch buffers (`src0_alloc`, `src1_alloc`, `dst_temp`, etc.) through `ggml_cuda_pool_leg` with a `1.05x` lookahead factor.
   - `ggml_cuda_pool_leg` caches up to `256` freed buffers (`MAX_BUFFERS`) by exact/best-fit size without splitting or coalescing.
   - `ggml_cuda_pool_leg::alloc()` **only** calls `clear_pool()` when `hipMalloc` returns `cudaErrorMemoryAllocation`. On **Windows WDDM**, `hipMalloc` does not fail when Dedicated VRAM is full or fragmented — WDDM silently migrates/spills allocations into Shared GPU Memory, so `clear_pool()` never triggers.

2. **`ggml_backend_cuda_clear_buffer_cache()` does not clear `ggml_cuda_pool_leg` (`ggml-cuda.cu`)**
   - Between phases (`vae_encode` -> `encode_prompt` -> `sample`), `ExecutionEngine::end()` calls `sd_backend_clear_buffer_cache()`.
   - `ggml_backend_cuda_clear_buffer_cache()` only calls `ggml_cuda_clear_reusable_buffers(ctx->device)`, leaving `ctx->pools` (`ggml_cuda_pool_leg`) untouched.
   - Stale op-scratch buffers from `vae_encode` and `qwen3vl` remain pinned in VRAM between freed weight blocks, fragmenting the heap before `minimax_h3` allocates its `13.65 GiB` of weights and `4.06 GiB` compute buffer.

3. **`ggml_cuda_take_reusable_buffer()` ignores Windows DXGI dedicated budget (`ggml-cuda.cu`)**
   - `ggml_cuda_take_reusable_buffer()` uses raw `cudaMemGetInfo()` instead of `ggml_cuda_dxgi_get_memory()` on Windows, which can over-report available dedicated VRAM under WDDM.

4. **Unchunked MiniMax-H3 FFN and QKV projections on ROCm/CUDA (`minimax_h3.hpp`)**
   - `minimax_h3_attn_chunk_budget=1.0` only limits attention head chunking.
   - `MLP::forward()` and `Attention::project_qkv()` compute their token `chunk_budget` solely from `ggml_backend_buft_get_max_size(buft)`, which returns `SIZE_MAX` on ROCm/CUDA.
   - As a result, MiniMax-H3 materializes full-sequence F32 FFN (`2 * 14336 = 28672` channels) and QKV intermediates at once, inflating the single contiguous compute buffer to `4,160.06 MiB` and forcing `ggml_cuda_pool_leg` to allocate multi-hundred-MiB temporary conversion buffers.

## Solutions Implemented

1. **Clear `ggml_cuda_pool` on `ggml_backend_cuda_clear_buffer_cache()`** (`ggml`):
   - Add `virtual void clear() {}` to `ggml_cuda_pool` and override it in `ggml_cuda_pool_leg` to synchronize and free cached pool buffers.
   - Invoke `pool->clear()` across `ctx->pools` inside `ggml_backend_cuda_clear_buffer_cache()`.
2. **WDDM-safe DXGI free-VRAM pre-flush for `ggml_cuda_pool_leg` and `ggml_cuda_reusable_buffers`** (`ggml`):
   - Introduce `ggml_cuda_get_free_dedicated_vram()` combining `cudaMemGetInfo()` with `ggml_cuda_dxgi_get_memory()` on Windows.
   - In `ggml_cuda_pool_leg::alloc()` (on cache miss) and `ggml_cuda_take_reusable_buffer()`, flush cached pools proactively when free dedicated VRAM headroom drops below `256 MiB` or cannot fit the allocation, preventing WDDM from spilling to Shared GPU Memory.
3. **Apply `minimax_h3_attn_chunk_budget` to MiniMax-H3 FFN and QKV projections** (`stable-diffusion.cpp`):
   - Cap `chunk_budget` in `MLP::forward()` and `Attention::project_qkv()` using the configured `chunk_budget_gib` (default `2.0 GiB`, or `1.0 GiB` when `minimax_h3_attn_chunk_budget=1.0` is set), reducing peak contiguous compute buffer size and per-op scratch pressure.

## Verification & DXGI Spillover Instrumentation Results

4. **DXGI `LOCAL` + `NON_LOCAL` spillover diagnostic logging** (`ggml` commit `26d25e38`):
   - Added `ggml_cuda_dxgi_query_usage()` / `ggml_cuda_dxgi_log_spillover()` around `ggml_backend_cuda_alloc_buffer`, `ggml_cuda_pool_leg::alloc`, and `ggml_backend_cuda_graph_compute` to log whenever Windows DXGI `NON_LOCAL` (Shared GPU Memory) grows by `>= 16 MiB` during a single allocation or graph execution. Kept permanently as a low-noise diagnostic.

Re-running MiniMax-H3 (`544x736`, `73` frames, `8` steps, 3 forward-mode LoRAs) with the instrumentation confirmed:

- **Pool clearing works**: `ggml_cuda_pool_leg::clear()` fired cleanly between phases (invalidating `31` captured HIP graphs after `vae_encode`).
- **No active WDDM VRAM spillover during `minimax_h3`**: Zero `WDDM shared-mem growth` warnings fired during `minimax_h3` weight loading (`13,650.45 MiB`), compute buffer allocation (`4,160.06 MiB`), `pool_leg` scratch allocations, or `graph_compute`.
- **Shared GPU Memory is benign**: The Shared GPU Memory reported by Windows Task Manager comes from the `~142 MiB` runtime baseline plus `hipHostRegister` pinned host buffers used by background `model prefetch` (`12,044.12 MiB` queued for phase 3, `2,336.70 MiB` queued for phase 4), not spilled device allocations.
- **Step timing**: Step 1 took `92.9 s` (`20:22:27.670` -> `20:24:00.609`) due to first-run ROCm/rocBLAS kernel warmup and concurrent phase 4 prefetch; steady-state Step 2 dropped to `49.1 s` (`20:24:00.809` -> `20:24:49.888`).
- **Chunk budget behavior**: At `544x736x73f`, individual FFN/QKV projections are already below the `1 GiB` chunk budget, so `minimax_h3` compute buffer size remained `4,160.06 MiB` (the cap still protects higher resolutions/frame counts or smaller configured budgets).

## Final Resolution & Benchmark Results

5. **Absolute DXGI shared-memory snapshot on `graph_compute` start** (`ggml` commit `3f531623`):
   - Added `ggml_cuda_dxgi_log_snapshot()` at `graph_compute` entry (warning whenever DXGI `NON_LOCAL` usage is `>= 256 MiB`).
   - On Windows WDDM, `hipMalloc` only reserves GPUVA while `hipMemcpy` (weight upload) commits physical pages. A delta-only check on `alloc_buffer` / `graph_compute` therefore missed weight blocks that WDDM had already demoted to Shared GPU Memory prior to `graph_compute` — explaining why a fresh reboot ran fast even with `dmad_minimax_h3_4step_full_critic` (`~1.32 GiB` across `624` tensors), whereas uptime/heap fragmentation pushed total demand over the WDDM cliff.

Re-running with `minimax_h3_attn_chunk_budget=0.5` and `--max-vram -2.0` (with all 3 forward-mode LoRAs including `dmad_minimax_h3_4step_full_critic`) resolved the spillover:

- **Compute buffer under 4 GiB**: `minimax_h3` compute buffer shrank from `4,160.06 MiB` to **`3,155.31 MiB`** at `544x736x73f` (and **`2,643.31 MiB`** at `512x512x73f`).
- **4x–7x speedup**: Step time dropped from `49-93 s/step` to **`12.7-12.9 s/step`** at `544x736x73f` (`111.27 s` for 8 steps, `134.44 s` end-to-end) and **`8.3-8.4 s/step`** on a consecutive `512x512x73f` run in the same process.
- **Zero WDDM spillover**: Zero `WDDM shared-mem snapshot` (`>= 256 MiB`) or `WDDM shared-mem growth` (`>= 16 MiB`) warnings fired across both consecutive runs, with `ggml_cuda_pool_leg::clear()` freeing cached op pools and captured HIP graphs (`31`, `2,203`, and `253` graphs) cleanly between phases.
- **Recommended configuration**: Use `minimax_h3_attn_chunk_budget=0.5` and `--max-vram -2.0` on 24 GiB Windows ROCm/WDDM GPUs when running MiniMax-H3 with multiple forward-mode LoRAs.

## Coalescing VRAM Arena (Single-Slab Allocator)

### Motivation

Even with `pool_leg` clearing and DXGI pre-flushing, consecutive/long-uptime runs and larger models (such as the `20,083.17 MiB` `minimax_h3_fl2va_pruned_int8_convrot.safetensors`) still hit WDDM heap fragmentation when individual weight and compute allocations go directly through `hipMalloc`. Freed weight blocks scattered across the address space prevent subsequent multi-hundred-MiB allocations from finding a contiguous region.

### Design & Commits

1. **Runtime-sized single-slab coalescing VRAM arena** (`ggml` commit `16f07c24`):
   - Added `ggml_cuda_vram_arena` (single-slab best-fit coalescing allocator with 256-byte alignment) wired into `ggml_cuda_device_malloc` / `ggml_cuda_device_free` and configurable at runtime via `ggml_backend_cuda_set_arena_size()`.
2. **Automatic `--max-vram` sizing** (`stable-diffusion.cpp` commit `799405d`):
   - Wired `MaxVramAssignment::bytes_for_backend()` into `sd_backend_set_arena_size()` so the arena reserves the configured VRAM budget up front in one contiguous allocation.
3. **Contiguous free reporting and immediate coalescing** (`ggml` commit `f17c039c`):
   - Updated `ggml_backend_cuda_get_buffer_cache_memory()` to report `largest_free` (the largest contiguous free block in the arena) as `*free` so `residency_capacity.cpp` sees true contiguous headroom rather than fragmented total free bytes.
   - Bypassed `ggml_cuda_reusable_buffers` when the arena is active so freed buffers return immediately to `arena.free()` and coalesce with adjacent free blocks.
   - Added `GGML_LOG_DEBUG` fragmentation stats in `ggml_cuda_vram_arena::alloc()` on allocation failure.
4. **Rate-limited DXGI snapshot logging** (`ggml` commit `801379b7`):
   - Delta-gated `ggml_cuda_dxgi_log_snapshot()` to only log at `DEBUG` when DXGI `NON_LOCAL` usage crosses `256 MiB` or changes by `>= 64 MiB`, eliminating per-graph log spam during `vae_decode`.

### Verification Results (`minimax_h3_fl2va_pruned_int8_convrot.safetensors`)

Verified on `480x832x73f`, `8` steps, `euler`, with 2 forward-mode LoRAs (`20,083.17 MiB` DiT):

- **VRAM arena**: Initialized at `21,187.00 MiB` on `ROCm0`; **0** arena allocation failures, **0** WDDM spillover warnings, and **0** errors.
- **Dedicated VRAM**: Steady at `21,882.29 – 22,009.79 MiB / 22,156.93 MiB`.
- **WDDM shared memory**: Stayed flat at `257.26 – 594.59 MiB` across all `17,604` snapshots.
- **Timings**: `encode_prompt` `8.82 s`, `sample` `133.17 s` (`~16.65 s/step`), `vae_decode` `7.91 s`, `audio_vae_decode` `917.25 ms`, total `DGL execution` `152.61 s`.
