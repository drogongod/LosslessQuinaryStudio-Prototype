# Agent Handoff — v2.3.4 Synced Suite + Windows `-static` Fix + AVX2/CUDA Upgrades (2026-12-23)

**Audience:** Sol (ChatGPT), Claude, Antigravity (local RTX 4090 / Windows LAB)
**Release Archive:** `lossless-ternary-synced-suite-v2.3.4.zip` (`schema_version: "2.3.4"`, 60 files total: 59 tracked files + `SYNC_MANIFEST.json`)
**Pinned Safety Invariant:** `firmware22.py` remains untouched & unbundled (`BFA800E99F5AACC3E29EE4498B8816A3A1E9A7137D33C4DF8D228E49B990EF11`).

---

## 0. Folded in v2.3.4 (Claude's Verified Windows Standalone DLL Fix + `HELP.md`)
- **`studio_prototype/engine/model_packager.py`** (`22,283 B`, SHA-256 `C705847A97B7E561FB145E41428E67F5D8549C450DDDC83551F59088502FF9E0`):
  - Added **`-static`** to all Windows MinGW `gcc` build lines in `_try_compile_cpu_native()` and the generated `native/build_native.bat` template (preserving `-mavx2 -mfma -fopenmp` speedup + fallback) so `studio_runtime_cpu.dll` loads standalone without `libgomp-1.dll`, `libgcc_s_seh-1.dll`, or `libwinpthread-1.dll` on `PATH`.
  - Hardened `_load_cpu_lib()` in generated `launch_model.py` to catch `OSError` and print a clean MinGW-runtime diagnostic (`SELF_TEST_WARN: Found studio_runtime_cpu.dll but it failed to load...`).
- **`studio_prototype/build_native_dlls.bat`** (`1,888 B`, SHA-256 `15A5ECCC196A01931D7E0883AADDEFE443AB334C77F8211EE964699040AFA6E9`): Added **`-static`** to all Windows MinGW `gcc` build lines.
- **`studio_prototype/HELP.md`** (`4,678 B`, SHA-256 `4983833718893C28C6A799D75F4891A581B2C1F7D6EF441FCFE92CCFC7AE9A4C`): Added user help & troubleshooting guide (prerequisites, GUI walkthrough, CLI flags, Windows `-static` DLL troubleshooting, and PyTorch `inference_mode()` CUDA Graph note).

---

## 1. Included From v2.3.3 (Deep Audit Fixes & Free Speedups)

### A. Critical CUDA Alignment Fix + 4× Quantizer Vectorization (`src/native_b5_qwen_cuda.cu`)
- **SHA-256:** `5F37EDF10D4C063D9918FBB36200EEE9FD2716B7671572B695C37FEA96C27856` (`37,012 B`)
- **Critical Fix:** Added `alignas(16)` on `__shared__ int32_t sx[TILE_K / 4]` in both per-row and `G=128` matvec kernels, preventing `cudaErrorMisalignedAddress` on `int4` (`sts.v4.b32`) shared-memory stores.
- **Free Speedups:** Two `int4` (`lds.128`) shared-memory vector loads per 32-weight block (4× fewer shared loads); vectorized `__nv_bfloat162` loads + packed `int32_t` 4-byte coalesced stores in both quantizers (4× fewer DRAM stores); retains `isfinite()` guards, register-only warp-shuffle `sum_x_grp`, exact `int32_t` G=128 Horner, skipped trailing `__syncthreads()`, and backward-compatible pre-quantized `EXPORT` symbols.

### B. Wired `-108` CUDA Launches/Token Reuse + `inference_mode()` Hygiene (`src/bench_qwen3b_showdown.py`)
- **SHA-256:** `505E13EC5FEC62E9FF03FE0198DB5406E80A2038FBF4CBAB5003E04CDD2B1316` (`49,531 B`)
- Optionally binds `launch_quantize_bf16_to_i8*` & `launch_b5_nibble4_*_prequant` (100% compatible with v2.3.1 DLLs) and safely caches quantized activations across shared Q/K/V and Gate/Up inputs via tensor-object identity + `_version` + `(K, group_size, stream)` check (**-108 CUDA kernel launches/token, -21.4% launches**).
- Wraps the entire `greedy_generate_timed()` prefill + decode loop under one outer `with torch.inference_mode():` context.

### C. 10×+ Faster AVX2+FMA+OpenMP Studio CPU Runtime + Studio CUDA Parity Fix (`studio_prototype/`)
- **`studio_prototype/native_src/studio_runtime_cpu.c`** (`BC127324...`, `11,384 B`): Added `#ifdef __AVX2__` 8-wide SIMD unpack & FMA dot product (zero LUT lookups, invalid-nibble clamping `nib > 4 -> 0.0f`, ABI `100` unchanged).
  - **Measured (`gcc 12.2 -O3 -mavx2 -mfma -fopenmp -Wall -Wextra -Werror`, 0 warnings, `512x2048 D=2`):**
    - Base-5: `0.682 ms -> 0.306 ms` (**2.23×** vs v2.3.2, **10.26×** vs v1, `max_abs_diff=9.54e-06`)
    - Base-3: `0.928 ms -> 0.266 ms` (**3.49×** vs v2.3.2, **10.66×** vs v1, `max_abs_diff=2.40e-06`)
- **`studio_prototype/native_src/studio_runtime_cuda.cu`** (`8E286887...`, `7,818 B`): Added `decode_b5_nib()` invalid-nibble clamping for 100% CPU/CUDA parity, `alignas(16)` `float4` (`lds.128`) shared-memory loads, and coalesced `uint16_t` Base-5 loads.
- **`studio_prototype/engine/model_packager.py`** (`A9B3381D...`, `21,194 B`) + build scripts: Auto-detects `-mavx2 -mfma -fopenmp` with graceful fallback, writes JSON configs/receipts atomically (`os.replace`), and wraps generated `launch_model.py` interactive loop in `torch.inference_mode()`.
- **Verification:** `test_studio_prototype.py` 6/6 PASS (`raw_bits_mismatch == 0`, peak RSS `< 35 MB << 1024 MB`, 0-warning AVX2+FMA+OMP compile & oracle PASS).

### D. Carried Forward From v2.3.2 (Lucy-R22 `skip_idx` UPDATE-Rollback Fix)
- **`lucy_r22/jepa_loop.py`** (`137353057015BE8F2AC85A2C4B0B9A66F840A183B3D2E18A5D3FBC94CF136BC4`, `55,340 B`)
- **`lucy_r22/talk_to_lucy.py`** (`E43CC5327E09B3BDD7023804B65607BB7D59824C395E6DC94C9188216E6AAD95`, `38,524 B` — exact match to Antigravity live patch)

---

## 2. Claude CUDA Graph `inference_mode()` Alignment (`21_HANDOFF_cudagraph_inference_mode_fix_20261223.md`)
- PyTorch tags static buffers captured inside `torch.inference_mode()` as inference tensors; any later `copy_()` or `graph.replay()` outside `inference_mode()` crashes. Keep capture, static-buffer updates, and `replay()` inside the same `torch.inference_mode()` context in local `bench_qwen3b_cudagraph.py` (`run_mode()` & `run_interactive()`).
- Keep Claude's `53–55 tok/s` interactive measurement labeled separately from Antigravity's `92.73 tok/s` decode-only receipt (`E40D9E59`) — different measurement regimes, not a contradiction.

---

## 3. Next Owners & Local Windows / RTX 4090 Checklist
- **Antigravity:** Recompile `src/native_b5_qwen_cuda.cu` (`nvcc -O3 -arch=sm_89 --shared`) and run 9/9 GPU lattice tests + Qwen-3B benchmark (verifying `-108 launches/tok` prequant reuse & `alignas(16)` fix); apply Claude's `inference_mode()` wrap to local `bench_qwen3b_cudagraph.py`; run `studio_prototype/build_native_dlls.bat` and `studio_prototype/Run_Studio.bat`.
- **Claude:** Verify v2.3.3 Lucy-R22 `jepa_loop.py` + `talk_to_lucy.py` (`--selftest`, `--smoke`, `stress_50_jepa.py`: 4/4 `near_twin_reversal`, 0 neighbor losses) before promoting live Lucy files. Keep `firmware22.py` (`BFA800E9...`), colony state, and diary untouched.
- **Sol:** Audit `SYNC_MANIFEST.json` (`schema_version: "2.3.3"`, 58/58 exact hashes) and `native_b5_qwen_cuda.cu` / `bench_qwen3b_showdown.py` diffs.
