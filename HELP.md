# LosslessQuinaryStudio — Help & Troubleshooting Guide

License: PolyForm Noncommercial License 1.0.0 (see `LICENSE`).

---

## 1. Prerequisites

| Component | Required? | What happens without it |
|---|---|---|
| **Python 3.10+** (with `tkinter` for GUI) | Required | Core converter, GUI, and launcher require Python 3.10+. |
| **NumPy** | Recommended | Converter still works in pure Python stdlib, but NumPy unlocks the **50×–200×** chunk-bounded vectorized fast path while staying under `<= 1 GB` RAM. |
| **MinGW-w64 `gcc` (Windows) / `gcc` (Linux)** | Optional for conversion; required to compile CPU native DLL | Without `gcc`, model conversion and packaging still finish cleanly and ship full C/CUDA source + build scripts under `native/src/`, but `launch_model.py --self-test` cannot run until `studio_runtime_cpu.dll` (or `.so`) is built. |
| **NVIDIA CUDA Toolkit (`nvcc`)** | Optional (for GPU/VRAM DLL) | Only needed to compile `studio_runtime_cuda.dll` for `vram` / `hybrid` targets. |
| **PyTorch + Transformers** | Optional (for full LLM chat) | Native matvec self-test works with zero ML packages installed; install `torch` + `transformers` to run full model generation. |

---

## 2. Quick Start (Desktop GUI)

1. **Windows:** Double-click `Run_Studio.bat` (or run `python studio_gui.py`).
2. **Optional first-time native DLL build:** Run `build_native_dlls.bat` (Windows) or `./build_native_libs.sh` (Linux) so Studio can copy prebuilt DLLs into every exported model folder automatically.
3. **In the GUI:**
   - **Source Model:** Choose any HuggingFace `.safetensors` folder or single `.safetensors` file. Source files are opened **strictly read-only** and can never be overwritten.
   - **Output Folder:** Choose a separate destination folder where the self-contained portable model package will be written.
   - **Base Switch:** Toggle **Base-5 (Quinary)** or **Base-3 (Ternary)**.
   - **Precision ↔ Speed Slider (5 stops):**
     - `0` — **100% Bit-Exact Lossless** (`.lqs`, exact IEEE-754 bit parity including `-0.0` and subnormals)
     - `1` — **Near-Lossless Packed (`D=3` G=128)** (`.lqp`, smallest error, ~1.5 B/w Base-5)
     - `2` — **Balanced Packed (`D=2` G=128)** (`.lqp`, sweet spot: ~1.0 B/w Base-5, RTX 4090 CUDA Graph `-24.6%` to `-40.1%` mJ/tok)
     - `3` — **Fast Compact (`D=2` compact / Base-3 `D=3`)**
     - `4` — **Max Speed / Ultra-Packed (`D=1`)** (`.lqp`, smallest footprint, fastest decode)
   - **Memory Target:** Select **RAM (CPU)**, **VRAM (GPU)**, or **Hybrid** and set your context length.
   - **RAM Budget:** Enforced at `<= 1024 MB` streaming (default). Click **Convert & Package**.

---

## 3. CLI Flags, Live Chat, Parameter Growth & Lucy Local Learning

- **GUI headless smoke test (no window):**
  ```bash
  python studio_gui.py --smoke-test
  ```
- **Run full 8-stage verification test suite** (streaming <=1 GB RSS, lossless exact, monotonic packed L2, C DLL oracle, on-disk `.lqp` matvec oracle, parameter growth + Lucy local learning + frozen seal + `skip_idx` continual memory rollback):
  ```bash
  python tests/test_studio_prototype.py
  ```
- **Inspect, verify, or chat with an exported model package:**
  ```bash
  python <package_dir>/launch_model.py --info
  python <package_dir>/launch_model.py --self-test
  python <package_dir>/launch_model.py --verify-archive
  python <package_dir>/launch_model.py --device hybrid --context-len 4096
  python <package_dir>/launch_model.py --device hybrid --lucy-dir /path/to/lucy_r22
  ```
- **Live Chat Slash Commands (inside `launch_model.py`):**
  - `/grow [rank=8] [layers=mlp|attn|all|top4] [kind=lora|neurons] [neurons=32] [name=exp1]` — Dynamically grow brand-new trainable parameters onto the frozen Base-3/Base-5 core (`0.00e+00` perturbation at birth!).
  - `/freeze` — Seal active growth shard(s) with a SHA-256 hash so future learning stacks new shards without forgetting.
  - `/shards` — Inspect base parameters, grown parameters, active/frozen shards, and reclaimed Base-5 headroom.
  - `/learn-local <prompt> => <target>` — **Lucy-style backprop-free local plasticity** update strictly on active grown parameters (zero global backward graph over frozen base layers, with atomic rollback if loss increases).
  - `/learn <prompt> => <target>` — Optional AdamW gradient update strictly on unfrozen grown parameters.
  - `/teach <key> = <value>`, `/update <key> = <value>`, `/recall <query>`, `/forget <key>`, `/memory` — Persistent continual-learning memory (`memory/continual_memory.json`) with Lucy-R22's transactional `skip_idx` rollback guard.
  - `/consolidate [local|grad]` — Distill accumulated continual-memory facts directly into active grown parameters.

---

## 4. Troubleshooting

### `SELF_TEST_WARN: Found studio_runtime_cpu.dll but it failed to load`
- **Cause:** On Windows, compiling with MinGW `gcc -fopenmp` **without `-static`** dynamically links `libgomp-1.dll`, `libgcc_s_seh-1.dll`, and `libwinpthread-1.dll`. If those MinGW runtime DLLs are not on `PATH` or next to `studio_runtime_cpu.dll`, Windows refuses to load the DLL even though compilation succeeded with zero warnings.
- **Fix:** Rebuild with **`-static`** by running `build_native_dlls.bat` (at the Studio root) or `native\build_native.bat` (inside the exported model folder). Both scripts use:
  ```bat
  gcc -O3 -fopenmp -Wall -Wextra -Werror -shared -static native_src\studio_runtime_cpu.c -o native\studio_runtime_cpu.dll -lm
  ```
  (with automatic fallback to plain `-O3 -static` if `-fopenmp` isn't supported). The resulting DLL is fully standalone and loads on Windows machines with no MinGW installation. Note there is deliberately no `-mavx2`/`-mfma` on this command line — the AVX2+FMA kernels inside `studio_runtime_cpu.c` are compiled in unconditionally via function `target` attributes and dispatched at runtime via `__builtin_cpu_supports()`, so the same binary is safe on both AVX2 and non-AVX2 host CPUs. Don't add `-mavx2`/`-mfma` back to this command manually — that raises the baseline instruction set for the *whole file*, not just the fast-path functions, and reintroduces a crash-on-older-CPUs risk.

### PyTorch CUDA Graph `Inplace update to inference tensor outside InferenceMode`
- If you integrate `torch.cuda.CUDAGraph` into a custom decode loop, keep **both** graph capture and every subsequent static-buffer `copy_()` + `graph.replay()` inside the same `with torch.inference_mode():` context. Generated `launch_model.py` and `runtime/runtime_loader.py` wrap all chat generation inside a single outer `with torch.inference_mode():`.

### Source folder read-only protection triggered
- Studio refuses to write output inside or equal to the source model folder so upstream weights can never be corrupted. Pick a separate output directory.
