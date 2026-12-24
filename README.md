# LosslessQuinaryStudio Prototype (Self-Contained <= 1 GB RAM Converter & Packager)

Required Notice: Copyright Jonathan David Wint (`drogongod/lossless-ternary`)  
License: **Free for noncommercial use (PolyForm Noncommercial License 1.0.0); commercial use requires a separate paid license from the copyright holder** (see `LICENSE`)

## What This Prototype Does
1. **Strictly Read-Only Source**: Never modifies or writes inside your source `.safetensors` model folder.
2. **Base-3 (Ternary) / Base-5 (Quinary) Switch**: Choose Base-3 for smallest lossless archives or Base-5 for fast packed runtime inference.
3. **5-Stop Lossless ↔ Fast/Packed Slider (All Stops Convert)**:
   - `Lossless Exact`: Bit-exact `LQSP3` streaming archive verified back from disk (`raw_bits_mismatch == 0`, preserving `-0.0`, subnormals, NaN/Inf, and sparse outliers).
   - `D=4 / D=3 / D=2 / D=1`: Packed `LQPP1` G=128 MSB-first runtime format with real measured relative L2 error in the receipt.
4. **Strict `<= 1 GB` Peak RAM Streaming**: Zero `import torch` during `.safetensors` conversion, byte-budgeted row chunks, and live OS RSS monitoring.
5. **Self-Contained Output Model Folder**: Every converted model gets its own portable folder with:
   - `weights/` (`.lqs` or `.lqp` + `conversion_receipt.json` with SHA-256 & peak RSS)
   - `model_files/` (read-only copies of `config.json`, tokenizer files, and upstream model `LICENSE`)
   - `native/` (compiled CPU/CUDA DLL/SO + full `native/src/*.c` & `*.cu` source code + rebuild scripts)
   - `runtime/` (standalone copies of `low_ram_codec.py`, `continual_memory.py`, `runtime_loader.py` — the package needs nothing from the Studio install directory to run)
   - `memory/`, `growth/` (continual-memory facts and parameter-growth shards; created on first use)
   - `runtime_config.json` (your chosen **CPU RAM / GPU VRAM / Hybrid Split** + context length)
   - `launch_model.py` + `Run_Model.bat`
   - `LICENSE` + `THIRD_PARTY_NOTICES.txt`

## Live Chat, Parameter Growth & Continual Memory

`launch_model.py` is a full interactive launcher, not just a self-test shim.
With `torch` + `transformers` installed it loads the packaged model directly
from its `.lqp`/`.lqs` archive (no persistent BF16 copy of packed layers —
native CPU/CUDA DLL decode instead) and opens a chat loop, with decode
wrapped in a single outer `torch.inference_mode()` so it's safe to combine
with CUDA Graph capture/replay. Slash commands inside that chat loop:

| Command | Does |
|---|---|
| `/grow [rank=8] [layers=mlp\|attn\|all\|top4] [kind=lora\|neurons] [neurons=32] [name=exp1]` | Attach a brand-new, zero-init (function-preserving) trainable shard — a stackable LoRA adapter or a physical SiLU hidden-neuron expansion — on top of the frozen compressed base. Nothing about the base weights changes. |
| `/freeze` | Seal the active growth shard(s) against further updates (anti-forgetting). |
| `/shards` | Show base vs. grown parameter counts, active/frozen shards, and RAM/VRAM headroom freed by compression. |
| `/learn-local <prompt> => <target>` | Lucy-style **backprop-free** local plasticity update, scoped strictly to unfrozen grown parameters. |
| `/learn <prompt> => <target>` | Optional online AdamW gradient step, same scope. |
| `/teach <key> = <value>`, `/recall <query>`, `/forget <key>`, `/memory` | Persistent continual-memory facts (`memory/continual_memory.json`), injected into chat context automatically. |
| `/consolidate [local\|grad]` | Distill taught facts into the active growth shard. |
| `--lucy-dir <path>` | Bridges continual memory to a live `lucy_r22/` Colony (`fly_clove_colony.py` + `jepa_loop.py`), strictly read-only toward `firmware22.py`. |

The continual-memory update path reuses Lucy-R22's exact `skip_idx`
transactional-rollback invariant: updating fact `k` verifies every other fact
`j != k` still retrieves correctly and rolls back atomically on a real
regression, without falsely flagging `k` against itself (the bug documented
and fixed upstream in the Lucy-R22 sync suite).

`launch_model.py --verify-seed` runs the full integrity chain in one shot:
archive SHA-256 vs. the conversion receipt, native-DLL-vs-Python-oracle
matvec check, on-disk `.lqp` tensors decoded straight off disk and compared
against the oracle, and frozen-growth-shard checksum verification.

## Native Kernel Portability

`native_src/studio_runtime_cpu.c`'s AVX2+FMA fast path is compiled in
*unconditionally* via GCC/Clang function `target("avx2,fma")` attributes and
selected at **runtime** via `__builtin_cpu_supports()` — there is no
`-mavx2`/`-mfma` compiler flag anywhere in the build scripts. That matters
because a flag like that raises the baseline instruction set for the whole
file, not just a guarded fallback branch, which would make a binary built on
a modern dev machine crash (`SIGILL`) on any customer CPU without AVX2. The
same compiled DLL/`.so` is correct and safe on both.

## Quick Start
- **Windows GUI**: Double-click `Run_Studio.bat` (or run `python studio_gui.py`).
- **Build Native Libraries Manually**: Run `build_native_dlls.bat` (Windows) or `./build_native_libs.sh` (Linux/macOS).
- **Run Self-Test / Bug-Shaker Suite**:
  ```bash
  python tests/test_studio_prototype.py
  ```
  Generates a multi-dtype BF16/FP16/FP32 `.safetensors` fixture (including subnormals, `-0.0`, NaN/Inf, and outliers), converts it under `<= 1 GB` RAM in Base-3 & Base-5 across Lossless and Packed stops, compiles the native C library with `-Wall -Wextra -Werror`, packages a full model folder, and executes the generated `launch_model.py --self-test`.

See `HELP.md` for day-to-day usage, GUI settings, and troubleshooting (compiler setup, native-library load failures, RAM-budget errors).
