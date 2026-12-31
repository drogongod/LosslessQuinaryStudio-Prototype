# LosslessQuinaryStudio Prototype (Base-3 / Base-5 <= 1 GB RAM Converter, Live Chat, Parameter Growth & Lucy Local Learning)

> **WORK IN PROGRESS.** This is a prototype and parts of it do not do what they should yet. The main gap: lossless `.lqs` copies (tabs 1 and 2) are exact on disk but are unpacked to 32-bit floats when they run. **The Egyptian engine (tab 3) does not have that gap: it runs straight from the compressed digits.** What has been measured, what is only recorded and what is still unproven is in **[FINDINGS.md](FINDINGS.md)**.
>
> **License:** free for noncommercial use. If you want to make money with it, you need a paid commercial license from the author. See [`LICENSE`](LICENSE).

Required Notice: Copyright Jonathan David Wint (`drogongod/lossless-ternary`)  
License: **Dual-Licensed — PolyForm Noncommercial License 1.0.0 (free noncommercial) / Paid Commercial License** (see `LICENSE`)

## Compressed graphics memory: run a model while it stays compressed, with nothing lost

**The idea (Jonathan David Wint):** keep the weights *losslessly* compressed in graphics memory and run the model from that compressed form. Ordinary memory compression is not used for this, because it does badly on floating-point weights and cannot be unpacked in parallel. So do not store floats. Store each weight exactly, as base-5 digits plus a shift, in blocks that every thread of the card can read for itself. The same format lets the model run on an ordinary processor too.

**It works.** Measured on an RTX 4090 Laptop (16 GB) with an i9-13980HX:

| Exact model, nothing rounded | Original | Compressed, and running that way | Processor | Graphics card |
|---|---|---|---|---|
| Qwen3-1.7B | 4.06 GB | 2.32 GB | 12.7 word-pieces/s | 37.6 to 42.4 |
| Gemma 4 12B | 23.92 GB | 16.10 GB | 1.95 | 6.7 to 7.3 (15.0 GB on the card, the rest on the processor) |

Every weight comes back bit for bit, and the card and the processor gave the same whole number for every score compared. There is no multiplication in the weight math: a small table, doubling and adding.

**What it cannot do:** exact 16-bit weights have a floor of about 10.5 bits, and this is at 10.8. Models trained in only a few digits could be squeezed much further, also without loss; that is calculated, not built. Details and numbers: [FINDINGS.md](FINDINGS.md). Code: [`experimental/egyptian_base5`](experimental/egyptian_base5).

**Using it:** free for personal and other noncommercial use. If you make money with it, you need a paid license from the author; see [`LICENSE`](LICENSE).

## What This Prototype Does
1. **Strictly Read-Only Source**: Never modifies or writes inside your source `.safetensors` model folder.
2. **Base-3 (Ternary) / Base-5 (Quinary) Switch**: Choose Base-3 for compact ternary seeds or Base-5 for fast packed quinary inference.
3. **5-Stop Lossless ↔ Fast/Packed Slider (All Stops Convert)**:
   - `Lossless Exact`: Bit-exact `LQSP3` streaming archive verified back from disk (`raw_bits_mismatch == 0`, preserving `-0.0`, subnormals, NaN/Inf, and sparse outliers).
   - `D=4 / D=3 / D=2 / D=1`: Packed `LQPP1` G=128 MSB-first runtime format with real measured relative L2 error in the receipt.
4. **Strict `<= 1 GB` Peak RAM Streaming**: Zero `import torch` during `.safetensors` conversion, byte-budgeted row chunks, and live OS RSS monitoring.
5. **Live Model Chat (Byte-Level BLM & HF Checkpoints) + Stackable Parameter Growth + Lucy Local Learning**:
   - **Live `.lqp` / `.lqs` Chat (`launch_model.py`)**: supports **Byte-Level Language Models (BLM, `V=256` raw UTF-8 bytes `0..255`, zero BPE/subword — matching Lucy's strict byte-level invariant)** automatically or via `--byte-level`, as well as external HuggingFace multimodal/Omni checkpoints (`thinker.*`, `language_model.*`), unified `torch.inference_mode()` decode, tied `lm_head` binding, and automatic cross-restart session continuity (`memory/session_history.json`).
   - **True Parameter Growth** (`/grow`, `/freeze`, `/pack-shards`): spend RAM/VRAM reclaimed by Base-3/Base-5 compression to grow zero-initialized LoRA shards or physical SiLU neurons (`0.00e+00` perturbation at birth) on both `.lqp` and lossless `.lqs` seeds, seal mature shards with SHA-256 checksums, and compress frozen shards natively into Base-5 (4-bit) or Base-3 (2-bit) `.lqg.pt` blocks.
   - **Lucy-Style Backprop-Free Local Learning, Autonomous Fact Capture & Sleep Consolidation** (`/learn-local`, `/sleep`, `--sleep-only`, `/teach`, `/update`, `/recall`, `/consolidate`):
     - Automatically captures high-confidence personal/project facts during natural conversation into `memory/continual_memory.json` with Lucy-R22's `skip_idx` rollback guard and `.bak` power-loss recovery (opt-out with `--no-auto-learn`).
     - Runs autonomous **Sleep Consolidation** (`/sleep [pack]`, `--sleep-only`, or automatically on clean chat exit): distills unconsolidated memories into active grown shards via backprop-free Lucy three-factor local plasticity, freezes & packs mature shards natively into Base-5 (4-bit) or Base-3 (2-bit) `.lqg.pt` blocks, verifies the Base-5/Base-3 seed SHA-256 is untouched, and writes an atomic receipt to `memory/sleep_log.json`.
   - **2-Tab Desktop Studio GUI (`studio_gui.py`)**: Tab 1 converts & packages models under `<= 1 GB` RAM; Tab 2 (**Chat, Memory & Growth**) inspects any converted package with zero PyTorch at startup, lets you add verified memories directly, and provides one-click **Launch Live Chat**, **Run Sleep Consolidation**, and **Verify Base-5/3 Seed**.
   - **Cryptographic Base-5 / Base-3 Seed Protection** (`--verify-seed`, `/seed`): verifies exact `.lqp`/`.lqs` SHA-256 hash, native C DLL oracle match, and frozen growth-shard seals before and after growth.
6. **Portable Runtime-Dispatched Native C & CUDA Libraries**:
   - `native_src/studio_runtime_cpu.c` uses GCC/Clang function multiversioning (`__attribute__((target("avx2,fma")))`) with a cached runtime CPUID check (`__builtin_cpu_supports`) — **zero `-mavx2`/`-mfma` flags on any compiler command line**, so one standalone binary runs fast on AVX2+FMA hosts and safely falls back without `SIGILL` on non-AVX2 CPUs or VMs (and links `-static` on Windows MinGW).
7. **Self-Contained Output Model Folder**: Every converted model gets its own portable folder with:
   - `weights/` (`.lqs` or `.lqp` + `conversion_receipt.json` with SHA-256 & peak RSS)
   - `model_files/` (read-only copies of `config.json`, tokenizer files, and upstream model `LICENSE`)
   - `runtime/` (`low_ram_codec.py`, `continual_memory.py`, `runtime_loader.py`)
   - `memory/` & `growth/` (persistent facts, session history, sleep consolidation log, and stackable growth shards)
   - `native/` (compiled CPU/CUDA DLL/SO + full `native/src/*.c` & `*.cu` source code + rebuild scripts)
   - `runtime_config.json` (your chosen **CPU RAM / GPU VRAM / Hybrid Split** + context length)
   - `launch_model.py` + `Run_Model.bat`
   - `LICENSE` + `THIRD_PARTY_NOTICES.txt`

## Quick Start
- **Windows GUI**: Double-click `Run_Studio.bat` (or run `python studio_gui.py`).
- **Build Native Libraries Manually**: Run `build_native_dlls.bat` (Windows) or `./build_native_libs.sh` (Linux/macOS).
- **Run 11-Stage Adversarial Verification Suite**:
  ```bash
  python tests/test_studio_prototype.py
  ```
  Verifies Base-3 & Base-5 bit-exact lossless read-back, `<= 1 GB` peak RSS, monotonic packed L2 error, portable 0-warning C runtime (including `K=100/193` tails and invalid nibble/trit clamping), parameter growth + Lucy local plasticity + radix consolidation, anti-amnesia session continuity, autonomous conversational fact capture + Sleep Consolidation, 2-tab Studio GUI smoke/inspector, 1-bit seed & frozen shard tamper rejection, and power-loss `.bak` recovery.
- **Run One-Command RTX 4090 GPU Proof Harness**:
  ```bash
  python tests/bench_seed_grow_learn_gpu.py --model /path/to/hf_model --bases 5,3
  ```
