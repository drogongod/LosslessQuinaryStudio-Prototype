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
   - `runtime_config.json` (your chosen **CPU RAM / GPU VRAM / Hybrid Split** + context length)
   - `launch_model.py` + `Run_Model.bat`
   - `LICENSE` + `THIRD_PARTY_NOTICES.txt`

## Quick Start
- **Windows GUI**: Double-click `Run_Studio.bat` (or run `python studio_gui.py`).
- **Build Native Libraries Manually**: Run `build_native_dlls.bat` (Windows) or `./build_native_libs.sh` (Linux/macOS).
- **Run Self-Test / Bug-Shaker Suite**:
  ```bash
  python tests/test_studio_prototype.py
  ```
  Generates a multi-dtype BF16/FP16/FP32 `.safetensors` fixture (including subnormals, `-0.0`, NaN/Inf, and outliers), converts it under `<= 1 GB` RAM in Base-3 & Base-5 across Lossless and Packed stops, compiles the native C library with `-Wall -Wextra -Werror`, packages a full model folder, and executes the generated `launch_model.py --self-test`.

See `HELP.md` for day-to-day usage, GUI settings, and troubleshooting (compiler setup, native-library load failures, RAM-budget errors).
