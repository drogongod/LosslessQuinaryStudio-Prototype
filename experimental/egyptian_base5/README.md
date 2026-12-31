# Exact Egyptian base-5 engine (work in progress)

Runs BF16 weights **exactly**, as base-5 digits, with **no multiplication in the weight math**: a small lookup table, doubling, adding and subtracting. This is deliberate. Please do not "correct" it to ordinary multiplication; the test disassembles the compiled routine and fails if a multiply appears.

Copyright (c) Jonathan David Wint. Free for noncommercial use under PolyForm Noncommercial 1.0.0. **Companies and other commercial users need a paid license**, see [`LICENSE`](../../LICENSE).

## Use it

Easiest: open the converter and choose the **3. Egyptian (exact)** tab. Or from a command line:

```
build.bat
python egypt_model.py convert C:\path\to\Qwen3-1.7B C:\new\empty\folder
python egypt_chat.py C:\new\empty\folder
python egypt_chat.py C:\new\empty\folder --card
```

Without `--card` it runs on the processor, with it on an NVIDIA graphics card. Both give the same whole numbers, so the same answers. On Windows the converted folder also gets two files to double-click, one for each. The graphics card engine is optional: `build.bat` builds it when the CUDA toolkit and the Visual Studio C++ tools are there, and the processor engine never needs it. If a model does not fit on the card, as much as fits goes there and the processor does the rest at the same time. If the card stops answering, the processor takes over.

| File | What it is |
|---|---|
| `egypt_model.c`, `egypt_model.py` | The whole model in whole-number math, the converter, and the exactness check |
| `egypt5t.c` | The tight weight engine the whole model runs on: about 10.8 bits per weight, and the fastest |
| `egypt_card.cu`, `build_card.bat` | The optional graphics card engine: the same table, doubling and adding for the weight math. Everything else stays on the processor |
| `egypt_chat.py`, `studio_tab.py` | Chat, and the tab in the converter window |
| `test_model.py` | `math` checks every routine and that no multiply or divide is in the built file; `original` then `model` compare whole answers |
| `test_small.py` | Tiny made-up Gemma against the standard library, attention window included; no download needed |
| `ref_gemma.py`, `test_gemma.py`, `say_gemma.py`, `check_gemma.py` | Real Gemma 4 against the original, run in that order; the original is loaded one layer at a time |
| `test_tight.py` | Checks `egypt5t.c` against exact big-number arithmetic |
| `test_card.py` | Card against processor, number for number; checks the card's machine code for multiplies too. With a converted folder it compares whole models |
| `test_tab.py`, `speed_model.py`, `speed_original.py` | Window test and speed |
| `egypt5.c` | Earlier engine A: four base-5 digits plus each weight's own shift, about 13.45 bits per weight. |
| `egypt5s.c` | Earlier engine B: the same math with spillover storage, about 12.3 bits per weight. Smaller, slower. |
| `test_egypt5.py` | `exact`, `speed` or `model`; add `spill` for engine B |
| `talk.py` | Earlier step: only the weight matrices run by the engine. Run `original` first, then `egypt 15` or `egypt 15 spill`. |
| `check_convert.py`, `compare_speed.py`, `rounding.py`, `spillover.py` | The smaller experiments behind [`FINDINGS.md`](../../FINDINGS.md) |

Tests:

```
set EGYPT_MODEL=C:\path\to\Qwen3-1.7B
python test_egypt5.py exact
python test_model.py math
python test_tight.py
```

Needs an x86-64 processor with AVX2 and BMI2, gcc and objdump on PATH, and Python with numpy, torch, safetensors and (for `talk.py`) transformers.

Files converted before the tight format (kind `EGYPT5_EXACT_1`) must be converted again from the original model.

**Limits:** BF16 weights only. Inputs are 8-bit whole numbers per pass; two passes give 15 bits. Rows too wide for the 128-bit total are refused. Tested on Windows only; `build.sh` is untested. Whole-model runs take plain Qwen3-type and Gemma-4-type (text) models. Pictures and sound parts are stored exactly but not run.
