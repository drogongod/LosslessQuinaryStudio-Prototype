# Exact Egyptian base-5 engine (work in progress)

Runs BF16 weights **exactly**, as base-5 digits, with **no multiplication in the weight math**: a small lookup table, doubling, adding and subtracting. This is deliberate. Please do not "correct" it to ordinary multiplication; the test disassembles the compiled routine and fails if a multiply appears.

Copyright (c) Jonathan David Wint. Free for noncommercial use under PolyForm Noncommercial 1.0.0. **Companies and other commercial users need a paid license**, see [`LICENSE`](../../LICENSE).

| File | What it is |
|---|---|
| `egypt5.c` | Engine A: four base-5 digits plus each weight's own shift, about 13.45 bits per weight. The faster one. |
| `egypt5s.c` | Engine B: the same math with spillover storage, about 12.3 bits per weight. Smaller, slower. |
| `test_egypt5.py` | `exact`, `speed` or `model`; add `spill` for engine B |
| `talk.py` | Qwen3-1.7B with all weight matrices run by the engine. Run `original` first, then `egypt 15` or `egypt 15 spill`. |
| `check_convert.py`, `compare_speed.py`, `rounding.py`, `spillover.py` | The smaller experiments behind [`FINDINGS.md`](../../FINDINGS.md) |

```
build.bat
set EGYPT_MODEL=C:\path\to\Qwen3-1.7B
python test_egypt5.py exact
```

Needs an x86-64 processor with AVX2, gcc and objdump on PATH, and Python with numpy, torch, safetensors and (for `talk.py`) transformers.

**Limits:** BF16 weights only. Inputs are 8-bit whole numbers per pass; two passes give 15 bits. Rows too wide for the 128-bit total are refused. It is not connected to the converter yet. Tested on Windows only; `build.sh` is untested. Attention, norms, curves and position math in `talk.py` are still ordinary.
