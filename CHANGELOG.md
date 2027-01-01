# Changes

## 1.2.0 (2027-01-01)
- **Sleep.** After the rounding, a Small or Tiny model can practise being the original. The file stays exactly as big. Tiny Gemma 4 12B goes from 67.9% to 73.4% of the original's next words, perplexity from 7.29 to 5.45 (original 3.12). It is on for Tiny, a choice for Small, and needs an NVIDIA card. Making a 12B Tiny took 34 minutes instead of 17.
- **What sleep does not fix:** exact lists. Tiny still cannot be trusted with them, and Small got a few more of the longest lists wrong with sleep, so there it is off unless you tick it. [The scores](TEST_RESULTS.md#exact-lists).
- **Lossless never sleeps.** It is an exact copy and stays one. When it is done it now says so: a lossless one-to-one conversion.
- **A ready-to-run program.** Unzip and double-click `LosslessQuinaryStudio.exe`; no Python needed for chatting and for Lossless. Making Small and Tiny still needs Python and PyTorch. All the source code is in the same zip.
- New tests: `tests/test_sleep.py` and `tests/test_lists.py`.
- Files made with 1.0.0 and 1.1.0 still work, and the format has not changed.

## 1.1.0 (2026-12-31)
- Two new lossy sizes next to Lossless: **Small** (two ternary digits a weight, about a fifth of the size) and **Tiny** (one base-5 digit). Choose them in the Convert tab. Making them needs PyTorch, running them does not.
- The whole model now runs on the graphics card, not only the weight tables: Qwen3-1.7B lossless from about 38 to about 71 word-pieces a second, Gemma 4 12B from about 7 to 10.6. The answers are the same whole numbers as before.
- All 48 layers of the lossless Gemma 4 12B fit on a 16 GB card.
- The processor sleeps while the card works, instead of burning energy waiting.
- Quality, speed and energy measured against llama.cpp: see TEST_RESULTS.md. The tests to repeat it are `tests/test_quality.py` and `tests/test_energy.py`.
- **Longer memory.** A talk now holds 8,192 word-pieces instead of about 1,900. Before, the program then forgot the whole talk at once. Now it keeps the beginning and the latest part, lets go of some of the middle, and says so.
- **Quicker replies in long talks.** The model no longer rereads the whole talk for every new message.
- **A note on "no multiplication".** Some newer compilers fold doublings and additions back into a multiply. On GitHub's build machines this happened in three routines, when working out places in memory, not in the weight math. The test caught it before release and the code now prevents it. The ready-built download was never affected. [Details](TEST_RESULTS.md#if-you-take-it-apart-and-find-a-multiply)
- Files made with 1.0.0 still work.

## 1.0.0 (2026-12-31)
First clean release.
- The exact base-5 engine is now the product, with its own window: Convert, Chat, About.
- Ready-built Windows zip and a one-click installer. No compiler needed, and PyTorch is no longer needed.
- Long talks no longer slow down badly: at word 2,000 on the graphics card, from about 9 to about 27 word-pieces a second, with the same whole-number answers.
- Models the engine can not run are refused before converting, with the reason.
- A cancelled or failed conversion cleans up after itself, so the next try works.
- A self-test compares every computer's answers with the author's, whole number for whole number.
- The format is written down in FORMAT.md.
- The earlier base-3/base-5 tools (rounded settings, memory and growth experiments) moved to `older_tools`.
