# LosslessQuinaryStudio

**Makes language models smaller and runs them straight from the small file, with no multiplication.** You choose: *Lossless* keeps every bit at about two thirds of the size. *Small* and *Tiny* are lossy, about a fifth of the size, and much faster. On an ordinary processor or an NVIDIA graphics card.

By Jonathan David Wint. Free for noncommercial use; [making money with it needs a paid license](COMMERCIAL.md).

[![tests](https://github.com/drogongod/LosslessQuinaryStudio-Prototype/actions/workflows/test.yml/badge.svg)](https://github.com/drogongod/LosslessQuinaryStudio-Prototype/actions)

![The chat window](docs/chat.png)

> ### Please read this first
> - **This does not work with llama.cpp, Ollama, LM Studio, vLLM or Transformers.** The `.egypt5` files are a new format, and today only this program runs them. If you want to add support somewhere else, the format is written down in [FORMAT.md](FORMAT.md).
> - **Lossless is not quantization; Small and Tiny are.** Lossless gives every bit back. Small and Tiny round most of each weight away, and the table below shows what that costs.
> - **It is not the fastest engine.** On the same card, llama.cpp runs its small files faster and with a little less energy than this runs Small. The table says by how much.
> - **It is young.** Version 1.2. The speeds and the graphics card come from one laptop and two models; clean Windows and Linux machines test the processor engine on every change. Bug reports are welcome.

## What you get

One model, three sizes. This is Gemma 4 12B, uncensored (`spellbreak/gemma-4-12B-it-uncensored`), on one laptop with a 16 GB RTX 4090, next to the usual GGUF files in llama.cpp:

| Gemma 4 12B | Size | Same next word as the original | Word-pieces a second | Energy for each |
|---|---|---|---|---|
| Original, llama.cpp, card + processor | 23.9 GB | | 6.4 | 20.7 J |
| **Lossless: the free lunch** 🥪 | **16.1 GB** | **every weight identical** | **10.6** | 19.5 J |
| GGUF Q4_K_M | 7.4 GB | 85.4% | 59 | 3.5 J |
| GGUF Q3_K_M, tuned | 6.1 GB | 83.0% | 67 | 3.1 J |
| **Small** (lossy, two ternary digits) | **5.3 GB** | 81.4% | **41** | 4.1 J |
| GGUF Q2_K, tuned | 4.8 GB | 69.8% | 78 | 2.5 J |
| **Tiny** (lossy, one base-5 digit, slept) | **4.2 GB** | 73.4% | **46** | 3.6 J |

- **Lossless** fits all 48 layers of the 12B on a 16 GB card; the word table (1.3 GB) stays with the processor. It is faster than the original in llama.cpp here because the original does not fit. The energy is about the same: call it a tie.
- **Small** is for speed. It is smaller than the 3-bit GGUF and close to it, and it stays coherent.
- **Tiny** is for the least memory. It is for casual talk and simple questions. **Do not trust it with exact lists, arithmetic or code:** asked for the primes up to 5,000 it gave 52 of the 669 and then went round in circles. [All the lists](TEST_RESULTS.md#exact-lists). On a small model it is rougher still.
- **New in 1.2: sleep.** Tiny now practises being the original after the rounding, at the same size. Without sleep it keeps 67.9% of the next words, with sleep 73.4%.
- Word-pieces are tokens; energy is the whole processor chip plus the whole card. How it was measured: [TEST_RESULTS.md](TEST_RESULTS.md).

A small model, Qwen3-1.7B (original 4.06 GB: 129 a second, 1.26 J in llama.cpp): **Lossless** 2.32 GB, 71 a second, 2.5 J; **Small** 0.82 GB, 135 a second, 1.05 J. When the original already fits on your card, Lossless saves memory, not time or energy.

**Does Lossless still behave like the original?** Compared with Qwen3-1.7B in full 32-bit precision over 2,000 word-pieces:

| | Same next word | Score difference |
|---|---|---|
| The original at its normal 16 bits | 98.55% | 1.250% |
| **Lossless, this engine** | **99.50%** | **0.281%** |

All tests, the commands to repeat them, and what has *not* been tested: **[TEST_RESULTS.md](TEST_RESULTS.md)**.

## Install (Windows)

1. Download the **windows.zip** from [Releases](https://github.com/drogongod/LosslessQuinaryStudio-Prototype/releases) and unpack it. (The green *Code* button gives you the source without the ready-built program.)
2. Double-click **LosslessQuinaryStudio.exe**. That is all you need to chat and to make Lossless copies. Windows may warn about an unknown publisher: the program is not signed.

**To make Small and Tiny copies** you also need [Python](https://www.python.org/downloads/) 3.10 or newer, with **Add python.exe to PATH** ticked. Double-click **Install.bat**, then **Add Small and Tiny.bat** (about 3 GB).

The zip also holds all the source code. If you would rather not run an .exe, use `Install.bat` and then `Start Studio.bat`: the same program, run from the source with your own Python.

**You need:** a processor with AVX2 (most since 2013 to 2015), and free memory a little larger than the converted file. The graphics card is optional: NVIDIA RTX 20 series or newer with a current driver.

<details><summary>Linux</summary>

```sh
sudo apt install gcc python3-venv python3-tk
git clone https://github.com/drogongod/LosslessQuinaryStudio-Prototype && cd LosslessQuinaryStudio-Prototype
sh install.sh
.venv/bin/python studio.py
```
Processor only for now.

Making Small and Tiny also needs PyTorch: `.venv/bin/python -m pip install torch`. On Linux this was tested with tiny made-up models only.

</details>

## Use it

**Run a model that is already converted:** download the whole model folder, open the **Chat** tab, choose the folder, press **Load**.

**Convert one yourself:** download a **Qwen3** or **Gemma 4** model in its original `.safetensors` form (BF16, not GGUF). In the **Convert** tab choose its folder, a new empty folder, and one of the three sizes. The original is only read.

![The Convert tab](docs/convert.png)

- *Lossless* works right away. Every weight is checked against the original before the program says *Done*.
- *Small* and *Tiny* first need Python and PyTorch: double-click **Install.bat** and then **Add Small and Tiny.bat** once (about 3 GB). For a 12B it took 17 minutes on the laptop's card, and 34 with sleep. Without an NVIDIA card it can take very long. **Running** a finished Small or Tiny model needs none of this.
- **Sleep.** After the rounding, a Small or Tiny model can practise being the original. The file stays exactly as big. It is on for Tiny and it needs an NVIDIA card. For Small it is a choice, and off unless you tick it: it made Small talk more like the original, but get a few more long lists wrong. Untick *Let it sleep* to skip it. Lossless never sleeps: it is an exact copy and stays one.

Without the window:
```bat
.venv\Scripts\python egypt\egypt_model.py convert MODEL_FOLDER NEW_FOLDER
.venv\Scripts\python egypt\egypt_model.py small MODEL_FOLDER NEW_FOLDER
.venv\Scripts\python egypt\egypt_model.py tiny MODEL_FOLDER NEW_FOLDER
rem add --sleep or --no-sleep to small or tiny
.venv\Scripts\python egypt\egypt_model.py check NEW_FOLDER
.venv\Scripts\python egypt\egypt_chat.py NEW_FOLDER --card
```

**Limits today:** text only (picture and sound parts are kept exactly but not run); Qwen3 and Gemma 4 without mixture-of-experts; talks up to 8,192 word-pieces, then the middle of the talk is let go; answers up to 1,200; it always picks the likeliest next word, so the same question gets the same answer.

## The idea

Ordinary compression does badly on model weights, and memory that has to be unpacked first saves nothing while the model runs. So the weights are not stored as floating-point numbers at all:

1. Take the power of two out of each weight. What is left is a small whole number, and it is always *exactly* four base-5 digits. Three of those digits have 125 combinations, which fill 7 bits (128) almost perfectly; the fourth fits in what is left over.
2. Common shifts take 2 bits. Rare ones spill over into a shared stream, so nothing pays for room it does not use.
3. The blocks can be read independently, so every thread of a processor or graphics card can use them directly, in the compressed form.
4. The math is done the ancient Egyptian way: prepare a small table, then look up, double and add. There is no multiplication, on purpose.

> **Building it yourself?** Some newer compilers fold "double and add" back into a multiply. The code blocks the cases we know of, and a test checks for it. [If you find a multiply, read this](TEST_RESULTS.md#if-you-take-it-apart-and-find-a-multiply).

The result is about 10.8 bits a weight. The information in 16-bit weights has a floor near 10.5 bits, so there is little left to gain without losing something.

**Small and Tiny** do lose something, in the same math: a weight becomes two ternary digits (-4 to 4) or one base-5 digit (-2 to 2), and three ternary or two base-5 digits share one look-up. Two things keep the model coherent. Whatever a weight loses in the rounding *spills over* to the weights after it, so the errors cancel where it matters. And to know where it matters, the converter lets the model read 72 ordinary chats first (with sleep up to 136; Gemma 4 had 89 long enough).

**Sleep** has two parts. In the *nap*, each layer practises giving the original layer's answer. In the *healing sleep*, the last layers practise together, with the next word as the judge. Only the digits may move, so the file does not grow. Each digit keeps a small leftover: pushes collect there, and when half a step has built up, the digit moves one step. That takes one extra byte a weight where the usual way needs twelve, which is what lets a 12B practise on a 16 GB card. A change is kept only if chats it did not practise on get better.

## What is in here

| | |
|---|---|
| `studio.py` | the window |
| `egypt/` | the engine: C for the processor, CUDA for the card, and the converters |
| `app/` | how the .exe files are made |
| `tests/` | every test in [TEST_RESULTS.md](TEST_RESULTS.md) |
| [FORMAT.md](FORMAT.md) | the file format, for people who want to support it elsewhere |
| [FINDINGS.md](FINDINGS.md) | the research notes: what was tried, measured and rejected |
| [CHANGELOG.md](CHANGELOG.md) | what changed |
| `research/`, `older_tools/` | early engines, and the previous base-3/base-5 tools |

Building the engine yourself: `egypt\build.bat` needs gcc (MinGW-w64), and for the card the NVIDIA CUDA toolkit and the Visual Studio C++ build tools.

## If something goes wrong

| It says | Do this |
|---|---|
| Windows protected your PC | The program is not signed. *More info*, then *Run anyway*, or run it from the source with `Install.bat` |
| Python was not found | Install Python with **Add python.exe to PATH** ticked, then run `Install.bat` again |
| The engine is missing | You have the source; get `windows.zip` from Releases |
| No usable NVIDIA graphics card | Update the NVIDIA driver, or choose *Processor*. The answers are the same |
| Only plain Qwen3-type and Gemma-4-type models | Other designs are not supported yet |
| Small and Tiny need PyTorch | Double-click `Add Small and Tiny.bat` once |
| The card has too little free memory | Close programs that use the card, or use a smaller model |
| BF16 weights only | Get the original BF16 version, not FP8, GGUF or 4-bit |

Anything else: [open an issue](https://github.com/drogongod/LosslessQuinaryStudio-Prototype/issues) and paste what it said.

## License

Copyright (c) Jonathan David Wint. [PolyForm Noncommercial 1.0.0](LICENSE): free for personal, study, research and other noncommercial use. Commercial use needs a paid license, see [COMMERCIAL.md](COMMERCIAL.md). Because of that rule this is *source-available*, not "open source" in the strict sense. Models keep their own licenses. Other people's software: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
