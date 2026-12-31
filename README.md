# LosslessQuinaryStudio

**Shrinks a language model to about two thirds of its size without changing a single bit, and runs it straight from the small file.** On an ordinary processor or an NVIDIA graphics card, with no multiplication in the weight math.

By Jonathan David Wint. Free for noncommercial use; [making money with it needs a paid license](COMMERCIAL.md).

[![tests](https://github.com/drogongod/LosslessQuinaryStudio-Prototype/actions/workflows/test.yml/badge.svg)](https://github.com/drogongod/LosslessQuinaryStudio-Prototype/actions)

![The chat window](docs/chat.png)

> ### Please read this first
> - **This does not work with llama.cpp, Ollama, LM Studio, vLLM or Transformers.** The `.egypt5` files are a new format, and today only this program runs them. If you want to add support somewhere else, the format is written down in [FORMAT.md](FORMAT.md).
> - **This is not quantization.** A 4-bit GGUF is smaller and faster than this, because it throws most of each weight away. Here every bit comes back.
> - **It is young.** Version 1.0. The speeds and the graphics card come from one laptop and two models; clean Windows and Linux machines test the processor engine on every change. Bug reports are welcome.

## What you get

**Lossless: the free lunch.** 🥪 A smaller file, and every bit still there.

| Model, nothing rounded | Original | Converted, and it runs like that | Graphics card | Processor |
|---|---|---|---|---|
| Qwen3-1.7B | 4.06 GB | **2.32 GB** (57%) | 27 to 38 a second | 11 to 12.5 a second |
| Gemma 4 12B | 23.92 GB | **16.10 GB** (67%) | 5 to 7 a second, together with the processor | about 1.9 a second |

Speeds are word-pieces (tokens) a second for one conversation up to 2,000 long, on an RTX 4090 Laptop with 16 GB and an i9-13980HX.

**Does it still behave like the original?** Compared with Qwen3-1.7B in full 32-bit precision over 2,000 word-pieces:

| | Same next word | Score difference |
|---|---|---|
| The original at its normal 16 bits | 98.55% | 1.250% |
| **Converted, this engine** | **99.50%** | **0.281%** |

All tests, the commands to repeat them, and what has *not* been tested: **[TEST_RESULTS.md](TEST_RESULTS.md)**.

## Install (Windows)

1. Install [Python](https://www.python.org/downloads/) 3.10 or newer. Tick **Add python.exe to PATH**.
2. Download the **windows.zip** from [Releases](https://github.com/drogongod/LosslessQuinaryStudio-Prototype/releases) and unpack it. (The green *Code* button gives you the source without the ready-built engine.)
3. Double-click **Install.bat**. It sets everything up inside that folder and tests the engine on your computer.
4. Double-click **Start Studio.bat**.

**You need:** a processor with AVX2 (most since 2013 to 2015), and free memory a little larger than the converted file. The graphics card is optional: NVIDIA RTX 20 series or newer with a current driver.

<details><summary>Linux</summary>

```sh
sudo apt install gcc python3-venv python3-tk
git clone https://github.com/drogongod/LosslessQuinaryStudio-Prototype && cd LosslessQuinaryStudio-Prototype
sh install.sh
.venv/bin/python studio.py
```
Processor only for now.
</details>

## Use it

**Run a model that is already converted:** download the whole model folder, open the **Chat** tab, choose the folder, press **Load**.

**Convert one yourself:** download a **Qwen3** or **Gemma 4** model in its original `.safetensors` form (BF16, not GGUF). In the **Convert** tab choose its folder and a new empty folder. The original is only read. Every weight is checked against it before the program says *Done*.

Without the window:
```bat
.venv\Scripts\python egypt\egypt_model.py convert MODEL_FOLDER NEW_FOLDER
.venv\Scripts\python egypt\egypt_model.py check NEW_FOLDER
.venv\Scripts\python egypt\egypt_chat.py NEW_FOLDER --card
```

**Limits today:** text only (picture and sound parts are kept exactly but not run); Qwen3 and Gemma 4 without mixture-of-experts; talks up to 2,048 word-pieces; it always picks the likeliest next word, so the same question gets the same answer.

## The idea

Ordinary compression does badly on model weights, and memory that has to be unpacked first saves nothing while the model runs. So the weights are not stored as floating-point numbers at all:

1. Take the power of two out of each weight. What is left is a small whole number, and it is always *exactly* four base-5 digits. Three of those digits have 125 combinations, which fill 7 bits (128) almost perfectly; the fourth fits in what is left over.
2. Common shifts take 2 bits. Rare ones spill over into a shared stream, so nothing pays for room it does not use.
3. The blocks can be read independently, so every thread of a processor or graphics card can use them directly, in the compressed form.
4. The math is done the ancient Egyptian way: prepare a small table, then look up, double and add. There is no multiplication, on purpose.

The result is about 10.8 bits a weight. The information in 16-bit weights has a floor near 10.5 bits, so there is little left to gain without losing something.

## What is in here

| | |
|---|---|
| `studio.py` | the window |
| `egypt/` | the engine: C for the processor, CUDA for the card, and the converter |
| `tests/` | every test in [TEST_RESULTS.md](TEST_RESULTS.md) |
| [FORMAT.md](FORMAT.md) | the file format, for people who want to support it elsewhere |
| [FINDINGS.md](FINDINGS.md) | the research notes: what was tried, measured and rejected |
| [CHANGELOG.md](CHANGELOG.md) | what changed |
| `research/`, `older_tools/` | early engines, and the previous base-3/base-5 tools |

Building the engine yourself: `egypt\build.bat` needs gcc (MinGW-w64), and for the card the NVIDIA CUDA toolkit and the Visual Studio C++ build tools.

## If something goes wrong

| It says | Do this |
|---|---|
| Python was not found | Install Python with **Add python.exe to PATH** ticked, then run `Install.bat` again |
| The engine is missing | You have the source; get `windows.zip` from Releases |
| No usable NVIDIA graphics card | Update the NVIDIA driver, or choose *Processor*. The answers are the same |
| Only plain Qwen3-type and Gemma-4-type models | Other designs are not supported yet |
| BF16 weights only | Get the original BF16 version, not FP8, GGUF or 4-bit |

Anything else: [open an issue](https://github.com/drogongod/LosslessQuinaryStudio-Prototype/issues) and paste what it said.

## License

Copyright (c) Jonathan David Wint. [PolyForm Noncommercial 1.0.0](LICENSE): free for personal, study, research and other noncommercial use. Commercial use needs a paid license, see [COMMERCIAL.md](COMMERCIAL.md). Because of that rule this is *source-available*, not "open source" in the strict sense. Models keep their own licenses. Other people's software: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
