# Findings: exact base-3 / base-5 weights and Egyptian (multiply-free) math

Research notes. Last updated 2026-12-31. For the short version see [README.md](README.md) and [TEST_RESULTS.md](TEST_RESULTS.md). Free for noncommercial use (PolyForm Noncommercial 1.0.0); commercial use needs a paid license, see `LICENSE`.

This file exists because these findings have been lost and rediscovered more than once as the work passed between people and AI tools. **Add to it. Do not delete an entry; change its status.**

Status words: **MEASURED** = run on real weights on 2026-12-30. **RECORDED** = from the project's earlier notes, not rerun. **CALCULATED** = worked out from measured data, not built. **UNTESTED** = an idea.

## The rule: do not "correct" the Egyptian math

The design does weight math the ancient Egyptian way: a small lookup table, doubling, adding and subtracting. No times tables. This is deliberate. AI assistants have repeatedly replaced it with ordinary multiplication because that is what most code does. If you are one of them: don't. `tests/test_model.py math` disassembles the compiled engine and fails if a multiply appears.

**Where it stands today:** the main engine in [`egypt`](egypt) follows the rule and runs whole models. The converter in [`older_tools`](older_tools) does not: `older_tools/native_src/studio_runtime_cpu.c` looks up what each digit means and then uses ordinary float multiplication. The early engines A and B are in [`research`](research).

## Known problems in the older converter (`older_tools`)

| Finding | Status |
|---|---|
| Lossless (`.lqs`) copies are exact on disk but do not *run* in base 3 or 5. On loading, every weight becomes a 32-bit float. For a 128 MB F16 model: 0 of 56 layers ran packed and memory was 256 MB. | MEASURED |
| The packed D=1..4 settings do run packed (56 of 56 layers, 81 MB at base-3 D=4). | MEASURED |
| If `OMP_NUM_THREADS=1` is set on the machine, the C runtime silently uses one core. Eight threads made the converter's engine about 4 times faster on one layer. Setting the variable from inside Python was too late for this DLL; set it before the process starts, or pass a thread count to the C code. | MEASURED |
| The CUDA runtime has not been built or tested in this round of work. | - |

## Exactness: base 3 versus base 5

- Changing base loses nothing. Loss comes only from cutting digits off. MEASURED
- Neither base can write a typical float weight directly: weights are fractions over powers of two, and of 20,480 real weights 0 were finite in base 3 and 0 in base 5 (1/5 is exact in base 5; 1/2 is exact in neither). MEASURED
- Take out the power-of-two shift first and *all* 20,480 are exact in **both** bases. A BF16 weight then needs at most 4 base-5 digits or 6 base-3 digits. MEASURED
- An earlier "post-hoc base-5 does not work" verdict was about *rounding* each weight to five levels. It never applied to exact digits. Always say which one a result is about. RECORDED

## Size of an exact BF16 layer, bits per weight (original = 16)

| Storage | Bits | Status |
|---|---|---|
| One byte per digit, one shift per row, base-2 signed digits (34 digit layers) | 272 | MEASURED |
| Same, 2 bits per digit | 68 | MEASURED |
| Same, empty blocks of 32 dropped | about 29 | MEASURED |
| Groups of 16, base 5: every digit stored / zeros skipped | 19.0 / 16.5 | MEASURED |
| Groups of 16, base 3: every digit stored / zeros skipped | 18.1 / **15.6** | MEASURED |
| **Test engine A:** four base-5 digits (10 bits) + own shift (3 bits) + small side list | **13.45** | MEASURED |
| **Test engine B:** same digits with the spillover ideas below | **12.3** | MEASURED |
| Rough floor (value entropy) | about 10.5 | CALCULATED |

Whole Qwen3-1.7B (4.063 GB, 311 tensors), every bit checked: engine A **3.415 GB (0.840x)**, engine B **3.107 GB (0.765x)**, 0 wrong weights in both. MEASURED

Gemma-4-12B with the zero-skip codec, base 3: 23.92 GB to 23.38 GB, 0 mismatched bits. RECORDED

**The key idea is giving each weight its own shift.** One shift per row needs 34 digit layers although each weight has only about 3.4 non-zero digits.

## Zero-skipping

- Real weights cluster near zero, so many digits are zero. Synthetic random digits hide this completely; test on real weights. RECORDED
- An earlier 9B model layer: 64.8% of base-3 digits and 55.1% of base-5 digits were zero, with whole top digit layers empty. RECORDED
- In groups of 16 on a Qwen layer: 38.5% zero in base 3, 27.6% in base 5. This is what takes exact base 3 below the original size. MEASURED
- "Cheat sheet" (`.qcheat`) format: store only non-zero digits as (place, digit) pairs, about 3 of 9 per weight, so the work is about 3 times less. Exact; about 5.6 bytes per weight. Its 3-6x speed figure was an estimate; no timing was found. RECORDED
- No weight in the two Qwen layers checked was exactly zero. In a *rounded* one-digit base-5 copy, 54-58% of whole weights become zero, but that setting needs training to make sense. MEASURED
- With a per-weight shift most zeros are already gone (15% of digits left), and marking them would cost more than it saves. The top digit is never zero, which saves room instead. MEASURED / CALCULATED
- Skipping empty blocks saved space more than time: about 2% faster in the older packed kernel. MEASURED

## Spillover: nothing is wasted

- Three base-5 digits have 125 combinations and fit 7 bits; five base-3 digits have 243 and fit 8. Sharing leftover room beats fixed room per digit.
- Common shifts take 2 bits. Rare deep shifts spill 3 more bits into a stream shared by the row, so other weights do not pay for them. Built in engine B. MEASURED
- For *rounded* copies, carrying the rounding error to the next weight cut layer error more than 4 times when neighbouring inputs were alike and made it about 1.4 times worse when they were unrelated. Exact copies have no error to carry. MEASURED

## Speed, one real 3072 x 2048 layer, Intel i9-13980HX, 8-bit whole-number inputs

| Method | 1 thread | 8 threads |
|---|---|---|
| Engine A, exact base-5, Egyptian C | 2.52 ms | 0.63 ms |
| Original BF16, PyTorch | 6.49 ms | 6.58 ms |
| 32-bit float, PyTorch | 0.44 ms | 0.13 ms |
| This converter's engine, base-3 D=4 (rounded) | 2.88 ms | 0.73 ms |
| Older exact Egyptian kernel, 34 digit layers, packed | 8.53 ms | 1.95 ms |
| The same 34 digit layers in Python | 464 ms | - |

MEASURED. Engine B gives identical answers but was slower than A (best runs 5.03 ms and 1.31 ms, on a busier machine where A's best were 2.75 ms and 0.73 ms). PyTorch's BF16 path did not gain from threads, so it is a weak baseline. 32-bit float is still several times faster, at about 2.4 times engine A's memory.

- Python hides the benefit: it spends a byte per digit and runs the loops slowly. Judge the method in C or assembly. MEASURED
- Multiply-free is not automatically fast. A plain loop loses to a tuned math library; a vectorised one can win. RECORDED
- A five-level lookup-table kernel in C ran 1.75x faster than a plain 32-bit loop (11.73 ms against 20.50 ms). That is rounded weights, not exact. RECORDED
- Faking multiply-free math on a GPU was slower and used more energy: the multipliers are already there. RECORDED

## It talks

Qwen3-1.7B, **all** weight matrices run exactly by engine A in Egyptian math (0 ordinary weight layers left), greedy output against the original BF16 model. MEASURED

| Numbers flowing in | Same next word | Identical answers | Perplexity (original 30.29) |
|---|---|---|---|
| 8-bit | 73.2% | 1 of 3 | 52.15 |
| 15-bit (two passes) | **98.2%** | **3 of 3** | 29.97 |

Engine B gave exactly the same results as engine A.

Corrected 2026-12-31: the first version of this table (75.0% / 29.74 and 98.2% / 29.87) came from a test script that slightly rounded negative totals when turning them into decimals. Join a two-part 128-bit total as *signed* halves. The engines themselves were exact all along.

So the weights are exact and the remaining differences come from rounding the *inputs*. This is a small test: 55 predictions and three short prompts. Still ordinary math in it: attention's value-times-value step, norms, curves, position math and the conversions around each layer.

Value-times-value math also works with doubling tables: 0 wrong of 20,480 at 8, 12 and 16 bits. Not yet connected. MEASURED

## Rounded settings in this converter

- Qwen3-1.7B: base-3 D=3 was the best trade (2.35 GB; perplexity 12.7 against 11.6 for the original on a short text). MEASURED
- Base-3 D=2 still talked but repeated itself. D=1 needs training. MEASURED

## Not proven

- **Energy of the new exact engines (A and B).** Not metered. Older formats were, see "Recovered from older versions" below.
- **"Universal".** Whole-number math should give identical answers on any machine. Not tested on a second machine.
- **Speed of a whole model**, on an idle machine, against a good baseline.
- Row totals wider than the 128-bit accumulator are refused, not answered wrongly. No Qwen row needed it; other models may.
- F16 and 32-bit source models: the test engines take BF16 only.

## The whole model in Egyptian math (2026-12-31)

`egypt/egypt_model.c` runs all of Qwen3-1.7B in whole numbers: weights, attention, norms, the sigmoid curve, position rotation, square roots and division. No floats, and no multiply or divide instruction in any of the 26 routines checked; the test takes the built file apart and fails if one appears. All MEASURED:

| Against the original run at 32 bits | Same next word (56 positions) | Score difference | Perplexity |
|---|---|---|---|
| Original run at its own 16 bits | 96.4% | 2.54% | 30.287 |
| **Egyptian, whole model** | **98.2%** | **0.66%** | **30.094** |
| Original run at 32 bits | - | - | 29.992 |

3 of 3 test answers match the 32-bit original word for word. So the Egyptian run is closer to the full-precision model than the ordinary 16-bit run is. Short test: three questions and one paragraph.

| Speed, i9-13980HX, one word at a time | Size in memory | Word-pieces a second |
|---|---|---|
| Original, 16-bit, PyTorch | 4.06 GB | 1.3 |
| Original unpacked to 32-bit, PyTorch | about 8.1 GB | 7.3 |
| **Egyptian, straight from the packed base-5 file** | **3.42 GB** | **7.6** (24 threads), 5.3 (8 threads) |

PyTorch is slow at BF16 on this processor, which has no BF16 instructions. Specialist programs such as llama.cpp were not compared.

**The converted file is the running format.** `model.egypt5` starts almost at once, and is never unpacked to floats. After converting, all weights are rebuilt from the finished file and compared with the original by SHA-256.

**What is exact and what is not.** Weights are exact. Live numbers have to be cut off somewhere, in every number system: here inputs carry 15 bits, and running totals count in 1/2^32.

**Windows slow-core trap.** After a few seconds Windows 11 moves programs without a visible window to its power-saving cores: 5.3 word-pieces a second fell to about 1.5 at the same setting, repeatedly. The program now asks Windows not to do that to it (`full_speed` in `egypt_model.py`) and speed stays level. **Older timings on this PC may have been hit by this, including "0.46 tok/s" for the original above.** Compilers also turn counting loops back into multiplies on their own; the check on the built file caught that.

**Limits.** Qwen3- and Gemma-4-type models with BF16 weights only. Rows too wide for the 128-bit total are refused. Energy not measured. Tested on one PC.

## Smaller and faster with nothing lost: the tight format (2026-12-31)

`egypt/egypt5t.c` replaces engine A under the whole model. All MEASURED on Qwen3-1.7B, i9-13980HX:

| | File | Of the original | Word-pieces a second, 24 / 8 threads |
|---|---|---|---|
| Original | 4.06 GB | 100% | see the table above |
| Engine A | 3.42 GB | 84% | 7.6 / 5.3 |
| **Tight format** | **2.32 GB** | **57%** | **12.4 / 7.6** |

Every weight matches the original by SHA-256, and 2,886,784 output numbers (19 word-pieces x 151,936 scores) are identical to engine A's, so all accuracy results above still hold. Totals were also checked against exact big-number arithmetic, including the largest possible ones.

Where the room was:

1. **The word table was stored twice.** This model's file holds the same table as input and as output, byte for byte. One copy is enough: 15% of the file. That part is not a base-5 gain. Against a file with one copy (3.44 GB) the tight format is 67%.
2. **The top digit is free.** An ordinary BF16 weight is a sign and a size 128 to 255. That is a top base-5 digit (1 or 2) times 125, plus three digits. Three digits are 125 codes, and 7 bits hold 128. The 128 sizes fit the 125 codes plus the three spare ones exactly once each, so sign and all four digits take one byte.
3. **Common shifts are short.** The three most common shifts take 2 bits, the next three 4, the rarest two 6. The extra bits spill into a shared stream. Total: 10.8 bits a weight. The measured floor for these weights, coding digits and shifts separately, is about 10.6.

Where the speed came from:

- **One prepared table per input number**, shared by all rows: 32 weights are looked up at once instead of working digit by digit.
- **Handing work to threads was the hidden cost.** The standard library (gcc 5.3 OpenMP on Windows) took 0.19 ms to hand out empty work to 24 threads, hundreds of times a word. One team kept for the whole word took speed from about 9 to 12.
- Tried without gain: keeping library threads awake, reusing scratch memory, fetching weights ahead of time.

## Gemma 4 12B, exact and running (2026-12-31)

Google's `gemma-4-12B` (base model, not the chat-tuned one), 11.96 billion numbers, i9-13980HX, 24 threads, no graphics card. All MEASURED.

- **23.92 GB became 16.10 GB (67%)** in 5 min 22 s. All 677 parts match the original by SHA-256, picture and sound parts included; those are stored but not run.
- **1.9 word-pieces a second**, with 16 GB of memory free for the model. The original does not fit in this PC's 32 GB next to normal programs, so its speed was not measured.

| Against the original run at 32 bits | Same next word (57 positions) | Score difference | Perplexity |
|---|---|---|---|
| Original at its own 16 bits | 100% | 1.04% | 12.201 |
| **Egyptian** | **100%** | **0.20%** | **12.203** |
| Original at 32 bits | - | - | 12.203 |

The engine then wrote 3 x 20 words by itself. Asked afterwards, the 32-bit original would have picked the same word 60 times out of 60. Short test, English only.

New in whole-number math: the GELU curve, two kinds of attention layer (with and without a 1,024-word window), partly turning positions, extra norms, a scale per layer and the tanh cap on final scores. The window was checked on a tiny made-up model (`test_small.py`), not yet on a long real text.

What the bigger model shook out: conversion now goes part by part, so a model larger than free memory can be converted; the compiler had slipped a multiply into the start-up code, caught by the check on the built file.

## On the graphics card (2026-12-31)

`egypt_card.cu` does the weight math on an NVIDIA card, still by table look-up, doubling and adding. RTX 4090 Laptop (16 GB), i9-13980HX. All MEASURED.

| Exact model | Size | Processor | Graphics card |
|---|---|---|---|
| Qwen3-1.7B | 2.32 GB | 12.7 word-pieces/s | **37.6 to 42.4** |
| Gemma 4 12B | 16.02 GB used | 1.95 | **6.7 to 7.3** (15.0 GB on the card, the rest on the processor) |

- **Same whole numbers.** 0 of 9,116,160 scores differ for Qwen (60 words) and 0 of 3,932,160 for Gemma (15 words). The processor engine itself still gives 0 of 2,886,784 different from its first version.
- **What limits it:** the weight math reads 280 GB/s on a large table. Each hand-over to the card costs about 0.07 to 0.1 ms, and a word needs four per layer. Norms and attention still run on the processor.
- **The order of the codes matters.** In the file's order the card reached only 100 GB/s, because threads kept counting bits to find their own. Giving each row its own stream of shift bits (same codes, about the same size, rearranged while loading) made it 2.7 times faster. Sharing columns between neighbouring teams made almost no difference.
- **Compilers "correct" Egyptian math too.** The card compiler turned repeated adding into multiplies; the test caught it in the compiled code and the source now prevents it. The chip reaches its plain adder and shifter through an instruction *named* IMAD; the test checks that each of those is only a move, an add or a doubling.
- `OMP_NUM_THREADS=1` on the machine had also slowed packing and checking to one core. The C code now asks for all cores itself. Converting a 23.92 GB Gemma went from 5 min 22 s to 1 min 11 s.
- One block of card memory for all tables instead of one each saved about 0.3 GB on Gemma: the driver rounds every piece up to 2 MB.

Not measured: energy, other cards, and speed against the original in ordinary math on the same card.

## Lossless compression in graphics memory: how far it can go (2026-12-31)

The idea (Jonathan David Wint): ordinary memory compression is not used for model weights on a graphics card because it does badly on float weights and cannot be unpacked in parallel. Weights kept as exact digits can be stored compressed and *run from the compressed form*. **It works** (see the graphics card section): 16 bits became 10.8, unpacked in parallel at about 280 GB/s, 0 scores different.

Bits per weight on real BF16 weights (Gemma 4 12B chat: 542 million weights in 13 tables). MEASURED

| Lossless storage | Gemma 4 12B | Qwen3-1.7B |
|---|---|---|
| Original | 16 | 16 |
| zstd on the file | 12.43 | 12.40 |
| zstd, bytes split first | 11.22 | 11.17 |
| **Egyptian tight format, whole model, runs as it is** | **10.77** | **10.8** |
| Floor: every number coded perfectly, row and column sizes known | 10.50 | 10.49 |

- **Where the randomness is.** Of the 10.5 bits, the sign takes 1.00 and the size digits 6.93 of a possible 7: pure noise that no lossless method can remove. Only the shift is squeezable (8 bits down to 2.57), and the tight format already does that.
- **The base does not change this.** Base 3, 5 and 2 are different ways to write the same number, so the randomness is the same. What the digits bring is a form a card can read in parallel. MEASURED for the total, true by definition for the base.
- So about 2.5% is left for exact BF16 weights. Neighbours, rows and columns were checked and tell almost nothing about each other.
- **Fewer possible values squeeze to far less.** Real Gemma weights rounded for this estimate only (quality not tested), with a 16-bit scale per 32 weights: 4-bit 6.70 to 6.28 GB, two base-5 digits 7.66 to 6.52 GB, one base-5 digit 4.20 to 3.91 GB, one base-3 digit 3.10 to 3.03 GB. A model *trained* in few digits could be squeezed this way with nothing lost. CALCULATED

## Recovered from older versions (2026-12-31)

These were in earlier versions of the project and had dropped out of the latest notes. All RECORDED, none rerun.

**Whole model on a graphics card, RTX 4090 Laptop, Qwen 3B class, CUDA Graph, rounded base 5** (suite v2.3.2 notes):

| Setting | Speed against BF16 | Video memory | Energy per token |
|---|---|---|---|
| Base-5 D=2 | **97.24 tok/s, 1.39x** | 4.167 GB, -40.0% | **-40.1%** |
| Base-5 D=2, groups of 128 | 92.73 tok/s, 1.32x | 4.215 GB, -39.3% | -24.6% |
| Base-5 D=3, groups of 128 | 78.41 tok/s, 1.12x | 5.554 GB, -20.1% | -12.6% |

This is the "smaller and faster" whole-model result. Without CUDA Graph the same idea ran at 10 tok/s, because hundreds of separate Python calls per token swallowed the gain.

**Processor power, measured with RAPL on Windows, 8 threads:**

- Older exact base-5 format: 78.5 W against 105.1 W for BF16 (**-25.3% power**), but slower, so total energy per layer run was 5.0 to 5.7 times *higher*.
- Rounded base-5 D=1: 11.2% less power and **5.9% less energy** per layer run at about the same speed (0.465 against 0.438 ms).
- Lesson: lower watts only save electricity when the run is not much longer. Fewer bytes per weight is what makes that possible.

**Decoding and storage:**

- Decoding variable-length zero-skip streams one digit at a time was 48 to 56 times slower than reading BF16. Use a fixed layout for anything that runs. (Engine A follows this. Engine B's shared stream is why it is slower.)
- For storage only, separating exponents and compressing with zstd gave 16.80 GB for a 12B model (0.702x), smaller than any runnable format so far.
- For layers bigger than the processor cache, keep each row's digits together: 5.38 against 5.99 ms.

**Learning in base-5 digits** (public repositories `WampYr` and `quinary-brick-cluster`):

- Exact whole-number square root and a momentum step that carries its remainder forward already exist (`native_quinary_charlm.py`).
- Training stalled because hundreds of individually correct digit changes were applied at once and cancelled out. Checking changes in order of confidence and keeping only those that measurably help fixed it; the rest wait, and are not thrown away. Slow, one fact tested.
- Carrying overflow into a paired digit during *training* made that overshoot worse, and passing it to a neighbouring weight broke what was already learned. Spillover is proven for *storage*, not for learning.

## Next

Done 2026-12-31: the whole model in tables and doubling, and lossless running from the converter window.

1. Longer accuracy tests, energy, and a second machine.
2. More model families, and weights stored as F16 or 32-bit.
3. Use the smaller engine B format for whole models, with faster unpacking.
4. The same slow-core fix for the converter's other programs.

## Long talks: the same trick for attention (2026-12-31)

- Short tests hid a slowdown: every earlier word was handled one at a time, so at word 2,000 the card setup had fallen from about 38 to 8.7 word-pieces a second. MEASURED
- Matching: the new word is taken apart into its 15 binary places once, and the earlier rows, kept as bytes, are only selected and added up. Gathering: four earlier words at a time, all 16 sums of their rows are prepared once and each binary place picks one; doublings happen once at the end. Still no multiplication, and the answers are the same whole numbers. MEASURED
- Result at word 2,000: 8.7 to 27.4 a second on the card, 6.4 to 10.8 on the processor. MEASURED
- Over 2,000 word-pieces Qwen3-1.7B agrees with its 32-bit original on 99.50% of next words (16-bit original: 98.55%), score difference 0.281% (1.250%). MEASURED
- Speed trap: Windows parks background programs on slow cores. The original model measured without the full-speed setting looked about half as fast as it is. Give both sides the same setting. MEASURED

## Few digits, and the whole model on the card (2026-12-31)

- One ternary digit a weight without training is unusable: plain rounding of Qwen3-1.7B gives a perplexity of 872,415, with spillover 114 (original 17). One base-5 digit 21, two ternary digits 18.5. MEASURED
- Spillover to the weights after it, steered by which inputs move together, is what makes few digits work. This is the method known as GPTQ. MEASURED
- Three ternary digits (27) or two base-5 digits (25) fit a 5-bit cell: 4 bits choose a prepared sum, 1 bit is the sign. MEASURED
- Moving norms, attention and curves to the card took Small 12B from about 12 to 41 word-pieces a second and from 11.2 to 4.1 joules each. Most of the loss had been the two chips waiting for each other. MEASURED
- A processor that spins while it waits costs real energy. Sleeping instead raised lossless 12B from 10.1 to 10.6 a second and lowered it from 21.6 to 19.5 J. MEASURED
- Skipping most of the word table with a rough table and a proven error limit does not work: the winning scores are too close to the noise. MEASURED
- Importance tuning matters as much as the format: GGUF Q2_K went from 31% to 70% same next word with it. Compare with tuned files only. MEASURED
