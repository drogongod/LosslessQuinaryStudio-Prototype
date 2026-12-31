# Test results

Run on 2026-12-31. Unless it says otherwise, on one laptop: Intel i9-13980HX, 32 GB RAM, NVIDIA RTX 4090 Laptop (16 GB), Windows 11. Every test can be repeated with the commands shown.

**A word-piece** (token) is about three quarters of a word.

## 1. Is it really lossless? Yes, bit for bit

After converting, the program unpacks every part again from the finished file and compares its SHA-256 with the original's.

| Model | Original | Converted | Parts that match exactly |
|---|---|---|---|
| Qwen3-1.7B | 4.06 GB | 2.32 GB (57%) | 311 of 311 |
| Gemma 4 12B | 23.92 GB | 16.10 GB (67%) | all |

Qwen3-1.7B stores its word table twice; the converter keeps it once, which is part of its bigger saving. Counted per weight, both come to about 10.8 bits instead of 16.

`python egypt/egypt_model.py check CONVERTED_FOLDER`

## 2. Does the converted model behave like the original?

Qwen3-1.7B reading the same 2,000 word-pieces ([tests/long_text.txt](tests/long_text.txt)). The yardstick is the original model calculated in full 32-bit precision.

| Compared with the 32-bit original | Same next word | Score difference | Perplexity |
|---|---|---|---|
| Original, 32-bit (yardstick) | 100% | 0 | 21.596 |
| Original, at its normal 16 bits | 98.55% | 1.250% | 21.616 |
| **Converted, this engine** | **99.50%** | **0.281%** | **21.588** |

The weights are identical, so why is it not 100%? Because every engine rounds a little *while calculating*. This one keeps more digits on the way than the usual 16-bit calculation, so it lands closer to the exact answer. In the 0.5% where the next word differed, the two candidates were almost tied (at most 0.011 apart in score).

`python tests/test_compare.py ORIGINAL_FOLDER CONVERTED_FOLDER`

Gemma 4 12B (the instruction-tuned family), 57 word-pieces: 56 of 57 the same next word, score difference 0.66%; the original at 16 bits: 56 of 57 and 2.96%. This is a small test.

## 3. Do the processor and the graphics card agree? Yes, exactly

Scores are whole numbers, so they can be compared exactly.

| Model | Scores compared | Different |
|---|---|---|
| Qwen3-1.7B | 9,116,160 | 0 |
| Gemma 4 12B | 3,932,160 | 0 |

`python tests/test_card.py CONVERTED_FOLDER`. The self-test (`tests/test_quick.py`) also compares your computer's answers with a fingerprint from the author's.

## 4. Speed

Word-pieces a second, one conversation at a time.

| Point in the talk | word 20 | 250 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|
| Qwen3-1.7B, graphics card | 35 | 38 | 38 | 32 | 27 |
| Qwen3-1.7B, processor | 12.5 | 12.3 | 12.3 | 11.8 | 10.8 |
| Gemma 4 12B, graphics card + processor | 6.4 | 7.1 | 6.8 | 5.7 | 5.1 |

Gemma 4 12B does not fit completely on a 16 GB card (15.0 of 16.1 GB does), so the processor does the rest. On the processor alone it ran at about 1.9.

The original Qwen3-1.7B in PyTorch / Transformers 5.9 on the same laptop: graphics card at 16 bits, typically 19, best 32; processor at 32 bits, about 7; processor at 16 bits, 1.3.

`python tests/test_speed.py CONVERTED_FOLDER [--card]` and `python tests/speed_original.py ORIGINAL_FOLDER`

**Read this fairly:** PyTorch is not the fastest way to run a model. Dedicated engines such as llama.cpp were not measured, and 4-bit models in them will be both smaller and much faster than this. They also throw most of each weight away, which this does not.

## 5. Is there really no multiplication?

- **Processor engine:** the test takes the finished program apart and looks at every instruction in every routine that runs the model. No multiply or divide instruction was found. (`python tests/test_model.py math`)
- **Graphics card engine:** it does the weight tables only. The test looks at both the intermediate code and the real chip instructions: no multiplications of values. NVIDIA chips do some plain additions and moves with an instruction called IMAD (multiplying by one); the test checks that these are only that. (`python tests/test_card.py`)

Loading and converting may multiply when working out where things are stored.

## 6. Does it work on other computers?

Every change is built, installed and tested on two clean GitHub machines, one Windows and one Linux: [see the runs](https://github.com/drogongod/LosslessQuinaryStudio-Prototype/actions). They have no graphics card, so this covers the processor engine. A tiny made-up model gives **exactly the same whole numbers** there as on the author's laptop, and a tiny made-up Gemma 4 agrees with the standard Transformers library.

## 7. What has not been tested

- Talks longer than 2,048 word-pieces (the current limit), or standard benchmark suites such as MMLU.
- Energy use.
- AMD or Intel graphics cards (not supported), and NVIDIA cards other than the one above.
- Models other than Qwen3-1.7B and Gemma 4 12B. Other plain Qwen3 sizes should work; please report what you find.
