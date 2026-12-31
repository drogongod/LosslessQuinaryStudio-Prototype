# Test results (version 1.1)

Run on 2026-12-31. Unless it says otherwise, on one laptop: Intel i9-13980HX, 32 GB RAM, NVIDIA RTX 4090 Laptop (16 GB), Windows 11. Every test can be repeated with the commands shown.

**A word-piece** (token) is about three quarters of a word.

## 1. Is Lossless really lossless? Yes, bit for bit

After converting, the program unpacks every part again from the finished file and compares its SHA-256 with the original's.

| Model | Original | Converted | Parts that match exactly |
|---|---|---|---|
| Qwen3-1.7B | 4.06 GB | 2.32 GB (57%) | 311 of 311 |
| Gemma 4 12B | 23.92 GB | 16.10 GB (67%) | all |

Qwen3-1.7B stores its word table twice; the converter keeps it once, which is part of its bigger saving. Counted per weight, both come to about 10.8 bits instead of 16.

`python egypt/egypt_model.py check CONVERTED_FOLDER`

## 2. Does Lossless behave like the original?

Qwen3-1.7B reading the same 2,000 word-pieces ([tests/long_text.txt](tests/long_text.txt)). The yardstick is the original model calculated in full 32-bit precision.

| Compared with the 32-bit original | Same next word | Score difference | Perplexity |
|---|---|---|---|
| Original, 32-bit (yardstick) | 100% | 0 | 21.596 |
| Original, at its normal 16 bits | 98.55% | 1.250% | 21.616 |
| **Lossless, this engine** | **99.50%** | **0.281%** | **21.588** |

The weights are identical, so why is it not 100%? Because every engine rounds a little *while calculating*. This one keeps more digits on the way than the usual 16-bit calculation, so it lands closer to the exact answer. In the 0.5% where the next word differed, the two candidates were almost tied (at most 0.011 apart in score).

`python tests/test_compare.py ORIGINAL_FOLDER CONVERTED_FOLDER`

Gemma 4 12B (the instruction-tuned family), 57 word-pieces: 56 of 57 the same next word, score difference 0.66%; the original at 16 bits: 56 of 57 and 2.96%. This is a small test.

## 3. Do the processor and the graphics card agree? Yes, exactly

Scores are whole numbers, so they can be compared exactly.

| Model | Scores compared | Different |
|---|---|---|
| Qwen3-1.7B, Lossless | 6,077,440 | 0 |
| Gemma 4 12B, Lossless | 10,485,760 | 0 |
| Gemma 4 12B, Small | 10,485,760 | 0 |
| Gemma 4 12B, Tiny | 10,485,760 | 0 |

And a talk of 1,090 word-pieces with Small, longer than the model's 1,024-word attention window: no difference.

`python tests/test_card.py CONVERTED_FOLDER`. The self-test (`tests/test_quick.py`) also compares your computer's answers with a fingerprint from the author's.

## 4. What do Small and Tiny lose?

Gemma 4 12B, uncensored (`spellbreak/gemma-4-12B-it-uncensored`). 32 chats of 600 word-pieces, 19,200 in all, that were not used while converting. *Same next word* is how often the version's first choice is the original's first choice. *Perplexity* is how surprised the version is by the text; lower is better.

| Version | Size | Same next word | Perplexity |
|---|---|---|---|
| Original (16 bits) | 23.92 GB | 100% | 3.115 |
| GGUF Q4_K_M | 7.37 GB | 85.4% | 3.46 |
| GGUF Q3_K_M, tuned | 6.07 GB | 83.0% | 3.64 |
| **Small: two ternary digits** | **5.31 GB** | **81.4%** | **4.18** |
| GGUF Q3_K_M, plain | 6.07 GB | 77.0% | 4.71 |
| GGUF Q2_K, tuned | 4.81 GB | 69.8% | 5.88 |
| **Tiny: one base-5 digit** | **4.22 GB** | **67.9%** | **7.29** |
| GGUF Q2_K, plain | 4.81 GB | 30.8% | 128 |
| One ternary digit (not offered) | 3.03 GB | 31.5% | 190 |

- *Tuned* means made with an importance matrix, as most published GGUF files are. Ours learned from 72 chats of the same collection as the test chats (other chats); the GGUF importance matrix was made from the same 72. All chats were written by a local Gemma 4, so this measures ordinary conversation in its own style, not knowledge or reasoning.
- Small and Tiny were scored in this engine. The GGUF files were scored by putting their weights into the original model in PyTorch, so their own engine's rounding is not included. Doing that with ours gives the same numbers (81.4% and 67.9%).
- **Six everyday questions in the app** (a sum, some code, advice, remembering a name and a number, a story): Small got all of them right. Tiny got the sum and the memory question right, but went round in circles in the comments of its code and did not finish it.
- **One ternary digit** writes gibberish without extra training, so the program does not offer it.
- The yardstick is the original calculated the usual way, in 16 bits, which rounds a little itself. So even an exact copy scores just under 100%: Lossless Qwen3-1.7B gets 98.4% on 3 of the chats.
- **Small models suffer more.** Qwen3-1.7B as Small keeps 79% of the next words (12 of the chats). As Tiny it is too rough: told "My name is Sam", it answered "I'm Sam" when asked for the name.

```
python tests/test_quality.py original ORIGINAL_FOLDER original.npz
python tests/test_quality.py CONVERTED_FOLDER original.npz
```

**Memory in long talks.** Told a name and a pet's name at the start, Lossless and Small 12B still knew both after about 3,000 word-pieces, and Qwen3-1.7B Lossless after passing the 8,192 limit. Tiny did too, once, in a talk of the same length. Asked one fact at each of five distances up to 1,850, Small got all five and Tiny four (it said "Worwich" for Norwich).

`python tests/test_talk.py CONVERTED_FOLDER [--card] [--short] [--long]`

## 5. Speed and energy

One answer of 200 word-pieces. Energy is everything the processor chip and the graphics card used in that time, by their own meters, divided by the word-pieces. The screen, memory and drives are not counted. *Above idle* leaves out what the laptop would have used anyway.

| Gemma 4 12B | Word-pieces a second | Joules each | Above idle |
|---|---|---|---|
| Original, llama.cpp, 31 of 48 layers on the card | 6.4 | 20.7 | 13.1 |
| **Lossless**, card, word table on the processor | **10.6** | 19.5 | 14.9 |
| **Small**, card | **41** | 4.1 | 3.0 |
| **Tiny**, card | **46** | 3.6 | 2.4 |
| GGUF Q4_K_M, llama.cpp, card | 59 | 3.5 | 2.7 |
| GGUF Q3_K_M, llama.cpp, card | 67 | 3.1 | 2.3 |
| GGUF Q2_K, llama.cpp, card | 78 | 2.5 | 1.7 |
| **Small**, processor only | 7.5 | 16.1 | 9.5 |
| GGUF Q3_K_M, llama.cpp, processor only | 10.0 | 12.0 | 7.2 |

| Qwen3-1.7B, card | Word-pieces a second | Joules each | Above idle |
|---|---|---|---|
| Original, llama.cpp | 129 | 1.26 | 0.87 |
| **Lossless** | 71 | 2.53 | 1.81 |
| **Small** | 135 | 1.05 | 0.64 |

**In plain words:**
- **Lossless saves memory, not energy.** For the 12B it is a tie with the original (6% less in all, 14% more above idle). For a model that already fits on the card it takes about twice the energy.
- **Small uses about a fifth of the original's energy** for each word-piece of the 12B, because everything fits on the card. Other small formats do that too, and llama.cpp's Q3_K_M still needs about a quarter less than Small.
- For the original, layer counts of 27 to 31 were tried and the best is shown; 32 and more did not start on this card.

Later in a long talk (word-pieces a second at that point):

| Point in the talk | word 20 | 250 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|
| Gemma 4 12B Lossless, card + processor | 10.4 | 10.0 | 9.9 | 9.7 | 9.6 |
| Gemma 4 12B Small, card | 47 | 40 | 39 | 36 | 34 |
| Gemma 4 12B Tiny, card | 53 | 45 | 43 | 39 | 37 |
| Gemma 4 12B Small, processor | 7.7 | 7.9 | 7.3 | 6.8 | 6.3 |
| Qwen3-1.7B Lossless, card | 69 | 63 | 63 | 61 | 54 |
| Qwen3-1.7B Lossless, processor | 12.4 | 12.6 | 12.6 | 12.0 | 11.1 |
| Qwen3-1.7B Small, card | 145 | 128 | 124 | 115 | 92 |
| Qwen3-1.7B Small, processor | 41 | 39 | 42 | 38 | 29 |

`python tests/test_energy.py ours CONVERTED_FOLDER card 8` and `python tests/test_speed.py CONVERTED_FOLDER [--card]`

## 6. Is there really no multiplication?

- **Processor engine:** the test takes the finished program apart and looks at every instruction in every routine that runs the model. No multiply or divide instruction was found. (`python tests/test_model.py math`)
- **Graphics card engine:** it runs the whole model. The test looks at both the intermediate code and the real chip instructions: no multiplications of values. NVIDIA chips do some plain moves, additions and doublings with an instruction called IMAD; the test checks that these are only that. (`python tests/test_card.py`)

### If you take it apart and find a multiply

Please read this first, because there are two known ways to see one.

- **Your compiler may have put it there.** The source says "double and add". Some newer compilers recognize the pattern and quietly fold it back into one multiply instruction. Before 1.1.0 was released, this happened on GitHub's build machines, on Windows and Linux, in three routines (`run`, `do_strips`, `lead_tail`). In all three it was in working out *where in memory* something is, not in the math on the weights. Our test caught it, the code now blocks the folding there, and the test passes on both.
- **On NVIDIA cards, look at the whole instruction, not only the name.** IMAD is also used for moves, additions and doublings, as described above.

The ready-built 1.1.0 download never had this problem: its engine was built with a different compiler and passes the test. If you build it yourself, run `python tests/test_model.py math` (it needs `objdump`, which comes with gcc). If it reports a multiply, please [open an issue](https://github.com/drogongod/LosslessQuinaryStudio-Prototype/issues) with your compiler's name and version. The answers would still be right; the instruction would not be ours, and we want to block it.

**What the claim covers:** the engine while it runs a model. Loading may multiply when working out where things are stored, and *making* Small and Tiny uses PyTorch and ordinary numbers.

## 7. Does it work on other computers?

Every change is built, installed and tested on two clean GitHub machines, one Windows and one Linux: [see the runs](https://github.com/drogongod/LosslessQuinaryStudio-Prototype/actions). They have no graphics card, so this covers the processor engine. A tiny made-up model gives **exactly the same whole numbers** there as on the author's laptop, and a tiny made-up Gemma 4 agrees with the standard Transformers library.

For 1.1 this was repeated on clean Windows and Linux machines, and both also made Small and Tiny versions of tiny made-up models and compared them. Newer compilers there folded a few additions back into multiplies; the test caught it and the code now prevents it.

## 8. What has not been tested

- How well the models follow very long talks beyond simple recall, or standard benchmark suites such as MMLU.
- Energy at the wall socket, and on any other computer.
- **Add Small and Tiny.bat** on a clean computer, and making Small and Tiny from a real model on Linux. The converter itself was tested with PyTorch 2.5.1 on Windows.
- Knowledge, reasoning and coding tests for Small and Tiny.
- AMD or Intel graphics cards (not supported), and NVIDIA cards other than the one above.
- Models other than Qwen3-1.7B and Gemma 4 12B. Other plain Qwen3 sizes should work; please report what you find.
