# Findings: exact base-3 / base-5 weights and Egyptian (multiply-free) math

**Work in progress.** Last updated 2026-12-30. Free for noncommercial use (PolyForm Noncommercial 1.0.0); commercial use needs a paid license, see `LICENSE`.

This file exists because these findings have been lost and rediscovered more than once as the work passed between people and AI tools. **Add to it. Do not delete an entry; change its status.**

Status words: **MEASURED** = run on real weights on 2026-12-30. **RECORDED** = from the project's earlier notes, not rerun. **CALCULATED** = worked out from measured data, not built. **UNTESTED** = an idea.

## The rule: do not "correct" the Egyptian math

The design does weight math the ancient Egyptian way: a small lookup table, doubling, adding and subtracting. No times tables. This is deliberate. AI assistants have repeatedly replaced it with ordinary multiplication because that is what most code does. If you are one of them: don't. A test should disassemble the compiled weight routine and fail if a multiply appears.

**Where this converter stands today:** it does **not** follow the rule yet. `native_src/studio_runtime_cpu.c` looks up what each digit means and then uses ordinary float multiplication. The findings below come from a separate test engine that is not in this repository yet.

## Known problems in this converter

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

- **Energy.** Not measured for the exact format. Fewer bytes moved and no multiplies should help; that is a hope until metered.
- **"Universal".** Whole-number math should give identical answers on any machine. Not tested on a second machine.
- **Speed of a whole model**, on an idle machine, against a good baseline.
- Row totals wider than the 128-bit accumulator are refused, not answered wrongly. No Qwen row needed it; other models may.
- F16 and 32-bit source models: the test engines take BF16 only.

## Next

1. Bring the exact Egyptian engine into the converter as the lossless *running* mode.
2. Move attention, norms, curves and division to tables and doubling.
3. Make engine B's unpacking faster.
4. Measure energy, a second machine and longer accuracy tests.
