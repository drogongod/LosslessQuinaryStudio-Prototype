# The .egypt5 format, version EGYPT5_EXACT_2

For anyone who wants to read these files in another program. The reference is `egypt/egypt5t.c` (packing and unpacking) and `egypt/egypt_model.py` (the file around it). The code is free for noncommercial use only; to use it in software under another license, see [COMMERCIAL.md](COMMERCIAL.md).

All numbers are little-endian.

## The file

| Bytes | What |
|---|---|
| 0 to 7 | `n`, the length of the header (unsigned 64-bit) |
| 8 to 8+n | the header: JSON, padded with spaces |
| from 8+n, rounded up to a multiple of 64 | the data |

The header:

| Name | Meaning |
|---|---|
| `kind` | `"EGYPT5_EXACT_2"` |
| `bytes` | length of the data |
| `shapes` | part name -> `[rows, columns, padded columns]` for tables, or the plain shape for parts kept raw |
| `parts` | `"part name\|array"` -> `[number type, shape, offset in the data]`; every array starts at a multiple of 64 |
| `same` | part name -> the name of an identical part that is stored instead |
| `sha256` | part name -> SHA-256 of the original BF16 bytes |
| `not_run` | parts kept exactly that this engine does not use |

Small parts such as norms have one array, `raw`: the original BF16 bits. Tables have eight: `blocks top spill deep spillat deepat base low`.

## A table

A BF16 weight is a sign, an exponent `e` (8 bits) and 7 size bits: a size of 128 to 255 times a power of two. The size is kept as base-5 digits, the exponent as a shift.

- **Strip:** 32 rows. Rows are padded to a multiple of 32, columns to a multiple of 128 (`K`).
- **Block:** the 32 weights of one column in one strip, 40 bytes. Block number = strip x K + column.
- **Group:** 64 columns of a strip, sharing one top exponent: `top[strip x K/64 + column/64]`.
- **Chunk:** 1024 columns of a strip (the last may be shorter). Chunks can be read independently.

### The digits (bytes 0 to 31 of a block)

One byte per weight. Bit 7 is the sign. Bits 0 to 6 are a code for the size:

| Code | Size | Balanced base-5 digits |
|---|---|---|
| 0 to 67 | code + 188 | top digit 2, then three digits worth -62 to +5 |
| 68 to 124 | code + 63 | top digit 1, then three digits worth +6 to +62 |
| 125, 126, 127 | 128, 129, 130 | the three spare codes |

Three balanced base-5 digits have 125 combinations (-62 to +62) and 7 bits have 128, so nothing is wasted and the top digit needs no room of its own.

If the exponent is 0 (zero and subnormal numbers), take the low 7 bits of the size as usual; the leading 1 is not there.

### The shifts (bytes 32 to 39, and the streams)

Bytes 32 to 39 are two 32-bit words, `p0` and `p1`: bit `r` belongs to row `r`. With `off = top - e`, the shift is written in 2 bits, and rarer ones carry on in the chunk's `spill` stream:

| off | 1st pair (p0,p1) | 2nd pair (spill) | 3rd pair (spill) |
|---|---|---|---|
| 3 | 0,0 | | |
| 2 | 1,0 | | |
| 1 | 0,1 | | |
| 5 | 1,1 | 0,0 | |
| 4 | 1,1 | 1,0 | |
| 0 | 1,1 | 0,1 | |
| 7 | 1,1 | 1,1 | 0,0 |
| 6 | 1,1 | 1,1 | 1,0 |
| anything else | 1,1 | 1,1 | 0,1 and one byte in `deep`: the exponent itself |

The spill stream of chunk `c` in strip `s` starts at byte `spillat[s x C + c]` (`C` = chunks per strip) and is read bit by bit, lowest bit first. For each block in column order: first all rows' first bits of the 2nd pair (rows that need one, lowest row first), then all their second bits, then the same for the 3rd pair. `deep` starts at `deepat[s x C + c]`, in column order and then row order.

Padding weights are written as +1.0 at `off` 1 and are ignored.

### For running only

`base` and `low` give, for each strip, the exponent the totals are counted from and the smallest exponent that occurs. They are not needed to unpack.

## Checking a reader

Unpack every table, take the SHA-256 of the BF16 bytes row by row, and compare with `sha256`. If all match, the reader is right.
