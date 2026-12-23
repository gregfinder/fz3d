# fz3d Chunk Format

One chunk holds a cube of unsigned bytes, 64 or 128 voxels on a side, in z, y, x order (x fastest). All
multi-byte integers are little-endian. Bit fields are read from the most significant bit of each byte.
`src/fz3d.c` holds the reader for every part below, and its plain C kernels are the reference decoder.

## Header

| Bytes | Meaning |
| --- | --- |
| 0 to 1 | `F`, `Z` |
| 2 | Version, 2 |
| 3 | 6 for an edge of 64, 7 for 128. With `0x80` added, the voxels follow uncompressed |

A chunk that would grow is stored uncompressed, so no chunk is larger than its voxels plus 4 bytes.

## Bit Section

It starts at byte 4 and is padded with zero bits to a whole byte.

1. **Zero blocks.** One bit says whether any 4x4x4 block is all zero. If so, one bit gives the state of the first
   block (1 is zero), then Rice codes with k = 3 give the lengths, minus one, of alternating runs in z, y, x
   order. Voxels in zero blocks are skipped everywhere below. If every block is zero, the chunk ends here.
2. **Predictor.** 55 bits say which neighbour pairs are used. Two weight sets follow, the first for slice z = 0
   and the second for all others. Weights come in groups: 4 bits of Rice parameter, then zigzag codes. A weight is the
   coded value times 4, in units of 1/4096. Each set ends with a 16-bit signed offset, times 64.
3. **Noise classes.** 4 bits of shift, then 23 thresholds as Rice codes (k = 1) of their differences.
4. **Distributions.** For each of 24 classes: 3 bits of shape, then the change in scale index as a zigzag Rice code
   (k = 1), starting from 24.

A Rice code with 21 leading ones is followed by a plain 20-bit value.

## Prediction

A pair is two neighbouring voxels in x. The pairs cover, relative to the current voxel:

- 3 rows above in the same slice, 4 pairs each (x from -3 to +4)
- 7 rows of the slice before, 4 pairs each
- 5 rows two slices before, 3 pairs each (x from -2 to +3)

Three more weights apply to the voxels at x-1, x-2 and x-3. The first slice uses only its own rows. The prediction is
the weighted sum plus the offset, in 1/4096 of a grey level, and it is **not rounded** before coding.

Outside the chunk, rows repeat their first and last voxel, the last row of a slice repeats below it, the rows above a
slice repeat the first row of the slice before, and the slice before the first is a copy of the first, row by row as rows
finish. At the start of a row, the three voxels to the left are the first voxel of the row above.

## Symbol and Context

- `base` is the prediction rounded to the nearest grey level, clamped to 0 to 255, and `f` the remaining fraction.
- `phase` is the size of `f` in eighths of half a grey level, 0 to 7.
- The symbol is the voxel minus `base`, with its sign flipped where `f` is negative. This folds the two halves together.
- The **residual size** of a voxel is |voxel - prediction| in eighths of a grey level, at most 255.
- With r the residual size of a known voxel (0 outside the chunk and in zero blocks), and offsets written (z, y, x), two sums
  measure the noise nearby:
  `above` = 2 r(0,-1,0) + 2 r(-1,0,0) + r(0,-1,-1) + r(0,-1,1) + r(-1,0,-1) + r(-1,0,1) + r(-1,-1,0) + r(-1,1,0) +
  r(0,-2,0) + r(-2,0,0), and `left` = 2 r(0,0,-1) + r(0,0,-2).
- The noise level is (`above` >> shift) + (`left` >> shift), at most 127. The thresholds turn it into one of 24 classes: the
  class is the number of thresholds below the level.

The class and the phase select one of 192 distributions. Each is made from a fixed table (`src/fz3d_cdf.h`): 8 shapes from
close to Gaussian to heavy-tailed, with scale 2^(index/6 - 4), integrated over the voxel's bin **shifted by the
phase**. Probabilities are 10-bit integers computed without floating point. Symbols beyond 96 use an escape, and the
true difference follows as a byte.

## Entropy Section

| Field | Size |
| --- | --- |
| Number of escape bytes, number of 16-bit words | 4 + 4 bytes |
| Starting states | 2 x 16 (edge 64) or 2 x 32 (edge 128), 4 bytes each |
| Escape bytes | one per escape |
| Words | 2 bytes each |

Rows are decoded in waves: all rows with y + 4z = t, for t = 0, 1, 2 and so on. Every row a voxel depends on is in
an earlier wave. Within a wave, x runs from 0 up, and at each x the rows run from the lowest z up. The row in place j
uses state j of the set for even or odd x. Each state is a 32-bit rANS state with 10-bit probabilities that takes in one
16-bit word when it falls below 2^15.

A decoder checks that all words and escapes are used, and that every state ends at its starting value of 2^15.

## Zarr

- **v3:** `{"name": "fz3d", "configuration": {}}` after the `bytes` codec, with or without `sharding_indexed`.
- **v2:** `{"id": "fz3d"}` as the compressor.

Chunks (inner chunks, when sharded) must be `uint8` cubes of 64 or 128.
