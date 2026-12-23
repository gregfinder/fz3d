# How fz3d Was Tested

The control is vc-delta3d 0.3.2, commit e7c46b0. Both coders get the same pieces, one thread, on the same machine (Intel Xeon,
Sapphire Rapids, 2.1 GHz). Every piece is decoded and compared with the original.

## Rules, Set Before Each Test

- Tune only on practice pieces, from scans that are not in the test.
- Pick the test pieces by a fixed random seed, freeze the code, then open them once.
- A win means, on total bytes at 64^3: at least 5% smaller than `fast` (the default) and 3% smaller than `small`, decoding at 0.8 times
  the speed of `fast` or better, encoding at 0.5 times or better, and not larger on any scan. Every voxel exact.

## What Happened

| Test | Smaller than `fast` | Smaller than `small` | Verdict |
| --- | ---: | ---: | --- |
| All resolutions, practice pieces only | 3.4% (an estimate) | | Below the bar, dropped |
| First test on 1.1 um scans, 32 new pieces | 5.1% | 1.8% | **Missed** |
| Second version, 32 fresh pieces | 6.6% | 3.1% | **Passed**, narrowly against `small` |

The second version changed the noise classes, the neighbours used and one context, tuned on practice pieces from PHerc0139 only.

## After the Second Test

The code was then made portable (plain C, NEON, AVX2, AVX-512). That work also fixed a mistake in how the encoder weighted
noise classes, and two uses of memory past or before its contents that were made during the port. No setting was tuned on test
pieces. Sizes moved by less than 0.05%. The tables here and in the main README are from the final code:

| Pieces | `fast` | `balanced` | `small` | fz3d | vs `fast` | vs `small` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.1 um, second set, 64^3 | 18.24% | 17.92% | 17.59% | 17.03% | -6.6% | -3.2% |
| 1.1 um, second set, 128^3 | 17.41% | 17.33% | 16.74% | 16.35% | -6.1% | -2.3% |
| 1.1 um, first set, 64^3 | 18.83% | 18.51% | 18.19% | 17.64% | -6.3% | -3.0% |
| 78 pieces, 18 scans of all resolutions, 64^3 | 28.78% | 28.37% | 28.19% | 28.05% | -2.6% | -0.5% |

Sizes are percent of the uncompressed bytes. The first set is no longer unseen, because its result led to the second version.

Second set by scan, 64^3:

| Scan (1.1 um) | `fast` | `small` | fz3d | vs `fast` | vs `small` |
| --- | ---: | ---: | ---: | ---: | ---: |
| PHerc0814 | 17.83% | 17.41% | 16.87% | -5.4% | -3.1% |
| PHerc1667 | 13.32% | 12.86% | 11.95% | -10.3% | -7.0% |
| PHercMANBp | 15.95% | 14.68% | 14.13% | -11.4% | -3.7% |
| PHercParis4 | 25.86% | 25.40% | 25.16% | -2.7% | -0.9% |

## Run It Again

The `pick_*.py` scripts download the same pieces (about 2 MB each) from the public bucket. `pieces*.json` lists each one with its
SHA-256. Build `bench.c` against the vc-delta3d library:

```sh
gcc -O3 -I../src -I<vc-delta3d>/include bench.c ../src/fz3d.c <vc-delta3d build>/libvc_delta3d.a -lm -o bench
./bench 64 1 pieces/*.raw > results.txt && awk -f summary.awk results.txt
```

Per piece, `results/` holds bytes, encode time and decode time in ms for `fast`, `balanced`, `small`, fz3d, and fz3d held to AVX2.
Use only `sharp_second_64.txt` for speed: the others were run several at a time.
