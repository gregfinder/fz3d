# fz3d: Smaller Lossless Files for Sharp Scroll Scans

fz3d compresses `uint8` CT chunks without losing anything. It is made for sharp, low-noise scans, above all the 1.1 um scans
of the Vesuvius Challenge. It works in Zarr v2 and v3, sharded or not, and with a small patch its volumes open in VC3D.

**On 32 fresh pieces of four 1.1 um scans, fz3d files are 6.6% smaller than vc-delta3d's default and 3.2% smaller than its
`small` preset, and every voxel comes back exactly.** For each 10 TB of such a scan, 1.82 TB on disk becomes 1.70 TB.

| Coder (64^3 chunks, one thread) | Size, % of raw | Encode | Decode |
| --- | ---: | ---: | ---: |
| vc-delta3d `fast`, the default | 18.24 | 19 MB/s | 145 MB/s |
| vc-delta3d `small` | 17.59 | 6 MB/s | 112 MB/s |
| **fz3d**, AVX-512 | **17.03** | 14 MB/s | 134 MB/s |
| **fz3d**, AVX2 only | **17.03** | 9 MB/s | 102 MB/s |

Measured on one core of an Intel Xeon at 2.1 GHz. fz3d was smaller on all 32 pieces. By scan the gain over the default runs from 2.7%
(PHercParis4) to 11.4% (PHercMANBp). [benchmarks/](benchmarks/README.md) has the full
test record and every number.

## Why It Is Smaller

vc-delta3d, the project's lossless coder, predicts each voxel from its neighbours, rounds the prediction to a whole grey level, and
codes the difference. On a low-noise scan that difference is about one grey level, so the rounding throws away
useful information: a prediction of 100.45 and one of 99.55 both become 100, though the first makes 101 likely and the second 99.

fz3d keeps the prediction at 1/4096 of a grey level and lets the fraction choose the probability table. Tables for every
fraction and noise level would normally take too much space, so fz3d describes them with a fixed family of curves: 3 bits
for the shape and one number for the width.

[FORMAT.md](FORMAT.md) describes every byte.

## Use It

Python, from this folder (needs a C compiler):

```sh
pip install ".[zarr]" fsspec aiohttp
```

Copy a 512^3 box of a public scan, with 3 resolution levels, into a new volume and check every voxel:

```sh
fz3d-recompress https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0814/volumes/20260521123630-1.129um-0.2m-59keV-masked.zarr \
    PHerc0814_box.zarr --box 9984:10496,14720:15232,9344:9856 --levels 3
```

Read it like any other Zarr:

```python
import zarr, fz3d.zarr3
volume = zarr.open("PHerc0814_box.zarr/0", mode="r")
print(volume[100, 200:210, 300:310])
```

Write your own arrays with `compressors=fz3d.zarr3.Fz3dCodec()` (v3) or `fz3d.numcodecs.Fz3d()` (v2). Chunks must be 64^3 or
128^3 `uint8`.

C and C++: add `src/` to a build, or use `CMakeLists.txt`. The API is two calls, in [src/fz3d.h](src/fz3d.h).

## Open It in VC3D

`villa/vc_reader-fz3d.patch` adds the codec to `vc_reader`, the library VC3D reads volumes with. It applies to
ScrollPrize/villa at commit 71b92c0 (December 22, 2026):

```sh
cd villa && git apply /path/to/fz3d/villa/vc_reader-fz3d.patch
```

Then build VC3D as usual and attach the volume like any other. The patch follows the way `volcomp` is included: one folder in
`third_party`, one case each in the decoder and the encoder, and tests. No new dependency.

![A 1.1 um box of PHerc0814, stored with fz3d, open in VC3D](images/vc3d.png)

This is the box from the example above, stored with fz3d and open in VC3D at full resolution. The same box stored uncompressed gives the
same picture in these two panels, pixel for pixel. It was checked on Ubuntu 24.04. The patched reader's own tests for codecs, Zarr reading and Zarr
writing pass.

## Limits

- Use it for the 1.1 um scans. On 78 pieces from 18 public scans of all resolutions it is 2.6% smaller than `fast` but only 0.5% smaller than `small`, and `small`
  won on 12 of them.
- With AVX2 only, it decodes at about 0.7 times the speed of vc-delta3d's default. Without AVX2 or NEON it is slow, about 0.2 times.
- The NEON version for Macs and other ARM machines is tested in an emulator only. It writes and reads the same bytes, but its speed on
  a real Mac is not known.
- Only `uint8` cubes of 64^3 or 128^3. No 16-bit data and no lossy mode.
- It needs GCC or Clang. Built with plain MSVC on Windows, the calls return an error.
- It is a new format, so other readers need the codec. The chunk format is version 2 and will not change under that number.
- VC3D's GPU paths were not tested.

## Tests

- `cmake -B build && cmake --build build && build/fz3d_check [raw files]`: exact rebuild, the same bytes from every instruction
  set, and damaged input. Also run under address and undefined-behaviour sanitizers.
- `pytest tests`: the Python, Zarr v2, Zarr v3 and copy tools.
- `benchmarks/`: how the test pieces were picked, their hashes, the rules set before each test, and the numbers per piece.

## Credit

The noise classes, the order rows are decoded in, and the way results are measured follow
[vc-delta3d](https://github.com/ScrollPrize/vc-delta3d) by Sean Johnson, Johannes Rudolph, Chase Hendrick and Hendrik Schilling.
No code was copied from it. The scans are public data from the Vesuvius Challenge.

## License

MIT, see [LICENSE](LICENSE).
