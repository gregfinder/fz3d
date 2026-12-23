"""Copy a Zarr volume, or a box of it, into Zarr v3 with fz3d chunks, and check every voxel.

    fz3d-recompress SOURCE DEST.zarr [--box z0:z1,y0:y1,x0:x1] [--levels 3] [--chunk 64] [--shard 512]

SOURCE is an array or an OME-Zarr group: a local path, or a URL such as
https://vesuvius-challenge-open-data.s3.amazonaws.com/... (remote sources need fsspec and aiohttp).
The box is in full-resolution voxels. DEST opens in zarr-python with fz3d installed, and in VC3D built
with the vc_reader patch in villa/.
"""
import argparse
import itertools
import math
import time

import numpy as np
import zarr
from zarr.codecs import BytesCodec

import fz3d
from fz3d.zarr3 import Fz3dCodec


def parse_box(text, shape):
    if not text:
        return [(0, n) for n in shape]
    box = [tuple(int(v) for v in part.split(":")) for part in text.split(",")]
    if len(box) != 3 or any(not 0 <= a < b <= n for (a, b), n in zip(box, shape)):
        raise SystemExit(f"the box must be z0:z1,y0:y1,x0:x1 inside {shape}")
    return box


def levels_of(source):
    """[(array, scale per axis, relative to level 0)], finest first, and the voxel size with its unit."""
    if isinstance(source, zarr.Array):
        return [(source, (1.0,) * 3)], (1.0,) * 3, None
    attributes = dict(source.attrs)
    multiscales = attributes.get("multiscales") or attributes.get("ome", {}).get("multiscales")
    if not multiscales:
        raise SystemExit("the source is a group without OME-Zarr multiscales; name one of its arrays")
    found = []
    for dataset in multiscales[0]["datasets"]:
        scale = next(t["scale"] for t in dataset["coordinateTransformations"] if t["type"] == "scale")
        found.append((source[dataset["path"]], tuple(float(s) for s in scale[-3:])))
    first = found[0][1]
    units = {axis.get("unit") for axis in multiscales[0].get("axes", []) if axis.get("type", "space") == "space"}
    return ([(array, tuple(s / f for s, f in zip(scale, first))) for array, scale in found], first,
            units.pop() if len(units) == 1 else None)


def copy(source, target, origin):
    """Shard by shard, so that memory holds one shard at a time. Reads back and compares each one."""
    step = target.shards or target.chunks
    voxels = 0
    for start in itertools.product(*(range(0, n, s) for n, s in zip(target.shape, step))):
        to = tuple(slice(a, min(a + s, n)) for a, s, n in zip(start, step, target.shape))
        block = np.asarray(source[tuple(slice(s.start + o, s.stop + o) for s, o in zip(to, origin))])
        target[to] = block
        if not np.array_equal(target[to], block):
            raise SystemExit(f"{target.name}: the copy differs from the source at {start}")
        voxels += block.size
    return voxels


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("dest")
    parser.add_argument("--box", help="z0:z1,y0:y1,x0:x1 in full-resolution voxels (default: everything)")
    parser.add_argument("--levels", type=int, default=99, help="how many pyramid levels to copy (default: all)")
    parser.add_argument("--chunk", type=int, choices=(64, 128), default=64)
    parser.add_argument("--shard", type=int, default=512, help="shard edge, a multiple of the chunk (0: no shards)")
    args = parser.parse_args(argv)
    if args.shard % args.chunk:
        parser.error("--shard must be a multiple of --chunk")

    levels, voxel, unit = levels_of(zarr.open(args.source, mode="r"))
    levels = levels[:args.levels]
    for array, _ in levels:
        if array.ndim != 3 or array.dtype != np.uint8:
            raise SystemExit(f"fz3d stores 3-D uint8 volumes, not {array.ndim}-D {array.dtype}")
    box = parse_box(args.box, levels[0][0].shape)
    group = zarr.open_group(args.dest, mode="w-", zarr_format=3)
    datasets = []
    for k, (array, scale) in enumerate(levels):
        origin = [int(a // s) for (a, _), s in zip(box, scale)]
        shape = [max(1, min(n, math.ceil(b / s)) - o) for (_, b), s, n, o in zip(box, scale, array.shape, origin)]
        # A small level gets a shard just large enough for it, so the shard's index stays small too.
        shards = tuple(min(args.shard, math.ceil(n / args.chunk) * args.chunk) for n in shape) if args.shard else None
        target = group.create_array(str(k), shape=shape, dtype="uint8", chunks=(args.chunk,) * 3, shards=shards,
                                    serializer=BytesCodec(),
                                    compressors=Fz3dCodec(), fill_value=0,
                                    chunk_key_encoding={"name": "default", "separator": "/"})
        started = time.perf_counter()
        voxels = copy(array, target, origin)
        stored = target.nbytes_stored()
        print(f"level {k}: {'x'.join(map(str, shape))}, {voxels / 1e6:.1f} MB -> {stored / 1e6:.1f} MB "
              f"({100 * stored / voxels:.2f}%), exact, {time.perf_counter() - started:.1f} s", flush=True)
        datasets.append({"path": str(k), "coordinateTransformations": [
            {"type": "scale", "scale": [v * s for v, s in zip(voxel, scale)]}]})
    axis = {"type": "space", **({"unit": unit} if unit else {})}
    group.attrs["ome"] = {"version": "0.5", "multiscales": [{
        "name": args.dest.rstrip("/").split("/")[-1].removesuffix(".zarr"),
        "axes": [{"name": name, **axis} for name in "zyx"], "datasets": datasets}]}
    print(f"wrote {args.dest} with fz3d {fz3d.__version__} ({fz3d.kernels()})")


if __name__ == "__main__":
    main()
