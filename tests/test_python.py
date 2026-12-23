import json

import numcodecs
import numpy as np
import pytest

import fz3d
from fz3d.numcodecs import Fz3d

zarr = pytest.importorskip("zarr")
from fz3d.recompress import main  # noqa: E402
from fz3d.zarr3 import Fz3dCodec  # noqa: E402


def volume(shape, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    z, y, x = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    field = 110 + 60 * np.sin(x / 9 + z / 31) * np.cos(y / 13) + rng.normal(0, noise, shape)
    return np.clip(field, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("edge", [64, 128])
@pytest.mark.parametrize("kind", ["smooth", "noise", "zero", "masked", "flat"])
def test_chunk(edge, kind):
    a = {"smooth": lambda: volume((edge,) * 3), "zero": lambda: np.zeros((edge,) * 3, np.uint8),
         "noise": lambda: np.random.default_rng(1).integers(0, 256, (edge,) * 3, np.uint8),
         "masked": lambda: volume((edge,) * 3) * (np.indices((edge,) * 3).sum(0) < edge),
         "flat": lambda: np.full((edge,) * 3, 77, np.uint8)}[kind]().astype(np.uint8)
    out = fz3d.encode(a.tobytes(), edge)
    assert len(out) <= a.size + 4
    assert bytes(fz3d.decode(out, edge)) == a.tobytes()
    with pytest.raises(ValueError):
        fz3d.decode(out[:len(out) // 2], edge)


def test_wrong_sizes():
    with pytest.raises(ValueError):
        fz3d.encode(bytes(100), 64)
    with pytest.raises(ValueError):
        fz3d.encode(bytes(32**3), 32)


def test_zarr_v2(tmp_path):
    data = volume((100, 70, 130))
    a = zarr.create_array(tmp_path / "a", shape=data.shape, dtype="uint8", chunks=(64,) * 3, compressors=Fz3d(),
                          zarr_format=2, fill_value=0)
    a[...] = data
    assert json.loads((tmp_path / "a/.zarray").read_text())["compressor"] == {"id": "fz3d"}
    assert numcodecs.get_codec({"id": "fz3d"}) == Fz3d()
    np.testing.assert_array_equal(zarr.open_array(tmp_path / "a", mode="r")[...], data)


@pytest.mark.parametrize("shards", [None, (128,) * 3])
def test_zarr_v3(tmp_path, shards):
    data = volume((100, 70, 130))
    a = zarr.create_array(tmp_path / "a", shape=data.shape, dtype="uint8", chunks=(64,) * 3, shards=shards,
                          compressors=Fz3dCodec(), fill_value=0)
    a[...] = data
    np.testing.assert_array_equal(zarr.open_array(tmp_path / "a", mode="r")[...], data)


def test_recompress(tmp_path):
    data = volume((192, 128, 256))
    group = zarr.open_group(tmp_path / "in", mode="w", zarr_format=2)
    for k in range(2):
        a = group.create_array(str(k), shape=[n >> k for n in data.shape], dtype="uint8", chunks=(64,) * 3)
        a[...] = data[::1 << k, ::1 << k, ::1 << k]
    group.attrs["multiscales"] = [{"version": "0.4", "axes": [
        {"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"], "datasets": [
        {"path": str(k), "coordinateTransformations": [{"type": "scale", "scale": [1.129 * (1 << k)] * 3}]}
        for k in range(2)]}]
    main([str(tmp_path / "in"), str(tmp_path / "out"), "--box", "64:192,0:128,32:256", "--shard", "128"])
    out = zarr.open_group(tmp_path / "out", mode="r")
    np.testing.assert_array_equal(out["0"][...], data[64:192, 0:128, 32:256])
    np.testing.assert_array_equal(out["1"][...], data[::2, ::2, ::2][32:96, 0:64, 16:128])
    assert out.attrs["ome"]["multiscales"][0]["datasets"][1]["coordinateTransformations"][0]["scale"] == [2.258] * 3
