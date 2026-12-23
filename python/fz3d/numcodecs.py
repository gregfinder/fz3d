"""Zarr v2 compressor: {"id": "fz3d"}."""
import numpy as np
from numcodecs.abc import Codec
from numcodecs.compat import ensure_contiguous_ndarray, ndarray_copy

from ._fz3d import decode, encode

EDGE = {64**3: 64, 128**3: 128}


class Fz3d(Codec):
    codec_id = "fz3d"

    def encode(self, buf):
        a = np.asarray(buf)
        if a.dtype != np.uint8 or a.size not in EDGE:
            raise ValueError("fz3d stores uint8 chunks of 64^3 or 128^3")
        return encode(np.ascontiguousarray(a).data, EDGE[a.size])

    def decode(self, buf, out=None):
        data = ensure_contiguous_ndarray(buf)
        # The header names the edge: 6 for 64, 7 for 128 (see FORMAT.md).
        edge = {6: 64, 7: 128}.get(int(data.view("u1")[3]) & 7 if data.nbytes > 4 else 0)
        if edge is None:
            raise ValueError("not a valid fz3d chunk")
        chunk = np.frombuffer(decode(data, edge), np.uint8)
        return chunk if out is None else ndarray_copy(chunk, out)
