"""Zarr v3 codec: {"name": "fz3d", "configuration": {}}, after the "bytes" codec, inside shards or not."""
import asyncio
from dataclasses import dataclass

from zarr.abc.codec import BytesBytesCodec
from zarr.core.common import parse_named_configuration
from zarr.registry import register_codec

from ._fz3d import decode, encode


def _edge(spec):
    if spec.shape not in ((64,) * 3, (128,) * 3) or spec.dtype.to_native_dtype() != "uint8":
        raise ValueError(f"fz3d stores uint8 chunks of 64^3 or 128^3, not {spec.shape}")
    return spec.shape[0]


@dataclass(frozen=True)
class Fz3dCodec(BytesBytesCodec):
    is_fixed_size = False

    @classmethod
    def from_dict(cls, data):
        parse_named_configuration(data, "fz3d", require_configuration=False)
        return cls()

    def to_dict(self):
        return {"name": "fz3d", "configuration": {}}

    async def _encode_single(self, chunk_bytes, chunk_spec):
        out = await asyncio.to_thread(encode, chunk_bytes.as_numpy_array().tobytes(), _edge(chunk_spec))
        return chunk_spec.prototype.buffer.from_bytes(out)

    async def _decode_single(self, chunk_bytes, chunk_spec):
        out = await asyncio.to_thread(decode, chunk_bytes.as_numpy_array().tobytes(), _edge(chunk_spec))
        return chunk_spec.prototype.buffer.from_bytes(bytes(out))

    def compute_encoded_size(self, input_byte_length, chunk_spec):
        raise NotImplementedError


register_codec("fz3d", Fz3dCodec)
