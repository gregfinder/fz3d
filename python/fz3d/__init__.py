"""Lossless compression of uint8 CT chunks of 64^3 or 128^3 voxels, made for sharp, low-noise scans."""
from ._fz3d import decode, encode, kernels

__all__ = ["encode", "decode", "kernels"]
__version__ = "0.1.0"
