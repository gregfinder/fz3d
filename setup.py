import sys

from setuptools import Extension, setup

flags = [] if sys.platform == "win32" else ["-O3", "-ffp-contract=off"]
setup(ext_modules=[Extension("fz3d._fz3d", ["python/fz3d/_fz3d.c", "src/fz3d.c"], include_dirs=["src"],
                             depends=["src/fz3d.h", "src/fz3d_impl.h", "src/fz3d_cdf.h"], extra_compile_args=flags)])
