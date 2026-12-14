"""Separate binary distribution. The checkout and sdist use the same CUDA sources."""

import os
from pathlib import Path
import runpy
from shutil import copy2
from tempfile import TemporaryDirectory

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.sdist import sdist


ROOT = Path(__file__).resolve().parent
NATIVE = ROOT / "native"
if not NATIVE.is_dir():
    NATIVE = ROOT.parent / "src/gradscf/integrals/_native"


class SourceDistribution(sdist):
    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        # The checkout shares the main project's sources. An unpacked sdist
        # must be able to build offline, independently of that checkout.
        dest = Path(base_dir) / "native"
        (dest / "csrc").mkdir(parents=True, exist_ok=True)
        for pattern in ("CMakeLists.txt", "build.py", "exports.map", "csrc/*.cu",
                        "csrc/*.cuh", "csrc/ao_grid.h", "csrc/libintx_jk*"):
            for path in NATIVE.glob(pattern):
                copy2(path, dest / path.relative_to(NATIVE))


class BuildCUDA(build_ext):
    def get_ext_filename(self, fullname):
        return f"{Path(*fullname.split('.'))}.so"

    def build_extension(self, ext):
        output = Path(self.get_ext_fullpath(ext.name)).resolve()
        build = runpy.run_path(str(NATIVE / "build.py"))["build_native"]
        with TemporaryDirectory(prefix="gradscf-cuda-") as tmp:
            build(build_dir=Path(tmp), output_dir=output.parent, cuda=True, cuda_plugin=True,
                  jobs=int(os.getenv("GRADSCF_BUILD_JOBS", "2")),
                  cuda_architectures=os.getenv("GRADSCF_CUDA_ARCHITECTURES"),
                  libintx_source=os.getenv("GRADSCF_LIBINTX_SOURCE") or None)
        if not output.is_file():
            raise RuntimeError(f"Missing CUDA extension {output}")


setup(ext_modules=[Extension("gradscf_cuda.libgradscf_cuda", sources=[])],
      cmdclass={"build_ext": BuildCUDA, "sdist": SourceDistribution})
