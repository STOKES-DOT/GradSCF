import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildNativeIntegrals(build_ext):
    """Build the private library and let setuptools place it in the installation."""

    def get_ext_filename(self, fullname):
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        return f"{Path(*fullname.split('.'))}{suffix}"

    def run(self):
        if self.inplace:
            for ext in self.extensions:
                Path(self.get_ext_fullpath(ext.name)).parent.mkdir(parents=True, exist_ok=True)
        super().run()

    def build_extension(self, ext):
        output = Path(self.get_ext_fullpath(ext.name)).resolve()
        source = Path(__file__).resolve().parent / "src/gradscf/integrals/_native/build.py"
        build_native = runpy.run_path(str(source))["build_native"]
        with TemporaryDirectory(prefix="gradscf-cmake-") as build_dir:
            blas = os.getenv("GRADSCF_BLAS_LIBRARY")
            build_native(build_dir=Path(build_dir), output_dir=output.parent,
                         jobs=int(os.getenv("GRADSCF_BUILD_JOBS", "2")),
                         blas_library=Path(blas) if blas else None)
        if not output.is_file():
            raise RuntimeError(f"Native build did not produce {output}")


setup(
    ext_modules=[Extension("gradscf.integrals._native.lib.libgradscf_integrals", sources=[])],
    cmdclass={"build_ext": BuildNativeIntegrals},
)
