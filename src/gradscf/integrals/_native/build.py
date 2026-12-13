"""Offline source build: ``python -m gradscf.integrals._native.build``."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def verify_vendor(native):
    """Fail before compilation if any pinned vendor file has changed."""
    manifest = json.loads((native / "vendor" / "manifest.json").read_text())
    for dependency in manifest["dependencies"]:
        for entry in dependency["files"]:
            path = native / "vendor" / dependency["directory"] / entry["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"Vendored source checksum mismatch: {path}")


def build_native(*, build_dir, output_dir, jobs=2, blas_library=None, diagnostics=False,
                 cuda=False, cuda_architectures=None, libintx_source=None):
    """Build the bundled integral sources against the available XLA FFI headers."""
    import jaxlib

    native = Path(__file__).resolve().parent
    include = Path(jaxlib.__file__).resolve().parent / "include"
    if not (include / "xla/ffi/api/ffi.h").is_file():
        raise RuntimeError(f"XLA FFI headers are missing from the installed jaxlib: {include}")
    verify_vendor(native)
    blas_args = []
    if blas_library is not None:
        if not blas_library.is_file():
            raise ValueError("blas_library must point to an existing LP64 BLAS library")
        blas_args = [f"-DGRADSCF_BLAS_LIBRARY={blas_library.resolve()}"]
    if cuda_architectures is not None and not cuda:
        raise ValueError("cuda_architectures requires a CUDA build")
    if libintx_source is not None:
        if not cuda:
            raise ValueError("libintx_source requires a CUDA build")
        libintx_source = Path(libintx_source).resolve()
        if not (libintx_source / "src/libintx/cuda/boys.cc").is_file():
            raise ValueError("libintx_source must point to the LibintX 098ffa5 source tree")
    cuda_args = ([f"-DCMAKE_CUDA_ARCHITECTURES={cuda_architectures}"]
                 if cuda_architectures is not None else [])
    subprocess.run([
        "cmake", "-S", str(native), "-B", str(build_dir.resolve()),
        "-DCMAKE_BUILD_TYPE=Release", f"-DJAX_INCLUDE_DIR={include}",
        f"-DGRADSCF_OUTPUT_DIR={output_dir.resolve()}", *blas_args,
        f"-DGRADSCF_LIBCINT_DIAGNOSTICS={'ON' if diagnostics else 'OFF'}",
        f"-DGRADSCF_LIBINTX_SOURCE={libintx_source or ''}",
        f"-DGRADSCF_CUDA={'ON' if cuda else 'OFF'}", *cuda_args,
    ], check=True)
    subprocess.run(["cmake", "--build", str(build_dir.resolve()), "--parallel", str(jobs)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--blas-library", type=Path, help="Existing LP64 BLAS runtime library (Linux override).")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--diagnostics", action="store_true",
                        help="Opt into call counters for a separate diagnostic build, not clean timing.")
    parser.add_argument("--cuda", action="store_true", help="Build the CUDA AO and Becke grid evaluators.")
    parser.add_argument("--cuda-architectures",
                        help="CMake CUDA architectures, e.g. 120 or '70;120'.")
    parser.add_argument("--libintx-source", type=Path,
                        help="Enable CUDA direct J/K and derivatives with a local LibintX 098ffa5 tree.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.cuda_architectures is not None and not args.cuda:
        parser.error("--cuda-architectures requires --cuda")
    if args.libintx_source is not None and not args.cuda:
        parser.error("--libintx-source requires --cuda")
    native = Path(__file__).resolve().parent
    if args.blas_library is not None and not args.blas_library.is_file():
        parser.error("--blas-library must point to an existing LP64 BLAS library")
    build_native(build_dir=args.build_dir or native / "build", output_dir=native / "lib",
                 jobs=args.jobs, blas_library=args.blas_library, diagnostics=args.diagnostics,
                 cuda=args.cuda, cuda_architectures=args.cuda_architectures,
                 libintx_source=args.libintx_source)


if __name__ == "__main__":
    main()
