"""Offline source build: ``python -m gradscf.integrals._native.build``."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def verify_vendor(native):
    """Fail before compilation if any pinned vendor file has changed."""
    manifest = json.loads((native / "vendor" / "manifest.json").read_text())
    for dependency in manifest["dependencies"]:
        for entry in dependency["files"]:
            path = native / "vendor" / dependency["directory"] / entry["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"Vendored source checksum mismatch: {path}")


def _cuda_architectures(available, requested=None):
    """Select native images per architecture family and PTX at the highest target."""
    if requested is None:
        family = sorted(available.intersection({70, 75, 80, 90, 100, 120}))
        if not family:
            raise ValueError("nvcc has no supported GradSCF CUDA architecture")
        return ";".join(f"{sm}-real" if sm < family[-1] else str(sm) for sm in family)
    targets = []
    for entry in str(requested).replace(",", ";").split(";"):
        item = entry.strip()
        match = re.fullmatch(r"([1-9][0-9]{1,2})(?:-real|-virtual)?", item)
        if not match or int(match[1]) < 70 or int(match[1]) not in available:
            raise ValueError(f"Unsupported CUDA architecture {item!r}. Use numeric SMs supported "
                             f"by nvcc (>=70): {sorted(sm for sm in available if sm >= 70)}")
        targets.append(item)
    return ";".join(dict.fromkeys(targets))


def _cuda_config(requested):
    if sys.platform != "linux":
        raise RuntimeError("GradSCF CUDA builds require Linux")
    root = os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH")
    compiler = os.getenv("CUDACXX") or (str(Path(root) / "bin/nvcc") if root else "nvcc")
    nvcc = shutil.which(compiler)
    if not nvcc:
        raise RuntimeError(f"CUDA compiler {compiler!r} not found. Set CUDACXX to an nvcc "
                           "executable or install the prebuilt GPU package.")
    # Reject older compilers before CMake tests the host compiler, which can
    # otherwise mask an incompatible toolkit behind a GCC diagnostic.
    output = subprocess.check_output([nvcc, "--version"], text=True)
    release = re.search(r"release (\d+)\.(\d+)", output)
    if not release or tuple(map(int, release.groups())) < (12, 1):
        raise RuntimeError(f"GradSCF requires CUDA Toolkit 12.1 or newer. "
                           f"Check CUDACXX and CUDA_HOME. Compiler: {nvcc}")
    listing = subprocess.check_output([nvcc, "--list-gpu-code"], text=True)
    supported = {int(sm) for sm in re.findall(r"\bsm_([0-9]+)\b", listing)}
    arch = _cuda_architectures(supported, requested)
    print(f"GradSCF CUDA compiler {nvcc}, targets {arch}", flush=True)
    return [f"-DCMAKE_CUDA_COMPILER={Path(nvcc).resolve()}", f"-DCMAKE_CUDA_ARCHITECTURES={arch}"]


def build_native(*, build_dir, output_dir, jobs=2, blas_library=None, diagnostics=False,
                 cuda=False, cuda_architectures=None, libintx_source=None, cuda_plugin=False):
    """Build the bundled integral sources against the available XLA FFI headers."""
    import jaxlib

    native = Path(__file__).resolve().parent
    include = Path(jaxlib.__file__).resolve().parent / "include"
    if not (include / "xla/ffi/api/ffi.h").is_file():
        raise RuntimeError(f"XLA FFI headers are missing from the installed jaxlib: {include}")
    if jobs < 1:
        raise ValueError("jobs must be positive")
    if not cuda_plugin:
        verify_vendor(native)
    elif not cuda:
        raise ValueError("cuda_plugin requires a CUDA build")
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
    cuda_args = _cuda_config(cuda_architectures) if cuda else []
    subprocess.run([
        "cmake", "-S", str(native), "-B", str(build_dir.resolve()),
        "-DCMAKE_BUILD_TYPE=Release", f"-DJAX_INCLUDE_DIR={include}",
        f"-DGRADSCF_OUTPUT_DIR={output_dir.resolve()}", *blas_args,
        f"-DGRADSCF_LIBCINT_DIAGNOSTICS={'ON' if diagnostics else 'OFF'}",
        f"-DGRADSCF_LIBINTX_SOURCE={libintx_source or ''}",
        f"-DGRADSCF_CUDA_PLUGIN={'ON' if cuda_plugin else 'OFF'}",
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
    parser.add_argument("--cuda", action="store_true", help="Build CUDA AO, Becke, direct J/K, RI and slab kernels.")
    parser.add_argument("--cuda-architectures",
                        help="CMake CUDA architectures, e.g. 120 or '70;120'.")
    parser.add_argument("--libintx-source", type=Path,
                        help="Optionally use the Boys tables from a local LibintX 098ffa5 tree.")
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
    # An old CMake cache can pin another nvcc, architecture or output flavor.
    with TemporaryDirectory(prefix="gradscf-native-") as temporary:
        build_native(build_dir=args.build_dir or Path(temporary), output_dir=native / "lib",
                     jobs=args.jobs, blas_library=args.blas_library, diagnostics=args.diagnostics,
                     cuda=args.cuda, cuda_architectures=args.cuda_architectures,
                     libintx_source=args.libintx_source)


if __name__ == "__main__":
    main()
