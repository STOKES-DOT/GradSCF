"""The CPU wheel is independent of nvcc. CUDA targets come from the compiler."""
import subprocess
from pathlib import Path
import tomllib

from packaging.requirements import Requirement
import pytest

from gradscf.integrals._native import build


def test_accelerator_is_optional_and_uses_matching_dependencies():
    root = Path(__file__).resolve().parents[2]
    base = tomllib.loads((root / "pyproject.toml").read_text())
    gpu = tomllib.loads((root / "cuda/pyproject.toml").read_text())
    project = base["project"]
    assert gpu["project"]["name"] == "gradscf-cuda"
    assert gpu["build-system"]["requires"] == base["build-system"]["requires"]
    assert gpu["project"]["dependencies"] == [f"gradscf=={project['version']}"]
    assert f'__version__ = "{project["version"]}"' in (root / "cuda/gradscf_cuda/__init__.py").read_text()
    for item in map(Requirement, project["dependencies"]):
        assert item.name != "gradscf-cuda"
        assert not any(name.startswith("cuda") for name in item.extras)
    for extra in ("cuda12", "cuda13"):
        deps = {d.name: d for d in map(Requirement, project["optional-dependencies"][extra])}
        assert str(deps["gradscf-cuda"].specifier) == f"=={project['version']}"
        assert deps["jax"].extras == {extra}


def test_cpu_build_never_probes_cuda(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_HOME", "/invalid/cuda")
    monkeypatch.setenv("CUDACXX", "/invalid/nvcc")
    monkeypatch.setattr(build, "_cuda_config", lambda *_: pytest.fail("unexpected CUDA probe"))
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda command, **kw: calls.append(command))
    build.build_native(build_dir=tmp_path, output_dir=tmp_path)
    assert "-DGRADSCF_CUDA=OFF" in calls[0] and "-DGRADSCF_CUDA_PLUGIN=OFF" in calls[0]
    assert not any("CMAKE_CUDA_" in x for x in calls[0])


def test_cuda_target_matrix_distinguishes_volta_and_blackwell():
    select = build._cuda_architectures
    assert select({50, 60, 70, 75, 80, 86, 89, 90}) == "70-real;75-real;80-real;90"
    assert select({75, 80, 90, 100, 120, 121}) == "75-real;80-real;90-real;100-real;120"
    assert select({70, 80, 90}, "70-real,80;90-virtual;80") == "70-real;80;90-virtual"
    for invalid in ("70", "60", "80;", "90a", "native", "120", "80-bad"):
        with pytest.raises(ValueError, match="Unsupported CUDA architecture"):
            select({60, 75, 80, 90}, invalid)


def test_cuda_respects_explicit_compiler_and_rejects_missing_nvcc(tmp_path, monkeypatch):
    monkeypatch.setattr(build.sys, "platform", "linux")
    compiler = str(tmp_path / "toolkit/bin/nvcc")
    monkeypatch.setenv("CUDACXX", compiler)
    monkeypatch.setenv("CUDA_HOME", "/other")
    monkeypatch.setattr(build.shutil, "which", lambda name: compiler if name == compiler else None)

    def capabilities(args, **kwargs):
        if args == [compiler, "--version"]:
            return "Cuda compilation tools, release 12.9, V12.9.41"
        assert args == [compiler, "--list-gpu-code"]
        return "sm_70\nsm_80\nsm_90a\nsass_90\nsm_120\n"

    monkeypatch.setattr(subprocess, "check_output", capabilities)
    flags = build._cuda_config(None)
    assert f"-DCMAKE_CUDA_COMPILER={compiler}" in flags
    assert "-DCMAKE_CUDA_ARCHITECTURES=70-real;80-real;120" in flags
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "release 11.8, V11.8.89")
    with pytest.raises(RuntimeError, match="CUDA Toolkit 12.1"):
        build._cuda_config("70")
    monkeypatch.delenv("CUDACXX")
    with pytest.raises(RuntimeError, match="compiler"):
        build._cuda_config("80")
