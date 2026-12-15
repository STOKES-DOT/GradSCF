import tomllib
from fnmatch import fnmatchcase
from pathlib import Path

from packaging.requirements import Requirement


def test_pyscf_basis_snapshot_is_included_as_package_data():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text())
    package_data = pyproject["tool"]["setuptools"]["package-data"]
    data_patterns = package_data["gradscf.integrals.basis.data"]

    assert "pyscf_basis_snapshot/**/*" in data_patterns


def test_local_plans_are_excluded_from_package_documentation():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text())
    patterns = pyproject["tool"]["setuptools"]["exclude-package-data"]["*"]
    for name in ("PLAN.md", "stability_plan.md", "solver-Plan.md"):
        assert any(fnmatchcase(name, pattern) for pattern in patterns)
    for name in ("README.md", "VERIFICATION.md", "plan.py"):
        assert not any(fnmatchcase(name, pattern) for pattern in patterns)


def test_cuda_sources_are_packaged_by_the_native_backend():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text())
    package_data = pyproject["tool"]["setuptools"]["package-data"]

    assert {"csrc/*.cu", "csrc/*.cuh"} <= set(package_data["gradscf.integrals._native"])
    assert "gradscf.integrals.backends.jax_reference" not in package_data


def test_install_requirements_separate_models_and_select_compatible_xc_wheels():
    metadata = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    main = {req.name: req for req in map(Requirement, metadata["dependencies"])}
    extras = metadata["optional-dependencies"]

    assert "optax" in main and "flax" not in main
    assert {req.name for req in map(Requirement, extras["model"])} == {"flax"}
    assert not any(req.url for dependencies in (metadata["dependencies"], *extras.values())
                   for req in map(Requirement, dependencies))

    def xc_requirements(system, machine, python="3.12"):
        env = {"sys_platform": system, "platform_machine": machine, "python_version": python}
        return [str(req.specifier) for req in map(Requirement, metadata["dependencies"])
                if req.name == "jax-xc" and req.marker.evaluate(env)]

    assert xc_requirements("linux", "x86_64") == [">=0.0.9"]
    assert xc_requirements("darwin", "x86_64") == [">=0.0.10"]
    assert not xc_requirements("linux", "aarch64")
    assert not xc_requirements("darwin", "arm64")
    for system in ("linux", "darwin"):
        assert not xc_requirements(system, "x86_64", "3.13")


def test_native_build_uses_headers_at_each_runtime_floor():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text())
    build = list(map(Requirement, pyproject["build-system"]["requires"]))
    runtime = list(map(Requirement, pyproject["project"]["dependencies"]))
    for python_version, version in (("3.10", "0.6.2"), ("3.13", "0.6.2"),
                                    ("3.14", "0.8.1"), ("3.15", "0.11.1")):
        environment = {"python_version": python_version}
        for requirements, name, specifier in (
            (build, "jaxlib", f"=={version}"),
            (runtime, "jaxlib", f">={version}"),
            (runtime, "jax", f">={version}"),
        ):
            active = [str(req.specifier) for req in requirements
                      if req.name == name and (req.marker is None or req.marker.evaluate(environment))]
            assert active == [specifier]
