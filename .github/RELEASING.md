# Publishing stable GradSCF packages

[Publish stable GradSCF packages](workflows/publish.yml) runs on a published
GitHub Release in `STOKES-DOT/GradSCF`. It skips drafts and prereleases.
A tag push alone does not publish packages.

## One-time PyPI setup

Register [Trusted Publishers](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
for **both** projects. Use a pending publisher for a new project and the
project's Publishing settings for an existing project.

| Setting | Value |
| --- | --- |
| PyPI project | `gradscf` and `gradscf-cuda`, configured separately |
| GitHub owner | `STOKES-DOT` |
| Repository | `GradSCF` |
| Workflow filename | `publish.yml` |
| Environment | `pypi` |

Only the PyPI job can request an OIDC token. Configure any required
release reviewers on the GitHub `pypi` environment. A missing PyPI publisher
blocks the PyPI upload. The verified GitHub downloads remain usable.

## Release from main

1. Match the core version and both CUDA extra pins in `pyproject.toml`,
   the plugin version in `cuda/gradscf_cuda/__init__.py` and the core pin in
   `cuda/pyproject.toml`. Merge the release commit into `main`.
2. Publish a GitHub Release targeting `main` with tag `vMAJOR.MINOR.PATCH`.
   The tag commit must be on the first-parent history of `main`. Leave
   **Set as a pre-release** unchecked. The workflow needs to be able to
   attach missing assets after publication.
3. Check the release assets and the PyPI job separately. The workflow builds
   the two source distributions from the tag, attaches pip requirements
   files and `SHA256SUMS`, then publishes the verified source distributions
   to PyPI. The installation files cover CPU, model, CUDA 12, CUDA 13 and
   Apple silicon CPython 3.12. The last one uses the pinned arm64 XC build
   from v1.0.0 and prefers a matching GradSCF wheel if attached.
4. Platform wheels are separately built and tested GitHub assets. The
   workflow never republishes third-party XC wheels to PyPI. Source installs
   need the toolchains described in the [installation guide](../README.md#installation).

## Resume a release

Use **Actions → Publish stable GradSCF packages → Run workflow**, select
`main` and enter the existing tag. This also covers v1.0.0, published before
the workflow existed. For example, after configuring both publishers, run

```sh
gh workflow run publish.yml --repo STOKES-DOT/GradSCF --ref main -f tag=v1.0.0
```

The workflow rechecks the live release and tag before each publishing step.
Existing archives must match the tagged build file by file. It reuses
their original bytes even when archive timestamps differ. A conflicting
GitHub asset or PyPI source distribution stops publication. Resolve a
content change with a new version. Avoid moving a published tag.

For local packaging checks, run

```sh
python -m pytest -q tests/test_package_data.py tests/test_release.py
actionlint .github/workflows/publish.yml
```
