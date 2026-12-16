import io
import json
from urllib.error import HTTPError

import pytest
from packaging.requirements import Requirement

from tools import release


TAG = "v1.2.3"
STABLE = dict(tag_name=TAG, target_commitish="main", published_at="2026-12-15T12:00:00Z",
              prerelease=False, draft=False)


@pytest.mark.parametrize("tag", ["v1.0.0rc1", "v1.2.3-dev", "v1.2.3+local", "v1.2",
                                 "v01.2.3", "v1.2.3.post1", "1.2.3", "v1.2.3\n"])
def test_reject_nonfinal_tags(tag):
    with pytest.raises(ValueError):
        release.check_tag(tag)


def test_live_release_guard():
    release.check_tag(TAG)
    release.check_release(TAG, STABLE, "a", "a")
    for changes in (dict(draft=True), dict(prerelease=True), dict(published_at=None),
                    dict(target_commitish="dev"), dict(tag_name="v1.0.0")):
        with pytest.raises(ValueError):
            release.check_release(TAG, STABLE | changes, "a", "a")
    with pytest.raises(ValueError):
        release.check_release(TAG, STABLE, "moved", "a")


@pytest.fixture
def bundle(tmp_path):
    dist = tmp_path / "packages"
    dist.mkdir()
    for project in ("gradscf", "gradscf_cuda"):
        (dist / f"{project}-1.2.3.tar.gz").write_bytes(project.encode())
    release.manifests(TAG, tmp_path, {})
    return tmp_path


def test_install_files_and_partial_upload_recovery(bundle):
    files = release.missing_files(TAG, bundle, {})
    assert [path.name for path in files[:2]] == ["gradscf-1.2.3.tar.gz", "gradscf_cuda-1.2.3.tar.gz"]
    assert files[-1].name == "SHA256SUMS"
    assets = {}
    for index, path in enumerate(files):
        assert release.missing_files(TAG, bundle, assets) == files[index:]
        assets[path.name] = "sha256:" + release.digest(path)
    assert release.missing_files(TAG, bundle, assets) == []
    for key in ("cpu", "model", "cuda12", "cuda13"):
        lines = (bundle / f"install-{key}.txt").read_text().splitlines()
        requirements = list(map(Requirement, lines))
        assert requirements[0].extras == (set() if key == "cpu" else {key})
        assert len(requirements) == (2 if key.startswith("cuda") else 1)
        for req, pkg in zip(requirements, files):
            assert req.url == f"{release.DOWNLOAD}/{TAG}/{pkg.name}#sha256={release.digest(pkg)}"
    files[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="replace"):
        release.missing_files(TAG, bundle, assets)


def test_apple_silicon_manifest_prefers_matching_wheel(bundle):
    path = bundle / "install-macos-arm64.txt"
    assert "gradscf-1.2.3.tar.gz" in path.read_text()
    name = "gradscf-1.2.3-cp312-cp312-macosx_12_0_arm64.whl"
    release.manifests(TAG, bundle, {name: "sha256:" + "a" * 64})
    core, xc, jax = map(Requirement, path.read_text().splitlines())
    assert core.url.endswith(name + "#sha256=" + "a" * 64)
    assert xc.url == release.MAC_XC and "arm64.whl#sha256=" in xc.url
    assert str(jax) == "jax==0.8.1"


def test_disallow_extra_distributions(bundle):
    (bundle / "packages" / "unrelated.whl").touch()
    with pytest.raises(ValueError, match="two version-matched"):
        release.missing_files(TAG, bundle, {})


@pytest.mark.parametrize("failure", ["wrong_hash", "wrong_name", "yanked"])
def test_reject_different_pypi_sdist(bundle, monkeypatch, failure):
    dist = bundle / "packages"
    path = dist / "gradscf-1.2.3.tar.gz"
    sdist = dict(packagetype="sdist", filename=path.name, digests={"sha256": release.digest(path)})

    def response(url, timeout):
        if "gradscf-cuda" in url:
            raise HTTPError(url, 404, "No release", {}, None)
        return io.BytesIO(json.dumps({"urls": [sdist]}).encode())

    monkeypatch.setattr(release, "urlopen", response)
    assert release.published(TAG, dist, "gradscf")
    assert not release.published(TAG, dist, "gradscf-cuda")
    if failure == "wrong_hash":
        path.write_bytes(b"changed")
    elif failure == "wrong_name":
        sdist["filename"] = "gradscf-1.0.0.tar.gz"
    else:
        sdist["yanked"] = True
    with pytest.raises(ValueError, match="PyPI"):
        release.stage_pypi(TAG, dist, "gradscf-cuda", bundle / "out")


@pytest.mark.parametrize("project,core_available,expected", [
    ("gradscf", False, "gradscf-1.2.3.tar.gz"),
    ("gradscf-cuda", True, "gradscf_cuda-1.2.3.tar.gz"),
    ("gradscf", True, None),
])
def test_pypi_stages_one_project_or_skips_replay(bundle, monkeypatch, project, core_available, expected):
    queries = []

    def published(tag, dist, name):
        queries.append(name)
        return name == "gradscf" and core_available

    monkeypatch.setattr(release, "published", published)
    output = bundle / "out"
    release.stage_pypi(TAG, bundle / "packages", project, output)
    assert queries == (["gradscf"] if project == "gradscf" else ["gradscf", "gradscf-cuda"])
    assert list(output.iterdir()) == ([output / expected] if expected else [])
    if expected:
        assert (output / expected).read_bytes() == (bundle / "packages" / expected).read_bytes()


def test_cuda_requires_published_core_and_fresh_destination(bundle, monkeypatch):
    dist = bundle / "packages"
    output = bundle / "out"
    monkeypatch.setattr(release, "published", lambda *args: False)
    with pytest.raises(ValueError, match="before gradscf-cuda"):
        release.stage_pypi(TAG, dist, "gradscf-cuda", output)
    with pytest.raises(ValueError, match="Expected gradscf"):
        release.stage_pypi(TAG, dist, "other", output)
    assert not output.exists()
    output.mkdir()
    (output / "unexpected.whl").touch()
    with pytest.raises(FileExistsError):
        release.stage_pypi(TAG, dist, "gradscf", output)


def test_confirm_retries_missing_distribution(bundle, monkeypatch):
    monkeypatch.setattr(release.time, "sleep", lambda _: None)
    replies = iter([False, False, True])
    monkeypatch.setattr(release, "published", lambda *args: next(replies))
    release.confirm_pypi(TAG, bundle / "packages", "gradscf")
    monkeypatch.setattr(release, "published", lambda *args: False)
    with pytest.raises(RuntimeError, match="no sdist"):
        release.confirm_pypi(TAG, bundle / "packages", "gradscf")
