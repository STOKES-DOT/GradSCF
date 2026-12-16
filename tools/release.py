"""Prepare or attach the two GradSCF sdists for an existing stable GitHub release."""

import hashlib
import json
import re
import subprocess
import sys
import tarfile
import time
from email.parser import BytesParser
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import urlopen

REPO = "STOKES-DOT/GradSCF"
INSTALL_TARGETS = ("cpu", "model", "cuda12", "cuda13", "macos-arm64")
DOWNLOAD = f"https://github.com/{REPO}/releases/download"
MAC_XC = (
    f"{DOWNLOAD}/v1.0.0/jax_xc-0.0.11%2Barm64.1-cp312-cp312-macosx_11_0_arm64.whl"
    "#sha256=14238e7fbb706de6cc3c9f6cc4387c27edf28db89557722e06b94d797514b6c0"
)


def check_tag(tag):
    if not re.fullmatch(r"v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", tag):
        raise ValueError("Expected a final vMAJOR.MINOR.PATCH tag")


def check_release(tag, release, commit, expected):
    if (release["tag_name"] != tag or release["draft"] or release["prerelease"]
            or not release["published_at"]):
        raise ValueError("Expected a published stable release")
    if release["target_commitish"] not in ("main", commit) or commit != expected:
        raise ValueError("Release target or tag commit changed")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sdist_path(tag, dist, project):
    if project not in ("gradscf", "gradscf-cuda"):
        raise ValueError("Expected gradscf or gradscf-cuda")
    return dist / f"{project.replace('-', '_')}-{tag[1:]}.tar.gz"


def payload(path, project, version):
    """Check project metadata and compare archive contents independently of timestamps."""
    root = f"{project.replace('-', '_')}-{version}/"
    files = {}
    with tarfile.open(path, "r:gz") as archive:
        metadata = BytesParser().parse(archive.extractfile(root + "PKG-INFO"))
        if metadata["Name"] != project or metadata["Version"] != version:
            raise ValueError(f"Wrong package or version in {path.name}")
        pins = set(metadata.get_all("Requires-Dist", []))
        required = ({f'gradscf-cuda=={version}; extra == "{extra}"' for extra in ("cuda12", "cuda13")}
                    if project == "gradscf" else {f"gradscf=={version}"})
        if not required <= pins:
            raise ValueError(f"Core and CUDA dependencies must pin {version}")
        for item in archive:
            if item.isdir():
                continue
            name = item.name.removeprefix(root)
            if not item.isfile() or name == item.name or ".." in name.split("/") or name in files:
                raise ValueError(f"Unexpected sdist member {item.name}")
            files[name] = hashlib.sha256(archive.extractfile(item).read()).digest()
    return files


def download(tag, path, assets):
    subprocess.run(["gh", "release", "download", tag, "-R", REPO,
                    "--pattern", path.name, "--dir", path.parent], check=True)
    if assets[path.name] != "sha256:" + digest(path):
        raise ValueError(f"GitHub digest mismatch for {path.name}")


def prepare_packages(tag, source, dist, assets):
    dist.mkdir(parents=True)
    for project, directory in (("gradscf", source), ("gradscf-cuda", source / "cuda")):
        path = sdist_path(tag, dist, project)
        with TemporaryDirectory() as tmp:
            # Building an sdist does not invoke the native compiler or require JAX headers.
            subprocess.run([sys.executable, "-m", "build", "--sdist", "--no-isolation",
                            "--skip-dependency-check", "--outdir", tmp, directory], check=True)
            candidate = Path(tmp) / path.name
            files = payload(candidate, project, tag[1:])
            if path.name in assets:
                download(tag, path, assets)
                if files != payload(path, project, tag[1:]):
                    raise ValueError(f"Existing {path.name} differs from tagged sources")
            else:
                path.write_bytes(candidate.read_bytes())


def manifests(tag, bundle, assets):
    dist = bundle / "packages"
    core = sdist_path(tag, dist, "gradscf")
    plugin = sdist_path(tag, dist, "gradscf-cuda")

    def url(path):
        return f"{DOWNLOAD}/{tag}/{path.name}#sha256={digest(path)}"

    cpu = f"gradscf @ {url(core)}\n"
    records = {"cpu": cpu, "model": f"gradscf[model] @ {url(core)}\n"}
    for extra in ("cuda12", "cuda13"):
        records[extra] = (f"gradscf[{extra}] @ {url(core)}\n"
                          f"gradscf-cuda @ {url(plugin)}\n")
    mac = f"gradscf-{tag[1:]}-cp312-cp312-macosx_12_0_arm64.whl"
    mac_core = cpu
    if mac in assets:
        sha = assets[mac].removeprefix("sha256:")
        mac_core = f"gradscf @ {DOWNLOAD}/{tag}/{mac}#sha256={sha}\n"
    records["macos-arm64"] = mac_core + f"jax-xc @ {MAC_XC}\njax==0.8.1\n"
    for name, contents in records.items():
        (bundle / f"install-{name}.txt").write_text(contents)

    sums = bundle / "SHA256SUMS"
    files = [core, plugin, *bundle.glob("install-*.txt")]
    lines = sorted(f"{digest(path)}  {path.name}" for path in files)
    if sums.name in assets:
        download(tag, sums, assets)
        if not set(lines).issubset(sums.read_text().splitlines()):
            raise ValueError("Existing SHA256SUMS does not match the release files")
    else:
        sums.write_text("\n".join(lines) + "\n")


def missing_files(tag, bundle, assets):
    dist = bundle / "packages"
    packages = [sdist_path(tag, dist, project) for project in ("gradscf", "gradscf-cuda")]
    if sorted(dist.iterdir()) != packages:
        raise ValueError("Expected only the two version-matched GradSCF sdists")
    # Upload sdists first. A retry must never find a published hash for a missing archive.
    missing = []
    manifests = [bundle / f"install-{key}.txt" for key in INSTALL_TARGETS]
    for path in [*packages, *manifests, bundle / "SHA256SUMS"]:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or invalid release file {path.name}")
        if path.name not in assets:
            missing.append(path)
        elif assets[path.name] != "sha256:" + digest(path):
            raise ValueError(f"Refusing to replace {path.name}")
    return missing


def published(tag, dist, project):
    path = sdist_path(tag, dist, project)
    try:
        with urlopen(f"https://pypi.org/pypi/{project}/{tag[1:]}/json", timeout=30) as response:
            files = json.load(response)["urls"]
    except HTTPError as exc:
        if exc.code == 404:
            return False
        raise
    for file in files:
        if file["packagetype"] != "sdist":
            continue
        if (file.get("yanked") or file["filename"] != path.name
                or file["digests"]["sha256"] != digest(path)):
            raise ValueError(f"Conflicting or yanked sdist on PyPI for {project}")
        return True
    return False


def stage_pypi(tag, dist, project, destination):
    path = sdist_path(tag, dist, project)
    if project == "gradscf-cuda" and not published(tag, dist, "gradscf"):
        raise ValueError(f"Publish gradscf {tag} on PyPI before gradscf-cuda")
    # A fresh directory prevents unrelated files from reaching the publisher.
    destination.mkdir()
    if published(tag, dist, project):
        print(f"{path.name} already matches PyPI")
    else:
        (destination / path.name).write_bytes(path.read_bytes())


def confirm_pypi(tag, dist, project):
    for delay in (0, 3, 6, 12, 24, 45):
        time.sleep(delay)
        if published(tag, dist, project):
            print(f"Verified {project} {tag} on PyPI against the GitHub release")
            return
    raise RuntimeError(f"PyPI has no sdist for {project} {tag}")


def release_assets(tag, commit, expected):
    release = json.loads(subprocess.check_output(
        ["gh", "api", f"repos/{REPO}/releases/tags/{tag}"]))
    check_release(tag, release, commit, expected)
    return {a["name"]: a["digest"] for a in release["assets"]}


def main():
    operation, tag, *args = sys.argv[1:]
    check_tag(tag)
    bundle = Path("bundle")
    if operation == "confirm":
        project, = args
        confirm_pypi(tag, bundle / "packages", project)
        return
    if operation == "stage":
        expected, project = args
    elif operation in ("prepare", "upload"):
        expected, = args
    else:
        raise ValueError("Expected prepare, upload, stage or confirm")
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}"], text=True).strip()
    if operation == "prepare" and not expected:
        expected = commit  # Manual dispatch selects an existing release on main.
    mainline = subprocess.check_output(["git", "rev-list", "--first-parent", "origin/main"],
                                       text=True).splitlines()
    if commit not in mainline:
        raise ValueError("Tag must point to a main branch commit")
    assets = release_assets(tag, commit, expected)
    if operation == "prepare":
        with TemporaryDirectory() as tmp:
            with subprocess.Popen(["git", "archive", commit], stdout=subprocess.PIPE) as git:
                with tarfile.open(fileobj=git.stdout, mode="r|") as source:
                    source.extractall(tmp, filter="data")
                if git.wait():
                    raise RuntimeError("Could not export the release commit")
            prepare_packages(tag, Path(tmp), bundle / "packages", assets)
        manifests(tag, bundle, assets)
        Path("release-commit").write_text(commit + "\n")
    missing = missing_files(tag, bundle, assets)
    if operation == "upload" and missing:
        for path in missing:
            subprocess.run(["gh", "release", "upload", tag, "-R", REPO, path], check=True)
        if missing_files(tag, bundle, release_assets(tag, commit, expected)):
            raise ValueError("Release is incomplete")
    if operation == "stage":
        if missing:
            raise ValueError("Release files are missing")
        stage_pypi(tag, bundle / "packages", project, Path("pypi-dist"))
    print(f"{tag} at {commit} | {operation} | {len(missing)} new release files")


if __name__ == "__main__":
    main()
