import os
import shutil
import stat
import tarfile
import zipfile
import zlib
from pathlib import Path, PurePosixPath

from planted_ml.sources import Source


def fetch_commands(source: Source, raw_dir: Path, dest: Path | None = None) -> list[list[str]] | None:
    """Commands that download a source into dest (default raw_dir/<id>), run in order; None if manual.

    Fetch specs: "kaggle:<owner>/<name>", "url:<url>" (a zip or tar), "manual", and
    "git:<url>" or "git:<url>#<path>". With a path, only that folder of the repo is checked out
    (a shallow, sparse clone), e.g. PlantVillage's raw/color without its grayscale and
    segmented copies.
    """
    dest = dest if dest is not None else raw_dir / source.id
    spec = source.fetch
    if spec == "manual":
        return None
    kind, _, arg = spec.partition(":")
    if kind == "kaggle" and arg:
        return [["kaggle", "datasets", "download", "-d", arg, "-p", str(dest), "--unzip"]]
    if kind == "git" and arg:
        url, hashmark, path = arg.partition("#")
        if not url:
            raise ValueError(f"source {source.id}: fetch spec {spec!r} has no repository url")
        if not hashmark:
            return [["git", "clone", "--depth", "1", url, str(dest)]]
        p = PurePosixPath(path)
        if not path or p.is_absolute() or ".." in p.parts or "\\" in path:
            raise ValueError(
                f"source {source.id}: fetch spec {spec!r} needs a folder inside the repo after '#', "
                "like raw/color"
            )
        return [
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(dest)],
            ["git", "-C", str(dest), "sparse-checkout", "set", path],
        ]
    if kind == "url" and arg:
        return [["curl", "-L", "--fail", "-o", str(dest / "download"), arg]]
    raise ValueError(f"source {source.id}: unknown fetch spec {spec!r}")


def remove_git_dir(dest: Path) -> None:
    """Delete dest/.git after a git: fetch. We only need the photos, not the history (which holds a
    second copy of every file). Git marks its object files read-only, so those are made writable."""

    def _writable_retry(func, path, _exc):
        os.chmod(path, stat.S_IWRITE)
        func(path)

    git_dir = Path(dest) / ".git"
    if git_dir.exists():
        shutil.rmtree(git_dir, onexc=_writable_retry)


def unpack(dest: Path) -> None:
    """Extract dest/download (a zip or tar archive saved by a url: fetch) into dest, then delete it.

    A missing download is left alone. Raises ValueError when the download is not a zip or tar,
    is broken, or has a member that would land outside dest.
    """
    dest = Path(dest)
    archive = dest / "download"
    if not archive.is_file():
        return
    try:
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as z:
                root = dest.resolve()
                for name in z.namelist():
                    if not (root / name).resolve().is_relative_to(root):
                        raise ValueError(f"{archive}: member {name!r} would land outside {dest}")
                z.extractall(dest)
        elif tarfile.is_tarfile(archive):
            with tarfile.open(archive) as t:
                t.extractall(dest, filter="data")
        else:
            raise ValueError(
                f"{archive}: not a zip or tar archive (every url: source must be one); "
                "the server may have sent an error page"
            )
    except (zipfile.BadZipFile, tarfile.TarError, zlib.error, EOFError) as err:
        raise ValueError(f"{archive}: broken archive ({err})") from err
    archive.unlink()
