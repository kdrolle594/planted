import tarfile
import zipfile
import zlib
from pathlib import Path

from planted_ml.sources import Source


def fetch_command(source: Source, raw_dir: Path, dest: Path | None = None) -> list[str] | None:
    """Shell command that downloads a source into dest (default raw_dir/<id>), or None if manual."""
    dest = dest if dest is not None else raw_dir / source.id
    spec = source.fetch
    if spec == "manual":
        return None
    kind, _, arg = spec.partition(":")
    if kind == "kaggle" and arg:
        return ["kaggle", "datasets", "download", "-d", arg, "-p", str(dest), "--unzip"]
    if kind == "git" and arg:
        return ["git", "clone", "--depth", "1", arg, str(dest)]
    if kind == "url" and arg:
        return ["curl", "-L", "--fail", "-o", str(dest / "download"), arg]
    raise ValueError(f"source {source.id}: unknown fetch spec {spec!r}")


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
