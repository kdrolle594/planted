import tarfile
import zipfile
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
        return ["curl", "-L", "-o", str(dest / "download"), arg]
    raise ValueError(f"source {source.id}: unknown fetch spec {spec!r}")


def unpack(dest: Path) -> None:
    """Extract dest/download (a zip or tar archive saved by a url: fetch) into dest, then delete it.

    A missing download or one that is not an archive is left alone. Raises ValueError for a
    broken zip or for an archive member that would land outside dest.
    """
    dest = Path(dest)
    archive = dest / "download"
    if not archive.is_file():
        return
    with open(archive, "rb") as f:
        is_zip = f.read(4) == b"PK"
    if is_zip:
        try:
            with zipfile.ZipFile(archive) as z:
                root = dest.resolve()
                for name in z.namelist():
                    if not (root / name).resolve().is_relative_to(root):
                        raise ValueError(f"{archive}: member {name!r} would land outside {dest}")
                z.extractall(dest)
        except zipfile.BadZipFile as err:
            raise ValueError(f"{archive}: not a readable zip ({err})") from err
    elif tarfile.is_tarfile(archive):
        try:
            with tarfile.open(archive) as t:
                t.extractall(dest, filter="data")
        except tarfile.TarError as err:
            raise ValueError(f"{archive}: {err}") from err
    else:
        return
    archive.unlink()
