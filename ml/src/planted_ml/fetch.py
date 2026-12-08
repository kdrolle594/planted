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
