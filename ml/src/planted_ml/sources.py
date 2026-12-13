import dataclasses
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, get_args

Role = Literal["lab", "field", "yard", "negative"]
_ROLES = get_args(Role)


@dataclass(frozen=True)
class Source:
    id: str
    models: tuple[str, ...]
    url: str
    license: str
    license_quote: str
    checked_on: str
    ship_ok: bool
    role: Role
    fetch: str
    mapping: str | None
    noncommercial: bool = False  # license forbids commercial use; ships only with --noncommercial-ok


class UnshippableDataError(Exception):
    pass


_NC_TOKEN = re.compile(r"(?<![A-Za-z])NC(?![A-Za-z])", re.IGNORECASE)
_NC_WORDS = re.compile(r"non-?commercial", re.IGNORECASE)


def _looks_noncommercial(license: str) -> bool:
    return bool(_NC_TOKEN.search(license) or _NC_WORDS.search(license))


_SA_TOKEN = re.compile(r"(?<![A-Za-z])SA(?![A-Za-z])", re.IGNORECASE)
_SA_WORDS = re.compile(r"share[- ]?alike", re.IGNORECASE)


def looks_share_alike(license: str) -> bool:
    """True for ShareAlike licences (e.g. CC BY-SA): a model trained on them must use the same licence."""
    return bool(_SA_TOKEN.search(license) or _SA_WORDS.search(license))


_REQUIRED = ("id", "models", "url", "license", "ship_ok", "role", "fetch")


def _parse(entry: dict, path: Path) -> Source:
    fields = {f.name for f in dataclasses.fields(Source)}
    sid = entry.get("id", "<no id>")
    unknown = sorted(set(entry) - fields)
    if unknown:
        raise ValueError(f"source {sid} in {path}: unknown key(s): {', '.join(unknown)}")
    missing = [k for k in _REQUIRED if k not in entry]
    if missing:
        raise ValueError(f"source {sid} in {path}: missing key(s): {', '.join(missing)}")
    entry = dict(entry)
    entry.setdefault("license_quote", "")
    entry.setdefault("checked_on", "")
    entry.setdefault("mapping", None)
    entry.setdefault("noncommercial", False)
    for key in ("id", "url", "license", "license_quote", "checked_on", "role", "fetch"):
        if not isinstance(entry[key], str):
            raise ValueError(f"source {sid} in {path}: {key} must be a string")
    if entry["mapping"] is not None and not isinstance(entry["mapping"], str):
        raise ValueError(f"source {sid} in {path}: mapping must be a string")
    if not isinstance(entry["noncommercial"], bool):
        raise ValueError(f"source {sid} in {path}: noncommercial must be true or false (a bare boolean)")
    if not isinstance(entry["ship_ok"], bool):
        raise ValueError(f"source {sid} in {path}: ship_ok must be true or false (a bare boolean)")
    if not isinstance(entry["models"], list) or not all(isinstance(m, str) for m in entry["models"]):
        raise ValueError(f"source {sid} in {path}: models must be a list of strings")
    entry["models"] = tuple(entry["models"])
    if entry["ship_ok"] and _looks_noncommercial(entry["license"]) and not entry["noncommercial"]:
        raise ValueError(
            f"source {sid} in {path}: license {entry['license']!r} looks non-commercial; "
            "ship_ok = true needs noncommercial = true"
        )
    if entry["role"] not in _ROLES:
        raise ValueError(f"source {sid} in {path}: unknown role {entry['role']!r}")
    if entry["ship_ok"] and not (entry["license_quote"].strip() and entry["checked_on"].strip()):
        raise ValueError(
            f"source {sid} in {path}: ship_ok = true requires non-empty license_quote and checked_on"
        )
    return Source(**entry)


def load_sources(path: Path, model: str) -> dict[str, Source]:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    unknown = sorted(set(data) - {"sources"})
    if unknown:
        raise ValueError(f"unknown key(s) in {path}: {', '.join(unknown)}")
    out: dict[str, Source] = {}
    seen: set[str] = set()
    for entry in data.get("sources", []):
        s = _parse(entry, path)
        if s.id in seen:
            raise ValueError(f"duplicate source id {s.id} in {path}")
        seen.add(s.id)
        if model in s.models:
            out[s.id] = s
    return out


def assert_shippable(source_ids: Iterable[str], sources: dict[str, Source]) -> None:
    blocked = []
    for sid in source_ids:
        s = sources.get(sid)
        if s is None:
            blocked.append(f"{sid} (not in registry)")
        elif not s.ship_ok:
            blocked.append(f"{sid} (license: {s.license})")
    if blocked:
        raise UnshippableDataError(
            "cannot ship a model trained on source(s) not cleared for shipping: " + ", ".join(blocked)
        )
