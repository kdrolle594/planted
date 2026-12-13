import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="planted_ml",
        description="Planted ML pipeline: fetch, manifest, train, evaluate, export.",
    )
    sub = parser.add_subparsers(
        dest="command", metavar="{fetch,manifest,sort-sheet,sample-sheet,train,evaluate,export}"
    )
    f = sub.add_parser("fetch", help="download the config's sources into --raw (skips ones already there)")
    f.add_argument("--config", required=True, type=Path)
    f.add_argument("--raw", required=True, type=Path)
    f.add_argument(
        "--sources", type=Path, default=None, help="source registry (default: ml/sources/sources.toml)"
    )
    m = sub.add_parser("manifest", help="build the train/val/test manifest from raw data")
    m.add_argument("--config", required=True, type=Path)
    m.add_argument("--raw", required=True, type=Path)
    m.add_argument("--out", required=True, type=Path)
    m.add_argument(
        "--sorted", type=Path, default=None, help="hand-sorted labels dir (default: ml/sources/sorted)"
    )
    s = sub.add_parser(
        "sort-sheet",
        help="numbered contact sheets + a CSV for hand-sorting a source's \"sort\" folders",
    )
    s.add_argument("--config", required=True, type=Path)
    s.add_argument("--raw", required=True, type=Path)
    s.add_argument("--source", required=True, help="source id, e.g. banana-bunch-harvest")
    s.add_argument("--out", required=True, type=Path, help="folder for <source>.csv and the sheets")
    s.add_argument("--sources", type=Path, default=None, help="default: ml/sources/sources.toml")
    s.add_argument("--mappings", type=Path, default=None, help="default: ml/sources/mappings")
    s.add_argument(
        "--sorted", type=Path, default=None,
        help="labels already typed, kept in the new CSV (default: ml/sources/sorted)",
    )
    p = sub.add_parser(
        "sample-sheet",
        help="contact sheets of random manifest photos per source and label, to check by eye",
    )
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="folder for the sheets")
    p.add_argument("--per", type=int, default=12, help="photos per source and label (default 12)")
    p.add_argument("--seed", type=int, default=0, help="change it to see different photos")
    t = sub.add_parser("train", help="fine-tune a backbone on a manifest (resumes from --run/last.pt)")
    t.add_argument("--config", required=True, type=Path)
    t.add_argument("--manifest", required=True, type=Path)
    t.add_argument("--backbone", required=True)
    t.add_argument("--run", required=True, type=Path, help="run dir, e.g. ml/runs/<model>/<run-name>")
    t.add_argument(
        "--no-pretrained", action="store_true", help="start from random weights (tests, offline use)"
    )
    t.add_argument(
        "--allow-manifest-change", action="store_true",
        help="resume even though the manifest file changed since the run started",
    )
    e = sub.add_parser(
        "evaluate", help="calibrate on val, report on test, log the run in ml/experiments.md"
    )
    e.add_argument("--config", required=True, type=Path)
    e.add_argument("--manifest", required=True, type=Path)
    e.add_argument("--run", required=True, type=Path, help="run dir holding best.pt")
    e.add_argument(
        "--experiments", type=Path, default=None, help="experiment log (default: ml/experiments.md)"
    )
    x = sub.add_parser("export", help="write model.onnx, labels.json and model-manifest.json for the app")
    x.add_argument("--config", required=True, type=Path)
    x.add_argument("--manifest", required=True, type=Path)
    x.add_argument("--run", required=True, type=Path, help="evaluated run dir (best.pt, calibration.json)")
    x.add_argument("--version", required=True, help="model version, YYYY-MM-DD.N")
    x.add_argument(
        "--ship", action="store_true", help="refuse unless every training source is cleared to ship"
    )
    x.add_argument(
        "--noncommercial-ok", action="store_true",
        help="allow --ship with non-commercial (NC) sources: only for a free app with no ads or sales",
    )
    x.add_argument("--out", type=Path, default=None, help="output dir (default: <run>/export)")
    x.add_argument(
        "--sources", type=Path, default=None, help="source registry (default: ml/sources/sources.toml)"
    )
    x.add_argument(
        "--experiments", type=Path, default=None, help="experiment log (default: ml/experiments.md)"
    )
    return parser


def _fetch(args: argparse.Namespace) -> int:
    import os
    import shutil
    import subprocess

    from planted_ml.config import REPO_ROOT, load_config
    from planted_ml.fetch import fetch_commands, remove_git_dir, unpack
    from planted_ml.sources import load_sources

    try:
        cfg = load_config(args.config)
        sources = load_sources(args.sources or REPO_ROOT / "ml/sources/sources.toml", cfg.name)
        for source in sources.values():
            dest = args.raw / source.id
            partial = args.raw / f"{source.id}.partial"
            cmds = fetch_commands(source, args.raw, partial)
            if cmds is None:
                print(f"manual: {source.id} -- place its files in {dest} yourself")
            elif dest.is_dir() and any(dest.iterdir()):
                print(f"skip: {source.id} is already downloaded at {dest}")
            else:
                remove_git_dir(partial)  # a failed git fetch leaves read-only files behind
                shutil.rmtree(partial, ignore_errors=True)
                partial.mkdir(parents=True)
                for cmd in cmds:
                    print(f"fetching {source.id}: {' '.join(cmd)}")
                    subprocess.run(cmd, check=True)
                if source.fetch.startswith("url:"):
                    unpack(partial)
                if source.fetch.startswith("git:"):
                    remove_git_dir(partial)
                shutil.rmtree(dest, ignore_errors=True)  # only an empty leftover can be here
                os.replace(partial, dest)
    except (ValueError, OSError, subprocess.CalledProcessError) as err:
        print(f"error: fetch failed: {err}", file=sys.stderr)
        return 1
    return 0


def _manifest(args: argparse.Namespace) -> int:
    from planted_ml.adapters import UnmappedClassError

    # Bad hand-edited input (sorted CSVs, tracker exports, mappings, raw folders) is an error
    # line, not a traceback.
    try:
        return _run_manifest(args)
    except (ValueError, OSError, UnmappedClassError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


def _run_manifest(args: argparse.Namespace) -> int:
    from planted_ml.config import REPO_ROOT, load_config
    from planted_ml.manifest import build_manifest, collect_rows, write_manifest
    from planted_ml.sources import load_sources
    from planted_ml.taxonomy import load_taxonomy

    from planted_ml.adapters import mapping_crops
    from planted_ml.sorting import load_sorted

    cfg = load_config(args.config)
    sources = load_sources(REPO_ROOT / "ml/sources/sources.toml", cfg.name)
    rows = collect_rows(cfg, sources, args.raw)
    if not rows:
        print(f"error: no images found for the {cfg.name} model under {args.raw}", file=sys.stderr)
        return 1
    sorted_labels = load_sorted(args.sorted or REPO_ROOT / "ml/sources/sorted")
    source_crops = {
        sid: mapping_crops(REPO_ROOT / "ml/sources/mappings" / s.mapping)
        for sid, s in sources.items() if s.mapping is not None
    }
    manifest, report = build_manifest(
        rows, load_taxonomy(cfg), cfg, sorted_labels=sorted_labels, source_crops=source_crops
    )
    write_manifest(manifest, args.out)
    text = report.to_markdown()
    Path(f"{args.out}.report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def _sort_sheet(args: argparse.Namespace) -> int:
    import hashlib

    from planted_ml.adapters import SORT, UnmappedClassError
    from planted_ml.config import REPO_ROOT, load_config
    from planted_ml.manifest import collect_rows
    from planted_ml.sorting import load_sorted, load_sorted_file, write_sort_sheet
    from planted_ml.sources import load_sources

    try:
        cfg = load_config(args.config)
        sources = load_sources(args.sources or REPO_ROOT / "ml/sources/sources.toml", cfg.name)
        if args.source not in sources:
            raise ValueError(f"no source {args.source!r} for the {cfg.name} model")
        rows = collect_rows(cfg, {args.source: sources[args.source]}, args.raw, args.mappings)
        rows = [r for r in rows if r.label == SORT]
        if not rows:
            raise ValueError(f"source {args.source} has no photos in folders mapped to \"sort\"")
        known = load_sorted(args.sorted or REPO_ROOT / "ml/sources/sorted")
        base = (args.raw / args.source).resolve()
        photos = []
        for r in rows:
            sha = hashlib.sha1(Path(r.path).read_bytes()).hexdigest()
            photos.append((Path(r.path).resolve().relative_to(base).as_posix(), Path(r.path), sha))
        # Labels typed into the CSV on Drive but not yet saved to the repo must survive a rerun.
        shown = {sha: name for name, _, sha in photos}
        drive_csv = args.out / f"{args.source}.csv"
        if drive_csv.is_file():
            for sha, label in load_sorted_file(drive_csv).items():
                if known.get(sha) not in (None, label):
                    print(f"conflict: {shown.get(sha, sha)} is {label!r} in {drive_csv} but "
                          f"{known[sha]!r} in the repo; keeping {label!r}")
                known[sha] = label
        csv_path, sheets = write_sort_sheet(photos, known, args.out, args.source)
    except (ValueError, OSError, UnmappedClassError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    done = sum(1 for _, _, sha in photos if known.get(sha))
    print(f"{len(photos)} photos to sort ({done} already labelled); wrote {csv_path} and {len(sheets)} sheet(s)")
    return 0


def _sample_sheet(args: argparse.Namespace) -> int:
    from planted_ml.config import load_config
    from planted_ml.manifest import read_manifest
    from planted_ml.sorting import write_sample_sheets

    try:
        cfg = load_config(args.config)
        rows = read_manifest(args.manifest)
        if not rows:
            raise ValueError(f"manifest {args.manifest} has no rows")
        sheets = write_sample_sheets(rows, args.out, per=args.per, seed=args.seed)
    except (ValueError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    groups = len({(r.source, r.label) for r in rows})
    print(f"{cfg.name}: wrote {len(sheets)} sheet(s) for {groups} source/label pair(s) into {args.out}")
    return 0


def _train(args: argparse.Namespace) -> int:
    import hashlib

    from planted_ml.config import load_config
    from planted_ml.manifest import labels_in, read_manifest
    from planted_ml.train import train

    try:
        cfg = load_config(args.config)
        rows = read_manifest(args.manifest)
        if not rows:
            raise ValueError(f"manifest {args.manifest} has no rows")
        sha = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
        best = train(
            cfg, rows, labels_in(rows), args.backbone, args.run, pretrained=not args.no_pretrained,
            manifest_sha256=sha, allow_manifest_change=args.allow_manifest_change,
        )
    except (ValueError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(f"best checkpoint: {best}")
    return 0


def _say(text: str) -> None:
    """print() that survives consoles whose encoding lacks characters such as the ≥ sign."""
    try:
        print(text)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "ascii"
        print(text.encode(enc, errors="replace").decode(enc))


def _evaluate(args: argparse.Namespace) -> int:
    try:
        return _run_evaluate(args)
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


def _run_evaluate(args: argparse.Namespace) -> int:
    import json
    import math

    import torch

    from planted_ml.calibrate import choose_cutoff, ece, fit_temperature, predict_logits, softmax
    from planted_ml.config import REPO_ROOT, load_config
    from planted_ml.evaluate import (
        append_experiment,
        evaluate,
        gate_message,
        unsupported_index,
        write_report,
    )
    from planted_ml.manifest import read_manifest
    from planted_ml.taxonomy import load_taxonomy
    from planted_ml.train import load_checkpoint

    cfg = load_config(args.config)
    best = args.run / "best.pt"
    if not best.exists():
        raise ValueError(f"no checkpoint at {best}: train first")
    rows = read_manifest(args.manifest)
    val_rows = [r for r in rows if r.split == "val"]
    test_rows = [r for r in rows if r.split == "test"]
    if not val_rows:
        raise ValueError(f"manifest {args.manifest} has no val rows to calibrate on")
    if not test_rows:
        raise ValueError(f"manifest {args.manifest} has no test rows to evaluate")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = load_checkpoint(best, device=device)
    if meta.get("config_name", cfg.name) != cfg.name:
        raise ValueError(
            f"checkpoint {best} is a {meta['config_name']} model but the config is {cfg.name}"
        )
    labels = meta["labels"]
    taxonomy = load_taxonomy(cfg)
    unsup = unsupported_index(labels, taxonomy)

    val_logits, val_targets = predict_logits(model, val_rows, labels, cfg, device)
    temperature = fit_temperature(val_logits, val_targets)
    if not (math.isfinite(temperature) and temperature > 0):
        # A NaN or infinite T would bake garbage into every probability the app shows.
        raise ValueError(
            f"calibration failed: temperature came out as {temperature!r}, not a positive number. "
            "Check the val photos and the training run (did the loss blow up?); nothing was written"
        )
    val_probs = softmax(val_logits, temperature)
    cutoff = choose_cutoff(
        val_probs, val_targets, -1 if unsup is None else unsup, cfg.accept_precision
    )
    calibration = {
        "temperature": temperature,
        "cutoff": cutoff,
        "ece_before_val": ece(softmax(val_logits), val_targets),
        "ece_after_val": ece(val_probs, val_targets),
    }
    (args.run / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")

    test_logits, test_targets = predict_logits(model, test_rows, labels, cfg, device)
    report = evaluate(
        softmax(test_logits, temperature),
        test_targets,
        labels,
        taxonomy,
        cfg,
        temperature=temperature,
        cutoff=cutoff,
        ece_before=ece(softmax(test_logits), test_targets),
        run=args.run.name,
        backbone=meta["backbone"],
        sources=meta.get("sources", []),
    )
    write_report(report, args.run)
    experiments = args.experiments or REPO_ROOT / "ml" / "experiments.md"
    append_experiment(report, experiments, None, "")
    print(f"report: {args.run / 'report.md'}")
    _say(gate_message(report, cfg))
    return 0


def _export(args: argparse.Namespace) -> int:
    from planted_ml.sources import UnshippableDataError

    try:
        return _run_export(args)
    except (ValueError, UnshippableDataError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


def _run_export(args: argparse.Namespace) -> int:
    from planted_ml.config import REPO_ROOT, load_config
    from planted_ml.evaluate import set_experiment_size
    from planted_ml.export import export_artifacts
    from planted_ml.manifest import read_manifest

    cfg = load_config(args.config)
    out_dir = args.out or args.run / "export"
    manifest = export_artifacts(
        cfg, args.run, read_manifest(args.manifest), args.version,
        out_dir=out_dir, ship=args.ship, sources_path=args.sources,
        noncommercial_ok=args.noncommercial_ok,
    )
    size_mb = manifest["bytes"] / 1024 / 1024
    experiments = args.experiments or REPO_ROOT / "ml" / "experiments.md"
    set_experiment_size(experiments, cfg.name, args.run.name, size_mb)
    print(f"model: {out_dir / manifest['file']}")
    print(
        f"{manifest['precision']}, {size_mb:.1f} MB, version {manifest['version']}, "
        f"shipOk {str(manifest['shipOk']).lower()}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "fetch":
        return _fetch(args)
    if args.command == "manifest":
        return _manifest(args)
    if args.command == "sort-sheet":
        return _sort_sheet(args)
    if args.command == "sample-sheet":
        return _sample_sheet(args)
    if args.command == "train":
        return _train(args)
    if args.command == "evaluate":
        return _evaluate(args)
    if args.command == "export":
        return _export(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
