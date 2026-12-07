import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="planted_ml",
        description="Planted ML pipeline: fetch, manifest, train, evaluate, export.",
    )
    sub = parser.add_subparsers(dest="command", metavar="{fetch,manifest,train,evaluate,export}")
    m = sub.add_parser("manifest", help="build the train/val/test manifest from raw data")
    m.add_argument("--config", required=True, type=Path)
    m.add_argument("--raw", required=True, type=Path)
    m.add_argument("--out", required=True, type=Path)
    t = sub.add_parser("train", help="fine-tune a backbone on a manifest (resumes from --run/last.pt)")
    t.add_argument("--config", required=True, type=Path)
    t.add_argument("--manifest", required=True, type=Path)
    t.add_argument("--backbone", required=True)
    t.add_argument("--run", required=True, type=Path, help="run dir, e.g. ml/runs/<model>/<run-name>")
    t.add_argument(
        "--no-pretrained", action="store_true", help="start from random weights (tests, offline use)"
    )
    return parser


def _manifest(args: argparse.Namespace) -> int:
    from planted_ml.config import REPO_ROOT, load_config
    from planted_ml.manifest import build_manifest, collect_rows, write_manifest
    from planted_ml.sources import load_sources
    from planted_ml.taxonomy import load_taxonomy

    cfg = load_config(args.config)
    sources = load_sources(REPO_ROOT / "ml/sources/sources.toml", cfg.name)
    rows = collect_rows(cfg, sources, args.raw)
    if not rows:
        print(f"error: no images found for the {cfg.name} model under {args.raw}", file=sys.stderr)
        return 1
    manifest, report = build_manifest(rows, load_taxonomy(cfg), cfg)
    write_manifest(manifest, args.out)
    text = report.to_markdown()
    Path(f"{args.out}.report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def _train(args: argparse.Namespace) -> int:
    from planted_ml.config import load_config
    from planted_ml.manifest import labels_in, read_manifest
    from planted_ml.train import train

    cfg = load_config(args.config)
    rows = read_manifest(args.manifest)
    if not rows:
        print(f"error: manifest {args.manifest} has no rows", file=sys.stderr)
        return 1
    best = train(
        cfg, rows, labels_in(rows), args.backbone, args.run, pretrained=not args.no_pretrained
    )
    print(f"best checkpoint: {best}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "manifest":
        return _manifest(args)
    if args.command == "train":
        return _train(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
