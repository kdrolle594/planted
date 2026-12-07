import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="planted_ml",
        description="Planted ML pipeline: fetch, manifest, train, evaluate, export.",
    )
    parser.add_subparsers(dest="command", metavar="{fetch,manifest,train,evaluate,export}")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
