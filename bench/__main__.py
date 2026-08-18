from __future__ import annotations

import argparse

from bench import analyze, experiments
from bench_embed import main as embed_main
from bench_structured import main as structured_main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sakura AI Engine benchmark and experiment runner")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("structured", help="既存のstructured_output測定")
    subparsers.add_parser("embed", help="既存のEmbeddings測定")
    subparsers.add_parser("analyze", help="JSONLログを集計")
    for name in (
        "exp01", "exp02", "exp03", "exp04", "exp05", "exp06", "exp07", "exp08",
        "exp09", "exp10", "exp11", "exp12", "exp13", "exp14", "exp15", "exp16", "exp15report",
    ):
        subparsers.add_parser(name, help=f"{name}追加実験")
    args, rest = parser.parse_known_args(argv)
    if args.command == "structured":
        return structured_main(rest)
    if args.command == "embed":
        return embed_main(rest)
    if args.command == "analyze":
        return analyze.main(rest)
    return experiments.main([args.command, *rest])


if __name__ == "__main__":
    raise SystemExit(main())
