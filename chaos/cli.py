"""Command line: ``python -m chaos.cli figures --all`` or ``figures --only 01_tent_map``."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

from chaos import plotting

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="chaos.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    fg = sub.add_parser("figures", help="regenerate report figures")
    fg.add_argument("--all", action="store_true")
    fg.add_argument("--only", help="experiment name, e.g. 01_tent_map")
    fg.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    plotting.use_headless()
    scripts = sorted(EXPERIMENTS.glob("[0-9][0-9]_*.py"))
    if args.only:
        scripts = [s for s in scripts if s.stem == args.only]
    elif not args.all:
        ap.error("give --all or --only NAME")
    for s in scripts:
        print(f"== {s.name}")
        for p in _load(s).run(quick=args.quick):
            print("  wrote", p)


if __name__ == "__main__":
    main()
