"""The command line: ``mangrove count network.json``, or ``python -m mangrove`` without the script.

Networks are read from Mangrove's exchange format, which the lab page and `mangrove.io.save` write.
PyTorch checkpoints are not read here, because a pickled module can run code when it is loaded.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from pydantic import ValidationError

from mangrove.certificate import certify_count
from mangrove.io import load
from mangrove.kinetics import DegenerateMotionError, region_events
from mangrove.network import Pattern
from mangrove.regions import Domain, TractabilityLimit, count_regions


def _positive(text: str) -> Fraction:
    value = Fraction(text)  # "1.5" and "3/2" are both exact here
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _spell(patterns: frozenset[Pattern]) -> str:
    return ", ".join(
        sorted("|".join("".join(str(int(b)) for b in layer) for layer in p) for p in patterns)
    )


def _count(args: argparse.Namespace) -> None:
    net, _ = load(args.network)
    domain = Domain.box(net.input_dim, -args.box, args.box)
    c = count_regions(net, domain, lower_dimensional=args.all, time_limit=args.time_limit)
    rows = [
        ("activation regions (Definition 2)", c.r2),
        ("pieces, joined across shared sides (Definition 4)", c.r4),
        ("pieces, joined where they touch (Definition 5)", c.r5),
        ("different affine functions (Definition 6)", c.r6),
    ]
    if c.r1 is not None:
        rows.insert(0, ("activation patterns, flat ones included (Definition 1)", c.r1))
    for name, n in rows:
        print(f"{n:8d}  {name}")


def _certify(args: argparse.Namespace) -> None:
    net, _ = load(args.network)
    document = certify_count(net, args.box)
    args.output.write_text(json.dumps(document), encoding="utf-8")
    print(f"{args.output} written. To check it, without this program:")
    print(f"python checker/check_count.py {args.network} {args.output}")


def _film(args: argparse.Namespace) -> None:
    film = region_events(load(args.before)[0], load(args.after)[0], args.box)
    print(f"start: {len(film.start)} regions")
    for e, n in zip(film.events, film.counts[1:], strict=True):
        told = [f"{w} {_spell(p)}" for w, p in (("born", e.born), ("died", e.died)) if p]
        print(f"t = {float(e.after):.6f}: {'; '.join(told)} -> {n}")
    print(f"end: {len(film.end)} regions, {len(film.events)} events")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mangrove", description="Exact regions of ReLU networks.")
    commands = parser.add_subparsers(required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.add_argument(
            "--box",
            type=_positive,
            default=Fraction(1),
            metavar="H",
            help="work on [-H, H]^n (default 1)",
        )
        return sub

    count = command("count", "Count the regions under each definition.")
    count.add_argument("network", type=Path)
    count.add_argument("--all", action="store_true", help="also count flat patterns (slower)")
    count.add_argument("--time-limit", type=float, metavar="SECONDS")
    count.set_defaults(run=_count)

    certify = command("certify", "Write a count with a proof that checker/check_count.py checks.")
    certify.add_argument("network", type=Path)
    certify.add_argument("-o", "--output", type=Path, default=Path("certificate.json"))
    certify.set_defaults(run=_certify)

    film = command("film", "List every change of the regions between two networks (two inputs).")
    film.add_argument("before", type=Path)
    film.add_argument("after", type=Path)
    film.set_defaults(run=_film)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        args.run(args)
    except ValidationError as error:
        print(f"mangrove: not a network file: {error.errors()[0]['msg']}", file=sys.stderr)
        return 1
    except (OSError, ValueError, TractabilityLimit, DegenerateMotionError) as error:
        print(f"mangrove: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
