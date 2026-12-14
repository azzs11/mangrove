"""The command line: ``mangrove count network.json``, or ``python -m mangrove`` without the script.

Networks are read from Mangrove's exchange format, which the lab page and `mangrove.io.save` write,
or from ONNX files.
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
from mangrove.io import Provenance, load, save
from mangrove.kinetics import DegenerateMotionError, region_events
from mangrove.network import ExactMLP, Pattern
from mangrove.regions import Domain, TractabilityLimit, count_regions
from mangrove.search import ExceededError, prove_at_most, search_maximum


def _positive(text: str) -> Fraction:
    value = Fraction(text)  # "1.5" and "3/2" are both exact here
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _point(text: str) -> tuple[Fraction, ...]:
    return tuple(Fraction(v) for v in text.split(","))


def _network(path: Path) -> ExactMLP:
    if path.suffix == ".onnx":
        from mangrove.onnx_reader import read_onnx  # noqa: PLC0415 (needs the onnx package)

        return read_onnx(path)
    return load(path)[0]


def _spell(patterns: frozenset[Pattern]) -> str:
    return ", ".join(
        sorted("|".join("".join(str(int(b)) for b in layer) for layer in p) for p in patterns)
    )


def _count(args: argparse.Namespace) -> None:
    net = _network(args.network)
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


def _how_to_check(script: str, network: Path, certificate: Path) -> None:
    print(f"{certificate} written. To check it, without this program:")
    print(f"python checker/{script} {network} {certificate}")
    print("(the checkers need only Python: https://github.com/azzs11/mangrove/tree/main/checker)")


def _certify(args: argparse.Namespace) -> None:
    net, _ = load(args.network)
    document = certify_count(net, args.box)
    args.output.write_text(json.dumps(document), encoding="utf-8")
    _how_to_check("check_count.py", args.network, args.output)


def _bound(args: argparse.Namespace) -> None:
    net = _network(args.network)
    n = net.input_dim
    lower = args.lower or (-args.box,) * n
    upper = args.upper or (args.box,) * n
    if args.at_most is None:
        document = search_maximum(net, lower, upper, time_limit=args.time_limit)
        largest = Fraction(document["maximum"])
        print(f"the largest output on the box is {document['maximum']} = {float(largest):.10g}")
        print(f"reached at {', '.join(document['point'])}")
    else:
        try:
            document = prove_at_most(net, lower, upper, args.at_most, time_limit=args.time_limit)
        except ExceededError as found:
            at = ", ".join(f"{v.numerator}/{v.denominator}" for v in found.point)
            print(f"no: the output is {float(found.value):.10g} at {at}")
            return
        print(f"yes: the output is at most {args.at_most} everywhere on the box")
    args.output.write_text(json.dumps(document), encoding="utf-8")
    network = args.network
    if network.suffix == ".onnx":  # the checker reads only JSON
        network = args.output.with_name(f"{network.stem}.network.json")
        save(network, net, Provenance(source=f"read from {args.network.name}"))
    _how_to_check("check_search.py", network, args.output)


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

    bound = command("bound", "Find the largest output on a box, or prove a bound, with a proof.")
    bound.add_argument("network", type=Path, help="exchange format, or .onnx; one output")
    bound.add_argument(
        "--lower", type=_point, metavar="A,B,...", help="the box's lower corner, as --lower=-1,0"
    )
    bound.add_argument("--upper", type=_point, metavar="A,B,...", help="its upper corner")
    bound.add_argument(
        "--at-most", type=Fraction, metavar="T", help="prove this bound instead of the maximum"
    )
    bound.add_argument("--time-limit", type=float, metavar="SECONDS")
    bound.add_argument("-o", "--output", type=Path, default=Path("certificate.json"))
    bound.set_defaults(run=_bound)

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
    except (ImportError, OSError, ValueError, TractabilityLimit, DegenerateMotionError) as error:
        print(f"mangrove: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
