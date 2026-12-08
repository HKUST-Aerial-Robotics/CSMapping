"""Unified CSMapping command-line entry point."""

import argparse
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(prog="python -m csmapping")
    parser.add_argument(
        "task", nargs="?", choices=("prepare", "single-session", "train", "evaluate", "evaluate-aggregate"),
        help="data preparation, single-session mapping, or crowdsourced training/evaluation",
    )
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    task = parser.parse_args(argv[:1]).task
    if task == "prepare":
        from .preprocess.cli import main as run
    elif task == "single-session":
        from .single_session import main as run
    elif task == "evaluate-aggregate":
        from .crowdsourced.aggregate import main as run
    else:
        from .crowdsourced import main as run
        return run(argv)
    return run(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
