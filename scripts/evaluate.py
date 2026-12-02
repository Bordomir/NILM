"""
Ocena zapisanych modeli (job_type "eval" w W&B) z doborem post-processingu po walidacji.

Przykłady:
    uv run python scripts/evaluate.py outputs/s2p-gated-ema-kettle-abc123/best.pt
    uv run python scripts/evaluate.py outputs/s2p-gated-ema-*/best.pt --no-log
    uv run python scripts/evaluate.py outputs/r5-rnn-w299*-kettle-*/best.pt --ensemble --name r5-rnn-kettle-ens
"""

import argparse

from nilm.training.evaluation import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", help="pliki best.pt z outputs/")
    parser.add_argument("--no-log", action="store_true", help="tylko wypisz wyniki, bez runa W&B")
    parser.add_argument(
        "--ensemble", action="store_true", help="jeden model: średnia przewidywań wszystkich checkpointów"
    )
    parser.add_argument("--name", help="nazwa runa eval (dla ensemble domyślnie <nazwa>-ens<N>)")
    args = parser.parse_args()
    if args.ensemble:
        evaluate_checkpoint(args.checkpoints, log=not args.no_log, name=args.name)
        return
    for path in args.checkpoints:
        evaluate_checkpoint(path, log=not args.no_log, name=args.name)


if __name__ == "__main__":
    main()
