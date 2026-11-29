"""
Ocena zapisanych modeli (job_type "eval" w W&B) z doborem post-processingu po walidacji.

Przykłady:
    uv run python scripts/evaluate.py outputs/s2p-gated-ema-kettle-abc123/best.pt
    uv run python scripts/evaluate.py outputs/s2p-gated-ema-*/best.pt --no-log
"""

import argparse

from nilm.training.evaluation import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", help="pliki best.pt z outputs/")
    parser.add_argument("--no-log", action="store_true", help="tylko wypisz wyniki, bez runa W&B")
    args = parser.parse_args()
    for path in args.checkpoints:
        evaluate_checkpoint(path, log=not args.no_log)


if __name__ == "__main__":
    main()
