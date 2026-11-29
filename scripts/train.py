"""
Trening modeli z configu: osobny model i osobny run W&B dla każdego urządzenia z data.appliances.

Przykłady:
    uv run python scripts/train.py configs/base.yaml
    uv run python scripts/train.py configs/base.yaml --appliances kettle
"""

import argparse

from nilm.config import load_config
from nilm.training.trainer import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="plik YAML w configs/")
    parser.add_argument("--appliances", nargs="+", help="tylko te urządzenia z configu (domyślnie wszystkie)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.appliances:
        unknown = sorted(set(args.appliances) - set(cfg.data.appliances))
        if unknown:
            parser.error(f"urządzeń {unknown} nie ma w data.appliances configu")
        cfg.data.appliances = args.appliances
    results = run_experiment(cfg)

    print("\nPodsumowanie (test):")
    for appliance, metrics in results.items():
        print(
            f"  {appliance:16} "
            + "  ".join(
                f"{k.split('/')[1]} {v:.4g}" for k, v in metrics.items() if k.startswith("test/") and k != "test/loss"
            )
        )


if __name__ == "__main__":
    main()
