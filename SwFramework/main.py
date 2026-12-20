from __future__ import annotations

import argparse
from dataclasses import replace
import sys
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC_DIR))

from config import load_config
from data import inspect_available_datasets, inspect_dataset


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser(description="Train or inspect IPSA-ML dataset profiles.")
    parser.add_argument("--mode", choices=("run", "list", "inspect"), default=config.mode)
    parser.add_argument(
        "--dataset", action="append", choices=[task.dataset.id for task in config.tasks],
        help="Select a configured dataset. Repeat to select more than one.",
    )
    args = parser.parse_args()
    tasks = tuple(task for task in config.tasks if args.dataset is None or task.dataset.id in args.dataset)
    config = replace(config, mode=args.mode, tasks=tasks)
    if config.mode == "run":
        from search import run_search

        run_search(config)
    elif config.mode == "list":
        inspect_available_datasets(config)
    elif config.mode == "inspect":
        inspect_dataset(config)


if __name__ == "__main__":
    main()
