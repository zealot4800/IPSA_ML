from __future__ import annotations

import sys
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC_DIR))

from config import load_config
from data_info import inspect_available_datasets, inspect_dataset
from search import run_search


def main() -> None:
    config = load_config()
    if config.mode == "run":
        run_search(config)
    elif config.mode == "list":
        inspect_available_datasets(config)
    elif config.mode == "inspect":
        inspect_dataset(config)
    else:
        raise SystemExit("mode must be one of: run, list, inspect")


if __name__ == "__main__":
    main()
