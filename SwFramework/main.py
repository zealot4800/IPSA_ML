from __future__ import annotations

import sys
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC_DIR))

from config import load_config
from inspect_dataset import inspect_available_datasets, inspect_dataset
from model_manifest import export_keras_model_manifest
from model_search import search_hardware_model
from trainer import train_mlp


def main() -> None:
    config = load_config()

    if config.mode == "list":
        inspect_available_datasets(config)
    elif config.mode == "inspect":
        inspect_dataset(config)
    elif config.mode == "train":
        train_mlp(config)
    elif config.mode == "export_manifest":
        export_keras_model_manifest(config)
    elif config.mode == "search_hardware_model":
        search_hardware_model(config)
    elif config.mode == "train_power2_qat":
        from power2_qat import train_power2_qat

        train_power2_qat(config)
    else:
        raise SystemExit(f"Unsupported mode in SwFramework/config/config.yaml: {config.mode}")


if __name__ == "__main__":
    try:
        main()
    except ModuleNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
