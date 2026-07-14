from __future__ import annotations

from pathlib import Path
from typing import Iterable
import sys
import types

import pandas as pd

from config import DatasetConfig


def packet_view_sort_key(path: Path) -> int:
    return int(path.stem.rsplit("_p", maxsplit=1)[-1])


def iter_dataset_dirs(dataset_root: Path) -> Iterable[Path]:
    return sorted(path for path in dataset_root.iterdir() if path.is_dir())


def list_datasets(dataset_root: Path) -> None:
    print(f"Dataset root: {dataset_root}")
    for dataset_dir in iter_dataset_dirs(dataset_root):
        pickle_files = sorted(
            dataset_dir.glob("dataset_df_p*.pkl"),
            key=packet_view_sort_key,
        )
        views = [path.stem.rsplit("_p", maxsplit=1)[-1] for path in pickle_files]
        print(f"- {dataset_dir.name}: p{', p'.join(views)}")


def resolve_pickle_path(dataset_root: Path, dataset: DatasetConfig) -> Path:
    path = dataset_root / dataset.name / f"dataset_df_p{dataset.packet_view}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Dataset pickle not found: {path}")
    return path


def load_dataset_pickle(
    dataset_root: Path,
    dataset: DatasetConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    path = resolve_pickle_path(dataset_root, dataset)
    install_pandas_pickle_compat()
    obj = pd.read_pickle(path)
    if not isinstance(obj, dict):
        raise TypeError(f"Expected a dict in {path}, got {type(obj).__name__}")

    required_keys = {dataset.train_key, dataset.test_key}
    missing = required_keys.difference(obj)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise KeyError(f"Missing required key(s) in {path}: {missing_text}")

    train_df = obj[dataset.train_key]
    test_df = obj[dataset.test_key]
    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):
        raise TypeError("Expected configured train/test entries to be pandas DataFrames")
    return train_df, test_df, path


def install_pandas_pickle_compat() -> None:
    """Allow pandas 1.x pickles that reference removed pandas 2.x index modules."""
    module_name = "pandas.core.indexes.numeric"
    if module_name in sys.modules:
        return
    module = types.ModuleType(module_name)
    module.Int64Index = pd.Index
    module.UInt64Index = pd.Index
    module.Float64Index = pd.Index
    sys.modules[module_name] = module
