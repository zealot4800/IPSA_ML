from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pandas as pd

from config import Config, Dataset, Paths


def require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyArrow is required to stream the Parquet datasets; install SwFramework/requirements.txt"
        ) from exc
    return pa, pq


@dataclass(frozen=True)
class DatasetSource:
    dataset: Dataset
    paths: dict[str, Path]
    columns: tuple[str, ...]
    feature_columns: tuple[str, ...]
    row_counts: dict[str, int]

    def iter_frames(self, split: str, batch_rows: int, columns: tuple[str, ...] | None = None) -> Iterator[pd.DataFrame]:
        _, pq = require_pyarrow()
        selected = list(columns) if columns else None
        parquet = pq.ParquetFile(self.paths[split])
        for batch in parquet.iter_batches(batch_size=batch_rows, columns=selected, use_threads=True):
            yield batch.to_pandas()


def open_dataset(paths_config: Paths, dataset: Dataset) -> DatasetSource:
    pa, pq = require_pyarrow()
    directory = paths_config.dataset_root / dataset.directory
    paths = {name: directory / filename for name, filename in dataset.files.items()}
    missing_paths = [str(path) for path in paths.values() if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(f"Dataset partition(s) not found: {missing_paths}")

    files = {name: pq.ParquetFile(path) for name, path in paths.items()}
    schema = files["train"].schema_arrow
    columns = tuple(schema.names)
    for split, parquet in files.items():
        if not parquet.schema_arrow.equals(schema, check_metadata=False):
            raise ValueError(f"{split} schema does not match the training partition")
    target = dataset.target_column
    if target not in columns:
        raise KeyError(f"Configured target {target!r} is not present in {directory}")

    if dataset.feature_columns:
        features = dataset.feature_columns
    else:
        excluded = set(dataset.excluded_columns) | {target}
        features = tuple(
            field.name for field in schema
            if field.name not in excluded and (
                pa.types.is_integer(field.type) or pa.types.is_floating(field.type) or pa.types.is_boolean(field.type)
            )
        )
    missing_features = [name for name in features if name not in columns]
    if missing_features:
        raise KeyError(f"Configured feature columns are missing: {missing_features}")
    if not features:
        raise ValueError("No model input features were selected")
    row_counts = {name: parquet.metadata.num_rows for name, parquet in files.items()}
    return DatasetSource(dataset, paths, columns, tuple(features), row_counts)


def inspect_available_datasets(config: Config) -> None:
    _, pq = require_pyarrow()
    for task in config.tasks:
        dataset = task.dataset
        directory = task.paths.dataset_root / dataset.directory
        partitions = {}
        for split, filename in dataset.files.items():
            path = directory / filename
            partitions[split] = pq.ParquetFile(path).metadata.num_rows if path.exists() else None
        print(f"{dataset.name}: task={dataset.task}, rows={partitions}")


def inspect_dataset(config: Config) -> None:
    for task in config.tasks:
        source = open_dataset(task.paths, task.dataset)
        print(f"dataset: {source.dataset.name}")
        print(f"task: {source.dataset.task} ({source.dataset.task_type})")
        print(f"target: {source.dataset.target_column}")
        print(f"partitions: {source.row_counts}")
        print(f"source columns ({len(source.columns)}): {list(source.columns)}")
        print(f"configured features ({len(source.feature_columns)}): {list(source.feature_columns)}")
