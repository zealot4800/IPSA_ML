from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pandas as pd

from config import Dataset, Paths, TaskConfig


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
    required_splits = ("train", "validation", "test")
    missing_names = [name for name in required_splits if name not in dataset.files]
    if missing_names:
        raise ValueError(f"Dataset configuration is missing partitions: {missing_names}")
    directory = paths_config.dataset_root / dataset.directory
    paths = {name: directory / dataset.files[name] for name in required_splits}
    missing_paths = [str(path) for path in paths.values() if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(f"Dataset partition(s) not found: {missing_paths}")

    schemas = {name: pq.ParquetFile(path).schema_arrow for name, path in paths.items()}
    columns = tuple(field.name for field in schemas["train"])
    for split, schema in schemas.items():
        if not schema.equals(schemas["train"], check_metadata=False):
            raise ValueError(f"{split} schema does not match the training partition")
    target = dataset.target_column
    if target not in columns:
        raise KeyError(f"Configured target {target!r} is not present in {directory}")

    if dataset.feature_columns:
        features = dataset.feature_columns
    else:
        excluded = set(dataset.excluded_columns) | {target}
        features = tuple(
            field.name for field in schemas["train"]
            if field.name not in excluded and (pa.types.is_integer(field.type) or pa.types.is_floating(field.type) or pa.types.is_boolean(field.type))
        )
    missing_features = [name for name in features if name not in columns]
    if missing_features:
        raise KeyError(f"Configured feature columns are missing: {missing_features}")
    overlap = (set(features) & set(dataset.excluded_columns)) | ({target} & set(features))
    if overlap:
        raise ValueError(f"Target/excluded columns cannot be model inputs: {sorted(overlap)}")
    bad_categorical = set(dataset.categorical_columns).difference(features)
    if bad_categorical:
        raise ValueError(f"categorical_columns must also be feature columns: {sorted(bad_categorical)}")
    if not features:
        raise ValueError("No model input features were selected")
    row_counts = {name: pq.ParquetFile(path).metadata.num_rows for name, path in paths.items()}
    return DatasetSource(dataset, paths, columns, tuple(features), row_counts)


def describe_datasets(tasks: tuple[TaskConfig, ...]) -> list[dict[str, object]]:
    _, pq = require_pyarrow()
    result = []
    for task in tasks:
        dataset = task.dataset
        directory = task.paths.dataset_root / dataset.directory
        files = dataset.files
        partitions = {}
        for split, filename in files.items():
            path = directory / str(filename)
            partitions[split] = pq.ParquetFile(path).metadata.num_rows if path.exists() else None
        result.append({"name": dataset.name, "task": dataset.task, "partitions": partitions})
    return result
