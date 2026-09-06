from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from math import ceil, log2
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from data import DatasetSource


@dataclass
class PreprocessingState:
    version: str
    task_type: str
    target_column: str
    source_features: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    category_values: dict[str, list[str]]
    feature_order: list[str]
    imputation: str
    impute_values: dict[str, float]
    normalization: str
    offsets: dict[str, float]
    scales: dict[str, float]
    target_mapping: dict[str, int]
    input_scale_exponents: list[int]
    input_integer_bounds: list[int]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PreprocessingState":
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    @property
    def input_dim(self) -> int:
        return len(self.feature_order)

    @property
    def output_dim(self) -> int:
        return len(self.target_mapping) if self.task_type == "multiclass_classification" else 1

    @property
    def class_names(self) -> list[str]:
        return [name for name, _ in sorted(self.target_mapping.items(), key=lambda item: item[1])]

    def transform(self, frame: pd.DataFrame, include_target: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        arrays: list[np.ndarray] = []
        for name in self.numeric_features:
            values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)
            values[~np.isfinite(values)] = self.impute_values[name]
            values = (values - self.offsets[name]) / self.scales[name]
            arrays.append(values.astype(np.float32).reshape(-1, 1))
        for name in self.categorical_features:
            values = frame[name].fillna("<missing>").astype(str).to_numpy()
            categories = self.category_values[name]
            arrays.append(np.column_stack([(values == value).astype(np.float32) for value in categories]))
            arrays.append((~np.isin(values, categories)).astype(np.float32).reshape(-1, 1))
        x = np.concatenate(arrays, axis=1)
        if not include_target:
            return x, None
        target = frame[self.target_column]
        labels = target.astype(str)
        unseen = sorted(set(labels.unique()).difference(self.target_mapping))
        if unseen:
            raise ValueError(f"Partition contains labels absent from training: {unseen}")
        dtype = np.float32 if self.task_type == "binary_classification" else np.int64
        y = labels.map(self.target_mapping).to_numpy(dtype=dtype)
        if self.task_type == "binary_classification":
            y = y.reshape(-1, 1)
        return x, y


def fit_preprocessor(source: DatasetSource, batch_rows: int) -> PreprocessingState:
    config = source.dataset
    categorical = list(config.categorical_columns)
    numeric = [name for name in source.feature_columns if name not in categorical]
    if config.imputation not in {"mean", "zero"}:
        raise ValueError("Supported imputation values are 'mean' and 'zero'")
    if config.normalization not in {"standard", "minmax", "none"}:
        raise ValueError("Supported normalization values are 'standard', 'minmax', and 'none'")

    count = {name: 0 for name in numeric}
    sums = {name: 0.0 for name in numeric}
    sum_squares = {name: 0.0 for name in numeric}
    minima = {name: float("inf") for name in numeric}
    maxima = {name: float("-inf") for name in numeric}
    category_sets = {name: set() for name in categorical}
    target_values: set[str] = set()
    columns = tuple(source.feature_columns) + (config.target_column,)
    for frame in source.iter_frames("train", batch_rows, columns):
        for name in numeric:
            values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)
            finite = values[np.isfinite(values)]
            if finite.size:
                count[name] += int(finite.size)
                sums[name] += float(finite.sum())
                sum_squares[name] += float(np.square(finite).sum())
                minima[name] = min(minima[name], float(finite.min()))
                maxima[name] = max(maxima[name], float(finite.max()))
        for name in categorical:
            category_sets[name].update(frame[name].fillna("<missing>").astype(str).unique())
        target_values.update(frame[config.target_column].astype(str).unique())

    empty = [name for name, value in count.items() if value == 0]
    if empty:
        raise ValueError(f"Training features contain no finite values: {empty}")
    impute = {name: (sums[name] / count[name] if config.imputation == "mean" else 0.0) for name in numeric}
    offsets: dict[str, float] = {}
    scales: dict[str, float] = {}
    for name in numeric:
        if config.normalization == "standard":
            mean = sums[name] / count[name]
            variance = max(sum_squares[name] / count[name] - mean * mean, 0.0)
            offsets[name], scales[name] = mean, max(variance ** 0.5, 1e-12)
        elif config.normalization == "minmax":
            offsets[name], scales[name] = minima[name], max(maxima[name] - minima[name], 1e-12)
        else:
            offsets[name], scales[name] = 0.0, 1.0
    categories = {name: sorted(values) for name, values in category_sets.items()}
    feature_order = list(numeric)
    for name in categorical:
        feature_order.extend([f"{name}={value}" for value in categories[name]])
        feature_order.append(f"{name}=<unknown>")

    scale_exponents: list[int] = []
    integer_bounds: list[int] = []
    for name in numeric:
        transformed = [
            (minima[name] - offsets[name]) / scales[name],
            (maxima[name] - offsets[name]) / scales[name],
            (impute[name] - offsets[name]) / scales[name],
        ]
        maximum = max(abs(value) for value in transformed)
        exponent = _power2_scale_exponent(maximum, 16)
        scale_exponents.append(exponent)
        # Numeric inference values can exceed calibration extrema and saturate at either int16 endpoint.
        integer_bounds.append(32768)
    for name in categorical:
        for _ in range(len(categories[name]) + 1):
            exponent = _power2_scale_exponent(1.0, 16)
            scale_exponents.append(exponent)
            integer_bounds.append(min(32767, int(ceil(1.0 / (2.0 ** exponent)))))

    if config.label_mapping:
        mapping = dict(config.label_mapping)
        missing = target_values.difference(mapping)
        extra = set(mapping).difference(target_values)
        if missing or extra or sorted(mapping.values()) != list(range(len(mapping))):
            raise ValueError(f"label_mapping mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
    else:
        mapping = {name: index for index, name in enumerate(sorted(target_values))}
    if config.task_type == "binary_classification" and len(mapping) != 2:
        raise ValueError(f"Binary classification requires exactly two labels, found {len(mapping)}")
    if config.task_type == "multiclass_classification" and len(mapping) < 3:
        raise ValueError(f"Multiclass classification requires at least three labels, found {len(mapping)}")
    return PreprocessingState(
        "1.0", config.task_type, config.target_column, list(source.feature_columns), numeric, categorical,
        categories, feature_order, config.imputation, impute, config.normalization, offsets, scales, mapping,
        scale_exponents, integer_bounds,
    )


def _power2_scale_exponent(maximum_absolute_value: float, bits: int) -> int:
    if maximum_absolute_value <= 0:
        return 0
    return int(ceil(log2(maximum_absolute_value / (2 ** (bits - 1) - 1))))


def iter_transformed(
    source: DatasetSource, state: PreprocessingState, split: str, batch_rows: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    columns = tuple(source.feature_columns) + (source.dataset.target_column,)
    for frame in source.iter_frames(split, batch_rows, columns):
        x, y = state.transform(frame)
        assert y is not None
        yield x, y
