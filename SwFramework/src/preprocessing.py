from __future__ import annotations

import numpy as np
import pandas as pd

from config import DatasetConfig


DERIVED_FEATURES = {
    "src_ip_hi_i16",
    "src_ip_lo_i16",
    "dst_ip_hi_i16",
    "dst_ip_lo_i16",
}


def signed_u16(value: int) -> int:
    value &= 0xffff
    return value - 0x10000 if value >= 0x8000 else value


def ip_to_u16_chunks(value: str) -> tuple[int, int]:
    parts = [int(part) for part in str(value).split(".")]
    if len(parts) != 4 or any(part < 0 or part > 255 for part in parts):
        raise ValueError(f"Invalid IPv4 address in Flow ID: {value!r}")
    return (parts[0] << 8) | parts[1], (parts[2] << 8) | parts[3]


def add_derived_features(df: pd.DataFrame, feature_columns: tuple[str, ...]) -> pd.DataFrame:
    requested = DERIVED_FEATURES.intersection(feature_columns)
    if not requested:
        return df
    if "Flow ID" not in df.columns:
        missing = ", ".join(sorted(requested))
        raise KeyError(f"Cannot derive {missing}: Flow ID column is missing")

    enriched = df.copy()
    flow_parts = enriched["Flow ID"].astype(str).str.split("-", expand=True)
    if flow_parts.shape[1] < 2:
        raise ValueError("Flow ID must contain source and destination IPv4 addresses")

    src_chunks = flow_parts[0].map(ip_to_u16_chunks)
    dst_chunks = flow_parts[1].map(ip_to_u16_chunks)
    enriched["src_ip_hi_i16"] = src_chunks.map(lambda chunks: signed_u16(chunks[0]))
    enriched["src_ip_lo_i16"] = src_chunks.map(lambda chunks: signed_u16(chunks[1]))
    enriched["dst_ip_hi_i16"] = dst_chunks.map(lambda chunks: signed_u16(chunks[0]))
    enriched["dst_ip_lo_i16"] = dst_chunks.map(lambda chunks: signed_u16(chunks[1]))
    return enriched


def get_feature_columns(df: pd.DataFrame, dataset: DatasetConfig) -> list[str]:
    if dataset.feature_columns:
        missing = [col for col in dataset.feature_columns if col not in df.columns]
        if missing:
            raise KeyError(f"Configured feature column(s) missing from dataframe: {missing}")
        return list(dataset.feature_columns)

    drop_columns = set(dataset.drop_columns)
    return [col for col in df.columns if col not in drop_columns]


def prepare_features_and_labels(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dataset: DatasetConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    target_column = dataset.target_column
    if target_column not in train_df.columns or target_column not in test_df.columns:
        raise KeyError(f"Expected target column {target_column!r} in both train and test dataframes")

    train_df = add_derived_features(train_df, dataset.feature_columns)
    test_df = add_derived_features(test_df, dataset.feature_columns)
    feature_cols = get_feature_columns(train_df, dataset)
    if not feature_cols:
        raise ValueError("No feature columns left after dropping configured columns")

    x_train_df = train_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    x_test_df = test_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)

    class_names = sorted(train_df[target_column].astype(str).unique())
    class_to_index = {name: idx for idx, name in enumerate(class_names)}

    unseen_labels = sorted(set(test_df[target_column].astype(str)).difference(class_names))
    if unseen_labels:
        raise ValueError(f"Test set contains labels not present in training set: {unseen_labels}")

    y_train = train_df[target_column].astype(str).map(class_to_index).to_numpy()
    y_test = test_df[target_column].astype(str).map(class_to_index).to_numpy()

    if dataset.normalize == "none":
        x_train = x_train_df.to_numpy(dtype="float32")
        x_test = x_test_df.to_numpy(dtype="float32")
    elif dataset.normalize == "minmax":
        train_min = x_train_df.min(axis=0)
        train_max = x_train_df.max(axis=0)
        scale = (train_max - train_min).replace(0, 1)
        x_train = ((x_train_df - train_min) / scale).to_numpy(dtype="float32")
        x_test = ((x_test_df - train_min) / scale).to_numpy(dtype="float32")
    else:
        raise ValueError(f"Unsupported dataset.normalize value: {dataset.normalize!r}")
    return x_train, x_test, y_train, y_test, feature_cols, class_names
