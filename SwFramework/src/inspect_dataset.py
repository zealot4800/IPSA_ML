from __future__ import annotations

import pandas as pd

from config import AppConfig
from dataset_loader import load_dataset_pickle, list_datasets
from preprocessing import get_feature_columns


def print_dataframe_summary(name: str, df: pd.DataFrame, sample_rows: int) -> None:
    print(f"\n{name}")
    print(f"  shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"  columns: {list(df.columns)}")

    for col in ("Label", "Window", "Phase", "Packet"):
        if col in df.columns:
            values = df[col].value_counts(dropna=False).head(10)
            print(f"  {col} values:")
            print(values.to_string())

    if sample_rows > 0:
        print(f"\n  first {sample_rows} row(s):")
        print(df.head(sample_rows).to_string())


def inspect_dataset(config: AppConfig) -> None:
    train_df, test_df, path = load_dataset_pickle(config.paths.dataset_root, config.dataset)
    print(f"Reading: {path}")
    print_dataframe_summary("Train dataframe", train_df, config.inspect.sample_rows)
    print_dataframe_summary("Test dataframe", test_df, config.inspect.sample_rows)

    feature_cols = get_feature_columns(train_df, config.dataset)
    print("\nSuggested ML split")
    print(f"  target column: {config.dataset.target_column}")
    print(f"  feature columns ({len(feature_cols)}): {feature_cols}")
    print(f"  drop columns: {[col for col in config.dataset.drop_columns if col in train_df.columns]}")


def inspect_available_datasets(config: AppConfig) -> None:
    list_datasets(config.paths.dataset_root)
