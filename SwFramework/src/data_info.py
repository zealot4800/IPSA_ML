from __future__ import annotations

from config import Config
from data import describe_datasets, open_dataset


def inspect_available_datasets(config: Config) -> None:
    for item in describe_datasets(config.tasks):
        print(f"{item['name']}: task={item['task']}, rows={item['partitions']}")


def inspect_dataset(config: Config) -> None:
    for task in config.tasks:
        source = open_dataset(task.paths, task.dataset)
        print(f"dataset: {source.dataset.name}")
        print(f"task: {source.dataset.task} ({source.dataset.task_type})")
        print(f"target: {source.dataset.target_column}")
        print(f"partitions: {source.row_counts}")
        print(f"source columns ({len(source.columns)}): {list(source.columns)}")
        print(f"configured features ({len(source.feature_columns)}): {list(source.feature_columns)}")
