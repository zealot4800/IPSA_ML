from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


@dataclass(frozen=True)
class PathsConfig:
    dataset_root: Path
    model_dir: Path
    manifest_dir: Path


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    packet_view: str
    model_suffix: str
    train_key: str
    test_key: str
    target_column: str
    drop_columns: tuple[str, ...]
    feature_columns: tuple[str, ...]
    normalize: str


@dataclass(frozen=True)
class InspectConfig:
    sample_rows: int


@dataclass(frozen=True)
class HiddenLayerConfig:
    units: int
    activation: str
    dropout: float


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    batch_size: int
    validation_split: float
    random_seed: int
    hidden_layers: tuple[HiddenLayerConfig, ...]


@dataclass(frozen=True)
class SearchConfig:
    min_accuracy: float
    candidates: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class QuantizationConfig:
    min_shift: int
    max_shift: int
    zero_threshold: float
    fine_tune_epochs: int
    learning_rate: float
    source_model_suffix: str
    float_warmup_epochs: int


@dataclass(frozen=True)
class AppConfig:
    mode: str
    paths: PathsConfig
    dataset: DatasetConfig
    inspect: InspectConfig
    training: TrainingConfig
    search: SearchConfig
    quantization: QuantizationConfig


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyYAML is required to read SwFramework/config/config.yaml. Install dependencies with "
            "`python3 -m pip install -r SwFramework/requirements.txt`."
        ) from exc

    with path.open("r", encoding="utf-8") as config_file:
        raw = yaml.safe_load(config_file) or {}

    return parse_config(raw)


def parse_config(raw: dict[str, Any]) -> AppConfig:
    paths = raw.get("paths", {})
    dataset = raw.get("dataset", {})
    inspect = raw.get("inspect", {})
    training = raw.get("training", {})
    search = raw.get("search", {})
    quantization = raw.get("quantization", {})

    dataset_root = resolve_project_path(paths.get("dataset_root", "dataset"))
    model_dir = resolve_project_path(paths.get("model_dir", "saved_models"))
    manifest_dir = resolve_project_path(paths.get("manifest_dir", "saved_models/manifests"))

    hidden_layers = tuple(
        HiddenLayerConfig(
            units=int(layer["units"]),
            activation=str(layer.get("activation", "relu")),
            dropout=float(layer.get("dropout", 0.0)),
        )
        for layer in training.get("hidden_layers", [])
    )
    if not hidden_layers:
        hidden_layers = (
            HiddenLayerConfig(units=64, activation="relu", dropout=0.2),
            HiddenLayerConfig(units=32, activation="relu", dropout=0.2),
        )

    return AppConfig(
        mode=str(raw.get("mode", "inspect")).lower(),
        paths=PathsConfig(
            dataset_root=dataset_root,
            model_dir=model_dir,
            manifest_dir=manifest_dir,
        ),
        dataset=DatasetConfig(
            name=str(dataset["name"]),
            packet_view=str(dataset.get("packet_view", "1")),
            model_suffix=str(dataset.get("model_suffix", "")).strip(),
            train_key=str(dataset.get("train_key", "ungrouped_train_df")),
            test_key=str(dataset.get("test_key", "ungrouped_test_df")),
            target_column=str(dataset.get("target_column", "Label")),
            drop_columns=tuple(dataset.get("drop_columns", [])),
            feature_columns=tuple(dataset.get("feature_columns", [])),
            normalize=str(dataset.get("normalize", "minmax")).lower(),
        ),
        inspect=InspectConfig(
            sample_rows=int(inspect.get("sample_rows", 3)),
        ),
        training=TrainingConfig(
            epochs=int(training.get("epochs", 10)),
            batch_size=int(training.get("batch_size", 64)),
            validation_split=float(training.get("validation_split", 0.2)),
            random_seed=int(training.get("random_seed", 42)),
            hidden_layers=hidden_layers,
        ),
        search=SearchConfig(
            min_accuracy=float(search.get("min_accuracy", 0.98)),
            candidates=parse_search_candidates(search.get("candidates", [])),
        ),
        quantization=QuantizationConfig(
            min_shift=int(quantization.get("min_shift", -8)),
            max_shift=int(quantization.get("max_shift", 2)),
            zero_threshold=float(quantization.get("zero_threshold", 2 ** -8)),
            fine_tune_epochs=int(quantization.get("fine_tune_epochs", 10)),
            learning_rate=float(quantization.get("learning_rate", 1e-4)),
            source_model_suffix=str(quantization.get("source_model_suffix", "")).strip(),
            float_warmup_epochs=int(quantization.get("float_warmup_epochs", training.get("epochs", 10))),
        ),
    )


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def parse_search_candidates(raw_candidates: list[Any]) -> tuple[tuple[int, ...], ...]:
    if not raw_candidates:
        return (
            (),
            (4,),
            (8,),
            (4, 4),
            (8, 4),
            (8, 8),
            (16, 8),
        )

    candidates = []
    for candidate in raw_candidates:
        if candidate is None:
            candidates.append(())
        elif isinstance(candidate, int):
            candidates.append((int(candidate),))
        elif isinstance(candidate, dict):
            raise ValueError(f"Invalid search candidate {candidate!r}; use a list like [8, 4]")
        else:
            candidates.append(tuple(int(value) for value in candidate))
    return tuple(candidates)
