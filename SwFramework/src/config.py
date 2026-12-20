from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULTS_PATH = ROOT / "config" / "defaults.yaml"


@dataclass(frozen=True)
class Paths:
    dataset_root: Path
    output_root: Path
    primitive_catalogue: Path


@dataclass(frozen=True)
class Dataset:
    id: str
    name: str
    task: str
    directory: str
    files: dict[str, str]
    target_column: str
    task_type: str
    feature_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    excluded_columns: tuple[str, ...]
    label_mapping: dict[str, int]
    normalization: str
    imputation: str

    def __post_init__(self) -> None:
        if self.task_type not in {"binary_classification", "multiclass_classification"}:
            raise ValueError(f"Unsupported task_type for {self.id}: {self.task_type}")
        if set(self.files) != {"train", "validation", "test"}:
            raise ValueError("Dataset files must define train, validation, and test")
        features = set(self.feature_columns)
        if self.target_column in features or features.intersection(self.excluded_columns):
            raise ValueError("Target and excluded columns cannot be configured as features")
        if not features.issuperset(self.categorical_columns):
            raise ValueError("Categorical columns must be present in the explicit feature list")


@dataclass(frozen=True)
class Architecture:
    id: str
    hidden_widths: tuple[int, ...]


@dataclass(frozen=True)
class FitSettings:
    learning_rate: float
    max_epochs: int
    early_stopping_patience: int


@dataclass(frozen=True)
class Training(FitSettings):
    architectures: tuple[Architecture, ...]
    activation: str
    batch_size: int
    random_seed: int


@dataclass(frozen=True)
class Pruning(FitSettings):
    score_lambda: float
    candidate_ratios: tuple[float, ...]


@dataclass(frozen=True)
class Numerical:
    id: str
    weight_min_exponent: int
    weight_max_exponent: int
    weight_zero_threshold: float
    weight_storage_bytes: int
    input_bits: int
    hidden_activation_bits: int
    initial_accumulator_bits: int
    bias_bits: int
    rounding: str
    saturation: bool


@dataclass(frozen=True)
class Target:
    tile_input_capacity: int
    tile_output_capacity: int
    max_computational_tiles: int
    max_parameter_bytes: int
    max_intermediate_bytes: int
    arithmetic_reuse_factor: int
    clock_mhz: int
    max_latency_cycles: int
    required_initiation_interval_cycles: int
    timing_model_resolved: bool
    operation_latency_cycles: dict[str, int]


@dataclass(frozen=True)
class Selection:
    accuracy_tolerance_pp: float
    executor_agreement_tolerance: float


@dataclass(frozen=True)
class Runtime:
    verbosity: int
    parquet_batch_rows: int


@dataclass(frozen=True)
class TaskConfig:
    paths: Paths
    dataset: Dataset
    training: Training
    pruning: Pruning
    numerical: Numerical
    qat: FitSettings
    target: Target
    selection: Selection
    runtime: Runtime
    run_id: str


@dataclass(frozen=True)
class Config:
    mode: str
    tasks: tuple[TaskConfig, ...]


# Dataset profiles may override these sections of defaults.yaml.
SHARED_SECTIONS = {
    "paths", "preprocess", "training", "pruning", "qat", "numerical", "selection", "output", "runtime",
}


def _read_yaml(path: Path, allowed: set[str]) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    unknown = raw.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown or misplaced key(s) in {path}: {sorted(unknown)}")
    return raw


def load_config(path: Path = DEFAULTS_PATH) -> Config:
    defaults = _read_yaml(path, SHARED_SECTIONS | {"mode", "datasets", "target_profile"})
    mode = str(defaults.pop("mode", "run")).lower()
    if mode not in {"run", "list", "inspect"}:
        raise ValueError("mode must be run, list, or inspect")
    names = defaults.pop("datasets", None)
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise ValueError("defaults.datasets must be a non-empty list of unique dataset profile names")
    target_path = _resolve(defaults.pop("target_profile", "config/target.yaml"))
    try:
        target = Target(**_read_yaml(target_path, {"target"})["target"])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid target profile {target_path}: {exc}") from exc

    tasks = []
    for name in names:
        profile = _read_yaml(ROOT / "config" / "datasets" / f"{name}.yaml", SHARED_SECTIONS | {"dataset"})
        try:
            settings = {
                key: {**defaults.get(key, {}), **profile.get(key, {})}
                for key in SHARED_SECTIONS
            }
            tasks.append(_parse_task(settings, profile["dataset"], target))
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Invalid configuration for {name!r}: {exc}") from exc
    return Config(mode, tuple(tasks))


def _parse_task(raw: dict[str, Any], dataset: dict[str, Any], target: Target) -> TaskConfig:
    # Dataclass constructors check required fields and reject unknown keys.
    for key in ("feature_columns", "categorical_columns", "excluded_columns"):
        dataset[key] = tuple(dataset[key])
    dataset["label_mapping"] = {str(k): int(v) for k, v in dataset["label_mapping"].items()}
    preprocess = raw["preprocess"]
    if set(preprocess) != {"normalization", "imputation"}:
        raise ValueError("preprocess requires normalization and imputation")
    training = raw["training"]
    architectures = []
    for item in training["architectures"]:
        if set(item) != {"id", "hidden_widths"}:
            raise ValueError("Each architecture must contain only id and hidden_widths")
        architectures.append(Architecture(str(item["id"]), tuple(map(int, item["hidden_widths"]))))
    training["architectures"] = tuple(architectures)
    pruning = raw["pruning"]
    pruning["candidate_ratios"] = tuple(map(float, pruning["candidate_ratios"]))
    for phase in (training, pruning, raw["qat"]):
        phase["learning_rate"] = float(phase["learning_rate"])
    if raw["output"].keys() - {"run_id"}:
        raise ValueError("Only run_id may be set in output")
    task = TaskConfig(
        paths=Paths(**{key: _resolve(value) for key, value in raw["paths"].items()}),
        dataset=Dataset(**dataset, **preprocess),
        training=Training(**training),
        pruning=Pruning(**pruning),
        numerical=Numerical(**raw["numerical"]),
        qat=FitSettings(**raw["qat"]),
        target=target,
        selection=Selection(**raw["selection"]),
        runtime=Runtime(**raw["runtime"]),
        run_id=str(raw["output"].get("run_id") or _new_run_id()),
    )
    _validate(task)
    return task


def _validate(config: TaskConfig) -> None:
    architectures = config.training.architectures
    if not architectures or len({item.id for item in architectures}) != len(architectures):
        raise ValueError("Architectures require unique identifiers")
    if any(not item.hidden_widths or min(item.hidden_widths) < 1 for item in architectures):
        raise ValueError("Hidden dimensions must be positive")
    if config.training.activation != "relu":
        raise ValueError("Only ReLU hidden layers are supported")
    if not config.pruning.candidate_ratios or any(not 0 < ratio < 1 for ratio in config.pruning.candidate_ratios):
        raise ValueError("Pruning ratios must be in (0,1)")
    if not 0 <= config.pruning.score_lambda <= 1:
        raise ValueError("Pruning score_lambda must be in [0,1]")
    for phase in (config.training, config.pruning, config.qat):
        if min(phase.learning_rate, phase.max_epochs, phase.early_stopping_patience) <= 0:
            raise ValueError("Learning rate, epochs and patience must be positive")
    positive = (
        config.training.batch_size, config.runtime.parquet_batch_rows,
        config.target.tile_input_capacity, config.target.tile_output_capacity, config.target.max_computational_tiles,
        config.target.max_parameter_bytes, config.target.max_intermediate_bytes, config.target.arithmetic_reuse_factor,
        config.target.clock_mhz, config.target.max_latency_cycles, config.target.required_initiation_interval_cycles,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("Batch sizes and target capacities must be positive")
    numerical = config.numerical
    if numerical.weight_min_exponent > numerical.weight_max_exponent or numerical.weight_zero_threshold <= 0:
        raise ValueError("Invalid exponent bounds or zero threshold")
    if (numerical.weight_storage_bytes != 1 or numerical.input_bits != 16
            or numerical.hidden_activation_bits != 16 or numerical.initial_accumulator_bits < 2
            or numerical.bias_bits < 2):
        raise ValueError("Unsupported numerical dimensions")
    if numerical.rounding != "nearest_even" or not numerical.saturation:
        raise ValueError("Supported numerical policy is nearest-even rounding with saturation")
    if config.selection.accuracy_tolerance_pp < 0 or config.selection.executor_agreement_tolerance < 0:
        raise ValueError("Selection tolerances cannot be negative")
    required_ops = {"product", "partial_sum_reduction", "bias_add", "requantization", "relu", "output_register"}
    if set(config.target.operation_latency_cycles) != required_ops or any(value < 0 for value in config.target.operation_latency_cycles.values()):
        raise ValueError("Target operation_latency_cycles is incomplete or invalid")
    if not config.run_id or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for character in config.run_id):
        raise ValueError("output.run_id may contain only letters, digits, hyphens, and underscores")


def _resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _new_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{secrets.token_hex(2)}"


def serialized_config(config: TaskConfig) -> dict[str, Any]:
    return json.loads(json.dumps(asdict(config), default=str))
