from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULTS_PATH = ROOT / "config" / "defaults.yaml"


@dataclass(frozen=True)
class Paths:
    dataset_root: Path
    output_root: Path
    primitive_catalogue: Path


@dataclass(frozen=True)
class Split:
    train: float
    validation: float
    test: float
    group_column: str | None
    temporal_column: str | None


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
    split: Split


@dataclass(frozen=True)
class Architecture:
    id: str
    hidden_widths: tuple[int, ...]


@dataclass(frozen=True)
class Training:
    architectures: tuple[Architecture, ...]
    activation: str
    dropout: float
    learning_rate: float
    batch_size: int
    max_epochs: int
    early_stopping_patience: int
    random_seed: int


@dataclass(frozen=True)
class Pruning:
    score_lambda: float
    candidate_ratios: tuple[float, ...]
    learning_rate: float
    max_epochs: int
    early_stopping_patience: int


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
class QAT:
    learning_rate: float
    max_epochs: int
    early_stopping_patience: int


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
    accuracy_tolerance: float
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
    qat: QAT
    target: Target
    selection: Selection
    runtime: Runtime
    run_id: str
    resolved: dict[str, Any]


@dataclass(frozen=True)
class Config:
    mode: str
    tasks: tuple[TaskConfig, ...]


ALLOWED: dict[str, Any] = {
    "mode": None, "datasets": None, "target_profile": None,
    "paths": {"dataset_root": None, "output_root": None, "primitive_catalogue": None},
    "split": {"train": None, "validation": None, "test": None, "group_column": None, "temporal_column": None},
    "preprocess": {"normalization": None, "imputation": None},
    "dataset": {
        "id": None, "name": None, "task": None, "directory": None, "files": None,
        "target_column": None, "task_type": None, "feature_columns": None,
        "categorical_columns": None, "excluded_columns": None, "label_mapping": None,
    },
    "training": {
        "architectures": None, "activation": None, "dropout": None, "learning_rate": None,
        "batch_size": None, "max_epochs": None, "early_stopping_patience": None, "random_seed": None,
    },
    "pruning": {"score_lambda": None, "candidate_ratios": None, "learning_rate": None, "max_epochs": None, "early_stopping_patience": None},
    "qat": {"learning_rate": None, "max_epochs": None, "early_stopping_patience": None},
    "numerical": {
        "id": None, "weight_min_exponent": None, "weight_max_exponent": None,
        "weight_zero_threshold": None, "weight_storage_bytes": None, "input_bits": None,
        "hidden_activation_bits": None, "initial_accumulator_bits": None, "bias_bits": None,
        "rounding": None, "saturation": None,
    },
    "target": {
        "tile_input_capacity": None, "tile_output_capacity": None, "max_computational_tiles": None,
        "max_parameter_bytes": None, "max_intermediate_bytes": None, "arithmetic_reuse_factor": None,
        "clock_mhz": None, "max_latency_cycles": None, "required_initiation_interval_cycles": None,
        "timing_model_resolved": None, "operation_latency_cycles": None,
    },
    "selection": {"accuracy_tolerance_pp": None, "executor_agreement_tolerance": None},
    "output": {"run_id": None},
    "runtime": {"verbosity": None, "parquet_batch_rows": None},
}


def load_config(path: Path = DEFAULTS_PATH) -> Config:
    yaml = _yaml_module()
    defaults = _read_yaml(yaml, path)
    defaults_schema = {key: value for key, value in ALLOWED.items() if key not in {"dataset", "target"}}
    _reject_unknown(defaults, defaults_schema, "defaults")
    dataset_names = defaults.get("datasets")
    if not isinstance(dataset_names, list) or not dataset_names or len(set(dataset_names)) != len(dataset_names):
        raise ValueError("defaults.datasets must be a non-empty list of unique dataset profile names")
    target_path = _resolve(defaults.get("target_profile", "config/target.yaml"))
    target = _read_yaml(yaml, target_path)
    _reject_unknown(target, {"target": ALLOWED["target"]}, "target profile")
    tasks = []
    for name in dataset_names:
        dataset_path = ROOT / "config" / "datasets" / f"{name}.yaml"
        override = _read_yaml(yaml, dataset_path)
        override_schema = {
            key: ALLOWED[key] for key in (
                "dataset", "paths", "split", "preprocess", "training", "pruning", "qat",
                "numerical", "selection", "output", "runtime",
            )
        }
        _reject_unknown(override, override_schema, f"dataset profile {name!r}")
        merged = _merge(defaults, override)
        merged = _merge(merged, target)
        merged.pop("mode", None)
        merged.pop("datasets", None)
        merged.pop("target_profile", None)
        tasks.append(_parse_task(merged))
    mode = str(defaults.get("mode", "run")).lower()
    if mode not in {"run", "list", "inspect"}:
        raise ValueError("mode must be run, list, or inspect")
    return Config(mode, tuple(tasks))


def _parse_task(raw: dict[str, Any]) -> TaskConfig:
    required = {"paths", "split", "preprocess", "dataset", "training", "pruning", "qat", "numerical", "target", "selection", "output", "runtime"}
    missing = required.difference(raw)
    if missing:
        raise ValueError(f"Resolved configuration is missing sections: {sorted(missing)}")
    p, s, pre, d = raw["paths"], raw["split"], raw["preprocess"], raw["dataset"]
    split = Split(float(s["train"]), float(s["validation"]), float(s["test"]), s["group_column"], s["temporal_column"])
    if any(value <= 0 or value >= 1 for value in (split.train, split.validation, split.test)) or abs(split.train + split.validation + split.test - 1) > 1e-9:
        raise ValueError("Split proportions must be in (0,1) and sum to 1")
    dataset = Dataset(
        str(d["id"]), str(d["name"]), str(d["task"]), str(d["directory"]),
        {str(key): str(value) for key, value in d["files"].items()}, str(d["target_column"]), str(d["task_type"]),
        tuple(d["feature_columns"]), tuple(d["categorical_columns"]), tuple(d["excluded_columns"]),
        {str(key): int(value) for key, value in d["label_mapping"].items()},
        str(pre["normalization"]), str(pre["imputation"]), split,
    )
    if dataset.task_type not in {"binary_classification", "multiclass_classification"}:
        raise ValueError(f"Unsupported task_type for {dataset.id}: {dataset.task_type}")
    training_raw = raw["training"]
    for item in training_raw["architectures"]:
        if not isinstance(item, dict) or set(item) != {"id", "hidden_widths"}:
            raise ValueError("Each architecture must contain only id and hidden_widths")
    architectures = tuple(Architecture(str(item["id"]), tuple(int(width) for width in item["hidden_widths"])) for item in training_raw["architectures"])
    training = Training(
        architectures, str(training_raw["activation"]), float(training_raw["dropout"]), float(training_raw["learning_rate"]),
        int(training_raw["batch_size"]), int(training_raw["max_epochs"]), int(training_raw["early_stopping_patience"]), int(training_raw["random_seed"]),
    )
    pruning_raw = raw["pruning"]
    pruning = Pruning(float(pruning_raw["score_lambda"]), tuple(float(value) for value in pruning_raw["candidate_ratios"]), float(pruning_raw["learning_rate"]), int(pruning_raw["max_epochs"]), int(pruning_raw["early_stopping_patience"]))
    numerical = Numerical(**raw["numerical"])
    qat = QAT(**raw["qat"])
    target = Target(**raw["target"])
    tolerance_pp = float(raw["selection"]["accuracy_tolerance_pp"])
    selection = Selection(tolerance_pp, tolerance_pp / 100.0, float(raw["selection"]["executor_agreement_tolerance"]))
    runtime = Runtime(**raw["runtime"])
    run_id = str(raw["output"].get("run_id") or _new_run_id())
    paths = Paths(_resolve(p["dataset_root"]), _resolve(p["output_root"]), _resolve(p["primitive_catalogue"]))
    task = TaskConfig(paths, dataset, training, pruning, numerical, qat, target, selection, runtime, run_id, raw)
    _validate(task)
    return task


def _validate(config: TaskConfig) -> None:
    if not config.training.architectures or len({item.id for item in config.training.architectures}) != len(config.training.architectures):
        raise ValueError("Architectures require unique identifiers")
    if any(not item.hidden_widths or any(width < 1 for width in item.hidden_widths) for item in config.training.architectures):
        raise ValueError("Hidden dimensions must be positive")
    if config.training.activation != "relu" or config.training.dropout != 0:
        raise ValueError("Supported training policy is ReLU with zero dropout")
    if not config.pruning.candidate_ratios or any(not 0 < ratio < 1 for ratio in config.pruning.candidate_ratios):
        raise ValueError("Pruning ratios must be in (0,1)")
    if not 0 <= config.pruning.score_lambda <= 1:
        raise ValueError("Pruning score_lambda must be in [0,1]")
    positive = (
        config.training.learning_rate, config.training.batch_size, config.training.max_epochs,
        config.training.early_stopping_patience, config.pruning.learning_rate, config.pruning.max_epochs,
        config.pruning.early_stopping_patience, config.qat.learning_rate, config.qat.max_epochs,
        config.qat.early_stopping_patience, config.runtime.parquet_batch_rows,
        config.target.tile_input_capacity, config.target.tile_output_capacity, config.target.max_computational_tiles,
        config.target.max_parameter_bytes, config.target.max_intermediate_bytes, config.target.arithmetic_reuse_factor,
        config.target.clock_mhz, config.target.max_latency_cycles, config.target.required_initiation_interval_cycles,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("Rates, dimensions, epochs, patience, capacities, and units must be positive")
    numerical = config.numerical
    if numerical.weight_min_exponent > numerical.weight_max_exponent or numerical.weight_zero_threshold <= 0:
        raise ValueError("Invalid exponent bounds or zero threshold")
    if numerical.weight_storage_bytes != 1 or numerical.input_bits != 16 or numerical.hidden_activation_bits != 16 or numerical.initial_accumulator_bits < 2 or numerical.bias_bits < 2:
        raise ValueError("Unsupported numerical dimensions")
    if numerical.rounding != "nearest_even" or not numerical.saturation:
        raise ValueError("Supported numerical policy is nearest-even rounding with saturation")
    if config.selection.accuracy_tolerance_pp < 0 or config.selection.executor_agreement_tolerance < 0:
        raise ValueError("Selection tolerances cannot be negative")
    required_ops = {"product", "partial_sum_reduction", "bias_add", "requantization", "relu", "output_register"}
    if set(config.target.operation_latency_cycles) != required_ops or any(value < 0 for value in config.target.operation_latency_cycles.values()):
        raise ValueError("Target operation_latency_cycles is incomplete or invalid")
    if set(config.dataset.files) != {"train", "validation", "test"}:
        raise ValueError("Dataset files must define train, validation, and test")
    if config.dataset.target_column in config.dataset.feature_columns or set(config.dataset.feature_columns) & set(config.dataset.excluded_columns):
        raise ValueError("Target and excluded columns cannot be configured as features")
    if not set(config.dataset.categorical_columns).issubset(config.dataset.feature_columns):
        raise ValueError("Categorical columns must be present in the explicit feature list")
    if not config.run_id or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for character in config.run_id):
        raise ValueError("output.run_id may contain only letters, digits, hyphens, and underscores")


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _reject_unknown(raw: dict[str, Any], schema: dict[str, Any], context: str) -> None:
    unknown = set(raw).difference(schema)
    if unknown:
        raise ValueError(f"Unknown or misplaced key(s) in {context}: {sorted(unknown)}")
    for key, value in raw.items():
        nested = schema[key]
        if nested is not None and isinstance(value, dict):
            _reject_unknown(value, nested, f"{context}.{key}")


def _read_yaml(yaml: Any, path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    return value


def _yaml_module():
    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("PyYAML is required; install SwFramework/requirements.txt") from exc
    return yaml


def _resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _new_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{secrets.token_hex(2)}"


def serialized_config(config: TaskConfig) -> dict[str, Any]:
    result = json.loads(json.dumps(asdict(config), default=str))
    result.pop("resolved", None)
    return result
