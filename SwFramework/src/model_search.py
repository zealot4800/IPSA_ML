from __future__ import annotations

from dataclasses import replace

from config import AppConfig, HiddenLayerConfig
from dataset_loader import load_dataset_pickle
from metrics import accuracy_score
from model import build_mlp
from model_manifest import default_model_path, export_keras_model_manifest
from preprocessing import prepare_features_and_labels


def count_dense_parameters(input_dim: int, hidden_layers: tuple[int, ...], num_classes: int) -> int:
    total = 0
    prev = input_dim
    for units in hidden_layers:
        total += (prev * units) + units
        prev = units
    total += (prev * num_classes) + num_classes
    return total


def make_candidate_config(config: AppConfig, hidden_layers: tuple[int, ...]) -> AppConfig:
    candidate_layers = tuple(
        HiddenLayerConfig(units=units, activation="relu", dropout=0.0)
        for units in hidden_layers
    )
    suffix = "hw_auto_" + ("softmax" if not hidden_layers else "x".join(str(v) for v in hidden_layers))
    return replace(
        config,
        dataset=replace(config.dataset, model_suffix=suffix),
        training=replace(config.training, hidden_layers=candidate_layers),
    )


def search_hardware_model(config: AppConfig) -> None:
    train_df, test_df, path = load_dataset_pickle(config.paths.dataset_root, config.dataset)
    x_train, x_test, y_train, y_test, feature_cols, class_names = prepare_features_and_labels(
        train_df,
        test_df,
        config.dataset,
    )

    if x_train.shape[1] != 4:
        raise ValueError(
            "The current combined router hardware ingress copies exactly four 16-bit features. "
            f"Configured feature count is {x_train.shape[1]}: {feature_cols}"
        )

    print(f"Reading: {path}")
    print("\nHardware-aware model search")
    print(f"  features: {feature_cols}")
    print(f"  classes: {len(class_names)} -> {class_names}")
    print(f"  epochs per candidate: {config.training.epochs}")
    print(f"  min accuracy target: {config.search.min_accuracy:.4f}")

    best = None
    results = []
    for candidate in config.search.candidates:
        candidate_config = make_candidate_config(config, candidate)
        params = count_dense_parameters(x_train.shape[1], candidate, len(class_names))
        print(f"\nCandidate hidden_layers={candidate or 'none'} params={params}")

        model = build_mlp(
            input_dim=x_train.shape[1],
            num_classes=len(class_names),
            training=candidate_config.training,
        )
        model.fit(
            x_train,
            y_train,
            epochs=candidate_config.training.epochs,
            batch_size=candidate_config.training.batch_size,
            validation_split=candidate_config.training.validation_split,
            verbose=0,
        )
        y_pred = model.predict(x_test, verbose=0).argmax(axis=1)
        accuracy = accuracy_score(y_test, y_pred)
        result = {
            "hidden_layers": candidate,
            "params": params,
            "accuracy": accuracy,
            "model": model,
            "config": candidate_config,
        }
        results.append(result)
        print(f"  accuracy={accuracy:.4f}")

        if accuracy >= config.search.min_accuracy:
            if best is None or accuracy > best["accuracy"] + 0.002 or (
                abs(accuracy - best["accuracy"]) <= 0.002 and params < best["params"]
            ):
                best = result

    if best is None:
        best = max(results, key=lambda item: (item["accuracy"], -item["params"]))
        print("\nNo candidate reached the target accuracy; selecting highest accuracy candidate.")

    print("\nSelected hardware model")
    print(f"  hidden_layers: {best['hidden_layers'] or 'none'}")
    print(f"  params: {best['params']}")
    print(f"  accuracy: {best['accuracy']:.4f}")

    selected_config = best["config"]
    selected_config.paths.model_dir.mkdir(parents=True, exist_ok=True)
    model_path = default_model_path(selected_config)
    best["model"].save(model_path)
    print(f"Saved model: {model_path}")
    export_keras_model_manifest(
        selected_config,
        model=best["model"],
        model_path=model_path,
        feature_columns=feature_cols,
        class_names=class_names,
    )
