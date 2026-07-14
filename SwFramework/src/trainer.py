from __future__ import annotations

from config import AppConfig
from dataset_loader import load_dataset_pickle
from metrics import accuracy_score, print_classification_summary
from model import build_mlp
from model_manifest import export_keras_model_manifest
from preprocessing import prepare_features_and_labels


def train_mlp(config: AppConfig) -> None:
    train_df, test_df, path = load_dataset_pickle(config.paths.dataset_root, config.dataset)
    x_train, x_test, y_train, y_test, feature_cols, class_names = prepare_features_and_labels(
        train_df,
        test_df,
        config.dataset,
    )

    print(f"Reading: {path}")
    print("\nTraining setup")
    print(f"  train samples: {x_train.shape[0]}")
    print(f"  test samples: {x_test.shape[0]}")
    print(f"  features: {x_train.shape[1]}")
    print(f"  classes: {len(class_names)} -> {class_names}")
    print(f"  epochs: {config.training.epochs}")
    print(f"  batch size: {config.training.batch_size}")

    model = build_mlp(
        input_dim=x_train.shape[1],
        num_classes=len(class_names),
        training=config.training,
    )
    model.fit(
        x_train,
        y_train,
        epochs=config.training.epochs,
        batch_size=config.training.batch_size,
        validation_split=config.training.validation_split,
        verbose=2,
    )

    y_pred = model.predict(x_test, verbose=0).argmax(axis=1)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {accuracy:.4f}")
    print_classification_summary(y_test, y_pred, class_names)

    config.paths.model_dir.mkdir(parents=True, exist_ok=True)
    from model_manifest import default_model_path

    model_path = default_model_path(config)
    model.save(model_path)
    print(f"Saved model: {model_path}")
    export_keras_model_manifest(
        config,
        model=model,
        model_path=model_path,
        feature_columns=feature_cols,
        class_names=class_names,
    )
    print(f"Feature columns used ({len(feature_cols)}): {feature_cols}")
