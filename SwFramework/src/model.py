from __future__ import annotations

from config import TrainingConfig


def build_mlp(input_dim: int, num_classes: int, training: TrainingConfig):
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:
        if exc.name == "tensorflow":
            message = (
                "TensorFlow is required for training. Install dependencies with "
                "`python3 -m pip install -r SwFramework/requirements.txt`, then run again."
            )
        else:
            message = (
                f"TensorFlow is installed but its internal dependency {exc.name!r} is missing. "
                "Repair the environment with `python3 -m pip uninstall -y tensorflow tensorflow-cpu keras protobuf` "
                "and then `python3 -m pip install -r SwFramework/requirements.txt`."
            )
        raise ModuleNotFoundError(message) from exc

    tf.random.set_seed(training.random_seed)

    model_layers = [tf.keras.layers.Input(shape=(input_dim,))]
    for layer_config in training.hidden_layers:
        model_layers.append(
            tf.keras.layers.Dense(layer_config.units, activation=layer_config.activation)
        )
        if layer_config.dropout > 0:
            model_layers.append(tf.keras.layers.Dropout(layer_config.dropout))
    model_layers.append(tf.keras.layers.Dense(num_classes, activation="softmax"))

    model = tf.keras.Sequential(model_layers)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
