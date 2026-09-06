from __future__ import annotations

from typing import Any

from model import require_tensorflow


def fit(model: Any, train_data: Any, validation_data: Any, maximum_epochs: int, patience: int, verbosity: int) -> None:
    tf = require_tensorflow()
    callback = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True, verbose=0
    )
    model.fit(
        train_data, validation_data=validation_data, epochs=maximum_epochs,
        callbacks=[callback], verbose=verbosity,
    )
