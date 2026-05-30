from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import regression_metrics


@dataclass
class ModelResult:
    name: str
    prediction: float
    metrics: dict[str, float]
    y_test: pd.Series
    y_pred: pd.Series
    feature_importance: pd.DataFrame | None = None


def _split_index(length: int, test_fraction: float, min_train_size: int) -> int:
    test_size = max(5, int(length * test_fraction))
    split = length - test_size
    if split < min_train_size:
        raise ValueError(
            f"Not enough observations: need at least {min_train_size + test_size}, got {length}."
        )
    return split


def train_random_forest(
    training_frame: pd.DataFrame,
    latest_feature_frame: pd.DataFrame,
    feature_columns: list[str],
    test_fraction: float = 0.2,
    random_state: int = 42,
) -> ModelResult:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    split = _split_index(len(training_frame), test_fraction, min_train_size=40)
    train = training_frame.iloc[:split]
    test = training_frame.iloc[split:]

    x_train = train[feature_columns]
    y_train = train["Target"]
    x_test = test[feature_columns]
    y_test = test["Target"]

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=300,
                    max_depth=8,
                    min_samples_leaf=3,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    latest_prediction = float(pipeline.predict(latest_feature_frame[feature_columns].tail(1))[0])

    importances = pipeline.named_steps["model"].feature_importances_
    importance_frame = pd.DataFrame(
        {"feature": feature_columns, "importance": importances}
    ).sort_values("importance", ascending=False)

    return ModelResult(
        name="Random Forest",
        prediction=latest_prediction,
        metrics=regression_metrics(y_test, predictions),
        y_test=pd.Series(y_test.to_numpy(), index=test["DateTime"], name="actual"),
        y_pred=pd.Series(predictions, index=test["DateTime"], name="prediction"),
        feature_importance=importance_frame,
    )


def train_lstm(
    training_frame: pd.DataFrame,
    latest_feature_frame: pd.DataFrame,
    feature_columns: list[str],
    window: int = 20,
    epochs: int = 30,
    batch_size: int = 16,
    test_fraction: float = 0.2,
    random_state: int = 42,
) -> ModelResult:
    try:
        import tensorflow as tf
        from tensorflow.keras import Sequential
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is not installed. Install requirements.txt to enable the LSTM model."
        ) from exc

    from sklearn.preprocessing import MinMaxScaler

    if len(latest_feature_frame) < window:
        raise ValueError(f"LSTM needs at least {window} recent observations for prediction.")

    np.random.seed(random_state)
    tf.random.set_seed(random_state)

    split = _split_index(len(training_frame), test_fraction, min_train_size=window + 25)

    x_values = training_frame[feature_columns].astype(float).to_numpy()
    y_values = training_frame[["Target"]].astype(float).to_numpy()

    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()
    feature_scaler.fit(x_values[:split])
    target_scaler.fit(y_values[:split])

    x_scaled = feature_scaler.transform(x_values)
    y_scaled = target_scaler.transform(y_values)

    def make_sequences(start: int, end: int):
        xs, ys, indexes = [], [], []
        for i in range(start + window, end):
            xs.append(x_scaled[i - window : i])
            ys.append(y_scaled[i])
            indexes.append(training_frame.loc[i, "DateTime"])
        return np.asarray(xs), np.asarray(ys), indexes

    x_train, y_train, _ = make_sequences(0, split)
    x_test, y_test_scaled, test_index = make_sequences(max(0, split - window), len(training_frame))

    if len(x_train) < 10 or len(x_test) < 2:
        raise ValueError("Not enough sequence samples for LSTM training and testing.")

    model = Sequential(
        [
            Input(shape=(window, len(feature_columns))),
            LSTM(50, return_sequences=True),
            Dropout(0.2),
            LSTM(50),
            Dropout(0.2),
            Dense(25, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mean_squared_error")

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
    )
    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.15,
        shuffle=False,
        verbose=0,
        callbacks=[early_stopping],
    )

    test_pred_scaled = model.predict(x_test, verbose=0)
    y_test = target_scaler.inverse_transform(y_test_scaled).ravel()
    y_pred = target_scaler.inverse_transform(test_pred_scaled).ravel()

    latest_window = latest_feature_frame[feature_columns].tail(window).astype(float).to_numpy()
    latest_window_scaled = feature_scaler.transform(latest_window).reshape(1, window, len(feature_columns))
    latest_prediction_scaled = model.predict(latest_window_scaled, verbose=0)
    latest_prediction = float(target_scaler.inverse_transform(latest_prediction_scaled)[0, 0])

    return ModelResult(
        name="LSTM",
        prediction=latest_prediction,
        metrics=regression_metrics(y_test, y_pred),
        y_test=pd.Series(y_test, index=pd.to_datetime(test_index), name="actual"),
        y_pred=pd.Series(y_pred, index=pd.to_datetime(test_index), name="prediction"),
        feature_importance=None,
    )
