#!/usr/bin/env python3
"""Baseline 1: per-sensor linear regression.

For each of the 207 sensors independently, fits a linear regression that
maps the 12 history steps to the 12 future steps for that sensor.

Weights for each sensor are stored in a 13 x 12 matrix called theta. Row
0 holds the intercept and the following rows weight past readings. Column
k holds weight to predict step k + 1.

Training uses the normal equation theta = (X^T * X)^-1 * X^T * y 
with X being the training inputs and Y being future speeds. This 
finds weights that minimize the total squared error.

Run:
    python baselines/baseline_1_linear_regression.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numpy.linalg import inv # Matrix inverse for normal equation.

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from starter_code.preprocess import preprocess_data
from starter_code.evaluate_validation import evaluate_predictions 
from starter_code.create_submission import build_submission 
from starter_code.per_sensor_mae import per_sensor_mae

def add_bias(X: np.ndarray) -> np.ndarray:
    """Add column of 1s so intercept is learned like other weights."""
    return np.hstack([np.ones((X.shape[0], 1)), X])

def fit_per_sensor_models(X_train: np.ndarray, Y_train: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Fit one linear regression model per sensor using normal equation.

    X_train, Y_train: [num_samples, 12, num_sensors]. Returns
    theta[num_sensors, 13, 12] with one 13 x 12 matrix per sensor
    with row 0 as the intercept.

    Rows where the valid_mask[:, s] is false hold long missing data
    gaps for that sensor so they are excluded from the sensor's training set.
    """
    num_samples, history, num_sensors = X_train.shape
    horizon = Y_train.shape[1]
    theta = np.zeros((num_sensors, history + 1, horizon))
    for s in range(num_sensors):
        rows = valid_mask[:, s]
        X = add_bias(X_train[rows, :, s])
        y = Y_train[rows, :, s]
        theta[s] = np.dot(np.dot(inv(np.dot(X.T, X)), X.T), y)
    return theta


def predict_per_sensor(theta: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Predict next 12 speeds for every sensor using y_hat = X theta function.

    Preprocessed inputs return [num_samples, 12, num_sensors] in mph.
    preprocess-data() sets long data gaps to 0.
    """
    num_samples, history, num_sensors = X.shape
    horizon = theta.shape[2]
    preds = np.empty((num_samples, horizon, num_sensors), dtype=np.float32)
    for s in range(num_sensors):
        preds[:, :, s] = np.dot(add_bias(X[:, :, s]), theta[s])
    return preds


def main() -> None:
    print("Baseline 1: Per-sensor Linear Regression\n")

    # Load data and preprocess.
    train, val, test = preprocess_data()

    # Train models. Learn weights using normal equation and only use valid rows.
    theta = fit_per_sensor_models(train["X"], train["Y"], train["valid_mask"])
    print(f"Fitted {theta.shape[0]} independent linear regression models (one per sensor).")

    # Predict next 12 speeds adn check performance.
    val_pred = predict_per_sensor(theta, val["X"])
    print("\nValidation performance:")
    evaluate_predictions(val_pred)

    # Check mae for each sensor model and find worst performance.
    mae = per_sensor_mae(val_pred, val["Y"], val["valid_mask"])
    worst = np.nanargmax(mae)
    print(f"Highest validation MAE: sensor index {worst}, {mae[worst]:3f} mph.")

    # For testing.
    test_pred = predict_per_sensor(theta, test["X"])
    build_submission(test_pred, out_path="baseline_1_submission.csv")


if __name__ == "__main__":
    main()
