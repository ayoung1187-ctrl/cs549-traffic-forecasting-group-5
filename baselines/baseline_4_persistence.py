import sys
from pathlib import Path

import numpy as np

# Add the repository root to Python's import path.

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from starter_code.load_data import load_split
from starter_code.evaluate_validation import evaluate_predictions
from starter_code.create_submission import build_submission
from starter_code.per_sensor_mae import per_sensor_mae


def predict_persistence(X, forecast_horizon=12):
    # Get the number of samples and sensors.
    num_samples, _, num_sensors = X.shape

    # Store the most recent available reading for each sensor.
    last_values = np.full(
        (num_samples, num_sensors),
        np.nan, 
        dtype=np.float32
    )


    # Find the latest non-missing reading in each input window.
    for t in reversed(range(X.shape[1])):
        current_values = X[:, t, :]
        missing = np.isnan(last_values)

        last_values[missing & ~np.isnan(current_values)] = (
            current_values[missing & ~np.isnan(current_values)]
        )

    # Replace any values values that were missing across the entire input window with zero.
    last_values = np.nan_to_num(last_values, nan=0.0)

    # Repeat the last observed value for every future time step.
    predictions = np.repeat(
        last_values[:, np.newaxis, :],
        forecast_horizon,
        axis=1
    )

    return predictions


def main():
    print("Baseline: Persistence\n")

    # Load the validation data.
    val = load_split("validation")

    # Predict the next 12 readings using the last observed value.
    val_pred = predict_persistence(val["X"])

    # Evaluate the validation predictions.
    print("Validation performance:")
    evaluate_predictions(val_pred)

    # Load the test data.
    test = load_split("test_features")

    # Generate predictions for the test data.
    test_pred = predict_persistence(test["X"])

    # Calculate MAE per sensor
    mae = per_sensor_mae(val_pred, val["Y"], val["valid_mask"])
    worst = np.nanargmax(mae)
    print(f"Highest validation MAE: sensor index {worst}, {mae[worst]:3f} mph")

    # Create the submission CSV file.
    build_submission(
        test_pred,
        out_path="baseline_persistence_submission.csv"
    )


if __name__ == "__main__":
    main()