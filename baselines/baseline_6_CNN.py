#!/usr/bin/env python
# coding: utf-8

# In[1]:


# To be exported as .py
"""Baseline 6: per-sensor CNN.

Summarize what your model does and how it works

References for implementation:
    https://tinyurl.com/275t7w6w, GeeksForGeeks, Building a Convolutional Neural Network using PyTorch
    https://tinyurl.com/y3tj3m66, DigitalOcean, Writing CNNs from Scratch in PyTorch
    https://tinyurl.com/ycxkdcjx, DataMListic, Convolutional Neural Networks (CNNs) - Explained
    Assignment 4 of this course
    Parts of this code also follow the form of baseline_1_linear_regression.py

Run:
    python baselines/baseline_6_CNN.py
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
#sys.path.insert(0, str(Path.cwd().resolve().parent)) # For Jupyter Notebook

from starter_code.preprocess import preprocess_data
from starter_code.evaluate_validation import evaluate_predictions
from starter_code.create_submission import build_submission
from starter_code.per_sensor_mae import per_sensor_mae

class ConvNetModel(nn.Module):
    def __init__(self):
        super(ConvNetModel, self).__init__()

        # First convolutional layer
        self.conv1 = nn.Conv1d(1, 16, 4) # -> [2053, 16, 9]

        # Second convolutional layer
        #self.conv2 = nn.Conv1d(16, 8, 4)

        # Combine everything into the proper output
        #self.fc = nn.Linear(48, 12) # 8 * 6 = 48, 12 desired output classes
        self.fc = nn.Linear(144, 12)

    def forward(self, x):
        # Perform convolution then use ReLU to introduce nonlinearity
        x = F.relu(self.conv1(x))
        #x = F.relu(self.conv2(x))

        # Flatten for fc
        x = torch.flatten(x, start_dim = 1)

        # Call fully-connected layer with sigmoid to ensure that the prediction range stays between 0 and 100 mph
        x = torch.sigmoid(self.fc(x)) * 100

        return x

def fit_per_sensor_models(x, y, valid_mask, loss_fn, learning_rate,
                          num_sensors, epochs, batch_size): # x, y: [20549, 12, 207], mask: [20549, 207]
    """Summarize what this function does and how it works"""
    # Create an empty list to hold models
    models = []

    for sensor in range(num_sensors):
        # Create new model
        model = ConvNetModel()
        # Create new optimizer
        optimizer = torch.optim.Adam(model.parameters(), lr = learning_rate)

        # Retreive only valid data, outputs shape [num_samples, 12]
        mask = valid_mask[:, sensor]
        x_valid = x[mask, :, sensor]
        y_valid = y[mask, :, sensor]

        for epoch in range(epochs):
            # Shuffle to prevent overfitting
            perm = torch.randperm(x_valid.shape[0])
            x_epoch, y_epoch = x_valid[perm], y_valid[perm]

            # Split the data up for batching, each batch has shape [batch_size, 12]
            x_epoch = torch.split(x_valid, batch_size)
            y_epoch = torch.split(y_valid, batch_size)
            for i in range(len(x_epoch)):
                # Compute prediction and loss
                pred = model.forward(x_epoch[i].unsqueeze(1))
                loss = loss_fn(pred, y_epoch[i])

                # Backpropagation
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # Add this model to the overall model list
        models.append(model)
        print(f"{sensor + 1}/{num_sensors} sensors complete")

    return models

# Make sure torch won't compute gradients for testing for efficiency
@torch.no_grad()
def predict_per_sensor(x, valid_mask, models, num_sensors, num_samples, batch_size):
    # Define an empty prediction array, since evaluaition requires a specific format
    pred = np.empty((num_samples, 12, num_sensors))

    for sensor in range(num_sensors):
        models[sensor].eval()

        # Split the data up for batching, each batch has shape [batch_size, 12]
        x_sensor = x[:, :, sensor]
        x_sensor = torch.split(x_sensor, batch_size)

        for i in range(len(x_sensor)):
            prediction = models[sensor].forward(x_sensor[i].unsqueeze(1))

            pred[i * batch_size : (i + 1) * batch_size, :, sensor] = prediction.numpy()

    return pred

# Train, val, and test are all dicts. Train: X, Y, sample_id, sensor_ids, timestamps, valid_mask. Validation is the same but X has 428 samples.
# Test has 713 samples and no Y.

# Dims for train:
#   X and Y: arrays of shape (20549 samples, 12 time readings, 207 sensors) and dtype = float 32
#   sample_id: array of shape (20549 samples, )
#   sensor_ids:
#   timestamps: array of shape (20549, ) and dtype = datetime64
#   valid_mask: array of shape (20549, 207) and dtype = bool
def main():
    print("Baseline 6: CNN\n")

    # Define hyperparameters
    epochs = 20
    learning_rate = 0.005

    # Define loss function to be MAE
    loss_fn = nn.L1Loss()

    # Load in pre-processed data, calculate the number of sensors and samples, and define batch size
    train, val, test = preprocess_data()

    num_sensors = train["X"].shape[2] # Returns 207
    num_samples = len(train["X"]) # Returns 20549

    batch_size = 250

    ### TRAINING ###
    models = fit_per_sensor_models(torch.as_tensor(train["X"]), torch.as_tensor(train["Y"]), train["valid_mask"],
                                   loss_fn, learning_rate, num_sensors, epochs, batch_size)

    print(f"Fitted {num_sensors} independent CNN models (one per sensor).")

    ### VALIDATION ###
    num_samples = len(val["X"])

    avg_predict_time = 0
    timer_start = time.perf_counter()

    val_pred = predict_per_sensor(torch.as_tensor(val["X"]), val["valid_mask"],
                                  models, num_sensors, num_samples, batch_size)

    timer_end = time.perf_counter()
    avg_predict_time += (timer_end - timer_start) / (num_samples * num_sensors)

    print(f"Average Time For Each Sensor to Predict: {avg_predict_time}")

    # See if evaluate pred requires the mask to not be used
    print("\nValidation performance:")
    evaluate_predictions(val_pred)

    mae = per_sensor_mae(val_pred, val["Y"], val["valid_mask"])
    worst = np.nanargmax(mae)
    print(f"Highest validation MAE: sensor index {worst}, {mae[worst]:3f} mph")

    ### TESTING ###
    num_samples = len(test["X"])

    test_pred = predict_per_sensor(torch.as_tensor(test["X"]), test["valid_mask"],
                                   models, num_sensors, num_samples, batch_size)

    build_submission(test_pred, out_path="baseline_6_submission.csv")

if __name__ == "__main__":
    main()


# In[ ]:




