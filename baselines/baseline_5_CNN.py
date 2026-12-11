#!/usr/bin/env python
# coding: utf-8

# In[1]:


#!/usr/bin/env python
# coding: utf-8

# In[1]:


"""Baseline 5: per-sensor CNN.

This implementation of CNN starts by initializing and then loading in pre-processed data. The model is then trained and tested against twice, once being with the validation data and the other being with the test data. This CNN utilizes a single convolutional layer and a sigmoid function at the end of it's forward process to ensure that all predictions are within a reasonable range. It also uses L1Loss (MAE) as its loss function and Adam as its optimizer.

References for implementation:
    https://tinyurl.com/275t7w6w, GeeksForGeeks, Building a Convolutional Neural Network using PyTorch
    https://tinyurl.com/y3tj3m66, DigitalOcean, Writing CNNs from Scratch in PyTorch
    https://tinyurl.com/ycxkdcjx, DataMListic, Convolutional Neural Networks (CNNs) - Explained
    Assignment 4 of this course
    Parts of this code also follow the form of baseline_1_linear_regression.py

Run:
    python baselines/baseline_5_CNN.py
"""


"""
    ----- SETUP & DATASET LOADING -----
"""


import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

import time # Time was included as a possible metric for inference runtime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
#sys.path.insert(0, str(Path.cwd().resolve().parent)) # For Jupyter Notebook

from starter_code.preprocess import preprocess_data
from starter_code.evaluate_validation import evaluate_predictions
from starter_code.create_submission import build_submission
from starter_code.per_sensor_mae import per_sensor_mae


"""
    ----- CNN IMPLEMENTATION -----
"""


class ConvNetModel(nn.Module):
    """Class function __init__():
            Defines the architecture of this CNN, including how many convolutional layers are used and their dimensionality."""
    def __init__(self):
        super(ConvNetModel, self).__init__()

        # First convolutional layer
        self.conv1 = nn.Conv1d(1, 16, 4)

        # Combine everything into the proper output
        self.fc = nn.Linear(144, 12)

    """Class function forward():
            Params:
                x -> Sample data of shape (batch_size, 1, time_step) of type tensor, where 1 respresents the number of input channels.
            Returns:
                x -> Prediction of shape (batch_size, 12) of type tensor.

            Performs convolution from __init__ and then ReLU to introduce nonlinearity. The returned tensor is then flattened and fc() is called to combine
            everything together into 12-step predictions. Sigmoid() is called to ensure that the predictions stay within a reasonable range."""
    def forward(self, x):
        # Perform convolution then use ReLU to introduce nonlinearity
        x = F.relu(self.conv1(x))

        # Flatten for fc
        x = torch.flatten(x, start_dim = 1)

        # Call fully-connected layer with sigmoid to ensure that the prediction range stays between 0 and 100 mph
        x = torch.sigmoid(self.fc(x)) * 100

        return x


"""Global function fit_per_sensor_models():
        Params:
            x -> Sample data of shape (samples, time_steps, sensors) and type tensor.
            y -> Label data of shape (samples, time_steps, sensors) and type tensor.
            valid_mask -> Bool array of shape (samples, sensors).
            ...
        Returns:
            models -> A list containing a number of models equal to the number of sensors (207), each model fitted to a different sensor's data

        For each sensor, a new CNN model is created and only valid samples are considered. Then, for each epoch data is shuffled and then split according to
        batch size. The code then iterates over the number of batches and trains the model using all samples within the batch (250). Finally, once the number
        of epochs has been reached, the model is appended to the models list, and the loop begins over again with a different sensor."""
def fit_per_sensor_models(x, y, valid_mask, loss_fn, learning_rate,
                          num_sensors, epochs, batch_size):
    # Create an empty list to hold models
    models = []

    for sensor in range(num_sensors):
        # Create new model
        model = ConvNetModel()
        # Create new optimizer
        optimizer = torch.optim.Adam(model.parameters(), lr = learning_rate)

        # Retreive only valid data for this sensor -> reduces shape to (num_samples, 12)
        mask = valid_mask[:, sensor]
        x_valid = x[mask, :, sensor]
        y_valid = y[mask, :, sensor]

        for epoch in range(epochs):
            # Shuffle data to introduce variability in training data
            perm = torch.randperm(x_valid.shape[0])
            x_epoch, y_epoch = x_valid[perm], y_valid[perm]

            # Split the data up for batching -> each batch has shape (batch_size, 12)
            x_epoch = torch.split(x_epoch, batch_size)
            y_epoch = torch.split(y_epoch, batch_size)

            loss_list = [] # For debugging
            for i in range(len(x_epoch)):
                # Compute prediction and loss
                pred = model(x_epoch[i].unsqueeze(1)) # (batch_size, time_steps) -> (batch_size, 1, time_steps)
                loss = loss_fn(pred, y_epoch[i])
                loss_list.append(loss.item())

                # Backpropagation
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            MAE = np.mean(np.asarray(loss_list))

            print(f"Average loss for epoch {epoch}: {MAE}", flush = True)
            if (epoch == 0):
                best_MAE = MAE
            # Early stop for efficiency
            elif (abs(MAE - best_MAE) < 0.005):
                break
            elif (MAE < best_MAE):
                best_MAE = MAE

        # Add this model to the overall model list
        models.append(model)
        print(f"{sensor + 1}/{num_sensors} sensors complete")

    return models


"""Global function predict_per_sensor():
        Params:
            x -> Sample data of shape (samples, time_steps, sensors) and type tensor.
            models -> List of num_sensor (207) models, one for each sensor
            ...
        Returns:
            pred -> Array of predictions of shape (samples, time_steps, sensors).

        Firstly, no_grad() is established to ensure efficiency since no training is going to occur from this function. Then pred is initialized with a specific format for easier handling. Then, for each sensor, data is split based on batching and every model makes a prediction. This 12-step prediction is then saved into pred for its specific batch."""
@torch.no_grad()
def predict_per_sensor(x, models, num_sensors, num_samples, batch_size):
    # Define an empty prediction array
    pred = np.empty((num_samples, 12, num_sensors))

    for sensor in range(num_sensors):
        # Declare the NN to be in evaluation, not training
        models[sensor].eval()

        # Split the data up for batching
        x_sensor = x[:, :, sensor]
        x_sensor = torch.split(x_sensor, batch_size)

        for i in range(len(x_sensor)):
            prediction = models[sensor](x_sensor[i].unsqueeze(1))

            # From this batch to the next, for all time steps, and for this current sensor, put in predictions as an array
            pred[i * batch_size : (i + 1) * batch_size, :, sensor] = prediction.numpy()

    return pred


def main():
    print("Baseline 5: CNN\n")

    # Define hyperparameters, as well as the loss function
    epochs = 20
    learning_rate = 0.005
    loss_fn = nn.L1Loss() # MAE

    # Load in pre-processed data
    train, val, test = preprocess_data()

    num_sensors = train["X"].shape[2] # Returns 207
    num_samples = train["X"].shape[0] # Returns 20549

    batch_size = 32

    ### TRAINING ###
    models = fit_per_sensor_models(torch.as_tensor(train["X"]), torch.as_tensor(train["Y"]), train["valid_mask"],
                                   loss_fn, learning_rate, num_sensors, epochs, batch_size)

    print(f"Fitted {num_sensors} independent CNN models (one per sensor).")

    ### VALIDATION ###
    num_samples = len(val["X"])

    # Start recording inference time
    avg_predict_time = 0
    timer_start = time.perf_counter()

    val_pred = predict_per_sensor(torch.as_tensor(val["X"]), models, num_sensors, num_samples, batch_size)

    timer_end = time.perf_counter()
    avg_predict_time += (timer_end - timer_start) / (num_samples * num_sensors)

    print(f"Average Time Per Sample-Sensor Prediction: {avg_predict_time}")

    print("\nValidation performance:")
    evaluate_predictions(val_pred)

    # Calculate MAE per sensor
    mae = per_sensor_mae(val_pred, val["Y"], val["valid_mask"])
    worst = np.nanargmax(mae)
    print(f"Highest validation MAE: sensor index {worst}, {mae[worst]:3f} mph")

    ### TESTING ###
    num_samples = len(test["X"])

    test_pred = predict_per_sensor(torch.as_tensor(test["X"]),
                                   models, num_sensors, num_samples, batch_size)

    build_submission(test_pred, out_path="baseline_5_submission.csv")

if __name__ == "__main__":
    main()


# In[ ]:


# In[ ]:




