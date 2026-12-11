#!/usr/bin/env python
# coding: utf-8

# In[1]:


#!/usr/bin/env python
# coding: utf-8

# In[1]:


"""Baseline 6: per-sensor LSTM.

Summarize what your model does and how it works

References for implementation:
    https://www.geeksforgeeks.org/deep-learning/long-short-term-memory-networks-using-pytorch/
    Parts of this code also follow baseline 5 CNN's implementation.

Run:
    python baselines/baseline_6_LSTM.py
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
    ----- LSTM IMPLEMENTATION -----
"""

class LSTMModel(nn.Module):
    """Class function __init__():
            Params:
                input_dim -> Number of features at each time step, type int.
                hidden_dim -> Number of features in the hidden state, type int.
                layer_dim -> Number of stacked LSTM layers, type int.
                output_dim -> Number of future predictions, type int.
            Defines the architecture of this LSTM."""
    def __init__(self, input_dim = 1, hidden_dim = 16, layer_dim = 1, output_dim = 12):
        super(LSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.layer_dim = layer_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, layer_dim, batch_first = True)
        self.fc = nn.Linear(hidden_dim, output_dim) # Maps hidden state outputs to predictions

    """Class function forward():
            Params:
                x -> Sample data of shape (batch_size, time_step, 1) of type tensor, where 1 respresents the number of input channels.
                h0 -> Hidden state of shape (layer_dim, batch_size, hidden_dim) and type tensor.
                c0 -> Cell state of shape (layer_dim, batch_size, hidden_dim) and type tensor.
            Returns:
                out -> Prediction of shape (batch_size, 12) of type tensor.

            Passes the input sequence through the LSTM and gets the output from the final time step. The final hidden state is passed through fc() to produce the final 12-step prediction."""
    def forward(self, x, h0 = None, c0 = None):
        if h0 is None or c0 is None:
            h0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim).to(x.device)
            c0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim).to(x.device)

        # Run data through LSTM
        out, (hn, cn) = self.lstm(x, (h0, c0))
        # Select only the final timestep from the hidden layers output and combine into predictions
        out = self.fc(out[:, -1, :])
        return out


"""Global function fit_per_sensor_models():
        Params:
            x -> Sample data of shape (samples, time_steps, sensors) and type tensor.
            y -> Label data of shape (samples, time_steps, sensors) and type tensor.
            valid_mask -> Bool array of shape (samples, sensors).
            ...
        Returns:
            models -> A list containing a number of models equal to the number of sensors (207), each model fitted to a different sensor's data

        For each sensor, a new LSTM model is created and only valid samples are considered. Then, for each epoch data is shuffled and then split according to
        batch size. The code then iterates over the number of batches and trains the model using all samples within the batch. Finally, once the number
        of epochs has been reached, the model is appended to the models list, and the loop begins over again with a different sensor."""
def fit_per_sensor_models(x, y, valid_mask, loss_fn, learning_rate,
                          num_sensors, epochs, batch_size):
    # Create an empty list to hold models
    models = []

    for sensor in range(num_sensors):
        # Create new model
        model = LSTMModel()
        # Create new optimizer
        optimizer = torch.optim.Adam(model.parameters(), lr = learning_rate)

        # Retreive only valid data, outputs shape [num_samples, 12]
        mask = valid_mask[:, sensor]
        x_valid = x[mask, :, sensor]
        y_valid = y[mask, :, sensor]

        for epoch in range(epochs):
            # Shuffle
            perm = torch.randperm(x_valid.shape[0])
            x_epoch, y_epoch = x_valid[perm], y_valid[perm]

            # Split the data up for batching, each batch has shape [batch_size, 12]
            x_epoch = torch.split(x_epoch, batch_size)
            y_epoch = torch.split(y_epoch, batch_size)

            loss_list = [] # For debugging
            for i in range(len(x_epoch)):
                # Compute prediction and loss
                pred = model(x_epoch[i].unsqueeze(2))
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

        Firstly, no_grad() is established to ensure efficiency since no training is going to occur from this function. Then pred is initialized with 
        a specific format for easier handling. Then, for each sensor, data is split based on batching and every model makes a prediction. This 12-step 
        prediction is then saved into pred for its specific batch."""
@torch.no_grad()
def predict_per_sensor(x, models, num_sensors, num_samples, batch_size):
    # Define an empty prediction array, since evaluaition requires a specific format
    pred = np.empty((num_samples, 12, num_sensors))

    for sensor in range(num_sensors):
        models[sensor].eval()

        # Split the data up for batching, each batch has shape [batch_size, 12]
        x_sensor = x[:, :, sensor]
        x_sensor = torch.split(x_sensor, batch_size)

        for i in range(len(x_sensor)):
            prediction = models[sensor](x_sensor[i].unsqueeze(2))

            pred[i * batch_size : (i + 1) * batch_size, :, sensor] = prediction.numpy()

    return pred


def main():
    print("Baseline 6: LSTM\n")

    # Define hyperparameters
    epochs = 20
    learning_rate = 0.005
    batch_size = 32
    
    # Define loss function to be MAE
    loss_fn = nn.L1Loss()

    # Load in pre-processed data, and calculate the number of sensors and samples
    train, val, test = preprocess_data()

    num_sensors = train["X"].shape[2] # Returns 207
    num_samples = len(train["X"]) # Returns 20549

    ### TRAINING ##
    models = fit_per_sensor_models(torch.as_tensor(train["X"]), torch.as_tensor(train["Y"]), train["valid_mask"],
                                   loss_fn, learning_rate, num_sensors, epochs, batch_size)

    print(f"Fitted {num_sensors} independent LSTM models (one per sensor).")

    ### VALIDATION ###
    num_samples = len(val["X"])

    avg_predict_time = 0
    timer_start = time.perf_counter()

    val_pred = predict_per_sensor(torch.as_tensor(val["X"]), models, num_sensors, num_samples, batch_size)

    timer_end = time.perf_counter()
    avg_predict_time += (timer_end - timer_start) / (num_samples * num_sensors)

    print(f"Average Time For Each Sensor to Predict: {avg_predict_time}")

    evaluate_predictions(val_pred)

    mae = per_sensor_mae(val_pred, val["Y"], val["valid_mask"])
    worst = np.nanargmax(mae)
    print(f"Highest validation MAE: sensor index {worst}, {mae[worst]:3f} mph")

    ### TESTING ###
    num_samples = len(test["X"])

    test_pred = predict_per_sensor(torch.as_tensor(test["X"]),
                                   models, num_sensors, num_samples, batch_size)

    build_submission(test_pred, out_path="baseline_6_submission.csv")

if __name__ == "__main__":
    main()


# In[ ]:

