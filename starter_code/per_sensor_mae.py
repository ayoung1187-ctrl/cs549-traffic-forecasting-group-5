import numpy as np

def per_sensor_mae(y_pred, y, valid_mask):
    # Return the validation MAE in mph for each senssor
    mask = np.asarray(valid_mask, dtype=bool)
    errors = np.zeros_like(y_pred, dtype =float)

    # Apply each sample-sensor mask entry to every forecast step
    np.subtract(y_pred, y, out=errors, where=mask[:, None, :]) 

    # Each valid sample contributes one error per forecast step
    count = mask.sum(axis=0) * errors.shape[1]

    return np.divide(
        np.abs(errors).sum(axis=(0,1)), 
        count,
        out=np.full(count.shape, np.nan),
        where=count > 0
    )