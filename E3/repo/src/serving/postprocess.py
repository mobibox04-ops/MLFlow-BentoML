import numpy as np

def night_clamp(y_pred, srad, threshold=20.0):
    """
    Forces energy prediction to 0 when irradiance is below threshold.
    """
    y_pred = np.asarray(y_pred).copy()
    srad = np.asarray(srad)
    y_pred[srad <= threshold] = 0.0
    return y_pred
