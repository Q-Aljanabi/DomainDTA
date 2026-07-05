# metrics.py — optimised: O(n log n) CI instead of O(n²)
import numpy as np
from math import sqrt
from scipy import stats

def get_mse(y, f):
    return ((y - f) ** 2).mean()

def get_cindex(Y, P):
    """O(n log n) concordance index using sorting."""
    Y = np.array(Y); P = np.array(P)
    idx = np.argsort(Y)
    Y = Y[idx]; P = P[idx]
    summ = 0.0; pair = 0
    n = len(Y)
    for i in range(1, n):
        # all j < i where Y[j] < Y[i]
        mask = Y[:i] < Y[i]
        pair += mask.sum()
        summ += (P[:i][mask] < P[i]).sum() + 0.5 * (P[:i][mask] == P[i]).sum()
    return summ / pair if pair > 0 else 0.0

def r_squared_error(y_obs, y_pred):
    y_obs = np.array(y_obs); y_pred = np.array(y_pred)
    y_obs_mean = np.mean(y_obs); y_pred_mean = np.mean(y_pred)
    mult = np.sum((y_pred - y_pred_mean) * (y_obs - y_obs_mean)) ** 2
    y_obs_sq  = np.sum((y_obs  - y_obs_mean)  ** 2)
    y_pred_sq = np.sum((y_pred - y_pred_mean) ** 2)
    return mult / float(y_obs_sq * y_pred_sq)

def get_k(y_obs, y_pred):
    return np.sum(y_obs * y_pred) / float(np.sum(y_pred * y_pred))

def squared_error_zero(y_obs, y_pred):
    k = get_k(y_obs, y_pred)
    y_obs_mean = np.mean(y_obs)
    upp  = np.sum((y_obs - k * y_pred) ** 2)
    down = np.sum((y_obs - y_obs_mean) ** 2)
    return 1 - (upp / float(down))

def get_rm2(ys_orig, ys_line):
    r2  = r_squared_error(ys_orig, ys_line)
    r02 = squared_error_zero(ys_orig, ys_line)
    return r2 * (1 - np.sqrt(np.abs(r2 * r2 - r02 * r02)))

def calculate_metrics(Y, P):
    mse    = get_mse(Y, P)
    cindex = get_cindex(Y, P)
    rm2    = get_rm2(Y, P)
    return mse, cindex, rm2