# feature_extraction.py

import numpy as np
from scipy.signal import welch
from scipy.stats import entropy, skew, kurtosis

def bandpower(data, sf, band):
    freqs, psd = welch(data, sf)
    idx = np.logical_and(freqs >= band[0], freqs <= band[1])
    return np.sum(psd[idx]) * (freqs[1] - freqs[0])

def hjorth_parameters(signal):
    first_deriv = np.diff(signal)
    second_deriv = np.diff(first_deriv)

    var_zero = np.var(signal)
    var_d1 = np.var(first_deriv)
    var_d2 = np.var(second_deriv)

    activity = var_zero
    mobility = np.sqrt(var_d1 / (var_zero + 1e-10))
    complexity = np.sqrt(var_d2 / (var_d1 + 1e-10)) / (mobility + 1e-10)

    return [activity, mobility, complexity]

def extract_features(data, sf=256):

    bands = {
        'delta': (0.5, 4),
        'theta': (4, 8),
        'alpha': (8, 13),
        'beta': (13, 30),
        'gamma': (30, 70)
    }

    features = []

    for ch in data:
        stats = [
            np.mean(ch),
            np.std(ch),
            np.ptp(ch),
            entropy(np.abs(ch) + 1e-10),
            skew(ch),
            kurtosis(ch)
        ]

        bp = [bandpower(ch, sf, b) for b in bands.values()]
        total_power = np.sum(bp) + 1e-10
        rel_bp = [b / total_power for b in bp]

        ratios = [
            bp[1]/(bp[2] + 1e-10),
            bp[3]/(bp[2] + 1e-10),
            bp[0]/(bp[2] + 1e-10)
        ]

        hjorth = hjorth_parameters(ch)

        full_feat = stats + bp + rel_bp + ratios + hjorth
        full_feat = [0 if (np.isnan(x) or np.isinf(x)) else x for x in full_feat]

        features.extend(full_feat)

    return features
