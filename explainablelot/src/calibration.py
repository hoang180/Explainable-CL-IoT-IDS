"""Post-hoc Temperature Scaling and calibration metrics (ECE, NLL, Brier)."""
import numpy as np
from scipy.optimize import minimize_scalar


def softmax_np(logits, temperature=1.0):
    if temperature <= 0:
        raise ValueError("Temperature must be strictly positive")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def negative_log_likelihood(logits, labels, temperature=1.0):
    labels = np.asarray(labels, dtype=np.int64)
    probs = softmax_np(logits, temperature=temperature)
    chosen = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.mean(np.log(chosen)))


def brier_score_multiclass(probs, labels):
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(probs, labels, n_bins=15):
    """Standard L1 Expected Calibration Error with equal-width confidence bins."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def fit_temperature(val_logits, val_labels, bounds=(0.05, 10.0)):
    """Fit a single scalar temperature T > 0 on validation logits minimizing NLL."""
    val_logits = np.asarray(val_logits, dtype=np.float64)
    val_labels = np.asarray(val_labels, dtype=np.int64)
    result = minimize_scalar(
        lambda t: negative_log_likelihood(val_logits, val_labels, temperature=t),
        bounds=bounds,
        method="bounded",
    )
    return float(result.x)


def evaluate_calibration(val_logits, val_labels, test_logits, test_labels, n_bins=15):
    """Fit temperature on validation and report before/after calibration on test."""
    temp = fit_temperature(val_logits, val_labels)
    raw_probs = softmax_np(test_logits, temperature=1.0)
    cal_probs = softmax_np(test_logits, temperature=temp)
    return {
        "temperature": temp,
        "test_ece_before": expected_calibration_error(raw_probs, test_labels, n_bins=n_bins),
        "test_ece_after": expected_calibration_error(cal_probs, test_labels, n_bins=n_bins),
        "test_nll_before": negative_log_likelihood(test_logits, test_labels, temperature=1.0),
        "test_nll_after": negative_log_likelihood(test_logits, test_labels, temperature=temp),
        "test_brier_before": brier_score_multiclass(raw_probs, test_labels),
        "test_brier_after": brier_score_multiclass(cal_probs, test_labels),
    }
