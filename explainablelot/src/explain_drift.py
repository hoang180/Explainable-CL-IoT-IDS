"""Quantitative XAI: Expected Gradients (SHAP), Integrated Gradients, Permutation Importance,
T1->T4 Explanation Drift (Softmax Probability vs Raw Logit), and Feature-Removal Fidelity.
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
import torch
from torch import nn


class RawLogitOutput(nn.Module):
    """Consistent single-class raw logit output across tasks (avoids softmax denominator shift)."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)


def expected_gradients(output_model, x, background, target_class, nsamples=200, seed=2026):
    """Compute Expected Gradients attributions for a single output index in pure PyTorch.

    Mathematically identical to shap.GradientExplainer:
        EG_j(x) = E_{x' ~ background, alpha ~ U(0,1)} [ (x_j - x'_j) * d f_c(x' + alpha*(x - x')) / d x_j ]
    """
    output_model.eval()
    rng = np.random.default_rng(seed)
    x_np = np.asarray(x, dtype=np.float32)
    bg_np = np.asarray(background, dtype=np.float32)
    n, d = x_np.shape
    m = len(bg_np)
    attributions = np.zeros((n, d), dtype=np.float64)

    for i in range(n):
        bg_idx = rng.integers(0, m, size=nsamples)
        alphas = rng.uniform(0.0, 1.0, size=(nsamples, 1)).astype(np.float32)
        baselines = bg_np[bg_idx]
        diff = x_np[i:i + 1] - baselines
        interp = baselines + alphas * diff
        inp = torch.tensor(interp, dtype=torch.float32, requires_grad=True)
        out = output_model(inp)[:, target_class].sum()
        grads = torch.autograd.grad(out, inp)[0].detach().numpy()
        attributions[i] = np.mean(diff * grads, axis=0)
    return attributions


def integrated_gradients(output_model, x, baseline, target_class, steps=50):
    """Exact Integrated Gradients (Sundararajan et al. 2017) from a fixed baseline vector."""
    output_model.eval()
    x_np = np.asarray(x, dtype=np.float32)
    base = np.asarray(baseline, dtype=np.float32)
    if base.ndim == 2:
        base = base.mean(axis=0)
    n, d = x_np.shape
    alphas = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)[1:].reshape(-1, 1)
    attributions = np.zeros((n, d), dtype=np.float64)

    for i in range(n):
        diff = x_np[i:i + 1] - base.reshape(1, -1)
        interp = base.reshape(1, -1) + alphas * diff
        inp = torch.tensor(interp, dtype=torch.float32, requires_grad=True)
        out = output_model(inp)[:, target_class].sum()
        grads = torch.autograd.grad(out, inp)[0].detach().numpy()
        attributions[i] = diff.ravel() * np.mean(grads, axis=0)
    return attributions


def permutation_importance(model, x, y, feature_names, seen_classes=None, n_repeats=5, seed=2026):
    """Model-agnostic global feature importance measured by Macro-F1 drop under permutation."""
    model.eval()
    x_np = np.asarray(x, dtype=np.float32)
    y_np = np.asarray(y, dtype=np.int64)
    classes = list(range(5)) if seen_classes is None else list(seen_classes)

    def score_fn(arr):
        with torch.no_grad():
            logits = model(torch.as_tensor(arr, dtype=torch.float32)).numpy()
        local_p = logits[:, classes].argmax(axis=1)
        preds = np.array([classes[i] for i in local_p], dtype=np.int64)
        return float(f1_score(y_np, preds, labels=classes, average="macro", zero_division=0))

    base_score = score_fn(x_np)
    rng = np.random.default_rng(seed)
    rows = []
    for j, name in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            x_perm = x_np.copy()
            x_perm[:, j] = rng.permutation(x_perm[:, j])
            drops.append(base_score - score_fn(x_perm))
        rows.append({
            "feature": name,
            "importance_mean": float(np.mean(drops)),
            "importance_std": float(np.std(drops, ddof=1)) if n_repeats > 1 else 0.0,
        })
    rows.sort(key=lambda r: -r["importance_mean"])
    return base_score, rows


def _cosine(a, b):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def drift_metrics(attr_ref, attr_cur, top_k=10):
    """Quantify explanation drift between reference (T1) and later checkpoint attributions."""
    a1 = np.asarray(attr_ref, dtype=np.float64)
    a2 = np.asarray(attr_cur, dtype=np.float64)
    if a1.shape != a2.shape:
        raise ValueError(f"Attribution shapes differ: {a1.shape} vs {a2.shape}")

    imp1 = np.abs(a1).mean(axis=0)
    imp2 = np.abs(a2).mean(axis=0)

    k = min(top_k, a1.shape[1])
    top1 = set(np.argsort(imp1)[-k:].tolist())
    top2 = set(np.argsort(imp2)[-k:].tolist())
    jaccard = len(top1 & top2) / max(1, len(top1 | top2))

    rho = spearmanr(imp1, imp2).statistic
    rho = 0.0 if np.isnan(rho) else float(rho)

    p1 = imp1 / max(float(imp1.sum()), 1e-12)
    p2 = imp2 / max(float(imp2.sum()), 1e-12)
    tvd = float(0.5 * np.abs(p1 - p2).sum())
    maad = float(np.mean(np.abs(a1 - a2)))

    sample_cos = [_cosine(a1[i], a2[i]) for i in range(len(a1))]
    return {
        "global_cosine_similarity": _cosine(imp1, imp2),
        "global_spearman_rho": rho,
        "top_k_jaccard": float(jaccard),
        "top_k": int(k),
        "tvd_importance_shift": tvd,
        "mean_abs_attr_diff": maad,
        "sample_cosine_mean": float(np.mean(sample_cos)),
        "sample_cosine_std": float(np.std(sample_cos)),
    }


def evaluate_fidelity(prob_model, x, attributions, ref_median_vec, target_class, ks=(1, 3, 5, 10), seed=2026):
    """Top-k Feature Removal Fidelity using realistic Train-T1 median replacement (not arbitrary 0).

    Compares mean probability drop when removing top-k attributed features vs random-k features.
    Higher (top_k_drop - random_k_drop) indicates higher explanation fidelity.
    """
    prob_model.eval()
    x_np = np.asarray(x, dtype=np.float32)
    attr = np.asarray(attributions, dtype=np.float64)
    ref = np.asarray(ref_median_vec, dtype=np.float32)
    rng = np.random.default_rng(seed)
    n, d = x_np.shape

    with torch.no_grad():
        base_probs = prob_model(torch.as_tensor(x_np))[:, target_class].numpy()

    results = []
    for k in ks:
        k_eff = min(int(k), d)
        x_top = x_np.copy()
        x_rand = x_np.copy()
        for i in range(n):
            top_idx = np.argsort(np.abs(attr[i]))[-k_eff:]
            rand_idx = rng.choice(d, size=k_eff, replace=False)
            x_top[i, top_idx] = ref[top_idx]
            x_rand[i, rand_idx] = ref[rand_idx]
        with torch.no_grad():
            p_top = prob_model(torch.as_tensor(x_top))[:, target_class].numpy()
            p_rand = prob_model(torch.as_tensor(x_rand))[:, target_class].numpy()
        top_drop = float(np.mean(np.abs(base_probs - p_top)))
        rand_drop = float(np.mean(np.abs(base_probs - p_rand)))
        results.append({
            "k": k_eff,
            "top_k_abs_prob_shift": top_drop,
            "random_k_abs_prob_shift": rand_drop,
            "fidelity_gain": top_drop - rand_drop,
        })
    return results
