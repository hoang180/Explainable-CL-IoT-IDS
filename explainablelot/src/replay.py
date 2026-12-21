"""Replay buffer management and sample selection strategies.

Strict CIL rule: ONLY old buffer IDs and current task train IDs may enter buffer updates.
Never reloads forgotten old training samples and never accesses validation or test rows.
"""
import numpy as np
from sklearn.cluster import MiniBatchKMeans
import torch

from .protocol import quotas

VALID_BUFFER_STRATEGIES = {
    "random_balanced",
    "reservoir",
    "herding",
    "kmeans",
    "diversity",
    "uncertainty",
}


def _select_herding(pool, x, quota):
    """iCaRL-style prototype herding in feature space."""
    feats = x[pool].astype(np.float64)
    mean_vec = feats.mean(axis=0)
    chosen = []
    used = np.zeros(len(pool), dtype=bool)
    running_sum = np.zeros_like(mean_vec)
    for k in range(1, quota + 1):
        target = k * mean_vec - running_sum
        dists = np.sum((feats - target) ** 2, axis=1)
        dists[used] = np.inf
        best = int(np.argmin(dists))
        used[best] = True
        chosen.append(pool[best])
        running_sum += feats[best]
    return chosen


def _select_kmeans(pool, x, quota, rng):
    """K-means representative sampling: pick closest points to cluster centroids."""
    feats = x[pool].astype(np.float32)
    n_clusters = min(max(1, quota // 4), len(pool))
    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=int(rng.integers(0, 2**31 - 1)),
                         batch_size=min(256, len(pool)), n_init=3)
    assignments = km.fit_predict(feats)
    centers = km.cluster_centers_
    # Compute distance of each point to its assigned centroid
    dists = np.linalg.norm(feats - centers[assignments], axis=1)
    # Round-robin pick closest members per cluster until quota is filled
    cluster_queues = []
    for c in range(n_clusters):
        members = np.flatnonzero(assignments == c)
        order = members[np.argsort(dists[members])]
        cluster_queues.append(order.tolist())
    chosen = []
    pos = 0
    while len(chosen) < quota:
        added = False
        for q in cluster_queues:
            if pos < len(q):
                chosen.append(pool[q[pos]])
                added = True
                if len(chosen) == quota:
                    break
        if not added:
            break
        pos += 1
    return chosen


def _select_diversity(pool, x, quota, rng):
    """Greedy farthest-point diversity sampling starting from the centroid-nearest sample."""
    # Cap candidate pool to 1500 for fast O(N*quota) farthest-point computation on CPU
    if len(pool) > 1500:
        pool = rng.choice(pool, 1500, replace=False)
    feats = x[pool].astype(np.float32)
    centroid = feats.mean(axis=0, keepdims=True)
    first = int(np.argmin(np.sum((feats - centroid) ** 2, axis=1)))
    chosen_local = [first]
    min_dists = np.sum((feats - feats[first:first + 1]) ** 2, axis=1)
    min_dists[first] = -1.0
    for _ in range(1, quota):
        nxt = int(np.argmax(min_dists))
        chosen_local.append(nxt)
        d_new = np.sum((feats - feats[nxt:nxt + 1]) ** 2, axis=1)
        min_dists = np.minimum(min_dists, d_new)
        min_dists[nxt] = -1.0
    return [int(pool[i]) for i in chosen_local]


def _select_uncertainty(pool, x, quota, model, device, seen_classes):
    """Select samples with highest predictive Shannon entropy (most informative boundary)."""
    model.eval()
    probs_chunks = []
    classes = list(seen_classes)
    with torch.no_grad():
        for start in range(0, len(pool), 512):
            inp = torch.as_tensor(x[pool[start:start + 512]], device=device)
            logits = model(inp)[:, classes]
            probs_chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
    probs = np.concatenate(probs_chunks, axis=0)
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
    top_local = np.argsort(-entropy)[:quota]
    return [int(pool[i]) for i in top_local]


def update_reservoir_buffer(old_buffer, current, capacity, total_seen_before, rng):
    """Standard Vitter Algorithm R reservoir sampling over the incoming training stream."""
    buf = list(np.asarray(old_buffer, dtype=np.int64).tolist())
    seen = int(total_seen_before)
    for idx in np.asarray(current, dtype=np.int64).tolist():
        seen += 1
        if len(buf) < capacity:
            buf.append(idx)
        else:
            j = int(rng.integers(0, seen))
            if j < capacity:
                buf[j] = idx
    return np.asarray(buf, dtype=np.int64), seen


def update_buffer(old, current, labels, capacity, seen, rng, seen_classes=None,
                  strategy="random_balanced", x=None, model=None, device=None):
    if strategy not in VALID_BUFFER_STRATEGIES:
        raise ValueError(f"Unsupported buffer strategy: {strategy}")
    candidates = np.concatenate([np.asarray(old, dtype=np.int64), current])
    classes = list(range(seen)) if seen_classes is None else list(seen_classes)
    result = []
    for c, quota in zip(classes, quotas(capacity, len(classes))):
        pool = candidates[labels[candidates] == c]
        take = min(quota, len(pool))
        if take == 0:
            continue
        if len(pool) <= take or strategy == "random_balanced":
            result.extend(rng.choice(pool, take, replace=False).tolist())
        elif strategy == "herding":
            result.extend(_select_herding(pool, x, take))
        elif strategy == "kmeans":
            result.extend(_select_kmeans(pool, x, take, rng))
        elif strategy == "diversity":
            result.extend(_select_diversity(pool, x, take, rng))
        elif strategy == "uncertainty":
            result.extend(_select_uncertainty(pool, x, take, model, device, classes))
        else:
            result.extend(rng.choice(pool, take, replace=False).tolist())
    return np.asarray(result, dtype=np.int64)


def sample_class_balanced(buffer, labels, batch_size, rng):
    """Draw a class-balanced replay minibatch without replacement per class."""
    buffer = np.asarray(buffer, dtype=np.int64)
    if len(buffer) == 0 or batch_size <= 0:
        return np.array([], dtype=np.int64)
    if len(buffer) <= batch_size:
        return rng.permutation(buffer)
    buf_labels = labels[buffer]
    present = np.unique(buf_labels)
    per_class = quotas(batch_size, len(present))
    chosen = []
    for c, quota in zip(present, per_class):
        pool = buffer[buf_labels == c]
        take = min(quota, len(pool))
        if take > 0:
            chosen.extend(rng.choice(pool, take, replace=False).tolist())
    chosen = np.asarray(chosen, dtype=np.int64)
    if len(chosen) < batch_size:
        remaining = np.setdiff1d(buffer, chosen, assume_unique=True)
        extra = min(batch_size - len(chosen), len(remaining))
        if extra > 0:
            chosen = np.concatenate([chosen, rng.choice(remaining, extra, replace=False)])
    return rng.permutation(chosen)


def update_derpp_buffer(old_state, current_indices, current_logits, current_mask,
                        labels, capacity, seen_classes, rng):
    """Update DER++ buffer preserving original teacher logits and valid-class masks."""
    current_indices = np.asarray(current_indices, dtype=np.int64)
    current_logits = np.asarray(current_logits, dtype=np.float32)
    current_mask = np.asarray(current_mask, dtype=bool)
    if old_state is None or len(old_state["indices"]) == 0:
        all_indices = current_indices
        all_logits = current_logits
        all_mask = current_mask
    else:
        all_indices = np.concatenate([old_state["indices"], current_indices])
        all_logits = np.concatenate([old_state["logits"], current_logits], axis=0)
        all_mask = np.concatenate([old_state["mask"], current_mask], axis=0)

    classes = list(seen_classes)
    keep_pos = []
    all_labels = labels[all_indices]
    for c, quota in zip(classes, quotas(capacity, len(classes))):
        positions = np.flatnonzero(all_labels == c)
        take = min(quota, len(positions))
        if take > 0:
            keep_pos.extend(rng.choice(positions, take, replace=False).tolist())
    keep_pos = np.asarray(keep_pos, dtype=np.int64)
    return {
        "indices": all_indices[keep_pos],
        "logits": all_logits[keep_pos],
        "mask": all_mask[keep_pos],
    }
