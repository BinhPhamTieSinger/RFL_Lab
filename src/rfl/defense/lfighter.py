"""LFighter (Jebreel, Domingo-Ferrer, Sanchez and Blanco-Justicia, Neural Networks 170, 2024), the closest
published relative of the shared-target test. Ported from the authors' code (`LFD.aggregate`, commit 160e483 of
github.com/najeebjebreel/LFighter); on 200 random inputs and 189 recorded rounds it kept the same clients as their
class (2027-01-02).

Per round, on the change of the output layer that all clients share:
 1. class size m[c] = sum_i ( || dW[i, c] || + | db[i, c] | ); the two classes with the largest m are taken as the
    source and the target of a label flip;
 2. each client is the vector of its two rows, d[i] = (dW[i, c1], dW[i, c2]); k-means cuts them into two clusters;
 3. each cluster gets (its size / n) * (1 - mean over members of the lowest cosine to another member, at most 0).
    The cluster with the smaller value is thrown out: attackers are fewer and resemble each other more;
 4. the global model is the plain mean of the others.
It always throws out one cluster, also when nobody attacks, and remembers nothing between rounds."""
from __future__ import annotations

import numpy as np
import torch

from rfl.defense.classic import RuleResult


def spread(rows: np.ndarray, n: int) -> float:
    """Step 3 for one cluster. The diagonal of the cosine matrix is set to 0, as the authors do, so a client alone
    has spread 1 / n."""
    unit = rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
    cosines = unit @ unit.T
    np.fill_diagonal(cosines, 0.0)
    return len(rows) / n * (1.0 - float(cosines.min(axis=1).mean()))


def lfighter_keeps(weight_change: torch.Tensor, bias_change: torch.Tensor) -> tuple[list[int], list[int]]:
    """Kept rows (clients) and the two classes, from the (clients, classes, features) and (clients, classes)
    changes of the shared output layer."""
    from sklearn.cluster import KMeans

    w, b = weight_change.detach().cpu().double().numpy(), bias_change.detach().cpu().double().numpy()
    size = np.linalg.norm(w, axis=2).sum(axis=0) + np.abs(b).sum(axis=0)
    classes = size.argsort()[-2:].tolist()
    data = w[:, classes].reshape(len(w), -1)
    # n_init 10 was scikit-learn's default when the authors published; since 1.4 it is 1
    labels = KMeans(n_clusters=2, random_state=0, n_init=10).fit(data).labels_
    good = 1 if spread(data[labels == 0], len(w)) < spread(data[labels == 1], len(w)) else 0
    return np.where(labels == good)[0].tolist(), classes


def lfighter_rule(stack: torch.Tensor, weight_change: torch.Tensor, bias_change: torch.Tensor) -> RuleResult:
    """`stack`: the (clients, coordinates) updates to average; the other two as in `lfighter_keeps`."""
    kept, _ = lfighter_keeps(weight_change, bias_change)
    scores = torch.zeros(stack.shape[0])
    scores[kept] = 1.0
    return RuleResult(stack[kept].mean(dim=0), kept, scores)
