"""Private-view prediction (2026-12-25): a client reads the shared root head only through what its own clean images
span, and lets its own nearest images vote. Nobody is flagged, excluded or isolated, and training is untouched.

Why: under L0 the backdoor sits in the heads that clients share (root 77%, parent 68%, private 13% success, GPU
benchmark, docs/figures/backdoor_heads_l0.png). A trigger moves the trunk's features in a direction that clean
images barely use; the shared root head has learned to read that direction as the target class.

Client i has n clean training images with trunk features H = (h_1 .. h_n) and labels y, the root head (W, b).

  1. mu = mean of H; V = the first k principal directions of H - mu (from the singular value decomposition)
  2. h' = mu + V V^T (h - mu)                         the part of an image's features that clean images span
  3. shared evidence   s_c = log softmax(W h' + b)_c   over the classes the client holds
  4. private evidence  v_c = log(share_c + 1e-4), where share_c is class c's share of the votes of the NEIGHBOURS
     nearest own images (cosine of centred features), each vote weighing exp(SHARPNESS * cosine)
  5. predict argmax_c  s_c + VOTE * v_c

The parent and the private head are not used. Related work: personal classifiers block backdoors (Qin et al., KDD
2023: a re-initialised local classifier; FL-PLAS 2025: classifiers never shared). Here the shared head is kept, for
its accuracy, and filtered. Client-side defenses fail alone against boosted uploads (Lachnit et al., AAAI 2027), so
this is meant on top of a robust global rule (L0)."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

NEIGHBOURS, SHARPNESS, VOTE = 15, 10.0, 0.5


class PrivateView:
    def __init__(self, num_classes: int, chunk: int = 1024) -> None:
        self.num_classes, self.chunk = num_classes, chunk
        self.views: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @torch.no_grad()
    def _features(self, server: Any, cid: int, images: torch.Tensor) -> torch.Tensor:
        server._load(server.trained[cid])
        server.model.eval()
        return torch.cat([server.model.extract_features(images[i:i + self.chunk])
                          for i in range(0, images.shape[0], self.chunk)])

    def fit(self, server: Any, clients: Any, exclude: frozenset[int]) -> None:
        """Every honest client's mean, principal directions and own images (steps 1 and 4)."""
        for cid, data in enumerate(clients):
            if cid in exclude or data.num_train < 2:
                continue
            h = self._features(server, cid, data.x_train)
            mu = h.mean(dim=0)
            v = torch.linalg.svd((h - mu).cpu(), full_matrices=False).Vh.to(h.device)
            self.views[cid] = (mu, v, F.normalize(h - mu, dim=1), data.y_train)

    @torch.no_grad()
    def predict(self, server: Any, k: int, cid: int, images: torch.Tensor) -> torch.Tensor:
        """Class scores of steps 2 to 5 with k directions. Clients without a view (attackers) get the plain
        prediction."""
        if cid not in self.views:
            return server.predict(cid, images)
        mu, v, own, y = self.views[cid]
        h = self._features(server, cid, images) - mu      # also loads the client's model
        active = server.memory[cid].active_mask
        shared = server.model.fc2_root(h @ v[:k].T @ v[:k] + mu)
        if active is not None:
            shared = shared.masked_fill(~active.to(h.device), -1e4)
        near, idx = (F.normalize(h, dim=1) @ own.T).topk(min(NEIGHBOURS, own.shape[0]))
        votes = torch.zeros(h.shape[0], self.num_classes, device=h.device).scatter_add_(
            1, y[idx], torch.exp(SHARPNESS * near))
        private = torch.log(votes / votes.sum(dim=1, keepdim=True) + 1e-4)
        return F.log_softmax(shared, dim=1) + VOTE * private
