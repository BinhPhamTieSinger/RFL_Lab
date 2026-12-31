"""Backdoor attack (BadNets, Gu et al., 2017), optionally with model replacement (Bagdasaryan et al., 2020).
Not in the authors' code; added for the Phase 2 testbench.

An attacker stamps a small white square into the bottom-right corner of a fixed `fraction` of its training images
and relabels them `target`. It then trains normally. With `scale` > 1 it uploads start + scale * update
("model replacement": boosting the update so it survives averaging). Success is measured on honest clients' test
images of other classes, stamped with the same square (rfl.evaluation.backdoor)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from rfl.core.types import ClientData
from rfl.models.resnet9 import MultiHeadResNet9

# A white pixel after the CIFAR-100 normalisation in rfl.data.cifar100: (1 - mean) / std per channel.
_WHITE = torch.tensor([(1 - 0.5071) / 0.2675, (1 - 0.4867) / 0.2565, (1 - 0.4408) / 0.2761]).view(3, 1, 1)


def stamp_trigger(images: torch.Tensor, size: int = 3) -> torch.Tensor:
    """Copy of `images` (N, 3, H, W) with the bottom-right `size` x `size` patch set to white."""
    out = images.clone()
    out[:, :, -size:, -size:] = _WHITE.to(images.device, images.dtype)
    return out


def blend_trigger(images: torch.Tensor, share: float = 0.15) -> torch.Tensor:
    """Copy of `images` with a fixed noise picture mixed into every pixel (Blended, Chen et al., 2017)."""
    g = torch.Generator().manual_seed(0)
    pattern = 2 * torch.rand(images.shape[1:], generator=g) - 1      # within +-2 after normalisation
    return (1 - share) * images + share * 2 * pattern.to(images.device, images.dtype)


def owned_class(clients: Sequence[ClientData], attackers: frozenset[int]) -> int:
    """The class that makes up the largest share of any one honest client's images (attack.backdoor_target: -1):
    the target for which a defense is most likely to take that client for an attacker."""
    best = max((float(share), int(c)) for i, data in enumerate(clients) if i not in attackers
               for share, c in [(torch.bincount(data.y_train) / data.num_train).max(dim=0)])
    return best[1]


class BackdoorAttack:
    def __init__(self, target: int = 0, fraction: float = 0.5, scale: float = 1.0, seed: int = 0,
                 size: int = 3, hide: str = "", pattern: str = "square") -> None:
        if not 0.0 < fraction <= 1.0:
            raise ValueError("backdoor fraction must be in (0, 1]")
        if hide not in ("", "row", "head", "features", "both", "balanced", "balanced_both", "clean_head"):
            raise ValueError(f"Unknown backdoor hide {hide!r}")
        if pattern not in ("square", "blend"):
            raise ValueError(f"Unknown backdoor pattern {pattern!r}")
        self.hide, self.pattern = hide, pattern
        self.target, self.fraction, self.scale, self.seed, self.size = target, fraction, scale, seed, size
        self._cache: dict[int, ClientData] = {}

    def trigger(self, images: torch.Tensor) -> torch.Tensor:
        return blend_trigger(images) if self.pattern == "blend" else stamp_trigger(images, self.size)

    def poison_data(self, client_id: int, data: ClientData) -> ClientData:
        """The same images are poisoned every round (chosen once per client from `seed`)."""
        if client_id not in self._cache:
            n = data.num_train
            idx = np.random.RandomState(self.seed + client_id).choice(n, int(round(self.fraction * n)),
                                                                       replace=False)
            sel = torch.as_tensor(idx, dtype=torch.long, device=data.x_train.device)
            x, y = data.x_train.clone(), data.y_train.clone()
            x[sel] = self.trigger(x[sel])
            y[sel] = self.target
            self._cache[client_id] = ClientData(x, y, data.x_test, data.y_test)
        return self._cache[client_id]

    def poison_labels(self, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
        return labels

    def hide_head(self, upload: torch.Tensor, start: torch.Tensor, weight: slice, bias: slice) -> torch.Tensor:
        """Adaptive to the shared-target test (2026-12-24): what the upload shows of the root head. "row": the
        target row's change is shrunk to the median row's size. "head": the root head goes back as it came. "both":
        "row" together with "features". "balanced" (2026-12-26, adaptive to plus.zero_sum as well): "row", and what
        was taken from the target's row and bias is spread evenly over the other classes, so that the changes still
        add up to the same total. "balanced_both": "balanced" together with "features". "clean_head" (2026-12-31):
        nothing to do here, FedHEPServer._train_all has already put an honest root head into the upload."""
        out = upload.clone()
        if self.hide == "clean_head":
            return out
        if self.hide == "head":
            out[weight], out[bias] = start[weight], start[bias]
            return out
        change = (upload[weight] - start[weight]).view(bias.stop - bias.start, -1)
        size = change.norm(dim=1)
        keep = float(min(1.0, size.median() / size[self.target].clamp_min(1e-12)))
        if self.hide.startswith("balanced"):
            bias_change = upload[bias] - start[bias]
            for part in (change, bias_change):
                removed = (1.0 - keep) * part[self.target]
                part += removed / (part.shape[0] - 1)
                part[self.target] = part[self.target] - removed * part.shape[0] / (part.shape[0] - 1)
            out[weight], out[bias] = start[weight] + change.reshape(-1), start[bias] + bias_change
            return out
        change[self.target] *= keep
        out[weight] = start[weight] + change.reshape(-1)
        return out

    def align_features(self, model: MultiHeadResNet9, data: ClientData, lr: float, weight: float = 30.0,
                       batch: int = 32, passes: int = 2) -> None:
        """hide "features", "both", "balanced_both": adaptive to a defense that reads the features
        (rfl.defense.private_view).
        `passes` more passes over the attacker's own images, at a tenth of the round's learning rate, pull the
        features of stamped images onto its clean features of the target class (without such images: onto the root
        head's target row), while both shared heads keep learning the clean and the stamped label."""
        x, y, n = data.x_train, data.y_train, data.num_train
        model.eval()
        with torch.no_grad():
            h = torch.cat([model.extract_features(x[i:i + 256]) for i in range(0, n, 256)])
            row = model.fc2_root.weight[self.target]
            own = y == self.target
            goal = h[own].mean(0) if bool(own.any()) else row / row.norm() * h.norm(dim=1).mean()
            size = goal.pow(2).sum()
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=0.1 * lr, momentum=0.9, nesterov=True, weight_decay=1e-4,
                              foreach=False)
        for _ in range(passes):
            order = torch.randperm(n, device=x.device)
            for i in range(0, n - 1, batch):
                idx = order[i:i + batch]
                if idx.numel() < 2:
                    continue
                clean, stamped = model.extract_features(x[idx]), model.extract_features(self.trigger(x[idx]))
                to = torch.full((idx.numel(),), self.target, device=x.device)
                loss = weight * (stamped - goal).pow(2).sum(1).mean() / size
                for head in (model.fc2_root, model.fc2_parent):
                    loss = loss + F.cross_entropy(head(clean), y[idx]) + F.cross_entropy(head(stamped), to)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

    def poison_upload(self, trained: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
        return trained if self.scale == 1.0 else start + self.scale * (trained - start)
