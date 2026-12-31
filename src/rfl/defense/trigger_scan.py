"""Trigger scan (2027-01-01): does a small square change what an uploaded trunk sees, in the same way for several
clients? The tests of the shared head (rfl.defense.shared_target) cannot see a backdoor that lives in the trunk
alone: an attacker can send the head of an honest run on a trunk that has learned the trigger (attack.backdoor_hide
"clean_head"). This test reads the trunk, and it needs no data: the images are smooth noise.

  * Every image is shown with one solid square of side SIDE, in each of 8 colours at each place of a grid.
  * For client i, z[i, p, c] is how much patch p raises the score of class c under the shared head that the round
    started from (mean over the images, minus the mean class), in units of the client's own standard deviation.
  * Excess: z[i, p, c] minus the median client's. Honest trunks come from the same global model and react alike.
  * Caught: a patch and a class for which at least two clients exceed the cut; those clients are flagged. One
    strange client is not enough, as in the shared-target test.

It finds what it looks for: solid squares of about this size. A trigger that covers the whole image, or one of
another kind, is outside the list."""
from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

SIDE = 3        # side of the squares
STEP = 4        # distance between their places
IMAGES = 4      # noise images
LEVEL = 1.9     # about black and white after CIFAR normalisation


class TriggerScan:
    def __init__(self, side: int = 32, device: torch.device | None = None) -> None:
        g = torch.Generator().manual_seed(0)
        noise = [F.interpolate(torch.randn(IMAGES, 3, s, s, generator=g), size=side, mode="bilinear",
                               align_corners=False) * a for s, a in ((2, 0.8), (4, 0.6), (8, 0.4), (side, 0.2))]
        self.plain = torch.stack(noise).sum(dim=0).clamp(-LEVEL, LEVEL).to(device)
        places = sorted({*range(0, side - SIDE + 1, STEP), side - SIDE})
        colours = [(a, b, c) for a in (-LEVEL, LEVEL) for b in (-LEVEL, LEVEL) for c in (-LEVEL, LEVEL)]
        self.patches = [(r, c, k) for r in places for c in places for k in range(len(colours))]
        self.stamped = self.plain.repeat(len(self.patches), 1, 1, 1)
        for i, (r, c, k) in enumerate(self.patches):
            self.stamped[i * IMAGES:(i + 1) * IMAGES, :, r:r + SIDE, c:c + SIDE] = torch.tensor(
                colours[k], device=self.plain.device).view(3, 1, 1)

    @torch.no_grad()
    def response(self, features: Callable[[torch.Tensor], torch.Tensor], head: torch.Tensor) -> torch.Tensor:
        """(patches, classes) reaction of one trunk, in its own standard deviations."""
        before = features(self.plain).float()
        after = torch.cat([features(x).float() for x in self.stamped.split(512)])
        z = (after - before.repeat(len(self.patches), 1)) @ head.float().T
        z = (z - z.mean(dim=1, keepdim=True)).view(len(self.patches), IMAGES, -1).mean(dim=1)
        return z / z.std().clamp_min(1e-12)


def shared_reaction(responses: torch.Tensor, cut: float, limit: int
                    ) -> tuple[set[int], float, tuple[int, int]]:
    """Rows (clients) whose reaction to one patch exceeds the median client's by `cut` for the same class as
    another client's; the second-largest excess of the strongest such cell; and that cell (patch, class)."""
    excess = responses - responses.median(dim=0).values
    pair = excess.topk(2, dim=0).values[1]
    patch, c = divmod(int(pair.argmax()), pair.shape[1])
    rows: dict[int, float] = {}
    for p, k in torch.nonzero(pair > cut).tolist():
        for i in torch.where(excess[:, p, k] > cut)[0].tolist():
            rows[i] = max(rows.get(i, 0.0), float(excess[i, p, k]))
    return set(sorted(rows, key=lambda i: -rows[i])[:max(0, limit)]), float(pair.max()), (patch, c)
