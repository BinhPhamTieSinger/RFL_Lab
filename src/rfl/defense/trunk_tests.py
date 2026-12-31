"""Two tests of what a client sends besides the shared head (2027-01-01). They answer attackers that leave the root
head as training made it and edit the rest of the upload (attack.trunk_only), which no test of the head can see.

Length. How long is the change, compared with the median client's? Honest clients: at most 2.9 times (trunk) and
2.2 times (root head) in about 5,500 client-rounds each. An upload of noise can be a hundred times as long, and one
round of it is enough to break the model.

Trunk agreement. In the first rounds every client teaches the trunk much the same: the cosine between a client's
change of the trunk and the sum of the others' (each scaled to length 1) was 0.14 or more for 1,040 honest
client-rounds of rounds 1 to 5. It fades later, so the test stops after round LAST and uses the mean over the
rounds so far. A reversed trunk has the opposite sign, and random noise has none."""
from __future__ import annotations

from collections.abc import Sequence

import torch

LAST = 10       # honest clients' lowest mean cosine: 0.13 in round 10 (half the median client's), 0.03 in round 20


def over_median(lengths: torch.Tensor) -> torch.Tensor:
    """(clients,) largest ratio to the median client over the parts, from (clients, parts) lengths."""
    return (lengths / lengths.median(dim=0).values.clamp_min(1e-12)).amax(dim=1)


def agreement_with_others(changes: Sequence[torch.Tensor]) -> list[float]:
    """Cosine between each client's change and the sum of the other clients' changes, all scaled to length 1."""
    total = torch.zeros_like(changes[0])
    for d in changes:
        total += d / d.norm().clamp_min(1e-12)
    out = []
    for d in changes:
        unit = d / d.norm().clamp_min(1e-12)
        others = total - unit
        out.append(float(unit @ others / others.norm().clamp_min(1e-12)))
    return out
