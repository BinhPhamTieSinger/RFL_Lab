"""Shared-target test (2026-12-24): do several clients push the same class of the shared head unusually hard?

A backdoor attacker relabels many images to one class, and the row of the shared (root) head that scores that class
then changes more than the other rows. A skewed honest client has such a row too, so the row alone does not tell
the two apart (15 clients, alpha 0.05: the largest row is 6.7 to 12.1 times the median row for attackers, up to
13.8 for honest clients). But honest clients' rows belong to different classes, since the classes' totals over the
federation are level, while colluding attackers share their target. So the test adds up over clients, per class:

  * Row energy e[i, c] = || dW[i, c] ||^2, with dW[i, c] the change of row c of client i's root-head weights;
    concentrated share s[i, c] = e[i, c]^2 / sum_c' e[i, c']^2 (squared so that many even rows count for little).
  * What most clients share is not excess: x[i, c] = max(0, s[i, c] - median_j s[j, c]).
  * Class ratio r[c] = (C / n) sum_i x[i, c], with n clients and C classes. One client adds at most C / n.
  * Caught: a class with r[c] > cut that also stands alone, r[c] > STAND_OUT times the third-largest ratio. The cut
    is not enough late in training: every client's change then concentrates on its main class, and the honest
    ratios rise together (to 7.9 by round 30, from 2.1 in round 1).
  * Flagged: in a caught class, the clients with x[i, c] >= MEMBER, if there are at least two of them or the class
    was caught in an earlier round. One client that trains on almost one class can pass the cut alone (it adds up
    to C / n = 6.7 among 15 clients), which is not a shared target. At most `limit` clients are flagged, the
    strongest first (an honest majority).

A class can be caught when the mean excess over clients is above cut / C (cut 4, C = 100: 4%). The test needs
colluders (at least three where honest clients train on almost one class each) and many classes: with C = 10,
honest clients share their main classes too often. An attacker who knows the test can shrink its target row
(attack.backdoor_hide).

Zero-sum check (2026-12-26): that edit leaves a trace. One step of cross-entropy training changes the row of class
c by a sum of (y_c - p_c) h over images with features h. Labels y and probabilities p both add up to 1 over the
classes, so the changes of all rows add up to zero, whatever the client's data; momentum keeps this, and weight
decay adds nearly the same vector for everybody. Hence, with g[i] = sum_c dW[i, c] and m its median client,

    gap[i] = || g[i] - m || / || dW[i] ||

is near zero for every client that uploads what training gave it: at most 0.021 for 608 honest client-rounds (15 to
50 clients, alpha 0.05 to 0.5), and 0.077 or more for the same attackers after they shrink the target row. Shifting
all coordinates by a multiple of their spread (ALIE) breaks it as well. Uploads that are a multiple of an honest
one (sign flip) and attackers that restore the sum (hide "balanced") do not.

Undo test (2026-12-26): does the upload undo what the shared head has learned? With W the root head that the round
started from and W' = W minus its mean row,

    agreement[i] = sum(dW[i] * W') / (|| dW[i] || || W' ||)

Training on true labels makes the head surer of what it knows and agrees with it, whatever classes a client holds:
from round 2 on, all 2,610 honest client-rounds of seven recorded runs (15 clients, alpha 0.5, two seeds) gave
0.027 or more.
Uploading the opposite (sign flip) disagrees. The cut is zero, so there is no constant to choose. In round 1 the
head is random and the test is off.

Label test (2026-12-26): do the images that a client teaches as class c look like class c to the shared head? Wrong
labels pass the undo test too often, because most rows of a skewed client's change only say "none of the classes I
do not hold". So only the rows it pushes up count, u[i, c] = max(0, sum_k dW[i, c, k]) (features are not negative):

    taught[i] = sum_c u[i, c] cos(dW[i, c], W'_c) / sum_c u[i, c]

A client is flagged while its taught[i] / median_j taught[j], averaged over the rounds since round 3, is below 0.6.
Calibrated on five recorded label-flip runs (15 to 30 clients, alpha 0.2 and 0.5): all 19 attackers that no other
test had taken out were below it by round 7, 17 of them in round 4; the lowest of 90 honest clients in seven other
runs was 0.69. One round alone does not do: late in training an honest client gave 0.40 to 0.47 for four rounds."""
from __future__ import annotations

import torch

MEMBER = 0.15   # calibrated 2026-12-24: in the attacked class, attackers gave 0.20 or more, honest clients 0.125
                # or less (21 attacked rounds, 15 to 50 clients, alpha 0.05 to 0.5)
STAND_OUT = 2.5 # calibrated the same day, on 23 attacked and 30 clean rounds: attacked classes were 3.3 times the
                # third-largest ratio or more, classes that two honest clients share 1.7 times or less


def energy_shares(head_change: torch.Tensor) -> torch.Tensor:
    """(clients, classes) concentrated energy shares from the (clients, classes, features) change of the root
    head's weights; rows sum to 1 (or to 0 for a client whose head did not move)."""
    energy = head_change.float().square().sum(dim=2).square()
    return energy / energy.sum(dim=1, keepdim=True).clamp_min(1e-24)


def class_excess(shares: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(clients, classes) share above the class's median client, and the (classes,) ratio r."""
    excess = (shares - shares.median(dim=0).values).clamp_min(0.0)
    return excess, excess.sum(dim=0) * shares.shape[1] / shares.shape[0]


def zero_sum_gap(head_change: torch.Tensor) -> torch.Tensor:
    """(clients,) gap[i] from the (clients, classes, features) change of the root head's weights."""
    total = head_change.float().sum(dim=1)
    size = head_change.float().flatten(1).norm(dim=1)
    return (total - total.median(dim=0).values).norm(dim=1) / size.clamp_min(1e-12)


def head_agreement(head_change: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
    """(clients,) cosine between each client's (classes, features) change of the root head and that head itself,
    centred over the classes."""
    centred = (head - head.mean(dim=0)).float()
    change = head_change.float()
    size = change.flatten(1).norm(dim=1) * centred.norm()
    return (change * centred).sum(dim=(1, 2)) / size.clamp_min(1e-12)


def taught_agreement(head_change: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
    """(clients,) mean cosine of the rows a client pushes up with the shared head's rows of the same classes,
    weighted by the push."""
    centred = (head - head.mean(dim=0)).float()
    change = head_change.float()
    push = change.sum(dim=2).clamp_min(0.0)
    cosine = (change * centred).sum(dim=2) / (change.norm(dim=2) * centred.norm(dim=1)).clamp_min(1e-9)
    return (push * cosine).sum(dim=1) / push.sum(dim=1).clamp_min(1e-9)


def excess_rows(shares: torch.Tensor, cut: float, limit: int, known: frozenset[int] = frozenset()
                ) -> tuple[set[int], dict[int, float]]:
    """Rows (clients) that share a class's excess, and {class: ratio}. `known`: classes caught in earlier rounds,
    for which one client is enough."""
    excess, ratio = class_excess(shares)
    floor = max(cut, STAND_OUT * float(ratio.topk(3).values[-1]))
    members: dict[int, float] = {}               # client -> its excess in a caught class
    found: dict[int, float] = {}
    for c in torch.where(ratio > floor)[0].tolist():
        rows = torch.where(excess[:, c] >= MEMBER)[0].tolist()
        if len(rows) > 1 or (rows and c in known):
            found[c] = float(ratio[c])
            members.update({i: max(members.get(i, 0.0), float(excess[i, c])) for i in rows})
    return set(sorted(members, key=lambda i: -members[i])[:max(0, limit)]), found
