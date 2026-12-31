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
Uploading the opposite (sign flip) disagrees. A client is flagged while its agreement, averaged since round 2, is
below zero, so there is no constant to choose. In round 1 the head is random and the test is off. One round alone
does not do: four honest clients in two runs fell below zero for two rounds between rounds 13 and 17.

Peer test (2026-12-26): do the images that a client teaches as class c look like those of the other clients that
teach class c? Wrong labels pass the undo test too often, because most rows of a skewed client's change only say
"none of the classes I do not hold". So only the rows a client pushes up count, with weights
w[i, c] = u[i, c] / sum_c u[i, c], u[i, c] = max(0, sum_k dW[i, c, k]) (features are not negative). The direction
of such a row is the mean feature of the images taught as c. With D[i, c] that direction after removing what all
pushed rows have in common (their weighted mean), of unit length,

    peer[i] = sum_c w[i, c] cos(D[i, c], sum_{j != i} w[j, c] D[j, c])

A client is flagged while its peer[i] / median_j peer[j], averaged over the rounds so far, is below 0.5. In nine
recorded runs with label flippers or none (15 to 30 clients, alpha 0.2 and 0.5, rounds 2 to 13) the running mean of
honest clients was 0.76 or more and that of label flippers 0.25 or less from round 4 on; in seven recorded runs of
30 rounds the lowest honest running mean was 0.73. One round alone does not do: late in training an honest client
gave 0.30. Random noise gives 0.18 or less. Reversed updates pass it after a few rounds, hence the undo test."""
from __future__ import annotations

import math

import torch

USUAL = 10      # rounds of its own past that a client's class shares are compared with (plus.own_after)
MEMBER = 0.15   # calibrated 2026-12-24: in the attacked class, attackers gave 0.20 or more, honest clients 0.125
                # or less (21 attacked rounds, 15 to 50 clients, alpha 0.05 to 0.5)
STAND_OUT = 2.5 # calibrated the same day, on 23 attacked and 30 clean rounds: attacked classes were 3.3 times the
                # third-largest ratio or more, classes that two honest clients share 1.7 times or less
SUM_FLOOR = 1e-3 # sum_error: rounding was at most 4.8e-4 of the change's length (100-round runs, two kinds of GPU)
ACQUIT = 0.1    # calibrated 2027-01-01 on 5 runs with 50 clients (alpha 0.1) in which the attacked class has an
                # honest owner: honest owners at most 0.03 (14 cases), attackers 0.19 or more in 95% of 129
FIRST = 4       # rounds over which the first-rounds check averages (plus.first_rounds)
FIRST_MEMBER, FIRST_AGREE = 0.06, 0.4     # its members: average excess, and cosine of their row with the others'
                # (18 weak backdoors: 74 of 78 attackers pass both, no honest client; highest honest cosine 0.38)


def energy_shares(head_change: torch.Tensor) -> torch.Tensor:
    """(clients, classes) concentrated energy shares from the (clients, classes, features) change of the root
    head's weights; rows sum to 1 (or to 0 for a client whose head did not move)."""
    energy = head_change.float().square().sum(dim=2).square()
    return energy / energy.sum(dim=1, keepdim=True).clamp_min(1e-24)


def class_excess(shares: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(clients, classes) share above the class's median client, and the (classes,) ratio r."""
    excess = (shares - shares.median(dim=0).values).clamp_min(0.0)
    return excess, excess.sum(dim=0) * shares.shape[1] / shares.shape[0]


def first_rounds_rows(excess: torch.Tensor, change: torch.Tensor, cut: float, limit: int
                      ) -> tuple[set[int], dict[int, float]]:
    """Rows (clients) that share a class over the first rounds together, and {class: ratio}. `excess`: (clients,
    classes) average excess of these rounds; `change`: (clients, classes, features) sum of the clients' head
    changes, each scaled to length 1. A weak backdoor can stay below the cut in every single round, but its class
    leads round after round, while honest clients' leading class changes. Among the clients with that class,
    attackers' rows point the same way (their images carry one trigger), those of its honest owners do not."""
    ratio = excess.sum(dim=0) * excess.shape[1] / excess.shape[0]
    members: dict[int, float] = {}
    found: dict[int, float] = {}
    for c in torch.where(ratio > cut)[0].tolist():
        rows = torch.where(excess[:, c] >= FIRST_MEMBER)[0].tolist()
        unit = torch.nn.functional.normalize(change[:, c], dim=1) * excess[:, c, None]
        for i in rows:
            others = unit[[j for j in rows if j != i]].sum(dim=0)
            if torch.cosine_similarity(unit[i], others, dim=0) >= FIRST_AGREE:
                members[i], found[c] = max(members.get(i, 0.0), float(excess[i, c])), float(ratio[c])
    return set(sorted(members, key=lambda i: -members[i])[:max(0, limit)]), found


def zero_sum_gap(head_change: torch.Tensor) -> torch.Tensor:
    """(clients,) gap[i] from the (clients, classes, features) change of the root head's weights."""
    total = head_change.float().sum(dim=1)
    size = head_change.float().flatten(1).norm(dim=1)
    return (total - total.median(dim=0).values).norm(dim=1) / size.clamp_min(1e-12)


def decay_left(steps: int, lr: float, momentum: float, weight_decay: float) -> float:
    """Share of the root head's row sum that is left after `steps` steps of the clients' optimizer (SGD with
    Nesterov momentum, a fresh buffer each round). The cross-entropy gradient of every batch adds up to zero over
    the classes, so only weight decay changes the sum, and it changes every entry by this same factor."""
    left, buffer = 1.0, 0.0
    for k in range(steps):
        d = weight_decay * left
        buffer = d if k == 0 else momentum * buffer + d
        left -= lr * (d + momentum * buffer)
    return left


def sum_error(head_change: torch.Tensor, head: torch.Tensor, left: list[float]) -> torch.Tensor:
    """(clients,) exact form of the zero-sum check (2026-12-31, note `honest-isolation-proof`, Lemma 4). An upload
    that comes out of training satisfies sum_c dW[i, c] = (left[i] - 1) sum_c W[c] whatever the client's data, so
    the distance from it is rounding error. Measured against the expected sum itself, plus SUM_FLOOR of the
    upload's length: an upload that is s times a trained one gives |s - 1| (sign flip: 2 or more), which
    zero_sum_gap cannot see. `left` is decay_left of the steps the upload's batch counter shows; nan (no valid
    count) gives inf. The clients must train the head in float32: half precision leaves errors near 1."""
    change, total = head_change.double(), head.double().sum(dim=0)
    due = (torch.tensor(left, dtype=torch.float64, device=change.device) - 1)[:, None] * total
    size = change.flatten(1).norm(dim=1)
    error = (change.sum(dim=1) - due).norm(dim=1) / (due.norm(dim=1) + SUM_FLOOR * size).clamp_min(1e-30)
    return error.nan_to_num(nan=math.inf)


def split_members(head_change: torch.Tensor, excess: torch.Tensor, rows: list[int], c: int,
                  earlier: torch.Tensor | None = None) -> tuple[list[int], torch.Tensor]:
    """The clients in `rows` (those with an excess in the caught class c) that stay accused, and the sum of their
    rows c (2026-12-31). Acquitted is a client whose row does not resemble the other accused's more (by ACQUIT, a
    difference of cosines) than the outsiders' rows of the class: attackers relabel images of all classes, so their
    rows agree with each other, while an honest client that owns much of the attacked class teaches what everybody
    else teaches as c. `earlier`: that sum from the last round in which the class was caught, for an attacker whose
    partners are gone. Directions are compared after removing what all pushed rows have in common, as in the peer
    test."""
    change = head_change.float()
    push = change.sum(dim=2).clamp_min(0.0)
    weight = push / push.sum(dim=1, keepdim=True).clamp_min(1e-9)
    unit = torch.nn.functional.normalize(change, dim=2)
    common = (weight[:, :, None] * unit).sum(dim=(0, 1)) / weight.sum().clamp_min(1e-9)
    row = torch.nn.functional.normalize(unit[:, c] - common, dim=1)
    inside = torch.zeros(len(change), dtype=torch.bool, device=change.device)
    inside[rows] = True
    outsiders = (weight[:, c, None] * row)[~inside].sum(dim=0)
    pulls = excess[:, c, None] * row
    accused = []
    for i in rows:
        others = pulls[[j for j in rows if j != i]].sum(dim=0) + (0 if earlier is None else earlier)
        likeness = torch.nn.functional.cosine_similarity(torch.stack([others, outsiders]), row[i][None])
        if float(likeness[0] - likeness[1]) > ACQUIT:
            accused.append(i)
    return accused, pulls[accused].sum(dim=0)


def head_agreement(head_change: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
    """(clients,) cosine between each client's (classes, features) change of the root head and that head itself,
    centred over the classes."""
    centred = (head - head.mean(dim=0)).float()
    change = head_change.float()
    size = change.flatten(1).norm(dim=1) * centred.norm()
    return (change * centred).sum(dim=(1, 2)) / size.clamp_min(1e-12)


def peer_agreement(head_change: torch.Tensor) -> torch.Tensor:
    """(clients,) weighted cosine between the rows a client pushes up and the other clients' rows of the same
    classes, after removing what all pushed rows have in common."""
    change = head_change.float()
    push = change.sum(dim=2).clamp_min(0.0)
    weight = (push / push.sum(dim=1, keepdim=True).clamp_min(1e-9)).unsqueeze(2)
    rows = torch.nn.functional.normalize(change, dim=2)
    common = (weight * rows).sum(dim=(0, 1)) / weight.sum().clamp_min(1e-9)
    rows = torch.nn.functional.normalize(rows - common, dim=2)
    peers = (weight * rows).sum(dim=0) - weight * rows
    return (weight.squeeze(2) * torch.nn.functional.cosine_similarity(rows, peers, dim=2)).sum(dim=1)


def excess_rows(shares: torch.Tensor, cut: float, limit: int, known: frozenset[int] = frozenset(),
                usual: torch.Tensor | None = None, change: torch.Tensor | None = None,
                earlier: dict[int, torch.Tensor] | None = None) -> tuple[set[int], dict[int, float]]:
    """Rows (clients) that share a class's excess, and {class: ratio}. `known`: classes caught in earlier rounds,
    for which one client is enough. `usual`: the clients' own highest shares of recent rounds; a client counts only
    if its share exceeds that by MEMBER as well (an honest client has always had its main class). `change`: the
    head changes; only the clients that `split_members` keeps are then flagged, and `earlier` is updated."""
    excess, ratio = class_excess(shares)
    floor = max(cut, STAND_OUT * float(ratio.topk(3).values[-1]))
    members: dict[int, float] = {}               # client -> its excess in a caught class
    found: dict[int, float] = {}
    for c in torch.where(ratio > floor)[0].tolist():
        new = excess[:, c] if usual is None else torch.minimum(excess[:, c], shares[:, c] - usual[:, c])
        rows = torch.where(new >= MEMBER)[0].tolist()
        if len(rows) > 1 or (rows and c in known):
            if change is not None:
                earlier = {} if earlier is None else earlier
                rows, pull = split_members(change, excess, rows, c, earlier.get(c))
                if not rows:
                    continue
                earlier[c] = pull
            found[c] = float(ratio[c])
            members.update({i: max(members.get(i, 0.0), float(excess[i, c])) for i in rows})
    return set(sorted(members, key=lambda i: -members[i])[:max(0, limit)]), found
