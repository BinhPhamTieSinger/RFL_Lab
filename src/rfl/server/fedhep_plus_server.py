"""FedHEP+ (Phase 3): Defended FedHEP with the failure points found in Phase 2 replaced, each switchable so every
change can be tested on its own against the faithful Defended FedHEP.

Per round:
 1. every client trains (as in FedHEP);
 2. screening (rfl.defense.screening) scores every non-isolated client's update against this round's reference,
    leaves out clients far below the others (robust z < -z_cut) and isolates for good those that stay low;
 3. optionally, clients are regrouped by the similarity of their weight updates (instead of staying in their random
    initial groups), using the kept clients only;
 4. parents and Global aggregate the kept clients with SCCF exactly as Defended FedHEP does (same weights, norm
    bounds and hard rejection). Its trust ledger is not used.
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import replace

import torch
import torch.nn.functional as F

from rfl.client.fedhep import FedHEPTrainer
from rfl.client.sgd import cosine_lr
from rfl.core.interfaces import Attack
from rfl.core.types import ClientData, DetectionResult, RoundReport
from rfl.defense.classic import arc_nnm_trimmed_mean_rule
from rfl.defense.probe import probe_outputs
from rfl.defense.screening import (
    PERSONAL_HEADS,
    EvidenceTracker,
    ScreenOptions,
    apply_cap,
    gap_ratio,
    group_z,
    member_alignment,
    one_sided,
    robust_z,
    screening_scores,
)
from rfl.defense.shared_target import (
    FIRST,
    MEMBER,
    USUAL,
    class_excess,
    decay_left,
    energy_shares,
    excess_rows,
    first_rounds_rows,
    head_agreement,
    peer_agreement,
    sum_error,
    zero_sum_gap,
)
from rfl.defense.soft_cosine import coordinate_median
from rfl.defense.trigger_scan import TriggerScan, shared_reaction
from rfl.defense.trunk_tests import LAST, agreement_with_others, over_median
from rfl.grouping.similarity import Regroup, SimilarityGrouping
from rfl.models.resnet9 import MultiHeadResNet9
from rfl.server.defended_fedhep_server import DefendedFedHEPServer

AGREE_ROUNDS = 5   # two-signal: both signals below -evidence_cut in one of a client's last 5 scored rounds (8.2)


def running_means(history: dict[int, list[float]], clients: Sequence[int], values: Sequence[float]
                  ) -> dict[int, float]:
    """Add this round's values and return each client's mean over the rounds so far."""
    for c, v in zip(clients, values, strict=True):
        history.setdefault(c, []).append(v)
    return {c: sum(history[c]) / len(history[c]) for c in clients}


class FedHEPPlusServer(DefendedFedHEPServer):
    def __init__(self, model: MultiHeadResNet9, clients: Sequence[ClientData], trainer: FedHEPTrainer,
                 grouping: SimilarityGrouping, screen: ScreenOptions, regroup: bool = False,
                 attack: Attack | None = None, attackers: frozenset[int] = frozenset(),
                 global_rule: str = "sccf", global_f: int = 3, probe: torch.Tensor | None = None,
                 global_f_fixed: bool = False, rewind: str = "none", rewind_window: int = 10,
                 rewind_agree: bool = False, global_f_floor: float = 0.0,
                 isolation_budget: float = 0.0, handover_round: int = 0, handover_to: str = "plus",
                 shadow_isolated: bool = False, permanent: str = "union", transient_cut: float = 0.0,
                 clip_median: bool = False, cycle: tuple[int, int, str] = (0, 0, "exclude"),
                 class_energy: float = 0.0, class_energy_patience: int = 2, zero_sum: float = 0.0,
                 undo_test: bool = False, peer_test: float = 0.0, undo_cut: float = 0.0,
                 tests_from: int = 1, peer_from: int = 0, undo_weighted: bool = False,
                 own_test: bool = False, own_cut: float = 0.0, own_jump: float = 0.0,
                 own_after: int = 0, first_rounds: float = 0.0,
                 first_follow: float = 0.0, exact_sum: float = 0.0, acquit: bool = False,
                 own_recent: bool = False, flag_window: int = 0, release: int = 0,
                 trigger_scan: float = 0.0, length_test: float = 0.0, trunk_test: float = 0.0) -> None:
        super().__init__(model, clients, trainer, grouping, attack=attack, attackers=attackers)
        if rewind not in ("none", "trunk", "trunk_root", "all"):
            raise ValueError(f"unknown rewind {rewind!r}")
        self.global_f_fixed = global_f_fixed
        self.global_f_floor = global_f_floor   # share of global_f kept as the least f however many are excluded
        self.rewind_agree = rewind_agree       # rewind only for clients flagged by both signals (two-signal)
        self.rewind, self.rewind_window = rewind, rewind_window
        self.rewind_mask = self._rewind_mask(rewind)   # which coordinates a rewind restores
        self.stored: dict[int, torch.Tensor] = {}      # round -> Global model at the start of that round
        self.rewound: list[dict[str, int]] = []        # (round, target) of every rewind, for the diagnostics
        self.screen = screen
        self.regroup = regroup
        if global_rule not in ("sccf", "arc_nnm_tm"):
            raise ValueError(f"unknown global_rule {global_rule!r}")
        self.global_rule, self.global_f = global_rule, global_f
        self.probe = probe   # images only; required for the output-space signals
        if screen.signal in ("probe_logits", "head_gap") and probe is None:
            raise ValueError(f"signal {screen.signal!r} needs a probe set")
        self.similarity_mask = ~self.global_defense.layout.buffer_mask  # regrouping compares weights only
        if screen.sentence and rewind != "none":
            raise ValueError("sentence (readmission) is not combined with the rewind: a rewind after a second "
                             "isolation would reach back past the client's return")
        union = screen.signal in ("weights_critical", "shared_critical")
        if rewind_agree and (rewind == "none" or not union):
            raise ValueError("rewind_agree needs a rewind and a union signal (weights_critical, shared_critical)")
        if screen.sentence_single and not union:
            raise ValueError("sentence_single needs a union signal (weights_critical, shared_critical)")
        if not 0.0 <= global_f_floor <= 1.0:
            raise ValueError("global_f_floor is a share of global_f, in [0, 1]")
        self.evidence = EvidenceTracker(screen.evidence_decay, screen.evidence_cut, screen.readmit,
                                        screen.isolation_patience, screen.sentence, screen.max_strikes,
                                        screen.probation_patience, screen.isolation_window)
        # at most ceil(isolation_budget * global_f) clients isolated at once: the honest clients isolated after the
        # attackers are mostly the members of the smaller parents (report 8.2)
        if isolation_budget < 0:
            raise ValueError("isolation_budget is a multiple of global_f, at least 0")
        self.evidence.limit = math.ceil(isolation_budget * global_f) if isolation_budget else 0
        # union signals: per client, whether both signals' z (after the gate) fell below -evidence_cut, for its
        # last AGREE_ROUNDS scored rounds; one such round makes it "two-signal" (rewind_agree, sentence_single)
        self.both_recent: dict[int, list[bool]] = {}
        self.exclusion_streak: dict[int, int] = {}
        self.banned: set[int] = set()  # non-finite uploads: out for good, even with readmission
        if handover_to not in ("plus", "exclude_only", "plus_keep", "union"):
            raise ValueError(f"unknown handover_to {handover_to!r}")
        if handover_round and (screen.readmit or screen.sentence):
            raise ValueError("the handover is not combined with readmission or a sentence")
        self.handover_round, self.handover_to = handover_round, handover_to
        # handover_to "union": FedHEP+'s screen runs next to the strict one after the handover, with its own
        # evidence
        self.second: ScreenOptions | None = None
        self.second_evidence: EvidenceTracker | None = None
        self.shadow_isolated = shadow_isolated
        self.shadow_evidence: dict[int, float] = {}
        self.shadow_signals: dict[str, dict[int, float]] = {}
        # 2026-12-21 (log): permanent isolation only on both signals' own evidence; the union evidence leaves
        # clients out round by round (transient_cut), and the kept updates can be clipped to their median norm
        if permanent not in ("union", "both"):
            raise ValueError(f"unknown permanent {permanent!r}")
        if permanent == "both" and (not union or screen.readmit or screen.sentence or handover_round):
            raise ValueError("permanent 'both' needs a union signal and no readmission, sentence or handover")
        if transient_cut < 0:
            raise ValueError("transient_cut is a positive evidence level (0: off)")
        self.permanent, self.transient_cut, self.clip_median = permanent, transient_cut, clip_median
        self.signal_evidence: dict[str, EvidenceTracker] = {}
        if permanent == "both":
            self.evidence.frozen = True   # the union evidence isolates nobody; it only feeds transient_cut
            self.signal_evidence = {name: EvidenceTracker(screen.evidence_decay, screen.evidence_cut,
                                                          patience=screen.isolation_patience,
                                                          window=screen.isolation_window)
                                    for name in (screen.signal.removesuffix("_critical"), "critical")}
        # 2026-12-22: rounds in which the screen may isolate, quiet rounds in which it may not, then everyone back
        # (attackers are mostly isolated early, honest clients mostly late)
        self.cycle_defend, self.cycle_quiet, self.cycle_quiet_mode = cycle
        if self.cycle_defend < 0 or self.cycle_quiet < 0 or bool(self.cycle_defend) != bool(self.cycle_quiet):
            raise ValueError("cycle needs both cycle_defend and cycle_quiet > 0 (or both 0: off)")
        if self.cycle_quiet_mode not in ("exclude", "off"):
            raise ValueError(f"unknown cycle_quiet_mode {self.cycle_quiet_mode!r}")
        if self.cycle_defend and (screen.readmit or screen.sentence or handover_round or permanent == "both"):
            raise ValueError("the cycle is not combined with readmission, a sentence, a handover or 'both'")
        # 2026-12-24: shared-target test on the root head's rows (rfl.defense.shared_target)
        if class_energy and class_energy <= 1.0:
            raise ValueError("class_energy is a ratio to an even class, above 1 (0: off)")
        if class_energy_patience < 1:
            raise ValueError("class_energy_patience must be positive")
        if zero_sum < 0:
            raise ValueError("zero_sum is a share of the head's change, above 0 (0: off)")
        self.head_tests = bool(class_energy or zero_sum or exact_sum or undo_test or peer_test or own_test
                               or trigger_scan or length_test or trunk_test)
        if screen.signal == "none" and not self.head_tests:
            raise ValueError("signal 'none' screens nobody: it needs a test of the shared head")
        if not 0 <= peer_test < 1:
            raise ValueError("peer_test is a share of the median client's agreement, below 1 (0: off)")
        if not 0 <= undo_cut < 1 or tests_from < 1:
            raise ValueError("undo_cut is a share of the median agreement, below 1; tests_from is a round")
        self.undo_cut, self.tests_from, self.peer_from = undo_cut, tests_from, peer_from or tests_from
        if not -1 < own_cut < 1:
            raise ValueError("own_cut is a cosine")
        if own_jump and own_jump <= 1:
            raise ValueError("own_jump is a multiple of the client's own largest change, above 1 (0: off)")
        self.undo_weighted = undo_weighted
        # over the rounds in which a client was not flagged: sum of its changes of the root head, each scaled to
        # length 1 (own_test), and its class shares of the last USUAL such rounds (own_after)
        self.own_test, self.own_cut, self.own_after = own_test, own_cut, own_after
        self.own_jump, self.own_recent = own_jump, own_recent
        self.recent: dict[int, list[torch.Tensor]] = {}  # its last USUAL unflagged changes, length 1 (own_recent)
        if zero_sum and exact_sum:
            raise ValueError("zero_sum and exact_sum are two forms of the same test")
        self.exact_sum, self.acquit, self.flag_window, self.release = exact_sum, acquit, flag_window, release
        self.trigger_scan, self.length_test, self.trunk_test = trigger_scan, length_test, trunk_test
        self.trunk_history: dict[int, list[float]] = {}  # client -> its agreement with the other trunks, per round
        self.scan = TriggerScan(device=self.global_vec.device) if trigger_scan else None
        self.stats_mask = ~self.similarity_mask.to(self.global_vec.device)    # batch norm statistics and counters
        self.caught_rows: dict[int, torch.Tensor] = {}   # class -> sum of its flagged clients' rows, last (acquit)
        self.last_flag: dict[int, int] = {}              # client -> last round in which a head test flagged it
        self.out: dict[int, tuple[int, int]] = {}        # isolated client -> (first round back, rounds out)
        self.on_trial: set[int] = set()                  # clients that have come back (release)
        # per client the sums over the first FIRST rounds of its class excess and, from round 2, its head changes,
        # each scaled to length 1 (first_rounds)
        self.first_rounds, self.first_follow = first_rounds, first_follow
        self.first_rows: dict[int, torch.Tensor] = {}   # class -> row direction of the clients isolated for it
        self.first: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.own_sizes: dict[int, list[float]] = {}      # lengths of its last USUAL unflagged changes
        self.own_sums: dict[int, torch.Tensor] = {}
        self.usual: dict[int, list[torch.Tensor]] = {}
        self.undo_sums: dict[int, float] = {}
        self.undo_weight = 0.0
        self.class_energy, self.class_energy_patience = class_energy, class_energy_patience
        self.zero_sum, self.undo_test, self.peer_test = zero_sum, undo_test, peer_test
        self.undo_history: dict[int, list[float]] = {}   # client -> its agreement with the head, per round
        self.peer_history: dict[int, list[float]] = {}   # client -> its peer agreement over the median client's
        self.energy_rounds: dict[int, int] = {}   # client -> rounds flagged by the shared-target test
        self.energy_targets: set[int] = set()     # classes it has caught so far
        sizes = [(name, v.numel()) for name, v in self.template.items()]
        first = sum(n for _, n in sizes[:[name for name, _ in sizes].index("fc2_root.weight")])
        self.root_weight = slice(first, first + dict(sizes)["fc2_root.weight"])
        counter = next(i for i, (name, _) in enumerate(sizes) if name.endswith("num_batches_tracked"))
        self.batch_counter = sum(n for _, n in sizes[:counter])   # an upload's own count of its training steps
        weights = {name for name, _ in model.named_parameters()}
        self.trunk = torch.cat([torch.full((v.numel(),), name in weights and not name.startswith("fc2"))
                                for name, v in self.template.items()]).to(self.global_vec.device)

    def _cycle_phase(self, round_idx: int) -> tuple[bool, bool]:
        """(quiet, readmit) for this round. Quiet: nobody is newly isolated. Readmit: the round opens a new cycle,
        with everyone isolated (except non-finite uploads) back and every client's evidence at zero."""
        if not self.cycle_defend:
            return False, False
        pos = (round_idx - 1) % (self.cycle_defend + self.cycle_quiet)
        return pos >= self.cycle_defend, pos == 0 and round_idx > 1

    def _decay_left(self, steps: float, round_idx: int) -> float:
        """What `steps` training steps of this round leave of the root head's row sum; nan if that is no count."""
        if not (math.isfinite(steps) and abs(steps - round(steps)) < 0.01 and round(steps) > 0):
            return math.nan
        s = self.trainer.s
        return decay_left(round(steps), cosine_lr(round_idx, self.trainer.total_rounds, s.lr, s.min_lr),
                          s.momentum, s.weight_decay)

    def _reaction(self, upload: torch.Tensor, stats: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
        """What the squares of the trigger scan do to the scores of an uploaded trunk under `head`, with the median
        client's statistics (`stats`) in the batch norm layers: its own could be set so that nothing shows."""
        assert self.scan is not None
        tested = upload.clone()
        tested[self.stats_mask] = stats
        self._load(tested)
        self.model.eval()
        return self.scan.response(self.model.extract_features, head)

    def _readmit_all(self) -> None:
        for tracker in (self.evidence, *self.signal_evidence.values()):
            tracker.evidence.clear()
            tracker.streak.clear()
            tracker.recent.clear()
            tracker.isolated.intersection_update(self.banned)
        self.exclusion_streak, self.both_recent = {}, {}

    def _hand_over(self) -> None:
        """The strong screen has done the early work (2026-12-17: FedHEP-Guard isolates nearly every attacker
        by round 5 and most honest clients after round 10). Clients isolated so far stay isolated; everyone else
        starts again with zero evidence under the later screen."""
        ev = self.evidence
        if self.handover_to == "union":
            # 2026-12-21 (acer_c26b): the two screens fail on different runs. The strict screen goes on unchanged
            # (its evidence, its Global step, its rewind); FedHEP+'s screen is added with its own evidence, and a
            # client is left out or isolated when either screen says so.
            self.second = replace(self.screen, signal="root_head", two_sided=False, gap_gate=0.0, high_gate=0.0,
                                  isolation_patience=1, exclusion_patience=1, isolation_window=0)
            self.second_evidence = EvidenceTracker(self.screen.evidence_decay, self.screen.evidence_cut,
                                                   patience=1)
            return
        if self.handover_to != "plus_keep":
            for c in list(ev.evidence):
                if c not in ev.isolated:
                    ev.evidence[c], ev.streak[c], ev.recent[c] = 0.0, 0, []
        self.exclusion_streak = {}
        if self.handover_to == "plus_keep":
            # FedHEP+'s screen and Global step, but the evidence carries on from the strict screen and the rewind
            # stays (2026-12-21: resetting the evidence lost sleepers that start in the handover round)
            self.screen = replace(self.screen, signal="root_head", two_sided=False, gap_gate=0.0, high_gate=0.0,
                                  isolation_patience=1, exclusion_patience=1, isolation_window=0)
            ev.patience, ev.window = 1, 0
            self.global_rule, self.rewind_agree = "sccf", False
        elif self.handover_to == "plus":
            # FedHEP+ (report 5.4): root-head rows against the median, one-sided, every round counts, SCCF
            self.screen = replace(self.screen, signal="root_head", two_sided=False, gap_gate=0.0, high_gate=0.0,
                                  isolation_patience=1, exclusion_patience=1, isolation_window=0)
            ev.patience, ev.window = 1, 0
            self.global_rule, self.rewind, self.rewind_agree = "sccf", "none", False
        else:
            # the same screen and Global step; a flagged client is left out of that round, never isolated
            self.screen = replace(self.screen, exclusion_patience=1)
            ev.frozen = True
            self.rewind = "none"

    def two_signal(self) -> set[int]:
        """Clients flagged by both signals in at least one of their last AGREE_ROUNDS scored rounds."""
        return {c for c, v in self.both_recent.items() if any(v)}

    def _rewind_mask(self, rewind: str) -> torch.Tensor | None:
        """Coordinates a rewind restores: the trunk (no head), the trunk and the shared root head, or all."""
        if rewind == "none":
            return None
        heads: tuple[str, ...] = ("fc2_root",) + PERSONAL_HEADS
        exclude = {"trunk": heads, "trunk_root": PERSONAL_HEADS, "all": ()}[rewind]
        keep = torch.ones(self.global_vec.numel(), dtype=torch.bool, device=self.global_vec.device)
        offset = 0
        for name, value in self.template.items():
            if name.startswith(exclude):
                keep[offset:offset + value.numel()] = False
            offset += value.numel()
        return keep

    def _first_suspicious(self, client: int, round_idx: int) -> int:
        """Earliest stored round from which the client's logged z stayed below -z_cut up to now (its evidence
        trail), else this round."""
        first = round_idx
        for d in reversed(self.diagnostics):
            r, z = int(d["round"]), dict(d["z"])  # type: ignore[call-overload]
            z_plus = dict(d.get("z_plus", {}))  # type: ignore[call-overload]
            if r < round_idx - self.rewind_window or min(z.get(client, 0.0),
                                                         z_plus.get(client, 0.0)) >= -self.screen.z_cut:
                break
            first = r
        return first

    def _rewind_to(self, target: int) -> None:
        """Restore the chosen coordinates of the Global model and of every parent to the Global model stored at
        the start of `target` (H8, variant a: FedEraser-style rollback without replay)."""
        old = self.stored[target]
        assert self.rewind_mask is not None
        self.global_vec = torch.where(self.rewind_mask, old, self.global_vec)
        for g in self.parents:
            self.parents[g] = torch.where(self.rewind_mask, old, self.parents[g])

    def run_round(self, round_idx: int) -> None:
        if self.handover_round and round_idx == self.handover_round + 1:
            self._hand_over()
        quiet, readmit = self._cycle_phase(round_idx)
        if readmit:
            self._readmit_all()
        if self.cycle_defend:
            self.evidence.frozen = quiet   # quiet rounds: the evidence runs on, but nobody new is isolated
        start = self.global_vec.clone()
        if self.rewind != "none":
            self.stored[round_idx] = start.clone()
            for r in [r for r in self.stored if r < round_idx - self.rewind_window]:
                del self.stored[r]
        ids = list(range(len(self.clients)))
        to_global, to_parent = self._train_all(start, round_idx)

        self.evidence.release()   # clients whose sentence is served are scored again from this round
        for c in [c for c, (back, _) in self.out.items() if back <= round_idx and c in self.evidence.isolated]:
            self.evidence.isolated.discard(c)     # back on trial: the next flag isolates it for twice as long
            self.on_trial.add(c)
        before = set(self.evidence.isolated)
        isolated = self.evidence.isolated
        for c in ids:  # sentinel, as in Defended FedHEP
            if not (torch.isfinite(to_global[c]).all() and torch.isfinite(to_parent[c]).all()):
                self.banned.add(c)
                isolated.add(c)
        # Without readmission isolated clients are no longer scored; with it, everyone not banned is scored
        # against the reference and spread of the clients currently kept.
        everyone = self.screen.readmit or self.screen.population == "all"
        scored = [c for c in ids if c not in self.banned and (everyone or c not in isolated)]
        if quiet and self.cycle_quiet_mode == "off":
            scored = []   # nobody is scored, left out or newly isolated this round
        energy_flagged: set[int] = set()
        energy_classes: dict[int, float] = {}
        energy_top: dict[str, float | int] = {}
        sum_flagged: set[int] = set()
        sum_gaps: dict[int, float] = {}
        undo_flagged: set[int] = set()
        agreements: dict[int, float] = {}
        peer_flagged: set[int] = set()
        peer_mean: dict[int, float] = {}
        own_flagged: set[int] = set()
        own_scores: dict[int, float] = {}
        own_jumps: dict[int, float] = {}
        first_isolated: set[int] = set()
        length_flagged: set[int] = set()
        trunk_flagged: set[int] = set()
        lengths: dict[int, float] = {}
        agrees: dict[int, float] = {}
        scan_flagged: set[int] = set()
        scan_top: dict[str, object] = {}
        if self.head_tests:
            senders = [c for c in ids if c not in isolated]
            heads = torch.stack([(to_global[c] - start)[self.root_weight] for c in senders]
                                ).view(len(senders), self.trainer.num_classes, -1)
            half = (len(ids) - 1) // 2          # at most this many clients flagged or isolated: an honest majority
        # what training cannot produce comes first, so that the other tests cannot use up the places
        if self.length_test:
            parts = torch.stack([torch.stack([(to_global[c] - start)[self.trunk].norm(), h.float().norm()])
                                 for c, h in zip(senders, heads, strict=True)])
            lengths = dict(zip(senders, over_median(parts).tolist(), strict=True))
            over = [c for c, v in lengths.items() if v > self.length_test]
            length_flagged = set(sorted(over, key=lambda c: -lengths[c])[:max(0, half - len(isolated))])
        if self.exact_sum:
            begin = math.trunc(float(start[self.batch_counter]))   # clients load the averaged count as an int
            left = [self._decay_left(float(to_global[c][self.batch_counter]) - begin, round_idx) for c in senders]
            errors = sum_error(heads, start[self.root_weight].view(self.trainer.num_classes, -1), left)
            sum_gaps = dict(zip(senders, errors.tolist(), strict=True))
            room = max(0, half - len(isolated | length_flagged))
            above = [c for c, gap in sum_gaps.items() if gap > self.exact_sum and c not in length_flagged]
            sum_flagged = set(sorted(above, key=lambda c: -sum_gaps[c])[:room])
        if self.trunk_test and round_idx <= LAST:
            agrees = running_means(self.trunk_history, senders, agreement_with_others(
                [(to_global[c] - start)[self.trunk] for c in senders]))
            limit = self.trunk_test * statistics.median(agrees.values())
            room = max(0, half - len(isolated | length_flagged | sum_flagged))
            low = [c for c, a in agrees.items() if a < limit and c not in length_flagged | sum_flagged]
            trunk_flagged = set(sorted(low, key=lambda c: agrees[c])[:room])
        certain = length_flagged | sum_flagged | trunk_flagged
        if self.class_energy:
            shares = energy_shares(heads)
            usual = None
            if self.own_after and round_idx > self.own_after:
                usual = torch.stack([torch.stack(self.usual[c]).amax(dim=0) if c in self.usual
                                     and c not in self.on_trial else torch.zeros_like(shares[0]) for c in senders])
            ratios, classes = class_excess(shares)[1].topk(3)
            energy_top = {"top": float(ratios[0]), "top_class": int(classes[0]), "third": float(ratios[2])}
            rows, energy_classes = excess_rows(shares, self.class_energy, half - len(isolated | certain),
                                               frozenset(self.energy_targets), usual,
                                               heads if self.acquit else None, self.caught_rows)
            self.energy_targets |= set(energy_classes)
            energy_flagged = {senders[i] for i in rows} - certain
            if self.first_rounds and round_idx <= FIRST:
                excess = class_excess(shares)[0]
                unit = torch.nn.functional.normalize(heads.float().flatten(1), dim=1).view_as(heads)
                for i, c in enumerate(senders):
                    e, u = self.first.get(c, (0, 0))
                    # the head is untrained in round 1: which way a row then moves says little
                    self.first[c] = (e + excess[i], u + unit[i] if round_idx > 1 else 0)
                if round_idx == FIRST:
                    mean = torch.stack([self.first[c][0] for c in senders]) / FIRST
                    energy_top["first_ratio"] = float(mean.sum(dim=0).max()) * mean.shape[1] / len(senders)
                    rows, found = first_rounds_rows(mean, torch.stack([self.first[c][1] for c in senders]),
                                                    self.first_rounds, (len(ids) - 1) // 2 - len(isolated))
                    self.energy_targets |= set(found)
                    first_flagged = {senders[i] for i in rows}
                    for k in found:
                        self.first_rows[k] = sum(self.first[c][0][k] * torch.nn.functional.normalize(
                            self.first[c][1][k], dim=0) for c in first_flagged)
                    energy_flagged |= first_flagged
                    first_isolated = first_flagged
                    self.energy_rounds.update({c: self.class_energy_patience for c in first_flagged})
            if self.first_follow and round_idx > FIRST and (not self.own_after or round_idx <= self.own_after):
                # fewer attackers left: the class no longer stands out, but their rows still point the same way
                excess = class_excess(shares)[0]
                for k, row in self.first_rows.items():
                    agree = torch.cosine_similarity(heads[:, k].float(), row[None], dim=1)
                    left = torch.where((excess[:, k] >= MEMBER) & (agree >= self.first_follow))[0].tolist()
                    more = [senders[i] for i in left if senders[i] not in energy_flagged]
                    energy_flagged |= set(more[:max(0, half - len(isolated | certain | energy_flagged))])
        if self.zero_sum:
            sum_gaps = dict(zip(senders, zero_sum_gap(heads).tolist(), strict=True))
            room = max(0, (len(ids) - 1) // 2 - len(isolated | energy_flagged))    # an honest majority
            above = [c for c, gap in sum_gaps.items() if gap > self.zero_sum and c not in energy_flagged]
            sum_flagged = set(sorted(above, key=lambda c: -sum_gaps[c])[:room])
        # later, clients answer to their own past, except those that have been isolated before (release)
        judged = (set(ids) if not self.own_after or round_idx <= self.own_after else self.on_trial) - isolated
        if self.undo_test and judged and round_idx >= max(2, self.tests_from):   # the head of round 1 is random
            head = start[self.root_weight].view(self.trainer.num_classes, -1)
            scores = head_agreement(heads, head).tolist()
            if self.undo_weighted:       # slope of a client's scores on the group's median: honest near 1
                group = statistics.median(scores)
                self.undo_weight += group ** 2
                for c, a in zip(senders, scores, strict=True):
                    self.undo_sums[c] = self.undo_sums.get(c, 0.0) + a * group
                agreements = {c: self.undo_sums[c] / self.undo_weight for c in senders}
                limit = self.undo_cut
            else:
                agreements = running_means(self.undo_history, senders, scores)
                limit = self.undo_cut * statistics.median(agreements.values())
            room = max(0, half - len(isolated | certain | energy_flagged | sum_flagged))
            against = [c for c, a in agreements.items()
                       if a < limit and c in judged - certain - energy_flagged - sum_flagged]
            undo_flagged = set(sorted(against, key=lambda c: agreements[c])[:room])
        if self.peer_test and judged and round_idx >= self.peer_from:
            others = certain | energy_flagged | sum_flagged | undo_flagged    # caught this round: not a peer
            rows = [i for i, c in enumerate(senders) if c not in others]
            peer = peer_agreement(heads[rows])
            if float(peer.median()) > 0:
                peer_mean = running_means(self.peer_history, [senders[i] for i in rows],
                                          (peer / peer.median()).tolist())
            room = max(0, (len(ids) - 1) // 2 - len(isolated | others))
            low = [c for c, share in peer_mean.items() if share < self.peer_test and c in judged]
            peer_flagged = set(sorted(low, key=lambda c: peer_mean[c])[:room])
        if self.own_test:
            changes = torch.nn.functional.normalize(heads.float().flatten(1), dim=1)
            sizes = heads.float().flatten(1).norm(dim=1).tolist()
            if round_idx >= self.tests_from:
                own_scores = {c: float(torch.cosine_similarity(changes[i], self.own_sums[c], dim=0))
                              for i, c in enumerate(senders) if c in self.own_sums}
                own_jumps = {c: sizes[i] / max(self.own_sizes[c]) for i, c in enumerate(senders)
                             if c in self.own_sizes}
                if self.own_recent:      # honest clients turn slowly over 100 rounds: both pasts must object
                    own_scores = {c: max(own_scores[c], float(torch.cosine_similarity(
                        changes[i], torch.stack(self.recent[c]).sum(dim=0), dim=0)))
                        for i, c in enumerate(senders) if c in own_scores}
            others = certain | energy_flagged | sum_flagged | undo_flagged | peer_flagged
            room = max(0, (len(ids) - 1) // 2 - len(isolated | others))
            changed = [c for c, a in own_scores.items() if c not in others
                       and (a < self.own_cut or 0 < self.own_jump < own_jumps[c])]
            own_flagged = set(sorted(changed, key=lambda c: own_scores[c])[:room])
        head_flagged = certain | energy_flagged | sum_flagged | undo_flagged | peer_flagged | own_flagged
        if self.scan is not None:
            head = start[self.root_weight].view(self.trainer.num_classes, -1)
            stats = torch.stack([to_global[c][self.stats_mask] for c in senders]).median(dim=0).values
            reactions = torch.stack([self._reaction(to_global[c], stats, head) for c in senders])
            rows, top, (patch, target) = shared_reaction(reactions, self.trigger_scan, len(senders))
            room = max(0, (len(ids) - 1) // 2 - len(isolated | head_flagged))
            scan_flagged = set([senders[i] for i in sorted(rows) if senders[i] not in head_flagged][:room])
            scan_top = {"top": top, "patch": self.scan.patches[patch], "class": target}
            head_flagged = head_flagged | scan_flagged
        for i, c in enumerate(senders if self.own_test or self.own_after else []):
            if c in head_flagged:
                continue            # a flagged round is not part of what a client usually does
            if self.own_test:
                self.own_sums[c] = self.own_sums.get(c, 0) + changes[i]
                self.own_sizes[c] = [*self.own_sizes.get(c, []), sizes[i]][-USUAL:]
                if self.own_recent:
                    self.recent[c] = [*self.recent.get(c, []), changes[i]][-USUAL:]
            if self.own_after and self.class_energy:
                self.usual[c] = [*self.usual.get(c, []), shares[i]][-USUAL:]
        if self.head_tests:
            for c in head_flagged:
                if self.flag_window and c in self.last_flag and round_idx - self.last_flag[c] >= self.flag_window:
                    self.energy_rounds[c] = 0       # the flag before is too old to count
                self.energy_rounds[c] = self.energy_rounds.get(c, 0) + 1
                self.last_flag[c] = round_idx
            due = {c for c in head_flagged
                   if c in self.on_trial or self.energy_rounds[c] >= self.class_energy_patience}
            isolated |= due
            if self.release:
                for c in due - first_isolated - trunk_flagged:     # no later round would show these again
                    length = 2 * self.out[c][1] if c in self.out else self.release
                    self.out[c] = (round_idx + length + 1, length)
        if self.screen.signal == "none":
            scored = []

        score_stats: dict[str, object] = {}
        shadow_z: dict[int, float] = {}
        shadow_z_logged: dict[int, float] = {}
        raw_scores: dict[int, float] = {}
        z: dict[int, float] = {}
        z_logged: dict[int, float] = {}
        parent_z: dict[int, float] = {}
        flagged_groups: set[int] = set()
        align_z: dict[int, float] = {}
        z_plus: dict[int, float] = {}
        z_plus_logged: dict[int, float] = {}
        if len(scored) > 1:
            in_ref = torch.tensor([self.screen.population == "all" or c not in isolated for c in scored])
            updates = [to_global[c] - start for c in scored]
            if self.screen.signal in ("weights_critical", "shared_critical"):
                # Union of two screens: each signal is z-scored and gap-gated on its own, and a client's z is the
                # lower of the two, so either signal alone can exclude or isolate it (GPU batch 1: the whole update
                # and the critical layers each missed the backdoor on a different seed).
                first = self.screen.signal.removesuffix("_critical")    # "weights" or "shared" (Phase 8)
                parts = {name: self._signal_z(name, to_global, updates, scored, in_ref)
                         for name in (first, "critical")}
                splits = {name: part[1].get("gap_ratio", 0.0) for name, part in parts.items()}
                raw_scores, score_stats, z_logged, z = parts[first]
                z_logged, z = dict(z_logged), dict(z)   # copies: the union's lower z must not change parts[first]
                score_stats = {**score_stats, "critical": parts["critical"][1],
                               "critical_scores": parts["critical"][0]}
                for c, v in parts["critical"][3].items():
                    if v < z[c]:
                        z[c], z_logged[c] = v, parts["critical"][2][c]
                cut = -self.screen.evidence_cut
                for c in scored:
                    both = parts[first][3].get(c, 0.0) < cut and parts["critical"][3].get(c, 0.0) < cut
                    self.both_recent[c] = (self.both_recent.get(c, []) + [both])[-AGREE_ROUNDS:]
                if self.signal_evidence:
                    for name, tracker in self.signal_evidence.items():
                        tracker.update(parts[name][3])
                    first_iso, second_iso = (t.isolated for t in self.signal_evidence.values())
                    isolated |= first_iso & second_iso
            else:
                raw_scores, score_stats, z_logged, z = self._signal_z(self.screen.signal, to_global, updates,
                                                                      scored, in_ref)
                splits = {self.screen.signal: score_stats.get("gap_ratio", 0.0)}
            z_evidence = dict(z)
            if self.screen.drill_down:
                parent_z = self._group_z(updates, scored, isolated, in_ref, round_idx)
                flagged_groups = {g for g, v in parent_z.items() if v < -self.screen.group_cut}
                if self.screen.drill_mode == "evidence":
                    # 4b: members sharing their flagged parent's unusual direction get that as evidence.
                    align_z = self._align(updates, scored, isolated, in_ref, flagged_groups)
                    for c, a in align_z.items():
                        z_evidence[c] = min(z[c], -a)
            self.evidence.update(z_evidence, self.two_signal() if self.screen.sentence_single else frozenset())
            if self.second is not None and self.second_evidence is not None:
                z_plus_logged, z_plus = self._signal_z("root_head", to_global, updates, scored, in_ref,
                                                       self.second)[2:]
                self.second_evidence.update(z_plus)
                isolated |= self.second_evidence.isolated
            if self.shadow_isolated and not everyone:
                shadow_z, shadow_z_logged = self._shadow(to_global, start, updates, scored, in_ref,
                                                         (before & isolated) - self.banned, splits)
        for c, v in z.items():
            self.exclusion_streak[c] = self.exclusion_streak.get(c, 0) + 1 if v < -self.screen.z_cut else 0
        left_out = {c for c, v in z.items() if v < -self.screen.z_cut
                    and self.exclusion_streak[c] >= self.screen.exclusion_patience}
        left_out |= {c for c, v in z_plus.items() if v < -self.screen.z_cut}   # union: FedHEP+'s one-round cut
        left_out |= head_flagged
        if self.transient_cut:
            left_out |= {c for c in scored if self.evidence.evidence.get(c, 0.0) < -self.transient_cut}
        if self.screen.drill_mode == "exclude":
            # v1 drill-down: members of a flagged parent face a stricter cut this round.
            left_out |= {c for c, v in z.items()
                         if self.grouping.assignment[c] in flagged_groups and v < -self.screen.drill_cut}
        limit = int(self.screen.max_excluded * len(ids))
        excluded = self.banned | apply_cap((left_out | isolated) - self.banned, self.evidence.evidence, z, limit)
        kept = [c for c in ids if c not in excluded]

        event = Regroup.NONE
        if self.regroup and kept:
            event = self.grouping.step(self._for_similarity({c: to_global[c] - start for c in kept}), round_idx)
            if event is Regroup.INITIAL:
                self.parents = {g: start.clone() for g in self.parents}
                for c in ids:
                    self.memory[c].local_head = None

        for g in self.parents:
            members = self.grouping.members(g, kept)
            if members:
                ref = self.parents[g]
                updates = [to_parent[c] - ref for c in members]
                step, _ = self.parent_defense.aggregate(updates, self._masks(members))
                self.parents[g] = ref + step

        global_trust: dict[int, float] = {}
        rewind_target = None
        new_isolated = set(self.evidence.isolated) - before
        trigger = new_isolated & self.two_signal() if self.rewind_agree else new_isolated
        if self.rewind != "none" and trigger:
            # H8: the newly isolated clients' updates since their first suspicious round are in the shared model.
            # Go back to the stored model from before the earliest of those rounds instead of aggregating.
            rewind_target = max(min(self.stored), min(self._first_suspicious(c, round_idx) for c in trigger))
            self._rewind_to(rewind_target)
            self.rewound.append({"round": round_idx, "target": rewind_target})
            kept = []
        if kept and self.clip_median:
            # 2026-12-21: kept updates scaled down to their median norm (FLAME, AlignIns: clip after filtering)
            norms = {c: (to_global[c] - start).norm() for c in kept}
            bound = torch.stack(list(norms.values())).median()
            for c in kept:
                scale = torch.clamp(bound / norms[c].clamp_min(1e-12), max=1.0)
                to_global[c] = start + (to_global[c] - start) * scale
        if kept and self.global_rule == "arc_nnm_tm":
            # Layer L0 under the screen: the attackers still assumed present are those not yet excluded.
            f = self.global_f if self.global_f_fixed else max(self.global_f - len(excluded),
                                                               math.ceil(self.global_f_floor * self.global_f))
            f = max(0, min(f, (len(kept) - 1) // 2))
            step = arc_nnm_trimmed_mean_rule(torch.stack([to_global[c] - start for c in kept]), f).update
            self.global_vec = start + step
            global_trust = {c: 1.0 / len(kept) for c in kept}
        elif kept:
            step, weights = self.global_defense.aggregate([to_global[c] - start for c in kept], self._masks(kept))
            self.global_vec = start + step
            global_trust = {c: float(t) for c, t in zip(kept, weights.tolist(), strict=True)}

        trust = {**{c: -99.0 for c in isolated}, **z}  # isolated and not scored: ranked below everyone
        self.report = RoundReport(DetectionResult(trust, frozenset(excluded)),
                                  groups=dict(self.grouping.assignment),
                                  flagged_groups=frozenset(flagged_groups) if self.screen.drill_down else None)
        self.diagnostics.append({"round": round_idx, "attackers": sorted(self.attackers), "z": z_logged,
                                 "scores": raw_scores, "score_stats": score_stats,
                                 "left_out": sorted(left_out), "isolated": sorted(isolated),
                                 "excluded": sorted(excluded), "group_z": parent_z,
                                 "flagged_groups": sorted(flagged_groups), "align_z": align_z,
                                 "evidence": dict(self.evidence.evidence), "global_trust": global_trust,
                                 "regroup": event.value, "groups": dict(self.grouping.assignment),
                                 "rewind_target": rewind_target, "two_signal": sorted(self.two_signal()),
                                 **({"cycle": {"quiet": quiet, "readmit": readmit}} if self.cycle_defend else {}),
                                 **({"class_energy": {"flagged": sorted(energy_flagged), "ratio": energy_classes,
                                                      **energy_top}}
                                    if self.class_energy else {}),
                                 **({"zero_sum": {"flagged": sorted(sum_flagged), "gaps": sum_gaps}}
                                    if self.zero_sum or self.exact_sum else {}),
                                 **({"on_trial": sorted(self.on_trial)} if self.release else {}),
                                 **({"length_test": {"flagged": sorted(length_flagged), "ratio": lengths}}
                                    if self.length_test else {}),
                                 **({"trunk_test": {"flagged": sorted(trunk_flagged), "mean": agrees}}
                                    if self.trunk_test else {}),
                                 **({"trigger_scan": {"flagged": sorted(scan_flagged), **scan_top}}
                                    if self.scan is not None else {}),
                                 **({"undo_test": {"flagged": sorted(undo_flagged), "agreement": agreements}}
                                    if self.undo_test else {}),
                                 **({"peer_test": {"flagged": sorted(peer_flagged), "mean": peer_mean}}
                                    if self.peer_test else {}),
                                 **({"own_test": {"flagged": sorted(own_flagged), "score": own_scores,
                                                  "jump": own_jumps}}
                                    if self.own_test else {}),
                                 **({"evidence_signals": {name: dict(t.evidence)
                                                          for name, t in self.signal_evidence.items()}}
                                    if self.signal_evidence else {}),
                                 **({"z_plus": z_plus_logged,
                                     "evidence_plus": dict(self.second_evidence.evidence)}
                                    if self.second_evidence is not None else {}),
                                 **({"shadow_z": shadow_z, "shadow_z_logged": shadow_z_logged,
                                     "shadow_z_signals": self.shadow_signals if shadow_z else {},
                                     "shadow_evidence": {c: self.shadow_evidence[c] for c in shadow_z}}
                                    if self.shadow_isolated else {})})

    def _shadow(self, to_global: dict[int, torch.Tensor], start: torch.Tensor, updates: list[torch.Tensor],
                scored: list[int], in_ref: torch.Tensor, clients: set[int], splits: dict[str, float]
                ) -> tuple[dict[int, float], dict[int, float]]:
        """Log only: each client isolated before this round, scored as one extra row next to the clients scored
        this round (they alone form the reference and the spread), its z folded and gated with this round's gap
        ratios, the lower of the signals, and its evidence carried on from its value at isolation. Nothing here
        changes a decision, so a run with it matches the same run without it."""
        acted, logged = {}, {}
        self.shadow_signals = {name: {} for name in splits}   # each signal's logged z, before folding and gates
        for c in sorted(clients):
            rows, ref = scored + [c], torch.cat([in_ref, torch.tensor([False])])
            ups = updates + [to_global[c] - start]
            best = None
            for name, split in splits.items():
                zl = self._signal_z(name, to_global, ups, rows, ref)[2][c]
                self.shadow_signals[name][c] = zl
                v = -abs(zl) if self.screen.two_sided else zl
                if self.screen.gap_gate > 0 and split < self.screen.gap_gate:
                    v = max(v, 0.0)
                elif self.screen.two_sided and self.screen.high_gate > 0 and split < self.screen.high_gate:
                    v = 0.0 if zl > 0 else v
                if best is None or v < best[0]:
                    best = (v, zl)
            assert best is not None
            acted[c], logged[c] = best
            e = self.shadow_evidence.get(c, self.evidence.evidence.get(c, 0.0))
            self.shadow_evidence[c] = self.evidence.decay * e + (1.0 - self.evidence.decay) * best[0]
        return acted, logged

    def _signal_z(self, signal: str, to_global: dict[int, torch.Tensor], updates: list[torch.Tensor],
                  scored: list[int], in_ref: torch.Tensor, screen: ScreenOptions | None = None
                  ) -> tuple[dict[int, float], dict[str, object], dict[int, float], dict[int, float]]:
        """One signal's scores, their statistics, the logged robust z and the z the cuts act on (one- or two-sided,
        zeroed on the bad side in rounds the gap gate does not open), under `screen` (default: this server's)."""
        screen = screen or self.screen
        if signal in ("probe_logits", "head_gap"):
            scores = self._probe_scores(to_global, scored, in_ref)
        else:
            scores = screening_scores(updates, self.global_defense.layout, self._masks(scored),
                                      replace(screen, signal=signal), reference_rows=in_ref)
        ref_scores = scores[in_ref]
        score_stats: dict[str, object] = {}
        if ref_scores.numel():
            med = ref_scores.median()
            mad = (ref_scores - med).abs().median()
            scale = max(1.4826 * float(mad), screen.relative_floor * abs(float(med)), screen.mad_floor)
            score_stats = {"median": float(med), "mad": float(mad), "scale": scale,
                           "relative_floor": screen.relative_floor * abs(float(med)),
                           "absolute_floor": screen.mad_floor, "reference_n": int(in_ref.sum())}
        if screen.shadow_reference and signal in ("weights", "shared", "critical", "root_head"):
            # Logged only (Phase 7): the same signal scored against another reference, for paired comparisons.
            shadow = screening_scores(updates, self.global_defense.layout, self._masks(scored),
                                      replace(screen, signal=signal, reference=screen.shadow_reference),
                                      reference_rows=in_ref)
            score_stats["shadow_scores"] = shadow.tolist()
            score_stats["shadow_gap_ratio"] = gap_ratio(shadow.tolist())
        raw_scores = dict(zip(scored, scores.tolist(), strict=True))
        zs = robust_z(scores, floor=screen.relative_floor, reference=ref_scores,
                      absolute_floor=screen.mad_floor)
        z_logged = {c: float(v) for c, v in zip(scored, zs.tolist(), strict=True)}
        z = one_sided(z_logged, screen.two_sided)
        split = gap_ratio(scores.tolist())
        score_stats["gap_ratio"] = split
        if screen.gap_gate > 0 and split < screen.gap_gate:
            z = {c: max(v, 0.0) for c, v in z.items()}   # no separate group this round: no bad evidence
        elif screen.two_sided and screen.high_gate > 0 and split < screen.high_gate:
            # The high side (clients unusually close to the others) only in rounds that split strongly, as with
            # colluding ALIE / Min-Max attackers; backdoor attackers and most honest outliers' flags differ (8.2).
            z = {c: (0.0 if z_logged[c] > 0 else v) for c, v in z.items()}
        return raw_scores, score_stats, z_logged, z

    def _probe_scores(self, uploads: dict[int, torch.Tensor], scored: list[int], in_ref: torch.Tensor
                      ) -> torch.Tensor:
        """Output-space scores on the uploaded models (what the server has), see rfl.defense.probe. probe_logits:
        cosine of each upload's probe logits to the coordinate median of the reference rows' logits. head_gap: the
        scalar gap itself (the screen's robust z handles scale)."""
        assert self.probe is not None
        outs = [probe_outputs(self.model, self.template, uploads[c], self.probe) for c in scored]
        if self.screen.signal == "head_gap":
            return torch.tensor([g for _, g in outs])
        logits = torch.stack([v for v, _ in outs])
        ref = coordinate_median(logits[in_ref.to(logits.device)])
        return F.cosine_similarity(logits, ref.unsqueeze(0), dim=1, eps=1e-10).cpu()

    def _group_z(self, updates: list[torch.Tensor], scored: list[int], isolated: set[int], in_ref: torch.Tensor,
                 round_idx: int) -> dict[int, float]:
        """Each parent's mean update (over its scored, not isolated members) against random groups of the same
        size (rfl.defense.screening.group_z)."""
        rows = {g: [i for i, c in enumerate(scored) if self.grouping.assignment[c] == g and c not in isolated]
                for g in self.parents}
        rows = {g: r for g, r in rows.items() if len(r) >= max(2, self.screen.min_group)}
        if not rows:
            return {}
        gen = torch.Generator().manual_seed(round_idx)
        gz = group_z(updates, self.global_defense.layout, self._masks(scored), self.screen, list(rows.values()),
                     reference_rows=in_ref, generator=gen)
        return {g: float(v) for g, v in zip(rows, gz.tolist(), strict=True)}

    def _align(self, updates: list[torch.Tensor], scored: list[int], isolated: set[int], in_ref: torch.Tensor,
               flagged: set[int]) -> dict[int, float]:
        """Members of each flagged parent: alignment z with the other members' shared deviation, against clients
        outside the parent (rfl.defense.screening.member_alignment)."""
        out: dict[int, float] = {}
        active = [i for i, c in enumerate(scored) if c not in isolated]
        for g in sorted(flagged):
            members = [i for i in active if self.grouping.assignment[scored[i]] == g]
            outside = [i for i in active if self.grouping.assignment[scored[i]] != g]
            za = member_alignment(updates, self.global_defense.layout, self._masks(scored), self.screen, members,
                                  outside, reference_rows=in_ref)
            out.update({scored[i]: float(v) for i, v in zip(members, za.tolist(), strict=True)})
        return out
