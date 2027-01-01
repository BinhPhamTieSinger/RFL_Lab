"""FedHEP with LFighter (rfl.defense.lfighter) in its Global step. Everything else is as for the other published
rules (rfl.server.robust_fedhep_server): the accepted clients also make up their parents. LFighter reads the change
of the root head, the only output layer that every client shares and sends."""
from __future__ import annotations

from collections.abc import Sequence

import torch

from rfl.client.fedhep import FedHEPTrainer
from rfl.core.interfaces import Attack
from rfl.core.types import ClientData
from rfl.defense.classic import RuleResult
from rfl.defense.lfighter import lfighter_rule
from rfl.grouping.similarity import SimilarityGrouping
from rfl.models.resnet9 import MultiHeadResNet9
from rfl.server.robust_fedhep_server import RobustFedHEPServer


class LFighterServer(RobustFedHEPServer):
    def __init__(self, model: MultiHeadResNet9, clients: Sequence[ClientData], trainer: FedHEPTrainer,
                 grouping: SimilarityGrouping, attack: Attack | None = None,
                 attackers: frozenset[int] = frozenset()) -> None:
        super().__init__(model, clients, trainer, grouping, rule="median", attack=attack, attackers=attackers)
        self.rule = "lfighter"
        at, self.parts = 0, {}
        for name, v in self.template.items():
            self.parts[name], at = slice(at, at + v.numel()), at + v.numel()

    def _apply(self, stack: torch.Tensor, start: torch.Tensor, round_idx: int) -> RuleResult:
        weight = stack[:, self.parts["fc2_root.weight"]].view(len(stack), self.trainer.num_classes, -1)
        return lfighter_rule(stack[:, self.weights], weight, stack[:, self.parts["fc2_root.bias"]])
