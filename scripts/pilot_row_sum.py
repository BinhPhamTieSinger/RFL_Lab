"""Is the exact row sum (report 12.2) a property of FedHEP or of softmax training? FedAvg with three networks.

  python3 scripts/pilot_row_sum.py 1       # seed; writes docs/results/pilot_row_sum_s1.json

Every client trains honestly; the edits are applied to copies of the uploads. The step count comes from the number
of images, epochs and batch size, which the server knows, so no batch norm counter is needed. Runs on the CPU."""
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rfl.client.sgd import batches  # noqa: E402
from rfl.core.types import ClientData  # noqa: E402
from rfl.data.cifar100 import load_cifar100  # noqa: E402
from rfl.data.clients import build_clients  # noqa: E402
from rfl.data.partition import make_partitioner  # noqa: E402
from rfl.defense.shared_target import decay_left  # noqa: E402
from rfl.experiment.runner import set_seed  # noqa: E402
from rfl.models.resnet9 import ResNet9  # noqa: E402

LR, MOMENTUM, DECAY, EPOCHS, BATCH = 0.01, 0.9, 1e-4, 5, 32


class SmallCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, 32, 5), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 5),
                                  nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(1600, 256), nn.ReLU())
        self.fc2 = nn.Linear(256, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.body(x))


class SmallViT(nn.Module):
    def __init__(self, dim: int = 96) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, dim, 4, 4)
        self.place = nn.Parameter(torch.zeros(1, 64, dim))
        layer = nn.TransformerEncoderLayer(dim, 4, 192, 0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.fc2 = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.body(self.patch(x).flatten(2).transpose(1, 2) + self.place).mean(1))


def train(model: nn.Module, data: ClientData, labels: torch.Tensor | None = None) -> int:
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, nesterov=True, weight_decay=DECAY)
    steps = 0
    for x, y in batches(data, labels, EPOCHS, BATCH):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        steps += 1
    return steps


def error(change: torch.Tensor, head: torch.Tensor, steps: int) -> float:
    expected = (decay_left(steps, LR, MOMENTUM, DECAY) - 1) * head.sum(0)
    return float((change.sum(0) - expected).norm() / (expected.norm() + 1e-3 * change.norm()))


def main() -> None:
    seed = int(sys.argv[1])
    torch.set_num_threads(1)
    set_seed(seed)
    x, y, xt, yt = load_cifar100(str(ROOT / "data"), 10000, 2000, seed, torch.device("cpu"))
    out = []
    networks = (("CNN", SmallCNN, 3), ("Vision transformer", SmallViT, 3), ("ResNet-9", ResNet9, 2))
    for name, build, rounds in networks:
        clients, model = build_clients(x, y, xt, yt, make_partitioner(0.1), 15, seed), build()
        share = torch.tensor([float(c.num_train) for c in clients])
        share /= share.sum()
        for r in range(1, rounds + 1):
            start = {k: v.clone() for k, v in model.state_dict().items()}
            head, uploads, changes = start["fc2.weight"], [], []
            for c in clients:
                model.load_state_dict(start)
                steps = train(model, c)
                assert steps == EPOCHS * math.ceil(c.num_train / min(BATCH, c.num_train))
                uploads.append({k: v.clone() for k, v in model.state_dict().items()})
                changes.append((uploads[-1]["fc2.weight"] - head, steps))
            model.load_state_dict(start)
            flipped = train(model, clients[0], 99 - clients[0].y_train)
            wrong = model.state_dict()["fc2.weight"] - head
            stack, g = torch.stack([d for d, _ in changes]), torch.Generator().manual_seed(r)
            mean, std = stack.mean(0), stack.std(0)
            edits = {"honest": list(stack), "sign flip x1.5": list(-1.5 * stack), "boost x5": list(5 * stack),
                     "shrunk x0.5": list(0.5 * stack), "inner product 0.5": [-0.5 * mean] * len(changes),
                     "ALIE z 0.43": [mean - 0.43 * std] * len(changes),
                     "noise": [d + 0.1 * d.std() * torch.randn(d.shape, generator=g) for d in stack]}
            row = {n: [error(d, head, k) for d, (_, k) in zip(ds, changes, strict=True)]
                   for n, ds in edits.items()}
            row["trained on flipped labels"] = [error(wrong, head, flipped)]
            out.append({"network": name, "round": r, "errors": row})
            print(name, r, {n: f"{min(v):.2g} to {max(v):.2g}" for n, v in row.items()}, flush=True)
            model.load_state_dict({k: sum(share[i] * u[k] for i, u in enumerate(uploads))
                                   if start[k].is_floating_point() else uploads[0][k] for k in start})
    target = ROOT / f"docs/results/pilot_row_sum_s{seed}.json"
    target.write_text(json.dumps({"seed": seed, "rows": out}, indent=0))


if __name__ == "__main__":
    main()
