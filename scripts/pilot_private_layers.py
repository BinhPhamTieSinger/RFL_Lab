"""Do distance rules find backdoor attackers through the private layers in standard personalized FL?

  python3 scripts/pilot_private_layers.py fedper 1 15      # model (fedper | fedbn), seed, rounds

No defence is applied. Multi-Krum, Bulyan and FLAME judge every round's uploads twice: whole models (private
layers included, as some simulators pass them on) and the shared layers only (what clients send). Runs on the CPU
and writes docs/results/pilot_private_layers_<model>_s<seed>.json."""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rfl.aggregation.multikrum import krum_scores  # noqa: E402
from rfl.attacks.backdoor import BackdoorAttack  # noqa: E402
from rfl.client.sgd import batches, cosine_lr  # noqa: E402
from rfl.data.cifar100 import load_cifar100  # noqa: E402
from rfl.data.clients import build_clients  # noqa: E402
from rfl.data.partition import make_partitioner  # noqa: E402
from rfl.defense.classic import bulyan_rule, flame_rule  # noqa: E402
from rfl.evaluation.backdoor import attack_success_rate  # noqa: E402
from rfl.experiment.registry import select_attackers_fixed  # noqa: E402
from rfl.experiment.runner import set_seed  # noqa: E402
from rfl.models.resnet9 import ResNet9  # noqa: E402

CLIENTS, ATTACKERS, SCHEDULE = 15, 3, 30        # SCHEDULE: rounds of the learning-rate schedule


def main() -> None:
    kind, seed, rounds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    torch.set_num_threads(1)
    set_seed(seed)
    x, y, xt, yt = load_cifar100(str(ROOT / "data"), 10000, 2000, seed, torch.device("cpu"))
    clients = build_clients(x, y, xt, yt, make_partitioner(0.5), CLIENTS, seed)
    bad = sorted(select_attackers_fixed(CLIENTS, ATTACKERS, seed))
    attack = BackdoorAttack(target=0, fraction=0.5, seed=seed)
    model = ResNet9().to(memory_format=torch.channels_last)
    start = {k: v.clone() for k, v in model.state_dict().items()}
    norms = {n for n, m in model.named_modules() if isinstance(m, torch.nn.BatchNorm2d)}

    def private(key: str) -> bool:
        return key.startswith("fc2") if kind == "fedper" else key.rsplit(".", 1)[0] in norms

    weights = [k for k, _ in model.named_parameters()]
    views = {"whole": weights, "shared": [k for k in weights if not private(k)]}
    own = {i: {k: v for k, v in start.items() if private(k)} for i in range(CLIENTS)}
    share = torch.tensor([float(c.num_train) for c in clients])
    share /= share.sum()
    shared, log = dict(start), []

    def flat(state: dict[str, torch.Tensor], keys: list[str]) -> torch.Tensor:
        return torch.cat([state[k].reshape(-1).float() for k in keys])

    def predict(client_id: int, images: torch.Tensor) -> torch.Tensor:
        model.load_state_dict({**shared, **own[client_id]})
        model.eval()
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            return model(images.to(memory_format=torch.channels_last)).float()

    for r in range(1, rounds + 1):
        t0, uploads = time.time(), []
        for i, c in enumerate(clients):
            model.load_state_dict({**shared, **own[i]})
            model.train()
            opt = torch.optim.SGD(model.parameters(), lr=cosine_lr(r, SCHEDULE, 0.05, 0.001), momentum=0.9,
                                  nesterov=True, weight_decay=1e-4)
            for xb, yb in batches(attack.poison_data(i, c) if i in bad else c, None, 5, 32):
                if len(xb) < 2:
                    continue
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    logits = model(xb.to(memory_format=torch.channels_last))
                F.cross_entropy(logits.float(), yb).backward()
                opt.step()
            uploads.append({k: v.clone() for k, v in model.state_dict().items()})
            own[i] = {k: v for k, v in uploads[i].items() if private(k)}
        row: dict[str, object] = {"round": r}
        for view, keys in views.items():
            base = flat(shared, keys)
            change = torch.stack([flat(u, keys) - base for u in uploads])
            krum = krum_scores(change, ATTACKERS)
            kept = {"multikrum": torch.topk(krum, CLIENTS - 2 * ATTACKERS, largest=False).indices.tolist(),
                    "bulyan": bulyan_rule(change, ATTACKERS).accepted,
                    "flame": flame_rule(change, base, 0.0, torch.Generator().manual_seed(0)).accepted}
            worst = [float(krum[i]) for i in bad]
            honest = [float(krum[i]) for i in range(CLIENTS) if i not in bad]
            row[view] = {n: {"attackers_in": len(set(ids) & set(bad)),
                             "honest_out": CLIENTS - ATTACKERS - len(set(ids) - set(bad))}
                         for n, ids in kept.items()}
            row[view]["chance"] = sum(a > h for a in worst for h in honest) / len(worst) / len(honest)
        for k in shared:
            shared[k] = (sum(share[i] * u[k] for i, u in enumerate(uploads)) if start[k].is_floating_point()
                         else uploads[0][k])
        if r % 5 == 0 or r == rounds:
            row["backdoor_success"] = attack_success_rate(predict, clients, attack.trigger, 0, frozenset(bad))
        log.append(row)
        out = ROOT / f"docs/results/pilot_private_layers_{kind}_s{seed}.json"
        out.write_text(json.dumps({"model": kind, "seed": seed, "attackers": bad, "rounds": log}, indent=0))
        print(kind, r, f"{time.time() - t0:.0f} s", row, flush=True)


if __name__ == "__main__":
    main()
