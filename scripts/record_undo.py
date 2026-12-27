"""Run a sweep and keep, for every round and client, other answers to "does this client undo the training?".

  python scripts/record_undo.py <sweep.yaml> <shard> <shards> <folder> [key=value ...]

The server's own decisions are not changed. For each run it writes <folder>/<run>.json: a list of {round of the
test, clients, and per client the cosine of its change of the shared root head with
  head    the head itself, centred over the classes (the score the undo test uses)
  others  the sum of the other clients' changes, each scaled to length 1
  median  the coordinate-wise median of all changes
  moved   the last change of the head on the server}.
It also keeps the changes themselves: <folder>/<run>/rNNN.pt with `heads` (clients x classes x features, half
precision, clients in the order of `clients`) and, from the first round of the undo test, `head`. About 5 MB per
round at 100 clients. Used for the late sign flip and the late honest classes (log 2026-12-27)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rfl.experiment.sweep as sweep  # noqa: E402
import rfl.server.fedhep_plus_server as server  # noqa: E402

rows: list[dict[str, list[float]]] = []
last: dict[str, torch.Tensor] = {}
raw: list[dict[str, torch.Tensor]] = []      # one per round
score, shares = server.head_agreement, server.energy_shares
run_experiment = sweep.run_experiment


def keep(heads: torch.Tensor) -> torch.Tensor:
    raw.append({"heads": heads.half().cpu()})
    return shares(heads)


def record(heads: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
    result = score(heads, head)
    raw[-1]["head"] = head.half().cpu()
    flat = heads.float().flatten(1)
    unit = torch.nn.functional.normalize(flat, dim=1)
    cos = torch.nn.functional.cosine_similarity
    row = {"head": result, "others": cos(unit, unit.sum(dim=0) - unit),
           "median": cos(flat, flat.sort(dim=0).values[(len(flat) - 1) // 2].unsqueeze(0))}
    if "head" in last:
        row["moved"] = cos(flat, (head - last["head"]).float().flatten().unsqueeze(0))
    last["head"] = head.clone()
    rows.append({k: [round(x, 4) for x in v.tolist()] for k, v in row.items()})
    return result


def run(config):  # noqa: ANN001, ANN201
    rows.clear()
    last.clear()
    raw.clear()
    result = run_experiment(config)
    if not config.plus.undo_test:       # a rival without the four tests
        return result
    tested = [d for d in result["diagnostics"] if d["undo_test"]["agreement"]]
    out = [{"round": d["round"], "clients": sorted(int(c) for c in d["undo_test"]["agreement"]), **r}
           for d, r in zip(tested, rows, strict=True)]
    name = f"{config.name}_s{config.run.seed}"
    (folder / f"{name}.json").write_text(json.dumps(out))
    (folder / name).mkdir(exist_ok=True)
    for d, r in zip(result["diagnostics"], raw, strict=True):
        clients = torch.tensor(sorted(int(c) for c in d["zero_sum"]["gaps"]))
        torch.save({"clients": clients, **r}, folder / name / f"r{d['round']:03d}.pt")
    return result


if __name__ == "__main__":
    folder = Path(sys.argv[4])
    folder.mkdir(parents=True, exist_ok=True)
    server.head_agreement, server.energy_shares, sweep.run_experiment = record, keep, run
    extra = {k: yaml.safe_load(v) for k, v in (x.split("=", 1) for x in sys.argv[5:])}
    sweep.run_sweep(yaml.safe_load(Path(sys.argv[1]).read_text()), extra=extra,
                    shard=(int(sys.argv[2]), int(sys.argv[3])))
