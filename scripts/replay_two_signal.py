"""What the two-signal options did before the fix of 2026-12-25, and which signal isolates whom (replay).

  python scripts/replay_two_signal.py outputs

Until 2026-12-25 the server wrote the union's lower z into the whole update's own z, so "both signals" meant the
critical layers alone in `plus.permanent: both`, `plus.rewind_agree` and `plus.sentence_single`. Every other option
reads the union z, which was right. From the logged raw scores (scripts/replay_screen.py) this script rebuilds both
signals and counts, for the runs that used these options:
  1. the tiered screen (acer_c28a, acer_c28b): clients isolated by the critical layers alone (as run) and by both;
  2. the two-signal rewind (guard_agree, guard_v2: gpu_c13, c13b, c14): rewinds as fired and as documented;
  3. the single-signal sentence (r3wc_ss, acer_c17): isolations made permanent as run and as documented;
and, for the candidate (unaffected), which signal had met the isolation rule when each client was isolated.
A client is not scored after its isolation, so the counts say what held up to that round, not what a rerun would
give. Every live isolation of 1 and of the candidate is reproduced exactly (checked). Writes
docs/results/two_signal_fix.json."""
from __future__ import annotations

import glob
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import replay_screen as rs  # noqa: E402

CANDIDATE = {"two_sided": False, "low_gate": 6.0, "high_gate": 20.0, "window": 5}   # window 5, gates 6 / 20
AGREE = 5       # rounds a two-signal flag lasts


def runs(out: Path, pattern: str) -> list[dict]:
    return [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(out / pattern / "metrics.json")))]


def first_isolation(m: dict) -> dict[int, int]:
    first: dict[int, int] = {}
    for d in m["diagnostics"]:
        for c in d["isolated"]:
            first.setdefault(c, d["round"])
    return first


def who(m: dict, c: int) -> str:
    return "attackers" if c in (m["attackers"] or []) else "honest"


def two_signal(m: dict, low: float, high: float, both: bool) -> list[set[int]]:
    """Per round, the clients flagged in one of their last AGREE scored rounds: by both signals (as documented) or,
    both False, by the critical layers alone (as run)."""
    def gated(z: float, gap: float) -> float:
        return z if z < 0 and gap >= low else -z if z > 0 and gap >= high else 0.0
    recent: dict[int, list[bool]] = {}
    out = []
    for r in rs.rounds(m):
        for c, z in r["zc"].items():
            bad = gated(z, r["gc"]) < -rs.E_CUT and (not both or gated(r["zw"][c], r["gw"]) < -rs.E_CUT)
            recent[c] = (recent.get(c, []) + [bad])[-AGREE:]
        out.append({c for c, v in recent.items() if any(v)})
    return out


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    res: dict = {}

    tier: Counter = Counter()
    for m in runs(out, "x19_a05__*__guard_w5g6h20_tier_s*"):
        live, rows = first_isolation(m), rs.rounds(m)
        whole, crit = (rs.replay(m, rows=rows, signals=(s,), **CANDIDATE) for s in "wc")
        assert live == crit, "the runs isolated on the critical layers alone"
        tier["runs"] += 1
        for c, r in live.items():
            tier[f"{who(m, c)} isolated as run"] += 1
            tier[f"{who(m, c)} isolated by both signals"] += whole.get(c, 99) <= r
    res["tiered screen (acer_c28a, acer_c28b)"] = dict(tier)

    signal: dict[str, Counter] = {}
    for cond in ("stealth3", "sleeper3", "onoff21"):
        n = signal[cond] = Counter()
        for m in runs(out, f"x19_a05__{cond}__guard_w5g6h20_s*"):
            live, rows = first_isolation(m), rs.rounds(m)
            assert live == rs.replay(m, rows=rows, **CANDIDATE), "the replay must reproduce the run"
            whole, crit = (rs.replay(m, rows=rows, signals=(s,), **CANDIDATE) for s in "wc")
            n["runs"] += 1
            for c, r in live.items():
                w, k = whole.get(c, 99) <= r, crit.get(c, 99) <= r
                n[f"{who(m, c)}: " + ("both" if w and k else "whole update" if w else "critical layers" if k
                                      else "neither alone")] += 1
    res["candidate: which signal had met the rule at each isolation"] = {k: dict(v) for k, v in signal.items()}

    for arm, gates in [("guard_agree", (8.0, 8.0)), ("guard_v2", (6.0, 20.0))]:
        n = Counter()
        for m in runs(out, f"gg*__{arm}_s*"):
            as_run, documented = (two_signal(m, *gates, both=b) for b in (False, True))
            before: set[int] = set()
            n["runs"] += 1
            for d, a, b in zip(m["diagnostics"], as_run, documented, strict=True):
                assert set(d["two_signal"]) == a, "the logged two-signal clients are those of the critical layers"
                new, before = set(d["isolated"]) - before, before | set(d["isolated"])
                n["rewinds as fired"] += d["rewind_target"] is not None
                n["rewinds as documented"] += bool(new & b)
                for c in new:
                    n[f"{who(m, c)} isolated"] += 1
                    n[f"{who(m, c)} two-signal as run"] += c in a
                    n[f"{who(m, c)} two-signal as documented"] += c in b
        res[f"two-signal rewind ({arm})"] = dict(n)

    n = Counter()
    for m in runs(out, "x17_a05__*__r3wc_ss_s*"):
        as_run, documented = (two_signal(m, 8.0, 8.0, both=b) for b in (False, True))
        before = set()
        n["runs"] += 1
        for d, a, b in zip(m["diagnostics"], as_run, documented, strict=True):
            for c in set(d["isolated"]) - before:
                n[f"{who(m, c)} isolations"] += 1
                n[f"{who(m, c)} permanent as run"] += c in a
                n[f"{who(m, c)} permanent as documented"] += c in b
            before = set(d["isolated"])
    res["single-signal sentence (r3wc_ss)"] = dict(n)

    (rs.ROOT / "docs" / "results" / "two_signal_fix.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
