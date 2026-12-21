"""Why FedHEP-Guard trades backdoor success against honest isolations (log 2026-12-21, report 8.2).

  python scripts/analyze_tradeoff.py outputs

GPU server runs only (CUDA, 30 rounds, seeds 42 / 123 / 7). Four measurements, one figure:

(a) Every plain or stealth backdoor run of every model with a logged exclusion: the share of attacker-rounds kept
    out of aggregation (left out this round or isolated), against whether backdoor success at round 30 is <= 5%.
(b) Union-screen runs (`r3wc`, logged scores, rounds 1-10): the share of honest clients a per-round cut on the
    screen's evidence (EMA 0.7 of the lower of the two signals' z) must keep out to keep 80% of attacker-rounds
    out;
    FLAME's own per-round share of honest clients left out, for comparison.
(c) Gap gate: share of rounds 1-10 in which either signal's gap ratio reaches 6, with no attack and under a
    backdoor;
    the same share for two independent samples of n Student-t(5) scores (no attack, no structure).
(d) Honest clients isolated per run with no attack: measured (gates 6 / 20, without and with rewind); simulated
    honest-only scores with the persistence measured in (b)'s runs; and a replay of the union screen in which only
    clients both signals flag are isolated for good (`two_tier`, the rest left out round by round).

Writes docs/figures/tradeoff_causes.png and docs/results/tradeoff_causes.json.
"""
from __future__ import annotations

import glob
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_spec = importlib.util.spec_from_file_location("replay_screen", Path(__file__).with_name("replay_screen.py"))
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)
pr = rs.pr
plt = pr.plt
NS = (15, 20, 30, 50)
DECAY, CUT, PATIENCE = 0.7, 1.5, 3


def _last(m: dict) -> dict:
    return m["history"][-1]


def exclusion_vs_success(out: Path) -> list[dict]:
    """(a) One row per plain / stealth backdoor run with a logged exclusion."""
    rows = []
    for p in sorted(glob.glob(str(out / "gg*__backdoor*" / "metrics.json")) +
                    glob.glob(str(out / "gg*__stealth*" / "metrics.json"))):
        name = Path(p).parent.name
        if "burst" in name or "sleeper" in name:
            continue
        m = json.loads(Path(p).read_text())
        bad = set(m.get("attackers") or [])
        if not bad or m.get("device") != "cuda":
            continue
        diags, det = m.get("diagnostics") or [], m.get("detection") or []
        if diags and isinstance(diags[0], dict) and "isolated" in diags[0]:
            shares = [len((set(d.get("excluded", [])) | set(d["isolated"]) | set(d.get("left_out", []))) & bad)
                      / len(bad) for d in diags]
            source = "screen"
        elif det and "flagged" in det[0]:
            shares = [len(set(d["flagged"]) & bad) / len(bad) for d in det]
            source = "rule"
        else:
            continue
        model = name.split("__")[2].rsplit("_s", 1)[0]
        rows.append({"run": name, "model": model, "source": source, "out": float(np.mean(shares)),
                     "asr": float(_last(m)["asr"])})
    return rows


def logistic(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    def nll(b):
        z = b[0] + b[1] * x
        return float(np.sum(np.logaddexp(0, z) - y * z))
    b = minimize(nll, [0.0, 1.0]).x
    return float(b[0]), float(b[1])


def union_rows(runs) -> dict:
    return {name: rs.rounds(m) for name, m in runs}


def price(runs, rows) -> dict:
    """(b) Honest share out per round for 80% of attacker-rounds out, on EMA evidence, rounds 1-10."""
    att: dict = defaultdict(list)
    hon: dict = defaultdict(list)
    for name, m in runs:
        kind = rs.kind(name)
        cond = name.split("__")[1]
        if kind not in ("backdoor", "clean") or "burst" in cond or "sleeper" in cond:
            continue
        n, bad, ev = int(name[2:4]), set(m["attackers"]), {}
        for r in rows[name][:10]:
            for c in r["zw"]:
                v = min(r["zw"][c], r["zc"].get(c, 0.0), 0.0)
                ev[c] = DECAY * ev.get(c, 0.0) + (1 - DECAY) * v
                if kind == "backdoor" and c in bad:
                    att[n].append(ev[c])
                elif kind == "clean":
                    hon[n].append(ev[c])
    res = {}
    for n in NS:
        thr = float(np.quantile(att[n], 0.8))
        res[n] = {"threshold": thr, "honest_out": float(np.mean(np.asarray(hon[n]) <= thr)),
                  "attacker_rounds": len(att[n]), "honest_rounds": len(hon[n])}
    return res


def flame_honest_out(out: Path) -> dict:
    vals: dict = defaultdict(list)
    for p in glob.glob(str(out / "gg*__clean__flame_s*" / "metrics.json")):
        m = json.loads(Path(p).read_text())
        n = len(m["client_train_sizes"])
        vals[n].append(np.mean([len(d["flagged"]) / n for d in m["detection"]]))
    return {n: float(np.mean(v)) for n, v in vals.items() if n in NS}


def gate(runs, rows, reps: int = 20000, seed: int = 0) -> dict:
    """(c) Share of rounds 1-10 with either signal's gap ratio >= 6; null: two independent t(5) samples."""
    obs: dict = defaultdict(list)
    for name, _ in runs:
        kind = rs.kind(name)
        cond = name.split("__")[1]
        if kind not in ("backdoor", "clean") or "burst" in cond or "sleeper" in cond:
            continue
        for r in rows[name][:10]:
            obs[(int(name[2:4]), kind)].append(r["gw"] >= 6 or r["gc"] >= 6)
    rng = np.random.default_rng(seed)
    res = {}
    for n in NS:
        x = np.sort(rng.standard_t(5, (reps, 2, n)), axis=2)
        g = np.diff(x, axis=2)
        ratio = g.max(axis=2) / np.median(g, axis=2)
        res[n] = {"clean": float(np.mean(obs[(n, "clean")])), "backdoor": float(np.mean(obs[(n, "backdoor")])),
                  "null_t5": float(np.mean((ratio >= 6).any(axis=1)))}
    return res


def persistence(runs, rows) -> dict:
    """Lag-1 autocorrelation and share of z variance between clients, honest clients, no attack, per signal."""
    acc: dict = defaultdict(lambda: defaultdict(list))
    for name, _ in runs:
        if rs.kind(name) != "clean":
            continue
        n = int(name[2:4])
        for sig in ("zw", "zc"):
            clients = sorted({c for r in rows[name] for c in r[sig]})
            z = np.array([[r[sig].get(c, np.nan) for c in clients] for r in rows[name]], dtype=float).clip(-20, 20)
            lag = [np.corrcoef(col[~np.isnan(col)][:-1], col[~np.isnan(col)][1:])[0, 1]
                   for col in z.T if np.sum(~np.isnan(col)) > 8]
            acc[n][sig + "_lag1"].append(float(np.nanmean(lag)))
            acc[n][sig + "_icc"].append(float(np.nanvar(np.nanmean(z, axis=0)) / np.nanvar(z)))
    return {n: {k: float(np.mean(v)) for k, v in d.items()} for n, d in acc.items()}


def _sim_scores(rng, n, rounds, icc, lag, dof=5):
    offset = rng.standard_normal(n) * np.sqrt(icc)
    e, out = np.zeros(n), []
    for _ in range(rounds):
        e = lag * e + np.sqrt(1 - lag ** 2) * rng.standard_t(dof, n) / np.sqrt(dof / (dof - 2))
        out.append(offset + np.sqrt(1 - icc) * e)
    return np.array(out)


def _robust_z(x):
    med = np.median(x)
    return (x - med) / (1.4826 * np.median(np.abs(x - med)))


def _gap(x):
    g = np.diff(np.sort(x))
    return g.max() / np.median(g)


def simulate_isolations(per: dict, reps: int = 300, seed: int = 1) -> dict:
    """(d) Honest-only scores with measured persistence through the union screen, gates 6 / 20, 30 rounds."""
    rng = np.random.default_rng(seed)
    res = {}
    for n in NS:
        p = per[n]
        counts = []
        for _ in range(reps):
            sigs = [_sim_scores(rng, n, 30, p["zw_icc"], p["zw_lag1"]),
                    _sim_scores(rng, n, 30, p["zc_icc"], p["zc_lag1"])]
            ev, streak, iso = np.zeros(n), np.zeros(n, int), np.zeros(n, bool)
            for t in range(30):
                v = np.zeros(n)
                for s in sigs:
                    z, g = _robust_z(s[t]), _gap(s[t])
                    vv = np.where((z < 0) & (g >= 6), z, 0.0)
                    vv = np.where((z > 0) & (g >= 20), -z, vv)
                    v = np.minimum(v, vv)
                v[iso] = 0.0
                ev = DECAY * ev + (1 - DECAY) * v
                streak = np.where(v < -CUT, streak + 1, 0)
                iso |= (ev < -CUT) & (streak >= PATIENCE)
            counts.append(iso.sum())
        res[n] = float(np.mean(counts))
    return res


def two_tier(rows, both: bool = True) -> set:
    """Replay: isolate for good only when both signals' EMA evidence is below -1.5 (with 3 bad rounds in a row on
    either); `both=False` is the union screen without its gates."""
    ew, ec, sw, sc, perm = {}, {}, {}, {}, set()
    for r in rows:
        for c in r["zw"]:
            if c in perm:
                continue
            w, x = min(r["zw"][c], 0.0), min(r["zc"].get(c, 0.0), 0.0)
            ew[c] = DECAY * ew.get(c, 0.0) + (1 - DECAY) * w
            ec[c] = DECAY * ec.get(c, 0.0) + (1 - DECAY) * x
            sw[c] = sw.get(c, 0) + 1 if w < -CUT else 0
            sc[c] = sc.get(c, 0) + 1 if x < -CUT else 0
            low = (ew[c] < -CUT and ec[c] < -CUT) if both else min(ew[c], ec[c]) < -CUT
            if low and max(sw[c], sc[c]) >= PATIENCE:
                perm.add(c)
    return perm


def measured_isolations(out: Path, model: str) -> dict:
    vals: dict = defaultdict(list)
    for p in glob.glob(str(out / f"gg*__clean__{model}_s*" / "metrics.json")):
        m = json.loads(Path(p).read_text())
        vals[len(m["client_train_sizes"])].append(len(m["diagnostics"][-1]["isolated"]))
    return {n: float(np.mean(v)) for n, v in vals.items() if n in NS}


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    runs = rs.load(out)
    rows = union_rows(runs)
    ex = exclusion_vs_success(out)
    scr = [r for r in ex if r["source"] == "screen"]
    b0, b1 = logistic(np.array([r["out"] for r in scr]), np.array([r["asr"] <= 5 for r in scr], dtype=float))
    per = persistence(runs, rows)
    res = {
        "exclusion": {"runs": len(ex), "screen_runs": len(scr), "logit": [b0, b1],
                      "out_for_50pct_held": -b0 / b1, "out_for_90pct_held": (np.log(9) - b0) / b1, "rows": ex},
        "price": price(runs, rows), "flame_honest_out": flame_honest_out(out), "gate": gate(runs, rows),
        "persistence": per, "simulated_isolations": simulate_isolations(per),
        "measured_isolations": {m: measured_isolations(out, m) for m in ("r3wc_g6h20", "guard_g6h20")},
    }
    tt: dict = defaultdict(lambda: defaultdict(list))
    for name, m in runs:
        cond = name.split("__")[1]
        if rs.kind(name) == "clean":
            tt["clean"][int(name[2:4])].append(len(two_tier(rows[name])))
        elif cond.startswith(("backdoor", "stealth")) and "burst" not in cond and "sleeper" not in cond:
            bad = set(m["attackers"])
            tt["caught"][int(name[2:4])].append(len(two_tier(rows[name]) & bad) / len(bad))
    res["two_tier"] = {"honest_per_run": {n: float(np.mean(v)) for n, v in tt["clean"].items()},
                       "attackers_isolated": {n: float(np.mean(v)) for n, v in tt["caught"].items()}}
    (ROOT / "docs" / "results" / "tradeoff_causes.json").write_text(json.dumps(res, indent=1, default=float))
    plt.close(figure(res))


def _k(d: dict) -> dict:
    """Integer keys (the JSON file stores them as strings)."""
    return {int(k): v for k, v in d.items()}


def figure(res: dict):
    pr.style()
    res = {**res, "price": _k(res["price"]), "flame_honest_out": _k(res["flame_honest_out"]),
           "gate": _k(res["gate"]),
           "simulated_isolations": _k(res["simulated_isolations"]),
           "measured_isolations": {m: _k(v) for m, v in res["measured_isolations"].items()},
           "two_tier": {k: _k(v) for k, v in res["two_tier"].items()}}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), gridspec_kw={"hspace": 0.62, "wspace": 0.34})
    ex = res["exclusion"]
    ax = axes[0, 0]
    bins = np.array([0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001])
    for source, marker, color, label in (("screen", "o", pr.SLOT[0], "screen models"),
                                         ("rule", "s", pr.SLOT[1], "established rules")):
        rows = [r for r in ex["rows"] if r["source"] == source and r["out"] > 0]
        x = np.array([r["out"] for r in rows])
        y = np.array([r["asr"] <= 5 for r in rows], dtype=float)
        idx = np.digitize(x, bins) - 1
        xs, ys, ns = [], [], []
        for b in range(len(bins) - 1):
            if np.sum(idx == b) >= 5:
                xs.append(x[idx == b].mean())
                ys.append(100 * y[idx == b].mean())
                ns.append(int(np.sum(idx == b)))
        ax.plot(xs, ys, marker=marker, color=color, lw=1, ms=4, label=label)
    grid = np.linspace(0, 1, 101)
    b0, b1 = ex["logit"]
    ax.plot(grid, 100 / (1 + np.exp(-(b0 + b1 * grid))), color=pr.INK2, lw=0.8, ls=":")
    ax.set_xlabel("attacker-rounds kept out of aggregation")
    ax.set_ylabel("backdoor runs held (%)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title(f"Held once about {ex['out_for_90pct_held']:.0%} of attacker\nrounds are kept out "
                 "(dotted: fit)", fontsize=8)
    ax.legend(fontsize=6.5, loc="upper left")
    ax.margins(0.04)

    ax = axes[0, 1]
    ns = list(NS)
    ax.bar(np.arange(4) - 0.18, [100 * res["price"][n]["honest_out"] for n in ns], 0.34, color=pr.SLOT[0],
           label="our screen, 80% of attacker-rounds out")
    fl = res["flame_honest_out"]
    ax.bar(np.arange(4) + 0.18, [100 * fl.get(n, np.nan) for n in ns], 0.34, color=pr.SLOT[1],
           label="FLAME, as run")
    ax.set_xticks(range(4), [f"{n}" for n in ns])
    ax.set_xlabel("clients")
    ax.set_ylabel("honest out per round (%)")
    ax.set_title("The price of that exclusion in honest clients\n(rounds 1-10, no attack)", fontsize=8)
    ax.legend(fontsize=6.5, loc="upper left")
    ax.set_ylim(0, 62)

    ax = axes[1, 0]
    g = res["gate"]
    for key, marker, color, label in (("clean", "o", pr.SLOT[0], "no attack"),
                                      ("backdoor", "s", pr.SLOT[1], "backdoor"),
                                      ("null_t5", "^", pr.INK2, "random scores (no structure)")):
        ax.plot(ns, [100 * g[n][key] for n in ns], marker=marker, color=color, lw=1, ms=4, label=label)
    ax.set_xlabel("clients")
    ax.set_ylabel("rounds gate 6 opens (%)")
    ax.set_ylim(0, 105)
    ax.set_title("The gap gate does not see the backdoor:\nit opens as often with no attack", fontsize=8)
    ax.legend(fontsize=6.5, loc="lower right")

    ax = axes[1, 1]
    mi = res["measured_isolations"]
    for vals, marker, color, label in ((mi["guard_g6h20"], "o", pr.SLOT[0], "FedHEP-Guard 6 / 20"),
                                       (mi["r3wc_g6h20"], "D", pr.SLOT[2], "union screen 6 / 20"),
                                       (res["simulated_isolations"], "^", pr.INK2, "simulated random scores"),
                                       (res["two_tier"]["honest_per_run"], "s", pr.SLOT[1],
                                        "replay: two-signal only")):
        ax.plot(ns, [vals.get(n, np.nan) for n in ns], marker=marker, color=color, lw=1, ms=4, label=label)
    ax.set_xlabel("clients")
    ax.set_ylabel("honest clients isolated per run")
    ax.set_title("Isolations grow with clients even for random\nscores; two-signal permanence removes most",
                 fontsize=8)
    ax.legend(fontsize=6.5, loc="upper left")
    ax.set_ylim(-0.8, 26)
    for a, letter in zip(axes.flat, "abcd", strict=True):
        a.text(-0.27, 1.08, letter, transform=a.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(ROOT / "docs" / "figures" / "tradeoff_causes.png", dpi=200, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    main()
