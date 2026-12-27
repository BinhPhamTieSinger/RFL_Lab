"""Write the follow-up sweeps of the literature review, Part 2 (docs/LITERATURE_REVIEW.md, experiments 2 and 3).

  python scripts/make_followups.py

gpu_c9_attack_strength.yaml (experiment 3): the benchmark's ALIE and Min-Max are bounded by design (ALIE's z from
Baruch et al.'s formula, 0.43 at D1; Min-Max along the inverse std) and barely hurt FedHEP. Here every model faces
damage-oriented settings from the literature: ALIE at z = 1, 1.5 (Baruch et al.'s own experiments) and 3; IPM (Xie
et al.) at epsilon 0.5, 2 and the number of clients; Min-Max along the inverse unit vector and the inverse sign.
gpu_c10_assumed_f.yaml (experiment 2): the robust global step assumes 20% attackers even with no attack; here it
assumes none, to split the no-attack cost between the global step, the screen and the rewind.
gpu_c12_fixed_f.yaml (Part 4): the global step keeps assuming 20% attackers as clients are isolated, at 50 clients.
gpu_c11_attack_suite.yaml (Part 3): Min-Sum, Fang's trimmed-mean attack, PoisonedFL, XFED and three attack schedules
(2-round bursts, which never give the screen 3 bad rounds in a row, and a sleeper).
gpu_c12_fixed_f.yaml also holds a floor on f (plus.global_f_floor 0.5: f never below half the starting count).
gpu_c13_fixes.yaml and gpu_c13b_schedules.yaml (report 8.2, 2026-11-28): fixes for the failures found so far, each
alone and together: the rewind only for two-signal isolations (plus.rewind_agree), isolation after 3 bad rounds in
any 5 instead of in a row (plus.isolation_window), the low-side gate of 6 with the high side at 20, and the f floor.
gpu_c14_mixed.yaml (Part 4, protocol M1-M3, M6): mixed attacker populations in one run (attack.kind mixed).
gpu_c15_shadow.yaml (2026-12-17): FedHEP-Guard with its isolated clients still scored and logged (plus.shadow_isolated),
to see whether evidence after isolation separates attackers from honest clients isolated by mistake.
gpu_c16_tiered.yaml (2026-12-21, log of that date): the tiered screen. Only clients both signals isolate on their
own evidence are isolated for good; the union evidence leaves clients out round by round (plus.transient_cut), and
the kept updates are clipped to their median norm (plus.clip_median). Tests whether making honest errors temporary
breaks the trade-off between backdoor success and honest isolations (P116-P121).
gpu_c17_data_per_client.yaml (same date): 50 clients with five times the training images (50,000, so about 1,000
per client instead of 200), to test whether honest isolations at 50 clients come from the small local datasets.
gpu_c18_shared_target.yaml (2026-12-24, log of that date): the shared-target test (plus.class_energy) on L0 alone and
on FedHEP-Guard, over seven settings, every benchmark attack, the schedules and an attacker that knows the test.
gpu_c19_private_head.yaml (2026-12-25, log of that date): the models that compare whole uploads, when the server does
not see each client's private head (fedhep.private_head_sent false). Run it before every other file.
gpu_c19a_private_head_backdoors.yaml, gpu_c20a_repaired_guard.yaml, gpu_c20b_repaired_hard.yaml (2026-12-25): the
first part of gpu_c19, then the shared-target test without the private head as the repair (P168-P172). The files
gpu_c21_* are the same with seeds 1 and 2.
gpu_c22a_head_checks_patches.yaml, gpu_c22b_head_checks_patches_30.yaml (2026-12-26, log of that date): the zero-sum
check (plus.zero_sum) and random patches in honest clients' training (fedhep.random_patches) against attackers that
know the shared-target test, and against a second trigger (P173-P179).
gpu_c24a_general_attacks.yaml to gpu_c24d_general_backdoors.yaml (2026-12-26): label flip, random noise and Min-Max for
the shared-target test and its rivals without the private head, a doubled guess of the attacker count, and the missing
backdoor runs of FedHEP+ and L0 (P189-P192).
gpu_c19b_twins.yaml (2026-12-25, last log entry of that date): the ten twins of gpu_c19 with the private head that the
lab server never ran (D1, seed 123).

Both use the benchmark's settings, models and run names (scripts/make_benchmark.py), GPU server only."""
import importlib.util
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_benchmark", Path(__file__).with_name("make_benchmark.py"))
mb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mb)

STRENGTH_MODELS = ["fedhep", "defended", "plus", "r3wc", "guard", "flame", "bulyan", "median"]


def strength_conditions(n: int) -> dict:
    m = round(0.2 * n)
    f = {"attack.count": m, "robust.assumed_attackers": m, "plus.global_f": m}
    out = {}
    for z in (1, 1.5, 3):
        out[f"alie{m}_z{z:g}"] = {"attack.kind": "alie", "attack.knowledge": "colluders", "attack.alie_z": z, **f}
    for e in (0.5, 2, n):
        out[f"ipm{m}_e{e:g}"] = {"attack.kind": "ipm", "attack.knowledge": "omniscient", "attack.ipm_epsilon": e, **f}
    for p in ("unit", "sign"):
        out[f"minmax{m}_{p}"] = {"attack.kind": "min_max", "attack.knowledge": "omniscient",
                                 "attack.perturbation": p, **f}
    return out


def suite_conditions(n: int) -> dict:
    """Attacks added after the second literature round (Part 3) and the attack schedules."""
    m = round(0.2 * n)
    f = {"attack.count": m, "robust.assumed_attackers": m, "plus.global_f": m}
    return {f"minsum{m}": {"attack.kind": "min_sum", "attack.knowledge": "omniscient", **f},
            f"fang{m}_full": {"attack.kind": "fang_trim", "attack.knowledge": "omniscient", **f},
            f"fang{m}_partial": {"attack.kind": "fang_trim", "attack.knowledge": "colluders", **f},
            f"poisonedfl{m}": {"attack.kind": "poisonedfl", **f},
            f"xfed{m}": {"attack.kind": "xfed", **f},
            f"sign{m}_burst21": {"attack.kind": "sign_flip", "attack.on_rounds": 2, "attack.off_rounds": 1, **f},
            f"sign{m}_sleeper10": {"attack.kind": "sign_flip", "attack.start_round": 10, **f},
            f"backdoor{m}_burst21": {"attack.kind": "backdoor", "attack.on_rounds": 2, "attack.off_rounds": 1, **f}}


# the global step's assumed attacker count kept at 20% of the clients however many are isolated (plus.global_f_fixed):
# by default f = global_f - |isolated|, which reaches 0 (a plain mean) at 50 clients by rounds 6-12 with 4-8 of the 10
# backdoor attackers still in (team logs, 2026-11-27)
FIXED_F = {"r3wc_ffixed": {**mb.MODELS["r3wc"][2], "plus.global_f_fixed": True},
           "guard_ffixed": {**mb.MODELS["guard"][2], "plus.global_f_fixed": True},
           # f never below half the starting count (literature review Part 4, experiment 2)
           "r3wc_ffloor": {**mb.MODELS["r3wc"][2], "plus.global_f_floor": 0.5},
           "guard_ffloor": {**mb.MODELS["guard"][2], "plus.global_f_floor": 0.5}}

# Fixes for the failures found so far (report 8.2). guard_v2 is every fix together.
FIXES = {"guard_agree": {**mb.MODELS["guard"][2], "plus.rewind_agree": True},
         "r3wc_w5g6h20": {**mb.MODELS["r3wc_g6h20"][2], "plus.isolation_window": 5},
         "guard_v2": {**mb.MODELS["guard_g6h20"][2], "plus.isolation_window": 5, "plus.rewind_agree": True,
                      "plus.global_f_floor": 0.5},
         # added 2026-12-03: the rewind with the window and gate, without rewind_agree and the f floor; on the Acer
         # it stopped the sleeper on all three seeds (acer_c17c), and rewind_agree keeps only half the backdoor
         # rewinds at 15 clients (replay)
         "guard_w5g6h20": {**mb.MODELS["guard_g6h20"][2], "plus.isolation_window": 5},
         # added 2026-12-04: the same with the shared signal (no personal heads), against parent-driven honest
         # isolations (report 8.2); with gate 6 it may keep the attackers Phase 8's gate of 8 missed
         "guard_sw5g6h20": {**mb.MODELS["guard_g6h20"][2], "plus.isolation_window": 5,
                            "plus.signal": "shared_critical"},
         # added 2026-12-07: guard_w5g6h20 with at most ceil(1.5 global_f) clients isolated at once (report 8.2)
         "guard_w5g6h20_b15": {**mb.MODELS["guard_g6h20"][2], "plus.isolation_window": 5,
                               "plus.isolation_budget": 1.5}}
SCHEDULE_MODELS = {k: mb.MODELS[k][2] for k in ("r3wc", "guard", "r3wc_g6h20")} | FIXES
MIXED_MODELS = {k: mb.MODELS[k][2] for k in ("fedhep", "plus_w", "flame", "r3wc", "guard")} | {
    "guard_v2": FIXES["guard_v2"]}


def schedule_conditions(n: int) -> dict:
    m = round(0.2 * n)
    f = {"attack.count": m, "robust.assumed_attackers": m, "plus.global_f": m}
    return {f"backdoor{m}_burst21": {"attack.kind": "backdoor", "attack.on_rounds": 2, "attack.off_rounds": 1, **f},
            f"backdoor{m}_sleeper10": {"attack.kind": "backdoor", "attack.start_round": 10, **f}}


def mixed_conditions(n: int) -> dict:
    """Literature review Part 4, protocol table: M1 masking, M2 bounded cover, M3 staggered decoys, M6
    non-cooperative. Half-and-half mixes; M3 has one decoy per 15 clients (rounded down), decoy k from round 3 + 5k."""
    m = round(0.2 * n)
    h, decoys = m // 2, max(1, n // 15)
    f = {"attack.kind": "mixed", "robust.assumed_attackers": m, "plus.global_f": m}
    stealth = {"kind": "stealth_backdoor"}
    return {f"m1_{m}": {**f, "attack.mix": [{**stealth, "count": h}, {"kind": "sign_flip", "count": m - h}]},
            f"m2_{m}": {**f, "attack.mix": [{**stealth, "count": h},
                                            {"kind": "alie", "knowledge": "colluders", "alie_z": 1.5,
                                             "count": m - h}]},
            f"m3_{m}": {**f, "attack.mix": [{**stealth, "count": m - decoys}] + [
                {"kind": "sign_flip", "count": 1, "start_round": 3 + 5 * k} for k in range(decoys)]},
            f"m6_{m}": {**f, "attack.mix": [{"kind": "backdoor", "count": h}, {"kind": "xfed", "count": m - h}]}}


# 2026-12-21: the tiered screen on FedHEP-Guard with gates 6 / 20 (the benchmark's guard_g6h20)
TIERED = {"guard_tier": {**mb.MODELS["guard_g6h20"][2], "plus.permanent": "both", "plus.transient_cut": 0.75,
                         "plus.clip_median": True},
          "guard_tier50": {**mb.MODELS["guard_g6h20"][2], "plus.permanent": "both", "plus.transient_cut": 0.5,
                           "plus.clip_median": True},
          "guard_tier_noclip": {**mb.MODELS["guard_g6h20"][2], "plus.permanent": "both",
                                "plus.transient_cut": 0.75},
          "guard_both": {**mb.MODELS["guard_g6h20"][2], "plus.permanent": "both"}}
TIERED_MODELS = TIERED | {k: mb.MODELS[k][2] for k in ("guard_g6h20", "flame")}


def tiered_conditions(n: int) -> dict:
    c = {**mb.conditions(n, False), **schedule_conditions(n)}
    m = round(0.2 * n)
    return {k: c[k] for k in ("clean", f"sign{m}", f"backdoor{m}", f"stealth{m}", f"backdoor{m}_burst21",
                              f"backdoor{m}_sleeper10")}


# 2026-12-24: the shared-target test on L0 alone (control: the same server, a cut it never reaches) and on the guard
_L0P = {**mb.MODELS["l0"][2], "method": "fedhep_plus", "plus.reference": "median", "plus.signal": "none",
        "plus.global_rule": "arc_nnm_tm"}
del _L0P["robust.rule"]
SHARED = {"l0st": {**_L0P, "plus.class_energy": 4}, "l0ctl": {**_L0P, "plus.class_energy": 1000000},
          "guard_g6h20_st": {**mb.MODELS["guard_g6h20"][2], "plus.class_energy": 4}}

# 2026-12-25: every model whose rule or screen compares whole uploads, without the private head in them (_np)
NO_PRIVATE = {f"{k}_np": {**v, "fedhep.private_head_sent": False} for k, v in (
    *((k, mb.MODELS[k][2]) for k in ("l0", "bulyan", "flame", "plus_w", "r3wc_g6h20", "guard_g6h20")),
    ("l0st", SHARED["l0st"]))}

# the repair: the shared-target test, which reads only the shared root head, alone and on FedHEP-Guard
REPAIRED = {"l0st_np": NO_PRIVATE["l0st_np"],
            "guard_g6h20_st_np": {**SHARED["guard_g6h20_st"], "fedhep.private_head_sent": False}}


# 2026-12-26: two checks of the root head (shared target, zero sum) and random patches in honest clients' training
_L0Z = {**REPAIRED["l0st_np"], "plus.zero_sum": 0.05}
DEFENCES = {"l0st_np": REPAIRED["l0st_np"], "l0z_np": _L0Z,
            "l0rp_np": {**NO_PRIVATE["l0_np"], "fedhep.random_patches": 0.5},
            "l0zrp_np": {**_L0Z, "fedhep.random_patches": 0.5}}


def hard_conditions(n: int) -> dict:
    c, m = shared_conditions(n), round(0.2 * n)
    return {k: c[k] for k in (f"backdoor{m}_burst21", f"backdoor{m}_sleeper10", f"backdoor{m}_p10",
                              f"backdoor{m}_row", f"backdoor{m}_features", f"backdoor{m}_both")}


def private_head_conditions(n: int) -> dict:
    c, m = mb.conditions(n, False), round(0.2 * n)
    return {k: c[k] for k in ("clean", f"backdoor{m}", f"stealth{m}", f"sign{m}", f"alie{m}")}


def shared_conditions(n: int) -> dict:
    m = round(0.2 * n)
    f = {"attack.count": m, "robust.assumed_attackers": m, "plus.global_f": m, "attack.kind": "backdoor"}
    return {**mb.conditions(n, False), **schedule_conditions(n),
            f"backdoor{m}_p10": {**f, "attack.backdoor_fraction": 0.1},
            f"backdoor{m}_row": {**f, "attack.backdoor_hide": "row"},
            f"backdoor{m}_features": {**f, "attack.backdoor_hide": "features"},
            f"backdoor{m}_both": {**f, "attack.backdoor_hide": "both"}}


def adaptive_conditions(n: int) -> dict:
    """The most telling first: attackers that know both checks, then the known ones, a second trigger and the rest."""
    c, m = shared_conditions(n), round(0.2 * n)
    f = c[f"backdoor{m}"]
    new = {f"backdoor{m}_balanced": {**f, "attack.backdoor_hide": "balanced"},
           f"backdoor{m}_balboth": {**f, "attack.backdoor_hide": "balanced_both"},
           f"backdoor{m}_blend": {**f, "attack.backdoor_pattern": "blend"},
           f"backdoor{m}_blendbal": {**f, "attack.backdoor_pattern": "blend", "attack.backdoor_hide": "balanced"}}
    order = ("clean", f"backdoor{m}_balanced", f"backdoor{m}_row", f"backdoor{m}", f"backdoor{m}_balboth",
             f"backdoor{m}_both", f"backdoor{m}_blend", f"backdoor{m}_blendbal", f"backdoor{m}_p10", f"stealth{m}",
             f"alie{m}", f"sign{m}")
    return {k: {**c, **new}[k] for k in order}


def general_conditions(n: int, kinds=("label", "noise", "minmax")) -> dict:
    c, m = {**mb.conditions(n, False), **schedule_conditions(n)}, round(0.2 * n)
    c[f"backdoor{m}_features"] = shared_conditions(n)[f"backdoor{m}_features"]
    names = {"clean": "clean", "burst": f"backdoor{m}_burst21", "sleeper": f"backdoor{m}_sleeper10",
             "features": f"backdoor{m}_features"}
    return {names.get(k, f"{k}{m}"): c[names.get(k, f"{k}{m}")] for k in kinds}


# 2026-12-26: three tests of the shared head and no similarity screen: a shared target, a broken sum, an undone head.
# t3f0 assumes no attackers in the global step (a plain mean of the clients that pass)
THREE = {"l0t3_np": {**REPAIRED["l0st_np"], "plus.zero_sum": 0.05, "plus.undo_test": True}}
THREE["t3f0_np"] = {**THREE["l0t3_np"], "plus.global_f": 0}
# the same day, after four runs: the undo test misses label flippers, so the label test joins it
# (plus.label_test, commit c6fe006e). After 50 runs it gave way to the peer test, and the undo test to its mean over
# the rounds: h4, a plain mean of the clients that pass, with no attacker count
H4 = {"h4_np": {**THREE["t3f0_np"], "plus.peer_test": 0.5}}
# the same day, after no-attack runs in the six other settings (up to 9 of 50 honest clients isolated in rounds 1 and
# 2 at alpha 0.1): the undo and peer tests start in round 3, with limits read off recorded uploads and logged scores
H5 = {"h5_np": {**H4["h4_np"], "plus.peer_test": 0.35, "plus.undo_cut": 0.2, "plus.tests_from": 3}}
# h5 lost two honest clients in eleven runs, both just past a limit: the same with slightly lower limits
H6 = {"h6_np": {**H5["h5_np"], "plus.peer_test": 0.3, "plus.undo_cut": 0.15}}
# 2026-12-27, after runs of 100 rounds: from round 3 on every client is also compared with its own past, and after
# round 20 only with that (gpu_c33, gpu_c34_general, gpu_c35)
H9 = {"h9_np": {**H6["h6_np"], "plus.own_test": True, "plus.own_after": 20, "plus.own_jump": 1.5}}


def guessed_conditions(n: int) -> dict:
    """The defense is told twice the true attacker count, 40% of the clients (with no attack: 40% instead of none)."""
    m = 2 * round(0.2 * n)
    return {f"{k}_f{m}": {**v, "robust.assumed_attackers": m, "plus.global_f": m}
            for k, v in general_conditions(n, ("clean", "sign", "label")).items()}


# the global step's assumed attacker count set to 0, otherwise the benchmark models
ASSUMED_F = {"l0_f0": {**mb.MODELS["l0"][2], "robust.assumed_attackers": 0},
             "r3wc_f0": {**mb.MODELS["r3wc"][2], "plus.global_f": 0},
             "guard_f0": {**mb.MODELS["guard"][2], "plus.global_f": 0}}


def setting_axis(settings, conds) -> dict:
    return {f"{mb.tag(n, a)}__{c}": {"data.num_clients": n, "data.alpha": a, **v}
            for n, a, _ in settings for c, v in conds(n).items()}


def main() -> None:
    out = ROOT / "configs" / "sweeps"
    spec = {"seeds": [42, 123, 7], "common": mb.COMMON,
            "axes": [setting_axis(mb.SETTINGS[:2], strength_conditions),
                     {k: mb.MODELS[k][2] for k in STRENGTH_MODELS}]}
    runs = 3 * len(spec["axes"][0]) * len(STRENGTH_MODELS)
    head = ("# GPU server: attack strength (literature review Part 2, experiment 3; predictions P44-P47). D1 and D2; "
            "ALIE z 1 / 1.5 / 3 (colluders), IPM epsilon 0.5 / 2 / n (omniscient), Min-Max along the inverse unit "
            "vector and the inverse sign (omniscient).\n# Written by scripts/make_followups.py. "
            f"2 settings x 8 attacks x {len(STRENGTH_MODELS)} models x 3 seeds = {runs} runs. The benchmark holds "
            "the bounded versions (formula z, inverse std) and the no-attack runs.\n")
    (out / "gpu_c9_attack_strength.yaml").write_text(head + yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))

    spec = {"seeds": [42, 123, 7], "common": mb.COMMON,
            "axes": [setting_axis(mb.SETTINGS[:2], suite_conditions),
                     {k: mb.MODELS[k][2] for k in STRENGTH_MODELS}]}
    runs = 3 * len(spec["axes"][0]) * len(STRENGTH_MODELS)
    head = ("# GPU server: the rest of the attack suite and the attack schedules (literature review Part 3; "
            "predictions P57-P61). D1 and D2; Min-Sum, Fang's trimmed-mean attack (full and partial knowledge), "
            "PoisonedFL, XFED;\n# sign flip in 2-round bursts (2 on, 1 off) and from round 10 (sleeper); backdoor in "
            f"2-round bursts. Written by scripts/make_followups.py. 2 settings x 8 conditions x {len(STRENGTH_MODELS)} "
            f"models x 3 seeds = {runs} runs.\n")
    (out / "gpu_c11_attack_suite.yaml").write_text(head + yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))

    settings = [mb.SETTINGS[i] for i in (0, 1, 2, 5)]   # D1, D2, 30 clients alpha 0.5, 50 clients alpha 0.1

    def fix_conditions(n: int) -> dict:
        c = mb.conditions(n, False)
        m = round(0.2 * n)
        return {k: c[k] for k in ("clean", f"sign{m}", f"backdoor{m}", f"stealth{m}", f"minmax{m}")}

    spec = {"seeds": [42, 123, 7], "common": mb.COMMON, "axes": [setting_axis(settings, fix_conditions), FIXES]}
    runs = 3 * len(spec["axes"][0]) * len(FIXES)
    head = ("# GPU server: fixes for the failures found so far (report 8.2; predictions P70-P72). D1, D2, 30 clients "
            "alpha 0.5, 50 clients alpha 0.1; no attack, sign flip, backdoor, stealth backdoor, Min-Max.\n# guard_agree "
            "(rewind only for two-signal isolations), r3wc_w5g6h20 (3 bad rounds in any 5, gate 6, high side 20), "
            "guard_v2 (both, and f never below half the starting count), guard_w5g6h20 (the rewind with the window "
            "and gate, added 2026-12-03), guard_sw5g6h20 (the same with the shared signal, added 2026-12-04), "
            "guard_w5g6h20_b15 (with an isolation budget of 1.5 f, added 2026-12-07). "
            "Controls: "
            "the benchmark's r3wc, guard, "
            f"r3wc_g6h20, guard_g6h20 (same run names). Written by scripts/make_followups.py. {runs} runs.\n")
    (out / "gpu_c13_fixes.yaml").write_text(head + yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))

    spec = {"seeds": [42, 123, 7], "common": mb.COMMON,
            "axes": [setting_axis(settings, schedule_conditions), SCHEDULE_MODELS]}
    runs = 3 * len(spec["axes"][0]) * len(SCHEDULE_MODELS)
    head = ("# GPU server: the timed attacks that beat every isolation rule on the Acer (report 8.2), at four "
            "settings: backdoor 2 rounds on, 1 off; backdoor from round 10.\n# Controls r3wc, guard, r3wc_g6h20 in "
            "the same sweep; fixes guard_agree, r3wc_w5g6h20, guard_v2, guard_w5g6h20, guard_sw5g6h20, "
            "guard_w5g6h20_b15 (P72). "
            "Written by "
            "scripts/make_followups.py. "
            f"{runs} runs.\n")
    (out / "gpu_c13b_schedules.yaml").write_text(head + yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))

    spec = {"seeds": [42, 123, 7], "common": mb.COMMON,
            "axes": [setting_axis([mb.SETTINGS[1], mb.SETTINGS[2]], mixed_conditions), MIXED_MODELS]}
    runs = 3 * len(spec["axes"][0]) * len(MIXED_MODELS)
    head = ("# GPU server: mixed attacker populations (literature review Part 4; predictions P73-P74). D2 and 30 "
            "clients alpha 0.5; M1 stealth backdoor + sign flip, M2 stealth backdoor + ALIE z 1.5,\n# M3 stealth "
            "backdoor + sign-flip decoys starting at rounds 3 (and 8), M6 backdoor + XFED. Single-attack references: "
            f"the benchmark. Written by scripts/make_followups.py. {runs} runs.\n")
    (out / "gpu_c14_mixed.yaml").write_text(head + yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))

    def fixed_conditions(n: int) -> dict:
        c = mb.conditions(n, False)
        m = round(0.2 * n)
        return {k: c[k] for k in ("clean", f"backdoor{m}", f"stealth{m}")}

    spec = {"seeds": [42, 123, 7], "common": mb.COMMON,
            "axes": [setting_axis([s for s in mb.SETTINGS if s[0] == 50], fixed_conditions), FIXED_F]}
    runs = 3 * len(spec["axes"][0]) * len(FIXED_F)
    head = ("# GPU server: the global step's assumed attacker count held at 20% of the clients however many are isolated "
            "(plus.global_f_fixed; literature review Part 4; predictions P62-P63), or never below half of it "
            "(plus.global_f_floor 0.5; P75).\n# 50 clients, alpha 0.1 and 0.5; no attack, backdoor, stealth backdoor; "
            "union screen and FedHEP-Guard. The benchmark holds the same models with the shrinking count. Written by "
            f"scripts/make_followups.py. {runs} runs.\n")
    (out / "gpu_c12_fixed_f.yaml").write_text(head + yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))

    def f_conditions(n: int) -> dict:
        c = mb.conditions(n, False)
        m = round(0.2 * n)
        return {k: c[k] for k in ("clean", f"sign{m}", f"backdoor{m}")}

    spec = {"seeds": [42, 123, 7], "common": mb.COMMON,
            "axes": [setting_axis(mb.SETTINGS[:3], f_conditions), ASSUMED_F]}
    runs = 3 * len(spec["axes"][0]) * len(ASSUMED_F)
    head = ("# GPU server: the global step's assumed attacker count set to 0 (literature review Part 2, experiment 2; "
            "predictions P48-P50). D1, D2 and 30 clients alpha 0.5; no attack, sign flip, backdoor;\n# L0, the "
            "union screen and FedHEP-Guard. The benchmark holds the same models with the true count assumed. Written "
            f"by scripts/make_followups.py. 3 settings x 3 conditions x 3 models x 3 seeds = {runs} runs.\n")
    (out / "gpu_c10_assumed_f.yaml").write_text(head + yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))

    shadow = {"guard_shadow": {**mb.MODELS["guard"][2], "plus.shadow_isolated": True}}
    spec = {"seeds": [42, 123, 7], "common": mb.COMMON,
            "axes": [setting_axis(mb.SETTINGS[:3], lambda n: mb.conditions(n, False)), shadow]}
    runs = 3 * len(spec["axes"][0])
    head = ("# GPU server (2026-12-17, predictions P102-P105): FedHEP-Guard with its isolated clients still "
            "scored every round and logged, never used (plus.shadow_isolated). D1, D2 and 30 clients alpha 0.5, "
            "the benchmark's 8 conditions.\n# Every run must match its benchmark guard twin exactly (same "
            "decisions); the logs show whether evidence after isolation separates attackers from honest clients "
            f"isolated by mistake. Written by scripts/make_followups.py. {runs} runs, about 1.5 hours on four "
            "GPUs.\n")
    (out / "gpu_c15_shadow.yaml").write_text(head + yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))

    settings = [mb.SETTINGS[i] for i in (0, 1, 2, 5, 6)]   # D1, D2, 30 clients a 0.5, 50 clients a 0.1 and 0.5
    spec = {"seeds": [42, 123, 7], "common": mb.COMMON,
            "axes": [setting_axis(settings, tiered_conditions), TIERED_MODELS]}
    runs = 3 * len(spec["axes"][0]) * len(TIERED_MODELS)
    head = ("# GPU server (2026-12-21, predictions P116-P121): the tiered screen. Isolated for good only when "
            "both signals isolate a client on their own evidence; the union evidence leaves clients out round by "
            "round below -0.75 (guard_tier, guard_tier_noclip) or -0.5 (guard_tier50); kept updates clipped to "
            "their median norm.\n# guard_both: permanent rule only (negative control). Controls guard_g6h20 and "
            "flame "
            "(benchmark run names: existing runs are skipped). D1, D2, 30 clients alpha 0.5, 50 clients alpha 0.1 "
            "and 0.5; no attack, sign flip, backdoor, stealth, backdoor 2 on 1 off, backdoor from round 10.\n# "
            f"Written by scripts/make_followups.py. {runs} runs before skipping; put it first.\n")
    (out / "gpu_c16_tiered.yaml").write_text(head + yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))

    def data_conditions(n: int) -> dict:
        c = mb.conditions(n, False)
        m = round(0.2 * n)
        return {k: {**c[k], "data.train_subset": 50000} for k in ("clean", f"backdoor{m}", f"stealth{m}")}

    spec = {"seeds": [42, 123, 7], "common": mb.COMMON,
            "axes": [{f"{mb.tag(n, a)}d50k__{c}": {"data.num_clients": n, "data.alpha": a, **v}
                      for n, a, _ in mb.SETTINGS if n == 50 for c, v in data_conditions(n).items()},
                     {k: mb.MODELS[k][2] for k in ("guard_g6h20", "flame")} |
                     {"guard_tier": TIERED["guard_tier"]}]}
    runs = 3 * len(spec["axes"][0]) * 3
    head = ("# GPU server (2026-12-21, P122): 50 clients with 50,000 training images (about 1,000 per client "
            "instead of 200). Same partition rule, seeds and attackers' count; run names carry d50k.\n"
            "# Tests whether honest isolations at 50 clients come from small local datasets. Each run costs about "
            f"five times a benchmark 50-client run. Written by scripts/make_followups.py. {runs} runs.\n")
    (out / "gpu_c17_data_per_client.yaml").write_text(head + yaml.safe_dump(spec, sort_keys=False,
                                                                            allow_unicode=True))

    settings = [mb.SETTINGS[i] for i in (0, 1, 3, 2, 4, 5, 6)]   # D1, D2, 15 a 0.1, 30 a 0.5 and 0.1, 50 a 0.1, 0.5
    spec = {"seeds": [42, 123, 7], "common": {**mb.COMMON, "fedhep.private_view": [16, 24, 32, 48]},
            "axes": [setting_axis(settings, shared_conditions), SHARED]}
    runs = 3 * len(spec["axes"][0]) * len(SHARED)
    head = ("# GPU server (2026-12-24, predictions P141-P146 and P152-P157): the shared-target test (plus.class_energy "
            "4) on L0 alone (l0st) and on FedHEP-Guard (guard_g6h20_st); l0ctl is the same server as l0st with a cut "
            "the test never reaches, so it is L0.\n# Every run is also scored with private-view prediction "
            "(fedhep.private_view, evaluation only, 2026-12-25) with 16, 24, 32 and 48 directions.\n# Seven "
            "settings; the benchmark's conditions, backdoor 2 on 1 off and from round 10, backdoor with 10% "
            "relabelled images, and attackers that shrink their target row (row, against the test), give stamped "
            "images the target class's features (features, against the private view) or do both (both).\n"
            "# Compare with guard_g6h20, flame, l0 and r3wc of the benchmark, c11 and c16. "
            f"Written by scripts/make_followups.py. {runs} runs; put it first.\n")
    (out / "gpu_c18_shared_target.yaml").write_text(head + yaml.safe_dump(spec, sort_keys=False,
                                                                          allow_unicode=True))

    settings = [mb.SETTINGS[i] for i in (0, 1, 2)]               # D1, D2, 30 clients a 0.5
    # sign flip and ALIE last: they only answer P163, so they are what a rented card leaves out if the money ends
    conditions = setting_axis(settings, private_head_conditions)
    conditions = dict(sorted(conditions.items(), key=lambda kv: "__sign" in kv[0] or "__alie" in kv[0]))
    spec = {"seeds": [42, 123, 7], "common": {**mb.COMMON, "fedhep.private_view": [16, 24, 32, 48]},
            "axes": [conditions, NO_PRIVATE]}
    runs = 3 * len(spec["axes"][0]) * len(NO_PRIVATE)
    head = ("# GPU server (2026-12-25, predictions P158-P163): do the defenses still work when the server does not "
            "see each client's private head (fedhep.private_head_sent false)?\n# FedHEP keeps that head at the client, "
            "but every run so far let the server's rules and screens compare it. Six benchmark models and l0st, run "
            "names end in _np;\n# the twins with the private head are the benchmark's runs (l0st: gpu_c18). D1, D2 "
            "and 30 clients alpha 0.5; no attack, backdoor, stealth backdoor, sign flip, ALIE.\n"
            f"# Written by scripts/make_followups.py. {runs} runs; put it before every other file.\n")
    (out / "gpu_c19_private_head.yaml").write_text(head + yaml.safe_dump(spec, sort_keys=False,
                                                                         allow_unicode=True))

    main_part = {k: v for k, v in conditions.items() if "__sign" not in k and "__alie" not in k}
    for name, conds, arms, what in (
            ("gpu_c19a_private_head_backdoors", main_part, NO_PRIVATE,
             "the first 189 runs of gpu_c19 (no attack, backdoor, stealth backdoor), to put gpu_c20 before its sign "
             "flip and ALIE runs"),
            ("gpu_c20a_repaired_guard", conditions, {"guard_g6h20_st_np": REPAIRED["guard_g6h20_st_np"]},
             "FedHEP-Guard with the shared-target test and without the private head, on the conditions of gpu_c19"),
            ("gpu_c20b_repaired_hard", setting_axis(settings, hard_conditions), REPAIRED,
             "the shared-target test without the private head, alone and on FedHEP-Guard, against 2 on 1 off, from "
             "round 10, 10% relabelled images, and attackers that hide from the test (row, features, both)")):
        head = (f"# GPU server or a rented card (2026-12-25, predictions P158-P172): {what}.\n"
                f"# Written by scripts/make_followups.py. {3 * len(conds) * len(arms)} runs.\n")
        (out / f"{name}.yaml").write_text(head + yaml.safe_dump({**spec, "axes": [conds, arms]}, sort_keys=False,
                                                                allow_unicode=True))
        head = f"# {name}.yaml with seeds 1 and 2 (2026-12-25), so that these comparisons rest on five seeds.\n"
        (out / f"{name.replace('gpu_c', 'gpu_c21_c')}.yaml").write_text(head + yaml.safe_dump(
            {**spec, "seeds": [1, 2], "axes": [conds, arms]}, sort_keys=False, allow_unicode=True))

    for name, some, arms, seeds in (("gpu_c22a_head_checks_patches", settings[:2], DEFENCES, [42, 123, 7]),
                                    ("gpu_c22b_head_checks_patches_30", settings[2:],
                                     {k: DEFENCES[k] for k in ("l0z_np", "l0zrp_np")}, [42, 123, 7])):
        conds = setting_axis(some, adaptive_conditions)
        head = ("# GPU server or a rented card (2026-12-26, predictions P173-P179): the shared-target test with the "
                "zero-sum check (l0z), L0 whose honest clients paste random patches into\n# half of their training "
                "images (l0rp), and all three (l0zrp), without the private head. Attackers that shrink their target "
                "row (row, both), that also restore the sum\n# (balanced, balboth), a second trigger (blend, "
                "blendbal), 10% relabelled images (p10), and the benchmark's backdoors, ALIE and sign flip.\n"
                f"# Written by scripts/make_followups.py. {len(seeds) * len(conds) * len(arms)} runs; those that "
                "gpu_c19 and gpu_c20 already have are skipped.\n")
        (out / f"{name}.yaml").write_text(head + yaml.safe_dump({**spec, "seeds": seeds, "axes": [conds, arms]},
                                                                sort_keys=False, allow_unicode=True))

    hidden = {f"{k}_np": {**mb.MODELS[k][2], "fedhep.private_head_sent": False}
              for k in ("l0", "plus", "defended", "tmean", "median", "fltrust")}
    l0st = {"l0st_np": NO_PRIVATE["l0st_np"]}
    for name, conds, arms in (
            ("gpu_c24a_general_attacks", lambda n: general_conditions(n, ("label", "noise", "minmax", "alie")),
             l0st | {k: hidden[k] for k in ("l0_np", "plus_np")}),
            ("gpu_c24b_general_rivals", general_conditions,
             {k: hidden[k] for k in ("defended_np", "tmean_np", "median_np", "fltrust_np")}),
            ("gpu_c24c_guessed_count", guessed_conditions, l0st),
            ("gpu_c24d_general_backdoors",
             lambda n: general_conditions(n, ("clean", "sign", "backdoor", "burst", "sleeper")),
             {k: hidden[k] for k in ("plus_np", "l0_np")})):
        conds = setting_axis(settings, conds)
        head = ("# GPU server or a rented card (2026-12-26, predictions P189-P192): the attacks of the benchmark that "
                "the shared-target test has not met yet, without the private head.\n"
                f"# Written by scripts/make_followups.py. {3 * len(conds) * len(arms)} runs; those that exist are "
                "skipped.\n")
        (out / f"{name}.yaml").write_text(head + yaml.safe_dump({**spec, "axes": [conds, arms]}, sort_keys=False,
                                                                allow_unicode=True))

    for name, kinds in (("gpu_c25a_three_tests", ("label", "minmax", "clean", "sign", "noise", "alie")),
                        ("gpu_c25b_three_tests_backdoors", ("backdoor", "sleeper", "burst", "features", "stealth"))):
        conds = setting_axis(settings, lambda n, kinds=kinds: general_conditions(n, kinds))
        head = ("# GPU server or a rented card (2026-12-26, predictions P193-P200): the shared-target test, the zero-sum "
                "check and the undo test together, on every attack that does not know them.\n"
                "# l0t3 keeps L0's global step with the true attacker count, t3f0 assumes no attackers (a plain mean of "
                "the clients that pass).\n"
                f"# Written by scripts/make_followups.py. {3 * len(conds) * len(THREE)} runs.\n")
        (out / f"{name}.yaml").write_text(head + yaml.safe_dump({**spec, "axes": [conds, THREE]}, sort_keys=False,
                                                                allow_unicode=True))

    kinds = ("label", "clean", "sign", "minmax", "noise", "alie", "backdoor", "sleeper", "burst", "stealth",
             "features")
    rest = ("backdoor", "clean", "sign", "alie", "sleeper", "burst", "stealth", "features")
    for name, some, seeds, arms in (
            ("gpu_c27a_head_tests", kinds, [42, 123, 7], H4),
            ("gpu_c27b_head_tests_new_seeds", kinds[:9], [1, 2, 3], H4),
            ("gpu_c27c_rivals_new_seeds", kinds[:9], [1, 2, 3], {k: hidden[k] for k in ("l0_np", "plus_np")}),
            ("gpu_c28a_fltrust_rest", rest, [42, 123, 7], {"fltrust_np": hidden["fltrust_np"]}),
            ("gpu_c28b_classic_rest", rest, [42, 123, 7],
             {k: hidden[k] for k in ("tmean_np", "median_np", "defended_np")}),
            ("gpu_c30a_head_tests_round3", ("clean", *(k for k in kinds if k != "clean")), [42, 123, 7], H9),
            ("gpu_c30b_head_tests_round3_new_seeds", ("clean", *(k for k in kinds[:9] if k != "clean")), [1, 2, 3], H9)):
        # one attack after the other, so that what the paid hours cut off is whole attacks
        where = mb.SETTINGS if name.startswith("gpu_c30") else settings
        conds = {k: v for kind in some for k, v in setting_axis(
            where, lambda n, kind=kind: general_conditions(n, (kind,))).items()}
        what = ("predictions P217-P219): the rivals of the four tests (gpu_c27a) on the conditions that gpu_c24b "
                "does not have,\n# without the private head.\n") if name.startswith("gpu_c28") else (
                "changed 2026-12-27 to h9): the four tests of the shared\n# head up to round 20 and each client's own past, "
                "in all nine settings of the benchmark. No attack first.\n") if name.startswith("gpu_c30") else (
                "predictions P209-P216): four tests of the shared head "
                "(shared target, zero sum, undo, peer) and a plain mean of the clients that pass,\n"
                "# on every attack that does not know them. No attacker count is assumed.\n")
        head = (f"# GPU server or a rented card (2026-12-26, {what}"
                f"# Written by scripts/make_followups.py. {3 * len(conds) * len(arms)} runs; those that exist are "
                "skipped.\n")
        (out / f"{name}.yaml").write_text(head + yaml.safe_dump({**spec, "seeds": seeds, "axes": [conds, arms]},
                                                                sort_keys=False, allow_unicode=True))

    conds = setting_axis([s for s in mb.SETTINGS if s[:2] in ((50, 0.1), (30, 0.1))],
                         lambda n: general_conditions(n, ("clean", "sign", "label")))
    arms = H6 | {"h6p4_np": {**H6["h6_np"], "plus.peer_from": 4}}
    head = ("# GPU server (2026-12-26, before gpu_c30a): does the peer test start in round 3 or 4 (the undo test: 3)?\n"
            "# 50 and 30 clients alpha 0.1, where honest clients come closest to the limits. "
            f"Written by scripts/make_followups.py. {3 * len(conds) * len(arms)} runs.\n")
    (out / "gpu_c30c_start_round.yaml").write_text(head + yaml.safe_dump(
        {**spec, "seeds": [42, 123, 7], "axes": [conds, arms]}, sort_keys=False, allow_unicode=True))

    d1 = setting_axis([mb.SETTINGS[0]], private_head_conditions)
    spec = {"seeds": [123], "common": mb.COMMON,
            "axes": [{k: v for k, v in d1.items() if k.endswith(("backdoor3", "stealth3"))},
                     {k.removesuffix("_np"): mb.MODELS[k.removesuffix("_np")][2] for k in NO_PRIVATE if k != "l0st_np"}]}
    head = ("# GPU server or a rented card (2026-12-25): twins of gpu_c19 with the private head, D1, backdoor and "
            "stealth backdoor, seed 123.\n# 12 runs, ten of which the lab server never ran; the other two are skipped "
            "where they exist.\n# Written by scripts/make_followups.py.\n")
    (out / "gpu_c19b_twins.yaml").write_text(head + yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))


if __name__ == "__main__":
    main()
