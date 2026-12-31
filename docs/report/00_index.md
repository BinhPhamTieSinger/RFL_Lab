# RFL Lab research report

**Robust federated learning for FedHEP.** FedHEP and Defended FedHEP are the work of the FedHEP paper's authors ([Topology-aware-FDL](https://github.com/nam200718/Topology-aware-FDL)). We reproduced both, tried several improvements, and propose a defense of our own, **FedHEP-Guard**; our own work starts at FedHEP+. The report first describes the models, then every result, then the ideas that failed, what is still open, and every configuration key.

## The story in one minute

1. **FedHEP**, its authors' personalized FL model, and their **published defense** were rebuilt and reproduced: every number is within 2 standard errors of the authors' code (chapters 2, 3, 6.2).
2. **The published defense never removes an attacker** and does nothing against a backdoor: 79% backdoor success, the same as no defense (6.4).
3. **FedHEP+**, our first model, removes crude attackers: +8.3 points under sign flip, backdoor success 79% → 21%. It leaves three failures: honest clients with unusual data are isolated, adaptive attackers are not seen, and a backdoor that got in stays (chapter 4, 6.5–6.7).
4. **FedHEP-Guard fixes failures 2 and 3, not failure 1, as far as tested.** Its screen catches adaptive attackers (9 of 9 at D1, 12 of 12 at D2) and holds up best when the model is poisoned; the full model keeps the plain backdoor at 0.3% for 100 rounds. The full model has so far been run only against backdoors, on the Acer; most numbers come from its screen without the rewind (chapter 5, 6.8–6.13).
5. **Many ideas failed** along the way: FedHEP+'s variants, checking groups first, the classic robust rules, seven Phase 6 components, the peer reference and the shared signal. Each failure shaped the next design (chapter 7).
6. **Still open:** FedHEP-Guard isolates more honest clients than FedHEP+, and more with more clients: 22 of 50 per run at 50 clients. Two causes are known: the gap gate opens by chance on honest outliers, and the members of the smaller parent groups are isolated together because the whole-update signal carries the parent head (8.2). The shared signal, which leaves the personal heads out, removes the second cause but misses backdoor attackers, now confirmed with paired runs (7.6). The benchmark of every model in every setting is running on the GPU server; D2 is complete: FedHEP-Guard stops the backdoor there on two seeds of three, and its rewind costs 0.8–1.8 points because honest isolations trigger it (6.1).
7. **The current candidate (not yet adopted, 2026-12-14):** FedHEP-Guard with two screen changes, isolation after 3 bad rounds in any 5 instead of 3 in a row, and a lower gap gate of 6 on the low side with 20 on the high side. On paired, deterministic Acer runs (15 clients, α = 0.5) it keeps the backdoor at or below 5% in 10 of 12 attacked runs (plain, stealth, sleeper and 2-on-1-off backdoors) against FedHEP-Guard's 5, with no-attack accuracy 46.9% against 46.1% and fewer honest isolations (4.0 against 5.3 per run). On one seed of three the timed backdoors still beat every model. Five more seeds (Acer) and four GPU settings decide whether it is adopted (5.9, 8.2).
8. **Under test since 2026-12-24: the shared-target test**, a signal about the backdoor itself. L0 alone is as accurate as the best models and isolates nobody, but holds no backdoor; the test adds one check, whether several clients push the same class of the shared head unusually hard. In a pilot on recorded uploads it found 64 of 65 attackers and flagged 0 of 260 honest uploads on new seeds. It misses weak attacks and attackers that hide from it (8.2). **Provisional result (2026-12-26, NVIDIA cards, 15, 20 and 30 clients, private heads not sent):** backdoor success 0.4% against 65.5% for L0 alone and 17.9% for FedHEP-Guard, no honest client isolated against 8.8 per run, accuracy 47.6% against 47.8% and 43.5%. It is the first model that breaks the trade-off between stopping backdoors and sparing honest clients, but only for attackers that do not know it: one that shrinks the row the test reads gets back to 63.3%. The result was audited; its controls are running.
   **The leading model since 2026-12-26, provisional: four tests of the shared head** (`h4_np`, then `h6_np`). The shared-target test alone was behind under label flip and Min-Max; three more questions (do the rows add up to zero, does the client reverse what the head has learned, do its classes look like the others' same classes) cover the other attacks, and the plain mean replaces L0's trimming. 180 runs at 15, 20 and 30 clients: 700 of 702 attackers isolated, 72 of 72 backdoor runs held at 0.3 to 0.4%, 5 honest clients isolated, none on the new seeds, and no attacker count assumed. In accuracy it is 1.4 points behind under ALIE and 0.9 behind FLTrust, which needs clean images at the server, under Min-Max. In very uneven data (α 0.1, 30 to 50 clients) this version isolated up to 9 honest clients of 50 with no attack, because rows of classes with one image are noise in the first two rounds. `h6_np` starts two of the tests at round 3 with lower limits: 1 honest client instead of 37 in the same six runs (first limits), and with the final limits 32 of 32 attackers and no honest client on a new seed. **Over 100 rounds the four tests isolate honest clients late and miss attacks that start late. The leading model is now `h9_np`** (2026-12-27): up to round 20 the clients are compared with each other, afterwards with their own past. On three new seeds, 33 runs of 100 rounds: no honest client isolated, 78 of 78 attackers isolated, also when sign flip, label flip or a backdoor starts in round 50, backdoor success at most 0.7%. FLTrust and Defended FedHEP let the late backdoor in at 78 to 87%. In 30 rounds, nine conditions and four settings up to 50 clients (108 runs) it isolates 551 of 552 attackers and 6 honest clients, and holds all 36 backdoor runs (at most 0.7%). Three of its four tests are each needed for at least one attack; for the zero-sum test this is open. Backdoors with only 10% relabelled images still got through in 10 of 18 runs; a check over the first four rounds together (`h11_np`) holds 7 of the 10 runs repeated with it (without it 3) and isolates no honest client, on the runs it was designed on. Attackers that know the tests have not been run (8.2).
9. **A second layer at the client (2026-12-25, pilot): private-view prediction.** The backdoor sits in the heads that clients share. A client that reads the shared head only through the directions of its own clean images cuts backdoor success from 44-68% to 5-12% in five recorded runs, at the same accuracy and with nobody isolated (8.2).
10. **A correction to our own results (2026-12-25).** The server in the simulation sees each client's private head, which FedHEP keeps at the client. The authors' defense and FedHEP+ judge clients by the shared root head and are not affected; the screens and rules that **we** added and that compare whole uploads find backdoor attackers mainly through it: without it, backdoor success goes from 0.6 to 81.9% for FLAME and from 0.4 to 78.9% for FedHEP-Guard (one seed). The backdoor comparisons are being repeated without it. First result (Acer, 15 clients, 12 attacked runs): L0 with the shared-target test, which reads only the shared root head, holds all 12 and isolates no honest client; the candidate holds 9 and isolates 6.5 per run (8.2).

![The research path](figures/diagrams/10_research_path.png)

## Chapters

| # | Chapter | What it holds |
|---|---|---|
| 1 | [Federated learning, attacks and metrics](01_federated_learning.md) | what FL is, the data split, the test bed, the attacks, what the numbers mean, notation |
| 2 | [FedHEP](02_fedhep.md) | the model: parts, one round, formulas, why each part, what it changes against FedAvg |
| 3 | [Defended FedHEP](03_defended_fedhep.md) | what the published defense adds and changes, formulas, why each part |
| 4 | [FedHEP+](04_fedhep_plus.md) | our first model: what it adds, changes and removes, formulas, why each part, its variants |
| 5 | [FedHEP-Guard](05_fedhep_guard.md) | our current model: seven mechanisms with formulas and reasons, its rungs, the exact configuration, and the candidate changes under test |
| 6 | [Results](06_results.md) | **6.1 the benchmark** (every model, every condition, every setting, one machine), then the diagnostic results model by model |
| 7 | [Ideas that did not work](07_ideas_that_did_not_work.md) | every rejected idea of Phases 3–9: formula, diagram, hypothesis, experiment, why it failed |
| 8 | [Open problems](08_open_problems.md) | what is not solved, why, and what is running now |
| 9 | [Configuration reference](09_configuration_reference.md) | every config key, symbol, preset, sweep file and run prefix |

**General and diagnostic charts.** The benchmark (6.1) holds the general charts: every model under the same conditions on one machine, with accuracy, detection F1, attackers caught, honest clients isolated, the round in which each happens, and backdoor success. The rest of chapter 6 holds the diagnostic charts: they explain a behaviour (for example why honest z-scores grow mid-training) and often exist for only some models or machines.

## The models at a glance

| Model | Built on | What it adds | Best result | Main weakness |
|---|---|---|---|---|
| FedAvg | — | weighted mean of updates | baseline, 38.1% at D1 | collapses under sign flip and noise |
| FedHEP | FedAvg | three heads (root, parent, local), hierarchy | 47.8% at D1, 65.5% at α = 0.05 | no defense: sign flip −14 points |
| Defended FedHEP | FedHEP | SCCF trust weights, trust ledger | most accurate under attack in Phase 2 | never removes anyone; backdoor 79% |
| FedHEP+ | Defended FedHEP | robust z screen, permanent isolation, regrouping | sign flip +8.3, backdoor 79% → 21% | isolates unusual honest clients; blind to ALIE and Min-Max; backdoor stays |
| **FedHEP-Guard** | FedHEP+ | L0 bound, two-sided union screen, gap gate, patience, rewind, optional exit guard | adaptive attackers 9 of 9 caught; plain backdoor 0.3% over 100 rounds on every seed; best worst case under model poisoning in every GPU setting | isolates honest clients, more with more clients (22 of 50 per run at 50 clients), half of them whole parent groups; one late-caught stealth seed at 34%; timed backdoors (a sleeper from round 10, or 2 rounds on and 1 off) get through on one seed of three (Acer); at D2 the backdoor gets through on one seed of three; the rewind costs 0.8–1.8 points at D2 because honest isolations trigger it |

## Did FedHEP-Guard fix FedHEP+'s failures?

| FedHEP+ failure | Verdict | Evidence |
|---|---|---|
| 1. Honest but unusual clients isolated | **Not fixed** (screen) | fewer than FedHEP+ only at 15 clients, α = 0.1 (1.7 per run against 7.7). Elsewhere more, growing with the number of clients: 14.7 against 4.3 at 30 clients (α = 0.5), 22.0 against 1.0 at 50 clients (α = 0.1). Most of them are members of the smaller parent groups (8.2). The candidate of 5.9 isolates fewer at 15 clients (4.0 against 5.3 per run, Acer); its larger settings are queued |
| 2. Adaptive attackers not seen | **Fixed** (screen) | ALIE and Min-Max 9 of 9 caught against 0 of 9; stealth backdoor 0.2–0.5% against 56–75% |
| 3. Backdoors that persist | **Fixed when caught early** (full model) | 0.3% over 100 rounds against 5–42% at 30 rounds (Acer); 2.5% against 13.9% over 100 rounds with its whole-update half (GPU); at D2 on two seeds of three (benchmark); not at α = 0.1 or after a late catch, and not against timed backdoors on one seed of three (Acer, paired runs). In FedHEP a backdoor keeps growing after its attackers stop or are out, which FedAvg does not do (8.2) |

"Screen" means FedHEP-Guard without the rewind (`r3wc`), which most runs so far used; "full model" means with it. The full model under every condition comes with the benchmark. The scorecard, with the model behind every number, is [chapter 6.8](06_results.md).

## Presenting kit: which chart answers which question

Paths starting `figures/` are in `docs/figures/`; `report/figures/` is `docs/report/figures/`.

| Question | Chart | Section |
|---|---|---|
| **The whole path, animated: every change, its numbers, kept or rejected** | `docs/journey/index.html` (open in a browser; the visualizer's "Research path" tab) | all |
| **The models** | | |
| How does each model work? | `report/figures/diagrams/03_fedhep_round.png`, `04_defended_round.png`, `05_fedhep_plus_round.png`, `08_fedhep_guard_round.png` | 2.2, 3.1, 4.1, 5 |
| Why is each part in the model? | "Why each part" tables | 2.2, 3.1, 4.1, 5.1 |
| Where does each FedHEP-Guard mechanism act? | `report/figures/guard_coverage.png` | 5 |
| **The benchmark** | | |
| Which model is best, per condition and setting? | `figures/bench/overview_<setting>.png` | 6.1 |
| When does each model catch attackers or blame honest clients? | `figures/bench/<setting>__<condition>.png` | 6.1 |
| **Diagnostic results** | | |
| Did we reproduce the paper? | `figures/phase1_parity.png` | 6.2 |
| Why do we need a new defense? | `figures/phase2_accuracy.png`, `figures/phase2_backdoor_asr.png`, `figures/defended_failure_diagnosis.png` | 6.4 |
| What did FedHEP+ achieve? | `figures/phase3b_confirm.png` | 6.5 |
| Why do honest z-scores grow mid-training? | `figures/why_z_grows.png` | 6.6a |
| Why is FedHEP+ not enough? | `figures/followup_alpha02.png`, `figures/followup_adaptive.png`, `figures/followup_backdoor_persists.png` | 6.6 |
| What did FedHEP-Guard fix from FedHEP+? | `figures/phase6_honest_isolation_summary.png`, `figures/phase6_guard_durability.png` | 6.8 |
| Which part of FedHEP-Guard fixes what? | `figures/phase6_d1.png`, `figures/phase6_d2.png`, `figures/phase6_gpu_d2.png` | 6.9 |
| Does it remove a backdoor, over 100 rounds? | `figures/phase6_rewind.png`, `figures/phase6_guard_durability.png`, `figures/phase6_gpu_durability.png`, `figures/phase6_gpu_rewind.png` | 6.10 |
| Does it survive an adaptive backdoor? | `figures/phase6_stealth.png` | 6.11 |
| What if the attacker count is unknown? | `figures/phase6_fmis.png` | 6.12 |
| Does it hold at 30 and 50 clients and under strong skew? | `figures/phase6_isolation_rounds_n15.png`, `figures/phase6_isolation_rounds_n30.png` | 6.13 |
| Every model run at D1, per machine | `figures/all_models_mac_<attack>.png`, `figures/all_models_gpu_<attack>.png` | 6.15 |
| Do the fixes hold at four GPU settings, and at what cost? | `figures/gpu_c13_fixes.png` | 6.14 |
| Stronger attacks, the attack suite, f = 0, mixed attackers | `figures/gpu_attacks_dec18.png` | 6.14 |
| When are attackers and honest clients isolated? | `figures/guard_isolation_timing.png` | 8.2 |
| Would a lower readmit threshold separate them? (offline) | `figures/hysteresis_offline.png` | 8.2 |
| **What failed** | | |
| FedHEP+'s variants: readmission, the cap, the full-population yardstick | `figures/phase3_variants_explained.png` | 7.1 |
| Why not just use FLAME or Bulyan? | `figures/phase5_three_seeds.png` | 7.3 |
| Components dropped in Phase 6 | `figures/phase6_dropped_components.png`, `figures/phase6_signals.png`, diagrams `11`–`17` | 7.4 |
| The peer reference | `figures/phase7_peer_paired.png`, `figures/phase7_peer_outcomes.png` | 7.5 |
| The shared signal | `report/figures/diagrams/18_shared_signal.png`, `figures/phase8_shared.png`, `figures/phase8_seed7.png` | 7.6 |
| **Open problems** | | |
| Why are honest clients isolated? | `figures/phase6_gap_gate_tradeoff.png`, `figures/phase6_group_isolations.png`, `figures/honest_null.png`, `figures/replay_rules.png` | 8.2 |
| The gates live on the Acer | `figures/acer_gates.png` | 8.2 |
| Can isolated clients come back (readmission, timed backdoors)? | `figures/acer_readmission.png` | 7.7, 8.2 |
| The fixes for these failures, replayed offline | `figures/replay_fixes.png` | 8.2 |
| Do the fixes work live? (window, gate 6, single-signal sentence) | `figures/acer_fixes.png` | 8.2 |
| Are Acer runs reproducible, and does a backdoor fade after the attack stops? | `figures/acer_repeats_rewind.png` | 8.2 |
| How much does another machine change the same run? | `figures/machine_pairs.png` | 1 |
| Which honest clients are isolated? (the smaller parents) | `figures/parent_cascade.png` | 8.2 |
| Every candidate on paired, deterministic runs: robustness against accuracy | `figures/acer_guard_fixes.png`, `figures/acer_guard_tradeoff.png` | 5.9, 7.6, 8.2 |
| An isolation budget, replayed offline | `figures/replay_budget.png` | 8.2 |
| Does a backdoor keep growing after the attack stops, and in which model? | `figures/acer_amplification.png` | 8.2 |
| Is that growth the model or its local epochs? | `figures/acer_c24_epochs.png` | 8.2 |
| FedHEP-Guard for 10 rounds, then FedHEP+ or no new isolations | `figures/acer_c25_handover.png` | 8.2 |
| Which models hold the backdoor in every benchmark setting, and at what cost? | `figures/bench/summary_backdoor_cost.png`, `figures/bench/ranking.png` | 6.1 |
| The timed backdoor and further Byzantine attacks at D2 | `figures/gpu_timed_d2.png` | 8.1 |
| Why do backdoor success and honest isolations trade off? | `figures/tradeoff_causes.png` | 8.2 |
| When is a backdoor held, and why does the tiered screen lose it? | `figures/acer_c28b_tiered_8seeds.png` | 7.8, 8.2 |
| Do the defenses work without the clients' private heads? | `figures/acer_c32_private_head.png` | 8.2 |
| Do the first two tests hold on a second machine and new seeds, and what happens to their score during training? | `figures/acer_c33_two_checks.png` | 8.2 |
| **Does the shared-target test break the trade-off between backdoors and honest clients, and what beats it?** (provisional) | `figures/cards_tradeoff.png`, `report/figures/diagrams/41_shared_target.png` | 8.2 |
| **Does one model handle every general attack without knowing the number of attackers?** (provisional) | `figures/head_tests_general.png`, `report/figures/diagrams/42_head_tests.png` | 8.2 |
| Why do two of the four tests start at round 3? | `figures/head_tests_round3.png`, `report/figures/diagrams/43_head_tests_round3.png` | 8.2 |
| **Does it hold over 100 rounds, and against attacks that start late?** (provisional) | `figures/own_past_100_rounds.png`, `report/figures/diagrams/44_own_past.png` | 8.2 |
| Does a backdoor with few relabelled images get through? (provisional) | `figures/first_rounds.png`, `report/figures/diagrams/45_first_rounds.png` | 8.2 |
| **Can an honest client be isolated? The proof, the model `h13`, three attacks that beat its tests** (2027-01-01) | [chapter 12](12_isolation_guarantees.md), `figures/isolation_proof.png` | 12 |
| What is being tested now? | `h13` on new seeds, against attackers that know the tests, and over 100 rounds (Acer `acer_c40a` to `acer_c43`, 2027-01-01); the check for weak backdoors on new seeds, and the leading model over 100 rounds on five more seeds (Acer `acer_c38`, `acer_c39`, `acer_c37`); the leading model `h9_np` in all nine settings (GPU `gpu_c30a`, `gpu_c30b`); the classic rules, L0 and FedHEP+ beside the four tests (GPU `gpu_c28a`, `gpu_c28b`, `gpu_c27c`); then attackers that know the test (GPU `gpu_c22`), its controls (GPU `gpu_c23`); then isolated clients still scored and logged (GPU `gpu_c15`); the defenses without the private head and their repair (GPU `gpu_c19`, `gpu_c20`; Acer `acer_c32` done), then the shared-target test (GPU `gpu_c18`, Acer `acer_c30`) and the defend-pause-readmit cycle (Acer `acer_c29`); the rest of the benchmark (GPU) | 8.2–8.4 |

## Conventions

- **Every number** is a mean over seeds 42, 123 and 7 unless marked, from runs stored in `outputs*/`.
- **Every table names its machine.** Methods are only compared within one machine ([chapter 1.3](01_federated_learning.md)); the benchmark uses the GPU server only.
- **D1** = 15 clients, α = 0.5, 3 attackers. **D2** = 20 clients, α = 0.2, 4 attackers.
- **Diagrams** colour what each model changes against the previous one: green new, yellow changed, red dashed removed, grey unchanged. Their labels are typeset in LaTeX (`scripts/draw_report_diagrams.py`).
- **Click any figure or diagram** in the visualizer to enlarge it; inside the enlarged view use Fit page, Fit width or the zoom buttons, and press Escape to close.

## The lab notebook

This report is the organized account. The raw, dated record stays in `docs/` and is not rewritten:
- `EXPERIMENT_LOG.md`: every run batch, as it happened.
- `DECISIONS.md`: every design decision and why.
- `PREDICTIONS.md`: predictions made before runs, and their outcomes.
- `IDEAS.md`, `RESEARCH_PLAN.md`, `LITERATURE_REVIEW.md`, `PAPER_PLAN.md`.
- `OPERATIONS.md`: machines, commands and the branch workflow.

**Section numbers changed on 2026-11-23** (twice). Older log entries use one of the earlier numberings. The layout before today's second change, and where each section is now:

| Before | Now | Before | Now |
|---|---|---|---|
| 2.1–2.3, 3.1–3.2, 4.1–4.2 | unchanged | 5.1 drill-down | 7.2 |
| 2.4 FedHEP reproduction | 6.2 | 5.2 classic rules | 7.3 |
| 2.5 grouping counter | 6.3 | 5.3 dropped Phase 6 parts (a–g) | 7.4 (a–g) |
| 3.3 Defended reproduction | 6.2 | 5.4 peer reference | 7.5 |
| 3.4–3.5 Phase 2 benchmark, failures | 6.4 | 6.1–6.8 FedHEP-Guard model | 5.1–5.8 |
| 4.3 FedHEP+ results | 6.5 | 7.1–7.7 FedHEP-Guard results | 6.8–6.13, 6.15 |
| 4.4 (a–d) FedHEP+ variants | 7.1 (a–d) | 8.x open problems | 8.x |
| 4.5 (a–e) follow-up diagnostics | 6.6 (a–e) | 9 canonical benchmark | 6.1 |
| 4.6 what FedHEP+ fixed | 6.7 | 10.x configuration | 9.x |

Entries written before 2026-11-23, when chapter 6 held the model, its results and the open problems, use this numbering:

| Before 2026-11-23 | Now | Before 2026-11-23 | Now |
|---|---|---|---|
| 6.1–6.7 FedHEP-Guard mechanisms | 5.1–5.7 | 6.13 what is open | 8.1 |
| 6.8 the ladder | 6.9 | 6.14 exact configuration | 5.8 |
| 6.9 backdoor recovery | 6.10 | 6.15 peer reference | 7.5 |
| 6.10 adaptive backdoor | 6.11 | 6.16 shared signal (Phase 8) | 7.6 |
| 6.11 wrong $f$ | 6.12 | 7.1–7.4 canonical benchmark | 6.1 |
| 6.12 at scale | 6.13 and 8.2 | 7.5 every model, per machine | 6.15 |
| | | 8.x configuration | 9.x |
