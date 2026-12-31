# 8. Open problems and current experiments

What FedHEP-Guard does not solve yet, why, and what is being tested. Each problem gives its evidence and its status. The model is described in [chapter 5](05_fedhep_guard.md), its results in [chapter 6](06_results.md).

## 8.1 What is still open

| # | Problem | Evidence | Status |
|---|---|---|---|
| 1 | **Honest clients isolated, more with more clients** | per run with no attack (GPU): 4.3 and 14.7 at 15 and 30 clients (α = 0.5); 1.7, 7.0 and 22.0 at 15, 30 and 50 clients (α = 0.1). FedHEP+: 1.0–7.7. About half are whole parent groups | two causes found (8.2); cause 2 is the members of the smaller parent groups, isolated together because the whole-update signal carries the parent head. The shared signal removes cause 2 but misses backdoor attackers, also in paired runs (7.6). The candidate (5.9) isolates fewer at 15 clients (4.0 against 5.3 per run, Acer); an isolation budget halves them but let one stealth backdoor through (8.2). Larger settings on the GPU (`gpu_c13`, `gpu_c13b`) |
| 2 | **A late catch lets a backdoor stay** | one stealth seed over 100 rounds: attackers caught in rounds 15–18, the rewind reaches back only 10 rounds, backdoor grew to 34% (6.10). In the benchmark (30 rounds) the stealth backdoor reaches 81% at D1 on seed 7, where no attacker is caught | a backdoor caught late keeps growing after its attackers are out, and even with no screen once the attack stops (Defended FedHEP: 22–36% at round 15, 58–73% at round 30; 8.2). Earlier detection plus the rewind holds the sleeper on every seed in one non-paired set, not in paired runs. Without FedHEP's heads it does not: in FedAvg the backdoor holds or fades after the attack stops, in FedHEP it grows in all 12 runs (`acer_c20`, 8.2). Model or local epochs: `acer_c24_amplification_epochs` (P94–P95) |
| 3 | **Backdoors under strong skew** | α = 0.1: 15–31% get through (GPU). At D2 (benchmark, 2026-11-26) FedHEP-Guard stops the plain and stealth backdoor on two seeds of three (39 / 1 / 1%, 41 / 1 / 0%); on seed 42 the gap gate stays shut while the attackers stand apart (6.1). FLAME stops it on every seed at 6–8 points of accuracy. In the benchmark at α 0.1 (2026-12-21, mostly one seed per cell) FedHEP-Guard holds the plain and stealth backdoor at 30 and 50 clients but not at 15 (35% and 35%); FLAME holds every run there at 10.7–11.3 points | a lower gate on the low side catches seed 42 in the replay (8.2); live test `gpu_c8_gates.yaml` |
| 3b | **The rewind fires on honest isolations** | it resets the trunk and root head after every isolation: 1–4 times per run with no attack at D2, costing 0.8–1.8 points in every condition; 8 times and 6.5 points at 30 clients (one seed) (6.1) | open; it shrinks with problem 1. With paired runs at 15 clients the rewind adds no held run on top of the window and gate 6 / 20 (8.2). A rewind only for two-signal isolations (`plus.rewind_agree`) recovered 0.4 of 4.2 points at 30 clients (`gpu_c13`), but a bug made it fire 1.7 times as often as designed (7.8), so it is still untested |
| 4 | **A third of the clients attacking with a backdoor** | 5 of 15: 12% (GPU) and one seed at 20% (Mac); 9 of 30: 5.3% (GPU; one seed at 11%); FLAME holds | open |
| 5 | **Removing ALIE attackers costs accuracy** | catching all 9 ALIE attackers leaves the union screen 2.5 points below FedHEP+, which never catches them (GPU); fixing $f$ made it worse (7.4f) | open |
| 6 | **Untested attacks** | colluders that report one class mask. IPM, Min-Sum, Fang, PoisonedFL, XFED and mixed attacker subgroups are now tested (6.14: FedHEP-Guard has the best worst case; mixing did not open a gap). `gpu_c11` at D2 is complete (2026-12-21): FedHEP-Guard's worst accuracy over its ten attacks is again the highest (50.4%, FLAME 36.9%, Bulyan 32.0%) | class-mask colluders not scheduled |
| 7 | **Timed backdoors on some seeds** | a sleeper from round 10 and a backdoor 2 rounds on, 1 off: on seed 7 every model lets them through (55–78%), the candidate included; the attackers' scores sit below every honest client but the gap ratio stays low (8.2). Over 8 seeds (`acer_c23`) the candidate holds 10 of 16 timed-backdoor runs, FedHEP-Guard 1; seeds 2 and 7 defeat both. At D2 (GPU, 2026-12-21) the 2-on-1-off backdoor beats every FedHEP-based model on seeds 42 and 123 (34–43%), while FLAME holds all three seeds (0.6 / 4.8 / 0.2%) and Bulyan two | no fix yet. Leaving out the f lowest-scoring clients every round would have covered only 10–58% of the attackers' rounds on seed 7 (offline), so it was not built |
| 8 | **Our whole-upload screens read a head that FedHEP never sends** (found 2026-12-25; Defended FedHEP and FedHEP+ are not affected) | our uploads hold each client's private head; without it FLAME lets in 133 of 135 backdoor uploads instead of 18, and full runs go from 0.6 to 81.9% success (FLAME) and from 0.4 to 78.9% (FedHEP-Guard) (8.2) | `acer_c32` (2026-12-25): without it the candidate holds 9 of 12 runs (10 with it) but isolates 6.5 honest clients per run (3.6); L0 with the shared-target test holds 12 of 12 and isolates none. `gpu_c19` (provisional, 2026-12-26): FLAME, Bulyan and the whole-update screen hold 0 of 18, FedHEP-Guard 11, L0 with the test 18 |
| 9 | **An attacker that knows the shared-target test beats it** | provisional, 2026-12-26 (RTX PRO 4500, 15 to 30 clients): shrinking the target row restores the backdoor (63.3%, 0 of 9 held); with copied features 1 of 9; with only 10% of the images relabelled 3 of 9 (8.2) | the zero-sum check and random patches in honest clients' training, against these attackers and one that evades both checks: `gpu_c22` (P173–P179) |
| 10 | **An attacker with a clean head beats every test of the head** (found 2027-01-01) | it uploads the root head of an honest run on a trunk with the backdoor; 66% success after 20 rounds, nobody flagged (cloud CPU, one seed, 12.6) | the trigger scan of `h13` finds it when the trigger is a small solid square; other triggers are open. `acer_c41a` |
| 11 | **Honest clients that own much of the attacked class** | all six honest isolations of `h9` in 108 runs, two clients of one draw with 50 clients (12.3) | acquitted in `h13`; new draws: `acer_c42` |
| 12 | **Honest clients turn away from their own past** | lowest own-past score 0.05 at the end of 100 rounds, limit 0 (12.4) | `h13` also asks the last ten rounds; longer training has not been run |
| 13 | **Edits inside the normal range** (found 2027-01-01) | Min-Max with a repaired row sum passed every test of `h13` for five rounds, without visible harm (cloud CPU, one seed, 12.7) | the robust mean of the trunk bounds it; damage over 30 rounds: `acer_c41b` |

## 8.2 Why honest clients are isolated

![Honest isolations by setting and signal](../figures/phase6_honest_isolation_summary.png)

- **The gap gate fixed them for the root-head signal:** 1.0 per run at D1 and D2 on the Mac (FedHEP+: 3.0 and 9.0), 1.7 at D2 on the GPU (FedHEP+: 8.7), and 0.7–1.3 in three of the GPU grid's settings. It is less reliable at α = 0.1 with many clients: 5.0 at 30 clients and 6.0 at 50 (all 18 of the 50-client ones on one seed).
- **The union screen isolates more honest clients than FedHEP+ in every GPU grid setting but one,** and the count grows with the number of clients:

| Clients | α = 0.5: FedHEP+ / union screen | α = 0.1: FedHEP+ / union screen |
|---|---|---|
| 15 | 2.7 / 4.3 | 7.7 / **1.7** |
| 30 | 4.3 / 14.7 | 2.3 / 7.0 |
| 50 | running | 1.0 / **22.0** |

- **The one exception, 15 clients at α = 0.1,** is where FedHEP+ is at its worst. It was the basis of an earlier claim that FedHEP-Guard fixes honest isolations under strong skew; the larger settings show it does not.
- **The D1 mean of 4.3 comes mostly from one seed** (10, 3 and 0 honest clients isolated). At 50 clients it is every seed (25, 21 and 20), starting in rounds 3–6.

There are two causes, and both act through the whole-update half of signal [1].

**Cause 1: the gap gate opens by chance, more often with more clients.** The gate opens when the largest gap between neighbouring sorted scores is at least 8 times the median gap. With more clients there are more gaps, and the largest of them grows by chance alone. For scores drawn from one normal distribution (no attacker at all):

| Clients | Chance the gate opens with no attacker | Median gap ratio | 95th percentile |
|---|---|---|---|
| 12 | 13% | 4.3 | 11.2 |
| 15 | 18% | 4.9 | 12.1 |
| 20 | 29% | 6.0 | 14.6 |
| 30 | **51%** | 8.1 | 19.2 |
| 50 | **81%** | 12.1 | 27.6 |

The logged gap ratios of the no-attack runs agree. At 30 clients and α = 0.5, the whole-update gate opened in 44% of rounds and the critical-layer gate in 43%, against 32% and 14% at 15 clients. The union acts when either gate is open, so it blames someone in most rounds. The 50-client runs confirm the prediction of this table: at 81% chance of an open gate per signal, the union screen isolates 22 honest clients per run at α = 0.1.

**A larger gate is not the fix.** The obvious repair is a threshold that grows with the number of clients, $\gamma(n)$, for example the 95th percentile of the gap ratio in honest rounds (14 at 15 clients, 21 at 30). The logs show what it would cost. In the rounds where the largest gap split off exactly the backdoor attackers, the gap ratio was only 8.6 (median, 15 clients) and 16.1 (30 clients), inside the honest range. A gate at the honest 95th percentile would have kept 16% (15 clients) and 27% (30 clients) of those catches. Sign flip, ALIE and Min-Max split off at ratios of 60–130 (median) and are not at risk.

![Gap ratios: honest rounds, backdoor catches and model-poisoning catches](../figures/phase6_gap_gate_tradeoff.png)

So the gap ratio cannot tell an honest outlier from a backdoor attacker: both stand a little apart from the rest.

**A larger scale floor has the same problem** (offline, on the logged scores of the GPU grid; not a run). Raising the floor of the z-score's scale from $0.1\,\lvert\operatorname{med}(s)\rvert$ to $0.2\,\lvert\operatorname{med}(s)\rvert$:
- removes 27–32% of the honest client-rounds that would be flagged with no attack (15 and 30 clients, α = 0.5);
- removes 40–65% of the backdoor attackers' flagged rounds.


**Cause 2: whole parent groups drift away together.** At α = 0.5, about half of the union screen's honest isolations come as a whole parent group: at least 3 honest members of one group isolated in the same round.

![Honest clients isolated a whole parent group at a time](../figures/phase6_group_isolations.png)

- **Which screens do it:** union screen 51% (15 clients) and 56% (30 clients); whole update alone 53% and 74%; FedHEP+ 2–3%; root head 0% (GPU grid, every attack pooled).
- **On the Acer:** FedHEP-Guard's three mass isolations in the 100-round runs (rounds 13, 14 and 16) were exactly parent group 2, mostly group 2, and exactly group 1.
- **The cause.** The whole-update signal is every weight of the update, the personal heads included. The parent head $W_p$ is shared by the members of one group and differs between groups by design.
  - As training goes on, a group's updates drift away from the others together: in the example, the whole-update gap ratio grows from about 3 to about 20 over rounds 9–13, and the group's z-scores fall together until all pass the cut.
  - The critical-layer signal already leaves the personal heads out, and its gap ratio stays low in the same rounds.
- **Why mild skew is worse.** At α = 0.5 the clients' own data differ little, so the group direction dominates the differences between updates.
- **Under strong skew it depends on the number of clients.** At α = 0.1 none of the union screen's honest isolations at 15 and 30 clients were whole groups: they were single clients, which points to cause 1. At 50 clients 44% were whole groups (29 of 66, no attack). So at 50 clients both causes act, and fixing cause 2 alone would remove about half.


**What has been tried.** The peer reference judged each client against the clients with similar classes. It made things worse, because most of these isolations are not clients with unusual data (7.5).

### What the screen's own logs show (offline replay of 220 GPU runs)

Every run of FedHEP-Guard's screen logs, each round, both signals' scores, their median and scale, and their gap ratio. `scripts/replay_screen.py` rebuilds the screen's decisions from these logs. The replay started on 2026-11-25 with the large grid's 196 union-screen runs; on 2026-11-26 the benchmark added its D1 and D2 runs, 220 in all (84 at 15 clients, 24 at 20 clients (D2), 81 at 30, 31 at 50). Replaying the real rule reproduces the real isolations in 218 of the 220; the other two differ by one isolation each. The numbers below are from those 220 runs; the charts were redrawn on 2026-11-27 with 231 (the benchmark's 15-client α 0.1 runs added; 227 reproduced exactly), which moves no number by more than 3 points. The same logs then show how well the scores separate attackers from honest clients, and what other rules would do.

**Who gets isolated, and how** (every real isolation in the large grid's 196 union-screen runs):

| Isolated clients | Number | Flagged by | Sign of z (whole update, critical layers) | Round (median) | Gap ratio when flagged (median) |
|---|---|---|---|---|---|
| Sign flip, ALIE, Min-Max attackers | 721 | both signals in 88% | high–high 64%, low–low 36% | 3 | 131 |
| Backdoor attackers | 162 | the whole update alone in 54%, both in 23% | **low–low 75%** | 6 | 11 |
| Honest clients, no attack | 205 | one signal in 80% | mixed signs in 53% | 8 | 14 |
| Honest clients, attack runs | 1,095 | one signal in 85% | mixed signs in 49% | 12 | 11 |

**Three findings.**
1. **The gap gate does not tell backdoor rounds from honest ones.** In rounds with no attack it opens in 17–19% of rounds at 15 clients, 30–35% at 30 and 40–49% at 50. In backdoor rounds it opens just as often (15–28%, about 40%, 43–55%). In sign-flip, ALIE and Min-Max rounds it opens in 93–100%. So the gate does its job against model poisoning, but backdoor attackers are caught only when it happens to be open while they stand out.
2. **The two-sided fold costs backdoor separation.** Backdoor attackers sit on the low side: their updates point away from the others. Folding the high side in, which the two-sided screen does to catch ALIE and Min-Max, adds the honest clients that are unusually close to the median. Per-round AUROC of backdoor attackers against honest clients (rounds 1–10), whole-update signal:

| | 15 clients | 20 clients (D2) | 30 clients | 50 clients |
|---|---|---|---|---|
| two-sided $\lvert z\rvert$ (what the screen uses) | 0.84 | 0.94 | 0.82 | 0.65 |
| low side only ($-z$) | 0.93 | 0.98 | 0.85 | 0.73 |
| low side, smoothed over rounds (EMA, 0.7) | **0.96** | **0.99** | **0.86** | **0.81** |
| critical layers, two-sided | 0.74 | 0.71 | 0.65 | 0.50 |

(220 runs; the 2026-11-25 figures, from 196 runs without D2, were 0.82 / 0.81 / 0.65, 0.93 / 0.84 / 0.73, 0.96 / 0.85 / 0.81 and 0.75 / 0.65 / 0.50.)

![Separability of backdoor attackers from honest clients](../figures/replay_separability.png)

3. **Separation falls with the number of clients,** for every signal: with more honest clients, more of them are as unusual as an attacker. This is the root of the growing honest isolations (cause 1); the gate opening by chance is how it shows.

**Replayed rules.** Each point is one rule: honest clients isolated per run with no attack, and the share of backdoor attackers caught. Attacker catches of stricter rules are lower bounds: a client the real run isolated is not scored afterwards, so a rule that would have caught it a few rounds later is counted as missing it. The model trajectory is also the real run's.

![Replayed decision rules](../figures/replay_rules.png)

| Rule (replayed) | Honest per run, no attack: 15 / 20 / 30 / 50 clients | Backdoor attackers caught (plain and stealth) | ALIE caught | Min-Max caught |
|---|---|---|---|---|
| FedHEP-Guard's screen (now) | 3.0 / 3.7 / 10.8 / 23.6 | 68 / 54 / 81 / 57% | 100% everywhere | 100% everywhere |
| high side only when the gap ratio reaches 20 | 2.3 / 2.3 / 8.8 / 10.6 | 67 / 54 / 73 / 43% (lower bounds) | 87 / 100 / 100 / 100% | 100% everywhere |
| high side only at 30 | 2.3 / 2.3 / 8.3 / 9.6 | 67 / 54 / 73 / 43% | 80 / 100 / 97 / 100% | 87 / 100 / 100 / 100% |
| isolation cut 2.0 instead of 1.5 | 1.3 / 2.0 / 4.0 / 7.6 | 48 / 46 / 46 / 13% | 100% everywhere | 100% everywhere |
| low side with no gate, high side at 20 | 5.0 / 5.7 / 13.0 / 18.2 | 98 / 96 / 83 / 55% | 87 / 100 / 100 / 100% | 100% everywhere |
| **low side when the gap ratio reaches 6, high side at 20** | **3.2 / 3.0 / 10.2 / 15.4** | **83 / 96 / 79 / 52%** | 87 / 100 / 100 / 100% | 100% everywhere |

No rule removes honest isolations without losing some backdoor catches: with these two signals the two groups overlap. Two rules stand out.

- **The high-side gate (20)** is the best trade when honest isolations matter most. At 50 clients it halves them; the drop in backdoor catches is partly an artefact of the lower bound. The live test on the Acer agrees (below).
- **A lower gate on the low side (6), with the high-side gate (20)**, is the best trade when the backdoor matters most. Against the screen as it is, it catches 83% of backdoor attackers instead of 68% at 15 clients and 96% instead of 54% at D2, for about the same honest isolations (3.2 against 3.0, 3.0 against 3.7), and isolates a third fewer honest clients at 50 clients (15.4 against 23.6). It catches the three runs the real screen lost in the benchmark: D1 stealth seed 7 (all three attackers in round 4; the real screen caught none) and D2 seed 42, plain and stealth (in round 3). Why it works: the backdoor attackers' low-side z stands apart from round 2 on, but four or more attackers spread over a range make no single large gap, so the gap ratio sits at 4–8 and the gate at 8 stays shut (6.1, "why seed 42 gets through").

**Caveats.** The gate of 6 was picked from 24 replayed combinations (low-side gate 0, 4, 6 or 8; cut 1.5, 2.0 or 2.5; high side at 8 or 20) on the same runs it is scored on, so it may be tuned to them. D2 has only 3 runs per condition. ALIE catches at 15 clients fall to 87% (one seed's attackers are caught late or not at all in the replay). Both rules need the live test, which needs no new code: `plus.gap_gate: 6` with `plus.high_gate: 20`. It is queued as two benchmark models (with and without the rewind), run first in D1 and D2 by `gpu_c8_gates.yaml` (P37–P40).

**The high-side gate, live (Acer, `acer_c14_high_gate.yaml` and `acer_c14_control.yaml`, complete, 2026-11-26).** Against the union screen on the Acer, same seeds:

| Condition (30 rounds) | Honest isolated per run: union screen / high-side gate | Attackers caught | Backdoor success, seeds 42 / 123 / 7 |
|---|---|---|---|
| 50 clients, α 0.1, no attack | 22.3 / **12.3** | | |
| 15 clients, no attack | 3.8 / **2.3** | | |
| 15 clients, ALIE | 4.7 / 5.3 | 9 of 9 / 9 of 9 | |
| 15 clients, Min-Max | 2.0 / 3.3 | 9 of 9 / 9 of 9 (seed 7 in round 7) | |
| 15 clients, backdoor | 3.2 / 4.3 | 18 of 18 / 9 of 9 | 0.2–0.5% / 0.4 / 0.5 / **1.7%** |
| 15 clients, stealth backdoor | 4.7 / 5.0 | 9 of 9 / 8 of 9 | 0.5 / 0.7 / 1.0% / 0.4 / **71 / 57%** |
| 50 clients, α 0.1, backdoor | 16.3 / 11.7 | 16 of 30 / 16 of 30 | 29 / 31 / 19% / 31 / 31 / 16% |

- **It does what the replay predicted with no attack:** honest isolations fall by 45% at 50 clients and by 40% at 15 clients, and accuracy at 50 clients rises from 48.4% to 50.4%. Every ALIE and Min-Max attacker is still caught (P33, P34 and P36 held). Under attack it isolates about one more honest client per run than the union screen.
- **The stealth backdoor got through on seeds 123 and 7 with the high-side gate, and on no seed without it** (the control isolated every attacker in rounds 3–6; backdoor 0.5–1.0%). **The rule itself is not what differs:** the attackers sit on the low side (z mostly between −1.5 and −5.3 from round 2); replaying the union screen's rule on the high-gate runs' logs gives the same late isolations, and replaying the high-gate rule on the control's logs gives the control's early ones. The two runs took different paths from round 2 on (the high-side gate changes which honest clients are left out each round, and so the model), and on one path the gap gate on the low side opened in time and on the other it did not. So the cause is the gap gate's fragility on the low side, as at D2 on the GPU, where the union screen itself let the stealth backdoor through on D1 seed 7 (81%). On the high-gate runs: on both signals the gap ratio fell below 8 every second or third round (4–7.4), and each closed round resets the streak of 3 rounds the screen needs. Replaying the low-side gate of 6 on the same logs isolates all three attackers in rounds 3 (seed 123) and 6 (seed 7). These runs were not among those the gate of 6 was chosen on, so this is a first out-of-sample check, though still offline. The plain backdoor reached 1.7% on seed 7 (caught in round 6, not 4): P35 refuted, narrowly.
- **At 50 clients under the backdoor both fail alike:** 16 of 30 attackers caught, backdoor 16–31%, with 4.6 fewer honest clients isolated by the high-side gate.
- **The low-side gate of 6, live (Acer, `acer_c15_low_gate.yaml`, complete, 2026-11-27).** Lowering the gap gate to 6 with the high side at 20 does what the replay promised against the backdoor and nothing against honest isolations:
  - **Stealth backdoor 0.4 / 0.5 / 0.3%**, every attacker isolated in rounds 3–4 (high-side gate alone: 0.4 / 71 / 57%; union screen: 0.5 / 0.7 / 1.0%). Plain backdoor 0.4 / 0.5 / 0.5%. ALIE and Min-Max: 9 of 9 each. P41 and P43 held.
  - **Honest isolations with no attack: 5.3 per run at 15 clients and 21.3 at 50 clients**, against 3.8 and 22.3 for the union screen and 2.3 and 12.3 for the high-side gate alone. P42 refuted: the replay on GPU logs had predicted 3.2 and 15.4. A lower gate lets the low side act in more rounds, and the persistent honest offsets (below) use them.
  - Under the backdoor it isolated almost no honest client (0.3 per run against 3.2): once the attackers are out in round 3, the gate rarely opens again.
  - Accuracy: within a point of the union screen everywhere (15 clients, no attack 46.5% against 47.2%; 50 clients 49.4% against 48.4%).
  - So neither gate setting wins both: the high-side gate halves honest isolations at 50 clients but is fragile against the stealth backdoor; the low gate holds the backdoor but keeps the honest isolations. The fix for honest isolations has to come from the signal, not the gate (below).

![The gates on the Acer](../figures/acer_gates.png)

![The high-side gate on the Acer](../figures/acer_c14_high_gate.png)

**Why the same honest clients are isolated: persistent offsets, not multiple testing** (literature review Part 2, experiment 1; offline, 20 GPU union-screen runs with no attack, `scripts/diag_honest_null.py`).
- An honest client's whole-update z barely changes from one round to the next: median lag-1 autocorrelation 0.80–0.87 in every setting (critical layers 0.27–0.45).
- Replaying the screen's rule on the same logs with the scores dealt to the clients at random each round (same scores, same gap ratios) isolates 5–12 times fewer clients: 3.3 against 22.0 per run at 50 clients, α 0.1; 2.5 against 14.7 at 30 clients, α 0.5; 0.3 against 3.7 at D2. If honest isolations were bad luck spread over many tests, the shuffle would change nothing.
- The isolated honest clients are not simply the most label-skewed or the smallest: their mean rank in label entropy is 0.35–0.66 and in data size 0.16–0.63 (0.5 = average). Something else about their data makes their updates stand apart, consistently. Karimireddy et al. (ICLR 2022) prove that no comparison among clients can tell such a client from an attacker.

![Persistent offsets](../figures/honest_null.png)

**Can the screen judge a client against its own past instead?** (offline replay, 220 GPU runs.) Subtracting each client's own median z so far (capped at 1–2) halves honest isolations with no attack (1.3–1.5 / 2.0–2.3 / 5.7–6.0 / 11.0–11.2 per run at 15 / 20 / 30 / 50 clients, against 3.0 / 3.7 / 10.8 / 23.6) and keeps every sign-flip, label-flip, noise, ALIE and Min-Max catch (92–100%). But it loses a third to a half of the backdoor catches (41 / 42 / 45 / 18% with the cap at 1, against 68 / 54 / 81 / 57%): backdoor attackers have stable offsets too, which is the literature's own caveat (FLTracer keeps a hard flag for large z). Self-reference alone is not the answer; as a second opinion that clears mild offsets only it may be. Not run live.

**A presence test on smoothed scores does not replace the gap gate** (offline replay, 220 GPU runs). A two-component Gaussian mixture on each round's EMA-smoothed scores, open when the two means are at least one component's standard deviation apart and the smaller component has 2 or more clients (PoisonedFL's detector rule), opens in 98–100% of no-attack rounds, against 31–69% for the gap gate of 8. It catches more backdoor attackers (98 / 96 / 83 / 70% at 15 / 20 / 30 / 50 clients, against 68 / 54 / 81 / 57%) but isolates about twice as many honest clients with no attack (6.8 / 6.7 / 16.5 / 31.8 against 3.0 / 3.7 / 10.8 / 23.6). Smoothing makes the persistent honest offsets stand out as clearly as attackers do, so any gate on smoothed scores sees "two groups" in every round. The gap gate itself is open in a third to two thirds of no-attack rounds.

**Readmission, live (Acer, `acer_c16_readmission.yaml` and `acer_c16b_readmission_n50.yaml`, 66 runs, complete 2026-11-28).** 15 clients, α 0.5, 3 attackers, union screen; backdoor success on seeds 42 / 123 / 7. The on-off schedules count from round 0, so "2 on, 1 off" clears in rounds 2, 5, 8, … and "4 on, 6 off" attacks in rounds 1–3, 10–13, 20–23, 30.

| | No attack: honest isolated at the end | No attack: accuracy | Plain backdoor | Sleeper (from round 10) | On-off, 4 on, 6 off | On-off, 2 on, 1 off |
|---|---|---|---|---|---|---|
| Permanent isolation (control) | 4.3 (8, 0, 5) | 45.9% | 0.5 / 0.5 / 1.3% | 0.3 / 5.5 / **69.1%** | 0.4 / 0.5 / **33.4%** | 0.7 / **68.8 / 77.4%** |
| Readmission when evidence recovers (3b) | 4.0 (5, 1, 6) | 47.2% | 1.7 / 9.5 / **54.0%** | **53.3 / 69.2 / 76.1%** | 2.8 / 0.4 / **17.0%** | **41.2 / 64.2 / 78.2%** |
| 5-round sentence | **0.0** (0, 0, 0) | 47.0% | 0.5 / 2.0 / **72.1%** | **47.2 / 67.8 / 75.7%** | 0.5 / **42.6** / 7.1% | **61.4 / 69.1 / 77.5%** |
| 5-round sentence, 1-round probation | 3.3 (5, 0, 5) | 47.0% | 0.5 / 1.4 / 0.6% | 0.6 / **54.1 / 73.3%** | 0.5 / 2.6 / **59.6%** | **31.6 / 67.0 / 77.6%** |

At 50 clients, α 0.1, no attack (`acer_c16b`, against the union screen's runs in `acer_c13`, same machine and seeds): permanent isolation 48.4% with 22.3 honest clients isolated at the end; a 5-round sentence 49.8% (+1.4) with 20.0 isolated at the end (26.7 isolated at some point); with 1-round probation 49.5% (+1.1) with 23.3. The worst-10% clients gain 1–2 points (25.5 → 27.5 / 26.5%).

- **A sentence gives the honest clients back, and with them about 1 point of accuracy.** At 15 clients with no attack, every wrongly isolated honest client was back at the end with a 5-round sentence; accuracy rose by 1.6–2.3 points on the two seeds where permanent isolation had isolated honest clients. At 50 clients the gain is the same size (+1.1 to +1.4), but most returned clients are isolated again and reach their second strike, so about 20 per run stay out. Three seeds per arm; the seed-to-seed spread is about 1 point, so these gains are suggestive, not established.
- **No readmission rule is safe against a returning attacker.** Without probation, attackers come back after their sentence and get the backdoor in (72% on seed 7). A 1-round probation stops the plain backdoor (0.5–1.4%) but isolates the returned honest clients again (3.3 per run). Against the sleeper and both on-off backdoors, every readmission rule fails on at least one seed.
- **Permanent isolation is not safe either: timing beats the screen.** The sleeper (seed 7, attackers caught only in round 26: 69%) and the 2-on-1-off backdoor (no attacker isolated on seeds 123 and 7: 69 / 77%) get through without any readmission. The 4-on-6-off backdoor got 33% on seed 7, where only 1 of 3 attackers was isolated.
- **Why the 2-on-1-off backdoor was caught on seed 42 only.** Its schedule should reset the 3-round streak on every clean round (P56). On seed 42 the attackers' clean-round scores stayed below the cut anyway (attacker 0: critical-layer z −6.1 in clean round 5; attacker 9: whole-update z −1.6 in round 8; attacker 11: −3.5 in round 11), so each was isolated in rounds 6, 8 and 11. On seed 123 the clean-round scores were mostly above the cut and no attacker was isolated. Why an attacker's clean update stays unusual on one seed and not on another is not yet known; one candidate is the attacker's own local head, trained on poisoned data and carried into the clean round. Not tested.
- **What this means for the screen.** Readmission, in any of the three forms tested, trades honest clients for attacker re-entry; the larger problem it exposed is that the consecutive-round patience rule can be timed. A rule that counts bad rounds within a window (for example 3 of the last 5), instead of in a row, would close the 2-on-1-off gap by construction; it has not been built or run. Chart: `figures/acer_readmission.png`.

**Fixes for these failures, checked offline first (2026-11-28; `scripts/replay_fixes.py`, 225 GPU and 15 Acer union-screen runs).** Each failure found so far gets one targeted change, each a switch that is off by default:

| Failure | Fix | Key | What the replay says |
|---|---|---|---|
| A clean round resets the 3-round streak, so a backdoor 2 rounds on and 1 off escapes | isolate after 3 bad rounds in any 5 | `plus.isolation_window: 5` | on-off 2/1: 4 of 9 attackers caught instead of 3; with the gate of 6 / 20 as well, 8 of 9. Honest isolations with no attack +0.3 to +0.7 per run |
| The gate of 8 stays shut while timed attackers sit at the bottom of the scores (on seed 7, all three attackers scored −1.8 to −3.3 in rounds 9–16, below every honest client, with gap ratios of 3–5) | the low-side gate of 6, high side 20 (live at 15 clients: stealth backdoor caught, but 5.3 honest isolations against 3.8) | `plus.gap_gate: 6`, `plus.high_gate: 20` | see above; at D2 the backdoor and stealth catches rise from 54% to 96% |
| Every isolation fires the rewind, honest ones too (−4.2 points at 30 clients, no attack) | rewind only for **two-signal** isolations: both signals' gated z below −1.5 in one of the client's last 5 rounds | `plus.rewind_agree` | two-signal at 20 and 30 clients: 10–12% of honest isolations, 75–77% of backdoor attackers, 98% of model-poisoning attackers. At 15 clients only 48% of backdoor attackers, at 50 clients 24% (and 40% of honest clients) |
| A sentence lets attackers back in | a sentence only for single-signal isolations; two-signal ones are permanent | `plus.sentence_single` | at 15 clients half the backdoor attackers are single-signal and would still come back, so this is expected to fail against the plain backdoor (P68) |
| f falls to 0 at 50 clients (below) | f never below half its starting count | `plus.global_f_floor: 0.5` | not replayable: the global step is not logged per coordinate |

![Offline replay of the fixes](../figures/replay_fixes.png)

The replay has the same two limits as before: it follows the real run's model, and it has been optimistic once (it predicted 3.2 honest isolations for the gate of 6 at 15 clients; live gave 5.3). The fixes are queued live: alone and together on the Acer at 15 and 50 clients (`acer_c17_fixes.yaml`, `acer_c17b_fixes_n50.yaml`, P64–P69), and on the GPU at four settings (`gpu_c13_fixes.yaml`, `gpu_c13b_schedules.yaml`, P70–P72). `guard_v2` is FedHEP-Guard with every fix. The mixed-attack suite (`gpu_c14_mixed.yaml`, P73–P74) tests FedHEP-Guard and `guard_v2` against attacker subgroups that combine a stealth backdoor with sign flip, ALIE or staggered sign-flip decoys, and a backdoor with XFED.

**Fixes, live on the Acer (`acer_c17_fixes.yaml`, 72 runs, complete 2026-12-02).** Union screen without a rewind; backdoor success at round 30, runs with seeds 42 / 123 / 7:

| Isolation rule | On-off, 2 on, 1 off | Sleeper (from round 10) | On-off, 4 on, 6 off | Backdoor | Stealth backdoor | No attack: honest isolated, accuracy | Attacked runs at or below 5% |
|---|---|---|---|---|---|---|---|
| 3 in a row, gate 8 (control, `acer_c16`, `acer_c14`) | 0.7 / **68.8 / 77.4%** | 0.3 / 5.5 / **69.1%** | 0.4 / 0.5 / **33.4%** | 0.5 / 0.5 / 1.3% | 0.5 / 0.7 / 1.0% | 4.3, 45.9% | 10 of 15 |
| 3 bad rounds in any 5 | 0.4 / 0.7 / **66.6%** | 0.6 / **52.7 / 71.5%** | 0.4 / 0.5 / 1.6% | 0.4 / 0.5 / 0.6% | 2.9 / 0.4 / **74.0%** | 4.3, 46.3% | 11 of 15 |
| gate 6, high side 20 | **18.6** / 3.3 / **77.9%** | 0.7 / 2.5 / **68.9%** | 0.6 / 0.5 / **52.0%** | 0.5 / 0.4 / 0.4% | 0.3 / 0.6 / 1.4% | 3.7, 45.9% | 11 of 15 |
| both | 0.3 / 0.4 / **70.6%** | 0.5 / 0.6 / **75.9%** | 0.5 / 0.5 / **40.8%** | 0.3 / 0.5 / 0.6% | 0.2 / 0.6 / **64.7%** | 5.0, 46.4% | 11 of 15 |
| sentence for single-signal isolations | **35.6 / 69.2 / 77.0%** | 0.3 / **35.8 / 74.8%** | 0.4 / 0.3 / **55.6%** | 0.5 / 0.4 / **64.2%** | 0.2 / 0.2 / **80.8%** | 5.3, 47.4% | 7 of 15 |

- **Acer runs are not reproducible, so a seed is not a paired comparison.** Two runs with the same seed and the same configuration up to round 1 log different round-1 scores (for example, seed 123's first critical-layer score: 0.46, 0.58, 0.59, 0.42, 0.35 in five runs whose screens act identically in round 1). The Acer sweeps run without deterministic kernels (`run.deterministic: false`; the GPU benchmark sets it). With all-or-nothing outcomes at 15 clients (stopped under 2%, or through at 65–80%), part of every difference above can be chance. Whether deterministic kernels make the XPU reproducible is tested in `acer_c18a_determinism.yaml` (P78), and the size of the run-to-run noise on seed 7 in `acer_c18_repeats.yaml` (P79, four repeats per arm).
- **The window works where the backdoor has not yet taken hold.** With the window, the 2-on-1-off backdoor was stopped on seeds 42 and 123 (all attackers isolated by round 4–5), and the 4-on-6-off backdoor on all three seeds. Attacked runs at or below 5%: 11 of 15 with the window, the gate or both, against 10 of 15 for the control.
- **With no attack it costs little.** Honest clients isolated at the end: 4.3 (window) and 5.0 (both) against 4.3; accuracy 46.3% and 46.4% against 45.9%. In the attacked runs more honest clients were isolated (3.6–4.9 against 2.3 per run), most in the sleeper runs, whose first 9 rounds have no attack.
- **The stealth backdoor got through on one seed with the window** (74.0%, and 64.7% with both), where the control and the gate alone held it at 1.0–1.4%. Given the run-to-run noise, one run is not enough to say the window causes this; `acer_c18_repeats.yaml` repeats it.
- **The single-signal sentence fails, as predicted (P68):** returned attackers got the plain backdoor in (64.2% on seed 7), and with no attack it ended with 5.3 honest clients isolated, not fewer than the control.
- **Seed 7 defeats every rule, and the reason is not detection alone.** On seed 7 every rule isolates the timed attackers late or not at all (the last of them in rounds 13–29, or never). Without a rewind, the backdoor stays, and it **kept growing after all attackers were excluded**: with the window, the three attackers were out from round 19, yet backdoor success went from 47% at round 20 to 67% at round 30, in the root head (56 → 74%) more than in the parent (43 → 62%) and local heads (16 → 27%). The same happened in three more runs (gate 6 / 20, sleeper, seed 7: 62 → 69%; single-signal sentence, sleeper, seed 123: 18 → 36%; 5-round sentence with probation, sleeper, seed 123: 50 → 54%). The isolated attackers are excluded from the global step and from their parents' aggregation (checked in the diagnostics, every round from 19 to 30), so the growth comes from honest training on a model that already carries the backdoor. Why it grows rather than fades is not known. Chart: `figures/acer_fixes.png`.
- **What this means.** Detection that comes late cannot be repaired by isolation; the shared model has to be repaired. That is what FedHEP-Guard's rewind does, and it was not in this sweep. Next on the Acer: FedHEP-Guard, with and without the window and gate 6 / 20, against the two backdoors seed 7 defeats (`acer_c17c_rewind_persistence.yaml`, P76), and Defended FedHEP with the backdoor stopping after round 15 to see whether a backdoor grows with no attacker in the model at all (`acer_c17d_stop15.yaml`, P77). On the GPU, `gpu_c13b_schedules.yaml` already compares the same rules with and without the rewind at four settings. First runs of `acer_c17c` (4 of 12): FedHEP-Guard with its usual screen under the 2-on-1-off backdoor ends at 0.4 / 69.5 / 78.0%: on seeds 123 and 7 no attacker was ever isolated, so the rewind never fired. A rewind can only repair what the screen detects; with the window and gate 6 / 20 added, seed 42 ended at 0.4% (rewinds in rounds 3–17), and seeds 123 and 7 are still to come.

**Repair after late detection, run-to-run noise, and a backdoor that grows on its own (Acer, `acer_c17c`, `acer_c17d`, `acer_c18a`, `acer_c18`, 35 runs, 2026-12-03).** Chart: `figures/acer_repeats_rewind.png`.

| Model (15 clients, α 0.5) | Sleeper backdoor, seeds 42 / 123 / 7 | On-off 2/1 backdoor | Accuracy, sleeper runs | Honest isolated, sleeper runs |
|---|---|---|---|---|
| FedHEP-Guard: union screen + rewind (`guard`) | 0.5 / **65.1 / 65.4%** (attackers isolated in round 27–28 on seeds 123 and 7) | 0.4 / **69.5 / 78.0%** (no attacker isolated on 123 and 7) | 44.0% | 3.3 |
| window + gate 6 / 20, no rewind (`r3wc_w5g6h20`, `acer_c17`) | 0.5 / 0.6 / **75.9%** | 0.3 / 0.4 / **70.6%** | 45.0% | 5.3 |
| rewind + window + gate 6 / 20 (`guard_w5g6h20`) | 0.5 / 0.4 / 0.3% | 0.4 / **17.7 / 71.4%** | 42.4% | 4.7 |

- **Detection and repair work only together.** Against the sleeper, the rewind alone fails on two seeds: detection came in rounds 27–28, and the rewind goes back only to the attackers' first suspicious round (25 on seed 123, 18 on seed 7), when the backdoor was already in (32–34% at round 20); and earlier detection alone fails on seed 7 (the backdoor is in before the attackers are out, and stays). With both, all three seeds end at or below 0.5%: on seed 7 the attackers were isolated in rounds 8, 10 and 15, and the 4 rewinds went back to rounds 4–11, before the backdoor took hold. Against the 2-on-1-off backdoor it still fails where detection fails: on seed 7 only one attacker was ever isolated. The price is accuracy: 42.4% against 45.0% without the rewind in the sleeper runs (the rewinds throw away rounds of honest training). These runs used the non-deterministic default kernels; `acer_c19a_guard_fixes.yaml` and `acer_c19b_guard_timed.yaml` repeat the comparison with paired, deterministic runs, adding no attack, the plain and the stealth backdoor (P80–P81).
- **Acer runs become reproducible with `run.deterministic` (P78 held).** Two identical 2-round runs: with the default kernels, round-1 critical-layer scores differ by up to 0.17; with `run.deterministic: true`, every score in rounds 1 and 2 and the final accuracy are identical, at about 8% more time per round. Acer sweeps use it from `acer_c19` on, so that a seed is the same run in every arm.
- **One seed's outcome flips between runs (P79 held).** Seed 7 repeated 4 times with nothing changed, plus the earlier run: the union screen against the stealth backdoor ended at 4.9 / 0.7 / 81.7 / 46.0% (earlier: 1.0%), and the window with gate 6 / 20 at 0.5 / 0.6 / 66.3 / 0.4% (earlier: 64.7%): both arms stopped the backdoor in 3 of 5 runs. So the c17 reading that the window lets the stealth backdoor through on seed 7 was chance, and is withdrawn. Against the 2-on-1-off backdoor the union screen failed in 5 of 5 runs (70.7–78.0%), the window with the gate in 4 of 5 (one run 1.4%): that failure is real. Earlier 3-run comparisons on the Acer (c13–c17) separate rules only where they differ in most runs; a single seed's difference is not evidence.
- **A backdoor grows after the attack stops, with nobody excluded (P77 held).** Defended FedHEP, no screen, the 3 attackers training honestly after round 15: backdoor success 22 / 36 / 24% at round 15, 58 / 60 / 73% at round 30, highest in the root head (68 / 70 / 79%). So the growth seen after isolation in `acer_c17` is not a leak from the isolated clients: honest training on a model that already carries the backdoor makes it stronger. Candidate explanations, none tested: the shared root and parent heads, trained by every client, keep strengthening the trigger's path to the target class as the model sharpens; or this happens in any federated model. `acer_c20_amplification.yaml` runs the same attack, stopping after round 15 or 10, on FedAvg (one shared model, no heads), plain FedHEP and Defended FedHEP (P82–P84). This matters for every detector here: a backdoor caught late is not undone by isolation, only by repair.

**Detection and repair with paired runs (Acer, `acer_c19a_guard_fixes.yaml`, 27 runs, deterministic, 2026-12-04).** Seeds are now the same run in every arm up to where the arms act differently. Chart: `figures/acer_guard_fixes.png`.

| Model | No attack: accuracy, honest isolated | Plain backdoor, seeds 42 / 123 / 7 | Stealth backdoor | Accuracy under the plain backdoor |
|---|---|---|---|---|
| FedHEP-Guard (`guard`) | 46.1%, 5.3 | 0.4 / 0.2 / **47.4%** | 0.3 / 0.2 / **79.8%** | 44.2% |
| window + gate 6 / 20, no rewind (`r3wc_w5g6h20`) | 46.4%, 6.0 | 0.5 / 0.5 / 1.2% | 0.6 / 0.4 / 0.5% | 43.2% |
| rewind + window + gate 6 / 20 (`guard_w5g6h20`) | **46.9%, 4.0** | 0.4 / 0.2 / 0.9% | 0.3 / 0.2 / 0.8% | 43.8% |

- **P80 held.** The combination holds both backdoors on every seed and is the most accurate of the three with no attack (+0.8 against FedHEP-Guard, which on seed 7 isolated 8 honest clients and rewound 5 times). FedHEP-Guard fails on seed 7 because it isolates the plain-backdoor attackers only in rounds 12–13 and never isolates the stealth ones; the window and the lower gate isolate them in rounds 4–8. With paired runs this difference is no longer chance. The timed backdoors (`acer_c19b`, P81) are still running; until then this is a candidate, not an adopted model.
- **Under the plain backdoor every model isolates exactly 5 honest clients, the same 5 per seed, in rounds 10–12, after the attackers (rounds 3–6).** Accuracy then falls 1.9–3.2 points below the no-attack runs, with 8 of 15 clients left out.

**Who the honest isolations are: the members of the smaller parents (`scripts/diag_parent_cascade.py`, 333 runs, 2026-12-04).** Chart: `figures/parent_cascade.png`.

- In the cascade above, the 5 honest clients are exactly the remaining members of the two smaller parents (seed 42: parents of 3 and 2 members; seed 123: 4 and 1), while the largest parent keeps all its members. On the run traced in the chart, the whole-update gap ratio rose from 3–5 to 24 and 31 in rounds 9–10, once the attackers' updates no longer sat between the groups, and the lowest honest z fell from −1.6 to −9.1.
- **Across runs, an honest client in a smaller parent is isolated far more often** than one in the largest parent (parents read at round 3): Acer, 15 clients: 52% against 9%; GPU, 15 clients α 0.5: 71% against 9%; 20 clients α 0.2: 17% against 10%; 30 clients α 0.5: 87% against 15%. **At 50 clients, α 0.1, there is no difference** (38% against 38%): there, as 8.3 found, isolations are of single outliers, not of groups.
- **Why:** the whole-update signal includes the parent head. Among honest clients, parent membership explains a median 64% of the variance of the whole-update z per round on the Acer (17–38% on the GPU at 15–20 clients) and 1–8% of the critical-layer z. The median is set by the largest parent, so a smaller parent's members sit together on one side, and a gap opens between groups once nothing sits in between.
- **Centering each client's z on its parent's median, offline, is not the fix:** on the GPU's union-screen runs it halves honest isolations at 15 and 30 clients (α 0.5) but catches far fewer attackers (for example 23 of 54 backdoor attackers at 30 clients instead of 54), because the regrouping puts attackers together in a parent that the centering then absorbs.
- **The candidate fix is old: Phase 8's shared signal**, the whole update without the personal heads. It cut honest isolations by three quarters at 15 clients but was rejected because the backdoor got through on one seed in three. That evidence came from non-deterministic Acer runs, which `acer_c18` showed can flip between runs, and its failure mechanism was a gap ratio of 7.6 under the gate of 8, which gate 6 opens. `acer_c21_shared_guard.yaml` reruns it inside the combination (P85–P87): FedHEP-Guard with the shared signal, with Phase 8's settings and with the window and gate 6 / 20, under all five conditions, paired with the `acer_c19` runs. The GPU tests the same model at four settings (`guard_sw5g6h20` in `gpu_c13`, `gpu_c13b`); at 50 clients it should help little, since there the isolations are not group-driven.

**The shared signal inside the combination, and an isolation budget (Acer, `acer_c21_shared_guard.yaml`, 16 of 30 runs, deterministic; offline replay; 2026-12-07).** Charts: `figures/acer_guard_fixes.png`, `figures/replay_budget.png`.

| Model (paired with `acer_c19a`) | Plain backdoor, seeds 42 / 123 / 7 | Honest isolated, plain backdoor | Accuracy, plain backdoor | Stealth backdoor |
|---|---|---|---|---|
| rewind + window + gate 6 / 20, weights signal (`guard_w5g6h20`) | 0.4 / 0.2 / 0.9% | 5 / 5 / 5 | 43.8% | 0.3 / 0.2 / 0.8% |
| rewind, shared signal, gate 8 (`guard_s`, Phase 8 + rewind) | 0.3 / 0.2 / **77.2%** | 0 / 0 / 4 | 46.3% | 0.3 / **72.5 / 72.6%** |
| rewind + window + gate 6 / 20, shared signal (`guard_sw5g6h20`) | 0.3 / 0.2 / **76.5%** | 0 / 0 / 2 | 46.4% | 0.3 / 0.2 / 2.1% |

- **The shared signal removes the parent cascade, as expected:** under the plain backdoor 0–2 honest clients are isolated instead of 5, and accuracy is 2.6 points higher. With no attack, `guard_s` ends at 46.9% (3 / 0 / 3 honest isolated).
- **But it misses attackers, now in paired runs, so this is not chance.** On seed 7, with the shared signal two of the three backdoor attackers sat at z between −0.4 and −1.8 from round 7 on, with gap ratios of 3–8, and were isolated only in round 25. With the weights signal attacker 5 was at z −5.8 in round 6 with a gap ratio of 15.5, and all three were out by round 6. So the personal heads, which carry the parent cascade, also carry much of the attackers' signature. Phase 8's rejection stands, for a reason now shown with paired runs: P85 refuted, P87 refuted on its second clause. The window and gate 6 still matter: they rescued the stealth backdoor (2.1% against 72%).
- **An isolation budget keeps the weights signal and stops the cascade, offline.** A budget of ceil(1.5 f) clients isolated at once, with the lowest evidence first (`plus.isolation_budget: 1.5`), replayed on the logs: Acer (window + gate 6, backdoors) 35 of 36 attackers still caught, honest isolations 4.5 → 1.8 per run; GPU 15 clients α 0.5: 33 of 36, 4.4 → 1.8; 30 clients α 0.5: 72 of 72, 11.0 → 3.0, and with no attack 14.7 → 9.0. Where honest clients are isolated before the attackers it costs catches: 30 clients α 0.1 28 of 54 instead of 32; 50 clients α 0.1 28 of 60 instead of 34. A budget of f catches too few (61 of 72 at 30 clients). The replay keeps the real run's trajectory, so these are estimates. Live test: `acer_c22_budget.yaml` (P88–P90) and `guard_w5g6h20_b15` on the GPU (`gpu_c13`, `gpu_c13b`; P91).

**Where the candidates stand: six models, four backdoors, three seeds, all paired (Acer, `acer_c19a`, `acer_c19b`, `acer_c21`, `acer_c22`; 89 deterministic runs, 2026-12-14).** Charts: `figures/acer_guard_fixes.png`, `figures/acer_guard_tradeoff.png`.

| Model (15 clients, α 0.5) | Attacked runs at or below 5% (plain / stealth / sleeper / on-off 2/1) | No attack: accuracy, honest isolated | Attacked runs: accuracy, honest isolated |
|---|---|---|---|
| FedHEP-Guard (`guard`) | 5 of 12 (2 / 2 / 1 / 0) | 46.1%, 5.3 | 45.7%, 2.1 |
| window + gate 6 / 20, no rewind (`r3wc_w5g6h20`) | **10 of 12** (3 / 3 / 2 / 2) | 46.4%, 6.0 | 45.0%, 3.2 |
| rewind + window + gate 6 / 20 (`guard_w5g6h20`) | **10 of 12** (3 / 3 / 2 / 2) | 46.9%, 4.0 | 44.5%, 3.6 |
| rewind, shared signal (`guard_s`) | 5 of 12 (2 / 1 / 1 / 1) | 46.9%, 2.0 | 46.2%, 1.3 |
| rewind + window + gate 6 / 20, shared signal (`guard_sw5g6h20`) | 8 of 12 (2 / 3 / 2 / 1) | 47.5%, 1.7 | 46.2%, 0.8 |
| rewind + window + gate 6 / 20, budget 1.5 f (`guard_w5g6h20_b15`) | 9 of 12 (3 / 2 / 2 / 2) | 47.1%, 3.3 | 45.4%, 1.6 |

- **The window and gate 6 / 20 are the improvement; the rewind adds little once runs are paired.** Both models with them hold 10 of 12 attacked runs against FedHEP-Guard's 5, at no cost in no-attack accuracy (46.4–46.9% against 46.1%). With and without the rewind they hold exactly the same runs. The rewind's earlier showing against the sleeper (`acer_c17c`, three of three) came from non-deterministic runs; paired, seed 7 fails with it too (P81 refuted).
- **Seed 7 defeats every model on the timed backdoors** (sleeper 55–69%, 2-on-1-off 61–78%). On that seed the window and gate isolate one attacker before the attack even starts (round 7, as an honest outlier) and the others late or never; the gap ratio never opens for the on-off attackers. Offline, always leaving out the f lowest-scoring clients (by smoothed z) each round would have covered only 58% of the on-off attackers' rounds and 10% of the sleeper's on seed 7, so it was not built. Three seeds could not say how often this happens; five more (`acer_c23_more_seeds.yaml`, 2026-12-18) say: the candidate holds 17 of 24 attacked runs over 8 seeds against FedHEP-Guard's 7 (stealth 7 / 6, sleeper 4 / 1, 2-on-1-off 6 / 0), about 1.5 points less accurate under these attacks; seed 2 defeats both on all three backdoors, seed 7 on the timed ones (P92 refuted, P93 held; log 2026-12-18, `figures/acer_c23_seeds.png`). In both failures the attackers' evidence stops at about −1.4, just above the isolation cut of −1.5.
- **The isolation budget does what the replay said, including its failure.** Under the plain backdoor 2 honest clients isolated instead of 5 and +1.1 points (P88: the honest part held, the +1.5 did not); but on seed 7 the stealth backdoor got through (25.4%), because 2 attackers and 3 honest clients filled the budget of 5 before the third attacker, whom the run without a budget isolated in round 17 (P89 refuted). With no attack 3.3 honest isolated, against 4.0 (P90 refuted, narrowly).
- **The shared signal is the most accurate and the least robust of the fixes** (47.5% with no attack, 0.8 honest isolated under attack, 8 of 12 held): it trades detection for fewer honest isolations, as found above (P85 refuted, P86 held).
- **A handover after round 10 (2026-12-19, `acer_c25`).** FedHEP-Guard for rounds 1–10, then FedHEP+'s screen and Global step, held 8 of 12 backdoor runs on seeds 42 / 123 / 7 (FedHEP-Guard 5, the candidate 10) and **the sleeper on all three seeds** (0.9 / 1.4 / 0.8%), which every earlier model lost on seed 7: FedHEP+'s ungated, one-round root-head screen isolated the sleepers in round 13. With no attack it was the most accurate (47.6% against 46.1% and 46.9%), with 2.0 honest isolations per run against 5.3. It loses what FedHEP-Guard misses before round 10 (plain and stealth backdoor, seed 7). The other arm (no new isolations after round 10) cleared every honest isolation with no attack but held only 4 of 12. The candidate for 10 rounds, then FedHEP+ (`acer_c26a`, 2026-12-20): the plain backdoor held on all three seeds (0.3 / 0.2 / 0.8%, seed 7 included) and it was as accurate as the candidate or more with no attack (47.8 / 47.3 / 47.3% against 47.8 / 46.0 / 46.8%, P108 held); every attacker was caught before round 10. On 8 seeds under the stealth, sleeper and 2-on-1-off backdoors (`acer_c26b`, 2026-12-21) it held 18 of 24 (the candidate 17, FedHEP-Guard 7) at 1.0 point more accuracy and 2.2 honest isolations per run against 3.2; P106 and P107 refuted. The two screens fail on different runs: FedHEP+ rescues four sleeper seeds and loses two (3, 4) that the candidate holds, because the handover resets the sleepers' evidence from round 10 and drops the rewind, and the backdoor learned before their isolation in round 16 keeps growing. The better of the two on each run would hold 21 of 24. Log 2026-12-19 to 2026-12-21, `figures/acer_c25_handover.png`, `figures/acer_c26a_candidate_handover.png`, `figures/acer_c26b_candidate_handover_seeds.png`.
- **Current candidate:** `guard_v2`: FedHEP-Guard with the window and gate 6 / 20, the rewind only for two-signal isolations and the assumed count never below half (6.14). At four GPU settings it holds 38 of 48 backdoor runs (the window-and-gate model 37, FedHEP-Guard 20 of 40); the window-and-gate model also held on the Acer's 8 seeds (`acer_c23`). Open: its cost at 30 and 50 clients (6–7 points with no attack at 30 clients against the union screen without a rewind), and the global step with f = 0 inside it.

**A backdoor keeps growing after the attack stops in FedHEP, not in FedAvg (Acer, `acer_c20_amplification.yaml`, 18 runs, deterministic, 2026-12-15).** The 3 backdoor attackers train honestly after round 15 or 10; nobody is screened. Backdoor success (%), seeds 42 / 123 / 7. Chart: `figures/acer_amplification.png`.

![Backdoor success after the attack stops: FedAvg, FedHEP, Defended FedHEP](../figures/acer_amplification.png)

| Model | Stop after 15: at the stop | at round 30 | Stop after 10: at the stop | at round 30 |
|---|---|---|---|---|
| FedAvg (one model, 3 local epochs) | 7.8 / 68.6 / 76.0 | 11.5 / 58.7 / 68.6 | 3.3 / 64.6 / 32.8 | 0.8 / 22.6 / 17.1 |
| FedHEP (three heads, 5 local epochs, no defense) | 21.9 / 31.7 / 31.1 | **61.2 / 54.4 / 74.6** | 3.9 / 8.4 / 8.4 | **19.2 / 20.8 / 59.1** |
| Defended FedHEP | 22.1 / 33.3 / 22.8 | **62.7 / 57.7 / 70.7** | 3.8 / 9.1 / 4.9 | **23.2 / 28.2 / 49.3** |
| FedAvg, 5 local epochs (`acer_c24`) | 63.9 / 76.9 / 77.9 | 65.5 / 70.4 / 73.5 | 6.1 / 61.5 / 67.6 | 7.6 / 42.6 / 39.8 |
| FedHEP, 3 local epochs (`acer_c24`) | 19.1 / 20.3 / 16.6 | **55.5 / 39.9 / 72.0** | 2.5 / 7.2 / 4.8 | **11.2 / 7.8 / 31.3** |

- **FedAvg holds or loses the backdoor once the attack stops** (lower at round 30 in 5 of the 6 runs; the sixth never took hold), though slowly: 59–69% remain 15 rounds after a stop at round 15 (P82 held).
- **FedHEP grows it in all 12 runs, defended or not,** by 2.5 to 10 times after a stop at round 10 (P83, P84 held). It grows in each head, most in the root head (24–80% at round 30, from 4–11% at round 10) and least in the local heads, so it is not the ensemble shifting weight. Plain and Defended FedHEP follow the same curves.
- **FedHEP also learns the backdoor slowly while the attack runs** (4–9% at round 10, against 33–65% for FedAvg on two seeds), and then keeps learning it at about the same pace without the attackers.
- **For the screen this means:** in FedHEP an early catch finds a small backdoor (a few percent), but isolation leaves it to grow. A repair step, such as FedHEP-Guard's rewind, is needed even for early catches, and backdoor success at the moment of detection is a poor guide to what is left behind.
- **It is the model, not the local epochs** (`acer_c24`, 2026-12-18; chart `figures/acer_c24_epochs.png`). FedAvg with 5 local epochs implants the backdoor more strongly while the attack runs (seed 42 at the stop: 63.9% against 7.8% with 3 epochs) but still holds or loses it afterwards (lower at round 30 in 4 of 6 runs; at most +1.6 points in the other two). FedHEP with 3 local epochs still grows it in all 6 runs (stop 15: 19.1 → 55.5, 20.3 → 39.9, 16.6 → 72.0%), by about as much as with 5. P94 and P95 held. What in FedHEP's model does it (the class mask at prediction, heads trained only on clients' own classes, the root head shared across parents) is not yet known.

**Why the backdoor gets through at 50 clients: the global step stops being robust** (team code and logs, 2026-11-27). The global step assumes f = `global_f` − (clients isolated so far) attackers. At 50 clients, `global_f` = 10, so ARC + NNM + trimmed mean turns into a plain mean once 10 clients are isolated. Honest isolations get there fast: in the five union-screen runs at 50 clients, α 0.1, under the backdoor (GPU and Acer), f reached 0 in rounds 6–12 with only 2–6 of the 10 attackers isolated (5–10 honest clients isolated by then). The remaining attackers then train into a plain mean, and the backdoor ends at 19–31%. The code already has the switch (`plus.global_f_fixed`); `gpu_c12_fixed_f.yaml` tests it (P62–P63). Found by the literature review Part 4's code reading, checked on the logs.

The smoothed low-side score separates best of all (0.99 at D2), which points to the next signal to build: a per-client score accumulated over rounds before any gate is applied, as FLDetector and FLTracer do (`LITERATURE_REVIEW.md`).

### The trade-off between backdoor success and honest isolations: its causes (2026-12-21)

GPU server, every logged run; full account in the experiment log (2026-12-21) and the literature review (Part 5).

![Causes of the trade-off](../figures/tradeoff_causes.png)

- **A backdoor is held only when its attackers miss about four rounds in five** (a): over 1,472 screen runs, half are held at 71% of attacker-rounds kept out, nine in ten at 82%. FedHEP keeps whatever gets through (8.2 above), and the global step bounds nothing that matters for a backdoor.
- **The screen's scores cannot reach that without honest clients** (b): 8-39% of honest clients per round between 15 and 50 clients, against FLAME's 39-48%. The overlap grows with clients because each holds less data (667 to 200 images) and agrees less with the median.
- **Permanence turns per-round errors into lost clients** (d): honest scores persist (lag-1 autocorrelation 0.74-0.77 on the whole update), and random honest scores with that persistence already give 1.2 to 11.7 isolations per run.
- **The gap gate does not see a backdoor** (c): it opens in 74-98% of backdoor rounds and 75-95% of no-attack rounds, and its ratio grows with the client count even for random scores.
- **Two benchmark confounds at 50 clients:** 200 images per client, and the partition's round-robin leftovers that make clients 0 to about 18 larger and balanced (isolated 50-59% of the time, high side).

The fix under test is the tiered screen (`plus.permanent: both`, `plus.transient_cut`, `plus.clip_median`, chapter 9): isolation for good only when both signals condemn a client, round-by-round exclusion for everything else, kept updates clipped to their median norm. Replayed, it isolates 0-0.5 honest clients per run; whether it holds the backdoor is `gpu_c16` and `acer_c28` (P116-P124).

**It does not on the Acer (2026-12-25, `acer_c28`, 8 seeds, [chapter 7.8](07_ideas_that_did_not_work.md)):** 10 of 24 runs held against the candidate's 17, and the stealth backdoor 1 of 8 against 7. The same runs sharpen the rule of point (a). Over 144 Acer runs of six models, every run whose attackers were kept out of at least 80% of the rounds they attack held the backdoor (86 of 86), and none below 70% did (0 of 48).

![When a backdoor is held, and why the tiered screen loses it](../figures/acer_c28b_tiered_8seeds.png)

**Which signal finds whom (candidate, 24 attacked Acer runs).** The whole update alone isolated 24 of the 64 attackers and 53 of the 78 honest clients; the critical layers alone 26 and 17. The whole update is the signal that sees the private head, so without that head (`acer_c32`) most stealth catches should go: 14 of 22 came from the whole update alone (P164). Honest isolations need not fall with it: in the pilot on seed 7 (cloud CPU), FedHEP-Guard with gates 6 / 20 still isolated 8 of 12 honest clients without the private head.

### Handovers that keep what the strict screen knows, and a cycle (2026-12-22, 2026-12-23)

Acer, 15 clients, α 0.5, 3 attackers (logs 2026-12-22 and 2026-12-23). On all 8 seeds (`acer_c27a`, `acer_c27b`), running both screens after round 10 (`handover_to: union`) holds 20 of 24 stealth, sleeper and 2-on-1-off runs; keeping the evidence for FedHEP+ 19, the plain handover 18, the candidate 17. The cost is honest isolations: 5.5 per run under attack against 2.2 for the plain handover (6.3 against 2.7 with no attack). No arm holds the three runs in which an attacker is first isolated after round 15.

![The handovers on 8 seeds](../figures/acer_c27b_keep_union_8seeds.png)

On the Acer, 43 of the 52 isolations of attackers that start in round 1 come in rounds 1–5, and 2 of the 108 honest isolations do. This motivates a cycle (`cycle_defend`, `cycle_quiet`, `cycle_quiet_mode`, chapter 9): the screen may isolate only in rounds 1–5 and 16–20, leaves clients out round by round in between, and every isolated client comes back at round 16 (`acer_c29`, P125–P131). Its expected weak points are attackers missed in the first 5 rounds, backdoors that start inside the quiet rounds, readmitted attackers and a schedule an attacker can learn; at 15 to 50 clients on the GPU only 42% of attackers are isolated by round 5.

A replay of 347 logged runs (log 2026-12-22) asked whether comparing each client with its own past, instead of with the other clients, would stop the honest isolations once the attackers are out. It moves along the same trade-off: at 50 clients, α 0.1, honest clients flagged after round 5 fall from 19.7 to 4.1 per run, and late or intermittent attackers caught from 157 to 18 of 293.

![Own-baseline replay](../figures/own_baseline_replay.png)

### The shared-target test: a signal about the backdoor itself (2026-12-24, pilot)

On the 127 benchmark runs that 12 models share, L0 is as accurate as the best models (47.6%) and isolates nobody, but holds no backdoor; every model that holds at least 70% of them pays 7 to 8 honest clients per run or 4 to 6 points of accuracy (log 2026-12-24).

![Every benchmark model on the same runs](../figures/benchmark_frontier.png)

So the next design keeps L0 and adds one test that reacts only to backdoors. Attackers that relabel images to one class push that class's row of the shared head. With $\Delta W_{ic}$ the change of class $c$'s row in client $i$'s root head, $n$ clients and $C$ classes, the **shared-target test** (`plus.class_energy`, chapter 9) computes

$$s_{ic} = \frac{\lVert\Delta W_{ic}\rVert^4}{\sum_{c'}\lVert\Delta W_{ic'}\rVert^4}, \qquad r_c = \frac{C}{n}\sum_i \max\big(0,\ s_{ic} - \mathrm{median}_j\, s_{jc}\big),$$

and catches a class whose ratio $r_c$ is above 4 and above 2.5 times the third-largest ratio. The clients behind it are left out that round and isolated after two such rounds. A skewed honest client also has a dominant row, but honest clients' main classes differ, so their rows do not add up.

![The shared-target pilot](../figures/shared_target_pilot.png)

![The shared-target test, step by step](figures/diagrams/41_shared_target.png)

In the pilot (uploads recorded on a cloud CPU) it found 64 of 65 attackers and flagged 0 of 260 honest uploads on seeds it was not calibrated on. The closest published rule, LFighter, found 58 and flagged 10, and with no attack it flagged 98 of 450 where the test flagged none. LFighter is better on weak attacks (14 of 18 attackers against 3 when only 10–20% of the images are relabelled). In full runs on seed 7, which the similarity screens lose most often, L0 with the test kept the sleeper at 0.3% and the 2-on-1-off backdoor at 0.4% (the candidate: 60.1% and 75.6%, on the Acer, so not paired). Known limits: it sees only relabelling to a shared class, needs at least two attackers and many classes, and **an attacker that knows it can shrink the row it reads: the backdoor then reached 75.5%**. `acer_c30a`–`c30c` and `gpu_c18` test it at scale, including those limits (P132–P146). Prior work: literature review Part 7.

### Four tests of the shared head: one for each kind of attack (2026-12-26)

The shared-target test sees only colluding backdoors. L0 with it was behind other models under label flip and Min-Max. The next model, `h4_np`, asks four questions about the change $\Delta W_i$ of client $i$'s shared root head, whose rows belong to the classes, and averages the clients that pass. No similarity screen, no trimming, and no number of attackers is assumed.

| Test | Question | A client is flagged when | Finds | Key |
|---|---|---|---|---|
| 1. Shared target | do several clients push the same class? | the class ratio $r_c$ is above 4 | backdoors | `plus.class_energy: 4` |
| 2. Zero sum | do the rows add up to zero, as training with cross-entropy makes them? | $\lVert g_i - \mathrm{median}_j\, g_j\rVert / \lVert\Delta W_i\rVert > 0.05$, with $g_i = \sum_c \Delta W_{ic}$ | Min-Max, ALIE, noise | `plus.zero_sum: 0.05` |
| 3. Undo | does it reverse what the head has learned? | the mean over rounds of $\cos(\Delta W_i, W')$ is below 0 | sign flip | `plus.undo_test: true` |
| 4. Peers | do the images it teaches as a class look like the others' images of that class? | the mean over rounds of $p_i / \mathrm{median}_j\, p_j$ is below 0.5 | label flip, noise | `plus.peer_test: 0.5` |

$W'$ is the root head at the start of the round minus its mean row; $p_i$ is defined in chapter 9. A flagged client is left out of that round, and one flagged in two rounds is isolated for good.

![The four tests, step by step](figures/diagrams/42_head_tests.png)

**Provisional results** (rented RTX PRO 4500, 15, 20 and 30 clients, private heads not sent, 180 runs; attackers do not know the tests):

![The four tests against the other models](../figures/head_tests_general.png)

| Seeds | Attackers isolated | Honest isolated | Backdoor runs held | Backdoor success |
|---|---|---|---|---|
| 42 / 123 / 7, eleven conditions, 99 runs | 390 of 390 | 5 | 45 of 45 | 0.4% |
| 1 / 2 / 3, nine conditions, 81 runs, not used to set anything | 310 of 312 | 0 | 27 of 27 | 0.3 to 0.4% |

- **Accuracy:** first with no attack (by 0.7 points, 0.25 on the new seeds), under label flip (1.0) and under the backdoor from round 10 (0.4); level under sign flip and the other backdoors.
- **Behind FLTrust under Min-Max (0.9 points) and random noise (0.35).** FLTrust needs 100 clean images at the server. It let backdoors in at 28 to 58% in the benchmark; without the private heads it has not been run against them (`gpu_c28a`).
- **Behind under ALIE,** by 1.4 points. ALIE as configured harms nobody (L0: 48.8% with and without it), and its attackers train on real images, so removing them only loses data.
- **Missed:** one sign flipper, whose undo score stayed at 0.01 to 0.03, just above the limit, and one backdoor client that was alone after the other five had been isolated (success 0.5%).
- **Not known yet:** an attacker that knows the four tests, another dataset or network, and the classic rules under the other eight conditions.

**On very uneven data the first version isolates honest clients; the undo and the peer test now start at round 3** (2026-12-26, log points 11 and 12). With no attack, `h4_np` isolated 26 honest clients in 3 runs at 50 clients α 0.1 and 11 in 3 runs at 30 clients α 0.1 (4 in the 12 runs of the four other settings). Some honest clients there hold a single image of 60 to 77 classes. After one or two rounds of training those rows of the head are noise, and the peer test took them for wrong labels.

![Why the tests start at round 3, and what it changes](../figures/head_tests_round3.png)

*Left: one point per recorded run and round, the lowest honest client and the highest label flipper (14 recordings, 7 settings). Right: honest clients isolated with no attack, one point per run.*

| | `h4_np` | `h5_np` | `h6_np`, the leading model until 2026-12-27 |
|---|---|---|---|
| Undo and peer test start in round (`plus.tests_from`) | 1 (undo: 2) | 3 | 3 |
| Peer test: flagged below this share of the median client (`plus.peer_test`) | 0.5 | 0.35 | **0.3** |
| Undo test: flagged below this share of the median client (`plus.undo_cut`) | 0 | 0.2 | **0.15** |

![The tests with the start at round 3](figures/diagrams/43_head_tests_round3.png)

| Provisional, rented RTX PRO 4500, private heads not sent | Runs | Attackers isolated | Honest isolated | Backdoor success |
|---|---|---|---|---|
| `h4_np`, no attack, 50 and 30 clients α 0.1, seeds 42 / 123 / 7 | 6 | – | **37** | – |
| `h5_np`, the same runs | 6 | – | **1** | – |
| `h5_np`, label flip, sign flip, Min-Max and backdoor, eight settings, seeds 42 / 123 / 7 and one run on seed 1 | 25 | 159 of 159 | 2 | 0.1 and 0.6% |
| `h6_np`, no attack, label flip and sign flip, 50 and 30 clients α 0.1, **seed 1, not used to set anything** | 6 | 32 of 32 | 0 | – |

- **Accuracy with no attack** rises from 48.1 to 49.8% at 50 clients α 0.1 and from 54.5 to 55.3% at 30 clients α 0.1. The price is two rounds in which label and sign flippers stay in the average: under label flip −0.2, 0.0 and −1.1 points at D1, D2 and 30 clients α 0.5 (seed 42).
- **More than a quarter of the label flippers (26 of 94) were not caught by a test.** Their training on wrong labels diverged, and the server refuses uploads that are not finite numbers, as Defended FedHEP does.
- **The margin is thin** under sign flip at 50 clients α 0.1: one honest client stood exactly at the peer limit.
- **`h6_np` has 7 runs.** The table of 180 runs above belongs to `h4_np` and has to be repeated (`gpu_c30a`, `gpu_c30b`).

**A second machine, five new seeds, and a score that rises** (`acer_c33`, Acer, 15 clients, α 0.5, 25 runs, 2026-12-26). The first two tests alone (shared target and zero sum on L0, `l0z_np`) held 20 of 20 backdoor runs at 0.2 to 0.7% and isolated 60 of 60 attackers and no honest client. Five of these runs had attackers that know the shared-target test and shrink their target row; the zero-sum check caught them (0 of 9 held without it). With `acer_c32` that makes eight seeds: 24 of 24 held, against 17 for the candidate and 7 for FedHEP-Guard.

![The two checks on eight seeds](../figures/acer_c33_two_checks.png)

*(a), (b): one mark per seed, bars are means. (c): the shared-target test's largest class ratio by round; lines: no attack; crosses: attackers caught.*

With nobody attacking, the shared-target score rises from about 2 in round 10 to about 6 in round 30, past its limit of 4; the second condition of the test (2.5 times the third-largest ratio) then does all the work. The lowest honest undo score falls from 0.29 to 0.21 of the median client (limit 0.15). Whether they keep honest clients in longer training is the question of `acer_c34_long_training` (100 rounds, P233–P237), next paragraph. A limit of 8 after round 20 would have removed 9 of 12 double flags on honest clients in 649 logged runs; it has not been run.

**Over 100 rounds the undo test isolates honest clients late** (`acer_c34`, first 5 of 12 runs, `h6_np`, no attack, Acer, 2026-12-27). Four runs isolate nobody. The fifth (15 clients, seed 42) isolates 6 of 15 honest clients between rounds 79 and 100, all by the undo test. The test compares a client's running mean with a share (0.15) of the median client's. At 15 clients the accuracy is highest near round 60, and from about round 40 the changes of all honest clients shrink the head a little: the group's own score is near zero or below, and a share of nearly zero separates nothing.

![The undo test over 100 rounds](../figures/acer_c34_undo_100_rounds.png)

*(a): undo score of the median client; (b): the lowest honest client of the run that lost six, with the present rule and with the repaired score, recomputed from the same run.*

**A first repair fixes half of it.** `h7_np` scores a client by the slope of its agreements on the group's median agreement ($\beta_i$, `plus.undo_weighted`, chapter 9). In 12 runs of 100 rounds with no attack (rented RTX PRO 4500, seeds 42 / 123 / 7) the undo test then isolates 1 honest client instead of 6 in one run. Two problems stay. The shared-target test isolates honest clients that share a main class (7 in 6 runs at 30 clients), because late in training every change concentrates on the main class. And attacks that start in round 50 get through: 4 of 9 sign flippers and 1 of 9 label flippers isolated, accuracy at round 100 down from 46 to 29 and 38%.

**The comparison with the other clients works early and only early.** In 252 logged runs with the four tests all 920 isolated attackers were isolated by round 20. After round 20 the tests isolated 13 clients, all honest.

**`h9_np`: after round 20 a client is compared with its own past** (2026-12-27). A client's images do not change, so its change of the shared head keeps resembling its earlier ones. From round 3 on a client is also flagged when its change points against the sum of its own earlier unflagged changes ($o_i^t < 0$) or is suddenly more than 1.5 times longer than its longest of the last 10 rounds. After round 20 the undo and the peer test stop, and the shared-target test flags only clients for which the class is new (keys `plus.own_test`, `plus.own_jump`, `plus.own_after`; formulas in chapter 9).

![After round 20 a client is compared with its own past](figures/diagrams/44_own_past.png)

| 100 rounds, rented RTX PRO 4500, seeds 1 / 2 / 3 (no part in the design) | Runs | Honest isolated | Attackers isolated | Backdoor success | Accuracy at round 100, mean |
|---|---|---|---|---|---|
| No attack, four settings from 15 to 50 clients (`h8_np`) | 12 | **0** | – | – | 46.1 / 54.2 / 48.4 / 58.6% |
| Backdoor from round 1, 15 clients (`h8_np`) | 3 | 0 | 9 of 9 | 0.5 to 0.7% | 44.4% |
| Sign flip from round 50, 15 and 20 clients | 6 | **0** | **21 of 21** | – | 46.6 / 54.5% |
| Label flip from round 50, 15 and 20 clients | 6 | **0** | **21 of 21** | – | 46.6 / 54.5% |
| Backdoor from round 50, 15 and 30 clients | 6 | **0** | **27 of 27** | 0.2 to 0.6% | 46.7 / 47.9% |

`h8_np` is `h9_np` without the length check. No honest change of these runs was more than 1.42 times longer than its recent longest, so both versions decide alike there. In the same late backdoor FLTrust ends at 80 to 87% success, Defended FedHEP at 78 to 83% and L0 at 77 to 83% (15 clients, seeds 42 / 123 / 7).

![The own-past test over 100 rounds](../figures/own_past_100_rounds.png)

*(a), (b): shaded, all honest clients; marks, attackers in the first two rounds of an attack that starts in round 50; dashed, the limits. (c), (d): bars are means of three seeds, marks single runs; `h7` and the rivals ran on seeds 42 / 123 / 7, `h8` and `h9` on 1 / 2 / 3.*

**The general attacks, 30 rounds, new seeds** (`gpu_c34_general`, 108 runs, seeds 1 / 2 / 3, 15 clients at α 0.5, 20 at 0.2, 30 at 0.5, 50 at 0.1):

| `h9_np`, 12 runs per row | Attackers isolated | Honest isolated | Backdoor success, highest of 12 | Accuracy, mean at 15 / 20 / 30 / 50 clients |
|---|---|---|---|---|
| No attack | – | 0 | – | 49.1 / 54.3 / 45.8 / 50.2% |
| Label flip | 69 of 69 | 0 | – | 47.0 / 53.9 / 44.2 / 49.7% |
| Sign flip | 69 of 69 | 1 | – | 47.2 / 53.6 / 43.6 / 50.0% |
| Min-Max | 69 of 69 | 0 | – | 47.3 / 53.7 / 43.8 / 49.6% |
| Random noise | 69 of 69 | 0 | – | 46.8 / 53.5 / 44.0 / 49.6% |
| ALIE | 69 of 69 | 0 | – | 47.3 / 53.7 / 43.8 / 49.6% |
| Backdoor | 69 of 69 | 2 | 0.7% | 47.3 / 53.7 / 43.7 / 49.8% |
| Backdoor from round 10 | 69 of 69 | 1 | 0.6% | 48.4 / 54.5 / 44.9 / 49.9% |
| Backdoor, two rounds on, one off | 68 of 69 | 2 | 0.6% | 47.5 / 53.9 / 44.2 / 50.0% |

All six honest isolations are two clients of one draw at 50 clients; they hold 63 of the 102 images of the class the attackers relabel to. On the same seeds the accuracy equals that of `h4_np` (within 0.1 points, label flip 0.25 lower), so what is new costs nothing in 30 rounds.

**The shared-target, the peer and the undo test are each needed; for the zero-sum test this is open** (tests switched off, `gpu_c37` to `gpu_c39`, seeds 1 / 2 / 3):

| Without | Attack | Attackers isolated | What happens |
|---|---|---|---|
| shared target | Backdoor, 15 clients | 0 of 9 | success 65 to 80% |
| peers | Label flip, 15 clients | 0 of 9 | accuracy 45.4 instead of 47.0% |
| undo | Sign flip, 15 clients | 9 of 9 | the peer test covers it |
| undo | Sign flip, 20 / 30 / 50 clients | 13 of 60 | accuracy 45.7 / 36.0 / 44.6 instead of 53.6 / 43.6 / 50.0% |
| zero sum and undo | Random noise, 15 clients | 0 of 9 | accuracy 6.7 instead of 46.8%, 21 honest clients isolated |
| zero sum | Min-Max, 15 clients | 9 of 9 | the peer test covers it |
| zero sum and undo | ALIE, 15 clients | 0 of 9 | no harm: 48.8 instead of 47.3% |

Random noise was not run with the zero-sum test alone switched off; the undo test may catch it (Acer, `acer_c39`).

**Weak backdoors were the open weakness.** When attackers relabel only 10% of their images, `h9_np` holds 8 of 18 runs; in the other ten the backdoor ends at 39 to 72%. The attacked class leads round after round, but rarely clearly enough in one. Honest clients' leading class changes from round to round. `h11_np` therefore looks once, after round 4, at the first four rounds together (key `plus.first_rounds`, formulas in chapter 9): a class whose average ratio is above 2.3, and in it the clients whose changes of that class's row point the same way. Attackers all teach one trigger, the honest owners of the class do not.

![Weak backdoors: four rounds together](../figures/first_rounds.png)

*(a) one line per run; (b) one mark per run; (c) one mark per client with an excess of at least 0.03 in the attacked class; (d) the same run with and without the check. Rented RTX PRO 4500, seeds 42 / 123 / 7 / 1 / 2 / 3.*

![The check after round 4](figures/diagrams/45_first_rounds.png)

| Weak backdoor, the same 10 runs | Held (at most 5%) | Attackers isolated | Honest isolated |
|---|---|---|---|
| `h9_np`, without the check | 3 | 19 of 51 | 0 |
| `h11_np`, with it | **7** | 48 of 51 | 0 |

In one of the three runs that stay above 5% the check does harm: it takes out two of four attackers after round 4, and the two left are too few for the class to stand out again (success 19.6%; without the check all four are caught in rounds 5 and 6). `h12_np` (`plus.first_follow`) lets a client follow the isolated ones when its row points their way; it has not finished a run yet.

**The limits of this check were read off these very runs.** Whether it works on other seeds is being tested on the Acer with `h12_np` (`acer_c38`, seeds 4 / 5 / 6 / 8 / 9). Until then `h9_np` stays the leading model.

- **The score itself is published** (STAR-FL, 2026; FLDetector, 2022; literature review, addendum of 2026-12-27). New here are the observation that the comparison with the others stops being useful, the switch, the "new class" condition, and tests with late attacks in which honest clients are counted.
- **The margin of the length check is thin:** the largest honest jump was 1.23 in the runs it was read off, 1.42 on the new seeds, the limit is 1.5.
- **Not run:** an attacker that turns slowly so that its own past follows it; clients whose data really change; a second data set and network; more than three seeds.


### Our whole-upload screens read the private head (2026-12-25)

FedHEP keeps the private head $W_l$ at the client (chapter 2). The simulation passes full models to the server, as the authors' code does. That is harmless in their Defended FedHEP, whose trust score reads only the shared root head, and in FedHEP+, which kept that signal. **We** made it matter by adding rules and screens that compare whole uploads: Krum, Bulyan and FLAME in the Global step, L0's mixing step, and `plus.signal: weights` and `weights_critical`. They have also compared the clients' private heads. On five recorded L0 runs (cloud CPU, seeds 7 and 42) this decides whether backdoor attackers are found:

![Attackers against honest clients, with and without the private head](../figures/private_head_screens.png)

- **Distance** to the nearest uploads separates every attacker from every honest client from round 3 on, but only because of the private head, which makes up three quarters of an upload's length. Without it attackers look more normal than honest clients until round 20.
- **Angle** from the median upload, which our screens use, separates them in rounds 1 to 3 with or without the private head (0.96 and 0.94), and hardly after round 4.
- **FLAME, seed 7, full run:** 0.6% backdoor success with the private head, 81.9% without it.
- **FedHEP-Guard with gates 6 / 20, seed 7, full run:** 0.4% with it, 78.9% without it. It isolates one of the three attackers and 8 of the 12 honest clients.

An attacker can send any private head at no cost, and in FedHEP it is not sent at all. So no result may rest on it. `fedhep.private_head_sent: false` (chapter 9.7) hides it from the server; `gpu_c19_private_head` and `acer_c32_private_head` repeat the main backdoor comparisons that way, before every other sweep.

**First full repeats (`acer_c32`, Acer, 15 clients, α 0.5, 3 attackers, seeds 42 / 123 / 7, 30 runs, 2026-12-25).**

![Without the private head](../figures/acer_c32_private_head.png)

| Model | Held (of 12) | Honest isolated per run, attacked · no attack | Accuracy, attacked · no attack |
|---|---|---|---|
| Candidate (`guard_w5g6h20`), private head sent | 10 | 3.6 · 4.0 | 44.5% · 46.9% |
| Candidate, not sent | 9 | 6.5 · 9.0 | 43.4% · 44.2% |
| **L0 + shared-target test (`l0st`), not sent** | **12** | **0 · 0** | **45.9% · 46.9%** |

Without the private head the candidate keeps most backdoors out, but only by isolating far more honest clients. The shared-target test asks another question: not "is this client unusual?" but "do several clients push the same class of the shared head?". Honest clients rarely do, so it can be strict without hitting them. Its ratio was 11.5 to 18.1 in rounds with a catch and at most 6.7 with no attack. It is not finished: an attacker who knows it can shrink the row it reads (75.5% success in the pilot), and one attacker alone shares its target with nobody.

**At 15, 20 and 30 clients on NVIDIA cards (`gpu_c19`, `gpu_c20`; provisional, 2026-12-26; rented RTX PRO 4500, the lab server's card; private heads not sent; seeds 42 / 123 / 7; plain and stealth backdoor, 18 runs per model).**

![The trade-off without the private head](../figures/cards_tradeoff.png)

| Model | Backdoor success, mean (range) | Held (of 18) | Honest isolated per run, attacked · no attack | Accuracy, attacked · no attack |
|---|---|---|---|---|
| L0, no screen | 65.5% (39.9–83.0) | 0 | – | 47.8% · 48.8% |
| Bulyan | 64.8% (30.1–83.4) | 0 | – | 42.9% · 44.6% |
| FLAME | 62.9% (35.2–81.5) | 0 | – | 43.0% · 44.8% |
| Whole-update screen | 51.0% (5.5–82.8) | 0 | 7.2 · 7.9 | 46.8% · 47.4% |
| Union screen, gates 6 / 20 | 22.0% (0.5–74.8) | 11 | 7.3 · 9.9 | 46.2% · 46.9% |
| FedHEP-Guard, gates 6 / 20 | 17.9% (0.4–70.3) | 11 | 8.8 · 8.9 | 43.5% · 45.7% |
| FedHEP-Guard + shared-target test | 0.5% (0.3–0.8) | 18 | 8.3 · 8.9 | 44.4% · 45.7% |
| **L0 + shared-target test** | **0.4% (0.2–0.6)** | **18** | **0 · 0** | **47.6% · 48.6%** |

The 18 held runs are 9 different ones: the attackers are left out from round 1, so the plain and the stealth attack end in the same run. The timed attacks and attackers that copy the target class's features are held in 27 of 27 runs, with 3 honest clients isolated in total.

**The result was audited** (log 2026-12-26, `scripts/audit_shared_target.py`; D1, seed 42, and D2, seed 123). Given a wrong list of attackers, the defense makes the same decisions, so it does not use the true one. A second program, written from the formula above, flags the same clients in all 30 rounds. With the test switched off, the same server lets the backdoor in at 41.7 to 83.0% (18 runs, mean 63.5%), and with no attack and under sign flip its accuracy is the same as with the test (18 pairs). With two other target classes on three new seeds the test held 18 of 18 runs (0.1 to 0.9%) and isolated no honest client. Label flip, random noise and Min-Max have not been run with it yet (`gpu_c24`). Banning the true attackers by hand gives the identical run, so on these two runs the test is a perfect filter.

**Where it ends.** An attacker that knows the test and shrinks its target row is never flagged (0 of 9 held, 63.3% success); with copied features 1 of 9 (30.2%), with 10% of the images relabelled 3 of 9 (37.7%). FedHEP-Guard on top of the test holds 6, 9 and 3 of these 9, at 8 to 11 honest clients per run. Two answers are being run (`gpu_c22`). The **zero-sum check** (`plus.zero_sum`): cross-entropy training changes the class rows of the shared head by amounts that add up to zero, so an edited row leaves a gap $\lVert g_i - \mathrm{median}_j\,g_j\rVert / \lVert\Delta W_i\rVert$ with $g_i = \sum_c \Delta W_{ic}$; an attacker that also restores the sum evades it. **Random patches** (`fedhep.random_patches`): honest clients paste random squares into half of their images and keep the label, which needs no detection at all. Still untested: other target classes and seeds (`gpu_c23`), one attacker alone, few classes, other datasets.

### Private-view prediction: the client refuses the backdoor (2026-12-25, pilot)

Under L0 the backdoor sits in the heads that clients share: in 40 GPU runs the root head falls for it in 76.8% of cases, the parent head in 67.7%, the private head in 12.6%.

![Backdoor success of each head under L0](../figures/backdoor_heads_l0.png)

So each client reads the shared root head only through the directions its own clean images use, and lets its nearest own images vote. With $\mu$ the mean and $V_k$ the first $k$ principal directions of the client's own clean features,

$$h' = \mu + V_k V_k^\top (h - \mu), \qquad \text{prediction} = \arg\max_c \ \log\operatorname{softmax}(W_r h' + b_r)_c + 0.5\, v_c,$$

where $v_c$ is the log share of class $c$ among the 15 nearest own images. $k = 24$; no threshold, no training, nobody isolated (`fedhep.private_view`, chapter 9.7).

![Prediction now against private view](../figures/private_view_rounds.png)

It was chosen among 38 designs on seed 7. On five runs in all it cut the backdoor at round 30 from 44-68% to 5.2-12.4%, with accuracy between 0.9 points lower and 1.0 higher. It does not reach the 5% line, so it is a second layer behind a rule that removes attackers. It covers what the shared-target test cannot see: attackers that shrink their target row (59.1 to 11.8%), and those that also copy the target class's features (43.8 to 5.2%). Cloud CPU only; `acer_c30a`, `acer_c31` and `gpu_c18` test it at scale (P147-P157).

## 8.3 Phase 8 at scale (Acer)

The shared signal, tested at 15 clients, cut honest isolations by three quarters at α = 0.5 but let the backdoor through on one seed in three, so it was not adopted (chapter 7.6). Its scale test asked how much of the honest-isolation problem at 30 and 50 clients is cause 2, which the shared signal removes, and how much is cause 1, which it does not.

| Sweep | Runs | What it tests | Status |
|---|---|---|---|
| `acer_c13_shared_scale.yaml` (`x13_`) | 18 | the shared union screen against the union screen at 30 clients (α 0.5, no attack and 6 backdoor attackers) and 50 clients (α 0.1, no attack) (P30–P32) | done (30 clients in 7.6, 50 clients below) |

**At 50 clients (α = 0.1, no attack) both causes act, and cause 1 is the larger.**

| Acer, 50 clients, α 0.1, no attack | Union screen | Shared union screen |
|---|---|---|
| Honest clients isolated, seeds 123 / 42 / 7 | 24 / 21 / 22 | 17 / 11 / 17 |
| Per run | **22.3** (GPU: 22.0) | **15.0** |
| In whole-group events (3 runs) | 27 of 67 | 13 of 45 |
| Single clients (3 runs) | 40 of 67 | 32 of 45 |
| First honest isolation | round 3 | round 3 (seed 42: 12) |
| Accuracy | 48.41 | 49.68 |

The shared signal removed a third of the honest isolations (22.3 → 15.0), half of the whole-group ones and a fifth of the single ones (P31 held: less than 60% removed). Even if every whole-group isolation were removed, 13 honest clients per run would still be isolated one by one. So at scale the main cause is cause 1, the gap gate opening on honest outliers, and the next fix has to target it.

**At 30 clients with no attack, cause 1 dominates on the Acer:** the union screen isolated 6.0 honest clients per run, only 1.0 of them in whole-group events, and the shared signal isolated 7.3. On the GPU the same setting gave 14.7 per run with about half in groups (8.2), so the split differs by run and machine; both machines agree that removing the parent head is not enough.

## 8.4 What comes next

- **GPU server:** `gpu_c9`–`gpu_c14` are done (2026-12-18, 6.14; `gpu_c11` completed 2026-12-21), and the benchmark has every cell run with at least one seed at seven settings (2026-12-21, 6.1). Next, in this order: `gpu_c15_shadow.yaml` (isolated clients still scored and logged, P102–P105; not yet run); `gpu_c8_gates.yaml` (12 runs left, P37–P40); the remaining 4,257 benchmark runs; then the stealth study at scale (`gpu_c7_stealth`).
- **The defenses without the private head** (2026-12-25, above) come before everything else: `gpu_c19_private_head` (315 runs, with the repair `gpu_c20`, 153 runs; on rented GPUs, provisional results of 2026-12-26 above) and `acer_c32_private_head` (30 runs, done 2026-12-25).
- **The leading model, `h9_np`** (2026-12-27, 8.2). Next, in this order: the check for weak backdoors on new seeds whether the zero-sum test is needed, and 100 rounds on five more seeds (Acer, `acer_c38`, `acer_c39`, `acer_c37`, 57 runs), an attacker that turns slowly, all nine settings and eleven conditions (`gpu_c30a`, 297 runs), the same on seeds 1 / 2 / 3, which had no part in choosing them (`gpu_c30b`, 243), its rivals under the other conditions, FLTrust first (`gpu_c28a`, 72 runs; `gpu_c28b`, 216), L0 and FedHEP+ on the new seeds (`gpu_c27c`, 162), an attacker that knows the tests, STAR-FL and FLDetector as rivals, a stronger ALIE, and a second dataset.
- **Not yet run on the rented GPUs:** the answers to an attacker that knows the shared-target test (`gpu_c22`, P173–P179). On the Acer, `acer_c33_two_checks_seeds` is done (2026-12-26: 20 of 20 held, 60 of 60 attackers and no honest client isolated); next are `acer_c34_long_training`, the leading model over 100 rounds (12 runs, P233–P237), `acer_c35_weak_backdoor` (10% relabelled images, 9 runs, P238–P239) and `acer_c36_start_round` (peer test from round 3 or 4, 18 runs, P240–P241). They fix the final model before the GPU runs.
- **The shared-target test and private-view prediction** with the private heads visible wait behind these: `acer_c30a`, `acer_c31`, `acer_c30b`, `acer_c30c` (123 runs) and `gpu_c18_shared_target` (882 runs). Every run is scored with both predictions. If it holds up, L0 with this test replaces the similarity screen as the main candidate, and the open question becomes attackers that hide from it.
- **The tiered screen** is done on the Acer and not adopted (2026-12-25, 7.8); `gpu_c16_tiered` moves to the end of the GPU queue, `gpu_c17_data_per_client` stays. The geometric screen has reached its limit here, and the next signal is one about the backdoor itself: the shared-target test above, or BackdoorIndicator's indicator task (literature review Part 5).
- **FLAME's clustering as a signal.** FLAME is the only rule that holds every backdoor run in every benchmark setting, including the D2 timed backdoor, at 5.6–11.3 points of accuracy with no attack (log 2026-12-21). Its clustering as one more exclusion signal inside FedHEP-Guard is the next design to test; not built yet.
- **Acer** (deterministic): five new seeds for FedHEP-Guard and the candidate (`acer_c23_more_seeds.yaml`) and the backdoor's growth with 3 and 5 local epochs (`acer_c24_amplification_epochs.yaml`) are done (2026-12-18), and so is the handover after round 10 (`acer_c25_handover.yaml`, 2026-12-19); the candidate for 10 rounds, then FedHEP+ is done (`acer_c26a_candidate_handover.yaml`, `acer_c26b_candidate_handover_seeds.yaml`, 30 runs, 2026-12-21); the two handovers that keep the strict screen's evidence and rewind are done on 8 seeds (`acer_c27a`, `acer_c27b`, 2026-12-23): both screens after round 10 hold 20 of 24 attacked runs at 5.5 honest isolations per run, keeping the evidence for FedHEP+ 19 at 2.6, the plain handover 18 at 2.2 and the candidate 17 at 3.3; three runs are lost by every model; the tiered screen on seeds 42 / 123 / 7 (`acer_c28a`, 2026-12-24) isolates 0.9 honest clients per run against 3.7 but holds 7 of 12 backdoor runs against 10, and leaves out as many honest client-rounds (20.5% against 18.2%); on all 8 seeds (`acer_c28b`, 2026-12-25) it holds 10 of 24 against 17 and is not adopted; next `acer_c32_private_head.yaml`, and after its results the cycle (`acer_c29a_cycle.yaml`, `acer_c29b_cycle_seeds.yaml`, `acer_c29c_cycle_off.yaml`, 45 runs, P125–P131).
- **A smoothed per-client score.** The replay's best separator is each client's low-side score averaged over rounds (8.2). A screen that gates on that score, rather than on the round's scores, is the next candidate; the replay can test it first. An observe-only mode (score and log every round, never exclude) would remove the replay's lower-bound limit.
- **Cause 2 without dropping the heads.** The heads carry both the group signature and part of the backdoor signature (7.6). A rule that spares a group drifting only in its heads, by requiring the shared signal to agree at a lower bar, can be replayed once both signals are logged on the same updates.
- **After that:** the open problems 3–6 above, in that order.
