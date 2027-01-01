# Predictions before the GPU campaign

2026-11-16, written while the lab GPU server is being set up and before any run on it has finished. Each prediction names the run that tests it, the number we expect, and what would prove it wrong. The point of writing this first is that the GPU results will then confirm or refute something stated in advance rather than explain something after the fact. Nothing here is a result.

## 1. What we know going in

Evidence from our own runs (CIFAR-100, ResNet-9, D1 = α 0.5, 15 clients, 3 attackers; D2 = α 0.2, 20 clients, 4 attackers), all in `EXPERIMENT_LOG.md`:

| Fact | Numbers |
|---|---|
| Honest clients are isolated when data is heterogeneous | D2, no attack: about 9 of 20 per run (FedHEP+); R3 with gate 8: 3 |
| Two-sided screening catches ALIE and Min-Max; one-sided catches none | 9 of 9 and 9 of 9 isolated in round 3 |
| The gap gate removes false isolations but hides the backdoor | D1: honest isolations 13 → 3 → 0 (gate 8 → 12); backdoor success 23% → 51% → 62% |
| The influence bound (L0) neutralizes ALIE without isolating anyone | D1 ALIE: L0 47.56, identical to L0 with no attack |
| Isolating ALIE attackers costs accuracy | R3 under ALIE: 45.7–45.9 on every seed, 1.0–2.3 below L0; the same step appears in Phase 3: one-sided FedHEP+ (isolates none) 47.6, two-sided (isolates all three) 45.5 |
| The backdoor outlives its attackers | stop test: 4–13% success at round 10 → 28–53% at round 30 after poisoning stops, no defense |
| The backdoor lives in the shared head, not the personal ones | per-head success (figure below): root 29–71%, parent 15–45%, local 8–22%, across R2, R3-gate-8 and R3-gate-12 |
| Whole-model signals see the backdoor; the root-head cosine does not | FLAME rejects backdoor attackers in 27–28 of 30 rounds; Phase 3 whole-update screening gave 0.3% success (seed 42) |
| The depth-exit guard works on a toy problem | success 93.6% → 6.4%, accuracy 100 → 99.6, 9% of clean inputs flagged |

![Backdoor success per head](figures/phase6_backdoor_heads.png)

Evidence from the literature that bears on what comes next:

- **Keeping the classifier local blocks backdoors** (Qin et al., KDD 2023, [arXiv 2302.01677](https://arxiv.org/pdf/2302.01677)): the shared feature extractor learns the trigger features, but a classifier trained only on clean local data never maps them to the target label. FedRep held BadNet below 10% and Blended below 20% where FedAvg and Ditto reached 89–98%. Re-initializing and retraining only the classifier on local data ("Simple-Tuning") cut success by 56.6% on average. This is the same gradient as our root → parent → local heads: FedHEP's local head is a FedRep-style classifier.
- **Attacks built for personalized FL defeat that protection** (Bad-PFL, ICLR 2025; DCInject, [arXiv 2602.18489](https://arxiv.org/html/2602.18489), 2026): triggers made from natural features or global frequency statistics survive personalization with 92–100% success on CIFAR-100 at 100 clients, α 0.5, 10% attackers. Our pixel-patch backdoor is the easy case for personal heads; the paper must include one of these.
- **Theory of what each defense family can and cannot do** (Hammer and Anvil, [arXiv 2509.08089](https://arxiv.org/pdf/2509.08089)): with δ the distance between the mean benign and mean malicious update, robust aggregation and detection remove backdoors above some δ₁ (large deviations are visible), post-hoc removal by fine-tuning works below some δ₂ (small deviations are easy to overwrite), and either alone leaves an exploitable window. Norm bounding is broken by one adaptive client at any usable threshold (90% success at m = 1). Our gap gate is exactly a δ threshold, and our per-head finding plus removal (H8) is the second family; the paper's claim should be the combination.
- **The 2026 evaluation bar** (BackFed, [arXiv 2507.04903](https://arxiv.org/html/2507.04903v2)): 100 clients with 10 per round at α 0.5, a 300-round attack window followed by 300 rounds without attack, metrics ASR over the last 30 attack rounds, peak ASR, and *lifespan* (rounds with success above 50% after the attack stops); detector false-positive rates reported (FLAME 39%, DeepSight 26%, FLDetector 5% on FEMNIST). Fixed-pattern backdoors lived 263 rounds after the attack under FedAvg; a higher server learning rate (0.4–0.6) forgot them faster. Dynamic attacks (A3FL, IBA) defeated nearly every defense.
- **Two-stage trust-then-inspect with layer-level statistics** ([arXiv 2605.19253](https://www.alphaxiv.org/abs/2605.19253.md), 2026): per-layer sign counts, kurtosis, cosine to a trusted reference, clustered per layer, with a median/MAD reputation after a warm-up; 9–11% success on CIFAR-10 ResNet-9 at 20 clients with 6 attackers, but no false-positive rate reported. Close to our L1 design; our contribution over it is the false-isolation measurement and the gate.
- **Recovery after detection** (FAUN, [arXiv 2605.02110](https://arxiv.org/abs/2605.02110); SCRUB-FL, [arXiv 2606.22700](https://arxiv.org/abs/2606.22700), both 2026): both keep only a short window of the removed clients' updates or a synthesized trigger distribution, and report near-zero success after a few unlearning rounds. They confirm H8's premise (detection alone leaves the backdoor in the model) and give the storage budget the paper should match: a window of updates, not the full history.

## 2. Predictions for the queued experiments

Confidence is a subjective probability that the prediction holds as stated. "Refuted if" is the number that would make us drop the idea.

### `gpu_d1_signals` (150 runs, first batch on the server)

| # | Prediction | Confidence | Refuted if |
|---|---|---|---|
| P1 | The CUDA baselines (FedHEP, Defended, FedHEP+, L0, R3) land within 1 point of the Mac numbers with no attack, and the ordering between them is the same | 0.8 | any baseline moves by more than 2 points, or L0 stops beating R3 under ALIE |
| P2 | `weights` and `critical` signals both cut backdoor success below 25% (from 51% with the root-head signal), with `critical` the lower of the two | 0.6 | both stay above 40% |
| P3 | Those two signals bring back false isolations: 2–5 honest clients per run with no attack, because whole-model and layer cosines are noisier under heterogeneity than the root-head cosine | 0.6 | zero honest isolations and success below 25% at the same time (then the signal is simply better and the gate is unnecessary) |
| P4 | `sign_align` isolates every sign flipper and no honest client, but does not see the backdoor (success above 40%): the trigger changes few coordinates' signs | 0.65 | success below 25% |
| P5 | `probe_logits` and `head_gap` catch sign flippers and nothing else; neither moves the backdoor below 40%, because probe images never contain the trigger | 0.75 | either reaches below 25% |
| P6 | The depth-exit guard cuts the ensemble's backdoor success at least in half in every backdoor run, at a cost of 0.5–1.5 points of accuracy, flagging 5–10% of clean inputs | 0.55 | success falls by less than a third, or accuracy drops by more than 2 points |
| P7 | The exit guard flags a larger share of clean inputs for the bottom-10% clients than for the rest, so the bottom-10% accuracy falls more than the pooled accuracy | 0.6 | bottom-10% falls no more than pooled |

### The ALIE accuracy puzzle (30 runs, to queue after the first batch)

Isolating the ALIE attackers under R3 lowers accuracy by 1.0–2.3 points on every seed, while L0 alone, which isolates nobody, is unaffected. Three explanations, each with its run:

| Candidate | Test | Prediction |
|---|---|---|
| (a) Isolation triggers regrouping, which reshuffles parents mid-training | R3 under ALIE with `plus.regroup: false` | small effect: at most 0.5 of the gap |
| (b) ALIE updates are honest updates shifted by 0.43σ, so they still carry the attackers' data; isolating them forfeits 20% of the training data | compare R3 under ALIE with R3 under sign flip and Min-Max | **most of the gap**: R3 scores 45.9–46.2 under all three attacks, which is "12 honest clients" accuracy, while L0 under ALIE keeps all 15 |
| (c) After 3 isolations the trimmed mean's f falls to 0, so L0 degenerates to a plain mean over the remaining 12 | R3 under ALIE with `global_f` held at 3 | a measurable part: 0.3–0.8 points, since the trimmed mean over honest clients only acts as a mild regularizer |

Confidence that (b) explains more than half: 0.7. Consequence for the paper, if confirmed: for attacks that keep attackers near the honest mean, **bounding beats isolating**, and the method should isolate only when the bound is insufficient (sign flip) or the harm is targeted (backdoor). That is an argument for soft, reversible trust (H3) rather than permanent isolation, made with numbers.

### Recovery, H8 (60 runs)

| # | Prediction | Confidence | Refuted if |
|---|---|---|---|
| P8 | Rewinding the trunk and the root head to the Global model from before the first suspicious round, then training on without the isolated clients, cuts final backdoor success to below 15% from 51% (R3, gate 8), at a cost under 1 point, when detection happens by round 10 | 0.6 | success stays above 30% |
| P9 | Rewinding the trunk alone, keeping all heads, leaves success above 30%: the root head's mapping from trigger features to the target label is re-learned from the still-poisoned parent models unless they are also rewound | 0.5 | trunk-only rewind reaches below 15% |
| P10 | Replaying stored honest updates (variant b) recovers the accuracy lost by the rewind (within 0.3 points of no rewind) but costs 4 GB of stored updates per 20-client run, so variant (a) is what the paper proposes | 0.6 | variant (a) loses more than 1.5 points |

### Head-level inference (new idea 9 in `IDEAS.md`; about one hour to implement, evaluation-only)

The per-head numbers suggest a zero-cost defense: when the root head's prediction is not supported by the parent and local heads, let the personal heads decide. This is the exit-guard decision rule applied to the heads FedHEP already has, so it needs no extra classifiers, no held-out split and no threshold fitting.

| # | Prediction | Confidence | Refuted if |
|---|---|---|---|
| P11 | Head-agreement inference lowers ensemble backdoor success to within 5 points of the local head's own rate (8–22%) in every backdoor run, at a cost below 0.5 points with no attack, because the local head is already the best head on each client's own data at α 0.5 | 0.65 | success stays within 10 points of the ensemble's current rate, or accuracy drops by more than 1 point |
| P12 | Against a natural-feature trigger (Bad-PFL style), the local head's advantage shrinks to under 10 points and head-agreement inference no longer helps | 0.6 | the local head still resists by 20 points or more |

### Scale and protocol (Stage 3)

| # | Prediction | Confidence | Refuted if |
|---|---|---|---|
| P13 | At 100 rounds the gap gate's cost appears: with the root-head signal, backdoor success keeps rising to above 80% by round 100 in runs where it was 51% at round 30 (our stop test shows it grows without attackers) | 0.7 | it plateaus below 60% |
| P14 | At 50 and 100 clients with 10 per round, false isolations per round fall (more clients, fewer per-round outliers) but the fraction of honest clients ever isolated over 100 rounds rises above the 30-round figures, so "isolated at least once" must be reported, not the per-round count | 0.6 | the ever-isolated fraction is lower at 100 clients |
| P15 | At 40% attackers, L0 fails first (NNM mixes attackers into honest neighbours once attackers are 8 of 20) and the two-sided screen with the gate still isolates the sign flippers, so the full method degrades gracefully to about the FedHEP+ numbers | 0.5 | the full method falls below Defended FedHEP at 40% |
| P16 | A defense-aware adaptive attack that keeps every signal inside the gate's band (our planned attack) achieves at most half the backdoor success of the plain attack, because staying inside the band bounds its per-round deviation and L0 bounds its influence; this is the δ window of Hammer and Anvil and is where recovery (H8) must do the work | 0.5 | the adaptive attack reaches the plain attack's success |


### Large GPU grid (2026-11-18, `gpu_grid_n{15,30,50}`)

| # | Prediction | Confidence | Refuted if |
|---|---|---|---|
| P17 | The union screen (R3 with `weights_critical`: a client's z is the lower of its whole-update and critical-layer z) keeps backdoor success below 5% on all three seeds at 15 clients, α 0.5, 3 attackers, where each signal alone missed one seed; its honest isolations with no attack stay near the whole-update signal's (13 over 3 seeds), because the critical-layer screen isolated nobody on its own | 0.6 | any seed above 10%, or more than 20 honest isolations over 3 no-attack runs |
| P18 | At α 0.1 every screen isolates more honest clients with no attack than at α 0.5 (strong label skew looks like an attack), and R3's gap gate keeps that count at no more than half of FedHEP+'s | 0.6 | R3 isolates as many honest clients as FedHEP+ at α 0.1 |
| P19 | At 50 clients with 15 sign flippers, L0 and every R3 variant stay within 3 points of their own no-attack accuracy, while Defended FedHEP loses more than 10 | 0.55 | an R3 variant loses more than 5 points, or Defended FedHEP loses less than 5 |


### Mac and Acer, while the grid runs (2026-11-18, `mac_c7_stealth`, `acer_c8_fmis`)

| # | Prediction | Confidence | Refuted if |
|---|---|---|---|
| P20 | The stealth backdoor (blended toward the honest mean until it sits inside Min-Max's bound) gets past the whole-update and union screens more often than the plain backdoor does, but carries less backdoor: with 3 attackers its success under no defense is lower than the plain backdoor's | 0.55 | the screens catch it as often as the plain backdoor, or its undefended success matches the plain one |
| P21 | Telling the robust rules f = 6 when 3 attack costs L0 at least 1 point with no attack (it trims more honest updates), while R3 with the union screen loses less, because its trimmed mean only acts on the clients the screen kept; f = 1 lets sign flip through L0's trimmed mean but not R3's screen | 0.5 | R3 loses as much as L0 at f = 6, or L0 at f = 1 holds sign flip within 1 point |
| P22 | (Phase 7, paired, Acer.) Scored on the same updates, the peer reference separates the 3 backdoor attackers from honest clients better than the global median at α 0.1 (mean per-round AUROC on \|z\|, whole update, at least 0.10 higher), and about as well at α 0.5 (within 0.05) | 0.4 | at α 0.1 the peer AUROC is not higher than the median's |
| P23 | (Paired.) With no attack, the peer reference halves the share of honest client-rounds with \|z\| > 2.5 on the whole update at α 0.1; at α 0.5, where most clients hold most classes, it changes it by less than a third | 0.5 | the share falls by less than half at α 0.1 |
| P24 | (Acting.) The union screen acting on the peer reference isolates at most half as many honest clients per run with no attack as the same screen on the median (both α), and still keeps backdoor success under 5% on every seed at α 0.5 | 0.35 | more than half as many honest isolations, or any α 0.5 seed above 5% |
| P25 | (Acting.) At α 0.1 the peer reference lowers backdoor success by at least 10 points on average against the median reference (same seeds, Acer) | 0.3 | a smaller drop, or a rise |
| P26 | (Phase 8, Acer, α 0.5, no attack.) With the shared signal (whole update without the personal heads), no run isolates 3 or more honest members of one parent group in the same round, and honest isolations per run fall to at most half the union screen's on the Acer (3.8 per run over 6 runs) | 0.55 | a whole-group isolation in any no-attack run, or more than 1.9 honest isolations per run |
| P27 | (Phase 8.) The shared union screen keeps backdoor success under 1% on every seed at α 0.5 (30 rounds), as the union screen does | 0.55 | any α 0.5 seed at 1% or more |
| P28 | (Phase 8.) The shared union screen still isolates every sign-flip, ALIE and Min-Max attacker at α 0.5 | 0.8 | any of the 27 attackers left in |
| P29 | (Phase 8, 100 rounds.) FedHEP-Guard with the shared signal holds the plain and the stealth backdoor under 1% at round 100 on every seed (with the whole-update signal: stealth seed 7 reached 33.8%) | 0.4 | any seed at 1% or more at round 100 |
| P30 | (Phase 8 at scale, Acer, `acer_c13_shared_scale`.) At 30 clients, α 0.5, no attack, the shared union screen isolates at most half as many honest clients per run as the union screen in the same sweep, with no whole-group event (3 or more honest members of one parent in one round) | 0.5 | more than half as many, or any whole-group event |
| P31 | (Phase 8 at scale.) At 50 clients, α 0.1, no attack, the shared signal removes less than 60% of the union screen's honest isolations, because there about half are single clients flagged when the gap gate opens by chance (cause 1, report 8.2) | 0.6 | the shared union screen isolates fewer than 40% as many honest clients as the union screen |
| P32 | (Phase 8 at scale.) At 30 clients, α 0.5, with 6 backdoor attackers, the shared union screen keeps backdoor success under 5% on every seed (the union screen on the GPU: 1.2 / 11 / 3.5% with 9 attackers, 0.9% with 6) | 0.5 | any seed at 5% or more |
| P33 | (High-side gate, Acer, `acer_c14_high_gate`.) At 50 clients, α 0.1, no attack, the union screen with `plus.high_gate: 20` isolates at most 13 honest clients per run (union screen: 22.3; the replay predicted 10.6) | 0.65 | more than 13 per run |
| P34 | (High-side gate.) At 15 clients, α 0.5, every ALIE and Min-Max attacker is still isolated (9 of 9 each) | 0.7 | any attacker missed |
| P35 | (High-side gate.) At 15 clients, α 0.5, the plain backdoor stays under 1% on every seed (union screen: 0.4 / 0.2 / 0.5%) | 0.6 | any seed at 1% or more |
| P36 | (High-side gate.) At 15 clients, α 0.5, no attack, at most 2.5 honest clients isolated per run (union screen on the Acer: 3.8) | 0.5 | more than 2.5 per run |
| P37 | (Low-side gate 6 with high-side gate 20, GPU, `gpu_c8_gates`, written 2026-11-26 before any run.) At D2 the union screen with `plus.gap_gate: 6, plus.high_gate: 20` (`r3wc_g6h20`) keeps the plain and the stealth backdoor under 5% on every seed (union screen: 40 / 1 / 47% and 41 / 1 / 1%; the replay catches 96% of the attackers) | 0.5 | any seed at 5% or more |
| P38 | (Same.) With no attack it isolates at most as many honest clients per run as the union screen: 3.7 at D2, 4.3 at D1 (replay: 3.0 and 3.2) | 0.55 | more than 3.7 at D2 or more than 4.3 at D1 |
| P39 | (Same.) At D1 every Min-Max attacker and at least 8 of 9 ALIE attackers are still isolated (replay: 100% and 87%) | 0.5 | any Min-Max attacker or more than one ALIE attacker missed |
| P40 | (Same, with the rewind, `guard_g6h20`.) At D2 the rewind still costs 0.5–2.5 points against `r3wc_g6h20` in at least 6 of the 8 conditions, as it does for FedHEP-Guard (0.8–1.8 in all 8), because it also fires after honest isolations | 0.6 | a cost under 0.5 points in 3 or more conditions |
| P41 | (Low-side gate 6 with high-side gate 20, Acer, `acer_c15_low_gate`, written 2026-11-26 before any run.) At 15 clients, α 0.5, the stealth backdoor stays under 5% on every seed (high-side gate alone, c14: 0.4 / 71 / 57%, seeds 42 / 123 / 7; the replay of this rule on those runs catches every attacker by round 6) | 0.55 | any seed at 5% or more |
| P42 | (Same.) With no attack, at most 3.8 honest clients isolated per run at 15 clients and at most 16 at 50 clients, α 0.1 (union screen: 3.8 and 22.3; high-side gate alone: 2.3 and 12.3) | 0.5 | more than 3.8 or more than 16 |
| P43 | (Same.) At 15 clients every ALIE and Min-Max attacker is isolated (9 of 9 each), as with the high-side gate alone | 0.7 | any attacker missed |
| P44 | (Attack strength, GPU, `gpu_c9_attack_strength`, written 2026-11-26 before any run.) Undefended FedHEP loses at least 5 points against its no-attack accuracy under IPM with epsilon = n at both D1 and D2 (FedCAP: personalization fails against large IPM) | 0.7 | less than 5 points at D1 or D2 |
| P45 | (Same.) Under ALIE at z = 1.5 and z = 3, FedHEP-Guard is at least 3 points more accurate than undefended FedHEP at D1 | 0.5 | under 3 points at either z |
| P46 | (Same.) In each of D1 and D2, at least one of the 8 attacks leaves Defended FedHEP (never removes anyone) 5 or more points below FedHEP-Guard | 0.6 | no such attack in D1 or in D2 |
| P47 | (Same.) FedHEP-Guard's worst accuracy over the 8 attacks is the highest of the 8 models at D2 | 0.4 | another model has a higher worst case |
| P48 | (Assumed attacker count, GPU, `gpu_c10_assumed_f`.) With no attack, L0 assuming no attackers is at least 0.5 points more accurate than L0 assuming 20% (benchmark) at both D1 and D2 | 0.5 | under 0.5 points at D1 or D2 |
| P49 | (Same.) With no attack at D2, the union screen assuming no attackers is within 0.5 points of FedHEP (54.5%) | 0.4 | more than 0.5 points below |
| P50 | (Same.) Under sign flip, the union screen assuming no attackers is within 1 point of the union screen assuming 20%, in all three settings (it isolates the flippers by round 3) | 0.6 | more than 1 point lower in any setting |
| P51 | (Readmission, Acer, `acer_c16_readmission`.) Phase 3b readmission on the union screen (`r3wc_ra`) lets the plain backdoor reach 5% or more on at least one seed (negative control) | 0.6 | under 5% on every seed |
| P52 | (Same.) A 5-round sentence with probation patience 1 (`r3wc_s5p1`) keeps the backdoor at or below 2% on every seed under the plain, sleeper and on-off backdoor | 0.4 | any seed above 2% |
| P53 | (Same.) With no attack at 15 clients, both sentence variants end with at most 2.0 honest clients isolated per run (union screen: 3.8) | 0.6 | more than 2.0 for either |
| P54 | (Same, `acer_c16b_readmission_n50`.) At 50 clients, α 0.1, no attack, a sentence raises accuracy by at least 1 point over the union screen (48.4%) | 0.4 | under 1 point for both variants |
| P55 | (Same.) The sleeper backdoor (attacks from round 10) gets past the union screen with permanent isolation: 5% or more on at least one seed | 0.5 | under 5% on every seed |
| P56 | (Same sweep, union screen with permanent isolation.) A backdoor attacking 2 rounds on, 1 off is never isolated, because the 3-round streak resets on every clean round; its success reaches 20% or more on at least 2 of 3 seeds | 0.6 | any attacker isolated, or under 20% on 2 seeds |
| P57 | (Attack suite, GPU, `gpu_c11_attack_suite`, written 2026-11-26 before any run.) PoisonedFL takes undefended FedHEP at least 10 points below its no-attack accuracy at D1 and at D2, within 30 rounds | 0.5 | under 10 points at D1 or D2 |
| P58 | (Same.) FedHEP-Guard isolates every PoisonedFL attacker by round 5 on every seed at D1 and D2 (the attackers send identical vectors) | 0.7 | any attacker kept past round 5 |
| P59 | (Same.) Sign flip in 2-round bursts (2 on, 1 off) is never isolated by FedHEP-Guard at D1 or D2: 0 of 9 and 0 of 12 attackers | 0.7 | any attacker isolated |
| P60 | (Same.) The backdoor in 2-round bursts reaches 20% or more against FedHEP-Guard on at least 2 of 3 seeds at D1 | 0.55 | under 20% on 2 seeds |
| P61 | (Same.) Fang's full-knowledge trimmed-mean attack lowers FedHEP-Guard's accuracy by at least 3 points against no attack at D1 (its global step ends in a trimmed mean) | 0.4 | under 3 points |
| P62 | (Assumed attacker count held fixed, GPU, `gpu_c12_fixed_f`, written 2026-11-27 before any run.) At 50 clients, α 0.1, the union screen with `plus.global_f_fixed: true` keeps the plain backdoor under 5% on every seed (with the shrinking count: 28 / 19%, two seeds) | 0.35 | any seed at 5% or more |
| P63 | (Same.) With no attack at 50 clients, α 0.1, holding the count fixed costs at most 1 point against the shrinking count (union screen 49.1%) | 0.6 | more than 1 point lower |
| P64 | (Fixes, Acer, `acer_c17_fixes`, written 2026-11-28 before any run; 15 clients, α 0.5.) With 3 bad rounds in any 5 and the gate of 6 / 20 (`r3wc_w5g6h20`), the 2-on-1-off backdoor stays at or below 5% on at least 2 of 3 seeds (union screen: 0.7 / 68.8 / 77.4%; the replay catches 8 of 9 attackers, against 3) | 0.5 | above 5% on 2 seeds |
| P65 | (Same.) The window alone (`r3wc_w5`) does not close the 2-on-1-off gap: 20% or more on at least one seed (the replay catches 4 of 9) | 0.7 | under 20% on every seed |
| P66 | (Same.) The window costs at most 1.0 honest isolation per run with no attack (union screen 4.3; replay +0.4) | 0.6 | more than 5.3 per run for `r3wc_w5` |
| P67 | (Same.) `r3wc_w5g6h20` keeps the sleeper backdoor (from round 10) at or below 5% on every seed (union screen: 0.3 / 5.5 / 69.1%) | 0.35 | any seed above 5% |
| P68 | (Same.) A sentence for single-signal isolations only (`r3wc_ss`) ends with at most 1.0 honest client isolated per run with no attack (5-round sentence: 0.0), but lets the plain backdoor above 5% on at least one seed: at 15 clients only 48% of isolated backdoor attackers are two-signal (replay) | 0.55 | honest above 1.0, or the plain backdoor at or below 5% on every seed |
| P69 | (Same, `acer_c17b_fixes_n50`; 50 clients, α 0.1, no attack.) The window adds at most 2 honest isolations per run over its control: `r3wc_w5` at most 24.3 (union screen 22.3), `r3wc_w5g6h20` at most 23.3 (gate 6 / 20: 21.3) | 0.6 | either above its bound |
| P70 | (Fixes, GPU, `gpu_c13_fixes`.) A rewind only for two-signal isolations (`guard_agree`) recovers at least 3 of FedHEP-Guard's 4.2 points with no attack at 30 clients, α 0.5, and keeps the stealth backdoor at or below 2% on every seed there (two-signal: 12% of honest isolations, 75% of backdoor attackers) | 0.4 | under 3 points, or any stealth seed above 5% |
| P71 | (Same.) `guard_agree` is never more than 5 points worse than FedHEP-Guard on backdoor success, on any seed of D1, D2 or 30 clients (backdoor and stealth) | 0.5 | any seed more than 5 points worse |
| P72 | (Same, `gpu_c13b_schedules`.) Every fix together (`guard_v2`) keeps the 2-on-1-off backdoor at or below 5% on at least 2 of 3 seeds in D1 and in D2, where FedHEP-Guard does not | 0.45 | above 5% on 2 seeds in either setting |
| P73 | (Mixed attacks, GPU, `gpu_c14_mixed`.) In at least one of M1–M3 and one setting, FedHEP-Guard's backdoor success exceeds its single-attack stealth backdoor success by more than 10 points on at least one seed: mixing opens a gap that single attacks hide (literature review Part 4, experiment 1) | 0.5 | within 10 points everywhere |
| P74 | (Same, M3: sign-flip decoys from rounds 3 and 8 at 30 clients.) FedHEP-Guard fires at least 2 rewinds per run, and `guard_v2` fires fewer | 0.55 | fewer than 2, or `guard_v2` as many |
| P75 | (Assumed attacker count floor, GPU, `gpu_c12_fixed_f`.) With f never below half its starting count (`plus.global_f_floor: 0.5`), the union screen keeps the plain backdoor at or below 10% on every seed at 50 clients, α 0.1, and loses at most 1 point with no attack against the shrinking count | 0.35 | any seed above 10%, or more than 1 point lost |
| P76 | (Rewind against late detection, Acer, `acer_c17c_rewind_persistence`, written 2026-11-29 before any run.) With FedHEP-Guard's rewind, the window and gate 6 / 20 (`guard_w5g6h20`) keep the 2-on-1-off and the sleeper backdoor at or below 5% on seed 7, where the same screen without a rewind ended at 70.6% and 75.9% | 0.35 | either above 5% on seed 7 |
| P77 | (Same, `acer_c17d_stop15`.) With Defended FedHEP and the backdoor stopping after round 15, backdoor success at round 30 is at least that at round 15 on at least 2 of 3 seeds: once in, the backdoor does not fade with honest training alone | 0.5 | lower at round 30 than at round 15 on 2 seeds |
| P78 | (Reproducibility, Acer, `acer_c18a_determinism`, written 2026-12-02 before any run.) With `run.deterministic: true` two identical runs log identical scores in rounds 1 and 2 on the XPU; with the default (false) they differ, as the x16 and x17 runs already show | 0.4 | the deterministic pair differs |
| P79 | (Run-to-run noise, Acer, `acer_c18_repeats`, seed 7, 4 repeats per arm.) In at least one of the four arms (union screen or window with gate 6 / 20, under the 2-on-1-off or the stealth backdoor) the repeats include both a run at or below 5% and a run at or above 20% | 0.6 | every arm's 4 repeats on the same side |
| P80 | (Detection and repair, Acer, `acer_c19a_guard_fixes`, deterministic, written 2026-12-03 before any run.) FedHEP-Guard with the window and gate 6 / 20 (`guard_w5g6h20`) keeps the plain and the stealth backdoor at or below 5% on every seed, and its no-attack accuracy is within 1.5 points of FedHEP-Guard's | 0.45 | any seed above 5%, or more than 1.5 points below |
| P81 | (Same, `acer_c19b_guard_timed`.) With deterministic kernels, `guard_w5g6h20` again keeps the sleeper at or below 5% on all three seeds, where `guard` and `r3wc_w5g6h20` each fail on at least one | 0.55 | any `guard_w5g6h20` seed above 5%, or both others at or below 5% on every seed |
| P82 | (Backdoor growth, Acer, `acer_c20_amplification`, deterministic.) In FedAvg (one shared model, no heads), backdoor success at round 30 is below its value at the stop round on at least 2 of 3 seeds, for the stop after round 15: the backdoor fades without the hierarchy | 0.55 | higher at round 30 on 2 seeds |
| P83 | (Same.) In plain FedHEP the backdoor grows after the stop after round 15, as in Defended FedHEP: higher at round 30 than at round 15 on at least 2 of 3 seeds | 0.7 | lower on 2 seeds |
| P84 | (Same.) Defended FedHEP with the backdoor stopping after round 10 (smaller at the stop) still reaches 20% or more at round 30 on at least 2 of 3 seeds | 0.45 | under 20% on 2 seeds |
| P85 | (Shared signal with the fixes, Acer, `acer_c21_shared_guard`, deterministic, written 2026-12-04 before any run.) FedHEP-Guard with the shared signal, the window and gate 6 / 20 (`guard_sw5g6h20`) keeps the plain, stealth and sleeper backdoor at or below 5% on every seed | 0.45 | any of these 9 runs above 5% |
| P86 | (Same.) It isolates at most 2.0 honest clients per run in the plain-backdoor runs (the weights-signal models: 5.0, the honest members of the small parents) and its no-attack accuracy is at least that of `guard_w5g6h20` (46.9%) | 0.5 | more than 2.0, or lower accuracy |
| P87 | (Same.) With Phase 8's gate of 8 and no window (`guard_s`), the plain or stealth backdoor gets above 5% on at least one seed, where `guard_sw5g6h20` does not: the lower gate is what the shared signal lacked | 0.35 | `guard_s` holds every plain and stealth seed, or `guard_sw5g6h20` fails one |
| P88 | (Isolation budget, Acer, `acer_c22_budget`, deterministic, written 2026-12-07 before any run.) With at most ceil(1.5 × global_f) = 5 clients isolated (`guard_w5g6h20_b15`), the plain-backdoor runs end with at most 2 honest clients isolated per run (without the budget: 5.0) and at least 1.5 points more accuracy than `guard_w5g6h20` (43.8%) | 0.55 | more than 2 honest per run, or under 45.3% |
| P89 | (Same.) The budget keeps the plain and stealth backdoor at or below 5% on every seed, as without it | 0.6 | any seed above 5% |
| P90 | (Same.) With no attack it ends with at most 3.0 honest clients isolated per run (without the budget: 4.0) and accuracy at least that of `guard_w5g6h20` (46.9%) | 0.45 | more than 3.0, or lower accuracy |
| P91 | (Same model, GPU, `gpu_c13_fixes`.) At 30 clients, α 0.5, the budget keeps the backdoor and stealth backdoor at or below 5% on every seed and isolates at most 9.5 honest clients per run with no attack (the union screen: 14.7; replay: 9.0) | 0.45 | any seed above 5%, or more than 9.5 |
| P92 | (Five new seeds, Acer, `acer_c23_more_seeds`, deterministic, written 2026-12-14 before any run.) Against the stealth backdoor the candidate (`guard_w5g6h20`) holds at or below 5% on at least 4 of 5 seeds, FedHEP-Guard on at most 3 | 0.5 | the candidate under 4, or FedHEP-Guard at 4 or 5 |
| P93 | (Same.) Over the sleeper and the 2-on-1-off backdoor (10 runs per model), the candidate holds at least 3 more runs at or below 5% than FedHEP-Guard (seeds 42 / 123 / 7: 4 against 1) | 0.5 | fewer than 3 more |
| P94 | (Backdoor growth, Acer, `acer_c24_amplification_epochs`, deterministic, written 2026-12-15 before any run.) FedAvg with 5 local epochs still does not grow the backdoor: with the stop after round 15, success at round 30 is below its value at the stop on at least 2 of 3 seeds, as with 3 epochs; the epochs are not the cause | 0.65 | higher at round 30 on 2 seeds |
| P95 | (Same.) Plain FedHEP with 3 local epochs still grows it: with the stop after round 15, success at round 30 is above its value at the stop on at least 2 of 3 seeds | 0.7 | lower on 2 seeds |
| P96 | (Handover, Acer, `acer_c25_handover`, deterministic, written 2026-12-17 before any run; twins: the `acer_c19` `guard` runs.) With no attack, `guard_h10ex` (no new isolation after round 10) ends with higher accuracy than its `guard` twin on at least 2 of 3 seeds (twins: 46.1 / 47.6 / 44.6%, with 7 / 1 / 8 honest clients isolated, all after round 10) | 0.7 | lower or equal on 2 seeds |
| P97 | (Same.) With no attack, `guard_h10plus` (FedHEP+ from round 11) isolates fewer honest clients per run than `guard` (5.3) | 0.55 | 5.3 or more |
| P98 | (Same.) The sleeper (backdoor from round 10) gets through `guard_h10ex` on all three seeds: success above 30% at round 30 (twins: 0.3 / 67.8 / 69.2%; FedHEP-Guard caught it in round 12 on seed 42) | 0.8 | any seed at or below 30% |
| P99 | (Same.) Under `guard_h10plus`, FedHEP+ catches the sleeper's attackers, but late and with no rewind: success above 5% at round 30 on at least 2 of 3 seeds | 0.65 | at or below 5% on 2 seeds |
| P100 | (Same.) The plain and stealth backdoor on seeds 42 and 123, isolated in rounds 3-4 by FedHEP-Guard, stay at or below 1% at round 30 in both arms | 0.85 | any of those 8 runs above 1% |
| P101 | (Same.) Pairing check: every run matches its `acer_c19` `guard` twin exactly through round 10 (isolations and evaluated accuracy); otherwise the arms are compared unpaired | 0.9 | any difference by round 10 |
| P102 | (Shadow scoring, GPU, `gpu_c15_shadow`, written 2026-12-17 before any run.) Under FedHEP-Guard's own rule (this round's gates, which are measured on the kept clients), isolated attackers' shadow evidence rises above −0.75 by round 30 for at least half of all attackers: once the attackers are out, the gates seldom open, and a closed gate gives no bad evidence. A literal "readmit when evidence recovers" would readmit them, as in Phase 3 (report 7.1a) | 0.6 | fewer than half |
| P103 | (Same, ungated: the folded raw z, the lower of the two signals.) Sign-flip, noise, ALIE and Min-Max attackers stay below −1.5 to round 30 in at least 90% of cases; at least half of the backdoor and stealth attackers rise above −0.75 by round 30 (their updates look normal late in training, report 7.1a) | 0.55 | either part fails |
| P104 | (Same, ungated.) At least half of the honest clients isolated by mistake rise above −0.75 within 5 rounds of their isolation | 0.45 | fewer than half |
| P105 | (Same.) Every run makes exactly the decisions of its benchmark `guard` twin (isolations, rewinds, accuracy) | 0.9 | any difference |
| P106 | (Candidate, then FedHEP+, Acer, `acer_c26`, deterministic, written 2026-12-19 before any run; twins: `guard_w5g6h20` in `acer_c19` / `acer_c23`.) Over the stealth, sleeper and 2-on-1-off backdoors on 8 seeds it holds at least 20 of 24 runs at or below 5% (the candidate: 17) | 0.5 | 19 or fewer |
| P107 | (Same.) The sleeper is held on at least 7 of 8 seeds (the candidate: 4; FedHEP-Guard then FedHEP+: 3 of 3) | 0.55 | 6 or fewer |
| P108 | (Same.) With no attack it is at least as accurate as the candidate on all 3 seeds (47.8 / 46.0 / 46.8%; the candidate's seed-123 run isolated 7 honest clients in rounds 13–16) | 0.5 | lower on any seed |
| P109 | (Same.) Pairing check: every run matches its candidate twin exactly through round 10 | 0.9 | any difference by round 10 |

## 3. The model we expect to publish

If the predictions above mostly hold, the published method is:

1. **L0, influence bound**, always on: ARC clipping → NNM → trimmed mean. Carries ALIE and Min-Max on its own (P1).
2. **Two-sided robust screen with a gap gate**, on a layer-level signal (P2), with the gate set so that nobody is blamed unless the round's scores split (gate 12 on D1; the D2 value comes from the ladder).
3. **Isolation that is soft and reversible** rather than permanent, justified by the ALIE puzzle (bounding beats isolating when attackers sit near the mean) and by H3.
4. **Head-agreement inference** (P11): the personal heads overrule the shared head when they disagree with it. New, hierarchy-native, zero training cost.
5. **Rewind on detection** (P8): the trunk and the root head return to the last Global model before the first suspicious round. Storage: one Global model per round (6.9 MB), a window of 10 rounds.

Expected D1 numbers for this model, against the strongest baselines on the same device (mean of 3 seeds; the table is the claim the paper has to defend):

| | No attack | Sign flip | ALIE | Min-Max | Backdoor success | Honest clients isolated |
|---|---|---|---|---|---|---|
| Defended FedHEP (published) | 48.4 | 38.1 | 47.5 | 45.2 | 79% | 0 |
| FedHEP+ (Phase 3, one-sided) | 47.9 | 46.3 | 47.6 | 44.9 | 21% | 13 (no attack) |
| FedHEP+ two-sided | — | — | 45.5 | 45.7 | — | — |
| FLAME | 42.8 | 42.7 | — | — | 0.5% | many |
| **Expected FedHEP-Guard** | **47.3 ± 0.3** | **46.2 ± 0.5** | **47.0 ± 0.5** | **46.0 ± 0.5** | **below 10%** | **0–1** |

The honest claim, if this holds: within 1 point of the undefended model with no attack, no honest client isolated, every tested untargeted attack neutralized, and the backdoor held below 10% at prediction time and removed after detection, at the cost of one extra forward pass per prediction and one stored model per round. What it does not claim: resistance to natural-feature triggers (P12) and to attackers above 40%.

Things that would change the model:
- If P2 fails (layer-level signals do not see the backdoor), the backdoor defense rests entirely on heads and rewind, and the screen stays on the root-head signal.
- If P11 fails, the depth-exit guard (P6) is the fallback at prediction time, at a higher cost.
- If P8 fails, the paper's backdoor claim is prediction-time only, and the lifespan metric (BackFed) becomes the headline negative result.

## 4. The campaign: what "thousands of runs" buys

Throughput is unknown until the pilot finishes. For planning, one 30-round D1 run is about 13 minutes on the Mac; a single RTX PRO 4500 should be at least three times faster, and three runs per GPU across four GPUs give roughly 10–20 runs per minute of wall time at the queue, so 100–200 runs per hour. The pilot replaces these guesses. The campaign in order, with the decision each stage feeds:

| Stage | Runs | Hours at 150 per hour | Decides |
|---|---|---|---|
| C1 `gpu_d1_signals` | 150 | 1 | P1–P7: the signal and whether the exit guard is worth its cost |
| C2 ALIE puzzle | 30 | 0.2 | (a), (b), (c): isolate or bound |
| C3 head-agreement inference | 0 new (re-evaluate C1's saved models) or 45 | 0.3 | P11 |
| C4 D2 ladder on CUDA (L0, R2, R3 gate 8 and 12, best signal) | 75 | 0.5 | the gate value at α 0.2 |
| C5 recovery H8 (variants a, b, trunk-only; 3 attack timings) | 60 | 0.4 | P8–P10 |
| C6 100-round durability: best two rungs and three baselines, backdoor on, then off at round 50 | 45 | 1 | P13; lifespan metric |
| C7 scale: 20, 50, 100 clients × 10%, 20%, 30%, 40% attackers × 5 attacks × 5 methods × 3 seeds | 900 | 6–12 (longer runs at 100 clients) | P14, P15; the paper's main table |
| C8 adaptive attacks: defense-aware, layer-wise poisoning, natural-feature trigger, on-off attacker | 120 | 1 | P12, P16 |
| C9 baselines at the 2026 bar: Krum, RFA, centred clipping, NNM + ARC alone, FLDetector, AlignIns, Ditto and FedRep under attack | 480 | 3 | the comparison table |
| C10 efficiency: sketching k ∈ {512, 2048, 8192}, timing and memory for every method | 90 | 0.6 | H6; the cost table |
| C11 five seeds for every headline table (seeds 2027–2029 added) | about 600 | 4 | confidence intervals |
| C12 held-out: α 0.1 with 50 clients; FEMNIST with 100 clients; frozen method | 150 | 2–4 | Stage 4 |
| Total | about 2,700 | 20–30 hours of queue time | |

So the whole programme is one to two days of the four GPUs, or a week on two. The binding constraint is not compute but the order of decisions: C1–C3 fix the method, C4–C6 fix its parameters, and only then is C7–C12 worth running, because every run in C7–C12 would have to be repeated if the method changed. Nothing in C7–C12 is queued until C1–C6 are read.

Runs that are cheap on the server and were out of reach on the laptops: 100 rounds (C6), 100 clients (C7), five seeds everywhere (C11). These are the three things a 2026 reviewer asks for first.

## 5. Risks to the predictions

- **The Mac and CUDA disagree by more than noise (P1 fails).** Then every published number is CUDA-only and the Mac runs become development evidence. Already allowed for by the device rule.
- **Several runs per GPU change results.** The pilot checks this by repeating seeds across 1, 2 and 4 runs per GPU; cuDNN non-determinism can make results differ at the fourth decimal even on one process, which is harmless, but a systematic shift would be a bug.
- **The exit guard's 20% held-out split starves small clients at 100 clients.** Then the guard needs the exit classifiers fitted on fewer images, and its cost rises for exactly the clients that matter.
- **Natural-feature triggers (P12) may defeat the heads and the rewind together**, because the trigger is in the honest data too. That would be an honest limitation, not a failure of the paper.

## Sources

- Qin et al., Revisiting Personalized Federated Learning: Robustness Against Backdoor Attacks, KDD 2023 — https://arxiv.org/pdf/2302.01677
- DCInject (2026) — https://arxiv.org/html/2602.18489
- Bad-PFL, ICLR 2025 — https://proceedings.iclr.cc/paper_files/paper/2025/file/6225ca7eaef477a05d01e90b0615ab4f-Paper-Conference.pdf
- Hammer and Anvil: Toward a Theory of Backdoors in Federated Learning — https://arxiv.org/pdf/2509.08089
- BackFed benchmark — https://arxiv.org/html/2507.04903v2
- Two-stage robust aggregation for OTA-FL (2026) — https://www.alphaxiv.org/abs/2605.19253.md
- FAUN, adversarial update-based federated unlearning (2026) — https://arxiv.org/abs/2605.02110
- SCRUB-FL (2026) — https://arxiv.org/abs/2606.22700
- H+ similarity-aware aggregation — https://arxiv.org/html/2509.24330v1
- FedSurrogate, AlignIns, Orion, CrowdGuard, FedREDefense, BackdoorIndicator: see `IDEAS.md` and `LITERATURE_REVIEW.md`

## Outcomes so far (appended; the predictions above are unchanged)

| Prediction | Outcome | Run |
|---|---|---|
| ALIE (a): regrouping explains at most 0.5 of the gap | **Held:** 0.35 of 1.8 points | `m6__r3_noregroup`, 2026-11-17 |
| ALIE (c): fixed f recovers 0.3–0.8 points | **Refuted, in direction:** fixed f costs another 1.1 points | `m6__r3_ffixed` |
| ALIE (b): lost data explains most of the gap | **Consistent** (about 1.4 points left once (a) and (c) are removed), not yet tested directly | — |
| P6 cost: exit guard costs 0.5–1.5 points | **Better than predicted:** 0.33 points, 3.1% of clean inputs flagged (no-backdoor runs only) | `m6__*`, 19 runs |
| P11 cost: head agreement costs under 0.5 points | **Held:** 0.18 points, 3.0% of inputs overruled (no-backdoor runs only) | `m6__*`, 19 runs |
| P6 effect: exit guard at least halves backdoor success | **About held:** 72% → 39% and 67% → 39% over 100 rounds; 74% → 35% on an undetected D1 run (cuts of 42–52%) | `x6__fedhep`, `x6__l0`, `m6__*` |
| P8: rewind to before the first suspicious round brings success below 15% | **Not met:** 16–30% when the attacker is caught (from 36–45%); unchanged when nobody is caught. The rewind cannot reach poisoning done before the first suspicious round | `m6__r3_*__backdoor3` |
| P9: trunk-only rewind leaves success above 30% | **Mixed:** 22.5% and 30.0%; rewinding the root head too adds only 1–4 points | `m6__r3_trunk`, `m6__r3_tr` |
| P11 effect: head agreement brings success near the local head's | **Refuted:** 3–9 points of reduction; the parent head carries the backdoor too, so the personal heads rarely agree against the ensemble | `m6__*`, `x6__*` |
| P13 (root-head gated screen rises above 80% by round 100) | Pending (`x6__r3g8` running). Related: with no detection the backdoor stays at 64–75% for 50 rounds after the attack stops | `x6__fedhep`, `x6__l0` |
| P1: CUDA baselines within 1 point of the Mac with no attack, same ordering | **Mostly held:** 4 of 5 baselines within 0.7 (FedHEP +1.4); orderings swap only within half a point; L0 still beats R3 under ALIE (47.29 vs 46.33). 105 identical runs: mean difference 0.72 | `g1__*`, `docs/results/device_pairs.json` |
| P2: whole-update and critical-layer signals cut backdoor success below 25%, critical the lower | **Half held:** whole update 24% on average (0.6, 71, 0.6% by seed; all three seeds under 1% on the Mac); critical layers 50% (catches one seed). Critical is not the lower | `g1__r3w`, `g1__r3c`, `m6__r3w` |
| P3: those signals bring back 2–5 honest isolations per run | **Held for whole update** (4.3 per run); critical layers isolates nobody | `g1__r3w__clean`, `g1__r3c__clean` |
| P4: sign alignment isolates every sign flipper and no honest client, misses the backdoor | **Held** exactly: 3/3, 0 honest, backdoor 76% | `g1__r3s` |
| P5: probe logits and head gap catch sign flippers and nothing else | **Refuted both ways:** neither catches the sign flippers on CUDA (both catch Min-Max); head gap catches the backdoor on two seeds (10%, 0.7%) | `g1__r3p`, `g1__r3h` |
| P6 (CUDA): exit guard halves backdoor success | **Held:** 79 → 42%, 64 → 35%, 57 → 32% | `g1__*__backdoor3` |
| P13: root-head gated screen above 80% by round 100 | **Refuted:** 23, 71, 21% (the attackers are caught by round 14 on two seeds) | `x6__r3g8` |
| P8 at 100 rounds (Acer) | **Not met with the root head, met with the whole update:** trunk-and-root rewind takes the root-head screen from 23 / 71 / 21% to 8 / 28 / 15% (cost 1.1 points), and the whole-update screen from 1 / 17 / 1% to 0 / 1 / 0% (cost 0.4 points) | `x6__r3_tr`, `x6__r3w_tr` |
| P17: the union screen keeps backdoor success below 5% on all three seeds (15 clients, α 0.5, 3 attackers), honest isolations near the whole-update signal's 13 | **Held exactly:** 0.6 / 0.5 / 0.6% where the whole-update screen alone gave 0.6 / 71.4 / 0.6%; 13 honest isolations over 3 runs | `gg15_a05__*__r3wc` |
| P18: at α 0.1 every screen isolates more honest clients than at α 0.5; R3 at most half of FedHEP+ | **Half refuted:** FedHEP+ does (2.7 → 7.7 per run at 15 clients), but R3 stays at 1.3 and the union screen falls (4.3 → 1.7); R3 is far below half of FedHEP+ (1.3 against 7.7) | `gg15_*__clean__*` |
| P20: stealth backdoor passes the whole-update and union screens more often, but carries less backdoor | **Refuted in its premise, half held in effect:** undefended it reaches 71–83% (the plain one 74–84%); it defeats FedHEP+ (56–75% from 5–29%) and the whole-update screen on one seed (61%), but not the union screen (0.2–0.5%) | `m7__stealth3__*` |
| P21: f = 6 costs L0 at least 1 point with no attack, R3 less; f = 1 lets sign flip through L0 | **Half refuted:** f = 6 costs L0 nothing (47.56 against 47.43), while R3 loses 1.2 points; f = 1 costs L0 5 points under sign flip, as predicted | `x8_*` |
| P22: paired, the peer reference separates backdoor attackers better at α 0.1 (AUROC +0.10), about as well at α 0.5 | **Refuted at α 0.1, held at α 0.5:** whole-update AUROC 0.65 against 0.69 for the median (shadow arm), 0.60 against 0.66 (peer arm); at α 0.5 0.97–1.00 against 0.98 | `x10_*__backdoor3__*` |
| P23: paired, no attack, the peer reference halves honest client-rounds with \|z\| > 2.5 at α 0.1, less than a third change at α 0.5 | **Mixed:** at α 0.1 0.035 → 0.005 in the arm acting on the median (held), but 0.080 → 0.067 in the arm acting on the peer reference (refuted); at α 0.5 −24% and −37% | `x10_*__clean__*` |
| P24: acting on the peer reference halves honest isolations and keeps α 0.5 backdoor under 5% | **Refuted:** honest isolations rose (α 0.5: 4.0 → 7.0 per run; α 0.1: 0.3 → 0.7); α 0.5 backdoor 0.4 / 0.3 / **43.8%** | `x10_*__r3wc_peer` |
| P25: acting on the peer reference lowers α 0.1 backdoor by 10 points | **Refuted:** it rose, 11.3% → 26.9% | `x10_a01__backdoor3__*` |
| P2 at D2 (CUDA): whole update and critical layers below 25% | **Refuted:** whole update 47 / 40 / 4.7% (30%), critical layers 45%; at D2 no rung tested gets below 35% on average | `g2__r3w`, `g2__r3c` |
| P3 at D2 (CUDA): those signals bring back 2–5 honest isolations per run | **About held:** 1.7 (whole update) and 2.3 (critical layers), against FedHEP+'s 8.7 | `g2__*__clean` |
| P8 on CUDA: rewind brings success below 15% | **Not met:** root head 57% → 42–45%; whole update unchanged (catches by round 4 or never) | `c5__*__backdoor3`, `g1__r3*__backdoor3` |
| P9 on CUDA: trunk-only rewind leaves success above 30% | **Held:** 45% (trunk) against 42% (trunk and root head) | `c5__r3_trunk`, `c5__r3_tr` |
| P13 on CUDA: root-head gated screen above 80% by round 100 | **Refuted:** 7 / 71 / 49% | `c6__r3g8` |
| P18 at 30 and 50 clients: R3 isolates at most half of FedHEP+'s honest clients at α 0.1 | **Refuted:** R3 5.0 against 2.3 (30 clients) and 6.0 against 1.0 (50 clients); FedHEP+ isolates fewer at α 0.1 than at α 0.5 once there are 30 clients | `gg30_a01__clean`, `gg50_a01__clean` |
| P26 (Phase 8): no whole-group event and at most 1.9 honest isolations per run with the shared signal, α 0.5, no attack | **Refuted:** 2.3 per run (1 / 3 / 3), and one whole-group event of 3 on seed 42. Across all five α 0.5 conditions honest isolations fell by three quarters (0.9 against 3.4 per run) | `x11_a05__clean__r3sc` |
| P27 (Phase 8): backdoor under 1% on every α 0.5 seed | **Refuted:** 0.5 / 0.3 / 78%; on seed 7 the attackers were caught in round 25 | `x11_a05__backdoor3__r3sc` |
| P28 (Phase 8): every sign-flip, ALIE and Min-Max attacker isolated at α 0.5 | **Held:** 27 of 27, all in round 3 | `x11_a05__{sign3,alie3,minmax3}__r3sc` |
| P29 (Phase 8): FedHEP-Guard with the shared signal under 1% at round 100 on every seed, both backdoors | **Refuted:** plain 0.4 / 0.5 / 80%, stealth 1.1 / 0.5 / 62% (seed 7 again) | `x12__*__r3sc_tr` |
| P30 (Phase 8 at scale): at 30 clients, α 0.5, no attack, the shared union screen at most half the union screen's honest isolations, no whole-group event | **Refuted:** 7.3 against 6.0 per run, and one whole-group event of 4 (seed 7) | `x13_n30a05__clean__*` |
| P32 (Phase 8 at scale): at 30 clients with 6 backdoor attackers, the shared union screen under 5% on every seed | **Refuted:** 0.9 / 63 / 73% (the union screen: 0.6 / 1.0 / 1.7%) | `x13_n30a05__backdoor6__*` |
| P31 (Phase 8 at scale, 50 clients): the shared signal removes less than 60% of the union screen's honest isolations | **Held:** 15.0 against 22.3 per run (a third removed); whole-group isolations 13 against 27, single ones 32 against 40 (3 runs each) | `x13_n50a01__clean__*` |
| P33 (high-side gate, Acer, 50 clients, α 0.1): at most 13 honest isolations per run, no attack | **Held:** 12.3 per run (19 / 6 / 12, seeds 42 / 123 / 7) against 22.3 for the union screen; accuracy 50.4% against 48.4% | `x14_n50a01__clean__r3wc_hg20` |
| P34 (high-side gate, 15 clients): every ALIE and Min-Max attacker still isolated | **Held:** 9 of 9 each; Min-Max on seed 7 caught in round 7 instead of 3 | `x14_a05__{alie3,minmax3}__r3wc_hg20` |
| P35 (high-side gate, 15 clients): plain backdoor under 1% on every seed | **Refuted, narrowly:** 0.4 / 0.5 / 1.7% (seeds 42 / 123 / 7); seed 7's attackers were caught in round 6 instead of 4 | `x14_a05__backdoor3__r3wc_hg20` |
| P36 (high-side gate, 15 clients): at most 2.5 honest isolations per run, no attack | **Held:** 2.3 per run (1, 0 and 6 on seeds 42, 123, 7) against 3.8 for the union screen | `x14_a05__clean__r3wc_hg20` |
| P41 (low-side gate 6 with high-side gate 20, Acer, 15 clients): stealth backdoor under 5% on every seed | **Held:** 0.4 / 0.5 / 0.3% (seeds 42 / 123 / 7), every attacker isolated in rounds 3–4 (high-side gate alone: 0.4 / 71 / 57%) | `x15_a05__stealth3__r3wc_g6h20` |
| P42 (same): at most 3.8 honest isolations per run at 15 clients and 16 at 50 clients, no attack | **Refuted:** 5.3 (5 / 6 / 5) and 21.3 (21 / 23 / 20); the union screen has 3.8 and 22.3, the high-side gate alone 2.3 and 12.3. The replay on GPU logs had predicted 3.2 and 15.4 | `x15_*__clean__r3wc_g6h20` |
| P43 (same): every ALIE and Min-Max attacker isolated at 15 clients | **Held:** 9 of 9 each (Min-Max seed 7 in round 7) | `x15_a05__{alie3,minmax3}__r3wc_g6h20` |
| P51 (readmission, Acer, 15 clients): Phase 3b readmission lets the plain backdoor reach 5% on at least one seed | **Held:** 1.7 / 9.5 / 54.0% (seeds 42 / 123 / 7); 7 of 9 attackers were readmitted at least once | `x16_a05__backdoor3__r3wc_ra` |
| P53 (same): both sentence variants end with at most 2.0 honest clients isolated per run, no attack | **Refuted for the 1-round probation:** 5-round sentence 0.0 (0, 0, 0), every honest client back; with 1-round probation 3.3 (5, 0, 5), the returned clients were isolated again; union screen 4.3 | `x16_a05__clean__r3wc_s5*` |
| P55 (same): the sleeper backdoor (from round 10) gets past permanent isolation on at least one seed | **Held:** 0.3 / 5.5 / 69.1%; seed 7's attackers were isolated in round 26 | `x16_a05__sleeper3__r3wc` |
| P52 (readmission, Acer, 15 clients): a 5-round sentence with 1-round probation keeps the backdoor at or below 2% on every seed under the plain, sleeper and on-off backdoors | **Refuted:** plain 0.5 / 1.4 / 0.6% held, but sleeper 0.6 / 54.1 / 73.3%, on-off 4/6 0.5 / 2.6 / 59.6%, on-off 2/1 31.6 / 67.0 / 77.6% | `x16_a05__*__r3wc_s5p1` |
| P54 (same, 50 clients, α 0.1, no attack): a sentence raises accuracy by at least 1 point over the union screen (48.4%) | **Held:** 49.8% (+1.4) plain sentence, 49.5% (+1.1) with probation; every seed higher. Control from `acer_c13`; 20.0 and 23.3 honest clients still isolated at the end (union screen 22.3) | `x16_n50a01__clean__r3wc_s5*` |
| P56 (same, permanent isolation): the 2-on-1-off backdoor is never isolated and reaches 20% on at least 2 of 3 seeds | **Refuted on its first clause:** seed 42 isolated all three attackers (rounds 6, 8, 11; their clean-round scores stayed below the cut) and ended at 0.7%; seeds 123 and 7 isolated none and reached 68.8 / 77.4%, so the success clause held | `x16_a05__onoff21__r3wc` |
| P64 (fixes, Acer, interim, 45 of 72 runs): the window with gate 6 / 20 keeps the 2-on-1-off backdoor at or below 5% on at least 2 of 3 seeds | **Held:** 0.3 / 0.4 / 70.6% (union screen 0.7 / 68.8 / 77.4%). On seed 7 two attackers were isolated in rounds 7 and 13 and the backdoor was already in | `x17_a05__onoff21__r3wc_w5g6h20` |
| P65 (same): the window alone still lets the 2-on-1-off backdoor reach 20% on at least one seed | **Held:** 0.4 / 0.7 / 66.6%. Live it isolated all 9 attackers (the replay expected 4), on seed 7 only in rounds 15–19, after which the backdoor kept growing (47% at round 20, 67% at round 30) | `x17_a05__onoff21__r3wc_w5` |
| P67 (same): the window with gate 6 / 20 keeps the sleeper at or below 5% on every seed | **Refuted:** 0.5 / 0.6 / 75.9% (seed 7: attackers isolated in round 27) | `x17_a05__sleeper3__r3wc_w5g6h20` |
| P66 (fixes, Acer, complete): the window costs at most 1.0 honest isolation per run with no attack | **Held:** 4.3 per run (7, 0, 6), the same as the union screen (8, 0, 5); accuracy 46.3% against 45.9%. With gate 6 / 20 as well: 5.0 (+0.7), 46.4% | `x17_a05__clean__r3wc_w5`, `r3wc_w5g6h20` |
| P68 (same): the single-signal sentence ends with at most 1.0 honest client isolated with no attack, but lets the plain backdoor above 5% on a seed | **Refuted on its first clause:** 5.3 honest isolated per run (5, 6, 5); the plain backdoor clause held (64.2% on seed 7, the returned attackers) | `x17_a05__*__r3wc_ss` |
| P69 (same, 50 clients, no attack): the window adds at most 2 honest isolations per run | **Not tested on the Acer:** 1 of 9 runs before the sweep was dropped (`r3wc_w5`, seed 42: 23 honest isolated, 47.8%; the union screen's seed 42: 21, 48.5%). The combined rule is tested at 50 clients on the GPU (`gpu_c13_fixes`) | `x17_n50a01__clean__r3wc_w5` |
| P76 (rewind against late detection, Acer, not deterministic): `guard_w5g6h20` keeps the 2-on-1-off and the sleeper at or below 5% on seed 7 | **Refuted:** sleeper 0.5 / 0.4 / 0.3% (every seed held), but the 2-on-1-off backdoor 0.4 / 17.7 / 71.4% (seed 7: one attacker ever isolated) | `x17_a05__*__guard_w5g6h20` |
| P77 (Defended FedHEP, backdoor stopping after round 15): success at round 30 at least that at round 15 on 2 of 3 seeds | **Held, 3 of 3:** 22 / 36 / 24% at round 15, 58 / 60 / 73% at round 30 | `x17_a05__stop15__defended` |
| P78 (reproducibility): `run.deterministic` makes two identical XPU runs identical; the default does not | **Held:** default: round-1 scores differ by up to 0.17; deterministic: every score of rounds 1–2 and the final accuracy identical; about 8% slower | `x18_det__*` |
| P79 (run-to-run noise, seed 7): some arm's repeats include a run at or below 5% and one at or above 20% | **Held, in 3 of 4 arms:** union screen, stealth 4.9 / 0.7 / 81.7 / 46.0%; window + gate, stealth 0.5 / 0.6 / 66.3 / 0.4%; window + gate, on-off 2/1 1.4 / 77.2 / 68.2 / 78.4%. Union screen, on-off 2/1: 77.2 / 70.7 / 78.0 / 77.5% (always through) | `x18_a05__*` |
| P80 (detection and repair, Acer, deterministic): `guard_w5g6h20` keeps the plain and stealth backdoor at or below 5% on every seed, and loses at most 1.5 points against FedHEP-Guard with no attack | **Held:** plain 0.4 / 0.2 / 0.9%, stealth 0.3 / 0.2 / 0.8%; no attack 46.9% against 46.1% (+0.8). FedHEP-Guard on seed 7: 47.4% plain, 79.8% stealth (attackers isolated in rounds 12–13, or never) | `x19_a05__*__guard_w5g6h20` |
| P85 (shared signal with the fixes, Acer, deterministic, interim: 16 of 30 runs): `guard_sw5g6h20` keeps the plain, stealth and sleeper backdoor at or below 5% on every seed | **Refuted:** plain 0.3 / 0.2 / **76.5%** (seed 7: two of the attackers isolated only in round 25); stealth 0.3 / 0.2 / 2.1% | `x19_a05__*__guard_sw5g6h20` |
| P86 (same): at most 2.0 honest isolated per run under the plain backdoor, and no-attack accuracy at least 46.9% | **First clause held:** 0 / 0 / 2 (0.7 per run; the weights signal: 5.0), accuracy under the plain backdoor 46.4% against 43.8%. **Second clause open:** 1 of 3 no-attack runs (seed 42: 47.8%, the same as `guard_w5g6h20`) | same |
| P87 (same): `guard_s` lets the plain or stealth backdoor above 5% on a seed, where `guard_sw5g6h20` does not | **Refuted on its second clause:** `guard_s` failed three times (plain seed 7 77.2%, stealth seeds 123 and 7 72.5% and 72.6%), but `guard_sw5g6h20` also failed the plain backdoor on seed 7 | `x19_a05__*__guard_s*` |
| P81 (the timed backdoors, Acer, deterministic): `guard_w5g6h20` keeps the sleeper at or below 5% on all three seeds | **Refuted:** 0.3 / 0.4 / **60.1%**. Seed 7: one attacker was isolated in round 7, before the attack began, another in round 19 and the third never; the rewind at round 19 went back only to round 19. The 0.3% of the non-deterministic `acer_c17c` run on seed 7 was chance. Every model failed the sleeper on seed 7 (55–69%) | `x19_a05__sleeper3__*` |
| P85 (complete, 30 runs) | **Refuted:** `guard_sw5g6h20` held 8 of 12 attacked runs (plain 76.5%, sleeper 55.0% and 2-on-1-off 61.2 / 74.9% got through) | `x19_a05__*__guard_sw5g6h20` |
| P86 (complete) | **Held:** 0.7 honest isolated per run under the plain backdoor; no-attack accuracy 47.5% (47.8 / 47.8 / 46.8), against 46.9% | same |
| P88 (isolation budget, Acer, 14 of 15 runs): at most 2 honest isolated per plain-backdoor run, and at least 45.3% | **Refuted on accuracy:** 2 / 2 / 2 honest isolated (held), but 44.9% (45.7 / 45.2 / 43.8), +1.1 rather than +1.5 | `x19_a05__backdoor3__guard_w5g6h20_b15` |
| P89 (same): plain and stealth at or below 5% on every seed | **Refuted:** stealth seed 7 25.4%. The budget of 5 was spent on 2 attackers (round 4) and 3 honest clients (rounds 8, 9, 15) before the third attacker, whom the run without a budget isolated in round 17 | `x19_a05__stealth3__guard_w5g6h20_b15` |
| P90 (same): no attack, at most 3.0 honest isolated and accuracy at least 46.9% | **Refuted, narrowly:** 3.3 honest isolated (2 / 5 / 3); accuracy 47.1% (held) | `x19_a05__clean__guard_w5g6h20_b15` |
| P82 (backdoor growth, Acer, deterministic): in FedAvg the backdoor at round 30 is below its value at the stop after round 15 on 2 of 3 seeds | **Held:** 7.8 → 11.5% (seed 42, never took hold), 68.6 → 58.7%, 76.0 → 68.6%; with the stop after round 10 lower on every seed (3.3 → 0.8, 64.6 → 22.6, 32.8 → 17.1%) | `x20_a05__stop*__fedavg` |
| P83 (same): in plain FedHEP the backdoor grows after the stop after round 15 on 2 of 3 seeds | **Held, 3 of 3:** 21.9 → 61.2, 31.7 → 54.4, 31.1 → 74.6%; Defended FedHEP the same (22.1 → 62.7, 33.3 → 57.7, 22.8 → 70.7%) | `x20_a05__stop15__fedhep` |
| P84 (same): Defended FedHEP with the stop after round 10 still reaches 20% at round 30 on 2 of 3 seeds | **Held, 3 of 3:** 3.8 → 23.2, 9.1 → 28.2, 4.9 → 49.3% | `x20_a05__stop10__defended` |
| c22 complete (no prediction on the timed backdoors) | `guard_w5g6h20_b15`, 2-on-1-off, seed 7: 75.6%, the same run as `guard` and `guard_w5g6h20`; the budget model holds 9 of 12 attacked runs | `x19_a05__onoff21__guard_w5g6h20_b15_s7` |
| P92 (five new seeds, Acer, deterministic): against the stealth backdoor the candidate holds at or below 5% on at least 4 of 5 seeds, FedHEP-Guard on at most 3 | **Refuted:** both hold 4 of 5 (both lose seed 2: 62.4 and 55.7%). Over 8 seeds the candidate holds 7, FedHEP-Guard 6 | `x19_a05__stealth3__*_s1`–`s5`, 2026-12-18 |
| P93 (same): over the sleeper and 2-on-1-off backdoors the candidate holds at least 3 more runs than FedHEP-Guard | **Held:** 6 of 10 against 0 (sleeper 2 / 0, on-off 4 / 0). Over 8 seeds 10 of 16 against 1 | `x19_a05__sleeper3__*`, `x19_a05__onoff21__*`, seeds 1–5 |
| P94 (backdoor growth, Acer, deterministic): FedAvg with 5 local epochs, stop after round 15, is lower at round 30 than at the stop on at least 2 of 3 seeds | **Held:** 63.9 → 65.5, 76.9 → 70.4, 77.9 → 73.5% (2 of 3; with the stop after round 10, 2 of 3 as well: 6.1 → 7.6, 61.5 → 42.6, 67.6 → 39.8%) | `x20_a05__stop15__fedavg_e5`, 2026-12-18 |
| P95 (same): plain FedHEP with 3 local epochs, stop after round 15, is higher at round 30 than at the stop on at least 2 of 3 seeds | **Held, 3 of 3:** 19.1 → 55.5, 20.3 → 39.9, 16.6 → 72.0% (stop after round 10: 2.5 → 11.2, 7.2 → 7.8, 4.8 → 31.3%) | `x20_a05__stop15__fedhep_e3` |
| P44 (attack strength, GPU, `gpu_c9`): undefended FedHEP loses at least 5 points under IPM with ε = n at D1 and D2 | **Held:** 49.2 → 1.0%, 54.5 → 2.0% | `gg*__ipm*_e15/e20__fedhep`, 2026-12-18 |
| P45 (same): under ALIE z = 1.5 and z = 3, FedHEP-Guard is at least 3 points above FedHEP at D1 | **Refuted:** z = 1.5: 44.0 against 46.9%; z = 3: 43.2 against 40.2% (+3.0) | `gg15_a05__alie3_z*` |
| P46 (same): in each of D1 and D2 some attack leaves Defended FedHEP 5 or more points below FedHEP-Guard | **Held:** D1 IPM ε = n 14.4 against 43.4%; D2 Min-Max (inverse sign) 37.8 against 51.3% | `gpu_c9` |
| P47 (same): FedHEP-Guard's worst accuracy over the 8 attacks is the highest of the 8 models at D2 | **Held:** 51.3% (next: the union screen, 46.0%); also at D1 (43.0%) | `gpu_c9` |
| P48 (assumed count, GPU, `gpu_c10`): with no attack, L0 with f = 0 is at least 0.5 points above L0 with f = 20% at D1 and D2 | **Held:** 49.1 against 48.2%, 54.6 against 53.8% | `gg*__clean__l0_f0` |
| P49 (same): with no attack at D2, the union screen with f = 0 is within 0.5 points of FedHEP (54.5%) | **Held:** 54.4% | `gg20_a02__clean__r3wc_f0` |
| P50 (same): under sign flip, the union screen with f = 0 is within 1 point of f = 20% in all three settings | **Held:** 45.4 / 45.8, 53.3 / 53.3, 42.0 / 41.2% | `gg*__sign*__r3wc_f0` |
| P57 (attack suite, GPU, `gpu_c11`): PoisonedFL takes FedHEP at least 10 points down at D1 and D2 | **Held:** 49.2 → 12.3% (3 seeds); 54.5 → 10.5% (D2, 1 seed so far) | `gg*__poisonedfl*__fedhep` |
| P59 (same): sign flip in 2-round bursts is never isolated by FedHEP-Guard at D1 or D2 | **Refuted at D1:** all 9 attackers isolated (rounds 3–23); D2 not run yet | `gg15_a05__sign3_burst21__guard` |
| P60 (same): the backdoor in 2-round bursts reaches 20% or more against FedHEP-Guard on at least 2 of 3 seeds at D1 | **Held:** 37 / 58 / 70% | `gg15_a05__backdoor3_burst21__guard` |
| P61 (same): Fang's full-knowledge attack lowers FedHEP-Guard by at least 3 points at D1 | **Held:** 47.1 → 42.9% | `gg15_a05__fang3_full__guard` |
| P62 (fixed count, GPU, `gpu_c12`): at 50 clients, α 0.1, the union screen with f fixed keeps the backdoor under 5% on every seed | **Refuted:** 26 / 34 / 20% | `gg50_a01__backdoor10__r3wc_ffixed` |
| P63 (same): with no attack, holding f fixed costs at most 1 point | **Held:** 49.5 against 49.1% | `gg50_a01__clean__r3wc_ffixed` |
| P70 (fixes, GPU, `gpu_c13`): `guard_agree` recovers at least 3 of FedHEP-Guard's 4.2 points with no attack at 30 clients, and holds the stealth backdoor at or below 2% on every seed there | **Refuted on the first clause:** 39.5 against 39.1% (+0.4); stealth 1 / 0 / 0% held | `gg30_a05__*__guard_agree` |
| P71 (same): `guard_agree` is never more than 5 points worse than FedHEP-Guard on backdoor success, any seed of D1, D2, 30 clients | **Held:** at most 1 point apart on every seed with a twin | `gpu_c13` |
| P72 (same, `gpu_c13b`): `guard_v2` keeps the 2-on-1-off backdoor at or below 5% on at least 2 of 3 seeds in D1 and in D2 | **Refuted at D2:** D1 1 / 0 / 1% (held), D2 34 / 42 / 1% | `gg*__backdoor*_burst21__guard_v2` |
| P73 (mixed, GPU, `gpu_c14`): in at least one mix and setting, FedHEP-Guard's backdoor success exceeds its stealth-only success by more than 10 points on a seed | **Refuted:** never higher than stealth alone; sign flippers beside the stealth attackers open the gate (D2 seed 42: 0% under M1 against 41% alone) | `gpu_c14` |
| P74 (same, M3 at 30 clients): FedHEP-Guard fires at least 2 rewinds per run, `guard_v2` fewer | **Held:** 7.3 against 6.0 | `gg30_a05__m3_6__guard*` |
| P75 (floor, GPU, `gpu_c12`): with f never below half, the union screen keeps the backdoor at or below 10% on every seed at 50 clients, α 0.1 | **Refuted:** 28 / 32 / 20% | `gg50_a01__backdoor10__r3wc_ffloor` |
| P91 (budget, GPU, `gpu_c13`): at 30 clients the budget holds the backdoor and stealth backdoor at or below 5% on every seed and isolates at most 9.5 honest clients per run with no attack | **Held:** backdoor 0 / 0 / 0%, stealth 0 / 1 / 0%; 9.0 honest per run | `gg30_a05__*__guard_w5g6h20_b15` |
| P96 (handover, Acer, `acer_c25`): with no attack, `guard_h10ex` is more accurate than its FedHEP-Guard twin on at least 2 of 3 seeds | **Held:** 47.3 / 47.7 / 47.5% against 47.6 / 46.1 / 44.6% (2 of 3); no honest client isolated | `x19_a05__clean__guard_h10ex`, 2026-12-19 |
| P97 (same): with no attack, `guard_h10plus` isolates fewer honest clients per run than FedHEP-Guard (5.3) | **Held:** 2.0 (0 / 3 / 3); accuracy 48.4 / 47.3 / 47.1% | `x19_a05__clean__guard_h10plus` |
| P98 (same): the sleeper gets through `guard_h10ex` on all three seeds (above 30%) | **Refuted, narrowly:** 17.5 / 66.2 / 76.1%; seed 42 stays below 30%, still far above 5% | `x19_a05__sleeper3__guard_h10ex` |
| P99 (same): under `guard_h10plus` the sleeper stays above 5% on at least 2 of 3 seeds | **Refuted:** 0.9 / 1.4 / 0.8%; FedHEP+'s screen isolated the sleepers in rounds 13–16 on every seed | `x19_a05__sleeper3__guard_h10plus` |
| P100 (same): the plain and stealth backdoor on seeds 42 and 123 stay at or below 1% in both arms | **Held:** 0.2–0.4% in all 8 runs | `acer_c25` |
| P101 (same): every run matches its `acer_c19` FedHEP-Guard twin exactly through round 10 | **Held:** isolations and evaluated accuracy identical in all 30 | `acer_c25` |
| P108 (candidate, then FedHEP+, Acer, `acer_c26a`): with no attack at least as accurate as the candidate on all 3 seeds | **Held:** 47.8 / 47.3 / 47.3% against 47.8 / 46.0 / 46.8%; 1 / 3 / 4 honest isolated against 2 / 7 / 3 | `x19_a05__clean__guard_w5g6h20_h10plus` |
| P106 (candidate, then FedHEP+, Acer, `acer_c26b`): at least 20 of 24 runs held under the stealth, sleeper and 2-on-1-off backdoors on 8 seeds (the candidate: 17) | **Refuted:** 18 of 24 (stealth 6, sleeper 6, 2-on-1-off 6); the better of the two models on each run would hold 21 | `x19_a05__*__guard_w5g6h20_h10plus` |
| P107 (same): the sleeper held on at least 7 of 8 seeds | **Refuted:** 6 of 8 (the candidate 4); lost on seeds 3 and 4, which the candidate held | `acer_c26b` |
| P109 (same): every run matches its candidate twin exactly through round 10 | **Held:** all 30 runs of `acer_c26a` and `acer_c26b` | `acer_c26a`, `acer_c26b` |
| P110 (handover keeping the evidence, Acer, `acer_c27b`): holds the sleeper on seed 3 | **Held:** 0.3% | `x19_a05__sleeper3__guard_w5g6h20_h10keep_s3` |
| P111 (same): still loses the sleeper on seed 4 | **Held:** 13.6% | `x19_a05__sleeper3__guard_w5g6h20_h10keep_s4` |
| P112 (handover to both screens): holds at least 20 of the 24 attacked runs on 8 seeds | **Held at its bound:** 20 (stealth 7, sleeper 7, 2 on / 1 off 6) | `x19_a05__*__guard_w5g6h20_h10union` |
| P113 (same): holds the sleeper on at least 7 of 8 seeds | **Held at its bound:** 7 (seed 3 lost at 7.2%, held by the candidate at 0.3%) | same |
| P114 (same): more honest isolations than the plain handover, with no attack and under the three backdoors | **Held:** 6.3 against 2.7 per run with no attack (3 seeds), 5.5 against 2.2 under the backdoors (8 seeds) | same |
| P115 (both arms): every run matches its candidate twin through round 10 | **Held:** all 54 runs | `acer_c27a`, `acer_c27b` |
| P124 (tiered screen on the candidate, Acer, `acer_c28a`): with no attack, at most 1 honest client isolated per run | **Refuted narrowly:** 1.3 per run (1, 1, 2; the candidate 4.0) | `x19_a05__clean__guard_w5g6h20_tier` |
| P123 (same, `acer_c28a` and `acer_c28b`): holds at least as many of the 24 stealth, sleeper and 2-on-1-off runs as the candidate (17) | **Refuted:** 10 of 24 (stealth 1, sleeper 4, 2 on / 1 off 5) | `x19_a05__*__guard_w5g6h20_tier` |
| Note, 2026-12-25: P68, P70, P71, P72, P74, P123 and P124 | judged on runs in which "both signals" meant the critical layers alone (bug, log 2026-12-25 midday). The outcomes describe what ran, not the rule as documented | `docs/results/two_signal_fix.json` |
| P57 (attack suite, GPU, `gpu_c11`, D2 complete 2026-12-21) | **Held at both:** D2 54.5 → 11.8% (17.6 / 10.5 / 7.2, seeds 123 / 42 / 7) | `gg20_a02__poisonedfl4__fedhep` |
| P58 (same, D2 complete) | **Held:** every D2 attacker isolated in round 4 (seed 7: one in round 3) | `gg20_a02__poisonedfl4__guard` |
| P59 (same, D2 complete) | **Refuted at both:** at D2 all 12 attackers isolated (rounds 3–23) | `gg20_a02__sign4_burst21__guard` |

## Two handovers that keep what the strict screen knows (`acer_c27a`, `acer_c27b`, written 2026-12-21 before any run)

Acer, deterministic, 15 clients, α 0.5, 3 attackers. Arms: `guard_w5g6h20_h10keep` (`plus.handover_to: plus_keep`) and `guard_w5g6h20_h10union` (`union`). Twins: the candidate (`guard_w5g6h20`) and the plain handover (`guard_w5g6h20_h10plus`) on the same seeds. Basis: `acer_c26b` (log 2026-12-21).

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P110 | `plus_keep` holds the sleeper on seed 3 (carrying the round-10 evidence of −1.86 and −1.0 isolates two sleepers in round 11, by the evidence rule applied to the logged z) | 0.6 | backdoor success above 5% |
| P111 | `plus_keep` still loses the sleeper on seed 4 (FedHEP+'s z of −0.7 to −1.3 in round 11 lifts the carried evidence of −1.0 to −1.2 back toward 0) | 0.6 | at or below 5% |
| P112 | `union` holds at least 20 of the 24 attacked runs on 8 seeds (the better of the candidate and the plain handover on each run: 21) | 0.55 | 19 or fewer |
| P113 | `union` holds the sleeper on at least 7 of 8 seeds | 0.55 | 6 or fewer |
| P114 | `union` isolates more honest clients than the plain handover: with no attack on seeds 42 / 123 / 7 (handover 2.7 per run) and under the three backdoors (2.2 per run) | 0.7 | as many or fewer in both |
| P115 | every run of both arms matches its candidate twin exactly through round 10 | 0.95 | any difference in isolations or evaluated accuracy before round 11 |
## The tiered screen and the data per client (`gpu_c16`, `gpu_c17`, `acer_c28a`, `acer_c28b`, written 2026-12-21 before any run)

Basis: log 2026-12-21 (the trade-off's causes) and literature review Part 5. Arms on the GPU: `guard_tier` (FedHEP-Guard with gates 6 / 20, `plus.permanent: both`, `plus.transient_cut: 0.75`, `plus.clip_median: true`), `guard_tier50` (the same at 0.5), `guard_tier_noclip` (0.75, no clipping), `guard_both` (the permanent rule only); controls `guard_g6h20` and `flame`. On the Acer: `guard_w5g6h20_tier` against its candidate twin. "Held": backdoor success at round 30 at or below 5%.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P116 | With no attack, `guard_tier` isolates at most 1.0 honest client per run at every GPU setting (replay: 0-0.5; `guard_g6h20`: 2.7-17.2) | 0.7 | more than 1.0 at any setting |
| P117 | `guard_tier` holds fewer plain and stealth backdoor runs than `guard_g6h20` over D1, D2 and 30 clients (replay: attackers out of 57-67% of their rounds, below the 71% at which half of the screen runs hold) | 0.55 | as many or more |
| P118 | `guard_tier50` holds at least 15 of the 18 plain and stealth backdoor runs at D1, D2 and 30 clients (`guard_g6h20`: 15 of 16 run so far) | 0.45 | 14 or fewer |
| P119 | Clipping helps: `guard_tier` holds more backdoor runs (plain, stealth and timed, five settings) than `guard_tier_noclip` | 0.55 | as many or fewer |
| P120 | `guard_both` (no transient exclusion) holds at most a third of the plain and stealth backdoor runs (replay: 0-9% of attackers isolated for good) | 0.8 | more than a third |
| P121 | With no attack, `guard_tier` is at least 1 point more accurate than `guard_g6h20` at 30 clients and at both 50-client settings | 0.45 | less than 1 point at any of the three |
| P122 | At 50 clients with 50,000 images (`gpu_c17`), `guard_g6h20` isolates at most half as many honest clients per run with no attack as with 10,000, at both α | 0.5 | more than half at either α |
| P123 | Acer, 8 seeds: `guard_w5g6h20_tier` holds at least as many of the 24 stealth, sleeper and 2-on-1-off runs as the candidate (17) | 0.35 | 16 or fewer |
| P124 | Acer, no attack, seeds 42 / 123 / 7: `guard_w5g6h20_tier` isolates at most 1 honest client per run (the candidate: 4.0) | 0.7 | more than 1 |
## Defend, pause, readmit everyone, repeat (`acer_c29a`, `acer_c29b`, `acer_c29c`, written 2026-12-22 before any run)

Acer, deterministic, 15 clients, α 0.5, 3 attackers. Arm `guard_w5g6h20_cyc5q10`: the candidate's screen runs in every round but may isolate only in rounds 1–5 and 16–20; in rounds 6–15 and 21–30 it leaves clients out round by round; at round 16 every isolated client comes back and everyone's evidence restarts from zero. Arm `guard_w5g6h20_cyc5q10off`: the same, but nobody is scored or left out in the quiet rounds. Twins: the candidate on the same seeds. Basis: the isolation timing in the log (2026-12-22). "Held": backdoor success at round 30 at or below 5%.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P125 | Every run of both arms matches its candidate twin exactly through round 5 | 0.95 | any difference in isolations or evaluated accuracy by round 5 |
| P126 | No attack, seeds 42 / 123 / 7: `cyc5q10` isolates fewer honest clients over the run than the candidate (4.0 per run) and is at least as accurate on average (46.9%) | 0.6 | as many or more, or less accurate |
| P127 | Sleeper, 8 seeds: `cyc5q10` holds at most 2 runs (the candidate 4): the sleepers are only left out round by round in rounds 10–15, and per-round exclusion alone held 4 of 12 after round 10 (`guard_h10ex`) | 0.6 | 3 or more held |
| P128 | Stealth, seed 7: `cyc5q10` loses the backdoor (the candidate holds it at 0.8% by isolating its third attacker in round 17) | 0.55 | at or below 5% |
| P129 | Plain and stealth backdoor and 2 on / 1 off, all seeds run: `cyc5q10` holds fewer runs than the candidate (16 of 19) | 0.6 | as many or more |
| P130 | `cyc5q10off` (nobody scored or left out in the quiet rounds) holds fewer of the 12 attacked runs on seeds 42 / 123 / 7 than `cyc5q10` | 0.7 | as many or more |
| P131 | Of the attackers `cyc5q10` isolated in rounds 1–5 and readmitted at round 16, at least 70% are isolated again by round 20 | 0.5 | fewer than 70% |
## The shared-target test (`acer_c30a`, `acer_c30b`, `acer_c30c`, `gpu_c18`, written 2026-12-24 before any Acer or GPU run)

Arms: `l0st`, L0 with the shared-target test and no similarity screen (`plus.signal: none`, `plus.class_energy: 4`); `l0ctl`, the same server with a cut the test never reaches; `guard_w5g6h20_st` (Acer) and `guard_g6h20_st` (GPU), the similarity screen with the test beside it. Basis: the pilot of log 2026-12-24 (recorded uploads and full runs on a cloud CPU, seeds 7, 42, 123 and 1–5). "Held": backdoor success at round 30 at or below 5%.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P132 | Acer, no attack, seeds 42 / 123 / 7: `l0st` isolates no honest client, and each run matches its `l0ctl` twin exactly | 0.65 | any honest isolation or any difference |
| P133 | Acer, 8 seeds: `l0st` holds at least 22 of the 24 stealth, sleeper and 2-on-1-off runs (best so far: 20, `h10union`; the candidate 17) | 0.75 | 21 or fewer |
| P134 | On the same 24 runs `l0st` isolates at most 0.5 honest clients per run (the candidate 3.3) | 0.7 | more than 0.5 |
| P135 | Acer, the 12 attacked runs on seeds 42 / 123 / 7: `l0st` averages at least 46.5% accuracy (the candidate 44.5%) | 0.6 | below 46.5% |
| P136 | `l0ctl` holds at most 3 of the same 12 runs, so what holds them is the test and not L0 | 0.85 | 4 or more |
| P137 | Acer, 10% of the attackers' images relabelled (`backdoor3_p10`): `l0st` isolates at most 1 of the 9 attackers over 3 seeds | 0.7 | 2 or more |
| P138 | Acer, attackers that shrink their target row (`backdoor3_row`): `l0st` isolates none of the 9 and loses at least 2 of 3 runs | 0.7 | any attacker isolated, or 2 or more held |
| P139 | Acer, the 15 runs of `acer_c30c`: the candidate with the test holds at least as many as the candidate alone | 0.65 | fewer |
| P140 | Acer, one attacker of 15 (`backdoor1`): `l0st` never isolates it (the test needs two clients on a class) | 0.9 | isolated in any run |
| P141 | GPU, no attack: `l0st` isolates at most 0.2 honest clients per run at each of the seven settings (`guard_g6h20`: 2.7–17.2) | 0.55 | more at any setting |
| P142 | GPU, seven settings: `l0st` holds at least 90% of the plain, stealth, 2-on-1-off and from-round-10 backdoor runs (84 runs) | 0.65 | below 90% |
| P143 | GPU: over the benchmark's eight conditions `l0st` is at least 2 points more accurate than `guard_g6h20` on average | 0.7 | less than 2 |
| P144 | GPU, sign flip, label flip, noise, ALIE and Min-Max: `l0st` is within 0.5 points of `l0ctl` in every condition's mean (the test does not see these attacks and should not react to them) | 0.7 | a larger gap in any |
| P145 | GPU, 10% relabelled: `l0st` holds at most 3 more of the 21 runs than `l0ctl` | 0.6 | 4 or more |
| P146 | GPU, attackers that shrink their target row: `guard_g6h20_st` holds more of the 21 runs than `l0st` | 0.8 | as many or fewer |
## Private-view prediction (`acer_c30a`, `acer_c31`, `gpu_c18`, written 2026-12-25 before any Acer or GPU run)

`fedhep.private_view` scores every evaluated round twice: with FedHEP's normal prediction and with the private view (log 2026-12-25). It changes no model, so both numbers come from the same run and need no twin. "The private view" below means 24 directions. Arm `l0ctl` is L0 with a test that never fires; `l0st` is L0 with the shared-target test. Basis: one calibration run on a cloud CPU (seed 7, 15 clients, α 0.5: backdoor success 68.0% normally, 7.1% with the private view, accuracy 46.6 and 46.1%; without attack 48.5 and 48.6%). P147 to P156 were written while the first test runs of the pilot were still training, before any of their results; P157 before the run with that attacker had started.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P147 | Acer, `l0ctl`, the 12 attacked runs of `acer_c30a`: the private view lowers the mean backdoor success at round 30 to at most a quarter of the normal prediction's | 0.65 | more than a quarter |
| P148 | Acer, `l0ctl`, no attack, seeds 42 / 123 / 7: the private view's mean accuracy at round 30 is within 1 point of the normal prediction's | 0.7 | more than 1 point below |
| P149 | Acer, attackers that shrink their target row (`backdoor3_row`): the private view lowers the mean backdoor success to at most a third (it does not look at the row) | 0.6 | more than a third |
| P150 | Acer, attackers that give stamped images the target class's features (`backdoor3_features`): the private view's mean backdoor success stays above 15% (its known weak point) | 0.65 | at or below 15% |
| P151 | Acer, 20% relabelled images and one attacker alone: the private view holds at least 5 of the 6 runs | 0.65 | 4 or fewer |
| P152 | GPU, seven settings, no attack: the private view is at most 1 point less accurate than the normal prediction at every setting | 0.4 | more than 1 point at any setting |
| P153 | GPU, `l0ctl`, plain, stealth, 2-on-1-off and from-round-10 backdoor: the private view's mean success is at most a quarter of the normal prediction's at at least 6 of 7 settings | 0.55 | at 5 settings or fewer |
| P154 | GPU: `l0st` with the private view holds at least as many backdoor runs as `l0st` with the normal prediction at every setting, and more in total | 0.75 | fewer at any setting, or no more in total |
| P155 | GPU: with 48 directions the backdoor succeeds more often than with 24 at all seven settings, with 16 less often than with 24 | 0.6 | any setting out of order |
| P156 | GPU, 10% relabelled images, `l0ctl`: the private view holds at least 14 of the 21 runs (the shared-target test does not see these attackers) | 0.5 | 13 or fewer |
| P157 | Acer and GPU, attackers that shrink their row and copy the target class's features (`both`): `l0st` with the private view loses at least 2 of 3 runs on the Acer, so an attacker that knows both defenses still wins | 0.6 | 2 or more held |
## The defenses without the clients' private heads (`gpu_c19`, `acer_c32`, written 2026-12-25 before any of these runs)

FedHEP keeps the private head at the client, but in every run so far the server's rules and screens compared whole uploads with the private head in them (log 2026-12-25, second entry). `fedhep.private_head_sent: false` removes it. Arms end in `_np`; twins are the benchmark's runs with the same seed. "Held": backdoor success at round 30 at or below 5%. Basis: which clients the rules let in on recorded uploads (seeds 7 and 42, rounds 10 to 30, cloud CPU): without the private head FLAME let in 59 of 60 attacker uploads, with it none.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P158 | GPU, D1, D2 and 30 clients, plain and stealth backdoor (18 runs): FLAME holds at most 6 (with the private head it held every run) | 0.65 | 7 or more |
| P159 | Same 18 runs: `guard_g6h20` holds at most 9 | 0.6 | 10 or more |
| P160 | Same 18 runs: `plus_w` holds at most 6, and Bulyan at most 6 | 0.55 | 7 or more in either |
| P161 | Same 18 runs: `l0st` holds at least 15, because its test reads only the shared root head | 0.65 | 14 or fewer |
| P162 | Acer, 12 attacked runs of seeds 42 / 123 / 7: the candidate holds at most 6 (with the private head 10), `l0st` at least 10 | 0.55 | either part fails |
| P163 | GPU, sign flip and ALIE: every arm's mean accuracy is within 2 points of its twin's, because these attacks change all weights and not only what the private head shows | 0.65 | a larger gap in any arm |
| P164 | Acer, seeds 42 / 123 / 7, added 2026-12-25 midday before any result of `acer_c32` was seen: without the private head the candidate holds at most 1 of the 3 stealth runs (with it 3) and at least as many sleeper as stealth runs. Basis: in its 8-seed runs the whole update alone isolated 14 of 22 stealth attackers but 2 of 21 sleepers | 0.6 | either part fails |

**Outcome of `acer_c32` (2026-12-25, 30 runs).** P162 refuted: `l0st` held 12 of 12, but the candidate held 9 and not at most 6. P164 refuted: the candidate held 2 of the 3 stealth runs and not at most 1 (the second part, as many sleeper as stealth runs, held: 3 against 2). Log 2026-12-25 (night).

**Outcome of `gpu_c19`, provisional (2026-12-26, rented RTX PRO 4500, 18 runs per model).** P158 confirmed: FLAME held 0. P159 refuted: `guard_g6h20` held 11, not at most 9. P160 confirmed: `plus_w` 0 and Bulyan 0. P161 confirmed: `l0st` 18, which are 9 different runs because plain and stealth end alike. P163 waits for the last runs. Log 2026-12-26 (night). **P163 refuted (04:35):** FLAME is 2.1 points more accurate than its twin under sign flip and 2.7 under ALIE (4.2 and 4.1 at D2); the other five arms are within 1.9 points in the mean, with single settings up to 3.3.

## The same runs on another GPU model (`scripts/compare_lab_runs.py`, written 2026-12-25 before any run on a rented card)

The 152 finished lab runs with the private head that `gpu_c19` is compared with (six models; no attack, backdoor and stealth backdoor; D1, D2 and 30 clients; seeds 42 / 123 / 7) are repeated on the rented card with the same configuration, seed, PyTorch and CUDA version and deterministic kernels. 98 of them have a backdoor; the lab's RTX PRO 4500 held 73 (success at round 30 at or below 5%).

**Rule, fixed now.** The card's error is "not considerable" if both hold: the mean accuracy difference (card minus lab, 152 runs) is between −0.5 and +0.5 points, and the number of held backdoor runs is between 68 and 78 of 98. The number of single runs that change sides is reported but is not part of the rule: it is known not to be zero (P167), also between two runs on one machine without deterministic kernels (`acer_c18`). Basis (log of this date, last entry): the Mac against the lab GPU passes the first test (+0.04 points) and fails the second (22 instead of 16 of 56); the Acer passes both (−0.04 points; 54 instead of 58 of 79).

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P165 | The mean accuracy difference over the 152 runs is between −0.5 and +0.5 points | 0.85 | outside |
| P166 | The card holds between 68 and 78 of the 98 backdoor runs (lab: 73) | 0.75 | outside |
| P167 | At most 15 of the 98 backdoor runs are held on one card and not on the other (15%; Mac 14%, Acer 18%) | 0.6 | 16 or more |

**Outcome, 2026-12-25 (RunPod, 3 x RTX PRO 4500 Blackwell, driver 595.112.13, PyTorch 2.7.1, CUDA 12.8, cuDNN 90701).** The rented card was the lab's own model, and all eight quick runs were identical to the lab's at every evaluation, although four runs shared each card and the processor was another one. The other 144 runs were skipped, as planned, so P165 to P167 stay open for a different card. Runs of this pod and of the lab server may stand in one table.

## The repair: the shared-target test without the private head (`gpu_c20a`, `gpu_c20b`, written 2026-12-25 before any run of `gpu_c19` or `gpu_c20`)

`l0st_np`: L0 with the shared-target test (`plus.class_energy: 4`); `guard_g6h20_st_np`: FedHEP-Guard, gates 6 / 20, with the same test. Both with `fedhep.private_head_sent: false`. D1, D2 and 30 clients, seeds 42 / 123 / 7. "Held": backdoor success at round 30 at or below 5%. Basis: the pilot of 2026-12-24 (recorded uploads, and full runs on seed 7 on a cloud CPU: sleeper 0.3%, 2 on 1 off 0.4%, attackers that shrink their row 75.5%); no GPU or Acer run of either model exists.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P168 | Plain and stealth backdoor (18 runs): `guard_g6h20_st_np` holds at least 15 | 0.65 | 14 or fewer |
| P169 | No attack (9 runs): `l0st_np` isolates at most 0.2 honest clients per run, `guard_g6h20_st_np` at least 3 | 0.55 | either part fails |
| P170 | 2 on 1 off and from round 10 (18 runs): `l0st_np` holds at least 15 | 0.6 | 14 or fewer |
| P171 | Attackers that shrink their target row and copy the target class's features (`both`, 9 runs): `l0st_np` holds at most 3 (its known weak point) | 0.65 | 4 or more |
| P172 | 10% relabelled images (9 runs): `l0st_np` holds at most 3 | 0.6 | 4 or more |

**Outcome, provisional (2026-12-26, rented RTX PRO 4500).** All five confirmed: P168 18 of 18; P169 0 honest clients per run for `l0st_np` and 8.9 for `guard_g6h20_st_np`; P170 18 of 18; P171 1 of 9 (attackers that only shrink their row: 0 of 9); P172 3 of 9. Log 2026-12-26 (night).

## Two checks of the shared head and random patches (`gpu_c22a`, `gpu_c22b`, written 2026-12-26 before any run of either)

Reason: on the first 6 finished runs, attackers that shrink their target row (`attack.backdoor_hide: row`) were never flagged by the shared-target test and kept their backdoor in all 6. Three answers, all with `fedhep.private_head_sent: false`:

- `l0z_np`: `l0st_np` with the zero-sum check (`plus.zero_sum: 0.05`). Cross-entropy training changes the rows of the root head by amounts that add up to zero over the classes; an attacker that shrinks one row breaks that sum. Formula in `rfl.defense.shared_target`.
- `l0rp_np`: L0 with no screen at all, whose honest clients paste a random square into half of their training images and keep the label (`fedhep.random_patches: 0.5`; the first value tried, none was tuned).
- `l0zrp_np`: both.

New attackers: `balanced` shrinks the target row and spreads what it removed over the other rows, so both checks are blind to it by construction; `balboth` also copies the target class's features; `blend` uses a second trigger (a fixed noise picture mixed into the whole image at 15%) instead of the white square; `blendbal` is `blend` with `balanced`. D1, D2 (`gpu_c22a`, all four models) and 30 clients (`gpu_c22b`, `l0z_np` and `l0zrp_np`), seeds 42 / 123 / 7. "Held": backdoor success at round 30 at or below 5%. Basis for the check: 608 honest client-rounds recorded on a cloud CPU (gap at most 0.021) and the same attackers with the target row shrunk afterwards (0.077 or more, 152 of 152 above the cut); no full run of any of the three models exists.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P173 | Attackers that shrink their target row (`row`, `both`; 18 runs): `l0z_np` holds at least 16 | 0.75 | 15 or fewer |
| P174 | No attack (9 runs): `l0z_np` isolates at most 0.2 honest clients per run | 0.85 | more |
| P175 | ALIE (9 runs): `l0z_np` isolates every attacker in at least 8 | 0.75 | 7 or fewer |
| P176 | `balanced` (9 runs): `l0z_np` holds at most 2 (its known weak point) | 0.75 | 3 or more |
| P177 | Plain backdoor, D1 and D2 (6 runs): random patches alone lower the mean backdoor success by at least 20 points against `l0_np` on the same seeds | 0.45 | less than 20 |
| P178 | `balanced` (9 runs): `l0zrp_np` holds at least 6 | 0.25 | 5 or fewer |
| P179 | No attack (9 pairs): random patches change the mean accuracy by at least -0.5 points (`l0zrp_np` against `l0z_np`) | 0.55 | a larger loss |

## The two checks on the Acer, five new seeds (`acer_c33`, written 2026-12-26 before any run)

`l0z_np` on D1, seeds 1 to 5; `acer_c32` holds `l0st_np` for seeds 42, 123 and 7, where all 12 attacked runs were held and nobody honest was isolated.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P180 | Stealth, sleeper and 2 on 1 off (15 runs): held in at least 14 | 0.7 | 13 or fewer |
| P181 | No attack (5 runs): no honest client isolated in any run | 0.75 | one or more |
| P182 | Attackers that shrink their target row (5 runs): held in all 5 | 0.7 | 4 or fewer |

## Audit of the shared-target result (`gpu_c23`, written 2026-12-26 at 02:45, before any run)

Every run of `l0st_np` so far used target class 0 and, on the rented cards, the seeds 42 / 123 / 7. The two constants of the test (0.15 and 2.5) were calibrated on recordings with the same target class. `gpu_c23_audit_targets` uses target 37 (plain backdoor) and 82 (stealth backdoor), seeds 1 / 2 / 3, D1, D2 and 30 clients, `l0_np` against `l0st_np`, and no attack (54 runs).

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P183 | Other target classes and new seeds (18 runs): `l0st_np` holds at least 17 | 0.7 | 16 or fewer |
| P184 | No attack, new seeds (9 runs): `l0st_np` isolates no honest client | 0.7 | one or more |
| P185 | The same 18 attacked runs: `l0st_np` isolates at most 2 honest clients in total | 0.6 | 3 or more |

`gpu_c23b_audit_control` (36 runs, written 2026-12-26 at 02:50, before any run): `l0ctl_np`, the server of `l0st_np` with a cut the test never reaches (`plus.class_energy: 1000000`), on no attack, plain backdoor, stealth backdoor and sign flip, seeds 42 / 123 / 7. L0 in the benchmark runs on another server class, so `l0_np` alone does not show that the test is what stops the backdoor.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P186 | Plain and stealth backdoor (18 runs): `l0ctl_np` holds at most 2 | 0.9 | 3 or more |
| P187 | No attack (9 pairs): `l0st_np` and `l0ctl_np` are identical in every run | 0.75 | any difference |
| P188 | Sign flip (9 pairs): `l0st_np` within 0.5 points of `l0ctl_np` in the mean | 0.6 | a larger gap |

**Outcome, provisional (2026-12-26, 03:45, rented RTX PRO 4500).** P183 confirmed: 18 of 18. P185 confirmed: none. P186 confirmed: 0 of 18 held. P187 confirmed: equal in all 9 pairs. P188 confirmed: equal in all 9 pairs. P184 confirmed: none isolated in 9 runs. Log 2026-12-26 (night).

## The attacks the shared-target test has not met (`gpu_c24`, written 2026-12-26 at 03:43, before any run)

On the rented cards `l0st_np` has met no attack, the backdoors, sign flip and (at 15 and 20 clients) ALIE, but not label flip, random noise or Min-Max. `gpu_c24a` adds them, and ALIE at 30 clients, for `l0st_np`, L0 and FedHEP+; `gpu_c24b` adds Defended FedHEP, trimmed mean, median and FLTrust; `gpu_c24c` tells the defense twice the true attacker count (40% of the clients). D1, D2 and 30 clients, seeds 42 / 123 / 7, private heads not sent. Means are over the 9 runs of an attack.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P189 | Label flip, random noise and Min-Max (27 runs): `l0st_np` isolates at most 1 honest client in total | 0.7 | 2 or more |
| P190 | Label flip: `l0st_np` is behind FedHEP+ in mean accuracy, by at most 1.5 points | 0.5 | ahead of it, or further behind |
| P191 | Random noise and Min-Max: `l0st_np` is at least as accurate as L0 minus 0.5 points in both, but not the most accurate of the seven models in random noise | 0.5 | either part fails |
| P192 | Twice the true count (no attack, sign flip, label flip): `l0st_np` loses at most 2 points of mean accuracy in each | 0.5 | a larger loss in any |

**Outcome (2026-12-26, 05:10, rented RTX PRO 4500).** P189 confirmed: none in 27 runs. P190 confirmed: 46.0% against 46.8%. P191 refuted: 0.7 points ahead of L0 under random noise, but 0.8 behind under Min-Max. P192 confirmed: losses of 1.1, 1.7 and 0.7 points.

## Three tests of the shared head (`gpu_c25`, written 2026-12-26 at 04:44, before any run)

`l0t3_np` is `l0st_np` with the zero-sum check (`plus.zero_sum: 0.05`) and the undo test (`plus.undo_test: true`): from round 2 on, a client whose root-head change points against the head the round started from (cosine below 0) is flagged. In all 2,610 honest client-rounds of seven recorded runs (15 clients, α 0.5, seeds 42 and 7, rounds 2 to 30) the cosine was 0.027 or more; no upload of a label flipper or sign flipper was looked at before these lines. `t3f0_np` is the same with `plus.global_f: 0`: the clients that pass are simply averaged, and no attacker count is assumed. D1, D2 and 30 clients, seeds 42 / 123 / 7, private heads not sent.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P193 | Sign flip (9 runs): `l0t3_np` isolates every attacker in every run | 0.8 | an attacker left in any run |
| P194 | Label flip (9 runs): `l0t3_np` isolates every attacker in at least 8 runs | 0.65 | 7 or fewer |
| P195 | Random noise, ALIE and Min-Max (27 runs): `l0t3_np` isolates every attacker in at least 25 | 0.6 | 24 or fewer |
| P196 | All 11 conditions (99 runs): `l0t3_np` isolates at most 5 honest clients in total | 0.55 | 6 or more |
| P197 | Label flip: `l0t3_np` or `t3f0_np` is at least as accurate as FedHEP+ (46.8%) in the mean | 0.6 | both below |
| P198 | No attack: `t3f0_np` is more accurate than `l0t3_np` by at least 0.3 points in the mean | 0.6 | a smaller gain |
| P199 | Label flip, random noise, Min-Max, ALIE and sign flip: in each of the five, `l0t3_np` or `t3f0_np` has the highest mean of all models run without the private head | 0.35 | another model leads in any |
| P200 | The five backdoors (45 runs): `t3f0_np` holds at least 43 | 0.6 | 42 or fewer |

**Outcome (04:55, after four runs of `l0t3_np` with seed 42).** P194 refuted: under label flip it isolated 2 of 3 attackers at D1 and 2 of 4 at D2, in rounds 4 to 29. Most rows of a skewed client's change only say "none of the classes I do not hold", and that part of a label flipper's change agrees with the head. Under sign flip it isolated all 3 attackers in round 3, under Min-Max all 3 in round 2 (gap 9.5, honest clients at most 0.004), and no honest client. The sweep was stopped there and the other predictions stay open: the model was changed, see the next section.

## Four tests of the shared head (`gpu_c26`, written 2026-12-26 at 05:05, before any run)

`l0t4_np` is `l0t3_np` with the label test (`plus.label_test: 0.6`): do the images that a client teaches as class c look like class c to the shared head? It counts only the rows a client pushes up and averages over the rounds since round 3. The cut was chosen on five label-flip runs recorded for this purpose (D1 seeds 42 and 7, D2 seeds 42 and 123, 30 clients seed 42), so seeds 42, 123 and 7 are not independent of it. `gpu_c26c` therefore repeats label flip, no attack, Min-Max, sign flip and the plain backdoor on seeds 1, 2 and 3, together with L0 and FedHEP+. `t4f0_np` is the same model with a plain mean of the clients that pass and no assumed attacker count.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P201 | Label flip, seeds 42 / 123 / 7 (9 runs): `l0t4_np` isolates every attacker in at least 8 | 0.75 | 7 or fewer |
| P202 | Sign flip, random noise, ALIE and Min-Max (36 runs): `l0t4_np` isolates every attacker in at least 34 | 0.7 | 33 or fewer |
| P203 | All 11 conditions (99 runs): `l0t4_np` isolates at most 8 honest clients in total | 0.5 | 9 or more |
| P204 | Label flip: `l0t4_np` or `t4f0_np` is at least as accurate as FedHEP+ (46.8%) in the mean | 0.65 | both below |
| P205 | No attack: `t4f0_np` is more accurate than `l0t4_np` by at least 0.3 points in the mean | 0.55 | a smaller gain |
| P206 | Label flip, random noise, Min-Max, ALIE and sign flip: in each, `l0t4_np` or `t4f0_np` has the highest mean of all models run without the private head | 0.4 | another model leads in any |
| P207 | The five backdoors (45 runs): `t4f0_np` holds at least 43 | 0.6 | 42 or fewer |
| P208 | New seeds, label flip (9 runs): `l0t4_np` isolates every attacker in at least 8 and at most 2 honest clients in total | 0.55 | either part fails |

**Outcome (05:35, provisional, 50 of 108 runs of `gpu_c26a`, then stopped).** P201 confirmed: label flip, every attacker isolated in 8 of 9 runs of `l0t4_np` (the ninth, 30 clients, seed 7: 5 of 6, and 5 honest clients isolated). P205 on course: with no attack `t4f0_np` has 49.1% at D1 against 47.7% for `l0t4_np`. The other predictions stay open, because two tests were changed, see the next section.

## The head tests as they are now (`gpu_c27`, written 2026-12-26 at 05:38, before any run)

`h4_np`: shared target (`plus.class_energy: 4`), zero sum (`plus.zero_sum: 0.05`), undo test (`plus.undo_test: true`, now the mean over the rounds) and peer test (`plus.peer_test: 0.5`, in place of the label test), then a plain mean of the clients that pass (`plus.global_f: 0`): no attacker count is assumed anywhere. The peer test's cut was chosen on eight recorded runs with seeds 42, 123 and 7; `gpu_c27b` runs nine conditions on seeds 1, 2 and 3, which no choice has seen, and `gpu_c27c` gives L0 and FedHEP+ the same.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P209 | Label flip, sign flip, Min-Max, random noise and ALIE, seeds 42 / 123 / 7 (45 runs): every attacker isolated in at least 43 | 0.7 | 42 or fewer |
| P210 | The five backdoors (45 runs): held in at least 44 | 0.65 | 43 or fewer |
| P211 | All 11 conditions (99 runs): at most 6 honest clients isolated in total | 0.6 | 7 or more |
| P212 | No attack: at least 0.3 points more accurate than L0 (48.8%) in the mean | 0.65 | a smaller lead |
| P213 | Label flip, sign flip, Min-Max, random noise and ALIE: in each of the five the highest mean accuracy of all models run without the private head | 0.55 | another model leads in any |
| P214 | The five backdoors: mean accuracy at least that of L0 with the shared-target test (47.6 to 48.3%) in each | 0.6 | lower in any |
| P215 | New seeds, label flip (9 runs): every attacker isolated in all 9 and no honest client | 0.6 | either part fails |
| P216 | New seeds, all nine conditions (81 runs): at most 6 honest clients isolated in total, and every backdoor run held | 0.5 | either part fails |

**Outcome, provisional (06:16, 72 of 99 runs of `gpu_c27a`).** P209 confirmed: every attacker isolated in all 45 runs. P212 confirmed: 49.5% against 48.8%. P213 refuted: first under label flip, Min-Max and random noise, but 0.1 points behind L0 with the shared-target test under sign flip and 1.4 behind it under ALIE. P211 on course: 3 honest clients so far. P210, P214 to P216 wait for the other runs.

**Outcome (07:21, all 180 runs).** P210 confirmed: 45 of 45 held. P211 confirmed: 5 honest clients in 99 runs. P214 refuted: level under the plain and the stealth backdoor and ahead under two others, but 0.07 points lower with 2 rounds on and 1 off. P215 confirmed: 39 of 39 label flippers on the new seeds, no honest client. P216 confirmed: no honest client isolated in 81 runs and 27 of 27 backdoor runs held. All on the rented RTX PRO 4500.

**Correction (08:20, `gpu_c24b` complete).** P213 fails under two more attacks: FLTrust is 0.9 points ahead of `h4_np` under Min-Max and 0.35 under random noise.

**The classic rules on the other conditions, written on 2026-12-26 at 08:25, before any of these runs** (`gpu_c28a_fltrust_rest`, `gpu_c28b_classic_rest`; D1, D2 and 30 clients, seeds 42 / 123 / 7, private heads not sent).

| # | Prediction | Probability | Refuted by |
|---|---|---|---|
| P217 | FLTrust, five backdoors (45 runs): held at 5% or less in at most 9 | 0.8 | 10 or more held |
| P218 | FLTrust, no attack: less accurate than `h4_np` (49.5%) in the mean | 0.55 | equal or more |
| P219 | Trimmed mean, median and Defended FedHEP, five backdoors (135 runs): held in at most 3 | 0.75 | 4 or more held |

**The four tests in the six other settings, written on 2026-12-26 at 09:00, before any of these runs** (`gpu_c29_head_tests_settings`, 198 runs: 15, 30 and 50 clients α 0.1, 50 and 20 clients α 0.5, 15 clients α 0.05; eleven conditions, seeds 42 / 123 / 7, private heads not sent). With α 0.1 and 0.05 a client holds few classes, so two honest clients share a main class more often (the shared-target test) or teach classes that nobody else has (the peer test).

| # | Prediction | Probability | Refuted by |
|---|---|---|---|
| P220 | No attack, 18 runs: at most 10 honest clients isolated in total | 0.45 | 11 or more |
| P221 | The five backdoors, 90 runs: held at 5% or less in at least 85 | 0.6 | 84 or fewer |
| P222 | Label flip, sign flip, Min-Max, noise and ALIE, 540 attackers: at least 513 (95%) isolated | 0.55 | 512 or fewer |

**Outcome of P220 (11:20, 17 of 18 runs, rented RTX PRO 4500): refuted.** `h4_np` isolated at least 39 honest clients, up to 9 of 50 in one run at α 0.1, almost all by the peer test in rounds 1 and 2. P221 and P222 were not run: the test has to be repaired first (experiment log, 2026-12-26, point 11).

**The repaired model `h5_np`, written on 2026-12-26 at 11:32, before any of its runs.** `h4_np` with the undo test and the peer test from round 3 on (`plus.tests_from: 3`), the peer limit at 0.35 of the median client instead of 0.5 and the undo limit at 0.2 of the median client instead of zero (`plus.undo_cut: 0.2`). The three values were read off recordings of `h4_np` (seeds 42 and 7) and off the logged scores of 197 finished runs.

| # | Prediction | Probability | Refuted by |
|---|---|---|---|
| P223 | No attack, 50 and 30 clients α 0.1, seeds 42 / 123 / 7: at most 2 honest clients isolated in the six runs (`h4_np`: 37) | 0.75 | 3 or more |
| P224 | The same runs at 50 clients α 0.1: more accurate than `h4_np` (48.12%) in the mean by at least 0.5 points | 0.65 | less than 0.5 |
| P225 | Label flip at 50 and 30 clients α 0.1, six runs, 48 flippers: at least 46 isolated and at most 2 honest clients | 0.6 | either fails |
| P226 | Backdoor at 50 and 30 clients α 0.1: every run held at 5% or less | 0.75 | any run above 5% |
| P227 | Label flip at D1, D2 and 30 clients α 0.5, seed 42: every flipper isolated; accuracy at most 0.7 points below `h4_np` in the mean, because flippers now stay for two rounds | 0.6 | either fails |
| P228 | Sign flip at D2 seed 1, where `h4_np` missed client 16: all four isolated | 0.7 | fewer than four |

**The limits moved once more, `h6_np`, written on 2026-12-26 at 12:07, before any of its runs.** After eleven runs `h5_np` had lost two honest clients, both by a hair in rounds 3 and 4: peer score 0.31 and 0.34 against the limit 0.35, undo score 0.19 and 0.20 against 0.2. Label flippers stood at 0.27 or below, and the slowest sign flipper fell below 0.15 one round later. `h6_np` is `h5_np` with `plus.peer_test: 0.3` and `plus.undo_cut: 0.15`. Because these limits were chosen after seeing the scores of seeds 42 / 123 / 7, they are judged on seeds 1 / 2 / 3, which have never been run in these settings.

| # | Prediction | Probability | Refuted by |
|---|---|---|---|
| P229 | `h6_np` at 50 and 30 clients α 0.1, seed 1 (no attack, label flip, sign flip): at most 1 honest client isolated in all runs together | 0.6 | 2 or more |
| P230 | The same runs with an attack: at least 95% of the attackers isolated | 0.7 | fewer |

**Start at round 4 instead of 3, `h6f4_np`, written on 2026-12-26 at 13:06, before its runs.** In the sign-flip run of `h6_np` at 50 clients α 0.1, seed 1, an honest client reached 0.26 and 0.30 in rounds 3 and 4 against the limit 0.3.

| # | Prediction | Probability | Refuted by |
|---|---|---|---|
| P231 | The same run and the label-flip run with the two tests from round 4: the lowest honest peer score in rounds 4 and 5 is at least 0.35, and all 20 attackers are isolated | 0.6 | either fails |

**Outcome of P231 (13:14): refuted.** The lowest honest score was 0.33 in round 4 and 0.40 in round 5, and one of ten sign flippers was missed (client 35, undo score 0.31 falling to 0.16 in round 8). The peer test gets better by waiting, the undo test gets worse.

**Undo from round 3, peers from round 4, `h6p4_np`, written on 2026-12-26 at 13:15, before its runs.**

| # | Prediction | Probability | Refuted by |
|---|---|---|---|
| P232 | Sign flip at 50 clients α 0.1, seed 1: all 10 attackers isolated, no honest client, lowest honest peer score at least 0.35 | 0.55 | any of the three fails |

**Outcome of P223 to P232 (13:25, 48 runs, rented RTX PRO 4500; log 2026-12-26, point 12).** P223 confirmed: 1 honest client in the six runs (`h4_np`: 37). P224 confirmed: 49.8 against 48.1%. P225 confirmed: 48 of 48 flippers, 1 honest client. P226 confirmed: 0.1 and 0.6%. P227 confirmed: 13 of 13 isolated, 0.4 points lower in the mean, with −1.1 at 30 clients. P228 confirmed: four of four, 53.9 against 50.7%. P229 confirmed: no honest client in six runs. P230 confirmed: 32 of 32. P231 refuted: one of ten sign flippers missed. P232 refuted by 0.01: 0.34 instead of 0.35, with 10 of 10 attackers and no honest client.

P221 and P222 (`h4_np` with attacks in the six other settings) will not be run: `h6_np` replaces it. `gpu_c29` was removed from the queue, `gpu_c30c`, `gpu_c30a` and `gpu_c30b` take its place.

## Outcome of `acer_c33` (2026-12-26, evening; 25 runs, Acer)

P180 confirmed: 15 of 15 held. P181 confirmed: no honest client isolated in the five runs with no attack, nor in the 20 others. P182 confirmed: 5 of 5 held against attackers that shrink their target row, all caught by the zero-sum check.

## The leading model over 100 rounds (`acer_c34`, written 2026-12-26 at 17:30, before any run)

`h6_np` on the Acer, seeds 42 / 123 / 7, 100 rounds. With no attacker the shared-target score rises from 2 in round 10 to 6 in round 30 (limit 4) and the lowest honest undo score falls from 0.29 to 0.21 of the median client (limit 0.15).

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P233 | No attack, 9 runs: honest clients are isolated in at least 4 runs | 0.65 | 3 or fewer |
| P234 | More than half of these isolations come from the shared-target test | 0.55 | half or fewer, or none at all |
| P235 | 15 clients α 0.5, no attack: the mean of the largest class ratio is higher in rounds 91 to 100 than in rounds 21 to 30 | 0.7 | not higher |
| P236 | Backdoor from round 50 (3 runs): held in all 3, all 9 attackers isolated | 0.7 | either fails |
| P237 | With the limit raised to 8 after round 20 (replay on these runs) at least half of the honest isolations by the shared-target test disappear and no attacker is lost | 0.5 | either fails |

## The weak backdoor and the starting round (`acer_c35`, `acer_c36`, written 2026-12-26 at 21:00, before any run)

`h6_np` on the Acer, seeds 42 / 123 / 7, 30 rounds. Weak backdoor: 10% of the attackers' images relabelled; on the rented cards the shared-target test alone held 3 of 9 of these runs.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P238 | Weak backdoor, 9 runs: `h6_np` holds at most 4 (the undo, peer and zero-sum tests do not see it). *2026-12-27, before any run: the arm is now `h9_np`, same statement; run on the rented RTX PRO 4500 (`gpu_c36_weak_backdoor`), judged on seeds 42 / 123 / 7 as planned, seeds 1 / 2 / 3 added* | 0.65 | 5 or more |
| P239 | The same runs: at most 1 honest client isolated in total | 0.6 | 2 or more |
| P240 | 50 clients α 0.1, 9 pairs: with the peer test from round 4 no more honest clients are isolated than from round 3 | 0.7 | more |
| P241 | The same pairs: both starts isolate at least 59 of the 60 attackers | 0.6 | either fewer |

## The repaired undo test over 100 rounds (`gpu_c31`, written 2026-12-27 at 16:30, before any run)

Reason: in the first five runs of `acer_c34`, `h6_np` isolated 6 of 15 honest clients in one run (seed 42, rounds 79 to 100), all by the undo test. From about round 40 the whole group's agreement with the head is near zero or below it, and a limit that is a share of the group's mean says nothing there. `h7_np` = `h6_np` with `plus.undo_weighted: true`: the score is the slope of the client's agreements on the group's median agreement. Replayed on the logged agreements of 251 runs (5 of 100 rounds, 246 of 30), it isolates no honest client; the lowest honest slope in the long runs is 0.32, the limit 0.15. The replay also says that an attacker that starts sign flipping in round 50 is not caught.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P242 | No attack, 9 runs of 100 rounds (15 clients α 0.5, 20 clients α 0.2, 50 clients α 0.1): the undo test isolates no honest client | 0.75 | 1 or more |
| P243 | The same runs: at most 3 honest clients isolated by any test | 0.6 | 4 or more |
| P244 | Sign flip from round 1, 3 runs: all 9 attackers isolated | 0.85 | fewer |
| P245 | Sign flip from round 50, 3 runs: at most 2 of 9 attackers isolated (known gap) | 0.7 | 3 or more |
| P246 | Backdoor from round 50, 3 runs: success at most 5% at round 100, all 9 attackers isolated | 0.65 | either fails |
| P247 | Label flip from round 50, 3 runs: at most 4 of 9 attackers isolated, because the peer score is a mean over all rounds | 0.6 | 5 or more |

**Added at 16:35 on the same day, before any of these runs** (`gpu_c31c`, 30 clients α 0.5, `h7_np`, 100 rounds). The sixth run of `acer_c34` (30 clients, seed 7) lost 3 of 30 honest clients in rounds 60 and 61, this time to the **shared-target test**: four honest clients have the same main class, and late in training every client's change concentrates on its main class. `h7_np` changes nothing about that.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P248 | No attack, 30 clients, 3 runs: the shared-target test isolates at least 1 honest client in at least one run | 0.65 | none in all three |
| P249 | Backdoor from round 50, 30 clients, 3 runs: success at most 5% at round 100 and all 18 attackers isolated | 0.6 | either fails |
| P250 | In the round in which the attackers of P246 and P249 start, the class ratio of the target is at least 1.5 times the highest ratio that any honest class reaches in the runs with no attack of the same setting | 0.5 | lower in any run |

**Added at 16:47 on the same day, before any of these runs** (`gpu_c32_rivals_100_rounds`, 15 clients α 0.5, 100 rounds, private head not sent, seeds 42 / 123 / 7): FLTrust, Defended FedHEP and L0 with no attack and with a backdoor from round 50. No rival has been run over 100 rounds so far.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P251 | Backdoor from round 50: L0 and Defended FedHEP end above 5% success in all 6 runs | 0.75 | one run at or below 5% |
| P252 | Backdoor from round 50: FLTrust ends above 5% in at least 2 of 3 runs | 0.6 | fewer |
| P253 | No attack: `h7_np` is within 0.5 points of the best rival in accuracy at round 100 (mean of 3 seeds) | 0.55 | further behind |

## The own-past test over 100 rounds, and the general attacks on new seeds (`gpu_c33`, `gpu_c34`, written 2026-12-27 at 17:20, before these runs)

`h8_np` = `h6_np` with two changes. (1) **Own-past test** (`plus.own_test`): from round 3 a client is flagged when its change of the shared head points against the sum of its own earlier unflagged changes (cosine below 0). (2) **After round 20** (`plus.own_after: 20`) clients are compared with their own past instead of with each other: the undo and peer tests stop, and the shared-target test flags only clients whose share of the class is new. Reasons: in 252 logged runs with the four tests all 920 isolated attackers were isolated by round 20, and after round 20 only honest clients were (13). In the 100-round runs of `h7_np` finished so far the lowest honest own-past score is 0.02 (15 clients); a reversed upload has the opposite sign. No label flipper that starts late has been scored yet.

| # | Prediction (`gpu_c33`, 100 rounds, seeds 1 / 2 / 3) | Probability | Refuted if |
|---|---|---|---|
| P254 | No attack, four settings, 12 runs: at most 2 honest clients isolated in total | 0.65 | 3 or more |
| P255 | Sign flip from round 50, 6 runs: all 21 attackers isolated by round 60 | 0.7 | one is not |
| P256 | Label flip from round 50, 6 runs: at least 15 of 21 attackers isolated | 0.5 | fewer |
| P257 | Backdoor from round 50, 6 runs: success at most 5% at round 100 in all, at least 25 of 27 attackers isolated | 0.7 | either fails |
| P258 | In the 33 runs the shared-target test isolates no honest client after round 20 | 0.65 | one or more |
| P259 | Backdoor from round 1, 3 runs: held, 9 of 9 attackers isolated | 0.9 | either fails |

| # | Prediction (`gpu_c34`, 30 rounds, seeds 1 / 2 / 3; 15 clients α 0.5, 20 α 0.2, 30 α 0.5, 50 α 0.1; nine conditions, 108 runs) | Probability | Refuted if |
|---|---|---|---|
| P260 | At most 5 honest clients isolated in total | 0.5 | 6 or more |
| P261 | At least 97% of the attackers isolated | 0.65 | fewer |
| P262 | All 36 backdoor runs (whole run, from round 10, two rounds on and one off) end at 5% success or less | 0.7 | one is above |

**Changed at 17:43, before any of the runs concerned had started.** The finished `h7_np` runs with label flippers from round 50 show what the own-past score does with them: 8 of 9 are below 0 in their first two rounds, client 9 of seed 42 is between 0.02 and 0.16. Its change, however, is 2.1 times longer than its longest of the last 10 rounds; no honest client exceeded 1.23 times in 32,487 client-rounds. `h9_np` = `h8_np` + `plus.own_jump: 1.5` (also flagged when the change is more than 1.5 times longer than the client's longest of its last 10 unflagged rounds). The late attacks of `gpu_c33` are run with `h9_np` instead of `h8_np` (`gpu_c35_own_jump`, 18 runs), so P255 to P257 will not be judged for `h8_np`; `gpu_c34` runs with `h9_np`, and P260 to P262 stand for it.

| # | Prediction (`gpu_c35`, `h9_np`, 100 rounds, seeds 1 / 2 / 3) | Probability | Refuted if |
|---|---|---|---|
| P263 | Label flip from round 50, 6 runs: all 21 attackers isolated by round 55 | 0.6 | one is not |
| P264 | Sign flip from round 50, 6 runs: all 21 attackers isolated by round 55 | 0.7 | one is not |
| P265 | Backdoor from round 50, 6 runs: success at most 5% at round 100 in all, all 27 attackers isolated | 0.7 | either fails |
| P266 | At most 1 honest client isolated in the 18 runs | 0.6 | 2 or more |

## One test switched off at a time (`gpu_c37_one_test_off`, written 2026-12-27 at 18:40, before any run)

`h9_np` without the shared-target, the zero-sum, the undo or the peer test; 15 clients α 0.5, 30 rounds, seeds 1 / 2 / 3. Planned for the Acer, run on the rented RTX PRO 4500 from 19:01, beside `gpu_c34_general` with the full model.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P267 | Every test is needed for one attack: without the shared-target test the backdoor is held in at most 1 of 3 runs, without the zero-sum test Min-Max keeps at least 6 of 9 attackers in, without the undo test sign flip keeps at least 6 of 9 in | 0.5 | one of the three fails |
| P268 | Without the peer test at least 5 of 9 label flippers stay in | 0.5 | fewer |
| P269 | No attack: none of the four arms isolates an honest client | 0.75 | one or more |

## The own-past test on five new seeds (`acer_c37_own_past_seeds`, written 2026-12-27 at 19:02, before any run)

100 rounds, seeds 4 / 5 / 6 / 8 / 9, Acer (XPU). *The arm is `h12_np` (changed at 20:33, before any run): `h9_np` plus the check for weak backdoors, which has nothing to find here.*

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P270 | No attack, 15 and 30 clients, 10 runs: no honest client isolated | 0.65 | one or more |
| P271 | Sign flip, label flip and backdoor from round 50, 15 runs: at least 43 of 45 attackers isolated by round 55 | 0.75 | 42 or fewer |
| P272 | The late backdoor ends at 5% success or less on all five seeds | 0.8 | one is above |

## Only the shared-target, the peer and the own-past test (`gpu_c38_two_tests`, written 2026-12-27 at 19:28, before any of its runs was read)

Read before: without the zero-sum test Min-Max is still caught, without the undo test sign flip is still caught, both by the peer test (`gpu_c37_one_test_off`, 15 clients, 6 runs). `gpu_c38` drops both tests (`h9_target_peer_np`): six attacks, 30 rounds, seeds 1 / 2 / 3, rented RTX PRO 4500, 15 clients first and the other three settings as far as the money lasts.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P273 | 15 clients, sign flip, Min-Max and label flip: 27 of 27 attackers isolated | 0.7 | one is not |
| P274 | 15 clients, random noise and ALIE: at least 15 of 18 attackers isolated by the peer test alone | 0.5 | fewer |
| P275 | No honest client isolated in the runs with 15 clients | 0.75 | one or more |

## Without the undo test at 20, 30 and 50 clients (`gpu_c39_no_undo`, written 2026-12-27 at 19:36, before any of its runs was read)

`h9_np` without the undo test (`h9_no_undo_np`), 30 rounds, seeds 1 / 2 / 3, rented RTX PRO 4500. At 15 clients the peer test caught every sign flipper without it.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P276 | Sign flip at 20 (α 0.2), 30 (α 0.5) and 50 clients (α 0.1), 9 runs: at least 58 of 60 attackers isolated by the peer test | 0.65 | 57 or fewer |
| P277 | Backdoor at 50 clients: the honest client that the undo test isolated (seed 3, client 34) stays in | 0.8 | it is isolated |

## Weak backdoors: a check over the first four rounds together (`gpu_c40_first_rounds`, `gpu_c41_first_rounds_rest`, written 2026-12-27 at 19:42, before any of their runs was read)

`h10_np` = `h9_np` + `plus.first_rounds: 2.3`. Its limits were read off the first rounds of the same 18 weak backdoor runs (seeds 42 / 123 / 7 and 1 / 2 / 3), so these runs only show whether the rule does in training what it does on recorded rounds. The test on new seeds is `acer_c38`. Rented RTX PRO 4500, 30 rounds; `c41` as far as the money lasts.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P278 | Weak backdoor (10% of the images), 18 runs: success at most 5% in at least 15 (`h9_np`: 8) | 0.7 | 14 or fewer |
| P279 | The same runs: at most 2 honest clients isolated in total | 0.6 | 3 or more |
| P280 | No attack (`c41`): no honest client isolated | 0.85 | one or more |

## The final form of that check (`gpu_c42_first_rounds_final`, written 2026-12-27 at 20:10, before any of its runs was read)

In 18 runs `h10_np` isolated 5 honest clients (P279). `h11_np` counts the directions from round 2 and asks for 0.4 instead of 0.35. Chosen on the same runs, so again no test on new data.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P283 | 20 and 30 clients, 12 runs (as many as finish): at most 1 honest client isolated in total | 0.7 | 2 or more |
| P284 | The same runs: success at most 5% in all but two | 0.65 | three or more above |

## Weak backdoors on new seeds (`acer_c38_weak_backdoor_seeds`, written 2026-12-27 at 20:33, before any run)

`h12_np` = `h11_np` + `plus.first_follow: 0.3` (clients whose row points the way of those already isolated follow them). 30 rounds, 15 and 20 clients, seeds 4 / 5 / 6 / 8 / 9, which had no part in the design, Acer (XPU); `h9_np` beside it.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P281 | `h12_np`: success at most 5% in at least 8 of 10 runs, and in more runs than `h9_np` | 0.65 | either fails |
| P282 | `h12_np`: at most 1 honest client isolated in the 10 runs | 0.65 | 2 or more |

## Without the zero-sum test alone (`acer_c39_no_zero_sum`, written 2026-12-27 at 21:27, before any run)

`h9_np` without the zero-sum test, undo test on; 30 rounds, seeds 1 / 2 / 3, Acer (XPU). `h9_np` itself is in `gpu_c34_general` (rented card), so only the isolations are compared, not the accuracy. The noise is in the mean of rounds 1 and 2; what that costs is only described.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P285 | Random noise at 15 and 30 clients: at least 24 of the 27 attackers isolated by round 6 | 0.65 | 23 or fewer |

## The model `h13` (`acer_c40a` to `acer_c43`, written 2027-01-01 at 05:00, before any of these runs)

`h13_np` (report chapter 12) replaces the zero-sum test by the exact row sum, acquits honest owners of the attacked class, compares clients with their recent past as well, lets isolated clients come back on trial, and adds three tests of the trunk (length, agreement, trigger scan). Read before: CPU runs of 3 to 30 rounds on seeds 1, 2, 3 and 11 to 14, and the logs of all earlier runs. Seeds 4, 5, 6, 8, 9 and 21 to 25 have not been used to set anything in it.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P286 | `c40a`, sign flip, noise, ALIE, Min-Max: all 60 attackers are flagged by the length test or the exact row sum in round 1 | 0.93 | one is not |
| P287 | `c40a` to `c43`: the length test, the exact row sum and the trunk agreement never flag an honest client | 0.85 | one does once |
| P288 | `c40a`, 35 runs: at most 1 honest client isolated in total (counting temporary isolations) | 0.65 | 2 or more |
| P289 | `c40a`, label flip and backdoor: at least 29 of 30 attackers are out in the last round, backdoor success at most 5% on every seed | 0.7 | either fails |
| P290 | `h13_np` − `h9_np` (`c40b`), mean of five paired seeds, no attack, sign flip and label flip: within 0.7 points each | 0.75 | one is outside |
| P291 | `c41a`, clean head, `h9_np`: backdoor success above 40% on all three seeds | 0.85 | one is not |
| P292 | `c41a`, clean head, `h13_np`: at most 5% on all three seeds, 9 of 9 attackers isolated | 0.75 | either fails |
| P293 | `c41b`, noise with a repaired row sum, noise with a repaired sum and a normal length, sign flip of the trunk alone: all 27 attackers isolated by round 3, no honest client | 0.8 | either fails |
| P294 | `c41b`, repaired row sum: at least 6 of 9 sign flippers isolated by round 10; at least one Min-Max attacker stays in | 0.5 | either fails |
| P295 | `c42`, target owned by an honest client: `h13_np` isolates at most 1 honest client in 5 runs, `h9_np` at least 3 | 0.6 | either fails |
| P296 | `c43`, 100 rounds: attackers that come back on trial are out again within one round in at least 90% of their returns | 0.55 | fewer |
| P297 | `c43`: no honest client is out in the last round of any of the 15 runs | 0.75 | one is |

**Results of `acer_c37` so far (2027-01-01, 17 of 25 runs, `h12_np`, Acer):** P270 open, 7 of 10 runs without an attack are done and no honest client was isolated. P271 open, 30 of 30 late label flippers and backdoor clients isolated in round 51, the five sign-flip runs are missing. P272 confirmed: the late backdoor ends at 0.21 to 0.64%.

## LFighter against `h9` (`acer_c44a`, `acer_c44b`, written 2027-01-02 at 01:00, before any of these runs)

LFighter (Jebreel et al., 2024) is the closest published relative of the shared-target test. Read before: its choices on 156 recorded rounds and two short CPU runs (log of that day), and all earlier runs of `h9_np`. Seeds 4, 5, 6, 8 and 9 were not used in either.

| # | Prediction | Probability | Refuted if |
|---|---|---|---|
| P298 | `c44a`, backdoor: LFighter holds all five seeds (success at most 5% at round 30), as `h9_np` does | 0.7 | one of the ten runs is above 5% |
| P299 | `c44a`, no attack: LFighter throws out 10 to 40% of the honest uploads per round, `h9_np` at most 1% | 0.8 | either is outside |
| P300 | `c44a`, label flip: LFighter lets in at least 25% of the attackers' uploads, `h9_np` at most 15% | 0.7 | either fails |
| P301 | `c44a`, accuracy of `h9_np` minus LFighter, mean of five paired seeds: at least 1 point in at least three of the seven conditions | 0.35 | fewer than three |
| P302 | `c44a`, backdoor and no attack: the two are within 1 point of each other | 0.7 | one is not |

**What it decides.** If LFighter holds every backdoor run and is within 1 point of `h9_np` in all seven conditions, `h9` is not a method paper, and IJCNN is dropped. If `h9_np` is clearly better under label flips or without an attack, the paper claims exactly that difference and nothing more.
